"""End-to-end training, evaluation, compile-checking, promotion, and shadow swap orchestrator."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from blindfold_contracts.models import ModelStatus
from blindfold_mock_eml.scorer import MockEmlScorer
from pydantic import BaseModel, ConfigDict, Field

from .compile_check import check_eml_compatibility
from .data import (
    compute_data_snapshot_hash,
    deduplicate_samples,
    ingest_tenant_reports,
    stratified_split,
)
from .embedder import Embedder, verify_embedder_contract
from .evaluate import PromotionGateConfig, check_promotion_gate, evaluate_model
from .models import ScorerModel, SquareMlpClassifier, TrainHyperparams, train_head
from .poisoning import PoisoningDefenseConfig, ReporterTrustStore, apply_poisoning_defenses
from .registry import ModelRegistry
from .shadow import ShadowConfig, ShadowDeployer
from .types import (
    ClassBalancingStrategy,
    HeadKind,
    ModelManifest,
    PromotionDecision,
    RetrainCadence,
    ShadowReport,
    SourceProvenance,
    TenantPoolConfig,
    TenantReportRecord,
    TrainingSample,
)


class PipelineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cadence: RetrainCadence = RetrainCadence.WEEKLY
    head_kind: HeadKind = HeadKind.SQUARE_MLP
    model_prefix: str = "square384"
    class_balancing: ClassBalancingStrategy = ClassBalancingStrategy.CLASS_WEIGHTS
    target_fpr_cap: float = Field(default=0.001, gt=0.0, lt=1.0)
    seed: int = 2026
    require_mlir_compile: bool = False
    belfort_python: Path | None = None
    hyperparams: TrainHyperparams = Field(default_factory=TrainHyperparams)
    poisoning: PoisoningDefenseConfig = Field(default_factory=PoisoningDefenseConfig)
    promotion_gate: PromotionGateConfig = Field(default_factory=PromotionGateConfig)
    shadow: ShadowConfig = Field(default_factory=ShadowConfig)


@dataclass(frozen=True)
class PipelineRunResult:
    manifest: ModelManifest
    model: ScorerModel
    decision: PromotionDecision
    shadow_report: ShadowReport | None
    promoted: bool


class TrainingPipeline:
    """Coordinates ingestion, poisoning defenses, training, gating, shadow deploy, and rollback."""

    def __init__(
        self,
        registry: ModelRegistry,
        embedder: Embedder,
        *,
        config: PipelineConfig | None = None,
        trust_store: ReporterTrustStore | None = None,
    ) -> None:
        verify_embedder_contract(embedder, allow_test_stub=True)
        self.registry = registry
        self.embedder = embedder
        self.config = config or PipelineConfig()
        self.trust_store = trust_store or ReporterTrustStore(
            default_score=self.config.poisoning.default_trust_score
        )

    def is_retrain_due(self, now: datetime | None = None) -> bool:
        state = self.registry.load_state()
        return self.config.cadence.is_due(state.last_trained_at, now=now)

    def run(
        self,
        *,
        public_samples: Sequence[TrainingSample] = (),
        public_sources: Sequence[SourceProvenance] = (),
        tenant_reports: Sequence[TenantReportRecord] = (),
        tenant_pool_config: TenantPoolConfig | None = None,
        prior_label_counts: Mapping[str, Mapping[int, int]] | None = None,
        fixed_heldout_samples: Sequence[TrainingSample] | None = None,
        live_scorer: MockEmlScorer | None = None,
        shadow_with_registry: bool = False,
        opted_in_shadow_tenants: set[str] | None = None,
        auto_promote: bool = True,
        now: datetime | None = None,
    ) -> PipelineRunResult:
        """Execute one full retrain + evaluation + compile check + optional shadow/promote cycle."""
        timestamp = now or datetime.now(UTC)
        sources = list(public_sources)

        report_samples, report_cleaning, report_prov = ingest_tenant_reports(
            tenant_reports, tenant_pool_config
        )
        if tenant_reports:
            sources.append(report_prov)

        combined = list(public_samples) + report_samples
        defended, poisoning_summary = apply_poisoning_defenses(
            combined,
            config=self.config.poisoning,
            trust_store=self.trust_store,
            prior_label_counts=prior_label_counts,
            now=timestamp,
        )
        retained, dedup_counts = deduplicate_samples(defended)
        if tenant_reports:
            merged = dedup_counts.get("tenant_reports")
            if merged is not None:
                merged.tenant_opted_out = report_cleaning.tenant_opted_out
                merged.consent_missing = report_cleaning.consent_missing
                merged.character_capped = report_cleaning.character_capped
                merged.blank = report_cleaning.blank
            else:
                dedup_counts["tenant_reports"] = report_cleaning

        if fixed_heldout_samples is not None:
            heldout_hashes = {s.text_hash for s in fixed_heldout_samples}
            retained = [s for s in retained if s.text_hash not in heldout_hashes]
            all_samples = list(retained) + list(fixed_heldout_samples)
            train_idx, cal_idx, _ = stratified_split(
                retained, seed=self.config.seed, train_ratio=0.75, calibration_ratio=0.2
            )
            # Keep all retained non-cal samples in train when heldout is external.
            cal_set = set(cal_idx)
            train_idx = [i for i in range(len(retained)) if i not in cal_set]
            test_idx = list(range(len(retained), len(all_samples)))
        else:
            all_samples = retained
            train_idx, cal_idx, test_idx = stratified_split(all_samples, seed=self.config.seed)

        embeddings = self.embedder.encode([s.text for s in all_samples])
        train_arr = np.asarray(train_idx, dtype=np.int64)
        train_labels = np.array([all_samples[i].label for i in train_idx], dtype=np.int64)
        train_weights = np.array([all_samples[i].weight for i in train_idx], dtype=np.float64)

        model = train_head(
            self.config.head_kind,
            embeddings[train_arr],
            train_labels,
            sample_weights=train_weights,
            balancing=self.config.class_balancing,
            hyperparams=self.config.hyperparams,
        )

        eval_report = evaluate_model(
            model,
            embeddings,
            all_samples,
            cal_idx,
            test_idx,
            target_fpr_cap=self.config.target_fpr_cap,
        )
        compile_result = check_eml_compatibility(
            model,
            require_mlir=self.config.require_mlir_compile,
            belfort_python=self.config.belfort_python,
        )

        snapshot_hash = compute_data_snapshot_hash(all_samples, sources)
        version = self.registry.next_version(prefix=self.config.model_prefix)
        manifest = ModelManifest(
            model_version=version,
            status=ModelStatus.SHADOW,
            created_at=timestamp,
            data_snapshot_hash=snapshot_hash,
            embedder_version=self.embedder.embedder_version,
            head_kind=self.config.head_kind,
            input_dim=model.input_dim,
            hidden_dim=model.hidden_dim,
            class_balancing=self.config.class_balancing,
            cadence=self.config.cadence,
            threshold=eval_report.threshold,
            target_fpr_cap=self.config.target_fpr_cap,
            metrics=eval_report,
            compile_result=compile_result,
            weights_file="",
            sources=sources,
            cleaning_counts=dedup_counts,
            poisoning_summary=poisoning_summary,
        )

        current_live = self.registry.get_live_manifest()
        current_live_for_gate = current_live
        live_head = None
        if current_live is not None:
            live_head = self.registry.load_square_head(current_live.model_version)
            live_model = SquareMlpClassifier(
                w1=np.asarray(live_head.w1, dtype=np.float64),
                b1=np.asarray(live_head.b1, dtype=np.float64),
                w2=np.asarray(live_head.w2, dtype=np.float64),
                b2=float(live_head.b2),
            )
            live_eval = evaluate_model(
                live_model,
                embeddings,
                all_samples,
                cal_idx,
                test_idx,
                target_fpr_cap=current_live.target_fpr_cap,
                fixed_threshold=current_live.threshold,
            )
            current_live_for_gate = current_live.model_copy(update={"metrics": live_eval})
        decision = check_promotion_gate(
            manifest, current_live_for_gate, config=self.config.promotion_gate
        )

        if not self.config.head_kind.is_shippable:
            self.registry.append_log(
                "baseline_evaluated",
                {
                    "head_kind": self.config.head_kind.value,
                    "metrics": eval_report.overall.model_dump(mode="json"),
                    "decision": decision.model_dump(mode="json"),
                },
            )
            return PipelineRunResult(
                manifest=manifest,
                model=model,
                decision=decision,
                shadow_report=None,
                promoted=False,
            )

        stored_manifest = self.registry.register_candidate(manifest, model)
        shadow_report: ShadowReport | None = None
        promoted = False

        if auto_promote and decision.promoted:
            if shadow_with_registry and current_live is not None:
                assert live_head is not None
                live_scorer = MockEmlScorer(
                    head=live_head, model_version=current_live.model_version
                )
            if (
                live_scorer is not None
                and current_live is not None
                and isinstance(model, SquareMlpClassifier)
            ):
                deployer = ShadowDeployer(
                    live_scorer,
                    model.to_square_head(),
                    stored_manifest.model_version,
                    config=self.config.shadow,
                )
                test_samples = [all_samples[i] for i in test_idx]
                test_embs = embeddings[np.asarray(test_idx, dtype=np.int64)]
                shadow_report = deployer.evaluate_encrypted_traffic(
                    test_samples,
                    test_embs,
                    live_threshold=current_live.threshold,
                    shadow_threshold=stored_manifest.threshold,
                    opted_in_test_tenants=opted_in_shadow_tenants,
                )
                swapped = deployer.swap_live_if_passed(self.registry, shadow_report)
                if swapped is not None:
                    stored_manifest = swapped
                    promoted = True
            else:
                stored_manifest = self.registry.promote(
                    stored_manifest.model_version, decision=decision
                )
                if live_scorer is not None and isinstance(model, SquareMlpClassifier):
                    live_scorer.head = model.to_square_head()
                    live_scorer.model_version = stored_manifest.model_version
                promoted = True
        else:
            self.registry.append_log(
                "promotion_rejected",
                {
                    "model_version": stored_manifest.model_version,
                    "decision": decision.model_dump(mode="json"),
                },
            )

        return PipelineRunResult(
            manifest=stored_manifest,
            model=model,
            decision=decision,
            shadow_report=shadow_report,
            promoted=promoted,
        )
