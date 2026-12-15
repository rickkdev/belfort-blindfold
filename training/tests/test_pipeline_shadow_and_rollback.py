"""Tests for evaluation, promotion gate, registry/rollback, shadow deploy, pipeline, and CLI."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from blindfold_contracts import mock_ciphertext as mc
from blindfold_contracts import model_spec
from blindfold_contracts.models import ModelStatus, ReportLabel
from blindfold_mock_eml.head import SquareHead
from blindfold_mock_eml.scorer import MockEmlScorer
from blindfold_training.cli import main as cli_main
from blindfold_training.data import normalized_text_hash
from blindfold_training.embedder import DeterministicHashEmbedder, Float32Matrix
from blindfold_training.evaluate import PromotionGateConfig, check_promotion_gate
from blindfold_training.models import SquareMlpClassifier, TrainHyperparams
from blindfold_training.pipeline import PipelineConfig, TrainingPipeline
from blindfold_training.registry import ModelRegistry
from blindfold_training.shadow import EmlDeployLimitError, ShadowConfig, ShadowDeployer
from blindfold_training.types import (
    ClassBalancingStrategy,
    CompileResult,
    CompileStatus,
    EvaluationReport,
    HeadKind,
    ModelManifest,
    RetrainCadence,
    SliceMetrics,
    TenantPoolConfig,
    TenantReportRecord,
    TrainingSample,
)

_T0 = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


def _make_samples(n_per_class: int = 40, *, noisy: bool = False) -> list[TrainingSample]:
    samples: list[TrainingSample] = []
    sources = ["phishing_email", "spamassassin", "uci_sms"]
    for i in range(n_per_class):
        src = sources[i % len(sources)]
        spam_text = (
            f"urgent verify bank password click free prize wire transfer {i}"
            if not noisy
            else f"mixed neutral message {i}"
        )
        ham_text = f"quarterly engineering roadmap team standup lunch notes {i}"
        samples.append(
            TrainingSample(
                text=spam_text,
                text_hash=normalized_text_hash(spam_text),
                label=1,
                raw_label="spam",
                source=src,
            )
        )
        samples.append(
            TrainingSample(
                text=ham_text,
                text_hash=normalized_text_hash(ham_text),
                label=0,
                raw_label="ham",
                source=src,
            )
        )
    return samples


def _make_tenant_reports(tenant_id: str, count: int = 12) -> list[TenantReportRecord]:
    out: list[TenantReportRecord] = []
    for i in range(count):
        is_spam = i % 2 == 0
        msg = (
            f"tenant urgent phishing reset password link {i}"
            if is_spam
            else f"tenant quarterly design doc review notes {i}"
        )
        out.append(
            TenantReportRecord(
                report_id=f"rp_{100 + i:026d}",
                tenant_id=tenant_id,
                message=msg,
                label=ReportLabel.PHISHING if is_spam else ReportLabel.NOT_SPAM,
                consent=True,
                reported_at=_T0 + timedelta(minutes=i),
                received_at=_T0 + timedelta(minutes=i),
                client_model_version=model_spec.DEFAULT_MODEL_VERSION,
                embedder_version=model_spec.EMBEDDER_VERSION,
                reporter_id_hash=hashlib.sha256(f"rep_{i % 3}".encode()).hexdigest(),
            )
        )
    return out


def _manifest_with_metrics(
    version: str, *, recall: float, fpr: float, compile_passed: bool = True
) -> ModelManifest:
    sm = SliceMetrics(
        count=100,
        positives=50,
        negatives=50,
        precision=0.95,
        recall=recall,
        fpr=fpr,
        tp=int(recall * 50),
        fp=int(fpr * 50),
        tn=50 - int(fpr * 50),
        fn=50 - int(recall * 50),
        roc_auc=0.95,
    )
    return ModelManifest(
        model_version=version,
        status=ModelStatus.SHADOW,
        created_at=_T0,
        data_snapshot_hash="a" * 64,
        embedder_version=model_spec.EMBEDDER_VERSION,
        head_kind=HeadKind.SQUARE_MLP,
        input_dim=384,
        hidden_dim=32,
        class_balancing=ClassBalancingStrategy.CLASS_WEIGHTS,
        cadence=RetrainCadence.WEEKLY,
        threshold=0.5,
        target_fpr_cap=0.01,
        metrics=EvaluationReport(threshold=0.5, target_fpr_cap=0.01, overall=sm),
        compile_result=CompileResult(
            status=CompileStatus.ACCEPTED if compile_passed else CompileStatus.REJECTED,
            passed=compile_passed,
            static_ok=compile_passed,
        ),
        weights_file="models/w.json",
    )


def test_retrain_cadence_weekly_and_monthly() -> None:
    assert RetrainCadence.WEEKLY.is_due(None, now=_T0) is True
    assert RetrainCadence.WEEKLY.is_due(_T0, now=_T0 + timedelta(days=6)) is False
    assert RetrainCadence.WEEKLY.is_due(_T0, now=_T0 + timedelta(days=7)) is True
    assert RetrainCadence.MONTHLY.is_due(_T0, now=_T0 + timedelta(days=20)) is False
    assert RetrainCadence.MONTHLY.is_due(_T0, now=_T0 + timedelta(days=30)) is True


def test_promotion_gate_enforces_metric_improvement_without_raising_fpr() -> None:
    live = _manifest_with_metrics("square384@0.1.0", recall=0.70, fpr=0.002)
    better = _manifest_with_metrics("square384@0.2.0", recall=0.80, fpr=0.002)
    higher_fpr = _manifest_with_metrics("square384@0.3.0", recall=0.90, fpr=0.004)
    no_gain = _manifest_with_metrics("square384@0.4.0", recall=0.70, fpr=0.001)
    bad_compile = _manifest_with_metrics(
        "square384@0.5.0", recall=0.90, fpr=0.001, compile_passed=False
    )

    cfg = PromotionGateConfig(primary_metric="recall", max_fpr_increase=0.0, max_fpr_cap=0.01)
    assert check_promotion_gate(better, live, config=cfg).promoted is True
    assert check_promotion_gate(higher_fpr, live, config=cfg).promoted is False
    assert check_promotion_gate(no_gain, live, config=cfg).promoted is False
    assert check_promotion_gate(bad_compile, live, config=cfg).promoted is False


def test_shadow_deployer_respects_one_eml_deploy_limit() -> None:
    live = MockEmlScorer(head=SquareHead.seeded(1), model_version="square384@0.1.0")
    with pytest.raises(EmlDeployLimitError):
        ShadowDeployer(
            live,
            SquareHead.seeded(2),
            "square384@0.2.0",
            config=ShadowConfig(max_eml_deploys=1, use_real_eml_for_shadow=True),
        )


def test_end_to_end_pipeline_shadow_swap_and_rollback(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path / "registry")
    embedder = DeterministicHashEmbedder(embedder_version=model_spec.EMBEDDER_VERSION)
    t1 = "tn_00000000000000000000000001"
    pool_cfg = TenantPoolConfig(tenant_opt_in={t1: True})

    fixed_heldout = _make_samples(25)
    reports = _make_tenant_reports(t1, count=12)
    live_scorer = MockEmlScorer(head=SquareHead.seeded(99), model_version="square384@0.0.1")

    # Wave 1: train initial model with few epochs -> promoted to live (square384@0.1.0)
    cfg_v1 = PipelineConfig(
        cadence=RetrainCadence.WEEKLY,
        target_fpr_cap=0.05,
        hyperparams=TrainHyperparams(epochs=2, batch_size=32, learning_rate=0.001, seed=1),
        promotion_gate=PromotionGateConfig(primary_metric="roc_auc", max_fpr_cap=0.10),
        shadow=ShadowConfig(mirror_fraction=1.0, max_fpr_increase=0.05, min_recall_delta=-0.1),
    )
    p1 = TrainingPipeline(registry, embedder, config=cfg_v1)
    r1 = p1.run(
        public_samples=_make_samples(30, noisy=True),
        tenant_reports=reports,
        tenant_pool_config=pool_cfg,
        fixed_heldout_samples=fixed_heldout,
        live_scorer=live_scorer,
        now=_T0,
    )
    assert r1.promoted is True
    assert r1.manifest.model_version == "square384@0.1.0"
    assert live_scorer.model_version == "square384@0.1.0"
    assert "phishing_email" in r1.manifest.metrics.by_source

    # Wave 2: train stronger model on clean data -> evaluated in encrypted shadow -> swapped live!
    cfg_v2 = PipelineConfig(
        cadence=RetrainCadence.MONTHLY,
        target_fpr_cap=0.05,
        hyperparams=TrainHyperparams(epochs=25, batch_size=32, learning_rate=0.01, seed=2),
        promotion_gate=PromotionGateConfig(primary_metric="recall", max_fpr_cap=0.10),
        shadow=ShadowConfig(mirror_fraction=1.0, max_fpr_increase=0.0, min_recall_delta=0.0),
    )
    p2 = TrainingPipeline(registry, embedder, config=cfg_v2)
    r2 = p2.run(
        public_samples=_make_samples(40, noisy=False),
        tenant_reports=reports,
        tenant_pool_config=pool_cfg,
        fixed_heldout_samples=fixed_heldout,
        live_scorer=live_scorer,
        now=_T0 + timedelta(days=8),
    )
    assert r2.decision.promoted is True
    assert r2.shadow_report is not None
    assert r2.shadow_report.passed is True
    assert r2.shadow_report.compared_count == len(fixed_heldout)
    assert r2.promoted is True
    assert r2.manifest.model_version == "square384@0.2.0"
    assert live_scorer.model_version == "square384@0.2.0"

    # Verify mirrored encrypted scoring works against the live scorer.
    deployer = ShadowDeployer(
        live_scorer, registry.load_square_head("square384@0.1.0"), "square384@0.1.0"
    )
    seed = mc.generate_seed()
    ks_id = "ks_" + "1" * 32
    deployer.register_key_set(ks_id, mc.evaluation_key_b64(seed))
    emb = embedder.encode(["urgent verify bank password"])[0].tolist()
    mirrored = deployer.score_encrypted(ks_id, mc.encrypt(seed, emb), request_key="req-1")
    assert mirrored.shadow_error is None
    assert mirrored.shadow_ciphertext is not None
    assert len(mc.decrypt(seed, mirrored.live_ciphertext, expected_kind=mc.Kind.OUTPUT)) == 1

    # One-command rollback restores square384@0.1.0 on both registry and live_scorer!
    restored = deployer.rollback_live(registry)
    assert restored.model_version == "square384@0.1.0"
    assert restored.status is ModelStatus.LIVE
    assert live_scorer.model_version == "square384@0.1.0"
    assert registry.get_manifest("square384@0.2.0").status is ModelStatus.RETIRED

    # Metrics log recorded the full lifecycle.
    events = [entry["event"] for entry in registry.read_metrics_log()]
    assert "candidate_registered" in events
    assert "promoted" in events
    assert "shadow_evaluated" in events
    assert "rollback" in events


def test_pipeline_refuses_to_register_or_promote_gbt_baseline(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path / "registry")
    embedder = DeterministicHashEmbedder()
    cfg = PipelineConfig(head_kind=HeadKind.PLAINTEXT_GBT)
    result = TrainingPipeline(registry, embedder, config=cfg).run(
        public_samples=_make_samples(25), now=_T0
    )
    assert result.promoted is False
    assert result.decision.promoted is False
    assert registry.list_manifests() == []


def test_cli_train_status_and_rollback(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sms_path = tmp_path / "sms.tsv"
    lines = []
    for i in range(30):
        lines.append(f"spam\tfree prize urgent click cash win {i}")
        lines.append(f"ham\tmeeting notes lunch tomorrow team {i}")
    sms_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    reg_dir = tmp_path / "reg"
    assert (
        cli_main(
            [
                "--registry",
                str(reg_dir),
                "train",
                "--uci-sms",
                str(sms_path),
                "--embedder",
                "hash-stub",
                "--cadence",
                "weekly",
                "--balancing",
                "class_weights",
            ]
        )
        == 0
    )
    out1 = json.loads(capsys.readouterr().out)
    assert out1["model_version"] == "square384@0.1.0"
    # Hash-stub embeddings must never be auto-promoted to live.
    assert out1["promoted"] is False
    assert any("Embedder version" in reason for reason in out1["decision"]["reasons"])

    # Register two contract-embedder versions so CLI status + rollback can be exercised.
    registry = ModelRegistry(reg_dir)
    contract_embedder = DeterministicHashEmbedder(embedder_version=model_spec.EMBEDDER_VERSION)
    samples = _make_samples(40)
    cfg = PipelineConfig(
        target_fpr_cap=0.01,
        promotion_gate=PromotionGateConfig(primary_metric="roc_auc", max_fpr_cap=0.15),
    )
    r_v2 = TrainingPipeline(registry, contract_embedder, config=cfg).run(
        public_samples=samples, auto_promote=True, now=_T0
    )
    assert r_v2.promoted is True
    r_v3 = TrainingPipeline(registry, contract_embedder, config=cfg).run(
        public_samples=samples, auto_promote=False, now=_T0 + timedelta(days=7)
    )
    registry.promote(r_v3.manifest.model_version)

    assert cli_main(["--registry", str(reg_dir), "status"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["live_model_version"] == r_v3.manifest.model_version

    assert cli_main(["--registry", str(reg_dir), "rollback"]) == 0
    rb = json.loads(capsys.readouterr().out)
    assert rb["rolled_back_to"] == r_v2.manifest.model_version

    # Failed rollback to unknown version must not retire the live model.
    with pytest.raises(KeyError, match="Unknown model version"):
        registry.rollback("square384@9.9.9")
    assert registry.get_manifest(r_v2.manifest.model_version).status is ModelStatus.LIVE

    # Rollback to an unpromoted/rejected candidate (square384@0.1.0 from hash-stub) must fail.
    with pytest.raises(ValueError, match="expected a previously live retired version"):
        registry.rollback("square384@0.1.0")
    assert registry.get_manifest(r_v2.manifest.model_version).status is ModelStatus.LIVE


@pytest.mark.parametrize("live_change", ["none", "rollback", "first_promotion"])
def test_cli_train_shadow_gates_promotion_before_rollback(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    live_change: str,
) -> None:
    registry = ModelRegistry(tmp_path / "registry")
    previous = "square384@0.1.0"
    registry.register_candidate(
        _manifest_with_metrics(previous, recall=0.0, fpr=0.0),
        SquareMlpClassifier(np.zeros((32, 384)), np.zeros(32), np.zeros(32), -1.0),
    )
    if live_change != "first_promotion":
        registry.promote(previous)
    if live_change == "rollback":
        retired = "square384@0.2.0"
        registry.register_candidate(
            _manifest_with_metrics(retired, recall=0.0, fpr=0.0).model_copy(
                update={"threshold": 0.9}
            ),
            SquareMlpClassifier(np.zeros((32, 384)), np.zeros(32), np.zeros(32), 1.0),
        )
        registry.promote(retired)

    sms_path = tmp_path / "sms.tsv"
    sms_path.write_text(
        "".join(
            f"spam\tshared neutral words alpha beta specimen {i}\n"
            f"ham\tshared neutral words alpha beta note {i}\n"
            for i in range(240)
        ),
        encoding="utf-8",
    )

    class RegistryChangingEmbedder(DeterministicHashEmbedder):
        def encode(self, texts: Sequence[str]) -> Float32Matrix:
            if live_change == "rollback":
                registry.rollback()
            elif live_change == "first_promotion":
                registry.promote(previous)
            return super().encode(texts)

    monkeypatch.setattr(
        "blindfold_training.cli.MiniLmEmbedder",
        lambda: RegistryChangingEmbedder(embedder_version=model_spec.EMBEDDER_VERSION),
    )
    args = ["--registry", str(registry.root)]
    assert cli_main([*args, "train", "--uci-sms", str(sms_path)]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["decision"]["promoted"] is True
    assert output["promoted"] is True
    assert output["shadow_report"] is not None
    assert output["shadow_report"]["live_version"] == previous
    assert output["shadow_report"]["live_metrics"]["fpr"] == 0.0
    assert output["shadow_report"]["passed"] is True
    assert output["shadow_report"]["compared_count"] > 0
    assert registry.load_state().live_model_version == output["model_version"]
    assert "shadow_evaluated" in [entry["event"] for entry in registry.read_metrics_log()]

    assert cli_main([*args, "rollback"]) == 0
    assert json.loads(capsys.readouterr().out)["rolled_back_to"] == previous
    assert registry.load_state().live_model_version == previous
