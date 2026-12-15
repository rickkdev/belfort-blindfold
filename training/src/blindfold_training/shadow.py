"""Shadow deploy and safe live swap against `MockEmlScorer`.

Respects Belfort eML's one-deploy-at-a-time beta limit: shadow runs against a local
`MockEmlScorer` unless extra eML deploys are explicitly available.

Because production scores are encrypted under client keys the server cannot decrypt,
shadow quality comparison runs on opted-in test tenants or synthetic/held-out traffic
using the full `mock-v1` encrypt -> infer -> decrypt -> client-side sigmoid/threshold loop.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from blindfold_contracts import mock_ciphertext as mc
from blindfold_mock_eml.head import SquareHead
from blindfold_mock_eml.scorer import MockEmlScorer
from pydantic import BaseModel, ConfigDict, Field

from .evaluate import compute_slice_metrics
from .models import Float32Matrix
from .registry import ModelRegistry
from .types import ModelManifest, ShadowReport, TrainingSample


class EmlDeployLimitError(RuntimeError):
    """Raised when a shadow deploy would exceed the eML one-deploy-at-a-time limit."""


class ShadowConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mirror_fraction: float = Field(default=1.0, gt=0.0, le=1.0)
    max_eml_deploys: int = Field(default=1, ge=1)
    use_real_eml_for_shadow: bool = False
    shadow_noise_std: float = Field(default=0.0, ge=0.0)
    max_fpr_increase: float = Field(default=0.0, ge=0.0)
    min_recall_delta: float = Field(default=0.0)
    max_error_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    rng_seed: int = 2026


@dataclass(frozen=True)
class MirroredScoreResult:
    live_ciphertext: bytes
    shadow_ciphertext: bytes | None
    shadow_error: str | None = None


def _should_mirror(request_key: str, fraction: float) -> bool:
    if fraction >= 1.0:
        return True
    digest = hashlib.sha256(request_key.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return bucket < fraction


def _client_sigmoid(logit: float) -> float:
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_x = math.exp(logit)
    return exp_x / (1.0 + exp_x)


class ShadowDeployer:
    """Runs a shadow `MockEmlScorer` alongside the live scorer and gates live weight swaps."""

    def __init__(
        self,
        live_scorer: MockEmlScorer,
        shadow_head: SquareHead,
        shadow_version: str,
        *,
        config: ShadowConfig | None = None,
    ) -> None:
        self.config = config or ShadowConfig()
        if self.config.use_real_eml_for_shadow and self.config.max_eml_deploys < 2:
            raise EmlDeployLimitError(
                "Belfort eML beta allows one deploy at a time (max_eml_deploys=1); "
                "run shadow deploy against the local mock scorer instead."
            )
        self.live_scorer = live_scorer
        self.shadow_scorer = MockEmlScorer(
            head=shadow_head,
            model_version=shadow_version,
            noise_std=self.config.shadow_noise_std,
            rng_seed=self.config.rng_seed,
        )

    def register_key_set(self, key_set_id: str, evaluation_key_b64: str) -> None:
        self.live_scorer.register_key_set(key_set_id, evaluation_key_b64)
        self.shadow_scorer.register_key_set(key_set_id, evaluation_key_b64)

    def score_encrypted(
        self, key_set_id: str, ciphertext: bytes, *, request_key: str
    ) -> MirroredScoreResult:
        """Score encrypted request on live, mirroring a deterministic slice to shadow."""
        live_out = self.live_scorer.infer(key_set_id, ciphertext)
        if not _should_mirror(request_key, self.config.mirror_fraction):
            return MirroredScoreResult(live_ciphertext=live_out, shadow_ciphertext=None)
        try:
            shadow_out = self.shadow_scorer.infer(key_set_id, ciphertext)
            return MirroredScoreResult(live_ciphertext=live_out, shadow_ciphertext=shadow_out)
        except Exception as exc:
            return MirroredScoreResult(
                live_ciphertext=live_out, shadow_ciphertext=None, shadow_error=str(exc)
            )

    def evaluate_encrypted_traffic(
        self,
        samples: Sequence[TrainingSample],
        embeddings: Float32Matrix,
        *,
        live_threshold: float,
        shadow_threshold: float,
        opted_in_test_tenants: set[str] | None = None,
    ) -> ShadowReport:
        """Run mirrored encrypted `mock-v1` traffic and compare decrypted metrics client-side."""
        selected_indices: list[int] = []
        for idx, sample in enumerate(samples):
            if opted_in_test_tenants is not None and sample.tenant_id not in opted_in_test_tenants:
                continue
            selected_indices.append(idx)

        seed = mc.generate_seed()
        key_set_id = "ks_" + hashlib.sha256(seed).hexdigest()[:32]
        self.register_key_set(key_set_id, mc.evaluation_key_b64(seed))

        live_logits: list[float] = []
        shadow_logits: list[float] = []
        compared_labels: list[int] = []
        live_latencies: list[float] = []
        shadow_latencies: list[float] = []
        mirrored_count = 0
        errors = 0

        try:
            for idx in selected_indices:
                req_key = f"{idx}:{samples[idx].text_hash}"
                if not _should_mirror(req_key, self.config.mirror_fraction):
                    continue
                mirrored_count += 1
                enc_in = mc.encrypt(seed, embeddings[idx].tolist(), kind=mc.Kind.INPUT)

                t0 = time.perf_counter()
                live_ct = self.live_scorer.infer(key_set_id, enc_in)
                live_latencies.append((time.perf_counter() - t0) * 1000.0)

                t1 = time.perf_counter()
                try:
                    shadow_ct = self.shadow_scorer.infer(key_set_id, enc_in)
                    shadow_latencies.append((time.perf_counter() - t1) * 1000.0)
                    (l_logit,) = mc.decrypt(seed, live_ct, expected_kind=mc.Kind.OUTPUT)
                    (s_logit,) = mc.decrypt(seed, shadow_ct, expected_kind=mc.Kind.OUTPUT)
                    # Exercise client-side sigmoid to confirm finite probability.
                    if not (0.0 <= _client_sigmoid(s_logit) <= 1.0):
                        raise ValueError("Non-finite client probability")
                except Exception:
                    errors += 1
                    continue

                live_logits.append(l_logit)
                shadow_logits.append(s_logit)
                compared_labels.append(samples[idx].label)
        finally:
            self.live_scorer.release_key_set(key_set_id)
            self.shadow_scorer.release_key_set(key_set_id)

        reasons: list[str] = []
        compared_count = len(compared_labels)
        if mirrored_count == 0 or compared_count == 0:
            reasons.append("No mirrored encrypted samples were evaluated.")
            return ShadowReport(
                live_version=self.live_scorer.model_version,
                shadow_version=self.shadow_scorer.model_version,
                mirrored_count=mirrored_count,
                compared_count=compared_count,
                errors=errors,
                passed=False,
                reasons=reasons,
            )

        error_rate = errors / mirrored_count
        if error_rate > self.config.max_error_rate:
            reasons.append(
                f"Shadow error rate {error_rate:.4f} exceeded max {self.config.max_error_rate:.4f}."
            )

        y = np.asarray(compared_labels, dtype=np.int64)
        l_arr = np.asarray(live_logits, dtype=np.float64)
        s_arr = np.asarray(shadow_logits, dtype=np.float64)
        diffs = np.abs(s_arr - l_arr)

        live_metrics = compute_slice_metrics(y, l_arr, live_threshold)
        shadow_metrics = compute_slice_metrics(y, s_arr, shadow_threshold)

        if (
            live_metrics.fpr is not None
            and shadow_metrics.fpr is not None
            and shadow_metrics.fpr > live_metrics.fpr + self.config.max_fpr_increase
        ):
            reasons.append(
                f"Shadow FPR {shadow_metrics.fpr:.4f} exceeded live FPR {live_metrics.fpr:.4f} "
                f"(max increase {self.config.max_fpr_increase:.4f})."
            )

        if (
            live_metrics.recall is not None
            and shadow_metrics.recall is not None
            and shadow_metrics.recall < live_metrics.recall + self.config.min_recall_delta
        ):
            reasons.append(
                f"Shadow recall {shadow_metrics.recall:.4f} regressed vs live "
                f"{live_metrics.recall:.4f} (min delta {self.config.min_recall_delta:.4f})."
            )

        return ShadowReport(
            live_version=self.live_scorer.model_version,
            shadow_version=self.shadow_scorer.model_version,
            mirrored_count=mirrored_count,
            compared_count=compared_count,
            live_metrics=live_metrics,
            shadow_metrics=shadow_metrics,
            mean_abs_logit_diff=float(np.mean(diffs)),
            max_abs_logit_diff=float(np.max(diffs)),
            live_p50_ms=float(np.percentile(live_latencies, 50)) if live_latencies else 0.0,
            shadow_p50_ms=float(np.percentile(shadow_latencies, 50)) if shadow_latencies else 0.0,
            errors=errors,
            passed=len(reasons) == 0,
            reasons=reasons,
        )

    def swap_live_if_passed(
        self, registry: ModelRegistry, shadow_report: ShadowReport
    ) -> ModelManifest | None:
        """Swap live scorer weights and promote in registry only if shadow evaluation passed."""
        registry.append_log("shadow_evaluated", shadow_report.model_dump(mode="json"))
        if not shadow_report.passed:
            return None
        promoted = registry.promote(self.shadow_scorer.model_version, shadow_report=shadow_report)
        self.live_scorer.head = self.shadow_scorer.head
        self.live_scorer.model_version = self.shadow_scorer.model_version
        return promoted

    def rollback_live(
        self, registry: ModelRegistry, *, target_version: str | None = None
    ) -> ModelManifest:
        """One-command rollback: restore previous live version and swap scorer weights."""
        restored = registry.rollback(target_version=target_version)
        self.live_scorer.head = registry.load_square_head(restored.model_version)
        self.live_scorer.model_version = restored.model_version
        return restored
