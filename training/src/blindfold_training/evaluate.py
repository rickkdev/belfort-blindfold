"""Fixed held-out evaluation (overall, per-source, per-tenant) and promotion gate."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Literal

import numpy as np
from blindfold_contracts import model_spec
from pydantic import BaseModel, ConfigDict, Field

from .models import Float32Matrix, Float64Array, Int64Array, ScorerModel
from .types import (
    EvaluationReport,
    HeadKind,
    ModelManifest,
    PromotionDecision,
    SliceMetrics,
    TrainingSample,
)


def low_fpr_threshold(labels: Int64Array, scores: Float64Array, cap: float) -> float:
    """Calibrate the lowest threshold meeting the FPR cap on negatives (including ties)."""
    negatives = np.sort(scores[labels == 0])[::-1]
    if negatives.size == 0:
        raise ValueError("Calibration requires at least one negative sample.")
    budget = math.floor(cap * int(negatives.size))
    if budget >= negatives.size:
        return float(np.nextafter(np.float64(negatives[-1]), -np.inf))
    return float(np.nextafter(np.float64(negatives[budget]), np.inf))


def roc_auc(labels: Int64Array, scores: Float64Array) -> float | None:
    """Exact rank-based ROC-AUC with average tie handling; returns None for single-class slices."""
    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]

    # Assign 1-based average ranks for ties.
    n = len(sorted_scores)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[i:j] = avg_rank
        i = j

    pos_rank_sum = float(np.sum(ranks[sorted_labels == 1]))
    u_stat = pos_rank_sum - (n_pos * (n_pos + 1)) / 2.0
    return float(np.clip(u_stat / (n_pos * n_neg), 0.0, 1.0))


def compute_slice_metrics(
    labels: Int64Array, scores: Float64Array, threshold: float
) -> SliceMetrics:
    predicted = scores.astype(np.float64, copy=False) >= threshold
    pos = labels == 1
    neg = ~pos
    tp = int(np.sum(predicted & pos))
    fp = int(np.sum(predicted & neg))
    tn = int(np.sum((~predicted) & neg))
    fn = int(np.sum((~predicted) & pos))
    n_pos = tp + fn
    n_neg = tn + fp
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else None
    recall = (tp / n_pos) if n_pos > 0 else None
    fpr = (fp / n_neg) if n_neg > 0 else None
    return SliceMetrics(
        count=len(labels),
        positives=n_pos,
        negatives=n_neg,
        precision=precision,
        recall=recall,
        fpr=fpr,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        roc_auc=roc_auc(labels, scores),
    )


def evaluate_model(
    model: ScorerModel,
    embeddings: Float32Matrix,
    samples: Sequence[TrainingSample],
    calibration_idx: Sequence[int],
    test_idx: Sequence[int],
    *,
    target_fpr_cap: float = 0.001,
    fixed_threshold: float | None = None,
) -> EvaluationReport:
    """Calibrate threshold on calibration negatives and evaluate on the fixed held-out test set."""
    labels_all = np.array([s.label for s in samples], dtype=np.int64)
    scores_all = model.predict_logits(embeddings)

    if fixed_threshold is not None:
        threshold = float(fixed_threshold)
    else:
        cal = np.asarray(calibration_idx, dtype=np.int64)
        threshold = low_fpr_threshold(labels_all[cal], scores_all[cal], target_fpr_cap)

    test = np.asarray(test_idx, dtype=np.int64)
    overall = compute_slice_metrics(labels_all[test], scores_all[test], threshold)

    source_buckets: dict[str, list[int]] = defaultdict(list)
    tenant_buckets: dict[str, list[int]] = defaultdict(list)
    for idx in test_idx:
        sample = samples[idx]
        source_buckets[sample.source].append(idx)
        if sample.tenant_id is not None:
            tenant_buckets[sample.tenant_id].append(idx)

    by_source = {
        src: compute_slice_metrics(
            labels_all[np.asarray(idxs, dtype=np.int64)],
            scores_all[np.asarray(idxs, dtype=np.int64)],
            threshold,
        )
        for src, idxs in sorted(source_buckets.items())
    }
    by_tenant = {
        tid: compute_slice_metrics(
            labels_all[np.asarray(idxs, dtype=np.int64)],
            scores_all[np.asarray(idxs, dtype=np.int64)],
            threshold,
        )
        for tid, idxs in sorted(tenant_buckets.items())
    }

    return EvaluationReport(
        threshold=threshold,
        target_fpr_cap=target_fpr_cap,
        overall=overall,
        by_source=by_source,
        by_tenant=by_tenant,
    )


class PromotionGateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    primary_metric: Literal["recall", "roc_auc", "precision"] = "recall"
    min_improvement: float = Field(default=0.0, ge=0.0)
    max_fpr_increase: float = Field(default=0.0, ge=0.0)
    max_fpr_cap: float = Field(default=0.01, gt=0.0, le=1.0)
    min_initial_metric: float = Field(default=0.0, ge=0.0, le=1.0)


def _metric_value(
    metrics: SliceMetrics, name: Literal["recall", "roc_auc", "precision"]
) -> float | None:
    if name == "recall":
        return metrics.recall
    if name == "roc_auc":
        return metrics.roc_auc
    return metrics.precision


def check_promotion_gate(
    candidate: ModelManifest,
    current_live: ModelManifest | None,
    *,
    config: PromotionGateConfig | None = None,
) -> PromotionDecision:
    """Promote only if candidate compiles, matches contract, beats live, and keeps FPR <= live."""
    cfg = config or PromotionGateConfig()
    reasons: list[str] = []

    cand_metric = _metric_value(candidate.metrics.overall, cfg.primary_metric)
    cand_fpr = candidate.metrics.overall.fpr
    cur_metric = (
        _metric_value(current_live.metrics.overall, cfg.primary_metric)
        if current_live is not None
        else None
    )
    cur_fpr = current_live.metrics.overall.fpr if current_live is not None else None

    if not candidate.head_kind.is_shippable:
        reasons.append(f"Head kind '{candidate.head_kind.value}' is not shippable to eML.")
    elif candidate.head_kind is not HeadKind.SQUARE_MLP:
        reasons.append(
            f"Head kind '{candidate.head_kind.value}' cannot be promoted to live "
            f"(scorer contract requires '{HeadKind.SQUARE_MLP.value}')."
        )
    elif (
        candidate.input_dim != model_spec.EMBEDDING_DIM
        or candidate.hidden_dim != model_spec.HEAD_HIDDEN_DIM
    ):
        reasons.append(
            f"Head shape {candidate.input_dim}->{candidate.hidden_dim}->1 does not match "
            f"live scorer contract {model_spec.EMBEDDING_DIM}->{model_spec.HEAD_HIDDEN_DIM}->1."
        )

    if not candidate.compile_result.passed:
        reasons.append(
            f"Local eML compile check failed ({candidate.compile_result.status.value}): "
            f"{candidate.compile_result.detail}"
        )

    if candidate.embedder_version != model_spec.EMBEDDER_VERSION:
        reasons.append(
            f"Embedder version {candidate.embedder_version} != "
            f"contract {model_spec.EMBEDDER_VERSION}."
        )

    if cand_fpr is None:
        reasons.append("Candidate held-out evaluation has no negative samples to bound FPR.")
    elif cand_fpr > cfg.max_fpr_cap:
        reasons.append(f"Candidate FPR {cand_fpr:.4f} exceeds max_fpr_cap {cfg.max_fpr_cap:.4f}.")

    if cand_metric is None:
        reasons.append(f"Candidate primary metric '{cfg.primary_metric}' is undefined.")
    elif current_live is None:
        if cand_metric < cfg.min_initial_metric:
            reasons.append(
                f"Initial candidate {cfg.primary_metric} {cand_metric:.4f} < "
                f"min_initial_metric {cfg.min_initial_metric:.4f}."
            )
    else:
        if (
            cur_fpr is not None
            and cand_fpr is not None
            and cand_fpr > cur_fpr + cfg.max_fpr_increase
        ):
            reasons.append(
                f"Candidate raised FPR from {cur_fpr:.4f} to {cand_fpr:.4f} "
                f"(max allowed increase: {cfg.max_fpr_increase:.4f})."
            )
        if cur_metric is not None:
            needed = cur_metric + cfg.min_improvement
            beat = cand_metric > needed if cfg.min_improvement == 0.0 else cand_metric >= needed
            if not beat:
                reasons.append(
                    f"Candidate {cfg.primary_metric} {cand_metric:.4f} did not beat "
                    f"current live {cur_metric:.4f} (min improvement {cfg.min_improvement:.4f})."
                )

    return PromotionDecision(
        promoted=len(reasons) == 0,
        reasons=reasons,
        candidate_version=candidate.model_version,
        current_live_version=current_live.model_version if current_live else None,
        metric_name=cfg.primary_metric,
        candidate_metric=cand_metric,
        current_metric=cur_metric,
        candidate_fpr=cand_fpr,
        current_fpr=cur_fpr,
    )
