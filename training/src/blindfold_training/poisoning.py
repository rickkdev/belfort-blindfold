"""Poisoning defenses for consented tenant reports.

Defenses implemented:
1. Reporter trust weighting: per-reporter trust score in [0, 1] used as training sample weight;
   reporters below `min_trust_weight` are dropped.
2. Per-reporter report caps: limits how many reports a single reporter can contribute to a
   training snapshot so one compromised account cannot flood the dataset.
3. Sudden label-flip detection:
   - Single-reporter flip: same reporter submits conflicting labels for the same normalized text.
   - Coordinated label flip: a normalized text hash with an established prior label suddenly
     receives a surge of opposite-label reports. Flagged samples are quarantined and alerted.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from .types import PoisoningAlert, PoisoningAlertKind, PoisoningSummary, TrainingSample


class PoisoningDefenseConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_reports_per_reporter: int = Field(default=50, ge=1)
    default_trust_score: float = Field(default=0.5, ge=0.0, le=1.0)
    min_trust_weight: float = Field(default=0.1, ge=0.0, le=1.0)
    flip_min_prior_count: int = Field(default=3, ge=1)
    flip_surge_ratio: float = Field(default=0.5, gt=0.0, le=1.0)
    reporter_flip_penalty: float = Field(default=0.25, ge=0.0, le=1.0)


class ReporterTrustStore:
    """Tracks trust scores in [0.0, 1.0] keyed by `reporter_id_hash`."""

    def __init__(
        self,
        scores: Mapping[str, float] | None = None,
        *,
        default_score: float = 0.5,
    ) -> None:
        self.default_score = default_score
        self._scores: dict[str, float] = {
            k: min(1.0, max(0.0, float(v))) for k, v in (scores or {}).items()
        }

    def get(self, reporter_id_hash: str) -> float:
        return self._scores.get(reporter_id_hash, self.default_score)

    def set(self, reporter_id_hash: str, score: float) -> float:
        clamped = min(1.0, max(0.0, float(score)))
        self._scores[reporter_id_hash] = clamped
        return clamped

    def record_outcome(self, reporter_id_hash: str, *, agreed: bool, step: float = 0.05) -> float:
        current = self.get(reporter_id_hash)
        updated = current + step if agreed else current - 2.0 * step
        return self.set(reporter_id_hash, updated)

    def penalize(self, reporter_id_hash: str, penalty: float) -> float:
        return self.set(reporter_id_hash, self.get(reporter_id_hash) - penalty)

    def snapshot(self) -> dict[str, float]:
        return dict(sorted(self._scores.items()))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.snapshot(), indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, *, default_score: float = 0.5) -> ReporterTrustStore:
        if not path.exists():
            return cls(default_score=default_score)
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(scores=raw, default_score=default_score)


def apply_poisoning_defenses(
    samples: Sequence[TrainingSample],
    *,
    config: PoisoningDefenseConfig | None = None,
    trust_store: ReporterTrustStore | None = None,
    prior_label_counts: Mapping[str, Mapping[int, int]] | None = None,
    now: datetime | None = None,
) -> tuple[list[TrainingSample], PoisoningSummary]:
    """Filter and weight tenant report samples; non-report samples pass through unchanged.

    `prior_label_counts` maps `text_hash -> {0: count_not_spam, 1: count_spam}` from previous
    training snapshots to detect sudden coordinated label flips.
    """
    cfg = config or PoisoningDefenseConfig()
    store = trust_store or ReporterTrustStore(default_score=cfg.default_trust_score)
    timestamp = now or datetime.now(UTC)
    prior = prior_label_counts or {}

    passthrough: list[TrainingSample] = []
    reports: list[TrainingSample] = []
    for sample in samples:
        if sample.source == "tenant_reports" and sample.reporter_id_hash is not None:
            reports.append(sample)
        else:
            passthrough.append(sample)

    summary = PoisoningSummary(total_reports=len(reports))
    alerts: list[PoisoningAlert] = []

    # 1. Detect single-reporter label flips on the same normalized text hash.
    reporter_text_labels: dict[tuple[str, str], set[int]] = defaultdict(set)
    for rec in reports:
        assert rec.reporter_id_hash is not None
        reporter_text_labels[(rec.reporter_id_hash, rec.text_hash)].add(rec.label)

    flipped_reporter_keys: set[tuple[str, str]] = set()
    for (reporter_hash, text_hash), label_set in sorted(reporter_text_labels.items()):
        if len(label_set) > 1:
            flipped_reporter_keys.add((reporter_hash, text_hash))
            store.penalize(reporter_hash, cfg.reporter_flip_penalty)
            alerts.append(
                PoisoningAlert(
                    kind=PoisoningAlertKind.REPORTER_LABEL_FLIP,
                    severity="high",
                    detail="Reporter submitted conflicting labels for the same normalized message.",
                    reporter_id_hash=reporter_hash,
                    text_hash=text_hash,
                    detected_at=timestamp,
                )
            )

    # 2. Detect coordinated label flips against prior established consensus.
    current_label_counts: dict[str, Counter[int]] = defaultdict(Counter)
    for rec in reports:
        assert rec.reporter_id_hash is not None
        if (rec.reporter_id_hash, rec.text_hash) not in flipped_reporter_keys:
            current_label_counts[rec.text_hash][rec.label] += 1

    coordinated_flip_hashes: set[str] = set()
    for text_hash, cur_counts in sorted(current_label_counts.items()):
        hist = prior.get(text_hash)
        if not hist:
            continue
        hist_0 = int(hist.get(0, 0))
        hist_1 = int(hist.get(1, 0))
        hist_total = hist_0 + hist_1
        if hist_total < cfg.flip_min_prior_count or hist_0 == hist_1:
            continue
        prior_majority = 1 if hist_1 > hist_0 else 0
        opposite = 1 - prior_majority
        cur_total = cur_counts[0] + cur_counts[1]
        if cur_total > 0 and (cur_counts[opposite] / cur_total) >= cfg.flip_surge_ratio:
            coordinated_flip_hashes.add(text_hash)
            alerts.append(
                PoisoningAlert(
                    kind=PoisoningAlertKind.COORDINATED_LABEL_FLIP,
                    severity="high",
                    detail=(
                        f"Sudden label flip on text_hash={text_hash[:12]}: "
                        f"prior majority={prior_majority} ({hist_total} reports), "
                        f"new opposite={cur_counts[opposite]}/{cur_total}."
                    ),
                    text_hash=text_hash,
                    detected_at=timestamp,
                )
            )

    # 3. Enforce per-reporter caps and trust weighting (oldest reports kept first).
    def _sort_key(sample: TrainingSample) -> tuple[datetime, str]:
        return (sample.reported_at or timestamp, sample.text_hash)

    per_reporter_kept: Counter[str] = Counter()
    capped_reporters_alerted: set[str] = set()
    low_trust_alerted: set[str] = set()
    retained_reports: list[TrainingSample] = []

    for rec in sorted(reports, key=_sort_key):
        assert rec.reporter_id_hash is not None
        reporter_hash = rec.reporter_id_hash

        if (reporter_hash, rec.text_hash) in flipped_reporter_keys or (
            rec.text_hash in coordinated_flip_hashes
        ):
            summary.quarantined_flips += 1
            continue

        trust = store.get(reporter_hash)
        if trust < cfg.min_trust_weight:
            summary.low_trust_dropped += 1
            if reporter_hash not in low_trust_alerted:
                low_trust_alerted.add(reporter_hash)
                alerts.append(
                    PoisoningAlert(
                        kind=PoisoningAlertKind.LOW_TRUST_DROPPED,
                        severity="warning",
                        detail=f"Dropped reports from low-trust reporter (trust={trust:.2f}).",
                        reporter_id_hash=reporter_hash,
                        detected_at=timestamp,
                    )
                )
            continue

        if per_reporter_kept[reporter_hash] >= cfg.max_reports_per_reporter:
            summary.capped_reports += 1
            if reporter_hash not in capped_reporters_alerted:
                capped_reporters_alerted.add(reporter_hash)
                alerts.append(
                    PoisoningAlert(
                        kind=PoisoningAlertKind.REPORTER_CAP_EXCEEDED,
                        severity="warning",
                        detail=(
                            f"Reporter exceeded cap of {cfg.max_reports_per_reporter} reports; "
                            "excess reports dropped."
                        ),
                        reporter_id_hash=reporter_hash,
                        detected_at=timestamp,
                    )
                )
            continue

        per_reporter_kept[reporter_hash] += 1
        retained_reports.append(rec.model_copy(update={"weight": rec.weight * trust}))

    summary.retained_reports = len(retained_reports)
    summary.alerts = alerts
    return passthrough + retained_reports, summary
