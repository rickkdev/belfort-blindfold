"""Reporting subsystem internals (Agent 5): consent, dedup, trust, poisoning alerts, webhooks."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta

from blindfold_contracts.models import ReportAccepted, ReportRequest

from .config import ApiSettings
from .crypto import normalized_text_hash
from .store import ApiStore, PoisoningAlert, ReporterTrustRecord
from .webhooks import WebhookDeliveryResult, WebhookDispatcher

logger = logging.getLogger(__name__)

DEFAULT_INITIAL_TRUST = 0.7
MIN_TRUST = 0.05
MAX_TRUST = 1.0


class ConsentRequiredError(Exception):
    pass


class ReporterFloodError(Exception):
    def __init__(self, retry_after: int) -> None:
        super().__init__("Reporter flood limit exceeded")
        self.retry_after = retry_after


@dataclass(frozen=True)
class ReportSubmissionOutcome:
    accepted: ReportAccepted
    poisoning_alert: PoisoningAlert | None
    webhook_result: WebhookDeliveryResult | None


class ReportingService:
    """Owns everything behind ``/v1/reports``."""

    def __init__(
        self,
        store: ApiStore,
        settings: ApiSettings,
        webhook_dispatcher: WebhookDispatcher | None = None,
        on_poisoning_alert: Callable[[PoisoningAlert], None] | None = None,
    ) -> None:
        self._store = store
        self._settings = settings
        self._webhooks = webhook_dispatcher or WebhookDispatcher(
            timeout_seconds=settings.webhook_timeout_seconds
        )
        self._on_poisoning_alert = on_poisoning_alert

    def _current_trust(
        self,
        tenant_id: str,
        reporter_id_hash: str,
        now: datetime,
    ) -> ReporterTrustRecord:
        existing = self._store.get_reporter_trust(tenant_id, reporter_id_hash)
        if existing is not None:
            return existing
        return ReporterTrustRecord(
            tenant_id=tenant_id,
            reporter_id_hash=reporter_id_hash,
            trust_score=DEFAULT_INITIAL_TRUST,
            total_reports=0,
            flood_violations=0,
            flip_violations=0,
            updated_at=now,
        )

    def submit_report(
        self,
        tenant_id: str,
        req: ReportRequest,
        now: datetime,
    ) -> ReportSubmissionOutcome:
        if not req.consent:
            raise ConsentRequiredError("Reports require consent=true")

        # Single-sender flood protection
        flood_since = now - timedelta(seconds=self._settings.flood_window_seconds)
        recent_count = self._store.count_reporter_observations(
            tenant_id, req.reporter_id_hash, flood_since
        )
        trust = self._current_trust(tenant_id, req.reporter_id_hash, now)
        if recent_count >= self._settings.flood_cap_per_reporter_window:
            penalized = ReporterTrustRecord(
                tenant_id=tenant_id,
                reporter_id_hash=req.reporter_id_hash,
                trust_score=max(MIN_TRUST, round(trust.trust_score * 0.5, 4)),
                total_reports=trust.total_reports,
                flood_violations=trust.flood_violations + 1,
                flip_violations=trust.flip_violations,
                updated_at=now,
            )
            self._store.upsert_reporter_trust(penalized)
            raise ReporterFloodError(retry_after=self._settings.flood_window_seconds)

        # Record observation for flood and coordinated label-flip detection
        text_hash = normalized_text_hash(req.message)
        self._store.record_observation(
            tenant_id=tenant_id,
            normalized_hash=text_hash,
            label=req.label,
            reporter_id_hash=req.reporter_id_hash,
            now=now,
        )

        # Check for coordinated label flips (poisoning)
        alert = self._check_label_flip(tenant_id, text_hash, now)
        if alert is not None:
            next_trust_score = max(MIN_TRUST, round(trust.trust_score * 0.6, 4))
            flip_violations = trust.flip_violations + 1
        else:
            next_trust_score = min(MAX_TRUST, round(trust.trust_score + 0.02, 4))
            flip_violations = trust.flip_violations

        updated_trust = ReporterTrustRecord(
            tenant_id=tenant_id,
            reporter_id_hash=req.reporter_id_hash,
            trust_score=next_trust_score,
            total_reports=trust.total_reports + 1,
            flood_violations=trust.flood_violations,
            flip_violations=flip_violations,
            updated_at=now,
        )
        self._store.upsert_reporter_trust(updated_trust)

        insert = self._store.store_report(
            tenant_id=tenant_id,
            req=req,
            now=now,
            retention_days=self._settings.report_retention_days,
            trust_weight=updated_trust.trust_score,
        )

        webhook_result: WebhookDeliveryResult | None = None
        if not insert.deduplicated:
            webhook_cfg = self._store.get_webhook(tenant_id)
            if webhook_cfg is not None and webhook_cfg.enabled:
                webhook_result = self._webhooks.send_report_created(webhook_cfg, insert.report, now)

        accepted = ReportAccepted(
            report_id=insert.report.report_id,
            deduplicated=insert.deduplicated,
            received_at=insert.report.received_at,
        )
        return ReportSubmissionOutcome(
            accepted=accepted,
            poisoning_alert=alert,
            webhook_result=webhook_result,
        )

    def _check_label_flip(
        self,
        tenant_id: str,
        normalized_hash: str,
        now: datetime,
    ) -> PoisoningAlert | None:
        since = now - timedelta(seconds=self._settings.poisoning_flip_window_seconds)
        observations = self._store.get_text_observations(tenant_id, normalized_hash, since)
        if len(observations) < self._settings.poisoning_min_total_reports:
            return None

        label_counts = Counter(label for label, _ in observations)
        if len(label_counts) < 2:
            return None

        distinct_reporters = {reporter for _, reporter in observations}
        if len(distinct_reporters) < self._settings.poisoning_min_conflicting_reporters:
            return None

        alert = self._store.save_poisoning_alert(
            tenant_id=tenant_id,
            normalized_hash=normalized_hash,
            label_counts=dict(label_counts),
            distinct_reporters=len(distinct_reporters),
            total_observations=len(observations),
            now=now,
        )
        logger.warning(
            "poisoning_alert alert_id=%s tenant_id=%s text_hash=%s labels=%s reporters=%d",
            alert.alert_id,
            alert.tenant_id,
            alert.normalized_text_hash,
            alert.label_counts,
            alert.distinct_reporters,
        )
        if self._on_poisoning_alert is not None:
            self._on_poisoning_alert(alert)
        return alert
