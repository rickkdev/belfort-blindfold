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
from .store import ApiStore, PoisoningAlert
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
        if recent_count >= self._settings.flood_cap_per_reporter_window:
            self._store.update_reporter_trust(
                tenant_id=tenant_id,
                reporter_id_hash=req.reporter_id_hash,
                now=now,
                initial_trust=DEFAULT_INITIAL_TRUST,
                min_trust=MIN_TRUST,
                max_trust=MAX_TRUST,
                is_flood=True,
            )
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
        alert, reporter_flipped = self._check_label_flip(
            tenant_id, text_hash, req.label.value, req.reporter_id_hash, now
        )
        updated_trust = self._store.update_reporter_trust(
            tenant_id=tenant_id,
            reporter_id_hash=req.reporter_id_hash,
            now=now,
            initial_trust=DEFAULT_INITIAL_TRUST,
            min_trust=MIN_TRUST,
            max_trust=MAX_TRUST,
            is_flip=reporter_flipped,
        )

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
        current_label: str,
        reporter_id_hash: str,
        now: datetime,
    ) -> tuple[PoisoningAlert | None, bool]:
        since = now - timedelta(seconds=self._settings.poisoning_flip_window_seconds)
        observations = self._store.get_text_observations(tenant_id, normalized_hash, since)
        if len(observations) < self._settings.poisoning_min_total_reports:
            return None, False

        label_counts = Counter(label for label, _ in observations)
        if len(label_counts) < 2:
            return None, False

        distinct_reporters = {reporter for _, reporter in observations}
        if len(distinct_reporters) < self._settings.poisoning_min_conflicting_reporters:
            return None, False

        # Only penalize a reporter who flipped their own prior label or disagrees with the
        # earliest recorded label for this text; consistent reporters keep their trust.
        earliest_label = observations[0][0]
        prior_own_labels = {lbl for lbl, rep in observations[:-1] if rep == reporter_id_hash}
        reporter_flipped = (current_label != earliest_label) or (
            bool(prior_own_labels) and current_label not in prior_own_labels
        )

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
        return alert, reporter_flipped
