"""Blindfold public scoring and reporting API."""

from .app import ApiError, app, create_app
from .config import ApiSettings
from .ratelimit import RateLimitDecision, SlidingWindowRateLimiter
from .reporting import (
    ConsentRequiredError,
    ReporterFloodError,
    ReportingService,
    ReportSubmissionOutcome,
)
from .scorer_client import HttpScorerClient, LocalMockScorerClient, ScorerClient, ScorerError
from .store import (
    ApiStore,
    PoisoningAlert,
    ReporterTrustRecord,
    TrainingReportRow,
    WebhookConfig,
)
from .webhooks import (
    SIGNATURE_HEADER,
    WebhookDeliveryResult,
    WebhookDispatcher,
    sign_webhook_payload,
    verify_webhook_signature,
)

__all__ = [
    "SIGNATURE_HEADER",
    "ApiError",
    "ApiSettings",
    "ApiStore",
    "ConsentRequiredError",
    "HttpScorerClient",
    "LocalMockScorerClient",
    "PoisoningAlert",
    "RateLimitDecision",
    "ReportSubmissionOutcome",
    "ReporterFloodError",
    "ReporterTrustRecord",
    "ReportingService",
    "ScorerClient",
    "ScorerError",
    "SlidingWindowRateLimiter",
    "TrainingReportRow",
    "WebhookConfig",
    "WebhookDeliveryResult",
    "WebhookDispatcher",
    "app",
    "create_app",
    "sign_webhook_payload",
    "verify_webhook_signature",
]
