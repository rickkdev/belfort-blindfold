"""Signed webhook payload generation, verification, and delivery.

Matches ``webhooks.reportCreated`` in ``contracts/openapi.yaml``:
``Blindfold-Signature: t=<unix>,v1=<hex>`` where
``v1 = HMAC-SHA256(secret, "<t>.<raw body>")``.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime

import httpx
from blindfold_contracts.models import ReportWebhookEvent, StoredReport

from .crypto import new_event_id
from .store import WebhookConfig

logger = logging.getLogger(__name__)

SIGNATURE_HEADER = "Blindfold-Signature"
_SIGNATURE_RE = re.compile(r"^t=(\d+),v1=([0-9a-f]{64})$")


def sign_webhook_payload(secret: str, raw_body: bytes, timestamp: int | None = None) -> str:
    """Compute the ``Blindfold-Signature`` header value for ``raw_body``."""
    ts = int(time.time()) if timestamp is None else timestamp
    signed_payload = f"{ts}.".encode("ascii") + raw_body
    digest = hmac.new(secret.encode("utf-8"), signed_payload, hashlib.sha256).hexdigest()
    return f"t={ts},v1={digest}"


def verify_webhook_signature(
    secret: str,
    signature_header: str,
    raw_body: bytes,
    now_unix: int | None = None,
    tolerance_seconds: int = 300,
) -> bool:
    """Verify a ``Blindfold-Signature`` header in constant time."""
    match = _SIGNATURE_RE.match(signature_header.strip())
    if not match:
        return False
    ts = int(match.group(1))
    provided_sig = match.group(2)
    current = int(time.time()) if now_unix is None else now_unix
    if abs(current - ts) > tolerance_seconds:
        return False
    signed_payload = f"{ts}.".encode("ascii") + raw_body
    expected_sig = hmac.new(secret.encode("utf-8"), signed_payload, hashlib.sha256).hexdigest()
    return hmac.compare_digest(provided_sig, expected_sig)


@dataclass(frozen=True)
class WebhookDeliveryResult:
    delivered: bool
    status_code: int | None
    event_id: str
    error: str | None = None


class WebhookDispatcher:
    """Delivers signed ``report.created`` webhook events to a tenant's endpoint."""

    def __init__(
        self,
        timeout_seconds: float = 5.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._timeout = timeout_seconds
        self._transport = transport

    def send_report_created(
        self,
        config: WebhookConfig,
        report: StoredReport,
        now: datetime,
    ) -> WebhookDeliveryResult:
        event = ReportWebhookEvent(
            event_id=new_event_id(),
            type="report.created",
            created_at=now,
            tenant_id=config.tenant_id,
            report=report,
        )
        raw_body = event.model_dump_json().encode("utf-8")
        signature = sign_webhook_payload(config.secret, raw_body, int(now.timestamp()))
        headers = {
            "Content-Type": "application/json",
            SIGNATURE_HEADER: signature,
        }
        try:
            with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
                response = client.post(config.url, content=raw_body, headers=headers)
            ok = 200 <= response.status_code < 300
            return WebhookDeliveryResult(
                delivered=ok,
                status_code=response.status_code,
                event_id=event.event_id,
                error=None if ok else f"HTTP {response.status_code}",
            )
        except httpx.HTTPError as exc:
            logger.warning(
                "webhook_delivery_failed tenant_id=%s event_id=%s error=%s",
                config.tenant_id,
                event.event_id,
                type(exc).__name__,
            )
            return WebhookDeliveryResult(
                delivered=False,
                status_code=None,
                event_id=event.event_id,
                error=str(exc),
            )
