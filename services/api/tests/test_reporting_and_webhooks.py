"""Tests for /v1/reports: consent, encryption at rest, dedup, limits, poisoning, webhooks."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta

import httpx
from blindfold_api import (
    SIGNATURE_HEADER,
    ApiSettings,
    PoisoningAlert,
    WebhookDispatcher,
    create_app,
    sign_webhook_payload,
    verify_webhook_signature,
)
from blindfold_contracts.model_spec import DEFAULT_MODEL_VERSION, EMBEDDER_VERSION
from blindfold_contracts.models import (
    Error,
    ReportAccepted,
    ReportPage,
    ReportWebhookEvent,
    SignupResponse,
    Usage,
)
from fastapi.testclient import TestClient


def _reporter_hash(name: str) -> str:
    return hashlib.sha256(name.encode("utf-8")).hexdigest()


def _error_code(res: object) -> str:
    return Error.model_validate(res.json()).error.code  # type: ignore[attr-defined]


def _signup(client: TestClient, email: str) -> tuple[str, dict[str, str]]:
    res = client.post("/v1/signup", json={"email": email, "app_name": "ChatApp"})
    assert res.status_code == 201, res.text
    body = SignupResponse.model_validate(res.json())
    return body.tenant_id, {"Authorization": f"Bearer {body.api_key.secret}"}


def _report_payload(
    message: str = "You won a free prize! Click http://phish.test",
    label: str = "spam",
    consent: bool = True,
    reporter: str = "user-1",
) -> dict[str, object]:
    return {
        "message": message,
        "label": label,
        "consent": consent,
        "reported_at": "2026-12-15T10:00:00Z",
        "client_model_version": DEFAULT_MODEL_VERSION,
        "embedder_version": EMBEDDER_VERSION,
        "reporter_id_hash": _reporter_hash(reporter),
    }


def test_consent_required_rejects_without_storing_or_counting_usage() -> None:
    app = create_app(settings=ApiSettings())
    client = TestClient(app)
    _, headers = _signup(client, "consent@example.com")

    res = client.post("/v1/reports", headers=headers, json=_report_payload(consent=False))
    assert res.status_code == 422
    assert _error_code(res) == "consent_required"

    # Non-boolean truthy values (e.g. "true", 1) must not satisfy literal boolean consent=true
    for bad_consent in ("true", 1):
        payload = _report_payload(consent=True)
        payload["consent"] = bad_consent
        coerced = client.post("/v1/reports", headers=headers, json=payload)
        assert coerced.status_code == 422
        assert _error_code(coerced) == "consent_required"

    page = ReportPage.model_validate(client.get("/v1/reports", headers=headers).json())
    assert page.reports == []
    usage = Usage.model_validate(client.get("/v1/usage", headers=headers).json())
    assert usage.report.used == 0


def test_encryption_at_rest_dedup_pagination_and_tenant_isolation() -> None:
    t0 = datetime(2026, 12, 15, 10, 0, 0, tzinfo=UTC)
    now = [t0]
    app = create_app(settings=ApiSettings(report_retention_days=30), clock=lambda: now[0])
    client = TestClient(app)

    tenant_a, headers_a = _signup(client, "ra@example.com")
    _, headers_b = _signup(client, "rb@example.com")

    secret_phrase = "Unique-Phishing-Payload-987654"
    r1 = client.post(
        "/v1/reports",
        headers=headers_a,
        json=_report_payload(message=f"  {secret_phrase}  ", reporter="u1"),
    )
    assert r1.status_code == 202, r1.text
    acc1 = ReportAccepted.model_validate(r1.json())
    assert acc1.deduplicated is False

    # Plaintext must NOT be stored unencrypted in SQLite.
    raw_row = app.state.store._conn.execute(
        "SELECT message_encrypted FROM reports WHERE report_id = ?", (acc1.report_id,)
    ).fetchone()
    assert raw_row is not None
    assert secret_phrase not in str(raw_row["message_encrypted"])

    # Normalized duplicate (case + whitespace) returns deduplicated=True with original id
    now[0] = t0 + timedelta(seconds=10)
    r2 = client.post(
        "/v1/reports",
        headers=headers_a,
        json=_report_payload(message=secret_phrase.lower() + "\n", reporter="u2"),
    )
    assert r2.status_code == 202
    acc2 = ReportAccepted.model_validate(r2.json())
    assert acc2.deduplicated is True
    assert acc2.report_id == acc1.report_id

    # Tenant B submitting the same text has its own isolated dedup namespace
    r_b = client.post(
        "/v1/reports",
        headers=headers_b,
        json=_report_payload(message=secret_phrase, reporter="ub1"),
    )
    assert r_b.status_code == 202
    acc_b = ReportAccepted.model_validate(r_b.json())
    assert acc_b.deduplicated is False
    assert acc_b.report_id != acc1.report_id

    # Add two more distinct reports for Tenant A and test newest-first cursor pagination
    now[0] = t0 + timedelta(seconds=20)
    client.post(
        "/v1/reports",
        headers=headers_a,
        json=_report_payload(message="Second spam message", label="phishing", reporter="u1"),
    )
    now[0] = t0 + timedelta(seconds=30)
    client.post(
        "/v1/reports",
        headers=headers_a,
        json=_report_payload(message="Third ham message", label="not_spam", reporter="u1"),
    )

    p1 = ReportPage.model_validate(client.get("/v1/reports?limit=2", headers=headers_a).json())
    assert len(p1.reports) == 2
    assert p1.reports[0].message == "Third ham message"
    assert p1.reports[1].message == "Second spam message"
    assert p1.next_cursor is not None

    p2 = ReportPage.model_validate(
        client.get(f"/v1/reports?limit=2&cursor={p1.next_cursor}", headers=headers_a).json()
    )
    assert len(p2.reports) == 1
    assert p2.reports[0].report_id == acc1.report_id
    assert p2.next_cursor is None

    # Invalid cursor rejected with 400
    bad_cur = client.get("/v1/reports?cursor=not-valid-base64!!!", headers=headers_a)
    assert bad_cur.status_code == 400
    assert _error_code(bad_cur) == "invalid_request"

    # Tenant B only sees its own 1 report
    pb = ReportPage.model_validate(client.get("/v1/reports", headers=headers_b).json())
    assert len(pb.reports) == 1
    assert pb.reports[0].report_id == acc_b.report_id

    # Pooled training opt-in defaults to off
    assert app.state.store.export_training_reports(now[0], pooled_only=True) == []
    app.state.store.set_pooled_training_opt_in(tenant_a, True)
    pooled = app.state.store.export_training_reports(now[0], pooled_only=True)
    assert len(pooled) == 3
    assert all(row.tenant_id == tenant_a for row in pooled)

    # Retention window hides and physically purges expired reports from SQLite
    now[0] = t0 + timedelta(days=31)
    expired_page = ReportPage.model_validate(client.get("/v1/reports", headers=headers_a).json())
    assert expired_page.reports == []
    remaining = app.state.store._conn.execute("SELECT COUNT(*) AS cnt FROM reports").fetchone()
    assert int(remaining["cnt"]) == 0


def test_report_rate_limits_and_flood_cap_trust_penalty() -> None:
    # Per-reporter rate limit
    app_rl = create_app(
        settings=ApiSettings(
            report_rpm_per_reporter=2,
            report_rpm_per_key=100,
            report_rpm_per_tenant=100,
            report_rpm_per_ip=100,
        )
    )
    client_rl = TestClient(app_rl)
    _, headers = _signup(client_rl, "rrl@example.com")
    assert (
        client_rl.post("/v1/reports", headers=headers, json=_report_payload("m1")).status_code
        == 202
    )
    assert (
        client_rl.post("/v1/reports", headers=headers, json=_report_payload("m2")).status_code
        == 202
    )
    third = client_rl.post("/v1/reports", headers=headers, json=_report_payload("m3"))
    assert third.status_code == 429
    assert _error_code(third) == "rate_limited"
    assert "retry-after" in third.headers

    # Single-sender flood cap lowers reporter trust score
    app_flood = create_app(
        settings=ApiSettings(
            report_rpm_per_reporter=100,
            report_rpm_per_key=100,
            report_rpm_per_tenant=100,
            report_rpm_per_ip=100,
            flood_cap_per_reporter_window=2,
        )
    )
    client_flood = TestClient(app_flood)
    tenant_id, headers_f = _signup(client_flood, "flood@example.com")
    rhash = _reporter_hash("flooder")
    assert (
        client_flood.post(
            "/v1/reports", headers=headers_f, json=_report_payload("f1", reporter="flooder")
        ).status_code
        == 202
    )
    assert (
        client_flood.post(
            "/v1/reports", headers=headers_f, json=_report_payload("f2", reporter="flooder")
        ).status_code
        == 202
    )
    before = app_flood.state.store.get_reporter_trust(tenant_id, rhash)
    assert before is not None
    assert before.trust_score > 0.7

    blocked = client_flood.post(
        "/v1/reports", headers=headers_f, json=_report_payload("f3", reporter="flooder")
    )
    assert blocked.status_code == 429
    assert _error_code(blocked) == "rate_limited"
    after = app_flood.state.store.get_reporter_trust(tenant_id, rhash)
    assert after is not None
    assert after.flood_violations == 1
    assert after.trust_score < before.trust_score


def test_coordinated_label_flip_poisoning_alert() -> None:
    alerts: list[PoisoningAlert] = []
    app = create_app(
        settings=ApiSettings(
            poisoning_min_conflicting_reporters=2,
            poisoning_min_total_reports=3,
        ),
        on_poisoning_alert=alerts.append,
    )
    client = TestClient(app)
    tenant_id, headers = _signup(client, "poison@example.com")

    msg = "Verify your bank login immediately"
    assert (
        client.post(
            "/v1/reports",
            headers=headers,
            json=_report_payload(msg, label="phishing", reporter="r1"),
        ).status_code
        == 202
    )
    assert (
        client.post(
            "/v1/reports",
            headers=headers,
            json=_report_payload(msg, label="phishing", reporter="r2"),
        ).status_code
        == 202
    )
    assert alerts == []

    # Coordinated conflicting label from another reporter triggers alert
    assert (
        client.post(
            "/v1/reports",
            headers=headers,
            json=_report_payload(msg, label="not_spam", reporter="r3"),
        ).status_code
        == 202
    )
    assert len(alerts) == 1
    assert alerts[0].tenant_id == tenant_id
    assert alerts[0].label_counts == {"phishing": 2, "not_spam": 1}
    assert alerts[0].distinct_reporters == 3

    stored_alerts = app.state.store.list_poisoning_alerts(tenant_id)
    assert len(stored_alerts) == 1
    trust_r3 = app.state.store.get_reporter_trust(tenant_id, _reporter_hash("r3"))
    assert trust_r3 is not None
    assert trust_r3.flip_violations == 1
    assert trust_r3.trust_score < 0.7

    # Consistent reporter r1 repeating its original label must NOT be penalized
    r1_before = app.state.store.get_reporter_trust(tenant_id, _reporter_hash("r1"))
    assert r1_before is not None
    assert (
        client.post(
            "/v1/reports",
            headers=headers,
            json=_report_payload(msg, label="phishing", reporter="r1"),
        ).status_code
        == 202
    )
    r1_after = app.state.store.get_reporter_trust(tenant_id, _reporter_hash("r1"))
    assert r1_after is not None
    assert r1_after.flip_violations == 0
    assert r1_after.trust_score >= r1_before.trust_score

    # Reporter flipping phishing -> not_spam -> phishing must be penalized on the reversal too
    assert (
        client.post(
            "/v1/reports",
            headers=headers,
            json=_report_payload(msg, label="not_spam", reporter="r1"),
        ).status_code
        == 202
    )
    r1_flipped = app.state.store.get_reporter_trust(tenant_id, _reporter_hash("r1"))
    assert r1_flipped is not None
    assert r1_flipped.flip_violations == 1

    assert (
        client.post(
            "/v1/reports",
            headers=headers,
            json=_report_payload(msg, label="phishing", reporter="r1"),
        ).status_code
        == 202
    )
    r1_reversed = app.state.store.get_reporter_trust(tenant_id, _reporter_hash("r1"))
    assert r1_reversed is not None
    assert r1_reversed.flip_violations == 2
    assert r1_reversed.trust_score < r1_flipped.trust_score


def test_webhook_signing_verification_and_delivery() -> None:
    secret = "whsec_test_secret_123"
    body = b'{"hello":"world"}'
    sig = sign_webhook_payload(secret, body, timestamp=1_700_000_000)
    assert verify_webhook_signature(secret, sig, body, now_unix=1_700_000_050) is True
    assert verify_webhook_signature("wrong_secret", sig, body, now_unix=1_700_000_050) is False
    assert (
        verify_webhook_signature(secret, sig, b'{"hello":"tampered"}', now_unix=1_700_000_050)
        is False
    )
    assert (
        verify_webhook_signature(secret, sig, body, now_unix=1_700_001_000, tolerance_seconds=300)
        is False
    )
    assert verify_webhook_signature(secret, "bad-header", body, now_unix=1_700_000_050) is False

    delivered: list[tuple[str, str, bytes]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        delivered.append(
            (str(request.url), request.headers.get(SIGNATURE_HEADER, ""), request.content)
        )
        return httpx.Response(200, json={"ok": True})

    now = datetime(2026, 12, 15, 12, 0, 0, tzinfo=UTC)
    app = create_app(
        settings=ApiSettings(),
        webhook_dispatcher=WebhookDispatcher(transport=httpx.MockTransport(handler)),
        clock=lambda: now,
    )
    client = TestClient(app)
    tenant_a, headers_a = _signup(client, "wh_a@example.com")
    _, headers_b = _signup(client, "wh_b@example.com")

    app.state.store.set_webhook(tenant_a, "https://tenant-a.test/hooks", secret, now)

    # Tenant A report triggers signed webhook
    res_a = client.post("/v1/reports", headers=headers_a, json=_report_payload("Webhook test spam"))
    assert res_a.status_code == 202
    assert len(delivered) == 1
    url, sig_header, raw = delivered[0]
    assert url == "https://tenant-a.test/hooks"
    assert verify_webhook_signature(secret, sig_header, raw, now_unix=int(now.timestamp())) is True
    event = ReportWebhookEvent.model_validate(json.loads(raw.decode("utf-8")))
    assert event.tenant_id == tenant_a
    assert event.report.message == "Webhook test spam"

    # Duplicate report does not re-trigger webhook
    assert (
        client.post(
            "/v1/reports", headers=headers_a, json=_report_payload("webhook test spam")
        ).status_code
        == 202
    )
    assert len(delivered) == 1

    # Tenant B report never triggers Tenant A's webhook
    assert (
        client.post(
            "/v1/reports", headers=headers_b, json=_report_payload("Tenant B report")
        ).status_code
        == 202
    )
    assert len(delivered) == 1
