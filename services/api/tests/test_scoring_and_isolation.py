"""Tests for /v1/score, /v1/key-sets, /v1/models, /v1/usage, limits, and privacy invariants."""

from __future__ import annotations

import logging
import math
import random
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from blindfold_api import (
    ApiSettings,
    HttpScorerClient,
    LocalMockScorerClient,
    create_app,
)
from blindfold_contracts import limits
from blindfold_contracts import mock_ciphertext as mc
from blindfold_contracts.model_spec import DEFAULT_MODEL_VERSION, EMBEDDING_DIM
from blindfold_contracts.models import (
    Error,
    Health,
    KeySet,
    ModelList,
    ScoreResponse,
    SignupResponse,
    Usage,
)
from blindfold_mock_eml import MockEmlScorer, SquareHead
from fastapi.testclient import TestClient


def _embedding(seed: int) -> list[float]:
    rng = random.Random(seed)
    raw = [rng.gauss(0.0, 1.0) for _ in range(EMBEDDING_DIM)]
    norm = math.sqrt(sum(v * v for v in raw))
    return [v / norm for v in raw]


def _error_code(res: object) -> str:
    return Error.model_validate(res.json()).error.code  # type: ignore[attr-defined]


def _signup_headers(client: TestClient, email: str) -> tuple[str, dict[str, str]]:
    res = client.post("/v1/signup", json={"email": email, "app_name": "App"})
    assert res.status_code == 201, res.text
    body = SignupResponse.model_validate(res.json())
    return body.tenant_id, {"Authorization": f"Bearer {body.api_key.secret}"}


def _register_key_set(client: TestClient, headers: dict[str, str], seed: bytes) -> str:
    res = client.post(
        "/v1/key-sets",
        headers=headers,
        json={
            "model_version": DEFAULT_MODEL_VERSION,
            "mock_evaluation_key": mc.evaluation_key_b64(seed),
        },
    )
    assert res.status_code == 201, res.text
    return KeySet.model_validate(res.json()).key_set_id


def test_score_round_trip_usage_and_no_ciphertext_logging(
    caplog: pytest.LogCaptureFixture,
) -> None:
    head = SquareHead.seeded(11)
    app = create_app(
        settings=ApiSettings(),
        scorer=LocalMockScorerClient(MockEmlScorer(head=head)),
    )
    client = TestClient(app)

    health = Health.model_validate(client.get("/v1/health").json())
    assert health.status == "ok"
    assert health.scorer_backend == "mock"

    tenant_id, headers = _signup_headers(client, "scorer@example.com")
    models = ModelList.model_validate(client.get("/v1/models", headers=headers).json())
    assert models.live_model_version == DEFAULT_MODEL_VERSION

    seed = mc.generate_seed()
    key_set_id = _register_key_set(client, headers, seed)
    features = _embedding(42)
    ciphertext_b64 = mc.to_b64(mc.encrypt(seed, features))

    with caplog.at_level(logging.DEBUG, logger="blindfold_api"):
        res = client.post(
            "/v1/score",
            headers=headers,
            json={
                "model_version": DEFAULT_MODEL_VERSION,
                "key_set_id": key_set_id,
                "ciphertext_encoding": "mock-v1",
                "ciphertext": ciphertext_b64,
            },
        )
    assert res.status_code == 200, res.text
    assert "ratelimit-limit" in res.headers
    assert "ratelimit-remaining" in res.headers
    assert "ratelimit-reset" in res.headers

    scored = ScoreResponse.model_validate(res.json())
    (logit,) = mc.decrypt(seed, mc.from_b64(scored.ciphertext), expected_kind=mc.Kind.OUTPUT)
    assert logit == pytest.approx(head.logit(features), abs=1e-12)
    prob = 1.0 / (1.0 + math.exp(-logit))
    assert 0.0 < prob < 1.0

    # Privacy invariant: neither request nor response ciphertext appears in logs or DB.
    full_logs = "\n".join(record.getMessage() for record in caplog.records)
    assert ciphertext_b64 not in full_logs
    assert scored.ciphertext not in full_logs
    dump = "\n".join(app.state.store._conn.iterdump())
    assert ciphertext_b64 not in dump
    assert scored.ciphertext not in dump

    usage = Usage.model_validate(client.get("/v1/usage", headers=headers).json())
    assert usage.tenant_id == tenant_id
    assert usage.score.used == 1
    assert usage.score.limit == 10_000


def test_tenant_isolation_on_key_sets_and_usage() -> None:
    client = TestClient(create_app(settings=ApiSettings()))
    _, headers_a = _signup_headers(client, "ta@example.com")
    _, headers_b = _signup_headers(client, "tb@example.com")

    seed_a = mc.generate_seed()
    ks_a = _register_key_set(client, headers_a, seed_a)
    blob = mc.to_b64(mc.encrypt(seed_a, _embedding(1)))

    # Tenant B cannot score against Tenant A's key_set_id
    res = client.post(
        "/v1/score",
        headers=headers_b,
        json={
            "model_version": DEFAULT_MODEL_VERSION,
            "key_set_id": ks_a,
            "ciphertext_encoding": "mock-v1",
            "ciphertext": blob,
        },
    )
    assert res.status_code == 404
    assert _error_code(res) == "not_found"

    # Tenant B's usage was not incremented
    usage_b = Usage.model_validate(client.get("/v1/usage", headers=headers_b).json())
    assert usage_b.score.used == 0


def test_score_rate_limit_and_free_tier_quota() -> None:
    # Test per-key rate limit
    client_rl = TestClient(create_app(settings=ApiSettings(score_rpm_per_key=2)))
    _, headers = _signup_headers(client_rl, "rl@example.com")
    seed = mc.generate_seed()
    ks = _register_key_set(client_rl, headers, seed)
    payload = {
        "model_version": DEFAULT_MODEL_VERSION,
        "key_set_id": ks,
        "ciphertext_encoding": "mock-v1",
        "ciphertext": mc.to_b64(mc.encrypt(seed, _embedding(2))),
    }
    assert client_rl.post("/v1/score", headers=headers, json=payload).status_code == 200
    assert client_rl.post("/v1/score", headers=headers, json=payload).status_code == 200
    third = client_rl.post("/v1/score", headers=headers, json=payload)
    assert third.status_code == 429
    assert _error_code(third) == "rate_limited"
    assert "retry-after" in third.headers

    # Test monthly free-tier quota (2 hours before next UTC month -> Retry-After: 7200)
    quota_now = datetime(2026, 12, 31, 22, 0, 0, tzinfo=UTC)
    client_q = TestClient(
        create_app(
            settings=ApiSettings(free_tier_score_limit=1, score_rpm_per_key=100),
            clock=lambda: quota_now,
        )
    )
    _, headers_q = _signup_headers(client_q, "quota@example.com")
    ks_q = _register_key_set(client_q, headers_q, seed)
    payload_q = {**payload, "key_set_id": ks_q}
    assert client_q.post("/v1/score", headers=headers_q, json=payload_q).status_code == 200
    over = client_q.post("/v1/score", headers=headers_q, json=payload_q)
    assert over.status_code == 429
    assert _error_code(over) == "quota_exceeded"
    assert over.headers["retry-after"] == "7200"


def test_score_error_codes_and_payload_limits() -> None:
    now = datetime(2026, 12, 15, 10, 0, 0, tzinfo=UTC)
    current = [now]
    client = TestClient(
        create_app(
            settings=ApiSettings(key_set_ttl_seconds=60),
            clock=lambda: current[0],
        )
    )
    _, headers = _signup_headers(client, "errs@example.com")
    seed = mc.generate_seed()
    ks = _register_key_set(client, headers, seed)
    good_ct = mc.to_b64(mc.encrypt(seed, _embedding(5)))

    # Model version mismatch
    mismatch = client.post(
        "/v1/score",
        headers=headers,
        json={
            "model_version": "square384@9.9.9",
            "key_set_id": ks,
            "ciphertext_encoding": "mock-v1",
            "ciphertext": good_ct,
        },
    )
    assert mismatch.status_code == 409
    assert _error_code(mismatch) == "model_version_mismatch"

    # Malformed base64 ciphertext
    bad_b64 = client.post(
        "/v1/score",
        headers=headers,
        json={
            "model_version": DEFAULT_MODEL_VERSION,
            "key_set_id": ks,
            "ciphertext_encoding": "mock-v1",
            "ciphertext": "not*base64",
        },
    )
    assert bad_b64.status_code == 422
    assert _error_code(bad_b64) == "invalid_ciphertext"

    # Chunked oversized body rejected with 413
    def chunks() -> Iterator[bytes]:
        for _ in range(4):
            yield b"x" * limits.MAX_DEFAULT_REQUEST_BYTES

    too_big = client.post("/v1/key-sets", headers=headers, content=chunks())
    assert too_big.status_code == 413
    assert _error_code(too_big) == "payload_too_large"

    # Expired key set returns 409 key_set_not_ready
    current[0] = now + timedelta(seconds=61)
    expired = client.post(
        "/v1/score",
        headers=headers,
        json={
            "model_version": DEFAULT_MODEL_VERSION,
            "key_set_id": ks,
            "ciphertext_encoding": "mock-v1",
            "ciphertext": good_ct,
        },
    )
    assert expired.status_code == 409
    assert _error_code(expired) == "key_set_not_ready"


def test_unreachable_remote_scorer_returns_503_and_degraded_health() -> None:
    def failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    remote = HttpScorerClient(
        base_url="http://scorer.invalid",
        transport=httpx.MockTransport(failing_handler),
    )
    client = TestClient(create_app(settings=ApiSettings(), scorer=remote))

    health = Health.model_validate(client.get("/v1/health").json())
    assert health.status == "degraded"

    _, headers = _signup_headers(client, "down@example.com")
    res = client.get("/v1/models", headers=headers)
    assert res.status_code == 503
    assert _error_code(res) == "scorer_unavailable"
    assert "retry-after" in res.headers


def test_awaiting_keys_eml_key_set_forwards_to_scorer() -> None:
    """eML key sets start in awaiting_keys; /v1/score must still forward once keys are uploaded."""
    head = SquareHead.seeded(3)
    mock = MockEmlScorer(head=head)
    seed = mc.generate_seed()
    ks_id = "ks_" + "b" * 32
    mock.register_key_set(ks_id, mc.evaluation_key_b64(seed))

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/key-sets":
            return httpx.Response(
                201,
                json={
                    "key_set_id": ks_id,
                    "model_version": DEFAULT_MODEL_VERSION,
                    "status": "awaiting_keys",
                    "created_at": "2026-12-15T10:00:00Z",
                    "expires_at": "2026-12-16T10:00:00Z",
                    "eml_client_token": "tok_eml_upload",
                },
            )
        if request.url.path == "/v1/score":
            out = mock.infer(ks_id, mc.from_b64(mc.to_b64(mc.encrypt(seed, _embedding(0)))))
            return httpx.Response(
                200,
                json={
                    "request_id": "req_eml_1",
                    "model_version": DEFAULT_MODEL_VERSION,
                    "key_set_id": ks_id,
                    "ciphertext_encoding": "belfort-eml",
                    "ciphertext": mc.to_b64(out),
                    "latency_ms": 5,
                },
            )
        return httpx.Response(200, json={"status": "ok"})

    remote = HttpScorerClient(
        base_url="http://eml.local",
        transport=httpx.MockTransport(handler),
    )
    now = datetime(2026, 12, 15, 11, 0, 0, tzinfo=UTC)
    client = TestClient(create_app(settings=ApiSettings(), scorer=remote, clock=lambda: now))
    _, headers = _signup_headers(client, "eml@example.com")

    ks_res = client.post(
        "/v1/key-sets",
        headers=headers,
        json={"model_version": DEFAULT_MODEL_VERSION},
    )
    assert ks_res.status_code == 201
    assert KeySet.model_validate(ks_res.json()).status == "awaiting_keys"

    score_res = client.post(
        "/v1/score",
        headers=headers,
        json={
            "model_version": DEFAULT_MODEL_VERSION,
            "key_set_id": ks_id,
            "ciphertext_encoding": "belfort-eml",
            "ciphertext": mc.to_b64(mc.encrypt(seed, _embedding(0))),
        },
    )
    assert score_res.status_code == 200, score_res.text
