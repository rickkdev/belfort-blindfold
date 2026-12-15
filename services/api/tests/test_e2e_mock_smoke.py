"""End-to-end smoke test: services/api proxying over HTTP to services/mock-eml."""

from __future__ import annotations

import hashlib
import math
import random
from datetime import UTC, datetime

import httpx
import pytest
from blindfold_api import (
    SIGNATURE_HEADER,
    ApiSettings,
    HttpScorerClient,
    WebhookDispatcher,
    create_app,
    verify_webhook_signature,
)
from blindfold_contracts import mock_ciphertext as mc
from blindfold_contracts.model_spec import DEFAULT_MODEL_VERSION, EMBEDDER_VERSION, EMBEDDING_DIM
from blindfold_contracts.models import (
    Health,
    KeySet,
    ModelList,
    ReportAccepted,
    ReportPage,
    RotateKeyResponse,
    ScoreResponse,
    SignupResponse,
    Usage,
)
from blindfold_mock_eml import MockEmlScorer, SquareHead
from blindfold_mock_eml.app import create_app as create_mock_eml_app
from fastapi.testclient import TestClient


def _embedding(seed: int) -> list[float]:
    rng = random.Random(seed)
    raw = [rng.gauss(0.0, 1.0) for _ in range(EMBEDDING_DIM)]
    norm = math.sqrt(sum(v * v for v in raw))
    return [v / norm for v in raw]


class _TestClientTransport(httpx.BaseTransport):
    """Sync httpx transport that routes requests into a FastAPI TestClient."""

    def __init__(self, target: TestClient) -> None:
        self._target = target

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.url.query:
            path = f"{path}?{request.url.query.decode('ascii')}"
        res = self._target.request(
            method=request.method,
            url=path,
            headers=dict(request.headers),
            content=request.content,
        )
        return httpx.Response(
            status_code=res.status_code,
            headers=res.headers,
            content=res.content,
            request=request,
        )


def test_e2e_api_to_mock_eml_full_lifecycle() -> None:
    head = SquareHead.seeded(19)
    mock_eml_client = TestClient(create_mock_eml_app(MockEmlScorer(head=head)))
    scorer_proxy = HttpScorerClient(
        base_url="http://mock-eml.local",
        transport=_TestClientTransport(mock_eml_client),
    )

    webhook_secret = "whsec_e2e_smoke"
    received_hooks: list[tuple[str, bytes]] = []

    def webhook_handler(request: httpx.Request) -> httpx.Response:
        received_hooks.append((request.headers.get(SIGNATURE_HEADER, ""), request.content))
        return httpx.Response(204)

    now = datetime(2026, 12, 15, 14, 0, 0, tzinfo=UTC)
    api_app = create_app(
        settings=ApiSettings(),
        scorer=scorer_proxy,
        webhook_dispatcher=WebhookDispatcher(transport=httpx.MockTransport(webhook_handler)),
        clock=lambda: now,
    )
    api = TestClient(api_app)

    # 1. Health check reaches mock-eml
    health = Health.model_validate(api.get("/v1/health").json())
    assert health.status == "ok"
    assert health.scorer_backend == "mock"

    # 2. Self-serve signup
    signup = SignupResponse.model_validate(
        api.post("/v1/signup", json={"email": "e2e@example.com", "app_name": "E2E Mail"}).json()
    )
    headers = {"Authorization": f"Bearer {signup.api_key.secret}"}
    api_app.state.store.set_webhook(
        signup.tenant_id, "https://e2e.test/webhook", webhook_secret, now
    )

    # 3. Discover live model via mock-eml
    models = ModelList.model_validate(api.get("/v1/models", headers=headers).json())
    assert models.live_model_version == DEFAULT_MODEL_VERSION

    # 4. Register client key set (proxied to mock-eml)
    seed = mc.generate_seed()
    ks = KeySet.model_validate(
        api.post(
            "/v1/key-sets",
            headers=headers,
            json={
                "model_version": DEFAULT_MODEL_VERSION,
                "label": "smoke-device",
                "mock_evaluation_key": mc.evaluation_key_b64(seed),
            },
        ).json()
    )
    assert ks.status == "ready"

    # 5. Score encrypted embedding -> mock-eml -> decrypt logit -> client-side sigmoid
    features = _embedding(77)
    score_res = api.post(
        "/v1/score",
        headers=headers,
        json={
            "model_version": DEFAULT_MODEL_VERSION,
            "key_set_id": ks.key_set_id,
            "ciphertext_encoding": "mock-v1",
            "ciphertext": mc.to_b64(mc.encrypt(seed, features)),
        },
    )
    assert score_res.status_code == 200, score_res.text
    scored = ScoreResponse.model_validate(score_res.json())
    (logit,) = mc.decrypt(seed, mc.from_b64(scored.ciphertext), expected_kind=mc.Kind.OUTPUT)
    assert logit == pytest.approx(head.logit(features), abs=1e-12)
    prob = 1.0 / (1.0 + math.exp(-logit))
    assert 0.0 < prob < 1.0

    # 6. Submit consented report -> triggers signed webhook
    report_res = api.post(
        "/v1/reports",
        headers=headers,
        json={
            "message": "Urgent: reset your password at http://evil.test",
            "label": "phishing",
            "consent": True,
            "reported_at": "2026-12-15T13:59:00Z",
            "client_model_version": DEFAULT_MODEL_VERSION,
            "embedder_version": EMBEDDER_VERSION,
            "reporter_id_hash": hashlib.sha256(b"e2e-user-1").hexdigest(),
        },
    )
    assert report_res.status_code == 202, report_res.text
    accepted = ReportAccepted.model_validate(report_res.json())
    assert accepted.deduplicated is False
    assert len(received_hooks) == 1
    sig_hdr, raw_body = received_hooks[0]
    assert verify_webhook_signature(
        webhook_secret, sig_hdr, raw_body, now_unix=int(now.timestamp())
    )

    # 7. Pull reports back
    page = ReportPage.model_validate(api.get("/v1/reports", headers=headers).json())
    assert len(page.reports) == 1
    assert page.reports[0].report_id == accepted.report_id
    assert page.reports[0].label == "phishing"

    # 8. Verify usage dashboard counts
    usage = Usage.model_validate(api.get("/v1/usage", headers=headers).json())
    assert usage.score.used == 1
    assert usage.report.used == 1

    # 9. Rotate key and verify new key works
    rotated = RotateKeyResponse.model_validate(
        api.post(f"/v1/keys/{signup.api_key.key.key_id}/rotate", headers=headers).json()
    )
    assert (
        api.get(
            "/v1/usage", headers={"Authorization": f"Bearer {rotated.new_key.secret}"}
        ).status_code
        == 200
    )
