"""Tests for the Blindfold Python client SDK."""

import hashlib
import json
import math
import stat
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from blindfold_api.app import create_app as create_api
from blindfold_contracts import model_spec
from blindfold_contracts.errors import ErrorCode
from blindfold_mock_eml.app import create_app
from blindfold_mock_eml.head import SquareHead
from blindfold_mock_eml.scorer import MockEmlScorer
from blindfold_sdk import (
    ApiError,
    BlindfoldClient,
    CallableEmbedder,
    ConsentRequiredError,
    FileKeyStore,
    MemoryKeyStore,
    MockV1Cipher,
    ModelVersionMismatchError,
    OrthogonalProjector,
    ReportLabel,
    SentenceTransformersEmbedder,
    hash_reporter_id,
    l2_normalize,
    normalize_text,
    sigmoid,
)
from fastapi.testclient import TestClient


def _deterministic_embed(text: str) -> list[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    values = [((digest[i % len(digest)] + i) % 251) / 251.0 - 0.5 for i in range(384)]
    return l2_normalize(values)


def _mock_eml_client(
    *,
    model_version: str = model_spec.DEFAULT_MODEL_VERSION,
    server_model_version: str = model_spec.DEFAULT_MODEL_VERSION,
    threshold: float = 0.5,
    key_store: FileKeyStore | MemoryKeyStore | None = None,
) -> tuple[BlindfoldClient, MockEmlScorer]:
    scorer = MockEmlScorer(head=SquareHead.seeded(seed=7), model_version=server_model_version)
    app = create_app(scorer=scorer)
    http = TestClient(app, base_url="http://mock.test")
    client = BlindfoldClient(
        api_key="bfk_test_" + "a" * 32,
        base_url="http://mock.test",
        model_version=model_version,
        threshold=threshold,
        embedder=CallableEmbedder(_deterministic_embed),
        key_store=key_store,
        http_client=http,
    )
    return client, scorer


def test_score_round_trip_against_mock_eml() -> None:
    client, scorer = _mock_eml_client(threshold=0.5)
    text = "You won a prize! Claim at http://example.test/claim"
    expected_embedding = _deterministic_embed(text)
    expected_logit = scorer.head.logit(expected_embedding)
    expected_prob = sigmoid(expected_logit)

    res1 = client.score(text)
    res2 = client.score(text, threshold=0.99)

    assert math.isclose(res1.logit, expected_logit, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(res1.probability, expected_prob, rel_tol=1e-12, abs_tol=1e-12)
    assert res1.flagged is (expected_prob >= 0.5)
    assert res1.model_version == model_spec.DEFAULT_MODEL_VERSION
    assert res1.key_set_id.startswith("ks_")
    # Key set should be reused across calls without re-registering.
    assert res2.key_set_id == res1.key_set_id
    assert res2.threshold == 0.99
    assert res2.flagged is (expected_prob >= 0.99)


def test_signup_and_list_reports_through_api() -> None:
    base_url = "http://api.test"
    with TestClient(create_api(), base_url=base_url) as http:
        signup = BlindfoldClient.signup(
            "example@example.test", "SDK QA", base_url=base_url, http_client=http
        )
        with pytest.raises(ApiError) as duplicate:
            BlindfoldClient.signup(
                "example@example.test", "SDK QA", base_url=base_url, http_client=http
            )
        assert duplicate.value.code is ErrorCode.CONFLICT

        client = BlindfoldClient(signup.api_key.secret, base_url=base_url, http_client=http)
        assert client.list_reports().reports == []
        first = client.report("synthetic first", "spam", consent=True)
        second = client.report("synthetic second", "not_spam", consent=True)
        page = client.list_reports(limit=1)
        assert [report.report_id for report in page.reports] == [second.report_id]
        assert page.next_cursor is not None
        older = client.list_reports(cursor=page.next_cursor, limit=1)
        assert [report.report_id for report in older.reports] == [first.report_id]
        assert older.next_cursor is None


def test_score_recovers_after_scorer_evicts_key_set() -> None:
    client, scorer = _mock_eml_client(threshold=0.5)
    res1 = client.score("before restart")
    # Simulate scorer restart / key-set loss.
    scorer.release_key_set(res1.key_set_id)

    res2 = client.score("after restart")
    assert res2.key_set_id != res1.key_set_id
    assert res2.key_set_id.startswith("ks_")


def test_cipher_round_trip_and_wrong_key_rejection() -> None:
    cipher = MockV1Cipher()
    seed_a = cipher.generate_seed()
    seed_b = cipher.generate_seed()

    from blindfold_contracts import mock_ciphertext as mc

    ct_out = mc.to_b64(mc.encrypt(seed_a, [1.25], kind=mc.Kind.OUTPUT))
    assert math.isclose(cipher.decrypt_logit(seed_a, ct_out), 1.25, rel_tol=1e-12)
    with pytest.raises(Exception, match="fingerprint"):
        cipher.decrypt_logit(seed_b, ct_out)


def test_report_consent_gating_blocks_before_network() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(202, json={})

    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://mock.test")
    client = BlindfoldClient(
        api_key="bfk_test_" + "b" * 32,
        base_url="http://mock.test",
        embedder=CallableEmbedder(_deterministic_embed),
        http_client=http,
    )

    with pytest.raises(ConsentRequiredError):
        client.report("spam text", "spam")
    with pytest.raises(ConsentRequiredError):
        client.report("spam text", ReportLabel.PHISHING, consent=False)
    with pytest.raises(ConsentRequiredError):
        client.report("spam text", "spam", consent=1)  # type: ignore[arg-type]

    assert calls == 0


def test_report_with_explicit_consent_sends_plaintext_and_hashed_reporter() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/v1/reports"
        assert request.headers["authorization"] == "Bearer " + "bfk_test_" + "c" * 32
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return httpx.Response(
            202,
            json={
                "report_id": "rp_" + "a" * 26,
                "deduplicated": False,
                "received_at": "2026-12-15T10:00:01Z",
            },
        )

    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://mock.test")
    client = BlindfoldClient(
        api_key="bfk_test_" + "c" * 32,
        base_url="http://mock.test",
        embedder=CallableEmbedder(_deterministic_embed),
        http_client=http,
    )
    reported_at = datetime(2026, 12, 15, 10, 0, 0, tzinfo=UTC)
    accepted = client.report(
        "Click here for free money",
        "phishing",
        consent=True,
        reporter_id="user-42",
        reporter_salt="tenant-x",
        reported_at=reported_at,
    )

    assert accepted.report_id == "rp_" + "a" * 26
    assert accepted.deduplicated is False
    assert len(captured) == 1
    sent = captured[0]
    assert sent["message"] == "Click here for free money"
    assert sent["label"] == "phishing"
    assert sent["consent"] is True
    assert sent["client_model_version"] == model_spec.DEFAULT_MODEL_VERSION
    assert sent["embedder_version"] == model_spec.EMBEDDER_VERSION
    assert sent["reporter_id_hash"] == hash_reporter_id("user-42", salt="tenant-x")
    assert "user-42" not in json.dumps(sent)


def test_report_defaults_to_pseudonymous_reporter_hash() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            202,
            json={
                "report_id": "rp_" + "b" * 26,
                "deduplicated": False,
                "received_at": "2026-12-15T10:00:01Z",
            },
        )

    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://mock.test")
    client = BlindfoldClient(
        api_key="bfk_test_" + "d" * 32,
        base_url="http://mock.test",
        embedder=CallableEmbedder(_deterministic_embed),
        http_client=http,
    )
    client.report("hello spam", "spam", consent=True)
    client.report("hello spam 2", "spam", consent=True)
    assert len(captured) == 2
    assert len(captured[0]["reporter_id_hash"]) == 64
    assert captured[0]["reporter_id_hash"] == captured[1]["reporter_id_hash"]


def test_model_version_mismatch_on_score_and_check() -> None:
    client, _ = _mock_eml_client(
        model_version="square384@0.2.0",
        server_model_version="square384@0.1.0",
    )

    with pytest.raises(ModelVersionMismatchError) as exc_info:
        client.check_model_version()
    assert exc_info.value.client_model_version == "square384@0.2.0"
    assert exc_info.value.live_model_version == "square384@0.1.0"
    assert exc_info.value.code == ErrorCode.MODEL_VERSION_MISMATCH

    with pytest.raises(ModelVersionMismatchError) as score_exc:
        client.score("mismatch test message")
    assert score_exc.value.client_model_version == "square384@0.2.0"
    assert score_exc.value.live_model_version == "square384@0.1.0"
    assert score_exc.value.status_code == 409


def test_file_key_store_persists_with_0600_permissions(tmp_path: Path) -> None:
    key_path = tmp_path / "nested" / "blindfold-key.json"
    store = FileKeyStore(key_path)
    client, _ = _mock_eml_client(key_store=store)

    res1 = client.score("first message")
    assert key_path.exists()
    mode = stat.S_IMODE(key_path.stat().st_mode)
    assert mode == 0o600

    reloaded = store.load()
    assert reloaded is not None
    assert reloaded.key_set_id == res1.key_set_id
    assert reloaded.model_version == model_spec.DEFAULT_MODEL_VERSION
    assert len(reloaded.seed) == 32

    store.clear()
    assert store.load() is None


def test_orthogonal_projector_is_deterministic_and_orthonormal() -> None:
    p1 = OrthogonalProjector.seeded(16, input_dim=64, seed=42)
    p2 = OrthogonalProjector.seeded(16, input_dim=64, seed=42)
    assert p1.matrix == p2.matrix

    # Verify P @ P^T == I_16
    for i in range(16):
        for j in range(16):
            dot = sum(a * b for a, b in zip(p1.matrix[i], p1.matrix[j], strict=True))
            expected = 1.0 if i == j else 0.0
            assert math.isclose(dot, expected, abs_tol=1e-11)

    vec = [float(i) / 64.0 for i in range(64)]
    projected = p1.project(vec)
    assert len(projected) == 16


def test_sigmoid_numerical_stability_and_text_normalization() -> None:
    assert sigmoid(0.0) == 0.5
    assert sigmoid(1000.0) == 1.0
    assert sigmoid(-1000.0) == 0.0
    assert normalize_text("  hello \n\t  world  ") == "hello world"
    assert SentenceTransformersEmbedder.revision == model_spec.EMBEDDER_REVISION
    assert SentenceTransformersEmbedder.license == "Apache-2.0"


def test_api_error_surfaces_retry_after_and_error_code() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": "12"},
            json={
                "error": {
                    "code": "rate_limited",
                    "message": "Too many requests",
                    "request_id": "req_123",
                }
            },
        )

    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://mock.test")
    client = BlindfoldClient(
        api_key="bfk_test_" + "e" * 32,
        base_url="http://mock.test",
        embedder=CallableEmbedder(_deterministic_embed),
        http_client=http,
    )
    with pytest.raises(ApiError) as exc_info:
        client.list_models()
    assert exc_info.value.status_code == 429
    assert exc_info.value.code == ErrorCode.RATE_LIMITED
    assert exc_info.value.retry_after == 12
    assert exc_info.value.request_id == "req_123"
