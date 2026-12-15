"""Smoke tests: client-side encrypt -> HTTP /v1/score on the mock -> client-side decrypt."""

import math
import random
from collections.abc import Iterator
from datetime import timedelta

import pytest
from blindfold_contracts import limits
from blindfold_contracts import mock_ciphertext as mc
from blindfold_contracts.model_spec import DEFAULT_MODEL_VERSION, EMBEDDING_DIM
from blindfold_contracts.models import Error, KeySet, ModelList, ScoreResponse
from blindfold_mock_eml import MockEmlScorer, SquareHead
from blindfold_mock_eml.app import create_app
from fastapi.testclient import TestClient

AUTH = {"Authorization": "Bearer bfk_test_dev"}


def _embedding(seed: int) -> list[float]:
    rng = random.Random(seed)
    raw = [rng.gauss(0.0, 1.0) for _ in range(EMBEDDING_DIM)]
    norm = math.sqrt(sum(v * v for v in raw))
    return [v / norm for v in raw]


@pytest.fixture
def head() -> SquareHead:
    return SquareHead.seeded(7)


@pytest.fixture
def client(head: SquareHead) -> TestClient:
    return TestClient(create_app(MockEmlScorer(head=head)))


def _register(client: TestClient, seed: bytes) -> str:
    res = client.post(
        "/v1/key-sets",
        headers=AUTH,
        json={
            "model_version": DEFAULT_MODEL_VERSION,
            "mock_evaluation_key": mc.evaluation_key_b64(seed),
        },
    )
    assert res.status_code == 201, res.text
    return KeySet.model_validate(res.json()).key_set_id


def _score(client: TestClient, key_set_id: str, blob: bytes) -> dict[str, object]:
    return {
        "model_version": DEFAULT_MODEL_VERSION,
        "key_set_id": key_set_id,
        "ciphertext_encoding": "mock-v1",
        "ciphertext": mc.to_b64(blob),
    }


def test_score_round_trip_matches_plaintext(client: TestClient, head: SquareHead) -> None:
    seed = mc.generate_seed()
    key_set_id = _register(client, seed)
    for i in range(5):
        features = _embedding(i)
        res = client.post(
            "/v1/score", headers=AUTH, json=_score(client, key_set_id, mc.encrypt(seed, features))
        )
        assert res.status_code == 200, res.text
        body = ScoreResponse.model_validate(res.json())
        (logit,) = mc.decrypt(seed, mc.from_b64(body.ciphertext), expected_kind=mc.Kind.OUTPUT)
        assert logit == pytest.approx(head.logit(features), abs=1e-12)
        probability = 1 / (1 + math.exp(-logit))  # sigmoid runs client side
        assert 0.0 < probability < 1.0


def test_noise_stays_small(head: SquareHead) -> None:
    scorer = MockEmlScorer(head=head, noise_std=1e-4, rng_seed=1)
    seed = mc.generate_seed()
    scorer.register_key_set("ks_" + "0" * 32, mc.evaluation_key_b64(seed))
    features = _embedding(3)
    out = scorer.infer("ks_" + "0" * 32, mc.encrypt(seed, features))
    assert mc.decrypt(seed, out)[0] == pytest.approx(head.logit(features), abs=1e-3)


def test_models_and_health(client: TestClient) -> None:
    assert client.get("/v1/health").json()["scorer_backend"] == "mock"
    models = ModelList.model_validate(client.get("/v1/models", headers=AUTH).json())
    assert models.live_model_version == DEFAULT_MODEL_VERSION
    assert models.models[0].head.input_dim == 384


def _error_code(res: object) -> str:
    return Error.model_validate(res.json()).error.code  # type: ignore[attr-defined]


def test_requires_auth(client: TestClient) -> None:
    res = client.get("/v1/models")
    assert res.status_code == 401
    assert _error_code(res) == "unauthorized"


def test_wrong_key_set_ciphertext_rejected(client: TestClient) -> None:
    key_set_id = _register(client, mc.generate_seed())
    blob = mc.encrypt(mc.generate_seed(), _embedding(0))
    res = client.post("/v1/score", headers=AUTH, json=_score(client, key_set_id, blob))
    assert res.status_code == 422
    assert _error_code(res) == "invalid_ciphertext"


def test_wrong_shape_rejected(client: TestClient) -> None:
    seed = mc.generate_seed()
    key_set_id = _register(client, seed)
    res = client.post(
        "/v1/score", headers=AUTH, json=_score(client, key_set_id, mc.encrypt(seed, [1.0] * 128))
    )
    assert res.status_code == 422


def test_unknown_key_set(client: TestClient) -> None:
    blob = mc.encrypt(mc.generate_seed(), _embedding(0))
    res = client.post("/v1/score", headers=AUTH, json=_score(client, "ks_" + "a" * 32, blob))
    assert res.status_code == 404
    assert _error_code(res) == "not_found"


def test_model_version_mismatch(client: TestClient) -> None:
    seed = mc.generate_seed()
    key_set_id = _register(client, seed)
    payload = _score(client, key_set_id, mc.encrypt(seed, _embedding(0)))
    payload["model_version"] = "square384@9.9.9"
    res = client.post("/v1/score", headers=AUTH, json=payload)
    assert res.status_code == 409
    assert _error_code(res) == "model_version_mismatch"


def test_payload_too_large(client: TestClient) -> None:
    payload = {
        "model_version": DEFAULT_MODEL_VERSION,
        "key_set_id": "ks_" + "a" * 32,
        "ciphertext_encoding": "mock-v1",
        "ciphertext": "A" * (limits.MAX_CIPHERTEXT_BASE64_CHARS + 4),
    }
    res = client.post("/v1/score", headers=AUTH, json=payload)
    assert res.status_code == 413
    assert _error_code(res) == "payload_too_large"


def test_invalid_request(client: TestClient) -> None:
    res = client.post("/v1/score", headers=AUTH, json={"model_version": "nope"})
    assert res.status_code == 400
    assert _error_code(res) == "invalid_request"


def test_chunked_body_over_limit_rejected(client: TestClient) -> None:
    def chunks() -> Iterator[bytes]:  # no Content-Length: sent with chunked transfer encoding
        for _ in range(4):
            yield b"x" * limits.MAX_DEFAULT_REQUEST_BYTES

    res = client.post("/v1/key-sets", content=chunks())
    assert res.status_code == 413
    assert _error_code(res) == "payload_too_large"


def test_non_ascii_evaluation_key_rejected(client: TestClient) -> None:
    res = client.post(
        "/v1/key-sets",
        headers=AUTH,
        json={"model_version": DEFAULT_MODEL_VERSION, "mock_evaluation_key": "ключ"},
    )
    assert res.status_code == 400
    assert _error_code(res) == "invalid_request"


def test_expired_key_set_rejected(head: SquareHead) -> None:
    client = TestClient(create_app(MockEmlScorer(head=head), key_set_ttl=timedelta(0)))
    seed = mc.generate_seed()
    key_set_id = _register(client, seed)
    res = client.post(
        "/v1/score", headers=AUTH, json=_score(client, key_set_id, mc.encrypt(seed, _embedding(0)))
    )
    assert res.status_code == 409
    assert _error_code(res) == "key_set_not_ready"


def test_malformed_base64_ciphertext_is_invalid_ciphertext(client: TestClient) -> None:
    seed = mc.generate_seed()
    payload = _score(client, _register(client, seed), mc.encrypt(seed, _embedding(0)))
    payload["ciphertext"] = "not*base64"
    res = client.post("/v1/score", headers=AUTH, json=payload)
    assert res.status_code == 422
    assert _error_code(res) == "invalid_ciphertext"
