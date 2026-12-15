"""Scorer backend clients: in-process MockEmlScorer and remote HTTP proxy."""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

import httpx
from blindfold_contracts import limits, model_spec
from blindfold_contracts import mock_ciphertext as mc
from blindfold_contracts.errors import ErrorCode
from blindfold_contracts.models import (
    CiphertextEncoding,
    EmbedderSpec,
    Error,
    HeadSpec,
    KeySet,
    KeySetCreateRequest,
    KeySetStatus,
    ModelInfo,
    ModelList,
    ModelStatus,
    ScorerBackend,
    ScoreRequest,
    ScoreResponse,
)
from blindfold_mock_eml import MockEmlScorer, UnknownKeySetError

from .crypto import new_key_set_id, new_request_id

logger = logging.getLogger(__name__)
_STARTED = datetime(2026, 12, 15, tzinfo=UTC)


class ScorerError(Exception):
    def __init__(
        self,
        code: ErrorCode,
        message: str,
        details: dict[str, Any] | None = None,
        retry_after: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details
        self.retry_after = retry_after


class ScorerClient(Protocol):
    @property
    def backend(self) -> ScorerBackend: ...

    def is_healthy(self) -> bool: ...

    def list_models(self) -> ModelList: ...

    def create_key_set(self, req: KeySetCreateRequest, now: datetime) -> KeySet: ...

    def score(self, req: ScoreRequest) -> ScoreResponse: ...


class LocalMockScorerClient:
    """In-process adapter around ``services/mock-eml`` (``MockEmlScorer``)."""

    def __init__(
        self,
        scorer: MockEmlScorer | None = None,
        key_set_ttl: timedelta = timedelta(days=1),
    ) -> None:
        self._scorer = scorer or MockEmlScorer()
        self._key_set_ttl = key_set_ttl

    @property
    def backend(self) -> ScorerBackend:
        return ScorerBackend.MOCK

    def is_healthy(self) -> bool:
        return True

    def _check_model(self, model_version: str) -> None:
        if model_version != self._scorer.model_version:
            raise ScorerError(
                ErrorCode.MODEL_VERSION_MISMATCH,
                f"Unknown model version {model_version}",
                {"live_model_version": self._scorer.model_version},
            )

    def list_models(self) -> ModelList:
        info = ModelInfo(
            model_version=self._scorer.model_version,
            status=ModelStatus.LIVE,
            embedder=EmbedderSpec(
                name="sentence-transformers/all-MiniLM-L6-v2",
                revision=model_spec.EMBEDDER_REVISION,
                license="Apache-2.0",
                dimensions=384,
                max_tokens=256,
                normalized=True,
            ),
            head=HeadSpec(
                architecture="square_mlp",
                input_dim=384,
                hidden_dim=32,
                activation="square",
                output="logit",
            ),
            ciphertext_encodings=[CiphertextEncoding.MOCK_V1],
            created_at=_STARTED,
        )
        return ModelList(live_model_version=self._scorer.model_version, models=[info])

    def create_key_set(self, req: KeySetCreateRequest, now: datetime) -> KeySet:
        self._check_model(req.model_version)
        if req.mock_evaluation_key is None:
            raise ScorerError(
                ErrorCode.INVALID_REQUEST,
                "mock backend requires mock_evaluation_key",
            )
        key_set_id = new_key_set_id()
        try:
            self._scorer.register_key_set(key_set_id, req.mock_evaluation_key)
        except mc.MockCiphertextError as exc:
            raise ScorerError(ErrorCode.INVALID_REQUEST, str(exc)) from exc
        return KeySet(
            key_set_id=key_set_id,
            model_version=req.model_version,
            status=KeySetStatus.READY,
            created_at=now,
            expires_at=now + self._key_set_ttl,
            eml_client_token=None,
        )

    def score(self, req: ScoreRequest) -> ScoreResponse:
        self._check_model(req.model_version)
        if req.ciphertext_encoding != CiphertextEncoding.MOCK_V1:
            raise ScorerError(
                ErrorCode.INVALID_CIPHERTEXT,
                "mock backend accepts only mock-v1",
            )
        started = time.perf_counter()
        try:
            blob = mc.from_b64(req.ciphertext)
            if len(blob) > limits.MAX_CIPHERTEXT_BYTES:
                raise ScorerError(
                    ErrorCode.PAYLOAD_TOO_LARGE,
                    f"ciphertext exceeds {limits.MAX_CIPHERTEXT_BYTES} bytes",
                )
            out = self._scorer.infer(req.key_set_id, blob)
        except ScorerError:
            raise
        except UnknownKeySetError as exc:
            raise ScorerError(ErrorCode.NOT_FOUND, "Unknown key_set_id") from exc
        except mc.MockCiphertextError as exc:
            raise ScorerError(ErrorCode.INVALID_CIPHERTEXT, str(exc)) from exc
        return ScoreResponse(
            request_id=new_request_id(),
            model_version=req.model_version,
            key_set_id=req.key_set_id,
            ciphertext_encoding=CiphertextEncoding.MOCK_V1,
            ciphertext=mc.to_b64(out),
            latency_ms=int((time.perf_counter() - started) * 1000),
        )


class HttpScorerClient:
    """HTTP proxy client for a remote ``services/mock-eml`` or Belfort eML scorer."""

    def __init__(
        self,
        base_url: str,
        backend: ScorerBackend = ScorerBackend.MOCK,
        bearer_token: str = "bfk_internal_proxy",
        timeout_seconds: float = 15.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._backend = backend
        self._headers = {"Authorization": f"Bearer {bearer_token}"}
        self._timeout = timeout_seconds
        self._transport = transport

    @property
    def backend(self) -> ScorerBackend:
        return self._backend

    def _client(self) -> httpx.Client:
        return httpx.Client(
            base_url=self._base_url,
            headers=self._headers,
            timeout=self._timeout,
            transport=self._transport,
        )

    def _raise_for_upstream(self, response: httpx.Response) -> None:
        if 200 <= response.status_code < 300:
            return
        retry_after_raw = response.headers.get("retry-after")
        retry_after = (
            int(retry_after_raw) if retry_after_raw and retry_after_raw.isdigit() else None
        )
        try:
            parsed = Error.model_validate(response.json())
            raise ScorerError(
                parsed.error.code,
                parsed.error.message,
                parsed.error.details,
                retry_after=retry_after,
            )
        except ScorerError:
            raise
        except Exception as exc:
            raise ScorerError(
                ErrorCode.SCORER_UNAVAILABLE,
                f"Upstream scorer returned HTTP {response.status_code}",
                retry_after=retry_after or 5,
            ) from exc

    def is_healthy(self) -> bool:
        try:
            with self._client() as client:
                res = client.get("/v1/health")
            return res.status_code == 200
        except httpx.HTTPError:
            return False

    def list_models(self) -> ModelList:
        try:
            with self._client() as client:
                res = client.get("/v1/models")
        except httpx.HTTPError as exc:
            logger.warning("scorer_unavailable path=/v1/models error=%s", type(exc).__name__)
            raise ScorerError(
                ErrorCode.SCORER_UNAVAILABLE, "Scorer backend is unreachable", retry_after=5
            ) from exc
        self._raise_for_upstream(res)
        return ModelList.model_validate(res.json())

    def create_key_set(self, req: KeySetCreateRequest, now: datetime) -> KeySet:
        del now
        try:
            with self._client() as client:
                res = client.post("/v1/key-sets", json=req.model_dump(mode="json"))
        except httpx.HTTPError as exc:
            logger.warning("scorer_unavailable path=/v1/key-sets error=%s", type(exc).__name__)
            raise ScorerError(
                ErrorCode.SCORER_UNAVAILABLE, "Scorer backend is unreachable", retry_after=5
            ) from exc
        self._raise_for_upstream(res)
        return KeySet.model_validate(res.json())

    def score(self, req: ScoreRequest) -> ScoreResponse:
        try:
            with self._client() as client:
                res = client.post("/v1/score", json=req.model_dump(mode="json"))
        except httpx.HTTPError as exc:
            logger.warning(
                "scorer_unavailable path=/v1/score payload_chars=%d error=%s",
                len(req.ciphertext),
                type(exc).__name__,
            )
            raise ScorerError(
                ErrorCode.SCORER_UNAVAILABLE, "Scorer backend is unreachable", retry_after=5
            ) from exc
        self._raise_for_upstream(res)
        return ScoreResponse.model_validate(res.json())
