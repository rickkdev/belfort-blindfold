"""HTTP app serving the contract's scoring routes on top of the mock scorer.

Dev only: any bearer token is accepted and there are no tenants. Run with
`uv run uvicorn blindfold_mock_eml.app:app --port 8000`.
"""

import secrets
import time
from datetime import UTC, datetime, timedelta
from typing import Any

from blindfold_contracts import limits, model_spec
from blindfold_contracts import mock_ciphertext as mc
from blindfold_contracts.errors import HTTP_STATUS, ErrorCode
from blindfold_contracts.models import (
    CiphertextEncoding,
    EmbedderSpec,
    Error,
    ErrorBody,
    HeadSpec,
    Health,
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
from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .scorer import MockEmlScorer, UnknownKeySetError

API_VERSION = "0.1.0"
_STARTED = datetime(2026, 12, 15, tzinfo=UTC)


class ApiError(Exception):
    def __init__(self, code: ErrorCode, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code, self.message, self.details = code, message, details


def _request_id() -> str:
    return "req_" + secrets.token_hex(13)


def error_response(
    code: ErrorCode, message: str, details: dict[str, Any] | None = None
) -> JSONResponse:
    body = Error(
        error=ErrorBody(code=code, message=message, request_id=_request_id(), details=details)
    )
    return JSONResponse(body.model_dump(mode="json", exclude_none=True), HTTP_STATUS[code])


def _body_limit(path: str) -> int:
    if path == "/v1/score":
        return limits.MAX_SCORE_REQUEST_BYTES
    if path == "/v1/reports":
        return limits.MAX_REPORT_REQUEST_BYTES
    return limits.MAX_DEFAULT_REQUEST_BYTES


class _BodyLimit:
    """Rejects oversized bodies while reading them, so memory stays bounded by the limit."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = _body_limit(scope["path"])
        too_large = error_response(ErrorCode.PAYLOAD_TOO_LARGE, f"body exceeds {limit} bytes")
        declared = dict(scope["headers"]).get(b"content-length", b"")
        if declared.isdigit() and int(declared) > limit:
            await too_large(scope, receive, send)
            return
        if scope["method"] not in {"POST", "PUT", "PATCH"}:
            await self.app(scope, receive, send)
            return
        chunks: list[bytes] = []
        size = 0
        more = True
        while more:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            size += len(chunk)
            if size > limit:
                await too_large(scope, receive, send)
                return
            chunks.append(chunk)
            more = message.get("more_body", False)
        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if replayed:
                return await receive()
            replayed = True
            return {"type": "http.request", "body": b"".join(chunks), "more_body": False}

        await self.app(scope, replay, send)


def create_app(
    scorer: MockEmlScorer | None = None, key_set_ttl: timedelta = timedelta(days=1)
) -> FastAPI:
    scorer = scorer or MockEmlScorer()
    app = FastAPI(title="Blindfold mock eML scorer", version=API_VERSION)
    app.add_middleware(_BodyLimit)
    key_set_models: dict[str, str] = {}
    key_set_expiry: dict[str, datetime] = {}

    @app.exception_handler(ApiError)
    async def on_api_error(_: Request, exc: ApiError) -> JSONResponse:
        return error_response(exc.code, exc.message, exc.details)

    @app.exception_handler(RequestValidationError)
    async def on_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = exc.errors()
        if any(e.get("type") == "string_too_long" for e in errors):
            return error_response(ErrorCode.PAYLOAD_TOO_LARGE, "a field exceeds its size limit")
        if any(
            tuple(e.get("loc", ())) == ("body", "ciphertext")
            and e.get("type") == "string_pattern_mismatch"
            for e in errors
        ):
            return error_response(ErrorCode.INVALID_CIPHERTEXT, "ciphertext is not valid base64")
        first = errors[0] if errors else {}
        where = ".".join(str(p) for p in first.get("loc", ())[1:])
        return error_response(ErrorCode.INVALID_REQUEST, f"{where}: {first.get('msg', 'invalid')}")

    def require_bearer(request: Request) -> None:
        auth = request.headers.get("authorization", "")
        if not auth.lower().startswith("bearer ") or not auth[7:].strip():
            raise ApiError(ErrorCode.UNAUTHORIZED, "Missing bearer API key")

    def check_model(model_version: str) -> None:
        if model_version != scorer.model_version:
            raise ApiError(
                ErrorCode.MODEL_VERSION_MISMATCH,
                f"Unknown model version {model_version}",
                {"live_model_version": scorer.model_version},
            )

    @app.get("/v1/health", response_model=Health)
    def health() -> Health:
        return Health(status="ok", scorer_backend=ScorerBackend.MOCK, api_version=API_VERSION)

    @app.get("/v1/models", response_model=ModelList, dependencies=[Depends(require_bearer)])
    def models() -> ModelList:
        info = ModelInfo(
            model_version=scorer.model_version,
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
        return ModelList(live_model_version=scorer.model_version, models=[info])

    @app.post(
        "/v1/key-sets",
        status_code=201,
        response_model=KeySet,
        dependencies=[Depends(require_bearer)],
    )
    def create_key_set(body: KeySetCreateRequest) -> KeySet:
        check_model(body.model_version)
        if body.mock_evaluation_key is None:
            raise ApiError(ErrorCode.INVALID_REQUEST, "mock backend requires mock_evaluation_key")
        key_set_id = "ks_" + secrets.token_hex(16)
        try:
            scorer.register_key_set(key_set_id, body.mock_evaluation_key)
        except mc.MockCiphertextError as exc:
            raise ApiError(ErrorCode.INVALID_REQUEST, str(exc)) from exc
        key_set_models[key_set_id] = body.model_version
        now = datetime.now(UTC)
        key_set_expiry[key_set_id] = now + key_set_ttl
        return KeySet(
            key_set_id=key_set_id,
            model_version=body.model_version,
            status=KeySetStatus.READY,
            created_at=now,
            expires_at=key_set_expiry[key_set_id],
            eml_client_token=None,
        )

    @app.post("/v1/score", response_model=ScoreResponse, dependencies=[Depends(require_bearer)])
    def score(body: ScoreRequest) -> ScoreResponse:
        check_model(body.model_version)
        if body.ciphertext_encoding != CiphertextEncoding.MOCK_V1:
            raise ApiError(ErrorCode.INVALID_CIPHERTEXT, "mock backend accepts only mock-v1")
        if key_set_models.get(body.key_set_id) is None:
            raise ApiError(ErrorCode.NOT_FOUND, "Unknown key_set_id")
        if key_set_models[body.key_set_id] != body.model_version:
            raise ApiError(ErrorCode.MODEL_VERSION_MISMATCH, "Key set is for another model")
        if datetime.now(UTC) >= key_set_expiry[body.key_set_id]:
            raise ApiError(ErrorCode.KEY_SET_NOT_READY, "Key set expired; create a new one")
        started = time.perf_counter()
        try:
            blob = mc.from_b64(body.ciphertext)
            if len(blob) > limits.MAX_CIPHERTEXT_BYTES:
                raise ApiError(ErrorCode.PAYLOAD_TOO_LARGE, "ciphertext too large")
            out = scorer.infer(body.key_set_id, blob)
        except UnknownKeySetError as exc:
            raise ApiError(ErrorCode.NOT_FOUND, "Unknown key_set_id") from exc
        except mc.MockCiphertextError as exc:
            raise ApiError(ErrorCode.INVALID_CIPHERTEXT, str(exc)) from exc
        return ScoreResponse(
            request_id=_request_id(),
            model_version=body.model_version,
            key_set_id=body.key_set_id,
            ciphertext_encoding=CiphertextEncoding.MOCK_V1,
            ciphertext=mc.to_b64(out),
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

    return app


app = create_app()
