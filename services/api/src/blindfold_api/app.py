"""FastAPI application for the Blindfold public scoring and reporting API."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any

from blindfold_contracts import limits
from blindfold_contracts.errors import HTTP_STATUS, ErrorCode
from blindfold_contracts.models import (
    ApiKeyCreated,
    ApiKeyList,
    Error,
    ErrorBody,
    Health,
    KeySet,
    KeySetCreateRequest,
    KeySetStatus,
    ModelList,
    ReportAccepted,
    ReportPage,
    ReportRequest,
    RotateKeyRequest,
    RotateKeyResponse,
    ScoreRequest,
    ScoreResponse,
    SignupRequest,
    SignupResponse,
    Usage,
)
from fastapi import Body, Depends, FastAPI, Query, Request, Response, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .config import ApiSettings
from .crypto import FieldCipher, new_request_id
from .ratelimit import RateLimitDecision, SlidingWindowRateLimiter, rate_limit_headers
from .reporting import ConsentRequiredError, ReporterFloodError, ReportingService
from .scorer_client import HttpScorerClient, LocalMockScorerClient, ScorerClient, ScorerError
from .store import (
    ApiStore,
    AuthContext,
    DuplicateEmailError,
    InvalidCursorError,
    KeyNotFoundError,
    KeyRevokedError,
    PoisoningAlert,
    billing_period,
)
from .webhooks import WebhookDispatcher

logger = logging.getLogger(__name__)


class ApiError(Exception):
    def __init__(
        self,
        code: ErrorCode,
        message: str,
        details: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details
        self.headers = headers


def error_response(
    code: ErrorCode,
    message: str,
    details: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body = Error(
        error=ErrorBody(
            code=code,
            message=message,
            request_id=new_request_id(),
            details=details,
        )
    )
    return JSONResponse(
        body.model_dump(mode="json", exclude_none=True),
        status_code=HTTP_STATUS[code],
        headers=headers,
    )


def _body_limit(path: str) -> int:
    if path == "/v1/score":
        return limits.MAX_SCORE_REQUEST_BYTES
    if path == "/v1/reports":
        return limits.MAX_REPORT_REQUEST_BYTES
    return limits.MAX_DEFAULT_REQUEST_BYTES


class _BodyLimitMiddleware:
    """Rejects oversized bodies while streaming them so memory stays bounded."""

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


def _client_ip(request: Request, trust_proxy_headers: bool = False) -> str:
    if trust_proxy_headers:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            first = forwarded.split(",", 1)[0].strip()
            if first:
                return first
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def _enforce_rate_limit(
    limiter: SlidingWindowRateLimiter,
    bucket: str,
    limit: int,
    window_seconds: int,
    message: str = "Too many requests",
) -> RateLimitDecision:
    decision = limiter.check(bucket, limit, window_seconds)
    if not decision.allowed:
        raise ApiError(
            ErrorCode.RATE_LIMITED,
            message,
            headers=rate_limit_headers(decision),
        )
    return decision


_BEARER_SCHEME = HTTPBearer(scheme_name="ApiKeyAuth", auto_error=False)


def _require_auth(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Security(_BEARER_SCHEME)] = None,
) -> AuthContext:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise ApiError(ErrorCode.UNAUTHORIZED, "Missing bearer API key")
    secret = credentials.credentials.strip()
    if not secret:
        raise ApiError(ErrorCode.UNAUTHORIZED, "Missing bearer API key")
    db: ApiStore = request.app.state.store
    now_fn: Callable[[], datetime] = request.app.state.now_fn
    ctx = db.authenticate_key(secret, now_fn())
    if ctx is None:
        raise ApiError(ErrorCode.UNAUTHORIZED, "Invalid API key")
    return ctx


AuthDep = Annotated[AuthContext, Depends(_require_auth)]


async def _require_literal_consent(request: Request) -> None:
    """Rejects coerced truthy values (e.g. 'true', 1) for report consent."""
    try:
        raw_payload = json.loads(await request.body())
    except ValueError:
        return
    if not isinstance(raw_payload, dict) or raw_payload.get("consent") is not True:
        raise ApiError(ErrorCode.CONSENT_REQUIRED, "Reports require consent=true")


ConsentDep = Annotated[None, Depends(_require_literal_consent)]


def create_app(
    settings: ApiSettings | None = None,
    scorer: ScorerClient | None = None,
    store: ApiStore | None = None,
    limiter: SlidingWindowRateLimiter | None = None,
    webhook_dispatcher: WebhookDispatcher | None = None,
    on_poisoning_alert: Callable[[PoisoningAlert], None] | None = None,
    clock: Callable[[], datetime] | None = None,
) -> FastAPI:
    cfg = settings or ApiSettings.from_env()
    now_fn: Callable[[], datetime] = clock or (lambda: datetime.now(UTC))
    cipher = FieldCipher(cfg.report_encryption_key)
    db = store or ApiStore(
        db_path=cfg.db_path,
        cipher=cipher,
        api_key_pepper=cfg.api_key_pepper,
        free_score_limit=cfg.free_tier_score_limit,
        free_report_limit=cfg.free_tier_report_limit,
    )
    if scorer is None:
        if cfg.scorer_url:
            scorer_client: ScorerClient = HttpScorerClient(
                base_url=cfg.scorer_url,
                backend=cfg.scorer_backend,
                bearer_token=cfg.scorer_bearer_token,
            )
        else:
            scorer_client = LocalMockScorerClient(
                key_set_ttl=timedelta(seconds=cfg.key_set_ttl_seconds),
            )
    else:
        scorer_client = scorer

    rate_limiter = limiter or SlidingWindowRateLimiter()
    reporting = ReportingService(
        store=db,
        settings=cfg,
        webhook_dispatcher=webhook_dispatcher,
        on_poisoning_alert=on_poisoning_alert,
    )

    app = FastAPI(
        title="Blindfold API",
        version=cfg.api_version,
        summary="Encrypted spam and phishing scoring. The server never sees unreported messages.",
    )
    app.add_middleware(_BodyLimitMiddleware)

    app.state.settings = cfg
    app.state.store = db
    app.state.scorer = scorer_client
    app.state.limiter = rate_limiter
    app.state.reporting = reporting
    app.state.now_fn = now_fn

    @app.exception_handler(ApiError)
    async def on_api_error(_: Request, exc: ApiError) -> JSONResponse:
        return error_response(exc.code, exc.message, exc.details, headers=exc.headers)

    @app.exception_handler(ScorerError)
    async def on_scorer_error(_: Request, exc: ScorerError) -> JSONResponse:
        headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after is not None else None
        return error_response(exc.code, exc.message, exc.details, headers=headers)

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
        loc = first.get("loc", ())
        where = ".".join(str(p) for p in loc[1:]) if len(loc) > 1 else str(loc[0]) if loc else ""
        msg = first.get("msg", "invalid")
        return error_response(ErrorCode.INVALID_REQUEST, f"{where}: {msg}" if where else str(msg))

    # ------------------------------------------------------------------
    # Meta & Onboarding
    # ------------------------------------------------------------------

    @app.get("/v1/health", response_model=Health, tags=["meta"])
    def get_health() -> Health:
        healthy = scorer_client.is_healthy()
        return Health(
            status="ok" if healthy else "degraded",
            scorer_backend=scorer_client.backend,
            api_version=cfg.api_version,
        )

    @app.post("/v1/signup", status_code=201, response_model=SignupResponse, tags=["onboarding"])
    def signup(body: SignupRequest, request: Request) -> SignupResponse:
        _enforce_rate_limit(
            rate_limiter,
            f"signup:ip:{_client_ip(request, cfg.trust_proxy_headers)}",
            cfg.signup_rpm_per_ip,
            cfg.rate_limit_window_seconds,
            "Too many signup requests",
        )
        try:
            tenant, api_key = db.create_tenant(body.email, body.app_name, now_fn())
        except DuplicateEmailError as exc:
            raise ApiError(ErrorCode.CONFLICT, "Email already registered") from exc
        return SignupResponse(tenant_id=tenant.tenant_id, tier=tenant.tier, api_key=api_key)

    @app.get("/v1/usage", response_model=Usage, tags=["onboarding"])
    def get_usage(auth: AuthDep) -> Usage:
        return db.get_usage(auth.tenant_id, auth.tier, now_fn())

    # ------------------------------------------------------------------
    # API Key Management
    # ------------------------------------------------------------------

    @app.get("/v1/keys", response_model=ApiKeyList, tags=["keys"])
    def list_keys(auth: AuthDep) -> ApiKeyList:
        return ApiKeyList(keys=db.list_keys(auth.tenant_id))

    @app.post("/v1/keys", status_code=201, response_model=ApiKeyCreated, tags=["keys"])
    def create_key(auth: AuthDep) -> ApiKeyCreated:
        _enforce_rate_limit(
            rate_limiter,
            f"keys:key:{auth.key_id}",
            cfg.keys_rpm_per_key,
            cfg.rate_limit_window_seconds,
        )
        return db.create_key(auth.tenant_id, now_fn())

    @app.post(
        "/v1/keys/{key_id}/rotate",
        response_model=RotateKeyResponse,
        tags=["keys"],
    )
    def rotate_key(
        key_id: str,
        auth: AuthDep,
        body: Annotated[RotateKeyRequest | None, Body()] = None,
    ) -> RotateKeyResponse:
        _enforce_rate_limit(
            rate_limiter,
            f"keys:key:{auth.key_id}",
            cfg.keys_rpm_per_key,
            cfg.rate_limit_window_seconds,
        )
        req = body or RotateKeyRequest()
        try:
            new_key, expires_at = db.rotate_key(
                auth.tenant_id, key_id, req.grace_period_seconds, now_fn()
            )
        except KeyNotFoundError as exc:
            raise ApiError(ErrorCode.NOT_FOUND, "Unknown key_id") from exc
        except KeyRevokedError as exc:
            raise ApiError(ErrorCode.CONFLICT, "Key is already revoked") from exc
        return RotateKeyResponse(
            new_key=new_key,
            previous_key_id=key_id,
            previous_key_expires_at=expires_at,
        )

    @app.delete("/v1/keys/{key_id}", status_code=204, tags=["keys"])
    def revoke_key(key_id: str, auth: AuthDep) -> Response:
        try:
            db.revoke_key(auth.tenant_id, key_id, now_fn())
        except KeyNotFoundError as exc:
            raise ApiError(ErrorCode.NOT_FOUND, "Unknown key_id") from exc
        return Response(status_code=204)

    # ------------------------------------------------------------------
    # Scoring (never logs, stores, or inspects ciphertext beyond size)
    # ------------------------------------------------------------------

    @app.get("/v1/models", response_model=ModelList, tags=["scoring"])
    def list_models(_: AuthDep) -> ModelList:
        return scorer_client.list_models()

    @app.post("/v1/key-sets", status_code=201, response_model=KeySet, tags=["scoring"])
    def create_key_set(body: KeySetCreateRequest, auth: AuthDep) -> KeySet:
        now = now_fn()
        key_set = scorer_client.create_key_set(body, now)
        db.save_key_set(auth.tenant_id, key_set)
        return key_set

    @app.post("/v1/score", response_model=ScoreResponse, tags=["scoring"])
    def score(body: ScoreRequest, response: Response, auth: AuthDep) -> ScoreResponse:
        decision = _enforce_rate_limit(
            rate_limiter,
            f"score:key:{auth.key_id}",
            cfg.score_rpm_per_key,
            cfg.rate_limit_window_seconds,
        )
        now = now_fn()
        key_set = db.get_key_set(auth.tenant_id, body.key_set_id)
        if key_set is None:
            raise ApiError(ErrorCode.NOT_FOUND, "Unknown key_set_id")
        if key_set.model_version != body.model_version:
            raise ApiError(
                ErrorCode.MODEL_VERSION_MISMATCH,
                f"Key set was registered for {key_set.model_version}",
                {"live_model_version": key_set.model_version},
            )
        if (
            key_set.status in {KeySetStatus.FAILED, KeySetStatus.RELEASED}
            or now >= key_set.expires_at
        ):
            raise ApiError(ErrorCode.KEY_SET_NOT_READY, "Key set is not ready or expired")

        if not db.check_and_increment_usage(auth.tenant_id, auth.tier, "score", now):
            _, period_end = billing_period(now)
            retry_after = max(1, int((period_end - now).total_seconds()))
            raise ApiError(
                ErrorCode.QUOTA_EXCEEDED,
                "Monthly score quota exceeded",
                headers={"Retry-After": str(retry_after)},
            )

        # Log only metadata and ciphertext byte length — never the ciphertext itself.
        logger.debug(
            "score_request tenant_id=%s key_set_id=%s model_version=%s ciphertext_chars=%d",
            auth.tenant_id,
            body.key_set_id,
            body.model_version,
            len(body.ciphertext),
        )
        result = scorer_client.score(body)
        for header, value in rate_limit_headers(decision).items():
            response.headers[header] = value
        return result

    # ------------------------------------------------------------------
    # Reports (Agent 5 internals)
    # ------------------------------------------------------------------

    @app.post("/v1/reports", status_code=202, response_model=ReportAccepted, tags=["reports"])
    def create_report(
        body: ReportRequest,
        request: Request,
        response: Response,
        auth: AuthDep,
        _consent: ConsentDep,
    ) -> ReportAccepted:
        ip = _client_ip(request, cfg.trust_proxy_headers)
        key_decision = _enforce_rate_limit(
            rate_limiter,
            f"report:key:{auth.key_id}",
            cfg.report_rpm_per_key,
            cfg.rate_limit_window_seconds,
            "API key report rate limit exceeded",
        )
        _enforce_rate_limit(
            rate_limiter,
            f"report:reporter:{auth.tenant_id}:{body.reporter_id_hash}",
            cfg.report_rpm_per_reporter,
            cfg.rate_limit_window_seconds,
            "Reporter rate limit exceeded",
        )
        _enforce_rate_limit(
            rate_limiter,
            f"report:tenant:{auth.tenant_id}",
            cfg.report_rpm_per_tenant,
            cfg.rate_limit_window_seconds,
            "Tenant report rate limit exceeded",
        )
        _enforce_rate_limit(
            rate_limiter,
            f"report:ip:{ip}",
            cfg.report_rpm_per_ip,
            cfg.rate_limit_window_seconds,
            "IP report rate limit exceeded",
        )

        if not body.consent:
            raise ApiError(ErrorCode.CONSENT_REQUIRED, "Reports require consent=true")

        now = now_fn()
        if not db.check_and_increment_usage(auth.tenant_id, auth.tier, "report", now):
            _, period_end = billing_period(now)
            retry_after = max(1, int((period_end - now).total_seconds()))
            raise ApiError(
                ErrorCode.QUOTA_EXCEEDED,
                "Monthly report quota exceeded",
                headers={"Retry-After": str(retry_after)},
            )

        try:
            outcome = reporting.submit_report(auth.tenant_id, body, now)
        except ConsentRequiredError as exc:
            raise ApiError(ErrorCode.CONSENT_REQUIRED, str(exc)) from exc
        except ReporterFloodError as exc:
            raise ApiError(
                ErrorCode.RATE_LIMITED,
                str(exc),
                headers={"Retry-After": str(exc.retry_after)},
            ) from exc

        for header, value in rate_limit_headers(key_decision).items():
            response.headers[header] = value
        return outcome.accepted

    @app.get("/v1/reports", response_model=ReportPage, tags=["reports"])
    def list_reports(
        auth: AuthDep,
        cursor: Annotated[str | None, Query(max_length=512)] = None,
        limit: Annotated[int, Query(ge=1, le=limits.REPORTS_PAGE_SIZE_MAX)] = 50,
    ) -> ReportPage:
        try:
            reports, next_cursor = db.list_reports(
                tenant_id=auth.tenant_id,
                now=now_fn(),
                limit=limit,
                cursor=cursor,
            )
        except InvalidCursorError as exc:
            raise ApiError(ErrorCode.INVALID_REQUEST, str(exc)) from exc
        return ReportPage(reports=reports, next_cursor=next_cursor)

    return app


app = create_app()
