"""Pydantic models for every schema in contracts/openapi.yaml (`components.schemas`)."""

from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints

from . import limits
from .errors import ErrorCode

TenantId = Annotated[str, StringConstraints(pattern=r"^tn_[0-9a-z]{26}$")]
KeyId = Annotated[str, StringConstraints(pattern=r"^key_[0-9a-z]{26}$")]
KeySetId = Annotated[str, StringConstraints(pattern=r"^ks_[0-9a-f]{32}$")]
ModelVersion = Annotated[
    str,
    StringConstraints(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*@[0-9]+\.[0-9]+\.[0-9]+$", max_length=64),
]
ReportId = Annotated[str, StringConstraints(pattern=r"^rp_[0-9a-z]{26}$")]
Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Base64Ciphertext = Annotated[
    str,
    StringConstraints(
        pattern=r"^[A-Za-z0-9+/]*={0,2}$",
        min_length=4,
        max_length=limits.MAX_CIPHERTEXT_BASE64_CHARS,
    ),
]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Tier(StrEnum):
    FREE = "free"
    EARLY_ACCESS = "early_access"


class ScorerBackend(StrEnum):
    MOCK = "mock"
    EML = "eml"


class CiphertextEncoding(StrEnum):
    MOCK_V1 = "mock-v1"
    BELFORT_EML = "belfort-eml"


class ModelStatus(StrEnum):
    LIVE = "live"
    SHADOW = "shadow"
    RETIRED = "retired"


class KeySetStatus(StrEnum):
    AWAITING_KEYS = "awaiting_keys"
    READY = "ready"
    FAILED = "failed"
    RELEASED = "released"


class ReportLabel(StrEnum):
    SPAM = "spam"
    PHISHING = "phishing"
    NOT_SPAM = "not_spam"


class ErrorBody(_Model):
    code: ErrorCode
    message: str = Field(max_length=1024)
    request_id: str = Field(max_length=64)
    details: dict[str, Any] | None = None


class Error(_Model):
    error: ErrorBody


class Health(_Model):
    status: Literal["ok", "degraded"]
    scorer_backend: ScorerBackend
    api_version: str = Field(max_length=32)


class SignupRequest(_Model):
    email: str = Field(max_length=254, pattern=r"^[^@\s]+@[^@\s]+$")
    app_name: str = Field(min_length=1, max_length=100)


class ApiKey(_Model):
    key_id: KeyId
    prefix: str = Field(max_length=16)
    created_at: AwareDatetime
    last_used_at: AwareDatetime | None
    expires_at: AwareDatetime | None
    revoked_at: AwareDatetime | None


class ApiKeyCreated(_Model):
    key: ApiKey
    secret: str = Field(pattern=r"^bfk_(live|test)_[A-Za-z0-9]{32,64}$")


class ApiKeyList(_Model):
    keys: list[ApiKey]


class SignupResponse(_Model):
    tenant_id: TenantId
    tier: Tier
    api_key: ApiKeyCreated


class RotateKeyRequest(_Model):
    grace_period_seconds: int = Field(default=3600, ge=0, le=604_800)


class RotateKeyResponse(_Model):
    new_key: ApiKeyCreated
    previous_key_id: KeyId
    previous_key_expires_at: AwareDatetime


class UsageCounter(_Model):
    used: int = Field(ge=0)
    limit: int | None = Field(ge=0)


class Usage(_Model):
    tenant_id: TenantId
    tier: Tier
    period_start: AwareDatetime
    period_end: AwareDatetime
    score: UsageCounter
    report: UsageCounter


class EmbedderSpec(_Model):
    name: Literal["sentence-transformers/all-MiniLM-L6-v2"]
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    license: Literal["Apache-2.0"]
    dimensions: Literal[384]
    max_tokens: Literal[256]
    normalized: Literal[True]


class HeadSpec(_Model):
    architecture: Literal["square_mlp"]
    input_dim: Literal[384]
    hidden_dim: Literal[32]
    activation: Literal["square"]
    output: Literal["logit"]


class ModelInfo(_Model):
    model_version: ModelVersion
    status: ModelStatus
    embedder: EmbedderSpec
    head: HeadSpec
    ciphertext_encodings: list[CiphertextEncoding] = Field(min_length=1)
    created_at: AwareDatetime


class ModelList(_Model):
    live_model_version: ModelVersion
    models: list[ModelInfo]


class KeySetCreateRequest(_Model):
    model_version: ModelVersion
    label: str | None = Field(default=None, max_length=100)
    mock_evaluation_key: str | None = Field(default=None, max_length=44)


class KeySet(_Model):
    key_set_id: KeySetId
    model_version: ModelVersion
    status: KeySetStatus
    created_at: AwareDatetime
    expires_at: AwareDatetime
    eml_client_token: str | None = Field(max_length=4096)


class ScoreRequest(_Model):
    model_version: ModelVersion
    key_set_id: KeySetId
    ciphertext_encoding: CiphertextEncoding
    ciphertext: Base64Ciphertext


class ScoreResponse(_Model):
    request_id: str = Field(max_length=64)
    model_version: ModelVersion
    key_set_id: KeySetId
    ciphertext_encoding: CiphertextEncoding
    ciphertext: Base64Ciphertext
    latency_ms: int = Field(ge=0)


class ReportRequest(_Model):
    message: str = Field(min_length=1, max_length=limits.MAX_REPORT_MESSAGE_CHARS)
    label: ReportLabel
    consent: bool
    reported_at: AwareDatetime
    client_model_version: ModelVersion
    embedder_version: str = Field(max_length=128)
    reporter_id_hash: Sha256Hex


class ReportAccepted(_Model):
    report_id: ReportId
    deduplicated: bool
    received_at: AwareDatetime


class StoredReport(_Model):
    report_id: ReportId
    message: str = Field(max_length=limits.MAX_REPORT_MESSAGE_CHARS)
    label: ReportLabel
    reported_at: AwareDatetime
    received_at: AwareDatetime
    client_model_version: ModelVersion
    embedder_version: str = Field(max_length=128)
    reporter_id_hash: Sha256Hex


class ReportPage(_Model):
    reports: list[StoredReport] = Field(max_length=limits.REPORTS_PAGE_SIZE_MAX)
    next_cursor: str | None = Field(max_length=512)


class ReportWebhookEvent(_Model):
    event_id: str = Field(max_length=64)
    type: Literal["report.created"]
    created_at: AwareDatetime
    tenant_id: TenantId
    report: StoredReport


SCHEMA_MODELS: dict[str, type[BaseModel]] = {
    cls.__name__: cls
    for cls in (
        ErrorBody, Error, Health, SignupRequest, ApiKey, ApiKeyCreated, ApiKeyList,
        SignupResponse, RotateKeyRequest, RotateKeyResponse, UsageCounter, Usage,
        EmbedderSpec, HeadSpec, ModelInfo, ModelList, KeySetCreateRequest, KeySet,
        ScoreRequest, ScoreResponse, ReportRequest, ReportAccepted, StoredReport,
        ReportPage, ReportWebhookEvent,
    )
}  # fmt: skip

SCHEMA_ENUMS: dict[str, type[StrEnum]] = {
    cls.__name__: cls
    for cls in (
        ErrorCode, Tier, ScorerBackend, CiphertextEncoding, ModelStatus, KeySetStatus, ReportLabel,
    )
}  # fmt: skip
