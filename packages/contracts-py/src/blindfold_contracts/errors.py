"""Error codes and their HTTP statuses."""

from enum import StrEnum


class ErrorCode(StrEnum):
    INVALID_REQUEST = "invalid_request"
    UNAUTHORIZED = "unauthorized"
    FORBIDDEN = "forbidden"
    NOT_FOUND = "not_found"
    CONFLICT = "conflict"
    PAYLOAD_TOO_LARGE = "payload_too_large"
    UNSUPPORTED_MEDIA_TYPE = "unsupported_media_type"
    INVALID_CIPHERTEXT = "invalid_ciphertext"
    MODEL_VERSION_MISMATCH = "model_version_mismatch"
    KEY_SET_NOT_READY = "key_set_not_ready"
    CONSENT_REQUIRED = "consent_required"
    RATE_LIMITED = "rate_limited"
    QUOTA_EXCEEDED = "quota_exceeded"
    SCORER_UNAVAILABLE = "scorer_unavailable"
    INTERNAL_ERROR = "internal_error"


HTTP_STATUS: dict[ErrorCode, int] = {
    ErrorCode.INVALID_REQUEST: 400,
    ErrorCode.UNAUTHORIZED: 401,
    ErrorCode.FORBIDDEN: 403,
    ErrorCode.NOT_FOUND: 404,
    ErrorCode.CONFLICT: 409,
    ErrorCode.PAYLOAD_TOO_LARGE: 413,
    ErrorCode.UNSUPPORTED_MEDIA_TYPE: 415,
    ErrorCode.INVALID_CIPHERTEXT: 422,
    ErrorCode.MODEL_VERSION_MISMATCH: 409,
    ErrorCode.KEY_SET_NOT_READY: 409,
    ErrorCode.CONSENT_REQUIRED: 422,
    ErrorCode.RATE_LIMITED: 429,
    ErrorCode.QUOTA_EXCEEDED: 429,
    ErrorCode.SCORER_UNAVAILABLE: 503,
    ErrorCode.INTERNAL_ERROR: 500,
}
