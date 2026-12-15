"""Exceptions raised by the Blindfold Python SDK."""

from typing import Any

from blindfold_contracts.errors import ErrorCode


class BlindfoldError(Exception):
    """Base error for all Blindfold SDK failures."""


class ConsentRequiredError(BlindfoldError):
    """Raised when report() is called without explicit user consent (consent=True)."""


class CipherError(BlindfoldError):
    """Raised when encrypting an embedding or decrypting a score fails."""


class EmbedderNotInstalledError(BlindfoldError):
    """Raised when the optional local MiniLM embedder dependency is not installed."""


class ApiError(BlindfoldError):
    """Error returned by the Blindfold HTTP API."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        code: ErrorCode | None = None,
        request_id: str | None = None,
        details: dict[str, Any] | None = None,
        retry_after: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.request_id = request_id
        self.details = details
        self.retry_after = retry_after


class ModelVersionMismatchError(ApiError):
    """Raised when the client's model_version does not match what the server serves."""

    def __init__(
        self,
        message: str,
        *,
        client_model_version: str,
        live_model_version: str | None = None,
        status_code: int = 409,
        request_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status_code,
            code=ErrorCode.MODEL_VERSION_MISMATCH,
            request_id=request_id,
            details=details,
        )
        self.client_model_version = client_model_version
        self.live_model_version = live_model_version
