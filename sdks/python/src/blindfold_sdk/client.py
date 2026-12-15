"""Blindfold Python client for encrypted spam/phishing scoring and opt-in reporting."""

import hashlib
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from types import TracebackType
from typing import Any

import httpx
from blindfold_contracts import limits, model_spec
from blindfold_contracts.errors import ErrorCode
from blindfold_contracts.models import (
    Error,
    Health,
    KeySet,
    KeySetCreateRequest,
    KeySetStatus,
    ModelInfo,
    ModelList,
    ReportAccepted,
    ReportLabel,
    ReportPage,
    ReportRequest,
    ScoreRequest,
    ScoreResponse,
    SignupRequest,
    SignupResponse,
)

from .cipher import CipherBackend, MockV1Cipher
from .embedder import Embedder, SentenceTransformersEmbedder
from .errors import ApiError, CipherError, ConsentRequiredError, ModelVersionMismatchError
from .keystore import KeyStore, MemoryKeyStore, StoredKeyMaterial
from .projection import OrthogonalProjector

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_EXPIRY_SKEW = timedelta(seconds=30)


def sigmoid(logit: float) -> float:
    """Numerically stable sigmoid computed client-side after decryption."""
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_val = math.exp(logit)
    return exp_val / (1.0 + exp_val)


def hash_reporter_id(reporter_id: str, *, salt: str = "") -> str:
    """Hash a tenant-scoped reporter identifier to lowercase 64-char hex SHA-256."""
    if not reporter_id:
        raise ValueError("reporter_id must be non-empty")
    material = f"{salt}:{reporter_id}" if salt else reporter_id
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ScoreResult:
    """Decrypted spam/phishing score computed on the client."""

    logit: float
    probability: float
    flagged: bool
    threshold: float
    model_version: str
    key_set_id: str
    request_id: str
    latency_ms: int


class BlindfoldClient:
    """Drop-in client for the Blindfold encrypted scoring and reporting API.

    Scoring runs local MiniLM embedding, encrypts the embedding on-device, posts only
    ciphertext to `POST /v1/score`, decrypts the returned logit locally, and applies
    sigmoid and thresholding client-side.

    Reporting (`report()`) sends the message **in plaintext** by design and is gated on
    an explicit `consent=True` flag set by the host app after an explicit user action.
    """

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "http://localhost:8000",
        model_version: str = model_spec.DEFAULT_MODEL_VERSION,
        threshold: float = 0.5,
        embedder: Embedder | None = None,
        projector: OrthogonalProjector | None = None,
        key_store: KeyStore | None = None,
        cipher: CipherBackend | None = None,
        key_set_label: str | None = None,
        timeout: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("api_key must be non-empty")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {threshold}")
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self.model_version = model_version
        self.threshold = threshold
        self.embedder: Embedder = embedder or SentenceTransformersEmbedder()
        self.projector = projector
        self.key_store: KeyStore = key_store or MemoryKeyStore()
        self.cipher: CipherBackend = cipher or MockV1Cipher()
        self._key_set_label = key_set_label
        self._owns_http = http_client is None
        self._http = http_client or httpx.Client(base_url=self._base_url, timeout=timeout)

    def __enter__(self) -> "BlindfoldClient":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
        }

    def _raise_for_response(self, response: httpx.Response) -> None:
        self._check_response(response, self.model_version)

    @staticmethod
    def _check_response(
        response: httpx.Response, model_version: str = model_spec.DEFAULT_MODEL_VERSION
    ) -> None:
        if 200 <= response.status_code < 300:
            return
        retry_after_raw = response.headers.get("retry-after")
        retry_after = (
            int(retry_after_raw) if retry_after_raw and retry_after_raw.isdigit() else None
        )
        code: ErrorCode | None = None
        message = f"HTTP {response.status_code}"
        request_id: str | None = None
        details: dict[str, Any] | None = None
        try:
            parsed = Error.model_validate(response.json())
            code = parsed.error.code
            message = parsed.error.message
            request_id = parsed.error.request_id
            details = parsed.error.details
        except Exception:
            if response.text:
                message = response.text[:1024]

        if code == ErrorCode.MODEL_VERSION_MISMATCH:
            live = details.get("live_model_version") if isinstance(details, dict) else None
            raise ModelVersionMismatchError(
                message,
                client_model_version=model_version,
                live_model_version=live if isinstance(live, str) else None,
                status_code=response.status_code,
                request_id=request_id,
                details=details,
            )
        if code == ErrorCode.CONSENT_REQUIRED:
            raise ConsentRequiredError(message)
        raise ApiError(
            message,
            status_code=response.status_code,
            code=code,
            request_id=request_id,
            details=details,
            retry_after=retry_after,
        )

    @staticmethod
    def signup(
        email: str,
        app_name: str,
        *,
        base_url: str = "http://localhost:8000",
        timeout: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> SignupResponse:
        """Create a tenant and receive its initial API key secret."""
        body = SignupRequest(email=email, app_name=app_name)
        url = f"{base_url.rstrip('/')}/v1/signup"
        payload = body.model_dump(mode="json")
        if http_client is None:
            response = httpx.post(url, json=payload, timeout=timeout)
        else:
            response = http_client.post(url, json=payload)
        BlindfoldClient._check_response(response)
        return SignupResponse.model_validate(response.json())

    def health(self) -> Health:
        """Fetch service health (`GET /v1/health`)."""
        resp = self._http.get(f"{self._base_url}/v1/health", headers={"Accept": "application/json"})
        self._raise_for_response(resp)
        return Health.model_validate(resp.json())

    def list_models(self) -> ModelList:
        """Fetch model versions served by the API (`GET /v1/models`)."""
        resp = self._http.get(f"{self._base_url}/v1/models", headers=self._headers())
        self._raise_for_response(resp)
        return ModelList.model_validate(resp.json())

    def check_model_version(self) -> ModelInfo:
        """Verify that the server serves `self.model_version`; raises on mismatch."""
        model_list = self.list_models()
        for info in model_list.models:
            if info.model_version == self.model_version:
                return info
        raise ModelVersionMismatchError(
            f"Client model_version {self.model_version!r} is not served by the API "
            f"(live: {model_list.live_model_version!r})",
            client_model_version=self.model_version,
            live_model_version=model_list.live_model_version,
            status_code=409,
            details={"live_model_version": model_list.live_model_version},
        )

    def _load_or_create_seed(self) -> StoredKeyMaterial:
        existing = self.key_store.load()
        if existing is not None:
            return existing
        material = StoredKeyMaterial(seed=self.cipher.generate_seed())
        self.key_store.save(material)
        return material

    def _is_cached_key_set_valid(self, material: StoredKeyMaterial) -> bool:
        if not material.key_set_id or material.model_version != self.model_version:
            return False
        if material.expires_at is None:
            return True
        now = datetime.now(UTC)
        return now + _EXPIRY_SKEW < material.expires_at

    def ensure_key_set(self, *, force_new: bool = False) -> StoredKeyMaterial:
        """Ensure a local secret seed exists and is registered with `/v1/key-sets`."""
        material = self._load_or_create_seed()
        if not force_new and self._is_cached_key_set_valid(material):
            return material

        body = KeySetCreateRequest(
            model_version=self.model_version,
            label=self._key_set_label,
            mock_evaluation_key=self.cipher.evaluation_key_b64(material.seed),
        )
        resp = self._http.post(
            f"{self._base_url}/v1/key-sets",
            headers=self._headers(),
            json=body.model_dump(mode="json", exclude_none=True),
        )
        self._raise_for_response(resp)
        key_set = KeySet.model_validate(resp.json())
        if key_set.model_version != self.model_version:
            raise ModelVersionMismatchError(
                f"Server registered key set for {key_set.model_version!r}, "
                f"expected {self.model_version!r}",
                client_model_version=self.model_version,
                live_model_version=key_set.model_version,
            )
        if key_set.status != KeySetStatus.READY:
            raise ApiError(
                f"Key set {key_set.key_set_id} is not ready (status={key_set.status})",
                status_code=409,
                code=ErrorCode.KEY_SET_NOT_READY,
            )
        updated = StoredKeyMaterial(
            seed=material.seed,
            key_set_id=key_set.key_set_id,
            model_version=key_set.model_version,
            expires_at=key_set.expires_at,
        )
        self.key_store.save(updated)
        return updated

    def score(self, text: str, *, threshold: float | None = None) -> ScoreResult:
        """Embed `text` locally, encrypt, call `/v1/score`, decrypt, sigmoid & threshold."""
        embedding = self.embedder.embed(text)
        return self.score_embedding(embedding, threshold=threshold)

    def score_embedding(
        self,
        embedding: Sequence[float],
        *,
        threshold: float | None = None,
    ) -> ScoreResult:
        """Encrypt a precomputed embedding, call `/v1/score`, decrypt, sigmoid & threshold."""
        active_threshold = self.threshold if threshold is None else threshold
        if not 0.0 <= active_threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {active_threshold}")
        features: Sequence[float] = (
            self.projector.project(embedding) if self.projector is not None else embedding
        )
        material = self.ensure_key_set()
        try:
            score_resp = self._post_score(material, features)
        except ApiError as exc:
            if exc.code not in {ErrorCode.NOT_FOUND, ErrorCode.KEY_SET_NOT_READY}:
                raise
            # Scorer may have restarted or evicted the cached key set; re-register once.
            material = self.ensure_key_set(force_new=True)
            score_resp = self._post_score(material, features)

        if score_resp.model_version != self.model_version:
            raise ModelVersionMismatchError(
                f"Server scored with {score_resp.model_version!r}, expected {self.model_version!r}",
                client_model_version=self.model_version,
                live_model_version=score_resp.model_version,
                request_id=score_resp.request_id,
            )
        if score_resp.key_set_id != material.key_set_id:
            raise CipherError(
                f"Response key_set_id {score_resp.key_set_id!r} does not match "
                f"request key_set_id {material.key_set_id!r}"
            )
        logit = self.cipher.decrypt_logit(material.seed, score_resp.ciphertext)
        probability = sigmoid(logit)
        return ScoreResult(
            logit=logit,
            probability=probability,
            flagged=probability >= active_threshold,
            threshold=active_threshold,
            model_version=score_resp.model_version,
            key_set_id=score_resp.key_set_id,
            request_id=score_resp.request_id,
            latency_ms=score_resp.latency_ms,
        )

    def _post_score(
        self,
        material: StoredKeyMaterial,
        features: Sequence[float],
    ) -> ScoreResponse:
        if material.key_set_id is None:
            raise CipherError("Key set registration did not yield a key_set_id")
        ciphertext_b64 = self.cipher.encrypt_embedding(material.seed, features)
        request_body = ScoreRequest(
            model_version=self.model_version,
            key_set_id=material.key_set_id,
            ciphertext_encoding=self.cipher.encoding,
            ciphertext=ciphertext_b64,
        )
        resp = self._http.post(
            f"{self._base_url}/v1/score",
            headers=self._headers(),
            json=request_body.model_dump(mode="json"),
        )
        self._raise_for_response(resp)
        return ScoreResponse.model_validate(resp.json())

    def report(
        self,
        message: str,
        label: ReportLabel | str,
        *,
        consent: bool = False,
        reporter_id: str | None = None,
        reporter_id_hash: str | None = None,
        reporter_salt: str = "",
        reported_at: datetime | None = None,
    ) -> ReportAccepted:
        """Report a message to `/v1/reports` **in plaintext** after explicit user consent.

        WARNING: Unlike `score()`, `report()` transmits `message` in plaintext by design so
        the training pipeline can learn from user-flagged messages. It refuses to send
        anything unless `consent=True` is explicitly passed by the host application.
        """
        if consent is not True:
            raise ConsentRequiredError(
                "Reporting sends the message in plaintext and requires explicit consent=True "
                "set by the host app after an explicit user action."
            )
        if not message:
            raise ValueError("message must be non-empty")
        if len(message) > limits.MAX_REPORT_MESSAGE_CHARS:
            raise ValueError(
                f"message exceeds {limits.MAX_REPORT_MESSAGE_CHARS} characters ({len(message)})"
            )
        resolved_label = label if isinstance(label, ReportLabel) else ReportLabel(label)
        resolved_hash = self._resolve_reporter_hash(
            reporter_id=reporter_id,
            reporter_id_hash=reporter_id_hash,
            reporter_salt=reporter_salt,
        )
        timestamp = reported_at if reported_at is not None else datetime.now(UTC)
        if timestamp.tzinfo is None:
            raise ValueError("reported_at must be timezone-aware")

        request_body = ReportRequest(
            message=message,
            label=resolved_label,
            consent=True,
            reported_at=timestamp,
            client_model_version=self.model_version,
            embedder_version=self.embedder.version,
            reporter_id_hash=resolved_hash,
        )
        resp = self._http.post(
            f"{self._base_url}/v1/reports",
            headers=self._headers(),
            json=request_body.model_dump(mode="json"),
        )
        self._raise_for_response(resp)
        return ReportAccepted.model_validate(resp.json())

    def list_reports(self, *, cursor: str | None = None, limit: int | None = None) -> ReportPage:
        """Fetch one page of the authenticated tenant's reports, newest first."""
        params: dict[str, str | int] = {}
        if cursor is not None:
            params["cursor"] = cursor
        if limit is not None:
            params["limit"] = limit
        resp = self._http.get(
            f"{self._base_url}/v1/reports", params=params, headers=self._headers()
        )
        self._raise_for_response(resp)
        return ReportPage.model_validate(resp.json())

    def _resolve_reporter_hash(
        self,
        *,
        reporter_id: str | None,
        reporter_id_hash: str | None,
        reporter_salt: str,
    ) -> str:
        if reporter_id is not None and reporter_id_hash is not None:
            raise ValueError("Pass either reporter_id or reporter_id_hash, not both")
        if reporter_id_hash is not None:
            if not _SHA256_HEX_RE.match(reporter_id_hash):
                raise ValueError("reporter_id_hash must be a 64-character lowercase hex SHA-256")
            return reporter_id_hash
        if reporter_id is not None:
            return hash_reporter_id(reporter_id, salt=reporter_salt)
        # Fall back to a stable pseudonymous hash derived from the local key fingerprint.
        material = self._load_or_create_seed()
        fp_hex = self.cipher.fingerprint_hex(material.seed)
        return hash_reporter_id(f"key-fp:{fp_hex}", salt=reporter_salt)
