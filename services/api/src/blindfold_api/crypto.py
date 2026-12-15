"""ID generation, API key hashing, report text normalization, and encryption at rest."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import string
import unicodedata
from typing import Literal

from cryptography.fernet import Fernet

_LOWER_ALNUM = string.digits + string.ascii_lowercase
_ALNUM = string.ascii_letters + string.digits
_WHITESPACE_RE = re.compile(r"\s+")


def _rand_lower_alnum(length: int) -> str:
    return "".join(secrets.choice(_LOWER_ALNUM) for _ in range(length))


def new_tenant_id() -> str:
    return "tn_" + _rand_lower_alnum(26)


def new_key_id() -> str:
    return "key_" + _rand_lower_alnum(26)


def new_key_set_id() -> str:
    return "ks_" + secrets.token_hex(16)


def new_report_id() -> str:
    return "rp_" + _rand_lower_alnum(26)


def new_request_id() -> str:
    return "req_" + secrets.token_hex(13)


def new_event_id() -> str:
    return "evt_" + secrets.token_hex(13)


def new_alert_id() -> str:
    return "alt_" + _rand_lower_alnum(26)


def new_api_key_secret(env: Literal["live", "test"] = "live") -> tuple[str, str]:
    """Return ``(secret, display_prefix)`` matching the OpenAPI contract."""
    token = "".join(secrets.choice(_ALNUM) for _ in range(40))
    secret = f"bfk_{env}_{token}"
    prefix = secret[:13]  # e.g. "bfk_live_8Hq2" (13 chars, maxLength=16)
    return secret, prefix


def hash_api_key(secret: str, pepper: bytes) -> str:
    """Compute a keyed SHA-256 digest for storing API keys at rest."""
    return hmac.new(pepper, secret.encode("utf-8"), hashlib.sha256).hexdigest()


def verify_api_key_hash(secret: str, expected_hash: str, pepper: bytes) -> bool:
    return hmac.compare_digest(hash_api_key(secret, pepper), expected_hash)


def normalize_report_text(message: str) -> str:
    """Canonicalize report text for deduplication and label-flip tracking."""
    normalized = unicodedata.normalize("NFKC", message).lower()
    return _WHITESPACE_RE.sub(" ", normalized).strip()


def normalized_text_hash(message: str) -> str:
    canonical = normalize_report_text(message)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class FieldCipher:
    """Authenticated encryption at rest for stored report text and webhook secrets."""

    def __init__(self, key: bytes) -> None:
        self._fernet = Fernet(key)

    def encrypt_str(self, plaintext: str) -> str:
        return self._fernet.encrypt(plaintext.encode("utf-8")).decode("ascii")

    def decrypt_str(self, token: str) -> str:
        return self._fernet.decrypt(token.encode("ascii")).decode("utf-8")
