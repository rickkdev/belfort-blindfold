"""Configuration for the Blindfold public API."""

from __future__ import annotations

import base64
import os
import secrets
from dataclasses import dataclass, field

from blindfold_contracts.models import ScorerBackend
from cryptography.fernet import Fernet


def _default_fernet_key() -> bytes:
    return Fernet.generate_key()


def _default_pepper() -> bytes:
    return secrets.token_bytes(32)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw is not None else default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw is not None else default


@dataclass(frozen=True)
class ApiSettings:
    db_path: str = ":memory:"
    report_encryption_key: bytes = field(default_factory=_default_fernet_key)
    api_key_pepper: bytes = field(default_factory=_default_pepper)
    scorer_backend: ScorerBackend = ScorerBackend.MOCK
    scorer_url: str | None = None
    scorer_bearer_token: str = "bfk_internal_proxy"
    api_version: str = "0.1.0"

    # Free-tier monthly quotas
    free_tier_score_limit: int = 10_000
    free_tier_report_limit: int = 1_000

    # Key set TTL & report retention
    key_set_ttl_seconds: int = 86_400
    report_retention_days: int = 90

    # Sliding-window rate limits
    rate_limit_window_seconds: int = 60
    score_rpm_per_key: int = 120
    report_rpm_per_key: int = 60
    report_rpm_per_reporter: int = 10
    report_rpm_per_tenant: int = 300
    report_rpm_per_ip: int = 60
    signup_rpm_per_ip: int = 10
    keys_rpm_per_key: int = 30

    # Abuse protection & poisoning detection
    flood_window_seconds: int = 3600
    flood_cap_per_reporter_window: int = 20
    poisoning_flip_window_seconds: int = 3600
    poisoning_min_conflicting_reporters: int = 2
    poisoning_min_total_reports: int = 3

    # Webhook delivery
    webhook_timeout_seconds: float = 5.0

    # Proxy header trust (off by default to prevent IP rate-limit spoofing)
    trust_proxy_headers: bool = False

    @classmethod
    def from_env(cls) -> ApiSettings:
        enc_key_raw = os.environ.get("BLINDFOLD_REPORT_ENCRYPTION_KEY")
        enc_key = enc_key_raw.encode("ascii") if enc_key_raw else _default_fernet_key()

        pepper_raw = os.environ.get("BLINDFOLD_API_KEY_PEPPER")
        pepper = base64.b64decode(pepper_raw) if pepper_raw else _default_pepper()

        backend_raw = os.environ.get("BLINDFOLD_SCORER_BACKEND", "mock").lower()
        backend = ScorerBackend(backend_raw)

        return cls(
            db_path=os.environ.get("BLINDFOLD_DB_PATH", ":memory:"),
            report_encryption_key=enc_key,
            api_key_pepper=pepper,
            scorer_backend=backend,
            scorer_url=os.environ.get("BLINDFOLD_SCORER_URL"),
            scorer_bearer_token=os.environ.get("BLINDFOLD_SCORER_TOKEN", "bfk_internal_proxy"),
            free_tier_score_limit=_env_int("BLINDFOLD_FREE_SCORE_LIMIT", 10_000),
            free_tier_report_limit=_env_int("BLINDFOLD_FREE_REPORT_LIMIT", 1_000),
            key_set_ttl_seconds=_env_int("BLINDFOLD_KEY_SET_TTL_SECONDS", 86_400),
            report_retention_days=_env_int("BLINDFOLD_REPORT_RETENTION_DAYS", 90),
            rate_limit_window_seconds=_env_int("BLINDFOLD_RATE_LIMIT_WINDOW_SECONDS", 60),
            score_rpm_per_key=_env_int("BLINDFOLD_SCORE_RPM_PER_KEY", 120),
            report_rpm_per_key=_env_int("BLINDFOLD_REPORT_RPM_PER_KEY", 60),
            report_rpm_per_reporter=_env_int("BLINDFOLD_REPORT_RPM_PER_REPORTER", 10),
            report_rpm_per_tenant=_env_int("BLINDFOLD_REPORT_RPM_PER_TENANT", 300),
            report_rpm_per_ip=_env_int("BLINDFOLD_REPORT_RPM_PER_IP", 60),
            signup_rpm_per_ip=_env_int("BLINDFOLD_SIGNUP_RPM_PER_IP", 10),
            keys_rpm_per_key=_env_int("BLINDFOLD_KEYS_RPM_PER_KEY", 30),
            flood_window_seconds=_env_int("BLINDFOLD_FLOOD_WINDOW_SECONDS", 3600),
            flood_cap_per_reporter_window=_env_int("BLINDFOLD_FLOOD_CAP_PER_REPORTER", 20),
            poisoning_flip_window_seconds=_env_int("BLINDFOLD_POISONING_WINDOW_SECONDS", 3600),
            poisoning_min_conflicting_reporters=_env_int("BLINDFOLD_POISONING_MIN_REPORTERS", 2),
            poisoning_min_total_reports=_env_int("BLINDFOLD_POISONING_MIN_REPORTS", 3),
            webhook_timeout_seconds=_env_float("BLINDFOLD_WEBHOOK_TIMEOUT_SECONDS", 5.0),
            trust_proxy_headers=os.environ.get("BLINDFOLD_TRUST_PROXY_HEADERS", "").lower()
            in {"1", "true", "yes"},
        )
