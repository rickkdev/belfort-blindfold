"""SQLite-backed tenant-isolated storage for Blindfold API and reporting."""

from __future__ import annotations

import base64
import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from blindfold_contracts.models import (
    ApiKey,
    ApiKeyCreated,
    KeySet,
    KeySetStatus,
    ReportLabel,
    ReportRequest,
    StoredReport,
    Tier,
    Usage,
    UsageCounter,
)

from .crypto import (
    FieldCipher,
    hash_api_key,
    new_alert_id,
    new_api_key_secret,
    new_key_id,
    new_report_id,
    new_tenant_id,
    normalized_text_hash,
)


def _iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat()


def _parse_iso(raw: str) -> datetime:
    return datetime.fromisoformat(raw).astimezone(UTC)


def _parse_optional_iso(raw: str | None) -> datetime | None:
    return _parse_iso(raw) if raw is not None else None


def billing_period(now: datetime) -> tuple[datetime, datetime]:
    """Return ``[period_start, period_end)`` for the current UTC calendar month."""
    utc = now.astimezone(UTC)
    start = datetime(utc.year, utc.month, 1, tzinfo=UTC)
    if utc.month == 12:
        end = datetime(utc.year + 1, 1, 1, tzinfo=UTC)
    else:
        end = datetime(utc.year, utc.month + 1, 1, tzinfo=UTC)
    return start, end


class DuplicateEmailError(Exception):
    pass


class KeyNotFoundError(Exception):
    pass


class KeyRevokedError(Exception):
    pass


class InvalidCursorError(Exception):
    pass


@dataclass(frozen=True)
class AuthContext:
    tenant_id: str
    key_id: str
    tier: Tier


@dataclass(frozen=True)
class TenantRecord:
    tenant_id: str
    email: str
    app_name: str
    tier: Tier
    pooled_training_opt_in: bool
    created_at: datetime


@dataclass(frozen=True)
class ReporterTrustRecord:
    tenant_id: str
    reporter_id_hash: str
    trust_score: float
    total_reports: int
    flood_violations: int
    flip_violations: int
    updated_at: datetime


@dataclass(frozen=True)
class PoisoningAlert:
    alert_id: str
    tenant_id: str
    normalized_text_hash: str
    label_counts: dict[str, int]
    distinct_reporters: int
    total_observations: int
    created_at: datetime


@dataclass(frozen=True)
class WebhookConfig:
    tenant_id: str
    url: str
    secret: str
    enabled: bool
    updated_at: datetime


@dataclass(frozen=True)
class TrainingReportRow:
    report_id: str
    tenant_id: str
    message: str
    normalized_text_hash: str
    label: ReportLabel
    reported_at: datetime
    received_at: datetime
    client_model_version: str
    embedder_version: str
    reporter_id_hash: str
    trust_weight: float


@dataclass(frozen=True)
class ReportInsertResult:
    report: StoredReport
    deduplicated: bool
    normalized_hash: str


_SCHEMA = """
CREATE TABLE IF NOT EXISTS tenants (
    tenant_id TEXT PRIMARY KEY,
    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
    app_name TEXT NOT NULL,
    tier TEXT NOT NULL,
    pooled_training_opt_in INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS api_keys (
    key_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    prefix TEXT NOT NULL,
    secret_hash TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    last_used_at TEXT,
    expires_at TEXT,
    revoked_at TEXT,
    FOREIGN KEY (tenant_id) REFERENCES tenants(tenant_id)
);
CREATE INDEX IF NOT EXISTS idx_api_keys_tenant ON api_keys(tenant_id, created_at);

CREATE TABLE IF NOT EXISTS usage_counters (
    tenant_id TEXT NOT NULL,
    period_start TEXT NOT NULL,
    score_used INTEGER NOT NULL DEFAULT 0,
    report_used INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (tenant_id, period_start)
);

CREATE TABLE IF NOT EXISTS key_sets (
    key_set_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    model_version TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    eml_client_token TEXT,
    FOREIGN KEY (tenant_id) REFERENCES tenants(tenant_id)
);
CREATE INDEX IF NOT EXISTS idx_key_sets_tenant ON key_sets(tenant_id, key_set_id);

CREATE TABLE IF NOT EXISTS reports (
    report_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    message_encrypted TEXT NOT NULL,
    normalized_text_hash TEXT NOT NULL,
    label TEXT NOT NULL,
    reported_at TEXT NOT NULL,
    received_at TEXT NOT NULL,
    client_model_version TEXT NOT NULL,
    embedder_version TEXT NOT NULL,
    reporter_id_hash TEXT NOT NULL,
    trust_weight REAL NOT NULL,
    expires_at TEXT NOT NULL,
    FOREIGN KEY (tenant_id) REFERENCES tenants(tenant_id)
);
CREATE INDEX IF NOT EXISTS idx_reports_dedup
    ON reports(tenant_id, normalized_text_hash, expires_at);
CREATE INDEX IF NOT EXISTS idx_reports_page
    ON reports(tenant_id, received_at DESC, report_id DESC);
CREATE INDEX IF NOT EXISTS idx_reports_expires
    ON reports(expires_at);

CREATE TABLE IF NOT EXISTS report_observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT NOT NULL,
    normalized_text_hash TEXT NOT NULL,
    label TEXT NOT NULL,
    reporter_id_hash TEXT NOT NULL,
    observed_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_obs_text
    ON report_observations(tenant_id, normalized_text_hash, observed_at);
CREATE INDEX IF NOT EXISTS idx_obs_reporter
    ON report_observations(tenant_id, reporter_id_hash, observed_at);

CREATE TABLE IF NOT EXISTS reporter_trust (
    tenant_id TEXT NOT NULL,
    reporter_id_hash TEXT NOT NULL,
    trust_score REAL NOT NULL,
    total_reports INTEGER NOT NULL,
    flood_violations INTEGER NOT NULL,
    flip_violations INTEGER NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (tenant_id, reporter_id_hash)
);

CREATE TABLE IF NOT EXISTS poisoning_alerts (
    alert_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    normalized_text_hash TEXT NOT NULL,
    labels_json TEXT NOT NULL,
    distinct_reporters INTEGER NOT NULL,
    total_observations INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_alerts_tenant
    ON poisoning_alerts(tenant_id, created_at DESC);

CREATE TABLE IF NOT EXISTS tenant_webhooks (
    tenant_id TEXT PRIMARY KEY,
    url TEXT NOT NULL,
    secret_encrypted TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (tenant_id) REFERENCES tenants(tenant_id)
);
"""


def _encode_cursor(received_at: datetime, report_id: str) -> str:
    payload = json.dumps({"r": _iso(received_at), "i": report_id}, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(payload).decode("ascii")


def _decode_cursor(cursor: str) -> tuple[str, str]:
    try:
        raw = base64.urlsafe_b64decode(cursor.encode("ascii"))
        obj = json.loads(raw.decode("utf-8"))
        if not isinstance(obj, dict) or "r" not in obj or "i" not in obj:
            raise InvalidCursorError("malformed cursor")
        received_iso = str(obj["r"])
        report_id = str(obj["i"])
        _parse_iso(received_iso)
        return received_iso, report_id
    except InvalidCursorError:
        raise
    except Exception as exc:
        raise InvalidCursorError("invalid cursor") from exc


class ApiStore:
    """Thread-safe SQLite store enforcing strict per-tenant isolation."""

    def __init__(
        self,
        db_path: str,
        cipher: FieldCipher,
        api_key_pepper: bytes,
        free_score_limit: int = 10_000,
        free_report_limit: int = 1_000,
    ) -> None:
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._cipher = cipher
        self._pepper = api_key_pepper
        self._free_score_limit = free_score_limit
        self._free_report_limit = free_report_limit
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Tenants & API keys
    # ------------------------------------------------------------------

    def create_tenant(
        self,
        email: str,
        app_name: str,
        now: datetime,
        tier: Tier = Tier.FREE,
    ) -> tuple[TenantRecord, ApiKeyCreated]:
        tenant_id = new_tenant_id()
        now_iso = _iso(now)
        secret, prefix = new_api_key_secret("live")
        key_id = new_key_id()
        secret_hash = hash_api_key(secret, self._pepper)

        with self._lock:
            try:
                self._conn.execute(
                    """
                    INSERT INTO tenants (
                        tenant_id, email, app_name, tier, pooled_training_opt_in, created_at
                    ) VALUES (?, ?, ?, ?, 0, ?)
                    """,
                    (tenant_id, email.strip().lower(), app_name, tier.value, now_iso),
                )
            except sqlite3.IntegrityError as exc:
                self._conn.rollback()
                raise DuplicateEmailError("Email already registered") from exc
            self._conn.execute(
                """
                INSERT INTO api_keys (
                    key_id, tenant_id, prefix, secret_hash, created_at,
                    last_used_at, expires_at, revoked_at
                ) VALUES (?, ?, ?, ?, ?, NULL, NULL, NULL)
                """,
                (key_id, tenant_id, prefix, secret_hash, now_iso),
            )
            self._conn.commit()

        tenant = TenantRecord(
            tenant_id=tenant_id,
            email=email.strip().lower(),
            app_name=app_name,
            tier=tier,
            pooled_training_opt_in=False,
            created_at=now,
        )
        created_key = ApiKeyCreated(
            key=ApiKey(
                key_id=key_id,
                prefix=prefix,
                created_at=now,
                last_used_at=None,
                expires_at=None,
                revoked_at=None,
            ),
            secret=secret,
        )
        return tenant, created_key

    def set_pooled_training_opt_in(self, tenant_id: str, opt_in: bool) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE tenants SET pooled_training_opt_in = ? WHERE tenant_id = ?",
                (1 if opt_in else 0, tenant_id),
            )
            self._conn.commit()

    def authenticate_key(self, secret: str, now: datetime) -> AuthContext | None:
        secret_hash = hash_api_key(secret, self._pepper)
        with self._lock:
            row = self._conn.execute(
                """
                SELECT k.key_id, k.tenant_id, k.expires_at, k.revoked_at, t.tier
                FROM api_keys k
                JOIN tenants t ON t.tenant_id = k.tenant_id
                WHERE k.secret_hash = ?
                """,
                (secret_hash,),
            ).fetchone()
            if row is None:
                return None
            if row["revoked_at"] is not None:
                return None
            expires_at = _parse_optional_iso(row["expires_at"])
            if expires_at is not None and now >= expires_at:
                return None
            self._conn.execute(
                "UPDATE api_keys SET last_used_at = ? WHERE key_id = ?",
                (_iso(now), row["key_id"]),
            )
            self._conn.commit()
            return AuthContext(
                tenant_id=str(row["tenant_id"]),
                key_id=str(row["key_id"]),
                tier=Tier(str(row["tier"])),
            )

    def _row_to_api_key(self, row: sqlite3.Row) -> ApiKey:
        return ApiKey(
            key_id=str(row["key_id"]),
            prefix=str(row["prefix"]),
            created_at=_parse_iso(str(row["created_at"])),
            last_used_at=_parse_optional_iso(row["last_used_at"]),
            expires_at=_parse_optional_iso(row["expires_at"]),
            revoked_at=_parse_optional_iso(row["revoked_at"]),
        )

    def list_keys(self, tenant_id: str) -> list[ApiKey]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT key_id, prefix, created_at, last_used_at, expires_at, revoked_at
                FROM api_keys
                WHERE tenant_id = ?
                ORDER BY created_at ASC, key_id ASC
                """,
                (tenant_id,),
            ).fetchall()
            return [self._row_to_api_key(r) for r in rows]

    def create_key(self, tenant_id: str, now: datetime) -> ApiKeyCreated:
        secret, prefix = new_api_key_secret("live")
        key_id = new_key_id()
        secret_hash = hash_api_key(secret, self._pepper)
        now_iso = _iso(now)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO api_keys (
                    key_id, tenant_id, prefix, secret_hash, created_at,
                    last_used_at, expires_at, revoked_at
                ) VALUES (?, ?, ?, ?, ?, NULL, NULL, NULL)
                """,
                (key_id, tenant_id, prefix, secret_hash, now_iso),
            )
            self._conn.commit()
        return ApiKeyCreated(
            key=ApiKey(
                key_id=key_id,
                prefix=prefix,
                created_at=now,
                last_used_at=None,
                expires_at=None,
                revoked_at=None,
            ),
            secret=secret,
        )

    def rotate_key(
        self,
        tenant_id: str,
        key_id: str,
        grace_period_seconds: int,
        now: datetime,
    ) -> tuple[ApiKeyCreated, datetime]:
        expires_at = now + timedelta(seconds=grace_period_seconds)
        secret, prefix = new_api_key_secret("live")
        new_id = new_key_id()
        secret_hash = hash_api_key(secret, self._pepper)
        now_iso = _iso(now)
        exp_iso = _iso(expires_at)

        with self._lock:
            row = self._conn.execute(
                """
                SELECT key_id, expires_at, revoked_at FROM api_keys
                WHERE key_id = ? AND tenant_id = ?
                """,
                (key_id, tenant_id),
            ).fetchone()
            if row is None:
                raise KeyNotFoundError(key_id)
            if row["revoked_at"] is not None:
                raise KeyRevokedError(key_id)
            existing_exp = _parse_optional_iso(row["expires_at"])
            if existing_exp is not None and now >= existing_exp:
                raise KeyRevokedError(key_id)
            self._conn.execute(
                "UPDATE api_keys SET expires_at = ? WHERE key_id = ? AND tenant_id = ?",
                (exp_iso, key_id, tenant_id),
            )
            self._conn.execute(
                """
                INSERT INTO api_keys (
                    key_id, tenant_id, prefix, secret_hash, created_at,
                    last_used_at, expires_at, revoked_at
                ) VALUES (?, ?, ?, ?, ?, NULL, NULL, NULL)
                """,
                (new_id, tenant_id, prefix, secret_hash, now_iso),
            )
            self._conn.commit()

        created = ApiKeyCreated(
            key=ApiKey(
                key_id=new_id,
                prefix=prefix,
                created_at=now,
                last_used_at=None,
                expires_at=None,
                revoked_at=None,
            ),
            secret=secret,
        )
        return created, expires_at

    def revoke_key(self, tenant_id: str, key_id: str, now: datetime) -> None:
        with self._lock:
            row = self._conn.execute(
                "SELECT key_id FROM api_keys WHERE key_id = ? AND tenant_id = ?",
                (key_id, tenant_id),
            ).fetchone()
            if row is None:
                raise KeyNotFoundError(key_id)
            self._conn.execute(
                """
                UPDATE api_keys
                SET revoked_at = COALESCE(revoked_at, ?)
                WHERE key_id = ? AND tenant_id = ?
                """,
                (_iso(now), key_id, tenant_id),
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Usage & Quotas
    # ------------------------------------------------------------------

    def _limits_for_tier(self, tier: Tier) -> tuple[int | None, int | None]:
        if tier == Tier.FREE:
            return self._free_score_limit, self._free_report_limit
        return None, None

    def get_usage(self, tenant_id: str, tier: Tier, now: datetime) -> Usage:
        period_start, period_end = billing_period(now)
        score_limit, report_limit = self._limits_for_tier(tier)
        with self._lock:
            row = self._conn.execute(
                """
                SELECT score_used, report_used FROM usage_counters
                WHERE tenant_id = ? AND period_start = ?
                """,
                (tenant_id, _iso(period_start)),
            ).fetchone()
        score_used = int(row["score_used"]) if row else 0
        report_used = int(row["report_used"]) if row else 0
        return Usage(
            tenant_id=tenant_id,
            tier=tier,
            period_start=period_start,
            period_end=period_end,
            score=UsageCounter(used=score_used, limit=score_limit),
            report=UsageCounter(used=report_used, limit=report_limit),
        )

    def check_and_increment_usage(
        self,
        tenant_id: str,
        tier: Tier,
        kind: str,
        now: datetime,
    ) -> bool:
        """Atomically check quota and increment usage. Returns False if quota exceeded."""
        period_start, _ = billing_period(now)
        period_iso = _iso(period_start)
        score_limit, report_limit = self._limits_for_tier(tier)
        limit = score_limit if kind == "score" else report_limit
        col = "score_used" if kind == "score" else "report_used"

        with self._lock:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO usage_counters
                    (tenant_id, period_start, score_used, report_used)
                VALUES (?, ?, 0, 0)
                """,
                (tenant_id, period_iso),
            )
            row = self._conn.execute(
                f"SELECT {col} FROM usage_counters WHERE tenant_id = ? AND period_start = ?",
                (tenant_id, period_iso),
            ).fetchone()
            current = int(row[col]) if row else 0
            if limit is not None and current >= limit:
                self._conn.commit()
                return False
            self._conn.execute(
                f"""
                UPDATE usage_counters SET {col} = {col} + 1
                WHERE tenant_id = ? AND period_start = ?
                """,
                (tenant_id, period_iso),
            )
            self._conn.commit()
            return True

    # ------------------------------------------------------------------
    # Key Sets (per-tenant ownership)
    # ------------------------------------------------------------------

    def save_key_set(self, tenant_id: str, key_set: KeySet) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO key_sets (
                    key_set_id, tenant_id, model_version, status,
                    created_at, expires_at, eml_client_token
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key_set.key_set_id,
                    tenant_id,
                    key_set.model_version,
                    key_set.status.value,
                    _iso(key_set.created_at),
                    _iso(key_set.expires_at),
                    key_set.eml_client_token,
                ),
            )
            self._conn.commit()

    def get_key_set(self, tenant_id: str, key_set_id: str) -> KeySet | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT key_set_id, model_version, status, created_at, expires_at, eml_client_token
                FROM key_sets
                WHERE tenant_id = ? AND key_set_id = ?
                """,
                (tenant_id, key_set_id),
            ).fetchone()
        if row is None:
            return None
        return KeySet(
            key_set_id=str(row["key_set_id"]),
            model_version=str(row["model_version"]),
            status=KeySetStatus(str(row["status"])),
            created_at=_parse_iso(str(row["created_at"])),
            expires_at=_parse_iso(str(row["expires_at"])),
            eml_client_token=row["eml_client_token"],
        )

    # ------------------------------------------------------------------
    # Reports (encrypted at rest, deduped, retention-scoped)
    # ------------------------------------------------------------------

    def _row_to_stored_report(self, row: sqlite3.Row) -> StoredReport:
        return StoredReport(
            report_id=str(row["report_id"]),
            message=self._cipher.decrypt_str(str(row["message_encrypted"])),
            label=ReportLabel(str(row["label"])),
            reported_at=_parse_iso(str(row["reported_at"])),
            received_at=_parse_iso(str(row["received_at"])),
            client_model_version=str(row["client_model_version"]),
            embedder_version=str(row["embedder_version"]),
            reporter_id_hash=str(row["reporter_id_hash"]),
        )

    def store_report(
        self,
        tenant_id: str,
        req: ReportRequest,
        now: datetime,
        retention_days: int,
        trust_weight: float,
    ) -> ReportInsertResult:
        text_hash = normalized_text_hash(req.message)
        now_iso = _iso(now)
        expires_iso = _iso(now + timedelta(days=retention_days))

        with self._lock:
            self._conn.execute("DELETE FROM reports WHERE expires_at <= ?", (now_iso,))
            existing = self._conn.execute(
                """
                SELECT report_id, message_encrypted, label, reported_at, received_at,
                       client_model_version, embedder_version, reporter_id_hash
                FROM reports
                WHERE tenant_id = ? AND normalized_text_hash = ? AND expires_at > ?
                ORDER BY received_at ASC
                LIMIT 1
                """,
                (tenant_id, text_hash, now_iso),
            ).fetchone()
            if existing is not None:
                self._conn.commit()
                return ReportInsertResult(
                    report=self._row_to_stored_report(existing),
                    deduplicated=True,
                    normalized_hash=text_hash,
                )

            report_id = new_report_id()
            encrypted_msg = self._cipher.encrypt_str(req.message)
            self._conn.execute(
                """
                INSERT INTO reports (
                    report_id, tenant_id, message_encrypted, normalized_text_hash,
                    label, reported_at, received_at, client_model_version,
                    embedder_version, reporter_id_hash, trust_weight, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report_id,
                    tenant_id,
                    encrypted_msg,
                    text_hash,
                    req.label.value,
                    _iso(req.reported_at),
                    now_iso,
                    req.client_model_version,
                    req.embedder_version,
                    req.reporter_id_hash,
                    trust_weight,
                    expires_iso,
                ),
            )
            self._conn.commit()

        stored = StoredReport(
            report_id=report_id,
            message=req.message,
            label=req.label,
            reported_at=req.reported_at,
            received_at=now,
            client_model_version=req.client_model_version,
            embedder_version=req.embedder_version,
            reporter_id_hash=req.reporter_id_hash,
        )
        return ReportInsertResult(report=stored, deduplicated=False, normalized_hash=text_hash)

    def list_reports(
        self,
        tenant_id: str,
        now: datetime,
        limit: int = 50,
        cursor: str | None = None,
    ) -> tuple[list[StoredReport], str | None]:
        now_iso = _iso(now)
        with self._lock:
            self._conn.execute("DELETE FROM reports WHERE expires_at <= ?", (now_iso,))
            self._conn.commit()
            if cursor is not None:
                cursor_received, cursor_id = _decode_cursor(cursor)
                rows = self._conn.execute(
                    """
                    SELECT report_id, message_encrypted, label, reported_at, received_at,
                           client_model_version, embedder_version, reporter_id_hash
                    FROM reports
                    WHERE tenant_id = ? AND expires_at > ?
                      AND (received_at < ? OR (received_at = ? AND report_id < ?))
                    ORDER BY received_at DESC, report_id DESC
                    LIMIT ?
                    """,
                    (tenant_id, now_iso, cursor_received, cursor_received, cursor_id, limit + 1),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT report_id, message_encrypted, label, reported_at, received_at,
                           client_model_version, embedder_version, reporter_id_hash
                    FROM reports
                    WHERE tenant_id = ? AND expires_at > ?
                    ORDER BY received_at DESC, report_id DESC
                    LIMIT ?
                    """,
                    (tenant_id, now_iso, limit + 1),
                ).fetchall()

        has_more = len(rows) > limit
        page_rows = rows[:limit]
        reports = [self._row_to_stored_report(r) for r in page_rows]
        next_cursor: str | None = None
        if has_more and reports:
            last = reports[-1]
            next_cursor = _encode_cursor(last.received_at, last.report_id)
        return reports, next_cursor

    def purge_expired_reports(self, now: datetime) -> int:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM reports WHERE expires_at <= ?",
                (_iso(now),),
            )
            self._conn.commit()
            return cur.rowcount

    def export_training_reports(
        self,
        now: datetime,
        tenant_id: str | None = None,
        pooled_only: bool = True,
    ) -> list[TrainingReportRow]:
        """Export non-expired labelled reports for offline training (Agent 3/6)."""
        now_iso = _iso(now)
        with self._lock:
            if tenant_id is not None:
                rows = self._conn.execute(
                    """
                    SELECT r.report_id, r.tenant_id, r.message_encrypted, r.normalized_text_hash,
                           r.label, r.reported_at, r.received_at, r.client_model_version,
                           r.embedder_version, r.reporter_id_hash, r.trust_weight
                    FROM reports r
                    WHERE r.tenant_id = ? AND r.expires_at > ?
                    ORDER BY r.received_at ASC
                    """,
                    (tenant_id, now_iso),
                ).fetchall()
            elif pooled_only:
                rows = self._conn.execute(
                    """
                    SELECT r.report_id, r.tenant_id, r.message_encrypted, r.normalized_text_hash,
                           r.label, r.reported_at, r.received_at, r.client_model_version,
                           r.embedder_version, r.reporter_id_hash, r.trust_weight
                    FROM reports r
                    JOIN tenants t ON t.tenant_id = r.tenant_id
                    WHERE t.pooled_training_opt_in = 1 AND r.expires_at > ?
                    ORDER BY r.received_at ASC
                    """,
                    (now_iso,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT r.report_id, r.tenant_id, r.message_encrypted, r.normalized_text_hash,
                           r.label, r.reported_at, r.received_at, r.client_model_version,
                           r.embedder_version, r.reporter_id_hash, r.trust_weight
                    FROM reports r
                    WHERE r.expires_at > ?
                    ORDER BY r.received_at ASC
                    """,
                    (now_iso,),
                ).fetchall()

        return [
            TrainingReportRow(
                report_id=str(r["report_id"]),
                tenant_id=str(r["tenant_id"]),
                message=self._cipher.decrypt_str(str(r["message_encrypted"])),
                normalized_text_hash=str(r["normalized_text_hash"]),
                label=ReportLabel(str(r["label"])),
                reported_at=_parse_iso(str(r["reported_at"])),
                received_at=_parse_iso(str(r["received_at"])),
                client_model_version=str(r["client_model_version"]),
                embedder_version=str(r["embedder_version"]),
                reporter_id_hash=str(r["reporter_id_hash"]),
                trust_weight=float(r["trust_weight"]),
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Abuse protection: observations, reporter trust, poisoning alerts
    # ------------------------------------------------------------------

    def record_observation(
        self,
        tenant_id: str,
        normalized_hash: str,
        label: ReportLabel,
        reporter_id_hash: str,
        now: datetime,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO report_observations
                    (tenant_id, normalized_text_hash, label, reporter_id_hash, observed_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (tenant_id, normalized_hash, label.value, reporter_id_hash, _iso(now)),
            )
            self._conn.commit()

    def count_reporter_observations(
        self,
        tenant_id: str,
        reporter_id_hash: str,
        since: datetime,
    ) -> int:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM report_observations
                WHERE tenant_id = ? AND reporter_id_hash = ? AND observed_at >= ?
                """,
                (tenant_id, reporter_id_hash, _iso(since)),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def get_text_observations(
        self,
        tenant_id: str,
        normalized_hash: str,
        since: datetime,
    ) -> list[tuple[str, str]]:
        """Return ``[(label, reporter_id_hash), ...]`` since ``since``."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT label, reporter_id_hash FROM report_observations
                WHERE tenant_id = ? AND normalized_text_hash = ? AND observed_at >= ?
                """,
                (tenant_id, normalized_hash, _iso(since)),
            ).fetchall()
        return [(str(r["label"]), str(r["reporter_id_hash"])) for r in rows]

    def get_reporter_trust(
        self,
        tenant_id: str,
        reporter_id_hash: str,
    ) -> ReporterTrustRecord | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT tenant_id, reporter_id_hash, trust_score, total_reports,
                       flood_violations, flip_violations, updated_at
                FROM reporter_trust
                WHERE tenant_id = ? AND reporter_id_hash = ?
                """,
                (tenant_id, reporter_id_hash),
            ).fetchone()
        if row is None:
            return None
        return ReporterTrustRecord(
            tenant_id=str(row["tenant_id"]),
            reporter_id_hash=str(row["reporter_id_hash"]),
            trust_score=float(row["trust_score"]),
            total_reports=int(row["total_reports"]),
            flood_violations=int(row["flood_violations"]),
            flip_violations=int(row["flip_violations"]),
            updated_at=_parse_iso(str(row["updated_at"])),
        )

    def update_reporter_trust(
        self,
        tenant_id: str,
        reporter_id_hash: str,
        now: datetime,
        *,
        initial_trust: float = 0.7,
        min_trust: float = 0.05,
        max_trust: float = 1.0,
        is_flood: bool = False,
        is_flip: bool = False,
    ) -> ReporterTrustRecord:
        """Atomically read, update, and persist a reporter's trust record under the store lock."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT trust_score, total_reports, flood_violations, flip_violations
                FROM reporter_trust
                WHERE tenant_id = ? AND reporter_id_hash = ?
                """,
                (tenant_id, reporter_id_hash),
            ).fetchone()
            score = float(row["trust_score"]) if row else initial_trust
            total = int(row["total_reports"]) if row else 0
            floods = int(row["flood_violations"]) if row else 0
            flips = int(row["flip_violations"]) if row else 0

            if is_flood:
                next_score = max(min_trust, round(score * 0.5, 4))
                floods += 1
            elif is_flip:
                next_score = max(min_trust, round(score * 0.6, 4))
                total += 1
                flips += 1
            else:
                next_score = min(max_trust, round(score + 0.02, 4))
                total += 1

            record = ReporterTrustRecord(
                tenant_id=tenant_id,
                reporter_id_hash=reporter_id_hash,
                trust_score=next_score,
                total_reports=total,
                flood_violations=floods,
                flip_violations=flips,
                updated_at=now,
            )
            self.upsert_reporter_trust(record)
            return record

    def upsert_reporter_trust(self, record: ReporterTrustRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO reporter_trust (
                    tenant_id, reporter_id_hash, trust_score, total_reports,
                    flood_violations, flip_violations, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id, reporter_id_hash) DO UPDATE SET
                    trust_score = excluded.trust_score,
                    total_reports = excluded.total_reports,
                    flood_violations = excluded.flood_violations,
                    flip_violations = excluded.flip_violations,
                    updated_at = excluded.updated_at
                """,
                (
                    record.tenant_id,
                    record.reporter_id_hash,
                    record.trust_score,
                    record.total_reports,
                    record.flood_violations,
                    record.flip_violations,
                    _iso(record.updated_at),
                ),
            )
            self._conn.commit()

    def save_poisoning_alert(
        self,
        tenant_id: str,
        normalized_hash: str,
        label_counts: dict[str, int],
        distinct_reporters: int,
        total_observations: int,
        now: datetime,
    ) -> PoisoningAlert:
        alert = PoisoningAlert(
            alert_id=new_alert_id(),
            tenant_id=tenant_id,
            normalized_text_hash=normalized_hash,
            label_counts=label_counts,
            distinct_reporters=distinct_reporters,
            total_observations=total_observations,
            created_at=now,
        )
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO poisoning_alerts (
                    alert_id, tenant_id, normalized_text_hash, labels_json,
                    distinct_reporters, total_observations, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    alert.alert_id,
                    alert.tenant_id,
                    alert.normalized_text_hash,
                    json.dumps(alert.label_counts, sort_keys=True),
                    alert.distinct_reporters,
                    alert.total_observations,
                    _iso(alert.created_at),
                ),
            )
            self._conn.commit()
        return alert

    def list_poisoning_alerts(self, tenant_id: str) -> list[PoisoningAlert]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT alert_id, tenant_id, normalized_text_hash, labels_json,
                       distinct_reporters, total_observations, created_at
                FROM poisoning_alerts
                WHERE tenant_id = ?
                ORDER BY created_at DESC
                """,
                (tenant_id,),
            ).fetchall()
        return [
            PoisoningAlert(
                alert_id=str(r["alert_id"]),
                tenant_id=str(r["tenant_id"]),
                normalized_text_hash=str(r["normalized_text_hash"]),
                label_counts=dict(json.loads(str(r["labels_json"]))),
                distinct_reporters=int(r["distinct_reporters"]),
                total_observations=int(r["total_observations"]),
                created_at=_parse_iso(str(r["created_at"])),
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Tenant webhooks
    # ------------------------------------------------------------------

    def set_webhook(
        self,
        tenant_id: str,
        url: str,
        secret: str,
        now: datetime,
        enabled: bool = True,
    ) -> WebhookConfig:
        encrypted_secret = self._cipher.encrypt_str(secret)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO tenant_webhooks (tenant_id, url, secret_encrypted, enabled, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id) DO UPDATE SET
                    url = excluded.url,
                    secret_encrypted = excluded.secret_encrypted,
                    enabled = excluded.enabled,
                    updated_at = excluded.updated_at
                """,
                (tenant_id, url, encrypted_secret, 1 if enabled else 0, _iso(now)),
            )
            self._conn.commit()
        return WebhookConfig(
            tenant_id=tenant_id,
            url=url,
            secret=secret,
            enabled=enabled,
            updated_at=now,
        )

    def get_webhook(self, tenant_id: str) -> WebhookConfig | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT tenant_id, url, secret_encrypted, enabled, updated_at
                FROM tenant_webhooks
                WHERE tenant_id = ?
                """,
                (tenant_id,),
            ).fetchone()
        if row is None:
            return None
        return WebhookConfig(
            tenant_id=str(row["tenant_id"]),
            url=str(row["url"]),
            secret=self._cipher.decrypt_str(str(row["secret_encrypted"])),
            enabled=bool(row["enabled"]),
            updated_at=_parse_iso(str(row["updated_at"])),
        )
