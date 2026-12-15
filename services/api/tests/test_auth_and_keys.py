"""Tests for tenant signup, API key hashing, rotation, revocation, and tenant isolation."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from blindfold_api import ApiSettings, create_app
from blindfold_contracts.models import (
    ApiKeyCreated,
    ApiKeyList,
    Error,
    RotateKeyResponse,
    SignupResponse,
)
from fastapi.testclient import TestClient


class _Clock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: int) -> None:
        self.now += timedelta(seconds=seconds)


def _error_code(res: object) -> str:
    return Error.model_validate(res.json()).error.code  # type: ignore[attr-defined]


def _signup(client: TestClient, email: str, app_name: str = "MailApp") -> SignupResponse:
    res = client.post("/v1/signup", json={"email": email, "app_name": app_name})
    assert res.status_code == 201, res.text
    return SignupResponse.model_validate(res.json())


def test_signup_hashes_secret_and_rejects_duplicate_email() -> None:
    app = create_app(settings=ApiSettings())
    client = TestClient(app)

    first = _signup(client, "Dev@Example.com", "Example Mail")
    assert first.tier == "free"
    assert first.api_key.secret.startswith("bfk_live_")
    assert first.api_key.key.prefix == first.api_key.secret[:13]

    # Verify the plaintext secret is never stored in SQLite.
    rows = app.state.store._conn.execute("SELECT secret_hash FROM api_keys").fetchall()
    assert len(rows) == 1
    assert first.api_key.secret not in str(rows[0]["secret_hash"])

    dup = client.post("/v1/signup", json={"email": "dev@example.com", "app_name": "Other"})
    assert dup.status_code == 409
    assert _error_code(dup) == "conflict"


def test_auth_missing_and_invalid_keys() -> None:
    client = TestClient(create_app(settings=ApiSettings()))
    assert _error_code(client.get("/v1/keys")) == "unauthorized"
    assert _error_code(client.get("/v1/keys", headers={"Authorization": "Bearer "})) == (
        "unauthorized"
    )
    assert _error_code(client.get("/v1/keys", headers={"Authorization": "Bearer nope"})) == (
        "unauthorized"
    )
    schema = client.get("/openapi.json").json()
    assert "ApiKeyAuth" in schema["components"]["securitySchemes"]


def test_key_lifecycle_create_rotate_grace_period_and_revoke() -> None:
    clock = _Clock(datetime(2026, 12, 15, 10, 0, 0, tzinfo=UTC))
    app = create_app(settings=ApiSettings(), clock=clock)
    client = TestClient(app)

    signup = _signup(client, "owner@example.com")
    old_secret = signup.api_key.secret
    old_id = signup.api_key.key.key_id
    auth_old = {"Authorization": f"Bearer {old_secret}"}

    # Create a second key
    created = ApiKeyCreated.model_validate(client.post("/v1/keys", headers=auth_old).json())
    assert created.key.key_id != old_id

    # List keys (no secrets exposed, last_used_at populated for old key)
    listed = ApiKeyList.model_validate(client.get("/v1/keys", headers=auth_old).json())
    assert len(listed.keys) == 2
    old_meta = next(k for k in listed.keys if k.key_id == old_id)
    assert old_meta.last_used_at == clock.now

    # Rotate old key with 60s grace period
    rot_res = client.post(
        f"/v1/keys/{old_id}/rotate",
        headers=auth_old,
        json={"grace_period_seconds": 60},
    )
    assert rot_res.status_code == 200, rot_res.text
    rotated = RotateKeyResponse.model_validate(rot_res.json())
    assert rotated.previous_key_id == old_id
    assert rotated.previous_key_expires_at == clock.now + timedelta(seconds=60)
    auth_new = {"Authorization": f"Bearer {rotated.new_key.secret}"}

    # Both keys work during grace period
    clock.advance(30)
    assert client.get("/v1/keys", headers=auth_old).status_code == 200
    assert client.get("/v1/keys", headers=auth_new).status_code == 200

    # Old key expires after grace period; new key still works
    clock.advance(31)
    assert client.get("/v1/keys", headers=auth_old).status_code == 401
    assert client.get("/v1/keys", headers=auth_new).status_code == 200

    # Rotating an already-expired key must fail and must not reactivate it
    expired_rot = client.post(f"/v1/keys/{old_id}/rotate", headers=auth_new)
    assert expired_rot.status_code == 409
    assert _error_code(expired_rot) == "conflict"
    assert client.get("/v1/keys", headers=auth_old).status_code == 401

    # Rotate with omitted body uses default 3600s grace period
    default_rot = client.post(f"/v1/keys/{rotated.new_key.key.key_id}/rotate", headers=auth_new)
    assert default_rot.status_code == 200
    default_body = RotateKeyResponse.model_validate(default_rot.json())
    assert default_body.previous_key_expires_at == clock.now + timedelta(seconds=3600)

    # Revoke immediately invalidates the key
    auth_latest = {"Authorization": f"Bearer {default_body.new_key.secret}"}
    del_res = client.delete(f"/v1/keys/{created.key.key_id}", headers=auth_latest)
    assert del_res.status_code == 204
    assert (
        client.get("/v1/keys", headers={"Authorization": f"Bearer {created.secret}"}).status_code
        == 401
    )

    # Rotating a revoked key returns 409 conflict
    revoked_rot = client.post(f"/v1/keys/{created.key.key_id}/rotate", headers=auth_latest)
    assert revoked_rot.status_code == 409
    assert _error_code(revoked_rot) == "conflict"


def test_tenant_isolation_for_keys() -> None:
    client = TestClient(create_app(settings=ApiSettings()))
    a = _signup(client, "a@example.com", "App A")
    b = _signup(client, "b@example.com", "App B")
    auth_a = {"Authorization": f"Bearer {a.api_key.secret}"}
    auth_b = {"Authorization": f"Bearer {b.api_key.secret}"}

    keys_a = ApiKeyList.model_validate(client.get("/v1/keys", headers=auth_a).json())
    keys_b = ApiKeyList.model_validate(client.get("/v1/keys", headers=auth_b).json())
    assert {k.key_id for k in keys_a.keys}.isdisjoint({k.key_id for k in keys_b.keys})

    # Tenant B cannot rotate or revoke Tenant A's key
    assert client.post(f"/v1/keys/{a.api_key.key.key_id}/rotate", headers=auth_b).status_code == 404
    assert client.delete(f"/v1/keys/{a.api_key.key.key_id}", headers=auth_b).status_code == 404


def test_signup_ip_rate_limit() -> None:
    settings = ApiSettings(signup_rpm_per_ip=2)
    client = TestClient(create_app(settings=settings))
    assert (
        client.post(
            "/v1/signup",
            headers={"X-Forwarded-For": "1.1.1.1"},
            json={"email": "u1@example.com", "app_name": "A"},
        ).status_code
        == 201
    )
    assert (
        client.post(
            "/v1/signup",
            headers={"X-Forwarded-For": "2.2.2.2"},
            json={"email": "u2@example.com", "app_name": "B"},
        ).status_code
        == 201
    )
    # Spoofed X-Forwarded-For does not bypass IP rate limit by default
    third = client.post(
        "/v1/signup",
        headers={"X-Forwarded-For": "3.3.3.3"},
        json={"email": "u3@example.com", "app_name": "C"},
    )
    assert third.status_code == 429
    assert _error_code(third) == "rate_limited"
    assert "retry-after" in third.headers
