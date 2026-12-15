# Blindfold API (`blindfold-api`)

Public, self-serve FastAPI scoring and reporting service implementing `contracts/openapi.yaml`.

## Features

- **Onboarding & API keys:** `POST /v1/signup`, `GET/POST /v1/keys`, `POST /v1/keys/{key_id}/rotate` (with grace period), `DELETE /v1/keys/{key_id}`, and `GET /v1/usage`. Keys are stored only as HMAC-SHA256 hashes.
- **Encrypted scoring:** `GET /v1/models`, `POST /v1/key-sets`, `POST /v1/score`. Proxies to the local `services/mock-eml` scorer in dev (in-process or via `BLINDFOLD_SCORER_URL`) or a configured eML backend. Never logs, stores, or inspects `ciphertext` beyond its size.
- **Reporting internals:** `POST/GET /v1/reports` with strict `consent: true` enforcement, Fernet encryption at rest, configurable retention, normalized-text deduplication, per-key/per-reporter/per-tenant/per-IP rate limits, reporter trust scores, single-sender flood caps, coordinated label-flip poisoning alerts, cursor pagination, and HMAC-SHA256 signed `report.created` webhooks (`Blindfold-Signature: t=<unix>,v1=<hex>`).
- **Per-tenant isolation:** Keys, key sets, usage counters, reports, trust scores, alerts, and webhooks are strictly scoped to the authenticated tenant.

## Running locally

```bash
uv run uvicorn blindfold_api.app:app --reload --port 8000
```

To proxy scoring requests to a standalone `services/mock-eml` process on port 8001:

```bash
BLINDFOLD_SCORER_URL=http://127.0.0.1:8001 uv run uvicorn blindfold_api.app:app --port 8000
```

For persistent storage set `BLINDFOLD_DB_PATH` and a stable `BLINDFOLD_REPORT_ENCRYPTION_KEY` (Fernet key) and `BLINDFOLD_API_KEY_PEPPER` (base64).
