# Blindfold Python SDK (`blindfold-sdk`)

Drop-in Python client for the Blindfold encrypted spam and phishing scoring API.

## Quick start

```python
from blindfold_sdk import BlindfoldClient

base_url = "http://localhost:8000"
signup = BlindfoldClient.signup("dev@example.com", "Example Mail", base_url=base_url)
client = BlindfoldClient(api_key=signup.api_key.secret, base_url=base_url)
result = client.score("You won a prize! Claim at http://example.test/claim")
client.report("You won a prize! Claim at http://example.test/claim", "spam", consent=True)
page = client.list_reports(limit=20)  # Pass page.next_cursor to fetch the next page.
```

> **Plaintext reporting notice:** `score()` runs embedding and encryption locally so the server
> never sees unreported message text. `report()` sends the message **in plaintext** by design
> and refuses to make a network call unless `consent=True` is explicitly passed by your app
> after an explicit user action.

## Installation

```bash
pip install "blindfold-sdk[local-embedder]"
```

If you supply your own `Embedder` (for example ONNX or a precomputed pipeline), omit the
`[local-embedder]` extra.

## Local embedder

- **Model:** `sentence-transformers/all-MiniLM-L6-v2` (~22M parameters, 384 dims, 256 max tokens)
- **Pinned revision:** `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
- **License:** Apache-2.0
- **Client-side post-processing:** The encrypted head returns one raw logit. Decryption,
  `sigmoid(logit)`, and thresholding (`probability >= threshold`) run on the client.

## Key storage & dev-only `mock-v1`

- Keys are generated on the client as a 32-byte seed and stored via `MemoryKeyStore` (default)
  or `FileKeyStore("/path/to/keys.json")` (atomic write, `0600` permissions).
- **Dev warning:** The default `MockV1Cipher` uses the `mock-v1` codec (`contracts/mock-ciphertext.md`),
  which is **not encryption**—the local mock scorer holds the key to unmask inputs. Never send
  real user data through `mock-v1`.

## Optional dimensionality reduction

The default `square384@0.1.0` head takes the full 384-dim embedding. If you target a narrower
encrypted head (e.g., 128 or 64 dims), pass a fixed seeded orthogonal projector:

```python
from blindfold_sdk import BlindfoldClient, OrthogonalProjector

client = BlindfoldClient(
    api_key="bfk_live_...",
    projector=OrthogonalProjector.seeded(128, seed=42),
)
```

## Status

Beta developer SDK built against `contracts/openapi.yaml` (`0.1.0`) and the local mock scorer.
Not production-ready; makes no regulatory or compliance claims.
