# Contributing

## Where the contracts live

| What                                               | Where                                                    |
| -------------------------------------------------- | -------------------------------------------------------- |
| HTTP API (source of truth)                         | `contracts/openapi.yaml`                                 |
| Mock ciphertext format (`mock-v1`, not encryption) | `contracts/mock-ciphertext.md`                           |
| Shared codec test vectors                          | `contracts/test-vectors/mock-v1.json`                    |
| Python types, limits, model spec, codec            | `packages/contracts-py` (`blindfold_contracts`)          |
| TypeScript types, limits, model spec, codec        | `packages/contracts-ts` (`@belfort-blindfold/contracts`) |
| Local mock eML scorer                              | `services/mock-eml` (`blindfold_mock_eml`)               |

The architecture is fixed by `docs/classifier-eval.md`: the client embeds with
`all-MiniLM-L6-v2` (384 dims), the encrypted head is `Linear(384, 32) -> x² -> Linear(32, 1)`
returning a raw logit, and sigmoid and thresholding run on the client after decryption.

## Changing a contract

1. Edit `contracts/openapi.yaml` first.
2. Mirror the change in `blindfold_contracts.models` (and `limits.py` / `model_spec.py`).
3. Run `npm run generate` to refresh the TypeScript types; update `src/limits.ts` / `src/modelSpec.ts` if needed.
4. If the `mock-v1` format changes, regenerate vectors:
   `uv run python -m blindfold_contracts.vectors contracts/test-vectors/mock-v1.json`.

Tests fail when the spec, the Python models, the TypeScript constants or the vectors drift apart.

## Validating

```bash
uv sync && npm ci
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
npm run lint && npm run format:check && npm run typecheck && npm test
```

Run the mock scorer locally: `uv run uvicorn blindfold_mock_eml.app:app --reload`
(any non-empty `Authorization: Bearer` token is accepted). No real eML deploy happens in this repo
without Rick's approval.
