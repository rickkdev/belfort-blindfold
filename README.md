# belfort-blindfold

Encrypted spam and phishing scoring API on Belfort eML (FHE). The server never sees message content.

The client embeds a message locally, encrypts the embedding, and sends only ciphertext to
`/v1/score`; the encrypted head returns an encrypted logit that only the client can decrypt.

| Path                                                | Status                                               |
| --------------------------------------------------- | ---------------------------------------------------- |
| `contracts/`                                        | OpenAPI spec, mock ciphertext format, test vectors   |
| `packages/contracts-py`, `packages/contracts-ts`    | Shared types and codec                               |
| `services/mock-eml`                                 | Local mock of the encrypted scorer (fake ciphertext) |
| `services/api`, `sdks/`, `training/`, `web/landing` | Stubs for later tracks                               |
| `docs/`, `scripts/`                                 | Classifier evaluation                                |

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to work against the contracts.
