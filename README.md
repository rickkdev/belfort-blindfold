# belfort-blindfold

Encrypted spam and phishing scoring API on Belfort eML (FHE). The scoring server never sees message text; an explicitly consented report is a separate plaintext submission.

The client embeds a message locally, encrypts the embedding, and sends only ciphertext to
`/v1/score`; the encrypted head returns an encrypted logit that only the client can decrypt.

| Path                                             | Status                                                                                                                                           |
| ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| `contracts/`                                     | OpenAPI spec, mock ciphertext format, test vectors                                                                                               |
| `packages/contracts-py`, `packages/contracts-ts` | Shared types and codec                                                                                                                           |
| `services/mock-eml`                              | Local mock of the encrypted scorer (fake ciphertext)                                                                                             |
| [`services/api`](services/api/)                  | FastAPI scoring and reporting API: self-serve signup, API keys, consent-gated reports                                                            |
| [`sdks/`](sdks/)                                 | [Python](sdks/python/README.md) and [TypeScript](sdks/typescript/README.md) client SDKs with 3-line quick starts                                 |
| [`training/`](training/)                         | Retraining pipeline with poisoning defenses and gated model promotion                                                                            |
| [`web/landing/`](web/landing/)                   | Static Astro + Tailwind landing page                                                                                                             |
| [`docs/`](docs/), `scripts/`                     | [Model rationale](docs/model-rationale.md), [classifier evaluation](docs/classifier-eval.md), and [Belfort eML roadmap](docs/belfort-roadmap.md) |

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to work against the contracts.

## Hosted mock-v1 research preview

[Try the message scorer](https://belfort-blindfold.vercel.app/#score-tester) or call
`POST /api/mock-score` with synthetic email or SMS text. The research preview sends
plaintext to a server-side logistic regression classifier; it does **not** use CKKS
encryption and is separate from the encrypted `/v1/score` contract. Do not submit real
private messages. See the [preview API and training instructions](web/landing/README.md#mock-v1-research-preview).

## CKKS benchmark

See the [local vs. encrypted benchmark](https://belfort-blindfold.vercel.app/benchmark/) for classification parity on 40 held-out emails, measured Belfort eML latency, and ciphertext sizes. The [evaluation notes](docs/classifier-eval.md#verified-real-belfort-eml-ckks-encrypted-evaluation) and [benchmark runner](scripts/run_eml_ckks_test.py) document the run.

## How the model improves

**Why pool weekly retrains?** One app may see only a handful of reports. The planned weekly retrains can combine reports from every app that opts in to pooled training with public corpora, giving the model a chance to learn from campaigns that any single app sees rarely. A self-hosted on-device scorer also ships its classifier weights to users, including spammers who could inspect its decision boundary directly. Server-side self-hosting can keep weights private but does not gain the shared report pool.

**Precision as reports accumulate — placeholder.** Live report data is not available yet, so there is no measured improvement curve. When data exists, record precision and false-positive rate on a fixed held-out set at the shipping threshold, without treating more reports as a guarantee of improvement.

| Consented training reports | Held-out precision | Held-out false-positive rate |
| -------------------------- | ------------------ | ---------------------------- |
| Awaiting live report data  | Not measured       | Not measured                 |

The [classifier evaluation](docs/classifier-eval.md) and [results snapshot](docs/results.json) contain the public-corpus cold-start baseline, not a live trajectory.

**Honest limits**

- **Cold start:** Quality comes from public datasets until reports accumulate. Offline results do not establish performance on a new app’s traffic.
- **Report dependence:** Live learning is limited to what users choose to report. An explicit report sends plaintext by design; normal scoring does not feed message text into training.
- **Reverse engineering:** Keeping weights on the server stops clients from reading them directly, but attackers can still probe the API to estimate the decision boundary. Rate limits and key rotation can curb probing, not eliminate it.
- **Metadata:** Ciphertext size and request timing remain visible and can reveal patterns even though the message text stays private during scoring.
