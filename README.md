# belfort-blindfold

Encrypted spam and phishing scoring API on Belfort eML (FHE). The scoring server never sees message text; an explicitly consented report is a separate plaintext submission.

## Why Blindfold

The client embeds a message locally, encrypts the embedding, and sends only ciphertext to
`/v1/score`. The server returns an encrypted logit that only the client can decrypt.

The classifier weights stay on the server. Unlike an on-device filter, there are no scoring
weights in the app for spammers to extract and use to tune messages against a local copy
offline. Attackers can still probe the live API. Once a compatible model update is deployed
on the server, it takes effect for new requests immediately, without an app release.

## Use cases

These are target use cases, not current integrations:

- **End-to-end encrypted (E2EE) messaging:** Score spam and phishing without sending message text to the scoring service in apps like Signal, WhatsApp, Proton-to-Proton, and Matrix.
- **Crypto wallet chats:** Flag scam messages and phishing links in conversations like those in Coinbase Wallet on XMTP, World App, and Status.
- **Neobank and P2P payment chats:** Score suspicious payment requests and impersonation messages in apps like Revolut Chat, Cash App, and Venmo.
- **Private banking and trading portals:** Screen for phishing in sensitive conversations in platforms like Symphony and Swiss private bank client apps.
- **Shared bank fraud consortiums:** Use a shared scorer and learn from eligible opt-in reports across member banks without pooling routine customer messages.

## Opt-in spam reporting and the feedback loop

1. **Report with consent.** A user explicitly chooses to share a specific message and its label via `POST /v1/reports`. The reported message is submitted as plaintext; normal scoring never submits message text, and unreported messages do not enter the training pool.
2. **Learn across apps.** Planned weekly retrains combine eligible reports from apps that separately opt in to pooled training with public datasets. Pooling can surface emerging campaigns that any one app rarely sees.
3. **Evaluate and update.** The [retraining pipeline](training/) checks candidates against held-out data and gates promotion on better performance without raising the false-positive rate. After a compatible model is deployed, new scoring requests use the update without requiring an app release. Further opt-in reports can inform the next retrain.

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

## FAQ

### Why not just run the spam classifier on the user's phone?

A phone can run it: quantized MiniLM-L6 is about 22 MiB, and the 384 → 32 → 1 head has about 50 KB of float32 weights and biases. Shipping the head lets spammers extract the weights and craft bypasses offline, and ties filter updates to app releases. Blindfold embeds locally and runs the head under FHE so messages stay private, weights stay on the server, and compatible updates take effect as soon as they’re deployed without an app release.

### Why don't Gmail, Outlook, or Superhuman need this?

With standard SMTP email, the mail provider already processes messages in plaintext, so it can filter them directly. Blindfold targets end-to-end encrypted messaging and regulated zero-knowledge platforms where servers cannot read message text.

### Could E2E messaging teams like Signal build this FHE stack in-house?

Yes, but end-to-end messaging cryptography is a different discipline from FHE compilers, polynomial approximations, and GPU bootstrapping kernels. A product team can use a specialist stack like Belfort rather than build and maintain that infrastructure itself.

### How does the spam model improve if the server never sees messages?

Users can explicitly opt in to share flagged messages as plaintext. Eligible reports from participating apps can help retrain the filter. After evaluation and server-side deployment, new weights score future requests without exposing unreported messages. See the [feedback loop](#opt-in-spam-reporting-and-the-feedback-loop).

### Isn't FHE too slow or expensive?

Running an entire LLM under encryption is costly. Blindfold runs MiniLM-L6 locally and encrypts only its embedding. The 384 → 32 → 1 square-activation head keeps the encrypted circuit shallow so it can avoid bootstrapping. In the [40-email benchmark](docs/classifier-eval.md#verified-real-belfort-eml-ckks-encrypted-evaluation), client wall-clock scoring took **192.51 ms at p50 and 324.76 ms at p95**, excluding embedding and deployment startup. Belfort eML is in beta with time-limited, single-client deployments. [Production at scale](docs/belfort-roadmap.md) needs always-on serving for multiple independently keyed clients; the benchmark does not establish costs at that scale.

## Measuring model improvement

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
