# Why Blindfold uses a small encrypted scoring head

Blindfold keeps text understanding on the device and sends only an encrypted vector to the scoring service. The client already has the plaintext, so embedding it locally requires no new disclosure. The server evaluates a small head using Belfort eML with CKKS, then returns an encrypted raw logit.

## Local embedder: small enough for the device

[all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) is at the upper end of the roughly 6–22M parameter class (~22.7M parameters). The pinned Apache-2.0 model produces 384 normalized float32 values and processes up to 256 wordpieces, including special tokens. It supplies semantic features for both spam and phishing without running a language model under encryption.

In the [classifier evaluation](classifier-eval.md#belfort-fit-and-client-latency), warm CPU embedding took **23.7 ms p50 / 35.8 ms p95 for email** and **6.4 ms p50 / 9.7 ms p95 for SMS**. These are batch-one measurements on a four-thread Intel Xeon VM, including tokenization and pooling but excluding model load, encryption and RPC. They are not mobile or end-to-end latency measurements. The token cap can hide signals later in a long thread, and this model does not inspect attachments or sender reputation.

## Encrypted scorer: shallow operations, full-width input

CKKS cost grows with layer width (packing and rotations) and multiplicative depth (noise and modulus consumption). The design range for a small encrypted head is thousands to a few million parameters, but parameter count alone does not predict cost.

| Candidate                                          | Parameters | Locally accepted operations                |
| -------------------------------------------------- | ---------: | ------------------------------------------ |
| Logistic regression: `Linear(384, 1)`              |        385 | 1 linear layer, depth 1 at the model level |
| Square MLP: `Linear(384, 32) → x² → Linear(32, 1)` |     12,353 | 3 operations: 2 linear layers and a square |

Both pass [local MLIR compilation](classifier-eval.md#belfort-fit-and-client-latency) and are comfortably within the documented ~32,768 values per ciphertext. The square adds a multiplication between the layers. The compiler chooses actual CKKS parameters and levels later; local acceptance does not verify the encrypted circuit, numerical parity or GPU latency.

On the held-out pooled email split, Square 384 reached **0.9944 ROC-AUC**, with **66.05% recall at 0.075% observed FPR** and **93.39% recall at 1.047% observed FPR**. The latter two are test results at the 0.1% and 1% calibration targets, not field guarantees. Linear 384 reached 0.9857 ROC-AUC and 50.99% recall at the stricter target. At that target, projecting to 128 or 64 dimensions dropped the square head’s recall to 64.60% or 40.29% despite higher observed FPR, without speeding up MiniLM. Keep the full embedding for the shadow-mode candidate and the linear head as a simpler compiler control. See the [evaluation](classifier-eval.md#pooled-email) and [raw results](results.json).

[eML’s documented operations](https://eml.belfortlabs.com/docs/concepts/compilation-pipeline#what-compiles) include linear layers, convolution, average pooling and supported elementwise operations such as squaring. The encrypted path does not use softmax, attention, max pooling or trees; attention has not been validated on this stack and trees remain plaintext baselines. The head returns a logit. Sigmoid, thresholding and any argmax run on the client after decryption.

## Why not an encrypted LLM?

Belfort’s [Bel-0 measurements](https://bel.belfortlabs.com/about/results) put Llama 3.1 8B (~8 billion parameters) at **4.8 seconds to begin generating** on **8× NVIDIA B200 GPUs**. The [research preview](https://bel.belfortlabs.com/about/introduction) serves one user at a time. That seconds-scale, multi-GPU result illustrates the roughly two-to-three-order-of-magnitude latency gap to a millisecond-scale score. A service scoring millions of messages a day needs a small, fixed amount of work per message, not token generation. These are different workloads, not a benchmark of Blindfold’s encrypted latency.

## What the provider can and cannot see

The scoring service can see ciphertext sizes, request timing, tenant identifiers and model versions. With real CKKS and client-held secret keys, it cannot read unreported message content or decrypt the scores. Reporting is a separate, explicit disclosure: [`POST /v1/reports`](../contracts/openapi.yaml) takes plaintext only when the user chose to share it and the request sets `consent: true`. `mock-v1` is not encryption; use synthetic inputs only.
