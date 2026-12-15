# Blindfold classifier evaluation

The offline inference benchmark ran on CPU without a Belfort deployment or credits. A separate [verified CKKS evaluation](#verified-real-belfort-eml-ckks-encrypted-evaluation) ran on Belfort eML. The public downloaders fetch corpora and model files; they do not send messages to a service, follow URLs in messages, or feed a live mail system.

**Recommendation:** advance the full 384-dimensional square MLP as a private **second-opinion / shadow-mode** candidate, not a standalone inbox filter to sell to Superhuman. It led the encrypted-ready heads and passed Belfort's local MLIR frontend. On pooled held-out email, it recovered **66.05%** of positives at **0.075%** observed FPR and **93.39%** at **1.047%** FPR, exceeding the looser calibration target on test. At the stricter threshold it still missed 514 of 1,514 positives; its two false positives among 2,675 negatives give a one-sided 95% binomial upper FPR bound of 0.235% even assuming independent messages. That does not establish a ≤0.1% population FPR.

## Inputs and method

| Input | License / provenance |
| --- | --- |
| [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) | UCI lists CC BY 4.0. SMS is reported separately and is not an email proxy. |
| [SpamAssassin public corpus](https://spamassassin.apache.org/old/publiccorpus/readme.html) | Publicly supplied for filter testing, not a blanket open-content license: the original senders retain copyright. Uses the five archives listed in the corpus description, including hard ham and the corrected `spam_2`. No redistribution or live-system testing. |
| [Phishing Email Dataset](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset/tree/34085a032c123ca237f314a01a67909cdea35e34) | HF mirror pinned at `34085a032c123ca237f314a01a67909cdea35e34`; both the mirror and [Kaggle upstream](https://www.kaggle.com/datasets/subhajournal/phishingemails) list LGPL-3.0. The card does not independently establish rights to the underlying messages. |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) | Apache-2.0; client-side CPU embedding, 384 float32 values, normalized, up to 256 wordpieces (including special tokens). |

SpamAssassin uses the preferred MIME text part, falling back to HTML if plaintext is absent or blank. It strips HTML markup and ignores headers and attachments. The phishing mirror supplies preprocessed text; SMS uses the provided message. All text is capped at 65,536 characters, Unicode-normalized and whitespace-collapsed. Identical case-insensitive, truncated MiniLM token sequences are grouped globally before splitting; one copy per consistent-label group is retained, and conflicting groups are discarded. This catches exact and model-visible duplicates, not near-duplicates with different tokens. Corpus hashes, cleaning counts, and unrounded benchmark metrics are in [`results.json`](results.json).

Seeded 60/20/20 train/calibration/test split stratified by source and label. Fit on pooled training records; “positive” means the original spam or phishing label. Fit no parameters on test messages. LR compiles as one `nn.Linear(d, 1)`, and the square MLP uses `Linear(d, 32) → x² → Linear(32, 1)`; both return raw logits. Project to 128 or 64 using a fixed seeded orthogonal projection on the client after embedding, with no fitting to data. TF-IDF + LR is a plaintext comparator using word unigrams/bigrams on the longer normalized text; its vectorizer is trained only on the training split.

At each target FPR, calibrate one threshold on pooled email negatives and a separate threshold on SMS negatives; apply the email threshold unchanged to both email datasets. Pick the lowest threshold meeting the calibration cap including ties. Test FPR can exceed the calibration cap. Evaluate a float64 scorer arithmetic reference on the same learned weights and features, compare raw float32 scores, and add seeded zero-mean Gaussian noise with standard deviation of 0.01% or 0.1% of the calibration logits' RMS to the float32 embedding-head scores. No threshold retuning for noise or float32. This is a sensitivity check, not a CKKS error model: it ignores operation-level error, parameters, packing, rotations, and key switching. The embedder itself stays float32.

| Dataset | Raw rows | Retained | Train −/+ | Calibration −/+ | Test −/+ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pooled email | 24,696 | 20,946 | 8,027 / 4,541 | 2,676 / 1,513 | 2,675 / 1,514 |
| SpamAssassin | 6,046 | 5,603 | 2,454 / 908 | 818 / 302 | 818 / 303 |
| Phishing | 18,650 | 15,343 | 5,573 / 3,633 | 1,858 / 1,211 | 1,857 / 1,211 |
| UCI SMS | 5,574 | 5,159 | 2,710 / 385 | 903 / 129 | 904 / 128 |

## Held-out results

Operating-point cells are **precision / recall / observed FPR**, all in percent. The column labels are calibration targets, not promises about test FPR. Float32 matched reference metrics, including for the TF-IDF baseline.

### Pooled email

| Model | ROC-AUC | 0.1% calibration target | 1% calibration target |
| --- | ---: | ---: | ---: |
| TF-IDF + LR | 0.9974 | 99.61 / 50.73 / 0.11 | 97.93 / 97.03 / 1.16 |
| Linear 384 | 0.9857 | 99.48 / 50.99 / 0.15 | 98.22 / 80.18 / 0.82 |
| **Square 384** | **0.9944** | **99.80 / 66.05 / 0.07** | **98.06 / 93.39 / 1.05** |
| Linear 128 | 0.9605 | 99.43 / 34.61 / 0.11 | 96.89 / 61.69 / 1.12 |
| Square 128 | 0.9816 | 98.69 / 64.60 / 0.49 | 96.82 / 82.36 / 1.53 |
| Linear 64 | 0.9298 | 99.46 / 12.09 / 0.04 | 96.02 / 43.06 / 1.01 |
| Square 64 | 0.9637 | 98.87 / 40.29 / 0.26 | 96.02 / 65.26 / 1.53 |

Full width is worth keeping: the 128/64 projections cost the square head 1.45/25.76 percentage points of email recall at the stricter target despite higher test FPR, without speeding up MiniLM. TF-IDF had higher pooled email ROC-AUC, but reads longer text and had lower recall at the stricter calibrated threshold. Keep the linear head as a simpler compiler control, not the main pilot candidate.

### SpamAssassin

| Model | ROC-AUC | 0.1% calibration target | 1% calibration target |
| --- | ---: | ---: | ---: |
| TF-IDF + LR | 0.9972 | 98.97 / 63.37 / 0.24 | 95.51 / 98.35 / 1.71 |
| Linear 384 | 0.9870 | 98.82 / 55.45 / 0.24 | 96.54 / 82.84 / 1.10 |
| Square 384 | 0.9950 | 100.00 / 65.02 / 0.00 | 96.61 / 94.06 / 1.22 |
| Linear 128 | 0.9571 | 99.09 / 35.97 / 0.12 | 93.49 / 66.34 / 1.71 |
| Square 128 | 0.9838 | 98.03 / 65.68 / 0.49 | 94.53 / 85.48 / 1.83 |
| Linear 64 | 0.9471 | 100.00 / 15.84 / 0.00 | 96.95 / 52.48 / 0.61 |
| Square 64 | 0.9687 | 97.79 / 43.89 / 0.37 | 92.44 / 68.65 / 2.08 |

### Phishing dataset

| Model | ROC-AUC | 0.1% calibration target | 1% calibration target |
| --- | ---: | ---: | ---: |
| TF-IDF + LR | 0.9979 | 99.83 / 47.56 / 0.05 | 98.57 / 96.70 / 0.92 |
| Linear 384 | 0.9865 | 99.67 / 49.88 / 0.11 | 98.67 / 79.52 / 0.70 |
| Square 384 | 0.9945 | 99.75 / 66.31 / 0.11 | 98.43 / 93.23 / 0.97 |
| Linear 128 | 0.9643 | 99.52 / 34.27 / 0.11 | 97.86 / 60.53 / 0.86 |
| Square 128 | 0.9819 | 98.86 / 64.33 / 0.48 | 97.44 / 81.59 / 1.40 |
| Linear 64 | 0.9276 | 99.26 / 11.15 / 0.05 | 95.73 / 40.71 / 1.18 |
| Square 64 | 0.9642 | 99.17 / 39.39 / 0.22 | 97.01 / 64.41 / 1.29 |

### UCI SMS

| Model | ROC-AUC | 0.1% calibration target | 1% calibration target |
| --- | ---: | ---: | ---: |
| TF-IDF + LR | 0.9861 | 100.00 / 53.91 / 0.00 | 89.92 / 83.59 / 1.33 |
| Linear 384 | 0.9639 | 94.74 / 14.06 / 0.11 | 82.42 / 58.59 / 1.77 |
| Square 384 | 0.9854 | 97.73 / 33.59 / 0.11 | 91.67 / 77.34 / 1.00 |
| Linear 128 | 0.9244 | 100.00 / 0.78 / 0.00 | 82.35 / 32.81 / 1.00 |
| Square 128 | 0.9439 | 100.00 / 21.88 / 0.00 | 83.72 / 56.25 / 1.55 |
| Linear 64 | 0.8636 | 100.00 / 2.34 / 0.00 | 57.69 / 11.72 / 1.22 |
| Square 64 | 0.9378 | 95.00 / 14.84 / 0.11 | 89.29 / 39.06 / 0.66 |

### Numerical sensitivity

Float32 alone changed no TP or FP counts across any head, slice or target. The maximum absolute ROC-AUC change across all configurations at 1e-4 and 1e-3 was 0.000121 (square 64 on SMS at 1e-3). These were all changes to threshold metrics (percentage points; subslices reuse their pooled email threshold):

| Head | Slice | Noise | FPR target | Δ precision | Δ recall | Δ FPR |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Square 384 | Pooled email | 1e-4 and 1e-3 | 0.1% | −0.0002 | −0.066 | 0 |
| Square 384 | Phishing | 1e-4 and 1e-3 | 0.1% | −0.0003 | −0.083 | 0 |
| Square 128 | UCI SMS | 1e-3 | 0.1% | 0 | −0.781 | 0 |
| Square 128 | UCI SMS | 1e-3 | 1% | +0.187 | +0.781 | 0 |
| Linear 64 | Pooled email | 1e-3 | 1% | −0.006 | −0.066 | 0 |
| Linear 64 | Phishing | 1e-3 | 1% | −0.008 | −0.083 | 0 |

### Belfort fit and client latency

| Candidate | `belfort-eml-checker --compile` result |
| --- | --- |
| Linear 384 | Supported (1 op); local MLIR accepted |
| Square 384 | Supported (3 ops); local MLIR accepted |
| Linear 128 | Supported (1 op); local MLIR accepted |
| Square 128 | Supported (3 ops); local MLIR accepted |
| Linear 64 | Supported (1 op); local MLIR accepted |
| Square 64 | Supported (3 ops); local MLIR accepted |

All six runs loaded the trained float32 checkpoints with a fixed batch-1 input. None emitted a slot warning or static/local mismatch. Dimensions are well below the documented [32,768 values per ciphertext](https://eml.belfortlabs.com/docs/concepts/compilation-pipeline#what-compiles). These local checks did not measure CKKS parameters or circuit cost; the full-width square MLP was deployed separately below.

Warm client-side MiniLM latency, including tokenization and pooling but excluding model load, encryption, and RPC: **23.7 ms p50 / 35.8 ms p95 on email** and **6.4 ms p50 / 9.7 ms p95 on SMS** (100 held-out samples each, batch 1, four threads on an Intel Xeon VM).

## Local 10,000-email held-out benchmark

This CPU-only rerun reserved **10,000 deduplicated emails** from the same SpamAssassin and phishing corpora, stratified by source and label. The remaining emails were split 75/25 for training and threshold calibration, with no test overlap. SMS kept its original split and is excluded from the email metrics below. The run took **12m 11.519s** on four threads, including CPU embeddings and model training; it used **zero Belfort credits** and did not run encrypted inference.

| Email corpus | Train ham / positive | Calibration ham / positive | Test ham / positive |
| --- | ---: | ---: | ---: |
| Pooled email | 5,243 / 2,966 | 1,748 / 989 | 6,387 / 3,613 |
| SpamAssassin | 1,603 / 593 | 534 / 198 | 1,953 / 722 |
| Phishing | 3,640 / 2,373 | 1,214 / 791 | 4,434 / 2,891 |

Pooled email float32 results. Operating-point cells show **precision / recall / observed FPR**, in percent. The targets apply to calibration, not the test set.

| Model | ROC-AUC | 0.1% calibration target | 1% calibration target |
| --- | ---: | ---: | ---: |
| Square 384 | 0.9918 | 99.35 / 76.03 / 0.282 | 98.16 / 89.90 / 0.955 |
| Linear 384 | 0.9826 | 100.00 / 30.53 / 0.000 | 97.34 / 81.07 / 1.253 |
| TF-IDF + LR | 0.9965 | 99.76 / 70.08 / 0.094 | 98.48 / 93.47 / 0.814 |
| Square 128 | 0.9792 | 99.83 / 32.96 / 0.031 | 97.77 / 75.20 / 0.971 |
| Linear 128 | 0.9544 | 100.00 / 23.22 / 0.000 | 96.89 / 56.10 / 1.018 |
| Square 64 | 0.9567 | 99.53 / 23.44 / 0.063 | 97.35 / 59.95 / 0.924 |
| Linear 64 | 0.9197 | 98.46 / 7.09 / 0.063 | 95.96 / 39.47 / 0.939 |

At both thresholds, **0/10,000 Square 384** logits were within ±7.65 × 10⁻⁶ (the largest CKKS error observed in the separate 40-email run below), and **0/10,000** were within ±10⁻⁴. For Linear 384, the counts were **0/10,000** and **1/10,000**, respectively, at each threshold. These are distances to the plaintext decision thresholds, not CKKS measurements or an error bound. The corpora do not establish a production inbox FPR.

See the [aggregate results snapshot](results-10k.json). With the offline Python dependencies installed, reproduce from the repository root:

```sh
.venv/bin/python scripts/classifier_eval.py --email-test-size 10000 --threads 4 --output .classifier-eval-10k
```

## Verified Real Belfort eML CKKS Encrypted Evaluation

Deployment `d_1f7596dc` ran model `m_e924a6da` on an `rtx-pro-6000`. The model was the trained `SquareMLP` (`Linear(384, 32) → x² → Linear(32, 1)`) on `all-MiniLM-L6-v2` embeddings. Model `m_2ddf7929` was an earlier registration used to verify native client compilation, not the model ID on this deployment.

The [benchmark runner](../scripts/run_eml_ckks_test.py) scored 40 held-out SpamAssassin emails (20 spam, 20 ham), one embedding per request. It encrypted and decrypted locally, ran CKKS inference on Belfort's GPU, and applied the same calibration threshold to both sets of logits.

| Batch metric | Plaintext | CKKS |
| --- | ---: | ---: |
| Accuracy | 95% | 95% |
| Spam recall | 90% | 90% |
| False-positive rate | 0% | 0% |

There were **0/40 prediction flips**. The absolute logit difference was **7.65e-6 max**, **1.86e-6 mean**, and **9.47e-7 median**, with **2.90e-6 RMSE**. The balanced batch checks parity; zero observed false positives on 20 ham emails does not establish a population FPR.

| Per-email latency (ms) | p50 | p95 |
| --- | ---: | ---: |
| SDK inference | 40.0 | 42.4 |
| Local encryption | 4.18 | 13.85 |
| Local decryption | 15.86 | 39.35 |
| Client wall-clock | 192.51 | 324.76 |

Client wall-clock covers scoring an already computed embedding, not embedding or deployment startup. The evaluation key was **16,647,964 bytes** (~15.88 MiB). Each request ciphertext body was **393,377 bytes** (~384 KiB), and each response ciphertext body was **262,224 bytes** (~256 KiB).

The runner called `deploy.stop()` in `finally` immediately after scoring, saved the measurements before polling, and successfully called `client.release()`. The deployment remained `stopping` at the 300-second poll timeout; a later read-only provider check confirmed **`stopped`**, **0 active deployments**, **0 reserved credits**, and **1 credit charged** to `d_1f7596dc`.

The `belfort-ml-client` native build requires a C++20 toolchain with standard-library `<format>` support; GCC 14.4.0 worked for this run.

## Commercial comparison and test gaps

[Google says Gmail stops more than 99.9% of spam, phishing, and malware](https://blog.google/products/gmail/gmail-security-authentication-spam-protection/). [Proofpoint claims its Core Email Protection blocks 99.999% of advanced email threats](https://www.proofpoint.com/us/products/email-protection). Neither cited vendor page provides comparable false-positive rates, thresholds, or test populations. Those are full-product vendor claims, not a matched benchmark. Precision on this benchmark likewise does not translate to an inbox with a different base rate.

- **Cold start and transfer:** random stratification in archival public corpora is not a test on new customers, new senders, or modern time-separated campaigns. Quoted replies, near-duplicate campaigns, and labeling artifacts can still inflate scores. Mixed spam/phishing labels are not the same as enterprise incident ground truth.
- **Signals missing:** no explicit URL or link-target inspection, sender/domain reputation, attachment scanning, or parsed headers (e.g., SPF/DKIM/DMARC). Visible URL text can still appear in the embedder input. MiniLM truncates long mail at 256 tokens, which can miss content later in threads.
- **Adversarial robustness:** no tests against intentionally evasive, multilingual, image-only, or attachment-based mail. Local compiler and output-noise results do not establish encrypted reliability, GPU latency, or client key costs.
- **Before selling inbox blocking:** run a consented, recent shadow evaluation with a fixed threshold, enough legitimate mail to bound rare false positives, and customer/domain/time-separated cohorts. Compare with the existing filter at the same FPR and review missed phishing and high-impact false positives. Establish the right to use training data commercially, and verify encrypted parity, cost, and total latency at pilot scale only after explicit approval for a deployment.

## Reproduce the offline evaluation

Requires Python 3.12 and uv. Run from the Blindfold root. Install the local checker from its sibling checkout (tested at `750582b72609262d6d4a398753835ef67bcb0c7b` with Belfort SDK 0.3.0); do not log in to Belfort or call provider APIs.

```sh
uv venv --python 3.12
uv pip install --torch-backend=cpu -r requirements-eval.txt -e '../belfort-eml-checker[compile]'
.venv/bin/python -m unittest discover -s scripts -v
.venv/bin/python scripts/classifier_eval.py --threads 4
for checkpoint in .classifier-eval/*.pt; do
  printf '\n%s\n' "$checkpoint"
  CLASSIFIER_CHECKPOINT="$checkpoint" .venv/bin/belfort-eml-checker scripts/compile_candidate.py --compile || exit 1
done
```

The initial evaluation run downloads the public corpora and MiniLM; subsequent runs reuse local downloads and embeddings. The ignored `.classifier-eval/` directory contains the generated results, checkpoints, and cache. The checked-in results snapshot contains only aggregate metrics, thresholds, and input hashes. No raw text or trained weights are included in this repo.
