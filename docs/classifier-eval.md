# Blindfold classifier evaluation

CPU-only offline inference benchmark. No Belfort deployment, credits, or encrypted inference. The public downloaders fetch corpora and model files; they do not send messages to a service, follow URLs in messages, or feed a live mail system.

**Recommendation:** advance the full 384-dimensional square MLP as a private **second-opinion / shadow-mode** candidate, not a standalone inbox filter to sell to Superhuman. It led the encrypted-ready heads and passed Belfort's local MLIR frontend. On pooled held-out email, it recovered **71.65%** of positives at **0.075%** observed FPR and **92.07%** at **0.860%** FPR. At the stricter threshold it still missed 429 of 1,513 positives; its two false positives among 2,675 negatives give a one-sided 95% binomial upper FPR bound of 0.235% even assuming independent messages. That does not establish a ≤0.1% population FPR.

## Inputs and method

| Input | License / provenance |
| --- | --- |
| [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) | UCI lists CC BY 4.0. SMS is reported separately and is not an email proxy. |
| [SpamAssassin public corpus](https://spamassassin.apache.org/old/publiccorpus/readme.html) | Publicly supplied for filter testing, not a blanket open-content license: the original senders retain copyright. Uses the five archives listed in the corpus description, including hard ham and the corrected `spam_2`. No redistribution or live-system testing. |
| [Phishing Email Dataset](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset/tree/34085a032c123ca237f314a01a67909cdea35e34) | HF mirror pinned at `34085a032c123ca237f314a01a67909cdea35e34`; both the mirror and [Kaggle upstream](https://www.kaggle.com/datasets/subhajournal/phishingemails) list LGPL-3.0. The card does not independently establish rights to the underlying messages. |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) | Apache-2.0; client-side CPU embedding, 384 float32 values, normalized, first 256 wordpieces max (including special tokens). |

SpamAssassin uses the preferred MIME text part, stripping markup from HTML fallback and ignoring headers and attachments. The phishing mirror supplies preprocessed text; SMS uses the provided message. All text is capped at 65,536 characters, Unicode-normalized and whitespace-collapsed. Identical case-insensitive, truncated MiniLM token sequences are grouped globally before splitting; one copy per consistent-label group is retained, and conflicting groups are discarded. This catches exact and model-visible duplicates, not near-duplicates with different tokens. Corpus hashes and cleaning counts are emitted in `results.json`.

Seeded 60/20/20 train/calibration/test split stratified by source and label. Fit on pooled training records; “positive” means the original spam or phishing label. Fit no parameters on test messages. LR compiles as one `nn.Linear(d, 1)`, and the square MLP uses `Linear(d, 32) → x² → Linear(32, 1)`; both return raw logits. Project to 128 or 64 using a fixed seeded orthogonal projection on the client after embedding, with no fitting to data. TF-IDF + LR is a plaintext comparator using word unigrams/bigrams on the longer normalized text; its vectorizer is trained only on the training split.

At each target FPR, calibrate one threshold on pooled email negatives and a separate threshold on SMS negatives; apply the email threshold unchanged to both email datasets. Pick the lowest threshold meeting the calibration cap including ties. Test FPR can exceed the calibration cap. Evaluate a float64 scorer arithmetic reference on the same learned weights and features, compare raw float32 scores, and add seeded zero-mean Gaussian noise with standard deviation of 0.01% or 0.1% of the calibration logits' RMS to the float32 embedding-head scores. No threshold retuning for noise or float32. This is a sensitivity check, not a CKKS error model: it ignores operation-level error, parameters, packing, rotations, and key switching. The embedder itself stays float32.

| Dataset | Raw rows | Retained | Train −/+ | Calibration −/+ | Test −/+ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pooled email | 24,696 | 20,941 | 8,027 / 4,538 | 2,676 / 1,512 | 2,675 / 1,513 |
| SpamAssassin | 6,046 | 5,597 | 2,454 / 904 | 818 / 301 | 818 / 302 |
| Phishing | 18,650 | 15,344 | 5,573 / 3,634 | 1,858 / 1,211 | 1,857 / 1,211 |
| UCI SMS | 5,574 | 5,159 | 2,710 / 385 | 903 / 129 | 904 / 128 |

## Held-out results

Operating-point cells are **precision / recall / observed FPR**, all in percent. The column labels are calibration targets, not promises about test FPR. Float32 matched reference metrics, including for the TF-IDF baseline.

### Pooled email

| Model | ROC-AUC | 0.1% calibration target | 1% calibration target |
| --- | ---: | ---: | ---: |
| TF-IDF + LR | 0.9986 | 99.91 / 74.55 / 0.04 | 98.14 / 97.62 / 1.05 |
| Linear 384 | 0.9864 | 99.86 / 46.93 / 0.04 | 98.02 / 81.89 / 0.93 |
| **Square 384** | **0.9950** | **99.82 / 71.65 / 0.07** | **98.38 / 92.07 / 0.86** |
| Linear 128 | 0.9640 | 100.00 / 31.92 / 0.00 | 96.84 / 62.72 / 1.16 |
| Square 128 | 0.9822 | 99.77 / 58.10 / 0.07 | 97.14 / 80.90 / 1.35 |
| Linear 64 | 0.9288 | 99.03 / 20.22 / 0.11 | 96.04 / 44.88 / 1.05 |
| Square 64 | 0.9652 | 99.32 / 29.15 / 0.11 | 96.69 / 67.48 / 1.31 |

Full width is worth keeping: the 128/64 projections cost the square head 13.55/42.50 percentage points of email recall at the stricter target without speeding up MiniLM. TF-IDF remains the stronger plaintext comparator, although it also reads longer text and its test FPR exceeds 1% at the looser threshold. Keep the linear head as a simpler compiler control, not the main pilot candidate.

### SpamAssassin

| Model | ROC-AUC | 0.1% calibration target | 1% calibration target |
| --- | ---: | ---: | ---: |
| TF-IDF + LR | 0.9993 | 100.00 / 85.43 / 0.00 | 98.03 / 99.01 / 0.73 |
| Linear 384 | 0.9894 | 99.26 / 44.70 / 0.12 | 95.83 / 83.77 / 1.34 |
| Square 384 | 0.9976 | 100.00 / 69.87 / 0.00 | 97.59 / 94.04 / 0.86 |
| Linear 128 | 0.9689 | 100.00 / 30.46 / 0.00 | 92.34 / 63.91 / 1.96 |
| Square 128 | 0.9815 | 99.43 / 57.62 / 0.12 | 95.02 / 82.12 / 1.59 |
| Linear 64 | 0.9453 | 100.00 / 26.82 / 0.00 | 94.55 / 51.66 / 1.10 |
| Square 64 | 0.9730 | 98.90 / 29.80 / 0.12 | 94.52 / 68.54 / 1.47 |

### Phishing dataset

| Model | ROC-AUC | 0.1% calibration target | 1% calibration target |
| --- | ---: | ---: | ---: |
| TF-IDF + LR | 0.9983 | 99.89 / 71.84 / 0.05 | 98.17 / 97.27 / 1.18 |
| Linear 384 | 0.9864 | 100.00 / 47.48 / 0.00 | 98.60 / 81.42 / 0.75 |
| Square 384 | 0.9947 | 99.77 / 72.09 / 0.11 | 98.58 / 91.58 / 0.86 |
| Linear 128 | 0.9648 | 100.00 / 32.29 / 0.00 | 98.05 / 62.43 / 0.81 |
| Square 128 | 0.9830 | 99.86 / 58.22 / 0.05 | 97.70 / 80.59 / 1.24 |
| Linear 64 | 0.9254 | 98.68 / 18.58 / 0.16 | 96.49 / 43.19 / 1.02 |
| Square 64 | 0.9642 | 99.43 / 28.98 / 0.11 | 97.25 / 67.22 / 1.24 |

### UCI SMS

| Model | ROC-AUC | 0.1% calibration target | 1% calibration target |
| --- | ---: | ---: | ---: |
| TF-IDF + LR | 0.9893 | 100.00 / 50.78 / 0.00 | 91.74 / 86.72 / 1.11 |
| Linear 384 | 0.9588 | 95.83 / 35.94 / 0.22 | 85.88 / 57.03 / 1.33 |
| Square 384 | 0.9798 | 96.20 / 59.38 / 0.33 | 89.57 / 80.47 / 1.33 |
| Linear 128 | 0.9136 | 100.00 / 3.12 / 0.00 | 77.27 / 39.84 / 1.66 |
| Square 128 | 0.9604 | 96.15 / 19.53 / 0.11 | 83.67 / 64.06 / 1.77 |
| Linear 64 | 0.8592 | 40.00 / 1.56 / 0.33 | 58.82 / 15.62 / 1.55 |
| Square 64 | 0.9373 | 100.00 / 14.84 / 0.00 | 82.46 / 36.72 / 1.11 |

### Numerical sensitivity

Float32 and float32 + 1e-4 relative noise changed no TP or FP counts across any head, slice or target. The maximum absolute ROC-AUC change across all configurations at 1e-4 and 1e-3 was 0.000049 (linear 128 on SMS at 1e-3). At 1e-3, only these precision/recall/FPR changes occurred (percentage points; subslices reuse their pooled email threshold):

| Head | Slice | FPR target | Δ precision | Δ recall | Δ FPR |
| --- | --- | ---: | ---: | ---: | ---: |
| Square 384 | Pooled email | 1% | +0.001 | +0.066 | 0 |
| Square 384 | Phishing | 1% | +0.001 | +0.083 | 0 |
| Linear 128 | UCI SMS | 1% | −1.153 | 0 | +0.111 |
| Linear 64 | Pooled email | 0.1% | +0.003 | +0.066 | 0 |
| Linear 64 | Phishing | 0.1% | +0.006 | +0.083 | 0 |

### Belfort fit and client latency

| Candidate | `belfort-eml-checker --compile` result |
| --- | --- |
| Linear 384 | Supported (1 op); local MLIR accepted |
| Square 384 | Supported (3 ops); local MLIR accepted |
| Linear 128 | Supported (1 op); local MLIR accepted |
| Square 128 | Supported (3 ops); local MLIR accepted |
| Linear 64 | Supported (1 op); local MLIR accepted |
| Square 64 | Supported (3 ops); local MLIR accepted |

All six runs loaded the trained float32 checkpoints with a fixed batch-1 input. None emitted a slot warning or static/local mismatch. Dimensions are well below the documented [32,768 values per ciphertext](https://eml.belfortlabs.com/docs/concepts/compilation-pipeline#what-compiles); actual CKKS parameters, circuit cost, and deployment feasibility remain unverified.

Warm client-side MiniLM latency, including tokenization and pooling but excluding model load, encryption, and RPC: **27.3 ms p50 / 47.5 ms p95 on email** and **6.9 ms p50 / 16.0 ms p95 on SMS** (100 held-out samples each, batch 1, four threads on an Intel Xeon VM).

## Commercial comparison and test gaps

[Google says Gmail stops more than 99.9% of spam, phishing, and malware](https://blog.google/products/gmail/gmail-security-authentication-spam-protection/). [Proofpoint claims its Core Email Protection blocks 99.999% of advanced email threats](https://www.proofpoint.com/us/products/email-protection). Neither cited vendor page provides comparable false-positive rates, thresholds, or test populations. Those are full-product vendor claims, not a matched benchmark. Precision on this benchmark likewise does not translate to an inbox with a different base rate.

- **Cold start and transfer:** random stratification in archival public corpora is not a test on new customers, new senders, or modern time-separated campaigns. Quoted replies, near-duplicate campaigns, and labeling artifacts can still inflate scores. Mixed spam/phishing labels are not the same as enterprise incident ground truth.
- **Signals missing:** no explicit URL or link-target inspection, sender/domain reputation, attachment scanning, or parsed headers (e.g., SPF/DKIM/DMARC). Visible URL text can still appear in the embedder input. MiniLM truncates long mail at 256 tokens, which can miss content later in threads.
- **Adversarial robustness:** no tests against intentionally evasive, multilingual, image-only, or attachment-based mail. Local compiler and output-noise results do not establish encrypted reliability, GPU latency, or client key costs.
- **Before selling inbox blocking:** run a consented, recent shadow evaluation with a fixed threshold, enough legitimate mail to bound rare false positives, and customer/domain/time-separated cohorts. Compare with the existing filter at the same FPR and review missed phishing and high-impact false positives. Establish the right to use training data commercially, and verify real encrypted parity, cost, and total latency only after explicit approval for a deployment.

## Reproduce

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

The first evaluation downloads the public corpora and MiniLM; subsequent runs reuse local downloads and embeddings. The ignored `.classifier-eval/` directory contains the results, checkpoints, and cache. No raw text or trained weights are included in this repo.
