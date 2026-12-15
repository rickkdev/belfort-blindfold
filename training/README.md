# Blindfold Training & Safe Model Promotion Pipeline

Offline retraining, poisoning defenses, held-out evaluation, local `belfort-ml` compilation checks, versioned model registry with one-command rollback, and encrypted shadow deployment against `services/mock-eml`.

## Architecture & Contracts

- **Frozen embedder:** `sentence-transformers/all-MiniLM-L6-v2` pinned at `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (Apache-2.0, 384 dims, L2-normalized, max 256 tokens), imported from `blindfold_contracts.model_spec`.
- **Shipping head:** `Linear(384, 32) -> x² -> Linear(32, 1)` returning a raw logit (`SquareMlpClassifier`). Sigmoid and thresholding run client-side after decryption. Exported weights match `blindfold_mock_eml.SquareHead.from_json`.
- **Plaintext baseline only:** `PlaintextGbtBaseline` (gradient-boosted trees) is a comparator only. It cannot compile to Belfort eML and is rejected by export, registry registration, compile checks, and promotion gates.

## Data Sources & Licenses

All sources record license metadata and SHA-256 checksums in every `ModelManifest`:

| Source                     | Loader                      | License / provenance                                                               |
| -------------------------- | --------------------------- | ---------------------------------------------------------------------------------- |
| Consented `/v1/reports`    | `ingest_tenant_reports`     | Explicit user `consent=true` + per-tenant pooled-training opt-in (**default OFF**) |
| UCI SMS Spam Collection    | `load_uci_sms`              | CC BY 4.0                                                                          |
| SpamAssassin Public Corpus | `load_spamassassin_archive` | Public test corpus (original senders retain copyright; no redistribution)          |
| Phishing Email Dataset     | `load_phishing_email_csv`   | LGPL-3.0 HF mirror pinned at `34085a032c123ca237f314a01a67909cdea35e34`            |
| PhishTank Feed             | `load_phishtank`            | PhishTank Terms of Use (OpenDNS / Cisco)                                           |
| Operator Honeypot Inboxes  | `load_honeypot_inbox`       | Operator-owned internal capture (`.eml` dir, `.mbox`, or `.jsonl`)                 |

## Class Balancing

Spam and phishing are minority classes in real traffic. `ClassBalancingStrategy` supports:

- `class_weights` (default): inverse class-frequency weights (`N / (2 * count_c)`) multiplied by each report's reporter trust weight.
- `stratified_oversample`: trust-weighted oversampling of the minority class to match majority count.
- `none`: unweighted (uses reporter trust weights only).

## Poisoning Defenses (`poisoning.py`)

- **Reporter trust weighting:** per-reporter score in `[0.0, 1.0]` scales training weight; reporters below `min_trust_weight` are dropped.
- **Per-reporter caps:** excess reports from one reporter above `max_reports_per_reporter` are dropped and alerted.
- **Sudden label-flip detection:** flags both single-reporter flips on the same normalized text hash and coordinated flips against established prior label counts, quarantining flagged samples and emitting `PoisoningAlert` records.

## Retraining Cadence, Promotion Gate, Shadow Deploy & Rollback

- **Cadence:** `RetrainCadence.WEEKLY` (7 days, default) or `RetrainCadence.MONTHLY` (30 days).
- **Local eML compile gate:** `check_eml_compatibility` validates static eML ops/slot limits (≤32,768 values/layer, batch size 1) and runs local `belfort_ml.compile()` when installed — zero Belfort credits, no remote deploy.
- **Promotion gate:** promotes only if the candidate is shippable, passes compile checks, matches the pinned embedder version, beats the current live model on the primary metric, and does **not** raise FPR.
- **Shadow deploy:** When a live registry version exists and a new candidate clears the promotion gate, `blindfold-train train` loads the current weights into an in-process `MockEmlScorer` and evaluates encrypted `mock-v1` shadow traffic. It reports the result in `shadow_report` and only promotes if shadow passes. This does not change a separately running scorer process.
- **One-command rollback:**

```bash
uv run blindfold-train --registry .blindfold-registry rollback
```
