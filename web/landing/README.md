# Landing page

Static belfort-blindfold landing page built with Astro and Tailwind CSS. From the repository root, run `npm ci` with Node.js 20 or later.

| Command                                   | Purpose                        |
| ----------------------------------------- | ------------------------------ |
| `npm run dev --workspace web/landing`     | Start the local dev server.    |
| `npm run build --workspace web/landing`   | Export to `web/landing/dist/`. |
| `npm run preview --workspace web/landing` | Preview the static export.     |

These scripts also work without `--workspace` from this directory. The export has no analytics or external fonts. The contact form validates locally and sends nothing. The API key section links to local mock setup; it does not issue hosted keys.

## mock-v1 research preview

The Vercel project builds this workspace as a static Astro site and serves `api/mock-score.mjs`
as a same-origin Node function. Use `vercel dev` in the directory linked to the Vercel project
to run both locally. The standalone Astro dev and preview commands do not run the function.
The GitHub Pages project-path export omits the tester because it has no server.

```sh
curl https://belfort-blindfold.vercel.app/api/mock-score \
  -H 'Content-Type: application/json' \
  --data '{"text":"Hi Sam, can we move our project meeting to Thursday afternoon?","channel":"email"}'
```

The endpoint accepts only POST with JSON `{ "text": "...", "channel": "email" | "sms" }`.
Text must be non-blank and at most 8,192 UTF-16 code units; the JSON body also has a size cap.
Inputs without any supported word features (letters A–Z or digits 0–9 after normalization)
return `422` instead of a verdict.
The response contains `model_version: "mock-v1"`, `score` (0–1), `flagged` (whether score meets
the channel threshold), `threshold`, `request_id`, and `latency_ms`. No key is needed.
The function does not log or store the submitted text. **The text is sent in plaintext,
not protected by CKKS. Only use synthetic messages.** This endpoint does not implement or change
`/v1/score`.

### Model and training

Two small logistic regression models use hashed word unigrams and bigrams, one for email
and one for SMS. `scripts/train_mock_score.py` uses the existing corpus downloads and
deduplication pipeline (`scripts/classifier_data.py`), dropping duplicates within each channel
by the features its classifier actually sees. It keeps a stratified 60% training / 20% calibration / 20% test split
per channel and sets each threshold to target at most 5% false positives on calibration data.
Held-out test FPR/recall were 4.77%/98.41% for email and 7.00%/97.50% for SMS on these public datasets;
these results do not establish live performance, and a low score does not mean a message is safe.
Corpus checksums, held-out metrics, and weights (base64-packed little-endian float32) are checked
in as `src/server/mock-score-model.json`. No training messages are bundled in the function.

To re-export from the repository root (requires Node.js and downloads the public corpora on
first run):

```sh
OPENBLAS_NUM_THREADS=1 uv run --no-project --python 3.12 --with scikit-learn==1.7.2 \
  python scripts/train_mock_score.py
```
