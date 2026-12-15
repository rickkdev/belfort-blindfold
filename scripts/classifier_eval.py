"""Train and benchmark text classifiers without sending messages to any service."""

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from torch import nn

from classifier_data import atomic_write, deduplicate, load_samples

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
SEED = 2026
CAPS = (0.001, 0.01)
DIMENSIONS = (384, 128, 64)
SLICES = ("email", "spamassassin", "phishing", "sms")


class SquareMLP(nn.Module):
    def __init__(self, dimensions):
        super().__init__()
        self.hidden = nn.Linear(dimensions, 32)
        self.score = nn.Linear(32, 1)

    def forward(self, features):
        hidden = self.hidden(features)
        return self.score(hidden * hidden)


def make_model(kind, dimensions):
    return nn.Linear(dimensions, 1) if kind == "linear" else SquareMLP(dimensions)


def projected(vectors, dimensions):
    if dimensions == vectors.shape[1]:
        return vectors
    gaussian = np.random.default_rng(SEED).standard_normal((vectors.shape[1], dimensions))
    basis, triangular = np.linalg.qr(gaussian)
    basis *= np.sign(np.diag(triangular))
    return vectors @ (basis * math.sqrt(vectors.shape[1] / dimensions)).astype(np.float32)


def low_fpr_threshold(labels, scores, cap):
    negatives = np.sort(scores[labels == 0])[::-1]
    if not negatives.size:
        raise ValueError("Calibration requires negative samples.")
    budget = math.floor(cap * negatives.size)
    return float(np.nextafter(np.float64(negatives[budget]), np.inf))


def score_metrics(labels, scores, threshold):
    predicted = scores.astype(np.float64, copy=False) >= threshold
    negatives = labels == 0
    positives = ~negatives
    fp = int(np.sum(predicted & negatives))
    tp = int(np.sum(predicted & positives))
    return {
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / int(positives.sum()),
        "fpr": fp / int(negatives.sum()),
        "fp": fp,
        "tp": tp,
    }


def split_samples(labels, sources, email_test_size=None):
    strata = np.array([f"{source}:{label}" for source, label in zip(sources, labels, strict=True)])
    if email_test_size is not None:
        is_email = sliced(sources, "email")
        email = np.flatnonzero(is_email)
        if not 0 < email_test_size < email.size:
            raise ValueError(
                f"Email test size must be positive and smaller than the number of emails "
                f"({email.size} emails)."
            )
        try:
            remaining, email_test = train_test_split(
                email, test_size=email_test_size, stratify=strata[email], random_state=SEED,
            )
            email_train, email_calibration = train_test_split(
                remaining, test_size=0.25, stratify=strata[remaining], random_state=SEED + 1,
            )
        except ValueError as exc:
            raise ValueError(f"Cannot stratify the requested email split: {exc}") from exc
        email_splits = (email_train, email_calibration, email_test)
        n_email_strata = np.unique(strata[email]).size
        if any(np.unique(strata[rows]).size != n_email_strata for rows in email_splits):
            raise ValueError(
                "Each email split must contain all email source and label combinations."
            )
        if is_email.all():
            return email_splits
        return tuple(
            np.concatenate((rows, previous[~is_email[previous]]))
            for rows, previous in zip(email_splits, split_samples(labels, sources), strict=True)
        )

    train, rest = train_test_split(
        np.arange(len(labels)), test_size=0.4, stratify=strata, random_state=SEED,
    )
    calibration, test = train_test_split(
        rest, test_size=0.5, stratify=strata[rest], random_state=SEED + 1,
    )
    return train, calibration, test


def sliced(sources, name):
    return sources != "sms" if name == "email" else sources == name


def measure(labels, sources, calibration, test, reference, variants, *, count_borderline=False):
    operating_points = {}
    for cap in CAPS:
        thresholds = {}
        for group in ("email", "sms"):
            rows = calibration[sliced(sources[calibration], group)]
            thresholds[group] = low_fpr_threshold(labels[rows], reference[rows], cap)
        operating_points[str(cap)] = thresholds
    report = {"thresholds": operating_points, "test": {}}
    for variant, scores in {"reference": reference, **variants}.items():
        report["test"][variant] = {}
        for name in SLICES:
            rows = test[sliced(sources[test], name)]
            group = "sms" if name == "sms" else "email"
            slice_scores = scores[rows]
            points = {}
            for cap, thresholds in operating_points.items():
                threshold = thresholds[group]
                metrics = score_metrics(labels[rows], slice_scores, threshold)
                if count_borderline and variant == "fp32" and group == "email":
                    distance = np.abs(slice_scores.astype(np.float64) - threshold)
                    metrics["borderline_7_65e_6"] = int(np.count_nonzero(distance <= 7.65e-6))
                    metrics["borderline_1e_4"] = int(np.count_nonzero(distance <= 1e-4))
                points[cap] = metrics
            report["test"][variant][name] = {
                "roc_auc": float(roc_auc_score(labels[rows], slice_scores)),
                "operating_points": points,
            }
    return report


def train_scorer(kind, vectors, labels, train):
    dimensions = vectors.shape[1]
    model = make_model(kind, dimensions)
    if kind == "linear":
        regression = LogisticRegression(C=10, max_iter=1000, random_state=SEED)
        regression.fit(vectors[train].astype(np.float64), labels[train])
        with torch.no_grad():
            model.weight.copy_(torch.from_numpy(regression.coef_))
            model.bias.copy_(torch.from_numpy(regression.intercept_))
    else:
        torch.manual_seed(SEED)
        model = make_model(kind, dimensions)
        normalizer = math.sqrt(dimensions)
        features = torch.from_numpy(vectors[train]) * normalizer
        targets = torch.from_numpy(labels[train].astype(np.float32))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.02)
        order = torch.Generator().manual_seed(SEED)
        for _ in range(30):
            for batch in torch.randperm(len(train), generator=order).split(256):
                loss = nn.functional.binary_cross_entropy_with_logits(
                    model(features[batch]).squeeze(1), targets[batch],
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            model.hidden.weight.mul_(normalizer)
    return model.eval()


def embeddings(embedder, texts, output, batch_size):
    digest = hashlib.sha256(REVISION.encode())
    for value in texts:
        digest.update(value.encode("utf-8") + b"\0")
    location = output / f"embeddings-{digest.hexdigest()}.npy"
    if not location.exists():
        print(f"Encoding {len(texts):,} deduplicated messages on CPU", flush=True)
        vectors = embedder.encode(
            texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True,
        )
        with atomic_write(location) as out:
            np.save(out, vectors, allow_pickle=False)
    return np.load(location, allow_pickle=False)


def latency(embedder, texts, sources, test):
    report = {}
    for group in ("email", "sms"):
        pool = test[sliced(sources[test], group)]
        indices = np.random.default_rng(SEED).choice(pool, size=min(100, len(pool)), replace=False)
        samples = []
        for idx in indices:
            start = time.perf_counter()
            embedder.encode([texts[idx]], normalize_embeddings=True)
            samples.append(1000 * (time.perf_counter() - start))
        report[group] = {
            "n": len(samples), "p50_ms": np.percentile(samples, 50), "p95_ms": np.percentile(samples, 95),
        }
    return report


def evaluate(output, batch_size, email_test_size=None):
    from sentence_transformers import SentenceTransformer

    samples, checksums = load_samples(output / "downloads")
    embedder = SentenceTransformer(MODEL_ID, revision=REVISION, device="cpu", trust_remote_code=False)
    if embedder.max_seq_length != 256 or embedder.get_sentence_embedding_dimension() != 384:
        raise RuntimeError("Unexpected embedder configuration")
    samples, counts = deduplicate(samples, embedder.tokenizer, embedder.max_seq_length)
    labels = np.array([row.label for row in samples])
    sources = np.array([row.source for row in samples])
    texts = [row.text for row in samples]
    train, calibration, test = split_samples(labels, sources, email_test_size)
    report = {
        "input_checksums": checksums, "dataset_cleaning": counts,
        "splits": {
            split: {
                group: np.bincount(labels[rows[sliced(sources[rows], group)]], minlength=2).tolist()
                for group in SLICES
            }
            for split, rows in (("train", train), ("calibration", calibration), ("test", test))
        },
        "threads": torch.get_num_threads(), "models": {},
    }

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True)
    vectorizer.fit([texts[i] for i in train])
    tfidf = vectorizer.transform(texts)
    tf_lr = LogisticRegression(C=10, max_iter=1000, random_state=SEED).fit(tfidf[train], labels[train])
    tf64 = tf_lr.decision_function(tfidf)
    tf32 = tfidf.astype(np.float32) @ tf_lr.coef_.astype(np.float32).ravel() + np.float32(tf_lr.intercept_[0])
    report["models"]["tfidf"] = measure(labels, sources, calibration, test, tf64, {"fp32": tf32})

    vectors = embeddings(embedder, texts, output, batch_size)
    report["embedder_latency"] = latency(embedder, texts, sources, test)
    for dimensions in DIMENSIONS:
        features = projected(vectors, dimensions)
        for kind in ("linear", "square"):
            name = f"{kind}-{dimensions}"
            print(f"Training {name}", flush=True)
            model = train_scorer(kind, features, labels, train)
            torch.save({"kind": kind, "dimensions": dimensions, "state_dict": model.state_dict()},
                       output / f"{name}.pt")
            with torch.inference_mode():
                fp32 = model(torch.from_numpy(features)).squeeze(1).numpy()
                reference = model.double()(torch.from_numpy(features).double()).squeeze(1).numpy()
            scale = float(np.sqrt(np.mean(reference[calibration] ** 2)))
            noise = np.random.default_rng(SEED).standard_normal(len(reference))
            variants = {"fp32": fp32}
            for relative in (1e-4, 1e-3):
                variants[f"fp32+{relative:g}"] = fp32 + noise * (scale * relative)
            report["models"][name] = measure(
                labels, sources, calibration, test, reference, variants, count_borderline=True,
            )
            report["models"][name]["calibration_logit_rms"] = scale
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".classifier-eval"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--email-test-size", type=int, default=None,
        help="Reserve this many deduplicated emails for testing (SMS split unchanged).",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        report = evaluate(args.output, args.batch_size, args.email_test_size)
    path = args.output / "results.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
