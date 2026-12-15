"""Train the plaintext mock-v1 email/SMS models with the landing scorer's features."""

import argparse
import base64
import json
import subprocess
from pathlib import Path

import numpy as np
from classifier_data import deduplicate, load_samples
from scipy.sparse import csr_matrix
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "web/landing/src/server"
FPR_CAP = 0.05
SEED = 2026


def feature_batch(texts):
    return json.loads(
        subprocess.run(
            [
                "node",
                "--input-type=module",
                "-e",
                """
                import { readFileSync } from "node:fs";
                import { featureIndices, FEATURE_COUNT } from "./mock-score-features.mjs";
                const texts = JSON.parse(readFileSync(0, "utf8"));
                console.log(JSON.stringify([FEATURE_COUNT, texts.map(featureIndices)]));
                """,
            ],
            cwd=SERVER,
            input=json.dumps(texts),
            text=True,
            capture_output=True,
            check=True,
        ).stdout
    )


def tokenizer(texts, **_):
    return {"input_ids": feature_batch(texts)[1]}


def deduplicate_by_channel(samples):
    grouped = {"email": [], "sms": []}
    for sample in samples:
        channel = "sms" if sample.source == "sms" else "email"
        grouped[channel].append(sample)
    return {
        channel: deduplicate(rows, tokenizer, max_tokens=512)[0]
        for channel, rows in grouped.items()
    }


def feature_matrix(samples):
    indices = []
    offsets = [0]
    for start in range(0, len(samples), 512):
        width, rows = feature_batch([sample.text for sample in samples[start : start + 512]])
        for row in rows:
            indices.extend(row)
            offsets.append(len(indices))
    return csr_matrix((np.ones(len(indices)), indices, offsets), shape=(len(samples), width))


def train(samples):
    features = feature_matrix(samples)
    labels = np.array([sample.label for sample in samples])
    strata = np.array([f"{sample.source}:{sample.label}" for sample in samples])
    train_rows, holdout = train_test_split(
        np.arange(len(samples)), test_size=0.4, stratify=strata, random_state=SEED
    )
    calibration, test = train_test_split(
        holdout, test_size=0.5, stratify=strata[holdout], random_state=SEED + 1
    )
    classifier = LogisticRegression(solver="liblinear", random_state=SEED)
    classifier.fit(features[train_rows], labels[train_rows])
    weights = classifier.coef_[0].astype("<f4")
    intercept = float(classifier.intercept_[0])
    scores = expit(features @ weights + intercept)
    negative_scores = np.sort(scores[calibration][labels[calibration] == 0])[::-1]
    budget = int(FPR_CAP * len(negative_scores))
    threshold = float(negative_scores[budget]) + 1e-12
    predicted = scores[test] >= threshold
    positives = labels[test] == 1
    metrics = {
        "train": len(train_rows),
        "calibration": len(calibration),
        "test": len(test),
        "test_fpr": round(float(np.mean(predicted[~positives])), 4),
        "test_recall": round(float(np.mean(predicted[positives])), 4),
    }
    return {
        "intercept": intercept,
        "threshold": threshold,
        "weights_f32le": base64.b64encode(weights.tobytes()).decode("ascii"),
        "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".classifier-eval" / "data")
    parser.add_argument("--output", type=Path, default=SERVER / "mock-score-model.json")
    args = parser.parse_args()
    samples, checksums = load_samples(args.cache)
    models = {channel: train(rows) for channel, rows in deduplicate_by_channel(samples).items()}
    artifact = {"calibration_fpr_cap": FPR_CAP, "sources_sha256": checksums, "models": models}
    args.output.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({channel: model["metrics"] for channel, model in models.items()}, indent=2))


if __name__ == "__main__":
    main()
