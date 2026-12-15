"""Run one budget-capped Belfort CKKS benchmark on held-out SpamAssassin mail."""

import argparse
import json
import os
import re
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from uuid import uuid4

import belfort_ml
import httpx
import numpy as np
import torch
from belfort_ml.gateway_connector.deploys import LAUNCH_STEPS, Deploy
from belfort_ml.gateway_connector.models import ClientToken, Model
from belfort_ml_client import Client
from classifier_data import atomic_write, deduplicate, load_samples
from classifier_eval import (
    CAPS,
    MODEL_ID,
    REVISION,
    SEED,
    SquareMLP,
    embeddings,
    low_fpr_threshold,
    score_metrics,
    sliced,
    split_samples,
    train_scorer,
)
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer
from threadpoolctl import threadpool_limits

PER_CLASS = 20
ACTIVE = {"starting", "ready"}
STARTUP_TIMEOUT = 1200
STOP_TIMEOUT = 300
PAID_DEPLOY_APPROVAL = (
    "Paid deployment requires approval (see CONTRIBUTING.md) and --confirm-paid-deploy."
)


class BenchmarkError(RuntimeError):
    pass


@dataclass(frozen=True)
class TestBatch:
    model: SquareMLP
    vectors: NDArray[np.float32]
    labels: NDArray[np.int64]
    threshold: float
    checksums: dict[str, str]


@dataclass(frozen=True)
class Prediction:
    logit: float
    probability: float
    positive: bool

    @classmethod
    def from_logit(cls, logit: float, threshold: float) -> "Prediction":
        return cls(
            logit, torch.tensor(logit, dtype=torch.float64).sigmoid().item(), logit >= threshold
        )


@dataclass(frozen=True)
class Score:
    label: int
    request_id: str
    plaintext_logit: float
    encrypted_logit: float
    plaintext_probability: float
    encrypted_probability: float
    plaintext_prediction: bool
    encrypted_prediction: bool
    abs_diff: float
    latency_ms: float
    wall_ms: float
    encrypt_ms: float
    decrypt_ms: float
    input_ciphertext_bytes: int
    output_ciphertext_bytes: int


@dataclass(frozen=True)
class Teardown:
    deploy_id: str
    status: str
    active_deployments: int | None
    client_released: bool
    account_credits_used: int | None = None
    account_credits_reserved: int | None = None
    deployment_credits_used: int | None = None


class InferenceSizes(httpx.BaseTransport):
    def __init__(self) -> None:
        self.client = httpx.Client(trust_env=True)
        self.sizes: tuple[int, int] | None = None

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        response = self.client.send(request, stream=True)
        if request.method == "POST" and request.url.path.endswith("/client/infer"):
            self.sizes = (
                (len(request.content), len(response.read())) if response.is_success else None
            )
        return response

    def close(self) -> None:
        self.client.close()


def select_batch(
    labels: NDArray[np.int64], sources: NDArray[np.str_], test: NDArray[np.int64]
) -> NDArray[np.int64]:
    rng = np.random.default_rng(SEED)
    rows = test[sources[test] == "spamassassin"]
    groups = [rows[labels[rows] == label] for label in (0, 1)]
    if any(len(group) < PER_CLASS for group in groups):
        raise BenchmarkError("Held-out SpamAssassin split needs at least 20 examples per class.")
    return rng.permutation(
        np.concatenate([rng.choice(group, PER_CLASS, replace=False) for group in groups])
    )


def prepare_batch(work: Path, batch_size: int) -> TestBatch:
    samples, checksums = load_samples(work / "downloads")
    embedder = SentenceTransformer(
        MODEL_ID, revision=REVISION, device="cpu", trust_remote_code=False
    )
    if embedder.max_seq_length != 256 or embedder.get_sentence_embedding_dimension() != 384:
        raise BenchmarkError("Unexpected MiniLM configuration.")
    samples, _ = deduplicate(samples, embedder.tokenizer, embedder.max_seq_length)
    labels = np.array([sample.label for sample in samples], dtype=np.int64)
    sources = np.array([sample.source for sample in samples])
    train, calibration, test = split_samples(labels, sources)
    selected = select_batch(labels, sources, test)
    vectors = embeddings(embedder, [sample.text for sample in samples], work, batch_size)
    model = train_scorer("square", vectors, labels, train)
    email_calibration = calibration[sliced(sources[calibration], "email")]
    with torch.inference_mode():
        calibration_logits = (
            model.double()(torch.from_numpy(vectors[email_calibration]).double()).flatten().numpy()
        )
    model.float()
    threshold = low_fpr_threshold(labels[email_calibration], calibration_logits, CAPS[0])
    return TestBatch(model, vectors[selected], labels[selected], threshold, checksums)


def plaintext_predictions(batch: TestBatch) -> list[Prediction]:
    with torch.inference_mode():
        return [
            Prediction.from_logit(
                batch.model(torch.from_numpy(vector[None, :])).item(), batch.threshold
            )
            for vector in batch.vectors
        ]


def score_batch(
    client: Client, sizes: InferenceSizes, batch: TestBatch, plaintext: list[Prediction]
) -> list[Score]:
    rows = []
    for vector, label, plain in zip(batch.vectors, batch.labels, plaintext, strict=True):
        sizes.sizes = None
        start = time.perf_counter()
        answer = client.infer([vector.tolist()])
        wall_ms = (time.perf_counter() - start) * 1000
        values = answer["values"]
        if len(values) != 1 or not np.isfinite(values[0]) or sizes.sizes is None:
            raise BenchmarkError("Invalid or unmeasured encrypted inference response.")
        encrypted = Prediction.from_logit(float(values[0]), batch.threshold)
        rows.append(
            Score(
                label=int(label),
                request_id=answer["request_id"],
                plaintext_logit=plain.logit,
                encrypted_logit=encrypted.logit,
                plaintext_probability=plain.probability,
                encrypted_probability=encrypted.probability,
                plaintext_prediction=plain.positive,
                encrypted_prediction=encrypted.positive,
                abs_diff=abs(plain.logit - encrypted.logit),
                latency_ms=float(answer["latency_ms"]),
                wall_ms=wall_ms,
                encrypt_ms=float(answer["encrypt_ms"]),
                decrypt_ms=float(answer["decrypt_ms"]),
                input_ciphertext_bytes=sizes.sizes[0],
                output_ciphertext_bytes=sizes.sizes[1],
            )
        )
    return rows


def active_count(provider: belfort_ml.Provider) -> int:
    return sum(deploy.status in ACTIVE for deploy in provider.deploys.list())


def safe_diagnostic(value: object, secrets: tuple[str, ...]) -> str:
    text = str(value)
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[redacted]")
    text = re.sub(r"https?://\S+", "[redacted URL]", text, flags=re.IGNORECASE)
    text = re.sub(r"\bBearer\s+\S+", "Bearer [redacted]", text, flags=re.IGNORECASE)
    return " ".join(text.split())[:500]


def log_failure(phase: str, error: Exception, secrets: tuple[str, ...]) -> None:
    code = safe_diagnostic(getattr(error, "code", None), secrets)
    status = safe_diagnostic(getattr(error, "status_code", None), secrets)
    detail = safe_diagnostic(error, secrets)
    print(
        f"{phase} failed: {type(error).__name__} (code={code}, http_status={status}): {detail}",
        file=sys.stderr,
        flush=True,
    )


def wait_for_deploy(
    provider: belfort_ml.Provider, deploy: Deploy, *, timeout: float = STARTUP_TIMEOUT
) -> None:
    start = time.monotonic()
    last: tuple[str, str] | None = None
    while True:
        deploy.refresh()
        if deploy.status == "ready":
            print(
                f"Deployment {deploy.id}: ready after {time.monotonic() - start:.1f}s", flush=True
            )
            return
        # refresh() drops launch progress and errors from this SDK status response.
        status = provider.deploys._status(deploy.id)
        if status["status"] in {"failed", "stopped", "stopping"}:
            error = status.get("error") or {}
            raise BenchmarkError(
                f"Deployment ended {status['status']} "
                f"({error.get('code') or 'no code'}): {error.get('message') or 'no detail'}"
            )
        step = (status.get("progress") or {}).get("step")
        transition = ("starting", LAUNCH_STEPS.get(step, "no launch step reported"))
        if transition != last:
            print(
                f"Deployment {deploy.id}: {transition[0]} — {transition[1]} "
                f"({time.monotonic() - start:.1f}s)",
                flush=True,
            )
            last = transition
        if time.monotonic() - start >= timeout:
            raise BenchmarkError(
                f"Deployment did not reach ready within {timeout:g}s ({transition[1]})."
            )
        time.sleep(5)


def stop_and_verify(
    provider: belfort_ml.Provider,
    model: Model,
    minted: ClientToken,
    deploy: Deploy | None,
    on_stop_requested: Callable[[str], None],
) -> tuple[str, str, int]:
    if deploy is None:
        matches = [
            item
            for item in provider.deploys.list(m_id=model.id)
            if item.c_id == minted.c_id and item.status in ACTIVE | {"stopping"}
        ]
    else:
        matches = [replace(deploy, _deploys=provider.deploys)]
    for item in matches:
        conflict = None
        try:
            item.stop()
        except belfort_ml.ConflictError as exc:
            conflict = exc
        finally:
            on_stop_requested(item.id)
        deadline = time.monotonic() + STOP_TIMEOUT
        while True:
            status = provider.deploys._status(item.id)["status"]
            if status == "stopped":
                break
            if conflict is not None and status != "stopping":
                raise conflict
            if time.monotonic() >= deadline:
                raise BenchmarkError(
                    f"Deployment {item.id} did not report stopped within {STOP_TIMEOUT}s "
                    f"(last status: {status!r})."
                )
            time.sleep(5)
        print(f"Deployment {item.id}: stopped", flush=True)
    remaining = active_count(provider)
    print(f"Active deployments after cleanup: {remaining}", flush=True)
    if remaining or len(matches) > 1:
        raise BenchmarkError("Unexpected deployment count during cleanup.")
    return (matches[0].id, "stopped", remaining) if matches else ("", "not_found", remaining)


def run_encrypted(
    api_key: str,
    batch: TestBatch,
    work: Path,
    plaintext: list[Prediction],
    output: Path,
    *,
    confirm_paid_deploy: bool = False,
) -> dict[str, object]:
    if not confirm_paid_deploy:
        raise BenchmarkError(PAID_DEPLOY_APPROVAL)
    with (
        belfort_ml.Provider(api_key=api_key) as provider,
        belfort_ml.Provider(api_key=api_key, max_retries=0) as single_attempt,
    ):
        if active_count(provider):
            raise BenchmarkError("Account already has an active deployment; no deployment started.")
        print("Account preflight: 0 active deployments. Compiling model.", flush=True)
        name = f"blindfold_ckks_{uuid4().hex}"
        example = torch.zeros((1, 384), dtype=torch.float32)
        artifacts = belfort_ml.compile(batch.model, example, name, work / "compile")
        model = provider.models.create(artifacts, name, wait=True)
        minted = model.create_client(label=name)
        secrets = (api_key, minted.token)
        sizes = InferenceSizes()
        report: dict[str, object] | None = None
        pending: Teardown | None = None
        stop_result: tuple[str, str, int] | None = None
        with Client(token=minted.token, cache_dir=work / "client", http_transport=sizes) as client:
            phase = "Client preflight"
            try:
                client.fetch_code()
                client.publish_keys()
                model.wait_for_keys(minted)
                key_bytes = next(
                    (keys.size_bytes for keys in model.clients() if keys.id == minted.c_id), None
                )
                if key_bytes is None or key_bytes <= 0:
                    raise BenchmarkError("Client evaluation key size was not reported.")
                if active_count(provider):
                    raise BenchmarkError("Account became busy; no deployment started.")
                print(f"Client ready to deploy: {key_bytes} evaluation key bytes.", flush=True)
                deploy = None
                rows = None

                def save_measurements(deploy_id: str) -> None:
                    nonlocal pending, report
                    if rows is None:
                        return
                    pending = Teardown(deploy_id, "stop_requested", None, client_released=False)
                    report = summarize(batch, rows, key_bytes, pending)
                    write_report(output, report)
                    print_metrics(report)
                    print(f"Measurements saved: {output}", flush=True)

                phase = "Deployment creation"
                try:
                    deploy = single_attempt.deploys.create(
                        model.id,
                        max_lifetime=1800,
                        idle_timeout=900,
                        key_set=minted,
                        wait=False,
                        dev_mode=False,
                    )
                    print(f"Deployment {deploy.id}: created", flush=True)
                    phase = "GPU startup"
                    observer = provider.deploys.get(deploy.id)
                    wait_for_deploy(provider, observer)
                    phase = "GPU key loading"
                    try:
                        observer.load_keys(minted, timeout=120)
                    except belfort_ml.ConflictError as exc:
                        if exc.code != "keys_already_loaded":
                            raise
                    phase = "Client readiness"
                    ready = client.wait_until_ready(timeout=120)
                    if ready.get("d_id") != deploy.id:
                        raise BenchmarkError("Client is not ready on the benchmark deployment.")
                    print(f"Deployment {deploy.id}: client keys ready; scoring batch", flush=True)
                    phase = "Encrypted scoring"
                    rows = score_batch(client, sizes, batch, plaintext)
                except Exception as exc:
                    log_failure(phase, exc, secrets)
                    raise
                finally:
                    try:
                        stop_result = stop_and_verify(
                            provider, model, minted, deploy, save_measurements
                        )
                    except Exception as exc:
                        log_failure("Deployment teardown", exc, secrets)
                        raise
            except Exception as exc:
                if phase == "Client preflight":
                    log_failure(phase, exc, secrets)
                raise
            finally:
                client.release()
                print("Client evaluation key set released.", flush=True)
                if stop_result is None and pending is not None and report is not None:
                    report["teardown"] = asdict(replace(pending, client_released=True))
                    write_report(output, report)
        assert report is not None and stop_result is not None
        deploy_id, status, remaining = stop_result
        teardown = Teardown(deploy_id, status, remaining, client_released=True)
        try:
            credits = provider.credits.get()
            deployment = provider.deploys._record(deploy_id)
            teardown = Teardown(
                deploy_id,
                status,
                remaining,
                client_released=True,
                account_credits_used=credits["used"],
                account_credits_reserved=credits["reserved"],
                deployment_credits_used=deployment["credits_used"],
            )
        finally:
            report["teardown"] = asdict(teardown)
            write_report(output, report)
        return report


def summarize(
    batch: TestBatch, rows: list[Score], key_bytes: int, teardown: Teardown
) -> dict[str, object]:
    if len(rows) != len(batch.labels) or not rows:
        raise BenchmarkError("Cannot summarize an empty or incomplete batch.")
    plain = np.array([row.plaintext_logit for row in rows])
    encrypted = np.array([row.encrypted_logit for row in rows])
    diff = np.abs(encrypted - plain)

    def metrics(logits: NDArray[np.float64]) -> dict[str, float]:
        result = score_metrics(batch.labels, logits, batch.threshold)
        return {
            "accuracy": float(np.mean((logits >= batch.threshold) == batch.labels)),
            "recall": result["recall"],
            "fpr": result["fpr"],
        }

    def percentile(field: str) -> dict[str, float]:
        p50, p95 = np.percentile([getattr(row, field) for row in rows], [50, 95])
        return {"p50": float(p50), "p95": float(p95)}

    return {
        "source": "spamassassin",
        "seed": SEED,
        "input_checksums": batch.checksums,
        "threshold": batch.threshold,
        "calibration_fpr_cap": CAPS[0],
        "email_count": len(rows),
        "plaintext": metrics(plain),
        "encrypted": metrics(encrypted),
        "prediction_flips": int(
            np.sum((plain >= batch.threshold) != (encrypted >= batch.threshold))
        ),
        "logit_abs_diff": {
            "max": float(np.max(diff)),
            "mean": float(np.mean(diff)),
            "median": float(np.median(diff)),
            "rmse": float(np.sqrt(np.mean(diff**2))),
        },
        "latency": {
            field: percentile(field)
            for field in ("latency_ms", "wall_ms", "encrypt_ms", "decrypt_ms")
        },
        "evaluation_key_bytes": key_bytes,
        "input_ciphertext_bytes": sorted({row.input_ciphertext_bytes for row in rows}),
        "output_ciphertext_bytes": sorted({row.output_ciphertext_bytes for row in rows}),
        "teardown": asdict(teardown),
        "scores": [asdict(row) for row in rows],
    }


def write_report(output: Path, report: dict[str, object]) -> None:
    with atomic_write(output) as out:
        out.write((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())


def print_metrics(report: dict[str, object]) -> None:
    lines = ["| Metric | Result |", "| --- | --- |"]
    for name in (
        "email_count",
        "threshold",
        "plaintext",
        "encrypted",
        "prediction_flips",
        "logit_abs_diff",
        "latency",
        "evaluation_key_bytes",
        "input_ciphertext_bytes",
        "output_ciphertext_bytes",
    ):
        lines.append(f"| {name} | `{json.dumps(report[name])}` |")
    print("\n".join(lines), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path(".classifier-eval"))
    parser.add_argument("--output", type=Path, default=Path("/tmp/eml_ckks_results.json"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--confirm-paid-deploy", action="store_true", help=PAID_DEPLOY_APPROVAL)
    args = parser.parse_args()

    if not args.confirm_paid_deploy:
        parser.error(PAID_DEPLOY_APPROVAL)
    api_key = os.environ.pop("BELFORT_API_KEY", None)
    if not api_key:
        parser.error("BELFORT_API_KEY is required.")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args.work.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    try:
        with threadpool_limits(limits=args.threads):
            batch = prepare_batch(args.work, args.batch_size)
            plaintext = plaintext_predictions(batch)
        report = run_encrypted(
            api_key,
            batch,
            args.work,
            plaintext,
            args.output,
            confirm_paid_deploy=args.confirm_paid_deploy,
        )
    except Exception as exc:
        print(f"Benchmark failed: {type(exc).__name__}", file=sys.stderr)
        return 1

    print(f"Teardown: {json.dumps(report['teardown'])}", flush=True)
    print(f"Report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
