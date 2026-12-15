"""CLI entry point (`blindfold-train`) for offline training, status, and one-command rollback."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from blindfold_mock_eml.scorer import MockEmlScorer

from .data import (
    load_honeypot_inbox,
    load_phishing_email_csv,
    load_phishtank,
    load_reports_jsonl,
    load_uci_sms,
)
from .embedder import CachedEmbedder, DeterministicHashEmbedder, Embedder, MiniLmEmbedder
from .pipeline import PipelineConfig, TrainingPipeline
from .registry import ModelRegistry
from .types import (
    ClassBalancingStrategy,
    HeadKind,
    RetrainCadence,
    SourceProvenance,
    TenantPoolConfig,
    TrainingSample,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="blindfold-train",
        description="Offline training, evaluation, versioning, and rollback for Blindfold.",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path(".blindfold-registry"),
        help="Path to the model registry directory.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train_cmd = sub.add_parser("train", help="Run a retrain + evaluation + compile check cycle.")
    train_cmd.add_argument(
        "--cadence",
        choices=[c.value for c in RetrainCadence],
        default=RetrainCadence.WEEKLY.value,
        help="Retraining cadence (weekly default, switchable to monthly).",
    )
    train_cmd.add_argument(
        "--balancing",
        choices=[b.value for b in ClassBalancingStrategy],
        default=ClassBalancingStrategy.CLASS_WEIGHTS.value,
    )
    train_cmd.add_argument(
        "--head",
        choices=[h.value for h in HeadKind],
        default=HeadKind.SQUARE_MLP.value,
    )
    train_cmd.add_argument("--reports-jsonl", type=Path, default=None)
    train_cmd.add_argument("--opt-in-tenant", action="append", default=[])
    train_cmd.add_argument("--uci-sms", type=Path, default=None)
    train_cmd.add_argument("--phishing-csv", type=Path, default=None)
    train_cmd.add_argument("--phishtank", type=Path, default=None)
    train_cmd.add_argument("--honeypot", type=Path, default=None)
    train_cmd.add_argument("--embedder", choices=["minilm", "hash-stub"], default="minilm")
    train_cmd.add_argument("--cache-dir", type=Path, default=None)
    train_cmd.add_argument("--require-mlir", action="store_true")
    train_cmd.add_argument("--belfort-python", type=Path, default=None)
    train_cmd.add_argument("--no-promote", action="store_true")

    rb_cmd = sub.add_parser("rollback", help="One-command rollback to the previous live version.")
    rb_cmd.add_argument("--to", dest="target_version", default=None)

    sub.add_parser("status", help="Show live model version, history, and metrics log count.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    registry = ModelRegistry(args.registry)

    if args.command == "status":
        state = registry.load_state()
        payload: dict[str, Any] = {
            "live_model_version": state.live_model_version,
            "history": state.history,
            "last_trained_at": state.last_trained_at.isoformat() if state.last_trained_at else None,
            "registered_models": [m.model_version for m in registry.list_manifests()],
            "metrics_log_entries": len(registry.read_metrics_log()),
        }
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "rollback":
        restored = registry.rollback(target_version=args.target_version)
        print(
            json.dumps(
                {"rolled_back_to": restored.model_version, "status": restored.status}, indent=2
            )
        )
        return 0

    public_samples: list[TrainingSample] = []
    public_sources: list[SourceProvenance] = []
    if args.uci_sms is not None:
        s, p = load_uci_sms(args.uci_sms)
        public_samples.extend(s)
        public_sources.append(p)
    if args.phishing_csv is not None:
        s, p = load_phishing_email_csv(args.phishing_csv)
        public_samples.extend(s)
        public_sources.append(p)
    if args.phishtank is not None:
        s, p = load_phishtank(args.phishtank)
        public_samples.extend(s)
        public_sources.append(p)
    if args.honeypot is not None:
        s, p = load_honeypot_inbox(args.honeypot)
        public_samples.extend(s)
        public_sources.append(p)

    reports = load_reports_jsonl(args.reports_jsonl) if args.reports_jsonl else []
    pool_cfg = TenantPoolConfig(
        default_opt_in=False,
        tenant_opt_in={tid: True for tid in args.opt_in_tenant},
    )

    embedder: Embedder = (
        DeterministicHashEmbedder() if args.embedder == "hash-stub" else MiniLmEmbedder()
    )
    if args.cache_dir is not None:
        embedder = CachedEmbedder(embedder, args.cache_dir)

    cfg = PipelineConfig(
        cadence=RetrainCadence(args.cadence),
        head_kind=HeadKind(args.head),
        class_balancing=ClassBalancingStrategy(args.balancing),
        require_mlir_compile=args.require_mlir,
        belfort_python=args.belfort_python,
    )
    pipeline = TrainingPipeline(registry, embedder, config=cfg)
    live_scorer = None
    if not args.no_promote and cfg.head_kind is HeadKind.SQUARE_MLP:
        live = registry.get_live_manifest()
        if live is not None:
            live_scorer = MockEmlScorer(
                head=registry.load_square_head(live.model_version),
                model_version=live.model_version,
            )
    result = pipeline.run(
        public_samples=public_samples,
        public_sources=public_sources,
        tenant_reports=reports,
        tenant_pool_config=pool_cfg,
        live_scorer=live_scorer,
        auto_promote=not args.no_promote,
    )
    print(
        json.dumps(
            {
                "model_version": result.manifest.model_version,
                "promoted": result.promoted,
                "compile_status": result.manifest.compile_result.status.value,
                "decision": result.decision.model_dump(mode="json"),
                "metrics": result.manifest.metrics.overall.model_dump(mode="json"),
                "shadow_report": (
                    result.shadow_report.model_dump(mode="json") if result.shadow_report else None
                ),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
