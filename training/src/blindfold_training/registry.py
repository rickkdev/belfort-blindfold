"""Versioned model registry, append-only metrics log, and one-command rollback."""

from __future__ import annotations

import json
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from blindfold_contracts import model_spec
from blindfold_contracts.models import ModelStatus
from blindfold_mock_eml.head import SquareHead
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from .models import NonShippableModelError, ScorerModel
from .types import HeadKind, ModelManifest, PromotionDecision, ShadowReport

_VERSION_RE = re.compile(r"^([a-z0-9]+(?:-[a-z0-9]+)*)@([0-9]+)\.([0-9]+)\.([0-9]+)$")


class RegistryState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    live_model_version: str | None = None
    history: list[str] = Field(default_factory=list)
    last_trained_at: AwareDatetime | None = None


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".part",
        delete=False,
    ) as tmp:
        tmp_path = Path(tmp.name)
        try:
            tmp.write(content)
            tmp.flush()
            tmp_path.replace(path)
        finally:
            tmp_path.unlink(missing_ok=True)


def _version_dir_name(model_version: str) -> str:
    if not _VERSION_RE.match(model_version):
        raise ValueError(f"Invalid semantic ModelVersion: {model_version}")
    return model_version.replace("@", "__")


class ModelRegistry:
    """File-backed versioned model registry with atomic state updates and metrics log."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.models_dir = root / "models"
        self.state_path = root / "state.json"
        self.metrics_log_path = root / "metrics_log.jsonl"
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def load_state(self) -> RegistryState:
        if not self.state_path.exists():
            return RegistryState()
        return RegistryState.model_validate_json(self.state_path.read_text(encoding="utf-8"))

    def _save_state(self, state: RegistryState) -> None:
        _atomic_write_text(self.state_path, state.model_dump_json(indent=2))

    def append_log(self, event_type: str, payload: dict[str, Any]) -> None:
        entry = {
            "timestamp": datetime.now(UTC).isoformat(),
            "event": event_type,
            **payload,
        }
        self.metrics_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.metrics_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")

    def read_metrics_log(self) -> list[dict[str, Any]]:
        if not self.metrics_log_path.exists():
            return []
        return [
            json.loads(line)
            for line in self.metrics_log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def version_dir(self, model_version: str) -> Path:
        return self.models_dir / _version_dir_name(model_version)

    def manifest_path(self, model_version: str) -> Path:
        return self.version_dir(model_version) / "manifest.json"

    def weights_path(self, model_version: str) -> Path:
        return self.version_dir(model_version) / "weights.json"

    def list_manifests(self) -> list[ModelManifest]:
        manifests: list[ModelManifest] = []
        if not self.models_dir.exists():
            return manifests
        for path in sorted(self.models_dir.glob("*/manifest.json")):
            manifests.append(ModelManifest.model_validate_json(path.read_text(encoding="utf-8")))
        manifests.sort(key=lambda m: (m.created_at, m.model_version))
        return manifests

    def get_manifest(self, model_version: str) -> ModelManifest:
        path = self.manifest_path(model_version)
        if not path.exists():
            raise KeyError(f"Unknown model version: {model_version}")
        return ModelManifest.model_validate_json(path.read_text(encoding="utf-8"))

    def get_live_manifest(self) -> ModelManifest | None:
        state = self.load_state()
        if state.live_model_version is None:
            return None
        return self.get_manifest(state.live_model_version)

    def next_version(self, prefix: str = "square384", bump: str = "minor") -> str:
        """Compute the next semantic ModelVersion (e.g. square384@0.1.0 -> square384@0.2.0)."""
        versions: list[tuple[int, int, int]] = []
        for m in self.list_manifests():
            match = _VERSION_RE.match(m.model_version)
            if match and match.group(1) == prefix:
                versions.append((int(match.group(2)), int(match.group(3)), int(match.group(4))))
        if not versions:
            return f"{prefix}@0.1.0"
        major, minor, patch = max(versions)
        if bump == "major":
            return f"{prefix}@{major + 1}.0.0"
        if bump == "patch":
            return f"{prefix}@{major}.{minor}.{patch + 1}"
        return f"{prefix}@{major}.{minor + 1}.0"

    def register_candidate(self, manifest: ModelManifest, model: ScorerModel) -> ModelManifest:
        """Save a candidate model's weights and manifest, and record it in `metrics_log.jsonl`."""
        if not model.head_kind.is_shippable:
            raise NonShippableModelError(
                f"Cannot register non-shippable model '{model.head_kind.value}' in the registry."
            )
        w_path = self.weights_path(manifest.model_version)
        m_path = self.manifest_path(manifest.model_version)
        _atomic_write_text(w_path, json.dumps(model.to_weights_dict()))
        stored = manifest.model_copy(update={"weights_file": str(w_path.relative_to(self.root))})
        _atomic_write_text(m_path, stored.model_dump_json(indent=2))

        state = self.load_state()
        state.last_trained_at = stored.created_at
        self._save_state(state)

        self.append_log(
            "candidate_registered",
            {
                "model_version": stored.model_version,
                "data_snapshot_hash": stored.data_snapshot_hash,
                "embedder_version": stored.embedder_version,
                "head_kind": stored.head_kind.value,
                "class_balancing": stored.class_balancing.value,
                "compile_passed": stored.compile_result.passed,
                "metrics": stored.metrics.overall.model_dump(mode="json"),
            },
        )
        return stored

    def promote(
        self,
        model_version: str,
        *,
        decision: PromotionDecision | None = None,
        shadow_report: ShadowReport | None = None,
    ) -> ModelManifest:
        """Promote a registered model version to LIVE, retiring the previous live version."""
        state = self.load_state()
        candidate = self.get_manifest(model_version)
        if not candidate.compile_result.passed:
            raise ValueError(f"Cannot promote {model_version}: compile check did not pass.")
        if candidate.embedder_version != model_spec.EMBEDDER_VERSION:
            raise ValueError(
                f"Cannot promote {model_version}: embedder_version "
                f"{candidate.embedder_version} != contract {model_spec.EMBEDDER_VERSION}."
            )
        if (
            candidate.head_kind is not HeadKind.SQUARE_MLP
            or candidate.input_dim != model_spec.EMBEDDING_DIM
            or candidate.hidden_dim != model_spec.HEAD_HIDDEN_DIM
        ):
            raise ValueError(
                f"Cannot promote {model_version}: live scorer only supports "
                f"{HeadKind.SQUARE_MLP.value} "
                f"{model_spec.EMBEDDING_DIM}->{model_spec.HEAD_HIDDEN_DIM}->1."
            )

        prev_live = state.live_model_version
        if prev_live is not None and prev_live != model_version:
            old_manifest = self.get_manifest(prev_live).model_copy(
                update={"status": ModelStatus.RETIRED}
            )
            _atomic_write_text(
                self.manifest_path(prev_live), old_manifest.model_dump_json(indent=2)
            )
            if not state.history or state.history[-1] != prev_live:
                state.history.append(prev_live)

        promoted = candidate.model_copy(
            update={"status": ModelStatus.LIVE, "previous_live_version": prev_live}
        )
        _atomic_write_text(self.manifest_path(model_version), promoted.model_dump_json(indent=2))

        state.live_model_version = model_version
        self._save_state(state)

        self.append_log(
            "promoted",
            {
                "model_version": model_version,
                "previous_live_version": prev_live,
                "decision": decision.model_dump(mode="json") if decision else None,
                "shadow": shadow_report.model_dump(mode="json") if shadow_report else None,
            },
        )
        return promoted

    def rollback(self, target_version: str | None = None) -> ModelManifest:
        """One-command rollback to the previous live version (or explicit `target_version`)."""
        state = self.load_state()
        current_live = state.live_model_version
        if current_live is None:
            raise ValueError("No live model version to roll back from.")

        if target_version is None:
            if not state.history:
                raise ValueError(
                    f"No previous live version in history to roll back from {current_live}."
                )
            restored_version = state.history[-1]
        else:
            if target_version == current_live:
                raise ValueError(f"Version {target_version} is already live.")
            restored_version = target_version

        # Validate target BEFORE retiring the current live version so failed rollbacks are atomic.
        target_manifest = self.get_manifest(restored_version)
        if target_manifest.status is not ModelStatus.RETIRED:
            raise ValueError(
                f"Cannot roll back to {restored_version}: status is "
                f"'{target_manifest.status.value}' (expected a previously live retired version)."
            )
        if not target_manifest.compile_result.passed:
            raise ValueError(
                f"Cannot roll back to {restored_version}: compile check did not pass."
            )
        if target_manifest.embedder_version != model_spec.EMBEDDER_VERSION:
            raise ValueError(
                f"Cannot roll back to {restored_version}: embedder_version "
                f"{target_manifest.embedder_version} != contract {model_spec.EMBEDDER_VERSION}."
            )
        if (
            target_manifest.head_kind is not HeadKind.SQUARE_MLP
            or target_manifest.input_dim != model_spec.EMBEDDING_DIM
            or target_manifest.hidden_dim != model_spec.HEAD_HIDDEN_DIM
        ):
            raise ValueError(
                f"Cannot roll back to {restored_version}: incompatible head shape for live scorer."
            )

        if target_version is None:
            state.history.pop()
        else:
            state.history = [v for v in state.history if v != restored_version]

        # Retire current live version.
        retired = self.get_manifest(current_live).model_copy(update={"status": ModelStatus.RETIRED})
        _atomic_write_text(self.manifest_path(current_live), retired.model_dump_json(indent=2))

        # Restore target version to LIVE.
        restored = target_manifest.model_copy(update={"status": ModelStatus.LIVE})
        _atomic_write_text(self.manifest_path(restored_version), restored.model_dump_json(indent=2))

        state.live_model_version = restored_version
        self._save_state(state)

        self.append_log(
            "rollback",
            {
                "from_version": current_live,
                "to_version": restored_version,
            },
        )
        return restored

    def load_square_head(self, model_version: str) -> SquareHead:
        """Load a registered `square_mlp` model as a `blindfold_mock_eml.SquareHead`."""
        return SquareHead.from_json(self.weights_path(model_version))

    def load_live_square_head(self) -> tuple[str, SquareHead]:
        state = self.load_state()
        if state.live_model_version is None:
            raise ValueError("Registry has no live model version.")
        return state.live_model_version, self.load_square_head(state.live_model_version)
