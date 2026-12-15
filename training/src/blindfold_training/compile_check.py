"""Local Belfort eML compatibility & MLIR compile gate.

Runs ONLY local static checks and `belfort_ml.compile()` into a temporary directory.
Never logs in to Belfort, never spends credits, and never performs a remote deploy.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import warnings
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from blindfold_contracts.model_spec import EMBEDDING_DIM

from .models import ScorerModel
from .types import CompileResult, CompileStatus

EML_MAX_LAYER_VALUES = 32_768
SUPPORTED_EML_OPS = frozenset({"linear", "square"})
EXPECTED_BELFORT_ML_VERSION = "0.3.0"


def _static_check(model: ScorerModel) -> tuple[bool, int, int, list[str], str]:
    ops = model.op_names()
    counts = model.layer_value_counts()
    max_values = max(counts, default=0)
    warnings_out: list[str] = []

    if not model.head_kind.is_shippable:
        return (
            False,
            len(ops),
            max_values,
            warnings_out,
            (
                f"Head kind '{model.head_kind.value}' is a plaintext baseline "
                "and cannot compile to eML."
            ),
        )

    unsupported = sorted(set(ops) - SUPPORTED_EML_OPS)
    if unsupported:
        return (
            False,
            len(ops),
            max_values,
            warnings_out,
            f"Unsupported eML ops: {', '.join(unsupported)}.",
        )

    if model.input_dim != EMBEDDING_DIM:
        return (
            False,
            len(ops),
            max_values,
            warnings_out,
            f"Input dim {model.input_dim} does not match contract {EMBEDDING_DIM}.",
        )

    if max_values > EML_MAX_LAYER_VALUES:
        return (
            False,
            len(ops),
            max_values,
            warnings_out,
            f"Layer value count {max_values} exceeds eML limit ({EML_MAX_LAYER_VALUES}).",
        )

    return True, len(ops), max_values, warnings_out, "Static eML op and slot checks passed."


def _run_inprocess_belfort_compile(
    model: ScorerModel,
) -> tuple[CompileStatus, str | None, list[str], str]:
    try:
        installed = version("belfort-ml")
        import belfort_ml
        import torch
    except (PackageNotFoundError, ImportError, OSError) as exc:
        return (
            CompileStatus.SKIPPED_UNAVAILABLE,
            None,
            [],
            f"belfort-ml local compiler unavailable in current environment: {exc}",
        )

    to_torch = getattr(model, "to_torch_module", None)
    if to_torch is None:
        return (
            CompileStatus.REJECTED,
            installed,
            [],
            "Model does not support PyTorch export for belfort-ml compilation.",
        )

    torch_model: Any = to_torch()
    example_input = torch.zeros(1, model.input_dim, dtype=torch.float32)

    with (
        tempfile.TemporaryDirectory(prefix="blindfold-eml-") as tmpdir,
        warnings.catch_warnings(record=True) as seen,
    ):
        multi_ct_warning = getattr(belfort_ml, "MultiCiphertextWarning", Warning)
        warnings.simplefilter("always", multi_ct_warning)
        try:
            belfort_ml.compile(torch_model, example_input, "blindfold_candidate", Path(tmpdir))
        except Exception as exc:
            return CompileStatus.REJECTED, installed, [], f"belfort-ml.compile rejected: {exc}"
        emitted_warnings = list(
            dict.fromkeys(str(w.message) for w in seen if issubclass(w.category, multi_ct_warning))
        )
        return (
            CompileStatus.ACCEPTED,
            installed,
            emitted_warnings,
            "belfort-ml local MLIR frontend accepted model (batch=1, no deploy).",
        )


def _run_subprocess_belfort_compile(
    model: ScorerModel, python_executable: Path
) -> tuple[CompileStatus, str | None, list[str], str]:
    weights = model.to_weights_dict()
    script = r"""
import json, sys, tempfile, warnings
from importlib.metadata import version
from pathlib import Path
import belfort_ml, torch
from torch import nn

raw = json.loads(Path(sys.argv[1]).read_text())
kind = raw["head_kind"]
if kind == "square_mlp":
    w1 = torch.tensor(raw["w1"], dtype=torch.float32)
    b1 = torch.tensor(raw["b1"], dtype=torch.float32)
    w2 = torch.tensor(raw["w2"], dtype=torch.float32).unsqueeze(0)
    b2 = torch.tensor([raw["b2"]], dtype=torch.float32)
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.hidden = nn.Linear(w1.shape[1], w1.shape[0])
            self.score = nn.Linear(w1.shape[0], 1)
        def forward(self, x):
            h = self.hidden(x)
            return self.score(h * h)
    m = M()
    with torch.no_grad():
        m.hidden.weight.copy_(w1); m.hidden.bias.copy_(b1)
        m.score.weight.copy_(w2); m.score.bias.copy_(b2)
    dim = int(w1.shape[1])
elif kind == "square_mlp_2layer":
    w1 = torch.tensor(raw["w1"], dtype=torch.float32)
    b1 = torch.tensor(raw["b1"], dtype=torch.float32)
    w2 = torch.tensor(raw["w2"], dtype=torch.float32)
    b2 = torch.tensor(raw["b2"], dtype=torch.float32)
    w3 = torch.tensor(raw["w3"], dtype=torch.float32).unsqueeze(0)
    b3 = torch.tensor([raw["b3"]], dtype=torch.float32)
    class M2(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(w1.shape[1], w1.shape[0])
            self.l2 = nn.Linear(w2.shape[1], w2.shape[0])
            self.l3 = nn.Linear(w2.shape[0], 1)
        def forward(self, x):
            h1 = self.l1(x)
            h2 = self.l2(h1 * h1)
            return self.l3(h2 * h2)
    m = M2()
    with torch.no_grad():
        m.l1.weight.copy_(w1); m.l1.bias.copy_(b1)
        m.l2.weight.copy_(w2); m.l2.bias.copy_(b2)
        m.l3.weight.copy_(w3); m.l3.bias.copy_(b3)
    dim = int(w1.shape[1])
elif kind == "linear":
    w = torch.tensor(raw["w"], dtype=torch.float32).unsqueeze(0)
    b = torch.tensor([raw["b"]], dtype=torch.float32)
    m = nn.Linear(w.shape[1], 1)
    with torch.no_grad():
        m.weight.copy_(w); m.bias.copy_(b)
    dim = int(w.shape[1])
else:
    raise SystemExit(f"Unsupported kind {kind}")

m.eval()
with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings(record=True) as seen:
    sample = torch.zeros(1, dim, dtype=torch.float32)
    belfort_ml.compile(m, sample, "blindfold_candidate", Path(tmp))
    print(json.dumps({
        "version": version("belfort-ml"),
        "warnings": [str(w.message) for w in seen],
    }))
"""
    with tempfile.TemporaryDirectory(prefix="blindfold-subproc-") as tmpdir:
        weights_file = Path(tmpdir) / "weights.json"
        weights_file.write_text(json.dumps(weights), encoding="utf-8")
        proc = subprocess.run(
            [str(python_executable), "-c", script, str(weights_file)],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
    if proc.returncode != 0:
        stderr = (proc.stderr or proc.stdout).strip()
        if "No module named 'belfort_ml'" in stderr or "No module named 'torch'" in stderr:
            return CompileStatus.SKIPPED_UNAVAILABLE, None, [], stderr
        return CompileStatus.REJECTED, None, [], stderr or "belfort-ml subprocess failed"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    return (
        CompileStatus.ACCEPTED,
        str(payload.get("version")),
        [str(w) for w in payload.get("warnings", [])],
        "belfort-ml local MLIR frontend accepted model via external Python (no deploy).",
    )


def check_eml_compatibility(
    model: ScorerModel,
    *,
    require_mlir: bool = False,
    belfort_python: Path | None = None,
) -> CompileResult:
    """Verify a candidate model fits Belfort eML before promotion.

    Always runs static op/slot checks. Runs local `belfort_ml.compile()` when installed
    (or via `belfort_python`). If `require_mlir=True`, unavailable `belfort-ml` fails the gate.
    """
    static_ok, op_count, max_values, static_warnings, static_detail = _static_check(model)
    if not static_ok:
        return CompileResult(
            status=CompileStatus.REJECTED,
            passed=False,
            static_ok=False,
            op_count=op_count,
            max_layer_values=max_values,
            warnings=static_warnings,
            detail=static_detail,
        )

    if belfort_python is not None:
        status, ml_ver, mlir_warnings, detail = _run_subprocess_belfort_compile(
            model, belfort_python
        )
    else:
        status, ml_ver, mlir_warnings, detail = _run_inprocess_belfort_compile(model)

    passed = status is CompileStatus.ACCEPTED or (
        status is CompileStatus.SKIPPED_UNAVAILABLE and not require_mlir
    )
    return CompileResult(
        status=status,
        passed=passed,
        static_ok=True,
        belfort_ml_version=ml_ver,
        op_count=op_count,
        max_layer_values=max_values,
        warnings=static_warnings + mlir_warnings,
        detail=f"{static_detail} {detail}".strip(),
    )
