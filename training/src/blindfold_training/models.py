"""eML-compatible classifier heads, class balancing, training loop, and GBT baseline.

Shipping architecture (per docs/classifier-eval.md & blindfold_contracts.model_spec):
    Linear(384, 32) -> x^2 -> Linear(32, 1), returning raw logits.
Sigmoid and thresholding run client-side after decryption.

Gradient-boosted trees (`PlaintextGbtBaseline`) are a plaintext comparator only: they cannot
compile to Belfort eML and are explicitly rejected by export and promotion gates.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from blindfold_contracts.model_spec import EMBEDDING_DIM, HIDDEN_DIM
from blindfold_mock_eml.head import SquareHead
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from .types import ClassBalancingStrategy, HeadKind

Float64Array = NDArray[np.float64]
Float32Matrix = NDArray[np.float32]
Int64Array = NDArray[np.int64]


class NonShippableModelError(ValueError):
    """Raised when attempting to export or promote a non-eML baseline model."""


class TrainHyperparams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    epochs: int = Field(default=30, ge=1, le=500)
    batch_size: int = Field(default=128, ge=1)
    learning_rate: float = Field(default=0.005, gt=0.0)
    weight_decay: float = Field(default=0.02, ge=0.0)
    hidden_dim: int = Field(default=HIDDEN_DIM, ge=1, le=512)
    hidden_dim_2: int = Field(default=16, ge=1, le=256)
    seed: int = 2026
    gbt_estimators: int = Field(default=30, ge=1, le=500)
    gbt_learning_rate: float = Field(default=0.2, gt=0.0)


class ScorerModel(Protocol):
    @property
    def head_kind(self) -> HeadKind: ...

    @property
    def input_dim(self) -> int: ...

    @property
    def hidden_dim(self) -> int | None: ...

    def predict_logits(self, features: Float32Matrix | Float64Array) -> Float64Array: ...

    def layer_value_counts(self) -> list[int]: ...

    def op_names(self) -> list[str]: ...

    def to_weights_dict(self) -> dict[str, Any]: ...


def _sigmoid(x: Float64Array) -> Float64Array:
    clipped = np.clip(x, -40.0, 40.0)
    return np.asarray(1.0 / (1.0 + np.exp(-clipped)), dtype=np.float64)


def apply_class_balancing(
    features: Float32Matrix,
    labels: Int64Array,
    base_weights: Float64Array,
    strategy: ClassBalancingStrategy,
    *,
    seed: int = 2026,
) -> tuple[Float32Matrix, Int64Array, Float64Array]:
    """Balance minority-class (spam/phishing) samples via class weights or oversampling."""
    n = len(labels)
    if n == 0:
        raise ValueError("Cannot balance an empty training set.")
    pos_mask = labels == 1
    neg_mask = labels == 0
    n_pos = int(np.sum(pos_mask))
    n_neg = int(np.sum(neg_mask))

    if strategy is ClassBalancingStrategy.NONE or n_pos == 0 or n_neg == 0:
        return features, labels, base_weights.astype(np.float64, copy=True)

    if strategy is ClassBalancingStrategy.CLASS_WEIGHTS:
        w_pos = n / (2.0 * n_pos)
        w_neg = n / (2.0 * n_neg)
        balanced = np.where(pos_mask, base_weights * w_pos, base_weights * w_neg)
        return features, labels, np.asarray(balanced, dtype=np.float64)

    # STRATIFIED_OVERSAMPLE: oversample the minority class up to majority count.
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(pos_mask)
    neg_idx = np.flatnonzero(neg_mask)
    if n_pos < n_neg:
        probs = base_weights[pos_idx]
        total = float(np.sum(probs))
        norm_probs = probs / total if total > 0.0 else None
        extra = rng.choice(pos_idx, size=n_neg - n_pos, replace=True, p=norm_probs)
        combined = np.concatenate([neg_idx, pos_idx, extra])
    elif n_neg < n_pos:
        probs = base_weights[neg_idx]
        total = float(np.sum(probs))
        norm_probs = probs / total if total > 0.0 else None
        extra = rng.choice(neg_idx, size=n_pos - n_neg, replace=True, p=norm_probs)
        combined = np.concatenate([pos_idx, neg_idx, extra])
    else:
        combined = np.arange(n)

    rng.shuffle(combined)
    return features[combined], labels[combined], base_weights[combined].astype(np.float64)


class _AdamW:
    def __init__(self, shapes: list[tuple[int, ...]], lr: float, weight_decay: float) -> None:
        self.lr = lr
        self.wd = weight_decay
        self.m = [np.zeros(s, dtype=np.float64) for s in shapes]
        self.v = [np.zeros(s, dtype=np.float64) for s in shapes]
        self.t = 0

    def step(
        self,
        params: list[Float64Array],
        grads: list[Float64Array],
        decay_mask: list[bool],
    ) -> None:
        self.t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - beta1**self.t
        bc2 = 1.0 - beta2**self.t
        for i, (p, g, decay) in enumerate(zip(params, grads, decay_mask, strict=True)):
            if decay and self.wd > 0.0:
                p *= 1.0 - self.lr * self.wd
            self.m[i] = beta1 * self.m[i] + (1.0 - beta1) * g
            self.v[i] = beta2 * self.v[i] + (1.0 - beta2) * (g * g)
            m_hat = self.m[i] / bc1
            v_hat = self.v[i] / bc2
            p -= self.lr * m_hat / (np.sqrt(v_hat) + eps)


@dataclass
class SquareMlpClassifier:
    """Encrypted-ready head: `Linear(input_dim, hidden_dim) -> x^2 -> Linear(hidden_dim, 1)`."""

    w1: Float64Array  # shape (hidden_dim, input_dim)
    b1: Float64Array  # shape (hidden_dim,)
    w2: Float64Array  # shape (hidden_dim,)
    b2: float

    @property
    def head_kind(self) -> HeadKind:
        return HeadKind.SQUARE_MLP

    @property
    def input_dim(self) -> int:
        return int(self.w1.shape[1])

    @property
    def hidden_dim(self) -> int:
        return int(self.w1.shape[0])

    def predict_logits(self, features: Float32Matrix | Float64Array) -> Float64Array:
        x = np.asarray(features, dtype=np.float64)
        hidden = x @ self.w1.T + self.b1
        sq = hidden * hidden
        return np.asarray(sq @ self.w2 + self.b2, dtype=np.float64)

    def layer_value_counts(self) -> list[int]:
        return [int(self.w1.size), int(self.w2.size)]

    def op_names(self) -> list[str]:
        return ["linear", "square", "linear"]

    def to_square_head(self) -> SquareHead:
        if self.input_dim != EMBEDDING_DIM or self.hidden_dim != HIDDEN_DIM:
            raise ValueError(
                f"Contract SquareHead requires {EMBEDDING_DIM}->{HIDDEN_DIM}->1, "
                f"got {self.input_dim}->{self.hidden_dim}->1"
            )
        return SquareHead(
            w1=tuple(tuple(float(v) for v in row) for row in self.w1),
            b1=tuple(float(v) for v in self.b1),
            w2=tuple(float(v) for v in self.w2),
            b2=float(self.b2),
        )

    def to_weights_dict(self) -> dict[str, Any]:
        """Compatible with `blindfold_mock_eml.head.SquareHead.from_json`."""
        return {
            "head_kind": self.head_kind.value,
            "w1": [[float(v) for v in row] for row in self.w1],
            "b1": [float(v) for v in self.b1],
            "w2": [float(v) for v in self.w2],
            "b2": float(self.b2),
        }

    def save_weights(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_weights_dict()), encoding="utf-8")

    @classmethod
    def from_weights_dict(cls, raw: dict[str, Any]) -> SquareMlpClassifier:
        w2_raw = raw["w2"][0] if raw["w2"] and isinstance(raw["w2"][0], list) else raw["w2"]
        b2_raw = raw["b2"][0] if isinstance(raw["b2"], list) else raw["b2"]
        return cls(
            w1=np.asarray(raw["w1"], dtype=np.float64),
            b1=np.asarray(raw["b1"], dtype=np.float64),
            w2=np.asarray(w2_raw, dtype=np.float64),
            b2=float(b2_raw),
        )

    @classmethod
    def load_weights(cls, path: Path) -> SquareMlpClassifier:
        return cls.from_weights_dict(json.loads(path.read_text(encoding="utf-8")))

    def to_torch_module(self) -> Any:
        import torch
        from torch import nn

        class _TorchSquareMlp(nn.Module):  # type: ignore[misc]
            def __init__(self, in_dim: int, hid_dim: int) -> None:
                super().__init__()
                self.hidden = nn.Linear(in_dim, hid_dim)
                self.score = nn.Linear(hid_dim, 1)

            def forward(self, features: torch.Tensor) -> torch.Tensor:
                h = self.hidden(features)
                return self.score(h * h)

        mod = _TorchSquareMlp(self.input_dim, self.hidden_dim)
        with torch.no_grad():
            mod.hidden.weight.copy_(torch.from_numpy(self.w1.astype(np.float32)))
            mod.hidden.bias.copy_(torch.from_numpy(self.b1.astype(np.float32)))
            mod.score.weight.copy_(torch.from_numpy(self.w2.astype(np.float32)).unsqueeze(0))
            mod.score.bias.copy_(torch.tensor([self.b2], dtype=torch.float32))
        return mod.eval()


@dataclass
class LinearClassifier:
    """Single linear layer `Linear(input_dim, 1)` compiler control."""

    w: Float64Array  # shape (input_dim,)
    b: float

    @property
    def head_kind(self) -> HeadKind:
        return HeadKind.LINEAR

    @property
    def input_dim(self) -> int:
        return int(self.w.shape[0])

    @property
    def hidden_dim(self) -> int | None:
        return None

    def predict_logits(self, features: Float32Matrix | Float64Array) -> Float64Array:
        return np.asarray(
            np.asarray(features, dtype=np.float64) @ self.w + self.b, dtype=np.float64
        )

    def layer_value_counts(self) -> list[int]:
        return [int(self.w.size)]

    def op_names(self) -> list[str]:
        return ["linear"]

    def to_weights_dict(self) -> dict[str, Any]:
        return {
            "head_kind": self.head_kind.value,
            "w": [float(v) for v in self.w],
            "b": float(self.b),
        }

    def to_torch_module(self) -> Any:
        import torch
        from torch import nn

        mod = nn.Linear(self.input_dim, 1)
        with torch.no_grad():
            mod.weight.copy_(torch.from_numpy(self.w.astype(np.float32)).unsqueeze(0))
            mod.bias.copy_(torch.tensor([self.b], dtype=torch.float32))
        return mod.eval()


@dataclass
class TwoLayerSquareMlpClassifier:
    """Experimental 2-hidden-layer square MLP: Linear -> x^2 -> Linear -> x^2 -> Linear."""

    w1: Float64Array
    b1: Float64Array
    w2: Float64Array
    b2: Float64Array
    w3: Float64Array
    b3: float

    @property
    def head_kind(self) -> HeadKind:
        return HeadKind.SQUARE_MLP_2LAYER

    @property
    def input_dim(self) -> int:
        return int(self.w1.shape[1])

    @property
    def hidden_dim(self) -> int:
        return int(self.w1.shape[0])

    def predict_logits(self, features: Float32Matrix | Float64Array) -> Float64Array:
        x = np.asarray(features, dtype=np.float64)
        h1 = x @ self.w1.T + self.b1
        a1 = h1 * h1
        h2 = a1 @ self.w2.T + self.b2
        a2 = h2 * h2
        return np.asarray(a2 @ self.w3 + self.b3, dtype=np.float64)

    def layer_value_counts(self) -> list[int]:
        return [int(self.w1.size), int(self.w2.size), int(self.w3.size)]

    def op_names(self) -> list[str]:
        return ["linear", "square", "linear", "square", "linear"]

    def to_weights_dict(self) -> dict[str, Any]:
        return {
            "head_kind": self.head_kind.value,
            "w1": [[float(v) for v in row] for row in self.w1],
            "b1": [float(v) for v in self.b1],
            "w2": [[float(v) for v in row] for row in self.w2],
            "b2": [float(v) for v in self.b2],
            "w3": [float(v) for v in self.w3],
            "b3": float(self.b3),
        }

    def to_torch_module(self) -> Any:
        import torch
        from torch import nn

        class _TorchTwoLayerSquareMlp(nn.Module):  # type: ignore[misc]
            def __init__(self, in_dim: int, h1: int, h2: int) -> None:
                super().__init__()
                self.l1 = nn.Linear(in_dim, h1)
                self.l2 = nn.Linear(h1, h2)
                self.out = nn.Linear(h2, 1)

            def forward(self, features: torch.Tensor) -> torch.Tensor:
                a1 = self.l1(features)
                a1 = a1 * a1
                a2 = self.l2(a1)
                a2 = a2 * a2
                return self.out(a2)

        mod = _TorchTwoLayerSquareMlp(self.input_dim, int(self.w1.shape[0]), int(self.w2.shape[0]))
        with torch.no_grad():
            mod.l1.weight.copy_(torch.from_numpy(self.w1.astype(np.float32)))
            mod.l1.bias.copy_(torch.from_numpy(self.b1.astype(np.float32)))
            mod.l2.weight.copy_(torch.from_numpy(self.w2.astype(np.float32)))
            mod.l2.bias.copy_(torch.from_numpy(self.b2.astype(np.float32)))
            mod.out.weight.copy_(torch.from_numpy(self.w3.astype(np.float32)).unsqueeze(0))
            mod.out.bias.copy_(torch.tensor([self.b3], dtype=torch.float32))
        return mod.eval()


@dataclass(frozen=True)
class _DecisionStump:
    feature_idx: int
    threshold: float
    left_value: float
    right_value: float


@dataclass
class PlaintextGbtBaseline:
    """Plaintext-only gradient-boosted decision stumps comparator.

    Cannot compile to Belfort eML (`head_kind.is_shippable is False`). Never ship as scorer.
    """

    in_dim: int
    base_score: float
    learning_rate: float
    stumps: list[_DecisionStump]

    @property
    def head_kind(self) -> HeadKind:
        return HeadKind.PLAINTEXT_GBT

    @property
    def input_dim(self) -> int:
        return self.in_dim

    @property
    def hidden_dim(self) -> int | None:
        return None

    def predict_logits(self, features: Float32Matrix | Float64Array) -> Float64Array:
        x = np.asarray(features, dtype=np.float64)
        logits = np.full(x.shape[0], self.base_score, dtype=np.float64)
        for stump in self.stumps:
            go_left = x[:, stump.feature_idx] <= stump.threshold
            logits += self.learning_rate * np.where(go_left, stump.left_value, stump.right_value)
        return logits

    def layer_value_counts(self) -> list[int]:
        return []

    def op_names(self) -> list[str]:
        return ["tree_split"]

    def to_weights_dict(self) -> dict[str, Any]:
        raise NonShippableModelError(
            "Gradient-boosted trees are a plaintext baseline only and cannot compile to eML."
        )


def _train_square_mlp(
    features: Float32Matrix,
    labels: Int64Array,
    weights: Float64Array,
    params: TrainHyperparams,
) -> SquareMlpClassifier:
    rng = np.random.default_rng(params.seed)
    n, dim = features.shape
    hid = params.hidden_dim
    normalizer = math.sqrt(dim)
    x_scaled = features.astype(np.float64) * normalizer
    y = labels.astype(np.float64)

    w1 = rng.normal(0.0, 1.0 / math.sqrt(dim), size=(hid, dim))
    b1 = np.zeros(hid, dtype=np.float64)
    w2 = rng.normal(0.0, 1.0 / math.sqrt(hid), size=(hid,))
    b2 = np.zeros(1, dtype=np.float64)

    opt = _AdamW(
        [w1.shape, b1.shape, w2.shape, b2.shape],
        lr=params.learning_rate,
        weight_decay=params.weight_decay,
    )
    decay_mask = [True, False, True, False]

    for _ in range(params.epochs):
        order = rng.permutation(n)
        for start in range(0, n, params.batch_size):
            batch = order[start : start + params.batch_size]
            xb = x_scaled[batch]
            yb = y[batch]
            wb = weights[batch]
            w_sum = max(float(np.sum(wb)), 1e-12)

            h = xb @ w1.T + b1
            a = h * h
            logits = a @ w2 + b2[0]
            probs = _sigmoid(logits)
            d_logits = ((probs - yb) * wb) / w_sum

            g_w2 = d_logits @ a
            g_b2 = np.array([float(np.sum(d_logits))], dtype=np.float64)
            d_a = np.outer(d_logits, w2)
            d_h = d_a * (2.0 * h)
            g_w1 = d_h.T @ xb
            g_b1 = np.sum(d_h, axis=0)

            opt.step([w1, b1, w2, b2], [g_w1, g_b1, g_w2, g_b2], decay_mask)

    # Fold normalizer back into w1 so inference takes raw normalized embeddings.
    return SquareMlpClassifier(w1=w1 * normalizer, b1=b1, w2=w2, b2=float(b2[0]))


def _train_linear(
    features: Float32Matrix,
    labels: Int64Array,
    weights: Float64Array,
    params: TrainHyperparams,
) -> LinearClassifier:
    rng = np.random.default_rng(params.seed)
    n, dim = features.shape
    x = features.astype(np.float64)
    y = labels.astype(np.float64)

    w = np.zeros(dim, dtype=np.float64)
    b = np.zeros(1, dtype=np.float64)
    opt = _AdamW(
        [w.shape, b.shape], lr=params.learning_rate * 4.0, weight_decay=params.weight_decay
    )

    for _ in range(params.epochs * 2):
        order = rng.permutation(n)
        for start in range(0, n, params.batch_size):
            batch = order[start : start + params.batch_size]
            xb = x[batch]
            yb = y[batch]
            wb = weights[batch]
            w_sum = max(float(np.sum(wb)), 1e-12)

            logits = xb @ w + b[0]
            d_logits = ((_sigmoid(logits) - yb) * wb) / w_sum
            g_w = d_logits @ xb
            g_b = np.array([float(np.sum(d_logits))], dtype=np.float64)
            opt.step([w, b], [g_w, g_b], [True, False])

    return LinearClassifier(w=w, b=float(b[0]))


def _train_two_layer_square_mlp(
    features: Float32Matrix,
    labels: Int64Array,
    weights: Float64Array,
    params: TrainHyperparams,
) -> TwoLayerSquareMlpClassifier:
    rng = np.random.default_rng(params.seed)
    n, dim = features.shape
    h1_dim, h2_dim = params.hidden_dim, params.hidden_dim_2
    normalizer = math.sqrt(dim)
    x_scaled = features.astype(np.float64) * normalizer
    y = labels.astype(np.float64)

    w1 = rng.normal(0.0, 0.5 / math.sqrt(dim), size=(h1_dim, dim))
    b1 = np.zeros(h1_dim, dtype=np.float64)
    w2 = rng.normal(0.0, 0.5 / math.sqrt(h1_dim), size=(h2_dim, h1_dim))
    b2 = np.zeros(h2_dim, dtype=np.float64)
    w3 = rng.normal(0.0, 1.0 / math.sqrt(h2_dim), size=(h2_dim,))
    b3 = np.zeros(1, dtype=np.float64)

    opt = _AdamW(
        [w1.shape, b1.shape, w2.shape, b2.shape, w3.shape, b3.shape],
        lr=params.learning_rate * 0.5,
        weight_decay=params.weight_decay,
    )
    decay_mask = [True, False, True, False, True, False]

    for _ in range(params.epochs):
        order = rng.permutation(n)
        for start in range(0, n, params.batch_size):
            batch = order[start : start + params.batch_size]
            xb = x_scaled[batch]
            yb = y[batch]
            wb = weights[batch]
            w_sum = max(float(np.sum(wb)), 1e-12)

            z1 = xb @ w1.T + b1
            a1 = z1 * z1
            z2 = a1 @ w2.T + b2
            a2 = z2 * z2
            logits = a2 @ w3 + b3[0]
            d_logits = ((_sigmoid(logits) - yb) * wb) / w_sum

            g_w3 = d_logits @ a2
            g_b3 = np.array([float(np.sum(d_logits))], dtype=np.float64)
            d_z2 = np.outer(d_logits, w3) * (2.0 * z2)
            g_w2 = d_z2.T @ a1
            g_b2 = np.sum(d_z2, axis=0)
            d_z1 = (d_z2 @ w2) * (2.0 * z1)
            g_w1 = d_z1.T @ xb
            g_b1 = np.sum(d_z1, axis=0)

            opt.step([w1, b1, w2, b2, w3, b3], [g_w1, g_b1, g_w2, g_b2, g_w3, g_b3], decay_mask)

    return TwoLayerSquareMlpClassifier(
        w1=w1 * normalizer, b1=b1, w2=w2, b2=b2, w3=w3, b3=float(b3[0])
    )


def _train_plaintext_gbt(
    features: Float32Matrix,
    labels: Int64Array,
    weights: Float64Array,
    params: TrainHyperparams,
) -> PlaintextGbtBaseline:
    x = features.astype(np.float64)
    y = labels.astype(np.float64)
    w = weights.astype(np.float64)
    rng = np.random.default_rng(params.seed)
    n, dim = x.shape

    pos_rate = float(np.clip(np.sum(w * y) / max(float(np.sum(w)), 1e-12), 1e-5, 1.0 - 1e-5))
    base_score = math.log(pos_rate / (1.0 - pos_rate))
    logits = np.full(n, base_score, dtype=np.float64)
    stumps: list[_DecisionStump] = []
    candidate_dims = min(dim, 64)

    for _ in range(params.gbt_estimators):
        probs = _sigmoid(logits)
        grad = (probs - y) * w
        hess = np.maximum(probs * (1.0 - probs) * w, 1e-6)

        best_gain = -1.0
        best_stump = _DecisionStump(0, 0.0, 0.0, 0.0)
        dims = rng.choice(dim, size=candidate_dims, replace=False)

        total_g = float(np.sum(grad))
        total_h = float(np.sum(hess))
        reg = 1.0

        for d in dims:
            col = x[:, int(d)]
            thresh = float(np.median(col))
            left = col <= thresh
            g_l = float(np.sum(grad[left]))
            h_l = float(np.sum(hess[left]))
            g_r = total_g - g_l
            h_r = total_h - h_l
            gain = (g_l * g_l) / (h_l + reg) + (g_r * g_r) / (h_r + reg)
            if gain > best_gain:
                best_gain = gain
                best_stump = _DecisionStump(
                    feature_idx=int(d),
                    threshold=thresh,
                    left_value=-g_l / (h_l + reg),
                    right_value=-g_r / (h_r + reg),
                )

        stumps.append(best_stump)
        go_left = x[:, best_stump.feature_idx] <= best_stump.threshold
        logits += params.gbt_learning_rate * np.where(
            go_left, best_stump.left_value, best_stump.right_value
        )

    return PlaintextGbtBaseline(
        in_dim=dim,
        base_score=base_score,
        learning_rate=params.gbt_learning_rate,
        stumps=stumps,
    )


def train_head(
    head_kind: HeadKind,
    features: Float32Matrix,
    labels: Int64Array,
    *,
    sample_weights: Float64Array | None = None,
    balancing: ClassBalancingStrategy = ClassBalancingStrategy.CLASS_WEIGHTS,
    hyperparams: TrainHyperparams | None = None,
) -> ScorerModel:
    """Train a classifier head with configured class balancing."""
    params = hyperparams or TrainHyperparams()
    base_w = (
        np.ones(len(labels), dtype=np.float64)
        if sample_weights is None
        else np.asarray(sample_weights, dtype=np.float64)
    )
    x_bal, y_bal, w_bal = apply_class_balancing(
        features, labels, base_w, balancing, seed=params.seed
    )

    if head_kind is HeadKind.SQUARE_MLP:
        return _train_square_mlp(x_bal, y_bal, w_bal, params)
    if head_kind is HeadKind.LINEAR:
        return _train_linear(x_bal, y_bal, w_bal, params)
    if head_kind is HeadKind.SQUARE_MLP_2LAYER:
        return _train_two_layer_square_mlp(x_bal, y_bal, w_bal, params)
    if head_kind is HeadKind.PLAINTEXT_GBT:
        return _train_plaintext_gbt(x_bal, y_bal, w_bal, params)
    raise ValueError(f"Unsupported head kind: {head_kind}")
