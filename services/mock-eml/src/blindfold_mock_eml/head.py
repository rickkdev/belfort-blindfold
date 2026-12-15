"""Plaintext reference of the encrypted head: Linear(384, 32) -> x^2 -> Linear(32, 1)."""

import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from blindfold_contracts.model_spec import EMBEDDING_DIM, HIDDEN_DIM


@dataclass(frozen=True)
class SquareHead:
    w1: tuple[tuple[float, ...], ...]  # [HIDDEN_DIM][EMBEDDING_DIM], torch nn.Linear layout
    b1: tuple[float, ...]
    w2: tuple[float, ...]
    b2: float

    def __post_init__(self) -> None:
        if len(self.w1) != HIDDEN_DIM or any(len(row) != EMBEDDING_DIM for row in self.w1):
            raise ValueError(f"w1 must be {HIDDEN_DIM}x{EMBEDDING_DIM}")
        if len(self.b1) != HIDDEN_DIM or len(self.w2) != HIDDEN_DIM:
            raise ValueError(f"b1 and w2 must have {HIDDEN_DIM} values")

    def logit(self, features: Sequence[float]) -> float:
        if len(features) != EMBEDDING_DIM:
            raise ValueError(f"expected {EMBEDDING_DIM} features, got {len(features)}")
        total = self.b2
        for row, bias, out_weight in zip(self.w1, self.b1, self.w2, strict=True):
            hidden = bias + sum(w * x for w, x in zip(row, features, strict=True))
            total += out_weight * hidden * hidden
        return total

    @classmethod
    def seeded(cls, seed: int = 0) -> "SquareHead":
        """Random placeholder weights. No trained weights live in this repo."""
        rng = random.Random(seed)
        scale1 = EMBEDDING_DIM**-0.5
        w1 = tuple(
            tuple(rng.gauss(0.0, scale1) for _ in range(EMBEDDING_DIM)) for _ in range(HIDDEN_DIM)
        )
        b1 = tuple(rng.gauss(0.0, 0.1) for _ in range(HIDDEN_DIM))
        w2 = tuple(rng.gauss(0.0, HIDDEN_DIM**-0.5) for _ in range(HIDDEN_DIM))
        return cls(w1=w1, b1=b1, w2=w2, b2=0.0)

    @classmethod
    def from_json(cls, path: Path) -> "SquareHead":
        """Load `{"w1": [[...]], "b1": [...], "w2": [...], "b2": float}` (w2 may be [[...]])."""
        raw = json.loads(path.read_text())
        w2 = raw["w2"][0] if raw["w2"] and isinstance(raw["w2"][0], list) else raw["w2"]
        b2 = raw["b2"][0] if isinstance(raw["b2"], list) else raw["b2"]
        return cls(
            w1=tuple(tuple(float(v) for v in row) for row in raw["w1"]),
            b1=tuple(float(v) for v in raw["b1"]),
            w2=tuple(float(v) for v in w2),
            b2=float(b2),
        )
