"""Optional fixed seeded orthogonal projection for client-side dimensionality reduction.

The default `square384@0.1.0` head uses the full 384-dim MiniLM embedding without
projection (see docs/classifier-eval.md). Callers targeting a narrower encrypted head
(e.g. 128 or 64 dims) can attach an `OrthogonalProjector` to `BlindfoldClient`.
"""

import hashlib
import math
import struct
from collections.abc import Sequence

from blindfold_contracts.model_spec import EMBEDDING_DIM

_DOMAIN = b"blindfold-orthogonal-projection-v1"
_TWO_PI = 2.0 * math.pi
_U64_SCALE = float(1 << 53)


def _deterministic_gaussians(count: int, seed: int) -> list[float]:
    """Cross-language deterministic N(0, 1) draws via SHA-256 counter + Box-Muller."""
    seed_bytes = struct.pack(">Q", seed & 0xFFFFFFFFFFFFFFFF)
    out: list[float] = []
    counter = 0
    while len(out) < count:
        digest = hashlib.sha256(_DOMAIN + seed_bytes + struct.pack(">I", counter)).digest()
        counter += 1
        # Extract two 53-bit uniform values in (0, 1] per 16-byte half (4 floats per block).
        for offset in (0, 16):
            if len(out) >= count:
                break
            a, b = struct.unpack(">QQ", digest[offset : offset + 16])
            u1 = ((a >> 11) + 1.0) / (_U64_SCALE + 1.0)
            u2 = (b >> 11) / _U64_SCALE
            radius = math.sqrt(-2.0 * math.log(u1))
            theta = _TWO_PI * u2
            out.append(radius * math.cos(theta))
            if len(out) < count:
                out.append(radius * math.sin(theta))
    return out


def _orthonormalize_rows(rows: list[list[float]]) -> list[tuple[float, ...]]:
    """Modified Gram-Schmidt over rows so P @ P^T == I."""
    basis: list[list[float]] = []
    for row in rows:
        vec = list(row)
        for prev in basis:
            dot = sum(v * p for v, p in zip(vec, prev, strict=True))
            vec = [v - dot * p for v, p in zip(vec, prev, strict=True)]
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            raise ValueError("Degenerate projection matrix row during orthonormalization")
        basis.append([v / norm for v in vec])
    return [tuple(r) for r in basis]


class OrthogonalProjector:
    """Fixed linear projection `y = P @ x` with orthonormal rows (`P @ P^T = I`)."""

    def __init__(self, matrix: Sequence[Sequence[float]]) -> None:
        if not matrix:
            raise ValueError("Projection matrix must have at least one row")
        input_dim = len(matrix[0])
        if input_dim == 0:
            raise ValueError("Projection matrix must have at least one column")
        rows: list[tuple[float, ...]] = []
        for row in matrix:
            if len(row) != input_dim:
                raise ValueError("Projection matrix rows must all have the same length")
            rows.append(tuple(float(v) for v in row))
        self._rows: tuple[tuple[float, ...], ...] = tuple(rows)
        self.input_dim = input_dim
        self.output_dim = len(rows)

    @classmethod
    def seeded(
        cls,
        output_dim: int,
        *,
        input_dim: int = EMBEDDING_DIM,
        seed: int = 0,
    ) -> "OrthogonalProjector":
        """Build a fixed deterministic orthogonal projector from `(input_dim, output_dim, seed)`."""
        if not 0 < output_dim <= input_dim:
            raise ValueError(f"output_dim must be in 1..{input_dim}, got {output_dim}")
        draws = _deterministic_gaussians(output_dim * input_dim, seed)
        raw_rows = [draws[i * input_dim : (i + 1) * input_dim] for i in range(output_dim)]
        return cls(_orthonormalize_rows(raw_rows))

    @property
    def matrix(self) -> tuple[tuple[float, ...], ...]:
        return self._rows

    def project(self, vector: Sequence[float]) -> list[float]:
        if len(vector) != self.input_dim:
            raise ValueError(f"Expected {self.input_dim}-dim vector, got {len(vector)}")
        return [sum(w * float(x) for w, x in zip(row, vector, strict=True)) for row in self._rows]
