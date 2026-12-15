"""Frozen embedder interface pinned to the SDK's MiniLM spec + disk cache."""

from __future__ import annotations

import hashlib
import itertools
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
from blindfold_contracts import model_spec
from numpy.typing import NDArray

Float32Matrix = NDArray[np.float32]
_TOKEN_RE = re.compile(r"[a-z0-9]+")
HASH_STUB_EMBEDDER_VERSION = "hash-stub/v1"


class Embedder(Protocol):
    """Frozen text embedder producing L2-normalized 384-dim float32 vectors."""

    @property
    def embedder_version(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    def encode(self, texts: Sequence[str]) -> Float32Matrix: ...


def verify_embedder_contract(embedder: Embedder, *, allow_test_stub: bool = False) -> None:
    """Ensure the embedder matches the pinned contract in `blindfold_contracts.model_spec`."""
    if embedder.dimensions != model_spec.EMBEDDING_DIM:
        raise ValueError(
            f"Embedder dimension mismatch: expected {model_spec.EMBEDDING_DIM}, "
            f"got {embedder.dimensions}"
        )
    if allow_test_stub and getattr(embedder, "is_test_stub", False):
        return
    if embedder.embedder_version != model_spec.EMBEDDER_VERSION:
        raise ValueError(
            f"Embedder version mismatch: expected {model_spec.EMBEDDER_VERSION}, "
            f"got {embedder.embedder_version}"
        )


class MiniLmEmbedder:
    """Real frozen `sentence-transformers/all-MiniLM-L6-v2` embedder (Apache-2.0).

    Lazy-imports `sentence_transformers` so CI and lightweight environments do not need PyTorch.
    """

    def __init__(self, *, batch_size: int = 128, device: str = "cpu") -> None:
        self._batch_size = batch_size
        self._device = device
        self._model: object | None = None

    @property
    def embedder_version(self) -> str:
        return model_spec.EMBEDDER_VERSION

    @property
    def dimensions(self) -> int:
        return model_spec.EMBEDDING_DIM

    def _load(self) -> object:
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

            model = SentenceTransformer(
                model_spec.EMBEDDER_NAME,
                revision=model_spec.EMBEDDER_REVISION,
                device=self._device,
                trust_remote_code=False,
            )
            if (
                model.max_seq_length != model_spec.EMBEDDER_MAX_TOKENS
                or model.get_sentence_embedding_dimension() != model_spec.EMBEDDING_DIM
            ):
                raise RuntimeError("Loaded embedder does not match pinned contract spec.")
            self._model = model
        return self._model

    def encode(self, texts: Sequence[str]) -> Float32Matrix:
        if not texts:
            return np.zeros((0, self.dimensions), dtype=np.float32)
        model = self._load()
        encoded = model.encode(  # type: ignore[attr-defined]
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(encoded, dtype=np.float32)


class DeterministicHashEmbedder:
    """Fast, deterministic 384-dim L2-normalized feature-hashing embedder for offline/CI tests.

    NOT for production scoring; mimics the exact shape, dtype, normalization, and version tag
    of the frozen MiniLM contract so the full training and shadow pipeline runs without downloads.
    """

    is_test_stub: bool = True

    def __init__(self, *, embedder_version: str = HASH_STUB_EMBEDDER_VERSION) -> None:
        self._embedder_version = embedder_version

    @property
    def embedder_version(self) -> str:
        return self._embedder_version

    @property
    def dimensions(self) -> int:
        return model_spec.EMBEDDING_DIM

    def encode(self, texts: Sequence[str]) -> Float32Matrix:
        dim = self.dimensions
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = _TOKEN_RE.findall(text.casefold())
            if not tokens:
                out[row_idx, 0] = 1.0
                continue
            features = list(tokens)
            features.extend(f"{a}_{b}" for a, b in itertools.pairwise(tokens))
            vec = np.zeros(dim, dtype=np.float64)
            for feat in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "big") % dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[bucket] += sign
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                vec /= norm
            else:
                vec[0] = 1.0
            out[row_idx] = vec.astype(np.float32)
        return out


class CachedEmbedder:
    """Wraps any `Embedder` with an atomic `.npy` disk cache keyed by version + texts."""

    def __init__(self, inner: Embedder, cache_dir: Path) -> None:
        self._inner = inner
        self._cache_dir = cache_dir
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def embedder_version(self) -> str:
        return self._inner.embedder_version

    @property
    def dimensions(self) -> int:
        return self._inner.dimensions

    @property
    def is_test_stub(self) -> bool:
        return bool(getattr(self._inner, "is_test_stub", False))

    def encode(self, texts: Sequence[str]) -> Float32Matrix:
        if not texts:
            return np.zeros((0, self.dimensions), dtype=np.float32)
        inner_id = f"{type(self._inner).__module__}.{type(self._inner).__qualname__}"
        digest = hashlib.sha256(f"{inner_id}\0{self.embedder_version}\0".encode())
        for value in texts:
            digest.update(value.encode("utf-8") + b"\0")
        target = self._cache_dir / f"embeddings-{digest.hexdigest()}.npy"
        if target.exists():
            return np.asarray(np.load(target, allow_pickle=False), dtype=np.float32)
        vectors = self._inner.encode(texts)
        with tempfile.NamedTemporaryFile(
            dir=self._cache_dir, prefix=f".{target.name}.", suffix=".part", delete=False
        ) as tmp:
            tmp_path = Path(tmp.name)
            try:
                np.save(tmp, vectors, allow_pickle=False)
                tmp.flush()
                tmp_path.replace(target)
            finally:
                tmp_path.unlink(missing_ok=True)
        return vectors
