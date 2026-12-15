"""Local on-device text embedding (pinned to all-MiniLM-L6-v2, Apache-2.0)."""

import math
import re
import unicodedata
from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

from blindfold_contracts import limits, model_spec

from .errors import EmbedderNotInstalledError

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Normalize text for embedding: cap length, NFKC normalize, collapse whitespace."""
    capped = text[: limits.MAX_REPORT_MESSAGE_CHARS]
    return _WHITESPACE_RE.sub(" ", unicodedata.normalize("NFKC", capped)).strip()


def l2_normalize(values: Sequence[float]) -> list[float]:
    """L2-normalize a vector; leaves a zero vector unchanged."""
    norm = math.sqrt(sum(v * v for v in values))
    if norm == 0.0:
        return [0.0 for _ in values]
    return [float(v) / norm for v in values]


@runtime_checkable
class Embedder(Protocol):
    """Interface for local on-device message embedders."""

    @property
    def name(self) -> str: ...

    @property
    def revision(self) -> str: ...

    @property
    def license(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    @property
    def max_tokens(self) -> int: ...

    @property
    def version(self) -> str: ...

    def embed(self, text: str) -> list[float]: ...


class SentenceTransformersEmbedder:
    """On-device MiniLM embedder pinned to the contract's exact model revision.

    Model: sentence-transformers/all-MiniLM-L6-v2 (~22M params)
    Revision: 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
    License: Apache-2.0

    Requires the optional `local-embedder` extra:
        pip install "blindfold-sdk[local-embedder]"
    """

    name: str = model_spec.EMBEDDER_NAME
    revision: str = model_spec.EMBEDDER_REVISION
    license: str = model_spec.EMBEDDER_LICENSE
    dimensions: int = model_spec.EMBEDDING_DIM
    max_tokens: int = model_spec.EMBEDDER_MAX_TOKENS
    version: str = model_spec.EMBEDDER_VERSION

    def __init__(
        self,
        *,
        device: str | None = "cpu",
        cache_folder: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        self._device = device
        self._cache_folder = cache_folder
        self._local_files_only = local_files_only
        self._model: Any | None = None

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise EmbedderNotInstalledError(
                "Local MiniLM embedding requires sentence-transformers. "
                'Install with: pip install "blindfold-sdk[local-embedder]" '
                "or pass a custom Embedder to BlindfoldClient(embedder=...)."
            ) from exc
        model: Any = SentenceTransformer(
            self.name,
            revision=self.revision,
            device=self._device,
            cache_folder=self._cache_folder,
            local_files_only=self._local_files_only,
        )
        model.max_seq_length = self.max_tokens
        self._model = model
        return model

    def embed(self, text: str) -> list[float]:
        model = self._load()
        cleaned = normalize_text(text)
        raw = model.encode(cleaned, normalize_embeddings=True, show_progress_bar=False)
        vec = [float(x) for x in raw.tolist()]
        if len(vec) != self.dimensions:
            raise ValueError(f"Expected {self.dimensions}-dim embedding, got {len(vec)}")
        return vec


class CallableEmbedder:
    """Adapter turning any `text -> Sequence[float]` function into an Embedder."""

    def __init__(
        self,
        fn: Callable[[str], Sequence[float]],
        *,
        dimensions: int = model_spec.EMBEDDING_DIM,
        normalize: bool = True,
        name: str = model_spec.EMBEDDER_NAME,
        revision: str = model_spec.EMBEDDER_REVISION,
        license: str = model_spec.EMBEDDER_LICENSE,
        max_tokens: int = model_spec.EMBEDDER_MAX_TOKENS,
        version: str = model_spec.EMBEDDER_VERSION,
    ) -> None:
        self._fn = fn
        self._normalize = normalize
        self.name = name
        self.revision = revision
        self.license = license
        self.dimensions = dimensions
        self.max_tokens = max_tokens
        self.version = version

    def embed(self, text: str) -> list[float]:
        values = [float(x) for x in self._fn(text)]
        if len(values) != self.dimensions:
            raise ValueError(f"Expected {self.dimensions}-dim embedding, got {len(values)}")
        return l2_normalize(values) if self._normalize else values
