"""Python client SDK for the Blindfold encrypted spam and phishing scoring API."""

from blindfold_contracts import model_spec
from blindfold_contracts.errors import ErrorCode
from blindfold_contracts.models import (
    CiphertextEncoding,
    Health,
    KeySet,
    ModelInfo,
    ModelList,
    ReportAccepted,
    ReportLabel,
    ReportPage,
    SignupResponse,
)

from .cipher import CipherBackend, MockV1Cipher
from .client import BlindfoldClient, ScoreResult, hash_reporter_id, sigmoid
from .embedder import (
    CallableEmbedder,
    Embedder,
    SentenceTransformersEmbedder,
    l2_normalize,
    normalize_text,
)
from .errors import (
    ApiError,
    BlindfoldError,
    CipherError,
    ConsentRequiredError,
    EmbedderNotInstalledError,
    ModelVersionMismatchError,
)
from .keystore import FileKeyStore, KeyStore, MemoryKeyStore, StoredKeyMaterial
from .projection import OrthogonalProjector

__all__ = [
    "ApiError",
    "BlindfoldClient",
    "BlindfoldError",
    "CallableEmbedder",
    "CipherBackend",
    "CipherError",
    "CiphertextEncoding",
    "ConsentRequiredError",
    "Embedder",
    "EmbedderNotInstalledError",
    "ErrorCode",
    "FileKeyStore",
    "Health",
    "KeySet",
    "KeyStore",
    "MemoryKeyStore",
    "MockV1Cipher",
    "ModelInfo",
    "ModelList",
    "ModelVersionMismatchError",
    "OrthogonalProjector",
    "ReportAccepted",
    "ReportLabel",
    "ReportPage",
    "ScoreResult",
    "SentenceTransformersEmbedder",
    "SignupResponse",
    "StoredKeyMaterial",
    "hash_reporter_id",
    "l2_normalize",
    "model_spec",
    "normalize_text",
    "sigmoid",
]
