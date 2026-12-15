"""Client-side key generation and storage for Blindfold encryption seeds."""

import base64
import json
import os
import secrets
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol, runtime_checkable

from blindfold_contracts import mock_ciphertext as mc

from .errors import CipherError


@dataclass(frozen=True)
class StoredKeyMaterial:
    """Client secret seed and optional registered server key-set metadata."""

    seed: bytes
    key_set_id: str | None = None
    model_version: str | None = None
    expires_at: datetime | None = None


@runtime_checkable
class KeyStore(Protocol):
    """Storage backend for the client's secret seed and registered key set."""

    def load(self) -> StoredKeyMaterial | None: ...

    def save(self, material: StoredKeyMaterial) -> None: ...

    def clear(self) -> None: ...


class MemoryKeyStore:
    """In-memory key store (keys are lost when the process exits)."""

    def __init__(self, initial: StoredKeyMaterial | None = None) -> None:
        self._material = initial

    def load(self) -> StoredKeyMaterial | None:
        return self._material

    def save(self, material: StoredKeyMaterial) -> None:
        self._material = material

    def clear(self) -> None:
        self._material = None


class FileKeyStore:
    """JSON file key store written atomically with 0o600 permissions on POSIX."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> StoredKeyMaterial | None:
        if not self.path.exists():
            return None
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            seed = base64.b64decode(raw["seed_b64"], validate=True)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise CipherError(f"Failed to read key store at {self.path}: {exc}") from exc
        if len(seed) != mc.SEED_BYTES:
            raise CipherError(f"Invalid seed length in key store {self.path}")
        expires_raw = raw.get("expires_at")
        expires_at = datetime.fromisoformat(expires_raw) if isinstance(expires_raw, str) else None
        return StoredKeyMaterial(
            seed=seed,
            key_set_id=raw.get("key_set_id"),
            model_version=raw.get("model_version"),
            expires_at=expires_at,
        )

    def save(self, material: StoredKeyMaterial) -> None:
        if len(material.seed) != mc.SEED_BYTES:
            raise CipherError(f"Secret seed must be {mc.SEED_BYTES} bytes")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "seed_b64": base64.b64encode(material.seed).decode("ascii"),
            "key_set_id": material.key_set_id,
            "model_version": material.model_version,
            "expires_at": material.expires_at.isoformat() if material.expires_at else None,
        }
        tmp_path = self.path.with_name(
            f".{self.path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
        )
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
                handle.write("\n")
            os.chmod(tmp_path, 0o600)
            os.replace(tmp_path, self.path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)
