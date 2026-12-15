"""Ciphertext backend abstraction and the dev-only `mock-v1` implementation."""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from blindfold_contracts import limits
from blindfold_contracts import mock_ciphertext as mc
from blindfold_contracts.models import CiphertextEncoding

from .errors import CipherError


@runtime_checkable
class CipherBackend(Protocol):
    """Encrypts embeddings for `/v1/score` and decrypts returned logits."""

    @property
    def encoding(self) -> CiphertextEncoding: ...

    def generate_seed(self) -> bytes: ...

    def evaluation_key_b64(self, seed: bytes) -> str: ...

    def fingerprint_hex(self, seed: bytes) -> str: ...

    def encrypt_embedding(self, seed: bytes, values: Sequence[float]) -> str: ...

    def decrypt_logit(self, seed: bytes, ciphertext_b64: str) -> float: ...


class MockV1Cipher:
    """Dev-only `mock-v1` codec (contracts/mock-ciphertext.md).

    NOT real encryption: the mock scorer holds the same seed to unmask inputs.
    Never send real user data through `mock-v1`.
    """

    encoding: CiphertextEncoding = CiphertextEncoding.MOCK_V1

    def generate_seed(self) -> bytes:
        return mc.generate_seed()

    def evaluation_key_b64(self, seed: bytes) -> str:
        try:
            return mc.evaluation_key_b64(seed)
        except mc.MockCiphertextError as exc:
            raise CipherError(str(exc)) from exc

    def fingerprint_hex(self, seed: bytes) -> str:
        try:
            return mc.fingerprint(seed).hex()
        except mc.MockCiphertextError as exc:
            raise CipherError(str(exc)) from exc

    def encrypt_embedding(self, seed: bytes, values: Sequence[float]) -> str:
        try:
            blob = mc.encrypt(seed, values, kind=mc.Kind.INPUT)
        except mc.MockCiphertextError as exc:
            raise CipherError(str(exc)) from exc
        if len(blob) > limits.MAX_CIPHERTEXT_BYTES:
            raise CipherError(
                f"Ciphertext exceeds {limits.MAX_CIPHERTEXT_BYTES} bytes ({len(blob)})"
            )
        encoded = mc.to_b64(blob)
        if len(encoded) > limits.MAX_CIPHERTEXT_BASE64_CHARS:
            raise CipherError(
                f"Base64 ciphertext exceeds {limits.MAX_CIPHERTEXT_BASE64_CHARS} chars"
            )
        return encoded

    def decrypt_logit(self, seed: bytes, ciphertext_b64: str) -> float:
        try:
            blob = mc.from_b64(ciphertext_b64)
            values = mc.decrypt(seed, blob, expected_kind=mc.Kind.OUTPUT)
        except mc.MockCiphertextError as exc:
            raise CipherError(str(exc)) from exc
        if len(values) != 1:
            raise CipherError(f"Expected 1 decrypted logit, got {len(values)}")
        return float(values[0])
