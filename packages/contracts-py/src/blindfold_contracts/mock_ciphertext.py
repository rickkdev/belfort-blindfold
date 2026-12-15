"""The `mock-v1` ciphertext codec (contracts/mock-ciphertext.md). NOT encryption."""

import base64
import hashlib
import hmac
import os
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum

MAGIC = b"BBM1"
SEED_BYTES = 32
FINGERPRINT_BYTES = 16
NONCE_BYTES = 16
TAG_BYTES = 32
HEADER_BYTES = 4 + 1 + 1 + 2 + FINGERPRINT_BYTES + NONCE_BYTES
_FINGERPRINT_DOMAIN = b"blindfold-mock-v1/fingerprint"


class Kind(IntEnum):
    INPUT = 1
    OUTPUT = 2


class MockCiphertextError(ValueError):
    """Malformed, tampered, or wrong-key ciphertext."""


@dataclass(frozen=True)
class Envelope:
    kind: Kind
    fingerprint: bytes
    nonce: bytes
    values: tuple[float, ...]


def generate_seed() -> bytes:
    return os.urandom(SEED_BYTES)


def fingerprint(seed: bytes) -> bytes:
    _check_seed(seed)
    return hashlib.sha256(_FINGERPRINT_DOMAIN + seed).digest()[:FINGERPRINT_BYTES]


def evaluation_key_b64(seed: bytes) -> str:
    """The `mock_evaluation_key` a client registers with POST /v1/key-sets."""
    _check_seed(seed)
    return base64.b64encode(seed).decode("ascii")


def seed_from_evaluation_key(value: str) -> bytes:
    try:
        seed = base64.b64decode(value, validate=True)
    except ValueError as exc:  # binascii.Error, or non-ASCII text
        raise MockCiphertextError("mock_evaluation_key is not valid base64") from exc
    _check_seed(seed)
    return seed


def encrypt(
    seed: bytes, values: Sequence[float], kind: Kind = Kind.INPUT, nonce: bytes | None = None
) -> bytes:
    _check_seed(seed)
    if not 0 < len(values) <= 0xFFFF:
        raise MockCiphertextError("value count must be 1..65535")
    nonce = os.urandom(NONCE_BYTES) if nonce is None else nonce
    if len(nonce) != NONCE_BYTES:
        raise MockCiphertextError("nonce must be 16 bytes")
    header = MAGIC + struct.pack(">BBH", kind, 0, len(values)) + fingerprint(seed) + nonce
    plain = struct.pack(f">{len(values)}d", *values)
    body = header + _xor(plain, _keystream(seed, nonce, len(plain)))
    return body + hmac.new(seed, body, hashlib.sha256).digest()


def decrypt(seed: bytes, blob: bytes, expected_kind: Kind | None = None) -> tuple[float, ...]:
    return open_envelope(seed, blob, expected_kind).values


def open_envelope(seed: bytes, blob: bytes, expected_kind: Kind | None = None) -> Envelope:
    _check_seed(seed)
    if len(blob) < HEADER_BYTES + TAG_BYTES or blob[:4] != MAGIC:
        raise MockCiphertextError("not a mock-v1 ciphertext")
    kind_byte, _reserved, count = struct.unpack(">BBH", blob[4:8])
    try:
        kind = Kind(kind_byte)
    except ValueError as exc:
        raise MockCiphertextError(f"unknown kind {kind_byte}") from exc
    if expected_kind is not None and kind != expected_kind:
        raise MockCiphertextError(f"expected kind {expected_kind.name}, got {kind.name}")
    if len(blob) != HEADER_BYTES + 8 * count + TAG_BYTES:
        raise MockCiphertextError("length does not match value count")
    fp = blob[8:24]
    if not hmac.compare_digest(fp, fingerprint(seed)):
        raise MockCiphertextError("key fingerprint does not match")
    body, tag = blob[:-TAG_BYTES], blob[-TAG_BYTES:]
    if not hmac.compare_digest(tag, hmac.new(seed, body, hashlib.sha256).digest()):
        raise MockCiphertextError("tag check failed")
    nonce = blob[24:40]
    masked = body[HEADER_BYTES:]
    values = struct.unpack(f">{count}d", _xor(masked, _keystream(seed, nonce, len(masked))))
    return Envelope(kind=kind, fingerprint=fp, nonce=nonce, values=values)


def peek_fingerprint(blob: bytes) -> bytes:
    if len(blob) < HEADER_BYTES or blob[:4] != MAGIC:
        raise MockCiphertextError("not a mock-v1 ciphertext")
    return blob[8:24]


def to_b64(blob: bytes) -> str:
    return base64.b64encode(blob).decode("ascii")


def from_b64(value: str) -> bytes:
    try:
        return base64.b64decode(value, validate=True)
    except ValueError as exc:  # binascii.Error, or non-ASCII text
        raise MockCiphertextError("ciphertext is not valid base64") from exc


def _check_seed(seed: bytes) -> None:
    if len(seed) != SEED_BYTES:
        raise MockCiphertextError("secret seed must be 32 bytes")


def _keystream(seed: bytes, nonce: bytes, length: int) -> bytes:
    blocks = (length + 31) // 32
    stream = b"".join(
        hashlib.sha256(seed + nonce + struct.pack(">I", i)).digest() for i in range(blocks)
    )
    return stream[:length]


def _xor(a: bytes, b: bytes) -> bytes:
    return (int.from_bytes(a, "big") ^ int.from_bytes(b, "big")).to_bytes(len(a), "big")
