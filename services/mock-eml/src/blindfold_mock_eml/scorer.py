"""In-process mock of an eML deploy serving the encrypted head."""

import random
import threading

from blindfold_contracts import mock_ciphertext as mc
from blindfold_contracts.model_spec import DEFAULT_MODEL_VERSION, EMBEDDING_DIM

from .head import SquareHead


class UnknownKeySetError(KeyError):
    pass


class MockEmlScorer:
    """Holds registered mock keys and evaluates `mock-v1` ciphertexts.

    `noise_std` adds Gaussian noise to the logit to stand in for CKKS approximation error.
    """

    def __init__(
        self,
        head: SquareHead | None = None,
        model_version: str = DEFAULT_MODEL_VERSION,
        noise_std: float = 0.0,
        rng_seed: int | None = None,
    ) -> None:
        self.head = head or SquareHead.seeded()
        self.model_version = model_version
        self.noise_std = noise_std
        self._rng = random.Random(rng_seed)
        self._keys: dict[str, bytes] = {}
        self._lock = threading.Lock()

    def register_key_set(self, key_set_id: str, evaluation_key_b64: str) -> None:
        seed = mc.seed_from_evaluation_key(evaluation_key_b64)
        with self._lock:
            self._keys[key_set_id] = seed

    def release_key_set(self, key_set_id: str) -> None:
        with self._lock:
            self._keys.pop(key_set_id, None)

    def has_key_set(self, key_set_id: str) -> bool:
        return key_set_id in self._keys

    def infer(self, key_set_id: str, ciphertext: bytes) -> bytes:
        try:
            seed = self._keys[key_set_id]
        except KeyError as exc:
            raise UnknownKeySetError(key_set_id) from exc
        values = mc.decrypt(seed, ciphertext, expected_kind=mc.Kind.INPUT)
        if len(values) != EMBEDDING_DIM:
            raise mc.MockCiphertextError(f"expected {EMBEDDING_DIM} values, got {len(values)}")
        logit = self.head.logit(values)
        if self.noise_std:
            logit += self._rng.gauss(0.0, self.noise_std)
        return mc.encrypt(seed, [logit], kind=mc.Kind.OUTPUT)
