import json
from pathlib import Path

import pytest
from blindfold_contracts import mock_ciphertext as mc
from blindfold_contracts import vectors

VECTORS_PATH = Path(__file__).parents[3] / "contracts" / "test-vectors" / "mock-v1.json"


def test_round_trip() -> None:
    seed = mc.generate_seed()
    values = [0.1 * i for i in range(384)]
    blob = mc.encrypt(seed, values)
    assert len(blob) == 3144
    assert mc.decrypt(seed, blob, expected_kind=mc.Kind.INPUT) == tuple(values)


def test_ciphertext_hides_plaintext_bytes() -> None:
    seed = mc.generate_seed()
    a, b = mc.encrypt(seed, [1.0] * 8), mc.encrypt(seed, [1.0] * 8)
    assert a != b  # fresh nonce per ciphertext


def test_wrong_key_rejected() -> None:
    blob = mc.encrypt(mc.generate_seed(), [1.0])
    with pytest.raises(mc.MockCiphertextError, match="fingerprint"):
        mc.decrypt(mc.generate_seed(), blob)


def test_tamper_rejected() -> None:
    seed = mc.generate_seed()
    blob = bytearray(mc.encrypt(seed, [1.0, 2.0]))
    blob[45] ^= 1
    with pytest.raises(mc.MockCiphertextError, match="tag"):
        mc.decrypt(seed, bytes(blob))


def test_kind_and_length_checked() -> None:
    seed = mc.generate_seed()
    out = mc.encrypt(seed, [1.0], kind=mc.Kind.OUTPUT)
    with pytest.raises(mc.MockCiphertextError, match="kind"):
        mc.decrypt(seed, out, expected_kind=mc.Kind.INPUT)
    with pytest.raises(mc.MockCiphertextError, match="length"):
        mc.decrypt(seed, out[:-1])


def test_vectors_file_is_current() -> None:
    assert VECTORS_PATH.read_text() == vectors.render()


def test_vectors_decrypt() -> None:
    data = json.loads(VECTORS_PATH.read_text())
    seed = bytes.fromhex(data["seed_hex"])
    for case in data["cases"]:
        values = mc.decrypt(seed, mc.from_b64(case["ciphertext_b64"]))
        assert list(values) == case["values"]


@pytest.mark.parametrize("value", ["not base64!", "ключ"])
def test_bad_base64_raises_codec_error(value: str) -> None:
    with pytest.raises(mc.MockCiphertextError, match="base64"):
        mc.seed_from_evaluation_key(value)
    with pytest.raises(mc.MockCiphertextError, match="base64"):
        mc.from_b64(value)
