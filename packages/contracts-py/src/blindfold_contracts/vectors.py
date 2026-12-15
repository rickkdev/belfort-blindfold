"""Fixed mock-v1 test vectors shared with the TypeScript package.

Regenerate: `uv run python -m blindfold_contracts.vectors contracts/test-vectors/mock-v1.json`
"""

import json
import sys
from pathlib import Path
from typing import Any

from . import mock_ciphertext as mc
from .model_spec import EMBEDDING_DIM


def build() -> dict[str, Any]:
    seed = bytes(range(32))
    cases = []
    inputs: list[tuple[str, mc.Kind, list[float]]] = [
        ("small_input", mc.Kind.INPUT, [0.0, -1.5, 3.25, 1e-300]),
        ("embedding_384", mc.Kind.INPUT, [(i - 192) / 1000.0 for i in range(EMBEDDING_DIM)]),
        ("output_logit", mc.Kind.OUTPUT, [-2.718281828459045]),
    ]
    for index, (name, kind, values) in enumerate(inputs):
        nonce = bytes([index]) * mc.NONCE_BYTES
        blob = mc.encrypt(seed, values, kind=kind, nonce=nonce)
        cases.append(
            {
                "name": name,
                "kind": int(kind),
                "nonce_hex": nonce.hex(),
                "values": values,
                "ciphertext_b64": mc.to_b64(blob),
            }
        )
    return {
        "format": "mock-v1",
        "seed_hex": seed.hex(),
        "fingerprint_hex": mc.fingerprint(seed).hex(),
        "evaluation_key_b64": mc.evaluation_key_b64(seed),
        "cases": cases,
    }


def render() -> str:
    return json.dumps(build(), indent=2) + "\n"


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(render())
