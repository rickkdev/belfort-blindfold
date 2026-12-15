"""The chosen architecture (docs/classifier-eval.md). Mirrors `info.x-blindfold-model`."""

EMBEDDER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EMBEDDER_LICENSE = "Apache-2.0"
EMBEDDING_DIM = 384
EMBEDDER_MAX_TOKENS = 256
EMBEDDER_VERSION = f"all-MiniLM-L6-v2@{EMBEDDER_REVISION}"

HEAD_ARCHITECTURE = "square_mlp"
HIDDEN_DIM = 32
HEAD_OUTPUT = "logit"
"""Encrypted head: Linear(384, 32) -> x^2 -> Linear(32, 1), raw logit. Sigmoid runs client side."""

DEFAULT_MODEL_VERSION = "square384@0.1.0"
