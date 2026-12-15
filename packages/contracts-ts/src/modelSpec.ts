/** The chosen architecture (docs/classifier-eval.md). Mirrors `info.x-blindfold-model`. */
export const EMBEDDER_NAME = "sentence-transformers/all-MiniLM-L6-v2";
export const EMBEDDER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41";
export const EMBEDDER_LICENSE = "Apache-2.0";
export const EMBEDDING_DIM = 384;
export const EMBEDDER_MAX_TOKENS = 256;
export const EMBEDDER_VERSION = `all-MiniLM-L6-v2@${EMBEDDER_REVISION}`;

/** Encrypted head: Linear(384, 32) -> x^2 -> Linear(32, 1), raw logit. */
export const HEAD_ARCHITECTURE = "square_mlp";
export const HIDDEN_DIM = 32;
export const HEAD_OUTPUT = "logit";

export const DEFAULT_MODEL_VERSION = "square384@0.1.0";

/** Sigmoid and thresholding run client side, after decryption. */
export function sigmoid(logit: number): number {
  return 1 / (1 + Math.exp(-logit));
}
