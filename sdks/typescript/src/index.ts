/** TypeScript client SDK for the Blindfold encrypted spam and phishing scoring API. */
export {
  DEFAULT_MODEL_VERSION,
  EMBEDDER_LICENSE,
  EMBEDDER_MAX_TOKENS,
  EMBEDDER_NAME,
  EMBEDDER_REVISION,
  EMBEDDER_VERSION,
  EMBEDDING_DIM,
  type CiphertextEncoding,
  type ErrorCode,
  type Health,
  type KeySet,
  type ModelInfo,
  type ModelList,
  type ReportAccepted,
  type ReportLabel,
} from "@belfort-blindfold/contracts";

export { MockV1Cipher, type CipherBackend } from "./cipher.js";
export {
  BlindfoldClient,
  hashReporterId,
  sigmoid,
  type BlindfoldClientOptions,
  type ReportOptions,
  type ScoreOptions,
  type ScoreResult,
} from "./client.js";
export {
  CallableEmbedder,
  TransformersJsEmbedder,
  l2Normalize,
  normalizeText,
  type CallableEmbedderOptions,
  type Embedder,
  type TransformersJsEmbedderOptions,
} from "./embedder.js";
export {
  ApiError,
  BlindfoldError,
  CipherError,
  ConsentRequiredError,
  EmbedderNotInstalledError,
  ModelVersionMismatchError,
  type ApiErrorInit,
  type ModelVersionMismatchInit,
} from "./errors.js";
export { FileKeyStore, MemoryKeyStore, type KeyStore, type StoredKeyMaterial } from "./keystore.js";
export { OrthogonalProjector, type SeededProjectorOptions } from "./projection.js";
