/** Shared Blindfold API contracts. Source of truth: contracts/openapi.yaml. */
import type { components, paths, webhooks } from "./generated/openapi.js";

export type { components, paths, webhooks };
type Schemas = components["schemas"];

export type ErrorBody = Schemas["ErrorBody"];
export type ApiError = Schemas["Error"];
export type Health = Schemas["Health"];
export type Tier = Schemas["Tier"];
export type SignupRequest = Schemas["SignupRequest"];
export type SignupResponse = Schemas["SignupResponse"];
export type ApiKey = Schemas["ApiKey"];
export type ApiKeyCreated = Schemas["ApiKeyCreated"];
export type ApiKeyList = Schemas["ApiKeyList"];
export type RotateKeyRequest = Schemas["RotateKeyRequest"];
export type RotateKeyResponse = Schemas["RotateKeyResponse"];
export type Usage = Schemas["Usage"];
export type UsageCounter = Schemas["UsageCounter"];
export type CiphertextEncoding = Schemas["CiphertextEncoding"];
export type EmbedderSpec = Schemas["EmbedderSpec"];
export type HeadSpec = Schemas["HeadSpec"];
export type ModelInfo = Schemas["ModelInfo"];
export type ModelList = Schemas["ModelList"];
export type ModelVersion = Schemas["ModelVersion"];
export type KeySetCreateRequest = Schemas["KeySetCreateRequest"];
export type KeySet = Schemas["KeySet"];
export type KeySetStatus = Schemas["KeySetStatus"];
export type ScoreRequest = Schemas["ScoreRequest"];
export type ScoreResponse = Schemas["ScoreResponse"];
export type ReportLabel = Schemas["ReportLabel"];
export type ReportRequest = Schemas["ReportRequest"];
export type ReportAccepted = Schemas["ReportAccepted"];
export type StoredReport = Schemas["StoredReport"];
export type ReportPage = Schemas["ReportPage"];
export type ReportWebhookEvent = Schemas["ReportWebhookEvent"];

export * from "./errors.js";
export * from "./limits.js";
export * from "./modelSpec.js";
export * as mockCiphertext from "./mockCiphertext.js";
