import type { components } from "./generated/openapi.js";

export type ErrorCode = components["schemas"]["ErrorCode"];

export const HTTP_STATUS = {
  invalid_request: 400,
  unauthorized: 401,
  forbidden: 403,
  not_found: 404,
  conflict: 409,
  payload_too_large: 413,
  unsupported_media_type: 415,
  invalid_ciphertext: 422,
  model_version_mismatch: 409,
  key_set_not_ready: 409,
  consent_required: 422,
  rate_limited: 429,
  quota_exceeded: 429,
  scorer_unavailable: 503,
  internal_error: 500,
} as const satisfies Record<ErrorCode, number>;

export const ERROR_CODES = Object.keys(HTTP_STATUS) as ErrorCode[];
