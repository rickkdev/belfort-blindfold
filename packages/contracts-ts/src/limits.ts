/** Payload limits. Mirrors `info.x-blindfold-limits` in contracts/openapi.yaml. */
export const MAX_CIPHERTEXT_BYTES = 8 * 1024 * 1024;
export const MAX_CIPHERTEXT_BASE64_CHARS = 4 * Math.ceil(MAX_CIPHERTEXT_BYTES / 3);
export const MAX_SCORE_REQUEST_BYTES = 12 * 1024 * 1024;
export const MAX_REPORT_MESSAGE_CHARS = 65_536;
export const MAX_REPORT_REQUEST_BYTES = 384 * 1024;
export const MAX_DEFAULT_REQUEST_BYTES = 64 * 1024;
export const REPORTS_PAGE_SIZE_MAX = 100;

export const ALL_LIMITS = {
  max_ciphertext_bytes: MAX_CIPHERTEXT_BYTES,
  max_ciphertext_base64_chars: MAX_CIPHERTEXT_BASE64_CHARS,
  max_score_request_bytes: MAX_SCORE_REQUEST_BYTES,
  max_report_message_chars: MAX_REPORT_MESSAGE_CHARS,
  max_report_request_bytes: MAX_REPORT_REQUEST_BYTES,
  max_default_request_bytes: MAX_DEFAULT_REQUEST_BYTES,
  reports_page_size_max: REPORTS_PAGE_SIZE_MAX,
} as const;
