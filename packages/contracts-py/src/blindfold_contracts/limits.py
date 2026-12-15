"""Payload limits. Mirrors `info.x-blindfold-limits` in contracts/openapi.yaml."""

MAX_CIPHERTEXT_BYTES = 8 * 1024 * 1024
MAX_CIPHERTEXT_BASE64_CHARS = 4 * ((MAX_CIPHERTEXT_BYTES + 2) // 3)
MAX_SCORE_REQUEST_BYTES = 12 * 1024 * 1024
MAX_REPORT_MESSAGE_CHARS = 65_536
MAX_REPORT_REQUEST_BYTES = 384 * 1024
MAX_DEFAULT_REQUEST_BYTES = 64 * 1024
REPORTS_PAGE_SIZE_MAX = 100

ALL_LIMITS: dict[str, int] = {
    "max_ciphertext_bytes": MAX_CIPHERTEXT_BYTES,
    "max_ciphertext_base64_chars": MAX_CIPHERTEXT_BASE64_CHARS,
    "max_score_request_bytes": MAX_SCORE_REQUEST_BYTES,
    "max_report_message_chars": MAX_REPORT_MESSAGE_CHARS,
    "max_report_request_bytes": MAX_REPORT_REQUEST_BYTES,
    "max_default_request_bytes": MAX_DEFAULT_REQUEST_BYTES,
    "reports_page_size_max": REPORTS_PAGE_SIZE_MAX,
}
