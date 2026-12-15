"""Data ingestion, normalization, deduplication, and provenance tracking.

Supports:
- Consented `/v1/reports` plaintext records with per-tenant opt-in (default OFF)
- UCI SMS Spam Collection (CC BY 4.0)
- SpamAssassin public corpus (public test corpus; original senders retain copyright)
- Phishing Email Dataset (LGPL-3.0 HF mirror pinned at 34085a032c123ca237f314a01a67909cdea35e34)
- PhishTank phishing URL/text feed (PhishTank Terms of Use)
- Operator honeypot inboxes (JSONL, mbox, or .eml directories)
"""

from __future__ import annotations

import csv
import hashlib
import json
import mailbox
import re
import tarfile
import unicodedata
import zipfile
from collections import defaultdict
from collections.abc import Callable, Sequence
from email import policy
from email.parser import BytesParser
from html.parser import HTMLParser
from pathlib import Path
from typing import Literal

import numpy as np
from blindfold_contracts.models import ReportLabel

from .types import (
    SourceCleaningCounts,
    SourceProvenance,
    TenantPoolConfig,
    TenantReportRecord,
    TrainingSample,
)

MAX_TEXT_CHARS = 65_536
_NORMALIZE_SPACE = re.compile(r"\s+")
_PLACEHOLDER = re.compile(r"^(?:empty|none|nan|null|n/a|no text|not available)?[\s.]*$", re.I)

SOURCE_REGISTRY: dict[str, SourceProvenance] = {
    "uci_sms": SourceProvenance(
        source_id="uci_sms",
        name="UCI SMS Spam Collection",
        license="CC BY 4.0",
        url="https://archive.ics.uci.edu/dataset/228/sms+spam+collection",
        commercial_notes="SMS corpus; reported separately and not an email proxy.",
    ),
    "spamassassin": SourceProvenance(
        source_id="spamassassin",
        name="SpamAssassin Public Corpus",
        license="Public test corpus (original senders retain copyright; no redistribution)",
        url="https://spamassassin.apache.org/old/publiccorpus/readme.html",
        commercial_notes="Verify commercial rights before using in a hosted service.",
    ),
    "phishing_email": SourceProvenance(
        source_id="phishing_email",
        name="Phishing Email Dataset (HF mirror)",
        license="LGPL-3.0",
        url="https://huggingface.co/datasets/zefang-liu/phishing-email-dataset/tree/34085a032c123ca237f314a01a67909cdea35e34",
        commercial_notes="Pinned revision; card does not independently establish message rights.",
    ),
    "phishtank": SourceProvenance(
        source_id="phishtank",
        name="PhishTank Verified Phishing Feed",
        license="PhishTank Terms of Use (OpenDNS / Cisco)",
        url="https://phishtank.org/developer_info.php",
        commercial_notes=(
            "Phishing URLs and submission text; check Terms of Use for redistribution."
        ),
    ),
    "honeypot": SourceProvenance(
        source_id="honeypot",
        name="Operator Honeypot Inboxes",
        license="Operator-owned internal capture",
        url=None,
        commercial_notes="Unsolicited mail sent to operator trap addresses.",
    ),
    "tenant_reports": SourceProvenance(
        source_id="tenant_reports",
        name="Consented Tenant Reports (/v1/reports)",
        license="Consented end-user reports (per-tenant pooled training opt-in)",
        url=None,
        commercial_notes="Requires explicit user consent=true and tenant pooled-training opt-in.",
    ),
}


class _VisibleHTML(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ignored: list[str] = []
        self.chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "body" and "head" in self.ignored:
            self.ignored.clear()
        elif tag in {"script", "style", "head"}:
            self.ignored.append(tag)
        elif tag in {"br", "p", "div", "td", "li", "tr", "hr"}:
            self.chunks.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if self.ignored and self.ignored[-1] == tag:
            self.ignored.pop()
        elif tag in {"p", "div", "td", "li", "tr", "a", "span"}:
            self.chunks.append(" ")

    def handle_data(self, data: str) -> None:
        if not self.ignored:
            self.chunks.append(data)


def visible_html(text: str) -> str:
    parser = _VisibleHTML()
    parser.feed(text)
    parser.close()
    return "".join(parser.chunks)


def extract_email_body(raw: bytes) -> str:
    """Extract preferred plaintext body, falling back to stripped HTML."""
    message = BytesParser(policy=policy.default).parsebytes(raw)
    body = message.get_body(preferencelist=("plain", "html"))
    if body is None:
        return ""
    try:
        text = str(body.get_content(errors="replace"))
    except (LookupError, ValueError):
        payload = body.get_payload(decode=True)
        raw_bytes = payload if isinstance(payload, bytes) else b""
        text = raw_bytes.decode("utf-8", errors="replace")
    if body.get_content_type() == "text/plain" and not text.strip():
        html = message.get_body(preferencelist=("html",))
        if html is not None:
            try:
                html_text = str(html.get_content(errors="replace"))
            except (LookupError, ValueError):
                payload = html.get_payload(decode=True)
                raw_bytes = payload if isinstance(payload, bytes) else b""
                html_text = raw_bytes.decode("utf-8", errors="replace")
            return visible_html(html_text)
    return visible_html(text) if body.get_content_type() == "text/html" else text


def normalize_text(text: str) -> tuple[str, bool, bool]:
    """Normalize text matching docs/classifier-eval.md.

    Returns `(normalized, was_capped, is_blank)`.
    """
    was_capped = len(text) > MAX_TEXT_CHARS
    cleaned = _NORMALIZE_SPACE.sub(
        " ", unicodedata.normalize("NFKC", text[:MAX_TEXT_CHARS])
    ).strip()
    is_blank = bool(_PLACEHOLDER.fullmatch(cleaned))
    return cleaned, was_capped, is_blank


def normalized_text_hash(normalized: str) -> str:
    """SHA-256 hex digest over case-folded normalized text."""
    return hashlib.sha256(normalized.casefold().encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _label_from_report(label: ReportLabel) -> Literal[0, 1]:
    return 0 if label is ReportLabel.NOT_SPAM else 1


def ingest_tenant_reports(
    reports: Sequence[TenantReportRecord],
    pool_config: TenantPoolConfig | None = None,
) -> tuple[list[TrainingSample], SourceCleaningCounts, SourceProvenance]:
    """Ingest consented `/v1/reports` records respecting per-tenant opt-in (default OFF)."""
    policy_cfg = pool_config or TenantPoolConfig()
    counts = SourceCleaningCounts()
    samples: list[TrainingSample] = []

    for rec in reports:
        counts.raw += 1
        if not rec.consent:
            counts.consent_missing += 1
            continue
        if not policy_cfg.is_opted_in(rec.tenant_id):
            counts.tenant_opted_out += 1
            continue
        text, capped, blank = normalize_text(rec.message)
        if capped:
            counts.character_capped += 1
        if blank:
            counts.blank += 1
            continue
        samples.append(
            TrainingSample(
                text=text,
                text_hash=normalized_text_hash(text),
                label=_label_from_report(rec.label),
                raw_label=rec.label.value,
                source="tenant_reports",
                tenant_id=rec.tenant_id,
                reporter_id_hash=rec.reporter_id_hash,
                reported_at=rec.reported_at,
            )
        )

    prov = SOURCE_REGISTRY["tenant_reports"].model_copy(update={"record_count": len(samples)})
    return samples, counts, prov


def load_reports_jsonl(path: Path) -> list[TenantReportRecord]:
    """Load `TenantReportRecord` objects from a JSONL file."""
    records: list[TenantReportRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        records.append(TenantReportRecord.model_validate_json(stripped))
    return records


def load_uci_sms(path: Path) -> tuple[list[TrainingSample], SourceProvenance]:
    """Load UCI SMS Spam Collection from either its .zip archive or TSV file."""
    digest = file_sha256(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            lines = archive.read("SMSSpamCollection").decode("utf-8", errors="replace").splitlines()
    else:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()

    samples: list[TrainingSample] = []
    for line in lines:
        if not line.strip():
            continue
        raw_label, text = line.split("\t", 1)
        label: Literal[0, 1] = 0 if raw_label.strip().lower() == "ham" else 1
        cleaned, _, blank = normalize_text(text)
        if blank:
            continue
        samples.append(
            TrainingSample(
                text=cleaned,
                text_hash=normalized_text_hash(cleaned),
                label=label,
                raw_label=raw_label.strip().lower(),
                source="uci_sms",
            )
        )
    prov = SOURCE_REGISTRY["uci_sms"].model_copy(
        update={"sha256": digest, "record_count": len(samples)}
    )
    return samples, prov


def load_spamassassin_archive(
    path: Path, label: Literal[0, 1]
) -> tuple[list[TrainingSample], SourceProvenance]:
    """Load one SpamAssassin .tar.bz2 archive."""
    digest = file_sha256(path)
    samples: list[TrainingSample] = []
    raw_label = "spam" if label == 1 else "ham"
    with tarfile.open(path) as archive:
        for member in sorted(archive.getmembers(), key=lambda m: m.name):
            name = member.name.rsplit("/", 1)[-1]
            if member.isfile() and re.match(r"^\d+\.[0-9a-f]{32}$", name):
                extracted = archive.extractfile(member)
                if extracted is None:
                    continue
                body = extract_email_body(extracted.read())
                cleaned, _, blank = normalize_text(body)
                if blank:
                    continue
                samples.append(
                    TrainingSample(
                        text=cleaned,
                        text_hash=normalized_text_hash(cleaned),
                        label=label,
                        raw_label=raw_label,
                        source="spamassassin",
                    )
                )
    prov = SOURCE_REGISTRY["spamassassin"].model_copy(
        update={"sha256": digest, "record_count": len(samples)}
    )
    return samples, prov


def load_phishing_email_csv(path: Path) -> tuple[list[TrainingSample], SourceProvenance]:
    """Load Phishing Email Dataset CSV (`Email Type`, `Email Text`)."""
    digest = file_sha256(path)
    csv.field_size_limit(32 * 1024 * 1024)
    samples: list[TrainingSample] = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            raw_type = (row.get("Email Type") or "").strip()
            if raw_type not in {"Safe Email", "Phishing Email"}:
                continue
            label: Literal[0, 1] = 0 if raw_type == "Safe Email" else 1
            cleaned, _, blank = normalize_text(row.get("Email Text") or "")
            if blank:
                continue
            samples.append(
                TrainingSample(
                    text=cleaned,
                    text_hash=normalized_text_hash(cleaned),
                    label=label,
                    raw_label="phishing" if label == 1 else "not_spam",
                    source="phishing_email",
                )
            )
    prov = SOURCE_REGISTRY["phishing_email"].model_copy(
        update={"sha256": digest, "record_count": len(samples)}
    )
    return samples, prov


def load_phishtank(path: Path) -> tuple[list[TrainingSample], SourceProvenance]:
    """Load PhishTank verified phishing feed (CSV or JSON).

    Extracts phishing URLs and optional target/description text as positive samples.
    """
    digest = file_sha256(path)
    rows: list[dict[str, str]]
    if path.suffix.lower() == ".json":
        parsed = json.loads(path.read_text(encoding="utf-8"))
        rows = [
            {str(k): "" if v is None else str(v) for k, v in item.items()}
            for item in parsed
            if isinstance(item, dict)
        ]
    else:
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = [{k: v or "" for k, v in row.items()} for row in csv.DictReader(f)]

    samples: list[TrainingSample] = []
    for row in rows:
        verified = row.get("verified", "yes").strip().lower()
        if verified not in {"yes", "true", "1", ""}:
            continue
        url = row.get("url", "").strip()
        target = row.get("target", "").strip()
        text_extra = row.get("text", "").strip()
        parts = [p for p in (text_extra, f"target: {target}" if target else "", url) if p]
        if not parts:
            continue
        cleaned, _, blank = normalize_text(" ".join(parts))
        if blank:
            continue
        samples.append(
            TrainingSample(
                text=cleaned,
                text_hash=normalized_text_hash(cleaned),
                label=1,
                raw_label="phishing",
                source="phishtank",
            )
        )
    prov = SOURCE_REGISTRY["phishtank"].model_copy(
        update={"sha256": digest, "record_count": len(samples)}
    )
    return samples, prov


def load_honeypot_inbox(path: Path) -> tuple[list[TrainingSample], SourceProvenance]:
    """Load honeypot inbox captures from a JSONL file, mbox file, or directory of .eml files."""
    samples: list[TrainingSample] = []
    digest: str | None = None

    if path.is_dir():
        dir_hash = hashlib.sha256()
        for eml_file in sorted(path.glob("*.eml")):
            raw = eml_file.read_bytes()
            dir_hash.update(eml_file.name.encode("utf-8") + b"\0" + raw)
            cleaned, _, blank = normalize_text(extract_email_body(raw))
            if blank:
                continue
            samples.append(
                TrainingSample(
                    text=cleaned,
                    text_hash=normalized_text_hash(cleaned),
                    label=1,
                    raw_label="spam",
                    source="honeypot",
                )
            )
        digest = dir_hash.hexdigest()
    elif path.suffix.lower() == ".jsonl":
        digest = file_sha256(path)
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            cleaned, _, blank = normalize_text(str(item.get("text", "")))
            if blank:
                continue
            raw_lbl = str(item.get("label", "spam")).lower()
            label: Literal[0, 1] = 0 if raw_lbl in {"0", "ham", "not_spam"} else 1
            samples.append(
                TrainingSample(
                    text=cleaned,
                    text_hash=normalized_text_hash(cleaned),
                    label=label,
                    raw_label=raw_lbl,
                    source="honeypot",
                )
            )
    else:
        digest = file_sha256(path)
        box = mailbox.mbox(str(path))
        try:
            for msg in box:
                cleaned, _, blank = normalize_text(extract_email_body(msg.as_bytes()))
                if blank:
                    continue
                samples.append(
                    TrainingSample(
                        text=cleaned,
                        text_hash=normalized_text_hash(cleaned),
                        label=1,
                        raw_label="spam",
                        source="honeypot",
                    )
                )
        finally:
            box.close()

    prov = SOURCE_REGISTRY["honeypot"].model_copy(
        update={"sha256": digest, "record_count": len(samples)}
    )
    return samples, prov


def deduplicate_samples(
    samples: Sequence[TrainingSample],
    key_fn: Callable[[TrainingSample], str] | None = None,
) -> tuple[list[TrainingSample], dict[str, SourceCleaningCounts]]:
    """Deduplicate samples globally by normalized text hash (or custom token key).

    - Consistent-label duplicate groups retain one copy (keeping max weight).
    - Conflicting-label duplicate groups are discarded completely.
    """
    groups: dict[str, list[TrainingSample]] = defaultdict(list)
    counts: dict[str, SourceCleaningCounts] = defaultdict(SourceCleaningCounts)

    for sample in samples:
        counts[sample.source].raw += 1
        key = key_fn(sample) if key_fn is not None else sample.text_hash
        groups[key].append(sample)

    retained: list[TrainingSample] = []
    for key in sorted(groups):
        group = groups[key]
        labels = {row.label for row in group}
        if len(labels) > 1:
            for row in group:
                counts[row.source].conflicting += 1
            continue
        best = max(group, key=lambda r: r.weight)
        retained.append(best)
        for row in group:
            if row is not best:
                counts[row.source].duplicate += 1

    return retained, dict(sorted(counts.items()))


def compute_data_snapshot_hash(
    samples: Sequence[TrainingSample],
    sources: Sequence[SourceProvenance] = (),
) -> str:
    """Deterministic SHA-256 over retained samples and source checksums."""
    digest = hashlib.sha256()
    for src in sorted(sources, key=lambda s: s.source_id):
        digest.update(f"src:{src.source_id}:{src.sha256 or ''}:{src.record_count}\n".encode())
    for row in sorted(samples, key=lambda r: (r.text_hash, r.source, r.label)):
        digest.update(f"{row.text_hash}:{row.label}:{row.source}:{row.weight:.6f}\n".encode())
    return digest.hexdigest()


def stratified_split(
    samples: Sequence[TrainingSample],
    *,
    seed: int = 2026,
    train_ratio: float = 0.6,
    calibration_ratio: float = 0.2,
) -> tuple[list[int], list[int], list[int]]:
    """Deterministic train/calibration/test split stratified by (source, label)."""
    if not (0.0 < train_ratio < 1.0 and 0.0 < calibration_ratio < 1.0):
        raise ValueError("train_ratio and calibration_ratio must be in (0, 1)")
    if train_ratio + calibration_ratio >= 1.0:
        raise ValueError("train_ratio + calibration_ratio must be < 1.0")

    by_stratum: dict[tuple[str, int], list[int]] = defaultdict(list)
    for idx, sample in enumerate(samples):
        by_stratum[(sample.source, sample.label)].append(idx)

    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    cal_idx: list[int] = []
    test_idx: list[int] = []

    for stratum in sorted(by_stratum):
        indices = list(by_stratum[stratum])
        rng.shuffle(indices)
        n = len(indices)
        if n < 3:
            train_idx.extend(indices)
            continue
        n_test = max(1, round(n * (1.0 - train_ratio - calibration_ratio)))
        n_cal = max(1, round(n * calibration_ratio))
        n_train = max(1, n - n_cal - n_test)
        while n_train + n_cal + n_test > n:
            if n_cal > 1:
                n_cal -= 1
            elif n_test > 1:
                n_test -= 1
            else:
                n_train -= 1
        train_idx.extend(indices[:n_train])
        cal_idx.extend(indices[n_train : n_train + n_cal])
        test_idx.extend(indices[n_train + n_cal :])

    return sorted(train_idx), sorted(cal_idx), sorted(test_idx)
