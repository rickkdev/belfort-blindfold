"""Tests for data ingestion, tenant opt-in, public datasets, deduplication, and poisoning."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

from blindfold_contracts import model_spec
from blindfold_contracts.models import ReportLabel
from blindfold_training.data import (
    compute_data_snapshot_hash,
    deduplicate_samples,
    ingest_tenant_reports,
    load_honeypot_inbox,
    load_phishing_email_csv,
    load_phishtank,
    load_spamassassin_archive,
    load_uci_sms,
    normalized_text_hash,
)
from blindfold_training.poisoning import (
    PoisoningDefenseConfig,
    ReporterTrustStore,
    apply_poisoning_defenses,
)
from blindfold_training.types import (
    PoisoningAlertKind,
    TenantPoolConfig,
    TenantReportRecord,
    TrainingSample,
)

_NOW = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _report(
    idx: int,
    *,
    tenant_id: str = "tn_00000000000000000000000001",
    message: str = "Urgent! Verify your bank password now.",
    label: ReportLabel = ReportLabel.PHISHING,
    consent: bool = True,
    reporter: str = "alice",
    offset_minutes: int = 0,
) -> TenantReportRecord:
    return TenantReportRecord(
        report_id=f"rp_{idx:026d}",
        tenant_id=tenant_id,
        message=message,
        label=label,
        consent=consent,
        reported_at=_NOW + timedelta(minutes=offset_minutes),
        received_at=_NOW + timedelta(minutes=offset_minutes),
        client_model_version=model_spec.DEFAULT_MODEL_VERSION,
        embedder_version=model_spec.EMBEDDER_VERSION,
        reporter_id_hash=_hash(reporter),
    )


def test_tenant_opt_in_default_off_and_consent_gating() -> None:
    t1 = "tn_00000000000000000000000001"
    t2 = "tn_00000000000000000000000002"
    reports = [
        _report(1, tenant_id=t1, message="Win a free prize!", label=ReportLabel.SPAM),
        _report(2, tenant_id=t2, message="Meeting at 3pm", label=ReportLabel.NOT_SPAM),
        _report(3, tenant_id=t1, message="No consent", consent=False),
    ]

    # Default policy: opt-in is OFF for all tenants.
    samples_default, counts_default, _ = ingest_tenant_reports(reports)
    assert samples_default == []
    assert counts_default.tenant_opted_out == 2
    assert counts_default.consent_missing == 1

    # Opt in t1 only.
    cfg = TenantPoolConfig(default_opt_in=False, tenant_opt_in={t1: True})
    samples, counts, prov = ingest_tenant_reports(reports, cfg)
    assert len(samples) == 1
    assert samples[0].tenant_id == t1
    assert samples[0].label == 1
    assert counts.tenant_opted_out == 1
    assert counts.consent_missing == 1
    assert prov.source_id == "tenant_reports"
    assert "opt-in" in prov.license.lower()

    # Omitted `consent` field must fail closed (default False).
    raw_without_consent = _report(4, tenant_id=t1, message="Omitted consent").model_dump(
        exclude={"consent"}
    )
    parsed = TenantReportRecord.model_validate(raw_without_consent)
    assert parsed.consent is False
    omitted_samples, omitted_counts, _ = ingest_tenant_reports([parsed], cfg)
    assert omitted_samples == []
    assert omitted_counts.consent_missing == 1


def test_public_dataset_loaders_and_provenance(tmp_path: Path) -> None:
    # 1. UCI SMS zip
    sms_zip = tmp_path / "sms.zip"
    with zipfile.ZipFile(sms_zip, "w") as zf:
        zf.writestr("SMSSpamCollection", "ham\tSee you at lunch\nspam\tFREE entry win cash now\n")
    sms_samples, sms_prov = load_uci_sms(sms_zip)
    assert len(sms_samples) == 2
    assert {s.label for s in sms_samples} == {0, 1}
    assert sms_prov.license == "CC BY 4.0"
    assert sms_prov.sha256 is not None

    # 2. SpamAssassin tar.bz2
    sa_tar = tmp_path / "20030228_spam.tar.bz2"
    raw_mail = (
        b"From: a@b.com\nSubject: Hi\nContent-Type: text/html\n\n"
        b"<html><body><p>Buy pills!</p></body></html>"
    )
    with tarfile.open(sa_tar, "w:bz2") as tf:
        info = tarfile.TarInfo(name="spam/00001." + "a" * 32)
        info.size = len(raw_mail)
        tf.addfile(info, io.BytesIO(raw_mail))
    sa_samples, sa_prov = load_spamassassin_archive(sa_tar, label=1)
    assert len(sa_samples) == 1
    assert "Buy pills!" in sa_samples[0].text
    assert "copyright" in sa_prov.license.lower()

    # 3. Phishing Email CSV
    phish_csv = tmp_path / "Phishing_Email.csv"
    phish_csv.write_text(
        (
            "Email Type,Email Text\n"
            "Safe Email,Quarterly report attached\n"
            "Phishing Email,Reset your account at http://evil.test\n"
        ),
        encoding="utf-8",
    )
    phish_samples, phish_prov = load_phishing_email_csv(phish_csv)
    assert len(phish_samples) == 2
    assert phish_prov.license == "LGPL-3.0"

    # 4. PhishTank JSON (filters unverified)
    pt_json = tmp_path / "phishtank.json"
    pt_json.write_text(
        json.dumps(
            [
                {"url": "http://login-bank.bad/verify", "target": "Bank", "verified": "yes"},
                {"url": "http://unverified.bad", "target": "Other", "verified": "no"},
            ]
        ),
        encoding="utf-8",
    )
    pt_samples, pt_prov = load_phishtank(pt_json)
    assert len(pt_samples) == 1
    assert pt_samples[0].label == 1
    assert "PhishTank" in pt_prov.license

    # 5. Honeypot .eml directory + .jsonl
    hp_dir = tmp_path / "honeypot_eml"
    hp_dir.mkdir()
    (hp_dir / "trap1.eml").write_bytes(b"From: spam@bad.test\n\nExclusive crypto offer!")
    hp_samples, hp_prov = load_honeypot_inbox(hp_dir)
    assert len(hp_samples) == 1
    assert hp_samples[0].source == "honeypot"
    assert hp_prov.sha256 is not None

    hp_jsonl = tmp_path / "honeypot.jsonl"
    hp_jsonl.write_text('{"text": "Cheap watches now", "label": "spam"}\n', encoding="utf-8")
    hp_j_samples, _ = load_honeypot_inbox(hp_jsonl)
    assert len(hp_j_samples) == 1


def test_deduplication_drops_conflicts_and_hashes_deterministically() -> None:
    h_dup = normalized_text_hash("free money now")
    h_conflict = normalized_text_hash("invoice attached")
    samples = [
        TrainingSample(
            text="free money now",
            text_hash=h_dup,
            label=1,
            raw_label="spam",
            source="uci_sms",
            weight=0.5,
        ),
        TrainingSample(
            text="free money now",
            text_hash=h_dup,
            label=1,
            raw_label="spam",
            source="honeypot",
            weight=0.9,
        ),
        TrainingSample(
            text="invoice attached",
            text_hash=h_conflict,
            label=0,
            raw_label="ham",
            source="spamassassin",
        ),
        TrainingSample(
            text="invoice attached",
            text_hash=h_conflict,
            label=1,
            raw_label="phishing",
            source="tenant_reports",
        ),
    ]
    retained, counts = deduplicate_samples(samples)
    assert len(retained) == 1
    assert retained[0].weight == 0.9
    assert counts["spamassassin"].conflicting == 1
    assert counts["tenant_reports"].conflicting == 1
    assert compute_data_snapshot_hash(retained) == compute_data_snapshot_hash(
        list(reversed(retained))
    )


def test_poisoning_defenses_trust_cap_and_label_flips() -> None:
    t1 = "tn_00000000000000000000000001"
    pool = TenantPoolConfig(tenant_opt_in={t1: True})
    trust = ReporterTrustStore(
        scores={
            _hash("trusted"): 0.9,
            _hash("untrusted"): 0.05,
            _hash("flooder"): 0.6,
            _hash("flipper"): 0.7,
        }
    )

    records = [
        # Trusted reporter: kept with weight 0.9
        _report(
            1,
            tenant_id=t1,
            message="Legit newsletter update",
            label=ReportLabel.NOT_SPAM,
            reporter="trusted",
        ),
        # Untrusted reporter (< min_trust_weight 0.1): dropped
        _report(
            2,
            tenant_id=t1,
            message="Low trust spam report",
            label=ReportLabel.SPAM,
            reporter="untrusted",
        ),
        # Flooder: submits 5 reports, cap is 2 -> 3 dropped
        *[
            _report(
                10 + i,
                tenant_id=t1,
                message=f"Flood message {i}",
                label=ReportLabel.SPAM,
                reporter="flooder",
                offset_minutes=i,
            )
            for i in range(5)
        ],
        # Single-reporter flip: submits both spam and not_spam for same text
        _report(
            20,
            tenant_id=t1,
            message="Ambiguous promo text",
            label=ReportLabel.SPAM,
            reporter="flipper",
        ),
        _report(
            21,
            tenant_id=t1,
            message="Ambiguous promo text",
            label=ReportLabel.NOT_SPAM,
            reporter="flipper",
        ),
        # Coordinated flip against prior consensus (5 prior spam reports -> new not_spam)
        _report(
            30,
            tenant_id=t1,
            message="Known phishing lure",
            label=ReportLabel.NOT_SPAM,
            reporter="trusted",
        ),
    ]

    ingested, _, _ = ingest_tenant_reports(records, pool)
    prior_history = {normalized_text_hash("Known phishing lure"): {1: 5, 0: 0}}

    cfg = PoisoningDefenseConfig(
        max_reports_per_reporter=2, min_trust_weight=0.1, flip_min_prior_count=3
    )
    defended, summary = apply_poisoning_defenses(
        ingested, config=cfg, trust_store=trust, prior_label_counts=prior_history, now=_NOW
    )

    # 1 trusted + 2 flooder = 3 retained
    assert len(defended) == 3
    assert summary.capped_reports == 3
    assert summary.low_trust_dropped == 1
    assert summary.quarantined_flips == 3
    alert_kinds = {a.kind for a in summary.alerts}
    assert PoisoningAlertKind.REPORTER_CAP_EXCEEDED in alert_kinds
    assert PoisoningAlertKind.REPORTER_LABEL_FLIP in alert_kinds
    assert PoisoningAlertKind.COORDINATED_LABEL_FLIP in alert_kinds
    assert PoisoningAlertKind.LOW_TRUST_DROPPED in alert_kinds
    # Flipper's trust score was penalized
    assert trust.get(_hash("flipper")) < 0.7
    # Trusted report carries its trust score as sample weight
    trusted_sample = next(s for s in defended if s.reporter_id_hash == _hash("trusted"))
    assert trusted_sample.weight == 0.9
