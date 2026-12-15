"""Core types and configuration models for the Blindfold training pipeline."""

from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Literal

from blindfold_contracts.models import ModelStatus, ModelVersion, ReportLabel, Sha256Hex
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RetrainCadence(StrEnum):
    WEEKLY = "weekly"
    MONTHLY = "monthly"

    @property
    def interval(self) -> timedelta:
        return timedelta(days=7) if self is RetrainCadence.WEEKLY else timedelta(days=30)

    def is_due(self, last_trained_at: datetime | None, now: datetime | None = None) -> bool:
        if last_trained_at is None:
            return True
        current = now or datetime.now(UTC)
        return (current - last_trained_at) >= self.interval


class ClassBalancingStrategy(StrEnum):
    """How minority-class (spam/phishing) imbalance is handled during training."""

    CLASS_WEIGHTS = "class_weights"
    STRATIFIED_OVERSAMPLE = "stratified_oversample"
    NONE = "none"


class HeadKind(StrEnum):
    SQUARE_MLP = "square_mlp"
    SQUARE_MLP_2LAYER = "square_mlp_2layer"
    LINEAR = "linear"
    PLAINTEXT_GBT = "plaintext_gbt"

    @property
    def is_shippable(self) -> bool:
        """Gradient-boosted trees are a plaintext baseline only and cannot compile to eML."""
        return self is not HeadKind.PLAINTEXT_GBT


class SourceProvenance(_StrictModel):
    source_id: str
    name: str
    license: str
    url: str | None = None
    commercial_notes: str = ""
    sha256: Sha256Hex | None = None
    record_count: int = Field(default=0, ge=0)


class TenantPoolConfig(_StrictModel):
    """Per-tenant opt-in to pooled training. Default is OFF."""

    default_opt_in: bool = False
    tenant_opt_in: dict[str, bool] = Field(default_factory=dict)

    def is_opted_in(self, tenant_id: str) -> bool:
        return self.tenant_opt_in.get(tenant_id, self.default_opt_in)


class TenantReportRecord(_StrictModel):
    """A consented plaintext report from `/v1/reports`, tagged with its tenant."""

    report_id: str
    tenant_id: str
    message: str = Field(min_length=1)
    label: ReportLabel
    consent: bool = False
    reported_at: AwareDatetime
    received_at: AwareDatetime
    client_model_version: ModelVersion
    embedder_version: str
    reporter_id_hash: Sha256Hex


class TrainingSample(_StrictModel):
    """Normalized training or evaluation sample."""

    text: str
    text_hash: Sha256Hex
    label: Literal[0, 1]
    raw_label: str
    source: str
    tenant_id: str | None = None
    reporter_id_hash: Sha256Hex | None = None
    reported_at: AwareDatetime | None = None
    weight: float = Field(default=1.0, ge=0.0)


class SourceCleaningCounts(_StrictModel):
    raw: int = 0
    character_capped: int = 0
    blank: int = 0
    conflicting: int = 0
    duplicate: int = 0
    tenant_opted_out: int = 0
    consent_missing: int = 0


class PoisoningAlertKind(StrEnum):
    REPORTER_CAP_EXCEEDED = "reporter_cap_exceeded"
    REPORTER_LABEL_FLIP = "reporter_label_flip"
    COORDINATED_LABEL_FLIP = "coordinated_label_flip"
    LOW_TRUST_DROPPED = "low_trust_dropped"


class PoisoningAlert(_StrictModel):
    kind: PoisoningAlertKind
    severity: Literal["warning", "high"]
    detail: str
    reporter_id_hash: str | None = None
    text_hash: str | None = None
    detected_at: AwareDatetime


class PoisoningSummary(_StrictModel):
    total_reports: int = 0
    retained_reports: int = 0
    capped_reports: int = 0
    low_trust_dropped: int = 0
    quarantined_flips: int = 0
    alerts: list[PoisoningAlert] = Field(default_factory=list)


class CompileStatus(StrEnum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    SKIPPED_UNAVAILABLE = "skipped_unavailable"
    ERROR = "error"


class CompileResult(_StrictModel):
    status: CompileStatus
    passed: bool
    static_ok: bool
    belfort_ml_version: str | None = None
    op_count: int = Field(default=0, ge=0)
    max_layer_values: int = Field(default=0, ge=0)
    warnings: list[str] = Field(default_factory=list)
    detail: str = ""


class SliceMetrics(_StrictModel):
    count: int = Field(ge=0)
    positives: int = Field(ge=0)
    negatives: int = Field(ge=0)
    precision: float | None = Field(default=None, ge=0.0, le=1.0)
    recall: float | None = Field(default=None, ge=0.0, le=1.0)
    fpr: float | None = Field(default=None, ge=0.0, le=1.0)
    tp: int = Field(ge=0)
    fp: int = Field(ge=0)
    tn: int = Field(ge=0)
    fn: int = Field(ge=0)
    roc_auc: float | None = Field(default=None, ge=0.0, le=1.0)


class EvaluationReport(_StrictModel):
    threshold: float
    target_fpr_cap: float = Field(gt=0.0, lt=1.0)
    overall: SliceMetrics
    by_source: dict[str, SliceMetrics] = Field(default_factory=dict)
    by_tenant: dict[str, SliceMetrics] = Field(default_factory=dict)


class ModelManifest(_StrictModel):
    """Immutable version stamp for every trained model candidate."""

    model_version: ModelVersion
    status: ModelStatus
    created_at: AwareDatetime
    data_snapshot_hash: Sha256Hex
    embedder_version: str
    head_kind: HeadKind
    input_dim: int = Field(gt=0)
    hidden_dim: int | None = None
    class_balancing: ClassBalancingStrategy
    cadence: RetrainCadence
    threshold: float
    target_fpr_cap: float
    metrics: EvaluationReport
    compile_result: CompileResult
    weights_file: str
    sources: list[SourceProvenance] = Field(default_factory=list)
    cleaning_counts: dict[str, SourceCleaningCounts] = Field(default_factory=dict)
    poisoning_summary: PoisoningSummary = Field(default_factory=PoisoningSummary)
    previous_live_version: ModelVersion | None = None


class PromotionDecision(_StrictModel):
    promoted: bool
    reasons: list[str] = Field(default_factory=list)
    candidate_version: ModelVersion
    current_live_version: ModelVersion | None = None
    metric_name: str
    candidate_metric: float | None = None
    current_metric: float | None = None
    candidate_fpr: float | None = None
    current_fpr: float | None = None


class ShadowReport(_StrictModel):
    live_version: ModelVersion
    shadow_version: ModelVersion
    mirrored_count: int = Field(ge=0)
    compared_count: int = Field(ge=0)
    live_metrics: SliceMetrics | None = None
    shadow_metrics: SliceMetrics | None = None
    mean_abs_logit_diff: float = Field(default=0.0, ge=0.0)
    max_abs_logit_diff: float = Field(default=0.0, ge=0.0)
    live_p50_ms: float = Field(default=0.0, ge=0.0)
    shadow_p50_ms: float = Field(default=0.0, ge=0.0)
    errors: int = Field(default=0, ge=0)
    passed: bool
    reasons: list[str] = Field(default_factory=list)
