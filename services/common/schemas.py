"""Typed clinical, portal, workflow, and telemetry Pydantic v2 contracts.

All structured LLM outputs (XGrammar / JSON schema) and inter-service payloads bind
to these contracts so schema validity is enforceable end-to-end.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class RedFlagSeverity(StrEnum):
    NONE = "none"
    URGENT = "urgent"
    CRITICAL = "critical"


class TelemetryAnomaly(BaseModel):
    code: Literal[
        "HF_WEIGHT_GAIN_24H",
        "HF_WEIGHT_GAIN_7D",
        "CGM_TBR_LEVEL1_HIGH",
        "CGM_TBR_LEVEL2_CRITICAL",
        "CGM_VARIABILITY_HIGH",
        "ORTHOSTATIC_BP_DROP",
        "SPO2_HYPOXEMIA",
        "PDC_REFILL_GAP",
    ]
    severity: Literal["warning", "urgent", "critical"]
    observed_value: float
    threshold: float
    unit: str
    detail: str


class RPMTelemetryAudit(BaseModel):
    patient_id: str
    window_days: int = Field(ge=1, le=90)
    # CGM Ambulatory Glucose Profile (ADA consensus)
    cgm_readings_count: int = 0
    cgm_tir_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    cgm_tbr_l1_pct: float | None = Field(default=None, ge=0.0, le=100.0)  # < 70 mg/dL
    cgm_tbr_l2_pct: float | None = Field(default=None, ge=0.0, le=100.0)  # < 54 mg/dL
    cgm_tar_pct: float | None = Field(default=None, ge=0.0, le=100.0)  # > 180 mg/dL
    cgm_mean_mg_dl: float | None = None
    cgm_cv_pct: float | None = None
    # Heart-Failure fluid retention (ACC/AHA thresholds)
    hf_weight_delta_24h_lbs: float | None = None
    hf_weight_delta_7d_lbs: float | None = None
    # Vitals & adherence
    min_spo2_pct: float | None = None
    orthostatic_sbp_drop_mmhg: float | None = None
    pdc_adherence_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    days_supply_remaining: int | None = None
    anomalies: list[TelemetryAnomaly] = Field(default_factory=list)
    isolation_tier: Literal["gvisor", "docker_hardened", "subprocess_restricted"]
    verified_against_reference: bool = False
    sandbox_duration_ms: float = 0.0


class MedicationBottleObservation(BaseModel):
    """Structured extraction from live WebRTC camera pill-bottle VLM check."""

    rxnorm_ingredient: str
    drug_display_name: str
    dose_mg: float = Field(gt=0)
    frequency: str
    bottle_rx_date: datetime | None = None
    ocr_confidence: float = Field(ge=0.0, le=1.0)
    frame_quality: Literal["clear", "blurry", "occluded"] = "clear"


class MedReconciliationDelta(BaseModel):
    """Result of comparing physical bottle or incoming order against bi-temporal KG."""

    patient_id: str
    rxnorm_ingredient: str
    status: Literal["MATCH", "STALE_BOTTLE_DOSE_CONFLICT", "UNORDERED_DRUG", "MISSING_ACTIVE_ORDER"]
    observed_dose_mg: float | None = None
    active_dose_mg: float | None = None
    active_valid_from: datetime | None = None
    superseded_chain_length: int = 0
    clinical_risk_note: str
    requires_clinician_escalation: bool = False


class HealthPortalAction(BaseModel):
    """XGrammar-constrained JSON action DSL for Playwright health portal automation."""

    thought: str
    portal: Literal["pharmacy_portal", "dme_lab_portal"]
    action: Literal["click", "fill", "select", "scroll", "read_table", "wait", "done", "escalate"]
    mark_id: int | None = None
    value: str | None = None
    confirmation_id: str | None = None
    injection_detected: bool = False
    summary: str | None = None


OrderType = Literal[
    "payer_pa_release",
    "dme_home_health_referral",
    "dme_replacement",
    # Legacy aliases preserved for backward-compatible API callers
    "rx_refill",
    "home_bmp_lab",
]


class PortalOrderReceipt(BaseModel):
    idempotency_key: str
    portal: Literal["pharmacy_portal", "dme_lab_portal"]
    order_type: OrderType
    patient_id: str
    item_code: str
    confirmation_id: str
    duplicate_prevented: bool = False
    prompt_injection_blocked: bool = False
    steps_taken: int = 0
    executed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ClinicianApprovalDecision(BaseModel):
    pathway_id: str
    clinician_id: str
    approved: bool
    approved_orders: list[OrderType] = Field(default_factory=list)
    clinical_note: str = ""
    decided_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class RPMEvent(BaseModel):
    event_id: str
    event_type: Literal[
        "ehr.patient_discharged",
        "ehr.med_order_updated",
        "ehr.lab_potassium_critical",
        "rpm.weight_spike",
        "rpm.cgm_hypoglycemia",
        "rpm.spo2_drop",
        "cron.refill_gap_watchdog",
        "hipaa.privacy_revocation",
    ]
    patient_id: str
    occurred_at: datetime
    payload: dict[str, Any] = Field(default_factory=dict)


class PathwaySnapshot(BaseModel):
    """Live queryable state of a 30-day Temporal PostDischargePathwayWorkflow."""

    pathway_id: str
    patient_id: str
    phase: Literal[
        "DISCHARGE_INTAKE",
        "MED_RECONCILIATION",
        "TELEMETRY_AUDIT",
        "PORTAL_STAGING",
        "AWAITING_CLINICIAN_APPROVAL",
        "EXECUTING_ORDERS",
        "FOLLOWUP_MONITORING",
        "ESCALATED_CRITICAL",
        "GRADUATED",
        "REJECTED_BY_CLINICIAN",
    ]
    readmission_risk_score: float = Field(ge=0.0, le=1.0)
    red_flag_triggered: bool = False
    red_flag_reason: str | None = None
    med_conflicts: list[MedReconciliationDelta] = Field(default_factory=list)
    telemetry_audit: RPMTelemetryAudit | None = None
    staged_orders: list[dict[str, Any]] = Field(default_factory=list)
    executed_receipts: list[PortalOrderReceipt] = Field(default_factory=list)
    clinician_decision: ClinicianApprovalDecision | None = None
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
