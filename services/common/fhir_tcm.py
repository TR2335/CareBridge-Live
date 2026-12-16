"""HL7 FHIR R4 Care-Transition Interoperability & CMS TCM / RPM Billing Compliance Engine.

Grounds CareBridge Live directly in the real-world hospital Transitional Care Management
(TCM) workflow and Medicare reimbursement requirements:
- CMS CPT 99495 (Moderate Complexity TCM: 2-business-day outreach + 14-day follow-up)
- CMS CPT 99496 (High Complexity TCM: 2-business-day outreach + 7-day follow-up)
- CMS CPT 99454 (RPM Device Supply & Daily Transmission: >=16 of 30 days)
- CMS CPT 99457 (RPM Clinical Staff Interactive Care Management: >=20 min/month)

Exports standards-compliant HL7 FHIR R4 `Bundle` payloads (`Patient`, `Observation`,
`DetectedIssue`, `Task`, `Communication`) ready for EHR In-Basket (Epic / Oracle Health)
ingestion without any autonomous prescribing or clinical decision overreach.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from services.common.schemas import MedReconciliationDelta, RPMTelemetryAudit


class CMSTCMComplianceAudit(BaseModel):
    """Auditable CMS Transitional Care Management & RPM billing/SLA scorecard."""

    patient_id: str
    hours_since_discharge: float = Field(ge=0.0)
    outreach_within_48h_sla: bool
    med_reconciliation_staged_or_done: bool
    follow_up_window_days: Literal[7, 14]
    eligible_tcm_cpt: Literal["CPT_99496", "CPT_99495", "INELIGIBLE"]
    rpm_transmission_days_30d: int = Field(ge=0, le=30)
    rpm_16d_eligible_cpt_99454: bool
    clinical_staff_minutes_logged: int = Field(ge=0)
    rpm_20m_eligible_cpt_99457: bool
    estimated_cms_reimbursement_usd: float
    missing_requirements: list[str] = Field(default_factory=list)


def evaluate_cms_tcm_rpm_compliance(
    *,
    patient_id: str,
    hours_since_discharge: float = 36.0,
    outreach_completed: bool = True,
    med_rec_checked: bool = True,
    readmission_risk_score: float = 0.78,
    has_active_med_conflict: bool = False,
    has_urgent_telemetry_anomaly: bool = False,
    rpm_transmission_days_30d: int = 18,
    clinical_staff_minutes_logged: int = 24,
) -> CMSTCMComplianceAudit:
    """Evaluate CMS CPT 99495/99496 (TCM) and CPT 99454/99457 (RPM) compliance & ROI."""
    within_48h = outreach_completed and (hours_since_discharge <= 48.0)
    high_complexity = (
        readmission_risk_score >= 0.70 or has_active_med_conflict or has_urgent_telemetry_anomaly
    )
    follow_up_days: Literal[7, 14] = 7 if high_complexity else 14

    missing: list[str] = []
    if not within_48h:
        missing.append("Interactive TCM outreach within 2 business days (<=48h) of discharge")
    if not med_rec_checked:
        missing.append("Discharge medication reconciliation review prior to follow-up visit")

    if within_48h and med_rec_checked:
        tcm_code: Literal["CPT_99496", "CPT_99495", "INELIGIBLE"] = (
            "CPT_99496" if high_complexity else "CPT_99495"
        )
    else:
        tcm_code = "INELIGIBLE"

    rpm_16d = rpm_transmission_days_30d >= 16
    if not rpm_16d:
        missing.append(
            f"CMS CPT 99454 requires >=16 RPM transmission days (observed {rpm_transmission_days_30d})"
        )
    rpm_20m = clinical_staff_minutes_logged >= 20
    if not rpm_20m:
        missing.append(
            f"CMS CPT 99457 requires >=20 logged clinical staff minutes (observed {clinical_staff_minutes_logged})"
        )

    # Approximate 2026 national Medicare non-facility fee schedule estimates
    est_usd = 0.0
    if tcm_code == "CPT_99496":
        est_usd += 286.0
    elif tcm_code == "CPT_99495":
        est_usd += 208.0
    if rpm_16d:
        est_usd += 55.0
    if rpm_20m:
        est_usd += 49.0

    return CMSTCMComplianceAudit(
        patient_id=patient_id,
        hours_since_discharge=round(hours_since_discharge, 1),
        outreach_within_48h_sla=within_48h,
        med_reconciliation_staged_or_done=med_rec_checked,
        follow_up_window_days=follow_up_days,
        eligible_tcm_cpt=tcm_code,
        rpm_transmission_days_30d=rpm_transmission_days_30d,
        rpm_16d_eligible_cpt_99454=rpm_16d,
        clinical_staff_minutes_logged=clinical_staff_minutes_logged,
        rpm_20m_eligible_cpt_99457=rpm_20m,
        estimated_cms_reimbursement_usd=round(est_usd, 2),
        missing_requirements=missing,
    )


def build_fhir_r4_transition_bundle(
    *,
    patient_id: str,
    pathway_id: str | None = None,
    telemetry_audit: RPMTelemetryAudit | dict[str, Any] | None = None,
    med_conflicts: Sequence[MedReconciliationDelta | dict[str, Any]] | None = None,
    staged_orders: list[dict[str, Any]] | None = None,
    tcm_audit: CMSTCMComplianceAudit | None = None,
    outreach_summary: str = (
        "48-hour non-diagnostic TCM check-in completed; pill-bottle photo and home PGHD "
        "routed to Nurse TCM In-Basket for clinician verification."
    ),
) -> dict[str, Any]:
    """Construct a standards-compliant HL7 FHIR R4 Bundle for EHR In-Basket ingestion."""
    now_iso = datetime.now(UTC).isoformat()
    entries: list[dict[str, Any]] = []

    def _add(resource: dict[str, Any]) -> None:
        res_id = resource.get("id") or uuid.uuid4().hex[:12]
        resource["id"] = res_id
        entries.append(
            {
                "fullUrl": f"urn:uuid:{res_id}",
                "resource": resource,
            }
        )

    # 1. Patient reference resource (MRN-scoped, no raw direct PHI leakage)
    _add(
        {
            "resourceType": "Patient",
            "id": f"pat-{patient_id.lower()}",
            "identifier": [{"system": "urn:carebridge:mrn", "value": patient_id}],
            "active": True,
        }
    )

    # 2. FHIR Observation resources (LOINC-coded telemetry metrics)
    audit_dict: dict[str, Any] = {}
    if isinstance(telemetry_audit, RPMTelemetryAudit):
        audit_dict = telemetry_audit.model_dump(mode="json")
    elif isinstance(telemetry_audit, dict):
        audit_dict = telemetry_audit

    obs_specs = [
        (
            "hf_weight_delta_24h_lbs",
            "29463-7",
            "Body weight 24h delta (Heart Failure fluid retention)",
            "lb",
        ),
        ("min_spo2_pct", "2708-6", "Oxygen saturation in Arterial blood by Pulse oximetry", "%"),
        (
            "cgm_tir_pct",
            "97507-8",
            "Continuous glucose monitoring Time in Range (70-180 mg/dL)",
            "%",
        ),
        ("cgm_mean_mg_dl", "15074-8", "Glucose [Mass/volume] mean in interstitial fluid", "mg/dL"),
    ]
    for key, loinc_code, display, unit in obs_specs:
        val = audit_dict.get(key)
        if val is not None:
            _add(
                {
                    "resourceType": "Observation",
                    "status": "preliminary",
                    "category": [
                        {
                            "coding": [
                                {
                                    "system": "http://terminology.hl7.org/CodeSystem/observation-category",
                                    "code": "vital-signs",
                                }
                            ]
                        }
                    ],
                    "code": {
                        "coding": [
                            {
                                "system": "http://loinc.org",
                                "code": loinc_code,
                                "display": display,
                            }
                        ]
                    },
                    "subject": {"reference": f"Patient/pat-{patient_id.lower()}"},
                    "effectiveDateTime": now_iso,
                    "valueQuantity": {"value": float(val), "unit": unit},
                }
            )

    # 3. FHIR DetectedIssue resources for bi-temporal pill-bottle medication discrepancies
    for idx, mc in enumerate(med_conflicts or [], start=1):
        mc_dict = mc.model_dump(mode="json") if isinstance(mc, MedReconciliationDelta) else dict(mc)
        if mc_dict.get("status") != "MATCH":
            _add(
                {
                    "resourceType": "DetectedIssue",
                    "id": f"issue-medrec-{idx}",
                    "status": "preliminary",
                    "severity": "high",
                    "code": {
                        "coding": [
                            {
                                "system": "http://terminology.hl7.org/CodeSystem/v3-ActCode",
                                "code": "DOSE",
                                "display": str(mc_dict.get("status", "MED_CONFLICT")),
                            }
                        ]
                    },
                    "patient": {"reference": f"Patient/pat-{patient_id.lower()}"},
                    "identifiedDateTime": now_iso,
                    "detail": (
                        f"{mc_dict.get('clinical_risk_note', 'Medication discrepancy detected')} "
                        "[Routed to Nurse TCM In-Basket; no autonomous dose instruction issued to patient]"
                    ),
                }
            )

    # 4. FHIR Task resource -> Epic/Cerner Nurse TCM In-Basket Workqueue item (HITL gate!)
    staged_list = staged_orders or []
    task_desc = (
        f"48-Hour TCM Nurse Verification & Payer PA/Referral Sign-Off "
        f"({len(staged_list)} staged coordination item(s); zero autonomous clinical orders)."
    )
    _add(
        {
            "resourceType": "Task",
            "id": f"task-{pathway_id or patient_id.lower()}",
            "status": "requested",
            "intent": "proposal",
            "priority": "urgent",
            "code": {
                "coding": [
                    {
                        "system": "urn:carebridge:tcm-task",
                        "code": "tcm-48h-nurse-review",
                        "display": "Nurse TCM Medication Reconciliation & Payer PA Sign-Off",
                    }
                ]
            },
            "description": task_desc,
            "for": {"reference": f"Patient/pat-{patient_id.lower()}"},
            "authoredOn": now_iso,
            "businessStatus": {"text": "AWAITING_NURSE_INBASKET_APPROVAL"},
            "note": [
                {
                    "text": f"Staged portal coordination: {s.get('portal')} -> {s.get('item_code')} ({s.get('reason', '')})"
                }
                for s in staged_list
            ],
        }
    )

    # 5. FHIR Communication resource documenting non-diagnostic 48-hour outreach for CMS TCM audit
    _add(
        {
            "resourceType": "Communication",
            "id": f"comm-tcm-{patient_id.lower()}",
            "status": "completed",
            "category": [
                {
                    "coding": [
                        {
                            "system": "urn:cms:cpt",
                            "code": tcm_audit.eligible_tcm_cpt if tcm_audit else "CPT_99496",
                            "display": "48-Hour Non-Diagnostic Transitional Care Outreach",
                        }
                    ]
                }
            ],
            "subject": {"reference": f"Patient/pat-{patient_id.lower()}"},
            "sent": now_iso,
            "payload": [{"contentString": outreach_summary}],
        }
    )

    return {
        "resourceType": "Bundle",
        "id": f"cb-tcm-bundle-{uuid.uuid4().hex[:10]}",
        "type": "collection",
        "timestamp": now_iso,
        "meta": {
            "profile": ["http://hl7.org/fhir/StructureDefinition/Bundle"],
            "tag": [
                {
                    "system": "urn:carebridge:governance",
                    "code": "NON_DIAGNOSTIC_TCM_COPILOT",
                    "display": "Clinician-in-the-Loop Care Transitions Bundle",
                }
            ],
        },
        "total": len(entries),
        "entry": entries,
    }
