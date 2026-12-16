"""Deterministic clinical physiological telemetry metrics and sandbox cross-verifier.

All sandboxed Python telemetry calculations are verified against these deterministic
reference implementations (ADA Consensus CGM AGP, ACC/AHA Heart Failure fluid
retention slopes, and CMS/PQA Proportion of Days Covered adherence).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np

from services.common.schemas import RPMTelemetryAudit, TelemetryAnomaly


def compute_cgm_agp(glucose_mg_dl: list[float]) -> dict[str, float | int | None]:
    """Compute ADA International Consensus Ambulatory Glucose Profile (AGP) metrics."""
    if not glucose_mg_dl:
        return {
            "count": 0,
            "tir_pct": None,
            "tbr_l1_pct": None,
            "tbr_l2_pct": None,
            "tar_pct": None,
            "mean_mg_dl": None,
            "cv_pct": None,
        }
    arr = np.asarray(glucose_mg_dl, dtype=np.float64)
    n = int(arr.size)
    tir = float(np.sum((arr >= 70.0) & (arr <= 180.0)) / n * 100.0)
    tbr_l1 = float(np.sum(arr < 70.0) / n * 100.0)
    tbr_l2 = float(np.sum(arr < 54.0) / n * 100.0)
    tar = float(np.sum(arr > 180.0) / n * 100.0)
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=0))
    cv_pct = float((std_val / mean_val) * 100.0) if mean_val > 0 else 0.0
    return {
        "count": n,
        "tir_pct": round(tir, 2),
        "tbr_l1_pct": round(tbr_l1, 2),
        "tbr_l2_pct": round(tbr_l2, 2),
        "tar_pct": round(tar, 2),
        "mean_mg_dl": round(mean_val, 2),
        "cv_pct": round(cv_pct, 2),
    }


def compute_hf_weight_slope(
    weight_series: list[tuple[datetime, float]],
) -> tuple[float | None, float | None]:
    """Compute max positive weight gain over <=24h and <=7d windows (ACC/AHA HF criteria)."""
    if len(weight_series) < 2:
        return None, None
    ordered = sorted(weight_series, key=lambda pair: pair[0])
    latest_ts, latest_w = ordered[-1]

    delta_24h: float | None = None
    delta_7d: float | None = None
    for ts, w in ordered[:-1]:
        hours = (latest_ts - ts).total_seconds() / 3600.0
        gain = round(latest_w - w, 2)
        if 0.0 < hours <= 36.0:
            # Capture 24h (up to 36h daily weigh-in tolerance)
            if delta_24h is None or gain > delta_24h:
                delta_24h = gain
        if 0.0 < hours <= 168.0:
            if delta_7d is None or gain > delta_7d:
                delta_7d = gain
    return delta_24h, delta_7d


def compute_pdc_adherence(
    covered_days: int,
    observation_days: int,
    days_supply_remaining: int,
) -> tuple[float, int]:
    """Compute Proportion of Days Covered (PDC %) and days of medication supply remaining."""
    if observation_days <= 0:
        return 0.0, max(0, days_supply_remaining)
    pdc = round(min(100.0, max(0.0, (covered_days / observation_days) * 100.0)), 2)
    return pdc, max(0, days_supply_remaining)


def detect_telemetry_anomalies(
    *,
    cgm_tbr_l1_pct: float | None,
    cgm_tbr_l2_pct: float | None,
    cgm_cv_pct: float | None,
    hf_weight_delta_24h_lbs: float | None,
    hf_weight_delta_7d_lbs: float | None,
    min_spo2_pct: float | None,
    orthostatic_sbp_drop_mmhg: float | None,
    days_supply_remaining: int | None,
) -> list[TelemetryAnomaly]:
    anomalies: list[TelemetryAnomaly] = []

    if hf_weight_delta_24h_lbs is not None and hf_weight_delta_24h_lbs >= 2.0:
        anomalies.append(
            TelemetryAnomaly(
                code="HF_WEIGHT_GAIN_24H",
                severity="urgent",
                observed_value=hf_weight_delta_24h_lbs,
                threshold=2.0,
                unit="lbs",
                detail=f"Acute fluid retention: +{hf_weight_delta_24h_lbs:.2f} lbs within 24-36h (ACC/AHA >=2.0 lbs)",
            )
        )
    if hf_weight_delta_7d_lbs is not None and hf_weight_delta_7d_lbs >= 5.0:
        anomalies.append(
            TelemetryAnomaly(
                code="HF_WEIGHT_GAIN_7D",
                severity="urgent",
                observed_value=hf_weight_delta_7d_lbs,
                threshold=5.0,
                unit="lbs",
                detail=f"Subacute fluid retention: +{hf_weight_delta_7d_lbs:.2f} lbs within 7d (ACC/AHA >=5.0 lbs)",
            )
        )
    if cgm_tbr_l2_pct is not None and cgm_tbr_l2_pct >= 1.0:
        anomalies.append(
            TelemetryAnomaly(
                code="CGM_TBR_LEVEL2_CRITICAL",
                severity="critical",
                observed_value=cgm_tbr_l2_pct,
                threshold=1.0,
                unit="%",
                detail=f"Level-2 hypoglycemia (<54 mg/dL) {cgm_tbr_l2_pct:.2f}% exceeds ADA <1.0% threshold",
            )
        )
    if cgm_tbr_l1_pct is not None and cgm_tbr_l1_pct >= 4.0:
        anomalies.append(
            TelemetryAnomaly(
                code="CGM_TBR_LEVEL1_HIGH",
                severity="urgent",
                observed_value=cgm_tbr_l1_pct,
                threshold=4.0,
                unit="%",
                detail=f"Level-1 hypoglycemia (<70 mg/dL) {cgm_tbr_l1_pct:.2f}% exceeds ADA <4.0% threshold",
            )
        )
    if cgm_cv_pct is not None and cgm_cv_pct > 36.0:
        anomalies.append(
            TelemetryAnomaly(
                code="CGM_VARIABILITY_HIGH",
                severity="warning",
                observed_value=cgm_cv_pct,
                threshold=36.0,
                unit="%",
                detail=f"Glycemic variability %CV {cgm_cv_pct:.2f}% exceeds ADA <=36.0% target",
            )
        )
    if min_spo2_pct is not None and min_spo2_pct < 90.0:
        anomalies.append(
            TelemetryAnomaly(
                code="SPO2_HYPOXEMIA",
                severity="critical" if min_spo2_pct < 88.0 else "urgent",
                observed_value=min_spo2_pct,
                threshold=90.0,
                unit="%",
                detail=f"Home SpO2 dropped to {min_spo2_pct:.1f}%",
            )
        )
    if orthostatic_sbp_drop_mmhg is not None and orthostatic_sbp_drop_mmhg >= 20.0:
        anomalies.append(
            TelemetryAnomaly(
                code="ORTHOSTATIC_BP_DROP",
                severity="urgent",
                observed_value=orthostatic_sbp_drop_mmhg,
                threshold=20.0,
                unit="mmHg",
                detail=f"Orthostatic systolic BP drop {orthostatic_sbp_drop_mmhg:.1f} mmHg (>=20 mmHg)",
            )
        )
    if days_supply_remaining is not None and days_supply_remaining <= 3:
        anomalies.append(
            TelemetryAnomaly(
                code="PDC_REFILL_GAP",
                severity="urgent",
                observed_value=float(days_supply_remaining),
                threshold=3.0,
                unit="days",
                detail=f"Critical refill gap: only {days_supply_remaining} days of essential medication left",
            )
        )
    return anomalies


def verify_telemetry_audit(
    audit: RPMTelemetryAudit,
    raw_reference: dict[str, Any],
    tolerance: float = 0.05,
) -> tuple[bool, list[str]]:
    """Independently verify sandboxed telemetry output against deterministic clinical math."""
    errors: list[str] = []

    glucose = [float(x) for x in raw_reference.get("cgm_mg_dl", [])]
    if glucose:
        ref_agp = compute_cgm_agp(glucose)
        for field_name, ref_key in (
            ("cgm_tir_pct", "tir_pct"),
            ("cgm_tbr_l1_pct", "tbr_l1_pct"),
            ("cgm_tbr_l2_pct", "tbr_l2_pct"),
            ("cgm_cv_pct", "cv_pct"),
        ):
            obs = getattr(audit, field_name)
            exp = ref_agp[ref_key]
            if obs is None or exp is None or abs(obs - float(exp)) > tolerance:
                errors.append(f"{field_name} mismatch: observed={obs}, expected={exp}")

    raw_weights = raw_reference.get("weights", [])
    if len(raw_weights) >= 2:
        parsed = [(datetime.fromisoformat(ts), float(w)) for ts, w in raw_weights]
        ref_24h, ref_7d = compute_hf_weight_slope(parsed)
        if ref_24h is not None and (
            audit.hf_weight_delta_24h_lbs is None
            or abs(audit.hf_weight_delta_24h_lbs - ref_24h) > tolerance
        ):
            errors.append(
                f"hf_weight_delta_24h_lbs mismatch: observed={audit.hf_weight_delta_24h_lbs}, expected={ref_24h}"
            )
        if ref_7d is not None and (
            audit.hf_weight_delta_7d_lbs is None
            or abs(audit.hf_weight_delta_7d_lbs - ref_7d) > tolerance
        ):
            errors.append(
                f"hf_weight_delta_7d_lbs mismatch: observed={audit.hf_weight_delta_7d_lbs}, expected={ref_7d}"
            )

    if "covered_days" in raw_reference and "observation_days" in raw_reference:
        ref_pdc, ref_rem = compute_pdc_adherence(
            int(raw_reference["covered_days"]),
            int(raw_reference["observation_days"]),
            int(raw_reference.get("days_supply_remaining", 0)),
        )
        if audit.pdc_adherence_pct is None or abs(audit.pdc_adherence_pct - ref_pdc) > tolerance:
            errors.append(
                f"pdc_adherence_pct mismatch: observed={audit.pdc_adherence_pct}, expected={ref_pdc}"
            )
        if audit.days_supply_remaining != ref_rem:
            errors.append(
                f"days_supply_remaining mismatch: observed={audit.days_supply_remaining}, expected={ref_rem}"
            )

    return (len(errors) == 0), errors
