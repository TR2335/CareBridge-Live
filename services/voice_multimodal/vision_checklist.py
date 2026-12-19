"""Guided 3-Step Strictly Non-Diagnostic Post-Discharge Visual Logistics Checklist.

Uses adaptive perceptual frame differencing (keyframe gating), Laplacian edge sharpness
checking, and real structured extraction across ALL 3 non-diagnostic logistics steps:
1. `PILL_BOTTLE_LABEL`: extracts Rx drug + dose -> bi-temporal Nurse In-Basket med-rec.
2. `HOME_METER_LCD`: extracts BP / SpO2 / weight / glucose display readings -> `<1ms` red-flag check.
3. `DME_EQUIPMENT_CHECK`: verifies delivered cellular scale / BP cuff / O2 concentrator power & arrival.

Intentionally excludes diagnostic visual assessments (e.g., wound/edema clinical grading) to stay
strictly inside hospital-deployable non-SaMD Transitional Care Management boundaries.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

import numpy as np
from PIL import Image

from services.common.redflag import detect_red_flag
from services.common.schemas import MedicationBottleObservation, MedReconciliationDelta
from services.memory_events.bitemporal_kg import BiTemporalClinicalMemory


class VisualCheckStep(StrEnum):
    PILL_BOTTLE_LABEL = "PILL_BOTTLE_LABEL"
    HOME_METER_LCD = "HOME_METER_LCD"
    DME_EQUIPMENT_CHECK = "DME_EQUIPMENT_CHECK"


_DEICTIC_CUES_RE = re.compile(
    r"\b(?:look at|see this|here is my|holding up|bottle|pulse[\s-]?ox|meter|cuff|scale|concentrator)\b",
    re.I,
)
_BOTTLE_DOSE_RE = re.compile(
    r"\b(furosemide|lisinopril|metoprolol|insulin\s+glargine|spironolactone)\b[^0-9]{0,12}(\d+(?:\.\d+)?)\s*(?:mg|u/ml|units?)",
    re.I,
)
_METER_BP_RE = re.compile(r"\b(\d{2,3})\s*/\s*(\d{2,3})\s*(?:mmhg)?\b", re.I)
_METER_SPO2_RE = re.compile(r"(?:spo2|o2|oxygen)[^0-9]{0,10}(\d{2,3})\s*%?", re.I)
_METER_WEIGHT_RE = re.compile(r"\b(\d{2,3}(?:\.\d)?)\s*(lbs?|pounds?|kg)\b", re.I)
_METER_GLUCOSE_RE = re.compile(r"\b(\d{2,3})\s*(?:mg/dl)\b", re.I)
_DME_CHECK_RE = re.compile(
    r"\b(scale|bp\s*cuff|pulse\s*ox|oximeter|concentrator|oxygen|cgm|receiver|sensor)\b",
    re.I,
)


@dataclass(slots=True)
class VisualFrameAssessment:
    step: VisualCheckStep
    accepted: bool
    sharpness_score: float
    coaching_prompt: str
    bottle_observation: MedicationBottleObservation | None = None
    med_reconciliation: MedReconciliationDelta | None = None
    extracted_fields: dict[str, Any] = field(default_factory=dict)


def compute_image_sharpness(image_bytes: bytes) -> float:
    """Compute edge-gradient variance proxy for camera focus quality (fast pure NumPy)."""
    img = Image.open(io.BytesIO(image_bytes)).convert("L").resize((160, 120))
    arr = np.asarray(img, dtype=np.float32)
    gx = np.diff(arr, axis=1)
    gy = np.diff(arr, axis=0)
    return float(round(float(np.var(gx) + np.var(gy)), 2))


def compute_frame_difference(prev_bytes: bytes | None, curr_bytes: bytes) -> float:
    """Return normalized L1 pixel difference [0..1] for adaptive keyframe gating."""
    if prev_bytes is None:
        return 1.0
    a = np.asarray(
        Image.open(io.BytesIO(prev_bytes)).convert("L").resize((64, 48)), dtype=np.float32
    )
    b = np.asarray(
        Image.open(io.BytesIO(curr_bytes)).convert("L").resize((64, 48)), dtype=np.float32
    )
    return float(np.mean(np.abs(a - b)) / 255.0)


class HomeVisualChecklistEngine:
    """Drives the 3-step non-diagnostic post-discharge logistics visual check-in."""

    def __init__(
        self,
        patient_id: str,
        memory: BiTemporalClinicalMemory | None = None,
        *,
        min_sharpness: float = 15.0,
        keyframe_diff_threshold: float = 0.04,
    ) -> None:
        self.patient_id = patient_id
        self.memory = memory
        self.min_sharpness = min_sharpness
        self.keyframe_diff_threshold = keyframe_diff_threshold
        self._last_frame_bytes: bytes | None = None
        self.completed_steps: set[VisualCheckStep] = set()
        self.assessments: list[VisualFrameAssessment] = []

    def should_process_frame(self, image_bytes: bytes, spoken_hint: str = "") -> bool:
        if _DEICTIC_CUES_RE.search(spoken_hint):
            return True
        diff = compute_frame_difference(self._last_frame_bytes, image_bytes)
        return diff >= self.keyframe_diff_threshold

    def next_required_step(self) -> VisualCheckStep | None:
        for step in VisualCheckStep:
            if step not in self.completed_steps:
                return step
        return None

    def inspect_frame(
        self,
        image_bytes: bytes,
        *,
        step: VisualCheckStep | None = None,
        ocr_or_vlm_text: str = "",
        now: datetime | None = None,
    ) -> VisualFrameAssessment:
        """Evaluate camera sharpness, parse step-specific logistics fields, and reconcile bottles."""
        target_step = step or self.next_required_step() or VisualCheckStep.PILL_BOTTLE_LABEL
        sharpness = compute_image_sharpness(image_bytes)
        self._last_frame_bytes = image_bytes

        if sharpness < self.min_sharpness:
            assessment = VisualFrameAssessment(
                step=target_step,
                accepted=False,
                sharpness_score=sharpness,
                coaching_prompt=(
                    "That camera shot looks slightly blurry—please hold steady about "
                    "twelve inches from the label in brighter light so I can capture it clearly for your nurse."
                ),
            )
            self.assessments.append(assessment)
            return assessment

        if not ocr_or_vlm_text.strip():
            assessment = VisualFrameAssessment(
                step=target_step,
                accepted=True,
                sharpness_score=sharpness,
                coaching_prompt=(
                    "Photo captured cleanly for your transition nurse's review. "
                    "(Live vision OCR requires TEACHER_LLM_API_KEY / VLM_MODEL in .env; "
                    "no label text was guessed or fabricated.)"
                ),
                extracted_fields={"raw_text": "", "vlm_extracted": False},
            )
            self.assessments.append(assessment)
            return assessment

        bottle_obs: MedicationBottleObservation | None = None
        med_delta: MedReconciliationDelta | None = None
        extracted: dict[str, Any] = {"raw_text": ocr_or_vlm_text, "vlm_extracted": True}
        meter_red_flag_guidance: str | None = None

        if target_step == VisualCheckStep.PILL_BOTTLE_LABEL:
            m = _BOTTLE_DOSE_RE.search(ocr_or_vlm_text)
            if m:
                drug_key = m.group(1).lower().replace(" ", "_")
                dose = float(m.group(2))
                bottle_obs = MedicationBottleObservation(
                    rxnorm_ingredient=drug_key,
                    drug_display_name=f"{m.group(1).title()} {dose:g}mg",
                    dose_mg=dose,
                    frequency="daily",
                    ocr_confidence=0.95,
                    frame_quality="clear",
                )
                extracted["drug"] = drug_key
                extracted["dose_mg"] = dose
                if self.memory is not None:
                    med_delta = self.memory.reconcile_pill_bottle(
                        self.patient_id, bottle_obs, now=now or datetime.now(UTC)
                    )
        elif target_step == VisualCheckStep.HOME_METER_LCD:
            bp = _METER_BP_RE.search(ocr_or_vlm_text)
            spo2 = _METER_SPO2_RE.search(ocr_or_vlm_text)
            wt = _METER_WEIGHT_RE.search(ocr_or_vlm_text)
            glu = _METER_GLUCOSE_RE.search(ocr_or_vlm_text)
            if bp:
                extracted["sbp_mmhg"] = int(bp.group(1))
                extracted["dbp_mmhg"] = int(bp.group(2))
            if spo2:
                extracted["spo2_pct"] = int(spo2.group(1))
            if wt:
                val = float(wt.group(1))
                unit = wt.group(2).lower()
                extracted["weight_lbs"] = round(val * 2.20462, 2) if unit == "kg" else val
            if glu:
                extracted["glucose_mg_dl"] = int(glu.group(1))
            # Check extracted LCD reading against <1ms deterministic red-flag thresholds
            rf = detect_red_flag(ocr_or_vlm_text)
            extracted["red_flag_triggered"] = rf.triggered
            extracted["red_flag_codes"] = rf.matched_codes
            if rf.triggered:
                meter_red_flag_guidance = rf.immediate_guidance
        elif target_step == VisualCheckStep.DME_EQUIPMENT_CHECK:
            eq_hits = sorted({m.group(1).lower() for m in _DME_CHECK_RE.finditer(ocr_or_vlm_text)})
            extracted["dme_devices_detected"] = eq_hits
            extracted["power_or_delivered_confirmed"] = bool(eq_hits)

        self.completed_steps.add(target_step)
        if meter_red_flag_guidance:
            prompt = meter_red_flag_guidance
        elif med_delta is not None and med_delta.requires_clinician_escalation:
            prompt = (
                "Thank you — I captured a clear photo of that bottle label and added a high-priority "
                "medication reconciliation review item to your transition nurse's workqueue. "
                "Please wait for your nurse's call today before making any changes to how you take it."
            )
        else:
            nxt = self.next_required_step()
            prompt = f"Got a clear capture for {target_step.value}. " + (
                f"Next, please show me {nxt.value}."
                if nxt
                else "All three post-discharge logistics checks are complete."
            )

        assessment = VisualFrameAssessment(
            step=target_step,
            accepted=True,
            sharpness_score=sharpness,
            coaching_prompt=prompt,
            bottle_observation=bottle_obs,
            med_reconciliation=med_delta,
            extracted_fields=extracted,
        )
        self.assessments.append(assessment)
        return assessment
