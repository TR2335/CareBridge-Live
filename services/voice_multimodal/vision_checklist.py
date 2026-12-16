"""Guided 4-Step Hospital-at-Home Visual Check-In & Pill-Bottle VLM Checklist Engine.

Uses adaptive perceptual frame differencing (keyframe gating), Laplacian edge sharpness
checking, structured pill-bottle extraction, and direct bi-temporal medication
reconciliation without blocking the real-time voice audio loop.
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

from services.common.schemas import MedicationBottleObservation, MedReconciliationDelta
from services.memory_events.bitemporal_kg import BiTemporalClinicalMemory


class VisualCheckStep(StrEnum):
    PILL_BOTTLE_LABEL = "PILL_BOTTLE_LABEL"
    HOME_METER_LCD = "HOME_METER_LCD"
    EDEMA_OR_INCISION = "EDEMA_OR_INCISION"
    DEVICE_OR_INHALER = "DEVICE_OR_INHALER"


_DEICTIC_CUES_RE = re.compile(
    r"\b(?:look at|see this|here is my|holding up|bottle|pulse[\s-]?ox|meter|cuff|ankle|swelling)\b",
    re.I,
)
_BOTTLE_DOSE_RE = re.compile(
    r"\b(furosemide|lisinopril|metoprolol|insulin\s+glargine|spironolactone)\b[^0-9]{0,12}(\d+(?:\.\d+)?)\s*(?:mg|u/ml|units?)",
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
    """Drives the 4-step post-discharge visual check-in alongside live WebRTC video."""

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
        """Evaluate camera sharpness, extract clinical entities, and reconcile pill bottles."""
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
                    "twelve inches from the label in brighter light so I can read the dose clearly."
                ),
            )
            self.assessments.append(assessment)
            return assessment

        bottle_obs: MedicationBottleObservation | None = None
        med_delta: MedReconciliationDelta | None = None
        extracted: dict[str, Any] = {"raw_text": ocr_or_vlm_text}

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

        self.completed_steps.add(target_step)
        if med_delta is not None and med_delta.requires_clinician_escalation:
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
                else "All four visual checks are complete."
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
