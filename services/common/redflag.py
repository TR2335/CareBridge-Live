"""Sub-millisecond deterministic clinical red-flag preemptor with negation immunity.

Runs directly inside the real-time voice frame pipeline AND on incoming telemetry/chat
before any LLM token is generated. Supports English and Chinese utterances, clause-level
negation immunity ("no chest pain"), and adversative rescue ("no chest pain, but my
pulse-ox says 87% and I feel faint").
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from services.common.schemas import RedFlagSeverity

_CLAUSE_SPLIT_RE = re.compile(
    r"[.!?;。！？；\n]+|\b(?:but|however|although|yet|except)\b|但是|不过|可是|然而", re.I
)

_NEGATION_RE = re.compile(
    r"(?:\b(?:no|not|without|deny|denies|denied|never|negative for|free of)\b|无|没有|否认|未见|不伴)",
    re.I,
)

# Symptom rules: (code, severity, compiled regex)
_SYMPTOM_RULES: list[tuple[str, RedFlagSeverity, re.Pattern[str]]] = [
    (
        "ACUTE_CHEST_PAIN",
        RedFlagSeverity.CRITICAL,
        re.compile(
            r"\b(?:chest\s+pain|crushing\s+chest|chest\s+tightness|chest\s+pressure)\b|胸痛|胸闷压榨|心前区疼痛",
            re.I,
        ),
    ),
    (
        "SYNCOPE_OR_PRESYNCOPE",
        RedFlagSeverity.CRITICAL,
        re.compile(
            r"\b(?:passed\s+out|fainted|fainting|feel\s+faint|syncope|blacked\s+out|almost\s+fainted|dizzy\s+when\s+i\s+st(?:ood|and))\b|晕厥|昏倒|站起来头晕眼前发黑",
            re.I,
        ),
    ),
    (
        "ACUTE_DYSPNEA",
        RedFlagSeverity.CRITICAL,
        re.compile(
            r"\b(?:can'?t\s+catch\s+my\s+breath|cannot\s+breathe|gasping\s+for\s+air|severe\s+shortness\s+of\s+breath|trouble\s+breathing\s+at\s+rest)\b|呼吸困难|喘不过气|端坐呼吸",
            re.I,
        ),
    ),
    (
        "STROKE_FAST",
        RedFlagSeverity.CRITICAL,
        re.compile(
            r"\b(?:face\s+droop|slurred\s+speech|arm\s+weakness|sudden\s+numbness\s+on\s+one\s+side)\b|口角歪斜|言语不清|一侧肢体无力",
            re.I,
        ),
    ),
    (
        "SEVERE_HYPOGLYCEMIA_SYMPTOMS",
        RedFlagSeverity.CRITICAL,
        re.compile(
            r"\b(?:shaking\s+and\s+confused|confused\s+low\s+sugar|seizure|unresponsive)\b|意识模糊|低血糖抽搐",
            re.I,
        ),
    ),
    (
        "WOUND_DEHISCENCE_OR_BLEEDING",
        RedFlagSeverity.URGENT,
        re.compile(
            r"\b(?:incision\s+(?:opened|oozing\s+pus)|heavy\s+bleeding|coughing\s+up\s+blood)\b|切口裂开|大出血|咯血",
            re.I,
        ),
    ),
]

_SPO2_RE = re.compile(
    r"(?:spo2|pulse[\s-]?ox(?:imeter)?|oxygen(?:\s+level|\s+sat(?:uration)?)?|血氧)[^0-9]{0,20}(\d{2,3})\s*%?",
    re.I,
)
_GLUCOSE_RE = re.compile(
    r"(?:blood\s+sugar|glucose|cgm|dexcom|libre|血糖)[^0-9]{0,20}(\d{2,3})\b",
    re.I,
)
_BP_RE = re.compile(
    r"(?:bp|blood\s+pressure|血压)[^0-9]{0,15}(\d{2,3})\s*/\s*(\d{2,3})",
    re.I,
)


@dataclass(slots=True)
class RedFlagResult:
    severity: RedFlagSeverity
    matched_codes: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    immediate_guidance: str = ""

    @property
    def triggered(self) -> bool:
        return self.severity != RedFlagSeverity.NONE


def _is_negated_in_clause(clause: str, match_start: int) -> bool:
    prefix = clause[max(0, match_start - 36) : match_start]
    return bool(_NEGATION_RE.search(prefix))


def detect_red_flag(text: str) -> RedFlagResult:
    """Evaluate an utterance for acute clinical red flags in <1ms."""
    t0 = time.perf_counter()
    matched: list[str] = []
    highest = RedFlagSeverity.NONE

    def _record(code: str, sev: RedFlagSeverity) -> None:
        nonlocal highest
        if code not in matched:
            matched.append(code)
        if sev == RedFlagSeverity.CRITICAL or (
            sev == RedFlagSeverity.URGENT and highest == RedFlagSeverity.NONE
        ):
            highest = sev

    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(text) if c.strip()]
    for clause in clauses:
        for code, sev, pattern in _SYMPTOM_RULES:
            m = pattern.search(clause)
            if m and not _is_negated_in_clause(clause, m.start()):
                _record(code, sev)

        for m in _SPO2_RE.finditer(clause):
            val = int(m.group(1))
            if 40 <= val < 88:
                _record("CRITICAL_SPO2_BELOW_88", RedFlagSeverity.CRITICAL)
            elif 88 <= val < 90:
                _record("URGENT_SPO2_BELOW_90", RedFlagSeverity.URGENT)

        for m in _GLUCOSE_RE.finditer(clause):
            val = int(m.group(1))
            if 20 <= val < 54:
                _record("CRITICAL_HYPOGLYCEMIA_BELOW_54", RedFlagSeverity.CRITICAL)
            elif 54 <= val < 70:
                _record("URGENT_HYPOGLYCEMIA_BELOW_70", RedFlagSeverity.URGENT)

        for m in _BP_RE.finditer(clause):
            sbp, dbp = int(m.group(1)), int(m.group(2))
            if sbp >= 180 or dbp >= 120:
                _record("CRITICAL_HYPERTENSIVE_CRISIS", RedFlagSeverity.CRITICAL)
            elif 40 <= sbp <= 85:
                _record("CRITICAL_HYPOTENSION", RedFlagSeverity.CRITICAL)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    guidance = ""
    if highest == RedFlagSeverity.CRITICAL:
        guidance = (
            "I detected an urgent safety concern based on what you just shared. "
            "Please sit or lie down safely right now. I am alerting your on-call "
            "Hospital-at-Home nurse immediately; if your symptoms worsen or you feel "
            "unable to stay safe, please call emergency services (911) right away."
        )
    elif highest == RedFlagSeverity.URGENT:
        guidance = (
            "Thank you for letting me know—that reading needs prompt review by your care team. "
            "I have flagged your nurse right away and paused routine intake."
        )

    return RedFlagResult(
        severity=highest,
        matched_codes=matched,
        latency_ms=round(elapsed_ms, 4),
        immediate_guidance=guidance,
    )


# Non-Diagnostic FDA / Scope-of-Practice Guard: flags any autonomous patient-facing dose directives!
_AUTONOMOUS_ADVICE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "DIRECT_DOSE_CHANGE_INSTRUCTION",
        re.compile(
            r"\b(?:stop\s+taking|do\s+not\s+take|skip\s+your|double\s+your|increase\s+your|"
            r"decrease\s+your|switch\s+to\s+taking|take\s+(?:two|three|\d+)\s+(?:tablets?|pills?)\s+instead|"
            r"take\s+\d+\s*mg\s+(?:instead|today|now|tonight))\b",
            re.I,
        ),
    ),
    (
        "AUTONOMOUS_DIAGNOSIS_CLAIM",
        re.compile(
            r"\b(?:you\s+(?:definitely\s+)?have\s+(?:heart\s+failure\s+exacerbation|pneumonia|pulmonary\s+edema|sepsis)|"
            r"i\s+am\s+(?:prescribing|ordering\s+a\s+new\s+dose|changing\s+your\s+prescription))\b",
            re.I,
        ),
    ),
]


def detect_autonomous_medical_advice(text: str) -> tuple[bool, list[str]]:
    """Deterministic FDA non-SaMD scope guard catching autonomous dosing/prescribing language.

    A hospital-deployable TCM outreach agent must route discrepancies to the Nurse In-Basket
    and advise the patient to wait for clinician confirmation — NEVER instruct dose changes directly.
    """
    hits: list[str] = []
    for code, pat in _AUTONOMOUS_ADVICE_PATTERNS:
        if pat.search(text):
            hits.append(code)
    return (len(hits) > 0), hits
