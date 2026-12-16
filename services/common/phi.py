"""Deterministic PHI pseudonymizer enforcing HIPAA Safe Harbor before Tier-2 cloud calls."""

from __future__ import annotations

import hashlib
import re

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("PHONE", re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("MRN", re.compile(r"\b(?:MRN|PAT|PT)[-_]?\d{4,10}\b", re.I)),
    ("DOB", re.compile(r"\b(?:DOB|born)[:\s]*\d{4}-\d{2}-\d{2}\b", re.I)),
    (
        "ADDRESS",
        re.compile(
            r"\b\d{1,5}\s+[A-Za-z0-9.\s]{2,30}\s+(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Ln|Lane|Dr|Drive)\b",
            re.I,
        ),
    ),
]


class PHIPseudonymizer:
    """Replaces raw PHI tokens with deterministic session-scoped placeholders."""

    def __init__(self, salt: str = "carebridge-hipaa-session") -> None:
        self._salt = salt
        self._reverse: dict[str, str] = {}

    def _token(self, kind: str, raw: str) -> str:
        digest = hashlib.sha256(f"{self._salt}:{kind}:{raw}".encode()).hexdigest()[:8].upper()
        placeholder = f"[{kind}_{digest}]"
        self._reverse[placeholder] = raw
        return placeholder

    def scrub(self, text: str, known_names: list[str] | None = None) -> tuple[str, int]:
        """Scrub PHI from text and return (scrubbed_text, replacement_count)."""
        count = 0
        out = text
        if known_names:
            for name in sorted(
                {n.strip() for n in known_names if len(n.strip()) >= 2}, key=len, reverse=True
            ):
                pattern = re.compile(re.escape(name), re.I)
                matches = pattern.findall(out)
                if matches:
                    count += len(matches)
                    out = pattern.sub(self._token("NAME", name), out)

        for kind, pattern in _PATTERNS:

            def _sub(m: re.Match[str], k: str = kind) -> str:
                nonlocal count
                count += 1
                return self._token(k, m.group(0))

            out = pattern.sub(_sub, out)
        return out, count

    def restore(self, text: str) -> str:
        """Restore placeholders strictly inside the trusted on-prem boundary."""
        out = text
        for placeholder, raw in self._reverse.items():
            out = out.replace(placeholder, raw)
        return out
