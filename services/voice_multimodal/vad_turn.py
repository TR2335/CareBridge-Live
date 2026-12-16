"""Streaming PCM16 VAD and Smart Turn semantic endpointing."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

_INCOMPLETE_TRAILING_RE = re.compile(
    r"(?:\b(?:and|or|but|so|because|while|when|if|that|the|my|to|for|with|uh|um)\s*$|,\s*$|\.\.\.\s*$)",
    re.I,
)
_COMPLETE_END_RE = re.compile(r"[.?!。？！]\s*$")


@dataclass(slots=True)
class VADDecision:
    is_speech: bool
    rms_energy: float
    sustained_speech_ms: float
    silence_ms: float
    barge_in_ready: bool


class StreamingVAD:
    """Real-time PCM16 VAD tracking sustained speech (>150ms barge-in) and silence endpointing."""

    def __init__(
        self,
        *,
        rms_threshold: float = 0.02,
        barge_in_min_ms: float = 150.0,
        frame_ms: float = 30.0,
    ) -> None:
        self.rms_threshold = rms_threshold
        self.barge_in_min_ms = barge_in_min_ms
        self.frame_ms = frame_ms
        self._sustained_speech_ms = 0.0
        self._silence_ms = 0.0

    def reset(self) -> None:
        self._sustained_speech_ms = 0.0
        self._silence_ms = 0.0

    def process_pcm16(self, pcm16_bytes: bytes) -> VADDecision:
        if not pcm16_bytes:
            return VADDecision(False, 0.0, self._sustained_speech_ms, self._silence_ms, False)
        samples = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0
        is_speech = rms >= self.rms_threshold
        if is_speech:
            self._sustained_speech_ms += self.frame_ms
            self._silence_ms = 0.0
        else:
            self._silence_ms += self.frame_ms
            if self._silence_ms >= 90.0:
                self._sustained_speech_ms = 0.0

        return VADDecision(
            is_speech=is_speech,
            rms_energy=round(rms, 5),
            sustained_speech_ms=self._sustained_speech_ms,
            silence_ms=self._silence_ms,
            barge_in_ready=self._sustained_speech_ms >= self.barge_in_min_ms,
        )


class SmartTurnDetector:
    """2026 Smart-Turn style semantic endpoint detector reducing premature mid-breath cutoffs."""

    def __init__(
        self,
        *,
        fast_silence_ms: float = 280.0,
        hesitation_silence_ms: float = 750.0,
    ) -> None:
        self.fast_silence_ms = fast_silence_ms
        self.hesitation_silence_ms = hesitation_silence_ms

    def is_turn_complete(self, partial_transcript: str, silence_ms: float) -> tuple[bool, float]:
        """Return (is_complete, completion_probability)."""
        text = partial_transcript.strip()
        if not text:
            return False, 0.0
        if _COMPLETE_END_RE.search(text) and silence_ms >= self.fast_silence_ms:
            return True, 0.96
        if _INCOMPLETE_TRAILING_RE.search(text):
            # Hold the turn longer when speaker trails off mid-clause ("and my pulse-ox...")
            complete = silence_ms >= self.hesitation_silence_ms
            return complete, 0.82 if complete else 0.25
        # Short direct utterances ("Yes", "87 percent", "Wait stop")
        if silence_ms >= self.fast_silence_ms + 80.0:
            return True, 0.88
        return False, 0.45
