"""Composable Pipecat-style multimodal frame primitives for full-duplex voice & video."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


class DuplexState(StrEnum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    THINKING = "THINKING"
    TOOL_WAITING = "TOOL_WAITING"
    SPEAKING = "SPEAKING"
    INTERRUPTED = "INTERRUPTED"


@dataclass(slots=True)
class BaseFrame:
    session_id: str
    timestamp_ms: float


@dataclass(slots=True)
class AudioInputFrame(BaseFrame):
    pcm16_bytes: bytes
    sample_rate_hz: int = 16000


@dataclass(slots=True)
class VideoInputFrame(BaseFrame):
    image_bytes: bytes
    source: str = "patient_camera"
    hint_text: str = ""


@dataclass(slots=True)
class TranscriptFrame(BaseFrame):
    text: str
    is_final: bool = True
    asr_latency_ms: float = 0.0


@dataclass(slots=True)
class BargeInInterruptFrame(BaseFrame):
    cutoff_latency_ms: float
    spoken_prefix: str
    discarded_tail: str


@dataclass(slots=True)
class TTSAudioChunkFrame(BaseFrame):
    clause_index: int
    text_chunk: str
    audio_bytes: bytes
    duration_ms: float


@dataclass(slots=True)
class TurnLatencyWaterfall:
    turn_id: str
    mode: str  # "cascaded" | "native_s2s"
    vad_endpoint_ms: float
    asr_final_ms: float
    redflag_ms: float
    llm_ttft_ms: float
    tts_ttfa_ms: float
    transport_ms: float
    total_ttfa_ms: float
    red_flag_preempted: bool = False
    barge_in_cutoff_ms: float | None = None
    recorded_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "mode": self.mode,
            "vad_endpoint_ms": round(self.vad_endpoint_ms, 2),
            "asr_final_ms": round(self.asr_final_ms, 2),
            "redflag_ms": round(self.redflag_ms, 3),
            "llm_ttft_ms": round(self.llm_ttft_ms, 2),
            "tts_ttfa_ms": round(self.tts_ttfa_ms, 2),
            "transport_ms": round(self.transport_ms, 2),
            "total_ttfa_ms": round(self.total_ttfa_ms, 2),
            "red_flag_preempted": self.red_flag_preempted,
            "barge_in_cutoff_ms": (
                round(self.barge_in_cutoff_ms, 2) if self.barge_in_cutoff_ms is not None else None
            ),
            "recorded_at": self.recorded_at,
        }
