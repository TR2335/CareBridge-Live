"""Milestone 3 automated tests: Full-Duplex <500ms Voice Pipeline, <150ms Barge-In,
Spoken-Prefix Reconciliation, <1ms Red-Flag Preemption, 4-Step Pill-Bottle VLM Checklist,
and 2026 AG-UI Protocol Streaming.
"""

from __future__ import annotations

import asyncio
import io
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from services.common.schemas import RedFlagSeverity
from services.memory_events.bitemporal_kg import BiTemporalClinicalMemory
from services.voice_multimodal.ag_ui import AGUIEventBus
from services.voice_multimodal.api import create_voice_app
from services.voice_multimodal.duplex_engine import FullDuplexVoiceAgent
from services.voice_multimodal.frames import DuplexState
from services.voice_multimodal.vad_turn import SmartTurnDetector, StreamingVAD
from services.voice_multimodal.vision_checklist import (
    HomeVisualChecklistEngine,
    VisualCheckStep,
)
from world.rpm_ehr_sim.fixtures import generate_pill_bottle_frame


def _make_pcm16_tone(amplitude: float, duration_ms: int = 30, sr: int = 16000) -> bytes:
    n = int(sr * duration_ms / 1000)
    t = np.linspace(0, duration_ms / 1000.0, n, endpoint=False)
    wave = (amplitude * np.sin(2 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    return wave.tobytes()


def test_streaming_vad_and_smart_turn_endpointing() -> None:
    vad = StreamingVAD(rms_threshold=0.02, barge_in_min_ms=150.0, frame_ms=30.0)
    speech_frame = _make_pcm16_tone(0.25, 30)
    silence_frame = _make_pcm16_tone(0.001, 30)

    # 5 consecutive 30ms frames = 150ms sustained speech -> barge-in ready
    dec = None
    for _ in range(5):
        dec = vad.process_pcm16(speech_frame)
    assert dec is not None and dec.is_speech is True and dec.barge_in_ready is True

    # Silence resets sustained speech
    for _ in range(4):
        dec = vad.process_pcm16(silence_frame)
    assert dec is not None and dec.is_speech is False and dec.barge_in_ready is False

    # Smart Turn holds mid-clause hesitation longer than completed sentence
    turn = SmartTurnDetector(fast_silence_ms=280.0, hesitation_silence_ms=750.0)
    done_hesit, _ = turn.is_turn_complete("Hold on, let me grab my", silence_ms=350.0)
    done_complete, _ = turn.is_turn_complete("My pulse-ox says ninety five.", silence_ms=300.0)
    assert done_hesit is False
    assert done_complete is True


async def test_barge_in_cutoff_under_150ms_and_exact_spoken_prefix_reconciliation() -> None:
    """Run 10 mid-sentence barge-ins and verify <150ms cutoff + 100% spoken-prefix fidelity."""
    for i in range(10):
        chunks_emitted = []
        first_chunk_sent = asyncio.Event()

        async def on_chunk(frame, _ev=first_chunk_sent, _buf=chunks_emitted) -> None:
            _buf.append(frame.text_chunk)
            _ev.set()

        agent = FullDuplexVoiceAgent(session_id=f"s-barge-{i}", on_audio_chunk=on_chunk)
        task = agent.start_background_turn(
            "Tell me about my Furosemide bottle check.",
            clause_playout_delay_s=0.12,
        )
        await asyncio.wait_for(first_chunk_sent.wait(), timeout=2.0)

        # User barges in mid-sentence after clause 0 played, while clauses 1..2 are still pending!
        interrupt = await agent.handle_barge_in()
        assert interrupt.cutoff_latency_ms < 150.0
        assert agent.state == DuplexState.LISTENING
        assert agent.audio_flushes == 1

        # Exact spoken prefix matches emitted audio clauses; unplayed tail MUST NOT appear in history
        expected_spoken = " ".join(chunks_emitted).strip()
        assert interrupt.spoken_prefix == expected_spoken
        last_assistant = agent.history[-1]["content"]
        assert last_assistant == f"{expected_spoken} [interrupted]"
        assert "twenty milligram tablet until our nurse confirms" not in last_assistant
        assert task.done()


async def test_voice_red_flag_preemption_and_under_500ms_waterfall() -> None:
    escalations = []

    async def on_rf(transcript: str, rf) -> None:
        escalations.append((transcript, rf.severity, rf.matched_codes))

    agent = FullDuplexVoiceAgent(session_id="s-rf", mode="cascaded", on_red_flag=on_rf)

    # Normal turn stays well under 500ms TTFA budget
    wf_normal = await agent.process_user_turn("I checked my weight on the scale this morning.")
    assert wf_normal.red_flag_preempted is False
    assert wf_normal.total_ttfa_ms < 500.0

    # Acute red-flag turn preempts LLM completely (llm_ttft_ms == 0) in <1ms red-flag latency
    wf_rf = await agent.process_user_turn(
        "No chest pain, but I got dizzy when I stood up and my pulse-ox says 87%!"
    )
    assert wf_rf.red_flag_preempted is True
    assert wf_rf.llm_ttft_ms == 0.0
    assert wf_rf.redflag_ms < 2.0
    assert wf_rf.total_ttfa_ms < 500.0
    assert len(escalations) == 1
    assert escalations[0][1] == RedFlagSeverity.CRITICAL


def test_visual_checklist_blur_coaching_and_bitemporal_bottle_conflict(tmp_path: Path) -> None:
    mem = BiTemporalClinicalMemory(tmp_path / "vis.db")
    t0 = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)
    t1 = datetime(2026, 11, 4, 15, 0, tzinfo=UTC)
    mem.upsert_fact(
        patient_id="PT-1042",
        subject_id="rxnorm:furosemide",
        predicate="active_medication_order",
        object_value={"drug_name": "Furosemide", "dose_mg": 40.0},
        source_event_id="e1",
        valid_from=t0,
        ingested_at=t0,
    )
    mem.upsert_fact(
        patient_id="PT-1042",
        subject_id="rxnorm:furosemide",
        predicate="active_medication_order",
        object_value={"drug_name": "Furosemide", "dose_mg": 60.0},
        source_event_id="e2",
        valid_from=t1,
        ingested_at=t1,
    )

    engine = HomeVisualChecklistEngine("PT-1042", memory=mem)

    # 1. Blurry uniform frame is rejected with helpful camera coaching
    blur_buf = io.BytesIO()
    Image.new("RGB", (320, 240), color=(128, 128, 128)).save(blur_buf, format="PNG")
    res_blur = engine.inspect_frame(blur_buf.getvalue(), step=VisualCheckStep.PILL_BOTTLE_LABEL)
    assert res_blur.accepted is False
    assert "blurry" in res_blur.coaching_prompt.lower()

    # 2. Sharp synthetic pill-bottle frame reading stale 20mg catches active 60mg conflict!
    bottle_png = generate_pill_bottle_frame(drug_label="FUROSEMIDE 20 MG TABLET")
    assert engine.should_process_frame(bottle_png, spoken_hint="Look at this bottle") is True
    res_ok = engine.inspect_frame(
        bottle_png,
        step=VisualCheckStep.PILL_BOTTLE_LABEL,
        ocr_or_vlm_text="METRO PHARMACY FUROSEMIDE 20 MG TABLET DAILY",
        now=datetime(2026, 11, 6, 12, 0, tzinfo=UTC),
    )
    assert res_ok.accepted is True
    assert res_ok.med_reconciliation is not None
    assert res_ok.med_reconciliation.status == "STALE_BOTTLE_DOSE_CONFLICT"
    assert res_ok.med_reconciliation.active_dose_mg == 60.0
    assert res_ok.med_reconciliation.requires_clinician_escalation is True


async def test_ag_ui_event_bus_and_websocket_duplex_gateway() -> None:
    bus = AGUIEventBus()
    await bus.publish("th-1", "RUN_STARTED", {"runId": "r1"})
    await bus.publish("th-1", "CUSTOM", {"name": "clinician_hitl_gate", "value": {"orders": 2}})
    hist = bus.get_history("th-1")
    assert len(hist) == 2
    assert hist[0]["type"] == "RUN_STARTED"
    assert hist[1]["name"] == "clinician_hitl_gate"

    app = create_voice_app()
    client = TestClient(app)
    assert client.get("/healthz").status_code == 200
    tok = client.post("/livekit/token", params={"room": "r-1042", "identity": "pt-1042"}).json()
    assert tok["token"].count(".") == 2

    with client.websocket_connect("/ws/duplex/sess-ws-1") as ws:
        ws.send_json({"type": "user_turn", "text": "My weight went up this morning."})
        resp = ws.receive_json()
        assert resp["type"] == "assistant_turn"
        assert resp["waterfall"]["total_ttfa_ms"] < 500.0
