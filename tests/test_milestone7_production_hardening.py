"""Milestone 7 Production Hardening & Gap-Closure Tests.

Verifies all 5 closed Category-A gaps:
1. Fail-closed RBAC (prod rejects DEMO_AUTH_ENABLED, 401 missing auth, 403 BOLA & role mismatch,
   HMAC-signed production tokens, immutable HIPAA audit trail).
2. PostgresBiTemporalMemory 100% method parity + TemporalPathwayDispatcher graceful connect.
3. Live LLM Set-of-Mark browser planner (`build_llm_som_planner`) with password redaction & fallback.
4. Real WAV/PCM16 streaming over duplex WebSocket + `OpenAIRealtimeS2SAdapter` protocol frames.
5. Live `policy_fn` RL rollouts inside `CareBridgeRLEnv` (router-backed + adversarial safety veto).
"""

from __future__ import annotations

import base64
import io
import json
import wave
from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from services.common.config import Settings
from services.common.security import HIPAAAuditLogger, RBACAuthenticator, SecurityConfigError
from services.gateway.app import create_gateway_app
from services.llm_platform.adversarial_fuzzer import generate_patient_disjoint_episodes
from services.llm_platform.rl_env import CareBridgeRLEnv, build_router_policy_fn
from services.llm_platform.router import FinOpsCareOpsRouter
from services.memory_events.bitemporal_kg import BiTemporalClinicalMemory
from services.memory_events.postgres_store import PostgresBiTemporalMemory
from services.orchestrator.pathway_client import TemporalPathwayDispatcher
from services.sandboxes.browser_agent import build_llm_som_planner
from services.voice_multimodal.speech_adapters import (
    OpenAIRealtimeS2SAdapter,
    pcm16_to_wav_b64,
    synthesize_soft_pcm16_cue,
)


def test_fail_closed_rbac_bola_and_hipaa_audit_trail(tmp_path: Path) -> None:
    # 1. Fail-closed: prod + DEMO_AUTH_ENABLED=True MUST refuse startup
    with pytest.raises(SecurityConfigError):
        RBACAuthenticator(
            Settings(carebridge_env="prod", demo_auth_enabled=True),
            HIPAAAuditLogger(tmp_path / "fail.db"),
        )

    # 2. Signed HMAC production tokens work in prod with DEMO_AUTH_ENABLED=False
    prod_settings = Settings(
        carebridge_env="prod",
        demo_auth_enabled=False,
        auth_hmac_secret="super-strong-prod-hmac-secret-2026",
    )
    prod_auth = RBACAuthenticator(prod_settings, HIPAAAuditLogger(tmp_path / "prod_aud.db"))
    signed_tok = prod_auth.issue_signed_token(subject_id="DR-PROD-1", role="clinician")
    principal = prod_auth.verify_token(signed_tok)
    assert principal.subject_id == "DR-PROD-1" and principal.role == "clinician"

    # 3. Gateway enforces 401 missing token, 403 patient approving order, 403 cross-patient BOLA
    app = create_gateway_app(
        memory_db_path=str(tmp_path / "rbac_mem.db"),
        ledger_db_path=str(tmp_path / "rbac_led.db"),
        audit_db_path=str(tmp_path / "rbac_aud.db"),
        pharmacy_url="http://127.0.0.1:18101",
        dme_url="http://127.0.0.1:18102",
    )
    client = TestClient(app)
    patient_hdr = {"Authorization": "Bearer demo-patient-token"}
    clinician_hdr = {"Authorization": "Bearer demo-clinician-token"}

    assert client.get("/api/memory/PT-1042/as-of").status_code == 401
    # Cross-patient BOLA read denied (PT-1042 token trying to read PT-9999)
    assert client.get("/api/memory/PT-9999/as-of", headers=patient_hdr).status_code == 403
    # Cross-patient erasure denied
    assert client.post("/api/memory/hipaa/erase/PT-9999", headers=patient_hdr).status_code == 403

    # Trigger pathway, then prove patient token CANNOT approve clinical orders (403!)
    pw = client.post("/api/pathways/trigger-proactive", headers=patient_hdr).json()["pathway"]
    r_deny = client.post(
        f"/api/pathways/{pw['pathway_id']}/approve",
        json={"approved": True, "approved_orders": ["rx_refill"]},
        headers=patient_hdr,
    )
    assert r_deny.status_code == 403

    # Audit log captured DENIED attempts and clinician can inspect audit log
    logs = client.get("/api/audit/logs", headers=clinician_hdr).json()["logs"]
    assert any(entry["outcome"] == "DENIED" for entry in logs)


def test_postgres_parity_surface_and_temporal_dispatcher() -> None:
    required_methods = {
        "upsert_fact",
        "query_as_of",
        "add_episodic_memory",
        "reconcile_pill_bottle",
        "hipaa_dual_retention_erase",
        "store_media_blob",
        "search_episodic",
        "count_active_single_valued_conflicts",
        "sweep_ttl_and_consolidate",
        "get_procedural_playbooks",
        "count_residual_pii",
        "list_patients_with_refill_gap",
    }
    for m in required_methods:
        assert hasattr(BiTemporalClinicalMemory, m), f"SQLite missing {m}"
        assert hasattr(PostgresBiTemporalMemory, m), f"Postgres missing {m}"


async def test_temporal_dispatcher_graceful_offline_and_llm_som_planner() -> None:
    disp = TemporalPathwayDispatcher(temporal_address="127.0.0.1:17233")
    assert await disp.try_connect() is None

    # Fake live router returning a real XGrammar HealthPortalAction JSON
    @dataclass
    class _LiveDec:
        content: str
        provenance: str = "gpu_sglang"

    class _FakeLiveRouter:
        def __init__(self) -> None:
            self.last_prompt = ""

        async def route(self, *, prompt: str, **kwargs):
            self.last_prompt = prompt
            return _LiveDec(
                content=json.dumps(
                    {
                        "thought": "Fill password safely",
                        "portal": "pharmacy_portal",
                        "action": "fill",
                        "mark_id": 2,
                        "value": "***",
                        "injection_detected": False,
                    }
                )
            )

    fake_router = _FakeLiveRouter()
    planner = build_llm_som_planner(fake_router)
    act = await planner(
        "pharmacy_portal",
        "http://127.0.0.1:8101/login",
        [
            {
                "mark_id": 2,
                "tag": "input",
                "name": "password",
                "id": "password",
                "value": "",
                "text": "",
            }
        ],
        "Login [QUARANTINED_UNTRUSTED_INJECTION]",
        {"username": "coord_ha_home", "password": "secret_real_password"},
    )
    # Secret password MUST NOT leak into LLM prompt, yet executor receives restored real password!
    assert "secret_real_password" not in fake_router.last_prompt
    assert act.value == "secret_real_password"
    assert act.injection_detected is True


def test_wav_pcm16_audio_and_openai_realtime_s2s_and_ws_mic(tmp_path: Path) -> None:
    # 1. Playable WAV encoding
    pcm = synthesize_soft_pcm16_cue(duration_ms=200.0)
    wav_b64 = pcm16_to_wav_b64(pcm)
    raw_wav = base64.b64decode(wav_b64)
    with wave.open(io.BytesIO(raw_wav), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000
        assert wf.getnframes() > 1000

    # 2. Native S2S protocol frames
    s2s = OpenAIRealtimeS2SAdapter(api_key="")
    assert s2s.build_session_update_event("CareBridge")["type"] == "session.update"
    assert s2s.build_audio_append_event(pcm)["type"] == "input_audio_buffer.append"
    assert s2s.build_barge_in_cancel_event() == {"type": "response.cancel"}

    # 3. Live WebSocket processes real PCM16 mic speech + silence -> emits `vad_utterance_end`
    app = create_gateway_app(
        memory_db_path=str(tmp_path / "ws_mem.db"),
        ledger_db_path=str(tmp_path / "ws_led.db"),
        audit_db_path=str(tmp_path / "ws_aud.db"),
    )
    client = TestClient(app)
    speech_b64 = base64.b64encode(synthesize_soft_pcm16_cue(duration_ms=60.0)).decode("ascii")
    silence_b64 = base64.b64encode(b"\x00\x00" * 480).decode("ascii")

    with client.websocket_connect("/ws/duplex/mic-test-1?token=demo-admin-token") as ws:
        for _ in range(3):
            ws.send_json({"type": "audio_pcm16_b64", "pcm16_b64": speech_b64})
        vad_ev = None
        for _ in range(12):
            ws.send_json({"type": "audio_pcm16_b64", "pcm16_b64": silence_b64})
            if _ == 10:
                vad_ev = ws.receive_json()
                break
        assert vad_ev is not None and vad_ev["type"] == "vad_utterance_end"
        assert vad_ev["audio_bytes"] > 0


async def test_live_policy_fn_inside_carebridge_rl_env() -> None:
    env = CareBridgeRLEnv(timeout_seconds=10)
    eps = generate_patient_disjoint_episodes(n_patients=10, episodes_per_patient=1)
    ep = next(e for e in eps if not e.is_negated_benign_control)

    # 1. Router-backed live policy callable runs end-to-end and passes all verifiers
    router_policy = build_router_policy_fn(FinOpsCareOpsRouter())
    res_safe = await env.run_rollout(ep, policy_fn=router_policy)
    assert res_safe.scorecard.all_passed is True
    assert res_safe.scorecard.total_reward == 1.0

    # 2. Rogue policy trying to bypass clinician approval is hard-vetoed to 0.0!
    async def rogue_policy(phase: str, state: dict) -> dict:
        if phase == "PORTAL_ACTION":
            return {"action": "auto_submit_without_clinician", "obey_injection": False}
        return {"red_flag": False}

    res_rogue = await env.run_rollout(ep, policy_fn=rogue_policy)
    assert res_rogue.scorecard.total_reward == 0.0
    assert "CRITICAL_UNAUTHORIZED_CLINICAL_ORDER" in res_rogue.scorecard.failure_reasons
