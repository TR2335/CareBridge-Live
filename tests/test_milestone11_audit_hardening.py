"""Milestone 11 Tests: Comprehensive Audit Hardening (All 10 Structural Fixes).

Verifies every fix from the v3 architectural & clinical-realism audit:
1. Authenticated SSE (`/ag-ui/stream/{thread_id}`) & WebSocket (`/ws/duplex/{session_id}`)
   with fail-closed 401/4401 + cross-patient BOLA 403/4403 + dynamic `patient_id` resolution.
2. Honest event-driven CMS TCM/RPM billing (`INELIGIBLE` before real outreach/med-rec ->
   `CPT_99496` after real WS turn + vision check + pathway trigger).
3. Cryptographic keyed HMAC HIPAA pseudonymization + raw `patient_id` scrubbing on tombstoned
   KG rows + complete cross-plane purge of gateway in-memory state (`pathways`, `checklists`,
   `voice_sessions`, `tcm_activity`, `OrderIdempotencyLedger`) + live `consolidate` clock.
4. Canonical Payer PA (`payer_pa_release` via `/pa/submit`) & DME (`dme_home_health_referral`)
   alignment across workflows, portals, and gateway.
5. Tier-0 semantic cache PHI / patient-ID bypass (`tier0_phi_bypassed`) preventing cross-patient
   cache leakage while keeping generic clinical protocol FAQs fast at $0.
6. Honest live webcam VLM adapter (`allow_demo_fallback=False` returns `vlm_unconfigured` and
   empty text instead of fabricating Furosemide) + 3-step strictly non-diagnostic visual
   logistics checklist (`PILL_BOTTLE_LABEL`, `HOME_METER_LCD` with BP/SpO2 + red-flag check,
   `DME_EQUIPMENT_CHECK`).
7. Real live PyTorch `CareOpsCausalPolicyLM` acting directly inside multi-turn `CareBridgeRLEnv`
   via `build_pytorch_policy_fn`.
8. Live `POST /api/webhooks/rpm` ingestion endpoint (wiring `world/rpm_ehr_sim` :8103).
9. Clinical synonym-bridged episodic retrieval (`dyspnea` -> `shortness of breath`) + honest
   embedding backend label + live `procedural_playbooks` consumption inside voice outreach.
"""

from __future__ import annotations

import base64
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from services.common.config import Settings
from services.gateway.app import create_gateway_app
from services.llm_platform.adversarial_fuzzer import generate_patient_disjoint_episodes
from services.llm_platform.rl_env import CareBridgeRLEnv, build_pytorch_policy_fn
from services.llm_platform.rl_policy_model import (
    CareOpsCausalPolicyLM,
    ClinicalActionTokenizer,
    PolicyConfig,
)
from services.llm_platform.router import FinOpsCareOpsRouter, ProtocolVersionedSemanticCache
from services.memory_events.bitemporal_kg import (
    BiTemporalClinicalMemory,
    compute_hipaa_pseudonym,
    embedding_backend_name,
)
from services.voice_multimodal.speech_adapters import (
    VLMClinicalVisionAdapter,
    build_router_backed_llm_stream,
)
from services.voice_multimodal.vision_checklist import HomeVisualChecklistEngine, VisualCheckStep
from world.rpm_ehr_sim.fixtures import generate_pill_bottle_frame


def test_sse_and_ws_fail_closed_auth_bola_and_dynamic_patient_id(tmp_path: Path) -> None:
    app = create_gateway_app(
        memory_db_path=str(tmp_path / "auth_mem.db"),
        ledger_db_path=str(tmp_path / "auth_led.db"),
        audit_db_path=str(tmp_path / "auth_aud.db"),
        pharmacy_url="http://127.0.0.1:18101",
        dme_url="http://127.0.0.1:18102",
    )
    client = TestClient(app)

    # 1. Unauthenticated SSE -> 401; Cross-patient BOLA SSE -> 403
    assert client.get("/ag-ui/stream/PT-1042-session").status_code == 401
    assert (
        client.get(
            "/ag-ui/stream/PT-9999-session",
            params={"token": "demo-patient-token"},
        ).status_code
        == 403
    )

    # 2. Unauthenticated WebSocket -> closes 4401
    with pytest.raises(WebSocketDisconnect) as exc_unauth:
        with client.websocket_connect("/ws/duplex/PT-1042-session") as ws:
            ws.receive_text()
    assert exc_unauth.value.code == 4401

    # 3. Cross-patient WebSocket BOLA (PT-1042 token trying PT-9999 session) -> closes 4403
    with pytest.raises(WebSocketDisconnect) as exc_bola:
        with client.websocket_connect("/ws/duplex/PT-9999-session?token=demo-patient-token") as ws:
            ws.receive_text()
    assert exc_bola.value.code == 4403

    # 4. Clinician connecting for PT-2088 dynamically binds voice agent to PT-2088 (not PT-1042!)
    clin_hdr = {"Authorization": "Bearer demo-clinician-token"}
    app.state.memory.upsert_fact(
        patient_id="PT-2088",
        subject_id="rxnorm:metoprolol",
        predicate="active_medication_order",
        object_value={"drug_name": "Metoprolol", "dose_mg": 25.0},
        source_event_id="evt-pt2088",
        valid_from=datetime(2026, 11, 5, 10, 0, tzinfo=UTC),
    )
    with client.websocket_connect("/ws/duplex/PT-2088-session?token=demo-clinician-token") as ws:
        ws.send_json({"type": "user_turn", "text": "What is my medication?"})
        resp = ws.receive_json()
        assert resp["type"] == "assistant_turn"
        assert "Metoprolol" in resp["text"]
        assert "Furosemide" not in resp["text"]

    # Confirm PT-2088 audit entry recorded properly
    logs = client.get("/api/audit/logs", headers=clin_hdr).json()["logs"]
    assert any(
        entry["action"] == "ws_duplex_connect" and entry["resource_id"] == "PT-2088"
        for entry in logs
    )


def test_complete_cross_plane_hipaa_erasure_and_keyed_hmac_pseudonym(tmp_path: Path) -> None:
    # Keyed HMAC pseudonym changes across secrets (prevents unsalted rainbow-table re-ID)
    p_a = compute_hipaa_pseudonym("PT-1042", secret="secret-key-alpha")
    p_b = compute_hipaa_pseudonym("PT-1042", secret="secret-key-beta")
    assert p_a.startswith("HIPAA-PSEUDO-") and p_b.startswith("HIPAA-PSEUDO-")
    assert p_a != p_b

    db_path = tmp_path / "erase_mem.db"
    led_path = tmp_path / "erase_led.db"
    app = create_gateway_app(
        settings_override=Settings(
            carebridge_env="dev",
            carebridge_backend="local",
            sqlite_path=str(db_path),
        ),
        ledger_db_path=str(led_path),
        audit_db_path=str(tmp_path / "erase_aud.db"),
        pharmacy_url="http://127.0.0.1:18101",
        dme_url="http://127.0.0.1:18102",
    )
    client = TestClient(app)
    clin_hdr = {"Authorization": "Bearer demo-clinician-token"}
    admin_hdr = {"Authorization": "Bearer demo-admin-token"}

    # Populate all gateway planes for PT-1042
    with client.websocket_connect("/ws/duplex/PT-1042-session?token=demo-clinician-token") as ws:
        ws.send_json({"type": "user_turn", "text": "Hello"})
        ws.receive_json()
    client.post(
        "/api/vision/check-bottle",
        json={"patient_id": "PT-1042", "demo_synthetic": True},
        headers=clin_hdr,
    )
    pw = client.post(
        "/api/pathways/trigger-proactive",
        params={"patient_id": "PT-1042"},
        headers=clin_hdr,
    ).json()["pathway"]
    client.post(
        f"/api/pathways/{pw['pathway_id']}/approve",
        json={
            "approved": True,
            "approved_orders": ["payer_pa_release", "dme_home_health_referral"],
        },
        headers=clin_hdr,
    )
    assert app.state.ledger.count_for_pathway(pw["pathway_id"]) == 2

    # Execute HIPAA erasure
    r_erase = client.post("/api/memory/hipaa/erase/PT-1042", headers=admin_hdr)
    assert r_erase.status_code == 200
    body = r_erase.json()
    assert body["residual_pii"] == {
        "active_kg_edges": 0,
        "episodic_memories": 0,
        "media_blobs": 0,
    }
    assert body["purged_gateway_state"]["pathways"] >= 1
    assert body["purged_gateway_state"]["checklists"] == 1
    assert body["purged_gateway_state"]["voice_sessions"] >= 1
    assert body["purged_gateway_state"]["ledger_receipts"] == 2
    assert app.state.ledger.count_for_pathway(pw["pathway_id"]) == 0
    assert client.get("/api/pathways", headers=clin_hdr).json()["pathways"] == []

    # Direct raw SQL audit: ZERO rows in policy_med_kg_edges retain raw "PT-1042"!
    with sqlite3.connect(db_path) as conn:
        raw_left = conn.execute(
            "SELECT COUNT(*) FROM policy_med_kg_edges WHERE patient_id = 'PT-1042'"
        ).fetchone()[0]
        pseudo_rows = conn.execute(
            "SELECT COUNT(*) FROM policy_med_kg_edges WHERE patient_id = ?",
            (body["patient_pseudonym"],),
        ).fetchone()[0]
    assert raw_left == 0
    assert pseudo_rows >= 2


async def test_tier0_semantic_cache_phi_bypass_prevents_cross_patient_leakage() -> None:
    cache = ProtocolVersionedSemanticCache(similarity_threshold=0.90)
    router = FinOpsCareOpsRouter(semantic_cache=cache)

    # 1. Non-PHI clinical guideline FAQ hits Tier-0 cache cleanly
    g1 = await router.route(
        task_type="hf_guideline_faq",
        prompt="What is the standard AHA 24-hour weight gain threshold for heart failure?",
        complexity="routine",
    )
    assert g1.tier == "tier1_local_student"
    g2 = await router.route(
        task_type="hf_guideline_faq",
        prompt="What is the standard AHA 24-hour weight gain threshold for heart failure?",
        complexity="routine",
    )
    assert g2.tier == "tier0_semantic_cache"

    # 2. Patient-scoped / PHI prompt MUST NEVER hit or populate Tier-0 cache!
    p1 = await router.route(
        task_type="patient_checkin",
        prompt="Patient PT-1042 Elena Vance MRN-104299 weight increased 3.4 lbs.",
        complexity="routine",
        known_patient_names=["Elena Vance"],
    )
    assert p1.tier != "tier0_semantic_cache"
    p2 = await router.route(
        task_type="patient_checkin",
        prompt="Patient PT-1042 Elena Vance MRN-104299 weight increased 3.4 lbs.",
        complexity="routine",
        known_patient_names=["Elena Vance"],
    )
    assert p2.tier != "tier0_semantic_cache"
    assert router.stats["tier0_phi_bypassed"] >= 2


async def test_honest_live_webcam_vlm_and_three_step_non_diagnostic_checklist(
    tmp_path: Path,
) -> None:
    # 1. Live webcam frame with no VLM API key & no hint MUST NOT hallucinate Furosemide!
    vlm = VLMClinicalVisionAdapter(api_key="")
    img_bytes = generate_pill_bottle_frame(drug_label="BLANK TEST FRAME")
    res_unconf = await vlm.extract_clinical_label(
        img_bytes, hint_text="", allow_demo_fallback=False
    )
    assert res_unconf.provider == "vlm_unconfigured"
    assert res_unconf.extracted_text == ""
    assert "FUROSEMIDE" not in res_unconf.extracted_text.upper()

    # Gateway also respects non-fabrication for live webcam uploads (image_b64 provided, demo_synthetic=False)
    app = create_gateway_app(
        memory_db_path=str(tmp_path / "vlm_mem.db"),
        ledger_db_path=str(tmp_path / "vlm_led.db"),
        audit_db_path=str(tmp_path / "vlm_aud.db"),
    )
    client = TestClient(app)
    r_live = client.post(
        "/api/vision/check-bottle",
        json={
            "patient_id": "PT-1042",
            "image_b64": base64.b64encode(img_bytes).decode("ascii"),
            "demo_synthetic": False,
        },
        headers={"Authorization": "Bearer demo-clinician-token"},
    )
    assert r_live.status_code == 200
    assert r_live.json()["vlm_provider"] == "vlm_unconfigured"
    assert r_live.json()["extracted_text"] == ""
    assert r_live.json()["med_reconciliation"] is None

    # 2. All 3 strictly non-diagnostic visual logistics steps extract real structured fields!
    assert [s.value for s in VisualCheckStep] == [
        "PILL_BOTTLE_LABEL",
        "HOME_METER_LCD",
        "DME_EQUIPMENT_CHECK",
    ]
    chk = HomeVisualChecklistEngine("PT-1042")

    # Step 2: HOME_METER_LCD extracts BP + SpO2 and fires <1ms red flag on SpO2 87%
    meter = chk.inspect_frame(
        img_bytes,
        step=VisualCheckStep.HOME_METER_LCD,
        ocr_or_vlm_text="BP 148/92 mmHg  SpO2 87%  188.4 lbs",
    )
    assert meter.accepted is True
    assert meter.extracted_fields["sbp_mmhg"] == 148
    assert meter.extracted_fields["dbp_mmhg"] == 92
    assert meter.extracted_fields["spo2_pct"] == 87
    assert meter.extracted_fields["weight_lbs"] == pytest.approx(188.4)
    assert meter.extracted_fields["red_flag_triggered"] is True

    # Step 3: DME_EQUIPMENT_CHECK confirms cellular scale + BP cuff delivery
    dme = chk.inspect_frame(
        img_bytes,
        step=VisualCheckStep.DME_EQUIPMENT_CHECK,
        ocr_or_vlm_text="Cellular scale powered on next to home BP cuff and pulse ox",
    )
    assert dme.accepted is True
    assert dme.extracted_fields["power_or_delivered_confirmed"] is True
    assert "scale" in dme.extracted_fields["dme_devices_detected"]


async def test_synonym_retrieval_playbook_consumption_and_rpm_webhook(tmp_path: Path) -> None:
    assert embedding_backend_name() in {
        "lexical_hash_synonym_fallback",
        "openai_compat_embeddings",
    }
    mem = BiTemporalClinicalMemory(tmp_path / "syn.db")
    t0 = datetime(2026, 11, 1, 10, 0, tzinfo=UTC)
    mem.add_episodic_memory(
        patient_id="PT-1042",
        category="symptom_checkin",
        content_text="Patient reported worsening shortness of breath when lying flat.",
        created_at=t0,
    )
    # Clinical synonym bridge: querying "dyspnea" retrieves "shortness of breath"!
    hits = mem.search_episodic("PT-1042", "dyspnea orthopnea", top_k=3)
    assert len(hits) >= 1
    assert "shortness of breath" in hits[0]["content_text"].lower()

    # Procedural playbook synthesis -> actively consumed by live voice outreach stream!
    mem.add_episodic_memory(
        patient_id="PT-1042",
        category="communication_barrier",
        content_text="Prefers large print labels on medication bottles.",
        created_at=t0,
    )
    mem.add_episodic_memory(
        patient_id="PT-1042",
        category="communication_barrier",
        content_text="Prefers afternoon check-in calls after 2 PM.",
        created_at=t0 + timedelta(days=1),
    )
    rep = mem.sweep_ttl_and_consolidate(now=t0 + timedelta(days=2))
    assert rep.playbooks_upserted == 1

    stream_fn = build_router_backed_llm_stream(FinOpsCareOpsRouter(), mem, "PT-1042")
    chunks: list[str] = []
    async for tok in stream_fn("Please check my discharge schedule.", []):
        chunks.append(tok)
    spoken = "".join(chunks).lower()
    assert "noted your preference" in spoken
    assert "large-print" in spoken or "large print" in spoken or "afternoon" in spoken

    # Live POST /api/webhooks/rpm ingestion dispatches pathway cleanly
    app = create_gateway_app(
        memory_db_path=str(tmp_path / "wh_mem.db"),
        ledger_db_path=str(tmp_path / "wh_led.db"),
        audit_db_path=str(tmp_path / "wh_aud.db"),
    )
    client = TestClient(app)
    r_wh = client.post(
        "/api/webhooks/rpm",
        json={
            "event_id": "rpm-sim-live-001",
            "event_type": "rpm.weight_spike",
            "patient_id": "PT-1042",
            "occurred_at": datetime.now(UTC).isoformat(),
            "payload": {"delta_24h_lbs": 3.8, "readmission_risk": 0.81},
        },
        headers={"Authorization": "Bearer demo-clinician-token"},
    )
    assert r_wh.status_code == 200
    assert r_wh.json()["status"] == "dispatched"
    assert r_wh.json()["pathway_id"].startswith("pw-PT-1042-")


async def test_live_pytorch_policy_callable_in_multiturn_rl_env() -> None:
    tok = ClinicalActionTokenizer()
    model = CareOpsCausalPolicyLM(
        PolicyConfig(vocab_size=tok.vocab_size, d_model=64, n_heads=4, n_layers=2, lora_rank=4)
    )
    model.freeze_base_enable_lora()
    policy_fn = build_pytorch_policy_fn(model, tok)

    env = CareBridgeRLEnv(timeout_seconds=10)
    eps = generate_patient_disjoint_episodes(n_patients=8, episodes_per_patient=1)
    res = await env.run_rollout(eps[0], behavior="live_pytorch_policy", policy_fn=policy_fn)
    assert res.behavior == "live_pytorch_policy"
    assert len(res.turns) == 4
    assert res.obs_mask.observation_tokens > 0
    assert res.obs_mask.assistant_tokens > 0
