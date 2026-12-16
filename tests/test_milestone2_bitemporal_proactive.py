"""Milestone 2 automated tests: Bi-Temporal Clinical Memory, Conflict Resolution,
HIPAA Dual-Retention Forgetting, and Proactive Event-Driven Dispatch.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from services.common.schemas import MedicationBottleObservation, RPMEvent
from services.memory_events.api import create_memory_app
from services.memory_events.bitemporal_kg import BiTemporalClinicalMemory
from services.memory_events.proactive_bus import ProactiveEventBus


def test_bitemporal_med_titration_as_of_and_stale_bottle_conflict(tmp_path: Path) -> None:
    mem = BiTemporalClinicalMemory(tmp_path / "mem.db")
    t_oct12 = datetime(2026, 10, 12, 10, 0, tzinfo=UTC)
    t_nov01 = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)
    t_nov04 = datetime(2026, 11, 4, 15, 30, tzinfo=UTC)
    t_nov06 = datetime(2026, 11, 6, 12, 0, tzinfo=UTC)

    # Pre-admission 20mg -> Discharge 40mg -> Cardiologist titration 60mg
    r1 = mem.upsert_fact(
        patient_id="PT-1042",
        subject_id="rxnorm:furosemide",
        predicate="active_medication_order",
        object_value={"drug_name": "Furosemide", "dose_mg": 20.0, "days_supply_remaining": 15},
        source_event_id="evt-pre",
        valid_from=t_oct12,
        ingested_at=t_oct12,
        retention_class="HIPAA_STATUTORY_LOCK",
    )
    r2 = mem.upsert_fact(
        patient_id="PT-1042",
        subject_id="rxnorm:furosemide",
        predicate="active_medication_order",
        object_value={"drug_name": "Furosemide", "dose_mg": 40.0, "days_supply_remaining": 10},
        source_event_id="evt-discharge",
        valid_from=t_nov01,
        ingested_at=t_nov01,
        retention_class="HIPAA_STATUTORY_LOCK",
    )
    r3 = mem.upsert_fact(
        patient_id="PT-1042",
        subject_id="rxnorm:furosemide",
        predicate="active_medication_order",
        object_value={"drug_name": "Furosemide", "dose_mg": 60.0, "days_supply_remaining": 2},
        source_event_id="evt-cardiology",
        valid_from=t_nov04,
        ingested_at=t_nov04,
        retention_class="HIPAA_STATUTORY_LOCK",
    )

    assert r1.conflict_resolved is False
    assert r2.conflict_resolved is True and r2.superseded_edge_id == r1.edge_id
    assert r3.conflict_resolved is True and r3.superseded_edge_id == r2.edge_id
    assert mem.count_active_single_valued_conflicts("PT-1042") == 0

    # Historical as-of Nov 2 MUST return 40mg (not 60mg!)
    nov2_facts = mem.query_as_of(
        "PT-1042",
        world_time=datetime(2026, 11, 2, 12, 0, tzinfo=UTC),
        predicate="active_medication_order",
    )
    assert len(nov2_facts) == 1
    assert nov2_facts[0]["object"]["dose_mg"] == 40.0

    # Current as-of Nov 6 MUST return 60mg
    nov6_facts = mem.query_as_of(
        "PT-1042",
        world_time=t_nov06,
        predicate="active_medication_order",
    )
    assert len(nov6_facts) == 1
    assert nov6_facts[0]["object"]["dose_mg"] == 60.0

    # Patient holds stale 20mg bottle up to WebRTC camera on Nov 6 -> MUST flag conflict!
    obs = MedicationBottleObservation(
        rxnorm_ingredient="furosemide",
        drug_display_name="Furosemide 20mg Tablet",
        dose_mg=20.0,
        frequency="daily",
        bottle_rx_date=t_oct12,
        ocr_confidence=0.96,
    )
    delta = mem.reconcile_pill_bottle("PT-1042", obs, now=t_nov06)
    assert delta.status == "STALE_BOTTLE_DOSE_CONFLICT"
    assert delta.observed_dose_mg == 20.0
    assert delta.active_dose_mg == 60.0
    assert delta.superseded_chain_length == 2
    assert delta.requires_clinician_escalation is True


def test_ttl_expiry_salience_consolidation_and_hipaa_dual_retention_erasure(tmp_path: Path) -> None:
    mem = BiTemporalClinicalMemory(tmp_path / "mem2.db")
    t0 = datetime(2026, 11, 1, 10, 0, tzinfo=UTC)

    # 1. Temporary 14-day visiting nurse authorization (TTL) + statutory order
    mem.upsert_fact(
        patient_id="PT-2088",
        subject_id="auth:visiting_nurse",
        predicate="home_visit_authorization",
        object_value={"visits_allowed": 4},
        source_event_id="evt-auth",
        valid_from=t0,
        expires_at=t0 + timedelta(days=14),
        retention_class="PII_ERASABLE",
    )
    mem.upsert_fact(
        patient_id="PT-2088",
        subject_id="rxnorm:insulin_glargine",
        predicate="active_medication_order",
        object_value={"drug_name": "Insulin Glargine", "dose_mg": 24.0, "days_supply_remaining": 3},
        source_event_id="evt-rx",
        valid_from=t0,
        retention_class="HIPAA_STATUTORY_LOCK",
    )

    # 2. Episodic memories (2 repeated preference episodes + 1 old low-salience chatter)
    mem.add_episodic_memory(
        patient_id="PT-2088",
        category="communication_barrier",
        content_text="Patient struggles reading small print on insulin pen labels; prefers large print.",
        created_at=t0 + timedelta(days=10),
    )
    mem.add_episodic_memory(
        patient_id="PT-2088",
        category="communication_barrier",
        content_text="Prefer afternoon phone calls after 2 PM and larger font instructions.",
        created_at=t0 + timedelta(days=16),
    )
    mem.add_episodic_memory(
        patient_id="PT-2088",
        category="small_talk",
        content_text="Mentioned rainy weather outside.",
        salience_score=0.4,
        created_at=t0 - timedelta(days=20),
    )
    mem.store_media_blob("PT-2088", "camera_frame_png", b"\x89PNG-fake-face-frame")
    mem.store_media_blob("PT-2088", "voice_audio_pcm", b"\x00\x01-fake-voice")

    # Sweep at Day 18 -> visiting nurse TTL expires, small_talk archives, playbook consolidates!
    report = mem.sweep_ttl_and_consolidate(now=t0 + timedelta(days=18))
    assert report.expired_ttl_edges == 1
    assert report.archived_low_salience >= 1
    assert report.playbooks_upserted == 1
    playbooks = mem.get_procedural_playbooks("PT-2088")
    assert playbooks[0]["pattern_key"] == "communication_barrier"
    assert playbooks[0]["evidence_count"] == 2

    # Hybrid semantic search finds insulin communication preference before erasure
    hits_before = mem.search_episodic("PT-2088", "small print insulin labels")
    assert len(hits_before) >= 1

    # 3. HIPAA Dual-Retention Erasure -> 0 residual PII/audio/frames, statutory tombstones preserved!
    receipt = mem.hipaa_dual_retention_erase("PT-2088", reason="patient_revoked_media_consent")
    assert receipt.purged_kg_pii_edges >= 1
    assert receipt.purged_episodic_records == 3
    assert receipt.purged_media_blobs == 2
    assert receipt.preserved_statutory_tombstones >= 2  # insulin statutory lock + erasure audit

    residual = mem.count_residual_pii("PT-2088")
    assert residual == {"active_kg_edges": 0, "episodic_memories": 0, "media_blobs": 0}
    assert mem.search_episodic("PT-2088", "small print insulin labels") == []


async def test_proactive_bus_dedup_flap_suppression_and_refill_watchdog(tmp_path: Path) -> None:
    mem = BiTemporalClinicalMemory(tmp_path / "bus.db")
    launched: list[str] = []

    async def fake_launcher(event: RPMEvent, detail: dict) -> str:
        pid = f"pw-{event.patient_id}-{len(launched) + 1}"
        launched.append(pid)
        return pid

    bus = ProactiveEventBus(mem, pathway_launcher=fake_launcher, flap_cooldown_seconds=300.0)
    t0 = datetime(2026, 11, 6, 14, 0, tzinfo=UTC)

    # 1. Seed medication with 2 days remaining
    res_med = await bus.ingest(
        RPMEvent(
            event_id="evt-med-1",
            event_type="ehr.med_order_updated",
            patient_id="PT-1042",
            occurred_at=t0,
            payload={
                "rxnorm_ingredient": "furosemide",
                "drug_name": "Furosemide 60mg",
                "dose_mg": 60.0,
                "days_supply_remaining": 2,
            },
        )
    )
    assert res_med.status == "memory_updated"

    # 2. RPM weight spike launches proactively in <3000ms
    res_spike = await bus.ingest(
        RPMEvent(
            event_id="evt-w-1",
            event_type="rpm.weight_spike",
            patient_id="PT-1042",
            occurred_at=t0,
            payload={"delta_24h_lbs": 3.4},
        )
    )
    assert res_spike.status == "dispatched"
    assert res_spike.latency_ms < 3000.0
    assert res_spike.pathway_id == "pw-PT-1042-1"

    # 3. Exact duplicate event_id is deduplicated
    res_dup = await bus.ingest(
        RPMEvent(
            event_id="evt-w-1",
            event_type="rpm.weight_spike",
            patient_id="PT-1042",
            occurred_at=t0 + timedelta(seconds=5),
            payload={"delta_24h_lbs": 3.4},
        )
    )
    assert res_dup.status == "deduplicated"

    # 4. Different event_id within 300s cooldown is flap-suppressed
    res_flap = await bus.ingest(
        RPMEvent(
            event_id="evt-w-2",
            event_type="rpm.weight_spike",
            patient_id="PT-1042",
            occurred_at=t0 + timedelta(seconds=45),
            payload={"delta_24h_lbs": 3.5},
        )
    )
    assert res_flap.status == "flap_suppressed"
    assert len(launched) == 1

    # 5. Scheduled Refill-Gap Watchdog proactively dispatches for <=3 days remaining
    cron_results = await bus.run_refill_gap_watchdog(
        max_days_remaining=3, now=t0 + timedelta(hours=1)
    )
    assert len(cron_results) == 1
    assert cron_results[0].status == "dispatched"
    assert len(launched) == 2


def test_memory_fastapi_endpoints(tmp_path: Path) -> None:
    app = create_memory_app(str(tmp_path / "api_mem.db"))
    client = TestClient(app)

    assert client.get("/healthz").status_code == 200
    t_now = datetime(2026, 11, 6, 14, 0, tzinfo=UTC)
    r = client.post(
        "/webhooks/events",
        json={
            "event_id": "evt-api-1",
            "event_type": "ehr.med_order_updated",
            "patient_id": "PT-9001",
            "occurred_at": t_now.isoformat(),
            "payload": {
                "rxnorm_ingredient": "furosemide",
                "dose_mg": 40.0,
                "days_supply_remaining": 2,
            },
        },
    )
    assert r.status_code == 200
    assert r.json()["status"] == "memory_updated"

    r_asof = client.get(
        "/memory/PT-9001/as-of",
        params={"world_time": (t_now + timedelta(hours=1)).isoformat()},
    )
    assert r_asof.status_code == 200
    assert r_asof.json()["facts"][0]["object"]["dose_mg"] == 40.0

    r_erase = client.post("/memory/hipaa/erase/PT-9001")
    assert r_erase.status_code == 200
    assert r_erase.json()["residual_pii"] == {
        "active_kg_edges": 0,
        "episodic_memories": 0,
        "media_blobs": 0,
    }
