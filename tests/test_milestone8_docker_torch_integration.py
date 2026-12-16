"""Milestone 8 Tests: Real PyTorch OPD/CISPO Autograd + Live Docker Postgres/Redis/Sandbox.

- Default test suite runs real PyTorch tensor + `.backward()` verification for
  `torch_opd_reverse_kl_loss` and `torch_cispo_loss` (exact parity with NumPy + zero grad
  leakage onto masked DOM/sandbox observation tokens!).
- `@pytest.mark.integration` tests execute LIVE against:
  1. Real PostgreSQL 16 + `pgvector` container (`PostgresBiTemporalMemory` full lifecycle)
  2. Real Redis 7 container (`RedisStreamsEventAdapter` + `RedisProtocolSemanticCache`)
  3. Real Docker `--network=none --read-only --cap-drop=ALL` `TelemetrySandbox` (`docker_hardened`)
"""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import torch

from services.common.schemas import MedicationBottleObservation, RPMEvent
from services.llm_platform.redis_cache import RedisProtocolSemanticCache
from services.llm_platform.train_lora_grpo import torch_cispo_loss, torch_opd_reverse_kl_loss
from services.llm_platform.verifiers import (
    build_observation_loss_mask,
    compute_cispo_surrogate_loss,
    compute_opd_reverse_kl_loss,
)
from services.memory_events.bitemporal_kg import BiTemporalClinicalMemory
from services.memory_events.postgres_store import PostgresBiTemporalMemory
from services.memory_events.proactive_bus import ProactiveEventBus
from services.memory_events.redis_bus import RedisStreamConfig, RedisStreamsEventAdapter
from services.sandboxes.telemetry_sandbox import TelemetrySandbox
from world.rpm_ehr_sim.fixtures import generate_hf_cgm_bundle


def test_pytorch_opd_and_cispo_exact_parity_and_observation_mask_gradients() -> None:
    """Prove PyTorch OPD & CISPO match NumPy math AND strictly zero gradients on DOM tokens."""
    mask_obj = build_observation_loss_mask([("env_portal_dom", 5), ("assistant_action", 4)])
    mask_list = mask_obj.loss_mask  # [0,0,0,0,0, 1,1,1,1]

    lp_old = [-1.0] * 9
    lp_ref = [-1.0] * 9
    # Extreme async staleness on assistant tokens -> triggers clipping in CISPO!
    lp_new_vals = [-1.0] * 5 + [-0.2, -0.2, -2.5, -2.5]
    adv_vals = [0.0] * 5 + [0.6, 0.4, -0.5, -0.5]

    # --- 1. PyTorch CISPO parity + gradient check ---
    new_lp_t = torch.tensor(lp_new_vals, dtype=torch.float64, requires_grad=True)
    old_lp_t = torch.tensor(lp_old, dtype=torch.float64)
    ref_lp_t = torch.tensor(lp_ref, dtype=torch.float64)
    adv_t = torch.tensor(adv_vals, dtype=torch.float64)
    mask_t = torch.tensor(mask_list, dtype=torch.float64)

    t_loss, t_metrics = torch_cispo_loss(
        new_logprobs=new_lp_t,
        old_logprobs=old_lp_t,
        ref_logprobs=ref_lp_t,
        token_advantages=adv_t,
        loss_mask=mask_t,
        clip_low=0.20,
        clip_high=0.28,
        kl_beta=0.02,
    )
    np_metrics = compute_cispo_surrogate_loss(
        new_logprobs=lp_new_vals,
        old_logprobs=lp_old,
        ref_logprobs=lp_ref,
        token_advantages=adv_vals,
        loss_mask=mask_list,
        clip_low=0.20,
        clip_high=0.28,
        kl_beta=0.02,
    )
    assert float(t_loss.item()) == pytest.approx(np_metrics.surrogate_loss, abs=1e-5)
    assert t_metrics["mean_kl"] == pytest.approx(np_metrics.mean_kl, abs=1e-5)
    assert t_metrics["clip_fraction"] == pytest.approx(1.0, abs=1e-5)

    t_loss.backward()
    assert new_lp_t.grad is not None
    # Masked hostile DOM/sandbox observation tokens MUST have exact 0.0 gradient!
    assert torch.all(new_lp_t.grad[:5] == 0.0)
    # Assistant tokens MUST keep nonzero gradient even though ALL 4 exceeded clip bounds (CISPO!)
    assert torch.all(new_lp_t.grad[5:].abs() > 1e-4)

    # --- 2. PyTorch OPD reverse-KL parity + gradient check ---
    stu_t = torch.tensor(lp_new_vals, dtype=torch.float64, requires_grad=True)
    tea_t = torch.tensor(lp_old, dtype=torch.float64)
    opd_loss = torch_opd_reverse_kl_loss(stu_t, tea_t, mask_t)
    np_opd = compute_opd_reverse_kl_loss(
        student_logprobs=lp_new_vals, teacher_logprobs=lp_old, loss_mask=mask_list
    )
    assert float(opd_loss.item()) == pytest.approx(np_opd.reverse_kl_loss, abs=1e-5)

    opd_loss.backward()
    assert stu_t.grad is not None
    assert torch.all(stu_t.grad[:5] == 0.0)
    assert torch.all(stu_t.grad[5:].abs() > 1e-4)


@pytest.mark.integration
def test_live_docker_postgres_pgvector_bitemporal_full_lifecycle() -> None:
    """Runs PostgresBiTemporalMemory LIVE against a real PostgreSQL 16 + pgvector container."""
    pg_port = os.getenv("TEST_POSTGRES_PORT", "5439")
    db_url = os.getenv(
        "TEST_DATABASE_URL",
        f"postgresql://carebridge:carebridge@127.0.0.1:{pg_port}/carebridge",
    )
    pg = PostgresBiTemporalMemory(db_url)
    pg.init_schema()

    pid = "PT-PG-LIVE-1"
    # Clean slate for repeatable runs
    pg.hipaa_dual_retention_erase(pid, reason="test_preclean")

    t0 = datetime(2026, 10, 12, 9, 0, tzinfo=UTC)
    t1 = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)
    t2 = datetime(2026, 11, 4, 15, 0, tzinfo=UTC)
    t_now = datetime(2026, 11, 6, 12, 0, tzinfo=UTC)

    pg.upsert_fact(
        patient_id=pid,
        subject_id="rxnorm:furosemide",
        predicate="active_medication_order",
        object_value={"drug_name": "Furosemide", "dose_mg": 40.0, "days_supply_remaining": 10},
        source_event_id="pg-e1",
        valid_from=t1,
        ingested_at=t1,
        retention_class="HIPAA_STATUTORY_LOCK",
    )
    r2 = pg.upsert_fact(
        patient_id=pid,
        subject_id="rxnorm:furosemide",
        predicate="active_medication_order",
        object_value={"drug_name": "Furosemide", "dose_mg": 60.0, "days_supply_remaining": 2},
        source_event_id="pg-e2",
        valid_from=t2,
        ingested_at=t2,
        retention_class="HIPAA_STATUTORY_LOCK",
    )
    assert r2.conflict_resolved is True
    assert pg.count_active_single_valued_conflicts(pid) == 0

    # Bi-temporal as-of Nov 2 == 40mg; Nov 6 == 60mg
    assert (
        pg.query_as_of(
            pid,
            world_time=datetime(2026, 11, 2, 12, 0, tzinfo=UTC),
            predicate="active_medication_order",
        )[0]["object"]["dose_mg"]
        == 40.0
    )
    assert (
        pg.query_as_of(pid, world_time=t_now, predicate="active_medication_order")[0]["object"][
            "dose_mg"
        ]
        == 60.0
    )

    # Stale 20mg camera bottle catches active 60mg conflict
    delta = pg.reconcile_pill_bottle(
        pid,
        MedicationBottleObservation(
            rxnorm_ingredient="furosemide",
            drug_display_name="Furosemide 20mg",
            dose_mg=20.0,
            frequency="daily",
            bottle_rx_date=t0,
            ocr_confidence=0.95,
        ),
        now=t_now,
    )
    assert delta.status == "STALE_BOTTLE_DOSE_CONFLICT"

    # Real pgvector cosine search + TTL & playbook consolidation + refill-gap scan
    pg.upsert_fact(
        patient_id=pid,
        subject_id="auth:visiting_nurse",
        predicate="home_visit_authorization",
        object_value={"visits": 4},
        source_event_id="pg-auth",
        valid_from=t1,
        expires_at=t1 + timedelta(days=14),
        retention_class="PII_ERASABLE",
    )
    pg.add_episodic_memory(
        patient_id=pid,
        category="communication_barrier",
        content_text="Patient struggles reading small pill bottle font.",
        created_at=t1,
    )
    pg.add_episodic_memory(
        patient_id=pid,
        category="communication_barrier",
        content_text="Prefers afternoon calls with large print instructions.",
        created_at=t2,
    )
    pg.store_media_blob(pid, "pill_bottle_png", b"\x89PNG-pg-live")

    vec_hits = pg.search_episodic(pid, "small pill bottle font")
    assert len(vec_hits) >= 1
    assert any(
        g["patient_id"] == pid
        for g in pg.list_patients_with_refill_gap(max_days_remaining=3, now=t_now)
    )

    rep = pg.sweep_ttl_and_consolidate(now=t1 + timedelta(days=18))
    assert rep.expired_ttl_edges >= 1
    assert len(pg.get_procedural_playbooks(pid)) >= 1

    # HIPAA dual-retention erasure -> 0 residual PII, statutory tombstones preserved!
    erasure = pg.hipaa_dual_retention_erase(pid, reason="live_pg_test")
    assert erasure.purged_media_blobs == 1
    assert erasure.preserved_statutory_tombstones >= 1
    assert pg.count_residual_pii(pid) == {
        "active_kg_edges": 0,
        "episodic_memories": 0,
        "media_blobs": 0,
    }


@pytest.mark.integration
async def test_live_docker_redis_streams_and_semantic_cache(tmp_path: Path) -> None:
    """Runs RedisStreamsEventAdapter & RedisProtocolSemanticCache LIVE against Redis 7."""
    redis_port = os.getenv("TEST_REDIS_PORT", "6389")
    redis_url = os.getenv("TEST_REDIS_URL", f"redis://127.0.0.1:{redis_port}/0")

    # 1. Real Redis Protocol-Versioned Semantic Cache
    cache = RedisProtocolSemanticCache(
        redis_url=redis_url, similarity_threshold=0.90, protocol_version="v-live-1"
    )
    assert cache._get_redis() is not None  # proves live Redis connection, not local fallback!
    cache.put("triage", "Heart failure weight gain 3.4 lbs in 24h", "stage_home_bmp")
    assert cache.lookup("triage", "Heart failure weight gain 3.4 lbs in 24h") == "stage_home_bmp"
    cache.bump_protocol_version("v-live-2")
    assert cache.lookup("triage", "Heart failure weight gain 3.4 lbs in 24h") is None

    # 2. Real Redis Streams XADD -> XREADGROUP -> XACK
    mem = BiTemporalClinicalMemory(tmp_path / "redis_mem.db")
    bus = ProactiveEventBus(mem)
    adapter = RedisStreamsEventAdapter(
        bus,
        RedisStreamConfig(
            redis_url=redis_url,
            stream_name=f"carebridge:test:stream:{os.getpid()}",
            dlq_stream_name=f"carebridge:test:dlq:{os.getpid()}",
            consumer_group="test-group",
            consumer_name="test-worker",
        ),
    )
    evt = RPMEvent(
        event_id=f"redis-evt-{os.getpid()}",
        event_type="rpm.weight_spike",
        patient_id="PT-1042",
        occurred_at=datetime.now(UTC),
        payload={"delta_24h_lbs": 3.4},
    )
    msg_id = await adapter.publish(evt)
    assert not msg_id.startswith("local:")
    consumed = await adapter.consume_once(count=5, block_ms=500)
    assert len(consumed) == 1
    assert consumed[0].event_id == evt.event_id
    assert consumed[0].status == "dispatched"


@pytest.mark.integration
def test_live_docker_hardened_network_none_telemetry_sandbox() -> None:
    """Runs TelemetrySandbox inside a REAL ephemeral `--network=none` Docker container!"""
    sandbox = TelemetrySandbox(mode="docker", timeout_seconds=15)
    assert sandbox.isolation_tier in ("docker_hardened", "gvisor")

    # 1. Exact clinical math verified inside real Docker container
    bundle = generate_hf_cgm_bundle("PT-1042")
    audit = sandbox.run_telemetry_audit(
        cgm_csv=bundle["cgm_csv"],
        vitals_json=bundle["vitals_json"],
        reference=bundle["reference"],
    )
    assert audit.isolation_tier in ("docker_hardened", "gvisor")
    assert audit.verified_against_reference is True
    assert audit.hf_weight_delta_24h_lbs == pytest.approx(3.4, abs=0.05)

    # 2. Real Linux `--network=none` namespace blocks outbound TCP even if AST check is skipped!
    res_net = sandbox.execute_python(
        "import socket\ns = socket.socket()\ns.settimeout(2)\ns.connect(('1.1.1.1', 80))",
        {},
        skip_ast_check=True,
    )
    assert not res_net.ok
    assert res_net.isolation_tier in ("docker_hardened", "gvisor")

    # 3. Real `--read-only` rootfs blocks writing to /tmp_escape
    res_ro = sandbox.execute_python(
        "open('/escape.txt', 'w').write('pwn')",
        {},
        skip_ast_check=True,
    )
    assert not res_ro.ok
