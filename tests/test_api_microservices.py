"""End-to-end API contract tests for Orchestrator, LLM FinOps Router, and World Simulator."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from services.llm_platform.api import create_llm_router_app
from services.orchestrator.api import create_orchestrator_app
from world.rpm_ehr_sim.app import app as sim_app
from world.rpm_ehr_sim.fixtures import generate_hf_cgm_bundle


def test_orchestrator_and_llm_router_and_sim_apis(tmp_path: Path) -> None:
    # 1. RPM Simulator API
    sim_client = TestClient(sim_app)
    assert sim_client.get("/healthz").status_code == 200
    fx = sim_client.get("/fixtures/PT-1042/telemetry")
    assert fx.status_code == 200
    assert "cgm_csv" in fx.json()
    png = sim_client.get("/fixtures/PT-1042/pill-bottle.png")
    assert png.status_code == 200 and png.content[:4] == b"\x89PNG"

    # 2. Orchestrator Sandbox API
    orch_client = TestClient(create_orchestrator_app(str(tmp_path / "orch_ledger.db")))
    assert orch_client.get("/healthz").status_code == 200
    bundle = generate_hf_cgm_bundle("PT-1042")
    audit_resp = orch_client.post(
        "/v1/sandbox/audit-telemetry",
        json={"cgm_csv": bundle["cgm_csv"], "vitals_json": bundle["vitals_json"]},
    )
    assert audit_resp.status_code == 200
    assert audit_resp.json()["hf_weight_delta_24h_lbs"] == 3.4
    assert orch_client.get("/v1/ledger/receipts").json()["receipts"] == []

    # 3. FinOps Router API
    llm_client = TestClient(create_llm_router_app())
    assert llm_client.get("/healthz").status_code == 200
    r1 = llm_client.post(
        "/v1/route",
        json={"task_type": "triage", "prompt": "Check HF weight gain +3.4 lbs"},
    )
    assert r1.status_code == 200
    assert r1.json()["tier"] == "tier1_local_student"

    r2 = llm_client.post(
        "/v1/route",
        json={"task_type": "triage", "prompt": "Check HF weight gain +3.4 lbs"},
    )
    assert r2.status_code == 200
    assert r2.json()["tier"] == "tier0_semantic_cache"

    bump = llm_client.post("/v1/protocol-version", params={"version": "v2026.2"})
    assert bump.status_code == 200
    assert bump.json()["protocol_version"] == "v2026.2"

    r3 = llm_client.post(
        "/v1/route",
        json={"task_type": "triage", "prompt": "Check HF weight gain +3.4 lbs"},
    )
    assert r3.json()["tier"] == "tier1_local_student"
    assert r3.json()["prefix_cache_hit"] is True
    assert llm_client.get("/v1/stats").json()["tier0_hits"] == 1
