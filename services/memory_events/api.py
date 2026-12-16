"""FastAPI service exposing Bi-Temporal Clinical Memory & Proactive RPM/EHR Webhook Ingress."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse

from services.common.config import get_settings
from services.common.schemas import MedicationBottleObservation, RPMEvent
from services.memory_events.bitemporal_kg import BiTemporalClinicalMemory
from services.memory_events.proactive_bus import ProactiveEventBus


def create_memory_app(db_path: str | None = None) -> FastAPI:
    settings = get_settings()
    memory = BiTemporalClinicalMemory(db_path or settings.sqlite_path)
    launched: list[dict[str, Any]] = []

    async def _default_launcher(event: RPMEvent, detail: dict[str, Any]) -> str:
        pid = f"pw-{event.patient_id}-{event.event_id[:12]}"
        launched.append(
            {"pathway_id": pid, "event": event.model_dump(mode="json"), "detail": detail}
        )
        return pid

    bus = ProactiveEventBus(memory, pathway_launcher=_default_launcher)
    app = FastAPI(title="CareBridge Live — Bi-Temporal Memory & Proactive Event Service")
    app.state.memory = memory
    app.state.bus = bus
    app.state.launched = launched

    @app.get("/healthz")
    def healthz() -> JSONResponse:
        return JSONResponse({"status": "ok", "service": "memory_events"})

    @app.post("/webhooks/events")
    async def ingest_webhook(event: RPMEvent) -> JSONResponse:
        res = await bus.ingest(event)
        return JSONResponse(
            {
                "event_id": res.event_id,
                "status": res.status,
                "latency_ms": res.latency_ms,
                "pathway_id": res.pathway_id,
                "detail": res.detail,
            }
        )

    @app.get("/memory/{patient_id}/as-of")
    def query_as_of(
        patient_id: str,
        world_time: str = Query(..., description="ISO-8601 world timestamp"),
        system_time: str | None = Query(default=None),
        predicate: str | None = Query(default=None),
    ) -> JSONResponse:
        wt = datetime.fromisoformat(world_time)
        st = datetime.fromisoformat(system_time) if system_time else None
        facts = memory.query_as_of(patient_id, world_time=wt, system_time=st, predicate=predicate)
        return JSONResponse({"patient_id": patient_id, "world_time": world_time, "facts": facts})

    @app.post("/memory/{patient_id}/reconcile-bottle")
    def reconcile_bottle(patient_id: str, obs: MedicationBottleObservation) -> JSONResponse:
        delta = memory.reconcile_pill_bottle(patient_id, obs)
        return JSONResponse(delta.model_dump(mode="json"))

    @app.post("/memory/consolidate")
    def consolidate() -> JSONResponse:
        rep = memory.sweep_ttl_and_consolidate(datetime.now(UTC))
        return JSONResponse(
            {
                "expired_ttl_edges": rep.expired_ttl_edges,
                "decayed_episodes": rep.decayed_episodes,
                "archived_low_salience": rep.archived_low_salience,
                "playbooks_upserted": rep.playbooks_upserted,
            }
        )

    @app.post("/memory/hipaa/erase/{patient_id}")
    def hipaa_erase(patient_id: str, reason: str = "patient_request") -> JSONResponse:
        receipt = memory.hipaa_dual_retention_erase(patient_id, reason=reason)
        return JSONResponse(
            {
                "patient_id": receipt.patient_id,
                "patient_pseudonym": receipt.patient_pseudonym,
                "purged_kg_pii_edges": receipt.purged_kg_pii_edges,
                "purged_episodic_records": receipt.purged_episodic_records,
                "purged_media_blobs": receipt.purged_media_blobs,
                "preserved_statutory_tombstones": receipt.preserved_statutory_tombstones,
                "residual_pii": memory.count_residual_pii(patient_id),
            }
        )

    @app.post("/memory/watchdogs/refill-gap")
    async def refill_gap_watchdog(max_days_remaining: int = 3) -> JSONResponse:
        results = await bus.run_refill_gap_watchdog(max_days_remaining=max_days_remaining)
        return JSONResponse(
            {
                "triggered": len(results),
                "dispatches": [
                    {"event_id": r.event_id, "status": r.status, "pathway_id": r.pathway_id}
                    for r in results
                ],
            }
        )

    return app


app = create_memory_app()
