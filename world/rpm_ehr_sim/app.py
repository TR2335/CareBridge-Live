"""RPM Device & EHR Event Simulator (:8103) serving realistic telemetry fixtures & webhooks."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import httpx
from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response

from world.rpm_ehr_sim.fixtures import generate_hf_cgm_bundle, generate_pill_bottle_frame

app = FastAPI(title="Hospital-at-Home RPM & EHR Event Simulator")


@app.get("/healthz")
def healthz() -> JSONResponse:
    return JSONResponse({"status": "ok", "service": "rpm_ehr_sim"})


@app.get("/fixtures/{patient_id}/telemetry")
def get_telemetry_fixture(patient_id: str) -> JSONResponse:
    return JSONResponse(generate_hf_cgm_bundle(patient_id=patient_id))


@app.get("/fixtures/{patient_id}/pill-bottle.png")
def get_pill_bottle_fixture(patient_id: str) -> Response:
    png = generate_pill_bottle_frame()
    return Response(content=png, media_type="image/png")


@app.post("/simulate/trigger")
async def trigger_webhook(
    target_url: str,
    event_type: str = "rpm.weight_spike",
    patient_id: str = "PT-1042",
    payload: dict[str, Any] | None = None,
) -> JSONResponse:
    event = {
        "event_id": f"evt-{int(datetime.now(UTC).timestamp() * 1000)}",
        "event_type": event_type,
        "patient_id": patient_id,
        "occurred_at": datetime.now(UTC).isoformat(),
        "payload": payload or {"delta_24h_lbs": 3.4, "spo2_pct": 89.0, "readmission_risk": 0.78},
    }
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.post(target_url, json=event)
    return JSONResponse(
        {"dispatched": event, "target_status": resp.status_code, "target_body": resp.text}
    )
