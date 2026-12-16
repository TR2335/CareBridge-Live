"""FastAPI Orchestrator Gateway (:8002) exposing telemetry sandbox audit & ledger inspection."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from services.common.config import get_settings
from services.orchestrator.ledger import OrderIdempotencyLedger
from services.sandboxes.telemetry_sandbox import TelemetrySandbox


class TelemetryAuditRequest(BaseModel):
    cgm_csv: str
    vitals_json: str


def create_orchestrator_app(ledger_path: str | None = None) -> FastAPI:
    settings = get_settings()
    sandbox = TelemetrySandbox(
        mode=settings.sandbox_mode, timeout_seconds=settings.sandbox_timeout_seconds
    )
    ledger = OrderIdempotencyLedger(ledger_path or "data/order_ledger.db")

    app = FastAPI(title="CareBridge Live — Durable Care Pathway Orchestrator API")
    app.state.sandbox = sandbox
    app.state.ledger = ledger

    @app.get("/healthz")
    def healthz() -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "service": "orchestrator",
                "sandbox_isolation_tier": sandbox.isolation_tier,
            }
        )

    @app.post("/v1/sandbox/audit-telemetry")
    def audit_telemetry(req: TelemetryAuditRequest) -> JSONResponse:
        audit = sandbox.run_telemetry_audit(cgm_csv=req.cgm_csv, vitals_json=req.vitals_json)
        return JSONResponse(audit.model_dump(mode="json"))

    @app.get("/v1/ledger/receipts")
    def list_receipts() -> JSONResponse:
        return JSONResponse({"receipts": ledger.list_all()})

    return app


app = create_orchestrator_app()
