"""FastAPI FinOps CareOps Router & Distillation Metrics Service (:8005)."""

from __future__ import annotations

from typing import Literal

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from services.llm_platform.router import FinOpsCareOpsRouter


class RouteRequest(BaseModel):
    task_type: str = "hf_protocol_check"
    prompt: str
    complexity: Literal["routine", "complex"] = "routine"
    estimated_student_confidence: float = 0.90
    known_patient_names: list[str] | None = None
    allow_cache: bool = True


def create_llm_router_app() -> FastAPI:
    router = FinOpsCareOpsRouter()
    app = FastAPI(title="CareBridge Live — 3-Tier FinOps Router & Distillation Control Plane")
    app.state.router = router

    @app.get("/healthz")
    def healthz() -> JSONResponse:
        return JSONResponse({"status": "ok", "service": "llm_platform"})

    @app.post("/v1/route")
    async def route_request(req: RouteRequest) -> JSONResponse:
        dec = await router.route(
            task_type=req.task_type,
            prompt=req.prompt,
            complexity=req.complexity,
            estimated_student_confidence=req.estimated_student_confidence,
            known_patient_names=req.known_patient_names,
            allow_cache=req.allow_cache,
        )
        return JSONResponse(
            {
                "tier": dec.tier,
                "content": dec.content,
                "cost_usd": dec.cost_usd,
                "ttft_ms": dec.ttft_ms,
                "prefix_cache_hit": dec.prefix_cache_hit,
                "phi_tokens_scrubbed": dec.phi_tokens_scrubbed,
                "escalated_reason": dec.escalated_reason,
                "provenance": dec.provenance,
            }
        )

    @app.post("/v1/protocol-version")
    def bump_protocol_version(version: str) -> JSONResponse:
        router.cache.bump_protocol_version(version)
        return JSONResponse({"protocol_version": router.cache.protocol_version})

    @app.get("/v1/stats")
    def stats() -> JSONResponse:
        return JSONResponse(router.stats)

    return app


app = create_llm_router_app()
