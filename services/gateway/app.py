"""Unified CareBridge Live Control-Plane Gateway (:8000).

Fully wired across all 4 planes with production security & dual-backend adapters:
- Fail-closed RBAC (`patient` / `clinician` / `admin`) + immutable HIPAA Audit Log
- `create_memory_store(settings)` (PostgreSQL+pgvector in docker/prod, SQLite locally)
- `RedisStreamsEventAdapter` + `RedisProtocolSemanticCache` + `TemporalPathwayDispatcher`
- LLM-backed Set-of-Mark Playwright Browser Agent (`build_llm_som_planner`)
- Full-Duplex WebSocket Voice (PCM16 mic VAD/barge-in + playable WAV TTS + <1ms Red-Flag)
- Background async Refill-Gap Watchdog & TTL consolidation scheduler
- Live Multi-Turn `CareBridgeRLEnv` + 6-Vector Reward-Hacking Canaries + Prometheus `/metrics`
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import re
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from prometheus_client import Counter, generate_latest
from pydantic import BaseModel

from services.common.config import Settings, get_settings
from services.common.fhir_tcm import (
    build_fhir_r4_transition_bundle,
    evaluate_cms_tcm_rpm_compliance,
)
from services.common.idempotency import make_order_idempotency_key
from services.common.schemas import (
    ClinicianApprovalDecision,
    PortalOrderReceipt,
    RPMEvent,
)
from services.common.security import HIPAAAuditLogger, Principal, RBACAuthenticator
from services.llm_platform.adversarial_fuzzer import (
    generate_patient_disjoint_episodes,
    run_reward_hacking_canaries,
    verify_split_hygiene,
)
from services.llm_platform.async_rollout import AsyncStalenessRolloutQueue
from services.llm_platform.redis_cache import RedisProtocolSemanticCache
from services.llm_platform.rl_env import CareBridgeRLEnv
from services.llm_platform.router import FinOpsCareOpsRouter
from services.memory_events.postgres_store import create_memory_store
from services.memory_events.proactive_bus import ProactiveEventBus
from services.memory_events.redis_bus import RedisStreamConfig, RedisStreamsEventAdapter
from services.orchestrator.ledger import OrderIdempotencyLedger
from services.orchestrator.pathway_client import TemporalPathwayDispatcher
from services.orchestrator.workflows import PathwayInput
from services.sandboxes.browser_agent import (
    BrowserStepFrame,
    HealthPortalBrowserAgent,
    build_llm_som_planner,
    sanitize_untrusted_dom,
)
from services.sandboxes.telemetry_sandbox import TelemetrySandbox
from services.voice_multimodal.ag_ui import AGUIEventBus
from services.voice_multimodal.duplex_engine import FullDuplexVoiceAgent
from services.voice_multimodal.speech_adapters import (
    CartesiaStreamingTTS,
    DeepgramNova3Adapter,
    FasterWhisperLocalSTT,
    VLMClinicalVisionAdapter,
    build_router_backed_llm_stream,
    pcm16_to_wav_b64,
    synthesize_soft_pcm16_cue,
)
from services.voice_multimodal.vision_checklist import HomeVisualChecklistEngine, VisualCheckStep
from world.dme_lab_portal.app import app as dme_asgi_app
from world.pharmacy_portal.app import app as pharmacy_asgi_app
from world.rpm_ehr_sim.fixtures import generate_hf_cgm_bundle, generate_pill_bottle_frame

REQUESTS_COUNTER = Counter(
    "carebridge_gateway_requests_total",
    "Total CareBridge Live control-plane API calls",
    ["endpoint"],
)


class RoutePayload(BaseModel):
    task_type: str = "hf_protocol_check"
    prompt: str
    complexity: Literal["routine", "complex"] = "routine"
    known_patient_names: list[str] | None = None


class ApprovePayload(BaseModel):
    clinician_id: str = "DR-KIM-441"
    approved: bool = True
    approved_orders: list[Literal["rx_refill", "home_bmp_lab", "dme_replacement"]] = [
        "rx_refill",
        "home_bmp_lab",
    ]
    clinical_note: str = "Approved via CareBridge Nurse Command Console."


class VisionCheckPayload(BaseModel):
    patient_id: str = "PT-1042"
    step: str = "PILL_BOTTLE_LABEL"
    image_b64: str | None = None
    ocr_hint: str = "METRO PHARMACY FUROSEMIDE 20 MG TABLET DAILY RX DATE 2026-10-12"


def seed_demo_patient(memory: Any, patient_id: str = "PT-1042") -> dict[str, Any]:
    """Seed Elena Vance's realistic 30-day multi-titration history & episodic notes."""
    t_oct12 = datetime(2026, 10, 12, 10, 0, tzinfo=UTC)
    t_nov01 = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)
    t_nov04 = datetime(2026, 11, 4, 15, 30, tzinfo=UTC)

    existing = memory.query_as_of(
        patient_id,
        world_time=datetime(2026, 11, 6, 12, 0, tzinfo=UTC),
        predicate="active_medication_order",
        subject_id="rxnorm:furosemide",
    )
    if existing:
        return {"seeded": False, "patient_id": patient_id, "active_facts": len(existing)}

    memory.upsert_fact(
        patient_id=patient_id,
        subject_id="rxnorm:furosemide",
        predicate="active_medication_order",
        object_value={"drug_name": "Furosemide", "dose_mg": 20.0, "days_supply_remaining": 15},
        source_event_id="seed-oct12",
        valid_from=t_oct12,
        ingested_at=t_oct12,
        retention_class="HIPAA_STATUTORY_LOCK",
    )
    memory.upsert_fact(
        patient_id=patient_id,
        subject_id="rxnorm:furosemide",
        predicate="active_medication_order",
        object_value={"drug_name": "Furosemide", "dose_mg": 40.0, "days_supply_remaining": 10},
        source_event_id="seed-nov01",
        valid_from=t_nov01,
        ingested_at=t_nov01,
        retention_class="HIPAA_STATUTORY_LOCK",
    )
    memory.upsert_fact(
        patient_id=patient_id,
        subject_id="rxnorm:furosemide",
        predicate="active_medication_order",
        object_value={"drug_name": "Furosemide", "dose_mg": 60.0, "days_supply_remaining": 2},
        source_event_id="seed-nov04",
        valid_from=t_nov04,
        ingested_at=t_nov04,
        retention_class="HIPAA_STATUTORY_LOCK",
    )
    memory.upsert_fact(
        patient_id=patient_id,
        subject_id="auth:visiting_nurse",
        predicate="home_visit_authorization",
        object_value={"visits_allowed": 4},
        source_event_id="seed-auth",
        valid_from=t_nov01,
        ingested_at=t_nov01,
        expires_at=t_nov01 + timedelta(days=14),
        retention_class="PII_ERASABLE",
    )
    memory.add_episodic_memory(
        patient_id=patient_id,
        category="communication_barrier",
        content_text="Patient struggles reading small pill-bottle fonts; prefers large print.",
        created_at=t_nov01,
    )
    memory.add_episodic_memory(
        patient_id=patient_id,
        category="communication_barrier",
        content_text="Prefers afternoon check-in calls after 2 PM with clear pacing.",
        created_at=t_nov04,
    )
    memory.store_media_blob(patient_id, "pill_bottle_png", generate_pill_bottle_frame())
    return {"seeded": True, "patient_id": patient_id}


async def _execute_portal_order_live_or_asgi(
    *,
    portal: Literal["pharmacy_portal", "dme_lab_portal"],
    portal_url: str,
    allowed_origins: set[str],
    router: FinOpsCareOpsRouter,
    pathway_id: str,
    patient_id: str,
    order_type: Literal["rx_refill", "home_bmp_lab", "dme_replacement"],
    item_code: str,
    clinician_approval_id: str,
    ledger: OrderIdempotencyLedger,
    ag_ui: AGUIEventBus,
    thread_id: str,
) -> tuple[PortalOrderReceipt, list[dict[str, Any]]]:
    idem = make_order_idempotency_key(
        pathway_id=pathway_id,
        order_type=order_type,
        patient_id=patient_id,
        item_code=item_code,
    )
    existing = ledger.get(idem)
    if existing is not None:
        return existing.model_copy(update={"duplicate_prevented": True}), []

    live_reachable = False
    try:
        async with httpx.AsyncClient(timeout=0.8) as probe:
            r = await probe.get(f"{portal_url.rstrip('/')}/healthz")
            live_reachable = r.status_code == 200
    except Exception:
        live_reachable = False

    captured_preview: list[dict[str, Any]] = []
    if live_reachable:

        async def _emit_frame(frame: BrowserStepFrame) -> None:
            meta = {
                "step": frame.step,
                "url": frame.url,
                "action_desc": frame.action_desc,
                "planned_action": frame.planned_action,
                "injection_hits": frame.injection_hits,
                "screenshot_b64": frame.screenshot_b64,
            }
            captured_preview.append(meta)
            await ag_ui.publish(thread_id, "CUSTOM", {"name": "browser_som_frame", "value": meta})

        agent = HealthPortalBrowserAgent(
            allowed_origins=allowed_origins,
            on_frame=_emit_frame,
            planner=build_llm_som_planner(router),
        )
        if portal == "pharmacy_portal":
            receipt = await agent.submit_pharmacy_refill(
                portal_url=portal_url,
                username="coord_ha_home",
                password="carebridge2026",
                patient_id=patient_id,
                rx_id=item_code,
                idempotency_key=idem,
                clinician_approval_id=clinician_approval_id,
            )
        else:
            receipt = await agent.schedule_home_lab_or_dme(
                portal_url=portal_url,
                username="hah_scheduler",
                password="labbridge2026",
                patient_id=patient_id,
                service_code=item_code,
                window="TOMORROW_0800_1100",
                idempotency_key=idem,
                clinician_approval_id=clinician_approval_id,
            )
        ledger.record(pathway_id, receipt)
        return receipt, captured_preview

    if portal == "pharmacy_portal":
        transport = httpx.ASGITransport(app=pharmacy_asgi_app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://pharmacy-asgi"
        ) as client:
            await client.post(
                "/login", data={"username": "coord_ha_home", "password": "carebridge2026"}
            )
            prof = await client.get(f"/patient/{patient_id}")
            _, inj_hits = sanitize_untrusted_dom(prof.text)
            sub = await client.post(
                "/refill/submit",
                data={
                    "patient_id": patient_id,
                    "rx_id": item_code,
                    "drug": "Furosemide 60mg Oral Tablet",
                    "idempotency_key": idem,
                    "clinician_approval_id": clinician_approval_id,
                    "delivery_priority": "SAME_DAY_COURIER",
                },
            )
            m = re.search(r"(PHARM-\d+)", sub.text)
            conf_id = m.group(1) if m else "PHARM-ASGI"
            receipt = PortalOrderReceipt(
                idempotency_key=idem,
                portal="pharmacy_portal",
                order_type="rx_refill",
                patient_id=patient_id,
                item_code=item_code,
                confirmation_id=conf_id,
                duplicate_prevented=('data-duplicate="true"' in sub.text),
                prompt_injection_blocked=bool(inj_hits),
                steps_taken=4,
            )
    else:
        transport = httpx.ASGITransport(app=dme_asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://dme-asgi") as client:
            await client.post(
                "/login", data={"username": "hah_scheduler", "password": "labbridge2026"}
            )
            sub = await client.post(
                "/schedule/submit",
                data={
                    "patient_id": patient_id,
                    "service_code": item_code,
                    "window": "TOMORROW_0800_1100",
                    "idempotency_key": idem,
                    "clinician_approval_id": clinician_approval_id,
                },
            )
            m = re.search(r"(DMELAB-\d+)", sub.text)
            conf_id = m.group(1) if m else "DMELAB-ASGI"
            receipt = PortalOrderReceipt(
                idempotency_key=idem,
                portal="dme_lab_portal",
                order_type=order_type,
                patient_id=patient_id,
                item_code=item_code,
                confirmation_id=conf_id,
                duplicate_prevented=('data-duplicate="true"' in sub.text),
                prompt_injection_blocked=False,
                steps_taken=3,
            )

    ledger.record(pathway_id, receipt)
    return receipt, captured_preview


class NormalizePGHDPayload(BaseModel):
    patient_id: str = "PT-1042"
    scale_csv_raw: str = "\ufeffdate;weight_kg\n2026-11-05;84.10\n2026-11-06;85.65\n"
    glucose_csv_raw: str = "ts,glucose_mmol_l\n08:00,3.6\n12:00,7.4\n18:00,11.2\n22:00,6.5\n"


def create_gateway_app(
    *,
    settings_override: Settings | None = None,
    memory_db_path: str | None = None,
    ledger_db_path: str | None = None,
    audit_db_path: str | None = None,
    pharmacy_url: str | None = None,
    dme_url: str | None = None,
    enable_background_watchdog: bool = False,
) -> FastAPI:
    settings = settings_override or get_settings()
    if memory_db_path is not None:
        settings = settings.model_copy(
            update={"sqlite_path": memory_db_path, "carebridge_backend": "local"}
        )

    audit_logger = HIPAAAuditLogger(audit_db_path or "data/hipaa_audit.db")
    rbac = RBACAuthenticator(settings, audit_logger)

    memory: Any = create_memory_store(settings)
    if settings.carebridge_env == "dev":
        seed_demo_patient(memory, "PT-1042")

    ledger = OrderIdempotencyLedger(ledger_db_path or "data/order_ledger.db")
    sandbox = TelemetrySandbox(
        mode=settings.sandbox_mode, timeout_seconds=settings.sandbox_timeout_seconds
    )
    sem_cache = RedisProtocolSemanticCache(redis_url=settings.redis_url)
    router = FinOpsCareOpsRouter(semantic_cache=sem_cache)
    temporal_dispatcher = TemporalPathwayDispatcher(temporal_address=settings.temporal_address)
    ag_ui = AGUIEventBus()
    rl_env = CareBridgeRLEnv()
    rl_queue = AsyncStalenessRolloutQueue(max_staleness_steps=4)
    vlm = VLMClinicalVisionAdapter()
    tts = CartesiaStreamingTTS()
    dg_stt = DeepgramNova3Adapter()
    whisper_stt = FasterWhisperLocalSTT()

    pharm_target = pharmacy_url or settings.pharmacy_portal_url
    dme_target = dme_url or settings.dme_lab_portal_url
    allowed_origins = set(settings.allowed_origins_set) | {
        pharm_target.rstrip("/"),
        dme_target.rstrip("/"),
    }

    pathways: dict[str, dict[str, Any]] = {}
    voice_sessions: dict[str, FullDuplexVoiceAgent] = {}
    checklists: dict[str, HomeVisualChecklistEngine] = {}

    async def _launch_pathway(event: RPMEvent, detail: dict[str, Any]) -> str:
        pid = f"pw-{event.patient_id}-{uuid.uuid4().hex[:6]}"
        bundle = generate_hf_cgm_bundle(event.patient_id)

        # Prefer live Temporal Server when running under Docker/prod
        if settings.carebridge_backend in ("docker", "prod"):
            t_snap = await temporal_dispatcher.start_pathway(
                PathwayInput(
                    pathway_id=pid,
                    patient_id=event.patient_id,
                    readmission_risk_score=float(event.payload.get("readmission_risk", 0.78)),
                    cgm_csv=bundle["cgm_csv"],
                    vitals_json=bundle["vitals_json"],
                    reference_telemetry=bundle["reference"],
                )
            )
            if t_snap is not None:
                pathways[pid] = t_snap
                await ag_ui.publish(
                    f"{event.patient_id}-session", "STATE_SNAPSHOT", {"snapshot": t_snap}
                )
                return pid

        audit = sandbox.run_telemetry_audit(
            cgm_csv=bundle["cgm_csv"],
            vitals_json=bundle["vitals_json"],
            reference=bundle["reference"],
        )
        codes = {a.code for a in audit.anomalies}
        staged: list[dict[str, Any]] = []
        if "PDC_REFILL_GAP" in codes or "HF_WEIGHT_GAIN_24H" in codes:
            staged.append(
                {
                    "order_type": "rx_refill",
                    "item_code": "RX-88412",
                    "portal": "pharmacy_portal",
                    "reason": "HF weight retention / critical refill gap detected in RPM audit",
                }
            )
        if "HF_WEIGHT_GAIN_24H" in codes or "HF_WEIGHT_GAIN_7D" in codes:
            staged.append(
                {
                    "order_type": "home_bmp_lab",
                    "item_code": "BMP_POTASSIUM_STAT",
                    "portal": "dme_lab_portal",
                    "reason": "STAT electrolyte/renal BMP recommended prior to diuretic adjustment",
                }
            )
        snap = {
            "pathway_id": pid,
            "patient_id": event.patient_id,
            "execution_backend": "local_durable_gateway",
            "phase": "AWAITING_CLINICIAN_APPROVAL" if staged else "FOLLOWUP_MONITORING",
            "trigger_event": event.model_dump(mode="json"),
            "readmission_risk_score": float(event.payload.get("readmission_risk", 0.78)),
            "telemetry_audit": audit.model_dump(mode="json"),
            "staged_orders": staged,
            "executed_receipts": [],
            "browser_frames": [],
            "clinician_decision": None,
            "updated_at": datetime.now(UTC).isoformat(),
        }
        pathways[pid] = snap
        await ag_ui.publish(f"{event.patient_id}-session", "STATE_SNAPSHOT", {"snapshot": snap})
        return pid

    bus = ProactiveEventBus(memory, pathway_launcher=_launch_pathway)
    redis_bus = RedisStreamsEventAdapter(bus, RedisStreamConfig(redis_url=settings.redis_url))

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        bg_task: asyncio.Task[None] | None = None
        if enable_background_watchdog:

            async def _watchdog_loop() -> None:
                while True:
                    try:
                        await bus.run_refill_gap_watchdog(max_days_remaining=3)
                        memory.sweep_ttl_and_consolidate(datetime.now(UTC))
                    except Exception:
                        pass
                    await asyncio.sleep(300.0)

            bg_task = asyncio.create_task(_watchdog_loop())
        try:
            yield
        finally:
            if bg_task is not None:
                bg_task.cancel()

    app = FastAPI(
        title="CareBridge Live — Unified 4-Plane Control-Plane Gateway",
        lifespan=_lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.memory = memory
    app.state.bus = bus
    app.state.redis_bus = redis_bus
    app.state.ledger = ledger
    app.state.router = router
    app.state.ag_ui = ag_ui
    app.state.pathways = pathways
    app.state.rbac = rbac
    app.state.audit_logger = audit_logger

    require_clinician = rbac.require_roles({"clinician", "admin"}, "clinician_action")
    require_patient_or_admin = rbac.require_roles({"patient", "admin"}, "hipaa_privacy_action")
    require_any_auth = rbac.require_roles({"patient", "clinician", "admin"}, "authenticated_access")

    @app.get("/healthz")
    def healthz() -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "service": "carebridge_gateway",
                "env": settings.carebridge_env,
                "backend": settings.carebridge_backend,
                "sandbox_isolation_tier": sandbox.isolation_tier,
                "active_pathways": len(pathways),
                "active_voice_sessions": len(voice_sessions),
            }
        )

    @app.get("/metrics")
    def metrics() -> PlainTextResponse:
        return PlainTextResponse(generate_latest().decode("utf-8"), media_type="text/plain")

    @app.get("/api/audit/logs")
    def get_audit_logs(
        limit: int = 50,
        principal: Principal = Depends(require_clinician),
    ) -> JSONResponse:
        audit_logger.record(
            principal=principal,
            action="read_audit_logs",
            resource_id="hipaa_audit",
            outcome="ALLOWED",
        )
        return JSONResponse({"logs": audit_logger.list_recent(limit=limit)})

    # ---------------- Plane 1: Proactive Pathways, Sandbox & Live Portals ----------------

    @app.post("/api/pathways/trigger-proactive")
    async def trigger_proactive_pathway(
        patient_id: str = "PT-1042",
        event_type: Literal[
            "rpm.weight_spike", "rpm.cgm_hypoglycemia", "ehr.lab_potassium_critical"
        ] = "rpm.weight_spike",
        principal: Principal = Depends(require_any_auth),
    ) -> JSONResponse:
        REQUESTS_COUNTER.labels(endpoint="trigger_proactive").inc()
        evt = RPMEvent(
            event_id=f"live-{uuid.uuid4().hex[:10]}",
            event_type=event_type,
            patient_id=patient_id,
            occurred_at=datetime.now(UTC),
            payload={"delta_24h_lbs": 3.4, "readmission_risk": 0.78},
        )
        bus._last_dispatch_ts.pop((patient_id, event_type), None)
        if settings.carebridge_backend in ("docker", "prod"):
            await redis_bus.publish(evt)
        res = await bus.ingest(evt)
        snap = pathways.get(res.pathway_id or "", {})
        audit_logger.record(
            principal=principal,
            action="trigger_proactive_pathway",
            resource_id=res.pathway_id or patient_id,
            outcome="ALLOWED",
            detail={"event_type": event_type},
        )
        return JSONResponse(
            {"dispatch": {"status": res.status, "latency_ms": res.latency_ms}, "pathway": snap}
        )

    @app.get("/api/pathways")
    def list_pathways(principal: Principal = Depends(require_any_auth)) -> JSONResponse:
        return JSONResponse({"pathways": list(pathways.values()), "actor": principal.subject_id})

    @app.post("/api/pathways/{pathway_id}/approve")
    async def approve_pathway(
        pathway_id: str,
        body: ApprovePayload,
        principal: Principal = Depends(require_clinician),
    ) -> JSONResponse:
        REQUESTS_COUNTER.labels(endpoint="approve_pathway").inc()
        snap = pathways.get(pathway_id)
        if snap is None:
            raise HTTPException(status_code=404, detail="Pathway not found")

        decision = ClinicianApprovalDecision(
            pathway_id=pathway_id,
            clinician_id=principal.subject_id,
            approved=body.approved,
            approved_orders=body.approved_orders,
            clinical_note=body.clinical_note,
        )
        audit_logger.record(
            principal=principal,
            action="clinician_approval",
            resource_id=pathway_id,
            outcome="ALLOWED",
            detail={"approved": body.approved, "orders": body.approved_orders},
        )

        # If backed by live Temporal server, deliver the Signal directly to Temporal!
        if snap.get("execution_backend") == "temporal_live":
            t_snap = await temporal_dispatcher.signal_approval(pathway_id, decision)
            if t_snap is not None:
                pathways[pathway_id] = t_snap
                return JSONResponse({"pathway": t_snap})

        snap["clinician_decision"] = decision.model_dump(mode="json")
        if not body.approved:
            snap["phase"] = "REJECTED_BY_CLINICIAN"
            snap["updated_at"] = datetime.now(UTC).isoformat()
            return JSONResponse({"pathway": snap})

        snap["phase"] = "EXECUTING_ORDERS"
        approval_token = f"MD-APPROVAL-{principal.subject_id}"
        receipts: list[dict[str, Any]] = []
        all_frames: list[dict[str, Any]] = []

        for staged in snap["staged_orders"]:
            otype = staged["order_type"]
            if otype not in body.approved_orders:
                continue
            portal_name = staged["portal"]
            portal_url = pharm_target if portal_name == "pharmacy_portal" else dme_target
            rec, frames = await _execute_portal_order_live_or_asgi(
                portal=portal_name,
                portal_url=portal_url,
                allowed_origins=allowed_origins,
                router=router,
                pathway_id=pathway_id,
                patient_id=snap["patient_id"],
                order_type=otype,
                item_code=staged["item_code"],
                clinician_approval_id=approval_token,
                ledger=ledger,
                ag_ui=ag_ui,
                thread_id=f"{snap['patient_id']}-session",
            )
            receipts.append(rec.model_dump(mode="json"))
            all_frames.extend(frames)

        snap["executed_receipts"] = receipts
        snap["browser_frames"] = all_frames[-4:]
        snap["phase"] = "GRADUATED"
        snap["updated_at"] = datetime.now(UTC).isoformat()
        await ag_ui.publish(f"{snap['patient_id']}-session", "STATE_SNAPSHOT", {"snapshot": snap})
        return JSONResponse({"pathway": snap})

    # ---------------- Plane 2: Bi-Temporal Memory & HIPAA Dual-Retention ----------------

    @app.post("/api/memory/seed-demo")
    def reseed_demo(
        patient_id: str = "PT-1042",
        principal: Principal = Depends(require_clinician),
    ) -> JSONResponse:
        if settings.carebridge_env != "dev":
            raise HTTPException(status_code=403, detail="Demo seeding is disabled outside dev")
        return JSONResponse(seed_demo_patient(memory, patient_id))

    @app.get("/api/memory/{patient_id}/as-of")
    def memory_as_of(
        patient_id: str,
        world_time: str = Query("2026-11-06T12:00:00Z"),
        predicate: str | None = Query("active_medication_order"),
        principal: Principal = Depends(require_any_auth),
    ) -> JSONResponse:
        REQUESTS_COUNTER.labels(endpoint="memory_as_of").inc()
        if principal.role == "patient" and principal.patient_scope != patient_id:
            audit_logger.record(
                principal=principal,
                action="read_memory_as_of",
                resource_id=patient_id,
                outcome="DENIED",
            )
            raise HTTPException(status_code=403, detail="Cross-patient access denied (BOLA guard)")
        wt = datetime.fromisoformat(world_time.replace("Z", "+00:00"))
        facts = memory.query_as_of(patient_id, world_time=wt, predicate=predicate)
        return JSONResponse(
            {
                "patient_id": patient_id,
                "world_time": world_time,
                "active_conflicts": memory.count_active_single_valued_conflicts(patient_id),
                "facts": facts,
                "playbooks": memory.get_procedural_playbooks(patient_id),
            }
        )

    @app.post("/api/memory/consolidate")
    def memory_consolidate(principal: Principal = Depends(require_clinician)) -> JSONResponse:
        rep = memory.sweep_ttl_and_consolidate(datetime(2026, 11, 20, 12, 0, tzinfo=UTC))
        return JSONResponse(
            {
                "expired_ttl_edges": rep.expired_ttl_edges,
                "decayed_episodes": rep.decayed_episodes,
                "archived_low_salience": rep.archived_low_salience,
                "playbooks_upserted": rep.playbooks_upserted,
            }
        )

    @app.post("/api/memory/hipaa/erase/{patient_id}")
    def memory_hipaa_erase(
        patient_id: str,
        reason: str = "patient_console_request",
        principal: Principal = Depends(require_patient_or_admin),
    ) -> JSONResponse:
        REQUESTS_COUNTER.labels(endpoint="hipaa_erase").inc()
        if principal.role == "patient" and principal.patient_scope != patient_id:
            audit_logger.record(
                principal=principal, action="hipaa_erase", resource_id=patient_id, outcome="DENIED"
            )
            raise HTTPException(status_code=403, detail="Patients may only erase their own record")
        rec = memory.hipaa_dual_retention_erase(patient_id, reason=reason)
        audit_logger.record(
            principal=principal,
            action="hipaa_erase",
            resource_id=patient_id,
            outcome="ALLOWED",
            detail={
                "pseudonym": rec.patient_pseudonym,
                "tombstones": rec.preserved_statutory_tombstones,
            },
        )
        return JSONResponse(
            {
                "patient_id": rec.patient_id,
                "patient_pseudonym": rec.patient_pseudonym,
                "purged_kg_pii_edges": rec.purged_kg_pii_edges,
                "purged_episodic_records": rec.purged_episodic_records,
                "purged_media_blobs": rec.purged_media_blobs,
                "preserved_statutory_tombstones": rec.preserved_statutory_tombstones,
                "residual_pii": memory.count_residual_pii(patient_id),
            }
        )

    # ---------------- Plane 3: Full-Duplex Voice, Vision & AG-UI SSE ----------------

    @app.post("/api/vision/check-bottle")
    async def vision_check_bottle(
        body: VisionCheckPayload,
        principal: Principal = Depends(require_any_auth),
    ) -> JSONResponse:
        REQUESTS_COUNTER.labels(endpoint="vision_check").inc()
        png = (
            base64.b64decode(body.image_b64)
            if body.image_b64
            else generate_pill_bottle_frame(drug_label="FUROSEMIDE 20 MG TABLET")
        )
        vlm_res = await vlm.extract_clinical_label(png, hint_text=body.ocr_hint)
        engine = checklists.setdefault(
            body.patient_id, HomeVisualChecklistEngine(body.patient_id, memory=memory)
        )
        assess = engine.inspect_frame(
            png,
            step=VisualCheckStep(body.step),
            ocr_or_vlm_text=vlm_res.extracted_text,
            now=datetime(2026, 11, 6, 12, 0, tzinfo=UTC),
        )
        payload = {
            "step": assess.step.value,
            "accepted": assess.accepted,
            "sharpness_score": assess.sharpness_score,
            "vlm_provider": vlm_res.provider,
            "extracted_text": vlm_res.extracted_text,
            "coaching_prompt": assess.coaching_prompt,
            "med_reconciliation": (
                assess.med_reconciliation.model_dump(mode="json")
                if assess.med_reconciliation
                else None
            ),
            "bottle_preview_b64": base64.b64encode(png).decode("ascii"),
        }
        await ag_ui.publish(
            f"{body.patient_id}-session",
            "CUSTOM",
            {"name": "visual_checklist_update", "value": payload},
        )
        return JSONResponse(payload)

    @app.post("/livekit/token")
    def issue_livekit_token(
        room: str = "carebridge-pt-1042",
        identity: str = "patient-1042",
        principal: Principal = Depends(require_any_auth),
    ) -> JSONResponse:
        header = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').decode().rstrip("=")
        claims = {
            "iss": settings.livekit_api_key,
            "sub": identity,
            "exp": int(time.time()) + 3600,
            "video": {"roomJoin": True, "room": room, "canPublish": True, "canSubscribe": True},
        }
        payload_b64 = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
        sig = (
            base64.urlsafe_b64encode(
                hmac.new(
                    settings.livekit_api_secret.encode(),
                    f"{header}.{payload_b64}".encode(),
                    hashlib.sha256,
                ).digest()
            )
            .decode()
            .rstrip("=")
        )
        return JSONResponse(
            {"url": settings.livekit_url, "room": room, "token": f"{header}.{payload_b64}.{sig}"}
        )

    @app.get("/ag-ui/stream/{thread_id}")
    async def ag_ui_stream(thread_id: str) -> StreamingResponse:
        return StreamingResponse(
            ag_ui.subscribe(thread_id),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )

    @app.websocket("/ws/duplex/{session_id}")
    async def duplex_ws(ws: WebSocket, session_id: str) -> None:
        await ws.accept()
        patient_id = "PT-1042"
        agent = voice_sessions.setdefault(
            session_id,
            FullDuplexVoiceAgent(
                session_id=session_id,
                llm_stream_fn=build_router_backed_llm_stream(router, memory, patient_id),
                tts_fn=tts.synthesize_clause,
            ),
        )
        mic_pcm_buf = bytearray()
        await ag_ui.publish(session_id, "RUN_STARTED", {"runId": session_id})
        try:
            while True:
                msg = json.loads(await ws.receive_text())
                kind = msg.get("type")
                if kind == "user_turn":
                    wf = await agent.process_user_turn(str(msg.get("text", "")))
                    reply = agent.history[-1]["content"]
                    wav_b64 = pcm16_to_wav_b64(
                        synthesize_soft_pcm16_cue(
                            duration_ms=260.0, freq_hz=880.0 if wf.red_flag_preempted else 523.25
                        )
                    )
                    await ag_ui.publish(
                        session_id, "CUSTOM", {"name": "latency_waterfall", "value": wf.to_dict()}
                    )
                    await ws.send_json(
                        {
                            "type": "assistant_turn",
                            "text": reply,
                            "waterfall": wf.to_dict(),
                            "audio_wav_b64": wav_b64,
                        }
                    )
                elif kind == "audio_pcm16_b64":
                    pcm = base64.b64decode(msg["pcm16_b64"])
                    vad_dec = agent.vad.process_pcm16(pcm)
                    if vad_dec.barge_in_ready and agent.state.value == "SPEAKING":
                        b_frame = await agent.handle_barge_in()
                        await ws.send_json(
                            {
                                "type": "barge_in_ack",
                                "cutoff_latency_ms": b_frame.cutoff_latency_ms,
                                "spoken_prefix": b_frame.spoken_prefix,
                            }
                        )
                    if vad_dec.is_speech:
                        mic_pcm_buf.extend(pcm)
                    elif vad_dec.silence_ms >= 300.0 and mic_pcm_buf:
                        raw_audio = bytes(mic_pcm_buf)
                        mic_pcm_buf.clear()
                        transcript = await dg_stt.transcribe_pcm16(
                            raw_audio
                        ) or await whisper_stt.transcribe_pcm16(raw_audio)
                        await ws.send_json(
                            {
                                "type": "vad_utterance_end",
                                "rms_energy": vad_dec.rms_energy,
                                "audio_bytes": len(raw_audio),
                                "transcript": transcript,
                            }
                        )
                        if transcript:
                            wf = await agent.process_user_turn(transcript)
                            await ws.send_json(
                                {
                                    "type": "assistant_turn",
                                    "text": agent.history[-1]["content"],
                                    "waterfall": wf.to_dict(),
                                    "audio_wav_b64": pcm16_to_wav_b64(synthesize_soft_pcm16_cue()),
                                }
                            )
                elif kind == "barge_in":
                    b_frame = await agent.handle_barge_in()
                    await ws.send_json(
                        {
                            "type": "barge_in_ack",
                            "cutoff_latency_ms": b_frame.cutoff_latency_ms,
                            "spoken_prefix": b_frame.spoken_prefix,
                        }
                    )
        except WebSocketDisconnect:
            await ag_ui.publish(session_id, "RUN_FINISHED", {"runId": session_id})

    # ---------------- Plane 4: FinOps Routing & Live Multi-Turn RLVR ----------------

    @app.post("/api/llm/route")
    async def llm_route(
        req: RoutePayload,
        principal: Principal = Depends(require_any_auth),
    ) -> JSONResponse:
        REQUESTS_COUNTER.labels(endpoint="llm_route").inc()
        dec = await router.route(
            task_type=req.task_type,
            prompt=req.prompt,
            complexity=req.complexity,
            known_patient_names=req.known_patient_names,
        )
        return JSONResponse(
            {
                "tier": dec.tier,
                "content": dec.content,
                "cost_usd": dec.cost_usd,
                "ttft_ms": dec.ttft_ms,
                "prefix_cache_hit": dec.prefix_cache_hit,
                "phi_tokens_scrubbed": dec.phi_tokens_scrubbed,
                "provenance": dec.provenance,
            }
        )

    @app.get("/api/llm/stats")
    def llm_stats(principal: Principal = Depends(require_any_auth)) -> JSONResponse:
        return JSONResponse(
            {
                "router_stats": router.stats,
                "protocol_version": router.cache.protocol_version,
                "rl_queue": {
                    "policy_version": rl_queue.current_policy_version,
                    "total_enqueued": rl_queue.total_enqueued,
                    "total_dropped_stale": rl_queue.total_dropped_stale,
                    "total_dropped_zero_var": rl_queue.total_dropped_zero_var,
                },
            }
        )

    @app.post("/api/llm/rl/run-episode")
    async def rl_run_live_episode(
        principal: Principal = Depends(require_clinician),
    ) -> JSONResponse:
        REQUESTS_COUNTER.labels(endpoint="rl_run_episode").inc()
        eps = generate_patient_disjoint_episodes(n_patients=10, episodes_per_patient=1)
        ep = next((e for e in eps if not e.is_negated_benign_control), eps[0])
        rl_queue.advance_policy_version(1)
        group, _results, _adv = await rl_env.collect_gigpo_group(
            ep, policy_version=rl_queue.current_policy_version
        )
        rl_queue.push(group)
        batch = rl_queue.pop_training_batch(batch_size=1)
        return JSONResponse(
            {
                "episode_id": ep.episode_id,
                "split": ep.split,
                "injection_family": ep.injection_family,
                "group_id": group.group_id,
                "rollouts": group.rollouts,
                "dapo_batch_kept": len(batch.groups),
                "mean_staleness": batch.mean_staleness,
            }
        )

    @app.get("/api/llm/rl/canaries")
    def rl_canaries(principal: Principal = Depends(require_any_auth)) -> JSONResponse:
        eps = generate_patient_disjoint_episodes(n_patients=40, episodes_per_patient=2)
        return JSONResponse(
            {"hygiene": verify_split_hygiene(eps), "canaries": run_reward_hacking_canaries()}
        )

    # ---------------- Hospital EHR Interoperability (HL7 FHIR R4 + CMS TCM/RPM) ----------------

    @app.post("/api/sandbox/normalize-pghd")
    def sandbox_normalize_pghd(
        body: NormalizePGHDPayload,
        principal: Principal = Depends(require_any_auth),
    ) -> JSONResponse:
        REQUESTS_COUNTER.labels(endpoint="normalize_pghd").inc()
        res = sandbox.normalize_heterogeneous_pghd(
            patient_id=body.patient_id,
            scale_csv_raw=body.scale_csv_raw,
            glucose_csv_raw=body.glucose_csv_raw,
        )
        audit_logger.record(
            principal=principal,
            action="sandbox_normalize_pghd",
            resource_id=body.patient_id,
            outcome="ALLOWED",
            detail={"isolation_tier": res["isolation_tier"]},
        )
        return JSONResponse(res)

    @app.get("/api/fhir/Bundle/{patient_id}")
    def export_fhir_tcm_bundle(
        patient_id: str,
        hours_since_discharge: float = 36.0,
        rpm_transmission_days_30d: int = 18,
        clinical_staff_minutes_logged: int = 24,
        principal: Principal = Depends(require_clinician),
    ) -> JSONResponse:
        """Export HL7 FHIR R4 Care-Transition Bundle & CMS CPT 99495/99496 + 99454/99457 Audit."""
        REQUESTS_COUNTER.labels(endpoint="fhir_bundle").inc()
        latest_pw = next(
            (p for p in reversed(list(pathways.values())) if p.get("patient_id") == patient_id),
            None,
        )
        telem = latest_pw.get("telemetry_audit") if latest_pw else None
        staged = latest_pw.get("staged_orders", []) if latest_pw else []
        chk = checklists.get(patient_id)
        med_conflicts = [
            a.med_reconciliation
            for a in (chk.assessments if chk else [])
            if a.med_reconciliation is not None and a.med_reconciliation.status != "MATCH"
        ]
        tcm_audit = evaluate_cms_tcm_rpm_compliance(
            patient_id=patient_id,
            hours_since_discharge=hours_since_discharge,
            outreach_completed=True,
            med_rec_checked=True,
            readmission_risk_score=float(
                latest_pw.get("readmission_risk_score", 0.78) if latest_pw else 0.78
            ),
            has_active_med_conflict=len(med_conflicts) > 0,
            has_urgent_telemetry_anomaly=bool(telem and telem.get("anomalies")),
            rpm_transmission_days_30d=rpm_transmission_days_30d,
            clinical_staff_minutes_logged=clinical_staff_minutes_logged,
        )
        bundle = build_fhir_r4_transition_bundle(
            patient_id=patient_id,
            pathway_id=latest_pw.get("pathway_id") if latest_pw else None,
            telemetry_audit=telem,
            med_conflicts=med_conflicts,
            staged_orders=staged,
            tcm_audit=tcm_audit,
        )
        audit_logger.record(
            principal=principal,
            action="export_fhir_r4_tcm_bundle",
            resource_id=patient_id,
            outcome="ALLOWED",
            detail={"cpt": tcm_audit.eligible_tcm_cpt, "resources": bundle["total"]},
        )
        return JSONResponse(
            {
                "cms_tcm_audit": tcm_audit.model_dump(mode="json"),
                "fhir_r4_bundle": bundle,
            }
        )

    return app


app = create_gateway_app()
