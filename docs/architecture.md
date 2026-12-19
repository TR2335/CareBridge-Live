# CareBridge Live — System Architecture

## 1. End-to-End Portfolio Role

CareBridge Live is the fourth healthcare AI system in the clinical continuum, deliberately scoped with **zero overlap** against clinical Q&A (`CDSS_RAG`), clinician consultation (`MedicalAgent`), and inpatient risk scoring (`MedIntel`):

1. `MedIntel` flags an inpatient with high **30-day readmission risk** (e.g., Heart Failure + T2DM, risk `0.78`).
2. `CareBridge Live` enrolls the discharged patient into a **30-day durable Hospital-at-Home operational pathway**, combining live voice+camera check-ins, isolated physiological signal analytics, no-API pharmacy/DME portal execution under clinician sign-off, bi-temporal medication reconciliation, and HIPAA-safe on-prem RLVR serving.

## 2. Four-Plane Architecture

```mermaid
flowchart TB
    subgraph World["Self-Contained Hospital-at-Home World (world/)"]
        Pharm["Legacy Specialty Pharmacy Portal (:8101, No-API HTML + Fax Injection)"]
        DME["Home DME & Mobile Lab Portal (:8102, No-API HTML)"]
        Sim["RPM/EHR Webhook & CGM/HF/Bottle Simulator (:8103)"]
    end

    subgraph Plane1["Plane 1: Bi-Temporal Memory & Proactive Bus"]
        PG["PostgreSQL 16 + pgvector / SQLite Parity (Partial Unique Index + HIPAA Tombstones)"]
        Bus["Proactive Event Bus (Redis Streams + Dedup + Flap Cooldown + Refill Cron)"]
        Sim -->|Webhooks| Bus
        Bus <--> PG
    end

    subgraph Plane2["Plane 2: Durable 30-Day Pathways & Sandboxed Action"]
        Temp["Temporal Workflow & Worker (PostDischargePathwayWorkflow + OrderIdempotencyLedger)"]
        Sbx["Telemetry Sandbox (gVisor / Docker --network=none / Restricted Subprocess)"]
        Bot["Playwright CDP Agent (AXTree + Set-of-Mark + Injection Fence + Live Stream)"]
        Bus -->|Proactive Launch| Temp
        Temp <--> Sbx
        Temp <--> Bot
        Bot -.->|DOM Forms| Pharm
        Bot -.->|DOM Forms| DME
    end

    subgraph Plane3["Plane 3: Full-Duplex Multimodal Voice/Vision & AG-UI Console"]
        Web["Next.js 15 TypeScript Console (:3000) (Live Mic/Cam + AG-UI SSE + RBAC)"]
        GW["Unified Control-Plane Gateway (:8000) (RBAC + HIPAA Audit + Duplex WS + AG-UI)"]
        LK["LiveKit WebRTC SFU (:7880)"]
        Web <-->|WebSocket + AG-UI SSE + REST| GW
        Web <-->|WebRTC| LK
        GW <--> Temp
        GW <--> PG
    end

    subgraph Plane4["Plane 4: HIPAA On-Prem Serving, FinOps & Async Multi-Turn RLVR"]
        Router["3-Tier FinOps Router (Tier 0 Redis Semantic Cache / Tier 1 Local / Tier 2 PHI-Scrubbed)"]
        Serve["SGLang RadixAttention / vLLM V1 (:8010) (10k Policy Prefix + XGrammar + Multi-LoRA)"]
        RL["CareBridgeRLEnv + Async Staleness Queue (OPD/OPSD + DAPO/GiGPO/CISPO/GSPO)"]
        GW --> Router
        Router --> Serve
        RL -->|Hot-Swap LoRA| Serve
    end
```

## 3. Dual-Backend Parity

| Subsystem | Zero-Daemon Local / CI (`CAREBRIDGE_BACKEND=local`) | Container / Prod (`CAREBRIDGE_BACKEND=docker\|prod`) |
|---|---|---|
| Bi-Temporal KG & Vectors | SQLite (`policy_med_kg_edges`, partial unique index, `lexical_hash_synonym_fallback` BLAS cosine) | PostgreSQL 16 + `pgvector` (`FOR UPDATE`, `<=>` cosine distance, optional `openai_compat_embeddings`) |
| Event Bus & Cache | In-memory `ProactiveEventBus` + `ProtocolVersionedSemanticCache` (PHI bypass) | `RedisStreamsEventAdapter` (`XGROUP`/`XACK`/DLQ) + `RedisProtocolSemanticCache` (PHI bypass) |
| Durable Workflows | Temporal SDK time-skipping + local durable gateway (`payer_pa_release`, `dme_home_health_referral`) | Temporal Server (`:7233`) + standalone `services.orchestrator.worker_main` |
| Telemetry Sandbox | `docker_hardened` (when Docker online) or `subprocess_restricted` | `gvisor` (`--runtime=runsc`) or `docker_hardened` (`--network=none --read-only --cap-drop=ALL`) |
| Voice & WebRTC | Authenticated Duplex WebSocket (`?token=` / BOLA) + 3-step non-diagnostic visual checklist | LiveKit WebRTC SFU + `CareBridgeLiveKitWorker` + Deepgram/Cartesia/Whisper/Realtime S2S + Cloud VLM |
| LLM Serving | Cloud Teacher API (PHI-scrubbed) + deterministic offline sim | SGLang RadixAttention or vLLM V1 + XGrammar + Multi-LoRA (`--profile gpu`) |

## 4. Deployment Topology: Unified Gateway vs. Standalone Plane Entrypoints

CareBridge Live intentionally supports **two deployment topologies** over the exact same domain modules:

1. **Unified Control-Plane Gateway (`services/gateway/app.py`, port `:8000`) — Default Local & Single-Container Mode:**
   Composes Planes 1–4 in-process with shared fail-closed RBAC + HIPAA audit logging (`services/common/security.py`), authenticated SSE (`/ag-ui/stream/{thread_id}`) and Duplex WebSocket (`/ws/duplex/{session_id}`), event-driven CMS TCM/RPM activity tracking (`/api/fhir/Bundle/{patient_id}`), and cross-plane HIPAA erasure (`/api/memory/hipaa/erase/{patient_id}`). Integrates live over HTTP with `world/pharmacy_portal` (`:8101`), `world/dme_lab_portal` (`:8102`), and `world/rpm_ehr_sim` (`:8103`, via `GET /fixtures/{patient_id}/telemetry` and `POST /api/webhooks/rpm`).
2. **Horizontally Scalable Per-Plane Services — Production Multi-Pod Mode:**
   Each plane also ships an independent ASGI/worker entrypoint (`services/memory_events/api.py`, `services/voice_multimodal/api.py`, `services/llm_platform/api.py`, `services/orchestrator/worker_main.py`) so high-concurrency hospital deployments can scale voice/WebRTC media workers, Temporal workflow workers, and GPU serving routers independently behind an API gateway.
