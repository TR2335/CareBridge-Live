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
| Bi-Temporal KG & Vectors | SQLite (`policy_med_kg_edges`, partial unique index, BLAS cosine) | PostgreSQL 16 + `pgvector` (`FOR UPDATE`, `<=>` cosine distance) |
| Event Bus & Cache | In-memory `ProactiveEventBus` + `ProtocolVersionedSemanticCache` | `RedisStreamsEventAdapter` (`XGROUP`/`XACK`/DLQ) + `RedisProtocolSemanticCache` |
| Durable Workflows | Temporal SDK time-skipping + local durable gateway | Temporal Server (`:7233`) + standalone `services.orchestrator.worker_main` |
| Telemetry Sandbox | `docker_hardened` (when Docker online) or `subprocess_restricted` | `gvisor` (`--runtime=runsc`) or `docker_hardened` (`--network=none --read-only --cap-drop=ALL`) |
| Voice & WebRTC | Duplex WebSocket (live Mic PCM16 + WebAudio WAV + Webcam PNG) | LiveKit WebRTC SFU + `CareBridgeLiveKitWorker` + Deepgram/Cartesia/Whisper/Realtime S2S |
| LLM Serving | Cloud Teacher API (PHI-scrubbed) + deterministic offline sim | SGLang RadixAttention or vLLM V1 + XGrammar + Multi-LoRA (`--profile gpu`) |
