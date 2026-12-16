# CareBridge Live

**2026 Hospital-at-Home (HaH) & Post-Discharge Autonomous Care Operations Platform**

CareBridge Live closes the clinical operations loop *after* inpatient readmission-risk prediction (e.g., `MedIntel`), managing high-risk discharged Heart Failure / T2DM / COPD patients across four decoupled, production-hardened AI planes:

1. **Sandboxed Telemetry Action, No-API Health Portals & Durable 30-Day Pathways** (`services/sandboxes/`, `services/orchestrator/`):
   - **Hardened Telemetry Sandbox** (`gvisor` -> `docker_hardened` -> `subprocess_restricted`) parsing untrusted CGM/HF/BP uploads to compute ADA Consensus AGP (`TIR`, `TBR L1/L2`, `%CV`), ACC/AHA 24h/7d weight-gain slopes, and PDC refill gaps—cross-verified against deterministic clinical formulas (`services/common/clinical_metrics.py`).
   - **Real Playwright + CDP Health Portal Agent** (AXTree + Set-of-Mark overlays + live frame streaming + strict origin allowlist + hostile DOM prompt-injection fence) operating two **no-API** HTML portals (`world/pharmacy_portal`, `world/dme_lab_portal`).
   - **Temporal 30-Day `PostDischargePathwayWorkflow`**: Enforces **Zero Autonomous Clinical Orders** (pauses durably on `clinician_approval` Signal), survives worker crashes with **0 duplicate submissions** via `OrderIdempotencyLedger`, and executes durable follow-up windows.
2. **Bi-Temporal Clinical Memory, HIPAA Dual-Retention Forgetting & Proactive RPM Bus** (`services/memory_events/`):
   - Graphiti-style bi-temporal KG (`valid_from/to` World Time + `ingested_at/invalidated_at` System Time + `superseded_by` audit chain) with a partial unique index preventing conflicting active medication orders, `as-of` clinical time-travel queries, and stale pill-bottle reconciliation.
   - TTL expiry, Ebbinghaus salience decay, nightly Procedural Playbook consolidation, and **HIPAA Dual-Retention Erasure** (hard-deleting raw audio/camera/chat PII while preserving pseudonymized 6-year statutory clinical audit tombstones).
   - **Proactive Event Bus** with `event_id` deduplication, RPM flap suppression, and scheduled Refill-Gap Watchdog.
3. **Real-Time Full-Duplex `<500ms` Multimodal Voice/Vision & 2026 AG-UI Console** (`services/voice_multimodal/`, `apps/web/`):
   - Pipecat-style composable frame pipeline over LiveKit WebRTC SFU + direct WebSocket duplex transport, Streaming PCM16 VAD + Smart Turn semantic endpointing, **`<1ms` Deterministic Red-Flag Preemption** (with clause-level negation immunity and adversative rescue), **`<150ms` Barge-In** with exact audio-cursor **Spoken-Prefix Reconciliation**, and a **4-Step Pill-Bottle / Home-Meter Visual Checklist** with sharpness coaching.
   - **2026 AG-UI Protocol SSE Bridge** powering a 4-view **Next.js (TypeScript)** Patient & Nurse Command Console (`apps/web/`).
4. **HIPAA-Safe Self-Hosted Serving (SGLang RadixAttention / vLLM V1), FinOps & Late-2026 Multi-Turn RLVR Flywheel** (`services/llm_platform/`, `deploy/`):
   - Byte-stable clinical protocol prefix (`CAREOPS_PROTOCOL_PREFIX`) for KV prefix caching (`>=85%` reuse), **XGrammar** constrained JSON decoding, Multi-LoRA routing, 3-tier FinOps Router (`Tier 0` Protocol-Versioned Semantic Cache -> `Tier 1` On-Prem Student -> `Tier 2` PHI-Scrubbed Frontier Teacher).
   - **Late-2026 Post-Training Suite (`Cold SFT -> OPD/OPSD On-Policy Distillation -> Async Multi-Turn RLVR`):** Supports **GRPO, Dr. GRPO, DAPO (Clip-Higher + Dynamic Sampling), GSPO (Sequence-Level IS), CISPO (Async Staleness Stop-Grad IS), and GiGPO (Two-Level Episode + Anchor-State Credit Assignment)**, **AReaL/SkyRL** staleness-bounded rollout queues, **Observation-Token Loss Masking**, **PROVE Evidence Grounding**, a **6-Vector Clinical Reward-Hacking Canary Suite**, and turnkey `verl`/SGLang GPU configs (`deploy/gpu/verl_skyrl_dapo_careops.yaml`).

> **Clinical Safety & Security Notice:** Engineering platform for clinical operations & decision support demonstrations. All medication refills, DME replacements, and mobile lab orders require authenticated clinician sign-off (`Authorization: Bearer demo-clinician-token` / `demo-admin-token` in `dev`; fail-closed HMAC signed tokens required when `CAREBRIDGE_ENV!=dev`); acute red flags immediately escalate to clinical/emergency care.

---

## Quickstart (Zero-Daemon Windows / Linux / macOS)

```powershell
# 1. Create Python 3.12 environment & install dependencies
uv venv --python 3.12 .venv
uv pip install --python .\.venv\Scripts\python.exe -e ".[dev]"
.\.venv\Scripts\playwright.exe install chromium

# 2. Run full automated test suite (includes real Playwright Chromium & Temporal crash-recovery!)
.\.venv\Scripts\pytest.exe -v

# 3. Lint & static quality checks
.\.venv\Scripts\ruff.exe check services world eval tests

# 4. Generate 4-pillar verified benchmark report (BENCHMARK_REPORT.md)
.\.venv\Scripts\python.exe -m eval.run_benchmarks

# 5. Launch the full live backend stack (World Portals :8101-:8103 + Unified Gateway :8000)
.\.venv\Scripts\python.exe scripts\start_local.py

# 6. In a second terminal, launch the live-wired Next.js TypeScript Command Console (:3000)
cd apps\web
npm install
npm run typecheck
npm run build
npm run dev
```

## Multi-Profile Docker & 24 GB GPU Burst Deployment

```bash
# Core services (Postgres+pgvector, Redis, Temporal + UI)
docker compose -f deploy/docker-compose.yml --profile core up -d

# Full-duplex WebRTC SFU (LiveKit)
docker compose -f deploy/docker-compose.yml --profile core --profile voice up -d

# 24 GB GPU Serving (SGLang RadixAttention + XGrammar) or vLLM V1 (--profile gpu-vllm)
docker compose -f deploy/docker-compose.yml --profile gpu up -d

# End-to-end 24 GB GPU QLoRA SFT -> Critic-Free GRPO Distillation & Multi-LoRA Serving
bash deploy/gpu/run_gpu_distill.sh
```
