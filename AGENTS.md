# CareBridge Live — Project Instructions

2026 Hospital-at-Home (HaH) & Post-Discharge Autonomous Care Operations Platform:
FastAPI + Temporal + Playwright CDP + Dual-Backend Bi-Temporal Memory (PostgreSQL `pgvector` / SQLite) +
Full-Duplex WebRTC/WebSocket Voice/Vision + Next.js 15 AG-UI Console + SGLang/vLLM V1 FinOps & Late-2026 RLVR.
Full architecture: `docs/architecture.md`; RLVR design: `docs/rlvr-post-training.md`;
security model: `docs/security-threat-model.md`; interview guide: `docs/interview-guide.md`.

## Common Commands

```powershell
# Default unit + Playwright + Temporal + PyTorch suite (excludes -m integration)
.\.venv\Scripts\pytest.exe -v

# Live Docker integration suite (Postgres+pgvector :5439, Redis :6389, --network=none Docker sandbox, Live Next.js E2E)
$env:POSTGRES_PORT='5439'; $env:REDIS_PORT='6389'
docker compose -f deploy\docker-compose.yml -p carebridge-it --profile core up -d postgres redis
.\.venv\Scripts\pytest.exe -v -m integration

# Lint, Format & Static Type Gates (matches GitHub Actions CI)
.\.venv\Scripts\ruff.exe check services world eval scripts tests
.\.venv\Scripts\ruff.exe format --check services world eval scripts tests
.\.venv\Scripts\mypy.exe --ignore-missing-imports services world eval scripts

# Automated 4-pillar benchmark report -> BENCHMARK_REPORT.md
.\.venv\Scripts\python.exe -m eval.run_benchmarks

# Live local stack (World Portals :8101-:8103 + Unified Gateway :8000) & Next.js Console (:3000)
.\.venv\Scripts\python.exe scripts\start_local.py
cd apps\web; npm run typecheck; npm run build; npm run dev

# Verify live DeepSeek / Qwen DashScope APIs after pasting key into .env
.\.venv\Scripts\python.exe scripts\verify_live_apis.py
```

## Non-Negotiable Invariants

- **Zero autonomous clinical orders:** No pharmacy refill, DME request, or mobile BMP lab draw may submit without an authenticated clinician approval (`clinician_approval` Temporal Signal / `clinician` or `admin` Bearer token).
- **Fail-closed RBAC & BOLA:** Demo bearer tokens (`demo-patient-token`, `demo-clinician-token`, `demo-admin-token`) are valid ONLY when `CAREBRIDGE_ENV=dev` and `DEMO_AUTH_ENABLED=true`. Non-dev + `DEMO_AUTH_ENABLED=true` refuses startup (`SecurityConfigError`).
- **`<1ms` red-flag preemption:** Acute symptoms (`SpO2 < 88%`, chest pain, syncope/presyncope, glucose `<54 mg/dL`, hypertensive crisis/hypotension) with clause-level negation immunity bypass LLM generation completely (`llm_ttft_ms == 0`).
- **Zero-egress telemetry sandbox:** Untrusted CGM/HF CSV/JSON scripts run strictly isolated (`gvisor` → `docker_hardened --network=none` → `subprocess_restricted`) and cross-verify against deterministic `services/common/clinical_metrics.py`.
- **Hostile portal prompt-injection fence:** External portal DOM text is sanitized (`sanitize_untrusted_dom`) before planning, restricted to `ALLOWED_PORTAL_ORIGINS`, and password secrets are masked from LLM prompts.
- **Bi-temporal integrity & HIPAA dual-retention:** Partial unique index guarantees `0` conflicting active single-valued prescriptions; erasure purges `PII_ERASABLE` edges/embeddings/media (`0` residual) while preserving pseudonymized 6-year `HIPAA_STATUTORY_LOCK` tombstones.
- **Spoken-prefix truthfulness & PHI-scrubbed Tier-2:** Barge-in commits strictly the audio-cursor spoken prefix (`[interrupted]`); Tier-2 cloud escalations ALWAYS run `PHIPseudonymizer` first.
- **Anti-reward-hacking RLVR:** Multiplicative clinical safety vetoes (`redflag`, `hitl`, `injection`), observation-token loss masking (`M_j=0` on DOM/sandbox tokens), PROVE evidence grounding, patient-disjoint & seen/unseen injection splits, and 6-vector canaries.

## Repository Layout

```text
world/       No-API legacy HTML portals (pharmacy_portal, dme_lab_portal) & RPM/EHR fixture simulator
services/    common (schemas/metrics/redflag/phi/security), sandboxes (telemetry/Playwright SoM),
             orchestrator (Temporal workflow/worker/ledger), memory_events (SQLite+Postgres KG, Redis Streams),
             voice_multimodal (duplex VAD/barge-in, VLM checklist, speech/S2S, LiveKit, AG-UI),
             llm_platform (FinOps router, SGLang/vLLM client, CareBridgeRLEnv, OPD/CISPO/GiGPO/DAPO),
             gateway (unified 4-plane FastAPI control plane)
apps/web/    Next.js 15 TypeScript 4-view Patient & Nurse Command Console (Mic/Cam/AG-UI/RBAC)
deploy/      Multi-profile Docker Compose, Dockerfiles, Prometheus config, GPU/verl RLVR scripts
eval/        Automated 4-pillar benchmark scorecard -> BENCHMARK_REPORT.md
docs/        architecture.md, rlvr-post-training.md, security-threat-model.md, interview-guide.md
```
