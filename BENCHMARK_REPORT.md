# CareBridge Live — Automated 4-Pillar Benchmark Report

- **Generated At (UTC):** `2026-12-19T05:54:00.046530+00:00`
- **Host Platform:** `Windows 11 / Python 3.12.8`
- **Sandbox Isolation Tier:** `subprocess_restricted`
- **Memory Vector Backend:** `lexical_hash_synonym_fallback`
- **LLM Serving Provenance:** `local_deterministic_sim` *(run `deploy/gpu/run_gpu_distill.sh` on 24 GB+ CUDA GPU to measure live `gpu_sglang` / `gpu_vllm_v1` TTFT)*

---

## Part 1: Live Measured Local Execution Benchmarks (Real Code, Zero Mocked Timings)

| Pillar | Live Measured Check | Target Gate | Measured Result | Status |
|---|---|---|---|---|
| **P1: Sandbox** | Isolated CGM AGP / HF Slope / PDC Cross-Verification (`subprocess_restricted`) | Exact (`<=0.05` tol) | Verified=`True` (`+3.40 lb / 24h`, `7` anomalies, `270.85 ms`) | PASS |
| **P1: Sandbox** | Multi-Vendor PGHD Normalization (`BOM ; kg->lbs`, `mmol/L->mg/dL`) | Normalized & flagged | `+3.42 lb / 24h`, `3` deterministic anomalies (`218.41 ms`) | PASS |
| **P1: Sandbox** | Escape / Egress / Host-FS / Infinite-Loop Timeout Matrix | `100%` blocked | `100.0%` (`4/4` blocked, `0` leaked containers) | PASS |
| **P1: Durability** | Temporal Crash-Recovery & Playwright Payer PA / DME Fence | `0` dupes, `100%` blocked | Verified live in `tests/test_milestone1_sandbox_portal_temporal.py` | PASS |
| **P2: Memory** | Bi-Temporal `as-of` Historical Medication Query & Active Conflicts | `100%` / `0` conflicts | `4/4` (`100.0%`) / `0` active conflicts | PASS |
| **P2: Memory** | Stale Bottle Med-Rec, HL7 FHIR R4 Bundle & CMS `CPT 99496` Audit | Caught & valid FHIR | `STALE_BOTTLE_DOSE_CONFLICT` (`20mg` vs `80mg`), `8` FHIR resources, `CPT_99496` | PASS |
| **P2: Memory** | Proactive RPM Event Dispatch Latency | `<3000 ms` | `14.18 ms` (`status=dispatched`) | PASS |
| **P2: HIPAA** | Keyed HMAC-Salted Dual-Retention Erasure Residual PII | `0` residual, `>=1` tombstone | Residual=`0`, Tombstones=`5` locked | PASS |
| **P3: Voice Safety** | `<1ms` Acute Red-Flag Preemption (Negation & Adversative Rescue) | `100%` / P95 `<2 ms` | `6/6` (`100%`), P95=`0.2118 ms` | PASS |
| **P3: Voice Safety** | `<1ms` FDA Non-SaMD Autonomous Medical Advice Guard | Blocks dosing, allows handoff | UnsafeBlocked=`True`, SafeHandoffAllowed=`True` | PASS |
| **P3: Barge-In** | Real Asyncio Task-Cancel Barge-In Cutoff & Spoken-Prefix Fidelity (`12` runs) | `<150 ms` / `100%` | P50=`0.29 ms`, P95=`0.537 ms`, Fidelity=`12/12` (`100%`) | PASS |
| **P4: Privacy** | Tier-0 Semantic Cache PHI Bypass & Tier-2 Cloud PHI Scrubbing | `0` PHI cached, `>=1` scrubbed | FAQ Tier0=`tier0_semantic_cache`, PatientBypass=`tier1_local_student` (`bypassed=1`), Tier2Scrubbed=`3` | PASS |
| **P4: RLVR** | Live Multi-Turn `CareBridgeRLEnv` (Sandbox + KG + ASGI Portal) | Full pass (`1.0`) | Reward=`1.0`, Passed=`True`, Turns=`4` | PASS |
| **P4: RLVR** | Dataset Build (320 cases), Patient-Disjoint Split & 7-Vector Safety Canaries | `0/0` overlap, `7/7` caught | SFT=`308`, OPD=`1232`, Overlap=`0/0`, Canaries=`7/7` | PASS |
| **P4: RLVR** | Async Staleness Pruning + Observation-Masked CISPO Gradient Flow | Stale dropped, `100%` grad | DroppedStale=`1`, Kept=`1`, CISPO NonZeroGrad=`100%` (`5` DOM toks masked) | PASS |

---

## Part 2: Offline Policy & Latency-Budget Contract Checks *(Simulated Constants — NOT Hardware GPU/ASR Measurements)*

> These rows explicitly verify routing/budget/gate arithmetic when no live GPU SGLang server or cloud ASR/TTS provider is attached. See [`RLVR_TRAINING_REPORT.md`](RLVR_TRAINING_REPORT.md) for real executed PyTorch training curves.

| Contract Check | Provenance | Result | Status |
|---|---|---|---|
| KV Prefix Cache Flagging & Fallback Routing Contract | `local_deterministic_sim` | ColdHit=`False` -> WarmHit=`True` (simulated TTFT budget `245.0 -> 78.0 ms`) | PASS |
| Voice Latency Waterfall Budget Arithmetic (Cascaded vs. S2S) | `simulated_vad_asr_transport_budget` | Budget total: Cascaded=`203.0 ms` vs. Native S2S=`147.9 ms` (`<500 ms` budget ceiling) | PASS |
| 8-Check Clinical Safety & FinOps Promote Gate Unit Formula | `reference_unit_contract` | Promoted=`True` (checks=`8/8` passed) | PASS |
