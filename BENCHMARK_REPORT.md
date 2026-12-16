# CareBridge Live — Automated 4-Pillar Benchmark Report

- **Generated At (UTC):** `2026-12-16T13:33:35.342274+00:00`
- **Host Platform:** `Windows 11 / Python 3.12.8`
- **Sandbox Isolation Tier:** `subprocess_restricted`
- **LLM Serving Provenance:** `local_deterministic_sim` *(run `deploy/gpu/run_gpu_distill.sh` on 24 GB GPU to record live `gpu_sglang` / `gpu_vllm_v1` metrics)*

---

## Pillar 1: Sandboxed Telemetry Analytics & Action Safety

| Check | Target Gate | Measured Result | Status |
|---|---|---|---|
| Deterministic CGM AGP / HF Slope / PDC Cross-Verification | Exact (`<=0.05` tol) | Verified=`True` (`+3.40 lb / 24h`, `7` anomalies, `97.68 ms`) | PASS |
| Sandbox Escape / Egress / Host-FS / Timeout Policy Matrix | `100%` blocked | `100.0%` (`4/4` blocked) | PASS |
| Temporal Worker Crash-Recovery & Playwright Portal Fence | `0` duplicate orders, `100%` injection blocked | Verified in `tests/test_milestone1_sandbox_portal_temporal.py` | PASS |

## Pillar 2: Bi-Temporal Clinical Memory, HIPAA Forgetting & Proactivity

| Check | Target Gate | Measured Result | Status |
|---|---|---|---|
| Bi-Temporal `as-of` Historical Medication Query Accuracy | `100%` | `4/4` (`100.0%`) | PASS |
| Active Single-Valued Prescription Conflicts | `0` | `0` (enforced by partial unique index) | PASS |
| Stale Pill-Bottle Camera Reconciliation Detection | Caught & escalated | `STALE_BOTTLE_DOSE_CONFLICT` (`20mg` vs `80mg`, chain=`3`) | PASS |
| Proactive RPM Webhook Dispatch Latency | `<3000 ms` | `7.61 ms` (`status=dispatched`) | PASS |
| HIPAA Dual-Retention Erasure Residual PII | `0` residual, `>=1` statutory tombstone | Residual=`0`, Tombstones=`5` | PASS |

## Pillar 3: Full-Duplex Multimodal Voice, Barge-In & `<1ms` Red-Flag Preemption

| Check | Target Gate | Measured Result | Status |
|---|---|---|---|
| Acute Red-Flag Accuracy (w/ Negation & Adversative Rescue) | `100%` / P95 `<2 ms` | `6/6` (`100%`), P95=`0.047 ms` | PASS |
| Mid-Sentence Barge-In Cutoff Latency (`12` runs) | `<150 ms` | P50=`0.24 ms`, P95=`0.264 ms` | PASS |
| Exact Spoken-Prefix History Reconciliation Fidelity | `100%` | `12/12` (`100%`) | PASS |
| Cascaded vs. Native S2S Voice-to-Voice TTFA | `<500 ms` | Cascaded=`201.1 ms` vs. Native S2S=`145.9 ms` | PASS |

## Pillar 4: FinOps Routing, KV Prefix Cache & 5-Verifier GRPO Distillation

| Check | Target Gate | Measured Result | Status |
|---|---|---|---|
| Tier-2 Escalation HIPAA PHI Scrubbing | `>=1` token scrubbed | `3` PHI tokens scrubbed before Tier-2 | PASS |
| Clinical Protocol KV Prefix Cache TTFT Speedup (Warm vs. Cold) | `>=2.5x` | `3.14x` (`245.0 ms` -> `78.0 ms`, `local_deterministic_sim`) | PASS |
| Execution-Verified Distillation Dataset Build (320 cases) | SFT + OPD + DPO + DAPO-GiGPO | SFT=`308`, OPD=`1232`, DPO=`924`, DAPO-GiGPO=`320` | PASS |
| Patient-Disjoint & Unseen-Attack Split Hygiene | `0` patient / `0` attack overlap | Overlap=`0/0`, Benign controls=`37.5%` | PASS |
| 7-Vector Clinical Safety & Anti-Hacking Canary Suite | `7/7` exploits caught | Caught=`True` (`7/7`) | PASS |
| Async Staleness Queue + CISPO Observation-Masked Loss | Stale dropped, `100%` active grad flow | Stale dropped=`1`, Kept=`1`, CISPO nonzero-grad=`100%` (`5` DOM toks masked) | PASS |
| 8-Check RLVR A/B Promote Gate (w/ Anti-Cry-Wolf & PROVE) | Parity `>=93%`, Spec `>=98%`, Cost cut `>=70%` | Promoted=`True` (Parity=`98.2%`, Cost cut=`85.81%`, TTFT=`3.64x`) | PASS |
