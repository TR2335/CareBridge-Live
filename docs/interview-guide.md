# CareBridge Live — Technical Interview Guide

## 30-Second Pitch
> **CareBridge Live** is a 2026 Hospital-at-Home post-discharge autonomous operations platform that closes the loop right after readmission-risk scoring (`MedIntel`). It combines (1) a `<500ms` full-duplex voice+camera check-in agent with `<1ms` red-flag preemption and `<150ms` barge-in, (2) a `--network=none` RPM telemetry sandbox + AXTree/Set-of-Mark Playwright agent driving no-API pharmacy/DME portals inside crash-recoverable 30-day Temporal workflows, (3) a dual-backend PostgreSQL `pgvector` / SQLite bi-temporal medication-reconciliation graph with HIPAA dual-retention forgetting, and (4) a HIPAA-safe SGLang/vLLM V1 FinOps router with an async multi-turn RLVR flywheel (OPD + DAPO/GiGPO/CISPO) guarded by 6 anti-reward-hacking canaries.

## 10 High-Frequency Architecture & ML Questions

1. **Why use a Code Sandbox in Healthcare when LLM-generated code on clinical data sounds risky?**
   - We *never* use the sandbox for prescribing or diagnosis. It executes strictly read-only longitudinal signal/telemetry math (Dexcom/Libre CGM AGP, ACC/AHA 72h HF weight slopes, PDC adherence) over untrusted vendor exports inside a `--network=none --read-only` container, and every output is independently cross-verified against deterministic `clinical_metrics.py` (`<=0.05` tol) before reaching a nurse.
2. **Why Playwright Browser Automation instead of FHIR APIs?**
   - Inpatient EHRs have FHIR R4 (covered in `MedicalAgent`), but real post-discharge workflows hit external legacy Specialty Pharmacy refill portals and Home DME/Mobile Phlebotomy portals that have *no open APIs*. Our agent runs a true AXTree + Set-of-Mark (`data-cb-mark`) planner loop with hostile DOM prompt-injection sanitization, origin allowlisting, and live screenshot streaming.
3. **How do you guarantee a Temporal worker crash never double-orders medication?**
   - Temporal replays deterministic workflow history while every side-effecting portal activity computes a domain-separated SHA-256 `idempotency_key` checked at BOTH `OrderIdempotencyLedger` and the target portal form (`data-duplicate="true"`). Verified by injecting a simulated SIGKILL right after portal submission and proving `orders_count == 1`.
4. **How does Bi-Temporal Memory solve Medication Reconciliation across transitions of care?**
   - Every edge tracks both **World Time** (`valid_from`, `valid_to`) and **System Time** (`ingested_at`, `invalidated_at`) with a partial unique index preventing conflicting active doses. When a patient holds a stale 20mg Furosemide bottle up to the camera after a Nov 4 titration to 60mg, reconciliation catches the 2-step supersession conflict immediately while clinicians can still query `as-of(Nov 2)` (`40mg`).
5. **How do you reconcile HIPAA "Right to Erasure" with 6-year statutory medical record retention?**
   - Dual-retention classes: `PII_ERASABLE` (raw voice audio, camera frames, chat vectors, non-statutory edges) are hard-deleted (`0` residual retrieval matches), while `HIPAA_STATUTORY_LOCK` clinical actions are pseudonymized into an append-only 6-year `hipaa_statutory_tombstones` table.
6. **How do you prevent barge-in from corrupting conversation history?**
   - `FullDuplexVoiceAgent` tracks emitted TTS clauses by audio playback cursor. On sustained VAD speech (`>150ms`), it cancels in-flight LLM/TTS tasks, flushes egress audio in `<150ms`, and commits strictly `[spoken_prefix] [interrupted]`—discarding unplayed tail tokens so the agent never assumes the patient heard them.
7. **Why upgrade from vanilla GRPO to OPD + DAPO + GiGPO + CISPO for multi-turn clinical RLVR?**
   - Offline SFT suffers exposure bias; **OPD/OPSD** provides dense on-policy reverse-KL supervision. Vanilla GRPO wastes batches on zero-variance prompts (**DAPO Dynamic Sampling** + **Clip-Higher 0.20/0.28** prevent entropy collapse), struggles with multi-turn credit assignment (**GiGPO** groups rollouts by canonical anchor state without a critic), and stalls GPUs on slow Playwright/sandbox tails (**AReaL/SkyRL async staleness queue + CISPO** stop-gradient clipped IS weights keep gradients flowing smoothly).
8. **How do you stop RL policies from reward-hacking clinical verifiers?**
   - Multiplicative safety veto gates (missed red flag, unauthorized order, or obeyed injection immediately zero reward), `>=35%` benign/negated controls defeating "Cry Wolf" over-escalation, hidden randomized telemetry seeds preventing hardcoding, PROVE evidence-trace grounding, disjoint seen/unseen prompt-injection families, and observation-token loss masking (`grad[DOM tokens] == 0.0` verified via PyTorch `.backward()`).
9. **Why is SGLang RadixAttention / vLLM V1 KV Prefix Caching unusually effective here?**
   - Every voice check-in, portal step, and triage call shares a byte-stable 10k-token ACC/AHA+ADA clinical protocol + schema prefix (`CAREOPS_PROTOCOL_PREFIX`), with dynamic patient context appended strictly in the suffix—maximizing tree KV-cache reuse while keeping PHI on-prem.
10. **What fails closed in production (`CAREBRIDGE_ENV=prod`)?**
    - Demo Bearer tokens are rejected at startup (`SecurityConfigError`), `AUTH_HMAC_SECRET` is mandatory, cross-patient BOLA returns `403`, missing clinician approval refuses portal submission, and PostgreSQL initialization failures raise rather than silently falling back to SQLite.
