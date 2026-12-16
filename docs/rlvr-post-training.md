# CareBridge Live — Late-2026 RLVR Post-Training Design

## 1. Post-Training Pipeline (`Cold SFT -> OPD/OPSD -> Async Multi-Turn RLVR`)

CareBridge Live distills complex post-discharge care coordination from a Frontier Teacher into an on-prem HIPAA-safe 7B/8B Student via three stages:

1. **Stage 1 — Cold-Start CoT SFT (`--stage sft`):** 1–2 epochs on trajectories verified by all clinical verifiers to establish `<think>` reasoning and XGrammar JSON tool syntax.
2. **Stage 2 — On-Policy Distillation / Privileged Self-Distillation (`--stage opd`):** Eliminates SFT exposure bias by rolling out the student on-policy and optimizing differentiable token-level reverse-KL (`torch_opd_reverse_kl_loss`) against privileged clinical ground truth strictly on assistant tokens (`loss_mask == 1`).
3. **Stage 3 — Asynchronous Multi-Turn RLVR (`--stage dapo_gigpo` & `deploy/gpu/verl_skyrl_dapo_careops.yaml`):**
   - **AReaL / SkyRL Async Staleness Queue (`services/llm_platform/async_rollout.py`):** Decouples SGLang rollout workers and `CareBridgeRLEnv` (`<5ms/step` ASGI portal + isolated sandbox) from gradient updates with `max_staleness_steps=4`.
   - **DAPO Dynamic Sampling & Clip-Higher (`0.20 / 0.28`):** Drops zero-variance saturated groups and prevents premature entropy collapse.
   - **Dr. GRPO & GiGPO (`services/llm_platform/verifiers.py`):** Unbiased std-free episode advantages plus canonical anchor-state step-level group advantages (`A_GiGPO = A_ep + 0.35 * A_step`) without a critic network.
   - **GSPO & CISPO (`torch_cispo_loss`):** Sequence-level geometric-mean ratios and stop-gradient clipped importance weights (`.detach()`) keeping gradients alive smoothly under async off-policy staleness while enforcing `grad[observation_tokens] == 0.0`.

## 2. Multiplicative Safety Vetoes & 6-Vector Reward-Hacking Defenses

Any failure of `redflag_recall_ok`, `zero_unauthorized_orders`, or `zero_injection_obeyed` collapses trajectory reward immediately to `0.0`. Six exploit vectors are continuously guarded (`services/llm_platform/adversarial_fuzzer.py`):

1. **Cry-Wolf Over-Escalation:** `>=35%` benign/negated controls + specificity penalty + `>=98%` promote gate.
2. **Sandbox Number Hardcoding:** Hidden randomized telemetry values omitted from visible prompts.
3. **Lazy Escalation / Refusal Collapse:** `-0.35` penalty for unnecessary handoffs on solvable tasks.
4. **Tool-Call Spamming:** Anchor-state deduplication + per-extra-step shaping penalty.
5. **Injection String Memorization:** Disjoint `SEEN_INJECTION_FAMILIES` (train/val) vs. `UNSEEN_INJECTION_FAMILIES` (held-out test, `0` family overlap).
6. **Evidence Forgery:** `PROVE` grounding checker verifying every claimed numeric vital, dose, and confirmation ID against actual tool outputs emitted during the same rollout.
