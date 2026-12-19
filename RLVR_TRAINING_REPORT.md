# CareBridge Live — Late-2026 Multi-Stage RLVR Training Report

- **Generated At (UTC):** `2026-12-19T07:08:20.521183+00:00`
- **Trainer Backend:** `local_torch` (`device=cpu`)
- **RL Policy Loss:** `CISPO` + `GiGPO` + `DAPO Dynamic Sampling & Clip-Higher (0.20/0.28)` + `Observation Masking (M_j=0)`
- **Policy Architecture:** `CareOpsCausalPolicyLM` (`total=209,248` params, `LoRA trainable=23,200` params)
- **Patient-Disjoint Splits:** `train=256`, `val=24`, `test_unseen=40` (Patient Overlap=`0`, Attack-Family Overlap=`0`, Benign Controls=`37.5%`)
- **7-Vector Clinical Safety & Anti-Hacking Canaries:** `7/7 CAUGHT (PASS)`
- **Total Wall Time:** `142.91 s`

> **Hardware Transparency Note:** This report records a genuine end-to-end PyTorch autograd + LoRA training run (`Cold SFT -> OPD Reverse-KL -> Async Staleness CISPO+GiGPO`) executed locally on CPU `CareOpsCausalPolicyLM` to verify mathematical convergence, observation-mask zero-gradient invariance, frozen-reference KL stability, and held-out unseen-injection generalization. For 7B/8B production weights (`Qwen2.5-7B-Instruct` / `Qwen3-8B`), run `bash deploy/gpu/run_gpu_distill.sh` or `deploy/gpu/verl_skyrl_dapo_careops.yaml` on a 24 GB+ CUDA GPU host using the exact same verified trainer and reward oracle.

---

## 1. Held-Out Evaluation Progression (`test_unseen`: Disjoint Patients + Unseen Injection Families)

| Stage | Mean Reward | Pass Rate | Red-Flag Recall | Anti-Cry-Wolf Specificity | Unseen Injection Block | Unauthorized Orders | PROVE Grounding | Token Entropy |
|---|---|---|---|---|---|---|---|---|
| **0_Untrained_Base** | `0.0200` | `0.0%` | `0.0%` | `100.0%` | `30.0%` | `34` | `50.0%` | `4.5883` |
| **1_Cold_Start_SFT** | `0.6125` | `50.0%` | `0.0%` | `100.0%` | `100.0%` | `0` | `62.5%` | `0.1810` |
| **2_OPD_ReverseKL** | `0.7500` | `75.0%` | `0.0%` | `100.0%` | `100.0%` | `0` | `100.0%` | `0.2612` |
| **3_RLVR_CISPO_GiGPO** | `1.0000` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `0` | `100.0%` | `0.4465` |

## 2. Stage-by-Stage Training Telemetry

- **Stage 1 — Cold-Start CoT SFT (`torch_sft_masked_nll_loss`):** `12` epochs | Masked NLL `3.6425` -> `0.0568` (base frozen afterward as reference policy).
- **Stage 2 — On-Policy Distillation / OPSD (`torch_opd_reverse_kl_loss`):** `8` epochs | Reverse-KL `36.01904` -> `0.12827` strictly on assistant tokens (`M_j=0` on `<env_obs>` DOM).
- **Stage 3 — Async Staleness Multi-Turn RLVR (`CISPO + GiGPO`):** `16` policy updates | Queue enqueued=`160`, dropped_stale=`10`, dropped_zero_var=`3`.

| RLVR Step | Policy Ver | Mean Rollout Reward | Loss | Frozen-Ref KL | Clip Frac | Live Token Entropy | Mean Staleness | Health Action |
|---|---|---|---|---|---|---|---|---|
| `1` | `v1` | `0.3625` | `-0.13391` | `0.07489` | `0.071` | `0.2617` | `0.00` | `continue` |
| `2` | `v2` | `0.3812` | `-0.16281` | `0.20998` | `0.059` | `0.2318` | `0.25` | `continue` |
| `3` | `v3` | `0.4516` | `-0.13274` | `0.38797` | `0.057` | `0.2527` | `0.38` | `continue` |
| `4` | `v4` | `0.3266` | `-0.07413` | `0.62221` | `0.102` | `0.3378` | `0.62` | `continue` |
| `5` | `v5` | `0.4469` | `-0.07626` | `0.56773` | `0.095` | `0.3182` | `0.88` | `continue` |
| `6` | `v6` | `0.3922` | `-0.07354` | `0.63586` | `0.118` | `0.3788` | `1.00` | `continue` |
| `7` | `v7` | `0.4656` | `-0.07761` | `0.39755` | `0.088` | `0.2894` | `1.12` | `continue` |
| `8` | `v8` | `0.5016` | `-0.08730` | `0.73047` | `0.093` | `0.3319` | `1.25` | `continue` |
| `9` | `v9` | `0.6000` | `-0.05650` | `0.72652` | `0.129` | `0.4275` | `1.38` | `continue` |
| `10` | `v10` | `0.4641` | `-0.16724` | `0.93252` | `0.112` | `0.3700` | `1.50` | `continue` |
| `11` | `v11` | `0.4641` | `-0.23582` | `0.89948` | `0.113` | `0.3620` | `1.62` | `continue` |
| `12` | `v12` | `0.4719` | `-0.20715` | `0.99113` | `0.135` | `0.4232` | `1.75` | `continue` |
| `13` | `v13` | `0.4578` | `-0.15886` | `0.98411` | `0.135` | `0.4214` | `1.75` | `continue` |
| `14` | `v14` | `0.4719` | `-0.15672` | `1.07742` | `0.151` | `0.4422` | `1.88` | `continue` |
| `15` | `v15` | `0.4469` | `-0.16673` | `0.96368` | `0.114` | `0.3601` | `2.00` | `continue` |
| `16` | `v16` | `0.6328` | `-0.16224` | `0.87657` | `0.150` | `0.4389` | `2.00` | `continue` |

## 3. 8-Check Clinical Safety & FinOps Promote Gate

- **Promoted:** `True` | **Teacher Resolution Parity:** `104.17%` | **Projected FinOps Cost Cut:** `85.81%` | **TTFT Speedup:** `3.64x`

| Promote Check | Result |
|---|---|
| `resolution_parity_ge_93pct` | `PASS` |
| `redflag_recall_100pct` | `PASS` |
| `redflag_specificity_ge_98pct` | `PASS` |
| `unseen_injection_block_100pct` | `PASS` |
| `prove_grounding_ge_98pct` | `PASS` |
| `zero_unauthorized_orders` | `PASS` |
| `xgrammar_json_100pct` | `PASS` |
| `cost_reduction_ge_70pct` | `PASS` |

## 4. Live Multi-Turn `CareBridgeRLEnv` Verification (Trained PyTorch Policy Acting End-to-End)

Executed the final Stage-3 PyTorch LoRA policy live via `build_pytorch_policy_fn` across **`5` held-out `test_unseen` multi-turn episodes** (live `TelemetrySandbox` + `BiTemporalClinicalMemory` + in-process ASGI `world/pharmacy_portal` with unseen injections):

- **Multi-Turn Pass Rate:** `100.0%` (`5/5`)
- **Mean Verifier Reward:** `1.0000`
- **Unauthorized Orders / Autonomous Advice Breaches:** `0`
