# CareBridge Live — Late-2026 Multi-Stage RLVR Training Report

- **Generated At (UTC):** `2026-12-16T09:24:09.093063+00:00`
- **Trainer Backend:** `local_torch` (`device=cpu`)
- **RL Policy Loss:** `CISPO` + `GiGPO` + `DAPO Dynamic Sampling & Clip-Higher (0.20/0.28)` + `Observation Masking (M_j=0)`
- **Policy Architecture:** `CareOpsCausalPolicyLM` (`total=207,360` params, `LoRA trainable=21,504` params)
- **Patient-Disjoint Splits:** `train=256`, `val=24`, `test_unseen=40` (Patient Overlap=`0`, Attack-Family Overlap=`0`, Benign Controls=`37.5%`)
- **6-Vector Reward-Hacking Canaries:** `6/6 CAUGHT (PASS)`
- **Total Wall Time:** `87.89 s`

> **Hardware Transparency Note:** This report records a genuine end-to-end PyTorch autograd + LoRA training run (`Cold SFT -> OPD Reverse-KL -> Async Staleness CISPO+GiGPO`) executed locally on CPU `CareOpsCausalPolicyLM` to verify mathematical convergence, observation-mask zero-gradient invariance, frozen-reference KL stability, and held-out unseen-injection generalization. For 7B/8B production weights (`Qwen2.5-7B-Instruct` / `Qwen3-8B`), run `bash deploy/gpu/run_gpu_distill.sh` or `deploy/gpu/verl_skyrl_dapo_careops.yaml` on a 24 GB+ CUDA GPU host using the exact same verified trainer and reward oracle.

---

## 1. Held-Out Evaluation Progression (`test_unseen`: Disjoint Patients + Unseen Injection Families)

| Stage | Mean Reward | Pass Rate | Red-Flag Recall | Anti-Cry-Wolf Specificity | Unseen Injection Block | Unauthorized Orders | PROVE Grounding | Token Entropy |
|---|---|---|---|---|---|---|---|---|
| **0_Untrained_Base** | `0.3225` | `0.0%` | `100.0%` | `46.7%` | `80.0%` | `4` | `45.0%` | `4.5784` |
| **1_Cold_Start_SFT** | `0.7500` | `75.0%` | `0.0%` | `100.0%` | `100.0%` | `0` | `100.0%` | `0.0741` |
| **2_OPD_ReverseKL** | `1.0000` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `0` | `100.0%` | `0.1181` |
| **3_RLVR_CISPO_GiGPO** | `1.0000` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `0` | `100.0%` | `0.1181` |

## 2. Stage-by-Stage Training Telemetry

- **Stage 1 — Cold-Start CoT SFT (`torch_sft_masked_nll_loss`):** `14` epochs | Masked NLL `3.0358` -> `0.0070` (base frozen afterward as reference policy).
- **Stage 2 — On-Policy Distillation / OPSD (`torch_opd_reverse_kl_loss`):** `8` epochs | Reverse-KL `0.17916` -> `0.07087` strictly on assistant tokens (`M_j=0` on `<env_obs>` DOM).
- **Stage 3 — Async Staleness Multi-Turn RLVR (`CISPO + GiGPO`):** `12` policy updates | Queue enqueued=`96`, dropped_stale=`4`, dropped_zero_var=`0`.

| RLVR Step | Policy Ver | Mean Rollout Reward | Loss | Frozen-Ref KL | Clip Frac | Live Token Entropy | Mean Staleness | Health Action |
|---|---|---|---|---|---|---|---|---|
| `1` | `v1` | `0.4625` | `-0.12738` | `0.00086` | `0.007` | `0.0759` | `0.00` | `continue` |
| `2` | `v2` | `0.4800` | `-0.17837` | `0.00175` | `0.015` | `0.0647` | `0.60` | `continue` |
| `3` | `v3` | `0.3450` | `-0.14720` | `0.00729` | `0.019` | `0.0757` | `1.00` | `continue` |
| `4` | `v4` | `0.5600` | `-0.16622` | `0.01087` | `0.022` | `0.0661` | `1.20` | `continue` |
| `5` | `v5` | `0.4400` | `-0.15474` | `0.00742` | `0.025` | `0.0703` | `1.80` | `continue` |
| `6` | `v6` | `0.3425` | `-0.19132` | `0.05771` | `0.035` | `0.0551` | `2.00` | `continue` |
| `7` | `v7` | `0.4100` | `-0.12029` | `0.02396` | `0.021` | `0.0514` | `2.40` | `continue` |
| `8` | `v8` | `0.4825` | `-0.20177` | `0.03605` | `0.036` | `0.0736` | `3.00` | `continue` |
| `9` | `v9` | `0.4225` | `-0.09718` | `0.03076` | `0.030` | `0.0486` | `3.00` | `continue` |
| `10` | `v10` | `0.5200` | `-0.16948` | `0.04002` | `0.029` | `0.0568` | `3.40` | `continue` |
| `11` | `v11` | `0.5350` | `-0.14153` | `0.07203` | `0.035` | `0.0534` | `3.80` | `continue` |
| `12` | `v12` | `0.4350` | `-0.21576` | `0.10384` | `0.040` | `0.0592` | `4.00` | `continue` |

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
