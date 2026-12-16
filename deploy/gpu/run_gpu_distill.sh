#!/usr/bin/env bash
# Turnkey 24GB GPU Burst Script (RunPod / AutoDL / Modal / Linux GPU host)
# Executes: Preflight 6-Vector Canary Check -> Cold SFT -> Chained OPD -> Chained CISPO/GiGPO RLVR
# -> SGLang RadixAttention + XGrammar Multi-LoRA Serving.
set -euo pipefail

MODEL="${STUDENT_LLM_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
ADAPTER_DIR="data/adapters/careops-v2"

echo "[1/5] Preflight Split Hygiene + 6-Vector Reward-Hacking Canaries + Dataset Build..."
python -m services.llm_platform.train_lora_grpo --backend hf_gpu --stage prepare --cases 320

echo "[2/5] Stage 1: Cold-Start QLoRA SFT on Verified Teacher Traces..."
python -m services.llm_platform.train_lora_grpo \
  --backend hf_gpu --stage sft --base-model "${MODEL}" --output-dir "${ADAPTER_DIR}"

echo "[3/5] Stage 2: Chained PyTorch On-Policy Self-Distillation (OPD/OPSD Reverse-KL)..."
python -m services.llm_platform.train_lora_grpo \
  --backend hf_gpu --stage opd --base-model "${MODEL}" \
  --init-adapter "${ADAPTER_DIR}/sft_lora" --output-dir "${ADAPTER_DIR}"

echo "[4/5] Stage 3: Chained PyTorch Multi-Turn CISPO + GiGPO RLVR (Frozen-Ref KL + Live Entropy)..."
python -m services.llm_platform.train_lora_grpo \
  --backend hf_gpu --stage dapo_gigpo --loss-mode cispo --base-model "${MODEL}" \
  --init-adapter "${ADAPTER_DIR}/opd_lora" --output-dir "${ADAPTER_DIR}"

echo "[5/5] Starting SGLang RadixAttention + XGrammar server with CareOps v2 LoRA..."
python -m sglang.launch_server \
  --model-path "${MODEL}" \
  --lora-paths "careops-v2=${ADAPTER_DIR}/rlvr_lora" \
  --grammar-backend xgrammar \
  --host 0.0.0.0 \
  --port 8010 \
  --mem-fraction-static 0.82
