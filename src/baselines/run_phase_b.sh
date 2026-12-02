#!/usr/bin/env bash
__ATP_ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/../.." && pwd)"  # repo root (self-locating)
# Phase B launcher — 3 backbones in parallel on 3 GPUs.
# Run AFTER SFT seed 0 finishes (~11:45 UTC) to free GPUs 1/2/3.
# Or pass --gpus to override.
set -uo pipefail

BASE=$__ATP_ROOT
LOG=$BASE/logs/phase_b
mkdir -p "$LOG"

GPU_A=${1:-1}  # default GPUs 1, 2, 3 (post-SFT-seed-0)
GPU_B=${2:-2}
GPU_C=${3:-3}

PY=python

echo "[phase-b] $(date +%H:%M:%S) launching 3 backbones on GPUs $GPU_A/$GPU_B/$GPU_C"

# Qwen 2.5-7B (slowest, 130 min) on GPU_A
setsid -f bash -c "CUDA_VISIBLE_DEVICES=$GPU_A $PY $BASE/src/baselines/run_local_prompt.py \
  --backbone qwen25-7b --device cuda:0 > $LOG/qwen25-7b.log 2>&1" < /dev/null
sleep 15  # stagger model load

setsid -f bash -c "CUDA_VISIBLE_DEVICES=$GPU_B $PY $BASE/src/baselines/run_local_prompt.py \
  --backbone qwen3-8b --device cuda:0 > $LOG/qwen3-8b.log 2>&1" < /dev/null
sleep 15

setsid -f bash -c "CUDA_VISIBLE_DEVICES=$GPU_C $PY $BASE/src/baselines/run_local_prompt.py \
  --backbone llama32-3b --device cuda:0 > $LOG/llama32-3b.log 2>&1" < /dev/null

echo "[phase-b] $(date +%H:%M:%S) all 3 backbones dispatched"
echo "Logs:"
ls -la $LOG/*.log 2>/dev/null
