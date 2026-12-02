#!/usr/bin/env bash
__ATP_ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/../.." && pwd)"  # repo root (self-locating)
# Method A SFT-LoRA × 3 backbones × 3 seeds = 9 cells ( — fixed launcher bug)
#
#  bug: `pid=$(launch_cell ...)` command substitution waits for backgrounded
# subshell stdout to close, but subshell holds stdout until python exits.
# So dispatch is always stuck at the first iteration.
#
#  fix: launch each cell directly as `run_cell & ; pid=$!`, no command
# substitution. Inner subshell's stdout is the master's stdout (the master log),
# python's output already redirected to its own log.
set -uo pipefail

PROBE=python
BASE=$__ATP_ROOT
OUT=$BASE/results/sft
LOG=$BASE/logs/sft
mkdir -p "$OUT" "$LOG"

TRAIN=$BASE/data/sft_A/joint.train.jsonl
VAL=$BASE/data/sft_A/joint.val.jsonl

source $BASE/.env 2>/dev/null || true
export HF_TOKEN

declare -A BB_MODEL=(
  [qwen3-8b]="Qwen/Qwen3-8B"
  [llama32-3b]="meta-llama/Llama-3.2-3B-Instruct"
  [gemma3-4b]="google/gemma-3-4b-it"
)

declare -a JOBS
for bb in qwen3-8b llama32-3b gemma3-4b; do
  for seed in 1 2 3; do
    JOBS+=("$bb:$seed")
  done
done

run_cell() {
  local gpu=$1 bb=$2 seed=$3
  local tag=method_A-joint-${bb}-seed${seed}
  local out_dir=$OUT/$tag
  local log=$LOG/$tag.log
  if [ -f "$out_dir/adapter_config.json" ]; then
    echo "[sft-mb] $(date +%H:%M:%S) [GPU $gpu] $tag SKIP (already done)"
    return 0
  fi
  mkdir -p "$out_dir"
  echo "[sft-mb] $(date +%H:%M:%S) [GPU $gpu] START $tag (base=${BB_MODEL[$bb]})"
  CUDA_VISIBLE_DEVICES=$gpu $PROBE -u $BASE/src/sft/train_lora.py \
    --train "$TRAIN" --val "$VAL" --out "$out_dir" \
    --base-model "${BB_MODEL[$bb]}" \
    --max-len 6144 --epochs 3 --lr 2e-4 \
    --per-device-bs 1 --grad-accum 16 \
    --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 \
    --warmup-ratio 0.03 --logging-steps 20 \
    --seed $seed >> "$log" 2>&1
  local rc=$?
  echo "[sft-mb] $(date +%H:%M:%S) [GPU $gpu] END $tag exit=$rc"
  return $rc
}

declare -A GPU_PID

echo "[sft-mb] $(date +%H:%M:%S) launching 9 SFT cells × 3 backbones × 3 seeds ( launcher)"
echo "[sft-mb] GPU pool: 0-7 ; cell 9 will queue and replace the first cell to finish"

# Dispatch first 8 cells to GPUs 0-7 in parallel (with 20s stagger for model load)
for i in 0 1 2 3 4 5 6 7; do
  job=${JOBS[$i]}
  bb=${job%:*}
  seed=${job#*:}
  run_cell $i $bb $seed &
  GPU_PID[$i]=$!
  echo "[sft-mb] dispatched cell $i ($job) on GPU $i, PID ${GPU_PID[$i]}"
  sleep 20
done

# Wait for any GPU to finish, then launch the 9th cell there
job=${JOBS[8]}
bb=${job%:*}
seed=${job#*:}
echo "[sft-mb] $(date +%H:%M:%S) waiting for first GPU to free for cell 9 ($job)"

launched_9=0
while [ $launched_9 -eq 0 ]; do
  for gpu in 0 1 2 3 4 5 6 7; do
    pid=${GPU_PID[$gpu]}
    if ! kill -0 $pid 2>/dev/null; then
      echo "[sft-mb] $(date +%H:%M:%S) GPU $gpu free (PID $pid done), launching cell 9 ($job) there"
      run_cell $gpu $bb $seed &
      GPU_PID[$gpu]=$!
      launched_9=1
      break
    fi
  done
  [ $launched_9 -eq 0 ] && sleep 30
done

# Wait for all PIDs
for gpu in 0 1 2 3 4 5 6 7; do
  pid=${GPU_PID[$gpu]}
  if kill -0 $pid 2>/dev/null; then
    wait $pid 2>/dev/null || true
  fi
done

echo "[sft-mb] $(date +%H:%M:%S) === ALL TRAIN CELLS DONE ==="
ls -la $OUT/method_A-joint-*/adapter_config.json 2>/dev/null
