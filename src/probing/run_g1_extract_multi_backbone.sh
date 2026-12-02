#!/usr/bin/env bash
__ATP_ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/../.." && pwd)"  # repo root (self-locating)
# G1 — Multi-backbone feature extraction.
# Extracts hidden states for 3 backbones (Qwen3-8B / Llama 3.2-3B / Gemma 3-4B)
# × 11 files per backbone (4 dataset splits × {train, val, test}, AF train sharded).
# Total: 33 extract jobs, parallelized across GPUs 3-7 (G11 uses GPUs 0-2).
#
# extract jobs are NOT joint-cell
# RAM-heavy (each ~5-10 GB per process), so 5 parallel is safe.
#
# Output: features/multi_backbone/{backbone}_{ds}.{split}.npz
set -euo pipefail

PROBE="$(dirname "$(command -v python)")"
BASE=$__ATP_ROOT
OUT=$BASE/features/multi_backbone
LOG=$BASE/logs/probing_qn
mkdir -p "$OUT" "$LOG"

source $BASE/.env
export HF_TOKEN

PY="$PROBE/python -u $BASE/src/probing/extract_hidden_multi_backbone.py"

# Build all 33 (backbone, input, output) tuples
declare -a JOBS
for bb in qwen3-8b llama32-3b gemma3-4b; do
  JOBS+=(
    "$bb $BASE/unified/ah.train.jsonl       $OUT/${bb}_ah.train.npz"
    "$bb $BASE/unified/ah.val.jsonl         $OUT/${bb}_ah.val.npz"
    "$bb $BASE/unified/ah.test.jsonl        $OUT/${bb}_ah.test.npz"
    "$bb $BASE/unified/af.train_p6.jsonl    $OUT/${bb}_af.train_p6.npz"
    "$bb $BASE/unified/af.val_p6.jsonl      $OUT/${bb}_af.val_p6.npz"
    "$bb $BASE/unified/af.test.jsonl        $OUT/${bb}_af.test.npz"
    "$bb $BASE/unified/apb.train.jsonl      $OUT/${bb}_apb.train.npz"
    "$bb $BASE/unified/apb.val.jsonl        $OUT/${bb}_apb.val.npz"
    "$bb $BASE/unified/apb.test.jsonl       $OUT/${bb}_apb.test.npz"
    "$bb $BASE/unified/ww.test.jsonl        $OUT/${bb}_ww.test.npz"
  )
done

echo "[g1] ${#JOBS[@]} extract jobs total"

GPUS=(3 4 5 6 7)
N_GPUS=${#GPUS[@]}

run_job() {
  local gpu="$1" bb="$2" input="$3" output="$4"
  local tag="$(basename $output .npz)"
  local log="$LOG/extract_${tag}.log"
  if [[ -f "$output" ]]; then echo "[g1] [gpu $gpu] SKIP exists $tag"; return 0; fi
  echo "[g1] [gpu $gpu] START $(date +%H:%M:%S) $tag"
  (
    if CUDA_VISIBLE_DEVICES=$gpu $PY "$input" "$output" --backbone "$bb" --gpu 0 --max-len 40000 > "$log" 2>&1; then
      echo "[g1] [gpu $gpu] DONE $(date +%H:%M:%S) $tag size=$(du -h $output | cut -f1)"
    else
      echo "[g1] [gpu $gpu] FAIL $(date +%H:%M:%S) $tag — see $log"
    fi
  ) &
}

# Schedule jobs across GPUs, never more than N_GPUS concurrent.
declare -A GPU_PID  # gpu_idx -> pid currently running
for job in "${JOBS[@]}"; do
  bb=$(echo "$job" | awk '{print $1}')
  input=$(echo "$job" | awk '{print $2}')
  output=$(echo "$job" | awk '{print $3}')

  # Find a free GPU; if none, wait for any running job to finish
  while true; do
    for i in $(seq 0 $((N_GPUS-1))); do
      pid=${GPU_PID[$i]:-}
      if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
        gpu=${GPUS[$i]}
        run_job "$gpu" "$bb" "$input" "$output"
        GPU_PID[$i]=$!
        # Found a slot, break inner loop
        break 2
      fi
    done
    sleep 5
  done
done

# Wait for all to finish
for i in $(seq 0 $((N_GPUS-1))); do
  pid=${GPU_PID[$i]:-}
  [[ -n "$pid" ]] && wait "$pid" || true
done

echo "[g1] === all extracts done at $(date +%H:%M:%S) ==="
ls -lh $OUT/ | tail -40
