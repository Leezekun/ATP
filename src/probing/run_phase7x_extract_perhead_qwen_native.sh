#!/usr/bin/env bash
__ATP_ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/../.." && pwd)"  # repo root (self-locating)
# Phase 7.x: re-extract per-(layer, head) features under Qwen native chat format.
# Mirror of run_phase7_extract_perhead.sh but using new extractor + new cache dir.
set -euo pipefail

PROBE="$(dirname "$(command -v python)")"
BASE=$__ATP_ROOT
OUT=$BASE/cache/perhead_qwen_native
LOG=$BASE/logs/extract_perhead_qn
mkdir -p "$OUT" "$LOG"

PY="$PROBE/python $BASE/src/probing/extract_hidden_perhead_qwen_native.py"

declare -a JOBS=(
  "0 unified/ah.val.jsonl     ah.val.npz             0/1  --max-len 40000 --max-steps 80"
  "0 unified/apb.val.jsonl    apb.val.npz            0/1  --max-len 40000 --max-steps 80"
  "1 unified/ah.test.jsonl    ah.test.npz            0/1  --max-len 40000 --max-steps 80"
  "1 unified/apb.test.jsonl   apb.test.npz           0/1  --max-len 40000 --max-steps 80"
  "2 unified/ah.train.jsonl   ah.train.npz           0/1  --max-len 40000 --max-steps 80"
  "3 unified/af.val_p6.jsonl  af.val_p6.npz          0/1  --max-len 40000 --max-steps 80"
  "3 unified/af.test.jsonl    af.test.npz            0/1  --max-len 40000 --max-steps 80"
  "4 unified/af.train_p6.jsonl af.train_p6.shard0.npz 0/2  --max-len 40000 --max-steps 80"
  "5 unified/af.train_p6.jsonl af.train_p6.shard1.npz 1/2  --max-len 40000 --max-steps 80"
  "6 unified/apb.train.jsonl  apb.train.npz          0/1  --max-len 40000 --max-steps 80"
  "7 unified/ww.test.jsonl    ww.test.npz            0/1  --max-len 40000 --max-steps 200"
)

declare -A GPU_JOBS
for j in "${JOBS[@]}"; do
  read -r gpu rest <<< "$j"
  GPU_JOBS[$gpu]+="$rest"$'\n'
done

PIDS=()
for gpu in "${!GPU_JOBS[@]}"; do
  (
    while IFS= read -r line; do
      [ -z "$line" ] && continue
      read -r in_jsonl out_npz shard rest <<< "$line"
      out_path="$OUT/$out_npz"
      log="$LOG/${out_npz%.npz}.log"
      if [[ -f "$out_path" ]]; then
        echo "[gpu $gpu] skip exists: $out_npz"
        continue
      fi
      echo "[gpu $gpu] START $(date +%H:%M:%S)  $in_jsonl -> $out_npz  shard=$shard"
      # shellcheck disable=SC2086
      $PY "$BASE/$in_jsonl" "$out_path" --gpu "$gpu" --shard "$shard" $rest \
        > "$log" 2>&1 || { echo "[gpu $gpu] FAILED $out_npz — see $log"; exit 1; }
      sz=$(stat -c %s "$out_path" 2>/dev/null | numfmt --to=iec)
      echo "[gpu $gpu] DONE  $(date +%H:%M:%S)  $out_npz  $sz"
    done <<< "${GPU_JOBS[$gpu]}"
  ) &
  PIDS+=($!)
done

echo "waiting for ${#PIDS[@]} GPU workers..."
fail=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    fail=$((fail+1))
  fi
done

echo "[extract-perhead-qn] done; failures=$fail"
ls -lah "$OUT/"
