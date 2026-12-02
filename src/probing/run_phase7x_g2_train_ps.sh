#!/usr/bin/env bash
__ATP_ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/../.." && pwd)"  # repo root (self-locating)
# G2 — Train P-G + P-TxHead-L4 joint on prompt-style features for render-format
# ablation (vs chat-native, already trained as P-G_train_joint_qn.json and
# P-TxHead-L4_train_joint_qn.json).
#
# 2 cells, 2 GPUs in parallel, ~15-30 min wall.
set -euo pipefail

PROBE="$(dirname "$(command -v python)")"
BASE=$__ATP_ROOT
F=$BASE/features/qwen2.5-7b_qn_ps
OUT=$BASE/results/probing/qwen2.5-7b
LOG=$BASE/logs/probing_qn
mkdir -p "$OUT" "$LOG"
PY="$PROBE/python -u $BASE/src/probing/train_probe.py"

GPUS=(${GPUS:-0 1})

TESTS="ah:$F/ah.test.npz af:$F/af.test.npz apb:$F/apb.test.npz ww:$F/ww.test.npz"
TRAIN_JOINT="$F/ah.train.npz $F/af.train_p6.shard0.npz $F/af.train_p6.shard1.npz $F/apb.train.npz"
VAL_JOINT="$F/ah.val.npz $F/af.val_p6.npz $F/apb.val.npz"
EPOCHS=6; BS=16; LR=3e-4; PW=2.0

WPIDS=()
i=0
for var in P-G P-TxHead-L4; do
  out="$OUT/${var}_train_joint_qn_ps.json"
  log="$LOG/${var}_train_joint_qn_ps.log"
  gpu="${GPUS[$((i % ${#GPUS[@]}))]}"
  if [[ -f "$out" ]]; then echo "[g2-train] skip exists: $(basename "$out")"; continue; fi
  echo "[g2-train] [gpu $gpu] START $(date +%H:%M:%S)  $var × joint (prompt-style)"
  (
    if CUDA_VISIBLE_DEVICES=$gpu $PY \
         --variant "$var" --train $TRAIN_JOINT --val $VAL_JOINT --test $TESTS \
         --out "$out" --epochs $EPOCHS --lr $LR --bs $BS --pos-weight $PW \
         --device cuda:0 > "$log" 2>&1; then
      echo "[g2-train] [gpu $gpu] DONE  $(date +%H:%M:%S)  $var"
    else
      echo "[g2-train] [gpu $gpu] FAIL  $(date +%H:%M:%S)  $var — see $log"
    fi
  ) &
  WPIDS+=($!)
  i=$((i + 1))
done

for pid in "${WPIDS[@]}"; do wait "$pid" || true; done
echo "[g2-train] === complete ==="
ls -lh $OUT/{P-G,P-TxHead-L4}_train_joint_qn_ps.json 2>/dev/null
