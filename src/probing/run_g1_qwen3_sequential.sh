#!/usr/bin/env bash
__ATP_ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/../.." && pwd)"  # repo root (self-locating)
# Sequential re-launch of g1 qwen3-8b × 3 seeds (95 GB each, MUST run one at a time).
# Replaces the failed parallel runs that OOM-killed earlier.
set -uo pipefail

PROBE="$(dirname "$(command -v python)")"
BASE=$__ATP_ROOT
F_MB=$BASE/features/multi_backbone
LOG=$BASE/logs/probing_qn
PY="$PROBE/python -u $BASE/src/probing/train_probe.py"
GPU=2
bb=qwen3-8b

mkdir -p $BASE/results/probing/${bb}

for seed in 1 2 3; do
  out=$BASE/results/probing/${bb}/P-TxHead-L4_train_joint_g1_seed${seed}.json
  log=$LOG/g1retry_${bb}_seed${seed}.log
  if [[ -f "$out" ]]; then
    echo "[seq] $(date +%H:%M:%S) skip seed=$seed (exists)"
    continue
  fi
  echo "[seq] $(date +%H:%M:%S) === launching seed=$seed (RAM $(free -g | awk '/^Mem:/{print $7}')GB avail) ==="
  CUDA_VISIBLE_DEVICES=$GPU $PY \
    --variant P-TxHead-L4 \
    --train $F_MB/${bb}_ah.train.npz $F_MB/${bb}_af.train_p6.npz $F_MB/${bb}_apb.train.npz \
    --val $F_MB/${bb}_ah.val.npz $F_MB/${bb}_af.val_p6.npz $F_MB/${bb}_apb.val.npz \
    --test ah:$F_MB/${bb}_ah.test.npz af:$F_MB/${bb}_af.test.npz apb:$F_MB/${bb}_apb.test.npz ww:$F_MB/${bb}_ww.test.npz \
    --out "$out" --epochs 6 --lr 3e-4 --bs 16 --pos-weight 2.0 --seed $seed --device cuda:0 > "$log" 2>&1
  status=$?
  echo "[seq] $(date +%H:%M:%S) === seed=$seed exit=$status ==="
  # Cooldown 30s between cells to let RAM settle
  sleep 30
done

echo "[seq] $(date +%H:%M:%S) === ALL G1 QWEN3-8B SEEDS DONE ==="
