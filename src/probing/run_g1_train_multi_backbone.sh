#!/usr/bin/env bash
__ATP_ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/../.." && pwd)"  # repo root (self-locating)
# G1 — Train P-G + P-TxHead-L4 (Tier 1 probes) on each of 3 new backbones, joint
# multi-dataset training. Excludes PerHead-A which needs separate per-head extract.
#
# Cells: 3 backbones × 2 probes × 1 train_cell (joint) = 6 cells.
# Each joint cell ~1h compute, ~50 GB RAM. 6 GPUs in parallel → ~1h wall-clock.
#
# Output: results/probing/{backbone}/{probe}_train_joint_g1.json
set -euo pipefail

PROBE="$(dirname "$(command -v python)")"
BASE=$__ATP_ROOT
F=$BASE/features/multi_backbone
LOG=$BASE/logs/probing_qn
mkdir -p "$LOG"

PY="$PROBE/python -u $BASE/src/probing/train_probe.py"

EPOCHS=6; BS=16; LR=3e-4; PW=2.0

# Cells: (backbone, probe_variant, gpu_pinned)
declare -a CELLS=(
  "qwen3-8b   P-G          0"
  "qwen3-8b   P-TxHead-L4  1"
  "llama32-3b P-G          2"
  "llama32-3b P-TxHead-L4  3"
  "gemma3-4b  P-G          4"
  "gemma3-4b  P-TxHead-L4  5"
)

run_cell() {
  local bb="$1" variant="$2" gpu="$3"
  local outdir=$BASE/results/probing/${bb}
  mkdir -p "$outdir"
  local out=$outdir/${variant}_train_joint_g1.json
  local log=$LOG/${variant}_train_joint_g1_${bb}.log
  if [[ -f "$out" ]]; then echo "[g1-train] [gpu $gpu] SKIP exists $bb / $variant"; return 0; fi
  echo "[g1-train] [gpu $gpu] START $(date +%H:%M:%S)  $bb / $variant"
  (
    if CUDA_VISIBLE_DEVICES=$gpu $PY \
       --variant "$variant" \
       --train $F/${bb}_ah.train.npz $F/${bb}_af.train_p6.npz $F/${bb}_apb.train.npz \
       --val $F/${bb}_ah.val.npz $F/${bb}_af.val_p6.npz $F/${bb}_apb.val.npz \
       --test ah:$F/${bb}_ah.test.npz af:$F/${bb}_af.test.npz apb:$F/${bb}_apb.test.npz ww:$F/${bb}_ww.test.npz \
       --out "$out" --epochs $EPOCHS --lr $LR --bs $BS --pos-weight $PW \
       --device cuda:0 > "$log" 2>&1; then
      echo "[g1-train] [gpu $gpu] DONE $(date +%H:%M:%S)  $bb / $variant"
    else
      echo "[g1-train] [gpu $gpu] FAIL $(date +%H:%M:%S)  $bb / $variant — see $log"
    fi
  ) &
}

# Wave 1: 3 P-G cells in parallel (lower memory than P-TxHead-L4)
echo "[g1-train] Wave 1: 3 P-G cells (3 backbones)"
run_cell "qwen3-8b"   "P-G"          0 && PID1=$!
run_cell "llama32-3b" "P-G"          2 && PID2=$!
run_cell "gemma3-4b"  "P-G"          4 && PID3=$!
wait $PID1 $PID2 $PID3 || true

# Wave 2: 3 P-TxHead-L4 cells in parallel (heavier — but only 3 in parallel + Qwen 2.5
# G11 should be done by now, freeing GPUs 0-2 if needed)
echo "[g1-train] Wave 2: 3 P-TxHead-L4 cells (3 backbones)"
run_cell "qwen3-8b"   "P-TxHead-L4"  1 && PID1=$!
run_cell "llama32-3b" "P-TxHead-L4"  3 && PID2=$!
run_cell "gemma3-4b"  "P-TxHead-L4"  5 && PID3=$!
wait $PID1 $PID2 $PID3 || true

echo "[g1-train] === all 6 cells done at $(date +%H:%M:%S) ==="
ls -lh $BASE/results/probing/{qwen3-8b,llama32-3b,gemma3-4b}/*_train_joint_g1.json 2>/dev/null
