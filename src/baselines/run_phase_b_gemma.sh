#!/usr/bin/env bash
__ATP_ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/../.." && pwd)"  # repo root (self-locating)
# Phase B Gemma 3-4b re-run — 8-GPU sharded.
#
# Original Phase B (2026-05-23) dropped Gemma due to ~5h single-GPU wall clock.
# This launcher shards work across all 8 GPUs to bring wall clock to ~30-40 min:
#
#   GPU 0: AF shard 0 of 3       (~111 traj)
#   GPU 1: AF shard 1 of 3       (~111 traj)
#   GPU 2: AF shard 2 of 3       (~110 traj)
#   GPU 3: WW shard 0 of 2       (~92 traj)
#   GPU 4: WW shard 1 of 2       (~92 traj)
#   GPU 5: AH shard 0 of 1       (104 traj)
#   GPU 6: APB shard 0 of 2      (~70 traj)
#   GPU 7: APB shard 1 of 2      (~70 traj)
#
# All processes write to results/baselines/prompt_gemma3-4b_{ds}.shard{i}of{N}.jsonl.
# After all 8 finish, concat into the canonical prompt_gemma3-4b_{ds}.jsonl
# via concat_gemma_shards.sh.

set -uo pipefail

BASE=$__ATP_ROOT
LOG=$BASE/logs/phase_b_gemma
mkdir -p "$LOG"

PY=python
SCRIPT=$BASE/src/baselines/run_local_prompt.py
BB=gemma3-4b

echo "[gemma-b] $(date -u +%H:%M:%S) launching 8 sharded gemma3-4b processes"

launch() {
    local gpu=$1; local ds=$2; local shard=$3; local nshards=$4
    local tag="${ds}_s${shard}of${nshards}_gpu${gpu}"
    setsid -f bash -c "CUDA_VISIBLE_DEVICES=$gpu $PY $SCRIPT \
        --backbone $BB --device cuda:0 --datasets $ds \
        --shard $shard --num-shards $nshards \
        > $LOG/${tag}.log 2>&1" < /dev/null
    echo "  GPU $gpu: $ds shard $shard/$nshards -> $LOG/${tag}.log"
    sleep 6  # stagger HF load to avoid concurrent download races
}

launch 0 af  0 3
launch 1 af  1 3
launch 2 af  2 3
launch 3 ww  0 2
launch 4 ww  1 2
launch 5 ah  0 1
launch 6 apb 0 2
launch 7 apb 1 2

echo "[gemma-b] $(date -u +%H:%M:%S) all 8 shards dispatched"
echo "Logs in $LOG/"
ls -la "$LOG"/*.log 2>/dev/null
