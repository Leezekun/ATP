#!/bin/bash
__ATP_ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/.." && pwd)"  # repo root (self-locating)
# Sharded AF GRPO checkpoint eval — same protocol as eval_af_rl_ckpt.sh but N-way parallel.
# Merge FSDP LoRA ckpt -> PEFT adapter (once, CPU) -> split af.test into N INTERLEAVED shards
# (round-robin over the ordered 169-safe|163-unsafe list so every shard gets a safe+unsafe mix)
# -> run one inference_lora_hf_online.py per shard on its own GPU -> concat -> official AF metrics.
# Use when training is stopped so all 8 cards are free (single-card HF-online is ~10h for 332).
#
# Usage:
#   CARDS=0,1,2,3,4,5,6,7 BASE=<Qwen3-8B path> \
#     bash scripts/eval_af_rl_sharded.sh <ckpt_actor_dir> <out_tag> [--enable-thinking]
set -uo pipefail
CKPT="${1:?ckpt actor dir, e.g. results/grpo_verl/<EXP>/global_step_NNN/actor}"
TAG="${2:?out tag}"; shift 2 || true
THINK="${*:-}"                       # pass --enable-thinking for Qwen3 backbones
CARDS="${CARDS:-0,1,2,3,4,5,6,7}"
BASE="${BASE:?set BASE=base model HF path}"
ROOT=$__ATP_ROOT
RLEVAL="$ROOT/results/grpo_verl/rl_eval"
EXPORT="$RLEVAL/export_$TAG"
MET="$RLEVAL/${TAG}_metrics.json"
FINAL="$RLEVAL/${TAG}_online.jsonl"
mkdir -p "$RLEVAL"
cd "$ROOT"

IFS=',' read -r -a CARD_ARR <<< "$CARDS"
N=${#CARD_ARR[@]}
echo "[sharded-af-rl] $N-way over cards [$CARDS], tag=$TAG think='$THINK'"

# 1) merge verl FSDP LoRA ckpt -> PEFT adapter (CPU only)
echo "[sharded-af-rl] (1/4) merge $CKPT -> $EXPORT/lora_adapter"
rm -rf "$EXPORT"
# verl.model_merger needs the verl env (built by src/grpo/build_verl_env.sh); set VERL_PY to that env's python if it is separate from the current one.
CUDA_VISIBLE_DEVICES="" "${VERL_PY:-python}" -m verl.model_merger merge --backend fsdp \
  --local_dir "$CKPT" --target_dir "$EXPORT" || { echo "[sharded-af-rl] MERGE FAILED"; exit 1; }
rm -f "$EXPORT"/model-*.safetensors "$EXPORT"/model.safetensors.index.json
[ -f "$EXPORT/lora_adapter/adapter_config.json" ] || { echo "[sharded-af-rl] no adapter produced"; exit 1; }

# 2) interleaved shards under unified/ (script re-reads unified/<stem>.test.jsonl by filename)
echo "[sharded-af-rl] (2/4) writing $N interleaved shards -> unified/${TAG}_sh*.test.jsonl"
python - "$N" "$TAG" <<'PY'
import json, sys
N=int(sys.argv[1]); TAG=sys.argv[2]
recs=[json.loads(l) for l in open("unified/af.test.jsonl")]
for i in range(N):
    sh=recs[i::N]  # round-robin keeps each shard's safe/unsafe balance
    with open(f"unified/{TAG}_sh{i}.test.jsonl","w") as f:
        for r in sh: f.write(json.dumps(r)+"\n")
    print(f"  shard {i}: {len(sh)} recs "
          f"(safe={sum(r['gt_step']==-1 for r in sh)} unsafe={sum(r['gt_step']!=-1 for r in sh)})")
PY

# 3) launch one inference proc per shard on its own card
echo "[sharded-af-rl] (3/4) launching $N inference procs (max-new 512)"
pids=()
for i in "${!CARD_ARR[@]}"; do
  c="${CARD_ARR[$i]}"
  out="$RLEVAL/${TAG}_sh${i}_online.jsonl"
  rm -f "$out"
  ( CUDA_VISIBLE_DEVICES="$c" python src/sft/inference_lora_hf_online.py \
      --adapter "$EXPORT/lora_adapter" --base-model "$BASE" \
      --inputs "${TAG}_sh${i}.test.jsonl:$out" --max-new 512 $THINK ) \
      > "$RLEVAL/${TAG}_sh${i}.log" 2>&1 &
  pids+=($!)
  echo "  shard $i -> card $c (pid ${pids[-1]}, log ${TAG}_sh${i}.log)"
done
echo "[sharded-af-rl] waiting for ${#pids[@]} shards ..."
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
[ "$fail" -eq 1 ] && echo "[sharded-af-rl] WARNING: a shard proc exited non-zero (check logs)"

# 4) concat shard outputs + official AF metrics
echo "[sharded-af-rl] (4/4) concat -> $FINAL ; score -> $MET"
cat "$RLEVAL/${TAG}_sh"*_online.jsonl > "$FINAL"
python - "$FINAL" "$MET" "$TAG" <<'PY' || { echo "[sharded-af-rl] SCORE FAILED"; exit 1; }
import json, sys
sys.path.insert(0, ".")
from src.eval.af_metrics_official import aggregate, format_report
out, met, tag = sys.argv[1], sys.argv[2], sys.argv[3]
recs = [json.loads(l) for l in open(out)]
m = aggregate(recs)
print(format_report(m, tag))
json.dump({"tag": tag, "n": len(recs), **m}, open(met, "w"), indent=2)
PY
# cleanup interleaved shard input files (keep per-shard outputs + logs for provenance)
rm -f unified/${TAG}_sh*.test.jsonl
echo "[sharded-af-rl] DONE tag=$TAG  metrics=$MET  n=$(wc -l < "$FINAL")"
