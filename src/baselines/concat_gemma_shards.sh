#!/usr/bin/env bash
# Concat per-shard outputs into canonical prompt_gemma3-4b_{ds}.jsonl files.
# Verifies expected per-dataset record counts (AH 104 / AF 332 / APB 140 / WW 184).
set -euo pipefail

OUT=results/baselines
BB=gemma3-4b

declare -A EXP=( [ah]=104 [af]=332 [apb]=140 [ww]=184 )
declare -A NSHARDS=( [ah]=1 [af]=3 [apb]=2 [ww]=2 )

cd "$OUT"
for ds in ah af apb ww; do
    n=${NSHARDS[$ds]}
    out_file=prompt_${BB}_${ds}.jsonl
    if [[ $n -eq 1 ]]; then
        # num_shards=1 path: run_local_prompt.py wrote directly to the canonical name.
        if [[ ! -f $out_file ]]; then
            echo "MISSING: $out_file" >&2
            exit 1
        fi
        nshards_used=1
    else
        shards=()
        for i in $(seq 0 $((n - 1))); do
            f=prompt_${BB}_${ds}.shard${i}of${n}.jsonl
            if [[ ! -f $f ]]; then
                echo "MISSING: $f" >&2
                exit 1
            fi
            shards+=("$f")
        done
        cat "${shards[@]}" > "$out_file"
        nshards_used=${#shards[@]}
    fi
    got=$(wc -l < "$out_file")
    exp=${EXP[$ds]}
    flag="OK"
    [[ $got -ne $exp ]] && flag="MISMATCH"
    echo "$ds: got $got / expected $exp ($flag) from ${nshards_used} shard(s)"
done
echo "Concat done. Canonical files: prompt_${BB}_{ah,af,apb,ww}.jsonl"
