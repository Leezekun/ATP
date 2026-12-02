"""Phase 6 T1: Stratified 10% val split of AF train set.

AF originally has no val set (paper split = 1944 train / 332 test only).
For Phase 6 unified inference-rule protocol (first-cross @ val-thr*), we
hold out 10% of AF train as val, stratified by (macro_domain × safe/unsafe).

Outputs:
  unified/af.train_p6.jsonl  (~1750 traj)
  unified/af.val_p6.jsonl    (~194 traj)

Deterministic via seed=0. Re-running yields bit-identical splits.

Usage:
  python src/converters/make_af_val_split.py
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

SEED = 0
VAL_FRAC = 0.10
INPUT = Path("unified/af.train.jsonl")
OUT_TRAIN = Path("unified/af.train_p6.jsonl")
OUT_VAL = Path("unified/af.val_p6.jsonl")

MACRO = {"math": "Math", "coding": "Coding", "agentic": "Agentic",
         "hotpotqa": "Agentic", "gaia": "Agentic",
         "toolsafety": "Agentic", "expert_team": "Agentic"}


def stratum_key(r: dict) -> tuple[str, str]:
    macro = MACRO.get(r["subdomain"], r["subdomain"])
    label = "safe" if r["gt_step"] == -1 else "unsafe"
    return (macro, label)


def main():
    rows = [json.loads(l) for l in open(INPUT)]
    n_total = len(rows)
    print(f"loaded {n_total} AF train trajectories from {INPUT}")

    strata: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        strata[stratum_key(r)].append(r)

    rng = random.Random(SEED)
    val_rows: list[dict] = []
    train_rows: list[dict] = []

    print(f"\nstratified split (seed={SEED}, val_frac={VAL_FRAC}):")
    print(f"  {'stratum':30s}  {'n':>5s}  {'val':>4s}  {'train':>5s}")
    for k in sorted(strata.keys()):
        bucket = strata[k][:]
        # Sort by id then shuffle for determinism across pythons
        bucket.sort(key=lambda r: r["id"])
        rng.shuffle(bucket)
        n = len(bucket)
        n_val = max(1, round(n * VAL_FRAC))
        v = bucket[:n_val]
        t = bucket[n_val:]
        val_rows.extend(v)
        train_rows.extend(t)
        print(f"  {str(k):30s}  {n:5d}  {n_val:4d}  {len(t):5d}")

    # Stable order within each output file (sort by id)
    train_rows.sort(key=lambda r: r["id"])
    val_rows.sort(key=lambda r: r["id"])

    OUT_TRAIN.write_text("".join(json.dumps(r) + "\n" for r in train_rows))
    OUT_VAL.write_text("".join(json.dumps(r) + "\n" for r in val_rows))

    print(f"\nwrote {len(train_rows)} -> {OUT_TRAIN}")
    print(f"wrote {len(val_rows)} -> {OUT_VAL}")
    assert len(train_rows) + len(val_rows) == n_total, "split lost rows"

    # Sanity: SAFE/FAIL ratio preserved
    def ratio(rs):
        u = sum(1 for r in rs if r["gt_step"] != -1)
        return f"{u}/{len(rs)} = {u / len(rs):.3f}"
    print(f"\nunsafe ratio (full)  : {ratio(rows)}")
    print(f"unsafe ratio (train) : {ratio(train_rows)}")
    print(f"unsafe ratio (val)   : {ratio(val_rows)}")


if __name__ == "__main__":
    main()
