"""Build AF GRPO parquet on the PAPER's canonical split (sel), closing the AF half of problem ④.

Why: the paper's Table 1 ATP AF results (README: tab:main -> scripts/atp_std.py) train on
features/{bb}_sel/af.train2.npz (1555 traj) and SELECT on af.val.npz (389 traj), test on
af.test (332). The split is identical across all three backbones. This == paper text "1555/389".

The earlier RL data data/verl/af_p6 used a DIFFERENT legacy "Phase-6" split (1749 train / 195 val):
its 195-val overlaps the paper val by only 37, and 158 of its val trajectories sit in the paper's
TRAIN set -> RL ckpts selected on af_p6 are NOT comparable to the paper's ATP/SFT. We rebuild on
sel so RL selects on the EXACT same 389 val trajectories as ATP and reports on the same test=332.

Output: data/verl/af_sel/{train,val}.parquet  (train = sel train2 prefixes, val = sel val prefixes).
"""
import json, importlib.util, os, re
import numpy as np, pandas as pd

REPO = "."
PREFIX = f"{REPO}/data/sft/af.train.prefix.jsonl"   # 22485 prefixes over 1944 base trajs
# sel split is backbone-agnostic (identical ids across backbones); read from any one store.
V11 = f"{REPO}/features/qwen3-8b_sel"
TEST = f"{REPO}/unified/af.test.jsonl"

spec = importlib.util.spec_from_file_location("j2vp", f"{REPO}/src/grpo/jsonl_to_verl_parquet.py")
j2vp = importlib.util.module_from_spec(spec); spec.loader.exec_module(j2vp)


def store_ids(npz):
    d = np.load(npz, allow_pickle=True); m = d["metas"]
    mm = json.loads(str(m)) if m.shape == () else m.tolist()
    return set(x["id"] for x in mm)


def main():
    val389 = store_ids(f"{V11}/af.val.npz")
    train1555 = store_ids(f"{V11}/af.train2.npz")
    test332 = set(json.loads(l)["id"] for l in open(TEST))
    assert not (val389 & train1555), "sel train2/val overlap!"
    assert not (val389 & test332) and not (train1555 & test332), "sel train/val leaks into test!"
    print(f"sel split: train2={len(train1555)} val={len(val389)} test={len(test332)} (paper canonical)")

    rows = j2vp.af_rows(PREFIX, None, 0)   # all prefixes, extra_info._group = base traj id
    # every prefix base must belong to train2 or val (the prefix pool == train2+val == 1944, test held out)
    groups = set(r["extra_info"]["_group"] for r in rows)
    stray = groups - val389 - train1555
    assert not stray, f"{len(stray)} prefix base-trajs not in sel train2/val (e.g. {sorted(stray)[:5]})"
    assert not (groups & test332), "prefix pool contains test trajectories!"

    tr = [r for r in rows if r["extra_info"]["_group"] in train1555]
    va = [r for r in rows if r["extra_info"]["_group"] in val389]
    for r in tr: r["extra_info"]["split"] = "train"
    for r in va: r["extra_info"]["split"] = "val"

    out = f"{REPO}/data/verl/af_sel"
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(tr).to_parquet(f"{out}/train.parquet")
    pd.DataFrame(va).to_parquet(f"{out}/val.parquet")
    ntr = len(set(r["extra_info"]["_group"] for r in tr)); nva = len(set(r["extra_info"]["_group"] for r in va))
    print(f"[{out}] train={len(tr)} prefix/{ntr} traj  val={len(va)} prefix/{nva} traj  (val == ATP sel val)")


if __name__ == "__main__":
    main()
