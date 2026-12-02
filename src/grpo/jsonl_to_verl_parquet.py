"""Convert our AF / APB GRPO jsonl into verl parquet (chat-list prompt + rule reward).

verl parquet schema (one row per training prompt):
  data_source : str   -> non_tensor_batch[reward_fn_key]; routes to the reward fn
  prompt      : list  -> [{"role","content"}, ...]; verl applies the model chat
                         template with add_generation_prompt=True (do NOT pre-render)
  ability     : str   -> free-form tag
  reward_model: dict  -> {"style":"rule", "ground_truth": <JSON str>}
  extra_info  : dict  -> bookkeeping (split/index/gold); passed to compute_score

Gold is JSON-encoded into reward_model.ground_truth (a STRING, not a nested dict) so
pyarrow keeps a stable schema and verl stores it cleanly in non_tensor_batch; the
reward wrappers json.loads it back.

Usage (low-level helpers af_rows/apb_rows are imported by the canonical builders below):
  # CANONICAL paper-aligned GRPO data (USE THESE):
  python scripts/build_af_sel_grpo_data.py    # -> data/verl/af_sel  (sel 1555/389, = Table 1)
  python scripts/build_apb_aligned_val.py        # -> data/verl/apb_{llama,q25,q3} (val = ATP val_keys)

  # The CLI main() below does an AD-HOC RANDOM-val holdout (NOT paper-aligned); kept only for smoke/debug:
  #   python src/grpo/jsonl_to_verl_parquet.py af  --in data/sft/af.train.prefix.jsonl --out data/verl/af_smoke --n 4000 --val 256
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import re
import sys

import pandas as pd

REPO_SRC = "src"
sys.path.insert(0, REPO_SRC)


def _load(modname, relpath):
    spec = importlib.util.spec_from_file_location(modname, f"{REPO_SRC}/{relpath}")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def af_rows(in_path, n, seed, exclude_keys_path=None):
    af = _load("atp_af_common", "grpo/af_common.py")
    excl = set()
    if exclude_keys_path:
        excl = {tuple(k) for k in json.load(open(exclude_keys_path))}
        print(f"[af] excluding {len(excl)} (id,prefix_k) keys (e.g. AF#3 tiny-SFT 64) from GRPO pool")
    # balance=False: train on the SFT's NATURAL SAFE/FAIL distribution (apple-to-apple);
    # SFT never rebalances. (balance only ever fired when --n was passed.)
    recs = af.build_af_grpo_records(in_path, n=n, seed=seed, balance=False, exclude_keys=excl)
    rows = []
    for i, r in enumerate(recs):
        gt = {"gold_step": int(r["gold_step"]), "gold_agent": str(r["gold_agent"])}
        traj = re.sub(r"__k\d+$", "", str(r.get("id") or f"_noid{i}"))  # base trajectory id
        rows.append({
            "data_source": "af_online",
            "prompt": r["prompt"],                       # == prompt_messages
            "ability": "agent_audit",
            "reward_model": {"style": "rule", "ground_truth": json.dumps(gt)},
            "extra_info": {"index": i, "_group": traj, **gt},
        })
    return rows


def apb_rows(in_path, n, seed, exclude_ids_path=None):
    apb = _load("atp_apb_common", "grpo/apb_common.py")
    excl = set()
    if exclude_ids_path:
        excl = set(int(x) for x in json.load(open(exclude_ids_path)))
        print(f"[apb] excluding {len(excl)} test ids (matched-294) from GRPO pool")
    recs = apb.build_apb_grpo_records(in_path, n=n, seed=seed, exclude_ids=excl)
    rows = []
    for i, r in enumerate(recs):
        rows.append({
            "data_source": "apb_posthoc",
            "prompt": r["prompt"],
            "ability": "agent_audit",
            "reward_model": {"style": "rule", "ground_truth": json.dumps(r["ref_labels"])},
            "extra_info": {"index": i, "_group": str(int(r["total_index"])),
                           "total_index": int(r["total_index"])},
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["af", "apb"])
    ap.add_argument("--in", dest="in_path", required=True)
    ap.add_argument("--out", dest="out_dir", required=True)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--val", type=int, default=128, help="rows held out for val.parquet")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude-keys", default=None, help="AF: json [[id,prefix_k],..] to drop (AF#3 tiny-SFT 64)")
    ap.add_argument("--exclude-ids", default=None, help="APB: json [id,..] to drop (matched-294 test)")
    a = ap.parse_args()

    if a.task == "af":
        rows = af_rows(a.in_path, a.n, a.seed, exclude_keys_path=a.exclude_keys)
    else:
        rows = apb_rows(a.in_path, a.n, a.seed, exclude_ids_path=a.exclude_ids)
    # Group-aware (task-disjoint) val holdout: assign WHOLE trajectories to val so that
    # same-trajectory AF prefixes never straddle train/val (the old rows[:val] leaked them).
    # APB rows are 1-per-trajectory, so this reduces to a plain trajectory holdout.
    groups: dict = {}
    for r in rows:
        groups.setdefault(r["extra_info"]["_group"], []).append(r)
    gkeys = list(groups.keys())
    random.Random(a.seed + 1).shuffle(gkeys)
    val, train = [], []
    for gk in gkeys:
        (val if len(val) < a.val else train).extend(groups[gk])
    for r in val:
        r["extra_info"]["split"] = "val"
    for r in train:
        r["extra_info"]["split"] = "train"

    os.makedirs(a.out_dir, exist_ok=True)
    pd.DataFrame(train).to_parquet(os.path.join(a.out_dir, "train.parquet"))
    pd.DataFrame(val).to_parquet(os.path.join(a.out_dir, "val.parquet"))
    print(f"[{a.task}] wrote {len(train)} train + {len(val)} val -> {a.out_dir}")


if __name__ == "__main__":
    main()
