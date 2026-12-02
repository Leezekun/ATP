"""Build APB GRPO parquet whose val == the ATP probe's val (closes known-problem ④ for APB).

Problem ④: the old data/verl/apb used a RANDOM 64-traj val carved from the 700 train, so RL
selected its best ckpt on a val that differs from what ATP/SFT select on -> not comparable.

Fix: per backbone, the ATP probe ( main results) selects on the val_keys stored in
  data/splits/apb_split_store_{llama,q25,q3}.json   (key = "dataset::total_index").
We verified the integer after "::" IS the global total_index used by the GRPO source
  data/apb_sft/apb.train.jsonl  (700 trajs; fields prompt_messages/target/total_index).
So we rebuild, per backbone:
  data/verl/apb_{bb}/val.parquet   = GRPO rows whose total_index in that backbone's val_keys
  data/verl/apb_{bb}/train.parquet = the remaining 700 - val (minus matched-294 test, defensive)
=> RL selects on the EXACT same trajectories as ATP; both report on matched-294. Apple-to-apple.

The 7B/8B APB RL are optional (need APB traj-SFT 7B/8B first) but their aligned parquets are
built here too so the val definition is fixed once and for all.
"""
import json, importlib.util, os, sys
import pandas as pd

REPO = "."
SRC = f"{REPO}/data/apb_sft/apb.train.jsonl"            # 700-traj GRPO source (global total_index)
TEST294 = f"{REPO}/results/apb_matched294_ids.json"  # reporting test (leakage guard)
STORES = {                                              # backbone -> ATP probe split store
    "llama": f"{REPO}/data/splits/apb_split_store_llama.json",  # Llama-3.2-3B
    "q25":   f"{REPO}/data/splits/apb_split_store_q25.json",    # Qwen2.5-7B
    "q3":    f"{REPO}/data/splits/apb_split_store_q3.json",     # Qwen3-8B
}

# import build_apb_grpo_records from src/grpo/apb_common.py
spec = importlib.util.spec_from_file_location("atp_apb_common", f"{REPO}/src/grpo/apb_common.py")
apb = importlib.util.module_from_spec(spec); spec.loader.exec_module(apb)


def grpo_row(rec, i, split):
    return {
        "data_source": "apb_posthoc",
        "prompt": rec["prompt"],
        "ability": "agent_audit",
        "reward_model": {"style": "rule", "ground_truth": json.dumps(rec["ref_labels"])},
        "extra_info": {"index": i, "_group": str(int(rec["total_index"])),
                       "total_index": int(rec["total_index"]), "split": split},
    }


def main():
    test_ti = set(int(x) for x in json.load(open(TEST294)))
    # all 700 records (build_apb_grpo_records yields prompt/ref_labels/total_index; shuffle is harmless,
    # we split by total_index membership not position)
    recs = apb.build_apb_grpo_records(SRC, n=None, seed=0, exclude_ids=set())
    by_ti = {int(r["total_index"]): r for r in recs}
    src_ti = set(by_ti)
    print(f"GRPO source: {len(recs)} recs, {len(src_ti)} unique total_index "
          f"({len(src_ti & test294_guard(test_ti, src_ti))} overlap matched-294 -> excluded from train)")

    for bb, sp_path in STORES.items():
        sp = json.load(open(sp_path))
        val_ti = set(int(k.split("::")[1]) for k in sp["val_keys"])
        miss = val_ti - src_ti
        assert not miss, f"[{bb}] {len(miss)} val total_index not in GRPO source: {sorted(miss)[:5]}"

        val_rows, train_rows = [], []
        for ti, rec in by_ti.items():
            if ti in val_ti:
                val_rows.append(grpo_row(rec, len(val_rows), "val"))
            elif ti in test_ti:
                continue  # defensive leakage guard (should be none: source is train-only)
            else:
                train_rows.append(grpo_row(rec, len(train_rows), "train"))

        # sanity
        v_ti = set(r["extra_info"]["total_index"] for r in val_rows)
        t_ti = set(r["extra_info"]["total_index"] for r in train_rows)
        assert v_ti == val_ti, f"[{bb}] val mismatch: built {len(v_ti)} vs want {len(val_ti)}"
        assert not (v_ti & t_ti), f"[{bb}] train/val overlap!"
        assert not (t_ti & test_ti), f"[{bb}] test leaked into train!"

        out = f"{REPO}/data/verl/apb_{bb}"
        os.makedirs(out, exist_ok=True)
        pd.DataFrame(train_rows).to_parquet(f"{out}/train.parquet")
        pd.DataFrame(val_rows).to_parquet(f"{out}/val.parquet")
        print(f"[{bb}] -> {out}  train={len(train_rows)}  val={len(val_rows)}  "
              f"(val == ATP probe val_keys; total used {len(train_rows)+len(val_rows)}/700)")


def test294_guard(test_ti, src_ti):
    return test_ti & src_ti


if __name__ == "__main__":
    main()
