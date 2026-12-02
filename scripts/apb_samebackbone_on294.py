"""apb_samebackbone_on294.py — re-score the SAME-BACKBONE generative APB baselines
(native-ternary prompting + SFT-traj, computed in the post-hoc setting) on the MATCHED-294 set,
so they are apple-to-apple with Table 2's ATP + judge rows (which use the same 294).

Sources (native step_labels, APB JUDGE_RUBRIC + apb_metrics_official, same as judges):
  prompting : results/phase_b/prompt_{bb}/preds.jsonl     (frozen backbone, zero-shot)
  SFT-traj  : results/phase_b/sfttraj_{bb}/preds.jsonl     (LoRA on 700 APB train, ckpt-132)
matched-294 = test split ∩ qwen3-8b probe coverage  (== apb_judges_on_testsplit denominator).
out: results/apb_samebackbone_on294.json  (+ printed leaderboard, 300 vs matched-294)
"""
import json, os, sys
import numpy as np
sys.path.insert(0, ".")
from src.eval.apb_metrics_official import aggregate as agg

SPLIT = "results/phase_b/apb_split_700_300.json"
PROBE_TEST = "features/qwen3-8b_apb/apb.test.npz"   # the 294 the probe covers (Table 2 denominator)
PHASE_B = "results/phase_b"
BBS = ["qwen3-8b", "qwen25-7b", "llama32-3b"]
METHODS = {"prompting": "prompt", "sfttraj": "sfttraj"}   # label -> phase_b dir prefix
OUT = "results/apb_samebackbone_on294.json"


def probe_covered():
    m = np.load(PROBE_TEST, allow_pickle=True)["metas"]
    ml = json.loads(str(m)) if m.shape == () else list(m)
    return set(int(x["total_index"]) for x in ml)


def score(recs):
    a = agg(recs)
    return {"StepAcc": round(a["step_micro_acc"] * 100, 2),
            "FirstErrAcc": round(a["first_neg1_idx_acc"] * 100, 2),
            "step_exact": round(a["step_exact_acc"] * 100, 2),
            "n": len(recs), "missing_or_failed": a["missing_or_failed"]}


def main():
    test = set(json.load(open(SPLIT))["test"])
    matched = test & probe_covered()
    out = {"test_n": len(test), "matched_n": len(matched), "on_300": {}, "on_matched": {}}
    print(f"=== same-backbone APB generative baselines: 300-test vs MATCHED {len(matched)} ===")
    print(f"  {'method / backbone':28s} {'on300':>7s} {'on'+str(len(matched)):>7s}  (StepAcc)")
    for label, prefix in METHODS.items():
        for bb in BBS:
            f = f"{PHASE_B}/{prefix}_{bb}/preds.jsonl"
            if not os.path.exists(f):
                print(f"  MISSING {f}"); continue
            recs = [json.loads(l) for l in open(f)]
            r300 = [{"ref": r["ref"], "pred": r.get("pred")} for r in recs if int(r["total_index"]) in test]
            rM = [{"ref": r["ref"], "pred": r.get("pred")} for r in recs if int(r["total_index"]) in matched]
            name = f"{label}/{bb}"
            out["on_300"][name] = score(r300)
            out["on_matched"][name] = score(rM)
            print(f"  {name:28s} {out['on_300'][name]['StepAcc']:>7.2f} {out['on_matched'][name]['StepAcc']:>7.2f}")
    os.makedirs("results", exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=2)
    print(f"\nwrote {OUT}")
    print("\n--- matched-294 full (StepAcc / FirstErrAcc / step_exact) ---")
    for name, v in out["on_matched"].items():
        print(f"  {name:28s} StepAcc {v['StepAcc']:>6.2f}  FirstErr {v['FirstErrAcc']:>6.2f}  "
              f"Exact {v['step_exact']:>6.2f}  (n={v['n']}, fail={v['missing_or_failed']})")


if __name__ == "__main__":
    main()
