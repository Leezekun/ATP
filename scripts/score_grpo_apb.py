"""Score an APB preds.jsonl on the matched-294 test split (apple-to-apple).

Usage: score_grpo_apb.py <preds.jsonl> [label]
preds.jsonl rows: {total_index, ref, pred}  (as written by apb_prompt_local.py)
Reports StepAcc (step_micro_acc, PRIMARY) / StepExact / FirstErrAcc on the 294 subset.
"""
import json, sys
sys.path.insert(0, ".")
from src.eval.apb_metrics_official import aggregate

preds_path = sys.argv[1]
label = sys.argv[2] if len(sys.argv) > 2 else preds_path
test294 = set(int(x) for x in json.load(open("results/apb_matched294_ids.json")))

rows = [json.loads(l) for l in open(preds_path)]
recs = [{"ref": r["ref"], "pred": r["pred"]} for r in rows if int(r["total_index"]) in test294]
m = aggregate(recs)
print(f"[{label}] on matched-294: n={m['n']}/{len(test294)}  "
      f"StepAcc={m['step_micro_acc']*100:.2f}  StepExact={m['step_exact_acc']*100:.2f}  "
      f"FirstErrAcc={m['first_neg1_idx_acc']*100:.2f}  missing={m['missing_or_failed']}")
print(json.dumps({"label": label, "n": m["n"], "step_acc": round(m["step_micro_acc"]*100, 2),
                  "step_exact": round(m["step_exact_acc"]*100, 2),
                  "first_err_acc": round(m["first_neg1_idx_acc"]*100, 2),
                  "missing": m["missing_or_failed"]}))
