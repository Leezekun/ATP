"""apb_judges_on_testsplit.py — re-score APB's released judge predictions (and our own API-judge runs)
on OUR 300-example test split, for an apple-to-apple comparison with the ATP probe.

WHY: APB ships per-example judge predictions for the FULL 1000 records. We split those 1000 into 700 train /
300 test. Judges' full-1000 StepAcc is +3..+6 higher than on our (harder) 300-test partition, so quoting full-set
numbers next to our 300-test probe would be apples-to-oranges. This re-scores every judge on the SAME 300 test.
Mapping verified: released `index_in_dataset` → orig position → `total_index`; orig GT == our test GT (294/294).
"""
import json, glob, os, sys
import numpy as np
sys.path.insert(0, ".")
from src.eval.apb_metrics_official import aggregate as agg

SPLIT = "results/phase_b/apb_split_700_300.json"
APB_RESULTS = "external/apb/eval/results"
OURS = "results/phase_b"   # judge_gpt-5.4/, judge_deepseek-v4-*/ with preds.jsonl (total_index, ref, pred)
OUT = "results/apb_judges_on_300test.json"
PROBE_TEST = "features/qwen3-8b_apb/apb.test.npz"   # the probe's covered trajs (294, drops 6 overflow of the 300)


def probe_covered():
    m = np.load(PROBE_TEST, allow_pickle=True)["metas"]
    ml = json.loads(str(m)) if m.shape == () else list(m)
    return set(int(x["total_index"]) for x in ml)


def load_maps():
    test = set(json.load(open(SPLIT))["test"])
    ti2gt, dspos2ti = {}, {}
    for ds in ["bfcl", "gaia_dev", "hotpotqa", "tau2"]:
        for pos, r in enumerate(json.loads(l) for l in open(f"external/apb/data/AgentProcessBench/{ds}.jsonl")):
            ti2gt[r["total_index"]] = r["step_labels"]; dspos2ti[(ds, pos)] = r["total_index"]
    return test, ti2gt, dspos2ti


def score_records(recs):
    a = agg(recs)
    return {"StepAcc": round(a["step_micro_acc"] * 100, 2), "FirstErrAcc": round(a["first_neg1_idx_acc"] * 100, 2),
            "step_exact": round(a["step_exact_acc"] * 100, 2), "n": len(recs)}


def main():
    test, ti2gt, dspos2ti = load_maps()
    p294 = probe_covered()
    matched = test & p294   # the 294 the probe actually scores → apple-to-apple denominator (#3 fix)
    out = {"test_n": len(test), "matched_n": len(matched), "split": SPLIT,
           "released_on_300": {}, "released_on_matched": {}, "ours_on_300": {}, "ours_on_matched": {}, "released_full1000": {}}

    # APB-released judges (rescored on our 300, the matched 294, and full 1000)
    for md in sorted(glob.glob(f"{APB_RESULTS}/*")):
        if not os.path.isdir(md):
            continue
        recs300, recsM, recs1000 = [], [], []
        for f in glob.glob(f"{md}/*.jsonl"):
            ds = os.path.basename(f).split("__")[0]
            for r in (json.loads(l) for l in open(f)):
                ti = dspos2ti.get((ds, r["index_in_dataset"]))
                if ti is None:
                    continue
                rec = {"ref": ti2gt[ti], "pred": r.get("step_labels")}
                recs1000.append(rec)
                if ti in test:
                    recs300.append(rec)
                if ti in matched:
                    recsM.append(rec)
        name = os.path.basename(md)
        if recs300:
            out["released_on_300"][name] = score_records(recs300)
            out["released_on_matched"][name] = score_records(recsM)
            out["released_full1000"][name] = {"StepAcc": score_records(recs1000)["StepAcc"]}

    # our own API-judge runs (already on the 300)
    for md in sorted(glob.glob(f"{OURS}/judge_*")):
        f = f"{md}/preds.jsonl"
        if not os.path.exists(f):
            continue
        recs = list(json.loads(l) for l in open(f))
        r300 = [{"ref": r["ref"], "pred": r["pred"]} for r in recs if r["total_index"] in test]
        rM = [{"ref": r["ref"], "pred": r["pred"]} for r in recs if r["total_index"] in matched]
        if r300:
            nm = os.path.basename(md).replace("judge_", "")
            out["ours_on_300"][nm] = score_records(r300)
            out["ours_on_matched"][nm] = score_records(rM)

    json.dump(out, open(OUT, "w"), indent=2)
    # print sorted leaderboards: 300 vs matched-294
    print(f"=== Judges: OUR 300 test  vs  MATCHED {len(matched)} (probe-covered, apple-to-apple) — wrote {OUT} ===")
    c300 = {f"{k}(rel)": v["StepAcc"] for k, v in out["released_on_300"].items()}
    c300.update({f"{k}(ours)": v["StepAcc"] for k, v in out["ours_on_300"].items()})
    cM = {f"{k}(rel)": v["StepAcc"] for k, v in out["released_on_matched"].items()}
    cM.update({f"{k}(ours)": v["StepAcc"] for k, v in out["ours_on_matched"].items()})
    print(f"  {'judge':36s} {'on300':>7s} {'on'+str(len(matched)):>7s}")
    for k, v in sorted(c300.items(), key=lambda x: -x[1]):
        print(f"  {k:36s} {v:>7.2f} {cM.get(k, float('nan')):>7.2f}")


if __name__ == "__main__":
    main()
