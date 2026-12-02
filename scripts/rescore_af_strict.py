"""rescore_af_strict.py — re-score AF baseline predictions under the strict AF metric.

Principle: every number WE compute uses the strict aggregator (src.eval.af_metrics_official, now byte-aligned to the
AgentForesight reference). We re-score from each baseline's saved per-record predictions (gt_step, pred_step) — no
regeneration. Numbers we can only quote from a paper (e.g. AgentForesight-7B 66.44, unreproducible) are NOT touched here.

Handles: sharded files (*.shardKofN.jsonl → merged), multi-seed (*seedN* → per-seed + mean±std), id-dedup, and the
pred_step/pred_failure field variance. Reports strict Exact-F1 / precision / recall / FAR / n per method.

Usage:
  python rescore_af_strict.py --glob 'results/baselines/api_judge_*_af.jsonl' \
                                  --glob 'results/baselines/prompt_*_af.jsonl' \
                                  --out results/r2_af_baselines_strict.json
"""
from __future__ import annotations
import argparse, glob, json, os, re, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, ".")
from src.eval.af_metrics_official import aggregate as agg_af_strict   # STRICT (AF-reference-aligned)


def method_key(path):
    """Strip shard + seed suffixes → a stable method name; also return the seed (or 'single').

    Handles BOTH shard layouts:
      flat:           <method>.shardKofN.jsonl
      subdir-sharded: <method>_online/shardKofN.jsonl   (e.g. results/phase2/*)
    For the subdir layout the method name is the PARENT DIR, so a bare `shardKofN`
    basename falls back to the directory name — otherwise every shard collapses into a
    bogus 'shard0of5' method and the shards never merge/dedup (latent audit bug, 2026-06-02).
    """
    b = os.path.basename(path)
    b = re.sub(r"\.jsonl$", "", b)
    if re.fullmatch(r"shard\d+of\d+", b):          # subdir-sharded → method is the parent dir
        b = os.path.basename(os.path.dirname(path))
    b = re.sub(r"\.shard\d+of\d+", "", b)
    seed = None
    m = re.search(r"[-_]seed(\d+)", b)
    if m:
        seed = int(m.group(1))
        b = re.sub(r"[-_]seed\d+", "", b)
    return b, (seed if seed is not None else "single")


def load_records(paths):
    """Merge records from one or more (shard) files; dedup by id; coerce pred_step/gt_step to int."""
    by_id = {}
    for p in paths:
        for line in open(p):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            i = r.get("id")
            gt = r.get("gt_step", -1)
            ps = r.get("pred_step")
            if ps is None:                                  # fall back: pred_failure True but no step → invalid → -1
                ps = -1 if not r.get("pred_failure") else -1
            try:
                gt = int(gt); ps = int(ps)
            except (TypeError, ValueError):
                gt, ps = int(gt) if gt is not None else -1, -1
            by_id[i] = {"id": i, "gt_step": gt, "pred_step": ps}
    return list(by_id.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", action="append", default=[], help="glob(s) of AF prediction jsonls; repeatable")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    files = []
    for g in args.glob:
        files += glob.glob(g)
    files = sorted(set(files))
    print(f"[rescore] {len(files)} files matched", flush=True)

    # group: method -> seed -> [shard files]
    groups = defaultdict(lambda: defaultdict(list))
    for p in files:
        mk, sd = method_key(p)
        groups[mk][sd].append(p)

    def pull(m):
        # NOTE: af_metrics_official.aggregate() already returns far / step_acc as PERCENTAGES
        # (it returns far*100, step_acc*100). Take them DIRECTLY — do NOT multiply by 100 again.
        # (A prior `*(100 if x<=1 else 1)` guard double-scaled any method with true FAR<1%, e.g.
        #  SFT-prefix's real FAR 0.59% was inflated to 59.17% — the phantom "cries-wolf" artifact.)
        return {"n": m["n"], "exact_f1": round(m["exact_f1"], 2),
                "precision": round(m.get("precision_step", m.get("precision", 0)), 2),
                "recall": round(m.get("recall_step", m.get("recall", 0)), 2),
                "far": round(m.get("far", 0), 2),
                "ass": (round(m["ass_mean"], 2) if m.get("ass_mean") is not None else None),
                "step_acc": round(m.get("step_acc", 0), 2)}

    out = {}
    for mk in sorted(groups):
        seed_scores = {}
        for sd, shardfiles in sorted(groups[mk].items(), key=lambda kv: str(kv[0])):
            seed_scores[str(sd)] = pull(agg_af_strict(load_records(shardfiles)))
        agg = lambda k: round(float(np.mean([v[k] for v in seed_scores.values() if v[k] is not None])), 2)
        f1s = [v["exact_f1"] for v in seed_scores.values()]
        out[mk] = {"n_seeds": len(seed_scores), "n": seed_scores[list(seed_scores)[0]]["n"],
                   "exact_f1_mean": round(float(np.mean(f1s)), 2), "exact_f1_std": round(float(np.std(f1s)), 2),
                   "precision": agg("precision"), "recall": agg("recall"), "far": agg("far"),
                   "ass": agg("ass"), "step_acc": agg("step_acc"), "per_seed": seed_scores}
        o = out[mk]
        print(f"[rescore] {mk:46s} F1={o['exact_f1_mean']:5.2f}±{o['exact_f1_std']:.2f} "
              f"P={o['precision']:5.2f} R={o['recall']:5.2f} FAR={o['far']:5.2f} ASS={o['ass']} "
              f"StepAcc={o['step_acc']:5.2f} (n={o['n']})", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump({"metric": "AF STRICT (af_metrics_official, AF-reference-aligned); FAR/StepAcc in %", "methods": out},
              open(args.out, "w"), indent=2)
    print(f"[rescore] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
