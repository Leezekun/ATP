"""interp_features.py — sparse-autoencoder interpretability (CPU). What do the top failure features fire on?

From the per-token SAE store + the AF failure ranking (rank_L20.npy), for the top-N failure
features: (1) B(error)-step vs safe-step whole-step-mean activation stats; (2) a max-activating
example — the trajectory step whose whole-step-mean activation of that feature is highest, with its
role + action/content snippet (re-rendered from the jsonl). Produces a failure-feature table.
"""
from __future__ import annotations
import argparse, json, sys
import numpy as np
sys.path.insert(0, "src")


def step_mean_full(tr, k, d_sae):
    rg = tr["steps"][k]["whole"]
    if rg is None:
        return None
    t0, t1 = rg
    acc = np.zeros(d_sae, np.float64)
    for t in range(t0, t1 + 1):
        acc[tr["tok_idx"][t]] += tr["tok_val"][t]
    return acc / max(t1 - t0 + 1, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", nargs="+", required=True)
    ap.add_argument("--rank", required=True); ap.add_argument("--jsonl", required=True)
    ap.add_argument("--topn", type=int, default=30); ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ranked = np.load(args.rank)
    trajs = []
    d_sae = None
    for p in args.store:
        d = np.load(p, allow_pickle=True); trajs.extend(list(d["trajs"])); d_sae = int(d["d_sae"])
    feats = ranked[:args.topn]
    raw = {r["id"]: r for r in (json.loads(l) for l in open(args.jsonl))}

    # accumulate B-vs-safe stats + track argmax step per feature
    b_sum = np.zeros(args.topn); s_sum = np.zeros(args.topn); b_act = np.zeros(args.topn)
    nb = ns = 0
    best = [(-1, None) for _ in range(args.topn)]   # (val, (id,step))
    for tr in trajs:
        gt = int(tr["gt_step"])
        for k in range(tr["n_steps"]):
            mv = step_mean_full(tr, k, d_sae)
            if mv is None:
                continue
            fv = mv[feats]
            isB = gt >= 0 and k == gt
            if isB:
                b_sum += fv; b_act += (fv > 0); nb += 1
            elif gt < 0 or k < gt:
                s_sum += fv; ns += 1
            for fi in range(args.topn):
                if fv[fi] > best[fi][0]:
                    best[fi] = (fv[fi], (tr["id"], k))

    table = []
    for fi, f in enumerate(feats):
        bid, bk = best[fi][1] if best[fi][1] else (None, None)
        snip = ""
        if bid in raw and bk is not None and bk < len(raw[bid]["turns"]):
            tn = raw[bid]["turns"][bk]
            snip = (tn.get("action") or tn.get("content") or tn.get("thought") or "")[:120]
            role = tn.get("role", "")
        else:
            role = ""
        table.append({
            "feature": int(f),
            "mean_B": round(float(b_sum[fi] / max(nb, 1)), 4),
            "mean_safe": round(float(s_sum[fi] / max(ns, 1)), 4),
            "act_rate_B": round(float(b_act[fi] / max(nb, 1)), 3),
            "max_example": {"id": bid, "step": bk, "role": role, "snippet": snip},
        })
    json.dump({"n_B": nb, "n_safe": ns, "topn": args.topn, "features": table}, open(args.out, "w"), indent=2)
    print(f"[interp] B={nb} safe={ns}; top failure features + max-activating examples:")
    for r in table[:12]:
        e = r["max_example"]
        print(f"  feat {r['feature']:6d} Bmean={r['mean_B']:.2f} safe={r['mean_safe']:.2f} "
              f"actB={r['act_rate_B']:.2f} | {e['role'][:14]:14} {e['snippet'][:60]!r}")
    print(f"[interp] wrote {args.out}")


if __name__ == "__main__":
    main()
