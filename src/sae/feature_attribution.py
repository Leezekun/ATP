"""feature_attribution.py — which SAE features mark failing/first-error steps.

Model-free signal: compare mean SAE feature activation at the ground-truth
first-error step (B step) vs. at safe (pre-error / safe-traj) steps, across the
AF train set. Ranks features by a simple mean-activation difference and by how
often they are among the top active features on B steps. This produces the first
"failure-feature" table for the decision gate, independent of the probe head.

Reads the SAE-feature npz (step_hs = [N,S,1,d_sae]) + metas (gt_step).
"""
from __future__ import annotations
import argparse, json
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--feats", nargs="+", required=True, help="SAE-feature npz shard(s)")
    p.add_argument("--out", required=True)
    p.add_argument("--topn", type=int, default=40)
    args = p.parse_args()

    b_sum = None      # sum of activations on B (first-error) steps
    safe_sum = None   # sum on safe steps
    b_cnt = 0
    safe_cnt = 0
    b_active = None   # count of times feature is active (nonzero) on B steps

    for fp in args.feats:
        d = np.load(fp, allow_pickle=True)
        hs = d["step_hs"]            # [N,S,1,d_sae] fp16
        mask = d["step_mask"]
        metas = d["metas"].tolist()
        N, S, _, d_sae = hs.shape
        if b_sum is None:
            b_sum = np.zeros(d_sae, np.float64); safe_sum = np.zeros(d_sae, np.float64)
            b_active = np.zeros(d_sae, np.float64)
        for i in range(N):
            gt = int(metas[i]["gt_step"])
            valid = int(mask[i].sum())
            for s in range(valid):
                vec = hs[i, s, 0, :].astype(np.float32)
                if gt >= 0 and s == gt:
                    b_sum += vec; b_cnt += 1
                    b_active += (vec != 0)
                elif gt < 0 or s < gt:        # safe-traj steps or pre-error steps
                    safe_sum += vec; safe_cnt += 1

    b_mean = b_sum / max(b_cnt, 1)
    safe_mean = safe_sum / max(safe_cnt, 1)
    diff = b_mean - safe_mean
    b_active_rate = b_active / max(b_cnt, 1)

    order = np.argsort(-diff)[:args.topn]
    table = [{
        "feature": int(f),
        "mean_act_B": round(float(b_mean[f]), 4),
        "mean_act_safe": round(float(safe_mean[f]), 4),
        "diff": round(float(diff[f]), 4),
        "active_rate_B": round(float(b_active_rate[f]), 3),
    } for f in order]

    payload = {
        "n_B_steps": b_cnt, "n_safe_steps": safe_cnt, "d_sae": int(b_sum.shape[0]),
        "top_failure_features": table,
        "n_features_diff_positive": int((diff > 0).sum()),
        "diff_concentration_top40_share": round(
            float(np.sort(diff)[::-1][:40].clip(min=0).sum() / max(diff.clip(min=0).sum(), 1e-9)), 4),
    }
    json.dump(payload, open(args.out, "w"), indent=2)
    print(f"[attrib] B steps={b_cnt} safe steps={safe_cnt}")
    print(f"[attrib] top failure features (by mean-act diff):")
    for r in table[:15]:
        print(f"  feat {r['feature']:6d}  diff={r['diff']:+.3f}  "
              f"B={r['mean_act_B']:.3f} safe={r['mean_act_safe']:.3f} act_rate_B={r['active_rate_B']:.2f}")
    print(f"[attrib] wrote {args.out}")


if __name__ == "__main__":
    main()
