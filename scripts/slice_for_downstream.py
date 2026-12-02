"""slice_for_downstream.py — produce selected-layer + 20%-td-split SINGLE-LAYER feature files for R5/R3.
For a backbone at its R1 val-best AF layer L: AF train2'/val' (20% task-disjoint re-split of AF-train, sliced at L),
AF test / W&W test / AH(ah_reformat) test (sliced at L). Output → features/{bb}_sel/. The OOD/AH/controls scripts
read these single-layer files unchanged (with --arch logreg). No GPU; raw-numpy slicing preserves all npz keys.
"""
from __future__ import annotations
import argparse, json, os
import numpy as np

V10 = "features/{bb}_ps"     # all-layer AF train2 + val (the AF-train pool)
V8 = "features/{bb}_ps"       # all-layer af.test / ww.test / ah_reformat.test
TD = "data/splits/af_td_split.json"   # 20% task-disjoint split (train2_ids / val_ids)


def load(path):
    d = np.load(path, allow_pickle=True)
    metas = d["metas"]; ml = json.loads(str(metas)) if metas.shape == () else list(metas)
    return {k: d[k] for k in d.files if k != "metas"}, ml


def slice_save(arrs, metas, L, out):
    o = dict(arrs)
    o["step_hs"] = np.ascontiguousarray(arrs["step_hs"][:, :, L:L + 1, :])
    if "last_hs" in arrs:               # [N, num_layers, H] → single layer (kept for schema compat)
        o["last_hs"] = np.ascontiguousarray(arrs["last_hs"][:, L:L + 1, :])
    o["metas"] = np.array(metas, dtype=object)
    np.savez_compressed(out, **o)
    print(f"  wrote {out}  ({o['step_hs'].shape})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bb", required=True); ap.add_argument("--layer", type=int, required=True)
    args = ap.parse_args()
    bb, L = args.bb, args.layer
    out_dir = f"features/{bb}_sel"; os.makedirs(out_dir, exist_ok=True)
    d10, d8 = V10.format(bb=bb), V8.format(bb=bb)
    sp = json.load(open(TD)); tr_ids = set(sp["train2_ids"]); va_ids = set(sp["val_ids"])

    # AF train2'/val' = 20% task-disjoint re-split of (train2 + val), sliced at L
    a1, m1 = load(f"{d10}/af.train2.npz"); a2, m2 = load(f"{d10}/af.val.npz")
    pool_hs = np.concatenate([a1["step_hs"], a2["step_hs"]], 0)
    pool_mask = np.concatenate([a1["step_mask"], a2["step_mask"]], 0)
    pool_last = np.concatenate([a1["last_hs"], a2["last_hs"]], 0) if "last_hs" in a1 else None
    pool_metas = m1 + m2
    tr_keep = [i for i, m in enumerate(pool_metas) if m["id"] in tr_ids]
    va_keep = [i for i, m in enumerate(pool_metas) if m["id"] in va_ids]
    print(f"[slice {bb} hs{L}] pool={len(pool_metas)} train2'={len(tr_keep)} val'={len(va_keep)}", flush=True)
    for keep, name in [(tr_keep, "af.train2"), (va_keep, "af.val")]:
        arrs = {"step_hs": pool_hs[keep], "step_mask": pool_mask[keep]}
        if pool_last is not None:
            arrs["last_hs"] = pool_last[keep]
        slice_save(arrs, [pool_metas[i] for i in keep], L, f"{out_dir}/{name}.npz")

    # AF test / W&W test / AH(ah_reformat) test (sliced at L)
    for src, name in [(f"{d8}/af.test.npz", "af.test"), (f"{d8}/ww.test.npz", "ww.test"),
                      (f"{d8}/ah_reformat.test.npz", "ah.test")]:
        if os.path.exists(src):
            a, m = load(src); slice_save(a, m, L, f"{out_dir}/{name}.npz")
        else:
            print(f"  [skip] {src} missing", flush=True)
    print(f"[slice {bb} hs{L}] DONE -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
