"""sae_lr_curve.py -- efficient bare-linear (logreg) SAE top-K / random-K recoverability curve.

Apples-to-apple with the PCA curve (SAME bare-linear head as the paper's primary probe). Trick: encode
ONCE, cache only the top-1000 ranked + 1000 random columns, then train each K on slices (no re-encoding).
Merges sae_topk_lr / sae_randomk_lr / sae_full_logreg into results/sae_recoverability.json.
Run: CUDA_VISIBLE_DEVICES=7 python scripts/sae_lr_curve.py --device cuda:0
"""
from __future__ import annotations
import argparse, json, sys
import numpy as np, torch
sys.path.insert(0, "src"); sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from probing.train_prev import HSDataset
from sae_intervene import train_probe, score, SAE, f_encode
from src.eval.af_metrics_official import aggregate as agg_af


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rawdir", default="features/qwen3-8b_ps_singlelayer")
    ap.add_argument("--sae", default="models/qwen_scope/layer20.sae.pt")
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--out", default="results/sae_recoverability.json")
    a = ap.parse_args(); torch.set_num_threads(8); dev = a.device
    sae = SAE(a.sae, dev)
    tr = HSDataset([f"{a.rawdir}/af.train2.L20.npz"]); va = HSDataset([f"{a.rawdir}/af.val.L20.npz"]); te = HSDataset([f"{a.rawdir}/af.test.L20.npz"])

    # 1. rank features (logreg full SAE code) + sanity F1
    P_sae, _ = train_probe(sae, f_encode, tr, va, sae.d_sae, dev, a.epochs, tag="sae_full")
    sae_full = round(agg_af(score(P_sae, sae, f_encode, te, dev)[0])["exact_f1"], 2)
    W = P_sae.tag_head.weight.detach(); fdir = 0.5 * (W[1] + W[2]) - W[0]
    nact = torch.zeros(sae.d_sae, device=dev)
    for i in range(tr.step_hs.shape[0]):
        vS = int(tr.step_mask[i].sum())
        if vS: nact += (sae.encode(torch.from_numpy(tr.step_hs[i, :vS, 0, :].astype(np.float32)).to(dev)) > 0).sum(0).float()
    rankable = nact >= 10
    fm = fdir.clone(); fm[~rankable] = -1e9
    top1000 = torch.argsort(fm, descending=True)[:1000].cpu().numpy()
    rng = np.random.default_rng(0)
    pool = rng.choice(np.setdiff1d(torch.where(rankable)[0].cpu().numpy(), top1000), size=1000, replace=False)
    keep = torch.tensor(np.concatenate([top1000, pool]), device=dev, dtype=torch.long)   # [2000]
    print(f"[lr] P_sae full logreg={sae_full}  rankable={int(rankable.sum())}  keepcols={keep.numel()}")

    # 2. pre-encode each split ONCE, slice to keepcols, replace step_hs (cols 0:1000=top, 1000:2000=random)
    def reduce(ds):
        N, S = ds.step_hs.shape[0], ds.step_hs.shape[1]
        red = np.zeros((N, S, 1, keep.numel()), np.float16)
        for i in range(N):
            vS = int(ds.step_mask[i].sum())
            if vS:
                h = torch.from_numpy(ds.step_hs[i, :vS, 0, :].astype(np.float32)).to(dev)
                red[i, :vS, 0, :] = sae.encode(h)[:, keep].cpu().numpy().astype(np.float16)
        ds.step_hs = red
    for ds in (tr, va, te): reduce(ds)
    print("[lr] cached reduced codes; training per-K logreg on slices")

    Ks = [2, 5, 10, 20, 50, 100, 200, 500, 1000]
    ftop = lambda K: (lambda s, x: x[..., :K])
    frnd = lambda K: (lambda s, x: x[..., 1000:1000 + K])
    sae_lr, rnd_lr = {}, {}
    for K in Ks:
        Ps, _ = train_probe(None, ftop(K), tr, va, K, dev, a.epochs, tag=f"top{K}")
        sae_lr[str(K)] = round(agg_af(score(Ps, None, ftop(K), te, dev)[0])["exact_f1"], 2)
        Pr, _ = train_probe(None, frnd(K), tr, va, K, dev, a.epochs, tag=f"rnd{K}")
        rnd_lr[str(K)] = round(agg_af(score(Pr, None, frnd(K), te, dev)[0])["exact_f1"], 2)
        print(f"    K={K:5d}  SAE-top(LR)={sae_lr[str(K)]:.2f}  random(LR)={rnd_lr[str(K)]:.2f}")

    d = json.load(open(a.out))
    d["sae_topk_lr"] = sae_lr; d["sae_randomk_lr"] = rnd_lr; d["meta"]["sae_full_logreg"] = sae_full
    d["meta"]["raw_upper_bound"] = d["meta"].get("raw_upper_bound", 70.74)
    d["meta"]["note_lr"] = "sae_topk_lr/sae_randomk_lr/pca_topk/ica_topk all use the SAME bare-linear (logreg) head; sae_topk is the published LinearBackbone strict sweep."
    json.dump(d, open(a.out, "w"), indent=2)
    print(f"SAVED merged -> {a.out}")


if __name__ == "__main__":
    main()
