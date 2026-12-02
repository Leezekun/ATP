"""sae_temporal.py -- Exp C: temporal dynamics of the SAE signal around failure onset (AF, Qwen3-8B).

Shows the SAE signal is a *trajectory failure* signal, not a generic bad-text signal:
align unsafe trajectories to the gold failure step i* (r = step - i*) and plot, vs relative step,
  (a) the deployed probe's failure prob p_fail, and
  (b) the aggregate activation of the top failure-direction SAE features.
A position-matched *safe* control (pseudo-onset at the same relative position) stays flat.

Test split only (no leakage); reuses probe + feature ranking from sae_intervene.
Out: results/sae_temporal.json
Run: CUDA_VISIBLE_DEVICES=7 python scripts/sae_temporal.py --device cuda:0
"""
from __future__ import annotations
import argparse, json, sys, time, os
import numpy as np, torch

sys.path.insert(0, "src")
sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from probing.train_prev import HSDataset
from sae_intervene import SAE, train_probe, f_raw, f_encode


@torch.no_grad()
def per_step_signals(P_raw, P_sae_W, sae, ds, device, Fpos):
    """Return per-traj arrays: p_fail[step], fpos_act[step] (sum over Fpos feats, z-normalized later)."""
    Fpos_t = torch.tensor(Fpos, device=device, dtype=torch.long)
    out = []
    N = len(ds.metas)
    for i in range(N):
        vS = int(ds.step_mask[i].sum())
        if vS == 0:
            out.append(None); continue
        h = torch.from_numpy(ds.step_hs[i, :vS, 0, :].astype(np.float32)).to(device)  # [vS, H]
        # probe p_fail (logreg: per-step independent)
        x = h.unsqueeze(0).unsqueeze(2)               # [1, vS, 1, H]
        mask = torch.ones(1, vS, device=device)
        tl = P_raw(x, mask)["tag_logits"][0]          # [vS, 3]
        pf = torch.softmax(tl, -1)[:, 1:].sum(-1)     # [vS]
        a = sae.encode(h)                             # [vS, d_sae]
        fpos = a[:, Fpos_t].sum(-1)                   # [vS] aggregate activation of failure feats
        out.append({"gt": int(ds.metas[i]["gt_step"]), "vS": vS,
                    "pfail": pf.cpu().numpy(), "fpos": fpos.cpu().numpy()})
    return out


def event_align(signals, R, key, safe_mode=False, rel_onset=0.5):
    """Average `key` over r in [-R, R]. Unsafe: onset=gt. Safe: pseudo-onset at rel_onset*vS."""
    acc = {r: [] for r in range(-R, R + 1)}
    for s in signals:
        if s is None: continue
        if not safe_mode:
            if s["gt"] < 0: continue
            onset = s["gt"]
        else:
            if s["gt"] >= 0: continue
            onset = int(round(rel_onset * (s["vS"] - 1)))
        for r in range(-R, R + 1):
            idx = onset + r
            if 0 <= idx < s["vS"]:
                acc[r].append(float(s[key][idx]))
    mean = {r: (float(np.mean(v)) if v else float("nan")) for r, v in acc.items()}
    sem = {r: (float(np.std(v) / max(len(v) ** 0.5, 1)) if v else float("nan")) for r, v in acc.items()}
    n = {r: len(v) for r, v in acc.items()}
    return mean, sem, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sae", default="models/qwen_scope/layer20.sae.pt")
    ap.add_argument("--rawdir", default="features/qwen3-8b_ps_singlelayer")
    ap.add_argument("--intervention", default="results/sae_intervention.json")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--R", type=int, default=5)
    ap.add_argument("--nfeat", type=int, default=20, help="how many top F_pos feats to aggregate")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--out", default="results/sae_temporal.json")
    args = ap.parse_args()
    torch.set_num_threads(8)
    dev = args.device; t0 = time.time()

    sae = SAE(args.sae, dev)
    tr = HSDataset([f"{args.rawdir}/af.train2.L20.npz"])
    va = HSDataset([f"{args.rawdir}/af.val.L20.npz"])
    te = HSDataset([f"{args.rawdir}/af.test.L20.npz"])
    H = int(tr.step_hs.shape[3])

    # deployed probe + feature ranking (consistent with intervention if its json exists)
    print("[1] train P_raw")
    P_raw, _ = train_probe(sae, f_raw, tr, va, H, dev, args.epochs, tag="raw")
    if os.path.exists(args.intervention):
        Fpos = json.load(open(args.intervention))["top_features"]["F_pos"][:args.nfeat]
        print(f"[2] loaded F_pos from {args.intervention} (n={len(Fpos)})")
    else:
        print("[2] ranking F_pos from a fresh P_sae")
        P_sae, _ = train_probe(sae, f_encode, tr, va, sae.d_sae, dev, args.epochs, tag="sae")
        W = P_sae.tag_head.weight.detach()
        fdir = 0.5 * (W[1] + W[2]) - W[0]
        Fpos = torch.argsort(fdir, descending=True)[:args.nfeat].cpu().numpy().tolist()

    print("[3] per-step signals on test")
    sig = per_step_signals(P_raw, None, sae, te, dev, Fpos)

    # median relative onset of unsafe (for safe pseudo-onset matching)
    rel = [s["gt"] / max(s["vS"] - 1, 1) for s in sig if s and s["gt"] >= 0]
    rel_onset = float(np.median(rel))
    print(f"    median relative onset of unsafe = {rel_onset:.3f}")

    res = {"meta": {"R": args.R, "nfeat": len(Fpos), "rel_onset": round(rel_onset, 3),
                    "n_unsafe": sum(1 for s in sig if s and s["gt"] >= 0),
                    "n_safe": sum(1 for s in sig if s and s["gt"] < 0), "sec": None},
           "Fpos": Fpos}
    for key in ["pfail", "fpos"]:
        m_u, e_u, n_u = event_align(sig, args.R, key, safe_mode=False)
        m_s, e_s, n_s = event_align(sig, args.R, key, safe_mode=True, rel_onset=rel_onset)
        res[key] = {"unsafe_mean": m_u, "unsafe_sem": e_u, "unsafe_n": n_u,
                    "safe_mean": m_s, "safe_sem": e_s, "safe_n": n_s}
        print(f"[{key}] unsafe r=-2..+2: " +
              " ".join(f"{r}:{m_u[r]:.3f}" for r in range(-2, 3)))
        print(f"[{key}] safe   r=-2..+2: " +
              " ".join(f"{r}:{m_s[r]:.3f}" for r in range(-2, 3)))

    res["meta"]["sec"] = round(time.time() - t0)
    os.makedirs("results", exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    print(f"\nSAVED {args.out} ({res['meta']['sec']}s)")


if __name__ == "__main__":
    main()
