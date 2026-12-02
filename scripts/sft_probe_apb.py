"""sft_probe_apb.py — APB analog of sft_probe: train ATP (bidir GRU ternary head) on the FROZEN
dense-ternary traj-SFT'd backbone's hidden states (features/{bb}_sft_apb, all layers). Mirrors the AF
SFT-then-ATP recipe: linear layer sweep (val-select StepAcc) -> L_sft; then bidir GRU ternary at L_sft,
3-seed, val-select epoch on StepAcc, report apb.test StepAcc with the official agg_apb scorer.
This is config (3) SFT-then-ATP for Table 8's APB column. Same readout family + render as e2e (config 4);
the ONLY difference vs the frozen ATP is that the backbone was trajectory-level SFT'd.
out: results/r6_sft_probe_apb_{bb}_full.json
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, "src"); sys.path.insert(0, ".")
from probing.train import GRUBackbone
from src.eval.apb_metrics_official import aggregate as agg_apb

CLASS_TO_LABEL = {0: -1, 1: 0, 2: 1}
FEAT = "sft_apb"


def load(bb, split):
    z = np.load(f"features/{bb}_{FEAT}/apb.{split}.npz", allow_pickle=True)
    m = z["metas"]; ml = json.loads(str(m)) if m.shape == () else list(m)
    return z["step_hs"], z["step_mask"], z["labels"], ml   # step_hs [N,MAX,L+1,H], labels {0,1,2}/-100


class GruTernary(nn.Module):
    def __init__(s, H):
        super().__init__(); s.bb = GRUBackbone(n_layers=1, hidden=H, proj=128, layer_start=0, causal=False)
        s.emit = nn.Linear(s.bb.out_dim, 3)
    def forward(s, x, sm): return s.emit(s.bb(x.unsqueeze(2), sm))   # x:[1,n,H] -> [1,n,3]


def balanced_w(labels_list, dev):
    flat = np.concatenate([l[l != -100] for l in labels_list])
    cnt = np.bincount(flat, minlength=3).astype(np.float64)
    w = cnt.sum() / (3.0 * np.clip(cnt, 1, None))
    return torch.tensor(w, dtype=torch.float32, device=dev)


def to_recs(ml):
    """ref step_labels dicts for agg_apb."""
    return [{"ref": {k: m["step_labels"][k] for k in m["step_labels"]}} for m in ml]


@torch.no_grad()
def eval_stepacc(head, X, M, ml, L, dev):
    head.eval(); recs = []
    for i, m in enumerate(ml):
        n = int(M[i].sum())
        if n == 0:
            recs.append({"ref": m["step_labels"], "pred": {}}); continue
        x = torch.from_numpy(X[i, :n, L, :].astype(np.float32)).to(dev).unsqueeze(0)
        sm = torch.ones(1, n, dtype=torch.long, device=dev)
        pc = head(x, sm).argmax(-1)[0].cpu().numpy()
        ai = [str(a) for a in m["assistant_indices"]]
        pred = {ai[j]: CLASS_TO_LABEL[int(pc[j])] for j in range(min(len(ai), len(pc)))}
        recs.append({"ref": m["step_labels"], "pred": pred})
    return agg_apb(recs)


def linear_layer_sweep(Xtr, Mtr, Ltr, Xva, Mva, mva, nL, H, dev):
    # pack train valid steps per layer
    def packtr(L):
        xs, ys = [], []
        for i in range(Xtr.shape[0]):
            n = int(Mtr[i].sum())
            if n == 0: continue
            lab = Ltr[i, :n]
            keep = lab != -100
            if keep.sum() == 0: continue
            xs.append(Xtr[i, :n, L, :][keep].astype(np.float32)); ys.append(lab[keep].astype(np.int64))
        return torch.tensor(np.concatenate(xs), device=dev), torch.tensor(np.concatenate(ys), device=dev)
    cw = balanced_w([Ltr[i, :int(Mtr[i].sum())] for i in range(Xtr.shape[0])], dev)
    best = (-1.0, None)
    for L in range(nL):
        xtr, ytr = packtr(L)
        torch.manual_seed(0); clf = nn.Linear(H, 3).to(dev); opt = torch.optim.AdamW(clf.parameters(), lr=1e-2)
        for _ in range(200):
            opt.zero_grad(); F.cross_entropy(clf(xtr), ytr, weight=cw).backward(); opt.step()
        clf.eval()
        with torch.no_grad():
            recs = []
            for i, m in enumerate(mva):
                n = int(Mva[i].sum())
                if n == 0: recs.append({"ref": m["step_labels"], "pred": {}}); continue
                xv = torch.tensor(Xva[i, :n, L, :].astype(np.float32), device=dev)
                pc = clf(xv).argmax(-1).cpu().numpy()
                ai = [str(a) for a in m["assistant_indices"]]
                pred = {ai[j]: CLASS_TO_LABEL[int(pc[j])] for j in range(min(len(ai), len(pc)))}
                recs.append({"ref": m["step_labels"], "pred": pred})
            sacc = agg_apb(recs)["step_micro_acc"]
        if sacc > best[0]: best = (sacc, L)
        del xtr, ytr
    return best[1], round(best[0] * 100, 2)


def train_gru(bb, L, dev, seeds, epochs, matched=None):
    Xtr, Mtr, Ltr, mtr = load(bb, "train2"); Xva, Mva, Lva, mva = load(bb, "val"); Xte, Mte, Lte, mte = load(bb, "test")
    if matched is not None:
        idx = [i for i, m in enumerate(mte) if int(m["total_index"]) in matched]
        print(f"[{bb}] matched-ids restrict test: {len(mte)} -> {len(idx)}", flush=True)
        Xte, Mte, mte = Xte[idx], Mte[idx], [mte[i] for i in idx]
    H = Xtr.shape[3]
    cw = balanced_w([Ltr[i, :int(Mtr[i].sum())] for i in range(Xtr.shape[0])], dev)
    sa, ex, fe, vb = [], [], [], []
    order = list(range(Xtr.shape[0]))
    for s in seeds:
        torch.manual_seed(s); np.random.seed(s)
        head = GruTernary(H).to(dev); opt = torch.optim.AdamW(head.parameters(), lr=3e-4)
        best_v, bstate = -1.0, None
        for ep in range(epochs):
            head.train(); np.random.shuffle(order); t0 = time.time()
            for i in order:
                n = int(Mtr[i].sum())
                if n == 0: continue
                x = torch.from_numpy(Xtr[i, :n, L, :].astype(np.float32)).to(dev).unsqueeze(0)
                sm = torch.ones(1, n, dtype=torch.long, device=dev)
                logits = head(x, sm)
                targ = torch.from_numpy(Ltr[i, :n].astype(np.int64)).to(dev).unsqueeze(0)
                loss = F.cross_entropy(logits.permute(0, 2, 1), targ, weight=cw, ignore_index=-100)
                opt.zero_grad(); loss.backward(); opt.step()
            vm = eval_stepacc(head, Xva, Mva, mva, L, dev)
            if vm["step_micro_acc"] > best_v:
                best_v = vm["step_micro_acc"]; bstate = {k: v.detach().clone() for k, v in head.state_dict().items()}
            print(f"   [s{s}] ep{ep} val_StepAcc={vm['step_micro_acc']*100:.2f} ({time.time()-t0:.0f}s)", flush=True)
        head.load_state_dict(bstate)
        tm = eval_stepacc(head, Xte, Mte, mte, L, dev)
        sa.append(tm["step_micro_acc"]*100); ex.append(tm["step_exact_acc"]*100); fe.append(tm["first_neg1_idx_acc"]*100); vb.append(best_v*100)
        print(f"[{bb} s{s}] TEST StepAcc={sa[-1]:.2f} exact={ex[-1]:.2f} firsterr={fe[-1]:.2f} (val {best_v*100:.2f})", flush=True)
    return sa, ex, fe, vb


def main():
    global FEAT
    ap = argparse.ArgumentParser(); ap.add_argument("--bb", required=True); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--feat", default="sft_apb"); ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--fixed-layer", type=int, default=-1)
    ap.add_argument("--matched-ids", default="", help="path to json list of total_index to RESTRICT test (matched-294)")
    a = ap.parse_args(); torch.set_num_threads(8); dev = a.device; FEAT = a.feat
    matched = set(json.load(open(a.matched_ids))) if a.matched_ids else None
    seeds = [int(x) for x in a.seeds.split(",")]
    Xtr, Mtr, Ltr, mtr = load(a.bb, "train2"); Xva, Mva, Lva, mva = load(a.bb, "val")
    nL = Xtr.shape[2]; H = Xtr.shape[3]
    if a.fixed_layer >= 0:
        L, val_sacc = a.fixed_layer, None
        print(f"[{a.bb}] ({FEAT}) FIXED layer L={L}/{nL-1}", flush=True)
    else:
        L, val_sacc = linear_layer_sweep(Xtr, Mtr, Ltr, Xva, Mva, mva, nL, H, dev)
        print(f"[{a.bb}] ({FEAT}) linear sweep best layer L={L}/{nL-1} (val StepAcc={val_sacc})", flush=True)
    del Xtr, Mtr, Ltr, Xva, Mva
    sa, ex, fe, vb = train_gru(a.bb, L, dev, seeds, a.epochs, matched=matched)
    res = {"bb": a.bb, "feat": FEAT, "method": "(3) SFT-then-ATP on APB (bidir GRU ternary on traj-SFT'd backbone)",
           "best_layer": L, "n_layers": nL, "linear_val_stepacc": val_sacc, "epochs": a.epochs, "seeds": seeds,
           "test_stepacc_mean": round(float(np.mean(sa)), 2), "test_stepacc_std": round(float(np.std(sa)), 2),
           "test_stepacc_seeds": [round(x, 2) for x in sa],
           "test_exact_mean": round(float(np.mean(ex)), 2), "test_firsterr_mean": round(float(np.mean(fe)), 2),
           "val_best_seeds": [round(x, 2) for x in vb]}
    os.makedirs("results", exist_ok=True)
    json.dump(res, open(f"results/r6_sft_probe_apb_{a.bb}_full.json", "w"), indent=2)
    print(f"[{a.bb}] DONE SFT-then-ATP-APB StepAcc={res['test_stepacc_mean']}±{res['test_stepacc_std']} @L{L}", flush=True)


if __name__ == "__main__":
    main()
