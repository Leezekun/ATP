"""sft_probe.py — §5: train ATP on the FROZEN SFT-prefix backbone's hidden states.
Linear layer sweep (val-select) on features/{bb}_sft_ps -> best layer L_sft; then train causal GRU at L_sft (3-seed,
val-select, BIO, first-B). Report AF online Exact-F1 vs base-ATP (~70-72) & SFT generation (79-86).
out: results/r6_sft_probe_{bb}.json
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
sys.path.insert(0, "src"); sys.path.insert(0, ".")
from probing.train import GRUBackbone
from src.eval.af_metrics_official import aggregate as agg_af
O, B, I = 0, 1, 2
BASE_ATP = {"qwen3-8b": 70.99, "qwen2.5-7b": 70.34, "llama3.2-3b": 71.78}
SFT_GEN = {"qwen3-8b": 78.88, "qwen2.5-7b": 85.62, "llama3.2-3b": 83.97}


FEAT = "sft_ps"   # feature dir suffix; overridden by --feat (e.g. sel for base-ATP-GRU)


def load(bb, split):
    z = np.load(f"features/{bb}_{FEAT}/{split}.npz", allow_pickle=True)
    m = z["metas"]; ml = json.loads(str(m)) if m.shape == () else list(m)
    return z["step_hs"], z["step_mask"], ml   # step_hs [N,80,L+1,H]


def bio(gt, n):
    t = np.full(n, O, np.int64)
    if 0 <= gt < n: t[gt] = B; t[gt + 1:] = I
    return t


def firstB_f1(cls_per_traj, ml):
    recs = []
    for i, meta in enumerate(ml):
        c = cls_per_traj[i]; h = np.where(c == B)[0]
        recs.append({"id": meta["id"], "gt_step": int(meta["gt_step"]), "pred_step": int(h[0]) if len(h) else -1})
    a = agg_af(recs); return a["exact_f1"], a["far"]


def linear_layer_sweep(bb, dev):
    Xtr, Mtr, mtr = load(bb, "af.train2"); Xva, Mva, mva = load(bb, "af.val")
    nL = Xtr.shape[2]; H = Xtr.shape[3]
    # pack train valid steps once per layer; val kept per-traj
    def packtr(L):
        xs, ys = [], []
        for i, meta in enumerate(mtr):
            n = int(Mtr[i].sum())
            if n: xs.append(Xtr[i, :n, L, :].astype(np.float32)); ys.append(bio(int(meta["gt_step"]), n))
        return torch.tensor(np.concatenate(xs), device=dev), torch.tensor(np.concatenate(ys), device=dev)
    best = (-1, None)
    for L in range(nL):
        xtr, ytr = packtr(L)
        torch.manual_seed(0); clf = nn.Linear(H, 3).to(dev); opt = torch.optim.AdamW(clf.parameters(), lr=1e-2)
        for _ in range(150):
            opt.zero_grad(); F.cross_entropy(clf(xtr), ytr).backward(); opt.step()
        clf.eval()
        with torch.no_grad():
            cls = []
            for i in range(len(mva)):
                n = int(Mva[i].sum())
                xv = torch.tensor(Xva[i, :n, L, :].astype(np.float32), device=dev)
                cls.append(clf(xv).argmax(-1).cpu().numpy())
            vf1, _ = firstB_f1(cls, mva)
        if vf1 > best[0]: best = (vf1, L)
        del xtr, ytr
    return best[1], round(best[0], 2), nL, H


class DS(Dataset):
    def __init__(s, X, M, ml, L): s.X, s.M, s.ml, s.L = X, M, ml, L
    def __len__(s): return len(s.ml)
    def __getitem__(s, i):
        return (torch.tensor(s.X[i, :, s.L, :].astype(np.float32)), torch.tensor(s.M[i].astype(np.int64)),
                int(s.ml[i]["gt_step"]), s.ml[i]["id"])


def collate(b):
    return (torch.stack([x[0] for x in b]), torch.stack([x[1] for x in b]),
            [x[2] for x in b], [x[3] for x in b])


class GruHead(nn.Module):
    def __init__(s, H):
        super().__init__(); s.bb = GRUBackbone(n_layers=1, hidden=H, proj=128, layer_start=0, causal=True)
        s.emit = nn.Linear(s.bb.out_dim, 3)
    def forward(s, x, sm): return s.emit(s.bb(x.unsqueeze(2), sm))


def bio_targets_batch(gts, sm):
    Bn, S = sm.shape; t = torch.full((Bn, S), -100, dtype=torch.long, device=sm.device)
    for b in range(Bn):
        v = int(sm[b].sum()); k = gts[b]
        if v == 0: continue
        t[b, :v] = O
        if 0 <= k < v: t[b, k] = B; t[b, k + 1:v] = I
    return t


@torch.no_grad()
def eval_gru(head, ds, dev):
    cls_all, ml = [], ds.ml
    for x, sm, gts, ids in DataLoader(ds, batch_size=128, shuffle=False, collate_fn=collate):
        tag = head(x.to(dev), sm.to(dev)).argmax(-1).cpu().numpy()
        for i in range(len(ids)): cls_all.append(tag[i])
    return firstB_f1(cls_all, ml)


@torch.no_grad()
def eval_gru_full(head, ds, dev):
    cls_all, ml = [], ds.ml
    for x, sm, gts, ids in DataLoader(ds, batch_size=128, shuffle=False, collate_fn=collate):
        tag = head(x.to(dev), sm.to(dev)).argmax(-1).cpu().numpy()
        for i in range(len(ids)): cls_all.append(tag[i])
    recs = []
    for i, meta in enumerate(ml):
        c = cls_all[i]; h = np.where(c == B)[0]
        recs.append({"id": meta["id"], "gt_step": int(meta["gt_step"]), "pred_step": int(h[0]) if len(h) else -1})
    return agg_af(recs), recs


def train_gru(bb, L, dev, seeds=(0, 1, 2), epochs=40):
    Xtr, Mtr, mtr = load(bb, "af.train2"); Xva, Mva, mva = load(bb, "af.val"); Xte, Mte, mte = load(bb, "af.test")
    H = Xtr.shape[3]
    tr = DS(Xtr, Mtr, mtr, L); va = DS(Xva, Mva, mva, L); te = DS(Xte, Mte, mte, L)
    f1s, fars, precs, recls, asss, preds_seeds = [], [], [], [], [], []
    for s in seeds:
        torch.manual_seed(s); np.random.seed(s)
        head = GruHead(H).to(dev); opt = torch.optim.AdamW(head.parameters(), lr=3e-4)
        loader = DataLoader(tr, batch_size=8, shuffle=True, collate_fn=collate)
        best, bstate = -1, None
        for ep in range(epochs):
            head.train()
            for x, sm, gts, ids in loader:
                sm = sm.to(dev); logits = head(x.to(dev), sm)
                loss = F.cross_entropy(logits.permute(0, 2, 1), bio_targets_batch(gts, sm), ignore_index=-100)
                opt.zero_grad(); loss.backward(); opt.step()
            head.eval(); vf1, _ = eval_gru(head, va, dev)
            if vf1 > best: best = vf1; bstate = {k: v.detach().clone() for k, v in head.state_dict().items()}
        head.load_state_dict(bstate); head.eval()
        full, recs = eval_gru_full(head, te, dev)
        f1s.append(full["exact_f1"]); fars.append(full["far"])
        precs.append(full["precision_step"]); recls.append(full["recall_step"]); asss.append(full["ass_mean"])
        preds_seeds.append(recs)
    return f1s, fars, precs, recls, asss, preds_seeds


def main():
    global FEAT
    ap = argparse.ArgumentParser(); ap.add_argument("--bb", required=True); ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--feat", default="sft_ps"); ap.add_argument("--tag", default="sft_probe")
    a = ap.parse_args(); torch.set_num_threads(8); dev = a.device; FEAT = a.feat
    L, val_f1, nL, H = linear_layer_sweep(a.bb, dev)
    print(f"[{a.bb}] ({FEAT}) linear sweep best layer L={L}/{nL-1} (val Exact-F1={val_f1})", flush=True)
    f1s, fars, precs, recls, asss, preds_seeds = train_gru(a.bb, L, dev)
    ass_valid = [x for x in asss if x is not None]
    res = {"bb": a.bb, "feat": FEAT, "best_layer": L, "n_layers": nL, "linear_val_f1": val_f1,
           "gru_test_f1_mean": round(float(np.mean(f1s)), 2), "gru_test_f1_std": round(float(np.std(f1s)), 2),
           "gru_test_f1_seeds": [round(x, 2) for x in f1s], "gru_test_far_mean": round(float(np.mean(fars)), 2),
           "gru_test_precision_mean": round(float(np.mean(precs)), 2), "gru_test_precision_seeds": [round(x, 2) for x in precs],
           "gru_test_recall_mean": round(float(np.mean(recls)), 2), "gru_test_recall_seeds": [round(x, 2) for x in recls],
           "gru_test_ass_mean": round(float(np.mean(ass_valid)), 2) if ass_valid else None, "gru_test_ass_seeds": asss,
           "base_atp_f1": BASE_ATP[a.bb], "sft_gen_f1": SFT_GEN[a.bb]}
    os.makedirs("results", exist_ok=True)
    json.dump(res, open(f"results/r6_{a.tag}_{a.bb}_full.json", "w"), indent=2)
    json.dump(preds_seeds, open(f"results/r6_{a.tag}_{a.bb}_preds.json", "w"))
    print(f"[{a.bb}] ({FEAT}) GRU@L{L} F1={res['gru_test_f1_mean']}±{res['gru_test_f1_std']} P={res['gru_test_precision_mean']} R={res['gru_test_recall_mean']} ASS={res['gru_test_ass_mean']} FAR={res['gru_test_far_mean']}", flush=True)


if __name__ == "__main__":
    main()
