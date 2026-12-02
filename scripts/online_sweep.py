"""online_sweep.py — step-level threshold sweep for AF, three ATP readouts:
  linear     : causal, simplest headline read
  gru_causal : causal uni-GRU  -> ONLINE-deployable (step t uses only <=t); the fairly-comparable online curve
  gru_bidir  : bidirectional GRU -> OFFLINE upper bound (peeks at full trajectory) = ATP representational CEILING

Two views:
  (1) step-level ROC: per-step P(fail)_t thresholded -> TPR vs FPR (AUROC/AUPRC). Cross-method comparable; shows the
      ATP ceiling (gru_bidir) vs online-deployable (gru_causal) vs linear.
  (2) online first-alarm sweep (causal readouts only; bidir is NOT online-valid): alarm=first t with P(fail)_t>=tau;
      FAR(safe) vs Recall / FirstErr-within1(unsafe).
Also renders trajectory-selective AF Exact-F1 + APB post-hoc-triage StepAcc from r6_selective_task.json.
out: results/r6_online_sweep.json ; figs in results/figs/
"""
from __future__ import annotations
import json, os, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "src"); sys.path.insert(0, ".")
from probing.train_prev import HSDataset, collate
from probing.train import GRUBackbone
from src.eval.af_metrics_official import aggregate as agg_af

O, B, I = 0, 1, 2
FIGDIR = "results/figs"; os.makedirs(FIGDIR, exist_ok=True)
BBS = ["qwen3-8b", "qwen2.5-7b", "llama3.2-3b"]


def bio_targets(gt_step, sm):
    Bn, S = sm.shape; t = torch.full((Bn, S), -100, dtype=torch.long, device=sm.device)
    for b in range(Bn):
        v = int(sm[b].sum()); k = int(gt_step[b])
        if v == 0: continue
        t[b, :v] = O
        if 0 <= k < v: t[b, k] = B; t[b, k + 1:v] = I
    return t


class GruHead(nn.Module):
    def __init__(self, H, causal=True):
        super().__init__(); self.bb = GRUBackbone(n_layers=1, hidden=H, proj=128, layer_start=0, causal=causal)
        self.emit = nn.Linear(self.bb.out_dim, 3)
    def forward(self, x, sm): return self.emit(self.bb(x.unsqueeze(2), sm))


class LinHead(nn.Module):
    def __init__(self, H, **kw): super().__init__(); self.emit = nn.Linear(H, 3)
    def forward(self, x, sm): return self.emit(x)


def get_h(batch, device): return batch["step_hs"][:, :, 0, :].float().to(device)


@torch.no_grad()
def eval_f1(head, ds, device):
    recs = []
    for b in DataLoader(ds, batch_size=256, shuffle=False, collate_fn=collate):
        sm = b["step_mask"].to(device); tag = head(get_h(b, device), sm).argmax(-1)
        for i in range(len(b["id"])):
            v = int(sm[i].sum()); ks = (tag[i, :v] == B).nonzero()
            recs.append({"id": b["id"][i], "gt_step": int(b["gt_step"][i]), "pred_step": int(ks[0]) if len(ks) else -1})
    return agg_af(recs)["exact_f1"]


def train_head(kind, bb, device, epochs=40, seed=0):
    d = f"features/{bb}_sel"
    tr = HSDataset([f"{d}/af.train2.npz"]); va = HSDataset([f"{d}/af.val.npz"]); H = int(tr.step_hs.shape[3])
    torch.manual_seed(seed); np.random.seed(seed)
    head = (LinHead(H) if kind == "linear" else GruHead(H, causal=(kind == "gru_causal"))).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4)
    loader = DataLoader(tr, batch_size=8, shuffle=True, collate_fn=collate)
    best, bs = -1, None
    for ep in range(epochs):
        head.train()
        for b in loader:
            sm = b["step_mask"].to(device); logits = head(get_h(b, device), sm)
            loss = F.cross_entropy(logits.permute(0, 2, 1), bio_targets(b["gt_step"], sm), ignore_index=-100)
            opt.zero_grad(); loss.backward(); opt.step()
        f = eval_f1(head, va, device)
        if f > best: best = f; bs = {k: v.detach().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(bs); head.eval(); return head, H, round(best, 2)


@torch.no_grad()
def per_step_scores(head, bb, device, split="af.test"):
    """Return (id, pB[onset prob], pfail[B+I], cls[argmax], gt) per trajectory."""
    te = HSDataset([f"features/{bb}_sel/{split}.npz"]); out = []
    for b in DataLoader(te, batch_size=128, shuffle=False, collate_fn=collate):
        sm = b["step_mask"].to(device); logit = head(get_h(b, device), sm); p = F.softmax(logit, -1)
        pB = p[:, :, B].cpu().numpy(); pf = (p[:, :, B] + p[:, :, I]).cpu().numpy(); cls = logit.argmax(-1).cpu().numpy()
        for i in range(len(b["id"])):
            n = int(sm[i].sum()); out.append((b["id"][i], pB[i, :n], pf[i, :n], cls[i, :n], int(b["gt_step"][i])))
    return out


def firstB_argmax_f1(scored):
    """Threshold-free causal decoder: pred_step = first t with argmax-class==B (else -1). The natural operating point."""
    recs = []
    for sid, pB, pf, cls, gt in scored:
        h = np.where(cls == B)[0]
        recs.append({"id": sid, "gt_step": gt, "pred_step": int(h[0]) if len(h) else -1})
    a = agg_af(recs); return round(a["exact_f1"], 2), round(a["far"], 2)


def exactf1_sweep(scored, taus):
    """Onset-alarm sweep: pred_step = first t with P(B)_t>=tau (else -1) -> agg_af Exact-F1 + FAR."""
    f1s, fars = [], []
    for tau in taus:
        recs = []
        for sid, pB, pf, cls, gt in scored:
            h = np.where(pB >= tau)[0]
            recs.append({"id": sid, "gt_step": gt, "pred_step": int(h[0]) if len(h) else -1})
        a = agg_af(recs); f1s.append(a["exact_f1"]); fars.append(a["far"])
    return {"tau": [float(t) for t in taus], "exact_f1": f1s, "far": fars}


def step_roc(scored):
    """Pooled per-step (P(fail),y) -> fpr,tpr,prec arrays + AUROC,AUPRC,prevalence."""
    ps, ys = [], []
    for sid, pB, pf, cls, gt in scored:
        n = len(pf); y = np.zeros(n)
        if gt >= 0: y[gt:] = 1
        ps.append(pf); ys.append(y)
    p = np.concatenate(ps); y = np.concatenate(ys)
    o = np.argsort(-p); y = y[o]; P = y.sum(); N = len(y) - P
    tp = np.cumsum(y); fp = np.cumsum(1 - y)
    tpr = tp / max(P, 1); fpr = fp / max(N, 1); prec = tp / np.maximum(tp + fp, 1)
    auroc = round(100 * float(np.trapz(tpr, fpr)), 2); auprc = round(100 * float(np.trapz(prec, tpr)), 2)
    return {"fpr": fpr, "tpr": tpr, "prec": prec, "auroc": auroc, "auprc": auprc, "prev": round(100 * P / len(y), 2)}


def online_first_alarm(scored, taus):
    uns = [(pf, gt) for sid, pf, gt in scored if gt >= 0]; saf = [pf for sid, pf, gt in scored if gt < 0]
    far, recall, fe_w1 = [], [], []
    for tau in taus:
        far.append(sum((pf >= tau).any() for pf in saf) / max(len(saf), 1))
        det = w1 = 0
        for pf, gt in uns:
            h = np.where(pf >= tau)[0]
            if len(h): det += 1; w1 += (abs(int(h[0]) - gt) <= 1)
        recall.append(det / max(len(uns), 1)); fe_w1.append(w1 / max(len(uns), 1))
    return {"tau": [float(t) for t in taus], "far": far, "recall": recall, "fe_w1": fe_w1}


def at_far(s, key, cap=0.10):
    idx = [i for i, f in enumerate(s["far"]) if f <= cap]
    return round(100 * max(s[key][i] for i in idx), 2) if idx else None


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda:1"); a = ap.parse_args()
    torch.set_num_threads(8); dev = a.device; taus = np.linspace(0, 1, 201)
    KINDS = ["linear", "gru_causal", "gru_bidir"]
    LBL = {"linear": "linear (causal)", "gru_causal": "GRU causal (online)", "gru_bidir": "GRU bidir (offline ceiling)"}
    out = {"results": {}}; sweep = {}; roc = {}
    for bb in BBS:
        sweep[bb] = {}; roc[bb] = {}; out["results"][bb] = {}
        for kind in KINDS:
            head, H, vf = train_head(kind, bb, dev)
            te_sc = per_step_scores(head, bb, dev, "af.test"); va_sc = per_step_scores(head, bb, dev, "af.val")
            fb_f1, fb_far = firstB_argmax_f1(te_sc)                   # threshold-free headline operating point
            te = exactf1_sweep(te_sc, taus); va = exactf1_sweep(va_sc, taus); sweep[bb][kind] = te
            r = step_roc(te_sc); roc[bb][kind] = r
            ti = int(np.argmax(va["exact_f1"]))                       # val-select tau* (honest, no test tuning)
            peak = float(np.max(te["exact_f1"])); peak_tau = float(taus[int(np.argmax(te["exact_f1"]))])
            out["results"][bb][kind] = {"val_bio_f1": vf, "auroc": r["auroc"],
                                         "firstB_test_exact_f1": fb_f1, "firstB_test_far": fb_far,
                                         "valsel_tau": round(float(taus[ti]), 3),
                                         "valsel_test_exact_f1": round(te["exact_f1"][ti], 2),
                                         "valsel_test_far": round(te["far"][ti], 2),
                                         "peak_test_exact_f1": round(peak, 2), "peak_tau": round(peak_tau, 3)}
        g = out["results"][bb]
        print(f"[{bb}] Exact-F1 first-B(threshold-free): linear={g['linear']['firstB_test_exact_f1']} "
              f"gru_causal(online)={g['gru_causal']['firstB_test_exact_f1']} "
              f"gru_bidir(ceiling)={g['gru_bidir']['firstB_test_exact_f1']}  || onset-sweep peak: "
              f"{g['linear']['peak_test_exact_f1']}/{g['gru_causal']['peak_test_exact_f1']}/{g['gru_bidir']['peak_test_exact_f1']}", flush=True)
        json.dump(out, open("results/r6_online_sweep.json", "w"), indent=2)

    # FIG A (headline): Exact-F1 vs threshold tau, per backbone, 3 readouts; mark val-selected tau*
    sty = {"linear": ("C0", "-"), "gru_causal": ("C1", "-"), "gru_bidir": ("C2", "--")}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for j, bb in enumerate(BBS):
        for kind in KINDS:
            s = sweep[bb][kind]; c, ls = sty[kind]; g = out["results"][bb][kind]
            ax[j].plot(s["tau"], s["exact_f1"], color=c, ls=ls,
                       label=f"{LBL[kind]}  firstB={g['firstB_test_exact_f1']} peak={g['peak_test_exact_f1']}")
            ax[j].axhline(g["firstB_test_exact_f1"], color=c, ls=":", alpha=0.4)
        ax[j].set_title(f"AF online Exact-F1 vs threshold — {bb}"); ax[j].set_xlabel("onset alarm threshold τ on P(B)")
        ax[j].set_ylabel("Exact-F1"); ax[j].set_xlim(0, 1); ax[j].grid(alpha=0.3); ax[j].legend(fontsize=7, loc="lower center")
    fig.tight_layout(); fig.savefig(f"{FIGDIR}/af_exactf1_sweep.png", dpi=130); plt.close(fig)

    # FIG A2: Exact-F1 vs FAR (operating tradeoff in the paper metric)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for j, bb in enumerate(BBS):
        for kind in KINDS:
            s = sweep[bb][kind]; c, ls = sty[kind]
            ax[j].plot(s["far"], s["exact_f1"], color=c, ls=ls, label=LBL[kind])
        ax[j].set_title(f"AF Exact-F1 vs FAR — {bb}"); ax[j].set_xlabel("False Alarm Rate"); ax[j].set_ylabel("Exact-F1")
        ax[j].set_xlim(0, 1); ax[j].grid(alpha=0.3); ax[j].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{FIGDIR}/af_exactf1_vs_far.png", dpi=130); plt.close(fig)

    # FIG C: selective curves from r6_selective_task.json
    try:
        st = json.load(open("results/r6_selective_task.json"))["results"]; covs = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
        for bb in BBS:
            ax[0].plot([100 * c for c in covs], [st[bb]["af_selective"][str(c)]["exact_f1"] for c in covs], marker="o", label=bb)
            ax[1].plot([100 * c for c in covs], [st[bb]["apb_selective"][str(c)]["stepacc"] for c in covs], marker="o", label=bb)
        ax[0].set_title("AF trajectory-selective (NOT cross-method-comparable)"); ax[0].set_ylabel("Exact-F1")
        ax[1].set_title("APB post-hoc selective triage"); ax[1].set_ylabel("StepAcc")
        for k in (0, 1):
            ax[k].set_xlabel("Coverage %"); ax[k].invert_xaxis(); ax[k].grid(alpha=0.3); ax[k].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(f"{FIGDIR}/selective_curves.png", dpi=130); plt.close(fig)
    except Exception as e:
        print(f"[warn] selective fig skipped: {e}", flush=True)
    print(f"wrote results/r6_online_sweep.json + figs in {FIGDIR}/", flush=True)


if __name__ == "__main__":
    main()
