"""atp_std.py — recover per-seed std for ALL ATP metrics (table 1), faithfully reproducing
the headline reads.
  AF : linear (logreg) BIO-3 causal probe on features/{bb}_sel, val-epoch select on Exact-F1,
       3 seeds -> per-seed {exact_f1, precision, recall, ass, far}. (== af_full_metrics.py)
  APB: linear ternary probe at each backbone's APB val-best layer on features/{bb}_apb, val-epoch
       select on StepAcc, 3 seeds -> per-seed {stepacc, firsterr}. (== r1_apb_layersweep headline read)
out: results/atp_std_<bb>.json   (mean must reproduce table: AF 72.01/70.59/70.50, APB 75.63/73.83/75.98)
"""
from __future__ import annotations
import argparse, json, sys, importlib.util
import numpy as np, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
sys.path.insert(0, "src")
sys.path.insert(0, ".")
from probing.train_prev import HSDataset, collate
from probing.train import FailureProbeHead, failure_probe_loss, _failure_probe_predict
from src.eval.af_metrics_official import aggregate as agg_af

torch.set_num_threads(6)

# ---- AF: exact copy of af_full_metrics.run, but keep the per-seed dicts ----
def af_run(bb, device, epochs=8, seeds=(0, 1, 2)):
    d = f"features/{bb}_sel"
    tr = HSDataset([f"{d}/af.train2.npz"]); va = HSDataset([f"{d}/af.val.npz"]); te = HSDataset([f"{d}/af.test.npz"])
    hidden = int(tr.step_hs.shape[3]); accum = []
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        m = FailureProbeHead(arch="logreg", label_scheme="bio_3w", n_layers=1, hidden=hidden, proj=128,
                   n_heads=4, n_tx_layers=4, layer_start=0, causal=True).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
        g = torch.Generator(); g.manual_seed(sd)
        loader = DataLoader(tr, batch_size=8, shuffle=True, collate_fn=collate, generator=g)
        best_vf, best = -1, None
        for ep in range(epochs):
            m.train()
            for b in loader:
                out = m(b["step_hs"].to(device), b["step_mask"].to(device))
                loss = failure_probe_loss(out, b["step_mask"].to(device), b["gt_step"].to(device), label_scheme="bio_3w")
                opt.zero_grad(); loss.backward(); opt.step()
            vf = agg_af(_failure_probe_predict(m, va, device, batch_size=256))["exact_f1"]
            if vf > best_vf:
                best_vf = vf; best = agg_af(_failure_probe_predict(m, te, device, batch_size=256))
        accum.append(best)
    keys = {"exact_f1": "exact_f1", "precision": "precision_step", "recall": "recall_step",
            "ass": "ass_mean", "far": "far"}
    res = {}
    for disp, k in keys.items():
        ps = [a[k] for a in accum if a.get(k) is not None]
        res[disp] = {"mean": round(float(np.mean(ps)), 2), "std": round(float(np.std(ps)), 2),
                     "per_seed": [round(x, 2) for x in ps]}
    return res

# ---- APB: reuse main_apb_alllayer machinery, logreg at the val-best layer ----
spec = importlib.util.spec_from_file_location("apbmod", "scripts/main_apb_alllayer.py")
apb = importlib.util.module_from_spec(spec); spec.loader.exec_module(apb)
VAL_BEST = {"qwen3-8b": 36, "qwen2.5-7b": 28, "llama3.2-3b": 26}
SPLITKEY = {"qwen3-8b": "q3", "qwen2.5-7b": "q25", "llama3.2-3b": "llama"}

def apb_run(bb, device, epochs=10, seeds=(0, 1, 2)):
    L = VAL_BEST[bb]
    hs, mask, metas = apb.load_full([f"features/{bb}_apb/apb.train.shard0.npz",
                                     f"features/{bb}_apb/apb.train.shard1.npz"])
    sp = json.load(open(f"data/splits/apb_split_store_{SPLITKEY[bb]}.json"))
    keyf = lambda m: f"{m['dataset']}::{m['total_index']}"; vk = set(sp["val_keys"])
    ti = [i for i, m in enumerate(metas) if keyf(m) not in vk]
    vi = [i for i, m in enumerate(metas) if keyf(m) in vk]
    train_ds = apb.APBFull(hs, mask, metas, ti); val_ds = apb.APBFull(hs, mask, metas, vi)
    ht, mt, met = apb.load_full([f"features/{bb}_apb/apb.test.npz"])
    test_ds = apb.APBFull(ht, mt, met, list(range(len(met))))
    hidden = int(hs.shape[3]); cw = apb.cw_balanced(train_ds.cls, device)
    sa, fe = [], []
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        m = apb.LinearTernary(hidden=hidden, n_layers=1, layer_start=L).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
        g = torch.Generator(); g.manual_seed(sd)
        loader = DataLoader(train_ds, batch_size=8, shuffle=True, collate_fn=apb.collate, generator=g, num_workers=0)
        best_v, best = -1, None
        for ep in range(epochs):
            m.train()
            for b in loader:
                sh = b["step_hs"].to(device).float(); torch.nan_to_num_(sh, nan=0.0, posinf=6.5e4, neginf=-6.5e4)
                logits = m(sh, b["step_mask"].to(device))
                loss = F.cross_entropy(logits.reshape(-1, 3), b["cls"].reshape(-1).to(device), weight=cw, ignore_index=-100)
                opt.zero_grad(); loss.backward(); opt.step()
            vm = apb.evaluate(m, val_ds, device)
            if vm["step_micro_acc"] > best_v:
                best_v = vm["step_micro_acc"]; best = apb.evaluate(m, test_ds, device)
        sa.append(best["step_micro_acc"] * 100); fe.append(best["first_neg1_idx_acc"] * 100)
    return {"stepacc": {"mean": round(float(np.mean(sa)), 2), "std": round(float(np.std(sa)), 2),
                        "per_seed": [round(x, 2) for x in sa]},
            "firsterr": {"mean": round(float(np.mean(fe)), 2), "std": round(float(np.std(fe)), 2),
                         "per_seed": [round(x, 2) for x in fe]}}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bb", required=True, choices=list(VAL_BEST))
    ap.add_argument("--device", default="cuda:5")
    ap.add_argument("--which", default="both", choices=["af", "apb", "both"])
    a = ap.parse_args()
    out = {"bb": a.bb}
    if a.which in ("af", "both"):
        out["af"] = af_run(a.bb, a.device)
        print(f"[{a.bb}] AF  F1={out['af']['exact_f1']['mean']}±{out['af']['exact_f1']['std']} "
              f"P={out['af']['precision']['mean']}±{out['af']['precision']['std']} "
              f"R={out['af']['recall']['mean']}±{out['af']['recall']['std']} "
              f"ASS={out['af']['ass']['mean']}±{out['af']['ass']['std']} "
              f"FAR={out['af']['far']['mean']}±{out['af']['far']['std']}", flush=True)
    if a.which in ("apb", "both"):
        out["apb"] = apb_run(a.bb, a.device)
        print(f"[{a.bb}] APB StepAcc={out['apb']['stepacc']['mean']}±{out['apb']['stepacc']['std']} "
              f"FirstErr={out['apb']['firsterr']['mean']}±{out['apb']['firsterr']['std']}", flush=True)
    json.dump(out, open(f"results/atp_std_{a.bb}.json", "w"), indent=2)
    print(f"wrote results/atp_std_{a.bb}.json", flush=True)
