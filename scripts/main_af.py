"""main_af.py — Setting A (AF) leakage-free MAIN rerun, multi-seed.
Locked config (from AXIS_LOCK): single-layer, PTxHead, BIO-3w, causal.
Per seed: train on af.train2, SELECT epoch on af.val (Exact-F1), report af.test at val-best epoch.
Outputs per-seed + mean±std. Never selects on test.
"""
from __future__ import annotations
import argparse, json, sys, time
import numpy as np, torch
from torch.utils.data import DataLoader
sys.path.insert(0, "src")
from probing.train_prev import HSDataset, collate
from probing.train import FailureProbeHead, failure_probe_loss, _failure_probe_predict
sys.path.insert(0, ".")
from src.eval.af_metrics_official import aggregate as agg_af

CFG = dict(arch="ptxhead", label_scheme="bio_3w", layer_start=0, n_layers=1, causal=True, proj=128, lr=3e-4)


def run_seed(seed, train_ds, val_ds, test_ds, device, epochs, hidden, bs=8):
    torch.manual_seed(seed); np.random.seed(seed)
    m = FailureProbeHead(arch=CFG["arch"], label_scheme=CFG["label_scheme"], n_layers=CFG["n_layers"], hidden=hidden,
               proj=CFG["proj"], n_heads=4, n_tx_layers=4, layer_start=CFG["layer_start"], causal=CFG["causal"]).to(device)
    nparam = sum(p.numel() for p in m.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(m.parameters(), lr=CFG["lr"])
    g = torch.Generator(); g.manual_seed(seed)
    loader = DataLoader(train_ds, batch_size=bs, shuffle=True, collate_fn=collate, generator=g)
    hist = []
    for ep in range(epochs):
        m.train()
        for b in loader:
            out = m(b["step_hs"].to(device), b["step_mask"].to(device))
            loss = failure_probe_loss(out, b["step_mask"].to(device), b["gt_step"].to(device), label_scheme=CFG["label_scheme"])
            opt.zero_grad(); loss.backward(); opt.step()
        vf = agg_af(_failure_probe_predict(m, val_ds, device))["exact_f1"]
        tf = agg_af(_failure_probe_predict(m, test_ds, device))["exact_f1"]
        hist.append({"epoch": ep + 1, "val_f1": round(vf, 2), "test_f1": round(tf, 2)})
    best = max(hist, key=lambda h: h["val_f1"])
    return {"seed": seed, "params": nparam, "val_best_epoch": best["epoch"],
            "val_f1": best["val_f1"], "test_f1": best["test_f1"], "history": hist}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True); ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--tag", default="backbone")
    ap.add_argument("--arch", default=None, help="override CFG arch (e.g. linear)")
    ap.add_argument("--batch-size", type=int, default=8); ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.arch:
        CFG["arch"] = args.arch
    print(f"[main-af:{args.tag}] loading datasets once...", flush=True)
    train_ds = HSDataset(args.train); val_ds = HSDataset([args.val]); test_ds = HSDataset([args.test])
    hidden = int(train_ds.step_hs.shape[3])
    print(f"[main-af:{args.tag}] hidden={hidden} train={len(train_ds.metas)} val={len(val_ds.metas)} test={len(test_ds.metas)}", flush=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    runs = []
    for s in seeds:
        t0 = time.time(); r = run_seed(s, train_ds, val_ds, test_ds, args.device, args.epochs, hidden, bs=args.batch_size)
        r["sec"] = round(time.time() - t0); runs.append(r)
        print(f"[main-af:{args.tag}] seed{s} val={r['val_f1']:.2f}(ep{r['val_best_epoch']}) test={r['test_f1']:.2f} {r['sec']}s", flush=True)
        json.dump({"tag": args.tag, "cfg": CFG, "runs": runs}, open(args.out, "w"), indent=2)
    vt = np.array([r["test_f1"] for r in runs]); vv = np.array([r["val_f1"] for r in runs])
    summ = {"test_mean": round(float(vt.mean()), 2), "test_std": round(float(vt.std(ddof=0)), 2),
            "val_mean": round(float(vv.mean()), 2), "val_std": round(float(vv.std(ddof=0)), 2),
            "params": runs[0]["params"]}
    print(f"[main-af:{args.tag}] SUMMARY test={summ['test_mean']}±{summ['test_std']} val={summ['val_mean']}±{summ['val_std']} params={summ['params']:,}", flush=True)
    json.dump({"tag": args.tag, "cfg": CFG, "summary": summ, "runs": runs}, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
