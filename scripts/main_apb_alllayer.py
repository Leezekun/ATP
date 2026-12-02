"""main_apb_alllayer.py — Setting B (APB) all-layer-concat ternary, threshold-free StepAcc, multi-seed.
Loads the full _apb store (json-string metas), carves train2/val by the SAME stratified split as the
single-layer run (matched via dataset::total_index keys in apb_split_store_*.json), uses ALL layers.
float16 in RAM, workers=0 (no /dev/shm), nan_to_num + upcast on GPU. Select epoch on APB-val by StepAcc; test once.
"""
from __future__ import annotations
import argparse, json, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
sys.path.insert(0, "src")
from probing.heads import PTxBackbone
from probing.layer_weighted import LayerWeightedHead   # softmax/sparsemax layer-combination
sys.path.insert(0, ".")
from src.eval.apb_metrics_official import aggregate as agg_apb

LABEL_TO_CLASS = {-1: 0, 0: 1, 1: 2}
CLASS_TO_LABEL = {0: -1, 1: 0, 2: 1}
ARCH = "ptx"   # set from --arch in main; "linear" = clean per-step linear probe on all-layer concat


def load_full(paths):
    hs, mask, metas = [], [], []
    for p in paths:
        d = np.load(p, allow_pickle=True)
        hs.append(d["step_hs"]); mask.append(d["step_mask"])
        m = d["metas"]; ml = json.loads(str(m)) if m.shape == () else m.tolist()
        metas += ml
    hs = np.concatenate(hs, 0) if len(hs) > 1 else hs[0]
    mask = np.concatenate(mask, 0) if len(mask) > 1 else mask[0]
    return hs, mask, metas


class APBFull(Dataset):
    """All-layer; rows selected by index list. Returns float16 (GPU upcasts)."""
    def __init__(self, hs, mask, metas, idx):
        self.hs = hs; self.mask = mask; self.metas = [metas[i] for i in idx]; self.sel = idx
        S = mask.shape[1]
        self.cls = np.full((len(idx), S), -100, dtype=np.int64)
        for j, i in enumerate(idx):
            m = metas[i]; ai = m["assistant_indices"]; sl = m["step_labels"]
            for k, a in enumerate(ai):
                if k >= S:
                    break
                self.cls[j, k] = LABEL_TO_CLASS[int(sl[str(a)])]

    def __len__(self):
        return len(self.sel)

    def __getitem__(self, j):
        i = self.sel[j]
        return {"step_hs": torch.from_numpy(self.hs[i]), "step_mask": torch.from_numpy(self.mask[i].astype(np.int64)),
                "cls": torch.from_numpy(self.cls[j]), "meta": self.metas[j]}


def collate(b):
    return {"step_hs": torch.stack([x["step_hs"] for x in b]),
            "step_mask": torch.stack([x["step_mask"] for x in b]),
            "cls": torch.stack([x["cls"] for x in b]), "meta": [x["meta"] for x in b]}


class PTxTernary(nn.Module):
    def __init__(self, hidden, n_layers, proj=128, n_heads=4, n_tx=4, layer_start=1, causal=False):
        super().__init__()
        self.backbone = PTxBackbone(n_layers=n_layers, hidden=hidden, proj=proj, n_heads=n_heads,
                                    n_tx_layers=n_tx, layer_start=layer_start, causal=causal)
        self.head = nn.Linear(self.backbone.out_dim, 3)

    def forward(self, step_hs, step_mask):
        return self.head(self.backbone(step_hs, step_mask))


class LinearTernary(nn.Module):
    """Per-step LINEAR probe on the all-layer concat (no transformer, no cross-step) — the clean traditional probe."""
    def __init__(self, hidden, n_layers, layer_start=1, **kw):
        super().__init__()
        self.n_layers = n_layers; self.layer_start = layer_start
        self.head = nn.Linear(n_layers * hidden, 3)

    def forward(self, step_hs, step_mask):
        x = step_hs[:, :, self.layer_start:self.layer_start + self.n_layers, :]   # [B,S,n_layers,H]
        return self.head(x.flatten(2, 3))


def cw_balanced(cls, device):
    flat = cls[cls != -100]; cnt = np.bincount(flat, minlength=3).astype(np.float64)
    return torch.tensor(cnt.sum() / (3.0 * np.clip(cnt, 1, None)), dtype=torch.float32, device=device)


@torch.no_grad()
def evaluate(model, ds, device, bs=16):
    model.eval(); recs = []
    loader = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=collate, num_workers=0)
    for b in loader:
        sh = b["step_hs"].to(device).float(); torch.nan_to_num_(sh, nan=0.0, posinf=6.5e4, neginf=-6.5e4)
        pred_cls = model(sh, b["step_mask"].to(device)).argmax(-1).cpu().numpy()
        for bi, m in enumerate(b["meta"]):
            ai = m["assistant_indices"]
            pred = {str(a): CLASS_TO_LABEL[int(pred_cls[bi, k])] for k, a in enumerate(ai) if k < pred_cls.shape[1]}
            recs.append({"ref": m["step_labels"], "pred": pred})
    return agg_apb(recs)


def run_seed(seed, train_ds, val_ds, test_ds, device, epochs, n_layers, hidden, layer_start=1):
    torch.manual_seed(seed); np.random.seed(seed)
    if ARCH in ("softmax_lw", "sparsemax_lw"):
        m = LayerWeightedHead(hidden=hidden, n_layers=n_layers, n_tags=3, mode=ARCH.split("_")[0],
                              layer_start=layer_start).to(device)
    else:
        Head = LinearTernary if ARCH == "linear" else PTxTernary
        m = Head(hidden=hidden, n_layers=n_layers, proj=128, n_heads=4, n_tx=4, layer_start=layer_start, causal=False).to(device)
    nparam = sum(p.numel() for p in m.parameters() if p.requires_grad)
    cw = cw_balanced(train_ds.cls, device)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
    g = torch.Generator(); g.manual_seed(seed)
    loader = DataLoader(train_ds, batch_size=8, shuffle=True, collate_fn=collate, generator=g, num_workers=0)
    hist = []
    for ep in range(epochs):
        m.train()
        for b in loader:
            sh = b["step_hs"].to(device).float(); torch.nan_to_num_(sh, nan=0.0, posinf=6.5e4, neginf=-6.5e4)
            logits = m(sh, b["step_mask"].to(device))
            loss = F.cross_entropy(logits.reshape(-1, 3), b["cls"].reshape(-1).to(device), weight=cw, ignore_index=-100)
            opt.zero_grad(); loss.backward(); opt.step()
        vm = evaluate(m, val_ds, device); tm = evaluate(m, test_ds, device)
        hist.append({"epoch": ep + 1, "val_acc": round(vm["step_micro_acc"] * 100, 2),
                     "test_acc": round(tm["step_micro_acc"] * 100, 2),
                     "test_exact": round(tm["step_exact_acc"] * 100, 2),
                     "test_firsterr": round(tm["first_neg1_idx_acc"] * 100, 2)})
    best = max(hist, key=lambda h: h["val_acc"])
    lw = None
    if ARCH in ("softmax_lw", "sparsemax_lw"):
        with torch.no_grad():
            w = m.weights().cpu().numpy()
            lw = {"weights": [round(float(x), 4) for x in w], "n_nonzero": int((w > 1e-6).sum()),
                  "top_layers": [int(i) for i in w.argsort()[::-1][:5]]}   # layer indices into [layer_start..]
    return {"seed": seed, "params": nparam, "val_best_epoch": best["epoch"], "val_acc": best["val_acc"],
            "test_acc": best["test_acc"], "test_exact": best["test_exact"], "test_firsterr": best["test_firsterr"],
            "layer_weights": lw, "history": hist}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True, help="full _apb train shards")
    ap.add_argument("--test", nargs="+", required=True); ap.add_argument("--split", required=True, help="apb_split_store_*.json")
    ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--tag", default="bb")
    ap.add_argument("--arch", default="ptx", choices=["ptx", "linear", "softmax_lw", "sparsemax_lw"])
    ap.add_argument("--layers", default="", help="comma list of single layers to sweep (in-RAM slice). empty = all-layer concat")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)   # avoid OMP oversubscription under concurrency
    global ARCH; ARCH = args.arch
    print(f"[apb-AL:{args.tag}] arch={ARCH} loading full store...", flush=True)
    hs, mask, metas = load_full(args.train)
    key = lambda m: f"{m['dataset']}::{m['total_index']}"
    sp = json.load(open(args.split)); val_keys = set(sp["val_keys"])
    vi = [i for i, m in enumerate(metas) if key(m) in val_keys]
    ti = [i for i, m in enumerate(metas) if key(m) not in val_keys]
    train_ds = APBFull(hs, mask, metas, ti); val_ds = APBFull(hs, mask, metas, vi)
    hst, mst, mest = load_full(args.test)
    test_ds = APBFull(hst, mst, mest, list(range(len(mest))))
    n_layers = int(hs.shape[2]) - 1; hidden = int(hs.shape[3])
    print(f"[apb-AL:{args.tag}] n_layers={n_layers} hidden={hidden} train={len(ti)} val={len(vi)} test={len(mest)}", flush=True)
    seeds = [int(s) for s in args.seeds.split(",")]

    # --- single-layer sweep mode (in-RAM slice; amortizes the store load) ---
    if args.layers.strip():
        sweep_layers = [int(x) for x in args.layers.split(",")]
        res = {}
        for L in sweep_layers:
            t0 = time.time(); lruns = []
            for s in seeds:
                r = run_seed(s, train_ds, val_ds, test_ds, args.device, args.epochs, 1, hidden, layer_start=L)
                lruns.append(r)
            ta = np.array([r["test_acc"] for r in lruns]); va = np.array([r["val_acc"] for r in lruns])
            res[L] = {"test_stepacc_mean": round(float(ta.mean()), 2), "test_stepacc_std": round(float(ta.std()), 2),
                      "val_stepacc_mean": round(float(va.mean()), 2), "val_stepacc_std": round(float(va.std()), 2),
                      "test_exact_mean": round(float(np.mean([r["test_exact"] for r in lruns])), 2),
                      "test_firsterr_mean": round(float(np.mean([r["test_firsterr"] for r in lruns])), 2),
                      "sec": round(time.time() - t0)}
            print(f"[apb-AL:{args.tag}] L{L} StepAcc={res[L]['test_stepacc_mean']}±{res[L]['test_stepacc_std']} "
                  f"(val {res[L]['val_stepacc_mean']}) exact={res[L]['test_exact_mean']} ({res[L]['sec']}s)", flush=True)
            json.dump({"tag": args.tag, "single_layer_sweep": True, "arch": ARCH, "by_layer": res}, open(args.out, "w"), indent=2)
        print(f"[apb-AL:{args.tag}] LAYER SWEEP DONE", flush=True)
        return

    runs = []
    for s in seeds:
        t0 = time.time(); r = run_seed(s, train_ds, val_ds, test_ds, args.device, args.epochs, n_layers, hidden)
        r["sec"] = round(time.time() - t0); runs.append(r)
        print(f"[apb-AL:{args.tag}] seed{s} val={r['val_acc']:.2f}(ep{r['val_best_epoch']}) test={r['test_acc']:.2f} "
              f"exact={r['test_exact']:.2f} firsterr={r['test_firsterr']:.2f} {r['sec']}s", flush=True)
        json.dump({"tag": args.tag, "all_layer": True, "runs": runs}, open(args.out, "w"), indent=2)
    ta = np.array([r["test_acc"] for r in runs]); va = np.array([r["val_acc"] for r in runs])
    summ = {"test_stepacc_mean": round(float(ta.mean()), 2), "test_stepacc_std": round(float(ta.std()), 2),
            "val_stepacc_mean": round(float(va.mean()), 2), "val_stepacc_std": round(float(va.std()), 2),
            "test_exact_mean": round(float(np.mean([r["test_exact"] for r in runs])), 2),
            "test_firsterr_mean": round(float(np.mean([r["test_firsterr"] for r in runs])), 2), "params": runs[0]["params"]}
    print(f"[apb-AL:{args.tag}] SUMMARY StepAcc={summ['test_stepacc_mean']}±{summ['test_stepacc_std']} "
          f"(val {summ['val_stepacc_mean']}±{summ['val_stepacc_std']}) exact={summ['test_exact_mean']} "
          f"firsterr={summ['test_firsterr_mean']} params={summ['params']:,}", flush=True)
    json.dump({"tag": args.tag, "all_layer": True, "summary": summ, "runs": runs}, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
