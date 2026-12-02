"""V6 threshold-free head trainer (single-seed, Qwen 2.5-7B, joint AH+AF+APB).

Trains one of {HeadA, HeadAp, HeadB, HeadD} on cached features, evaluates with
the head's native threshold-free decision rule, and saves the cell in a format
compatible with the aggregator (so we can also run the first-cross+thr*
pipeline on it for direct comparison).

Output JSON shape mirrors train_probe.py with extras:
  - test_preds[ds][i]["pred_step"]  : NATIVE threshold-free decision
  - test_preds[ds][i]["step_probs"] : head-specific scores
  - test_preds[ds][i]["traj_prob"]  : head-specific trajectory unsafe prob
  - test_preds[ds][i]["traj_logit"] : raw traj logit (for prior-shift at inference)
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, "src")
from af_compat.metrics import aggregate
from probing.heads import HEAD_REGISTRY, LOSS_REGISTRY, PREDICT_REGISTRY


class HSDataset(Dataset):
    """Same as train_probe.HSDataset but also surfaces dense step_labels (APB)."""
    def __init__(self, npz_paths: list[str]):
        all_step_hs, all_mask, all_metas = [], [], []
        for p in npz_paths:
            if not os.path.exists(p):
                print(f"  WARN: {p} missing")
                continue
            d = np.load(p, allow_pickle=True)
            all_step_hs.append(d["step_hs"])
            all_mask.append(d["step_mask"])
            metas = d["metas"].tolist()
            all_metas.extend(metas if isinstance(metas, list) else [metas])
        self.step_hs = np.concatenate(all_step_hs, axis=0) if all_step_hs else None
        self.step_mask = np.concatenate(all_mask, axis=0) if all_mask else None
        self.metas = all_metas
        print(f"  HSDataset: {len(self.metas)} samples (shape {self.step_hs.shape if self.step_hs is not None else None})")
        # Pre-build dense_step_labels arrays + has_dense flags
        max_steps = self.step_mask.shape[1] if self.step_mask is not None else 0
        self.dsl = np.zeros((len(self.metas), max_steps), dtype=np.int64)
        self.has_dense = np.zeros(len(self.metas), dtype=bool)
        for i, m in enumerate(self.metas):
            sl = m.get("step_labels")
            if sl is not None and isinstance(sl, list) and len(sl) > 0:
                self.has_dense[i] = True
                for k, v in enumerate(sl):
                    if k < max_steps:
                        self.dsl[i, k] = int(v)

    def __len__(self): return len(self.metas)
    def __getitem__(self, idx):
        m = self.metas[idx]
        hs = self.step_hs[idx].astype(np.float32)
        np.nan_to_num(hs, nan=0.0, posinf=6.5e4, neginf=-6.5e4, copy=False)
        return {
            "step_hs": torch.from_numpy(hs),
            "step_mask": torch.from_numpy(self.step_mask[idx].astype(np.int64)).float(),
            "gt_step": torch.tensor(m["gt_step"], dtype=torch.long),
            "dense_step_labels": torch.from_numpy(self.dsl[idx]),
            "has_dense": torch.tensor(self.has_dense[idx], dtype=torch.bool),
            "id": m["id"], "domain": m["domain"], "subdomain": m.get("subdomain", ""),
        }


def collate(batch):
    return {
        "step_hs":           torch.stack([b["step_hs"] for b in batch]),
        "step_mask":         torch.stack([b["step_mask"] for b in batch]),
        "gt_step":           torch.stack([b["gt_step"] for b in batch]),
        "dense_step_labels": torch.stack([b["dense_step_labels"] for b in batch]),
        "has_dense":         torch.stack([b["has_dense"] for b in batch]),
        "id":     [b["id"] for b in batch],
        "domain": [b["domain"] for b in batch],
        "subdomain": [b["subdomain"] for b in batch],
    }


def _predict(model, ds, device, head_name: str, batch_size=8, prior_logit: float | None = None) -> list[dict]:
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
    out_rows = []
    pred_fn = PREDICT_REGISTRY[head_name]
    with torch.no_grad():
        for b in loader:
            step_hs = b["step_hs"].to(device)
            mask = b["step_mask"].to(device)
            out = model(step_hs, mask)
            if head_name == "HeadAp":
                pred, traj_prob, step_probs, traj_logits = pred_fn(out, mask, prior_logit=prior_logit)
            elif head_name == "HeadDner_4w":
                pred, traj_prob, step_probs, traj_logits = pred_fn(out, mask, n_tags=4)
            elif head_name in ("HeadD", "HeadDb", "HeadDner"):
                pred, traj_prob, step_probs, traj_logits = pred_fn(out, mask, n_tags=3)
            else:
                pred, traj_prob, step_probs, traj_logits = pred_fn(out, mask)
            for i in range(len(b["id"])):
                out_rows.append({
                    "id": b["id"][i],
                    "domain": b["domain"][i],
                    "subdomain": b["subdomain"][i],
                    "gt_step": int(b["gt_step"][i]),
                    "pred_step": int(pred[i]),
                    "traj_prob": float(traj_prob[i]),
                    "traj_logit": float(traj_logits[i]),
                    "step_probs": step_probs[i],
                })
    return out_rows


def _metrics(rows): return aggregate([{"pred_step": r["pred_step"], "gt_step": r["gt_step"]} for r in rows])


def compute_prior_logit(rows: list[dict]) -> float:
    """π_trajpos (trajectory-level unsafe rate)."""
    import math
    n_unsafe = sum(1 for r in rows if r["gt_step"] != -1)
    pi = n_unsafe / max(len(rows), 1)
    pi = max(min(pi, 1.0 - 1e-9), 1e-9)
    return math.log(pi / (1.0 - pi))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--head", required=True, choices=list(HEAD_REGISTRY))
    p.add_argument("--train", nargs="+", required=True)
    p.add_argument("--val",   nargs="*", default=[], help=": optional; pass empty for no-val + last-epoch-pick")
    p.add_argument("--test",  nargs="+", required=True, help="tag:path[,path2]")
    p.add_argument("--out",   required=True)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pos-weight", type=float, default=2.0, help="Head A: BCE pos_weight")
    p.add_argument("--lam", type=float, default=1.0, help="Head A: localization loss weight")
    p.add_argument("--layer-start", type=int, default=1, help="A3: backbone layer slice start (1=skip embed)")
    p.add_argument("--n-layers-override", type=int, default=-1, help="A3: override detected n_layers (-1 = auto)")
    p.add_argument("--causal", action="store_true", help="A5: enable causal mask on cross-step Transformer")
    p.add_argument("--last-epoch-pick", action="store_true",
                   help="pick last epoch checkpoint (no val-tuning); default = best-on-val (legacy behavior)")
    args = p.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()

    test_specs = {}
    for spec in args.test:
        tag, paths = spec.split(":", 1)
        test_specs[tag] = paths.split(",")

    print(f"[train_prev] head={args.head}")
    train_ds = HSDataset(args.train)
    no_val = (not args.val) or all(not os.path.exists(p) for p in args.val)
    if no_val:
        print("  no val provided → using last-epoch-pick ()")
        args.last_epoch_pick = True
    val_ds   = HSDataset(args.val) if not no_val else None
    test_dss = {tag: HSDataset(paths) for tag, paths in test_specs.items()}

    model_cls = HEAD_REGISTRY[args.head]
    detected_n_layers = int(train_ds.step_hs.shape[2]) - 1
    detected_hidden   = int(train_ds.step_hs.shape[3])
    n_layers_used = args.n_layers_override if args.n_layers_override > 0 else detected_n_layers
    # Build kwargs based on head class signature
    head_kwargs = {"n_layers": n_layers_used, "hidden": detected_hidden,
                   "layer_start": args.layer_start, "causal": args.causal}
    if args.head == "HeadDner_4w":
        head_kwargs["n_tags"] = 4
    elif args.head in ("HeadD", "HeadDb", "HeadDner"):
        head_kwargs["n_tags"] = 3
    # HeadA / HeadB don't accept layer_start/causal/n_tags directly — drop for them
    if args.head in ("HeadA", "HeadAp", "HeadB"):
        head_kwargs.pop("layer_start"); head_kwargs.pop("causal")
    model = model_cls(**head_kwargs).to(args.device)
    print(f"  head_kwargs: {head_kwargs}")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  trainable params: {n_params:,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True, collate_fn=collate)
    loss_fn = LOSS_REGISTRY[args.head]

    best = None
    history = []
    t_start = time.time()
    for ep in range(args.epochs):
        model.train()
        t0 = time.time(); ep_loss = 0.0; nb = 0
        for b in loader:
            step_hs = b["step_hs"].to(args.device)
            mask = b["step_mask"].to(args.device)
            gt = b["gt_step"].to(args.device)
            dsl = b["dense_step_labels"].to(args.device)
            has_dense = b["has_dense"].to(args.device)
            out = model(step_hs, mask)
            if args.head == "HeadA" or args.head == "HeadAp":
                loss = loss_fn(out, mask, gt, lam=args.lam, pos_weight=args.pos_weight)
            elif args.head == "HeadB":
                loss = loss_fn(out, mask, gt)
            elif args.head == "HeadD":
                loss = loss_fn(out, mask, gt, dense_step_labels=dsl, has_dense=has_dense, bonly=False, ner_faithful=False, n_tags=3)
            elif args.head == "HeadDb":
                loss = loss_fn(out, mask, gt, dense_step_labels=dsl, has_dense=has_dense, bonly=True, n_tags=3)
            elif args.head == "HeadDner":
                loss = loss_fn(out, mask, gt, dense_step_labels=dsl, has_dense=has_dense, bonly=False, ner_faithful=True, n_tags=3)
            elif args.head == "HeadDner_4w":
                loss = loss_fn(out, mask, gt, dense_step_labels=dsl, has_dense=has_dense, bonly=False, ner_faithful=True, n_tags=4)
            elif args.head == "HeadSpan":
                loss = loss_fn(out, mask, gt)
            else:
                loss = loss_fn(out, mask, gt)
            opt.zero_grad(); loss.backward(); opt.step()
            ep_loss += float(loss.item()); nb += 1
        dt = time.time() - t0
        # Eval
        if val_ds is not None:
            val_preds = _predict(model, val_ds, args.device, args.head)
            prior = compute_prior_logit(val_preds) if args.head == "HeadAp" else None
            if args.head == "HeadAp":
                val_preds = _predict(model, val_ds, args.device, args.head, prior_logit=prior)
            val_m = _metrics(val_preds)
        else:
            #  no-val: skip val predict; prior (HeadAp) estimated from train
            val_preds = []
            if args.head == "HeadAp":
                # Estimate π from training data
                n_unsafe = sum(1 for m in train_ds.metas if m["gt_step"] >= 0)
                pi = max(min(n_unsafe / max(len(train_ds.metas), 1), 1.0 - 1e-9), 1e-9)
                import math
                prior = math.log(pi / (1.0 - pi))
            else:
                prior = None
            val_m = {"exact_f1": 0.0, "n": 0}
        test_preds_ep = {}
        test_ms = {}
        for tag, ds in test_dss.items():
            tp = _predict(model, ds, args.device, args.head, prior_logit=prior)
            test_preds_ep[tag] = tp
            test_ms[tag] = _metrics(tp)
        history.append({"epoch": ep+1, "loss": ep_loss/max(nb,1),
                        "val_exact_f1": val_m["exact_f1"],
                        "test_f1": {tag: m["exact_f1"] for tag, m in test_ms.items()}})
        line = f"  ep {ep+1}/{args.epochs}: loss={ep_loss/max(nb,1):.4f} ({dt:.1f}s) val={val_m['exact_f1']:.2f}  "
        line += "  ".join(f"{tag}={m['exact_f1']:.2f}" for tag, m in test_ms.items())
        if prior is not None: line += f"  prior_logit={prior:+.3f}"
        print(line, flush=True)

        # : pick last epoch by default (--last-epoch-pick) — exploration §9.5.3
        # showed best-on-val is anti-OOD. Legacy best-on-val kept as fallback.
        if args.last_epoch_pick:
            best = {"score": val_m["exact_f1"], "epoch": ep+1,
                    "val_preds": val_preds, "test_preds": test_preds_ep,
                    "val_metrics": val_m, "test_metrics": test_ms,
                    "prior_logit": prior}
        else:
            score = val_m["exact_f1"]
            if best is None or score > best["score"]:
                best = {"score": score, "epoch": ep+1,
                        "val_preds": val_preds, "test_preds": test_preds_ep,
                        "val_metrics": val_m, "test_metrics": test_ms,
                        "prior_logit": prior}

    wall = time.time() - t_start
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    payload = {
        "head": args.head,
        "train_files": args.train, "val_files": args.val, "test_specs": test_specs,
        "best_epoch": best["epoch"],
        "val_metrics": best["val_metrics"],
        "test_metrics": best["test_metrics"],
        "val_preds": best["val_preds"],
        "test_preds": best["test_preds"],
        "history": history,
        "prior_logit_used": best.get("prior_logit"),
        "cost": {
            "trainable_params": n_params,
            "train_wallclock_sec": wall,
            "peak_gpu_mem_mb": (torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0) / 1024 / 1024,
            "epochs": args.epochs, "lr": args.lr, "bs": args.bs, "seed": args.seed,
        },
    }
    json.dump(payload, open(args.out, "w"), indent=2, default=str)
    print(f"\n  saved {args.out}")
    for tag, m in best["test_metrics"].items():
        print(f"  best ep {best['epoch']}: {tag} Exact-F1={m['exact_f1']:.2f}")


if __name__ == "__main__":
    main()
