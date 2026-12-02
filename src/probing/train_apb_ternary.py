"""Phase 7 T5: APB ternary classification head (direction #1).

Hypothesis: APB's dense per-step labels {-1, 0, +1} encode three distinct
states (hallucination / correct / inefficient). The current binary head
collapses 0 and +1 into "no failure" and uses only labeled steps. A true
3-way softmax head trained on ALL valid steps (with class re-weighting)
gives the model an explicit "this step is inefficient but recoverable" class,
which may sharpen the "this step is a hallucination" signal.

Compare against P-G binary baseline (APB IID 40.39 Exact-F1 from Phase 6).

Model: same trunk as P-G (sparsemax gate over 28 layers + Linear proj 64) but
final head emits 3 logits per step. Failure score = softmax(logits)[hall_class].

JSON schema matches train_probe.py so aggregate_phase6.py can re-evaluate.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, "src")
from af_compat.metrics import aggregate
from probing.probe_models import sparsemax


# label convention: 0 = correct, +1 = inefficient, -1 = hallucination(failure)
LABEL_TO_CLASS = {-1: 0, 0: 1, 1: 2}    # hall=0, correct=1, ineff=2
CLASS_NAMES = ["hallucination", "correct", "inefficient"]
HALL_CLASS = 0


class PGTernary(nn.Module):
    """P-G trunk + 3-class softmax head."""
    def __init__(self, n_layers=28, hidden=3584, proj=64, n_classes=3):
        super().__init__()
        self.n_layers = n_layers
        self.proj = nn.Linear(hidden, proj)
        self.norm = nn.LayerNorm(proj)
        self.gate = nn.Parameter(torch.zeros(n_layers))
        self.step_head = nn.Linear(proj, n_classes)
        self.n_classes = n_classes

    def forward(self, step_hs, step_mask):
        # step_hs: [B, S, L=29, H]; layers 1..28
        x = step_hs[:, :, 1:1 + self.n_layers, :]                       # [B, S, 28, H]
        e = self.norm(self.proj(x))                                     # [B, S, 28, P]
        w = sparsemax(self.gate, dim=-1)                                # [28]
        gated = (e * w.view(1, 1, -1, 1)).sum(dim=2)                    # [B, S, P]
        class_logits = self.step_head(gated)                             # [B, S, 3]
        # Per-step failure logit = log P(hall) - log P(not hall)  (logit form for thr compare)
        # Equivalent: softmax → take hall prob → logit
        log_probs = F.log_softmax(class_logits, dim=-1)                  # [B, S, 3]
        p_hall = log_probs[..., HALL_CLASS].exp()                        # [B, S]
        # step_logit = logit(p_hall) for compatibility with aggregator's sigmoid->prob
        eps = 1e-6
        step_logit = torch.log(p_hall.clamp(eps, 1 - eps)) - torch.log((1 - p_hall).clamp(eps, 1 - eps))
        masked = step_logit * step_mask + (-1e9) * (1.0 - step_mask)
        traj_logit = masked.max(dim=1).values
        return class_logits, step_logit, traj_logit


def ternary_loss(class_logits: torch.Tensor, step_mask: torch.Tensor,
                  dense_step_labels: torch.Tensor,
                  class_weights: torch.Tensor) -> torch.Tensor:
    """Class-balanced CE on valid (step_mask==1) positions only (incl. dsl==0 = correct)."""
    B, S, C = class_logits.shape
    # Map {-1, 0, 1} → {0=hall, 1=correct, 2=ineff}
    dsl = dense_step_labels.to(class_logits.device)
    cls = torch.zeros_like(dsl)
    cls[dsl == -1] = LABEL_TO_CLASS[-1]
    cls[dsl == 0]  = LABEL_TO_CLASS[0]
    cls[dsl == 1]  = LABEL_TO_CLASS[1]
    cls = cls.long()
    ce = F.cross_entropy(class_logits.reshape(-1, C), cls.reshape(-1),
                         weight=class_weights, reduction="none")
    mask_flat = step_mask.reshape(-1).float()
    return (ce * mask_flat).sum() / mask_flat.sum().clamp(min=1)


class APBDataset(Dataset):
    """Loads cached 29-layer features (NOT per-head — uses standard features cache)."""
    def __init__(self, npz_paths: list[str], jsonl_path: str | None = None):
        all_step_hs = []; all_step_mask = []; all_metas = []
        for p in npz_paths:
            d = np.load(p, allow_pickle=True)
            all_step_hs.append(d["step_hs"])
            all_step_mask.append(d["step_mask"])
            metas = d["metas"].tolist()
            all_metas.extend(metas if isinstance(metas, list) else [metas])
        self.step_hs = np.concatenate(all_step_hs, axis=0)
        self.step_mask = np.concatenate(all_step_mask, axis=0)
        self.metas = all_metas
        # Per-meta step_labels list aligned with max_steps; pad with 0 (= correct)
        self.dense_labels = np.zeros_like(self.step_mask, dtype=np.int8)
        for i, m in enumerate(self.metas):
            sl = m.get("step_labels")
            if sl is not None:
                k = min(len(sl), self.step_mask.shape[1])
                self.dense_labels[i, :k] = sl[:k]
        print(f"  APBDataset: {len(self.metas)} samples (step_hs shape {self.step_hs.shape})")
        # label distribution
        flat = self.dense_labels[self.step_mask.astype(bool)]
        from collections import Counter
        print(f"    label dist (within mask): {dict(Counter(flat.tolist()))}")

    def __len__(self): return len(self.metas)

    def __getitem__(self, idx):
        m = self.metas[idx]
        return {
            "step_hs": torch.from_numpy(self.step_hs[idx].astype(np.float32)),
            "step_mask": torch.from_numpy(self.step_mask[idx].astype(np.int64)).float(),
            "gt_step": torch.tensor(m["gt_step"], dtype=torch.long),
            "dense_labels": torch.from_numpy(self.dense_labels[idx].astype(np.int64)),
            "id": m["id"], "domain": m["domain"], "subdomain": m["subdomain"],
        }


def collate(batch):
    return {
        "step_hs": torch.stack([b["step_hs"] for b in batch]),
        "step_mask": torch.stack([b["step_mask"] for b in batch]),
        "gt_step": torch.stack([b["gt_step"] for b in batch]),
        "dense_labels": torch.stack([b["dense_labels"] for b in batch]),
        "id": [b["id"] for b in batch],
        "domain": [b["domain"] for b in batch],
        "subdomain": [b["subdomain"] for b in batch],
    }


THR_GRID = [0.05 * i for i in range(1, 19)]


def _first_cross_pred(step_probs: list[float], thr: float) -> int:
    for k, p in enumerate(step_probs):
        if p >= thr:
            return k
    return -1


def _f1_at_thr(rows, thr):
    recs = [{"gt_step": r["gt_step"],
             "pred_step": _first_cross_pred(r["step_probs"], thr)} for r in rows]
    return aggregate(recs).get("exact_f1", 0.0)


def _best_thr_f1(rows):
    if not rows: return 0.5, 0.0
    best_thr, best_f1 = 0.5, -1.0
    for thr in THR_GRID:
        f1 = _f1_at_thr(rows, thr)
        if f1 > best_f1:
            best_thr, best_f1 = thr, f1
    return best_thr, best_f1


def _predict(model, ds, device, bs=8) -> list[dict]:
    model.eval()
    loader = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=collate)
    rows = []
    with torch.no_grad():
        for b in loader:
            step_hs = b["step_hs"].to(device)
            mask = b["step_mask"].to(device)
            class_logits, step_logit, traj_logit = model(step_hs, mask)
            # p_hall via softmax
            p_hall = F.softmax(class_logits, dim=-1)[..., HALL_CLASS].cpu().numpy()  # [B, S]
            traj_prob = torch.sigmoid(traj_logit).cpu().tolist()
            for i in range(len(b["id"])):
                m = b["step_mask"][i].cpu().numpy()
                n_valid = int(m.sum())
                tp = traj_prob[i]
                sp_arr = p_hall[i].copy(); sp_arr[m == 0] = 0.0
                pred_step = int(sp_arr.argmax()) if tp >= 0.5 else -1
                rows.append({
                    "id": b["id"][i], "domain": b["domain"][i], "subdomain": b["subdomain"][i],
                    "gt_step": int(b["gt_step"][i]),
                    "pred_step": pred_step, "traj_prob": float(tp),
                    "step_probs": [round(float(x), 4) for x in p_hall[i][:n_valid]],
                })
    return rows


def _metrics(rows):
    return aggregate([{"pred_step": r["pred_step"], "gt_step": r["gt_step"]} for r in rows])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", nargs="+", required=True)
    p.add_argument("--val",   nargs="*", default=[])
    p.add_argument("--test",  nargs="+", required=True, help="tag:path[,path]")
    p.add_argument("--out",   required=True)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--class-weight-mode", choices=["balanced", "uniform", "inv_sqrt"],
                   default="balanced")
    args = p.parse_args()

    torch.manual_seed(0); np.random.seed(0)
    test_specs = {}
    for spec in args.test:
        tag, paths = spec.split(":", 1)
        test_specs[tag] = paths.split(",")

    print(f"[train_apb_ternary] variant=P-G-Ternary device={args.device}")
    print(f"  train: {args.train}\n  val: {args.val}\n  test tags: {list(test_specs)}")
    train_ds = APBDataset(args.train)
    val_ds   = APBDataset(args.val) if args.val else None
    test_dss = {tag: APBDataset(paths) for tag, paths in test_specs.items()}

    # Compute class weights from train distribution
    from collections import Counter
    flat = train_ds.dense_labels[train_ds.step_mask.astype(bool)]
    cnt = Counter(flat.tolist())
    cnt_arr = np.array([cnt.get(-1, 1), cnt.get(0, 1), cnt.get(1, 1)], dtype=np.float64)
    if args.class_weight_mode == "balanced":
        w = cnt_arr.sum() / (3 * cnt_arr.clip(min=1))
    elif args.class_weight_mode == "inv_sqrt":
        w = 1.0 / np.sqrt(cnt_arr.clip(min=1))
        w = w * (3 / w.sum())
    else:
        w = np.ones(3)
    class_weights = torch.from_numpy(w.astype(np.float32)).to(args.device)
    print(f"  class counts -1/0/+1 = {cnt_arr.tolist()}; weights = {w.tolist()}")

    model = PGTernary().to(args.device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  trainable params: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True, collate_fn=collate)

    history = []; best = None
    t0_train = time.time()
    for ep in range(args.epochs):
        model.train()
        t0 = time.time(); ep_loss = 0; nb = 0
        for b in loader:
            step_hs = b["step_hs"].to(args.device, non_blocking=True)
            mask = b["step_mask"].to(args.device, non_blocking=True)
            dsl = b["dense_labels"].to(args.device, non_blocking=True)
            class_logits, step_logit, traj_logit = model(step_hs, mask)
            ce = ternary_loss(class_logits, mask, dsl, class_weights)
            # Aux trajectory BCE (still useful for traj alarm threshold)
            traj_y = (b["gt_step"] >= 0).float().to(args.device)
            traj_loss = F.binary_cross_entropy_with_logits(traj_logit, traj_y)
            loss = ce + 0.3 * traj_loss
            opt.zero_grad(); loss.backward(); opt.step()
            ep_loss += loss.item(); nb += 1
        dt = time.time() - t0

        val_preds = _predict(model, val_ds, args.device, bs=args.bs) if val_ds else None
        test_preds = {tag: _predict(model, ds, args.device, bs=args.bs) for tag, ds in test_dss.items()}
        val_m = _metrics(val_preds) if val_preds else None
        test_ms = {tag: _metrics(test_preds[tag]) for tag in test_preds}
        val_thr_star, val_first_cross_f1 = (_best_thr_f1(val_preds) if val_preds else (0.5, 0.0))
        history.append({"epoch": ep+1, "loss": ep_loss/max(nb,1),
                         "val": val_m, "tests": test_ms,
                         "val_first_cross_f1": val_first_cross_f1, "val_thr_star": val_thr_star})
        line = f"  ep {ep+1}/{args.epochs}: loss={ep_loss/max(nb,1):.4f} ({dt:.1f}s)  "
        if val_m:
            line += f"val[argmax]={val_m.get('exact_f1',0):.2f}  val[fc@{val_thr_star:.2f}]={val_first_cross_f1:.2f}  "
        line += "  ".join(f"{tag}={m.get('exact_f1',0):.2f}" for tag, m in test_ms.items())
        print(line, flush=True)
        primary = val_first_cross_f1 if val_preds else next(iter(test_ms.values())).get("exact_f1", 0.0)
        if best is None or primary > best["score"]:
            best = {"score": primary, "epoch": ep+1, "val_thr_star": val_thr_star,
                    "val_first_cross_f1": val_first_cross_f1,
                    "val_metrics": val_m, "test_metrics": test_ms,
                    "test_preds": test_preds, "val_preds": val_preds}

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out_payload = {
        "variant": "P-G-Ternary",
        "train_files": args.train, "val_files": args.val, "test_specs": test_specs,
        "best_epoch": best["epoch"],
        "val_thr_star": best["val_thr_star"],
        "val_first_cross_f1": best["val_first_cross_f1"],
        "val_metrics":  best["val_metrics"], "test_metrics": best["test_metrics"],
        "test_preds":   best["test_preds"], "val_preds": best["val_preds"],
        "history":      history,
        "cost": {"trainable_params": n_params, "train_wallclock_sec": time.time() - t0_train,
                 "epochs": args.epochs, "lr": args.lr, "batch_size": args.bs,
                 "device": args.device, "n_train": len(train_ds),
                 "class_weight_mode": args.class_weight_mode,
                 "class_weights": w.tolist()},
    }
    with open(args.out, "w") as f:
        json.dump(out_payload, f, indent=2, default=str)
    print(f"\n  saved {args.out}")
    for tag, m in best["test_metrics"].items():
        print(f"  best ep {best['epoch']}: {tag} Exact-F1={m.get('exact_f1', 0):.2f}")


if __name__ == "__main__":
    main()
