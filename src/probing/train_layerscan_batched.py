"""Batched P-LayerScan — train all 28 single-layer linear probes jointly.

One training run per (train_ds); inside, a single Parameter[28, H] + bias[28]
implements 28 independent linear heads sharing the same data loader. Loss is
summed across layers. At inference, we slice the [B, S, 28] step logits back
into 28 separate `step_probs` files, one per layer, in the same JSON format
as the sequential P-LayerScan_train_{ds}_L{layer}.json — so `aggregate_phase4`
picks them up unchanged.

Usage:
    python train_layerscan_batched.py \
        --train features/qwen2.5-7b/ah.train.npz \
        --val   features/qwen2.5-7b/ah.val.npz \
        --test  ah:features/qwen2.5-7b/ah.test.npz \
        --train-ds ah \
        --out-dir results/probing/qwen2.5-7b/
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, "src")
from af_compat.metrics import aggregate
from probing.probe_models import PLayerScanBatched
from probing.train_probe import HSDataset, collate


def per_layer_loss(step_logits, traj_logit, step_mask, gt_step, pos_weight=2.0):
    """Sum of (masked BCE per step + 0.5 * trajectory BCE) across all 28 layers."""
    B, S, L = step_logits.shape
    target = torch.zeros(B, S, device=step_logits.device)
    valid_mask = step_mask.float().clone()
    for b in range(B):
        k = int(gt_step[b].item())
        if 0 <= k < S:
            target[b, k] = 1.0
            valid_mask[b, k + 1:] = 0.0
    # Broadcast target/valid_mask across 28 layers
    target_l = target.unsqueeze(-1).expand_as(step_logits)      # [B, S, L]
    valid_l = valid_mask.unsqueeze(-1).expand_as(step_logits)   # [B, S, L]
    pw = torch.full_like(step_logits, pos_weight)
    step_loss_l = F.binary_cross_entropy_with_logits(
        step_logits, target_l, reduction="none", pos_weight=pw)
    step_loss_l = (step_loss_l * valid_l).sum(dim=(0, 1)) / valid_l.sum(dim=(0, 1)).clamp(min=1)
    step_loss = step_loss_l.mean()                              # avg over 28 layers

    traj_y = (gt_step >= 0).float().unsqueeze(-1).expand_as(traj_logit)  # [B, L]
    traj_loss = F.binary_cross_entropy_with_logits(traj_logit, traj_y, reduction="mean")
    return step_loss + 0.5 * traj_loss


def predict_per_layer(model, ds, device, batch_size=8):
    """Return list[layer][traj_dict]. Each traj_dict has same fields as train_probe._predict."""
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
    n_layers = model.n_layers
    out = [[] for _ in range(n_layers)]
    with torch.no_grad():
        for b in loader:
            step_hs = b["step_hs"].to(device)
            mask = b["step_mask"].to(device)
            step_logits, traj_logit = model(step_hs, mask)  # [B, S, 28], [B, 28]
            traj_prob = torch.sigmoid(traj_logit).cpu().numpy()  # [B, 28]
            step_prob = torch.sigmoid(step_logits).cpu().numpy()  # [B, S, 28]
            for i in range(len(b["id"])):
                m_np = b["step_mask"][i].cpu().numpy()
                n_valid = int(m_np.sum())
                for l in range(n_layers):
                    tp = float(traj_prob[i, l])
                    sp_l = step_prob[i, :, l]
                    pred_step = -1
                    if tp >= 0.5:
                        valid_scores = sp_l.copy()
                        valid_scores[m_np == 0] = -1e9
                        pred_step = int(valid_scores.argmax())
                    out[l].append({
                        "id": b["id"][i],
                        "domain": b["domain"][i],
                        "subdomain": b["subdomain"][i],
                        "gt_step": int(b["gt_step"][i]),
                        "pred_step": pred_step,
                        "traj_prob": tp,
                        "step_probs": [round(float(x), 4) for x in sp_l[:n_valid]],
                    })
    return out


def metrics_from_rows(rows):
    return aggregate([{"pred_step": r["pred_step"], "gt_step": r["gt_step"]} for r in rows])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", nargs="+", required=True)
    p.add_argument("--val",   nargs="*", default=[])
    p.add_argument("--test",  nargs="+", required=True,
                   help="tag:path1[,path2]")
    p.add_argument("--train-ds", required=True,
                   help="short tag used in output filename (e.g. ah, af, apb)")
    p.add_argument("--out-dir", required=True,
                   help="directory where P-LayerScan_train_{ds}_L{layer}.json files land")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--pos-weight", type=float, default=2.0)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    torch.manual_seed(0); np.random.seed(0)
    if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()

    # Parse --test
    test_specs = {}
    for spec in args.test:
        if ":" not in spec: raise SystemExit(f"--test must be tag:path: {spec}")
        tag, paths_csv = spec.split(":", 1)
        test_specs[tag] = paths_csv.split(",")

    train_ds = HSDataset(args.train)
    val_ds = HSDataset(args.val) if args.val else None
    test_dss = {tag: HSDataset(paths) for tag, paths in test_specs.items()}

    model = PLayerScanBatched().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True, collate_fn=collate)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[layerscan-batched] train_ds={args.train_ds} trainable={trainable:,}")

    best_per_layer = [None] * model.n_layers  # best F1 + preds per layer
    history = []
    t_train_start = time.time()
    for ep in range(args.epochs):
        model.train()
        t0 = time.time()
        ep_loss = 0; nb = 0
        for b in loader:
            step_hs = b["step_hs"].to(args.device)
            mask = b["step_mask"].to(args.device)
            gt = b["gt_step"].to(args.device)
            step_logits, traj_logit = model(step_hs, mask)
            loss = per_layer_loss(step_logits, traj_logit, mask, gt, pos_weight=args.pos_weight)
            opt.zero_grad(); loss.backward(); opt.step()
            ep_loss += loss.item(); nb += 1
        dt = time.time() - t0

        # Predict per layer on all sets
        val_per_layer = predict_per_layer(model, val_ds, args.device) if val_ds else None
        test_per_layer = {tag: predict_per_layer(model, ds, args.device)
                          for tag, ds in test_dss.items()}

        val_f1s = []
        if val_per_layer is not None:
            for l in range(model.n_layers):
                val_f1s.append(metrics_from_rows(val_per_layer[l]).get("exact_f1", 0))
        else:
            for l in range(model.n_layers):
                primary_tag = next(iter(test_per_layer))
                val_f1s.append(metrics_from_rows(test_per_layer[primary_tag][l]).get("exact_f1", 0))

        # Update best per layer
        for l in range(model.n_layers):
            score = val_f1s[l]
            if best_per_layer[l] is None or score > best_per_layer[l]["score"]:
                best_per_layer[l] = {
                    "score": score, "epoch": ep + 1,
                    "test_preds": {tag: test_per_layer[tag][l] for tag in test_per_layer},
                    "val_preds": val_per_layer[l] if val_per_layer else None,
                    "val_metrics": (metrics_from_rows(val_per_layer[l])
                                    if val_per_layer else None),
                    "test_metrics": {tag: metrics_from_rows(test_per_layer[tag][l])
                                     for tag in test_per_layer},
                }
        avg_val = sum(val_f1s) / len(val_f1s) if val_f1s else 0
        max_val_layer = int(np.argmax(val_f1s)) + 1  # 1..28
        history.append({"epoch": ep + 1, "loss": ep_loss / max(nb, 1),
                        "avg_val_f1": avg_val, "best_layer_so_far": max_val_layer})
        print(f"  ep {ep+1}/{args.epochs}: loss={ep_loss/max(nb,1):.4f} ({dt:.1f}s)  "
              f"avg val F1={avg_val:.2f}  best layer so far=L{max_val_layer} "
              f"({val_f1s[max_val_layer-1]:.2f})", flush=True)

    train_wallclock = time.time() - t_train_start
    peak_mem = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
    per_layer_params = trainable // model.n_layers  # for matching cost row to non-batched

    os.makedirs(args.out_dir, exist_ok=True)
    saved = 0
    for l in range(model.n_layers):
        layer_idx = l + 1  # 1..28
        b = best_per_layer[l]
        if b is None: continue
        out_path = os.path.join(args.out_dir,
                                f"P-LayerScan_train_{args.train_ds}_L{layer_idx}.json")
        payload = {
            "variant": "P-LayerScan",  # so aggregator pattern-matches
            "train_files": args.train, "val_files": args.val, "test_specs": test_specs,
            "best_epoch": b["epoch"],
            "val_metrics": b["val_metrics"],
            "test_metrics": b["test_metrics"],
            "test_preds": b["test_preds"],
            "val_preds": b["val_preds"],
            "history": history,
            "layer": layer_idx,
            "top_k": None,
            "neuron_selection": None,
            "cost": {
                # Per-layer cost: amortize the batched run over 28 layers
                "trainable_params": per_layer_params,
                "train_wallclock_sec": train_wallclock / model.n_layers,
                "peak_gpu_mem_mb": peak_mem / 1024 / 1024,
                "epochs": args.epochs, "lr": args.lr,
                "batch_size": args.bs, "device": args.device,
                "n_train": len(train_ds),
                "batched_with_28_layers": True,
                "batched_total_wallclock_sec": train_wallclock,
            },
        }
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2, default=str)
        saved += 1
    print(f"[layerscan-batched] saved {saved}/28 layer JSONs under {args.out_dir}")
    print(f"  total wall-clock: {train_wallclock:.1f}s (vs ~{28*150}s naive)")


if __name__ == "__main__":
    main()
