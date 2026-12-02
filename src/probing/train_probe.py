"""Train a probe variant on cached hidden states.

Usage:
    python train_probe.py \
        --variant P-Dual \
        --features features/qwen2.5-7b/ah.train.npz \
                   features/qwen2.5-7b/ah.val.npz \
                   features/qwen2.5-7b/ah.test.npz \
        --out results/probing/qwen2.5-7b/P-Dual/ah.json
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
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, "src")
from af_compat.metrics import aggregate
from probing.probe_models import (
    PROBE_REGISTRY, probe_loss,
    PLayerScan, PNeuron, compute_neuron_scores, topk_neuron_indices,
)


class HSDataset(Dataset):
    def __init__(self, npz_paths: list[str]):
        all_step_hs = []
        all_step_mask = []
        all_metas = []
        for p in npz_paths:
            if not os.path.exists(p):
                print(f"  WARN: {p} missing, skipping")
                continue
            d = np.load(p, allow_pickle=True)
            all_step_hs.append(d["step_hs"])
            all_step_mask.append(d["step_mask"])
            metas = d["metas"].tolist()
            all_metas.extend(metas if isinstance(metas, list) else [metas])
        self.step_hs = np.concatenate(all_step_hs, axis=0) if all_step_hs else np.zeros((0, 80, 29, 3584), dtype=np.float16)
        self.step_mask = np.concatenate(all_step_mask, axis=0) if all_step_mask else np.zeros((0, 80), dtype=np.int8)
        self.metas = all_metas
        assert len(self.step_hs) == len(self.metas), f"{len(self.step_hs)} vs {len(self.metas)}"
        print(f"  HSDataset: {len(self.metas)} samples (step_hs shape {self.step_hs.shape})")

    def __len__(self): return len(self.metas)
    def __getitem__(self, idx):
        meta = self.metas[idx]
        # Sanitize inf/nan in features (G1 Gemma 3 has rare overflow from fp16 cast)
        hs = self.step_hs[idx].astype(np.float32)
        np.nan_to_num(hs, nan=0.0, posinf=6.5e4, neginf=-6.5e4, copy=False)
        return {
            "step_hs": torch.from_numpy(hs),
            "step_mask": torch.from_numpy(self.step_mask[idx].astype(np.int64)).float(),
            "gt_step": torch.tensor(meta["gt_step"], dtype=torch.long),
            "id": meta["id"], "domain": meta["domain"], "subdomain": meta["subdomain"],
        }


def collate(batch):
    out = {
        "step_hs": torch.stack([b["step_hs"] for b in batch]),
        "step_mask": torch.stack([b["step_mask"] for b in batch]),
        "gt_step": torch.stack([b["gt_step"] for b in batch]),
        "id": [b["id"] for b in batch],
        "domain": [b["domain"] for b in batch],
        "subdomain": [b["subdomain"] for b in batch],
    }
    return out


def _predict(model, ds: HSDataset, device, batch_size=8) -> list[dict]:
    """Returns list[{id, pred_step, traj_prob, step_probs, gt_step, ...}]."""
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
    out_rows = []
    with torch.no_grad():
        for b in loader:
            step_hs = b["step_hs"].to(device)
            mask = b["step_mask"].to(device)
            step_logits, traj_logit = model(step_hs, mask)
            traj_prob = torch.sigmoid(traj_logit).cpu().tolist()
            step_prob = torch.sigmoid(step_logits).cpu().numpy()
            for i in range(len(b["id"])):
                m = b["step_mask"][i].cpu().numpy()
                n_valid = int(m.sum())
                tp = traj_prob[i]
                pred_step = -1
                if tp >= 0.5:
                    valid_scores = step_prob[i].copy()
                    valid_scores[m == 0] = -1e9
                    pred_step = int(valid_scores.argmax())
                out_rows.append({
                    "id": b["id"][i],
                    "domain": b["domain"][i],
                    "subdomain": b["subdomain"][i],
                    "gt_step": int(b["gt_step"][i]),
                    "pred_step": pred_step,
                    "traj_prob": float(tp),
                    # Save valid-step probs (rounded to 4 decimals) for online auditing
                    "step_probs": [round(float(x), 4) for x in step_prob[i][:n_valid]],
                })
    return out_rows


def _metrics(rows: list[dict]) -> dict:
    return aggregate([{"pred_step": r["pred_step"], "gt_step": r["gt_step"]} for r in rows])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=list(PROBE_REGISTRY))
    p.add_argument("--train", nargs="+", required=True)
    p.add_argument("--val",   nargs="*", default=[])
    # --test now supports tag:path syntax for multi-OOD eval
    p.add_argument("--test",  nargs="+", required=True,
                   help="tag:path1[,path2,...] for each test set (e.g. ah:features/ah.test.npz)")
    p.add_argument("--out",   required=True)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--pos-weight", type=float, default=2.0)
    # Phase 4 variants
    p.add_argument("--layer", type=int, default=28,
                   help="P-LayerScan: which transformer layer to probe (1..28)")
    p.add_argument("--top-k", type=int, default=256,
                   help="P-Neuron: how many (layer, neuron) pairs to keep")
    # Phase 4.5 T2 — P-MIL-Real hyperparams
    p.add_argument("--mil-alpha", type=float, default=0.5,
                   help="P-MIL-Real: weight for MIL contrastive loss")
    p.add_argument("--mil-beta", type=float, default=0.1,
                   help="P-MIL-Real: weight for smoothness loss")
    p.add_argument("--mil-k-frac", type=float, default=0.1,
                   help="P-MIL-Real: fraction of valid steps for top-k MIL pool")
    p.add_argument("--seed", type=int, default=0,
                   help="Random seed for torch + numpy + dataloader shuffling")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None

    # Parse --test "tag:p1,p2" into {tag: [p1, p2]}
    test_specs = {}
    for spec in args.test:
        if ":" not in spec:
            raise SystemExit(f"--test must be tag:path[,path]: got {spec}")
        tag, paths_csv = spec.split(":", 1)
        test_specs[tag] = paths_csv.split(",")

    print(f"[train_probe] variant={args.variant}")
    print(f"  train: {args.train}")
    print(f"  val:   {args.val}")
    print(f"  test tags: {list(test_specs)}")

    train_ds = HSDataset(args.train)
    val_ds   = HSDataset(args.val) if args.val else None
    test_dss = {tag: HSDataset(paths) for tag, paths in test_specs.items()}

    # Auto-detect probe model dimensions from cached hidden-state shape.
    # step_hs is [N, max_steps, n_layers_inc_embed, hidden]; transformer layers
    # = n_layers_inc_embed - 1 (the [0] index is the embedding output).
    detected_n_layers = int(train_ds.step_hs.shape[2]) - 1
    detected_hidden = int(train_ds.step_hs.shape[3])
    print(f"  detected dimensions: n_layers={detected_n_layers} hidden={detected_hidden}")

    neuron_idx_for_save = None
    # P-NDE uses nn.GRU whose flatten_parameters hits CUDNN_STATUS_NOT_INITIALIZED
    # on this driver/cudnn combo. Force-disable cuDNN for the whole process.
    if args.variant == "P-NDE":
        torch.backends.cudnn.enabled = False
        print("  P-NDE: torch.backends.cudnn.enabled=False (workaround)")
    if args.variant == "P-LayerScan":
        model = PLayerScan(n_layers=detected_n_layers, hidden=detected_hidden, layer=args.layer)
        print(f"  P-LayerScan: probing transformer layer {args.layer}")
    elif args.variant == "P-Neuron":
        print(f"  P-Neuron: scoring (layer, neuron) on train (K={args.top_k})...")
        t_score = time.time()
        scores = compute_neuron_scores(train_ds.step_hs, train_ds.step_mask, train_ds.metas)
        flat = scores.reshape(-1)
        flat_sorted = np.sort(flat)
        layer_idx, neuron_idx = topk_neuron_indices(scores, args.top_k)
        print(f"    scored in {time.time()-t_score:.1f}s; "
              f"|r| max={flat_sorted[-1]:.3f}, K-th={flat_sorted[-args.top_k]:.3f}, "
              f"median={flat_sorted[len(flat_sorted)//2]:.3f}")
        # Distribution of top-K across layers (sanity: which layers contribute most)
        from collections import Counter
        layer_hist = Counter(layer_idx.tolist())
        print(f"    top-K per layer: " +
              " ".join(f"L{l}={layer_hist[l]}" for l in sorted(layer_hist)))
        model = PNeuron(layer_idx, neuron_idx)
        neuron_idx_for_save = {
            "layer_idx": layer_idx.tolist(),
            "neuron_idx": neuron_idx.tolist(),
            "score_max": float(flat_sorted[-1]),
            "score_kth": float(flat_sorted[-args.top_k]),
            "score_median": float(flat_sorted[len(flat_sorted)//2]),
            "layer_hist": dict(sorted(layer_hist.items())),
        }
    else:
        # Try to pass detected dimensions; fall back to defaults for probes
        # whose __init__ doesn't accept n_layers/hidden kwargs.
        try:
            model = PROBE_REGISTRY[args.variant](n_layers=detected_n_layers, hidden=detected_hidden)
        except TypeError:
            model = PROBE_REGISTRY[args.variant]()
    model = model.to(args.device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True, collate_fn=collate)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  trainable params: {trainable_params:,}")

    best = None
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
            loss = probe_loss(step_logits, traj_logit, mask, gt,
                              variant=args.variant, pos_weight=args.pos_weight,
                              mil_alpha=args.mil_alpha, mil_beta=args.mil_beta,
                              mil_k_frac=args.mil_k_frac)
            opt.zero_grad(); loss.backward(); opt.step()
            ep_loss += loss.item(); nb += 1
        dt = time.time() - t0
        val_m = _metrics(_predict(model, val_ds, args.device)) if val_ds else None
        test_ms = {tag: _metrics(_predict(model, ds, args.device)) for tag, ds in test_dss.items()}
        history.append({"epoch": ep+1, "loss": ep_loss/max(nb,1), "val": val_m, "tests": test_ms})
        line = f"  ep {ep+1}/{args.epochs}: loss={ep_loss/max(nb,1):.4f} ({dt:.1f}s)  "
        line += f"val={val_m.get('exact_f1',0):.2f}  " if val_m else ""
        line += "  ".join(f"{tag}={m['exact_f1']:.2f}" for tag, m in test_ms.items())
        print(line, flush=True)

        # Pick best by val F1 if val exists, else by primary test (first tag)
        primary_score = val_m["exact_f1"] if val_m else next(iter(test_ms.values()))["exact_f1"]
        if best is None or primary_score > best["score"]:
            best = {"score": primary_score, "epoch": ep+1,
                    "test_preds": {tag: _predict(model, ds, args.device) for tag, ds in test_dss.items()},
                    "val_preds":  _predict(model, val_ds, args.device) if val_ds else None,
                    "val_metrics": val_m, "test_metrics": test_ms}

    train_wallclock = time.time() - t_train_start
    peak_mem_bytes = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out_payload = {
        "variant": args.variant,
        "train_files": args.train, "val_files": args.val, "test_specs": test_specs,
        "best_epoch": best["epoch"],
        "val_metrics":  best["val_metrics"],
        "test_metrics": best["test_metrics"],
        "test_preds":   best["test_preds"],
        "val_preds":    best["val_preds"],
        "history":      history,
        # Phase 4 extras
        "layer": args.layer if args.variant == "P-LayerScan" else None,
        "top_k": args.top_k if args.variant == "P-Neuron" else None,
        "neuron_selection": neuron_idx_for_save,
        "cost": {
            "trainable_params": trainable_params,
            "train_wallclock_sec": train_wallclock,
            "peak_gpu_mem_mb": peak_mem_bytes / 1024 / 1024,
            "epochs": args.epochs,
            "lr": args.lr,
            "batch_size": args.bs,
            "device": args.device,
            "n_train": len(train_ds),
        },
    }
    with open(args.out, "w") as f:
        json.dump(out_payload, f, indent=2, default=str)
    print(f"\n  saved {args.out}")
    for tag, m in best["test_metrics"].items():
        print(f"  best ep {best['epoch']}: {tag} Exact-F1={m['exact_f1']:.2f}")


if __name__ == "__main__":
    main()
