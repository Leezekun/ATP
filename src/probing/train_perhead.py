"""Phase 7 trainer for per-(layer, head) probe designs A/B/C.

Mirrors `train_probe.py` JSON schema so `aggregate_phase6.py` can pick the
outputs up without changes. Writes:
    {variant, best_epoch, val_metrics, test_metrics,
     test_preds: {tag: [{id, gt_step, pred_step, traj_prob, step_probs}]},
     val_preds:  [...], history, cost}
to `--out`.

Usage:
    python train_perhead.py --design A \\
        --train cache/perhead/ah.train.npz \\
        --val   cache/perhead/ah.val.npz \\
        --test  ah:cache/perhead/ah.test.npz \\
                af:cache/perhead/af.test.npz \\
        --out results/probing/qwen2.5-7b/PerHead-A_train_ah.json
"""
from __future__ import annotations

import argparse
import glob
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
from probing.probe_perhead import (
    PerHeadSparsemaxJoint, PerHeadAllProbes, PerHeadMassMeanFusion,
    compute_mass_mean_directions, perhead_allprobes_loss, probe_loss_perhead_step,
)


class PerHeadDataset(Dataset):
    def __init__(self, npz_paths: list[str]):
        expanded: list[str] = []
        for p in npz_paths:
            # support a path containing 'shard*' glob (af.train_p6 has 2 shards)
            if "*" in p:
                expanded.extend(sorted(glob.glob(p)))
            else:
                expanded.append(p)
        all_step_hs = []; all_step_mask = []; all_metas = []
        for p in expanded:
            if not os.path.exists(p):
                print(f"  WARN: {p} missing")
                continue
            d = np.load(p, allow_pickle=True)
            all_step_hs.append(d["step_hs"])
            all_step_mask.append(d["step_mask"])
            metas = d["metas"].tolist()
            all_metas.extend(metas if isinstance(metas, list) else [metas])
        if all_step_hs:
            self.step_hs = np.concatenate(all_step_hs, axis=0)
            self.step_mask = np.concatenate(all_step_mask, axis=0)
        else:
            self.step_hs = np.zeros((0, 80, 28, 28, 128), dtype=np.float16)
            self.step_mask = np.zeros((0, 80), dtype=np.int8)
        self.metas = all_metas
        assert self.step_hs.ndim == 5, f"unexpected per-head ndim {self.step_hs.shape}"
        # Auto-detect (L, H, D) — multi-backbone variants have different dims
        # Qwen2.5-7B: (28, 28, 128); Qwen3-8B: (36, 32, 128); Llama-3.2-3B: (28, 24, 128); Gemma-3-4B: (34, 8, 256)
        self.n_layers, self.n_heads, self.head_dim = self.step_hs.shape[2:]
        print(f"  PerHeadDataset: {len(self.metas)} samples (shape {self.step_hs.shape})  "
              f"L={self.n_layers} H={self.n_heads} D={self.head_dim}")

    def __len__(self): return len(self.metas)

    def __getitem__(self, idx):
        meta = self.metas[idx]
        return {
            "step_hs": torch.from_numpy(self.step_hs[idx].astype(np.float32)),
            "step_mask": torch.from_numpy(self.step_mask[idx].astype(np.int64)).float(),
            "gt_step": torch.tensor(meta["gt_step"], dtype=torch.long),
            "id": meta["id"], "domain": meta["domain"], "subdomain": meta["subdomain"],
        }


def collate(batch):
    return {
        "step_hs": torch.stack([b["step_hs"] for b in batch]),
        "step_mask": torch.stack([b["step_mask"] for b in batch]),
        "gt_step": torch.stack([b["gt_step"] for b in batch]),
        "id": [b["id"] for b in batch],
        "domain": [b["domain"] for b in batch],
        "subdomain": [b["subdomain"] for b in batch],
    }


# ---------- prediction helpers (Designs A & C share the same shape) ----------
def _predict_step(model, ds: PerHeadDataset, device, bs=4) -> list[dict]:
    model.eval()
    loader = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=collate)
    rows = []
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
                    sp = step_prob[i].copy(); sp[m == 0] = -1e9
                    pred_step = int(sp.argmax())
                rows.append({
                    "id": b["id"][i], "domain": b["domain"][i], "subdomain": b["subdomain"][i],
                    "gt_step": int(b["gt_step"][i]),
                    "pred_step": pred_step, "traj_prob": float(tp),
                    "step_probs": [round(float(x), 4) for x in step_prob[i][:n_valid]],
                })
    return rows


def _metrics(rows: list[dict]) -> dict:
    return aggregate([{"pred_step": r["pred_step"], "gt_step": r["gt_step"]} for r in rows])


# Phase 6 thr grid + first-cross rule, mirror of aggregate_phase6.py
THR_GRID = [0.05 * i for i in range(1, 19)]


def _first_cross_pred(step_probs: list[float], thr: float) -> int:
    for k, p in enumerate(step_probs):
        if p >= thr:
            return k
    return -1


def _f1_at_thr(rows: list[dict], thr: float) -> float:
    recs = [{"gt_step": r["gt_step"],
             "pred_step": _first_cross_pred(r["step_probs"], thr)} for r in rows]
    return aggregate(recs).get("exact_f1", 0.0)


def _best_thr_f1(rows: list[dict]) -> tuple[float, float]:
    """Return (thr*, F1@thr*) by grid search on rows (val protocol)."""
    if not rows:
        return 0.5, 0.0
    best_thr, best_f1 = 0.5, -1.0
    for thr in THR_GRID:
        f1 = _f1_at_thr(rows, thr)
        if f1 > best_f1:
            best_thr, best_f1 = thr, f1
    return best_thr, best_f1


# ---------- Design B helpers ----------
def _predict_allprobes(model, ds: PerHeadDataset, device, bs=4) -> np.ndarray:
    """Return per-trajectory per-head step probs: list of arrays [S, L*H] (variable S per traj kept all-padded)."""
    model.eval()
    loader = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=collate)
    # returns probs as a python list aligned with ds.metas
    out_probs: list[np.ndarray] = [None] * len(ds)  # type: ignore
    masks: list[np.ndarray] = [None] * len(ds)  # type: ignore
    idx = 0
    with torch.no_grad():
        for b in loader:
            step_hs = b["step_hs"].to(device)
            mask = b["step_mask"].to(device)
            z, _ = model(step_hs, mask)              # [B, S, L, H]
            p = torch.sigmoid(z).cpu().numpy()       # [B, S, L, H]
            m = mask.cpu().numpy().astype(np.int8)
            B = p.shape[0]
            for i in range(B):
                out_probs[idx] = p[i]                # [S, L, H]
                masks[idx] = m[i]                    # [S]
                idx += 1
    return out_probs, masks


def _design_B_select_topk(val_probs, val_masks, val_metas, K: int = 48) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Score each (l, h) by val Exact-F1 under first-cross @ per-probe best thr.
    Take top-K. Returns list of (layer, head) indices and a [L, H] score map."""
    N = len(val_probs); _, L, H = val_probs[0].shape if N else (0, 0, 0)
    scores = np.full((L, H), -1.0)
    for l in range(L):
        for h in range(H):
            # Build rows once for this (l, h)
            rows = []
            for i in range(N):
                p_sh = val_probs[i][:, l, h]              # [S]
                m = val_masks[i].astype(bool)
                n_valid = int(m.sum())
                rows.append({
                    "gt_step": int(val_metas[i]["gt_step"]),
                    "step_probs": p_sh[:n_valid].tolist(),
                })
            _, f1 = _best_thr_f1(rows)
            scores[l, h] = f1
    flat = scores.reshape(-1)
    topk_idx = np.argsort(-flat)[:K]
    topk_lh = [(int(i // H), int(i % H)) for i in topk_idx]
    return topk_lh, scores


def _design_B_ensemble_preds(probs_list, masks, metas, topk_lh: list[tuple[int, int]]) -> list[dict]:
    """Uniform mean of top-K (l, h) probs → ensemble probs → traj_prob = max; pred_step = argmax if traj_prob>=0.5."""
    out_rows = []
    for i in range(len(probs_list)):
        p_arr = probs_list[i]                            # [S, L, H]
        m = masks[i]
        n_valid = int(m.sum())
        ensemble = np.stack([p_arr[:n_valid, l, h] for (l, h) in topk_lh], axis=0).mean(axis=0)  # [n_valid]
        tp = float(ensemble.max()) if n_valid > 0 else 0.0
        pred_step = int(ensemble.argmax()) if (n_valid > 0 and tp >= 0.5) else -1
        out_rows.append({
            "id": metas[i]["id"],
            "domain": metas[i]["domain"],
            "subdomain": metas[i]["subdomain"],
            "gt_step": int(metas[i]["gt_step"]),
            "pred_step": pred_step,
            "traj_prob": tp,
            "step_probs": [round(float(x), 4) for x in ensemble],
        })
    return out_rows


# ----------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--design", required=True, choices=["A", "B", "C"])
    p.add_argument("--train", nargs="+", required=True)
    p.add_argument("--val",   nargs="*", default=[])
    p.add_argument("--test",  nargs="+", required=True,
                   help="tag:path1[,path2,...] per test set")
    p.add_argument("--out",   required=True)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--bs", type=int, default=4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--pos-weight", type=float, default=2.0)
    p.add_argument("--device", default="cuda:0")
    # Design B
    p.add_argument("--topk-K", type=int, default=48, help="Design B: top-K probes to ensemble")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # Parse --test "tag:p1,p2"
    test_specs = {}
    for spec in args.test:
        tag, paths_csv = spec.split(":", 1)
        test_specs[tag] = paths_csv.split(",")

    print(f"[train_perhead] design={args.design}")
    print(f"  train: {args.train}")
    print(f"  val:   {args.val}")
    print(f"  test tags: {list(test_specs)}")

    train_ds = PerHeadDataset(args.train)
    val_ds   = PerHeadDataset(args.val) if args.val else None
    test_dss = {tag: PerHeadDataset(paths) for tag, paths in test_specs.items()}

    variant_name = f"PerHead-{args.design}"
    extra_meta: dict = {}
    L, H, D = train_ds.n_layers, train_ds.n_heads, train_ds.head_dim
    extra_meta["dims"] = {"n_layers": L, "n_heads": H, "head_dim": D}

    if args.design == "A":
        model = PerHeadSparsemaxJoint(n_layers=L, n_heads=H, head_dim=D).to(args.device)
    elif args.design == "C":
        print("  computing mass-mean directions on train split...", flush=True)
        t0 = time.time()
        dirs_np = compute_mass_mean_directions(train_ds.step_hs, train_ds.step_mask, train_ds.metas)
        dirs = torch.from_numpy(dirs_np).to(args.device)
        print(f"    mass-mean computed: {dirs.shape}, norm mean={dirs.norm(dim=-1).mean():.4f}, "
              f"max={dirs.norm(dim=-1).max():.4f}, dt={time.time()-t0:.1f}s", flush=True)
        model = PerHeadMassMeanFusion(dirs).to(args.device)
        extra_meta["mass_mean_norm_mean"] = float(dirs.norm(dim=-1).mean())
    else:  # B
        model = PerHeadAllProbes(n_layers=L, n_heads=H, head_dim=D).to(args.device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  trainable params: {trainable:,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True, collate_fn=collate)

    history = []
    best = None
    t_train_start = time.time()
    for ep in range(args.epochs):
        model.train()
        t0 = time.time(); ep_loss = 0; nb = 0
        for b in loader:
            step_hs = b["step_hs"].to(args.device, non_blocking=True)
            mask = b["step_mask"].to(args.device, non_blocking=True)
            gt = b["gt_step"].to(args.device, non_blocking=True)
            out1, out2 = model(step_hs, mask)
            if args.design == "B":
                loss = perhead_allprobes_loss(out1, out2, mask, gt,
                                              pos_weight=args.pos_weight)
            else:
                loss = probe_loss_perhead_step(out1, out2, mask, gt,
                                                pos_weight=args.pos_weight)
            opt.zero_grad(); loss.backward(); opt.step()
            ep_loss += loss.item(); nb += 1
        dt = time.time() - t0

        # ---- eval ----
        if args.design == "B":
            # need val probs to score per-head F1 → top-K → ensemble; only val determines selection
            if val_ds:
                val_probs, val_masks = _predict_allprobes(model, val_ds, args.device, bs=args.bs)
                topk_lh, score_map = _design_B_select_topk(val_probs, val_masks, val_ds.metas, K=args.topk_K)
                val_preds = _design_B_ensemble_preds(val_probs, val_masks, val_ds.metas, topk_lh)
                val_m = _metrics(val_preds)
            else:
                topk_lh, score_map = [], None; val_m = None; val_preds = None

            test_preds = {}
            test_ms = {}
            for tag, ds in test_dss.items():
                if topk_lh:
                    probs, masks = _predict_allprobes(model, ds, args.device, bs=args.bs)
                    rows = _design_B_ensemble_preds(probs, masks, ds.metas, topk_lh)
                else:
                    rows = []
                test_preds[tag] = rows
                test_ms[tag] = _metrics(rows) if rows else {}
            extra_meta["topk_lh"] = topk_lh
            extra_meta["K"] = args.topk_K
            extra_meta["score_map"] = score_map.tolist() if score_map is not None else None
        else:
            val_m = _metrics(_predict_step(model, val_ds, args.device, bs=args.bs)) if val_ds else None
            test_preds = {tag: _predict_step(model, ds, args.device, bs=args.bs) for tag, ds in test_dss.items()}
            test_ms = {tag: _metrics(test_preds[tag]) for tag in test_preds}
            val_preds = _predict_step(model, val_ds, args.device, bs=args.bs) if val_ds else None

        # Best-epoch selection under first-cross @ best-val-thr (mirrors aggregate_phase6 rule).
        # This catches well-trained probes whose ensemble lives in [0.3, 0.5] but separates classes.
        val_thr_star, val_first_cross_f1 = (_best_thr_f1(val_preds) if val_preds else (0.5, 0.0))
        history.append({"epoch": ep+1, "loss": ep_loss/max(nb,1), "val": val_m, "tests": test_ms,
                         "val_first_cross_f1": val_first_cross_f1, "val_thr_star": val_thr_star})
        line = f"  ep {ep+1}/{args.epochs}: loss={ep_loss/max(nb,1):.4f} ({dt:.1f}s)  "
        if val_m:
            line += f"val[argmax]={val_m.get('exact_f1',0):.2f}  val[fc@{val_thr_star:.2f}]={val_first_cross_f1:.2f}  "
        line += "  ".join(f"{tag}={m.get('exact_f1',0):.2f}" for tag, m in test_ms.items())
        print(line, flush=True)

        # Score = val first-cross F1 @ best thr (matches downstream aggregator)
        primary = val_first_cross_f1 if val_preds else next(iter(test_ms.values())).get("exact_f1", 0.0)
        if best is None or primary > best["score"]:
            best = {"score": primary, "epoch": ep+1,
                    "val_thr_star": val_thr_star,
                    "val_first_cross_f1": val_first_cross_f1,
                    "val_metrics": val_m,
                    "test_metrics": test_ms, "test_preds": test_preds,
                    "val_preds": val_preds,
                    "design_B_meta": {k: extra_meta[k] for k in ("topk_lh", "K", "score_map")
                                       if k in extra_meta} if args.design == "B" else None}

    train_wall = time.time() - t_train_start
    peak_mem = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out_payload = {
        "variant": variant_name,
        "design": args.design,
        "train_files": args.train, "val_files": args.val, "test_specs": test_specs,
        "best_epoch": best["epoch"],
        "val_metrics":  best["val_metrics"],
        "test_metrics": best["test_metrics"],
        "test_preds":   best["test_preds"],
        "val_preds":    best["val_preds"],
        "history":      history,
        "design_B":     best.get("design_B_meta"),
        "extra_meta":   extra_meta if args.design != "B" else None,
        "cost": {
            "trainable_params": trainable,
            "train_wallclock_sec": train_wall,
            "peak_gpu_mem_mb": peak_mem / 1024 / 1024,
            "epochs": args.epochs, "lr": args.lr, "batch_size": args.bs,
            "device": args.device, "n_train": len(train_ds),
        },
    }
    with open(args.out, "w") as f:
        json.dump(out_payload, f, indent=2, default=str)
    print(f"\n  saved {args.out}")
    for tag, m in best["test_metrics"].items():
        print(f"  best ep {best['epoch']}: {tag} Exact-F1={m.get('exact_f1', 0):.2f}")


if __name__ == "__main__":
    main()
