"""train.py —  probe trainer with AF official metric reporting.

Differences from train_prev.py:
- Reports BOTH  stricter F1 (legacy) AND AF official Exact-F1 (paper-grade)
  for cross-check during transition. Paper figures use af_official.
- Optional --label-scheme flag to override  BIO-3w default with:
    bio_3w (default, =  HeadDner)
    binary_mask  (n_tags=2, post-decisive MASKED in loss)
    binary_propagate (n_tags=2, post-decisive labeled UNSAFE)
- Optional --arch flag to swap backbones:
    ptxhead (default, =  cross-step Transformer)
    linear  (per-step Linear, no cross-step interaction)
    gru     (1-layer GRU sequential)
    perhead (TODO; placeholder)
- Capacity flags --proj, --n-tx-layers, --n-heads for A4b sweep.

CLI design: superset of train_prev.py args. Defaults reproduce the default cell.
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, "src")
from probing.train_prev import HSDataset, collate, _predict, compute_prior_logit
from probing.heads import HEAD_REGISTRY, LOSS_REGISTRY, PTxBackbone, attn_pool
from af_compat.metrics import aggregate as aggregate_stricter
sys.path.insert(0, ".")
from src.eval.af_metrics_official import aggregate as aggregate_af_official


# ----- Linear and GRU backbones for A4a arch sweep -----

class LinearBackbone(nn.Module):
    """Per-step linear backbone: layer features → proj → MLP, no cross-step.

    Output shape [B, S, out_dim] same as PTxBackbone.
    """
    def __init__(self, n_layers=28, hidden=3584, proj=128, layer_start=1, **kw):
        super().__init__()
        self.proj_layer = nn.Linear(hidden, proj)
        self.norm = nn.LayerNorm(proj)
        self.bottleneck = nn.Linear(n_layers * proj, proj * 2)
        # MLP for per-step processing
        self.mlp = nn.Sequential(
            nn.Linear(proj * 2, proj * 4),
            nn.GELU(),
            nn.Linear(proj * 4, proj * 2),
        )
        self.norm2 = nn.LayerNorm(proj * 2)
        self.n_layers = n_layers
        self.layer_start = layer_start
        self.out_dim = proj * 2

    def forward(self, step_hs, step_mask):
        x = step_hs[:, :, self.layer_start:self.layer_start + self.n_layers, :]
        e = self.norm(self.proj_layer(x))
        tok = self.bottleneck(e.flatten(2, 3))
        h = self.norm2(self.mlp(tok) + tok)
        return h


class GRUBackbone(nn.Module):
    """1-layer GRU over step features. Sequence-aware but cheaper than transformer.

    Supports causal (uni-GRU, default) or bidir (bi-GRU) via causal flag.
    """
    def __init__(self, n_layers=28, hidden=3584, proj=128, layer_start=1, causal=True, **kw):
        super().__init__()
        self.proj_layer = nn.Linear(hidden, proj)
        self.norm = nn.LayerNorm(proj)
        self.bottleneck = nn.Linear(n_layers * proj, proj * 2)
        self.gru = nn.GRU(proj * 2, proj * 2, num_layers=1, batch_first=True,
                          bidirectional=(not causal))
        self.out_dim = proj * 2 * (1 if causal else 2)
        self.norm2 = nn.LayerNorm(self.out_dim)
        self.n_layers = n_layers
        self.layer_start = layer_start
        self.causal = causal

    def forward(self, step_hs, step_mask):
        x = step_hs[:, :, self.layer_start:self.layer_start + self.n_layers, :]
        e = self.norm(self.proj_layer(x))
        tok = self.bottleneck(e.flatten(2, 3))
        h, _ = self.gru(tok)
        return self.norm2(h)


class LogRegBackbone(nn.Module):
    """Pure per-step linear probe: pass the (single-layer) features straight through,
    so the head reduces to one Linear(hidden -> n_tags). No cross-step interaction,
    no MLP/transformer — params = hidden * n_tags only. Inherently causal (each step
    classified from its own features). Tests whether the features *linearly* encode
    failure (SAERL-style SGD-on-SAE-features probing)."""
    def __init__(self, n_layers=1, hidden=3584, proj=128, layer_start=0, **kw):
        super().__init__()
        self.n_layers = n_layers
        self.layer_start = layer_start
        self.out_dim = hidden * n_layers

    def forward(self, step_hs, step_mask):
        x = step_hs[:, :, self.layer_start:self.layer_start + self.n_layers, :]
        return x.flatten(2, 3)   # [B, S, n_layers*hidden]


# ----- Head with configurable arch + label scheme -----

class FailureProbeHead(nn.Module):
    """ head: configurable arch (ptxhead/linear/gru) + configurable label scheme.

    Label scheme determines n_tags:
      bio_3w        → 3 (O=0, B=1, I=2)
      binary_mask   → 2 (O=0, UNSAFE=1); post-decisive MASKED in loss
      binary_propagate → 2 (O=0, UNSAFE=1); post-decisive labeled UNSAFE
    """
    def __init__(self, arch="ptxhead", label_scheme="bio_3w",
                 n_layers=28, hidden=3584, proj=128, n_heads=4, n_tx_layers=4,
                 dropout=0.1, layer_start=1, causal=False):
        super().__init__()
        self.label_scheme = label_scheme
        self.n_tags = 3 if label_scheme == "bio_3w" else 2
        if arch == "ptxhead":
            self.backbone = PTxBackbone(n_layers=n_layers, hidden=hidden, proj=proj,
                                        n_heads=n_heads, n_tx_layers=n_tx_layers,
                                        dropout=dropout, layer_start=layer_start, causal=causal)
        elif arch == "linear":
            self.backbone = LinearBackbone(n_layers=n_layers, hidden=hidden, proj=proj,
                                           layer_start=layer_start)
        elif arch == "gru":
            self.backbone = GRUBackbone(n_layers=n_layers, hidden=hidden, proj=proj,
                                        layer_start=layer_start, causal=causal)
        elif arch == "logreg":
            self.backbone = LogRegBackbone(n_layers=n_layers, hidden=hidden,
                                           proj=proj, layer_start=layer_start)
        else:
            raise ValueError(f"unsupported arch={arch}")
        D = self.backbone.out_dim
        self.tag_head = nn.Linear(D, self.n_tags)
        # B_idx = 1 for both binary (UNSAFE=1) and bio_3w (B=1)
        self.B_idx = 1

    def forward(self, step_hs, step_mask):
        h = self.backbone(step_hs, step_mask)
        tag_logits = self.tag_head(h)
        # Inference compatibility: step_logits = log(p_B / p_O), traj_logit = max step_logits
        step_log = torch.log_softmax(tag_logits, dim=-1)
        if self.n_tags == 2:
            log_p_O = step_log[..., 0]
            log_p_B = step_log[..., 1]
        else:  # bio_3w: O=0, B=1, I=2
            log_p_O = step_log[..., 0]
            log_p_B = step_log[..., 1]
        bo_logit = log_p_B - log_p_O
        bo_logit_masked = bo_logit.masked_fill(step_mask == 0, -1e9)
        traj_logit = bo_logit_masked.max(dim=1).values
        return {"step_logits": bo_logit, "traj_logit": traj_logit, "tag_logits": tag_logits}


def failure_probe_loss(out, step_mask, gt_step, label_scheme="bio_3w", **kw):
    """ loss with configurable label scheme."""
    tag_logits = out["tag_logits"]   # [B, S, n_tags]
    B, S, n_tags = tag_logits.shape
    target = torch.full((B, S), -100, dtype=torch.long, device=tag_logits.device)
    is_unsafe = (gt_step >= 0)
    # Per-scheme target assignment
    for b in range(B):
        valid_S = int(step_mask[b].sum().item())
        if is_unsafe[b]:
            k = int(gt_step[b].item())
            if 0 <= k < valid_S:
                if label_scheme == "bio_3w":
                    target[b, :k] = 0      # O
                    target[b, k] = 1       # B
                    target[b, k+1:valid_S] = 2  # I
                elif label_scheme == "binary_mask":
                    target[b, :k] = 0      # O / SAFE
                    target[b, k] = 1       # UNSAFE
                    # post-decisive stays at -100 (MASKED)
                elif label_scheme == "binary_propagate":
                    target[b, :k] = 0      # O / SAFE
                    target[b, k:valid_S] = 1  # UNSAFE (incl. post-decisive)
        else:
            # Safe traj: all valid steps → O / SAFE
            target[b, :valid_S] = 0
    ce = F.cross_entropy(tag_logits.permute(0, 2, 1), target, ignore_index=-100)
    return ce


def _failure_probe_predict(model, ds, device, batch_size=8):
    """Inference: argmax per step → first B/UNSAFE → pred_step."""
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
    rows = []
    with torch.no_grad():
        for b in loader:
            step_hs = b["step_hs"].to(device)
            mask = b["step_mask"].to(device)
            out = model(step_hs, mask)
            tag_logits = out["tag_logits"]   # [B, S, n_tags]
            preds = tag_logits.argmax(dim=-1)   # [B, S]
            # For each traj, find first step where pred == B_idx (= 1)
            for bi in range(preds.shape[0]):
                valid_S = int(mask[bi].sum().item())
                pred_step = -1
                for s in range(valid_S):
                    if int(preds[bi, s].item()) == 1:   # B / UNSAFE
                        pred_step = s
                        break
                rows.append({
                    "id": b["id"][bi],
                    "domain": b["domain"][bi],
                    "gt_step": int(b["gt_step"][bi]),
                    "pred_step": pred_step,
                })
    return rows


def main():
    p = argparse.ArgumentParser()
    # arch + label
    p.add_argument("--arch", default="ptxhead", choices=["ptxhead", "linear", "gru", "logreg"])
    p.add_argument("--label-scheme", default="bio_3w",
                   choices=["bio_3w", "binary_mask", "binary_propagate"])
    # capacity
    p.add_argument("--proj", type=int, default=128)
    p.add_argument("--n-tx-layers", type=int, default=4)
    p.add_argument("--n-heads", type=int, default=4)
    # data + train hyperparams (mirror train_prev)
    p.add_argument("--train", nargs="+", required=True)
    p.add_argument("--test",  nargs="+", required=True, help="tag:path[,path2]")
    p.add_argument("--out",   required=True)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--layer-start", type=int, default=1)
    p.add_argument("--n-layers-override", type=int, default=-1)
    p.add_argument("--causal", action="store_true")
    args = p.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()

    test_specs = {}
    for spec in args.test:
        tag, paths = spec.split(":", 1)
        test_specs[tag] = paths.split(",")

    print(f"[train] arch={args.arch}  label-scheme={args.label_scheme}  "
          f"proj={args.proj}  n_tx_layers={args.n_tx_layers}  causal={args.causal}")

    train_ds = HSDataset(args.train)
    test_dss = {tag: HSDataset(paths) for tag, paths in test_specs.items()}

    detected_n_layers = int(train_ds.step_hs.shape[2]) - 1
    detected_hidden   = int(train_ds.step_hs.shape[3])
    n_layers_used = args.n_layers_override if args.n_layers_override > 0 else detected_n_layers

    model = FailureProbeHead(arch=args.arch, label_scheme=args.label_scheme,
                   n_layers=n_layers_used, hidden=detected_hidden,
                   proj=args.proj, n_heads=args.n_heads, n_tx_layers=args.n_tx_layers,
                   layer_start=args.layer_start, causal=args.causal).to(args.device)
    n_params = sum(pp.numel() for pp in model.parameters() if pp.requires_grad)
    print(f"  trainable params: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True, collate_fn=collate)

    history = []
    best = None
    t_start = time.time()
    for ep in range(args.epochs):
        model.train()
        t0 = time.time(); ep_loss = 0.0; nb = 0
        for b in loader:
            step_hs = b["step_hs"].to(args.device)
            mask = b["step_mask"].to(args.device)
            gt = b["gt_step"].to(args.device)
            out = model(step_hs, mask)
            loss = failure_probe_loss(out, mask, gt, label_scheme=args.label_scheme)
            opt.zero_grad(); loss.backward(); opt.step()
            ep_loss += float(loss.item()); nb += 1
        dt = time.time() - t0

        test_preds_ep = {}
        test_ms_af = {}
        test_ms = {}
        for tag, ds in test_dss.items():
            tp = _failure_probe_predict(model, ds, args.device)
            test_preds_ep[tag] = tp
            test_ms_af[tag] = aggregate_af_official(tp)
            test_ms[tag] = aggregate_stricter([{"pred_step": r["pred_step"], "gt_step": r["gt_step"]} for r in tp])

        history.append({
            "epoch": ep+1, "loss": ep_loss/max(nb,1),
            "test_af_f1": {tag: m["exact_f1"] for tag, m in test_ms_af.items()},
            "test_f1": {tag: m["exact_f1"] for tag, m in test_ms.items()},
        })
        line = f"  ep {ep+1}/{args.epochs}: loss={ep_loss/max(nb,1):.4f} ({dt:.1f}s)  "
        line += "  ".join(f"{tag}=af{m['exact_f1']:.2f}/v6{test_ms[tag]['exact_f1']:.2f}"
                          for tag, m in test_ms_af.items())
        print(line, flush=True)

        # Always pick last epoch (consistent with the last-epoch-pick default; no val)
        best = {"epoch": ep+1,
                "test_preds": test_preds_ep,
                "test_metrics_af": test_ms_af,
                "test_metrics": test_ms}

    wall = time.time() - t_start
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    payload = {
        "arch": args.arch, "label_scheme": args.label_scheme,
        "proj": args.proj, "n_tx_layers": args.n_tx_layers, "n_heads": args.n_heads,
        "layer_start": args.layer_start, "n_layers_override": args.n_layers_override,
        "causal": args.causal,
        "train_files": args.train, "test_specs": test_specs,
        "best_epoch": best["epoch"],
        "test_metrics_af": best["test_metrics_af"],
        "test_metrics": best["test_metrics"],
        "test_preds": best["test_preds"],
        "history": history,
        "cost": {
            "trainable_params": n_params,
            "train_wallclock_sec": wall,
            "peak_gpu_mem_mb": (torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0) / 1024 / 1024,
            "epochs": args.epochs, "lr": args.lr, "bs": args.bs, "seed": args.seed,
        },
    }
    json.dump(payload, open(args.out, "w"), indent=2, default=str)
    print(f"\n  saved {args.out}")
    for tag, m in best["test_metrics_af"].items():
        print(f"  best ep {best['epoch']}: {tag} AF-F1={m['exact_f1']:.2f}  (stricter {best['test_metrics'][tag]['exact_f1']:.2f})")


if __name__ == "__main__":
    main()
