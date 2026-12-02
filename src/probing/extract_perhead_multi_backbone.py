"""GT4 — Multi-backbone per-head extractor.

Adapted from extract_hidden_perhead_qwen_native.py to use render_multi_backbone
for 4 backbones (Qwen2.5-7B / Qwen3-8B / Llama3.2-3B / Gemma3-4b).

Cache shape: [N, max_steps, n_layers, n_heads, head_dim] per backbone (dims vary).
Downstream PerHead-A training works unchanged because train_probe.py auto-detects.

NOTE: Llama 3.2 and Gemma 3 use Grouped-Query Attention (GQA) with kv_heads < n_heads.
For our per-head extraction (capturing o_proj input which is shape [B, S, n_heads * head_dim]),
this is unaffected — we always get n_attention_heads × head_dim slices.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "src")
from af_compat.render_multi_backbone import render_backbone, BACKBONE_CONFIG


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input_jsonl")
    p.add_argument("output_npz")
    p.add_argument("--backbone", required=True, choices=list(BACKBONE_CONFIG.keys()))
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--shard", type=str, default="0/1")
    p.add_argument("--max-len", type=int, default=40000)
    p.add_argument("--max-steps", type=int, default=80)
    args = p.parse_args()

    cfg_bb = BACKBONE_CONFIG[args.backbone]
    MODEL = cfg_bb["model_id"]
    shard_i, shard_n = map(int, args.shard.split("/"))
    torch.cuda.set_device(args.gpu)
    device = f"cuda:{args.gpu}"

    from transformers import AutoTokenizer, AutoModel, AutoConfig
    print(f"[perhead-mb] model={MODEL} backbone={args.backbone} gpu={args.gpu} shard={shard_i}/{shard_n}", flush=True)
    cfg = AutoConfig.from_pretrained(MODEL)
    # Gemma3Config nests its text-tower fields under .text_config
    inner = getattr(cfg, "text_config", cfg)
    n_layers = getattr(inner, "num_hidden_layers", getattr(cfg, "num_hidden_layers", None))
    n_heads = getattr(inner, "num_attention_heads", getattr(cfg, "num_attention_heads", None))
    hidden = getattr(inner, "hidden_size", getattr(cfg, "hidden_size", None))
    # head_dim may be specified explicitly (Gemma3: head_dim=256, not hidden/num_heads=320)
    head_dim = getattr(inner, "head_dim", None) or getattr(cfg, "head_dim", None) or (hidden // n_heads)
    print(f"  n_layers={n_layers} n_heads={n_heads} head_dim={head_dim} hidden={hidden}")

    tok = AutoTokenizer.from_pretrained(MODEL)
    native = getattr(inner, "max_position_embeddings", getattr(cfg, "max_position_embeddings", 32768))
    if args.max_len > native and args.backbone in ("qwen25-7b", "qwen3-8b"):
        factor = max(1.25, args.max_len / native)
        # transformers 5.x format with rope_type
        cfg.rope_scaling = {"rope_type": "yarn", "factor": factor,
                            "original_max_position_embeddings": native,
                            "rope_theta": getattr(inner, "rope_theta", getattr(cfg, "rope_theta", 1000000.0))}
        print(f"  YaRN rope_scaling factor={factor:.2f}")
    model = AutoModel.from_pretrained(
        MODEL, config=cfg, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": device},
    )
    model.eval()

    perhead_buf: list[torch.Tensor] = []
    def _make_pre_hook():
        def _pre_hook(_mod, inp):
            perhead_buf.append(inp[0].detach())
        return _pre_hook

    # Locate layers (varies by architecture)
    if hasattr(model, "layers"):
        layers = model.layers
    elif hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = model.model.layers
    elif hasattr(model, "language_model"):
        # Gemma3: nested under .language_model
        lm = model.language_model
        layers = getattr(lm, "layers", None) or getattr(getattr(lm, "model", None), "layers", None)
        if layers is None:
            raise RuntimeError(f"Gemma3 path: cannot find .layers under .language_model on {type(model).__name__}")
    else:
        raise RuntimeError(f"Cannot find .layers on model type {type(model).__name__}")

    for layer in layers:
        layer.self_attn.o_proj.register_forward_pre_hook(_make_pre_hook())
    print(f"  per-head pre-hooks registered on {len(layers)} o_proj modules", flush=True)

    recs = [json.loads(l) for l in open(args.input_jsonl)]
    recs = [r for i, r in enumerate(recs) if i % shard_n == shard_i]
    print(f"  loaded {len(recs)} records (shard {shard_i}/{shard_n})", flush=True)

    metas, step_hs_list, step_mask_list = [], [], []
    skipped = skipped_no_step_end = 0
    t0 = time.time()
    for ri, rec in enumerate(recs):
        n_steps = len(rec["turns"])
        if n_steps == 0 or n_steps > args.max_steps:
            skipped += 1; continue
        try:
            text, step_end_indices, render_meta = render_backbone(rec, tok, args.backbone)
        except Exception as e:
            print(f"    [warn] render failed for {rec.get('id')}: {e}", flush=True)
            skipped += 1; continue

        enc = tok(text, return_tensors="pt", add_special_tokens=False,
                  truncation=True, max_length=args.max_len)
        ids = enc["input_ids"].to(device)
        seq_len = ids.shape[1]
        if seq_len >= args.max_len:
            skipped += 1; continue

        clamped = []
        n_invalid = 0
        for idx in step_end_indices:
            if idx < 0 or idx >= seq_len:
                clamped.append(min(seq_len - 1, max(0, idx if idx >= 0 else seq_len - 1)))
                n_invalid += 1
            else:
                clamped.append(idx)
        if n_invalid > 0 and n_invalid == n_steps:
            skipped_no_step_end += 1; continue

        perhead_buf.clear()
        with torch.no_grad():
            _ = model(input_ids=ids, output_hidden_states=False, use_cache=False)
        stacked = torch.stack([t[0] for t in perhead_buf], dim=0)  # [L, S, H*D]
        ph = stacked.view(n_layers, seq_len, n_heads, head_dim)

        gathered = ph[:, clamped, :, :].permute(1, 0, 2, 3).contiguous()
        gathered_np = gathered.cpu().to(torch.float16).numpy()
        # Sanitize potential overflow on Gemma 3 (large residual stream)
        np.nan_to_num(gathered_np, nan=0.0, posinf=6.5e4, neginf=-6.5e4, copy=False)

        padded = np.zeros((args.max_steps, n_layers, n_heads, head_dim), dtype=np.float16)
        padded[:n_steps] = gathered_np
        mask = np.zeros(args.max_steps, dtype=np.int8)
        mask[:n_steps] = 1

        step_hs_list.append(padded); step_mask_list.append(mask)
        metas.append({
            "id": rec["id"], "domain": rec["domain"], "subdomain": rec["subdomain"],
            "split": rec["split"], "gt_step": rec["gt_step"], "n_steps": n_steps,
            "step_labels": rec.get("step_labels"),
            "render_meta": render_meta,
        })

        if (ri + 1) % 25 == 0:
            elapsed = time.time() - t0; rate = (ri + 1) / elapsed
            eta = (len(recs) - ri - 1) / max(rate, 1e-6)
            print(f"    {ri+1}/{len(recs)}  {rate:.2f} traj/s  eta={eta:.0f}s", flush=True)

    print(f"  done {len(metas)} kept, {skipped} max-len, {skipped_no_step_end} no-step-end, dt={time.time()-t0:.1f}s",
          flush=True)
    os.makedirs(os.path.dirname(args.output_npz) or ".", exist_ok=True)
    np.savez_compressed(
        args.output_npz,
        step_hs=np.stack(step_hs_list) if step_hs_list else np.zeros((0, args.max_steps, n_layers, n_heads, head_dim), dtype=np.float16),
        step_mask=np.stack(step_mask_list) if step_mask_list else np.zeros((0, args.max_steps), dtype=np.int8),
        metas=np.array(metas, dtype=object),
    )
    print(f"  saved {args.output_npz}", flush=True)


if __name__ == "__main__":
    main()
