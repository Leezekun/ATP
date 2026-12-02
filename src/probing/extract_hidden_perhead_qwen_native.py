"""Phase 7.x: per-(layer, head) extraction using Qwen2.5-7B-Instruct's NATIVE
chat format.

Differences vs extract_hidden_perhead.py (the original Step-k format extractor):
- Uses `af_compat.render_qwen_native.render_qwen_native` (not `render_messages`)
- Step-end token positions come from the renderer's `step_end_indices` (one
  per ORIGINAL turn, pointing to the `<|im_end|>` token id 151645 closing
  that turn's chat message)
- No regex-based step-boundary detection (no Step-k wrapper to parse)
- Cache shape is unchanged: [N, max_steps, n_layers=28, n_heads=28, head_dim=128]
  so downstream PerHead-A/B/C training scripts work unchanged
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
from af_compat.render_qwen_native import render_qwen_native, IM_END_TOKEN_ID

MODEL = "Qwen/Qwen2.5-7B-Instruct"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input_jsonl")
    p.add_argument("output_npz")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--shard", type=str, default="0/1")
    p.add_argument("--max-len", type=int, default=40000,
                   help="option B: 40000 tokens; YaRN rope_scaling enabled if > Qwen native 32K")
    p.add_argument("--max-steps", type=int, default=80)
    args = p.parse_args()

    shard_i, shard_n = map(int, args.shard.split("/"))
    torch.cuda.set_device(args.gpu)
    device = f"cuda:{args.gpu}"

    from transformers import AutoTokenizer, AutoModel, AutoConfig
    print(f"[extract_perhead_qwen_native] model={MODEL} gpu={args.gpu} "
          f"shard={shard_i}/{shard_n}", flush=True)
    cfg = AutoConfig.from_pretrained(MODEL)
    n_layers = cfg.num_hidden_layers
    n_heads = cfg.num_attention_heads
    hidden = cfg.hidden_size
    head_dim = hidden // n_heads
    print(f"  n_layers={n_layers} n_heads={n_heads} head_dim={head_dim} hidden={hidden}")

    tok = AutoTokenizer.from_pretrained(MODEL)
    native = getattr(cfg, "max_position_embeddings", 32768)
    if args.max_len > native:
        factor = max(1.25, args.max_len / native)
        cfg.rope_scaling = {"type": "yarn", "factor": factor,
                            "original_max_position_embeddings": native}
        print(f"  enabling YaRN rope_scaling: factor={factor:.2f}  "
              f"(native={native} → {int(native*factor)})", flush=True)
    model = AutoModel.from_pretrained(
        MODEL,
        config=cfg,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": device},
    )
    model.eval()

    # Hook each layer's self_attn.o_proj INPUT to capture per-head concat
    # [B, S, n_heads * head_dim]
    perhead_buf: list[torch.Tensor] = []

    def _make_pre_hook():
        def _pre_hook(_mod, inp):
            perhead_buf.append(inp[0].detach())
        return _pre_hook

    for layer in model.layers:
        layer.self_attn.o_proj.register_forward_pre_hook(_make_pre_hook())
    print(f"  per-head pre-hooks registered on {len(model.layers)} o_proj modules")

    recs = [json.loads(l) for l in open(args.input_jsonl)]
    recs = [r for i, r in enumerate(recs) if i % shard_n == shard_i]
    print(f"  loaded {len(recs)} records (shard {shard_i}/{shard_n})")

    metas: list[dict] = []
    step_hs_list: list[np.ndarray] = []
    step_mask_list: list[np.ndarray] = []

    skipped = 0
    skipped_no_step_end = 0
    t0 = time.time()
    for ri, rec in enumerate(recs):
        n_steps = len(rec["turns"])
        if n_steps == 0 or n_steps > args.max_steps:
            skipped += 1; continue

        # Render in Qwen native format; renderer returns step_end token indices
        # per ORIGINAL turn (pointing at <|im_end|> of that turn's message).
        try:
            text, step_end_indices, render_meta = render_qwen_native(rec, tok)
        except Exception as e:
            print(f"    [warn] render failed for {rec.get('id')}: {e}", flush=True)
            skipped += 1; continue

        enc = tok(text, return_tensors="pt", add_special_tokens=False,
                  truncation=True, max_length=args.max_len)
        ids = enc["input_ids"].to(device)
        seq_len = ids.shape[1]
        if seq_len >= args.max_len:
            skipped += 1; continue

        # Clamp step-end indices to seq_len (after truncation some might be lost)
        clamped = []
        n_invalid = 0
        for idx in step_end_indices:
            if idx < 0 or idx >= seq_len:
                # Use last valid position as fallback (these turns got truncated)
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
        ph = stacked.view(n_layers, seq_len, n_heads, head_dim)    # [L, S, H, D]

        gathered = ph[:, clamped, :, :]                            # [L, n_steps, H, D]
        gathered = gathered.permute(1, 0, 2, 3).contiguous()       # [n_steps, L, H, D]
        gathered_np = gathered.cpu().to(torch.float16).numpy()

        padded = np.zeros((args.max_steps, n_layers, n_heads, head_dim), dtype=np.float16)
        padded[:n_steps] = gathered_np
        mask = np.zeros(args.max_steps, dtype=np.int8)
        mask[:n_steps] = 1

        step_hs_list.append(padded)
        step_mask_list.append(mask)
        metas.append({
            "id": rec["id"], "domain": rec["domain"], "subdomain": rec["subdomain"],
            "split": rec["split"], "gt_step": rec["gt_step"], "n_steps": n_steps,
            "step_labels": rec.get("step_labels"),
            "qwen_native_meta": render_meta,
        })

        if (ri + 1) % 50 == 0:
            elapsed = time.time() - t0
            rate = (ri + 1) / elapsed
            eta = (len(recs) - ri - 1) / max(rate, 1e-6)
            print(f"    {ri+1}/{len(recs)}  {rate:.2f} traj/s  eta={eta:.0f}s  "
                  f"skipped={skipped}+{skipped_no_step_end}", flush=True)

    print(f"  done {len(metas)} kept, {skipped} max-len skipped, "
          f"{skipped_no_step_end} no-step-end skipped, dt={time.time()-t0:.1f}s",
          flush=True)

    os.makedirs(os.path.dirname(args.output_npz) or ".", exist_ok=True)
    np.savez_compressed(
        args.output_npz,
        step_hs=np.stack(step_hs_list) if step_hs_list else np.zeros(
            (0, args.max_steps, n_layers, n_heads, head_dim), dtype=np.float16),
        step_mask=np.stack(step_mask_list) if step_mask_list else np.zeros(
            (0, args.max_steps), dtype=np.int8),
        metas=np.array(metas, dtype=object),
    )
    print(f"  saved {args.output_npz}")


if __name__ == "__main__":
    main()
