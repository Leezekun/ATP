"""Phase 7 T1: Per-(layer, head) attention output extraction (ITI-style).

For each trajectory, extract per-head value vectors (pre-o_proj) at step-end token
positions across all 28 transformer layers and all 28 attention heads of Qwen2.5-7B-Instruct.

Hook target: input to self_attn.o_proj — shape [B, S, num_heads * head_dim].
We reshape to [B, S, num_heads, head_dim] and gather at step-end token positions.

Storage per traj: max_steps × n_layers × n_heads × head_dim × 2 bytes
                = 80 × 28 × 28 × 128 × 2 ≈ 16 MB / traj (uncompressed),
                  ~3-5 MB / traj (compressed, since most steps are padded zeros)

A linear probe on per-head value `value_h ∈ R^128` is equivalent in expressiveness to
a linear probe on per-head residual-stream contribution `W_o_h @ value_h ∈ R^3584`
(they differ by the fixed W_o_h transform; a learnable linear probe can compose with it).
We store value (128-dim) because it's 28× more storage-efficient.

Usage (mirrors extract_hidden.py):
    python src/probing/extract_hidden_perhead.py <input.jsonl> <output.npz> [--gpu 0]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "src")
from af_compat.render import render_messages
from probing.extract_hidden import _step_multitoken_positions  # noqa

MODEL = "Qwen/Qwen2.5-7B-Instruct"
STEP_RE = re.compile(r"\nStep (\d+) - ")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input_jsonl")
    p.add_argument("output_npz")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--shard", type=str, default="0/1", help="i/N for parallel sharding")
    p.add_argument("--max-len", type=int, default=40000,
                   help="option B (2026-05-18): raised 28000 → 40000, requires YaRN rope_scaling")
    p.add_argument("--max-steps", type=int, default=80)
    args = p.parse_args()

    shard_i, shard_n = map(int, args.shard.split("/"))
    torch.cuda.set_device(args.gpu)
    device = f"cuda:{args.gpu}"

    from transformers import AutoTokenizer, AutoModel, AutoConfig
    print(f"[extract_perhead] model={MODEL} gpu={args.gpu} shard={shard_i}/{shard_n}", flush=True)
    cfg = AutoConfig.from_pretrained(MODEL)
    n_layers = cfg.num_hidden_layers
    n_heads = cfg.num_attention_heads
    hidden = cfg.hidden_size
    head_dim = hidden // n_heads
    print(f"  n_layers={n_layers} n_heads={n_heads} head_dim={head_dim} hidden={hidden}")

    tok = AutoTokenizer.from_pretrained(MODEL)
    # option B: enable YaRN rope_scaling if max-len > native Qwen 32K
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

    # Hook o_proj's INPUT to capture per-head concat [B, S, n_heads * head_dim]
    # which is the per-head value vectors concatenated along the last dim
    # (i.e., x_h for h=0..n_heads-1).
    perhead_buf: list[torch.Tensor] = []  # one tensor per layer per traj

    def _make_pre_hook():
        def _pre_hook(_mod, inp):
            # inp is a tuple; inp[0] is [B, S, n_heads * head_dim]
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
    t0 = time.time()
    for ri, rec in enumerate(recs):
        n_steps = len(rec["turns"])
        if n_steps == 0 or n_steps > args.max_steps:
            skipped += 1; continue

        msgs = render_messages(rec)
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        enc = tok(text, return_offsets_mapping=True, add_special_tokens=False,
                  return_tensors="pt", truncation=True, max_length=args.max_len)
        ids = enc["input_ids"].to(device)
        offsets = enc["offset_mapping"][0].tolist()
        if ids.shape[1] >= args.max_len:
            skipped += 1; continue

        # Per-step token positions: m=1 (step-end only)
        per_step_tokens = _step_multitoken_positions(text, offsets, n_steps, m=1)
        seq_len = ids.shape[1]
        # Flatten + clamp: one position per step
        step_end_tok = [min(max(p[0], 0), seq_len - 1) for p in per_step_tokens]

        perhead_buf.clear()
        with torch.no_grad():
            _ = model(input_ids=ids, output_hidden_states=False, use_cache=False)
        # perhead_buf is [n_layers] each [B=1, S, n_heads * head_dim]
        # Stack → [n_layers, S, n_heads * head_dim] → reshape → [n_layers, S, n_heads, head_dim]
        stacked = torch.stack([t[0] for t in perhead_buf], dim=0)         # [L, S, H_concat]
        ph = stacked.view(n_layers, seq_len, n_heads, head_dim)            # [L, S, n_heads, head_dim]

        # Gather at step-end positions: [L, n_steps, n_heads, head_dim]
        gathered = ph[:, step_end_tok, :, :]                               # [L, n_steps, n_heads, D]
        gathered = gathered.permute(1, 0, 2, 3).contiguous()               # [n_steps, L, n_heads, D]
        gathered_np = gathered.cpu().to(torch.float16).numpy()             # [n_steps, L, H, D]

        # Pad to max_steps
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
        })

        if (ri + 1) % 50 == 0:
            elapsed = time.time() - t0
            rate = (ri + 1) / elapsed
            eta = (len(recs) - ri - 1) / max(rate, 1e-6)
            print(f"    {ri+1}/{len(recs)}  {rate:.2f} traj/s  eta={eta:.0f}s  skipped={skipped}",
                  flush=True)

    print(f"  done {len(metas)} kept, {skipped} skipped, dt={time.time()-t0:.1f}s", flush=True)

    os.makedirs(os.path.dirname(args.output_npz) or ".", exist_ok=True)
    np.savez_compressed(
        args.output_npz,
        # step_hs: [N, max_steps, n_layers, n_heads, head_dim]
        step_hs=np.stack(step_hs_list) if step_hs_list else np.zeros(
            (0, args.max_steps, n_layers, n_heads, head_dim), dtype=np.float16),
        step_mask=np.stack(step_mask_list) if step_mask_list else np.zeros(
            (0, args.max_steps), dtype=np.int8),
        metas=np.array(metas, dtype=object),
    )
    print(f"  saved {args.output_npz}")


if __name__ == "__main__":
    main()
