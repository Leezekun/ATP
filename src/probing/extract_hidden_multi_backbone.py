"""Multi-backbone hidden-state extractor for G1 generality study.

Adapts extract_hidden_qwen_native.py to accept --backbone arg; uses
render_multi_backbone for backbone-specific chat-template rendering. Output
schema is identical (npz with step_hs / step_mask / last_hs / metas) so all
downstream probe trainers (P-L / P-ML / P-G / P-TxHead-L4 / etc.) work unchanged.

Per-backbone config (model_id, step-end token, kwargs) lives in
src/af_compat/render_multi_backbone.py BACKBONE_CONFIG.

Output:
  step_hs : float16[N, max_steps, num_layers, hidden]
  step_mask: int8[N, max_steps]
  last_hs : float16[N, num_layers, hidden]
  metas   : object array (includes backbone tag)

Note: num_layers and hidden differ per backbone — downstream probe code reads
these dimensions dynamically.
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

    cfg = BACKBONE_CONFIG[args.backbone]
    MODEL = cfg["model_id"]

    shard_i, shard_n = map(int, args.shard.split("/"))
    torch.cuda.set_device(args.gpu)
    device = f"cuda:{args.gpu}"

    from transformers import AutoTokenizer, AutoModel, AutoConfig
    print(f"[extract_hidden_multi] model={MODEL} backbone={args.backbone} "
          f"gpu={args.gpu} shard={shard_i}/{shard_n}", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model_cfg = AutoConfig.from_pretrained(MODEL)
    native = getattr(model_cfg, "max_position_embeddings", 32768)
    if args.max_len > native:
        factor = max(1.25, args.max_len / native)
        # Qwen 2.5/3 support YaRN; LLaMA 3.2 supports it; Gemma 3 has its own scaling
        if args.backbone in ("qwen25-7b", "qwen3-8b"):
            model_cfg.rope_scaling = {"type": "yarn", "factor": factor,
                                       "original_max_position_embeddings": native}
            print(f"  enabling YaRN rope_scaling: factor={factor:.2f}  "
                  f"(native={native} → {int(native*factor)})", flush=True)
        else:
            print(f"  WARNING: max_len ({args.max_len}) > native ({native}); "
                  f"no rope scaling configured for {args.backbone}; truncation likely",
                  flush=True)

    model = AutoModel.from_pretrained(
        MODEL,
        config=model_cfg,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": device},
    )
    model.eval()

    with torch.no_grad():
        dummy = tok("hello", return_tensors="pt").to(device)
        out = model(**dummy, output_hidden_states=True)
    num_layers = len(out.hidden_states)
    hidden = out.hidden_states[0].shape[-1]
    print(f"  num_layers={num_layers}  hidden={hidden}")

    recs = [json.loads(l) for l in open(args.input_jsonl)]
    recs = [r for i, r in enumerate(recs) if i % shard_n == shard_i]
    print(f"  loaded {len(recs)} records (shard {shard_i}/{shard_n})")

    metas: list[dict] = []
    step_hs_list: list[np.ndarray] = []
    step_mask_list: list[np.ndarray] = []
    last_hs_list: list[np.ndarray] = []

    skipped = 0
    skipped_no_step_end = 0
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

        with torch.no_grad():
            out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
        hs = torch.stack([h[0] for h in out.hidden_states], dim=0)   # [L+1, S, H]

        gathered = hs[:, clamped, :].permute(1, 0, 2).contiguous()   # [n_steps, L+1, H]
        gathered_np = gathered.cpu().to(torch.float16).numpy()

        last_h = hs[:, -1, :].cpu().to(torch.float16).numpy()        # [L+1, H]

        padded = np.zeros((args.max_steps, num_layers, hidden), dtype=np.float16)
        padded[:n_steps] = gathered_np
        mask = np.zeros(args.max_steps, dtype=np.int8)
        mask[:n_steps] = 1

        step_hs_list.append(padded)
        step_mask_list.append(mask)
        last_hs_list.append(last_h)
        metas.append({
            "id": rec["id"], "domain": rec["domain"], "subdomain": rec["subdomain"],
            "split": rec["split"], "gt_step": rec["gt_step"], "n_steps": n_steps,
            "step_labels": rec.get("step_labels"),
            "render_meta": render_meta,
        })

        if (ri + 1) % 25 == 0:
            elapsed = time.time() - t0
            rate = (ri + 1) / elapsed
            eta = (len(recs) - ri - 1) / max(rate, 1e-6)
            print(f"    {ri+1}/{len(recs)}  {rate:.2f} traj/s  eta={eta:.0f}s  "
                  f"skipped={skipped}+{skipped_no_step_end}", flush=True)

    print(f"  done {len(metas)} kept, {skipped} max-len skipped, "
          f"{skipped_no_step_end} no-step-end skipped, dt={time.time()-t0:.1f}s", flush=True)

    os.makedirs(os.path.dirname(args.output_npz) or ".", exist_ok=True)
    np.savez_compressed(
        args.output_npz,
        step_hs=np.stack(step_hs_list) if step_hs_list else np.zeros(
            (0, args.max_steps, num_layers, hidden), dtype=np.float16),
        step_mask=np.stack(step_mask_list) if step_mask_list else np.zeros(
            (0, args.max_steps), dtype=np.int8),
        last_hs=np.stack(last_hs_list) if last_hs_list else np.zeros(
            (0, num_layers, hidden), dtype=np.float16),
        metas=np.array(metas, dtype=object),
    )
    print(f"  wrote {args.output_npz}  "
          f"size={os.path.getsize(args.output_npz)/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
