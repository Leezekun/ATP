"""GT1 — Multi-token-position hidden-state extractor.

For each turn, extract hidden states at 4 candidate positions:
  1. im_end       (current default): hidden at `<|im_end|>` token
  2. last_content: hidden at token immediately before `<|im_end|>` (last semantic token)
  3. turn_mean:    mean-pool hidden over all tokens in the turn body
  4. turn_max:     max-pool hidden over all tokens in the turn body

Each strategy emits a separate npz with identical schema to extract_hidden_qwen_native.py,
so downstream train_probe.py works unchanged.

Output: features/qwen2.5-7b_qn_tokpos/{ah,af,apb}.{train,val,test}.{im_end,last_content,turn_mean,turn_max}.npz

Run on a single GPU; one forward pass per traj produces all 4 npz rows in parallel.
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
from af_compat.render_qwen_native import render_qwen_native

MODEL = "Qwen/Qwen2.5-7B-Instruct"


def find_turn_start_for_each_end(token_ids: list[int], im_end_id: int, im_start_id: int) -> dict[int, int]:
    """For each `<|im_end|>` position in token_ids, return the previous `<|im_start|>` position.
    Returns {end_idx: start_idx}.
    """
    im_start_positions = [i for i, t in enumerate(token_ids) if t == im_start_id]
    im_end_positions = [i for i, t in enumerate(token_ids) if t == im_end_id]
    out = {}
    for end in im_end_positions:
        # Find latest im_start with position < end
        starts_before = [s for s in im_start_positions if s < end]
        if starts_before:
            out[end] = starts_before[-1]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input_jsonl")
    p.add_argument("output_prefix")  # e.g., features/qwen2.5-7b_qn_tokpos/ah.train  → output files: <prefix>.<strategy>.npz
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--shard", type=str, default="0/1")
    p.add_argument("--max-len", type=int, default=40000)
    p.add_argument("--max-steps", type=int, default=80)
    args = p.parse_args()

    shard_i, shard_n = map(int, args.shard.split("/"))
    torch.cuda.set_device(args.gpu)
    device = f"cuda:{args.gpu}"

    from transformers import AutoTokenizer, AutoModel, AutoConfig
    print(f"[tokpos-extract] model={MODEL} gpu={args.gpu} shard={shard_i}/{shard_n}", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    im_start_id = tok.convert_tokens_to_ids("<|im_start|>")
    cfg = AutoConfig.from_pretrained(MODEL)
    native = getattr(cfg, "max_position_embeddings", 32768)
    if args.max_len > native:
        factor = max(1.25, args.max_len / native)
        # transformers 5.x uses rope_parameters with rope_type
        cfg.rope_scaling = {"rope_type": "yarn", "factor": factor,
                            "original_max_position_embeddings": native,
                            "rope_theta": getattr(cfg, "rope_theta", 1000000.0)}
        print(f"  YaRN rope_scaling factor={factor:.2f}")
    model = AutoModel.from_pretrained(
        MODEL, config=cfg, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": device},
    )
    model.eval()

    with torch.no_grad():
        dummy = tok("hello", return_tensors="pt").to(device)
        out = model(**dummy, output_hidden_states=True)
    num_layers = len(out.hidden_states)
    hidden = out.hidden_states[0].shape[-1]
    print(f"  num_layers={num_layers}  hidden={hidden}", flush=True)

    recs = [json.loads(l) for l in open(args.input_jsonl)]
    recs = [r for i, r in enumerate(recs) if i % shard_n == shard_i]
    print(f"  loaded {len(recs)} records (shard {shard_i}/{shard_n})", flush=True)

    # 4 strategies, each accumulates lists
    strategies = ["im_end", "last_content", "turn_mean", "turn_max"]
    bufs: dict[str, dict[str, list]] = {s: {"step_hs": [], "step_mask": [], "last_hs": [], "metas": []} for s in strategies}

    skipped = 0; skipped_no_step_end = 0
    t0 = time.time()
    for ri, rec in enumerate(recs):
        n_steps = len(rec["turns"])
        if n_steps == 0 or n_steps > args.max_steps:
            skipped += 1; continue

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

        token_ids_list = enc["input_ids"][0].tolist()
        end_to_start = find_turn_start_for_each_end(token_ids_list, im_end_id, im_start_id)

        clamped_end = []  # token index of im_end per step (or -1)
        n_invalid = 0
        for idx in step_end_indices:
            if idx < 0 or idx >= seq_len:
                clamped_end.append(-1); n_invalid += 1
            else:
                clamped_end.append(idx)
        if n_invalid == n_steps:
            skipped_no_step_end += 1; continue

        with torch.no_grad():
            out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
        hs = torch.stack([h[0] for h in out.hidden_states], dim=0)   # [L+1, S, H]
        last_h = hs[:, -1, :].cpu().to(torch.float16).numpy()        # [L+1, H]

        # For each step, compute 4 aggregations
        # Each: step_hs[k] = vector of shape [L+1, H]
        step_hs_per_strat = {s: np.zeros((args.max_steps, num_layers, hidden), dtype=np.float16) for s in strategies}
        mask = np.zeros(args.max_steps, dtype=np.int8)

        for k, end_idx in enumerate(clamped_end):
            if end_idx < 0:
                # Invalid: use last token as fallback
                end_idx_safe = seq_len - 1
                start_idx_safe = max(0, end_idx_safe - 1)
            else:
                end_idx_safe = end_idx
                start_idx_safe = end_to_start.get(end_idx, max(0, end_idx_safe - 2))

            # im_end: just take hs[:, end_idx_safe, :]
            step_hs_per_strat["im_end"][k] = hs[:, end_idx_safe, :].cpu().to(torch.float16).numpy()

            # last_content: hs[:, end_idx_safe - 1, :]  (token right before im_end)
            last_content_idx = max(0, end_idx_safe - 1)
            step_hs_per_strat["last_content"][k] = hs[:, last_content_idx, :].cpu().to(torch.float16).numpy()

            # turn body: tokens [start_idx_safe + 3, end_idx_safe)  (skip <|im_start|>role\n header)
            body_start = min(start_idx_safe + 3, end_idx_safe)
            body_end = end_idx_safe
            if body_end <= body_start:
                body_start = max(0, end_idx_safe - 1)
                body_end = end_idx_safe
            body = hs[:, body_start:body_end, :]   # [L+1, body_len, H]
            if body.shape[1] == 0:
                # Fallback to im_end
                step_hs_per_strat["turn_mean"][k] = hs[:, end_idx_safe, :].cpu().to(torch.float16).numpy()
                step_hs_per_strat["turn_max"][k]  = hs[:, end_idx_safe, :].cpu().to(torch.float16).numpy()
            else:
                step_hs_per_strat["turn_mean"][k] = body.float().mean(dim=1).cpu().to(torch.float16).numpy()
                step_hs_per_strat["turn_max"][k]  = body.float().max(dim=1).values.cpu().to(torch.float16).numpy()

            mask[k] = 1

        meta = {
            "id": rec["id"], "domain": rec["domain"], "subdomain": rec["subdomain"],
            "split": rec["split"], "gt_step": rec["gt_step"], "n_steps": n_steps,
            "step_labels": rec.get("step_labels"),
            "qwen_native_meta": render_meta,
        }

        for s in strategies:
            bufs[s]["step_hs"].append(step_hs_per_strat[s])
            bufs[s]["step_mask"].append(mask.copy())
            bufs[s]["last_hs"].append(last_h)
            bufs[s]["metas"].append(meta)

        if (ri + 1) % 50 == 0:
            elapsed = time.time() - t0
            rate = (ri + 1) / elapsed
            eta = (len(recs) - ri - 1) / max(rate, 1e-6)
            print(f"    {ri+1}/{len(recs)}  {rate:.2f} traj/s  eta={eta:.0f}s", flush=True)

    print(f"  done {len(bufs['im_end']['metas'])} kept, dt={time.time()-t0:.1f}s", flush=True)

    out_dir = os.path.dirname(args.output_prefix)
    os.makedirs(out_dir, exist_ok=True)
    for s in strategies:
        out_path = f"{args.output_prefix}.{s}.npz"
        b = bufs[s]
        np.savez_compressed(
            out_path,
            step_hs=np.stack(b["step_hs"]) if b["step_hs"] else np.zeros((0, args.max_steps, num_layers, hidden), dtype=np.float16),
            step_mask=np.stack(b["step_mask"]) if b["step_mask"] else np.zeros((0, args.max_steps), dtype=np.int8),
            last_hs=np.stack(b["last_hs"]) if b["last_hs"] else np.zeros((0, num_layers, hidden), dtype=np.float16),
            metas=np.array(b["metas"], dtype=object),
        )
        print(f"  wrote {out_path}  size={os.path.getsize(out_path)/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
