"""Layer-level hidden-state extraction in Qwen2.5-7B-Instruct's NATIVE chat
format (mirror of extract_hidden.py but using render_qwen_native).

Output schema is identical to extract_hidden.py (so all downstream P-L / P-ML /
P-G / P-Dual / P-LayerScan / P-AttnPool / P-Neuron / P-NDE / PNCDE_BA /
P-MIL-Real / P-NCDE trainers work unchanged):

  step_hs : float16[N, max_steps, num_layers=29, hidden=3584]   per-step hidden
  step_mask: int8[N, max_steps]                                  1 = real step
  last_hs : float16[N, num_layers=29, hidden=3584]              last-token hidden
  metas   : object array of dicts

Differences vs extract_hidden.py:
  - render_qwen_native (not render_messages) — drops Step-k wrapper, uses Qwen
    native <|im_start|>/<|im_end|> turn boundaries; fixes AH task_desc=missing
  - Step-end position from renderer's step_end_indices (M=1 at <|im_end|>);
    no regex over Step-k boundaries
  - --m-tokens is fixed to 1 here (renderer doesn't expose intra-turn char
    ranges yet). If M>1 is ever needed, extend render_qwen_native to return
    per-turn content_char_start/end.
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input_jsonl")
    p.add_argument("output_npz")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--shard", type=str, default="0/1")
    p.add_argument("--max-len", type=int, default=40000)
    p.add_argument("--max-steps", type=int, default=80)
    p.add_argument("--mode", choices=["lo", "ao"], default="lo",
                   help="lo: residual-stream layer outputs (default); ao: o_proj outputs.")
    p.add_argument("--pool", choices=["end", "mean"], default="end",
                   help="end: last token of step (default); mean: mean over step span.")
    args = p.parse_args()

    shard_i, shard_n = map(int, args.shard.split("/"))
    torch.cuda.set_device(args.gpu)
    device = f"cuda:{args.gpu}"

    from transformers import AutoTokenizer, AutoModel, AutoConfig
    print(f"[extract_hidden_qwen_native] model={MODEL} gpu={args.gpu} "
          f"shard={shard_i}/{shard_n} mode={args.mode}", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    cfg = AutoConfig.from_pretrained(MODEL)
    native = getattr(cfg, "max_position_embeddings", 32768)
    rope_theta = getattr(cfg, "rope_theta", 1000000.0)
    if args.max_len > native:
        factor = max(1.25, args.max_len / native)
        # transformers 5.x uses rope_parameters dict; older uses rope_scaling
        cfg.rope_scaling = {"type": "yarn", "factor": factor,
                            "original_max_position_embeddings": native}
        cfg.rope_parameters = {"rope_type": "yarn", "factor": factor,
                               "original_max_position_embeddings": native,
                               "rope_theta": rope_theta}
        print(f"  enabling YaRN rope_scaling: factor={factor:.2f}  "
              f"(native={native} → {int(native*factor)})", flush=True)
    else:
        if not hasattr(cfg, "rope_parameters") or not cfg.rope_parameters or "rope_type" not in cfg.rope_parameters:
            cfg.rope_parameters = {"rope_type": "default", "rope_theta": rope_theta}
    model = AutoModel.from_pretrained(
        MODEL,
        config=cfg,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": device},
    )
    model.eval()

    with torch.no_grad():
        dummy = tok("hello", return_tensors="pt").to(device)
        out = model(**dummy, output_hidden_states=True)
    num_layers = len(out.hidden_states)  # L+1 = 29
    hidden = out.hidden_states[0].shape[-1]  # 3584
    print(f"  num_layers={num_layers}  hidden={hidden}  mode={args.mode}")

    ao_buf: list[torch.Tensor] = []
    if args.mode == "ao":
        def _make_hook():
            def _hook(_mod, _inp, output):
                ao_buf.append(output.detach())
            return _hook
        for layer in model.layers:
            layer.self_attn.o_proj.register_forward_hook(_make_hook())
        print(f"  AO hooks registered on {len(model.layers)} layers")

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

        if args.mode == "ao":
            ao_buf.clear()
            with torch.no_grad():
                _ = model(input_ids=ids, output_hidden_states=False, use_cache=False)
            ao_stack = torch.stack([t[0] for t in ao_buf], dim=0)        # [L, S, H]
            zero_layer = torch.zeros_like(ao_stack[:1])                  # [1, S, H]
            hs = torch.cat([zero_layer, ao_stack], dim=0)                # [L+1, S, H]
        else:
            with torch.no_grad():
                out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
            hs = torch.stack([h[0] for h in out.hidden_states], dim=0)   # [L+1, S, H]

        if args.pool == "mean":
            # span = [step_end[k-1]+1, step_end[k]] (inclusive); step 0 starts at 0
            gathered_list = []
            prev_end = -1
            for k, end_idx in enumerate(clamped):
                start_idx = max(0, prev_end + 1)
                end_idx_inc = max(start_idx, end_idx)  # ensure non-empty
                span = hs[:, start_idx:end_idx_inc + 1, :]  # [L+1, span_len, H]
                gathered_list.append(span.mean(dim=1))      # [L+1, H]
                prev_end = end_idx
            gathered = torch.stack(gathered_list, dim=0).contiguous()  # [n_steps, L+1, H]
        else:
            # Gather step-end positions only (M=1): [L+1, n_steps, H]
            gathered = hs[:, clamped, :].permute(1, 0, 2).contiguous()   # [n_steps, L+1, H]
        gathered_np = gathered.cpu().to(torch.float16).numpy()

        # Last-token hidden state
        last_h = hs[:, -1, :].cpu().to(torch.float16).numpy()            # [L+1, H]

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
            "qwen_native_meta": render_meta,
        })

        if (ri + 1) % 50 == 0:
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
