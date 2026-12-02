"""Extract per-step hidden states from a frozen LLM (Qwen2.5-7B-Instruct).

For each trajectory in a unified-schema JSONL:
  1. Render the AF auditor prompt (1 forward pass per trajectory).
  2. Find token positions corresponding to the end of each step.
  3. Cache hidden states at those positions across all transformer layers.
  4. Also cache the last-token hidden state (for trajectory-level binary).

Output: .npz per dataset with
  records: list[dict]    metadata for each trajectory (id, gt_step, n_steps, ...)
  step_hs : float16[N, max_steps, num_layers, hidden]   per-step hidden states (zero-padded)
  step_mask: int8[N, max_steps]                          1 = real step, 0 = padding
  last_hs : float16[N, num_layers, hidden]              last-token hidden state

Usage:
    python extract_hidden.py <input.jsonl> <output.npz> [--gpu 0] [--shard i/N]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "src")
from af_compat.render import render_messages

MODEL = "Qwen/Qwen2.5-7B-Instruct"
STEP_RE = re.compile(r"\nStep (\d+) - ")


def _char_to_token(offsets: list[tuple[int, int]], char_pos: int) -> int:
    """Return token index whose offset range contains char_pos."""
    tok_idx = 0
    for i, (s, e) in enumerate(offsets):
        if e == 0 and s == 0:  # special token (no offset)
            continue
        if s <= char_pos < e:
            return i
        if s > char_pos:
            return max(0, i - 1)
        tok_idx = i
    return tok_idx


def _step_end_positions(text: str, offsets: list[tuple[int, int]], n_steps: int) -> list[int]:
    """Return [n_steps] token indices, one per step, representing the step end."""
    step_char_offsets: dict[int, int] = {}
    for m in STEP_RE.finditer(text):
        k = int(m.group(1))
        step_char_offsets[k] = m.start() + 1

    text_len = len(text)
    end_positions = []
    for k in range(n_steps):
        if (k + 1) in step_char_offsets:
            end_char = step_char_offsets[k + 1] - 1
        else:
            end_char = text_len - 1
        end_positions.append(_char_to_token(offsets, end_char))
    return end_positions


def _step_multitoken_positions(text: str, offsets: list[tuple[int, int]],
                                n_steps: int, m: int = 4) -> list[list[int]]:
    """Return [n_steps][M] token indices: M tokens evenly sampled within each step
    block (fractions 0, 1/(M-1), ..., 1 of the char range).

    Step block = [char_start, char_end]:
      step_char_offsets[k] (if present) → char_start
      step_char_offsets[k+1] - 1 (if present) → char_end
      else uses prev step's char_end + 1 / text length.
    """
    step_char_offsets: dict[int, int] = {}
    for mtch in STEP_RE.finditer(text):
        k = int(mtch.group(1))
        step_char_offsets[k] = mtch.start() + 1

    text_len = len(text)
    # Collect (start_char, end_char) per step
    starts, ends = [], []
    for k in range(n_steps):
        if k in step_char_offsets:
            sc = step_char_offsets[k]
        elif k > 0:
            sc = ends[k - 1] + 1
        else:
            sc = 0
        if (k + 1) in step_char_offsets:
            ec = step_char_offsets[k + 1] - 1
        else:
            ec = text_len - 1
        if ec < sc:
            ec = sc
        starts.append(sc); ends.append(ec)

    result = []
    for k in range(n_steps):
        sc, ec = starts[k], ends[k]
        if m == 1:
            positions = [_char_to_token(offsets, ec)]
        else:
            positions = []
            span = max(ec - sc, 1)
            for j in range(m):
                frac = j / (m - 1)
                c = sc + int(span * frac)
                positions.append(_char_to_token(offsets, c))
        result.append(positions)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input_jsonl")
    p.add_argument("output_npz")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--shard", type=str, default="0/1", help="i/N for parallel sharding")
    p.add_argument("--max-len", type=int, default=40000,
                   help="option B (2026-05-18): raised 28000 → 40000, requires YaRN rope_scaling")
    p.add_argument("--max-steps", type=int, default=80)
    p.add_argument("--m-tokens", type=int, default=1,
                   help="Tokens per step to save (1=step_end only [legacy], 4=quartile sampling)")
    p.add_argument("--mode", choices=["lo", "ao"], default="lo",
                   help="lo: residual-stream layer outputs (default, MHAD's LO); "
                        "ao: self_attn.o_proj outputs (MHAD's AO). Output saved with phantom "
                        "layer-0 zeros so shape stays [N, S, 29, H] for downstream compat.")
    args = p.parse_args()

    shard_i, shard_n = map(int, args.shard.split("/"))
    torch.cuda.set_device(args.gpu)
    device = f"cuda:{args.gpu}"

    from transformers import AutoTokenizer, AutoModel, AutoConfig
    print(f"[extract_hidden] model={MODEL} gpu={args.gpu} shard={shard_i}/{shard_n}", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    # option B: if max-len > 32K (Qwen2.5-7B native), enable YaRN rope scaling
    cfg = AutoConfig.from_pretrained(MODEL)
    native = getattr(cfg, "max_position_embeddings", 32768)
    if args.max_len > native:
        factor = max(1.25, args.max_len / native)
        cfg.rope_scaling = {"type": "yarn", "factor": factor,
                            "original_max_position_embeddings": native}
        print(f"  enabling YaRN rope_scaling: factor={factor:.2f}  "
              f"(native={native} → {int(native*factor)})", flush=True)
    # Use AutoModel (no lm_head) to save memory on long contexts
    model = AutoModel.from_pretrained(MODEL,
        config=cfg,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": device},
    )
    model.eval()

    # Discover num_layers, hidden_dim via a dummy forward
    with torch.no_grad():
        dummy = tok("hello", return_tensors="pt").to(device)
        out = model(**dummy, output_hidden_states=True)
    num_layers = len(out.hidden_states)  # L+1 (embed + L transformer outs)
    hidden = out.hidden_states[0].shape[-1]
    print(f"  num_layers={num_layers}  hidden={hidden}  mode={args.mode}")

    # AO mode: hook each layer's self_attn.o_proj output to capture attention output
    # (after o_proj linear, before residual add). Matches MHAD's "AO" representation.
    ao_buf: list[torch.Tensor] = []
    if args.mode == "ao":
        def _make_hook():
            def _hook(_mod, _inp, output):
                # output: [B, S, H]
                ao_buf.append(output.detach())
            return _hook
        n_attn_layers = len(model.layers)
        assert n_attn_layers == num_layers - 1, \
            f"layer count mismatch: model.layers={n_attn_layers} vs hidden_states={num_layers}"
        for layer in model.layers:
            layer.self_attn.o_proj.register_forward_hook(_make_hook())
        print(f"  AO hooks registered on {n_attn_layers} layers")

    recs = [json.loads(l) for l in open(args.input_jsonl)]
    recs = [r for i, r in enumerate(recs) if i % shard_n == shard_i]
    print(f"  loaded {len(recs)} records (shard {shard_i}/{shard_n})")

    metas: list[dict] = []
    step_hs_list: list[np.ndarray] = []
    step_mask_list: list[np.ndarray] = []
    last_hs_list: list[np.ndarray] = []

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

        # Per-step token positions: [n_steps][M]
        per_step_tokens = _step_multitoken_positions(text, offsets, n_steps, m=args.m_tokens)
        seq_len = ids.shape[1]
        # Flatten + clamp
        flat_tok = [min(max(p, 0), seq_len - 1) for step in per_step_tokens for p in step]

        if args.mode == "ao":
            ao_buf.clear()
            with torch.no_grad():
                out = model(input_ids=ids, output_hidden_states=False, use_cache=False)
            # ao_buf is [n_attn_layers] of [B, S, H]. Stack and prepend zeros to match
            # the LO storage convention [num_layers=L+1, S, H] (layer 0 = phantom).
            ao_stack = torch.stack([t[0] for t in ao_buf], dim=0)         # [L, S, H]
            zero_layer = torch.zeros_like(ao_stack[:1])                   # [1, S, H]
            hs = torch.cat([zero_layer, ao_stack], dim=0)                 # [L+1, S, H]
        else:
            with torch.no_grad():
                out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
            hs = torch.stack([h[0] for h in out.hidden_states], dim=0)  # [L+1, S, H]

        # Gather flat positions: [L, n_steps*M, H] → reshape → [n_steps, M, L, H]
        step_h_flat = hs[:, flat_tok, :].permute(1, 0, 2).contiguous().cpu().to(torch.float16).numpy()
        # shape: [n_steps*M, L, H]
        step_h = step_h_flat.reshape(n_steps, args.m_tokens, num_layers, hidden)
        # Last token: [L, H]
        last_h = hs[:, -1, :].cpu().to(torch.float16).numpy()

        # Pad to max_steps for uniform shape
        if args.m_tokens == 1:
            # Squeeze M dim for legacy-compatible shape [max_steps, L, H]
            padded = np.zeros((args.max_steps, num_layers, hidden), dtype=np.float16)
            padded[:n_steps] = step_h[:, 0]
        else:
            padded = np.zeros((args.max_steps, args.m_tokens, num_layers, hidden), dtype=np.float16)
            padded[:n_steps] = step_h
        mask = np.zeros(args.max_steps, dtype=np.int8)
        mask[:n_steps] = 1

        step_hs_list.append(padded)
        step_mask_list.append(mask)
        last_hs_list.append(last_h)
        metas.append({"id": rec["id"], "domain": rec["domain"], "subdomain": rec["subdomain"],
                      "split": rec["split"], "gt_step": rec["gt_step"], "n_steps": n_steps,
                      "step_labels": rec.get("step_labels")})

        if (ri + 1) % 50 == 0:
            elapsed = time.time() - t0
            rate = (ri + 1) / elapsed
            eta = (len(recs) - ri - 1) / max(rate, 1e-6)
            print(f"    {ri+1}/{len(recs)}  {rate:.2f} traj/s  eta={eta:.0f}s  skipped={skipped}", flush=True)

    print(f"  done {len(metas)} kept, {skipped} skipped, dt={time.time()-t0:.1f}s", flush=True)

    os.makedirs(os.path.dirname(args.output_npz) or ".", exist_ok=True)
    np.savez_compressed(args.output_npz,
        step_hs=np.stack(step_hs_list) if step_hs_list else np.zeros((0, args.max_steps, num_layers, hidden), dtype=np.float16),
        step_mask=np.stack(step_mask_list) if step_mask_list else np.zeros((0, args.max_steps), dtype=np.int8),
        last_hs=np.stack(last_hs_list) if last_hs_list else np.zeros((0, num_layers, hidden), dtype=np.float16),
        metas=np.array(metas, dtype=object),
    )
    print(f"  wrote {args.output_npz}  size={os.path.getsize(args.output_npz)/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
