"""Layer-level hidden-state extraction in OBSERVER-STYLE chat format.

Mirror of extract_hidden_qwen_native.py but uses build_messages from
af_compat.prompts to construct a single-user-message audit-framing prompt
(same as the 5 API LLM judges + same-backbone Prompt baseline see in ).

Step-end position is found via text-level "Step k -" block boundaries:
  - end of "Step k -" block = start of "Step k+1 -" block (or <|im_end|> for last)
  - char positions are converted to token positions via tokenizer offset_mapping

Output schema identical to extract_hidden_qwen_native.py:
  step_hs : float16[N, max_steps, num_layers=29, hidden=3584]
  step_mask: int8[N, max_steps]
  last_hs : float16[N, num_layers=29, hidden=3584]
  metas   : object array of dicts
"""
from __future__ import annotations

import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, "src")
from af_compat.prompts import build_messages
from sae.sae_spans import find_substep_token_ranges  # for action-end / content-end token anchors

MODEL = "Qwen/Qwen2.5-7B-Instruct"


def find_anchor_token_indices(text, n_steps, tokenizer, anchor, max_len):
    """Per-step single-token anchor for the R1 'token axis' study.

    anchor='action_end'  -> last token of the [Action] sub-span (fallback content-end -> whole-end)
    anchor='content_end' -> last token of the [Content] sub-span (fallback whole-end)
    Uses the same sub-span detection as the SAE pertoken store, so the two reads differ ONLY in
    which sub-span's end token is taken. Returns list[int] of length n_steps, or None if structure absent.
    """
    subs = find_substep_token_ranges(text, n_steps, tokenizer, max_len=max_len)
    if subs is None:
        return None
    idxs = []
    for s in subs:
        if anchor == "action_end":
            rng = s.get("action") or s.get("content") or s.get("whole")
        else:  # content_end
            rng = s.get("content") or s.get("whole")
        if rng is None:
            return None
        idxs.append(int(rng[1]))  # inclusive end token of the chosen sub-span
    return idxs


def find_step_end_token_indices(text, n_steps, tokenizer, strategy="newline",
                                number_steps=True):
    """Find token indices for step-end positions in observer-rendered text.

    Strategies:
      - "newline" ( default): use the \\n\\n separator between steps as canonical
        anchor. Same token id across all step boundaries (typically Qwen `ĊĊ` id 271).
        Step-end token = the token covering the `\\n\\n` right before next
        "Step k+1 -" header (or right before <|im_end|> for last step).
      - "content_last" ( legacy, broken): the last content token right before next
        "Step k+1 -" header. Token id varies per step — keep for sanity reference only.

    number_steps (default True): canonical numbered headers ``f"Step {k} -"``.
    Set False for the C2 step-index-neutralized control, where
    the renderer emits a fixed ``"Step - {role}:"`` header. The header anchor then
    becomes the constant ``"Step -"``; sequential text.find() still hits the k-th
    header on the k-th iteration (search_from advances past each hit), so per-step
    labels stay aligned. MUST be kept in lock-step with prompts._format_trajectory's
    number_steps flag, or the anchor will not be found.

    Returns list of length n_steps, or None if structure not found.
    """
    # Anchor: skip system prompt; find trajectory block
    anchor = text.find("TRAJECTORY (num_turns=")
    if anchor < 0:
        return None

    step_starts_char = []
    search_from = anchor
    for k in range(n_steps):
        pat = f"Step {k} -" if number_steps else "Step -"
        idx = text.find(pat, search_from)
        if idx < 0:
            return None
        step_starts_char.append(idx)
        search_from = idx + len(pat)

    # Find char positions of step-end anchor based on strategy
    step_ends_char = []
    for k in range(n_steps):
        # Compute search range [step_starts_char[k], search_end)
        if k + 1 < n_steps:
            search_end = step_starts_char[k + 1]
        else:
            im_end_pos = text.find("<|im_end|>", step_starts_char[k])
            search_end = im_end_pos if im_end_pos >= 0 else len(text)

        if strategy == "newline":
            # default: find the last \n\n in [step_starts_char[k], search_end)
            # This is the \n\n RIGHT BEFORE "Step k+1 -" header (or before <|im_end|>).
            nn_pos = text.rfind("\n\n", step_starts_char[k], search_end)
            if nn_pos < 0:
                # Fallback: use char right before search_end
                step_ends_char.append(max(search_end - 1, step_starts_char[k]))
            else:
                # Point to the FIRST \n of the \n\n pair (the \n\n token starts here)
                step_ends_char.append(nn_pos)
        elif strategy == "content_last":
            # legacy: use char right before next header (last content token)
            step_ends_char.append(search_end)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    # Map char positions to token positions
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    offsets = enc["offset_mapping"]

    step_end_token_indices = []
    for char_end in step_ends_char:
        if strategy == "newline":
            # We point at the \n\n char position; find the token COVERING that char.
            token_idx = next(
                (ti for ti, (start, end) in enumerate(offsets) if start <= char_end < end),
                None,
            )
            if token_idx is None:
                # Fallback to last token before char_end
                token_idx = len(offsets) - 1
                for ti, (start, end) in enumerate(offsets):
                    if end >= char_end:
                        token_idx = max(ti - 1, 0)
                        break
        else:
            # content_last: take token RIGHT BEFORE char_end
            token_idx = len(offsets) - 1
            for ti, (start, end) in enumerate(offsets):
                if end >= char_end:
                    token_idx = max(ti - 1, 0)
                    break
        step_end_token_indices.append(token_idx)

    return step_end_token_indices


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input_jsonl")
    p.add_argument("output_npz")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--shard", type=str, default="0/1")
    p.add_argument("--max-len", type=int, default=40000)
    p.add_argument("--max-steps", type=int, default=80)
    p.add_argument("--pool", choices=["end", "mean", "max"], default="end",
                   help="end: last token of step block (default); mean: mean over step block; max: max over step block.")
    p.add_argument("--step-end-strategy", choices=["newline", "content_last"], default="newline",
                   help=" default 'newline' uses \\n\\n separator (canonical anchor). "
                        "'content_last' is  legacy (broken; sanity reference).")
    p.add_argument("--model", default=MODEL,
                   help="HF model id ( default Qwen/Qwen2.5-7B-Instruct; cross-backbone override)")
    p.add_argument("--no-step-index", action="store_true",
                   help="C2 step-index-neutralized input-invariance control: "
                        "render headers as 'Step - {role}:' (drop the literal step number) and "
                        "anchor extraction on the constant 'Step -'. Labels stay aligned via "
                        "enumerate() order. Default off = canonical numbered headers.")
    args = p.parse_args()
    number_steps = not args.no_step_index
    if not number_steps:
        print("[extract_hidden_observer] C2: step-index NEUTRALIZED "
              "(headers 'Step - {role}:', anchor 'Step -')", flush=True)

    shard_i, shard_n = map(int, args.shard.split("/"))
    torch.cuda.set_device(args.gpu)
    device = f"cuda:{args.gpu}"

    from transformers import AutoTokenizer, AutoModel, AutoConfig
    model_id = args.model
    print(f"[extract_hidden_observer] model={model_id} gpu={args.gpu} "
          f"shard={shard_i}/{shard_n}", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    cfg = AutoConfig.from_pretrained(model_id)
    native = getattr(cfg, "max_position_embeddings", 32768)
    rope_theta = getattr(cfg, "rope_theta", 1000000.0)
    if args.max_len > native:
        factor = max(1.25, args.max_len / native)
        cfg.rope_scaling = {"type": "yarn", "factor": factor,
                            "original_max_position_embeddings": native}
        cfg.rope_parameters = {"rope_type": "yarn", "factor": factor,
                               "original_max_position_embeddings": native,
                               "rope_theta": rope_theta}
        print(f"  enabling YaRN: factor={factor:.2f}", flush=True)
    else:
        cfg.rope_parameters = {"rope_type": "default", "rope_theta": rope_theta}

    model = AutoModel.from_pretrained(
        model_id, config=cfg, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": device},
    )
    model.eval()

    num_layers = model.config.num_hidden_layers + 1
    hidden = model.config.hidden_size
    print(f"  num_layers={num_layers} hidden={hidden}", flush=True)

    recs = [json.loads(l) for l in open(args.input_jsonl)]
    recs = [r for i, r in enumerate(recs) if i % shard_n == shard_i]
    print(f"  loaded {len(recs)} records (shard {shard_i}/{shard_n})")

    metas = []
    step_hs_list = []
    step_mask_list = []
    last_hs_list = []
    skipped_long = 0
    skipped_missing_step = 0
    skipped_no_traj = 0

    t0 = time.time()
    for ri, rec in enumerate(recs):
        n_steps = len(rec["turns"])
        if n_steps == 0 or n_steps > args.max_steps:
            skipped_long += 1; continue

        # Build observer-style messages
        try:
            msgs = build_messages(rec["turns"], tools=rec.get("tools"), record_task_desc=rec.get("task_desc"),
                                  number_steps=number_steps)
        except Exception as e:
            print(f"    [warn] build_messages failed for {rec.get('id')}: {e}", flush=True)
            skipped_no_traj += 1; continue

        # Apply Qwen chat template (system + user + maybe assistant generation prompt)
        try:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        except Exception as e:
            print(f"    [warn] chat template failed for {rec.get('id')}: {e}", flush=True)
            skipped_no_traj += 1; continue

        # Find step end token indices via "Step k -" block boundaries
        step_end_token_indices = find_step_end_token_indices(text, n_steps, tok, strategy=args.step_end_strategy,
                                                             number_steps=number_steps)
        if step_end_token_indices is None:
            skipped_missing_step += 1; continue

        # Tokenize full text (with truncation)
        enc = tok(text, return_tensors="pt", add_special_tokens=False,
                  truncation=True, max_length=args.max_len)
        ids = enc["input_ids"].to(device)
        seq_len = ids.shape[1]
        if seq_len >= args.max_len:
            skipped_long += 1; continue

        # Clamp step end indices
        clamped = [min(max(idx, 0), seq_len - 1) for idx in step_end_token_indices]

        # Forward pass
        with torch.no_grad():
            out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
        hs = torch.stack([h[0] for h in out.hidden_states], dim=0)  # [L+1, S, H]

        if args.pool in ("mean", "max"):
            # span = [step_end[k-1]+1, step_end[k]]; step 0 starts at 0 (includes framing)
            gathered_list = []
            prev_end = -1
            for k, end_idx in enumerate(clamped):
                start_idx = max(0, prev_end + 1)
                end_idx_inc = max(start_idx, end_idx)
                span = hs[:, start_idx:end_idx_inc + 1, :]
                gathered_list.append(span.mean(dim=1) if args.pool == "mean" else span.amax(dim=1))
                prev_end = end_idx
            gathered = torch.stack(gathered_list, dim=0).contiguous()  # [n_steps, L+1, H]
        else:
            gathered = hs[:, clamped, :].permute(1, 0, 2).contiguous()  # [n_steps, L+1, H]
        gathered_np = gathered.cpu().to(torch.float16).numpy()
        last_h = hs[:, -1, :].cpu().to(torch.float16).numpy()

        padded = np.zeros((args.max_steps, num_layers, hidden), dtype=np.float16)
        padded[:n_steps] = gathered_np
        mask = np.zeros(args.max_steps, dtype=np.int8)
        mask[:n_steps] = 1

        step_hs_list.append(padded)
        step_mask_list.append(mask)
        last_hs_list.append(last_h)
        metas.append({
            "id": rec["id"], "domain": rec["domain"], "subdomain": rec["subdomain"],
            "split": rec.get("split", "test"), "gt_step": rec["gt_step"], "n_steps": n_steps,
            "step_labels": rec.get("step_labels"),
            "observer_meta": {"seq_len": seq_len, "n_steps": n_steps},
        })

        if (ri + 1) % 50 == 0:
            dt = time.time() - t0
            rate = (ri + 1) / max(dt, 1e-6)
            eta = int((len(recs) - ri - 1) / max(rate, 1e-6))
            print(f"    {ri+1}/{len(recs)}  {rate:.2f} traj/s  eta={eta}s  "
                  f"skipped={skipped_long}+{skipped_missing_step}+{skipped_no_traj}",
                  flush=True)

    dt = time.time() - t0
    print(f"  done {len(metas)} kept, {skipped_long} max-len/long-traj skipped, "
          f"{skipped_missing_step} missing-step skipped, {skipped_no_traj} no-traj skipped, "
          f"dt={dt:.1f}s")

    os.makedirs(os.path.dirname(args.output_npz) or ".", exist_ok=True)
    if step_hs_list:
        np.savez_compressed(
            args.output_npz,
            step_hs=np.stack(step_hs_list),
            step_mask=np.stack(step_mask_list),
            last_hs=np.stack(last_hs_list),
            metas=np.array(metas, dtype=object),
        )
    else:
        np.savez_compressed(
            args.output_npz,
            step_hs=np.zeros((0, args.max_steps, num_layers, hidden), dtype=np.float16),
            step_mask=np.zeros((0, args.max_steps), dtype=np.int8),
            last_hs=np.zeros((0, num_layers, hidden), dtype=np.float16),
            metas=np.array([], dtype=object),
        )
    print(f"  wrote {args.output_npz}  size={os.path.getsize(args.output_npz)/1e6:.1f} MB",
          flush=True)


if __name__ == "__main__":
    main()
