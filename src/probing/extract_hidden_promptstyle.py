"""G2 — Feature extraction in AF prompt-style render format.

Mirror of extract_hidden_qwen_native.py but using render_messages ( renderer
= AF paper prompt-style: system+user text with embedded "Step k - " markers)
instead of render_qwen_native (Qwen native multi-turn chat).

Step-end positions are found by regex over the rendered text (same logic as
 train_lora_probe.py's step_end_positions), then mapped to token space via
the tokenizer's offset_mapping.

Output schema identical to features/qwen2.5-7b_qn/ — drops into existing
train_probe.py pipeline with no changes.

Used to fill paper Table 6 (G2 render-format ablation):
  features land at features/qwen2.5-7b_qn_ps/{ah,af,apb}.{train,val,test}.npz
  trained cells: P-G_train_joint_qn_ps.json / P-TxHead-L4_train_joint_qn_ps.json
"""
from __future__ import annotations
import argparse, json, os, re, sys, time
import numpy as np
import torch

sys.path.insert(0, "src")
from af_compat.render import render_messages

MODEL = "Qwen/Qwen2.5-7B-Instruct"
STEP_RE = re.compile(r"\nStep (\d+) - ")


def step_end_positions(text: str, offsets: list, n_steps: int) -> list[int]:
    """Find token-index of last character of step k for k in 0..n_steps-1.
    end_char[k] = (start of "Step k+1") - 1, with fallback to text_len-1 for last step.
    """
    step_char = {}
    for m in STEP_RE.finditer(text):
        step_char[int(m.group(1))] = m.start() + 1   # +1 to skip leading newline
    out = []
    text_len = len(text)
    for k in range(n_steps):
        end_char = (step_char[k + 1] - 1) if (k + 1) in step_char else (text_len - 1)
        tok_idx = 0
        for i, (s, e) in enumerate(offsets):
            if e == 0 and s == 0: continue
            if s <= end_char < e: tok_idx = i; break
            if s > end_char: tok_idx = max(0, i - 1); break
            tok_idx = i
        out.append(tok_idx)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input_jsonl")
    p.add_argument("output_npz")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--shard", type=str, default="0/1")
    p.add_argument("--max-len", type=int, default=40000)
    p.add_argument("--max-steps", type=int, default=80)
    args = p.parse_args()

    shard_i, shard_n = map(int, args.shard.split("/"))
    torch.cuda.set_device(args.gpu)
    device = f"cuda:{args.gpu}"

    from transformers import AutoTokenizer, AutoModel, AutoConfig
    print(f"[extract_ps] model={MODEL} gpu={args.gpu} shard={shard_i}/{shard_n}", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    cfg = AutoConfig.from_pretrained(MODEL)
    native = getattr(cfg, "max_position_embeddings", 32768)
    if args.max_len > native:
        factor = max(1.25, args.max_len / native)
        cfg.rope_scaling = {"type": "yarn", "factor": factor,
                            "original_max_position_embeddings": native}
        print(f"  enabling YaRN rope_scaling: factor={factor:.2f}", flush=True)
    model = AutoModel.from_pretrained(
        MODEL, config=cfg, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": device})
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

    metas, step_hs_list, step_mask_list, last_hs_list = [], [], [], []
    skipped = skipped_no_step_end = 0
    t0 = time.time()
    for ri, rec in enumerate(recs):
        n_steps = len(rec["turns"])
        if n_steps == 0 or n_steps > args.max_steps:
            skipped += 1; continue
        try:
            msgs = render_messages(rec)
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        except Exception as e:
            print(f"    [warn] render failed for {rec.get('id')}: {e}", flush=True)
            skipped += 1; continue

        enc = tok(text, return_offsets_mapping=True, add_special_tokens=False,
                  return_tensors="pt", truncation=True, max_length=args.max_len)
        ids = enc["input_ids"].to(device)
        seq_len = ids.shape[1]
        offsets = enc["offset_mapping"][0].tolist()
        if seq_len >= args.max_len:
            skipped += 1; continue

        step_end_idx = step_end_positions(text, offsets, n_steps)
        clamped = [min(seq_len - 1, max(0, p)) for p in step_end_idx]
        if len(set(clamped)) < max(1, min(n_steps, 2)):
            skipped_no_step_end += 1; continue

        with torch.no_grad():
            out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
        hs = torch.stack([h[0] for h in out.hidden_states], dim=0)  # [L+1, S, H]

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
            "split": rec["split"], "gt_step": rec["gt_step"], "n_steps": n_steps,
            "step_labels": rec.get("step_labels"),
        })

        if (ri + 1) % 50 == 0:
            elapsed = time.time() - t0
            rate = (ri + 1) / elapsed
            eta = (len(recs) - ri - 1) / max(rate, 1e-6)
            print(f"    {ri+1}/{len(recs)}  {rate:.2f} traj/s  eta={eta:.0f}s  "
                  f"skipped={skipped}+{skipped_no_step_end}", flush=True)

    print(f"  done {len(metas)} kept, {skipped} max-len skipped, "
          f"{skipped_no_step_end} no-step-end skipped, dt={time.time()-t0:.1f}s")

    os.makedirs(os.path.dirname(args.output_npz) or ".", exist_ok=True)
    np.savez_compressed(
        args.output_npz,
        step_hs=np.stack(step_hs_list, axis=0) if step_hs_list else np.zeros((0, args.max_steps, num_layers, hidden), dtype=np.float16),
        step_mask=np.stack(step_mask_list, axis=0) if step_mask_list else np.zeros((0, args.max_steps), dtype=np.int8),
        last_hs=np.stack(last_hs_list, axis=0) if last_hs_list else np.zeros((0, num_layers, hidden), dtype=np.float16),
        metas=np.array(metas, dtype=object),
    )
    print(f"  wrote {args.output_npz}")


if __name__ == "__main__":
    main()
