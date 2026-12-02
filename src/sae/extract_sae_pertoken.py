"""extract_sae_pertoken.py — sparse-autoencoder analysis, PASS 1 (GPU/model). DO NOT run while other jobs hold Qwen3-8B.

Per trajectory: render observer text → forward Qwen3-8B once → take resid at one layer
(hs_index = Qwen-Scope layer + 1) → SAE-encode EVERY token (TopK-50) → store the sparse
per-token activations (top-50 idx+val) + per-step span/sub-span token ranges + metadata.

This is the ONLY model pass. All pooling / sub-span / top-K / repr axes are then derived
cheaply on CPU by build_features.py (PASS 2) from this sparse store — no model reload.

Output npz: object array `trajs`, each = dict(id, domain, gt_step, n_steps, seq_len,
  tok_idx[T,50] int32, tok_val[T,50] f16, steps=[{whole,thought,action,content,end,role}], meta=[...]).
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, "src")
from af_compat.prompts import build_messages
from probing.extract_hidden_observer import find_step_end_token_indices
from sae.sae_spans import find_substep_token_ranges, step_metadata


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input_jsonl"); p.add_argument("output_npz")
    p.add_argument("--sae", required=True, help="layer{L}.sae.pt")
    p.add_argument("--hs-index", type=int, required=True, help="= Qwen-Scope layer + 1")
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--gpu", type=int, default=7)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--k", type=int, default=50)
    p.add_argument("--max-len", type=int, default=40000)
    p.add_argument("--max-steps", type=int, default=80)
    p.add_argument("--chunk", type=int, default=8192)
    args = p.parse_args()
    si, sn = map(int, args.shard.split("/"))
    dev = f"cuda:{args.gpu}"
    torch.cuda.set_device(args.gpu)

    from transformers import AutoTokenizer, AutoModel, AutoConfig
    tok = AutoTokenizer.from_pretrained(args.model)
    cfg = AutoConfig.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model, config=cfg, torch_dtype=torch.bfloat16,
                                      attn_implementation="sdpa", device_map={"": dev}).eval()
    sae = torch.load(args.sae, map_location="cpu", weights_only=True)
    W_enc = sae["W_enc"].to(dev).float(); b_enc = sae["b_enc"].to(dev).float()
    print(f"[pass1] model={args.model} hs_index={args.hs_index} d_sae={W_enc.shape[0]} k={args.k}", flush=True)

    recs = [json.loads(l) for l in open(args.input_jsonl)]
    recs = [r for i, r in enumerate(recs) if i % sn == si]
    trajs = []
    skipped = 0
    t0 = time.time()
    for ri, rec in enumerate(recs):
        turns = rec["turns"]; n_steps = len(turns)
        if n_steps == 0 or n_steps > args.max_steps:
            skipped += 1; continue
        try:
            msgs = build_messages(turns, tools=rec.get("tools"), record_task_desc=rec.get("task_desc"))
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        except Exception:
            skipped += 1; continue
        ends = find_step_end_token_indices(text, n_steps, tok, strategy="newline")
        subs = find_substep_token_ranges(text, n_steps, tok, max_len=args.max_len)
        if ends is None or subs is None:
            skipped += 1; continue
        enc = tok(text, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=args.max_len)
        ids = enc["input_ids"].to(dev); seq = ids.shape[1]
        if seq >= args.max_len:
            skipped += 1; continue
        with torch.no_grad():
            out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
        x = out.hidden_states[args.hs_index][0].float()        # [seq, 4096]
        idx_buf = np.zeros((seq, args.k), np.int32); val_buf = np.zeros((seq, args.k), np.float16)
        for c in range(0, seq, args.chunk):
            pre = torch.relu(x[c:c + args.chunk] @ W_enc.T + b_enc)
            v, ii = pre.topk(args.k, dim=-1)
            idx_buf[c:c + args.chunk] = ii.cpu().numpy(); val_buf[c:c + args.chunk] = v.to(torch.float16).cpu().numpy()
        clamp = lambda t: None if t is None else (min(t[0], seq - 1), min(t[1], seq - 1))
        steps = []
        for k in range(n_steps):
            s = subs[k]
            steps.append({"whole": clamp(s["whole"]), "thought": clamp(s["thought"]),
                          "action": clamp(s["action"]), "content": clamp(s["content"]),
                          "end": min(ends[k], seq - 1), "role": turns[k].get("role", "")})
        trajs.append({"id": rec["id"], "domain": rec["domain"], "gt_step": rec["gt_step"],
                      "n_steps": n_steps, "seq_len": seq, "tok_idx": idx_buf, "tok_val": val_buf,
                      "steps": steps, "meta": step_metadata(turns)})
        if (ri + 1) % 50 == 0:
            print(f"  {ri+1}/{len(recs)} kept={len(trajs)} skip={skipped} {(ri+1)/(time.time()-t0):.2f} traj/s", flush=True)

    os.makedirs(os.path.dirname(args.output_npz) or ".", exist_ok=True)
    np.savez_compressed(args.output_npz, trajs=np.array(trajs, dtype=object),
                        d_sae=W_enc.shape[0], hs_index=args.hs_index, k=args.k)
    chk = np.load(args.output_npz, allow_pickle=True)   # verify (npz non-atomic guard)
    print(f"[pass1] wrote {len(chk['trajs'])} trajs ({skipped} skipped) -> {args.output_npz} "
          f"{os.path.getsize(args.output_npz)/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
