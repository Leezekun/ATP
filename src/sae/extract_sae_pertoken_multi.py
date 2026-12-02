"""extract_sae_pertoken_multi.py — like extract_sae_pertoken but encodes MULTIPLE layers in ONE
forward pass (model forward is the cost; SAE encodes are cheap). Writes one per-layer npz each in
the single-layer store format, so build_features.py reads them unchanged.

--layers "8,12,28" with --sae-dir holding layer{L}.sae.pt; Qwen-Scope layer L = hidden_states[L+1].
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
    p.add_argument("input_jsonl"); p.add_argument("out_dir")
    p.add_argument("--layers", required=True, help="comma list of Qwen-Scope layer indices")
    p.add_argument("--sae-dir", default="models/qwen_scope")
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--gpu", type=int, default=7); p.add_argument("--k", type=int, default=50)
    p.add_argument("--max-len", type=int, default=40000); p.add_argument("--max-steps", type=int, default=80)
    p.add_argument("--chunk", type=int, default=8192); p.add_argument("--out-name", default="af.train.npz")
    args = p.parse_args()
    layers = [int(x) for x in args.layers.split(",")]
    dev = f"cuda:{args.gpu}"; torch.cuda.set_device(args.gpu)

    from transformers import AutoTokenizer, AutoModel, AutoConfig
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model, config=AutoConfig.from_pretrained(args.model),
                                      torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                                      device_map={"": dev}).eval()
    saes = {}
    for L in layers:
        s = torch.load(f"{args.sae_dir}/layer{L}.sae.pt", map_location="cpu", weights_only=True)
        saes[L] = (s["W_enc"].to(dev).float(), s["b_enc"].to(dev).float())
    d_sae = saes[layers[0]][0].shape[0]
    print(f"[multi] layers={layers} d_sae={d_sae} k={args.k}", flush=True)

    recs = [json.loads(l) for l in open(args.input_jsonl)]
    buckets = {L: [] for L in layers}
    skipped = 0; t0 = time.time()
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
        clamp = lambda t: None if t is None else (min(t[0], seq - 1), min(t[1], seq - 1))
        steps = [{"whole": clamp(subs[k]["whole"]), "thought": clamp(subs[k]["thought"]),
                  "action": clamp(subs[k]["action"]), "content": clamp(subs[k]["content"]),
                  "end": min(ends[k], seq - 1), "role": turns[k].get("role", "")} for k in range(n_steps)]
        meta = step_metadata(turns)
        for L in layers:
            W_enc, b_enc = saes[L]
            x = out.hidden_states[L + 1][0].float()
            ib = np.zeros((seq, args.k), np.int32); vb = np.zeros((seq, args.k), np.float16)
            for c in range(0, seq, args.chunk):
                pre = torch.relu(x[c:c + args.chunk] @ W_enc.T + b_enc)
                v, ii = pre.topk(args.k, dim=-1)
                ib[c:c + args.chunk] = ii.cpu().numpy(); vb[c:c + args.chunk] = v.to(torch.float16).cpu().numpy()
            buckets[L].append({"id": rec["id"], "domain": rec["domain"], "gt_step": rec["gt_step"],
                               "n_steps": n_steps, "seq_len": seq, "tok_idx": ib, "tok_val": vb,
                               "steps": steps, "meta": meta})
        if (ri + 1) % 50 == 0:
            print(f"  {ri+1}/{len(recs)} kept={len(buckets[layers[0]])} {(ri+1)/(time.time()-t0):.2f} traj/s", flush=True)

    for L in layers:
        od = f"{args.out_dir}/L{L}"; os.makedirs(od, exist_ok=True)
        outp = f"{od}/{args.out_name}"
        np.savez_compressed(outp, trajs=np.array(buckets[L], dtype=object), d_sae=d_sae, hs_index=L + 1, k=args.k)
        assert np.load(outp, allow_pickle=True)["trajs"].shape[0] == len(buckets[L])
        print(f"[multi] wrote L{L}: {len(buckets[L])} trajs -> {outp}", flush=True)
    print(f"[multi] done ({skipped} skipped)", flush=True)


if __name__ == "__main__":
    main()
