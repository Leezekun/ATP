"""Phase B — local backbones × 4 datasets × 1 seed (greedy T=0).

Backbones:
- Qwen 2.5-7B-Instruct
- Qwen 3-8B (with enable_thinking=False)
- Llama 3.2-3B-Instruct
- Gemma 3-4b-it (re-added 2026-05-23 for 8-GPU sharded run)

Single process loads ONE backbone, runs all 4 datasets sequentially on assigned GPU.
Launch parallel processes via run_phase_b.sh / run_phase_b_gemma.sh.

Optional sharding (--shard i --num-shards N): when N>1, the process handles only
records whose index satisfies `idx % N == i`, and writes to
`prompt_{backbone}_{ds}.shard{i}of{N}.jsonl`. Concat post hoc to get the standard
`prompt_{backbone}_{ds}.jsonl` file.

Config:
- bfloat16 + attn_implementation="sdpa" (matches SFT train_lora.py)
- do_sample=False (greedy T=0)
- max_new_tokens=2000
- torch.manual_seed(42)
- Method A AF-derived auditor prompt + af_compat.parse_response

Output: results/baselines/prompt_{backbone}_{ds}.jsonl (or per-shard variant)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, "src")
from af_compat.prompts import build_messages, parse_response


BASE = Path(".")
OUT_DIR = BASE / "results/baselines"

BACKBONES = {
    "qwen25-7b":  ("Qwen/Qwen2.5-7B-Instruct", {}),
    "qwen3-8b":   ("Qwen/Qwen3-8B",            {"enable_thinking": False}),
    "llama32-3b": ("meta-llama/Llama-3.2-3B-Instruct", {}),
    "gemma3-4b":  ("google/gemma-3-4b-it",     {}),
}

DATASETS = ["ah", "af", "apb", "ww"]


def load_env():
    for line in open(BASE / ".env"):
        line = line.strip()
        if "=" not in line: continue
        k, v = line.split("=", 1)
        v = v.strip()
        if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
            v = v[1:-1]
        os.environ[k] = v


def process_dataset(tok, model, chat_kwargs, ds, device, bb_tag, max_new=2000,
                    shard=0, num_shards=1):
    in_path = BASE / f"unified/{ds}.test.jsonl"
    if num_shards > 1:
        out_path = OUT_DIR / f"prompt_{bb_tag}_{ds}.shard{shard}of{num_shards}.jsonl"
    else:
        out_path = OUT_DIR / f"prompt_{bb_tag}_{ds}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids = set()
    if out_path.exists():
        for line in open(out_path):
            try: done_ids.add(json.loads(line)["id"])
            except: pass

    recs = [json.loads(l) for l in open(in_path)]
    if num_shards > 1:
        recs = [r for i, r in enumerate(recs) if i % num_shards == shard]
    todo = [r for r in recs if r["id"] not in done_ids]
    print(f"[{bb_tag} {ds} shard {shard}/{num_shards}] {len(todo)}/{len(recs)} to do "
          f"(resume skip {len(done_ids)})", flush=True)
    if not todo:
        return

    fout = open(out_path, "a", buffering=1)
    t0 = time.time()
    for i, rec in enumerate(todo):
        try:
            msgs = build_messages(rec.get("turns") or [], record_task_desc=rec.get("task_desc"))
            prompt = tok.apply_chat_template(msgs, tokenize=False,
                                              add_generation_prompt=True, **chat_kwargs)
            inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=32000).to(device)
            input_len = inputs.input_ids.shape[1]
            with torch.no_grad():
                out = model.generate(
                    **inputs, max_new_tokens=max_new,
                    do_sample=False, pad_token_id=tok.eos_token_id,
                )
            gen_ids = out[0, input_len:]
            raw = tok.decode(gen_ids, skip_special_tokens=True)
            v = parse_response(raw)
            pred_fail = v.valid and v.pred_step >= 0
            pred_step = v.pred_step if pred_fail else -1
            fout.write(json.dumps({
                "id": rec["id"], "gt_step": rec["gt_step"],
                "pred_failure": pred_fail, "pred_step": pred_step,
                "pred_agent": v.pred_agent, "valid": v.valid, "raw": raw,
                "input_tok": input_len, "output_tok": int(gen_ids.shape[0]),
            }) + "\n")
        except Exception as e:
            fout.write(json.dumps({
                "id": rec["id"], "gt_step": rec["gt_step"],
                "pred_failure": False, "pred_step": -1,
                "error": str(e)[:200],
            }) + "\n")
        if (i + 1) % 20 == 0 or i == len(todo) - 1:
            el = time.time() - t0
            rate = (i + 1) / max(el, 1e-6)
            eta = (len(todo) - i - 1) / max(rate, 1e-6)
            print(f"  [{bb_tag} {ds}] {i+1}/{len(todo)}  {rate:.2f} req/s  eta={eta:.0f}s", flush=True)
    fout.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=list(BACKBONES.keys()))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--shard", type=int, default=0,
                    help="shard index (0-based); only records where idx %% num_shards == shard are processed")
    ap.add_argument("--num-shards", type=int, default=1,
                    help="total number of shards; >1 enables per-shard output naming")
    args = ap.parse_args()
    assert 0 <= args.shard < args.num_shards or args.num_shards == 1, \
        f"shard {args.shard} out of range for num_shards {args.num_shards}"

    load_env()
    torch.manual_seed(42)

    hf_id, chat_kwargs = BACKBONES[args.backbone]
    print(f"[{args.backbone}] loading {hf_id} on {args.device}...", flush=True)
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True,
                                          token=os.environ.get("HF_TOKEN"))
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        hf_id, torch_dtype=torch.bfloat16,
        device_map=args.device, trust_remote_code=True,
        token=os.environ.get("HF_TOKEN"), attn_implementation="sdpa",
    )
    model.eval()
    vram_gb = torch.cuda.max_memory_allocated(args.device) / 1e9
    print(f"[{args.backbone}] loaded in {time.time()-t0:.1f}s, VRAM {vram_gb:.1f} GB", flush=True)

    for ds in args.datasets:
        process_dataset(tok, model, chat_kwargs, ds, args.device, args.backbone,
                        shard=args.shard, num_shards=args.num_shards)

    print(f"[{args.backbone}] === DONE ===", flush=True)


if __name__ == "__main__":
    main()
