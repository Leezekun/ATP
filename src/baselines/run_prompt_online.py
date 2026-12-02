"""Online auditing protocol for Prompt baseline (AgentForesight Definition 2.2).

At each step k=0..N-1, query LM with prefix tau_{0:k}. Halt on first parseable ALARM.
Outputs: per-traj record with predicted alarm step (or SAFE) and per-step verdicts.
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


def online_audit_one(tok, model, chat_kwargs, rec, device, max_new=512):
    """Walk each prefix; halt on first parseable ALARM. Return (pred_step, num_calls, verdicts)."""
    turns = rec.get("turns") or []
    task_desc = rec.get("task_desc")
    n = len(turns)
    verdicts = []
    for k in range(n):
        prefix = turns[:k+1]
        msgs = build_messages(prefix, record_task_desc=task_desc)
        prompt = tok.apply_chat_template(msgs, tokenize=False,
                                          add_generation_prompt=True, **chat_kwargs)
        inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=32000).to(device)
        in_len = inputs.input_ids.shape[1]
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new,
                                  do_sample=False, pad_token_id=tok.eos_token_id)
        gen_ids = out[0, in_len:]
        raw = tok.decode(gen_ids, skip_special_tokens=True)
        v = parse_response(raw)
        is_alarm = v.valid and v.pred_step >= 0 and v.pred_step <= k
        verdicts.append({"k": k, "valid": v.valid, "pred_step": v.pred_step, "raw": raw[:300]})
        if is_alarm:
            return v.pred_step, k+1, verdicts
    return -1, n, verdicts


def process_dataset(tok, model, chat_kwargs, ds, device, bb_tag, max_new=512,
                     shard_id=None, n_shards=None):
    in_path = BASE / f"unified/{ds}.test.jsonl"
    if shard_id is not None:
        out_path = OUT_DIR / f"prompt_online_{bb_tag}_{ds}.shard{shard_id}of{n_shards}.jsonl"
    else:
        out_path = OUT_DIR / f"prompt_online_{bb_tag}_{ds}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids = set()
    if out_path.exists():
        for line in open(out_path):
            try: done_ids.add(json.loads(line)["id"])
            except: pass

    recs = [json.loads(l) for l in open(in_path)]
    # Sharding: take every n_shards-th record starting at shard_id (round-robin)
    if shard_id is not None and n_shards is not None:
        recs = [r for i, r in enumerate(recs) if i % n_shards == shard_id]
    todo = [r for r in recs if r["id"] not in done_ids]
    print(f"[{bb_tag} {ds} online] {len(todo)}/{len(recs)} to do (resume skip {len(done_ids)})",
          flush=True)
    if not todo: return

    fout = open(out_path, "a", buffering=1)
    t0 = time.time()
    for i, rec in enumerate(todo):
        try:
            pred_step, n_calls, _ = online_audit_one(tok, model, chat_kwargs, rec, device, max_new)
            pred_failure = pred_step >= 0
            fout.write(json.dumps({
                "id": rec["id"], "gt_step": rec["gt_step"],
                "pred_failure": pred_failure, "pred_step": pred_step,
                "n_lm_calls": n_calls,
                "n_turns": len(rec.get("turns") or []),
            }) + "\n")
        except Exception as e:
            fout.write(json.dumps({
                "id": rec["id"], "gt_step": rec["gt_step"],
                "pred_failure": False, "pred_step": -1,
                "error": str(e)[:200],
            }) + "\n")
        if (i+1) % 10 == 0 or i == len(todo) - 1:
            el = time.time() - t0
            rate = (i+1) / max(el, 1e-6)
            eta = (len(todo) - i - 1) / max(rate, 1e-6)
            print(f"  [{bb_tag} {ds} online] {i+1}/{len(todo)}  {rate:.2f} traj/s  eta={eta:.0f}s",
                  flush=True)
    fout.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=list(BACKBONES.keys()))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--shard-id", type=int, default=None, help="0-indexed shard")
    ap.add_argument("--n-shards", type=int, default=None)
    ap.add_argument("--max-new", type=int, default=512)  # smaller for online (most verdicts short)
    args = ap.parse_args()

    load_env()
    torch.manual_seed(42)

    hf_id, chat_kwargs = BACKBONES[args.backbone]
    print(f"[{args.backbone} online] loading {hf_id} on {args.device}...", flush=True)
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True,
                                          token=os.environ.get("HF_TOKEN"))
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        hf_id, torch_dtype=torch.bfloat16, device_map=args.device,
        trust_remote_code=True, token=os.environ.get("HF_TOKEN"),
        attn_implementation="sdpa",
    )
    model.eval()
    vram_gb = torch.cuda.max_memory_allocated(args.device) / 1e9
    print(f"[{args.backbone} online] loaded in {time.time()-t0:.1f}s, VRAM {vram_gb:.1f} GB",
          flush=True)

    for ds in args.datasets:
        process_dataset(tok, model, chat_kwargs, ds, args.device, args.backbone, args.max_new,
                         shard_id=args.shard_id, n_shards=args.n_shards)

    print(f"[{args.backbone} online] === DONE ===", flush=True)


if __name__ == "__main__":
    main()
