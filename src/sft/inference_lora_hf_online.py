"""Online auditing protocol for SFT-LoRA Method A baseline (AgentForesight Def 2.2).

At each step k=0..N-1, query SFT-tuned model with prefix tau_{0:k}. Halt on first
parseable ALARM. Outputs per-traj record with predicted alarm step.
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


def online_audit_one(tok, model, chat_kwargs, rec, device, max_new=512):
    """Walk each prefix; halt on first parseable ALARM. Return (pred_step, num_calls)."""
    turns = rec.get("turns") or []
    task_desc = rec.get("task_desc")
    n = len(turns)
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
        if is_alarm:
            return v.pred_step, k+1
    return -1, n


def process_dataset(tok, model, chat_kwargs, in_path, out_path, max_new=512):
    in_p = Path(in_path)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    done_ids = set()
    if out_p.exists():
        for line in open(out_p):
            try: done_ids.add(json.loads(line)["id"])
            except: pass

    # Load raw trajectories (turns + gt_step + id) — re-read from unified
    ds_name = in_p.stem.replace(".test", "")
    raw_path = BASE / f"unified/{ds_name}.test.jsonl"
    recs = [json.loads(l) for l in open(raw_path)]
    todo = [r for r in recs if r["id"] not in done_ids]
    print(f"[sft-online {ds_name}] {len(todo)}/{len(recs)} to do", flush=True)
    if not todo: return

    fout = open(out_p, "a", buffering=1)
    t0 = time.time()
    for i, rec in enumerate(todo):
        try:
            pred_step, n_calls = online_audit_one(tok, model, chat_kwargs, rec, "cuda:0", max_new)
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
            print(f"  [sft-online {ds_name}] {i+1}/{len(todo)} {rate:.2f} traj/s eta={eta:.0f}s",
                  flush=True)
    fout.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--inputs", nargs="+", required=True,
                    help="in:out pairs, in path is in data/sft_A/ but we re-read from unified/")
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--enable-thinking", action="store_true",
                    help="Qwen3 only: keep thinking ON. REQUIRED when SFT targets contain <think> blocks "
                         "(e.g. AF prefix label-only/reason-aug) — forcing it off makes the model skip <think> "
                         "and degenerate (always-alarm). Default off keeps legacy behavior for think-free SFT.")
    args = ap.parse_args()

    print(f"[sft-online] base={args.base_model} adapter={args.adapter}", flush=True)
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, device_map="cuda:0",
        trust_remote_code=True, attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()
    print(f"[sft-online] adapter loaded", flush=True)

    chat_kwargs = {}
    if "Qwen3" in args.base_model:
        chat_kwargs = {"enable_thinking": bool(args.enable_thinking)}

    for pair in args.inputs:
        in_path, out_path = pair.split(":")
        process_dataset(tok, model, chat_kwargs, in_path, out_path, args.max_new)

    print(f"[sft-online] === DONE ===", flush=True)


if __name__ == "__main__":
    main()
