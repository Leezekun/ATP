"""Phase A — 3 LLM-as-Judge API models × 4 datasets × 1 seed (greedy).

Models:
- GPT-5.4              (OpenAI direct, OPENAI_API_KEY)
- Gemini 3.5 Flash     (OpenRouter, OPENROUTER_API_KEY, temperature=0)
- DeepSeek V4 Pro      (OpenRouter, OPENROUTER_API_KEY, temperature=0)

All 3 models use:
- Method A AF-derived auditor prompt (af_compat.prompts.build_messages)
- reasoning_effort='low' to cap hidden CoT
- max_tokens / max_completion_tokens=8000
- seed=42 (best-effort determinism)
- 1 retry on unparseable output
- concurrent=20 workers per (model, dataset) for throughput
- resume support: skip already-completed (id, model, dataset) cells

Output: results/baselines/api_judge_{model}_{ds}.jsonl (12 files)
Total: 3 models × 4 datasets × 760 traj ≈ 2280 API calls, ~30-50 min wall
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, "src")
from af_compat.prompts import build_messages, parse_response


BASE = Path(".")
OUT_DIR = BASE / "results/baselines"

MODELS = [
    # (tag, provider, hf-style id, reasoning_effort)
    ("gpt-5.4",          "openai",     "gpt-5.4",                       "low"),
    ("gpt-5.5",          "openai",     "gpt-5.5",                       "low"),
    ("gemini-3.5-flash", "openrouter", "google/gemini-3.5-flash",       "low"),
    ("deepseek-v4-pro",  "openrouter", "deepseek/deepseek-v4-pro",      "low"),
    ("deepseek-v4-flash","openrouter", "deepseek/deepseek-v4-flash",    "low"),
    ("claude-opus-4.7",  "openrouter", "anthropic/claude-opus-4.7",     "minimal"),  # cap reasoning for cost
]

DATASETS = ["ah", "af", "apb", "ww", "ah347"]  # ah347 = 347 balanced AH eval (ah_reformat rendering), apple-to-apple w/ ATP


def load_env():
    env_path = BASE / ".env"
    for line in open(env_path):
        line = line.strip()
        if "=" not in line: continue
        k, v = line.split("=", 1)
        v = v.strip()
        if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
            v = v[1:-1]
        os.environ[k] = v


def _is_valid(raw: str) -> bool:
    if not raw: return False
    v = parse_response(raw)
    return v.valid


def call_openai(client, model, msgs, max_out=8000, reasoning_effort="low"):
    """GPT-5.x: temperature=0 unsupported; seed=42 best-effort."""
    resp = client.chat.completions.create(
        model=model, messages=msgs,
        max_completion_tokens=max_out,
        reasoning_effort=reasoning_effort,
        seed=42,
    )
    raw = resp.choices[0].message.content or ""
    usage = {
        "input_tok": resp.usage.prompt_tokens if resp.usage else 0,
        "output_tok": resp.usage.completion_tokens if resp.usage else 0,
        "finish_reason": resp.choices[0].finish_reason,
    }
    return raw, usage


def call_openrouter(client, model, msgs, max_out=8000, reasoning_effort="low"):
    """Gemini / DeepSeek / Claude via OpenRouter: temperature=0 supported, reasoning.effort variable."""
    resp = client.chat.completions.create(
        model=model, messages=msgs,
        max_tokens=max_out,
        temperature=0,
        seed=42,
        extra_body={"reasoning": {"effort": reasoning_effort}},
    )
    raw = resp.choices[0].message.content or ""
    usage = {
        "input_tok": resp.usage.prompt_tokens if resp.usage else 0,
        "output_tok": resp.usage.completion_tokens if resp.usage else 0,
        "finish_reason": resp.choices[0].finish_reason,
    }
    return raw, usage


def run_one(client, provider, model_id, msgs, reasoning_effort="low", retries=1):
    total_in = total_out = 0
    last_raw = ""
    last_finish = ""
    for attempt in range(retries + 1):
        try:
            if provider == "openai":
                raw, usage = call_openai(client, model_id, msgs, reasoning_effort=reasoning_effort)
            else:
                raw, usage = call_openrouter(client, model_id, msgs, reasoning_effort=reasoning_effort)
            total_in += usage["input_tok"]; total_out += usage["output_tok"]
            last_raw = raw; last_finish = usage["finish_reason"]
            if _is_valid(raw):
                break
        except Exception as e:
            last_raw = ""; last_finish = f"ERROR:{str(e)[:80]}"
            time.sleep(2)
    return last_raw, total_in, total_out, last_finish


def process_dataset(model_tag, provider, model_id, ds, reasoning_effort="low", concurrency=20):
    """Process one (model, dataset) cell with concurrent workers and resume support."""
    in_path = BASE / f"unified/{ds}.test.jsonl"
    out_path = OUT_DIR / f"api_judge_{model_tag}_{ds}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # resume: skip already done
    done_ids = set()
    if out_path.exists():
        for line in open(out_path):
            try:
                d = json.loads(line)
                done_ids.add(d["id"])
            except Exception:
                pass

    recs = [json.loads(l) for l in open(in_path)]
    todo = [r for r in recs if r["id"] not in done_ids]
    print(f"[api-judge {model_tag} {ds}] {len(todo)}/{len(recs)} to do (resume skip {len(done_ids)})")
    if not todo:
        return 0, 0, 0.0

    from openai import OpenAI
    if provider == "openai":
        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    else:
        client = OpenAI(api_key=os.environ["OPENROUTER_API_KEY"],
                         base_url="https://openrouter.ai/api/v1")

    fout = open(out_path, "a", buffering=1)  # line-buffered for crash safety
    total_in = total_out = 0
    t0 = time.time()

    def task(rec):
        msgs = build_messages(rec.get("turns") or [], record_task_desc=rec.get("task_desc"))
        raw, in_tok, out_tok, fin = run_one(client, provider, model_id, msgs, reasoning_effort=reasoning_effort)
        v = parse_response(raw)
        pred_fail = v.valid and v.pred_step >= 0
        pred_step = v.pred_step if pred_fail else -1
        return {
            "id": rec["id"], "gt_step": rec["gt_step"],
            "pred_failure": pred_fail, "pred_step": pred_step,
            "pred_agent": v.pred_agent, "valid": v.valid,
            "raw": raw, "finish_reason": fin,
            "input_tok": in_tok, "output_tok": out_tok,
        }

    with cf.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = {ex.submit(task, r): r for r in todo}
        for i, fut in enumerate(cf.as_completed(futures)):
            r = futures[fut]
            try:
                result = fut.result()
            except Exception as e:
                result = {"id": r["id"], "gt_step": r["gt_step"],
                         "pred_failure": False, "pred_step": -1,
                         "error": str(e)[:200]}
            fout.write(json.dumps(result) + "\n")
            total_in += result.get("input_tok", 0); total_out += result.get("output_tok", 0)
            if (i + 1) % 25 == 0 or i == len(todo) - 1:
                el = time.time() - t0
                rate = (i + 1) / max(el, 1e-6)
                eta = (len(todo) - i - 1) / max(rate, 1e-6)
                print(f"  [{model_tag} {ds}] {i+1}/{len(todo)}  {rate:.2f} req/s  in={total_in/1000:.0f}K out={total_out/1000:.0f}K  eta={eta:.0f}s")
    fout.close()
    return total_in, total_out, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None, help="filter model tags")
    ap.add_argument("--datasets", nargs="+", default=None, help="filter dataset tags")
    ap.add_argument("--concurrency", type=int, default=20)
    args = ap.parse_args()

    load_env()
    assert os.environ.get("OPENAI_API_KEY"), "missing OPENAI_API_KEY"
    assert os.environ.get("OPENROUTER_API_KEY"), "missing OPENROUTER_API_KEY"

    models = [m for m in MODELS if (args.models is None or m[0] in args.models)]
    datasets = [d for d in DATASETS if (args.datasets is None or d in args.datasets)]
    print(f"[api-judge] models={[m[0] for m in models]}, datasets={datasets}, concurrency={args.concurrency}", flush=True)

    total_in = total_out = 0
    t0 = time.time()
    for model_tag, provider, model_id, reff in models:
        for ds in datasets:
            tin, tout, dt = process_dataset(model_tag, provider, model_id, ds,
                                              reasoning_effort=reff,
                                              concurrency=args.concurrency)
            total_in += tin; total_out += tout

    dt = time.time() - t0
    print(f"\n[api-judge] === DONE in {dt:.0f}s ===")
    print(f"  total input_tok = {total_in/1e6:.2f}M")
    print(f"  total output_tok = {total_out/1e6:.2f}M")


if __name__ == "__main__":
    main()
