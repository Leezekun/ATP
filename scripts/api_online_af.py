"""ONLINE auditing via API (OpenRouter), on unified af.test (with tools).
Per-prefix walk current_step=k, first-alarm halt (pred_step>=0), matching our
other  online rows (prompt_af.py). Concurrent over trajectories (each traj's
prefix walk is sequential due to halt). Resume-safe. Records pred_step + n_calls
+ prompt/gen tokens (for inference cost).
Out: results/phase2/apionline_<tag>/online.jsonl
"""
import sys, json, os, time, argparse, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, "external/agentforesight")
from inference.prompts import build_messages, parse_response
from openai import OpenAI

MODELS = {  # tag -> (model id, provider, reasoning effort)
    "deepseek-v4-pro":   ("deepseek/deepseek-v4-pro",        "openrouter", "low"),
    "deepseek-v4-flash": ("deepseek/deepseek-v4-flash",      "openrouter", "low"),
    "gpt-5.4":           ("gpt-5.4",                         "openai",     "low"),
    # --- : filling AF for the three judges that previously had only APB ---
    "gemini-3-flash":    ("google/gemini-3-flash-preview",   "openrouter", "low"),
    "deepseek-v3.2":     ("deepseek/deepseek-v3.2",          "openrouter", "low"),
    "kimi-k2.5":         ("moonshotai/kimi-k2.5",            "openrouter", "low"),
}
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="deepseek-v4-pro", choices=list(MODELS))
ap.add_argument("--concurrency", type=int, default=8)
ap.add_argument("--max-out", type=int, default=8000)
ap.add_argument("--retries", type=int, default=2)
ap.add_argument("--limit", type=int, default=0, help="smoke test: only first N trajectories (0=all)")
a = ap.parse_args()
MODEL_ID, PROVIDER, REFF = MODELS[a.tag]

# key from .env (values may be quote-wrapped, matching run_api_judges loader)
for line in open(".env"):
    line = line.strip()
    if "=" not in line: continue
    k, v = line.split("=", 1); v = v.strip()
    if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
        v = v[1:-1]
    if v: os.environ[k] = v
if PROVIDER == "openai":
    assert os.environ.get("OPENAI_API_KEY"), "OPENAI_API_KEY missing/empty in .env"
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])              # OpenAI direct
else:
    assert os.environ.get("OPENROUTER_API_KEY"), "OPENROUTER_API_KEY missing/empty in .env"
    client = OpenAI(api_key=os.environ["OPENROUTER_API_KEY"], base_url="https://openrouter.ai/api/v1")

recs = [json.loads(l) for l in open("unified/af.test.jsonl")]
outdir = f"results/phase2/apionline_{a.tag}"; os.makedirs(outdir, exist_ok=True)
out = f"{outdir}/online.jsonl"
done = set()
if os.path.exists(out):
    for l in open(out):
        try: done.add(json.loads(l)["id"])
        except: pass
todo = [r for r in recs if r["id"] not in done]
if a.limit > 0: todo = todo[:a.limit]
print(f"[apionline {a.tag}] {len(todo)}/{len(recs)} to do (resume skip {len(done)})", flush=True)

lock = threading.Lock()
fout = open(out, "a", buffering=1)
t0 = time.time(); n_done = [0]

def call(msgs):
    for att in range(a.retries + 1):
        try:
            if PROVIDER == "openai":
                # GPT-5.x: max_completion_tokens, reasoning_effort, default temperature (rejects temp!=1)
                resp = client.chat.completions.create(
                    model=MODEL_ID, messages=msgs,
                    max_completion_tokens=a.max_out, reasoning_effort=REFF)
            else:
                resp = client.chat.completions.create(
                    model=MODEL_ID, messages=msgs, max_tokens=a.max_out,
                    temperature=0, seed=42, extra_body={"reasoning": {"effort": REFF}})
            raw = resp.choices[0].message.content or ""
            u = resp.usage
            return raw, (u.prompt_tokens if u else 0), (u.completion_tokens if u else 0)
        except Exception as e:
            if att == a.retries: return "", 0, 0
            # exponential backoff (helps free-tier 429 "rate-limited upstream"); cap 90s
            time.sleep(min(90, 5 * (2 ** att)))

def process(r):
    turns = r["turns"]; tools = r.get("tools"); pred_step = -1; n_calls = 0; ptok = 0; gtok = 0
    for k in range(len(turns)):
        msgs = build_messages(turns, tools=tools, current_step=k)
        raw, pin, pout = call(msgs); n_calls += 1; ptok += pin; gtok += pout
        v = parse_response(raw)
        if v.valid and v.pred_step >= 0:
            pred_step = v.pred_step; break
    rec = {"id": r["id"], "gt_step": r["gt_step"], "pred_step": pred_step,
           "n_calls": n_calls, "prompt_tokens": ptok, "gen_tokens": gtok}
    with lock:
        fout.write(json.dumps(rec) + "\n"); n_done[0] += 1
        if n_done[0] % 10 == 0:
            rate = n_done[0] / (time.time() - t0)
            print(f"  {n_done[0]}/{len(todo)} {rate:.3f} traj/s eta={(len(todo)-n_done[0])/max(rate,1e-6):.0f}s", flush=True)
    return rec

with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
    list(as_completed([ex.submit(process, r) for r in todo]))
fout.close()
print(f"[apionline {a.tag}] DONE -> {out}", flush=True)
