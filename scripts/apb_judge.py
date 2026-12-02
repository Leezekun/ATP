""" Setting B — APB judge harness (post-hoc, per-step ternary step_labels).
Uses APB's OWN functions (external/apb/eval/llm_annotation.py) for maximal
faithfulness: JUDGE_RUBRIC + _build_judge_input + _extract_json_object +
_coerce_int_label. Runs on APB ORIGINAL data, the 300-test (total_index split).

Provider routing (same as Setting A): gpt-5.4 -> OpenAI key; deepseek-* -> OpenRouter key.
Output per traj: {total_index, dataset, ref step_labels, pred step_labels, tokens}.
Resume-safe, concurrent.
out: results/phase_b/judge_<tag>/preds.jsonl
"""
import sys, json, os, time, argparse, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, "external/apb")
from eval.llm_annotation import (JUDGE_RUBRIC, _build_judge_input, _extract_json_object,
                                 _coerce_int_label, _assistant_message_indices)
from openai import OpenAI

MODELS = {  # tag -> (model id, provider, reasoning effort)
    "gpt-5.4":            ("gpt-5.4",                  "openai",     "low"),
    "deepseek-v4-pro":    ("deepseek/deepseek-v4-pro", "openrouter", "low"),
    "deepseek-v4-flash":  ("deepseek/deepseek-v4-flash","openrouter","low"),
}
DATASETS = ["bfcl", "gaia_dev", "hotpotqa", "tau2"]
APB_DATA = "external/apb/data/AgentProcessBench"

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True, choices=list(MODELS))
ap.add_argument("--concurrency", type=int, default=8)
ap.add_argument("--max-out", type=int, default=12000)
ap.add_argument("--retries", type=int, default=4)
a = ap.parse_args()
MODEL_ID, PROVIDER, REFF = MODELS[a.tag]

for line in open(".env"):
    line = line.strip()
    if "=" not in line: continue
    k, v = line.split("=", 1); v = v.strip().strip('"').strip("'")
    if v: os.environ[k] = v
if PROVIDER == "openai":
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
else:
    client = OpenAI(api_key=os.environ["OPENROUTER_API_KEY"], base_url="https://openrouter.ai/api/v1")

# load 300-test APB original records (by total_index split)
split = json.load(open("results/phase_b/apb_split_700_300.json"))
test_ti = set(split["test"])
recs = []
for ds in DATASETS:
    for l in open(f"{APB_DATA}/{ds}.jsonl"):
        r = json.loads(l)
        if int(r["total_index"]) in test_ti:
            r["_dataset"] = ds
            recs.append(r)
assert len(recs) == 300, f"expected 300, got {len(recs)}"

outdir = f"results/phase_b/judge_{a.tag}"; os.makedirs(outdir, exist_ok=True)
out = f"{outdir}/preds.jsonl"
done = set()
if os.path.exists(out):
    for l in open(out):
        try:
            r = json.loads(l)
            if r.get("pred") is not None: done.add(r["total_index"])
        except: pass
todo = [r for r in recs if int(r["total_index"]) not in done]
print(f"[apb-judge {a.tag}] {len(todo)}/{len(recs)} to do (resume skip {len(done)})", flush=True)

lock = threading.Lock(); fout = open(out, "a", buffering=1); t0 = time.time(); nd = [0]

def call(msgs):
    for att in range(a.retries + 1):
        try:
            if PROVIDER == "openai":
                resp = client.chat.completions.create(model=MODEL_ID, messages=msgs,
                    max_completion_tokens=a.max_out, reasoning_effort=REFF)
            else:
                resp = client.chat.completions.create(model=MODEL_ID, messages=msgs,
                    max_tokens=a.max_out, temperature=0, seed=42, extra_body={"reasoning": {"effort": REFF}})
            raw = resp.choices[0].message.content or ""
            u = resp.usage
            return raw, (u.prompt_tokens if u else 0), (u.completion_tokens if u else 0)
        except Exception as e:
            if att == a.retries: return "", 0, 0
            time.sleep(min(90, 5 * (2 ** att)))

def parse_step_labels(raw):
    try:
        obj = _extract_json_object(raw)
        sl = obj.get("step_labels")
        if not isinstance(sl, dict): return None
        return {str(k): _coerce_int_label(v) for k, v in sl.items()}
    except Exception:
        return None

def process(r):
    ai = _assistant_message_indices(r["messages"])
    msgs = _build_judge_input(item=r, dataset=r["_dataset"], assistant_indices=ai)
    raw, pin, pout = call(msgs)
    pred = parse_step_labels(raw)
    rec = {"total_index": int(r["total_index"]), "dataset": r["_dataset"],
           "ref": r["step_labels"], "pred": pred,
           "prompt_tokens": pin, "gen_tokens": pout}
    with lock:
        fout.write(json.dumps(rec) + "\n"); nd[0] += 1
        if nd[0] % 10 == 0:
            rate = nd[0] / (time.time() - t0)
            print(f"  {nd[0]}/{len(todo)} {rate:.3f} traj/s eta={(len(todo)-nd[0])/max(rate,1e-6):.0f}s", flush=True)
    return rec

with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
    list(as_completed([ex.submit(process, r) for r in todo]))
fout.close()
print(f"[apb-judge {a.tag}] DONE -> {out}", flush=True)
