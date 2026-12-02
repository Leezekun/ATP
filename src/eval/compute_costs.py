"""Compute FLOPs (primary cost) for every method × backbone.

Training:
  ATP probe : 2N · D_extract  (ONE frozen-backbone forward over the 1944 train trajs,
                               full observer render; head training negligible)
  SFT-traj  : 6N · D_train_traj   · 3 epochs   (1944 ex, capped 6144)
  SFT-prefix: 6N · D_train_prefix · 3 epochs   (22485 ex, capped 6144)
Inference (over the 332 af.test trajs, online auditing):
  ATP probe : 2N · D_test  (ONE forward per traj, full observer render)
  generative: 2N · Σ(prompt_tok + gen_tok)   (recorded n_calls per-prefix gens)

Outputs results/COST.json
"""
import sys, json, glob, os
sys.path.insert(0, ".")
sys.path.insert(0, "src")
sys.path.insert(0, "external/agentforesight")
from af_compat.prompts import build_messages   # same render the ATP extractor uses
from src.eval import cost as C
from transformers import AutoTokenizer

BB = {"qwen25-7b": "Qwen/Qwen2.5-7B-Instruct",
      "qwen3-8b": "Qwen/Qwen3-8B",
      "llama32-3b": "meta-llama/Llama-3.2-3B-Instruct"}
MAXLEN = 6144
EPOCHS = 3

def load(p): return [json.loads(l) for l in open(p)]

train_recs = load("unified/af.train.jsonl")
test_recs  = load("unified/af.test.jsonl")

def render_tokens_fulltraj(recs, tok):
    """Sum of observer-render tokens over full trajectories (1 fwd/traj)."""
    tot = 0
    for r in recs:
        msgs = build_messages(r["turns"], tools=r.get("tools"),
                              record_task_desc=r.get("task_desc"))
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        tot += len(tok(txt, add_special_tokens=False)["input_ids"])
    return tot

def sft_train_tokens(path, tok):
    """Sum of capped seq-len over SFT examples (prompt+target, 1 epoch) — matches
    train_lora.py: input_ids = prompt_ids + target_ids, capped at max_len."""
    tot = 0
    eos = tok.eos_token or ""
    for r in load(path):
        ptxt = tok.apply_chat_template(r["prompt_messages"], tokenize=False, add_generation_prompt=True)
        np_ = len(tok(ptxt, add_special_tokens=False)["input_ids"])
        nt_ = len(tok(r["target"] + eos, add_special_tokens=False)["input_ids"])
        tot += min(np_ + nt_, MAXLEN)
    return tot

def infer_tokens_from_results(pattern):
    recs = []
    for f in glob.glob(pattern): recs += load(f)
    if not recs: return None
    return (sum(r.get("prompt_tokens", 0) for r in recs),
            sum(r.get("gen_tokens", 0) for r in recs),
            sum(r.get("n_calls", 0) for r in recs), len(recs))

out = {}
for bb, model in BB.items():
    print(f"=== {bb} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model)
    N = C.n_params(model)
    d_extract = render_tokens_fulltraj(train_recs, tok)
    d_test = render_tokens_fulltraj(test_recs, tok)
    e = {"N_params": N, "d_extract_tokens": d_extract, "d_test_tokens": d_test}
    # --- ATP ---
    e["atp_train_flops"] = C.train_flops_probe(d_extract, model)
    e["atp_infer_flops_total"] = C.infer_flops_probe_per_traj(d_test, model)
    e["atp_infer_flops_per_traj"] = e["atp_infer_flops_total"] / len(test_recs)
    # --- SFT train tokens ---
    tt = sft_train_tokens("data/sft/af.train.jsonl", tok)
    tp = sft_train_tokens("data/sft/af.train.prefix.jsonl", tok)
    e["sft_traj_train_tokens_per_epoch"] = tt
    e["sft_prefix_train_tokens_per_epoch"] = tp
    e["sft_traj_train_flops"] = C.train_flops_sft(tt, EPOCHS, model)
    e["sft_prefix_train_flops"] = C.train_flops_sft(tp, EPOCHS, model)
    # --- generative inference (prompting / sft-traj online+posthoc / sft-prefix) ---
    for tag, pat in [
        ("prompt_online",   f"results/phase2/prompt_{bb}/shard*.jsonl"),
        ("sfttraj_online",  f"results/phase2/sfttraj_{bb}_online/shard*.jsonl"),
        ("sfttraj_posthoc", f"results/phase2/sfttraj_{bb}_posthoc/shard*.jsonl"),
        ("sftprefix_online", f"results/phase2/sftprefix_{bb}_online/shard*.jsonl"),
        ("sftprefix_posthoc",f"results/phase2/sftprefix_{bb}_posthoc/shard*.jsonl"),
    ]:
        r = infer_tokens_from_results(f"{pat}")
        if r is None: continue
        pt, gt, nc, ntr = r
        e[f"{tag}_prompt_tokens"] = pt; e[f"{tag}_gen_tokens"] = gt
        e[f"{tag}_n_calls"] = nc; e[f"{tag}_n_trajs"] = ntr
        e[f"{tag}_infer_flops_total"] = 2.0 * N * (pt + gt)
        e[f"{tag}_infer_flops_per_traj"] = 2.0 * N * (pt + gt) / ntr
    out[bb] = e
    print({k: (f"{v:.3e}" if isinstance(v, float) and v > 1e6 else v) for k, v in e.items()})

os.makedirs("results", exist_ok=True)
json.dump(out, open("results/COST.json", "w"), indent=2)
print("\nwrote results/COST.json")
