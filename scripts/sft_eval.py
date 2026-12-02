""" SFT-LoRA evaluation under AF harness, on unified af.test (with tools).
Two modes:
  --mode online : per-prefix walk (current_step=k), halt on first alarm (Table 2a)
  --mode posthoc: single full-trajectory inference (current_step=None) (Table 2b)
Records pred_step + n_calls + prompt/gen tokens. Shardable.
out: results/phase2/sft{traj|prefix}_<bb>_<mode>/shard{S}of{N}.jsonl
"""
import sys, json, argparse, time, os
sys.path.insert(0, "external/agentforesight")
from inference.prompts import build_messages, parse_response
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BACKBONES = {"qwen25-7b":"Qwen/Qwen2.5-7B-Instruct","qwen3-8b":"Qwen/Qwen3-8B","llama32-3b":"meta-llama/Llama-3.2-3B-Instruct","qwen3-0.6b":"Qwen/Qwen3-0.6B","qwen3-1.7b":"Qwen/Qwen3-1.7B"}
ap = argparse.ArgumentParser()
ap.add_argument("--backbone", required=True, choices=list(BACKBONES))
ap.add_argument("--adapter", required=True)
ap.add_argument("--mode", required=True, choices=["online","posthoc"])
ap.add_argument("--tag", required=True)          # e.g. sfttraj / sftprefix
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--shard-id", type=int, default=0); ap.add_argument("--n-shards", type=int, default=1)
ap.add_argument("--max-new", type=int, default=1500)
ap.add_argument("--enable-thinking", action="store_true",
                help="Qwen3 chat-template thinking mode; SFT targets are <think>-wrapped so this must be ON for correct eval (2026-07-05 fix, mirrors src/sft/inference_lora_hf_online.py)")
a = ap.parse_args()
MODEL = BACKBONES[a.backbone]
recs = [json.loads(l) for l in open("unified/af.test.jsonl")]
recs = [r for i, r in enumerate(recs) if i % a.n_shards == a.shard_id]
outdir = f"results/phase2/{a.tag}_{a.backbone}_{a.mode}"; os.makedirs(outdir, exist_ok=True)
out = f"{outdir}/shard{a.shard_id}of{a.n_shards}.jsonl"

print(f"[{a.tag} {a.backbone} {a.mode} s{a.shard_id}/{a.n_shards}] {len(recs)} trajs", flush=True)
tok = AutoTokenizer.from_pretrained(MODEL)
ck = {"enable_thinking": bool(a.enable_thinking)} if "Qwen3" in MODEL else {}
base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": a.device})
model = PeftModel.from_pretrained(base, a.adapter).eval()

def gen(msgs):
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **ck)
    inp = tok(p, return_tensors="pt", truncation=True, max_length=32000).to(a.device)
    n_in = inp.input_ids.shape[1]
    with torch.no_grad():
        o = model.generate(**inp, max_new_tokens=a.max_new, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(o[0, n_in:], skip_special_tokens=True), n_in, o.shape[1]-n_in

fout = open(out, "w", buffering=1); t0=time.time()
for i, r in enumerate(recs):
    turns = r["turns"]; tools=r.get("tools"); pred_step=-1; n_calls=0; ptok=0; gtok=0
    if a.mode == "online":
        for k in range(len(turns)):
            raw,n_in,n_gen = gen(build_messages(turns, tools=tools, current_step=k)); n_calls+=1; ptok+=n_in; gtok+=n_gen
            v = parse_response(raw)
            if v.valid and v.pred_step >= 0: pred_step=v.pred_step; break
    else:  # posthoc: full trajectory, one inference
        raw,n_in,n_gen = gen(build_messages(turns, tools=tools, current_step=None)); n_calls=1; ptok=n_in; gtok=n_gen
        v = parse_response(raw); pred_step = v.pred_step if v.valid else -1
    fout.write(json.dumps({"id":r["id"],"gt_step":r["gt_step"],"pred_step":pred_step,
                           "n_calls":n_calls,"prompt_tokens":ptok,"gen_tokens":gtok})+"\n")
    if (i+1)%10==0:
        rate=(i+1)/(time.time()-t0); print(f"  {i+1}/{len(recs)} {rate:.3f} traj/s", flush=True)
fout.close(); print(f"[{a.tag} {a.backbone} {a.mode} s{a.shard_id}] DONE -> {out}", flush=True)
