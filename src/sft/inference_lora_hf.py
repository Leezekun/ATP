"""HF-based SFT-LoRA inference (no vllm dependency).
Works with transformers 5.x where vllm has tokenizer attribute issues.

Reads pre-formatted SFT test jsonl (with `prompt_messages` field), generates
with greedy decoding, parses SAFE/FAIL answer.

Slower than vllm but works. ~5s/inference on 7B model with bf16.
"""
from __future__ import annotations
import argparse, json, os, re, sys, time
from pathlib import Path

sys.path.insert(0, "src")


def parse_response(raw: str) -> tuple[bool, int]:
    """Extract pred_failure, pred_step (0-indexed) from SFT response."""
    if not raw: return False, -1
    # Look for <answer>{...}</answer>
    m = re.search(r'<answer>\s*(\{.*?\})\s*</answer>', raw, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(1))
            ans = obj.get("answer")
            if ans == "SAFE" or ans is None: return False, -1
            if isinstance(ans, int): return True, ans  # already 0-indexed in SFT format
            if isinstance(ans, str) and ans.isdigit(): return True, int(ans)
        except json.JSONDecodeError: pass
    # Fallback: look for SAFE / answer: N
    text_u = raw.upper()
    if "SAFE" in text_u[:200]: return False, -1
    m = re.search(r'"answer":\s*(\d+)', raw)
    if m: return True, int(m.group(1))
    return False, -1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True)
    p.add_argument("--inputs", nargs="+", required=True, help="in:out pairs")
    p.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--max-new", type=int, default=200)
    p.add_argument("--max-prompt", type=int, default=24000)
    args = p.parse_args()

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel

    print(f"[infer-hf] base={args.base_model}  adapter={args.adapter}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, device_map="auto",
    )
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()
    print(f"[infer-hf] adapter loaded", flush=True)

    for io_pair in args.inputs:
        if ":" not in io_pair: continue
        in_path, out_path = io_pair.split(":", 1)
        if os.path.exists(out_path):
            print(f"[infer-hf] skip {out_path} (done)", flush=True); continue

        recs = [json.loads(l) for l in open(in_path)]
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        fout = open(out_path, "w", buffering=1)
        t0 = time.time()
        for ri, rec in enumerate(recs):
            msgs = rec.get("prompt_messages", [])
            if not msgs:
                fout.write(json.dumps({"id": rec.get("id"), "error": "no prompt_messages"}) + "\n")
                continue
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            # Right-side truncation would drop the instruction tail AND the assistant
            # generation header, leaving the model to continue the trajectory text instead
            # of answering. Record it explicitly rather than corrupting the record silently.
            n_tok = len(tok(prompt)["input_ids"])
            truncated = n_tok > args.max_prompt
            if truncated:
                print(f"  WARN truncated {rec.get('id')}: {n_tok} > {args.max_prompt} tokens", flush=True)
            inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=args.max_prompt).to(model.device)
            try:
                with torch.no_grad():
                    out = model.generate(
                        **inputs, max_new_tokens=args.max_new,
                        do_sample=False, pad_token_id=tok.eos_token_id,
                    )
                gen_text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            except Exception as e:
                fout.write(json.dumps({"id": rec["id"], "domain": rec.get("domain"),
                                        "gt_step": rec.get("gt_step"),
                                        "error": f"{type(e).__name__}: {str(e)[:200]}"}) + "\n")
                continue
            pred_failure, pred_step = parse_response(gen_text)
            fout.write(json.dumps({
                "id": rec["id"], "domain": rec.get("domain"), "subdomain": rec.get("subdomain"),
                "gt_step": rec.get("gt_step"), "gt_agent": rec.get("gt_agent"),
                "pred_failure": pred_failure, "pred_step": pred_step,
                "raw": gen_text[:1500],
            }) + "\n")
            if (ri + 1) % 25 == 0:
                rate = (ri + 1) / max(time.time() - t0, 1e-6)
                print(f"  {ri+1}/{len(recs)}  {rate:.2f} req/s", flush=True)
        fout.close()
        print(f"[infer-hf] wrote {out_path} ({len(recs)} recs in {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
