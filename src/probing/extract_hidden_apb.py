""" Setting B — APB hidden-state extraction (post-hoc, per-assistant-step).
Reads APB ORIGINAL records (external/apb/data/AgentProcessBench/*.jsonl), renders
the full message sequence (system/user/assistant/tool + tools block) observer-style,
and extracts hidden states at the LAST token of each ASSISTANT message (= one APB
"step"). Labels = APB ternary step_labels. Preserves absolute assistant indices so
probe outputs map back for compare.py.

Output npz:
  step_hs   : float16[N, max_steps, num_layers, hidden]  (per assistant step, all layers)
  step_mask : int8[N, max_steps]
  labels    : int8[N, max_steps]  (ternary {-1,0,1} -> stored as {0,1,2} = label+1; mask elsewhere)
  metas     : list of {total_index, dataset, assistant_indices, n_steps, step_labels}
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np
import torch

DATASETS = ["bfcl", "gaia_dev", "hotpotqa", "tau2"]
APB_DATA = "external/apb/data/AgentProcessBench"


def _tools_block(tools):
    if not tools:
        return ""
    lines = ["Available tools (for reference):"]
    for t in tools:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        name = fn.get("name", t.get("name", "") if isinstance(t, dict) else "")
        desc = fn.get("description", t.get("description", "") if isinstance(t, dict) else "")
        lines.append(f"- {name}: {desc}")
    return "\n".join(lines) + "\n\n"


def render_apb(rec):
    """Return (text, assistant_end_charpos[list], assistant_indices[list]).
    Observer-style serialization of the full message list; mark end-of-each-assistant block."""
    msgs = rec["messages"]
    question = rec.get("question") or ""
    parts = []
    head = ""
    if question:
        head += f"Task: {question}\n\n"
    head += _tools_block(rec.get("tools"))
    text = head
    asst_end_char = []
    asst_idx = []
    for i, m in enumerate(msgs):
        role = m.get("role")
        content = m.get("content")
        if content is None:
            content = ""
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        block = ""
        if role == "system":
            block = f"[SYSTEM]\n{content}\n\n"
        elif role == "user":
            block = f"[USER]\n{content}\n\n"
        elif role == "tool":
            nm = m.get("name", "")
            block = f"[TOOL {nm}]\n{content}\n\n"
        elif role == "assistant":
            tc = m.get("tool_calls")
            tc_str = ""
            if tc:
                calls = []
                for c in tc:
                    fn = c.get("function", {}) if isinstance(c, dict) else {}
                    calls.append({"name": fn.get("name", ""), "arguments": fn.get("arguments", "")})
                tc_str = "\nAction: " + json.dumps(calls, ensure_ascii=False)
            block = f"[ASSISTANT (Step {len(asst_idx)})]\n{content}{tc_str}\n\n"
        else:
            block = f"[{role}]\n{content}\n\n"
        text += block
        if role == "assistant":
            # end char = position of last non-space char of this block's content
            asst_end_char.append(len(text.rstrip()))  # last meaningful char so far
            asst_idx.append(i)
    return text, asst_end_char, asst_idx


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output_npz")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--split", default="train", choices=["train", "test"])
    p.add_argument("--split-file", default="results/phase_b/apb_split_700_300.json")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--max-len", type=int, default=32000)
    p.add_argument("--max-steps", type=int, default=80)
    a = p.parse_args()

    shard_i, shard_n = map(int, a.shard.split("/"))
    torch.cuda.set_device(a.gpu)
    device = f"cuda:{a.gpu}"
    from transformers import AutoTokenizer, AutoModel, AutoConfig
    print(f"[extract_apb] model={a.model} gpu={a.gpu} split={a.split} shard={shard_i}/{shard_n}", flush=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    cfg = AutoConfig.from_pretrained(a.model)
    native = getattr(cfg, "max_position_embeddings", 32768)
    rope_theta = getattr(cfg, "rope_theta", 1000000.0)
    if a.max_len > native:
        factor = max(1.25, a.max_len / native)
        cfg.rope_parameters = {"rope_type": "yarn", "factor": factor,
                               "original_max_position_embeddings": native, "rope_theta": rope_theta}
        print(f"  YaRN factor={factor:.2f}", flush=True)
    else:
        cfg.rope_parameters = {"rope_type": "default", "rope_theta": rope_theta}
    model = AutoModel.from_pretrained(a.model, config=cfg, torch_dtype=torch.bfloat16,
                                      attn_implementation="sdpa", device_map={"": device}).eval()
    num_layers = model.config.num_hidden_layers + 1
    hidden = model.config.hidden_size
    print(f"  num_layers={num_layers} hidden={hidden}", flush=True)

    # load APB records for this split
    test_ti = set(json.load(open(a.split_file))[a.split])
    recs = []
    for ds in DATASETS:
        for l in open(f"{APB_DATA}/{ds}.jsonl"):
            r = json.loads(l)
            if int(r["total_index"]) in test_ti:
                r["_dataset"] = ds
                recs.append(r)
    recs.sort(key=lambda r: int(r["total_index"]))
    recs = [r for i, r in enumerate(recs) if i % shard_n == shard_i]
    print(f"  loaded {len(recs)} records (split={a.split} shard {shard_i}/{shard_n})", flush=True)

    metas, step_hs_list, step_mask_list, label_list = [], [], [], []
    skipped = 0
    t0 = time.time()
    for ri, rec in enumerate(recs):
        text, end_chars, asst_idx = render_apb(rec)
        n_steps = len(asst_idx)
        if n_steps == 0 or n_steps > a.max_steps:
            skipped += 1; continue
        enc = tok(text, return_tensors="pt", return_offsets_mapping=True,
                  truncation=True, max_length=a.max_len, add_special_tokens=False)
        offsets = enc["offset_mapping"][0].tolist()
        ids = enc["input_ids"].to(device)
        seq_len = ids.shape[1]
        if seq_len >= a.max_len:
            skipped += 1; continue
        # map each assistant end-char to a token index (last token whose span covers/precedes the char)
        tok_idx = []
        for ec in end_chars:
            ti = 0
            for j, (s, e) in enumerate(offsets):
                if e <= 0:
                    continue
                if s <= ec:
                    ti = j
                else:
                    break
            tok_idx.append(min(ti, seq_len - 1))
        with torch.no_grad():
            out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
        hs = torch.stack([h[0] for h in out.hidden_states], dim=0)  # [L+1, S, H]
        gathered = hs[:, tok_idx, :].permute(1, 0, 2).contiguous()  # [n_steps, L+1, H]
        gathered_np = gathered.cpu().to(torch.float16).numpy()

        padded = np.zeros((a.max_steps, num_layers, hidden), dtype=np.float16)
        padded[:n_steps] = gathered_np
        mask = np.zeros(a.max_steps, dtype=np.int8); mask[:n_steps] = 1
        labels = np.full(a.max_steps, -100, dtype=np.int8)  # ignore index
        sl = rec["step_labels"]
        for k, ai in enumerate(asst_idx):
            v = sl.get(str(ai))
            if v is not None:
                labels[k] = int(v) + 1  # {-1,0,1} -> {0,1,2}
        step_hs_list.append(padded); step_mask_list.append(mask); label_list.append(labels)
        metas.append({"total_index": int(rec["total_index"]), "dataset": rec["_dataset"],
                      "assistant_indices": asst_idx, "n_steps": n_steps,
                      "step_labels": {str(ai): sl.get(str(ai)) for ai in asst_idx}})
        if (ri + 1) % 25 == 0:
            print(f"    {ri+1}/{len(recs)} {(ri+1)/(time.time()-t0):.2f} rec/s skipped={skipped}", flush=True)

    os.makedirs(os.path.dirname(a.output_npz), exist_ok=True)
    np.savez_compressed(a.output_npz,
                        step_hs=np.stack(step_hs_list), step_mask=np.stack(step_mask_list),
                        labels=np.stack(label_list), metas=np.array(json.dumps(metas)))
    print(f"[extract_apb] DONE -> {a.output_npz} ({len(metas)} recs, skipped {skipped})", flush=True)


if __name__ == "__main__":
    main()
