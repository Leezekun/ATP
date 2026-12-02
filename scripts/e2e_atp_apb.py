"""e2e_atp_apb.py — APB (post-hoc) analog of e2e_atp: END-TO-END ATP for Table 8's APB column.
LoRA fine-tune the BASE backbone + a BIDIRECTIONAL GRU ternary head reading step-end hidden states at a single
read layer, trained JOINTLY on the APB per-step ternary objective (StepAcc). Splits anchored to the frozen APB
features (features/{bb}_apb_sl/apb.{train2,val,test}.npz total_index). Select epoch on apb.val StepAcc,
report apb.test StepAcc (+exact, +firsterr) at val-best epoch, 3-seed.
out: results/r6_e2e_atp_apb_{bb}_full.json
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, "src"); sys.path.insert(0, ".")
from probing.train import GRUBackbone
from src.eval.apb_metrics_official import aggregate as agg_apb
from transformers import AutoTokenizer, AutoModelForCausalLM, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model

CFG = {"qwen3-8b": "Qwen/Qwen3-8B", "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct", "llama3.2-3b": "meta-llama/Llama-3.2-3B-Instruct"}
READ_LAYER = {"qwen3-8b": 24, "qwen2.5-7b": 26, "llama3.2-3b": 14}   # same single layer as AF e2e
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
DATASETS = ["bfcl", "gaia_dev", "hotpotqa", "tau2"]
APB_DATA = "external/apb/data/AgentProcessBench"
LABEL_TO_CLASS = {-1: 0, 0: 1, 1: 2}
CLASS_TO_LABEL = {0: -1, 1: 0, 2: 1}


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
    """Observer-style serialization (identical to extract_hidden_apb.render_apb)."""
    msgs = rec["messages"]; question = rec.get("question") or ""
    text = (f"Task: {question}\n\n" if question else "") + _tools_block(rec.get("tools"))
    asst_end_char, asst_idx = [], []
    for i, m in enumerate(msgs):
        role = m.get("role"); content = m.get("content")
        if content is None: content = ""
        if not isinstance(content, str): content = json.dumps(content, ensure_ascii=False)
        if role == "system": block = f"[SYSTEM]\n{content}\n\n"
        elif role == "user": block = f"[USER]\n{content}\n\n"
        elif role == "tool": block = f"[TOOL {m.get('name','')}]\n{content}\n\n"
        elif role == "assistant":
            tc = m.get("tool_calls"); tc_str = ""
            if tc:
                calls = [{"name": (c.get("function", {}) or {}).get("name", ""),
                          "arguments": (c.get("function", {}) or {}).get("arguments", "")} for c in tc]
                tc_str = "\nAction: " + json.dumps(calls, ensure_ascii=False)
            block = f"[ASSISTANT (Step {len(asst_idx)})]\n{content}{tc_str}\n\n"
        else: block = f"[{role}]\n{content}\n\n"
        text += block
        if role == "assistant":
            asst_end_char.append(len(text.rstrip())); asst_idx.append(i)
    return text, asst_end_char, asst_idx


def load_split_ids(bb, split):
    d = np.load(f"features/{bb}_apb_sl/apb.{split}.npz", allow_pickle=True)
    metas = json.loads(str(d["metas"])) if d["metas"].shape == () else list(d["metas"])
    return {int(m["total_index"]) for m in metas}


def build_split(bb, split, tok, ck, allrec, max_len):
    ids_set = load_split_ids(bb, split)
    out, trunc = [], 0
    for ti in sorted(ids_set):
        rec = allrec.get(ti)
        if rec is None: continue
        text, end_chars, asst_idx = render_apb(rec)
        n = len(asst_idx)
        if n == 0 or n > 120: continue
        enc = tok(text, return_tensors="pt", return_offsets_mapping=True, truncation=True,
                  max_length=max_len, add_special_tokens=False)
        offsets = enc["offset_mapping"][0].tolist(); ids = enc["input_ids"][0]; S = ids.shape[0]
        if S >= max_len: trunc += 1
        tok_idx = []
        for ec in end_chars:
            ti2 = 0
            for j, (s, e) in enumerate(offsets):
                if e <= 0: continue
                if s <= ec: ti2 = j
                else: break
            tok_idx.append(min(ti2, S - 1))
        # keep only steps whose token index is within the (possibly truncated) sequence and strictly increasing-valid
        pos = [p for p in tok_idx if 0 <= p < S]
        if len(pos) < n:  # truncation dropped trailing steps -> keep prefix that fits
            n = len(pos); asst_idx = asst_idx[:n]
        if n == 0: continue
        sl = rec["step_labels"]
        cls = []
        for ai in asst_idx:
            v = sl.get(str(ai))
            cls.append(LABEL_TO_CLASS[int(v)] if v is not None else -100)
        out.append({"total_index": ti, "ids": ids, "pos": pos[:n], "n": n,
                    "cls": np.array(cls, dtype=np.int64), "step_labels": {str(a): sl.get(str(a)) for a in asst_idx}})
    return out, trunc


class GruTernary(nn.Module):
    def __init__(s, H):
        super().__init__(); s.bb = GRUBackbone(n_layers=1, hidden=H, proj=128, layer_start=0, causal=False)
        s.emit = nn.Linear(s.bb.out_dim, 3)
    def forward(s, x, sm): return s.emit(s.bb(x.unsqueeze(2), sm))  # x:[1,nk,H] -> [1,nk,3]


def fwd_hidden(core, ids, L):
    return core(input_ids=ids, output_hidden_states=True).hidden_states[L]


def get_core(model):
    return model.base_model.model.model


@torch.no_grad()
def evaluate(core, head, ds, dev, L):
    head.eval(); recs = []
    for ex in ds:
        ids = ex["ids"].unsqueeze(0).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hs = fwd_hidden(core, ids, L)
        step_hs = hs[0, ex["pos"], :].float().unsqueeze(0)
        sm = torch.ones(1, ex["n"], dtype=torch.long, device=dev)
        pc = head(step_hs, sm).argmax(-1)[0].cpu().numpy()
        ai = list(ex["step_labels"].keys())
        pred = {ai[j]: CLASS_TO_LABEL[int(pc[j])] for j in range(min(len(ai), len(pc)))}
        recs.append({"ref": ex["step_labels"], "pred": pred})
    return agg_apb(recs)


def balanced_w(ds, dev):
    flat = np.concatenate([ex["cls"][ex["cls"] != -100] for ex in ds])
    cnt = np.bincount(flat, minlength=3).astype(np.float64)
    w = cnt.sum() / (3.0 * np.clip(cnt, 1, None))
    return torch.tensor(w, dtype=torch.float32, device=dev)


def train_one(base, dev, seed, epochs, lr, accum, head_lr, tr, va, te, L):
    torch.manual_seed(seed); np.random.seed(seed)
    cw = balanced_w(tr, dev)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16, device_map={"": dev},
                                                 trust_remote_code=True, attn_implementation="sdpa")
    lc = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules=TARGET_MODULES)
    model = get_peft_model(model, lc)
    for _, p in model.named_parameters():
        if p.requires_grad: p.data = p.data.float()
    model.enable_input_require_grads()
    core = get_core(model); core.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    H = model.config.hidden_size
    head = GruTernary(H).to(dev).float()
    lora_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": lora_params, "lr": lr}, {"params": list(head.parameters()), "lr": head_lr}])
    allp = lora_params + list(head.parameters())
    steps = ((len(tr) + accum - 1) // accum) * epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.03 * steps), steps)
    best_v, best = -1.0, None; order = list(range(len(tr)))
    for ep in range(epochs):
        model.train(); head.train(); np.random.shuffle(order); opt.zero_grad(); t0 = time.time()
        for bi, idx in enumerate(order):
            ex = tr[idx]; ids = ex["ids"].unsqueeze(0).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hs = fwd_hidden(core, ids, L)
            step_hs = hs[0, ex["pos"], :].float().unsqueeze(0)
            sm = torch.ones(1, ex["n"], dtype=torch.long, device=dev)
            logits = head(step_hs, sm)  # [1,n,3]
            targ = torch.from_numpy(ex["cls"]).to(dev).unsqueeze(0)
            loss = F.cross_entropy(logits.permute(0, 2, 1), targ, weight=cw, ignore_index=-100) / accum
            loss.backward()
            if (bi + 1) % accum == 0 or bi == len(order) - 1:
                torch.nn.utils.clip_grad_norm_(allp, 1.0); opt.step(); sched.step(); opt.zero_grad()
        vm = evaluate(core, head, va, dev, L)
        print(f"   [s{seed}] ep{ep} val_StepAcc={vm['step_micro_acc']*100:.2f} ({time.time()-t0:.0f}s)", flush=True)
        if vm["step_micro_acc"] > best_v:
            best_v = vm["step_micro_acc"]
            best = ({k: v.detach().float().cpu().clone() for k, v in model.named_parameters() if v.requires_grad},
                    {k: v.detach().cpu().clone() for k, v in head.state_dict().items()})
    lsd, hsd = best
    with torch.no_grad():
        for k, v in model.named_parameters():
            if v.requires_grad: v.copy_(lsd[k].to(dev))
    head.load_state_dict({k: v.to(dev) for k, v in hsd.items()})
    tm = evaluate(core, head, te, dev, L)
    return tm, best_v


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--bb", required=True, choices=list(CFG))
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--head-lr", type=float, default=1e-3); ap.add_argument("--max-len", type=int, default=32000)
    ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-tag", default="full")
    ap.add_argument("--matched-ids", default="", help="path to json list of total_index to RESTRICT the test set (e.g. matched-294)")
    a = ap.parse_args()
    dev = a.device; base = CFG[a.bb]; L = READ_LAYER[a.bb]; torch.set_num_threads(6)
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    ck = {"enable_thinking": False} if "Qwen3" in base else {}
    allrec = {}
    for ds in DATASETS:
        for l in open(f"{APB_DATA}/{ds}.jsonl"):
            r = json.loads(l); r["_dataset"] = ds; allrec[int(r["total_index"])] = r
    tr, ttr = build_split(a.bb, "train2", tok, ck, allrec, a.max_len)
    va, vtr = build_split(a.bb, "val", tok, ck, allrec, a.max_len)
    te, etr = build_split(a.bb, "test", tok, ck, allrec, a.max_len)
    if a.matched_ids:
        keep = set(json.load(open(a.matched_ids)))
        n0 = len(te); te = [ex for ex in te if int(ex["total_index"]) in keep]
        print(f"[{a.bb}] matched-ids restrict test: {n0} -> {len(te)}", flush=True)
    if a.limit:
        import random as _r; _r.seed(0)
        tr = _r.sample(tr, min(a.limit, len(tr))); va = va[:max(4, a.limit//4)]; te = te[:max(4, a.limit//4)]
    print(f"[{a.bb}] APB train2={len(tr)}(trunc {ttr}) val={len(va)} test={len(te)} read_layer={L} max_len={a.max_len}", flush=True)
    seeds = [int(s) for s in a.seeds.split(",")]
    sa, ex, fe, vb = [], [], [], []
    for s in seeds:
        tm, bv = train_one(base, dev, s, a.epochs, a.lr, a.accum, a.head_lr, tr, va, te, L)
        sa.append(tm["step_micro_acc"]*100); ex.append(tm["step_exact_acc"]*100); fe.append(tm["first_neg1_idx_acc"]*100); vb.append(bv*100)
        print(f"[{a.bb} s{s}] TEST StepAcc={sa[-1]:.2f} exact={ex[-1]:.2f} firsterr={fe[-1]:.2f} (val {bv*100:.2f})", flush=True)
        os.makedirs("results", exist_ok=True)
        json.dump({"bb": a.bb, "seed": s, "read_layer": L, "epochs": a.epochs,
                   "test_stepacc": round(sa[-1], 2), "test_exact": round(ex[-1], 2),
                   "test_firsterr": round(fe[-1], 2), "val_best": round(vb[-1], 2)},
                  open(f"results/r6_e2e_atp_apb_{a.bb}_seed{s}.json", "w"), indent=2)
        torch.cuda.empty_cache()
    res = {"bb": a.bb, "method": "(4) end-to-end ATP on APB (LoRA + bidir GRU ternary)", "read_layer": L,
           "epochs": a.epochs, "lr": a.lr, "accum": a.accum, "seeds": seeds,
           "test_stepacc_mean": round(float(np.mean(sa)), 2), "test_stepacc_std": round(float(np.std(sa)), 2),
           "test_stepacc_seeds": [round(x, 2) for x in sa],
           "test_exact_mean": round(float(np.mean(ex)), 2), "test_firsterr_mean": round(float(np.mean(fe)), 2),
           "val_best_seeds": [round(x, 2) for x in vb]}
    os.makedirs("results", exist_ok=True)
    json.dump(res, open(f"results/r6_e2e_atp_apb_{a.bb}_{a.out_tag}.json", "w"), indent=2)
    print(f"[{a.bb}] DONE e2e-APB StepAcc={res['test_stepacc_mean']}±{res['test_stepacc_std']} -> {a.out_tag}", flush=True)


if __name__ == "__main__":
    main()
