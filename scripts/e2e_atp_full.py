"""e2e_atp.py — §5b cell (4): END-TO-END ATP. LoRA fine-tune the BASE backbone (config IDENTICAL to 
SFT-prefix: r16/a32/dropout0.05, all-linear targets, lr2e-4) + a causal-GRU head reading the FINAL-layer step-end
hidden states, trained JOINTLY with step-end BIO loss (grad checkpointing + bf16, fp32 master LoRA weights).
Leakage-clean protocol: train2 train / val select(best epoch) / test test, 3-seed, first-B, strict Exact-F1.
Compare to (1) base-ATP ~70-72, (2) SFT-gen 79-86, (3) probe-on-SFT'd 76-79.
Reads FINAL layer (parallels SFT, which consumes the final rep via the LM head); end-to-end LoRA adapts it.
out: results/r6_e2e_atp_{bb}.json
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, "src"); sys.path.insert(0, ".")
from af_compat.prompts import build_messages
from probing.extract_hidden_observer import find_step_end_token_indices
from probing.train import GRUBackbone
from src.eval.af_metrics_official import aggregate as agg_af
from transformers import AutoTokenizer, AutoModelForCausalLM, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model

CFG = {"qwen3-8b": "Qwen/Qwen3-8B", "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct", "llama3.2-3b": "meta-llama/Llama-3.2-3B-Instruct"}
BASE_ATP = {"qwen3-8b": 70.99, "qwen2.5-7b": 70.34, "llama3.2-3b": 71.78}
SFT_GEN = {"qwen3-8b": 78.88, "qwen2.5-7b": 85.62, "llama3.2-3b": 83.97}
PROBE_SFT = {"qwen3-8b": 79.39, "qwen2.5-7b": 76.42, "llama3.2-3b": 76.39}
# mid-late read layer (hidden_states index, 0=embed): same layer base-ATP/§5 read frozen → (1)→(4) is a clean
# same-layer controlled comparison (only frozen→trainable changes), and gives the head good init features.
READ_LAYER = {"qwen3-8b": 24, "qwen2.5-7b": 26, "llama3.2-3b": 14}
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
O, B, I = 0, 1, 2


def fwd_hidden(core, ids, L):
    if L is None or L < 0:
        return core(input_ids=ids).last_hidden_state
    return core(input_ids=ids, output_hidden_states=True).hidden_states[L]


class GruHead(nn.Module):
    def __init__(s, H):
        super().__init__(); s.bb = GRUBackbone(n_layers=1, hidden=H, proj=128, layer_start=0, causal=True)
        s.emit = nn.Linear(s.bb.out_dim, 3)
    def forward(s, x, sm): return s.emit(s.bb(x.unsqueeze(2), sm))


def bio_t(gt, n, dev):
    t = torch.full((n,), O, dtype=torch.long, device=dev)
    if 0 <= gt < n: t[gt] = B; t[gt + 1:] = I
    return t


def build_split(bb, split, tok, ck, rec, max_len):
    z = np.load(f"features/{bb}_sel/{split}.npz", allow_pickle=True)
    m = z["metas"]; ml = json.loads(str(m)) if m.shape == () else list(m)
    out, trunc = [], 0
    for meta in ml:
        r = rec.get(meta["id"])
        if r is None: continue
        turns = r["turns"]; n = len(turns)
        if n == 0 or n > 80: continue
        try:
            msgs = build_messages(turns, tools=r.get("tools"), record_task_desc=r.get("task_desc"))
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, **ck)
            sidx = find_step_end_token_indices(text, n, tok, strategy="newline")
        except Exception:
            continue
        if sidx is None: continue
        enc = tok(text, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=max_len)
        ids = enc["input_ids"][0]; S = ids.shape[0]
        pos = [p for p in sidx if 0 <= p < S]          # increasing -> kept steps are a prefix [0..len(pos)-1]
        if not pos: continue
        nk = len(pos)
        if nk < n: trunc += 1
        out.append({"id": meta["id"], "ids": ids, "pos": pos, "n_kept": nk, "gt": int(meta["gt_step"])})
    return out, trunc


def first_b_f1(preds, ds):
    recs = [{"id": ex["id"], "gt_step": ex["gt"], "pred_step": preds[i]} for i, ex in enumerate(ds)]
    a = agg_af(recs); return a["exact_f1"], a["far"]


def first_b_full(preds, ds):
    recs = [{"id": ex["id"], "gt_step": ex["gt"], "pred_step": preds[i]} for i, ex in enumerate(ds)]
    return agg_af(recs), recs


@torch.no_grad()
def evaluate(core, head, ds, dev, L):
    head.eval(); preds = []
    for ex in ds:
        ids = ex["ids"].unsqueeze(0).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hs = fwd_hidden(core, ids, L)                       # [1,S,H]
        step_hs = hs[0, ex["pos"], :].float().unsqueeze(0)      # [1,nk,H]
        sm = torch.ones(1, ex["n_kept"], dtype=torch.long, device=dev)
        tag = head(step_hs, sm).argmax(-1)[0].cpu().numpy()
        h = np.where(tag == B)[0]
        preds.append(int(h[0]) if len(h) else -1)
    return first_b_f1(preds, ds)


@torch.no_grad()
def evaluate_full(core, head, ds, dev, L):
    head.eval(); preds = []
    for ex in ds:
        ids = ex["ids"].unsqueeze(0).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hs = fwd_hidden(core, ids, L)
        step_hs = hs[0, ex["pos"], :].float().unsqueeze(0)
        sm = torch.ones(1, ex["n_kept"], dtype=torch.long, device=dev)
        tag = head(step_hs, sm).argmax(-1)[0].cpu().numpy()
        h = np.where(tag == B)[0]
        preds.append(int(h[0]) if len(h) else -1)
    return first_b_full(preds, ds)


def get_core(model):
    # peft PeftModel -> base CausalLM -> transformer (.model) with final .norm; calling it returns last_hidden_state
    return model.base_model.model.model


def train_one(bb, base, tok, ck, rec, dev, seed, epochs, lr, accum, max_len, tr, va, L, head_lr, b_weight):
    cw = torch.tensor([1.0, b_weight, 1.0], device=dev)        # upweight rare B (else CE collapses to never-B)
    torch.manual_seed(seed); np.random.seed(seed)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16, device_map={"": dev},
                                                 trust_remote_code=True, attn_implementation="sdpa")
    lc = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                    target_modules=TARGET_MODULES)
    model = get_peft_model(model, lc)
    for _, p in model.named_parameters():
        if p.requires_grad: p.data = p.data.float()             # fp32 master LoRA weights
    model.enable_input_require_grads()
    core = get_core(model); core.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    H = model.config.hidden_size
    head = GruHead(H).to(dev).float()
    lora_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": lora_params, "lr": lr},
                             {"params": list(head.parameters()), "lr": head_lr}])
    all_params = lora_params + list(head.parameters())
    steps_per_ep = (len(tr) + accum - 1) // accum
    total_steps = steps_per_ep * epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.03 * total_steps), total_steps)  # warmup+decay = SFT recipe
    best_v, best_state = -1.0, None
    order = list(range(len(tr)))
    for ep in range(epochs):
        model.train(); head.train(); np.random.shuffle(order); opt.zero_grad(); t0 = time.time()
        for bi, idx in enumerate(order):
            ex = tr[idx]; ids = ex["ids"].unsqueeze(0).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hs = fwd_hidden(core, ids, L)
            step_hs = hs[0, ex["pos"], :].float().unsqueeze(0)
            sm = torch.ones(1, ex["n_kept"], dtype=torch.long, device=dev)
            logits = head(step_hs, sm)                           # [1,nk,3]
            targ = bio_t(ex["gt"], ex["n_kept"], dev).unsqueeze(0)
            loss = F.cross_entropy(logits.permute(0, 2, 1), targ, weight=cw) / accum
            loss.backward()
            if (bi + 1) % accum == 0 or bi == len(order) - 1:
                torch.nn.utils.clip_grad_norm_(all_params, 1.0); opt.step(); sched.step(); opt.zero_grad()
        vf1, _ = evaluate(core, head, va, dev, L)
        print(f"   [{bb} s{seed}] ep{ep} val_ExactF1={vf1:.2f} ({time.time()-t0:.0f}s)", flush=True)
        if vf1 > best_v:
            best_v = vf1
            best_state = ({k: v.detach().float().cpu().clone() for k, v in model.named_parameters() if v.requires_grad},
                          {k: v.detach().cpu().clone() for k, v in head.state_dict().items()})
    # restore best
    lora_sd, head_sd = best_state
    with torch.no_grad():
        for k, v in model.named_parameters():
            if v.requires_grad: v.copy_(lora_sd[k].to(dev))
    head.load_state_dict({k: v.to(dev) for k, v in head_sd.items()})
    return model, core, head, best_v


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--bb", required=True, choices=list(CFG))
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--b-weight", type=float, default=4.0)
    ap.add_argument("--head-lr", type=float, default=1e-3); ap.add_argument("--read-layer", type=int, default=-999)
    ap.add_argument("--max-len", type=int, default=8192); ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    L = READ_LAYER[a.bb] if a.read_layer == -999 else a.read_layer
    torch.set_num_threads(6); dev = a.device; base = CFG[a.bb]
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    ck = {"enable_thinking": False} if "Qwen3" in base else {}
    rec = {}
    for f in ["unified/af.train.jsonl", "unified/af.test.jsonl"]:
        for l in open(f): r = json.loads(l); rec[r["id"]] = r
    tr, tr_tr = build_split(a.bb, "af.train2", tok, ck, rec, a.max_len)
    va, va_tr = build_split(a.bb, "af.val", tok, ck, rec, a.max_len)
    te, te_tr = build_split(a.bb, "af.test", tok, ck, rec, a.max_len)
    if a.limit:  # data is sorted safe-first → sample randomly so the subset is representative (has unsafe/B labels)
        import random as _r; _r.seed(0)
        tr = _r.sample(tr, min(a.limit, len(tr))); va = _r.sample(va, min(max(4, a.limit), len(va)))
        te = _r.sample(te, min(max(4, a.limit), len(te)))
    print(f"[{a.bb}] train2={len(tr)}(trunc {tr_tr}) val={len(va)}(trunc {va_tr}) test={len(te)}(trunc {te_tr}) "
          f"max_len={a.max_len} read_layer={L} head_lr={a.head_lr}", flush=True)
    seeds = [int(s) for s in a.seeds.split(",")]
    f1s, fars, valbests, precs, recls, asss, preds_seeds = [], [], [], [], [], [], []
    for s in seeds:
        model, core, head, bv = train_one(a.bb, base, tok, ck, rec, dev, s, a.epochs, a.lr, a.accum, a.max_len,
                                          tr, va, L, a.head_lr, a.b_weight)
        full, recs = evaluate_full(core, head, te, dev, L)
        tf1, tfar = full["exact_f1"], full["far"]
        f1s.append(tf1); fars.append(tfar); valbests.append(bv)
        precs.append(full["precision_step"]); recls.append(full["recall_step"]); asss.append(full["ass_mean"]); preds_seeds.append(recs)
        print(f"[{a.bb} s{s}] TEST Exact-F1={tf1:.2f} P={full['precision_step']:.2f} R={full['recall_step']:.2f} ASS={full['ass_mean']} FAR={tfar:.2f} (best val {bv:.2f})", flush=True)
        del model, core, head; torch.cuda.empty_cache()
    ass_valid = [x for x in asss if x is not None]
    res = {"bb": a.bb, "method": "(4) end-to-end ATP (LoRA backbone + GRU head, joint BIO)",
           "read_layer": L, "head_lr": a.head_lr, "b_weight": a.b_weight, "epochs": a.epochs, "lr": a.lr,
           "accum": a.accum, "max_len": a.max_len,
           "seeds": seeds, "test_f1_mean": round(float(np.mean(f1s)), 2), "test_f1_std": round(float(np.std(f1s)), 2),
           "test_f1_seeds": [round(x, 2) for x in f1s], "test_far_mean": round(float(np.mean(fars)), 2),
           "test_precision_mean": round(float(np.mean(precs)), 2), "test_precision_seeds": [round(x, 2) for x in precs],
           "test_recall_mean": round(float(np.mean(recls)), 2), "test_recall_seeds": [round(x, 2) for x in recls],
           "test_ass_mean": round(float(np.mean(ass_valid)), 2) if ass_valid else None, "test_ass_seeds": asss,
           "val_best_seeds": [round(x, 2) for x in valbests],
           "ref": {"(1)_base_atp": BASE_ATP[a.bb], "(2)_sft_gen": SFT_GEN[a.bb], "(3)_probe_on_sftd": PROBE_SFT[a.bb]}}
    os.makedirs("results", exist_ok=True)
    json.dump(res, open(f"results/r6_e2e_atp_{a.bb}_full.json", "w"), indent=2)
    json.dump(preds_seeds, open(f"results/r6_e2e_atp_{a.bb}_preds.json", "w"))
    print(f"[{a.bb}] DONE (4) end-to-end ATP TEST={res['test_f1_mean']}±{res['test_f1_std']} | "
          f"(1)base={BASE_ATP[a.bb]} (2)SFT={SFT_GEN[a.bb]} (3)probe-on-SFTd={PROBE_SFT[a.bb]}", flush=True)


if __name__ == "__main__":
    main()
