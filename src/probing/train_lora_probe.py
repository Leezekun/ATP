"""LoRA-LLM + probe head joint training.

Backbone: Qwen2.5-7B-Instruct adapted by LoRA. Head: linear (P-L) or sparsemax-gate (P-G).
We forward each trajectory through the live LLM, gather per-step end-of-step hidden states
(all 28 transformer layers from output_hidden_states=True), and feed them into the probe head.

Cost knobs:
  --lora-mode {attn, full}     attn-only (q/k/v/o) or all-linear including MLP
  --lora-r 8|16                rank
  --max-len 4096|6144          truncation cap
  --epochs 2|3                 fewer epochs cheaper

Usage:
    python train_lora_probe.py \
        --variant P-G \
        --train unified/ah.train.jsonl \
        --val   unified/ah.val.jsonl \
        --tests ah:unified/ah.test.jsonl af:unified/af.test.jsonl ... \
        --out   results/probing/lora-probe/PG_train_ah.json
"""
from __future__ import annotations
import argparse, json, os, re, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, "src")
from af_compat.render import render_messages
from af_compat.metrics import aggregate
from probing.probe_models import PROBE_REGISTRY, probe_loss


STEP_RE = re.compile(r"\nStep (\d+) - ")
MODEL = "Qwen/Qwen2.5-7B-Instruct"


def step_end_positions(text: str, offsets: list[tuple[int, int]], n_steps: int) -> list[int]:
    step_char = {}
    for m in STEP_RE.finditer(text):
        step_char[int(m.group(1))] = m.start() + 1
    out = []
    text_len = len(text)
    for k in range(n_steps):
        end_char = (step_char[k + 1] - 1) if (k + 1) in step_char else (text_len - 1)
        tok_idx = 0
        for i, (s, e) in enumerate(offsets):
            if e == 0 and s == 0: continue
            if s <= end_char < e: tok_idx = i; break
            if s > end_char: tok_idx = max(0, i - 1); break
            tok_idx = i
        out.append(tok_idx)
    return out


class TrajDataset(Dataset):
    """Holds raw unified records; tokenization is done in collate (so we keep tokenizer here)."""
    def __init__(self, jsonl_path: str, tokenizer, max_len: int, max_steps: int = 80):
        self.rows = []
        for ln in open(jsonl_path):
            r = json.loads(ln)
            n_steps = len(r.get("turns") or [])
            if n_steps == 0 or n_steps > max_steps: continue
            self.rows.append(r)
        self.tok = tokenizer
        self.max_len = max_len
        self.max_steps = max_steps

    def __len__(self): return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]


def make_collate(tokenizer, max_len: int, max_steps: int = 80):
    def collate(batch):
        input_ids_l, attn_l, step_end_l, step_mask_l, gt_step_l, meta_l = [], [], [], [], [], []
        for r in batch:
            n_steps = len(r["turns"])
            msgs = render_messages(r)
            text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False,
                            return_tensors="pt", truncation=True, max_length=max_len)
            ids = enc["input_ids"][0]
            offsets = enc["offset_mapping"][0].tolist()
            seq_len = ids.shape[0]
            if seq_len == 0:
                continue
            step_end_tok = step_end_positions(text, offsets, n_steps)
            step_end_tok = [min(max(p, 0), seq_len - 1) for p in step_end_tok]
            # Pad to max_steps
            step_end_padded = step_end_tok + [0] * (max_steps - n_steps)
            mask = [1] * n_steps + [0] * (max_steps - n_steps)
            input_ids_l.append(ids)
            attn_l.append(torch.ones(seq_len, dtype=torch.long))
            step_end_l.append(torch.tensor(step_end_padded, dtype=torch.long))
            step_mask_l.append(torch.tensor(mask, dtype=torch.long))
            gt_step_l.append(int(r["gt_step"]))
            meta_l.append({"id": r["id"], "domain": r.get("domain", ""),
                           "subdomain": r.get("subdomain", ""), "gt_step": int(r["gt_step"])})
        if not input_ids_l:
            return None
        # Pad input_ids/attn to the longest in batch
        T = max(ids.shape[0] for ids in input_ids_l)
        B = len(input_ids_l)
        pad_id = tokenizer.pad_token_id
        in_pad = torch.full((B, T), pad_id, dtype=torch.long)
        at_pad = torch.zeros((B, T), dtype=torch.long)
        for i, (ids, am) in enumerate(zip(input_ids_l, attn_l)):
            in_pad[i, :ids.shape[0]] = ids
            at_pad[i, :am.shape[0]] = am
        return {
            "input_ids": in_pad,
            "attention_mask": at_pad,
            "step_end_pos": torch.stack(step_end_l),       # [B, max_steps]
            "step_mask":    torch.stack(step_mask_l),      # [B, max_steps]
            "gt_step":      torch.tensor(gt_step_l, dtype=torch.long),
            "meta":         meta_l,
        }
    return collate


class LoRAProbe(nn.Module):
    def __init__(self, backbone, probe_variant: str):
        super().__init__()
        self.backbone = backbone
        self.probe = PROBE_REGISTRY[probe_variant]()

    def forward(self, input_ids, attention_mask, step_end_pos, step_mask):
        out = self.backbone(input_ids=input_ids,
                            attention_mask=attention_mask,
                            output_hidden_states=True,
                            use_cache=False)
        # hidden_states: tuple of (num_layers,) [B, T, H]; stack to [B, T, L, H]
        hs = torch.stack(out.hidden_states, dim=2)            # [B, T, L, H]
        B, T, L, H = hs.shape
        # gather step-end hidden states: step_end_pos [B, S]
        S = step_end_pos.shape[1]
        idx = step_end_pos.unsqueeze(-1).unsqueeze(-1).expand(B, S, L, H)  # [B, S, L, H]
        step_hs = torch.gather(hs, dim=1, index=idx)          # [B, S, L, H]
        # cast to fp32 for stable head training
        step_hs = step_hs.float()
        step_logits, traj_logit = self.probe(step_hs, step_mask.float())
        return step_logits, traj_logit


def _predict(model, dl, device) -> list[dict]:
    model.eval()
    out_rows = []
    with torch.no_grad():
        for b in dl:
            if b is None: continue
            input_ids = b["input_ids"].to(device)
            attn = b["attention_mask"].to(device)
            sep = b["step_end_pos"].to(device)
            sm = b["step_mask"].to(device)
            step_logits, traj_logit = model(input_ids, attn, sep, sm)
            sp = torch.sigmoid(step_logits).cpu().numpy()
            for i, meta in enumerate(b["meta"]):
                n_valid = int(b["step_mask"][i].sum())
                # online-rule prediction: alarm at first step with prob >= 0.5
                probs = sp[i][:n_valid]
                pred_step = -1
                for k, p in enumerate(probs):
                    if p >= 0.5:
                        pred_step = k; break
                out_rows.append({
                    "id": meta["id"], "domain": meta["domain"], "subdomain": meta["subdomain"],
                    "gt_step": meta["gt_step"], "pred_step": pred_step,
                    "step_probs": [round(float(x), 4) for x in probs],
                })
    return out_rows


def _metrics(rows: list[dict]) -> dict:
    return aggregate([{"pred_step": r["pred_step"], "gt_step": r["gt_step"]} for r in rows])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=["P-L", "P-G", "P-ML", "P-Dual", "P-TxHead", "P-AttnPool", "P-Focal", "P-BiLayer"])
    p.add_argument("--train", required=True)
    p.add_argument("--val", default=None)
    p.add_argument("--tests", nargs="+", required=True, help="tag:path pairs")
    p.add_argument("--out", required=True)
    p.add_argument("--base-model", default=MODEL)
    p.add_argument("--lora-mode", default="attn", choices=["attn", "full"])
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr-head", type=float, default=3e-4)
    p.add_argument("--lr-lora", type=float, default=1e-4)
    p.add_argument("--bs", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--pos-weight", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--grad-ckpt", action="store_true", help="enable gradient checkpointing (saves mem, slower)")
    p.add_argument("--max-train", type=int, default=0, help="if >0, subsample train to this many examples")
    args = p.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.cuda.reset_peak_memory_stats()

    from transformers import AutoTokenizer, AutoModel
    from peft import LoraConfig, get_peft_model

    print(f"[lora-probe] variant={args.variant}  mode={args.lora_mode}  r={args.lora_r}  max_len={args.max_len}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token is None: tok.pad_token = tok.eos_token

    print(f"  loading backbone {args.base_model}", flush=True)
    backbone = AutoModel.from_pretrained(args.base_model,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    if args.grad_ckpt:
        backbone.gradient_checkpointing_enable()
        if hasattr(backbone, "enable_input_require_grads"):
            backbone.enable_input_require_grads()

    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
    if args.lora_mode == "full":
        target_modules += ["gate_proj", "up_proj", "down_proj"]
    lora_cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha,
                          lora_dropout=args.lora_dropout, bias="none",
                          target_modules=target_modules)
    backbone = get_peft_model(backbone, lora_cfg)
    backbone.print_trainable_parameters()

    model = LoRAProbe(backbone, args.variant).to(args.device)
    backbone_params = list(p for p in model.backbone.parameters() if p.requires_grad)
    head_params = list(model.probe.parameters())
    n_back = sum(p.numel() for p in backbone_params)
    n_head = sum(p.numel() for p in head_params)
    print(f"  trainable: backbone={n_back:,}  head={n_head:,}  total={n_back + n_head:,}", flush=True)

    opt = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr_lora},
        {"params": head_params,     "lr": args.lr_head},
    ], weight_decay=1e-4)

    train_ds = TrajDataset(args.train, tok, max_len=args.max_len)
    if args.max_train and args.max_train > 0 and len(train_ds) > args.max_train:
        # deterministic subsample
        import random
        random.seed(args.seed)
        keep = random.sample(range(len(train_ds)), args.max_train)
        train_ds.rows = [train_ds.rows[i] for i in keep]
        print(f"  subsampled train to {len(train_ds)}", flush=True)
    val_ds = TrajDataset(args.val, tok, max_len=args.max_len) if args.val and os.path.exists(args.val) else None
    test_dss = {}
    for spec in args.tests:
        tag, path = spec.split(":", 1)
        test_dss[tag] = TrajDataset(path, tok, max_len=args.max_len)
    print(f"  train n={len(train_ds)}  val n={len(val_ds) if val_ds else 0}  tests={ {k:len(v) for k,v in test_dss.items()} }", flush=True)

    collate = make_collate(tok, max_len=args.max_len)
    train_dl = DataLoader(train_ds, batch_size=args.bs, shuffle=True, collate_fn=collate, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=args.bs, shuffle=False, collate_fn=collate) if val_ds else None
    test_dls = {tag: DataLoader(ds, batch_size=args.bs, shuffle=False, collate_fn=collate) for tag, ds in test_dss.items()}

    best = None
    history = []
    t_train_start = time.time()
    for ep in range(args.epochs):
        model.train()
        t0 = time.time()
        ep_loss = 0.0; nstep = 0
        opt.zero_grad()
        for bi, b in enumerate(train_dl):
            if b is None: continue
            input_ids = b["input_ids"].to(args.device)
            attn = b["attention_mask"].to(args.device)
            sep = b["step_end_pos"].to(args.device)
            sm = b["step_mask"].to(args.device)
            gt = b["gt_step"].to(args.device)
            step_logits, traj_logit = model(input_ids, attn, sep, sm)
            loss = probe_loss(step_logits, traj_logit, sm, gt,
                              variant=args.variant, pos_weight=args.pos_weight)
            (loss / args.grad_accum).backward()
            ep_loss += loss.item(); nstep += 1
            if (bi + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); opt.zero_grad()
            if (bi + 1) % 20 == 0:
                print(f"    ep {ep+1} step {bi+1}/{len(train_dl)}  loss(avg)={ep_loss/max(nstep,1):.4f}", flush=True)
        # flush gradient
        if nstep % args.grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad()
        dt = time.time() - t0
        val_m = _metrics(_predict(model, val_dl, args.device)) if val_dl else None
        test_ms = {tag: _metrics(_predict(model, dl, args.device)) for tag, dl in test_dls.items()}
        history.append({"epoch": ep+1, "loss": ep_loss/max(nstep,1), "val": val_m, "tests": test_ms})
        line = f"  ep {ep+1}/{args.epochs}: loss={ep_loss/max(nstep,1):.4f} ({dt:.1f}s)  "
        line += f"val={val_m.get('exact_f1',0):.2f}  " if val_m else ""
        line += "  ".join(f"{tag}={m['exact_f1']:.2f}" for tag, m in test_ms.items())
        print(line, flush=True)

        primary = val_m["exact_f1"] if val_m else next(iter(test_ms.values()))["exact_f1"]
        if best is None or primary > best["score"]:
            best = {"score": primary, "epoch": ep+1, "val_metrics": val_m,
                    "test_metrics": test_ms,
                    "test_preds": {tag: _predict(model, dl, args.device) for tag, dl in test_dls.items()}}
            # Save best adapter
            os.makedirs(args.out + "_adapter", exist_ok=True)
            model.backbone.save_pretrained(args.out + "_adapter")
            torch.save(model.probe.state_dict(), args.out + "_probe.pt")

    train_wall = time.time() - t_train_start
    peak_mem = torch.cuda.max_memory_allocated() / 1024 / 1024
    head_disk = os.path.getsize(args.out + "_probe.pt") if os.path.exists(args.out + "_probe.pt") else 0
    adapter_dir = args.out + "_adapter"
    adapter_disk = 0
    if os.path.isdir(adapter_dir):
        for root, _, files in os.walk(adapter_dir):
            for f in files: adapter_disk += os.path.getsize(os.path.join(root, f))

    out_payload = {
        "variant": args.variant, "lora_mode": args.lora_mode, "lora_r": args.lora_r,
        "max_len": args.max_len, "epochs": args.epochs,
        "best_epoch": best["epoch"],
        "val_metrics": best["val_metrics"], "test_metrics": best["test_metrics"],
        "test_preds": best["test_preds"],
        "history": history,
        "cost": {
            "trainable_params_backbone_lora": n_back,
            "trainable_params_head": n_head,
            "trainable_params_total": n_back + n_head,
            "train_wallclock_sec": train_wall,
            "peak_gpu_mem_mb": peak_mem,
            "head_disk_bytes": head_disk,
            "adapter_disk_bytes": adapter_disk,
            "device": args.device,
            "n_train": len(train_ds),
        },
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out_payload, f, indent=2, default=str)
    print(f"\n  saved {args.out}", flush=True)
    for tag, m in best["test_metrics"].items():
        print(f"  best ep {best['epoch']}: {tag} Exact-F1={m['exact_f1']:.2f}", flush=True)


if __name__ == "__main__":
    main()
