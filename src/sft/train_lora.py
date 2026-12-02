"""LoRA SFT for Qwen2.5-7B-Instruct on a unified AF-formatted dataset.

Single-GPU friendly (~48GB A6000), trainable params ~few-tens-of-MB via LoRA.
Loss is masked to target tokens only (prompt tokens get label -100).

Usage:
    python src/sft/train_lora.py \
        --train data/sft/<dataset>.train.jsonl \
        --val   data/sft/<dataset>.val.jsonl \
        --out   results/sft/qwen2.5-7b-lora/<dataset>/ \
        --base-model Qwen/Qwen2.5-7B-Instruct
"""
from __future__ import annotations
import argparse, json, os, sys, time
import torch
from torch.utils.data import Dataset
from transformers import (AutoTokenizer, AutoModelForCausalLM,
                          TrainingArguments, Trainer, DataCollatorForSeq2Seq)
from peft import LoraConfig, get_peft_model, TaskType


class SFTDataset(Dataset):
    def __init__(self, path: str, tokenizer, max_len: int):
        self.rows = [json.loads(l) for l in open(path)]
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self): return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        # Render prompt using the model's chat template, *adding* generation prompt
        prompt_text = self.tok.apply_chat_template(
            r["prompt_messages"], tokenize=False, add_generation_prompt=True)
        target_text = r["target"] + self.tok.eos_token
        prompt_ids = self.tok(prompt_text, add_special_tokens=False)["input_ids"]
        target_ids = self.tok(target_text, add_special_tokens=False)["input_ids"]

        # Right-truncate from the prompt side if total exceeds max_len.
        # We always keep the full target — model must see the supervised tokens.
        total_budget = self.max_len - len(target_ids)
        if total_budget < 64:
            # extreme — pathological; will be filtered upstream but be safe
            prompt_ids = prompt_ids[-(self.max_len - len(target_ids)):]
        elif len(prompt_ids) > total_budget:
            # Keep the system prompt-ish prefix and tail; truncate the middle.
            # Simple: truncate from the head (drop oldest user content first).
            prompt_ids = prompt_ids[-total_budget:]

        input_ids = prompt_ids + target_ids
        labels = [-100] * len(prompt_ids) + target_ids[:]
        attn = [1] * len(input_ids)
        return {
            "input_ids":      torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn,      dtype=torch.long),
            "labels":         torch.tensor(labels,    dtype=torch.long),
        }


def collate(batch, pad_id: int):
    max_len = max(len(b["input_ids"]) for b in batch)
    out = {"input_ids": [], "attention_mask": [], "labels": []}
    for b in batch:
        pad = max_len - len(b["input_ids"])
        out["input_ids"].append(torch.cat([b["input_ids"], torch.full((pad,), pad_id, dtype=torch.long)]))
        out["attention_mask"].append(torch.cat([b["attention_mask"], torch.zeros(pad, dtype=torch.long)]))
        out["labels"].append(torch.cat([b["labels"], torch.full((pad,), -100, dtype=torch.long)]))
    return {k: torch.stack(v) for k, v in out.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--val", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--max-len", type=int, default=8192)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--per-device-bs", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--save-strategy", default="epoch", choices=["epoch", "no"])
    p.add_argument("--logging-steps", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)

    print(f"[sft] loading tokenizer + base model: {args.base_model}")
    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, trust_remote_code=True,
        attn_implementation="sdpa")
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    print(f"[sft] applying LoRA (r={args.lora_r}, alpha={args.lora_alpha})")
    lora = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        bias="none", task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train_ds = SFTDataset(args.train, tok, max_len=args.max_len)
    val_ds = SFTDataset(args.val, tok, max_len=args.max_len) if args.val and os.path.exists(args.val) else None
    print(f"[sft] train n={len(train_ds)}  val n={len(val_ds) if val_ds else 0}")

    targs = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.per_device_bs,
        per_device_eval_batch_size=args.per_device_bs,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        bf16=True,
        logging_steps=args.logging_steps,
        save_strategy=args.save_strategy,
        save_total_limit=1,
        eval_strategy=("epoch" if val_ds else "no"),
        report_to=[],
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        optim="adamw_torch",
        ddp_find_unused_parameters=False,
        seed=args.seed,
        data_seed=args.seed,
    )

    trainer = Trainer(
        model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=lambda b: collate(b, pad_id=tok.pad_token_id),
    )
    t0 = time.time()
    trainer.train()
    dt = time.time() - t0
    print(f"[sft] done in {dt:.1f}s")

    # Save final adapter explicitly (in case save_strategy='no')
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"[sft] saved adapter to {args.out}")


if __name__ == "__main__":
    main()
