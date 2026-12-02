"""R1-style minimal GRPO on AF online auditing (per-prefix prompts).

Cold-start = existing label-only per-prefix SFT LoRA adapter (avoids the single-stage
GRPO -> all-SAFE collapse noted in AgentForesight). Verifiable reward only (no reward
model); see src/grpo/af_common.py. TRL GRPOTrainer + LoRA, HF-generate rollouts
(use_vllm optional). One A6000 48GB.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import torch
from datasets import Dataset

sys.path.insert(0, "src")
from grpo.af_common import build_af_grpo_records, af_reward_func  # noqa: E402
from grpo.cost import GRPOCostCallback, write_grpo_cost  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="meta-llama/Llama-3.2-3B-Instruct")
    ap.add_argument("--adapter", default=None,
                    help="SFT LoRA adapter for cold-start; OMIT for pure GRPO from base (fresh LoRA)")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--exclude-keys", default=None,
                    help="json file: list of [id, prefix_k] to drop from GRPO (e.g. tiny-SFT set)")
    ap.add_argument("--data", default="data/sft/af.train.prefix.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=512, help="num prompts (balanced SAFE/FAIL)")
    ap.add_argument("--g", type=int, default=8, help="num_generations per prompt")
    ap.add_argument("--pdbs", type=int, default=8, help="per_device_train_batch_size (>= g, %% g == 0)")
    ap.add_argument("--ga", type=int, default=4, help="grad accumulation steps")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--beta", type=float, default=0.04, help="KL coefficient")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--max-prompt-len", type=int, default=4096)
    ap.add_argument("--max-completion-len", type=int, default=400)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    # vLLM rollout acceleration (env: grpo_vllm = vllm 0.7.2 + torch 2.5.1; trl 0.15.2 has
    # NO colocate mode -> needs a DEDICATED vllm GPU. Run as a single process with exactly
    # 2 visible GPUs: cuda:0=train, cuda:1=vllm. Default OFF (HF-generate) for back-compat.)
    ap.add_argument("--use-vllm", action="store_true", help="use vLLM for rollouts (needs grpo_vllm env + dedicated GPU)")
    ap.add_argument("--vllm-device", default="auto", help="'auto' -> cuda:{num_processes}; or 'cuda:1'")
    ap.add_argument("--vllm-gmu", type=float, default=0.85, help="vllm_gpu_memory_utilization on dedicated card")
    ap.add_argument("--vllm-max-model-len", type=int, default=None, help="default = max_prompt_len + max_completion_len")
    args = ap.parse_args()
    print(f"[grpo-af] base={args.base_model} adapter={args.adapter} n={args.n} g={args.g}", flush=True)

    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel, get_peft_model, LoraConfig
    from trl import GRPOTrainer, GRPOConfig

    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16,
        trust_remote_code=True, attn_implementation="sdpa",
    )
    if args.adapter:
        model = PeftModel.from_pretrained(base, args.adapter, is_trainable=True)
        print(f"[grpo-af] cold-start from adapter {args.adapter}", flush=True)
    else:
        lcfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05,
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                          "gate_proj", "up_proj", "down_proj"],
                          task_type="CAUSAL_LM")
        model = get_peft_model(base, lcfg)
        print("[grpo-af] PURE GRPO from base (fresh LoRA, no SFT cold-start)", flush=True)
    model.config.use_cache = False
    model.enable_input_require_grads()  # needed for PEFT + gradient checkpointing
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[grpo-af] trainable params={n_train:,}", flush=True)

    excl = set()
    if args.exclude_keys:
        excl = {tuple(k) for k in json.load(open(args.exclude_keys))}
        print(f"[grpo-af] excluding {len(excl)} (id,prefix_k) from GRPO pool", flush=True)
    records = build_af_grpo_records(args.data, n=args.n, seed=args.seed, balance=True,
                                    exclude_keys=excl)
    ds = Dataset.from_list(records)
    nfail = sum(1 for r in records if r["gold_step"] >= 0)
    print(f"[grpo-af] dataset n={len(ds)} FAIL={nfail} SAFE={len(ds)-nfail}", flush=True)
    # mean prompt tokens (capped at max_prompt_len, as GRPO truncates) for FLOPs accounting
    plens = [min(args.max_prompt_len, len(tok(tok.apply_chat_template(
        r["prompt"], tokenize=False, add_generation_prompt=True),
        add_special_tokens=False)["input_ids"])) for r in records]
    mean_ptok = sum(plens) / len(plens)

    vmml = args.vllm_max_model_len or (args.max_prompt_len + args.max_completion_len)
    if args.use_vllm:
        print(f"[grpo-af] vLLM rollouts ON: device={args.vllm_device} gmu={args.vllm_gmu} "
              f"max_model_len={vmml} (dedicated GPU; dtype=bf16 to match policy)", flush=True)
    cfg = GRPOConfig(
        output_dir=args.out,
        num_generations=args.g,
        per_device_train_batch_size=args.pdbs,
        gradient_accumulation_steps=args.ga,
        learning_rate=args.lr,
        beta=args.beta,
        temperature=args.temperature,
        max_prompt_length=args.max_prompt_len,
        max_completion_length=args.max_completion_len,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=1,
        save_steps=args.save_steps,
        save_strategy="steps",
        report_to=[],
        seed=args.seed,
        log_completions=True,
        # vLLM (active only when --use-vllm; vllm_dtype MUST equal policy dtype, see vLLM #14483)
        use_vllm=args.use_vllm,
        vllm_device=args.vllm_device,
        vllm_gpu_memory_utilization=args.vllm_gmu,
        vllm_dtype="bfloat16",
        vllm_max_model_len=(vmml if args.use_vllm else None),
    )
    if args.use_vllm:
        # vLLM owns a dedicated GPU (vllm_device). With >1 visible GPU the HF Trainer would
        # nn.DataParallel-replicate the policy onto the vLLM card (broadcast_coalesced -> OOM,
        # or NCCL-SHM error on small /dev/shm). Pin training to ONE GPU; vLLM placement and
        # trl's direct load_weights() weight-sync (cudaMemcpy, no NCCL) are unaffected.
        _ = cfg.device       # materialize _setup_devices (sets _n_gpu = device_count)
        cfg._n_gpu = 1
        # Force vLLM EAGER mode. trl 0.15.2 inits vLLM with cudagraph (enforce_eager=False);
        # after each per-step load_weights the cudagraph replay returns empty/garbage
        # completions -> argmax-on-empty crash in _prepare_inputs. Eager re-reads fresh weights
        # every forward, so the post-sync model generates correctly (verified by diag_vllm_loadweights).
        import vllm as _vllm
        _orig_llm_init = _vllm.LLM.__init__
        def _eager_llm_init(self, *a, **kw):
            kw.setdefault("enforce_eager", True)
            # trl 0.15.2 hard-codes enable_prefix_caching=True. After the per-step load_weights
            # the cached prefix KV is stale (computed with old weights) -> the 2nd generate after
            # a sync returns all-empty completions -> argmax-on-empty crash. Disable prefix cache.
            kw["enable_prefix_caching"] = False
            return _orig_llm_init(self, *a, **kw)
        _vllm.LLM.__init__ = _eager_llm_init
    cost_cb = GRPOCostCallback(args.pdbs, args.ga)
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[af_reward_func],
        args=cfg,
        train_dataset=ds,
        processing_class=tok,
        callbacks=[cost_cb],
    )
    if args.use_vllm:
        # trl 0.15.2 + vLLM fixes, set on the trainer (no site-packages patch):
        # (1) Force a weight-sync BEFORE the first rollout so the cold-start/initial adapter
        #     lands in vLLM. Default _last_loaded_step==global_step==0 SKIPS the first sync ->
        #     vLLM would generate from the un-adapted base while the policy carries the adapter
        #     -> importance ratio / KL blow-up (observed kl=6.5e5 on tiny-SFT cold-start).
        trainer._last_loaded_step = -1
        # (2) Forbid 0-token completions: vLLM can emit empty outputs, and trl's EOS-mask does
        #     argmax over a size-0 completion dim -> IndexError in _prepare_inputs.
        trainer.sampling_params.min_tokens = 1
    t0 = time.time()
    trainer.train()
    wall = time.time() - t0
    trainer.save_model(args.out)
    label = ("grpo_af_pure" if not args.adapter else "grpo_af_coldstart") + f"_{args.out.rstrip('/').split('/')[-1]}"
    write_grpo_cost(f"{args.out}/grpo_cost.json", model=args.base_model, wall_s=wall,
                    mean_prompt_tokens=mean_ptok, cb=cost_cb, num_generations=args.g,
                    n_prompts=len(ds), epochs=args.epochs, label=label)
    print(f"[grpo-af] === DONE -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
