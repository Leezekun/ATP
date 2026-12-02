"""FLOPs / cost accounting for GRPO runs, consistent with src/eval/cost.py.

GRPO per completion processes (prompt + completion) tokens THREE times:
  - rollout generation (fwd):           2 · N · (p+c)
  - policy update (fwd+bwd):            6 · N · (p+c)
  - reference / KL forward (fwd):       2 · N · (p+c)   (PEFT: base w/ adapter disabled)
  => total ≈ 10 · N · (p+c) per completion. (Same 2ND/6ND conventions as cost.py.)
This lets GRPO be placed on the SAME FLOPs axis as ATP (2·N·D) and SFT (6·N·D).
"""
import json

from transformers import TrainerCallback

# param counts identical to src/eval/cost.py
N_PARAMS = {
    "Qwen/Qwen2.5-7B-Instruct": 7.62e9,
    "Qwen/Qwen3-8B": 8.19e9,
    "meta-llama/Llama-3.2-3B-Instruct": 3.21e9,
}


def n_params(model: str) -> float:
    return N_PARAMS.get(model, 7.0e9)


class GRPOCostCallback(TrainerCallback):
    """Accumulate realized completion tokens & completion count across training."""

    def __init__(self, pdbs: int, ga: int):
        self.per_step = pdbs * ga          # completions per optimizer step
        self.comp_tok = 0.0                # Σ completion tokens (all generations)
        self.n_gen = 0                     # Σ completions
        self.steps = 0

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "completion_length" in logs:
            self.comp_tok += float(logs["completion_length"]) * self.per_step
            self.n_gen += self.per_step
            self.steps += 1


def write_grpo_cost(path, *, model, wall_s, mean_prompt_tokens, cb,
                    num_generations, n_prompts, epochs, label, n_gpus=1):
    N = n_params(model)
    n_gen = cb.n_gen or int(n_prompts * num_generations * epochs)
    comp_tok = cb.comp_tok
    mean_comp = comp_tok / max(n_gen, 1)
    prompt_tok_total = mean_prompt_tokens * n_gen      # prompt re-processed per completion
    total_tok = prompt_tok_total + comp_tok
    gen = 2.0 * N * total_tok
    train = 6.0 * N * total_tok
    ref = 2.0 * N * total_tok
    out = {
        "label": label, "model": model, "method": "grpo",
        "wall_clock_s": round(wall_s, 1), "n_gpus": n_gpus,
        "gpu_seconds": round(wall_s * n_gpus, 1),
        "n_prompts": n_prompts, "num_generations": num_generations, "epochs": epochs,
        "optimizer_steps": cb.steps, "n_completions": int(n_gen),
        "mean_prompt_tokens": round(mean_prompt_tokens, 1),
        "mean_completion_tokens": round(mean_comp, 1),
        "total_tokens_processed": int(total_tok), "n_params": N,
        "train_flops": {"rollout_2ND": gen, "policy_fwdbwd_6ND": train,
                        "ref_kl_2ND": ref, "total": gen + train + ref},
        "flops_note": "per completion 2N(p+c)[gen]+6N(p+c)[fwd+bwd]+2N(p+c)[ref] = 10N·tokens; cost.py conventions",
    }
    json.dump(out, open(path, "w"), indent=2)
    print(f"[grpo-cost] {label}: total train FLOPs={out['train_flops']['total']:.3e} "
          f"wall={wall_s:.0f}s n_completions={int(n_gen)} -> {path}", flush=True)
    return out
