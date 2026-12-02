""" cost methodology — FLOPs (primary) + complementary measures.

Conventions (Kaplan/Chinchilla):
  forward  FLOPs ≈ 2 · N_params · D_tokens
  fwd+bwd  FLOPs ≈ 6 · N_params · D_tokens   (training)

Training:
  - ATP probe: dominated by ONE forward pass over the training trajectories to
    extract features (frozen backbone). C_train ≈ 2 · N_bb · D_extract.
    (head training on cached features is negligible: 6 · N_head · D_head, N_head≪N_bb)
  - SFT (traj/prefix): C_train ≈ 6 · N_bb · D_train  (D_train = Σ examples × seq_len × epochs)

Inference (per trajectory, online auditing):
  - ATP probe: ONE forward over the trajectory. C ≈ 2 · N_bb · D_traj  (+ head ≈0)
  - generative: Σ over the n_calls per-prefix generations of 2 · N_bb · (prompt_k + gen_k)

Report: FLOPs (primary), GPU-hours (secondary, realized), trainable params / peak-mem
/ #examples / #tokens (orthogonal); inference: FLOPs/traj (primary), #calls + #gen
tokens (complementary), sec/traj (secondary).
"""
from __future__ import annotations
import json

# approximate total parameter counts (for 2ND/6ND FLOPs)
N_PARAMS = {
    "Qwen/Qwen2.5-7B-Instruct": 7.62e9,
    "Qwen/Qwen3-8B":            8.19e9,
    "meta-llama/Llama-3.2-3B-Instruct": 3.21e9,
    "qwen2.5-7b": 7.62e9, "qwen3-8b": 8.19e9, "llama3.2-3b": 3.21e9,
}

def n_params(model: str) -> float:
    return N_PARAMS.get(model, 7.0e9)

# ---- training ----
def train_flops_probe(d_extract_tokens: float, model: str) -> float:
    """One frozen-backbone forward over training trajectories (feature extraction)."""
    return 2.0 * n_params(model) * d_extract_tokens

def train_flops_sft(tokens_per_epoch: float, epochs: int, model: str) -> float:
    return 6.0 * n_params(model) * tokens_per_epoch * epochs

# ---- inference (per trajectory) ----
def infer_flops_probe_per_traj(d_traj_tokens: float, model: str) -> float:
    return 2.0 * n_params(model) * d_traj_tokens

def infer_flops_generative_per_traj(calls_tokens: list[tuple[float, float]], model: str) -> float:
    """calls_tokens = [(prompt_tokens_k, gen_tokens_k), ...] for the n_calls before halt."""
    N = n_params(model)
    return sum(2.0 * N * (p + g) for p, g in calls_tokens)

# ---- token counting helper (observer render) ----
def count_render_tokens(messages, tokenizer) -> int:
    """Tokens of the rendered chat prompt (system+user), add_generation_prompt=True."""
    txt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return len(tokenizer(txt, add_special_tokens=False)["input_ids"])

def write_cost(path: str, **fields):
    json.dump(fields, open(path, "w"), indent=2)
    return fields
