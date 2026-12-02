"""verl custom reward for AF online auditing.

Register with:
  custom_reward_function.path=src/grpo/verl_af_reward.py
  custom_reward_function.name=compute_score   # (or leave unset; it's named compute_score)

verl's NaiveRewardManager calls this PER SAMPLE:
  compute_score(data_source=str, solution_str=str, ground_truth=<from parquet
                reward_model.ground_truth>, extra_info=<dict>)
where solution_str = tokenizer.decode(response_ids, skip_special_tokens=True),
i.e. the assistant completion text only (no prompt, no chat-template wrappers).

We JSON-encode AF gold as ground_truth = '{"gold_step": int, "gold_agent": str}'
(see jsonl_to_verl_parquet.py) and reuse af_reward_func verbatim so the reward is
byte-aligned with the SFT/eval scorer. Pure-python import path (no torch), so this
loads fine inside verl's own conda env regardless of its torch/vllm versions.
"""
from __future__ import annotations

import importlib.util
import json
import sys

REPO_SRC = "src"
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

# Load af_common by file path (the package has no __init__.py).
_spec = importlib.util.spec_from_file_location(
    "atp_af_common", f"{REPO_SRC}/grpo/af_common.py")
_af = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_af)
af_reward_func = _af.af_reward_func


def compute_score(data_source=None, solution_str="", ground_truth=None,
                  extra_info=None, **kwargs):
    """Return one float reward in [-1, 1] for a single AF completion."""
    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else (ground_truth or {})
    gold_step = gt.get("gold_step")
    gold_agent = gt.get("gold_agent", "")
    return float(af_reward_func([solution_str], [gold_step], [gold_agent])[0])
