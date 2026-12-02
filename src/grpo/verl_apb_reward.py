"""verl custom reward for APB dense ternary post-hoc auditing.

Register with:
  custom_reward_function.path=src/grpo/verl_apb_reward.py
  custom_reward_function.name=compute_score

Called PER SAMPLE by verl's NaiveRewardManager:
  compute_score(data_source, solution_str, ground_truth, extra_info)
solution_str = decoded assistant completion (skip_special_tokens=True).

ground_truth (from parquet reward_model.ground_truth) is the JSON-encoded
ref step_labels, e.g. '{"3": 1, "5": -1, ...}'. We reuse apb_reward_func verbatim
=> reward = per-trajectory StepAcc in [0,1], byte-aligned with the official scorer.
Pure-python (json/re/typing + tqdm); ensure `pip install tqdm` in verl's env.
"""
from __future__ import annotations

import importlib.util
import json
import sys

REPO_SRC = "src"
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

_spec = importlib.util.spec_from_file_location(
    "atp_apb_common", f"{REPO_SRC}/grpo/apb_common.py")
_apb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_apb)
apb_reward_func = _apb.apb_reward_func


def compute_score(data_source=None, solution_str="", ground_truth=None,
                  extra_info=None, **kwargs):
    """Return per-trajectory StepAcc in [0,1] for a single APB completion."""
    ref = json.loads(ground_truth) if isinstance(ground_truth, str) else (ground_truth or {})
    return float(apb_reward_func([solution_str], [ref])[0])
