"""Shared dataset + reward for R1-style GRPO on APB (AgentProcessBench).

APB is post-hoc dense: one prompt = one full trajectory; target = a JSON
``{"step_labels": {abs_idx: -1/0/+1}}`` over every assistant step. We reuse APB's
official ``_extract_json_object`` (external/apb) and ``normalize_step_labels``
(src/eval/apb_metrics_official) so the reward is byte-aligned with the scorer.

Reward = per-trajectory StepAcc (step_micro_acc) = matched_steps / total_gold_steps
in [0,1]. Dense + continuous -> least collapse-prone (APB pilots first).
Empty/unparseable prediction -> 0.0.
"""
from __future__ import annotations

import json
import random
import sys

sys.path.insert(0, "external/apb")
sys.path.insert(0, "src")
from eval.llm_annotation import _extract_json_object  # noqa: E402  (external/apb/eval)
from eval.apb_metrics_official import normalize_step_labels  # noqa: E402  (src/eval)


def parse_step_labels(raw: str) -> dict:
    """Model text -> normalized {str(idx): int} ; {} on any failure."""
    try:
        obj = _extract_json_object(raw)
        sl = obj.get("step_labels")
        if not isinstance(sl, dict):
            return {}
        return normalize_step_labels(sl)
    except Exception:
        return {}


def _completion_text(comp) -> str:
    if isinstance(comp, str):
        return comp
    if isinstance(comp, list) and comp and isinstance(comp[0], dict):
        return comp[0].get("content", "")
    return str(comp)


def build_apb_grpo_records(in_path: str, n: int | None = None, seed: int = 0,
                           exclude_ids: set | None = None):
    """Return list of {prompt: messages, ref_labels: {str:int}, total_index: int}."""
    exclude_ids = exclude_ids or set()
    rows = [json.loads(l) for l in open(in_path)]
    recs = []
    for r in rows:
        ti = int(r.get("total_index", -1))
        if ti in exclude_ids:
            continue  # leakage guard: never train on a test trajectory
        ref = parse_step_labels(r["target"])
        if not ref:
            continue  # skip rows whose gold target won't parse (should be ~none)
        recs.append({"prompt": r["prompt_messages"], "ref_labels": ref, "total_index": ti})
    rng = random.Random(seed)
    rng.shuffle(recs)
    if n is not None:
        recs = recs[:n]
    return recs


def apb_reward_func(completions, ref_labels, **kwargs):
    """TRL reward signature. Per-trajectory StepAcc in [0,1]."""
    out = []
    for comp, ref in zip(completions, ref_labels):
        ref_n = normalize_step_labels(ref)
        if not ref_n:
            out.append(0.0)
            continue
        pred_n = parse_step_labels(_completion_text(comp))
        matches = sum(1 for k, v in ref_n.items() if pred_n.get(k) == v)
        out.append(matches / len(ref_n))
    return out
