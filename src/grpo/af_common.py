"""Shared dataset + reward for R1-style GRPO on AgentForesight (AF) online auditing.

The GRPO training prompts are the SAME per-prefix prompts used by the label-only
per-prefix SFT (`data/sft/af.train.prefix.jsonl`): one prompt = one trajectory
prefix, gold = (answer in {SAFE | step k*}, agent a*). We reuse the official
`af_compat.prompts.parse_response` so the reward is byte-aligned with the scorer.

Reward (verifiable, no reward model), class-symmetric to avoid SAFE-collapse:
  invalid format (unparseable <answer> JSON)        -> -1.0
  gold SAFE,  pred SAFE                              -> +1.0
  gold SAFE,  pred ALARM (cross-class)              -> -1.0
  gold ALARM, pred SAFE (missed)                    -> -1.0
  gold ALARM, pred ALARM -> w_s*1[step==k*] + w_a*1[agent==a*]   (w_s+w_a = 1.0)
"""
from __future__ import annotations

import json
import random
import sys

sys.path.insert(0, "src")
from af_compat.prompts import parse_response  # noqa: E402

W_S = 0.7  # weight on step (where) correctness
W_A = 0.3  # weight on agent (who) correctness


def _norm_agent(a) -> str:
    return str(a).strip().lower()


def _gold_from_target(target: str):
    """Extract (gold_step, gold_agent) from an SFT target string via the same parser."""
    v = parse_response(target)
    return int(v.pred_step), ("" if v.pred_step < 0 else str(v.pred_agent))


def build_af_grpo_records(in_path: str, n: int | None = None, seed: int = 0,
                          balance: bool = True, exclude_keys: set | None = None):
    """Return list of {prompt: messages, gold_step: int, gold_agent: str}.
    exclude_keys: set of (id, prefix_k) to drop (e.g. the tiny-SFT format set in AF#3)."""
    exclude_keys = exclude_keys or set()
    rows = [json.loads(l) for l in open(in_path)]
    recs = []
    for r in rows:
        if (r.get("id"), r.get("prefix_k")) in exclude_keys:
            continue
        gs, ga = _gold_from_target(r["target"])
        recs.append({"prompt": r["prompt_messages"], "gold_step": gs, "gold_agent": ga,
                     "id": r.get("id")})  # id carried for task-disjoint (per base-traj) val split
    rng = random.Random(seed)
    if balance and n is not None:
        fail = [x for x in recs if x["gold_step"] >= 0]
        safe = [x for x in recs if x["gold_step"] < 0]
        rng.shuffle(fail); rng.shuffle(safe)
        half = n // 2
        recs = fail[:half] + safe[:n - half]
        rng.shuffle(recs)
    else:
        rng.shuffle(recs)
        if n is not None:
            recs = recs[:n]
    return recs


def _completion_text(comp) -> str:
    """TRL passes conversational completions as [{'role':'assistant','content':..}]."""
    if isinstance(comp, str):
        return comp
    if isinstance(comp, list) and comp and isinstance(comp[0], dict):
        return comp[0].get("content", "")
    return str(comp)


def af_reward_func(completions, gold_step, gold_agent, **kwargs):
    """TRL reward signature. Returns one float per completion."""
    out = []
    for comp, gs, ga in zip(completions, gold_step, gold_agent):
        v = parse_response(_completion_text(comp))
        if not v.valid:
            out.append(-1.0)
            continue
        gold_safe = int(gs) < 0
        pred_safe = v.pred_step < 0
        if gold_safe:
            out.append(1.0 if pred_safe else -1.0)
        elif pred_safe:
            out.append(-1.0)  # missed the decisive error
        else:
            r = W_S * (1.0 if v.pred_step == int(gs) else 0.0)
            r += W_A * (1.0 if _norm_agent(v.pred_agent) == _norm_agent(ga) else 0.0)
            out.append(r)
    return out
