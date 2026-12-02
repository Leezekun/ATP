"""AgentProcessBench → unified schema.

Source: data/apb/<source>/test.jsonl
        4 sources: hotpotqa, gaia_dev, bfcl, tau2 (250 trajectories each).

Structural facts (verified 2026-05-13):
  - Each source has 50 unique query_index × 5 sample_index = 250 trajectories.
  - **Must split by query_index, not by trajectory**, to avoid leakage of
    same task's 5 policy rollouts across train/val/test.
  - step_labels is dict {str(msg_idx): label} keyed to message indices
    in the `messages` list. Only assistant messages are labeled.
  - For Paradigm 1: gt_step = first message_idx with label = -1 (else -1).
  - For Paradigm 2: produce step_labels array aligned 1:1 with turns
    (use 0 for messages without explicit label).

Split: stratified by source × by task,
  35 train / 8 val / 7 test tasks per source ⇒ 175/40/35 trajectories per source.
"""

from __future__ import annotations

import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import make_turn, safe_json_dumps, write_jsonl

DATA_DIR = "data/apb"
OUT_DIR = "unified"

SOURCES = ["hotpotqa", "gaia_dev", "bfcl", "tau2"]
SPLIT_SEED = 1337  # fixed for reproducibility
SOURCE_OFFSET = {  # deterministic seed offset per source (no python hash() since unstable)
    "hotpotqa": 0,
    "gaia_dev": 1,
    "bfcl":     2,
    "tau2":     3,
}


def _by_task_split(query_indices: set, source: str) -> dict[int, str]:
    """Task-level split per source: 35 train / 15 test tasks (no separate val pool),
    giving 300 test trajectories. Train pool is 35 tasks per source.
    """
    qi_sorted = sorted(query_indices)
    rng = random.Random(SPLIT_SEED + SOURCE_OFFSET[source])
    rng.shuffle(qi_sorted)
    train_n, test_n = 35, 15
    assert train_n + test_n == len(qi_sorted), \
        f"{source}: expected 50 tasks, got {len(qi_sorted)}"
    out = {}
    for qi in qi_sorted[:train_n]: out[qi] = "train"
    for qi in qi_sorted[train_n:]: out[qi] = "test"
    return out


def _record_to_unified(rec: dict, source: str, split: str) -> dict:
    msgs = rec["messages"]
    step_labels_dict = rec.get("step_labels", {}) or {}

    # turns: 1 message → 1 turn (preserve message index = turn index)
    turns = []
    step_labels_arr: list[int] = []  # per-turn ternary, aligned with turns
    for i, m in enumerate(msgs):
        role = m.get("role", "?")
        unified_role = {
            "user": "user",
            "assistant": "Assistant",
            "system": "system",
            "tool": "environment",
        }.get(role, role)

        thought = m.get("reasoning_content") or ""
        action = ""
        tool_calls = m.get("tool_calls")
        if tool_calls:
            action = safe_json_dumps(tool_calls)
        content = m.get("content") or ""
        if isinstance(content, list):
            # OpenAI multipart content
            content = json.dumps(content, ensure_ascii=False)

        # Iron rule (Rule C): assistant turns with tool_calls + text content
        # route the text to `thought` (reasoning preceding the call), leaving
        # `content` empty. Without tool_calls, text stays in `content`.
        # Only applies to assistant role; user/system/tool turns keep content.
        if unified_role == "Assistant" and action and content:
            if thought:
                # Both reasoning_content AND content present — concatenate
                thought = f"{thought}\n\n{content}"
            else:
                thought = content
            content = ""

        turns.append(make_turn(step=i, role=unified_role,
                               thought=thought, action=action, content=content))
        # step label for this msg (0 if not explicitly labeled, i.e. non-assistant or unlabeled)
        sl = step_labels_dict.get(str(i))
        step_labels_arr.append(int(sl) if sl is not None else 0)

    # gt_step (Paradigm 1): first index with label = -1
    err_indices = sorted([int(k) for k, v in step_labels_dict.items() if v == -1])
    gt_step = err_indices[0] if err_indices else -1

    # task description: first user msg
    task_desc = ""
    for m in msgs:
        if m.get("role") == "user":
            c = m.get("content") or ""
            if isinstance(c, str): task_desc = c[:1000]
            break
    if not task_desc:
        task_desc = rec.get("question", "") or rec.get("task_description", "") or ""

    return {
        "id":         f"apb_{source}_{rec['total_index']:04d}",
        "domain":     "apb",
        "subdomain":  source,
        "task_desc":  task_desc,
        "turns":      turns,
        "gt_step":    gt_step,
        "gt_agent":   "Assistant",
        "step_labels": step_labels_arr,  # Paradigm 2
        "split":      split,
    }


def run() -> dict:
    buckets = {"train": [], "test": []}
    for src in SOURCES:
        recs = [json.loads(l) for l in open(f"{DATA_DIR}/{src}/test.jsonl")]
        qi_set = {r["query_index"] for r in recs}
        qi_to_split = _by_task_split(qi_set, src)
        for r in recs:
            split = qi_to_split[r["query_index"]]
            buckets[split].append(_record_to_unified(r, src, split))

    counts = {}
    for split, recs in buckets.items():
        path = f"{OUT_DIR}/apb.{split}.jsonl"
        counts[split] = write_jsonl(recs, path)
        n_err = sum(1 for r in recs if r["gt_step"] >= 0)
        print(f"  apb.{split}: {counts[split]} traj   (err={n_err})  -> {path}")
    return counts


if __name__ == "__main__":
    print("=== APB converter ===")
    counts = run()
    print(f"\nDone. Counts: {counts}")
