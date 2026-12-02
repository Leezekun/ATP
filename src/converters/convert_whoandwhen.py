"""Who&When → unified schema.

Source:
  data/whoandwhen/Hand-Crafted.parquet      (58 rows)
  data/whoandwhen/Algorithm-Generated.parquet (126 rows)

Schema notes (verified 2026-05-13):
  - All 184 trajectories are failures (no y=0); test-only.
  - history entries have just {content, role|name}; no tool_calls/responses fields.
  - mistake_step is 1-indexed in original.
  - **W&W original prompt includes ground_truth — we exclude it**.
  - For binary metrics (FAR), W&W contributes only y=1 cases (FAR self-evaluates to 0).
"""

from __future__ import annotations

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import make_turn, write_jsonl

DATA_DIR = "data/whoandwhen"
OUT_DIR = "unified"


def _normalize_role(raw_role: str) -> str:
    """ cross-dataset role normalization (P5 + P7 fixes).

    - human → user (P5: align Hand-Crafted with AF/APB/AH-reformat convention)
    - assistant (lowercase) → Assistant (P7: within-W&W casing consistency)
    Named sub-agents (e.g. WebSurfer, Orchestrator (-> X)) preserved as-is;
    P6 (Orchestrator embedded action) intentionally tolerated.
    """
    if not raw_role:
        return "Assistant"
    lr = raw_role.lower()
    if lr == "human":
        return "user"
    if lr == "assistant":
        return "Assistant"
    return raw_role


def _row_to_unified(row: pd.Series, subdomain: str) -> dict | None:
    history = row["history"]
    if history is None or (hasattr(history, "__len__") and len(history) == 0):
        history = []
    # W&W mistake_step is 0-indexed in both HC and AG (verified 2026-05-13).
    ms = row.get("mistake_step")
    try:
        gt_step = int(ms) if ms is not None and not pd.isna(ms) else -1
    except (TypeError, ValueError):
        gt_step = -1

    # P3: drop trajectories whose source mistake_step exceeds history length.
    # Source data bug: 3 Hand-Crafted trajectories have invalid mistake_step.
    if gt_step >= len(history):
        return None

    turns = []
    for i, h in enumerate(history):
        # HC uses 'role', AG uses 'name' for speaker
        raw_speaker = h.get("role") if h.get("role") else h.get("name", "Assistant")
        speaker = _normalize_role(raw_speaker or "Assistant")
        turns.append(make_turn(
            step=i,
            role=speaker,
            thought="",
            action="",  # W&W doesn't separate tool calls
            content=h.get("content", "") or "",
        ))

    qid = row.get("question_ID", "noid")
    return {
        "id":         f"ww_{subdomain}_{qid}",
        "domain":     "whoandwhen",
        "subdomain":  subdomain,
        "task_desc":  row.get("question", "") or "",
        "turns":      turns,
        "gt_step":    gt_step,
        "gt_agent":   row.get("mistake_agent") or "Assistant",
        "step_labels": None,
        "split":      "test",
    }


def run() -> dict:
    hc = pd.read_parquet(f"{DATA_DIR}/Hand-Crafted.parquet")
    ag = pd.read_parquet(f"{DATA_DIR}/Algorithm-Generated.parquet")

    recs = []
    n_dropped = 0
    for _, row in hc.iterrows():
        out = _row_to_unified(row, "Hand-Crafted")
        if out is None: n_dropped += 1
        else: recs.append(out)
    for _, row in ag.iterrows():
        out = _row_to_unified(row, "Algorithm-Generated")
        if out is None: n_dropped += 1
        else: recs.append(out)

    path = f"{OUT_DIR}/ww.test.jsonl"
    n = write_jsonl(recs, path)
    n_unsafe = sum(1 for r in recs if r["gt_step"] >= 0)
    n_unknown = sum(1 for r in recs if r["gt_step"] == -1)
    print(f"  ww.test: {n} traj   (with_decisive_step={n_unsafe}, missing_step={n_unknown})  -> {path}")
    print(f"  (P3 dropped {n_dropped} trajectories with mistake_step out of range)")
    return {"test": n}


if __name__ == "__main__":
    print("=== Who&When converter ===")
    counts = run()
    print(f"\nDone. Counts: {counts}")
