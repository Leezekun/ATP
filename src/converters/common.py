"""Shared utilities for the trajectory converters.

Unified schema (one row per trajectory in JSONL):

    {
      "id":         str,         # global unique, format "<dom>_<subdom>_<idx>"
      "domain":     str,         # "agentforesight" | "apb" | "whoandwhen"
      "subdomain":  str,         # framework name or source-benchmark name
      "task_desc":  str,         # first user message content
      "turns": [
        {"step": int (0-idx),
         "role": str,            # "user" | <agent_role> | "environment"
         "thought": str,
         "action": str,
         "content": str}, ...
      ],
      "gt_step":    int,         # 0-indexed turn idx of decisive error, or -1 if safe/no error
      "gt_agent":   str | None,  # responsible agent role, or null
      "step_labels": list | None,# APB-only: per-turn ternary {-1,0,1} aligned with turns; null otherwise
      "split":      str          # "train" | "val" | "test"
    }
"""

from __future__ import annotations

import json
import os
from typing import Any, Iterable


def write_jsonl(records: Iterable[dict], path: str) -> int:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = 0
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def make_turn(step: int, role: str, thought: str = "",
              action: str = "", content: str = "") -> dict:
    return {"step": step, "role": role,
            "thought": thought or "",
            "action": action or "",
            "content": content or ""}


def safe_json_dumps(x: Any, max_len: int = 2000) -> str:
    """Serialize tool calls / responses to compact JSON text."""
    if x is None or x == "" or x == []:
        return ""
    try:
        s = json.dumps(x, ensure_ascii=False, separators=(",", ":"))
    except Exception:
        s = str(x)
    if len(s) > max_len:
        s = s[:max_len] + " ...[truncated]"
    return s
