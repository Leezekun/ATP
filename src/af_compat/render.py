"""Render a unified-schema trajectory into the AF auditor prompt.

Thin wrapper around vendored prompts.py to adapt our unified turn dicts
(which have a `step` field) to the upstream signature (which doesn't).
"""

from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import SYSTEM_PROMPT, build_messages, build_user_prompt, parse_response, AuditVerdict  # noqa: F401


def to_af_turns(turns: list[dict]) -> list[dict]:
    """Drop the `step` field so the upstream renderer doesn't error."""
    out = []
    for t in turns:
        out.append({
            "role":    t.get("role", "Assistant"),
            "thought": t.get("thought", ""),
            "action":  t.get("action", ""),
            "content": t.get("content", ""),
        })
    return out


def render_messages(record: dict, current_step: int | None = None,
                    tools: list[dict] | None = None) -> list[dict]:
    """Render a unified-schema trajectory into AF auditor chat messages.

    Bug-fix (2026-05-18): forwards record['task_desc'] (top-level field) so the
    auditor model actually sees the user request — previously AH (100%) /
    APB / WW (with role='assistant' first turns) lost the task entirely.
    """
    af_turns = to_af_turns(record["turns"])
    task_desc = record.get("task_desc")
    return build_messages(af_turns, tools=tools, current_step=current_step,
                          record_task_desc=task_desc)
