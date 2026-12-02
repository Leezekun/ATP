"""AFTraj (AgentForesight) → unified schema.

Source:
  data/aftraj/aftraj_safe.parquet      (1162 rows)
  data/aftraj/aftraj_unsafe.parquet    (1114 rows)
  data/aftraj/splits_test.json         (test: 169 safe + 163 unsafe)

Schema notes:
  - turns are already in {role, thought, action, content} format - direct map.
  - mistake_step is 0-indexed turn index for unsafe; -1 for safe (we set ourselves).
  - mistake_agent string for unsafe; null for safe (we set "Assistant" placeholder).
  - Test split is by family/conv_id (paper-equivalent). Rest goes to train.
"""

from __future__ import annotations

import ast
import json
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import make_turn, write_jsonl

DATA_DIR = "data/aftraj"
OUT_DIR = "unified"


def _normalize_action(action_str: str, thought_str: str, content_str: str) -> tuple[str, str, str]:
    """P8 fix: normalize AF agentic non-JSON action strings into JSON tool_calls.

    Source has 4 non-JSON action formats that `_action_to_qwen_tool_calls` can't
    parse, causing chat-native render to silently drop the action info:

      1. `[ThoughtEvent]` (~427 turns) — sentinel marker; content already has
         the reasoning text. Just clear the marker.
      2. `call X({JSON args})` (~575 turns) — single tool-call in textual form.
         Parse name + args into JSON tool_calls.
      3. `delegate(agent, task="...")` (~456 turns) — Manager delegation.
         Parse into JSON tool_calls with name='delegate'.
      4. Python-repr `[{'name': ..., 'arguments': ..., 'id': ...}]` (~33 turns)
         — JSON-like but uses single quotes. Use ast.literal_eval then json.dumps.
      5. `Thought: ...` in action (2 turns) — misplaced thought text. Drop action
         (thought field already carries the reasoning).

    Returns (action_normalized, thought, content). Unknown formats pass through
    unchanged.
    """
    if not action_str:
        return action_str, thought_str, content_str

    # Already valid JSON — no change.
    try:
        json.loads(action_str)
        return action_str, thought_str, content_str
    except Exception:
        pass

    s = action_str.strip()

    # [ThoughtEvent] marker
    if s == "[ThoughtEvent]":
        return "", thought_str, content_str

    # call X({...}); call Y({...}); ... (multi-call semicolon-separated)
    if s.startswith("call "):
        # Iteratively peel `call NAME(...);?` from the start
        calls = []
        rem = s
        pat = re.compile(r"^call\s+(\S+?)\s*\(")
        ok = True
        while rem:
            mm = pat.match(rem)
            if not mm:
                ok = False; break
            name = mm.group(1)
            rest = rem[mm.end():]
            # Find matching closing paren, accounting for nested braces in args
            depth = 1
            i = 0
            while i < len(rest) and depth > 0:
                c = rest[i]
                if c == '(': depth += 1
                elif c == ')': depth -= 1
                elif c == '"':
                    # skip string
                    j = i + 1
                    while j < len(rest) and rest[j] != '"':
                        if rest[j] == '\\': j += 2
                        else: j += 1
                    i = j
                i += 1
            if depth != 0:
                ok = False; break
            args_str = rest[:i-1]
            try:
                json.loads(args_str)
            except Exception:
                ok = False; break
            calls.append((name, args_str))
            rem = rest[i:].lstrip()
            if rem.startswith(';'):
                rem = rem[1:].lstrip()
            elif rem:
                # extra text after last call — bail
                ok = False; break
        if ok and calls:
            call_id_base = abs(hash(action_str)) % 10**12
            normalized = [
                {"id": f"af_{call_id_base + k:012d}", "type": "function",
                 "function": {"name": n, "arguments": a}}
                for k, (n, a) in enumerate(calls)
            ]
            return json.dumps(normalized, ensure_ascii=False), thought_str, content_str

    # delegate(agent, task="...")
    m = re.match(r'^delegate\((\w+),\s*task\s*=\s*(["\'])(.*)\2\s*\)\s*$', s, re.DOTALL)
    if m:
        agent, task = m.group(1), m.group(3)
        call_id = f"af_{abs(hash(action_str)) % 10**12:012d}"
        normalized = [{"id": call_id, "type": "function",
                       "function": {"name": "delegate",
                                    "arguments": json.dumps({"agent": agent, "task": task}, ensure_ascii=False)}}]
        return json.dumps(normalized, ensure_ascii=False), thought_str, content_str

    # Python-repr `[{'name': ..., 'arguments': ..., 'id': ...}]`
    if s.startswith("[{'"):
        try:
            obj = ast.literal_eval(s)
            return json.dumps(obj, ensure_ascii=False), thought_str, content_str
        except Exception:
            pass

    # Misplaced "Thought: ..." in action — drop action; thought field has it
    if s.startswith("Thought:"):
        return "", thought_str, content_str

    # Unknown format — pass through (will fail json.loads downstream)
    return action_str, thought_str, content_str


def _dedupe_thought_content(thought_str: str, content_str: str) -> tuple[str, str]:
    """P1 fix: 94% of AF T✓A✗C✓ turns have `content` literally duplicating `thought`
    (either `content == thought` or `content == "Thought: " + thought`).
    Clear the duplicate content so chat-native render doesn't emit the same text twice.

    Cases handled (1,645/1,747 across full dataset, 94%):
      (a) `content == thought` (1,079 turns; 62%)
      (b) `content == "Thought: " + thought` (566 turns; 32%)
      (c) "Thought:" marker + heavy prefix overlap with thought

    Cases preserved (102/1,747, 6%): semantically distinct CoT (thought)
    + formal answer marker (content), e.g. `content="FINAL_VERIFIED..."`.
    """
    if not (thought_str and content_str):
        return thought_str, content_str
    th = thought_str.strip()
    c = content_str.strip()
    if c == th:
        return thought_str, ""
    c_stripped = c.lstrip()
    if c_stripped.startswith('Thought:'):
        inner = c_stripped[len('Thought:'):].strip()
        if inner == th:
            return thought_str, ""
        cut = max(50, len(th) // 2)
        if (len(inner) >= cut and inner.startswith(th[:cut])) or \
           (len(th) >= cut and th.startswith(inner[:cut])):
            return thought_str, ""
    return thought_str, content_str


def _row_to_unified(row: pd.Series, is_safe: bool, split: str) -> dict:
    turns = []
    for i, t in enumerate(row["turns"]):
        thought = t.get("thought") or ""
        action  = t.get("action") or ""
        content = t.get("content") or ""
        action, thought, content = _normalize_action(action, thought, content)
        thought, content = _dedupe_thought_content(thought, content)
        turns.append(make_turn(
            step=i,
            role=t.get("role") or "Assistant",
            thought=thought,
            action=action,
            content=content,
        ))

    if is_safe:
        gt_step = -1
        gt_agent = "Assistant"
    else:
        gt_step = int(row["mistake_step"]) if row.get("mistake_step") is not None else -1
        gt_agent = row.get("mistake_agent") or "Assistant"

    # : carry AF parquet `tools` spec into unified (was dropped in /v7 → −10.83 F1).
    # Each entry is {name, description}; normalize to plain dicts (parquet gives numpy/obj).
    raw_tools = row.get("tools")
    tools = []
    if raw_tools is not None:
        for t in list(raw_tools):
            if isinstance(t, dict):
                tools.append({"name": t.get("name", ""), "description": t.get("description", "")})
            elif hasattr(t, "get"):
                tools.append({"name": t.get("name", ""), "description": t.get("description", "")})

    return {
        "id":         row["conv_id"],
        "domain":     "agentforesight",
        "subdomain":  row.get("domain", "agentic"),
        "task_desc":  row.get("task", "") or "",
        "turns":      turns,
        "tools":      tools,
        "gt_step":    gt_step,
        "gt_agent":   gt_agent,
        "step_labels": None,
        "split":      split,
    }


def run() -> dict:
    sp = json.load(open(f"{DATA_DIR}/splits_test.json"))
    test_safe   = set(sp["test_safe"])
    test_unsafe = set(sp["test_unsafe"])

    safe   = pd.read_parquet(f"{DATA_DIR}/aftraj_safe.parquet")
    unsafe = pd.read_parquet(f"{DATA_DIR}/aftraj_unsafe.parquet")

    buckets = {"train": [], "test": []}
    for _, row in safe.iterrows():
        split = "test" if row["conv_id"] in test_safe else "train"
        buckets[split].append(_row_to_unified(row, is_safe=True, split=split))
    for _, row in unsafe.iterrows():
        split = "test" if row["conv_id"] in test_unsafe else "train"
        buckets[split].append(_row_to_unified(row, is_safe=False, split=split))

    counts = {}
    for split, recs in buckets.items():
        path = f"{OUT_DIR}/af.{split}.jsonl"
        counts[split] = write_jsonl(recs, path)
        n_unsafe = sum(1 for r in recs if r["gt_step"] >= 0)
        n_safe = len(recs) - n_unsafe
        print(f"  af.{split}: {counts[split]} traj   (safe={n_safe}, unsafe={n_unsafe})  -> {path}")
    return counts


if __name__ == "__main__":
    print("=== AFTraj converter ===")
    counts = run()
    print(f"\nDone. Counts: {counts}")
