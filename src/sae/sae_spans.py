"""sae_spans.py — sub-span token-range detection + per-step metadata for the sparse-autoencoder analysis.

Pure text/tokenizer logic (NO model load) so it can be dry-run on CPU.

Observer render (src/af_compat/prompts.py:_format_trajectory):
    Step i - {role}:
      [Thought] {thought}
      [Action] {action}
      [Content] {content}
  - sub-parts within a step are joined by single '\n'; the reliable anchors are the
    literal markers '  [Thought] ', '  [Action] ', '  [Content] '.
  - steps are joined by '\n\n'; step block ends at the '\n\n' before 'Step k+1 -'.

find_substep_token_ranges() returns, per step, inclusive token ranges for the whole
step and for each present sub-span (thought/action/content), using the tokenizer's
offset_mapping. step_metadata() computes shallow per-step features from the raw turns.
"""
from __future__ import annotations
import json

MARKERS = [("thought", "  [Thought] "), ("action", "  [Action] "), ("content", "  [Content] ")]


def _char_to_tok(offsets, char_start, char_end):
    """Inclusive token range [t0,t1] covering char span [char_start,char_end).
    Returns None if no token overlaps."""
    toks = [ti for ti, (s, e) in enumerate(offsets) if e > char_start and s < char_end and e > s]
    if not toks:
        return None
    return (toks[0], toks[-1])


def find_substep_token_ranges(text, n_steps, tokenizer, max_len=None):
    """Return list (len n_steps) of dicts:
        {'whole': (t0,t1), 'thought': (t0,t1)|None, 'action': ..., 'content': ...}
    or None if the 'Step k -' structure is not found. Token indices index the
    tokenization of `text` (add_special_tokens=False), matching the extractor."""
    anchor = text.find("TRAJECTORY (num_turns=")
    if anchor < 0:
        return None
    step_starts = []
    sf = anchor
    for k in range(n_steps):
        i = text.find(f"Step {k} -", sf)
        if i < 0:
            return None
        step_starts.append(i)
        sf = i + len(f"Step {k} -")
    # step block end (exclusive)
    step_ends = []
    for k in range(n_steps):
        if k + 1 < n_steps:
            step_ends.append(step_starts[k + 1])
        else:
            ie = text.find("<|im_end|>", step_starts[k])
            step_ends.append(ie if ie >= 0 else len(text))

    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False,
                    truncation=(max_len is not None), max_length=max_len or int(1e9))
    offsets = enc["offset_mapping"]

    out = []
    for k in range(n_steps):
        s0, s1 = step_starts[k], step_ends[k]
        rec = {"whole": _char_to_tok(offsets, s0, s1)}
        # locate markers within [s0,s1) and their content spans up to the next marker / step end
        present = []
        for name, mk in MARKERS:
            mpos = text.find(mk, s0, s1)
            if mpos >= 0:
                present.append((mpos, name))
        present.sort()
        for idx, (mpos, name) in enumerate(present):
            seg_end = present[idx + 1][0] if idx + 1 < len(present) else s1
            rec[name] = _char_to_tok(offsets, mpos, seg_end)
        for name, _ in MARKERS:
            rec.setdefault(name, None)
        out.append(rec)
    return out


def _action_json_valid(action):
    if not action:
        return False
    a = action.strip()
    try:
        json.loads(a)
        return True
    except Exception:
        return False


def step_metadata(turns):
    """Shallow per-step metadata (list of dicts, len = len(turns)). Pure python.
    Fields chosen for agent-failure relevance."""
    metas = []
    n = len(turns)
    prev_action = None
    for i, t in enumerate(turns):
        role = (t.get("role") or "").lower()
        thought = t.get("thought") or ""
        action = t.get("action") or ""
        content = t.get("content") or ""
        is_tool = any(x in role for x in ("tool", "environment", "observation", "user"))
        m = {
            "step_len_chars": len(thought) + len(action) + len(content),
            "thought_len": len(thought),
            "action_len": len(action),
            "content_len": len(content),
            "has_tool_call": bool(action) or bool(t.get("tool_calls")),
            "n_tool_calls": len(t.get("tool_calls") or []) or (1 if action else 0),
            "is_tool_response": bool(is_tool and content and not action),
            "action_json_valid": _action_json_valid(action),
            "repeats_prev_action": bool(action and action == prev_action),
            "pos_norm": (i / max(n - 1, 1)),   # ⚠️ positional (leakage-prone): off by default
        }
        metas.append(m)
        if action:
            prev_action = action
    return metas


# metadata fields used by default (positional excluded by default — leakage)
META_FIELDS_DEFAULT = [
    "step_len_chars", "thought_len", "action_len", "content_len",
    "has_tool_call", "n_tool_calls", "is_tool_response",
    "action_json_valid", "repeats_prev_action",
]
META_FIELDS_POSITIONAL = ["pos_norm"]
