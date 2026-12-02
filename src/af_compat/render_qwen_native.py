"""Render unified-schema trajectory in Qwen2.5-7B-Instruct's native chat format.

Decisions baked in:
- Q1: NO audit-framing system prompt. Use Qwen's default system message
      (auto-injected by apply_chat_template if no system message provided),
      which is "You are Qwen, created by Alibaba Cloud. You are a helpful
      assistant." — exactly what the model expects.
- Q2: WW multi-agent → Option A: `[As <AgentName>]` content prefix on
      assistant turns whose original role is a named sub-agent.
- Q3: Tool calls use Qwen's native `tool_calls` message structure (renders to
      `<tool_call>...</tool_call>` via chat template). Tool responses use
      `<tool_response>...</tool_response>` wrapping inside user-role messages.
- Q4: Preserve original turn count. Each original turn = exactly one message.
      Exception: AH where `task_desc` is prepended as new user message at
      position 0; `step_end_indices` returned by render() reflect ORIGINAL
      turn indexing — caller doesn't need to remap gt_step.
- Q5: M=1 per step: hidden state at each turn's `<|im_end|>` token.

Cap (option B): per-content cap 16000 chars; task_desc cap 4000 chars.
"""

from __future__ import annotations

import json
from typing import Any


CONTENT_CAP = 16000
TASK_DESC_CAP = 4000
IM_END_TOKEN_ID = 151645   # Qwen2.5 <|im_end|>


def _maybe_cap(s: str | None, cap: int = CONTENT_CAP) -> str:
    if not s:
        return ""
    if len(s) > cap:
        return s[:cap] + "... [truncated]"
    return s


# A task_desc field can be stored by the source converter as
#   " ".join(str(x) for x in [['req1'], ['req2'], ...])
# which produces  '["req1"] ["req2"] [\'req3\']'  with brackets and quotes visible.
# Detect that pattern and unwrap to clean prose.
import re as _re
_AH_REPR_TOKEN = _re.compile(r"\[\s*['\"](?P<text>.*?)['\"]\s*\]", _re.DOTALL)


def _clean_ah_task_desc(td: str) -> str:
    """If `td` looks like Python list-repr concatenation (AH bug), parse out
    the inner strings and reformat as numbered user requests."""
    if not td:
        return td
    # Heuristic: starts with `[` and contains `] [` separators (AH pattern)
    stripped = td.lstrip()
    if not stripped.startswith("[") or "] [" not in td:
        return td
    requests = []
    for m in _AH_REPR_TOKEN.finditer(td):
        text = m.group("text").strip()
        if text:
            requests.append(text)
    if not requests:
        return td  # parse failed, fall back to raw
    if len(requests) == 1:
        return requests[0]
    return "\n\n".join(f"User request {i+1}: {t}" for i, t in enumerate(requests))


def _split_ah_tool_response(content: str | None) -> tuple[str, list[str]]:
    """For AH-style combined turns where the original `content` field holds
    `[tool_responses] [...]` (the actual tool result(s)), split into individual
    payload strings so each tool_call can be paired with its own response.

    Returns (cleaned_assistant_content, [tool_response_payload, ...]).
    Returns (content, []) if no [tool_responses] pattern."""
    if not content:
        return "", []
    s = content.lstrip()
    if not s.startswith("[tool_responses]"):
        return content, []
    raw = s[len("[tool_responses]"):].strip()
    # raw is typically a JSON array like ["res1", "res2", ...]
    parsed: list = []
    try:
        obj = json.loads(raw)
        if isinstance(obj, list):
            parsed = obj
        else:
            parsed = [obj]
    except Exception:
        # Fall back to outer-bracket strip + naive single-string treatment
        if raw.startswith("[") and raw.endswith("]"):
            inner = raw[1:-1].strip()
            if len(inner) >= 2 and inner[0] in ("'", '"') and inner[-1] == inner[0]:
                inner = inner[1:-1]
            parsed = [inner] if inner else []
        else:
            parsed = [raw]
    payloads = [str(x) for x in parsed]
    return "", payloads


def _map_role(orig_role: str) -> str:
    """Map source role name to Qwen role.

    Note (2026-05-26): AF/APB unified use role='environment' for tool responses,
    while AH reformat uses role='tool' directly. Both should map to Qwen's
    role='tool' (the chat template wraps in <tool_response> and renders the
    block under <|im_start|>user at the token level).
    """
    lr = orig_role.lower()
    if lr in ("user", "human"):
        return "user"
    if lr == "system":
        return "system"
    if lr in ("environment", "tool"):
        return "tool"
    return "assistant"


def _is_named_agent(orig_role: str) -> bool:
    """True for WW sub-agent names worth marking with `[As X]`."""
    return orig_role not in ("user", "human", "system",
                              "assistant", "Assistant", "environment", "tool")


def _parse_action_json(action_str: str) -> list[dict] | None:
    """Parse [Action] JSON. Returns list of {name, arguments} dicts or None."""
    if not action_str or action_str.strip() in ("", "[]", "null"):
        return None
    try:
        obj = json.loads(action_str)
    except Exception:
        return None
    if isinstance(obj, list):
        return [c for c in obj if isinstance(c, dict)]
    if isinstance(obj, dict):
        return [obj]
    return None


def _action_to_qwen_tool_calls(action_str: str) -> list[dict]:
    """Convert action JSON → list of Qwen tool_calls dicts (format expected by
    the chat template). Returns [] if parse fails."""
    parsed = _parse_action_json(action_str)
    if not parsed:
        return []
    out = []
    for call in parsed:
        if "function" in call and isinstance(call["function"], dict):
            name = call["function"].get("name") or ""
            args = call["function"].get("arguments") or ""
        else:
            name = call.get("name") or ""
            args = call.get("arguments") or call.get("args") or ""
        if isinstance(args, (dict, list)):
            args = json.dumps(args, ensure_ascii=False)
        elif not isinstance(args, str):
            args = str(args)
        out.append({
            "type": "function",
            "function": {"name": name, "arguments": args},
        })
    return out


def _build_assistant_content(turn: dict, marker: str = "") -> str:
    """Build the text body of an assistant message: optional [As X] marker +
    thought + content. The `action` is handled separately via tool_calls."""
    parts: list[str] = []
    if marker:
        parts.append(marker)
    thought = _maybe_cap(turn.get("thought") or "")
    if thought:
        parts.append(thought)
    content = _maybe_cap(turn.get("content") or "")
    if content:
        parts.append(content)
    return "\n\n".join(parts)


def _build_user_content(turn: dict) -> str:
    """For a 'user' role turn — direct content (already a user message)."""
    return _maybe_cap(turn.get("content") or "")


def _build_tool_content(turn: dict) -> str:
    """For tool role: PLAIN content (template auto-wraps in <tool_response>).
    Note: do NOT manually pre-wrap, the Qwen2.5 chat template will add the
    <tool_response>...</tool_response> tags itself."""
    content = _maybe_cap(turn.get("content") or "")
    # If content was already manually wrapped (legacy), unwrap to avoid double
    if content.lstrip().startswith("<tool_response>") and content.rstrip().endswith("</tool_response>"):
        s = content.strip()
        s = s[len("<tool_response>"):]
        s = s[:-len("</tool_response>")]
        content = s.strip()
    return content


def build_messages_qwen_native(record: dict) -> list[dict]:
    """Construct Qwen-native chat message list (with _orig_step bookkeeping
    keys for downstream step-end mapping)."""
    domain = record.get("domain", "")
    turns = record["turns"]

    msgs: list[dict] = []

    # Prepend task as new user msg ONLY if no user/human turn already carries it.
    # AF/APB/WW with role[0] in (user, human) → task already in turns[0], no prepend.
    # APB role[0]='system', role[1]='user' → user task already in turns[1], no prepend.
    # WW assistant-starting (role[0]='assistant') → task embedded in turns[0] content;
    #   we still prepend the canonical task_desc so the model sees a clean header.
    # AH role[0]='assistant' (no user turn at all) → must prepend task_desc.
    has_user_or_human_turn = any(t.get("role", "").lower() in ("user", "human")
                                   for t in turns)
    if not has_user_or_human_turn and record.get("task_desc"):
        td_raw = str(record["task_desc"])
        td_clean = _clean_ah_task_desc(td_raw)
        td = _maybe_cap(td_clean, cap=TASK_DESC_CAP)
        msgs.append({"role": "user", "content": td, "_orig_step": None,
                     "_prepended_task": True})

    # Render each original turn → one message
    for i, turn in enumerate(turns):
        orig_role = turn.get("role", "assistant")
        qwen_role = _map_role(orig_role)

        if qwen_role == "system":
            msgs.append({"role": "system",
                         "content": _maybe_cap(turn.get("content") or ""),
                         "_orig_step": i})
        elif qwen_role == "tool":
            # Use Qwen-native role='tool'; the chat template wraps in
            # <tool_response> and merges consecutive tool messages into a
            # single <|im_start|>user block.
            content = _build_tool_content(turn)
            msgs.append({"role": "tool", "content": content, "_orig_step": i})
        elif qwen_role == "user":
            content = _build_user_content(turn)
            msgs.append({"role": "user", "content": content, "_orig_step": i})
        else:  # assistant
            marker = ""
            if domain == "whoandwhen" and _is_named_agent(orig_role):
                marker = f"[As {orig_role}]"
            tool_calls = _action_to_qwen_tool_calls(turn.get("action") or "")
            # AH-style: extract [tool_responses] from content if accompanied by a tool_call
            raw_content = turn.get("content") or ""
            ah_tool_responses: list[str] = []
            if tool_calls:
                cleaned_content, ah_tool_responses = _split_ah_tool_response(raw_content)
            else:
                cleaned_content = raw_content
            tmp_turn = dict(turn)
            tmp_turn["content"] = cleaned_content
            text = _build_assistant_content(tmp_turn, marker)
            msg: dict[str, Any] = {"role": "assistant", "content": text,
                                    "_orig_step": i}
            if tool_calls:
                msg["tool_calls"] = tool_calls
            msgs.append(msg)
            # Emit each extracted AH tool response as a separate role='tool'
            # message (consecutive ones get merged into 1 user block by the
            # template, matching Qwen training distribution).
            for resp in ah_tool_responses:
                msgs.append({
                    "role": "tool",
                    "content": _maybe_cap(resp),
                    "_orig_step": None,
                    "_split_from": i,
                })

    return msgs


def render_qwen_native(record: dict, tokenizer) -> tuple[str, list[int], dict]:
    """Render and return (chat_text, step_end_token_indices, meta).

    Returns:
      chat_text: full Qwen-native rendering (ready for tokenization).
      step_end_token_indices: length == len(record['turns']); for each
                              original turn index k, the token index of its
                              `<|im_end|>` in the encoded sequence
                              (-1 if not found, e.g. on truncation).
      meta: {prepended_task, n_msgs, n_im_end, total_tokens, total_chars}
    """
    msgs_full = build_messages_qwen_native(record)
    # Strip private bookkeeping keys before sending to chat template
    clean_msgs = [{k: v for k, v in m.items() if not k.startswith("_")}
                  for m in msgs_full]

    rendered = tokenizer.apply_chat_template(clean_msgs, tokenize=False,
                                              add_generation_prompt=False)

    enc = tokenizer(rendered, add_special_tokens=False, return_tensors=None)
    token_ids = enc["input_ids"]
    im_end_positions = [i for i, t in enumerate(token_ids) if t == IM_END_TOKEN_ID]

    # The chat template auto-prepends a system message (Qwen's default or our explicit one).
    has_explicit_system = any(m["role"] == "system" for m in msgs_full)
    sys_offset = 0 if has_explicit_system else 1

    # Walk msgs and assign im_end positions. Special case: consecutive
    # role='tool' messages get merged into ONE <|im_start|>user block with
    # multiple <tool_response> children → they all share the SAME im_end
    # (the run-end im_end).
    msg_to_imend: dict[int, int] = {}
    im_idx = sys_offset
    j = 0
    while j < len(msgs_full):
        role = msgs_full[j]["role"]
        if role == "tool":
            run_end = j
            while run_end + 1 < len(msgs_full) and msgs_full[run_end + 1]["role"] == "tool":
                run_end += 1
            if im_idx < len(im_end_positions):
                shared = im_end_positions[im_idx]
                for k in range(j, run_end + 1):
                    msg_to_imend[k] = shared
            im_idx += 1
            j = run_end + 1
        else:
            if im_idx < len(im_end_positions):
                msg_to_imend[j] = im_end_positions[im_idx]
            im_idx += 1
            j += 1

    # Map _orig_step → im_end position
    orig_to_imend: dict[int, int] = {}
    for j, m in enumerate(msgs_full):
        orig = m.get("_orig_step")
        if orig is not None and j in msg_to_imend:
            orig_to_imend[orig] = msg_to_imend[j]

    n_turns = len(record["turns"])
    step_end_indices = [orig_to_imend.get(i, -1) for i in range(n_turns)]

    meta = {
        "prepended_task": any(m.get("_prepended_task") for m in msgs_full),
        "n_msgs": len(msgs_full),
        "n_im_end": len(im_end_positions),
        "total_tokens": len(token_ids),
        "total_chars": len(rendered),
    }
    return rendered, step_end_indices, meta
