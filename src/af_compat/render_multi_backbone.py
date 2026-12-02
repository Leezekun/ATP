"""Multi-backbone chat-format renderer for G1 generality study.

Reuses build_messages_qwen_native to produce a backbone-agnostic message list,
then applies backbone-specific transformations + chat template + step-end token
indexing. Step-end semantics are preserved across backbones so downstream
probe code (P-L / P-ML / P-G / P-TxHead-L4) is unchanged.

Supported backbones (verified 2026-05-19 against official tokenizer):

  qwen25-7b  : Qwen/Qwen2.5-7B-Instruct  — <|im_end|> (151645)         [baseline]
  qwen3-8b   : Qwen/Qwen3-8B            — <|im_end|> (151645)         [same family, next gen]
  llama32-3b : meta-llama/Llama-3.2-3B-Instruct — <|eot_id|> (128009) [tool→ipython auto]
  gemma3-4b  : google/gemma-3-4b-it      — <end_of_turn> (106)         [no system, no tool, fold]
"""
from __future__ import annotations

import json
from typing import Any

import sys
sys.path.insert(0, "src")

from af_compat.render_qwen_native import (
    build_messages_qwen_native,
    _maybe_cap,
    CONTENT_CAP,
    TASK_DESC_CAP,
)


BACKBONE_CONFIG = {
    "qwen25-7b": {
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "step_end_token": "<|im_end|>",
        "step_end_id": 151645,
        "chat_template_kwargs": {},
        "has_system_role": True,
        "has_tool_role": True,
        "implicit_system": False,
    },
    "qwen3-8b": {
        "model_id": "Qwen/Qwen3-8B",
        "step_end_token": "<|im_end|>",
        "step_end_id": 151645,
        "chat_template_kwargs": {"enable_thinking": False},
        "has_system_role": True,
        "has_tool_role": True,
        "implicit_system": False,
    },
    "llama32-3b": {
        "model_id": "meta-llama/Llama-3.2-3B-Instruct",
        "step_end_token": "<|eot_id|>",
        "step_end_id": 128009,
        "chat_template_kwargs": {},
        "has_system_role": True,
        "has_tool_role": True,        # template auto-maps tool→ipython
        "implicit_system": True,      # template ALWAYS prepends a system header (date) even if absent
    },
    "gemma3-4b": {
        "model_id": "google/gemma-3-4b-it",
        "step_end_token": "<end_of_turn>",
        "step_end_id": 106,
        "chat_template_kwargs": {},
        "has_system_role": False,     # must fold system → first user
        "has_tool_role": False,       # must fold tool → user (with <tool_response> wrap)
        "implicit_system": False,
    },
}


def _gemma_fold_messages(msgs: list[dict]) -> tuple[list[dict], list[int]]:
    """Fold messages for Gemma 3: system→first user prefix, tool→user, drop tool_calls field.
    Returns (new_msgs, orig_indices) where orig_indices[i] = the original msg index
    that produced new_msgs[i] (for step_end mapping).

    Strategy:
      1. Collect system messages into a buffer (prepended to first user)
      2. Each non-system message becomes one Gemma message:
         - user/tool → user role
         - assistant (with optional tool_calls inlined as <tool_call>...</tool_call> text)
                    → assistant role (template renders as 'model')
      3. orig_indices tracks which msg from `msgs` produced each output (for step_end mapping).
         System msgs are merged into the next user; their orig_index is recorded as
         shared with that user msg.

    NOTE: Gemma also requires strict user/assistant alternation. We don't auto-merge
    consecutive user messages here (handled by caller / step_mapping later if needed).
    """
    out: list[dict] = []
    orig_indices: list[list[int]] = []  # list of original-msg indices contributing to each output msg

    pending_system_prefix: list[str] = []
    pending_system_orig_indices: list[int] = []

    for i, m in enumerate(msgs):
        role = m["role"]
        content = m.get("content", "")
        tool_calls = m.get("tool_calls", [])

        if role == "system":
            if content:
                pending_system_prefix.append(content)
            pending_system_orig_indices.append(i)
            continue

        # Build content with any pending system fold + tool_call inlining
        if role == "user":
            if pending_system_prefix:
                new_content = "\n\n".join(pending_system_prefix + [content]) if content else "\n\n".join(pending_system_prefix)
                new_msg = {"role": "user", "content": new_content}
                contrib = pending_system_orig_indices + [i]
                pending_system_prefix = []
                pending_system_orig_indices = []
            else:
                new_msg = {"role": "user", "content": content}
                contrib = [i]
            out.append(new_msg)
            orig_indices.append(contrib)

        elif role == "tool":
            # Fold tool into user role with <tool_response> wrap (mimics Qwen style)
            tool_wrapped = f"<tool_response>{content}</tool_response>"
            if pending_system_prefix:
                tool_wrapped = "\n\n".join(pending_system_prefix + [tool_wrapped])
                contrib = pending_system_orig_indices + [i]
                pending_system_prefix = []
                pending_system_orig_indices = []
            else:
                contrib = [i]
            out.append({"role": "user", "content": tool_wrapped})
            orig_indices.append(contrib)

        else:  # assistant
            parts = []
            if content:
                parts.append(content)
            for tc in tool_calls:
                func = tc.get("function", {})
                name = func.get("name", "")
                args = func.get("arguments", "")
                if isinstance(args, (dict, list)):
                    args = json.dumps(args, ensure_ascii=False)
                parts.append(f"<tool_call>\n{{\"name\": \"{name}\", \"arguments\": {args}}}\n</tool_call>")
            asst_content = "\n".join(parts) if parts else " "  # Gemma errors on empty content
            # Pending system before first asst is unusual (no preceding user); fold into asst content
            if pending_system_prefix:
                asst_content = "\n\n".join(pending_system_prefix + [asst_content])
                contrib = pending_system_orig_indices + [i]
                pending_system_prefix = []
                pending_system_orig_indices = []
            else:
                contrib = [i]
            out.append({"role": "assistant", "content": asst_content})
            orig_indices.append(contrib)

    # If trailing system messages remain, append as user message
    if pending_system_prefix:
        out.append({"role": "user", "content": "\n\n".join(pending_system_prefix)})
        orig_indices.append(pending_system_orig_indices)

    return out, orig_indices


def render_backbone(record: dict, tokenizer, backbone: str) -> tuple[str, list[int], dict]:
    """Render a unified-schema trajectory in `backbone`'s native chat format.

    Returns (chat_text, step_end_token_indices, meta).

    step_end_token_indices[k] = token index of `<step-end>` token for original turn k,
    or -1 if not found (e.g. truncated, or for system turns under Gemma).
    """
    if backbone not in BACKBONE_CONFIG:
        raise ValueError(f"Unknown backbone: {backbone}. Choices: {list(BACKBONE_CONFIG)}")
    cfg = BACKBONE_CONFIG[backbone]
    step_end_id = cfg["step_end_id"]

    # Build canonical Qwen-style message list (handles AH task_desc prepend, AH tool-response split, etc.)
    msgs_full = build_messages_qwen_native(record)

    # Backbone-specific message transformations
    if backbone == "gemma3-4b":
        # Strip private keys and apply Gemma folding
        clean_msgs = [{k: v for k, v in m.items() if not k.startswith("_")} for m in msgs_full]
        gemma_msgs, orig_indices_per_out = _gemma_fold_messages(clean_msgs)
        # Insert synthetic placeholder user msgs between consecutive same-role msgs
        # to preserve strict user/asst alternation (required by Gemma chat template).
        # CRITICAL for WW (multi-agent: 66 consecutive assistant turns from sub-agents):
        # without this, all 66 step_ends would collapse to 1 token position, killing
        # per-step probing. With synthetic placeholders each turn gets its own end token.
        new_msgs: list[dict] = []
        new_origs: list[list[int]] = []
        for m, origs in zip(gemma_msgs, orig_indices_per_out):
            if new_msgs and new_msgs[-1]["role"] == m["role"]:
                # Insert placeholder of opposite role
                placeholder_role = "user" if m["role"] == "assistant" else "assistant"
                placeholder_content = "[continue]" if placeholder_role == "user" else " "
                new_msgs.append({"role": placeholder_role, "content": placeholder_content})
                new_origs.append([])  # synthetic, no orig contributor
            new_msgs.append(dict(m))
            new_origs.append(list(origs))
        gemma_msgs, orig_indices_per_out = new_msgs, new_origs
        rendered = tokenizer.apply_chat_template(
            gemma_msgs, tokenize=False, add_generation_prompt=False,
            **cfg["chat_template_kwargs"],
        )
        enc = tokenizer(rendered, add_special_tokens=False, return_tensors=None)
        token_ids = enc["input_ids"]
        end_positions = [i for i, t in enumerate(token_ids) if t == step_end_id]

        # Map each gemma output msg → step-end position
        msg_to_endpos: dict[int, int] = {}
        for j in range(min(len(gemma_msgs), len(end_positions))):
            msg_to_endpos[j] = end_positions[j]

        # orig_msg_idx (in msgs_full) → step_end position
        orig_msg_to_endpos: dict[int, int] = {}
        for j, contributors in enumerate(orig_indices_per_out):
            if j in msg_to_endpos:
                for orig_msg_idx in contributors:
                    orig_msg_to_endpos[orig_msg_idx] = msg_to_endpos[j]

        # _orig_step → step_end position (via orig_msg_idx)
        orig_to_endpos: dict[int, int] = {}
        for j_msg, m in enumerate(msgs_full):
            orig_step = m.get("_orig_step")
            if orig_step is not None and j_msg in orig_msg_to_endpos:
                orig_to_endpos[orig_step] = orig_msg_to_endpos[j_msg]

        n_turns = len(record["turns"])
        step_end_indices = [orig_to_endpos.get(i, -1) for i in range(n_turns)]

        meta = {
            "backbone": backbone,
            "prepended_task": any(m.get("_prepended_task") for m in msgs_full),
            "n_msgs": len(msgs_full),
            "n_gemma_msgs": len(gemma_msgs),
            "n_end_tokens": len(end_positions),
            "total_tokens": len(token_ids),
            "total_chars": len(rendered),
        }
        return rendered, step_end_indices, meta

    # Qwen 2.5 / Qwen 3 / Llama 3.2 — uniform path (all support system + tool roles natively)
    clean_msgs = [{k: v for k, v in m.items() if not k.startswith("_")} for m in msgs_full]
    # Llama 3.2 chat template only supports ONE tool_call per assistant; keep first.
    if backbone == "llama32-3b":
        for m in clean_msgs:
            if m.get("role") == "assistant" and len(m.get("tool_calls", [])) > 1:
                m["tool_calls"] = m["tool_calls"][:1]
    rendered = tokenizer.apply_chat_template(
        clean_msgs, tokenize=False, add_generation_prompt=False,
        **cfg["chat_template_kwargs"],
    )
    enc = tokenizer(rendered, add_special_tokens=False, return_tensors=None)
    token_ids = enc["input_ids"]
    end_positions = [i for i, t in enumerate(token_ids) if t == step_end_id]

    # Detect implicit system injection by counting expected end tokens vs actual.
    # Qwen 2.5 auto-injects "You are Qwen, ..." default system if no explicit system msg.
    # Llama 3.2 ALWAYS injects a system header (with date) even if no explicit system.
    # Qwen 3 does NOT inject implicit system if absent.
    has_explicit_system = any(m["role"] == "system" for m in msgs_full)
    # Count expected end tokens from msgs_full (merging consecutive tools into one for Qwen)
    expected_msg_count = 0
    j = 0
    while j < len(msgs_full):
        if msgs_full[j]["role"] == "tool" and backbone in ("qwen25-7b", "qwen3-8b"):
            while j + 1 < len(msgs_full) and msgs_full[j + 1]["role"] == "tool":
                j += 1
            j += 1
        else:
            j += 1
        expected_msg_count += 1
    # If there are 1 more end-tokens than expected msgs, an implicit system was prepended.
    if len(end_positions) == expected_msg_count + 1 and not has_explicit_system:
        sys_offset = 1
    elif len(end_positions) == expected_msg_count:
        sys_offset = 0
    else:
        # Fallback to explicit-system-based heuristic
        sys_offset = 0 if has_explicit_system else (1 if cfg["implicit_system"] else 0)

    msg_to_endpos: dict[int, int] = {}
    end_idx = sys_offset
    j = 0
    while j < len(msgs_full):
        role = msgs_full[j]["role"]
        if role == "tool":
            # Qwen merges consecutive tool msgs into one user block (single end token).
            # Llama 3.2 emits one ipython header per tool msg (separate end tokens).
            if backbone in ("qwen25-7b", "qwen3-8b"):
                run_end = j
                while run_end + 1 < len(msgs_full) and msgs_full[run_end + 1]["role"] == "tool":
                    run_end += 1
                if end_idx < len(end_positions):
                    shared = end_positions[end_idx]
                    for k in range(j, run_end + 1):
                        msg_to_endpos[k] = shared
                end_idx += 1
                j = run_end + 1
            else:  # llama32-3b: one ipython per tool msg
                if end_idx < len(end_positions):
                    msg_to_endpos[j] = end_positions[end_idx]
                end_idx += 1
                j += 1
        else:
            if end_idx < len(end_positions):
                msg_to_endpos[j] = end_positions[end_idx]
            end_idx += 1
            j += 1

    orig_to_endpos: dict[int, int] = {}
    for j, m in enumerate(msgs_full):
        orig = m.get("_orig_step")
        if orig is not None and j in msg_to_endpos:
            orig_to_endpos[orig] = msg_to_endpos[j]

    n_turns = len(record["turns"])
    step_end_indices = [orig_to_endpos.get(i, -1) for i in range(n_turns)]

    meta = {
        "backbone": backbone,
        "prepended_task": any(m.get("_prepended_task") for m in msgs_full),
        "n_msgs": len(msgs_full),
        "n_end_tokens": len(end_positions),
        "total_tokens": len(token_ids),
        "total_chars": len(rendered),
    }
    return rendered, step_end_indices, meta
