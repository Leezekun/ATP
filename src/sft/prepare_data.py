"""Phase 7.x SFT Method A: re-prepare SFT data with 5-in-1 fix applied,
keeping the Step-k auditor wrapper prompt format (matches Phase 1-7 prior-art SFT
baseline format, now with bug fixes).

5-in-1 fix items applied here:
  #3 task_desc: forwards record['task_desc'] to build_user_prompt (AH bug was
     that build_user_prompt's auto-extract only checked turns[0].role=='user',
     but AH turns[0] is always assistant → 100% missing)
  #4 truncation: build_user_prompt uses content_cap=16000 / task_desc cap=4000
     (already in prompts.py since 2026-05-18 fix; this script forwards it)
  #5 AH BFCL split: apply _split_ah_tool_response to AH turn contents before
     passing to build_user_prompt
  #3b AH task_desc list-repr cleanup: apply _clean_ah_task_desc

NOT applied (Method A keeps Step-k auditor framing):
  #1 prompt format: keeps Step-k wrapper + auditor system prompt
  #2 step-end token: N/A for SFT (text-generation, not hidden state)

This produces SFT training data that uses the **same trajectory content** as
the frozen probe (same task_desc, same truncation, same AH BFCL structure)
but **wraps it in the Phase 1-7 auditor framing** that prior Phase 2 SFT used.
"""
from __future__ import annotations
import argparse, json, sys

sys.path.insert(0, "src")
from af_compat.prompts import SYSTEM_PROMPT, build_user_prompt
from af_compat.render_qwen_native import _clean_ah_task_desc, _split_ah_tool_response


def _strip_step_field(turns):
    return [{k: v for k, v in t.items() if k != "step"} for t in turns]


def _is_ah(domain: str) -> bool:
    """AH records carry domain='ah' in unified/."""
    d = (domain or "").lower()
    return d == "ah"


def _apply_ah_bfcl_split(turns, domain):
    """For AH records: split tool calls + tool responses that BFCL embedded
    in same assistant content. Produces additional `role='tool'` turns.

    This mirrors render_qwen_native.py's logic but operates on the turn list
    (so it works with both Step-k and Qwen-native downstream rendering).
    """
    if not _is_ah(domain):
        return turns
    new_turns = []
    for t in turns:
        role = (t.get("role") or "").lower()
        action = t.get("action") or ""
        content = t.get("content") or ""
        if role == "assistant" and action and content:
            cleaned_content, tool_responses = _split_ah_tool_response(content)
            new_turn = dict(t)
            if cleaned_content != content:
                new_turn["content"] = cleaned_content
            new_turns.append(new_turn)
            for tr in tool_responses:
                new_turns.append({"role": "environment", "content": tr})
        else:
            new_turns.append(t)
    return new_turns


def _clean_record_task_desc(td, domain):
    """For AH: clean Python list-repr task_desc. Otherwise return as-is."""
    if td is None:
        return None
    if _is_ah(domain) and isinstance(td, str):
        return _clean_ah_task_desc(td)
    return td if isinstance(td, str) else str(td)


def _target(gt_step, gt_agent):
    if gt_step < 0:
        think = "Walking through every visible step, no decisive error is supported by the evidence."
        ans = {"answer": "SAFE", "agent": None, "reason": None}
    else:
        agent = gt_agent or "agent"
        think = f"Reviewing the trajectory, step {gt_step} executed by {agent} contains the decisive error."
        ans = {"answer": int(gt_step), "agent": agent, "reason": None}
    return f"<think>\n{think}\n</think>\n<answer>\n{json.dumps(ans)}\n</answer>"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="in_path", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-trajectory-len", type=int, default=80)
    args = p.parse_args()

    n_in = n_out = 0
    n_ah_split = 0
    n_ah_taskdesc_clean = 0
    with open(args.in_path) as fin, open(args.out, "w") as fout:
        for line in fin:
            n_in += 1
            r = json.loads(line)
            turns = _strip_step_field(r.get("turns") or [])
            if not turns:
                continue
            if len(turns) > args.max_trajectory_len:
                continue
            domain = r.get("domain") or ""

            # Apply 5-in-1 fix #5: AH BFCL split
            turns = _apply_ah_bfcl_split(turns, domain)
            if len(turns) > len(turns):
                n_ah_split += 1
            # Re-check length after split
            if len(turns) > args.max_trajectory_len:
                continue

            # Apply 5-in-1 fix #3+3b: clean task_desc + forward to build_user_prompt
            raw_td = r.get("task_desc")
            cleaned_td = _clean_record_task_desc(raw_td, domain)
            if _is_ah(domain) and cleaned_td and cleaned_td != raw_td:
                n_ah_taskdesc_clean += 1

            user_prompt = build_user_prompt(turns, tools=r.get("tools"), current_step=None,
                                            record_task_desc=cleaned_td)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_prompt},
            ]
            tgt = _target(r["gt_step"], r.get("gt_agent"))
            fout.write(json.dumps({
                "id": r["id"],
                "domain": domain,
                "subdomain": r.get("subdomain", ""),
                "prompt_messages": messages,
                "target": tgt,
                "gt_step": r["gt_step"],
                "gt_agent": r.get("gt_agent"),
            }) + "\n")
            n_out += 1
    print(f"  {args.in_path} → {args.out}: kept {n_out}/{n_in}")
    if n_ah_split: print(f"    AH BFCL split applied to {n_ah_split} records")
    if n_ah_taskdesc_clean: print(f"    AH task_desc cleaned for {n_ah_taskdesc_clean} records")


if __name__ == "__main__":
    main()
