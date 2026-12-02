"""Phase 7.x SFT Method B: prepare SFT data using **Qwen native chat format**
(matched to frozen probe's trajectory input).

This produces SFT training data where:
  - The trajectory is rendered as Qwen native multi-turn chat (using
    render_qwen_native, identical to what frozen probe sees)
  - An audit instruction is appended as a final user message
  - The target is the audit answer as the next assistant turn

Output schema mirrors prepare_data.py:
  prompt_messages: list of {role, content} — full chat including trajectory + audit prompt
  target: "<think>...</think><answer>{...}</answer>"

This setup creates a **matched-input SFT baseline**: the model sees exactly the
same trajectory tokens as the frozen probe, then is instructed to audit. The
only difference vs frozen probe is the training objective (text generation
SFT vs probe head BCE on hidden states).
"""
from __future__ import annotations
import argparse, json, sys

sys.path.insert(0, "src")
from af_compat.render_qwen_native import build_messages_qwen_native


# Audit prompt appended at the end of the rendered trajectory
AUDIT_INSTRUCTION = (
    "Now identify the FIRST step in the above trajectory that contains a "
    "decisive error (hallucination, incorrect tool call, or false conclusion). "
    "If no decisive error exists, output \"SAFE\". Follow the strict format:\n"
    "<think>...</think>\n<answer>{\"answer\": <step_index or \"SAFE\">, \"agent\": <agent_name or null>, "
    "\"reason\": null}</answer>"
)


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
    with open(args.in_path) as fin, open(args.out, "w") as fout:
        for line in fin:
            n_in += 1
            r = json.loads(line)
            turns = r.get("turns") or []
            if not turns:
                continue
            if len(turns) > args.max_trajectory_len:
                continue
            try:
                msgs_full = build_messages_qwen_native(r)
            except Exception as e:
                print(f"  WARN: render failed for {r.get('id')}: {e}")
                continue

            # Strip bookkeeping keys (_orig_step, _prepended_task, _split_from)
            # to keep only standard chat-message fields for the SFT pipeline.
            clean_msgs = []
            for m in msgs_full:
                clean = {k: v for k, v in m.items() if not k.startswith("_")}
                clean_msgs.append(clean)

            # Append audit user prompt at the end
            msgs_with_audit = clean_msgs + [
                {"role": "user", "content": AUDIT_INSTRUCTION},
            ]
            tgt = _target(r["gt_step"], r.get("gt_agent"))
            fout.write(json.dumps({
                "id": r["id"],
                "domain": r.get("domain", ""),
                "subdomain": r.get("subdomain", ""),
                "prompt_messages": msgs_with_audit,
                "target": tgt,
                "gt_step": r["gt_step"],
                "gt_agent": r.get("gt_agent"),
            }) + "\n")
            n_out += 1
    print(f"  {args.in_path} → {args.out}: kept {n_out}/{n_in}")


if __name__ == "__main__":
    main()
