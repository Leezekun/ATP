"""Naïve full-prefix expansion of the Method-A SFT training set ( §4.3).

Cost-disadvantage experiment: the existing SFT-traj recipe (prepare_data.py)
emits ONE example per trajectory (full trajectory -> first decisive error step,
current_step=None). That is mismatched with online auditing (per-prefix query,
halt on first ALARM) and collapses to ~15 F1.

This script emits ONE example PER PREFIX step k=0..N-1, exactly matching how
`inference_lora_hf_online.py` queries the model at inference time
(`build_messages(prefix, current_step=None)` — each prefix treated as a complete
trajectory, asked for the FIRST error step or SAFE). Label semantics (online-aligned):

  gt_step e == -1 (no-error traj):            every prefix -> SAFE
  e >= 0,  k <  e  (error not yet visible):   SAFE
  e >= 0,  k >= e  (error visible in prefix): FAIL @ e   (first error step = e)

Reuses prepare_data helpers so preprocessing (5-in-1 fix, task_desc clean,
AH BFCL split) is byte-identical to the SFT-traj baseline; the ONLY difference is
trajectory -> per-prefix expansion. This yields the 11.6x example / ~8.5x token
training cost that is itself the experimental measurement.
"""
from __future__ import annotations

import argparse
import json
import sys

sys.path.insert(0, "src")
from af_compat.prompts import SYSTEM_PROMPT, build_user_prompt
from sft.prepare_data import (
    _strip_step_field,
    _is_ah,
    _apply_ah_bfcl_split,
    _clean_record_task_desc,
    _target,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="in_path", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-trajectory-len", type=int, default=80)
    args = p.parse_args()

    n_in = n_traj = n_out = 0
    n_fail = n_safe = 0
    total_user_chars = 0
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

            turns = _apply_ah_bfcl_split(turns, domain)
            if len(turns) > args.max_trajectory_len:
                continue

            raw_td = r.get("task_desc")
            cleaned_td = _clean_record_task_desc(raw_td, domain)

            e = r["gt_step"]
            n = len(turns)
            n_traj += 1

            # one example per prefix step k = 0 .. n-1
            for k in range(n):
                prefix = turns[: k + 1]
                # match inference EXACTLY: build_messages(prefix, current_step=None)
                user_prompt = build_user_prompt(prefix, tools=r.get("tools"), current_step=None,
                                                record_task_desc=cleaned_td)
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ]
                # online-aligned label: error visible iff e>=0 and k>=e
                if e is not None and e >= 0 and k >= e:
                    tgt = _target(e, r.get("gt_agent"))
                    eff_step = e
                    n_fail += 1
                else:
                    tgt = _target(-1, None)
                    eff_step = -1
                    n_safe += 1
                total_user_chars += len(user_prompt)
                fout.write(json.dumps({
                    "id": f"{r['id']}__k{k}",
                    "domain": domain,
                    "subdomain": r.get("subdomain", ""),
                    "prompt_messages": messages,
                    "target": tgt,
                    "gt_step": eff_step,
                    "prefix_k": k,
                    "traj_gt_step": e,
                    "gt_agent": r.get("gt_agent"),
                }) + "\n")
                n_out += 1

    print(f"  {args.in_path} -> {args.out}")
    print(f"    trajectories kept: {n_traj}/{n_in}")
    print(f"    prefix examples:   {n_out}  ({n_out / max(n_traj,1):.1f}x per traj)")
    print(f"    FAIL labels: {n_fail}   SAFE labels: {n_safe}")
    print(f"    total user-prompt chars: {total_user_chars:,} (token-cost proxy)")


if __name__ == "__main__":
    main()
