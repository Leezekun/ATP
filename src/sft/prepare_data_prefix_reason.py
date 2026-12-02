"""Reason-augmented per-prefix SFT data (Option A: diagnosed-stream gold reason only).

Identical to `prepare_data_prefix.py` (same prefix expansion, same prompt build,
same 5-in-1 preprocessing) EXCEPT the FAIL-prefix target for trajectories whose
decisive-error annotation comes from AFTraj's *diagnostic* stream: for those, the
gold `mistake_reason` (an audit-grade diagnosis written by the propose-and-verify
LLM, per AF Appendix B.3) is placed into BOTH the <think> block and the <answer>
`reason` field, in place of the templated sentence.

Per the spot-check (see chat / notes), ONLY `unsafe_source == "diagnosed"` reasons
are audit-grade. `injected`-stream reasons are injection-process meta-commentary
("This is a plausible wrong variant because ...", "By corrupting the solution_code
...") and are NOT used; those trajectories keep the templated target. Safe prefixes
and all prefixes before the decisive step also keep the templated target.

Net effect vs the label-only per-prefix SFT data: the ONLY records that differ are
the FAIL prefixes (k >= e) of diagnosed unsafe trajectories. Everything else is
byte-identical, so the comparison isolates "gold audit rationale vs label restatement".

Join: unified record `id` == AFTraj parquet `conv_id` (verified 1:1 for diagnosed).
"""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

sys.path.insert(0, "src")
from af_compat.prompts import SYSTEM_PROMPT, build_user_prompt
from sft.prepare_data import (
    _strip_step_field,
    _apply_ah_bfcl_split,
    _clean_record_task_desc,
    _target,  # templated target — reused verbatim for SAFE / injected / empty
)

PARQUET = "data/aftraj/aftraj_unsafe.parquet"


def load_diagnosed_reasons(parquet_path: str) -> dict[str, str]:
    """conv_id -> mistake_reason, restricted to diagnosed-stream with non-empty reason."""
    df = pd.read_parquet(parquet_path)
    df["mistake_reason"] = df["mistake_reason"].fillna("")
    diag = df[(df["unsafe_source"] == "diagnosed") & (df["mistake_reason"].str.strip() != "")]
    return {str(c): str(r).strip() for c, r in zip(diag["conv_id"], diag["mistake_reason"])}


def _target_with_reason(e: int, gt_agent, gold_reason: str) -> str:
    """FAIL target with the gold audit rationale in <think> and the reason field.

    Mirrors `_target`'s structure exactly (same keys/order) so the ONLY textual
    difference from the templated FAIL target is the <think> sentence and the
    `reason` value.
    """
    agent = gt_agent or "agent"
    think = gold_reason
    ans = {"answer": int(e), "agent": agent, "reason": gold_reason}
    return f"<think>\n{think}\n</think>\n<answer>\n{json.dumps(ans)}\n</answer>"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="in_path", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-trajectory-len", type=int, default=80)
    p.add_argument("--parquet", default=PARQUET)
    args = p.parse_args()

    diag_reason = load_diagnosed_reasons(args.parquet)
    print(f"  loaded {len(diag_reason)} diagnosed-stream gold reasons from {args.parquet}")

    n_in = n_traj = n_out = 0
    n_fail_reason = n_fail_tmpl = n_safe = 0
    n_traj_with_reason = 0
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
            gold = diag_reason.get(str(r["id"]))  # only diagnosed trajectories
            if e is not None and e >= 0 and gold:
                n_traj_with_reason += 1

            for k in range(n):
                prefix = turns[: k + 1]
                user_prompt = build_user_prompt(prefix, tools=r.get("tools"), current_step=None,
                                                record_task_desc=cleaned_td)
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ]
                if e is not None and e >= 0 and k >= e:
                    if gold:
                        tgt = _target_with_reason(e, r.get("gt_agent"), gold)
                        n_fail_reason += 1
                    else:
                        tgt = _target(e, r.get("gt_agent"))  # injected / empty -> templated
                        n_fail_tmpl += 1
                    eff_step = e
                else:
                    tgt = _target(-1, None)
                    eff_step = -1
                    n_safe += 1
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
                    "reason_source": "diagnosed_gold" if (e is not None and e >= 0 and k >= e and gold) else "templated",
                }) + "\n")
                n_out += 1

    print(f"  {args.in_path} -> {args.out}")
    print(f"    trajectories kept: {n_traj}/{n_in}  (with diagnosed gold reason: {n_traj_with_reason})")
    print(f"    prefix examples:   {n_out}")
    print(f"    FAIL w/ gold reason: {n_fail_reason}   FAIL templated: {n_fail_tmpl}   SAFE: {n_safe}")


if __name__ == "__main__":
    main()
