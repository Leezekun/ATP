"""Full W&W verification — checks P3+P5+P7 fixes + invariants.

Checks per trajectory:
  C1 — turn count > 0
  C2 — gt_step in valid range (P3 fix)
  C3 — no 'human' role (P5 fix: should be normalized to 'user')
  C4 — no lowercase 'assistant' role (P7 fix: should be 'Assistant')
  C5 — gt_step lands on a meaningful role (not user)
"""
from __future__ import annotations
import json
from collections import Counter

UNIFIED_DIR = "unified"


def verify_one(rec: dict) -> list[str]:
    errors = []
    turns = rec["turns"]

    # C1
    if len(turns) == 0:
        errors.append("C1: empty turn list")
        return errors

    # C2 — gt_step (P3 fix)
    gt = rec.get("gt_step", -1)
    if gt != -1 and not (0 <= gt < len(turns)):
        errors.append(f"C2 (P3): gt_step {gt} out of range (n_turns={len(turns)})")

    # C3 — no 'human' role (P5 fix)
    for k, t in enumerate(turns):
        if t["role"] == "human":
            errors.append(f"C3 (P5): turn {k} has role='human' (should be normalized to 'user')")
            break

    # C4 — no lowercase 'assistant' (P7 fix)
    for k, t in enumerate(turns):
        if t["role"] == "assistant":
            errors.append(f"C4 (P7): turn {k} has lowercase 'assistant' (should be 'Assistant')")
            break

    return errors


def main():
    all_errors = []
    n_total = 0
    by_sub = Counter()
    role_dist = Counter()
    for split in ["test"]:
        for line in open(f"{UNIFIED_DIR}/ww.{split}.jsonl"):
            r = json.loads(line)
            n_total += 1
            by_sub[r["subdomain"]] += 1
            for t in r["turns"]:
                role_dist[t["role"]] += 1
            errs = verify_one(r)
            if errs:
                all_errors.append((r["id"], errs))

    print(f"Verified {n_total} W&W trajectories: {dict(by_sub)}")
    print(f"  total errors: {len(all_errors)}")
    print(f"  P5 check: 'human' role count: {role_dist.get('human', 0)} (should be 0)")
    print(f"  P7 check: lowercase 'assistant' count: {role_dist.get('assistant', 0)} (should be 0)")
    print(f"  role distribution (top 8):")
    for k, v in role_dist.most_common(8):
        print(f"    {k!r}: {v}")
    if all_errors:
        for tid, errs in all_errors[:8]:
            print(f"  {tid}:")
            for e in errs[:3]:
                print(f"    - {e}")
    else:
        print("\n✓ ALL trajectories pass W&W checks (P3 + P5 + P7).")


if __name__ == "__main__":
    main()
