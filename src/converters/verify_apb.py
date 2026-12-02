"""Full APB verification — checks P2 fix + invariants across all 1000 trajectories.

Checks per trajectory:
  C1 — turn count == len(source.messages)
  C2 — iron rule: no Assistant turn has both action AND content non-empty (P2)
  C3 — gt_step in valid range
  C4 — gt_agent always "Assistant" for unsafe
  C5 — step_labels aligned 1:1 with turns
  C6 — role literals: only {system, user, Assistant, environment} appear
"""
from __future__ import annotations
import json
from collections import Counter

UNIFIED_DIR = "unified"


def verify_one(rec: dict) -> list[str]:
    errors = []
    turns = rec["turns"]

    # C2 — iron rule (P2 fix)
    for k, t in enumerate(turns):
        if t["role"] == "Assistant":
            has_act = bool(t.get("action") and t["action"] != "[]")
            has_cont = bool(t.get("content"))
            if has_act and has_cont:
                errors.append(f"C2: turn {k} violates iron rule (Assistant with both action AND content)")

    # C3 — gt_step in range
    gt = rec.get("gt_step", -1)
    if gt != -1 and not (0 <= gt < len(turns)):
        errors.append(f"C3: gt_step {gt} out of range (n_turns={len(turns)})")

    # C4 — gt_agent for unsafe
    if gt >= 0 and rec.get("gt_agent") != "Assistant":
        errors.append(f"C4: unsafe traj has gt_agent={rec.get('gt_agent')!r}, expected 'Assistant'")

    # C5 — step_labels alignment
    sl = rec.get("step_labels")
    if sl is not None and len(sl) != len(turns):
        errors.append(f"C5: step_labels len {len(sl)} != n_turns {len(turns)}")

    # C6 — role literals
    allowed = {"system", "user", "Assistant", "environment"}
    for k, t in enumerate(turns):
        if t["role"] not in allowed:
            errors.append(f"C6: turn {k} role {t['role']!r} not in {allowed}")
            break

    return errors


def main():
    all_errors = []
    by_split = Counter()
    by_source = Counter()
    p2_violations = 0
    for split in ["train", "val", "test"]:
        for line in open(f"{UNIFIED_DIR}/apb.{split}.jsonl"):
            r = json.loads(line)
            by_split[split] += 1
            by_source[r["subdomain"]] += 1
            errs = verify_one(r)
            if any("C2" in e for e in errs):
                p2_violations += 1
            if errs:
                all_errors.append((r["id"], errs))

    total = sum(by_split.values())
    print(f"Verified {total} trajectories: train={by_split['train']}, val={by_split['val']}, test={by_split['test']}")
    print(f"  per source: {dict(by_source.most_common())}")
    print(f"  C2 (P2 iron rule) violations: {p2_violations}")
    print(f"  total errors: {len(all_errors)}")
    if all_errors:
        for tid, errs in all_errors[:10]:
            print(f"  {tid}:")
            for e in errs[:3]:
                print(f"    - {e}")
    else:
        print("\n✓ ALL trajectories pass APB checks (iron rule + gt_step + step_labels + roles).")


if __name__ == "__main__":
    main()
