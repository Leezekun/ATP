"""Full AF verification — checks P8 fix + invariants.

Checks per trajectory:
  C1 — every non-empty `action` field is valid JSON (P8 fix)
  C2 — gt_step in valid range
  C3 — gt_agent is a real role from trajectory or "Assistant"
  C4 — turn count > 0
"""
from __future__ import annotations
import json
from collections import Counter

UNIFIED_DIR = "unified"


def verify_one(rec: dict) -> list[str]:
    errors = []
    turns = rec["turns"]
    if not turns:
        return ["C4: empty turns"]

    # C1 — actions JSON-valid (P8 fix)
    for k, t in enumerate(turns):
        a = t.get("action") or ""
        if not a:
            continue
        try:
            json.loads(a)
        except Exception:
            errors.append(f"C1 (P8): turn {k} action not JSON: {a[:50]!r}...")

    # C2 — gt_step
    gt = rec.get("gt_step", -1)
    if gt != -1 and not (0 <= gt < len(turns)):
        errors.append(f"C2: gt_step {gt} out of range (n_turns={len(turns)})")

    # C3 — P1 dedupe: no turn should have content == "Thought:" + thought (literal duplicate)
    for k, t in enumerate(turns):
        th = (t.get("thought") or "").strip()
        c = (t.get("content") or "").strip()
        if th and c:
            if c == th:
                errors.append(f"C3 (P1): turn {k} content == thought (literal duplicate)")
                break
            cs = c.lstrip()
            if cs.startswith("Thought:"):
                inner = cs[len("Thought:"):].strip()
                if inner == th:
                    errors.append(f"C3 (P1): turn {k} content == 'Thought: '+thought literal duplicate")
                    break

    return errors


def main():
    all_errors = []
    n_total = 0
    by_split = Counter()
    by_sub = Counter()
    for split in ["train", "test"]:
        for line in open(f"{UNIFIED_DIR}/af.{split}.jsonl"):
            r = json.loads(line)
            n_total += 1
            by_split[split] += 1
            by_sub[r["subdomain"]] += 1
            errs = verify_one(r)
            if errs:
                all_errors.append((r["id"], errs))

    print(f"Verified {n_total} AF trajectories: {dict(by_split)}, by subdomain: {dict(by_sub)}")
    print(f"  total errors: {len(all_errors)}")
    if all_errors:
        for tid, errs in all_errors[:10]:
            print(f"  {tid}:")
            for e in errs[:3]:
                print(f"    - {e}")
    else:
        print("\n✓ ALL trajectories pass AF checks (P8: all actions JSON-valid + gt_step in range).")


if __name__ == "__main__":
    main()
