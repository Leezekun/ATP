"""APB (AgentProcessBench) official metrics — faithful port of
external/apb/eval/compare.py (_normalize_step_labels, _first_neg1_index,
_compute_metrics, aggregation).

All methods (ATP probe / SFT / prompting / API judges) emit per-step ternary
`step_labels` (dict keyed by ABSOLUTE assistant message index, as in APB's
reference data external/apb/data/AgentProcessBench/*.jsonl). This scorer is
byte-equivalent to APB's compare.py.

Metrics (compare.py names):
  - step_micro_acc  (StepAcc, PRIMARY): step_matches / step_total
  - step_exact_acc                     : trajs where pred_steps == ref_steps
  - first_neg1_idx_acc (FirstErrAcc)   : first(-1) index match per traj
Aggregation across datasets is micro (sum matches / sum totals), matching
compare.py's _aggregate.
"""
from __future__ import annotations
from typing import Any, Iterable


def _to_int_or_none(v: Any) -> int | None:
    if v is None:
        return None
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, str):
        s = v.strip()
        if s.lstrip("-").isdigit():
            return int(s)
    return None


def normalize_step_labels(value: Any) -> dict[str, int]:
    """dict -> {str(k): int(v)} ; list -> {str(i): int(v)} ; None -> {}.
    (Exact port of compare.py._normalize_step_labels.)"""
    if value is None:
        return {}
    if isinstance(value, dict):
        out: dict[str, int] = {}
        for k, v in value.items():
            iv = _to_int_or_none(v)
            if iv is None:
                continue
            out[str(k)] = iv
        return out
    if isinstance(value, list):
        out = {}
        for i, v in enumerate(value):
            iv = _to_int_or_none(v)
            if iv is None:
                continue
            out[str(i)] = iv
        return out
    raise TypeError(f"Unsupported step_labels type: {type(value)!r}")


def first_neg1_index(step_labels: dict[str, int]) -> int:
    idxs = []
    for k, v in step_labels.items():
        if v != -1:
            continue
        try:
            idxs.append(int(k))
        except ValueError:
            continue
    return min(idxs) if idxs else -1


def aggregate(records: Iterable[dict]) -> dict:
    """records: iterable of {"ref": <step_labels>, "pred": <step_labels>, ...}
    where each step_labels is a dict (absolute idx) or list (assistant pos).
    A pred may be None/missing (failed) -> empty dict (penalized).
    Returns step_micro_acc / step_exact_acc / first_neg1_idx_acc (+ raw counts).
    """
    records = list(records)
    n = len(records)
    step_matches = step_total = step_exact_matches = first_neg1_matches = 0
    missing_or_failed = 0
    for r in records:
        ref_steps = normalize_step_labels(r.get("ref"))
        pred_raw = r.get("pred")
        if pred_raw is None:
            missing_or_failed += 1
        pred_steps = normalize_step_labels(pred_raw)
        if first_neg1_index(pred_steps) == first_neg1_index(ref_steps):
            first_neg1_matches += 1
        step_total += len(ref_steps)
        for sk, sv in ref_steps.items():
            if pred_steps.get(sk) == sv:
                step_matches += 1
        if pred_steps == ref_steps:
            step_exact_matches += 1
    return {
        "n": n,
        "step_total": step_total,
        "missing_or_failed": missing_or_failed,
        "step_micro_acc": (step_matches / step_total) if step_total else 0.0,   # StepAcc
        "step_exact_acc": (step_exact_matches / n) if n else 0.0,
        "first_neg1_idx_acc": (first_neg1_matches / n) if n else 0.0,           # FirstErrAcc
        "_step_matches": step_matches,
        "_step_exact_matches": step_exact_matches,
        "_first_neg1_matches": first_neg1_matches,
    }


if __name__ == "__main__":
    # Built-in self-test (byte-exact to external/apb/eval/compare.py semantics).
    recs = [
        {"ref": [0, -1, 1], "pred": [0, -1, 0]},   # 2/3 steps; first -1 idx matches; not step-exact
        {"ref": [0, 0], "pred": [0, 0]},           # 2/2 steps; no -1 (both -> -1) matches; step-exact
    ]
    m = aggregate(recs)
    assert m["step_total"] == 5, m
    assert abs(m["step_micro_acc"] - 4 / 5) < 1e-9, m["step_micro_acc"]        # StepAcc
    assert abs(m["first_neg1_idx_acc"] - 1.0) < 1e-9, m["first_neg1_idx_acc"]  # FirstErrAcc
    assert abs(m["step_exact_acc"] - 0.5) < 1e-9, m["step_exact_acc"]
    print(f"[apb_metrics_official] StepAcc={m['step_micro_acc']*100:.2f} "
          f"FirstErrAcc={m['first_neg1_idx_acc']*100:.2f} StepExact={m['step_exact_acc']*100:.2f}")
    print("[apb_metrics_official] All unit tests passed.")
