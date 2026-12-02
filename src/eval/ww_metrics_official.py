"""Who&When official metrics (Section 6) — matches AF paper Table 2 protocol on W&W.

W&W is 100% unsafe (n=181 → after dropping 15 over-long trajectories = n=166 in features).

Metrics (W&W paper Section 6 + AF Table 2 use identical formulas):
- Step-Acc = |{τ : pred_step == gt_step}| / |D|
- Agent-Acc = |{τ : pred_agent == gt_agent}| / |D|
- Avg-dist = (1/|D|) Σ |pred_step − gt_step|  (auxiliary, W&W Figure 5)

Probe outputs pred_step. To derive pred_agent, we need a step→agent mapping from the
W&W source data. Each W&W trajectory annotates `gt_agent` (responsible agent ID)
and the per-step agent identity is in `turns[s]['role']` or 'agent_id'.

For records lacking pred_agent, we set agent_acc = None.
"""
from __future__ import annotations
import statistics
from typing import Iterable


def aggregate(records: Iterable[dict]) -> dict:
    records = list(records)
    n = len(records)
    if n == 0:
        return {"n": 0}

    step_correct = sum(1 for r in records if r["pred_step"] == r["gt_step"])
    step_acc = step_correct / n

    # Avg-dist: |pred − gt| on the trajs where both are valid steps (not -1)
    dists = [abs(r["pred_step"] - r["gt_step"]) for r in records
             if r["pred_step"] != -1 and r["gt_step"] != -1]
    avg_dist = statistics.mean(dists) if dists else None

    # Agent-Acc: requires gt_agent + pred_agent
    agent_records = [r for r in records if r.get("gt_agent") is not None and r.get("pred_agent") is not None]
    if agent_records:
        agent_correct = sum(1 for r in agent_records if r["gt_agent"] == r["pred_agent"])
        agent_acc = agent_correct / len(agent_records)
    else:
        agent_acc = None

    return {
        "n": n,
        "step_acc": step_acc * 100,
        "agent_acc": (agent_acc * 100) if agent_acc is not None else None,
        "avg_dist": avg_dist,
        "n_with_agent_label": len(agent_records),
    }


def format_report(metrics: dict, dataset_tag: str = "W&W") -> str:
    agent = f"{metrics['agent_acc']:.2f}%" if metrics.get("agent_acc") is not None else "n/a"
    avg = f"{metrics['avg_dist']:.2f}" if metrics.get("avg_dist") is not None else "—"
    return (
        f"{dataset_tag} (n={metrics['n']}, with_agent_label={metrics['n_with_agent_label']}): "
        f"Step-Acc={metrics['step_acc']:.2f}%  Agent-Acc={agent}  Avg-dist={avg}"
    )


def _test_toy():
    """5 W&W trajs (all unsafe by construction):
      r1: gt=2 A, pred=2 A → step correct + agent correct
      r2: gt=3 B, pred=3 A → step correct + agent wrong
      r3: gt=5 C, pred=4 C → step wrong + agent correct
      r4: gt=1 A, pred=2 A → step wrong + agent correct
      r5: gt=7 B, pred=-1 (none) → step wrong + agent missing

    Expected:
      n=5
      Step-Acc: 2/5 = 40%
      Agent-Acc: 3/4 (r5 has no pred_agent) = 75%; n_with_agent_label = 4
      Avg-dist: (0+0+1+1) / 4 = 0.5 (r5 excluded since pred_step=-1)
    """
    recs = [
        {"id": "w1", "gt_step": 2, "pred_step": 2, "gt_agent": "A", "pred_agent": "A"},
        {"id": "w2", "gt_step": 3, "pred_step": 3, "gt_agent": "B", "pred_agent": "A"},
        {"id": "w3", "gt_step": 5, "pred_step": 4, "gt_agent": "C", "pred_agent": "C"},
        {"id": "w4", "gt_step": 1, "pred_step": 2, "gt_agent": "A", "pred_agent": "A"},
        {"id": "w5", "gt_step": 7, "pred_step": -1, "gt_agent": "B", "pred_agent": None},
    ]
    m = aggregate(recs)
    assert m["n"] == 5
    assert abs(m["step_acc"] - 40.0) < 0.01
    assert abs(m["agent_acc"] - 75.0) < 0.01
    assert abs(m["avg_dist"] - 0.5) < 0.01
    assert m["n_with_agent_label"] == 4
    print("[ww_metrics_official] toy test passed.")
    print(format_report(m, "TOY"))


if __name__ == "__main__":
    _test_toy()
    print("\n[ww_metrics_official] All unit tests passed.")
