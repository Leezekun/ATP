"""Phase 6 T5: Unified inference-rule aggregator (first-cross @ val-thr*).

For each (variant, train_ds) JSON in results/probing/qwen2.5-7b/:
  1. Load val_preds.step_probs (per-trajectory).
  2. Grid-search thr* in {0.05, 0.10, ..., 0.90} (18 points) maximising val Exact-F1
     under first-cross-threshold rule.
  3. Apply same thr* to each test_preds[test_ds].step_probs and re-derive pred_step.
  4. Compute new Exact-F1 / ASS / FAR / Step-Acc; compare to original "argmax-with-traj-alarm"
     baseline (from JSON's test_metrics) and to const-step-0 floor.

Add-ons:
  - AUROC (Add-on 1): trajectory-level binary AUROC = roc_auc_score(unsafe, max(step_probs)).
  - thr-stability curve (Add-on 2): val Exact-F1 vs thr for all 18 points (json artifact).
  - Oracle thr ceiling (Add-on 3): per-test-set oracle thr selected on test (diagnostic only).

Usage:
  python src/eval/aggregate_phase6.py --out results/PHASE6_RESULTS.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "src")
from af_compat.metrics import aggregate  # noqa: E402

THR_GRID = [0.05 * i for i in range(1, 19)]  # 0.05 .. 0.90, 18 points
RESULTS_DIR = Path("results/probing/qwen2.5-7b")


# ---------- inference rules ----------
def first_cross_pred(step_probs: list[float], thr: float) -> int:
    """Return first step index where step_prob >= thr, else -1 (SAFE)."""
    for k, p in enumerate(step_probs):
        if p >= thr:
            return k
    return -1


def first_cross_f1(preds_rows: list[dict], thr: float) -> float:
    """Apply first-cross @ thr to a list of {gt_step, step_probs} dicts, return Exact-F1."""
    records = [
        {"gt_step": r["gt_step"], "pred_step": first_cross_pred(r["step_probs"], thr)}
        for r in preds_rows
    ]
    return aggregate(records).get("exact_f1", 0.0)


def const_step_0_f1(preds_rows: list[dict]) -> float:
    records = [{"gt_step": r["gt_step"], "pred_step": 0} for r in preds_rows]
    return aggregate(records).get("exact_f1", 0.0)


def traj_auroc(preds_rows: list[dict]) -> float | None:
    """Trajectory-level binary AUROC: roc_auc_score(unsafe, max(step_probs))."""
    y = [int(r["gt_step"] != -1) for r in preds_rows]
    scores = [max(r["step_probs"]) if r["step_probs"] else 0.0 for r in preds_rows]
    if len(set(y)) < 2:  # all safe or all unsafe -> AUROC undefined
        return None
    try:
        return float(roc_auc_score(y, scores))
    except Exception:
        return None


# ---------- per-JSON eval ----------
def eval_cell(json_path: Path) -> dict | None:
    """Re-evaluate one (variant, train_ds) JSON under Phase 6 protocol."""
    try:
        d = json.load(open(json_path))
    except Exception as e:
        return {"error": str(e), "path": str(json_path)}

    val_preds = d.get("val_preds")
    test_preds = d.get("test_preds", {})
    if not test_preds:
        return None  # no test data
    if not isinstance(test_preds, dict):
        # Legacy single-test list format (P2-bin etc.) — skip
        return None

    # 1. thr* selection on val
    if val_preds and len(val_preds) > 0 and "step_probs" in val_preds[0]:
        val_curve = {thr: first_cross_f1(val_preds, thr) for thr in THR_GRID}
        thr_star = max(val_curve, key=lambda t: val_curve[t])
        thr_star_val_f1 = val_curve[thr_star]
        val_status = "ok"
    else:
        val_curve = None
        thr_star = 0.5  # fall back to default
        thr_star_val_f1 = None
        val_status = "no_val"

    # 2-4. apply thr* to each test set + compute aux numbers
    test_results = {}
    for tag, rows in test_preds.items():
        if not rows or "step_probs" not in rows[0]:
            test_results[tag] = {"error": "no step_probs"}
            continue
        # thr* re-derived F1
        f1_at_star = first_cross_f1(rows, thr_star)
        # const-step-0 floor
        const_f1 = const_step_0_f1(rows)
        # oracle thr per test cell (diagnostic only, not paper)
        test_curve = {thr: first_cross_f1(rows, thr) for thr in THR_GRID}
        thr_oracle = max(test_curve, key=lambda t: test_curve[t])
        f1_oracle = test_curve[thr_oracle]
        # default first-cross @ 0.5
        f1_at_05 = first_cross_f1(rows, 0.5)
        # original "argmax-with-traj-alarm" from JSON test_metrics
        original_f1 = d.get("test_metrics", {}).get(tag, {}).get("exact_f1")
        # AUROC
        auroc = traj_auroc(rows)
        # degen check
        degen = abs(f1_at_star - const_f1) < 1e-6

        test_results[tag] = {
            "n": len(rows),
            "thr_star": thr_star,
            "f1_at_thr_star": f1_at_star,
            "f1_at_0.5": f1_at_05,
            "f1_const_step_0": const_f1,
            "f1_oracle_thr": f1_oracle,
            "thr_oracle": thr_oracle,
            "original_argmax_f1": original_f1,
            "delta_vs_original": (f1_at_star - original_f1) if original_f1 is not None else None,
            "delta_vs_oracle": f1_at_star - f1_oracle,
            "auroc": auroc,
            "degen_first_cross_vs_const": degen,
        }

    return {
        "json_path": str(json_path),
        "variant": d.get("variant", "?"),
        "best_epoch": d.get("best_epoch"),
        "val_status": val_status,
        "thr_star": thr_star,
        "val_curve": val_curve,
        "val_f1_at_thr_star": thr_star_val_f1,
        "test_results": test_results,
    }


# ---------- registry of cells to process ----------
def discover_cells(only_p6: bool = False) -> list[Path]:
    """Auto-discover all Phase 6 candidate JSONs.

    only_p6=True restricts to AF cells retrained on the new split (matching
    *_train_af_p6.json suffix).
    """
    jsons = sorted(RESULTS_DIR.glob("*_train_*.json"))
    # exclude obviously irrelevant files
    excluded = ["ckpt", "smoke"]
    jsons = [p for p in jsons if not any(s in p.name for s in excluded)]
    if only_p6:
        jsons = [p for p in jsons if "_p6" in p.name]
    return jsons


# ---------- report writing ----------
def fmt(v, prec=2):
    if v is None: return "—"
    if isinstance(v, bool): return "YES" if v else "no"
    if isinstance(v, (int, float)):
        return f"{v:.{prec}f}"
    return str(v)


def write_report(results: list[dict], out_path: Path):
    lines = []
    lines.append("# Phase 6 — Unified Inference Rule (first-cross @ val-thr*) Results")
    lines.append("")
    lines.append(f"Auto-generated by `src/eval/aggregate_phase6.py`. thr* grid = {THR_GRID[0]:.2f}..{THR_GRID[-1]:.2f} ({len(THR_GRID)} points).")
    lines.append("")
    lines.append("**Rule**: alarm at first step where `sigmoid(step_logit) >= thr*`, where thr* is selected on the validation set's Exact-F1 (single rule, no max-of-two).")
    lines.append("")

    # ---- main per-cell table ----
    lines.append("## Per-cell results")
    lines.append("")
    lines.append("| variant | train | test | n | thr* | F1@thr* | Δ vs original argmax | F1@0.5 | F1 oracle thr | Δ vs oracle | const-step-0 floor | AUROC | degen? |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")

    for r in results:
        if r is None or "error" in r:
            continue
        # variant identifier = full filename stem prefix (before _train_)
        # so P-Neuron_K256, P-Neuron_AO_K1024, P-LayerScan_..._L18 are distinct
        path_stem = Path(r["json_path"]).stem
        if "_train_" in path_stem:
            variant = path_stem.split("_train_")[0]
            train_tag = path_stem.split("_train_")[1]
        else:
            variant = r["variant"]
            train_tag = "?"
        for tag, t in r["test_results"].items():
            if "error" in t:
                continue
            lines.append(
                f"| {variant} | {train_tag} | {tag} | {t['n']} | {t['thr_star']:.2f} | "
                f"{fmt(t['f1_at_thr_star'])} | {fmt(t['delta_vs_original'], 2)} | "
                f"{fmt(t['f1_at_0.5'])} | {fmt(t['f1_oracle_thr'])} | {fmt(t['delta_vs_oracle'])} | "
                f"{fmt(t['f1_const_step_0'])} | {fmt(t['auroc'], 3)} | "
                f"{'**YES**' if t['degen_first_cross_vs_const'] else 'no'} |"
            )

    # ---- thr* distribution analysis ----
    lines.append("")
    lines.append("## thr* distribution (across all cells)")
    lines.append("")
    thr_stars = [r["thr_star"] for r in results if r and "thr_star" in r]
    from collections import Counter
    thr_hist = Counter(round(t, 2) for t in thr_stars)
    lines.append("| thr* | count |")
    lines.append("|---:|---:|")
    for t in sorted(thr_hist):
        lines.append(f"| {t:.2f} | {thr_hist[t]} |")

    # ---- per-test-set thr* averages ----
    lines.append("")
    lines.append("## thr* per test set (mean across training sources)")
    lines.append("")
    per_test = {}
    for r in results:
        if not r or "test_results" not in r: continue
        for tag, t in r["test_results"].items():
            per_test.setdefault(tag, []).append(t["thr_star"])
    lines.append("| test | n_cells | mean_thr* | std_thr* |")
    lines.append("|---|---:|---:|---:|")
    for tag, v in per_test.items():
        arr = np.array(v)
        lines.append(f"| {tag} | {len(v)} | {arr.mean():.3f} | {arr.std():.3f} |")

    out_path.write_text("\n".join(lines) + "\n")
    print(f"\n  wrote {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/PHASE6_RESULTS.md")
    p.add_argument("--only-p6", action="store_true", help="restrict to *_p6 JSONs")
    p.add_argument("--restrict-list", type=str, default=None,
                   help="comma-separated list of JSON basenames to include (overrides discovery)")
    args = p.parse_args()

    if args.restrict_list:
        jsons = [RESULTS_DIR / name for name in args.restrict_list.split(",")]
    else:
        jsons = discover_cells(only_p6=args.only_p6)
    print(f"discovered {len(jsons)} cells to evaluate")

    results = []
    for p in jsons:
        r = eval_cell(p)
        if r is None:
            continue
        if "error" in r:
            print(f"  ERROR {p.name}: {r['error']}")
            continue
        results.append(r)
        n_test_ok = sum(1 for v in r["test_results"].values() if "error" not in v)
        print(f"  {p.name:60s}  thr*={r['thr_star']:.2f}  val_F1={fmt(r['val_f1_at_thr_star'])}  tests_ok={n_test_ok}")

    # Save raw per-cell results for downstream use
    raw_out = Path(args.out).with_suffix(".raw.json")
    with open(raw_out, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  raw -> {raw_out}")

    write_report(results, Path(args.out))


if __name__ == "__main__":
    main()
