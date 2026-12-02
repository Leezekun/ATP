"""Aggregate all GT5/GT4 multi-seed results into paper-ready tables (markdown).

Loads each result JSON, computes mean(F1 over AH/AF/APB) and mean±std across seeds.
Output: results/paradigm/AGGREGATE.md
"""
from __future__ import annotations
import json
import os
import statistics as st
from pathlib import Path

BASE = Path("results/probing")


def load(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def metrics(rec: dict) -> dict:
    """Extract test_metrics from a single result file."""
    tm = rec.get("test_metrics", {})
    out = {}
    for tag in ["ah", "af", "apb", "ww"]:
        if tag in tm:
            out[tag] = {
                "f1": tm[tag].get("exact_f1", 0.0),
                "ass": tm[tag].get("ass_mean", 0.0),
                "far": tm[tag].get("far", 0.0),
                "step_acc": tm[tag].get("step_acc", 0.0),
            }
    return out


def fmt_mean_std(values: list[float]) -> str:
    if not values:
        return "—"
    if len(values) == 1:
        return f"{values[0]:.2f}"
    return f"{st.mean(values):.2f}±{st.stdev(values):.2f}"


def agg_seeds(variant: str, backbone: str, seeds: list[int]) -> dict:
    """For one variant × backbone, aggregate across seeds."""
    recs = []
    for s in seeds:
        # try both naming conventions
        candidates = [
            BASE / backbone / f"{variant}_train_joint_qn_seed{s}.json",
            BASE / backbone / f"{variant}_train_joint_g1_seed{s}.json",
        ]
        rec = None
        for p in candidates:
            r = load(p)
            if r is not None:
                rec = r
                break
        if rec is not None:
            recs.append(metrics(rec))
    if not recs:
        return {}
    out = {}
    for tag in ["ah", "af", "apb", "ww"]:
        f1s = [r[tag]["f1"] for r in recs if tag in r]
        ass_vals = [r[tag]["ass"] for r in recs if tag in r]
        out[tag] = {
            "f1_mean": st.mean(f1s) if f1s else 0.0,
            "f1_std": st.stdev(f1s) if len(f1s) > 1 else 0.0,
            "ass_mean": st.mean(ass_vals) if ass_vals else 0.0,
            "n_seeds": len(f1s),
        }
    # mean3 = mean over ah/af/apb only (paradigm-1 sparse cells)
    mean3_per_seed = []
    for r in recs:
        vals = [r[t]["f1"] for t in ["ah", "af", "apb"] if t in r]
        if len(vals) == 3:
            mean3_per_seed.append(st.mean(vals))
    if mean3_per_seed:
        out["_mean3"] = {
            "values": mean3_per_seed,
            "mean": st.mean(mean3_per_seed),
            "std": st.stdev(mean3_per_seed) if len(mean3_per_seed) > 1 else 0.0,
            "n_seeds": len(mean3_per_seed),
        }
    return out


def print_table(title: str, rows: list[tuple], lines: list):
    lines.append(f"\n### {title}\n")
    lines.append("| Cell | seeds | AH F1 | AF F1 | APB F1 | WW F1 | mean(3) |")
    lines.append("|---|---|---|---|---|---|---|")
    for row in rows:
        cell_name, agg = row
        if not agg:
            lines.append(f"| {cell_name} | — | — | — | — | — | — |")
            continue
        ah = agg.get("ah", {})
        af = agg.get("af", {})
        apb = agg.get("apb", {})
        ww = agg.get("ww", {})
        m3 = agg.get("_mean3", {})
        n = ah.get("n_seeds", 0)
        def f(d):
            if not d:
                return "—"
            if d.get("n_seeds", 0) > 1:
                return f"{d['f1_mean']:.2f}±{d['f1_std']:.2f}"
            return f"{d['f1_mean']:.2f}"
        def fm3(d):
            if not d:
                return "—"
            if d.get("n_seeds", 0) > 1:
                return f"**{d['mean']:.2f}±{d['std']:.2f}**"
            return f"**{d['mean']:.2f}**"
        lines.append(f"| {cell_name} | {n} | {f(ah)} | {f(af)} | {f(apb)} | {f(ww)} | {fm3(m3)} |")


def main():
    lines = ["# AGGREGATE  — Multi-seed Probe Results (paper-ready tables)\n",
             f"_All means ± stdev computed across the listed seeds. mean(3) = mean over AH/AF/APB._\n"]

    # ============================== GT5 L1: P-TxHead-L4-causal seeds ==============================
    lines.append("\n## GT5 L1 — Method-level multi-seed (4-seed, Qwen2.5-7B-native, P-TxHead-L4-causal)\n")
    rows = [
        ("P-TxHead-L4-causal", agg_seeds("P-TxHead-L4-causal", "qwen2.5-7b", [0, 1, 2, 3])),
        ("PerHead-A", agg_seeds("PerHead-A", "qwen2.5-7b", [1, 2, 3])),
    ]
    print_table("Headline methods × seeds", rows, lines)

    # ============================== GT5 L2: layer-source × seeds ==============================
    lines.append("\n## GT5 L2 — Architecture × layer-source ablation (Qwen2.5-7B-native, P-TxHead family)\n")
    rows = []
    for variant_name, variant_file in [
        ("P-TxHead-L4 (last-4, baseline)", "P-TxHead-L4-last4"),
        ("P-TxHead-L4 (mid-4)", "P-TxHead-L4-mid4"),
        ("P-TxHead-L4 (last-1)", "P-TxHead-L4-last1"),
        ("P-TxHead-L3 (3-layer transformer)", "P-TxHead-L3"),
    ]:
        rows.append((variant_name, agg_seeds(variant_file, "qwen2.5-7b", [1, 2, 3])))
    print_table("Layer-source × architecture × seeds", rows, lines)

    # ============================== GT5 L3: g1 qwen3-8b × seeds ==============================
    lines.append("\n## GT5 L3 — Backbone scale (Qwen3-8B, P-TxHead-L4, multi-seed)\n")
    rows = [
        ("P-TxHead-L4 (Qwen3-8B)", agg_seeds("P-TxHead-L4", "qwen3-8b", [1, 2, 3])),
    ]
    print_table("Qwen3-8B P-TxHead-L4 × seeds", rows, lines)

    # ============================== GT4: PerHead-A × 3 backbones (single seed) ==============================
    lines.append("\n## GT4 — PerHead-A across 3 new backbones (single-seed)\n")
    lines.append("| Backbone | AH F1 | AF F1 | APB F1 | WW F1 | mean(3) |")
    lines.append("|---|---|---|---|---|---|")
    for bb in ["qwen3-8b", "llama32-3b", "gemma3-4b"]:
        rec = load(BASE / bb / "PerHead-A_train_joint_g1.json")
        if rec is None:
            lines.append(f"| {bb} | — | — | — | — | — |")
            continue
        m = metrics(rec)
        ah = m["ah"]["f1"]
        af = m["af"]["f1"]
        apb = m["apb"]["f1"]
        ww = m["ww"]["f1"]
        mean3 = (ah + af + apb) / 3
        lines.append(f"| {bb} | {ah:.2f} | {af:.2f} | {apb:.2f} | {ww:.2f} | **{mean3:.2f}** |")

    out_path = Path("results/paradigm/AGGREGATE.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))
    print(f"wrote {out_path}")
    print("=" * 60)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
