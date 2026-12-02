"""ww_table.py — assemble the cross-framework transfer table for Who&When.

Every auditor in the table uses zero W&W supervision, and all are scored on the same
166 trajectories (the released 181 minus those exceeding the 80-step serialization budget).
The metric is exact localization, with detection recall reported as a diagnostic only,
since W&W is all-unsafe and an auditor that always alarms attains it trivially.

Inputs
  chance floor   computed here from the per-trajectory step counts
  Base           results/baselines/prompt_{bb}_ww.jsonl        (same-backbone prompting)
  frontier       results/baselines/api_judge_{model}_ww.jsonl
  SFT            results/ww_sft_zeroshot/{bb}.jsonl            (AF-trained trajectory-level LoRA)
  ATP            results/ww_transfer_{bb}.json                 (scripts/ww_transfer.py)

Raw prediction jsonl for the prompted and frontier auditors is not bundled, so those rows
fall back to the cached cells in results/ww_table.json when the jsonl is absent.

out: results/ww_table.json + a LaTeX tabular body on stdout
"""
from __future__ import annotations
import json, os
import numpy as np

BBS = ["llama3.2-3b", "qwen2.5-7b", "qwen3-8b"]
ALT = {"llama3.2-3b": "llama32-3b", "qwen2.5-7b": "qwen25-7b", "qwen3-8b": "qwen3-8b"}
NAME = {"llama3.2-3b": "Llama3.2-3B", "qwen2.5-7b": "Qwen2.5-7B", "qwen3-8b": "Qwen3-8B"}
FRONTIER = [("gpt-5.4", "GPT-5.4"), ("deepseek-v4-pro", "DeepSeek-V4-Pro")]
CACHE = "results/ww_table.json"


def eval_ids():
    z = np.load("features/qwen3-8b_sel/ww.test.npz", allow_pickle=True)
    return {(m if isinstance(m, dict) else json.loads(m))["id"] for m in z["metas"]}


def metrics(path, ids):
    rows = [json.loads(l) for l in open(path)]
    rows = [r for r in rows if r["id"] in ids and "error" not in r]
    n = len(rows)
    det = sum(1 for r in rows if r.get("pred_failure"))
    ex = sum(1 for r in rows if r.get("pred_failure") and r.get("pred_step") == r.get("gt_step"))
    return {"exact_loc": round(100 * ex / n, 1), "det_recall": round(100 * det / n, 1), "n": n}


def chance_floor(ids):
    """Uniform random step choice, averaged over the per-trajectory step count."""
    z = np.load("features/qwen3-8b_sel/ww.test.npz", allow_pickle=True)
    ms = [(m if isinstance(m, dict) else json.loads(m)) for m in z["metas"]]
    ns = [int(z["step_mask"][i].sum()) for i, m in enumerate(ms) if m["id"] in ids]
    return round(100 * float(np.mean([1.0 / n for n in ns])), 1)


def main():
    cached = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    have_features = os.path.exists("features/qwen3-8b_sel/ww.test.npz")
    ids = eval_ids() if have_features else set()

    out = {"n_eval": len(ids) or cached.get("n_eval"),
           "floor_uniform_random": chance_floor(ids) if have_features else cached.get("floor_uniform_random")}

    def row(path, key):
        if os.path.exists(path) and ids:
            return metrics(path, ids)
        return cached.get("cells", {}).get(key)

    out["cells"] = {}
    for tag, _ in FRONTIER:
        out["cells"][tag] = row(f"results/baselines/api_judge_{tag}_ww.jsonl", tag)
    for bb in BBS:
        out["cells"][f"{bb}/Base"] = row(f"results/baselines/prompt_{ALT[bb]}_ww.jsonl", f"{bb}/Base")
        out["cells"][f"{bb}/SFT"] = row(f"results/ww_sft_zeroshot/{ALT[bb]}.jsonl", f"{bb}/SFT")
        p = f"results/ww_transfer_{bb}.json"
        if os.path.exists(p):
            t = json.load(open(p))[bb]
            for mode, key in [("first-B", "ATP-firstB"), ("argmax", "ATP-argmax")]:
                out["cells"][f"{bb}/{key}"] = {
                    "exact_loc": t[mode]["exact_localization"], "det_recall": t[mode]["detection_recall"]}
        else:
            for key in ("ATP-firstB", "ATP-argmax"):
                out["cells"][f"{bb}/{key}"] = cached.get("cells", {}).get(f"{bb}/{key}")
    json.dump(out, open(CACHE, "w"), indent=2)

    def plain(c):
        return f"${c['exact_loc']:.1f}$ & ${c['det_recall']:.1f}$"

    def withstd(c):
        return " & ".join(f"${v[0]:.1f}\\stdsub{{{v[1]:.1f}}}$" for v in (c["exact_loc"], c["det_recall"]))

    L = [r"\multicolumn{3}{c}{\textbf{Chance floor}}\\",
         f"Uniform random step & ${out['floor_uniform_random']}$ & --- \\\\",
         r"\midrule", r"\multicolumn{3}{c}{\textbf{Frontier LLMs}}\\"]
    for tag, lbl in FRONTIER:
        L.append(rf"\rowcolor{{genbg}}{lbl} & {plain(out['cells'][tag])} \\")
    for bb in BBS:
        L += [r"\midrule", rf"\multicolumn{{3}}{{c}}{{\textbf{{{NAME[bb]}}}}}\\",
              rf"\rowcolor{{genbg}}Base & {plain(out['cells'][f'{bb}/Base'])} \\",
              rf"\rowcolor{{genbg}}SFT & {plain(out['cells'][f'{bb}/SFT'])} \\",
              rf"\rowcolor{{variantbg}}\method{{}}, First-$B$ decoding & {withstd(out['cells'][f'{bb}/ATP-firstB'])} \\",
              rf"\rowcolor{{variantbg}}\method{{}}, Argmax decoding & {withstd(out['cells'][f'{bb}/ATP-argmax'])} \\"]
    print(f"% n_eval={out['n_eval']}")
    print("\n".join(L))


if __name__ == "__main__":
    main()
