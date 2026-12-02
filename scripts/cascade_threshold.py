"""cascade_threshold.py — ATP+SFT cascade with the REALISTIC knob: a confidence THRESHOLD τ_c (not escalate%).

Deployment can only set a threshold on the probe's confidence; the escalation fraction & latency are CONSEQUENCES.
So: sweep τ_c; at each τ_c, on TEST escalate trajectories with conf < τ_c to SFT (else ATP) → (realized escalate%,
Exact-F1, wall-clock latency with cache). Also VAL-SELECT τ_c for latency budgets (target escalation B on val) and
report the test operating point (deployable). 'Oracle' (escalate test-ranked bottom-f) kept as a reference upper edge.

conf(traj) = |max_k P(B)_k − τ*_atp|  (distance from ATP's val-selected alarm boundary).
Real latency/traj (WITH cache) = M_cache + f·(M_cache + N_sft)  [ATP encodes all + SFT on escalated f]; from r6_latency_bench.
out: results/r6_cascade_threshold.json + results/figs/cascade_threshold.png
"""
from __future__ import annotations
import importlib.util, json, os, sys
import numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
_HERE = os.path.dirname(os.path.abspath(__file__)); _ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "src")); sys.path.insert(0, _ROOT)
from src.eval.af_metrics_official import aggregate as agg_af
spec = importlib.util.spec_from_file_location("osw", os.path.join(_HERE, "online_sweep.py"))
osw = importlib.util.module_from_spec(spec); spec.loader.exec_module(osw)

BBS = ["qwen3-8b", "qwen2.5-7b", "llama3.2-3b"]
TAUS = np.linspace(0, 1, 201)
OUT = "results"; FIG = "results/figs"; os.makedirs(FIG, exist_ok=True)


def af_f1(recs): return agg_af(recs)["exact_f1"]


def best_tau_on_val(scored_val):
    best, bt = -1, 0.5
    for tau in TAUS:
        recs = [{"id": s, "gt_step": gt, "pred_step": (max(0, min(int(ps[int(np.where(np.asarray(sc) >= tau)[0][0])]),
                 int(np.where(np.asarray(sc) >= tau)[0][0]))) if len(np.where(np.asarray(sc) >= tau)[0]) else -1)}
                for s, sc, ps, gt in scored_val]
        f = af_f1(recs)
        if f > best: best, bt = f, tau
    return bt


def per_traj(scored, tau):
    out = {}
    for sid, sc, ps, gt in scored:
        sc = np.asarray(sc); h = np.where(sc >= tau)[0]
        pred = max(0, min(int(ps[int(h[0])]), int(h[0]))) if len(h) else -1
        out[sid] = {"pred": pred, "conf": float(abs(sc.max() - tau)), "gt": gt}
    return out


def probe_scored(bb, dev, split):
    head = probe_scored.cache.get(bb)
    if head is None:
        head, _, _ = osw.train_head("linear", bb, dev); probe_scored.cache[bb] = head
    sc = osw.per_step_scores(head, bb, dev, split)
    return [(i, pB, list(range(len(pB))), gt) for i, pB, pf, cls, gt in sc]
probe_scored.cache = {}


import glob
DIR_CANON = {"qwen3-8b": "qwen3-8b", "qwen2.5-7b": "qwen25-7b", "llama3.2-3b": "llama32-3b"}


def sft_canonical(bb):  # paper-canonical SFT-prefix ONLINE harness preds (tab:af-main = 76.9/80.5/81.7), already decoded
    out = {}
    for f in sorted(glob.glob(f"results/phase2/sftprefix_{DIR_CANON[bb]}_online/shard*.jsonl")):
        for l in open(f):
            d = json.loads(l); out[d["id"]] = {"pred": int(d["pred_step"]), "gt": int(d["gt_step"])}
    return out


def cascade_f1(ids, atp, sft, gt, escalate_set):
    return af_f1([{"id": i, "gt_step": gt[i], "pred_step": (sft[i]["pred"] if i in escalate_set else atp[i]["pred"])} for i in ids])


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda:1"); a = ap.parse_args()
    torch.set_num_threads(8); dev = a.device
    out = {"results": {}}; curves = {}
    for bb in BBS:
        lat = json.load(open(f"{OUT}/r6_latency_bench_{bb}.json")); Mc, Nsft = lat["M_cache_s"], lat["N_sft_s"]
        pv = probe_scored(bb, dev, "af.val"); pt = probe_scored(bb, dev, "af.test")
        ta = best_tau_on_val(pv); atp_v = per_traj(pv, ta); atp_t = per_traj(pt, ta)
        sft_t = sft_canonical(bb)   # canonical harness SFT (already decoded; no threshold to tune)
        ids_t = [i for i in atp_t if i in sft_t]; gt_t = {i: atp_t[i]["gt"] for i in ids_t}
        ids_v = list(atp_v.keys()); gt_v = {i: atp_v[i]["gt"] for i in ids_v}   # τ_c set on ATP val conf distribution only
        atp_only = cascade_f1(ids_t, atp_t, sft_t, gt_t, set())
        sft_only = cascade_f1(ids_t, atp_t, sft_t, gt_t, set(ids_t))

        # --- threshold sweep (the realistic knob): escalate conf < tau_c, fixed threshold ---
        confs_t = np.array([atp_t[i]["conf"] for i in ids_t])
        tcs = np.unique(np.concatenate([[0.0], np.quantile(confs_t, np.linspace(0, 1, 41)), [confs_t.max() + 1e-6]]))
        sweep = []
        for tc in tcs:
            esc = set(i for i in ids_t if atp_t[i]["conf"] < tc)
            f = len(esc) / len(ids_t); f1 = cascade_f1(ids_t, atp_t, sft_t, gt_t, esc)
            sweep.append({"tau_c": float(tc), "esc_frac": f, "f1": f1, "latency_s": Mc + f * (Mc + Nsft)})

        # --- DEPLOYABLE curve: threshold set on VAL (no test peeking), applied to TEST, swept over a fine grid ---
        confs_v = np.array([atp_v[i]["conf"] for i in ids_v])
        deploy_curve = []
        for B in np.linspace(0, 1, 41):
            tc = float(np.quantile(confs_v, B))           # threshold giving ~B escalation on VAL
            esc = set(i for i in ids_t if atp_t[i]["conf"] < tc)
            f = len(esc) / len(ids_t); f1 = cascade_f1(ids_t, atp_t, sft_t, gt_t, esc)
            deploy_curve.append({"val_target_esc": round(float(B), 3), "tau_c": tc, "test_esc_frac": round(f, 3),
                                 "test_f1": round(f1, 2), "test_latency_s": round(Mc + f * (Mc + Nsft), 2)})
        # one annotated recommended operating point (val-target 30%)
        deploy = [dp for dp in deploy_curve if abs(dp["val_target_esc"] - 0.30) < 1e-6]

        # --- oracle reference (escalate test-ranked least-confident f%) ---
        order = np.argsort(confs_t); oracle = []
        for fr in np.linspace(0, 1, 21):
            k = int(round(fr * len(ids_t))); esc = set(ids_t[j] for j in order[:k])
            oracle.append({"f": float(fr), "f1": cascade_f1(ids_t, atp_t, sft_t, gt_t, esc), "latency_s": Mc + fr * (Mc + Nsft)})

        out["results"][bb] = {"tau_atp": round(ta, 3), "sft_src": "canonical-harness", "n": len(ids_t),
                              "atp_only_f1": round(atp_only, 2), "sft_only_f1": round(sft_only, 2),
                              "M_cache_s": Mc, "N_sft_s": Nsft, "deploy_points": deploy,
                              "deploy_curve": deploy_curve, "oracle": oracle}
        curves[bb] = (deploy_curve, oracle, deploy, atp_only, sft_only, Mc, Mc + Nsft)
        d30 = deploy[0]
        print(f"[{bb}] ATP={atp_only:.1f} SFT={sft_only:.1f} | deploy@val-tgt30%: test_esc={d30['test_esc_frac']} "
              f"F1={d30['test_f1']} lat={d30['test_latency_s']}s (SFT lat {Mc+Nsft:.1f}s)", flush=True)
        json.dump(out, open(f"{OUT}/r6_cascade_threshold.json", "w"), indent=2)

    # Figure: ONE deployable curve (threshold set on VAL -> applied to TEST); faint oracle = best-case reference; endpoints.
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for j, bb in enumerate(BBS):
        dcurve, oracle, deploy, atpf, sftf, Mc, sftlat = curves[bb]
        dl = sorted(dcurve, key=lambda r: r["test_latency_s"])
        ax[j].plot([r["test_latency_s"] for r in dl], [r["test_f1"] for r in dl], "o-", color="C0", ms=3,
                   label="deployable (val-set τ_c → test)")
        ax[j].plot([r["latency_s"] for r in oracle], [r["f1"] for r in oracle], "--", color="0.6", lw=1,
                   label="oracle (test-ranked, best-case)")
        ax[j].scatter([Mc], [atpf], c="C1", s=75, zorder=6, label=f"ATP only ({atpf:.0f})")
        ax[j].scatter([sftlat], [sftf], c="C2", s=75, zorder=6, label=f"SFT only ({sftf:.0f})")
        if deploy:
            dp = deploy[0]
            ax[j].scatter([dp["test_latency_s"]], [dp["test_f1"]], facecolors="none", edgecolors="C3", s=130, lw=2, zorder=7)
            ax[j].annotate(f"rec.: ~{int(round(dp['test_esc_frac']*100))}% escalate\nF1={dp['test_f1']:.0f}, {dp['test_latency_s']:.1f}s",
                           (dp["test_latency_s"], dp["test_f1"]), fontsize=7, xytext=(6, -22), textcoords="offset points")
        ax[j].set_title(f"ATP+SFT cascade — {bb}"); ax[j].set_xlabel("latency s/traj (with cache)")
        ax[j].set_ylabel("AF online Exact-F1"); ax[j].grid(alpha=0.3); ax[j].legend(fontsize=7, loc="lower right")
    fig.suptitle("Single knob = confidence threshold τ_c, SET ON VAL → applied to TEST (every point deployable). "
                 "Curve overlapping the best-case oracle ⇒ val-set threshold loses nothing.", fontsize=8, y=1.02)
    fig.tight_layout(); fig.savefig(f"{FIG}/cascade_threshold.png", dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"wrote {OUT}/r6_cascade_threshold.json + {FIG}/cascade_threshold.png", flush=True)


if __name__ == "__main__":
    main()
