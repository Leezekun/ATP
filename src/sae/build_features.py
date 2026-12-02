"""build_features.py — sparse-autoencoder analysis, PASS 2 (CPU). Derive per-step probe features from the
sparse per-token SAE store (extract_sae_pertoken.py), for any axis cell. No model.

Axes handled here (all cheap, re-runnable):
  --pool   {last,mean,max,meanmax}        (A)
  --spans  whole | thought,action,content,toolresp   (H)
  --k      int or 'full'                   (E)   top-K by whole-step mean-pool B-vs-safe diff
  --metadata                               (G)   append shallow metadata fields
Output: train-compatible npz (step_hs[N,maxS,1,dim], step_mask, metas).
Feature dim = n_spans * n_pool_ops * K (+ n_meta).  (raw / SAE⊕raw repr handled by a
separate path that concatenates the existing raw step-end cache; not in this script.)
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
sys.path.insert(0, "src")
from sae.sae_spans import META_FIELDS_DEFAULT, META_FIELDS_POSITIONAL

POOL_OPS = {"last": ["last"], "mean": ["mean"], "max": ["max"], "meanmax": ["mean", "max"]}


def load_store(paths):
    trajs = []
    d_sae = None
    for p in paths:
        d = np.load(p, allow_pickle=True)
        trajs.extend(list(d["trajs"])); d_sae = int(d["d_sae"])
    return trajs, d_sae


def rank_features(trajs, d_sae):
    """Whole-step mean-pool B-vs-safe diff over full d_sae (train only). One ranking, reused."""
    b = np.zeros(d_sae, np.float64); s = np.zeros(d_sae, np.float64); nb = ns = 0
    for tr in trajs:
        gt = int(tr["gt_step"])
        for k, st in enumerate(tr["steps"]):
            rg = st["whole"]
            if rg is None:
                continue
            t0, t1 = rg
            acc = np.zeros(d_sae, np.float64)
            for t in range(t0, t1 + 1):
                acc[tr["tok_idx"][t]] += tr["tok_val"][t]
            acc /= max(t1 - t0 + 1, 1)
            if gt >= 0 and k == gt:
                b += acc; nb += 1
            elif gt < 0 or k < gt:
                s += acc; ns += 1
    return np.argsort(-(b / max(nb, 1) - s / max(ns, 1)))


def span_local(tr, rng, sel_pos, K, op):
    """Pooled K-vector for one span via select-then-pool. rng=(t0,t1) or None."""
    if rng is None:
        return np.zeros(K, np.float32)
    t0, t1 = rng
    if op == "last":
        toks = [t1]
    else:
        toks = range(t0, t1 + 1)
    M = np.zeros((len(list(toks)) if op != "last" else 1, K), np.float32)
    for r, t in enumerate([t1] if op == "last" else range(t0, t1 + 1)):
        loc = sel_pos[tr["tok_idx"][t]]
        keep = loc >= 0
        M[r, loc[keep]] = tr["tok_val"][t][keep]
    return M.mean(0) if op == "mean" else (M.max(0) if op == "max" else M[0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--store", nargs="+", required=True, help="pass1 npz (train shards for ranking+build)")
    p.add_argument("--test-store", nargs="+", help="if set, build test from these using train ranking")
    p.add_argument("--out-train", required=True); p.add_argument("--out-test")
    p.add_argument("--pool", default="meanmax", choices=list(POOL_OPS))
    p.add_argument("--spans", default="whole", help="comma list of: whole,thought,action,content")
    p.add_argument("--k", default="full")
    p.add_argument("--metadata", action="store_true")
    p.add_argument("--positional-meta", action="store_true")
    p.add_argument("--max-steps", type=int, default=80)
    p.add_argument("--rank-cache")
    p.add_argument("--test-only", action="store_true", help="skip building train output (reuse cached rank)")
    args = p.parse_args()

    spans = args.spans.split(","); ops = POOL_OPS[args.pool]
    train, d_sae = load_store(args.store)
    if args.rank_cache and os.path.exists(args.rank_cache):
        ranked = np.load(args.rank_cache)
    else:
        ranked = rank_features(train, d_sae)
        if args.rank_cache:
            np.save(args.rank_cache, ranked)
    K = d_sae if args.k == "full" else int(args.k)
    sel = ranked[:K]
    sel_pos = -np.ones(d_sae, np.int64); sel_pos[sel] = np.arange(K)

    mfields = (META_FIELDS_DEFAULT + (META_FIELDS_POSITIONAL if args.positional_meta else [])) if args.metadata else []
    dim = len(spans) * len(ops) * K + len(mfields)
    print(f"[pass2] spans={spans} ops={ops} K={K} meta={len(mfields)} -> dim={dim}", flush=True)

    def build(trajs, out):
        N = len(trajs)
        step_hs = np.zeros((N, args.max_steps, 1, dim), np.float16)
        step_mask = np.zeros((N, args.max_steps), np.int8)
        metas = []
        for i, tr in enumerate(trajs):
            ns = min(tr["n_steps"], args.max_steps)
            step_mask[i, :ns] = 1
            for k in range(ns):
                st = tr["steps"][k]; parts = []
                for sp in spans:
                    rng = st["whole"] if sp == "whole" else st.get(sp)
                    if sp == "whole" and "last" in ops:
                        rng_last = (st["end"], st["end"])
                    for op in ops:
                        r = (st["end"], st["end"]) if (sp == "whole" and op == "last") else rng
                        parts.append(span_local(tr, r, sel_pos, K, op))
                if mfields:
                    parts.append(np.array([tr["meta"][k][f] for f in mfields], np.float32))
                step_hs[i, k, 0, :] = np.concatenate(parts).astype(np.float16)
            metas.append({"id": tr["id"], "domain": tr["domain"], "subdomain": "",
                          "gt_step": int(tr["gt_step"]), "n_steps": tr["n_steps"]})
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        np.savez_compressed(out, step_hs=step_hs, step_mask=step_mask, metas=np.array(metas, dtype=object))
        assert np.load(out, allow_pickle=True)["step_hs"].shape[-1] == dim
        print(f"[pass2] wrote {out}  {step_hs.shape}", flush=True)

    if not args.test_only:
        build(train, args.out_train)
    if args.test_store and args.out_test:
        test, _ = load_store(args.test_store)
        build(test, args.out_test)


if __name__ == "__main__":
    main()
