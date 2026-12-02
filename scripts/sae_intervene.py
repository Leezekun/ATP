"""sae_intervene.py -- Exp B: SAE feature *intervention* for ATP (Qwen3-8B, AF, L20=hs[21]).

Turns the descriptive SAE story (top features correlate with failure) into a causal-ish one:
if the SAE features the probe ranks as failure-relevant are *functionally* used by the deployed
ATP read-out, then ablating them in SAE space and decoding back to the residual should move the
*independently trained raw-residual* probe's failure score -- while matched random ablations should not.

Self-contained pipeline (leakage-free AF split, single backbone Qwen3-8B):
    raw hs[21]  --SAE.encode (TopK-50)-->  a (65536)  --decode-->  h_recon
    ablate selected columns of a  -->  a'  --decode-->  h'
    score with P_raw  (deployed bare-linear BIO-3 ATP probe trained on raw hs[21])

Conditions: baseline(raw) | recon(=intervention baseline) | ablate {F_pos,F_neg,rand-matched}
            x {zero, mean} ablation, over a dose sweep n in {10,20,50,100,200}; plus clamp-up F_pos/F_neg.
Feature ranking: a bare-linear BIO-3 probe in SAE space (P_sae); failure direction = (w_B+w_I)/2 - w_O.

Out: results/sae_intervention.json
Run: CUDA_VISIBLE_DEVICES=7 python scripts/sae_intervene.py --device cuda:0
"""
from __future__ import annotations
import argparse, json, sys, time
import numpy as np, torch

sys.path.insert(0, "src")
sys.path.insert(0, ".")
from probing.train_prev import HSDataset, collate
from probing.train import FailureProbeHead, failure_probe_loss
from src.eval.af_metrics_official import aggregate as agg_af


# ----------------------------- SAE -----------------------------
class SAE:
    def __init__(self, path, device, k=50):
        sd = torch.load(path, map_location="cpu", weights_only=True)
        self.W_enc = sd["W_enc"].to(device).float()   # (d_sae, H)
        self.b_enc = sd["b_enc"].to(device).float()   # (d_sae,)
        self.W_dec = sd["W_dec"].to(device).float()   # (H, d_sae)
        self.b_dec = sd["b_dec"].to(device).float()   # (H,)
        self.d_sae = self.W_enc.shape[0]
        self.H = self.W_enc.shape[1]
        self.k = k

    def encode(self, x):  # x [*, H] -> a [*, d_sae] (TopK-50 ReLU, Qwen-Scope ref impl)
        relu = torch.relu(x @ self.W_enc.T + self.b_enc)
        vals, idx = relu.topk(self.k, dim=-1)
        a = torch.zeros_like(relu)
        a.scatter_(-1, idx, vals)
        return a

    def decode(self, a):  # a [*, d_sae] -> h [*, H]
        return a @ self.W_dec.T + self.b_dec


# ----------------------- feature transforms ---------------------
def f_raw(sae, x):                      # identity (deployed probe on raw residual)
    return x
def f_recon(sae, x):                    # SAE reconstruction (intervention baseline)
    s = x.shape
    return sae.decode(sae.encode(x.reshape(-1, s[-1]))).reshape(s)
def f_encode(sae, x):                   # raw -> sae code (for P_sae ranking probe)
    s = x.shape
    return sae.encode(x.reshape(-1, s[-1])).reshape(*s[:-1], sae.d_sae)
def f_ablate(sae, x, feats, mode, fill):
    """encode -> set `feats` columns (zero/mean) -> decode."""
    s = x.shape
    a = sae.encode(x.reshape(-1, s[-1]))
    if mode == "zero":
        a[:, feats] = 0.0
    elif mode == "mean":
        a[:, feats] = fill[feats]
    elif mode == "clamp":
        a[:, feats] = fill[feats]          # fill = strong "on" value (train max)
    return sae.decode(a).reshape(s)


# --------------------------- probe ------------------------------
def make_probe(hidden, device):
    # bare linear (logreg) BIO-3, inherently causal -- the paper's primary read-out
    return FailureProbeHead(arch="logreg", label_scheme="bio_3w", n_layers=1,
                  hidden=hidden, layer_start=0, causal=True).to(device)


def train_probe(sae, feat_fn, train_ds, val_ds, hidden, device, epochs, seed=0, bs=8, lr=3e-4, tag=""):
    """Train logreg BIO-3; select best epoch on val Exact-F1. feat_fn maps raw step_hs -> probe input."""
    torch.manual_seed(seed); np.random.seed(seed)
    m = make_probe(hidden, device)
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    g = torch.Generator(); g.manual_seed(seed)
    from torch.utils.data import DataLoader
    loader = DataLoader(train_ds, batch_size=bs, shuffle=True, collate_fn=collate, generator=g)
    best = {"val_f1": -1}; best_state = None
    for ep in range(epochs):
        m.train()
        for b in loader:
            x = b["step_hs"].to(device)
            with torch.no_grad():
                x = feat_fn(sae, x)
            out = m(x, b["step_mask"].to(device))
            loss = failure_probe_loss(out, b["step_mask"].to(device), b["gt_step"].to(device), label_scheme="bio_3w")
            opt.zero_grad(); loss.backward(); opt.step()
        rows, _ = score(m, sae, feat_fn, val_ds, device)
        vf = agg_af(rows)["exact_f1"]
        if vf > best["val_f1"]:
            best = {"val_f1": vf, "epoch": ep + 1}
            best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        print(f"  [train {tag}] ep{ep+1} val_f1={vf:.2f}", flush=True)
    m.load_state_dict(best_state)
    return m, best


@torch.no_grad()
def score(model, sae, feat_fn, ds, device, bs=8):
    """Return (rows for agg_af, per-step p_fail diagnostics). feat_fn maps raw step_hs -> probe input."""
    from torch.utils.data import DataLoader
    model.eval()
    loader = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=collate)
    rows = []; pf_list = []; mask_list = []; gt_list = []
    for b in loader:
        x = b["step_hs"].to(device)
        x = feat_fn(sae, x)
        mask = b["step_mask"].to(device)
        out = model(x, mask)
        tl = out["tag_logits"]                       # [B,S,3]
        pf = torch.softmax(tl, -1)[..., 1:].sum(-1)  # P(B)+P(I) = failure prob
        preds = tl.argmax(-1)                         # [B,S]
        for bi in range(preds.shape[0]):
            vS = int(mask[bi].sum().item())
            ps = -1
            for s in range(vS):
                if int(preds[bi, s].item()) == 1:
                    ps = s; break
            rows.append({"id": b["id"][bi], "domain": b["domain"][bi],
                         "gt_step": int(b["gt_step"][bi]), "pred_step": ps})
        pf_list.append(pf.cpu()); mask_list.append(mask.cpu())
        gt_list.append(b["gt_step"].cpu())
    return rows, (torch.cat(pf_list), torch.cat(mask_list), torch.cat(gt_list))


def pfail_buckets(diag):
    """Mean p_fail on failure-region steps (s>=gt for unsafe) vs safe steps (all safe + pre-failure)."""
    pf, mask, gt = diag
    N, S = pf.shape
    fail_vals, safe_vals = [], []
    for i in range(N):
        vS = int(mask[i].sum().item()); g = int(gt[i].item())
        for s in range(vS):
            if g >= 0 and s >= g:
                fail_vals.append(float(pf[i, s]))
            else:
                safe_vals.append(float(pf[i, s]))
    return float(np.mean(fail_vals)), float(np.mean(safe_vals))


def pred_unsafe(rows):  # traj-level: predicted unsafe iff some step flagged
    return {r["id"]: (r["pred_step"] != -1) for r in rows}


# --------------------------- main -------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sae", default="models/qwen_scope/layer20.sae.pt")
    ap.add_argument("--rawdir", default="features/qwen3-8b_ps_singlelayer")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--min-freq", type=int, default=10, help="min #active train steps to be rankable")
    ap.add_argument("--out", default="results/sae_intervention.json")
    args = ap.parse_args()
    torch.set_num_threads(8)
    dev = args.device
    t0 = time.time()

    sae = SAE(args.sae, dev, k=args.k)
    tr = HSDataset([f"{args.rawdir}/af.train2.L20.npz"])
    va = HSDataset([f"{args.rawdir}/af.val.L20.npz"])
    te = HSDataset([f"{args.rawdir}/af.test.L20.npz"])
    H = int(tr.step_hs.shape[3]); assert H == sae.H

    # ---- 1. deployed raw probe P_raw (= ATP read-out at hs[21]) ----
    print("[1] train P_raw (raw hs[21], logreg BIO-3)")
    P_raw, raw_best = train_probe(sae, f_raw, tr, va, H, dev, args.epochs, tag="raw")
    rows_raw, _ = score(P_raw, sae, f_raw, te, dev)
    raw_test = agg_af(rows_raw)
    print(f"    P_raw test Exact-F1={raw_test['exact_f1']:.2f}  (paper raw hs[21] ~74.4)")

    # ---- 2. SAE-space ranking probe P_sae ----
    print("[2] train P_sae (SAE code, logreg BIO-3) for feature ranking")
    P_sae, sae_best = train_probe(sae, f_encode, tr, va, sae.d_sae, dev, args.epochs, tag="sae")
    rows_sae, _ = score(P_sae, sae, f_encode, te, dev)
    sae_test = agg_af(rows_sae)
    print(f"    P_sae test Exact-F1={sae_test['exact_f1']:.2f}  (paper SAE-linear ~67.2)")

    # ---- 3. feature stats on train2 (freq, mean, max) for ablation/matching ----
    print("[3] feature activation stats on train2")
    d_sae = sae.d_sae
    n_active = torch.zeros(d_sae, device=dev)
    sum_act = torch.zeros(d_sae, device=dev)
    max_act = torch.zeros(d_sae, device=dev)
    n_steps = 0
    X = tr.step_hs  # [N,S,1,H]
    Nt, St = X.shape[0], X.shape[1]
    for i in range(Nt):
        vS = int(tr.step_mask[i].sum())
        if vS == 0: continue
        h = torch.from_numpy(X[i, :vS, 0, :].astype(np.float32)).to(dev)
        a = sae.encode(h)
        n_active += (a > 0).sum(0).float()
        sum_act += a.sum(0)
        max_act = torch.maximum(max_act, a.max(0).values)
        n_steps += vS
    freq = (n_active / n_steps)                      # P(active)
    mean_act = (sum_act / n_steps)                   # E[a] (incl zeros) = train-set mean (for mean-ablation)
    mean_mag = sum_act / n_active.clamp(min=1)       # E[a | active]
    print(f"    train steps={n_steps}; rankable feats (freq>=thr)={int((n_active>=args.min_freq).sum())}")

    # ---- 4. rank features by P_sae failure direction ----
    W = P_sae.tag_head.weight.detach()               # [3, d_sae]  (O=0,B=1,I=2)
    fdir = (0.5 * (W[1] + W[2]) - W[0])               # failure direction per feature
    rankable = (n_active >= args.min_freq)
    fdir_m = fdir.clone(); fdir_m[~rankable] = -1e9
    order_pos = torch.argsort(fdir_m, descending=True)   # F_pos = top failure-direction
    fdir_n = fdir.clone(); fdir_n[~rankable] = 1e9
    order_neg = torch.argsort(fdir_n, descending=False)  # F_neg = top safe-direction

    def topn(order, n): return order[:n].cpu().numpy().tolist()

    # random-matched control: match each F_pos feat to a non-(pos/neg) feat with similar (logfreq,logmag)
    def matched_random(pos_feats, seed=0):
        rng = np.random.default_rng(seed)
        used = set(pos_feats) | set(order_neg[:max(pos_feats and len(pos_feats) or 0, 200)].cpu().numpy().tolist())
        lf = torch.log(freq.clamp(min=1e-9)).cpu().numpy()
        lm = torch.log(mean_mag.clamp(min=1e-9)).cpu().numpy()
        cand = np.where((rankable.cpu().numpy()) )[0]
        cand = np.array([c for c in cand if c not in set(pos_feats)])
        out = []
        for f in pos_feats:
            d2 = (lf[cand] - lf[f]) ** 2 + (lm[cand] - lm[f]) ** 2
            nn = cand[np.argsort(d2)[:25]]                 # 25 nearest in (logfreq,logmag)
            nn = [c for c in nn if c not in used]
            if not nn: nn = [c for c in cand if c not in used][:1]
            pick = int(rng.choice(nn)); out.append(pick); used.add(pick)
        return out

    # ---- 5. recon baseline (intervention reference) ----
    rows_recon, diag_recon = score(P_raw, sae, f_recon, te, dev)
    recon = agg_af(rows_recon)
    pf_fail0, pf_safe0 = pfail_buckets(diag_recon)
    base_pred = pred_unsafe(rows_recon)
    print(f"[5] recon baseline Exact-F1={recon['exact_f1']:.2f}  pfail(fail)={pf_fail0:.3f} pfail(safe)={pf_safe0:.3f}")

    # ---- 6. intervention sweep ----
    doses = [10, 20, 50, 100, 200]
    conditions = []
    def run_condition(name, feats, mode, fill):
        feats_t = torch.tensor(feats, device=dev, dtype=torch.long)
        rows, diag = score(P_raw, sae, lambda s, x: f_ablate(s, x, feats_t, mode, fill), te, dev)
        ag = agg_af(rows); pf_f, pf_s = pfail_buckets(diag)
        cur = pred_unsafe(rows)
        flips = sum(1 for k in cur if cur[k] != base_pred[k]) / len(cur)
        rec = {"name": name, "mode": mode, "n_feats": len(feats),
               "exact_f1": round(ag["exact_f1"], 2), "d_exact_f1": round(ag["exact_f1"] - recon["exact_f1"], 2),
               "far": round(ag.get("far", float("nan")), 2), "d_far": round(ag.get("far", 0) - recon.get("far", 0), 2),
               "recall": round(ag.get("recall_step", float("nan")), 2),
               "d_recall": round(ag.get("recall_step", 0) - recon.get("recall_step", 0), 2),
               "pfail_fail": round(pf_f, 4), "d_pfail_fail": round(pf_f - pf_fail0, 4),
               "pfail_safe": round(pf_s, 4), "d_pfail_safe": round(pf_s - pf_safe0, 4),
               "flip_rate": round(flips, 4)}
        conditions.append(rec)
        print(f"    {name:22s} mode={mode:5s} n={len(feats):4d} "
              f"F1={rec['exact_f1']:.2f}(d{rec['d_exact_f1']:+.2f}) "
              f"dpf_fail={rec['d_pfail_fail']:+.4f} dpf_safe={rec['d_pfail_safe']:+.4f} flip={rec['flip_rate']:.3f}")
        return rec

    print("[6] ablation sweep (zero + mean), dose-response")
    for mode in ["zero", "mean"]:
        for n in doses:
            pos = topn(order_pos, n); neg = topn(order_neg, n); rnd = matched_random(pos, seed=0)
            run_condition("ablate_Fpos", pos, mode, mean_act)
            run_condition("ablate_Fneg", neg, mode, mean_act)
            run_condition("ablate_rand", rnd, mode, mean_act)

    print("[6b] clamp-up (set features strongly ON = train max)")
    for n in [20, 50]:
        pos = topn(order_pos, n); neg = topn(order_neg, n)
        run_condition("clamp_Fpos", pos, "clamp", max_act)   # push failure feats on -> expect pfail up
        run_condition("clamp_Fneg", neg, "clamp", max_act)   # push safe feats on   -> expect pfail down

    # §8 NAMED families (activation-gap ranking, auto-interp'd in r4_b4_interp_L20.json):
    # functionally validate the *published* feature set by ablating it vs a matched-random control.
    print("[6c] named-family ablation (the four §8 families)")
    NAMED = [18148, 43894, 3303, 65066, 18444, 23074, 14074, 46918, 46021, 42142, 6485, 64702, 62021]
    named = [f for f in NAMED if bool(rankable[f])]
    for mode in ["zero", "mean"]:
        run_condition("ablate_named", named, mode, mean_act)
        run_condition("ablate_named_rand", matched_random(named, seed=1), mode, mean_act)

    out = {
        "meta": {"backbone": "qwen3-8b", "layer": "L20=hs[21]", "k": args.k,
                 "recon_cosine_ref": 0.8685, "min_freq": args.min_freq,
                 "sec": round(time.time() - t0)},
        "probes": {"raw_test_exact_f1": round(raw_test["exact_f1"], 2),
                   "raw_val_best": raw_best,
                   "sae_test_exact_f1": round(sae_test["exact_f1"], 2),
                   "sae_val_best": sae_best},
        "recon_baseline": {"exact_f1": round(recon["exact_f1"], 2),
                           "pfail_fail": round(pf_fail0, 4), "pfail_safe": round(pf_safe0, 4),
                           "far": round(recon.get("far", float("nan")), 2)},
        "raw_baseline": {"exact_f1": round(raw_test["exact_f1"], 2),
                         "far": round(raw_test.get("far", float("nan")), 2)},
        "conditions": conditions,
        "top_features": {"F_pos": topn(order_pos, 20), "F_neg": topn(order_neg, 20),
                         "F_pos_fdir": [round(float(fdir[i]), 4) for i in topn(order_pos, 20)],
                         "F_pos_freq": [round(float(freq[i]), 4) for i in topn(order_pos, 20)]},
    }
    import os
    os.makedirs("results", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"\nSAVED {args.out}  ({out['meta']['sec']}s)")


if __name__ == "__main__":
    main()
