"""ww_transfer.py — cross-framework transfer of the AF-trained probe to Who&When.

The probe is trained on AgentForesight exactly as in the main results and applied to W&W
without any W&W supervision. W&W is all-unsafe by construction, so the metric is exact
localization: the fraction of trajectories on which the auditor names the annotated
decisive error step.

Two read-out rules over the same probe, neither of which sees a W&W label:
  first-B   raise an alarm at the first step whose argmax tag is B, abstain if none is
  argmax    report argmax_i p(B)_i, i.e. always name exactly one step. This is available
            only because W&W guarantees that a failure occurred, and it is NOT applicable
            on AF, where detection is part of the task.

W&W states are read from the observer rendering (features/{bb}_ps/ww.test.npz) at the same
validation-selected layer used for AF, so training and evaluation share one serialization.
The layer is recovered from the bundled sweep, results/r1_af_layersweep_{bb}.json, rather
than hard-coded (28 / 25 / 23 for Llama3.2-3B / Qwen2.5-7B / Qwen3-8B).

Evaluated on the 166 of the 181 released W&W trajectories that fit the 80-step
serialization budget used throughout this work.

out: results/ww_transfer_{bb}.json
"""
from __future__ import annotations
import argparse, copy, json, sys
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, "src")
sys.path.insert(0, ".")
from probing.train_prev import HSDataset, collate
from probing.train import FailureProbeHead, failure_probe_loss, _failure_probe_predict
from src.eval.af_metrics_official import aggregate as agg_af
from src.eval.ww_metrics_official import aggregate as agg_ww

torch.set_num_threads(6)
B_IDX = 1   # BIO-3w: 0 = O, 1 = B (decisive error), 2 = I


def selected_layer(bb):
    """Validation-selected AF probing layer, read off the bundled layer sweep."""
    d = json.load(open(f"results/r1_af_layersweep_{bb}.json"))
    return int(max(d.items(), key=lambda kv: kv[1]["val_mean"])[0])


class LayerSlice:
    """HSDataset-compatible view of one layer of an all-layer feature store."""

    def __init__(self, path, layer):
        z = np.load(path, allow_pickle=True)
        self.step_hs = z["step_hs"][:, :, layer:layer + 1, :]
        self.step_mask = z["step_mask"]
        self.metas = [(m if isinstance(m, dict) else json.loads(m)) for m in z["metas"]]
        self.dsl = np.zeros((len(self.metas), self.step_mask.shape[1]), dtype=np.int64)
        self.has_dense = np.zeros(len(self.metas), dtype=bool)

    def __len__(self):
        return len(self.metas)

    def __getitem__(self, i):
        m = self.metas[i]
        hs = self.step_hs[i].astype(np.float32)
        np.nan_to_num(hs, nan=0.0, posinf=6.5e4, neginf=-6.5e4, copy=False)
        return {"step_hs": torch.from_numpy(hs),
                "step_mask": torch.from_numpy(self.step_mask[i].astype(np.int64)).float(),
                "gt_step": torch.tensor(m["gt_step"], dtype=torch.long),
                "dense_step_labels": torch.from_numpy(self.dsl[i]),
                "has_dense": torch.tensor(self.has_dense[i], dtype=torch.bool),
                "id": m["id"], "domain": m.get("domain", "ww"), "subdomain": m.get("subdomain", "")}


def train_af_probe(bb, device, seed, epochs=8):
    """The main-results AF probe: logreg BIO-3 causal head, validation-epoch selection."""
    d = f"features/{bb}_sel"
    tr = HSDataset([f"{d}/af.train2.npz"]); va = HSDataset([f"{d}/af.val.npz"])
    hidden = int(tr.step_hs.shape[3])
    torch.manual_seed(seed); np.random.seed(seed)
    m = FailureProbeHead(arch="logreg", label_scheme="bio_3w", n_layers=1, hidden=hidden, proj=128,
                         n_heads=4, n_tx_layers=4, layer_start=0, causal=True).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
    g = torch.Generator(); g.manual_seed(seed)
    loader = DataLoader(tr, batch_size=8, shuffle=True, collate_fn=collate, generator=g)
    best_vf, best_state = -1, None
    for _ in range(epochs):
        m.train()
        for b in loader:
            out = m(b["step_hs"].to(device), b["step_mask"].to(device))
            loss = failure_probe_loss(out, b["step_mask"].to(device), b["gt_step"].to(device),
                                      label_scheme="bio_3w")
            opt.zero_grad(); loss.backward(); opt.step()
        vf = agg_af(_failure_probe_predict(m, va, device, batch_size=256))["exact_f1"]
        if vf > best_vf:
            best_vf, best_state = vf, copy.deepcopy(m.state_dict())
    m.load_state_dict(best_state)
    return m, best_vf


def step_scores(model, ds, device, batch_size=64):
    """Per-trajectory p(B) over the valid steps, plus the argmax tag sequence."""
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
    rows = []
    with torch.no_grad():
        for b in loader:
            logits = model(b["step_hs"].to(device), b["step_mask"].to(device))["tag_logits"]
            p = torch.softmax(logits.float(), dim=-1)[:, :, B_IDX]
            arg = logits.argmax(dim=-1)
            mask = b["step_mask"].to(device)
            for i in range(logits.shape[0]):
                S = int(mask[i].sum().item())
                rows.append({"id": b["id"][i], "gt_step": int(b["gt_step"][i]),
                             "pB": p[i, :S].cpu().numpy(), "arg": arg[i, :S].cpu().numpy()})
    return rows


def decode(rows, mode):
    out = []
    for r in rows:
        if mode == "first-B":
            hit = np.nonzero(r["arg"] == B_IDX)[0]
            ps = int(hit[0]) if len(hit) else -1
        elif mode == "argmax":
            ps = int(np.argmax(r["pB"])) if len(r["pB"]) else -1
        else:
            raise ValueError(mode)
        out.append({"gt_step": r["gt_step"], "pred_step": ps})
    return out


def score(records):
    """Exact localization and detection recall on an all-unsafe benchmark.

    Exact localization is the official W&W Step-Acc, which on an all-unsafe set is exactly
    the fraction of trajectories whose predicted step equals the annotated one. We compute it
    with the official scorer and assert agreement with the local count, so the two can never
    silently diverge. Detection recall is local, since it is a diagnostic the official
    scorer does not define.
    """
    unsafe = [r for r in records if r["gt_step"] >= 0]
    nu = len(unsafe)
    flag = sum(1 for r in unsafe if r["pred_step"] != -1)
    exact = sum(1 for r in unsafe if r["pred_step"] == r["gt_step"])
    official = agg_ww(records)["step_acc"]
    assert abs(official - 100 * exact / nu) < 1e-9, "official W&W Step-Acc disagrees with the local count"
    return {"exact_localization": round(official, 2),
            "detection_recall": round(100 * flag / nu, 2) if nu else None,
            "exact_f1": round(agg_af(records)["exact_f1"], 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bb", required=True, choices=["llama3.2-3b", "qwen2.5-7b", "qwen3-8b"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    layer = selected_layer(args.bb)
    ww = LayerSlice(f"features/{args.bb}_ps/ww.test.npz", layer)
    print(f"[{args.bb}] observer-rendered W&W at layer {layer}, n={len(ww)}", flush=True)

    cells = {"first-B": [], "argmax": []}
    for sd in args.seeds:
        m, vf = train_af_probe(args.bb, args.device, sd)
        rows = step_scores(m, ww, args.device)
        for mode in cells:
            cells[mode].append(score(decode(rows, mode)))
        print(f"  seed {sd} done (AF val Exact-F1 {vf:.2f})", flush=True)

    out = {args.bb: {"n": len(ww), "layer": layer, "renderer": "observer"}}
    for mode, rs in cells.items():
        out[args.bb][mode] = {f: [round(float(np.mean([r[f] for r in rs])), 2),
                                  round(float(np.std([r[f] for r in rs])), 2)]
                              for f in ("exact_localization", "detection_recall", "exact_f1")}
        print(f"  {mode:8s} exact_loc={out[args.bb][mode]['exact_localization']} "
              f"det_recall={out[args.bb][mode]['detection_recall']}", flush=True)
    json.dump(out, open(f"results/ww_transfer_{args.bb}.json", "w"), indent=2)
    print(f"wrote results/ww_transfer_{args.bb}.json", flush=True)


if __name__ == "__main__":
    main()
