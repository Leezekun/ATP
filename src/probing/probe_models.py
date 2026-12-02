"""Probe ladder: 4 variants over the same cached hidden-state features.

Conventions
-----------
Input features per trajectory:
  step_hs : float16[max_steps, num_layers=29, hidden=3584]
  step_mask: int8[max_steps]    (1 = real step)
  last_hs : float16[num_layers=29, hidden=3584]
  gt_step  : int                (-1 if safe)

We use **transformer layers 1..28** (skip embedding at index 0), so n_layers = 28.

Probe variants (Plan §7.1):
  P-L        : per-step score = linear(last_layer_hidden[t])
  P-ML       : per-step score = linear(concat(P_proj(h_t^l) for l=1..28))
  P-G        : per-step score = sparsemax-gated weighted sum over layers, then linear
  P-Dual  : pilot-locked design:
                judgment = dense 28-layer concat → linear sigmoid (trajectory-level)
                localization = sparsemax 28-layer gate → linear sigmoid (per-step)
                trained with masked BCE per step

For all variants we expose a unified forward signature returning per-step logits
and (optionally) a trajectory-level logit; loss = masked BCE over per-step scores
(positions <= gt_step), plus auxiliary BCE on trajectory logit for P-Dual.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- sparsemax
def sparsemax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Sparsemax (Martins & Astudillo 2016)."""
    logits = logits - logits.max(dim=dim, keepdim=True).values
    z_sort, _ = logits.sort(dim=dim, descending=True)
    k = torch.arange(1, logits.size(dim) + 1, device=logits.device,
                     dtype=logits.dtype).reshape(*((1,) * dim), -1, *((1,) * (logits.ndim - dim - 1) if dim != -1 else ()))
    # robust k tensor along dim
    shp = [1] * logits.ndim
    shp[dim] = -1
    k = torch.arange(1, logits.size(dim) + 1, device=logits.device, dtype=logits.dtype).view(shp)
    cumsum = z_sort.cumsum(dim) - 1
    support = (1 + k * z_sort) > cumsum
    k_support = support.sum(dim=dim, keepdim=True).to(logits.dtype)
    cumsum_at_k = (cumsum * support).sum(dim=dim, keepdim=True)
    tau = cumsum_at_k / k_support
    out = (logits - tau).clamp(min=0)
    return out


# ------------------------------------------------- Probe heads
class PL(nn.Module):
    """P-L: linear on last transformer layer."""
    def __init__(self, n_layers=28, hidden=3584):
        super().__init__()
        self.step_head = nn.Linear(hidden, 1)

    def forward(self, step_hs, step_mask):
        # step_hs: [B, S, L=29, H]; use last layer (-1 is layer 28 i.e. transformer output)
        h = step_hs[:, :, -1, :]              # [B, S, H]
        step_logits = self.step_head(h).squeeze(-1)  # [B, S]
        traj_logit = (step_logits * step_mask).max(dim=1).values
        return step_logits, traj_logit


class PML(nn.Module):
    """P-ML: dense concat across transformer layers."""
    def __init__(self, n_layers=28, hidden=3584, proj=64):
        super().__init__()
        self.proj = nn.Linear(hidden, proj)
        self.norm = nn.LayerNorm(proj)
        self.step_head = nn.Linear(n_layers * proj, 1)
        self.n_layers = n_layers

    def forward(self, step_hs, step_mask):
        # step_hs: [B, S, L=29, H] → skip embedding (idx 0), keep 1..28
        x = step_hs[:, :, 1:1 + self.n_layers, :]   # [B, S, 28, H]
        e = self.norm(self.proj(x))                 # [B, S, 28, P]
        e_concat = e.flatten(2, 3)                  # [B, S, 28*P]
        step_logits = self.step_head(e_concat).squeeze(-1)  # [B, S]
        traj_logit = (step_logits * step_mask).max(dim=1).values
        return step_logits, traj_logit


class PG(nn.Module):
    """P-G: sparsemax gate over layers + linear."""
    def __init__(self, n_layers=28, hidden=3584, proj=64):
        super().__init__()
        self.proj = nn.Linear(hidden, proj)
        self.norm = nn.LayerNorm(proj)
        self.gate = nn.Parameter(torch.zeros(n_layers))  # logits, sparsemax over layers
        self.step_head = nn.Linear(proj, 1)
        self.n_layers = n_layers

    def forward(self, step_hs, step_mask):
        x = step_hs[:, :, 1:1 + self.n_layers, :]   # [B, S, 28, H]
        e = self.norm(self.proj(x))                 # [B, S, 28, P]
        w = sparsemax(self.gate, dim=-1)            # [28]
        gated = (e * w.view(1, 1, -1, 1)).sum(dim=2)  # [B, S, P]
        step_logits = self.step_head(gated).squeeze(-1)
        traj_logit = (step_logits * step_mask).max(dim=1).values
        return step_logits, traj_logit


class PDualProbe(nn.Module):
    """P-Dual (pilot): two heads — judgment (dense concat) + localization (sparsemax gate)."""
    def __init__(self, n_layers=28, hidden=3584, proj=64):
        super().__init__()
        self.proj = nn.Linear(hidden, proj)
        self.norm = nn.LayerNorm(proj)
        # Judgment: trajectory-level via pooled dense concat
        self.judg_head = nn.Linear(n_layers * proj, 1)
        # Localization: per-step via sparsemax gate
        self.loc_gate = nn.Parameter(torch.zeros(n_layers))
        self.loc_head = nn.Linear(proj, 1)
        self.n_layers = n_layers

    def forward(self, step_hs, step_mask):
        x = step_hs[:, :, 1:1 + self.n_layers, :]   # [B, S, 28, H]
        e = self.norm(self.proj(x))                 # [B, S, 28, P]
        # Localization (per-step)
        w = sparsemax(self.loc_gate, dim=-1)        # [28]
        gated = (e * w.view(1, 1, -1, 1)).sum(dim=2)  # [B, S, P]
        step_logits = self.loc_head(gated).squeeze(-1)  # [B, S]
        # Judgment: pool steps (masked mean) then dense
        # e: [B, S, 28, P] → mask-pool over S
        mask = step_mask.float().unsqueeze(-1).unsqueeze(-1)   # [B, S, 1, 1]
        pooled = (e * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)  # [B, 28, P]
        judg_logit = self.judg_head(pooled.flatten(1, 2)).squeeze(-1)   # [B]
        return step_logits, judg_logit


class PTxHead(nn.Module):
    """P-TxHead: 28-layer concat → proj → N-layer Transformer encoder over steps → linear.

    Idea: the head is no longer a memoryless per-step classifier; it can reason
    across steps (e.g. flag a step partly because a *later* step recovers/doesn't).
    Cross-step attention is computed only inside the head; the LLM stays frozen.

    Default config (Phase 6 choice, ~230K params): n_tx_layers=2, n_heads=4, proj=128.
    Deeper / wider variants registered separately (P-TxHead-L4, P-TxHead-L4H8).
    """
    def __init__(self, n_layers=28, hidden=3584, proj=128, n_heads=4, n_tx_layers=2, dropout=0.1, layer_start=1, causal=False):
        super().__init__()
        self.proj = nn.Linear(hidden, proj)
        self.norm = nn.LayerNorm(proj)
        self.token = nn.Linear(n_layers * proj, proj * 2)   # bottleneck per-step into a token
        enc_layer = nn.TransformerEncoderLayer(
            d_model=proj * 2, nhead=n_heads, dim_feedforward=proj * 4,
            dropout=dropout, batch_first=True, norm_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_tx_layers)
        self.step_head = nn.Linear(proj * 2, 1)
        self.n_layers = n_layers
        self.layer_start = layer_start  # G10 ablation: 1=all-28, 28=last-1, 25=last-4, 12=mid-4
        self.causal = causal  # GT8a: when True, apply causal mask → online-compatible

    def forward(self, step_hs, step_mask):
        x = step_hs[:, :, self.layer_start:self.layer_start + self.n_layers, :]      # [B, S, n_layers, H]
        e = self.norm(self.proj(x))                    # [B, S, 28, P]
        tok = self.token(e.flatten(2, 3))              # [B, S, 2P]
        key_padding_mask = (step_mask == 0)            # [B, S], True = pad
        if self.causal:
            S = tok.shape[1]
            causal_mask = torch.triu(torch.ones(S, S, dtype=torch.bool, device=tok.device), diagonal=1)
            h = self.encoder(tok, mask=causal_mask, src_key_padding_mask=key_padding_mask, is_causal=True)
        else:
            h = self.encoder(tok, src_key_padding_mask=key_padding_mask)  # [B, S, 2P]
        step_logits = self.step_head(h).squeeze(-1)    # [B, S]
        traj_logit = (step_logits * step_mask).max(dim=1).values
        return step_logits, traj_logit


class PAttnPool(nn.Module):
    """P-AttnPool: per-step query attends over 28 layers (replaces global sparsemax gate).

    Where P-G learns one gate vector for the whole trajectory (28 weights total),
    P-AttnPool computes a step-dependent attention weighting over layers.
    """
    def __init__(self, n_layers=28, hidden=3584, proj=64):
        super().__init__()
        self.proj = nn.Linear(hidden, proj)
        self.norm = nn.LayerNorm(proj)
        # Query: a function of the last-layer hidden at each step
        self.q_proj = nn.Linear(hidden, proj)
        self.step_head = nn.Linear(proj, 1)
        self.n_layers = n_layers

    def forward(self, step_hs, step_mask):
        x = step_hs[:, :, 1:1 + self.n_layers, :]         # [B, S, 28, H]
        e = self.norm(self.proj(x))                       # [B, S, 28, P]
        q = self.q_proj(step_hs[:, :, -1, :])             # [B, S, P]
        scores = (e @ q.unsqueeze(-1)).squeeze(-1)        # [B, S, 28]
        attn = scores.softmax(dim=-1)                     # [B, S, 28]
        gated = (e * attn.unsqueeze(-1)).sum(dim=2)       # [B, S, P]
        step_logits = self.step_head(gated).squeeze(-1)
        traj_logit = (step_logits * step_mask).max(dim=1).values
        return step_logits, traj_logit


# P-Focal reuses PG's architecture; only the loss differs.
class PFocal(PG):  pass


class PBiLayer(nn.Module):
    """P-BiLayer: separate early-layer gate (layers 3,6,9) and late-layer gate (layers 24,27,28),
    each pooled with sparsemax over its 3 layers; outputs concatenated then linear.

    Idea: early transformer layers carry shallow features (syntax, span detection),
    late layers carry semantic/decision features. Hypothesis: a per-band gate
    separates 'where the cue is' from 'what the cue means'.
    """
    def __init__(self, n_layers=28, hidden=3584, proj=64):
        super().__init__()
        self.proj = nn.Linear(hidden, proj)
        self.norm = nn.LayerNorm(proj)
        # Layer indices (1-based into the 1..28 transformer range)
        self.early_idx = [3, 6, 9]
        self.late_idx  = [24, 27, 28]
        self.early_gate = nn.Parameter(torch.zeros(len(self.early_idx)))
        self.late_gate  = nn.Parameter(torch.zeros(len(self.late_idx)))
        self.step_head = nn.Linear(2 * proj, 1)
        self.n_layers = n_layers

    def forward(self, step_hs, step_mask):
        # step_hs idx 0 = embed; idx 1..28 = transformer outs. We want idx i for i in idx list.
        e_e = self.norm(self.proj(step_hs[:, :, self.early_idx, :]))   # [B, S, 3, P]
        e_l = self.norm(self.proj(step_hs[:, :, self.late_idx, :]))    # [B, S, 3, P]
        w_e = sparsemax(self.early_gate, dim=-1)                       # [3]
        w_l = sparsemax(self.late_gate, dim=-1)                        # [3]
        rep_e = (e_e * w_e.view(1, 1, -1, 1)).sum(dim=2)               # [B, S, P]
        rep_l = (e_l * w_l.view(1, 1, -1, 1)).sum(dim=2)               # [B, S, P]
        rep = torch.cat([rep_e, rep_l], dim=-1)                        # [B, S, 2P]
        step_logits = self.step_head(rep).squeeze(-1)
        traj_logit = (step_logits * step_mask).max(dim=1).values
        return step_logits, traj_logit


class PLayerScan(nn.Module):
    """P-LayerScan (SAPLMA-style): linear probe on a single transformer layer.

    Used to draw a per-layer Exact-F1 curve and identify the most discriminative
    single layer. Layer indexing is 1..28 (index 0 is the embedding layer).
    """
    def __init__(self, n_layers=28, hidden=3584, layer: int = 28):
        super().__init__()
        assert 1 <= layer <= n_layers, f"layer must be in 1..{n_layers}, got {layer}"
        self.layer = layer
        self.step_head = nn.Linear(hidden, 1)

    def forward(self, step_hs, step_mask):
        h = step_hs[:, :, self.layer, :]              # [B, S, H]
        step_logits = self.step_head(h).squeeze(-1)   # [B, S]
        traj_logit = (step_logits * step_mask).max(dim=1).values
        return step_logits, traj_logit


class PNeuron(nn.Module):
    """P-Neuron (MHAD-style): top-K (layer, neuron) pairs → 'hallucination
    awareness vector' (HAV) → small MLP.

    Indices are precomputed externally (compute_neuron_scores) on the *train*
    split, then passed in. The model itself just gathers K scalars per step.
    """
    def __init__(self, layer_idx, neuron_idx,
                 hidden_mlp: int = 128, dropout: float = 0.1):
        super().__init__()
        layer_idx = torch.as_tensor(layer_idx, dtype=torch.long)
        neuron_idx = torch.as_tensor(neuron_idx, dtype=torch.long)
        assert layer_idx.shape == neuron_idx.shape, "layer/neuron idx must align"
        self.register_buffer("layer_idx", layer_idx)
        self.register_buffer("neuron_idx", neuron_idx)
        self.K = int(layer_idx.numel())
        self.norm = nn.LayerNorm(self.K)
        self.mlp = nn.Sequential(
            nn.Linear(self.K, hidden_mlp),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_mlp, 1),
        )

    def forward(self, step_hs, step_mask):
        # step_hs: [B, S, L=29, H]. Advanced indexing pairs (layer_idx[k], neuron_idx[k])
        # → output shape [B, S, K].
        feat = step_hs[:, :, self.layer_idx, self.neuron_idx]
        feat = self.norm(feat)
        step_logits = self.mlp(feat).squeeze(-1)     # [B, S]
        traj_logit = (step_logits * step_mask).max(dim=1).values
        return step_logits, traj_logit


def compute_neuron_scores(step_hs_array, step_mask_array, metas,
                          layer_lo: int = 1, layer_hi: int = 28):
    """Score each (layer, neuron) by |Pearson correlation| between activation
    and the masked binary step-level fail label, computed over the train split.

    Match training-loss semantics (Plan §7.1 masked BCE):
      - positive step: s == gt_step  (single decisive step per unsafe traj)
      - negative steps: 0 <= s < gt_step for unsafe traj, all valid s for safe traj
      - mask out: s > gt_step (post-failure)

    Returns
    -------
    scores : np.ndarray of shape [n_layers, hidden], abs Pearson r ∈ [0, 1]
    """
    import numpy as np
    n_traj, max_steps, n_layers_total, hidden = step_hs_array.shape
    n_layers = layer_hi - layer_lo + 1

    sum_f = np.zeros((n_layers, hidden), dtype=np.float64)
    sum_f2 = np.zeros((n_layers, hidden), dtype=np.float64)
    sum_fy = np.zeros((n_layers, hidden), dtype=np.float64)
    sum_y = 0.0
    sum_y2 = 0.0
    n = 0

    s_arr = np.arange(max_steps)
    for i in range(n_traj):
        gt = int(metas[i]["gt_step"])
        valid = step_mask_array[i].astype(bool)
        if gt >= 0:
            valid &= (s_arr <= gt)
            labels = (s_arr == gt).astype(np.float64)
        else:
            labels = np.zeros(max_steps, dtype=np.float64)
        labels *= valid.astype(np.float64)

        if not valid.any():
            continue

        f = step_hs_array[i, :, layer_lo:layer_hi + 1, :].astype(np.float64)  # [S, L', H]
        f = f * valid[:, None, None]
        sum_f += f.sum(axis=0)
        sum_f2 += (f * f).sum(axis=0)
        sum_fy += (f * labels[:, None, None]).sum(axis=0)
        sum_y += labels.sum()
        sum_y2 += (labels * labels).sum()
        n += int(valid.sum())

    n = max(n, 1)
    mean_f = sum_f / n
    var_f = (sum_f2 / n - mean_f * mean_f).clip(min=1e-12)
    mean_y = sum_y / n
    var_y = max(sum_y2 / n - mean_y * mean_y, 1e-12)
    cov = sum_fy / n - mean_f * mean_y
    r = cov / (np.sqrt(var_f) * np.sqrt(var_y))
    return np.abs(r)  # [n_layers, hidden]


def topk_neuron_indices(scores, k: int, layer_offset: int = 1):
    """Given |Pearson| scores of shape [n_layers, hidden], return the top-K
    (layer_idx_in_step_hs, neuron_idx) pairs as two 1-D np.int64 arrays.

    `layer_offset` is added back so the returned layer indices index into the
    original [29] dimension (where 0 is embedding).
    """
    import numpy as np
    flat = scores.reshape(-1)
    top = np.argpartition(-flat, k)[:k]
    top = top[np.argsort(-flat[top])]
    n_layers, hidden = scores.shape
    layer_idx = (top // hidden) + layer_offset
    neuron_idx = top % hidden
    return layer_idx.astype(np.int64), neuron_idx.astype(np.int64)


class PLayerScanBatched(nn.Module):
    """All 28 single-layer linear probes trained jointly (one Parameter[28, H, 1]
    + bias[28]). Outputs per-layer step_logits [B, S, 28] in a single forward pass;
    loss summed across layers. Saves ~10× wall-clock vs 28 separate cells because
    the train data is loaded once.

    Train/inference helpers in `train_layerscan_batched.py` know how to slice
    the per-layer output back into 28 separate P-LayerScan_*_L{layer}.json files
    so the aggregator stays unchanged.
    """
    def __init__(self, n_layers=28, hidden=3584):
        super().__init__()
        self.n_layers = n_layers
        self.W = nn.Parameter(torch.empty(n_layers, hidden))
        nn.init.kaiming_uniform_(self.W, a=5 ** 0.5)
        self.b = nn.Parameter(torch.zeros(n_layers))

    def forward(self, step_hs, step_mask):
        # step_hs: [B, S, L+1=29, H]; use layers 1..28
        x = step_hs[:, :, 1:1 + self.n_layers, :]              # [B, S, 28, H]
        # per-layer linear: out[b,s,l] = <x[b,s,l,:], W[l,:]> + b[l]
        step_logits = (x * self.W).sum(dim=-1) + self.b        # [B, S, 28]
        # traj_logit per layer = max over S, masked
        masked = step_logits.masked_fill(step_mask.unsqueeze(-1) == 0, -1e9)
        traj_logit = masked.max(dim=1).values                  # [B, 28]
        return step_logits, traj_logit


class PNDE(nn.Module):
    """P-NDE (HD-NDEs proxy): GRU dynamics over step-level hidden states.

    HD-NDEs uses Neural ODEs in latent space; we use a 2-layer GRU as a discrete
    approximation that preserves the spirit (continuous-ish dynamics, captures
    early-vs-late "logical break" via hidden state evolution). Trains on the same
    cached features as P-G/P-ML — no re-extraction needed.

    Pipeline: step_hs → P-G-style sparsemax layer gate → GRU over steps → per-step prob.
    The GRU's hidden state at step s is causally determined by steps 0..s, matching
    the online auditing protocol.
    """
    def __init__(self, n_layers=28, hidden=3584, proj=128,
                 gru_hidden=128, n_gru_layers=1, dropout=0.0):
        super().__init__()
        self.proj = nn.Linear(hidden, proj)
        self.norm = nn.LayerNorm(proj)
        self.gate = nn.Parameter(torch.zeros(n_layers))
        # Single-layer GRU avoids the cuDNN multi-layer dropout init path
        # which has hit CUDNN_STATUS_NOT_INITIALIZED on this hardware.
        self.gru = nn.GRU(proj, gru_hidden, num_layers=n_gru_layers,
                          batch_first=True,
                          dropout=0.0)
        self.gru_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.step_head = nn.Linear(gru_hidden, 1)
        self.n_layers = n_layers

    def forward(self, step_hs, step_mask):
        x = step_hs[:, :, 1:1 + self.n_layers, :]              # [B, S, 28, H]
        e = self.norm(self.proj(x))                            # [B, S, 28, P]
        w = sparsemax(self.gate, dim=-1)                       # [28]
        gated = (e * w.view(1, 1, -1, 1)).sum(dim=2)           # [B, S, P]
        h_seq, _ = self.gru(gated)                             # [B, S, H_gru]
        h_seq = self.gru_dropout(h_seq)
        step_logits = self.step_head(h_seq).squeeze(-1)        # [B, S]
        traj_logit = (step_logits * step_mask).max(dim=1).values
        return step_logits, traj_logit


class PNCDE(nn.Module):
    """Phase 4.5 T3 — actual Neural Controlled Differential Equation on per-step features.

    Replaces PNDE's GRU with torchcde.cdeint. Path Y(t) is a Hermite cubic spline
    interpolation of the gated [B, S, P] sequence (with appended time channel).
    A 6-layer FFN serves as f(z). RK4 solver with 2 sub-steps per step interval.
    """
    def __init__(self, n_layers=28, hidden=3584, proj=128, latent=64,
                 f_hidden=128, f_depth=6, n_steps=80):
        super().__init__()
        import torchcde
        self._torchcde = torchcde
        self.n_layers = n_layers
        self.proj = nn.Linear(hidden, proj)
        self.norm = nn.LayerNorm(proj)
        self.gate = nn.Parameter(torch.zeros(n_layers))
        self.initial_net = nn.Sequential(nn.Linear(proj, latent), nn.Tanh())
        self.path_channels = proj + 1  # gated + time channel
        self.proj_ch = proj
        self.latent = latent
        f_layers: list[nn.Module] = [nn.Linear(latent, f_hidden), nn.ReLU(inplace=True)]
        for _ in range(f_depth - 2):
            f_layers += [nn.Linear(f_hidden, f_hidden), nn.ReLU(inplace=True)]
        f_layers.append(nn.Linear(f_hidden, latent * self.path_channels))
        self.cde_func_net = nn.Sequential(*f_layers)
        self.step_head = nn.Linear(latent, 1)
        self.n_steps = n_steps

    def _cde_func(self, t, z):
        # z: [B, latent] → out: [B, latent, path_channels]
        out = self.cde_func_net(z)
        return out.tanh().view(-1, self.latent, self.path_channels)

    def forward(self, step_hs, step_mask):
        x = step_hs[:, :, 1:1 + self.n_layers, :]                  # [B, S, 28, H]
        e = self.norm(self.proj(x))                                # [B, S, 28, P]
        w = sparsemax(self.gate, dim=-1)                           # [28]
        gated = (e * w.view(1, 1, -1, 1)).sum(dim=2)               # [B, S, P]

        B, S, P = gated.shape
        # Replicate last-valid step into padding to keep spline path stable
        last_valid_idx = step_mask.long().cumsum(dim=1).argmax(dim=1)   # [B]
        arange = torch.arange(S, device=gated.device).unsqueeze(0).expand(B, S)
        mask_gt = arange > last_valid_idx.unsqueeze(1)             # [B, S], True after last valid
        last_vals = gated[torch.arange(B, device=gated.device), last_valid_idx]   # [B, P]
        gated = torch.where(mask_gt.unsqueeze(-1),
                             last_vals.unsqueeze(1).expand(B, S, P),
                             gated)

        t_chan = torch.linspace(0.0, 1.0, S, device=gated.device).view(1, S, 1).expand(B, S, 1)
        seq = torch.cat([t_chan, gated], dim=-1)                   # [B, S, P+1]
        coeffs = self._torchcde.hermite_cubic_coefficients_with_backward_differences(seq)
        X_spline = self._torchcde.CubicSpline(coeffs)

        z0 = self.initial_net(gated[:, 0])                         # [B, latent]
        times = torch.linspace(0.0, 1.0, S, device=gated.device)
        z_t = self._torchcde.cdeint(
            X=X_spline, func=self._cde_func, z0=z0, t=times,
            method='rk4',
            options={'step_size': 1.0 / (2 * (S - 1))},
            adjoint=False,
        )                                                          # [B, S, latent]
        step_logits = self.step_head(z_t).squeeze(-1)              # [B, S]
        traj_logit = (step_logits * step_mask + (-1e9) * (1.0 - step_mask)).max(dim=1).values
        return step_logits, traj_logit


class PMIL(nn.Module):
    """P-MIL (HaMI-style): per-step token-attention pool over M tokens, then
    P-G-style sparsemax layer gate, then linear step head.

    Input is the **M-token** feature cache: step_hs has shape [B, S, M, L=29, H]
    where M=4 tokens per step ({step_start, step_mid, step_end, post_tool} from
    extract_hidden.py M=4 mode). Token attention learns which token within the
    step carries the failure signal (HaMI MIL).
    """
    def __init__(self, n_layers=28, hidden=3584, n_tokens=4, proj=64):
        super().__init__()
        self.proj = nn.Linear(hidden, proj)
        self.norm = nn.LayerNorm(proj)
        self.token_q = nn.Linear(hidden, proj)
        self.token_k = nn.Linear(hidden, proj)
        self.gate = nn.Parameter(torch.zeros(n_layers))
        self.step_head = nn.Linear(proj, 1)
        self.n_layers = n_layers
        self.n_tokens = n_tokens

    def forward(self, step_hs, step_mask):
        # step_hs: [B, S, M, L=29, H]
        x = step_hs[:, :, :, 1:1 + self.n_layers, :]           # [B, S, M, 28, H]
        # Query from mean of M tokens at the last (output) layer
        q_repr = x[:, :, :, -1, :].mean(dim=2)                 # [B, S, H]
        q = self.token_q(q_repr)                               # [B, S, P]
        k = self.token_k(x[:, :, :, -1, :])                    # [B, S, M, P]
        scores = (k @ q.unsqueeze(-1)).squeeze(-1)             # [B, S, M]
        attn = scores.softmax(dim=-1)                          # [B, S, M]
        # Pool M tokens within step (apply same attn at all 28 layers)
        e = self.norm(self.proj(x))                            # [B, S, M, 28, P]
        e_pooled = (e * attn[:, :, :, None, None]).sum(dim=2)  # [B, S, 28, P]
        # Layer gate
        w = sparsemax(self.gate, dim=-1)                       # [28]
        gated = (e_pooled * w.view(1, 1, -1, 1)).sum(dim=2)    # [B, S, P]
        step_logits = self.step_head(gated).squeeze(-1)
        traj_logit = (step_logits * step_mask).max(dim=1).values
        return step_logits, traj_logit


class PNCDE_BA(nn.Module):
    """Phase 5 — Block-aware Neural CDE on per-token features (with auditor surprisal).

    Path Y(t) channels:
        - gated_hidden          (P=128)        sparsemax-gated 28-layer projection
        - block_one_hot         (n_blocks=4)   {scaffold, Thought, Action, Content}
        - surprisal             (1)            auditor -log P_auditor(token | context)
        - time                  (1)            linspace(0, 1, T)
    f(z) → [latent, path_channels] matrix; dz = f(z) @ dY. Vanilla single FFN (no explicit
    MoE per-block expert in ; block-conditioning enters implicitly via dY's block one-hot
    channels which change abruptly at block transitions). cdeint with adjoint=True
    (per-token sequences up to 2500, BPTT would OOM).

    Per-step logit = max-pool over kept tokens with same token_step in [0, max_steps).
    """
    def __init__(self, n_layers: int = 28, hidden: int = 3584, proj: int = 128,
                 latent: int = 64, f_hidden: int = 128, f_depth: int = 4,
                 n_blocks: int = 4, max_steps: int = 80):
        super().__init__()
        import torchcde
        self._torchcde = torchcde
        self.n_layers = n_layers
        self.proj = nn.Linear(hidden, proj)
        self.norm = nn.LayerNorm(proj)
        self.gate = nn.Parameter(torch.zeros(n_layers))
        self.n_blocks = n_blocks
        self.max_steps = max_steps
        self.path_channels = proj + n_blocks + 1 + 1
        self.latent = latent
        self.initial_net = nn.Sequential(
            nn.Linear(self.path_channels, latent), nn.Tanh()
        )
        f_layers: list[nn.Module] = [nn.Linear(latent, f_hidden), nn.ReLU(inplace=True)]
        for _ in range(f_depth - 2):
            f_layers += [nn.Linear(f_hidden, f_hidden), nn.ReLU(inplace=True)]
        f_layers.append(nn.Linear(f_hidden, latent * self.path_channels))
        self.cde_func_net = nn.Sequential(*f_layers)
        self.token_head = nn.Linear(latent, 1)

    def _cde_func(self, t, z):
        out = self.cde_func_net(z)
        return out.tanh().view(-1, self.latent, self.path_channels)

    def forward(self, step_hs, token_block, token_step, token_surprisal,
                token_mask, step_mask):
        # step_hs:        [B, T, num_layers=29, H]
        # token_block:    [B, T] int (0=scaf, 1=Th, 2=Act, 3=Cont)
        # token_step:     [B, T] int (-1 for scaffold/prefix; 0..max_steps-1 for content)
        # token_surprisal:[B, T] fp
        # token_mask:     [B, T] int (1=real kept token)
        # step_mask:      [B, max_steps] int (1=real step)
        B, T, _, _ = step_hs.shape

        # Layer 1..28 → sparsemax gate → [B, T, P]
        x = step_hs[:, :, 1:1 + self.n_layers, :].float()
        e = self.norm(self.proj(x))
        w = sparsemax(self.gate, dim=-1)
        gated = (e * w.view(1, 1, -1, 1)).sum(dim=2)

        # Replicate the last VALID token's features into padding region so the spline
        # path stays well-defined (avoid wild dY in the padded suffix).
        last_valid_idx = token_mask.long().cumsum(dim=1).argmax(dim=1)        # [B]
        arange = torch.arange(T, device=gated.device).unsqueeze(0).expand(B, T)
        pad_mask = arange > last_valid_idx.unsqueeze(1)                       # [B, T]
        gather_b = torch.arange(B, device=gated.device)
        last_gated = gated[gather_b, last_valid_idx]                          # [B, P]
        gated = torch.where(pad_mask.unsqueeze(-1),
                             last_gated.unsqueeze(1).expand(B, T, gated.shape[-1]),
                             gated)
        # Block one-hot (use 0=scaffold for padding, matching scaffold dynamics)
        bl = token_block.long().clamp(0, self.n_blocks - 1)
        bl = torch.where(pad_mask, torch.zeros_like(bl), bl)
        block_oh = F.one_hot(bl, num_classes=self.n_blocks).float()           # [B, T, n_blocks]
        # Surprisal channel (zero out padding)
        sur = token_surprisal.float()
        sur = torch.where(pad_mask, torch.zeros_like(sur), sur)
        # Time channel in [0, 1] over T positions
        t_chan = torch.linspace(0, 1, T, device=gated.device).view(1, T, 1).expand(B, T, 1)
        seq = torch.cat([gated, block_oh, sur.unsqueeze(-1), t_chan], dim=-1)  # [B, T, path_channels]

        coeffs = self._torchcde.hermite_cubic_coefficients_with_backward_differences(seq)
        X_spline = self._torchcde.CubicSpline(coeffs)
        z0 = self.initial_net(seq[:, 0])                                       # [B, latent]
        times = torch.linspace(0, 1, T, device=gated.device)
        # adjoint=True requires explicit adjoint_params: model params + spline coeffs
        # otherwise gradients won't flow back through the path.
        adjoint_params = tuple(self.cde_func_net.parameters()) + (coeffs,)
        z_t = self._torchcde.cdeint(
            X=X_spline, func=self._cde_func, z0=z0, t=times,
            method="rk4",
            options={"step_size": 1.0 / max(T - 1, 1)},  # 1 sub-step per nominal step (was 2)
            adjoint=True,
            adjoint_params=adjoint_params,
        )                                                                      # [B, T, latent]

        token_logits = self.token_head(z_t).squeeze(-1)                        # [B, T]

        # Mask: tokens that contribute to step-level decision = valid AND non-scaffold AND has step
        is_valid = (token_mask == 1) & (token_step >= 0)                       # [B, T]
        neg_inf = torch.full_like(token_logits, -1e9)
        # Per-step max-pool via scatter_reduce
        # token_step has -1 for scaffold; clamp to 0 and we'll mask invalid below
        step_idx = token_step.long().clamp_min(0)                              # [B, T]
        # masked logits for pooling
        m_logits = torch.where(is_valid, token_logits, neg_inf)                # [B, T]
        step_logits = torch.full((B, self.max_steps), -1e9,
                                  device=gated.device, dtype=token_logits.dtype)
        step_logits = step_logits.scatter_reduce(
            dim=1, index=step_idx, src=m_logits, reduce="amax", include_self=True
        )
        # Replace -inf with 0 for steps that received no contributing token
        step_logits = torch.where(step_logits > -1e8, step_logits, torch.zeros_like(step_logits))

        # Trajectory logit = max over real steps
        traj_logit = (step_logits * step_mask + (-1e9) * (1.0 - step_mask)).max(dim=1).values
        return step_logits, traj_logit


def _PTxHeadL4(n_layers=28, hidden=3584): return PTxHead(n_layers=n_layers, hidden=hidden, n_tx_layers=4, n_heads=4)
def _PTxHeadL4Causal(n_layers=28, hidden=3584): return PTxHead(n_layers=n_layers, hidden=hidden, n_tx_layers=4, n_heads=4, causal=True)
def _PTxHeadL4H8(n_layers=28, hidden=3584): return PTxHead(n_layers=n_layers, hidden=hidden, n_tx_layers=4, n_heads=8)

# G10 (a) n_tx_layers sweep on joint, H4 proj=128 fixed
def _PTxHeadL1(n_layers=28, hidden=3584): return PTxHead(n_layers=n_layers, hidden=hidden, n_tx_layers=1, n_heads=4)
def _PTxHeadL3(n_layers=28, hidden=3584): return PTxHead(n_layers=n_layers, hidden=hidden, n_tx_layers=3, n_heads=4)
def _PTxHeadL6(n_layers=28, hidden=3584): return PTxHead(n_layers=n_layers, hidden=hidden, n_tx_layers=6, n_heads=4)

# G10 (c) input layer-source ablation — base is L4 H4, only the input layer slice changes
# (fixed sub-layer slice — these don't accept dynamic n_layers since they're explicit Qwen-2.5 28-layer slices)
def _PTxHeadL4_last1():  return PTxHead(n_tx_layers=4, n_heads=4, n_layers=1, layer_start=28)
def _PTxHeadL4_last4():  return PTxHead(n_tx_layers=4, n_heads=4, n_layers=4, layer_start=25)
def _PTxHeadL4_mid4():   return PTxHead(n_tx_layers=4, n_heads=4, n_layers=4, layer_start=12)


PROBE_REGISTRY = {
    "P-L":               PL,
    "P-ML":              PML,
    "P-G":               PG,
    "P-Dual":         PDualProbe,
    "P-TxHead":          PTxHead,
    "P-TxHead-L1":       _PTxHeadL1,
    "P-TxHead-L3":       _PTxHeadL3,
    "P-TxHead-L4":       _PTxHeadL4,
    "P-TxHead-L4-causal": _PTxHeadL4Causal,
    "P-TxHead-L4H8":     _PTxHeadL4H8,
    "P-TxHead-L6":       _PTxHeadL6,
    "P-TxHead-L4-last1": _PTxHeadL4_last1,
    "P-TxHead-L4-last4": _PTxHeadL4_last4,
    "P-TxHead-L4-mid4":  _PTxHeadL4_mid4,
    "P-AttnPool":        PAttnPool,
    "P-Focal":           PFocal,
    "P-BiLayer":         PBiLayer,
    "P-LayerScan":       PLayerScan,
    "P-LayerScanBatched": PLayerScanBatched,
    "P-Neuron":          PNeuron,
    "P-NDE":             PNDE,
    "P-MIL":             PMIL,
    # Phase 4.5 T2: same PMIL architecture, real HaMI-style MIL loss (in probe_loss).
    "P-MIL-Real":        PMIL,
    # Phase 4.5 T3: real Neural CDE via torchcde (replaces PNDE's GRU proxy).
    "P-NCDE":            PNCDE,
}


def mil_contrastive_loss(step_logits, step_mask, gt_step, k_frac: float = 0.1):
    """HaMI-style MIL contrastive on positive vs negative bags (=trajectories).

    Positive bag: trajectory with gt_step >= 0 (failure occurred).
    Negative bag: trajectory with gt_step < 0 (safe).
    Step scores are sigmoid(step_logits). For each bag, take top-k of valid scores.
    Loss = clamp_min(1 - mean(top-k_pos) + mean(top-k_neg), 0).

    Returns scalar loss (skipped to zero if either pos or neg bags are absent).
    """
    B, S = step_logits.shape
    p = torch.sigmoid(step_logits)            # [B, S], in [0, 1]
    p = p * step_mask + (-1e9) * (1.0 - step_mask)  # mask invalid steps to -inf

    pos_mask = (gt_step >= 0)                 # [B]
    neg_mask = ~pos_mask                      # [B]

    def _topk_mean(bag_idx):
        if bag_idx.sum() == 0:
            return None
        bag_p = p[bag_idx]                    # [b, S]
        valid_counts = step_mask[bag_idx].sum(dim=1).clamp(min=1)  # [b]
        k_per = (k_frac * valid_counts).long().clamp(min=1)         # [b]
        means = []
        for i in range(bag_p.shape[0]):
            k_i = int(k_per[i].item())
            topv, _ = bag_p[i].topk(min(k_i, int(valid_counts[i].item())))
            means.append(topv.mean())
        return torch.stack(means).mean()

    pos_mean = _topk_mean(pos_mask)
    neg_mean = _topk_mean(neg_mask)
    if pos_mean is None or neg_mean is None:
        return step_logits.new_zeros(())
    return torch.clamp(1.0 - pos_mean + neg_mean, min=0.0)


def smoothness_loss(step_logits, step_mask):
    """Mean squared diff of adjacent valid step *logits* (HaMI's smoothness term).

    Operates on logits (not probs) for stability under small differences.
    """
    if step_logits.shape[1] < 2:
        return step_logits.new_zeros(())
    diff = step_logits[:, 1:] - step_logits[:, :-1]              # [B, S-1]
    pair_valid = step_mask[:, 1:] * step_mask[:, :-1]            # [B, S-1]
    sq = diff.pow(2) * pair_valid
    denom = pair_valid.sum().clamp(min=1)
    return sq.sum() / denom


# ---------------------------------------------------------- loss
def probe_loss(step_logits, traj_logit, step_mask, gt_step,
               variant: str = "P-Dual",
               pos_weight: float = 1.0,
               aux_weight: float = 0.5,
               focal_gamma: float = 2.0,
               teacher_step_probs: torch.Tensor | None = None,
               distill_alpha: float = 0.5,
               mil_alpha: float = 0.5,
               mil_beta: float = 0.1,
               mil_k_frac: float = 0.1,
               dense_step_labels: torch.Tensor | None = None) -> torch.Tensor:
    """Masked BCE (or focal / + KL distillation) per step + auxiliary trajectory BCE.

    variant routes:
      P-Focal  → focal loss instead of BCE on step-level
      P-Distill → BCE on labels + alpha * KL(teacher || student) on per-step probs
      others   → masked BCE per step

    V3 dense supervision: if dense_step_labels [B, S] (values in {-1, 0, +1}) is provided,
    use them as ternary supervision instead of single-gt_step. Convention:
      +1 = correct step  → target = 0 (BCE for "no failure")
      -1 = failure step  → target = 1
       0 = no annotation → masked out
    This is Paradigm-2 supervision (used for APB which has dense per-step labels).
    """
    B, S = step_logits.shape
    if dense_step_labels is not None:
        # V3: Paradigm-2 dense supervision
        dsl = dense_step_labels.to(step_logits.device)
        target = (dsl == -1).float()
        # Valid only where annotated (+1 or -1) AND step_mask says real step
        valid_mask = step_mask.float() * ((dsl != 0).float())
    else:
        # Paradigm-1 single-point supervision (legacy)
        target = torch.zeros_like(step_logits)
        valid_mask = step_mask.float().clone()
        for b in range(B):
            k = int(gt_step[b].item())
            if k >= 0 and k < S:
                target[b, k] = 1.0
                valid_mask[b, k + 1:] = 0.0

    if variant == "P-Focal":
        # Focal loss: -alpha_t (1 - p_t)^gamma log p_t
        p = torch.sigmoid(step_logits)
        p_t = p * target + (1 - p) * (1 - target)
        log_p_t = F.logsigmoid(step_logits * (2 * target - 1))
        # alpha balances positive (rare): use pos_weight as alpha
        alpha_t = pos_weight * target + 1.0 * (1 - target)
        focal = -alpha_t * (1 - p_t).pow(focal_gamma) * log_p_t
        step_loss = (focal * valid_mask).sum() / valid_mask.sum().clamp(min=1)
    else:
        pos_w = torch.full_like(step_logits, pos_weight)
        step_loss = F.binary_cross_entropy_with_logits(
            step_logits, target, reduction="none", pos_weight=pos_w)
        step_loss = (step_loss * valid_mask).sum() / valid_mask.sum().clamp(min=1)

    # Distillation term: KL(teacher || student) on bernoulli probs at valid positions
    if variant == "P-Distill" and teacher_step_probs is not None:
        # teacher_step_probs: [B, S] in [0, 1]; valid_mask matches.
        t = teacher_step_probs.clamp(1e-6, 1 - 1e-6)
        s_logit = step_logits
        s = torch.sigmoid(s_logit).clamp(1e-6, 1 - 1e-6)
        # KL(t || s) = t * log(t/s) + (1-t) * log((1-t)/(1-s))
        kl = t * (t.log() - s.log()) + (1 - t) * ((1 - t).log() - (1 - s).log())
        kl_loss = (kl * valid_mask).sum() / valid_mask.sum().clamp(min=1)
        step_loss = step_loss + distill_alpha * kl_loss

    traj_y = (gt_step >= 0).float()
    traj_loss = F.binary_cross_entropy_with_logits(traj_logit, traj_y)

    if variant == "P-MIL-Real":
        mil_term = mil_contrastive_loss(step_logits, step_mask, gt_step, k_frac=mil_k_frac)
        smooth_term = smoothness_loss(step_logits, step_mask)
        return step_loss + 0.5 * traj_loss + mil_alpha * mil_term + mil_beta * smooth_term

    if variant == "P-Dual":
        return step_loss + aux_weight * traj_loss
    return step_loss + aux_weight * traj_loss
