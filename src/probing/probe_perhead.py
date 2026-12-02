"""Phase 7 — per-(layer, head) probe ladder.

All three designs operate on per-head value features of shape
    step_hs : float16[N, max_steps, n_layers=28, n_heads=28, head_dim=128]
which is the *input* to each transformer layer's self_attn.o_proj
(i.e. concat per-head values BEFORE the o_proj). Linear-probe equivalence
to per-head residual contribution `W_o_h @ value_h ∈ R^3584` is preserved
(see extract_hidden_perhead.py header comment).

Designs
-------
A (PerHead-Sparsemax-Joint):
    Per-(layer, head) scalar score z_{l,h}[t] = <w_{l,h}, x_{l,h}[t]>.
    Sparsemax gate g over all 784 (l, h) entries (trained jointly with w).
    Step logit = sum_{l, h} g_{l,h} * z_{l,h} + b.
    Trainable params: 28 * 28 * 128 (w) + 784 (gate) + 1 (b) = 101,137.

B (PerHead-ITI-TopK):
    784 independent per-(layer, head) binary linear probes trained separately
    (one batched call per epoch produces 784 logits per step). Post-hoc top-K
    selection by val Exact-F1 (or AUROC); ensemble = uniform mean of top-K
    sigmoids. K is a hyper-param (typically 16, 32, 48 — ITI uses 48).

C (PerHead-MassMean-Fusion):
    Zero-param closed-form per-head direction: mu_pos - mu_neg over training
    steps (mass-mean shift, ITI's strongest probe direction). Score = projection
    of x_{l,h}[t] onto this direction (no learned weights inside heads).
    Then a *learned* sparsemax fusion gate over 784 entries — same as Design A
    but with the per-head weight vector frozen to the mass-mean direction.
    Trainable params: 784 (gate) + 1 (b) = 785.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Re-use the sparsemax from the main ladder for consistency
import sys
sys.path.insert(0, "src")
from probing.probe_models import sparsemax  # noqa: E402


# ============================================================ Design A
class PerHeadSparsemaxJoint(nn.Module):
    """Design A: 784 per-head linear scores fused by a single sparsemax gate.

    Forward
    -------
    step_hs : [B, S, L=28, H=28, D=128]
    step_mask : [B, S]
    Returns step_logits [B, S], traj_logit [B] = max_s step_logits (masked).
    """
    def __init__(self, n_layers: int = 28, n_heads: int = 28, head_dim: int = 128,
                 normalize: bool = True):
        super().__init__()
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = head_dim
        # Per-(layer, head) weight: [L, H, D] = [28, 28, 128]
        self.W = nn.Parameter(torch.empty(n_layers, n_heads, head_dim))
        nn.init.kaiming_uniform_(self.W, a=5 ** 0.5)
        # Sparsemax gate over the 784 (layer, head) entries
        self.gate = nn.Parameter(torch.zeros(n_layers * n_heads))
        self.bias = nn.Parameter(torch.zeros(1))
        self.normalize = normalize
        if normalize:
            self.norm = nn.LayerNorm(head_dim)

    def forward(self, step_hs: torch.Tensor, step_mask: torch.Tensor):
        # step_hs: [B, S, L, H, D]
        x = step_hs
        if self.normalize:
            x = self.norm(x)
        # Per-(l, h) inner product: z[b, s, l, h] = sum_d x * W
        # einsum: 'bslhd,lhd->bslh'
        z = torch.einsum('bslhd,lhd->bslh', x, self.W)               # [B, S, L, H]
        z_flat = z.flatten(2, 3)                                     # [B, S, L*H]
        g = sparsemax(self.gate, dim=-1)                             # [L*H]
        step_logits = (z_flat * g).sum(dim=-1) + self.bias.squeeze() # [B, S]
        # Masked traj logit = max over valid steps
        masked = step_logits * step_mask + (-1e9) * (1.0 - step_mask)
        traj_logit = masked.max(dim=1).values                        # [B]
        return step_logits, traj_logit


# ============================================================ Design B
class PerHeadAllProbes(nn.Module):
    """Training-side model for Design B: 784 INDEPENDENT linear probes.

    Each (l, h) head has its own w_{l,h} ∈ R^128 and b_{l,h}. The loss in
    `probe_loss_perhead_allprobes` is the *sum* of 784 independent BCE losses
    so each probe is trained as if alone. At inference, expose the per-head
    sigmoid scores so a post-hoc selector can pick the top-K.

    Returns
    -------
    step_logits_all : [B, S, L, H]    per-(l, h) raw logit
    traj_logit_all  : [B, L, H]       per-(l, h) max over valid steps
    """
    def __init__(self, n_layers: int = 28, n_heads: int = 28, head_dim: int = 128,
                 normalize: bool = True):
        super().__init__()
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.W = nn.Parameter(torch.empty(n_layers, n_heads, head_dim))
        nn.init.kaiming_uniform_(self.W, a=5 ** 0.5)
        self.b = nn.Parameter(torch.zeros(n_layers, n_heads))
        self.normalize = normalize
        if normalize:
            self.norm = nn.LayerNorm(head_dim)

    def forward(self, step_hs: torch.Tensor, step_mask: torch.Tensor):
        x = step_hs
        if self.normalize:
            x = self.norm(x)
        z = torch.einsum('bslhd,lhd->bslh', x, self.W) + self.b      # [B, S, L, H]
        masked = z * step_mask.unsqueeze(-1).unsqueeze(-1) + \
                 (-1e9) * (1.0 - step_mask.unsqueeze(-1).unsqueeze(-1))
        traj_per_head = masked.max(dim=1).values                     # [B, L, H]
        return z, traj_per_head


def perhead_allprobes_loss(z: torch.Tensor, traj_per_head: torch.Tensor,
                            step_mask: torch.Tensor, gt_step: torch.Tensor,
                            pos_weight: float = 2.0,
                            aux_weight: float = 0.5) -> torch.Tensor:
    """Sum BCE over 784 independent probes (step-level masked BCE + traj BCE)."""
    B, S, L, H = z.shape
    # Build per-step target [B, S] (Paradigm-1 single-point)
    target = torch.zeros(B, S, device=z.device)
    valid = step_mask.float().clone()
    for b in range(B):
        k = int(gt_step[b].item())
        if k >= 0 and k < S:
            target[b, k] = 1.0
            valid[b, k + 1:] = 0.0
    # Broadcast target & mask to [B, S, L, H]
    tgt = target.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, L, H)
    vm  = valid.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, L, H)
    pw  = torch.full_like(z, pos_weight)
    bce_step = F.binary_cross_entropy_with_logits(z, tgt, reduction="none", pos_weight=pw)
    step_loss = (bce_step * vm).sum() / vm.sum().clamp(min=1)
    # Trajectory loss (max-pool over valid steps already in traj_per_head)
    traj_y = (gt_step >= 0).float().unsqueeze(-1).unsqueeze(-1).expand_as(traj_per_head)
    traj_loss = F.binary_cross_entropy_with_logits(traj_per_head, traj_y)
    return step_loss + aux_weight * traj_loss


# ============================================================ Design C
class PerHeadMassMeanFusion(nn.Module):
    """Design C: per-head direction is FROZEN to mass-mean shift (mu_pos - mu_neg).

    The only trainable parameter is the 784-dim sparsemax fusion gate (+ bias).
    `compute_mass_mean_directions` (below) precomputes the directions from
    the train split and the model is initialized with them.
    """
    def __init__(self, directions: torch.Tensor,
                 normalize_input: bool = True,
                 normalize_dir: bool = True):
        super().__init__()
        # directions: [L, H, D]
        assert directions.ndim == 3
        self.n_layers, self.n_heads, self.head_dim = directions.shape
        if normalize_dir:
            # Unit-normalize each per-head direction so dot product is a cosine score
            norms = directions.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            directions = directions / norms
        self.register_buffer("W", directions.clone())                  # frozen
        self.gate = nn.Parameter(torch.zeros(self.n_layers * self.n_heads))
        self.bias = nn.Parameter(torch.zeros(1))
        self.scale = nn.Parameter(torch.ones(1))                       # learnable scalar gain
        self.normalize_input = normalize_input
        if normalize_input:
            self.norm = nn.LayerNorm(self.head_dim)

    def forward(self, step_hs: torch.Tensor, step_mask: torch.Tensor):
        x = step_hs
        if self.normalize_input:
            x = self.norm(x)
        z = torch.einsum('bslhd,lhd->bslh', x, self.W)               # [B, S, L, H]
        z_flat = z.flatten(2, 3)                                     # [B, S, L*H]
        g = sparsemax(self.gate, dim=-1)
        step_logits = self.scale * (z_flat * g).sum(dim=-1) + self.bias.squeeze()
        masked = step_logits * step_mask + (-1e9) * (1.0 - step_mask)
        traj_logit = masked.max(dim=1).values
        return step_logits, traj_logit


def compute_mass_mean_directions(step_hs: np.ndarray, step_mask: np.ndarray,
                                  metas: list[dict]) -> np.ndarray:
    """ITI mass-mean shift per (layer, head).

    Build per-(l, h) direction = mean(x | y=1) - mean(x | y=0) using the same
    Paradigm-1 label semantics as compute_neuron_scores:
      - positive: s == gt_step (decisive failure step)  for unsafe trajs
      - negative: 0 <= s < gt_step                       for unsafe trajs
                  all valid s                            for safe trajs
      - excluded: s > gt_step (post-failure)
    """
    N, S, L, H, D = step_hs.shape
    sum_pos = np.zeros((L, H, D), dtype=np.float64); n_pos = 0
    sum_neg = np.zeros((L, H, D), dtype=np.float64); n_neg = 0
    s_arr = np.arange(S)
    for i in range(N):
        gt = int(metas[i]["gt_step"])
        valid = step_mask[i].astype(bool)
        if gt >= 0:
            valid &= (s_arr <= gt)
            pos_idx = (s_arr == gt) & valid
            neg_idx = (s_arr < gt) & valid
        else:
            pos_idx = np.zeros(S, dtype=bool)
            neg_idx = valid
        if pos_idx.any():
            sum_pos += step_hs[i, pos_idx].astype(np.float64).sum(axis=0)
            n_pos += int(pos_idx.sum())
        if neg_idx.any():
            sum_neg += step_hs[i, neg_idx].astype(np.float64).sum(axis=0)
            n_neg += int(neg_idx.sum())
    mu_pos = sum_pos / max(n_pos, 1)
    mu_neg = sum_neg / max(n_neg, 1)
    direction = mu_pos - mu_neg                                       # [L, H, D]
    return direction.astype(np.float32)


# ============================================================ shared loss
def probe_loss_perhead_step(step_logits: torch.Tensor, traj_logit: torch.Tensor,
                             step_mask: torch.Tensor, gt_step: torch.Tensor,
                             pos_weight: float = 2.0, aux_weight: float = 0.5,
                             dense_step_labels: torch.Tensor | None = None) -> torch.Tensor:
    """Same masked-BCE + traj-BCE shape as probe_loss, but no variant routing.
    Supports Paradigm-1 (single gt_step) and Paradigm-2 (dense labels)."""
    B, S = step_logits.shape
    if dense_step_labels is not None:
        dsl = dense_step_labels.to(step_logits.device)
        target = (dsl == -1).float()
        valid_mask = step_mask.float() * ((dsl != 0).float())
    else:
        target = torch.zeros_like(step_logits)
        valid_mask = step_mask.float().clone()
        for b in range(B):
            k = int(gt_step[b].item())
            if k >= 0 and k < S:
                target[b, k] = 1.0
                valid_mask[b, k + 1:] = 0.0
    pw = torch.full_like(step_logits, pos_weight)
    step_loss = F.binary_cross_entropy_with_logits(
        step_logits, target, reduction="none", pos_weight=pw)
    step_loss = (step_loss * valid_mask).sum() / valid_mask.sum().clamp(min=1)
    traj_y = (gt_step >= 0).float()
    traj_loss = F.binary_cross_entropy_with_logits(traj_logit, traj_y)
    return step_loss + aux_weight * traj_loss
