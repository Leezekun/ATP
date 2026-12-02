"""layer_weighted.py — learned layer-combination heads for the R1 'how to read across the stack' study.

The ladder (all on a frozen LM's per-step all-layer features [B, S, L, H]):
  - single        : one val-selected layer (handled by the per-layer sweep, not here)
  - softmax_lw    : learn α∈R^L, w=softmax(α) → convex combo Σ w_l h_l → [B,S,H] → bare Linear → tags
  - sparsemax_lw  : w=sparsemax(α) (SPARSE convex combo; some layers exactly 0) → Σ w_l h_l → bare Linear → tags
  - concat        : flatten all layers → Linear(L*H, tags)  (the naive high-dim baseline)

softmax/sparsemax heads stay H-dim (clean/efficient, unlike concat's L*H) and the learned weights are interpretable —
sparsemax in particular reports *how many* layers carry the signal (count of non-zero weights).
"""
from __future__ import annotations
import torch
import torch.nn as nn


def sparsemax(z, dim=-1):
    """Closed-form sparsemax (Martins & Astudillo, 2016). Returns a sparse simplex projection of z."""
    z = z - z.max(dim=dim, keepdim=True).values            # shift for numerical stability
    z_sorted, _ = torch.sort(z, dim=dim, descending=True)
    k = torch.arange(1, z.shape[dim] + 1, device=z.device, dtype=z.dtype)
    shape = [1] * z.dim(); shape[dim] = -1
    k = k.view(shape)
    z_cumsum = z_sorted.cumsum(dim) - 1
    support = (1 + k * z_sorted) > z_cumsum                 # which sorted coords are in the support
    k_support = support.sum(dim=dim, keepdim=True).to(z.dtype)
    tau = (z_cumsum.gather(dim, (k_support.long() - 1)) ) / k_support
    return torch.clamp(z - tau, min=0)


class LayerWeightedHead(nn.Module):
    """Per-step bare-linear probe on a LEARNED layer combination.
    mode in {'softmax','sparsemax'}. n_tags = 3 (APB ternary / AF bio_3w) or 2.
    Reads layers step_hs[:, :, layer_start:layer_start+n_layers, :].
    """
    def __init__(self, hidden, n_layers, n_tags=3, mode="softmax", layer_start=1, **kw):
        super().__init__()
        self.n_layers = n_layers
        self.layer_start = layer_start
        self.mode = mode
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))   # one weight per layer, learned
        self.head = nn.Linear(hidden, n_tags)                     # bare linear on the H-dim combo

    def weights(self):
        return torch.softmax(self.layer_logits, 0) if self.mode == "softmax" else sparsemax(self.layer_logits, 0)

    def forward(self, step_hs, step_mask=None):
        x = step_hs[:, :, self.layer_start:self.layer_start + self.n_layers, :]   # [B,S,L,H]
        w = self.weights()                                                        # [L]
        combo = (x * w.view(1, 1, -1, 1)).sum(2)                                  # [B,S,H]
        return self.head(combo)                                                   # [B,S,n_tags]
