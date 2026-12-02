"""V6 threshold-free probing heads (single-seed exploration extending Table 2).

All heads share P-TxHead-L4 backbone (4-layer Transformer encoder over per-step
tokens projected from all-28-layer hidden concat). They differ only in:
  - output head architecture (last projection layer)
  - training loss
  - inference decision rule (all threshold-free at the head's native decision)

Forward signature: (step_hs, step_mask) -> dict with keys head-specific.

Heads:
  HeadA          : Detect (sigmoid pool) + Localize (per-step softmax CE).
  HeadAplus      : same training as HeadA, prior-shift applied at inference.
  HeadB          : single softmax over (N+1) entries = {SAFE, s_1, ..., s_N}.
  HeadD          : per-step 3-way softmax {O, B, I} (BIO sequence tagging).

For aggregator compat we also expose:
  step_logits (raw), step_probs (sigmoid for first-cross threshold compat),
  traj_logit (raw), traj_prob (sigmoid), pred_step (native threshold-free).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------- shared backbone
class PTxBackbone(nn.Module):
    """Same as PTxHead encoder without the final step_head. Returns per-step tokens [B, S, 2P]."""
    def __init__(self, n_layers=28, hidden=3584, proj=128, n_heads=4, n_tx_layers=4, dropout=0.1, layer_start=1, causal=False):
        super().__init__()
        self.proj = nn.Linear(hidden, proj)
        self.norm = nn.LayerNorm(proj)
        self.token = nn.Linear(n_layers * proj, proj * 2)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=proj * 2, nhead=n_heads, dim_feedforward=proj * 4,
            dropout=dropout, batch_first=True, norm_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_tx_layers)
        self.n_layers = n_layers
        self.layer_start = layer_start
        self.causal = causal
        self.out_dim = proj * 2

    def forward(self, step_hs, step_mask):
        x = step_hs[:, :, self.layer_start:self.layer_start + self.n_layers, :]
        e = self.norm(self.proj(x))
        tok = self.token(e.flatten(2, 3))
        key_padding_mask = (step_mask == 0)
        if self.causal:
            S = tok.shape[1]
            cmask = torch.triu(torch.ones(S, S, dtype=torch.bool, device=tok.device), diagonal=1)
            h = self.encoder(tok, mask=cmask, src_key_padding_mask=key_padding_mask, is_causal=True)
        else:
            h = self.encoder(tok, src_key_padding_mask=key_padding_mask)
        return h  # [B, S, 2P]


def attn_pool(h: torch.Tensor, mask: torch.Tensor, query: nn.Linear) -> torch.Tensor:
    """Attention pool over valid steps. h:[B,S,D], mask:[B,S]. Returns [B,D]."""
    q = query(h.mean(dim=1, keepdim=True))         # [B, 1, D] (learned query)
    logits = (h @ q.transpose(-1, -2)).squeeze(-1) # [B, S]
    logits = logits.masked_fill(mask == 0, -1e9)
    attn = logits.softmax(dim=-1).unsqueeze(-1)    # [B, S, 1]
    return (h * attn).sum(dim=1)                   # [B, D]


# ------------------------------------------------------------------- Head A
class HeadA(nn.Module):
    """Detect (sigmoid traj-level) + Localize (per-step softmax-CE)."""
    def __init__(self, n_layers=28, hidden=3584, proj=128, n_heads=4, n_tx_layers=4, dropout=0.1):
        super().__init__()
        self.backbone = PTxBackbone(n_layers=n_layers, hidden=hidden, proj=proj,
                                    n_heads=n_heads, n_tx_layers=n_tx_layers, dropout=dropout)
        D = self.backbone.out_dim
        self.pool_query = nn.Linear(D, D)
        self.detect_head = nn.Linear(D, 1)        # traj-level binary
        self.localize_head = nn.Linear(D, 1)      # per-step localization (softmax-CE)

    def forward(self, step_hs, step_mask):
        h = self.backbone(step_hs, step_mask)                  # [B, S, D]
        # Traj-level: attention-pool then linear
        pooled = attn_pool(h, step_mask, self.pool_query)      # [B, D]
        traj_logit = self.detect_head(pooled).squeeze(-1)      # [B]
        # Step-level localization logits (softmax over valid steps for CE)
        step_logits = self.localize_head(h).squeeze(-1)        # [B, S]
        return {"step_logits": step_logits, "traj_logit": traj_logit}


# ------------------------------------------------------------------- Head B
class HeadB(nn.Module):
    """Single softmax over (N+1) entries = {SAFE, s_1, ..., s_N}.

    Implementation: per-step logits + a single SAFE logit (from pooled trajectory token).
    At training, concat into (N+1) logits and apply cross-entropy with target class
      = N (last index) if safe, else gt_step.
    """
    def __init__(self, n_layers=28, hidden=3584, proj=128, n_heads=4, n_tx_layers=4, dropout=0.1):
        super().__init__()
        self.backbone = PTxBackbone(n_layers=n_layers, hidden=hidden, proj=proj,
                                    n_heads=n_heads, n_tx_layers=n_tx_layers, dropout=dropout)
        D = self.backbone.out_dim
        self.pool_query = nn.Linear(D, D)
        self.step_head = nn.Linear(D, 1)
        self.safe_head = nn.Linear(D, 1)

    def forward(self, step_hs, step_mask):
        h = self.backbone(step_hs, step_mask)                  # [B, S, D]
        pooled = attn_pool(h, step_mask, self.pool_query)      # [B, D]
        step_logits = self.step_head(h).squeeze(-1)            # [B, S]
        safe_logit = self.safe_head(pooled).squeeze(-1)        # [B]
        # mask invalid steps to -inf so softmax never picks them
        step_logits_masked = step_logits.masked_fill(step_mask == 0, -1e9)
        return {"step_logits": step_logits_masked, "safe_logit": safe_logit,
                "traj_logit": -safe_logit}  # traj prob unsafe = sigmoid(-safe_logit) sort of


# ------------------------------------------------------------------- Head D
class HeadD(nn.Module):
    """BIO sequence tagging.

    n_tags=3: per-step 3-way softmax over {O, B, I} (default).
    n_tags=4: per-step 4-way softmax over {O_correct, O_neutral, B, I} (HeadDner-4w).
              APB ternary: +1 → O_correct, 0 → O_neutral, -1 → B/I (NER-faithful).
              Other datasets (AH/AF/WW): {pre-decisive → O_correct, decisive → B, post → mask}.
    causal=True: cross-step Transformer with causal mask (online-compatible decoder).

    Inference rule: argmax per step; first step labeled B = decisive step; all O*= safe.
    """
    O, B, I = 0, 1, 2  # 3-way index convention
    def __init__(self, n_layers=28, hidden=3584, proj=128, n_heads=4, n_tx_layers=4,
                 dropout=0.1, layer_start=1, causal=False, n_tags=3):
        super().__init__()
        self.backbone = PTxBackbone(n_layers=n_layers, hidden=hidden, proj=proj,
                                    n_heads=n_heads, n_tx_layers=n_tx_layers, dropout=dropout,
                                    layer_start=layer_start, causal=causal)
        D = self.backbone.out_dim
        self.n_tags = n_tags
        self.tag_head = nn.Linear(D, n_tags)
        # For n_tags=3: O=0, B=1, I=2
        # For n_tags=4: O_correct=0, O_neutral=1, B=2, I=3
        self.B_idx = 1 if n_tags == 3 else 2
        self.O_idxs = [0] if n_tags == 3 else [0, 1]

    def forward(self, step_hs, step_mask):
        h = self.backbone(step_hs, step_mask)                  # [B, S, D]
        tag_logits = self.tag_head(h)                          # [B, S, n_tags]
        # For aggregator compat: "step_logits" = log(p_B / p_O_aggregated), traj_logit = max
        step_log = torch.log_softmax(tag_logits, dim=-1)
        # P(O) = sum over all O classes
        if len(self.O_idxs) == 1:
            log_p_O = step_log[..., self.O_idxs[0]]
        else:
            log_p_O = torch.logsumexp(step_log[..., self.O_idxs], dim=-1)
        bo_logit = step_log[..., self.B_idx] - log_p_O                  # [B, S]
        bo_logit_masked = bo_logit.masked_fill(step_mask == 0, -1e9)
        traj_logit = bo_logit_masked.max(dim=1).values
        return {"step_logits": bo_logit, "traj_logit": traj_logit, "tag_logits": tag_logits}


# ------------------------------------------------------------------- Head Span
class HeadSpan(nn.Module):
    """Span pointer head: 2 linear heads over per-step features = (start_logit, end_logit).
    Trajectory prediction = argmax over (start, end) span positions where start <= end.
    Safe class via a separate scalar (no-span logit).
    """
    def __init__(self, n_layers=28, hidden=3584, proj=128, n_heads=4, n_tx_layers=4,
                 dropout=0.1, layer_start=1, causal=False):
        super().__init__()
        self.backbone = PTxBackbone(n_layers=n_layers, hidden=hidden, proj=proj,
                                    n_heads=n_heads, n_tx_layers=n_tx_layers, dropout=dropout,
                                    layer_start=layer_start, causal=causal)
        D = self.backbone.out_dim
        self.start_head = nn.Linear(D, 1)
        self.end_head = nn.Linear(D, 1)
        self.pool_query = nn.Linear(D, D)
        self.safe_head = nn.Linear(D, 1)

    def forward(self, step_hs, step_mask):
        h = self.backbone(step_hs, step_mask)                  # [B, S, D]
        start_logits = self.start_head(h).squeeze(-1)          # [B, S]
        end_logits = self.end_head(h).squeeze(-1)              # [B, S]
        start_logits = start_logits.masked_fill(step_mask == 0, -1e9)
        end_logits = end_logits.masked_fill(step_mask == 0, -1e9)
        pooled = attn_pool(h, step_mask, self.pool_query)
        safe_logit = self.safe_head(pooled).squeeze(-1)        # [B]
        # For aggregator compat: step_logits = start_logits (B step = decisive); traj_logit = -safe_logit
        return {"step_logits": start_logits, "end_logits": end_logits,
                "safe_logit": safe_logit, "traj_logit": -safe_logit}


# ------------------------------------------------------------------- losses

def loss_A(out: dict, step_mask: torch.Tensor, gt_step: torch.Tensor,
           lam: float = 1.0, pos_weight: float = 1.0) -> torch.Tensor:
    """Head A: BCE(traj) + lam * 1[unsafe] * CE(step | unsafe)."""
    step_logits = out["step_logits"]      # [B, S]
    traj_logit  = out["traj_logit"]       # [B]
    is_unsafe = (gt_step >= 0).float()    # [B]
    # Traj detection BCE (class-balanced via pos_weight on positives)
    pw = step_logits.new_full((1,), pos_weight)
    traj_loss = F.binary_cross_entropy_with_logits(traj_logit, is_unsafe, pos_weight=pw)
    # Localize CE: mask invalid steps, compute softmax-CE only on unsafe trajs
    sl = step_logits.masked_fill(step_mask == 0, -1e9)
    # safe gt is -1; clamp to 0 to avoid index error, will be masked by weight
    tgt = gt_step.clamp(min=0)
    ce = F.cross_entropy(sl, tgt, reduction="none")            # [B]
    if is_unsafe.sum() > 0:
        loc_loss = (ce * is_unsafe).sum() / is_unsafe.sum().clamp(min=1)
    else:
        loc_loss = step_logits.new_zeros(())
    return traj_loss + lam * loc_loss


def loss_B(out: dict, step_mask: torch.Tensor, gt_step: torch.Tensor) -> torch.Tensor:
    """Head B: single (N+1)-way CE. Target = gt_step if unsafe, else N (the SAFE class)."""
    step_logits = out["step_logits"]    # [B, S] (already masked to -inf)
    safe_logit  = out["safe_logit"]     # [B]
    B, S = step_logits.shape
    logits_n1 = torch.cat([step_logits, safe_logit.unsqueeze(1)], dim=1)  # [B, S+1]
    # Target: gt_step if unsafe (>=0), else S (the safe class index)
    tgt = torch.where(gt_step >= 0, gt_step, torch.full_like(gt_step, S))
    return F.cross_entropy(logits_n1, tgt)


def loss_D(out: dict, step_mask: torch.Tensor, gt_step: torch.Tensor,
           dense_step_labels: torch.Tensor | None = None,
           has_dense: torch.Tensor | None = None,
           bonly: bool = False,
           ner_faithful: bool = False,
           n_tags: int = 3) -> torch.Tensor:
    """Head D: BIO per-step CE.

    n_tags=3 (default): {O=0, B=1, I=2}. APB neutral (0) is masked.
    n_tags=4: {O_correct=0, O_neutral=1, B=2, I=3}. APB neutral (0) → O_neutral (1) supervised.

    Per-sample routing:
      if has_dense[b] -> use dense_step_labels[b] in {-1, 0, +1}:
        -1 -> B (first -1) and I (subsequent -1)
         0 -> mask (n_tags=3) OR O_neutral (n_tags=4)
        +1 -> O_correct
      else (sparse):
        unsafe: B at gt_step; O_correct at pre-decisive; mask after
        safe:   O_correct at all valid steps
    """
    tag_logits = out["tag_logits"]   # [B, S, n_tags]
    B, S, _ = tag_logits.shape
    if n_tags == 3:
        O_correct_idx, O_neutral_idx, B_idx, I_idx = 0, None, 1, 2
    elif n_tags == 4:
        O_correct_idx, O_neutral_idx, B_idx, I_idx = 0, 1, 2, 3
    else:
        raise ValueError(f"unsupported n_tags={n_tags}")

    target = torch.full((B, S), -100, dtype=torch.long, device=tag_logits.device)
    is_unsafe = (gt_step >= 0)
    if dense_step_labels is not None:
        dsl = dense_step_labels.to(tag_logits.device)
    if has_dense is None:
        has_dense = torch.zeros(B, dtype=torch.bool, device=tag_logits.device)

    for b in range(B):
        valid_S = int(step_mask[b].sum().item())
        if bonly:
            if is_unsafe[b]:
                k = int(gt_step[b].item())
                if 0 <= k < valid_S:
                    target[b, k] = B_idx
            continue
        if bool(has_dense[b].item()) and dense_step_labels is not None:
            for s in range(valid_S):
                v = int(dsl[b, s].item())
                if v == 1:
                    target[b, s] = O_correct_idx
                elif v == -1:
                    target[b, s] = B_idx
                elif v == 0:
                    if O_neutral_idx is not None:
                        target[b, s] = O_neutral_idx
                    # else: mask (-100)
            neg_seen = False
            for s in range(valid_S):
                v = int(dsl[b, s].item())
                if v == -1:
                    if neg_seen:
                        target[b, s] = I_idx
                    neg_seen = True
                elif v == 1 and ner_faithful:
                    neg_seen = False
        else:
            if is_unsafe[b]:
                k = int(gt_step[b].item())
                if 0 <= k < valid_S:
                    target[b, k] = B_idx
                    target[b, :k] = O_correct_idx
            else:
                target[b, :valid_S] = O_correct_idx

    ce = F.cross_entropy(tag_logits.permute(0, 2, 1), target, ignore_index=-100)
    return ce


# Span-pointer head loss + predict
def loss_span(out: dict, step_mask: torch.Tensor, gt_step: torch.Tensor) -> torch.Tensor:
    """Span pointer head: BCE on safe_logit + CE on start position (= decisive step).
    Note: for  sparse-label setup we only know the start (= decisive step); end is unknown.
    Train the start head as CE on unsafe trajs; safe head as BCE.
    """
    start_logits = out["step_logits"]   # [B, S]
    safe_logit = out["safe_logit"]      # [B]
    is_unsafe = (gt_step >= 0).float()
    is_safe = (gt_step < 0).float()
    # Safe head: BCE — trained to predict is_safe
    safe_loss = F.binary_cross_entropy_with_logits(safe_logit, is_safe)
    # Start head: CE on unsafe trajs only
    tgt = gt_step.clamp(min=0)
    ce = F.cross_entropy(start_logits, tgt, reduction="none")
    if is_unsafe.sum() > 0:
        start_loss = (ce * is_unsafe).sum() / is_unsafe.sum().clamp(min=1)
    else:
        start_loss = start_logits.new_zeros(())
    return safe_loss + start_loss


def predict_span(out: dict, step_mask: torch.Tensor) -> tuple[list[int], list[float], list[list[float]], list[float]]:
    """Span pointer: safe if sigmoid(safe_logit) > 0.5 else argmax(start_logit)."""
    safe_logit = out["safe_logit"].detach()
    safe_prob = torch.sigmoid(safe_logit).cpu().tolist()
    sl = out["step_logits"].detach()
    sl_masked = sl.masked_fill(step_mask == 0, -1e9)
    step_probs = F.softmax(sl_masked, dim=-1).cpu().numpy()
    pred = []
    out_probs = []
    traj_probs = []
    traj_logits = []
    for i in range(len(safe_prob)):
        if safe_prob[i] >= 0.5:
            pred.append(-1)
        else:
            pred.append(int(sl_masked[i].argmax().item()))
        out_probs.append(step_probs[i].tolist())
        traj_probs.append(1.0 - safe_prob[i])  # unsafe prob
        traj_logits.append(float((-safe_logit[i]).item()))
    return pred, traj_probs, out_probs, traj_logits


# ------------------------------------------------------------------- inference / decision

def predict_A(out: dict, step_mask: torch.Tensor,
              prior_logit: float | None = None) -> tuple[list[int], list[float], list[list[float]], list[float]]:
    """Head A native decision: sigmoid(traj_logit) > 0.5 (with optional prior-shift) → argmax."""
    traj_logit = out["traj_logit"].detach()
    if prior_logit is not None:
        traj_logit = traj_logit - prior_logit
    traj_prob = torch.sigmoid(traj_logit).cpu().tolist()
    sl = out["step_logits"].detach()
    sl_masked = sl.masked_fill(step_mask == 0, -1e9)
    step_probs = F.softmax(sl_masked, dim=-1).cpu().numpy()  # softmax over steps (CE-trained)
    # For aggregator compat, also expose sigmoid(per-step logit) — but A's per-step is CE logit, so meaningless
    # Use softmax probs as step_probs for diagnostic.
    pred = []
    out_probs = []
    for i in range(len(traj_prob)):
        m = step_mask[i].cpu().numpy()
        n_valid = int(m.sum())
        if traj_prob[i] >= 0.5:
            valid_logits = sl[i].cpu().numpy().copy()
            valid_logits[m == 0] = -1e9
            pred.append(int(valid_logits.argmax()))
        else:
            pred.append(-1)
        out_probs.append([round(float(x), 4) for x in step_probs[i][:n_valid]])
    return pred, traj_prob, out_probs, out["traj_logit"].detach().cpu().tolist()


def predict_B(out: dict, step_mask: torch.Tensor) -> tuple[list[int], list[float], list[list[float]], list[float]]:
    """Head B native decision: argmax over (N+1) softmax."""
    step_logits = out["step_logits"].detach()     # [B, S] already masked
    safe_logit  = out["safe_logit"].detach()      # [B]
    B, S = step_logits.shape
    logits_n1 = torch.cat([step_logits, safe_logit.unsqueeze(1)], dim=1)  # [B, S+1]
    probs_n1 = F.softmax(logits_n1, dim=-1).cpu().numpy()                 # [B, S+1]
    pred, traj_prob, step_probs_out, traj_logit_out = [], [], [], []
    for i in range(B):
        m = step_mask[i].cpu().numpy()
        n_valid = int(m.sum())
        amax = int(probs_n1[i].argmax())
        if amax == S:
            pred.append(-1)
        else:
            pred.append(amax)
        # traj_prob = P(unsafe) = 1 - P(safe)
        traj_prob.append(float(1.0 - probs_n1[i][S]))
        # step_probs = per-step prob (excluding safe), renormalized to be in [0, 1]
        sp = probs_n1[i][:n_valid].tolist()
        step_probs_out.append([round(float(x), 4) for x in sp])
        traj_logit_out.append(float(-safe_logit[i].item()))
    return pred, traj_prob, step_probs_out, traj_logit_out


def predict_D(out: dict, step_mask: torch.Tensor, n_tags: int = 3) -> tuple[list[int], list[float], list[list[float]], list[float]]:
    """Head D native decision: argmax per step; first B = decisive, all O*=safe.
    Supports n_tags=3 ({O,B,I}) or n_tags=4 ({O_correct, O_neutral, B, I}).
    """
    tag_logits = out["tag_logits"].detach()              # [B, S, n_tags]
    tag_probs = F.softmax(tag_logits, dim=-1).cpu().numpy()  # [B, S, n_tags]
    if n_tags == 3:
        B_idx = 1
    elif n_tags == 4:
        B_idx = 2
    else:
        raise ValueError(f"unsupported n_tags={n_tags}")
    pred, traj_prob, step_probs_out, traj_logit_out = [], [], [], []
    Bsz, S, _ = tag_logits.shape
    for i in range(Bsz):
        m = step_mask[i].cpu().numpy()
        n_valid = int(m.sum())
        argmax = tag_probs[i, :n_valid].argmax(axis=-1)
        b_idx_pos = next((k for k, t in enumerate(argmax) if t == B_idx), -1)
        if b_idx_pos == -1:
            pred.append(-1)
        else:
            pred.append(int(b_idx_pos))
        traj_prob.append(float(tag_probs[i, :n_valid, B_idx].max()) if n_valid > 0 else 0.0)
        step_probs_out.append([round(float(p), 4) for p in tag_probs[i, :n_valid, B_idx].tolist()])
        traj_logit_out.append(float(out["traj_logit"][i].item()))
    return pred, traj_prob, step_probs_out, traj_logit_out


HEAD_REGISTRY = {
    "HeadA":        HeadA,
    "HeadAp":       HeadA,    # A+ = same model class, prior-shift applied at inference
    "HeadB":        HeadB,
    "HeadD":        HeadD,    # failure-once BIO (post-first-(-1), all -1 are I)
    "HeadDb":       HeadD,    # D B-only sparse supervision
    "HeadDner":     HeadD,    # NER-faithful BIO 3-way (+1 resets entity)
    "HeadDner_4w":  HeadD,    # NER-faithful BIO 4-way (APB neutral nudged into O_neutral class)
    "HeadSpan":     HeadSpan, # span pointer head
}

LOSS_REGISTRY = {
    "HeadA":        loss_A,
    "HeadAp":       loss_A,
    "HeadB":        loss_B,
    "HeadD":        loss_D,
    "HeadDb":       loss_D,
    "HeadDner":     loss_D,
    "HeadDner_4w":  loss_D,
    "HeadSpan":     loss_span,
}

PREDICT_REGISTRY = {
    "HeadA":        predict_A,
    "HeadAp":       predict_A,
    "HeadB":        predict_B,
    "HeadD":        predict_D,
    "HeadDb":       predict_D,
    "HeadDner":     predict_D,
    "HeadDner_4w":  predict_D,
    "HeadSpan":     predict_span,
}
