"""
RG-MMT: Reliability-Gated Multimodal MIL Transformer (proposed model).

Input is one whole 60-s trial, split into T segments (default T = 15 x 4 s):
  eeg        (B, T, C, Fb)  band-wise DE features (C = 32 channels, Fb = 4 bands)
  eeg_avail  (B, T)         bool, segment has EEG
  chan_mask  (C,) or None   bool, which electrodes exist (montage robustness test)
  face       (B, T, F, Df)  frozen frame embeddings (F frames per segment)
  face_score (B, T, F)      detector confidence per frame, 0 = no face

Pipeline (one block per contribution, each can be switched off for ablations):
  1. EEG segment encoder: spatial transformer over electrode tokens (masking-aware).
  2. Face segment encoder: attention pooling over valid frames only.
  3. Bidirectional cross-modal attention across segments, with a learned NULL token so
     that attention is defined even when the other modality is completely missing.
  4. Reliability gate: per-segment softmax weighting of the two modalities. The face
     logit receives log(reliability), so a segment without a face gets weight 0 by
     construction and a low-confidence face is down-weighted.
  5. Temporal transformer over the T fused segment tokens.
  6. Gated-attention MIL pooling (Ilse et al., 2018): the trial label supervises the
     bag of segments, and the attention weights show which seconds drove the decision.
  7. Auxiliary EEG-only and face-only heads (deep supervision) keep each branch useful
     on its own, which is what makes graceful degradation possible.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def masked_mean(x: torch.Tensor, m: torch.Tensor, dim: int) -> torch.Tensor:
    m = m.unsqueeze(-1).float()
    return (x * m).sum(dim) / m.sum(dim).clamp_min(1.0)


class EEGSegmentEncoder(nn.Module):
    def __init__(self, n_ch: int, n_bands: int, d: int, heads: int, dropout: float):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_bands, d), nn.GELU(), nn.Linear(d, d))
        self.ch_emb = nn.Parameter(torch.randn(n_ch, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, x, chan_mask=None):
        B, T, C, Fb = x.shape
        h = self.inp(x.reshape(B * T, C, Fb)) + self.ch_emb
        if chan_mask is None:
            chan_mask = torch.ones(B * T, C, dtype=torch.bool, device=x.device)
        elif chan_mask.dim() == 1:
            chan_mask = chan_mask.unsqueeze(0).expand(B * T, C)
        else:
            chan_mask = chan_mask.reshape(B * T, C)
        h = self.enc(h, src_key_padding_mask=~chan_mask)
        return self.norm(masked_mean(h, chan_mask, 1)).reshape(B, T, -1)


class FaceSegmentEncoder(nn.Module):
    def __init__(self, d_in: int, d: int, dropout: float):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d),
                                  nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.att = nn.Linear(d, 1)
        self.norm = nn.LayerNorm(d)

    def forward(self, face, score):
        B, T, Fr, D = face.shape
        valid = score > 0
        h = self.proj(face)                                      # (B,T,F,d)
        logit = self.att(h).squeeze(-1) + torch.log(score.clamp_min(1e-4))
        logit = logit.masked_fill(~valid, -1e4)
        w = torch.softmax(logit, -1) * valid.float()
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-6)
        out = (w.unsqueeze(-1) * h).sum(2)
        return self.norm(out)


class CrossModalBlock(nn.Module):
    """x attends to y (+ a learned null token, always available)."""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.null = nn.Parameter(torch.zeros(1, 1, d))
        self.att = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))

    def forward(self, x, y, y_avail):
        B = x.shape[0]
        kv = torch.cat([self.null.expand(B, 1, -1), y], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), ~y_avail], 1)
        a, w = self.att(self.n1(x), kv, kv, key_padding_mask=pad, need_weights=False)
        x = x + a
        return x + self.ff(self.n2(x))


class GatedAttentionMIL(nn.Module):
    def __init__(self, d: int, h: int = 64):
        super().__init__()
        self.V, self.U, self.w = nn.Linear(d, h), nn.Linear(d, h), nn.Linear(h, 1)

    def forward(self, z, mask):
        a = self.w(torch.tanh(self.V(z)) * torch.sigmoid(self.U(z))).squeeze(-1)
        a = torch.softmax(a.masked_fill(~mask, -1e4), -1) * mask.float()
        a = a / a.sum(-1, keepdim=True).clamp_min(1e-6)
        return (a.unsqueeze(-1) * z).sum(1), a


class RGMMT(nn.Module):
    def __init__(self, n_classes: int, n_ch: int = 32, n_bands: int = 4, face_dim: int = 775,
                 n_seg: int = 15, d: int = 64, heads: int = 4, temporal_layers: int = 2,
                 dropout: float = 0.2, use_cross: bool = True, use_gate: bool = True,
                 use_mil: bool = True, use_temporal: bool = True, use_eeg: bool = True,
                 use_face: bool = True, n_subjects_adv: int = 0):
        super().__init__()
        self.cfg = dict(use_cross=use_cross, use_gate=use_gate, use_mil=use_mil,
                        use_temporal=use_temporal, use_eeg=use_eeg, use_face=use_face)
        self.eeg_enc = EEGSegmentEncoder(n_ch, n_bands, d, heads, dropout)
        self.face_enc = FaceSegmentEncoder(face_dim, d, dropout)
        self.e2f = CrossModalBlock(d, heads, dropout)
        self.f2e = CrossModalBlock(d, heads, dropout)
        self.gate_e = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.gate_f = nn.Sequential(nn.Linear(d + 1, d), nn.GELU(), nn.Linear(d, 1))
        self.pos = nn.Parameter(torch.randn(1, n_seg, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
        self.temporal = nn.TransformerEncoder(layer, temporal_layers, enable_nested_tensor=False)
        self.mil = GatedAttentionMIL(d)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(dropout), nn.Linear(d, n_classes))
        self.head_e = nn.Linear(d, n_classes)
        self.head_f = nn.Linear(d, n_classes)
        self.adv = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, n_subjects_adv)) if n_subjects_adv else None

    def forward(self, eeg, eeg_avail, face, face_score, chan_mask=None, adv_lambda: float = 0.0):
        c = self.cfg
        if not c["use_eeg"]:
            eeg_avail = torch.zeros_like(eeg_avail)
        if not c["use_face"]:
            face_score = torch.zeros_like(face_score)
        face_avail = (face_score > 0).any(-1)                       # (B,T)
        rel = (face_score * (face_score > 0)).sum(-1) / face_score.shape[-1]  # coverage x confidence

        e = self.eeg_enc(eeg, chan_mask) * eeg_avail.unsqueeze(-1)
        f = self.face_enc(face, face_score) * face_avail.unsqueeze(-1)
        e_uni, f_uni = e, f

        if c["use_cross"]:
            e, f = self.e2f(e, f, face_avail), self.f2e(f, e, eeg_avail)

        if c["use_gate"]:
            le = self.gate_e(e).squeeze(-1).masked_fill(~eeg_avail, -1e4)
            lf = (self.gate_f(torch.cat([f, rel.unsqueeze(-1)], -1)).squeeze(-1)
                  + torch.log(rel.clamp_min(1e-4))).masked_fill(~face_avail, -1e4)
            alpha = torch.softmax(torch.stack([le, lf], -1), -1)
        else:  # plain average of whatever is available
            m = torch.stack([eeg_avail, face_avail], -1).float()
            alpha = m / m.sum(-1, keepdim=True).clamp_min(1.0)
        seg_mask = eeg_avail | face_avail
        alpha = alpha * seg_mask.unsqueeze(-1)
        z = alpha[..., :1] * e + alpha[..., 1:] * f

        if c["use_temporal"]:
            z = self.temporal(z + self.pos[:, : z.shape[1]], src_key_padding_mask=~seg_mask)
        if c["use_mil"]:
            trial, att = self.mil(z, seg_mask)
        else:
            trial, att = masked_mean(z, seg_mask, 1), seg_mask.float() / seg_mask.sum(-1, keepdim=True).clamp_min(1)

        out = {
            "logits": self.head(trial),
            "logits_eeg": self.head_e(masked_mean(e_uni, eeg_avail, 1)),
            "logits_face": self.head_f(masked_mean(f_uni, face_avail, 1)),
            "alpha": alpha, "mil_att": att, "embedding": trial,
            "has_eeg": eeg_avail.any(-1), "has_face": face_avail.any(-1),
        }
        if self.adv is not None and adv_lambda > 0:
            out["logits_subject"] = self.adv(GradReverse.apply(trial, adv_lambda))
        return out


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
