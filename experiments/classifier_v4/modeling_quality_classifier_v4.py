"""Standalone PyTorch inference module for OSAI Labs `model1-quality-classifier-v4` (`CompressNet-v4`).

Zero-BPE, fullgraph-compilable 21.3M-parameter byte-level corpus quality, learnability & anti-slop
classifier built for high-throughput pretraining curation on Blackwell GPUs (40M-55M+ tok-eq/s):
  - Input: raw UTF-8 bytes (`max_bytes = 4096` ≈ `1024` BPE tokens, ZERO CPU BPE tokenization!)
  - Stride-4 L1 byte + aligned-4B + shifted(+2B)-4B + 8B dual-hash stem -> 128 x 32-byte patches
  - 6-layer 4:2 Hybrid Backbone: 4 multi-scale ConvNeXt-1D (`k=7,15`) + 2 global Bidirectional
    V-Res RoPE Headwise-Gated Attention layers (layers 2 & 5)
  - 15 pure O(T/4) on-device byte structural & repetition/anti-slop statistics
  - Outputs: 7 compressibility targets, 4 learnability regimes, educational substance (`0..5`),
    6 content types, `p_slop` (`0..1` synthetic filler / SEO / boilerplate probability), and
    dense 128-patch local `(nll, ent)` curves.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

INPUT_MODE: str = "utf8_bytes"
MAX_BYTES: int = 4096
PATCH_BYTES: int = 32
DEFAULT_BYTE_BUCKETS: tuple[int, ...] = (1024, 2048, 4096)

TARGET_NAMES: tuple[str, ...] = (
    "nll",
    "ic_drop",
    "ent_mean",
    "ent_std",
    "dec_frac",
    "exe_frac",
    "mass16",
)
REGIME_NAMES: tuple[str, ...] = ("Boilerplate", "Goldilocks", "Incompressible", "Standard")
CONTENT_TYPES: tuple[str, ...] = (
    "Reasoning/CoT",
    "Math/STEM",
    "Code/Systems",
    "Science/Textbook",
    "Encyclopedic/Prose",
    "Trivia/Boilerplate",
)


def compute_byte_stats_stride4(raw_bytes: torch.Tensor, valid_bytes: torch.Tensor) -> torch.Tensor:
    """Pure O(T/4) zero-sort GPU byte structural, learnability & anti-slop stats (15 features)."""
    b_size, seq_b = raw_bytes.shape
    device = raw_bytes.device
    t4 = seq_b // 4

    b_i = raw_bytes.to(torch.int32)
    b4 = b_i.view(b_size, t4, 4)
    w4 = b4[:, :, 0] | (b4[:, :, 1] << 8) | (b4[:, :, 2] << 16) | (b4[:, :, 3] << 24)
    w4_l = w4.to(torch.int64)

    pos4 = torch.arange(t4, device=device).unsqueeze(0)
    vlen4 = ((valid_bytes.to(torch.int64) + 3) // 4).clamp(min=16, max=t4).unsqueeze(1)
    mask4 = pos4 < vlen4
    vlen4_f = vlen4.float().squeeze(1)

    # 1. 4-byte chunk Bloom occupancy (sentinel bucket 2048 -> 100% deterministic, zero padding race!)
    h1 = ((w4_l * 2654435761) >> 14) & 2047
    h1_safe = torch.where(mask4, h1, torch.full_like(h1, 2048))
    bloom1 = torch.zeros((b_size, 2049), dtype=torch.float32, device=device)
    bloom1.scatter_(1, h1_safe, 1.0)
    uniq4 = bloom1[:, :2048].sum(dim=1) / vlen4_f

    # 2. 8-byte bigram Bloom occupancy (sentinel bucket 4096 -> 100% deterministic!)
    w8 = (w4_l[:, :-1] * 2654435761) ^ (w4_l[:, 1:] * 2246822519)
    h2 = (w8 >> 14) & 4095
    h2_safe = torch.where(mask4[:, 1:], h2, torch.full_like(h2, 4096))
    bloom2 = torch.zeros((b_size, 4097), dtype=torch.float32, device=device)
    bloom2.scatter_(1, h2_safe, 1.0)
    uniq8 = bloom2[:, :4096].sum(dim=1) / (vlen4_f - 1.0).clamp(min=1.0)

    # 3 & 4. Q4-in-Q1 4-byte reuse (sentinel bucket 1024 -> 100% deterministic!)
    q_len = (vlen4 // 4).clamp(min=4)
    m_q1_b = pos4 < q_len
    m_q4 = ((pos4 >= (vlen4 - q_len)) & mask4).float()
    hq = h1 & 1023
    hq_q1 = torch.where(m_q1_b, hq, torch.full_like(hq, 1024))
    q1_bloom = torch.zeros((b_size, 1025), dtype=torch.float32, device=device)
    q1_bloom.scatter_(1, hq_q1, 1.0)
    q4_in_q1 = (q1_bloom[:, :1024].gather(1, hq) * m_q4).sum(dim=1) / m_q4.sum(dim=1).clamp(min=1.0)
    q4_novelty = 1.0 - q4_in_q1

    # 5 & 6. Multi-lag chunk repetition (4B, 16B, 32B, 64B periods)
    rep1 = ((w4[:, 1:] == w4[:, :-1]) & mask4[:, 1:]).float().sum(dim=1) / vlen4_f
    rep4 = ((w4[:, 4:] == w4[:, :-4]) & mask4[:, 4:]).float().sum(dim=1) / vlen4_f
    rep8 = ((w4[:, 8:] == w4[:, :-8]) & mask4[:, 8:]).float().sum(dim=1) / vlen4_f
    rep16 = ((w4[:, 16:] == w4[:, :-16]) & mask4[:, 16:]).float().sum(dim=1) / vlen4_f

    # 7..14. Vectorized UTF-8 character class ratios
    pos = torch.arange(seq_b, device=device).unsqueeze(0)
    vlen = valid_bytes.to(torch.int32).clamp(min=64, max=seq_b).unsqueeze(1)
    m_b = pos < vlen
    vlen_f = vlen.float().squeeze(1)

    is_alpha = (((raw_bytes >= 65) & (raw_bytes <= 90)) | ((raw_bytes >= 97) & (raw_bytes <= 122))) & m_b
    is_digit = ((raw_bytes >= 48) & (raw_bytes <= 57)) & m_b
    is_upper = ((raw_bytes >= 65) & (raw_bytes <= 90)) & m_b
    is_nl = (raw_bytes == 10) & m_b
    is_space = ((raw_bytes == 32) | (raw_bytes == 9)) & m_b
    is_code = (
        (raw_bytes == 123)
        | (raw_bytes == 125)
        | (raw_bytes == 91)
        | (raw_bytes == 93)
        | (raw_bytes == 40)
        | (raw_bytes == 41)
        | (raw_bytes == 59)
        | (raw_bytes == 61)
        | (raw_bytes == 95)
    ) & m_b
    is_math = (
        (raw_bytes == 92)
        | (raw_bytes == 36)
        | (raw_bytes == 94)
        | (raw_bytes == 43)
        | (raw_bytes == 45)
        | (raw_bytes == 42)
        | (raw_bytes == 47)
        | (raw_bytes == 60)
        | (raw_bytes == 62)
    ) & m_b
    is_non_ascii = (raw_bytes >= 128) & m_b

    log_len = torch.log(vlen_f / float(MAX_BYTES))
    return torch.stack(
        [
            log_len,
            uniq4,
            uniq8,
            q4_in_q1,
            q4_novelty,
            (rep1 + rep4) * 0.5,
            (rep8 + rep16) * 0.5,
            is_alpha.sum(dim=1) / vlen_f,
            is_digit.sum(dim=1) / vlen_f,
            is_upper.sum(dim=1) / vlen_f,
            is_nl.sum(dim=1) / vlen_f,
            is_space.sum(dim=1) / vlen_f,
            is_code.sum(dim=1) / vlen_f,
            is_math.sum(dim=1) / vlen_f,
            is_non_ascii.sum(dim=1) / vlen_f,
        ],
        dim=-1,
    )


def _apply_drop_path(x: torch.Tensor, drop_prob: float, training: bool) -> torch.Tensor:
    if drop_prob <= 0.0 or not training:
        return x
    keep = 1.0 - drop_prob
    mask = torch.empty((x.shape[0], 1, 1), dtype=x.dtype, device=x.device).bernoulli_(keep)
    return x * (mask / keep)


class _ConvNeXt1DBlock(nn.Module):
    """Bidirectional depthwise ConvNeXt-1D + ReLU^2 MLP block with mask-clean zeroing."""

    def __init__(
        self,
        d_model: int,
        kernel_size: int = 7,
        mlp_ratio: float = 3.0,
        dropout: float = 0.06,
        drop_path: float = 0.06,
    ) -> None:
        super().__init__()
        self.drop_path = drop_path
        self.dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        self.norm = nn.RMSNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.fc1 = nn.Linear(d_model, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, p_mask_3: torch.Tensor) -> torch.Tensor:
        u = self.dw((x * p_mask_3).transpose(1, 2)).transpose(1, 2)
        u = self.drop(self.fc2(F.relu(self.fc1(self.norm(u))) ** 2))
        return x + _apply_drop_path(u, self.drop_path, self.training)


class _BiAttnVResBlock(nn.Module):
    """Bidirectional RoPE Headwise-Gated Attention + Value Residual + ReLU^2 MLP."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 5,
        mlp_ratio: float = 3.0,
        dropout: float = 0.06,
        drop_path: float = 0.06,
        is_first_attn: bool = False,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.is_first_attn = is_first_attn
        self.drop_path = drop_path

        self.norm1 = nn.RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.head_gate = nn.Linear(d_model, n_heads, bias=True)
        if not is_first_attn:
            self.vres_logit = nn.Parameter(torch.full((1, n_heads, 1, 1), -1.7))
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.RMSNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.fc1 = nn.Linear(d_model, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        v0: torch.Tensor | None,
        sdpa_mask: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b_size, n_p, d_model = x.shape
        xn = self.norm1(x)
        qkv = self.qkv(xn).view(b_size, n_p, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        q1, q2 = q[..., ::2], q[..., 1::2]
        k1, k2 = k[..., ::2], k[..., 1::2]
        c, s = cos[:, :, :n_p, :], sin[:, :, :n_p, :]
        q = torch.stack([q1 * c - q2 * s, q1 * s + q2 * c], dim=-1).flatten(-2)
        k = torch.stack([k1 * c - k2 * s, k1 * s + k2 * c], dim=-1).flatten(-2)

        if v0 is None:
            v0 = v
        elif not self.is_first_attn:
            lam = torch.sigmoid(self.vres_logit).to(v.dtype)
            v = (1.0 - lam) * v + lam * v0

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask)
        gate = torch.sigmoid(self.head_gate(xn)).transpose(1, 2).unsqueeze(-1)
        out = (out * gate).transpose(1, 2).contiguous().view(b_size, n_p, d_model)
        a_out = self.drop(self.proj(out))
        x = x + _apply_drop_path(a_out, self.drop_path, self.training)

        m_out = self.drop(self.fc2(F.relu(self.fc1(self.norm2(x))) ** 2))
        x = x + _apply_drop_path(m_out, self.drop_path, self.training)
        return x, v0


class QualityClassifierV4(nn.Module):
    """OSAI Labs `model1-quality-classifier-v4` (CompressNet-v4) zero-BPE 4:2 ConvNeXt+BiAttn classifier."""

    def __init__(
        self,
        d_model: int = 320,
        n_heads: int = 5,
        n_buckets_w4a: int = 65536,
        n_buckets_w4b: int = 32768,
        n_buckets_w8: int = 65536,
        n_targets: int = 7,
        n_regimes: int = 4,
        n_ctypes: int = 6,
        dropout: float = 0.10,
        drop_path: float = 0.08,
        emb_dropout: float = 0.22,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_buckets_w4a = n_buckets_w4a
        self.n_buckets_w4b = n_buckets_w4b
        self.n_buckets_w8 = n_buckets_w8

        # Shift-invariant L2-resident byte + all-4-offset 3B/4B + dual-offset 6B hash embeddings (320 dims at T/4)
        self.emb_b1 = nn.Embedding(256, 16)
        self.emb_w4a = nn.Embedding(n_buckets_w4a, 96)  # all-4-offset 4-byte n-gram pool (shift-invariant!)
        self.emb_w4b = nn.Embedding(n_buckets_w4b, 64)  # all-4-offset 3-byte n-gram pool (shift-invariant!)
        self.emb_w8 = nn.Embedding(n_buckets_w8, 96)    # dual-offset (0,+2) 6-byte n-gram pool
        self.emb_drop = nn.Dropout(emb_dropout)

        # Multi-scale patch stem: T/4 (1024) -> T/8 (512) -> T/32 (128 patches of 32 bytes)
        self.conv_k3 = nn.Conv1d(320, 128, kernel_size=3, stride=2, padding=1)
        self.conv_k7 = nn.Conv1d(320, 128, kernel_size=7, stride=2, padding=3)
        self.conv_s4 = nn.Conv1d(256, d_model, kernel_size=5, stride=4, padding=2)
        self.stem_norm = nn.RMSNorm(d_model)

        # 6-layer 4:2 Hybrid Backbone: ConvNeXt(7), ConvNeXt(15), BiAttn, ConvNeXt(7), ConvNeXt(15), BiAttn
        self.layers = nn.ModuleList(
            [
                _ConvNeXt1DBlock(d_model, kernel_size=7, dropout=dropout, drop_path=drop_path * 0.2),
                _ConvNeXt1DBlock(d_model, kernel_size=15, dropout=dropout, drop_path=drop_path * 0.4),
                _BiAttnVResBlock(d_model, n_heads=n_heads, dropout=dropout, drop_path=drop_path * 0.6, is_first_attn=True),
                _ConvNeXt1DBlock(d_model, kernel_size=7, dropout=dropout, drop_path=drop_path * 0.8),
                _ConvNeXt1DBlock(d_model, kernel_size=15, dropout=dropout, drop_path=drop_path * 0.9),
                _BiAttnVResBlock(d_model, n_heads=n_heads, dropout=dropout, drop_path=drop_path, is_first_attn=False),
            ]
        )
        self.final_norm = nn.RMSNorm(d_model)

        self.patch_head = nn.Linear(d_model, 2)
        self.stats_proj = nn.Sequential(nn.Linear(15, 64), nn.SiLU(), nn.Linear(64, 64))
        self.shared_head = nn.Sequential(
            nn.Linear(d_model * 5 + 64 + 6, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
        )
        self.reg_head = nn.Linear(d_model, n_targets)
        self.cls_head = nn.Linear(d_model, n_regimes)
        self.edu_head = nn.Linear(d_model, 1)
        self.ctype_head = nn.Linear(d_model, n_ctypes)
        self.slop_head = nn.Linear(d_model, 1)

        self.register_buffer("y_mean", torch.zeros(n_targets))
        self.register_buffer("y_std", torch.ones(n_targets))

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        t = torch.arange(MAX_BYTES // PATCH_BYTES).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("rope_cos", torch.cos(freqs)[None, None, :, :], persistent=False)
        self.register_buffer("rope_sin", torch.sin(freqs)[None, None, :, :], persistent=False)

    def forward(
        self,
        raw_bytes: torch.Tensor,
        valid_bytes: torch.Tensor | None = None,
        use_mask: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fullgraph-compilable forward pass (zero GPU->CPU sync).

        Returns `(pred_norm, cls_logits, pred_edu, ctype_logits, slop_logits, patch_pred)`.
        """
        b_size, seq_b = raw_bytes.shape
        device = raw_bytes.device
        t4 = seq_b // 4
        if valid_bytes is None:
            valid_bytes = torch.full((b_size,), seq_b, dtype=torch.int32, device=device)
            use_mask = False

        b_i = raw_bytes.to(torch.int32)
        b4 = b_i.view(b_size, t4, 4)
        e_b = self.emb_b1(b4).view(b_size, t4, 64)

        # Build 64-bit packed 8-byte window [b0..b7] at every stride-4 position (zero Python loops!)
        w4_cur = (b4[:, :, 0] | (b4[:, :, 1] << 8) | (b4[:, :, 2] << 16) | (b4[:, :, 3] << 24)).to(torch.int64) & 0xFFFFFFFF
        w4_nxt = torch.roll(w4_cur, -1, dims=1)
        w8_win = w4_cur | (w4_nxt << 32)  # 8 consecutive bytes starting at 4*t

        # 100% Shift-Invariant All-4-Offset 4-byte n-grams (offsets 0, 1, 2, 3 inside every 4-byte slot!)
        m_w4a = self.n_buckets_w4a - 1
        g4_0 = (((w8_win & 0xFFFFFFFF) * 2654435761) >> 12) & m_w4a
        g4_1 = ((((w8_win >> 8) & 0xFFFFFFFF) * 2654435761) >> 12) & m_w4a
        g4_2 = ((((w8_win >> 16) & 0xFFFFFFFF) * 2654435761) >> 12) & m_w4a
        g4_3 = ((((w8_win >> 24) & 0xFFFFFFFF) * 2654435761) >> 12) & m_w4a
        e_w4a = 0.25 * (self.emb_w4a(g4_0) + self.emb_w4a(g4_1) + self.emb_w4a(g4_2) + self.emb_w4a(g4_3))

        # 100% Shift-Invariant All-4-Offset 3-byte n-grams (captures exact stems, operators, LaTeX, keywords!)
        m_w4b = self.n_buckets_w4b - 1
        g3_0 = (((w8_win & 0xFFFFFF) * 2246822519) >> 13) & m_w4b
        g3_1 = ((((w8_win >> 8) & 0xFFFFFF) * 2246822519) >> 13) & m_w4b
        g3_2 = ((((w8_win >> 16) & 0xFFFFFF) * 2246822519) >> 13) & m_w4b
        g3_3 = ((((w8_win >> 24) & 0xFFFFFF) * 2246822519) >> 13) & m_w4b
        e_w4b = 0.25 * (self.emb_w4b(g3_0) + self.emb_w4b(g3_1) + self.emb_w4b(g3_2) + self.emb_w4b(g3_3))

        # Dual-offset (0, +2) 6-byte phrase n-grams (subword/identifier/phrase semantics!)
        m_w8 = self.n_buckets_w8 - 1
        lo6_0 = w8_win & 0xFFFFFFFF
        hi6_0 = (w8_win >> 32) & 0xFFFF
        g6_0 = (((lo6_0 * 2654435761) ^ (hi6_0 * 2246822519)) >> 12) & m_w8
        lo6_2 = (w8_win >> 16) & 0xFFFFFFFF
        hi6_2 = (w8_win >> 48) & 0xFFFF
        g6_2 = (((lo6_2 * 2654435761) ^ (hi6_2 * 2246822519)) >> 12) & m_w8
        e_w8 = 0.5 * (self.emb_w8(g6_0) + self.emb_w8(g6_2))

        x = self.emb_drop(torch.cat([e_b, e_w4a, e_w4b, e_w8], dim=-1))
        if use_mask:
            pos4 = torch.arange(t4, device=device).unsqueeze(0)
            vlen4 = ((valid_bytes.to(torch.int64) + 3) // 4).clamp(min=16, max=t4).unsqueeze(1)
            x = x * (pos4 < vlen4).unsqueeze(-1).to(x.dtype)

        xt = x.transpose(1, 2)
        h1 = F.silu(torch.cat([self.conv_k3(xt), self.conv_k7(xt)], dim=1))
        h = self.stem_norm(F.silu(self.conv_s4(h1)).transpose(1, 2))

        n_patches = h.size(1)
        patch_lens = ((valid_bytes.to(torch.int64) + PATCH_BYTES - 1) // PATCH_BYTES).clamp(min=4, max=n_patches)
        pos_p = torch.arange(n_patches, device=device).unsqueeze(0)
        p_mask = pos_p < patch_lens.unsqueeze(1)
        p_mask_3 = p_mask.unsqueeze(-1).to(h.dtype)
        sdpa_mask = p_mask[:, None, None, :] if use_mask else None

        cos = self.rope_cos.to(dtype=h.dtype)
        sin = self.rope_sin.to(dtype=h.dtype)
        v0: torch.Tensor | None = None
        for blk in self.layers:
            if isinstance(blk, _BiAttnVResBlock):
                h, v0 = blk(h, v0, sdpa_mask, cos, sin)
            else:
                h = blk(h, p_mask_3)
        h = self.final_norm(h)

        patch_pred = F.softplus(self.patch_head(h).float())
        pnll, pent = patch_pred[:, :, 0], patch_pred[:, :, 1]

        pm_f = p_mask.float()
        pm_f3 = pm_f.unsqueeze(-1)
        p_cnt = pm_f.sum(dim=1).clamp(min=1.0)
        p_cnt3 = p_cnt.unsqueeze(-1)

        m_all = (h * pm_f3).sum(dim=1) / p_cnt3
        s_all = ((((h - m_all.unsqueeze(1)) ** 2) * pm_f3).sum(dim=1) / p_cnt3 + 1e-5).sqrt()

        q_sz = (patch_lens // 4).clamp(min=1).unsqueeze(1)
        m_q1 = (pos_p < q_sz).float()
        m_q4 = ((pos_p >= (patch_lens.unsqueeze(1) - q_sz)) & p_mask).float()
        m_q1_h = (h * m_q1.unsqueeze(-1)).sum(dim=1) / m_q1.sum(dim=1, keepdim=True).clamp(min=1.0)
        m_q4_h = (h * m_q4.unsqueeze(-1)).sum(dim=1) / m_q4.sum(dim=1, keepdim=True).clamp(min=1.0)

        p_nll_mean = (pnll * pm_f).sum(dim=1) / p_cnt
        p_nll_q1 = (pnll * m_q1).sum(dim=1) / m_q1.sum(dim=1).clamp(min=1.0)
        p_nll_q4 = (pnll * m_q4).sum(dim=1) / m_q4.sum(dim=1).clamp(min=1.0)
        p_ic_drop = p_nll_q1 - p_nll_q4
        p_ent_mean = (pent * pm_f).sum(dim=1) / p_cnt
        p_ent_std = ((((pent - p_ent_mean.unsqueeze(1)) ** 2) * pm_f).sum(dim=1) / p_cnt + 1e-5).sqrt()
        p_nll_std = ((((pnll - p_nll_mean.unsqueeze(1)) ** 2) * pm_f).sum(dim=1) / p_cnt + 1e-5).sqrt()
        patch_sum = torch.stack(
            [p_nll_mean, p_ic_drop, p_ent_mean, p_ent_std, p_nll_std, p_nll_q4], dim=-1
        )

        b_stats = compute_byte_stats_stride4(raw_bytes, valid_bytes)
        s_feat = self.stats_proj(b_stats.to(h.dtype))

        pooled = torch.cat(
            [m_all, s_all, m_q1_h, m_q4_h, m_q4_h - m_q1_h, s_feat, patch_sum.to(h.dtype)], dim=-1
        )
        feat = self.shared_head(pooled)

        raw_res = self.reg_head(feat).float()
        base_anchor = torch.zeros_like(raw_res)
        base_anchor[:, 0] = (p_nll_mean - self.y_mean[0]) / self.y_std[0]
        base_anchor[:, 1] = (p_ic_drop - self.y_mean[1]) / self.y_std[1]
        base_anchor[:, 2] = (p_ent_mean - self.y_mean[2]) / self.y_std[2]
        base_anchor[:, 3] = (p_ent_std - self.y_mean[3]) / self.y_std[3]
        pred_norm = base_anchor + raw_res

        cls_logits = self.cls_head(feat)
        pred_edu = 5.0 * torch.sigmoid(self.edu_head(feat).float().squeeze(-1))
        ctype_logits = self.ctype_head(feat)
        slop_logits = self.slop_head(feat).float().squeeze(-1)
        return pred_norm, cls_logits, pred_edu, ctype_logits, slop_logits, patch_pred

    @torch.no_grad()
    def predict_all(
        self,
        raw_bytes: torch.Tensor,
        valid_bytes: torch.Tensor | None = None,
        use_mask: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(pred_raw, reg_probs, pred_edu, ct_probs, patch_pred, p_slop)`."""
        pred_norm, cls_logits, pred_edu, ctype_logits, slop_logits, patch_pred = self.forward(
            raw_bytes, valid_bytes, use_mask=use_mask
        )
        pred_raw = pred_norm.float() * self.y_std + self.y_mean
        reg_probs = F.softmax(cls_logits.float(), dim=-1)
        ct_probs = F.softmax(ctype_logits.float(), dim=-1)
        p_slop = torch.sigmoid(slop_logits.float())
        return pred_raw, reg_probs, pred_edu.float(), ct_probs, patch_pred, p_slop


def compute_data_value(
    pred_raw: np.ndarray,
    reg_probs: np.ndarray,
    edu: np.ndarray,
    ct_probs: np.ndarray,
    p_slop: np.ndarray | None = None,
) -> np.ndarray:
    """Composite scalar quality score calibrated to `model1-quality-classifier-v1` + anti-slop penalty."""
    dv = (
        (reg_probs[:, 1] - reg_probs[:, 0] - reg_probs[:, 2] + 0.15 * np.clip(pred_raw[:, 1], -1.0, 2.0))
        + ((edu / 5.0) * 1.4 - 1.2 * ct_probs[:, 5])
    )
    if p_slop is not None:
        dv = dv - 0.85 * np.clip(p_slop, 0.0, 1.0)
    return dv.astype(np.float32)


def pack_utf8_buckets(
    texts: list[str],
    *,
    buckets: tuple[int, ...] = DEFAULT_BYTE_BUCKETS,
    min_bytes: int = 200,
    max_bytes: int = MAX_BYTES,
) -> tuple[list[tuple[int, np.ndarray, np.ndarray, list[int]]], int]:
    """Pack raw strings into length-bucketed `uint8` UTF-8 arrays with ZERO BPE tokenization.

    Returns `(bucket_batches, n_short)` where each bucket batch is
    `(bucket_len_bytes, x_uint8 [N, B], valid_bytes_int32 [N], orig_indices)`.
    """
    by_b: dict[int, tuple[list[bytes], list[int], list[int]]] = {b: ([], [], []) for b in buckets}
    n_short = 0
    b_sorted = sorted(buckets)
    b_max = b_sorted[-1]

    for idx, text in enumerate(texts):
        raw = text[: max_bytes + 512].encode("utf-8", errors="ignore")
        blen = min(len(raw), max_bytes)
        if blen < min_bytes:
            n_short += 1
            continue
        chosen = b_max
        for b_lim in b_sorted:
            if blen <= b_lim:
                chosen = b_lim
                break
        by_b[chosen][0].append(raw[:blen])
        by_b[chosen][1].append(blen)
        by_b[chosen][2].append(idx)

    out: list[tuple[int, np.ndarray, np.ndarray, list[int]]] = []
    for b_lim in b_sorted:
        chunks, lens, idxs = by_b[b_lim]
        if not chunks:
            continue
        arr = np.zeros((len(chunks), b_lim), dtype=np.uint8)
        for row_i, raw_b in enumerate(chunks):
            arr[row_i, : len(raw_b)] = np.frombuffer(raw_b, dtype=np.uint8)
        out.append((b_lim, arr, np.asarray(lens, dtype=np.int32), idxs))
    return out, n_short


def load_from_local_dir(
    model_dir: str | Path, device: str | torch.device = "cuda"
) -> tuple[QualityClassifierV4, dict[str, Any]]:
    """Load `QualityClassifierV4` from SafeTensors + `config.json` in `model_dir`."""
    from safetensors.torch import load_file

    root = Path(model_dir)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    model_kwargs = {
        k: cfg[k]
        for k in (
            "d_model",
            "n_heads",
            "n_buckets_w4a",
            "n_buckets_w4b",
            "n_buckets_w8",
            "n_targets",
            "n_regimes",
            "n_ctypes",
        )
        if k in cfg
    }
    model = QualityClassifierV4(**model_kwargs).to(device)
    sd = load_file(str(root / "model.safetensors"), device=str(device))
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, cfg


def load_from_hf(
    repo_id: str = "OSAILABS/model1-quality-classifier-v4",
    *,
    revision: str | None = None,
    device: str | torch.device = "cuda",
    token: str | None = None,
) -> tuple[QualityClassifierV4, Any, dict[str, Any], dict[str, str]]:
    """Download & load `QualityClassifierV4` from HF Hub (returns `enc=None` since zero-BPE)."""
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi(token=token)
    info = api.model_info(repo_id, revision=revision)
    resolved_sha = str(info.sha or revision or "main")
    local_dir = Path(
        snapshot_download(
            repo_id=repo_id,
            revision=resolved_sha,
            token=token,
        )
    )
    model, cfg = load_from_local_dir(local_dir, device=device)
    h = hashlib.sha256()
    with (local_dir / "model.safetensors").open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    provenance = {
        "repo_id": repo_id,
        "revision": resolved_sha,
        "weights_sha256": h.hexdigest(),
        "input_mode": INPUT_MODE,
    }
    return model, None, cfg, provenance
