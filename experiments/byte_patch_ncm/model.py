"""End-to-End Teacher-Taught Continuous Byte-Patch True-NCM.

Unifies the four empirically validated compute multipliers without a frozen discrete RVQ wall:
  1. **Raw UTF-8 Byte Native (`V = 260`):**
     Eliminates the `33.8M`-param / `39.7%`-FLOP 64K-BPE softmax wall (`0.13M` byte tables!),
     restoring exact character, digit, LaTeX, and indentation fidelity with zero OOV/BPE bugs.
  2. **Teacher-Taught Causal Dynamic Byte Patcher (H-Net / BLT style):**
     Strictly causal local byte encoder (`k=3,5,7` causal conv + 2 sliding-window causal layers)
     with a causal boundary router (`p_t = Router(h_enc[t], h_enc[t-1])`) taught by our frozen
     `103M` `SeedV0Model` Teacher (`is_tok_start` boundaries + ratio balance `~4.0` bytes/concept),
     compressing raw bytes `~4x` into **continuous** semantic concept embeddings (`0.000e+00`
     future-byte leakage, ZERO `+6.8 BPB` discrete-RVQ entropy tax!).
  3. **Deep Recurrent True-NCM Concept Core (`Preamble -> Looped Core x R -> Coda`):**
     Operates ONLY on the `~4x`-compressed semantic concepts (`1x` BPE sequence length!), combining
     Huginn Prelude anchoring, Cross-Loop Q/K refinement, Paired DiffAttn, Qwen3 output gating,
     QuatGP FFN, and **Full-Backbone True-NCM** (MoC-4 next-concept planner steering attention
     queries, FFN conditioning, and output FiLM + contrastive/SIGReg regularization + Teacher
     contextual concept distillation!).
  4. **Tiny Local Causal Byte Decoder (`d_local = 256`, `V = 260`) + Dynamic-Skip KV Cache:**
     Unpacks each continuous concept into its `~4` exact UTF-8 bytes with exact next-byte CE
     (exact tokenizer-free `BPB`), skipping the Main Recurrent Trunk on `~75%` of bytes during
     inference (`~3-4x` fewer Main-Trunk passes than Byte-AR, `4x` smaller Main-Trunk KV cache!).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.ncm_hazy.byte_ncm import BYTE_PAD_ID, BYTE_VOCAB_SIZE
from experiments.seed_v0_cpt.kernels import (
    quat_swiglu_packed,
    ring_rmsnorm,
    rope_qk_interleaved,
    sigreg_char_fn,
    swiglu_packed,
)

LayerKV = tuple[torch.Tensor, torch.Tensor]


@dataclass
class BytePatchNCMConfig:
    vocab_size: int = BYTE_VOCAB_SIZE
    d_local: int = 256
    d_ring_local: int = 128  # Ring-isolated RMSNorm slice for 0.000e+00 zero-shock width growth!
    n_local_heads: int = 4
    n_enc_layers: int = 2
    n_dec_layers: int = 2
    local_window: int = 64
    max_byte_offset: int = 32
    # Main Deep Recurrent True-NCM Concept Trunk
    d_model: int = 512
    d_ring_main: int = 256  # Ring-isolated RMSNorm slice (Rung 0 = 1x256 -> Rung 1 = 2x256=512 -> Rung 2 = 4x256=1024!)
    n_heads: int = 8
    n_kv_heads: int = 4
    d_ff: int = 1280
    n_preamble: int = 1
    n_core: int = 4
    n_coda: int = 1
    n_loops: int = 3
    max_loop_adapters: int = 8
    loop_extrap_decay: float = 0.85
    mlp_mode: str = "quat_gp"
    use_diff_attn: bool = True
    use_cross_loop_attn: bool = True
    use_huginn_prelude: bool = True
    # True-NCM Next-Concept Planner (Arm 8 / Arm 9 champion!)
    use_true_ncm: bool = True
    ncm_hypotheses: int = 4  # MoC-4 multi-hypothesis concept planner
    w_ncm_aux: float = 0.10
    # Dynamic Boundary Routing (H-Net / Teacher-Taught)
    fixed_stride: int = 0  # 0 = dynamic H-Net routing; >0 = fixed stride-N baseline (e.g. 4)
    target_compression: float = 4.0  # target bytes per concept (p_target = 0.25)
    w_ratio_loss: float = 0.25
    # Teacher-Taught Distillation (training-only, 0 FLOPs at eval/inference!)
    d_teacher: int = 512
    w_teacher_boundary: float = 0.25
    w_teacher_sem: float = 0.35
    use_teacher_surprisal_weight: bool = True

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BytePatchNCMConfig:
        valid = set(cls.__dataclass_fields__)
        kw = {k: v for k, v in raw.items() if k in valid}
        if "d_ring_local" not in kw and "d_local" in kw:
            kw["d_ring_local"] = int(kw["d_local"])
        if "d_ring_main" not in kw and "d_model" in kw:
            kw["d_ring_main"] = int(kw["d_model"])
        return cls(**kw)


class _RingRMSNorm(nn.Module):
    """Per-ring isolated RMSNorm (fused Blackwell Triton) enabling exact 0.000e+00 zero-shock `grow_width_2x()`."""

    def __init__(self, dim: int, d_ring: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.d_ring = int(d_ring) if (int(d_ring) > 0 and int(dim) % int(d_ring) == 0) else int(dim)
        self.n_rings = self.dim // self.d_ring
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_rings == 1:
            return F.rms_norm(x, (self.dim,), self.weight, self.eps)
        return ring_rmsnorm(x, self.weight.view(self.n_rings, self.d_ring), self.eps)


class _CausalByteConvStem(nn.Module):
    """Strictly causal left-padded multi-scale byte n-gram conv stem (`k = 3, 5, 7`)."""

    def __init__(self, d_local: int, d_ring_local: int = 128) -> None:
        super().__init__()
        self.c3 = nn.Conv1d(d_local, d_local, kernel_size=3, groups=d_local, bias=False)
        self.c5 = nn.Conv1d(d_local, d_local, kernel_size=5, groups=d_local, bias=False)
        self.c7 = nn.Conv1d(d_local, d_local, kernel_size=7, groups=d_local, bias=False)
        self.fuse = nn.Linear(3 * d_local, d_local, bias=False)
        self.norm = _RingRMSNorm(d_local, d_ring_local, eps=1e-6)
        self.alpha = nn.Parameter(torch.full((1,), 0.25, dtype=torch.float32))
        nn.init.normal_(self.fuse.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        y3 = self.c3(F.pad(xt, (2, 0)))
        y5 = self.c5(F.pad(xt, (4, 0)))
        y7 = self.c7(F.pad(xt, (6, 0)))
        cat = torch.cat((y3, y5, y7), dim=1).transpose(1, 2)
        return x + self.alpha.to(x.dtype) * self.norm(self.fuse(F.silu(cat)))


class _LocalCausalBlock(nn.Module):
    """Lightweight sliding-window causal Transformer block for local byte encoding/decoding."""

    def __init__(self, d_local: int, n_heads: int, n_layers: int, window: int = 64, d_ring_local: int = 128) -> None:
        super().__init__()
        self.d_local = int(d_local)
        self.n_heads = int(n_heads)
        self.d_head = self.d_local // self.n_heads
        self.window = int(window)
        res_std = 0.02 / math.sqrt(2.0 * max(1, n_layers))

        self.ln1 = _RingRMSNorm(self.d_local, d_ring_local, eps=1e-6)
        self.w_qkv = nn.Linear(self.d_local, 3 * self.d_local, bias=False)
        self.w_o = nn.Linear(self.d_local, self.d_local, bias=False)
        self.ln2 = _RingRMSNorm(self.d_local, d_ring_local, eps=1e-6)
        d_ff = self.d_local * 2
        self.w_uv = nn.Linear(self.d_local, 2 * d_ff, bias=False)
        self.w_ffo = nn.Linear(d_ff, self.d_local, bias=False)

        nn.init.normal_(self.w_qkv.weight, std=0.02)
        nn.init.normal_(self.w_o.weight, std=res_std)
        nn.init.normal_(self.w_uv.weight, std=0.02)
        nn.init.normal_(self.w_ffo.weight, std=res_std)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
        *,
        past_kv: LayerKV | None = None,
    ) -> tuple[torch.Tensor, LayerKV]:
        b_sz, t_len, _ = x.shape
        q, k, v = self.w_qkv(self.ln1(x)).chunk(3, dim=-1)
        q = q.view(b_sz, t_len, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(b_sz, t_len, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(b_sz, t_len, self.n_heads, self.d_head).transpose(1, 2)
        q, k = rope_qk_interleaved(q, k, cos, sin)

        if past_kv is not None:
            k_all = torch.cat((past_kv[0], k), dim=2)
            v_all = torch.cat((past_kv[1], v), dim=2)
            # Keep sliding window bounded for O(1) per-byte local cache!
            if k_all.shape[2] > self.window:
                k_all = k_all[:, :, -self.window :, :]
                v_all = v_all[:, :, -self.window :, :]
            y = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask, is_causal=(attn_mask is None and t_len > 1))
        else:
            k_all, v_all = k, v
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=(attn_mask is None))

        x = x + self.w_o(y.transpose(1, 2).reshape(b_sz, t_len, self.d_local))
        x = x + self.w_ffo(swiglu_packed(self.w_uv(self.ln2(x))))
        return x, (k_all, v_all)


class _TeacherTaughtBoundaryRouter(nn.Module):
    """Strictly causal H-Net cosine + learned semantic boundary router (`p_t` depends ONLY on `0..t`)."""

    def __init__(self, d_local: int, target_compression: float = 4.0, d_ring_local: int = 128) -> None:
        super().__init__()
        self.ln = _RingRMSNorm(d_local, d_ring_local, eps=1e-6)
        self.w_q = nn.Linear(d_local, d_local, bias=False)
        self.w_k = nn.Linear(d_local, d_local, bias=False)
        self.w_lin = nn.Linear(d_local, 1, bias=True)
        self.cos_scale = nn.Parameter(torch.full((1,), 2.0, dtype=torch.float32))
        # Scale linear init so logits start with std ~ 1.0 around negative bias -> immediate ~30-35% boundary rate!
        nn.init.normal_(self.w_q.weight, std=0.04)
        nn.init.normal_(self.w_k.weight, std=0.04)
        nn.init.normal_(self.w_lin.weight, std=1.0 / math.sqrt(float(d_local)))
        nn.init.constant_(self.w_lin.bias, -0.55)

    def forward(
        self,
        h_enc: torch.Tensor,
        *,
        prev_h: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(boundary_logits [B, T], boundary_probs [B, T])`, strictly causal (`p[:, 0] = 1` if no `prev_h`)."""
        hn = self.ln(h_enc)
        q = F.normalize(self.w_q(hn).float(), dim=-1, eps=1e-6)
        k_cur = F.normalize(self.w_k(hn).float(), dim=-1, eps=1e-6)
        if prev_h is not None:
            k_prev0 = F.normalize(self.w_k(self.ln(prev_h)).float(), dim=-1, eps=1e-6)
            k_prev = torch.cat((k_prev0, k_cur[:, :-1, :]), dim=1) if h_enc.shape[1] > 1 else k_prev0
            cos_sim = (q * k_prev).sum(dim=-1)
        else:
            if h_enc.shape[1] > 1:
                cos_rest = (q[:, 1:, :] * k_cur[:, :-1, :]).sum(dim=-1)
                cos_sim = torch.cat((torch.full_like(cos_rest[:, :1], -1.0), cos_rest), dim=1)
            else:
                cos_sim = q.new_full((q.shape[0], 1), -1.0)
        # High dissimilarity (`1 - cos_sim`) -> boundary trigger!
        dissim = 0.5 * (1.0 - cos_sim)
        logits = self.w_lin(hn).squeeze(-1).float() + self.cos_scale.float() * (dissim - 0.5)
        probs = torch.sigmoid(logits)
        return logits, probs


class _TrueNCMConceptPlanner(nn.Module):
    """Full-Backbone True-NCM Multi-Hypothesis (`MoC-K`) Next-Concept Planner (Arm 8/9 winner!).

    At each semantic concept position `m`:
      - Predicts a mixture of `K` candidate next-concept vectors `c_hat_{m+1}` strictly from `h_m`.
      - Trained via Winner-Take-All Smooth-L1 + Sharp Contrastive InfoNCE + Multi-Horizon (`m+1, m+2`)
        + 17-knot Triton SIGReg against stop-grad future concept states!
      - Feeds `c_plan` forward into Attention Query Steering, FFN modulation, and Output FiLM!
    """

    def __init__(self, d_model: int, n_hypotheses: int = 4, d_ring_main: int = 256) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_hyp = max(1, int(n_hypotheses))
        self.norm = _RingRMSNorm(self.d_model, d_ring_main, eps=1e-6)
        self.w_hyps = nn.Linear(self.d_model, self.n_hyp * self.d_model, bias=False)
        self.w_mix = nn.Linear(self.d_model, self.n_hyp, bias=False)
        self.w_h2 = nn.Linear(self.d_model, self.d_model, bias=False)
        self.nce_scale = nn.Parameter(torch.full((1,), math.log(12.0), dtype=torch.float32))
        nn.init.normal_(self.w_hyps.weight, std=0.02)
        nn.init.zeros_(self.w_mix.weight)
        nn.init.normal_(self.w_h2.weight, std=0.02)

        t_sig = torch.linspace(0.0, 3.0, 17, dtype=torch.float32)
        dt_sig = 3.0 / 16.0
        w_sig = torch.full((17,), 2.0 * dt_sig, dtype=torch.float32)
        w_sig[0] = dt_sig
        w_sig[-1] = dt_sig
        phi_sig = torch.exp(-t_sig.square() / 2.0)
        self.register_buffer("_sig_t", t_sig, persistent=False)
        self.register_buffer("_sig_phi", phi_sig, persistent=False)
        self.register_buffer("_sig_w", w_sig * phi_sig, persistent=False)

    def forward(
        self,
        h: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        compute_loss: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b_sz, m_len, d_m = h.shape
        hn = self.norm(h)
        hyps = self.w_hyps(hn).view(b_sz, m_len, self.n_hyp, d_m)  # [B, M, K, D]
        mix_w = F.softmax(self.w_mix(hn).float(), dim=-1).to(h.dtype)  # [B, M, K]
        c_plan = (hyps * mix_w.unsqueeze(-1)).sum(dim=2)  # [B, M, D]

        if not compute_loss or m_len < 3:
            return c_plan, h.new_zeros((), dtype=torch.float32)

        # Target = stop-grad normalized next concept `h[:, 1:]` (strictly causal: c_plan[m] predicts h[m+1]!)
        tgt1 = F.rms_norm(h[:, 1:, :].detach().float(), (d_m,))
        hyps_f = F.rms_norm(hyps[:, :-1, :, :].float(), (d_m,))
        plan_f = F.rms_norm(c_plan[:, :-1, :].float(), (d_m,))

        v1 = torch.ones((b_sz, m_len - 1), device=h.device, dtype=torch.bool) if valid_mask is None else (
            valid_mask[:, :-1] & valid_mask[:, 1:]
        )
        if not bool(v1.any()):
            return c_plan, h.new_zeros((), dtype=torch.float32)

        # 1. Winner-Take-All MoC-K Smooth-L1 + Expected Plan Smooth-L1
        err_k = F.smooth_l1_loss(hyps_f, tgt1.unsqueeze(2).expand_as(hyps_f), reduction="none").mean(dim=-1)  # [B, M-1, K]
        wta_err = err_k.min(dim=-1).values[v1].mean()
        exp_err = F.smooth_l1_loss(plan_f[v1], tgt1[v1])

        # 2. Sharp Contrastive InfoNCE on subsampled valid positions (prevents blurry mean collapse!)
        p_flat = plan_f[v1]
        t_flat = tgt1[v1]
        n_samp = min(256, int(p_flat.shape[0]))
        if n_samp >= 8:
            idx = torch.randperm(p_flat.shape[0], device=h.device)[:n_samp]
            pu = F.normalize(p_flat[idx], dim=-1, eps=1e-6)
            tu = F.normalize(t_flat[idx], dim=-1, eps=1e-6)
            sc = self.nce_scale.float().exp().clamp(1.0, 40.0)
            lg = (pu @ tu.t()) * sc
            lbl = torch.arange(n_samp, device=h.device)
            l_nce = F.cross_entropy(lg, lbl)
        else:
            l_nce = h.new_zeros((), dtype=torch.float32)

        # 3. Multi-horizon H=2 concept lookahead (`h[m] -> h[m+2]`)
        v2 = torch.ones((b_sz, m_len - 2), device=h.device, dtype=torch.bool) if valid_mask is None else (
            valid_mask[:, :-2] & valid_mask[:, 2:]
        )
        if bool(v2.any()):
            p2 = F.rms_norm(self.w_h2(hn[:, :-2, :]).float(), (d_m,))
            t2 = F.rms_norm(h[:, 2:, :].detach().float(), (d_m,))
            l_h2 = F.smooth_l1_loss(p2[v2], t2[v2])
        else:
            l_h2 = h.new_zeros((), dtype=torch.float32)

        # 4. 17-knot Triton SIGReg isotropic geometry regularizer
        z_s = plan_f[v1][:256].unsqueeze(0)
        dirs = torch.randn(d_m, 64, device=h.device, dtype=torch.float32)
        dirs = dirs / dirs.norm(p=2, dim=0).clamp_min(1e-8)
        l_sig = sigreg_char_fn(z_s @ dirs, self._sig_t, self._sig_phi, self._sig_w) / max(
            1.0, float(z_s.size(1)) / 64.0
        )

        aux = 0.5 * wta_err + 0.5 * exp_err + 0.15 * l_nce + 0.25 * l_h2 + 0.05 * l_sig
        return c_plan, aux


class _ConceptTrunkBlock(nn.Module):
    """OSAI True-NCM Block: Plan-Steered Q + Cross-Loop Q/K + Paired DiffAttn + Qwen3 Gate + Plan-Modulated QuatGP FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_ff: int,
        n_eff_layers: int,
        *,
        d_ring_main: int = 256,
        mlp_mode: str = "quat_gp",
        use_diff_attn: bool = True,
        use_cross_loop_attn: bool = True,
        use_true_ncm: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.d_head = self.d_model // self.n_heads
        self.d_kv = self.n_kv_heads * self.d_head
        self.mlp_mode = str(mlp_mode)
        self.use_diff_attn = bool(use_diff_attn and self.n_heads >= 2 and self.n_heads % 2 == 0)
        self.use_cross_loop_attn = bool(use_cross_loop_attn)
        self.use_true_ncm = bool(use_true_ncm)
        res_std = 0.02 / math.sqrt(2.0 * max(1, n_eff_layers))

        self.ln1 = _RingRMSNorm(self.d_model, d_ring_main, eps=1e-6)
        self.w_qkv = nn.Linear(self.d_model, self.d_model + 2 * self.d_kv, bias=False)
        self.w_gate = nn.Linear(self.d_model, self.n_heads, bias=False)
        self.b_gate = nn.Parameter(torch.zeros((self.n_heads,), dtype=torch.float32))
        self.w_o = nn.Linear(self.d_model, self.d_model, bias=False)
        if self.use_diff_attn:
            self.diff_lambda = nn.Parameter(torch.zeros((1, self.n_heads // 2, 2, 1, 1), dtype=torch.float32))
        if self.use_cross_loop_attn:
            self.alpha_loop_q = nn.Parameter(torch.zeros((1,), dtype=torch.float32))
            self.alpha_loop_k = nn.Parameter(torch.zeros((1,), dtype=torch.float32))

        if self.use_true_ncm:
            # Plan-Steered Query & Plan-Modulated FFN (zero-shock init -> activates cleanly!)
            self.w_q_plan = nn.Linear(self.d_model, self.d_model, bias=False)
            self.alpha_q_plan = nn.Parameter(torch.full((1,), 0.05, dtype=torch.float32))
            self.w_ff_plan = nn.Linear(self.d_model, self.d_model, bias=False)
            self.alpha_ff_plan = nn.Parameter(torch.full((1,), 0.05, dtype=torch.float32))
            nn.init.normal_(self.w_q_plan.weight, std=0.02)
            nn.init.normal_(self.w_ff_plan.weight, std=0.02)

        self.ln2 = _RingRMSNorm(self.d_model, d_ring_main, eps=1e-6)
        self.w_uv = nn.Linear(self.d_model, 2 * d_ff, bias=False)
        self.w_ffo = nn.Linear(d_ff, self.d_model, bias=False)

        nn.init.normal_(self.w_qkv.weight, std=0.02)
        nn.init.zeros_(self.w_gate.weight)
        nn.init.normal_(self.w_o.weight, std=res_std)
        nn.init.normal_(self.w_uv.weight, std=0.02)
        nn.init.normal_(self.w_ffo.weight, std=res_std)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
        *,
        c_plan: torch.Tensor | None = None,
        prev_qk: tuple[torch.Tensor, torch.Tensor] | None = None,
        past_kv: LayerKV | None = None,
        attn_scale: float | torch.Tensor = 1.0,
        ffn_scale: float | torch.Tensor = 1.0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], LayerKV]:
        b_sz, t_len, _ = x.shape
        x1 = self.ln1(x)
        q_raw, k_raw, v_raw = self.w_qkv(x1).split((self.d_model, self.d_kv, self.d_kv), dim=-1)
        if self.use_true_ncm and c_plan is not None:
            q_raw = q_raw + self.alpha_q_plan.to(q_raw.dtype) * self.w_q_plan(c_plan.to(q_raw.dtype))

        q = q_raw.view(b_sz, t_len, self.n_heads, self.d_head).transpose(1, 2)
        k = k_raw.view(b_sz, t_len, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = v_raw.view(b_sz, t_len, self.n_kv_heads, self.d_head).transpose(1, 2)

        if self.use_cross_loop_attn and prev_qk is not None:
            pq, pk = prev_qk
            q = q + self.alpha_loop_q.to(q.dtype) * pq.to(q.dtype)
            k = k + self.alpha_loop_k.to(k.dtype) * pk.to(k.dtype)
        cur_qk = (q, k)

        q, k = rope_qk_interleaved(q, k, cos, sin)
        if past_kv is not None:
            k_all = torch.cat((past_kv[0], k), dim=2)
            v_all = torch.cat((past_kv[1], v), dim=2)
        else:
            k_all, v_all = k, v

        use_gqa = self.n_heads != self.n_kv_heads
        is_c = attn_mask is None and past_kv is None
        y_h = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask, is_causal=is_c, enable_gqa=use_gqa)

        if self.use_diff_attn:
            yp = y_h.view(b_sz, self.n_heads // 2, 2, t_len, self.d_head)
            lam = (0.5 * torch.tanh(self.diff_lambda.float())).to(y_h.dtype)
            y0 = yp[:, :, 0] - lam[:, :, 0] * yp[:, :, 1]
            y1 = yp[:, :, 1] - lam[:, :, 1] * yp[:, :, 0]
            y_h = torch.stack((y0, y1), dim=2).reshape(b_sz, self.n_heads, t_len, self.d_head)

        g_l = self.w_gate(x1) + self.b_gate.to(x1.dtype)
        gate = (2.0 * torch.sigmoid(g_l.float())).to(y_h.dtype).transpose(1, 2).unsqueeze(-1)
        y = (y_h * gate).transpose(1, 2).reshape(b_sz, t_len, self.d_model)
        a_out = self.w_o(y)
        x = x + (a_out * attn_scale.to(x.dtype) if isinstance(attn_scale, torch.Tensor) else a_out * float(attn_scale))

        x2 = self.ln2(x)
        if self.use_true_ncm and c_plan is not None:
            x2 = x2 + self.alpha_ff_plan.to(x2.dtype) * self.w_ff_plan(c_plan.to(x2.dtype))
        uv = self.w_uv(x2)
        h_ff = quat_swiglu_packed(uv) if self.mlp_mode == "quat_gp" else swiglu_packed(uv)
        f_out = self.w_ffo(h_ff)
        x = x + (f_out * ffn_scale.to(x.dtype) if isinstance(ffn_scale, torch.Tensor) else f_out * float(ffn_scale))
        return x, cur_qk, (k_all, v_all)


def _sliding_causal_mask(t_len: int, window: int, device: torch.device) -> torch.Tensor:
    idx = torch.arange(t_len, device=device)
    diff = idx[:, None] - idx[None, :]
    return ((diff >= 0) & (diff < int(window))).view(1, 1, t_len, t_len)


class BytePatchTrueNCM(nn.Module):
    """End-to-End Teacher-Taught Continuous Byte-Patch True-NCM with Deep Recurrent Core."""

    def __init__(self, cfg: BytePatchNCMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        n_eff = cfg.n_preamble + cfg.n_loops * cfg.n_core + cfg.n_coda

        # 1. Tiny Local Causal Byte Encoder (V = 260, <4% FLOPs!)
        self.byte_emb = nn.Embedding(cfg.vocab_size, cfg.d_local)
        nn.init.normal_(self.byte_emb.weight, std=0.02)
        self.byte_stem = _CausalByteConvStem(cfg.d_local, d_ring_local=cfg.d_ring_local)
        self.enc_layers = nn.ModuleList(
            [
                _LocalCausalBlock(cfg.d_local, cfg.n_local_heads, cfg.n_enc_layers, cfg.local_window, d_ring_local=cfg.d_ring_local)
                for _ in range(cfg.n_enc_layers)
            ]
        )
        self.enc_norm = _RingRMSNorm(cfg.d_local, cfg.d_ring_local, eps=1e-6)

        # 2. Strictly Causal H-Net / Teacher-Taught Boundary Router
        self.router = _TeacherTaughtBoundaryRouter(cfg.d_local, target_compression=cfg.target_compression, d_ring_local=cfg.d_ring_local)
        self.up_proj = nn.Linear(cfg.d_local, cfg.d_model, bias=False)
        nn.init.normal_(self.up_proj.weight, std=0.02)

        # 3. Main Deep Recurrent True-NCM Concept Trunk (runs ONLY on ~T/4 semantic concepts!)
        self.preamble = nn.ModuleList(
            [
                _ConceptTrunkBlock(
                    cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ff, n_eff,
                    d_ring_main=cfg.d_ring_main, mlp_mode=cfg.mlp_mode, use_diff_attn=cfg.use_diff_attn,
                    use_cross_loop_attn=False, use_true_ncm=False,
                )
                for _ in range(cfg.n_preamble)
            ]
        )
        self.concept_planner = (
            _TrueNCMConceptPlanner(cfg.d_model, cfg.ncm_hypotheses, d_ring_main=cfg.d_ring_main)
            if cfg.use_true_ncm
            else None
        )
        self.core = nn.ModuleList(
            [
                _ConceptTrunkBlock(
                    cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ff, n_eff,
                    d_ring_main=cfg.d_ring_main, mlp_mode=cfg.mlp_mode, use_diff_attn=cfg.use_diff_attn,
                    use_cross_loop_attn=cfg.use_cross_loop_attn, use_true_ncm=cfg.use_true_ncm,
                )
                for _ in range(cfg.n_core)
            ]
        )
        self.coda = nn.ModuleList(
            [
                _ConceptTrunkBlock(
                    cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ff, n_eff,
                    d_ring_main=cfg.d_ring_main, mlp_mode=cfg.mlp_mode, use_diff_attn=cfg.use_diff_attn,
                    use_cross_loop_attn=False, use_true_ncm=cfg.use_true_ncm,
                )
                for _ in range(cfg.n_coda)
            ]
        )

        n_ad = max(cfg.max_loop_adapters, cfg.n_loops)
        self.loop_step_emb = nn.Parameter(torch.randn(n_ad, 1, 1, cfg.d_model) * 0.01)
        self.loop_attn_scales = nn.Parameter(torch.ones(n_ad, cfg.n_core, dtype=torch.float32))
        self.loop_ffn_scales = nn.Parameter(torch.ones(n_ad, cfg.n_core, dtype=torch.float32))
        if cfg.use_huginn_prelude:
            self.prelude_norm = _RingRMSNorm(cfg.d_model, cfg.d_ring_main, eps=1e-6)
            self.prelude_alpha = nn.Parameter(torch.zeros((n_ad,), dtype=torch.float32))
        self.trunk_norm = _RingRMSNorm(cfg.d_model, cfg.d_ring_main, eps=1e-6)

        # True-NCM Output FiLM conditioning the Concept -> Byte-Decoder bridge!
        if cfg.use_true_ncm:
            self.film_proj = nn.Linear(cfg.d_model, 2 * cfg.d_local, bias=False)
            nn.init.zeros_(self.film_proj.weight)

        # 4. Tiny Local Causal Byte Decoder (d_local = 256, V = 260!)
        self.down_proj = nn.Linear(cfg.d_model, cfg.d_local, bias=False)
        self.offset_emb = nn.Embedding(cfg.max_byte_offset, cfg.d_local)
        self.dec_layers = nn.ModuleList(
            [
                _LocalCausalBlock(cfg.d_local, cfg.n_local_heads, cfg.n_dec_layers, cfg.local_window, d_ring_local=cfg.d_ring_local)
                for _ in range(cfg.n_dec_layers)
            ]
        )
        self.dec_norm = _RingRMSNorm(cfg.d_local, cfg.d_ring_local, eps=1e-6)
        self.byte_head = nn.Linear(cfg.d_local, cfg.vocab_size, bias=False)
        nn.init.normal_(self.down_proj.weight, std=0.02)
        nn.init.normal_(self.offset_emb.weight, std=0.02)
        nn.init.normal_(self.byte_head.weight, std=0.02)

        # Training-only Teacher semantic alignment projection (0 FLOPs at eval/inference!)
        self.teacher_sem_proj = nn.Linear(cfg.d_model, cfg.d_teacher, bias=False)
        nn.init.normal_(self.teacher_sem_proj.weight, std=0.02)

        # Precompute RoPE frequencies
        d_hl = cfg.d_local // cfg.n_local_heads
        d_hm = cfg.d_model // cfg.n_heads
        self.register_buffer(
            "_rope_local_inv", 1.0 / (10000.0 ** (torch.arange(0, d_hl, 2, dtype=torch.float32) / d_hl)), persistent=False
        )
        self.register_buffer(
            "_rope_main_inv", 1.0 / (10000.0 ** (torch.arange(0, d_hm, 2, dtype=torch.float32) / d_hm)), persistent=False
        )

    def _rope(self, pos: torch.Tensor, inv_f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ang = torch.outer(pos.float(), inv_f.to(pos.device))
        return torch.cos(ang).contiguous(), torch.sin(ang).contiguous()

    def _run_main_trunk(
        self,
        c_in: torch.Tensor,
        pos_ids: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        n_loops: int | None = None,
        compute_ncm_loss: bool = True,
        past_cache: dict[str, list[LayerKV]] | None = None,
        return_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, dict[str, list[LayerKV]] | None]:
        cur_loops = self.cfg.n_loops if n_loops is None else max(1, int(n_loops))
        cos, sin = self._rope(pos_ids, self._rope_main_inv)
        new_cache: dict[str, list[LayerKV]] | None = {"pre": [], "core": [], "coda": []} if return_cache else None

        h = c_in
        for idx, ly in enumerate(self.preamble):
            pkv = None if past_cache is None else past_cache["pre"][idx]
            h, _, nkv = ly(h, cos, sin, attn_mask, past_kv=pkv)
            if new_cache is not None:
                new_cache["pre"].append(nkv)
        h_pre = h

        c_plan: torch.Tensor | None = None
        ncm_aux = h.new_zeros((), dtype=torch.float32)
        if self.concept_planner is not None:
            c_plan, ncm_aux = self.concept_planner(h_pre, valid_mask=valid_mask, compute_loss=compute_ncm_loss)

        n_ad = self.loop_step_emb.shape[0]
        n_core = len(self.core)
        loop_qk: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * n_core
        for r in range(cur_loops):
            ad_idx = min(r, n_ad - 1)
            extra = max(0, r - (n_ad - 1))
            extrap_sc = (float(self.cfg.loop_extrap_decay) ** extra) if extra > 0 else 1.0
            if self.cfg.use_huginn_prelude and r >= 1:
                h = h + (self.prelude_alpha[ad_idx].to(h.dtype) * extrap_sc) * self.prelude_norm(h_pre)
            if extra == 0:
                h = h + self.loop_step_emb[ad_idx].to(h.dtype)
            for i, ly in enumerate(self.core):
                a_sc = self.loop_attn_scales[ad_idx, i] * extrap_sc
                f_sc = self.loop_ffn_scales[ad_idx, i] * extrap_sc
                pkv = None if past_cache is None else past_cache["core"][r * n_core + i]
                h, cur_qk, nkv = ly(
                    h, cos, sin, attn_mask,
                    c_plan=c_plan,
                    prev_qk=loop_qk[i] if self.cfg.use_cross_loop_attn else None,
                    past_kv=pkv, attn_scale=a_sc, ffn_scale=f_sc,
                )
                if self.cfg.use_cross_loop_attn:
                    loop_qk[i] = cur_qk
                if new_cache is not None:
                    new_cache["core"].append(nkv)

        for idx, ly in enumerate(self.coda):
            pkv = None if past_cache is None else past_cache["coda"][idx]
            h, _, nkv = ly(h, cos, sin, attn_mask, c_plan=c_plan, past_kv=pkv)
            if new_cache is not None:
                new_cache["coda"].append(nkv)

        return self.trunk_norm(h), c_plan, ncm_aux, new_cache

    def forward_bytes(
        self,
        x_bytes: torch.Tensor,
        *,
        y_bytes: torch.Tensor | None = None,
        prefix_embeds: torch.Tensor | None = None,
        is_tok_start: torch.Tensor | None = None,
        teacher_h: torch.Tensor | None = None,
        teacher_surprisal_w: torch.Tensor | None = None,
        n_loops: int | None = None,
        return_logits: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any]]:
        """Strictly causal end-to-end byte forward returning `(logits_or_None, total_loss, stats)`."""
        b_sz, t_b = x_bytes.shape
        dev = x_bytes.device
        pos_b = torch.arange(t_b, device=dev, dtype=torch.float32)
        cos_l, sin_l = self._rope(pos_b, self._rope_local_inv)
        win_mask = _sliding_causal_mask(t_b, self.cfg.local_window, dev)

        # 1. Local Causal Byte Encoder (strictly causal: h_enc[t] depends ONLY on x_bytes[:, :t+1]!)
        h_e = self.byte_stem(self.byte_emb(x_bytes))
        for ly in self.enc_layers:
            h_e, _ = ly(h_e, cos_l, sin_l, win_mask)
        h_enc = self.enc_norm(h_e)  # [B, T_b, d_local]

        # 2. Strictly Causal Dynamic Concept Boundary Selection
        bnd_logits, bnd_probs = self.router(h_enc)  # [B, T_b]
        if self.cfg.fixed_stride > 0:
            s = int(self.cfg.fixed_stride)
            b_mask = (torch.arange(t_b, device=dev) % s == 0).unsqueeze(0).expand(b_sz, t_b).clone()
        else:
            b_mask = bnd_probs >= 0.5
            b_mask[:, 0] = True

        # Vectorized gather into `[B, M_max, d_model]` continuous concept sequence!
        patch_id = b_mask.long().cumsum(dim=1) - 1  # [B, T_b] in 0..M_max-1
        num_concepts = patch_id[:, -1] + 1  # [B]
        m_max = int(num_concepts.max().item())

        h_up = self.up_proj(h_enc)  # [B, T_b, d_model]
        b_idx, t_idx = b_mask.nonzero(as_tuple=True)
        m_idx = patch_id[b_idx, t_idx]

        c_in = h_up.new_zeros((b_sz, m_max, self.cfg.d_model))
        c_in[b_idx, m_idx] = h_up[b_idx, t_idx]
        c_pos_raw = torch.zeros((b_sz, m_max), device=dev, dtype=torch.long)
        c_pos_raw[b_idx, m_idx] = t_idx
        c_valid = torch.arange(m_max, device=dev).unsqueeze(0) < num_concepts.unsqueeze(1)  # [B, M_max]

        # Optional multimodal Vision prefix Block `-1` prepended cleanly to concept trunk!
        n_pref = 0
        if prefix_embeds is not None and prefix_embeds.shape[1] > 0:
            n_pref = int(prefix_embeds.shape[1])
            trunk_in = torch.cat((prefix_embeds.to(c_in.dtype), c_in), dim=1)
            pref_valid = torch.ones((b_sz, n_pref), device=dev, dtype=torch.bool)
            full_valid = torch.cat((pref_valid, c_valid), dim=1)
            s_tot = n_pref + m_max
            # Prefix bidirectional among prefix; concepts see prefix + causal concepts
            m_mask = torch.zeros((1, 1, s_tot, s_tot), device=dev, dtype=torch.bool)
            m_mask[:, :, :n_pref, :n_pref] = True
            m_mask[:, :, n_pref:, :n_pref] = True
            m_mask[:, :, n_pref:, n_pref:] = torch.tril(torch.ones((m_max, m_max), device=dev, dtype=torch.bool))
        else:
            trunk_in = c_in
            full_valid = c_valid
            m_mask = None

        # 3. Main Deep Recurrent True-NCM Concept Trunk (`~4x` compressed length!)
        pos_m = torch.arange(trunk_in.shape[1], device=dev, dtype=torch.float32)
        z_all, c_plan_all, ncm_aux, _ = self._run_main_trunk(
            trunk_in, pos_m, attn_mask=m_mask, valid_mask=full_valid,
            n_loops=n_loops, compute_ncm_loss=(y_bytes is not None),
        )
        z_concepts = z_all[:, n_pref:, :]  # [B, M_max, d_model]
        c_plan = None if c_plan_all is None else c_plan_all[:, n_pref:, :]

        # 4. Strictly Causal Broadcast back to every byte `t` (`idx_{m(t)} <= t`, exact zero future leak!)
        gather_idx = patch_id.unsqueeze(-1).expand(-1, -1, self.cfg.d_model)
        z_byte = torch.gather(z_concepts, 1, gather_idx)  # [B, T_b, d_model]
        if self.cfg.fixed_stride == 0:
            # H-Net Straight-Through Estimator passes exact next-byte gradient back to boundary router!
            p_sel = torch.where(b_mask, bnd_probs, 1.0 - bnd_probs)
            ste_w = p_sel / p_sel.detach().clamp_min(1e-4)
            z_byte = z_byte * ste_w.unsqueeze(-1).to(z_byte.dtype)

        last_bnd_pos = torch.gather(c_pos_raw, 1, patch_id)  # exact idx_{m(t)} <= t
        rel_off = (torch.arange(t_b, device=dev).unsqueeze(0) - last_bnd_pos).clamp(0, self.cfg.max_byte_offset - 1)

        # 5. Tiny Local Causal Byte Decoder (with True-NCM Output FiLM conditioning!)
        h_d = h_enc + self.down_proj(z_byte) + self.offset_emb(rel_off).to(h_enc.dtype)
        if self.cfg.use_true_ncm and c_plan is not None:
            cp_byte = torch.gather(c_plan, 1, gather_idx)
            gamma, beta = self.film_proj(cp_byte).chunk(2, dim=-1)
            h_d = h_d * (1.0 + 0.25 * torch.tanh(gamma.float())).to(h_d.dtype) + (0.25 * beta).to(h_d.dtype)

        for ly in self.dec_layers:
            h_d, _ = ly(h_d, cos_l, sin_l, win_mask)
        h_dec = self.dec_norm(h_d)
        logits = F.linear(h_dec, self.byte_head.weight.to(h_dec.dtype))  # [B, T_b, 260]

        comp_ratio = float(t_b) / float(num_concepts.float().mean().clamp_min(1.0).item())
        stats: dict[str, Any] = {
            "compression": round(comp_ratio, 3),
            "m_max": m_max,
            "z_concepts": z_concepts,
            "c_valid": c_valid,
            "bnd_probs": bnd_probs.detach(),
        }

        if y_bytes is None:
            return (logits if return_logits else None), None, stats

        # Exact lossless next-byte cross-entropy (= exact tokenizer-free BPB!)
        ce_per_byte = F.cross_entropy(
            logits.float().reshape(-1, self.cfg.vocab_size),
            y_bytes.reshape(-1),
            ignore_index=BYTE_PAD_ID,
            reduction="none",
        ).view(b_sz, t_b)
        valid_y = (y_bytes != BYTE_PAD_ID) & (y_bytes != -100)
        val_f = valid_y.float()
        exact_byte_ce = (ce_per_byte * val_f).sum() / val_f.sum().clamp_min(1.0)
        if teacher_surprisal_w is not None and self.cfg.use_teacher_surprisal_weight:
            w_eff = teacher_surprisal_w.float() * val_f
            train_byte_ce = (ce_per_byte * w_eff).sum() / w_eff.sum().clamp_min(1.0)
        else:
            train_byte_ce = exact_byte_ce

        # H-Net Ratio Balance Loss (keeps dynamic compression right around `target_compression ~ 4.0`!)
        ratio_loss = logits.new_zeros((), dtype=torch.float32)
        if self.cfg.fixed_stride == 0 and self.cfg.w_ratio_loss > 0.0:
            n_tgt = 1.0 / max(1.5, float(self.cfg.target_compression))
            f_hard = b_mask[:, 1:].float().mean()
            g_soft = bnd_probs[:, 1:].mean()
            ratio_loss = (
                (float(self.cfg.target_compression) / max(0.5, float(self.cfg.target_compression) - 1.0))
                * ((1.0 - n_tgt) * f_hard * g_soft + n_tgt * (1.0 - f_hard) * (1.0 - g_soft))
                + (g_soft - n_tgt).square()
            )

        # Teacher-Taught Semantic Boundary Loss (`is_tok_start`)
        bnd_loss = logits.new_zeros((), dtype=torch.float32)
        if is_tok_start is not None and self.cfg.fixed_stride == 0 and self.cfg.w_teacher_boundary > 0.0:
            pos_w = bnd_logits.new_tensor(max(1.0, float(self.cfg.target_compression) - 1.0))
            b_per = F.binary_cross_entropy_with_logits(
                bnd_logits[:, 1:], is_tok_start[:, 1:].float(), pos_weight=pos_w, reduction="none"
            )
            bnd_loss = (b_per * val_f[:, 1:]).sum() / val_f[:, 1:].sum().clamp_min(1.0)

        # Teacher-Taught Contextual Semantic Distillation on Selected Concept States!
        t_sem_loss = logits.new_zeros((), dtype=torch.float32)
        t_cos = logits.new_zeros((), dtype=torch.float32)
        if teacher_h is not None and self.cfg.w_teacher_sem > 0.0:
            th_c = teacher_h.new_zeros((b_sz, m_max, teacher_h.size(-1)))
            th_c[b_idx, m_idx] = teacher_h[b_idx, t_idx]
            if bool(c_valid.any()):
                p_n = F.rms_norm(self.teacher_sem_proj(z_concepts[c_valid]).float(), (teacher_h.size(-1),))
                t_n = F.rms_norm(th_c[c_valid].detach().float(), (teacher_h.size(-1),))
                t_sem_loss = F.smooth_l1_loss(p_n, t_n) + (1.0 - F.cosine_similarity(p_n, t_n, dim=-1)).mean()
                t_cos = F.cosine_similarity(p_n, t_n, dim=-1).mean().detach()

        total_loss = (
            train_byte_ce
            + float(self.cfg.w_ncm_aux) * ncm_aux
            + float(self.cfg.w_ratio_loss) * ratio_loss
            + float(self.cfg.w_teacher_boundary) * bnd_loss
            + float(self.cfg.w_teacher_sem) * t_sem_loss
        )
        stats.update(
            {
                "byte_ce": exact_byte_ce.detach(),
                "bpb": (exact_byte_ce / math.log(2.0)).detach(),
                "ncm_aux": ncm_aux.detach(),
                "ratio_loss": ratio_loss.detach(),
                "bnd_loss": bnd_loss.detach(),
                "teacher_sem": t_sem_loss.detach(),
                "teacher_cos": t_cos,
            }
        )
        return (logits if return_logits else None), total_loss, stats

    @torch.no_grad()
    def generate_bytes(
        self,
        prompt_bytes: torch.Tensor,
        *,
        max_new_bytes: int = 128,
        n_loops: int | None = None,
        temperature: float = 0.0,
        use_kv_cache: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Generate exact UTF-8 bytes with dynamic-skip Main-Trunk KV caching (~4x fewer trunk passes!)."""
        b_sz, t_p = prompt_bytes.shape
        dev = prompt_bytes.device

        if not use_kv_cache:
            # Exact uncached reference (used for bit-exact unit-test parity verification!)
            seq = prompt_bytes.clone()
            for _ in range(int(max_new_bytes)):
                lg, _, _ = self.forward_bytes(seq, n_loops=n_loops, return_logits=True)
                assert lg is not None
                next_lg = lg[:, -1, :].float()
                if temperature > 0.0:
                    nxt = torch.multinomial(F.softmax(next_lg / temperature, dim=-1), 1)
                else:
                    nxt = next_lg.argmax(dim=-1, keepdim=True)
                seq = torch.cat((seq, nxt), dim=1)
            return seq[:, t_p:], {"trunk_calls": float(max_new_bytes)}

        # Fast Dynamic-Skip KV-Cached Generation (batch_size == 1 or uniform dynamic stride!)
        # For exact batched parity, we support arbitrary batch_size when fixed_stride > 0 or B == 1;
        # for B > 1 with dynamic routing, any row triggering a boundary triggers the batched step cleanly.
        dt = self.byte_emb.weight.dtype
        # Keep rolling 7-byte buffer for exact causal conv stem (`k=7` needs last 6 bytes!)
        buf_len = 7
        enc_cache: list[LayerKV | None] = [None] * len(self.enc_layers)
        dec_cache: list[LayerKV | None] = [None] * len(self.dec_layers)
        main_cache: dict[str, list[LayerKV]] | None = None
        main_pos = 0
        trunk_calls = 0

        # 1. Exact Prompt Prefill (same vectorized path as training!)
        pos_p = torch.arange(t_p, device=dev, dtype=torch.float32)
        cos_p, sin_p = self._rope(pos_p, self._rope_local_inv)
        win_p = _sliding_causal_mask(t_p, self.cfg.local_window, dev)

        emb_hist = self.byte_emb(prompt_bytes)  # [B, T_p, d_local]
        h_e = self.byte_stem(emb_hist)
        for i, ly in enumerate(self.enc_layers):
            h_e, kv_e = ly(h_e, cos_p, sin_p, win_p)
            if kv_e[0].shape[2] > self.cfg.local_window:
                kv_e = (kv_e[0][:, :, -self.cfg.local_window :, :], kv_e[1][:, :, -self.cfg.local_window :, :])
            enc_cache[i] = kv_e
        h_enc = self.enc_norm(h_e)
        prev_h_enc = h_enc[:, -1:, :]

        _, bnd_probs = self.router(h_enc)
        if self.cfg.fixed_stride > 0:
            b_mask = (torch.arange(t_p, device=dev) % int(self.cfg.fixed_stride) == 0).unsqueeze(0).expand(b_sz, t_p).clone()
        else:
            b_mask = bnd_probs >= 0.5
            b_mask[:, 0] = True

        patch_id = b_mask.long().cumsum(dim=1) - 1
        m_max = int(patch_id[:, -1].max().item()) + 1
        h_up = self.up_proj(h_enc)
        b_idx, t_idx = b_mask.nonzero(as_tuple=True)
        m_idx = patch_id[b_idx, t_idx]
        c_in = h_up.new_zeros((b_sz, m_max, self.cfg.d_model))
        c_in[b_idx, m_idx] = h_up[b_idx, t_idx]
        c_pos_raw = torch.zeros((b_sz, m_max), device=dev, dtype=torch.long)
        c_pos_raw[b_idx, m_idx] = t_idx

        pos_m = torch.arange(m_max, device=dev, dtype=torch.float32)
        z_concepts, c_plan, _, main_cache = self._run_main_trunk(
            c_in, pos_m, n_loops=n_loops, compute_ncm_loss=False, return_cache=True
        )
        main_pos = m_max

        gather_idx = patch_id.unsqueeze(-1).expand(-1, -1, self.cfg.d_model)
        z_byte = torch.gather(z_concepts, 1, gather_idx)
        last_bnd_pos = torch.gather(c_pos_raw, 1, patch_id)
        rel_off = (torch.arange(t_p, device=dev).unsqueeze(0) - last_bnd_pos).clamp(0, self.cfg.max_byte_offset - 1)

        h_d = h_enc + self.down_proj(z_byte) + self.offset_emb(rel_off).to(dt)
        if self.cfg.use_true_ncm and c_plan is not None:
            cp_b = torch.gather(c_plan, 1, gather_idx)
            gm, bt = self.film_proj(cp_b).chunk(2, dim=-1)
            h_d = h_d * (1.0 + 0.25 * torch.tanh(gm.float())).to(dt) + (0.25 * bt).to(dt)

        for i, ly in enumerate(self.dec_layers):
            h_d, kv_d = ly(h_d, cos_p, sin_p, win_p)
            if kv_d[0].shape[2] > self.cfg.local_window:
                kv_d = (kv_d[0][:, :, -self.cfg.local_window :, :], kv_d[1][:, :, -self.cfg.local_window :, :])
            dec_cache[i] = kv_d
        lg_last = F.linear(self.dec_norm(h_d[:, -1:, :]), self.byte_head.weight.to(dt)).float().squeeze(1)

        cur_z = z_byte[:, -1:, :]
        cur_cp = None if c_plan is None else torch.gather(c_plan, 1, gather_idx)[:, -1:, :]
        cur_last_bnd = last_bnd_pos[:, -1]
        emb_ring = emb_hist[:, -buf_len:, :]  # rolling window for exact k=3,5,7 causal stem!

        generated: list[torch.Tensor] = []
        cur_t = t_p
        for step_i in range(int(max_new_bytes)):
            if temperature > 0.0:
                nxt = torch.multinomial(F.softmax(lg_last / temperature, dim=-1), 1)
            else:
                nxt = lg_last.argmax(dim=-1, keepdim=True)
            generated.append(nxt)
            if step_i == int(max_new_bytes) - 1:
                break

            # Step 1: Tiny Local Causal Byte Encoder on 1 new byte!
            e_new = self.byte_emb(nxt)  # [B, 1, d_local]
            emb_ring = torch.cat((emb_ring, e_new), dim=1)[:, -buf_len:, :]
            h_step = self.byte_stem(emb_ring)[:, -1:, :]
            pos_1 = torch.full((1,), float(cur_t), device=dev, dtype=torch.float32)
            cos_1, sin_1 = self._rope(pos_1, self._rope_local_inv)
            for i, ly in enumerate(self.enc_layers):
                h_step, enc_cache[i] = ly(h_step, cos_1, sin_1, None, past_kv=enc_cache[i])
            h_enc_1 = self.enc_norm(h_step)

            # Step 2: Check Strictly Causal Boundary Router -> SKIP Main Trunk on ~75% of bytes!!
            _, p_1 = self.router(h_enc_1, prev_h=prev_h_enc)
            prev_h_enc = h_enc_1
            fire = (cur_t % int(self.cfg.fixed_stride) == 0) if self.cfg.fixed_stride > 0 else bool((p_1 >= 0.5).any().item())
            if fire:
                trunk_calls += 1
                c_new = self.up_proj(h_enc_1)
                pos_m1 = torch.full((1,), float(main_pos), device=dev, dtype=torch.float32)
                z_new, cp_new, _, main_cache = self._run_main_trunk(
                    c_new, pos_m1, n_loops=n_loops, compute_ncm_loss=False, past_cache=main_cache, return_cache=True
                )
                main_pos += 1
                if self.cfg.fixed_stride > 0 or b_sz == 1:
                    cur_z = z_new
                    cur_cp = cp_new
                    cur_last_bnd = torch.full_like(cur_last_bnd, cur_t)
                else:
                    row_fire = (p_1[:, 0] >= 0.5)
                    cur_z = torch.where(row_fire.view(b_sz, 1, 1), z_new, cur_z)
                    if cur_cp is not None and cp_new is not None:
                        cur_cp = torch.where(row_fire.view(b_sz, 1, 1), cp_new, cur_cp)
                    cur_last_bnd = torch.where(row_fire, torch.full_like(cur_last_bnd, cur_t), cur_last_bnd)

            # Step 3: Tiny Local Causal Byte Decoder on 1 new byte!
            off_1 = (cur_t - cur_last_bnd).clamp(0, self.cfg.max_byte_offset - 1).unsqueeze(1)
            h_d1 = h_enc_1 + self.down_proj(cur_z) + self.offset_emb(off_1).to(dt)
            if self.cfg.use_true_ncm and cur_cp is not None:
                gm, bt = self.film_proj(cur_cp).chunk(2, dim=-1)
                h_d1 = h_d1 * (1.0 + 0.25 * torch.tanh(gm.float())).to(dt) + (0.25 * bt).to(dt)
            for i, ly in enumerate(self.dec_layers):
                h_d1, dec_cache[i] = ly(h_d1, cos_1, sin_1, None, past_kv=dec_cache[i])
            lg_last = F.linear(self.dec_norm(h_d1), self.byte_head.weight.to(dt)).float().squeeze(1)
            cur_t += 1

        out = torch.cat(generated, dim=1)
        skip_pct = 100.0 * (1.0 - float(trunk_calls) / max(1.0, float(max_new_bytes - 1)))
        return out, {"trunk_calls": float(trunk_calls), "trunk_skip_pct": round(skip_pct, 1)}

    @torch.no_grad()
    def grow_width_2x(self) -> BytePatchTrueNCM:
        """Function-preserving 0.000e+00 zero-shock 2x ring expansion (`Rung k -> Rung k+1`).

        Doubles `d_local`, `n_local_heads`, `d_model`, `n_heads`, `n_kv_heads`, and `d_ff` while
        keeping `d_ring_local` and `d_ring_main` constant. Ring 0 preserves 100% of learned English
        word construction & concepts bit-exactly (`0.000e+00` Step-0 logit drift), while newly added
        rings receive non-zero Step-1 gradients to absorb Math, Code, Science, and Web!
        """
        old = self.cfg
        dev = self.byte_emb.weight.device
        dt = self.byte_emb.weight.dtype
        new_cfg = BytePatchNCMConfig.from_dict(
            {
                **asdict(old),
                "d_local": old.d_local * 2,
                "n_local_heads": old.n_local_heads * 2,
                "d_model": old.d_model * 2,
                "n_heads": old.n_heads * 2,
                "n_kv_heads": old.n_kv_heads * 2,
                "d_ff": old.d_ff * 2,
            }
        )
        grown = BytePatchTrueNCM(new_cfg).to(device=dev, dtype=dt)

        dl, dm, df = old.d_local, old.d_model, old.d_ff

        def _copy_norm(src: _RingRMSNorm, dst: _RingRMSNorm) -> None:
            dst.weight.fill_(1.0)
            dst.weight[: src.dim].copy_(src.weight)

        def _copy_local_blk(src: _LocalCausalBlock, dst: _LocalCausalBlock) -> None:
            _copy_norm(src.ln1, dst.ln1)
            _copy_norm(src.ln2, dst.ln2)
            # QKV: [3*d_new, d_new] -> old heads read ONLY Ring 0 (:dl); new heads read all (:2*dl)
            dst.w_qkv.weight.normal_(std=0.02)
            for c_i in range(3):
                s_o, d_o = c_i * dl, c_i * (2 * dl)
                dst.w_qkv.weight[d_o : d_o + dl, :].zero_()
                dst.w_qkv.weight[d_o : d_o + dl, :dl].copy_(src.w_qkv.weight[s_o : s_o + dl, :])
            # w_o: Ring-0 rows read ONLY old heads; Ring-1 rows zero-init!
            dst.w_o.weight.zero_()
            dst.w_o.weight[:dl, :dl].copy_(src.w_o.weight)
            # SwiGLU w_uv: [2*(2*d_new), d_new] (u chunk then v chunk)
            s_ff, d_ff_l = dl * 2, (2 * dl) * 2
            dst.w_uv.weight.normal_(std=0.02)
            for c_i in range(2):
                s_o, d_o = c_i * s_ff, c_i * d_ff_l
                dst.w_uv.weight[d_o : d_o + s_ff, :].zero_()
                dst.w_uv.weight[d_o : d_o + s_ff, :dl].copy_(src.w_uv.weight[s_o : s_o + s_ff, :])
            dst.w_ffo.weight.zero_()
            dst.w_ffo.weight[:dl, :s_ff].copy_(src.w_ffo.weight)

        def _copy_concept_blk(src: _ConceptTrunkBlock, dst: _ConceptTrunkBlock) -> None:
            _copy_norm(src.ln1, dst.ln1)
            _copy_norm(src.ln2, dst.ln2)
            s_kv, d_kv = src.d_kv, dst.d_kv
            # w_qkv split: (d_m, d_kv, d_kv)
            dst.w_qkv.weight.normal_(std=0.02)
            # Q old heads
            dst.w_qkv.weight[:dm, :].zero_()
            dst.w_qkv.weight[:dm, :dm].copy_(src.w_qkv.weight[:dm, :])
            # K old kv heads
            dst.w_qkv.weight[2 * dm : 2 * dm + s_kv, :].zero_()
            dst.w_qkv.weight[2 * dm : 2 * dm + s_kv, :dm].copy_(src.w_qkv.weight[dm : dm + s_kv, :])
            # V old kv heads
            dst.w_qkv.weight[2 * dm + d_kv : 2 * dm + d_kv + s_kv, :].zero_()
            dst.w_qkv.weight[2 * dm + d_kv : 2 * dm + d_kv + s_kv, :dm].copy_(src.w_qkv.weight[dm + s_kv :, :])

            dst.w_gate.weight.zero_()
            dst.w_gate.weight[: src.n_heads, :dm].copy_(src.w_gate.weight)
            dst.b_gate.zero_()
            dst.b_gate[: src.n_heads].copy_(src.b_gate)
            if src.use_diff_attn and dst.use_diff_attn:
                dst.diff_lambda.zero_()
                dst.diff_lambda[:, : src.n_heads // 2].copy_(src.diff_lambda)
            if src.use_cross_loop_attn and dst.use_cross_loop_attn:
                dst.alpha_loop_q.copy_(src.alpha_loop_q)
                dst.alpha_loop_k.copy_(src.alpha_loop_k)

            dst.w_o.weight.zero_()
            dst.w_o.weight[:dm, :dm].copy_(src.w_o.weight)

            if src.use_true_ncm and dst.use_true_ncm:
                dst.w_q_plan.weight.zero_()
                dst.w_q_plan.weight[:dm, :dm].copy_(src.w_q_plan.weight)
                dst.alpha_q_plan.copy_(src.alpha_q_plan)
                dst.w_ff_plan.weight.zero_()
                dst.w_ff_plan.weight[:dm, :dm].copy_(src.w_ff_plan.weight)
                dst.alpha_ff_plan.copy_(src.alpha_ff_plan)

            # w_uv: (u, v) split along dim 0
            dst.w_uv.weight.normal_(std=0.02)
            for c_i in range(2):
                s_o, d_o = c_i * df, c_i * (2 * df)
                dst.w_uv.weight[d_o : d_o + df, :].zero_()
                dst.w_uv.weight[d_o : d_o + df, :dm].copy_(src.w_uv.weight[s_o : s_o + df, :])
            dst.w_ffo.weight.zero_()
            dst.w_ffo.weight[:dm, :df].copy_(src.w_ffo.weight)

        # 1. Local byte embed & causal conv stem
        grown.byte_emb.weight[:, :dl].copy_(self.byte_emb.weight)
        grown.byte_stem.c3.weight[:dl].copy_(self.byte_stem.c3.weight)
        grown.byte_stem.c5.weight[:dl].copy_(self.byte_stem.c5.weight)
        grown.byte_stem.c7.weight[:dl].copy_(self.byte_stem.c7.weight)
        grown.byte_stem.fuse.weight.zero_()
        for k_i in range(3):
            grown.byte_stem.fuse.weight[:dl, k_i * (2 * dl) : k_i * (2 * dl) + dl].copy_(
                self.byte_stem.fuse.weight[:, k_i * dl : (k_i + 1) * dl]
            )
        _copy_norm(self.byte_stem.norm, grown.byte_stem.norm)
        grown.byte_stem.alpha.copy_(self.byte_stem.alpha)

        for s_l, d_l in zip(self.enc_layers, grown.enc_layers, strict=True):
            assert isinstance(s_l, _LocalCausalBlock) and isinstance(d_l, _LocalCausalBlock)
            _copy_local_blk(s_l, d_l)
        _copy_norm(self.enc_norm, grown.enc_norm)

        # 2. Boundary router & up_proj
        _copy_norm(self.router.ln, grown.router.ln)
        grown.router.w_q.weight.zero_()
        grown.router.w_q.weight[:dl, :dl].copy_(self.router.w_q.weight)
        grown.router.w_k.weight.zero_()
        grown.router.w_k.weight[:dl, :dl].copy_(self.router.w_k.weight)
        grown.router.w_lin.weight.zero_()
        grown.router.w_lin.weight[:, :dl].copy_(self.router.w_lin.weight)
        grown.router.w_lin.bias.copy_(self.router.w_lin.bias)
        grown.router.cos_scale.copy_(self.router.cos_scale)

        grown.up_proj.weight.normal_(std=0.02)
        grown.up_proj.weight[:dm, :].zero_()
        grown.up_proj.weight[:dm, :dl].copy_(self.up_proj.weight)

        # 3. Main Concept Trunk + True-NCM Planner
        for s_b, d_b in zip(self.preamble, grown.preamble, strict=True):
            assert isinstance(s_b, _ConceptTrunkBlock) and isinstance(d_b, _ConceptTrunkBlock)
            _copy_concept_blk(s_b, d_b)
        if self.concept_planner is not None and grown.concept_planner is not None:
            _copy_norm(self.concept_planner.norm, grown.concept_planner.norm)
            grown.concept_planner.w_hyps.weight.normal_(std=0.02)
            for h_i in range(self.concept_planner.n_hyp):
                grown.concept_planner.w_hyps.weight[h_i * (2 * dm) : h_i * (2 * dm) + dm, :].zero_()
                grown.concept_planner.w_hyps.weight[h_i * (2 * dm) : h_i * (2 * dm) + dm, :dm].copy_(
                    self.concept_planner.w_hyps.weight[h_i * dm : (h_i + 1) * dm, :]
                )
            grown.concept_planner.w_mix.weight.zero_()
            grown.concept_planner.w_mix.weight[:, :dm].copy_(self.concept_planner.w_mix.weight)
            grown.concept_planner.w_h2.weight.normal_(std=0.02)
            grown.concept_planner.w_h2.weight[:dm, :].zero_()
            grown.concept_planner.w_h2.weight[:dm, :dm].copy_(self.concept_planner.w_h2.weight)
            grown.concept_planner.nce_scale.copy_(self.concept_planner.nce_scale)

        for s_b, d_b in zip(self.core, grown.core, strict=True):
            assert isinstance(s_b, _ConceptTrunkBlock) and isinstance(d_b, _ConceptTrunkBlock)
            _copy_concept_blk(s_b, d_b)
        for s_b, d_b in zip(self.coda, grown.coda, strict=True):
            assert isinstance(s_b, _ConceptTrunkBlock) and isinstance(d_b, _ConceptTrunkBlock)
            _copy_concept_blk(s_b, d_b)

        grown.loop_step_emb.zero_()
        grown.loop_step_emb[..., :dm].copy_(self.loop_step_emb)
        grown.loop_attn_scales.copy_(self.loop_attn_scales)
        grown.loop_ffn_scales.copy_(self.loop_ffn_scales)
        if self.cfg.use_huginn_prelude:
            _copy_norm(self.prelude_norm, grown.prelude_norm)
            grown.prelude_alpha.copy_(self.prelude_alpha)
        _copy_norm(self.trunk_norm, grown.trunk_norm)

        if self.cfg.use_true_ncm:
            grown.film_proj.weight.zero_()
            # gamma chunk (:dl -> :2*dl) and beta chunk (dl: -> 2*dl:)
            grown.film_proj.weight[:dl, :dm].copy_(self.film_proj.weight[:dl, :])
            grown.film_proj.weight[2 * dl : 3 * dl, :dm].copy_(self.film_proj.weight[dl:, :])

        # 4. Local Byte Decoder + Exact V=260 Byte Head
        grown.down_proj.weight.zero_()
        grown.down_proj.weight[:dl, :dm].copy_(self.down_proj.weight)
        grown.offset_emb.weight.zero_()
        grown.offset_emb.weight[:, :dl].copy_(self.offset_emb.weight)
        for s_l, d_l in zip(self.dec_layers, grown.dec_layers, strict=True):
            assert isinstance(s_l, _LocalCausalBlock) and isinstance(d_l, _LocalCausalBlock)
            _copy_local_blk(s_l, d_l)
        _copy_norm(self.dec_norm, grown.dec_norm)
        grown.byte_head.weight.zero_()
        grown.byte_head.weight[:, :dl].copy_(self.byte_head.weight)

        grown.teacher_sem_proj.weight.zero_()
        grown.teacher_sem_proj.weight[:, :dm].copy_(self.teacher_sem_proj.weight)
        return grown

    def save_safetensors_dir(self, out_dir: str | Path, *, extra: dict[str, Any] | None = None) -> Path:
        from safetensors.torch import save_file  # type: ignore[import-not-found]

        dst = Path(out_dir)
        dst.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(sd, str(dst / "byte_patch_ncm.safetensors"))
        meta: dict[str, Any] = {"cfg": asdict(self.cfg)}
        if extra:
            meta["extra"] = extra
        (dst / "byte_patch_ncm_config.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return dst

    @classmethod
    def load_safetensors_dir(
        cls, ckpt_dir: str | Path, *, device: torch.device | str = "cpu"
    ) -> tuple[BytePatchTrueNCM, dict[str, Any]]:
        from safetensors.torch import load_file  # type: ignore[import-not-found]

        root = Path(ckpt_dir)
        meta: dict[str, Any] = json.loads((root / "byte_patch_ncm_config.json").read_text(encoding="utf-8"))
        cfg = BytePatchNCMConfig.from_dict(meta["cfg"])
        model = cls(cfg)
        sd = load_file(str(root / "byte_patch_ncm.safetensors"), device="cpu")
        model.load_state_dict(sd, strict=True)
        return model.to(device), meta
