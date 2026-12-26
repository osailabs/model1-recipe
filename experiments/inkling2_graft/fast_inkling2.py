"""High-throughput Blackwell execution engine for `OSAIInkling2GraftedForCausalLM` (`3.76B` Looped MoE).

Eliminates the eager-Python, activation-checkpointing, host-sync, and optimizer bottlenecks that
limited `run_graft_experiment.py` to `~1,843 tok/s` (`~6.4%` MFU on RTX PRO 6000 Blackwell) while
preserving **exact checkpoint `state_dict` compatibility** and `<1e-3` BF16 numerical parity:

  1. **Zero-Hook, Zero-Graph-Break Compiled Looped Trunk (`FastGraftedInkling2Engine`):**
     - Inline `BlockAttentionResidual` & `MessageAttentionResidual` with cached `normed_block_states`
       (eliminating `4x` redundant FP32 block-state RMSNorms and eager attention fallback).
     - Exact 4-tap shift-sum `ShortConvolution` & `DynamicShortConvolution` directly in `[B, T, C]`
       (eliminating `transpose` + `F.conv1d(groups=2304)` + `ConvolutionBackward0` syncs).
     - Direct unwrapped `FlexAttention` + closed-form sink scaling (`out * sigmoid(lse - sink)`)
       fused inside the outer layer `torch.compile` graph (no nested compile boundaries).
     - Explicit `pass_bias`, `SharedSwiGLUHub`, `Engram`, `PLE`, `X0`, `Backout`, and `message_input`
       fused directly inside compiled layers (0 Python forward hooks, 0 Dynamo graph breaks, eliminates
       the 151 MB FP32 `[B, T, 4, D]` `messages` HBM round-trip).
     - Optional **Hybrid Partial Checkpointing** (`ckpt_layers` out of 48 effective layers) or **SAC**
       (Selective Activation Checkpointing saving GEMM/attention outputs) so `B=4` or `B=8` saturates
       Blackwell Tensor Cores while staying safely inside 96 GB VRAM.
     - Optional Blackwell rowwise FP8 dense projections (`--fp8-linear` via `fp8_linear_triton`).
  2. **Zero-Sync Compiled Unified `[200K Vocab + D1 Copy-Pointer]` Chunked Loss:**
     - Removes all 160 per-step `.item()` CUDA stream synchronizations and `if has_match.any()` stalls,
       compiles the `[B, slice_t, 200K]` softcap + logsumexp + pointer fusion, and computes `ptr_scores`
       without redundant host stalls.
  3. **Fused Blackwell Triton `FusedStochasticBF16FactoredAdamW`:**
     - Single-pass in-register Philox `tl.randint` IEEE-754 stochastic rounding + factored `v_r`/`v_c`
       AdamW (`~10 B/param` vs `~120 B/param` eager -> `~15-20x` faster optimizer step, zero FP32 temp peak).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from torch.utils.checkpoint import (
    CheckpointPolicy,
    checkpoint,
    create_selective_checkpoint_contexts,
)

from experiments.inkling2_graft.modeling_osai_inkling2_graft import (
    OSAIInkling2GraftedForCausalLM,
    _compute_engram_hashes,
)

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


# =============================================================================
# 1. Fused Blackwell Triton Stochastic-Rounded BF16 Factored AdamW
# =============================================================================

if HAS_TRITON:

    @triton.jit
    def _bf16_g2_row_mean_kernel(
        g_ptr,
        vr_out_ptr,
        M,
        N,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Zero-atomic row-wise mean(g^2) from BF16 grad into FP32 (1 CTA per row tile)."""
        pid_b = tl.program_id(0)
        pid_m = tl.program_id(1)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = rm < M
        base_g = pid_b.to(tl.int64) * (M * N) + rm.to(tl.int64)[:, None] * N

        acc = tl.zeros([BLOCK_M], dtype=tl.float32)
        for n0 in range(0, N, BLOCK_N):
            rn = n0 + tl.arange(0, BLOCK_N)
            n_mask = rn < N
            g = tl.load(g_ptr + base_g + rn.to(tl.int64)[None, :], mask=m_mask[:, None] & n_mask[None, :], other=0.0).to(
                tl.float32
            )
            acc += tl.sum(g * g, axis=1)
        tl.store(vr_out_ptr + pid_b.to(tl.int64) * M + rm.to(tl.int64), acc * (1.0 / N), mask=m_mask)

    @triton.jit
    def _bf16_g2_col_split_kernel(
        g_ptr,
        vc_part_ptr,
        M,
        N,
        n_splits,
        rows_per_split,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Zero-atomic split-M col-wise mean(g^2) from BF16 grad into FP32 partials."""
        pid_b = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_n = tl.program_id(2)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = rn < N
        r_start = pid_s * rows_per_split
        r_end = tl.minimum(r_start + rows_per_split, M)
        base_g = pid_b.to(tl.int64) * (M * N)

        acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        r = r_start
        while r < r_end:
            rm = r + tl.arange(0, BLOCK_M)
            m_mask = rm < r_end
            idx = base_g + rm.to(tl.int64)[:, None] * N + rn.to(tl.int64)[None, :]
            g = tl.load(g_ptr + idx, mask=m_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
            acc += tl.sum(g * g, axis=0)
            r += BLOCK_M
        out_off = (pid_b.to(tl.int64) * n_splits + pid_s.to(tl.int64)) * N + rn.to(tl.int64)
        tl.store(vc_part_ptr + out_off, acc * (1.0 / M), mask=n_mask)

    @triton.jit(do_not_specialize=["seed_m", "seed_w"])
    def _fused_sr_factored_adamw_kernel(
        p_ptr,
        g_ptr,
        m_ptr,
        vr_ptr,
        vc_ptr,
        vmean_ptr,
        M,
        N,
        n_elem,
        lr,
        wd,
        b1,
        one_minus_b1,
        inv_bc1,
        inv_bc2,
        eps,
        seed_m,
        seed_w,
        CAUTIOUS_WD: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Single-pass fused BF16 momentum + factored AdamW + optional CautiousWD + Philox SR."""
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elem

        mn = M * N
        b_idx = offs // mn
        rem = offs - b_idx * mn
        r_idx = rem // N
        c_idx = rem - r_idx * N

        p_f = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g_f = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        m_f = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        vr = tl.load(vr_ptr + b_idx * M + r_idx, mask=mask, other=1.0)
        vc = tl.load(vc_ptr + b_idx * N + c_idx, mask=mask, other=1.0)
        vm = tl.load(vmean_ptr + b_idx, mask=mask, other=1.0)

        m_new = m_f * b1 + g_f * one_minus_b1
        rm_u16 = tl.randint(seed_m, offs.to(tl.uint32)).to(tl.int32) & 0xFFFF
        m_i32 = (m_new.to(tl.int32, bitcast=True) + rm_u16) & (-65536)
        tl.store(m_ptr + offs, m_i32.to(tl.float32, bitcast=True).to(tl.bfloat16), mask=mask)

        v_est = (vr * vc) / vm
        denom = tl.sqrt(v_est * inv_bc2) + eps
        upd = (m_new * inv_bc1) / denom
        if CAUTIOUS_WD:
            wd_term = tl.where(upd * p_f > 0.0, wd * p_f, 0.0)
            w_new = p_f - lr * (upd + wd_term)
        else:
            w_new = p_f * (1.0 - lr * wd) - lr * upd

        rw_u16 = tl.randint(seed_w, offs.to(tl.uint32)).to(tl.int32) & 0xFFFF
        w_i32 = (w_new.to(tl.int32, bitcast=True) + rw_u16) & (-65536)
        tl.store(p_ptr + offs, w_i32.to(tl.float32, bitcast=True).to(tl.bfloat16), mask=mask)

    @triton.jit(do_not_specialize=["seed_m"])
    def _muon_momentum_nesterov_sr_kernel(
        g_ptr,
        m_ptr,
        buf_ptr,
        n_elem,
        beta1,
        one_minus_beta1,
        seed_m,
        NESTEROV: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Single-pass BF16 Philox SR momentum update + optional Nesterov lookahead buffer."""
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elem

        g_f = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        m_f = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        m_new = m_f * beta1 + g_f * one_minus_beta1

        rm_u16 = tl.randint(seed_m, offs.to(tl.uint32)).to(tl.int32) & 0xFFFF
        m_i32 = (m_new.to(tl.int32, bitcast=True) + rm_u16) & (-65536)
        tl.store(m_ptr + offs, m_i32.to(tl.float32, bitcast=True).to(tl.bfloat16), mask=mask)

        out_f = (m_new * beta1 + g_f * one_minus_beta1) if NESTEROV else m_new
        tl.store(buf_ptr + offs, out_f.to(tl.bfloat16), mask=mask)

    @triton.jit(do_not_specialize=["seed_w"])
    def _cautious_wd_sr_apply_kernel(
        p_ptr,
        u_ptr,
        n_elem,
        lr,
        wd,
        seed_w,
        CAUTIOUS_WD: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Single-pass Cautious Weight Decay + IEEE-754 Philox SR BF16 parameter update."""
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elem

        p_f = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u_f = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if CAUTIOUS_WD:
            wd_term = tl.where(u_f * p_f > 0.0, wd * p_f, 0.0)
            w_new = p_f - lr * (u_f + wd_term)
        else:
            w_new = p_f * (1.0 - lr * wd) - lr * u_f

        rw_u16 = tl.randint(seed_w, offs.to(tl.uint32)).to(tl.int32) & 0xFFFF
        w_i32 = (w_new.to(tl.int32, bitcast=True) + rw_u16) & (-65536)
        tl.store(p_ptr + offs, w_i32.to(tl.float32, bitcast=True).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _normuon_row_ema_sumsq_kernel(
        o_ptr,
        vr_ptr,
        rnsq_ptr,
        M_s,
        N_s,
        b2,
        one_m_b2,
        inv_bc2,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Zero-allocation NorMuon per-row EMA update + normalized row-mean-square (`[B_s, M_s]`)."""
        pid_b = tl.program_id(0)
        pid_m = tl.program_id(1)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = rm < M_s
        base_o = pid_b.to(tl.int64) * (M_s * N_s) + rm.to(tl.int64)[:, None] * N_s

        acc = tl.zeros([BLOCK_M], dtype=tl.float32)
        for n0 in range(0, N_s, BLOCK_N):
            rn = n0 + tl.arange(0, BLOCK_N)
            n_mask = rn < N_s
            o = tl.load(
                o_ptr + base_o + rn.to(tl.int64)[None, :],
                mask=m_mask[:, None] & n_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(o * o, axis=1)

        row_sq = acc * (1.0 / N_s)
        vr_off = pid_b.to(tl.int64) * M_s + rm.to(tl.int64)
        vr_old = tl.load(vr_ptr + vr_off, mask=m_mask, other=0.0)
        vr_new = vr_old * b2 + row_sq * one_m_b2
        tl.store(vr_ptr + vr_off, vr_new, mask=m_mask)
        v_hat = tl.maximum(vr_new * inv_bc2, 1e-12)
        tl.store(rnsq_ptr + vr_off, row_sq / v_hat, mask=m_mask)

    @triton.jit(do_not_specialize=["seed_w"])
    def _normuon_fused_apply_sr_kernel(
        p_ptr,
        o_ptr,
        vr_ptr,
        sscale_ptr,
        M_s,
        N_s,
        n_elem,
        lr,
        wd,
        inv_bc2,
        seed_w,
        CAUTIOUS_WD: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Single-pass fused NorMuon row-scale + RMS match + CautiousWD + Philox SR BF16 store."""
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elem

        mn = M_s * N_s
        b_idx = offs // mn
        rem = offs - b_idx * mn
        r_idx = rem // N_s

        p_f = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        o_f = tl.load(o_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        vr = tl.load(vr_ptr + b_idx * M_s + r_idx, mask=mask, other=1.0)
        sc = tl.load(sscale_ptr + b_idx, mask=mask, other=0.0)

        u_f = o_f * tl.rsqrt(tl.maximum(vr * inv_bc2, 1e-12)) * sc
        if CAUTIOUS_WD:
            wd_term = tl.where(u_f * p_f > 0.0, wd * p_f, 0.0)
            w_new = p_f - lr * (u_f + wd_term)
        else:
            w_new = p_f * (1.0 - lr * wd) - lr * u_f

        rw_u16 = tl.randint(seed_w, offs.to(tl.uint32)).to(tl.int32) & 0xFFFF
        w_i32 = (w_new.to(tl.int32, bitcast=True) + rw_u16) & (-65536)
        tl.store(p_ptr + offs, w_i32.to(tl.float32, bitcast=True).to(tl.bfloat16), mask=mask)


def _copy_fp32_to_bf16_sr_ref_(dst_bf16: torch.Tensor, src_fp32: torch.Tensor) -> None:
    x_i32 = src_fp32.view(torch.int32)
    rand_u16 = torch.randint(0, 65536, x_i32.shape, device=x_i32.device, dtype=torch.int32)
    r_i32 = (x_i32 + rand_u16) & (-65536)
    dst_bf16.copy_(r_i32.view(torch.float32).to(torch.bfloat16))


class FusedStochasticBF16FactoredAdamW:
    """Fused Blackwell Triton `StochasticBF16FactoredAdamW` (~15-20x faster step, ~7.6 GB for 3.76B).

    Mathematically identical to `experiments.inkling2_prune.heal_distill_inkling2.StochasticBF16FactoredAdamW`:
      - Large >=2D BF16 params: BF16 1st moment + factored FP32 `(v_r, v_c)` + IEEE-754 stochastic rounding.
      - FP32 / 1D / small params: exact FP32 AdamW.
    """

    def __init__(
        self,
        param_groups: list[dict[str, Any]],
        *,
        betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.01,
        eps: float = 1e-8,
        seed: int = 1337,
        cautious_wd: bool = False,
    ) -> None:
        self.param_groups: list[dict[str, Any]] = [
            {**pg, "params": [p for p in pg["params"] if p.requires_grad]} for pg in param_groups
        ]
        self.betas = betas
        self.weight_decay = weight_decay
        self.eps = eps
        self.state: dict[int, dict[str, Any]] = {}
        self.step_num = 0
        self._seed = int(seed)
        self.cautious_wd = bool(cautious_wd)

    def zero_grad(self, set_to_none: bool = True) -> None:
        if set_to_none:
            for pg in self.param_groups:
                for p in pg["params"]:
                    p.grad = None
        else:
            grads = [p.grad for pg in self.param_groups for p in pg["params"] if p.grad is not None]
            if grads:
                torch._foreach_zero_(grads)

    @torch.no_grad()
    def step(self) -> None:
        self.step_num += 1
        b1, b2 = self.betas
        bc1 = 1.0 - b1**self.step_num
        bc2 = 1.0 - b2**self.step_num
        inv_bc1 = 1.0 / bc1
        inv_bc2 = 1.0 / bc2
        one_minus_b1 = 1.0 - b1
        one_minus_b2 = 1.0 - b2
        use_triton = HAS_TRITON

        p_idx = 0
        for pg in self.param_groups:
            lr = float(pg["lr"])
            wd = float(pg.get("weight_decay", self.weight_decay))
            for p in pg["params"]:
                if p.grad is None:
                    continue
                p_idx += 1
                pid = id(p)
                st = self.state.get(pid)
                is_bf16 = p.dtype == torch.bfloat16
                use_factored = is_bf16 and p.ndim >= 2 and p.numel() >= 4096

                if st is None:
                    st = {}
                    st["m"] = torch.zeros_like(p, dtype=torch.bfloat16 if is_bf16 else torch.float32)
                    if use_factored:
                        st["v_r"] = torch.zeros(p.shape[:-1], device=p.device, dtype=torch.float32)
                        st["v_c"] = torch.zeros((*p.shape[:-2], p.shape[-1]), device=p.device, dtype=torch.float32)
                    else:
                        st["v"] = torch.zeros_like(p, dtype=torch.float32)
                    self.state[pid] = st

                if use_factored and use_triton and p.is_cuda and p.is_contiguous():
                    g_c = p.grad.contiguous()
                    if g_c.dtype != torch.bfloat16:
                        g_c = g_c.to(torch.bfloat16)
                    m_dim = int(p.shape[-2])
                    n_dim = int(p.shape[-1])
                    b_dim = int(p.numel() // (m_dim * n_dim))

                    vr_cur = torch.empty((b_dim, m_dim), device=p.device, dtype=torch.float32)
                    _bf16_g2_row_mean_kernel[(b_dim, triton.cdiv(m_dim, 16))](
                        g_c,
                        vr_cur,
                        m_dim,
                        n_dim,
                        BLOCK_M=16,
                        BLOCK_N=128,
                        num_warps=4,
                    )
                    n_splits = min(32, max(1, (m_dim + 255) // 256))
                    rows_per_split = (m_dim + n_splits - 1) // n_splits
                    vc_part = torch.empty((b_dim, n_splits, n_dim), device=p.device, dtype=torch.float32)
                    _bf16_g2_col_split_kernel[(b_dim, n_splits, triton.cdiv(n_dim, 64))](
                        g_c,
                        vc_part,
                        m_dim,
                        n_dim,
                        n_splits,
                        rows_per_split,
                        BLOCK_M=32,
                        BLOCK_N=64,
                        num_warps=4,
                    )
                    vc_cur = vc_part.sum(dim=1) if n_splits > 1 else vc_part.squeeze(1)
                    vr = st["v_r"].view(b_dim, m_dim)
                    vc = st["v_c"].view(b_dim, n_dim)
                    vr.mul_(b2).add_(vr_cur, alpha=one_minus_b2)
                    vc.mul_(b2).add_(vc_cur, alpha=one_minus_b2)
                    v_mean = vr.mean(dim=-1).clamp_min(1e-12).contiguous()

                    n_elem = int(p.numel())
                    block = 1024
                    seed_m = ((self._seed + self.step_num * 1000003 + p_idx * 9176) & 0x7FFFFFFF) | 1
                    seed_w = ((seed_m ^ 0x5A5A5A5A) & 0x7FFFFFFF) | 1
                    _fused_sr_factored_adamw_kernel[(triton.cdiv(n_elem, block),)](
                        p.data,
                        g_c,
                        st["m"],
                        vr,
                        vc,
                        v_mean,
                        m_dim,
                        n_dim,
                        n_elem,
                        lr,
                        wd,
                        b1,
                        one_minus_b1,
                        inv_bc1,
                        inv_bc2,
                        self.eps,
                        seed_m,
                        seed_w,
                        CAUTIOUS_WD=self.cautious_wd,
                        BLOCK=block,
                        num_warps=4,
                    )
                else:
                    g = p.grad.float()
                    m_f = st["m"].float().mul_(b1).add_(g, alpha=one_minus_b1)
                    if is_bf16:
                        _copy_fp32_to_bf16_sr_ref_(st["m"], m_f)
                    else:
                        st["m"].copy_(m_f)
                    g2 = g.square()
                    if use_factored:
                        vr = st["v_r"].mul_(b2).add_(g2.mean(dim=-1), alpha=one_minus_b2)
                        vc = st["v_c"].mul_(b2).add_(g2.mean(dim=-2), alpha=one_minus_b2)
                        v_mean = vr.mean(dim=-1, keepdim=True).clamp(min=1e-12)
                        v_est = (vr.unsqueeze(-1) * vc.unsqueeze(-2)) / v_mean.unsqueeze(-1)
                        denom = (v_est * inv_bc2).sqrt_().add_(self.eps)
                    else:
                        v = st["v"].mul_(b2).add_(g2, alpha=one_minus_b2)
                        denom = (v * inv_bc2).sqrt_().add_(self.eps)
                    update = (m_f * inv_bc1).div_(denom)
                    eff_wd = wd if p.ndim >= 2 else 0.0
                    w_f = p.float()
                    if eff_wd > 0.0:
                        if self.cautious_wd:
                            wd_mask = (update * w_f > 0.0).float()
                            w_f.add_(w_f * wd_mask, alpha=-lr * eff_wd)
                        else:
                            w_f.mul_(1.0 - lr * eff_wd)
                    w_f.add_(update, alpha=-lr)
                    if is_bf16:
                        _copy_fp32_to_bf16_sr_ref_(p.data, w_f)
                    else:
                        p.data.copy_(w_f)


_MUON_EXCLUDED_SUBSTRS: tuple[str, ...] = (
    "embed_tokens",
    "lm_head",
    "engrams",
    "ples",
    "ep_bank",
    "ekv_bank",
    "mlp.gate",
    "relative_position_bias",
    "sink_proj",
    "copy_pointer",
    "conv",
    "norm",
)


def is_inkling2_muon_param(name: str, p: torch.Tensor) -> bool:
    """Return True iff `p` is an Inkling-2 hidden 2D/3D weight matrix eligible for PolarExpress NorMuon."""
    if not p.requires_grad or p.dtype != torch.bfloat16 or p.ndim not in (2, 3):
        return False
    if min(int(p.shape[-2]), int(p.shape[-1])) < 64:
        return False
    return not any(sub in name for sub in _MUON_EXCLUDED_SUBSTRS)


class FusedPolarExpressNorMuonSR:
    """Low-VRAM Batched PolarExpress-5 NorMuon + CautiousWD + Philox SR-BF16 for 3.76B Looped MoE.

    Uses the exact same `~7.5 GB` BF16 1st-moment footprint as `FusedStochasticBF16FactoredAdamW`
    (actually ~150 MB LESS state VRAM by replacing `(v_r, v_c)` with tiny per-row FP32 `v_row`!)
    while applying:
      1. **Nesterov BF16 Philox SR Momentum** (single-pass Triton kernel).
      2. **Batched 5-step Polar Express Orthogonalization** (`polar_express_triton`: upper-triangular
         `symm_xxt_triton` on all `32x` MoE expert slices `[64, 384, 2304]` / `[32, 384, 2304]`
         with clean gate/up splitting, cuBLAS BF16 Tensor Cores on dense attention projections).
      3. **NorMuon Per-Row Variance Normalization** + **Exact Moonlight `0.2` Elementwise RMS
         Matching** (1:1 LR parity with AdamW across all matrix shapes, zero dead-expert noise).
      4. **Cautious Weight Decay (`(u * w) > 0`) + Philox IEEE-754 SR BF16 Store**, protecting
         converged pretrained subspaces during Continued Pretraining (CPT).
      5. **Fused Factored AdamW + CautiousWD** on embeddings, `lm_head`, routers, Engram/PLE
         tables, Copy-Pointer, and 1D norms/convs/scalars.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        lr_base: float = 1.0e-4,
        lr_graft: float = 1.0e-3,
        lr_sparse_bank: float | None = None,
        weight_decay: float = 0.01,
        muon_beta1: float = 0.95,
        muon_beta2: float = 0.95,
        adam_betas: tuple[float, float] = (0.9, 0.95),
        ns_steps: int = 5,
        nesterov: bool = True,
        rms_target: float = 0.20,
        cautious_wd: bool = True,
        seed: int = 1337,
    ) -> None:
        self.muon_beta1 = float(muon_beta1)
        self.muon_beta2 = float(muon_beta2)
        self.ns_steps = int(ns_steps)
        self.nesterov = bool(nesterov)
        self.rms_target = float(rms_target)
        self.cautious_wd = bool(cautious_wd)
        self._seed = int(seed)
        self.step_num = 0
        self.muon_state: dict[int, dict[str, Any]] = {}

        base_ids = {id(p) for p in model.base_parameters()} if hasattr(model, "base_parameters") else set()
        graft_mult = float(lr_graft) / max(1e-12, float(lr_base))
        eff_lr_sparse = float(lr_graft if lr_sparse_bank is None else lr_sparse_bank)
        sparse_mult = eff_lr_sparse / max(1e-12, float(lr_base))

        muon_base: list[tuple[str, nn.Parameter]] = []
        muon_graft: list[tuple[str, nn.Parameter]] = []
        adam_base: list[nn.Parameter] = []
        adam_graft: list[nn.Parameter] = []
        adam_sparse: list[nn.Parameter] = []

        seen: set[int] = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            is_base = (id(p) in base_ids) if base_ids else True
            if is_inkling2_muon_param(name, p):
                (muon_base if is_base else muon_graft).append((name, p))
            elif (not is_base) and (("ekv_bank" in name) or ("ep_bank" in name)):
                adam_sparse.append(p)
            else:
                (adam_base if is_base else adam_graft).append(p)

        self._muon_groups: list[dict[str, Any]] = []
        if muon_base:
            self._muon_groups.append(
                {
                    "params": [p for _, p in muon_base],
                    "names": [n for n, _ in muon_base],
                    "lr": float(lr_base),
                    "lr_mult": 1.0,
                    "weight_decay": float(weight_decay),
                    "is_muon": True,
                }
            )
        if muon_graft:
            self._muon_groups.append(
                {
                    "params": [p for _, p in muon_graft],
                    "names": [n for n, _ in muon_graft],
                    "lr": float(lr_graft),
                    "lr_mult": graft_mult,
                    "weight_decay": float(weight_decay),
                    "is_muon": True,
                }
            )

        adam_pgs: list[dict[str, Any]] = []
        if adam_base:
            adam_pgs.append(
                {
                    "params": adam_base,
                    "lr": float(lr_base),
                    "lr_mult": 1.0,
                    "weight_decay": float(weight_decay),
                    "is_muon": False,
                }
            )
        if adam_graft:
            adam_pgs.append(
                {
                    "params": adam_graft,
                    "lr": float(lr_graft),
                    "lr_mult": graft_mult,
                    "weight_decay": float(weight_decay),
                    "is_muon": False,
                }
            )
        if adam_sparse:
            adam_pgs.append(
                {
                    "params": adam_sparse,
                    "lr": eff_lr_sparse,
                    "lr_mult": sparse_mult,
                    "weight_decay": float(weight_decay),
                    "is_muon": False,
                    "is_sparse_bank": True,
                }
            )

        self.adamw = FusedStochasticBF16FactoredAdamW(
            adam_pgs,
            betas=adam_betas,
            weight_decay=weight_decay,
            seed=seed + 7919,
            cautious_wd=cautious_wd,
        )
        self.param_groups: list[dict[str, Any]] = [*self._muon_groups, *self.adamw.param_groups]
        self.n_muon_params = sum(p.numel() for pg in self._muon_groups for p in pg["params"])
        self.n_adam_params = sum(p.numel() for pg in self.adamw.param_groups for p in pg["params"])

    def zero_grad(self, set_to_none: bool = True) -> None:
        if set_to_none:
            for pg in self.param_groups:
                for p in pg["params"]:
                    p.grad = None
        else:
            grads = [p.grad for pg in self.param_groups for p in pg["params"] if p.grad is not None]
            if grads:
                torch._foreach_zero_(grads)

    @torch.no_grad()
    def step(self) -> None:
        from model1.kernels.triton.muon import polar_express_triton

        self.step_num += 1
        b1 = self.muon_beta1
        one_m_b1 = 1.0 - b1
        b2 = self.muon_beta2
        one_m_b2 = 1.0 - b2
        bc2 = 1.0 - b2**self.step_num
        inv_bc2 = 1.0 / bc2
        use_triton = HAS_TRITON

        p_idx = 0
        for pg in self._muon_groups:
            lr = float(pg["lr"])
            wd = float(pg["weight_decay"])
            names: list[str] = pg["names"]
            params: list[nn.Parameter] = pg["params"]

            # Group 2D dense params by exact shape for fast batched PolarExpress (cap batch=4 for <60 MB scratch)
            dense_buckets: dict[tuple[int, int, bool], list[tuple[int, nn.Parameter]]] = {}
            moe_list: list[tuple[int, str, nn.Parameter]] = []

            for name, p in zip(names, params, strict=True):
                if p.grad is None:
                    continue
                p_idx += 1
                pid = id(p)
                st = self.muon_state.get(pid)
                split_gu = ("gate_up" in name) and (int(p.shape[-2]) % 2 == 0)
                if p.ndim == 3:
                    b_s = int(p.shape[0]) * (2 if split_gu else 1)
                    m_s = int(p.shape[1]) // (2 if split_gu else 1)
                else:
                    b_s = 2 if split_gu else 1
                    m_s = int(p.shape[0]) // (2 if split_gu else 1)
                if st is None:
                    st = {
                        "m": torch.zeros_like(p, dtype=torch.bfloat16),
                        "v_row": torch.zeros((b_s, m_s), device=p.device, dtype=torch.float32),
                    }
                    self.muon_state[pid] = st

                if p.ndim == 3:
                    moe_list.append((p_idx, name, p))
                else:
                    dense_buckets.setdefault((int(p.shape[0]), int(p.shape[1]), split_gu), []).append((p_idx, p))

            def _make_nesterov_buf(p_tensor: nn.Parameter, idx_i: int) -> torch.Tensor:
                st_i = self.muon_state[id(p_tensor)]
                g_c = p_tensor.grad.contiguous()
                if g_c.dtype != torch.bfloat16:
                    g_c = g_c.to(torch.bfloat16)
                buf = torch.empty_like(g_c)
                n_el = int(p_tensor.numel())
                seed_m = ((self._seed + self.step_num * 1000003 + idx_i * 9176) & 0x7FFFFFFF) | 1
                if use_triton and p_tensor.is_cuda and p_tensor.is_contiguous():
                    block = 1024
                    _muon_momentum_nesterov_sr_kernel[(triton.cdiv(n_el, block),)](
                        g_c,
                        st_i["m"],
                        buf,
                        n_el,
                        b1,
                        one_m_b1,
                        seed_m,
                        NESTEROV=self.nesterov,
                        BLOCK=block,
                        num_warps=4,
                    )
                else:
                    m_f = st_i["m"].float().mul_(b1).add_(g_c.float(), alpha=one_m_b1)
                    _copy_fp32_to_bf16_sr_ref_(st_i["m"], m_f)
                    out_f = m_f.mul(b1).add_(g_c.float(), alpha=one_m_b1) if self.nesterov else m_f
                    buf.copy_(out_f.to(torch.bfloat16))
                return buf

            def _apply_normuon_update(
                p_tensor: nn.Parameter,
                orth_3d: torch.Tensor,
                raw_norms: torch.Tensor,
                idx_i: int,
                lr_val: float,
                wd_val: float,
            ) -> None:
                st_i = self.muon_state[id(p_tensor)]
                vr = st_i["v_row"]  # [B_s, M_s] FP32
                seed_w = (((self._seed + self.step_num * 1000003 + idx_i * 9176) ^ 0x5A5A5A5A) & 0x7FFFFFFF) | 1

                if (
                    use_triton
                    and p_tensor.is_cuda
                    and p_tensor.is_contiguous()
                    and orth_3d.dtype == torch.bfloat16
                ):
                    o_c = orth_3d.contiguous()
                    b_s, m_s, n_s = int(o_c.shape[0]), int(o_c.shape[1]), int(o_c.shape[2])
                    rnsq = torch.empty((b_s, m_s), device=p_tensor.device, dtype=torch.float32)
                    _normuon_row_ema_sumsq_kernel[(b_s, triton.cdiv(m_s, 16))](
                        o_c,
                        vr,
                        rnsq,
                        m_s,
                        n_s,
                        b2,
                        one_m_b2,
                        inv_bc2,
                        BLOCK_M=16,
                        BLOCK_N=128,
                        num_warps=4,
                    )
                    slice_rms = rnsq.mean(dim=-1).sqrt().clamp_min(1e-8)
                    active = (raw_norms.reshape(-1) > 1e-9).to(torch.float32)
                    sscale = ((self.rms_target / slice_rms) * active).contiguous()
                    n_el = int(p_tensor.numel())
                    block = 1024
                    _normuon_fused_apply_sr_kernel[(triton.cdiv(n_el, block),)](
                        p_tensor.data,
                        o_c,
                        vr,
                        sscale,
                        m_s,
                        n_s,
                        n_el,
                        lr_val,
                        wd_val,
                        inv_bc2,
                        seed_w,
                        CAUTIOUS_WD=self.cautious_wd,
                        BLOCK=block,
                        num_warps=4,
                    )
                else:
                    of = orth_3d.float()  # [B_s, M_s, N_s]
                    row_sq = of.square().mean(dim=-1)
                    vr.mul_(b2).add_(row_sq, alpha=one_m_b2)
                    v_hat = (vr * inv_bc2).clamp_min(1e-12)
                    o_nor = of * torch.rsqrt(v_hat).unsqueeze(-1)
                    slice_rms = o_nor.square().mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-8)
                    active = (raw_norms > 1e-9).to(torch.float32)
                    upd = (o_nor * ((self.rms_target / slice_rms) * active)).reshape_as(p_tensor).contiguous()
                    w_f = p_tensor.float()
                    if wd_val > 0.0:
                        if self.cautious_wd:
                            w_f.add_(w_f * (upd * w_f > 0.0).float(), alpha=-lr_val * wd_val)
                        else:
                            w_f.mul_(1.0 - lr_val * wd_val)
                    w_f.add_(upd, alpha=-lr_val)
                    _copy_fp32_to_bf16_sr_ref_(p_tensor.data, w_f)

            # 1. Process 3D MoE expert tensors one layer at a time (all 32 experts batched in 1 kernel!)
            for idx_i, name, p in moe_list:
                split_gu = ("gate_up" in name) and (int(p.shape[1]) % 2 == 0)
                buf = _make_nesterov_buf(p, idx_i)
                e_cnt, m_raw, n_raw = int(p.shape[0]), int(p.shape[1]), int(p.shape[2])
                buf_3d = buf.view(e_cnt * 2, m_raw // 2, n_raw) if split_gu else buf
                orth, raw_norms = polar_express_triton(
                    buf_3d, n_steps=self.ns_steps, safety_factor=1.01, return_norms=True
                )
                _apply_normuon_update(p, orth, raw_norms, idx_i, lr, wd)

            # 2. Process 2D dense hidden matrices in shape-matched batches
            for (m_raw, n_raw, split_gu), items in dense_buckets.items():
                chunk_sz = 24
                for c0 in range(0, len(items), chunk_sz):
                    sub = items[c0 : c0 + chunk_sz]
                    bufs = []
                    for idx_i, p in sub:
                        b_i = _make_nesterov_buf(p, idx_i)
                        bufs.append(b_i.view(2, m_raw // 2, n_raw) if split_gu else b_i.unsqueeze(0))
                    stacked = torch.cat(bufs, dim=0)  # [K_sub, M_s, N_s]
                    orth_all, raw_norms = polar_express_triton(
                        stacked, n_steps=self.ns_steps, safety_factor=1.01, return_norms=True
                    )
                    step_b = 2 if split_gu else 1
                    for j, (idx_i, p) in enumerate(sub):
                        s0 = j * step_b
                        _apply_normuon_update(
                            p, orth_all[s0 : s0 + step_b], raw_norms[s0 : s0 + step_b], idx_i, lr, wd
                        )

        # 3. Update AdamW-retained params (embed, lm_head, routers, engrams, PLE, 1D norms/convs)
        self.adamw.step()


class CpuSwaAverager:
    """Zero-GPU-VRAM CPU-RAM late-stage Stochastic Weight Averaging (SWA) for 3.76B CPT."""

    def __init__(self, model: nn.Module) -> None:
        self._avg: dict[str, torch.Tensor] = {}
        self._backup: dict[str, torch.Tensor] = {}
        self.n_snapshots = 0
        self._param_names = [n for n, p in model.named_parameters() if p.requires_grad]

    @torch.no_grad()
    def update(self, model: nn.Module) -> int:
        self.n_snapshots += 1
        inv_n = 1.0 / float(self.n_snapshots)
        pmap = dict(model.named_parameters())
        for n in self._param_names:
            p_cpu = pmap[n].detach().to(device="cpu", dtype=torch.float32)
            if self.n_snapshots == 1:
                self._avg[n] = p_cpu
            else:
                self._avg[n].mul_(1.0 - inv_n).add_(p_cpu, alpha=inv_n)
        return self.n_snapshots

    @torch.no_grad()
    def swap_in(self, model: nn.Module) -> None:
        if self.n_snapshots == 0:
            return
        pmap = dict(model.named_parameters())
        self._backup = {}
        for n in self._param_names:
            p = pmap[n]
            self._backup[n] = p.detach().to(device="cpu").clone()
            p.data.copy_(self._avg[n].to(device=p.device, dtype=p.dtype))

    @torch.no_grad()
    def restore(self, model: nn.Module) -> None:
        if not self._backup:
            return
        pmap = dict(model.named_parameters())
        for n, orig in self._backup.items():
            p = pmap[n]
            p.data.copy_(orig.to(device=p.device, dtype=p.dtype))
        self._backup = {}


# =============================================================================
# 2. Stateless, Dynamo-Fullgraph Inkling-2 Primitives
# =============================================================================

_BLOCK_MASK_CACHE: dict[tuple[int, str], Any] = {}


def _get_causal_block_mask(seq_len: int, device: torch.device) -> Any:
    key = (int(seq_len), str(device))
    if key not in _BLOCK_MASK_CACHE:
        _BLOCK_MASK_CACHE[key] = create_block_mask(
            lambda b, h, q_idx, kv_idx: q_idx >= kv_idx,
            B=None,
            H=None,
            Q_LEN=seq_len,
            KV_LEN=seq_len,
            device=device,
        )
    return _BLOCK_MASK_CACHE[key]


def _unweighted_rmsnorm(x: torch.Tensor, *, out_dtype: torch.dtype | None = None, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return y.to(dtype=out_dtype) if out_dtype is not None else y


def _unweighted_rmsnorm_f32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return _unweighted_rmsnorm(x, out_dtype=torch.float32, eps=eps)


def _fast_block_attn_res(
    normed_blocks: torch.Tensor,
    partial: torch.Tensor,
    query: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Zero-cat Blackwell Triton BlockAttentionResidual (saves ~7.1 GB VRAM & ~4.5x faster than Inductor!)."""
    from model1.kernels.triton import multi_query_block_attn_res_triton

    return multi_query_block_attn_res_triton(normed_blocks, partial, query).unbind(-2)


def _fast_message_attn_res(
    normed_prev_blocks: torch.Tensor,
    prev_hidden: torch.Tensor,
    query_row: torch.Tensor,
) -> torch.Tensor:
    """Zero-cat Blackwell Triton MessageAttentionResidual (kills wmma 16x16 & gemv2N fallbacks!)."""
    from model1.kernels.triton import multi_query_block_attn_res_triton

    return multi_query_block_attn_res_triton(normed_prev_blocks, prev_hidden, query_row)


def _fast_short_conv_4tap(hidden_states: torch.Tensor, conv_weight: torch.Tensor) -> torch.Tensor:
    """Zero-padding Blackwell Triton 4-tap causal depthwise conv + residual / sqrt(5) (saves 5.25 GB VRAM!)."""
    from model1.kernels.triton import short_conv_4tap_triton

    return short_conv_4tap_triton(hidden_states, conv_weight)


def _fast_dyn_short_conv_4tap(
    hidden_states: torch.Tensor,
    dynamic_input: torch.Tensor,
    static_weight: torch.Tensor,
    weight_proj: nn.Linear,
    num_heads: int,
) -> torch.Tensor:
    """Exact dynamic 4-tap causal conv without materializing `[B, T, H, Dh, 4]` 5D windows."""
    input_dtype = hidden_states.dtype
    bsz, seq_len, hidden_size = hidden_states.shape
    head_dim = hidden_size // num_heads
    dw = weight_proj(dynamic_input).float().view(bsz, seq_len, num_heads, 1, 4)
    # static_weight: [4, hidden_size] -> [1, 1, H, Dh, 4] (tap 0 = lag 0, tap 3 = lag 3)
    sw = static_weight.float().T.view(1, 1, num_heads, head_dim, 4)
    hs = hidden_states.float().view(bsz, seq_len, num_heads, head_dim)
    xp = F.pad(hs, (0, 0, 0, 0, 3, 0))
    y = (
        xp[:, 3:, :, :] * (sw[..., 0] + dw[..., 0])
        + xp[:, 2:-1, :, :] * (sw[..., 1] + dw[..., 1])
        + xp[:, 1:-2, :, :] * (sw[..., 2] + dw[..., 2])
        + xp[:, :-3, :, :] * (sw[..., 3] + dw[..., 3])
    )
    return ((y + hs) * (9.0**-0.5)).reshape(bsz, seq_len, hidden_size).to(dtype=input_dtype)


def _fast_message_gate(
    gate_mod: nn.Module,
    h: torch.Tensor,
    h_norm: torch.Tensor,
    msg: torch.Tensor,
) -> torch.Tensor:
    """Zero-cat BF16 Inkling2LoopMessageGate (avoids [B*T, 2D] concat & FP32 copies -> saves ~10.5 GB VRAM!)."""
    w_down = gate_mod.down_proj.weight
    w_dt = w_down.dtype
    d_model = h_norm.shape[-1]
    m_norm = _unweighted_rmsnorm(msg, out_dtype=w_dt)
    gh = (F.linear(h_norm.to(w_dt), w_down[:, :d_model]) + F.linear(m_norm, w_down[:, d_model:])).float()
    fg = torch.tanh(gate_mod.forget_gate_proj(gh))
    mg = torch.tanh(gate_mod.message_gate_proj(gh))
    return ((1.0 - fg) * h.float() + mg * msg.float()).to(h.dtype)


def _fast_linear(
    x: torch.Tensor,
    lin: nn.Linear,
    use_fp8: bool,
    cached_w: tuple[torch.Tensor, ...] | None = None,
    *,
    use_nvfp4: bool = False,
    nvfp4_dw_precision: str = "fp8",
) -> torch.Tensor:
    if (
        (use_nvfp4 or use_fp8)
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and lin.weight.dtype == torch.bfloat16
        and min(lin.in_features, lin.out_features) >= 1536
        and max(lin.in_features, lin.out_features) >= 2048
    ):
        if use_nvfp4:
            from model1.kernels.triton import nvfp4_linear_triton

            return nvfp4_linear_triton(
                x,
                lin.weight,
                bias=lin.bias,
                cached_w=cached_w,  # type: ignore[arg-type]
                dw_precision=nvfp4_dw_precision,
            )
        from model1.kernels.triton import fp8_linear_triton

        return fp8_linear_triton(x, lin.weight, bias=lin.bias, cached_w=cached_w)  # type: ignore[arg-type]
    return F.linear(x, lin.weight, lin.bias)


def _fast_self_attn(
    attn: nn.Module,
    q_in: torch.Tensor,
    k_in: torch.Tensor | None,
    v_in: torch.Tensor | None,
    position_ids: torch.Tensor,
    block_mask: Any,
    *,
    is_full: bool,
    use_fp8: bool,
    use_nvfp4: bool = False,
    nvfp4_dw_precision: str = "fp8",
    use_fast_rpb_attn: bool = False,
    fp8_w: dict[str, tuple[torch.Tensor, ...]] | None = None,
    ekv_k: torch.Tensor | None = None,
    ekv_v: torch.Tensor | None = None,
    ekv_scale_k: torch.Tensor | None = None,
    ekv_scale_v: torch.Tensor | None = None,
    reused_k_ctx: torch.Tensor | None = None,
    reused_v_ctx: torch.Tensor | None = None,
    ekv_p2_stage: nn.Module | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Inkling2Loop{Sliding,Full}Attention + optional Engram-TALA & Zero-Atomic Flash-RPB-Sink."""
    bsz, seq_len, _ = q_in.shape
    head_dim = int(attn.head_dim)
    num_heads = int(attn.num_heads)
    n_kv = int(attn.num_key_value_heads)
    fw = fp8_w or {}

    # Q, K, V, O_gate projections: fuse 4-way QKV+Og (sliding non-msg) or 2-way Q+Og (all other layers!)
    same_qkv = (k_in is q_in) and (v_in is q_in) and (reused_k_ctx is None) and (reused_v_ctx is None)
    o_gate_raw: torch.Tensor | None = None
    if use_nvfp4 and same_qkv and ("qkvg" in fw):
        from model1.kernels.triton import nvfp4_linear_qkvg_triton

        q_lin, k_lin, v_lin, o_gate_raw = nvfp4_linear_qkvg_triton(
            q_in,
            attn.q_proj.linear.weight,
            attn.k_proj.linear.weight,
            attn.v_proj.linear.weight,
            attn.o_proj.gate_proj.weight,
            cached_w=fw["qkvg"],  # type: ignore[arg-type]
            dw_precision=nvfp4_dw_precision,
        )
    elif use_nvfp4 and ("qog" in fw):
        from model1.kernels.triton import nvfp4_linear_pair_triton

        q_lin, o_gate_raw = nvfp4_linear_pair_triton(
            q_in,
            attn.q_proj.linear.weight,
            attn.o_proj.gate_proj.weight,
            cached_w=fw["qog"],  # type: ignore[arg-type]
            dw_precision=nvfp4_dw_precision,
        )
        k_lin = None
        v_lin = None
    elif use_fp8 and same_qkv and ("qkvg" in fw):
        from model1.kernels.triton import fp8_linear_qkvg_triton

        q_lin, k_lin, v_lin, o_gate_raw = fp8_linear_qkvg_triton(
            q_in,
            attn.q_proj.linear.weight,
            attn.k_proj.linear.weight,
            attn.v_proj.linear.weight,
            attn.o_proj.gate_proj.weight,
            cached_w=fw["qkvg"],  # type: ignore[arg-type]
        )
    elif use_fp8 and ("qog" in fw):
        from model1.kernels.triton import fp8_linear_pair_triton

        q_lin, o_gate_raw = fp8_linear_pair_triton(
            q_in,
            attn.q_proj.linear.weight,
            attn.o_proj.gate_proj.weight,
            cached_w=fw["qog"],  # type: ignore[arg-type]
        )
        k_lin = None
        v_lin = None
    else:
        q_lin = _fast_linear(
            q_in,
            attn.q_proj.linear,
            use_fp8,
            fw.get("q"),
            use_nvfp4=use_nvfp4,
            nvfp4_dw_precision=nvfp4_dw_precision,
        )
        k_lin = None
        v_lin = None

    q = q_lin.view(bsz, seq_len, num_heads, head_dim)
    q = attn.q_proj.norm(q, position_ids).transpose(1, 2)

    # K projection + 4-tap sconv (or Pass-1 reuse!) + optional Engram-KV + Stage residual + L2Clip
    if reused_k_ctx is not None:
        k_ctx = reused_k_ctx
    else:
        assert k_in is not None
        k_ctx = (
            k_lin
            if k_lin is not None
            else _fast_linear(
                k_in,
                attn.k_proj.linear,
                use_fp8,
                fw.get("k"),
                use_nvfp4=use_nvfp4,
                nvfp4_dw_precision=nvfp4_dw_precision,
            )
        )
        if is_full:
            k_ctx = _fast_dyn_short_conv_4tap(
                k_ctx, k_in, attn.k_proj.sconv.static_weight, attn.k_proj.sconv.weight_proj, n_kv
            )
        else:
            k_ctx = _fast_short_conv_4tap(k_ctx, attn.k_proj.sconv.conv1d.weight)
    k_h = k_ctx.view(bsz, seq_len, n_kv, head_dim)
    if ekv_k is not None:
        ek_h = ekv_k.view(bsz, seq_len, n_kv, head_dim)
        if ekv_scale_k is not None:
            ek_h = ek_h * (1.0 + ekv_scale_k).to(dtype=ek_h.dtype).view(1, 1, n_kv, 1)
        k_h = k_h + ek_h
    if reused_k_ctx is not None and ekv_p2_stage is not None:
        k_h = k_h + ekv_p2_stage.forward_k(q_in).view(bsz, seq_len, n_kv, head_dim)
    k = attn.k_proj.norm(k_h).transpose(1, 2)

    # V projection + 4-tap sconv (or Pass-1 reuse!) + optional Engram-KV + Stage residual + RMSNorm
    if reused_v_ctx is not None:
        v_ctx = reused_v_ctx
    else:
        assert v_in is not None
        v_ctx = (
            v_lin
            if v_lin is not None
            else _fast_linear(
                v_in,
                attn.v_proj.linear,
                use_fp8,
                fw.get("v"),
                use_nvfp4=use_nvfp4,
                nvfp4_dw_precision=nvfp4_dw_precision,
            )
        )
        if is_full:
            v_ctx = _fast_dyn_short_conv_4tap(
                v_ctx, v_in, attn.v_proj.sconv.static_weight, attn.v_proj.sconv.weight_proj, n_kv
            )
        else:
            v_ctx = _fast_short_conv_4tap(v_ctx, attn.v_proj.sconv.conv1d.weight)
    v_h = v_ctx.view(bsz, seq_len, n_kv, head_dim)
    if ekv_v is not None:
        ev_h = ekv_v.view(bsz, seq_len, n_kv, head_dim)
        if ekv_scale_v is not None:
            ev_h = ev_h * (1.0 + ekv_scale_v).to(dtype=ev_h.dtype).view(1, 1, n_kv, 1)
        v_h = v_h + ev_h
    if reused_v_ctx is not None and ekv_p2_stage is not None:
        v_h = v_h + ekv_p2_stage.forward_v(q_in).view(bsz, seq_len, n_kv, head_dim)
    v = attn.v_proj.norm(v_h).transpose(1, 2)

    # Relative position bias features [B, H, T, 16] + Attention + Sink gate
    rpb = attn.relative_position_bias
    rs = rpb.linear(q_in).view(bsz, seq_len, num_heads, -1)
    rs = rpb.norm(rs, position_ids).transpose(1, 2)
    sinks = attn.sink_proj(q_in).transpose(1, 2)  # [B, H, T]

    if use_fast_rpb_attn:
        from model1.kernels.triton import flash_rpb_sink_triton

        out_h, _lse = flash_rpb_sink_triton(q, k, v, rs, rpb.proj, sinks, sm_scale=float(attn.scaling))
        out = out_h.transpose(1, 2).reshape(bsz, seq_len, -1)
    else:
        rel_logits = rs @ rpb.proj
        max_d = int(rel_logits.shape[-1]) - 1

        def smod(score: torch.Tensor, b: Any, h: Any, q_idx: Any, kv_idx: Any) -> torch.Tensor:
            dist = (q_idx - kv_idx).clamp(0, max_d)
            return score + rel_logits[b, h, q_idx, dist]

        out_h, lse = flex_attention(
            q,
            k,
            v,
            score_mod=smod,
            block_mask=block_mask,
            scale=float(attn.scaling),
            enable_gqa=True,
            return_lse=True,
        )
        gate = torch.sigmoid(lse.float() - sinks.float()).unsqueeze(-1)
        out = (out_h.float() * gate).to(q.dtype).transpose(1, 2).reshape(bsz, seq_len, -1)

    # Gated output projection (reusing fused o_gate_raw when computed alongside Q!)
    og_pre = (
        o_gate_raw
        if o_gate_raw is not None
        else _fast_linear(
            q_in,
            attn.o_proj.gate_proj,
            use_fp8,
            fw.get("og"),
            use_nvfp4=use_nvfp4,
            nvfp4_dw_precision=nvfp4_dw_precision,
        )
    )
    o_gate = torch.sigmoid(og_pre.float())
    out = (out.float() * o_gate).to(out.dtype)
    # O_proj [3072, 2304] is 1.19x faster AND higher precision (28.5 dB) in Step-Cached FP8 than NVFP4 on sm_120!
    return (
        _fast_linear(
            out,
            attn.o_proj.linear,
            use_fp8 or use_nvfp4,
            fw.get("o"),
            use_nvfp4=False,
            nvfp4_dw_precision=nvfp4_dw_precision,
        ),
        k_ctx,
        v_ctx,
    )


def _fast_moe_with_hub(
    mlp: nn.Module,
    hidden_states: torch.Tensor,
    pass_bias: torch.Tensor | None,
    shared_hub: nn.Module | None,
    *,
    use_fp8: bool,
    use_fp8_moe: bool = False,
    use_nvfp4: bool = False,
    use_nvfp4_moe: bool = False,
    nvfp4_dw_precision: str = "fp8",
    mlp_gate_softcap: float = 0.0,
    mlp_up_softcap: float = 0.0,
    fp8_w: dict[str, tuple[torch.Tensor, ...]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Inkling2LoopSparseMoeBlock + LoopMoEPassBias + SharedSwiGLUHub returning `(out, selected_experts)`."""
    bsz, seq_len, hidden_dim = hidden_states.shape
    hs_flat = hidden_states.reshape(-1, hidden_dim)
    fw = fp8_w or {}

    # Router in FP32 with optional pass_bias
    gate = mlp.gate
    logits = F.linear(hs_flat.float(), gate.weight)
    if pass_bias is not None:
        logits = logits + pass_bias
    scores = gate.score_fn(logits)
    indices = torch.topk(scores + gate.e_score_correction_bias, gate.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = (weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)) * gate.routed_scaling_factor

    # Zero-host-sync Blackwell Triton Grouped GEMM (NVFP4 Super-Fused or FP8!) + Zero-Atomic Top-K Unpermute!
    from model1.kernels.triton import (
        grouped_gemm_gather_triton,
        grouped_gemm_nvfp4_gather_triton,
        grouped_gemm_nvfp4_swiglu_down_triton,
        grouped_gemm_triton,
        moe_topk_unpermute_triton,
    )

    experts = mlp.experts
    num_tokens = hs_flat.size(0)
    num_top_k = indices.size(-1)
    expert_ids = indices.reshape(-1)

    expert_ids_g, perm = torch.sort(expert_ids)
    gather_idx = perm // num_top_k
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(perm.size(0), device=perm.device)
    inv_perm_2d = inv_perm.view(num_tokens, num_top_k)

    tokens_per_expert = torch.histc(expert_ids_g.int(), bins=experts.num_experts, min=0, max=experts.num_experts - 1)
    offsets = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)

    if use_nvfp4_moe:
        proj_out = grouped_gemm_nvfp4_gather_triton(
            hs_flat.to(experts.gate_up_proj.dtype),
            gather_idx,
            inv_perm_2d,
            experts.gate_up_proj.transpose(-2, -1),
            offsets,
            cached_w=fw.get("moe_gu"),  # type: ignore[arg-type]
        )
        down_out = grouped_gemm_nvfp4_swiglu_down_triton(
            proj_out,
            experts.down_proj.transpose(-2, -1),
            offsets,
            cached_w=fw.get("moe_down"),  # type: ignore[arg-type]
            gate_softcap=mlp_gate_softcap,
            up_softcap=mlp_up_softcap,
        )
    else:
        proj_out = grouped_gemm_gather_triton(
            hs_flat.to(experts.gate_up_proj.dtype),
            gather_idx,
            inv_perm_2d,
            experts.gate_up_proj.transpose(-2, -1),
            offsets,
            use_fp8=use_fp8_moe,
            cached_w=fw.get("moe_gu"),  # type: ignore[arg-type]
        )
        gate_part, up_part = proj_out.chunk(2, dim=-1)
        act_out = experts.act_fn(gate_part, up_part)
        down_out = grouped_gemm_triton(
            act_out.to(experts.down_proj.dtype),
            experts.down_proj.transpose(-2, -1),
            offsets,
            use_fp8=use_fp8_moe,
            cached_w=fw.get("moe_down"),  # type: ignore[arg-type]
        )

    routed = moe_topk_unpermute_triton(
        down_out,
        weights.float(),
        perm,
        inv_perm_2d,
    ).to(hidden_states.dtype)
    routed = routed.view(bsz, seq_len, hidden_dim)

    if shared_hub is not None:
        gu = _fast_linear(
            hidden_states,
            shared_hub.gate_up,
            use_fp8,
            fw.get("hub_gu"),
            use_nvfp4=use_nvfp4,
            nvfp4_dw_precision=nvfp4_dw_precision,
        )
        hg, hu = gu.chunk(2, dim=-1)
        hub_out = _fast_linear(
            F.silu(hg) * hu,
            shared_hub.down,
            use_fp8,
            fw.get("hub_down"),
            use_nvfp4=use_nvfp4,
            nvfp4_dw_precision=nvfp4_dw_precision,
        )
        routed = routed + hub_out

    return routed, tokens_per_expert


class _CompiledLayerBlock(nn.Module):
    """Stateless, Dynamo-fullgraph wrapper for one `Inkling2Loop*DecoderLayer` + its OSAI grafts."""

    def __init__(
        self,
        layer: nn.Module,
        *,
        is_full: bool,
        shared_hub: nn.Module | None,
        engram: nn.Module | None,
        ple: nn.Module | None,
        engram_ple: nn.Module | None = None,
        ekv_p2_stage: nn.Module | None = None,
        use_fp8: bool = False,
        use_fp8_moe: bool = False,
        use_nvfp4: bool = False,
        use_nvfp4_moe: bool = False,
        nvfp4_dw_precision: str = "fp8",
        mlp_gate_softcap: float = 0.0,
        mlp_up_softcap: float = 0.0,
        use_fast_rpb_attn: bool = False,
        fp8_w: dict[str, tuple[torch.Tensor, ...]] | None = None,
    ) -> None:
        super().__init__()
        self.layer = layer
        self.is_full = is_full
        self.shared_hub = shared_hub
        self.engram = engram
        self.ple = ple
        self.engram_ple = engram_ple
        self.ekv_p2_stage = ekv_p2_stage
        self.use_fp8 = use_fp8
        self.use_fp8_moe = use_fp8_moe
        self.use_nvfp4 = use_nvfp4
        self.use_nvfp4_moe = use_nvfp4_moe
        self.nvfp4_dw_precision = nvfp4_dw_precision
        self.mlp_gate_softcap = float(mlp_gate_softcap)
        self.mlp_up_softcap = float(mlp_up_softcap)
        self.use_fast_rpb_attn = use_fast_rpb_attn
        self.fp8_w = fp8_w or {}

    def forward(
        self,
        hidden_states: torch.Tensor,
        normed_block_states: torch.Tensor,
        position_ids: torch.Tensor,
        block_mask: Any,
        x0: torch.Tensor | None,
        alpha_x0_l: torch.Tensor | None,
        pass_bias: torch.Tensor | None,
        ple_ids: torch.Tensor | None,
        h_bi: torch.Tensor | None,
        h_tri: torch.Tensor | None,
        h_skip: torch.Tensor | None,
        e_bank: torch.Tensor | None,
        ep_pass_bias: torch.Tensor | None,
        normed_prev_blocks: torch.Tensor | None,
        prev_hidden: torch.Tensor | None,
        msg_query_row: torch.Tensor | None,
        ekv_k: torch.Tensor | None = None,
        ekv_v: torch.Tensor | None = None,
        ekv_scale_k: torch.Tensor | None = None,
        ekv_scale_v: torch.Tensor | None = None,
        reused_k_ctx: torch.Tensor | None = None,
        reused_v_ctx: torch.Tensor | None = None,
        save_kv_ctx: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        layer = self.layer
        dtype = hidden_states.dtype
        block_residual = hidden_states

        # 1. Pre-attention BlockAttentionResidual
        if layer.attention_input is None:
            if self.is_full:
                q_h = k_h = v_h = hidden_states
            else:
                attn_in = hidden_states
        else:
            ar_out = _fast_block_attn_res(normed_block_states, hidden_states, layer.attention_input.query)
            if self.is_full:
                q_h, k_h, v_h = ar_out
            else:
                attn_in = ar_out[0]

        # 2. Optional fused MessageAttentionResidual + MessageGates (passes 1 & 2 only; skips k/v gates on Pass-2 reuse!)
        mlp_msg: torch.Tensor | None = None
        k_in: torch.Tensor | None
        v_in: torch.Tensor | None
        if normed_prev_blocks is not None and prev_hidden is not None and msg_query_row is not None:
            messages = _fast_message_attn_res(normed_prev_blocks, prev_hidden, msg_query_row)
            q_msg, k_msg, v_msg, mlp_msg = messages.unbind(-2)
            if self.is_full:
                q_h = _fast_message_gate(layer.q_message_gate, q_h, _unweighted_rmsnorm(q_h, out_dtype=dtype), q_msg)
                q_in = layer.q_input_layernorm(q_h).to(dtype)
                if reused_k_ctx is None:
                    k_h = _fast_message_gate(layer.k_message_gate, k_h, _unweighted_rmsnorm(k_h, out_dtype=dtype), k_msg)
                    v_h = _fast_message_gate(layer.v_message_gate, v_h, _unweighted_rmsnorm(v_h, out_dtype=dtype), v_msg)
                    k_in = layer.k_input_layernorm(k_h).to(dtype)
                    v_in = layer.v_input_layernorm(v_h).to(dtype)
                else:
                    k_in = None
                    v_in = None
            else:
                a_n = _unweighted_rmsnorm(attn_in, out_dtype=dtype)
                q_in = layer.input_layernorm(_fast_message_gate(layer.q_message_gate, attn_in, a_n, q_msg)).to(dtype)
                if reused_k_ctx is None:
                    k_in = layer.input_layernorm(_fast_message_gate(layer.k_message_gate, attn_in, a_n, k_msg)).to(dtype)
                    v_in = layer.input_layernorm(_fast_message_gate(layer.v_message_gate, attn_in, a_n, v_msg)).to(dtype)
                else:
                    k_in = None
                    v_in = None
        else:
            if self.is_full:
                q_in = layer.q_input_layernorm(q_h).to(dtype)
                k_in = layer.k_input_layernorm(k_h).to(dtype)
                v_in = layer.v_input_layernorm(v_h).to(dtype)
            else:
                q_in = k_in = v_in = layer.input_layernorm(attn_in).to(dtype)

        # 3. Self-Attention + optional Engram-TALA KV sharing + post_attention_convolution
        attn_out, k_ctx, v_ctx = _fast_self_attn(
            layer.self_attn,
            q_in,
            k_in,
            v_in,
            position_ids,
            block_mask,
            is_full=self.is_full,
            use_fp8=self.use_fp8,
            use_nvfp4=self.use_nvfp4,
            nvfp4_dw_precision=self.nvfp4_dw_precision,
            use_fast_rpb_attn=self.use_fast_rpb_attn,
            fp8_w=self.fp8_w,
            ekv_k=ekv_k,
            ekv_v=ekv_v,
            ekv_scale_k=ekv_scale_k,
            ekv_scale_v=ekv_scale_v,
            reused_k_ctx=reused_k_ctx,
            reused_v_ctx=reused_v_ctx,
            ekv_p2_stage=self.ekv_p2_stage,
        )
        attn_out = _fast_short_conv_4tap(attn_out, layer.post_attention_convolution.conv1d.weight)

        # 4. Residual update & block boundary handling (keep residual in BF16 -> avoids 184 FP32 copies!)
        if layer.is_block_boundary:
            residual = attn_out
            nb_for_mlp = torch.cat(
                [normed_block_states, _unweighted_rmsnorm(block_residual, out_dtype=normed_block_states.dtype).unsqueeze(-2)],
                dim=-2,
            )
        else:
            residual = (block_residual.float() + attn_out.float()).to(dtype)
            nb_for_mlp = normed_block_states

        # 5. Pre-MLP BlockAttentionResidual + optional MLP MessageGate
        mlp_h = _fast_block_attn_res(nb_for_mlp, residual, layer.mlp_input.query)[0]
        if mlp_msg is not None:
            mlp_h = _fast_message_gate(layer.mlp_message_gate, mlp_h, _unweighted_rmsnorm(mlp_h, out_dtype=dtype), mlp_msg)

        # 6. Sparse MoE + SharedSwiGLUHub + post_mlp_convolution
        mlp_in = layer.post_attention_layernorm(mlp_h).to(dtype)
        mlp_out, sel_experts = _fast_moe_with_hub(
            layer.mlp,
            mlp_in,
            pass_bias,
            self.shared_hub,
            use_fp8=self.use_fp8,
            use_fp8_moe=self.use_fp8_moe,
            use_nvfp4=self.use_nvfp4,
            use_nvfp4_moe=self.use_nvfp4_moe,
            nvfp4_dw_precision=self.nvfp4_dw_precision,
            mlp_gate_softcap=self.mlp_gate_softcap,
            mlp_up_softcap=self.mlp_up_softcap,
            fp8_w=self.fp8_w,
        )
        mlp_out = _fast_short_conv_4tap(mlp_out, layer.post_mlp_convolution.conv1d.weight)
        out = (residual.float() + mlp_out.float()).to(dtype)

        # 7. Post-layer OSAI Grafts: Engram + PLE + Engram-PLE + X0 (exact same order as hook!)
        if self.engram is not None and h_bi is not None and h_tri is not None and h_skip is not None:
            out = out + self.engram(out, h_bi, h_tri, h_skip)
        if self.ple is not None and ple_ids is not None:
            out = out + self.ple(ple_ids)
        if self.engram_ple is not None and e_bank is not None:
            out = out + self.engram_ple(out, e_bank, ep_pass_bias)
        if alpha_x0_l is not None and x0 is not None:
            out = out + alpha_x0_l.to(dtype=dtype) * x0

        if save_kv_ctx:
            return out, sel_experts, k_ctx, v_ctx
        return out, sel_experts


# =============================================================================
# 3. Selective Activation Checkpointing Policy + Fast Grafted Engine
# =============================================================================

_SAC_SAVE_OPS = {
    torch.ops.aten.mm.default,
    torch.ops.aten._scaled_mm.default,
    torch.ops.aten._grouped_mm.default,
    torch.ops.aten.bmm.default,
    torch.ops.higher_order.flex_attention,
}


def _sac_policy(_ctx: Any, op: Any, *_args: Any, **_kwargs: Any) -> CheckpointPolicy:
    return CheckpointPolicy.MUST_SAVE if op in _SAC_SAVE_OPS else CheckpointPolicy.PREFER_RECOMPUTE


class FastGraftedInkling2Engine:
    """High-throughput compiled training & eval engine wrapping `OSAIInkling2GraftedForCausalLM`.

    Does NOT alter any parameter names or `state_dict` keys on `model`; checkpoints saved via
    `model.save_grafted_checkpoint()` remain 100% standard and reloadable anywhere.
    """

    def __init__(
        self,
        model: OSAIInkling2GraftedForCausalLM,
        *,
        seq_len: int = 1024,
        compile_layers: bool = True,
        ckpt_mode: str = "hybrid",
        ckpt_fraction: float = 0.35,
        use_fp8_linear: bool = False,
        use_fp8_moe: bool = False,
        use_nvfp4_linear: bool = False,
        use_nvfp4_moe: bool = False,
        nvfp4_dw_precision: str = "fp8",
        nvfp4_skip_edge_layers: int = 1,
        use_fp8_lm_head: bool = False,
        use_fast_rpb_attn: bool = False,
        use_cuda_graphs: bool = False,
        cache_fp8_weights: bool = True,
        router_bias_gamma: float = 1e-3,
    ) -> None:
        self.model = model
        self.base = model.base
        self.cfg = model.base.config
        self.gcfg = model.graft_cfg
        self.seq_len = int(seq_len)
        self.ckpt_mode = str(ckpt_mode)
        self.ckpt_fraction = float(ckpt_fraction)
        self.use_nvfp4_linear = bool(use_nvfp4_linear)
        self.use_nvfp4_moe = bool(use_nvfp4_moe)
        self.nvfp4_dw_precision = str(nvfp4_dw_precision)
        self.nvfp4_skip_edge_layers = int(nvfp4_skip_edge_layers)
        self.use_fp8_lm_head = bool(use_fp8_lm_head)
        # Edge layers (e.g. layers 0 & 23) automatically retain Step-Cached FP8 when NVFP4 is enabled!
        self.use_fp8_linear = bool(use_fp8_linear or self.use_nvfp4_linear)
        self.use_fp8_moe = bool(use_fp8_moe or self.use_nvfp4_moe)
        self.use_fast_rpb_attn = bool(use_fast_rpb_attn)
        self.cache_fp8_weights = bool(cache_fp8_weights)
        self.router_bias_gamma = float(router_bias_gamma)

        self.device = next(model.parameters()).device
        self.use_cuda_graphs = bool(use_cuda_graphs and compile_layers and self.device.type == "cuda")
        self.n_layers = int(self.cfg.num_hidden_layers)
        self.n_experts = int(self.cfg.n_routed_experts)
        self.core_s = int(self.cfg.loop_layer_index_start)
        self.core_e = int(self.cfg.loop_layer_index_end)
        self.n_passes = int(self.cfg.loop_num_passes)
        self.total_eff_layers = self.n_layers + (self.n_passes - 1) * (self.core_e - self.core_s)
        self.mlp_gate_softcap = float(getattr(self.cfg, "mlp_gate_softcap", 0.0) or 0.0)
        self.mlp_up_softcap = float(getattr(self.cfg, "mlp_up_softcap", 0.0) or 0.0)

        def _is_nvfp4_layer(li: int) -> bool:
            sk = self.nvfp4_skip_edge_layers
            return sk <= li < (self.n_layers - sk)

        # Static step-cached FP8/NVFP4 weight buffers (refreshed strictly in-place once per opt.step() -> 0 DtoD copies!)
        self._fp8_cache_specs: list[tuple[str, Any, tuple[torch.Tensor, ...]]] = []
        self._layer_fp8_w: list[dict[str, tuple[torch.Tensor, ...]]] = []
        if (
            self.cache_fp8_weights
            and (self.use_fp8_linear or self.use_fp8_moe or self.use_nvfp4_linear or self.use_nvfp4_moe)
            and self.device.type == "cuda"
        ):
            from model1.kernels.triton import (
                quantize_moe_weight_fp8_pair,
                quantize_moe_weight_nvfp4_2d_pair,
                quantize_weight_fp8_cat_pair,
                quantize_weight_fp8_pair,
                quantize_weight_nvfp4_2d_cat_pair,
            )

            for li in range(self.n_layers):
                layer = self.base.model.layers[li]
                is_full_l = self.cfg.layer_types[li] != "hybrid_sliding"
                is_core_l = self.core_s <= li < self.core_e
                hub = model.shared_hubs[li] if self.gcfg.enable_shared_hub else None
                fw: dict[str, tuple[torch.Tensor, ...]] = {}
                layer_nvfp4_lin = self.use_nvfp4_linear and _is_nvfp4_layer(li)
                layer_nvfp4_moe = self.use_nvfp4_moe and _is_nvfp4_layer(li)

                if layer_nvfp4_lin or self.use_fp8_linear:
                    q_cat = quantize_weight_nvfp4_2d_cat_pair if layer_nvfp4_lin else quantize_weight_fp8_cat_pair
                    k_cat = "nvfp4_cat" if layer_nvfp4_lin else "fp8_cat"
                    attn_m = layer.self_attn
                    if (not is_full_l) and (not is_core_l) and (not getattr(self.gcfg, "enable_engram_kv", False)):
                        # Preamble/Coda sliding layers: fuse 4-way (Q, K, V, O_gate) into 1 [8192, 2304] GEMM!
                        w_tup = (
                            attn_m.q_proj.linear.weight,
                            attn_m.k_proj.linear.weight,
                            attn_m.v_proj.linear.weight,
                            attn_m.o_proj.gate_proj.weight,
                        )
                        bufs = q_cat(w_tup)
                        fw["qkvg"] = bufs
                        self._fp8_cache_specs.append((k_cat, w_tup, bufs))
                    else:
                        # Core & Full layers: fuse 2-way (Q, O_gate) [6144, 2304] in NVFP4/FP8; K/V [512, 2304] stay exact BF16 (2.5-3.9x faster!)
                        w_qog = (attn_m.q_proj.linear.weight, attn_m.o_proj.gate_proj.weight)
                        bufs_qog = q_cat(w_qog)
                        fw["qog"] = bufs_qog
                        self._fp8_cache_specs.append((k_cat, w_qog, bufs_qog))
                    bufs_o = quantize_weight_fp8_pair(attn_m.o_proj.linear.weight)
                    fw["o"] = bufs_o
                    self._fp8_cache_specs.append(("fp8_lin", attn_m.o_proj.linear.weight, bufs_o))

                if layer_nvfp4_moe:
                    for key, w_p in (
                        ("moe_gu", layer.mlp.experts.gate_up_proj),
                        ("moe_down", layer.mlp.experts.down_proj),
                    ):
                        bufs = quantize_moe_weight_nvfp4_2d_pair(w_p.transpose(-2, -1))
                        fw[key] = bufs
                        self._fp8_cache_specs.append(("nvfp4_moe", w_p, bufs))
                elif self.use_fp8_moe:
                    for key, w_p in (
                        ("moe_gu", layer.mlp.experts.gate_up_proj),
                        ("moe_down", layer.mlp.experts.down_proj),
                    ):
                        bufs = quantize_moe_weight_fp8_pair(w_p)
                        fw[key] = bufs
                        self._fp8_cache_specs.append(("fp8_moe", w_p, bufs))
                self._layer_fp8_w.append(fw)
        else:
            self._layer_fp8_w = [{} for _ in range(self.n_layers)]

        # Optional Step-Cached Hybrid FP8(fwd+dX) + Exact BF16(dW) 200K LMHead (`1.28x` faster, zero-copy N=200058->200064!)
        self._lm_head_fp8_w: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if (
            self.use_fp8_lm_head
            and self.device.type == "cuda"
            and self.base.lm_head.weight.dtype == torch.bfloat16
            and self.base.lm_head.weight.shape[1] % 16 == 0
        ):
            from model1.kernels.triton import quantize_weight_fp8_pair

            lm_bufs = quantize_weight_fp8_pair(self.base.lm_head.weight)
            self._lm_head_fp8_w = lm_bufs
            self._fp8_cache_specs.append(("fp8_lin", self.base.lm_head.weight, lm_bufs))

        # Build stateless layer wrappers (referencing exact existing modules/parameters!)
        self._blocks: list[Any] = []
        blk_compile_mode = "reduce-overhead" if self.use_cuda_graphs else "default"
        ekv_stages = getattr(model, "ekv_p2_stage", None)
        for li in range(self.n_layers):
            layer = self.base.model.layers[li]
            is_full = self.cfg.layer_types[li] != "hybrid_sliding"
            hub = model.shared_hubs[li] if self.gcfg.enable_shared_hub else None
            eg = model.engrams[model.engram_sites_map[li]] if li in model.engram_sites_map else None
            ple = model.ples[li] if self.gcfg.enable_ple else None
            ep_l = model.ep_layers[li] if getattr(self.gcfg, "enable_engram_ple", False) else None
            p2_st = (
                ekv_stages[li - self.core_s]
                if (ekv_stages is not None and len(ekv_stages) > 0 and self.core_s <= li < self.core_e)
                else None
            )
            layer_nvfp4_lin = self.use_nvfp4_linear and _is_nvfp4_layer(li)
            layer_nvfp4_moe = self.use_nvfp4_moe and _is_nvfp4_layer(li)
            blk = _CompiledLayerBlock(
                layer,
                is_full=is_full,
                shared_hub=hub,
                engram=eg,
                ple=ple,
                engram_ple=ep_l,
                ekv_p2_stage=p2_st,
                use_fp8=self.use_fp8_linear and (not layer_nvfp4_lin),
                use_fp8_moe=self.use_fp8_moe and (not layer_nvfp4_moe),
                use_nvfp4=layer_nvfp4_lin,
                use_nvfp4_moe=layer_nvfp4_moe,
                nvfp4_dw_precision=self.nvfp4_dw_precision,
                mlp_gate_softcap=self.mlp_gate_softcap,
                mlp_up_softcap=self.mlp_up_softcap,
                use_fast_rpb_attn=self.use_fast_rpb_attn,
                fp8_w=self._layer_fp8_w[li],
            )
            self._blocks.append(torch.compile(blk, mode=blk_compile_mode) if compile_layers else blk)
        self._ep_bank_fn = (
            torch.compile(model.ep_bank)
            if (compile_layers and getattr(model, "ep_bank", None) is not None)
            else getattr(model, "ep_bank", None)
        )
        self._ekv_bank_fn = (
            torch.compile(model.ekv_bank)
            if (compile_layers and getattr(model, "ekv_bank", None) is not None)
            else getattr(model, "ekv_bank", None)
        )

        # Compiled zero-sync chunked vocab + copy-pointer slice op (zero FP32 logits, zero SliceBackward0 copy!)
        lm_fp8_w = self._lm_head_fp8_w
        n_valid_vocab = int(self.base.lm_head.weight.shape[0])

        def _slice_loss_op(
            h_c: torch.Tensor,
            lm_w: torch.Tensor,
            tgt_c: torch.Tensor,
            p_c: torch.Tensor | None,
            valid_match: torch.Tensor,
            has_match: torch.Tensor,
            softcap: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            from model1.kernels.triton import fused_softcap_lse_gather_triton

            if lm_fp8_w is not None:
                from model1.kernels.triton import fp8_linear_hybrid_dw_triton

                logits = fp8_linear_hybrid_dw_triton(h_c, lm_w, cached_w=lm_fp8_w)
            else:
                logits = F.linear(h_c, lm_w)
            logz_v, z_y = fused_softcap_lse_gather_triton(
                logits, tgt_c, softcap=softcap, n_valid_vocab=n_valid_vocab
            )
            if p_c is not None:
                p_anch = p_c + logz_v.detach().unsqueeze(-1)
                logz_c = torch.logsumexp(p_anch, dim=-1)
                logz_tot = torch.logaddexp(logz_v, logz_c)
                cm = torch.sigmoid(logz_c - logz_v)
                s_match = torch.logsumexp(p_anch.masked_fill(~valid_match, -1e9), dim=-1)
                num = torch.where(has_match, torch.logaddexp(z_y, s_match), z_y)
                nll = logz_tot - num
            else:
                cm = torch.zeros_like(logz_v)
                nll = logz_v - z_y
            return nll, cm

        self._slice_loss_fn = torch.compile(_slice_loss_op) if compile_layers else _slice_loss_op
        self._ptr_fn = (
            torch.compile(model.copy_pointer.compute_scores)
            if (compile_layers and model.copy_pointer is not None)
            else (model.copy_pointer.compute_scores if model.copy_pointer is not None else None)
        )

        # Determine which effective layer calls [0 .. total_eff_layers-1] are checkpointed in hybrid mode
        self._ckpt_set: set[int] = set()
        if self.ckpt_mode == "full":
            self._ckpt_set = set(range(self.total_eff_layers))
        elif self.ckpt_mode == "hybrid" and self.ckpt_fraction > 0.0:
            n_ck = max(1, min(self.total_eff_layers, round(self.total_eff_layers * self.ckpt_fraction)))
            # Preferentially checkpoint the high-activation msgs=True loop passes (eff indices 18..41) first!
            priority_order = list(range(self.core_e, self.core_e + (self.n_passes - 1) * (self.core_e - self.core_s)))
            others = [i for i in range(self.total_eff_layers) if i not in priority_order]
            self._ckpt_set = set((priority_order + others)[:n_ck])
        elif self.ckpt_mode == "sac":
            self._ckpt_set = set(range(self.total_eff_layers))

        # Fast GPU-resident router counts (zero hooks, zero per-layer CPU sync!)
        self.router_counts = torch.zeros((self.n_layers, self.n_experts), dtype=torch.float64, device=self.device)
        self._pos_cache: dict[int, torch.Tensor] = {}

    def _get_pos(self, t_len: int) -> torch.Tensor:
        if t_len not in self._pos_cache:
            self._pos_cache[t_len] = torch.arange(t_len, device=self.device, dtype=torch.long).unsqueeze(0)
        return self._pos_cache[t_len]

    @torch.no_grad()
    def refresh_fp8_weight_cache(self) -> None:
        """Refresh static FP8/NVFP4 weight buffers STRICTLY IN-PLACE ONCE after `opt.step()` (0 DtoD copies!)."""
        if not self._fp8_cache_specs:
            return
        from model1.kernels.triton import (
            quantize_moe_weight_fp8_pair,
            quantize_moe_weight_nvfp4_2d_pair,
            quantize_weight_fp8_cat_pair,
            quantize_weight_fp8_pair,
            quantize_weight_nvfp4_2d_cat_pair,
            quantize_weight_nvfp4_2d_pair,
        )

        for kind, w_spec, bufs in self._fp8_cache_specs:
            if kind == "nvfp4_moe":
                quantize_moe_weight_nvfp4_2d_pair(w_spec.transpose(-2, -1), out=bufs)  # type: ignore[arg-type]
            elif kind == "nvfp4_cat":
                quantize_weight_nvfp4_2d_cat_pair(w_spec, out=bufs)  # type: ignore[arg-type]
            elif kind == "nvfp4_lin":
                quantize_weight_nvfp4_2d_pair(w_spec, out=bufs)  # type: ignore[arg-type]
            elif kind == "fp8_moe":
                quantize_moe_weight_fp8_pair(w_spec, out=bufs)  # type: ignore[arg-type]
            elif kind == "fp8_cat":
                quantize_weight_fp8_cat_pair(w_spec, out=bufs)  # type: ignore[arg-type]
            else:
                quantize_weight_fp8_pair(w_spec, out=bufs)  # type: ignore[arg-type]

    def _call_layer(
        self,
        eff_idx: int,
        li: int,
        h: torch.Tensor,
        normed_blocks: torch.Tensor,
        position_ids: torch.Tensor,
        block_mask: Any,
        x0: torch.Tensor | None,
        alpha_x0_l: torch.Tensor | None,
        pass_bias: torch.Tensor | None,
        ple_ids: torch.Tensor | None,
        h_bi: torch.Tensor | None,
        h_tri: torch.Tensor | None,
        h_skip: torch.Tensor | None,
        e_bank: torch.Tensor | None,
        ep_pass_bias: torch.Tensor | None,
        normed_prev_blocks: torch.Tensor | None,
        prev_hidden: torch.Tensor | None,
        msg_query_row: torch.Tensor | None,
        is_train: bool,
        *,
        ekv_k: torch.Tensor | None = None,
        ekv_v: torch.Tensor | None = None,
        ekv_scale_k: torch.Tensor | None = None,
        ekv_scale_v: torch.Tensor | None = None,
        reused_k_ctx: torch.Tensor | None = None,
        reused_v_ctx: torch.Tensor | None = None,
        save_kv_ctx: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        blk = self._blocks[li]
        do_ckpt = is_train and (eff_idx in self._ckpt_set) and torch.is_grad_enabled()

        if do_ckpt:
            use_sac = self.ckpt_mode == "sac"
            # Wrap non-tensor block_mask & save_kv_ctx via closure (checkpoint only takes tensors cleanly)
            def _run(
                _h: torch.Tensor,
                _nb: torch.Tensor,
                _pos: torch.Tensor,
                _x0: torch.Tensor | None,
                _ax0: torch.Tensor | None,
                _pb: torch.Tensor | None,
                _ple: torch.Tensor | None,
                _hbi: torch.Tensor | None,
                _htri: torch.Tensor | None,
                _hsk: torch.Tensor | None,
                _eb: torch.Tensor | None,
                _epb: torch.Tensor | None,
                _npb: torch.Tensor | None,
                _ph: torch.Tensor | None,
                _mq: torch.Tensor | None,
                _ekvk: torch.Tensor | None,
                _ekvv: torch.Tensor | None,
                _esk: torch.Tensor | None,
                _esv: torch.Tensor | None,
                _rk: torch.Tensor | None,
                _rv: torch.Tensor | None,
            ) -> tuple[torch.Tensor, ...]:
                return blk(
                    _h,
                    _nb,
                    _pos,
                    block_mask,
                    _x0,
                    _ax0,
                    _pb,
                    _ple,
                    _hbi,
                    _htri,
                    _hsk,
                    _eb,
                    _epb,
                    _npb,
                    _ph,
                    _mq,
                    _ekvk,
                    _ekvv,
                    _esk,
                    _esv,
                    _rk,
                    _rv,
                    save_kv_ctx,
                )

            if use_sac:
                res = checkpoint(
                    _run,
                    h,
                    normed_blocks,
                    position_ids,
                    x0,
                    alpha_x0_l,
                    pass_bias,
                    ple_ids,
                    h_bi,
                    h_tri,
                    h_skip,
                    e_bank,
                    ep_pass_bias,
                    normed_prev_blocks,
                    prev_hidden,
                    msg_query_row,
                    ekv_k,
                    ekv_v,
                    ekv_scale_k,
                    ekv_scale_v,
                    reused_k_ctx,
                    reused_v_ctx,
                    use_reentrant=False,
                    context_fn=lambda: create_selective_checkpoint_contexts(_sac_policy),
                )
            else:
                res = checkpoint(
                    _run,
                    h,
                    normed_blocks,
                    position_ids,
                    x0,
                    alpha_x0_l,
                    pass_bias,
                    ple_ids,
                    h_bi,
                    h_tri,
                    h_skip,
                    e_bank,
                    ep_pass_bias,
                    normed_prev_blocks,
                    prev_hidden,
                    msg_query_row,
                    ekv_k,
                    ekv_v,
                    ekv_scale_k,
                    ekv_scale_v,
                    reused_k_ctx,
                    reused_v_ctx,
                    use_reentrant=False,
                )
        else:
            res = blk(
                h,
                normed_blocks,
                position_ids,
                block_mask,
                x0,
                alpha_x0_l,
                pass_bias,
                ple_ids,
                h_bi,
                h_tri,
                h_skip,
                e_bank,
                ep_pass_bias,
                normed_prev_blocks,
                prev_hidden,
                msg_query_row,
                ekv_k,
                ekv_v,
                ekv_scale_k,
                ekv_scale_v,
                reused_k_ctx,
                reused_v_ctx,
                save_kv_ctx,
            )

        out = res[0]
        sel = res[1]
        k_ctx_out = res[2] if save_kv_ctx else None
        v_ctx_out = res[3] if save_kv_ctx else None

        if is_train:
            with torch.no_grad():
                self.router_counts[li] += sel.to(torch.float64)
        return out, k_ctx_out, v_ctx_out

    def preallocate_static_grads(self) -> None:
        """Pre-allocate static `.grad` buffers required by CUDA Graphs (`set_to_none=False`)."""
        for p in self.model.parameters():
            if p.requires_grad and p.grad is None:
                p.grad = torch.zeros_like(p)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        is_train: bool = True,
        n_passes: int | None = None,
    ) -> torch.Tensor:
        if self.use_cuda_graphs:
            torch.compiler.cudagraph_mark_step_begin()
        active_passes = self.n_passes if n_passes is None else int(n_passes)
        bsz, seq_len = input_ids.shape
        pos = self._get_pos(seq_len)
        bmask = _get_causal_block_mask(seq_len, input_ids.device)

        # Precompute Engram hashes, PLE ids, Shared Engram-PLE, or Shared Engram-KV Bank ONCE at input!
        h_bi = h_tri = h_skip = ple_ids = e_bank = e_kv_bank = None
        if self.gcfg.enable_engrams:
            h_bi, h_tri, h_skip = _compute_engram_hashes(input_ids, self.gcfg.engram_buckets)
        if self.gcfg.enable_ple:
            ple_ids = input_ids.to(torch.int64) & (self.gcfg.ple_buckets - 1)
        if self._ep_bank_fn is not None:
            e_bank = self._ep_bank_fn(input_ids)
        if self._ekv_bank_fn is not None:
            e_kv_bank = self._ekv_bank_fn(input_ids)

        # Direct embed_tokens lookup (bypassing any hooks!)
        x0 = self.base.model.embed_tokens.embed_norm(F.embedding(input_ids, self.base.model.embed_tokens.weight))
        h = x0
        nb_dtype = x0.dtype
        normed_blocks = h.new_zeros((bsz, seq_len, 0, h.shape[-1]), dtype=nb_dtype)

        alpha_x0 = self.model.alpha_x0
        loop_rb = self.model.loop_router_bias
        ep_pb_all = getattr(self.model, "ep_pass_bias", None)
        ekv_sk_all = getattr(self.model, "ekv_pass_scale_k", None)
        ekv_sv_all = getattr(self.model, "ekv_pass_scale_v", None)
        share_p2 = bool(
            getattr(self.gcfg, "enable_engram_kv", False) and getattr(self.gcfg, "engram_kv_share_pass2", True)
        )
        msg_q = self.base.model.message_input.query
        h_pass0: torch.Tensor | None = None
        eff_idx = 0

        # 1. Pre-loop layers [0 .. core_s)
        for li in range(self.core_s):
            ax = alpha_x0[li] if alpha_x0 is not None else None
            ek_l, ev_l = self.model.ekv_projs[li](e_kv_bank) if e_kv_bank is not None else (None, None)
            new_h, _, _ = self._call_layer(
                eff_idx,
                li,
                h,
                normed_blocks,
                pos,
                bmask,
                x0,
                ax,
                None,
                ple_ids,
                h_bi,
                h_tri,
                h_skip,
                e_bank,
                None,
                None,
                None,
                None,
                is_train,
                ekv_k=ek_l,
                ekv_v=ev_l,
            )
            if self.base.model.layers[li].is_block_boundary:
                normed_blocks = torch.cat([normed_blocks, _unweighted_rmsnorm(h, out_dtype=nb_dtype).unsqueeze(-2)], dim=-2)
            h = new_h
            eff_idx += 1

        pre_loop_h, pre_loop_nb = h, normed_blocks
        num_pre_blocks = pre_loop_nb.shape[-2]

        # Precompute Core Engram-KV projections ONCE per physical core layer (reused across passes 0/1/2!)
        n_core = self.core_e - self.core_s
        core_ekv: list[tuple[torch.Tensor | None, torch.Tensor | None]] = (
            [self.model.ekv_projs[li](e_kv_bank) for li in range(self.core_s, self.core_e)]
            if e_kv_bank is not None
            else [(None, None)] * n_core
        )
        p1_kv_ctx: list[tuple[torch.Tensor | None, torch.Tensor | None]] = [(None, None)] * n_core

        # 2. Loop Pass 0 [core_s .. core_e)
        for ll_idx, li in enumerate(range(self.core_s, self.core_e)):
            ax = alpha_x0[li] if alpha_x0 is not None else None
            pb = loop_rb[0, ll_idx] if loop_rb is not None else None
            ep_pb = ep_pb_all[0, ll_idx] if ep_pb_all is not None else None
            ek_l, ev_l = core_ekv[ll_idx]
            esk = ekv_sk_all[0, ll_idx] if ekv_sk_all is not None else None
            esv = ekv_sv_all[0, ll_idx] if ekv_sv_all is not None else None
            new_h, _, _ = self._call_layer(
                eff_idx,
                li,
                h,
                normed_blocks,
                pos,
                bmask,
                x0,
                ax,
                pb,
                ple_ids,
                h_bi,
                h_tri,
                h_skip,
                e_bank,
                ep_pb,
                None,
                None,
                None,
                is_train,
                ekv_k=ek_l,
                ekv_v=ev_l,
                ekv_scale_k=esk,
                ekv_scale_v=esv,
            )
            if li == self.core_e - 1:
                h_pass0 = new_h
            if self.base.model.layers[li].is_block_boundary:
                normed_blocks = torch.cat([normed_blocks, _unweighted_rmsnorm(h, out_dtype=nb_dtype).unsqueeze(-2)], dim=-2)
            h = new_h
            eff_idx += 1

        # 3. Remaining Loop Passes [1 .. active_passes)
        for p_idx in range(1, active_passes):
            normed_prev_blocks = normed_blocks[..., num_pre_blocks + 1 :, :]
            prev_h = h
            h, normed_blocks = pre_loop_h, pre_loop_nb
            want_save_kv = bool(share_p2 and p_idx == 1 and active_passes >= 3)
            want_reuse_kv = bool(share_p2 and p_idx >= 2)
            for ll_idx, li in enumerate(range(self.core_s, self.core_e)):
                ax = alpha_x0[li] if alpha_x0 is not None else None
                pb = loop_rb[p_idx, ll_idx] if loop_rb is not None else None
                ep_pb = ep_pb_all[p_idx, ll_idx] if ep_pb_all is not None else None
                ek_l, ev_l = core_ekv[ll_idx]
                esk = ekv_sk_all[p_idx, ll_idx] if ekv_sk_all is not None else None
                esv = ekv_sv_all[p_idx, ll_idx] if ekv_sv_all is not None else None
                rk, rv = p1_kv_ctx[ll_idx] if want_reuse_kv else (None, None)
                new_h, k_saved, v_saved = self._call_layer(
                    eff_idx,
                    li,
                    h,
                    normed_blocks,
                    pos,
                    bmask,
                    x0,
                    ax,
                    pb,
                    ple_ids,
                    h_bi,
                    h_tri,
                    h_skip,
                    e_bank,
                    ep_pb,
                    normed_prev_blocks,
                    prev_h,
                    msg_q[ll_idx],
                    is_train,
                    ekv_k=ek_l,
                    ekv_v=ev_l,
                    ekv_scale_k=esk,
                    ekv_scale_v=esv,
                    reused_k_ctx=rk,
                    reused_v_ctx=rv,
                    save_kv_ctx=want_save_kv,
                )
                if want_save_kv:
                    p1_kv_ctx[ll_idx] = (k_saved, v_saved)
                if self.base.model.layers[li].is_block_boundary:
                    normed_blocks = torch.cat([normed_blocks, _unweighted_rmsnorm(h, out_dtype=nb_dtype).unsqueeze(-2)], dim=-2)
                h = new_h
                eff_idx += 1

        # 4. Post-loop layers [core_e .. n_layers)
        for li in range(self.core_e, self.n_layers):
            ax = alpha_x0[li] if alpha_x0 is not None else None
            ek_l, ev_l = self.model.ekv_projs[li](e_kv_bank) if e_kv_bank is not None else (None, None)
            new_h, _, _ = self._call_layer(
                eff_idx,
                li,
                h,
                normed_blocks,
                pos,
                bmask,
                x0,
                ax,
                None,
                ple_ids,
                h_bi,
                h_tri,
                h_skip,
                e_bank,
                None,
                None,
                None,
                None,
                is_train,
                ekv_k=ek_l,
                ekv_v=ev_l,
            )
            if li == self.n_layers - 1 and self.model.alpha_backout is not None and h_pass0 is not None:
                new_h = new_h - self.model.alpha_backout[0].to(dtype=new_h.dtype) * h_pass0
            if self.base.model.layers[li].is_block_boundary:
                normed_blocks = torch.cat([normed_blocks, _unweighted_rmsnorm(h, out_dtype=nb_dtype).unsqueeze(-2)], dim=-2)
            h = new_h
            eff_idx += 1

        # Final BlockAttentionResidual + RMSNorm
        h = _fast_block_attn_res(normed_blocks, h, self.base.model.final_input.query)[0]
        return self.base.model.norm(h).to(x0.dtype)

    def compute_exact_loss_and_metrics(
        self,
        input_ids: torch.Tensor,
        *,
        slice_t: int = 512,
        grad_accum: int = 1,
        do_backward: bool = False,
        return_gpu_tensors: bool = False,
        n_passes: int | None = None,
    ) -> dict[str, Any]:
        """Zero-sync exact chunked-backward unified `[200K Vocab + D1 Copy-Pointer]` loss."""
        h_all = self.forward_hidden(input_ids, is_train=do_backward, n_passes=n_passes)
        h_s = h_all[:, :-1, :]  # [B, T-1, D]
        tgt = input_ids[:, 1:]  # [B, T-1]
        ctx_ids = input_ids[:, :-1]
        _b, t_len, _ = h_s.shape
        n_slices = (t_len + slice_t - 1) // slice_t
        scale = 1.0 / (n_slices * grad_accum)
        softcap = float(self.base.logit_softcap.softcap)
        lm_w = self.base.lm_head.weight

        ptr_scores_full: torch.Tensor | None = None
        if self._ptr_fn is not None:
            ptr_scores_full = self._ptr_fn(h_s)

        # Precompute exact causal repeat-match tensor ONCE for the whole sequence
        pos_all = torch.arange(t_len, device=input_ids.device)
        causal_tri = (pos_all.unsqueeze(0) <= pos_all.unsqueeze(1)).unsqueeze(0)  # [1, T-1, T-1]
        valid_match_full = (ctx_ids.unsqueeze(1) == tgt.unsqueeze(2)) & causal_tri  # [B, T-1, T-1]
        has_match_full = valid_match_full.any(dim=-1)  # [B, T-1]

        d_h_all = torch.empty_like(h_s) if do_backward else None
        d_ptr_all = torch.empty_like(ptr_scores_full) if (do_backward and ptr_scores_full is not None) else None

        nll_sum = torch.zeros((), device=input_ids.device, dtype=torch.float32)
        cm_sum = torch.zeros((), device=input_ids.device, dtype=torch.float32)
        rep_nll_sum = torch.zeros((), device=input_ids.device, dtype=torch.float32)
        nov_nll_sum = torch.zeros((), device=input_ids.device, dtype=torch.float32)
        rep_cnt = torch.zeros((), device=input_ids.device, dtype=torch.float32)
        nov_cnt = torch.zeros((), device=input_ids.device, dtype=torch.float32)
        tok_cnt = float(tgt.numel())

        for c0 in range(0, t_len, slice_t):
            c1 = min(t_len, c0 + slice_t)
            cur_len = c1 - c0
            h_raw = h_s[:, c0:c1, :]
            pad_t = 0
            if self._lm_head_fp8_w is not None and ((cur_len * _b) % 16 != 0):
                step_t = 16 // math.gcd(16, _b)
                pad_t = (step_t - (cur_len % step_t)) % step_t
                if pad_t > 0:
                    h_raw = F.pad(h_raw, (0, 0, 0, pad_t))
            h_c = h_raw.detach().requires_grad_(True) if do_backward else h_raw
            p_c = (
                (ptr_scores_full[:, c0:c1, :].detach().requires_grad_(True) if do_backward else ptr_scores_full[:, c0:c1, :])
                if ptr_scores_full is not None
                else None
            )
            vm_c = valid_match_full[:, c0:c1, :]
            hm_c = has_match_full[:, c0:c1]

            nll_tok, cm_tok = self._slice_loss_fn(h_c, lm_w, tgt[:, c0:c1], p_c, vm_c, hm_c, softcap)
            if do_backward:
                (nll_tok.mean() * scale).backward()
                assert d_h_all is not None and h_c.grad is not None
                d_h_all[:, c0:c1, :] = h_c.grad[:, :cur_len, :] if pad_t > 0 else h_c.grad
                if p_c is not None:
                    assert d_ptr_all is not None and p_c.grad is not None
                    d_ptr_all[:, c0:c1, :] = p_c.grad

            nll_det = nll_tok.detach()
            nll_sum = nll_sum + nll_det.sum()
            cm_sum = cm_sum + cm_tok.detach().sum()
            hm_f = hm_c.float()
            nm_f = 1.0 - hm_f
            rep_nll_sum = rep_nll_sum + (nll_det * hm_f).sum()
            nov_nll_sum = nov_nll_sum + (nll_det * nm_f).sum()
            rep_cnt = rep_cnt + hm_f.sum()
            nov_cnt = nov_cnt + nm_f.sum()

        if do_backward:
            assert d_h_all is not None
            if self._ptr_fn is not None and self.gcfg.copy_ptr_aux_weight > 0.0:
                p_det = self._ptr_fn(h_s.detach())
                lz_p = torch.logsumexp(p_det, dim=-1)
                sm_p = torch.logsumexp(p_det.masked_fill(~valid_match_full, -1e9), dim=-1)
                hm_f_all = has_match_full.float()
                denom_hm = hm_f_all.sum().clamp_min(1.0)
                ptr_aux = ((lz_p - sm_p) * hm_f_all).sum() / denom_hm
                (ptr_aux * (self.gcfg.copy_ptr_aux_weight / grad_accum)).backward()

            if ptr_scores_full is not None:
                assert d_ptr_all is not None
                torch.autograd.backward([h_s, ptr_scores_full], [d_h_all, d_ptr_all])
            else:
                h_s.backward(d_h_all)

        inv_tok = 1.0 / max(1.0, tok_cnt)
        if return_gpu_tensors:
            return {
                "nll": nll_sum * inv_tok,
                "copy_mass": cm_sum * inv_tok,
                "rep_nll": rep_nll_sum / rep_cnt.clamp_min(1.0),
                "nov_nll": nov_nll_sum / nov_cnt.clamp_min(1.0),
                "rep_frac": rep_cnt * inv_tok,
            }

        # Single batched GPU->CPU sync!
        packed = torch.stack(
            [
                nll_sum * inv_tok,
                cm_sum * inv_tok,
                rep_nll_sum / rep_cnt.clamp_min(1.0),
                nov_nll_sum / nov_cnt.clamp_min(1.0),
                rep_cnt * inv_tok,
            ]
        ).tolist()
        return {
            "nll": float(packed[0]),
            "copy_mass": float(packed[1]),
            "rep_nll": float(packed[2]),
            "nov_nll": float(packed[3]),
            "rep_frac": float(packed[4]),
        }

    @torch.no_grad()
    def update_router_biases(self) -> dict[str, float]:
        """Zero-hook batched DeepSeek-V3 aux-free router load-balancer update (1 GPU sync per step)."""
        tot = self.router_counts.sum(dim=-1, keepdim=True)  # [L, 1]
        valid = tot.squeeze(-1) > 0
        shares = self.router_counts / tot.clamp(min=1.0)  # [L, E]
        target = 1.0 / self.n_experts
        if self.router_bias_gamma > 0.0:
            deltas = torch.sign(target - shares).to(dtype=torch.float32) * self.router_bias_gamma
            deltas = deltas * valid.unsqueeze(-1).float()
            for li in range(self.n_layers):
                self.base.model.layers[li].mlp.gate.e_score_correction_bias.add_(deltas[li])

        # Single batched sync for logging stats
        active_per_l = (self.router_counts > 0).sum(dim=-1).float()
        stats = torch.stack(
            [
                valid.sum().float(),
                (active_per_l * valid.float()).sum(),
                torch.where(valid.unsqueeze(-1), shares, torch.ones_like(shares)).min().float(),
                torch.where(valid.unsqueeze(-1), shares, torch.zeros_like(shares)).max().float(),
            ]
        ).tolist()
        self.router_counts.zero_()
        n_v = max(1.0, float(stats[0]))
        return {
            "active_exp_mean": round(float(stats[1]) / n_v, 2),
            "min_exp_share": round(float(stats[2]) if stats[0] > 0 else 0.0, 4),
            "max_exp_share": round(float(stats[3]) if stats[0] > 0 else 0.0, 4),
        }


def compute_inkling2_exact_flops_per_token(
    cfg: Any,
    gcfg: Any,
    seq_len: int,
    *,
    n_passes_override: int | None = None,
) -> float:
    """Deterministic forward+backward (6N + 12*L_eff*H*d*T) FLOPs/token for Inkling-2-3.76B-Grafted."""
    d_model = int(cfg.hidden_size)
    n_layers = int(cfg.num_hidden_layers)
    core_s = int(cfg.loop_layer_index_start)
    core_e = int(cfg.loop_layer_index_end)
    n_passes = int(cfg.loop_num_passes) if n_passes_override is None else int(n_passes_override)
    n_eff = n_layers + (n_passes - 1) * (core_e - core_s)

    n_heads = int(cfg.num_attention_heads)
    n_kv = int(cfg.num_key_value_heads)
    head_dim = int(cfg.head_dim)
    top_k = int(cfg.num_experts_per_tok)
    moe_inter = int(cfg.moe_intermediate_size)
    vocab = int(cfg.unpadded_vocab_size)
    d_hub = int(gcfg.d_hub) if gcfg.enable_shared_hub else 0

    # Per effective layer active non-embed weights (attn QKV+O+O_gate + top-k MoE + shared hub + PLE/Engram-PLE)
    attn_p = d_model * (n_heads * head_dim * 3 + n_kv * head_dim * 2)  # Q, O, O_gate, K, V
    moe_active_p = top_k * 3 * d_model * moe_inter
    hub_p = 3 * d_model * d_hub
    ep_per_layer = 0
    if getattr(gcfg, "enable_engram_ple", False):
        ep_d_bank = 4 * int(getattr(gcfg, "engram_ple_d_head", 64))
        ep_d_ple = int(getattr(gcfg, "engram_ple_d_ple", 64))
        ep_per_layer = ep_d_bank * ep_d_ple + 2 * d_model * ep_d_ple
    elif getattr(gcfg, "enable_ple", False):
        ep_per_layer = d_model * int(getattr(gcfg, "d_ple", 64))
    per_layer_active = attn_p + moe_active_p + hub_p + ep_per_layer

    # Loop passes 1 & 2 also run 4x MessageGate (rank 64)
    msg_gate_layers = (n_passes - 1) * (core_e - core_s)
    msg_gate_p = 4 * (2 * d_model * int(cfg.loop_gate_rank) + 2 * int(cfg.loop_gate_rank) * d_model)

    # Legacy isolated Engram sites (0 when replaced by Engram-PLE!)
    legacy_engram_p = 0
    if getattr(gcfg, "enable_engrams", False) and not getattr(gcfg, "enable_engram_ple", False):
        sites = tuple(getattr(gcfg, "engram_sites", (0, 6, 18)))
        eff_sites = sum(n_passes if core_s <= s < core_e else 1 for s in sites)
        eg_d_head = int(getattr(gcfg, "engram_d_head", 32))
        legacy_engram_p = eff_sites * (3 * eg_d_head * d_model + d_model * d_model)

    lm_head_p = d_model * vocab
    ekv_delta_p = 0
    if getattr(gcfg, "enable_engram_kv", False):
        d_kv = n_kv * head_dim
        ekv_d_bank = 4 * int(getattr(gcfg, "engram_kv_d_head", 64))
        # Computed ONCE per physical layer (reused across all passes!)
        ekv_delta_p += n_layers * (2 * ekv_d_bank * d_kv)
        if getattr(gcfg, "engram_kv_share_pass2", True) and n_passes >= 3:
            n_shared = (n_passes - 2) * (core_e - core_s)
            # Skips k_proj, v_proj, k_message_gate, v_message_gate on Pass >= 2!
            skipped_kv_proj = 2 * d_model * d_kv
            skipped_kv_mgate = 2 * (2 * d_model * int(cfg.loop_gate_rank) + 2 * int(cfg.loop_gate_rank) * d_model)
            ekv_delta_p -= n_shared * (skipped_kv_proj + skipped_kv_mgate)
            stage_rank = int(getattr(gcfg, "engram_kv_stage_rank", 64))
            if stage_rank > 0:
                ekv_delta_p += n_shared * 2 * (d_model * stage_rank + stage_rank * d_kv)

    active_matmul_params = n_eff * per_layer_active + msg_gate_layers * msg_gate_p + legacy_engram_p + lm_head_p + ekv_delta_p

    # 6 * active_matmul_params + 12 * n_eff * n_heads * head_dim * (seq_len / 2 causal)
    attn_score_flops = 6.0 * n_eff * n_heads * head_dim * float(seq_len)
    return 6.0 * float(active_matmul_params) + attn_score_flops


def compute_inkling2_kv_bytes_per_token(cfg: Any, gcfg: Any, *, dtype_bytes: int = 2) -> dict[str, float]:
    """Compute exact per-token serving KV-cache footprint (total, core, and long-context full-attn)."""
    n_layers = int(cfg.num_hidden_layers)
    core_s = int(cfg.loop_layer_index_start)
    core_e = int(cfg.loop_layer_index_end)
    n_core = core_e - core_s
    n_passes = int(cfg.loop_num_passes)
    n_eff = n_layers + (n_passes - 1) * n_core
    d_kv = int(cfg.num_key_value_heads) * int(cfg.head_dim)
    bytes_per_eff_layer = 2 * d_kv * dtype_bytes

    base_total = n_eff * bytes_per_eff_layer
    base_core = n_passes * n_core * bytes_per_eff_layer

    layer_types = getattr(cfg, "layer_types", None)
    if layer_types is not None:
        n_full_core = sum(1 for i in range(core_s, core_e) if layer_types[i] != "hybrid_sliding")
        n_full_noncore = sum(1 for i in range(n_layers) if not (core_s <= i < core_e) and layer_types[i] != "hybrid_sliding")
    else:
        n_full_core = 2
        n_full_noncore = 0
    base_full = (n_full_noncore + n_passes * n_full_core) * bytes_per_eff_layer

    if getattr(gcfg, "enable_engram_kv", False) and getattr(gcfg, "engram_kv_share_pass2", True) and n_passes >= 3:
        n_shared_passes = n_passes - 2
        stage_r = int(getattr(gcfg, "engram_kv_stage_rank", 64))
        ekv_bank_b = 4 * int(getattr(gcfg, "engram_kv_d_head", 64)) * dtype_bytes
        stage_layer_b = 2 * stage_r * dtype_bytes
        saved_total = n_shared_passes * n_core * (bytes_per_eff_layer - stage_layer_b)
        saved_full = n_shared_passes * n_full_core * (bytes_per_eff_layer - stage_layer_b)
        # Note: ekv_bank_b (512 B/tok) can even be 0 B if recomputed O(1) from token IDs; report conservative cached value
        total_b = base_total - saved_total + ekv_bank_b
        core_b = base_core - saved_total + ekv_bank_b
        full_b = base_full - saved_full + ekv_bank_b
    else:
        total_b = base_total
        core_b = base_core
        full_b = base_full

    return {
        "baseline_kv_bytes_per_tok": float(base_total),
        "kv_bytes_per_tok": float(total_b),
        "kv_savings_pct": round((1.0 - total_b / max(1.0, float(base_total))) * 100.0, 2),
        "core_kv_savings_pct": round((1.0 - core_b / max(1.0, float(base_core))) * 100.0, 2),
        "full_attn_kv_bytes_per_tok": float(full_b),
        "full_attn_kv_savings_pct": round((1.0 - full_b / max(1.0, float(base_full))) * 100.0, 2) if base_full > 0 else 0.0,
    }
