"""Zero-Shock Project Quartz Graft Wrapper & Pure-BF16 Engine for `Inkling2LoopForCausalLM`.

Wraps the untouched, read-only `OSAILABS/Inkling-2-3.6B-Base` (`3.640B` pure BF16, 24 physical
layers: Prelude `0..5`, Looped Core `6..17` x `R=3`, Coda `18..23` = 48 effective layers) with
four modular, independently toggleable Project Quartz components guaranteeing **exact Step-0 zero
shock** (`|ΔNLL_step0| <= 0.001`):

  1. `Crystal-FiLM` + Per-Pass MoE Router Bias (`enable_crystal_film`):
       Non-aliasing harmonic clock phase `phase_k (d_phase=32)` -> zero-init residual AdaRMS
       `(gamma_k, beta_k)` at core entry/mid/exit + zero-init FP32 per-pass MoE router bias
       across core layers `6..17` (sum of pass-specific table + phase-linear extrapolation for `K_max=4`).
  2. `4-Scale Causal EchoBinder` (`enable_echo_binder`) + `Frozen Zero-Skew Conceptual Episodic Tape`
       `Tape_0 -> Tape_1` + `Decoupled Memory Assimilation` (`enable_episodic_tape`):
       Exact FP32 4-scale causal EMA (`half_lives=(2,8,32,128)`, lower-triangular Toeplitz matmul)
       with multiplicative `tanh` binding and zero-init output projection after Prelude (`L5`).
       `Tape_0` written from Prelude output `h_pre_echo`, `Tape_1` refined from Core Pass `k=0`
       output `z_1` and **FROZEN after Pass 0** so early-exiting tokens at `k=1,2,3[,4]` cause
       **exact `0.00e0` future-token tape skew**. Two `MemAssim` sites (`L6`, `L12`) read `Tape_0`
       on `k=0` and frozen `Tape_1` on `k>=1` via causal sliding-window (`W=128`) + chunked-landmark
       (`stride=32`) 4-head SDPA (`d_tape=256`) with zero-init `W_ep_out`.
  3. `Recursive Context-Gated Engram-PRE` + `x0` Anchor (`enable_engram_pre`):
       Shared 2-head multi-order `(2g, 3g)` hash Engram tables (`65536 x 64` each, separate LOW
       optimizer LR `2e-4` to prevent `EXP-0056` science overfit!), context-gated inside a `d=128`
       bottleneck at `L0` (Prelude), `L6` (Core, pass-conditioned by `phase_k`), and `L18` (Coda)
       with zero-init `W_out`, plus zero-init per-pass `alpha_x0[k] * x0` anchor at core entry.
  4. `Contractive ODE` Pass Gate (`enable_ode_gate`) + `Expected-Pop` Adaptive Halting Head
       (`enable_quartz_halt`):
       `z_{k+1} = z_ref + (1 + g_ode(z_ref, phase_k)) * (z_raw - z_ref)` with zero-init `tanh`
       gate (`1 + g_ode in (0, 2)` -> exact identity at Step 0). Computes token-wise step settling
       `settle_k = RMS(z_{k+1} - z_ref)` and hazard `h_k = sigmoid(W_pop([RMS(z_{k+1}), phase_k])
       - exp(log_gamma) * settle_k + b_pop)` initialized `W_pop=0, b_pop=-8.0` so Step-0 survival
       hits `p(pass 3) > 0.999` (`|ΔNLL_step0| <= 0.001`).

Also includes:
  - Strict same-precision **BF16/BF16** Triton execution engine (`QuartzInkling2Engine`) reusing
    Layer-1 `model1.kernels.triton` kernels (`flash_rpb_sink`, `multi_query_block_attn_res`,
    `short_conv_4tap`, `grouped_gemm_gather(use_fp8=False)`, `moe_topk_unpermute`,
    `fused_softcap_lse_gather`). ZERO FP8/NVFP4/mixed-precision tricks!
  - Same-precision **Anchored Selective Core Backprop** (`anchored_jfb`): runs full unbiased `R=3`
    BPTT on `1-in-N` anchor steps and detaches core passes `k>=1` on selective steps while carrying
    a zero-forward-diff **JFB Phantom + Live Frozen-Tape Bridge** into `ODE`, `Halt`, and `Coda`.
  - Self-contained `FusedPolarExpressNorMuonSR` + `FusedStochasticBF16FactoredAdamW` with a
    dedicated low-LR `engram_table` param group and optional high-LR `halt_head` param group.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
    _ModuleBase: type[Any] = nn.Module
    _no_grad = torch.no_grad
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

    class _ModuleBase:  # type: ignore[no-redef]
        """Lightweight stub enabling CPU-only metadata imports when torch is absent."""

    def _no_grad():  # type: ignore[no-redef]
        return lambda fn: fn

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


# =============================================================================
# 1. Configuration & Harmonic Clock Phase
# =============================================================================


@dataclass
class QuartzGraftConfig:
    base_model_id: str = "OSAILABS/Inkling-2-3.6B-Base"
    base_model_rev: str = "dd755c7c30649563ee535e59660dbdf456ab37b7"
    max_passes: int = 4  # Allocates phase/bias buffers up to K_max=4 for dynamic overthinking
    default_passes: int = 3
    # Independent module flags (enables Arm 0 clean control & Arm 3 exact knockouts!)
    enable_crystal_film: bool = True
    enable_echo_binder: bool = True
    enable_episodic_tape: bool = True
    enable_engram_pre: bool = True
    enable_ode_gate: bool = True
    enable_quartz_halt: bool = True
    # Architecture dimensions
    d_phase: int = 32
    d_echo: int = 256
    echo_half_lives: tuple[float, ...] = (2.0, 8.0, 32.0, 128.0)
    d_tape: int = 256
    tape_heads: int = 4
    tape_window: int = 128
    tape_landmark_stride: int = 32
    engram_buckets: int = 65536
    d_eng: int = 64
    d_eng_read: int = 128
    ode_rank: int = 64
    halt_bias_init: float = -8.0
    halt_log_gamma_init: float = -1.0

    def has_any_graft(self) -> bool:
        return any(
            (
                self.enable_crystal_film,
                self.enable_echo_binder,
                self.enable_episodic_tape,
                self.enable_engram_pre,
                self.enable_ode_gate,
                self.enable_quartz_halt,
            )
        )


def build_harmonic_clock_phases(max_passes: int, d_phase: int) -> torch.Tensor:
    """Build smooth non-aliasing unit-RMS harmonic clock phases `[max_passes, d_phase]` in FP32."""
    half = d_phase // 2
    idx = torch.arange(half, dtype=torch.float32)
    # Periods span ~4 passes to ~32 passes -> zero aliasing across k=0..7 and smooth extrapolation!
    omegas = (math.pi / 2.0) * torch.pow(8.0, -idx / max(1.0, float(half - 1)))
    t = torch.arange(max_passes, dtype=torch.float32).unsqueeze(1)  # [K, 1]
    angles = t * omegas.unsqueeze(0)  # [K, half]
    phases = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    if phases.shape[-1] < d_phase:
        phases = F.pad(phases, (0, d_phase - phases.shape[-1]))
    # Normalize each phase vector to exact unit RMS so projections behave uniformly across d_phase
    rms = phases.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    return phases / rms


def _unweighted_rmsnorm(x: torch.Tensor, *, out_dtype: torch.dtype | None = None, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return y.to(dtype=out_dtype) if out_dtype is not None else y


# =============================================================================
# 2. Quartz Graft Submodules (All Guaranteed Exact Zero-Shock at Step 0!)
# =============================================================================


class CrystalFiLM(_ModuleBase):
    """Harmonic clock-phase AdaRMS `(gamma_k, beta_k)` at core entry/mid/exit + per-pass MoE router bias."""

    def __init__(self, d_model: int, n_core_layers: int, n_experts: int, max_passes: int, d_phase: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_core_layers = int(n_core_layers)
        self.n_experts = int(n_experts)
        self.max_passes = int(max_passes)
        self.d_phase = int(d_phase)

        # 3 AdaRMS sites per core pass: 0=entry (L6), 1=mid (L12), 2=exit (L17)
        self.film_entry = nn.Linear(d_phase, 2 * d_model, bias=True)
        self.film_mid = nn.Linear(d_phase, 2 * d_model, bias=True)
        self.film_exit = nn.Linear(d_phase, 2 * d_model, bias=True)
        for mod in (self.film_entry, self.film_mid, self.film_exit):
            nn.init.zeros_(mod.weight)
            nn.init.zeros_(mod.bias)

        # Per-pass MoE router bias: explicit table for pass specialization + phase projection for K_max=4 extrap
        self.loop_router_bias = nn.Parameter(torch.zeros((max_passes, n_core_layers, n_experts), dtype=torch.float32))
        self.router_phase_proj = nn.Linear(d_phase, n_core_layers * n_experts, bias=False)
        nn.init.zeros_(self.router_phase_proj.weight)

    def _apply_site(self, h: torch.Tensor, proj: nn.Linear, phase_k: torch.Tensor) -> torch.Tensor:
        gb = proj(phase_k.to(dtype=proj.weight.dtype)).float()  # [2 * D]
        gamma, beta = gb.chunk(2, dim=-1)
        hn = _unweighted_rmsnorm(h, out_dtype=torch.float32)
        return (h.float() + gamma * hn + beta).to(dtype=h.dtype)

    def apply_entry(self, h: torch.Tensor, phase_k: torch.Tensor) -> torch.Tensor:
        return self._apply_site(h, self.film_entry, phase_k)

    def apply_mid(self, h: torch.Tensor, phase_k: torch.Tensor) -> torch.Tensor:
        return self._apply_site(h, self.film_mid, phase_k)

    def apply_exit(self, h: torch.Tensor, phase_k: torch.Tensor) -> torch.Tensor:
        return self._apply_site(h, self.film_exit, phase_k)

    def get_router_biases(self, pass_idx: int, phase_k: torch.Tensor) -> torch.Tensor:
        """Return FP32 `[n_core_layers, n_experts]` router bias for pass `pass_idx`."""
        p_idx = min(max(0, int(pass_idx)), self.max_passes - 1)
        phase_b = self.router_phase_proj(phase_k.to(dtype=self.router_phase_proj.weight.dtype)).float()
        return self.loop_router_bias[p_idx].float() + phase_b.view(self.n_core_layers, self.n_experts)


class CausalEchoBinder(_ModuleBase):
    """4-Scale Exact FP32 Causal EMA EchoBinder with multiplicative `tanh` binding (zero-init output)."""

    def __init__(
        self,
        d_model: int,
        d_echo: int = 256,
        half_lives: tuple[float, ...] = (2.0, 8.0, 32.0, 128.0),
    ) -> None:
        super().__init__()
        self.d_echo = int(d_echo)
        self.n_scales = len(half_lives)
        assert d_echo % self.n_scales == 0, "d_echo must be divisible by len(half_lives)"
        self.d_scale = d_echo // self.n_scales

        self.in_proj = nn.Linear(d_model, d_echo, bias=False)
        self.bind_proj = nn.Linear(d_echo, d_echo, bias=False)
        self.out_proj = nn.Linear(d_echo, d_model, bias=False)
        nn.init.normal_(self.in_proj.weight, std=0.02)
        nn.init.normal_(self.bind_proj.weight, std=0.02)
        nn.init.zeros_(self.out_proj.weight)  # exact 0.0000 step-0 shock!

        init_logits = []
        for hl in half_lives:
            alpha = math.exp(-math.log(2.0) / max(0.5, float(hl)))
            alpha = min(max(alpha, 1e-4), 1.0 - 1e-4)
            init_logits.append(math.log(alpha / (1.0 - alpha)))
        self.logit_decay = nn.Parameter(torch.tensor(init_logits, dtype=torch.float32))
        self._dist_cache: dict[tuple[int, str], torch.Tensor] = {}

    def _get_dist(self, seq_len: int, device: torch.device) -> torch.Tensor:
        key = (int(seq_len), str(device))
        if key not in self._dist_cache:
            pos = torch.arange(seq_len, device=device, dtype=torch.float32)
            self._dist_cache[key] = pos.unsqueeze(1) - pos.unsqueeze(0)  # [T, T], dist = t - j
        return self._dist_cache[key]

    def forward(self, h_pre: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = h_pre.shape
        hn = _unweighted_rmsnorm(h_pre, out_dtype=self.in_proj.weight.dtype)
        u = self.in_proj(hn)  # [B, T, d_echo]
        v = self.bind_proj(u)

        # Exact FP32 4-scale causal EMA via lower-triangular Toeplitz matmul (100% differentiable w.r.t. decay!)
        u_s = u.float().view(bsz, seq_len, self.n_scales, self.d_scale)
        alphas = torch.sigmoid(self.logit_decay.float()).clamp(1e-4, 0.9995)  # [S]
        dist = self._get_dist(seq_len, h_pre.device)  # [T, T]
        causal_mask = dist >= 0.0
        dist_pos = dist.clamp_min(0.0).unsqueeze(0)  # [1, T, T]
        # M[s, t, j] = (1 - a_s) * a_s^(t - j) for t >= j else 0  (exact match to s_t = a s_{t-1} + (1-a) u_t)
        log_a = torch.log(alphas).view(self.n_scales, 1, 1)
        one_m_a = (1.0 - alphas).view(self.n_scales, 1, 1)
        mat = torch.exp(log_a * dist_pos) * one_m_a
        mat = mat.masked_fill(~causal_mask.unsqueeze(0), 0.0)  # [S, T, T]

        # [S, T, T] @ [S, T, B * d_scale] -> [S, T, B * d_scale]
        u_st = u_s.permute(2, 1, 0, 3).reshape(self.n_scales, seq_len, bsz * self.d_scale)
        s_st = torch.bmm(mat, u_st)
        s = s_st.view(self.n_scales, seq_len, bsz, self.d_scale).permute(2, 1, 0, 3).reshape(bsz, seq_len, self.d_echo)

        bound = torch.tanh(s) * torch.tanh(v.float())
        return self.out_proj(bound.to(dtype=self.out_proj.weight.dtype))


class FrozenEpisodicTape(_ModuleBase):
    """Zero-Skew Conceptual Episodic Tape (`Tape_0 -> Tape_1`, frozen at end of Pass 0!).

    Supports causal sliding window `W=128` + non-overlapping completed chunk landmarks (`stride=32`).
    Because `Tape_0` reads only `h_pre_echo` and `Tape_1` reads only `(Tape_0, z_1)`, early exiting
    any token `t0 < t1` at pass `k=1,2,3[,4]` causes **exact `0.00e0` skew** to `t1`'s tape reads.
    """

    def __init__(
        self,
        d_model: int,
        d_tape: int = 256,
        n_heads: int = 4,
        window: int = 128,
        landmark_stride: int = 32,
    ) -> None:
        super().__init__()
        self.d_tape = int(d_tape)
        self.n_heads = int(n_heads)
        assert d_tape % n_heads == 0
        self.head_dim = d_tape // n_heads
        self.window = int(window)
        self.landmark_stride = int(landmark_stride)

        self.t0_k = nn.Linear(d_model, d_tape, bias=False)
        self.t0_v = nn.Linear(d_model, d_tape, bias=False)
        self.t1_k = nn.Linear(d_model, d_tape, bias=False)
        self.t1_v = nn.Linear(d_model, d_tape, bias=False)
        for mod in (self.t0_k, self.t0_v, self.t1_k, self.t1_v):
            nn.init.normal_(mod.weight, std=0.02)

        self._mask_cache: dict[tuple[int, str], torch.Tensor] = {}

    def _get_tape_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Boolean causal mask `[1, 1, T, L + T]` (True = attend): completed landmarks + local window `W`."""
        key = (int(seq_len), str(device))
        if key not in self._mask_cache:
            c_sz = self.landmark_stride
            n_lm = seq_len // c_sz
            q_pos = torch.arange(seq_len, device=device).unsqueeze(1)  # [T, 1]
            k_pos = torch.arange(seq_len, device=device).unsqueeze(0)  # [1, T]
            tok_mask = (k_pos <= q_pos) & ((q_pos - k_pos) < self.window)  # [T, T]
            if n_lm > 0:
                lm_end = (torch.arange(n_lm, device=device) + 1) * c_sz - 1  # [L]
                # Attend to chunk landmark iff the entire chunk ends strictly before the local window!
                lm_mask = lm_end.unsqueeze(0) <= (q_pos - self.window)  # [T, L]
                full_mask = torch.cat([lm_mask, tok_mask], dim=-1)  # [T, L + T]
            else:
                full_mask = tok_mask
            self._mask_cache[key] = full_mask.view(1, 1, seq_len, -1)
        return self._mask_cache[key]

    def _pack_with_landmarks(
        self, k_tok: torch.Tensor, v_tok: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n_h, seq_len, hd = k_tok.shape
        c_sz = self.landmark_stride
        n_lm = seq_len // c_sz
        if n_lm == 0:
            return k_tok, v_tok
        k_chunks = k_tok[:, :, : n_lm * c_sz, :].view(bsz, n_h, n_lm, c_sz, hd).mean(dim=3)
        v_chunks = v_tok[:, :, : n_lm * c_sz, :].view(bsz, n_h, n_lm, c_sz, hd).mean(dim=3)
        k_lm = _unweighted_rmsnorm(k_chunks, out_dtype=k_tok.dtype)
        return torch.cat([k_lm, k_tok], dim=2), torch.cat([v_chunks, v_tok], dim=2)

    def write_tape0(self, h_pre_echo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = h_pre_echo.shape
        hn = _unweighted_rmsnorm(h_pre_echo, out_dtype=self.t0_k.weight.dtype)
        k = self.t0_k(hn).view(bsz, seq_len, self.n_heads, self.head_dim)
        k = _unweighted_rmsnorm(k, out_dtype=k.dtype).transpose(1, 2).contiguous()
        v = self.t0_v(hn).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2).contiguous()
        return k, v

    def write_tape1(
        self,
        tape0_k: torch.Tensor,
        tape0_v: torch.Tensor,
        z1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Refine `Tape_0` with Pass-0 output `z_1` and freeze for ALL later passes `k >= 1`."""
        bsz, seq_len, _ = z1.shape
        zn = _unweighted_rmsnorm(z1, out_dtype=self.t1_k.weight.dtype)
        dk = self.t1_k(zn).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        dv = self.t1_v(zn).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k1 = _unweighted_rmsnorm((tape0_k.float() + dk.float()), out_dtype=tape0_k.dtype).contiguous()
        v1 = (tape0_v.float() + dv.float()).to(dtype=tape0_v.dtype).contiguous()
        return k1, v1

    def pack_tape(self, k_raw: torch.Tensor, v_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        kp, vp = self._pack_with_landmarks(k_raw, v_raw)
        mask = self._get_tape_mask(k_raw.shape[2], k_raw.device)
        return kp, vp, mask


class MemAssimSite(_ModuleBase):
    """Decoupled Memory Assimilation reader: queries frozen tape with phase-conditioned Q & gated zero-init out."""

    def __init__(self, d_model: int, d_tape: int = 256, n_heads: int = 4, d_phase: int = 32) -> None:
        super().__init__()
        self.d_tape = int(d_tape)
        self.n_heads = int(n_heads)
        self.head_dim = d_tape // n_heads
        self.q_proj = nn.Linear(d_model, d_tape, bias=False)
        self.q_phase = nn.Linear(d_phase, d_tape, bias=False)
        self.gate_proj = nn.Linear(d_model, d_tape, bias=True)
        self.out_proj = nn.Linear(d_tape, d_model, bias=False)
        nn.init.normal_(self.q_proj.weight, std=0.02)
        nn.init.zeros_(self.q_phase.weight)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.zeros_(self.gate_proj.bias)  # sigmoid(0)=0.5 -> crisp step-1 gradient into W_ep_out!
        nn.init.zeros_(self.out_proj.weight)  # exact 0.0000 step-0 shock!

    def forward(
        self,
        h: torch.Tensor,
        k_packed: torch.Tensor,
        v_packed: torch.Tensor,
        tape_mask: torch.Tensor,
        phase_k: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = h.shape
        hn = _unweighted_rmsnorm(h, out_dtype=self.q_proj.weight.dtype)
        q = self.q_proj(hn) + self.q_phase(phase_k.to(dtype=self.q_phase.weight.dtype))
        q = q.view(bsz, seq_len, self.n_heads, self.head_dim)
        q = _unweighted_rmsnorm(q, out_dtype=k_packed.dtype).transpose(1, 2)
        # Note: SDPA with bool attn_mask on H200 executes in fast Triton/Flash/Math path for small d_tape=256
        r = F.scaled_dot_product_attention(q, k_packed, v_packed, attn_mask=tape_mask, dropout_p=0.0)
        r = r.transpose(1, 2).reshape(bsz, seq_len, self.d_tape)
        g = torch.sigmoid(self.gate_proj(hn).float())
        return self.out_proj((r.float() * g).to(dtype=self.out_proj.weight.dtype))


class RecursiveEngramPRE(_ModuleBase):
    """Shared `(2g, 3g)` 2-head Hash Engram (low LR `2e-4`, context-gated!) + per-pass `x0` anchor."""

    def __init__(
        self,
        d_model: int,
        n_buckets: int = 65536,
        d_eng: int = 64,
        d_read: int = 128,
        max_passes: int = 4,
        d_phase: int = 32,
    ) -> None:
        super().__init__()
        self.n_buckets = int(n_buckets)
        self.d_eng = int(d_eng)
        self.d_bank = 2 * self.d_eng
        self.d_read = int(d_read)
        self.max_passes = int(max_passes)

        # Shared hash tables (assigned to dedicated LOW LR 2e-4 param group!)
        self.tab_bi = nn.Embedding(self.n_buckets, self.d_eng)
        self.tab_tri = nn.Embedding(self.n_buckets, self.d_eng)
        nn.init.normal_(self.tab_bi.weight, std=0.02)
        nn.init.normal_(self.tab_tri.weight, std=0.02)

        # 3 context-gated readout sites: prelude (L0), core (L6, recursive w/ phase_k!), coda (L18)
        self.read_pre = nn.Linear(self.d_bank, d_read, bias=False)
        self.gate_pre = nn.Linear(d_model, d_read, bias=True)
        self.out_pre = nn.Linear(d_read, d_model, bias=False)

        self.read_core = nn.Linear(self.d_bank, d_read, bias=False)
        self.gate_core = nn.Linear(d_model, d_read, bias=True)
        self.gate_core_phase = nn.Linear(d_phase, d_read, bias=False)
        self.out_core = nn.Linear(d_read, d_model, bias=False)

        self.read_coda = nn.Linear(self.d_bank, d_read, bias=False)
        self.gate_coda = nn.Linear(d_model, d_read, bias=True)
        self.out_coda = nn.Linear(d_read, d_model, bias=False)

        for r_mod in (self.read_pre, self.read_core, self.read_coda):
            nn.init.normal_(r_mod.weight, std=0.02)
        for g_mod in (self.gate_pre, self.gate_core, self.gate_coda):
            nn.init.zeros_(g_mod.weight)
            nn.init.zeros_(g_mod.bias)
        nn.init.zeros_(self.gate_core_phase.weight)
        for o_mod in (self.out_pre, self.out_core, self.out_coda):
            nn.init.zeros_(o_mod.weight)  # exact 0.0000 step-0 shock!

        # Zero-init per-pass `x0` residual anchor at core entry (L6)
        self.alpha_x0 = nn.Parameter(torch.zeros((max_passes,), dtype=torch.float32))

    def lookup_bank(self, input_ids: torch.Tensor) -> torch.Tensor:
        x0 = input_ids.to(torch.int64)
        x1 = F.pad(x0[:, :-1], (1, 0), value=0)
        x2 = F.pad(x0[:, :-2], (2, 0), value=0)
        mask = self.n_buckets - 1
        h_bi1 = ((x0 * 1000003) ^ (x1 * 9176 + 17)) & mask
        h_bi2 = ((x0 * 2654435761) ^ (x1 * 1597334677 + 41)) & mask
        h_tri1 = ((x0 * 1000003) ^ (x1 * 9176) ^ (x2 * 1315423911 + 31)) & mask
        h_tri2 = ((x0 * 2246822519) ^ (x1 * 3266489917) ^ (x2 * 668265263 + 73)) & mask

        e_bi = _unweighted_rmsnorm(0.5 * (self.tab_bi(h_bi1).float() + self.tab_bi(h_bi2).float()))
        e_tri = _unweighted_rmsnorm(0.5 * (self.tab_tri(h_tri1).float() + self.tab_tri(h_tri2).float()))
        return torch.cat([e_bi, e_tri], dim=-1).to(dtype=self.tab_bi.weight.dtype)

    def apply_prelude(self, h: torch.Tensor, e_bank: torch.Tensor) -> torch.Tensor:
        hn = _unweighted_rmsnorm(h, out_dtype=self.gate_pre.weight.dtype)
        er = _unweighted_rmsnorm(self.read_pre(e_bank), out_dtype=torch.float32)
        g = torch.sigmoid(self.gate_pre(hn).float())
        return h + self.out_pre((er * g).to(dtype=self.out_pre.weight.dtype))

    def apply_core(
        self,
        h: torch.Tensor,
        x0: torch.Tensor,
        e_bank: torch.Tensor,
        pass_idx: int,
        phase_k: torch.Tensor,
    ) -> torch.Tensor:
        hn = _unweighted_rmsnorm(h, out_dtype=self.gate_core.weight.dtype)
        er = _unweighted_rmsnorm(self.read_core(e_bank), out_dtype=torch.float32)
        g_log = self.gate_core(hn).float() + self.gate_core_phase(phase_k.to(dtype=self.gate_core_phase.weight.dtype)).float()
        g = torch.sigmoid(g_log)
        p_idx = min(max(0, int(pass_idx)), self.max_passes - 1)
        ax = self.alpha_x0[p_idx].to(dtype=h.dtype)
        return h + self.out_core((er * g).to(dtype=self.out_core.weight.dtype)) + ax * x0

    def apply_coda(self, h: torch.Tensor, e_bank: torch.Tensor) -> torch.Tensor:
        hn = _unweighted_rmsnorm(h, out_dtype=self.gate_coda.weight.dtype)
        er = _unweighted_rmsnorm(self.read_coda(e_bank), out_dtype=torch.float32)
        g = torch.sigmoid(self.gate_coda(hn).float())
        return h + self.out_coda((er * g).to(dtype=self.out_coda.weight.dtype))


class ContractiveODEGate(_ModuleBase):
    """Zero-init contractive pass gate: `z_{k+1} = z_ref + (1 + tanh(f(z_ref, phase_k))) * delta_k`."""

    def __init__(self, d_model: int, d_phase: int = 32, rank: int = 64) -> None:
        super().__init__()
        self.in_h = nn.Linear(d_model, rank, bias=False)
        self.in_p = nn.Linear(d_phase, rank, bias=True)
        self.out = nn.Linear(rank, d_model, bias=False)
        nn.init.normal_(self.in_h.weight, std=0.02)
        nn.init.normal_(self.in_p.weight, std=0.02)
        nn.init.zeros_(self.in_p.bias)
        nn.init.zeros_(self.out.weight)  # exact identity at step 0!

    def forward(self, z_ref: torch.Tensor, z_raw: torch.Tensor, phase_k: torch.Tensor) -> torch.Tensor:
        zn = _unweighted_rmsnorm(z_ref, out_dtype=self.in_h.weight.dtype)
        hid = F.silu(self.in_h(zn) + self.in_p(phase_k.to(dtype=self.in_p.weight.dtype)))
        g_ode = torch.tanh(self.out(hid).float())
        delta = z_raw.float() - z_ref.float()
        return (z_ref.float() + (1.0 + g_ode) * delta).to(dtype=z_raw.dtype)


class ExpectedPopHaltHead(_ModuleBase):
    """Zero-shock Expected-Pop halting hazard head: `W_pop=0, b_pop=-8.0 -> p(pass 3) > 0.999`."""

    def __init__(
        self,
        d_model: int,
        d_phase: int = 32,
        bias_init: float = -8.0,
        log_gamma_init: float = 0.0,
    ) -> None:
        super().__init__()
        self.proj_h = nn.Linear(d_model, 1, bias=False, dtype=torch.float32)
        self.proj_p = nn.Linear(d_phase, 1, bias=False, dtype=torch.float32)
        self.bias = nn.Parameter(torch.tensor(float(bias_init), dtype=torch.float32))
        self.log_gamma = nn.Parameter(torch.tensor(float(log_gamma_init), dtype=torch.float32))
        nn.init.zeros_(self.proj_h.weight)
        nn.init.zeros_(self.proj_p.weight)

    def hazard(self, z_next: torch.Tensor, phase_k: torch.Tensor, settle_k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(h_k, logit_k)` both `[B, T]` in FP32."""
        zn = _unweighted_rmsnorm(z_next, out_dtype=torch.float32)
        gamma = torch.exp(self.log_gamma.float().clamp(-4.0, 4.0))
        logit = self.proj_h(zn).squeeze(-1) + self.proj_p(phase_k.float()).squeeze(-1) - gamma * settle_k.float() + self.bias.float()
        return torch.sigmoid(logit), logit


# =============================================================================
# 3. Full Zero-Shock Quartz-Grafted Inkling-2 Model
# =============================================================================


class QuartzInkling2ForCausalLM(_ModuleBase):
    """Wraps read-only `Inkling2LoopForCausalLM` with modular, zero-shock Project Quartz grafts."""

    def __init__(self, base_model: Any, graft_cfg: QuartzGraftConfig) -> None:
        super().__init__()
        self.base = base_model
        self.graft_cfg = graft_cfg
        cfg = base_model.config
        d_model = int(cfg.hidden_size)
        n_experts = int(cfg.n_routed_experts)
        core_s = int(cfg.loop_layer_index_start)
        core_e = int(cfg.loop_layer_index_end)
        n_core = core_e - core_s

        self.register_buffer(
            "clock_phases",
            build_harmonic_clock_phases(graft_cfg.max_passes, graft_cfg.d_phase),
            persistent=True,
        )

        self.crystal_film: CrystalFiLM | None = (
            CrystalFiLM(d_model, n_core, n_experts, graft_cfg.max_passes, graft_cfg.d_phase)
            if graft_cfg.enable_crystal_film
            else None
        )
        self.echo_binder: CausalEchoBinder | None = (
            CausalEchoBinder(d_model, graft_cfg.d_echo, graft_cfg.echo_half_lives)
            if graft_cfg.enable_echo_binder
            else None
        )
        self.episodic_tape: FrozenEpisodicTape | None = (
            FrozenEpisodicTape(
                d_model,
                graft_cfg.d_tape,
                graft_cfg.tape_heads,
                graft_cfg.tape_window,
                graft_cfg.tape_landmark_stride,
            )
            if graft_cfg.enable_episodic_tape
            else None
        )
        self.mem_assim_entry: MemAssimSite | None = (
            MemAssimSite(d_model, graft_cfg.d_tape, graft_cfg.tape_heads, graft_cfg.d_phase)
            if graft_cfg.enable_episodic_tape
            else None
        )
        self.mem_assim_mid: MemAssimSite | None = (
            MemAssimSite(d_model, graft_cfg.d_tape, graft_cfg.tape_heads, graft_cfg.d_phase)
            if graft_cfg.enable_episodic_tape
            else None
        )
        self.engram_pre: RecursiveEngramPRE | None = (
            RecursiveEngramPRE(
                d_model,
                graft_cfg.engram_buckets,
                graft_cfg.d_eng,
                graft_cfg.d_eng_read,
                graft_cfg.max_passes,
                graft_cfg.d_phase,
            )
            if graft_cfg.enable_engram_pre
            else None
        )
        self.ode_gate: ContractiveODEGate | None = (
            ContractiveODEGate(d_model, graft_cfg.d_phase, graft_cfg.ode_rank)
            if graft_cfg.enable_ode_gate
            else None
        )
        self.halt_head: ExpectedPopHaltHead | None = (
            ExpectedPopHaltHead(
                d_model,
                graft_cfg.d_phase,
                graft_cfg.halt_bias_init,
                graft_cfg.halt_log_gamma_init,
            )
            if graft_cfg.enable_quartz_halt
            else None
        )

        # Runtime knockout overrides (set without mutating weights for Arm 3 ablations!)
        self.knockout_flags: dict[str, bool] = {}

        # Match base device/BF16 dtype on matmul modules while preserving strict FP32 control params
        dev = next(base_model.parameters()).device
        self._cast_graft_dtypes(dev)

    def _cast_graft_dtypes(self, device: torch.device) -> None:
        self.clock_phases = self.clock_phases.to(device=device, dtype=torch.float32)
        if self.crystal_film is not None:
            self.crystal_film.to(device=device, dtype=torch.bfloat16)
            self.crystal_film.loop_router_bias.data = self.crystal_film.loop_router_bias.data.to(
                device=device, dtype=torch.float32
            )
        if self.echo_binder is not None:
            self.echo_binder.to(device=device, dtype=torch.bfloat16)
            self.echo_binder.logit_decay.data = self.echo_binder.logit_decay.data.to(
                device=device, dtype=torch.float32
            )
        if self.episodic_tape is not None:
            self.episodic_tape.to(device=device, dtype=torch.bfloat16)
        if self.mem_assim_entry is not None:
            self.mem_assim_entry.to(device=device, dtype=torch.bfloat16)
        if self.mem_assim_mid is not None:
            self.mem_assim_mid.to(device=device, dtype=torch.bfloat16)
        if self.engram_pre is not None:
            self.engram_pre.to(device=device, dtype=torch.bfloat16)
            self.engram_pre.alpha_x0.data = self.engram_pre.alpha_x0.data.to(device=device, dtype=torch.float32)
        if self.ode_gate is not None:
            self.ode_gate.to(device=device, dtype=torch.bfloat16)
        if self.halt_head is not None:
            self.halt_head.to(device=device, dtype=torch.float32)

    def is_active(self, component: str) -> bool:
        """True iff component exists AND is not knocked out via `self.knockout_flags`."""
        if self.knockout_flags.get(component, False):
            return False
        if component == "crystal_film":
            return self.crystal_film is not None
        if component == "echo_binder":
            return self.echo_binder is not None
        if component == "episodic_tape":
            return self.episodic_tape is not None
        if component == "engram_pre":
            return self.engram_pre is not None
        if component == "ode_gate":
            return self.ode_gate is not None
        if component == "quartz_halt":
            return self.halt_head is not None
        return False

    def base_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.base.parameters() if p.requires_grad]

    def graft_parameters(self) -> list[nn.Parameter]:
        base_ids = {id(p) for p in self.base.parameters()}
        return [p for p in self.parameters() if id(p) not in base_ids and p.requires_grad]

    def param_breakdown(self) -> dict[str, int]:
        def _cnt(mod: nn.Module | None) -> int:
            return sum(p.numel() for p in mod.parameters()) if mod is not None else 0

        b = sum(p.numel() for p in self.base.parameters())
        cf = _cnt(self.crystal_film)
        eb = _cnt(self.echo_binder)
        et = _cnt(self.episodic_tape) + _cnt(self.mem_assim_entry) + _cnt(self.mem_assim_mid)
        ep = _cnt(self.engram_pre)
        ep_tab = (_cnt(self.engram_pre.tab_bi) + _cnt(self.engram_pre.tab_tri)) if self.engram_pre is not None else 0
        og = _cnt(self.ode_gate)
        hh = _cnt(self.halt_head)
        tot_g = cf + eb + et + ep + og + hh
        return {
            "base": b,
            "crystal_film": cf,
            "echo_binder": eb,
            "episodic_tape_memassim": et,
            "engram_pre_total": ep,
            "engram_pre_tables": ep_tab,
            "ode_gate": og,
            "halt_head": hh,
            "graft_total": tot_g,
            "total": b + tot_g,
        }

    def graft_diagnostics(self) -> dict[str, Any]:
        diag: dict[str, Any] = {}
        if self.crystal_film is not None:
            cf = self.crystal_film
            rb = cf.loop_router_bias.detach().float()
            diag["film_entry_w_rms"] = round(float(cf.film_entry.weight.float().pow(2).mean().sqrt().item()), 5)
            diag["film_mid_w_rms"] = round(float(cf.film_mid.weight.float().pow(2).mean().sqrt().item()), 5)
            diag["film_exit_w_rms"] = round(float(cf.film_exit.weight.float().pow(2).mean().sqrt().item()), 5)
            diag["router_bias_std"] = round(float(rb[:3].std().item()), 5)
            diag["router_bias_p0_p2_l2"] = round(float((rb[0] - rb[2]).norm().item()), 5)
            diag["router_phase_w_rms"] = round(float(cf.router_phase_proj.weight.float().pow(2).mean().sqrt().item()), 5)
        if self.echo_binder is not None:
            eb = self.echo_binder
            alphas = torch.sigmoid(eb.logit_decay.detach().float())
            hls = (-math.log(2.0) / torch.log(alphas.clamp(1e-6, 1.0 - 1e-6))).tolist()
            diag["echo_out_rms"] = round(float(eb.out_proj.weight.float().pow(2).mean().sqrt().item()), 5)
            diag["echo_half_lives"] = [round(float(x), 2) for x in hls]
        if self.episodic_tape is not None and self.mem_assim_entry is not None and self.mem_assim_mid is not None:
            diag["mem_entry_out_rms"] = round(
                float(self.mem_assim_entry.out_proj.weight.float().pow(2).mean().sqrt().item()), 5
            )
            diag["mem_mid_out_rms"] = round(
                float(self.mem_assim_mid.out_proj.weight.float().pow(2).mean().sqrt().item()), 5
            )
            diag["tape1_k_rms"] = round(float(self.episodic_tape.t1_k.weight.float().pow(2).mean().sqrt().item()), 5)
        if self.engram_pre is not None:
            ep = self.engram_pre
            diag["eng_out_pre_rms"] = round(float(ep.out_pre.weight.float().pow(2).mean().sqrt().item()), 5)
            diag["eng_out_core_rms"] = round(float(ep.out_core.weight.float().pow(2).mean().sqrt().item()), 5)
            diag["eng_out_coda_rms"] = round(float(ep.out_coda.weight.float().pow(2).mean().sqrt().item()), 5)
            diag["alpha_x0"] = [round(float(x), 5) for x in ep.alpha_x0.detach().float().tolist()]
        if self.ode_gate is not None:
            diag["ode_out_rms"] = round(float(self.ode_gate.out.weight.float().pow(2).mean().sqrt().item()), 5)
        if self.halt_head is not None:
            hh = self.halt_head
            diag["halt_bias"] = round(float(hh.bias.detach().item()), 4)
            diag["halt_gamma"] = round(float(torch.exp(hh.log_gamma.detach().clamp(-4.0, 4.0)).item()), 4)
            diag["halt_proj_h_rms"] = round(float(hh.proj_h.weight.detach().pow(2).mean().sqrt().item()), 5)
        return diag

    def save_checkpoint(self, out_dir: Path | str) -> None:
        from safetensors.torch import save_file

        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        prev_attn = getattr(self.base.config, "_attn_implementation", "eager")
        self.base.config._attn_implementation = "eager"
        try:
            self.base.save_pretrained(p, safe_serialization=True)
        finally:
            self.base.config._attn_implementation = prev_attn
        graft_sd = {
            k: v.detach().cpu().contiguous()
            for k, v in self.state_dict().items()
            if not k.startswith("base.")
        }
        save_file(graft_sd, str(p / "quartz_graft.safetensors"))
        (p / "quartz_config.json").write_text(json.dumps(asdict(self.graft_cfg), indent=2), encoding="utf-8")

    @classmethod
    def load_checkpoint(
        cls,
        ckpt_dir: Path | str,
        *,
        device: str = "cuda",
        experts_implementation: str = "grouped_mm",
    ) -> QuartzInkling2ForCausalLM:
        from safetensors.torch import load_file
        from transformers import AutoModelForCausalLM

        p = Path(ckpt_dir)
        cfg_d = json.loads((p / "quartz_config.json").read_text(encoding="utf-8"))
        if "echo_half_lives" in cfg_d:
            cfg_d["echo_half_lives"] = tuple(cfg_d["echo_half_lives"])
        g_cfg = QuartzGraftConfig(**cfg_d)
        base = AutoModelForCausalLM.from_pretrained(
            p,
            dtype=torch.bfloat16,
            device_map=device,
            experts_implementation=experts_implementation,
        )
        model = cls(base, g_cfg)
        qsd_p = p / "quartz_graft.safetensors"
        if qsd_p.exists() and g_cfg.has_any_graft():
            gsd = load_file(str(qsd_p), device=device)
            missing, unexpected = model.load_state_dict(gsd, strict=False)
            bad_missing = [k for k in missing if not k.startswith("base.")]
            assert not bad_missing and not unexpected, (
                f"Quartz graft reload mismatch: missing={bad_missing}, unexpected={unexpected}"
            )
        return model


# =============================================================================
# 4. Pure-BF16 Triton Optimizers (Dedicated Low-LR Engram Table + Halt Head)
# =============================================================================

if HAS_TRITON:

    @triton.jit
    def _bf16_g2_row_mean_kernel(g_ptr, vr_out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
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
        g_ptr, vc_part_ptr, M, N, n_splits, rows_per_split, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
    ):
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
        p_ptr, g_ptr, m_ptr, vr_ptr, vc_ptr, vmean_ptr,
        M, N, n_elem, lr, wd, b1, one_minus_b1, inv_bc1, inv_bc2, eps, seed_m, seed_w,
        CAUTIOUS_WD: tl.constexpr, BLOCK: tl.constexpr,
    ):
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
        denom = tl.sqrt(((vr * vc) / vm) * inv_bc2) + eps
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
        g_ptr, m_ptr, buf_ptr, n_elem, beta1, one_minus_beta1, seed_m,
        NESTEROV: tl.constexpr, BLOCK: tl.constexpr,
    ):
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

    @triton.jit
    def _normuon_row_ema_sumsq_kernel(
        o_ptr, vr_ptr, rnsq_ptr, M_s, N_s, b2, one_m_b2, inv_bc2,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_m = tl.program_id(1)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = rm < M_s
        base_o = pid_b.to(tl.int64) * (M_s * N_s) + rm.to(tl.int64)[:, None] * N_s
        acc = tl.zeros([BLOCK_M], dtype=tl.float32)
        for n0 in range(0, N_s, BLOCK_N):
            rn = n0 + tl.arange(0, BLOCK_N)
            n_mask = rn < N_s
            o = tl.load(o_ptr + base_o + rn.to(tl.int64)[None, :], mask=m_mask[:, None] & n_mask[None, :], other=0.0).to(
                tl.float32
            )
            acc += tl.sum(o * o, axis=1)
        row_sq = acc * (1.0 / N_s)
        vr_off = pid_b.to(tl.int64) * M_s + rm.to(tl.int64)
        vr_new = tl.load(vr_ptr + vr_off, mask=m_mask, other=0.0) * b2 + row_sq * one_m_b2
        tl.store(vr_ptr + vr_off, vr_new, mask=m_mask)
        tl.store(rnsq_ptr + vr_off, row_sq / tl.maximum(vr_new * inv_bc2, 1e-12), mask=m_mask)

    @triton.jit(do_not_specialize=["seed_w"])
    def _normuon_fused_apply_sr_kernel(
        p_ptr, o_ptr, vr_ptr, sscale_ptr, M_s, N_s, n_elem, lr, wd, inv_bc2, seed_w,
        CAUTIOUS_WD: tl.constexpr, BLOCK: tl.constexpr,
    ):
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


def _copy_fp32_to_bf16_sr_(dst_bf16: torch.Tensor, src_fp32: torch.Tensor) -> None:
    x_i32 = src_fp32.view(torch.int32)
    rand_u16 = torch.randint(0, 65536, x_i32.shape, device=x_i32.device, dtype=torch.int32)
    r_i32 = (x_i32 + rand_u16) & (-65536)
    dst_bf16.copy_(r_i32.view(torch.float32).to(torch.bfloat16))


class QuartzFactoredAdamW:
    """Fused Triton SR-BF16 Factored AdamW + CautiousWD (exact FP32 AdamW for small/FP32 params)."""

    def __init__(
        self,
        param_groups: list[dict[str, Any]],
        *,
        betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.01,
        eps: float = 1e-8,
        seed: int = 1337,
        cautious_wd: bool = True,
    ) -> None:
        self.param_groups = [{**pg, "params": [p for p in pg["params"] if p.requires_grad]} for pg in param_groups]
        self.betas = betas
        self.weight_decay = float(weight_decay)
        self.eps = float(eps)
        self.state: dict[int, dict[str, Any]] = {}
        self.step_num = 0
        self._seed = int(seed)
        self.cautious_wd = bool(cautious_wd)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for pg in self.param_groups:
            for p in pg["params"]:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()

    @_no_grad()
    def step(self) -> None:
        self.step_num += 1
        b1, b2 = self.betas
        inv_bc1 = 1.0 / (1.0 - b1**self.step_num)
        inv_bc2 = 1.0 / (1.0 - b2**self.step_num)
        om_b1, om_b2 = 1.0 - b1, 1.0 - b2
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
                    st = {"m": torch.zeros_like(p, dtype=torch.bfloat16 if is_bf16 else torch.float32)}
                    if use_factored:
                        st["v_r"] = torch.zeros(p.shape[:-1], device=p.device, dtype=torch.float32)
                        st["v_c"] = torch.zeros((*p.shape[:-2], p.shape[-1]), device=p.device, dtype=torch.float32)
                    else:
                        st["v"] = torch.zeros_like(p, dtype=torch.float32)
                    self.state[pid] = st

                if use_factored and HAS_TRITON and p.is_cuda and p.is_contiguous():
                    g_c = p.grad.contiguous()
                    if g_c.dtype != torch.bfloat16:
                        g_c = g_c.to(torch.bfloat16)
                    m_dim, n_dim = int(p.shape[-2]), int(p.shape[-1])
                    b_dim = int(p.numel() // (m_dim * n_dim))
                    vr_cur = torch.empty((b_dim, m_dim), device=p.device, dtype=torch.float32)
                    _bf16_g2_row_mean_kernel[(b_dim, triton.cdiv(m_dim, 16))](
                        g_c, vr_cur, m_dim, n_dim, BLOCK_M=16, BLOCK_N=128, num_warps=4
                    )
                    n_splits = min(32, max(1, (m_dim + 255) // 256))
                    rows_per_split = (m_dim + n_splits - 1) // n_splits
                    vc_part = torch.empty((b_dim, n_splits, n_dim), device=p.device, dtype=torch.float32)
                    _bf16_g2_col_split_kernel[(b_dim, n_splits, triton.cdiv(n_dim, 64))](
                        g_c, vc_part, m_dim, n_dim, n_splits, rows_per_split, BLOCK_M=32, BLOCK_N=64, num_warps=4
                    )
                    vc_cur = vc_part.sum(dim=1) if n_splits > 1 else vc_part.squeeze(1)
                    vr = st["v_r"].view(b_dim, m_dim)
                    vc = st["v_c"].view(b_dim, n_dim)
                    vr.mul_(b2).add_(vr_cur, alpha=om_b2)
                    vc.mul_(b2).add_(vc_cur, alpha=om_b2)
                    v_mean = vr.mean(dim=-1).clamp_min(1e-12).contiguous()
                    n_elem = int(p.numel())
                    seed_m = ((self._seed + self.step_num * 1000003 + p_idx * 9176) & 0x7FFFFFFF) | 1
                    seed_w = ((seed_m ^ 0x5A5A5A5A) & 0x7FFFFFFF) | 1
                    _fused_sr_factored_adamw_kernel[(triton.cdiv(n_elem, 1024),)](
                        p.data, g_c, st["m"], vr, vc, v_mean,
                        m_dim, n_dim, n_elem, lr, wd, b1, om_b1, inv_bc1, inv_bc2, self.eps, seed_m, seed_w,
                        CAUTIOUS_WD=self.cautious_wd, BLOCK=1024, num_warps=4,
                    )
                else:
                    g = p.grad.float()
                    m_f = st["m"].float().mul_(b1).add_(g, alpha=om_b1)
                    if is_bf16:
                        _copy_fp32_to_bf16_sr_(st["m"], m_f)
                    else:
                        st["m"].copy_(m_f)
                    g2 = g.square()
                    if use_factored:
                        vr = st["v_r"].mul_(b2).add_(g2.mean(dim=-1), alpha=om_b2)
                        vc = st["v_c"].mul_(b2).add_(g2.mean(dim=-2), alpha=om_b2)
                        v_mean = vr.mean(dim=-1, keepdim=True).clamp_min(1e-12)
                        v_est = (vr.unsqueeze(-1) * vc.unsqueeze(-2)) / v_mean.unsqueeze(-1)
                        denom = (v_est * inv_bc2).sqrt_().add_(self.eps)
                    else:
                        v = st["v"].mul_(b2).add_(g2, alpha=om_b2)
                        denom = (v * inv_bc2).sqrt_().add_(self.eps)
                    upd = (m_f * inv_bc1).div_(denom)
                    eff_wd = wd if p.ndim >= 2 else 0.0
                    w_f = p.float()
                    if eff_wd > 0.0:
                        if self.cautious_wd:
                            w_f.add_(w_f * (upd * w_f > 0.0).float(), alpha=-lr * eff_wd)
                        else:
                            w_f.mul_(1.0 - lr * eff_wd)
                    w_f.add_(upd, alpha=-lr)
                    if is_bf16:
                        _copy_fp32_to_bf16_sr_(p.data, w_f)
                    else:
                        p.data.copy_(w_f)


_MUON_EXCLUDED_SUBSTRS: tuple[str, ...] = (
    "embed_tokens",
    "lm_head",
    "tab_bi",
    "tab_tri",
    "mlp.gate",
    "relative_position_bias",
    "sink_proj",
    "conv",
    "norm",
    "halt_head",
    "crystal_film",
    "echo_binder.logit_decay",
    "engram_pre.alpha_x0",
)


def _is_muon_param(name: str, p: torch.Tensor) -> bool:
    if not p.requires_grad or p.dtype != torch.bfloat16 or p.ndim not in (2, 3):
        return False
    if min(int(p.shape[-2]), int(p.shape[-1])) < 64:
        return False
    return not any(sub in name for sub in _MUON_EXCLUDED_SUBSTRS)


class QuartzNorMuonCWD:
    """Self-contained Pure-BF16 PolarExpress-5 NorMuon + CautiousWD + Philox SR-BF16 optimizer."""

    def __init__(
        self,
        model: QuartzInkling2ForCausalLM,
        *,
        lr_base: float = 1.0e-4,
        lr_graft: float = 1.0e-3,
        lr_engram_table: float = 2.0e-4,
        lr_halt: float = 2.5e-2,
        weight_decay: float = 0.01,
        muon_beta1: float = 0.95,
        muon_beta2: float = 0.95,
        adam_betas: tuple[float, float] = (0.9, 0.95),
        ns_steps: int = 5,
        rms_target: float = 0.20,
        cautious_wd: bool = True,
        seed: int = 1337,
    ) -> None:
        self.muon_beta1 = float(muon_beta1)
        self.muon_beta2 = float(muon_beta2)
        self.ns_steps = int(ns_steps)
        self.rms_target = float(rms_target)
        self.cautious_wd = bool(cautious_wd)
        self._seed = int(seed)
        self.step_num = 0
        self.muon_state: dict[int, dict[str, Any]] = {}

        base_ids = {id(p) for p in model.base_parameters()}
        muon_base: list[tuple[str, nn.Parameter]] = []
        muon_graft: list[tuple[str, nn.Parameter]] = []
        adam_base: list[nn.Parameter] = []
        adam_graft: list[nn.Parameter] = []
        adam_eng_tab: list[nn.Parameter] = []
        adam_halt: list[nn.Parameter] = []

        seen: set[int] = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            is_base = id(p) in base_ids
            if not is_base and ("tab_bi" in name or "tab_tri" in name):
                adam_eng_tab.append(p)
            elif not is_base and "halt_head" in name:
                adam_halt.append(p)
            elif _is_muon_param(name, p):
                (muon_base if is_base else muon_graft).append((name, p))
            else:
                (adam_base if is_base else adam_graft).append(p)

        self._muon_groups: list[dict[str, Any]] = []
        if muon_base:
            self._muon_groups.append(
                {"params": [p for _, p in muon_base], "names": [n for n, _ in muon_base], "lr": lr_base, "lr_mult": 1.0, "weight_decay": weight_decay, "group": "muon_base"}
            )
        if muon_graft:
            self._muon_groups.append(
                {"params": [p for _, p in muon_graft], "names": [n for n, _ in muon_graft], "lr": lr_graft, "lr_mult": lr_graft / lr_base, "weight_decay": weight_decay, "group": "muon_graft"}
            )

        adam_pgs: list[dict[str, Any]] = []
        if adam_base:
            adam_pgs.append({"params": adam_base, "lr": lr_base, "lr_mult": 1.0, "weight_decay": weight_decay, "group": "adam_base"})
        if adam_graft:
            adam_pgs.append({"params": adam_graft, "lr": lr_graft, "lr_mult": lr_graft / lr_base, "weight_decay": weight_decay, "group": "adam_graft"})
        if adam_eng_tab:
            adam_pgs.append({"params": adam_eng_tab, "lr": lr_engram_table, "lr_mult": lr_engram_table / lr_base, "weight_decay": 0.0, "group": "engram_table"})
        if adam_halt:
            adam_pgs.append({"params": adam_halt, "lr": lr_halt, "lr_mult": lr_halt / lr_base, "weight_decay": 0.0, "group": "halt_head"})

        self.adamw = QuartzFactoredAdamW(adam_pgs, betas=adam_betas, weight_decay=weight_decay, seed=seed + 7919, cautious_wd=cautious_wd)
        self.param_groups = [*self._muon_groups, *self.adamw.param_groups]
        self.n_muon_params = sum(p.numel() for pg in self._muon_groups for p in pg["params"])
        self.n_adam_params = sum(p.numel() for pg in self.adamw.param_groups for p in pg["params"])

    def zero_grad(self, set_to_none: bool = True) -> None:
        for pg in self.param_groups:
            for p in pg["params"]:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()

    @_no_grad()
    def step(self) -> None:
        from model1.kernels.triton.muon import polar_express_triton

        self.step_num += 1
        b1, b2 = self.muon_beta1, self.muon_beta2
        om_b1, om_b2 = 1.0 - b1, 1.0 - b2
        inv_bc2 = 1.0 / (1.0 - b2**self.step_num)
        p_idx = 0

        for pg in self._muon_groups:
            lr, wd = float(pg["lr"]), float(pg["weight_decay"])
            dense_buckets: dict[tuple[int, int, bool], list[tuple[int, nn.Parameter]]] = {}
            moe_list: list[tuple[int, str, nn.Parameter]] = []

            for name, p in zip(pg["names"], pg["params"], strict=True):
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

            def _make_buf(p_t: nn.Parameter, idx_i: int) -> torch.Tensor:
                st_i = self.muon_state[id(p_t)]
                g_c = p_t.grad.contiguous()
                if g_c.dtype != torch.bfloat16:
                    g_c = g_c.to(torch.bfloat16)
                buf = torch.empty_like(g_c)
                n_el = int(p_t.numel())
                seed_m = ((self._seed + self.step_num * 1000003 + idx_i * 9176) & 0x7FFFFFFF) | 1
                _muon_momentum_nesterov_sr_kernel[(triton.cdiv(n_el, 1024),)](
                    g_c, st_i["m"], buf, n_el, b1, om_b1, seed_m, NESTEROV=True, BLOCK=1024, num_warps=4
                )
                return buf

            def _apply_upd(p_t: nn.Parameter, orth_3d: torch.Tensor, raw_norms: torch.Tensor, idx_i: int, lr_v: float = lr, wd_v: float = wd) -> None:
                st_i = self.muon_state[id(p_t)]
                vr = st_i["v_row"]
                o_c = orth_3d.contiguous()
                b_s, m_s, n_s = int(o_c.shape[0]), int(o_c.shape[1]), int(o_c.shape[2])
                rnsq = torch.empty((b_s, m_s), device=p_t.device, dtype=torch.float32)
                _normuon_row_ema_sumsq_kernel[(b_s, triton.cdiv(m_s, 16))](
                    o_c, vr, rnsq, m_s, n_s, b2, om_b2, inv_bc2, BLOCK_M=16, BLOCK_N=128, num_warps=4
                )
                slice_rms = rnsq.mean(dim=-1).sqrt().clamp_min(1e-8)
                active = (raw_norms.reshape(-1) > 1e-9).to(torch.float32)
                sscale = ((self.rms_target / slice_rms) * active).contiguous()
                n_el = int(p_t.numel())
                seed_w = (((self._seed + self.step_num * 1000003 + idx_i * 9176) ^ 0x5A5A5A5A) & 0x7FFFFFFF) | 1
                _normuon_fused_apply_sr_kernel[(triton.cdiv(n_el, 1024),)](
                    p_t.data, o_c, vr, sscale, m_s, n_s, n_el, lr_v, wd_v, inv_bc2, seed_w,
                    CAUTIOUS_WD=self.cautious_wd, BLOCK=1024, num_warps=4,
                )

            for idx_i, name, p in moe_list:
                split_gu = ("gate_up" in name) and (int(p.shape[1]) % 2 == 0)
                buf = _make_buf(p, idx_i)
                e_cnt, m_raw, n_raw = int(p.shape[0]), int(p.shape[1]), int(p.shape[2])
                buf_3d = buf.view(e_cnt * 2, m_raw // 2, n_raw) if split_gu else buf
                orth, raw_norms = polar_express_triton(buf_3d, n_steps=self.ns_steps, safety_factor=1.01, return_norms=True)
                _apply_upd(p, orth, raw_norms, idx_i)

            for (m_raw, n_raw, split_gu), items in dense_buckets.items():
                for c0 in range(0, len(items), 24):
                    sub = items[c0 : c0 + 24]
                    bufs = [
                        _make_buf(p, idx_i).view(2, m_raw // 2, n_raw) if split_gu else _make_buf(p, idx_i).unsqueeze(0)
                        for idx_i, p in sub
                    ]
                    stacked = torch.cat(bufs, dim=0)
                    orth_all, raw_norms = polar_express_triton(stacked, n_steps=self.ns_steps, safety_factor=1.01, return_norms=True)
                    step_b = 2 if split_gu else 1
                    for j, (idx_i, p) in enumerate(sub):
                        s0 = j * step_b
                        _apply_upd(p, orth_all[s0 : s0 + step_b], raw_norms[s0 : s0 + step_b], idx_i)

        self.adamw.step()


# =============================================================================
# 5. Pure-BF16 Triton Execution Engine + Anchored Selective Core Backprop
# =============================================================================


def _dyn_short_conv_4tap_bf16(
    hidden_states: torch.Tensor,
    dynamic_input: torch.Tensor,
    static_weight: torch.Tensor,
    weight_proj: nn.Linear,
    num_heads: int,
) -> torch.Tensor:
    input_dtype = hidden_states.dtype
    bsz, seq_len, hidden_size = hidden_states.shape
    head_dim = hidden_size // num_heads
    dw = weight_proj(dynamic_input).float().view(bsz, seq_len, num_heads, 1, 4)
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


def _fast_message_gate_bf16(gate_mod: nn.Module, h: torch.Tensor, h_norm: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
    w_down = gate_mod.down_proj.weight
    w_dt = w_down.dtype
    d_model = h_norm.shape[-1]
    m_norm = _unweighted_rmsnorm(msg, out_dtype=w_dt)
    gh = (F.linear(h_norm.to(w_dt), w_down[:, :d_model]) + F.linear(m_norm, w_down[:, d_model:])).float()
    fg = torch.tanh(gate_mod.forget_gate_proj(gh))
    mg = torch.tanh(gate_mod.message_gate_proj(gh))
    return ((1.0 - fg) * h.float() + mg * msg.float()).to(h.dtype)


class _CompiledQuartzLayer(_ModuleBase):
    """Stateless pure-BF16 Triton layer wrapper compiled via TorchInductor to fuse all elementwise ops."""

    def __init__(self, layer: Any, is_full: bool) -> None:
        super().__init__()
        self.layer = layer
        self.is_full = bool(is_full)

    def forward(
        self,
        h: torch.Tensor,
        normed_blocks: torch.Tensor,
        position_ids: torch.Tensor,
        pass_bias: torch.Tensor | None,
        normed_prev_blocks: torch.Tensor | None,
        prev_hidden: torch.Tensor | None,
        msg_query_row: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from model1.kernels.triton import (
            flash_rpb_sink_triton,
            grouped_gemm_gather_triton,
            grouped_gemm_triton,
            moe_topk_unpermute_triton,
            multi_query_block_attn_res_triton,
            short_conv_4tap_triton,
        )

        layer = self.layer
        is_full = self.is_full
        dtype = h.dtype
        bsz, seq_len, _ = h.shape
        block_residual = h

        if layer.attention_input is None:
            q_h = k_h = v_h = h
            attn_in = h
        else:
            ar_out = multi_query_block_attn_res_triton(normed_blocks, h, layer.attention_input.query).unbind(-2)
            if is_full:
                q_h, k_h, v_h = ar_out
                attn_in = h
            else:
                attn_in = ar_out[0]
                q_h = k_h = v_h = attn_in

        mlp_msg: torch.Tensor | None = None
        if normed_prev_blocks is not None and prev_hidden is not None and msg_query_row is not None:
            msgs = multi_query_block_attn_res_triton(normed_prev_blocks, prev_hidden, msg_query_row)
            q_msg, k_msg, v_msg, mlp_msg = msgs.unbind(-2)
            if is_full:
                q_in = layer.q_input_layernorm(
                    _fast_message_gate_bf16(layer.q_message_gate, q_h, _unweighted_rmsnorm(q_h, out_dtype=dtype), q_msg)
                ).to(dtype)
                k_in = layer.k_input_layernorm(
                    _fast_message_gate_bf16(layer.k_message_gate, k_h, _unweighted_rmsnorm(k_h, out_dtype=dtype), k_msg)
                ).to(dtype)
                v_in = layer.v_input_layernorm(
                    _fast_message_gate_bf16(layer.v_message_gate, v_h, _unweighted_rmsnorm(v_h, out_dtype=dtype), v_msg)
                ).to(dtype)
            else:
                a_n = _unweighted_rmsnorm(attn_in, out_dtype=dtype)
                q_in = layer.input_layernorm(_fast_message_gate_bf16(layer.q_message_gate, attn_in, a_n, q_msg)).to(dtype)
                k_in = layer.input_layernorm(_fast_message_gate_bf16(layer.k_message_gate, attn_in, a_n, k_msg)).to(dtype)
                v_in = layer.input_layernorm(_fast_message_gate_bf16(layer.v_message_gate, attn_in, a_n, v_msg)).to(dtype)
        else:
            if is_full:
                q_in = layer.q_input_layernorm(q_h).to(dtype)
                k_in = layer.k_input_layernorm(k_h).to(dtype)
                v_in = layer.v_input_layernorm(v_h).to(dtype)
            else:
                q_in = k_in = v_in = layer.input_layernorm(attn_in).to(dtype)

        attn = layer.self_attn
        hd = int(attn.head_dim)
        nh = int(attn.num_heads)
        nkv = int(attn.num_key_value_heads)

        q = attn.q_proj.norm(attn.q_proj.linear(q_in).view(bsz, seq_len, nh, hd), position_ids).transpose(1, 2)
        k_ctx = attn.k_proj.linear(k_in)
        v_ctx = attn.v_proj.linear(v_in)
        if is_full:
            k_ctx = _dyn_short_conv_4tap_bf16(k_ctx, k_in, attn.k_proj.sconv.static_weight, attn.k_proj.sconv.weight_proj, nkv)
            v_ctx = _dyn_short_conv_4tap_bf16(v_ctx, v_in, attn.v_proj.sconv.static_weight, attn.v_proj.sconv.weight_proj, nkv)
        else:
            k_ctx = short_conv_4tap_triton(k_ctx, attn.k_proj.sconv.conv1d.weight)
            v_ctx = short_conv_4tap_triton(v_ctx, attn.v_proj.sconv.conv1d.weight)
        k = attn.k_proj.norm(k_ctx.view(bsz, seq_len, nkv, hd)).transpose(1, 2)
        v = attn.v_proj.norm(v_ctx.view(bsz, seq_len, nkv, hd)).transpose(1, 2)

        rpb = attn.relative_position_bias
        rs = rpb.norm(rpb.linear(q_in).view(bsz, seq_len, nh, -1), position_ids).transpose(1, 2)
        sinks = attn.sink_proj(q_in).transpose(1, 2)
        out_h, _lse = flash_rpb_sink_triton(q, k, v, rs, rpb.proj, sinks, sm_scale=float(attn.scaling))
        a_out = out_h.transpose(1, 2).reshape(bsz, seq_len, -1)
        o_gate = torch.sigmoid(attn.o_proj.gate_proj(q_in).float())
        a_out = attn.o_proj.linear((a_out.float() * o_gate).to(a_out.dtype))
        a_out = short_conv_4tap_triton(a_out, layer.post_attention_convolution.conv1d.weight)

        if layer.is_block_boundary:
            residual = a_out
            nb_for_mlp = torch.cat(
                [normed_blocks, _unweighted_rmsnorm(block_residual, out_dtype=normed_blocks.dtype).unsqueeze(-2)],
                dim=-2,
            )
        else:
            residual = (block_residual.float() + a_out.float()).to(dtype)
            nb_for_mlp = normed_blocks

        mlp_h = multi_query_block_attn_res_triton(nb_for_mlp, residual, layer.mlp_input.query).unbind(-2)[0]
        if mlp_msg is not None:
            mlp_h = _fast_message_gate_bf16(layer.mlp_message_gate, mlp_h, _unweighted_rmsnorm(mlp_h, out_dtype=dtype), mlp_msg)

        mlp_in = layer.post_attention_layernorm(mlp_h).to(dtype)
        hs_flat = mlp_in.reshape(-1, mlp_in.shape[-1])
        gate = layer.mlp.gate
        logits = F.linear(hs_flat.float(), gate.weight)
        if pass_bias is not None:
            logits = logits + pass_bias
        scores = gate.score_fn(logits)
        indices = torch.topk(scores + gate.e_score_correction_bias, gate.top_k, dim=-1, sorted=False).indices
        weights = scores.gather(1, indices)
        weights = (weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)) * gate.routed_scaling_factor

        experts = layer.mlp.experts
        num_tokens = hs_flat.size(0)
        num_top_k = indices.size(-1)
        expert_ids_g, perm = torch.sort(indices.reshape(-1))
        gather_idx = perm // num_top_k
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(perm.size(0), device=perm.device)
        inv_perm_2d = inv_perm.view(num_tokens, num_top_k)
        tokens_per_expert = torch.histc(expert_ids_g.int(), bins=experts.num_experts, min=0, max=experts.num_experts - 1)
        offsets = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)

        proj_out = grouped_gemm_gather_triton(
            hs_flat.to(experts.gate_up_proj.dtype),
            gather_idx,
            inv_perm_2d,
            experts.gate_up_proj.transpose(-2, -1),
            offsets,
            use_fp8=False,
        )
        g_part, u_part = proj_out.chunk(2, dim=-1)
        act_out = experts.act_fn(g_part, u_part)
        down_out = grouped_gemm_triton(
            act_out.to(experts.down_proj.dtype),
            experts.down_proj.transpose(-2, -1),
            offsets,
            use_fp8=False,
        )
        routed = moe_topk_unpermute_triton(down_out, weights.float(), perm, inv_perm_2d).to(dtype).view(bsz, seq_len, -1)
        mlp_out = short_conv_4tap_triton(routed, layer.post_mlp_convolution.conv1d.weight)
        return (residual.float() + mlp_out.float()).to(dtype), tokens_per_expert


class QuartzInkling2Engine:
    """Strict Same-Precision Pure-BF16 Triton Engine for `QuartzInkling2ForCausalLM`."""

    def __init__(
        self,
        model: QuartzInkling2ForCausalLM,
        *,
        seq_len: int = 1024,
        router_bias_gamma: float = 1e-3,
        use_triton_kernels: bool = True,
        compile_layers: bool = True,
    ) -> None:
        self.model = model
        self.base = model.base
        self.cfg = model.base.config
        self.gcfg = model.graft_cfg
        self.seq_len = int(seq_len)
        self.router_bias_gamma = float(router_bias_gamma)
        self.use_triton_kernels = bool(use_triton_kernels and HAS_TRITON)
        self.device = next(model.parameters()).device

        self.n_layers = int(self.cfg.num_hidden_layers)
        self.n_experts = int(self.cfg.n_routed_experts)
        self.core_s = int(self.cfg.loop_layer_index_start)
        self.core_e = int(self.cfg.loop_layer_index_end)
        self.n_core = self.core_e - self.core_s
        self.n_valid_vocab = int(self.base.lm_head.weight.shape[0])
        self.lm_pad = (16 - (self.n_valid_vocab % 16)) % 16
        self.softcap = float(self.base.logit_softcap.softcap)
        self.layer_is_full = [self.cfg.layer_types[i] != "hybrid_sliding" for i in range(self.n_layers)]
        self.router_counts = torch.zeros((self.n_layers, self.n_experts), dtype=torch.float64, device=self.device)
        self._pos_cache: dict[int, torch.Tensor] = {}

        # Optional TorchInductor fusion of pure-BF16 layer elementwise ops (huge speedup on H200!)
        self.compile_layers = bool(compile_layers and self.device.type == "cuda")
        self._blocks: list[Any] = []
        for li in range(self.n_layers):
            blk = _CompiledQuartzLayer(self.base.model.layers[li], self.layer_is_full[li])
            self._blocks.append(torch.compile(blk, mode="default") if self.compile_layers else blk)

    def _get_pos(self, t_len: int) -> torch.Tensor:
        if t_len not in self._pos_cache:
            self._pos_cache[t_len] = torch.arange(t_len, device=self.device, dtype=torch.long).unsqueeze(0)
        return self._pos_cache[t_len]

    def _bar(self, normed_blocks: torch.Tensor, partial: torch.Tensor, query: torch.Tensor) -> tuple[torch.Tensor, ...]:
        from model1.kernels.triton import multi_query_block_attn_res_triton

        return multi_query_block_attn_res_triton(normed_blocks, partial, query).unbind(-2)

    def _msg_bar(self, normed_prev_blocks: torch.Tensor, prev_hidden: torch.Tensor, query_row: torch.Tensor) -> torch.Tensor:
        from model1.kernels.triton import multi_query_block_attn_res_triton

        return multi_query_block_attn_res_triton(normed_prev_blocks, prev_hidden, query_row)

    def _sconv(self, h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        from model1.kernels.triton import short_conv_4tap_triton

        return short_conv_4tap_triton(h, w)

    def _run_layer(
        self,
        li: int,
        h: torch.Tensor,
        normed_blocks: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        pass_bias: torch.Tensor | None = None,
        normed_prev_blocks: torch.Tensor | None = None,
        prev_hidden: torch.Tensor | None = None,
        msg_query_row: torch.Tensor | None = None,
        record_router: bool = False,
    ) -> torch.Tensor:
        out, tokens_per_expert = self._blocks[li](
            h, normed_blocks, position_ids, pass_bias, normed_prev_blocks, prev_hidden, msg_query_row
        )
        if record_router:
            with torch.no_grad():
                self.router_counts[li] += tokens_per_expert.to(torch.float64)
        return out

    def _run_coda(
        self,
        z_exit: torch.Tensor,
        bs_exit: torch.Tensor,
        pos: torch.Tensor,
        e_bank: torch.Tensor | None,
        *,
        record_router: bool = False,
    ) -> torch.Tensor:
        h = z_exit
        nb = bs_exit
        nb_dt = nb.dtype
        if self.model.is_active("engram_pre") and e_bank is not None:
            assert self.model.engram_pre is not None
            h = self.model.engram_pre.apply_coda(h, e_bank)
        for li in range(self.core_e, self.n_layers):
            new_h = self._run_layer(li, h, nb, pos, record_router=record_router)
            if self.base.model.layers[li].is_block_boundary:
                nb = torch.cat([nb, _unweighted_rmsnorm(h, out_dtype=nb_dt).unsqueeze(-2)], dim=-2)
            h = new_h
        h = self._bar(nb, h, self.base.model.final_input.query)[0]
        return self.base.model.norm(h).to(z_exit.dtype)

    def _run_core_pass(
        self,
        p_idx: int,
        h_pre_echo: torch.Tensor,
        bs_pre: torch.Tensor,
        x0: torch.Tensor,
        pos: torch.Tensor,
        e_bank: torch.Tensor | None,
        tape_packed: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        prev_bs: torch.Tensor | None,
        prev_h: torch.Tensor | None,
        *,
        record_router: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.model
        phase_k = m.clock_phases[min(p_idx, m.graft_cfg.max_passes - 1)]
        msg_q = self.base.model.message_input.query
        h = h_pre_echo
        nb = bs_pre
        nb_dt = nb.dtype

        use_cf = m.is_active("crystal_film") and m.crystal_film is not None
        use_ep = m.is_active("engram_pre") and m.engram_pre is not None and e_bank is not None
        use_tape = m.is_active("episodic_tape") and tape_packed is not None and m.mem_assim_entry is not None and m.mem_assim_mid is not None

        # Core entry grafts (before L6)
        if use_cf:
            h = m.crystal_film.apply_entry(h, phase_k)  # type: ignore[union-attr]
        if use_ep:
            h = m.engram_pre.apply_core(h, x0, e_bank, p_idx, phase_k)  # type: ignore[union-attr,arg-type]
        if use_tape:
            h = h + m.mem_assim_entry(h, tape_packed[0], tape_packed[1], tape_packed[2], phase_k)  # type: ignore[union-attr,index]

        router_biases = m.crystal_film.get_router_biases(p_idx, phase_k) if use_cf else None  # type: ignore[union-attr]
        mid_li = self.core_s + self.n_core // 2  # L12

        for ll_idx, li in enumerate(range(self.core_s, self.core_e)):
            if li == mid_li:
                if use_cf:
                    h = m.crystal_film.apply_mid(h, phase_k)  # type: ignore[union-attr]
                if use_tape:
                    h = h + m.mem_assim_mid(h, tape_packed[0], tape_packed[1], tape_packed[2], phase_k)  # type: ignore[union-attr,index]
            pb = router_biases[ll_idx] if router_biases is not None else None
            mq = msg_q[ll_idx] if (prev_bs is not None and prev_h is not None) else None
            new_h = self._run_layer(
                li, h, nb, pos,
                pass_bias=pb,
                normed_prev_blocks=prev_bs,
                prev_hidden=prev_h,
                msg_query_row=mq,
                record_router=record_router,
            )
            if self.base.model.layers[li].is_block_boundary:
                nb = torch.cat([nb, _unweighted_rmsnorm(h, out_dtype=nb_dt).unsqueeze(-2)], dim=-2)
            h = new_h

        if use_cf:
            h = m.crystal_film.apply_exit(h, phase_k)  # type: ignore[union-attr]
        return h, nb

    def forward_trunk_passes(
        self,
        input_ids: torch.Tensor,
        *,
        k_passes: int = 3,
        record_router: bool = False,
        selective_jfb: bool = False,
        tape_override: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        """Run Prelude + `k_passes` Core passes (with frozen `Tape_1` after `k=0`!) and return pass states."""
        m = self.model
        bsz, seq_len = input_ids.shape
        pos = self._get_pos(seq_len)

        e_bank = m.engram_pre.lookup_bank(input_ids) if m.is_active("engram_pre") and m.engram_pre is not None else None
        x0 = self.base.model.embed_tokens.embed_norm(F.embedding(input_ids, self.base.model.embed_tokens.weight))
        h = x0
        if m.is_active("engram_pre") and m.engram_pre is not None and e_bank is not None:
            h = m.engram_pre.apply_prelude(h, e_bank)

        nb_dt = x0.dtype
        nb = h.new_zeros((bsz, seq_len, 0, h.shape[-1]), dtype=nb_dt)

        # 1. Prelude L0..L5
        for li in range(self.core_s):
            new_h = self._run_layer(li, h, nb, pos, record_router=record_router)
            if self.base.model.layers[li].is_block_boundary:
                nb = torch.cat([nb, _unweighted_rmsnorm(h, out_dtype=nb_dt).unsqueeze(-2)], dim=-2)
            h = new_h

        if m.is_active("echo_binder") and m.echo_binder is not None:
            h = h + m.echo_binder(h)

        h_pre_echo, bs_pre = h, nb
        num_pre_blocks = bs_pre.shape[-2]

        # 2. Write Tape_0 from Prelude output (never sees any pass > 0!)
        tape0_raw: tuple[torch.Tensor, torch.Tensor] | None = None
        tape0_packed: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if m.is_active("episodic_tape") and m.episodic_tape is not None:
            tape0_raw = m.episodic_tape.write_tape0(h_pre_echo)
            tape0_packed = m.episodic_tape.pack_tape(tape0_raw[0], tape0_raw[1])

        # 3. Pass 0 (L6..L17) — always live even under selective_jfb!
        phase_0 = m.clock_phases[0]
        z_raw0, bs_0 = self._run_core_pass(
            0, h_pre_echo, bs_pre, x0, pos, e_bank, tape0_packed, None, None, record_router=record_router
        )
        if m.is_active("ode_gate") and m.ode_gate is not None:
            z_1 = m.ode_gate(h_pre_echo, z_raw0, phase_0)
        else:
            z_1 = z_raw0
        settle_0 = (z_1.float() - h_pre_echo.float()).pow(2).mean(dim=-1).clamp_min(1e-12).sqrt()

        # 4. Write & FREEZE Tape_1 right after Pass 0 (0.00e0 future-token skew for k>=1 exits!)
        tape1_raw: tuple[torch.Tensor, torch.Tensor] | None = None
        tape1_packed: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if m.is_active("episodic_tape") and m.episodic_tape is not None and tape0_raw is not None:
            if tape_override is not None:
                tape1_raw = tape_override
            else:
                tape1_raw = m.episodic_tape.write_tape1(tape0_raw[0], tape0_raw[1], z_1)
            tape1_packed = m.episodic_tape.pack_tape(tape1_raw[0], tape1_raw[1])

        z_list: list[torch.Tensor] = [z_1]
        bs_list: list[torch.Tensor] = [bs_0]
        settle_list: list[torch.Tensor] = [settle_0]

        z_prev = z_1
        bs_prev = bs_0

        # 5. Passes k = 1 .. k_passes - 1
        for p_idx in range(1, k_passes):
            phase_k = m.clock_phases[min(p_idx, m.graft_cfg.max_passes - 1)]
            prev_bs = bs_prev[..., num_pre_blocks + 1 :, :]
            if selective_jfb and torch.is_grad_enabled():
                # Strict BF16/BF16 Anchored Selective Core Backprop:
                # Skip heavy L6..L17 backward on k>=1, while keeping EXACT forward values and carrying
                # a live JFB phantom gradient (z_1 -> z_k) + live Frozen-Tape MemAssim bridge!
                with torch.no_grad():
                    z_raw_k_ng, bs_k_ng = self._run_core_pass(
                        p_idx,
                        h_pre_echo.detach(),
                        bs_pre.detach(),
                        x0.detach(),
                        pos,
                        e_bank.detach() if e_bank is not None else None,
                        (tape1_packed[0].detach(), tape1_packed[1].detach(), tape1_packed[2])
                        if tape1_packed is not None
                        else None,
                        prev_bs.detach(),
                        z_prev.detach(),
                        record_router=record_router,
                    )
                z_raw_k_det = z_raw_k_ng.detach()
                bs_k = bs_k_ng.detach()
                # Live phantom bridge (EXACT 0.0000 forward change!)
                z_bridge = z_prev.detach() + (z_1 - z_1.detach())
                if (
                    m.is_active("episodic_tape")
                    and tape1_packed is not None
                    and m.mem_assim_entry is not None
                ):
                    mem_live = m.mem_assim_entry(z_prev.detach(), tape1_packed[0], tape1_packed[1], tape1_packed[2], phase_k)
                    z_bridge = z_bridge + (mem_live - mem_live.detach())
                if m.is_active("ode_gate") and m.ode_gate is not None:
                    z_k = m.ode_gate(z_bridge, z_raw_k_det, phase_k)
                else:
                    z_k = z_raw_k_det + (z_bridge - z_bridge.detach())
                settle_k = (z_k.float() - z_prev.detach().float()).pow(2).mean(dim=-1).clamp_min(1e-12).sqrt()
            else:
                z_raw_k, bs_k = self._run_core_pass(
                    p_idx, h_pre_echo, bs_pre, x0, pos, e_bank, tape1_packed, prev_bs, z_prev, record_router=record_router
                )
                if m.is_active("ode_gate") and m.ode_gate is not None:
                    z_k = m.ode_gate(z_prev, z_raw_k, phase_k)
                else:
                    z_k = z_raw_k
                settle_k = (z_k.float() - z_prev.float()).pow(2).mean(dim=-1).clamp_min(1e-12).sqrt()

            z_list.append(z_k)
            bs_list.append(bs_k)
            settle_list.append(settle_k)
            z_prev = z_k
            bs_prev = bs_k

        # Compute halting survival / exit probabilities across k = 0 .. k_passes - 1
        probs_list: list[torch.Tensor] = []
        hazards_list: list[torch.Tensor] = []
        use_halt = m.is_active("quartz_halt") and m.halt_head is not None and k_passes >= 2
        if use_halt:
            surv = torch.ones((bsz, seq_len), device=input_ids.device, dtype=torch.float32)
            for p_idx in range(k_passes - 1):
                phase_k = m.clock_phases[min(p_idx, m.graft_cfg.max_passes - 1)]
                h_k, _logit_k = m.halt_head.hazard(z_list[p_idx], phase_k, settle_list[p_idx])  # type: ignore[union-attr]
                hazards_list.append(h_k)
                probs_list.append(surv * h_k)
                surv = surv * (1.0 - h_k)
            probs_list.append(surv)
            halt_probs = torch.stack(probs_list, dim=-1)  # [B, T, K]
            hazards = torch.stack(hazards_list, dim=-1)  # [B, T, K-1]
        else:
            halt_probs = torch.zeros((bsz, seq_len, k_passes), device=input_ids.device, dtype=torch.float32)
            halt_probs[..., -1] = 1.0
            hazards = torch.zeros((bsz, seq_len, max(0, k_passes - 1)), device=input_ids.device, dtype=torch.float32)

        return {
            "z_list": z_list,
            "bs_list": bs_list,
            "settle_list": settle_list,
            "halt_probs": halt_probs,
            "hazards": hazards,
            "pos": pos,
            "e_bank": e_bank,
            "tape0_raw": tape0_raw,
            "tape1_raw": tape1_raw,
            "use_halt": use_halt,
        }

    def _chunked_ce_tok(
        self,
        h_coda: torch.Tensor,
        tgt: torch.Tensor,
        *,
        slice_t: int = 512,
        token_weights: torch.Tensor | None = None,
        do_backward: bool = False,
        bwd_scale: float = 1.0,
    ) -> torch.Tensor:
        """Compute exact per-token NLL `[B, T-1]` via BF16 `fused_softcap_lse_gather_triton` (chunked!).

        When `do_backward=True`, propagates `(nll_tok * token_weights).mean() * bwd_scale` cleanly back
        into `h_coda` and `lm_head.weight` without ever materializing full `[B, T, 200K]` logits!
        """
        from model1.kernels.triton import fused_softcap_lse_gather_triton

        h_s = h_coda[:, :-1, :]  # [B, T-1, D]
        _b, t_len, _ = h_s.shape
        lm_w = self.base.lm_head.weight
        # Zero-pad 200058 -> 200064 once (2.25x faster Hopper WGMMA BF16 GEMM, 0.000000 loss diff!)
        lm_w_pad = F.pad(lm_w, (0, 0, 0, self.lm_pad)) if self.lm_pad > 0 else lm_w
        tok_total = float(tgt.numel())

        nll_chunks: list[torch.Tensor] = []
        d_h_s = torch.empty_like(h_s) if do_backward else None

        for c0 in range(0, t_len, slice_t):
            c1 = min(t_len, c0 + slice_t)
            h_c = h_s[:, c0:c1, :].detach().requires_grad_(True) if do_backward else h_s[:, c0:c1, :]
            logits = F.linear(h_c, lm_w_pad)
            lz, zy = fused_softcap_lse_gather_triton(logits, tgt[:, c0:c1], softcap=self.softcap, n_valid_vocab=self.n_valid_vocab)
            nll_c = (lz - zy).float()
            if do_backward:
                if token_weights is not None:
                    w_c = token_weights[:, c0:c1].detach().float()
                    loss_c = (nll_c * w_c).sum() * (bwd_scale / tok_total)
                else:
                    loss_c = nll_c.sum() * (bwd_scale / tok_total)
                loss_c.backward()
                assert d_h_s is not None and h_c.grad is not None
                d_h_s[:, c0:c1, :] = h_c.grad
            nll_chunks.append(nll_c.detach())
            del logits, lz, zy

        if do_backward:
            assert d_h_s is not None
            h_s.backward(d_h_s)
        return torch.cat(nll_chunks, dim=1)  # [B, T-1] detached FP32

    def compute_loss_step(
        self,
        input_ids: torch.Tensor,
        *,
        k_passes: int = 3,
        beta_tick: float = 0.0,
        anytime_aux_weight: float = 0.0,
        slice_t: int = 512,
        grad_accum: int = 1,
        do_backward: bool = False,
        selective_jfb: bool = False,
        coda_probe_no_grad_on_sel: bool = True,
        return_per_token: bool = False,
        timing_events: bool = False,
    ) -> dict[str, Any]:
        """Execute one microbatch forward (+ optional backward) with exact Expected-Pop objective."""
        tgt = input_ids[:, 1:]  # [B, T-1]
        bwd_scale = 1.0 / float(grad_accum)

        ev_f0 = ev_f1 = ev_b0 = ev_b1 = None
        if timing_events and self.device.type == "cuda":
            ev_f0 = torch.cuda.Event(enable_timing=True)
            ev_f1 = torch.cuda.Event(enable_timing=True)
            ev_b0 = torch.cuda.Event(enable_timing=True)
            ev_b1 = torch.cuda.Event(enable_timing=True)
            ev_f0.record()

        tr = self.forward_trunk_passes(
            input_ids,
            k_passes=k_passes,
            record_router=do_backward,
            selective_jfb=selective_jfb,
        )
        z_list = tr["z_list"]
        bs_list = tr["bs_list"]
        halt_probs = tr["halt_probs"]  # [B, T, K]
        hazards = tr["hazards"]  # [B, T, K-1]
        pos = tr["pos"]
        e_bank = tr["e_bank"]
        use_halt = bool(tr["use_halt"])

        # Shift halting probs to align with prediction targets (position t predicts x_{t+1})
        p_s = halt_probs[:, :-1, :]  # [B, T-1, K]
        h_s_prob = hazards[:, :-1, :]  # [B, T-1, K-1]

        ce_per_pass_det: list[torch.Tensor] = []
        if not use_halt:
            # Control / single-exit mode: run Coda ONLY on final pass k_passes - 1!
            h_coda = self._run_coda(z_list[-1], bs_list[-1], pos, e_bank, record_router=do_backward)
            if ev_f1 is not None:
                ev_f1.record()
            if ev_b0 is not None:
                ev_b0.record()
            ce_final = self._chunked_ce_tok(
                h_coda, tgt, slice_t=slice_t, do_backward=do_backward, bwd_scale=bwd_scale
            )
            if ev_b1 is not None:
                ev_b1.record()
            exp_nll_tok = ce_final
            exp_ticks_tok = torch.full_like(ce_final, float(k_passes))
            ce_per_pass_det = [ce_final] * k_passes
        else:
            # Expected-Pop mode: run Coda on ALL exit passes k=0..k_passes-1 (no multi-[B,T,V] logits!)
            if do_backward:
                # Backward cleanly per exit pass so Coda activation memory is NEVER multiplied by K!
                # Step A: first collect detached CE_k and Coda hidden states for k=0..K-1?
                # Wait: in sequential per-k Coda backward, retain_graph=True on trunk is needed until last k!
                h_codas: list[torch.Tensor] = []
                for k in range(k_passes):
                    probe_ng = selective_jfb and coda_probe_no_grad_on_sel and (k < k_passes - 1)
                    if probe_ng:
                        with torch.no_grad():
                            hc = self._run_coda(z_list[k], bs_list[k], pos, e_bank, record_router=False)
                        h_codas.append(hc.detach())
                    else:
                        hc = self._run_coda(z_list[k], bs_list[k], pos, e_bank, record_router=(k == k_passes - 1))
                        h_codas.append(hc)
                if ev_f1 is not None:
                    ev_f1.record()
                if ev_b0 is not None:
                    ev_b0.record()

                # Compute chunked CE & backprop into each h_coda_k (saving detached CE_k for exact halt loss!)
                # Wait: if we call `h_s.backward()` on each `h_coda_k` one by one, PyTorch would run trunk backward
                # K times unless we accumulate grads on `h_coda_k` and run ONE single `torch.autograd.backward`!
                live_hc_s: list[torch.Tensor] = []
                live_dh_s: list[torch.Tensor] = []
                from model1.kernels.triton import fused_softcap_lse_gather_triton

                lm_w = self.base.lm_head.weight
                # Zero-pad 200058 -> 200064 once per step (2.25x faster Hopper WGMMA BF16 GEMM, 0.000000 diff!)
                lm_w_pad = F.pad(lm_w, (0, 0, 0, self.lm_pad)) if self.lm_pad > 0 else lm_w
                tok_tot = float(tgt.numel())
                for k in range(k_passes):
                    hc = h_codas[k]
                    probe_ng = selective_jfb and coda_probe_no_grad_on_sel and (k < k_passes - 1)
                    aux_w = anytime_aux_weight if (k < k_passes - 1 and not probe_ng) else 0.0
                    w_k = p_s[:, :, k].detach() + aux_w  # [B, T-1]
                    h_sh = hc[:, :-1, :]
                    d_h_sh = torch.empty_like(h_sh) if not probe_ng else None
                    ce_chunks: list[torch.Tensor] = []
                    for c0 in range(0, h_sh.shape[1], slice_t):
                        c1 = min(h_sh.shape[1], c0 + slice_t)
                        if probe_ng:
                            with torch.no_grad():
                                logits = F.linear(h_sh[:, c0:c1, :], lm_w_pad)
                                lz, zy = fused_softcap_lse_gather_triton(
                                    logits, tgt[:, c0:c1], softcap=self.softcap, n_valid_vocab=self.n_valid_vocab
                                )
                                ce_chunks.append((lz - zy).float().detach())
                                del logits, lz, zy
                        else:
                            h_c = h_sh[:, c0:c1, :].detach().requires_grad_(True)
                            logits = F.linear(h_c, lm_w_pad)
                            lz, zy = fused_softcap_lse_gather_triton(
                                logits, tgt[:, c0:c1], softcap=self.softcap, n_valid_vocab=self.n_valid_vocab
                            )
                            nll_c = (lz - zy).float()
                            loss_c = (nll_c * w_k[:, c0:c1]).sum() * (bwd_scale / tok_tot)
                            loss_c.backward()
                            assert d_h_sh is not None and h_c.grad is not None
                            d_h_sh[:, c0:c1, :] = h_c.grad
                            ce_chunks.append(nll_c.detach())
                            del logits, lz, zy
                    ce_per_pass_det.append(torch.cat(ce_chunks, dim=1))
                    if not probe_ng and d_h_s_ok(d_h_sh):
                        live_hc_s.append(h_sh)
                        live_dh_s.append(d_h_sh)  # type: ignore[arg-type]

                # Exact Expected-Pop halting-head loss term (routes gradient into p_k, settle_k, z_k, and halt_head!)
                ce_stack = torch.stack(ce_per_pass_det, dim=-1)  # [B, T-1, K] detached
                pass_nums = torch.arange(1, k_passes + 1, device=tgt.device, dtype=torch.float32).view(1, 1, k_passes)
                exp_nll_tok = (p_s * ce_stack).sum(dim=-1)
                exp_ticks_tok = (p_s * pass_nums).sum(dim=-1)
                loss_halt_scalar = (exp_nll_tok + beta_tick * exp_ticks_tok).mean() * bwd_scale

                # Single unified backward through Coda(s) + Halt Head + Trunk!
                roots: list[torch.Tensor] = [loss_halt_scalar, *live_hc_s]
                grads: list[torch.Tensor] = [torch.ones_like(loss_halt_scalar), *live_dh_s]
                torch.autograd.backward(roots, grads)
                if ev_b1 is not None:
                    ev_b1.record()
            else:
                with torch.no_grad():
                    for k in range(k_passes):
                        hc = self._run_coda(z_list[k], bs_list[k], pos, e_bank, record_router=False)
                        ce_per_pass_det.append(self._chunked_ce_tok(hc, tgt, slice_t=slice_t, do_backward=False))
                if ev_f1 is not None:
                    ev_f1.record()
                ce_stack = torch.stack(ce_per_pass_det, dim=-1)
                pass_nums = torch.arange(1, k_passes + 1, device=tgt.device, dtype=torch.float32).view(1, 1, k_passes)
                exp_nll_tok = (p_s * ce_stack).sum(dim=-1)
                exp_ticks_tok = (p_s * pass_nums).sum(dim=-1)

        out: dict[str, Any] = {
            "nll": exp_nll_tok.detach().mean(),
            "exp_ticks": exp_ticks_tok.detach().mean(),
            "ce_by_pass": [c.detach().mean() for c in ce_per_pass_det],
            "mean_halt_probs": p_s.detach().mean(dim=(0, 1)),
            "mean_hazards": h_s_prob.detach().mean(dim=(0, 1)) if h_s_prob.numel() > 0 else torch.zeros(0, device=tgt.device),
        }
        if timing_events and ev_f0 is not None and ev_f1 is not None:
            torch.cuda.synchronize()
            out["fwd_ms"] = float(ev_f0.elapsed_time(ev_f1))
            if do_backward and ev_b0 is not None and ev_b1 is not None:
                out["bwd_ms"] = float(ev_b0.elapsed_time(ev_b1))
            else:
                out["bwd_ms"] = 0.0
        if return_per_token:
            # Discrete exit choice: first k with hazard >= 0.5, else K_max - 1
            if use_halt and k_passes >= 2:
                exit_k = torch.full((tgt.shape[0], tgt.shape[1]), k_passes - 1, device=tgt.device, dtype=torch.long)
                for k in range(k_passes - 2, -1, -1):
                    exit_k = torch.where(h_s_prob[:, :, k] >= 0.5, torch.full_like(exit_k, k), exit_k)
            else:
                exit_k = torch.full((tgt.shape[0], tgt.shape[1]), k_passes - 1, device=tgt.device, dtype=torch.long)
            ce_stack_ret = torch.stack(ce_per_pass_det, dim=-1)  # [B, T-1, K]
            disc_nll_tok = ce_stack_ret.gather(-1, exit_k.unsqueeze(-1)).squeeze(-1)
            oracle_nll_tok = ce_stack_ret.min(dim=-1).values
            out["ce_stack_tok"] = ce_stack_ret.detach()
            out["exit_k_tok"] = exit_k.detach()
            out["disc_nll_tok"] = disc_nll_tok.detach()
            out["exp_nll_tok"] = exp_nll_tok.detach()
            out["exp_ticks_tok"] = exp_ticks_tok.detach()
            out["oracle_nll_tok"] = oracle_nll_tok.detach()
        return out

    @_no_grad()
    def update_router_biases(self) -> dict[str, float]:
        tot = self.router_counts.sum(dim=-1, keepdim=True)
        valid = tot.squeeze(-1) > 0
        shares = self.router_counts / tot.clamp(min=1.0)
        target = 1.0 / self.n_experts
        if self.router_bias_gamma > 0.0:
            deltas = torch.sign(target - shares).to(torch.float32) * self.router_bias_gamma * valid.unsqueeze(-1).float()
            for li in range(self.n_layers):
                self.base.model.layers[li].mlp.gate.e_score_correction_bias.add_(deltas[li])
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
        nv = max(1.0, float(stats[0]))
        return {
            "active_exp_mean": round(float(stats[1]) / nv, 2),
            "min_exp_share": round(float(stats[2]) if stats[0] > 0 else 0.0, 4),
            "max_exp_share": round(float(stats[3]) if stats[0] > 0 else 0.0, 4),
        }


def d_h_s_ok(t: torch.Tensor | None) -> bool:
    return t is not None


# =============================================================================
# 6. Exact FLOPs/Token Calculator (Base + Quartz Graft + Anytime Exits)
# =============================================================================


def compute_quartz_flops_per_token(
    cfg: Any,
    gcfg: QuartzGraftConfig,
    seq_len: int,
    *,
    n_passes: int = 3,
    include_coda_probes: bool = False,
    training_mode: bool = True,
) -> float:
    """Exact active FLOPs/token for Inkling-2-3.64B + Project Quartz Graft.

    When `training_mode=True`, returns forward+backward (`6N_active + 6*L_eff*H*Dh*T`).
    When `training_mode=False`, returns inference forward-only (`2N_active + 2*L_eff*H*Dh*T`).
    """
    d_model = int(cfg.hidden_size)
    n_layers = int(cfg.num_hidden_layers)
    core_s = int(cfg.loop_layer_index_start)
    core_e = int(cfg.loop_layer_index_end)
    n_core = core_e - core_s
    n_pre = core_s
    n_coda = n_layers - core_e
    n_eff = n_pre + n_passes * n_core + n_coda

    n_heads = int(cfg.num_attention_heads)
    n_kv = int(cfg.num_key_value_heads)
    head_dim = int(cfg.head_dim)
    top_k = int(cfg.num_experts_per_tok)
    moe_inter = int(cfg.moe_intermediate_size)
    vocab = int(cfg.unpadded_vocab_size)

    attn_p = d_model * (n_heads * head_dim * 3 + n_kv * head_dim * 2)
    moe_p = top_k * 3 * d_model * moe_inter
    per_layer_p = attn_p + moe_p
    msg_gate_p = 4 * (2 * d_model * int(cfg.loop_gate_rank) + 2 * int(cfg.loop_gate_rank) * d_model)
    msg_layers = max(0, n_passes - 1) * n_core
    lm_head_p = d_model * vocab

    # Extra Coda + LMHead probes during Expected-Pop training (k=1..K-1)
    n_extra_coda = (n_passes - 1) if (include_coda_probes and gcfg.enable_quartz_halt and n_passes >= 2) else 0
    extra_coda_p = n_extra_coda * (n_coda * per_layer_p + lm_head_p)

    # Quartz graft active params per token
    graft_p = 0
    if gcfg.enable_crystal_film:
        graft_p += n_passes * (3 * gcfg.d_phase * 2 * d_model + gcfg.d_phase * n_core * int(cfg.n_routed_experts))
    if gcfg.enable_echo_binder:
        graft_p += d_model * gcfg.d_echo + gcfg.d_echo * gcfg.d_echo + gcfg.d_echo * d_model
    if gcfg.enable_episodic_tape:
        # Tape_0 (once) + Tape_1 (once) + 2 MemAssim sites per core pass
        graft_p += 4 * d_model * gcfg.d_tape
        graft_p += n_passes * 2 * (3 * d_model * gcfg.d_tape + gcfg.d_phase * gcfg.d_tape)
    if gcfg.enable_engram_pre:
        # 1 prelude + n_passes core + (1 + n_extra_coda) coda readouts
        n_readouts = 1 + n_passes + (1 + n_extra_coda)
        graft_p += n_readouts * (gcfg.d_eng * 2 * gcfg.d_eng_read + 2 * d_model * gcfg.d_eng_read)
        graft_p += n_passes * gcfg.d_phase * gcfg.d_eng_read
    if gcfg.enable_ode_gate:
        graft_p += n_passes * (d_model * gcfg.ode_rank + gcfg.d_phase * gcfg.ode_rank + gcfg.ode_rank * d_model)
    if gcfg.enable_quartz_halt and n_passes >= 2:
        graft_p += (n_passes - 1) * (d_model + gcfg.d_phase)

    active_p = n_eff * per_layer_p + msg_layers * msg_gate_p + lm_head_p + extra_coda_p + graft_p

    # Attention score FLOPs (causal base + tape window+landmarks)
    base_attn_eff = n_eff + n_extra_coda * n_coda
    attn_score_unit = 2.0 * base_attn_eff * n_heads * head_dim * float(seq_len)  # fwd causal = 2*H*D*T
    tape_eff_k = float(gcfg.tape_window + seq_len // max(1, gcfg.tape_landmark_stride))
    tape_attn_unit = (4.0 * n_passes * 2 * gcfg.d_tape * tape_eff_k) if gcfg.enable_episodic_tape else 0.0

    mult = 3.0 if training_mode else 1.0
    return mult * (2.0 * float(active_p) + attn_score_unit + tape_attn_unit)
