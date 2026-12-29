"""Unified EXP-0130 FullStepConfig, honest dynamic FLOP accounting, and GPU integration.

Stacks cleanly on top of EXP-0128 (experiments/sub1x_backprop/) without editing it:
  - Wall 1 (Forward): native Blackwell NVFP4 via M1 ResRound-SAR, M2 ResRound-SAR+AWR,
    M3 RHT16-NVFP4, and M4 ReLU^2 forward W2 zero-skipping (CSR/CSC/NVFP4-CSR).
  - Wall 2 (Attention Backward): A1 BlockSkip-FlashAttn-Bwd, A2 FP8-FlashAttn-Bwd,
    A3 BlockSkip+FP8 and exact zero-skipping ReLU^2 causal attention.
  - Backward MLP & Precision: reuses EXP-0128 Family K (CSR/CSC BLOCK_W=8, auto routing)
    + Blackwell NVFP4-SR + tied LM_head MXFP8 verbatim.

100% CPU-importable without torch/triton (Phase 1 zero-GPU safe).
"""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import kernels_fullstep as KF

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - CPU dev venv without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

SUB1X_BACKPROP_DIR = Path(__file__).resolve().parent.parent / "sub1x_backprop"


def _round_mult(n: int, m: int, min_val: int | None = None) -> int:
    if min_val is None:
        min_val = m
    return max(min_val, ((n + m - 1) // m) * m)


# ---------------------------------------------------------------------------
# Unified Configuration (Superset of EXP-0128 Sub1xConfig)
# ---------------------------------------------------------------------------

VALID_FWD_PRECISIONS = (
    "inherit",
    "bf16",
    "mxfp8",
    "nvfp4_naive",
    "nvfp4_cached",
    "nvfp4_awr_cached",
    "rht16_cached",
    "resround_sar",
    "resround_sar_awr",
    "rht16_nvfp4",
    "rht16_sar_nvfp4",
)

VALID_ATTN_BWD_MODES = (
    "flash_bf16",
    "flash_fast",
    "swa_sink",
    "swa_sink_64",
    "blockskip",
    "fp8",
    "blockskip_fp8",
    "relu2_attn",
)


@dataclass
class FullStepConfig:
    # Architecture (matches EXP-0128 defaults verbatim)
    vocab_size: int = 4096
    seq_len: int = 512
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    ff_dim: int = 1536
    act: str = "relu2"
    rope_theta: float = 10000.0
    qk_norm: bool = True
    tie_embeddings: bool = True
    loop_passes: int = 1

    # EXP-0128 Precision & Family K Backward
    precision: str = "bf16"
    nvfp4_dx_sr: bool = False
    lm_bwd_mxfp8: bool = False
    attn_dw_slice_p: float = 1.0
    lm_dw_slice_p: float | None = None
    mlp_dw_slice_p: float = 1.0
    dw_slice_bf16: bool = True
    dw_slice_mode: str = "strided"
    relu2_elem_sparse: bool = False
    relu2_elem_kernel: str = "auto"
    relu2_elem_alpha_tok: float = 0.0
    relu2_elem_l0_alpha: float | None = None
    relu2_elem_cutoff: float = 0.025
    relu2_elem_cutoff_l0: float | None = None
    relu2_elem_l0_dense: bool = True
    relu2_elem_block_w: int = 8
    relu2_elem_csr_bufs: int = 1
    relu2_elem_csr_warps: int = 4
    relu2_elem_ns_fallback_p: float = 1.0
    use_zero_z_relu2: bool = True
    use_fused_qkv_rope: bool = True
    use_flash_sdpa: bool = True
    seed: int = 1337
    force_exact_bwd: bool = False

    # EXP-0130 Wall 1: Native Blackwell NVFP4 Forward (M1..M4)
    fwd_precision: str = "inherit"  # one of VALID_FWD_PRECISIONS
    fwd_lm_precision: str = "inherit"  # inherit | bf16 | mxfp8
    sar_target_density: float = 0.01  # 0.5% - 2.0% sparse outlier residual stream
    sar_k_sigma_init: float = 2.8
    sar_mean_center: bool = True
    sar_max_sp_frac: float = 0.04
    awr_n_samples: int = 256
    awr_sweeps: int = 2
    awr_shrink: float = 0.05
    awr_ridge: float = 1e-6
    awr_refresh_every: int = 8  # amortized AWR refresh interval for nvfp4_awr_cached
    awr_cache_mode: str = "gram"  # "gram" (live W_t, exact) | "weight" (stale W_q ablation)
    rht_seed: int = 2026
    relu2_fwd_w2_sparse: bool = False  # M4: ReLU^2 forward W2 zero-skipping on L1+
    relu2_fwd_w2_auto: bool = False  # route CSR nw=1 when nnz <= cutoff else fast NV4/MX8
    relu2_fwd_w2_alpha_tok: float = 0.0  # 0.0 = exact zero-skipping (cos=1.000000!)
    relu2_fwd_w2_nvfp4: bool = False  # packed NVFP4 W2^T read inside CSR
    relu2_fwd_w2_cutoff: float = 0.06  # safe cutoff for L1+ forward exact zeros (3-5% nnz)
    relu2_fwd_w2_nnz_est: float = 0.0  # >0 overrides analytical L1+ nnz estimate

    # EXP-0130 Wall 2: Sub-1x Attention Backward (A1..A3)
    attn_bwd_mode: str = "flash_bf16"  # one of VALID_ATTN_BWD_MODES
    attn_skip_tau: float = 1e-3
    attn_skip_bm: int = 64
    attn_skip_bn: int = 32
    attn_swa_blks: int = 2  # local blocks kept alongside sink kb=0 in swa_sink modes
    attn_skip_force_diag: bool = True
    attn_skip_rate_est: float = 0.0  # analytical fallback before live telemetry updates
    attn_fp8_grad_e5m2: bool = False
    attn_dq_only: bool = False
    relu2_attn_bias: float = 0.0

    def to_sub1x_dict(self) -> dict[str, Any]:
        """Extract exact EXP-0128 Sub1xConfig keyword arguments."""
        sub_keys = (
            "vocab_size", "seq_len", "d_model", "n_layers", "n_heads", "ff_dim", "act",
            "rope_theta", "qk_norm", "tie_embeddings", "loop_passes",
            "precision", "nvfp4_dx_sr", "lm_bwd_mxfp8",
            "attn_dw_slice_p", "lm_dw_slice_p", "mlp_dw_slice_p", "dw_slice_bf16", "dw_slice_mode",
            "relu2_elem_sparse", "relu2_elem_kernel", "relu2_elem_alpha_tok", "relu2_elem_l0_alpha",
            "relu2_elem_cutoff", "relu2_elem_cutoff_l0", "relu2_elem_l0_dense", "relu2_elem_block_w",
            "relu2_elem_csr_bufs", "relu2_elem_csr_warps", "relu2_elem_ns_fallback_p",
            "use_zero_z_relu2", "use_fused_qkv_rope", "use_flash_sdpa", "seed", "force_exact_bwd",
        )
        d = asdict(self)
        return {k: d[k] for k in sub_keys}

    def validate(self) -> None:
        if self.fwd_precision not in VALID_FWD_PRECISIONS:
            raise ValueError(f"Unknown fwd_precision: {self.fwd_precision}")
        if self.attn_bwd_mode not in VALID_ATTN_BWD_MODES:
            raise ValueError(f"Unknown attn_bwd_mode: {self.attn_bwd_mode}")
        if not (0.0 <= self.sar_target_density <= 0.25):
            raise ValueError(f"sar_target_density out of range: {self.sar_target_density}")
        if self.attn_skip_tau < 0.0:
            raise ValueError(f"attn_skip_tau must be >= 0: {self.attn_skip_tau}")
        if self.attn_skip_bm % 16 != 0 or self.attn_skip_bn % 16 != 0:
            raise ValueError("attn_skip_bm and attn_skip_bn must be multiples of 16")
        if self.relu2_fwd_w2_alpha_tok < 0.0:
            raise ValueError("relu2_fwd_w2_alpha_tok must be >= 0")


# ---------------------------------------------------------------------------
# Zero-Sync Step Telemetry & Dynamic FLOP State (CPU & GPU safe)
# ---------------------------------------------------------------------------

class StepContextFullStep:
    """Tracks exact dynamic FLOPs & 1-step-lagged dispatch caches (zero host sync in fwd/bwd)."""

    def __init__(self, device: Any = "cpu", seed: int = 1337, sar_k_sigma_init: float = 2.8):
        self.step: int = 0
        self.opt_step: int = 0
        self.ga_idx: int = 0
        self.ga_num: int = 1
        self.rng_counter: int = 0
        self.exact_mode: bool = False
        self.loss_scale: float | None = 1.0
        self.device = device
        self.seed = seed

        # Dynamic FLOP deltas updated post-sync
        self.mlp_saved_flops: float = 0.0
        self.fwd_w2_saved_flops: float = 0.0
        self.fwd_w2_extra_flops: float = 0.0
        self.attn_saved_flops: float = 0.0
        self.sar_extra_flops: float = 0.0

        # Cumulative diagnostics
        self.total_sar_density_sum: float = 0.0
        self.total_sar_calls: int = 0
        self.total_fwd_w2_nnz_sum: float = 0.0
        self.total_fwd_w2_calls: int = 0
        self.total_fwd_w2_sparse_hits: int = 0
        self.total_attn_skip_sum: float = 0.0
        self.total_attn_calls: int = 0

        # 1-step-lagged zero-sync caches
        self.sar_k_sigma_cache: dict[int, float] = {}
        self.sar_k_sigma_init: float = sar_k_sigma_init
        self.fwd_w2_use_sparse_cache: dict[int, bool] = {}
        self.fwd_w2_last_nnz_cache: dict[int, float] = {}
        self.sar_step_records: list[tuple[int, Any, int, int, int, float]] = []
        self.fwd_w2_step_records: list[tuple[int, Any, int, int, int, bool, float, float, bool]] = []
        self.attn_step_records: list[tuple[int, Any, int, int, int, int, int, float]] = []

        # Back-compat delegate for EXP-0128 Family K StepContext when torch is present
        self.sub_ctx: Any = None
        # Per-step dual NVFP4 weight cache (quantize W ONCE across fwd & bwd!) + AWR H cache
        self.w_nv4_cache: dict[int, tuple[Any, Any, Any]] = {}
        self.awr_h_cache: dict[int, tuple[int, Any]] = {}
        self.awr_w_cache: dict[int, tuple[int, Any, Any, Any]] = {}
        self.w2t_cache: dict[int, Any] = {}
        self.const_one: Any = None
        # Optional component-timing bucket (None during normal training/timing -> zero overhead)
        self.prof_events: list[tuple[str, Any, Any]] | None = None

    def get_const_one(self) -> Any:
        if self.const_one is None and HAS_TORCH:
            self.const_one = torch.ones((1,), device=self.device, dtype=torch.float32)
        return self.const_one

    def get_sar_k_sigma(self, layer_id: int) -> float:
        return self.sar_k_sigma_cache.get(layer_id, self.sar_k_sigma_init)

    def reset_step(self, step: int, exact_mode: bool = False) -> None:
        self.step = step
        self.exact_mode = exact_mode
        self.mlp_saved_flops = 0.0
        self.fwd_w2_saved_flops = 0.0
        self.fwd_w2_extra_flops = 0.0
        self.attn_saved_flops = 0.0
        self.sar_extra_flops = 0.0
        self.sar_step_records.clear()
        self.fwd_w2_step_records.clear()
        self.attn_step_records.clear()
        self.w_nv4_cache.clear()
        self.w2t_cache.clear()
        if self.sub_ctx is not None:
            self.sub_ctx.reset_step(step, exact_mode=exact_mode)

    def finalize_fullstep_stats(self, eta_sar: float = 0.15) -> None:
        """One post-sync read updating dynamic FLOPs & 1-step-lagged caches."""
        if self.sub_ctx is not None:
            self.sub_ctx.finalize_mlp_flops()
            self.mlp_saved_flops += float(self.sub_ctx.mlp_saved_flops)

        for layer_id, cnt_t, m_rows, k_dim, n_out, target_p in self.sar_step_records:
            cnt = float(cnt_t.item()) if HAS_TORCH and hasattr(cnt_t, "item") else float(cnt_t)
            density = cnt / float(max(1, m_rows * k_dim))
            self.total_sar_density_sum += density
            self.total_sar_calls += 1
            # Adjust k_sigma smoothly toward target_p without any sorting
            ks = self.sar_k_sigma_cache.get(layer_id, self.sar_k_sigma_init)
            if density > 0.0 and target_p > 0.0:
                ratio = max(0.25, min(4.0, density / target_p))
                ks = max(1.5, min(8.0, ks * (ratio**eta_sar)))
            self.sar_k_sigma_cache[layer_id] = ks
            self.sar_extra_flops += 2.0 * cnt * float(n_out) + 3.0 * cnt
        self.sar_step_records.clear()

        for layer_id, nnz_t, s_len, f_dim, d_out, used_sp, cutoff_l, alpha_fwd, shares_mask in self.fwd_w2_step_records:
            nnz = float(nnz_t.item()) if HAS_TORCH and hasattr(nnz_t, "item") else float(nnz_t)
            nnz_f = nnz / float(max(1, s_len * f_dim))
            self.total_fwd_w2_nnz_sum += nnz_f
            self.total_fwd_w2_calls += 1
            if used_sp:
                self.total_fwd_w2_sparse_hits += 1
                dense_w2 = 2.0 * s_len * f_dim * d_out
                sparse_w2 = 2.0 * nnz * d_out
                self.fwd_w2_saved_flops += max(0.0, dense_w2 - sparse_w2)
            if not shares_mask:
                self.fwd_w2_extra_flops += (2.0 if alpha_fwd > 0.0 else 1.0) * s_len * f_dim
            self.fwd_w2_last_nnz_cache[layer_id] = nnz_f
            self.fwd_w2_use_sparse_cache[layer_id] = nnz_f <= cutoff_l
        self.fwd_w2_step_records.clear()

        for _layer_id, mask_t, bsz, n_h, t_len, dh, bn, bwd_factor in self.attn_step_records:
            if HAS_TORCH and hasattr(mask_t, "sum"):
                m_i = mask_t.to(torch.int64)
                active = 0
                for bit in range(32):
                    active += int(((m_i >> bit) & 1).sum().item())
            else:
                active = int(mask_t)
            n_qb = mask_t.shape[2] if hasattr(mask_t, "shape") else 1
            n_kb = (t_len + bn - 1) // bn
            bm = (t_len + n_qb - 1) // n_qb
            causal_per_bh = sum(1 for qb in range(n_qb) for kb in range(n_kb) if kb * bn < min(t_len, (qb + 1) * bm))
            total_causal = max(1, bsz * n_h * causal_per_bh)
            skip_rate = max(0.0, min(1.0, 1.0 - float(active) / float(total_causal)))
            self.total_attn_skip_sum += skip_rate
            self.total_attn_calls += 1
            self.attn_saved_flops += bwd_factor * (bsz * t_len) * (n_h * dh) * t_len * skip_rate
        self.attn_step_records.clear()
        self.w_nv4_cache.clear()
        self.w2t_cache.clear()


# ---------------------------------------------------------------------------
# 100% Honest Analytical FLOP Estimator (Zero Double Counting, Matches EXP-0128!)
# ---------------------------------------------------------------------------

def _dense_attn_causal_tiles(t_len: int, bm: int, bn: int) -> int:
    n_qb = (t_len + bm - 1) // bm
    n_kb = (t_len + bn - 1) // bn
    return sum(1 for qb in range(n_qb) for kb in range(n_kb) if kb * bn < min(t_len, (qb + 1) * bm))


def _swa_sink_causal_active_tiles(t_len: int, bm: int, bn: int, swa_blks: int) -> tuple[int, int]:
    """Exact (active, dense) causal tile counts matching _fa_bwd_dq/dkdv_fast_kernel SKIP_MODE=2."""
    n_qb = (t_len + bm - 1) // bm
    dense = 0
    active = 0
    for qb in range(n_qb):
        q_end_pos = min((qb + 1) * bm, t_len)
        kb_end = (q_end_pos + bn - 1) // bn
        q_lo_kb = (qb * bm) // bn
        for kb in range(kb_end):
            dense += 1
            if kb == 0 or kb >= q_lo_kb - swa_blks:
                active += 1
    return active, dense


def estimate_fullstep_flops(
    cfg: FullStepConfig,
    batch_size: int,
    seq_len: int,
    exact_mode: bool = False,
    grad_accum: int = 1,
    dynamic_runtime: bool = False,
) -> dict[str, float]:
    """Exact honest per-microbatch FLOP accounting for EXP-0130.

    Matches EXP-0128 `sub1x_backprop/methods.py:estimate_step_flops()` identically when
    `fwd_precision='inherit'`, `relu2_fwd_w2_sparse=False`, and `attn_bwd_mode='flash_bf16'`.

    When `dynamic_runtime=True`, analytical estimates for dynamic sparsity (`relu2_fwd_w2_sparse`,
    `blockskip`, `blockskip_fp8`, `relu2_attn`, and `sar_extra`) are omitted so callers can add/subtract
    exact measured `StepContextFullStep` deltas with zero double counting!
    """
    cfg.validate()
    s_len = batch_size * seq_len
    d_mod = cfg.d_model
    f_dim = cfg.ff_dim
    v_dim = cfg.vocab_size
    l_eff = cfg.n_layers * cfg.loop_passes
    n_h = cfg.n_heads
    dh = d_mod // n_h

    attn_lin_fwd = 8.0 * s_len * d_mod * d_mod
    mlp_lin_fwd = (4.0 if cfg.act == "relu2" else 6.0) * s_len * d_mod * f_dim
    sdpa_fwd = 2.0 * s_len * d_mod * seq_len
    elem_fwd = 6.0 * s_len * d_mod + (2.0 if cfg.act == "relu2" else 4.0) * s_len * f_dim
    lm_fwd = 2.0 * s_len * d_mod * v_dim + 5.0 * s_len * v_dim

    sdpa_bwd_dense = 5.0 * s_len * d_mod * seq_len
    elem_bwd = 12.0 * s_len * d_mod + (3.0 if cfg.act == "relu2" else 6.0) * s_len * f_dim
    lm_bwd_dense = 4.0 * s_len * d_mod * v_dim + 3.0 * s_len * v_dim

    if exact_mode:
        fwd_total = l_eff * (attn_lin_fwd + mlp_lin_fwd + sdpa_fwd + elem_fwd) + lm_fwd
        bwd_total = l_eff * (2.0 * attn_lin_fwd + 2.0 * mlp_lin_fwd + sdpa_bwd_dense + elem_bwd) + lm_bwd_dense
        return {
            "fwd_flops": fwd_total,
            "bwd_flops": bwd_total,
            "fwd_overhead_flops": 0.0,
            "bwd_overhead_flops": 0.0,
            "overhead_flops": 0.0,
            "total_flops": fwd_total + bwd_total,
            "bwd_to_fwd": bwd_total / fwd_total,
        }

    # Base forward FLOPs (may be reduced honestly by M4 W2 zero-skipping!)
    fwd_w2_savings = 0.0
    fwd_w2_ovh = 0.0
    if cfg.relu2_fwd_w2_sparse and cfg.act == "relu2" and cfg.n_layers > 1 and not dynamic_runtime:
        n_sparse_layers = (cfg.n_layers - 1 if cfg.relu2_elem_l0_dense else cfg.n_layers) * cfg.loop_passes
        nnz_fwd = cfg.relu2_fwd_w2_nnz_est
        if nnz_fwd <= 0.0:
            if d_mod >= 1024:
                nnz_fwd = 0.032 if cfg.relu2_fwd_w2_alpha_tok == 0.0 else (0.014 if cfg.relu2_fwd_w2_alpha_tok <= 0.04 else 0.008)
            elif d_mod >= 768:
                nnz_fwd = 0.041 if cfg.relu2_fwd_w2_alpha_tok == 0.0 else (0.019 if cfg.relu2_fwd_w2_alpha_tok <= 0.04 else 0.012)
            else:
                nnz_fwd = 0.052 if cfg.relu2_fwd_w2_alpha_tok == 0.0 else (0.024 if cfg.relu2_fwd_w2_alpha_tok <= 0.04 else 0.015)
        if (not cfg.relu2_fwd_w2_auto) or (nnz_fwd <= cfg.relu2_fwd_w2_cutoff):
            dense_w2 = 2.0 * s_len * d_mod * f_dim
            sparse_w2 = 2.0 * (nnz_fwd * s_len * f_dim) * d_mod
            fwd_w2_savings = n_sparse_layers * max(0.0, dense_w2 - sparse_w2)
            if cfg.relu2_fwd_w2_nvfp4:
                fwd_w2_ovh += n_sparse_layers * 4.0 * (nnz_fwd * s_len * f_dim) * d_mod
        shares_mask = cfg.relu2_elem_sparse and (cfg.relu2_fwd_w2_alpha_tok == cfg.relu2_elem_alpha_tok)
        if not shares_mask:
            fwd_w2_ovh += n_sparse_layers * (2.0 if cfg.relu2_fwd_w2_alpha_tok > 0.0 else 1.0) * s_len * f_dim

    # Forward precision overhead (M1/M2/M3/V2 cached vs inherit MXFP8/BF16)
    fwd_prec_ovh = 0.0
    fwd_prec_in_bwd_compat = 0.0  # matches EXP-0128 putting forward MXFP8 quant in bwd overhead
    w_bwd_quant_saved = 0.0
    if cfg.fwd_precision == "inherit":
        if cfg.precision in ("mxfp8_all", "mxfp8_smart", "mxfp8_nvfp4_bwd", "mxfp8_nvfp4_sr_bwd", "mx_dx_nv4sr_dw"):
            fwd_prec_in_bwd_compat += l_eff * 3.0 * (s_len * 2 * d_mod + s_len * (d_mod + f_dim) + 4 * d_mod * d_mod + 2 * d_mod * f_dim)
            fwd_prec_in_bwd_compat += 3.0 * (s_len * d_mod + d_mod * v_dim)
    elif cfg.fwd_precision == "mxfp8":
        fwd_prec_ovh += l_eff * 3.0 * (s_len * 2 * d_mod + s_len * (d_mod + f_dim) + 4 * d_mod * d_mod + 2 * d_mod * f_dim)
        fwd_prec_ovh += 3.0 * (s_len * d_mod + d_mod * v_dim)
    elif cfg.fwd_precision in (
        "nvfp4_naive", "nvfp4_cached", "nvfp4_awr_cached", "rht16_cached",
        "resround_sar", "resround_sar_awr", "rht16_nvfp4", "rht16_sar_nvfp4",
    ):
        w2_is_sparse_layers = (
            (cfg.n_layers - 1 if cfg.relu2_elem_l0_dense else cfg.n_layers) * cfg.loop_passes
            if (cfg.relu2_fwd_w2_sparse and cfg.act == "relu2" and not cfg.relu2_fwd_w2_auto)
            else 0
        )
        lin_shapes_always = [(d_mod, 3 * d_mod), (d_mod, d_mod), (d_mod, f_dim)]
        lin_shapes_w2 = [(f_dim, d_mod)]
        n_dense_w2_layers = l_eff - w2_is_sparse_layers

        def _lin_fwd_quant_ovh(k_in: int, n_out: int) -> float:
            q_cost = 5.0 * (s_len * k_in + n_out * k_in)  # NVFP4 1x16 E2M1 quant (X + W)
            if cfg.fwd_precision in ("rht16_nvfp4", "rht16_sar_nvfp4", "rht16_cached"):
                q_cost += 5.0 * (s_len * k_in + n_out * k_in)
            if cfg.fwd_precision in ("resround_sar", "resround_sar_awr", "rht16_sar_nvfp4"):
                q_cost += 4.0 * s_len * k_in
                if not dynamic_runtime:
                    p_sp = cfg.sar_target_density
                    q_cost += 3.0 * p_sp * s_len * k_in + 2.0 * p_sp * s_len * k_in * n_out
            if cfg.fwd_precision == "resround_sar_awr":
                n_s = min(s_len, cfg.awr_n_samples)
                q_cost += 32.0 * n_s * k_in + 48.0 * float(cfg.awr_sweeps) * n_out * k_in
            elif cfg.fwd_precision == "nvfp4_awr_cached":
                inv_ref = 1.0 / float(max(1, cfg.awr_refresh_every))
                n_s = min(s_len, 64)
                # Gram refreshed every awr_refresh_every steps; weight quantized live if mode=="gram"
                q_cost += inv_ref * 32.0 * n_s * k_in
                q_cost += (1.0 if cfg.awr_cache_mode == "gram" else inv_ref) * 48.0 * n_out * k_in
            return q_cost

        for k_in, n_out in lin_shapes_always:
            fwd_prec_ovh += l_eff * _lin_fwd_quant_ovh(k_in, n_out)
        for k_in, n_out in lin_shapes_w2:
            fwd_prec_ovh += n_dense_w2_layers * _lin_fwd_quant_ovh(k_in, n_out)

        # Dual 1-pass W quant in nvfp4_cached eliminates backward HBM read of W (~3 ops/elem saved in bwd)
        if cfg.fwd_precision == "nvfp4_cached" and ("nvfp4" in cfg.precision or "nv4" in cfg.precision):
            w_bwd_quant_saved = l_eff * 3.0 * (4.0 * d_mod * d_mod) + n_dense_w2_layers * 3.0 * (d_mod * f_dim)

        lm_fwd_p = cfg.fwd_lm_precision
        if lm_fwd_p == "inherit":
            lm_fwd_p = "mxfp8" if cfg.lm_bwd_mxfp8 else "bf16"
        if lm_fwd_p == "mxfp8":
            fwd_prec_ovh += 3.0 * (s_len * d_mod + d_mod * v_dim)
    elif cfg.fwd_precision == "bf16":
        pass

    # Wall 2 forward overhead (BlockSkip bitmask recording or ReLU^2 attn savings; 0 for flash_fast/swa_sink!)
    attn_fwd_ovh = 0.0
    attn_fwd_delta = 0.0
    if cfg.attn_bwd_mode in ("blockskip", "blockskip_fp8"):
        n_qb = (seq_len + cfg.attn_skip_bm - 1) // cfg.attn_skip_bm
        n_kb = (seq_len + cfg.attn_skip_bn - 1) // cfg.attn_skip_bn
        attn_fwd_ovh += l_eff * (
            2.0 * batch_size * n_h * seq_len * n_kb
            + 2.0 * batch_size * n_h * n_qb * n_kb
        )
    elif cfg.attn_bwd_mode == "relu2_attn":
        n_qb = (seq_len + cfg.attn_skip_bm - 1) // cfg.attn_skip_bm
        n_kb = (seq_len + cfg.attn_skip_bn - 1) // cfg.attn_skip_bn
        attn_fwd_ovh += l_eff * (2.0 * batch_size * n_h * n_qb * n_kb)
        attn_fwd_delta -= l_eff * 0.5 * batch_size * n_h * seq_len * seq_len

    fwd_eff = max(
        1.0,
        l_eff * (attn_lin_fwd + mlp_lin_fwd + sdpa_fwd + elem_fwd)
        + lm_fwd
        - fwd_w2_savings
        + fwd_w2_ovh
        + fwd_prec_ovh
        + attn_fwd_delta
        + attn_fwd_ovh,
    )

    # Attention backward FLOPs (A1/A2/A3/V2 fast/SWA+Sink)
    skip_r = 0.0 if dynamic_runtime else max(0.0, min(0.99, cfg.attn_skip_rate_est))
    active_f = 1.0 - skip_r
    attn_bwd_ovh = 0.0
    if cfg.attn_bwd_mode == "flash_bf16":
        sdpa_bwd_eff = sdpa_bwd_dense
    elif cfg.attn_bwd_mode == "flash_fast":
        # Exact dense Triton FlashAttn-2 backward + D_i preprocess
        sdpa_bwd_eff = 2.0 * s_len * d_mod + sdpa_bwd_dense
    elif cfg.attn_bwd_mode in ("swa_sink", "swa_sink_64"):
        bn_eff = 64 if cfg.attn_bwd_mode == "swa_sink_64" else 32
        act_t, den_t = _swa_sink_causal_active_tiles(seq_len, 64, bn_eff, cfg.attn_swa_blks)
        sdpa_bwd_eff = 2.0 * s_len * d_mod + sdpa_bwd_dense * (float(act_t) / float(max(1, den_t)))
    elif cfg.attn_bwd_mode == "blockskip":
        sdpa_bwd_eff = 2.0 * s_len * d_mod + sdpa_bwd_dense * active_f
        n_qb = (seq_len + cfg.attn_skip_bm - 1) // cfg.attn_skip_bm
        n_kb = (seq_len + cfg.attn_skip_bn - 1) // cfg.attn_skip_bn
        attn_bwd_ovh += l_eff * 2.0 * batch_size * n_h * n_qb * n_kb
    elif cfg.attn_bwd_mode == "fp8":
        sdpa_bwd_eff = sdpa_bwd_dense
        n_ct = _dense_attn_causal_tiles(seq_len, cfg.attn_skip_bm, cfg.attn_skip_bn)
        tile_elems = 2 * cfg.attn_skip_bm * dh + 2 * cfg.attn_skip_bn * dh + 2 * cfg.attn_skip_bm * cfg.attn_skip_bn
        attn_bwd_ovh += l_eff * 3.0 * (batch_size * n_h * n_ct) * tile_elems
    elif cfg.attn_bwd_mode == "blockskip_fp8":
        sdpa_bwd_eff = 2.0 * s_len * d_mod + sdpa_bwd_dense * active_f
        n_qb = (seq_len + cfg.attn_skip_bm - 1) // cfg.attn_skip_bm
        n_kb = (seq_len + cfg.attn_skip_bn - 1) // cfg.attn_skip_bn
        n_ct = _dense_attn_causal_tiles(seq_len, cfg.attn_skip_bm, cfg.attn_skip_bn)
        tile_elems = 2 * cfg.attn_skip_bm * dh + 2 * cfg.attn_skip_bn * dh + 2 * cfg.attn_skip_bm * cfg.attn_skip_bn
        attn_bwd_ovh += l_eff * (
            2.0 * batch_size * n_h * n_qb * n_kb
            + 3.0 * (batch_size * n_h * n_ct * active_f) * tile_elems
        )
    elif cfg.attn_bwd_mode == "relu2_attn":
        sdpa_bwd_eff = 4.5 * s_len * d_mod * seq_len * active_f
        n_qb = (seq_len + cfg.attn_skip_bm - 1) // cfg.attn_skip_bm
        n_kb = (seq_len + cfg.attn_skip_bn - 1) // cfg.attn_skip_bn
        attn_bwd_ovh += l_eff * 2.0 * batch_size * n_h * n_qb * n_kb
    else:
        raise ValueError(f"Unknown attn_bwd_mode: {cfg.attn_bwd_mode}")

    if cfg.attn_dq_only and cfg.attn_bwd_mode != "flash_bf16":
        # Dropping dK/dV cuts 2 of 5 attention GEMMs (dV=P^TdO, dK=dS^TQ)
        sdpa_bwd_eff *= 0.6

    # Sliced dW factor (matches EXP-0128 Family J verbatim)
    dw_m_attn = 1.0
    if cfg.attn_dw_slice_p < 1.0:
        if cfg.dw_slice_mode == "strided":
            dw_m_attn = 1.0 / float(max(2, round(1.0 / cfg.attn_dw_slice_p)))
        else:
            dw_m_attn = min(s_len, _round_mult(round(s_len * cfg.attn_dw_slice_p), 128, 128)) / float(s_len)
    dw_m_mlp = 1.0
    if cfg.mlp_dw_slice_p < 1.0:
        if cfg.dw_slice_mode == "strided":
            dw_m_mlp = 1.0 / float(max(2, round(1.0 / cfg.mlp_dw_slice_p)))
        else:
            dw_m_mlp = min(s_len, _round_mult(round(s_len * cfg.mlp_dw_slice_p), 128, 128)) / float(s_len)
    p_lm_dw = cfg.attn_dw_slice_p if cfg.lm_dw_slice_p is None else cfg.lm_dw_slice_p
    lm_dw_m = 1.0
    if p_lm_dw < 1.0:
        if cfg.dw_slice_mode == "strided":
            lm_dw_m = 1.0 / float(max(2, round(1.0 / p_lm_dw)))
        else:
            lm_dw_m = min(s_len, _round_mult(round(s_len * p_lm_dw), 128, 128)) / float(s_len)

    attn_bwd_lin = (2.0 * s_len * d_mod * (3 * d_mod) + 2.0 * s_len * d_mod * d_mod) * (1.0 + dw_m_attn)
    mlp_bwd_lin = mlp_lin_fwd * (1.0 + dw_m_mlp)
    lm_bwd_eff = 2.0 * s_len * d_mod * v_dim * (1.0 + lm_dw_m) + 3.0 * s_len * v_dim

    # Backward overhead (matches EXP-0128 verbatim!)
    bwd_ovh = fwd_prec_in_bwd_compat + attn_bwd_ovh
    if dw_m_attn < 1.0:
        bwd_ovh += l_eff * 2.0 * s_len * dw_m_attn * d_mod
    if lm_dw_m < 1.0:
        bwd_ovh += s_len * lm_dw_m * d_mod
    if cfg.precision in (
        "mxfp8_bwd", "mxfp8_all", "mxfp8_smart",
        "nvfp4_bwd", "nvfp4_sr_bwd", "mxfp8_nvfp4_bwd", "mxfp8_nvfp4_sr_bwd",
        "mx_dx_nv4sr_dw", "bf16_mx_dx_nv4sr_dw",
    ):
        q_ops = 3.0 if ("nvfp4" not in cfg.precision and "nv4" not in cfg.precision) else (8.0 if "sr" in cfg.precision else 5.0)
        q_ops_lm = 3.0 if cfg.lm_bwd_mxfp8 else q_ops
        a_dw_q = 0.0 if (cfg.dw_slice_bf16 and dw_m_attn < 1.0) else dw_m_attn
        m_dw_q = 0.0 if (cfg.dw_slice_bf16 and dw_m_mlp < 1.0) else dw_m_mlp
        l_dw_q = 0.0 if (cfg.dw_slice_bf16 and lm_dw_m < 1.0) else lm_dw_m
        bwd_ovh += l_eff * q_ops * (
            (s_len * (3.0 * d_mod + a_dw_q * 4.0 * d_mod) + s_len * (d_mod + a_dw_q * 2.0 * d_mod) + 4 * d_mod * d_mod)
            + (s_len * (d_mod + f_dim) * (1.0 + m_dw_q) + 2 * d_mod * f_dim)
        )
        bwd_ovh += q_ops_lm * (s_len * (v_dim + l_dw_q * (d_mod + v_dim)) + d_mod * v_dim)
        bwd_ovh = max(0.0, bwd_ovh - w_bwd_quant_saved)

    bwd_total = l_eff * (attn_bwd_lin + sdpa_bwd_eff + mlp_bwd_lin + elem_bwd) + lm_bwd_eff + bwd_ovh
    fwd_ovh_total = fwd_w2_ovh + fwd_prec_ovh + attn_fwd_ovh
    _ = grad_accum  # per-microbatch basis, matching EXP-0128
    return {
        "fwd_flops": fwd_eff,
        "bwd_flops": bwd_total,
        "fwd_overhead_flops": fwd_ovh_total,
        "bwd_overhead_flops": bwd_ovh,
        "overhead_flops": fwd_ovh_total + bwd_ovh,
        "total_flops": fwd_eff + bwd_total,
        "bwd_to_fwd": bwd_total / fwd_eff,
    }


# ---------------------------------------------------------------------------
# Phase 2 GPU Autograd & Model Integration (Lazy — Zero Torch Import on CPU!)
# ---------------------------------------------------------------------------

def _load_exp128_modules() -> tuple[Any, Any]:
    if str(SUB1X_BACKPROP_DIR) not in sys.path:
        sys.path.insert(0, str(SUB1X_BACKPROP_DIR))
    import kernels as K128
    import methods as M128

    return K128, M128


def _fullstep_linear_fwd_gpu(
    x_2d: Any,
    w: Any,
    cfg: FullStepConfig,
    sc: StepContextFullStep,
    layer_id: int,
    cache_w_key: int | None = None,
) -> Any:
    """Dispatch Wall 1 forward precision (V2 cached / M1 / M2 / M3 / MXFP8 / BF16) on Blackwell GPU."""
    K128, M128 = _load_exp128_modules()
    fp = cfg.fwd_precision
    if sc.exact_mode or fp == "bf16":
        return F.linear(x_2d, w)
    if fp == "inherit":
        return M128._linear_fwd(x_2d, w, cfg.precision, sc.exact_mode)
    m_rows, k_dim = x_2d.shape
    n_out = w.shape[0]
    aligned = (m_rows % 64 == 0) and (k_dim % 64 == 0) and (n_out % 32 == 0)
    if fp == "mxfp8":
        if m_rows % 32 == 0 and k_dim % 32 == 0 and n_out % 32 == 0:
            xq, xs = K128.quant_mxfp8_row(x_2d)
            wq, ws = K128.quant_mxfp8_row(w)
            return K128.mxfp8_mm(xq, xs, wq, ws, out_dtype=torch.bfloat16)
        return F.linear(x_2d, w)
    if not aligned:
        return F.linear(x_2d, w)
    if fp == "nvfp4_cached":
        gw = K128._compute_nvfp4_gscale(w, "w")
        xq, xs, gx = KF.quant_nvfp4_row_64(x_2d, sc.get_const_one())
        if cache_w_key is not None and (("nvfp4" in cfg.precision) or ("nv4" in cfg.precision)):
            wq, ws, wt_q, wt_s, gw = K128.quant_nvfp4_dual(w, use_sr_t=False, seed=0, gscale=gw)
            sc.w_nv4_cache[cache_w_key] = (wt_q, wt_s, gw)
        else:
            wq, ws, gw = KF.quant_nvfp4_row_64(w, gw)
        return KF.nvfp4_mm_fused(xq, xs, wq, ws, gx, gw, torch.bfloat16)
    if fp == "nvfp4_awr_cached":
        gw = K128._compute_nvfp4_gscale(w, "w")
        xq, xs, gx = KF.quant_nvfp4_row_64(x_2d, sc.get_const_one())
        n_ref = max(1, cfg.awr_refresh_every)
        need_refresh = (n_ref == 1) or (sc.opt_step % n_ref == 0)
        if cfg.awr_cache_mode == "weight":
            cached = sc.awr_w_cache.get(layer_id)
            if cached is None or need_refresh or cached[0] != sc.opt_step // n_ref or cached[1].shape != (n_out, k_dim // 2):
                h_gram = KF.compute_awr_block_gram(x_2d, n_samples=min(m_rows, 64), shrink=0.15, ridge=1e-6)
                wq, ws, gw = KF.quant_nvfp4_awr_row(w, h_gram, gscale=gw, n_sweeps=1)
                sc.awr_w_cache[layer_id] = (sc.opt_step // n_ref, wq, ws, gw)
            else:
                _, wq, ws, gw = cached
        else:
            # Exact live-weight mode: cache only the 16x16 activation Gram H, quantize live W_t every step!
            cached_h = sc.awr_h_cache.get(layer_id)
            if cached_h is None or need_refresh or cached_h[0] != sc.opt_step // n_ref or cached_h[1].shape[0] != (k_dim // 16):
                h_gram = KF.compute_awr_block_gram(x_2d, n_samples=min(m_rows, 64), shrink=0.15, ridge=1e-6)
                sc.awr_h_cache[layer_id] = (sc.opt_step // n_ref, h_gram)
            else:
                _, h_gram = cached_h
            wq, ws, gw = KF.quant_nvfp4_awr_row(w, h_gram, gscale=gw, n_sweeps=1)
        return KF.nvfp4_mm_fused(xq, xs, wq, ws, gx, gw, torch.bfloat16)
    if fp == "rht16_cached":
        gw = K128._compute_nvfp4_gscale(w, "w")
        xq, xs, gx = KF.quant_nvfp4_rht16_row(x_2d, gscale=sc.get_const_one(), seed=cfg.rht_seed)
        wq, ws, gw = KF.quant_nvfp4_rht16_row(w, gscale=gw, seed=cfg.rht_seed)
        return KF.nvfp4_mm_fused(xq, xs, wq, ws, gx, gw, torch.bfloat16)
    if fp == "nvfp4_naive":
        xq, xs, gx = K128.quant_nvfp4_row(x_2d, use_sr=False, seed=0)
        wq, ws, gw = K128.quant_nvfp4_row(w, use_sr=False, seed=0)
        return KF.nvfp4_mm_fused(xq, xs, wq, ws, gx, gw, torch.bfloat16)
    if fp == "resround_sar":
        ks = sc.get_sar_k_sigma(layer_id)
        xq, xs, gx, sp_r, sp_c, sp_v, sp_cnt, max_sp = KF.quant_nvfp4_sar_row(
            x_2d, k_sigma=ks, max_sp_frac=cfg.sar_max_sp_frac, mean_center=cfg.sar_mean_center,
        )
        wq, ws, gw = K128.quant_nvfp4_row(w, use_sr=False, seed=0)
        y = KF.nvfp4_mm_fused(xq, xs, wq, ws, gx, gw, torch.bfloat16)
        KF.apply_sar_sparse_residual(y, w, sp_r, sp_c, sp_v, sp_cnt, max_sp)
        sc.sar_step_records.append((layer_id, sp_cnt, m_rows, k_dim, n_out, cfg.sar_target_density))
        return y
    if fp == "resround_sar_awr":
        ks = sc.get_sar_k_sigma(layer_id)
        xq, xs, gx, sp_r, sp_c, sp_v, sp_cnt, max_sp = KF.quant_nvfp4_sar_row(
            x_2d, k_sigma=ks, max_sp_frac=cfg.sar_max_sp_frac, mean_center=cfg.sar_mean_center,
        )
        h_gram = KF.compute_awr_block_gram(
            x_2d, n_samples=cfg.awr_n_samples, shrink=cfg.awr_shrink, ridge=cfg.awr_ridge,
        )
        wq, ws, gw = KF.quant_nvfp4_awr_row(w, h_gram, n_sweeps=cfg.awr_sweeps)
        y = KF.nvfp4_mm_fused(xq, xs, wq, ws, gx, gw, torch.bfloat16)
        KF.apply_sar_sparse_residual(y, w, sp_r, sp_c, sp_v, sp_cnt, max_sp)
        sc.sar_step_records.append((layer_id, sp_cnt, m_rows, k_dim, n_out, cfg.sar_target_density))
        return y
    if fp in ("rht16_nvfp4", "rht16_sar_nvfp4"):
        xq, xs, gx = KF.quant_nvfp4_rht16_row(x_2d, seed=cfg.rht_seed)
        wq, ws, gw = KF.quant_nvfp4_rht16_row(w, seed=cfg.rht_seed)
        return KF.nvfp4_mm_fused(xq, xs, wq, ws, gx, gw, torch.bfloat16)
    raise ValueError(f"Unsupported fwd_precision: {fp}")


def _fullstep_dx_dw_gpu(
    x_dw: Any,
    w: Any,
    dy_2d: Any,
    c: FullStepConfig,
    sc: StepContextFullStep,
    cache_w_key: int | None,
    spec_a: tuple[str, int, int] | None,
) -> tuple[Any, Any]:
    """Compute (dX, dW) reusing per-step cached dual NVFP4 W^T and 64x64 row quantizer."""
    K128, M128 = _load_exp128_modules()
    cached_wt = sc.w_nv4_cache.pop(cache_w_key, None) if cache_w_key is not None else None
    s_len, k_dim = x_dw.shape
    n_out = w.shape[0]
    can_nv = (
        (not sc.exact_mode)
        and (("nvfp4" in c.precision) or ("nv4" in c.precision))
        and (s_len % 32 == 0 and k_dim % 32 == 0 and n_out % 32 == 0)
    )
    if cached_wt is None or not can_nv:
        if spec_a is not None:
            x_s = M128._apply_dw_slice(x_dw, spec_a)
            return M128._gemm_dx_only_or_pair(
                x_s if spec_a[0] in ("contig", "strided") else x_dw,
                w, dy_2d, c.precision, sc.sub_ctx, spec_a, c.dw_slice_bf16, c.nvfp4_dx_sr,
            )
        return M128._gemm_bwd_pair(x_dw, w, dy_2d, c.precision, sc.sub_ctx, True, True, c.nvfp4_dx_sr)

    wt_q, wt_s, gw = cached_wt
    g_dy = K128._compute_nvfp4_gscale(dy_2d, "dy")
    use_sr_dw = "sr" in c.precision
    if spec_a is None:
        dy_q, dy_s, dyt_q, dyt_s, g_dy = K128.quant_nvfp4_dual(
            dy_2d, use_sr_t=use_sr_dw, seed=sc.sub_ctx.next_seed(), gscale=g_dy,
        )
        dx = KF.nvfp4_mm_fused(dy_q, dy_s, wt_q, wt_s, g_dy, gw, torch.bfloat16)
        xt_q, xt_s, g_x = K128.quant_nvfp4_trans(x_dw, use_sr=False, seed=0, gscale=sc.get_const_one())
        dw = KF.nvfp4_mm_fused(dyt_q, dyt_s, xt_q, xt_s, g_dy, g_x, torch.bfloat16)
        return dx, dw

    dy_q, dy_s_full, g_dy = KF.quant_nvfp4_row_64(dy_2d, gscale=g_dy)
    dx = KF.nvfp4_mm_fused(dy_q, dy_s_full, wt_q, wt_s, g_dy, gw, torch.bfloat16)
    scale = M128._dw_slice_scale(s_len, spec_a)
    dy_sl = M128._apply_dw_slice(dy_2d, spec_a)
    x_sl = M128._apply_dw_slice(x_dw, spec_a) if spec_a[0] in ("contig", "strided") else x_dw
    use_bf16_dw = c.dw_slice_bf16 or (n_out <= k_dim)
    if use_bf16_dw:
        dw = (dy_sl.t() @ x_sl) * scale
    else:
        k_dw = dy_sl.shape[0]
        k_al = (k_dw // 32) * 32
        if k_al > 0 and k_al != k_dw:
            dy_sc = dy_sl[:k_al]
            x_sc = x_sl[:k_al]
            scale = float(s_len) / float(k_al)
        else:
            dy_sc = dy_sl
            x_sc = x_sl
        dyt_q, dyt_s, g_dy = K128.quant_nvfp4_trans(dy_sc, use_sr=use_sr_dw, seed=sc.sub_ctx.next_seed(), gscale=g_dy)
        xt_q, xt_s, g_x = K128.quant_nvfp4_trans(x_sc, use_sr=False, seed=0, gscale=sc.get_const_one())
        dw = KF.nvfp4_mm_fused(dyt_q, dyt_s, xt_q, xt_s, g_dy, g_x, torch.bfloat16) * scale
    return dx, dw


def build_fullstep_model_gpu(cfg: FullStepConfig, device: Any = "cuda") -> Any:
    """Build Phase 2 GPU FullStepTransformer stacking M1..M4 + A1..A3 onto EXP-0128.

    Lazily creates torch.autograd.Function subclasses ONLY when torch is present.
    """
    if not HAS_TORCH:
        raise RuntimeError("build_fullstep_model_gpu requires torch on Phase 2 Blackwell GPU.")
    cfg.validate()
    K128, M128 = _load_exp128_modules()

    class _FullStepAttnFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx_ag, h, wqkv, wo, qn_w, kn_w, cos, sin, c: FullStepConfig, sc: StepContextFullStep, layer_id: int, n_h: int, dh: int):
            bsz, t_len, d_mod = h.shape
            s_len = bsz * t_len
            h_2d = h.reshape(s_len, d_mod).contiguous()
            qkv = _fullstep_linear_fwd_gpu(h_2d, wqkv, c, sc, layer_id * 4, cache_w_key=layer_id * 4).view(bsz, t_len, 3 * d_mod)
            q, k, v = K128.fused_qkv_qknorm_rope_fwd(qkv, qn_w, kn_w, cos, sin, n_h, dh)

            mode = "flash_bf16" if sc.exact_mode else c.attn_bwd_mode
            ev_a0 = ev_a1 = None
            if sc.prof_events is not None:
                ev_a0 = torch.cuda.Event(enable_timing=True)
                ev_a1 = torch.cuda.Event(enable_timing=True)
                ev_a0.record()
            if mode in ("flash_bf16", "flash_fast", "swa_sink", "swa_sink_64"):
                out, lse, cum_sq, cum_sk, max_q, max_k, p_seed, p_off, _ = (
                    torch.ops.aten._scaled_dot_product_flash_attention.default(q, k, v, 0.0, True, False)
                )
                row_mask = col_mask = None
                ctx_ag.flash_meta = (cum_sq, cum_sk, max_q, max_k, p_seed, p_off)
            elif mode == "relu2_attn":
                out, row_mask, col_mask = KF.relu2_causal_attn_fwd(
                    q, k, v, bias=c.relu2_attn_bias, record_mask=True,
                    bm=c.attn_skip_bm, bn=c.attn_skip_bn,
                )
                lse = None
                ctx_ag.flash_meta = None
            else:
                rec = mode in ("blockskip", "blockskip_fp8")
                out, lse, row_mask, col_mask = KF.blockskip_fa_fwd(
                    q, k, v, tau=c.attn_skip_tau, record_mask=rec, force_diag=c.attn_skip_force_diag,
                    bm=c.attn_skip_bm, bn=c.attn_skip_bn,
                )
                ctx_ag.flash_meta = None
            if ev_a0 is not None and ev_a1 is not None:
                ev_a1.record()
                sc.prof_events.append(("attn_fwd", ev_a0, ev_a1))

            out_2d = out.transpose(1, 2).contiguous().view(s_len, d_mod)
            y = _fullstep_linear_fwd_gpu(out_2d, wo, c, sc, layer_id * 4 + 1, cache_w_key=layer_id * 4 + 1)
            if row_mask is not None:
                bwd_fac = 4.5 if mode == "relu2_attn" else 5.0
                sc.attn_step_records.append((layer_id, row_mask, bsz, n_h, t_len, dh, c.attn_skip_bn, bwd_fac))

            ctx_ag.save_for_backward(h_2d, wqkv, wo, qn_w, kn_w, cos, sin, out_2d, out, q, k, v, qkv)
            ctx_ag.lse = lse
            ctx_ag.row_mask = row_mask
            ctx_ag.col_mask = col_mask
            ctx_ag.mode = mode
            ctx_ag.cfg = c
            ctx_ag.sc = sc
            ctx_ag.layer_id = layer_id
            ctx_ag.shapes = (bsz, t_len, d_mod, n_h, dh)
            return y.view(bsz, t_len, d_mod)

        @staticmethod
        def backward(ctx_ag, dy):
            h_2d, wqkv, wo, qn_w, kn_w, cos, sin, out_2d, out, q, k, v, qkv = ctx_ag.saved_tensors
            c: FullStepConfig = ctx_ag.cfg
            sc: StepContextFullStep = ctx_ag.sc
            bsz, t_len, d_mod, n_h, dh = ctx_ag.shapes
            s_len = bsz * t_len
            dy_2d = dy.reshape(s_len, d_mod).contiguous()
            lid = ctx_ag.layer_id

            spec_a = M128._dw_slice_spec(s_len, c.attn_dw_slice_p, sc.opt_step, lid, c.dw_slice_mode) if (not sc.exact_mode and c.attn_dw_slice_p < 1.0) else None
            d_out, d_wo = _fullstep_dx_dw_gpu(out_2d, wo, dy_2d, c, sc, lid * 4 + 1, spec_a)
            d_out_4d = d_out.view(bsz, t_len, n_h, dh).transpose(1, 2).contiguous()

            mode = ctx_ag.mode
            ev_b0 = ev_b1 = None
            if sc.prof_events is not None:
                ev_b0 = torch.cuda.Event(enable_timing=True)
                ev_b1 = torch.cuda.Event(enable_timing=True)
                ev_b0.record()
            if mode == "flash_bf16":
                cum_sq, cum_sk, max_q, max_k, p_seed, p_off = ctx_ag.flash_meta
                dq, dk, dv = torch.ops.aten._scaled_dot_product_flash_attention_backward.default(
                    d_out_4d, q, k, v, out, ctx_ag.lse, cum_sq, cum_sk, max_q, max_k, 0.0, True, p_seed, p_off,
                )
            elif mode in ("flash_fast", "swa_sink", "swa_sink_64"):
                bn_eff = 32 if mode == "swa_sink" else 64
                skip_m = 0 if mode == "flash_fast" else 2
                dq, dk, dv = KF.fa_bwd_fast(
                    q.contiguous(), k.contiguous(), v.contiguous(), out.contiguous(), ctx_ag.lse.contiguous(), d_out_4d,
                    lse_is_natural=True, skip_mode=skip_m, swa_blks=c.attn_swa_blks,
                    use_fp8=False, bm=64, bn=bn_eff, num_warps=4, num_stages=2,
                )
            elif mode == "relu2_attn":
                dq, dk, dv = KF.relu2_causal_attn_bwd(
                    q, k, v, d_out_4d, ctx_ag.row_mask, ctx_ag.col_mask,
                    bias=c.relu2_attn_bias, bm=c.attn_skip_bm, bn=c.attn_skip_bn,
                )
            else:
                dq, dk, dv = KF.sub1x_fa_bwd(
                    q, k, v, out, ctx_ag.lse, d_out_4d,
                    row_mask=ctx_ag.row_mask, col_mask=ctx_ag.col_mask,
                    use_block_skip=mode in ("blockskip", "blockskip_fp8"),
                    use_fp8=mode in ("fp8", "blockskip_fp8"),
                    fp8_grad_e5m2=c.attn_fp8_grad_e5m2,
                    compute_dkdv=not c.attn_dq_only,
                    bm=c.attn_skip_bm, bn=c.attn_skip_bn,
                )
                if dk is None:
                    dk = torch.zeros_like(k)
                if dv is None:
                    dv = torch.zeros_like(v)
            if ev_b0 is not None and ev_b1 is not None:
                ev_b1.record()
                sc.prof_events.append(("attn_bwd", ev_b0, ev_b1))

            dqkv, dqn, dkn = K128.fused_qkv_qknorm_rope_bwd(dq, dk, dv, qkv, qn_w, kn_w, cos, sin, n_h, dh)
            dh_2d, d_wqkv = _fullstep_dx_dw_gpu(h_2d, wqkv, dqkv.reshape(s_len, 3 * d_mod).contiguous(), c, sc, lid * 4, spec_a)
            return dh_2d.view(bsz, t_len, d_mod), d_wqkv, d_wo, dqn, dkn, None, None, None, None, None, None, None

    class _FullStepReLU2MLPFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx_ag, x, w1, w2, c: FullStepConfig, sc: StepContextFullStep, layer_id: int):
            ev_m0 = ev_m1 = None
            if sc.prof_events is not None:
                ev_m0 = torch.cuda.Event(enable_timing=True)
                ev_m1 = torch.cuda.Event(enable_timing=True)
                ev_m0.record()
            orig_shape = x.shape
            x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
            s_len, d_mod = x_2d.shape
            f_dim = w1.shape[0]
            z = _fullstep_linear_fwd_gpu(x_2d, w1, c, sc, layer_id * 4 + 2, cache_w_key=layer_id * 4 + 2)
            is_l0 = (layer_id % 100) == 0
            use_bwd_k = c.relu2_elem_sparse and (not sc.exact_mode) and not (c.relu2_elem_l0_dense and is_l0)
            use_fwd_w2 = c.relu2_fwd_w2_sparse and (not sc.exact_mode) and not (c.relu2_elem_l0_dense and is_l0)
            use_sp_w2_now = use_fwd_w2 and sc.fwd_w2_use_sparse_cache.get(layer_id, False)

            alpha_bwd = c.relu2_elem_l0_alpha if (is_l0 and c.relu2_elem_l0_alpha is not None) else c.relu2_elem_alpha_tok
            if (use_bwd_k or use_fwd_w2) and (s_len % 32 == 0 and f_dim % 32 == 0):
                slot = sc.sub_ctx.get_layer_slot(layer_id)
                shares_mask = use_bwd_k and (c.relu2_fwd_w2_alpha_tok == alpha_bwd)
                alpha_mask = c.relu2_fwd_w2_alpha_tok if (use_fwd_w2 and not use_bwd_k) else alpha_bwd
                h, rm, nnz_t = K128.relu2_fwd_rowmask(z, alpha_tok=alpha_mask, nnz_buf=sc.sub_ctx.layer_nnz_buf, nnz_slot=slot)
                if use_fwd_w2 and not shares_mask and c.relu2_fwd_w2_alpha_tok != alpha_mask:
                    h_fwd, rm_fwd, nnz_fwd_t = K128.relu2_fwd_rowmask(z, alpha_tok=c.relu2_fwd_w2_alpha_tok)
                else:
                    h_fwd, rm_fwd, nnz_fwd_t = h, rm, nnz_t
                if use_sp_w2_now:
                    w2t_c = sc.w2t_cache.get(layer_id)
                    if w2t_c is None:
                        w2t_c = w2.t().contiguous()
                        sc.w2t_cache[layer_id] = w2t_c
                    y = KF.relu2_fwd_w2_csr_cached(h_fwd, w2t_c, rm_fwd)
                else:
                    y = _fullstep_linear_fwd_gpu(h_fwd, w2, c, sc, layer_id * 4 + 3, cache_w_key=layer_id * 4 + 3)
                if use_fwd_w2:
                    sc.fwd_w2_step_records.append((
                        layer_id, nnz_fwd_t, s_len, f_dim, d_mod, use_sp_w2_now,
                        c.relu2_fwd_w2_cutoff, c.relu2_fwd_w2_alpha_tok, shares_mask,
                    ))
                ctx_ag.has_cm = use_bwd_k
                ctx_ag.slot = slot
                ctx_ag.alpha_bwd = alpha_bwd
                ctx_ag.save_for_backward(x_2d, w1, w2, h, rm)
            else:
                h = K128.relu2_fwd(z)
                y = _fullstep_linear_fwd_gpu(h, w2, c, sc, layer_id * 4 + 3, cache_w_key=layer_id * 4 + 3)
                ctx_ag.has_cm = False
                ctx_ag.save_for_backward(x_2d, w1, w2, h)
            ctx_ag.cfg = c
            ctx_ag.sc = sc
            ctx_ag.layer_id = layer_id
            ctx_ag.orig_shape = orig_shape
            if ev_m0 is not None and ev_m1 is not None:
                ev_m1.record()
                sc.prof_events.append(("mlp_fwd", ev_m0, ev_m1))
            return y.view(*orig_shape[:-1], w2.shape[0])

        @staticmethod
        def backward(ctx_ag, dy):
            c: FullStepConfig = ctx_ag.cfg
            sc: StepContextFullStep = ctx_ag.sc
            sub_sc = sc.sub_ctx
            lid = ctx_ag.layer_id
            ev_mb0 = ev_mb1 = None
            if sc.prof_events is not None:
                ev_mb0 = torch.cuda.Event(enable_timing=True)
                ev_mb1 = torch.cuda.Event(enable_timing=True)
                ev_mb0.record()
            if ctx_ag.has_cm:
                x_2d, w1, w2, h, rm = ctx_ag.saved_tensors
            else:
                x_2d, w1, w2, h = ctx_ag.saved_tensors
                rm = None
            dy_2d = dy.reshape(-1, dy.shape[-1]).contiguous()
            s_len, d_mod = x_2d.shape
            f_dim = w1.shape[0]
            if sc.exact_mode:
                dh = dy_2d @ w2
                dw2 = dy_2d.t() @ h
                dz = K128.relu2_bwd_from_h(h, dh)
                out_g = (dz @ w1).view(ctx_ag.orig_shape), dz.t() @ x_2d, dw2, None, None, None
            elif ctx_ag.has_cm and rm is not None and sub_sc.layer_use_sparse_cache.get(lid, False):
                sub_sc.layer_step_records.append(
                    (lid, ctx_ag.slot, s_len, f_dim, d_mod, True, c.relu2_elem_cutoff, ctx_ag.alpha_bwd, 1.0)
                )
                sc.w_nv4_cache.pop(lid * 4 + 2, None)
                sc.w_nv4_cache.pop(lid * 4 + 3, None)
                last_nnz = sub_sc.layer_last_nnz_cache.get(lid, 0.02)
                if last_nnz <= 0.012:
                    dx_w, dw1, dw2 = K128.exact_relu2_csr_mlp_bwd(x_2d, dy_2d, h, w1, w2, rm, n_bufs=c.relu2_elem_csr_bufs, num_warps=c.relu2_elem_csr_warps)
                else:
                    cm_col = K128.transpose_bitmask_row_to_col(rm)
                    dx_w, dw1, dw2 = K128.exact_relu2_csc_mlp_bwd(x_2d, dy_2d, h, w1, w2, cm_col, block_w=c.relu2_elem_block_w)
                out_g = dx_w.view(ctx_ag.orig_shape), dw1, dw2, None, None, None
            else:
                if ctx_ag.has_cm and rm is not None:
                    sub_sc.layer_step_records.append(
                        (lid, ctx_ag.slot, s_len, f_dim, d_mod, False, c.relu2_elem_cutoff, ctx_ag.alpha_bwd, c.relu2_elem_ns_fallback_p)
                    )
                dh, dw2 = _fullstep_dx_dw_gpu(h, w2, dy_2d, c, sc, lid * 4 + 3, None)
                if "nvfp4" in c.precision and s_len % 32 == 0 and f_dim % 32 == 0 and d_mod % 32 == 0:
                    use_sr = "sr" in c.precision
                    dz_q, dz_s, dzt_q, dzt_s, g_dz = K128.relu2_bwd_from_h_nvfp4_dual(h, dh, use_sr_t=use_sr, seed=(sub_sc.next_seed() if use_sr else 0))
                    cached_w1 = sc.w_nv4_cache.pop(lid * 4 + 2, None)
                    if cached_w1 is not None:
                        w1t_q, w1t_s, g_w1 = cached_w1
                    else:
                        w1t_q, w1t_s, g_w1 = K128.quant_nvfp4_trans(w1, use_sr=False, seed=0, gscale=K128._compute_nvfp4_gscale(w1, "w"))
                    dx_w = KF.nvfp4_mm_fused(dz_q, dz_s, w1t_q, w1t_s, g_dz, g_w1, torch.bfloat16)
                    xt_q, xt_s, g_x = K128.quant_nvfp4_trans(x_2d, use_sr=False, seed=0, gscale=sc.get_const_one())
                    dw1 = KF.nvfp4_mm_fused(dzt_q, dzt_s, xt_q, xt_s, g_dz, g_x, torch.bfloat16)
                else:
                    dz = K128.relu2_bwd_from_h(h, dh)
                    dx_w, dw1 = _fullstep_dx_dw_gpu(x_2d, w1, dz, c, sc, lid * 4 + 2, None)
                out_g = dx_w.view(ctx_ag.orig_shape), dw1, dw2, None, None, None
            if ev_mb0 is not None and ev_mb1 is not None:
                ev_mb1.record()
                sc.prof_events.append(("mlp_bwd", ev_mb0, ev_mb1))
            return out_g

    class _FullStepLMHeadCEFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx_ag, h, w_lm, targets, c: FullStepConfig, sc: StepContextFullStep):
            s_len, d_mod = h.shape
            use_mx_fwd = (not sc.exact_mode) and (
                c.fwd_lm_precision == "mxfp8"
                or (c.fwd_lm_precision == "inherit" and (c.lm_bwd_mxfp8 or "mxfp8" in c.precision))
            )
            if use_mx_fwd:
                logits = M128._linear_fwd(h, w_lm, "mxfp8_all", False)
            else:
                logits = F.linear(h, w_lm)
            per_tok_loss, lse, _gnorm = K128.fused_ce_with_gradnorm(logits, targets)
            ctx_ag.save_for_backward(h, w_lm, logits, targets, lse)
            ctx_ag.cfg = c
            ctx_ag.sc = sc
            ctx_ag.s_len = s_len
            ctx_ag.d_mod = d_mod
            return per_tok_loss.mean()

        @staticmethod
        def backward(ctx_ag, dloss):
            h, w_lm, logits, targets, lse = ctx_ag.saved_tensors
            c: FullStepConfig = ctx_ag.cfg
            sc: StepContextFullStep = ctx_ag.sc
            sub_sc = sc.sub_ctx
            s_len = ctx_ag.s_len
            scale = (sub_sc.loss_scale / float(s_len)) if (sub_sc.loss_scale is not None) else (float(dloss.item()) / float(s_len))
            lm_prec = "mxfp8_bwd" if (c.lm_bwd_mxfp8 and ("nvfp4" in c.precision or "nv4" in c.precision)) else c.precision
            dlogits = K128.fused_ce_bwd(logits, targets, lse, scale)
            dh, dw_lm = M128._gemm_bwd_pair(h, w_lm, dlogits, lm_prec, sub_sc, True, True, c.nvfp4_dx_sr)
            return dh, dw_lm, None, None, None

    class FullStepTransformer(nn.Module):
        """Reuses EXP-0128 Sub1xTransformer weights/exact-eval verbatim while stacking M1..M4 + A1..A3."""

        def __init__(self, fcfg: FullStepConfig):
            super().__init__()
            self.fcfg = fcfg
            self.sub_cfg = M128.Sub1xConfig(**fcfg.to_sub1x_dict())
            self.inner = M128.Sub1xTransformer(self.sub_cfg)

        def n_params(self) -> int:
            return self.inner.n_params()

        def forward_exact(self, idx: Any, targets: Any = None) -> Any:
            return self.inner.forward_exact(idx, targets)

        def forward_train(self, idx: Any, targets: Any, sc: StepContextFullStep) -> Any:
            if sc.sub_ctx is None:
                sc.sub_ctx = M128.StepContext(device=idx.device, seed=sc.seed)
                sc.sub_ctx.loss_scale = sc.loss_scale
            bsz, t_len = idx.shape
            s_len = bsz * t_len
            x = self.inner.tok_emb(idx).to(torch.bfloat16)
            cos, sin = self.inner.rope_cos, self.inner.rope_sin
            for p_id in range(self.fcfg.loop_passes):
                for li, blk in enumerate(self.inner.blocks):
                    lid = p_id * self.fcfg.n_layers + li
                    h1 = blk.norm1(x)
                    x = x + _FullStepAttnFn.apply(
                        h1, blk.wqkv.to(h1.dtype), blk.wo.to(h1.dtype),
                        blk.q_norm.weight.to(h1.dtype), blk.k_norm.weight.to(h1.dtype),
                        cos, sin, self.fcfg, sc, lid, blk.n_heads, blk.head_dim,
                    )
                    h2 = blk.norm2(x)
                    x = x + _FullStepReLU2MLPFn.apply(h2, blk.w1.to(h2.dtype), blk.w2.to(h2.dtype), self.fcfg, sc, lid)
            h = self.inner.final_norm(x).reshape(s_len, self.fcfg.d_model)
            w_lm = (self.inner.tok_emb.weight if self.fcfg.tie_embeddings else self.inner.lm_head_w).to(h.dtype)
            if self.fcfg.fwd_precision == "inherit":
                return M128._Sub1xLMHeadCEFn.apply(h, w_lm, targets.reshape(-1), self.sub_cfg, sc.sub_ctx)
            return _FullStepLMHeadCEFn.apply(h, w_lm, targets.reshape(-1), self.fcfg, sc)

    return FullStepTransformer(cfg).to(device=device)


# ---------------------------------------------------------------------------
# Official EXP-0130 Presets (Baselines + EXP-0128 Champions + M1..M4 + A1..A3)
# ---------------------------------------------------------------------------

def make_fullstep_preset(preset: str, d: int = 512, n_layers: int = 8, n_heads: int = 8, ff: int = 1536) -> FullStepConfig:
    base: dict[str, Any] = dict(
        d_model=d, n_layers=n_layers, n_heads=n_heads, ff_dim=ff, act="relu2", seq_len=512,
        use_fused_qkv_rope=True, use_zero_z_relu2=True, dw_slice_bf16=True,
        relu2_elem_sparse=True, relu2_elem_kernel="auto", relu2_elem_block_w=8,
        relu2_elem_l0_dense=True, relu2_elem_cutoff=0.025, relu2_elem_cutoff_l0=0.025,
    )
    if preset == "compiled_bf16":
        base.update(relu2_elem_sparse=False, precision="bf16", fwd_precision="bf16")
    elif preset == "mxfp8all_fused":
        base.update(relu2_elem_sparse=False, precision="mxfp8_all", fwd_precision="inherit")
    elif preset == "k_a010_mxnv4_sr":
        base.update(relu2_elem_alpha_tok=0.10, precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_str050_mxnv4sr_d4":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.035, attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="strided", dw_slice_bf16=False, precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    elif preset == "k_a010_str050_nv4sr_d4":
        base.update(relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.035, attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="strided", dw_slice_bf16=False, precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True)
    # Wall 1 — Native Blackwell NVFP4 Forward on top of EXP-0128 Family K + NVFP4-SR
    elif preset == "fs_nvfp4_naive":
        base.update(relu2_elem_alpha_tok=0.10, precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True, fwd_precision="nvfp4_naive")
    elif preset == "fs_m1_sar10":
        base.update(relu2_elem_alpha_tok=0.10, precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True, fwd_precision="resround_sar", sar_target_density=0.01)
    elif preset == "fs_m2_sar10_awr":
        base.update(relu2_elem_alpha_tok=0.10, precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True, fwd_precision="resround_sar_awr", sar_target_density=0.01)
    elif preset == "fs_m3_rht16":
        base.update(relu2_elem_alpha_tok=0.10, precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True, fwd_precision="rht16_nvfp4")
    elif preset == "fs_m4_w2sp_exact":
        base.update(relu2_elem_alpha_tok=0.10, precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True, relu2_fwd_w2_sparse=True, relu2_fwd_w2_alpha_tok=0.0)
    elif preset == "fs_m4_w2sp_a03":
        base.update(relu2_elem_alpha_tok=0.10, precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True, relu2_fwd_w2_sparse=True, relu2_fwd_w2_alpha_tok=0.03)
    # Phase 2 V2 Blackwell sm_120 Winners (1-pass dual W cache + 64x64 quant + SDPA_FLASH + SWA+Sink + CSR nw=1)
    elif preset == "fs_v2_nv4c":
        base.update(relu2_elem_alpha_tok=0.10, precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True, fwd_precision="nvfp4_cached")
    elif preset == "fs_v2_nv4c_awr8":
        base.update(relu2_elem_alpha_tok=0.10, precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True, fwd_precision="nvfp4_awr_cached", awr_refresh_every=8, awr_cache_mode="gram")
    elif preset == "fs_v2_nv4c_awr8_w":
        base.update(relu2_elem_alpha_tok=0.10, precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True, fwd_precision="nvfp4_awr_cached", awr_refresh_every=8, awr_cache_mode="weight")
    elif preset == "fs_v2_rht16c":
        base.update(relu2_elem_alpha_tok=0.10, precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True, fwd_precision="rht16_cached")
    elif preset == "fs_v2_nv4c_w2a00":
        base.update(relu2_elem_alpha_tok=0.10, precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True, fwd_precision="nvfp4_cached", relu2_fwd_w2_sparse=True, relu2_fwd_w2_auto=True, relu2_fwd_w2_alpha_tok=0.0, relu2_fwd_w2_cutoff=0.018)
    elif preset == "fs_v2_nv4c_w2a03":
        base.update(relu2_elem_alpha_tok=0.10, precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True, fwd_precision="nvfp4_cached", relu2_fwd_w2_sparse=True, relu2_fwd_w2_auto=True, relu2_fwd_w2_alpha_tok=0.03, relu2_fwd_w2_cutoff=0.018)
    elif preset == "fs_v2_nv4c_w2a10":
        # Shares exact EXP-0128 k_a010 h/rm tensor (ZERO extra mask kernel, identical fwd math to k_a010!)
        base.update(relu2_elem_alpha_tok=0.10, precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True, fwd_precision="nvfp4_cached", relu2_fwd_w2_sparse=True, relu2_fwd_w2_auto=True, relu2_fwd_w2_alpha_tok=0.10, relu2_fwd_w2_cutoff=0.020)
    elif preset == "fs_v2_mx8_w2a10":
        base.update(relu2_elem_alpha_tok=0.10, precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True, fwd_precision="inherit", relu2_fwd_w2_sparse=True, relu2_fwd_w2_auto=True, relu2_fwd_w2_alpha_tok=0.10, relu2_fwd_w2_cutoff=0.022)
    elif preset == "fs_v2_nv4c_flfast":
        base.update(relu2_elem_alpha_tok=0.10, precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True, fwd_precision="nvfp4_cached", attn_bwd_mode="flash_fast")
    elif preset == "fs_v2_nv4c_swa64_w2":
        base.update(relu2_elem_alpha_tok=0.10, precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True, fwd_precision="nvfp4_cached", attn_bwd_mode="swa_sink_64", attn_swa_blks=2)
    elif preset == "fs_v2_nv4c_swa64_w1":
        base.update(relu2_elem_alpha_tok=0.10, precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True, fwd_precision="nvfp4_cached", attn_bwd_mode="swa_sink_64", attn_swa_blks=1)
    elif preset == "fs_v2_nv4c_swa32_w2":
        base.update(relu2_elem_alpha_tok=0.10, precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True, fwd_precision="nvfp4_cached", attn_bwd_mode="swa_sink", attn_swa_blks=2)
    elif preset == "fs_v2_mx8_swa32_w2":
        base.update(relu2_elem_alpha_tok=0.10, precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True, fwd_precision="inherit", attn_bwd_mode="swa_sink", attn_swa_blks=2)
    elif preset == "fs_v2_mx8_swa64_w1":
        base.update(relu2_elem_alpha_tok=0.10, precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True, fwd_precision="inherit", attn_bwd_mode="swa_sink_64", attn_swa_blks=1)
    elif preset == "fs_v2_full_nv4c_w2a10_swa32":
        base.update(
            relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.025,
            precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True, fwd_precision="nvfp4_cached",
            relu2_fwd_w2_sparse=True, relu2_fwd_w2_auto=True, relu2_fwd_w2_alpha_tok=0.10, relu2_fwd_w2_cutoff=0.015,
            attn_bwd_mode="swa_sink", attn_swa_blks=2,
        )
    elif preset == "fs_v2_full_nv4c_w2a10_swa64":
        base.update(
            relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.025,
            precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True, fwd_precision="nvfp4_cached",
            relu2_fwd_w2_sparse=True, relu2_fwd_w2_auto=True, relu2_fwd_w2_alpha_tok=0.10, relu2_fwd_w2_cutoff=0.015,
            attn_bwd_mode="swa_sink_64", attn_swa_blks=1,
        )
    elif preset == "fs_v2_full_str050_nv4c_w2a10_swa32":
        base.update(
            relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.035,
            attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="strided", dw_slice_bf16=False,
            precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True, fwd_precision="nvfp4_cached",
            relu2_fwd_w2_sparse=True, relu2_fwd_w2_auto=True, relu2_fwd_w2_alpha_tok=0.10, relu2_fwd_w2_cutoff=0.020,
            attn_bwd_mode="swa_sink", attn_swa_blks=2,
        )
    elif preset == "fs_v2_full_str050_nv4c_w2a10_swa64":
        base.update(
            relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.035,
            attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="strided", dw_slice_bf16=False,
            precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True, fwd_precision="nvfp4_cached",
            relu2_fwd_w2_sparse=True, relu2_fwd_w2_auto=True, relu2_fwd_w2_alpha_tok=0.10, relu2_fwd_w2_cutoff=0.020,
            attn_bwd_mode="swa_sink_64", attn_swa_blks=1,
        )
    elif preset == "fs_v2_full_str050_awr8_w2a10_swa32":
        base.update(
            relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.035,
            attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="strided", dw_slice_bf16=False,
            precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True, fwd_precision="nvfp4_awr_cached",
            awr_refresh_every=8, awr_cache_mode="gram",
            relu2_fwd_w2_sparse=True, relu2_fwd_w2_auto=True, relu2_fwd_w2_alpha_tok=0.10, relu2_fwd_w2_cutoff=0.020,
            attn_bwd_mode="swa_sink", attn_swa_blks=2,
        )
    elif preset == "fs_v2_full_str050_rht16c_w2a10_swa32":
        base.update(
            relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.035,
            attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="strided", dw_slice_bf16=False,
            precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True, fwd_precision="rht16_cached",
            relu2_fwd_w2_sparse=True, relu2_fwd_w2_auto=True, relu2_fwd_w2_alpha_tok=0.10, relu2_fwd_w2_cutoff=0.020,
            attn_bwd_mode="swa_sink", attn_swa_blks=2,
        )
    elif preset == "fs_v2_full_str050_mx8_w2a10_swa32":
        base.update(
            relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.035,
            attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="strided", dw_slice_bf16=False,
            precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True, fwd_precision="inherit",
            relu2_fwd_w2_sparse=True, relu2_fwd_w2_auto=True, relu2_fwd_w2_alpha_tok=0.10, relu2_fwd_w2_cutoff=0.022,
            attn_bwd_mode="swa_sink", attn_swa_blks=2,
        )
    # Wall 2 — Sub-1x Attention Backward (Phase 1 / Ablation presets)
    elif preset == "fs_a1_blkskip_1e3":
        base.update(relu2_elem_alpha_tok=0.10, precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True, attn_bwd_mode="blockskip", attn_skip_tau=1e-3, attn_skip_rate_est=0.55)
    elif preset == "fs_a2_fp8_attn":
        base.update(relu2_elem_alpha_tok=0.10, precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True, attn_bwd_mode="fp8")
    elif preset == "fs_a3_blkskip_fp8":
        base.update(relu2_elem_alpha_tok=0.10, precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True, attn_bwd_mode="blockskip_fp8", attn_skip_tau=1e-3, attn_skip_rate_est=0.55)
    elif preset == "fs_a3_relu2_attn":
        base.update(relu2_elem_alpha_tok=0.10, precision="mxfp8_nvfp4_sr_bwd", lm_bwd_mxfp8=True, attn_bwd_mode="relu2_attn", attn_skip_rate_est=0.60)
    # Combined EXP-0130 Full-Step Flagships (Phase 1)
    elif preset == "fs_full_sar_awr_blkfp8":
        base.update(
            relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.035,
            attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="strided", dw_slice_bf16=False,
            precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True,
            fwd_precision="resround_sar_awr", sar_target_density=0.01,
            relu2_fwd_w2_sparse=True, relu2_fwd_w2_alpha_tok=0.0,
            attn_bwd_mode="blockskip_fp8", attn_skip_tau=1e-3, attn_skip_rate_est=0.55,
        )
    elif preset == "fs_full_rht16_w2_blkfp8":
        base.update(
            relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.035,
            attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="strided", dw_slice_bf16=False,
            precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True,
            fwd_precision="rht16_nvfp4",
            relu2_fwd_w2_sparse=True, relu2_fwd_w2_alpha_tok=0.0,
            attn_bwd_mode="blockskip_fp8", attn_skip_tau=1e-3, attn_skip_rate_est=0.55,
        )
    elif preset == "fs_full_rht16_sar_w2_relu2attn":
        base.update(
            relu2_elem_alpha_tok=0.10, relu2_elem_cutoff=0.035,
            attn_dw_slice_p=0.50, lm_dw_slice_p=1.0, dw_slice_mode="strided", dw_slice_bf16=False,
            precision="nvfp4_sr_bwd", lm_bwd_mxfp8=True,
            fwd_precision="rht16_sar_nvfp4", sar_target_density=0.01,
            relu2_fwd_w2_sparse=True, relu2_fwd_w2_alpha_tok=0.03,
            attn_bwd_mode="relu2_attn", attn_skip_rate_est=0.60,
        )
    else:
        raise ValueError(f"Unknown EXP-0130 preset: {preset}")
    return FullStepConfig(**base)


ALL_PRESETS = (
    "compiled_bf16",
    "mxfp8all_fused",
    "k_a010_mxnv4_sr",
    "k_a010_str050_mxnv4sr_d4",
    "k_a010_str050_nv4sr_d4",
    "fs_nvfp4_naive",
    "fs_m1_sar10",
    "fs_m2_sar10_awr",
    "fs_m3_rht16",
    "fs_m4_w2sp_exact",
    "fs_m4_w2sp_a03",
    "fs_v2_nv4c",
    "fs_v2_nv4c_awr8",
    "fs_v2_nv4c_awr8_w",
    "fs_v2_rht16c",
    "fs_v2_nv4c_w2a00",
    "fs_v2_nv4c_w2a03",
    "fs_v2_nv4c_w2a10",
    "fs_v2_mx8_w2a10",
    "fs_v2_nv4c_flfast",
    "fs_v2_nv4c_swa64_w2",
    "fs_v2_nv4c_swa64_w1",
    "fs_v2_nv4c_swa32_w2",
    "fs_v2_mx8_swa32_w2",
    "fs_v2_mx8_swa64_w1",
    "fs_v2_full_nv4c_w2a10_swa32",
    "fs_v2_full_nv4c_w2a10_swa64",
    "fs_v2_full_str050_nv4c_w2a10_swa32",
    "fs_v2_full_str050_nv4c_w2a10_swa64",
    "fs_v2_full_str050_awr8_w2a10_swa32",
    "fs_v2_full_str050_rht16c_w2a10_swa32",
    "fs_v2_full_str050_mx8_w2a10_swa32",
    "fs_a1_blkskip_1e3",
    "fs_a2_fp8_attn",
    "fs_a3_blkskip_fp8",
    "fs_a3_relu2_attn",
    "fs_full_sar_awr_blkfp8",
    "fs_full_rht16_w2_blkfp8",
    "fs_full_rht16_sar_w2_relu2attn",
)
