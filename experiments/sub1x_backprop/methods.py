"""Sub-1x Backprop mechanisms and steelman Transformer architectures.

Supports:
- Standard Pre-Norm RoPE QK-Norm Transformer (act='relu2' or 'swiglu')
- Matched Looped Transformer (loop_layers x loop_passes)
- Precision modes:
    'bf16'         : Full BF16 fwd + BF16 bwd (standard baseline)
    'mxfp8_all'    : MXFP8 fwd + MXFP8 bwd (stronger Blackwell baseline)
    'mxfp8_bwd'    : BF16 fwd + MXFP8 bwd (Family D)
    'nvfp4_bwd'    : BF16 fwd + NVFP4 (det) bwd (Family D)
    'nvfp4_sr_bwd' : BF16 fwd + NVFP4 (stochastic rounding) bwd (Family D)
- Structural Sub-1x Backprop families (composable!):
    A: backdrop       (cyclic / bernoulli / mlp_only block-skipping in bwd)
    B: toksparse      (Horvitz-Thompson token-sparse bwd using fused CE gradnorm)
    C: neuronsparse   (ReLU^2 active-channel Top-K / HT bwd)
    D: mxfp8_bwd / nvfp4_bwd / nvfp4_sr_bwd (asymmetric Blackwell precision)
    E: subspace       (low-rank projected bwd w/ power-iter or random basis)
    F: staggered_dw   (subsampled / periodic dW + optional local aux head)
    G: phantom_bptt   (truncated k_bwd BPTT for looped Transformers)
    H: phase_schedule (exact warmup / cooldown tail fraction handled by bench.py)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import kernels as K
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class Sub1xConfig:
    # Architecture
    vocab_size: int = 4096
    seq_len: int = 512
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    ff_dim: int = 1536  # 3*D for swiglu/relu2 (or 2048 for 4*D relu2)
    act: str = "relu2"  # "relu2" | "swiglu"
    rope_theta: float = 10000.0
    qk_norm: bool = True
    tie_embeddings: bool = True
    # Looped architecture (Family G)
    loop_passes: int = 1  # >1 repeats the n_layers stack loop_passes times

    # Precision (Family D & strong baseline)
    precision: str = "bf16"  # bf16 | mxfp8_all | mxfp8_bwd | nvfp4_bwd | nvfp4_sr_bwd | mxfp8_nvfp4_bwd | mxfp8_nvfp4_sr_bwd | mx_dx_nv4sr_dw
    nvfp4_dx_sr: bool = False  # usually SR on dW (unbiased), det or SR on dX
    lm_bwd_mxfp8: bool = False  # Nvidia NVFP4 recipe: keep tied LM_head/tok_emb bwd in MXFP8 (+0.39ms!)

    # Family A: BackDrop / Skip-Block Backward
    backdrop_mode: str = "none"  # none | cyclic | bernoulli | cyclic_mlp | cyclic_keep_ends
    backdrop_p: float = 1.0      # fraction of blocks backpropped
    backdrop_scale: str = "1.0"  # "1.0" | "inv_sqrt_p" | "inv_p"
    backdrop_p_attn: float | None = None  # optional separate attn prob

    # Family B: Token-Sparse Backward (Horvitz-Thompson)
    toksparse_mode: str = "none"  # none | topk | ht_priority | ht_mixed | uniform
    toksparse_p: float = 1.0      # fraction of tokens kept in backward (rounded to mult of 128)
    toksparse_scope: str = "head_mlp_wo"  # head_only | head_mlp | head_mlp_wo | head_mlp_wo_qkv | mlp_only_post_head
    toksparse_alpha: float = 0.15  # uniform mix floor for ht_mixed / priority tail
    toksparse_top_frac: float = 0.5  # fraction of K_sel reserved for deterministic top-k in ht_priority
    toksparse_use_weights: bool = True

    # Family C: ReLU^2 Neuron-Sparse Backward
    neuronsparse_mode: str = "none"  # none | topk | topk_bal | topk_ema | topk_cyc | ht_mixed | uniform
    neuronsparse_p: float = 1.0      # fraction of MLP channels kept (rounded to mult of 64)
    neuronsparse_alpha: float = 0.15
    neuronsparse_score: str = "h_l2"  # h_l2 | h_l2_x_w2 | h_l1 | grad_x_h
    neuronsparse_cyc_frac: float = 0.0  # optional round-robin diversity floor inside topk_cyc
    neuronsparse_bal_gamma: float = 4.0  # DeepSeek-V3 style auxiliary-free load-balancing gain
    use_zero_z_relu2: bool = True    # drop z activation, compute dz = 2*sqrt(h)*dh

    # Family C2 (Invention 1): Attention Head-Sparse Backward (energy-ranked Top-K heads!)
    headsparse_mode: str = "none"    # none | topk | topk_bal | topk_ema | topk_grad | topk_grad_bal | topk_cyc1 | topk_x_wo | uniform
    headsparse_p: float = 1.0        # fraction of attention heads kept in backward (k_h = round(H*p))
    headsparse_bal_gamma: float = 4.0  # DeepSeek-V3 style load-balancing gain for heads
    use_fused_qkv_rope: bool = True  # use fused Triton split+qk_norm+rope fwd

    # Family I (Round 7 Breakthrough): Synchronous Split-Batch Backprop (100% unbiased full-capacity!)
    # Partitions heads/neurons/layers across grad_accum microbatches so AdamW updates 100% of ALL weights coherently every step!
    sync_split_mode: str = "none"    # none | head | head_neuron | layer
    sync_split_dw_scale: float = 1.0 # 1.0 (auto=ga_num if 0.0!)

    # Family J (Round 8-9 Breakthrough): Exact-dX + Zero-Copy Slice-dW / Strided-dW / Lazy-dW!
    # Preserves 100% EXACT dX chain rule across ALL 8/8 heads, SDPA, and LM head (zero head starvation/drift!).
    attn_dw_slice_p: float = 1.0     # fraction of tokens for wqkv/wo dW (e.g. 0.125, 0.25)
    lm_dw_slice_p: float | None = None  # optional override for lm_head dW (defaults to attn_dw_slice_p)
    mlp_dw_slice_p: float = 1.0      # optional fraction of tokens for w1/w2 dW
    dw_slice_bf16: bool = True       # keep sliced dW GEMM in BF16 (zero q_trans cost & zero quant noise!)
    dw_slice_mode: str = "contig"    # contig | strided (covers ALL 32 sequences!)
    attn_lazy_dw_k: int = 1          # 1 = every step; 2/3/4 = every K-th step per layer (cos=1.000!)
    lm_lazy_dw_k: int = 1            # 1 = every step; 2/3/4 = every K-th step for lm_head dW
    ns_l0_p: float | None = None     # optional higher neuronsparse_p for dense layer 0 (54% vs 85% zeros!)

    # Family K (Round 10-11 Breakthrough!): Exact / e99 Per-Token Zero-Skipping ReLU^2 CSC/CSR MLP Backward!
    # Explores 94.9% natural ReLU^2 sparsity in L1-L7 (0.5%-2.1% e99!) with ZERO neuron starvation!
    relu2_elem_sparse: bool = False
    relu2_elem_kernel: str = "csc"       # "csc" (col-parallel) | "csr" (row-parallel, 1-pass fwd+mask, 0 dx atomics!)
    relu2_elem_alpha_tok: float = 0.0    # 0.0 = 100% EXACT zero-skipping; >0 = keep h > alpha * row_max
    relu2_elem_l0_alpha: float | None = None  # optional separate alpha_tok for dense L0
    relu2_elem_cutoff: float = 0.028     # auto-fallback to dense MXFP8_dual whenever nnz > cutoff
    relu2_elem_cutoff_l0: float | None = None # optional separate cutoff for L0
    relu2_elem_l0_dense: bool = True     # skip mask packing on dense L0 (54% nnz)
    relu2_elem_block_w: int = 8          # 32-bit word split along S//32 (kills 13k-hit hot-channel tail stragglers!)
    relu2_elem_csr_bufs: int = 1         # replicated dw buffers for CSR atomic contention reduction
    relu2_elem_csr_warps: int = 4
    relu2_elem_ns_fallback_p: float = 1.0  # <1.0 (e.g. 0.25): run NS Top-K instead of dense when nnz > cutoff!

    # Family E: Low-Rank Projected Backward (Subspace-Bwd)
    subspace_mode: str = "none"  # none | rand_orth | power1
    subspace_rank_frac: float = 1.0  # r = max(64, round_64(frac * min(K, N)))
    subspace_rank: int = 0       # if >0 overrides frac
    subspace_update_every: int = 1
    subspace_scope: str = "mlp"  # mlp | all_linear

    # Family F: Staggered dW / Local Aux Head
    stagger_dw_p: float = 1.0     # fraction of steps (or tokens) computing dW
    stagger_dw_mode: str = "none"  # none | token_sub | layer_cyclic | step_sub
    local_aux_every: int = 0      # >0 detaches residual every N layers and adds local loss
    local_aux_dim: int = 128      # bottleneck proj dim for local aux head (0 = direct)
    local_aux_weight: float = 0.5

    # Family G: Looped Phantom / Truncated BPTT
    phantom_k_bwd: int = 0        # >0 keeps autograd only on last k_bwd loop passes (if loop_passes > 1)
    phantom_rand_span: bool = False  # if True picks random contiguous span of k_bwd passes

    # Internal runtime flags
    use_flash_sdpa: bool = True
    use_torch_compile: bool = False
    seed: int = 1337
    # Runtime override to temporarily run exact full backprop (warmup / cooldown tail!)
    force_exact_bwd: bool = False


class StepContext:
    """Shared per-step mutable state (step index, RNG counter, selected tokens, diagnostics)."""
    def __init__(self, device: torch.device, seed: int = 1337):
        self.step: int = 0
        self.rng_counter: int = 0
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed)
        self.sel_idx: torch.Tensor | None = None
        self.sel_weights: torch.Tensor | None = None
        self.sel_k: int = 0
        self.active_total_tokens: int = 0
        self.exact_mode: bool = False
        # Cached subspace bases keyed by layer_id
        self.subspace_bases: dict[Any, torch.Tensor] = {}
        # Auxiliary-free DeepSeek-V3-style load-balancing state (ZERO FLOPs!)
        self.head_freq: dict[int, torch.Tensor] = {}
        self.head_ema_e: dict[int, torch.Tensor] = {}
        self.neur_freq: dict[int, torch.Tensor] = {}
        self.neur_ema_e: dict[int, torch.Tensor] = {}
        self.ga_idx: int = 0
        self.ga_num: int = 1
        self.opt_step: int = 0
        self.device = device
        # Counters for exact dynamic FLOP accounting (updated during fwd/bwd)
        self.actual_flops_fwd: float = 0.0
        self.actual_flops_bwd: float = 0.0
        self.actual_flops_overhead: float = 0.0
        self.mlp_saved_flops: float = 0.0
        self.mlp_nnz_sum: float = 0.0
        self.mlp_nnz_cnt: int = 0
        self.mlp_csc_hits: int = 0
        self.local_losses: list[torch.Tensor] = []
        # Zero-sync Family K GPU accumulator & 1-step-lagged dispatch cache (eliminates 8x .item() stalls!)
        self.loss_scale: float | None = None
        self.layer_nnz_buf: torch.Tensor | None = None
        self.layer_slot_map: dict[int, int] = {}
        self.layer_step_records: list[tuple[int, int, int, int, int, bool, float, float, float]] = []
        self.layer_use_sparse_cache: dict[int, bool] = {}
        self.layer_last_nnz_cache: dict[int, float] = {}
        self.layer_dense_streak: dict[int, int] = {}
        self.layer_skip_pack: dict[int, int] = {}
        self.total_nnz_sum: float = 0.0
        self.total_nnz_cnt: int = 0
        self.total_csc_hits: int = 0
        self.total_csc_calls: int = 0

    def get_layer_slot(self, layer_id: int) -> int:
        if self.layer_nnz_buf is None:
            self.layer_nnz_buf = torch.zeros((64,), device=self.device, dtype=torch.int32)
        slot = self.layer_slot_map.get(layer_id)
        if slot is None:
            slot = len(self.layer_slot_map)
            assert slot < self.layer_nnz_buf.numel(), f"Too many layers ({slot}) for nnz_buf"
            self.layer_slot_map[layer_id] = slot
        return slot

    def finalize_mlp_flops(self) -> None:
        """Read all per-layer nnz counters in ONE post-sync copy and update 1-step dispatch cache."""
        if not self.layer_step_records or self.layer_nnz_buf is None:
            return
        n_slots = len(self.layer_slot_map)
        counts = self.layer_nnz_buf[:n_slots].tolist()
        for layer_id, slot, M, Fdim, D, used_sparse, cutoff_l, alpha_l, fb_p in self.layer_step_records:
            nnz_val = float(counts[slot])
            nnz_f = nnz_val / float(M * Fdim)
            self.mlp_nnz_sum += nnz_f
            self.mlp_nnz_cnt += 1
            self.total_nnz_sum += nnz_f
            self.total_nnz_cnt += 1
            self.total_csc_calls += 1
            pack_ovh = (2.0 if alpha_l > 0.0 else 1.0) * M * Fdim
            dense_mlp_flops = 8.0 * M * Fdim * D + 3.0 * M * Fdim
            if used_sparse:
                self.mlp_csc_hits += 1
                self.total_csc_hits += 1
                sparse_flops = (8.0 * nnz_val * D + 3.0 * nnz_val) + pack_ovh + 2.0 * nnz_val * D
                self.mlp_saved_flops += (dense_mlp_flops - sparse_flops)
            elif fb_p < 1.0:
                k_f = min(Fdim, _round_mult(round(Fdim * fb_p), 64, min_val=64))
                ns_flops = 8.0 * M * k_f * D + 3.0 * M * k_f
                ns_ovh = 0.125 * M * Fdim + M * k_f + 2.0 * D * k_f
                self.mlp_saved_flops += (dense_mlp_flops - ns_flops - ns_ovh - pack_ovh)
            else:
                self.mlp_saved_flops -= pack_ovh
            is_sparse_next = (nnz_f <= cutoff_l)
            self.layer_use_sparse_cache[layer_id] = is_sparse_next
            self.layer_last_nnz_cache[layer_id] = nnz_f
            if nnz_f > cutoff_l * 2.5:
                st = self.layer_dense_streak.get(layer_id, 0) + 1
                self.layer_dense_streak[layer_id] = st
                if st >= 3:
                    self.layer_skip_pack[layer_id] = 15
                    self.layer_dense_streak[layer_id] = 0
            else:
                self.layer_dense_streak[layer_id] = 0
        self.layer_step_records.clear()

    def next_seed(self) -> int:
        self.rng_counter += 1
        return (self.step * 100003 + self.rng_counter * 7919) & 0x7FFFFFFF

    def reset_step(self, step: int, exact_mode: bool = False) -> None:
        self.step = step
        self.exact_mode = exact_mode
        self.sel_idx = None
        self.sel_weights = None
        self.sel_k = 0
        self.active_total_tokens = 0
        self.actual_flops_fwd = 0.0
        self.actual_flops_bwd = 0.0
        self.actual_flops_overhead = 0.0
        self.mlp_saved_flops = 0.0
        self.mlp_nnz_sum = 0.0
        self.mlp_nnz_cnt = 0
        self.mlp_csc_hits = 0
        self.local_losses = []
        self.layer_step_records.clear()
        if self.layer_nnz_buf is not None:
            self.layer_nnz_buf.zero_()


# ---------------------------------------------------------------------------
# Fast Precision Linear Primitive (BF16 / MXFP8 / NVFP4 + optional Subspace)
# ---------------------------------------------------------------------------

def _round_mult(n: int, m: int, min_val: int | None = None) -> int:
    if min_val is None:
        min_val = m
    r = ((n + m - 1) // m) * m
    return max(min_val, r)


def _gemm_bwd_pair(
    x: torch.Tensor,
    w: torch.Tensor,
    dy: torch.Tensor,
    precision: str,
    ctx: StepContext | None,
    need_dx: bool,
    need_dw: bool,
    nvfp4_dx_sr: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Compute dX = dY @ W and dW = dY^T @ X using the configured Blackwell precision.

    Shapes: x (M, K), w (N, K), dy (M, N).
    Returns: dx (M, K) or None, dw (N, K) or None.
    """
    M, Kdim = x.shape
    N = w.shape[0]
    dx = None
    dw = None

    if precision == "bf16" or (ctx is not None and ctx.exact_mode):
        if need_dx:
            dx = dy @ w
        if need_dw:
            dw = dy.t() @ x
        return dx, dw

    use_mxfp8 = precision in ("mxfp8_all", "mxfp8_bwd", "mxfp8_smart")
    use_nvfp4 = precision in ("nvfp4_bwd", "nvfp4_sr_bwd", "mxfp8_nvfp4_bwd", "mxfp8_nvfp4_sr_bwd")
    use_sr_dw = precision in ("nvfp4_sr_bwd", "mxfp8_nvfp4_sr_bwd")
    use_hyb = precision in ("mx_dx_nv4sr_dw", "bf16_mx_dx_nv4sr_dw")

    # Check alignment requirements
    if precision == "mxfp8_smart":
        # Adaptive Blackwell routing: MXFP8 wins when GEMM is compute-bound (big K,N);
        # zero-quant BF16 wins on compact small-channel/head backward GEMMs!
        if (M % 32 == 0 and Kdim % 32 == 0 and N % 32 == 0) and (Kdim >= 512 and N >= 512 and (M * Kdim * N) >= 16384 * 512 * 512):
            return K.mxfp8_bwd_gemms(x, w, dy, need_dx, need_dw, use_dual=True)
        if need_dx:
            dx = dy @ w
        if need_dw:
            dw = dy.t() @ x
        return dx, dw

    M_dx = dy.shape[0]
    can_mx = (M_dx % 32 == 0 and Kdim % 32 == 0 and N % 32 == 0) and (not need_dw or M % 32 == 0)
    if use_hyb and can_mx:
        if need_dx:
            dx, _ = K.mxfp8_bwd_gemms(x, w, dy, True, False, use_dual=False)
        if need_dw:
            sd_dw = ctx.next_seed() if ctx is not None else 2
            _, dw = K.nvfp4_bwd_gemms(x, w, dy, False, True, use_sr_dw=True, seed=sd_dw)
        return dx, dw
    if use_mxfp8 and can_mx:
        return K.mxfp8_bwd_gemms(x, w, dy, need_dx, need_dw, use_dual=True)

    can_nv = (M_dx % 32 == 0 and Kdim % 32 == 0 and N % 32 == 0) and (not need_dw or M % 32 == 0)
    if use_nvfp4 and can_nv:
        sd_dw = ctx.next_seed() if ctx is not None else 2
        return K.nvfp4_bwd_gemms(x, w, dy, need_dx, need_dw, use_sr_dw=use_sr_dw, seed=sd_dw)

    # Fallback if odd shape
    if need_dx:
        dx = dy @ w
    if need_dw:
        dw = dy.t() @ x
    return dx, dw


def _linear_fwd(x: torch.Tensor, w: torch.Tensor, precision: str, exact: bool) -> torch.Tensor:
    if precision in ("mxfp8_all", "mxfp8_smart", "mxfp8_nvfp4_bwd", "mxfp8_nvfp4_sr_bwd", "mx_dx_nv4sr_dw") and not exact:
        M, Kdim = x.shape
        N = w.shape[0]
        if M % 32 == 0 and Kdim % 32 == 0 and N % 32 == 0:
            xq, xs = K.quant_mxfp8_row(x)
            wq, ws = K.quant_mxfp8_row(w)
            return K.mxfp8_mm(xq, xs, wq, ws, out_dtype=torch.bfloat16)
    return F.linear(x, w)


# ---------------------------------------------------------------------------
# Subspace-Projected Backward Helper (Family E)
# ---------------------------------------------------------------------------

def _subspace_bwd_pair(
    x: torch.Tensor,
    w: torch.Tensor,
    dy: torch.Tensor,
    rank: int,
    layer_id: int,
    cfg: Sub1xConfig,
    ctx: StepContext,
    need_dx: bool,
    need_dw: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, float]:
    """Low-rank projected backward: project dY (M, N) -> G (M, r) via orthonormal P (N, r).

    Returns (dx, dw, overhead_flops).
    """
    M, Kdim = x.shape
    N = w.shape[0]
    r = min(rank, N, Kdim)
    overhead = 0.0
    bkey = (layer_id, N, r)

    need_refresh = (bkey not in ctx.subspace_bases) or (ctx.step % max(1, cfg.subspace_update_every) == 0)

    if cfg.subspace_mode == "rand_orth":
        if need_refresh:
            # Fast Gaussian QR basis in BF16/FP32
            R = torch.randn((N, r), device=dy.device, dtype=torch.float32, generator=ctx.gen)
            P, _ = torch.linalg.qr(R, mode="reduced")
            P = P.to(dy.dtype)
            ctx.subspace_bases[bkey] = P
            overhead += 2.0 * N * r * r  # Householder QR flops
        else:
            P = ctx.subspace_bases[bkey]
        G = dy @ P  # (M, r)
    elif cfg.subspace_mode == "power1":
        # Reuse previous P to compute G = dY @ P_prev in ONE pass, then update P_next = qr(dY^T @ G)
        if bkey not in ctx.subspace_bases:
            R = torch.randn((N, r), device=dy.device, dtype=torch.float32, generator=ctx.gen)
            P, _ = torch.linalg.qr(R, mode="reduced")
            P = P.to(dy.dtype)
            ctx.subspace_bases[bkey] = P
            overhead += 2.0 * N * r * r
        P = ctx.subspace_bases[bkey]
        G = dy @ P  # (M, r)
        if need_refresh:
            # One power step for next iteration: Y = dY^T @ G (N, r)
            Y = (dy.t() @ G).float()
            P_next, _ = torch.linalg.qr(Y, mode="reduced")
            ctx.subspace_bases[bkey] = P_next.to(dy.dtype)
            overhead += 2.0 * M * N * r + 2.0 * N * r * r
    else:
        raise ValueError(f"Unknown subspace_mode: {cfg.subspace_mode}")

    # Now compute low-rank dX and dW using precision backend!
    # Wait: count exact GEMM FLOPs: G = dy @ P (2MNr), Wr = P^T @ W (2NrK), dx = G @ Wr (2MrK),
    # GrX = G^T @ X (2MrK), dW = P @ GrX (2NrK)
    # Note: we do exact matmuls in BF16 or MXFP8 for real speed!
    use_prec = cfg.precision if (not ctx.exact_mode) else "bf16"
    dx = None
    dw = None
    bwd_flops = 2.0 * M * N * r  # G = dy @ P

    if need_dx:
        Wr = P.t() @ w  # (r, K)
        if use_prec in ("mxfp8_all", "mxfp8_bwd") and M % 32 == 0 and r % 32 == 0 and Kdim % 32 == 0:
            gq, gs = K.quant_mxfp8_row(G)
            wrt_q, wrt_s = K.quant_mxfp8_trans(Wr)
            dx = K.mxfp8_mm(gq, gs, wrt_q, wrt_s, out_dtype=torch.bfloat16)
        else:
            dx = G @ Wr
        bwd_flops += 2.0 * N * r * Kdim + 2.0 * M * r * Kdim

    if need_dw:
        if use_prec in ("mxfp8_all", "mxfp8_bwd") and M % 32 == 0 and r % 32 == 0 and Kdim % 32 == 0:
            gt_q, gt_s = K.quant_mxfp8_trans(G)
            xt_q, xt_s = K.quant_mxfp8_trans(x)
            GrX = K.mxfp8_mm(gt_q, gt_s, xt_q, xt_s, out_dtype=torch.bfloat16)
        else:
            GrX = G.t() @ x  # (r, K)
        dw = P @ GrX  # (N, K)
        bwd_flops += 2.0 * M * r * Kdim + 2.0 * N * r * Kdim

    ctx.actual_flops_bwd += bwd_flops
    ctx.actual_flops_overhead += overhead
    return dx, dw, overhead


# ---------------------------------------------------------------------------
# Custom Autograd Linear (Precision + Subspace + Optional Token-Sparse dW)
# ---------------------------------------------------------------------------

class _Sub1xLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx_ag, x, w, cfg: Sub1xConfig, step_ctx: StepContext, layer_id: int, role: str):
        # x: (..., K) -> flatten to (M, K)
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        y_2d = _linear_fwd(x_2d, w, cfg.precision, step_ctx.exact_mode)
        ctx_ag.save_for_backward(x_2d, w)
        ctx_ag.cfg = cfg
        ctx_ag.step_ctx = step_ctx
        ctx_ag.layer_id = layer_id
        ctx_ag.role = role
        ctx_ag.orig_shape = orig_shape
        return y_2d.view(*orig_shape[:-1], w.shape[0])

    @staticmethod
    def backward(ctx_ag, dy):
        x, w = ctx_ag.saved_tensors
        cfg: Sub1xConfig = ctx_ag.cfg
        sc: StepContext = ctx_ag.step_ctx
        dy_2d = dy.reshape(-1, dy.shape[-1]).contiguous()
        M, Kdim = x.shape
        N = w.shape[0]
        need_dx = ctx_ag.needs_input_grad[0]
        need_dw = ctx_ag.needs_input_grad[1]

        if sc.exact_mode:
            dx = (dy_2d @ w) if need_dx else None
            dw = (dy_2d.t() @ x) if need_dw else None
            return (dx.view(ctx_ag.orig_shape) if dx is not None else None), dw, None, None, None, None

        # Token-sparse check (for 'head_mlp_wo' or 'head_mlp_wo_qkv' or 'head_mlp_wo_wq_exact_kv')
        use_toksparse = (
            sc.sel_idx is not None
            and (
                (cfg.toksparse_scope in ("head_mlp_wo", "head_mlp_wo_qkv") and ctx_ag.role in ("wo",))
                or (cfg.toksparse_scope == "head_mlp_wo_qkv" and ctx_ag.role in ("wqkv",))
            )
        )

        # Staggered dW check (Family F)
        if need_dw and cfg.stagger_dw_mode == "layer_cyclic" and cfg.stagger_dw_p < 1.0:
            period = max(2, round(1.0 / cfg.stagger_dw_p))
            if (ctx_ag.layer_id + sc.step) % period != 0:
                need_dw = False
        elif need_dw and cfg.stagger_dw_mode == "step_sub" and cfg.stagger_dw_p < 1.0:
            period = max(2, round(1.0 / cfg.stagger_dw_p))
            if sc.step % period != 0:
                need_dw = False

        if use_toksparse:
            idx = sc.sel_idx
            dy_s = K.fast_gather(dy_2d, idx)
            x_s = K.fast_gather(x, idx)
            sc.actual_flops_overhead += float(idx.numel() * (N + Kdim))
            dx_s, dw = _gemm_bwd_pair(
                x_s, w, dy_s, cfg.precision, sc, need_dx, need_dw, cfg.nvfp4_dx_sr
            )
            if need_dw and cfg.stagger_dw_mode == "token_sub" and cfg.stagger_dw_p < 1.0:
                pass  # already token-subsampled
            dx = None
            if need_dx and dx_s is not None:
                dx = torch.zeros((M, Kdim), device=dy_2d.device, dtype=dy_2d.dtype)
                dx.index_copy_(0, idx, dx_s)
            return (dx.view(ctx_ag.orig_shape) if dx is not None else None), dw, None, None, None, None

        # Token-subsampled dW ONLY (keeps exact full dX!)
        if need_dw and cfg.stagger_dw_mode == "token_sub" and cfg.stagger_dw_p < 1.0:
            k_dw = _round_mult(int(M * cfg.stagger_dw_p), 64, min_val=64)
            k_dw = min(k_dw, M)
            idx_dw = torch.randint(0, M, (k_dw,), device=dy_2d.device, generator=sc.gen)
            # Compute exact dX in configured precision
            dx, _ = _gemm_bwd_pair(x, w, dy_2d, cfg.precision, sc, need_dx, False, cfg.nvfp4_dx_sr)
            dy_dw = K.fast_gather(dy_2d, idx_dw)
            x_dw = K.fast_gather(x, idx_dw)
            _, dw = _gemm_bwd_pair(x_dw, w, dy_dw, cfg.precision, sc, False, True, cfg.nvfp4_dx_sr)
            dw = dw * (float(M) / float(k_dw))
            return (dx.view(ctx_ag.orig_shape) if dx is not None else None), dw, None, None, None, None

        # Subspace backward check (Family E)
        use_subspace = (
            cfg.subspace_mode != "none"
            and cfg.subspace_scope == "all_linear"
            and (cfg.subspace_rank > 0 or cfg.subspace_rank_frac < 1.0)
        )
        if use_subspace:
            r = cfg.subspace_rank if cfg.subspace_rank > 0 else _round_mult(int(min(Kdim, N) * cfg.subspace_rank_frac), 32, 32)
            dx, dw, _ = _subspace_bwd_pair(x, w, dy_2d, r, ctx_ag.layer_id, cfg, sc, need_dx, need_dw)
            return (dx.view(ctx_ag.orig_shape) if dx is not None else None), dw, None, None, None, None

        dx, dw = _gemm_bwd_pair(x, w, dy_2d, cfg.precision, sc, need_dx, need_dw, cfg.nvfp4_dx_sr)
        return (dx.view(ctx_ag.orig_shape) if dx is not None else None), dw, None, None, None, None


# ---------------------------------------------------------------------------
# Custom Autograd ReLU^2 MLP (Unifies Family B + C + D + E + F with REAL GEMM shrink!)
# ---------------------------------------------------------------------------

def _select_channels_ht(
    h: torch.Tensor,
    w2: torch.Tensor,
    p_f: float,
    alpha: float,
    mode: str,
    score_kind: str,
    cyc_frac: float,
    step: int,
    layer_id: int,
    gen: torch.Generator,
    dy: torch.Tensor | None = None,
    sc: StepContext | None = None,
    bal_gamma: float = 4.0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Select active MLP hidden channels in [0, F) sorted for coalesced HBM access."""
    S, Fdim = h.shape
    k_f = _round_mult(round(Fdim * p_f), 64, min_val=64)
    k_f = min(k_f, Fdim)
    if k_f >= Fdim:
        return torch.arange(Fdim, device=h.device), None

    if mode == "uniform":
        perm = torch.randperm(Fdim, device=h.device, generator=gen)[:k_f]
        perm, _ = perm.sort()
        w = torch.full((k_f,), float(Fdim) / float(k_f), device=h.device, dtype=torch.float32)
        return perm, w

    if score_kind == "h_l1":
        energy = K.fast_channel_l1(h, row_stride=16)
    elif score_kind == "grad_x_h" and dy is not None:
        stride = 64 if S >= 4096 else 16
        h_sub = h[::stride]
        dy_sub = dy[::stride]
        dh_sub = (dy_sub @ w2).float()
        energy = (h_sub.float().sqrt().abs() * dh_sub.abs()).mean(dim=0)
    else:
        energy = K.fast_channel_l2(h, row_stride=16)
        if score_kind == "h_l2_x_w2":
            w2_norm = w2.float().square().sum(dim=0).sqrt()
            energy = energy * w2_norm

    if mode in ("topk_bal", "topk_ema") and sc is not None:
        target_p = float(k_f) / float(Fdim)
        if mode == "topk_ema":
            ema = sc.neur_ema_e.get(layer_id)
            if ema is None:
                ema = energy.detach().clamp(min=1e-6).clone()
            else:
                ema.mul_(0.98).add_(energy.detach(), alpha=0.02)
            sc.neur_ema_e[layer_id] = ema
            score = energy / (ema + 1e-6)
        else:
            # Auxiliary-free load-balanced Top-K (DeepSeek-V3 style, zero starvation!)
            freq = sc.neur_freq.get(layer_id)
            if freq is None:
                freq = torch.full((Fdim,), target_p, device=h.device, dtype=torch.float32)
                sc.neur_freq[layer_id] = freq
            # Normalize energy to unit mean so bal_gamma is scale-free!
            e_norm = energy / (energy.mean().clamp(min=1e-8))
            bias = (target_p - freq) * bal_gamma
            score = e_norm * torch.exp(bias.clamp(-4.0, 4.0))
        _, idx = torch.topk(score, k_f, sorted=False)
        idx, _ = idx.sort()
        if mode == "topk_bal":
            freq = sc.neur_freq[layer_id]
            sel = torch.zeros((Fdim,), device=h.device, dtype=torch.float32)
            sel.scatter_(0, idx, 1.0)
            freq.mul_(0.96).add_(sel, alpha=0.04)
        return idx, None

    if mode == "topk":
        _, idx = torch.topk(energy, k_f, sorted=False)
        idx, _ = idx.sort()
        return idx, None

    if mode == "topk_cyc":
        k_cyc = max(1, min(k_f // 2, round(k_f * max(0.1, cyc_frac))))
        k_top = k_f - k_cyc
        start = ((step * 3 + layer_id) * k_cyc) % Fdim
        cyc_idx = (torch.arange(k_cyc, device=h.device) + start) % Fdim
        energy_masked = energy.clone()
        energy_masked.scatter_(0, cyc_idx, -1.0)
        _, top_idx = torch.topk(energy_masked, k_top, sorted=False)
        idx = torch.cat([top_idx, cyc_idx], dim=0)
        idx, _ = idx.sort()
        return idx, None

    if mode == "ht_mixed":
        e_sum = energy.sum().clamp(min=1e-12)
        probs = (1.0 - alpha) * (energy / e_sum) + alpha * (1.0 / float(Fdim))
        idx = torch.multinomial(probs, k_f, replacement=False, generator=gen)
        idx, _order = idx.sort()
        pi = (probs[idx] * float(k_f)).clamp(min=1e-4, max=1.0)
        w = (1.0 / pi).to(torch.float32)
        return idx, w

    raise ValueError(f"Unknown neuronsparse_mode: {mode}")


class _Sub1xReLU2MLPFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx_ag, x, w1, w2, cfg: Sub1xConfig, sc: StepContext, layer_id: int):
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        z = _linear_fwd(x_2d, w1, cfg.precision, sc.exact_mode)
        is_l0 = (layer_id % 100) == 0
        skip_cd = sc.layer_skip_pack.get(layer_id, 0) if cfg.relu2_elem_sparse else 0
        if skip_cd > 0 and (not sc.exact_mode):
            sc.layer_skip_pack[layer_id] = skip_cd - 1
        use_elem_sp = (
            cfg.relu2_elem_sparse
            and (not sc.exact_mode)
            and (skip_cd == 0)
            and not (cfg.relu2_elem_l0_dense and is_l0)
            and (x_2d.shape[0] % 32 == 0 and z.shape[1] % 32 == 0)
        )
        alpha_l = (cfg.relu2_elem_l0_alpha if (is_l0 and cfg.relu2_elem_l0_alpha is not None) else cfg.relu2_elem_alpha_tok)
        cutoff_l = (cfg.relu2_elem_cutoff_l0 if (is_l0 and cfg.relu2_elem_cutoff_l0 is not None) else cfg.relu2_elem_cutoff)
        if use_elem_sp and cfg.relu2_elem_kernel in ("csr", "auto"):
            slot = sc.get_layer_slot(layer_id)
            h, cm, _nnz = K.relu2_fwd_rowmask(z, alpha_tok=alpha_l, nnz_buf=sc.layer_nnz_buf, nnz_slot=slot)
            y = _linear_fwd(h, w2, cfg.precision, sc.exact_mode)
            ctx_ag.has_cm = True
            ctx_ag.is_csr = True
            ctx_ag.is_auto = (cfg.relu2_elem_kernel == "auto")
            ctx_ag.slot = slot
            ctx_ag.alpha_l = alpha_l
            ctx_ag.cutoff_l = cutoff_l
            ctx_ag.has_z = False
            ctx_ag.save_for_backward(x_2d, w1, w2, h, cm)
        elif use_elem_sp:
            h = K.relu2_fwd(z)
            y = _linear_fwd(h, w2, cfg.precision, sc.exact_mode)
            cm, nnz = K.pack_relu2_colmask(h, alpha_tok=alpha_l)
            slot = sc.get_layer_slot(layer_id)
            sc.layer_nnz_buf[slot:slot + 1].copy_(nnz)
            ctx_ag.has_cm = True
            ctx_ag.is_csr = False
            ctx_ag.is_auto = False
            ctx_ag.slot = slot
            ctx_ag.alpha_l = alpha_l
            ctx_ag.cutoff_l = cutoff_l
            ctx_ag.has_z = False
            ctx_ag.save_for_backward(x_2d, w1, w2, h, cm)
        else:
            h = K.relu2_fwd(z)
            y = _linear_fwd(h, w2, cfg.precision, sc.exact_mode)
            ctx_ag.is_csr = False
            ctx_ag.has_cm = False
            if cfg.use_zero_z_relu2 and not sc.exact_mode:
                # Drop z entirely! dz = 2 * sqrt(h) * dh saves 50MB/layer VRAM + 100% z gather!
                ctx_ag.save_for_backward(x_2d, w1, w2, h)
                ctx_ag.has_z = False
            else:
                ctx_ag.save_for_backward(x_2d, w1, w2, z, h)
                ctx_ag.has_z = True
        ctx_ag.cfg = cfg
        ctx_ag.sc = sc
        ctx_ag.layer_id = layer_id
        ctx_ag.orig_shape = orig_shape
        return y.view(*orig_shape[:-1], w2.shape[0])

    @staticmethod
    def backward(ctx_ag, dy):
        if ctx_ag.has_cm:
            x, w1, w2, h, cm = ctx_ag.saved_tensors
            z = None
        elif ctx_ag.has_z:
            x, w1, w2, z, h = ctx_ag.saved_tensors
            cm = None
        else:
            x, w1, w2, h = ctx_ag.saved_tensors
            z = cm = None
        cfg: Sub1xConfig = ctx_ag.cfg
        sc: StepContext = ctx_ag.sc
        dy_2d = dy.reshape(-1, dy.shape[-1]).contiguous()
        M, D = x.shape
        Fdim = w1.shape[0]
        need_dx = ctx_ag.needs_input_grad[0]
        need_w1 = ctx_ag.needs_input_grad[1]
        need_w2 = ctx_ag.needs_input_grad[2]

        if sc.exact_mode:
            dh = dy_2d @ w2
            dw2 = (dy_2d.t() @ h) if need_w2 else None
            dz = K.relu2_bwd(z, dh) if z is not None else K.relu2_bwd_from_h(h, dh)
            dx = (dz @ w1) if need_dx else None
            dw1 = (dz.t() @ x) if need_w1 else None
            return (dx.view(ctx_ag.orig_shape) if dx is not None else None), dw1, dw2, None, None, None

        # Family K: Zero-Sync Exact / e99 Per-Token Zero-Skipping ReLU^2 CSR/CSC Backward!
        # Dispatches using 1-step-lagged cache (0 GPU-CPU sync stalls!); exact nnz FLOPs finalized post-sync.
        if ctx_ag.has_cm and need_dx and need_w1 and need_w2:
            use_sparse = sc.layer_use_sparse_cache.get(ctx_ag.layer_id, False)
            fb_p = cfg.relu2_elem_ns_fallback_p if (not use_sparse) else 1.0
            sc.layer_step_records.append(
                (ctx_ag.layer_id, ctx_ag.slot, M, Fdim, D, use_sparse, ctx_ag.cutoff_l, ctx_ag.alpha_l, fb_p)
            )
            if use_sparse:
                if ctx_ag.is_auto:
                    last_nnz = sc.layer_last_nnz_cache.get(ctx_ag.layer_id, 0.02)
                    if last_nnz <= 0.012:
                        dx_w, dw1, dw2 = K.exact_relu2_csr_mlp_bwd(
                            x, dy_2d, h, w1, w2, cm,
                            n_bufs=cfg.relu2_elem_csr_bufs, num_warps=cfg.relu2_elem_csr_warps,
                        )
                    else:
                        cm_col = K.transpose_bitmask_row_to_col(cm)
                        dx_w, dw1, dw2 = K.exact_relu2_csc_mlp_bwd(
                            x, dy_2d, h, w1, w2, cm_col, block_w=cfg.relu2_elem_block_w
                        )
                elif ctx_ag.is_csr:
                    dx_w, dw1, dw2 = K.exact_relu2_csr_mlp_bwd(
                        x, dy_2d, h, w1, w2, cm,
                        n_bufs=cfg.relu2_elem_csr_bufs, num_warps=cfg.relu2_elem_csr_warps,
                    )
                else:
                    dx_w, dw1, dw2 = K.exact_relu2_csc_mlp_bwd(
                        x, dy_2d, h, w1, w2, cm, block_w=cfg.relu2_elem_block_w
                    )
                return dx_w.view(ctx_ag.orig_shape), dw1, dw2, None, None, None

        # Staggered dW check (Family F)
        if cfg.stagger_dw_mode == "layer_cyclic" and cfg.stagger_dw_p < 1.0:
            period = max(2, round(1.0 / cfg.stagger_dw_p))
            if (ctx_ag.layer_id + sc.step) % period != 0:
                need_w1 = False
                need_w2 = False
        elif cfg.stagger_dw_mode == "step_sub" and cfg.stagger_dw_p < 1.0:
            period = max(2, round(1.0 / cfg.stagger_dw_p))
            if sc.step % period != 0:
                need_w1 = False
                need_w2 = False

        # Step 1: Token-sparse compaction (Family B)
        use_toksparse = (
            sc.sel_idx is not None
            and cfg.toksparse_scope in ("head_mlp", "head_mlp_wo", "head_mlp_wo_qkv", "mlp_only_post_head")
        )
        if use_toksparse:
            t_idx = sc.sel_idx
            dy_w = K.fast_gather(dy_2d, t_idx)
            h_w = K.fast_gather(h, t_idx)
            z_w = K.fast_gather(z, t_idx) if z is not None else None
            x_w = K.fast_gather(x, t_idx)
            sc.actual_flops_overhead += float(t_idx.numel() * (2 * D + (2 if z is not None else 1) * Fdim))
            M_eff = t_idx.shape[0]
        else:
            t_idx = None
            dy_w, h_w, z_w, x_w = dy_2d, h, z, x
            M_eff = M

        # Step 2: Neuron-sparse compaction (Family C or SyncSplitNeuron Family I!)
        use_split_neur = (
            cfg.sync_split_mode == "head_neuron"
            and sc.ga_num > 1
            and (not sc.exact_mode)
        )
        use_fb_ns = (
            ctx_ag.has_cm
            and (not sc.exact_mode)
            and cfg.relu2_elem_ns_fallback_p < 1.0
            and need_dx and need_w1 and need_w2
        )
        use_nsparse = use_split_neur or use_fb_ns or (cfg.neuronsparse_mode != "none" and cfg.neuronsparse_p < 1.0)
        n_dw_mult = 1.0
        if use_split_neur:
            G = sc.ga_num
            # Disjoint partition of all F channels across G microbatches (rotated by opt_step for zero bias!)
            chunk = Fdim // G
            g_id = (sc.ga_idx + ctx_ag.layer_id + sc.opt_step) % G
            lo = g_id * chunk
            hi = Fdim if g_id == G - 1 else (g_id + 1) * chunk
            n_idx = None
            n_w = None
            n_slice = (lo, hi)
            n_dw_mult = float(G) if cfg.sync_split_dw_scale == 0.0 else cfg.sync_split_dw_scale
            F_eff = hi - lo
            h_s = h_w[:, lo:hi].contiguous()
            z_s = z_w[:, lo:hi].contiguous() if z_w is not None else None
            w1_s = w1[lo:hi, :].contiguous()
            w2_s = w2[:, lo:hi].contiguous()
        elif use_nsparse:
            n_slice = None
            if use_fb_ns:
                p_eff_ns = cfg.relu2_elem_ns_fallback_p
                ns_mode_eff = "topk"
            else:
                p_eff_ns = cfg.ns_l0_p if (cfg.ns_l0_p is not None and (ctx_ag.layer_id % 100) == 0) else cfg.neuronsparse_p
                ns_mode_eff = cfg.neuronsparse_mode
            n_idx, n_w = _select_channels_ht(
                h_w, w2, p_eff_ns, cfg.neuronsparse_alpha, ns_mode_eff,
                cfg.neuronsparse_score, cfg.neuronsparse_cyc_frac, sc.step, ctx_ag.layer_id, sc.gen,
                dy=dy_w, sc=sc, bal_gamma=cfg.neuronsparse_bal_gamma,
            )
            F_eff = n_idx.shape[0]
            h_s = h_w.index_select(1, n_idx).contiguous()
            z_s = z_w.index_select(1, n_idx).contiguous() if z_w is not None else None
            w1_s = w1.index_select(0, n_idx).contiguous()
            w2_s = w2.index_select(1, n_idx).contiguous()
            if n_w is not None:
                h_s = (h_s.float() * n_w[None, :]).to(h_s.dtype)
            sc.actual_flops_overhead += float((M_eff // 16) * Fdim * 2)
        else:
            n_slice = None
            n_idx, n_w = None, None
            h_s, z_s, w1_s, w2_s = h_w, z_w, w1, w2
            F_eff = Fdim

        # Step 3: Execute compact GEMMs (with optional token_sub dW or zero-copy slice dW!)
        use_tok_dw = (
            (not use_toksparse)
            and cfg.stagger_dw_mode == "token_sub"
            and cfg.stagger_dw_p < 1.0
            and (need_w1 or need_w2)
        )
        use_mlp_dw_slice = (not use_toksparse) and (not use_tok_dw) and cfg.mlp_dw_slice_p < 1.0
        use_subspace = (
            cfg.subspace_mode != "none"
            and cfg.subspace_scope in ("mlp", "all_linear")
            and (cfg.subspace_rank > 0 or cfg.subspace_rank_frac < 1.0)
        )

        if use_subspace:
            r2 = cfg.subspace_rank if cfg.subspace_rank > 0 else _round_mult(int(min(D, F_eff) * cfg.subspace_rank_frac), 32, 32)
            dh_s, dw2_s, _ = _subspace_bwd_pair(h_s, w2_s, dy_w, r2, ctx_ag.layer_id * 10 + 2, cfg, sc, True, need_w2)
            dz_s = K.relu2_bwd(z_s, dh_s) if z_s is not None else K.relu2_bwd_from_h(h_s, dh_s)
            if n_w is not None:
                dz_s = (dz_s.float() * n_w[None, :]).to(dz_s.dtype)
            r1 = cfg.subspace_rank if cfg.subspace_rank > 0 else _round_mult(int(min(D, F_eff) * cfg.subspace_rank_frac), 32, 32)
            dx_w, dw1_s, _ = _subspace_bwd_pair(x_w, w1_s, dz_s, r1, ctx_ag.layer_id * 10 + 1, cfg, sc, need_dx, need_w1)
        elif use_mlp_dw_slice:
            spec_m = _dw_slice_spec(M_eff, cfg.mlp_dw_slice_p, sc.opt_step, ctx_ag.layer_id, cfg.dw_slice_mode)
            if spec_m is None:
                dh_s, dw2_s = _gemm_bwd_pair(h_s, w2_s, dy_w, cfg.precision, sc, True, need_w2, cfg.nvfp4_dx_sr)
                dz_s = K.relu2_bwd(z_s, dh_s) if z_s is not None else K.relu2_bwd_from_h(h_s, dh_s)
                if n_w is not None:
                    dz_s = (dz_s.float() * n_w[None, :]).to(dz_s.dtype)
                dx_w, dw1_s = _gemm_bwd_pair(x_w, w1_s, dz_s, cfg.precision, sc, need_dx, need_w1, cfg.nvfp4_dx_sr)
            else:
                sc_m = _dw_slice_scale(M_eff, spec_m)
                dh_s, _ = _gemm_bwd_pair(h_s, w2_s, dy_w, cfg.precision, sc, True, False, cfg.nvfp4_dx_sr)
                dw2_s = None
                if need_w2:
                    dy_ms = _apply_dw_slice(dy_w, spec_m)
                    h_ms = _apply_dw_slice(h_s, spec_m)
                    if cfg.dw_slice_bf16:
                        dw2_s = (dy_ms.t() @ h_ms) * sc_m
                    else:
                        _, dw2_s = _gemm_bwd_pair(h_ms.contiguous(), w2_s, dy_ms.contiguous(), cfg.precision, sc, False, True, cfg.nvfp4_dx_sr)
                        dw2_s = dw2_s * sc_m
                dz_s = K.relu2_bwd(z_s, dh_s) if z_s is not None else K.relu2_bwd_from_h(h_s, dh_s)
                if n_w is not None:
                    dz_s = (dz_s.float() * n_w[None, :]).to(dz_s.dtype)
                dx_w, _ = _gemm_bwd_pair(x_w, w1_s, dz_s, cfg.precision, sc, need_dx, False, cfg.nvfp4_dx_sr)
                dw1_s = None
                if need_w1:
                    dz_ms = _apply_dw_slice(dz_s, spec_m)
                    x_ms = _apply_dw_slice(x_w, spec_m)
                    if cfg.dw_slice_bf16:
                        dw1_s = (dz_ms.t() @ x_ms) * sc_m
                    else:
                        _, dw1_s = _gemm_bwd_pair(x_ms.contiguous(), w1_s, dz_ms.contiguous(), cfg.precision, sc, False, True, cfg.nvfp4_dx_sr)
                        dw1_s = dw1_s * sc_m
        elif use_tok_dw:
            k_dw = min(M_eff, _round_mult(int(M_eff * cfg.stagger_dw_p), 64, min_val=64))
            idx_dw = torch.randint(0, M_eff, (k_dw,), device=dy_w.device, generator=sc.gen)
            dw_scale = float(M_eff) / float(k_dw)
            dh_s, _ = _gemm_bwd_pair(h_s, w2_s, dy_w, cfg.precision, sc, True, False, cfg.nvfp4_dx_sr)
            dw2_s = None
            if need_w2:
                dy_dw = K.fast_gather(dy_w, idx_dw)
                h_dw = K.fast_gather(h_s, idx_dw)
                _, dw2_s = _gemm_bwd_pair(h_dw, w2_s, dy_dw, cfg.precision, sc, False, True, cfg.nvfp4_dx_sr)
                dw2_s = dw2_s * dw_scale
            dz_s = K.relu2_bwd(z_s, dh_s) if z_s is not None else K.relu2_bwd_from_h(h_s, dh_s)
            if n_w is not None:
                dz_s = (dz_s.float() * n_w[None, :]).to(dz_s.dtype)
            dx_w, _ = _gemm_bwd_pair(x_w, w1_s, dz_s, cfg.precision, sc, need_dx, False, cfg.nvfp4_dx_sr)
            dw1_s = None
            if need_w1:
                dz_dw = K.fast_gather(dz_s, idx_dw)
                x_dw = K.fast_gather(x_w, idx_dw)
                _, dw1_s = _gemm_bwd_pair(x_dw, w1_s, dz_dw, cfg.precision, sc, False, True, cfg.nvfp4_dx_sr)
                dw1_s = dw1_s * dw_scale
        else:
            dh_s, dw2_s = _gemm_bwd_pair(h_s, w2_s, dy_w, cfg.precision, sc, True, need_w2, cfg.nvfp4_dx_sr)
            if (
                z_s is None
                and n_w is None
                and need_dx
                and need_w1
                and cfg.precision in ("mxfp8_all", "mxfp8_bwd")
                and (M_eff % 32 == 0 and F_eff % 32 == 0 and D % 32 == 0)
            ):
                # Fused dz = 2*sqrt(h)*dh -> BOTH row-major + transposed MXFP8 in ONE pass!
                dz_q, dz_s_sc, dzt_q, dzt_s_sc = K.relu2_bwd_from_h_mxfp8_dual(h_s, dh_s)
                w1t_q, w1t_s = K.quant_mxfp8_trans(w1_s)
                dx_w = K.mxfp8_mm(dz_q, dz_s_sc, w1t_q, w1t_s, out_dtype=torch.bfloat16)
                xt_q, xt_s = K.quant_mxfp8_trans(x_w)
                dw1_s = K.mxfp8_mm(dzt_q, dzt_s_sc, xt_q, xt_s, out_dtype=torch.bfloat16)
            elif (
                z_s is None
                and n_w is None
                and need_dx
                and need_w1
                and cfg.precision in ("nvfp4_bwd", "nvfp4_sr_bwd", "mxfp8_nvfp4_bwd", "mxfp8_nvfp4_sr_bwd")
                and (M_eff % 32 == 0 and F_eff % 32 == 0 and D % 32 == 0)
            ):
                # Fused dz = 2*sqrt(h)*dh -> BOTH row-major + transposed NVFP4 in ONE pass!
                use_sr_l0 = ("sr" in cfg.precision)
                dz_q, dz_s_sc, dzt_q, dzt_s_sc, g_dz = K.relu2_bwd_from_h_nvfp4_dual(
                    h_s, dh_s, use_sr_t=use_sr_l0, seed=(sc.next_seed() if use_sr_l0 else 0),
                )
                w1t_q, w1t_s, g_w1 = K.quant_nvfp4_trans(w1_s, use_sr=False, seed=0)
                dx_w = K.nvfp4_mm(dz_q, dz_s_sc, w1t_q, w1t_s, torch.bfloat16, g_dz, g_w1)
                xt_q, xt_s, g_x = K.quant_nvfp4_trans(x_w, use_sr=False, seed=0)
                dw1_s = K.nvfp4_mm(dzt_q, dzt_s_sc, xt_q, xt_s, torch.bfloat16, g_dz, g_x)
            else:
                dz_s = K.relu2_bwd(z_s, dh_s) if z_s is not None else K.relu2_bwd_from_h(h_s, dh_s)
                if n_w is not None:
                    dz_s = (dz_s.float() * n_w[None, :]).to(dz_s.dtype)
                dx_w, dw1_s = _gemm_bwd_pair(x_w, w1_s, dz_s, cfg.precision, sc, need_dx, need_w1, cfg.nvfp4_dx_sr)

        # Un-compact neuron dims if needed
        if use_nsparse:
            dw2 = None
            if need_w2 and dw2_s is not None:
                if n_dw_mult != 1.0:
                    dw2_s = dw2_s * n_dw_mult
                dw2 = torch.zeros_like(w2)
                if n_slice is not None:
                    dw2[:, n_slice[0]:n_slice[1]] = dw2_s
                else:
                    dw2.index_copy_(1, n_idx, dw2_s)
            dw1 = None
            if need_w1 and dw1_s is not None:
                if n_dw_mult != 1.0:
                    dw1_s = dw1_s * n_dw_mult
                dw1 = torch.zeros_like(w1)
                if n_slice is not None:
                    dw1[n_slice[0]:n_slice[1], :] = dw1_s
                else:
                    dw1.index_copy_(0, n_idx, dw1_s)
        else:
            dw1, dw2 = dw1_s, dw2_s

        # Un-compact token dims if needed
        if use_toksparse and need_dx and dx_w is not None:
            dx = torch.zeros((M, D), device=dy_2d.device, dtype=dy_2d.dtype)
            dx.index_copy_(0, t_idx, dx_w)
        else:
            dx = dx_w

        return (dx.view(ctx_ag.orig_shape) if dx is not None else None), dw1, dw2, None, None, None


# ---------------------------------------------------------------------------
# Horvitz-Thompson Token Selection & Custom LM-Head + CE Loss
# ---------------------------------------------------------------------------

def select_tokens(
    gnorm: torch.Tensor,
    cfg: Sub1xConfig,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Select K_sel tokens (multiple of 128) using fused CE ||dL/dlogits_t||_2.

    Returns:
      idx: (K_sel,) int64 indices into [0, S)
      weights: (K_sel,) float32 Horvitz-Thompson weights (or None if unweighted 1.0)
    """
    S = gnorm.shape[0]
    p = cfg.toksparse_p
    k_sel = _round_mult(round(S * p), 128, min_val=128)
    k_sel = min(k_sel, S)
    if k_sel >= S or cfg.toksparse_mode == "none":
        return torch.arange(S, device=gnorm.device), None

    mode = cfg.toksparse_mode
    if mode == "uniform":
        idx = torch.randperm(S, device=gnorm.device, generator=gen)[:k_sel]
        w = torch.full((k_sel,), float(S) / float(k_sel), device=gnorm.device, dtype=torch.float32) if cfg.toksparse_use_weights else None
        return idx, w

    if mode == "topk":
        _, idx = torch.topk(gnorm, k_sel, sorted=False)
        w = None
        if cfg.toksparse_use_weights:
            # No inverse-prob weighting for pure top-k; optional loss preservation scaling
            w = None
        return idx, w

    if mode == "ht_mixed":
        # Unbiased importance sampling: pi_t = (1-alpha)*gnorm/sum + alpha/S
        g = gnorm.float().clamp(min=1e-6)
        probs = (1.0 - cfg.toksparse_alpha) * (g / g.sum()) + cfg.toksparse_alpha / float(S)
        # PPS-like without replacement draw via multinomial
        idx = torch.multinomial(probs, k_sel, replacement=False, generator=gen)
        # Exact Horvitz-Thompson marginal scaling: E[sum w_i g_i] = sum g_t
        pi = (probs[idx] * float(k_sel)).clamp(min=1e-4)
        w = (1.0 / pi).to(torch.float32)
        # Normalize weights only if clipped? Keep exact unbiased sum E[w_i / S] = 1/S
        return idx, w

    if mode == "ht_priority":
        # Variance-optimal: deterministic Top-k1 (weight=1.0, ZERO variance!)
        # + weighted PPS sample of k2 from remaining tail (unbiased tail estimate!)
        k1 = round(k_sel * cfg.toksparse_top_frac)
        k1 = max(1, min(k_sel - 1, k1))
        k2 = k_sel - k1
        # Sort descending once
        g_vals, order = torch.topk(gnorm.float(), S, sorted=True)
        idx_top = order[:k1]
        w_top = torch.ones((k1,), device=gnorm.device, dtype=torch.float32)

        idx_tail_pool = order[k1:]
        g_tail = g_vals[k1:].clamp(min=1e-6)
        n_tail = idx_tail_pool.shape[0]
        p_tail = (1.0 - cfg.toksparse_alpha) * (g_tail / g_tail.sum()) + cfg.toksparse_alpha / float(n_tail)
        draw = torch.multinomial(p_tail, k2, replacement=False, generator=gen)
        idx_tail = idx_tail_pool[draw]
        pi_tail = (p_tail[draw] * float(k2)).clamp(min=1e-4)
        w_tail = (1.0 / pi_tail).to(torch.float32)

        idx = torch.cat([idx_top, idx_tail], dim=0)
        w = torch.cat([w_top, w_tail], dim=0)
        return idx, w

    raise ValueError(f"Unknown toksparse_mode: {mode}")


def _dw_slice_spec(S: int, p: float, opt_step: int, layer_id: int, mode: str) -> tuple[str, int, int] | None:
    """Return ('contig', lo, hi) or ('strided', offset, stride) or ('top_local', k, 0) or None."""
    if p >= 1.0:
        return None
    if mode in ("top_local", "top_local_ht"):
        k_dw = min(S, _round_mult(round(S * p), 64, min_val=64))
        if k_dw >= S:
            return None
        return (mode, k_dw, 0)
    if mode == "strided":
        stride = max(2, round(1.0 / p))
        offset = (opt_step + layer_id) % stride
        return ("strided", offset, stride)
    k_dw = min(S, _round_mult(round(S * p), 128, min_val=128))
    if k_dw >= S:
        return None
    n_slots = max(1, S // k_dw)
    slot = (opt_step + layer_id) % n_slots
    lo = slot * k_dw
    if lo + k_dw > S:
        lo = S - k_dw
    return ("contig", lo, lo + k_dw)


def _apply_dw_slice(t: torch.Tensor, spec: tuple[str, int, int]) -> torch.Tensor:
    kind, a, b = spec
    if kind in ("top_local", "top_local_ht"):
        return t
    if kind == "strided":
        return t[a::b]
    return t[a:b]


def _dw_slice_scale(S: int, spec: tuple[str, int, int]) -> float:
    kind, a, b = spec
    if kind in ("top_local", "top_local_ht"):
        return 1.0
    if kind == "strided":
        k_dw = (S - a + b - 1) // b
        return float(S) / float(k_dw)
    return float(S) / float(b - a)


def _gemm_dx_only_or_pair(
    x_dw: torch.Tensor,
    w: torch.Tensor,
    dy: torch.Tensor,
    precision: str,
    sc: StepContext,
    dw_slice: tuple[str, int, int] | None,
    dw_slice_bf16: bool,
    nvfp4_dx_sr: bool = False,
    skip_dw: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute exact full-batch dX and (optionally) sliced, energy-selected, or skipped dW."""
    if skip_dw:
        dx, _ = _gemm_bwd_pair(x_dw, w, dy, precision, sc, True, False, nvfp4_dx_sr)
        return dx, None
    if dw_slice is None:
        dx, dw = _gemm_bwd_pair(x_dw, w, dy, precision, sc, True, True, nvfp4_dx_sr)
        return dx, dw
    S = dy.shape[0]
    kind, a, _b = dw_slice
    if kind in ("top_local", "top_local_ht"):
        dx, _ = _gemm_bwd_pair(x_dw, w, dy, precision, sc, True, False, nvfp4_dx_sr)
        if kind == "top_local":
            k_dw = a
            e = dy[:, ::4].float().square().sum(dim=1)
            idx = torch.topk(e, k_dw, sorted=False).indices
            dy_s = K.fast_gather(dy, idx)
            x_s = K.fast_gather(x_dw, idx)
            if dw_slice_bf16:
                dw = dy_s.t() @ x_s
            else:
                _, dw = _gemm_bwd_pair(x_s, w, dy_s, precision, sc, False, True, nvfp4_dx_sr)
            return dx, dw
        k_dw = a
        k1 = k_dw // 2
        k2 = k_dw - k1
        e = dy[:, ::4].float().square().sum(dim=1)
        order = torch.topk(e, S, sorted=True).indices
        idx1 = order[:k1]
        tail_pool = order[k1:]
        stride_t = max(1, tail_pool.shape[0] // k2)
        idx2 = tail_pool[sc.opt_step % stride_t :: stride_t][:k2]
        w_tail = float(tail_pool.shape[0]) / float(max(1, idx2.shape[0]))
        if dw_slice_bf16:
            dw = K.fast_gather(dy, idx1).t() @ K.fast_gather(x_dw, idx1)
            dw = dw + w_tail * (K.fast_gather(dy, idx2).t() @ K.fast_gather(x_dw, idx2))
        else:
            _, dw1 = _gemm_bwd_pair(K.fast_gather(x_dw, idx1), w, K.fast_gather(dy, idx1), precision, sc, False, True, nvfp4_dx_sr)
            _, dw2 = _gemm_bwd_pair(K.fast_gather(x_dw, idx2), w, K.fast_gather(dy, idx2), precision, sc, False, True, nvfp4_dx_sr)
            dw = dw1 + w_tail * dw2
        return dx, dw
    scale = _dw_slice_scale(S, dw_slice)
    dy_s = _apply_dw_slice(dy, dw_slice)
    N_w, D_w = w.shape
    if dw_slice_bf16:
        dx, _ = _gemm_bwd_pair(x_dw, w, dy, precision, sc, True, False, nvfp4_dx_sr)
        dw = (dy_s.t() @ x_dw) * scale
    else:
        k_dw = dy_s.shape[0]
        k_al = (k_dw // 32) * 32
        if k_al > 0 and k_al != k_dw:
            dy_sc = dy_s[:k_al]
            x_sc = x_dw[:k_al]
            scale = float(S) / float(k_al)
        else:
            dy_sc = dy_s
            x_sc = x_dw
        # Adaptive Blackwell routing: BF16 wins on square/small wo (N<=D), zero-copy NVFP4 wins on wqkv (N>D)!
        use_bf16_dw = (N_w <= D_w)
        if ("nvfp4" in precision or "nv4" in precision) and ("mx_dx" not in precision) and (S % 32 == 0 and D_w % 32 == 0 and N_w % 32 == 0) and (use_bf16_dw or (k_al >= 32 and k_al % 32 == 0)):
            dx, dw = K.nvfp4_dx_and_sliced_dw(
                x_sc, w, dy, dy_sc,
                use_sr_dw=("sr" in precision), seed=sc.next_seed(), bf16_dw=use_bf16_dw,
            )
            dw = dw * scale
        else:
            dx, _ = _gemm_bwd_pair(x_dw, w, dy, precision, sc, True, False, nvfp4_dx_sr)
            if use_bf16_dw:
                dw = (dy_sc.t() @ x_sc) * scale
            else:
                _, dw = _gemm_bwd_pair(x_sc.contiguous(), w, dy_sc.contiguous(), precision, sc, False, True, nvfp4_dx_sr)
                dw = dw * scale
    return dx, dw


class _Sub1xLMHeadCEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx_ag, h, w_lm, targets, cfg: Sub1xConfig, sc: StepContext):
        # h: (S, D), w_lm: (V, D), targets: (S,)
        S, D = h.shape
        V = w_lm.shape[0]
        logits = _linear_fwd(h, w_lm, cfg.precision, sc.exact_mode)
        per_tok_loss, lse, gnorm = K.fused_ce_with_gradnorm(logits, targets)
        mean_loss = per_tok_loss.mean()

        p_lm_dw = cfg.attn_dw_slice_p if cfg.lm_dw_slice_p is None else cfg.lm_dw_slice_p
        ctx_ag.lm_dw_slice = None
        ctx_ag.lm_skip_dw = False
        if (not sc.exact_mode) and cfg.toksparse_mode != "none" and cfg.toksparse_p < 1.0:
            # Select tokens right after CE forward!
            sel_idx, sel_w = select_tokens(gnorm, cfg, sc.gen)
            sc.sel_idx = sel_idx
            sc.sel_weights = sel_w
            sc.sel_k = sel_idx.shape[0]
            sc.actual_flops_overhead += float(S * 4)
            if cfg.toksparse_scope != "mlp_only_post_head":
                logits_sel = K.fast_gather(logits, sel_idx)
                targets_sel = targets.index_select(0, sel_idx)
                lse_sel = lse.index_select(0, sel_idx)
                h_sel = K.fast_gather(h, sel_idx)
                ctx_ag.save_for_backward(h_sel, w_lm, logits_sel, targets_sel, lse_sel)
                ctx_ag.sparse_head = True
            else:
                ctx_ag.save_for_backward(h, w_lm, logits, targets, lse)
                ctx_ag.sparse_head = False
        elif (not sc.exact_mode) and cfg.lm_lazy_dw_k > 1 and (sc.opt_step % cfg.lm_lazy_dw_k) != 0:
            # Skip lm_head dW completely on off steps! Do NOT save h!
            ctx_ag.lm_skip_dw = True
            ctx_ag.sparse_head = False
            ctx_ag.save_for_backward(h[:1], w_lm, logits, targets, lse)
        elif (not sc.exact_mode) and p_lm_dw < 1.0:
            spec = _dw_slice_spec(S, p_lm_dw, sc.opt_step, 99, cfg.dw_slice_mode)
            h_s = _apply_dw_slice(h, spec).contiguous() if spec is not None else h
            ctx_ag.save_for_backward(h_s, w_lm, logits, targets, lse)
            ctx_ag.sparse_head = False
            ctx_ag.lm_dw_slice = spec
        else:
            ctx_ag.save_for_backward(h, w_lm, logits, targets, lse)
            ctx_ag.sparse_head = False

        ctx_ag.cfg = cfg
        ctx_ag.sc = sc
        ctx_ag.S = S
        ctx_ag.D = D
        ctx_ag.V = V
        return mean_loss

    @staticmethod
    def backward(ctx_ag, dloss):
        h, w_lm, logits, targets, lse = ctx_ag.saved_tensors
        cfg: Sub1xConfig = ctx_ag.cfg
        sc: StepContext = ctx_ag.sc
        S, D = ctx_ag.S, ctx_ag.D
        scale = (sc.loss_scale / float(S)) if (sc.loss_scale is not None) else (float(dloss.item()) / float(S))

        lm_prec = "mxfp8_bwd" if (cfg.lm_bwd_mxfp8 and "nvfp4" in cfg.precision) or (cfg.lm_bwd_mxfp8 and "nv4" in cfg.precision) else cfg.precision
        if ctx_ag.sparse_head and sc.sel_idx is not None:
            dlogits_s = K.fused_ce_bwd(logits, targets, lse, scale)
            if sc.sel_weights is not None:
                dlogits_s = (dlogits_s.float() * sc.sel_weights[:, None]).to(dlogits_s.dtype)
            dh_s, dw_lm = _gemm_bwd_pair(h, w_lm, dlogits_s, lm_prec, sc, True, True, cfg.nvfp4_dx_sr)
            dh = torch.zeros((S, D), device=h.device, dtype=h.dtype)
            dh.index_copy_(0, sc.sel_idx, dh_s)
            return dh, dw_lm, None, None, None

        dlogits = K.fused_ce_bwd(logits, targets, lse, scale)
        if ctx_ag.lm_skip_dw or ctx_ag.lm_dw_slice is not None:
            dh, dw_lm = _gemm_dx_only_or_pair(
                h, w_lm, dlogits, lm_prec, sc, ctx_ag.lm_dw_slice, cfg.dw_slice_bf16, cfg.nvfp4_dx_sr,
                skip_dw=ctx_ag.lm_skip_dw,
            )
            return dh, dw_lm, None, None, None
        if (not sc.exact_mode) and cfg.stagger_dw_mode == "token_sub" and cfg.stagger_dw_p < 1.0:
            k_dw = min(S, _round_mult(int(S * cfg.stagger_dw_p), 64, min_val=64))
            idx_dw = torch.randint(0, S, (k_dw,), device=h.device, generator=sc.gen)
            dh, _ = _gemm_bwd_pair(h, w_lm, dlogits, lm_prec, sc, True, False, cfg.nvfp4_dx_sr)
            dl_dw = K.fast_gather(dlogits, idx_dw)
            h_dw = K.fast_gather(h, idx_dw)
            _, dw_lm = _gemm_bwd_pair(h_dw, w_lm, dl_dw, lm_prec, sc, False, True, cfg.nvfp4_dx_sr)
            dw_lm = dw_lm * (float(S) / float(k_dw))
            return dh, dw_lm, None, None, None
        dh, dw_lm = _gemm_bwd_pair(h, w_lm, dlogits, lm_prec, sc, True, True, cfg.nvfp4_dx_sr)
        return dh, dw_lm, None, None, None


# ---------------------------------------------------------------------------
# Custom Autograd Full-Attn Block with HeadSparse-Bwd (Invention 1!)
# ---------------------------------------------------------------------------

def _select_heads(
    out: torch.Tensor,
    wo: torch.Tensor,
    p_h: float,
    mode: str,
    step: int,
    layer_id: int,
    gen: torch.Generator,
    sc: StepContext | None = None,
    bal_gamma: float = 4.0,
) -> torch.Tensor:
    """Select active attention heads k_h = round(H * p_h) sorted in [0, H)."""
    _B, H, _T, Dh = out.shape
    k_h = max(1, min(H, round(H * p_h)))
    if k_h >= H or mode == "none":
        return torch.arange(H, device=out.device)
    if mode == "uniform":
        idx = torch.randperm(H, device=out.device, generator=gen)[:k_h]
        idx, _ = idx.sort()
        return idx

    energy = out[:, :, ::16, :].float().square().mean(dim=(0, 2, 3)).sqrt()  # (H,)
    if mode in ("topk_x_wo", "topk_bal", "topk_ema"):
        wo_h = wo.view(wo.shape[0], H, Dh).float().square().sum(dim=(0, 2)).sqrt()
        energy = energy * wo_h

    if mode in ("topk_bal", "topk_ema") and sc is not None:
        target_p = float(k_h) / float(H)
        if mode == "topk_ema":
            ema = sc.head_ema_e.get(layer_id)
            if ema is None:
                ema = energy.detach().clamp(min=1e-6).clone()
            else:
                ema.mul_(0.98).add_(energy.detach(), alpha=0.02)
            sc.head_ema_e[layer_id] = ema
            score = energy / (ema + 1e-6)
        else:
            freq = sc.head_freq.get(layer_id)
            if freq is None:
                freq = torch.full((H,), target_p, device=out.device, dtype=torch.float32)
                sc.head_freq[layer_id] = freq
            e_norm = energy / (energy.mean().clamp(min=1e-8))
            bias = (target_p - freq) * bal_gamma
            score = e_norm * torch.exp(bias.clamp(-4.0, 4.0))
        _, idx = torch.topk(score, k_h, sorted=False)
        idx, _ = idx.sort()
        if mode == "topk_bal":
            freq = sc.head_freq[layer_id]
            sel = torch.zeros((H,), device=out.device, dtype=torch.float32)
            sel.scatter_(0, idx, 1.0)
            freq.mul_(0.96).add_(sel, alpha=0.04)
        return idx

    if mode == "topk_cyc1" and k_h >= 2:
        cyc = (step + layer_id) % H
        e_m = energy.clone()
        e_m[cyc] = -1.0
        _, top = torch.topk(e_m, k_h - 1, sorted=False)
        idx = torch.cat([top, torch.tensor([cyc], device=out.device, dtype=top.dtype)], dim=0)
        idx, _ = idx.sort()
        return idx

    _, idx = torch.topk(energy, k_h, sorted=False)
    idx, _ = idx.sort()
    return idx


def _rmsnorm_qknorm_rope_bwd(
    qkv_s: torch.Tensor,  # (B, T, 3*k_h*Dh) detached
    qn_w: torch.Tensor,
    kn_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    d_out_s: torch.Tensor,  # (B, k_h, T, Dh)
    k_h: int,
    Dh: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact differentiable replay of QK-Norm + RoPE + Flash-SDPA on ONLY k_h active heads!

    Cuts SDPA backward FLOPs, wallclock, AND saved Q/K/V/out VRAM by (H / k_h)!
    """
    B, T, _ = qkv_s.shape
    with torch.enable_grad():
        qkv_r = qkv_s.detach().requires_grad_(True)
        qn_r = qn_w.detach().requires_grad_(True)
        kn_r = kn_w.detach().requires_grad_(True)
        d = k_h * Dh
        q, k, v = qkv_r.split(d, dim=-1)
        q = q.view(B, T, k_h, Dh).transpose(1, 2)
        k = k.view(B, T, k_h, Dh).transpose(1, 2)
        v = v.view(B, T, k_h, Dh).transpose(1, 2)
        q = F.rms_norm(q, (Dh,), qn_r, eps)
        k = F.rms_norm(k, (Dh,), kn_r, eps)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        dqkv_s, dqn, dkn = torch.autograd.grad(out, (qkv_r, qn_r, kn_r), d_out_s)
    return dqkv_s, dqn, dkn


class _Sub1xHeadSparseAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx_ag, h, wqkv, wo, qn_w, kn_w, cos, sin, cfg: Sub1xConfig, sc: StepContext, layer_id: int, H: int, Dh: int):
        B, T, D = h.shape
        S = B * T
        h_2d = h.reshape(S, D).contiguous()
        qkv = _linear_fwd(h_2d, wqkv, cfg.precision, sc.exact_mode).view(B, T, 3 * D)
        if cfg.use_fused_qkv_rope and qn_w is not None:
            q, k, v = K.fused_qkv_qknorm_rope_fwd(qkv, qn_w, kn_w, cos, sin, H, Dh)
        else:
            q, k, v = qkv.split(D, dim=-1)
            q = q.view(B, T, H, Dh).transpose(1, 2)
            k = k.view(B, T, H, Dh).transpose(1, 2)
            v = v.view(B, T, H, Dh).transpose(1, 2)
            if qn_w is not None:
                q = F.rms_norm(q, (Dh,), qn_w, 1e-6)
                k = F.rms_norm(k, (Dh,), kn_w, 1e-6)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        # Direct FlashAttention op returns (out, lse, ...) so backward needs ZERO replay!
        out, lse, cum_sq, cum_sk, max_q, max_k, p_seed, p_off, _ = (
            torch.ops.aten._scaled_dot_product_flash_attention.default(q, k, v, 0.0, True, False)
        )
        out_2d = out.transpose(1, 2).contiguous().view(S, D)
        y = _linear_fwd(out_2d, wo, cfg.precision, sc.exact_mode)

        use_split_h = cfg.sync_split_mode in ("head", "head_neuron") and sc.ga_num > 1 and (not sc.exact_mode)
        use_hs = use_split_h or ((not sc.exact_mode) and cfg.headsparse_mode != "none" and cfg.headsparse_p < 1.0)
        use_hs_grad = (not use_split_h) and use_hs and cfg.headsparse_mode in ("topk_grad", "topk_grad_bal")
        h_dw_mult = 1.0
        if use_hs and not use_hs_grad:
            if use_split_h:
                G = sc.ga_num
                k_h = max(1, H // G)
                g_id = (sc.ga_idx + layer_id + sc.opt_step) % G
                h_start = g_id * k_h
                h_end = min(H, h_start + k_h)
                k_h = h_end - h_start
                b0, b1 = h_start * Dh, h_end * Dh
                h_dw_mult = float(G) if cfg.sync_split_dw_scale == 0.0 else cfg.sync_split_dw_scale
                # Contiguous slicing — ZERO index_select!
                out_s = out[:, h_start:h_end, :, :].contiguous()
                out_s_2d = out_s.transpose(1, 2).contiguous().view(S, k_h * Dh)
                q_s = q[:, h_start:h_end, :, :].contiguous()
                k_s = k[:, h_start:h_end, :, :].contiguous()
                v_s = v[:, h_start:h_end, :, :].contiguous()
                lse_s = lse[:, h_start:h_end, :].contiguous()
                qkv_s = torch.cat([qkv[:, :, b0:b1], qkv[:, :, D + b0:D + b1], qkv[:, :, 2 * D + b0:2 * D + b1]], dim=-1).contiguous()
                h_idx = qkv_row_idx = base_h = None
                ctx_ag.h_slice = (b0, b1)
            else:
                h_idx = _select_heads(out, wo, cfg.headsparse_p, cfg.headsparse_mode, sc.step, layer_id, sc.gen, sc=sc, bal_gamma=cfg.headsparse_bal_gamma)
                k_h = h_idx.shape[0]
                off_d = torch.arange(Dh, device=h.device)
                base_h = (h_idx[:, None] * Dh + off_d[None, :]).reshape(-1)
                qkv_row_idx = torch.cat([base_h, base_h + D, base_h + 2 * D], dim=0)
                # Save ONLY the k_h active heads! (Slashes Q/K/V/out/lse VRAM by (H - k_h)/H!)
                out_s = out.index_select(1, h_idx).contiguous()
                out_s_2d = out_s.transpose(1, 2).contiguous().view(S, k_h * Dh)
                q_s = q.index_select(1, h_idx).contiguous()
                k_s = k.index_select(1, h_idx).contiguous()
                v_s = v.index_select(1, h_idx).contiguous()
                lse_s = lse.index_select(1, h_idx).contiguous()
                qkv_s = qkv.index_select(-1, qkv_row_idx).contiguous()
                ctx_ag.h_slice = None
            if ctx_ag.h_slice is not None:
                ctx_ag.save_for_backward(
                    h_2d, wqkv, wo, qn_w, kn_w, cos, sin,
                    out_s_2d, out_s, q_s, k_s, v_s, lse_s, qkv_s,
                    cum_sq, cum_sk, p_seed, p_off,
                )
            else:
                ctx_ag.save_for_backward(
                    h_2d, wqkv, wo, qn_w, kn_w, cos, sin,
                    out_s_2d, out_s, q_s, k_s, v_s, lse_s, qkv_s,
                    cum_sq, cum_sk, p_seed, p_off,
                    h_idx, qkv_row_idx, base_h,
                )
            ctx_ag.k_h = k_h
            ctx_ag.use_hs = True
            ctx_ag.use_hs_grad = False
        else:
            ctx_ag.h_slice = None
            ctx_ag.attn_skip_dw = False
            ctx_ag.attn_dw_slice = None
            if (not sc.exact_mode) and (not use_hs_grad) and cfg.attn_lazy_dw_k > 1 and ((sc.opt_step + layer_id) % cfg.attn_lazy_dw_k) != 0:
                ctx_ag.attn_skip_dw = True
                h_save = h_2d[:1]
                out_save = out_2d[:1]
            elif (not sc.exact_mode) and (not use_hs_grad) and cfg.attn_dw_slice_p < 1.0:
                spec_a = _dw_slice_spec(S, cfg.attn_dw_slice_p, sc.opt_step, layer_id, cfg.dw_slice_mode)
                ctx_ag.attn_dw_slice = spec_a
                if spec_a is not None:
                    h_save = _apply_dw_slice(h_2d, spec_a).contiguous()
                    out_save = _apply_dw_slice(out_2d, spec_a).contiguous()
                else:
                    h_save = h_2d
                    out_save = out_2d
            else:
                h_save = h_2d
                out_save = out_2d
            ctx_ag.save_for_backward(
                h_save, wqkv, wo, qn_w, kn_w, cos, sin,
                out_save, out, q, k, v, lse, qkv,
                cum_sq, cum_sk, p_seed, p_off,
            )
            ctx_ag.k_h = H
            ctx_ag.use_hs = use_hs_grad
            ctx_ag.use_hs_grad = use_hs_grad

        ctx_ag.max_q = max_q
        ctx_ag.max_k = max_k
        ctx_ag.cfg = cfg
        ctx_ag.sc = sc
        ctx_ag.layer_id = layer_id
        ctx_ag.h_dw_mult = h_dw_mult
        ctx_ag.B = B
        ctx_ag.T = T
        ctx_ag.D = D
        ctx_ag.H = H
        ctx_ag.Dh = Dh
        return y.view(B, T, D)

    @staticmethod
    def backward(ctx_ag, dy):
        cfg: Sub1xConfig = ctx_ag.cfg
        sc: StepContext = ctx_ag.sc
        B, T, D, H, Dh, k_h = ctx_ag.B, ctx_ag.T, ctx_ag.D, ctx_ag.H, ctx_ag.Dh, ctx_ag.k_h
        S = B * T
        dy_2d = dy.reshape(S, D).contiguous()

        if ctx_ag.use_hs and not ctx_ag.use_hs_grad:
            if ctx_ag.h_slice is not None:
                (h_2d, wqkv, wo, qn_w, kn_w, cos, sin,
                 out_s_2d, out_s, q_s, k_s, v_s, lse_s, qkv_s,
                 cum_sq, cum_sk, p_seed, p_off) = ctx_ag.saved_tensors
                h_idx = qkv_row_idx = base_h = None
                b0, b1 = ctx_ag.h_slice
                wo_s = wo[:, b0:b1].contiguous()
                wqkv_s = torch.cat([wqkv[b0:b1, :], wqkv[D + b0:D + b1, :], wqkv[2 * D + b0:2 * D + b1, :]], dim=0).contiguous()
            else:
                (h_2d, wqkv, wo, qn_w, kn_w, cos, sin,
                 out_s_2d, out_s, q_s, k_s, v_s, lse_s, qkv_s,
                 cum_sq, cum_sk, p_seed, p_off,
                 h_idx, qkv_row_idx, base_h) = ctx_ag.saved_tensors
                wo_s = wo.index_select(1, base_h).contiguous()
                wqkv_s = wqkv.index_select(0, qkv_row_idx).contiguous()
        elif ctx_ag.use_hs_grad:
            (h_2d, wqkv, wo, qn_w, kn_w, cos, sin,
             out_all_2d, out_all, q_all, k_all, v_all, lse_all, qkv_all,
             cum_sq, cum_sk, p_seed, p_off) = ctx_ag.saved_tensors
            stride = 64 if S >= 4096 else 16
            d_out_sub = (dy_2d[::stride] @ wo).view(-1, H, Dh).float()
            out_sub = out_all_2d[::stride].view(-1, H, Dh).float()
            e_h = (d_out_sub * out_sub).abs().mean(dim=(0, 2))
            k_h = max(1, min(H, round(H * cfg.headsparse_p)))
            if cfg.headsparse_mode == "topk_grad_bal":
                target_p = float(k_h) / float(H)
                freq = sc.head_freq.get(ctx_ag.layer_id)
                if freq is None:
                    freq = torch.full((H,), target_p, device=dy_2d.device, dtype=torch.float32)
                    sc.head_freq[ctx_ag.layer_id] = freq
                e_norm = e_h / e_h.mean().clamp(min=1e-8)
                score = e_norm * torch.exp(((target_p - freq) * cfg.headsparse_bal_gamma).clamp(-4.0, 4.0))
                _, h_idx = torch.topk(score, k_h, sorted=False)
                h_idx, _ = h_idx.sort()
                sel = torch.zeros((H,), device=dy_2d.device, dtype=torch.float32)
                sel.scatter_(0, h_idx, 1.0)
                freq.mul_(0.96).add_(sel, alpha=0.04)
            else:
                _, h_idx = torch.topk(e_h, k_h, sorted=False)
                h_idx, _ = h_idx.sort()
            off_d = torch.arange(Dh, device=dy_2d.device)
            base_h = (h_idx[:, None] * Dh + off_d[None, :]).reshape(-1)
            qkv_row_idx = torch.cat([base_h, base_h + D, base_h + 2 * D], dim=0)
            out_s = out_all.index_select(1, h_idx).contiguous()
            out_s_2d = out_s.transpose(1, 2).contiguous().view(S, k_h * Dh)
            q_s = q_all.index_select(1, h_idx).contiguous()
            k_s = k_all.index_select(1, h_idx).contiguous()
            v_s = v_all.index_select(1, h_idx).contiguous()
            lse_s = lse_all.index_select(1, h_idx).contiguous()
            qkv_s = qkv_all.index_select(-1, qkv_row_idx).contiguous()
            wo_s = wo.index_select(1, base_h).contiguous()
            wqkv_s = wqkv.index_select(0, qkv_row_idx).contiguous()
        else:
            (h_2d, wqkv, wo, qn_w, kn_w, cos, sin,
             out_s_2d, out_s, q_s, k_s, v_s, lse_s, qkv_s,
             cum_sq, cum_sk, p_seed, p_off) = ctx_ag.saved_tensors
            h_idx = qkv_row_idx = base_h = None
            wo_s = wo
            wqkv_s = wqkv

        use_tok_dw = (not sc.exact_mode) and cfg.stagger_dw_mode == "token_sub" and cfg.stagger_dw_p < 1.0
        attn_dw_slice = getattr(ctx_ag, "attn_dw_slice", None)
        attn_skip_dw = getattr(ctx_ag, "attn_skip_dw", False)
        if (attn_skip_dw or attn_dw_slice is not None) and not ctx_ag.use_hs:
            d_out_s, d_wo_s = _gemm_dx_only_or_pair(
                out_s_2d, wo_s, dy_2d, cfg.precision, sc, attn_dw_slice, cfg.dw_slice_bf16, cfg.nvfp4_dx_sr,
                skip_dw=attn_skip_dw,
            )
        elif use_tok_dw:
            k_dw = min(S, _round_mult(int(S * cfg.stagger_dw_p), 64, min_val=64))
            idx_dw = torch.randint(0, S, (k_dw,), device=dy_2d.device, generator=sc.gen)
            dw_scale = float(S) / float(k_dw)
            d_out_s, _ = _gemm_bwd_pair(out_s_2d, wo_s, dy_2d, cfg.precision, sc, True, False, cfg.nvfp4_dx_sr)
            _, d_wo_s = _gemm_bwd_pair(K.fast_gather(out_s_2d, idx_dw), wo_s, K.fast_gather(dy_2d, idx_dw), cfg.precision, sc, False, True, cfg.nvfp4_dx_sr)
            d_wo_s = d_wo_s * dw_scale
        else:
            d_out_s, d_wo_s = _gemm_bwd_pair(out_s_2d, wo_s, dy_2d, cfg.precision, sc, True, True, cfg.nvfp4_dx_sr)

        # DIRECT FlashAttention-2 backward on ONLY k_h heads — ZERO replay!
        d_out_4d = d_out_s.view(B, T, k_h, Dh).transpose(1, 2).contiguous()
        dq, dk, dv = torch.ops.aten._scaled_dot_product_flash_attention_backward.default(
            d_out_4d, q_s, k_s, v_s, out_s, lse_s,
            cum_sq, cum_sk, ctx_ag.max_q, ctx_ag.max_k, 0.0, True, p_seed, p_off,
        )
        # Fused Triton inverse-RoPE + QK-RMSNorm backward — 0.02ms!
        dqkv_s, dqn, dkn = K.fused_qkv_qknorm_rope_bwd(dq, dk, dv, qkv_s, qn_w, kn_w, cos, sin, k_h, Dh)
        dqkv_s_2d = dqkv_s.reshape(S, 3 * k_h * Dh).contiguous()

        if (attn_skip_dw or attn_dw_slice is not None) and not ctx_ag.use_hs:
            dh_2d, d_wqkv_s = _gemm_dx_only_or_pair(
                h_2d, wqkv_s, dqkv_s_2d, cfg.precision, sc, attn_dw_slice, cfg.dw_slice_bf16, cfg.nvfp4_dx_sr,
                skip_dw=attn_skip_dw,
            )
        elif use_tok_dw:
            dh_2d, _ = _gemm_bwd_pair(h_2d, wqkv_s, dqkv_s_2d, cfg.precision, sc, True, False, cfg.nvfp4_dx_sr)
            _, d_wqkv_s = _gemm_bwd_pair(K.fast_gather(h_2d, idx_dw), wqkv_s, K.fast_gather(dqkv_s_2d, idx_dw), cfg.precision, sc, False, True, cfg.nvfp4_dx_sr)
            d_wqkv_s = d_wqkv_s * dw_scale
        else:
            dh_2d, d_wqkv_s = _gemm_bwd_pair(h_2d, wqkv_s, dqkv_s_2d, cfg.precision, sc, True, True, cfg.nvfp4_dx_sr)

        if ctx_ag.use_hs:
            if ctx_ag.h_dw_mult != 1.0:
                d_wo_s = d_wo_s * ctx_ag.h_dw_mult
                d_wqkv_s = d_wqkv_s * ctx_ag.h_dw_mult
            d_wo = torch.zeros_like(wo)
            d_wqkv = torch.zeros_like(wqkv)
            if ctx_ag.h_slice is not None:
                b0, b1 = ctx_ag.h_slice
                d_wo[:, b0:b1] = d_wo_s
                dw_h = b1 - b0
                d_wqkv[b0:b1, :] = d_wqkv_s[:dw_h]
                d_wqkv[D + b0:D + b1, :] = d_wqkv_s[dw_h:2 * dw_h]
                d_wqkv[2 * D + b0:2 * D + b1, :] = d_wqkv_s[2 * dw_h:]
            else:
                d_wo.index_copy_(1, base_h, d_wo_s)
                d_wqkv.index_copy_(0, qkv_row_idx, d_wqkv_s)
        else:
            d_wo, d_wqkv = d_wo_s, d_wqkv_s

        return dh_2d.view(B, T, D), d_wqkv, d_wo, dqn, dkn, None, None, None, None, None, None, None


# ---------------------------------------------------------------------------
# Transformer Blocks (RoPE, QK-Norm, RMSNorm, ReLU^2 or SwiGLU)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)


def build_rope_cache(seq_len: int, head_dim: int, theta: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    ang = torch.outer(t, freqs)
    return torch.cos(ang).to(torch.bfloat16), torch.sin(ang).to(torch.bfloat16)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, Dh)
    T = x.shape[2]
    c = cos[:T][None, None, :, :]
    s = sin[:T][None, None, :, :]
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


def _should_keep_block(layer_idx: int, n_layers: int, cfg: Sub1xConfig, sc: StepContext, is_mlp: bool = False) -> tuple[bool, float]:
    """Family A (BackDrop): decide whether to run backward through this block/sublayer."""
    if sc.exact_mode or cfg.backdrop_mode == "none":
        return True, 1.0
    p = cfg.backdrop_p
    if is_mlp and cfg.backdrop_mode == "cyclic_mlp":
        pass
    elif (not is_mlp) and cfg.backdrop_mode == "cyclic_mlp":
        # Keep attention exact, only skip MLPs
        return True, 1.0
    if not is_mlp and cfg.backdrop_p_attn is not None:
        p = cfg.backdrop_p_attn

    if p >= 1.0:
        return True, 1.0
    if p <= 0.0:
        return False, 0.0

    keep = True
    if cfg.backdrop_mode in ("cyclic", "cyclic_mlp"):
        # Deterministic stratified cycle: exact k layers per step evenly spaced!
        k_keep = max(1, min(n_layers, round(n_layers * p)))
        offset = (sc.step * k_keep) % n_layers
        # Keep indices {(offset + j) % n_layers for j in range(k_keep)}
        rel = (layer_idx - offset) % n_layers
        keep = rel < k_keep
    elif cfg.backdrop_mode == "cyclic_keep_ends":
        # Always keep first (0) and last (n_layers-1); cycle interior
        if layer_idx == 0 or layer_idx == n_layers - 1:
            return True, 1.0
        n_int = n_layers - 2
        if n_int <= 0:
            return True, 1.0
        k_total = max(2, min(n_layers, round(n_layers * p)))
        k_int = max(0, k_total - 2)
        if k_int == 0:
            keep = False
        else:
            offset = (sc.step * k_int) % n_int
            rel = ((layer_idx - 1) - offset) % n_int
            keep = rel < k_int
    elif cfg.backdrop_mode == "bernoulli":
        keep = bool(torch.rand((), device=sc.gen.device, generator=sc.gen).item() < p)
    else:
        raise ValueError(f"Unknown backdrop_mode: {cfg.backdrop_mode}")

    if not keep:
        return False, 0.0

    if cfg.backdrop_scale == "inv_p":
        return True, 1.0 / p
    if cfg.backdrop_scale == "inv_sqrt_p":
        return True, 1.0 / math.sqrt(p)
    return True, 1.0


class _ResidualScaleGradFn(torch.autograd.Function):
    """Scales dW/branch backward gradient without scaling the residual identity gradient!"""
    @staticmethod
    def forward(ctx_ag, y: torch.Tensor, scale: float):
        ctx_ag.scale = scale
        return y

    @staticmethod
    def backward(ctx_ag, grad_out):
        if ctx_ag.scale == 1.0:
            return grad_out, None
        return grad_out * ctx_ag.scale, None


class Sub1xBlock(nn.Module):
    def __init__(self, cfg: Sub1xConfig, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        D = cfg.d_model
        Fdim = cfg.ff_dim
        self.n_heads = cfg.n_heads
        self.head_dim = D // cfg.n_heads
        assert D % cfg.n_heads == 0

        self.norm1 = RMSNorm(D)
        self.norm2 = RMSNorm(D)
        self.wqkv = nn.Parameter(torch.empty(3 * D, D))
        self.wo = nn.Parameter(torch.empty(D, D))
        if cfg.qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
        else:
            self.q_norm = None
            self.k_norm = None

        if cfg.act == "relu2":
            self.w1 = nn.Parameter(torch.empty(Fdim, D))
            self.w2 = nn.Parameter(torch.empty(D, Fdim))
            self.wg = None
        elif cfg.act == "swiglu":
            self.w1 = nn.Parameter(torch.empty(Fdim, D))
            self.wg = nn.Parameter(torch.empty(Fdim, D))
            self.w2 = nn.Parameter(torch.empty(D, Fdim))
        else:
            raise ValueError(f"Unknown act: {cfg.act}")

        self.reset_parameters()

    def reset_parameters(self):
        std = 0.02
        nn.init.normal_(self.wqkv, 0.0, std)
        nn.init.normal_(self.wo, 0.0, std / math.sqrt(2 * self.cfg.n_layers * self.cfg.loop_passes))
        nn.init.normal_(self.w1, 0.0, std)
        if self.wg is not None:
            nn.init.normal_(self.wg, 0.0, std)
        nn.init.normal_(self.w2, 0.0, std / math.sqrt(2 * self.cfg.n_layers * self.cfg.loop_passes))

    def _attn_branch(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, sc: StepContext, pass_id: int) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        # Use fused HeadSparse-Attn path whenever headsparse/sync_split is enabled or fused qkv_rope is on
        use_fast_attn = (
            self.cfg.qk_norm
            and self.cfg.toksparse_mode == "none"
            and self.cfg.subspace_mode == "none"
            and self.cfg.stagger_dw_mode not in ("layer_cyclic", "step_sub")
            and (self.cfg.headsparse_mode != "none" or self.cfg.sync_split_mode in ("head", "head_neuron") or self.cfg.use_fused_qkv_rope)
        )
        if use_fast_attn:
            return _Sub1xHeadSparseAttnFn.apply(
                h, self.wqkv.to(h.dtype), self.wo.to(h.dtype),
                self.q_norm.weight.to(h.dtype), self.k_norm.weight.to(h.dtype),
                cos, sin, self.cfg, sc, pass_id * 100 + self.layer_idx,
                self.n_heads, self.head_dim,
            )
        qkv = _Sub1xLinearFn.apply(h, self.wqkv.to(h.dtype), self.cfg, sc, pass_id * 100 + self.layer_idx * 4 + 0, "wqkv")
        q, k, v = qkv.split(D, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        out = _Sub1xLinearFn.apply(out, self.wo.to(out.dtype), self.cfg, sc, pass_id * 100 + self.layer_idx * 4 + 1, "wo")
        return out

    def _mlp_branch(self, x: torch.Tensor, sc: StepContext, pass_id: int) -> torch.Tensor:
        h = self.norm2(x)
        if self.cfg.act == "relu2":
            return _Sub1xReLU2MLPFn.apply(h, self.w1.to(h.dtype), self.w2.to(h.dtype), self.cfg, sc, pass_id * 100 + self.layer_idx)
        else:
            # SwiGLU using _Sub1xLinearFn
            a = _Sub1xLinearFn.apply(h, self.w1.to(h.dtype), self.cfg, sc, pass_id * 100 + self.layer_idx * 4 + 2, "mlp")
            g = _Sub1xLinearFn.apply(h, self.wg.to(h.dtype), self.cfg, sc, pass_id * 100 + self.layer_idx * 4 + 3, "mlp")
            act = F.silu(g) * a
            return _Sub1xLinearFn.apply(act, self.w2.to(act.dtype), self.cfg, sc, pass_id * 100 + self.layer_idx * 4 + 4, "mlp")

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, sc: StepContext, pass_id: int = 0, exact_eval: bool = False) -> torch.Tensor:
        if exact_eval:
            return self.forward_exact(x, cos, sin)

        if (not sc.exact_mode) and self.cfg.sync_split_mode == "layer" and sc.ga_num > 1:
            G = sc.ga_num
            layer_global = pass_id * self.cfg.n_layers + self.layer_idx
            keep_l = ((layer_global - sc.ga_idx) % G) == 0
            dw_s = float(G) if self.cfg.sync_split_dw_scale == 0.0 else self.cfg.sync_split_dw_scale
            keep_attn, scale_attn = (keep_l, dw_s if keep_l else 0.0)
            keep_mlp, scale_mlp = (keep_l, dw_s if keep_l else 0.0)
        else:
            keep_attn, scale_attn = _should_keep_block(pass_id * self.cfg.n_layers + self.layer_idx, self.cfg.n_layers * self.cfg.loop_passes, self.cfg, sc, is_mlp=False)
            keep_mlp, scale_mlp = _should_keep_block(pass_id * self.cfg.n_layers + self.layer_idx, self.cfg.n_layers * self.cfg.loop_passes, self.cfg, sc, is_mlp=True)

        if keep_attn:
            a_out = self._attn_branch(x, cos, sin, sc, pass_id)
            if scale_attn != 1.0:
                a_out = _ResidualScaleGradFn.apply(a_out, scale_attn)
            x = x + a_out
        else:
            with torch.no_grad():
                a_out = self._attn_branch(x, cos, sin, sc, pass_id)
            x = x + a_out

        if keep_mlp:
            m_out = self._mlp_branch(x, sc, pass_id)
            if scale_mlp != 1.0:
                m_out = _ResidualScaleGradFn.apply(m_out, scale_mlp)
            x = x + m_out
        else:
            with torch.no_grad():
                m_out = self._mlp_branch(x, sc, pass_id)
            x = x + m_out
        return x

    def forward_exact(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = F.linear(h, self.wqkv.to(h.dtype))
        q, k, v = qkv.split(D, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + F.linear(out, self.wo.to(out.dtype))

        h2 = self.norm2(x)
        if self.cfg.act == "relu2":
            z = F.linear(h2, self.w1.to(h2.dtype))
            m = F.relu(z).square()
            x = x + F.linear(m, self.w2.to(m.dtype))
        else:
            a = F.linear(h2, self.w1.to(h2.dtype))
            g = F.linear(h2, self.wg.to(h2.dtype))
            m = F.silu(g) * a
            x = x + F.linear(m, self.w2.to(m.dtype))
        return x


class Sub1xTransformer(nn.Module):
    def __init__(self, cfg: Sub1xConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.tok_emb.weight, 0.0, 0.02)
        self.blocks = nn.ModuleList([Sub1xBlock(cfg, i) for i in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)
        if cfg.tie_embeddings:
            self.lm_head_w = None
        else:
            self.lm_head_w = nn.Parameter(torch.empty(cfg.vocab_size, cfg.d_model))
            nn.init.normal_(self.lm_head_w, 0.0, 0.02)

        # Optional local auxiliary heads (Family F)
        self.local_heads = nn.ModuleDict()
        if cfg.local_aux_every > 0:
            for li in range(cfg.local_aux_every - 1, cfg.n_layers - 1, cfg.local_aux_every):
                if cfg.local_aux_dim > 0:
                    proj = nn.Linear(cfg.d_model, cfg.local_aux_dim, bias=False)
                    head = nn.Linear(cfg.local_aux_dim, cfg.vocab_size, bias=False)
                    nn.init.normal_(proj.weight, 0.0, 0.02)
                    nn.init.normal_(head.weight, 0.0, 0.02)
                    self.local_heads[str(li)] = nn.Sequential(RMSNorm(cfg.d_model), proj, head)
                else:
                    head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
                    nn.init.normal_(head.weight, 0.0, 0.02)
                    self.local_heads[str(li)] = nn.Sequential(RMSNorm(cfg.d_model), head)

        cos, sin = build_rope_cache(cfg.seq_len, cfg.d_model // cfg.n_heads, cfg.rope_theta, torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_exact(self, idx: torch.Tensor, targets: torch.Tensor | None = None) -> torch.Tensor:
        """Pure BF16 exact forward pass (used for held-out eval AND steelman compiled baseline!)."""
        _B, _T = idx.shape
        x = self.tok_emb(idx).to(torch.bfloat16)
        cos = self.rope_cos
        sin = self.rope_sin
        for _p in range(self.cfg.loop_passes):
            for blk in self.blocks:
                x = blk.forward_exact(x, cos, sin)
        h = self.final_norm(x)
        w_lm = (self.tok_emb.weight if self.cfg.tie_embeddings else self.lm_head_w).to(h.dtype)
        logits = F.linear(h, w_lm)
        if targets is None:
            return logits
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1))

    def forward_train(self, idx: torch.Tensor, targets: torch.Tensor, sc: StepContext) -> torch.Tensor:
        B, T = idx.shape
        S = B * T
        cfg = self.cfg
        cos = self.rope_cos
        sin = self.rope_sin

        # Family G: Looped phantom / truncated BPTT
        k_bwd = cfg.phantom_k_bwd if (cfg.loop_passes > 1 and not sc.exact_mode and cfg.phantom_k_bwd > 0) else cfg.loop_passes
        if cfg.phantom_rand_span and k_bwd < cfg.loop_passes:
            start_pass = int(torch.randint(0, cfg.loop_passes - k_bwd + 1, (), device=sc.gen.device, generator=sc.gen).item())
            end_pass = start_pass + k_bwd
        else:
            start_pass = max(0, cfg.loop_passes - k_bwd)
            end_pass = cfg.loop_passes

        if start_pass > 0:
            with torch.no_grad():
                x = self.tok_emb(idx).to(torch.bfloat16)
                for _p_id in range(start_pass):
                    for blk in self.blocks:
                        x = blk.forward_exact(x, cos, sin)
            x = x.detach().requires_grad_(False)
        else:
            x = self.tok_emb(idx).to(torch.bfloat16)

        local_losses = []
        for p_id in range(start_pass, end_pass):
            for li, blk in enumerate(self.blocks):
                x = blk(x, cos, sin, sc, pass_id=p_id, exact_eval=False)
                # Family F: Local auxiliary head + residual detach
                if (not sc.exact_mode) and str(li) in self.local_heads and p_id == end_pass - 1:
                    l_logits = self.local_heads[str(li)](x)
                    l_loss = F.cross_entropy(l_logits.reshape(-1, l_logits.shape[-1]).float(), targets.reshape(-1))
                    local_losses.append(l_loss)
                    x = x.detach()

        if end_pass < cfg.loop_passes:
            with torch.no_grad():
                for _p_id in range(end_pass, cfg.loop_passes):
                    for blk in self.blocks:
                        x = blk.forward_exact(x, cos, sin)

        h = self.final_norm(x).reshape(S, cfg.d_model)
        w_lm = (self.tok_emb.weight if cfg.tie_embeddings else self.lm_head_w).to(h.dtype)

        p_lm_dw_eff = cfg.attn_dw_slice_p if cfg.lm_dw_slice_p is None else cfg.lm_dw_slice_p
        if (sc.exact_mode and cfg.precision == "bf16") or (cfg.toksparse_mode == "none" and cfg.precision == "bf16" and cfg.stagger_dw_mode != "token_sub" and p_lm_dw_eff >= 1.0 and cfg.lm_lazy_dw_k <= 1):
            logits = F.linear(h, w_lm)
            loss = F.cross_entropy(logits.float(), targets.reshape(-1))
        else:
            loss = _Sub1xLMHeadCEFn.apply(h, w_lm, targets.reshape(-1), cfg, sc)

        if local_losses:
            aux = sum(local_losses) / len(local_losses)
            sc.local_losses = local_losses
            loss = loss + cfg.local_aux_weight * aux
        return loss


# ---------------------------------------------------------------------------
# Exact Analytical + Dynamic FLOP Accounting (100% Honest!)
# ---------------------------------------------------------------------------

def estimate_step_flops(cfg: Sub1xConfig, B: int, T: int, exact_mode: bool = False, grad_accum: int = 1) -> dict[str, float]:
    """Compute exact per-step FLOPs (fwd, bwd, overhead, total) for a configuration.

    Counts:
      - All linear GEMMs (QKV, O, MLP W1/Wg/W2, LM head): 2*M*N*K each (fwd, dX, dW)
      - Causal SDPA: 2*S*D*T fwd; 5*S*D*T bwd (includes FlashAttention recompute of QK^T/P)
      - LayerNorms/RoPE/Activations (minor elementwise): ~5*S*D per block fwd, ~10*S*D bwd
      - Every Sub-1x overhead op: token norm+selection, gather/scatter, channel L2 norm,
        subspace QR/power-iter, MXFP8/NVFP4 quantization+scaling, local aux heads!
    """
    S = B * T
    D = cfg.d_model
    Fdim = cfg.ff_dim
    V = cfg.vocab_size
    L_eff = cfg.n_layers * cfg.loop_passes

    attn_lin_fwd = 8.0 * S * D * D  # wqkv (6 SD^2) + wo (2 SD^2)
    mlp_lin_fwd = (4.0 if cfg.act == "relu2" else 6.0) * S * D * Fdim
    sdpa_fwd = 2.0 * S * D * T  # causal half of 4*S*D*T
    elem_fwd = 6.0 * S * D + (2.0 if cfg.act == "relu2" else 4.0) * S * Fdim
    lm_fwd = 2.0 * S * D * V + 5.0 * S * V  # GEMM + CE softmax

    fwd_total = L_eff * (attn_lin_fwd + mlp_lin_fwd + sdpa_fwd + elem_fwd) + lm_fwd

    # Baseline full backprop per layer
    sdpa_bwd = 5.0 * S * D * T  # dV, dP, dQ, dK + recompute S/P
    elem_bwd = 12.0 * S * D + (3.0 if cfg.act == "relu2" else 6.0) * S * Fdim
    lm_bwd = 4.0 * S * D * V + 3.0 * S * V

    if exact_mode:
        bwd_total = L_eff * (2.0 * attn_lin_fwd + 2.0 * mlp_lin_fwd + sdpa_bwd + elem_bwd) + lm_bwd
        return {
            "fwd_flops": fwd_total,
            "bwd_flops": bwd_total,
            "overhead_flops": 0.0,
            "total_flops": fwd_total + bwd_total,
            "bwd_to_fwd": bwd_total / fwd_total,
        }

    # Family G: Looped phantom BPTT
    L_bwd = L_eff
    if cfg.loop_passes > 1 and cfg.phantom_k_bwd > 0:
        L_bwd = cfg.n_layers * min(cfg.loop_passes, cfg.phantom_k_bwd)

    # Family A / I: BackDrop or SyncSplitLayer block fractions
    if cfg.sync_split_mode == "layer" and grad_accum > 1:
        f_attn_blk = 1.0 / float(grad_accum)
        f_mlp_blk = 1.0 / float(grad_accum)
    elif cfg.backdrop_mode == "none" or cfg.backdrop_p >= 1.0:
        f_attn_blk = 1.0
        f_mlp_blk = 1.0
    elif cfg.backdrop_mode == "cyclic_mlp":
        f_attn_blk = 1.0
        f_mlp_blk = round(L_bwd * cfg.backdrop_p) / float(L_bwd)
    elif cfg.backdrop_mode == "cyclic_keep_ends":
        k_tot = max(2, min(L_bwd, round(L_bwd * cfg.backdrop_p)))
        f_attn_blk = k_tot / float(L_bwd)
        f_mlp_blk = k_tot / float(L_bwd)
    else:
        f_attn_blk = round(L_bwd * (cfg.backdrop_p_attn or cfg.backdrop_p)) / float(L_bwd) if cfg.backdrop_mode == "cyclic" else (cfg.backdrop_p_attn or cfg.backdrop_p)
        f_mlp_blk = round(L_bwd * cfg.backdrop_p) / float(L_bwd) if cfg.backdrop_mode == "cyclic" else cfg.backdrop_p

    # Family B: Token-sparse fraction
    if cfg.toksparse_mode != "none" and cfg.toksparse_p < 1.0:
        k_sel = min(S, _round_mult(round(S * cfg.toksparse_p), 128, 128))
        p_t = k_sel / float(S)
    else:
        p_t = 1.0

    # Family C / I: Neuron-sparse fraction (ReLU^2 MLP, supports ns_l0_p override!)
    if cfg.act == "relu2" and cfg.sync_split_mode == "head_neuron" and grad_accum > 1:
        p_f = 1.0 / float(grad_accum)
    elif cfg.act == "relu2" and cfg.neuronsparse_mode != "none" and cfg.neuronsparse_p < 1.0:
        k_f = min(Fdim, _round_mult(round(Fdim * cfg.neuronsparse_p), 64, 64))
        p_rest = k_f / float(Fdim)
        if cfg.ns_l0_p is not None and cfg.n_layers > 1:
            k_0 = min(Fdim, _round_mult(round(Fdim * cfg.ns_l0_p), 64, 64))
            p_f = (k_0 / float(Fdim) + (cfg.n_layers - 1) * p_rest) / float(cfg.n_layers)
        else:
            p_f = p_rest
    else:
        p_f = 1.0

    # Family C2 / I: Head-sparse fraction (Attention)
    if cfg.sync_split_mode in ("head", "head_neuron") and grad_accum > 1:
        p_h = max(1, cfg.n_heads // grad_accum) / float(cfg.n_heads)
    elif cfg.headsparse_mode != "none" and cfg.headsparse_p < 1.0:
        k_h = max(1, min(cfg.n_heads, round(cfg.n_heads * cfg.headsparse_p)))
        p_h = k_h / float(cfg.n_heads)
    else:
        p_h = 1.0

    # Family F: Staggered dW factor
    dw_mult_cyc = 1.0
    dw_mult_tok = 1.0
    if cfg.stagger_dw_mode in ("layer_cyclic", "step_sub") and cfg.stagger_dw_p < 1.0:
        dw_mult_cyc = 1.0 / max(2, round(1.0 / cfg.stagger_dw_p))
    elif cfg.stagger_dw_mode == "token_sub" and cfg.stagger_dw_p < 1.0:
        dw_mult_tok = min(S, _round_mult(int(S * cfg.stagger_dw_p), 64, 64)) / float(S)

    # Effective per-GEMM backward factor (dx + dw)
    def lin_bwd_flops(M_len: float, K_len: float, N_len: float, use_subspace: bool, dw_m: float = 1.0) -> float:
        if use_subspace:
            r = cfg.subspace_rank if cfg.subspace_rank > 0 else _round_mult(int(min(K_len, N_len) * cfg.subspace_rank_frac), 32, 32)
            r = min(r, K_len, N_len)
            f = 2.0 * M_len * N_len * r  # G = dY @ P
            f += (2.0 * N_len * r * K_len + 2.0 * M_len * r * K_len)  # dX
            f += dw_m * (2.0 * M_len * r * K_len + 2.0 * N_len * r * K_len)  # dW
            if cfg.subspace_mode == "power1":
                f += (2.0 * M_len * N_len * r + 2.0 * N_len * r * r) / max(1, cfg.subspace_update_every)
            else:
                f += (2.0 * N_len * r * r) / max(1, cfg.subspace_update_every)
            return f
        return 2.0 * M_len * N_len * K_len * (1.0 + dw_m)

    # Attention linear bwd (scales linearly with p_h!)
    p_t_wo = p_t if cfg.toksparse_scope in ("head_mlp_wo", "head_mlp_wo_qkv") else 1.0
    p_t_wqkv = p_t if cfg.toksparse_scope == "head_mlp_wo_qkv" else 1.0
    sub_attn = cfg.subspace_mode != "none" and cfg.subspace_scope == "all_linear" and (cfg.subspace_rank > 0 or cfg.subspace_rank_frac < 1.0)
    sub_mlp = cfg.subspace_mode != "none" and cfg.subspace_scope in ("mlp", "all_linear") and (cfg.subspace_rank > 0 or cfg.subspace_rank_frac < 1.0)

    dw_m_eff = dw_mult_cyc * dw_mult_tok
    dw_m_attn = dw_m_eff
    if cfg.attn_lazy_dw_k > 1:
        dw_m_attn *= 1.0 / float(cfg.attn_lazy_dw_k)
    elif cfg.attn_dw_slice_p < 1.0:
        if cfg.dw_slice_mode == "strided":
            dw_m_attn *= 1.0 / float(max(2, round(1.0 / cfg.attn_dw_slice_p)))
        elif cfg.dw_slice_mode in ("top_local", "top_local_ht"):
            dw_m_attn *= min(S, _round_mult(round(S * cfg.attn_dw_slice_p), 64, 64)) / float(S)
        else:
            dw_m_attn *= min(S, _round_mult(round(S * cfg.attn_dw_slice_p), 128, 128)) / float(S)
    attn_bwd_lin = (
        lin_bwd_flops(S * p_t_wqkv, D, 3 * D * p_h, sub_attn, dw_m_attn)
        + lin_bwd_flops(S * p_t_wo, D * p_h, D, sub_attn, dw_m_attn)
    )
    sdpa_bwd_eff = sdpa_bwd * p_h
    # MLP linear bwd
    dw_m_mlp = dw_m_eff
    if cfg.mlp_dw_slice_p < 1.0:
        if cfg.dw_slice_mode == "strided":
            dw_m_mlp *= 1.0 / float(max(2, round(1.0 / cfg.mlp_dw_slice_p)))
        else:
            dw_m_mlp *= min(S, _round_mult(round(S * cfg.mlp_dw_slice_p), 128, 128)) / float(S)
    p_t_mlp = p_t if cfg.toksparse_scope in ("head_mlp", "head_mlp_wo", "head_mlp_wo_qkv", "mlp_only_post_head") else 1.0
    if cfg.act == "relu2":
        mlp_bwd_lin = (
            lin_bwd_flops(S * p_t_mlp, Fdim * p_f, D, sub_mlp, dw_m_mlp)
            + lin_bwd_flops(S * p_t_mlp, D, Fdim * p_f, sub_mlp, dw_m_mlp)
        )
    else:
        mlp_bwd_lin = (
            lin_bwd_flops(S * p_t_mlp, Fdim, D, sub_mlp, dw_m_mlp)
            + 2.0 * lin_bwd_flops(S * p_t_mlp, D, Fdim, sub_mlp, dw_m_mlp)
        )

    # Local aux heads (Family F)
    aux_fwd = 0.0
    aux_bwd = 0.0
    if cfg.local_aux_every > 0:
        n_aux = len(range(cfg.local_aux_every - 1, cfg.n_layers - 1, cfg.local_aux_every))
        if cfg.local_aux_dim > 0:
            aux_one = 2.0 * S * D * cfg.local_aux_dim + 2.0 * S * cfg.local_aux_dim * V
        else:
            aux_one = 2.0 * S * D * V
        aux_fwd = n_aux * (aux_one + 5.0 * S * V)
        aux_bwd = n_aux * (2.0 * aux_one + 3.0 * S * V)

    # LM head bwd (honors toksparse, token_sub dW, Family J slice dW, and lazy dW!)
    p_t_head = p_t if cfg.toksparse_scope != "mlp_only_post_head" else 1.0
    lm_dw_m = dw_mult_tok if cfg.stagger_dw_mode == "token_sub" else 1.0
    p_lm_dw_cfg = cfg.attn_dw_slice_p if cfg.lm_dw_slice_p is None else cfg.lm_dw_slice_p
    if cfg.lm_lazy_dw_k > 1:
        lm_dw_m *= 1.0 / float(cfg.lm_lazy_dw_k)
    elif p_lm_dw_cfg < 1.0:
        if cfg.dw_slice_mode == "strided":
            lm_dw_m *= 1.0 / float(max(2, round(1.0 / p_lm_dw_cfg)))
        else:
            lm_dw_m *= min(S, _round_mult(round(S * p_lm_dw_cfg), 128, 128)) / float(S)
    lm_bwd_eff = 2.0 * S * p_t_head * D * V * (1.0 + lm_dw_m) + 3.0 * S * p_t_head * V

    # Quantization / gather / selection overhead FLOPs (honest accounting!)
    overhead = 0.0
    if p_t < 1.0:
        overhead += 2.0 * S * V + S * 20.0
        n_tok_gathers = L_bwd * (
            (4 * D if p_t_wo < 1.0 else 0)
            + (4 * D if p_t_wqkv < 1.0 else 0)
            + (2 * D + (1 if cfg.use_zero_z_relu2 else 2) * Fdim if p_t_mlp < 1.0 else 0)
        )
        overhead += S * p_t * n_tok_gathers
    if p_f < 1.0:
        # Per-channel L2/L1 norm on 1/16 of tokens (+ Taylor grad_x_h if enabled) + index_select
        z_mult = 1.0 if cfg.use_zero_z_relu2 else 2.0
        extra_taylor = (2.0 * (S / 64.0) * D * Fdim) if cfg.neuronsparse_score == "grad_x_h" else 0.0
        overhead += L_bwd * f_mlp_blk * (0.125 * S * p_t_mlp * Fdim + extra_taylor + z_mult * S * p_t_mlp * Fdim * p_f + 2.0 * D * Fdim * p_f)
    if p_h < 1.0:
        # Head L2 norm on 1/16 of tokens (+ Taylor grad if topk_grad) + QKV/out compaction + index_copy
        extra_ht = (2.0 * (S / 64.0) * D * D) if cfg.headsparse_mode in ("topk_grad", "topk_grad_bal") else 0.0
        overhead += L_bwd * f_attn_blk * (0.125 * S * D + extra_ht + 4.0 * S * D * p_h + 4.0 * D * D * p_h)
    if dw_mult_tok < 1.0:
        # Random token gathers for dW
        overhead += L_bwd * dw_mult_tok * S * (4.0 * D * p_h + 2.0 * D + 2.0 * Fdim * p_f) + dw_mult_tok * S * (D + V)
    if dw_m_attn < 1.0:
        extra_norm = (1.5 * S * D) if cfg.dw_slice_mode in ("top_local", "top_local_ht") else 0.0
        overhead += L_bwd * f_attn_blk * (extra_norm + 2.0 * S * dw_m_attn * D)
    if lm_dw_m < 1.0 and cfg.stagger_dw_mode != "token_sub":
        overhead += S * lm_dw_m * D
    if cfg.precision in ("mxfp8_bwd", "mxfp8_all", "mxfp8_smart", "nvfp4_bwd", "nvfp4_sr_bwd", "mxfp8_nvfp4_bwd", "mxfp8_nvfp4_sr_bwd", "mx_dx_nv4sr_dw", "bf16_mx_dx_nv4sr_dw"):
        q_ops_per_elem = 3.0 if ("nvfp4" not in cfg.precision and "nv4" not in cfg.precision) else (8.0 if "sr" in cfg.precision else 5.0)
        q_ops_lm = 3.0 if cfg.lm_bwd_mxfp8 else q_ops_per_elem
        # dX quant: dy (row) + w (trans). dW quant skipped when dw_slice_bf16=True and slice < 1.0!
        a_dw_q = 0.0 if (cfg.dw_slice_bf16 and cfg.attn_lazy_dw_k <= 1 and dw_m_attn < 1.0) else dw_m_attn
        m_dw_q = 0.0 if (cfg.dw_slice_bf16 and dw_m_mlp < 1.0) else dw_m_mlp
        l_dw_q = 0.0 if (cfg.dw_slice_bf16 and cfg.lm_lazy_dw_k <= 1 and lm_dw_m < 1.0 and cfg.stagger_dw_mode != "token_sub") else lm_dw_m
        overhead += L_bwd * q_ops_per_elem * (
            f_attn_blk * (S * p_t_wqkv * (3.0 * D * p_h + a_dw_q * 4.0 * D * p_h) + S * p_t_wo * (D + a_dw_q * 2.0 * D * p_h) + 4 * D * D * p_h)
            + f_mlp_blk * (S * p_t_mlp * (D + Fdim * p_f) * (1.0 + m_dw_q) + 2 * D * Fdim * p_f)
        )
        overhead += q_ops_lm * (S * p_t_head * (V + l_dw_q * (D + V)) + D * V)
        if cfg.precision in ("mxfp8_all", "mxfp8_smart", "mxfp8_nvfp4_bwd", "mxfp8_nvfp4_sr_bwd", "mx_dx_nv4sr_dw"):
            overhead += L_eff * 3.0 * (S * 2 * D + S * (D + Fdim) + 4 * D * D + 2 * D * Fdim)
            overhead += 3.0 * (S * D + D * V)

    bwd_total = (
        L_bwd * (
            f_attn_blk * (attn_bwd_lin + sdpa_bwd_eff)
            + f_mlp_blk * mlp_bwd_lin
            + max(f_attn_blk, f_mlp_blk) * elem_bwd
        )
        + lm_bwd_eff
        + aux_bwd
        + overhead
    )
    fwd_eff = fwd_total + aux_fwd
    return {
        "fwd_flops": fwd_eff,
        "bwd_flops": bwd_total,
        "overhead_flops": overhead,
        "total_flops": fwd_eff + bwd_total,
        "bwd_to_fwd": bwd_total / fwd_eff,
    }
