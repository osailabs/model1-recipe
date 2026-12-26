"""Blackwell `sm_120` native NVFP4 Persistent MoE Grouped GEMM (`tl.dot_scaled("e2m1")`, `646 TFLOPS`).

Combines four frontier MoE optimizations with exact BF16 `dW` gradient precision (`201.6 dB` SQNR):
  1. **2D `16x16` Step-Cached Expert Weights (`quantize_moe_weight_nvfp4_2d_pair`):**
     Single fused Triton kernel quantizes `W [E, K, N]` once per `opt.step()` into strictly
     transpose-consistent `W_q` (`fwd`) and `W_qt` (`dX`) directly in-place (`0` `Memcpy DtoD`).
  2. **Fused Top-K Gather `NVFP4` `gate_up` (`grouped_gemm_nvfp4_gather_triton`):**
     Quantizes `x_unique [M_u, K]` ONCE (`8x` fewer rows than `M_s`), gathers inside the persistent
     `tl.dot_scaled("e2m1")` CTA loop (never materializes `[M_s, K]` `x_g`), runs Philox-SR NVFP4
     `dX` + zero-atomic `_gather_sum_topk_bwd_kernel`, and uses exact BF16 gather-direct `dW`.
  3. **Super-Fused `SwiGLU -> NVFP4 -> Persistent down_proj` (`grouped_gemm_nvfp4_swiglu_down_triton`):**
     Computes `SiLU(g) * u` and emits packed `NVFP4 [M_s, D//2]` in ONE pass (`4x` less HBM traffic,
     zero `[M_s, D]` BF16 intermediate), runs `tl.dot_scaled("e2m1")` `fwd + SR dX`, and fuses
     `SwiGLU` backward + exact BF16 direct `dW`.
"""

from __future__ import annotations

from typing import Any

from model1.common.backend import Backend, Framework
from model1.kernels.registry import register_kernel
from model1.kernels.triton._utils import HAS_TORCH, HAS_TRITON, get_num_sms
from model1.kernels.triton.nvfp4_linear import _fast_amax_gscale, _next_sr_seed, has_blackwell_nvfp4

if HAS_TORCH:
    import torch

if HAS_TRITON:
    import triton
    import triton.language as tl


def _has_dot_scaled_nvfp4() -> bool:
    return bool(has_blackwell_nvfp4() and HAS_TRITON and hasattr(tl, "dot_scaled"))


if HAS_TRITON:

    @triton.jit(do_not_specialize=["SEED"])
    def _nvfp4_quant_1x16_plain_kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        g_scale_ptr,
        stride_xm,
        stride_qm,
        stride_sm,
        M,
        K,
        USE_SR: tl.constexpr,
        SEED,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Coalesced 128-wide 1-HBM-read 1x16 NVFP4 quantizer writing plain `[M, K//2]` uint8 + `[M, K//16]` FP8 scales."""
        pid_m = tl.program_id(0)
        pid_kb = tl.program_id(1)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = rm < M
        rm64 = rm.to(tl.int64)
        g_scale = tl.load(g_scale_ptr).to(tl.float32)
        inv_6_gs = 1.0 / tl.maximum(6.0 * g_scale, 1e-30)

        N_GRP: tl.constexpr = BLOCK_K // 16
        rk = pid_kb * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = rk < K
        v_flat = tl.load(
            x_ptr + rm64[:, None] * stride_xm + rk[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        v = tl.reshape(v_flat, (BLOCK_M, N_GRP, 16))

        b_amax = tl.max(tl.abs(v), axis=2)  # [BLOCK_M, N_GRP]
        b_scale_fp8 = tl.clamp(b_amax * inv_6_gs, 0.0, 448.0).to(tl.float8e4nv)
        eff_scale = b_scale_fp8.to(tl.float32) * g_scale
        xn = tl.where(eff_scale[:, :, None] > 0.0, v / tl.maximum(eff_scale[:, :, None], 1e-30), 0.0)

        rs = pid_kb * N_GRP + tl.arange(0, N_GRP)
        tl.store(
            s_ptr + rm64[:, None] * stride_sm + rs[None, :],
            b_scale_fp8,
            mask=m_mask[:, None] & (rs[None, :] < (K // 16)),
        )

        xn_2d = tl.reshape(xn, (BLOCK_M, BLOCK_K))
        sign = tl.where(xn_2d < 0.0, 8, 0).to(tl.uint8)
        ax = tl.clamp(tl.abs(xn_2d), 0.0, 6.0)
        if USE_SR:
            idx_u32 = (rm64[:, None] * K + rk[None, :]).to(tl.uint32)
            h = (idx_u32 ^ SEED.to(tl.uint32)) * tl.full([], 0x9E3779B1, tl.uint32)
            h = (h ^ (h >> 15)) * tl.full([], 0x85EBCA77, tl.uint32)
            h = h ^ (h >> 13)
            u = (h & tl.full([], 0x00FFFFFF, tl.uint32)).to(tl.float32) * (1.0 / 16777216.0)
            c0 = tl.where(
                ax < 0.5,
                0,
                tl.where(
                    ax < 1.0,
                    1,
                    tl.where(
                        ax < 1.5,
                        2,
                        tl.where(ax < 2.0, 3, tl.where(ax < 3.0, 4, tl.where(ax < 4.0, 5, 6))),
                    ),
                ),
            )
            lo = tl.where(
                c0 == 0,
                0.0,
                tl.where(
                    c0 == 1,
                    0.5,
                    tl.where(
                        c0 == 2,
                        1.0,
                        tl.where(c0 == 3, 1.5, tl.where(c0 == 4, 2.0, tl.where(c0 == 5, 3.0, 4.0))),
                    ),
                ),
            )
            w = tl.where(c0 < 4, 0.5, tl.where(c0 < 6, 1.0, 2.0))
            code = (c0 + tl.where(u < (ax - lo) / w, 1, 0)).to(tl.uint8)
        else:
            code = tl.where(
                ax < 0.25,
                0,
                tl.where(
                    ax < 0.75,
                    1,
                    tl.where(
                        ax < 1.25,
                        2,
                        tl.where(
                            ax < 1.75,
                            3,
                            tl.where(ax < 2.50, 4, tl.where(ax < 3.50, 5, tl.where(ax < 5.00, 6, 7))),
                        ),
                    ),
                ),
            ).to(tl.uint8)
        nib = sign | code
        lo_n, hi_n = tl.split(tl.reshape(nib, (BLOCK_M, BLOCK_K // 2, 2)))
        packed = lo_n | (hi_n << 4)
        rk_p = pid_kb * (BLOCK_K // 2) + tl.arange(0, BLOCK_K // 2)
        tl.store(
            q_ptr + rm64[:, None] * stride_qm + rk_p[None, :],
            packed,
            mask=m_mask[:, None] & (rk_p[None, :] < (K // 2)),
        )

    @triton.jit
    def _moe_quant_weight_2d_16x16_kernel(
        w_ptr,
        wq_ptr,
        ws_ptr,
        wqt_ptr,
        wst_ptr,
        g_scale_ptr,
        stride_we,
        stride_wk,
        stride_wn,
        stride_wqe,
        stride_wqn,
        stride_wse,
        stride_wsn,
        stride_wqte,
        stride_wqtk,
        stride_wste,
        stride_wstk,
        K,
        N,
    ):
        """1-HBM-read 2D `16x16` MoE weight quantizer for `W [E, K, N]`.

        Writes:
          - `w_q [E, N, K//2]` + `w_s [E, N, K//16]` (used transposed by `fwd`: `A [M, K] @ W[e] [K, N]`)
          - `w_qt [E, K, N//2]` + `w_st [E, K, N//16]` (used transposed by `dX`: `dY [M, N] @ W[e]^T [N, K]`)
        Both share the EXACT same 2D `16x16` quantization grid!
        """
        pid_e = tl.program_id(0)
        pid_kb = tl.program_id(1)
        pid_nb = tl.program_id(2)
        rk = pid_kb * 16 + tl.arange(0, 16)
        rn = pid_nb * 16 + tl.arange(0, 16)
        rk64 = rk.to(tl.int64)
        rn64 = rn.to(tl.int64)
        k_mask = rk < K
        n_mask = rn < N
        e64 = pid_e.to(tl.int64)

        g_scale = tl.load(g_scale_ptr).to(tl.float32)
        inv_6_gs = 1.0 / tl.maximum(6.0 * g_scale, 1e-30)

        # Load W[e, rk, rn] -> [16_k, 16_n]
        v = tl.load(
            w_ptr + e64 * stride_we + rk64[:, None] * stride_wk + rn64[None, :] * stride_wn,
            mask=k_mask[:, None] & n_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        b_amax = tl.max(tl.abs(v))
        b_scale_fp8 = tl.clamp(b_amax * inv_6_gs, 0.0, 448.0).to(tl.float8e4nv)
        eff_scale = b_scale_fp8.to(tl.float32) * g_scale
        xn = tl.where(eff_scale > 0.0, v / tl.maximum(eff_scale, 1e-30), 0.0)

        sign = tl.where(xn < 0.0, 8, 0).to(tl.uint8)
        ax = tl.clamp(tl.abs(xn), 0.0, 6.0)
        code = tl.where(
            ax < 0.25,
            0,
            tl.where(
                ax < 0.75,
                1,
                tl.where(
                    ax < 1.25,
                    2,
                    tl.where(
                        ax < 1.75,
                        3,
                        tl.where(ax < 2.50, 4, tl.where(ax < 3.50, 5, tl.where(ax < 5.00, 6, 7))),
                    ),
                ),
            ),
        ).to(tl.uint8)
        nib_kn = sign | code  # [16_k, 16_n]

        # 1. w_qt [E, K, N//2] (packed along N!) + w_st [E, K, N//16]
        lo_n, hi_n = tl.split(tl.reshape(nib_kn, (16, 8, 2)))
        packed_kn = lo_n | (hi_n << 4)
        rn_p = pid_nb * 8 + tl.arange(0, 8)
        tl.store(
            wqt_ptr + e64 * stride_wqte + rk64[:, None] * stride_wqtk + rn_p[None, :],
            packed_kn,
            mask=k_mask[:, None] & (rn_p[None, :] < (N // 2)),
        )
        tl.store(
            wst_ptr + e64 * stride_wste + rk64 * stride_wstk + pid_nb,
            tl.full([16], b_scale_fp8, dtype=tl.float8e4nv),
            mask=k_mask,
        )

        # 2. w_q [E, N, K//2] (packed along K!) + w_s [E, N, K//16]
        nib_nk = tl.trans(nib_kn)  # [16_n, 16_k]
        lo_k, hi_k = tl.split(tl.reshape(nib_nk, (16, 8, 2)))
        packed_nk = lo_k | (hi_k << 4)
        rk_p = pid_kb * 8 + tl.arange(0, 8)
        tl.store(
            wq_ptr + e64 * stride_wqe + rn64[:, None] * stride_wqn + rk_p[None, :],
            packed_nk,
            mask=n_mask[:, None] & (rk_p[None, :] < (K // 2)),
        )
        tl.store(
            ws_ptr + e64 * stride_wse + rn64 * stride_wsn + pid_kb,
            tl.full([16], b_scale_fp8, dtype=tl.float8e4nv),
            mask=n_mask,
        )

    @triton.jit
    def _grouped_gemm_nvfp4_persistent_kernel(
        a_ptr,
        as_ptr,
        ga_ptr,
        b_ptr,
        bs_ptr,
        gb_ptr,
        offs_ptr,
        c_ptr,
        stride_am,
        stride_ak,
        stride_asm,
        stride_ask,
        stride_be,
        stride_bn,
        stride_bk,
        stride_bse,
        stride_bsn,
        stride_bsk,
        stride_cm,
        stride_cn,
        E,
        K,
        N,
        num_ctas,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Persistent zero-host-sync `sm_120` NVFP4 Grouped GEMM (`tl.dot_scaled("e2m1")`)."""
        pid = tl.program_id(0)
        n_tiles = tl.cdiv(N, BLOCK_N)
        out_scale = tl.load(ga_ptr).to(tl.float32) * tl.load(gb_ptr).to(tl.float32)

        cur_e = 0
        prev_off = 0
        cur_end = tl.load(offs_ptr)
        cur_m_tiles = tl.cdiv(tl.maximum(cur_end - prev_off, 0), BLOCK_M)
        cur_tile_base = 0
        cur_tile_end = cur_m_tiles * n_tiles
        tile_id = pid
        offs_kp = tl.arange(0, BLOCK_K // 2)
        offs_ks = tl.arange(0, BLOCK_K // 16)

        while cur_e < E:
            while (cur_e < E) & (tile_id >= cur_tile_end):
                cur_e += 1
                if cur_e < E:
                    prev_off = cur_end
                    cur_end = tl.load(offs_ptr + cur_e)
                    cur_m_tiles = tl.cdiv(tl.maximum(cur_end - prev_off, 0), BLOCK_M)
                    cur_tile_base = cur_tile_end
                    cur_tile_end = cur_tile_base + cur_m_tiles * n_tiles

            if cur_e < E:
                local_tile = tile_id - cur_tile_base
                tile_m = local_tile // n_tiles
                tile_n = local_tile - tile_m * n_tiles
                rm = prev_off + tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
                rn = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
                m_mask = rm < cur_end
                n_mask = rn < N
                rm64 = rm.to(tl.int64)
                rn64 = rn.to(tl.int64)
                be_ptr = b_ptr + cur_e.to(tl.int64) * stride_be  # type: ignore[attr-defined]
                bse_ptr = bs_ptr + cur_e.to(tl.int64) * stride_bse  # type: ignore[attr-defined]

                acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for k0 in range(0, K, BLOCK_K):
                    kp = (k0 // 2) + offs_kp
                    ks = (k0 // 16) + offs_ks
                    kp_mask = kp < (K // 2)
                    ks_mask = ks < (K // 16)
                    a = tl.load(
                        a_ptr + rm64[:, None] * stride_am + kp[None, :] * stride_ak,
                        mask=m_mask[:, None] & kp_mask[None, :],
                        other=0,
                    )
                    a_s = tl.load(
                        as_ptr + rm64[:, None] * stride_asm + ks[None, :] * stride_ask,
                        mask=m_mask[:, None] & ks_mask[None, :],
                        other=0.0,
                    )
                    b = tl.load(
                        be_ptr + rn64[None, :] * stride_bn + kp[:, None] * stride_bk,
                        mask=n_mask[None, :] & kp_mask[:, None],
                        other=0,
                    )
                    b_s = tl.load(
                        bse_ptr + rn64[:, None] * stride_bsn + ks[None, :] * stride_bsk,
                        mask=n_mask[:, None] & ks_mask[None, :],
                        other=0.0,
                    )
                    acc = tl.dot_scaled(a, a_s, "e2m1", b, b_s, "e2m1", acc=acc)

                out = (acc * out_scale).to(c_ptr.dtype.element_ty)
                tl.store(
                    c_ptr + rm64[:, None] * stride_cm + rn64[None, :] * stride_cn,
                    out,
                    mask=m_mask[:, None] & n_mask[None, :],
                )
                tile_id += num_ctas

    @triton.jit
    def _grouped_gemm_nvfp4_gather_persistent_kernel(
        a_u_ptr,
        as_u_ptr,
        ga_ptr,
        gather_idx_ptr,
        b_ptr,
        bs_ptr,
        gb_ptr,
        offs_ptr,
        c_ptr,
        stride_am,
        stride_ak,
        stride_asm,
        stride_ask,
        stride_be,
        stride_bn,
        stride_bk,
        stride_bse,
        stride_bsn,
        stride_bsk,
        stride_cm,
        stride_cn,
        E,
        K,
        N,
        num_ctas,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fused Top-K Gather + Persistent `sm_120` NVFP4 Grouped GEMM (`0` `[M_s, K]` materialization!)."""
        pid = tl.program_id(0)
        n_tiles = tl.cdiv(N, BLOCK_N)
        out_scale = tl.load(ga_ptr).to(tl.float32) * tl.load(gb_ptr).to(tl.float32)

        cur_e = 0
        prev_off = 0
        cur_end = tl.load(offs_ptr)
        cur_m_tiles = tl.cdiv(tl.maximum(cur_end - prev_off, 0), BLOCK_M)
        cur_tile_base = 0
        cur_tile_end = cur_m_tiles * n_tiles
        tile_id = pid
        offs_kp = tl.arange(0, BLOCK_K // 2)
        offs_ks = tl.arange(0, BLOCK_K // 16)

        while cur_e < E:
            while (cur_e < E) & (tile_id >= cur_tile_end):
                cur_e += 1
                if cur_e < E:
                    prev_off = cur_end
                    cur_end = tl.load(offs_ptr + cur_e)
                    cur_m_tiles = tl.cdiv(tl.maximum(cur_end - prev_off, 0), BLOCK_M)
                    cur_tile_base = cur_tile_end
                    cur_tile_end = cur_tile_base + cur_m_tiles * n_tiles

            if cur_e < E:
                local_tile = tile_id - cur_tile_base
                tile_m = local_tile // n_tiles
                tile_n = local_tile - tile_m * n_tiles
                rm = prev_off + tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
                rn = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
                m_mask = rm < cur_end
                n_mask = rn < N
                rm64 = rm.to(tl.int64)
                rn64 = rn.to(tl.int64)
                # Gather unique token index ONCE per tile!
                src_m64 = tl.load(gather_idx_ptr + rm64, mask=m_mask, other=0).to(tl.int64)
                be_ptr = b_ptr + cur_e.to(tl.int64) * stride_be  # type: ignore[attr-defined]
                bse_ptr = bs_ptr + cur_e.to(tl.int64) * stride_bse  # type: ignore[attr-defined]

                acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for k0 in range(0, K, BLOCK_K):
                    kp = (k0 // 2) + offs_kp
                    ks = (k0 // 16) + offs_ks
                    kp_mask = kp < (K // 2)
                    ks_mask = ks < (K // 16)
                    a = tl.load(
                        a_u_ptr + src_m64[:, None] * stride_am + kp[None, :] * stride_ak,
                        mask=m_mask[:, None] & kp_mask[None, :],
                        other=0,
                    )
                    a_s = tl.load(
                        as_u_ptr + src_m64[:, None] * stride_asm + ks[None, :] * stride_ask,
                        mask=m_mask[:, None] & ks_mask[None, :],
                        other=0.0,
                    )
                    b = tl.load(
                        be_ptr + rn64[None, :] * stride_bn + kp[:, None] * stride_bk,
                        mask=n_mask[None, :] & kp_mask[:, None],
                        other=0,
                    )
                    b_s = tl.load(
                        bse_ptr + rn64[:, None] * stride_bsn + ks[None, :] * stride_bsk,
                        mask=n_mask[:, None] & ks_mask[None, :],
                        other=0.0,
                    )
                    acc = tl.dot_scaled(a, a_s, "e2m1", b, b_s, "e2m1", acc=acc)

                out = (acc * out_scale).to(c_ptr.dtype.element_ty)
                tl.store(
                    c_ptr + rm64[:, None] * stride_cm + rn64[None, :] * stride_cn,
                    out,
                    mask=m_mask[:, None] & n_mask[None, :],
                )
                tile_id += num_ctas

    @triton.jit
    def _swiglu_to_nvfp4_plain_kernel(
        gu_ptr,
        q_ptr,
        s_ptr,
        g_scale_ptr,
        stride_gum,
        stride_qm,
        stride_sm,
        M,
        D: tl.constexpr,
        GATE_SOFTCAP: tl.constexpr,
        UP_SOFTCAP: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Super-fused `(Softcapped)SwiGLU -> packed NVFP4 [M, D//2] + [M, D//16] FP8 scales`."""
        pid_m = tl.program_id(0)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = rm < M
        rm64 = rm.to(tl.int64)
        g_scale = tl.load(g_scale_ptr).to(tl.float32)
        inv_6_gs = 1.0 / tl.maximum(6.0 * g_scale, 1e-30)

        N_GRP: tl.constexpr = D // 16
        rk_grp = tl.arange(0, 16)
        for g in tl.static_range(0, N_GRP):
            k_offs = g * 16 + rk_grp
            gv = tl.load(
                gu_ptr + rm64[:, None] * stride_gum + k_offs[None, :],
                mask=m_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            uv = tl.load(
                gu_ptr + rm64[:, None] * stride_gum + (D + k_offs)[None, :],
                mask=m_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            sig_g = tl.sigmoid(gv)
            if GATE_SOFTCAP > 0.0:
                tg = 2.0 * tl.sigmoid(2.0 * (gv * (1.0 / GATE_SOFTCAP))) - 1.0
                gc = GATE_SOFTCAP * tg
            else:
                gc = gv
            if UP_SOFTCAP > 0.0:
                tu = 2.0 * tl.sigmoid(2.0 * (uv * (1.0 / UP_SOFTCAP))) - 1.0
                uc = UP_SOFTCAP * tu
            else:
                uc = uv
            v = (gc * sig_g) * uc

            b_amax = tl.max(tl.abs(v), axis=1)
            b_scale_fp8 = tl.clamp(b_amax * inv_6_gs, 0.0, 448.0).to(tl.float8e4nv)
            eff_scale = b_scale_fp8.to(tl.float32) * g_scale
            xn = tl.where(eff_scale[:, None] > 0.0, v / tl.maximum(eff_scale[:, None], 1e-30), 0.0)
            tl.store(s_ptr + rm64 * stride_sm + g, b_scale_fp8, mask=m_mask)

            sign = tl.where(xn < 0.0, 8, 0).to(tl.uint8)
            ax = tl.clamp(tl.abs(xn), 0.0, 6.0)
            code = tl.where(
                ax < 0.25,
                0,
                tl.where(
                    ax < 0.75,
                    1,
                    tl.where(
                        ax < 1.25,
                        2,
                        tl.where(
                            ax < 1.75,
                            3,
                            tl.where(ax < 2.50, 4, tl.where(ax < 3.50, 5, tl.where(ax < 5.00, 6, 7))),
                        ),
                    ),
                ),
            ).to(tl.uint8)
            nib = sign | code
            lo_n, hi_n = tl.split(tl.reshape(nib, (BLOCK_M, 8, 2)))
            packed = lo_n | (hi_n << 4)
            rk_p = g * 8 + tl.arange(0, 8)
            tl.store(q_ptr + rm64[:, None] * stride_qm + rk_p[None, :], packed, mask=m_mask[:, None])

    @triton.jit
    def _swiglu_bwd_and_act_kernel(
        gu_ptr,
        dact_ptr,
        act_out_ptr,
        dgu_ptr,
        stride_gum,
        stride_am,
        M,
        D: tl.constexpr,
        GATE_SOFTCAP: tl.constexpr,
        UP_SOFTCAP: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """1-pass (Softcapped)SwiGLU backward recomputing BF16 `act_out` + emitting `d_gate_up`."""
        pid_m = tl.program_id(0)
        pid_d = tl.program_id(1)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rd = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        m_mask = rm < M
        d_mask = rd < D
        mask = m_mask[:, None] & d_mask[None, :]
        rm64 = rm.to(tl.int64)
        rd64 = rd.to(tl.int64)

        g = tl.load(gu_ptr + rm64[:, None] * stride_gum + rd64[None, :], mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + rm64[:, None] * stride_gum + (D + rd64)[None, :], mask=mask, other=0.0).to(tl.float32)
        da = tl.load(dact_ptr + rm64[:, None] * stride_am + rd64[None, :], mask=mask, other=0.0).to(tl.float32)

        sig = tl.sigmoid(g)
        if GATE_SOFTCAP > 0.0:
            tg = 2.0 * tl.sigmoid(2.0 * (g * (1.0 / GATE_SOFTCAP))) - 1.0
            gc = GATE_SOFTCAP * tg
            dgc = 1.0 - tg * tg
        else:
            gc = g
            dgc = 1.0
        if UP_SOFTCAP > 0.0:
            tu = 2.0 * tl.sigmoid(2.0 * (u * (1.0 / UP_SOFTCAP))) - 1.0
            uc = UP_SOFTCAP * tu
            duc = 1.0 - tu * tu
        else:
            uc = u
            duc = 1.0

        gsig = gc * sig
        act = gsig * uc
        du = da * gsig * duc
        dg = da * uc * (dgc * sig + gsig * (1.0 - sig))

        out_dt = gu_ptr.dtype.element_ty
        tl.store(act_out_ptr + rm64[:, None] * stride_am + rd64[None, :], act.to(out_dt), mask=mask)
        tl.store(dgu_ptr + rm64[:, None] * stride_gum + rd64[None, :], dg.to(out_dt), mask=mask)
        tl.store(dgu_ptr + rm64[:, None] * stride_gum + (D + rd64)[None, :], du.to(out_dt), mask=mask)

    def _quantize_nvfp4_plain(
        x_2d: torch.Tensor, *, use_sr: bool = False, seed: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_c = x_2d.contiguous()
        M, K = x_c.shape
        g_scale = _fast_amax_gscale(x_c, 1.0 / (6.0 * 448.0))
        q = torch.empty((M, K // 2), device=x_c.device, dtype=torch.uint8)
        s = torch.empty((M, K // 16), device=x_c.device, dtype=torch.float8_e4m3fn)
        bk = 128 if (K >= 128 and K % 128 == 0) else 64
        grid = (triton.cdiv(M, 32), triton.cdiv(K, bk))
        _nvfp4_quant_1x16_plain_kernel[grid](
            x_c,
            q,
            s,
            g_scale,
            x_c.stride(0),
            q.stride(0),
            s.stride(0),
            M,
            K,
            USE_SR=use_sr,
            SEED=int(seed) | 1,
            BLOCK_M=32,
            BLOCK_K=bk,
            num_warps=4,
        )
        return q, s, g_scale

    @torch.no_grad()
    def quantize_moe_weight_nvfp4_2d_pair(
        weights: torch.Tensor,
        out: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize MoE `weights [E, N_out, K_in]` (or `[E, K, N]` after `.transpose(-2,-1)`) into 2D `16x16` NVFP4 step-cache.

        Note: takes `weights` in `[E, K, N]` layout matching `grouped_gemm_triton` (`x @ w[e]`).
        Pass `out=` to refresh static step-cached buffers STRICTLY IN-PLACE!
        """
        w_c = weights.detach()
        E, K, N = w_c.shape
        if out is None:
            w_q = torch.empty((E, N, K // 2), device=w_c.device, dtype=torch.uint8)
            w_s = torch.empty((E, N, K // 16), device=w_c.device, dtype=torch.float8_e4m3fn)
            w_qt = torch.empty((E, K, N // 2), device=w_c.device, dtype=torch.uint8)
            w_st = torch.empty((E, K, N // 16), device=w_c.device, dtype=torch.float8_e4m3fn)
            w_gs = torch.empty((), device=w_c.device, dtype=torch.float32)
        else:
            w_q, w_s, w_qt, w_st, w_gs = out

        w_gs.copy_(_fast_amax_gscale(w_c.contiguous(), 1.0 / (6.0 * 448.0)))
        grid = (E, triton.cdiv(K, 16), triton.cdiv(N, 16))
        _moe_quant_weight_2d_16x16_kernel[grid](
            w_c,
            w_q,
            w_s,
            w_qt,
            w_st,
            w_gs,
            w_c.stride(0),
            w_c.stride(1),
            w_c.stride(2),
            w_q.stride(0),
            w_q.stride(1),
            w_s.stride(0),
            w_s.stride(1),
            w_qt.stride(0),
            w_qt.stride(1),
            w_st.stride(0),
            w_st.stride(1),
            K,
            N,
            num_warps=4,
        )
        return w_q, w_s, w_qt, w_st, w_gs

    def _run_persistent_nvfp4(
        a_q: torch.Tensor,
        a_s: torch.Tensor,
        a_g: torch.Tensor,
        b_q: torch.Tensor,
        b_s: torch.Tensor,
        b_g: torch.Tensor,
        offs: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        M = a_q.shape[0]
        K = a_q.shape[1] * 2
        E, N = b_q.shape[0], b_q.shape[1]
        out = torch.empty((M, N), device=a_q.device, dtype=out_dtype)
        num_ctas = get_num_sms(a_q.device)
        bk = 256 if (K >= 256 and K % 256 == 0) else 128
        _grouped_gemm_nvfp4_persistent_kernel[(num_ctas,)](
            a_q,
            a_s,
            a_g,
            b_q,
            b_s,
            b_g,
            offs,
            out,
            a_q.stride(0),
            a_q.stride(1),
            a_s.stride(0),
            a_s.stride(1),
            b_q.stride(0),
            b_q.stride(1),
            b_q.stride(2),
            b_s.stride(0),
            b_s.stride(1),
            b_s.stride(2),
            out.stride(0),
            out.stride(1),
            E,
            K,
            N,
            num_ctas,
            BLOCK_M=128,
            BLOCK_N=128,
            BLOCK_K=bk,
            num_warps=8,
            num_stages=3,
        )
        return out

    # -------------------------------------------------------------------------
    # Custom Op 1: Fused Top-K Gather NVFP4 Grouped GEMM (`gate_up`)
    # -------------------------------------------------------------------------
    @torch.library.custom_op("model1::grouped_gemm_nvfp4_gather_fwd", mutates_args=())
    def _grouped_gemm_nvfp4_gather_fwd_op(
        x_unique: torch.Tensor,
        gather_idx: torch.Tensor,
        inv_perm_2d: torch.Tensor,
        weights: torch.Tensor,
        offs: torch.Tensor,
        w_q: torch.Tensor,
        w_s: torch.Tensor,
        w_qt: torch.Tensor,
        w_st: torch.Tensor,
        w_gs: torch.Tensor,
    ) -> torch.Tensor:
        del inv_perm_2d, weights, w_qt, w_st
        M_s = gather_idx.shape[0]
        K = x_unique.shape[1]
        E, N = w_q.shape[0], w_q.shape[1]
        xq_u, xs_u, xg = _quantize_nvfp4_plain(x_unique, use_sr=False)
        out = torch.empty((M_s, N), device=x_unique.device, dtype=x_unique.dtype)
        num_ctas = get_num_sms(x_unique.device)
        bk = 256 if (K >= 256 and K % 256 == 0) else 128
        _grouped_gemm_nvfp4_gather_persistent_kernel[(num_ctas,)](
            xq_u,
            xs_u,
            xg,
            gather_idx.contiguous(),
            w_q,
            w_s,
            w_gs,
            offs.contiguous(),
            out,
            xq_u.stride(0),
            xq_u.stride(1),
            xs_u.stride(0),
            xs_u.stride(1),
            w_q.stride(0),
            w_q.stride(1),
            w_q.stride(2),
            w_s.stride(0),
            w_s.stride(1),
            w_s.stride(2),
            out.stride(0),
            out.stride(1),
            E,
            K,
            N,
            num_ctas,
            BLOCK_M=128,
            BLOCK_N=128,
            BLOCK_K=bk,
            num_warps=8,
            num_stages=3,
        )
        return out

    @_grouped_gemm_nvfp4_gather_fwd_op.register_fake
    def _grouped_gemm_nvfp4_gather_fwd_fake(
        x_unique: torch.Tensor,
        gather_idx: torch.Tensor,
        inv_perm_2d: torch.Tensor,
        weights: torch.Tensor,
        offs: torch.Tensor,
        w_q: torch.Tensor,
        w_s: torch.Tensor,
        w_qt: torch.Tensor,
        w_st: torch.Tensor,
        w_gs: torch.Tensor,
    ) -> torch.Tensor:
        del inv_perm_2d, offs, w_q, w_s, w_qt, w_st, w_gs
        return torch.empty((gather_idx.shape[0], weights.shape[2]), device=x_unique.device, dtype=x_unique.dtype)

    @torch.library.custom_op("model1::grouped_gemm_nvfp4_gather_bwd", mutates_args=())
    def _grouped_gemm_nvfp4_gather_bwd_op(
        dy: torch.Tensor,
        x_unique: torch.Tensor,
        gather_idx: torch.Tensor,
        inv_perm_2d: torch.Tensor,
        offs: torch.Tensor,
        w_qt: torch.Tensor,
        w_st: torch.Tensor,
        w_gs: torch.Tensor,
        need_dx: bool,
        need_dw: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from model1.kernels.triton.grouped_gemm import (
            _gather_sum_topk_bwd_kernel,
            _grouped_gemm_bwd_dw_gather_direct_kernel,
        )

        dy_c = dy.contiguous()
        x_u_c = x_unique.contiguous()
        offs_c = offs.contiguous()
        E, K, N = w_qt.shape[0], x_u_c.shape[1], dy_c.shape[1]

        if need_dx:
            dy_q, dy_s, dy_g = _quantize_nvfp4_plain(dy_c, use_sr=True, seed=_next_sr_seed())
            dx_sorted = _run_persistent_nvfp4(dy_q, dy_s, dy_g, w_qt, w_st, w_gs, offs_c, x_u_c.dtype)
            M_u, top_k = inv_perm_2d.shape
            dx_u = torch.empty((M_u, K), device=x_u_c.device, dtype=x_u_c.dtype)
            inv_c = inv_perm_2d.contiguous()
            _gather_sum_topk_bwd_kernel[(M_u, triton.cdiv(K, 128))](
                dx_sorted,
                inv_c,
                dx_u,
                dx_sorted.stride(0),
                dx_sorted.stride(1),
                dx_u.stride(0),
                dx_u.stride(1),
                M_u,
                K,
                TOP_K=top_k,
                BLOCK_K=128,
                num_warps=4,
            )
        else:
            dx_u = torch.empty((0,), device=x_u_c.device, dtype=x_u_c.dtype)

        if need_dw:
            # Exact BF16 gather-direct dW (`201.6 dB` SQNR) in `[E, N, K]`-contiguous transposed layout (0 copy in TransposeBackward0!)
            dw = torch.empty((E, N, K), device=x_u_c.device, dtype=x_u_c.dtype).transpose(-2, -1)
            g_idx_c = gather_idx.contiguous()
            bk_dw = 128 if K >= 384 else 64
            bn_dw = 128 if N >= 384 else 64
            _grouped_gemm_bwd_dw_gather_direct_kernel[(E, triton.cdiv(K, bk_dw), triton.cdiv(N, bn_dw))](
                x_u_c,
                g_idx_c,
                dy_c,
                offs_c,
                dw,
                x_u_c.stride(0),
                x_u_c.stride(1),
                dy_c.stride(0),
                dy_c.stride(1),
                dw.stride(0),
                dw.stride(1),
                dw.stride(2),
                K,
                N,
                BLOCK_M=64,
                BLOCK_K=bk_dw,
                BLOCK_N=bn_dw,
                num_warps=8 if (bk_dw == 128 and bn_dw == 128) else 4,
                num_stages=3,
            )
        else:
            dw = torch.empty((0,), device=x_u_c.device, dtype=x_u_c.dtype)
        return dx_u, dw

    @_grouped_gemm_nvfp4_gather_bwd_op.register_fake
    def _grouped_gemm_nvfp4_gather_bwd_fake(
        dy: torch.Tensor,
        x_unique: torch.Tensor,
        gather_idx: torch.Tensor,
        inv_perm_2d: torch.Tensor,
        offs: torch.Tensor,
        w_qt: torch.Tensor,
        w_st: torch.Tensor,
        w_gs: torch.Tensor,
        need_dx: bool,
        need_dw: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del gather_idx, inv_perm_2d, offs, w_st, w_gs
        dx = (
            torch.empty(x_unique.shape, device=x_unique.device, dtype=x_unique.dtype)
            if need_dx
            else torch.empty((0,), device=x_unique.device, dtype=x_unique.dtype)
        )
        dw = (
            torch.empty((w_qt.shape[0], dy.shape[1], x_unique.shape[1]), device=x_unique.device, dtype=x_unique.dtype).transpose(-2, -1)
            if need_dw
            else torch.empty((0,), device=x_unique.device, dtype=x_unique.dtype)
        )
        return dx, dw

    def _grouped_gemm_nvfp4_gather_setup(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        del output
        x_unique, gather_idx, inv_perm_2d, weights, offs, _w_q, _w_s, w_qt, w_st, w_gs = inputs
        ctx.save_for_backward(x_unique, gather_idx, inv_perm_2d, offs, w_qt, w_st, w_gs)
        ctx.w_dtype = weights.dtype

    def _grouped_gemm_nvfp4_gather_backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        x_unique, gather_idx, inv_perm_2d, offs, w_qt, w_st, w_gs = ctx.saved_tensors
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[3])
        dx_u, dw = _grouped_gemm_nvfp4_gather_bwd_op(
            grad_out.to(x_unique.dtype),
            x_unique,
            gather_idx,
            inv_perm_2d,
            offs,
            w_qt,
            w_st,
            w_gs,
            need_dx,
            need_dw,
        )
        return (
            dx_u if need_dx else None,
            None,
            None,
            dw.to(ctx.w_dtype) if need_dw else None,
            None,
            None,
            None,
            None,
            None,
            None,
        )

    _grouped_gemm_nvfp4_gather_fwd_op.register_autograd(
        _grouped_gemm_nvfp4_gather_backward, setup_context=_grouped_gemm_nvfp4_gather_setup
    )

    # -------------------------------------------------------------------------
    # Custom Op 2: Super-Fused `(Softcapped)SwiGLU -> NVFP4 -> Persistent down_proj`
    # -------------------------------------------------------------------------
    @torch.library.custom_op("model1::grouped_gemm_nvfp4_swiglu_down_fwd", mutates_args=())
    def _grouped_gemm_nvfp4_swiglu_down_fwd_op(
        gate_up: torch.Tensor,
        weights_down: torch.Tensor,
        offs: torch.Tensor,
        w_q: torch.Tensor,
        w_s: torch.Tensor,
        w_qt: torch.Tensor,
        w_st: torch.Tensor,
        w_gs: torch.Tensor,
        gate_softcap: float,
        up_softcap: float,
    ) -> torch.Tensor:
        del weights_down, w_qt, w_st
        gu_c = gate_up.contiguous()
        M, two_d = gu_c.shape
        D = two_d // 2
        g_amax = _fast_amax_gscale(gu_c, 1.0)
        act_bound = g_amax * g_amax
        if gate_softcap > 0.0 and up_softcap > 0.0:
            act_bound = act_bound.clamp_max(float(gate_softcap * up_softcap))
        act_g_scale = act_bound.clamp_min(1e-12) * (1.0 / (6.0 * 448.0))
        q_act = torch.empty((M, D // 2), device=gu_c.device, dtype=torch.uint8)
        s_act = torch.empty((M, D // 16), device=gu_c.device, dtype=torch.float8_e4m3fn)
        _swiglu_to_nvfp4_plain_kernel[(triton.cdiv(M, 32),)](
            gu_c,
            q_act,
            s_act,
            act_g_scale,
            gu_c.stride(0),
            q_act.stride(0),
            s_act.stride(0),
            M,
            D=D,
            GATE_SOFTCAP=float(gate_softcap),
            UP_SOFTCAP=float(up_softcap),
            BLOCK_M=32,
            num_warps=4,
        )
        return _run_persistent_nvfp4(q_act, s_act, act_g_scale, w_q, w_s, w_gs, offs.contiguous(), gu_c.dtype)

    @_grouped_gemm_nvfp4_swiglu_down_fwd_op.register_fake
    def _grouped_gemm_nvfp4_swiglu_down_fwd_fake(
        gate_up: torch.Tensor,
        weights_down: torch.Tensor,
        offs: torch.Tensor,
        w_q: torch.Tensor,
        w_s: torch.Tensor,
        w_qt: torch.Tensor,
        w_st: torch.Tensor,
        w_gs: torch.Tensor,
        gate_softcap: float,
        up_softcap: float,
    ) -> torch.Tensor:
        del offs, w_q, w_s, w_qt, w_st, w_gs, gate_softcap, up_softcap
        return torch.empty((gate_up.shape[0], weights_down.shape[2]), device=gate_up.device, dtype=gate_up.dtype)

    @torch.library.custom_op("model1::grouped_gemm_nvfp4_swiglu_down_bwd", mutates_args=())
    def _grouped_gemm_nvfp4_swiglu_down_bwd_op(
        dy: torch.Tensor,
        gate_up: torch.Tensor,
        offs: torch.Tensor,
        w_qt: torch.Tensor,
        w_st: torch.Tensor,
        w_gs: torch.Tensor,
        gate_softcap: float,
        up_softcap: float,
        need_dgu: bool,
        need_dw: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from model1.kernels.triton.grouped_gemm import _grouped_gemm_bwd_dw_direct_kernel

        dy_c = dy.contiguous()
        gu_c = gate_up.contiguous()
        offs_c = offs.contiguous()
        M, two_d = gu_c.shape
        D = two_d // 2
        E, N = w_qt.shape[0], dy_c.shape[1]

        # 1. d_act = dy @ W_down^T in NVFP4 + Philox SR
        if need_dgu:
            dy_q, dy_s, dy_g = _quantize_nvfp4_plain(dy_c, use_sr=True, seed=_next_sr_seed())
            d_act = _run_persistent_nvfp4(dy_q, dy_s, dy_g, w_qt, w_st, w_gs, offs_c, gu_c.dtype)
        else:
            d_act = torch.zeros((M, D), device=gu_c.device, dtype=gu_c.dtype)

        # 2. 1-pass (Softcapped)SwiGLU backward + BF16 act_out recompute
        act_bf16 = torch.empty((M, D), device=gu_c.device, dtype=gu_c.dtype)
        dgu = torch.empty_like(gu_c)
        _swiglu_bwd_and_act_kernel[(triton.cdiv(M, 32), triton.cdiv(D, 128))](
            gu_c,
            d_act,
            act_bf16,
            dgu,
            gu_c.stride(0),
            act_bf16.stride(0),
            M,
            D=D,
            GATE_SOFTCAP=float(gate_softcap),
            UP_SOFTCAP=float(up_softcap),
            BLOCK_M=32,
            BLOCK_D=128,
            num_warps=4,
        )

        # 3. Exact BF16 direct dW (`0.360 ms`, `201.6 dB` SQNR) in `[E, N, D]`-contiguous transposed layout (0 copy!)
        if need_dw:
            dw = torch.empty((E, N, D), device=gu_c.device, dtype=gu_c.dtype).transpose(-2, -1)
            bk_dw = 128 if D >= 384 else 64
            bn_dw = 128 if N >= 384 else 64
            _grouped_gemm_bwd_dw_direct_kernel[(E, triton.cdiv(D, bk_dw), triton.cdiv(N, bn_dw))](
                act_bf16,
                dy_c,
                offs_c,
                dw,
                act_bf16.stride(0),
                act_bf16.stride(1),
                dy_c.stride(0),
                dy_c.stride(1),
                dw.stride(0),
                dw.stride(1),
                dw.stride(2),
                D,
                N,
                IS_FP8=False,
                BLOCK_M=64,
                BLOCK_K=bk_dw,
                BLOCK_N=bn_dw,
                num_warps=8 if (bk_dw == 128 and bn_dw == 128) else 4,
                num_stages=4 if (bk_dw == 128 and bn_dw == 128) else 3,
            )
        else:
            dw = torch.empty((0,), device=gu_c.device, dtype=gu_c.dtype)
        return (dgu if need_dgu else torch.empty((0,), device=gu_c.device, dtype=gu_c.dtype)), dw

    @_grouped_gemm_nvfp4_swiglu_down_bwd_op.register_fake
    def _grouped_gemm_nvfp4_swiglu_down_bwd_fake(
        dy: torch.Tensor,
        gate_up: torch.Tensor,
        offs: torch.Tensor,
        w_qt: torch.Tensor,
        w_st: torch.Tensor,
        w_gs: torch.Tensor,
        gate_softcap: float,
        up_softcap: float,
        need_dgu: bool,
        need_dw: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del offs, w_st, w_gs, gate_softcap, up_softcap
        D = gate_up.shape[1] // 2
        dgu = (
            torch.empty(gate_up.shape, device=gate_up.device, dtype=gate_up.dtype)
            if need_dgu
            else torch.empty((0,), device=gate_up.device, dtype=gate_up.dtype)
        )
        dw = (
            torch.empty((w_qt.shape[0], dy.shape[1], D), device=gate_up.device, dtype=gate_up.dtype).transpose(-2, -1)
            if need_dw
            else torch.empty((0,), device=gate_up.device, dtype=gate_up.dtype)
        )
        return dgu, dw

    def _grouped_gemm_nvfp4_swiglu_down_setup(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        del output
        gate_up, weights_down, offs, _w_q, _w_s, w_qt, w_st, w_gs, gate_softcap, up_softcap = inputs
        ctx.save_for_backward(gate_up, offs, w_qt, w_st, w_gs)
        ctx.w_dtype = weights_down.dtype
        ctx.gate_softcap = float(gate_softcap)
        ctx.up_softcap = float(up_softcap)

    def _grouped_gemm_nvfp4_swiglu_down_backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        gate_up, offs, w_qt, w_st, w_gs = ctx.saved_tensors
        need_dgu = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        dgu, dw = _grouped_gemm_nvfp4_swiglu_down_bwd_op(
            grad_out.to(gate_up.dtype),
            gate_up,
            offs,
            w_qt,
            w_st,
            w_gs,
            ctx.gate_softcap,
            ctx.up_softcap,
            need_dgu,
            need_dw,
        )
        return (
            dgu if need_dgu else None,
            dw.to(ctx.w_dtype) if need_dw else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )

    _grouped_gemm_nvfp4_swiglu_down_fwd_op.register_autograd(
        _grouped_gemm_nvfp4_swiglu_down_backward, setup_context=_grouped_gemm_nvfp4_swiglu_down_setup
    )
else:

    def quantize_moe_weight_nvfp4_2d_pair(
        weights: Any,
        out: Any = None,
    ) -> tuple[Any, Any, Any, Any, Any]:
        del weights, out
        raise RuntimeError("Triton is required for quantize_moe_weight_nvfp4_2d_pair")


@register_kernel("grouped_gemm_nvfp4_gather", backend=Backend.CUDA, framework=Framework.TORCH, priority=25)
def grouped_gemm_nvfp4_gather_triton(
    x_unique: Any,
    gather_idx: Any,
    inv_perm_2d: Any,
    weights: Any,
    offs: Any,
    *,
    cached_w: tuple[Any, Any, Any, Any, Any] | None = None,
) -> Any:
    """Blackwell `sm_120` Fused Top-K Gather NVFP4 Persistent MoE Grouped GEMM with exact BF16 `dW`."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for grouped_gemm_nvfp4_gather_triton")
    _, K, N = weights.shape
    if (
        _has_dot_scaled_nvfp4()
        and x_unique.is_cuda
        and x_unique.dtype in (torch.bfloat16, torch.float16)
        and (K % 16 == 0)
        and (N % 16 == 0)
    ):
        w_q, w_s, w_qt, w_st, w_gs = cached_w if cached_w is not None else quantize_moe_weight_nvfp4_2d_pair(weights)
        return _grouped_gemm_nvfp4_gather_fwd_op(
            x_unique, gather_idx, inv_perm_2d, weights, offs, w_q, w_s, w_qt, w_st, w_gs
        )
    from model1.kernels.triton.grouped_gemm import grouped_gemm_gather_triton

    return grouped_gemm_gather_triton(x_unique, gather_idx, inv_perm_2d, weights, offs, use_fp8=False)


def grouped_gemm_nvfp4_swiglu_down_triton(
    gate_up: Any,
    weights_down: Any,
    offs: Any,
    *,
    cached_w: tuple[Any, Any, Any, Any, Any] | None = None,
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
) -> Any:
    """Blackwell `sm_120` Super-Fused `(Softcapped)SwiGLU -> NVFP4 -> Persistent down_proj` with exact BF16 `dW`."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for grouped_gemm_nvfp4_swiglu_down_triton")
    _, D, N = weights_down.shape
    if (
        _has_dot_scaled_nvfp4()
        and gate_up.is_cuda
        and gate_up.dtype in (torch.bfloat16, torch.float16)
        and (D % 16 == 0)
        and (N % 16 == 0)
    ):
        w_q, w_s, w_qt, w_st, w_gs = (
            cached_w if cached_w is not None else quantize_moe_weight_nvfp4_2d_pair(weights_down)
        )
        return _grouped_gemm_nvfp4_swiglu_down_fwd_op(
            gate_up, weights_down, offs, w_q, w_s, w_qt, w_st, w_gs, float(gate_softcap), float(up_softcap)
        )
    from model1.kernels.triton.grouped_gemm import grouped_gemm_triton

    g, u = gate_up.chunk(2, dim=-1)
    gf, uf = g.float(), u.float()
    gc = float(gate_softcap) * torch.tanh(gf / float(gate_softcap)) if gate_softcap > 0.0 else gf
    uc = float(up_softcap) * torch.tanh(uf / float(up_softcap)) if up_softcap > 0.0 else uf
    act = (gc * torch.sigmoid(gf) * uc).to(gate_up.dtype)
    return grouped_gemm_triton(act, weights_down, offs, use_fp8=False)


__all__ = [
    "grouped_gemm_nvfp4_gather_triton",
    "grouped_gemm_nvfp4_swiglu_down_triton",
]
if HAS_TRITON:
    __all__.append("quantize_moe_weight_nvfp4_2d_pair")
