# ruff: noqa: B023
"""Test Blackwell sm_120a native fire-and-forget red.v4.bf16 vs atom.v4.bf16 for Exact/e99 ReLU^2 MLP bwd."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import kernels as K
import torch
import triton
import triton.language as tl
from bench_exact_relu2_v3 import _pack_col_mask_kernel, bench


@triton.jit
def _red_bf16_v4(ptr, val):
    # Wait: Triton handles atomic_add return-value DCE when result is unused? Let's check both!
    pass


@triton.jit
def _exact_relu2_csc_v4_kernel(
    x_ptr, dy_ptr, h_ptr, w1_ptr, w2t_ptr, col_mask_ptr,
    dx_ptr, dw1_ptr, dw2t_ptr,
    S, F, D: tl.constexpr, n_words,
    stride_xm, stride_dym, stride_hm,
    stride_w1f, stride_w2tf, stride_dxm,
    stride_dw1f, stride_dw2tf,
    BLOCK_W: tl.constexpr,
    SPLIT_W: tl.constexpr,
    USE_DOT_MASK: tl.constexpr,
):
    c = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_d = tl.arange(0, D)

    w1_c = tl.load(w1_ptr + c * stride_w1f + offs_d).to(tl.float32)
    w2_c = tl.load(w2t_ptr + c * stride_w2tf + offs_d).to(tl.float32)
    dw1_acc = tl.zeros((D,), dtype=tl.float32)
    dw2_acc = tl.zeros((D,), dtype=tl.float32)
    any_hit = 0

    w_start = pid_s * BLOCK_W
    w_end = tl.minimum(w_start + BLOCK_W, n_words)
    mask_base = col_mask_ptr + c * n_words
    for wid in range(w_start, w_end):
        bits = tl.load(mask_base + wid).to(tl.int32)
        while bits != 0:
            any_hit = 1
            bit_idx = tl.extra.cuda.libdevice.ffs(bits) - 1
            t = wid * 32 + bit_idx
            h_tc = tl.load(h_ptr + t * stride_hm + c).to(tl.float32)
            dy_t = tl.load(dy_ptr + t * stride_dym + offs_d).to(tl.float32)
            x_t = tl.load(x_ptr + t * stride_xm + offs_d).to(tl.float32)
            dh_tc = tl.sum(dy_t * w2_c, axis=0)
            dz_tc = 2.0 * tl.sqrt(h_tc) * dh_tc
            dw2_acc += h_tc * dy_t
            dw1_acc += dz_tc * x_t
            # Drop unused return -> Triton emits red? Let's test bf16 vs f32!
            tl.atomic_add(dx_ptr + t * stride_dxm + offs_d, (dz_tc * w1_c).to(tl.bfloat16), sem="relaxed")
            bits = bits & (bits - 1)

    if any_hit != 0:
        if SPLIT_W:
            tl.atomic_add(dw1_ptr + c * stride_dw1f + offs_d, dw1_acc.to(tl.bfloat16), sem="relaxed")
            tl.atomic_add(dw2t_ptr + c * stride_dw2tf + offs_d, dw2_acc.to(tl.bfloat16), sem="relaxed")
        else:
            tl.store(dw1_ptr + c * stride_dw1f + offs_d, dw1_acc.to(tl.bfloat16))
            tl.store(dw2t_ptr + c * stride_dw2tf + offs_d, dw2_acc.to(tl.bfloat16))


@triton.jit
def _relu2_fwd_with_colmask_kernel(
    z_ptr, h_ptr, cmask_ptr, cnt_ptr,
    S, F, n_words, thresh,
    stride_zm, stride_zf, stride_hm, stride_hf,
    BLOCK_F: tl.constexpr,
):
    """Fused ReLU^2 forward + optional threshold + column uint32 bitmask (ZERO extra HBM read!)."""
    pid_w = tl.program_id(0)   # 32-token word index in [0, S//32)
    pid_f = tl.program_id(1)
    offs_f = pid_f * BLOCK_F + tl.arange(0, BLOCK_F)
    mask_f = offs_f < F
    bits = tl.zeros((BLOCK_F,), dtype=tl.uint32)
    hit_cnt = tl.zeros((BLOCK_F,), dtype=tl.int32)
    base_m = pid_w * 32
    for i in range(32):
        z = tl.load(z_ptr + (base_m + i) * stride_zm + offs_f * stride_zf, mask=mask_f, other=0.0).to(tl.float32)
        r = tl.maximum(z, 0.0)
        hv = r * r
        tl.store(h_ptr + (base_m + i) * stride_hm + offs_f * stride_hf, hv.to(tl.bfloat16), mask=mask_f)
        nz = (hv > thresh).to(tl.uint32)
        bits = bits | (nz << i)
        hit_cnt += nz.to(tl.int32)
    tl.store(cmask_ptr + offs_f * n_words + pid_w, bits, mask=mask_f)
    tl.atomic_add(cnt_ptr, tl.sum(hit_cnt, axis=0), sem="relaxed")


@triton.jit
def _exact_relu2_csc_bf16dot_kernel(
    x_ptr, dy_ptr, h_ptr, w1_ptr, w2t_ptr, col_mask_ptr,
    dx_ptr, dw1_ptr, dw2t_ptr,
    S, F, D: tl.constexpr, n_words,
    stride_xm, stride_dym, stride_hm,
    stride_w1f, stride_w2tf, stride_dxm,
    stride_dw1f, stride_dw2tf,
    BLOCK_W: tl.constexpr,
):
    """Exact CSC skipping zero words, loading bf16 + keeping w1/w2 in fp32; skips zero-hit dw writes!"""
    c = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_d = tl.arange(0, D)

    w_start = pid_s * BLOCK_W
    w_end = tl.minimum(w_start + BLOCK_W, n_words)
    mask_base = col_mask_ptr + c * n_words

    # Check if channel has ANY nonzero in range before loading w1/w2! (Saves 43% dead channels in L1!)
    w1_c = tl.zeros((D,), dtype=tl.float32)
    w2_c = tl.zeros((D,), dtype=tl.float32)
    dw1_acc = tl.zeros((D,), dtype=tl.float32)
    dw2_acc = tl.zeros((D,), dtype=tl.float32)
    loaded = 0

    for wid in range(w_start, w_end):
        bits = tl.load(mask_base + wid).to(tl.int32)
        while bits != 0:
            if loaded == 0:
                w1_c = tl.load(w1_ptr + c * stride_w1f + offs_d).to(tl.float32)
                w2_c = tl.load(w2t_ptr + c * stride_w2tf + offs_d).to(tl.float32)
                loaded = 1
            bit_idx = tl.extra.cuda.libdevice.ffs(bits) - 1
            t = wid * 32 + bit_idx
            h_tc = tl.load(h_ptr + t * stride_hm + c).to(tl.float32)
            dy_t = tl.load(dy_ptr + t * stride_dym + offs_d).to(tl.float32)
            x_t = tl.load(x_ptr + t * stride_xm + offs_d).to(tl.float32)
            dh_tc = tl.sum(dy_t * w2_c, axis=0)
            dz_tc = 2.0 * tl.sqrt(h_tc) * dh_tc
            dw2_acc += h_tc * dy_t
            dw1_acc += dz_tc * x_t
            tl.atomic_add(dx_ptr + t * stride_dxm + offs_d, (dz_tc * w1_c).to(tl.bfloat16), sem="relaxed")
            bits = bits & (bits - 1)

    if loaded != 0:
        tl.atomic_add(dw1_ptr + c * stride_dw1f + offs_d, dw1_acc.to(tl.bfloat16), sem="relaxed")
        tl.atomic_add(dw2t_ptr + c * stride_dw2tf + offs_d, dw2_acc.to(tl.bfloat16), sem="relaxed")


def main():
    dev = torch.device("cuda")
    S, F, D = 16384, 1536, 512
    n_words = S // 32
    x = torch.randn(S, D, device=dev, dtype=torch.bfloat16)
    dy = torch.randn(S, D, device=dev, dtype=torch.bfloat16)
    w1 = torch.randn(F, D, device=dev, dtype=torch.bfloat16) * 0.02
    w2t = torch.randn(F, D, device=dev, dtype=torch.bfloat16) * 0.02
    w2 = w2t.t().contiguous()
    z = torch.randn(S, F, device=dev, dtype=torch.bfloat16)

    def dense_mx8(h):
        dh, dw2 = K.mxfp8_bwd_gemms(h, w2, dy, True, True, use_dual=True)
        dzq, dzs, dztq, dzts = K.relu2_bwd_from_h_mxfp8_dual(h, dh)
        w1tq, w1ts = K.quant_mxfp8_trans(w1)
        dx = K.mxfp8_mm(dzq, dzs, w1tq, w1ts, out_dtype=torch.bfloat16)
        xtq, xts = K.quant_mxfp8_trans(x)
        dw1 = K.mxfp8_mm(dztq, dzts, xtq, xts, out_dtype=torch.bfloat16)
        return dx, dw1, dw2

    ht = (torch.rand(S, F, device=dev) < 0.05).bfloat16()
    t_mx = bench(lambda: dense_mx8(ht))
    t_rf_old = bench(lambda: K.relu2_fwd(z))
    h_out = torch.empty_like(z)
    cm_out = torch.empty((F, n_words), device=dev, dtype=torch.uint32)
    cnt = torch.zeros((1,), device=dev, dtype=torch.int32)
    t_rf_new = bench(lambda: _relu2_fwd_with_colmask_kernel[(n_words, F // 32)](
        z, h_out, cm_out, cnt, S, F, n_words, 0.0, z.stride(0), z.stride(1), h_out.stride(0), h_out.stride(1), BLOCK_F=32, num_warps=4
    ))
    print(f"relu2_fwd: old={t_rf_old:.3f}ms | fused_with_colmask={t_rf_new:.3f}ms (delta=+{t_rf_new - t_rf_old:.3f}ms!)")
    print(f"Dense MXFP8_dual MLP bwd: {t_mx:.3f}ms")

    for nnz_p in (0.005, 0.009, 0.013, 0.016, 0.020, 0.033, 0.050):
        h = (torch.rand(S, F, device=dev) < nnz_p).bfloat16() * (torch.rand(S, F, device=dev, dtype=torch.bfloat16) + 0.1)
        cm = torch.empty((F, n_words), device=dev, dtype=torch.uint32)
        _pack_col_mask_kernel[(n_words, F // 32)](h, cm, S, F, n_words, h.stride(0), h.stride(1), num_warps=4)
        for bw in (128, 256, 512):
            def run():
                dx = torch.zeros_like(x)
                dw1 = torch.zeros_like(w1)
                dw2t = torch.zeros_like(w2t)
                _exact_relu2_csc_bf16dot_kernel[(F, (n_words + bw - 1) // bw)](
                    x, dy, h, w1, w2t, cm, dx, dw1, dw2t, S, F, D=D, n_words=n_words,
                    stride_xm=x.stride(0), stride_dym=dy.stride(0), stride_hm=h.stride(0),
                    stride_w1f=w1.stride(0), stride_w2tf=w2t.stride(0), stride_dxm=dx.stride(0),
                    stride_dw1f=dw1.stride(0), stride_dw2tf=dw2t.stride(0), BLOCK_W=bw, num_warps=4,
                )
            t = bench(run, warmup=5, iters=30)
            if bw == 256:
                t256 = t
            elif bw == 128:
                t128 = t
            else:
                t512 = t
        best = min(t128, t256, t512)
        print(f"  nnz={nnz_p*100:4.1f}%: bw128={t128:.3f}ms bw256={t256:.3f}ms bw512={t512:.3f}ms | vs_MX8={t_mx/best:.2f}x")


if __name__ == "__main__":
    main()
