# ruff: noqa: B023
"""Microbenchmark turbocharger (15s):
1. quant_nvfp4_dual 32x32 vs 64x32 vs 32x64 vs 64x64 (with & without SR_T) + parity!
2. exact_relu2_csc_mlp_bwd & csr_mlp_bwd num_warps=1,2,4 (full 128-bit vector loads!)
3. Reusable gscale buffer (eliminate torch.zeros((1,)) alloc per linear!).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import kernels as K
import torch
import triton
import triton.language as tl
from kernels import _encode_e2m1, _hash32, _swizzled_scale_offset


def bench(fn, warmup=8, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


@triton.jit
def _fused_nvfp4_dual_tile_kernel(
    x_ptr, qr_ptr, sr_ptr, gr_ptr, qt_ptr, st_ptr,
    M, K, stride_xm, stride_xk, n_cr_tiles, n_ct_tiles,
    seed, USE_SR_T: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = pid_k * BK + tl.arange(0, BK)
    offs_p = tl.arange(0, 8)
    mask_m = offs_m < M
    mask_k = offs_k < K
    inv_gr = 1.0 / tl.maximum(tl.load(gr_ptr).to(tl.float32), 1e-30)

    x = tl.load(
        x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
        mask=mask_m[:, None] & mask_k[None, :], other=0.0,
    ).to(tl.float32) * inv_gr

    n_kb_t: tl.constexpr = BK // 16
    xr0, xr1 = tl.split(tl.reshape(x, (BM, n_kb_t, 8, 2)))
    amax_r = tl.max(tl.maximum(tl.abs(xr0), tl.abs(xr1)), axis=2)
    sr_fp8 = tl.minimum(tl.maximum(amax_r, 1e-12) * (1.0 / 6.0), 448.0).to(tl.float8e4nv)
    inv_sr = 1.0 / tl.maximum(sr_fp8.to(tl.float32), 1e-12)
    pr = _encode_e2m1(xr0 * inv_sr[:, :, None], False, 0) | (_encode_e2m1(xr1 * inv_sr[:, :, None], False, 0) << 4)
    pr = tl.reshape(pr, (BM, BK // 2))
    qk_offs = pid_k * (BK // 2) + tl.arange(0, BK // 2)
    tl.store(qr_ptr + offs_m[:, None] * (K >> 1) + qk_offs[None, :], pr,
             mask=mask_m[:, None] & (qk_offs[None, :] < (K >> 1)))
    kb_offs = pid_k * n_kb_t + tl.arange(0, n_kb_t)
    tl.store(sr_ptr + _swizzled_scale_offset(offs_m[:, None], kb_offs[None, :], n_cr_tiles),
             sr_fp8.to(tl.uint8, bitcast=True), mask=mask_m[:, None])

    xt = tl.trans(x)
    n_mb_t: tl.constexpr = BM // 16
    xt0, xt1 = tl.split(tl.reshape(xt, (BK, n_mb_t, 8, 2)))
    amax_t = tl.max(tl.maximum(tl.abs(xt0), tl.abs(xt1)), axis=2)
    st_fp8 = tl.minimum(tl.maximum(amax_t, 1e-12) * (1.0 / 6.0), 448.0).to(tl.float8e4nv)
    inv_st = 1.0 / tl.maximum(st_fp8.to(tl.float32), 1e-12)
    if USE_SR_T:
        lin0 = offs_k[:, None, None] * M + (pid_m * BM + tl.arange(0, n_mb_t)[None, :, None] * 16 + offs_p[None, None, :] * 2)
        r0 = _hash32(lin0, seed)
        r1 = _hash32(lin0 + 1, seed + 0x7F4A7C15)
    else:
        r0 = 0
        r1 = 0
    pt = _encode_e2m1(xt0 * inv_st[:, :, None], USE_SR_T, r0) | (_encode_e2m1(xt1 * inv_st[:, :, None], USE_SR_T, r1) << 4)
    pt = tl.reshape(pt, (BK, BM // 2))
    qm_offs = pid_m * (BM // 2) + tl.arange(0, BM // 2)
    tl.store(qt_ptr + offs_k[:, None] * (M >> 1) + qm_offs[None, :], pt,
             mask=mask_k[:, None] & (qm_offs[None, :] < (M >> 1)))
    mb_offs = pid_m * n_mb_t + tl.arange(0, n_mb_t)
    tl.store(st_ptr + _swizzled_scale_offset(offs_k[:, None], mb_offs[None, :], n_ct_tiles),
             st_fp8.to(tl.uint8, bitcast=True), mask=mask_k[:, None])


def main():
    dev = torch.device("cuda")
    for label, M, Kdim in [("D512_qkv (16384x1536)", 16384, 1536), ("D768_qkv (8192x2304)", 8192, 2304), ("D1024_mlp (4096x3072)", 4096, 3072)]:
        print(f"\n=== {label} ===")
        x = torch.randn(M, Kdim, device=dev, dtype=torch.bfloat16)
        gs = K._compute_nvfp4_gscale(x, "dy")
        ref_qr, ref_sr, ref_qt, ref_st, _ = K.quant_nvfp4_dual(x, use_sr_t=False, gscale=gs)
        t_ref = bench(lambda: K.quant_nvfp4_dual(x, use_sr_t=False, gscale=gs))
        t_ref_sr = bench(lambda: K.quant_nvfp4_dual(x, use_sr_t=True, seed=7, gscale=gs))
        print(f"  current 32x32 (nw=4): det={t_ref:.3f}ms  sr={t_ref_sr:.3f}ms")

        rr_r, cc_r = K.padded_scale_dims(M, Kdim // 16)
        rr_t, cc_t = K.padded_scale_dims(Kdim, M // 16)
        for bm, bk, nw in [(32, 32, 4), (32, 64, 4), (64, 32, 4), (64, 64, 4), (64, 64, 8)]:
            def run_tile(use_sr=False, _bm=bm, _bk=bk, _nw=nw):
                qr = torch.empty((M, Kdim // 2), device=dev, dtype=torch.uint8)
                sr = torch.empty((rr_r * cc_r,), device=dev, dtype=torch.uint8)
                qt = torch.empty((Kdim, M // 2), device=dev, dtype=torch.uint8)
                st = torch.empty((rr_t * cc_t,), device=dev, dtype=torch.uint8)
                _fused_nvfp4_dual_tile_kernel[(M // _bm, Kdim // _bk)](
                    x, qr, sr, gs, qt, st, M, Kdim, x.stride(0), x.stride(1),
                    cc_r // 4, cc_t // 4, 7, USE_SR_T=use_sr, BM=_bm, BK=_bk, num_warps=_nw,
                )
                return qr, sr, qt, st
            qr, sr, qt, st = run_tile(False)
            ok = (
                torch.equal(qr.view(torch.uint8), ref_qr.view(torch.uint8))
                and torch.equal(sr.view(torch.uint8), ref_sr.view(torch.uint8))
                and torch.equal(qt.view(torch.uint8), ref_qt.view(torch.uint8))
                and torch.equal(st.view(torch.uint8), ref_st.view(torch.uint8))
            )
            td = bench(lambda: run_tile(False))
            ts = bench(lambda: run_tile(True))
            print(f"  tile {bm:2d}x{bk:2d} (nw={nw}): ok={ok} det={td:.3f}ms ({t_ref/td:.2f}x) sr={ts:.3f}ms ({t_ref_sr/ts:.2f}x)")

    # Test CSC/CSR num_warps=1,2,4 at D=512, nnz=1.7%
    print("\n=== Family K CSC/CSR num_warps sweep (D512, S=16384, F=1536, nnz=1.7%) ===")
    S, D, Fdim = 16384, 512, 1536
    x = torch.randn(S, D, device=dev, dtype=torch.bfloat16)
    dy = torch.randn(S, D, device=dev, dtype=torch.bfloat16)
    z = torch.randn(S, Fdim, device=dev, dtype=torch.bfloat16) - 2.1
    w1 = torch.randn(Fdim, D, device=dev, dtype=torch.bfloat16) * 0.02
    w2 = torch.randn(D, Fdim, device=dev, dtype=torch.bfloat16) * 0.02
    w2t = w2.t().contiguous()
    h, rm, nnz = K.relu2_fwd_rowmask(z, alpha_tok=0.10)
    print(f"  actual nnz = {nnz.item()/(S*Fdim)*100:.2f}%")
    cm = K.transpose_bitmask_row_to_col(rm)
    for nw in (1, 2, 4, 8):
        def run_csr(_nw=nw):
            dx = torch.empty_like(x)
            dw1 = torch.zeros((1, Fdim, D), device=dev, dtype=torch.bfloat16)
            dw2t = torch.zeros((1, Fdim, D), device=dev, dtype=torch.bfloat16)
            K._relu2_csr_bwd_kernel[(S,)](
                x, dy, h, w1, w2t, rm, dx, dw1, dw2t, S, Fdim, D, BLOCK_D=512, n_words=Fdim // 32,
                stride_xm=D, stride_dym=D, stride_hm=Fdim, stride_w1f=D, stride_w2tf=D,
                stride_dxm=D, stride_dw1f=D, stride_dw2tf=D, N_BUFS=1, num_warps=_nw,
            )
            return dx
        def run_csc(bw=8, _nw=nw):
            dx = torch.zeros_like(x)
            dw1 = torch.zeros_like(w1)
            dw2t = torch.zeros_like(w2t)
            K._exact_relu2_csc_bwd_kernel[(Fdim, (S // 32) // bw)](
                x, dy, h, w1, w2t, cm, dx, dw1, dw2t, S, Fdim, D, BLOCK_D=512, n_words=S // 32,
                stride_xm=D, stride_dym=D, stride_hm=Fdim, stride_w1f=D, stride_w2tf=D,
                stride_dxm=D, stride_dw1f=D, stride_dw2tf=D, BLOCK_W=bw, num_warps=_nw,
            )
            return dx
        t_csr = bench(run_csr, 4, 20)
        t_csc8 = bench(lambda: run_csc(8), 4, 20)
        t_csc16 = bench(lambda: run_csc(16), 4, 20)
        print(f"  nw={nw}: CSR={t_csr:.3f}ms | CSC(bw=8)={t_csc8:.3f}ms | CSC(bw=16)={t_csc16:.3f}ms")


if __name__ == "__main__":
    main()
