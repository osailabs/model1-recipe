# ruff: noqa: B023
"""Shoot-out benchmark: 1-pass CSR (row-parallel) + fused row-thresh relu2_fwd vs CSC (col-parallel) on RTX 5070 sm_120a!

Hypothesis:
  CSC loads x[t,:] and dy[t,:] and executes global atomic_add on dx[t,:] once per nonzero (~20x per token!).
  CSR flips parallelism to token t:
    - x[t,:], dy[t,:] loaded ONCE (18x less traffic!)
    - dx[t,:] accumulated in FP32 registers and written ONCE with plain tl.store (ZERO zeros_like(x), ZERO dx atomics!)
    - w1[c,:], w2t[c,:] (3 MB at D=512, 6.9 MB at D=768, 12.6 MB at D=1024) are 100% L2-cache resident (48 MB L2!)
    - dw1, dw2t use L2-resident BF16 atomics (atom.v4.bf16) — optionally replicated across N_BUFS to cut hot-channel contention!
    - Fused relu2_fwd_rowmask reads z ONCE -> writes h, cm_row (S, F//32), and nnz (eliminates h.amax + 2nd HBM read!).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import kernels as K
import torch
import triton
import triton.language as tl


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
def _relu2_fwd_rowmask_kernel(
    z_ptr, h_ptr, rmask_ptr, nnz_ptr,
    S, F, n_words, alpha_tok,
    stride_zm, stride_hm,
    USE_THRESH: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    """1-pass fused ReLU^2 forward + per-token row-max threshold + row-major uint32 bitmask (S, F//32)."""
    t = tl.program_id(0)
    # Process entire row t in chunks? For F<=4096, BLOCK_F=next_pow2(F) fits in registers cleanly!
    offs_f = tl.arange(0, BLOCK_F)
    mask_f = offs_f < F
    z = tl.load(z_ptr + t * stride_zm + offs_f, mask=mask_f, other=0.0).to(tl.float32)
    r = tl.maximum(z, 0.0)
    h = r * r
    tl.store(h_ptr + t * stride_hm + offs_f, h.to(tl.bfloat16), mask=mask_f)
    if USE_THRESH:
        th = tl.max(h, axis=0) * alpha_tok
        nz = (h > th) & mask_f
    else:
        nz = (h > 0.0) & mask_f
    # Pack 32 booleans per uint32 word: reshape (n_words_pow2, 32)
    nz_u = nz.to(tl.uint32)
    n_words_p2: tl.constexpr = BLOCK_F // 32
    nz_2d = tl.reshape(nz_u, (n_words_p2, 32))
    shifts = tl.arange(0, 32).to(tl.uint32)
    packed = tl.sum(nz_2d << shifts[None, :], axis=1)
    offs_w = tl.arange(0, n_words_p2)
    tl.store(rmask_ptr + t * n_words + offs_w, packed, mask=offs_w < n_words)
    cnt = tl.sum(nz_u.to(tl.int32), axis=0)
    if cnt != 0:
        tl.atomic_add(nnz_ptr, cnt, sem="relaxed")


@triton.jit
def _relu2_csr_bwd_kernel(
    x_ptr, dy_ptr, h_ptr, w1_ptr, w2t_ptr, rmask_ptr,
    dx_ptr, dw1_ptr, dw2t_ptr,
    S, F, D, BLOCK_D: tl.constexpr, n_words,
    stride_xm, stride_dym, stride_hm,
    stride_w1f, stride_w2tf, stride_dxm,
    stride_dw1f, stride_dw2tf,
    N_BUFS: tl.constexpr,
    USE_FP32_DW: tl.constexpr,
):
    """Row-parallel CSR ReLU^2 MLP bwd: ZERO dx zeros_like, ZERO dx atomics, 1-pass x/dy!"""
    t = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    x_t = tl.load(x_ptr + t * stride_xm + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    dy_t = tl.load(dy_ptr + t * stride_dym + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    dx_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    buf_id = t % N_BUFS
    dw_buf_off = buf_id * F * stride_dw1f
    rm_base = rmask_ptr + t * n_words

    for wid in range(n_words):
        bits = tl.load(rm_base + wid).to(tl.int32)
        while bits != 0:
            bit_idx = tl.extra.cuda.libdevice.ffs(bits) - 1
            c = wid * 32 + bit_idx
            h_tc = tl.load(h_ptr + t * stride_hm + c).to(tl.float32)
            w2_c = tl.load(w2t_ptr + c * stride_w2tf + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            w1_c = tl.load(w1_ptr + c * stride_w1f + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            dh_tc = tl.sum(dy_t * w2_c, axis=0)
            dz_tc = 2.0 * tl.sqrt(h_tc) * dh_tc
            dx_acc += dz_tc * w1_c
            if USE_FP32_DW:
                tl.atomic_add(dw1_ptr + dw_buf_off + c * stride_dw1f + offs_d, dz_tc * x_t, mask=mask_d, sem="relaxed")
                tl.atomic_add(dw2t_ptr + dw_buf_off + c * stride_dw2tf + offs_d, h_tc * dy_t, mask=mask_d, sem="relaxed")
            else:
                tl.atomic_add(dw1_ptr + dw_buf_off + c * stride_dw1f + offs_d, (dz_tc * x_t).to(tl.bfloat16), mask=mask_d, sem="relaxed")
                tl.atomic_add(dw2t_ptr + dw_buf_off + c * stride_dw2tf + offs_d, (h_tc * dy_t).to(tl.bfloat16), mask=mask_d, sem="relaxed")
            bits = bits & (bits - 1)

    tl.store(dx_ptr + t * stride_dxm + offs_d, dx_acc.to(tl.bfloat16), mask=mask_d)


@triton.jit
def _relu2_csr_no_dw_kernel(
    dy_ptr, h_ptr, w1_ptr, w2t_ptr, rmask_ptr, dx_ptr,
    S, F, D, BLOCK_D: tl.constexpr, n_words,
    stride_dym, stride_hm, stride_w1f, stride_w2tf, stride_dxm,
):
    """Upper-bound: CSR dX only (zero dW atomics)."""
    t = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    dy_t = tl.load(dy_ptr + t * stride_dym + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    dx_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    rm_base = rmask_ptr + t * n_words
    for wid in range(n_words):
        bits = tl.load(rm_base + wid).to(tl.int32)
        while bits != 0:
            bit_idx = tl.extra.cuda.libdevice.ffs(bits) - 1
            c = wid * 32 + bit_idx
            h_tc = tl.load(h_ptr + t * stride_hm + c).to(tl.float32)
            w2_c = tl.load(w2t_ptr + c * stride_w2tf + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            w1_c = tl.load(w1_ptr + c * stride_w1f + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            dh_tc = tl.sum(dy_t * w2_c, axis=0)
            dz_tc = 2.0 * tl.sqrt(h_tc) * dh_tc
            dx_acc += dz_tc * w1_c
            bits = bits & (bits - 1)
    tl.store(dx_ptr + t * stride_dxm + offs_d, dx_acc.to(tl.bfloat16), mask=mask_d)


@triton.jit
def _relu2_csr_bwd_2row_kernel(
    x_ptr, dy_ptr, h_ptr, w1_ptr, w2t_ptr, rmask_ptr,
    dx_ptr, dw1_ptr, dw2t_ptr,
    S, F, D, BLOCK_D: tl.constexpr, n_words,
    stride_xm, stride_dym, stride_hm,
    stride_w1f, stride_w2tf, stride_dxm,
    stride_dw1f, stride_dw2tf,
    N_BUFS: tl.constexpr,
):
    """Also test bf16x2/fp32 accumulation with fewer CTAs? No, 1 CTA per token with BLOCK_D=next_pow2(D), varied num_warps!"""
    pass


def main():
    dev = torch.device("cuda")
    for label, S, D, F in [
        ("D512_B32", 16384, 512, 1536),
        ("D768_B16", 8192, 768, 2304),
        ("D1024_B8", 4096, 1024, 3072),
    ]:
        print(f"\n=== {label} (S={S}, D={D}, F={F}) ===")
        S // 32
        n_words_row = F // 32
        x = torch.randn(S, D, device=dev, dtype=torch.bfloat16)
        dy = torch.randn(S, D, device=dev, dtype=torch.bfloat16)
        z = torch.randn(S, F, device=dev, dtype=torch.bfloat16)
        w1 = torch.randn(F, D, device=dev, dtype=torch.bfloat16) * 0.02
        w2 = torch.randn(D, F, device=dev, dtype=torch.bfloat16) * 0.02
        w2t = w2.t().contiguous()
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_F = triton.next_power_of_2(F)

        # Forward + pack comparison (alpha=0.05!)
        def old_fwd_pack():
            h = K.relu2_fwd(z)
            cm, nnz = K.pack_relu2_colmask(h, alpha_tok=0.05)
            return h, cm, nnz

        def new_fwd_rmask():
            h = torch.empty_like(z)
            rm = torch.empty((S, n_words_row), device=dev, dtype=torch.uint32)
            nnz = torch.zeros((1,), device=dev, dtype=torch.int32)
            _relu2_fwd_rowmask_kernel[(S,)](
                z, h, rm, nnz, S, F, n_words_row, 0.05, z.stride(0), h.stride(0),
                USE_THRESH=True, BLOCK_F=BLOCK_F, num_warps=4,
            )
            return h, rm, nnz

        t_rf_only = bench(lambda: K.relu2_fwd(z))
        t_old_fp = bench(old_fwd_pack)
        t_new_fp = bench(new_fwd_rmask)
        print(f"  relu2_fwd only: {t_rf_only:.3f}ms | old fwd+amax+colmask: {t_old_fp:.3f}ms | NEW 1-pass fwd+rmask: {t_new_fp:.3f}ms (save {t_old_fp - t_new_fp:.3f}ms/layer!)")

        # Dense MXFP8_dual MLP bwd baseline
        def dense_mx8(h):
            dh, dw2 = K.mxfp8_bwd_gemms(h, w2, dy, True, True, use_dual=True)
            dzq, dzs, dztq, dzts = K.relu2_bwd_from_h_mxfp8_dual(h, dh)
            w1tq, w1ts = K.quant_mxfp8_trans(w1)
            dx = K.mxfp8_mm(dzq, dzs, w1tq, w1ts, out_dtype=torch.bfloat16)
            xtq, xts = K.quant_mxfp8_trans(x)
            dw1 = K.mxfp8_mm(dztq, dzts, xtq, xts, out_dtype=torch.bfloat16)
            return dx, dw1, dw2

        h_d = (torch.rand(S, F, device=dev) < 0.02).bfloat16()
        t_mx = bench(lambda: dense_mx8(h_d))
        print(f"  Dense MXFP8_dual MLP bwd: {t_mx:.3f}ms")

        for nnz_p in (0.005, 0.010, 0.015, 0.020, 0.035, 0.060):
            h = (torch.rand(S, F, device=dev) < nnz_p).bfloat16() * (torch.rand(S, F, device=dev, dtype=torch.bfloat16) + 0.1)
            cm, _ = K.pack_relu2_colmask(h, alpha_tok=0.0)
            rm = torch.empty((S, n_words_row), device=dev, dtype=torch.uint32)
            nnz_t = torch.zeros((1,), device=dev, dtype=torch.int32)
            # Build exact rm from h using _relu2_fwd_rowmask_kernel on sqrt(h)
            _relu2_fwd_rowmask_kernel[(S,)](
                h.sqrt().contiguous(), torch.empty_like(h), rm, nnz_t, S, F, n_words_row, 0.0, h.stride(0), h.stride(0),
                USE_THRESH=False, BLOCK_F=BLOCK_F, num_warps=4,
            )

            # Parity check on first density
            if nnz_p == 0.015:
                dx_csc, dw1_csc, dw2_csc = K.exact_relu2_csc_mlp_bwd(x, dy, h, w1, w2, cm, block_w=128)
                dx_csr = torch.empty_like(x)
                dw1_csr = torch.zeros_like(w1)
                dw2t_csr = torch.zeros_like(w2t)
                _relu2_csr_bwd_kernel[(S,)](
                    x, dy, h, w1, w2t, rm, dx_csr, dw1_csr, dw2t_csr,
                    S, F, D, BLOCK_D=BLOCK_D, n_words=n_words_row,
                    stride_xm=D, stride_dym=D, stride_hm=F, stride_w1f=D, stride_w2tf=D, stride_dxm=D,
                    stride_dw1f=D, stride_dw2tf=D, N_BUFS=1, USE_FP32_DW=False, num_warps=4,
                )
                def cos(a, b):
                    a, b = a.float().flatten(), b.float().flatten()
                    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))
                print(f"    PARITY CSC vs CSR @1.5%: dX={cos(dx_csc, dx_csr):.6f} dW1={cos(dw1_csc, dw1_csr):.6f} dW2={cos(dw2_csc, dw2t_csr.t()):.6f}")

            t_csc = bench(lambda: K.exact_relu2_csc_mlp_bwd(x, dy, h, w1, w2, cm, block_w=128), warmup=4, iters=18)

            def run_csr1(nw=4, nbuf=1):
                dx_o = torch.empty_like(x)
                dw1_o = torch.zeros((nbuf, F, D), device=dev, dtype=torch.bfloat16)
                dw2t_o = torch.zeros((nbuf, F, D), device=dev, dtype=torch.bfloat16)
                _relu2_csr_bwd_kernel[(S,)](
                    x, dy, h, w1, w2t, rm, dx_o, dw1_o, dw2t_o,
                    S, F, D, BLOCK_D=BLOCK_D, n_words=n_words_row,
                    stride_xm=D, stride_dym=D, stride_hm=F, stride_w1f=D, stride_w2tf=D, stride_dxm=D,
                    stride_dw1f=D, stride_dw2tf=D, N_BUFS=nbuf, USE_FP32_DW=False, num_warps=nw,
                )
                if nbuf > 1:
                    return dx_o, dw1_o.sum(0), dw2t_o.sum(0).t()
                return dx_o, dw1_o[0], dw2t_o[0].t()

            t_csr_b1_w4 = bench(lambda: run_csr1(4, 1), warmup=4, iters=18)
            t_csr_b1_w8 = bench(lambda: run_csr1(8, 1), warmup=4, iters=18)
            t_csr_b4_w4 = bench(lambda: run_csr1(4, 4), warmup=4, iters=18)
            def run_nodw():
                dx_o = torch.empty_like(x)
                _relu2_csr_no_dw_kernel[(S,)](
                    dy, h, w1, w2t, rm, dx_o, S, F, D, BLOCK_D=BLOCK_D, n_words=n_words_row,
                    stride_dym=D, stride_hm=F, stride_w1f=D, stride_w2tf=D, stride_dxm=D, num_warps=4,
                )
                return dx_o
            t_nodw = bench(run_nodw, warmup=4, iters=18)
            best_csr = min(t_csr_b1_w4, t_csr_b1_w8, t_csr_b4_w4)
            print(
                f"  nnz={nnz_p*100:4.1f}%: CSC={t_csc:.3f}ms | CSR(1b,w4)={t_csr_b1_w4:.3f} (1b,w8)={t_csr_b1_w8:.3f} (4b,w4)={t_csr_b4_w4:.3f} "
                f"| no_dW={t_nodw:.3f} | vs_MX8={t_mx/best_csr:.2f}x | vs_CSC={t_csc/best_csr:.2f}x"
            )


if __name__ == "__main__":
    main()
