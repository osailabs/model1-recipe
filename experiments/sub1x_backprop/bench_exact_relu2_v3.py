# ruff: noqa: B023, B905, E402
"""Fast Exact Zero-Skipping ReLU^2 MLP Backward (v3, Pure Triton) on RTX 5070 (sm_120a).

Key fixes over v1 (which took 0.98ms at 2% nnz):
  1. W2 stored transposed as W2_t (F, D) -> 100% coalesced 1024-byte cache-line loads (eliminates 3KB stride!)
  2. Row-wise kernel (1 program per token t) -> reads dY[t] & X[t] ONCE (eliminates 78x L2 re-reads!)
     AND computes dX[t] in registers (ZERO dX atomics!)
  3. Compares Row-wise vs CSC-coalesced vs Dense BF16 vs Dense MXFP8_dual!
"""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import kernels as K
import torch
import triton
import triton.language as tl


@triton.jit
def _pack_row_mask_kernel(h_ptr, mask_ptr, S, F, n_words, stride_hm, stride_hf):
    """Pack row-major uint32 bitmask (S, F//32): 1 program per (row, word_group)."""
    row = tl.program_id(0)
    wid = tl.program_id(1)
    offs_b = tl.arange(0, 32)
    c = wid * 32 + offs_b
    v = tl.load(h_ptr + row * stride_hm + c * stride_hf, mask=c < F, other=0.0)
    nz = (v > 0.0).to(tl.uint32)
    bits = tl.sum(nz << offs_b, axis=0)
    tl.store(mask_ptr + row * n_words + wid, bits)


@triton.jit
def _pack_row_mask_v2_kernel(h_ptr, mask_ptr, S, F, n_words, stride_hm, stride_hf, ROWS: tl.constexpr):
    """Pack ROWS rows x 16 uint32 words (512 channels) per program! Coalesced wide loads!"""
    pid_r = tl.program_id(0)
    pid_w = tl.program_id(1)
    offs_r = pid_r * ROWS + tl.arange(0, ROWS)
    offs_b = tl.arange(0, 32)
    mr = offs_r < S
    c = pid_w * 32 + offs_b
    v = tl.load(h_ptr + offs_r[:, None] * stride_hm + c[None, :] * stride_hf, mask=mr[:, None] & (c[None, :] < F), other=0.0)
    nz = (v > 0.0).to(tl.uint32)
    bits = tl.sum(nz << offs_b[None, :], axis=1)
    tl.store(mask_ptr + offs_r * n_words + pid_w, bits, mask=mr)


@triton.jit
def _pack_col_mask_kernel(h_ptr, mask_ptr, S, F, n_words, stride_hm, stride_hf):
    pid_w = tl.program_id(0)
    pid_f = tl.program_id(1)
    offs_f = pid_f * 32 + tl.arange(0, 32)
    mask_f = offs_f < F
    bits = tl.zeros((32,), dtype=tl.uint32)
    base_m = pid_w * 32
    for i in range(32):
        v = tl.load(h_ptr + (base_m + i) * stride_hm + offs_f * stride_hf, mask=mask_f, other=0.0)
        bits = bits | ((v > 0.0).to(tl.uint32) << i)
    tl.store(mask_ptr + offs_f * n_words + pid_w, bits, mask=mask_f)


@triton.jit
def _exact_relu2_row_bwd_kernel(
    x_ptr, dy_ptr, h_ptr, w1_ptr, w2t_ptr, row_mask_ptr,
    dx_ptr, dw1_ptr, dw2t_ptr,
    S, F, D: tl.constexpr, n_words,
    stride_xm, stride_dym, stride_hm,
    stride_w1f, stride_w2tf, stride_dxm,
    stride_dw1f, stride_dw2tf,
    USE_BF16_ATOMIC: tl.constexpr,
):
    """1 program per token t: reads dy_t & x_t ONCE, coalesced w1[c]/w2t[c], ZERO dX atomics!"""
    t = tl.program_id(0)
    offs_d = tl.arange(0, D)

    dy_t = tl.load(dy_ptr + t * stride_dym + offs_d).to(tl.float32)
    x_t = tl.load(x_ptr + t * stride_xm + offs_d).to(tl.float32)
    dx_acc = tl.zeros((D,), dtype=tl.float32)

    m_base = row_mask_ptr + t * n_words
    h_base = h_ptr + t * stride_hm
    for wid in range(0, n_words):
        bits = tl.load(m_base + wid).to(tl.int32)
        while bits != 0:
            bit_idx = tl.extra.cuda.libdevice.ffs(bits) - 1
            c = wid * 32 + bit_idx
            h_tc = tl.load(h_base + c).to(tl.float32)
            w2_c = tl.load(w2t_ptr + c * stride_w2tf + offs_d).to(tl.float32)
            w1_c = tl.load(w1_ptr + c * stride_w1f + offs_d).to(tl.float32)
            dh_tc = tl.sum(dy_t * w2_c, axis=0)
            dz_tc = 2.0 * tl.sqrt(h_tc) * dh_tc
            dx_acc += dz_tc * w1_c
            if USE_BF16_ATOMIC:
                tl.atomic_add(dw2t_ptr + c * stride_dw2tf + offs_d, (h_tc * dy_t).to(tl.bfloat16), sem="relaxed")
                tl.atomic_add(dw1_ptr + c * stride_dw1f + offs_d, (dz_tc * x_t).to(tl.bfloat16), sem="relaxed")
            else:
                tl.atomic_add(dw2t_ptr + c * stride_dw2tf + offs_d, h_tc * dy_t, sem="relaxed")
                tl.atomic_add(dw1_ptr + c * stride_dw1f + offs_d, dz_tc * x_t, sem="relaxed")
            bits = bits & (bits - 1)

    tl.store(dx_ptr + t * stride_dxm + offs_d, dx_acc.to(tl.bfloat16))


@triton.jit
def _exact_relu2_csc_coalesced_kernel(
    x_ptr, dy_ptr, h_ptr, w1_ptr, w2t_ptr, col_mask_ptr,
    dx_ptr, dw1_ptr, dw2t_ptr,
    S, F, D: tl.constexpr, n_words,
    stride_xm, stride_dym, stride_hm,
    stride_w1f, stride_w2tf, stride_dxm,
    stride_dw1f, stride_dw2tf,
    BLOCK_W: tl.constexpr,
):
    """CSC with coalesced w2_t[c, :] AND BF16 relaxed atomics!"""
    c = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_d = tl.arange(0, D)

    w1_c = tl.load(w1_ptr + c * stride_w1f + offs_d).to(tl.float32)
    w2_c = tl.load(w2t_ptr + c * stride_w2tf + offs_d).to(tl.float32)
    dw1_acc = tl.zeros((D,), dtype=tl.float32)
    dw2_acc = tl.zeros((D,), dtype=tl.float32)

    w_start = pid_s * BLOCK_W
    w_end = tl.minimum(w_start + BLOCK_W, n_words)
    for wid in range(w_start, w_end):
        bits = tl.load(col_mask_ptr + c * n_words + wid).to(tl.int32)
        while bits != 0:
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

    tl.atomic_add(dw1_ptr + c * stride_dw1f + offs_d, dw1_acc.to(tl.bfloat16), sem="relaxed")
    tl.atomic_add(dw2t_ptr + c * stride_dw2tf + offs_d, dw2_acc.to(tl.bfloat16), sem="relaxed")


@triton.jit
def _exact_relu2_row_dx_only_plus_dw_kernel(
    x_ptr, dy_ptr, h_ptr, w1_ptr, w2t_ptr, row_mask_ptr,
    dx_ptr, dw1_ptr, dw2t_ptr,
    S, F, D: tl.constexpr, n_words,
    stride_xm, stride_dym, stride_hm,
    stride_w1f, stride_w2tf, stride_dxm,
    stride_dw1f, stride_dw2tf,
    N_TOK_GRP: tl.constexpr,
):
    """Row-wise with N_TOK_GRP tokens? No, keep 1 tok per prog and benchmark num_warps=2,4,8!"""
    pass


def bench(fn, warmup=10, iters=40):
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


def main():
    dev = torch.device("cuda")
    S, F, D = 16384, 1536, 512
    n_words_f = F // 32
    n_words_s = S // 32

    x = torch.randn(S, D, device=dev, dtype=torch.bfloat16)
    dy = torch.randn(S, D, device=dev, dtype=torch.bfloat16)
    w1 = torch.randn(F, D, device=dev, dtype=torch.bfloat16) * 0.02
    w2 = torch.randn(D, F, device=dev, dtype=torch.bfloat16) * 0.02
    w2t = w2.t().contiguous()

    def dense_bf16(h):
        dh = dy @ w2
        dw2 = dy.t() @ h
        dz = K.relu2_bwd_from_h(h, dh)
        dx = dz @ w1
        dw1 = dz.t() @ x
        return dx, dw1, dw2

    def dense_mx8(h):
        dh, dw2 = K.mxfp8_bwd_gemms(h, w2, dy, True, True, use_dual=True)
        dzq, dzs, dztq, dzts = K.relu2_bwd_from_h_mxfp8_dual(h, dh)
        w1tq, w1ts = K.quant_mxfp8_trans(w1)
        dx = K.mxfp8_mm(dzq, dzs, w1tq, w1ts, out_dtype=torch.bfloat16)
        xtq, xts = K.quant_mxfp8_trans(x)
        dw1 = K.mxfp8_mm(dztq, dzts, xtq, xts, out_dtype=torch.bfloat16)
        return dx, dw1, dw2

    ht = (torch.rand(S, F, device=dev) < 0.05).bfloat16() * (torch.rand(S, F, device=dev, dtype=torch.bfloat16) + 0.1)
    t_bf = bench(lambda: dense_bf16(ht))
    t_mx = bench(lambda: dense_mx8(ht))
    print(f"Dense MLP bwd (16384x1536x512): BF16={t_bf:.3f}ms | MXFP8_dual={t_mx:.3f}ms")

    for nnz_p in (0.020, 0.034, 0.044, 0.058, 0.072, 0.108, 0.150):
        h = (torch.rand(S, F, device=dev) < nnz_p).bfloat16() * (torch.rand(S, F, device=dev, dtype=torch.bfloat16) + 0.1)
        rmask = torch.empty((S, n_words_f), device=dev, dtype=torch.uint32)
        cmask = torch.empty((F, n_words_s), device=dev, dtype=torch.uint32)
        _pack_row_mask_v2_kernel[(S // 8, n_words_f)](h, rmask, S, F, n_words_f, h.stride(0), h.stride(1), ROWS=8, num_warps=4)
        _pack_col_mask_kernel[(n_words_s, F // 32)](h, cmask, S, F, n_words_s, h.stride(0), h.stride(1), num_warps=4)

        def run_row_bf16(nw=4):
            dx = torch.empty_like(x)
            dw1 = torch.zeros_like(w1)
            dw2t = torch.zeros_like(w2t)
            _exact_relu2_row_bwd_kernel[(S,)](
                x, dy, h, w1, w2t, rmask, dx, dw1, dw2t,
                S, F, D=D, n_words=n_words_f,
                stride_xm=x.stride(0), stride_dym=dy.stride(0), stride_hm=h.stride(0),
                stride_w1f=w1.stride(0), stride_w2tf=w2t.stride(0), stride_dxm=dx.stride(0),
                stride_dw1f=dw1.stride(0), stride_dw2tf=dw2t.stride(0),
                USE_BF16_ATOMIC=True, num_warps=nw,
            )
            return dx, dw1, dw2t

        def run_row_f32(nw=4):
            dx = torch.empty_like(x)
            dw1 = torch.zeros((F, D), device=dev, dtype=torch.float32)
            dw2t = torch.zeros((F, D), device=dev, dtype=torch.float32)
            _exact_relu2_row_bwd_kernel[(S,)](
                x, dy, h, w1, w2t, rmask, dx, dw1, dw2t,
                S, F, D=D, n_words=n_words_f,
                stride_xm=x.stride(0), stride_dym=dy.stride(0), stride_hm=h.stride(0),
                stride_w1f=w1.stride(0), stride_w2tf=w2t.stride(0), stride_dxm=dx.stride(0),
                stride_dw1f=dw1.stride(0), stride_dw2tf=dw2t.stride(0),
                USE_BF16_ATOMIC=False, num_warps=nw,
            )
            return dx, dw1.bfloat16(), dw2t.bfloat16()

        def run_csc_coal(bw=256):
            dx = torch.zeros_like(x)
            dw1 = torch.zeros_like(w1)
            dw2t = torch.zeros_like(w2t)
            _exact_relu2_csc_coalesced_kernel[(F, (n_words_s + bw - 1) // bw)](
                x, dy, h, w1, w2t, cmask, dx, dw1, dw2t,
                S, F, D=D, n_words=n_words_s,
                stride_xm=x.stride(0), stride_dym=dy.stride(0), stride_hm=h.stride(0),
                stride_w1f=w1.stride(0), stride_w2tf=w2t.stride(0), stride_dxm=dx.stride(0),
                stride_dw1f=dw1.stride(0), stride_dw2tf=dw2t.stride(0),
                BLOCK_W=bw, num_warps=4,
            )
            return dx, dw1, dw2t

        if nnz_p == 0.020:
            dx_r, dw1_r, dw2_r = dense_bf16(h)
            for tag, tup in [("ROW_bf16", run_row_bf16()), ("ROW_f32", run_row_f32()), ("CSC_coal", run_csc_coal())]:
                for nm, a, b in zip(("dX", "dW1", "dW2"), (tup[0], tup[1], tup[2].t()), (dx_r, dw1_r, dw2_r)):
                    c = float((a.float() * b.float()).sum() / (a.float().norm() * b.float().norm() + 1e-12))
                    nr = float(a.float().norm() / (b.float().norm() + 1e-12))
                    print(f"  PARITY {tag:9s} {nm}: cos={c:.7f} norm_r={nr:.6f}")

        tr_b2 = bench(lambda: run_row_bf16(2))
        tr_b4 = bench(lambda: run_row_bf16(4))
        tr_f4 = bench(lambda: run_row_f32(4))
        tc = bench(lambda: run_csc_coal(256))
        best = min(tr_b2, tr_b4, tr_f4, tc)
        print(
            f"  nnz={nnz_p*100:5.1f}%: row_b2={tr_b2:.3f}ms row_b4={tr_b4:.3f}ms row_f4={tr_f4:.3f}ms "
            f"csc_c={tc:.3f}ms | vs_MX8={t_mx/best:.2f}x vs_BF16={t_bf/best:.2f}x"
        )


if __name__ == "__main__":
    main()
