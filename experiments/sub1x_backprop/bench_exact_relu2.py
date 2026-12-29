# ruff: noqa: B023, B905, E402
"""Microbenchmark & parity verification for Exact Zero-Skipping ReLU^2 MLP Backward on sm_120a."""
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
def _pack_mask_kernel(h_ptr, mask_ptr, S, F, n_words, stride_hm, stride_hf):
    pid_w = tl.program_id(0)
    pid_f = tl.program_id(1)
    offs_f = pid_f * 32 + tl.arange(0, 32)
    mask_f = offs_f < F
    bits = tl.zeros((32,), dtype=tl.uint32)
    base_m = pid_w * 32
    for i in range(32):
        v = tl.load(h_ptr + (base_m + i) * stride_hm + offs_f * stride_hf, mask=mask_f, other=0.0)
        nz = (v > 0.0).to(tl.uint32)
        bits = bits | (nz << i)
    tl.store(mask_ptr + offs_f * n_words + pid_w, bits, mask=mask_f)


@triton.jit
def _exact_relu2_csc_bwd_kernel(
    x_ptr, dy_ptr, h_ptr, w1_ptr, w2_ptr, mask_ptr,
    dx_acc_ptr, dw1_ptr, dw2_ptr,
    S, F, D: tl.constexpr, n_words,
    stride_xm, stride_dym, stride_hm,
    stride_w1f, stride_w2d, stride_dxm,
    stride_dw1f, stride_dw2d,
    BLOCK_W: tl.constexpr,
    SPLIT_W: tl.constexpr,
):
    c = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_d = tl.arange(0, D)

    w1_c = tl.load(w1_ptr + c * stride_w1f + offs_d).to(tl.float32)
    w2_c = tl.load(w2_ptr + offs_d * stride_w2d + c).to(tl.float32)
    dw1_acc = tl.zeros((D,), dtype=tl.float32)
    dw2_acc = tl.zeros((D,), dtype=tl.float32)

    w_start = pid_s * BLOCK_W
    w_end = tl.minimum(w_start + BLOCK_W, n_words)

    for wid in range(w_start, w_end):
        bits = tl.load(mask_ptr + c * n_words + wid).to(tl.int32)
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
            tl.atomic_add(dx_acc_ptr + t * stride_dxm + offs_d, dz_tc * w1_c, sem="relaxed")
            bits = bits & (bits - 1)

    if SPLIT_W:
        tl.atomic_add(dw1_ptr + c * stride_dw1f + offs_d, dw1_acc, sem="relaxed")
        tl.atomic_add(dw2_ptr + offs_d * stride_dw2d + c, dw2_acc, sem="relaxed")
    else:
        tl.store(dw1_ptr + c * stride_dw1f + offs_d, dw1_acc.to(tl.bfloat16))
        tl.store(dw2_ptr + offs_d * stride_dw2d + c, dw2_acc.to(tl.bfloat16))


@triton.jit
def _exact_relu2_csc_bwd_v2_kernel(
    x_ptr, dy_ptr, h_ptr, w1_ptr, w2_ptr, mask_ptr,
    dx_acc_ptr, dw1_ptr, dw2_ptr,
    S, F, D: tl.constexpr, n_words,
    stride_xm, stride_dym, stride_hm,
    stride_w1f, stride_w2d, stride_dxm,
    stride_dw1f, stride_dw2d,
    BLOCK_W: tl.constexpr,
    D_TILE: tl.constexpr,
):
    """BF16-tiled exact CSC kernel avoiding D-wide scalar reductions across warps."""
    c = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_d = tl.arange(0, D)

    w1_c = tl.load(w1_ptr + c * stride_w1f + offs_d).to(tl.float32)
    w2_c = tl.load(w2_ptr + offs_d * stride_w2d + c).to(tl.float32)
    dw1_acc = tl.zeros((D,), dtype=tl.float32)
    dw2_acc = tl.zeros((D,), dtype=tl.float32)

    w_start = pid_s * BLOCK_W
    w_end = tl.minimum(w_start + BLOCK_W, n_words)

    for wid in range(w_start, w_end):
        bits = tl.load(mask_ptr + c * n_words + wid).to(tl.int32)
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
            tl.atomic_add(dx_acc_ptr + t * stride_dxm + offs_d, (dz_tc * w1_c).to(tl.bfloat16), sem="relaxed")
            bits = bits & (bits - 1)

    tl.atomic_add(dw1_ptr + c * stride_dw1f + offs_d, dw1_acc.to(tl.bfloat16), sem="relaxed")
    tl.atomic_add(dw2_ptr + offs_d * stride_dw2d + c, dw2_acc.to(tl.bfloat16), sem="relaxed")


def bench(fn, warmup=5, iters=30):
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
    n_words = S // 32

    x = torch.randn(S, D, device=dev, dtype=torch.bfloat16)
    dy = torch.randn(S, D, device=dev, dtype=torch.bfloat16)
    w1 = torch.randn(F, D, device=dev, dtype=torch.bfloat16) * 0.02
    w2 = torch.randn(D, F, device=dev, dtype=torch.bfloat16) * 0.02

    def dense_bf16(h):
        dh = dy @ w2
        dw2 = dy.t() @ h
        dz = K.relu2_bwd_from_h(h, dh)
        dx = dz @ w1
        dw1 = dz.t() @ x
        return dx, dw1, dw2

    def dense_mxfp8(h):
        dh, dw2 = K.mxfp8_bwd_gemms(h, w2, dy, True, True, use_dual=True)
        dzq, dzs, dztq, dzts = K.relu2_bwd_from_h_mxfp8_dual(h, dh)
        w1tq, w1ts = K.quant_mxfp8_trans(w1)
        dx = K.mxfp8_mm(dzq, dzs, w1tq, w1ts, out_dtype=torch.bfloat16)
        xtq, xts = K.quant_mxfp8_trans(x)
        dw1 = K.mxfp8_mm(dztq, dzts, xtq, xts, out_dtype=torch.bfloat16)
        return dx, dw1, dw2

    h_test = (torch.rand(S, F, device=dev) < 0.05).bfloat16() * (torch.rand(S, F, device=dev, dtype=torch.bfloat16) + 0.1)
    t_bf16 = bench(lambda: dense_bf16(h_test))
    t_mx8 = bench(lambda: dense_mxfp8(h_test))
    print(f"Dense MLP bwd (16384x1536x512): BF16={t_bf16:.3f}ms | MXFP8_fused_dual={t_mx8:.3f}ms")

    # Also test exact PyTorch torch.nonzero vs Triton bitmask
    for nnz_p in (0.020, 0.034, 0.044, 0.058, 0.072, 0.108, 0.150):
        h = (torch.rand(S, F, device=dev) < nnz_p).bfloat16() * (torch.rand(S, F, device=dev, dtype=torch.bfloat16) + 0.1)
        mask = torch.empty((F, n_words), device=dev, dtype=torch.uint32)

        def pack():
            _pack_mask_kernel[(n_words, F // 32)](h, mask, S, F, n_words, h.stride(0), h.stride(1), num_warps=4)

        def run_sp(BLOCK_W=512, num_warps=4, use_bf16_atomic=False):
            pack()
            if use_bf16_atomic:
                dx_a = torch.zeros((S, D), device=dev, dtype=torch.bfloat16)
                dw1_a = torch.zeros((F, D), device=dev, dtype=torch.bfloat16)
                dw2_a = torch.zeros((D, F), device=dev, dtype=torch.bfloat16)
                _exact_relu2_csc_bwd_v2_kernel[(F, (n_words + BLOCK_W - 1) // BLOCK_W)](
                    x, dy, h, w1, w2, mask, dx_a, dw1_a, dw2_a,
                    S, F, D=D, n_words=n_words,
                    stride_xm=x.stride(0), stride_dym=dy.stride(0), stride_hm=h.stride(0),
                    stride_w1f=w1.stride(0), stride_w2d=w2.stride(0), stride_dxm=dx_a.stride(0),
                    stride_dw1f=dw1_a.stride(0), stride_dw2d=dw2_a.stride(0),
                    BLOCK_W=BLOCK_W, D_TILE=D, num_warps=num_warps,
                )
                return dx_a, dw1_a, dw2_a
            split_w = n_words > BLOCK_W
            dx_a = torch.zeros((S, D), device=dev, dtype=torch.float32)
            dw1_a = torch.zeros((F, D), device=dev, dtype=torch.float32 if split_w else torch.bfloat16)
            dw2_a = torch.zeros((D, F), device=dev, dtype=torch.float32 if split_w else torch.bfloat16)
            _exact_relu2_csc_bwd_kernel[(F, (n_words + BLOCK_W - 1) // BLOCK_W)](
                x, dy, h, w1, w2, mask, dx_a, dw1_a, dw2_a,
                S, F, D=D, n_words=n_words,
                stride_xm=x.stride(0), stride_dym=dy.stride(0), stride_hm=h.stride(0),
                stride_w1f=w1.stride(0), stride_w2d=w2.stride(0), stride_dxm=dx_a.stride(0),
                stride_dw1f=dw1_a.stride(0), stride_dw2d=dw2_a.stride(0),
                BLOCK_W=BLOCK_W, SPLIT_W=split_w, num_warps=num_warps,
            )
            return dx_a.bfloat16(), dw1_a.bfloat16(), dw2_a.bfloat16()

        if nnz_p == 0.020:
            dx_r, dw1_r, dw2_r = dense_bf16(h)
            dx_s, dw1_s, dw2_s = run_sp(512, 4, False)
            dx_b, dw1_b, dw2_b = run_sp(512, 4, True)
            for tag, tup in [("FP32_acc", (dx_s, dw1_s, dw2_s)), ("BF16_acc", (dx_b, dw1_b, dw2_b))]:
                for nm, a, b in zip(("dX", "dW1", "dW2"), tup, (dx_r, dw1_r, dw2_r)):
                    c = float((a.float() * b.float()).sum() / (a.float().norm() * b.float().norm() + 1e-12))
                    nr = float(a.float().norm() / (b.float().norm() + 1e-12))
                    print(f"  PARITY {tag} {nm}: cos={c:.7f} norm_r={nr:.6f}")

        tp = bench(pack)
        t512 = bench(lambda: run_sp(512, 4, False))
        t512b = bench(lambda: run_sp(512, 4, True))
        t128b = bench(lambda: run_sp(128, 4, True))
        best = min(t512, t512b, t128b)
        print(
            f"  nnz={nnz_p*100:5.1f}%: pack={tp:.3f}ms | f32(512)={t512:.3f}ms | "
            f"bf16(512)={t512b:.3f}ms | bf16(128)={t128b:.3f}ms | vs_MX8={t_mx8/best:.2f}x vs_BF16={t_bf16/best:.2f}x"
        )


if __name__ == "__main__":
    main()
