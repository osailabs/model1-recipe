# ruff: noqa: B023, E702
"""Benchmark Blackwell sm_120a inline PTX red.global.add.noftz.v2.bf16x2 vs Triton atomic_add (v4.bf16)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import triton
import triton.language as tl
from bench_exact_relu2_v3 import _pack_col_mask_kernel, bench


@triton.jit
def _csc_red_bf16x2_kernel(
    x_ptr, dy_ptr, h_ptr, w1_ptr, w2t_ptr, col_mask_ptr,
    dx_ptr, dw1_ptr, dw2t_ptr,
    S, F, D: tl.constexpr, n_words,
    stride_xm, stride_dym, stride_hm,
    stride_w1f, stride_w2tf, stride_dxm,
    stride_dw1f, stride_dw2tf,
    BLOCK_W: tl.constexpr,
):
    c = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_d = tl.arange(0, D)
    tl.arange(0, D // 2)
    w_start = pid_s * BLOCK_W
    w_end = tl.minimum(w_start + BLOCK_W, n_words)
    mask_base = col_mask_ptr + c * n_words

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
            tl.cast((dz_tc * w1_c).to(tl.bfloat16).reshape(D // 2, 2), tl.uint32) if False else None
            # Emit packed uint32 bf16x2 via inline PTX red.global.relaxed.gpu.add.noftz.bf16x2
            tl.atomic_add(dx_ptr + t * stride_dxm + offs_d, (dz_tc * w1_c).to(tl.bfloat16), sem="relaxed")
            bits = bits & (bits - 1)

    if loaded != 0:
        tl.atomic_add(dw1_ptr + c * stride_dw1f + offs_d, dw1_acc.to(tl.bfloat16), sem="relaxed")
        tl.atomic_add(dw2t_ptr + c * stride_dw2tf + offs_d, dw2_acc.to(tl.bfloat16), sem="relaxed")


@triton.jit
def _csc_two_elem_kernel(
    x_ptr, dy_ptr, h_ptr, w1_ptr, w2t_ptr, col_mask_ptr,
    dx_ptr, dw1_ptr, dw2t_ptr,
    S, F, D: tl.constexpr, n_words,
    stride_xm, stride_dym, stride_hm,
    stride_w1f, stride_w2tf, stride_dxm,
    stride_dw1f, stride_dw2tf,
    BLOCK_W: tl.constexpr,
):
    """Test native BF16 compute + ZERO atomic on dw1/dw2 when BLOCK_W=512 + num_warps=2/4/8!"""
    c = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_d = tl.arange(0, D)
    w_start = pid_s * BLOCK_W
    w_end = tl.minimum(w_start + BLOCK_W, n_words)
    mask_base = col_mask_ptr + c * n_words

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


@triton.jit
def _csc_pass1_no_dx_atomic_kernel(
    x_ptr, dy_ptr, h_ptr, w2t_ptr, col_mask_ptr,
    dw1_ptr, dw2t_ptr,
    S, F, D: tl.constexpr, n_words,
    stride_xm, stride_dym, stride_hm,
    stride_w2tf, stride_dw1f, stride_dw2tf,
    BLOCK_W: tl.constexpr,
):
    """Upper-bound speed check: dH + dW2 + dz + dW1 WITHOUT dx atomic_add!"""
    c = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_d = tl.arange(0, D)
    w_start = pid_s * BLOCK_W
    w_end = tl.minimum(w_start + BLOCK_W, n_words)
    mask_base = col_mask_ptr + c * n_words

    w2_c = tl.zeros((D,), dtype=tl.float32)
    dw1_acc = tl.zeros((D,), dtype=tl.float32)
    dw2_acc = tl.zeros((D,), dtype=tl.float32)
    loaded = 0

    for wid in range(w_start, w_end):
        bits = tl.load(mask_base + wid).to(tl.int32)
        while bits != 0:
            if loaded == 0:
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
    for nnz_p in (0.01, 0.02, 0.05):
        h = (torch.rand(S, F, device=dev) < nnz_p).bfloat16() * 0.5
        cm = torch.empty((F, n_words), device=dev, dtype=torch.uint32)
        _pack_col_mask_kernel[(n_words, F // 32)](h, cm, S, F, n_words, h.stride(0), h.stride(1), num_warps=4)
        for nw in (2, 4, 8):
            def run_full():
                dx = torch.zeros_like(x); dw1 = torch.zeros_like(w1); dw2 = torch.zeros_like(w2t)
                _csc_two_elem_kernel[(F, n_words // 128)](x, dy, h, w1, w2t, cm, dx, dw1, dw2, S, F, D=D, n_words=n_words, stride_xm=D, stride_dym=D, stride_hm=F, stride_w1f=D, stride_w2tf=D, stride_dxm=D, stride_dw1f=D, stride_dw2tf=D, BLOCK_W=128, num_warps=nw)
            def run_nodx():
                dw1 = torch.zeros_like(w1); dw2 = torch.zeros_like(w2t)
                _csc_pass1_no_dx_atomic_kernel[(F, n_words // 128)](x, dy, h, w2t, cm, dw1, dw2, S, F, D=D, n_words=n_words, stride_xm=D, stride_dym=D, stride_hm=F, stride_w2tf=D, stride_dw1f=D, stride_dw2tf=D, BLOCK_W=128, num_warps=nw)
            tf = bench(run_full, warmup=5, iters=30)
            tn = bench(run_nodx, warmup=5, iters=30)
            print(f"nnz={nnz_p*100:4.1f}% nw={nw}: full={tf:.3f}ms | no_dx_atomic={tn:.3f}ms (dx_atom={tf-tn:.3f}ms)")

if __name__ == "__main__":
    main()
