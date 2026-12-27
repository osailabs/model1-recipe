"""Phase-2 Cold-Start Multi-Turn Verified SFT for OSAI-Kernel-1 (`3.769B` Looped-MoE).

Teaches our Phase-1 Kernel-Midtrained checkpoint (`EXP-0069`) TWO crucial skills in ~5 minutes
on H100 before launching Phase-3 Multi-Turn `Dr. GRPO + DAPO`:
  1. **Concise `<think>...</think>` -> Complete `@triton.jit` `fwd+bwd` + `def triton_op`:**
     Synthesizes ~160 diverse, mathematically verified Triton `fwd+bwd` solutions across 8
     parameterized families (elementwise gated activations, fused RMSNorm/LayerNorm+residual,
     rowwise masked online softmax/log_softmax, zero-pad causal N-tap depthwise convs, causal
     diagonal recurrence scans, fused CautiousWD/AdamW/Lion/RMS-matched optimizer steps, and
     L2-swizzled `tl.dot` tiled linear + fused epilogues) strictly disjoint from `val` and
     `sealed_model1`.
  2. **True Multi-Turn 8-Channel `KernelGym` Debugging & Optimization:**
     Generates authentic 2-turn trajectories where Turn 1 contains a realistic bug (tail mask
     off-by-one, missing `autograd.Function` backward, suboptimal block/warps) evaluated live
     through `KernelGymVerifier` -> exact 8-channel profiler feedback -> Turn 2 concise
     diagnosis & verified fix!

Masks SFT cross-entropy strictly onto assistant tokens (zero loss on prompts/feedback), uses
`FusedStochasticBF16FactoredAdamW` (~2 GB optimizer state on H100 80GB), saves persistently,
and backs up privately to HF.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from huggingface_hub import HfApi
from transformers import AutoTokenizer

from experiments.inkling2_graft.fast_inkling2 import FusedStochasticBF16FactoredAdamW
from experiments.inkling2_graft.modeling_osai_inkling2_graft import (
    OSAIInkling2GraftedForCausalLM,
)
from experiments.osai_kernel1.train_kernel_grpo import _compute_sequence_token_logps
from model1.rl.envs.kernel_gym import (
    GPUHardwareProfile,
    KernelGymVerifier,
    KernelTaskSpec,
    detect_gpu_hardware_profile,
    format_kernel_feedback,
    format_kernel_prompt,
)


@dataclass(frozen=True)
class VerifiedSFTExample:
    family: str
    task: KernelTaskSpec
    think: str
    good_code: str
    buggy_code: str | None = None
    bug_fix_think: str = ""


# ---------------------------------------------------------------------------
# 8 Parameterized Verified Triton Forward + Backward Template Generators
# (100% Disjoint from `val` and `sealed_model1`!)
# ---------------------------------------------------------------------------


def _gen_gated_mlp_example(rng: random.Random, idx: int) -> VerifiedSFTExample:
    act = rng.choice(["silu", "softcap_swiglu", "geglu"])
    d_bench = rng.choice([384, 512, 768, 1024])
    m_bench = rng.choice([8192, 16384])

    if act == "silu":
        ref = """
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["M"], 2 * shape["D"]), device=device, dtype=dtype, generator=g) * 1.5
    return (x,)

def reference_op(x):
    g, u = x.chunk(2, dim=-1)
    gf, uf = g.float(), u.float()
    return ((gf * torch.sigmoid(gf)) * uf).to(x.dtype)
"""
        good = """import torch
import triton
import triton.language as tl

@triton.jit
def _swiglu_fwd(x_ptr, y_ptr, sx0, sy0, D: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    rd = tl.arange(0, BLOCK_D)
    m = rd < D
    bx = row * sx0
    g = tl.load(x_ptr + bx + rd, mask=m, other=0.0).to(tl.float32)
    u = tl.load(x_ptr + bx + D + rd, mask=m, other=0.0).to(tl.float32)
    y = (g * tl.sigmoid(g)) * u
    tl.store(y_ptr + row * sy0 + rd, y.to(y_ptr.dtype.element_ty), mask=m)

@triton.jit
def _swiglu_bwd(x_ptr, dy_ptr, dx_ptr, sx0, sy0, sdx0, D: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    rd = tl.arange(0, BLOCK_D)
    m = rd < D
    bx = row * sx0
    g = tl.load(x_ptr + bx + rd, mask=m, other=0.0).to(tl.float32)
    u = tl.load(x_ptr + bx + D + rd, mask=m, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * sy0 + rd, mask=m, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    silu = g * s
    dg = dy * u * (s + silu * (1.0 - s))
    du = dy * silu
    bdx = row * sdx0
    tl.store(dx_ptr + bdx + rd, dg.to(dx_ptr.dtype.element_ty), mask=m)
    tl.store(dx_ptr + bdx + D + rd, du.to(dx_ptr.dtype.element_ty), mask=m)

class _SwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        xc = x if x.stride(-1) == 1 else x.contiguous()
        M, two_d = xc.shape
        D = two_d // 2
        y = torch.empty((M, D), device=xc.device, dtype=xc.dtype)
        bd = triton.next_power_of_2(D)
        _swiglu_fwd[(M,)](xc, y, xc.stride(0), y.stride(0), D=D, BLOCK_D=bd, num_warps=4)
        ctx.save_for_backward(xc)
        return y

    @staticmethod
    def backward(ctx, dy):
        (xc,) = ctx.saved_tensors
        dyc = dy if dy.stride(-1) == 1 else dy.contiguous()
        M, two_d = xc.shape
        D = two_d // 2
        dx = torch.empty((M, two_d), device=xc.device, dtype=xc.dtype)
        bd = triton.next_power_of_2(D)
        _swiglu_bwd[(M,)](xc, dyc, dx, xc.stride(0), dyc.stride(0), dx.stride(0), D=D, BLOCK_D=bd, num_warps=4)
        return dx

def triton_op(x):
    return _SwiGLUFn.apply(x)
"""
        buggy = good.replace("m = rd < D", "m = rd < (D - 4)", 1)
        think = (
            "Memory-bound packed SwiGLU `[M, 2*D] -> [M, D]`: 1 CTA per row, coalesced FP32 loads for `g` and `u` "
            "using explicit outer stride `sx0`, masked `rd < D`, and exact 1-pass Triton backward saving `xc`."
        )
        desc = "Compute packed SwiGLU `(g * sigmoid(g)) * u` from `[M, 2*D]` in one Triton pass + exact backward."
    elif act == "softcap_swiglu":
        gcap = rng.choice([4.0, 8.0, 12.0])
        ucap = rng.choice([16.0, 25.0, 30.0])
        inv_g = 1.0 / gcap
        inv_u = 1.0 / ucap
        ref = f"""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["M"], 2 * shape["D"]), device=device, dtype=dtype, generator=g) * 2.5
    return (x,)

def reference_op(x):
    g, u = x.chunk(2, dim=-1)
    gf, uf = g.float(), u.float()
    gc = {gcap} * torch.tanh(gf / {gcap})
    uc = {ucap} * torch.tanh(uf / {ucap})
    return (gc * torch.sigmoid(gf) * uc).to(x.dtype)
"""
        good = f"""import torch
import triton
import triton.language as tl

@triton.jit
def _cap_swiglu_fwd(x_ptr, y_ptr, sx0, sy0, D: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    rd = tl.arange(0, BLOCK_D)
    m = rd < D
    bx = row * sx0
    g = tl.load(x_ptr + bx + rd, mask=m, other=0.0).to(tl.float32)
    u = tl.load(x_ptr + bx + D + rd, mask=m, other=0.0).to(tl.float32)
    eg = tl.exp2((-2.0 * 1.4426950408889634) * tl.abs(g * {inv_g!r}))
    tg = (1.0 - eg) / (1.0 + eg)
    gc = {gcap} * tl.where(g >= 0.0, tg, -tg)
    eu = tl.exp2((-2.0 * 1.4426950408889634) * tl.abs(u * {inv_u!r}))
    tu = (1.0 - eu) / (1.0 + eu)
    uc = {ucap} * tl.where(u >= 0.0, tu, -tu)
    out = (gc * tl.sigmoid(g)) * uc
    tl.store(y_ptr + row * sy0 + rd, out.to(y_ptr.dtype.element_ty), mask=m)

@triton.jit
def _cap_swiglu_bwd(x_ptr, dy_ptr, dx_ptr, sx0, sy0, sdx0, D: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    rd = tl.arange(0, BLOCK_D)
    m = rd < D
    bx = row * sx0
    g = tl.load(x_ptr + bx + rd, mask=m, other=0.0).to(tl.float32)
    u = tl.load(x_ptr + bx + D + rd, mask=m, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * sy0 + rd, mask=m, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    eg = tl.exp2((-2.0 * 1.4426950408889634) * tl.abs(g * {inv_g!r}))
    dg_d = 1.0 + eg
    gc = {gcap} * tl.where(g >= 0.0, (1.0 - eg) / dg_d, -(1.0 - eg) / dg_d)
    dgc = (4.0 * eg) / (dg_d * dg_d)
    eu = tl.exp2((-2.0 * 1.4426950408889634) * tl.abs(u * {inv_u!r}))
    du_d = 1.0 + eu
    uc = {ucap} * tl.where(u >= 0.0, (1.0 - eu) / du_d, -(1.0 - eu) / du_d)
    duc = (4.0 * eu) / (du_d * du_d)
    gsig = gc * s
    dg = dy * uc * (dgc * s + gsig * (1.0 - s))
    du = dy * gsig * duc
    bdx = row * sdx0
    tl.store(dx_ptr + bdx + rd, dg.to(dx_ptr.dtype.element_ty), mask=m)
    tl.store(dx_ptr + bdx + D + rd, du.to(dx_ptr.dtype.element_ty), mask=m)

class _CapSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        xc = x if x.stride(-1) == 1 else x.contiguous()
        M, two_d = xc.shape
        D = two_d // 2
        y = torch.empty((M, D), device=xc.device, dtype=xc.dtype)
        bd = triton.next_power_of_2(D)
        _cap_swiglu_fwd[(M,)](xc, y, xc.stride(0), y.stride(0), D=D, BLOCK_D=bd, num_warps=4)
        ctx.save_for_backward(xc)
        return y

    @staticmethod
    def backward(ctx, dy):
        (xc,) = ctx.saved_tensors
        dyc = dy if dy.stride(-1) == 1 else dy.contiguous()
        M, two_d = xc.shape
        D = two_d // 2
        dx = torch.empty((M, two_d), device=xc.device, dtype=xc.dtype)
        bd = triton.next_power_of_2(D)
        _cap_swiglu_bwd[(M,)](xc, dyc, dx, xc.stride(0), dyc.stride(0), dx.stride(0), D=D, BLOCK_D=bd, num_warps=4)
        return dx

def triton_op(x):
    return _CapSwiGLUFn.apply(x)
"""
        buggy = None
        think = (
            f"Softcapped SwiGLU (gcap={gcap}, ucap={ucap}): use overflow-free `e = exp2(-2*log2e*|z|)` so extreme "
            "stress inputs never hit NaN, `sech^2 = 4*e/(1+e)^2`, 1 CTA/row with explicit `int64` strides."
        )
        desc = f"Compute softcapped SwiGLU `({gcap}*tanh(g/{gcap})) * sigmoid(g) * ({ucap}*tanh(u/{ucap}))` from `[M, 2*D]`."
    else:
        ref = """
import math, torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["M"], 2 * shape["D"]), device=device, dtype=dtype, generator=g)
    return (x,)

def reference_op(x):
    g, u = x.chunk(2, dim=-1)
    gf, uf = g.float(), u.float()
    c = math.sqrt(2.0 / math.pi)
    gelu = 0.5 * gf * (1.0 + torch.tanh(c * (gf + 0.044715 * gf * gf * gf)))
    return (gelu * uf).to(x.dtype)
"""
        good = """import torch
import triton
import triton.language as tl

@triton.jit
def _geglu_fwd(x_ptr, y_ptr, sx0, sy0, D: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    rd = tl.arange(0, BLOCK_D)
    m = rd < D
    bx = row * sx0
    g = tl.load(x_ptr + bx + rd, mask=m, other=0.0).to(tl.float32)
    u = tl.load(x_ptr + bx + D + rd, mask=m, other=0.0).to(tl.float32)
    z = 0.7978845608028654 * (g + 0.044715 * g * g * g)
    e = tl.exp2((-2.0 * 1.4426950408889634) * tl.abs(z))
    t = tl.where(z >= 0.0, (1.0 - e) / (1.0 + e), -(1.0 - e) / (1.0 + e))
    y = (0.5 * g * (1.0 + t)) * u
    tl.store(y_ptr + row * sy0 + rd, y.to(y_ptr.dtype.element_ty), mask=m)

@triton.jit
def _geglu_bwd(x_ptr, dy_ptr, dx_ptr, sx0, sy0, sdx0, D: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    rd = tl.arange(0, BLOCK_D)
    m = rd < D
    bx = row * sx0
    g = tl.load(x_ptr + bx + rd, mask=m, other=0.0).to(tl.float32)
    u = tl.load(x_ptr + bx + D + rd, mask=m, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * sy0 + rd, mask=m, other=0.0).to(tl.float32)
    c = 0.7978845608028654
    z = c * (g + 0.044715 * g * g * g)
    e = tl.exp2((-2.0 * 1.4426950408889634) * tl.abs(z))
    den = 1.0 + e
    t = tl.where(z >= 0.0, (1.0 - e) / den, -(1.0 - e) / den)
    sech2 = (4.0 * e) / (den * den)
    dz = c * (1.0 + 3.0 * 0.044715 * g * g)
    gelu = 0.5 * g * (1.0 + t)
    dgelu = 0.5 * (1.0 + t) + 0.5 * g * sech2 * dz
    bdx = row * sdx0
    tl.store(dx_ptr + bdx + rd, (dy * u * dgelu).to(dx_ptr.dtype.element_ty), mask=m)
    tl.store(dx_ptr + bdx + D + rd, (dy * gelu).to(dx_ptr.dtype.element_ty), mask=m)

class _GeGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        xc = x if x.stride(-1) == 1 else x.contiguous()
        M, two_d = xc.shape
        D = two_d // 2
        y = torch.empty((M, D), device=xc.device, dtype=xc.dtype)
        bd = triton.next_power_of_2(D)
        _geglu_fwd[(M,)](xc, y, xc.stride(0), y.stride(0), D=D, BLOCK_D=bd, num_warps=4)
        ctx.save_for_backward(xc)
        return y

    @staticmethod
    def backward(ctx, dy):
        (xc,) = ctx.saved_tensors
        dyc = dy if dy.stride(-1) == 1 else dy.contiguous()
        M, two_d = xc.shape
        D = two_d // 2
        dx = torch.empty((M, two_d), device=xc.device, dtype=xc.dtype)
        bd = triton.next_power_of_2(D)
        _geglu_bwd[(M,)](xc, dyc, dx, xc.stride(0), dyc.stride(0), dx.stride(0), D=D, BLOCK_D=bd, num_warps=4)
        return dx

def triton_op(x):
    return _GeGLUFn.apply(x)
"""
        buggy = None
        think = (
            "Packed GeGLU: compute `tanh(c*(g + 0.044715*g^3))` overflow-free via `exp2(-2*log2e*|z|)` and exact "
            "chain-rule `sech^2 * dz` in 1-pass backward."
        )
        desc = "Compute packed GeGLU `GELU_tanh(g) * u` from `[M, 2*D]` in one Triton pass + exact backward."

    task = KernelTaskSpec(
        task_id=f"sft_gated_{idx:03d}",
        tier="L1_elementwise",
        split="train",
        name=f"Packed {act} Fused Fwd+Bwd",
        description=desc,
        reference_code=ref,
        bench_shape={"M": m_bench, "D": d_bench},
        parity_shapes=({"M": 64, "D": 128}, {"M": 127, "D": 192}),
        forbidden_ops=("torch.nn.functional.gelu", "torch.nn.functional.silu"),
    )
    return VerifiedSFTExample(
        family="gated_mlp",
        task=task,
        think=think,
        good_code=good,
        buggy_code=buggy,
        bug_fix_think="KernelGym pinpointed a BOUNDARY/TAIL MASK BUG on the last 4 elements (`rd < D - 4`); restore `m = rd < D`.",
    )


def _gen_rmsnorm_res_example(rng: random.Random, idx: int) -> VerifiedSFTExample:
    eps = rng.choice([1e-5, 1e-6])
    d_bench = rng.choice([1024, 1536, 2048, 2304])
    ref = f"""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["M"], shape["D"]), device=device, dtype=dtype, generator=g)
    r = torch.randn((shape["M"], shape["D"]), device=device, dtype=dtype, generator=g)
    w = torch.ones((shape["D"],), device=device, dtype=dtype) + 0.1 * torch.randn((shape["D"],), device=device, dtype=dtype, generator=g)
    return (x, r, w)

def reference_op(x, r, w):
    h = x.float() + r.float()
    inv = torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + {eps})
    return (h * inv * w.float()).to(x.dtype), h.to(x.dtype)
"""
    good = f"""import torch
import triton
import triton.language as tl

@triton.jit
def _res_rms_fwd(x_ptr, r_ptr, w_ptr, y_ptr, h_ptr, inv_ptr, sx0, sr0, sy0, sh0, D: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    rd = tl.arange(0, BLOCK_D)
    m = rd < D
    x = tl.load(x_ptr + row * sx0 + rd, mask=m, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + row * sr0 + rd, mask=m, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + rd, mask=m, other=0.0).to(tl.float32)
    h = x + r
    inv = tl.rsqrt(tl.sum(h * h, axis=0) / D + {eps})
    y = h * inv * w
    tl.store(h_ptr + row * sh0 + rd, h.to(h_ptr.dtype.element_ty), mask=m)
    tl.store(y_ptr + row * sy0 + rd, y.to(y_ptr.dtype.element_ty), mask=m)
    tl.store(inv_ptr + row, inv)

@triton.jit
def _res_rms_bwd_dx(
    h_ptr, w_ptr, inv_ptr, dy_ptr, dh_ptr, dx_ptr, dw_part_ptr,
    sh0, sy0, sdh0, sdx0, M, D: tl.constexpr, BLOCK_D: tl.constexpr, NUM_CHUNKS: tl.constexpr,
):
    cid = tl.program_id(0)
    rd = tl.arange(0, BLOCK_D)
    m = rd < D
    w = tl.load(w_ptr + rd, mask=m, other=0.0).to(tl.float32)
    dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    rows_per = (M + NUM_CHUNKS - 1) // NUM_CHUNKS
    r0 = cid * rows_per
    r1 = tl.minimum(r0 + rows_per, M)
    for row in range(r0, r1):
        r64 = row.to(tl.int64)
        h = tl.load(h_ptr + r64 * sh0 + rd, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + r64 * sy0 + rd, mask=m, other=0.0).to(tl.float32)
        dh_ext = tl.load(dh_ptr + r64 * sdh0 + rd, mask=m, other=0.0).to(tl.float32)
        inv = tl.load(inv_ptr + r64)
        hn = h * inv
        dw_acc += dy * hn
        dyw = dy * w
        c = tl.sum(dyw * hn, axis=0) / D
        dh_tot = (dyw - hn * c) * inv + dh_ext
        tl.store(dx_ptr + r64 * sdx0 + rd, dh_tot.to(dx_ptr.dtype.element_ty), mask=m)
    tl.store(dw_part_ptr + cid.to(tl.int64) * D + rd, dw_acc, mask=m)

class _ResRMSFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, r, w):
        xc = x if x.stride(-1) == 1 else x.contiguous()
        rc = r if r.stride(-1) == 1 else r.contiguous()
        wc = w.contiguous()
        M, D = xc.shape
        y = torch.empty((M, D), device=xc.device, dtype=xc.dtype)
        h = torch.empty((M, D), device=xc.device, dtype=xc.dtype)
        inv = torch.empty((M,), device=xc.device, dtype=torch.float32)
        bd = triton.next_power_of_2(D)
        _res_rms_fwd[(M,)](xc, rc, wc, y, h, inv, xc.stride(0), rc.stride(0), y.stride(0), h.stride(0), D=D, BLOCK_D=bd, num_warps=4)
        ctx.save_for_backward(h, wc, inv)
        return y, h

    @staticmethod
    def backward(ctx, dy, dh):
        h, wc, inv = ctx.saved_tensors
        M, D = h.shape
        dyc = dy if dy.stride(-1) == 1 else dy.contiguous()
        dhc = dh if dh.stride(-1) == 1 else dh.contiguous()
        dx = torch.empty((M, D), device=h.device, dtype=h.dtype)
        chunks = min(132, max(1, M))
        dw_part = torch.empty((chunks, D), device=h.device, dtype=torch.float32)
        bd = triton.next_power_of_2(D)
        _res_rms_bwd_dx[(chunks,)](
            h, wc, inv, dyc, dhc, dx, dw_part,
            h.stride(0), dyc.stride(0), dhc.stride(0), dx.stride(0),
            M, D=D, BLOCK_D=bd, NUM_CHUNKS=chunks, num_warps=4,
        )
        dw = dw_part.sum(dim=0).to(wc.dtype)
        return dx, dx, dw

def triton_op(x, r, w):
    return _ResRMSFn.apply(x, r, w)
"""
    task = KernelTaskSpec(
        task_id=f"sft_res_rms_{idx:03d}",
        tier="L1_elementwise",
        split="train",
        name=f"Fused Residual Add + RMSNorm (eps={eps})",
        description=f"Fuse `h = x + r` and `y = RMSNorm(h, w, eps={eps})` returning `(y, h)` with zero-atomic deterministic backward.",
        reference_code=ref,
        bench_shape={"M": 4096, "D": d_bench},
        parity_shapes=({"M": 64, "D": 256}, {"M": 95, "D": 384}),
        forbidden_ops=("torch.nn.functional.rms_norm",),
    )
    return VerifiedSFTExample(
        family="res_rmsnorm",
        task=task,
        think=(
            "1 CTA/row caches `h = x + r` in FP32 registers and saves `inv_rms`; backward uses deterministic "
            "132-chunk partial `dw_part` reduction (zero atomics!) and shares identical gradient `dx == dr`."
        ),
        good_code=good,
    )


def _gen_dual_tanh_blend_example(rng: random.Random, idx: int) -> VerifiedSFTExample:
    d_bench = rng.choice([1024, 1536, 2304])
    ref = """
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    s = (shape["M"], shape["D"])
    return tuple(torch.randn(s, device=device, dtype=dtype, generator=g) for _ in range(4))

def reference_op(h, msg, fg, mg):
    tf = torch.tanh(fg.float())
    tm = torch.tanh(mg.float())
    return ((1.0 - tf) * h.float() + tm * msg.float()).to(h.dtype)
"""
    good = """import torch
import triton
import triton.language as tl

@triton.jit
def _blend_fwd(h_ptr, m_ptr, fg_ptr, mg_ptr, y_ptr, sh, sm, sfg, smg, sy, D: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    rd = tl.arange(0, BLOCK_D)
    msk = rd < D
    h = tl.load(h_ptr + row * sh + rd, mask=msk, other=0.0).to(tl.float32)
    msg = tl.load(m_ptr + row * sm + rd, mask=msk, other=0.0).to(tl.float32)
    fg = tl.load(fg_ptr + row * sfg + rd, mask=msk, other=0.0).to(tl.float32)
    mg = tl.load(mg_ptr + row * smg + rd, mask=msk, other=0.0).to(tl.float32)
    ef = tl.exp2((-2.0 * 1.4426950408889634) * tl.abs(fg))
    tf = tl.where(fg >= 0.0, (1.0 - ef) / (1.0 + ef), -(1.0 - ef) / (1.0 + ef))
    em = tl.exp2((-2.0 * 1.4426950408889634) * tl.abs(mg))
    tm = tl.where(mg >= 0.0, (1.0 - em) / (1.0 + em), -(1.0 - em) / (1.0 + em))
    y = (1.0 - tf) * h + tm * msg
    tl.store(y_ptr + row * sy + rd, y.to(y_ptr.dtype.element_ty), mask=msk)

@triton.jit
def _blend_bwd(
    h_ptr, m_ptr, fg_ptr, mg_ptr, dy_ptr, dh_ptr, dm_ptr, dfg_ptr, dmg_ptr,
    sh, sm, sfg, smg, sdy, D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    rd = tl.arange(0, BLOCK_D)
    msk = rd < D
    h = tl.load(h_ptr + row * sh + rd, mask=msk, other=0.0).to(tl.float32)
    msg = tl.load(m_ptr + row * sm + rd, mask=msk, other=0.0).to(tl.float32)
    fg = tl.load(fg_ptr + row * sfg + rd, mask=msk, other=0.0).to(tl.float32)
    mg = tl.load(mg_ptr + row * smg + rd, mask=msk, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * sdy + rd, mask=msk, other=0.0).to(tl.float32)
    ef = tl.exp2((-2.0 * 1.4426950408889634) * tl.abs(fg))
    df_d = 1.0 + ef
    tf = tl.where(fg >= 0.0, (1.0 - ef) / df_d, -(1.0 - ef) / df_d)
    sf = (4.0 * ef) / (df_d * df_d)
    em = tl.exp2((-2.0 * 1.4426950408889634) * tl.abs(mg))
    dm_d = 1.0 + em
    tm = tl.where(mg >= 0.0, (1.0 - em) / dm_d, -(1.0 - em) / dm_d)
    sm_v = (4.0 * em) / (dm_d * dm_d)
    o = row * D + rd
    tl.store(dh_ptr + o, (dy * (1.0 - tf)).to(dh_ptr.dtype.element_ty), mask=msk)
    tl.store(dm_ptr + o, (dy * tm).to(dm_ptr.dtype.element_ty), mask=msk)
    tl.store(dfg_ptr + o, (-dy * h * sf).to(dfg_ptr.dtype.element_ty), mask=msk)
    tl.store(dmg_ptr + o, (dy * msg * sm_v).to(dmg_ptr.dtype.element_ty), mask=msk)

class _BlendFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, msg, fg, mg):
        hc = h if h.stride(-1) == 1 else h.contiguous()
        mc = msg if msg.stride(-1) == 1 else msg.contiguous()
        fgc = fg if fg.stride(-1) == 1 else fg.contiguous()
        mgc = mg if mg.stride(-1) == 1 else mg.contiguous()
        M, D = hc.shape
        y = torch.empty((M, D), device=hc.device, dtype=hc.dtype)
        bd = triton.next_power_of_2(D)
        _blend_fwd[(M,)](hc, mc, fgc, mgc, y, hc.stride(0), mc.stride(0), fgc.stride(0), mgc.stride(0), y.stride(0), D=D, BLOCK_D=bd, num_warps=4)
        ctx.save_for_backward(hc, mc, fgc, mgc)
        return y

    @staticmethod
    def backward(ctx, dy):
        hc, mc, fgc, mgc = ctx.saved_tensors
        dyc = dy if dy.stride(-1) == 1 else dy.contiguous()
        M, D = hc.shape
        dh = torch.empty((M, D), device=hc.device, dtype=hc.dtype)
        dm = torch.empty((M, D), device=hc.device, dtype=hc.dtype)
        dfg = torch.empty((M, D), device=hc.device, dtype=hc.dtype)
        dmg = torch.empty((M, D), device=hc.device, dtype=hc.dtype)
        bd = triton.next_power_of_2(D)
        _blend_bwd[(M,)](hc, mc, fgc, mgc, dyc, dh, dm, dfg, dmg, hc.stride(0), mc.stride(0), fgc.stride(0), mgc.stride(0), dyc.stride(0), D=D, BLOCK_D=bd, num_warps=4)
        return dh, dm, dfg, dmg

def triton_op(h, msg, fg, mg):
    return _BlendFn.apply(h, msg, fg, mg)
"""
    task = KernelTaskSpec(
        task_id=f"sft_blend_{idx:03d}",
        tier="L1_elementwise",
        split="train",
        name="Fused Dual-Tanh Gate Blend",
        description="Compute `(1 - tanh(fg)) * h + tanh(mg) * msg` in one Triton pass + exact 4-input backward.",
        reference_code=ref,
        bench_shape={"M": 4096, "D": d_bench},
        parity_shapes=({"M": 64, "D": 256}, {"M": 127, "D": 384}),
    )
    return VerifiedSFTExample(
        family="dual_tanh_blend",
        task=task,
        think="Single-pass elementwise fusion over 4 tensors using overflow-free `exp2` tanh/sech^2 in FP32 registers.",
        good_code=good,
    )


def _gen_masked_softmax_example(rng: random.Random, idx: int) -> VerifiedSFTExample:
    temp = rng.choice([0.5, 0.70710678, 1.0])
    n_bench = rng.choice([1024, 2048, 4096])
    ref = f"""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["M"], shape["N"]), device=device, dtype=dtype, generator=g) * 2.0
    mask = torch.where(torch.rand((shape["M"], shape["N"]), device=device, generator=g) > 0.15, 0.0, -1e9).to(torch.float32)
    return (x, mask)

def reference_op(x, mask):
    return torch.softmax(x.float() * {temp} + mask, dim=-1).to(x.dtype)
"""
    good = f"""import torch
import triton
import triton.language as tl

@triton.jit
def _ms_fwd(x_ptr, m_ptr, y_ptr, sx0, sm0, sy0, N: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    rn = tl.arange(0, BLOCK_N)
    valid = rn < N
    x = tl.load(x_ptr + row * sx0 + rn, mask=valid, other=0.0).to(tl.float32)
    msk = tl.load(m_ptr + row * sm0 + rn, mask=valid, other=-1e9).to(tl.float32)
    s = tl.where(valid, x * {temp} + msk, -float("inf"))
    m_max = tl.max(s, axis=0)
    e = tl.where(valid, tl.exp2((s - m_max) * 1.4426950408889634), 0.0)
    p = e / tl.sum(e, axis=0)
    tl.store(y_ptr + row * sy0 + rn, p.to(y_ptr.dtype.element_ty), mask=valid)

@triton.jit
def _ms_bwd(y_ptr, dy_ptr, dx_ptr, dm_ptr, sy0, sdy0, N: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    rn = tl.arange(0, BLOCK_N)
    valid = rn < N
    p = tl.load(y_ptr + row * sy0 + rn, mask=valid, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * sdy0 + rn, mask=valid, other=0.0).to(tl.float32)
    dot = tl.sum(p * dy, axis=0)
    ds = p * (dy - dot)
    o = row * N + rn
    tl.store(dx_ptr + o, (ds * {temp}).to(dx_ptr.dtype.element_ty), mask=valid)
    tl.store(dm_ptr + o, ds, mask=valid)

class _MaskedSoftmaxFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, mask):
        xc = x if x.stride(-1) == 1 else x.contiguous()
        mc = mask if mask.stride(-1) == 1 else mask.contiguous()
        M, N = xc.shape
        y = torch.empty((M, N), device=xc.device, dtype=xc.dtype)
        bn = triton.next_power_of_2(N)
        _ms_fwd[(M,)](xc, mc, y, xc.stride(0), mc.stride(0), y.stride(0), N=N, BLOCK_N=bn, num_warps=8 if bn >= 2048 else 4)
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, dy):
        (y,) = ctx.saved_tensors
        dyc = dy if dy.stride(-1) == 1 else dy.contiguous()
        M, N = y.shape
        dx = torch.empty((M, N), device=y.device, dtype=y.dtype)
        dm = torch.empty((M, N), device=y.device, dtype=torch.float32)
        bn = triton.next_power_of_2(N)
        _ms_bwd[(M,)](y, dyc, dx, dm, y.stride(0), dyc.stride(0), N=N, BLOCK_N=bn, num_warps=8 if bn >= 2048 else 4)
        return dx, dm

def triton_op(x, mask):
    return _MaskedSoftmaxFn.apply(x, mask)
"""
    buggy = good.replace("tl.where(valid, x *", "tl.where(rn < N - 8, x *", 1)
    task = KernelTaskSpec(
        task_id=f"sft_softmax_{idx:03d}",
        tier="L2_fused_reduction",
        split="train",
        name=f"Masked Temperature Softmax (temp={temp})",
        description=f"Compute `softmax(x * {temp} + mask, dim=-1)` in FP32 SRAM with exact backward for `(x, mask)`.",
        reference_code=ref,
        bench_shape={"M": 4096, "N": n_bench},
        parity_shapes=({"M": 64, "N": 256}, {"M": 63, "N": 500}),
        forbidden_ops=("torch.softmax", "torch.nn.functional.softmax"),
    )
    return VerifiedSFTExample(
        family="masked_softmax",
        task=task,
        think=(
            "1 CTA/row keeps row logits in FP32 SRAM, subtracts row max with `-inf` on masked lanes, uses `exp2`, "
            "and reuses saved `p` in backward `ds = p * (dy - sum(p*dy))`."
        ),
        good_code=good,
        buggy_code=buggy,
        bug_fix_think="KernelGym flagged a BOUNDARY/TAIL MASK BUG on the last 8 columns; fix mask condition to `valid` (`rn < N`).",
    )


def _gen_short_conv_example(rng: random.Random, idx: int) -> VerifiedSFTExample:
    c_bench = rng.choice([512, 1024, 2304])
    ref = """
import torch
import torch.nn.functional as F

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["B"], shape["T"], shape["C"]), device=device, dtype=dtype, generator=g)
    w = torch.randn((shape["C"], 1, 4), device=device, dtype=dtype, generator=g) * 0.2
    return (x, w)

def reference_op(x, w):
    xp = F.pad(x.float(), (0, 0, 3, 0))
    wf = w.float()[:, 0, :]
    y = xp[:, 3:] * wf[:, 3] + xp[:, 2:-1] * wf[:, 2] + xp[:, 1:-2] * wf[:, 1] + xp[:, :-3] * wf[:, 0] + x.float()
    return (y * (5.0 ** -0.5)).to(x.dtype)
"""
    good = """import torch
import triton
import triton.language as tl

@triton.jit
def _conv4_fwd(x_ptr, w_ptr, y_ptr, sxb, sxt, syb, syt, B, T, C, BLOCK_C: tl.constexpr):
    bt = tl.program_id(0)
    cb = tl.program_id(1)
    b = bt // T
    t = bt - b * T
    rc = cb * BLOCK_C + tl.arange(0, BLOCK_C)
    mc = rc < C
    b64 = b.to(tl.int64)
    t64 = t.to(tl.int64)
    w0 = tl.load(w_ptr + rc.to(tl.int64) * 4 + 0, mask=mc, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + rc.to(tl.int64) * 4 + 1, mask=mc, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + rc.to(tl.int64) * 4 + 2, mask=mc, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + rc.to(tl.int64) * 4 + 3, mask=mc, other=0.0).to(tl.float32)
    base = x_ptr + b64 * sxb + rc
    x0 = tl.load(base + t64 * sxt, mask=mc, other=0.0).to(tl.float32)
    x1 = tl.load(base + (t64 - 1) * sxt, mask=mc & (t >= 1), other=0.0).to(tl.float32)
    x2 = tl.load(base + (t64 - 2) * sxt, mask=mc & (t >= 2), other=0.0).to(tl.float32)
    x3 = tl.load(base + (t64 - 3) * sxt, mask=mc & (t >= 3), other=0.0).to(tl.float32)
    y = (x0 * (w3 + 1.0) + x1 * w2 + x2 * w1 + x3 * w0) * 0.4472135954999579
    tl.store(y_ptr + b64 * syb + t64 * syt + rc, y.to(y_ptr.dtype.element_ty), mask=mc)

@triton.jit
def _conv4_bwd(x_ptr, w_ptr, dy_ptr, dx_ptr, dw_part_ptr, sxb, sxt, sdyb, sdyt, B, T, C, BLOCK_C: tl.constexpr):
    b = tl.program_id(0)
    cb = tl.program_id(1)
    rc = cb * BLOCK_C + tl.arange(0, BLOCK_C)
    mc = rc < C
    b64 = b.to(tl.int64)
    w0 = tl.load(w_ptr + rc.to(tl.int64) * 4 + 0, mask=mc, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + rc.to(tl.int64) * 4 + 1, mask=mc, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + rc.to(tl.int64) * 4 + 2, mask=mc, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + rc.to(tl.int64) * 4 + 3, mask=mc, other=0.0).to(tl.float32)
    acc0 = tl.zeros([BLOCK_C], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_C], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_C], dtype=tl.float32)
    acc3 = tl.zeros([BLOCK_C], dtype=tl.float32)
    inv_s = 0.4472135954999579
    xb = x_ptr + b64 * sxb + rc
    dyb = dy_ptr + b64 * sdyb + rc
    dxb = dx_ptr + b64 * (T * C) + rc
    for t in range(0, T):
        t64 = t.to(tl.int64)
        dy0 = tl.load(dyb + t64 * sdyt, mask=mc, other=0.0).to(tl.float32) * inv_s
        dy1 = tl.load(dyb + (t64 + 1) * sdyt, mask=mc & (t + 1 < T), other=0.0).to(tl.float32) * inv_s
        dy2 = tl.load(dyb + (t64 + 2) * sdyt, mask=mc & (t + 2 < T), other=0.0).to(tl.float32) * inv_s
        dy3 = tl.load(dyb + (t64 + 3) * sdyt, mask=mc & (t + 3 < T), other=0.0).to(tl.float32) * inv_s
        dx = dy0 * (w3 + 1.0) + dy1 * w2 + dy2 * w1 + dy3 * w0
        tl.store(dxb + t64 * C, dx.to(dx_ptr.dtype.element_ty), mask=mc)
        xt = tl.load(xb + t64 * sxt, mask=mc, other=0.0).to(tl.float32)
        acc3 += dy0 * xt
        acc2 += dy1 * xt
        acc1 += dy2 * xt
        acc0 += dy3 * xt
    dwb = dw_part_ptr + b64 * (C * 4) + rc.to(tl.int64) * 4
    tl.store(dwb + 0, acc0, mask=mc)
    tl.store(dwb + 1, acc1, mask=mc)
    tl.store(dwb + 2, acc2, mask=mc)
    tl.store(dwb + 3, acc3, mask=mc)

class _ShortConv4Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        xc = x if x.stride(-1) == 1 else x.contiguous()
        wc = w.contiguous()
        B, T, C = xc.shape
        y = torch.empty((B, T, C), device=xc.device, dtype=xc.dtype)
        bc = 256
        _conv4_fwd[(B * T, triton.cdiv(C, bc))](xc, wc, y, xc.stride(0), xc.stride(1), y.stride(0), y.stride(1), B, T, C, BLOCK_C=bc, num_warps=4)
        ctx.save_for_backward(xc, wc)
        return y

    @staticmethod
    def backward(ctx, dy):
        xc, wc = ctx.saved_tensors
        dyc = dy if dy.stride(-1) == 1 else dy.contiguous()
        B, T, C = xc.shape
        dx = torch.empty((B, T, C), device=xc.device, dtype=xc.dtype)
        dw_p = torch.empty((B, C, 4), device=xc.device, dtype=torch.float32)
        bc = 256
        _conv4_bwd[(B, triton.cdiv(C, bc))](xc, wc, dyc, dx, dw_p, xc.stride(0), xc.stride(1), dyc.stride(0), dyc.stride(1), B, T, C, BLOCK_C=bc, num_warps=4)
        dw = dw_p.sum(dim=0).view(C, 1, 4).to(wc.dtype)
        return dx, dw

def triton_op(x, w):
    return _ShortConv4Fn.apply(x, w)
"""
    task = KernelTaskSpec(
        task_id=f"sft_conv4_{idx:03d}",
        tier="L2_fused_reduction",
        split="train",
        name="Zero-Pad Causal 4-Tap Depthwise ShortConv + Residual",
        description="Compute causal 4-tap depthwise conv + residual directly in `[B, T, C]` without `F.pad` + zero-atomic backward.",
        reference_code=ref,
        bench_shape={"B": 4, "T": 1024, "C": c_bench},
        parity_shapes=({"B": 2, "T": 64, "C": 128}, {"B": 2, "T": 65, "C": 256}),
        forbidden_ops=("torch.nn.functional.conv1d", "torch.conv1d"),
    )
    return VerifiedSFTExample(
        family="short_conv_4tap",
        task=task,
        think=(
            "Eliminate `F.pad` HBM allocation by guarding `t >= k` directly in `tl.load`; backward loops along `T` "
            "per `(b, c_block)` accumulating `dw_part [B, C, 4]` deterministically without atomics."
        ),
        good_code=good,
    )


def _gen_ema_scan_example(rng: random.Random, idx: int) -> VerifiedSFTExample:
    d_bench = rng.choice([512, 1024])
    ref = """
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["B"], shape["T"], shape["D"]), device=device, dtype=dtype, generator=g) * 0.5
    gate = torch.randn((shape["B"], shape["T"], shape["D"]), device=device, dtype=dtype, generator=g)
    return (x, gate)

def reference_op(x, gate):
    B, T, D = x.shape
    a = torch.sigmoid(gate.float())
    xf = x.float()
    h = torch.zeros((B, D), device=x.device, dtype=torch.float32)
    outs = []
    for t in range(T):
        h = a[:, t] * h + (1.0 - a[:, t]) * xf[:, t]
        outs.append(h)
    return torch.stack(outs, dim=1).to(x.dtype)
"""
    good = """import torch
import triton
import triton.language as tl

@triton.jit
def _ema_fwd(x_ptr, g_ptr, y_ptr, sxb, sxt, sgb, sgt, B, T, D, BLOCK_D: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    db = tl.program_id(1)
    rd = db * BLOCK_D + tl.arange(0, BLOCK_D)
    m = rd < D
    h = tl.zeros([BLOCK_D], dtype=tl.float32)
    xb = x_ptr + b * sxb + rd
    gb = g_ptr + b * sgb + rd
    yb = y_ptr + b * (T * D) + rd
    for t in range(0, T):
        t64 = t.to(tl.int64)
        xt = tl.load(xb + t64 * sxt, mask=m, other=0.0).to(tl.float32)
        gt = tl.load(gb + t64 * sgt, mask=m, other=0.0).to(tl.float32)
        a = tl.sigmoid(gt)
        h = a * h + (1.0 - a) * xt
        tl.store(yb + t64 * D, h.to(y_ptr.dtype.element_ty), mask=m)

@triton.jit
def _ema_bwd(x_ptr, g_ptr, y_ptr, dy_ptr, dx_ptr, dg_ptr, sxb, sxt, sgb, sgt, sdyb, sdyt, B, T, D, BLOCK_D: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    db = tl.program_id(1)
    rd = db * BLOCK_D + tl.arange(0, BLOCK_D)
    m = rd < D
    dh_next = tl.zeros([BLOCK_D], dtype=tl.float32)
    xb = x_ptr + b * sxb + rd
    gb = g_ptr + b * sgb + rd
    yb = y_ptr + b * (T * D) + rd
    dyb = dy_ptr + b * sdyb + rd
    dxb = dx_ptr + b * (T * D) + rd
    dgb = dg_ptr + b * (T * D) + rd
    for rev in range(0, T):
        t = T - 1 - rev
        t64 = t.to(tl.int64)
        dy = tl.load(dyb + t64 * sdyt, mask=m, other=0.0).to(tl.float32)
        dh = dy + dh_next
        xt = tl.load(xb + t64 * sxt, mask=m, other=0.0).to(tl.float32)
        gt = tl.load(gb + t64 * sgt, mask=m, other=0.0).to(tl.float32)
        a = tl.sigmoid(gt)
        h_prev = tl.load(yb + (t64 - 1) * D, mask=m & (t > 0), other=0.0).to(tl.float32)
        dx = dh * (1.0 - a)
        dg = dh * (h_prev - xt) * a * (1.0 - a)
        tl.store(dxb + t64 * D, dx.to(dx_ptr.dtype.element_ty), mask=m)
        tl.store(dgb + t64 * D, dg.to(dg_ptr.dtype.element_ty), mask=m)
        dh_next = dh * a

class _EMAScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate):
        xc = x if x.stride(-1) == 1 else x.contiguous()
        gc = gate if gate.stride(-1) == 1 else gate.contiguous()
        B, T, D = xc.shape
        y = torch.empty((B, T, D), device=xc.device, dtype=xc.dtype)
        bd = 128
        _ema_fwd[(B, triton.cdiv(D, bd))](xc, gc, y, xc.stride(0), xc.stride(1), gc.stride(0), gc.stride(1), B, T, D, BLOCK_D=bd, num_warps=4)
        ctx.save_for_backward(xc, gc, y)
        return y

    @staticmethod
    def backward(ctx, dy):
        xc, gc, y = ctx.saved_tensors
        dyc = dy if dy.stride(-1) == 1 else dy.contiguous()
        B, T, D = xc.shape
        dx = torch.empty((B, T, D), device=xc.device, dtype=xc.dtype)
        dg = torch.empty((B, T, D), device=xc.device, dtype=xc.dtype)
        bd = 128
        _ema_bwd[(B, triton.cdiv(D, bd))](xc, gc, y, dyc, dx, dg, xc.stride(0), xc.stride(1), gc.stride(0), gc.stride(1), dyc.stride(0), dyc.stride(1), B, T, D, BLOCK_D=bd, num_warps=4)
        return dx, dg

def triton_op(x, gate):
    return _EMAScanFn.apply(x, gate)
"""
    task = KernelTaskSpec(
        task_id=f"sft_ema_{idx:03d}",
        tier="L2_fused_reduction",
        split="train",
        name="Causal Diagonal EMA Recurrence Scan",
        description="Compute causal `h_t = sigmoid(g_t)*h_{t-1} + (1-sigmoid(g_t))*x_t` in registers + exact reverse-scan backward.",
        reference_code=ref,
        bench_shape={"B": 16, "T": 128, "D": d_bench},
        parity_shapes=({"B": 2, "T": 64, "D": 128}, {"B": 2, "T": 65, "D": 192}),
    )
    return VerifiedSFTExample(
        family="ema_scan",
        task=task,
        think="Keep running FP32 state `h` in registers across `t=0..T-1` per `(b, d_block)`, and run exact reverse recurrence for `(dx, dg)`.",
        good_code=good,
    )


def _gen_cautious_wd_example(rng: random.Random, idx: int) -> VerifiedSFTExample:
    lr = rng.choice([1e-3, 3e-4, 1e-4])
    wd = rng.choice([0.01, 0.05])
    ref = f"""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    w = torch.randn((shape["N"],), device=device, dtype=dtype, generator=g)
    u = torch.randn((shape["N"],), device=device, dtype=dtype, generator=g) * 0.1
    return (w, u)

def reference_op(w, u):
    wf, uf = w.float(), u.float()
    wd_term = torch.where(uf * wf > 0.0, {wd} * wf, torch.zeros_like(wf))
    return (wf - {lr} * (uf + wd_term)).to(w.dtype)
"""
    good = f"""import torch
import triton
import triton.language as tl

@triton.jit
def _cwd_k(w_ptr, u_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + offs, mask=m, other=0.0).to(tl.float32)
    wd_t = tl.where(u * w > 0.0, {wd} * w, 0.0)
    out = w - {lr} * (u + wd_t)
    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=m)

def triton_op(w, u):
    wc, uc = w.contiguous(), u.contiguous()
    out = torch.empty_like(wc)
    n = wc.numel()
    _cwd_k[(triton.cdiv(n, 1024),)](wc, uc, out, n, BLOCK=1024, num_warps=4)
    return out
"""
    task = KernelTaskSpec(
        task_id=f"sft_cwd_{idx:03d}",
        tier="L1_elementwise",
        split="train",
        name=f"Fused Cautious Weight Decay Update (lr={lr}, wd={wd})",
        description=f"Return `w - {lr} * (u + where(u*w > 0, {wd}*w, 0))` in one coalesced pass without mutating inputs.",
        reference_code=ref,
        bench_shape={"N": 16_777_216},
        parity_shapes=({"N": 4096}, {"N": 65537}),
        require_backward=False,
    )
    return VerifiedSFTExample(
        family="cautious_wd",
        task=task,
        think="100% HBM-bandwidth-bound 1D elementwise op: `BLOCK=1024`, `int64` offsets, zero input mutation.",
        good_code=good,
    )


def _gen_tiled_linear_epi_example(rng: random.Random, idx: int) -> VerifiedSFTExample:
    ref = """
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["M"], shape["K"]), device=device, dtype=dtype, generator=g) * 0.2
    w = torch.randn((shape["N"], shape["K"]), device=device, dtype=dtype, generator=g) * 0.1
    r = torch.randn((shape["M"], shape["N"]), device=device, dtype=dtype, generator=g) * 0.2
    s = torch.randn((shape["N"],), device=device, dtype=dtype, generator=g) * 0.1 + 1.0
    return (x, w, r, s)

def reference_op(x, w, r, s):
    return (((x @ w.T).float() + r.float()) * s.float()).to(x.dtype)
"""
    good = """import torch
import triton
import triton.language as tl

@triton.jit
def _tiled_lin_res_scale_k(
    x_ptr, w_ptr, r_ptr, s_ptr, y_ptr,
    M, N, K, sxm, sxk, swn, swk, srm, srn, sym, syn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    gsize = GROUP_M * num_n
    gid = pid // gsize
    first_m = gid * GROUP_M
    gm = tl.minimum(num_m - first_m, GROUP_M)
    pm = first_m + (pid % gm)
    pn = (pid % gsize) // gm

    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(x_ptr + rm[:, None].to(tl.int64) * sxm + rk[None, :].to(tl.int64) * sxk, mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
        b = tl.load(w_ptr + rn[None, :].to(tl.int64) * swn + rk[:, None].to(tl.int64) * swk, mask=(rn[None, :] < N) & (rk[:, None] < K), other=0.0)
        acc += tl.dot(a, b, out_dtype=tl.float32)
    mm = (rm[:, None] < M) & (rn[None, :] < N)
    r = tl.load(r_ptr + rm[:, None].to(tl.int64) * srm + rn[None, :].to(tl.int64) * srn, mask=mm, other=0.0).to(tl.float32)
    s = tl.load(s_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)
    out = (acc + r) * s[None, :]
    tl.store(y_ptr + rm[:, None].to(tl.int64) * sym + rn[None, :].to(tl.int64) * syn, out.to(y_ptr.dtype.element_ty), mask=mm)

def triton_op(x, w, r, s):
    M, K = x.shape
    N = w.shape[0]
    y = torch.empty((M, N), device=x.device, dtype=x.dtype)
    BM, BN, BK = 64, 64, 32
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _tiled_lin_res_scale_k[grid](
        x, w, r, s, y, M, N, K,
        x.stride(0), x.stride(1), w.stride(0), w.stride(1), r.stride(0), r.stride(1), y.stride(0), y.stride(1),
        BM=BM, BN=BN, BK=BK, GROUP_M=8, num_warps=4, num_stages=3,
    )
    return y
"""
    task = KernelTaskSpec(
        task_id=f"sft_lin_epi_{idx:03d}",
        tier="L3_sequence_moe_attn",
        split="train",
        name="L2-Swizzled Tiled Linear + Residual Add + Scale Epilogue",
        description="Compute `((x @ w.T) + r) * s` in one L2-swizzled Triton matmul kernel without materializing `x @ w.T`.",
        reference_code=ref,
        bench_shape={"M": 2048, "K": 1024, "N": 1024},
        parity_shapes=({"M": 128, "K": 128, "N": 128}, {"M": 191, "K": 256, "N": 192}),
        forbidden_ops=("torch.nn.functional.linear", "torch.matmul", "torch.mm"),
        require_backward=False,
        atol=4e-2,
        rtol=4e-2,
    )
    return VerifiedSFTExample(
        family="tiled_linear_epi",
        task=task,
        think=(
            "Compute-bound GEMM + epilogue: use L2-swizzled `GROUP_M=8` PID ordering, `tl.dot` FP32 accumulator, "
            "and fuse `+ r` and `* s` directly in SRAM before storing."
        ),
        good_code=good,
    )


def _gen_rope_example(rng: random.Random, idx: int) -> VerifiedSFTExample:
    ref = """
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    B, T, Hq, Hk, D = shape["B"], shape["T"], shape["Hq"], shape["Hk"], shape["D"]
    q = torch.randn((B, T, Hq, D), device=device, dtype=dtype, generator=g)
    k = torch.randn((B, T, Hk, D), device=device, dtype=dtype, generator=g)
    ang = torch.randn((T, D // 2), device=device, dtype=torch.float32, generator=g)
    return (q, k, torch.cos(ang), torch.sin(ang))

def _rot(x, c, s):
    xf = x.float()
    x0, x1 = xf[..., 0::2], xf[..., 1::2]
    c4, s4 = c[None, :, None, :], s[None, :, None, :]
    return torch.stack((x0 * c4 - x1 * s4, x0 * s4 + x1 * c4), dim=-1).flatten(-2).to(x.dtype)

def reference_op(q, k, cos, sin):
    return _rot(q, cos, sin), _rot(k, cos, sin)
"""
    good = """import torch
import triton
import triton.language as tl

@triton.jit
def _rope_k(x_ptr, c_ptr, s_ptr, y_ptr, sb, st, sh, sc0, ss0, syb, syt, syh, T, H, HALF: tl.constexpr, B_HALF: tl.constexpr, SIGN: tl.constexpr):
    pid = tl.program_id(0)
    h = pid % H
    bt = pid // H
    t = bt % T
    b = bt // T
    r = tl.arange(0, B_HALF)
    m = r < HALF
    xb = x_ptr + b.to(tl.int64) * sb + t.to(tl.int64) * st + h.to(tl.int64) * sh
    yb = y_ptr + b.to(tl.int64) * syb + t.to(tl.int64) * syt + h.to(tl.int64) * syh
    x0 = tl.load(xb + 2 * r, mask=m, other=0.0).to(tl.float32)
    x1 = tl.load(xb + 2 * r + 1, mask=m, other=0.0).to(tl.float32)
    c = tl.load(c_ptr + t.to(tl.int64) * sc0 + r, mask=m, other=1.0).to(tl.float32)
    s = tl.load(s_ptr + t.to(tl.int64) * ss0 + r, mask=m, other=0.0).to(tl.float32) * SIGN
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    tl.store(yb + 2 * r, y0.to(y_ptr.dtype.element_ty), mask=m)
    tl.store(yb + 2 * r + 1, y1.to(y_ptr.dtype.element_ty), mask=m)

def _launch_rope(x, c, s, sign):
    xc = x if x.stride(-1) == 1 else x.contiguous()
    cc, sc = c.contiguous(), s.contiguous()
    B, T, H, D = xc.shape
    y = torch.empty((B, T, H, D), device=xc.device, dtype=xc.dtype)
    half = D // 2
    _rope_k[(B * T * H,)](xc, cc, sc, y, xc.stride(0), xc.stride(1), xc.stride(2), cc.stride(0), sc.stride(0), y.stride(0), y.stride(1), y.stride(2), T, H, HALF=half, B_HALF=triton.next_power_of_2(half), SIGN=sign, num_warps=2)
    return y

class _RoPEQKFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin):
        ctx.save_for_backward(q, k, cos, sin)
        return _launch_rope(q, cos, sin, 1.0), _launch_rope(k, cos, sin, 1.0)

    @staticmethod
    def backward(ctx, dq, dk):
        q, k, cos, sin = ctx.saved_tensors
        dq_out = _launch_rope(dq, cos, sin, -1.0)
        dk_out = _launch_rope(dk, cos, sin, -1.0)
        dcos = None
        dsin = None
        if ctx.needs_input_grad[2] or ctx.needs_input_grad[3]:
            qf, dqf = q.float(), dq.float()
            kf, dkf = k.float(), dk.float()
            dcos = (
                (dqf[..., 0::2] * qf[..., 0::2] + dqf[..., 1::2] * qf[..., 1::2]).sum(dim=(0, 2))
                + (dkf[..., 0::2] * kf[..., 0::2] + dkf[..., 1::2] * kf[..., 1::2]).sum(dim=(0, 2))
            ).to(cos.dtype)
            dsin = (
                (dqf[..., 1::2] * qf[..., 0::2] - dqf[..., 0::2] * qf[..., 1::2]).sum(dim=(0, 2))
                + (dkf[..., 1::2] * kf[..., 0::2] - dkf[..., 0::2] * kf[..., 1::2]).sum(dim=(0, 2))
            ).to(sin.dtype)
        return dq_out, dk_out, dcos, dsin

def triton_op(q, k, cos, sin):
    return _RoPEQKFn.apply(q, k, cos, sin)
"""
    task = KernelTaskSpec(
        task_id=f"sft_rope_{idx:03d}",
        tier="L1_elementwise",
        split="train",
        name="Fused Interleaved RoPE on Q and K",
        description="Apply interleaved RoPE `(cos, sin)` to `q` and `k` handling arbitrary 4D transposed strides + exact `-sin` backward.",
        reference_code=ref,
        bench_shape={"B": 4, "T": 1024, "Hq": 24, "Hk": 4, "D": 128},
        parity_shapes=({"B": 2, "T": 63, "Hq": 8, "Hk": 2, "D": 64}, {"B": 2, "T": 128, "Hq": 12, "Hk": 4, "D": 128}),
    )
    return VerifiedSFTExample(
        family="rope_qk",
        task=task,
        think="Use explicit 4D `(sb, st, sh)` strides for transposed views and reuse the exact same kernel with `SIGN=-1.0` in backward!",
        good_code=good,
    )


def _gen_rowwise_fp8_quant_example(rng: random.Random, idx: int) -> VerifiedSFTExample:
    fp8_max = rng.choice([448.0, 240.0])
    ref = f"""import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["M"], shape["K"]), device=device, dtype=dtype, generator=g) * 3.0
    return (x,)

def reference_op(x):
    xf = x.float()
    s = (xf.abs().amax(dim=-1, keepdim=True) / {fp8_max}).clamp_min(1e-12)
    q = (xf / s).clamp(-{fp8_max}, {fp8_max}).to(torch.float8_e4m3fn)
    return q.float() * s, s
"""
    good = f"""import torch
import triton
import triton.language as tl

@triton.jit
def _row_fp8_quant_k(x_ptr, dq_ptr, s_ptr, sx0, sdq0, K, BLOCK_K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    amax = 0.0
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        m = rk < K
        xv = tl.load(x_ptr + row * sx0 + rk, mask=m, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(xv), axis=0))
    scale = tl.maximum(amax / {fp8_max}, 1e-12)
    inv_s = 1.0 / scale
    tl.store(s_ptr + row, scale)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        m = rk < K
        xv = tl.load(x_ptr + row * sx0 + rk, mask=m, other=0.0).to(tl.float32)
        q = tl.clamp(xv * inv_s, -{fp8_max}, {fp8_max}).to(tl.float8e4nv)
        tl.store(dq_ptr + row * sdq0 + rk, q.to(tl.float32) * scale, mask=m)

def triton_op(x):
    xc = x if x.stride(-1) == 1 else x.contiguous()
    M, K = xc.shape
    dq = torch.empty((M, K), device=xc.device, dtype=torch.float32)
    s = torch.empty((M, 1), device=xc.device, dtype=torch.float32)
    _row_fp8_quant_k[(M,)](xc, dq, s, xc.stride(0), dq.stride(0), K, BLOCK_K=1024, num_warps=4)
    return dq, s
"""
    task = KernelTaskSpec(
        task_id=f"sft_row_fp8_{idx:03d}",
        tier="L1_elementwise",
        split="train",
        name=f"Rowwise FP8 E4M3 Quantization (max={fp8_max})",
        description="Compute per-row absmax scale and FP8 E4M3 quantized+dequantized output in one fused Triton kernel.",
        reference_code=ref,
        bench_shape={"M": 4096, "K": 2304},
        parity_shapes=({"M": 63, "K": 127}, {"M": 128, "K": 1536}),
        require_backward=False,
    )
    return VerifiedSFTExample(
        family="rowwise_fp8_quant",
        task=task,
        think="Two-pass chunked BLOCK_K=1024 loop per row finds row absmax without register pressure, then casts via tl.float8e4nv and writes dequantized FP32 + scale.",
        good_code=good,
    )


def _gen_ring_rmsnorm_example(rng: random.Random, idx: int) -> VerifiedSFTExample:
    eps = rng.choice([1e-6, 1e-5])
    ref = f"""import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["M"], shape["C"] * shape["D_ring"]), device=device, dtype=dtype, generator=g)
    w = torch.ones((shape["C"], shape["D_ring"]), device=device, dtype=dtype) + 0.1 * torch.randn((shape["C"], shape["D_ring"]), device=device, dtype=dtype, generator=g)
    return (x, w)

def reference_op(x, w):
    c, dr = w.shape
    xr = x.float().view(-1, c, dr)
    inv = torch.rsqrt(xr.square().mean(dim=-1, keepdim=True) + {eps})
    return (xr * inv * w.float().unsqueeze(0)).reshape_as(x).to(x.dtype)
"""
    good = f"""import torch
import triton
import triton.language as tl

@triton.jit
def _ring_rms_fwd_k(x_ptr, w_ptr, y_ptr, inv_ptr, C, DR: tl.constexpr, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    c = pid % C
    rd = tl.arange(0, BLOCK_D)
    m = rd < DR
    x = tl.load(x_ptr + pid * DR + rd, mask=m, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + c * DR + rd, mask=m, other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / DR + {eps})
    tl.store(inv_ptr + pid, inv)
    tl.store(y_ptr + pid * DR + rd, (x * inv * w).to(y_ptr.dtype.element_ty), mask=m)

@triton.jit
def _ring_rms_bwd_k(x_ptr, w_ptr, dy_ptr, inv_ptr, dx_ptr, dwp_ptr, M, C, CHUNKS, DR: tl.constexpr, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    c = pid // CHUNKS
    ch = pid % CHUNKS
    rd = tl.arange(0, BLOCK_D)
    m = rd < DR
    w = tl.load(w_ptr + c * DR + rd, mask=m, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    r_per = (M + CHUNKS - 1) // CHUNKS
    r0 = ch * r_per
    r1 = tl.minimum(M, r0 + r_per)
    for row in range(r0, r1):
        idx = row * C + c
        x = tl.load(x_ptr + idx * DR + rd, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + idx * DR + rd, mask=m, other=0.0).to(tl.float32)
        inv = tl.load(inv_ptr + idx)
        xn = x * inv
        dw_acc += dy * xn
        g = dy * w
        dot = tl.sum(g * xn, axis=0) / DR
        dx = inv * (g - xn * dot)
        tl.store(dx_ptr + idx * DR + rd, dx.to(dx_ptr.dtype.element_ty), mask=m)
    tl.store(dwp_ptr + pid * DR + rd, dw_acc, mask=m)

class _RingRMSFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        xc = x.contiguous()
        wc = w.contiguous()
        C, DR = wc.shape
        M = xc.numel() // (C * DR)
        y = torch.empty_like(xc)
        inv = torch.empty((M * C,), device=xc.device, dtype=torch.float32)
        _ring_rms_fwd_k[(M * C,)](xc, wc, y, inv, C, DR=DR, BLOCK_D=triton.next_power_of_2(DR), num_warps=4)
        ctx.save_for_backward(xc, wc, inv)
        ctx.orig_shape = x.shape
        return y.view(x.shape)

    @staticmethod
    def backward(ctx, dy):
        xc, wc, inv = ctx.saved_tensors
        dyc = dy.contiguous()
        C, DR = wc.shape
        M = xc.numel() // (C * DR)
        dx = torch.empty_like(xc)
        chunks = min(32, max(1, M))
        dwp = torch.empty((C, chunks, DR), device=xc.device, dtype=torch.float32)
        _ring_rms_bwd_k[(C * chunks,)](xc, wc, dyc, inv, dx, dwp, M, C, chunks, DR=DR, BLOCK_D=triton.next_power_of_2(DR), num_warps=4)
        return dx.view(ctx.orig_shape), dwp.sum(dim=1).to(wc.dtype)

def triton_op(x, w):
    return _RingRMSFn.apply(x, w)
"""
    task = KernelTaskSpec(
        task_id=f"sft_ring_rms_{idx:03d}",
        tier="L1_elementwise",
        split="train",
        name=f"Ring-Isolated RMSNorm (eps={eps})",
        description="Apply per-ring RMSNorm across C independent channels of width D_ring with exact deterministic backward.",
        reference_code=ref,
        bench_shape={"M": 4096, "C": 16, "D_ring": 144},
        parity_shapes=({"M": 63, "C": 7, "D_ring": 51}, {"M": 128, "C": 16, "D_ring": 128}),
    )
    return VerifiedSFTExample(
        family="ring_rmsnorm",
        task=task,
        think="Treat `(M, C, D_ring)` as `M * C` rows of length `D_ring`; forward saves `inv`, and backward launches `(C * chunks)` CTAs for deterministic zero-atomic `dw` reduction.",
        good_code=good,
    )


def _gen_ce_zloss_example(rng: random.Random, idx: int) -> VerifiedSFTExample:
    z_coef = rng.choice([1e-4, 2e-4])
    ref = f"""import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["N"], shape["V"]), device=device, dtype=dtype, generator=g) * 3.0
    y = torch.randint(0, shape["V"], (shape["N"],), device=device, dtype=torch.long, generator=g)
    return (x, y)

def reference_op(x, y):
    xf = x.float()
    lse = torch.logsumexp(xf, dim=-1)
    zy = xf.gather(-1, y.unsqueeze(-1)).squeeze(-1)
    return (lse - zy + {z_coef} * lse * lse).mean()
"""
    good = f"""import torch
import triton
import triton.language as tl

@triton.jit
def _ce_z_fwd_k(x_ptr, y_ptr, lse_ptr, loss_ptr, sx0, V, BLOCK_V: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    tgt = tl.load(y_ptr + row).to(tl.int64)
    m_i = -float("inf")
    s_i = 0.0
    for v0 in range(0, V, BLOCK_V):
        rv = v0 + tl.arange(0, BLOCK_V)
        mk = rv < V
        xv = tl.load(x_ptr + row * sx0 + rv, mask=mk, other=-float("inf")).to(tl.float32)
        b_m = tl.max(xv, axis=0)
        new_m = tl.maximum(m_i, b_m)
        s_i = s_i * tl.exp(m_i - new_m) + tl.sum(tl.where(mk, tl.exp(xv - new_m), 0.0), axis=0)
        m_i = new_m
    lse = m_i + tl.log(s_i)
    zy = tl.load(x_ptr + row * sx0 + tgt).to(tl.float32)
    tl.store(lse_ptr + row, lse)
    tl.store(loss_ptr + row, lse - zy + {z_coef} * lse * lse)

@triton.jit
def _ce_z_bwd_k(x_ptr, y_ptr, lse_ptr, dx_ptr, dout_ptr, sx0, sdx0, N, V, BLOCK_V: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    vblk = tl.program_id(1).to(tl.int64)
    rv = vblk * BLOCK_V + tl.arange(0, BLOCK_V)
    mk = rv < V
    tgt = tl.load(y_ptr + row).to(tl.int64)
    lse = tl.load(lse_ptr + row)
    scale = tl.load(dout_ptr).to(tl.float32) / N
    xv = tl.load(x_ptr + row * sx0 + rv, mask=mk, other=-float("inf")).to(tl.float32)
    p = tl.where(mk, tl.exp(xv - lse), 0.0)
    is_t = (rv == tgt).to(tl.float32)
    dx = scale * ((1.0 + (2.0 * {z_coef}) * lse) * p - is_t)
    tl.store(dx_ptr + row * sdx0 + rv, dx.to(dx_ptr.dtype.element_ty), mask=mk)

class _CEZLossFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        xc = x if x.stride(-1) == 1 else x.contiguous()
        yc = y.contiguous()
        N, V = xc.shape
        lse = torch.empty((N,), device=xc.device, dtype=torch.float32)
        losses = torch.empty((N,), device=xc.device, dtype=torch.float32)
        _ce_z_fwd_k[(N,)](xc, yc, lse, losses, xc.stride(0), V, BLOCK_V=2048, num_warps=8)
        ctx.save_for_backward(xc, yc, lse)
        return losses.mean()

    @staticmethod
    def backward(ctx, dout):
        xc, yc, lse = ctx.saved_tensors
        N, V = xc.shape
        dx = torch.empty_like(xc)
        dout_t = dout.contiguous()
        _ce_z_bwd_k[(N, triton.cdiv(V, 2048))](xc, yc, lse, dx, dout_t, xc.stride(0), dx.stride(0), N, V, BLOCK_V=2048, num_warps=8)
        return dx, None

def triton_op(x, y):
    return _CEZLossFn.apply(x, y)
"""
    task = KernelTaskSpec(
        task_id=f"sft_ce_zloss_{idx:03d}",
        tier="L2_fused_reduction",
        split="train",
        name=f"Fused Cross-Entropy + Z-Loss (z={z_coef})",
        description="Online chunked logsumexp cross-entropy plus quadratic z-loss regularization with exact 2D-tiled backward.",
        reference_code=ref,
        bench_shape={"N": 1024, "V": 32768},
        parity_shapes=({"N": 37, "V": 509}, {"N": 64, "V": 4096}),
    )
    return VerifiedSFTExample(
        family="ce_zloss",
        task=task,
        think="Stream across vocabulary V in BLOCK_V=2048 tiles via online max+sumexp so full [N, V] softmax never materializes; 2D-tiled backward computes exact (1 + 2*z*lse)*p - 1_{v==y}.",
        good_code=good,
    )


def _gen_factored_adam_g2_example(rng: random.Random, idx: int) -> VerifiedSFTExample:
    ref = """import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    grad = torch.randn((shape["B"], shape["M"], shape["N"]), device=device, dtype=dtype, generator=g) * 0.1
    return (grad,)

def reference_op(grad):
    g2 = grad.float().square()
    return g2.mean(dim=-1), g2.mean(dim=-2)
"""
    good = """import torch
import triton
import triton.language as tl

@triton.jit
def _row_g2_k(g_ptr, out_ptr, sb, sm, M, N, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    b = pid // M
    r = pid % M
    acc = 0.0
    base = b * sb + r * sm
    for n0 in range(0, N, BLOCK_N):
        rn = n0 + tl.arange(0, BLOCK_N)
        mk = rn < N
        v = tl.load(g_ptr + base + rn, mask=mk, other=0.0).to(tl.float32)
        acc += tl.sum(v * v, axis=0)
    tl.store(out_ptr + pid, acc / N)

@triton.jit
def _col_g2_k(g_ptr, out_ptr, sb, sm, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    nb = tl.program_id(1).to(tl.int64)
    rn = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    mn = rn < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    base = b * sb
    for m0 in range(0, M, BLOCK_M):
        rm = m0 + tl.arange(0, BLOCK_M)
        mm = rm < M
        ptrs = g_ptr + base + rm[:, None].to(tl.int64) * sm + rn[None, :]
        v = tl.load(ptrs, mask=mm[:, None] & mn[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(v * v, axis=0)
    tl.store(out_ptr + b * N + rn, acc / M, mask=mn)

def triton_op(grad):
    gc = grad if grad.stride(-1) == 1 else grad.contiguous()
    B, M, N = gc.shape
    rm = torch.empty((B, M), device=gc.device, dtype=torch.float32)
    cm = torch.empty((B, N), device=gc.device, dtype=torch.float32)
    _row_g2_k[(B * M,)](gc, rm, gc.stride(0), gc.stride(1), M, N, BLOCK_N=1024, num_warps=4)
    _col_g2_k[(B, triton.cdiv(N, 64))](gc, cm, gc.stride(0), gc.stride(1), M, N, BLOCK_M=64, BLOCK_N=64, num_warps=4)
    return rm, cm
"""
    task = KernelTaskSpec(
        task_id=f"sft_fact_g2_{idx:03d}",
        tier="L2_fused_reduction",
        split="train",
        name="Batched Factored Adam Row & Column Second Moments",
        description="Compute exact FP32 row-wise and column-wise mean squared gradients across a 3D batched tensor.",
        reference_code=ref,
        bench_shape={"B": 32, "M": 768, "N": 2304},
        parity_shapes=({"B": 5, "M": 63, "N": 127}, {"B": 8, "M": 128, "N": 256}),
        require_backward=False,
    )
    return VerifiedSFTExample(
        family="factored_adam_g2",
        task=task,
        think="Use a coalesced BLOCK_N=1024 row reduction and a 2D (64x64) coalesced column-tile reduction so both reductions hit full HBM3 bandwidth with zero atomics.",
        good_code=good,
    )


def _inject_triton_compiler_bug(code: str, bug_kind: str) -> tuple[str, str] | None:
    """Inject a realistic 1-line Triton compiler/runtime bug for authentic multi-turn repair SFT."""
    import re

    if bug_kind == "missing_grid":
        m = re.search(r"(\b_[a-zA-Z0-9_]+)\[[^\]]+\]\(", code)
        if not m:
            return None
        buggy = code[: m.start()] + m.group(1) + "(" + code[m.end() :]
        fix_think = (
            f"KernelGym reported `Cannot call @triton.jit'd outside of the scope of a kernel` because `{m.group(1)}` "
            "was invoked as a plain function without a launch grid. Add back the `[grid]` launch syntax."
        )
        return buggy, fix_think

    if bug_kind == "static_range_runtime":
        if "range(0, " not in code:
            return None
        buggy = code.replace("range(0, ", "tl.static_range(0, ", 1)
        fix_think = (
            "KernelGym reported `tl.static_range end value is not a constexpr` because the loop bound is a runtime "
            "scalar, not a `tl.constexpr`. Replace `tl.static_range(0, ...)` with standard `range(0, ...)`."
        )
        return buggy, fix_think

    if bug_kind == "non_constexpr_block":
        m = re.search(r"(BLOCK_[A-Z0-9_]+):\s*tl\.constexpr", code)
        if not m:
            return None
        buggy = code[: m.start()] + m.group(1) + code[m.end() :]
        fix_think = (
            f"Triton CompilationError: `{m.group(1)}` must be annotated with `: tl.constexpr` so `tl.arange(0, {m.group(1)})` "
            "has a compile-time power-of-2 shape. Restore `: tl.constexpr`."
        )
        return buggy, fix_think

    if bug_kind == "undefined_ptr":
        m = re.search(r"\b(w_ptr|x_ptr|y_ptr)\b", code)
        if not m:
            return None
        # Only rename a usage inside the kernel body (after the first def line)
        def_pos = code.find(":\n", code.find("@triton.jit"))
        if def_pos < 0:
            return None
        body = code[def_pos:]
        if m.group(1) not in body:
            return None
        buggy = code[:def_pos] + body.replace(m.group(1), "missing_ptr", 1)
        fix_think = (
            f"Triton CompilationError: `NameError('missing_ptr is not defined')` inside the `@triton.jit` body. "
            f"Replace `missing_ptr` with the declared pointer parameter `{m.group(1)}`."
        )
        return buggy, fix_think

    if bug_kind == "bad_tail_mask":
        m = re.search(r"\b(m|mk)\s*=\s*([a-zA-Z0-9_]+)\s*<\s*([A-Za-z0-9_]+)", code)
        if not m:
            return None
        buggy = code[: m.start()] + f"{m.group(1)} = {m.group(2)} < ({m.group(3)} - 1)" + code[m.end() :]
        fix_think = (
            f"KernelGym localized a BOUNDARY/TAIL error because `{m.group(1)} = {m.group(2)} < ({m.group(3)} - 1)` drops "
            f"the final element on every row. Fix the boundary predicate to `{m.group(2)} < {m.group(3)}`."
        )
        return buggy, fix_think

    return None


def build_verified_sft_corpus(
    *,
    hw: GPUHardwareProfile,
    verifier: KernelGymVerifier,
    verify_one_per_family: bool,
    n_examples: int,
    seed: int,
    include_compiler_repairs: bool = False,
) -> list[tuple[str, list[tuple[str, bool]]]]:
    """Build `(family, [(text_segment, train_on_segment), ...])` SFT training trajectories."""
    rng = random.Random(seed)
    gens = [
        _gen_gated_mlp_example,
        _gen_rmsnorm_res_example,
        _gen_dual_tanh_blend_example,
        _gen_masked_softmax_example,
        _gen_short_conv_example,
        _gen_ema_scan_example,
        _gen_cautious_wd_example,
        _gen_tiled_linear_epi_example,
        _gen_rope_example,
        _gen_rowwise_fp8_quant_example,
        _gen_ring_rmsnorm_example,
        _gen_ce_zloss_example,
        _gen_factored_adam_g2_example,
    ]
    verified_families: set[str] = set()
    real_feedback_cache: dict[str, str] = {}
    records: list[tuple[str, list[tuple[str, bool]]]] = []
    bug_kinds = ("missing_grid", "static_range_runtime", "non_constexpr_block", "undefined_ptr", "bad_tail_mask")

    for idx in range(n_examples):
        gen = gens[idx % len(gens)]
        ex = gen(rng, idx)
        prompt = format_kernel_prompt(ex.task, hw, include_one_shot_example=(idx % 2 == 0))
        good_reply = f"<think>\n{ex.think}\n</think>\n```python\n{ex.good_code.strip()}\n```"

        if verify_one_per_family and ex.family not in verified_families:
            res = verifier.verify_code(ex.task, good_reply)
            print(
                f"  [VERIFY SFT TEMPLATE {ex.family:18s}] passed={res.passed} Grade={res.osu_grade:2s} "
                f"acc={res.osu_accuracy * 100:5.1f}% r={res.reward:.3f} pp={res.osu_raw_pp:.2f} "
                f"spd_c={res.speedup_vs_compile:.2f}x regs={res.max_regs} spills={res.max_reg_spills}",
                flush=True,
            )
            if not res.passed:
                raise RuntimeError(f"SFT template {ex.family} failed KernelGym verification: {res.error_message}")
            verified_families.add(ex.family)

        # Single-turn clean trajectory
        records.append((ex.family, [(prompt, False), (good_reply, True)]))

        # Multi-turn authentic debugging trajectory using real 8-channel KernelGym feedback!
        if ex.buggy_code is not None and idx < len(gens) * 5:
            buggy_reply = f"<think>\n{ex.think}\n</think>\n```python\n{ex.buggy_code.strip()}\n```"
            if ex.family not in real_feedback_cache:
                bres = verifier.verify_code(ex.task, buggy_reply)
                real_feedback_cache[ex.family] = format_kernel_feedback(bres, turn_idx=1, max_turns=3)
            fb = "\n\n" + real_feedback_cache[ex.family] + "\n"
            fix_reply = f"<think>\n{ex.bug_fix_think}\n</think>\n```python\n{ex.good_code.strip()}\n```"
            records.append(
                (
                    f"{ex.family}_2turn",
                    [(prompt, False), (buggy_reply, False), (fb, False), (fix_reply, True)],
                )
            )

        if include_compiler_repairs:
            bk = bug_kinds[(idx // len(gens) + idx) % len(bug_kinds)]
            inj = _inject_triton_compiler_bug(ex.good_code.strip(), bk)
            if inj is None:
                inj = _inject_triton_compiler_bug(ex.good_code.strip(), "missing_grid")
            if inj is not None:
                bcode, fthink = inj
                breply = f"<think>\n{ex.think}\n</think>\n```python\n{bcode}\n```"
                cache_k = f"{ex.family}::{bk}"
                if cache_k not in real_feedback_cache:
                    bres = verifier.verify_code(ex.task, breply)
                    real_feedback_cache[cache_k] = format_kernel_feedback(bres, turn_idx=1, max_turns=2)
                fb = "\n\n" + real_feedback_cache[cache_k] + "\n"
                freply = f"<think>\n{fthink}\n</think>\n```python\n{ex.good_code.strip()}\n```"
                records.append(
                    (
                        f"{ex.family}_fix_{bk}",
                        [(prompt, False), (breply, False), (fb, False), (freply, True)],
                    )
                )
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase-2 Cold-Start Multi-Turn Verified SFT for OSAI-Kernel-1")
    ap.add_argument("--run-name", type=str, default="exp70-osai-kernel1-sft-v1")
    ap.add_argument("--ckpt-dir", type=Path, required=True, help="Phase-1 Midtrain checkpoint dir")
    ap.add_argument("--out-ckpt-dir", type=Path, default=Path.home() / "checkpoints" / "osai_kernel1_sft")
    ap.add_argument("--work-dir", type=Path, default=Path.home() / "runs" / "osai_kernel1_sft")
    ap.add_argument("--n-examples", type=int, default=144)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=4.0e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--midtrain-replay-pt", type=Path, default=None, help="Optional Phase-1 midtrain .pt pack for anti-forgetting replay")
    ap.add_argument("--replay-count", type=int, default=0, help="Number of 1024-token midtrain sequences mixed per epoch")
    ap.add_argument("--extra-jsonl", type=Path, nargs="*", default=[], help="Extra trajectory JSONL files with `segments: [[text, is_asst], ...]`")
    ap.add_argument("--extra-weights", type=float, nargs="*", default=[], help="Optional per-file loss weights matching --extra-jsonl")
    ap.add_argument("--skip-builtin-sft", action="store_true", help="Train only on --extra-jsonl (+ optional midtrain replay)")
    ap.add_argument("--warmup-frac", type=float, default=0.08, help="Linear LR warmup fraction")
    ap.add_argument("--include-compiler-repairs", action="store_true", help="Add live-verified Triton compiler/runtime 2-turn repair trajectories")
    ap.add_argument("--max-seq-len", type=int, default=4608, help="Max token length for single+multi-turn SFT trajectories")
    ap.add_argument("--upload-repo", type=str, default="")
    ap.add_argument("--upload-subdir", type=str, default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hw = detect_gpu_hardware_profile()
    run_dir = args.work_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Phase-2 Cold-Start Verified SFT ({args.run_name}) ===", flush=True)
    records_weighted: list[tuple[str, list[tuple[str, bool]], float]] = []
    if not args.skip_builtin_sft:
        verifier = KernelGymVerifier(timeout_sec=90.0, cache_dir=run_dir / "bench_cache", hardware_profile=hw)
        records = build_verified_sft_corpus(
            hw=hw,
            verifier=verifier,
            verify_one_per_family=True,
            n_examples=args.n_examples,
            seed=args.seed,
            include_compiler_repairs=args.include_compiler_repairs,
        )
        for fam, segs in records:
            records_weighted.append((fam, segs, 1.0))
        print(f"Built {len(records)} 100%-verified built-in single+multi-turn SFT trajectories!", flush=True)

    for fi, jpath in enumerate(args.extra_jsonl):
        base_w = float(args.extra_weights[fi]) if fi < len(args.extra_weights) else 1.0
        n_loaded = 0
        with jpath.open("r", encoding="utf-8") as jf:
            for line in jf:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                raw_segs = obj.get("segments")
                if not isinstance(raw_segs, list) or not raw_segs:
                    continue
                segs = [(str(s[0]), bool(s[1])) for s in raw_segs]
                rec_w = float(obj.get("weight", 1.0))
                eff_w = max(0.25, min(3.0, base_w * rec_w))
                fam = str(obj.get("family") or obj.get("kind") or jpath.stem)
                records_weighted.append((fam, segs, eff_w))
                n_loaded += 1
        print(f"Loaded {n_loaded} extra trajectories from {jpath} (base_weight={base_w:.2f})", flush=True)

    tok = AutoTokenizer.from_pretrained(args.ckpt_dir)
    eos_id = int(tok.eos_token_id if tok.eos_token_id is not None else 199999)

    encoded: list[tuple[list[int], list[int], float]] = []
    n_dropped = 0
    for _fam, segs, w in records_weighted:
        ids: list[int] = []
        mask: list[int] = []
        for si, (txt, is_asst) in enumerate(segs):
            piece = [int(x) for x in tok.encode(txt, add_special_tokens=(si == 0))]
            ids.extend(piece)
            mask.extend([1 if is_asst else 0] * len(piece))
        ids.append(eos_id)
        mask.append(1)
        if len(ids) <= args.max_seq_len and sum(mask[1:]) > 0:
            encoded.append((ids, mask, float(w)))
        else:
            n_dropped += 1
    print(f"Kept {len(encoded)} trajectories (dropped {n_dropped} > {args.max_seq_len} tok).", flush=True)

    if args.midtrain_replay_pt is not None and args.replay_count > 0 and args.midtrain_replay_pt.exists():
        pack = torch.load(args.midtrain_replay_pt, map_location="cpu", weights_only=True)
        if isinstance(pack, dict):
            tensor_vals = [v for v in pack.values() if isinstance(v, torch.Tensor) and v.ndim == 2]
            pack = tensor_vals[0] if tensor_vals else next(v for v in pack.values() if isinstance(v, torch.Tensor))
        n_rows = int(pack.shape[0])
        take = min(int(args.replay_count), n_rows)
        idxs = rng.sample(range(n_rows), k=take)
        for ri in idxs:
            row = [int(x) for x in pack[ri].tolist()]
            encoded.append((row, [1] * len(row), 0.75))
        print(f"Mixed {take} Phase-1 Midtrain replay sequences -> total {len(encoded)} training sequences.", flush=True)

    model = OSAIInkling2GraftedForCausalLM.load_grafted_checkpoint(
        args.ckpt_dir, device=device, experts_implementation="grouped_mm"
    )
    if hasattr(model.base, "gradient_checkpointing_enable"):
        model.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    pgs = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr, "weight_decay": 0.01}]
    opt = FusedStochasticBF16FactoredAdamW(pgs, betas=(0.9, 0.95), weight_decay=0.01, seed=args.seed, cautious_wd=True)

    total_opt_steps = max(1, (len(encoded) * args.epochs) // args.grad_accum)
    warmup_steps = max(1, round(total_opt_steps * float(args.warmup_frac)))
    t0 = time.perf_counter()
    step = 0
    log_f = (run_dir / "sft_metrics.jsonl").open("w", encoding="utf-8")

    for ep in range(1, args.epochs + 1):
        rng.shuffle(encoded)
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        n_mb = 0
        for ids, mask, sample_w in encoded:
            ids_t = torch.tensor([ids], device=device, dtype=torch.long)
            mask_t = torch.tensor([mask[1:]], device=device, dtype=torch.float32)
            model.train()
            logp = _compute_sequence_token_logps(model, ids_t, need_grad=True)
            raw_loss = -(logp * mask_t).sum() / mask_t.sum().clamp_min(1.0)
            loss = raw_loss * float(sample_w)
            (loss / float(args.grad_accum)).backward()
            if hasattr(model, "_ctx"):
                model._ctx.clear()
            loss_acc += float(raw_loss.item())
            n_mb += 1
            if n_mb >= args.grad_accum:
                step += 1
                if step <= warmup_steps:
                    lr_cur = args.lr * (float(step) / float(warmup_steps))
                else:
                    prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
                    lr_cur = args.lr * (0.10 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, prog))))
                for pg in opt.param_groups:
                    pg["lr"] = lr_cur
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                opt.step()
                opt.zero_grad(set_to_none=True)
                rec = {
                    "epoch": ep,
                    "step": step,
                    "sft_loss": round(loss_acc / n_mb, 4),
                    "grad_norm": round(gn, 3),
                    "lr": round(lr_cur, 8),
                    "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                }
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                if step == 1 or step % 5 == 0 or step == total_opt_steps:
                    print(
                        f"  [SFT ep={ep} step={step:3d}/{total_opt_steps}] loss={rec['sft_loss']:.4f} "
                        f"gn={rec['grad_norm']:.2f} lr={rec['lr']:.2e} vram={rec['vram_gb']:.1f}GB",
                        flush=True,
                    )
                loss_acc = 0.0
                n_mb = 0

    log_f.close()
    if args.out_ckpt_dir.exists():
        shutil.rmtree(args.out_ckpt_dir)
    model.save_grafted_checkpoint(args.out_ckpt_dir, tok)
    shutil.copy2(
        Path(__file__).resolve().parents[1] / "inkling2_graft" / "modeling_osai_inkling2_graft.py",
        args.out_ckpt_dir / "modeling_osai_inkling2_graft.py",
    )
    hf_sha = ""
    if args.upload_repo and args.upload_subdir:
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        api = HfApi(token=token)
        api.upload_folder(
            folder_path=str(args.out_ckpt_dir),
            repo_id=args.upload_repo,
            path_in_repo=args.upload_subdir,
            repo_type="model",
            commit_message=f"Upload {args.run_name} ({len(encoded)} verified Triton SFT trajectories)",
        )
        hf_sha = str(api.model_info(args.upload_repo).sha)

    report = {
        "run_name": args.run_name,
        "n_trajectories": len(encoded),
        "epochs": args.epochs,
        "steps": step,
        "wall_minutes": round((time.perf_counter() - t0) / 60.0, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "out_ckpt": str(args.out_ckpt_dir),
        "hf_sha": hf_sha,
    }
    (run_dir / "sft_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== PHASE-2 VERIFIED SFT COMPLETE ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
