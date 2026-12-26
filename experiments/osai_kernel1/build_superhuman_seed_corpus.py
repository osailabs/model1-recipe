"""Milestone-2 Superhuman Seed Corpus Builder for OSAI-Kernel-1.

Builds a large, diverse, strictly split-firewalled (`val` + `sealed_model1` excluded)
training corpus for breaking out of the RLVR cold-start desert:

1. **Parametric Live-GPU-Verified Triton Families (23 families = 13 Phase-2 + 10 new):**
   Randomizes math operators, activations, constants, shapes, block tilings, and
   forward/backward structures, then **verifies every single generated example live**
   through the un-hackable 8-channel `KernelGymVerifier` in parallel workers (capturing
   real speedup vs `torch.compile`, achieved HBM GB/s, register spills, and osu! grade).
2. **Live Multi-Turn Compiler & Parity Bug Repair Trajectories (7 real failure classes):**
   Injects real Triton compiler, launch, tuple-arity, and boundary-mask bugs into verified
   solutions, executes the buggy code live through `KernelGymVerifier` to record authentic
   H100 compiler tracebacks & `BOUNDARY/TAIL` diagnostics, and builds exact 2-turn repair
   trajectories (`Prompt -> Buggy Turn 1 -> Live KernelGym Feedback -> Fixed Turn 2`).
3. **Production OSS Triton Kernel Extractor (NVIDIA/CUDA-only, strictly firewalled):**
   Scans local clones (`liger_kernel`, `flash_linear_attention`, `tritonbench`,
   `unsloth_kernels`, `sglang_triton`, `flash_attention_triton`, `triton`, and NVIDIA/generic
   `flaggems` excluding third-party NPU vendor trees) to extract clean, AST-valid `@triton.jit`
   production kernels with synthesized specification prompts and AST-derived `<think>` plans.

Outputs clean JSONL files + summary report, optionally uploaded to private HF.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from experiments.osai_kernel1.run_phase2_sft import (
    VerifiedSFTExample,
    _gen_cautious_wd_example,
    _gen_ce_zloss_example,
    _gen_dual_tanh_blend_example,
    _gen_ema_scan_example,
    _gen_factored_adam_g2_example,
    _gen_gated_mlp_example,
    _gen_masked_softmax_example,
    _gen_ring_rmsnorm_example,
    _gen_rmsnorm_res_example,
    _gen_rope_example,
    _gen_rowwise_fp8_quant_example,
    _gen_short_conv_example,
    _gen_tiled_linear_epi_example,
    _inject_triton_compiler_bug,
)
from model1.rl.envs.kernel_gym import (
    GPUHardwareProfile,
    KernelGymVerifier,
    KernelTaskSpec,
    detect_gpu_hardware_profile,
    format_kernel_feedback,
    format_kernel_prompt,
    list_kernel_tasks,
)

# ---------------------------------------------------------------------------
# Strict Firewall against ALL `val` (6) and `sealed_model1` (8) tasks
# ---------------------------------------------------------------------------

_NPU_VENDOR_EXCLUDES = (
    "vendor_ops",
    "ascend",
    "cambricon",
    "metax",
    "mthreads",
    "musa",
    "iluvatar",
    "kunlun",
    "hygon",
    "enflame",
    "npu",
    "xpu",
    "mlu",
    "dcu",
    "gcu",
    "aipu",
    "tsingmicro",
    "bi_v150",
    "ix_",
)

_SEALED_FIREWALL_SUBSTRINGS = (
    "sealed_dyn_short_conv_4tap",
    "sealed_message_gate_fused",
    "sealed_copy_pointer_fusion",
    "sealed_gqa_dkdv_reduce",
    "sealed_normuon_fused_row_apply",
    "sealed_rpb_rank16_toeplitz_bwd",
    "sealed_ekv_stage_norm_add",
    "sealed_sliding_rpb_sink_attn",
    "l1_layernorm_silu_val",
    "l1_qk_l2clip_norm_val",
    "l2_engram_dot_gate_val",
    "l2_sigreg_char_fn_val",
    "l3_flash_rpb_causal_val",
    "l3_moe_permute_scatter_val",
    "short_conv_4tap",
    "message_gate_fused",
    "copy_pointer_fusion",
    "rpb_rank16_toeplitz",
    "ekv_stage_norm",
    "sliding_rpb_sink",
    "layernorm_silu",
    "engram_dot_gate",
    "sigreg_char_fn",
)


def _passes_firewall(text: str) -> bool:
    low = text.lower()
    return not any(tok in low for tok in _SEALED_FIREWALL_SUBSTRINGS)


# ---------------------------------------------------------------------------
# 10 New Parametric Verified Triton Families (Families 14..23)
# ---------------------------------------------------------------------------


def _gen_param_fused_act_affine(rng: random.Random, idx: int) -> VerifiedSFTExample:
    act = rng.choice(["silu", "sigmoid", "tanh", "relu", "relu2"])
    alpha = rng.choice([0.5, 0.75, 1.0, 1.25, 1.5])
    beta = rng.choice([-0.25, 0.0, 0.25, 0.5])
    scale = rng.choice([0.5, 1.0, 1.25, 2.0])
    res_w = rng.choice([0.25, 0.5, 1.0])
    d_bench = rng.choice([512, 768, 1024, 1536])

    if act == "silu":
        py_act = "z * torch.sigmoid(z)"
        tl_fwd = "sig = tl.sigmoid(z)\n    a = z * sig"
        tl_da = "sig = tl.sigmoid(z)\n    da = sig * (1.0 + z * (1.0 - sig))"
    elif act == "sigmoid":
        py_act = "torch.sigmoid(z)"
        tl_fwd = "a = tl.sigmoid(z)"
        tl_da = "sig = tl.sigmoid(z)\n    da = sig * (1.0 - sig)"
    elif act == "tanh":
        py_act = "torch.tanh(z)"
        tl_fwd = "em = tl.exp(-2.0 * tl.abs(z))\n    a = tl.where(z >= 0.0, (1.0 - em) / (1.0 + em), (em - 1.0) / (1.0 + em))"
        tl_da = "em = tl.exp(-2.0 * tl.abs(z))\n    th = tl.where(z >= 0.0, (1.0 - em) / (1.0 + em), (em - 1.0) / (1.0 + em))\n    da = 1.0 - th * th"
    elif act == "relu":
        py_act = "torch.relu(z)"
        tl_fwd = "a = tl.maximum(z, 0.0)"
        tl_da = "da = tl.where(z > 0.0, 1.0, 0.0)"
    else:  # relu2
        py_act = "torch.relu(z) ** 2"
        tl_fwd = "r = tl.maximum(z, 0.0)\n    a = r * r"
        tl_da = "r = tl.maximum(z, 0.0)\n    da = 2.0 * r"

    ref = f"""import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["M"], shape["D"]), device=device, dtype=dtype, generator=g) * 1.4
    y = torch.randn((shape["M"], shape["D"]), device=device, dtype=dtype, generator=g) * 1.2
    return (x, y)

def reference_op(x, y):
    z = {alpha} * x.float() + ({beta})
    a = {py_act}
    return ({scale} * a + {res_w} * y.float()).to(x.dtype)
"""
    good = f"""import torch
import triton
import triton.language as tl

@triton.jit
def _act_aff_fwd_k(x_ptr, y_ptr, o_ptr, n_elem, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elem
    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    y = tl.load(y_ptr + offs, mask=m, other=0.0).to(tl.float32)
    z = {alpha} * x + ({beta})
    {tl_fwd}
    out = {scale} * a + {res_w} * y
    tl.store(o_ptr + offs, out.to(o_ptr.dtype.element_ty), mask=m)

@triton.jit
def _act_aff_bwd_k(x_ptr, do_ptr, dx_ptr, dy_ptr, n_elem, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elem
    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    do = tl.load(do_ptr + offs, mask=m, other=0.0).to(tl.float32)
    z = {alpha} * x + ({beta})
    {tl_da}
    dx = do * ({scale} * {alpha}) * da
    dy = do * {res_w}
    tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty), mask=m)
    tl.store(dy_ptr + offs, dy.to(dy_ptr.dtype.element_ty), mask=m)

class _ActAffFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        xc, yc = x.contiguous(), y.contiguous()
        out = torch.empty_like(xc)
        n = xc.numel()
        _act_aff_fwd_k[(triton.cdiv(n, 1024),)](xc, yc, out, n, BLOCK=1024, num_warps=4)
        ctx.save_for_backward(xc)
        return out

    @staticmethod
    def backward(ctx, do):
        (xc,) = ctx.saved_tensors
        doc = do.contiguous()
        dx = torch.empty_like(xc)
        dy = torch.empty_like(xc)
        n = xc.numel()
        _act_aff_bwd_k[(triton.cdiv(n, 1024),)](xc, doc, dx, dy, n, BLOCK=1024, num_warps=4)
        return dx, dy

def triton_op(x, y):
    return _ActAffFn.apply(x, y)
"""
    task = KernelTaskSpec(
        task_id=f"seed_act_aff_{act}_{idx:04d}",
        tier="L1_elementwise",
        split="train",
        name=f"Fused {act.upper()} Affine + Residual ({alpha}x+{beta})",
        description=f"Compute {scale} * {act}({alpha} * x + {beta}) + {res_w} * y in FP32 with fused fwd+bwd Triton kernels.",
        reference_code=ref,
        bench_shape={"M": 8192, "D": d_bench},
        parity_shapes=({"M": 63, "D": 127}, {"M": 128, "D": 512}),
        require_backward=True,
    )
    return VerifiedSFTExample(
        family=f"param_act_aff_{act}",
        task=task,
        think=(
            f"Fuse `{act}({alpha}*x + {beta})` with the `{res_w}*y` residual into a single 1D coalesced FP32 Triton "
            "kernel (BLOCK=1024) and write the matching fused `dx, dy` backward kernel inside `torch.autograd.Function`."
        ),
        good_code=good,
    )


def _gen_param_layernorm_affine(rng: random.Random, idx: int) -> VerifiedSFTExample:
    eps = rng.choice([1e-5, 1e-6])
    d_bench = rng.choice([256, 384, 512, 768, 1024])
    ref = f"""import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["M"], shape["D"]), device=device, dtype=dtype, generator=g) * 1.5
    w = torch.randn((shape["D"],), device=device, dtype=dtype, generator=g) * 0.5 + 1.0
    b = torch.randn((shape["D"],), device=device, dtype=dtype, generator=g) * 0.25
    return (x, w, b)

def reference_op(x, w, b):
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    var = ((xf - mean) ** 2).mean(dim=-1, keepdim=True)
    y = (xf - mean) * torch.rsqrt(var + {eps})
    return (y * w.float() + b.float()).to(x.dtype)
"""
    good = f"""import torch
import triton
import triton.language as tl

@triton.jit
def _ln_fwd_k(x_ptr, w_ptr, b_ptr, y_ptr, mean_ptr, rstd_ptr, sx, sy, D, BLOCK_D: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    m = offs < D
    x = tl.load(x_ptr + row * sx + offs, mask=m, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=m, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / D
    xc = tl.where(m, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / D
    rstd = tl.rsqrt(var + {eps})
    y = xc * rstd * w + b
    tl.store(mean_ptr + row, mean)
    tl.store(rstd_ptr + row, rstd)
    tl.store(y_ptr + row * sy + offs, y.to(y_ptr.dtype.element_ty), mask=m)

@triton.jit
def _ln_bwd_k(x_ptr, w_ptr, do_ptr, mean_ptr, rstd_ptr, dx_ptr, pdw_ptr, pdb_ptr, sx, sdo, sdx, M, D, N_CHUNKS, BLOCK_D: tl.constexpr):
    cid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    m = offs < D
    w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    db_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    row = cid
    while row < M:
        x = tl.load(x_ptr + row * sx + offs, mask=m, other=0.0).to(tl.float32)
        do = tl.load(do_ptr + row * sdo + offs, mask=m, other=0.0).to(tl.float32)
        mean = tl.load(mean_ptr + row)
        rstd = tl.load(rstd_ptr + row)
        xhat = tl.where(m, (x - mean) * rstd, 0.0)
        dw_acc += do * xhat
        db_acc += do
        wdo = tl.where(m, do * w, 0.0)
        c1 = tl.sum(wdo, axis=0) / D
        c2 = tl.sum(wdo * xhat, axis=0) / D
        dx = (wdo - c1 - xhat * c2) * rstd
        tl.store(dx_ptr + row * sdx + offs, dx.to(dx_ptr.dtype.element_ty), mask=m)
        row += N_CHUNKS
    tl.store(pdw_ptr + cid * D + offs, dw_acc, mask=m)
    tl.store(pdb_ptr + cid * D + offs, db_acc, mask=m)

class _LayerNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b):
        xc, wc, bc = x.contiguous(), w.contiguous(), b.contiguous()
        M, D = xc.shape
        y = torch.empty_like(xc)
        mean = torch.empty((M,), device=xc.device, dtype=torch.float32)
        rstd = torch.empty((M,), device=xc.device, dtype=torch.float32)
        bd = triton.next_power_of_2(D)
        _ln_fwd_k[(M,)](xc, wc, bc, y, mean, rstd, xc.stride(0), y.stride(0), D, BLOCK_D=bd, num_warps=4)
        ctx.save_for_backward(xc, wc, mean, rstd)
        return y

    @staticmethod
    def backward(ctx, do):
        xc, wc, mean, rstd = ctx.saved_tensors
        doc = do.contiguous()
        M, D = xc.shape
        dx = torch.empty_like(xc)
        n_chunks = min(M, 132)
        pdw = torch.empty((n_chunks, D), device=xc.device, dtype=torch.float32)
        pdb = torch.empty((n_chunks, D), device=xc.device, dtype=torch.float32)
        bd = triton.next_power_of_2(D)
        _ln_bwd_k[(n_chunks,)](xc, wc, doc, mean, rstd, dx, pdw, pdb, xc.stride(0), doc.stride(0), dx.stride(0), M, D, n_chunks, BLOCK_D=bd, num_warps=4)
        return dx, pdw.sum(dim=0).to(wc.dtype), pdb.sum(dim=0).to(wc.dtype)

def triton_op(x, w, b):
    return _LayerNormFn.apply(x, w, b)
"""
    task = KernelTaskSpec(
        task_id=f"seed_layernorm_{idx:04d}",
        tier="L2_fused_reduction",
        split="train",
        name=f"Fused LayerNorm + Affine (eps={eps}, D={d_bench})",
        description="Compute FP32 LayerNorm with affine weight/bias and deterministic 132-chunk backward without atomics.",
        reference_code=ref,
        bench_shape={"M": 4096, "D": d_bench},
        parity_shapes=({"M": 63, "D": 191}, {"M": 128, "D": 512}),
        require_backward=True,
    )
    return VerifiedSFTExample(
        family="param_layernorm_affine",
        task=task,
        think=(
            "Store per-row FP32 `(mean, rstd)` in forward, mask padding lanes to zero before mean/var reductions, "
            "and use 132 persistent row-strided chunks in backward to accumulate deterministic `dw, db` with zero atomic races."
        ),
        good_code=good,
    )


def _gen_param_lion_optimizer(rng: random.Random, idx: int) -> VerifiedSFTExample:
    lr = rng.choice([1e-4, 3e-4, 1e-3])
    wd = rng.choice([0.01, 0.05, 0.1])
    b1 = rng.choice([0.9, 0.92, 0.95])
    b2 = rng.choice([0.98, 0.99])
    ref = f"""import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    p = torch.randn((shape["N"],), device=device, dtype=dtype, generator=g)
    m = torch.randn((shape["N"],), device=device, dtype=dtype, generator=g) * 0.5
    grad = torch.randn((shape["N"],), device=device, dtype=dtype, generator=g) * 0.5
    return (p, m, grad)

def reference_op(p, m, grad):
    pf, mf, gf = p.float(), m.float(), grad.float()
    c = {b1} * mf + (1.0 - {b1}) * gf
    upd = torch.where(c > 0.0, 1.0, torch.where(c < 0.0, -1.0, 0.0))
    p_new = pf * (1.0 - {lr} * {wd}) - {lr} * upd
    m_new = {b2} * mf + (1.0 - {b2}) * gf
    return p_new.to(p.dtype), m_new.to(m.dtype)
"""
    good = f"""import torch
import triton
import triton.language as tl

@triton.jit
def _lion_step_k(p_ptr, m_ptr, g_ptr, po_ptr, mo_ptr, n_elem, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    pf = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    mf = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    gf = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    c = {b1} * mf + (1.0 - {b1}) * gf
    upd = tl.where(c > 0.0, 1.0, tl.where(c < 0.0, -1.0, 0.0))
    p_new = pf * (1.0 - {lr} * {wd}) - {lr} * upd
    m_new = {b2} * mf + (1.0 - {b2}) * gf
    tl.store(po_ptr + offs, p_new.to(po_ptr.dtype.element_ty), mask=mask)
    tl.store(mo_ptr + offs, m_new.to(mo_ptr.dtype.element_ty), mask=mask)

def triton_op(p, m, grad):
    pc, mc, gc = p.contiguous(), m.contiguous(), grad.contiguous()
    po = torch.empty_like(pc)
    mo = torch.empty_like(mc)
    n = pc.numel()
    _lion_step_k[(triton.cdiv(n, 1024),)](pc, mc, gc, po, mo, n, BLOCK=1024, num_warps=4)
    return po, mo
"""
    task = KernelTaskSpec(
        task_id=f"seed_lion_opt_{idx:04d}",
        tier="L1_elementwise",
        split="train",
        name=f"Fused Out-of-Place Lion Step (b1={b1}, b2={b2})",
        description="Compute decoupled weight-decay Lion parameter + momentum update in one bandwidth-optimal Triton kernel without mutating inputs.",
        reference_code=ref,
        bench_shape={"N": 4_194_304},
        parity_shapes=({"N": 8191}, {"N": 65536}),
        require_backward=False,
    )
    return VerifiedSFTExample(
        family="param_lion_optimizer",
        task=task,
        think="Fuse both `p_new` (sign update + decoupled WD) and `m_new` EMA into one coalesced FP32 pass allocating fresh outputs so inputs stay unmutated.",
        good_code=good,
    )


def _gen_param_adamw_optimizer(rng: random.Random, idx: int) -> VerifiedSFTExample:
    lr = rng.choice([1e-4, 3e-4, 1e-3])
    wd = rng.choice([0.01, 0.05, 0.1])
    b1 = rng.choice([0.9, 0.95])
    b2 = rng.choice([0.95, 0.99, 0.999])
    eps = rng.choice([1e-8, 1e-6])
    step_i = rng.choice([1, 5, 20, 100])
    bc1 = 1.0 - (b1**step_i)
    bc2 = 1.0 - (b2**step_i)
    ref = f"""import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    p = torch.randn((shape["N"],), device=device, dtype=dtype, generator=g)
    m = torch.randn((shape["N"],), device=device, dtype=dtype, generator=g) * 0.2
    v = torch.rand((shape["N"],), device=device, dtype=dtype, generator=g) * 0.5 + 1e-3
    grad = torch.randn((shape["N"],), device=device, dtype=dtype, generator=g) * 0.5
    return (p, m, v, grad)

def reference_op(p, m, v, grad):
    pf, mf, vf, gf = p.float(), m.float(), v.float(), grad.float()
    m_new = {b1} * mf + (1.0 - {b1}) * gf
    v_new = {b2} * vf + (1.0 - {b2}) * (gf * gf)
    m_hat = m_new / {bc1}
    v_hat = v_new / {bc2}
    p_new = pf * (1.0 - {lr} * {wd}) - {lr} * m_hat / (torch.sqrt(v_hat) + {eps})
    return p_new.to(p.dtype), m_new.to(m.dtype), v_new.to(v.dtype)
"""
    good = f"""import torch
import triton
import triton.language as tl

@triton.jit
def _adamw_step_k(p_ptr, m_ptr, v_ptr, g_ptr, po_ptr, mo_ptr, vo_ptr, n_elem, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    pf = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    mf = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    vf = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    gf = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    m_new = {b1} * mf + (1.0 - {b1}) * gf
    v_new = {b2} * vf + (1.0 - {b2}) * (gf * gf)
    m_hat = m_new / {bc1}
    v_hat = v_new / {bc2}
    p_new = pf * (1.0 - {lr} * {wd}) - {lr} * m_hat / (tl.sqrt(tl.maximum(v_hat, 0.0)) + {eps})
    tl.store(po_ptr + offs, p_new.to(po_ptr.dtype.element_ty), mask=mask)
    tl.store(mo_ptr + offs, m_new.to(mo_ptr.dtype.element_ty), mask=mask)
    tl.store(vo_ptr + offs, v_new.to(vo_ptr.dtype.element_ty), mask=mask)

def triton_op(p, m, v, grad):
    pc, mc, vc, gc = p.contiguous(), m.contiguous(), v.contiguous(), grad.contiguous()
    po, mo, vo = torch.empty_like(pc), torch.empty_like(mc), torch.empty_like(vc)
    n = pc.numel()
    _adamw_step_k[(triton.cdiv(n, 1024),)](pc, mc, vc, gc, po, mo, vo, n, BLOCK=1024, num_warps=4)
    return po, mo, vo
"""
    task = KernelTaskSpec(
        task_id=f"seed_adamw_opt_{idx:04d}",
        tier="L1_elementwise",
        split="train",
        name=f"Fused Out-of-Place AdamW Step (step={step_i}, b2={b2})",
        description="Compute bias-corrected decoupled AdamW update returning `(p_new, m_new, v_new)` in one Triton pass.",
        reference_code=ref,
        bench_shape={"N": 2_097_152},
        parity_shapes=({"N": 4093}, {"N": 65536}),
        require_backward=False,
    )
    return VerifiedSFTExample(
        family="param_adamw_optimizer",
        task=task,
        think="Load `(p, m, v, grad)` once in FP32, fuse EMA updates, bias correction, sqrt division, and decoupled WD, and write `(po, mo, vo)` out-of-place.",
        good_code=good,
    )


def _gen_param_split_half_rope(rng: random.Random, idx: int) -> VerifiedSFTExample:
    d_head = rng.choice([64, 96, 128])
    ref = """import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    B, T, Hq, Hk, D = shape["B"], shape["T"], shape["Hq"], shape["Hk"], shape["D"]
    q = torch.randn((B, T, Hq, D), device=device, dtype=dtype, generator=g)
    k = torch.randn((B, T, Hk, D), device=device, dtype=dtype, generator=g)
    ang = torch.randn((T, D // 2), device=device, dtype=torch.float32, generator=g)
    return (q, k, torch.cos(ang).to(dtype), torch.sin(ang).to(dtype))

def reference_op(q, k, cos, sin):
    def _rot(x):
        xf = x.float()
        half = xf.shape[-1] // 2
        x1, x2 = xf[..., :half], xf[..., half:]
        c = cos.float()[None, :, None, :]
        s = sin.float()[None, :, None, :]
        return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).to(x.dtype)
    return _rot(q), _rot(k)
"""
    good = """import torch
import triton
import triton.language as tl

@triton.jit
def _split_rope_k(x_ptr, c_ptr, s_ptr, y_ptr, sb, st, sh, sc0, ss0, ysb, yst, ysh, T, H, HALF: tl.constexpr, B_HALF: tl.constexpr, SIGN: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    h = pid % H
    rem = pid // H
    t = rem % T
    b = rem // T
    r = tl.arange(0, B_HALF)
    m = r < HALF
    xb = x_ptr + b * sb + t * st + h * sh
    yb = y_ptr + b * ysb + t * yst + h * ysh
    x1 = tl.load(xb + r, mask=m, other=0.0).to(tl.float32)
    x2 = tl.load(xb + HALF + r, mask=m, other=0.0).to(tl.float32)
    c = tl.load(c_ptr + t * sc0 + r, mask=m, other=1.0).to(tl.float32)
    s = tl.load(s_ptr + t * ss0 + r, mask=m, other=0.0).to(tl.float32) * SIGN
    y1 = x1 * c - x2 * s
    y2 = x1 * s + x2 * c
    tl.store(yb + r, y1.to(y_ptr.dtype.element_ty), mask=m)
    tl.store(yb + HALF + r, y2.to(y_ptr.dtype.element_ty), mask=m)

def _launch_split_rope(x, c, s, sign):
    xc = x if x.stride(-1) == 1 else x.contiguous()
    cc, sc = c.contiguous(), s.contiguous()
    B, T, H, D = xc.shape
    y = torch.empty((B, T, H, D), device=xc.device, dtype=xc.dtype)
    half = D // 2
    _split_rope_k[(B * T * H,)](xc, cc, sc, y, xc.stride(0), xc.stride(1), xc.stride(2), cc.stride(0), sc.stride(0), y.stride(0), y.stride(1), y.stride(2), T, H, HALF=half, B_HALF=triton.next_power_of_2(half), SIGN=sign, num_warps=2)
    return y

class _SplitRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin):
        ctx.save_for_backward(q, k, cos, sin)
        return _launch_split_rope(q, cos, sin, 1.0), _launch_split_rope(k, cos, sin, 1.0)

    @staticmethod
    def backward(ctx, dq, dk):
        q, k, cos, sin = ctx.saved_tensors
        dq_o = _launch_split_rope(dq, cos, sin, -1.0)
        dk_o = _launch_split_rope(dk, cos, sin, -1.0)
        dcos = dsin = None
        if ctx.needs_input_grad[2] or ctx.needs_input_grad[3]:
            h = q.shape[-1] // 2
            q1, q2 = q[..., :h].float(), q[..., h:].float()
            dq1, dq2 = dq[..., :h].float(), dq[..., h:].float()
            k1, k2 = k[..., :h].float(), k[..., h:].float()
            dk1, dk2 = dk[..., :h].float(), dk[..., h:].float()
            dcos = ((dq1 * q1 + dq2 * q2).sum(dim=(0, 2)) + (dk1 * k1 + dk2 * k2).sum(dim=(0, 2))).to(cos.dtype)
            dsin = ((dq2 * q1 - dq1 * q2).sum(dim=(0, 2)) + (dk2 * k1 - dk1 * k2).sum(dim=(0, 2))).to(sin.dtype)
        return dq_o, dk_o, dcos, dsin

def triton_op(q, k, cos, sin):
    return _SplitRoPEFn.apply(q, k, cos, sin)
"""
    task = KernelTaskSpec(
        task_id=f"seed_split_rope_{idx:04d}",
        tier="L1_elementwise",
        split="train",
        name=f"Split-Half RoPE on Q/K (D={d_head})",
        description="Apply Llama/HF split-half RoPE `(x[:D//2], x[D//2:])` to Q and K with full backward.",
        reference_code=ref,
        bench_shape={"B": 4, "T": 1024, "Hq": 16, "Hk": 4, "D": d_head},
        parity_shapes=({"B": 2, "T": 63, "Hq": 8, "Hk": 2, "D": d_head}, {"B": 2, "T": 128, "Hq": 12, "Hk": 4, "D": d_head}),
        require_backward=True,
    )
    return VerifiedSFTExample(
        family="param_split_half_rope",
        task=task,
        think="Index contiguous half-slices `r` and `HALF + r` with explicit 4D `(sb, st, sh)` strides, and reuse the same kernel with `SIGN=-1.0` for `dq, dk`.",
        good_code=good,
    )


def _gen_param_block_quant_sym(rng: random.Random, idx: int) -> VerifiedSFTExample:
    gsize = rng.choice([32, 64, 128])
    qmax = rng.choice([127.0, 240.0, 448.0])
    ref = f"""import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["M"], shape["K"]), device=device, dtype=dtype, generator=g) * 2.5
    return (x,)

def reference_op(x):
    M, K = x.shape
    xf = x.float().reshape(M, K // {gsize}, {gsize})
    s = (xf.abs().amax(dim=-1, keepdim=True) / {qmax}).clamp_min(1e-8)
    q = torch.floor((xf / s).clamp(-{qmax}, {qmax}) + 0.5) * s
    return q.reshape(M, K).to(x.dtype), s.squeeze(-1)
"""
    good = f"""import torch
import triton
import triton.language as tl

@triton.jit
def _blk_quant_k(x_ptr, y_ptr, s_ptr, sx, sy, ss, n_blk, GSIZE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // n_blk
    blk = pid % n_blk
    offs = blk * GSIZE + tl.arange(0, GSIZE)
    x = tl.load(x_ptr + row * sx + offs).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.maximum(amax / {qmax}, 1e-8)
    inv_s = 1.0 / scale
    qf = tl.clamp(x * inv_s, -{qmax}, {qmax})
    qr = tl.floor(qf + 0.5)
    y = qr * scale
    tl.store(s_ptr + row * ss + blk, scale)
    tl.store(y_ptr + row * sy + offs, y.to(y_ptr.dtype.element_ty))

def triton_op(x):
    xc = x.contiguous()
    M, K = xc.shape
    n_blk = K // {gsize}
    y = torch.empty_like(xc)
    s = torch.empty((M, n_blk), device=xc.device, dtype=torch.float32)
    _blk_quant_k[(M * n_blk,)](xc, y, s, xc.stride(0), y.stride(0), s.stride(0), n_blk, GSIZE={gsize}, num_warps=2)
    return y, s
"""
    task = KernelTaskSpec(
        task_id=f"seed_blk_quant_{gsize}_{idx:04d}",
        tier="L1_elementwise",
        split="train",
        name=f"Blockwise 1x{gsize} Symmetric Quant (qmax={qmax})",
        description=f"Compute per-block (1x{gsize}) absmax symmetric fake-quantization and scale tensor in one fused Triton kernel.",
        reference_code=ref,
        bench_shape={"M": 4096, "K": 2048},
        parity_shapes=({"M": 63, "K": gsize * 5}, {"M": 128, "K": gsize * 8}),
        require_backward=False,
        atol=5e-2,
        rtol=5e-2,
    )
    return VerifiedSFTExample(
        family="param_block_quant_sym",
        task=task,
        think=f"Assign one Triton program per `(row, block)` of width `GSIZE={gsize}` so absmax reduction and round-to-nearest fake-quant stay completely in registers.",
        good_code=good,
    )


def _gen_param_softcap_log_softmax(rng: random.Random, idx: int) -> VerifiedSFTExample:
    cap = rng.choice([15.0, 30.0, 50.0])
    scale = rng.choice([0.5, 1.0, 1.25])
    d_bench = rng.choice([512, 1024, 1536])
    ref = f"""import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["M"], shape["D"]), device=device, dtype=dtype, generator=g) * 2.0
    return (x,)

def reference_op(x):
    z = {cap} * torch.tanh(({scale} * x.float()) / {cap})
    m = z.amax(dim=-1, keepdim=True)
    lse = m + torch.log(torch.exp(z - m).sum(dim=-1, keepdim=True))
    return (z - lse).to(x.dtype)
"""
    good = f"""import torch
import triton
import triton.language as tl

@triton.jit
def _sc_lsm_fwd_k(x_ptr, y_ptr, sx, sy, D, BLOCK_D: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    m = offs < D
    x = tl.load(x_ptr + row * sx + offs, mask=m, other=0.0).to(tl.float32)
    u = ({scale} * x) / {cap}
    em = tl.exp(-2.0 * tl.abs(u))
    th = tl.where(u >= 0.0, (1.0 - em) / (1.0 + em), (em - 1.0) / (1.0 + em))
    z = tl.where(m, {cap} * th, -float("inf"))
    zmax = tl.max(z, axis=0)
    lse = zmax + tl.log(tl.sum(tl.exp(z - zmax), axis=0))
    y = z - lse
    tl.store(y_ptr + row * sy + offs, y.to(y_ptr.dtype.element_ty), mask=m)

@triton.jit
def _sc_lsm_bwd_k(x_ptr, y_ptr, dy_ptr, dx_ptr, sx, sy, sdy, sdx, D, BLOCK_D: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    m = offs < D
    x = tl.load(x_ptr + row * sx + offs, mask=m, other=0.0).to(tl.float32)
    y = tl.load(y_ptr + row * sy + offs, mask=m, other=-1e9).to(tl.float32)
    dy = tl.load(dy_ptr + row * sdy + offs, mask=m, other=0.0).to(tl.float32)
    p = tl.where(m, tl.exp(y), 0.0)
    sum_dy = tl.sum(dy, axis=0)
    dz = dy - p * sum_dy
    u = ({scale} * x) / {cap}
    em = tl.exp(-2.0 * tl.abs(u))
    th = tl.where(u >= 0.0, (1.0 - em) / (1.0 + em), (em - 1.0) / (1.0 + em))
    dx = dz * {scale} * (1.0 - th * th)
    tl.store(dx_ptr + row * sdx + offs, dx.to(dx_ptr.dtype.element_ty), mask=m)

class _SoftcapLogSoftmaxFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        xc = x.contiguous()
        M, D = xc.shape
        y = torch.empty_like(xc)
        bd = triton.next_power_of_2(D)
        _sc_lsm_fwd_k[(M,)](xc, y, xc.stride(0), y.stride(0), D, BLOCK_D=bd, num_warps=4)
        ctx.save_for_backward(xc, y)
        return y

    @staticmethod
    def backward(ctx, dy):
        xc, y = ctx.saved_tensors
        dyc = dy.contiguous()
        M, D = xc.shape
        dx = torch.empty_like(xc)
        bd = triton.next_power_of_2(D)
        _sc_lsm_bwd_k[(M,)](xc, y, dyc, dx, xc.stride(0), y.stride(0), dyc.stride(0), dx.stride(0), D, BLOCK_D=bd, num_warps=4)
        return dx

def triton_op(x):
    return _SoftcapLogSoftmaxFn.apply(x)
"""
    task = KernelTaskSpec(
        task_id=f"seed_sc_lsm_{idx:04d}",
        tier="L2_fused_reduction",
        split="train",
        name=f"Softcapped Log-Softmax (cap={cap}, scale={scale})",
        description="Compute `log_softmax(cap * tanh(scale * x / cap))` and its exact fused backward pass in Triton.",
        reference_code=ref,
        bench_shape={"M": 4096, "D": d_bench},
        parity_shapes=({"M": 63, "D": 191}, {"M": 128, "D": 512}),
        require_backward=True,
    )
    return VerifiedSFTExample(
        family="param_softcap_log_softmax",
        task=task,
        think="Fuse softcap `tanh`, row-max stabilization, and `logsumexp` in one register-resident row kernel, and apply `dz = dy - exp(y)*sum(dy)` then softcap Jacobian `scale*(1-tanh^2)` in backward.",
        good_code=good,
    )


def _gen_param_moe_topk_router(rng: random.Random, idx: int) -> VerifiedSFTExample:
    mode = rng.choice(["softmax", "sigmoid"])
    n_exp = rng.choice([8, 16, 32])
    top_k = rng.choice([2, 4])
    if mode == "softmax":
        py_prob = "probs = torch.softmax(logits.float() + bias.float(), dim=-1)"
        tl_prob = (
            "z = tl.where(m, l + b, -float('inf'))\n"
            "    zmax = tl.max(z, axis=0)\n"
            "    e = tl.where(m, tl.exp(z - zmax), 0.0)\n"
            "    p = e / tl.sum(e, axis=0)"
        )
    else:
        py_prob = "probs = torch.sigmoid(logits.float() + bias.float())"
        tl_prob = "p = tl.where(m, tl.sigmoid(l + b), 0.0)"

    ref = f"""import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    logits = torch.randn((shape["M"], shape["E"]), device=device, dtype=dtype, generator=g) * 1.5
    bias = torch.randn((shape["E"],), device=device, dtype=dtype, generator=g) * 0.25
    return (logits, bias)

def reference_op(logits, bias):
    {py_prob}
    vals, idx = torch.topk(probs, k={top_k}, dim=-1)
    vals = vals / vals.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return vals.to(logits.dtype), idx
"""
    good = f"""import torch
import triton
import triton.language as tl

@triton.jit
def _moe_prob_k(l_ptr, b_ptr, p_ptr, sl, sp, E, BLOCK_E: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_E)
    m = offs < E
    l = tl.load(l_ptr + row * sl + offs, mask=m, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=m, other=0.0).to(tl.float32)
    {tl_prob}
    tl.store(p_ptr + row * sp + offs, p, mask=m)

def triton_op(logits, bias):
    lc, bc = logits.contiguous(), bias.contiguous()
    M, E = lc.shape
    probs = torch.empty((M, E), device=lc.device, dtype=torch.float32)
    be = max(16, triton.next_power_of_2(E))
    _moe_prob_k[(M,)](lc, bc, probs, lc.stride(0), probs.stride(0), E, BLOCK_E=be, num_warps=2)
    vals, idx = torch.topk(probs, k={top_k}, dim=-1)
    vals = vals / vals.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return vals.to(logits.dtype), idx
"""
    task = KernelTaskSpec(
        task_id=f"seed_moe_router_{mode}_{n_exp}e{top_k}k_{idx:04d}",
        tier="L2_fused_reduction",
        split="train",
        name=f"MoE {mode.upper()} Bias Top-{top_k}/{n_exp} Router",
        description=f"Fused Triton {mode}+bias expert probability kernel followed by normalized top-{top_k} routing.",
        reference_code=ref,
        bench_shape={"M": 8192, "E": n_exp},
        parity_shapes=({"M": 63, "E": n_exp}, {"M": 256, "E": n_exp}),
        require_backward=False,
    )
    return VerifiedSFTExample(
        family=f"param_moe_router_{mode}",
        task=task,
        think=f"Compute biased FP32 `{mode}` probabilities across all `E={n_exp}` experts inside a single warp-sized Triton row kernel, then top-{top_k} select and renormalize.",
        good_code=good,
    )


def _gen_param_fused_add_rmsnorm_gate(rng: random.Random, idx: int) -> VerifiedSFTExample:
    eps = rng.choice([1e-5, 1e-6])
    res_s = rng.choice([0.5, 1.0, 1.5])
    d_bench = rng.choice([256, 384, 512, 768])
    ref = f"""import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["M"], shape["D"]), device=device, dtype=dtype, generator=g) * 1.2
    r = torch.randn((shape["M"], shape["D"]), device=device, dtype=dtype, generator=g) * 1.2
    w = torch.randn((shape["D"],), device=device, dtype=dtype, generator=g) * 0.4 + 1.0
    gate = torch.randn((shape["M"], shape["D"]), device=device, dtype=dtype, generator=g) * 1.2
    return (x, r, w, gate)

def reference_op(x, r, w, gate):
    h = x.float() + {res_s} * r.float()
    rstd = torch.rsqrt((h * h).mean(dim=-1, keepdim=True) + {eps})
    out = (h * rstd) * w.float() * torch.sigmoid(gate.float())
    return out.to(x.dtype)
"""
    good = f"""import torch
import triton
import triton.language as tl

@triton.jit
def _add_rms_gate_fwd_k(x_ptr, r_ptr, w_ptr, g_ptr, y_ptr, rstd_ptr, sx, sr, sg, sy, D, BLOCK_D: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    m = offs < D
    x = tl.load(x_ptr + row * sx + offs, mask=m, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + row * sr + offs, mask=m, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + row * sg + offs, mask=m, other=0.0).to(tl.float32)
    h = tl.where(m, x + {res_s} * r, 0.0)
    rstd = tl.rsqrt(tl.sum(h * h, axis=0) / D + {eps})
    out = (h * rstd) * w * tl.sigmoid(g)
    tl.store(rstd_ptr + row, rstd)
    tl.store(y_ptr + row * sy + offs, out.to(y_ptr.dtype.element_ty), mask=m)

@triton.jit
def _add_rms_gate_bwd_k(x_ptr, r_ptr, w_ptr, g_ptr, do_ptr, rstd_ptr, dx_ptr, dr_ptr, dg_ptr, pdw_ptr, sx, sr, sg, sdo, sdx, sdr, sdg, M, D, N_CHUNKS, BLOCK_D: tl.constexpr):
    cid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    m = offs < D
    w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    row = cid
    while row < M:
        x = tl.load(x_ptr + row * sx + offs, mask=m, other=0.0).to(tl.float32)
        r = tl.load(r_ptr + row * sr + offs, mask=m, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + row * sg + offs, mask=m, other=0.0).to(tl.float32)
        do = tl.load(do_ptr + row * sdo + offs, mask=m, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        h = tl.where(m, x + {res_s} * r, 0.0)
        hhat = h * rstd
        sig = tl.sigmoid(g)
        dg = do * (hhat * w) * sig * (1.0 - sig)
        dw_acc += do * (hhat * sig)
        u = tl.where(m, do * sig * w, 0.0)
        c = tl.sum(u * hhat, axis=0) / D
        dh = (u - hhat * c) * rstd
        tl.store(dx_ptr + row * sdx + offs, dh.to(dx_ptr.dtype.element_ty), mask=m)
        tl.store(dr_ptr + row * sdr + offs, ({res_s} * dh).to(dr_ptr.dtype.element_ty), mask=m)
        tl.store(dg_ptr + row * sdg + offs, dg.to(dg_ptr.dtype.element_ty), mask=m)
        row += N_CHUNKS
    tl.store(pdw_ptr + cid * D + offs, dw_acc, mask=m)

class _AddRMSGateFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, r, w, gate):
        xc, rc, wc, gc = x.contiguous(), r.contiguous(), w.contiguous(), gate.contiguous()
        M, D = xc.shape
        y = torch.empty_like(xc)
        rstd = torch.empty((M,), device=xc.device, dtype=torch.float32)
        bd = triton.next_power_of_2(D)
        _add_rms_gate_fwd_k[(M,)](xc, rc, wc, gc, y, rstd, xc.stride(0), rc.stride(0), gc.stride(0), y.stride(0), D, BLOCK_D=bd, num_warps=4)
        ctx.save_for_backward(xc, rc, wc, gc, rstd)
        return y

    @staticmethod
    def backward(ctx, do):
        xc, rc, wc, gc, rstd = ctx.saved_tensors
        doc = do.contiguous()
        M, D = xc.shape
        dx, dr, dg = torch.empty_like(xc), torch.empty_like(rc), torch.empty_like(gc)
        n_chunks = min(M, 132)
        pdw = torch.empty((n_chunks, D), device=xc.device, dtype=torch.float32)
        bd = triton.next_power_of_2(D)
        _add_rms_gate_bwd_k[(n_chunks,)](xc, rc, wc, gc, doc, rstd, dx, dr, dg, pdw, xc.stride(0), rc.stride(0), gc.stride(0), doc.stride(0), dx.stride(0), dr.stride(0), dg.stride(0), M, D, n_chunks, BLOCK_D=bd, num_warps=4)
        return dx, dr, pdw.sum(dim=0).to(wc.dtype), dg

def triton_op(x, r, w, gate):
    return _AddRMSGateFn.apply(x, r, w, gate)
"""
    task = KernelTaskSpec(
        task_id=f"seed_add_rms_gate_{idx:04d}",
        tier="L2_fused_reduction",
        split="train",
        name=f"Fused Residual + RMSNorm + Sigmoid Gate (res={res_s})",
        description="Compute `RMSNorm(x + res_s * r) * w * sigmoid(gate)` and its exact 4-input backward in Triton.",
        reference_code=ref,
        bench_shape={"M": 4096, "D": d_bench},
        parity_shapes=({"M": 63, "D": 191}, {"M": 128, "D": 512}),
        require_backward=True,
    )
    return VerifiedSFTExample(
        family="param_add_rmsnorm_gate",
        task=task,
        think="Fuse residual addition, RMSNorm, affine `w`, and sigmoid gating into one row pass saving only `rstd`, and compute `(dx, dr, dw, dg)` via deterministic 132-chunk backward.",
        good_code=good,
    )


def _gen_param_relu2_glu_res(rng: random.Random, idx: int) -> VerifiedSFTExample:
    a_c = rng.choice([0.75, 1.0, 1.25])
    b_c = rng.choice([0.5, 1.0, 1.5])
    c_c = rng.choice([0.25, 0.5, 1.0])
    d_bench = rng.choice([512, 768, 1024])
    ref = f"""import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["M"], shape["D"]), device=device, dtype=dtype, generator=g) * 1.2
    u = torch.randn((shape["M"], shape["D"]), device=device, dtype=dtype, generator=g) * 1.2
    r = torch.randn((shape["M"], shape["D"]), device=device, dtype=dtype, generator=g) * 1.2
    return (x, u, r)

def reference_op(x, u, r):
    rx = torch.relu({a_c} * x.float())
    out = (rx * rx) * ({b_c} * u.float()) + {c_c} * r.float()
    return out.to(x.dtype)
"""
    good = f"""import torch
import triton
import triton.language as tl

@triton.jit
def _relu2_glu_fwd_k(x_ptr, u_ptr, r_ptr, o_ptr, n_elem, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elem
    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + offs, mask=m, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + offs, mask=m, other=0.0).to(tl.float32)
    rx = tl.maximum({a_c} * x, 0.0)
    out = (rx * rx) * ({b_c} * u) + {c_c} * r
    tl.store(o_ptr + offs, out.to(o_ptr.dtype.element_ty), mask=m)

@triton.jit
def _relu2_glu_bwd_k(x_ptr, u_ptr, do_ptr, dx_ptr, du_ptr, dr_ptr, n_elem, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elem
    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + offs, mask=m, other=0.0).to(tl.float32)
    do = tl.load(do_ptr + offs, mask=m, other=0.0).to(tl.float32)
    rx = tl.maximum({a_c} * x, 0.0)
    dx = do * (2.0 * {a_c} * rx) * ({b_c} * u)
    du = do * (rx * rx) * {b_c}
    dr = do * {c_c}
    tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty), mask=m)
    tl.store(du_ptr + offs, du.to(du_ptr.dtype.element_ty), mask=m)
    tl.store(dr_ptr + offs, dr.to(dr_ptr.dtype.element_ty), mask=m)

class _ReLU2GLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, u, r):
        xc, uc, rc = x.contiguous(), u.contiguous(), r.contiguous()
        out = torch.empty_like(xc)
        n = xc.numel()
        _relu2_glu_fwd_k[(triton.cdiv(n, 1024),)](xc, uc, rc, out, n, BLOCK=1024, num_warps=4)
        ctx.save_for_backward(xc, uc)
        return out

    @staticmethod
    def backward(ctx, do):
        xc, uc = ctx.saved_tensors
        doc = do.contiguous()
        dx, du, dr = torch.empty_like(xc), torch.empty_like(uc), torch.empty_like(xc)
        n = xc.numel()
        _relu2_glu_bwd_k[(triton.cdiv(n, 1024),)](xc, uc, doc, dx, du, dr, n, BLOCK=1024, num_warps=4)
        return dx, du, dr

def triton_op(x, u, r):
    return _ReLU2GLUFn.apply(x, u, r)
"""
    task = KernelTaskSpec(
        task_id=f"seed_relu2_glu_{idx:04d}",
        tier="L1_elementwise",
        split="train",
        name=f"Fused ReLU^2-GLU + Residual ({a_c}, {b_c}, {c_c})",
        description="Compute `relu(a*x)^2 * (b*u) + c*r` and its exact 3-input backward in fused FP32 Triton kernels.",
        reference_code=ref,
        bench_shape={"M": 8192, "D": d_bench},
        parity_shapes=({"M": 63, "D": 127}, {"M": 128, "D": 512}),
        require_backward=True,
    )
    return VerifiedSFTExample(
        family="param_relu2_glu_res",
        task=task,
        think="Fuse squared-ReLU gate multiplication and scaled residual add into one coalesced 1D pass with exact `(dx, du, dr)` backward.",
        good_code=good,
    )


def _gen_param_qk_l2_rms_norm(rng: random.Random, idx: int) -> VerifiedSFTExample:
    eps = rng.choice([1e-5, 1e-6])
    scale = rng.choice([1.0, 1.4142, 2.0])
    d_head = rng.choice([64, 96, 128])
    ref = f"""import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn((shape["B"], shape["T"], shape["H"], shape["D"]), device=device, dtype=dtype, generator=g)
    w = torch.randn((shape["D"],), device=device, dtype=dtype, generator=g) * 0.3 + 1.0
    return (q, w)

def reference_op(q, w):
    qf = q.float()
    rstd = torch.rsqrt((qf * qf).mean(dim=-1, keepdim=True) + {eps})
    return ({scale} * (qf * rstd) * w.float()).to(q.dtype)
"""
    good = f"""import torch
import triton
import triton.language as tl

@triton.jit
def _qk_rms_fwd_k(q_ptr, w_ptr, y_ptr, rstd_ptr, sq, sy, D, BLOCK_D: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    m = offs < D
    q = tl.load(q_ptr + row * sq + offs, mask=m, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(q * q, axis=0) / D + {eps})
    y = {scale} * (q * rstd) * w
    tl.store(rstd_ptr + row, rstd)
    tl.store(y_ptr + row * sy + offs, y.to(y_ptr.dtype.element_ty), mask=m)

@triton.jit
def _qk_rms_bwd_k(q_ptr, w_ptr, do_ptr, rstd_ptr, dq_ptr, pdw_ptr, sq, sdo, sdq, M, D, N_CHUNKS, BLOCK_D: tl.constexpr):
    cid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    m = offs < D
    w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    row = cid
    while row < M:
        q = tl.load(q_ptr + row * sq + offs, mask=m, other=0.0).to(tl.float32)
        do = tl.load(do_ptr + row * sdo + offs, mask=m, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        qhat = tl.where(m, q * rstd, 0.0)
        dw_acc += {scale} * do * qhat
        u = tl.where(m, {scale} * do * w, 0.0)
        c = tl.sum(u * qhat, axis=0) / D
        dq = (u - qhat * c) * rstd
        tl.store(dq_ptr + row * sdq + offs, dq.to(dq_ptr.dtype.element_ty), mask=m)
        row += N_CHUNKS
    tl.store(pdw_ptr + cid * D + offs, dw_acc, mask=m)

class _QKRMSFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, w):
        qc, wc = q.contiguous(), w.contiguous()
        shape = qc.shape
        D = shape[-1]
        q2 = qc.reshape(-1, D)
        M = q2.shape[0]
        y2 = torch.empty_like(q2)
        rstd = torch.empty((M,), device=qc.device, dtype=torch.float32)
        bd = triton.next_power_of_2(D)
        _qk_rms_fwd_k[(M,)](q2, wc, y2, rstd, q2.stride(0), y2.stride(0), D, BLOCK_D=bd, num_warps=2)
        ctx.save_for_backward(q2, wc, rstd)
        ctx.orig_shape = shape
        return y2.reshape(shape)

    @staticmethod
    def backward(ctx, do):
        q2, wc, rstd = ctx.saved_tensors
        D = q2.shape[-1]
        M = q2.shape[0]
        do2 = do.contiguous().reshape(M, D)
        dq2 = torch.empty_like(q2)
        n_chunks = min(M, 132)
        pdw = torch.empty((n_chunks, D), device=q2.device, dtype=torch.float32)
        bd = triton.next_power_of_2(D)
        _qk_rms_bwd_k[(n_chunks,)](q2, wc, do2, rstd, dq2, pdw, q2.stride(0), do2.stride(0), dq2.stride(0), M, D, n_chunks, BLOCK_D=bd, num_warps=2)
        return dq2.reshape(ctx.orig_shape), pdw.sum(dim=0).to(wc.dtype)

def triton_op(q, w):
    return _QKRMSFn.apply(q, w)
"""
    task = KernelTaskSpec(
        task_id=f"seed_qk_rmsnorm_{idx:04d}",
        tier="L1_elementwise",
        split="train",
        name=f"4D Scaled QK-RMSNorm (D={d_head}, scale={scale})",
        description="Compute 4D per-head scaled RMSNorm `(B, T, H, D)` with deterministic 132-chunk backward.",
        reference_code=ref,
        bench_shape={"B": 4, "T": 1024, "H": 16, "D": d_head},
        parity_shapes=({"B": 2, "T": 63, "H": 8, "D": d_head}, {"B": 2, "T": 128, "H": 12, "D": d_head}),
        require_backward=True,
    )
    return VerifiedSFTExample(
        family="param_qk_rmsnorm",
        task=task,
        think="Flatten leading `(B, T, H)` dims into contiguous rows after `.contiguous()`, launch warp-sized `BLOCK_D` per head vector, and accumulate `dw` deterministically across 132 chunks.",
        good_code=good,
    )


def _inject_extended_bug(code: str, bug_kind: str) -> tuple[str, str] | None:
    """7 real Triton failure classes including EXP-0081's exact val/sealed errors."""
    if bug_kind == "tl_sqrt_int":
        m = re.search(r"BLOCK(?:_[A-Z0-9_]+)?:\s*tl\.constexpr", code)
        def_pos = code.find(":\n", code.find("@triton.jit"))
        if not m or def_pos < 0:
            return None
        bname = m.group(0).split(":")[0].strip()
        insert_pos = code.find("\n", def_pos + 2)
        if insert_pos < 0:
            return None
        buggy = code[: insert_pos + 1] + f"    _bad_inv = 1.0 / tl.sqrt({bname})\n" + code[insert_pos + 1 :]
        fix_think = (
            f"Triton CompilationError: `tl.sqrt({bname})` fails because `{bname}` is a `constexpr` integer, "
            "not a float tensor/scalar. Remove the invalid integer `tl.sqrt` or cast to `tl.float32` first."
        )
        return buggy, fix_think

    if bug_kind == "wrong_return_tuple":
        m = re.search(r"return\s+([a-zA-Z0-9_]+)\s*,\s*([a-zA-Z0-9_]+)\s*$", code, re.MULTILINE)
        if not m:
            return None
        buggy = code[: m.start()] + f"return {m.group(1)}" + code[m.end() :]
        fix_think = (
            "KernelGym reported `Output tuple len mismatch` because `triton_op` returned only 1 tensor "
            f"instead of the required tuple `({m.group(1)}, {m.group(2)})`. Restore the full tuple return."
        )
        return buggy, fix_think

    return _inject_triton_compiler_bug(code, bug_kind)


# ---------------------------------------------------------------------------
# Production OSS Triton Kernel Extractor (NVIDIA/CUDA only, strictly firewalled)
# ---------------------------------------------------------------------------


def _extract_oss_triton_records(repos_root: Path, max_per_repo: int = 160) -> list[dict[str, Any]]:
    """Extract clean, AST-valid, NVIDIA-only production `@triton.jit` modules into spec->code records."""
    if not repos_root.exists():
        return []
    target_repos = (
        "liger_kernel",
        "flash_linear_attention",
        "tritonbench",
        "unsloth_kernels",
        "sglang_triton",
        "flash_attention_triton",
        "triton",
        "flaggems",
    )
    records: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    for repo_name in target_repos:
        repo_dir = repos_root / repo_name
        if not repo_dir.exists():
            continue
        repo_count = 0
        for py_path in sorted(repo_dir.rglob("*.py")):
            if repo_count >= max_per_repo:
                break
            rel_str = str(py_path.relative_to(repos_root)).replace("\\", "/")
            low_path = rel_str.lower()
            if any(ex in low_path for ex in _NPU_VENDOR_EXCLUDES):
                continue
            if "/test" in low_path or low_path.endswith("_test.py") or "/benchmarks/" in low_path:
                continue
            try:
                src = py_path.read_text(encoding="utf-8", errors="ignore").strip()
            except OSError:
                continue
            if "@triton.jit" not in src:
                continue
            if len(src) < 500 or len(src) > 12_000:
                continue
            if not _passes_firewall(rel_str + "\n" + src):
                continue
            try:
                tree = ast.parse(src)
            except SyntaxError:
                continue

            jit_fns: list[str] = []
            host_fns: list[str] = []
            autotuned = "@triton.autotune" in src
            for node in tree.body:
                if isinstance(node, ast.FunctionDef):
                    decs = [ast.unparse(d) for d in node.decorator_list]
                    if any("triton.jit" in d for d in decs):
                        args_s = ", ".join(a.arg for a in node.args.args)
                        jit_fns.append(f"{node.name}({args_s})")
                    elif not node.name.startswith("__"):
                        args_s = ", ".join(a.arg for a in node.args.args)
                        host_fns.append(f"{node.name}({args_s})")
                elif isinstance(node, ast.ClassDef):
                    host_fns.append(f"class {node.name}")

            if not jit_fns:
                continue
            chash = hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]
            if chash in seen_hashes:
                continue
            seen_hashes.add(chash)

            mod_doc = (ast.get_docstring(tree) or "").strip().splitlines()
            doc_summary = " ".join(mod_doc[:3])[:320] if mod_doc else f"Production GPU Triton module from `{repo_name}` (`{py_path.name}`)."
            prompt = (
                f"You are an expert NVIDIA GPU Triton kernel engineer.\n"
                f"Implement the production Triton kernel module `{py_path.name}` (source family: `{repo_name}`).\n"
                f"Summary: {doc_summary}\n"
                f"Required `@triton.jit` kernel(s): {', '.join(jit_fns[:6])}\n"
                f"Host wrapper / autograd API: {', '.join(host_fns[:6]) if host_fns else 'direct launch wrapper'}\n"
                f"Use clean FP32 accumulation where numerically sensitive, proper tail masking, and zero register spills.\n"
                f"Provide concise `<think>...</think>` followed by a single ```python ... ``` block."
            )
            think = (
                f"Design {len(jit_fns)} `@triton.jit` kernel(s) (`{', '.join(f.split('(')[0] for f in jit_fns[:4])}`) "
                f"{'with `@triton.autotune` tile configs ' if autotuned else ''}"
                f"and host wrapper `{', '.join(f.split('(')[0] for f in host_fns[:3]) or 'launch'}` "
                "using explicit strides, boundary masks, and `tl.constexpr` block dimensions."
            )
            reply = f"<think>\n{think}\n</think>\n```python\n{src}\n```"
            records.append(
                {
                    "kind": "oss_production_triton",
                    "repo": repo_name,
                    "rel_path": rel_str,
                    "n_jit_kernels": len(jit_fns),
                    "autotuned": autotuned,
                    "sha16": chash,
                    "segments": [[prompt, False], [reply, True]],
                }
            )
            repo_count += 1
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Milestone-2 Superhuman GPU-Verified + OSS Seed Corpus for OSAI-Kernel-1")
    ap.add_argument("--out-dir", type=Path, default=Path.home() / "data" / "superhuman_seed_v1")
    ap.add_argument("--repos-root", type=Path, default=Path.home() / "data" / "kernel_repos")
    ap.add_argument("--n-parametric", type=int, default=184, help="Total parametric verified Triton tasks to generate & verify live on GPU")
    ap.add_argument("--n-repairs", type=int, default=184, help="Live-GPU multi-turn compiler/parity repair trajectories")
    ap.add_argument("--verify-workers", type=int, default=4)
    ap.add_argument("--timeout-sec", type=float, default=45.0)
    ap.add_argument("--extract-oss", action="store_true", help="Also extract NVIDIA-only OSS production Triton kernels from --repos-root")
    ap.add_argument("--max-oss-per-repo", type=int, default=140)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--upload-repo", type=str, default="")
    ap.add_argument("--upload-subdir", type=str, default="")
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    hw: GPUHardwareProfile = detect_gpu_hardware_profile()
    verifier = KernelGymVerifier(
        timeout_sec=args.timeout_sec,
        cache_dir=args.out_dir / "bench_cache",
        hardware_profile=hw,
    )
    print(f"[SEED] Hardware: {hw.name} ({hw.sm_arch}, {hw.num_sms} SMs, {hw.peak_hbm_gbps:.0f} GB/s)", flush=True)

    # Confirm firewall against live task bank IDs
    forbidden_ids = {t.task_id for t in list_kernel_tasks(split="val") + list_kernel_tasks(split="sealed_model1")}

    rng = random.Random(args.seed)
    all_gens = [
        # 13 existing Phase-2 families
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
        # 10 brand-new parametric families
        _gen_param_fused_act_affine,
        _gen_param_layernorm_affine,
        _gen_param_lion_optimizer,
        _gen_param_adamw_optimizer,
        _gen_param_split_half_rope,
        _gen_param_block_quant_sym,
        _gen_param_softcap_log_softmax,
        _gen_param_moe_topk_router,
        _gen_param_fused_add_rmsnorm_gate,
        _gen_param_relu2_glu_res,
        _gen_param_qk_l2_rms_norm,
    ]
    print(f"[SEED] Generating {args.n_parametric} parametric candidates across {len(all_gens)} families...", flush=True)

    candidates: list[tuple[int, VerifiedSFTExample, str, str]] = []
    for idx in range(args.n_parametric):
        gen = all_gens[idx % len(all_gens)]
        ex = gen(rng, idx)
        assert ex.task.task_id not in forbidden_ids, f"Firewall violation: {ex.task.task_id}"
        assert _passes_firewall(ex.task.task_id + "\n" + ex.task.name), f"Firewall keyword hit: {ex.task.task_id}"
        prompt = format_kernel_prompt(ex.task, hw, include_one_shot_example=(idx % 3 == 0))
        reply = f"<think>\n{ex.think}\n</think>\n```python\n{ex.good_code.strip()}\n```"
        candidates.append((idx, ex, prompt, reply))

    # 1. Parallel Live-GPU KernelGym Verification of EVERY generated parametric candidate
    verified_single: list[dict[str, Any]] = []
    passed_items: list[tuple[int, VerifiedSFTExample, str, str]] = []
    family_stats: dict[str, dict[str, Any]] = {}
    failed_count = 0

    def _verify_one(item: tuple[int, VerifiedSFTExample, str, str]) -> tuple[int, VerifiedSFTExample, str, str, Any]:
        idx, ex, prompt, reply = item
        res = verifier.verify_code(ex.task, reply)
        return idx, ex, prompt, reply, res

    with ThreadPoolExecutor(max_workers=max(1, args.verify_workers)) as pool:
        futs = [pool.submit(_verify_one, it) for it in candidates]
        for done_n, fut in enumerate(as_completed(futs), start=1):
            idx, ex, prompt, reply, res = fut.result()
            st = family_stats.setdefault(ex.family, {"tested": 0, "passed": 0, "spds": [], "spills": 0})
            st["tested"] += 1
            if res.passed:
                st["passed"] += 1
                st["spds"].append(float(res.speedup_vs_compile))
                st["spills"] += int(res.max_reg_spills)
                passed_items.append((idx, ex, prompt, reply))
                verified_single.append(
                    {
                        "kind": "verified_parametric_single",
                        "family": ex.family,
                        "task_id": ex.task.task_id,
                        "tier": ex.task.tier,
                        "require_backward": ex.task.require_backward,
                        "osu_grade": res.osu_grade,
                        "reward": float(res.reward),
                        "speedup_vs_compile": float(res.speedup_vs_compile),
                        "speedup_vs_eager": float(res.speedup_vs_eager),
                        "hbm_gbps": float(res.achieved_hbm_gbps),
                        "max_reg_spills": int(res.max_reg_spills),
                        "segments": [[prompt, False], [reply, True]],
                    }
                )
            else:
                failed_count += 1
                print(
                    f"  [VERIFY FAIL] {ex.family}/{ex.task.task_id}: stage={res.stage_reached} err={str(res.error_message)[:140]}",
                    flush=True,
                )
            if done_n % 24 == 0 or done_n == len(candidates):
                el = time.perf_counter() - t0
                print(
                    f"  [VERIFY {done_n:3d}/{len(candidates)}] passed={len(passed_items)} failed={failed_count} ({el:.1f}s)",
                    flush=True,
                )

    # 2. Live-GPU Multi-Turn Compiler & Parity Bug Repair Trajectories (7 failure classes)
    bug_kinds = (
        "missing_grid",
        "static_range_runtime",
        "non_constexpr_block",
        "undefined_ptr",
        "bad_tail_mask",
        "tl_sqrt_int",
        "wrong_return_tuple",
    )
    passed_items.sort(key=lambda x: x[0])
    repair_jobs: list[tuple[VerifiedSFTExample, str, str, str, str, str]] = []
    for k, (idx, ex, prompt, good_reply) in enumerate(passed_items[: args.n_repairs]):
        bk = bug_kinds[(idx + k) % len(bug_kinds)]
        inj = _inject_extended_bug(ex.good_code.strip(), bk)
        if inj is None:
            for fallback_bk in ("tl_sqrt_int", "missing_grid", "non_constexpr_block", "bad_tail_mask"):
                inj = _inject_extended_bug(ex.good_code.strip(), fallback_bk)
                if inj is not None:
                    bk = fallback_bk
                    break
        if inj is not None:
            bcode, fthink = inj
            repair_jobs.append((ex, prompt, good_reply, bk, bcode, fthink))

    verified_repairs: list[dict[str, Any]] = []

    def _run_repair_fb(job: tuple[VerifiedSFTExample, str, str, str, str, str]) -> dict[str, Any] | None:
        ex, prompt, _good_reply, bk, bcode, fthink = job
        breply = f"<think>\n{ex.think}\n</think>\n```python\n{bcode}\n```"
        bres = verifier.verify_code(ex.task, breply)
        if bres.passed:
            return None
        fb = "\n\n" + format_kernel_feedback(bres, turn_idx=1, max_turns=2) + "\n"
        freply = f"<think>\n{fthink}\n</think>\n```python\n{ex.good_code.strip()}\n```"
        return {
            "kind": "verified_multiturn_repair",
            "family": ex.family,
            "task_id": ex.task.task_id,
            "bug_kind": bk,
            "buggy_stage": bres.stage_reached,
            "buggy_reward": float(bres.reward),
            "segments": [[prompt, False], [breply, False], [fb, False], [freply, True]],
        }

    print(f"[SEED] Running {len(repair_jobs)} live H100 multi-turn compiler/parity repair diagnostics...", flush=True)
    with ThreadPoolExecutor(max_workers=max(1, args.verify_workers)) as pool:
        futs_r = [pool.submit(_run_repair_fb, j) for j in repair_jobs]
        for done_r, fut in enumerate(as_completed(futs_r), start=1):
            rec = fut.result()
            if rec is not None:
                verified_repairs.append(rec)
            if done_r % 30 == 0 or done_r == len(repair_jobs):
                print(
                    f"  [REPAIR {done_r:3d}/{len(repair_jobs)}] captured={len(verified_repairs)} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    # 3. Production OSS Triton Kernel Extraction
    oss_records: list[dict[str, Any]] = []
    if args.extract_oss:
        print(f"[SEED] Extracting NVIDIA-only production Triton modules from {args.repos_root}...", flush=True)
        oss_records = _extract_oss_triton_records(args.repos_root, max_per_repo=args.max_oss_per_repo)
        by_repo: dict[str, int] = {}
        for r in oss_records:
            by_repo[r["repo"]] = by_repo.get(r["repo"], 0) + 1
        print(f"  [OSS] Extracted {len(oss_records)} firewalled production Triton modules: {by_repo}", flush=True)

    # 4. Write clean JSONL artifacts + manifest
    p_verified = args.out_dir / "verified_parametric_and_repairs_h100_v1.jsonl"
    with p_verified.open("w", encoding="utf-8") as f:
        for rec in verified_single + verified_repairs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    p_oss = args.out_dir / "oss_production_triton_v1.jsonl"
    with p_oss.open("w", encoding="utf-8") as f:
        for rec in oss_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    fam_summary = {
        fam: {
            "tested": st["tested"],
            "passed": st["passed"],
            "mean_spd_compile": round(sum(st["spds"]) / max(1, len(st["spds"])), 3),
            "total_spills": st["spills"],
        }
        for fam, st in sorted(family_stats.items())
    }
    summary = {
        "hardware": hw.name,
        "wall_sec": round(time.perf_counter() - t0, 1),
        "n_families": len(all_gens),
        "n_parametric_tested": len(candidates),
        "n_parametric_passed": len(verified_single),
        "n_parametric_failed": failed_count,
        "n_multiturn_repairs_verified": len(verified_repairs),
        "n_oss_production_triton": len(oss_records),
        "total_trajectories": len(verified_single) + len(verified_repairs) + len(oss_records),
        "family_summary": fam_summary,
    }
    p_summary = args.out_dir / "seed_corpus_summary.json"
    p_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SUPERHUMAN SEED CORPUS SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    if args.upload_repo and args.upload_subdir:
        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        api = HfApi(token=token)
        for fp in (p_verified, p_oss, p_summary):
            info = api.upload_file(
                path_or_fileobj=str(fp),
                path_in_repo=f"{args.upload_subdir}/{fp.name}",
                repo_id=args.upload_repo,
                repo_type="model",
                commit_message=f"Upload OSAI-Kernel-1 superhuman seed corpus: {fp.name}",
            )
            print(f"  [HF UPLOADED] {args.upload_repo}/{args.upload_subdir}/{fp.name} -> {info}", flush=True)


if __name__ == "__main__":
    main()
