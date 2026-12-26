"""Procedural Infinite Triton Kernel Task Generator (`KernelFuzzer`) for OSAI-Kernel-1.

Synthesizes unlimited, deterministic, anti-cheat-protected `KernelTaskSpec` tasks across
L1 (elementwise/norm), L2 (reductions/convs/recurrences/optimizers), and L3 (tiled linear
epilogues & attention variants) so Phase-2 Rejection-Sampled SFT and Phase-3 Multi-Turn
`Dr. GRPO + DAPO` never overfit the fixed 26-task curriculum and stay strictly disjoint
from `val` and `sealed_model1`.

100% pure Python / CPU-safe at import time (zero hard `torch` imports).
"""

from __future__ import annotations

import random

from model1.rl.envs.kernel_gym import KernelTaskSpec


def _fuzz_l1_gated_mlp(rng: random.Random, idx: int) -> KernelTaskSpec:
    act = rng.choice(["silu", "gelu_tanh", "softcap_tanh", "mish"])
    gate_act = rng.choice(["sigmoid", "tanh", "identity"])
    softcap = rng.choice([None, 4.0, 12.0, 30.0]) if act == "softcap_tanh" else None
    use_scale = rng.choice([True, False])
    d_bench = rng.choice([384, 512, 768, 1024, 1536])
    m_bench = rng.choice([8192, 16384, 32768])

    act_expr = {
        "silu": "gf * torch.sigmoid(gf)",
        "gelu_tanh": "0.5 * gf * (1.0 + torch.tanh(0.7978845608 * (gf + 0.044715 * gf * gf * gf)))",
        "softcap_tanh": f"({softcap or 8.0} * torch.tanh(gf / {softcap or 8.0})) * torch.sigmoid(gf)",
        "mish": "gf * torch.tanh(torch.nn.functional.softplus(gf))",
    }[act]
    u_expr = {
        "sigmoid": "torch.sigmoid(uf)",
        "tanh": "torch.tanh(uf)",
        "identity": "uf",
    }[gate_act]

    if use_scale:
        ref = f"""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["M"], 2 * shape["D"]), device=device, dtype=dtype, generator=g) * 1.8
    s = torch.randn((shape["D"],), device=device, dtype=dtype, generator=g) * 0.2 + 1.0
    return (x, s)

def reference_op(x, s):
    g, u = x.chunk(2, dim=-1)
    gf, uf = g.float(), u.float()
    a = {act_expr}
    b = {u_expr}
    return (a * b * s.float()).to(x.dtype)
"""
    else:
        ref = f"""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["M"], 2 * shape["D"]), device=device, dtype=dtype, generator=g) * 1.8
    return (x,)

def reference_op(x):
    g, u = x.chunk(2, dim=-1)
    gf, uf = g.float(), u.float()
    a = {act_expr}
    b = {u_expr}
    return (a * b).to(x.dtype)
"""
    forbid = ("torch.nn.functional.gelu", "torch.nn.functional.silu", "torch.nn.functional.mish")
    return KernelTaskSpec(
        task_id=f"fuzz_l1_gated_{idx:04d}",
        tier="L1_elementwise",
        split="train",
        name=f"[Fuzz L1] Packed Gated Activation ({act} x {gate_act}, scale={use_scale})",
        description=f"Fused packed `[M, 2*D] -> [M, D]` activation `{act}` modulated by `{gate_act}` (scale={use_scale}) in 1 pass + exact backward.",
        reference_code=ref,
        bench_shape={"M": m_bench, "D": d_bench},
        parity_shapes=({"M": 64, "D": 128}, {"M": 127, "D": 192}, {"M": 255, "D": min(d_bench, 512)}),
        forbidden_ops=forbid,
        hints="Keep all intermediates in FP32 registers and write fused forward + backward Triton kernels.",
    )


def _fuzz_l1_norm_postop(rng: random.Random, idx: int) -> KernelTaskSpec:
    norm_kind = rng.choice(["rmsnorm", "layernorm"])
    with_res = rng.choice([True, False])
    post_act = rng.choice(["none", "silu", "gelu_tanh", "tanh_blend"])
    eps = rng.choice([1e-5, 1e-6])
    d_bench = rng.choice([1024, 1536, 2048, 2304])
    m_bench = rng.choice([2048, 4096])

    inp_lines = [
        '    x = torch.randn((shape["M"], shape["D"]), device=device, dtype=dtype, generator=g)',
        '    w = torch.ones((shape["D"],), device=device, dtype=dtype) + 0.1 * torch.randn((shape["D"],), device=device, dtype=dtype, generator=g)',
    ]
    args_sig = ["x", "w"]
    if with_res:
        inp_lines.append('    r = torch.randn((shape["M"], shape["D"]), device=device, dtype=dtype, generator=g)')
        args_sig.append("r")
    if norm_kind == "layernorm":
        inp_lines.append('    b = torch.randn((shape["D"],), device=device, dtype=dtype, generator=g) * 0.1')
        args_sig.append("b")
    if post_act == "tanh_blend":
        inp_lines.append('    gate = torch.randn((shape["M"], shape["D"]), device=device, dtype=dtype, generator=g)')
        args_sig.append("gate")

    base_expr = "(x.float() + r.float())" if with_res else "x.float()"
    if norm_kind == "rmsnorm":
        norm_block = (
            f"    h = {base_expr}\n"
            f"    inv = torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + {eps})\n"
            f"    y = h * inv * w.float()"
        )
    else:
        norm_block = (
            f"    h = {base_expr}\n"
            f"    mu = h.mean(dim=-1, keepdim=True)\n"
            f"    var = (h - mu).square().mean(dim=-1, keepdim=True)\n"
            f"    y = (h - mu) * torch.rsqrt(var + {eps}) * w.float() + b.float()"
        )

    post_block = {
        "none": "    out = y",
        "silu": "    out = y * torch.sigmoid(y)",
        "gelu_tanh": "    out = 0.5 * y * (1.0 + torch.tanh(0.7978845608 * (y + 0.044715 * y * y * y)))",
        "tanh_blend": "    out = y * torch.tanh(gate.float())",
    }[post_act]

    ret_expr = "(out.to(x.dtype), h.to(x.dtype))" if with_res else "out.to(x.dtype)"
    ref = f"""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
{chr(10).join(inp_lines)}
    return ({", ".join(args_sig)},)

def reference_op({", ".join(args_sig)}):
{norm_block}
{post_block}
    return {ret_expr}
"""
    return KernelTaskSpec(
        task_id=f"fuzz_l1_norm_{idx:04d}",
        tier="L1_elementwise",
        split="train",
        name=f"[Fuzz L1] Fused {norm_kind.upper()} (res={with_res}, post={post_act})",
        description=f"Single-pass rowwise {norm_kind} (eps={eps}, residual={with_res}, post={post_act}) with exact Triton backward.",
        reference_code=ref,
        bench_shape={"M": m_bench, "D": d_bench},
        parity_shapes=({"M": 64, "D": 256}, {"M": 95, "D": 384}, {"M": 129, "D": min(d_bench, 1024)}),
        forbidden_ops=("torch.nn.functional.rms_norm", "torch.nn.functional.layer_norm"),
        hints="Cache row statistics (`inv`, `mu`) from forward for 1-pass backward without recomputing reductions.",
    )


def _fuzz_l2_masked_softmax(rng: random.Random, idx: int) -> KernelTaskSpec:
    temp = rng.choice([0.5, 0.70710678, 1.0, 1.25])
    softcap = rng.choice([None, 15.0, 30.0])
    out_kind = rng.choice(["probs", "log_softmax"])
    m_bench = rng.choice([2048, 4096])
    n_bench = rng.choice([1024, 2048, 4096])

    cap_line = f"    s = {softcap} * torch.tanh(s / {softcap})\n" if softcap else ""
    out_line = (
        "    return torch.softmax(s + mask, dim=-1).to(x.dtype)"
        if out_kind == "probs"
        else "    return torch.log_softmax(s + mask, dim=-1).to(x.dtype)"
    )
    ref = f"""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["M"], shape["N"]), device=device, dtype=dtype, generator=g) * 2.0
    mask = torch.where(torch.rand((shape["M"], shape["N"]), device=device, generator=g) > 0.2, 0.0, -1e9).to(torch.float32)
    return (x, mask)

def reference_op(x, mask):
    s = x.float() * {temp}
{cap_line}{out_line}
"""
    return KernelTaskSpec(
        task_id=f"fuzz_l2_softmax_{idx:04d}",
        tier="L2_fused_reduction",
        split="train",
        name=f"[Fuzz L2] Online Masked {out_kind} (temp={temp}, cap={softcap})",
        description=f"Online FP32 rowwise masked `{out_kind}` (scale={temp}, softcap={softcap}) over `[M, N]` + exact backward.",
        reference_code=ref,
        bench_shape={"M": m_bench, "N": n_bench},
        parity_shapes=({"M": 64, "N": 256}, {"M": 63, "N": 509}, {"M": 96, "N": 1024}),
        forbidden_ops=("torch.softmax", "torch.nn.functional.softmax", "torch.log_softmax", "torch.nn.functional.log_softmax"),
        hints="Use online max+sum reduction in FP32; avoid materializing FP32 `[M, N]` intermediates.",
    )


def _fuzz_l2_causal_conv(rng: random.Random, idx: int) -> KernelTaskSpec:
    taps = rng.choice([3, 4, 5, 6])
    with_res = rng.choice([True, False])
    post_silu = rng.choice([True, False])
    c_bench = rng.choice([512, 1024, 1536, 2304])
    t_bench = rng.choice([512, 1024])
    pad_l = taps - 1
    terms = " + ".join(
        f"xp[:, {pad_l - k}:{'' if k == 0 else f'-{k}'}] * wf[:, {pad_l - k}]" for k in range(taps)
    )
    res_part = " + x.float()" if with_res else ""
    scale_f = round((taps + (1 if with_res else 0)) ** -0.5, 8)
    act_line = "    y = y * torch.sigmoid(y)\n" if post_silu else ""

    ref = f"""
import torch
import torch.nn.functional as F

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["B"], shape["T"], shape["C"]), device=device, dtype=dtype, generator=g)
    w = torch.randn((shape["C"], {taps}), device=device, dtype=dtype, generator=g) * 0.25
    return (x, w)

def reference_op(x, w):
    xp = F.pad(x.float(), (0, 0, {pad_l}, 0))
    wf = w.float()
    y = ({terms}{res_part}) * {scale_f}
{act_line}    return y.to(x.dtype)
"""
    return KernelTaskSpec(
        task_id=f"fuzz_l2_conv{taps}t_{idx:04d}",
        tier="L2_fused_reduction",
        split="train",
        name=f"[Fuzz L2] Zero-Pad Causal {taps}-Tap Depthwise Conv (res={with_res}, silu={post_silu})",
        description=f"Fused zero-pad causal {taps}-tap depthwise conv directly in `[B, T, C]` (res={with_res}, silu={post_silu}) + exact backward.",
        reference_code=ref,
        bench_shape={"B": 4, "T": t_bench, "C": c_bench},
        parity_shapes=({"B": 2, "T": 64, "C": 128}, {"B": 2, "T": 71, "C": 256}),
        forbidden_ops=("torch.nn.functional.conv1d", "torch.conv1d"),
        hints="Tile over `(B, T_block, C_block)` keeping the sliding tap window in registers — zero `F.pad` HBM allocation!",
    )


def _fuzz_l2_diag_recurrence(rng: random.Random, idx: int) -> KernelTaskSpec:
    decay_mode = rng.choice(["sigmoid", "exp_neg_softplus"])
    separate_b = rng.choice([True, False])
    t_bench = rng.choice([512, 1024])
    d_bench = rng.choice([512, 1024])

    a_expr = "torch.sigmoid(g.float())" if decay_mode == "sigmoid" else "torch.exp(-torch.nn.functional.softplus(g.float()))"
    if separate_b:
        b_inp = '    b_gate = torch.randn((shape["B"], shape["T"], shape["D"]), device=device, dtype=dtype, generator=gen)\n    return (x, g, b_gate)'
        sig = "x, g, b_gate"
        step_expr = "a[:, t] * h + torch.sigmoid(b_gate[:, t].float()) * xf[:, t]"
    else:
        b_inp = "    return (x, g)"
        sig = "x, g"
        step_expr = "a[:, t] * h + (1.0 - a[:, t]) * xf[:, t]"

    ref = f"""
import torch

def make_inputs(shape, device, dtype, seed):
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["B"], shape["T"], shape["D"]), device=device, dtype=dtype, generator=gen) * 0.5
    g = torch.randn((shape["B"], shape["T"], shape["D"]), device=device, dtype=dtype, generator=gen)
{b_inp}

def reference_op({sig}):
    B, T, D = x.shape
    a = {a_expr}
    xf = x.float()
    h = torch.zeros((B, D), device=x.device, dtype=torch.float32)
    outs = []
    for t in range(T):
        h = {step_expr}
        outs.append(h)
    return torch.stack(outs, dim=1).to(x.dtype)
"""
    return KernelTaskSpec(
        task_id=f"fuzz_l2_scan_{idx:04d}",
        tier="L2_fused_reduction",
        split="train",
        name=f"[Fuzz L2] Causal Diagonal Linear Scan ({decay_mode}, sep_b={separate_b})",
        description="Fused causal diagonal recurrence `h_t = a_t * h_{t-1} + b_t * x_t` over `[B, T, D]` in SRAM + exact reverse-scan backward.",
        reference_code=ref,
        bench_shape={"B": 4, "T": t_bench, "D": d_bench},
        parity_shapes=({"B": 2, "T": 64, "D": 128}, {"B": 2, "T": 97, "D": 192}),
        hints="One CTA per `(b, d_block)` loops over `t=0..T-1` keeping `h` in FP32 registers (1 read + 1 write per element); backward is exact reverse recurrence!",
    )


def _fuzz_l2_optimizer_update(rng: random.Random, idx: int) -> KernelTaskSpec:
    rule = rng.choice(["cautious_adamw", "lion", "rms_matched_update"])
    lr = rng.choice([1e-3, 3e-4, 1e-4])
    wd = rng.choice([0.01, 0.05])
    if rule == "cautious_adamw":
        ref = f"""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    N = shape["N"]
    w = torch.randn((N,), device=device, dtype=dtype, generator=g)
    grad = torch.randn((N,), device=device, dtype=dtype, generator=g) * 0.1
    m = torch.randn((N,), device=device, dtype=torch.float32, generator=g) * 0.05
    v = torch.rand((N,), device=device, dtype=torch.float32, generator=g) * 0.01 + 1e-5
    return (w, grad, m, v)

def reference_op(w, grad, m, v):
    gf = grad.float()
    m_new = 0.9 * m + 0.1 * gf
    v_new = 0.95 * v + 0.05 * gf * gf
    u = m_new * torch.rsqrt(v_new + 1e-12)
    wf = w.float()
    wd_term = torch.where(u * wf > 0.0, {wd} * wf, torch.zeros_like(wf))
    w_new = wf - {lr} * (u + wd_term)
    return w_new.to(w.dtype), m_new, v_new
"""
        bench_shape = {"N": 8_388_608}
        parity_shapes = ({"N": 4096}, {"N": 65537})
    elif rule == "lion":
        ref = f"""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    N = shape["N"]
    w = torch.randn((N,), device=device, dtype=dtype, generator=g)
    grad = torch.randn((N,), device=device, dtype=dtype, generator=g) * 0.1
    m = torch.randn((N,), device=device, dtype=torch.float32, generator=g) * 0.1
    return (w, grad, m)

def reference_op(w, grad, m):
    gf = grad.float()
    upd = torch.sign(0.9 * m + 0.1 * gf)
    m_new = 0.99 * m + 0.01 * gf
    wf = w.float()
    w_new = wf * (1.0 - {lr * wd}) - {lr} * upd
    return w_new.to(w.dtype), m_new
"""
        bench_shape = {"N": 8_388_608}
        parity_shapes = ({"N": 4096}, {"N": 65537})
    else:
        ref = f"""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    s = (shape["M"], shape["N"])
    w = torch.randn(s, device=device, dtype=dtype, generator=g) * 0.1
    u = torch.randn(s, device=device, dtype=dtype, generator=g) * 0.2
    return (w, u)

def reference_op(w, u):
    uf = u.float()
    row_rms = torch.sqrt(uf.square().mean(dim=-1, keepdim=True) + 1e-8)
    u_scaled = uf * (0.2 / row_rms)
    wf = w.float()
    w_new = wf - {lr} * (u_scaled + torch.where(u_scaled * wf > 0.0, {wd} * wf, torch.zeros_like(wf)))
    return w_new.to(w.dtype)
"""
        bench_shape = {"M": 4096, "N": 2304}
        parity_shapes = ({"M": 64, "N": 256}, {"M": 127, "N": 512})

    return KernelTaskSpec(
        task_id=f"fuzz_l2_opt_{rule}_{idx:04d}",
        tier="L2_fused_reduction",
        split="train",
        name=f"[Fuzz L2] Fused Optimizer Step ({rule}, lr={lr}, wd={wd})",
        description=f"Single-pass fused `{rule}` optimizer update without mutating inputs (returns updated tensors).",
        reference_code=ref,
        bench_shape=bench_shape,
        parity_shapes=parity_shapes,
        require_backward=False,
        check_stress=(rule != "lion"),  # sign(0) tie sensitivity
        hints="Vectorize contiguous loads (`BLOCK_SIZE=1024`) to saturate HBM bandwidth in a single pass.",
    )


def _fuzz_l3_tiled_linear_epilogue(rng: random.Random, idx: int) -> KernelTaskSpec:
    epi = rng.choice(["bias_silu", "residual_tanh_cap", "residual_scale"])
    m_bench = rng.choice([2048, 4096])
    k_bench = rng.choice([1024, 2048, 2304])
    n_bench = rng.choice([1024, 1536, 2304])

    if epi == "bias_silu":
        ref = """
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["M"], shape["K"]), device=device, dtype=dtype, generator=g) * 0.2
    w = torch.randn((shape["N"], shape["K"]), device=device, dtype=dtype, generator=g) * 0.1
    b = torch.randn((shape["N"],), device=device, dtype=dtype, generator=g) * 0.1
    return (x, w, b)

def reference_op(x, w, b):
    y = (x @ w.T).float() + b.float()
    return (y * torch.sigmoid(y)).to(x.dtype)
"""
    elif epi == "residual_tanh_cap":
        ref = """
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["M"], shape["K"]), device=device, dtype=dtype, generator=g) * 0.2
    w = torch.randn((shape["N"], shape["K"]), device=device, dtype=dtype, generator=g) * 0.1
    r = torch.randn((shape["M"], shape["N"]), device=device, dtype=dtype, generator=g) * 0.2
    return (x, w, r)

def reference_op(x, w, r):
    y = (x @ w.T).float() + r.float()
    return (20.0 * torch.tanh(y / 20.0)).to(x.dtype)
"""
    else:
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

    return KernelTaskSpec(
        task_id=f"fuzz_l3_lin_{epi}_{idx:04d}",
        tier="L3_sequence_moe_attn",
        split="train",
        name=f"[Fuzz L3] Tiled Linear + Fused {epi} Epilogue",
        description=f"Tiled Triton matmul `x @ w.T` with fused `{epi}` epilogue directly in SRAM accumulator before HBM store.",
        reference_code=ref,
        bench_shape={"M": m_bench, "K": k_bench, "N": n_bench},
        parity_shapes=({"M": 128, "K": 128, "N": 128}, {"M": 191, "K": 256, "N": 256}),
        forbidden_ops=("torch.nn.functional.linear", "torch.matmul", "torch.mm"),
        require_backward=False,
        atol=4e-2,
        rtol=4e-2,
        hints="Use L2-swizzled PID grouping (`GROUP_SIZE_M=8`), `tl.dot(a, b)` with FP32 accumulator, and fuse epilogue before `tl.store`.",
    )


def _fuzz_l3_causal_attn_variant(rng: random.Random, idx: int) -> KernelTaskSpec:
    variant = rng.choice(["softcap", "alibi_slope"])
    d_head = rng.choice([64, 128])
    t_bench = rng.choice([512, 1024])
    if variant == "softcap":
        cap = rng.choice([20.0, 30.0, 50.0])
        ref = f"""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    B, T, Hq, Hk, D = shape["B"], shape["T"], shape["Hq"], shape["Hk"], shape["D"]
    q = torch.randn((B, Hq, T, D), device=device, dtype=dtype, generator=g) * 0.25
    k = torch.randn((B, Hk, T, D), device=device, dtype=dtype, generator=g) * 0.25
    v = torch.randn((B, Hk, T, D), device=device, dtype=dtype, generator=g) * 0.25
    return (q, k, v)

def reference_op(q, k, v):
    B, Hq, T, D = q.shape
    gqa = Hq // k.shape[1]
    kr = k.repeat_interleave(gqa, dim=1).float()
    vr = v.repeat_interleave(gqa, dim=1).float()
    sc = torch.matmul(q.float(), kr.transpose(-2, -1)) * (D ** -0.5)
    sc = {cap} * torch.tanh(sc / {cap})
    pos = torch.arange(T, device=q.device)
    sc = sc.masked_fill(~(pos[:, None] >= pos[None, :])[None, None], -float("inf"))
    return torch.matmul(torch.softmax(sc, dim=-1), vr).to(q.dtype)
"""
        desc = f"Tiled causal GQA FlashAttention with logit softcap `{cap}*tanh(s/{cap})` in SRAM + exact backward."
    else:
        ref = """
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    B, T, Hq, Hk, D = shape["B"], shape["T"], shape["Hq"], shape["Hk"], shape["D"]
    q = torch.randn((B, Hq, T, D), device=device, dtype=dtype, generator=g) * 0.25
    k = torch.randn((B, Hk, T, D), device=device, dtype=dtype, generator=g) * 0.25
    v = torch.randn((B, Hk, T, D), device=device, dtype=dtype, generator=g) * 0.25
    slopes = torch.linspace(0.01, 0.25, Hq, device=device, dtype=torch.float32)
    return (q, k, v, slopes)

def reference_op(q, k, v, slopes):
    B, Hq, T, D = q.shape
    gqa = Hq // k.shape[1]
    kr = k.repeat_interleave(gqa, dim=1).float()
    vr = v.repeat_interleave(gqa, dim=1).float()
    pos = torch.arange(T, device=q.device)
    dist = (pos[:, None] - pos[None, :]).clamp_min(0).float()
    sc = torch.matmul(q.float(), kr.transpose(-2, -1)) * (D ** -0.5) - slopes[None, :, None, None] * dist[None, None]
    sc = sc.masked_fill(~(pos[:, None] >= pos[None, :])[None, None], -float("inf"))
    return torch.matmul(torch.softmax(sc, dim=-1), vr).to(q.dtype)
"""
        desc = "Tiled causal GQA FlashAttention with per-head ALiBi linear distance slopes in SRAM + exact backward."

    return KernelTaskSpec(
        task_id=f"fuzz_l3_attn_{variant}_{idx:04d}",
        tier="L3_sequence_moe_attn",
        split="train",
        name=f"[Fuzz L3] Causal GQA FlashAttention ({variant})",
        description=desc,
        reference_code=ref,
        bench_shape={"B": 4, "T": t_bench, "Hq": 16, "Hk": 4, "D": d_head},
        parity_shapes=({"B": 2, "T": 128, "Hq": 8, "Hk": 2, "D": 64}, {"B": 2, "T": 192, "Hq": 8, "Hk": 4, "D": d_head}),
        forbidden_ops=("torch.nn.functional.scaled_dot_product_attention",),
        atol=3e-2,
        rtol=3e-2,
        hints="Use FlashAttention-2 online softmax with `log2(e)` scaling (`tl.exp2`), skip upper-triangular K/V blocks cleanly.",
    )


_TIER_GENERATORS = {
    "L1_elementwise": (_fuzz_l1_gated_mlp, _fuzz_l1_norm_postop),
    "L2_fused_reduction": (
        _fuzz_l2_masked_softmax,
        _fuzz_l2_causal_conv,
        _fuzz_l2_diag_recurrence,
        _fuzz_l2_optimizer_update,
    ),
    "L3_sequence_moe_attn": (_fuzz_l3_tiled_linear_epilogue, _fuzz_l3_causal_attn_variant),
}


def generate_fuzzed_kernel_tasks(
    count: int,
    *,
    seed: int = 2026,
    tiers: tuple[str, ...] = ("L1_elementwise", "L2_fused_reduction", "L3_sequence_moe_attn"),
) -> tuple[KernelTaskSpec, ...]:
    """Deterministically synthesize `count` fresh procedural `KernelTaskSpec` tasks for RL/SFT."""
    if count <= 0:
        return ()
    for t in tiers:
        if t not in _TIER_GENERATORS:
            raise ValueError(f"Unknown fuzzer tier={t!r}; valid={tuple(_TIER_GENERATORS)}")
    rng = random.Random(seed)
    tasks: list[KernelTaskSpec] = []
    for idx in range(count):
        tier = tiers[idx % len(tiers)]
        gen_fn = rng.choice(_TIER_GENERATORS[tier])
        tasks.append(gen_fn(rng, idx))
    return tuple(tasks)
