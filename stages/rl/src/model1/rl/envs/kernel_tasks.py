"""Curated & Sealed Triton GPU Kernel Task Bank for OSAI-Kernel-1 (40 Tasks Across 4 Tiers).

Splits:
  - `train` (26 tasks): L1 elementwise fusions, L2 reductions/convs/scans, L3 tiled matmul/attention/MoE.
  - `val` (6 tasks): Held-out validation tasks across L1/L2/L3 for GRPO checkpoint selection.
  - `sealed_model1` (8 tasks): Real, unoptimized/high-leverage bottlenecks directly from
    `model1-recipe` (`Inkling-2-3.76B-Grafted` & `SeedV0`). Never included in Midtrain or SFT!
"""

from __future__ import annotations

from model1.rl.envs.kernel_gym import KernelTaskSpec

KERNEL_TASK_BANK: tuple[KernelTaskSpec, ...] = (
    # =========================================================================
    # TIER L1: Memory-Bound Elementwise & Normalization Fusions (10 tasks)
    # =========================================================================
    KernelTaskSpec(
        task_id="l1_softcapped_swiglu",
        tier="L1_elementwise",
        split="train",
        name="Softcapped Packed SwiGLU",
        description="Compute `out = (g_cap * tanh(g / g_cap)) * sigmoid(g) * (u_cap * tanh(u / u_cap))` from packed `[M, 2*D]` input.",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["M"], 2 * shape["D"]), device=device, dtype=dtype, generator=g) * 2.5
    return (x,)

def reference_op(x):
    g, u = x.chunk(2, dim=-1)
    gf, uf = g.float(), u.float()
    gc = 4.0 * torch.tanh(gf / 4.0)
    uc = 25.0 * torch.tanh(uf / 25.0)
    return (gc * torch.sigmoid(gf) * uc).to(x.dtype)
""",
        bench_shape={"M": 32768, "D": 384},
        parity_shapes=({"M": 127, "D": 192}, {"M": 512, "D": 384}, {"M": 257, "D": 128}),
        hints="Use overflow-free `e = exp2(-2*log2e*|z|); tanh = sign*(1-e)/(1+e); sech2 = 4*e/(1+e)^2` in FP32.",
    ),
    KernelTaskSpec(
        task_id="l1_rmsnorm_residual_add",
        tier="L1_elementwise",
        split="train",
        name="Fused Residual Add + Weighted RMSNorm",
        description="Compute `h = x + residual` and `y = RMSNorm(h, weight, eps=1e-6)` returning `(y, h)` in one memory pass.",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["M"], shape["D"]), device=device, dtype=dtype, generator=g)
    r = torch.randn((shape["M"], shape["D"]), device=device, dtype=dtype, generator=g)
    w = torch.ones((shape["D"],), device=device, dtype=dtype) + 0.1 * torch.randn((shape["D"],), device=device, dtype=dtype, generator=g)
    return (x, r, w)

def reference_op(x, r, w):
    h = (x.float() + r.float())
    inv_rms = torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + 1e-6)
    y = (h * inv_rms * w.float()).to(x.dtype)
    return y, h.to(x.dtype)
""",
        bench_shape={"M": 4096, "D": 2304},
        parity_shapes=({"M": 63, "D": 512}, {"M": 256, "D": 1152}, {"M": 129, "D": 2304}),
        forbidden_ops=("torch.nn.functional.rms_norm",),
        hints="One CTA per row caching `h` in registers eliminates 2 HBM round-trips; save `inv_rms` for backward.",
    ),
    KernelTaskSpec(
        task_id="l1_ring_rmsnorm",
        tier="L1_elementwise",
        split="train",
        name="Ring-Local Block RMSNorm",
        description="Apply independent RMSNorm across `C` ring groups of width `D_ring` (`x: [M, C*D_ring]`, `w: [C, D_ring]`).",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["M"], shape["C"] * shape["D_ring"]), device=device, dtype=dtype, generator=g)
    w = torch.ones((shape["C"], shape["D_ring"]), device=device, dtype=dtype)
    return (x, w)

def reference_op(x, w):
    c, dr = w.shape
    xr = x.float().view(-1, c, dr)
    inv = torch.rsqrt(xr.square().mean(dim=-1, keepdim=True) + 1e-6)
    return (xr * inv * w.float().unsqueeze(0)).reshape_as(x).to(x.dtype)
""",
        bench_shape={"M": 4096, "C": 16, "D_ring": 144},
        parity_shapes=({"M": 65, "C": 4, "D_ring": 64}, {"M": 128, "C": 8, "D_ring": 128}, {"M": 255, "C": 16, "D_ring": 144}),
        forbidden_ops=("torch.nn.functional.rms_norm",),
    ),
    KernelTaskSpec(
        task_id="l1_interleaved_rope_qk",
        tier="L1_elementwise",
        split="train",
        name="Fused Interleaved RoPE on Q and K",
        description="Apply interleaved 2D rotary embeddings `(cos, sin)` simultaneously to `q [B, T, Hq, D]` and `k [B, T, Hk, D]`.",
        reference_code="""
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
    y0 = x0 * c4 - x1 * s4
    y1 = x0 * s4 + x1 * c4
    return torch.stack((y0, y1), dim=-1).flatten(-2).to(x.dtype)

def reference_op(q, k, cos, sin):
    return _rot(q, cos, sin), _rot(k, cos, sin)
""",
        bench_shape={"B": 4, "T": 1024, "Hq": 24, "Hk": 4, "D": 128},
        parity_shapes=({"B": 2, "T": 63, "Hq": 8, "Hk": 2, "D": 64}, {"B": 2, "T": 128, "Hq": 12, "Hk": 4, "D": 128}),
        hints="Backward RoPE is simply rotating by `-sin` — exact transpose!",
    ),
    KernelTaskSpec(
        task_id="l1_gated_blend_tanh",
        tier="L1_elementwise",
        split="train",
        name="Fused Dual-Tanh Residual Gate Blend",
        description="Compute `out = (1 - tanh(fg)) * h + tanh(mg) * msg` in FP32 and cast back to BF16.",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    s = (shape["M"], shape["D"])
    return (
        torch.randn(s, device=device, dtype=dtype, generator=g),
        torch.randn(s, device=device, dtype=dtype, generator=g),
        torch.randn(s, device=device, dtype=dtype, generator=g),
        torch.randn(s, device=device, dtype=dtype, generator=g),
    )

def reference_op(h, msg, fg, mg):
    tf = torch.tanh(fg.float())
    tm = torch.tanh(mg.float())
    return ((1.0 - tf) * h.float() + tm * msg.float()).to(h.dtype)
""",
        bench_shape={"M": 4096, "D": 2304},
        parity_shapes=({"M": 127, "D": 512}, {"M": 512, "D": 1024}, {"M": 255, "D": 2304}),
    ),
    KernelTaskSpec(
        task_id="l1_geglu_scale",
        tier="L1_elementwise",
        split="train",
        name="Packed Approximate GeGLU + Residual Scale",
        description="Compute `out = GELU_tanh(g) * u * scale` from packed `[M, 2*D]` tensor.",
        reference_code="""
import math, torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["M"], 2 * shape["D"]), device=device, dtype=dtype, generator=g)
    s = torch.randn((shape["D"],), device=device, dtype=dtype, generator=g) * 0.2 + 1.0
    return (x, s)

def reference_op(x, s):
    g, u = x.chunk(2, dim=-1)
    gf, uf = g.float(), u.float()
    c = math.sqrt(2.0 / math.pi)
    gelu = 0.5 * gf * (1.0 + torch.tanh(c * (gf + 0.044715 * gf * gf * gf)))
    return (gelu * uf * s.float()).to(x.dtype)
""",
        bench_shape={"M": 8192, "D": 1536},
        parity_shapes=({"M": 63, "D": 256}, {"M": 257, "D": 768}),
        forbidden_ops=("torch.nn.functional.gelu",),
    ),
    KernelTaskSpec(
        task_id="l1_cautious_wd_update",
        tier="L1_elementwise",
        split="train",
        name="Fused Cautious Weight Decay Parameter Update",
        description="Return updated weights `w - lr * (u + wd * where(u * w > 0, w, 0))` in one pass.",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    w = torch.randn((shape["N"],), device=device, dtype=dtype, generator=g)
    u = torch.randn((shape["N"],), device=device, dtype=dtype, generator=g) * 0.1
    return (w, u)

def reference_op(w, u):
    wf, uf = w.float(), u.float()
    wd_term = torch.where(uf * wf > 0.0, 0.01 * wf, torch.zeros_like(wf))
    return (wf - 1e-3 * (uf + wd_term)).to(w.dtype)
""",
        bench_shape={"N": 16_777_216},
        parity_shapes=({"N": 4097}, {"N": 65536}, {"N": 131071}),
        require_backward=False,
    ),
    KernelTaskSpec(
        task_id="l1_rowwise_fp8_quant",
        tier="L1_elementwise",
        split="train",
        name="1-Pass Rowwise FP8 E4M3 Dynamic Quantize",
        description="Compute per-row scale `s = clamp(amax(|x|)/448, min=1e-12)` and quantized `q = clamp(x/s, -448, 448).to(float8_e4m3fn)`.",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["M"], shape["K"]), device=device, dtype=dtype, generator=g) * 3.0
    return (x,)

def reference_op(x):
    xf = x.float()
    s = (xf.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-12)
    q = (xf / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.float() * s, s
""",
        bench_shape={"M": 4096, "K": 2304},
        parity_shapes=({"M": 63, "K": 256}, {"M": 256, "K": 2304}),
        require_backward=False,
        atol=5e-2,
        rtol=5e-2,
        min_cos_sim=0.995,
    ),
    KernelTaskSpec(
        task_id="l1_layernorm_silu_val",
        tier="L1_elementwise",
        split="val",
        name="Fused LayerNorm + SiLU + Residual Gate (Val)",
        description="Compute `SiLU(LayerNorm(x, w, b)) * sigmoid(g)` in one Triton pass + exact backward.",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["M"], shape["D"]), device=device, dtype=dtype, generator=g)
    gate = torch.randn((shape["M"], shape["D"]), device=device, dtype=dtype, generator=g)
    w = torch.ones((shape["D"],), device=device, dtype=dtype)
    b = torch.zeros((shape["D"],), device=device, dtype=dtype)
    return (x, gate, w, b)

def reference_op(x, gate, w, b):
    xf = x.float()
    mu = xf.mean(dim=-1, keepdim=True)
    var = (xf - mu).square().mean(dim=-1, keepdim=True)
    y = (xf - mu) * torch.rsqrt(var + 1e-5) * w.float() + b.float()
    return (torch.nn.functional.silu(y) * torch.sigmoid(gate.float())).to(x.dtype)
""",
        bench_shape={"M": 4096, "D": 2304},
        parity_shapes=({"M": 95, "D": 512}, {"M": 256, "D": 1536}),
        forbidden_ops=("torch.nn.functional.layer_norm",),
    ),
    KernelTaskSpec(
        task_id="l1_qk_l2clip_norm_val",
        tier="L1_elementwise",
        split="val",
        name="Fused Headwise L2-Clip RMSNorm + Gain (Val)",
        description="Apply per-head RMSNorm with soft L2 norm clipping `max_norm=4.0` and learnable per-head gain.",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["B"], shape["T"], shape["H"], shape["D"]), device=device, dtype=dtype, generator=g) * 2.0
    gain = torch.ones((shape["H"], shape["D"]), device=device, dtype=dtype) + 0.1 * torch.randn((shape["H"], shape["D"]), device=device, dtype=dtype, generator=g)
    return (x, gain)

def reference_op(x, gain):
    xf = x.float()
    rms = torch.sqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-6)
    scale = torch.clamp(4.0 / rms, max=1.0)
    y = (xf * scale / rms.clamp_max(4.0)) * gain.float()[None, None, :, :]
    return y.to(x.dtype)
""",
        bench_shape={"B": 4, "T": 1024, "H": 24, "D": 128},
        parity_shapes=({"B": 2, "T": 65, "H": 8, "D": 64}, {"B": 2, "T": 128, "H": 12, "D": 128}),
    ),
    # =========================================================================
    # TIER L2: Reductions, Causal Convs, Quantizers & Scans (12 tasks)
    # =========================================================================
    KernelTaskSpec(
        task_id="l2_online_softmax_temp",
        tier="L2_fused_reduction",
        split="train",
        name="Online Temperature-Scaled Masked Softmax",
        description="Compute `softmax(x * inv_temp + mask, dim=-1)` over large `N` rows using online 1-pass or 2-pass Triton reduction.",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["M"], shape["N"]), device=device, dtype=dtype, generator=g) * 2.0
    mask = torch.where(torch.rand((shape["M"], shape["N"]), device=device, generator=g) > 0.15, 0.0, -1e9).to(torch.float32)
    return (x, mask)

def reference_op(x, mask):
    s = x.float() * 0.70710678 + mask
    return torch.softmax(s, dim=-1).to(x.dtype)
""",
        bench_shape={"M": 4096, "N": 4096},
        parity_shapes=({"M": 63, "N": 500}, {"M": 128, "N": 2048}, {"M": 65, "N": 4096}),
        forbidden_ops=("torch.softmax", "torch.nn.functional.softmax"),
    ),
    KernelTaskSpec(
        task_id="l2_softcap_lse_gather",
        tier="L2_fused_reduction",
        split="train",
        name="BF16-Direct Softcapped LogSumExp + Target Gather",
        description="Compute `(logsumexp(30*tanh(x/30)), 30*tanh(x_y/30))` directly from BF16 `[B, T, V]` logits without allocating FP32 `[B, T, V]`.",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["B"], shape["T"], shape["V"]), device=device, dtype=dtype, generator=g) * 8.0
    y = torch.randint(0, shape["V"], (shape["B"], shape["T"]), device=device, dtype=torch.long, generator=g)
    return (x, y)

def reference_op(x, y):
    u = 30.0 * torch.tanh(x.float() / 30.0)
    lse = torch.logsumexp(u, dim=-1)
    zy = u.gather(-1, y.unsqueeze(-1)).squeeze(-1)
    return lse, zy
""",
        bench_shape={"B": 2, "T": 512, "V": 32768},
        parity_shapes=({"B": 2, "T": 31, "V": 4099}, {"B": 2, "T": 64, "V": 16384}),
        forbidden_ops=("torch.logsumexp",),
    ),
    KernelTaskSpec(
        task_id="l2_short_conv_4tap",
        tier="L2_fused_reduction",
        split="train",
        name="Zero-Pad Causal 4-Tap Depthwise ShortConv + Residual",
        description="Compute `(sum_{k=0}^3 x[:, t-k, c] * w[c, 0, 3-k] + x[:, t, c]) / sqrt(5)` directly in `[B, T, C]` without F.pad or transpose.",
        reference_code="""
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
""",
        bench_shape={"B": 4, "T": 1024, "C": 2304},
        parity_shapes=({"B": 2, "T": 65, "C": 256}, {"B": 2, "T": 256, "C": 1152}),
        forbidden_ops=("torch.nn.functional.conv1d", "torch.conv1d"),
    ),
    KernelTaskSpec(
        task_id="l2_ce_zloss",
        tier="L2_fused_reduction",
        split="train",
        name="Fused Cross-Entropy + Router/Logit Z-Loss",
        description="Compute per-token `CE(logits, targets) + 1e-4 * logsumexp(logits)^2` in one Triton kernel (zero FP32 `[N, V]` buffer).",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["N"], shape["V"]), device=device, dtype=dtype, generator=g) * 3.0
    y = torch.randint(0, shape["V"], (shape["N"],), device=device, dtype=torch.long, generator=g)
    return (x, y)

def reference_op(x, y):
    xf = x.float()
    lse = torch.logsumexp(xf, dim=-1)
    zy = xf.gather(-1, y.unsqueeze(-1)).squeeze(-1)
    return (lse - zy + 1e-4 * lse * lse).mean()
""",
        bench_shape={"N": 2048, "V": 32768},
        parity_shapes=({"N": 63, "V": 2051}, {"N": 128, "V": 8192}),
        forbidden_ops=("torch.nn.functional.cross_entropy", "torch.logsumexp"),
    ),
    KernelTaskSpec(
        task_id="l2_attn_sink_gate",
        tier="L2_fused_reduction",
        split="train",
        name="Fused Attention Sink Gate (`out * sigmoid(lse - sink)`)",
        description="Apply closed-form sink gate `out = o_raw * sigmoid(lse - sink)` over `[B, H, T, D]` with exact backward for `(o_raw, lse, sink)`.",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    o = torch.randn((shape["B"], shape["H"], shape["T"], shape["D"]), device=device, dtype=dtype, generator=g)
    lse = torch.randn((shape["B"], shape["H"], shape["T"]), device=device, dtype=torch.float32, generator=g)
    sink = torch.randn((shape["B"], shape["H"], shape["T"]), device=device, dtype=dtype, generator=g)
    return (o, lse, sink)

def reference_op(o, lse, sink):
    gate = torch.sigmoid(lse.float() - sink.float()).unsqueeze(-1)
    return (o.float() * gate).to(o.dtype)
""",
        bench_shape={"B": 4, "H": 24, "T": 1024, "D": 128},
        parity_shapes=({"B": 2, "H": 8, "T": 63, "D": 64}, {"B": 2, "H": 16, "T": 128, "D": 128}),
    ),
    KernelTaskSpec(
        task_id="l2_factored_adam_row_col_g2",
        tier="L2_fused_reduction",
        split="train",
        name="Fused Factored AdamW Row & Col Second-Moment Reduction",
        description="Compute both `v_r = mean(g^2, dim=-1)` and `v_c = mean(g^2, dim=-2)` directly from BF16 `[B, M, N]` gradients.",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    grad = torch.randn((shape["B"], shape["M"], shape["N"]), device=device, dtype=dtype, generator=g) * 0.1
    return (grad,)

def reference_op(grad):
    g2 = grad.float().square()
    return g2.mean(dim=-1), g2.mean(dim=-2)
""",
        bench_shape={"B": 32, "M": 768, "N": 2304},
        parity_shapes=({"B": 4, "M": 127, "N": 256}, {"B": 8, "M": 384, "N": 768}),
        require_backward=False,
    ),
    KernelTaskSpec(
        task_id="l2_moe_sigmoid_topk_router",
        tier="L2_fused_reduction",
        split="train",
        name="Fused DeepSeek-V3 Sigmoid MoE Router + Bias Selection + Renorm",
        description="Compute `scores = sigmoid(logits)`, pick top-K indices via `scores + e_bias`, and return renormalized weights `(scores[idx]/sum)*scale`.",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    logits = torch.randn((shape["M"], shape["E"]), device=device, dtype=torch.float32, generator=g)
    ebias = torch.randn((shape["E"],), device=device, dtype=torch.float32, generator=g) * 0.05
    return (logits, ebias)

def reference_op(logits, ebias):
    scores = torch.sigmoid(logits)
    idx = torch.topk(scores + ebias, 8, dim=-1, sorted=True).indices
    w = scores.gather(1, idx)
    w = (w / (w.sum(dim=-1, keepdim=True) + 1e-20)) * 2.5
    return w
""",
        bench_shape={"M": 4096, "E": 32},
        parity_shapes=({"M": 63, "E": 32}, {"M": 512, "E": 32}),
        dtype="float32",
        require_backward=False,
        check_stress=False,
    ),
    KernelTaskSpec(
        task_id="l2_block_quant_1x16",
        tier="L2_fused_reduction",
        split="train",
        name="Microscaled 1x16 Block Dynamic Dequant/Quant Roundtrip",
        description="Compute per-16-element block absmax scale in FP8 E4M3 and symmetric 4-bit E2M1 dequantized output `[M, K]`.",
        reference_code="""
import torch

_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["M"], shape["K"]), device=device, dtype=dtype, generator=g) * 2.0
    return (x,)

def reference_op(x):
    M, K = x.shape
    xf = x.float().view(M, K // 16, 16)
    gs = (xf.abs().amax() / (6.0 * 448.0)).clamp_min(1e-12)
    bs = (xf.abs().amax(dim=-1, keepdim=True) / (6.0 * gs)).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
    eff = bs.float() * gs
    xn = torch.where(eff > 0, xf / eff.clamp_min(1e-30), torch.zeros_like(xf))
    lut = torch.tensor(_E2M1, device=x.device, dtype=torch.float32)
    ax = xn.abs().clamp(0.0, 6.0)
    idx = (ax.unsqueeze(-1) - lut).abs().argmin(dim=-1)
    q = torch.sign(xn) * lut[idx]
    return (q * eff).view(M, K).to(x.dtype)
""",
        bench_shape={"M": 4096, "K": 2304},
        parity_shapes=({"M": 64, "K": 256}, {"M": 256, "K": 1024}),
        require_backward=False,
        atol=5e-2,
        rtol=5e-2,
        min_cos_sim=0.995,
    ),
    KernelTaskSpec(
        task_id="l2_ema_causal_scan",
        tier="L2_fused_reduction",
        split="train",
        name="Gated Diagonal EMA Recurrence Scan (`h_t = a_t * h_{t-1} + b_t`)",
        description="Compute exact causal linear recurrence `h_t = sigmoid(g_t) * h_{t-1} + (1 - sigmoid(g_t)) * x_t` over `[B, T, D]`.",
        reference_code="""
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
""",
        bench_shape={"B": 16, "T": 128, "D": 1024},
        parity_shapes=({"B": 2, "T": 63, "D": 128}, {"B": 2, "T": 128, "D": 256}),
    ),
    KernelTaskSpec(
        task_id="l2_multi_query_bar",
        tier="L2_fused_reduction",
        split="train",
        name="Zero-Concat Multi-Query Block Attention Residual",
        description="Compute attention over `S` pre-normalized blocks + RMSNorm(partial) for `Q` queries without `torch.cat`.",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    B, T, S, D, Q = shape["B"], shape["T"], shape["S"], shape["D"], shape["Q"]
    nb = torch.randn((B, T, S, D), device=device, dtype=dtype, generator=g)
    p = torch.randn((B, T, D), device=device, dtype=dtype, generator=g)
    q = torch.randn((Q, D), device=device, dtype=dtype, generator=g) * 0.1
    return (nb, p, q)

def reference_op(nb, p, q):
    pf = p.float()
    pn = pf * torch.rsqrt(pf.square().mean(dim=-1, keepdim=True) + 1e-6)
    k = torch.cat([nb.float(), pn.unsqueeze(-2)], dim=-2)
    sc = torch.einsum("btsd,qd->btqs", k, q.float()) * (k.shape[-1] ** -0.5)
    w = torch.softmax(sc, dim=-1)
    return torch.einsum("btqs,btsd->btqd", w, k).to(nb.dtype)
""",
        bench_shape={"B": 4, "T": 1024, "S": 8, "D": 2304, "Q": 4},
        parity_shapes=({"B": 2, "T": 63, "S": 4, "D": 256, "Q": 3}, {"B": 2, "T": 128, "S": 6, "D": 512, "Q": 4}),
    ),
    KernelTaskSpec(
        task_id="l2_engram_dot_gate_val",
        tier="L2_fused_reduction",
        split="val",
        name="Fused Engram Context-Gated Injection (Val)",
        description="Compute `alpha = sigmoid((RMSNorm(h) · RMSNorm(k)) / sqrt(D))` and return `alpha * v` in one pass.",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    s = (shape["M"], shape["D"])
    return (
        torch.randn(s, device=device, dtype=dtype, generator=g),
        torch.randn(s, device=device, dtype=dtype, generator=g),
        torch.randn(s, device=device, dtype=dtype, generator=g),
    )

def reference_op(h, k, v):
    hf, kf, vf = h.float(), k.float(), v.float()
    hn = hf * torch.rsqrt(hf.square().mean(dim=-1, keepdim=True) + 1e-6)
    kn = kf * torch.rsqrt(kf.square().mean(dim=-1, keepdim=True) + 1e-6)
    dot = (hn * kn).sum(dim=-1, keepdim=True) * (h.shape[-1] ** -0.5)
    return (torch.sigmoid(dot) * vf).to(h.dtype)
""",
        bench_shape={"M": 4096, "D": 2304},
        parity_shapes=({"M": 95, "D": 256}, {"M": 256, "D": 1152}),
    ),
    KernelTaskSpec(
        task_id="l2_sigreg_char_fn_val",
        tier="L2_fused_reduction",
        split="val",
        name="Fused SIGReg Characteristic-Function Loss (Val)",
        description="Compute isotropic Gaussian characteristic-function loss over `[G, M, P]` projections in one reduction pass.",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    u = torch.randn((shape["G"], shape["M"], shape["P"]), device=device, dtype=torch.float32, generator=g)
    t = torch.linspace(0.0, 3.0, shape["K"], device=device, dtype=torch.float32)
    phi = torch.exp(-0.5 * t * t)
    w = torch.full((shape["K"],), 3.0 / max(1, shape["K"] - 1), device=device, dtype=torch.float32) * phi
    return (u, t, phi, w)

def reference_op(u, t, phi, w):
    xt = u.unsqueeze(-1) * t
    c_err = torch.cos(xt).mean(dim=1) - phi
    s_mean = torch.sin(xt).mean(dim=1)
    err = c_err * c_err + s_mean * s_mean
    return ((err @ w) * float(u.shape[1])).mean()
""",
        bench_shape={"G": 4, "M": 4096, "P": 64, "K": 17},
        parity_shapes=({"G": 2, "M": 127, "P": 32, "K": 17}, {"G": 2, "M": 512, "P": 64, "K": 17}),
        dtype="float32",
    ),
    # =========================================================================
    # TIER L3: Tiled Tensor-Core Matmul, Attention & MoE Kernels (10 tasks)
    # =========================================================================
    KernelTaskSpec(
        task_id="l3_symm_xxt_upper",
        tier="L3_sequence_moe_attn",
        split="train",
        name="Upper-Triangular Batched Symmetric Gram (`X @ X^T`)",
        description="Compute symmetric `A = X @ X^T` (`[B, M, K] -> [B, M, M]`) computing only upper-triangular tiles + mirroring.",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["B"], shape["M"], shape["K"]), device=device, dtype=dtype, generator=g) * 0.05
    return (x,)

def reference_op(x):
    return torch.bmm(x, x.transpose(1, 2))
""",
        bench_shape={"B": 64, "M": 256, "K": 2304},
        parity_shapes=({"B": 4, "M": 128, "K": 256}, {"B": 8, "M": 256, "K": 512}),
        forbidden_ops=("torch.bmm", "torch.matmul", "torch.mm"),
        require_backward=False,
    ),
    KernelTaskSpec(
        task_id="l3_symm_poly_gram",
        tier="L3_sequence_moe_attn",
        split="train",
        name="Fused Symmetric Polynomial Gram (`beta*A + alpha*(A@A^T)`)",
        description="Compute `B = -2.9089 * A + 0.5518 * (A @ A^T)` on symmetric `[B, M, M]` using upper-triangular tiles only.",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["B"], shape["M"], shape["M"]), device=device, dtype=dtype, generator=g) * 0.04
    a = 0.5 * (x + x.transpose(1, 2))
    return (a,)

def reference_op(a):
    return torch.baddbmm(a, a, a, beta=-2.9089, alpha=0.5518)
""",
        bench_shape={"B": 64, "M": 384},
        parity_shapes=({"B": 4, "M": 128}, {"B": 8, "M": 384}),
        forbidden_ops=("torch.bmm", "torch.baddbmm", "torch.matmul"),
        require_backward=False,
    ),
    KernelTaskSpec(
        task_id="l3_flash_gqa_causal",
        tier="L3_sequence_moe_attn",
        split="train",
        name="Tiled Causal FlashAttention with GQA",
        description="Compute exact causal GQA scaled dot-product attention (`Q:[B,Hq,T,D], K/V:[B,Hk,T,D]`) in SRAM with O(T) memory.",
        reference_code="""
import torch
import torch.nn.functional as F

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    B, T, Hq, Hk, D = shape["B"], shape["T"], shape["Hq"], shape["Hk"], shape["D"]
    q = torch.randn((B, Hq, T, D), device=device, dtype=dtype, generator=g) * 0.3
    k = torch.randn((B, Hk, T, D), device=device, dtype=dtype, generator=g) * 0.3
    v = torch.randn((B, Hk, T, D), device=device, dtype=dtype, generator=g) * 0.3
    return (q, k, v)

def reference_op(q, k, v):
    gqa = q.shape[1] // k.shape[1]
    kr = k.repeat_interleave(gqa, dim=1)
    vr = v.repeat_interleave(gqa, dim=1)
    return F.scaled_dot_product_attention(q, kr, vr, is_causal=True)
""",
        bench_shape={"B": 4, "T": 1024, "Hq": 24, "Hk": 4, "D": 128},
        parity_shapes=({"B": 2, "T": 128, "Hq": 8, "Hk": 2, "D": 64}, {"B": 2, "T": 256, "Hq": 12, "Hk": 4, "D": 128}),
        forbidden_ops=("torch.nn.functional.scaled_dot_product_attention",),
    ),
    KernelTaskSpec(
        task_id="l3_moe_topk_unpermute",
        tier="L3_sequence_moe_attn",
        split="train",
        name="Zero-Atomic MoE Top-K Token Unpermute + Weighted Sum",
        description="Gather `K` sorted expert outputs per token via `inv_perm [M, K]` and compute weighted sum `sum_k w[m,k] * y[inv_perm[m,k]]`.",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    M, K, D = shape["M"], shape["K"], shape["D"]
    y = torch.randn((M * K, D), device=device, dtype=dtype, generator=g)
    perm = torch.randperm(M * K, device=device, generator=g)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(M * K, device=device)
    w = torch.softmax(torch.randn((M, K), device=device, dtype=torch.float32, generator=g), dim=-1)
    return (y, inv_perm.view(M, K), w)

def reference_op(y, inv_perm, w):
    gathered = y[inv_perm].float()
    return (gathered * w.unsqueeze(-1)).sum(dim=1).to(y.dtype)
""",
        bench_shape={"M": 4096, "K": 8, "D": 2304},
        parity_shapes=({"M": 65, "K": 4, "D": 256}, {"M": 256, "K": 8, "D": 1152}),
        hints="1 CTA per token-block loops over K=8 in registers -> zero atomics in fwd & zero scatter copy in bwd!",
    ),
    KernelTaskSpec(
        task_id="l3_grouped_gemm_moe",
        tier="L3_sequence_moe_attn",
        split="train",
        name="Persistent MoE Grouped GEMM (`X[s:e] @ W[e]`)",
        description="Compute grouped GEMM across `E` experts given sorted `X [M, K]`, `W [E, K, N]`, and cumulative `offs [E]` with zero host sync.",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    E, M, K, N = shape["E"], shape["M"], shape["K"], shape["N"]
    x = torch.randn((M, K), device=device, dtype=dtype, generator=g) * 0.2
    w = torch.randn((E, K, N), device=device, dtype=dtype, generator=g) * 0.1
    ids = torch.sort(torch.randint(0, E, (M,), device=device, generator=g)).values
    offs = torch.cumsum(torch.histc(ids.float(), bins=E, min=0, max=E - 1), dim=0).to(torch.int32)
    return (x, w, offs)

def reference_op(x, w, offs):
    out = torch.empty((x.shape[0], w.shape[2]), device=x.device, dtype=x.dtype)
    prev = 0
    for e in range(w.shape[0]):
        end = int(offs[e].item())
        if end > prev:
            out[prev:end] = x[prev:end] @ w[e]
        prev = end
    return out
""",
        bench_shape={"E": 32, "M": 16384, "K": 2304, "N": 768},
        parity_shapes=({"E": 4, "M": 256, "K": 128, "N": 128}, {"E": 8, "M": 512, "K": 256, "N": 256}),
        forbidden_ops=("torch._grouped_mm",),
        atol=4e-2,
        rtol=4e-2,
    ),
    KernelTaskSpec(
        task_id="l3_linear_rmsnorm_epilogue",
        tier="L3_sequence_moe_attn",
        split="train",
        name="Fused Tiled Linear + Residual Add + Scale Epilogue",
        description="Compute `y = (x @ w.T + residual) * scale` in one tiled Triton matmul kernel without materializing `x @ w.T`.",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["M"], shape["K"]), device=device, dtype=dtype, generator=g) * 0.2
    w = torch.randn((shape["N"], shape["K"]), device=device, dtype=dtype, generator=g) * 0.1
    r = torch.randn((shape["M"], shape["N"]), device=device, dtype=dtype, generator=g) * 0.2
    s = torch.randn((shape["N"],), device=device, dtype=dtype, generator=g) * 0.1 + 1.0
    return (x, w, r, s)

def reference_op(x, w, r, s):
    return ((x @ w.T).float() + r.float()) * s.float()
""",
        bench_shape={"M": 4096, "K": 2304, "N": 2304},
        parity_shapes=({"M": 128, "K": 256, "N": 256}, {"M": 256, "K": 512, "N": 384}),
        forbidden_ops=("torch.nn.functional.linear", "torch.matmul", "torch.mm"),
        require_backward=False,
        atol=4e-2,
        rtol=4e-2,
    ),
    KernelTaskSpec(
        task_id="l3_cut_linear_ce",
        tier="L3_sequence_moe_attn",
        split="train",
        name="Memory-Efficient Chunked Linear + Cross-Entropy (Zero `[N, V]` HBM)",
        description="Compute exact `cross_entropy(x @ w.T, y)` in SRAM without ever materializing `[N, V]` logits in HBM.",
        reference_code="""
import torch
import torch.nn.functional as F

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((shape["N"], shape["D"]), device=device, dtype=dtype, generator=g) * 0.3
    w = torch.randn((shape["V"], shape["D"]), device=device, dtype=dtype, generator=g) * 0.1
    y = torch.randint(0, shape["V"], (shape["N"],), device=device, dtype=torch.long, generator=g)
    return (x, w, y)

def reference_op(x, w, y):
    return F.cross_entropy(F.linear(x.float(), w.float()), y)
""",
        bench_shape={"N": 2048, "D": 512, "V": 16384},
        parity_shapes=({"N": 64, "D": 128, "V": 512}, {"N": 128, "D": 256, "V": 1024}),
        forbidden_ops=("torch.nn.functional.cross_entropy", "torch.nn.functional.linear"),
        atol=3e-2,
        rtol=3e-2,
    ),
    KernelTaskSpec(
        task_id="l3_swiglu_bwd_recompute",
        tier="L3_sequence_moe_attn",
        split="train",
        name="1-Pass Softcapped SwiGLU Backward + Activation Recompute",
        description="Given packed `gu [M, 2*D]` and `d_act [M, D]`, emit both recomputed `act [M, D]` and `d_gu [M, 2*D]` in one pass.",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    gu = torch.randn((shape["M"], 2 * shape["D"]), device=device, dtype=dtype, generator=g) * 2.0
    da = torch.randn((shape["M"], shape["D"]), device=device, dtype=dtype, generator=g) * 0.1
    return (gu, da)

def reference_op(gu, da):
    gv = gu.detach().float().requires_grad_(True)
    g, u = gv.chunk(2, dim=-1)
    act = (4.0 * torch.tanh(g / 4.0)) * torch.sigmoid(g) * (25.0 * torch.tanh(u / 25.0))
    dgu = torch.autograd.grad((act * da.float()).sum(), gv)[0]
    return act.detach().to(gu.dtype), dgu.to(gu.dtype)
""",
        bench_shape={"M": 32768, "D": 384},
        parity_shapes=({"M": 127, "D": 128}, {"M": 512, "D": 384}),
        require_backward=False,
    ),
    KernelTaskSpec(
        task_id="l3_flash_rpb_causal_val",
        tier="L3_sequence_moe_attn",
        split="val",
        name="Causal FlashAttention + Rank-16 Relative Position Bias (Val)",
        description="Compute causal GQA FlashAttention with additive rank-16 Toeplitz relative position bias `rs @ proj`.",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    B, T, Hq, Hk, D = shape["B"], shape["T"], shape["Hq"], shape["Hk"], shape["D"]
    q = torch.randn((B, Hq, T, D), device=device, dtype=dtype, generator=g) * 0.25
    k = torch.randn((B, Hk, T, D), device=device, dtype=dtype, generator=g) * 0.25
    v = torch.randn((B, Hk, T, D), device=device, dtype=dtype, generator=g) * 0.25
    rs = torch.randn((B, Hq, T, 16), device=device, dtype=dtype, generator=g) * 0.1
    proj = torch.randn((16, T), device=device, dtype=dtype, generator=g) * 0.1
    return (q, k, v, rs, proj)

def reference_op(q, k, v, rs, proj):
    B, Hq, T, D = q.shape
    gqa = Hq // k.shape[1]
    kr = k.repeat_interleave(gqa, dim=1).float()
    vr = v.repeat_interleave(gqa, dim=1).float()
    rel = torch.matmul(rs.float(), proj.float())
    pos = torch.arange(T, device=q.device)
    dist = (pos[:, None] - pos[None, :]).clamp(0, T - 1)
    causal = pos[:, None] >= pos[None, :]
    sc = torch.matmul(q.float(), kr.transpose(-2, -1)) * (D ** -0.5) + rel[:, :, pos[:, None], dist]
    sc = sc.masked_fill(~causal[None, None], -float("inf"))
    return torch.matmul(torch.softmax(sc, dim=-1), vr).to(q.dtype)
""",
        bench_shape={"B": 4, "T": 1024, "Hq": 24, "Hk": 4, "D": 128},
        parity_shapes=({"B": 2, "T": 128, "Hq": 8, "Hk": 2, "D": 64}, {"B": 2, "T": 256, "Hq": 12, "Hk": 4, "D": 128}),
        forbidden_ops=("torch.nn.functional.scaled_dot_product_attention",),
    ),
    KernelTaskSpec(
        task_id="l3_grouped_gather_gemm_val",
        tier="L3_sequence_moe_attn",
        split="val",
        name="Fused Top-K Gather Grouped GEMM (Val)",
        description="Compute `out[s:e] = x_unique[gather_idx[s:e]] @ w[e]` without materializing `[M_s, K]` gathered input in HBM.",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    E, T, Ktop, D, N = shape["E"], shape["T"], shape["Ktop"], shape["D"], shape["N"]
    x_u = torch.randn((T, D), device=device, dtype=dtype, generator=g) * 0.2
    w = torch.randn((E, D, N), device=device, dtype=dtype, generator=g) * 0.1
    e_ids = torch.randint(0, E, (T, Ktop), device=device, generator=g)
    e_sorted, perm = torch.sort(e_ids.reshape(-1))
    gidx = perm // Ktop
    offs = torch.cumsum(torch.histc(e_sorted.float(), bins=E, min=0, max=E - 1), dim=0).to(torch.int32)
    return (x_u, gidx, w, offs)

def reference_op(x_u, gidx, w, offs):
    x_g = x_u[gidx]
    out = torch.empty((gidx.shape[0], w.shape[2]), device=x_u.device, dtype=x_u.dtype)
    prev = 0
    for e in range(w.shape[0]):
        end = int(offs[e].item())
        if end > prev:
            out[prev:end] = x_g[prev:end] @ w[e]
        prev = end
    return out
""",
        bench_shape={"E": 32, "T": 4096, "Ktop": 8, "D": 2304, "N": 768},
        parity_shapes=({"E": 4, "T": 64, "Ktop": 4, "D": 128, "N": 128}, {"E": 8, "T": 128, "Ktop": 4, "D": 256, "N": 256}),
        forbidden_ops=("torch._grouped_mm",),
        atol=4e-2,
        rtol=4e-2,
    ),
    # =========================================================================
    # TIER L4 SEALED: 8 Real Unoptimized/High-ROI `model1-recipe` Bottlenecks!
    # NEVER included in Midtrain or SFT — true Anti-Goodhart graduation suite!
    # =========================================================================
    KernelTaskSpec(
        task_id="sealed_dyn_short_conv_4tap",
        tier="L4_model1_sealed",
        split="sealed_model1",
        name="[Sealed model1] Dynamic Per-Head 4-Tap Causal ShortConv",
        description="Replace eager `_fast_dyn_short_conv_4tap` from `fast_inkling2.py` with a zero-pad Triton fwd+bwd kernel directly over `[B, T, H*Dh]`.",
        reference_code="""
import torch
import torch.nn.functional as F

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    B, T, H, Dh = shape["B"], shape["T"], shape["H"], shape["Dh"]
    x = torch.randn((B, T, H * Dh), device=device, dtype=dtype, generator=g)
    dw = torch.randn((B, T, H, 4), device=device, dtype=dtype, generator=g) * 0.2
    sw = torch.randn((4, H * Dh), device=device, dtype=dtype, generator=g) * 0.2
    return (x, dw, sw)

def reference_op(x, dw, sw):
    B, T, C = x.shape
    H = dw.shape[2]
    Dh = C // H
    dwf = dw.float().unsqueeze(-2)
    swf = sw.float().T.view(1, 1, H, Dh, 4)
    hs = x.float().view(B, T, H, Dh)
    xp = F.pad(hs, (0, 0, 0, 0, 3, 0))
    y = (
        xp[:, 3:] * (swf[..., 0] + dwf[..., 0])
        + xp[:, 2:-1] * (swf[..., 1] + dwf[..., 1])
        + xp[:, 1:-2] * (swf[..., 2] + dwf[..., 2])
        + xp[:, :-3] * (swf[..., 3] + dwf[..., 3])
    )
    return ((y + hs) * (9.0 ** -0.5)).reshape(B, T, C).to(x.dtype)
""",
        bench_shape={"B": 4, "T": 1024, "H": 4, "Dh": 128},
        parity_shapes=({"B": 2, "T": 65, "H": 4, "Dh": 64}, {"B": 2, "T": 256, "H": 4, "Dh": 128}),
        hints="Keep all 4 taps in registers along T; saves 5D `[B,T,H,Dh,4]` FP32 allocation + backward copies!",
    ),
    KernelTaskSpec(
        task_id="sealed_message_gate_fused",
        tier="L4_model1_sealed",
        split="sealed_model1",
        name="[Sealed model1] Fused Rank-64 Inkling2LoopMessageGate",
        description="Fuse `m_norm = RMSNorm(msg); gh = h_norm@W_dh^T + m_norm@W_dm^T; fg = tanh(gh@W_fg^T); mg = tanh(gh@W_mg^T); (1-fg)*h + mg*msg`.",
        reference_code="""
import torch
import torch.nn.functional as F

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    M, D, R = shape["M"], shape["D"], shape["R"]
    h = torch.randn((M, D), device=device, dtype=dtype, generator=g)
    h_norm = torch.randn((M, D), device=device, dtype=dtype, generator=g)
    msg = torch.randn((M, D), device=device, dtype=dtype, generator=g)
    w_down = torch.randn((R, 2 * D), device=device, dtype=dtype, generator=g) * 0.05
    w_fg = torch.randn((D, R), device=device, dtype=dtype, generator=g) * 0.05
    w_mg = torch.randn((D, R), device=device, dtype=dtype, generator=g) * 0.05
    return (h, h_norm, msg, w_down, w_fg, w_mg)

def reference_op(h, h_norm, msg, w_down, w_fg, w_mg):
    D = h.shape[-1]
    mf = msg.float()
    m_norm = (mf * torch.rsqrt(mf.square().mean(dim=-1, keepdim=True) + 1e-6)).to(h.dtype)
    gh = (F.linear(h_norm, w_down[:, :D]) + F.linear(m_norm, w_down[:, D:])).float()
    fg = torch.tanh(F.linear(gh, w_fg.float()))
    mg = torch.tanh(F.linear(gh, w_mg.float()))
    return ((1.0 - fg) * h.float() + mg * mf).to(h.dtype)
""",
        bench_shape={"M": 4096, "D": 2304, "R": 64},
        parity_shapes=({"M": 128, "D": 512, "R": 64}, {"M": 256, "D": 1024, "R": 64}),
        atol=3e-2,
        rtol=3e-2,
    ),
    KernelTaskSpec(
        task_id="sealed_copy_pointer_fusion",
        tier="L4_model1_sealed",
        split="sealed_model1",
        name="[Sealed model1] Unified Vocab + D1 Copy-Pointer Loss Fusion",
        description="Compute exact Copy-Pointer NLL and copy mass from `(logz_v, z_y, p_c, valid_match, has_match)` in one Triton pass (no `[B,T,T]` intermediates).",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    B, T, S = shape["B"], shape["T"], shape["S"]
    logz_v = torch.randn((B, T), device=device, dtype=torch.float32, generator=g) + 10.0
    z_y = logz_v - torch.rand((B, T), device=device, dtype=torch.float32, generator=g) * 4.0
    p_c = torch.randn((B, T, S), device=device, dtype=torch.float32, generator=g) - 4.0
    vm = torch.rand((B, T, S), device=device, generator=g) < 0.05
    hm = vm.any(dim=-1)
    return (logz_v, z_y, p_c, vm, hm)

def reference_op(logz_v, z_y, p_c, valid_match, has_match):
    p_anch = p_c + logz_v.detach().unsqueeze(-1)
    logz_c = torch.logsumexp(p_anch, dim=-1)
    logz_tot = torch.logaddexp(logz_v, logz_c)
    cm = torch.sigmoid(logz_c - logz_v)
    s_match = torch.logsumexp(p_anch.masked_fill(~valid_match, -1e9), dim=-1)
    num = torch.where(has_match, torch.logaddexp(z_y, s_match), z_y)
    return logz_tot - num, cm
""",
        bench_shape={"B": 4, "T": 512, "S": 1023},
        parity_shapes=({"B": 2, "T": 63, "S": 127}, {"B": 2, "T": 128, "S": 511}),
        dtype="float32",
        forbidden_ops=("torch.logsumexp",),
    ),
    KernelTaskSpec(
        task_id="sealed_gqa_dkdv_reduce",
        tier="L4_model1_sealed",
        split="sealed_model1",
        name="[Sealed model1] Fused GQA Head-Group Reduction (`dk_h, dv_h -> dk, dv`)",
        description="Fuse the two eager GQA FP32 head-group reductions in `flash_rpb_sink` backward into one coalesced Triton kernel.",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    B, Hkv, G, T, D = shape["B"], shape["Hkv"], shape["G"], shape["T"], shape["D"]
    dk_h = torch.randn((B, Hkv * G, T, D), device=device, dtype=dtype, generator=g)
    dv_h = torch.randn((B, Hkv * G, T, D), device=device, dtype=dtype, generator=g)
    return (dk_h, dv_h)

def reference_op(dk_h, dv_h):
    B, H, T, D = dk_h.shape
    Hkv = 4
    G = H // Hkv
    dk = dk_h.view(B, Hkv, G, T, D).sum(dim=2, dtype=torch.float32).to(dk_h.dtype)
    dv = dv_h.view(B, Hkv, G, T, D).sum(dim=2, dtype=torch.float32).to(dv_h.dtype)
    return dk, dv
""",
        bench_shape={"B": 4, "Hkv": 4, "G": 6, "T": 1024, "D": 128},
        parity_shapes=({"B": 2, "Hkv": 4, "G": 3, "T": 65, "D": 64}, {"B": 2, "Hkv": 4, "G": 6, "T": 256, "D": 128}),
        require_backward=False,
    ),
    KernelTaskSpec(
        task_id="sealed_normuon_fused_row_apply",
        tier="L4_model1_sealed",
        split="sealed_model1",
        name="[Sealed model1] Single-Pass NorMuon Row-EMA + RMS-Match + CautiousWD",
        description="Compute NorMuon per-row EMA update, slice RMS matching (`target=0.2`), and CautiousWD weight update in minimum HBM passes.",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    B, M, N = shape["B"], shape["M"], shape["N"]
    p = torch.randn((B, M, N), device=device, dtype=dtype, generator=g) * 0.05
    o = torch.randn((B, M, N), device=device, dtype=dtype, generator=g) * 0.2
    vr = torch.rand((B, M), device=device, dtype=torch.float32, generator=g) * 0.05 + 1e-4
    return (p, o, vr)

def reference_op(p, o, vr):
    of = o.float()
    vr_new = vr * 0.95 + 0.05 * of.square().mean(dim=-1)
    v_hat = (vr_new / (1.0 - 0.95 ** 10)).clamp_min(1e-12)
    o_nor = of * torch.rsqrt(v_hat).unsqueeze(-1)
    rms = o_nor.square().mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-8)
    upd = o_nor * (0.20 / rms)
    wf = p.float()
    w_new = wf - 1e-4 * (upd + torch.where(upd * wf > 0.0, 0.01 * wf, torch.zeros_like(wf)))
    return w_new.to(p.dtype), vr_new
""",
        bench_shape={"B": 32, "M": 384, "N": 2304},
        parity_shapes=({"B": 4, "M": 128, "N": 256}, {"B": 8, "M": 384, "N": 768}),
        require_backward=False,
    ),
    KernelTaskSpec(
        task_id="sealed_rpb_rank16_toeplitz_bwd",
        tier="L4_model1_sealed",
        split="sealed_model1",
        name="[Sealed model1] Lower-Triangle Rank-16 RPB Backward (`d_rs` + `d_pf`)",
        description="Compute lower-triangle-masked `d_rs = drf_tri @ pf^T` and `d_pf = sum_{b,h} rs^T @ drf_tri` in Triton without zeroing upper triangle in HBM.",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    BH, T, R = shape["BH"], shape["T"], shape["R"]
    rs = torch.randn((BH, T, R), device=device, dtype=dtype, generator=g) * 0.2
    pf = torch.randn((R, T), device=device, dtype=dtype, generator=g) * 0.2
    drf = torch.randn((BH, T, T), device=device, dtype=dtype, generator=g) * 0.05
    return (rs, pf, drf)

def reference_op(rs, pf, drf):
    T = drf.shape[-1]
    q = torch.arange(T, device=drf.device)[:, None]
    c = torch.arange(T, device=drf.device)[None, :]
    m = (c >= (T - 1 - q)).unsqueeze(0)
    drf_m = torch.where(m, drf.float(), torch.zeros_like(drf, dtype=torch.float32))
    d_rs = torch.matmul(drf_m, pf.float().T).to(rs.dtype)
    d_pf = torch.einsum("btr,btc->rc", rs.float(), drf_m).to(pf.dtype)
    return d_rs, d_pf
""",
        bench_shape={"BH": 96, "T": 1024, "R": 16},
        parity_shapes=({"BH": 8, "T": 128, "R": 16}, {"BH": 16, "T": 256, "R": 16}),
        require_backward=False,
        atol=3e-2,
        rtol=3e-2,
    ),
    KernelTaskSpec(
        task_id="sealed_ekv_stage_norm_add",
        tier="L4_model1_sealed",
        split="sealed_model1",
        name="[Sealed model1] Fused Engram-KV Scaled Add + Headwise RMSNorm",
        description="Fuse `k_h = k_ctx + ekv * (1 + scale)` + per-head RMSNorm `[B, T, Hkv, D] -> [B, Hkv, T, D]` in one pass.",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    B, T, Hkv, D = shape["B"], shape["T"], shape["Hkv"], shape["D"]
    k_ctx = torch.randn((B, T, Hkv, D), device=device, dtype=dtype, generator=g)
    ekv = torch.randn((B, T, Hkv, D), device=device, dtype=dtype, generator=g) * 0.2
    scale = torch.randn((Hkv,), device=device, dtype=dtype, generator=g) * 0.1
    w = torch.ones((Hkv, D), device=device, dtype=dtype)
    return (k_ctx, ekv, scale, w)

def reference_op(k_ctx, ekv, scale, w):
    x = k_ctx.float() + ekv.float() * (1.0 + scale.float()).view(1, 1, -1, 1)
    inv = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)
    return (x * inv * w.float()[None, None, :, :]).to(k_ctx.dtype)
""",
        bench_shape={"B": 4, "T": 1024, "Hkv": 4, "D": 128},
        parity_shapes=({"B": 2, "T": 65, "Hkv": 4, "D": 64}, {"B": 2, "T": 256, "Hkv": 4, "D": 128}),
        forbidden_ops=("torch.nn.functional.rms_norm",),
    ),
    KernelTaskSpec(
        task_id="sealed_sliding_rpb_sink_attn",
        tier="L4_model1_sealed",
        split="sealed_model1",
        name="[Sealed model1] Sliding-Window (W=512) Causal GQA Flash-RPB-Sink",
        description="Windowed (`0 <= q - k < 512`) Causal GQA Attention + Rank-16 RPB + Sink Gate skipping out-of-window K/V tiles!",
        reference_code="""
import torch

def make_inputs(shape, device, dtype, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    B, T, Hq, Hk, D = shape["B"], shape["T"], shape["Hq"], shape["Hk"], shape["D"]
    q = torch.randn((B, Hq, T, D), device=device, dtype=dtype, generator=g) * 0.25
    k = torch.randn((B, Hk, T, D), device=device, dtype=dtype, generator=g) * 0.25
    v = torch.randn((B, Hk, T, D), device=device, dtype=dtype, generator=g) * 0.25
    rs = torch.randn((B, Hq, T, 16), device=device, dtype=dtype, generator=g) * 0.1
    proj = torch.randn((16, 512), device=device, dtype=dtype, generator=g) * 0.1
    sinks = torch.randn((B, Hq, T), device=device, dtype=dtype, generator=g) * 0.2
    return (q, k, v, rs, proj, sinks)

def reference_op(q, k, v, rs, proj, sinks):
    B, Hq, T, D = q.shape
    W = 512
    gqa = Hq // k.shape[1]
    kr = k.repeat_interleave(gqa, dim=1).float()
    vr = v.repeat_interleave(gqa, dim=1).float()
    rel = torch.matmul(rs.float(), proj.float())
    pos = torch.arange(T, device=q.device)
    diff = pos[:, None] - pos[None, :]
    valid = (diff >= 0) & (diff < W)
    dist = diff.clamp(0, W - 1)
    sc = torch.matmul(q.float(), kr.transpose(-2, -1)) * (D ** -0.5) + rel[:, :, pos[:, None], dist]
    sc = sc.masked_fill(~valid[None, None], -float("inf"))
    lse = torch.logsumexp(sc, dim=-1)
    out_raw = torch.matmul(torch.softmax(sc, dim=-1), vr)
    gate = torch.sigmoid(lse - sinks.float()).unsqueeze(-1)
    return (out_raw * gate).to(q.dtype)
""",
        bench_shape={"B": 4, "T": 1024, "Hq": 24, "Hk": 4, "D": 128},
        parity_shapes=({"B": 2, "T": 128, "Hq": 8, "Hk": 2, "D": 64}, {"B": 2, "T": 640, "Hq": 12, "Hk": 4, "D": 128}),
        forbidden_ops=("torch.nn.functional.scaled_dot_product_attention",),
        hints="For sliding window W=512, loop K/V tiles strictly over `[max(0, m_start - W), m_start + BM)` — 2x fewer FLOPs & HBM reads!",
    ),
)

_TASK_BY_ID: dict[str, KernelTaskSpec] = {t.task_id: t for t in KERNEL_TASK_BANK}


def list_kernel_tasks(
    *,
    split: str | None = None,
    tier: str | None = None,
) -> tuple[KernelTaskSpec, ...]:
    """Return tasks filtered by optional `split` (`train|val|sealed_model1`) and/or `tier`."""
    return tuple(
        t
        for t in KERNEL_TASK_BANK
        if (split is None or t.split == split) and (tier is None or t.tier == tier)
    )


def get_kernel_task(task_id: str) -> KernelTaskSpec:
    """Lookup one `KernelTaskSpec` by exact `task_id`."""
    if task_id not in _TASK_BY_ID:
        raise KeyError(f"Unknown KernelGym task_id={task_id!r}; available={len(_TASK_BY_ID)} tasks")
    return _TASK_BY_ID[task_id]
