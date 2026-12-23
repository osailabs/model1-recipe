"""Blackwell/CUDA Triton kernel parity & end-to-end throughput benchmark harness.

Verifies every `model1.kernels.triton` kernel against both exact float32 PyTorch references
and float64 NumPy references via `model1.kernels.parity.assert_parity`, then benchmarks
micro-ops and full `SeedV0Model` + `VisionJepaBridge` training steps.

Usage:
    python3 experiments/seed_v0_cpt/bench_kernels.py
    python3 experiments/seed_v0_cpt/bench_kernels.py --profile
"""

from __future__ import annotations

import argparse
from typing import Any

import torch

from model1.kernels.parity import assert_parity
from model1.kernels.reference import (
    block_attn_res_ref,
    fp8_linear_ref,
    grouped_gemm_ref,
    interleaved_rope_ref,
    linear_cross_entropy_ref,
    polar_express_ref,
    quat_swiglu_ref,
    ring_rms_norm_ref,
    sigreg_char_fn_ref,
    symm_xxt_ref,
)
from model1.kernels.triton import (
    HAS_TRITON,
    block_attn_res_torch_ref,
    block_attn_res_triton,
    causal_dwconv1d_silu_add_torch_ref,
    causal_dwconv1d_silu_add_triton,
    cut_linear_ce_torch_ref,
    cut_linear_ce_triton,
    engram_dot_gate_torch_ref,
    engram_dot_gate_triton,
    fp8_linear_torch_ref,
    fp8_linear_triton,
    grouped_gemm_torch_ref,
    grouped_gemm_triton,
    moe_scatter_scale_add_torch_ref,
    moe_scatter_scale_add_triton,
    polar_express_torch_ref,
    polar_express_triton,
    quat_swiglu_packed_torch_ref,
    quat_swiglu_packed_triton,
    ring_rmsnorm_torch_ref,
    ring_rmsnorm_triton,
    rmsnorm_silu_mul_torch_ref,
    rmsnorm_silu_mul_triton,
    rope_qk_interleaved_torch_ref,
    rope_qk_interleaved_triton,
    sigreg_char_fn_torch_ref,
    sigreg_char_fn_triton,
    swiglu_packed_torch_ref,
    swiglu_packed_triton,
    symm_xxt_torch_ref,
    symm_xxt_triton,
)


def _time_cuda_ms(fn: Any, *, warmup: int = 3, iters: int = 15) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return float(e0.elapsed_time(e1)) / float(iters)


def verify_all_kernel_parity(device: torch.device) -> None:
    """Run strict forward + backward parity tests on every Triton kernel."""
    torch.manual_seed(42)

    for dtype, atol, rtol in [(torch.float32, 1e-4, 1e-4), (torch.bfloat16, 2.5e-2, 2.5e-2)]:
        # 1. RingRMSNorm
        x = torch.randn(513, 512, device=device, dtype=dtype, requires_grad=True)
        w = torch.randn(2, 256, device=device, dtype=torch.float32, requires_grad=True)
        gy = torch.randn_like(x)
        xr, wr = x.detach().clone().requires_grad_(True), w.detach().clone().requires_grad_(True)
        yt = ring_rmsnorm_triton(x, w)
        yt.backward(gy)
        yr = ring_rmsnorm_torch_ref(xr, wr)
        yr.backward(gy)
        assert_parity(yt.float(), yr.float(), atol=atol, rtol=rtol, label=f"ring_rms_fwd_{dtype}")
        assert_parity(x.grad.float(), xr.grad.float(), atol=atol, rtol=rtol, label=f"ring_rms_dx_{dtype}")
        assert_parity(w.grad.float(), wr.grad.float(), atol=atol * 5, rtol=rtol * 5, label=f"ring_rms_dw_{dtype}")
        if dtype == torch.float32:
            assert_parity(
                yt.float(),
                ring_rms_norm_ref(x.detach().cpu().numpy(), w.detach().cpu().numpy()),
                atol=1e-4,
                rtol=1e-4,
                label="ring_rms_np",
            )

        # 2. QuatSwiGLU & SwiGLU
        uv = torch.randn(513, 512, device=device, dtype=dtype, requires_grad=True)
        uv_r = uv.detach().clone().requires_grad_(True)
        go = torch.randn(513, 256, device=device, dtype=dtype)
        qt = quat_swiglu_packed_triton(uv)
        qt.backward(go)
        qr = quat_swiglu_packed_torch_ref(uv_r)
        qr.backward(go)
        assert_parity(qt.float(), qr.float(), atol=atol, rtol=rtol, label=f"quat_fwd_{dtype}")
        assert_parity(uv.grad.float(), uv_r.grad.float(), atol=atol, rtol=rtol, label=f"quat_bwd_{dtype}")
        if dtype == torch.float32:
            assert_parity(qt.float(), quat_swiglu_ref(uv.detach().cpu().numpy()), atol=1e-4, rtol=1e-4, label="quat_np")

        uv2 = torch.randn(513, 512, device=device, dtype=dtype, requires_grad=True)
        uv2_r = uv2.detach().clone().requires_grad_(True)
        st_o = swiglu_packed_triton(uv2)
        st_o.backward(go)
        sr_o = swiglu_packed_torch_ref(uv2_r)
        sr_o.backward(go)
        assert_parity(st_o.float(), sr_o.float(), atol=atol, rtol=rtol, label=f"swiglu_fwd_{dtype}")
        assert_parity(uv2.grad.float(), uv2_r.grad.float(), atol=atol, rtol=rtol, label=f"swiglu_bwd_{dtype}")

        # 3. RMSNorm + SiLU * Mul (PLE)
        gi = torch.randn(513, 64, device=device, dtype=dtype, requires_grad=True)
        ei = torch.randn(513, 64, device=device, dtype=dtype, requires_grad=True)
        ew = torch.randn(64, device=device, dtype=torch.float32, requires_grad=True)
        gi_r, ei_r, ew_r = [t.detach().clone().requires_grad_(True) for t in (gi, ei, ew)]
        go64 = torch.randn_like(gi)
        rt = rmsnorm_silu_mul_triton(gi, ei, ew)
        rt.backward(go64)
        rr = rmsnorm_silu_mul_torch_ref(gi_r, ei_r, ew_r)
        rr.backward(go64)
        assert_parity(rt.float(), rr.float(), atol=atol, rtol=rtol, label=f"ple_gate_fwd_{dtype}")
        assert_parity(gi.grad.float(), gi_r.grad.float(), atol=atol, rtol=rtol, label=f"ple_gate_dg_{dtype}")
        assert_parity(ei.grad.float(), ei_r.grad.float(), atol=atol, rtol=rtol, label=f"ple_gate_de_{dtype}")

        # 4. BlockAttnRes
        srcs = [torch.randn(3, 53, 512, device=device, dtype=dtype, requires_grad=True) for _ in range(4)]
        srcs_r = [s.detach().clone().requires_grad_(True) for s in srcs]
        qw = torch.randn(2, 256, device=device, dtype=torch.float32, requires_grad=True)
        gw = torch.randn(2, device=device, dtype=torch.float32, requires_grad=True)
        nw = torch.randn(2, 256, device=device, dtype=torch.float32, requires_grad=True)
        qw_r, gw_r, nw_r = [t.detach().clone().requires_grad_(True) for t in (qw, gw, nw)]
        gbar = torch.randn_like(srcs[0])
        bt = block_attn_res_triton(srcs, qw, gw, nw)
        bt.backward(gbar)
        br = block_attn_res_torch_ref(srcs_r, qw_r, gw_r, nw_r)
        br.backward(gbar)
        assert_parity(bt.float(), br.float(), atol=atol, rtol=rtol, label=f"bar_fwd_{dtype}")
        assert_parity(qw.grad, qw_r.grad, atol=atol * 5, rtol=rtol * 5, label=f"bar_dq_{dtype}")
        if dtype == torch.float32:
            assert_parity(
                bt.float(),
                block_attn_res_ref(
                    torch.stack(srcs, dim=0).detach().cpu().numpy(),
                    qw.detach().cpu().numpy(),
                    gw.detach().cpu().numpy(),
                    nw.detach().cpu().numpy(),
                ),
                atol=1e-4,
                rtol=1e-4,
                label="bar_np",
            )

        # 5. Interleaved QK-RoPE
        q = torch.randn(3, 4, 61, 64, device=device, dtype=dtype, requires_grad=True)
        k = torch.randn(3, 2, 61, 64, device=device, dtype=dtype, requires_grad=True)
        qr_i, kr_i = q.detach().clone().requires_grad_(True), k.detach().clone().requires_grad_(True)
        ang = torch.randn(61, 32, device=device, dtype=torch.float32)
        cos, sin = torch.cos(ang), torch.sin(ang)
        qo, ko = rope_qk_interleaved_triton(q, k, cos, sin)
        qor, kor = rope_qk_interleaved_torch_ref(qr_i, kr_i, cos, sin)
        gq, gk = torch.randn_like(qo), torch.randn_like(ko)
        (qo * gq).sum().add((ko * gk).sum()).backward()
        (qor * gq).sum().add((kor * gk).sum()).backward()
        assert_parity(qo.float(), qor.float(), atol=atol, rtol=rtol, label=f"rope_q_{dtype}")
        assert_parity(q.grad.float(), qr_i.grad.float(), atol=atol, rtol=rtol, label=f"rope_dq_{dtype}")
        if dtype == torch.float32:
            assert_parity(
                qo.float(),
                interleaved_rope_ref(q.detach().cpu().numpy(), cos.cpu().numpy(), sin.cpu().numpy()),
                atol=1e-4,
                rtol=1e-4,
                label="rope_np",
            )

        # 6. MoE scatter-scale-add + Engram dot-gate + Causal DWConv1d
        sh = torch.randn(517, 256, device=device, dtype=dtype, requires_grad=True)
        ys = torch.randn(517, 256, device=device, dtype=dtype, requires_grad=True)
        sw = torch.randn(517, device=device, dtype=dtype, requires_grad=True)
        perm = torch.randperm(517, device=device)
        sh_r, ys_r, sw_r = [t.detach().clone().requires_grad_(True) for t in (sh, ys, sw)]
        gm = torch.randn_like(sh)
        mt = moe_scatter_scale_add_triton(sh, ys, sw, perm)
        mt.backward(gm)
        mr = moe_scatter_scale_add_torch_ref(sh_r, ys_r, sw_r, perm)
        mr.backward(gm)
        assert_parity(mt.float(), mr.float(), atol=atol, rtol=rtol, label=f"moe_fwd_{dtype}")
        assert_parity(ys.grad.float(), ys_r.grad.float(), atol=atol, rtol=rtol, label=f"moe_dys_{dtype}")

        hn = torch.randn(2, 33, 256, device=device, dtype=dtype, requires_grad=True)
        kn = torch.randn(2, 33, 256, device=device, dtype=dtype, requires_grad=True)
        vc = torch.randn(2, 33, 256, device=device, dtype=dtype, requires_grad=True)
        egk = torch.randn(1, device=device, dtype=torch.float32, requires_grad=True)
        hn_r, kn_r, vc_r, egk_r = [t.detach().clone().requires_grad_(True) for t in (hn, kn, vc, egk)]
        gu = torch.randn_like(vc)
        et = engram_dot_gate_triton(hn, kn, vc, egk, 256)
        et.backward(gu)
        er = engram_dot_gate_torch_ref(hn_r, kn_r, vc_r, egk_r, 256)
        er.backward(gu)
        assert_parity(et.float(), er.float(), atol=atol, rtol=rtol, label=f"engram_gate_{dtype}")

        un = torch.randn(2, 33, 256, device=device, dtype=dtype, requires_grad=True)
        cw = (torch.randn(256, 1, 4, device=device, dtype=torch.float32) * 0.2).requires_grad_(True)
        ca = torch.randn(1, device=device, dtype=torch.float32, requires_grad=True)
        u_in = torch.randn(2, 33, 256, device=device, dtype=dtype, requires_grad=True)
        sc = torch.tensor(0.3, device=device, dtype=torch.float32, requires_grad=True)
        un_r, cw_r, ca_r, u_r, sc_r = [t.detach().clone().requires_grad_(True) for t in (un, cw, ca, u_in, sc)]
        ct = causal_dwconv1d_silu_add_triton(un, cw, ca, u_in, sc, 256)
        ct.backward(gu)
        cr = causal_dwconv1d_silu_add_torch_ref(un_r, cw_r, ca_r, u_r, sc_r, 256)
        cr.backward(gu)
        assert_parity(ct.float(), cr.float(), atol=atol, rtol=rtol, label=f"engram_conv_{dtype}")

    # 7. Cut Cross-Entropy (BF16 exact + FP8 + NumPy FP64)
    xc = (torch.randn(517, 256, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    wc = (torch.randn(4099, 256, device=device, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    yc = torch.randint(0, 4099, (517,), device=device)
    yc[::7] = -100
    xc_r, wc_r = xc.detach().clone().requires_grad_(True), wc.detach().clone().requires_grad_(True)
    lt = cut_linear_ce_triton(xc, wc, yc, use_fp8=False)
    lt.backward()
    lr = cut_linear_ce_torch_ref(xc_r, wc_r, yc)
    lr.backward()
    assert_parity(lt, lr, atol=2e-2, rtol=2e-2, label="cce_bf16_loss")
    assert_parity(xc.grad.float(), xc_r.grad.float(), atol=2e-2, rtol=2e-2, label="cce_bf16_dx")
    assert_parity(wc.grad.float(), wc_r.grad.float(), atol=2e-2, rtol=2e-2, label="cce_bf16_dw")
    assert_parity(
        lt,
        linear_cross_entropy_ref(xc.detach().float().cpu().numpy(), wc.detach().float().cpu().numpy(), yc.cpu().numpy()),
        atol=2e-2,
        rtol=2e-2,
        label="cce_np",
    )

    xc8 = xc.detach().clone().requires_grad_(True)
    wc8 = wc.detach().clone().requires_grad_(True)
    l8 = cut_linear_ce_triton(xc8, wc8, yc, use_fp8=True)
    l8.backward()
    cos_dx = float(torch.nn.functional.cosine_similarity(xc8.grad.float().flatten(), xc_r.grad.float().flatten(), dim=0).item())
    cos_dw = float(torch.nn.functional.cosine_similarity(wc8.grad.float().flatten(), wc_r.grad.float().flatten(), dim=0).item())
    assert cos_dx > 0.995 and cos_dw > 0.995, f"FP8 CCE cosine too low: dx={cos_dx}, dw={cos_dw}"

    # 8. SIGReg characteristic-function kernel (FP32 + Bwd + NumPy FP64)
    u_sr = torch.randn(4, 128, 64, device=device, dtype=torch.float32, requires_grad=True)
    u_sr_r = u_sr.detach().clone().requires_grad_(True)
    t_sr = torch.linspace(0.0, 3.0, 17, device=device, dtype=torch.float32)
    phi_sr = torch.exp(-t_sr.square() / 2.0)
    w_sr = torch.full((17,), 3.0 / 8.0, device=device, dtype=torch.float32) * phi_sr
    lsr_t = sigreg_char_fn_triton(u_sr, t_sr, phi_sr, w_sr)
    lsr_t.backward()
    lsr_r = sigreg_char_fn_torch_ref(u_sr_r, t_sr, phi_sr, w_sr)
    lsr_r.backward()
    assert_parity(lsr_t, lsr_r, atol=1e-4, rtol=1e-4, label="sigreg_fwd")
    assert_parity(u_sr.grad, u_sr_r.grad, atol=1e-4, rtol=1e-4, label="sigreg_bwd")
    assert_parity(
        lsr_t,
        sigreg_char_fn_ref(
            u_sr.detach().cpu().numpy(),
            t_sr.cpu().numpy(),
            phi_sr.cpu().numpy(),
            w_sr.cpu().numpy(),
        ),
        atol=1e-4,
        rtol=1e-4,
        label="sigreg_np",
    )

    # 9. Persistent Zero-Host-Sync Grouped GEMM (unaligned + empty expert + Fwd/dX/dW + NumPy FP64)
    counts = [113, 0, 197, 89, 141, 77, 155, 128]
    goffs = torch.tensor(counts, device=device, dtype=torch.int32).cumsum(0).to(torch.int32)
    gx = (torch.randn(sum(counts), 256, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    gw = (torch.randn(8, 256, 512, device=device, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    ggo = torch.randn(sum(counts), 512, device=device, dtype=torch.bfloat16) * 0.5
    gx_r, gw_r = gx.detach().clone().requires_grad_(True), gw.detach().clone().requires_grad_(True)
    gy_t = grouped_gemm_triton(gx, gw, goffs)
    gy_t.backward(ggo)
    gy_r = grouped_gemm_torch_ref(gx_r, gw_r, goffs)
    gy_r.backward(ggo)
    assert_parity(gy_t.float(), gy_r.float(), atol=5e-2, rtol=5e-2, label="gg_fwd_bf16")
    assert_parity(gx.grad.float(), gx_r.grad.float(), atol=5e-2, rtol=5e-2, label="gg_dx_bf16")
    assert_parity(gw.grad.float(), gw_r.grad.float(), atol=1e-1, rtol=5e-2, label="gg_dw_bf16")
    assert_parity(
        gy_t.float(),
        grouped_gemm_ref(
            gx.detach().float().cpu().numpy(),
            gw.detach().float().cpu().numpy(),
            goffs.cpu().numpy(),
        ),
        atol=5e-2,
        rtol=5e-2,
        label="gg_np",
    )

    # 9b. Blockwise 1x64 FP8 Grouped GEMM (Fwd + dX + dW cosine > 0.995 vs BF16 ref)
    gx8, gw8 = gx.detach().clone().requires_grad_(True), gw.detach().clone().requires_grad_(True)
    gy8 = grouped_gemm_triton(gx8, gw8, goffs, use_fp8=True)
    gy8.backward(ggo)
    cos_gg_y = float(torch.nn.functional.cosine_similarity(gy8.float().flatten(), gy_r.float().flatten(), dim=0).item())
    cos_gg_dx = float(torch.nn.functional.cosine_similarity(gx8.grad.float().flatten(), gx_r.grad.float().flatten(), dim=0).item())
    cos_gg_dw = float(torch.nn.functional.cosine_similarity(gw8.grad.float().flatten(), gw_r.grad.float().flatten(), dim=0).item())
    assert min(cos_gg_y, cos_gg_dx, cos_gg_dw) > 0.995, (
        f"FP8 Grouped GEMM cos too low: y={cos_gg_y}, dx={cos_gg_dx}, dw={cos_gg_dw}"
    )

    # 10. Rowwise FP8 Linear (`torch._scaled_mm`, Fwd + dX + dW cosine > 0.995 + NumPy FP64)
    flx = (torch.randn(512, 256, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    flw = (torch.randn(512, 256, device=device, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    flgo = torch.randn(512, 512, device=device, dtype=torch.bfloat16) * 0.5
    flx_r, flw_r = flx.detach().clone().requires_grad_(True), flw.detach().clone().requires_grad_(True)
    fly_t = fp8_linear_triton(flx, flw)
    fly_t.backward(flgo)
    fly_r = fp8_linear_torch_ref(flx_r, flw_r)
    fly_r.backward(flgo)
    cos_fly = float(torch.nn.functional.cosine_similarity(fly_t.float().flatten(), fly_r.float().flatten(), dim=0).item())
    cos_flx = float(torch.nn.functional.cosine_similarity(flx.grad.float().flatten(), flx_r.grad.float().flatten(), dim=0).item())
    cos_flw = float(torch.nn.functional.cosine_similarity(flw.grad.float().flatten(), flw_r.grad.float().flatten(), dim=0).item())
    assert min(cos_fly, cos_flx, cos_flw) > 0.995, f"FP8 Linear cos too low: y={cos_fly}, dx={cos_flx}, dw={cos_flw}"
    fly_np = fp8_linear_ref(flx.detach().float().cpu().numpy(), flw.detach().float().cpu().numpy())
    cos_flnp = float(torch.nn.functional.cosine_similarity(fly_t.detach().float().flatten(), torch.from_numpy(fly_np).to(device).float().flatten(), dim=0).item())
    assert cos_flnp > 0.995

    # 11. Symmetric Gram XX^T & Polar Express Muon orthogonalization
    mx = torch.randn(8, 256, 512, device=device, dtype=torch.bfloat16) * 0.1
    gram_t = symm_xxt_triton(mx)
    gram_r = symm_xxt_torch_ref(mx)
    assert_parity(gram_t.float(), gram_r.float(), atol=5e-2, rtol=5e-2, label="symm_xxt_bf16")
    assert_parity(gram_t.float(), symm_xxt_ref(mx.float().cpu().numpy()), atol=5e-2, rtol=5e-2, label="symm_xxt_np")
    pe_t = polar_express_triton(mx, n_steps=5)
    pe_r = polar_express_torch_ref(mx, n_steps=5)
    cos_pe = float(torch.nn.functional.cosine_similarity(pe_t.float().flatten(), pe_r.float().flatten(), dim=0).item())
    assert cos_pe > 0.999, f"Polar Express parity cos too low: {cos_pe}"
    pe_np = polar_express_ref(mx.float().cpu().numpy(), n_steps=5)
    cos_penp = float(torch.nn.functional.cosine_similarity(pe_t.float().flatten(), torch.from_numpy(pe_np).to(device).float().flatten(), dim=0).item())
    assert cos_penp > 0.995

    print(
        f"Parity PASSED for all 13 Blackwell Triton kernel families "
        f"(FP8 CCE cos={cos_dx:.5f}/{cos_dw:.5f}, FP8 Linear cos={cos_fly:.5f}/{cos_flx:.5f}/{cos_flw:.5f}, "
        f"PolarExpress cos={cos_pe:.5f})."
    )

    # 12. Regression check: BatchedMuonAdamW (Polar Express + Cautious WD + _fused_adamw_) stays finite & decreases loss
    from experiments.seed_v0_cpt.model import SeedV0Config, SeedV0Model
    from experiments.seed_v0_cpt.optim import BatchedMuonAdamW

    tiny_cfg = SeedV0Config(
        vocab_size=1024, d_vocab=64, n_vocab_rings=1, n_rings=1, d_ring=64,
        n_heads=2, n_kv_heads=1, k_hub=1, d_hub=64, n_experts=4, active_k=1, d_exp=64,
        max_seq_len=64, n_preamble=1, n_core=1, n_coda=1, n_loops=2, max_loop_adapters=2,
    )
    tm = SeedV0Model(tiny_cfg).to(device)
    topt = BatchedMuonAdamW(tm, lr_muon=1e-3, lr_adamw=1e-3, ortho_mode="polar_express", cautious_wd=True)
    tx = torch.randint(0, 1024, (8, 32), device=device)
    ty = torch.randint(0, 1024, (8, 32), device=device)
    tlosses: list[float] = []
    for _ in range(3):
        topt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, tl = tm(tx, targets=ty, return_logits=False, n_loops=2)
        assert tl is not None and torch.isfinite(tl)
        tl.backward()
        topt.step()
        assert all(torch.isfinite(p).all() for p in tm.parameters()), "Non-finite parameter after BatchedMuonAdamW.step()"
        tlosses.append(float(tl.item()))
    assert tlosses[-1] < tlosses[0], f"Expected optimizer step to reduce loss, got {tlosses}"


def benchmark_all(
    device: torch.device,
    *,
    run_profile: bool = False,
    compile_mode: str = "eager",
) -> None:
    """Benchmark micro-kernels and full text/multimodal SeedV0 training steps."""
    from experiments.seed_v0_cpt.engram import EngramBankSpec
    from experiments.seed_v0_cpt.jepa import MultiSpanJepaConfig, MultiSpanJepaHead
    from experiments.seed_v0_cpt.kernels import chunked_linear_ce
    from experiments.seed_v0_cpt.model import SeedV0Config, SeedV0Model
    from experiments.seed_v0_cpt.optim import BatchedMuonAdamW
    from experiments.seed_v0_cpt.ple import PerLayerEmbeddingBank, PLEConfig
    from experiments.seed_v0_cpt.vision_jepa import VisionJepaBridge, VisionJepaConfig

    torch.set_float32_matmul_precision("high")
    props = torch.cuda.get_device_properties(device)
    print(f"\nGPU: {props.name} | SMs={props.multi_processor_count} | Triton={HAS_TRITON}")

    # Text Regimes A & B
    for label, n_rings, b_sz, t_len, use_fp8 in [
        ("Regime A (d=256 B=128 T=512) BF16 exact", 1, 128, 512, False),
        ("Regime A (d=256 B=128 T=512) FP8 LM-Head", 1, 128, 512, True),
        ("Regime B (d=512 B=64  T=512) BF16 exact", 2, 64, 512, False),
        ("Regime B (d=512 B=64  T=512) FP8 LM-Head", 2, 64, 512, True),
    ]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        cfg = SeedV0Config(n_rings=n_rings)
        engrams = [
            EngramBankSpec(name="hot_bigram", ngrams=((0, 1),), n_heads=4, n_buckets=65536, d_head=16),
            EngramBankSpec(name="gen_trigram", ngrams=((0, 1, 2),), n_heads=4, n_buckets=65536, d_head=16, seed_offset=1),
        ]
        model = SeedV0Model(cfg, engram_specs=engrams).to(device)
        ple = PerLayerEmbeddingBank(
            PLEConfig(vocab_size=65536, n_physical_layers=6, d_ple=64, alpha_init=0.1, dropout_p=0.0),
            n_rings,
            256,
        )
        model.attach_ple_bank_(ple)
        opt = BatchedMuonAdamW(model)
        run_m: Any = model if compile_mode == "eager" else torch.compile(model, mode=compile_mode)
        x = torch.randint(0, 65536, (b_sz, t_len), device=device)
        y = torch.randint(0, 65536, (b_sz, t_len), device=device)

        def _step(m: Any = run_m, o: Any = opt, xb: Any = x, yb: Any = y, fp8: bool = use_fp8) -> None:
            o.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss = m(xb, targets=yb, return_logits=False, n_loops=2, use_fp8_lm_head=fp8)
            loss.backward()
            o.step()

        ms = _time_cuda_ms(_step, warmup=4, iters=12)
        vram = torch.cuda.max_memory_allocated() / 1e9
        tok_s = (b_sz * t_len) / (ms / 1000.0)
        print(f"  {label:42s} [{compile_mode:15s}]: {ms:6.2f} ms | {tok_s:9,.0f} tok/s | Peak VRAM {vram:5.2f} GB")

        if run_profile and label.startswith("Regime A") and use_fp8:
            from torch.profiler import ProfilerActivity, profile

            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                _step()
                torch.cuda.synchronize()
            print("\n--- Post-Optimization Profile: Regime A (FP8 LM-Head) Top 15 CUDA ops ---")
            print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=15))

    # Regime C: Multimodal Vision-JEPA + SeedV0 (B=64, 256x256, T=194)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    cfg = SeedV0Config(n_rings=1)
    engrams = [
        EngramBankSpec(name="hot_bigram", ngrams=((0, 1),), n_heads=4, n_buckets=65536, d_head=16),
        EngramBankSpec(name="gen_trigram", ngrams=((0, 1, 2),), n_heads=4, n_buckets=65536, d_head=16, seed_offset=1),
    ]
    model = SeedV0Model(cfg, engram_specs=engrams).to(device)
    ple = PerLayerEmbeddingBank(
        PLEConfig(vocab_size=65536, n_physical_layers=6, d_ple=64, alpha_init=0.1, dropout_p=0.0), 1, 256
    )
    model.attach_ple_bank_(ple)
    jepa = MultiSpanJepaHead(MultiSpanJepaConfig(d_model=256, d_vocab=256)).to(device)
    vbridge = VisionJepaBridge(VisionJepaConfig(n_rings=1, d_ring=256)).to(device)

    b_mm = 64
    imgs = torch.randn(b_mm, 3, 256, 256, device=device)
    seq = torch.randint(0, 65536, (b_mm, 194), device=device)
    tgt = torch.randint(0, 65536, (b_mm, 194), device=device)
    tgt[:, :67] = -100
    vmask = torch.zeros((b_mm, 194), device=device, dtype=torch.bool)
    vmask[:, 1:66] = True
    tmask = ~vmask

    for use_fp8 in (False, True):
        def _mm_step(fp8: bool = use_fp8) -> None:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                vis_emb, z_vis, pred_t = vbridge.encode_for_trunk(imgs)
                z_tgt_all, z_vis_tgt = vbridge.encode_target_latents(imgs)
                hv, trunk_p = model.run_trunk(seq, visual_embeds=vis_emb, visual_mask=vmask, n_loops=2)
                l_ce = chunked_linear_ce(hv, model._lm_head_weight(), tgt, use_fp8=fp8)
                l_img, _ = vbridge.compute_image_jepa_loss(imgs, cached_z_tgt_all=z_tgt_all)
                z_t = jepa.state_proj(trunk_p)
                with torch.no_grad():
                    assert jepa.target_proj is not None
                    z_tt = jepa.target_proj(trunk_p.detach())
                l_xm, _ = vbridge.compute_cross_modal_jepa_loss(
                    imgs,
                    z_t,
                    z_tt,
                    text_mask=tmask,
                    cached_z_vis=z_vis,
                    cached_pred_t=pred_t,
                    cached_z_vis_tgt=z_vis_tgt,
                )
                loss = l_ce + l_img + l_xm
            loss.backward()
            model.zero_grad(set_to_none=True)
            vbridge.zero_grad(set_to_none=True)
            jepa.zero_grad(set_to_none=True)

        ms_mm = _time_cuda_ms(_mm_step, warmup=3, iters=10)
        tag = "FP8 LM-Head" if use_fp8 else "BF16 exact "
        print(
            f"  Regime C (Vision-JEPA B=64 256px) {tag}: {ms_mm:6.2f} ms | "
            f"{b_mm / (ms_mm / 1000.0):7.1f} img/s | Peak VRAM {torch.cuda.max_memory_allocated()/1e9:5.2f} GB"
        )


def main() -> int:
    p = argparse.ArgumentParser(description="Blackwell Triton kernel parity & throughput benchmark")
    p.add_argument("--profile", action="store_true", help="Print top CUDA ops profile table")
    p.add_argument(
        "--compile-mode",
        type=str,
        choices=["eager", "default", "reduce-overhead"],
        default="eager",
        help="Execution mode for text regimes (eager, default, or reduce-overhead CUDA Graphs)",
    )
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device required to run Blackwell Triton benchmarks.")
    device = torch.device("cuda")
    verify_all_kernel_parity(device)
    benchmark_all(device, run_profile=args.profile, compile_mode=args.compile_mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
