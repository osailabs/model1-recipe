"""Tests for the cross-backend kernel registry, reference ops, and parity harness."""

from __future__ import annotations

import numpy as np
import pytest

from model1.common.backend import Backend, Framework
from model1.kernels import (
    KernelRegistry,
    apply_rope_ref,
    assert_parity,
    block_attn_res_ref,
    canon_dwconv1d_silu_add_ref,
    causal_sdpa_ref,
    check_parity,
    dispatch_kernel,
    fp8_linear_ref,
    grouped_gemm_ref,
    interleaved_rope_ref,
    linear_cross_entropy_ref,
    pin4_ring_rms_norm_ref,
    polar_express_ref,
    quat_prefix_scan_ref,
    quat_swiglu_ref,
    ring_rms_norm_ref,
    rms_norm_ref,
    sigreg_char_fn_ref,
    spin4_rotate_heads_ref,
    spin_delta_rule_ref,
    swiglu_ref,
    symm_xxt_ref,
)


def test_reference_kernels_registered_and_fallback_works() -> None:
    # Requesting a TPU JAX kernel before a Pallas impl is registered falls back to reference
    fn = dispatch_kernel("rms_norm", backend=Backend.TPU, framework=Framework.JAX)
    assert fn is rms_norm_ref

    # Requesting a Tenstorrent kernel also falls back cleanly to reference
    fn_tt = dispatch_kernel("causal_sdpa", backend=Backend.TT, framework=Framework.JAX)
    assert fn_tt is causal_sdpa_ref


def test_registry_prefers_exact_backend_and_priority() -> None:
    reg = KernelRegistry()

    @reg.register("my_op", backend=Backend.CPU, framework=Framework.NUMPY, priority=-100)
    def ref_impl(x: float) -> str:
        return f"ref:{x}"

    @reg.register("my_op", backend=Backend.CUDA, framework=Framework.JAX, priority=10)
    def cuda_v1(x: float) -> str:
        return f"cuda_v1:{x}"

    @reg.register("my_op", backend=Backend.CUDA, framework=Framework.JAX, priority=50)
    def cuda_v2(x: float) -> str:
        return f"cuda_v2:{x}"

    assert reg.resolve("my_op", backend=Backend.CUDA, framework=Framework.JAX).fn(1) == "cuda_v2:1"
    assert reg.resolve("my_op", backend=Backend.TPU, framework=Framework.JAX).fn(1) == "ref:1"
    with pytest.raises(KeyError):
        reg.resolve("my_op", backend=Backend.TPU, framework=Framework.JAX, allow_fallback=False)


def test_rms_norm_and_swiglu_and_rope_math() -> None:
    rng = np.random.default_rng(0)

    # RMSNorm unit-RMS property with weight=1
    x = rng.normal(size=(2, 8, 64)).astype(np.float32)
    w = np.ones((64,), dtype=np.float32)
    y = rms_norm_ref(x, w, eps=1e-6)
    rms = np.sqrt(np.mean(y.astype(np.float64) ** 2, axis=-1))
    assert_parity(rms, np.ones_like(rms), atol=1e-5, rtol=1e-5, label="rms_norm")

    # SwiGLU against explicit formula
    gate = rng.normal(size=(2, 4, 32)).astype(np.float32)
    up = rng.normal(size=(2, 4, 32)).astype(np.float32)
    out = swiglu_ref(gate, up)
    expected = (gate / (1.0 + np.exp(-gate))) * up
    assert_parity(out, expected, atol=1e-5, rtol=1e-5, label="swiglu")

    # RoPE preserves vector L2 norm (orthogonal rotation)
    q = rng.normal(size=(2, 6, 4, 16)).astype(np.float32)
    k = rng.normal(size=(2, 6, 2, 16)).astype(np.float32)
    angles = rng.uniform(0, 2 * np.pi, size=(6, 8)).astype(np.float32)
    q_rot, k_rot = apply_rope_ref(q, k, np.cos(angles), np.sin(angles))
    assert_parity(
        np.linalg.norm(q_rot, axis=-1),
        np.linalg.norm(q, axis=-1),
        atol=1e-5,
        rtol=1e-5,
        label="rope_q_norm",
    )
    assert_parity(
        np.linalg.norm(k_rot, axis=-1),
        np.linalg.norm(k, axis=-1),
        atol=1e-5,
        rtol=1e-5,
        label="rope_k_norm",
    )


def test_causal_sdpa_gqa_and_causality() -> None:
    rng = np.random.default_rng(7)
    b, h_q, h_kv, t, d = 2, 8, 2, 6, 16
    q = rng.normal(size=(b, h_q, t, d)).astype(np.float32)
    k = rng.normal(size=(b, h_kv, t, d)).astype(np.float32)
    v = rng.normal(size=(b, h_kv, t, d)).astype(np.float32)

    out1 = causal_sdpa_ref(q, k, v)
    assert out1.shape == (b, h_q, t, d)

    # Perturbing future tokens (t=3..5) must NOT change outputs at earlier positions (t=0..2)
    k_mod = k.copy()
    v_mod = v.copy()
    k_mod[:, :, 3:, :] += 10.0
    v_mod[:, :, 3:, :] -= 10.0
    out2 = causal_sdpa_ref(q, k_mod, v_mod)
    assert_parity(out1[:, :, :3, :], out2[:, :, :3, :], atol=1e-6, rtol=1e-6, label="causality")


def test_parity_failure_diagnostics() -> None:
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    b = np.array([1.0, 2.5, 3.0], dtype=np.float32)
    res = check_parity(a, b, atol=1e-4, rtol=1e-4)
    assert not res.passed
    assert res.max_abs_err == pytest.approx(0.5)

    with pytest.raises(AssertionError, match="Parity check failed"):
        assert_parity(a, b, atol=1e-4, rtol=1e-4, label="bad_kernel")


def test_frontier_reference_ops_and_lazy_triton_import() -> None:
    rng = np.random.default_rng(42)

    # RingRMSNorm: each ring independently has unit RMS when weight=1
    x = rng.normal(size=(2, 8, 64)).astype(np.float32)
    rw = np.ones((2, 32), dtype=np.float32)
    yr = ring_rms_norm_ref(x, rw, eps=1e-6).reshape(2, 8, 2, 32)
    rms = np.sqrt(np.mean(yr.astype(np.float64) ** 2, axis=-1))
    assert_parity(rms, np.ones_like(rms), atol=1e-5, rtol=1e-5, label="ring_rms_norm")

    # QuatSwiGLU: matches Hamilton quaternion identity (a * (1,0,0,0) = 0.5 * silu(a))
    u = rng.normal(size=(3, 16)).astype(np.float32)
    v_unit = np.zeros_like(u)
    v_unit[..., ::4] = 1.0
    q_out = quat_swiglu_ref(np.concatenate([u, v_unit], axis=-1))
    expected_u = 0.5 * (u / (1.0 + np.exp(-u)))
    assert_parity(q_out, expected_u, atol=1e-5, rtol=1e-5, label="quat_swiglu_identity")

    # BlockAttnRes: zero query gives exact uniform mean across sources
    sources = rng.normal(size=(4, 2, 6, 64)).astype(np.float32)
    q_zero = np.zeros((2, 32), dtype=np.float32)
    gamma = np.ones((2,), dtype=np.float32)
    out_bar = block_attn_res_ref(sources, q_zero, gamma, rw, eps=1e-6)
    assert_parity(out_bar, np.mean(sources, axis=0), atol=1e-5, rtol=1e-5, label="block_attn_res")

    # Interleaved RoPE preserves vector L2 norm
    xr = rng.normal(size=(2, 4, 8, 16)).astype(np.float32)
    ang = rng.uniform(0, 2 * np.pi, size=(8, 8)).astype(np.float32)
    xr_rot = interleaved_rope_ref(xr, np.cos(ang), np.sin(ang))
    assert_parity(
        np.linalg.norm(xr_rot, axis=-1),
        np.linalg.norm(xr, axis=-1),
        atol=1e-5,
        rtol=1e-5,
        label="interleaved_rope_norm",
    )

    # Linear + CE matches log(V) on zero weights with ignore_index support
    hx = rng.normal(size=(4, 16)).astype(np.float32)
    w_zero = np.zeros((32, 16), dtype=np.float32)
    tgt = np.array([0, 5, -100, 17], dtype=np.int64)
    loss_zero = linear_cross_entropy_ref(hx, w_zero, tgt, ignore_index=-100)
    assert float(loss_zero) == pytest.approx(np.log(32.0), abs=1e-5)

    # SIGReg ref: zero error when empirical matches N(0, 1) closely, strictly positive otherwise
    u_sr = rng.normal(size=(2, 64, 16)).astype(np.float32)
    t_sr = np.linspace(0.0, 3.0, 17, dtype=np.float32)
    phi_sr = np.exp(-t_sr * t_sr / 2.0)
    w_sr = np.full((17,), 3.0 / 8.0, dtype=np.float32) * phi_sr
    sr_loss = sigreg_char_fn_ref(u_sr, t_sr, phi_sr, w_sr)
    assert float(sr_loss) > 0.0 and np.isfinite(float(sr_loss))

    # Grouped GEMM ref: handles empty expert slices cleanly
    gx = rng.normal(size=(10, 16)).astype(np.float32)
    gw = rng.normal(size=(4, 16, 12)).astype(np.float32)
    goffs = np.array([3, 3, 7, 10], dtype=np.int32)
    gy = grouped_gemm_ref(gx, gw, goffs)
    assert_parity(gy[:3], gx[:3] @ gw[0], atol=1e-5, rtol=1e-5, label="gg_e0")
    assert_parity(gy[3:7], gx[3:7] @ gw[2], atol=1e-5, rtol=1e-5, label="gg_e2")
    assert_parity(gy[7:10], gx[7:10] @ gw[3], atol=1e-5, rtol=1e-5, label="gg_e3")

    # FP8 Linear ref, Symmetric Gram XX^T ref, and Polar Express orthogonality ref
    lx = rng.normal(size=(8, 16)).astype(np.float32)
    lw = rng.normal(size=(12, 16)).astype(np.float32)
    assert_parity(fp8_linear_ref(lx, lw), lx @ lw.T, atol=1e-5, rtol=1e-5, label="fp8_linear_ref")

    sx = rng.normal(size=(3, 16, 24)).astype(np.float32)
    sgram = symm_xxt_ref(sx)
    assert_parity(sgram, np.swapaxes(sgram, 1, 2), atol=1e-6, rtol=1e-6, label="symm_xxt_symmetry")
    assert_parity(sgram[0], sx[0] @ sx[0].T, atol=1e-5, rtol=1e-5, label="symm_xxt_val")

    pe_out = polar_express_ref(sx, n_steps=5)
    svs = np.linalg.svd(pe_out, compute_uv=False)
    assert float(svs.min()) > 0.5 and float(svs.max()) < 1.25

    # Lazy triton subpackage imports cleanly even on CPU-only dev boxes
    import model1.kernels.triton as triton_kernels

    assert isinstance(triton_kernels.HAS_TRITON, bool)
    assert dispatch_kernel("ring_rms_norm", backend=Backend.CPU, framework=Framework.NUMPY) is ring_rms_norm_ref
    assert dispatch_kernel("pin4_ring_rms_norm", backend=Backend.CPU, framework=Framework.NUMPY) is pin4_ring_rms_norm_ref
    assert dispatch_kernel("quat_swiglu", backend=Backend.CPU, framework=Framework.NUMPY) is quat_swiglu_ref


def test_pin4_ring_rmsnorm_reference_isometry_and_backward_parity() -> None:
    rng = np.random.default_rng(123)
    c_rings, d_ring = 2, 32
    m_ring = d_ring // 16
    x = rng.normal(size=(2, 5, c_rings * d_ring)).astype(np.float32)
    rw = rng.normal(loc=1.0, scale=0.1, size=(c_rings, d_ring)).astype(np.float32)
    v_raw = rng.normal(size=(c_rings, m_ring, 4)).astype(np.float32)
    w_raw = rng.normal(size=(c_rings, m_ring, 4)).astype(np.float32)
    zeros = np.zeros((c_rings, m_ring), dtype=np.float32)
    ones = np.ones((c_rings, m_ring), dtype=np.float32)

    # Zero-shock identity when c_ref = c_odd = 0
    y_base = ring_rms_norm_ref(x, rw, eps=1e-6)
    y_zero = pin4_ring_rms_norm_ref(x, rw, v_raw, w_raw, zeros, zeros, eps=1e-6)
    assert_parity(y_zero, y_base, atol=1e-6, rtol=1e-6, label="pin4_zero_shock")

    # Exact 16-channel M_2(H) isometry of reflection (v*y*v) and odd shift (w*y)
    ref_only = pin4_ring_rms_norm_ref(x, rw, v_raw, w_raw, ones, zeros, eps=1e-6) - y_base
    odd_only = pin4_ring_rms_norm_ref(x, rw, v_raw, w_raw, zeros, ones, eps=1e-6) - y_base
    norm_base = np.linalg.norm(y_base.reshape(2, 5, c_rings, m_ring, 16), axis=-1)
    norm_ref = np.linalg.norm(ref_only.reshape(2, 5, c_rings, m_ring, 16), axis=-1)
    norm_odd = np.linalg.norm(odd_only.reshape(2, 5, c_rings, m_ring, 16), axis=-1)
    assert_parity(norm_ref, norm_base, atol=1e-5, rtol=1e-5, label="pin4_ref_isometry")
    assert_parity(norm_odd, norm_base, atol=1e-5, rtol=1e-5, label="pin4_odd_isometry")

    # Torch forward + analytic backward parity (mirrors the fused Blackwell Triton backward kernel)
    from model1.kernels.triton._utils import HAS_TORCH

    if not HAS_TORCH:
        return
    import torch

    from model1.kernels.triton.ring_rmsnorm import (
        _pin4_bwd_unit_analytic_ref,
        pin4_ring_rmsnorm_torch_ref,
    )

    c_ref = rng.normal(scale=0.3, size=(c_rings, m_ring)).astype(np.float32)
    c_odd = rng.normal(scale=0.3, size=(c_rings, m_ring)).astype(np.float32)
    y_np = pin4_ring_rms_norm_ref(x, rw, v_raw, w_raw, c_ref, c_odd, eps=1e-6)

    xt = torch.tensor(x, requires_grad=True)
    wt = torch.tensor(rw, requires_grad=True)
    vt_u = torch.nn.functional.normalize(torch.tensor(v_raw), dim=-1, eps=1e-6).detach().requires_grad_(True)
    wqt_u = torch.nn.functional.normalize(torch.tensor(w_raw), dim=-1, eps=1e-6).detach().requires_grad_(True)
    crt = torch.tensor(c_ref, requires_grad=True)
    cot = torch.tensor(c_odd, requires_grad=True)

    y_torch = pin4_ring_rmsnorm_torch_ref(xt, wt, vt_u, wqt_u, crt, cot, eps=1e-6)
    assert_parity(y_torch.detach().numpy(), y_np, atol=1e-5, rtol=1e-5, label="pin4_torch_vs_numpy")

    dy = torch.tensor(rng.normal(size=x.shape).astype(np.float32))
    # Compare analytic backward (used verbatim in Triton kernel) against PyTorch autograd wrt unit quats
    # Pass already-unit-normalized vt_u/wqt_u into direct formula without re-normalization projection:
    xt2 = xt.detach().clone().requires_grad_(True)
    wt2 = wt.detach().clone().requires_grad_(True)
    vt2 = vt_u.detach().clone().requires_grad_(True)
    wqt2 = wqt_u.detach().clone().requires_grad_(True)
    crt2 = crt.detach().clone().requires_grad_(True)
    cot2 = cot.detach().clone().requires_grad_(True)

    from model1.kernels.triton.ring_rmsnorm import _quat_conj_torch, _quat_mul_torch

    x3 = xt2.view(2, 5, c_rings, d_ring)
    r = torch.rsqrt(x3.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    y_sec = (x3 * r * wt2).view(2, 5, c_rings, m_ring, 4, 4)
    ll, lr, rl, rr = y_sec.unbind(-2)
    vc = _quat_conj_torch(vt2)
    wc = _quat_conj_torch(wqt2)
    ref_y = torch.stack(
        (
            _quat_mul_torch(_quat_mul_torch(vt2, rr), vc),
            _quat_mul_torch(_quat_mul_torch(vt2, rl), vt2),
            _quat_mul_torch(_quat_mul_torch(vc, lr), vc),
            _quat_mul_torch(_quat_mul_torch(vc, ll), vt2),
        ),
        dim=-2,
    )
    odd_y = torch.stack(
        (
            _quat_mul_torch(wqt2, rl),
            _quat_mul_torch(wqt2, rr),
            _quat_mul_torch(wc, ll),
            _quat_mul_torch(wc, lr),
        ),
        dim=-2,
    )
    out_direct = (
        y_sec + crt2.view(1, 1, c_rings, m_ring, 1, 1) * ref_y + cot2.view(1, 1, c_rings, m_ring, 1, 1) * odd_y
    ).reshape(x.shape)
    g_auto = torch.autograd.grad((out_direct * dy).sum(), (xt2, wt2, vt2, wqt2, crt2, cot2))
    g_ana = _pin4_bwd_unit_analytic_ref(dy, xt2.detach(), wt2.detach(), vt2.detach(), wqt2.detach(), crt2.detach(), cot2.detach(), eps=1e-6)
    for name, ga, gn in zip(("dx", "dw", "dv_u", "dw_u", "dc_ref", "dc_odd"), g_auto, g_ana, strict=True):
        assert_parity(gn.numpy(), ga.numpy(), atol=1e-5, rtol=1e-5, label=f"pin4_bwd_{name}")


def test_canon_dwconv1d_and_spin4_rotate_heads_reference_parity() -> None:
    rng = np.random.default_rng(77)

    # Canon DWConv1d: zero alpha is exact identity; strictly causal; matches PyTorch ref
    b_sz, t_len, c_rings, d_ring, k_sz = 2, 11, 2, 16, 4
    x = rng.normal(size=(b_sz, t_len, c_rings * d_ring)).astype(np.float32)
    cw = rng.normal(scale=0.2, size=(c_rings * d_ring, 1, k_sz)).astype(np.float32)
    ca_zero = np.zeros((c_rings,), dtype=np.float32)
    ca = rng.normal(scale=0.3, size=(c_rings,)).astype(np.float32)

    assert_parity(
        canon_dwconv1d_silu_add_ref(x, cw, ca_zero, d_ring),
        x,
        atol=1e-6,
        rtol=1e-6,
        label="canon_zero_shock",
    )
    y_c = canon_dwconv1d_silu_add_ref(x, cw, ca, d_ring)
    x_fut = x.copy()
    x_fut[:, 6:, :] += 5.0
    assert_parity(
        y_c[:, :6, :],
        canon_dwconv1d_silu_add_ref(x_fut, cw, ca, d_ring)[:, :6, :],
        atol=1e-6,
        rtol=1e-6,
        label="canon_causality",
    )
    assert dispatch_kernel("canon_dwconv1d_silu_add", backend=Backend.CPU, framework=Framework.NUMPY) is canon_dwconv1d_silu_add_ref

    # Spin(4) head rotation: exact isometry, exact inverse via conjugate=True, leaves RoPE prefix untouched
    g_cnt, h_tot, h_rope, h_sp_kv, d_head = 2, 4, 2, 1, 32
    hx = rng.normal(size=(b_sz, g_cnt, h_tot, t_len, d_head)).astype(np.float32)
    q_raw = rng.normal(size=(b_sz, g_cnt, h_sp_kv, t_len, d_head // 4, 4)).astype(np.float32)
    q_unit = (q_raw / np.linalg.norm(q_raw, axis=-1, keepdims=True)).reshape(b_sz, g_cnt, h_sp_kv, t_len, d_head)
    hy = spin4_rotate_heads_ref(hx, q_unit, h_rope=h_rope, conjugate=False)
    assert_parity(hy[:, :, :h_rope], hx[:, :, :h_rope], atol=1e-6, rtol=1e-6, label="spin4_rope_untouched")
    assert_parity(
        np.linalg.norm(hy, axis=-1),
        np.linalg.norm(hx, axis=-1),
        atol=1e-5,
        rtol=1e-5,
        label="spin4_isometry",
    )
    hx_rt = spin4_rotate_heads_ref(hy, q_unit, h_rope=h_rope, conjugate=True)
    assert_parity(hx_rt, hx, atol=1e-5, rtol=1e-5, label="spin4_exact_unwind")
    assert dispatch_kernel("spin4_rotate_heads", backend=Backend.CPU, framework=Framework.NUMPY) is spin4_rotate_heads_ref

    from model1.kernels.triton._utils import HAS_TORCH

    if not HAS_TORCH:
        return
    import torch

    from model1.kernels.triton import (
        canon_dwconv1d_silu_add_torch_ref,
        spin4_rotate_heads_torch_ref,
    )

    yc_t = canon_dwconv1d_silu_add_torch_ref(
        torch.tensor(x), torch.tensor(cw), torch.tensor(ca), d_ring
    )
    assert_parity(yc_t.numpy(), y_c, atol=1e-5, rtol=1e-5, label="canon_torch_vs_numpy")
    hy_t = spin4_rotate_heads_torch_ref(torch.tensor(hx), torch.tensor(q_unit), h_rope=h_rope, conjugate=False)
    assert_parity(hy_t.numpy(), hy, atol=1e-5, rtol=1e-5, label="spin4_torch_vs_numpy")


def test_spin_delta_rule_gauge_equivalence_causality_and_parity() -> None:
    """Verify Bi-Covariant Gauge Spin(4)-DeltaNet exact reduction, causality, and Triton/Torch parity."""
    rng = np.random.default_rng(2026)
    b_sz, h_cnt, t_len, d_k, d_v, n_rot = 2, 3, 75, 32, 32, 2

    q = rng.normal(size=(b_sz, h_cnt, t_len, d_k)).astype(np.float32)
    k_raw = rng.normal(size=(b_sz, h_cnt, t_len, d_k)).astype(np.float32)
    k = k_raw / np.maximum(np.linalg.norm(k_raw, axis=-1, keepdims=True), 1e-6)
    v = rng.normal(size=(b_sz, h_cnt, t_len, d_v)).astype(np.float32)
    g = -rng.uniform(0.01, 0.25, size=(b_sz, h_cnt, t_len)).astype(np.float32)
    # Include beta in (1, 2) to exercise negative Householder reflection eigenvalues
    beta = rng.uniform(0.2, 1.85, size=(b_sz, h_cnt, t_len)).astype(np.float32)

    d_raw = rng.normal(size=(b_sz, h_cnt, t_len, n_rot, 4)).astype(np.float32)
    d_rot = d_raw / np.linalg.norm(d_raw, axis=-1, keepdims=True)
    c_raw = rng.normal(size=(b_sz, h_cnt, t_len, n_rot, 4)).astype(np.float32)
    c_rot = c_raw / np.linalg.norm(c_raw, axis=-1, keepdims=True)

    # 1. Exact unit norm of quaternion prefix scan
    p_np = quat_prefix_scan_ref(d_rot)
    assert_parity(
        np.linalg.norm(p_np, axis=-1),
        np.ones(p_np.shape[:-1], dtype=np.float32),
        atol=1e-5,
        rtol=1e-5,
        label="quat_prefix_scan_unit_norm",
    )

    # 2. Exact float64 step-by-step recurrence + strict causality check
    y_ref = spin_delta_rule_ref(q, k, v, g, beta, d_rot=d_rot, c_rot=c_rot)
    v_fut = v.copy()
    d_fut = d_rot.copy()
    v_fut[:, :, 40:, :] += 7.0
    d_fut[:, :, 40:, :, :] = c_rot[:, :, 40:, :, :]
    y_fut = spin_delta_rule_ref(q, k, v_fut, g, beta, d_rot=d_fut, c_rot=c_rot)
    assert_parity(y_ref[:, :, :40, :], y_fut[:, :, :40, :], atol=1e-6, rtol=1e-6, label="spin_delta_causality")
    assert dispatch_kernel("quat_prefix_scan", backend=Backend.CPU, framework=Framework.NUMPY) is quat_prefix_scan_ref
    assert dispatch_kernel("spin_delta_rule", backend=Backend.CPU, framework=Framework.NUMPY) is spin_delta_rule_ref

    # 3. Verify PyTorch chunkwise WY + Gauge-reduction forward matches exact step-by-step NumPy oracle!
    from model1.kernels.triton._utils import HAS_TORCH

    if not HAS_TORCH:
        return
    import torch

    from model1.kernels.triton import (
        quat_prefix_scan_torch_ref,
        spin_delta_rule_torch_ref,
    )

    p_t = quat_prefix_scan_torch_ref(torch.tensor(d_rot))
    assert_parity(p_t.numpy(), p_np, atol=1e-5, rtol=1e-5, label="quat_prefix_scan_torch_vs_numpy")

    y_t = spin_delta_rule_torch_ref(
        torch.tensor(q),
        torch.tensor(k),
        torch.tensor(v),
        torch.tensor(g),
        torch.tensor(beta),
        d_rot=torch.tensor(d_rot),
        c_rot=torch.tensor(c_rot),
        chunk_size=16,
    )
    assert_parity(y_t.numpy(), y_ref, atol=2e-4, rtol=2e-4, label="spin_delta_gauge_chunk_vs_step_oracle")

    # Plain DeltaNet mode (d_rot=None, c_rot=None) also matches exact step-by-step oracle
    y_plain_ref = spin_delta_rule_ref(q, k, v, g, beta, d_rot=None, c_rot=None)
    y_plain_t = spin_delta_rule_torch_ref(
        torch.tensor(q),
        torch.tensor(k),
        torch.tensor(v),
        torch.tensor(g),
        torch.tensor(beta),
        chunk_size=16,
    )
    assert_parity(y_plain_t.numpy(), y_plain_ref, atol=2e-4, rtol=2e-4, label="delta_plain_chunk_vs_step")


def test_convnext1d_gated_norm_reference_and_triton_parity() -> None:
    """Verify Dual-Scale Causal ConvNeXt-1D + RMSNorm + SiLU NumPy oracle, causality & Triton fwd+bwd parity."""
    from model1.kernels.reference import convnext1d_gated_norm_ref

    rng = np.random.default_rng(1313)
    b_sz, t_len, d_mix, k_sz = 2, 37, 48, 7
    d_fine = d_mix // 2
    d_med = d_mix - d_fine
    uv = rng.standard_normal((b_sz, t_len, 2 * d_mix)).astype(np.float32) * 0.5
    wf = rng.standard_normal((d_fine, 1, k_sz)).astype(np.float32) * 0.1
    wm = rng.standard_normal((d_med, 1, k_sz)).astype(np.float32) * 0.1
    wf[:, 0, -1] = 1.0
    wm[:, 0, -1] = 1.0
    nw = (1.0 + 0.1 * rng.standard_normal((d_mix,))).astype(np.float32)
    prev_h = rng.standard_normal((b_sz, t_len, d_mix)).astype(np.float32) * 0.3
    alpha_val = 0.25

    # 1. Exact float64 NumPy oracle + strict causality check + registry lookup
    y_ref, h_ref = convnext1d_gated_norm_ref(uv, wf, wm, nw, prev_h=prev_h, alpha_loop=alpha_val)
    uv_fut = uv.copy()
    ph_fut = prev_h.copy()
    uv_fut[:, 15:, :] += 5.0
    ph_fut[:, 15:, :] -= 3.0
    y_fut, h_fut = convnext1d_gated_norm_ref(uv_fut, wf, wm, nw, prev_h=ph_fut, alpha_loop=alpha_val)
    assert_parity(y_ref[:, :15, :], y_fut[:, :15, :], atol=1e-6, rtol=1e-6, label="convnext1d_y_causality")
    assert_parity(h_ref[:, :15, :], h_fut[:, :15, :], atol=1e-6, rtol=1e-6, label="convnext1d_h_causality")
    assert (
        dispatch_kernel("convnext1d_gated_norm", backend=Backend.CPU, framework=Framework.NUMPY)
        is convnext1d_gated_norm_ref
    )

    from model1.kernels.triton._utils import HAS_TORCH, HAS_TRITON

    if not HAS_TORCH:
        return
    import torch

    from model1.kernels.triton import (
        convnext1d_gated_norm_torch_ref,
        convnext1d_gated_norm_triton,
    )

    # 2. PyTorch ref vs float64 NumPy oracle (both prev_h=None and prev_h!=None)
    y_t0, h_t0 = convnext1d_gated_norm_torch_ref(
        torch.tensor(uv), torch.tensor(wf), torch.tensor(wm), torch.tensor(nw)
    )
    y_r0, h_r0 = convnext1d_gated_norm_ref(uv, wf, wm, nw)
    assert_parity(y_t0.numpy(), y_r0, atol=1e-5, rtol=1e-5, label="convnext1d_torch_vs_np_noprev")
    assert_parity(h_t0.numpy(), h_r0, atol=1e-5, rtol=1e-5, label="convnext1d_h_torch_vs_np_noprev")

    y_t1, h_t1 = convnext1d_gated_norm_torch_ref(
        torch.tensor(uv),
        torch.tensor(wf),
        torch.tensor(wm),
        torch.tensor(nw),
        prev_h=torch.tensor(prev_h),
        alpha_loop=torch.tensor([alpha_val], dtype=torch.float32),
    )
    assert_parity(y_t1.numpy(), y_ref, atol=1e-5, rtol=1e-5, label="convnext1d_torch_vs_np_prev")
    assert_parity(h_t1.numpy(), h_ref, atol=1e-5, rtol=1e-5, label="convnext1d_h_torch_vs_np_prev")

    # 3. On CUDA + Triton: verify exact fwd & bwd gradient parity (with & without prev_h and grad_h_conv)
    if not (HAS_TRITON and torch.cuda.is_available()):
        return

    dev = torch.device("cuda")
    for use_prev in (False, True):
        uv_r = torch.tensor(uv, device=dev, requires_grad=True)
        wf_r = torch.tensor(wf, device=dev, requires_grad=True)
        wm_r = torch.tensor(wm, device=dev, requires_grad=True)
        nw_r = torch.tensor(nw, device=dev, requires_grad=True)
        ph_r = torch.tensor(prev_h, device=dev, requires_grad=True) if use_prev else None
        al_r = torch.tensor([alpha_val], device=dev, dtype=torch.float32, requires_grad=True) if use_prev else None

        uv_k = uv_r.detach().clone().requires_grad_(True)
        wf_k = wf_r.detach().clone().requires_grad_(True)
        wm_k = wm_r.detach().clone().requires_grad_(True)
        nw_k = nw_r.detach().clone().requires_grad_(True)
        ph_k = ph_r.detach().clone().requires_grad_(True) if ph_r is not None else None
        al_k = al_r.detach().clone().requires_grad_(True) if al_r is not None else None

        yr, hr = convnext1d_gated_norm_torch_ref(uv_r, wf_r, wm_r, nw_r, prev_h=ph_r, alpha_loop=al_r)
        yk, hk = convnext1d_gated_norm_triton(uv_k, wf_k, wm_k, nw_k, prev_h=ph_k, alpha_loop=al_k)
        assert_parity(yk.detach().cpu().numpy(), yr.detach().cpu().numpy(), atol=1e-4, rtol=1e-4, label=f"triton_y_prev{use_prev}")
        assert_parity(hk.detach().cpu().numpy(), hr.detach().cpu().numpy(), atol=1e-4, rtol=1e-4, label=f"triton_h_prev{use_prev}")

        gy = torch.randn_like(yr)
        gh = torch.randn_like(hr) if use_prev else None
        loss_r = (yr * gy).sum() + ((hr * gh).sum() if gh is not None else 0.0)
        loss_k = (yk * gy).sum() + ((hk * gh).sum() if gh is not None else 0.0)
        loss_r.backward()
        loss_k.backward()

        for nm, gr, gk in (
            ("duv", uv_r.grad, uv_k.grad),
            ("dwf", wf_r.grad, wf_k.grad),
            ("dwm", wm_r.grad, wm_k.grad),
            ("dnw", nw_r.grad, nw_k.grad),
        ):
            assert gr is not None and gk is not None
            assert_parity(gk.cpu().numpy(), gr.cpu().numpy(), atol=5e-4, rtol=5e-4, label=f"triton_{nm}_prev{use_prev}")
        if use_prev:
            assert ph_r is not None and ph_k is not None and al_r is not None and al_k is not None
            assert ph_r.grad is not None and ph_k.grad is not None
            assert al_r.grad is not None and al_k.grad is not None
            assert_parity(ph_k.grad.cpu().numpy(), ph_r.grad.cpu().numpy(), atol=5e-4, rtol=5e-4, label="triton_dprev")
            assert_parity(al_k.grad.cpu().numpy(), al_r.grad.cpu().numpy(), atol=5e-4, rtol=5e-4, label="triton_dalpha")


def test_flash_rpb_sink_reference_and_triton_parity() -> None:
    """Verify Flash-RPB-Sink NumPy oracle, strict causality, registry lookup, and Triton fwd+bwd+opcheck parity."""
    from model1.kernels import flash_rpb_sink_ref

    rng = np.random.default_rng(2027)
    b_sz, n_heads, n_kv, t_len, head_dim, r_dim, max_rel = 2, 6, 2, 19, 64, 8, 32
    q = rng.standard_normal((b_sz, n_heads, t_len, head_dim)).astype(np.float32) * 0.4
    k = rng.standard_normal((b_sz, n_kv, t_len, head_dim)).astype(np.float32) * 0.4
    v = rng.standard_normal((b_sz, n_kv, t_len, head_dim)).astype(np.float32) * 0.4
    rs = rng.standard_normal((b_sz, n_heads, t_len, r_dim)).astype(np.float32) * 0.2
    rpb_proj = rng.standard_normal((r_dim, max_rel)).astype(np.float32) * 0.2
    sinks = rng.standard_normal((b_sz, n_heads, t_len)).astype(np.float32) * 0.5

    # 1. Registry fallback + exact float64 NumPy oracle + strict causality check
    assert (
        dispatch_kernel("flash_rpb_sink", backend=Backend.CPU, framework=Framework.NUMPY)
        is flash_rpb_sink_ref
    )
    out_ref, lse_ref = flash_rpb_sink_ref(q, k, v, rs, rpb_proj, sinks)
    k_fut, v_fut = k.copy(), v.copy()
    k_fut[:, :, 10:, :] += 5.0
    v_fut[:, :, 10:, :] -= 5.0
    out_fut, lse_fut = flash_rpb_sink_ref(q, k_fut, v_fut, rs, rpb_proj, sinks)
    assert_parity(out_ref[:, :, :10, :], out_fut[:, :, :10, :], atol=1e-6, rtol=1e-6, label="flash_rpb_sink_causality")
    assert_parity(lse_ref[:, :, :10], lse_fut[:, :, :10], atol=1e-6, rtol=1e-6, label="flash_rpb_sink_lse_causality")

    from model1.kernels.triton._utils import HAS_TORCH, HAS_TRITON

    if not HAS_TORCH:
        return
    import torch

    from model1.kernels.triton import flash_rpb_sink_torch_ref, flash_rpb_sink_triton

    # 2. PyTorch ref matches NumPy float64 oracle
    out_t, lse_t = flash_rpb_sink_torch_ref(
        torch.tensor(q),
        torch.tensor(k),
        torch.tensor(v),
        torch.tensor(rs),
        torch.tensor(rpb_proj),
        torch.tensor(sinks),
    )
    assert_parity(out_t.numpy(), out_ref, atol=1e-5, rtol=1e-5, label="flash_rpb_sink_torch_vs_np")
    assert_parity(lse_t.numpy(), lse_ref, atol=1e-5, rtol=1e-5, label="flash_rpb_sink_lse_torch_vs_np")

    # 3. CUDA + Triton: test Inkling-2 GQA=3, D=128 (both aligned T=128 & non-multiple T=150) + opcheck
    if not (HAS_TRITON and torch.cuda.is_available()):
        return

    dev = torch.device("cuda")
    torch.manual_seed(2027)
    for seq_t in (128, 150):
        qr = (torch.randn(2, 6, seq_t, 128, device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
        kr = (torch.randn(2, 2, seq_t, 128, device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
        vr = (torch.randn(2, 2, seq_t, 128, device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
        rsr = (torch.randn(2, 6, seq_t, 16, device=dev, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
        pr = (torch.randn(16, 256, device=dev, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
        sr = (torch.randn(2, 6, seq_t, device=dev, dtype=torch.bfloat16) * 0.5).requires_grad_(True)

        qk = qr.detach().clone().requires_grad_(True)
        kk = kr.detach().clone().requires_grad_(True)
        vk = vr.detach().clone().requires_grad_(True)
        rsk = rsr.detach().clone().requires_grad_(True)
        pk = pr.detach().clone().requires_grad_(True)
        sk = sr.detach().clone().requires_grad_(True)

        or_, lser = flash_rpb_sink_torch_ref(qr, kr, vr, rsr, pr, sr)
        ok, lsek = flash_rpb_sink_triton(qk, kk, vk, rsk, pk, sk)
        assert_parity(ok.detach().float().cpu().numpy(), or_.detach().float().cpu().numpy(), atol=2e-2, rtol=2e-2, label=f"flash_rpb_out_T{seq_t}")
        assert_parity(lsek.detach().float().cpu().numpy(), lser.detach().float().cpu().numpy(), atol=2e-2, rtol=2e-2, label=f"flash_rpb_lse_T{seq_t}")

        go = torch.randn_like(or_)
        (or_ * go).sum().backward()
        (ok * go).sum().backward()
        for nm, gr, gk in (
            ("dQ", qr.grad, qk.grad),
            ("dK", kr.grad, kk.grad),
            ("dV", vr.grad, vk.grad),
            ("d_rs", rsr.grad, rsk.grad),
            ("d_P", pr.grad, pk.grad),
            ("d_sink", sr.grad, sk.grad),
        ):
            assert gr is not None and gk is not None
            cos = float(torch.nn.functional.cosine_similarity(gr.float().flatten(), gk.float().flatten(), dim=0).item())
            assert cos > 0.999, f"flash_rpb_sink {nm} (T={seq_t}) cosine={cos:.6f} < 0.999"

    torch.library.opcheck(
        torch.ops.model1.flash_rpb_sink_fwd,
        (
            qk.detach().clone().requires_grad_(True),
            kk.detach().clone().requires_grad_(True),
            vk.detach().clone().requires_grad_(True),
            rsk.detach().clone().requires_grad_(True),
            pk.detach().clone().requires_grad_(True),
            sk.detach().clone().requires_grad_(True),
            128**-0.5,
        ),
        test_utils=("test_schema", "test_autograd_registration", "test_faketensor"),
    )


def test_fp8_linear_and_grouped_gemm_cached_triton_parity() -> None:
    """Verify sm_120 single-pass K<=4096 FP8 Linear + pre-quantized FP8 Grouped GEMM SQNR & opcheck."""
    from model1.kernels.triton._utils import HAS_TORCH, HAS_TRITON

    if not HAS_TORCH:
        return
    import torch

    from model1.kernels.triton import (
        fp8_linear_torch_ref,
        fp8_linear_triton,
        grouped_gemm_torch_ref,
        grouped_gemm_triton,
        quantize_moe_weight_fp8_pair,
        quantize_weight_fp8_pair,
    )

    # CPU fallback sanity check
    x_cpu = torch.randn(4, 16)
    w_cpu = torch.randn(8, 16)
    assert_parity(fp8_linear_triton(x_cpu, w_cpu).numpy(), fp8_linear_torch_ref(x_cpu, w_cpu).numpy(), atol=1e-5, rtol=1e-5, label="fp8_lin_cpu")

    if not (HAS_TRITON and torch.cuda.is_available() and hasattr(torch, "float8_e4m3fn")):
        return

    def _sqnr_db(ref: torch.Tensor, got: torch.Tensor) -> float:
        r = ref.float()
        g = got.float()
        sig = float(r.pow(2).sum().item())
        err = float((r - g).pow(2).sum().item())
        return 10.0 * float(np.log10(max(sig, 1e-12) / max(err, 1e-12)))

    dev = torch.device("cuda")
    torch.manual_seed(42)

    # 1. FP8 Linear with K=2304 (exercises single-pass K<=4096 quantizer) + step-cached weights + opcheck
    xr = (torch.randn(256, 2304, device=dev, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    wr = (torch.randn(3072, 2304, device=dev, dtype=torch.bfloat16) * 0.04).requires_grad_(True)
    xk = xr.detach().clone().requires_grad_(True)
    wk = wr.detach().clone().requires_grad_(True)
    cached_lin = quantize_weight_fp8_pair(wk)

    yr = fp8_linear_torch_ref(xr, wr)
    yk = fp8_linear_triton(xk, wk, cached_w=cached_lin)
    assert _sqnr_db(yr, yk) > 25.0, f"fp8_linear cached fwd SQNR={_sqnr_db(yr, yk):.2f} dB"

    gy = torch.randn_like(yr)
    (yr * gy).sum().backward()
    (yk * gy).sum().backward()
    assert xr.grad is not None and xk.grad is not None and wr.grad is not None and wk.grad is not None
    assert _sqnr_db(xr.grad, xk.grad) > 25.0, f"fp8_linear cached dX SQNR={_sqnr_db(xr.grad, xk.grad):.2f} dB"
    assert _sqnr_db(wr.grad, wk.grad) > 24.0, f"fp8_linear cached dW SQNR={_sqnr_db(wr.grad, wk.grad):.2f} dB"

    torch.library.opcheck(
        torch.ops.model1.fp8_linear_cached_fwd,
        (xk.detach().clone().requires_grad_(True), wk.detach().clone().requires_grad_(True), *cached_lin),
        test_utils=("test_autograd_registration", "test_faketensor"),
    )

    # 2. Pre-quantized sm_120 FP8 Grouped GEMM (with an empty expert slice!) + dX + dW + opcheck
    e_cnt, k_dim, n_dim = 8, 512, 384
    counts = torch.tensor([128, 0, 192, 64, 256, 0, 96, 160], device=dev, dtype=torch.int32)
    offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
    m_tot = int(offs[-1].item())

    gxr = (torch.randn(m_tot, k_dim, device=dev, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    gwr_nk = (torch.randn(e_cnt, n_dim, k_dim, device=dev, dtype=torch.bfloat16) * 0.04).requires_grad_(True)
    gxk = gxr.detach().clone().requires_grad_(True)
    gwk_nk = gwr_nk.detach().clone().requires_grad_(True)
    cached_moe = quantize_moe_weight_fp8_pair(gwk_nk)

    gyr = grouped_gemm_torch_ref(gxr, gwr_nk.transpose(-2, -1), offs)
    gyk = grouped_gemm_triton(gxk, gwk_nk.transpose(-2, -1), offs, use_fp8=True, cached_w=cached_moe)
    assert _sqnr_db(gyr, gyk) > 25.0, f"grouped_gemm fp8 fwd SQNR={_sqnr_db(gyr, gyk):.2f} dB"

    ggy = torch.randn_like(gyr)
    (gyr * ggy).sum().backward()
    (gyk * ggy).sum().backward()
    assert gxr.grad is not None and gxk.grad is not None and gwr_nk.grad is not None and gwk_nk.grad is not None
    assert _sqnr_db(gxr.grad, gxk.grad) > 25.0, f"grouped_gemm fp8 dX SQNR={_sqnr_db(gxr.grad, gxk.grad):.2f} dB"
    assert _sqnr_db(gwr_nk.grad, gwk_nk.grad) > 23.0, f"grouped_gemm fp8 dW SQNR={_sqnr_db(gwr_nk.grad, gwk_nk.grad):.2f} dB"
    # Empty experts (1 and 5) must have exact zero dW!
    assert float(gwk_nk.grad[1].abs().max().item()) == 0.0
    assert float(gwk_nk.grad[5].abs().max().item()) == 0.0

    torch.library.opcheck(
        torch.ops.model1.grouped_gemm_fp8_cached_fwd,
        (
            gxk.detach().clone().requires_grad_(True),
            gwk_nk.detach().clone().transpose(-2, -1).requires_grad_(True),
            offs,
            *cached_moe,
        ),
        test_utils=("test_autograd_registration", "test_faketensor"),
    )

    # 3. Fused QKV+Og / Q+Og FP8 linear + Fused Top-K Gather Hybrid FP8 Grouped GEMM + ShortConv 4-tap!
    from model1.kernels import short_conv_4tap_ref
    from model1.kernels.triton import (
        fp8_linear_pair_triton,
        fp8_linear_qkvg_triton,
        grouped_gemm_gather_triton,
        quantize_weight_fp8_cat_pair,
        short_conv_4tap_torch_ref,
        short_conv_4tap_triton,
    )

    # 3a. ShortConv 4-tap: NumPy oracle, causality, Torch ref, Triton fwd+bwd+opcheck
    rng_sc = np.random.default_rng(707)
    sc_x = rng_sc.standard_normal((2, 75, 128)).astype(np.float32) * 0.4
    sc_w = rng_sc.standard_normal((128, 1, 4)).astype(np.float32) * 0.2
    sc_ref = short_conv_4tap_ref(sc_x, sc_w)
    assert dispatch_kernel("short_conv_4tap", backend=Backend.CPU, framework=Framework.NUMPY) is short_conv_4tap_ref
    sc_xr = torch.tensor(sc_x, device=dev, dtype=torch.bfloat16, requires_grad=True)
    sc_wr = torch.tensor(sc_w, device=dev, dtype=torch.bfloat16, requires_grad=True)
    sc_xk = sc_xr.detach().clone().requires_grad_(True)
    sc_wk = sc_wr.detach().clone().requires_grad_(True)
    sc_yr = short_conv_4tap_torch_ref(sc_xr, sc_wr)
    sc_yk = short_conv_4tap_triton(sc_xk, sc_wk)
    assert_parity(sc_yk.detach().float().cpu().numpy(), sc_ref, atol=2e-2, rtol=2e-2, label="short_conv_4tap_fwd")
    sc_gy = torch.randn_like(sc_yr)
    (sc_yr * sc_gy).sum().backward()
    (sc_yk * sc_gy).sum().backward()
    assert sc_xr.grad is not None and sc_xk.grad is not None and sc_wr.grad is not None and sc_wk.grad is not None
    assert_parity(sc_xk.grad.float().cpu().numpy(), sc_xr.grad.float().cpu().numpy(), atol=2e-2, rtol=2e-2, label="short_conv_4tap_dx")
    assert_parity(sc_wk.grad.float().cpu().numpy(), sc_wr.grad.float().cpu().numpy(), atol=5e-2, rtol=5e-2, label="short_conv_4tap_dw")
    torch.library.opcheck(
        torch.ops.model1.short_conv_4tap_fwd,
        (sc_xk.detach().clone().requires_grad_(True), sc_wk.detach().clone().requires_grad_(True)),
        test_utils=("test_schema", "test_autograd_registration", "test_faketensor"),
    )

    # 3b. Fused 4-way QKV+Og and 2-way Q+Og FP8 Linear SQNR + opcheck
    xm = (torch.randn(2, 64, 512, device=dev, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    wq = (torch.randn(256, 512, device=dev, dtype=torch.bfloat16) * 0.04).requires_grad_(True)
    wk_ = (torch.randn(128, 512, device=dev, dtype=torch.bfloat16) * 0.04).requires_grad_(True)
    wv = (torch.randn(128, 512, device=dev, dtype=torch.bfloat16) * 0.04).requires_grad_(True)
    wog = (torch.randn(256, 512, device=dev, dtype=torch.bfloat16) * 0.04).requires_grad_(True)
    xm_k = xm.detach().clone().requires_grad_(True)
    wq_k = wq.detach().clone().requires_grad_(True)
    wk_k = wk_.detach().clone().requires_grad_(True)
    wv_k = wv.detach().clone().requires_grad_(True)
    wog_k = wog.detach().clone().requires_grad_(True)
    c_qkvg = quantize_weight_fp8_cat_pair((wq_k, wk_k, wv_k, wog_k))
    outs_r = (
        torch.nn.functional.linear(xm, wq),
        torch.nn.functional.linear(xm, wk_),
        torch.nn.functional.linear(xm, wv),
        torch.nn.functional.linear(xm, wog),
    )
    outs_k = fp8_linear_qkvg_triton(xm_k, wq_k, wk_k, wv_k, wog_k, cached_w=c_qkvg)
    for idx_o in range(4):
        assert _sqnr_db(outs_r[idx_o], outs_k[idx_o]) > 25.0
    gs = [torch.randn_like(o) for o in outs_r]
    sum((o * g).sum() for o, g in zip(outs_r, gs, strict=True)).backward()
    sum((o * g).sum() for o, g in zip(outs_k, gs, strict=True)).backward()
    assert xm.grad is not None and xm_k.grad is not None
    assert _sqnr_db(xm.grad, xm_k.grad) > 25.0
    for pr, pk in ((wq, wq_k), (wk_, wk_k), (wv, wv_k), (wog, wog_k)):
        assert pr.grad is not None and pk.grad is not None
        assert _sqnr_db(pr.grad, pk.grad) > 24.0

    # Pair Q+Og smoke check
    c_pair = quantize_weight_fp8_cat_pair((wq_k, wog_k))
    p0, p1 = fp8_linear_pair_triton(xm_k.detach(), wq_k.detach(), wog_k.detach(), cached_w=c_pair)
    assert _sqnr_db(outs_r[0], p0) > 25.0 and _sqnr_db(outs_r[3], p1) > 25.0

    # 3c. Fused Top-K Gather + Hybrid FP8 Grouped GEMM (zero x_g saved!) SQNR & exact d_hs/dW parity
    t_tok, top_k_g = 128, 4
    e_ids = torch.randint(0, e_cnt, (t_tok, top_k_g), device=dev, dtype=torch.int64)
    e_ids_sorted, perm_g = torch.sort(e_ids.reshape(-1))
    gidx_g = perm_g // top_k_g
    invp_g = torch.empty_like(perm_g)
    invp_g[perm_g] = torch.arange(perm_g.size(0), device=dev)
    invp_2d = invp_g.view(t_tok, top_k_g)
    offs_g = torch.cumsum(torch.histc(e_ids_sorted.int(), bins=e_cnt, min=0, max=e_cnt - 1), dim=0, dtype=torch.int32)

    hs_r = (torch.randn(t_tok, k_dim, device=dev, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    wg_r = (torch.randn(e_cnt, n_dim, k_dim, device=dev, dtype=torch.bfloat16) * 0.04).requires_grad_(True)
    hs_k = hs_r.detach().clone().requires_grad_(True)
    wg_k = wg_r.detach().clone().requires_grad_(True)
    c_moeg = quantize_moe_weight_fp8_pair(wg_k)

    yg_r = grouped_gemm_torch_ref(hs_r[gidx_g], wg_r.transpose(-2, -1), offs_g)
    yg_k = grouped_gemm_gather_triton(hs_k, gidx_g, invp_2d, wg_k.transpose(-2, -1), offs_g, use_fp8=True, cached_w=c_moeg)
    assert _sqnr_db(yg_r, yg_k) > 25.0
    gyg = torch.randn_like(yg_r)
    (yg_r * gyg).sum().backward()
    (yg_k * gyg).sum().backward()
    assert hs_r.grad is not None and hs_k.grad is not None and wg_r.grad is not None and wg_k.grad is not None
    assert _sqnr_db(hs_r.grad, hs_k.grad) > 25.0
    assert _sqnr_db(wg_r.grad, wg_k.grad) > 35.0  # Direct BF16 dW has near-exact SQNR!
    torch.library.opcheck(
        torch.ops.model1.grouped_gemm_fp8_gather_fwd,
        (
            hs_k.detach().clone().requires_grad_(True),
            gidx_g,
            invp_2d,
            wg_k.detach().clone().transpose(-2, -1).requires_grad_(True),
            offs_g,
            *c_moeg,
        ),
        test_utils=("test_autograd_registration", "test_faketensor"),
    )


def test_multi_query_block_attn_res_reference_and_triton_parity() -> None:
    """Verify Multi-Query Block/Message AttnRes NumPy oracle, registry dispatch, and Triton fwd+bwd+opcheck parity."""
    from model1.kernels import multi_query_block_attn_res_ref

    rng = np.random.default_rng(808)
    nb_np = rng.standard_normal((2, 17, 4, 128)).astype(np.float32) * 0.5
    ph_np = rng.standard_normal((2, 17, 128)).astype(np.float32) * 0.5
    q_np = rng.standard_normal((4, 128)).astype(np.float32) * 0.2

    assert (
        dispatch_kernel("multi_query_block_attn_res", backend=Backend.CPU, framework=Framework.NUMPY)
        is multi_query_block_attn_res_ref
    )
    out_ref = multi_query_block_attn_res_ref(nb_np, ph_np, q_np, eps=1e-6)

    from model1.kernels.triton._utils import HAS_TORCH, HAS_TRITON

    if not HAS_TORCH:
        return
    import torch

    from model1.kernels.triton import (
        multi_query_block_attn_res_torch_ref,
        multi_query_block_attn_res_triton,
    )

    out_t = multi_query_block_attn_res_torch_ref(
        torch.tensor(nb_np), torch.tensor(ph_np), torch.tensor(q_np), eps=1e-6
    )
    assert_parity(out_t.numpy(), out_ref, atol=1e-5, rtol=1e-5, label="mq_bar_torch_vs_np")

    if not (HAS_TRITON and torch.cuda.is_available()):
        return

    dev = torch.device("cuda")
    torch.manual_seed(808)
    for s_nb, q_cnt in ((1, 1), (4, 3), (6, 4)):
        nbr = (torch.randn(2, 64, s_nb, 256, device=dev, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        phr = (torch.randn(2, 64, 256, device=dev, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        qr = (torch.randn(q_cnt, 256, device=dev, dtype=torch.bfloat16) * 0.2).requires_grad_(True)

        nbk = nbr.detach().clone().requires_grad_(True)
        phk = phr.detach().clone().requires_grad_(True)
        qk = qr.detach().clone().requires_grad_(True)

        yr = multi_query_block_attn_res_torch_ref(nbr, phr, qr, eps=1e-6)
        yk = multi_query_block_attn_res_triton(nbk, phk, qk, eps=1e-6)
        assert_parity(yk.detach().float().cpu().numpy(), yr.detach().float().cpu().numpy(), atol=2e-2, rtol=2e-2, label=f"mq_bar_fwd_s{s_nb}_q{q_cnt}")

        gy = torch.randn_like(yr)
        (yr * gy).sum().backward()
        (yk * gy).sum().backward()
        for nm, gr, gk in (("d_nb", nbr.grad, nbk.grad), ("d_ph", phr.grad, phk.grad), ("d_q", qr.grad, qk.grad)):
            assert gr is not None and gk is not None
            cos = float(torch.nn.functional.cosine_similarity(gr.float().flatten(), gk.float().flatten(), dim=0).item())
            assert cos > 0.999, f"mq_bar {nm} (s={s_nb}, q={q_cnt}) cos={cos:.6f} < 0.999"

    torch.library.opcheck(
        torch.ops.model1.mq_bar_fwd,
        (
            nbk.detach().clone().requires_grad_(True),
            phk.detach().clone().requires_grad_(True),
            qk.detach().clone().requires_grad_(True),
            1e-6,
        ),
        test_utils=("test_schema", "test_autograd_registration", "test_faketensor"),
    )


def test_nvfp4_linear_and_moe_reference_and_triton_parity() -> None:
    """Verify NVFP4 dense + MoE NumPy oracles, registry dispatch, and Blackwell sm_120 SQNR + opcheck parity."""
    from model1.kernels import grouped_gemm_nvfp4_gather_ref, nvfp4_linear_ref

    rng = np.random.default_rng(909)
    x_np = rng.standard_normal((16, 32)).astype(np.float32) * 0.5
    w_np = rng.standard_normal((48, 32)).astype(np.float32) * 0.1
    assert dispatch_kernel("nvfp4_linear", backend=Backend.CPU, framework=Framework.NUMPY) is nvfp4_linear_ref
    assert (
        dispatch_kernel("grouped_gemm_nvfp4_gather", backend=Backend.CPU, framework=Framework.NUMPY)
        is grouped_gemm_nvfp4_gather_ref
    )
    y_np = nvfp4_linear_ref(x_np, w_np)
    assert_parity(y_np, x_np @ w_np.T, atol=1e-5, rtol=1e-5, label="nvfp4_linear_np")

    # CPU NumPy oracle for gather grouped GEMM
    xu_np = rng.standard_normal((8, 32)).astype(np.float32)
    gidx_np = np.array([0, 2, 1, 3, 4, 5, 6, 7], dtype=np.int64)
    we_np = rng.standard_normal((2, 32, 16)).astype(np.float32) * 0.1
    offs_np = np.array([4, 8], dtype=np.int32)
    yg_np = grouped_gemm_nvfp4_gather_ref(xu_np, gidx_np, gidx_np.reshape(8, 1), we_np, offs_np)
    assert yg_np.shape == (8, 16)

    from model1.kernels.triton._utils import HAS_TORCH, HAS_TRITON

    if not HAS_TORCH:
        return
    import torch

    from model1.kernels.triton import (
        grouped_gemm_nvfp4_gather_triton,
        grouped_gemm_nvfp4_swiglu_down_triton,
        grouped_gemm_torch_ref,
        has_blackwell_nvfp4,
        nvfp4_linear_pair_triton,
        nvfp4_linear_qkvg_triton,
        nvfp4_linear_triton,
        quantize_moe_weight_nvfp4_2d_pair,
        quantize_weight_nvfp4_2d_cat_pair,
        quantize_weight_nvfp4_2d_pair,
    )

    if not (HAS_TRITON and has_blackwell_nvfp4()):
        return

    def _sqnr_db(ref: torch.Tensor, est: torch.Tensor) -> float:
        r = ref.float()
        e = est.float()
        err = float(((r - e) ** 2).sum().item())
        return 200.0 if err <= 0.0 else float(10.0 * np.log10(max(float((r * r).sum().item()), 1e-30) / err))

    dev = torch.device("cuda")
    torch.manual_seed(909)
    m_dim, k_dim, n_dim = 256, 256, 384

    # 1. Single NVFP4 linear (both dw_precision="nvfp4" with RHT+SR and dw_precision="fp8") + in-place cache refresh
    xr = (torch.randn(m_dim, k_dim, device=dev, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    wr = (torch.randn(n_dim, k_dim, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    yr = torch.nn.functional.linear(xr, wr)
    gy = torch.randn_like(yr) * 0.01
    (yr * gy).sum().backward()
    assert xr.grad is not None and wr.grad is not None

    for dw_prec, min_dw_sqnr in (("nvfp4", 13.0), ("fp8", 24.0)):
        xk = xr.detach().clone().requires_grad_(True)
        wk = wr.detach().clone().requires_grad_(True)
        cw = quantize_weight_nvfp4_2d_pair(wk)
        # Verify strictly in-place refresh preserves exact tensors
        quantize_weight_nvfp4_2d_pair(wk, out=cw)
        yk = nvfp4_linear_triton(xk, wk, cached_w=cw, dw_precision=dw_prec, use_rht=True)
        assert _sqnr_db(yr, yk) > 15.0
        (yk * gy).sum().backward()
        assert xk.grad is not None and wk.grad is not None
        assert _sqnr_db(xr.grad, xk.grad) > 13.5
        assert _sqnr_db(wr.grad, wk.grad) > min_dw_sqnr

    torch.library.opcheck(
        torch.ops.model1.nvfp4_linear_cached_fwd,
        (xr.detach().clone().requires_grad_(True), wr.detach().clone().requires_grad_(True), *cw, True, True),
        test_utils=("test_autograd_registration", "test_faketensor"),
    )

    # 2. Fused 4-way QKV+Og and 2-way pair NVFP4 linear
    wq = (torch.randn(256, k_dim, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    wk_ = (torch.randn(128, k_dim, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    wv = (torch.randn(128, k_dim, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    wog = (torch.randn(256, k_dim, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    xm = (torch.randn(2, 128, k_dim, device=dev, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    xm_k = xm.detach().clone().requires_grad_(True)
    wq_k = wq.detach().clone().requires_grad_(True)
    wk_k = wk_.detach().clone().requires_grad_(True)
    wv_k = wv.detach().clone().requires_grad_(True)
    wog_k = wog.detach().clone().requires_grad_(True)
    c_qkvg = quantize_weight_nvfp4_2d_cat_pair((wq_k, wk_k, wv_k, wog_k))
    outs_r = (
        torch.nn.functional.linear(xm, wq),
        torch.nn.functional.linear(xm, wk_),
        torch.nn.functional.linear(xm, wv),
        torch.nn.functional.linear(xm, wog),
    )
    outs_k = nvfp4_linear_qkvg_triton(xm_k, wq_k, wk_k, wv_k, wog_k, cached_w=c_qkvg, dw_precision="fp8")
    for idx_o in range(4):
        assert _sqnr_db(outs_r[idx_o], outs_k[idx_o]) > 15.0
    gs = [torch.randn_like(o) * 0.01 for o in outs_r]
    sum((o * g).sum() for o, g in zip(outs_r, gs, strict=True)).backward()
    sum((o * g).sum() for o, g in zip(outs_k, gs, strict=True)).backward()
    assert xm.grad is not None and xm_k.grad is not None
    assert _sqnr_db(xm.grad, xm_k.grad) > 13.5
    for pr, pk in ((wq, wq_k), (wk_, wk_k), (wv, wv_k), (wog, wog_k)):
        assert pr.grad is not None and pk.grad is not None
        assert _sqnr_db(pr.grad, pk.grad) > 24.0

    c_pair = quantize_weight_nvfp4_2d_cat_pair((wq_k, wog_k))
    p0, p1 = nvfp4_linear_pair_triton(xm_k.detach(), wq_k.detach(), wog_k.detach(), cached_w=c_pair)
    assert _sqnr_db(outs_r[0], p0) > 15.0 and _sqnr_db(outs_r[3], p1) > 15.0

    # 3. Fused Top-K Gather NVFP4 MoE gate_up + Super-Fused SoftcappedSwiGLU -> NVFP4 -> down_proj (exact BF16 dW!)
    e_cnt, t_tok, top_k_g, d_ff = 4, 128, 4, 128
    e_ids = torch.randint(0, e_cnt, (t_tok, top_k_g), device=dev, dtype=torch.int64)
    e_ids_sorted, perm_g = torch.sort(e_ids.reshape(-1))
    gidx_g = perm_g // top_k_g
    invp_g = torch.empty_like(perm_g)
    invp_g[perm_g] = torch.arange(perm_g.size(0), device=dev)
    invp_2d = invp_g.view(t_tok, top_k_g)
    offs_g = torch.cumsum(torch.histc(e_ids_sorted.int(), bins=e_cnt, min=0, max=e_cnt - 1), dim=0, dtype=torch.int32)

    hs_r = (torch.randn(t_tok, k_dim, device=dev, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    wgu_r = (torch.randn(e_cnt, 2 * d_ff, k_dim, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    wdn_r = (torch.randn(e_cnt, k_dim, d_ff, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    hs_k = hs_r.detach().clone().requires_grad_(True)
    wgu_k = wgu_r.detach().clone().requires_grad_(True)
    wdn_k = wdn_r.detach().clone().requires_grad_(True)

    c_gu = quantize_moe_weight_nvfp4_2d_pair(wgu_k.transpose(-2, -1))
    c_dn = quantize_moe_weight_nvfp4_2d_pair(wdn_k.transpose(-2, -1))
    quantize_moe_weight_nvfp4_2d_pair(wgu_k.transpose(-2, -1), out=c_gu)

    # Exact Inkling-2 SoftcappedSwiGLU reference (gate_softcap=4.0, up_softcap=25.0)
    gu_r = grouped_gemm_torch_ref(hs_r[gidx_g], wgu_r.transpose(-2, -1), offs_g)
    g_p, u_p = gu_r.chunk(2, dim=-1)
    act_r = ((4.0 * torch.tanh(g_p.float() / 4.0)) * torch.sigmoid(g_p.float()) * (25.0 * torch.tanh(u_p.float() / 25.0))).to(torch.bfloat16)
    dn_r = grouped_gemm_torch_ref(act_r, wdn_r.transpose(-2, -1), offs_g)

    gu_k = grouped_gemm_nvfp4_gather_triton(hs_k, gidx_g, invp_2d, wgu_k.transpose(-2, -1), offs_g, cached_w=c_gu)
    # Standalone SwiGLU->NVFP4->down fwd + exact BF16 dW parity (exact gu_r input)
    gu_solo_r = gu_r.detach().clone().requires_grad_(True)
    wdn_solo_r = wdn_r.detach().clone().requires_grad_(True)
    gu_solo_k = gu_r.detach().clone().requires_grad_(True)
    wdn_solo_k = wdn_r.detach().clone().requires_grad_(True)
    gp_s, up_s = gu_solo_r.chunk(2, dim=-1)
    act_sr = ((4.0 * torch.tanh(gp_s.float() / 4.0)) * torch.sigmoid(gp_s.float()) * (25.0 * torch.tanh(up_s.float() / 25.0))).to(torch.bfloat16)
    dn_solo_r = grouped_gemm_torch_ref(act_sr, wdn_solo_r.transpose(-2, -1), offs_g)
    dn_solo = grouped_gemm_nvfp4_swiglu_down_triton(
        gu_solo_k, wdn_solo_k.transpose(-2, -1), offs_g, cached_w=c_dn, gate_softcap=4.0, up_softcap=25.0
    )
    assert _sqnr_db(dn_solo_r, dn_solo) > 15.0
    gdn_s = torch.randn_like(dn_solo_r) * 0.01
    (dn_solo_r * gdn_s).sum().backward()
    (dn_solo * gdn_s).sum().backward()
    assert gu_solo_r.grad is not None and gu_solo_k.grad is not None
    assert wdn_solo_r.grad is not None and wdn_solo_k.grad is not None
    assert _sqnr_db(gu_solo_r.grad, gu_solo_k.grad) > 13.5
    assert _sqnr_db(wdn_solo_r.grad, wdn_solo_k.grad) > 35.0  # Exact BF16 direct dW!
    # Standalone gate_up backward d_hs parity (1-stage 4-bit GEMM + SR)
    hs_s = hs_r.detach().clone().requires_grad_(True)
    wgu_s = wgu_r.detach().clone().requires_grad_(True)
    hs_sr = hs_r.detach().clone().requires_grad_(True)
    wgu_sr = wgu_r.detach().clone().requires_grad_(True)
    gu_sr = grouped_gemm_torch_ref(hs_sr[gidx_g], wgu_sr.transpose(-2, -1), offs_g)
    gu_sk = grouped_gemm_nvfp4_gather_triton(hs_s, gidx_g, invp_2d, wgu_s.transpose(-2, -1), offs_g, cached_w=c_gu)
    ggu = torch.randn_like(gu_sr) * 0.01
    (gu_sr * ggu).sum().backward()
    (gu_sk * ggu).sum().backward()
    assert hs_sr.grad is not None and hs_s.grad is not None
    assert wgu_sr.grad is not None and wgu_s.grad is not None
    assert _sqnr_db(hs_sr.grad, hs_s.grad) > 13.5
    assert _sqnr_db(wgu_sr.grad, wgu_s.grad) > 35.0  # Exact BF16 gather-direct dW!

    # End-to-end chained gate_up + SwiGLU->NVFP4->down fwd + bwd parity (4 chained 4-bit GEMMs through quadratic SwiGLU)
    dn_k = grouped_gemm_nvfp4_swiglu_down_triton(
        gu_k, wdn_k.transpose(-2, -1), offs_g, cached_w=c_dn, gate_softcap=4.0, up_softcap=25.0
    )
    assert _sqnr_db(gu_r, gu_k) > 14.5
    assert _sqnr_db(dn_r, dn_k) > 11.5
    gdn = torch.randn_like(dn_r) * 0.01
    (dn_r * gdn).sum().backward()
    (dn_k * gdn).sum().backward()
    assert hs_r.grad is not None and hs_k.grad is not None
    assert wgu_r.grad is not None and wgu_k.grad is not None
    assert wdn_r.grad is not None and wdn_k.grad is not None
    assert _sqnr_db(hs_r.grad, hs_k.grad) > 9.5
    assert _sqnr_db(wdn_r.grad, wdn_k.grad) > 12.0
    assert _sqnr_db(wgu_r.grad, wgu_k.grad) > 10.5

    torch.library.opcheck(
        torch.ops.model1.grouped_gemm_nvfp4_gather_fwd,
        (
            hs_k.detach().clone().requires_grad_(True),
            gidx_g,
            invp_2d,
            wgu_k.detach().clone().transpose(-2, -1).requires_grad_(True),
            offs_g,
            *c_gu,
        ),
        test_utils=("test_autograd_registration", "test_faketensor"),
    )
    torch.library.opcheck(
        torch.ops.model1.grouped_gemm_nvfp4_swiglu_down_fwd,
        (
            gu_k.detach().clone().requires_grad_(True),
            wdn_k.detach().clone().transpose(-2, -1).requires_grad_(True),
            offs_g,
            *c_dn,
            4.0,
            25.0,
        ),
        test_utils=("test_autograd_registration", "test_faketensor"),
    )

    # 4. Hybrid FP8(fwd+dX) + Exact BF16(dW) with non-16-aligned N (e.g. 200,058 LMHead -> padded to 16)
    from model1.kernels.triton import fp8_linear_hybrid_dw_triton, quantize_weight_fp8_pair

    w_unaligned = (torch.randn(394, k_dim, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    x_ua = (torch.randn(m_dim, k_dim, device=dev, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    w_ua_k = w_unaligned.detach().clone().requires_grad_(True)
    x_ua_k = x_ua.detach().clone().requires_grad_(True)
    cw_ua = quantize_weight_fp8_pair(w_ua_k)
    quantize_weight_fp8_pair(w_ua_k, out=cw_ua)
    y_ua_r = torch.nn.functional.linear(x_ua, w_unaligned)
    y_ua_k_pad = fp8_linear_hybrid_dw_triton(x_ua_k, w_ua_k, cached_w=cw_ua)
    assert y_ua_k_pad.shape == (m_dim, 400)
    y_ua_k = y_ua_k_pad[:, :394]
    assert _sqnr_db(y_ua_r, y_ua_k) > 25.0
    g_ua = torch.randn_like(y_ua_r) * 0.01
    (y_ua_r * g_ua).sum().backward()
    g_ua_pad = torch.nn.functional.pad(g_ua, (0, 6))
    (y_ua_k_pad * g_ua_pad).sum().backward()
    assert x_ua.grad is not None and x_ua_k.grad is not None
    assert w_unaligned.grad is not None and w_ua_k.grad is not None
    assert _sqnr_db(x_ua.grad, x_ua_k.grad) > 25.0
    assert _sqnr_db(w_unaligned.grad, w_ua_k.grad) > 35.0  # Exact BF16 dW!
    torch.library.opcheck(
        torch.ops.model1.fp8_linear_hybrid_dw_fwd,
        (x_ua.detach().clone().requires_grad_(True), w_ua_k.detach().clone().requires_grad_(True), *cw_ua),
        test_utils=("test_autograd_registration", "test_faketensor"),
    )


def test_softcap_lse_gather_and_strided_rpb_and_large_symm_gram() -> None:
    """Verify NumPy + Blackwell Triton parity & opcheck for softcap_lse_gather, strided RPB, and M=2304 Gram."""
    from model1.kernels import dispatch_kernel, softcap_lse_gather_ref

    rng = np.random.default_rng(777)
    logits_np = rng.standard_normal((2, 16, 40)).astype(np.float32) * 8.0
    targets_np = rng.integers(0, 34, size=(2, 15), dtype=np.int64)
    assert dispatch_kernel("softcap_lse_gather", backend=Backend.CPU, framework=Framework.NUMPY) is softcap_lse_gather_ref
    lse_np, zy_np = softcap_lse_gather_ref(logits_np, targets_np, softcap=30.0, n_valid_vocab=34)
    assert lse_np.shape == (2, 15) and zy_np.shape == (2, 15)
    u_ref = 30.0 * np.tanh(logits_np[:, :15, :34].astype(np.float64) / 30.0)
    m_ref = np.max(u_ref, axis=-1, keepdims=True)
    lse_chk = (m_ref.squeeze(-1) + np.log(np.sum(np.exp(u_ref - m_ref), axis=-1))).astype(np.float32)
    assert_parity(lse_np, lse_chk, atol=1e-5, rtol=1e-5, label="softcap_lse_np")

    from model1.kernels.triton._utils import HAS_TORCH, HAS_TRITON

    if not HAS_TORCH:
        return
    import torch

    from model1.kernels.triton import (
        flash_rpb_sink_torch_ref,
        flash_rpb_sink_triton,
        fused_softcap_lse_gather_torch_ref,
        fused_softcap_lse_gather_triton,
        symm_poly_gram_triton,
        symm_xxt_triton,
    )

    if not (HAS_TRITON and torch.cuda.is_available()):
        return

    dev = torch.device("cuda")
    torch.manual_seed(777)

    # 1. Fused Softcap + LSE + Target Gather (padded T=16->15, padded V=8208->8198, exact BF16 bwd + zero pad grads!)
    x_r = (torch.randn(2, 16, 8208, device=dev, dtype=torch.bfloat16) * 12.0).requires_grad_(True)
    x_k = x_r.detach().clone().requires_grad_(True)
    y_t = torch.randint(0, 8198, (2, 15), device=dev, dtype=torch.long)
    lse_r, zy_r = fused_softcap_lse_gather_torch_ref(x_r, y_t, softcap=30.0, n_valid_vocab=8198)
    lse_k, zy_k = fused_softcap_lse_gather_triton(x_k, y_t, softcap=30.0, n_valid_vocab=8198)
    assert_parity(lse_k.detach().cpu().numpy(), lse_r.detach().cpu().numpy(), atol=5e-3, rtol=1e-3, label="softcap_lse_fwd")
    assert_parity(zy_k.detach().cpu().numpy(), zy_r.detach().cpu().numpy(), atol=5e-3, rtol=1e-3, label="softcap_zy_fwd")

    g_lse = torch.randn_like(lse_r) * 0.2
    g_zy = torch.randn_like(zy_r) * 0.2
    (lse_r * g_lse + zy_r * g_zy).sum().backward()
    (lse_k * g_lse + zy_k * g_zy).sum().backward()
    assert x_r.grad is not None and x_k.grad is not None
    assert float(x_k.grad[:, 15:, :].abs().max().item()) == 0.0
    assert float(x_k.grad[:, :, 8198:].abs().max().item()) == 0.0
    assert_parity(x_k.grad.float().cpu().numpy(), x_r.grad.float().cpu().numpy(), atol=5e-3, rtol=2e-2, label="softcap_lse_bwd")
    torch.library.opcheck(
        torch.ops.model1.softcap_lse_gather_fwd,
        (x_r.detach().clone().requires_grad_(True), y_t, 30.0, 8198),
        test_utils=("test_autograd_registration", "test_faketensor"),
    )

    # 2. Zero-copy strided [B, T, H, D].transpose(1, 2) Flash-RPB-Sink parity + opcheck!
    q_base = (torch.randn(2, 128, 12, 64, device=dev, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    k_base = (torch.randn(2, 128, 4, 64, device=dev, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    v_base = (torch.randn(2, 128, 4, 64, device=dev, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    rs_base = (torch.randn(2, 128, 12, 16, device=dev, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    proj_r = (torch.randn(16, 128, device=dev, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    sinks_base = (torch.randn(2, 128, 12, device=dev, dtype=torch.bfloat16) * 0.2).requires_grad_(True)

    q_k = q_base.detach().clone().requires_grad_(True)
    k_k = k_base.detach().clone().requires_grad_(True)
    v_k = v_base.detach().clone().requires_grad_(True)
    rs_k = rs_base.detach().clone().requires_grad_(True)
    proj_k = proj_r.detach().clone().requires_grad_(True)
    sinks_k = sinks_base.detach().clone().requires_grad_(True)

    o_r, l_r = flash_rpb_sink_torch_ref(
        q_base.transpose(1, 2),
        k_base.transpose(1, 2),
        v_base.transpose(1, 2),
        rs_base.transpose(1, 2),
        proj_r,
        sinks_base.transpose(1, 2),
    )
    o_k, l_k = flash_rpb_sink_triton(
        q_k.transpose(1, 2),
        k_k.transpose(1, 2),
        v_k.transpose(1, 2),
        rs_k.transpose(1, 2),
        proj_k,
        sinks_k.transpose(1, 2),
    )
    assert o_k.stride() == q_k.transpose(1, 2).stride()
    assert_parity(o_k.float().detach().cpu().numpy(), o_r.float().detach().cpu().numpy(), atol=2e-2, rtol=2e-2, label="rpb_strided_o")
    assert_parity(l_k.float().detach().cpu().numpy(), l_r.float().detach().cpu().numpy(), atol=2e-2, rtol=2e-2, label="rpb_strided_lse")
    go = torch.randn_like(o_r) * 0.1
    (o_r * go).sum().backward()
    (o_k * go).sum().backward()
    for name_g, pr, pk in (
        ("q", q_base, q_k),
        ("k", k_base, k_k),
        ("v", v_base, v_k),
        ("rs", rs_base, rs_k),
        ("proj", proj_r, proj_k),
        ("sinks", sinks_base, sinks_k),
    ):
        assert pr.grad is not None and pk.grad is not None
        assert_parity(pk.grad.float().cpu().numpy(), pr.grad.float().cpu().numpy(), atol=3e-2, rtol=3e-2, label=f"rpb_strided_d{name_g}")
    torch.library.opcheck(
        torch.ops.model1.flash_rpb_sink_fwd,
        (
            q_k.detach().clone().transpose(1, 2).requires_grad_(True),
            k_k.detach().clone().transpose(1, 2).requires_grad_(True),
            v_k.detach().clone().transpose(1, 2).requires_grad_(True),
            rs_k.detach().clone().transpose(1, 2).requires_grad_(True),
            proj_k.detach().clone().requires_grad_(True),
            sinks_k.detach().clone().transpose(1, 2).requires_grad_(True),
            64**-0.5,
        ),
        test_utils=("test_autograd_registration", "test_faketensor"),
    )

    # 3. Extended M=2304 upper-triangular symmetric Gram + fused polynomial (for Inkling-2 dense NorMuon!)
    xg = torch.randn(2, 2304, 3072, device=dev, dtype=torch.bfloat16) * 0.02
    g_ref = torch.bmm(xg, xg.transpose(1, 2))
    g_tri = symm_xxt_triton(xg)
    assert_parity(g_tri.float().cpu().numpy(), g_ref.float().cpu().numpy(), atol=2e-2, rtol=2e-2, label="symm_xxt_2304")
    p_ref = torch.baddbmm(g_ref, g_ref, g_ref, beta=-2.9, alpha=0.55)
    p_tri = symm_poly_gram_triton(g_tri, -2.9, 0.55)
    assert_parity(p_tri.float().cpu().numpy(), p_ref.float().cpu().numpy(), atol=4e-2, rtol=4e-2, label="symm_poly_2304")



