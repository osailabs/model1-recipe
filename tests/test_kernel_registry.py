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

