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
    causal_sdpa_ref,
    check_parity,
    dispatch_kernel,
    fp8_linear_ref,
    grouped_gemm_ref,
    interleaved_rope_ref,
    linear_cross_entropy_ref,
    polar_express_ref,
    quat_swiglu_ref,
    ring_rms_norm_ref,
    rms_norm_ref,
    sigreg_char_fn_ref,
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
    assert dispatch_kernel("quat_swiglu", backend=Backend.CPU, framework=Framework.NUMPY) is quat_swiglu_ref
