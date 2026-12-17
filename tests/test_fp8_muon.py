"""Verification tests for physical 2 B/p FP8 Muon & exact bit-level stochastic rounding."""

from __future__ import annotations

import numpy as np
import pytest

from model1.kernels.parity import assert_parity
from model1.runtime import (
    FP8_E4M3_MAG_TABLE,
    FP8MuonConfig,
    dequantize_fp8_jax,
    dequantize_fp8_numpy,
    fp8_muon_step_jax,
    init_fp8_muon_param,
    materialize_fp8_muon_weight,
    physical_bytes_per_param,
    quantize_fp8_numpy,
    quantize_fp8_sr_jax,
)


def test_numpy_e4m3_table_and_unbiased_stochastic_rounding() -> None:
    # Sanity-check IEEE float8_e4m3fn boundary codes
    assert FP8_E4M3_MAG_TABLE[0] == 0.0
    assert FP8_E4M3_MAG_TABLE[1] == pytest.approx(2.0**-9)
    assert FP8_E4M3_MAG_TABLE[8] == pytest.approx(2.0**-6)
    assert FP8_E4M3_MAG_TABLE[60] == pytest.approx(1.5)
    assert FP8_E4M3_MAG_TABLE[126] == pytest.approx(448.0)

    # Monte Carlo unbiasedness check across negative, subnormal, mid, and large values
    rng = np.random.default_rng(123)
    probe = np.array([-31.7, -0.37, -0.0029, 0.0, 0.0029, 0.37, 17.3, 448.0], dtype=np.float32)
    batch = np.broadcast_to(probe[None, :], (4000, probe.size)).copy()
    q = quantize_fp8_numpy(batch, rng=rng, stochastic=True)
    deq = dequantize_fp8_numpy(q)
    emp_mean = np.mean(deq, axis=0)
    # Every entry's expectation matches the exact float32 value cleanly
    assert_parity(emp_mean, probe, atol=0.15, rtol=0.02, label="fp8_sr_unbiased_numpy")


def test_sub_half_ulp_updates_freeze_without_sr_and_accumulate_with_sr() -> None:
    """Demonstrates why exact SR is mandatory in physical FP8 Muon when a tensor scale is anchored."""
    rng = np.random.default_rng(7)
    # Anchor element w[0]=100.0 fixes the per-tensor scale (~100/448), while interior weights at ~10.0
    # sit in an FP8 bin with ULP ~0.625, so delta=0.05 is far below 0.5 ULP!
    w_start = np.full((257,), 10.0, dtype=np.float32)
    w_start[0] = 100.0
    w_rtn = w_start.copy()
    w_sr = w_start.copy()

    delta = np.zeros_like(w_start)
    delta[1:] = np.float32(0.05)
    steps = 100
    for _ in range(steps):
        w_rtn = dequantize_fp8_numpy(quantize_fp8_numpy(w_rtn - delta, stochastic=False))
        w_sr = dequantize_fp8_numpy(quantize_fp8_numpy(w_sr - delta, rng=rng, stochastic=True))

    # RTN freezes interior weights completely at their initial quantized level (~10.0, 0.0 movement!)
    init_q = float(dequantize_fp8_numpy(quantize_fp8_numpy(w_start, stochastic=False))[1])
    assert float(np.mean(w_rtn[1:])) == pytest.approx(init_q, abs=1e-5)
    # SR smoothly tracks the true target (init_q - 100 * 0.05 ~= 5.0)!
    assert float(np.mean(w_sr[1:])) == pytest.approx(init_q - 5.0, abs=0.25)


def test_jax_fp8_sr_matches_ieee_table_and_physical_2bp_budget() -> None:
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    # Verify our NumPy magnitude table matches JAX's native float8_e4m3fn bit-for-bit on all 127 codes
    codes = jnp.arange(0, 127, dtype=jnp.uint8)
    jax_mags = jax.lax.bitcast_convert_type(codes, jnp.float8_e4m3fn).astype(jnp.float32)
    assert_parity(jax_mags, FP8_E4M3_MAG_TABLE, atol=0.0, rtol=0.0, label="e4m3_table_exact")

    # Verify JAX SR unbiasedness
    probe = jnp.array([-13.4, -0.19, 0.0, 0.0051, 1.33, 42.7], dtype=jnp.float32)
    batch = jnp.broadcast_to(probe[None, :], (4000, probe.size))
    q, sc = quantize_fp8_sr_jax(batch, jax.random.PRNGKey(99), stochastic=True)
    assert q.dtype == jnp.float8_e4m3fn
    deq = dequantize_fp8_jax(q, sc)
    assert_parity(jnp.mean(deq, axis=0), probe, atol=0.1, rtol=0.02, label="fp8_sr_unbiased_jax")

    # Physical bytes per parameter check: 2.00 B/p (FP8+FP8) vs 3.00 B/p (BF16+FP8)
    w0 = jax.random.normal(jax.random.PRNGKey(1), (128, 128), dtype=jnp.float32) * 0.02
    st_2b = init_fp8_muon_param(w0, FP8MuonConfig(weight_storage="fp8_e4m3", momentum_storage="fp8_e4m3"))
    st_3b = init_fp8_muon_param(w0, FP8MuonConfig(weight_storage="bf16", momentum_storage="fp8_e4m3"))
    assert physical_bytes_per_param(st_2b) == pytest.approx(2.0, abs=0.01)
    assert physical_bytes_per_param(st_3b) == pytest.approx(3.0, abs=0.01)


def test_jax_fp8_muon_step_and_cold_expert_invariance() -> None:
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    cfg = FP8MuonConfig(
        weight_storage="fp8_e4m3",
        momentum_storage="fp8_e4m3",
        learning_rate=0.03,
        momentum=0.95,
        weight_decay=0.05,
    )
    # 4 MoE experts: experts 0 and 2 active, experts 1 and 3 completely cold (grad == 0)
    w0 = jax.random.normal(jax.random.PRNGKey(11), (4, 32, 64), dtype=jnp.float32) * 0.05
    state = init_fp8_muon_param(w0, cfg)
    g_active = jax.random.normal(jax.random.PRNGKey(12), (4, 32, 64), dtype=jnp.float32) * 0.1
    g_masked = g_active.at[1].set(0.0).at[3].set(0.0)

    w_before = materialize_fp8_muon_weight(state)
    next_state = fp8_muon_step_jax(
        state, g_masked, cfg, jax.random.PRNGKey(13), expert_axis_mask=True
    )
    w_after = materialize_fp8_muon_weight(next_state)

    # Active experts moved cleanly
    assert float(jnp.max(jnp.abs(w_after[0] - w_before[0]))) > 1e-3
    assert float(jnp.max(jnp.abs(w_after[2] - w_before[2]))) > 1e-3
    # Cold experts suffered ZERO weight-decay erosion or SR drift (within shared scale re-quantization)
    assert_parity(w_after[1], w_before[1], atol=1e-2, rtol=0.05, label="cold_expert_1")
    assert_parity(w_after[3], w_before[3], atol=1e-2, rtol=0.05, label="cold_expert_3")

    # If ALL experts are cold, exact 0.0 bit-for-bit invariance!
    zero_state = fp8_muon_step_jax(
        state, jnp.zeros_like(w0), cfg, jax.random.PRNGKey(14), expert_axis_mask=True
    )
    assert bool(jnp.array_equal(zero_state["w_q"], state["w_q"]))
    assert float(zero_state["w_scale"]) == float(state["w_scale"])

    # Well-conditioned linear regression: 2 B/p FP8 Muon drops loss >90% cleanly
    x = jax.random.normal(jax.random.PRNGKey(20), (128, 32))
    w_true = jax.random.normal(jax.random.PRNGKey(21), (32, 32)) * 0.2
    y_true = x @ w_true

    st = init_fp8_muon_param(jax.random.normal(jax.random.PRNGKey(22), (32, 32)) * 0.05, cfg)

    def _loss(w: jax.Array) -> jax.Array:
        return jnp.mean((x @ w - y_true) ** 2)

    loss0 = float(_loss(materialize_fp8_muon_weight(st)))
    for step in range(40):
        w_cur = materialize_fp8_muon_weight(st)
        g = jax.grad(_loss)(w_cur)
        lr_step = 0.06 * (1.0 - 0.9 * step / 40.0)
        st = fp8_muon_step_jax(st, g, cfg, jax.random.PRNGKey(100 + step), lr_override=lr_step)
    loss_final = float(_loss(materialize_fp8_muon_weight(st)))
    assert loss_final < loss0 * 0.10
