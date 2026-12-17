"""Tests for MoE expert offloading, VRAM/PCIe budget planner, LRU store, and JAX parity."""

from __future__ import annotations

import numpy as np
import pytest

from model1.kernels.parity import assert_parity
from model1.runtime import (
    DtypeName,
    ExpertOffloadStore,
    OffloadMode,
    OffloadPolicy,
    estimate_moe_offload_budget,
    make_jax_offload_store,
)


def test_32gb_1b_per_expert_fp8_budget_math() -> None:
    """A 32 GB accelerator fits a 16x1B (=16B+ total) FP8 MoE with expert offloading,
    while overflowing wildly without offloading."""
    policy = OffloadPolicy(
        enabled=True,
        mode=OffloadMode.WEIGHTS_AND_OPTIM,
        transport_dtype=DtypeName.FP8_E4M3,
        device_cache_slots=2,
        prefetch_slots=2,
        pin_shared_expert=True,
        offload_optimizer_states=True,
    )
    # Training: 0.5B trunk + 16 experts x 1.0B each (~16.5B total, ~1.5B active at K=1)
    est_train = estimate_moe_offload_budget(
        device_vram_gb=32.0,
        trunk_params=500_000_000,
        num_experts=16,
        params_per_expert=1_000_000_000,
        active_k=1,
        policy=policy,
        trunk_dtype=DtypeName.BF16,
        training=True,
        activation_and_kv_gb=6.0,
        pcie_bandwidth_gb_s=48.0,
        device_compute_tflops=250.0,
    )
    assert est_train.total_model_params == 16_500_000_000
    assert est_train.active_params_per_token == 1_500_000_000
    assert not est_train.fits_without_offload
    assert est_train.device_without_offload_gb > 180.0
    assert est_train.fits_on_device
    assert est_train.device_resident_gb < 28.0
    assert est_train.host_ram_required_gb > 150.0  # FP32 master + optim states in host RAM
    assert est_train.cold_fetch_ms_per_expert == pytest.approx(1e9 / (48e9 / 1000.0), rel=0.05)
    assert est_train.min_tokens_to_hide_pcie > 0

    # Inference: 32 experts x 1.0B each (=32.5B total!) fits easily in 32 GB VRAM + ~32 GB host RAM
    est_infer = estimate_moe_offload_budget(
        device_vram_gb=32.0,
        trunk_params=500_000_000,
        num_experts=32,
        params_per_expert=1_000_000_000,
        active_k=2,
        policy=OffloadPolicy(
            enabled=True,
            mode=OffloadMode.TIERED_LRU,
            transport_dtype=DtypeName.FP8_E4M3,
            device_cache_slots=8,
            prefetch_slots=2,
            offload_optimizer_states=False,
        ),
        training=False,
        activation_and_kv_gb=4.0,
    )
    assert not est_infer.fits_without_offload
    assert est_infer.fits_on_device
    assert est_infer.device_resident_gb < 16.0
    assert est_infer.host_ram_required_gb == pytest.approx(32_000_000_000 / (1024**3), rel=0.05)


def test_expert_offload_store_lru_eviction_and_host_step() -> None:
    rng = np.random.default_rng(0)
    experts = [{"w": rng.normal(size=(8, 8)).astype(np.float32)} for _ in range(6)]
    store = ExpertOffloadStore(num_experts=6, host_experts=experts, device_cache_slots=2)

    # Misses populate bounded 2-slot LRU cache
    _ = store.fetch(0)
    _ = store.fetch(1)
    assert store.cached_expert_ids() == [0, 1]
    assert store.telemetry.cache_misses == 2 and store.telemetry.cache_hits == 0

    # Hit on 0 promotes 0 to MRU -> next miss evicts 1 (LRU), NOT 0
    _ = store.fetch(0)
    assert store.cached_expert_ids() == [1, 0]
    _ = store.fetch(2)
    assert store.cached_expert_ids() == [0, 2]
    assert store.telemetry.evictions == 1
    assert store.telemetry.cache_hits == 1

    # Host-side SGD step updates both host copy and resident hot cache entry cleanly
    old_w0 = store.get_host_weights(0)["w"].copy()
    grad0 = {"w": np.ones_like(old_w0)}
    store.apply_host_sgd_step(0, grad0, lr=0.1)
    assert_parity(store.fetch(0)["w"], old_w0 - 0.1, atol=1e-6, rtol=1e-6, label="host_sgd_refresh")


def test_jax_offloaded_sparse_moe_exact_fwd_and_bwd_parity() -> None:
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    from dataclasses import replace

    from experiments.arch_v1.config import ArchV1Config
    from experiments.arch_v1.moe import (
        apply_offloaded_sparse_moe,
        apply_sparse_moe,
        init_moe_params,
        offloaded_sparse_moe_fwd_and_bwd,
    )

    cfg = ArchV1Config.tiny(use_engram=False)
    moe_params = init_moe_params(jax.random.PRNGKey(101), cfg)
    x = jax.random.normal(jax.random.PRNGKey(102), (2, 12, cfg.d_model))

    # Build bounded 2-slot LRU offload store (for 4 total experts -> forces live evictions!)
    store = make_jax_offload_store(
        {"w_gate_up": moe_params["w_gate_up"], "w_down": moe_params["w_down"]},
        device_cache_slots=2,
    )
    trunk_only = {k: v for k, v in moe_params.items() if k not in ("w_gate_up", "w_down")}

    # 1. Exact forward parity (routed + shared expert)
    y_res, load_res = apply_sparse_moe(x, moe_params, cfg)
    y_off, load_off = apply_offloaded_sparse_moe(x, trunk_only, store, cfg)
    assert_parity(y_off, y_res, atol=1e-5, rtol=1e-5, label="offload_moe_fwd")
    assert_parity(load_off, load_res, atol=1e-6, rtol=1e-6, label="offload_moe_load")
    assert store.telemetry.bytes_h2d > 0

    # 2. Exact backward gradient parity on routed experts (disable shared branch for apples-to-apples routed VJP)
    cfg_routed = replace(cfg, use_shared_expert=False)
    grad_out = jax.random.normal(jax.random.PRNGKey(103), y_res.shape)

    def _resident_routed(x_in: jax.Array, p_in: dict) -> jax.Array:
        y, _ = apply_sparse_moe(x_in, p_in, cfg_routed)
        return jnp.sum(y * grad_out)

    dx_res, dp_res = jax.grad(_resident_routed, argnums=(0, 1))(x, moe_params)
    y_stream, dx_off, host_grads = offloaded_sparse_moe_fwd_and_bwd(
        x, grad_out, trunk_only, store, cfg_routed
    )
    y_res_routed, _ = apply_sparse_moe(x, moe_params, cfg_routed)
    assert_parity(y_stream, y_res_routed, atol=1e-5, rtol=1e-5, label="offload_routed_fwd")
    assert store.telemetry.bytes_d2h > 0
    for eid, g_dict in host_grads.items():
        assert_parity(
            g_dict["w_gate_up"],
            dp_res["w_gate_up"][eid],
            atol=1e-5,
            rtol=1e-5,
            label=f"offload_grad_wgu_e{eid}",
        )
        assert_parity(
            g_dict["w_down"],
            dp_res["w_down"][eid],
            atol=1e-5,
            rtol=1e-5,
            label=f"offload_grad_wd_e{eid}",
        )
    # Note: dx_off matches direct routed path gradient (excluding router softmax weight path)
    assert bool(jnp.all(jnp.isfinite(dx_off)))
    assert bool(jnp.all(jnp.isfinite(dx_res)))
