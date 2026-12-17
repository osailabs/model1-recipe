"""Comprehensive verification gates (V1-V10) for `experiments/arch_v2` (Causal Encoder-Decoder + JEPA)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.arch_v2.config import ArchV2Config
from experiments.arch_v2.jepa import (
    ema_update_jepa,
    isotropic_gaussian_regularizer,
    jepa_ema_schedule,
)
from experiments.arch_v2.model import (
    detach_jepa_for_inference,
    forward_arch_v2,
    forward_arch_v2_seq2seq,
    forward_arch_v2_train_loss,
    init_arch_v2_params,
    unroll_encoder_loops,
)
from experiments.arch_v2.moe import apply_sparse_moe, init_moe_params, update_router_bias
from experiments.arch_v2.train_smoke import run_smoke_train


@pytest.mark.parametrize("memory_stride", [1, 4])
def test_v1_strict_causality_encoder_decoder_and_jepa(memory_stride: int) -> None:
    """V1: Perturbing any token > t must produce exact 0.0 diff at all <= t across encoder, JEPA, and decoder."""
    cfg = ArchV2Config.tiny(
        memory_stride=memory_stride,
        use_engram=True,
        use_jepa=True,
        use_latent_plan_bridge=True,
    )
    params = init_arch_v2_params(jax.random.PRNGKey(0), cfg)
    # Activate plan_gate != 0.0 so the JEPA Latent Plan Bridge causality is also audited!
    params["jepa"]["plan_gate"] = jnp.array(0.5, dtype=jnp.float32)

    toks_a = jax.random.randint(jax.random.PRNGKey(1), (2, 16), 0, cfg.vocab_size, dtype=jnp.int32)
    cut = 9
    toks_b = toks_a.at[:, cut + 1 :].set((toks_a[:, cut + 1 :] + 37) % cfg.vocab_size)

    out_a = forward_arch_v2(params, toks_a, cfg, return_jepa_preds=True)
    out_b = forward_arch_v2(params, toks_b, cfg, return_jepa_preds=True)

    assert float(jnp.max(jnp.abs(out_a.encoder_hidden[:, : cut + 1] - out_b.encoder_hidden[:, : cut + 1]))) == 0.0
    assert out_a.jepa_latents is not None and out_b.jepa_latents is not None
    assert float(jnp.max(jnp.abs(out_a.jepa_latents[:, : cut + 1] - out_b.jepa_latents[:, : cut + 1]))) == 0.0
    assert out_a.jepa_horizon_preds is not None and out_b.jepa_horizon_preds is not None
    for pa, pb in zip(out_a.jepa_horizon_preds, out_b.jepa_horizon_preds, strict=True):
        assert float(jnp.max(jnp.abs(pa[:, : cut + 1] - pb[:, : cut + 1]))) == 0.0
    assert float(jnp.max(jnp.abs(out_a.logits[:, : cut + 1] - out_b.logits[:, : cut + 1]))) == 0.0
    # Future tokens must actually change future logits!
    assert float(jnp.max(jnp.abs(out_a.logits[:, cut + 1 :] - out_b.logits[:, cut + 1 :]))) > 1e-4


def test_v2_strided_memory_null_sink_nan_safety() -> None:
    """V2: Strided causal memory (S=4) must stay finite and NaN-free even when seq_len < S."""
    cfg = ArchV2Config.tiny(memory_stride=4, use_jepa=True, use_latent_plan_bridge=False)
    params = init_arch_v2_params(jax.random.PRNGKey(2), cfg)

    # Sequence shorter than stride (t=0,1,2 -> 0 completed chunks, only null sink slot)
    short_toks = jnp.array([[3, 7, 11]], dtype=jnp.int32)
    out_short = forward_arch_v2(params, short_toks, cfg)
    assert out_short.memory.k.shape[1] == 1  # Null sink slot only
    assert bool(jnp.all(jnp.isfinite(out_short.logits)))

    # Sequence spanning multiple chunks (13 tokens -> 3 chunks + 1 null sink = 4 slots)
    long_toks = jax.random.randint(jax.random.PRNGKey(3), (2, 13), 0, cfg.vocab_size, dtype=jnp.int32)
    out_long = forward_arch_v2(params, long_toks, cfg)
    assert out_long.memory.k.shape[1] == 1 + (13 // 4)
    assert out_long.memory.end_pos.tolist() == [-1, 3, 7, 11]
    assert bool(jnp.all(jnp.isfinite(out_long.logits)))


def test_v3_seq2seq_mode_and_incremental_decode_consistency() -> None:
    """V3: Seq2Seq full decode matches step-by-step cached incremental decoding from single encoded prompt."""
    cfg = ArchV2Config.tiny(memory_stride=2, use_engram=True, use_jepa=True, use_latent_plan_bridge=False)
    params = init_arch_v2_params(jax.random.PRNGKey(4), cfg)

    prompt = jax.random.randint(jax.random.PRNGKey(5), (1, 10), 0, cfg.vocab_size, dtype=jnp.int32)
    target = jax.random.randint(jax.random.PRNGKey(6), (1, 6), 0, cfg.vocab_size, dtype=jnp.int32)

    full = forward_arch_v2_seq2seq(params, prompt, target, cfg)

    # Incremental single-token decoding reusing the prompt's Shared Cross-KV Memory!
    cached_mem = full.memory
    past_kvs = None
    inc_logits = []
    for t in range(target.shape[1]):
        step_out = forward_arch_v2_seq2seq(
            params,
            None,
            target[:, t : t + 1],
            cfg,
            cached_memory=cached_mem,
            prompt_len=prompt.shape[1],
            past_decoder_kvs=past_kvs,
        )
        inc_logits.append(step_out.logits)
        past_kvs = step_out.decoder_kvs

    inc_all = jnp.concatenate(inc_logits, axis=1)
    max_diff = float(jnp.max(jnp.abs(full.logits - inc_all)))
    assert max_diff < 1e-4, f"Incremental seq2seq decode drifted: {max_diff}"


def test_v4_ema_target_encoder_stop_gradient_isolation() -> None:
    """V4: Every leaf in `jepa_ema_encoder` and `ema_*` must receive exact 0.0 gradient."""
    cfg = ArchV2Config.tiny(jepa_target_mode="ema_encoder", use_jepa=True, use_latent_plan_bridge=True)
    params = init_arch_v2_params(jax.random.PRNGKey(7), cfg)
    toks = jax.random.randint(jax.random.PRNGKey(8), (2, 16), 0, cfg.vocab_size, dtype=jnp.int32)

    def _loss(p):
        loss, _, _, _ = forward_arch_v2_train_loss(p, toks, cfg, jax.random.PRNGKey(9))
        return loss

    grads = jax.grad(_loss)(params)

    # 1. EMA Target Encoder must have exact 0.0 gradients everywhere
    ema_enc_norms = [float(jnp.max(jnp.abs(g))) for g in jax.tree_util.tree_leaves(grads["jepa_ema_encoder"])]
    assert max(ema_enc_norms) == 0.0

    # 2. EMA Target Projector must have exact 0.0 gradients
    for k in ("ema_proj_w", "ema_ln_w", "ema_ln_b"):
        assert float(jnp.max(jnp.abs(grads["jepa"][k]))) == 0.0

    # 3. Online encoder, online projector, predictor, and decoder must receive non-zero finite gradients
    assert float(jnp.linalg.norm(grads["jepa"]["online_proj_w"])) > 0.0
    assert float(jnp.linalg.norm(grads["jepa"]["pred_out_w"])) > 0.0
    assert float(jnp.linalg.norm(grads["encoder_layers"][0]["attn"]["w_q"])) > 0.0
    assert float(jnp.linalg.norm(grads["decoder_layers"][0]["cross_attn"]["w_q"])) > 0.0


def test_v5_jepa_anti_collapse_and_ema_schedule() -> None:
    """V5: Collapsed latents trigger >>15x isotropic regularizer penalty; EMA schedule updates cleanly."""
    k = jax.random.PRNGKey(10)
    iso = jax.random.normal(k, (4, 32, 48), dtype=jnp.float32)
    collapsed = jnp.broadcast_to(iso[:, :1, :1], iso.shape)

    reg_iso = float(isotropic_gaussian_regularizer(iso, jax.random.PRNGKey(11), num_projections=64))
    reg_col = float(isotropic_gaussian_regularizer(collapsed, jax.random.PRNGKey(11), num_projections=64))
    assert reg_col > 15.0 * max(reg_iso, 1e-6)

    cfg = ArchV2Config.tiny(jepa_target_mode="ema_encoder")
    assert jepa_ema_schedule(0, cfg) == pytest.approx(cfg.jepa_ema_decay_start)
    assert jepa_ema_schedule(cfg.max_steps, cfg) == pytest.approx(cfg.jepa_ema_decay_end)

    params = init_arch_v2_params(jax.random.PRNGKey(12), cfg)
    params["encoder_final_norm"] = params["encoder_final_norm"] + 2.0
    before = params["jepa_ema_encoder"]["encoder_final_norm"]
    updated = ema_update_jepa(params, decay=0.9)
    expected = 0.9 * before + 0.1 * params["encoder_final_norm"]
    assert float(jnp.max(jnp.abs(updated["jepa_ema_encoder"]["encoder_final_norm"] - expected))) < 1e-6


def test_v6_span_masked_jepa_branch() -> None:
    """V6: Contiguous span-masked JEPA yields finite loss and non-zero gradients into mask embedding."""
    cfg = ArchV2Config.tiny(jepa_target_mode="ema_encoder", jepa_span_mask_ratio=0.35, jepa_span_block_size=4)
    params = init_arch_v2_params(jax.random.PRNGKey(13), cfg)
    toks = jax.random.randint(jax.random.PRNGKey(14), (2, 20), 0, cfg.vocab_size, dtype=jnp.int32)

    def _loss(p):
        total, metrics, _, _ = forward_arch_v2_train_loss(p, toks, cfg, jax.random.PRNGKey(15))
        return total, metrics

    (total, metrics), grads = jax.value_and_grad(_loss, has_aux=True)(params)
    assert bool(jnp.isfinite(total))
    assert float(metrics["jepa_span_loss"]) > 0.0
    assert float(jnp.linalg.norm(grads["jepa"]["mask_token_embed"])) > 0.0
    assert float(jnp.linalg.norm(grads["jepa"]["span_mask_query"])) > 0.0
    # EMA target encoder remains strictly stop-gradient isolated
    assert max(float(jnp.max(jnp.abs(g))) for g in jax.tree_util.tree_leaves(grads["jepa_ema_encoder"])) == 0.0


def test_v7_latent_plan_bridge_zero_step0_drift_and_gradient() -> None:
    """V7: Zero-Init Latent Plan Bridge produces exact 0.0 Step-0 logit drift while receiving gradient."""
    cfg_on = ArchV2Config.tiny(use_jepa=True, use_latent_plan_bridge=True)
    cfg_off = replace(cfg_on, use_latent_plan_bridge=False)
    params = init_arch_v2_params(jax.random.PRNGKey(16), cfg_on)
    toks = jax.random.randint(jax.random.PRNGKey(17), (2, 16), 0, cfg_on.vocab_size, dtype=jnp.int32)

    out_on = forward_arch_v2(params, toks, cfg_on)
    out_off = forward_arch_v2(params, toks, cfg_off)
    assert float(jnp.max(jnp.abs(out_on.logits - out_off.logits))) == 0.0

    def _lm_loss(p):
        o = forward_arch_v2(p, toks, cfg_on)
        return jnp.mean(o.logits**2)

    grads = jax.grad(_lm_loss)(params)
    assert float(jnp.abs(grads["jepa"]["plan_gate"])) > 0.0


def test_v8_zero_overhead_jepa_inference_detachment() -> None:
    """V8: detach_jepa_for_inference strips EMA encoder cleanly and preserves bit-exact logits."""
    for bridge in (False, True):
        cfg = ArchV2Config.tiny(use_jepa=True, use_latent_plan_bridge=bridge)
        params = init_arch_v2_params(jax.random.PRNGKey(18), cfg)
        if bridge:
            params["jepa"]["plan_gate"] = jnp.array(0.25, dtype=jnp.float32)
        toks = jax.random.randint(jax.random.PRNGKey(19), (2, 14), 0, cfg.vocab_size, dtype=jnp.int32)

        full_logits = forward_arch_v2(params, toks, cfg).logits
        inf_params = detach_jepa_for_inference(params, cfg)
        assert "jepa_ema_encoder" not in inf_params
        if not bridge:
            assert "jepa" not in inf_params
        inf_logits = forward_arch_v2(inf_params, toks, cfg).logits
        assert float(jnp.max(jnp.abs(full_logits - inf_logits))) == 0.0


def test_v9_quatgp_moe_dispatch_parity_and_aux_free_bias() -> None:
    """V9: ragged_dot vs dense_einsum parity and aux-free router bias update direction."""
    cfg_rag = ArchV2Config.tiny()
    cfg_den = replace(cfg_rag, moe_dispatch="dense_einsum")
    moe_p = init_moe_params(jax.random.PRNGKey(20), cfg_rag, layer_scale=0.5)
    x = jax.random.normal(jax.random.PRNGKey(21), (2, 10, cfg_rag.d_model), dtype=jnp.float32)

    y_rag, load_rag = apply_sparse_moe(x, moe_p, cfg_rag)
    y_den, load_den = apply_sparse_moe(x, moe_p, cfg_den)
    assert float(jnp.max(jnp.abs(y_rag - y_den))) < 1e-5
    assert float(jnp.max(jnp.abs(load_rag - load_den))) == 0.0

    imbalanced = jnp.array([1.2, 0.8, 0.0, 0.0], dtype=jnp.float32)
    new_bias = update_router_bias(moe_p["router_bias"], imbalanced, cfg_rag)
    assert float(new_bias[0]) < 0.0  # Overloaded expert penalized
    assert float(new_bias[2]) > 0.0  # Underloaded expert boosted


def test_v10_yaml_configs_and_joint_lm_jepa_smoke_training() -> None:
    """V10: All 4 hardware YAML presets round-trip cleanly and joint LM+JEPA training reduces loss."""
    cfg_dir = Path("experiments/arch_v2/configs")
    yamls = sorted(cfg_dir.glob("*.yaml"))
    assert len(yamls) == 4
    for yml in yamls:
        loaded = ArchV2Config.from_yaml(yml)
        assert loaded.n_encoder_layers >= 4
        assert loaded.use_jepa is True

    tiny_cfg = ArchV2Config.from_yaml(cfg_dir / "tiny_cpu.yaml")
    history = run_smoke_train(tiny_cfg, steps=10, batch_size=2, seq_len=16, seed=7)
    assert np.isfinite(history[-1]["total_loss"])
    assert history[-1]["total_loss"] < history[0]["total_loss"]
    assert history[-1]["lm_loss"] < history[0]["lm_loss"]
    assert history[-1]["jepa_eff_rank"] > 4.0


def test_v11_looped_encoder_causality_extrapolation_and_zero_drift_unroll() -> None:
    """V11: Looped Encoder (Pre -> Core x R -> Coda) causality, R > R_train extrapolation guard, and 0.0-drift unroll."""
    cfg = ArchV2Config.tiny(
        memory_stride=2,
        looped_encoder=True,
        n_encoder_loops=2,
        use_engram=True,
        use_jepa=True,
        use_latent_plan_bridge=True,
    )
    params = init_arch_v2_params(jax.random.PRNGKey(30), cfg)
    # Give per-pass loop adapters distinct non-trivial scales & step_bias to prove exact baking on unroll!
    params["encoder_loop_adapters"][0]["attn_scales"] = jnp.array([0.9, 1.1], dtype=jnp.float32)
    params["encoder_loop_adapters"][1]["moe_scales"] = jnp.array([1.2, 0.8], dtype=jnp.float32)
    params["encoder_loop_adapters"][1]["step_bias"] = jnp.full((cfg.n_rings, cfg.d_ring), 0.05, dtype=jnp.float32)
    params["jepa"]["plan_gate"] = jnp.array(0.3, dtype=jnp.float32)

    toks_a = jax.random.randint(jax.random.PRNGKey(31), (2, 16), 0, cfg.vocab_size, dtype=jnp.int32)
    cut = 9
    toks_b = toks_a.at[:, cut + 1 :].set((toks_a[:, cut + 1 :] + 19) % cfg.vocab_size)

    # 1. Strict causality under Looped Encoder + Strided Cross-KV + Latent Plan Bridge
    out_a = forward_arch_v2(params, toks_a, cfg)
    out_b = forward_arch_v2(params, toks_b, cfg)
    assert float(jnp.max(jnp.abs(out_a.logits[:, : cut + 1] - out_b.logits[:, : cut + 1]))) == 0.0

    # 2. Test-time depth extrapolation (R = 6 > trained_loop_passes = 2) remains finite & bounded
    out_extrap = forward_arch_v2(params, toks_a, cfg, n_encoder_loops=6)
    assert bool(jnp.all(jnp.isfinite(out_extrap.logits)))
    rms_base = float(jnp.sqrt(jnp.mean(out_a.encoder_hidden**2)))
    rms_extrap = float(jnp.sqrt(jnp.mean(out_extrap.encoder_hidden**2)))
    assert rms_extrap < 1.5 * rms_base

    # 3. Zero-shock unroll_encoder_loops reproduces looped logits identically
    unrolled_params, unrolled_cfg = unroll_encoder_loops(params, cfg)
    assert not unrolled_cfg.is_encoder_looped
    assert unrolled_cfg.n_encoder_layers == cfg.effective_encoder_layers()
    assert "encoder_layers" in unrolled_params["jepa_ema_encoder"]
    out_unrolled = forward_arch_v2(unrolled_params, toks_a, unrolled_cfg)
    max_diff = float(jnp.max(jnp.abs(out_a.logits - out_unrolled.logits)))
    assert max_diff < 1e-5, f"unroll_encoder_loops drifted by {max_diff}"


def test_v12_looped_encoder_and_looped_decoder_joint_train() -> None:
    """V12: Joint LM+JEPA training with Looped Encoder + Looped Decoder + EMA sync + exact 0.0 EMA grad."""
    cfg = ArchV2Config.tiny(
        memory_stride=2,
        looped_encoder=True,
        n_encoder_loops=2,
        n_decoder_loops=2,
        use_engram=True,
        use_jepa=True,
        jepa_target_mode="ema_encoder",
        use_latent_plan_bridge=True,
    )
    params = init_arch_v2_params(jax.random.PRNGKey(40), cfg)
    toks = jax.random.randint(jax.random.PRNGKey(41), (2, 16), 0, cfg.vocab_size, dtype=jnp.int32)

    def _loss(p):
        total, _, _, _ = forward_arch_v2_train_loss(p, toks, cfg, jax.random.PRNGKey(42))
        return total

    grads = jax.grad(_loss)(params)
    ema_max = max(float(jnp.max(jnp.abs(g))) for g in jax.tree_util.tree_leaves(grads["jepa_ema_encoder"]))
    assert ema_max == 0.0
    assert float(jnp.linalg.norm(grads["encoder_core_layers"][0]["attn"]["w_q"])) > 0.0
    assert float(jnp.linalg.norm(grads["decoder_loop_adapters"][0]["self_scales"])) > 0.0

    history = run_smoke_train(cfg, steps=6, batch_size=2, seq_len=16, seed=43)
    assert np.isfinite(history[-1]["total_loss"])
    assert history[-1]["total_loss"] < history[0]["total_loss"]

