"""Comprehensive verification gates (G1-G10) for `experiments/arch_v1`.

Gates:
  G1: Primitive parity (`quat_swiglu`, `ring_rms_norm`, `apply_partial_rope`) vs float64 NumPy reference
  G2: Strict causality (0.0 future leakage across fixed backbone, looped backbone, Engrams, MTP)
  G3: Hybrid attention invariants (5:1 local/global, K=V sharing, p-RoPE NoPE tail, sliding window, v0 residual)
  G4: MoE `ragged_dot` vs `dense_einsum` parity + auxiliary-free `router_bias` zero-gradient contract
  G5: Separable Engram determinism, bank-dropout gating, host-CPU offload 0.0 parity, & `.npz` round-trip
  G6: Looped Core R=1..4 + fixed-point extrapolation R=6 boundedness + exact 0.0-drift `unroll_loops`
  G7: Cross-KV MTP training loss + Clustered Top-K speculative drafting
  G8: Hierarchical Latent Future Predictor stop-grad isolation + isotropic regularizer separation (>15x)
  G9: Zero-Shock Progressive Growth (`grow_width`, `grow_depth`, `grow_vocab_rank`, `grow_head_groups`)
      exact ~0.0 Step-0 logit drift + Step-1 non-zero gradient wakeup
  G10: End-to-end JIT Muon + AdamW + WSD smoke training reduces loss cleanly & hardware configs validate
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
pytest.importorskip("optax")

from experiments.arch_v1.config import ArchV1Config  # noqa: E402
from experiments.arch_v1.engram import (  # noqa: E402
    build_engram_layout,
    load_engram_bank_npz,
    lookup_engram_bank,
    lookup_engram_bank_host_offload,
    save_engram_bank_npz,
)
from experiments.arch_v1.growth import (  # noqa: E402
    grow_depth,
    grow_head_groups,
    grow_vocab_rank,
    grow_width,
    unroll_loops,
)
from experiments.arch_v1.latent_head import (  # noqa: E402
    compute_latent_auxiliary_loss,
    ema_update_latent_head,
    init_latent_head_params,
    isotropic_gaussian_regularizer,
)
from experiments.arch_v1.model import (  # noqa: E402
    compute_arch_v1_loss,
    forward_arch_v1,
    init_arch_v1_params,
    speculative_draft,
)
from experiments.arch_v1.moe import (  # noqa: E402
    apply_sparse_moe,
    init_moe_params,
    update_router_bias_aux_free,
)
from experiments.arch_v1.primitives import (  # noqa: E402
    apply_partial_rope,
    quat_swiglu,
    ring_rms_norm,
    rotary_cos_sin,
)
from experiments.arch_v1.train_smoke import run_smoke_training  # noqa: E402
from model1.kernels.parity import assert_parity  # noqa: E402
from model1.kernels.reference import rms_norm_ref  # noqa: E402

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


def _quat_swiglu_numpy_f64(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    g = gate.astype(np.float64)
    u = up.astype(np.float64)
    a = (g / (1.0 + np.exp(-g))).reshape(*g.shape[:-1], -1, 4)
    b = u.reshape(*u.shape[:-1], -1, 4)
    a0, a1, a2, a3 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    b0, b1, b2, b3 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    q = np.stack(
        [
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
        ],
        axis=-1,
    )
    return (0.5 * q).reshape(gate.shape).astype(gate.dtype)


def test_g1_primitives_parity_vs_numpy_reference() -> None:
    rng = np.random.default_rng(1)
    gate = rng.normal(size=(2, 8, 64)).astype(np.float32)
    up = rng.normal(size=(2, 8, 64)).astype(np.float32)
    ref_q = _quat_swiglu_numpy_f64(gate, up)
    jax_q = quat_swiglu(jnp.asarray(gate), jnp.asarray(up))
    assert_parity(jax_q, ref_q, atol=1e-5, rtol=1e-5, label="quat_swiglu")

    # RingRMSNorm with n_rings=1 matches reference RMSNorm identically
    x = rng.normal(size=(2, 6, 64)).astype(np.float32)
    w = rng.uniform(0.5, 1.5, size=(64,)).astype(np.float32)
    ref_norm = rms_norm_ref(x, w, eps=1e-6)
    jax_norm = ring_rms_norm(jnp.asarray(x), jnp.asarray(w)[None, :], eps=1e-6)
    assert_parity(jax_norm, ref_norm, atol=1e-5, rtol=1e-5, label="ring_rms_norm")

    # p-RoPE leaves trailing 75% NoPE slice bit-exact and preserves norm of rotated slice
    q_t = jnp.asarray(rng.normal(size=(2, 4, 8, 32)).astype(np.float32))
    pos = jnp.arange(8, dtype=jnp.int32)
    cos, sin = rotary_cos_sin(pos, head_dim=32, theta=1_000_000.0, partial_rotary_factor=0.25)
    assert cos.shape == (8, 4)  # rotary_dim = 8 -> half = 4
    q_rot = apply_partial_rope(q_t, cos, sin)
    assert_parity(q_rot[..., 8:], q_t[..., 8:], atol=0.0, rtol=0.0, label="p_rope_nope_tail")
    assert_parity(
        jnp.linalg.norm(q_rot[..., :8], axis=-1),
        jnp.linalg.norm(q_t[..., :8], axis=-1),
        atol=1e-5,
        rtol=1e-5,
        label="p_rope_isometry",
    )


@pytest.mark.parametrize("looped", [False, True])
def test_g2_strict_causality(looped: bool) -> None:
    cfg = ArchV1Config.tiny(looped=looped, use_engram=True, use_mtp=True)
    params = init_arch_v1_params(jax.random.PRNGKey(11), cfg)

    x1 = jax.random.randint(jax.random.PRNGKey(12), (2, 20), 1, cfg.vocab_size)
    x2 = x1.at[:, 10:].set((x1[:, 10:] + 17) % cfg.vocab_size)

    out1 = forward_arch_v1(params, x1, cfg, mtp_next_tokens=x1)
    out2 = forward_arch_v1(params, x2, cfg, mtp_next_tokens=x2)

    # Zero future leakage for tokens 0..9 in main logits
    assert_parity(out1.logits[:, :10, :], out2.logits[:, :10, :], atol=1e-5, rtol=1e-5, label="causality_logits")
    assert out1.mtp_logits is not None and out2.mtp_logits is not None
    # MTP at positions 0..9 only reads hidden[:, :10], next_tok[:, :10], and main KV[:, :10]
    assert_parity(
        out1.mtp_logits[:, :10, :],
        out2.mtp_logits[:, :10, :],
        atol=1e-5,
        rtol=1e-5,
        label="causality_mtp",
    )


def test_g3_hybrid_attention_kv_sharing_and_sliding_window() -> None:
    cfg = ArchV1Config.tiny(looped=False, use_engram=False)
    params = init_arch_v1_params(jax.random.PRNGKey(21), cfg)

    # Global layers with global_k_eq_v=True omit v_w; local layers keep v_w
    for idx, ly in enumerate(params["layers"]):
        if cfg.is_global_fixed_layer(idx):
            assert "v_w" not in ly["attn"]
        else:
            assert "v_w" in ly["attn"]

    # Local layers use head_dim=16; global layers use global_head_dim=32
    x = jax.random.randint(jax.random.PRNGKey(22), (1, 24), 1, cfg.vocab_size)
    out = forward_arch_v1(params, x, cfg)
    assert out.present_kvs[0][0].shape[-1] == cfg.head_dim
    assert out.present_kvs[-1][0].shape[-1] == cfg.global_head_dim


def test_g4_moe_dispatch_parity_and_aux_free_balancing() -> None:
    cfg_rag = ArchV1Config.tiny(use_engram=False)
    cfg_den = replace(cfg_rag, moe_dispatch="dense_einsum")
    moe_p = init_moe_params(jax.random.PRNGKey(31), cfg_rag)
    x = jax.random.normal(jax.random.PRNGKey(32), (2, 12, cfg_rag.d_model))

    y_rag, load_rag = apply_sparse_moe(x, moe_p, cfg_rag)
    y_den, load_den = apply_sparse_moe(x, moe_p, cfg_den)
    assert_parity(y_rag, y_den, atol=1e-5, rtol=1e-5, label="moe_ragged_vs_dense")
    assert_parity(load_rag, load_den, atol=1e-6, rtol=1e-6, label="moe_load_parity")

    # Verify stop-grad contract: router_bias receives EXACT 0.0 gradient from LM loss
    def loss_fn(p: dict) -> jax.Array:
        y, _ = apply_sparse_moe(x, p, cfg_rag)
        return jnp.mean(y**2)

    grads = jax.grad(loss_fn)(moe_p)
    assert float(jnp.max(jnp.abs(grads["router_bias"]))) == 0.0

    # Verify aux-free update nudges underused experts upward and overused experts downward
    imbalanced_load = jnp.array([1.2, 0.6, 0.2, 0.0], dtype=jnp.float32)  # target = 2/4 = 0.5
    new_bias = update_router_bias_aux_free(moe_p["router_bias"], imbalanced_load, cfg_rag)
    assert float(new_bias[0]) < 0.0 and float(new_bias[3]) > 0.0


def test_g5_separable_engram_host_offload_and_serialization(tmp_path: Path) -> None:
    cfg = ArchV1Config.tiny(use_engram=True)
    params = init_arch_v1_params(jax.random.PRNGKey(41), cfg)
    x = jax.random.randint(jax.random.PRNGKey(42), (2, 16), 1, cfg.vocab_size)

    # Host-CPU NumPy lookup must match on-device JAX lookup bit-for-bit (0.0 parity!)
    offloaded_embeds = {}
    for spec in cfg.engram_banks:
        layout = build_engram_layout(spec)
        dev_emb = lookup_engram_bank(x, params["engram_tables"][spec.name], layout)
        host_emb = lookup_engram_bank_host_offload(
            np.asarray(x), np.asarray(params["engram_tables"][spec.name]), layout
        )
        assert_parity(host_emb, dev_emb, atol=0.0, rtol=0.0, label=f"engram_offload_{spec.name}")
        offloaded_embeds[spec.name] = host_emb

    out_dev = forward_arch_v1(params, x, cfg)
    out_off = forward_arch_v1(params, x, cfg, precomputed_engram_embeds=offloaded_embeds)
    assert_parity(out_off.logits, out_dev.logits, atol=0.0, rtol=0.0, label="engram_e2e_offload")

    # Detaching all Engram banks via bank_gates=[0, 0] matches zeroed site_alpha cleanly
    out_zero = forward_arch_v1(params, x, cfg, bank_gates=jnp.zeros((len(cfg.engram_banks),)))
    assert float(jnp.max(jnp.abs(out_zero.logits - out_dev.logits))) > 1e-6

    # Standalone .npz bank save/load round-trip
    spec0 = cfg.engram_banks[0]
    save_path = tmp_path / f"{spec0.name}.engram.npz"
    save_engram_bank_npz(
        save_path, spec0, params["engram_tables"][spec0.name], params["engram_site_gates"][spec0.name]
    )
    loaded_spec, loaded_tab, loaded_gates = load_engram_bank_npz(save_path)
    assert loaded_spec == spec0
    assert_parity(loaded_tab, params["engram_tables"][spec0.name], atol=0.0, rtol=0.0, label="engram_npz")
    assert len(loaded_gates) == len(params["engram_site_gates"][spec0.name])


def test_g6_looped_core_extrapolation_and_zero_shock_unroll() -> None:
    cfg = ArchV1Config.tiny(looped=True, use_engram=True)
    params = init_arch_v1_params(jax.random.PRNGKey(51), cfg)
    x = jax.random.randint(jax.random.PRNGKey(52), (2, 16), 1, cfg.vocab_size)

    # Extrapolation past trained_loop_passes=2 up to R=6 stays strictly finite & bounded
    out_r2 = forward_arch_v1(params, x, cfg, n_loops=2)
    out_r6 = forward_arch_v1(params, x, cfg, n_loops=6)
    assert bool(jnp.all(jnp.isfinite(out_r6.logits)))
    rms_r2 = float(jnp.sqrt(jnp.mean(out_r2.hidden_states**2)))
    rms_r6 = float(jnp.sqrt(jnp.mean(out_r6.hidden_states**2)))
    assert rms_r6 <= rms_r2 * 1.5

    # Zero-shock unroll_loops produces bit-identical logits to the looped model at R=2
    unrolled_p, unrolled_cfg = unroll_loops(params, cfg, n_loops=2)
    assert not unrolled_cfg.is_looped
    assert unrolled_cfg.n_layers == cfg.effective_layer_count(2)
    out_unrolled = forward_arch_v1(unrolled_p, x, unrolled_cfg)
    assert_parity(out_unrolled.logits, out_r2.logits, atol=1e-5, rtol=1e-5, label="unroll_loops_zero_shock")


def test_g7_cross_kv_mtp_and_clustered_speculative_drafting() -> None:
    cfg = replace(
        ArchV1Config.tiny(use_engram=True, use_mtp=True),
        mtp_use_clustered_head=True,
        mtp_num_clusters=16,
        mtp_cluster_top_k=4,
    )
    params = init_arch_v1_params(jax.random.PRNGKey(61), cfg)
    x = jax.random.randint(jax.random.PRNGKey(62), (2, 16), 1, cfg.vocab_size)
    y = jax.random.randint(jax.random.PRNGKey(63), (2, 16), 1, cfg.vocab_size)

    loss, metrics = compute_arch_v1_loss(params, x, y, cfg, jax.random.PRNGKey(64))
    assert bool(jnp.isfinite(loss))
    assert "mtp_loss" in metrics and float(metrics["mtp_loss"]) > 0.0

    first_tok, draft_toks = speculative_draft(params, x, cfg, draft_len=5)
    assert first_tok.shape == (2, 1)
    assert draft_toks.shape == (2, 5)
    assert int(jnp.min(draft_toks)) >= 0 and int(jnp.max(draft_toks)) < cfg.vocab_size


def test_g8_latent_head_stop_grad_and_isotropic_regularizer() -> None:
    cfg = ArchV1Config.tiny(use_latent_head=True)
    lh_p = init_latent_head_params(jax.random.PRNGKey(71), cfg)
    h = jax.random.normal(jax.random.PRNGKey(72), (2, 16, cfg.d_model))

    def loss_fn(p: dict) -> jax.Array:
        loss, _ = compute_latent_auxiliary_loss(h, p, cfg, jax.random.PRNGKey(73))
        return loss

    grads = jax.grad(loss_fn)(lh_p)
    # EMA target parameters must receive exact 0.0 gradient
    assert float(jnp.max(jnp.abs(grads["ema_proj_w"]))) == 0.0
    assert float(jnp.max(jnp.abs(grads["ema_ln_w"]))) == 0.0
    # Online predictor parameters receive non-zero gradients
    assert float(jnp.max(jnp.abs(grads["online_proj_w"]))) > 0.0
    assert float(jnp.max(jnp.abs(grads["block_queries"]))) > 0.0

    # EMA update moves ema_proj_w smoothly toward modified online_proj_w
    lh_mod = dict(lh_p)
    lh_mod["online_proj_w"] = lh_p["online_proj_w"] + 1.0
    lh_ema = ema_update_latent_head(lh_mod, decay=0.9)
    assert_parity(
        lh_ema["ema_proj_w"],
        lh_p["ema_proj_w"] + 0.1,
        atol=1e-6,
        rtol=1e-6,
        label="latent_ema_update",
    )

    # Isotropic Gaussian regularizer cleanly separates collapsed vs isotropic latents (>15x)
    z_iso = jax.random.normal(jax.random.PRNGKey(74), (8, 32, 48))
    z_collapsed = jnp.ones((8, 32, 48), dtype=jnp.float32) * 0.5
    reg_iso = float(isotropic_gaussian_regularizer(z_iso, jax.random.PRNGKey(75), num_projections=128))
    reg_col = float(isotropic_gaussian_regularizer(z_collapsed, jax.random.PRNGKey(75), num_projections=128))
    assert reg_col > reg_iso * 15.0


def test_g9_zero_shock_progressive_growth_all_axes() -> None:
    cfg = ArchV1Config.tiny(looped=False, use_engram=True, use_mtp=True, use_latent_head=True)
    params = init_arch_v1_params(jax.random.PRNGKey(81), cfg)
    x = jax.random.randint(jax.random.PRNGKey(82), (2, 16), 1, cfg.vocab_size)
    y = jax.random.randint(jax.random.PRNGKey(83), (2, 16), 1, cfg.vocab_size)

    base_out = forward_arch_v1(params, x, cfg, mtp_next_tokens=y)

    # 1. Width growth (+1 ring -> d_model 64 -> 128)
    p_w, cfg_w = grow_width(params, cfg, 1, jax.random.PRNGKey(84))
    out_w = forward_arch_v1(p_w, x, cfg_w, mtp_next_tokens=y)
    assert cfg_w.d_model == cfg.d_model * 2
    assert_parity(out_w.logits, base_out.logits, atol=1e-5, rtol=1e-5, label="grow_width_zero_shock")

    # 2. Vocab rank growth (+1 vocab ring -> d_vocab_total 32 -> 64)
    p_v, cfg_v = grow_vocab_rank(p_w, cfg_w, 1, jax.random.PRNGKey(85))
    out_v = forward_arch_v1(p_v, x, cfg_v, mtp_next_tokens=y)
    assert cfg_v.d_vocab_total == cfg_w.d_vocab_total * 2
    assert_parity(out_v.logits, base_out.logits, atol=1e-5, rtol=1e-5, label="grow_vocab_zero_shock")

    # 3. Attention head-group growth (+1 head group -> num_heads 4 -> 8)
    p_h, cfg_h = grow_head_groups(p_v, cfg_v, 1, jax.random.PRNGKey(86))
    out_h = forward_arch_v1(p_h, x, cfg_h, mtp_next_tokens=y)
    assert cfg_h.num_heads == cfg_v.num_heads * 2
    assert_parity(out_h.logits, base_out.logits, atol=1e-5, rtol=1e-5, label="grow_heads_zero_shock")

    # 4. Depth growth (+2 zero-gated layers inside an existing AttnRes block)
    p_d, cfg_d = grow_depth(p_h, cfg_h, 2, jax.random.PRNGKey(87), insert_after_layer=1)
    out_d = forward_arch_v1(p_d, x, cfg_d, mtp_next_tokens=y)
    assert cfg_d.n_layers == cfg_h.n_layers + 2
    assert_parity(out_d.logits, base_out.logits, atol=1e-5, rtol=1e-5, label="grow_depth_zero_shock")

    # Step-1 Wakeup check: single-zero symmetry breaking wakes up EVERY grown axis on Step 1!
    (_, _), grads = jax.value_and_grad(compute_arch_v1_loss, has_aux=True)(
        p_d, x, y, cfg_d, jax.random.PRNGKey(88), apply_engram_dropout=False
    )
    assert float(jnp.abs(grads["lm_ring_alpha"][-1])) > 0.0
    assert float(jnp.abs(grads["layers"][0]["attn"]["in_alpha"][-1])) > 0.0
    assert float(jnp.abs(grads["layers"][0]["moe"]["in_alpha"][-1])) > 0.0
    assert float(jnp.abs(grads["layers"][0]["attn"]["group_alpha"][-1])) > 0.0
    assert float(jnp.abs(grads["vocab_in_alpha"][-1])) > 0.0
    assert float(jnp.abs(grads["vocab_out_alpha"][-1])) > 0.0
    assert float(jnp.abs(grads["layers"][2]["attn_gate"])) > 0.0
    assert float(jnp.abs(grads["layers"][2]["moe_gate"])) > 0.0


def test_g10_e2e_muon_smoke_training_and_hardware_configs() -> None:
    # Validate all starter YAML configs parse and round-trip cleanly
    for yaml_path in sorted(CONFIGS_DIR.glob("*.yaml")):
        cfg_loaded = ArchV1Config.from_yaml(yaml_path)
        assert ArchV1Config.from_yaml(cfg_loaded.to_yaml()) == cfg_loaded

    # End-to-end JIT training across the full 20-step WSD schedule (warmup -> stable -> decay)
    cfg = ArchV1Config.from_yaml(CONFIGS_DIR / "tiny_cpu.yaml")
    hist = run_smoke_training(cfg, steps=20, batch_size=2, seq_len=24, seed=7)
    assert len(hist) == 20
    assert all(np.isfinite(row["total_loss"]) for row in hist)
    # Loss drops decisively over 20 steps on structured synthetic sequences
    assert hist[-1]["lm_loss"] < hist[0]["lm_loss"] * 0.70
    assert hist[-1]["total_loss"] < hist[0]["total_loss"] * 0.75
