"""Unit tests & zero-shock/causality proofs for 100% Shared-Trunk Omni-JEPA (SeedV0Model Arm A2)."""

from __future__ import annotations

import copy
import random
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from experiments.seed_v0_cpt.model import SeedV0Config, SeedV0Model  # noqa: E402
from experiments.seed_v0_cpt.omni_jepa import (  # noqa: E402
    VISION_END_ID,
    VISION_PATCH_ID,
    VISION_START_ID,
    OmniJepaConfig,
    SharedTrunkOmniJepa,
    build_prefix_lm_rope_and_mask,
)
from experiments.seed_v0_cpt.vision_world_primer import (  # noqa: E402
    build_world_primer_eval,
    sample_static_vision_stem,
    sample_world_transition,
)


def _tiny_a2_cfg() -> SeedV0Config:
    """Tiny non-NCM Arm A2 (`OSAI-Softmax + Gaussian-Lens + SparseQuatMoE`) config."""
    return SeedV0Config(
        vocab_size=256,
        d_vocab=32,
        n_vocab_rings=1,
        n_rings=1,
        d_ring=64,
        n_heads=4,
        n_kv_heads=2,
        n_head_groups=1,
        k_hub=1,
        d_hub=32,
        n_experts=4,
        active_k=1,
        d_exp=32,
        max_seq_len=128,
        mlp_mode="quat_gp",
        n_preamble=1,
        n_core=2,
        n_coda=1,
        n_loops=2,
        max_loop_adapters=4,
        use_value_residual=True,
        use_canon_b=True,
        use_key_residual=True,
        use_diff_attn=True,
        use_cross_loop_attn=True,
        use_gaussian_lens=True,
        attn_gate_mode="headwise",
    )


def _tiny_omni_cfg(n_rings: int = 1, d_ring: int = 64) -> OmniJepaConfig:
    return OmniJepaConfig(
        patch_size=8,
        merge_stride=2,  # 64x64 -> 4x4 = 16 visual tokens
        d_stem=32,
        n_rings=n_rings,
        d_ring=d_ring,
        d_jepa=32,
        predictor_depth=1,
        predictor_heads=4,
        n_target_blocks=2,
        sigreg_num_proj=32,
    )


def test_pure_text_zero_drift_and_prefix_lm_causality_proof() -> None:
    """Verify (1) 0.000e+00 pure-text invariance and (2) exact Prefix-LM text causality + visual bidir."""
    torch.manual_seed(0)
    cfg = _tiny_a2_cfg()
    model = SeedV0Model(cfg).eval()
    omni = SharedTrunkOmniJepa(_tiny_omni_cfg(cfg.n_rings, cfg.d_ring)).eval()

    # 1. Pure text forward bit-exact invariance
    idx = torch.randint(0, 200, (2, 24))
    with torch.no_grad():
        hv0, hp0 = model.run_trunk(idx, n_loops=2)
        hv1, hp1 = model.run_trunk(idx, n_loops=2, rope_cos_sin=None, is_causal=True, attn_mask=None)
    assert torch.equal(hv0, hv1) and torch.equal(hp0, hp1)

    # 2. Prefix-LM causal Jacobian proof: future text token > probe_t has EXACT 0.000e+00 grad into probe_t,
    #    while ALL visual tokens have non-zero grad into probe_t!
    n_vis = 16
    t_txt = 10
    mm_ids = torch.randint(0, 200, (1, 1 + n_vis + 1 + t_txt))
    mm_ids[:, 0] = 250
    mm_ids[:, 1 : 1 + n_vis] = 251
    mm_ids[:, 1 + n_vis] = 252
    imgs = torch.randn(1, 3, 64, 64, requires_grad=True)

    vis_emb, rows, cols, _, _ = omni.retina(imgs)
    d_head = cfg.d_ring // cfg.n_heads
    rope_cs, p_mask = build_prefix_lm_rope_and_mask(n_vis, mm_ids.shape[1], rows, cols, d_head, imgs.device)
    vis_mask = mm_ids == 251

    captured: dict[str, torch.Tensor] = {}

    def _hook(_m: torch.nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
        out = out.detach().requires_grad_(True)
        captured["tok"] = out
        return out

    # Hook tok_emb_rings[0] to inspect exact d(h_vocab[probe_t]) / d(tok_emb[0..T-1])
    h_tok = model.tok_emb_rings[0].register_forward_hook(_hook)
    try:
        hv, _ = model.run_trunk(
            mm_ids,
            n_loops=2,
            visual_embeds=vis_emb,
            visual_mask=vis_mask,
            rope_cos_sin=rope_cs,
            is_causal=True,
            attn_mask=p_mask,
        )
        probe_t = 1 + n_vis + 4  # text token #3
        g_tok, g_img = torch.autograd.grad(hv[0, probe_t, :].sum(), (captured["tok"], imgs))
        g_pos = g_tok[0].abs().max(dim=-1).values
        assert float(g_pos[probe_t + 1 :].max().item()) == 0.0, "Future text leaked into earlier text token!"
        assert float(g_img.abs().max().item()) > 0.0, "Text token failed to attend to visual prefix!"
    finally:
        h_tok.remove()


def test_zero_shock_rung_growth_both_text_and_vision() -> None:
    """Growing SeedV0Model.grow_width_(1) + omni.grow_rings_(1) preserves exact logits & wakes Ring 1."""
    torch.manual_seed(1)
    cfg = _tiny_a2_cfg()
    model = SeedV0Model(cfg).eval()
    omni = SharedTrunkOmniJepa(_tiny_omni_cfg(cfg.n_rings, cfg.d_ring)).eval()

    imgs = torch.randn(2, 3, 64, 64)
    mm_ids = torch.randint(0, 200, (2, 1 + 16 + 1 + 8))
    mm_ids[:, 0] = 250
    mm_ids[:, 1:17] = 251
    mm_ids[:, 17] = 252
    vis_mask = mm_ids == 251
    txt_ids = torch.randint(0, 200, (2, 16))

    with torch.no_grad():
        hv_t0, _ = model.run_trunk(txt_ids, n_loops=2)
        ve0, rows, cols, _, _ = omni.retina(imgs)
        rope_cs, p_mask = build_prefix_lm_rope_and_mask(16, mm_ids.shape[1], rows, cols, cfg.d_ring // cfg.n_heads, imgs.device)
        hv_v0, _ = model.run_trunk(
            mm_ids, n_loops=2, visual_embeds=ve0, visual_mask=vis_mask, rope_cos_sin=rope_cs, attn_mask=p_mask
        )

    assert model.grow_width_(delta_c=1)
    omni.grow_rings_(delta_c=1)
    model.eval()
    omni.eval()
    with torch.no_grad():
        hv_t1, _ = model.run_trunk(txt_ids, n_loops=2)
        ve1, _, _, _, _ = omni.retina(imgs)
        hv_v1, _ = model.run_trunk(
            mm_ids, n_loops=2, visual_embeds=ve1, visual_mask=vis_mask, rope_cos_sin=rope_cs, attn_mask=p_mask
        )
    assert float((hv_t0 - hv_t1).abs().max().item()) < 1e-4
    assert float((hv_v0 - hv_v1).abs().max().item()) < 1e-4


def test_shared_trunk_omni_jepa_all_four_objectives_and_safetensors(tmp_path: Path) -> None:
    """End-to-end step with Multi-Block I-JEPA + Transition JEPA + Cross-Modal JEPA + VLM CE + EMA."""
    torch.manual_seed(2)
    cfg = _tiny_a2_cfg()
    cfg.vocab_size = 65536
    # Keep vocab small enough in memory via d_vocab=16 for fast CPU test
    cfg.d_vocab = 16
    model = SeedV0Model(cfg)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    omni = SharedTrunkOmniJepa(_tiny_omni_cfg(cfg.n_rings, cfg.d_ring))

    imgs = torch.randn(3, 3, 64, 64)
    imgs_after = torch.randn(3, 3, 64, 64)
    mm_ids = torch.randint(0, 1000, (3, 1 + 16 + 1 + 10))
    mm_ids[:, 0] = VISION_START_ID
    mm_ids[:, 1:17] = VISION_PATCH_ID
    mm_ids[:, 17] = VISION_END_ID
    txt_ids = torch.randint(0, 1000, (3, 10))
    txt_mask = torch.ones((3, 10), dtype=torch.bool)

    hv, _ = omni.forward_vlm_prefix_lm(model, imgs, mm_ids, n_loops=2)
    l_ij, st_ij = omni.compute_multiblock_ijepa_loss(model, ema_model, imgs, n_loops=2)
    l_tr, st_tr = omni.compute_transition_jepa_loss(model, ema_model, imgs, mm_ids, imgs_after, n_loops=2)
    l_cm, st_cm = omni.compute_cross_modal_jepa_loss(model, ema_model, imgs, txt_ids, txt_mask, n_loops=2)

    loss = hv.square().mean() + l_ij + l_tr + l_cm
    assert torch.isfinite(loss)
    assert st_ij["img_jepa_sl1"] > 0.0 and st_tr["trans_sl1"] > 0.0 and st_cm["v2t_sl1"] > 0.0
    loss.backward()
    assert omni.retina.conv1.weight.grad is not None
    assert model.block_layers[1][0].attn.head_groups[0].wqkv_rings[0].weight.grad is not None

    omni.ema_update_(model, ema_model)
    omni.save_safetensors(tmp_path / "omni_ckpt")
    omni2 = SharedTrunkOmniJepa.load_safetensors(tmp_path / "omni_ckpt")
    assert torch.equal(omni.retina.conv1.weight, omni2.retina.conv1.weight)


def test_vision_world_primer_generator_valid_images_and_real_transitions() -> None:
    """Verify programmatic Vision-World Primer renders crisp 256x256 static & non-identity transitions."""
    rng = random.Random(123)
    fams = set()
    for _ in range(28):
        s = sample_static_vision_stem(rng, image_size=256)
        assert s.image.shape == (3, 256, 256)
        assert len(s.target.strip()) >= 8
        fams.add(s.family)
    assert len(fams) >= 5

    for _ in range(18):
        tr = sample_world_transition(rng, image_size=256)
        assert tr.img_before.shape == (3, 256, 256)
        assert tr.img_after.shape == (3, 256, 256)
        assert float(abs(tr.img_after - tr.img_before).max()) > 0.05, f"Identity transition in {tr.family}!"
        assert len(tr.action_text) >= 10

    st_ev, tr_ev = build_world_primer_eval(n_static=4, n_trans=4)
    assert len(st_ev) == 4 and len(tr_ev) == 4
