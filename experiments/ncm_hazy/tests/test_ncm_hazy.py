"""Unit tests & exact zero-leakage Jacobian proofs for Hazy-Research Multiscale NCM (`experiments/ncm_hazy`)."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from experiments.ncm_hazy.ncm_model import (  # noqa: E402
    RecurrentBlockNCM,
    RecurrentBlockNCMConfig,
    VisionNCMJepaBridge,
    build_clean_ncm_mask_and_pos,
)
from experiments.ncm_hazy.rvq_tokenizer import MultiscaleRVQConfig, MultiscaleRVQTokenizer  # noqa: E402
from experiments.seed_v0_cpt.vision_jepa import VisionJepaConfig  # noqa: E402


def _tiny_rvq_cfg() -> MultiscaleRVQConfig:
    return MultiscaleRVQConfig(
        vocab_size=256,
        block_len=16,
        d_model=64,
        n_heads=4,
        d_ff=128,
        n_enc_layers=2,
        n_dec_layers=2,
        enc_loops=2,
        dec_loops=2,
        scales=(1, 2, 4, 8),
        codebook_size=32,
        code_dim=16,
        dead_code_threshold=0.5,
        nested_dropout_prob=0.5,
    )


def _tiny_ncm_cfg(*, n_loops: int = 3) -> RecurrentBlockNCMConfig:
    return RecurrentBlockNCMConfig(
        vocab_size=256,
        block_len=16,
        scales=(1, 2, 4, 8),
        codebook_size=32,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_preamble=1,
        n_core=2,
        n_coda=1,
        n_loops=n_loops,
        max_loop_adapters=6,
    )


def test_rvq_tokenizer_forward_backward_ema_and_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(0)
    rvq = MultiscaleRVQTokenizer(_tiny_rvq_cfg())
    x = torch.randint(0, 256, (4, 16))
    cb0_before = rvq.codebooks[0].codebook.clone()

    loss, st = rvq(x, apply_nested_dropout=False, update_ema=True)
    assert torch.isfinite(loss)
    assert st["recon_ce"].item() > 0.0
    loss.backward()
    assert rvq.tok_emb.weight.grad is not None
    assert rvq.lm_head.weight.grad is not None
    # EMA codebook updated during training
    assert not torch.allclose(cb0_before, rvq.codebooks[0].codebook)

    # Encode -> decode roundtrip across full and nested coarse scales
    rvq.eval()
    codes, prefixes = rvq.encode_to_codes(x)
    assert [c.shape for c in codes] == [(4, 1), (4, 2), (4, 4), (4, 8)]
    assert len(prefixes) == 4 and torch.all(prefixes[0] == 0.0)
    lg_full = rvq.decode_codes_to_logits(codes)
    lg_coarse = rvq.decode_codes_to_logits(codes, max_scales=2)
    assert lg_full.shape == (4, 16, 256)
    assert lg_coarse.shape == (4, 16, 256)

    # SafeTensors save/load exact parity
    save_dir = rvq.save_safetensors_dir(tmp_path / "rvq", extra={"tag": "test"})
    rvq2, meta = MultiscaleRVQTokenizer.load_safetensors_dir(save_dir)
    rvq2.eval()
    assert meta["extra"]["tag"] == "test"
    codes2, _ = rvq2.encode_to_codes(x)
    for c1, c2 in zip(codes, codes2, strict=True):
        assert torch.equal(c1, c2)


def test_clean_ncm_exact_zero_leakage_jacobian_proof() -> None:
    """Adversarial exact gradient proof: ZERO leakage from future blocks, finer scales, or current clean tokens!"""
    torch.manual_seed(1)
    cfg = _tiny_ncm_cfg(n_loops=3)
    ncm = RecurrentBlockNCM(cfg)
    ncm.eval()
    # Force all gates/adapters strictly non-zero so any potential leak would propagate!
    with torch.no_grad():
        for p in ncm.parameters():
            if p.ndim == 1 and torch.all(p == 0):
                p.fill_(0.5)

    n_pref = 4
    n_blk = 3
    l_len = cfg.block_len
    n_clean = (n_blk - 1) * l_len  # 32 clean tokens (blocks 0 and 1)
    blk_slots = cfg.tokens_per_block  # 1+2+4+8+16 = 31
    s_tot = n_pref + n_clean + n_blk * blk_slots

    mask, pos = build_clean_ncm_mask_and_pos(
        n_blk, cfg.scales, l_len, n_prefix=n_pref, n_clean_tokens=n_clean
    )
    h_in = torch.randn((1, s_tot, cfg.d_model), requires_grad=True)
    h_out, _ = ncm.run_recurrent_trunk(h_in, mask, pos, n_loops=4)

    # 1. Probe NCM block 1, scale 1 (length 2, offsets 1..2 inside block 1):
    #    MUST have ZERO gradient w.r.t.:
    #      - clean tokens >= 16 (block 1 clean tokens!)
    #      - ALL of NCM block 0 and NCM block 2
    #      - finer scales >= 2 of NCM block 1 (offsets 3..30 inside block 1)
    blk1_start = n_pref + n_clean + 1 * blk_slots
    target = h_out[0, blk1_start + 1 : blk1_start + 3, :].sum()
    grad = torch.autograd.grad(target, h_in, retain_graph=True)[0][0].abs().max(dim=-1).values

    # Allowed sources MUST have non-zero signal
    assert float(grad[:n_pref].max().item()) > 0.0, "Prefix signal missing"
    assert float(grad[n_pref : n_pref + l_len].max().item()) > 0.0, "Past block-0 clean context missing"
    assert float(grad[blk1_start : blk1_start + 3].max().item()) > 0.0, "Same-block <= scale signal missing"

    # Forbidden sources MUST be EXACT 0.000e+00
    assert float(grad[n_pref + l_len : n_pref + n_clean].max().item()) == 0.0, "LEAK from block-1 clean tokens!"
    assert float(grad[n_pref + n_clean : blk1_start].max().item()) == 0.0, "LEAK from NCM block 0 scratch!"
    assert float(grad[blk1_start + 3 : blk1_start + blk_slots].max().item()) == 0.0, "LEAK from finer scales!"
    assert float(grad[blk1_start + blk_slots :].max().item()) == 0.0, "LEAK from future NCM block 2!"

    # 2. Probe Prefix slot 0: MUST NOT depend on any clean token or NCM block
    grad_p = torch.autograd.grad(h_out[0, 0, :].sum(), h_in)[0][0].abs().max(dim=-1).values
    assert float(grad_p[n_pref:].max().item()) == 0.0, "LEAK from text into visual prefix!"


def test_ncm_parallel_kv_cache_exact_parity_and_elbo(tmp_path: Path) -> None:
    """Verify exact numerical parity between fast KV-cached 7-pass parallel gen and uncached reference."""
    torch.manual_seed(2)
    rvq = MultiscaleRVQTokenizer(_tiny_rvq_cfg()).eval()
    ncm = RecurrentBlockNCM(_tiny_ncm_cfg(n_loops=3))
    x_blk = torch.randint(0, 256, (2, 3, 16))

    # Training forward/backward + exact ELBO identity check
    loss, st = ncm.forward_blocks(x_blk, rvq, n_loops=3)
    assert torch.isfinite(loss)
    expected_elbo = st["concept_nll"] + st["tok_ce"]
    assert torch.allclose(st["elbo_nll"], expected_elbo, atol=1e-5)
    loss.backward()
    assert ncm.tok_emb.weight.grad is not None
    assert ncm.tok_head.weight.grad is not None
    assert ncm.scale_heads[0].weight.grad is not None

    # Exact KV-cached vs uncached parity on arbitrary-length prompt + visual prefix!
    ncm.eval()
    ctx = torch.randint(0, 256, (2, 11))  # non-multiple of block_len!
    pref = torch.randn((2, 5, 64))
    tok_kv, codes_kv, cache_after, pos_after = ncm.generate_block_parallel(
        rvq,
        context_tokens=ctx,
        prefix_embeds=pref,
        n_loops=4,  # also exercises loop extrapolation beyond training R=3!
        temperature=0.0,
        use_kv_cache=True,
        commit_to_cache=True,
        device="cpu",
    )
    tok_ref, codes_ref, _, _ = ncm.generate_block_parallel(
        rvq,
        context_tokens=ctx,
        prefix_embeds=pref,
        n_loops=4,
        temperature=0.0,
        use_kv_cache=False,
        device="cpu",
    )
    assert torch.equal(tok_kv, tok_ref)
    for ck, cr in zip(codes_kv, codes_ref, strict=True):
        assert torch.equal(ck, cr)
    assert cache_after is not None and pos_after == 5 + 11 + 16
    assert cache_after["pre"][0][0].shape[2] == 5 + 11 + 16

    # Generate Block 2 incrementally from committed cache and verify exact parity vs full concat context!
    tok_b2_kv, _, _, _ = ncm.generate_block_parallel(
        rvq,
        past_cache=cache_after,
        past_pos_offset=pos_after,
        n_loops=4,
        temperature=0.0,
        use_kv_cache=True,
        device="cpu",
    )
    tok_b2_ref, _, _, _ = ncm.generate_block_parallel(
        rvq,
        context_tokens=torch.cat((ctx, tok_kv), dim=1),
        prefix_embeds=pref,
        n_loops=4,
        temperature=0.0,
        use_kv_cache=False,
        device="cpu",
    )
    assert torch.equal(tok_b2_kv, tok_b2_ref)

    # SafeTensors save/load roundtrip
    sd = ncm.save_safetensors_dir(tmp_path / "ncm")
    ncm2, _ = RecurrentBlockNCM.load_safetensors_dir(sd)
    ncm2.eval()
    tok_r2, _, _, _ = ncm2.generate_block_parallel(
        rvq, context_tokens=ctx, prefix_embeds=pref, n_loops=4, use_kv_cache=True, device="cpu"
    )
    assert torch.equal(tok_kv, tok_r2)


def test_vision_ncm_jepa_bridge_end_to_end(tmp_path: Path) -> None:
    """End-to-end multimodal test: 2D Visual Pyramid -> EMA-JEPA -> NCM Concept Pyramid + Parallel Caption."""
    torch.manual_seed(3)
    rvq = MultiscaleRVQTokenizer(_tiny_rvq_cfg()).eval()
    ncm = RecurrentBlockNCM(_tiny_ncm_cfg(n_loops=2))
    vis_cfg = VisionJepaConfig(
        patch_size=16,
        merge_size=2,
        d_vis=64,
        n_vis_layers=2,
        n_vis_heads=4,
        d_jepa=32,
        predictor_depth=1,
        predictor_heads=4,
        mask_ratio=0.5,
    )
    bridge = VisionNCMJepaBridge(vis_cfg, d_ncm=ncm.cfg.d_model)
    imgs = torch.randn((3, 3, 64, 64))  # 4x4 patches -> 2x2 merged -> 1+4=5 pyramid + 1 pred_c = 6 prefix slots
    x_blk = torch.randint(0, 256, (3, 1, 16))

    pref, z_pyr, pred_c = bridge.encode_visual_prefix(imgs)
    assert pref.shape == (3, 6, 64)
    assert z_pyr.shape == (3, 5, 32)
    assert pred_c.shape == (3, 32)

    ncm_loss, st = ncm.forward_blocks(x_blk, rvq, prefix_embeds=pref, n_loops=2)
    br_loss, b_st = bridge.compute_bridge_losses(imgs, st["h_blk_concepts"], pref, z_pyr, pred_c)
    total = ncm_loss + br_loss
    assert torch.isfinite(total)
    total.backward()
    assert bridge.vision_encoder.patch_embed.weight.grad is not None
    assert bridge.conn_lin1.weight.grad is not None
    assert "vis_off_cos" in b_st

    # EMA update + SafeTensors roundtrip
    before_ema = bridge.ema_vision_encoder.patch_embed.weight.clone()
    with torch.no_grad():
        bridge.vision_encoder.patch_embed.weight.add_(0.1)
    bridge.update_ema_(tau=0.5)
    assert not torch.allclose(before_ema, bridge.ema_vision_encoder.patch_embed.weight)

    sd = bridge.save_safetensors_dir(tmp_path / "vis_bridge")
    bridge2 = VisionNCMJepaBridge.load_safetensors_dir(sd).eval()
    bridge.eval()
    p1, _, _ = bridge.encode_visual_prefix(imgs)
    p2, _, _ = bridge2.encode_visual_prefix(imgs)
    assert torch.allclose(p1, p2, atol=1e-5)


@pytest.mark.parametrize("n_loops", [2, 4, 6])
def test_recurrent_depth_scaling(n_loops: int) -> None:
    rvq = MultiscaleRVQTokenizer(_tiny_rvq_cfg()).eval()
    ncm = RecurrentBlockNCM(_tiny_ncm_cfg(n_loops=n_loops))
    x_blk = torch.randint(0, 256, (2, 2, 16))
    loss, st = ncm.forward_blocks(x_blk, rvq, n_loops=n_loops)
    assert torch.isfinite(loss)
    assert st["h_blk_concepts"].shape == (4, 15, 64)
