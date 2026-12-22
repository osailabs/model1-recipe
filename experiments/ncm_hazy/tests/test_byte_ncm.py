"""Unit tests & exact zero-leakage Jacobian proofs for Teacher-Taught Byte-NCM."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from experiments.ncm_hazy.byte_ncm import (  # noqa: E402
    BYTE_EOD_ID,
    ByteMultiscaleRVQConfig,
    ByteMultiscaleRVQTokenizer,
    RecurrentBlockByteNCM,
    RecurrentBlockByteNCMConfig,
    decode_byte_ids,
    encode_text_to_bytes,
)
from experiments.ncm_hazy.ncm_model import VisionNCMJepaBridge, build_clean_ncm_mask_and_pos  # noqa: E402
from experiments.seed_v0_cpt.vision_jepa import VisionJepaConfig  # noqa: E402


def _tiny_byte_rvq_cfg() -> ByteMultiscaleRVQConfig:
    return ByteMultiscaleRVQConfig(
        block_len=32,
        d_model=64,
        n_heads=4,
        d_ff=128,
        n_enc_layers=2,
        n_dec_layers=2,
        enc_loops=2,
        dec_loops=2,
        scales=(1, 2, 4, 8),
        quant_mode="fsq",
        fsq_levels=(4, 4, 2),
        codebook_size=32,
        code_dim=16,
        d_teacher=48,
        dead_code_threshold=0.5,
        nested_dropout_prob=0.5,
    )


def _tiny_byte_ncm_cfg(*, n_loops: int = 3) -> RecurrentBlockByteNCMConfig:
    return RecurrentBlockByteNCMConfig(
        block_bytes=32,
        patch_size=4,  # 8 clean patches per 32-byte block
        scales=(1, 2, 4, 8),
        quant_mode="fsq",
        fsq_levels=(4, 4, 2),
        codebook_size=32,
        d_model=64,
        d_local=32,
        n_local_dec_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_preamble=1,
        n_core=2,
        n_coda=1,
        n_loops=n_loops,
        max_loop_adapters=6,
    )


def test_byte_encode_decode_roundtrip() -> None:
    s = "Solve: $$T_q(k) = \\frac{1}{\\sqrt{q}}$$ -> 42!"
    bs = encode_text_to_bytes(s, add_eod=True)
    assert bs[-1] == BYTE_EOD_ID
    assert decode_byte_ids(bs) == s


def test_teacher_taught_byte_rvq_forward_backward_and_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(0)
    rvq = ByteMultiscaleRVQTokenizer(_tiny_byte_rvq_cfg())
    xb = torch.randint(32, 122, (4, 32))
    th = torch.randn((4, 32, 48))
    sw = torch.rand((4, 32)).clamp(0.5, 3.0)
    st_gt = (torch.rand((4, 32)) < 0.25).float()

    loss, st = rvq(xb, teacher_h=th, teacher_surprisal_w=sw, is_tok_start=st_gt, apply_nested_dropout=False)
    assert torch.isfinite(loss)
    assert st["teacher_sem"].item() > 0.0
    assert st["boundary"].item() > 0.0
    loss.backward()
    assert rvq.byte_emb.weight.grad is not None
    assert rvq.teacher_sem_proj.weight.grad is not None
    assert rvq.boundary_head.weight.grad is not None

    # SafeTensors save/load exact code parity + FSQ lookup == quantize parity!
    rvq.eval()
    c1, p1 = rvq.encode_to_codes(xb)
    d0 = rvq.codebooks[0].lookup_and_upsample(c1[0], 32)
    assert torch.allclose(d0, p1[1], atol=1e-5)
    sd = rvq.save_safetensors_dir(tmp_path / "byte_rvq")
    rvq2, _ = ByteMultiscaleRVQTokenizer.load_safetensors_dir(sd)
    rvq2.eval()
    c2, _ = rvq2.encode_to_codes(xb)
    for a, b in zip(c1, c2, strict=True):
        assert torch.equal(a, b)


def test_byte_ncm_exact_zero_leakage_jacobian_proof() -> None:
    """Exact 0.000e+00 Jacobian proof across future blocks, current clean byte patches, & finer scales!"""
    torch.manual_seed(1)
    cfg = _tiny_byte_ncm_cfg(n_loops=3)
    ncm = RecurrentBlockByteNCM(cfg).eval()
    with torch.no_grad():
        for p in ncm.parameters():
            if p.ndim == 1 and torch.all(p == 0):
                p.fill_(0.5)

    n_pref = 4
    n_blk = 3
    p_blk = cfg.patches_per_block  # 8 clean patches per 32-byte block
    n_clean = (n_blk - 1) * p_blk  # 16 clean patches
    blk_slots = cfg.slots_per_block  # 1+2+4+8+8 = 23
    s_tot = n_pref + n_clean + n_blk * blk_slots

    mask, pos = build_clean_ncm_mask_and_pos(n_blk, cfg.scales, p_blk, n_prefix=n_pref, n_clean_tokens=n_clean)
    h_in = torch.randn((1, s_tot, cfg.d_model), requires_grad=True)
    h_out, _ = ncm.run_recurrent_trunk(h_in, mask, pos, n_loops=4)

    # Probe NCM block 1, scale 1 (offsets 1..2 inside block 1)
    blk1 = n_pref + n_clean + 1 * blk_slots
    grad = torch.autograd.grad(h_out[0, blk1 + 1 : blk1 + 3, :].sum(), h_in)[0][0].abs().max(dim=-1).values
    assert float(grad[:n_pref].max().item()) > 0.0
    assert float(grad[n_pref : n_pref + p_blk].max().item()) > 0.0
    assert float(grad[blk1 : blk1 + 3].max().item()) > 0.0
    # Strictly ZERO leakage from block-1 clean patches, block-0 NCM scratch, finer scales, or block-2!
    assert float(grad[n_pref + p_blk : n_pref + n_clean].max().item()) == 0.0
    assert float(grad[n_pref + n_clean : blk1].max().item()) == 0.0
    assert float(grad[blk1 + 3 : blk1 + blk_slots].max().item()) == 0.0
    assert float(grad[blk1 + blk_slots :].max().item()) == 0.0


def test_byte_ncm_kv_cache_parity_and_multimodal_jepa(tmp_path: Path) -> None:
    torch.manual_seed(2)
    rvq = ByteMultiscaleRVQTokenizer(_tiny_byte_rvq_cfg()).eval()
    ncm = RecurrentBlockByteNCM(_tiny_byte_ncm_cfg(n_loops=3))
    xb = torch.randint(32, 122, (2, 3, 32))

    loss, st = ncm.forward_blocks(xb, rvq, n_loops=3)
    assert torch.isfinite(loss)
    assert torch.allclose(st["elbo_nll_byte"], st["concept_nll_byte"] + st["byte_ce"], atol=1e-5)
    loss.backward()
    assert ncm.clean_patch_enc.byte_emb.weight.grad is not None
    assert ncm.byte_expander.byte_head.weight.grad is not None

    # Exact KV-cached vs uncached parity across 2 generated byte blocks with arbitrary non-multiple-of-4 prompt!
    ncm.eval()
    ctx = torch.randint(32, 122, (2, 19))  # 19 bytes -> padded to 20 -> 5 clean patches!
    pref = torch.randn((2, 6, 64))
    b1_kv, c1_kv, cache1, pos1 = ncm.generate_byte_block_parallel(
        rvq, context_bytes=ctx, prefix_embeds=pref, n_loops=4, use_kv_cache=True, commit_to_cache=True, device="cpu"
    )
    b1_ref, c1_ref, _, _ = ncm.generate_byte_block_parallel(
        rvq, context_bytes=ctx, prefix_embeds=pref, n_loops=4, use_kv_cache=False, device="cpu"
    )
    assert torch.equal(b1_kv, b1_ref)
    for a, b in zip(c1_kv, c1_ref, strict=True):
        assert torch.equal(a, b)
    assert cache1 is not None and pos1 == 6 + 5 + 8

    # VisionNCMJepaBridge plugs directly into RecurrentBlockByteNCM!
    ncm.train()
    vis_cfg = VisionJepaConfig(
        patch_size=16, merge_size=2, d_vis=64, n_vis_layers=2, n_vis_heads=4, d_jepa=32, predictor_depth=1, predictor_heads=4
    )
    bridge = VisionNCMJepaBridge(vis_cfg, d_ncm=ncm.cfg.d_model)
    imgs = torch.randn((3, 3, 64, 64))
    cap_b = torch.randint(32, 122, (3, 1, 32))
    v_pref, z_pyr, pred_c = bridge.encode_visual_prefix(imgs)
    l_n, st_n = ncm.forward_blocks(cap_b, rvq, prefix_embeds=v_pref, n_loops=2)
    l_b, _ = bridge.compute_bridge_losses(imgs, st_n["h_blk_concepts"], v_pref, z_pyr, pred_c)
    (l_n + l_b).backward()
    assert bridge.vision_encoder.patch_embed.weight.grad is not None

    sd = ncm.save_safetensors_dir(tmp_path / "byte_ncm")
    ncm2, _ = RecurrentBlockByteNCM.load_safetensors_dir(sd)
    ncm2.eval()
    ncm.eval()
    b1_r2, _, _, _ = ncm2.generate_byte_block_parallel(
        rvq, context_bytes=ctx, prefix_embeds=pref, n_loops=4, use_kv_cache=True, device="cpu"
    )
    assert torch.equal(b1_kv, b1_r2)
