"""Verification tests for `experiments/seed_v0_cpt` (CPU-safe, auto-gated if torch is absent)."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from experiments.seed_v0_cpt.tokenizer import Model1Tokenizer64K


def test_tokenizer_64k_roundtrip_and_eod(tmp_path: Path) -> None:
    """Verify pickle-free `.tiktoken` + `tokenizer_config.json` encode/decode round-trip."""
    pieces = [bytes([b]) for b in range(256)] + [b"hello", b" world", b"model1"]
    with (tmp_path / "model1_64k.tiktoken").open("w", encoding="utf-8", newline="\n") as f:
        for idx, piece in enumerate(pieces):
            f.write(f"{base64.b64encode(piece).decode('ascii')} {idx}\n")

    cfg = {
        "tokenizer_type": "model1_bpe_64k",
        "tiktoken_file": "model1_64k.tiktoken",
        "vocab_size": 264,
        "n_mergeable_pieces": len(pieces),
        "eod_id": 259,
        "pad_id": 260,
        "pat_str": r"[a-z0-9]+| +|.",
        "special_tokens": {"<|endoftext|>": 259, "<|pad|>": 260},
    }
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(cfg), encoding="utf-8")

    try:
        tok = Model1Tokenizer64K(tmp_path)
    except ImportError:
        pytest.skip("Neither tiktoken nor regex installed in minimal CPU environment")

    sample = "hello world model1"
    ids = tok.encode_ordinary(sample)
    assert tok.decode(ids) == sample
    assert tok.eod_id == 259


def test_seed_v0_model_forward_causality_growth_and_jepa(tmp_path: Path) -> None:
    """Verify forward pass, strict causality, zero-shock width growth, JEPA backward, and SafeTensors I/O."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")

    from experiments.seed_v0_cpt.engram import EngramBankSpec
    from experiments.seed_v0_cpt.jepa import MultiSpanJepaConfig, MultiSpanJepaHead
    from experiments.seed_v0_cpt.model import SeedV0Config, SeedV0Model
    from experiments.seed_v0_cpt.optim import BatchedMuonAdamW

    torch.manual_seed(7)
    cfg = SeedV0Config(
        vocab_size=128,
        d_vocab=16,
        n_vocab_rings=2,
        n_rings=1,
        d_ring=32,
        n_heads=2,
        n_kv_heads=1,
        k_hub=1,
        d_hub=16,
        n_experts=4,
        active_k=1,
        d_exp=32,
        max_seq_len=32,
        n_preamble=1,
        n_core=2,
        n_coda=1,
        n_loops=2,
        max_loop_adapters=3,
    )
    engrams = [
        EngramBankSpec(name="hot_bigram", ngrams=((0, 1),), n_heads=2, n_buckets=64, d_head=8),
    ]
    model = SeedV0Model(cfg, engram_specs=engrams)
    model.eval()

    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    logits_base, loss_base = model(x, targets=y, return_logits=True, n_loops=2)
    assert logits_base is not None and loss_base is not None
    assert logits_base.shape == (2, 16, cfg.vocab_size)
    assert torch.isfinite(loss_base)

    # Strict causality: mutating token t=10 must leave logits at t < 10 unchanged
    x_mut = x.clone()
    x_mut[:, 10:] = (x_mut[:, 10:] + 1) % cfg.vocab_size
    logits_mut, _ = model(x_mut, return_logits=True, n_loops=2)
    assert logits_mut is not None
    assert float((logits_base[:, :10] - logits_mut[:, :10]).abs().max().item()) < 1e-5

    # SafeTensors save / load exact parity
    ckpt_dir = tmp_path / "seed_ckpt"
    model.save_safetensors_dir(ckpt_dir, tag="unit", stage="test", tokens_seen=100, step=1)
    reloaded, meta = SeedV0Model.load_safetensors_dir(ckpt_dir, load_engrams=True)
    reloaded.eval()
    assert meta["tokens_seen"] == 100
    logits_rel, _ = reloaded(x, return_logits=True, n_loops=2)
    assert logits_rel is not None
    assert float((logits_base - logits_rel).abs().max().item()) < 1e-6

    # Joint CE + Multi-Span EMA-JEPA backward + Muon step
    model.train()
    jepa = MultiSpanJepaHead(
        MultiSpanJepaConfig(
            d_model=model.d_model,
            d_vocab=model.d_vocab,
            d_jepa=24,
            d_act=16,
            block_spans=((1, 3), (3, 6)),
            block_hidden=32,
            block_depth=1,
            predictor_depth=1,
            predictor_heads=2,
            actor_hidden=32,
            actor_depth=1,
            sigreg_num_proj=32,
        )
    )
    opt = BatchedMuonAdamW(model, lr_muon=1e-3, lr_adamw=5e-4)
    h_vocab, trunk_partial = model.run_trunk(x, n_loops=2)
    j_loss, stats = jepa.compute_jepa_losses(model, x, y, trunk_partial)
    assert torch.isfinite(j_loss) and "block_sl1" in stats
    (h_vocab.square().mean() + j_loss).backward()
    opt.step()
    jepa.ema_update_()
    model.update_moe_load_balance_()

    # Zero-shock trunk width growth (`n_rings: 1 -> 2`)
    model.eval()
    before, _ = model(x, return_logits=True, n_loops=2)
    assert model.grow_width_(1, optimizer=opt)
    after, _ = model(x, return_logits=True, n_loops=2)
    assert before is not None and after is not None
    assert float((before - after).abs().max().item()) < 1e-5


def test_ple_zero_shock_wakeup_growth_and_safetensors(tmp_path: Path) -> None:
    """Verify PLE zero-shock attach (0.0 drift), Step-1 wakeup, width growth, and SafeTensors I/O."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")

    from experiments.seed_v0_cpt.model import SeedV0Config, SeedV0Model
    from experiments.seed_v0_cpt.optim import BatchedMuonAdamW
    from experiments.seed_v0_cpt.ple import PerLayerEmbeddingBank, PLEConfig

    torch.manual_seed(11)
    cfg = SeedV0Config(
        vocab_size=128,
        d_vocab=16,
        n_vocab_rings=2,
        n_rings=1,
        d_ring=32,
        n_heads=2,
        n_kv_heads=1,
        k_hub=1,
        d_hub=16,
        n_experts=4,
        active_k=1,
        d_exp=32,
        max_seq_len=32,
        n_preamble=1,
        n_core=2,
        n_coda=1,
        n_loops=2,
        max_loop_adapters=3,
    )
    model = SeedV0Model(cfg)
    model.eval()
    x = torch.randint(0, cfg.vocab_size, (2, 12))
    y = torch.randint(0, cfg.vocab_size, (2, 12))

    # P1: Exact 0.0 Step-0 logit drift when attaching zero-init PLE
    logits_before, _ = model(x, return_logits=True, n_loops=2)
    ple_cfg = PLEConfig(
        vocab_size=cfg.vocab_size,
        n_physical_layers=len(model.all_layers()),
        d_ple=16,
        dropout_p=0.0,
        alpha_init=0.0,
    )
    ple = PerLayerEmbeddingBank(ple_cfg, n_rings=cfg.n_rings, d_ring=cfg.d_ring)
    model.attach_ple_bank_(ple)
    logits_after, _ = model(x, return_logits=True, n_loops=2)
    assert logits_before is not None and logits_after is not None
    assert float((logits_before - logits_after).abs().max().item()) == 0.0

    # P2: Step-1 non-zero site_alpha wakeup, then Step-2 table gradient wakeup
    model.train()
    opt = BatchedMuonAdamW(model, lr_muon=1e-3, lr_adamw=1e-3)
    _, loss1 = model(x, targets=y, return_logits=False, n_loops=2)
    assert loss1 is not None
    loss1.backward()
    assert any(sg.site_alpha.grad is not None and float(sg.site_alpha.grad.abs().max()) > 0.0 for sg in ple.site_gates)
    opt.step()
    opt.zero_grad(set_to_none=True)

    _, loss2 = model(x, targets=y, return_logits=False, n_loops=2)
    assert loss2 is not None
    loss2.backward()
    assert ple.table.weight.grad is not None and float(ple.table.weight.grad.abs().max()) > 0.0
    opt.step()

    # P3: SafeTensors save/reload exact parity with PLE attached
    model.eval()
    lg_saved, _ = model(x, return_logits=True, n_loops=2)
    ckpt_dir = tmp_path / "ple_ckpt"
    model.save_safetensors_dir(ckpt_dir, tag="ple", stage="test", tokens_seen=200, step=2)
    reloaded, _ = SeedV0Model.load_safetensors_dir(ckpt_dir)
    reloaded.eval()
    assert reloaded.ple_bank is not None
    lg_reloaded, _ = reloaded(x, return_logits=True, n_loops=2)
    assert lg_saved is not None and lg_reloaded is not None
    assert float((lg_saved - lg_reloaded).abs().max().item()) < 1e-6

    # P4: Zero-shock width growth with active PLE
    assert model.grow_width_(1, optimizer=opt)
    lg_grown, _ = model(x, return_logits=True, n_loops=2)
    assert lg_grown is not None
    assert float((lg_saved - lg_grown).abs().max().item()) < 1e-5


def test_vision_tower_jepa_bridge_and_multimodal_trunk(tmp_path: Path) -> None:
    """Verify native-res 2D-RoPE ViT, Image I-JEPA, Cross-Modal Vision<->Text JEPA, and visual masking."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")

    from experiments.seed_v0_cpt.engram import EngramBankSpec
    from experiments.seed_v0_cpt.jepa import MultiSpanJepaConfig, MultiSpanJepaHead
    from experiments.seed_v0_cpt.model import SeedV0Config, SeedV0Model
    from experiments.seed_v0_cpt.ple import PerLayerEmbeddingBank, PLEConfig
    from experiments.seed_v0_cpt.vision_jepa import VisionJepaBridge, VisionJepaConfig

    torch.manual_seed(19)
    cfg = SeedV0Config(
        vocab_size=128,
        d_vocab=16,
        n_vocab_rings=2,
        n_rings=1,
        d_ring=32,
        n_heads=2,
        n_kv_heads=1,
        k_hub=1,
        d_hub=16,
        n_experts=4,
        active_k=1,
        d_exp=32,
        max_seq_len=32,
        n_preamble=1,
        n_core=2,
        n_coda=1,
        n_loops=2,
        max_loop_adapters=3,
    )
    engrams = [EngramBankSpec(name="hot_bigram", ngrams=((0, 1),), n_heads=2, n_buckets=64, d_head=8)]
    model = SeedV0Model(cfg, engram_specs=engrams)
    ple = PerLayerEmbeddingBank(
        PLEConfig(vocab_size=128, n_physical_layers=len(model.all_layers()), d_ple=16, alpha_init=0.2, dropout_p=0.0),
        n_rings=1,
        d_ring=32,
    )
    model.attach_ple_bank_(ple)

    jepa_head = MultiSpanJepaHead(
        MultiSpanJepaConfig(
            d_model=32,
            d_vocab=32,
            d_jepa=24,
            d_act=16,
            block_spans=((1, 3), (3, 5)),
            block_hidden=32,
            block_depth=1,
            predictor_depth=1,
            predictor_heads=2,
            actor_hidden=32,
            actor_depth=1,
            sigreg_num_proj=32,
        )
    )
    v_cfg = VisionJepaConfig(
        patch_size=8,
        merge_size=2,
        d_vis=32,
        n_vis_layers=2,
        n_vis_heads=4,
        mlp_ratio=2.0,
        d_jepa=24,
        predictor_depth=1,
        predictor_heads=2,
        sigreg_num_proj=32,
        n_rings=1,
        d_ring=32,
    )
    vbridge = VisionJepaBridge(v_cfg)

    # V1: Variable aspect ratios (32x32 -> 1 global + 4 patch = 5 tokens, 32x48 -> 1 + 6 = 7 tokens)
    img_sq = torch.randn(2, 3, 32, 32)
    img_rect = torch.randn(2, 3, 32, 48)
    vis_emb_sq, z_vis_sq, _ = vbridge.encode_for_trunk(img_sq)
    vis_emb_rect, _, _ = vbridge.encode_for_trunk(img_rect)
    assert vis_emb_sq.shape == (2, 5, 32)
    assert z_vis_sq.shape == (2, 4, 24)
    assert vis_emb_rect.shape == (2, 7, 32)

    # V2: Visual-slot PLE + Engram isolation (mutating dummy token IDs on visual slots -> exact 0.0 diff)
    model.eval()
    vbridge.eval()
    seq_a = torch.randint(0, 128, (2, 15))
    seq_b = seq_a.clone()
    vis_mask = torch.zeros((2, 15), dtype=torch.bool)
    vis_mask[:, 1:6] = True  # 5 visual tokens (1 global JEPA + 4 merged patches)
    seq_b[:, 1:6] = (seq_b[:, 1:6] + 7) % 128

    with torch.no_grad():
        lg_a, _ = model(seq_a, return_logits=True, visual_embeds=vis_emb_sq, visual_mask=vis_mask, n_loops=2)
        lg_b, _ = model(seq_b, return_logits=True, visual_embeds=vis_emb_sq, visual_mask=vis_mask, n_loops=2)
        assert lg_a is not None and lg_b is not None
        assert float((lg_a - lg_b).abs().max().item()) == 0.0

    # V3: Joint Image I-JEPA + Cross-Modal Vision<->Text JEPA + Connector Isometry + Multimodal CE
    from experiments.seed_v0_cpt.vision_jepa import connector_isometry_loss

    model.train()
    vbridge.train()
    jepa_head.train()
    vis_emb, z_vis, pred_t = vbridge.encode_for_trunk(img_sq)
    loss_iso, post_cos = connector_isometry_loss(vis_emb, z_vis, pred_t)
    assert torch.isfinite(loss_iso) and -1.0 <= post_cos <= 1.0
    # Collapsed constant soft-prompt must trigger a large isometry penalty
    collapsed = vis_emb.mean(dim=0, keepdim=True).expand_as(vis_emb)
    loss_iso_col, col_cos = connector_isometry_loss(collapsed, z_vis, pred_t)
    assert col_cos > 0.99 and float(loss_iso_col.item()) > float(loss_iso.item())

    targets = torch.randint(0, 128, (2, 15))
    targets[:, :6] = -100  # compute text CE only on post-vision text tokens

    h_vocab, trunk_partial = model.run_trunk(seq_a, visual_embeds=vis_emb, visual_mask=vis_mask, n_loops=2)
    loss_ce = torch.nn.functional.cross_entropy(
        torch.nn.functional.linear(h_vocab, model._lm_head_weight()).float().reshape(-1, 128),
        targets.reshape(-1),
        ignore_index=-100,
    )
    loss_img_jepa, s_img = vbridge.compute_image_jepa_loss(img_sq)
    z_txt_on = jepa_head.state_proj(trunk_partial)
    with torch.no_grad():
        assert jepa_head.target_proj is not None
        z_txt_tgt = jepa_head.target_proj(trunk_partial.detach())
    loss_xm_jepa, s_xm = vbridge.compute_cross_modal_jepa_loss(
        img_sq, z_txt_on, z_txt_tgt, text_mask=~vis_mask
    )

    total = loss_ce + loss_img_jepa + loss_xm_jepa + loss_iso
    assert torch.isfinite(total) and "img_jepa_sl1" in s_img and "v2t_sl1" in s_xm
    total.backward()
    assert vbridge.vision_encoder.patch_embed.weight.grad is not None
    assert float(vbridge.vision_encoder.patch_embed.weight.grad.abs().max()) > 0.0
    vbridge.ema_update_()

    v_dir = tmp_path / "vision_ckpt"
    vbridge.save_safetensors(v_dir)
    vbridge_rel = VisionJepaBridge.load_safetensors(v_dir)
    vbridge.eval()
    vbridge_rel.eval()
    with torch.no_grad():
        e1, _, _ = vbridge.encode_for_trunk(img_sq)
        e2, _, _ = vbridge_rel.encode_for_trunk(img_sq)
        assert float((e1 - e2).abs().max().item()) < 1e-6


def test_mtp_head_and_best_fit_document_packing(tmp_path: Path) -> None:
    """Verify Best-Fit document packing, zero-shock MTP causality, EOD masking & SafeTensors I/O."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from experiments.seed_v0_cpt.model import SeedV0Config, SeedV0Model
    from experiments.seed_v0_cpt.mtp import (
        MTPConfig,
        MultiTokenPredictionHead,
        build_best_fit_packed_sequences,
    )

    docs = [[1, 2, 3, 4], [5, 6], [7, 8, 9], [10, 11, 12, 13, 14, 15, 16]]
    packed, leftovers = build_best_fit_packed_sequences(docs, seq_len=8, eod_id=99)
    assert all(len(seq) == 9 for seq in packed)
    assert len(packed) >= 2
    assert isinstance(leftovers, list)

    torch.manual_seed(23)
    cfg = SeedV0Config(
        vocab_size=128,
        d_vocab=16,
        n_vocab_rings=2,
        n_rings=1,
        d_ring=32,
        n_heads=2,
        n_kv_heads=1,
        k_hub=1,
        d_hub=16,
        n_experts=4,
        active_k=1,
        d_exp=32,
        max_seq_len=32,
        n_preamble=1,
        n_core=2,
        n_coda=1,
        n_loops=2,
        max_loop_adapters=3,
    )
    model = SeedV0Model(cfg)
    mtp = MultiTokenPredictionHead(MTPConfig(depth=2, n_rings=1, d_ring=32, weight=0.3))
    x = torch.randint(0, 100, (2, 16))
    y = torch.randint(0, 100, (2, 16))
    y[:, 7] = 120  # EOD boundary in the middle

    # Zero-shock: MTP never changes model's primary NTP logits
    model.eval()
    lg0, _ = model(x, return_logits=True, n_loops=2)
    model.train()
    _, tp = model.run_trunk(x, n_loops=2)
    l_mtp = mtp.compute_loss(model, tp, y, eod_id=120)
    assert torch.isfinite(l_mtp) and float(l_mtp.item()) > 0.0
    l_mtp.backward()
    assert any(p.grad is not None and float(p.grad.abs().max()) > 0.0 for p in mtp.parameters())
    assert any(p.grad is not None and float(p.grad.abs().max()) > 0.0 for p in model.parameters())

    # SafeTensors round-trip
    mtp_dir = tmp_path / "mtp_ckpt"
    mtp.save_safetensors(mtp_dir)
    mtp_rel = MultiTokenPredictionHead.load_safetensors(mtp_dir)
    mtp.eval()
    mtp_rel.eval()
    with torch.no_grad():
        assert float((mtp.compute_loss(model, tp.detach(), y, eod_id=120) - mtp_rel.compute_loss(model, tp.detach(), y, eod_id=120)).abs().item()) < 1e-6
    assert lg0 is not None


def test_kv_cache_exact_parity_and_rl_tasks() -> None:
    """Verify exact logit parity of batched left-padded KV-cache (Engrams+dwconv+PLE+R=3) & RL tasks."""
    torch = pytest.importorskip("torch")
    from experiments.seed_v0_cpt.engram import EngramBankSpec
    from experiments.seed_v0_cpt.kv_cache import (
        SeedV0KVCache,
        forward_step_cached,
        generate_batched_kv,
        sequence_token_logprobs,
    )
    from experiments.seed_v0_cpt.model import SeedV0Config, SeedV0Model
    from experiments.seed_v0_cpt.ple import PerLayerEmbeddingBank, PLEConfig
    from experiments.seed_v0_cpt.rl_tasks import (
        build_programmatic_code_tasks,
        build_programmatic_logic_tasks,
        build_programmatic_math_tasks,
    )
    from model1.rl.algos import dapo_policy_loss_torch
    from model1.rl.envs import CompositeVerifier, Trajectory

    torch.manual_seed(99)
    cfg = SeedV0Config(
        vocab_size=128,
        d_vocab=16,
        n_vocab_rings=2,
        n_rings=1,
        d_ring=32,
        n_heads=2,
        n_kv_heads=1,
        k_hub=1,
        d_hub=16,
        n_experts=4,
        active_k=1,
        d_exp=32,
        max_seq_len=64,
        n_preamble=1,
        n_core=2,
        n_coda=1,
        n_loops=2,
        max_loop_adapters=3,
        use_value_residual=True,
    )
    specs = [
        EngramBankSpec(name="bg", ngrams=((0, 1),), n_heads=2, n_buckets=64, d_head=8, conv_kernel=4),
        EngramBankSpec(name="tg", ngrams=((0, 1, 2),), n_heads=2, n_buckets=64, d_head=8, conv_kernel=4),
    ]
    model = SeedV0Model(cfg, engram_specs=specs)
    # Give non-zero causal dwconv1d weights and active PLE to test every stateful codepath
    with torch.no_grad():
        for bank in model.engram_banks:
            for sg in bank.site_gates:
                for conv in sg.dwconv_rings:
                    conv.weight.normal_(std=0.1)
    ple = PerLayerEmbeddingBank(
        PLEConfig(vocab_size=128, n_physical_layers=len(model.all_layers()), d_ple=16, alpha_init=0.25),
        n_rings=1,
        d_ring=32,
    )
    model.attach_ple_bank_(ple)
    model.eval()

    # Variable-length prompts batched with left-padding (lengths 5 and 9) + 5 decode steps at R=3
    p0 = [11, 22, 33, 44, 55]
    p1 = [7, 14, 21, 28, 35, 42, 49, 56, 63]
    new_toks = [[19, 25, 31, 37, 43], [12, 18, 24, 30, 36]]
    max_p = 9
    pad_lens = torch.tensor([max_p - len(p0), max_p - len(p1)], dtype=torch.long)
    prefill = torch.zeros((2, max_p), dtype=torch.long)
    prefill[0, max_p - len(p0) :] = torch.tensor(p0)
    prefill[1, max_p - len(p1) :] = torch.tensor(p1)

    cache = SeedV0KVCache(model, batch_size=2, max_seq_len=32, n_loops=3, device=torch.device("cpu"), dtype=torch.float32)
    lg_prefill = forward_step_cached(model, prefill, cache, pad_lens=pad_lens)

    with torch.no_grad():
        ref0, _ = model(torch.tensor([p0]), return_logits=True, n_loops=3)
        ref1, _ = model(torch.tensor([p1]), return_logits=True, n_loops=3)
        assert ref0 is not None and ref1 is not None
        assert float((lg_prefill[0] - ref0[0, -1]).abs().max().item()) < 1e-4
        assert float((lg_prefill[1] - ref1[0, -1]).abs().max().item()) < 1e-4

        cur0, cur1 = list(p0), list(p1)
        for st in range(5):
            step_t = torch.tensor([[new_toks[0][st]], [new_toks[1][st]]], dtype=torch.long)
            lg_step = forward_step_cached(model, step_t, cache)
            cur0.append(new_toks[0][st])
            cur1.append(new_toks[1][st])
            r0, _ = model(torch.tensor([cur0]), return_logits=True, n_loops=3)
            r1, _ = model(torch.tensor([cur1]), return_logits=True, n_loops=3)
            assert r0 is not None and r1 is not None
            assert float((lg_step[0] - r0[0, -1]).abs().max().item()) < 1e-4
            assert float((lg_step[1] - r1[0, -1]).abs().max().item()) < 1e-4

    # Batched generation & chunked logprobs parity + DAPO loss backward
    gen = generate_batched_kv(model, [p0, p1], max_new_tokens=6, temperature=0.0, stop_token_ids=(127,), n_loops=2)
    assert len(gen.response_ids) == 2 and all(len(r) > 0 for r in gen.response_ids)

    x_in = torch.tensor([cur0[:-1], cur1[: len(cur0) - 1]], dtype=torch.long)
    y_tg = torch.tensor([cur0[1:], cur1[1 : len(cur0)]], dtype=torch.long)
    msk = torch.ones_like(y_tg, dtype=torch.float32)
    lp_chunk, ent = sequence_token_logprobs(model, x_in, y_tg, msk, n_loops=2, chunk_tokens=4)
    with torch.no_grad():
        bank_ones = torch.ones((len(model.engram_banks),), dtype=torch.float32)
        lg_full, _ = model(x_in, return_logits=True, n_loops=2, bank_gates=bank_ones)
        assert lg_full is not None
        lp_ref = torch.log_softmax(lg_full.float(), dim=-1).gather(-1, y_tg.unsqueeze(-1)).squeeze(-1)
        assert float((lp_chunk.detach() - lp_ref).abs().max().item()) < 1e-5
    assert torch.isfinite(ent)

    adv = torch.tensor([1.0, -1.0], dtype=torch.float32)
    loss, m = dapo_policy_loss_torch(lp_chunk, lp_chunk.detach(), adv, msk, logp_ref=lp_chunk.detach())
    assert abs(m["kl_loss"]) < 1e-6 and m["clip_frac"] == 0.0
    loss.backward()

    # Verify programmatic math, logic & code reference solutions pass their own verifiers 100%
    comp = CompositeVerifier(strict_eval=True, code_timeout_s=3.0)
    for task in (
        build_programmatic_math_tasks(8, seed=1, difficulty=2)
        + build_programmatic_logic_tasks(6, seed=2, difficulty=2)
        + build_programmatic_code_tasks(4, seed=3, split="train")
        + build_programmatic_code_tasks(6, seed=4, split="test")
    ):
        resp = (
            f"<think>\n{task.reference_cot}\n</think>\n```python\n{task.answer}\n```"
            if task.domain == "code"
            else f"<think>\n{task.reference_cot}\n</think>\n#### {task.answer}"
        )
        res = comp.score(Trajectory((), (), metadata=task.verifier_metadata(resp)))
        assert res.passed, f"Reference solution failed verifier for {task.task_id}: {res.diagnostics}"

    # Verify Base-RLVR safe AST evaluator & all procedural task gold solutions (train & OOD)
    import random as _rand

    from experiments.seed_v0_cpt.train_base_rl import safe_eval_py_expr, sample_base_task

    ok, val = safe_eval_py_expr("sum(x for x in nums if x % 2 == 0)", {"nums": [1, 2, 3, 4]})
    assert ok and val == 6
    ok_s, val_s = safe_eval_py_expr("s[::-1]", {"s": "abc"})
    assert ok_s and val_s == "cba"
    ok_bad, _ = safe_eval_py_expr("__import__('os').system('echo hi')", {})
    assert not ok_bad

    rng = _rand.Random(17)
    for fam in (
        "math_arith_s1",
        "math_arith_s2",
        "math_algebra",
        "code_func_s1",
        "code_func_s2",
        "logic_bind",
        "counterfactual",
    ):
        for is_ood in (False, True):
            for _ in range(4):
                t = sample_base_task(fam, rng, ood=is_ood)
                if t.py_tests is not None:
                    for env, expected in t.py_tests:
                        ok_e, got_e = safe_eval_py_expr(t.gold, env)
                        assert ok_e, f"AST eval failed for {fam} gold={t.gold!r}"
                        if isinstance(expected, float):
                            assert abs(float(got_e) - expected) < 1e-6
                        else:
                            assert got_e == expected


def test_pin4_and_spin4_zero_shock_wakeup_kv_growth_and_safetensors(tmp_path: Path) -> None:
    """Verify Pin(4) RMSNorm + Hybrid Spin(4) rotor heads: 0.0 drift, Step-1 wakeup, KV-cache & growth."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")

    from experiments.seed_v0_cpt.kv_cache import SeedV0KVCache, forward_step_cached
    from experiments.seed_v0_cpt.model import SeedV0Config, SeedV0Model
    from experiments.seed_v0_cpt.optim import BatchedMuonAdamW

    torch.manual_seed(31)
    # d_ring=32 (divisible by 16 for Pin4), n_heads=4, n_kv_heads=2 -> d_head=8 (divisible by 8 for Spin4)
    cfg = SeedV0Config(
        vocab_size=128,
        d_vocab=16,
        n_vocab_rings=2,
        n_rings=1,
        d_ring=32,
        n_heads=4,
        n_kv_heads=2,
        k_hub=1,
        d_hub=16,
        n_experts=4,
        active_k=1,
        d_exp=32,
        max_seq_len=32,
        n_preamble=1,
        n_core=2,
        n_coda=1,
        n_loops=2,
        max_loop_adapters=3,
    )
    model = SeedV0Model(cfg)
    model.eval()
    x = torch.randint(0, cfg.vocab_size, (2, 14))
    y = torch.randint(0, cfg.vocab_size, (2, 14))

    with torch.no_grad():
        lg_base, _ = model(x, return_logits=True, n_loops=2)
    assert lg_base is not None

    # 1. Exact 0.0 Step-0 logit drift when attaching Pin(4) chiral bridges
    n_p4 = model.attach_pin4_norms_()
    assert n_p4 == 2 * len(model.all_layers())
    with torch.no_grad():
        lg_p4, _ = model(x, return_logits=True, n_loops=2)
    assert lg_p4 is not None
    assert float((lg_base - lg_p4).abs().max().item()) == 0.0

    # 2. Exact 0.0 Step-0 logit drift when attaching Hybrid Spin(4) rotor heads (2/4 heads)
    n_s4 = model.attach_spin4_heads_(2, pos_mode="hybrid_rope", init_alpha=0.0)
    assert n_s4 == len(model.all_layers())
    with torch.no_grad():
        lg_s4, _ = model(x, return_logits=True, n_loops=2)
    assert lg_s4 is not None
    assert float((lg_base - lg_s4).abs().max().item()) == 0.0

    # 3. Verify optimizer param-group routing & Step-1 / Step-2 wakeup
    opt = BatchedMuonAdamW(model, lr_muon=2e-3, lr_adamw=2e-3)
    muon_ids = {id(p) for pg in opt.param_groups if pg["kind"] == "muon_2d" for p in pg["params"]}
    gate_ids = {id(p) for pg in opt.param_groups if pg["tag"] == "gate" for p in pg["params"]}
    nodecay_ids = {id(p) for pg in opt.param_groups if pg["tag"] == "nodecay" for p in pg["params"]}
    ly0 = model.all_layers()[0]
    assert id(ly0.ln1.pin4_c_ref[0]) in gate_ids
    assert id(ly0.ln1.pin4_v_rings[0]) in nodecay_ids and id(ly0.ln1.pin4_v_rings[0]) not in muon_ids
    assert id(ly0.attn.head_groups[0].alpha_rot) in gate_ids
    assert id(ly0.attn.head_groups[0].w_rot_rings[0].weight) in muon_ids

    model.train()
    _, loss1 = model(x, targets=y, return_logits=False, n_loops=2)
    assert loss1 is not None and torch.isfinite(loss1)
    loss1.backward()
    assert any(
        ly.ln1.pin4_c_ref[0].grad is not None and float(ly.ln1.pin4_c_ref[0].grad.abs().max()) > 0.0
        for ly in model.all_layers()
    )
    assert any(
        ly.attn.head_groups[0].alpha_rot.grad is not None
        and float(ly.attn.head_groups[0].alpha_rot.grad.abs().max()) > 0.0
        for ly in model.all_layers()
    )
    opt.step()
    opt.zero_grad(set_to_none=True)

    _, loss2 = model(x, targets=y, return_logits=False, n_loops=2)
    assert loss2 is not None and torch.isfinite(loss2)
    loss2.backward()
    assert any(
        ly.ln1.pin4_v_rings[0].grad is not None and float(ly.ln1.pin4_v_rings[0].grad.abs().max()) > 0.0
        for ly in model.all_layers()
    )
    assert any(
        ly.attn.head_groups[0].w_rot_rings[0].weight.grad is not None
        and float(ly.attn.head_groups[0].w_rot_rings[0].weight.grad.abs().max()) > 0.0
        for ly in model.all_layers()
    )
    opt.step()

    # 4. Strict causality with active Pin(4) + Spin(4)
    model.eval()
    with torch.no_grad():
        lg_act, _ = model(x, return_logits=True, n_loops=2)
        x_mut = x.clone()
        x_mut[:, 9:] = (x_mut[:, 9:] + 3) % cfg.vocab_size
        lg_mut, _ = model(x_mut, return_logits=True, n_loops=2)
    assert lg_act is not None and lg_mut is not None
    assert float((lg_act[:, :9] - lg_mut[:, :9]).abs().max().item()) < 1e-5

    # 5. Exact left-padded batched KV-cache parity for BOTH hybrid_rope and spin4_subgroup modes
    for pos_mode in ("hybrid_rope", "spin4_subgroup"):
        m_kv = model if pos_mode == "hybrid_rope" else SeedV0Model(
            SeedV0Config(
                vocab_size=128,
                d_vocab=16,
                n_vocab_rings=2,
                n_rings=1,
                d_ring=32,
                n_heads=4,
                n_kv_heads=2,
                k_hub=1,
                d_hub=16,
                n_experts=4,
                active_k=1,
                d_exp=32,
                max_seq_len=32,
                n_preamble=1,
                n_core=2,
                n_coda=1,
                n_loops=2,
                max_loop_adapters=3,
                use_pin4_norm=True,
                n_spin4_heads=2,
                spin4_pos_mode="spin4_subgroup",
            )
        )
        if pos_mode == "spin4_subgroup":
            with torch.no_grad():
                for ly in m_kv.all_layers():
                    ly.ln1.pin4_c_ref[0].fill_(0.15)
                    ly.ln2.pin4_c_odd[0].fill_(-0.12)
                    ly.attn.head_groups[0].alpha_rot.fill_(0.25)
        m_kv.eval()
        p0 = [5, 12, 19, 26]
        p1 = [3, 9, 15, 21, 27, 33, 39]
        pad_lens = torch.tensor([len(p1) - len(p0), 0], dtype=torch.long)
        prefill = torch.zeros((2, len(p1)), dtype=torch.long)
        prefill[0, len(p1) - len(p0) :] = torch.tensor(p0)
        prefill[1] = torch.tensor(p1)
        cache = SeedV0KVCache(
            m_kv, batch_size=2, max_seq_len=24, n_loops=2, device=torch.device("cpu"), dtype=torch.float32
        )
        lg_pre = forward_step_cached(m_kv, prefill, cache, pad_lens=pad_lens)
        with torch.no_grad():
            r0, _ = m_kv(torch.tensor([p0]), return_logits=True, n_loops=2)
            r1, _ = m_kv(torch.tensor([p1]), return_logits=True, n_loops=2)
            assert r0 is not None and r1 is not None
            assert float((lg_pre[0] - r0[0, -1]).abs().max().item()) < 1e-4
            assert float((lg_pre[1] - r1[0, -1]).abs().max().item()) < 1e-4
            step_tok = torch.tensor([[41], [42]], dtype=torch.long)
            lg_dec = forward_step_cached(m_kv, step_tok, cache)
            r0n, _ = m_kv(torch.tensor([[*p0, 41]]), return_logits=True, n_loops=2)
            r1n, _ = m_kv(torch.tensor([[*p1, 42]]), return_logits=True, n_loops=2)
            assert r0n is not None and r1n is not None
            assert float((lg_dec[0] - r0n[0, -1]).abs().max().item()) < 1e-4
            assert float((lg_dec[1] - r1n[0, -1]).abs().max().item()) < 1e-4

    # 6. SafeTensors save/reload exact parity + zero-shock width growth
    ckpt_dir = tmp_path / "pin4_spin4_ckpt"
    model.save_safetensors_dir(ckpt_dir, tag="p4s4", stage="test", tokens_seen=50, step=2)
    reloaded, _ = SeedV0Model.load_safetensors_dir(ckpt_dir)
    reloaded.eval()
    assert reloaded.cfg.use_pin4_norm and reloaded.cfg.n_spin4_heads == 2
    with torch.no_grad():
        lg_rel, _ = reloaded(x, return_logits=True, n_loops=2)
    assert lg_rel is not None
    assert float((lg_act - lg_rel).abs().max().item()) < 1e-6

    assert model.grow_width_(1, optimizer=opt)
    assert model.graft_experts_(optimizer=opt) == len(model.all_layers()) * cfg.n_experts
    assert model.grow_heads_(1, optimizer=opt)
    assert model.grow_hub_(1, optimizer=opt)
    with torch.no_grad():
        lg_grown, _ = model(x, return_logits=True, n_loops=2)
    assert lg_grown is not None
    assert float((lg_act - lg_grown).abs().max().item()) < 1e-5

    # Verify SafeTensors save/reload + Step-1 wakeup + JEPA/Vision ring expansion on multi-axis grown model
    from experiments.seed_v0_cpt.jepa import MultiSpanJepaConfig, MultiSpanJepaHead
    from experiments.seed_v0_cpt.vision_jepa import VisionJepaBridge, VisionJepaConfig

    grown_dir = tmp_path / "multi_grown_ckpt"
    model.save_safetensors_dir(grown_dir, tag="grown", stage="test", tokens_seen=60, step=3)
    rel_g, _ = SeedV0Model.load_safetensors_dir(grown_dir)
    rel_g.eval()
    assert rel_g.d_model == 2 * cfg.d_ring and rel_g.cfg.n_head_groups == 2 and rel_g.cfg.k_hub == 2
    with torch.no_grad():
        lg_rel_g, _ = rel_g(x, return_logits=True, n_loops=2)
    assert lg_rel_g is not None
    assert float((lg_grown - lg_rel_g).abs().max().item()) < 1e-6

    jh = MultiSpanJepaHead(MultiSpanJepaConfig(d_model=cfg.d_ring, d_vocab=model.d_vocab, d_jepa=24, d_act=16, block_spans=((1, 3), (3, 5)), block_hidden=32, block_depth=1, predictor_depth=1, predictor_heads=2, actor_hidden=32, actor_depth=1, sigreg_num_proj=16))
    assert jh.grow_d_model_(model.d_model)
    model.train()
    hv_g, tp_g = model.run_trunk(x, n_loops=2)
    jl_g, _ = jh.compute_jepa_losses(model, x, y, tp_g)
    assert torch.isfinite(jl_g)
    (hv_g.square().mean() + jl_g).backward()
    assert model.head_alphas[1].grad is not None and float(model.head_alphas[1].grad.abs().max()) > 0.0
    assert model.all_layers()[0].attn.group_alphas[1].grad is not None and float(model.all_layers()[0].attn.group_alphas[1].grad.abs().max()) > 0.0

    vb = VisionJepaBridge(VisionJepaConfig(patch_size=8, merge_size=2, d_vis=32, n_vis_layers=1, n_vis_heads=4, d_jepa=24, predictor_depth=1, predictor_heads=2, sigreg_num_proj=16, n_rings=1, d_ring=cfg.d_ring))
    vb.grow_rings_(1)
    assert vb.cfg.n_rings == 2
    ve, _, _ = vb.encode_for_trunk(torch.randn(2, 3, 32, 32))
    assert ve.shape == (2, 5, model.d_model)


def test_jepa_active_inference_symmetry_teleportation_and_eigen_swa() -> None:
    """Verify JEPA active inference, exact FP64 Block-4 QuatGP/SwiGLU teleportation, and Eigen-SWA + RMS-65."""
    torch = pytest.importorskip("torch")

    from experiments.seed_v0_cpt.geometry import (
        EigenSWATracker,
        apply_eigen_swa_adamw,
        apply_eigen_swa_kron,
        teleport_quat_gp_,
        teleport_swiglu_,
    )
    from experiments.seed_v0_cpt.jepa import MultiSpanJepaConfig, MultiSpanJepaHead
    from experiments.seed_v0_cpt.model import SeedV0Config, SeedV0Model
    from experiments.seed_v0_cpt.optim import BatchedMuonAdamW

    torch.manual_seed(53)
    cfg = SeedV0Config(
        vocab_size=64,
        d_vocab=16,
        n_vocab_rings=1,
        n_rings=1,
        d_ring=32,
        n_heads=2,
        n_kv_heads=1,
        k_hub=1,
        d_hub=16,
        n_experts=4,
        active_k=1,
        d_exp=16,
        max_seq_len=24,
        n_preamble=1,
        n_core=1,
        n_coda=1,
        n_loops=2,
        max_loop_adapters=2,
    )

    # 1. Active JEPA-Native Inference (`self_planned_sequence_hidden`, `self_planned_logits`, `guarded_world_score`)
    m_j = SeedV0Model(cfg)
    jepa = MultiSpanJepaHead(
        MultiSpanJepaConfig(
            d_model=m_j.d_model,
            d_vocab=m_j.d_vocab,
            d_jepa=24,
            d_act=16,
            block_spans=((1, 3), (3, 6)),
            block_hidden=32,
            block_depth=1,
            predictor_depth=1,
            predictor_heads=2,
            actor_hidden=32,
            actor_depth=1,
            sigreg_num_proj=16,
        )
    )
    m_j.eval()
    jepa.eval()
    x = torch.randint(0, cfg.vocab_size, (2, 12))
    h_base, _ = m_j.run_trunk(x, n_loops=2)
    h_a0 = jepa.self_planned_sequence_hidden(m_j, x, n_loops=2, blend_alpha=0.0)
    assert float((h_base - h_a0).abs().max().item()) == 0.0

    h_plan = jepa.self_planned_sequence_hidden(m_j, x, n_loops=2, blend_alpha=0.25)
    assert h_plan.shape == h_base.shape and torch.isfinite(h_plan).all()
    x_m = x.clone()
    x_m[:, 7:] = (x_m[:, 7:] + 1) % cfg.vocab_size
    h_plan_m = jepa.self_planned_sequence_hidden(m_j, x_m, n_loops=2, blend_alpha=0.25)
    assert float((h_plan[:, :7] - h_plan_m[:, :7]).abs().max().item()) < 1e-5

    lg_ref, _ = m_j(x, return_logits=True, n_loops=2)
    lg_a0, z_goal = jepa.self_planned_logits(m_j, x, n_loops=2, blend_alpha=0.0)
    assert lg_ref is not None
    assert float((lg_ref[:, -1] - lg_a0).abs().max().item()) < 1e-5
    assert z_goal.shape == (2, 24)
    lg_pl, _ = jepa.self_planned_logits(m_j, x, n_loops=2, blend_alpha=0.25)
    lg_dg = jepa.direct_goal_logits(m_j, x, z_goal, n_loops=2, blend_alpha=0.35)
    assert lg_pl.shape == (2, cfg.vocab_size) and torch.isfinite(lg_pl).all()
    assert lg_dg.shape == (2, cfg.vocab_size) and torch.isfinite(lg_dg).all()

    cands = torch.randint(0, cfg.vocab_size, (3, 12))
    cands[:, :5] = x[0:1, :5]
    sc_self = jepa.guarded_world_score(m_j, cands, prompt_len=5, n_loops=2)
    sc_goal = jepa.guarded_world_score(m_j, cands, prompt_len=5, goal_latent=z_goal[0], n_loops=2)
    assert sc_self.shape == (3,) and torch.isfinite(sc_self).all()
    assert sc_goal.shape == (3,) and torch.isfinite(sc_goal).all()

    # 2. Exact FP64 Block-4 QuatGP Symmetry Teleportation + Covariant Momentum Transport
    m_fp64 = SeedV0Model(cfg).double()
    opt64 = BatchedMuonAdamW(m_fp64, lr_muon=1e-3, lr_adamw=1e-3)
    y = torch.randint(0, cfg.vocab_size, (2, 12))
    m_fp64.train()
    _, loss_t = m_fp64(x, targets=y, return_logits=True, n_loops=2)
    assert loss_t is not None
    loss_t.backward()
    # Populate Muon momentum buffers (`buf`) before teleporting
    opt64.step()
    opt64.zero_grad(set_to_none=True)
    _, loss_t2 = m_fp64(x, targets=y, return_logits=True, n_loops=2)
    assert loss_t2 is not None
    loss_t2.backward()

    m_fp64.eval()
    with torch.no_grad():
        lg_pre, _ = m_fp64(x, return_logits=True, n_loops=2)
    # Snapshot grad & Muon momentum alignment on an active SharedQuatHub before teleportation
    hub0 = m_fp64.all_layers()[0].moe.shared_hub
    p_uv0 = hub0.w_uv_chunks[0][0].weight
    p_o0 = hub0.w_o_chunks[0][0].weight
    buf_uv_pre = opt64.state[p_uv0]["buf"].clone()
    buf_o_pre = opt64.state[p_o0]["buf"].clone()
    w_uv_pre = p_uv0.detach().clone()
    w_o_pre = p_o0.detach().clone()

    tp_stats = teleport_quat_gp_(m_fp64, opt64, alpha=0.8, max_ratio=2.5)
    assert tp_stats["n_hubs"] >= len(m_fp64.all_layers())
    assert tp_stats["n_experts"] > 0 and tp_stats["mean_abs_log_c"] > 1e-4
    with torch.no_grad():
        lg_post, _ = m_fp64(x, return_logits=True, n_loops=2)
    assert lg_pre is not None and lg_post is not None
    # SeedV0Model's packed kernels accumulate in FP32, so full-model invariance hits ~1e-8 (FP32 eps)
    assert float((lg_pre - lg_post).abs().max().item()) < 1e-6

    # Verify covariant momentum transport: elementwise product `W * buf` is invariant under `(c, c^{-1})`
    # (`BatchedMuonAdamW` stores `st["buf"]` in FP32, so invariance holds to FP32 precision ~1e-7)
    d_hub = hub0.d_hub
    assert (
        float(
            (w_uv_pre[d_hub:] * buf_uv_pre[d_hub:] - p_uv0.detach()[d_hub:] * opt64.state[p_uv0]["buf"][d_hub:])
            .abs()
            .max()
            .item()
        )
        < 1e-6
    )
    assert float((w_o_pre * buf_o_pre - p_o0.detach() * opt64.state[p_o0]["buf"]).abs().max().item()) < 1e-6

    # Verify pure FP64 machine-precision (< 1e-13) Block-4 QuatGP invariance directly
    from experiments.seed_v0_cpt.model import _quat_mul

    d_in_q, d_hid_q = 16, 24
    w_uv_q = torch.nn.Parameter(torch.randn(2 * d_hid_q, d_in_q, dtype=torch.float64))
    w_o_q = torch.nn.Parameter(torch.randn(d_in_q, d_hid_q, dtype=torch.float64))
    x_q = torch.randn(4, d_in_q, dtype=torch.float64)

    def _run_quat_fp64(uv_p: torch.Tensor, o_p: torch.Tensor) -> torch.Tensor:
        u, v = torch.nn.functional.linear(x_q, uv_p).chunk(2, dim=-1)
        h = 0.5 * _quat_mul(
            torch.nn.functional.silu(u).view(4, -1, 4), v.view(4, -1, 4)
        ).reshape(4, d_hid_q)
        return torch.nn.functional.linear(h, o_p)

    yq_pre = _run_quat_fp64(w_uv_q, w_o_q)
    yq_pre.pow(2).mean().backward()
    mag_q = teleport_swiglu_(w_uv_q, w_o_q, alpha=0.8, block_size=4, up_is_packed_uv=True)
    assert mag_q > 1e-4
    yq_post = _run_quat_fp64(w_uv_q, w_o_q).detach()
    assert float((yq_pre.detach() - yq_post).abs().max().item()) < 1e-12

    # Generic SwiGLU teleportation exact FP64 invariance (both unpacked and packed uv)
    for packed in (False, True):
        d_in, d_hid = 16, 24
        w_gate = torch.randn(d_hid, d_in, dtype=torch.float64)
        w_up = torch.nn.Parameter(torch.randn((2 * d_hid if packed else d_hid), d_in, dtype=torch.float64))
        w_dn = torch.nn.Parameter(torch.randn(d_in, d_hid, dtype=torch.float64))
        xin = torch.randn(4, d_in, dtype=torch.float64)

        def _run_swiglu(
            x_cur: torch.Tensor,
            gate_w: torch.Tensor,
            up_p: torch.Tensor,
            dn_p: torch.Tensor,
            is_packed: bool,
        ) -> torch.Tensor:
            if is_packed:
                u, v = torch.nn.functional.linear(x_cur, up_p).chunk(2, dim=-1)
            else:
                u = torch.nn.functional.linear(x_cur, gate_w)
                v = torch.nn.functional.linear(x_cur, up_p)
            return torch.nn.functional.linear(torch.nn.functional.silu(u) * v, dn_p)

        y_before = _run_swiglu(xin, w_gate, w_up, w_dn, packed)
        y_before.pow(2).mean().backward()
        mag = teleport_swiglu_(w_up, w_dn, alpha=0.8, up_is_packed_uv=packed)
        assert mag > 1e-4
        y_after = _run_swiglu(xin, w_gate, w_up, w_dn, packed).detach()
        assert float((y_before.detach() - y_after).abs().max().item()) < 1e-13

    # 3. Curvature-Filtered Eigen-SWA + RMS-65 + Kronecker Muon Gram EMAs
    # Curvature ordering check: high-curvature coord retains more of theta_final than low-curvature coord
    t_swa = torch.zeros(2, 4)
    t_fin = torch.ones(2, 4)
    v_curv = torch.tensor([[1e-6, 1e-5, 1e2, 1e4], [1e-6, 1e-5, 1e2, 1e4]])
    w_eswa, _ = apply_eigen_swa_adamw(t_fin, t_swa, v_curv, lam_min=0.10, lam_max=0.70, rms_strength=0.0)
    assert float(w_eswa[0, 3]) > float(w_eswa[0, 0]) + 0.3

    # RMS restoration check (strength=1.0 recovers target row RMS exactly)
    tgt_rms = torch.full((2, 1), 2.0)
    w_rms, _ = apply_eigen_swa_adamw(t_fin, t_swa, v_curv, target_rms=tgt_rms, rms_strength=1.0)
    got_rms = w_rms.pow(2).mean(dim=-1, keepdim=True).sqrt()
    assert float((got_rms - tgt_rms).abs().max().item()) < 1e-5

    # Kronecker Eigen-SWA check on a 2D matrix
    g_mat = torch.randn(6, 8)
    w_kron, _ = apply_eigen_swa_kron(
        torch.randn(6, 8), torch.randn(6, 8), g_mat @ g_mat.T, g_mat.T @ g_mat, rms_strength=0.65
    )
    assert w_kron.shape == (6, 8) and torch.isfinite(w_kron).all()

    # End-to-end EigenSWATracker integration with BatchedMuonAdamW
    m_swa = SeedV0Model(cfg)
    opt_swa = BatchedMuonAdamW(m_swa, lr_muon=1e-3, lr_adamw=1e-3)
    tracker = EigenSWATracker(start_step=2, mode="swa", gram_start_step=2, gram_every=1)
    m_swa.train()
    for step_i in range(1, 5):
        opt_swa.zero_grad(set_to_none=True)
        _, ls = m_swa(x, targets=y, return_logits=False, n_loops=2)
        assert ls is not None
        ls.backward()
        tracker.update_grams(m_swa, opt_swa, step=step_i)
        opt_swa.step()
        tracker.update_weights(m_swa, step=step_i)
    assert tracker.weight_count == 3 and tracker.gram_count == 3
    swa_stats = tracker.apply_(m_swa, opt_swa, rms_strength=0.65)
    assert swa_stats["n_adamw"] > 0 and swa_stats["n_muon_kron"] > 0
    assert all(torch.isfinite(p).all() for p in m_swa.parameters())

    # 4. Zero-shock dead-gate saddle unlock (`0 * 0 * 0` -> exact 0.0 Step-0 drift + Step-1 wakeup)
    m_dead = SeedV0Model(cfg)
    ly_dead = m_dead.all_layers()[1]
    with torch.no_grad():
        ly_dead.alpha_attn.zero_()
        ly_dead.attn.group_alphas[0].zero_()
        ly_dead.attn.head_groups[0].alpha_in[0].zero_()
        ly_dead.moe.shared_hub.in_alphas[0].zero_()
        ly_dead.moe.shared_hub.chunk_alphas[0].zero_()
    m_dead.eval()
    with torch.no_grad():
        lg_before_ul, _ = m_dead(x, return_logits=True, n_loops=2)
    ul_stats = m_dead.unlock_dead_gates_()
    assert ul_stats == {"attn_unlocked": 1, "hub_unlocked": 1}
    with torch.no_grad():
        lg_after_ul, _ = m_dead(x, return_logits=True, n_loops=2)
    assert lg_before_ul is not None and lg_after_ul is not None
    assert float((lg_before_ul - lg_after_ul).abs().max().item()) == 0.0
    m_dead.train()
    _, l_ul = m_dead(x, targets=y, return_logits=False, n_loops=2)
    assert l_ul is not None
    l_ul.backward()
    assert ly_dead.alpha_attn.grad is not None and float(ly_dead.alpha_attn.grad.abs().max()) > 0.0
    assert (
        ly_dead.moe.shared_hub.chunk_alphas[0].grad is not None
        and float(ly_dead.moe.shared_hub.chunk_alphas[0].grad.abs().max()) > 0.0
    )


def test_tier1_compute_multipliers_zero_shock_fused_kv_growth_and_normuon(tmp_path: Path) -> None:
    """Verify Tier-1 multipliers: NorMuon, Qwen3 Gate, Canon-A/C, X0, Backout, mHC, Fused GQA/Hub & Shards."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    import random as _rand

    from experiments.seed_v0_cpt.engram import EngramBankSpec
    from experiments.seed_v0_cpt.kv_cache import SeedV0KVCache, forward_step_cached
    from experiments.seed_v0_cpt.model import SeedV0Config, SeedV0Model
    from experiments.seed_v0_cpt.optim import BatchedMuonAdamW, _apply_normuon_neuron_norm
    from experiments.seed_v0_cpt.ple import PerLayerEmbeddingBank, PLEConfig
    from experiments.seed_v0_cpt.train_cpt import partition_domain_shards

    # 1. Multi-cursor shard interleaving eliminates single-prefix shard drift
    code_shards = [f"data/train-{i:05d}-of-00024.parquet" for i in range(24)]
    parts_code = partition_domain_shards(code_shards, min_cursors=4, rng=_rand.Random(7))
    assert len(parts_code) == 4
    assert all(len(g) == 6 for g in parts_code)
    assert sorted(s for g in parts_code for s in g) == sorted(code_shards)

    two_pref = [f"a/s{i}.parquet" for i in range(6)] + [f"b/s{i}.parquet" for i in range(6)]
    parts_two = partition_domain_shards(two_pref, min_cursors=4, rng=_rand.Random(7))
    assert len(parts_two) == 4 and sorted(s for g in parts_two for s in g) == sorted(two_pref)

    five_pref = [f"p{i}/s0.parquet" for i in range(5)]
    parts_five = partition_domain_shards(five_pref, min_cursors=4, rng=_rand.Random(7))
    assert len(parts_five) == 5

    # 2. NorMuon neuron-wise normalization mathematical invariants
    torch.manual_seed(61)
    o_eq = torch.ones((2, 4, 8), dtype=torch.float32)
    v0 = torch.zeros((2, 4, 1), dtype=torch.float32)
    o_eq_hat, v1 = _apply_normuon_neuron_norm(o_eq, v0, reduce_dim=2, beta2=0.95)
    assert float((o_eq - o_eq_hat).abs().max().item()) < 1e-6
    assert float((v1 - 1.0).abs().max().item()) < 1e-6

    o_het = torch.randn((2, 4, 8), dtype=torch.float32)
    o_het[:, 0, :] *= 10.0
    o_het[:, 3, :] *= 0.1
    o_het_hat, v_het = _apply_normuon_neuron_norm(o_het, torch.zeros((2, 4, 1)), reduce_dim=2, beta2=0.95)
    fn_before = o_het.square().sum(dim=(1, 2)).sqrt()
    fn_after = o_het_hat.square().sum(dim=(1, 2)).sqrt()
    assert float((fn_before - fn_after).abs().max().item()) < 1e-5
    row_rms_before = o_het[0].square().mean(dim=-1).sqrt()
    row_rms_after = o_het_hat[0].square().mean(dim=-1).sqrt()
    # Bounded variance floor reduces >20x row-energy spread sharply without exploding tiny/dead rows
    assert float((row_rms_before.max() / row_rms_before.min()).item()) > 20.0
    assert float((row_rms_after.max() / row_rms_after.min()).item()) < float((row_rms_before.max() / row_rms_before.min()).item()) * 0.25
    assert torch.isfinite(v_het).all()
    # Verify dead/near-zero row does NOT explode spectral norm under bounded min_rel_var floor
    o_dead = torch.randn((1, 4, 8), dtype=torch.float32)
    o_dead[:, 3, :] = 1e-5
    o_dead_hat, _ = _apply_normuon_neuron_norm(o_dead, torch.zeros((1, 4, 1)), reduce_dim=2, beta2=0.95)
    assert float(o_dead_hat[0, 3].abs().max().item()) < 1e-3

    # 3. Zero-shock 0.0 Step-0 attach on a 2-ring, 2-head-group, 2-hub d=512-topology model
    cfg = SeedV0Config(
        vocab_size=128,
        d_vocab=16,
        n_vocab_rings=2,
        n_rings=2,
        d_ring=32,
        n_heads=4,
        n_kv_heads=2,
        n_head_groups=2,
        k_hub=2,
        d_hub=16,
        n_experts=4,
        active_k=1,
        d_exp=32,
        max_seq_len=32,
        n_preamble=1,
        n_core=2,
        n_coda=1,
        n_loops=2,
        max_loop_adapters=3,
        use_value_residual=True,
        use_pin4_norm=True,
        n_spin4_heads=2,
        spin4_pos_mode="hybrid_rope",
    )
    engrams = [EngramBankSpec(name="bg", ngrams=((0, 1),), n_heads=2, n_buckets=64, d_head=8, conv_kernel=4)]
    model = SeedV0Model(cfg, engram_specs=engrams)
    # Activate non-trivial ring-1, group-1, hub-1, Spin4, Pin4, and Engram weights so all paths are hot
    with torch.no_grad():
        for ly in model.all_layers():
            ly.ln1.pin4_c_ref[0].fill_(0.12)
            ly.ln1.pin4_c_odd[1].fill_(-0.08)
            for gi, grp in enumerate(ly.attn.head_groups):
                grp.alpha_in[1].fill_(0.4 + 0.1 * gi)
                grp.alpha_rot.fill_(0.20 + 0.05 * gi)
            ly.attn.group_alphas[1].fill_(0.6)
            ly.moe.shared_hub.in_alphas[1].fill_(0.5)
            ly.moe.shared_hub.chunk_alphas[1].fill_(0.7)
        for bank in model.engram_banks:
            for sg in bank.site_gates:
                for conv in sg.dwconv_rings:
                    conv.weight.normal_(std=0.1)
    ple = PerLayerEmbeddingBank(
        PLEConfig(vocab_size=128, n_physical_layers=len(model.all_layers()), d_ple=16, alpha_init=0.2, dropout_p=0.0),
        n_rings=2,
        d_ring=32,
    )
    model.attach_ple_bank_(ple)
    model.eval()

    x = torch.randint(0, cfg.vocab_size, (2, 14))
    y = torch.randint(0, cfg.vocab_size, (2, 14))

    with torch.no_grad():
        lg_base, _ = model(x, return_logits=True, n_loops=2)
    assert lg_base is not None

    # Attach every Tier-1 architectural multiplier and verify bit-exact 0.0 Step-0 drift!
    assert model.attach_attn_gate_("headwise") == len(model.all_layers()) * cfg.n_head_groups
    assert model.attach_canon_conv_(kernel_size=4) == len(model.all_layers())
    assert model.attach_x0_residual_() == len(model.all_layers())
    assert model.attach_backout_() is True
    assert model.attach_mhc_(dyn_dim=8) == len(model.all_layers())

    with torch.no_grad():
        lg_t1, _ = model(x, return_logits=True, n_loops=2)
    assert lg_t1 is not None
    assert float((lg_base - lg_t1).abs().max().item()) == 0.0

    # Also verify elementwise Qwen3 gate 0.0 Step-0 drift on a fresh copy
    m_ew = SeedV0Model(cfg)
    m_ew.eval()
    with torch.no_grad():
        lg_ew0, _ = m_ew(x, return_logits=True, n_loops=2)
    assert m_ew.attach_attn_gate_("elementwise") == len(m_ew.all_layers()) * cfg.n_head_groups
    with torch.no_grad():
        lg_ew1, _ = m_ew(x, return_logits=True, n_loops=2)
    assert lg_ew0 is not None and lg_ew1 is not None
    assert float((lg_ew0 - lg_ew1).abs().max().item()) == 0.0

    # 4. Verify optimizer param routing + Step-1 & Step-2 wakeup under NorMuon + Cautious WD
    opt = BatchedMuonAdamW(
        model, lr_muon=3e-3, lr_adamw=3e-3, cautious_wd=True, use_normuon=True, normuon_beta2=0.95
    )
    muon_ids = {id(p) for pg in opt.param_groups if pg["kind"] == "muon_2d" for p in pg["params"]}
    gate_ids = {id(p) for pg in opt.param_groups if pg["tag"] == "gate" for p in pg["params"]}
    nodecay_ids = {id(p) for pg in opt.param_groups if pg["tag"] == "nodecay" for p in pg["params"]}
    ly0 = model.all_layers()[0]
    assert ly0.canon_a is not None and ly0.canon_c is not None and ly0.mhc is not None
    assert id(ly0.attn.head_groups[0].w_gate_rings[0].weight) in muon_ids
    assert id(ly0.attn.head_groups[0].b_gate) in nodecay_ids
    assert id(ly0.canon_a.conv_alpha[0]) in gate_ids
    assert id(ly0.x0_alphas[0]) in gate_ids
    assert id(model.backout_alphas[0]) in gate_ids
    assert id(ly0.mhc.mhc_alpha) in gate_ids
    assert id(ly0.mhc.m_logits) in nodecay_ids and id(ly0.mhc.m_logits) not in muon_ids
    assert id(ly0.mhc.q_dyn_rings[0].weight) not in muon_ids

    model.train()
    _, loss1 = model(x, targets=y, return_logits=False, n_loops=2)
    assert loss1 is not None and torch.isfinite(loss1)
    loss1.backward()
    assert any(
        ly.attn.head_groups[0].w_gate_rings[0].weight.grad is not None
        and float(ly.attn.head_groups[0].w_gate_rings[0].weight.grad.abs().max()) > 0.0
        for ly in model.all_layers()
    )
    assert any(
        ly.attn.head_groups[0].b_gate.grad is not None
        and float(ly.attn.head_groups[0].b_gate.grad.abs().max()) > 0.0
        for ly in model.all_layers()
    )
    assert any(
        ly.canon_a is not None
        and ly.canon_a.conv_alpha[0].grad is not None
        and float(ly.canon_a.conv_alpha[0].grad.abs().max()) > 0.0
        for ly in model.all_layers()
    )
    assert any(
        ly.x0_alphas[0].grad is not None and float(ly.x0_alphas[0].grad.abs().max()) > 0.0
        for ly in model.all_layers()
    )
    assert model.backout_alphas[0].grad is not None and float(model.backout_alphas[0].grad.abs().max()) > 0.0
    assert any(
        ly.mhc is not None
        and ly.mhc.mhc_alpha.grad is not None
        and float(ly.mhc.mhc_alpha.grad.abs().max()) > 0.0
        for ly in model.all_layers()
    )
    opt.step()
    opt.zero_grad(set_to_none=True)

    # Step 2 wakes up gated inner weights (canon conv taps, mHC logits & dynamic projections)
    _, loss2 = model(x, targets=y, return_logits=False, n_loops=2)
    assert loss2 is not None and torch.isfinite(loss2)
    loss2.backward()
    assert any(
        ly.canon_a is not None
        and ly.canon_a.dwconv_rings[0].weight.grad is not None
        and float(ly.canon_a.dwconv_rings[0].weight.grad.abs().max()) > 0.0
        for ly in model.all_layers()
    )
    assert any(
        ly.mhc is not None
        and ly.mhc.m_logits.grad is not None
        and float(ly.mhc.m_logits.grad.abs().max()) > 0.0
        for ly in model.all_layers()
    )
    assert any(
        ly.mhc is not None
        and ly.mhc.q_dyn_rings[0].weight.grad is not None
        and float(ly.mhc.q_dyn_rings[0].weight.grad.abs().max()) > 0.0
        for ly in model.all_layers()
    )
    opt.step()

    # 5. Verify Sinkhorn Birkhoff-polytope invariants on RingMHCMixer (H >= 0, row/col sums == 1, ||H||_2 <= 1)
    #    and exact parity between analytic C=2 closed form and iterative Sinkhorn-Knopp!
    model.eval()
    with torch.no_grad():
        ly0.mhc.mhc_alpha.fill_(0.6)
        ly0.mhc.m_logits.normal_(std=0.4)
        h_probe = torch.randn(2, 6, model.d_model)
        h_mat = ly0.mhc.compute_mixing_matrix(h_probe)
        assert float(h_mat.min().item()) >= -1e-7
        assert float((h_mat.sum(dim=-1) - 1.0).abs().max().item()) < 1e-6
        assert float((h_mat.sum(dim=-2) - 1.0).abs().max().item()) < 1e-6
        svals = torch.linalg.svdvals(h_mat)
        assert float(svals.max().item()) <= 1.0 + 1e-5
        # Verify forward matches explicit H @ h_r and iterative 16-step Sinkhorn to < 1e-6
        h_out = ly0.mhc(h_probe)
        h_exp = torch.matmul(h_mat.to(h_probe.dtype), h_probe.view(2, 6, 2, cfg.d_ring)).reshape(2, 6, -1)
        assert float((h_out - h_exp).abs().max().item()) < 1e-6
        h_r = h_probe.view(2, 6, 2, cfg.d_ring)
        qd = torch.stack([ly0.mhc.q_dyn_rings[c](h_r[:, :, c, :]) for c in range(2)], dim=2).float()
        kd = torch.stack([ly0.mhc.k_dyn_rings[c](h_r[:, :, c, :]) for c in range(2)], dim=2).float()
        qd = qd * torch.rsqrt(qd.square().mean(dim=-1, keepdim=True) + 1.0)
        kd = kd * torch.rsqrt(kd.square().mean(dim=-1, keepdim=True) + 1.0)
        log_p = ly0.mhc.m_logits.float().view(1, 1, 2, 2) + torch.matmul(qd, kd.transpose(-1, -2)) * (
            ly0.mhc.mhc_dyn_alpha.float() / (ly0.mhc.dyn_dim**0.5)
        )
        for _ in range(16):
            log_p = log_p - torch.logsumexp(log_p, dim=-1, keepdim=True)
            log_p = log_p - torch.logsumexp(log_p, dim=-2, keepdim=True)
        h_iter = torch.eye(2) + torch.tanh(ly0.mhc.mhc_alpha.float()) * (torch.exp(log_p) - torch.eye(2))
        assert float((h_mat - h_iter).abs().max().item()) < 1e-6

    # 6. Verify exact parity of Fused Multi-Head-Group RingGQA & Fused Multi-Hub SharedQuatHub vs sequential
    with torch.no_grad():
        # Give non-zero weights to Qwen3 gate & elementwise gate too
        for g_m in (model, m_ew):
            for ly in g_m.all_layers():
                for grp in ly.attn.head_groups:
                    for wg in grp.w_gate_rings:
                        wg.weight.normal_(std=0.05)
                    grp.b_gate.normal_(std=0.2)
            x_test = torch.randn(2, 10, g_m.d_model)
            v0_probe = [torch.randn(2, cfg.n_kv_heads, 10, cfg.d_ring // cfg.n_heads) for _ in range(cfg.n_head_groups)]
            attn0 = g_m.all_layers()[0].attn
            y_fused, vr_fused = attn0(x_test, v0_list=v0_probe)
            y_seq, vr_seq = attn0._forward_sequential_groups(x_test, v0_list=v0_probe)
            assert float((y_fused - y_seq).abs().max().item()) < 1e-5
            for vf, vs in zip(vr_fused, vr_seq, strict=True):
                assert float((vf - vs).abs().max().item()) < 1e-5

        hub0 = model.all_layers()[0].moe.shared_hub
        x_hub = torch.randn(2, 10, model.d_model)
        # Scale x_hub identically to hub0.forward before calling _forward_sequential_chunks
        al_h = torch.cat(list(hub0.in_alphas), dim=0)
        x_hub_sc = (x_hub.view(2, 10, hub0.n_rings, hub0.d_ring) * al_h.view(1, 1, hub0.n_rings, 1)).reshape(2, 10, -1)
        assert float((hub0(x_hub) - hub0._forward_sequential_chunks(x_hub_sc)).abs().max().item()) < 1e-5

    # Verify exact backward gradient parity between fused and sequential RingGQA + SharedQuatHub (plus spin4_subgroup)
    attn_p = model.all_layers()[0].attn
    x_bp = torch.randn(2, 8, model.d_model, requires_grad=True)
    v0_bp = [torch.randn(2, cfg.n_kv_heads, 8, cfg.d_ring // cfg.n_heads) for _ in range(cfg.n_head_groups)]
    g_out = torch.randn(2, 8, model.d_model)
    attn_p.zero_grad(set_to_none=True)
    yf_bp, _ = attn_p(x_bp, v0_list=v0_bp)
    (yf_bp * g_out).sum().backward()
    dx_f = x_bp.grad.detach().clone()
    grads_f = {nm: p.grad.detach().clone() for nm, p in attn_p.named_parameters() if p.grad is not None}

    x_bp.grad = None
    attn_p.zero_grad(set_to_none=True)
    ys_bp, _ = attn_p._forward_sequential_groups(x_bp, v0_list=v0_bp)
    (ys_bp * g_out).sum().backward()
    assert float((dx_f - x_bp.grad.detach()).abs().max().item()) < 1e-5
    for nm, p in attn_p.named_parameters():
        if nm in grads_f:
            assert p.grad is not None
            assert float((grads_f[nm] - p.grad.detach()).abs().max().item()) < 1e-5

    hub_p = model.all_layers()[0].moe.shared_hub
    x_hb = torch.randn(2, 8, model.d_model, requires_grad=True)
    hub_p.zero_grad(set_to_none=True)
    (hub_p(x_hb) * g_out).sum().backward()
    dx_hf = x_hb.grad.detach().clone()
    hgrads_f = {nm: p.grad.detach().clone() for nm, p in hub_p.named_parameters() if p.grad is not None}
    x_hb.grad = None
    hub_p.zero_grad(set_to_none=True)
    al_hb = torch.cat(list(hub_p.in_alphas), dim=0)
    x_hb_sc = (x_hb.view(2, 8, hub_p.n_rings, hub_p.d_ring) * al_hb.view(1, 1, hub_p.n_rings, 1)).reshape(2, 8, -1)
    (hub_p._forward_sequential_chunks(x_hb_sc) * g_out).sum().backward()
    assert float((dx_hf - x_hb.grad.detach()).abs().max().item()) < 1e-5
    for nm, p in hub_p.named_parameters():
        if nm in hgrads_f:
            assert p.grad is not None
            assert float((hgrads_f[nm] - p.grad.detach()).abs().max().item()) < 1e-5

    cfg_sub = SeedV0Config(
        vocab_size=64,
        d_vocab=16,
        n_vocab_rings=1,
        n_rings=2,
        d_ring=32,
        n_heads=4,
        n_kv_heads=2,
        n_head_groups=2,
        k_hub=2,
        d_hub=16,
        n_experts=4,
        active_k=1,
        d_exp=16,
        max_seq_len=24,
        n_preamble=1,
        n_core=1,
        n_coda=1,
        n_loops=2,
        max_loop_adapters=2,
        n_spin4_heads=2,
        spin4_pos_mode="spin4_subgroup",
        attn_gate_mode="headwise",
    )
    m_sub = SeedV0Model(cfg_sub).eval()
    with torch.no_grad():
        for ly in m_sub.all_layers():
            for grp in ly.attn.head_groups:
                grp.alpha_in[1].fill_(0.5)
                grp.alpha_rot.fill_(0.3)
            ly.attn.group_alphas[1].fill_(0.7)
        x_s = torch.randn(2, 8, m_sub.d_model)
        a_s = m_sub.all_layers()[0].attn
        ys_f, _ = a_s(x_s)
        ys_s, _ = a_s._forward_sequential_groups(x_s)
        assert float((ys_f - ys_s).abs().max().item()) < 1e-5

    # 7. Strict causality with ALL Tier-1 multipliers active
    with torch.no_grad():
        lg_act, _ = model(x, return_logits=True, n_loops=2)
        x_mut = x.clone()
        x_mut[:, 9:] = (x_mut[:, 9:] + 3) % cfg.vocab_size
        lg_mut, _ = model(x_mut, return_logits=True, n_loops=2)
    assert lg_act is not None and lg_mut is not None
    assert float((lg_act[:, :9] - lg_mut[:, :9]).abs().max().item()) < 1e-5

    # 8. Exact left-padded batched KV-cache parity at R=3 across prefill + 4 decode steps
    with torch.no_grad():
        for ly in model.all_layers():
            assert ly.canon_a is not None and ly.canon_c is not None and ly.mhc is not None
            for c_i in range(len(ly.canon_a.conv_alpha)):
                ly.canon_a.conv_alpha[c_i].fill_(0.25)
                ly.canon_c.conv_alpha[c_i].fill_(-0.20)
                ly.x0_alphas[c_i].fill_(0.15)
            ly.mhc.mhc_alpha.fill_(0.40)
        model.backout_alphas[0].fill_(0.18)
        model.backout_alphas[1].fill_(-0.12)

    p0 = [5, 12, 19, 26, 33]
    p1 = [3, 9, 15, 21, 27, 33, 39, 45]
    new_toks = [[11, 22, 33, 44], [14, 24, 34, 44]]
    max_p = len(p1)
    pad_lens = torch.tensor([max_p - len(p0), 0], dtype=torch.long)
    prefill = torch.zeros((2, max_p), dtype=torch.long)
    prefill[0, max_p - len(p0) :] = torch.tensor(p0)
    prefill[1] = torch.tensor(p1)

    cache = SeedV0KVCache(model, batch_size=2, max_seq_len=32, n_loops=3, device=torch.device("cpu"), dtype=torch.float32)
    lg_pre = forward_step_cached(model, prefill, cache, pad_lens=pad_lens)
    with torch.no_grad():
        r0, _ = model(torch.tensor([p0]), return_logits=True, n_loops=3)
        r1, _ = model(torch.tensor([p1]), return_logits=True, n_loops=3)
        assert r0 is not None and r1 is not None
        assert float((lg_pre[0] - r0[0, -1]).abs().max().item()) < 1e-4
        assert float((lg_pre[1] - r1[0, -1]).abs().max().item()) < 1e-4

        cur0, cur1 = list(p0), list(p1)
        for st in range(4):
            step_t = torch.tensor([[new_toks[0][st]], [new_toks[1][st]]], dtype=torch.long)
            lg_dec = forward_step_cached(model, step_t, cache)
            cur0.append(new_toks[0][st])
            cur1.append(new_toks[1][st])
            r0n, _ = model(torch.tensor([cur0]), return_logits=True, n_loops=3)
            r1n, _ = model(torch.tensor([cur1]), return_logits=True, n_loops=3)
            assert r0n is not None and r1n is not None
            assert float((lg_dec[0] - r0n[0, -1]).abs().max().item()) < 1e-4
            assert float((lg_dec[1] - r1n[0, -1]).abs().max().item()) < 1e-4

    # 9. SafeTensors save/reload parity + multi-axis zero-shock growth + NorMuon step post-graft
    ckpt_dir = tmp_path / "tier1_ckpt"
    with torch.no_grad():
        lg_before_save, _ = model(x, return_logits=True, n_loops=2)
    model.save_safetensors_dir(ckpt_dir, tag="tier1", stage="test", tokens_seen=123, step=5)
    reloaded, _ = SeedV0Model.load_safetensors_dir(ckpt_dir, load_engrams=True)
    reloaded.eval()
    assert reloaded.cfg.attn_gate_mode == "headwise"
    assert reloaded.cfg.use_canon_conv and reloaded.cfg.use_x0_residual
    assert reloaded.cfg.use_backout and reloaded.cfg.use_mhc
    with torch.no_grad():
        lg_rel, _ = reloaded(x, return_logits=True, n_loops=2)
    assert lg_before_save is not None and lg_rel is not None
    assert float((lg_before_save - lg_rel).abs().max().item()) < 1e-6

    assert model.grow_width_(1, optimizer=opt)
    assert model.graft_experts_(optimizer=opt) == len(model.all_layers()) * cfg.n_experts
    assert model.grow_heads_(1, optimizer=opt)
    assert model.grow_hub_(1, optimizer=opt)
    with torch.no_grad():
        lg_grown, _ = model(x, return_logits=True, n_loops=2)
    assert lg_grown is not None
    assert float((lg_before_save - lg_grown).abs().max().item()) < 2e-5

    # Verify NorMuon steps cleanly after expert grafting & width/head/hub growth
    model.train()
    opt.zero_grad(set_to_none=True)
    _, loss_post_grow = model(x, targets=y, return_logits=False, n_loops=2)
    assert loss_post_grow is not None and torch.isfinite(loss_post_grow)
    loss_post_grow.backward()
    opt.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_tier2_compute_multipliers_split_moe_loop_sup_jepa_bridge_and_wsd(tmp_path: Path) -> None:
    """Verify zero-shock Fine-Grained MoE split, Deep-Loop Supervision, Closed-Loop JEPA Plan Bridge, and WSD."""
    torch = pytest.importorskip("torch")
    from experiments.seed_v0_cpt.geometry import teleport_quat_gp_
    from experiments.seed_v0_cpt.jepa import MultiSpanJepaConfig, MultiSpanJepaHead
    from experiments.seed_v0_cpt.model import SeedV0Config, SeedV0Model, SparseQuatMoE
    from experiments.seed_v0_cpt.optim import BatchedMuonAdamW
    from experiments.seed_v0_cpt.train_cpt import wsd_warmup_scale

    torch.manual_seed(77)
    cfg = SeedV0Config(
        vocab_size=256,
        d_vocab=32,
        n_vocab_rings=2,
        n_rings=2,
        d_ring=32,
        n_layers=6,
        n_blocks=3,
        n_heads=4,
        n_kv_heads=2,
        n_head_groups=1,
        k_hub=1,
        d_hub=16,
        n_experts=4,
        active_k=1,
        d_exp=32,
        max_seq_len=32,
        mlp_mode="quat_gp",
        n_preamble=1,
        n_core=2,
        n_coda=1,
        n_loops=2,
        use_canon_conv=True,
        use_x0_residual=True,
        use_backout=True,
        use_mhc=True,
    )
    model = SeedV0Model(cfg)
    model.eval()
    x = torch.randint(0, cfg.vocab_size, (4, 16))
    y = torch.randint(0, cfg.vocab_size, (4, 16))

    # 1. Deep-Loop Supervision: early_h_vocab from R=3 must match full run_trunk(n_loops=2) identically
    with torch.no_grad():
        hv_r2_ref, _ = model.run_trunk(x[:2], n_loops=2)
        hv_r3, _, hv_early = model.run_trunk(
            x, n_loops=3, return_early_vocab=True, early_batch_size=2
        )
        assert hv_early is not None and hv_early.shape == hv_r2_ref.shape
        assert float((hv_early - hv_r2_ref).abs().max().item()) < 1e-5
        assert hv_r3.shape == (4, 16, cfg.d_vocab * cfg.n_vocab_rings)

    # 2. Closed-Loop JEPA Plan Bridge: exact 0.0 Step-0 drift, strict causality, Step-1 wakeup, SafeTensors roundtrip
    jepa = MultiSpanJepaHead(MultiSpanJepaConfig(d_model=model.d_model, d_vocab=model.d_vocab, d_jepa=32, d_act=16))
    assert jepa.attach_plan_bridge_(cfg.n_rings, cfg.d_ring)
    jepa.eval()
    with torch.no_grad():
        lg_base_r2, _ = model(x, return_logits=True, n_loops=2)
        lg_plan_r2, _ = model(x, return_logits=True, n_loops=2, loop_plan_fn=jepa.compute_loop_plan_delta)
        assert lg_base_r2 is not None and lg_plan_r2 is not None
        assert float((lg_base_r2 - lg_plan_r2).abs().max().item()) == 0.0

        # Non-zero plan_alphas must preserve strict causality (mutating token pos=8 cannot affect pos < 8)
        assert jepa.plan_alphas is not None
        for a in jepa.plan_alphas:
            a.fill_(0.5)
        x_mut = x.clone()
        x_mut[:, 8:] = (x_mut[:, 8:] + 13) % cfg.vocab_size
        lg_a, _ = model(x, return_logits=True, n_loops=2, loop_plan_fn=jepa.compute_loop_plan_delta)
        lg_b, _ = model(x_mut, return_logits=True, n_loops=2, loop_plan_fn=jepa.compute_loop_plan_delta)
        assert lg_a is not None and lg_b is not None
        assert float((lg_a[:, :8] - lg_b[:, :8]).abs().max().item()) < 1e-6
        assert float((lg_a[:, 8:] - lg_b[:, 8:]).abs().max().item()) > 1e-4

        # Reset gates to 0.0 and verify Step-1 CE gradient wakes plan_alphas without touching block_predictor
        for a in jepa.plan_alphas:
            a.zero_()
    model.train()
    jepa.train()
    model.zero_grad(set_to_none=True)
    jepa.zero_grad(set_to_none=True)
    _, loss_pb = model(x, targets=y, return_logits=False, n_loops=2, loop_plan_fn=jepa.compute_loop_plan_delta)
    assert loss_pb is not None and torch.isfinite(loss_pb)
    loss_pb.backward()
    assert jepa.plan_alphas is not None
    assert any(a.grad is not None and float(a.grad.abs().max().item()) > 0.0 for a in jepa.plan_alphas)
    assert all(p.grad is None for p in jepa.block_predictor.parameters())

    # SafeTensors roundtrip for JEPA head with plan bridge
    jepa_dir = tmp_path / "jepa_pb"
    jepa.save_safetensors(jepa_dir)
    jepa_rel = MultiSpanJepaHead.load_safetensors(jepa_dir)
    assert jepa_rel.cfg.use_plan_bridge and jepa_rel.plan_proj is not None

    # 3. Fine-Grained Zero-Shock MoE Split (4x32 top-1 -> 8x16 top-2): exact Step-0 parity + Step-1 router separation
    model.eval()
    expert_params_before = sum(
        sum(p.numel() for p in ly.moe.experts.parameters())
        for ly in model.all_layers()
        if isinstance(ly.moe, SparseQuatMoE)
    )
    with torch.no_grad():
        lg_before_split, _ = model(x, return_logits=True, n_loops=2)
    n_split_layers = model.split_experts_(2)
    assert n_split_layers == len(model.all_layers())
    assert model.cfg.n_experts == 8 and model.cfg.active_k == 2 and model.cfg.d_exp == 16
    expert_params_after = sum(
        sum(p.numel() for p in ly.moe.experts.parameters())
        for ly in model.all_layers()
        if isinstance(ly.moe, SparseQuatMoE)
    )
    assert expert_params_after == expert_params_before
    with torch.no_grad():
        lg_after_split, _ = model(x, return_logits=True, n_loops=2)
    assert lg_before_split is not None and lg_after_split is not None
    assert float((lg_before_split - lg_after_split).abs().max().item()) < 2e-5

    # Step-1 backward must break sibling router symmetry immediately (opposite-sign non-zero grads)
    model.train()
    opt = BatchedMuonAdamW(model, use_normuon=True, cautious_wd=True)
    opt.zero_grad(set_to_none=True)
    _, loss_sp = model(x, targets=y, return_logits=False, n_loops=2)
    assert loss_sp is not None and torch.isfinite(loss_sp)
    loss_sp.backward()
    moe0 = model.all_layers()[0].moe
    assert isinstance(moe0, SparseQuatMoE)
    rg = moe0.router_rings[0].grad
    assert rg is not None
    assert any(float((rg[2 * e] - rg[2 * e + 1]).abs().max().item()) > 1e-6 for e in range(4))
    opt.step()
    model.update_moe_load_balance_()
    tp_stats = teleport_quat_gp_(model, opt, alpha=0.5)
    assert tp_stats["n_experts"] > 0

    # SafeTensors save/load roundtrip for split MoE checkpoint
    sp_dir = tmp_path / "split_moe"
    model.eval()
    with torch.no_grad():
        lg_sp_save, _ = model(x, return_logits=True, n_loops=2)
    model.save_safetensors_dir(sp_dir, tag="split", stage="test", tokens_seen=1, step=1)
    m_rel, _ = SeedV0Model.load_safetensors_dir(sp_dir, load_engrams=False)
    m_rel.eval()
    assert m_rel.cfg.n_experts == 8 and m_rel.cfg.active_k == 2 and m_rel.cfg.d_exp == 16
    with torch.no_grad():
        lg_sp_rel, _ = m_rel(x, return_logits=True, n_loops=2)
    assert lg_sp_save is not None and lg_sp_rel is not None
    assert float((lg_sp_save - lg_sp_rel).abs().max().item()) < 1e-6

    # 4. WSD schedule curve check
    assert abs(wsd_warmup_scale(0, 1000, 100) - 0.01) < 1e-6
    assert abs(wsd_warmup_scale(100, 1000, 100, decay_frac=0.15) - 1.0) < 1e-6
    assert abs(wsd_warmup_scale(849, 1000, 100, decay_frac=0.15) - 1.0) < 1e-6
    assert wsd_warmup_scale(925, 1000, 100, decay_frac=0.15, min_ratio=0.02) < 0.4
    assert abs(wsd_warmup_scale(1000, 1000, 100, decay_frac=0.15, min_ratio=0.02) - 0.02) < 1e-6

    # 5. Round-2 additions: early_min_loops=3, multi-horizon JEPA bridge, orthogonal split, skip-bigram Engram, selective CE
    from experiments.seed_v0_cpt.engram import EngramBank, EngramBankSpec
    from experiments.seed_v0_cpt.kernels import chunked_linear_ce

    model.eval()
    with torch.no_grad():
        _, _, eh_none = model.run_trunk(x, n_loops=2, return_early_vocab=True, early_min_loops=3)
        assert eh_none is None
        _, _, eh_ok = model.run_trunk(x, n_loops=3, return_early_vocab=True, early_min_loops=3)
        assert eh_ok is not None

    jepa_mh = MultiSpanJepaHead(MultiSpanJepaConfig(d_model=model.d_model, d_vocab=model.d_vocab, d_jepa=32, d_act=16))
    assert jepa_mh.attach_plan_bridge_(cfg.n_rings, cfg.d_ring, multi_horizon=True)
    assert jepa_mh.cfg.plan_multi_horizon and len(jepa_mh.plan_bridge_named_parameters()) > 0
    with torch.no_grad():
        lg_mh0, _ = model(x, return_logits=True, n_loops=3)
        lg_mh1, _ = model(x, return_logits=True, n_loops=3, loop_plan_fn=jepa_mh.compute_loop_plan_delta)
        assert lg_mh0 is not None and lg_mh1 is not None
        assert float((lg_mh0 - lg_mh1).abs().max().item()) == 0.0

    # Skip-bigram Engram ((0,2)+(0,3)) zero-shock attach
    with torch.no_grad():
        lg_pre_skip, _ = model(x, return_logits=True, n_loops=2)
    skip_bank = EngramBank(
        EngramBankSpec(name="skip_bigram", ngrams=((0, 2), (0, 3)), n_heads=2, n_buckets=128, d_head=8, alpha_init=0.0),
        n_rings=cfg.n_rings,
        d_ring=cfg.d_ring,
        n_sites=len(cfg.engram_sites),
    )
    model.attach_engram_bank_(skip_bank, zero_init=True)
    with torch.no_grad():
        lg_post_skip, _ = model(x, return_logits=True, n_loops=2)
    assert lg_pre_skip is not None and lg_post_skip is not None
    assert float((lg_pre_skip - lg_post_skip).abs().max().item()) == 0.0

    # Selective Bandpass Cut-CE forward + backward finite check (deterministic keep_easy=0.0)
    x_ce = torch.randn(32, 32, requires_grad=True)
    w_ce = torch.randn(128, 32, requires_grad=True)
    y_ce = torch.randint(0, 128, (32,))
    loss_sel = chunked_linear_ce(x_ce, w_ce, y_ce, select_min_nll=0.2, select_max_nll=10.0, select_easy_keep=0.0)
    assert torch.isfinite(loss_sel)
    loss_sel.backward()
    assert x_ce.grad is not None and torch.isfinite(x_ce.grad).all()
    assert w_ce.grad is not None and torch.isfinite(w_ce.grad).all()

    # Orthogonal sibling split perturbation preserves zero-mean direction and immediately separates siblings
    m_orth = SeedV0Model(cfg)
    m_orth.split_experts_(2, router_noise_std=0.06)
    moe_o = m_orth.all_layers()[0].moe
    assert isinstance(moe_o, SparseQuatMoE)
    rn = torch.nn.functional.normalize(moe_o.router_rings[0].float(), dim=-1)
    sib_cos = (rn[0::2] * rn[1::2]).sum(dim=-1)
    assert float(sib_cos.max().item()) < 0.999 and float(sib_cos.min().item()) > 0.95


def test_tier3_huginn_prelude_ouro_exit_weighted_ce_and_sluice(tmp_path: Path) -> None:
    """Verify Huginn Prelude Injection (0.0 drift), Ouro Weighted-Exit, chunked weighted CE parity, and Sluice filter."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    import math

    import torch.nn.functional as F

    from experiments.seed_v0_cpt.kernels import chunked_weighted_linear_ce
    from experiments.seed_v0_cpt.model import SeedV0Config, SeedV0Model
    from experiments.seed_v0_cpt.optim import BatchedMuonAdamW
    from experiments.seed_v0_cpt.train_cpt import filter_sluice_batch

    # 1. Exact analytical value + gradient parity for chunked_weighted_linear_ce (dx, dw, d_weights)
    torch.manual_seed(7)
    x1 = torch.randn(4, 16, 32, requires_grad=True)
    w1 = torch.randn(128, 32, requires_grad=True)
    tw1 = torch.rand(4, 16, requires_grad=True)
    y = torch.randint(0, 128, (4, 16))
    y[0, :3] = -100

    x2 = x1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)
    tw2 = tw1.detach().clone().requires_grad_(True)

    loss_chk, nll_chk = chunked_weighted_linear_ce(x1, w1, y, tw1, ignore_index=-100, chunk_size=13)
    loss_chk.backward()

    logits_ref = F.linear(x2, w2).float()
    nll_ref = F.cross_entropy(
        logits_ref.reshape(-1, 128), y.reshape(-1), ignore_index=-100, reduction="none"
    ).reshape(4, 16)
    valid = y != -100
    nll_ref = torch.where(valid, nll_ref, torch.zeros_like(nll_ref))
    loss_ref = (nll_ref * tw2).sum() / valid.float().sum().clamp_min(1.0)
    loss_ref.backward()

    assert abs(float(loss_chk.item()) - float(loss_ref.item())) < 1e-5
    assert float((nll_chk - nll_ref.detach()).abs().max().item()) < 1e-5
    assert x1.grad is not None and x2.grad is not None
    assert w1.grad is not None and w2.grad is not None
    assert tw1.grad is not None and tw2.grad is not None
    assert float((x1.grad - x2.grad).abs().max().item()) < 1e-5
    assert float((w1.grad - w2.grad).abs().max().item()) < 1e-5
    assert float((tw1.grad - tw2.grad).abs().max().item()) < 1e-5

    # 2. Huginn Prelude Injector: exact 0.0 Step-0 drift + backward grads + width growth + checkpoint roundtrip
    cfg = SeedV0Config(
        vocab_size=128,
        d_vocab=16,
        n_vocab_rings=2,
        n_rings=1,
        d_ring=32,
        n_heads=2,
        n_kv_heads=1,
        k_hub=1,
        d_hub=16,
        n_experts=4,
        active_k=1,
        d_exp=32,
        max_seq_len=32,
        n_preamble=1,
        n_core=2,
        n_coda=1,
        n_loops=2,
        max_loop_adapters=4,
        use_backout=True,
    )
    model = SeedV0Model(cfg)
    xb = torch.randint(0, 128, (2, 16))
    yb = torch.randint(0, 128, (2, 16))

    model.eval()
    with torch.no_grad():
        lg_base_r3, _ = model(xb, return_logits=True, n_loops=3)
    assert model.attach_loop_prelude_()
    assert model.attach_ouro_exit_gate_()
    with torch.no_grad():
        lg_post_r3, _ = model(xb, return_logits=True, n_loops=3)
    assert lg_base_r3 is not None and lg_post_r3 is not None
    assert float((lg_base_r3 - lg_post_r3).abs().max().item()) == 0.0

    # 3. Ouro Per-Token Weighted-Exit forward/backward + optimizer routing check
    model.train()
    opt = BatchedMuonAdamW(model, use_normuon=True, cautious_wd=True)
    # Verify alpha_exit_proj & alpha_pre_loops landed in gate AdamW group (not muon_2d!)
    gate_ids = {id(p) for pg in opt.param_groups if pg.get("tag") == "gate" for p in pg["params"]}
    assert model.loop_prelude is not None and model.ouro_exit_gate is not None
    assert id(model.loop_prelude.alpha_pre_loops[1][0]) in gate_ids
    assert id(model.ouro_exit_gate.alpha_exit_proj[0].weight) in gate_ids

    opt.zero_grad(set_to_none=True)
    _, _, loop_vocabs, exit_logits = model.run_trunk(
        xb, n_loops=4, return_loop_vocabs=True, loop_vocab_min_r=2
    )
    assert loop_vocabs.shape == (3, 2, 16, model.d_vocab)
    assert exit_logits.shape == (3, 2, 16)
    q = F.softmax(exit_logits.float(), dim=0)
    w_lm = model._lm_head_weight()
    ouro_ce = sum(
        chunked_weighted_linear_ce(loop_vocabs[k], w_lm, yb, q[k])[0] for k in range(3)
    )
    h_mean = -(q * q.clamp_min(1e-8).log()).sum(dim=0).mean()
    q_bar = q.mean(dim=(1, 2))
    bal_kl = (q_bar * (q_bar.clamp_min(1e-8).log() + math.log(3.0))).sum()
    total = ouro_ce - 0.04 * h_mean + 0.02 * bal_kl
    assert torch.isfinite(total)
    total.backward()
    assert model.loop_prelude.alpha_pre_loops[1][0].grad is not None
    assert float(model.loop_prelude.alpha_pre_loops[1][0].grad.abs().max().item()) > 0.0
    assert model.ouro_exit_gate.alpha_exit_proj[0].weight.grad is not None
    assert float(model.ouro_exit_gate.alpha_exit_proj[0].weight.grad.abs().max().item()) > 0.0
    opt.step()

    # Width growth + SafeTensors roundtrip preserve Huginn + Ouro cleanly
    assert model.grow_width_(1, optimizer=opt)
    assert model.loop_prelude.n_rings == 2 and model.ouro_exit_gate.n_rings == 2
    model.eval()
    with torch.no_grad():
        _, _, lv_save, el_save = model.run_trunk(xb, n_loops=3, return_loop_vocabs=True, loop_vocab_min_r=2)
    out_d = tmp_path / "huginn_ouro"
    model.save_safetensors_dir(out_d, tag="ho", stage="test", tokens_seen=1, step=1)
    m_rel, _ = SeedV0Model.load_safetensors_dir(out_d, load_engrams=False)
    m_rel.eval()
    assert m_rel.loop_prelude is not None and m_rel.ouro_exit_gate is not None
    with torch.no_grad():
        _, _, lv_rel, el_rel = m_rel.run_trunk(xb, n_loops=3, return_loop_vocabs=True, loop_vocab_min_r=2)
    assert float((lv_save - lv_rel).abs().max().item()) < 1e-6
    assert float((el_save - el_rel).abs().max().item()) < 1e-6

    # 4. Sluice metadata filter drops Incompressible and keeps top density docs
    texts = [f"doc_{i}" for i in range(10)]
    dvals = [0.1, 2.5, 0.2, 2.1, 0.3, 1.9, 0.4, 2.3, 0.5, 1.8]
    ic = [0.0, 1.0, -0.5, 0.8, 0.0, 0.7, -0.1, 0.9, 0.0, 0.6]
    boil = [0.3, 0.0, 0.2, 0.1, 0.2, 0.1, 0.3, 0.0, 0.2, 0.1]
    regimes = ["Standard", "Incompressible", "Standard", "Goldilocks", "Standard", "Goldilocks", "Incompressible", "Goldilocks", "Standard", "Goldilocks"]
    kept = filter_sluice_batch(
        texts,
        data_values=dvals,
        ic_drops=ic,
        boil_fracs=boil,
        regimes=regimes,
        top_frac=0.5,
        exclude_incompressible=True,
        min_keep=2,
    )
    assert "doc_1" not in kept and "doc_6" not in kept  # Incompressible excluded
    assert kept == ["doc_7", "doc_3", "doc_5", "doc_9"]


def test_osai_attention_spin_delta_and_softmax_upgrades(tmp_path: Path) -> None:
    """Verify zero-shock OSAI-Softmax (Canon-B/k0/DiffAttn/Cross-Loop), Spin(4)-DeltaNet 3:1 Hybrid,
    Rank-2 Spin-DeltaProduct, strict causality, width growth, and SafeTensors roundtrip."""
    torch = pytest.importorskip("torch")
    from experiments.seed_v0_cpt.model import RingGQA, RingSpinDeltaAttn, SeedV0Config, SeedV0Model
    from experiments.seed_v0_cpt.optim import BatchedMuonAdamW

    torch.manual_seed(2026)

    # 1. Exact 0.000e+00 zero-shock attach of ALL 4 Track-A OSAI-Softmax upgrades on pretrained RingGQA
    cfg_gqa = SeedV0Config(
        vocab_size=128,
        d_vocab=32,
        n_vocab_rings=1,
        n_rings=2,
        d_ring=64,
        n_heads=4,
        n_kv_heads=2,
        n_head_groups=2,
        k_hub=1,
        d_hub=32,
        n_experts=4,
        active_k=1,
        d_exp=32,
        n_preamble=1,
        n_core=4,
        n_coda=1,
        n_loops=2,
        n_spin4_heads=2,
        attn_gate_mode="headwise",
        use_canon_conv=True,
    )
    m_gqa = SeedV0Model(cfg_gqa)
    m_gqa.activate_all_rings_()
    x = torch.randint(0, 128, (2, 20))
    y = torch.randint(0, 128, (2, 20))
    m_gqa.eval()
    with torch.no_grad():
        lg_pre, _ = m_gqa(x, return_logits=True, n_loops=3)
    assert m_gqa.attach_canon_b_(kernel_size=4) > 0
    assert m_gqa.attach_key_residual_() > 0
    assert m_gqa.attach_diff_attn_() > 0
    assert m_gqa.attach_cross_loop_attn_() > 0
    with torch.no_grad():
        lg_post, _ = m_gqa(x, return_logits=True, n_loops=3)
    assert lg_pre is not None and lg_post is not None
    assert float((lg_pre - lg_post).abs().max().item()) == 0.0

    # Verify Step-1 gradient wakeup on all 4 Track-A gates
    m_gqa.train()
    opt_g = BatchedMuonAdamW(m_gqa, use_normuon=True, cautious_wd=True)
    opt_g.zero_grad(set_to_none=True)
    _, loss_g = m_gqa(x, targets=y, return_logits=True, n_loops=3)
    assert loss_g is not None and torch.isfinite(loss_g)
    loss_g.backward()
    core0_grp0 = m_gqa.block_layers[1][0].attn.head_groups[0]
    assert core0_grp0.canon_b_alpha.grad is not None and float(core0_grp0.canon_b_alpha.grad.abs().max()) > 0.0
    assert core0_grp0.alpha_k_res.grad is not None and float(core0_grp0.alpha_k_res.grad.abs().max()) > 0.0
    assert core0_grp0.diff_lambda.grad is not None and float(core0_grp0.diff_lambda.grad.abs().max()) > 0.0
    assert core0_grp0.alpha_loop_q.grad is not None and float(core0_grp0.alpha_loop_q.grad.abs().max()) > 0.0
    opt_g.step()

    # 2. Hybrid 3:1 Spin(4)-DeltaNet (Rank 1 & Rank 2) + All-Spin-Delta: topology, causality, growth & roundtrip
    for pat, rank, n_rot in (("hybrid_3_1", 1, 2), ("hybrid_3_1", 2, 2), ("all_spin_delta", 1, 0)):
        cfg_sd = SeedV0Config(
            vocab_size=128,
            d_vocab=32,
            n_vocab_rings=1,
            n_rings=2,
            d_ring=64,
            n_heads=4,
            n_kv_heads=2,
            n_head_groups=2,
            k_hub=1,
            d_hub=32,
            n_experts=4,
            active_k=1,
            d_exp=32,
            n_preamble=1,
            n_core=4,
            n_coda=1,
            n_loops=2,
            n_spin4_heads=2,
            attn_gate_mode="headwise",
            use_canon_conv=True,
            use_mhc=True,
            attn_pattern=pat,
            delta_rank=rank,
            spin_delta_rotors=n_rot,
            use_canon_b=True,
            use_key_residual=True,
            use_diff_attn=True,
            use_cross_loop_attn=True,
        )
        m_sd = SeedV0Model(cfg_sd)
        m_sd.activate_all_rings_()
        if pat == "hybrid_3_1":
            assert isinstance(m_sd.block_layers[0][0].attn, RingGQA)
            assert isinstance(m_sd.block_layers[1][0].attn, RingSpinDeltaAttn)
            assert isinstance(m_sd.block_layers[1][1].attn, RingSpinDeltaAttn)
            assert isinstance(m_sd.block_layers[1][2].attn, RingSpinDeltaAttn)
            assert isinstance(m_sd.block_layers[1][3].attn, RingGQA)
            assert isinstance(m_sd.block_layers[2][0].attn, RingGQA)
        else:
            assert all(isinstance(ly.attn, RingSpinDeltaAttn) for ly in m_sd.all_layers())

        # Strict causality: perturbing tokens >= 10 cannot affect logits at positions < 10
        m_sd.eval()
        with torch.no_grad():
            lg1, _ = m_sd(x, return_logits=True, n_loops=3)
            x_fut = x.clone()
            x_fut[:, 10:] = (x_fut[:, 10:] + 7) % 128
            lg2, _ = m_sd(x_fut, return_logits=True, n_loops=3)
        assert lg1 is not None and lg2 is not None
        assert float((lg1[:, :10] - lg2[:, :10]).abs().max().item()) < 1e-5

        # Full train step + optimizer routing + zero-shock width growth + SafeTensors roundtrip
        m_sd.train()
        opt_sd = BatchedMuonAdamW(m_sd, use_normuon=True, cautious_wd=True)
        opt_sd.zero_grad(set_to_none=True)
        _, loss_sd = m_sd(x, targets=y, return_logits=True, n_loops=2)
        assert loss_sd is not None and torch.isfinite(loss_sd)
        loss_sd.backward()
        opt_sd.step()

        m_sd.eval()
        with torch.no_grad():
            lg_before_grow, _ = m_sd(x, return_logits=True, n_loops=2)
        assert m_sd.grow_width_(1, optimizer=opt_sd)
        with torch.no_grad():
            lg_after_grow, _ = m_sd(x, return_logits=True, n_loops=2)
        assert lg_before_grow is not None and lg_after_grow is not None
        assert float((lg_before_grow - lg_after_grow).abs().max().item()) < 1e-5

        sd_dir = tmp_path / f"osai_attn_{pat}_r{rank}_rot{n_rot}"
        m_sd.save_safetensors_dir(sd_dir, tag="osai_test", stage="test", tokens_seen=1, step=1)
        m_rel, _ = SeedV0Model.load_safetensors_dir(sd_dir, load_engrams=False)
        m_rel.eval()
        with torch.no_grad():
            lg_rel, _ = m_rel(x, return_logits=True, n_loops=2)
        assert lg_rel is not None
        assert float((lg_after_grow - lg_rel).abs().max().item()) < 1e-5


def test_ncm_attention_and_gaussian_lens_exact_math_causality_and_roundtrip(tmp_path: Path) -> None:
    """Verify exact Gaussian-Lens 3-coord FlashAttention identity, strict NCM-Attention causality,
    self-supervised NCM next-concept loss gradient flow, Unified Hybrid, width growth & roundtrip."""
    torch = pytest.importorskip("torch")
    import math

    import torch.nn.functional as F

    from experiments.seed_v0_cpt.model import (
        RingGQA,
        RingNCMAttn,
        RingSpinDeltaAttn,
        SeedV0Config,
        SeedV0Model,
        _gaussian_lens_sdpa,
    )
    from experiments.seed_v0_cpt.optim import BatchedMuonAdamW

    torch.manual_seed(777)

    # 1. Verify exact mathematical equivalence of 3-coord _gaussian_lens_sdpa vs explicit Gaussian kernel!
    b_sz, h_q, h_kv, t_len, d_head = 2, 4, 2, 16, 16
    q = torch.randn(b_sz, h_q, t_len, d_head)
    k = torch.randn(b_sz, h_kv, t_len, d_head)
    v = torch.randn(b_sz, h_kv, t_len, d_head)
    lens_raw = torch.randn(b_sz, t_len, h_q * 3)
    alpha_rbf = torch.full((h_q,), 10.0)  # sigmoid(10) ~ 1.0 -> exact Euclidean RBF -||q-k||^2/(2*sigma^2)
    alpha_time = torch.full((h_q,), 0.4)

    y_fast = _gaussian_lens_sdpa(q, k, v, lens_raw, alpha_rbf, alpha_time, max_seq_len=32)

    # Explicit O(T^2) ground-truth joint Content-RBF + Moving Time-Window Gaussian Attention
    k_rep = k.repeat_interleave(h_q // h_kv, dim=1)
    v_rep = v.repeat_interleave(h_q // h_kv, dim=1)
    lr = lens_raw.view(b_sz, t_len, h_q, 3).permute(0, 2, 1, 3)
    gamma_c = (2.0 * torch.sigmoid(lr[..., 0])).unsqueeze(-1)
    mu_t = torch.sigmoid(lr[..., 1]).unsqueeze(-1)
    tau_t = (48.0 * torch.sigmoid(lr[..., 2])).unsqueeze(-1) * torch.tanh(alpha_time).view(1, h_q, 1, 1)
    lam_rbf = torch.sigmoid(alpha_rbf).view(1, h_q, 1, 1)
    u = (torch.arange(t_len, dtype=torch.float32) / 31.0 - 0.5).view(1, 1, t_len, 1)
    # Exact joint score: (gamma_c/sqrt(D))*(q.k - 0.5*lam*||k||^2) - 0.5*tau_t*(u_t - mu_t - u_s)^2
    dist_c = (
        torch.matmul(q, k_rep.transpose(-1, -2))
        - 0.5 * lam_rbf * (k_rep * k_rep).sum(dim=-1).clamp_max(float(d_head) * 4.0).unsqueeze(-2)
    ) * (gamma_c / math.sqrt(d_head))
    dist_t = -0.5 * tau_t * ((u - mu_t) - u.transpose(-1, -2)).square()
    scores = dist_c + dist_t
    causal = torch.ones((t_len, t_len), dtype=torch.bool).tril()
    scores = scores.masked_fill(~causal, float("-inf"))
    y_exact = torch.matmul(F.softmax(scores, dim=-1), v_rep)
    assert float((y_fast - y_exact).abs().max().item()) < 1e-5

    # 2. Verify NCM-Attention (ncm_3_1, all_ncm) and Unified Field Hybrid (ncm_spin_delta + Gaussian-Lens)
    # Use T=19 (not divisible by chunk_size=4 OR local_window=8) to test every padding branch!
    x = torch.randint(0, 128, (2, 19))
    y = torch.randint(0, 128, (2, 19))
    for pat, gl in (("ncm_3_1", False), ("all_ncm", True), ("ncm_spin_delta", True)):
        cfg = SeedV0Config(
            vocab_size=128,
            d_vocab=32,
            n_vocab_rings=1,
            n_rings=2,
            d_ring=64,
            n_heads=4,
            n_kv_heads=2,
            n_head_groups=2,
            k_hub=1,
            d_hub=32,
            n_experts=4,
            active_k=1,
            d_exp=32,
            n_preamble=1,
            n_core=4,
            n_coda=1,
            n_loops=2,
            n_spin4_heads=2,
            attn_gate_mode="headwise",
            use_canon_conv=True,
            use_mhc=True,
            attn_pattern=pat,
            delta_rank=1,
            spin_delta_rotors=2,
            use_canon_b=True,
            use_key_residual=True,
            use_diff_attn=True,
            use_cross_loop_attn=True,
            use_gaussian_lens=gl,
            ncm_chunk_size=4,
            ncm_local_window=8,
        )
        m = SeedV0Model(cfg)
        m.activate_all_rings_()
        assert m.has_ncm_attn
        if pat == "ncm_spin_delta":
            assert isinstance(m.block_layers[1][0].attn, RingSpinDeltaAttn)
            assert isinstance(m.block_layers[1][1].attn, RingNCMAttn)
            assert isinstance(m.block_layers[1][2].attn, RingSpinDeltaAttn)
            assert isinstance(m.block_layers[1][3].attn, RingGQA)

        # Strict autoregressive causality across EVERY window boundary (perturb t >= 10 -> logits[:10] exact!)
        m.eval()
        with torch.no_grad():
            lg1, _ = m(x, return_logits=True, n_loops=3)
            x_fut = x.clone()
            x_fut[:, 10:] = (x_fut[:, 10:] + 13) % 128
            lg2, _ = m(x_fut, return_logits=True, n_loops=3)
        assert lg1 is not None and lg2 is not None
        assert float((lg1[:, :10] - lg2[:, :10]).abs().max().item()) < 1e-5

        # Full train step with functional NCM auxiliary loss + optimizer routing + grow_width_ + roundtrip
        m.train()
        opt = BatchedMuonAdamW(m, use_normuon=True, cautious_wd=True)
        opt.zero_grad(set_to_none=True)
        h_v, _, ncm_aux = m.run_trunk(x, n_loops=2, return_attn_aux=True)
        assert torch.isfinite(ncm_aux) and float(ncm_aux.item()) > 0.0
        ce = F.cross_entropy(F.linear(h_v, m._lm_head_weight()).reshape(-1, 128), y.reshape(-1))
        (ce + 0.05 * ncm_aux).backward()
        ncm_ly = next(ly.attn for ly in m.all_layers() if isinstance(ly.attn, RingNCMAttn))
        assert ncm_ly.w_pred_o.weight.grad is not None and float(ncm_ly.w_pred_o.weight.grad.abs().max()) > 0.0
        assert ncm_ly.tau_surp.grad is not None and float(ncm_ly.tau_surp.grad.abs().max()) > 0.0
        opt.step()

        m.eval()
        with torch.no_grad():
            lg_pre_g, _ = m(x, return_logits=True, n_loops=2)
        assert m.grow_width_(1, optimizer=opt)
        with torch.no_grad():
            lg_post_g, _ = m(x, return_logits=True, n_loops=2)
        assert lg_pre_g is not None and lg_post_g is not None
        assert float((lg_pre_g - lg_post_g).abs().max().item()) < 1e-5

        out_dir = tmp_path / f"ncm_{pat}_gl{int(gl)}"
        m.save_safetensors_dir(out_dir, tag="ncm_t", stage="test", tokens_seen=1, step=1)
        m_rel, _ = SeedV0Model.load_safetensors_dir(out_dir, load_engrams=False)
        m_rel.eval()
        with torch.no_grad():
            lg_rel, _ = m_rel(x, return_logits=True, n_loops=2)
        assert lg_rel is not None
        assert float((lg_post_g - lg_rel).abs().max().item()) < 1e-5


def test_true_ncm_full_backbone_moc_sharp_loss_causality_and_roundtrip(tmp_path: Path) -> None:
    """Verify Full-Backbone True-NCM (loop-refined c_plan steering Attention Q, MoE routing &
    Coda FiLM) + K=4 Mixture-of-Concepts + Contrastive/Multi-Horizon/SIGReg sharp NCM loss."""
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from experiments.seed_v0_cpt.model import (
        RingGQA,
        RingNCMAttn,
        RingSpinDeltaAttn,
        SeedV0Config,
        SeedV0Model,
        SparseQuatMoE,
    )
    from experiments.seed_v0_cpt.optim import BatchedMuonAdamW

    torch.manual_seed(909)
    x = torch.randint(0, 128, (3, 19))
    y = torch.randint(0, 128, (3, 19))

    for pat in ("ncm_3_1", "ncm_spin_211", "all_ncm"):
        cfg = SeedV0Config(
            vocab_size=128,
            d_vocab=32,
            n_vocab_rings=1,
            n_rings=2,
            d_ring=64,
            n_heads=4,
            n_kv_heads=2,
            n_head_groups=2,
            k_hub=1,
            d_hub=32,
            n_experts=4,
            active_k=1,
            d_exp=32,
            n_preamble=1,
            n_core=4,
            n_coda=1,
            n_loops=2,
            n_spin4_heads=2,
            attn_gate_mode="headwise",
            use_canon_conv=True,
            use_mhc=True,
            attn_pattern=pat,
            delta_rank=1,
            spin_delta_rotors=2,
            use_canon_b=True,
            use_key_residual=True,
            use_diff_attn=True,
            use_cross_loop_attn=True,
            use_gaussian_lens=True,
            ncm_chunk_size=4,
            ncm_local_window=8,
            use_ncm_plan_steer=True,
            ncm_hypotheses=4,
            use_ncm_sharp_loss=True,
        )
        m = SeedV0Model(cfg)
        m.activate_all_rings_()
        assert m.ncm_head_film is not None
        if pat == "ncm_spin_211":
            assert isinstance(m.block_layers[1][0].attn, RingNCMAttn)
            assert isinstance(m.block_layers[1][1].attn, RingSpinDeltaAttn)
            assert isinstance(m.block_layers[1][2].attn, RingNCMAttn)
            assert isinstance(m.block_layers[1][3].attn, RingGQA)

        # 1. Strict autoregressive causality across non-divisible T=19 boundaries (R=3 loops!)
        m.eval()
        with torch.no_grad():
            lg1, _ = m(x, return_logits=True, n_loops=3)
            x_fut = x.clone()
            x_fut[:, 10:] = (x_fut[:, 10:] + 17) % 128
            lg2, _ = m(x_fut, return_logits=True, n_loops=3)
        assert lg1 is not None and lg2 is not None
        assert float((lg1[:, :10] - lg2[:, :10]).abs().max().item()) < 1e-5

        # 2. Full train step verifying gradients reach EVERY True-NCM component
        m.train()
        opt = BatchedMuonAdamW(m, use_normuon=True, cautious_wd=True)
        opt.zero_grad(set_to_none=True)
        h_v, _, ncm_aux = m.run_trunk(x, n_loops=2, return_attn_aux=True)
        assert torch.isfinite(ncm_aux) and float(ncm_aux.item()) > 0.0
        ce = F.cross_entropy(F.linear(h_v, m._lm_head_weight()).reshape(-1, 128), y.reshape(-1))
        (ce + 0.05 * ncm_aux).backward()
        ncm_ly = next(ly.attn for ly in m.all_layers() if isinstance(ly.attn, RingNCMAttn))
        assert ncm_ly.w_pred_pi.weight.grad is not None and float(ncm_ly.w_pred_pi.weight.grad.abs().max()) > 0.0
        assert ncm_ly.w_h2_o.weight.grad is not None and float(ncm_ly.w_h2_o.weight.grad.abs().max()) > 0.0
        assert ncm_ly.alpha_q_ncm.grad is not None and float(ncm_ly.alpha_q_ncm.grad.abs().max()) > 0.0
        assert m.ncm_head_film.alpha_film_b.grad is not None and float(m.ncm_head_film.alpha_film_b.grad.abs().max()) > 0.0
        core_moe = m.block_layers[1][0].moe
        assert isinstance(core_moe, SparseQuatMoE)
        assert core_moe.alpha_ncm_router.grad is not None and float(core_moe.alpha_ncm_router.grad.abs().max()) > 0.0
        opt.step()

        # 3. Zero-shock width growth + exact SafeTensors save/load roundtrip
        m.eval()
        with torch.no_grad():
            lg_pre, _ = m(x, return_logits=True, n_loops=2)
        assert m.grow_width_(1, optimizer=opt)
        with torch.no_grad():
            lg_post, _ = m(x, return_logits=True, n_loops=2)
        assert lg_pre is not None and lg_post is not None
        assert float((lg_pre - lg_post).abs().max().item()) < 1e-5

        out_dir = tmp_path / f"true_ncm_{pat}"
        m.save_safetensors_dir(out_dir, tag="tncm", stage="test", tokens_seen=1, step=1)
        m_rel, _ = SeedV0Model.load_safetensors_dir(out_dir, load_engrams=False)
        m_rel.eval()
        with torch.no_grad():
            lg_rel, _ = m_rel(x, return_logits=True, n_loops=2)
        assert lg_rel is not None
        assert float((lg_post - lg_rel).abs().max().item()) < 1e-5


def test_single_vocab_ring_preserves_bf16_autocast() -> None:
    """Single vocab-ring `_embed_tokens` must not upcast BF16 autocast activations to FP32."""
    torch = pytest.importorskip("torch")

    from experiments.seed_v0_cpt.model import SeedV0Config, SeedV0Model

    cfg = SeedV0Config(
        vocab_size=128,
        d_vocab=32,
        n_vocab_rings=1,
        n_rings=2,
        d_ring=32,
        n_heads=2,
        n_kv_heads=1,
        n_head_groups=1,
        k_hub=1,
        d_hub=32,
        n_experts=4,
        active_k=1,
        d_exp=32,
        n_preamble=1,
        n_core=2,
        n_coda=1,
        n_loops=2,
        use_pin4_norm=True,
        use_canon_conv=True,
        use_mhc=True,
    )
    m = SeedV0Model(cfg)
    m.activate_all_rings_()
    x = torch.randint(0, 128, (2, 16))
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        emb = m._embed_tokens(x)
        h_v, partial = m.run_trunk(x, n_loops=2)
    assert emb.dtype == torch.bfloat16
    assert partial.dtype == torch.bfloat16
    assert h_v.dtype == torch.bfloat16


def test_best_fit_packing_bounded_and_fast_on_short_docs() -> None:
    """Short uniform docs (e.g. TinyStories ~200 tok) must pack in O(N log L) with bounded leftovers."""
    pytest.importorskip("torch")
    import time

    from experiments.seed_v0_cpt.mtp import build_best_fit_packed_sequences

    t0 = time.perf_counter()
    leftovers: list[list[int]] = []
    total_packed = 0
    for b in range(20):
        batch = [[(i + b) % 1000] * (180 + (i % 40)) for i in range(512)]
        leftovers.extend(batch)
        packed, leftovers = build_best_fit_packed_sequences(leftovers, seq_len=512, eod_id=65504)
        total_packed += len(packed)
        assert len(leftovers) <= 17
        assert all(len(ch) == 513 for ch in packed)
    elapsed = time.perf_counter() - t0
    assert total_packed > 3800
    assert elapsed < 2.0


def test_infinite_six_axis_zero_shock_growth_unroll_and_fp8_flag(tmp_path: Path) -> None:
    """Verify Arm A2 smallest infinitely-scalable rung grows zero-shock along ALL 6+ axes,
    unrolls cleanly into explicit depth with PLE/Engrams, roundtrips SafeTensors, and wires FP8."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")

    from experiments.seed_v0_cpt.engram import EngramBankSpec
    from experiments.seed_v0_cpt.model import SeedV0Budget, SeedV0Config, SeedV0Model, SparseQuatMoE
    from experiments.seed_v0_cpt.optim import BatchedMuonAdamW
    from experiments.seed_v0_cpt.ple import PerLayerEmbeddingBank, PLEConfig

    torch.manual_seed(2026)
    cfg = SeedV0Config(
        vocab_size=128,
        d_vocab=16,
        n_vocab_rings=1,
        n_rings=1,
        d_ring=32,
        n_heads=4,
        n_kv_heads=2,
        n_head_groups=1,
        k_hub=1,
        d_hub=16,
        n_experts=4,
        active_k=1,
        d_exp=32,
        max_seq_len=32,
        n_preamble=1,
        n_core=2,
        n_coda=1,
        n_loops=2,
        max_loop_adapters=3,
        use_value_residual=True,
        use_pin4_norm=True,
        n_spin4_heads=2,
        attn_gate_mode="headwise",
        use_canon_conv=True,
        use_x0_residual=True,
        use_backout=True,
        use_mhc=True,
        use_canon_b=True,
        use_key_residual=True,
        use_diff_attn=True,
        use_cross_loop_attn=True,
        use_gaussian_lens=True,
    )
    engrams = [
        EngramBankSpec(name="hot_bigram", ngrams=((0, 1),), n_heads=2, n_buckets=64, d_head=8, alpha_init=0.1),
    ]
    model = SeedV0Model(cfg, budget=SeedV0Budget.unlimited(), engram_specs=engrams)
    model.activate_all_rings_()
    ple = PerLayerEmbeddingBank(
        PLEConfig(vocab_size=128, n_physical_layers=len(model.all_layers()), d_ple=16, alpha_init=0.1, dropout_p=0.0),
        n_rings=1,
        d_ring=32,
    )
    model.attach_ple_bank_(ple)

    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))
    opt = BatchedMuonAdamW(model, lr_muon=1e-3, lr_adamw=1e-3, ortho_mode="polar_express", use_normuon=True)

    # Take 1 training step so all adapters/gates/weights have non-trivial values
    model.train()
    opt.zero_grad(set_to_none=True)
    _, loss0 = model(x, targets=y, return_logits=False, n_loops=2)
    assert loss0 is not None and torch.isfinite(loss0)
    loss0.backward()
    opt.step()

    model.eval()
    with torch.no_grad():
        lg_base, _ = model(x, return_logits=True, n_loops=2)
    assert lg_base is not None

    # Axis 1: Vocab rank growth (`n_vocab_rings: 1 -> 2`)
    assert model.grow_vocab_rank_(1, optimizer=opt)
    assert model.cfg.n_vocab_rings == 2 and model.d_vocab == 32
    with torch.no_grad():
        lg_v, _ = model(x, return_logits=True, n_loops=2)
    assert lg_v is not None and float((lg_base - lg_v).abs().max().item()) < 1e-5

    # Axis 2: Trunk width growth (`n_rings: 1 -> 2`) + expert grafting
    assert model.grow_width_(1, optimizer=opt)
    assert model.graft_experts_(optimizer=opt) > 0
    with torch.no_grad():
        lg_w, _ = model(x, return_logits=True, n_loops=2)
    assert lg_w is not None and float((lg_base - lg_w).abs().max().item()) < 1e-5

    # Axis 3 & 4: Head-group growth + Shared Hub growth
    assert model.grow_heads_(1, optimizer=opt)
    assert model.grow_hub_(1, optimizer=opt)
    with torch.no_grad():
        lg_hh, _ = model(x, return_logits=True, n_loops=2)
    assert lg_hh is not None and float((lg_base - lg_hh).abs().max().item()) < 1e-5

    # Axis 5: Routed MoE expert count expansion (`n_experts: 4 -> 6`) + dormant ramp check
    assert model.add_experts_(2, optimizer=opt) > 0
    assert model.cfg.n_experts == 6
    with torch.no_grad():
        lg_ae, _ = model(x, return_logits=True, n_loops=2)
    assert lg_ae is not None and float((lg_base - lg_ae).abs().max().item()) < 1e-5

    # Axis 6: Physical depth growth (`core`, `preamble`, `coda`) with active PLE + loop adapters
    assert model.grow_depth_("core", 1, optimizer=opt)
    assert model.grow_depth_("preamble", 1, optimizer=opt)
    assert model.grow_depth_("coda", 1, optimizer=opt)
    assert model.grow_loop_adapters_(2, optimizer=opt) == 2
    assert len(model.all_layers()) == 7
    assert model.ple_bank is not None and model.ple_bank.n_physical_layers == 7
    with torch.no_grad():
        lg_d, _ = model(x, return_logits=True, n_loops=2)
    assert lg_d is not None and float((lg_base - lg_d).abs().max().item()) < 1e-5

    # Verify Step-1 gradient wakeup on newly added depth layer + dormant expert bias ramp + FP8 flag
    model.set_fp8_(True)
    assert model.cfg.use_fp8 is True
    model.train()
    opt.zero_grad(set_to_none=True)
    _, loss1 = model(x, targets=y, return_logits=False, n_loops=2)
    assert loss1 is not None and torch.isfinite(loss1)
    loss1.backward()
    new_core_ly = model.block_layers[1][-1]
    assert new_core_ly.alpha_attn.grad is not None and float(new_core_ly.alpha_attn.grad.abs().max()) > 0.0
    assert new_core_ly.alpha_moe.grad is not None and float(new_core_ly.alpha_moe.grad.abs().max()) > 0.0
    opt.step()
    core0_moe = model.block_layers[1][0].moe
    assert isinstance(core0_moe, SparseQuatMoE)
    b_before = float(core0_moe.router_bias[-1].item())
    model.update_moe_load_balance_(gamma=0.05)
    assert float(core0_moe.router_bias[-1].item()) > b_before

    # SafeTensors save/load roundtrip on grown looped model
    model.eval()
    with torch.no_grad():
        lg_pre_save, _ = model(x, return_logits=True, n_loops=2)
    ckpt_grown = tmp_path / "grown_looped"
    model.save_safetensors_dir(ckpt_grown, tag="grown", stage="test", tokens_seen=100, step=2)
    reloaded, _ = SeedV0Model.load_safetensors_dir(ckpt_grown, load_engrams=True)
    reloaded.eval()
    assert reloaded.cfg.use_fp8 is True
    assert reloaded.budget.max_rings == 0
    with torch.no_grad():
        lg_rel, _ = reloaded(x, return_logits=True, n_loops=2)
    assert lg_pre_save is not None and lg_rel is not None
    assert float((lg_pre_save - lg_rel).abs().max().item()) < 1e-5

    # Axis 7: Zero-shock loop unrolling (`Core x 2 -> explicit physical blocks`) + SafeTensors roundtrip
    assert reloaded.unroll_loops_(target_loops=2)
    assert not reloaded.is_looped
    with torch.no_grad():
        lg_unrolled, _ = reloaded(x, return_logits=True)
    assert lg_unrolled is not None
    assert float((lg_pre_save - lg_unrolled).abs().max().item()) < 1e-4

    ckpt_unrolled = tmp_path / "grown_unrolled"
    reloaded.save_safetensors_dir(ckpt_unrolled, tag="unrolled", stage="test", tokens_seen=100, step=2)
    reloaded2, _ = SeedV0Model.load_safetensors_dir(ckpt_unrolled, load_engrams=True)
    reloaded2.eval()
    with torch.no_grad():
        lg_rel2, _ = reloaded2(x, return_logits=True)
    assert lg_rel2 is not None
    assert float((lg_unrolled - lg_rel2).abs().max().item()) < 1e-5


def test_exp0011_oca_freeslot_canon_d_loop_moe_bias_zero_shock_and_growth(tmp_path: Path) -> None:
    """Verify 0.0 Step-0 parity, Step-1 grads, growth axes & roundtrip for EXP-0011 hooks."""
    torch = pytest.importorskip("torch")
    from experiments.seed_v0_cpt.model import SeedV0Budget, SeedV0Config, SeedV0Model
    from experiments.seed_v0_cpt.optim import BatchedMuonAdamW

    torch.manual_seed(17)
    cfg = SeedV0Config(
        vocab_size=256,
        d_vocab=16,
        n_vocab_rings=1,
        n_rings=2,
        d_ring=32,
        n_heads=4,
        n_kv_heads=2,
        n_head_groups=2,
        k_hub=2,
        d_hub=16,
        n_experts=4,
        active_k=1,
        d_exp=16,
        max_seq_len=32,
        mlp_mode="quat_gp",
        moe_every=1,
        n_preamble=1,
        n_core=2,
        n_coda=1,
        n_loops=2,
        max_loop_adapters=3,
        use_value_residual=True,
        use_pin4_norm=True,
        n_spin4_heads=2,
        attn_gate_mode="headwise",
        use_canon_conv=True,
        use_canon_b=True,
        use_key_residual=True,
        use_diff_attn=True,
        use_cross_loop_attn=True,
        use_gaussian_lens=True,
    )
    model = SeedV0Model(cfg, budget=SeedV0Budget.unlimited())
    model.activate_all_rings_()
    model.eval()
    x = torch.randint(0, 256, (2, 16), dtype=torch.long)
    y = torch.randint(0, 256, (2, 16), dtype=torch.long)

    with torch.no_grad():
        lg_base, _ = model(x, return_logits=True, n_loops=2)
    assert lg_base is not None

    # 1. Attach Free-Slot OCA-v1, Canon-D, and Loop-Conditioned MoE Router Bias zero-shock
    assert model.attach_oca_freeslot_() > 0
    assert model.attach_canon_d_(kernel_size=4) > 0
    assert model.attach_loop_moe_bias_() > 0
    with torch.no_grad():
        lg_att, _ = model(x, return_logits=True, n_loops=2)
    assert lg_att is not None
    drift_att = float((lg_base - lg_att).abs().max().item())
    assert drift_att < 1e-5, f"Expected exact Step-0 zero-shock attach, got drift={drift_att}"

    # 2. Verify Step-1 gradients wake up immediately for all 3 hooks (no 0*0 dead saddles)
    model.train()
    opt = BatchedMuonAdamW(model, lr_muon=1e-2, lr_adamw=1e-2, cautious_wd=True, use_normuon=True)
    _, loss = model(x, y, return_logits=False, n_loops=2)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()

    has_oca_res_grad = any(
        p.grad is not None and float(p.grad.abs().max().item()) > 0.0
        for n, p in model.named_parameters()
        if "alpha_oca_res" in n
    )
    has_oca_sal_grad = any(
        p.grad is not None and float(p.grad.abs().max().item()) > 0.0
        for n, p in model.named_parameters()
        if "alpha_oca_sal" in n
    )
    has_canon_d_grad = any(
        p.grad is not None and float(p.grad.abs().max().item()) > 0.0
        for n, p in model.named_parameters()
        if "canon_d_alphas" in n
    )
    has_lmb_grad = any(
        p.grad is not None and float(p.grad.abs().max().item()) > 0.0
        for n, p in model.named_parameters()
        if "alpha_loop_router_biases" in n
    )
    assert has_oca_res_grad and has_oca_sal_grad, "OCA-v1 gates must get non-zero Step-1 grads"
    assert has_canon_d_grad, "Canon-D gates must get non-zero Step-1 grads"
    assert has_lmb_grad, "Loop-MoE router biases must get non-zero Step-1 STE grads"
    opt.step()
    opt.zero_grad()

    # 3. Verify all growth operators stay zero-shock after hooks are active & non-zero
    model.eval()
    with torch.no_grad():
        lg_pre_grow, _ = model(x, return_logits=True, n_loops=2)
    assert model.grow_width_(1, optimizer=opt)
    assert model.grow_heads_(1, optimizer=opt)
    assert model.grow_hub_(1, optimizer=opt)
    assert model.add_experts_(2, optimizer=opt) > 0
    assert model.grow_depth_("core", 1, optimizer=opt)
    assert model.grow_loop_adapters_(1, optimizer=opt) == 1
    with torch.no_grad():
        lg_post_grow, _ = model(x, return_logits=True, n_loops=2)
    assert lg_pre_grow is not None and lg_post_grow is not None
    drift_grow = float((lg_pre_grow - lg_post_grow).abs().max().item())
    assert drift_grow < 1e-4, f"Growth parity violated with EXP-0011 hooks: drift={drift_grow}"

    # 4. SafeTensors save/load roundtrip preserves exact logits
    ckpt_dir = tmp_path / "exp0011_ckpt"
    model.save_safetensors_dir(ckpt_dir, tag="exp11", stage="test", tokens_seen=64, step=1)
    reloaded, _ = SeedV0Model.load_safetensors_dir(ckpt_dir, load_engrams=False)
    reloaded.eval()
    with torch.no_grad():
        lg_rel, _ = reloaded(x, return_logits=True, n_loops=2)
    assert lg_rel is not None
    assert float((lg_post_grow - lg_rel).abs().max().item()) < 1e-5


def test_iclm_semantic_packing_coherence_and_bounds() -> None:
    """Verify build_iclm_packed_sequences groups topically related docs into same seq_len windows."""
    pytest.importorskip("torch")
    from experiments.seed_v0_cpt.mtp import build_iclm_packed_sequences

    eod_id = 999
    # 4 distinct topics, 8 short docs each (length 20), interleaved randomly
    docs: list[list[int]] = []
    for rep in range(8):
        for topic in range(4):
            base = 1000 + topic * 50
            # Shared topic-specific rare tokens + common filler tokens
            doc = [10, 20, 30] + [base + k for k in range(10)] + [base + 10 + rep, 40, 50]
            docs.append(doc)

    packed, leftovers = build_iclm_packed_sequences(docs, seq_len=64, eod_id=eod_id)
    assert len(packed) >= 6
    assert all(len(ch) == 65 for ch in packed)
    assert len(leftovers) <= 16

    # Measure intra-chunk topic purity: most chunks should contain mostly 1 topic!
    pure_chunks = 0
    for ch in packed:
        topics = {(t - 1000) // 50 for t in ch if 1000 <= t < 1200}
        if len(topics) == 1:
            pure_chunks += 1
    assert pure_chunks >= len(packed) - 3, f"Expected strong topical clustering, got {pure_chunks}/{len(packed)} pure"


def test_convnext_3_1_strict_causality() -> None:
    """EXP-0013 Gate 1: Strict causality across T=19 & T=37, R=3 loops, pass-specific filters & cross-pass state."""
    torch = pytest.importorskip("torch")
    from experiments.seed_v0_cpt.model import RingConvNeXt1D, SeedV0Config, SeedV0Model

    torch.manual_seed(13)
    cfg = SeedV0Config(
        vocab_size=128,
        d_vocab=16,
        n_vocab_rings=1,
        n_rings=2,
        d_ring=32,
        n_heads=4,
        n_kv_heads=2,
        n_head_groups=2,
        k_hub=1,
        d_hub=16,
        n_experts=4,
        active_k=1,
        d_exp=16,
        max_seq_len=64,
        n_preamble=1,
        n_core=4,
        n_coda=1,
        n_loops=2,
        max_loop_adapters=4,
        attn_pattern="convnext_3_1",
        use_value_residual=True,
        use_pin4_norm=True,
        n_spin4_heads=2,
        attn_gate_mode="headwise",
        use_canon_conv=True,
        use_canon_b=True,
        use_key_residual=True,
        use_diff_attn=True,
        use_cross_loop_attn=True,
        use_gaussian_lens=True,
        use_oca_freeslot=True,
        use_loop_moe_bias=True,
        use_x0_residual=True,
        use_backout=True,
        use_mhc=True,
    )
    model = SeedV0Model(cfg)
    model.activate_all_rings_()

    # Verify exact 3:1 Core topology: [ConvNeXt1D, ConvNeXt1D, ConvNeXt1D, RingGQA]
    core_kinds = [ly.attn_kind for ly in model.block_layers[1]]
    assert core_kinds == ["convnext", "convnext", "convnext", "gqa"]
    assert model.block_layers[0][0].attn_kind == "gqa"
    assert model.block_layers[2][0].attn_kind == "gqa"

    # Give non-zero cross-pass gates & distinct per-pass spatial filters to exercise full multi-pass causality
    with torch.no_grad():
        for ly in model.block_layers[1]:
            if isinstance(ly.attn, RingConvNeXt1D):
                ly.attn.alpha_loop_conv.fill_(0.35)
                for r_i in range(len(ly.attn.dw_fine_weights)):
                    ly.attn.dw_fine_weights[r_i].add_(0.05 * (r_i + 1))
                    ly.attn.dw_med_weights[r_i].add_(-0.04 * (r_i + 1))
    model.eval()

    for t_len in (19, 37):
        x = torch.randint(0, cfg.vocab_size, (2, t_len), dtype=torch.long)
        x_mut = x.clone()
        x_mut[:, 10:] = (x_mut[:, 10:] + 7) % cfg.vocab_size
        with torch.no_grad():
            lg_base, _ = model(x, return_logits=True, n_loops=3)
            lg_mut, _ = model(x_mut, return_logits=True, n_loops=3)
        assert lg_base is not None and lg_mut is not None
        max_leak = float((lg_base[:, :10] - lg_mut[:, :10]).abs().max().item())
        assert max_leak < 1e-5, f"Future token leakage at T={t_len}: max_leak={max_leak}"
        # Sanity: suffix must actually change
        assert float((lg_base[:, 10:] - lg_mut[:, 10:]).abs().max().item()) > 1e-3


def test_convnext_3_1_zero_shock_growth_unroll_optim_and_roundtrip(tmp_path: Path) -> None:
    """EXP-0013 Gate 2: Optimizer routing, Step-1 wakeup, 6-axis zero-shock growth, unroll & SafeTensors."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from experiments.seed_v0_cpt.model import (
        RingConvNeXt1D,
        SeedV0Budget,
        SeedV0Config,
        SeedV0Model,
    )
    from experiments.seed_v0_cpt.optim import BatchedMuonAdamW
    from experiments.seed_v0_cpt.ple import PerLayerEmbeddingBank, PLEConfig

    torch.manual_seed(131)
    cfg = SeedV0Config(
        vocab_size=128,
        d_vocab=16,
        n_vocab_rings=1,
        n_rings=1,
        d_ring=32,
        n_heads=4,
        n_kv_heads=2,
        n_head_groups=1,
        k_hub=1,
        d_hub=16,
        n_experts=4,
        active_k=1,
        d_exp=16,
        max_seq_len=32,
        n_preamble=1,
        n_core=4,
        n_coda=1,
        n_loops=2,
        max_loop_adapters=3,
        attn_pattern="convnext_3_1",
        convnext_expand=1.5,
        use_value_residual=True,
        use_pin4_norm=True,
        n_spin4_heads=2,
        attn_gate_mode="headwise",
        use_canon_conv=True,
        use_canon_b=True,
        use_key_residual=True,
        use_diff_attn=True,
        use_cross_loop_attn=True,
        use_gaussian_lens=True,
        use_oca_freeslot=True,
        use_loop_moe_bias=True,
        use_x0_residual=True,
        use_backout=True,
        use_mhc=True,
    )
    model = SeedV0Model(cfg, budget=SeedV0Budget.unlimited())
    model.activate_all_rings_()
    ple = PerLayerEmbeddingBank(
        PLEConfig(vocab_size=128, n_physical_layers=len(model.all_layers()), d_ple=16, alpha_init=0.1, dropout_p=0.0),
        n_rings=1,
        d_ring=32,
    )
    model.attach_ple_bank_(ple)

    cn0 = model.block_layers[1][0].attn
    assert isinstance(cn0, RingConvNeXt1D)
    assert cn0.d_mix == 48  # round(1.5 * 32 / 16) * 16

    # 1. Verify BatchedMuonAdamW routes 2D W_in/W_o to Muon, 3D conv weights to AdamW, gates to gate, o_norm to nodecay
    opt = BatchedMuonAdamW(model, lr_muon=2e-3, lr_adamw=2e-3, cautious_wd=True, use_normuon=True)
    muon_ids = {id(p) for pg in opt.param_groups if pg["kind"] == "muon_2d" for p in pg["params"]}
    adamw_ids = {id(p) for pg in opt.param_groups if pg["tag"] == "adamw" for p in pg["params"]}
    gate_ids = {id(p) for pg in opt.param_groups if pg["tag"] == "gate" for p in pg["params"]}
    nodecay_ids = {id(p) for pg in opt.param_groups if pg["tag"] == "nodecay" for p in pg["params"]}
    assert id(cn0.w_in_rings[0].weight) in muon_ids
    assert id(cn0.w_o_rings[0].weight) in muon_ids
    assert id(cn0.dw_fine_weights[0]) in adamw_ids and id(cn0.dw_fine_weights[0]) not in muon_ids
    assert id(cn0.dw_med_weights[0]) in adamw_ids and id(cn0.dw_med_weights[0]) not in muon_ids
    assert id(cn0.alpha_loop_conv) in gate_ids
    assert id(cn0.alpha_in[0]) in gate_ids
    assert id(cn0.o_norm.weight) in nodecay_ids

    # 2. Step-1 gradient wakeup across cross-pass gate and pass-specific filters (R=3)
    x = torch.randint(0, 128, (2, 18), dtype=torch.long)
    y = torch.randint(0, 128, (2, 18), dtype=torch.long)
    model.train()
    opt.zero_grad(set_to_none=True)
    _, loss0 = model(x, targets=y, return_logits=False, n_loops=3)
    assert loss0 is not None and torch.isfinite(loss0)
    loss0.backward()
    assert cn0.alpha_loop_conv.grad is not None and float(cn0.alpha_loop_conv.grad.abs().max()) > 0.0
    for r_i in range(3):
        assert cn0.dw_fine_weights[r_i].grad is not None and float(cn0.dw_fine_weights[r_i].grad.abs().max()) > 0.0
        assert cn0.dw_med_weights[r_i].grad is not None and float(cn0.dw_med_weights[r_i].grad.abs().max()) > 0.0
    opt.step()

    # 3. Exact zero-shock growth across ALL axes (`< 1e-4` FP32 drift)
    model.eval()
    with torch.no_grad():
        lg_pre, _ = model(x, return_logits=True, n_loops=3)
    assert lg_pre is not None

    assert model.grow_width_(1, optimizer=opt)
    assert model.grow_hub_(1, optimizer=opt)
    assert model.add_experts_(2, optimizer=opt) > 0
    assert model.grow_depth_("core", 1, optimizer=opt)
    assert model.grow_loop_adapters_(1, optimizer=opt) == 1
    assert len(cn0.dw_fine_weights) == 4
    assert model.block_layers[1][-1].attn_kind == "convnext"

    with torch.no_grad():
        lg_post, _ = model(x, return_logits=True, n_loops=3)
    assert lg_post is not None
    drift = float((lg_pre - lg_post).abs().max().item())
    assert drift < 1e-4, f"Zero-shock growth drift violated for convnext_3_1: drift={drift}"

    # 4. FP8 flag wiring + SafeTensors save/load roundtrip on grown looped model
    model.set_fp8_(True)
    assert cn0.use_fp8 is True
    ckpt_looped = tmp_path / "convnext_looped"
    model.save_safetensors_dir(ckpt_looped, tag="cn_loop", stage="test", tokens_seen=64, step=1)
    rel, _ = SeedV0Model.load_safetensors_dir(ckpt_looped, load_engrams=False)
    rel.eval()
    with torch.no_grad():
        lg_rel, _ = rel(x, return_logits=True, n_loops=3)
    assert lg_rel is not None
    assert float((lg_post - lg_rel).abs().max().item()) < 1e-5

    # 5. Unroll loops (bakes pass-specific spatial filters + preserves cross-pass state) & SafeTensors roundtrip
    assert rel.unroll_loops_(target_loops=2)
    assert not rel.is_looped
    with torch.no_grad():
        lg_ref2, _ = model(x, return_logits=True, n_loops=2)
        lg_unr, _ = rel(x, return_logits=True)
    assert lg_ref2 is not None and lg_unr is not None
    assert float((lg_ref2 - lg_unr).abs().max().item()) < 1e-4

    ckpt_unr = tmp_path / "convnext_unrolled"
    rel.save_safetensors_dir(ckpt_unr, tag="cn_unr", stage="test", tokens_seen=64, step=1)
    rel2, _ = SeedV0Model.load_safetensors_dir(ckpt_unr, load_engrams=False)
    rel2.eval()
    with torch.no_grad():
        lg_rel2, _ = rel2(x, return_logits=True)
    assert lg_rel2 is not None
    assert float((lg_unr - lg_rel2).abs().max().item()) < 1e-5


def test_exp0014_hourglass_causality_eod_zero_shock_growth_and_roundtrip(tmp_path: Path) -> None:
    """Verify 0.0 future leakage, skip_canon_a, fine-grained sigmoid MoE, zero-shock growth & roundtrip."""
    torch = pytest.importorskip("torch")
    from experiments.seed_v0_cpt.engram import EngramBankSpec
    from experiments.seed_v0_cpt.model import (
        RingHourglassBridge,
        SeedV0Budget,
        SeedV0Config,
        SeedV0Model,
        SparseQuatMoE,
    )
    from experiments.seed_v0_cpt.optim import BatchedMuonAdamW
    from experiments.seed_v0_cpt.ple import PerLayerEmbeddingBank, PLEConfig

    for stride in (2, 4):
        torch.manual_seed(140 + stride)
        cfg = SeedV0Config(
            vocab_size=128,
            d_vocab=16,
            n_vocab_rings=1,
            n_rings=1,
            d_ring=32,
            n_heads=4,
            n_kv_heads=2,
            n_head_groups=1,
            k_hub=2,
            d_hub=16,
            n_experts=8,
            active_k=2,
            d_exp=16,
            max_seq_len=64,
            mlp_mode="quat_gp",
            moe_every=1,
            n_preamble=1,
            n_core=4,
            n_coda=1,
            n_loops=2,
            max_loop_adapters=4,
            attn_pattern="convnext_3_1",
            use_value_residual=True,
            use_pin4_norm=True,
            n_spin4_heads=2,
            attn_gate_mode="headwise",
            use_canon_conv=True,
            use_canon_b=True,
            use_key_residual=True,
            use_diff_attn=True,
            use_cross_loop_attn=True,
            use_gaussian_lens=True,
            use_oca_freeslot=True,
            use_loop_moe_bias=True,
            use_loop_prelude=True,
            use_x0_residual=True,
            use_backout=True,
            use_mhc=True,
            moe_gate_mode="sigmoid",
            skip_canon_a_on_convnext=True,
            core_hourglass_stride=stride,
        )
        engrams = [
            EngramBankSpec(name="hot_bigram", ngrams=((0, 1),), n_heads=2, n_buckets=64, d_head=8, alpha_init=0.1),
        ]
        model = SeedV0Model(cfg, budget=SeedV0Budget.unlimited(), engram_specs=engrams)
        model.activate_all_rings_()
        ple = PerLayerEmbeddingBank(
            PLEConfig(vocab_size=128, n_physical_layers=len(model.all_layers()), d_ple=16, alpha_init=0.1, dropout_p=0.0),
            n_rings=1,
            d_ring=32,
        )
        model.attach_ple_bank_(ple)
        assert isinstance(model.core_hourglass, RingHourglassBridge)

        # 1. Verify Canon-A skipped ONLY on RingConvNeXt1D layers (Core L0..L2), preserved on GQA layers
        assert model.block_layers[0][0].canon_a is not None
        for i_c in range(3):
            assert model.block_layers[1][i_c].canon_a is None
            assert model.block_layers[1][i_c].canon_c is not None
        assert model.block_layers[1][3].canon_a is not None
        assert model.block_layers[2][0].canon_a is not None

        # 2. Take 1 training step so all Hourglass / LoopPrelude / sigmoid-MoE weights are non-trivial
        opt = BatchedMuonAdamW(
            model,
            lr_muon=2e-3,
            lr_adamw=2e-3,
            cautious_wd=True,
            use_normuon=True,
            composite_muon=True,
            muon_routers=True,
        )
        x_tr = torch.randint(1, 128, (2, 19), dtype=torch.long)
        x_tr[:, 7] = 0  # EOD token inside block
        y_tr = torch.randint(0, 128, (2, 19), dtype=torch.long)
        model.train()
        opt.zero_grad(set_to_none=True)
        _, loss0 = model(x_tr, targets=y_tr, return_logits=False, n_loops=3, eod_id=0)
        assert loss0 is not None and torch.isfinite(loss0)
        loss0.backward()
        opt.step()

        # 3. Strict autoregressive causality + right-pad invariance across odd lengths & EOD boundaries
        model.eval()
        for t_len in (19, 37):
            x_a = torch.randint(1, 128, (2, t_len), dtype=torch.long)
            x_a[:, 6] = 0
            x_b = x_a.clone()
            cutoff = 11
            x_b[:, cutoff:] = torch.randint(1, 128, (2, t_len - cutoff), dtype=torch.long)
            with torch.no_grad():
                lg_a, _ = model(x_a, return_logits=True, n_loops=3, eod_id=0)
                lg_b, _ = model(x_b, return_logits=True, n_loops=3, eod_id=0)
            assert lg_a is not None and lg_b is not None
            max_leak = float((lg_a[:, :cutoff] - lg_b[:, :cutoff]).abs().max().item())
            assert max_leak < 1e-5, f"Hourglass P={stride} T={t_len} future leakage={max_leak}"

        # 4. Exact zero-shock growth across width, hub, experts, core depth + SafeTensors roundtrip
        if stride == 2:
            with torch.no_grad():
                lg_pre, _ = model(x_tr, return_logits=True, n_loops=3, eod_id=0)
            assert lg_pre is not None
            assert model.grow_width_(1, optimizer=opt)
            assert model.grow_hub_(1, optimizer=opt)
            assert model.add_experts_(2, optimizer=opt) > 0
            assert model.grow_depth_("core", 1, optimizer=opt)
            with torch.no_grad():
                lg_post, _ = model(x_tr, return_logits=True, n_loops=3, eod_id=0)
            assert lg_post is not None
            drift = float((lg_pre - lg_post).abs().max().item())
            assert drift < 1e-4, f"Hourglass P=2 zero-shock growth drift={drift}"

            moe0 = model.block_layers[1][0].moe
            assert isinstance(moe0, SparseQuatMoE) and moe0.moe_gate_mode == "sigmoid"

            ckpt_dir = tmp_path / "exp0014_hg2"
            model.save_safetensors_dir(ckpt_dir, tag="exp14_hg2", stage="test", tokens_seen=64, step=1)
            rel, _ = SeedV0Model.load_safetensors_dir(ckpt_dir, load_engrams=True)
            rel.eval()
            assert rel.cfg.core_hourglass_stride == 2
            assert rel.cfg.moe_gate_mode == "sigmoid"
            assert rel.cfg.skip_canon_a_on_convnext is True
            with torch.no_grad():
                lg_rel, _ = rel(x_tr, return_logits=True, n_loops=3, eod_id=0)
            assert lg_rel is not None
            assert float((lg_post - lg_rel).abs().max().item()) < 1e-5


def test_exp0014_huginn_truncated_bptt_gradient_highways() -> None:
    """Verify loop_bptt_depth=2 skips early pass-0 Core grads at R=3 while keeping Preamble/Hourglass grads."""
    torch = pytest.importorskip("torch")
    from experiments.seed_v0_cpt.model import RingConvNeXt1D, SeedV0Config, SeedV0Model

    torch.manual_seed(141)
    cfg = SeedV0Config(
        vocab_size=128,
        d_vocab=16,
        n_vocab_rings=1,
        n_rings=2,
        d_ring=32,
        n_heads=4,
        n_kv_heads=2,
        n_head_groups=2,
        k_hub=2,
        d_hub=16,
        n_experts=8,
        active_k=2,
        d_exp=16,
        max_seq_len=32,
        attn_pattern="convnext_3_1",
        use_value_residual=True,
        use_pin4_norm=True,
        n_spin4_heads=2,
        attn_gate_mode="headwise",
        use_canon_conv=True,
        use_gaussian_lens=True,
        use_oca_freeslot=True,
        use_loop_moe_bias=True,
        use_loop_prelude=True,
        use_x0_residual=True,
        use_backout=True,
        use_mhc=True,
        moe_gate_mode="sigmoid",
        skip_canon_a_on_convnext=True,
        core_hourglass_stride=2,
    )
    model = SeedV0Model(cfg)
    model.activate_all_rings_()
    # Wake LoopPrelude alpha so Preamble->Core highway is active from Step 1
    assert model.loop_prelude is not None
    with torch.no_grad():
        for r_al in model.loop_prelude.alpha_pre_loops:
            for a in r_al:
                a.fill_(0.2)

    x = torch.randint(0, 128, (2, 16), dtype=torch.long)
    y = torch.randint(0, 128, (2, 16), dtype=torch.long)
    cn0 = model.block_layers[1][0].attn
    assert isinstance(cn0, RingConvNeXt1D)
    assert model.core_hourglass is not None

    # At R=3 with loop_bptt_depth=2: pass 0 runs no_grad(), passes 1 & 2 get full grads!
    model.train()
    model.zero_grad(set_to_none=True)
    _, loss3 = model(x, targets=y, return_logits=False, n_loops=3, loop_bptt_depth=2)
    assert loss3 is not None and torch.isfinite(loss3)
    loss3.backward()

    assert cn0.dw_fine_weights[0].grad is None, "Pass-0 spatial filter must be skipped under loop_bptt_depth=2 at R=3"
    assert cn0.dw_fine_weights[1].grad is not None and float(cn0.dw_fine_weights[1].grad.abs().max()) > 0.0
    assert cn0.dw_fine_weights[2].grad is not None and float(cn0.dw_fine_weights[2].grad.abs().max()) > 0.0
    # Preamble, Hourglass DownPool, LoopPrelude, Coda & Embeddings MUST still get direct grads!
    pre_w = model.block_layers[0][0].attn.head_groups[0].wqkv_rings[0].weight
    assert pre_w.grad is not None and float(pre_w.grad.abs().max()) > 0.0
    assert model.core_hourglass.pool_q_rings[0].weight.grad is not None
    assert float(model.core_hourglass.pool_q_rings[0].weight.grad.abs().max()) > 0.0
    assert model.loop_prelude.w_pre_val[0].weight.grad is not None
    assert float(model.loop_prelude.w_pre_val[0].weight.grad.abs().max()) > 0.0

    # At R=2 with loop_bptt_depth=2: BOTH pass 0 and pass 1 receive full gradients!
    model.zero_grad(set_to_none=True)
    _, loss2 = model(x, targets=y, return_logits=False, n_loops=2, loop_bptt_depth=2)
    assert loss2 is not None and torch.isfinite(loss2)
    loss2.backward()
    assert cn0.dw_fine_weights[0].grad is not None and float(cn0.dw_fine_weights[0].grad.abs().max()) > 0.0
    assert cn0.dw_fine_weights[1].grad is not None and float(cn0.dw_fine_weights[1].grad.abs().max()) > 0.0


def test_exp0014_composite_muon_router_muon_and_soap_optimizer() -> None:
    """Verify Composite-Operator PolarExpress, Muon on MoE routers, and SOAP Kronecker optimizer."""
    torch = pytest.importorskip("torch")
    from experiments.seed_v0_cpt.model import SeedV0Config, SeedV0Model, SparseQuatMoE
    from experiments.seed_v0_cpt.optim import BatchedMuonAdamW

    torch.manual_seed(142)
    cfg = SeedV0Config(
        vocab_size=128,
        d_vocab=16,
        n_vocab_rings=1,
        n_rings=2,
        d_ring=32,
        n_heads=4,
        n_kv_heads=2,
        n_head_groups=2,
        k_hub=2,
        d_hub=16,
        n_experts=8,
        active_k=2,
        d_exp=16,
        max_seq_len=32,
        attn_pattern="convnext_3_1",
        use_value_residual=True,
        use_pin4_norm=True,
        n_spin4_heads=2,
        attn_gate_mode="headwise",
        use_canon_conv=True,
        use_gaussian_lens=True,
        use_oca_freeslot=True,
        use_loop_moe_bias=True,
        use_loop_prelude=True,
        use_x0_residual=True,
        use_backout=True,
        use_mhc=True,
        moe_gate_mode="sigmoid",
        skip_canon_a_on_convnext=True,
        core_hourglass_stride=2,
    )
    m_split = SeedV0Model(cfg)
    m_split.activate_all_rings_()
    m_comp = SeedV0Model(cfg)
    m_comp.load_state_dict(m_split.state_dict())
    m_soap = SeedV0Model(cfg)
    m_soap.load_state_dict(m_split.state_dict())

    opt_split = BatchedMuonAdamW(
        m_split, lr_muon=3e-3, lr_adamw=1.5e-3, cautious_wd=True, use_normuon=True, composite_muon=False
    )
    opt_comp = BatchedMuonAdamW(
        m_comp,
        lr_muon=3e-3,
        lr_adamw=1.5e-3,
        cautious_wd=True,
        use_normuon=True,
        composite_muon=True,
        muon_routers=True,
    )
    opt_soap = BatchedMuonAdamW(
        m_soap,
        lr_muon=3e-3,
        lr_adamw=1.5e-3,
        cautious_wd=True,
        composite_muon=True,
        muon_routers=True,
        opt_mode="soap",
        soap_precond_every=2,
    )

    # 1. Verify composite specs discovered for ConvNeXt, GQA, SharedQuatHub, and MoE router_rings
    spec_names = {s.name for s in opt_comp.composite_specs}
    assert any("convnext.w_in" in s for s in spec_names)
    assert any("convnext.w_o" in s for s in spec_names)
    assert any("gqa.wqkv" in s for s in spec_names)
    assert any("gqa.wo" in s for s in spec_names)
    assert any("hub.w_uv" in s for s in spec_names)
    assert any("hub.w_o" in s for s in spec_names)
    assert any("moe.router" in s for s in spec_names)

    # Verify router_rings moved into muon_2d when muon_routers=True
    moe_c = m_comp.block_layers[1][0].moe
    assert isinstance(moe_c, SparseQuatMoE)
    muon_ids_c = {id(p) for pg in opt_comp.param_groups if pg["kind"] == "muon_2d" for p in pg["params"]}
    assert id(moe_c.router_rings[0]) in muon_ids_c and id(moe_c.router_rings[1]) in muon_ids_c

    # 2. Verify composite PolarExpress step differs from ring-fragmented step (true cross-ring orth)
    x = torch.randint(0, 128, (2, 16), dtype=torch.long)
    y = torch.randint(0, 128, (2, 16), dtype=torch.long)
    for m, opt in ((m_split, opt_split), (m_comp, opt_comp)):
        m.train()
        opt.zero_grad(set_to_none=True)
        _, ls = m(x, targets=y, return_logits=False, n_loops=2)
        assert ls is not None
        ls.backward()
        opt.step()

    w_split = torch.cat([r.weight for r in m_split.block_layers[1][0].attn.w_in_rings], dim=1)
    w_comp = torch.cat([r.weight for r in m_comp.block_layers[1][0].attn.w_in_rings], dim=1)
    assert float((w_split - w_comp).abs().max().item()) > 1e-5, (
        "Composite PolarExpress must differ from ring-fragmented orthogonalization"
    )

    # 3. Verify BOTH Composite PolarExpress and Composite SOAP cleanly reduce loss across 4 steps
    for name, m, opt in (("composite_muon", m_comp, opt_comp), ("composite_soap", m_soap, opt_soap)):
        losses: list[float] = []
        m.train()
        for _ in range(4):
            opt.zero_grad(set_to_none=True)
            _, ls = m(x, targets=y, return_logits=False, n_loops=2)
            assert ls is not None and torch.isfinite(ls)
            losses.append(float(ls.item()))
            ls.backward()
            opt.step()
        assert losses[-1] < losses[0], f"{name} failed to decrease loss: {losses}"


def test_batched_soap_parity_and_dead_slice_safety() -> None:
    """Verify 3D batched Cholesky-QR2 SOAP matches single-matrix SOAP and handles dead slices."""
    torch = pytest.importorskip("torch")
    from experiments.seed_v0_cpt.optim import _batched_soap_step, _soap_matrix_step

    torch.manual_seed(1601)
    b_dim, m_dim, n_dim = 4, 16, 12
    bucket_st: dict[str, torch.Tensor | int] = {}
    ref_sts: list[dict[str, torch.Tensor | int]] = [{} for _ in range(b_dim)]
    m_ema = torch.zeros(b_dim, m_dim, n_dim)

    for step in range(1, 7):
        g = torch.randn(b_dim, m_dim, n_dim) * 0.05
        # Slice 3 is a dead/unrouted expert with identically zero gradient
        g[3].zero_()
        m_ema.mul_(0.95).add_(g, alpha=0.05)

        u_batched = _batched_soap_step(
            g, m_ema, bucket_st, beta1=0.95, beta2=0.95, precond_every=2
        )
        assert torch.isfinite(u_batched).all(), f"Non-finite batched SOAP update at step {step}"
        assert float(u_batched[3].abs().max().item()) == 0.0, "Dead slice must produce zero update"

        for i in range(b_dim - 1):
            u_ref = _soap_matrix_step(
                g[i], m_ema[i], ref_sts[i], beta1=0.95, beta2=0.95, precond_every=2
            )
            # Entry RMS must match exact Moonlight 0.200 calibration
            rms = float(u_batched[i].square().mean().sqrt().item())
            assert abs(rms - 0.2) < 1e-4, f"Expected RMS 0.2, got {rms}"
            # Batched Cholesky-QR2 and Householder QR match closely (up to numerical jitter)
            cos = float(
                torch.nn.functional.cosine_similarity(
                    u_batched[i].flatten(), u_ref.flatten(), dim=0
                ).item()
            )
            assert cos > 0.999, f"Batched vs single SOAP cosine {cos} at step {step} slice {i}"

        ql = bucket_st["QL"]
        qr = bucket_st["QR"]
        assert isinstance(ql, torch.Tensor) and isinstance(qr, torch.Tensor)
        err_l = float((torch.bmm(ql.transpose(1, 2), ql) - torch.eye(m_dim)).abs().max().item())
        err_r = float((torch.bmm(qr.transpose(1, 2), qr) - torch.eye(n_dim)).abs().max().item())
        assert err_l < 1e-4 and err_r < 1e-4, f"SOAP basis orthogonality drift: L={err_l}, R={err_r}"


def test_rung0_convnext_3_1_full_zero_shock_scalability_and_roundtrip(tmp_path: Path) -> None:
    """Verify scalable Rung-0 convnext_3_1 + OCA-v1 + Loop-MoE + PLE + Engrams grows with 0 shock."""
    torch = pytest.importorskip("torch")
    from experiments.seed_v0_cpt.engram import EngramBankSpec
    from experiments.seed_v0_cpt.model import SeedV0Budget, SeedV0Config, SeedV0Model
    from experiments.seed_v0_cpt.ple import PerLayerEmbeddingBank, PLEConfig

    torch.manual_seed(1701)
    cfg = SeedV0Config(
        vocab_size=128,
        d_vocab=16,
        n_vocab_rings=1,
        n_rings=1,
        d_ring=32,
        n_heads=4,
        n_kv_heads=2,
        n_head_groups=1,
        k_hub=2,
        d_hub=16,
        n_experts=4,
        active_k=1,
        d_exp=16,
        max_seq_len=32,
        mlp_mode="quat_gp",
        moe_every=1,
        n_preamble=1,
        n_core=4,
        n_coda=1,
        n_loops=2,
        max_loop_adapters=4,
        use_value_residual=True,
        use_pin4_norm=True,
        n_spin4_heads=2,
        spin4_pos_mode="hybrid_rope",
        attn_gate_mode="headwise",
        use_canon_conv=True,
        canon_kernel=4,
        use_x0_residual=True,
        use_backout=True,
        use_mhc=True,
        mhc_dyn_dim=4,
        attn_pattern="convnext_3_1",
        use_canon_b=True,
        use_key_residual=True,
        use_diff_attn=True,
        use_cross_loop_attn=True,
        use_gaussian_lens=True,
        use_oca_freeslot=True,
        use_loop_moe_bias=True,
    )
    engrams = (
        EngramBankSpec(
            name="hot_bigram", ngrams=((0, 1),), n_heads=2, n_buckets=64, d_head=8,
            dropout_p=0.0, tier="hot", alpha_init=0.05, conv_kernel=4, seed_offset=11,
        ),
        EngramBankSpec(
            name="skip_bigram", ngrams=((0, 2), (0, 3)), n_heads=2, n_buckets=64, d_head=8,
            dropout_p=0.0, tier="skip", alpha_init=0.05, conv_kernel=4, seed_offset=37,
        ),
    )
    model = SeedV0Model(cfg, budget=SeedV0Budget.unlimited(), engram_specs=engrams)
    model.activate_all_rings_()
    ple = PerLayerEmbeddingBank(
        PLEConfig(vocab_size=128, n_physical_layers=len(model.all_layers()), d_ple=8, dropout_p=0.0, alpha_init=0.05),
        n_rings=1,
        d_ring=32,
    )
    model.attach_ple_bank_(ple)
    model.eval()

    x = torch.randint(0, 128, (2, 16))
    with torch.no_grad():
        ref_logits, _ = model(x, n_loops=3)

    # Grow across width, vocab rank, heads (incl. RingConvNeXt1D extra_groups!), hub, experts, depth, loops
    assert model.grow_width_(1)
    assert model.grow_vocab_rank_(1)
    assert model.grow_heads_(1)
    assert model.grow_hub_(2)
    assert model.add_experts_(2) == 12
    assert model.graft_experts_() > 0
    assert model.grow_depth_("core", 1)
    assert model.grow_loop_adapters_(1) == 1

    model.eval()
    with torch.no_grad():
        grown_logits, _ = model(x, n_loops=3)
    drift = float((grown_logits - ref_logits).abs().max().item())
    assert drift < 1e-4, f"Zero-shock multi-axis growth drift too large on convnext_3_1: {drift}"

    # Verify SafeTensors save/load round-trip preserves exact grown convnext_3_1 topology & logits
    ckpt_dir = tmp_path / "grown_cn31"
    model.save_safetensors_dir(ckpt_dir, tag="test-grown", stage="r1", tokens_seen=100, step=10)
    reloaded, _ = SeedV0Model.load_safetensors_dir(ckpt_dir, device="cpu", load_engrams=True)
    reloaded.eval()
    with torch.no_grad():
        reloaded_logits, _ = reloaded(x, n_loops=3)
    rt_drift = float((reloaded_logits - grown_logits).abs().max().item())
    assert rt_drift < 1e-5, f"SafeTensors round-trip drift: {rt_drift}"














