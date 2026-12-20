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
