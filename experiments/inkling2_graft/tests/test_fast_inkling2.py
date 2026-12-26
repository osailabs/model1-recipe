"""CPU-safe unit tests for `fast_inkling2.py` and `train_cpt_inkling2.py` invariants."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest


def test_wave2_shard_split_strictly_disjoint() -> None:
    pytest.importorskip("torch")
    from experiments.inkling2_graft.train_cpt_inkling2 import _split_train_and_holdout_shards

    files = [
        "data/slug_a/tier_s/shard_00000.parquet",
        "data/slug_a/tier_s/shard_00001.parquet",
        "data/slug_a/tier_s/shard_00002.parquet",
        "data/slug_a/tier_a/shard_00000.parquet",
        "data/slug_a/tier_a/shard_00001.parquet",
        "data/slug_b/tier_s/shard_00000.parquet",
        "provenance/manifest.json",
    ]
    train_sh, holdout_sh = _split_train_and_holdout_shards(files)
    assert set(train_sh).isdisjoint(set(holdout_sh))
    assert "data/slug_a/tier_s/shard_00002.parquet" in holdout_sh
    assert "data/slug_a/tier_a/shard_00001.parquet" in holdout_sh
    assert "data/slug_b/tier_s/shard_00000.parquet" in train_sh
    assert "provenance/manifest.json" not in train_sh and "provenance/manifest.json" not in holdout_sh


def test_short_conv_4tap_matches_conv1d_exact() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from experiments.inkling2_graft.fast_inkling2 import _fast_short_conv_4tap

    torch.manual_seed(0)
    x = torch.randn(2, 32, 16, dtype=torch.float32)
    w = torch.randn(16, 1, 4, dtype=torch.float32)

    ref_conv = F.conv1d(x.transpose(1, 2), w, padding=3, groups=16)[:, :, :32].transpose(1, 2)
    ref = (ref_conv + x) / math.sqrt(5.0)
    got = _fast_short_conv_4tap(x, w)
    assert torch.allclose(ref, got, atol=1e-5, rtol=1e-5)


def test_dyn_short_conv_4tap_matches_unfold_exact() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    import torch.nn.functional as F

    from experiments.inkling2_graft.fast_inkling2 import _fast_dyn_short_conv_4tap

    torch.manual_seed(1)
    bsz, seq_len, n_heads, head_dim = 2, 24, 4, 8
    h_dim = n_heads * head_dim
    x = torch.randn(bsz, seq_len, h_dim, dtype=torch.float32)
    dyn_in = torch.randn(bsz, seq_len, 12, dtype=torch.float32)
    static_w = torch.randn(4, h_dim, dtype=torch.float32)
    w_proj = nn.Linear(12, n_heads * 4, bias=False)

    dw = w_proj(dyn_in).view(bsz, seq_len, n_heads, 1, 4)
    weights = static_w.T.view(n_heads, head_dim, 4) + dw
    ctx = F.pad(x.transpose(1, 2), (3, 0))
    windows = ctx.unfold(-1, 4, 1).flip(-1).transpose(1, 2).reshape(bsz, seq_len, n_heads, head_dim, 4)
    ref = ((windows * weights).sum(-1).reshape(bsz, seq_len, h_dim) + x) / math.sqrt(9.0)

    got = _fast_dyn_short_conv_4tap(x, dyn_in, static_w, w_proj, n_heads)
    assert torch.allclose(ref, got, atol=1e-5, rtol=1e-5)


def test_block_attn_res_matches_eager_exact() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from experiments.inkling2_graft.fast_inkling2 import (
        _fast_block_attn_res,
        _unweighted_rmsnorm_f32,
    )

    torch.manual_seed(2)
    bsz, seq_len, n_blk, d_model = 2, 16, 3, 32
    blocks = torch.randn(bsz, seq_len, n_blk, d_model, dtype=torch.float32)
    partial = torch.randn(bsz, seq_len, d_model, dtype=torch.float32)
    query = torch.randn(3, d_model, dtype=torch.float32)

    stacked = _unweighted_rmsnorm_f32(torch.cat([blocks, partial.unsqueeze(-2)], dim=-2))
    q_exp = query.expand(bsz, seq_len, -1, -1)
    scores = torch.matmul(q_exp, stacked.transpose(-2, -1)) * (d_model**-0.5)
    ref = torch.matmul(F.softmax(scores, dim=-1), stacked).unbind(-2)

    normed_blocks = _unweighted_rmsnorm_f32(blocks)
    got = _fast_block_attn_res(normed_blocks, partial, query)
    assert len(got) == len(ref) == 3
    for r, g in zip(ref, got, strict=True):
        assert torch.allclose(r, g, atol=1e-5, rtol=1e-5)


def test_fused_sr_adamw_cpu_fallback_and_flops() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    from experiments.inkling2_graft.fast_inkling2 import (
        FusedStochasticBF16FactoredAdamW,
        compute_inkling2_exact_flops_per_token,
    )

    p = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    p.grad = torch.randn_like(p) * 0.01
    opt = FusedStochasticBF16FactoredAdamW([{"params": [p], "lr": 1e-3}], weight_decay=0.01)
    p0 = p.detach().float().clone()
    opt.step()
    assert torch.isfinite(p).all()
    assert not torch.equal(p.float(), p0)

    cfg = SimpleNamespace(
        hidden_size=2304,
        num_hidden_layers=24,
        loop_layer_index_start=6,
        loop_layer_index_end=18,
        loop_num_passes=3,
        num_attention_heads=24,
        num_key_value_heads=8,
        head_dim=128,
        num_experts_per_tok=8,
        moe_intermediate_size=384,
        unpadded_vocab_size=200058,
        loop_gate_rank=64,
    )
    gcfg = SimpleNamespace(enable_shared_hub=True, d_hub=384)
    fpt = compute_inkling2_exact_flops_per_token(cfg, gcfg, 1024)
    assert fpt == pytest.approx(18.37e9, rel=0.05)


def test_normuon_partition_update_and_cpu_swa() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    from experiments.inkling2_graft.fast_inkling2 import (
        CpuSwaAverager,
        FusedPolarExpressNorMuonSR,
        is_inkling2_muon_param,
    )

    class TinyToy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Parameter(torch.randn(128, 64, dtype=torch.bfloat16))
            self.q_proj = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
            self.gate_up_proj = nn.Parameter(torch.randn(4, 128, 64, dtype=torch.bfloat16))
            self.norm_w = nn.Parameter(torch.ones(64, dtype=torch.float32))

    m = TinyToy()
    assert not is_inkling2_muon_param("embed_tokens", m.embed_tokens)
    assert is_inkling2_muon_param("layers.0.self_attn.q_proj.weight", m.q_proj.weight)
    assert is_inkling2_muon_param("layers.0.mlp.experts.gate_up_proj", m.gate_up_proj)
    assert not is_inkling2_muon_param("layers.0.input_layernorm.weight", m.norm_w)

    opt = FusedPolarExpressNorMuonSR(m, lr_base=1e-3, lr_graft=1e-3, cautious_wd=True)
    assert opt.n_muon_params == m.q_proj.weight.numel() + m.gate_up_proj.numel()
    assert opt.n_adam_params == m.embed_tokens.numel() + m.norm_w.numel()

    swa = CpuSwaAverager(m)
    w_hist = []
    for _ in range(3):
        for p in m.parameters():
            p.grad = torch.randn_like(p) * 0.05
        opt.step()
        assert all(torch.isfinite(p).all() for p in m.parameters())
        w_hist.append(m.q_proj.weight.detach().float().clone())
        swa.update(m)

    expected_avg = sum(w_hist) / 3.0
    last_raw = m.q_proj.weight.detach().clone()
    swa.swap_in(m)
    assert torch.allclose(m.q_proj.weight.float(), expected_avg, atol=2e-2, rtol=2e-2)
    swa.restore(m)
    assert torch.equal(m.q_proj.weight, last_raw)


def test_engram_ple_zero_shock_and_grad_flow() -> None:
    torch = pytest.importorskip("torch")

    from experiments.inkling2_graft.fast_inkling2 import is_inkling2_muon_param
    from experiments.inkling2_graft.modeling_osai_inkling2_graft import (
        PerLayerEngramPLE,
        SharedMultiOrderEngramBank,
    )

    torch.manual_seed(7)
    bank = SharedMultiOrderEngramBank(uni_buckets=256, ngram_buckets=512, d_head=16).to(torch.bfloat16)
    layer = PerLayerEngramPLE(d_model=64, d_bank=64, d_ple=16).to(torch.bfloat16)
    pass_bias = torch.zeros(16, dtype=torch.float32, requires_grad=True)

    # Verify Muon partition: sparse lookup tables -> AdamW, dense bottleneck projections -> NorMuon (for d>=64)
    assert not is_inkling2_muon_param("ep_bank.tab_bi.weight", torch.zeros(512, 64, dtype=torch.bfloat16, requires_grad=True))
    assert is_inkling2_muon_param("ep_layers.0.up_proj.weight", torch.zeros(2304, 64, dtype=torch.bfloat16, requires_grad=True))

    ids = torch.randint(0, 200, (2, 16), dtype=torch.long)
    h = torch.randn(2, 16, 64, dtype=torch.bfloat16)
    e_bank = bank(ids)
    assert e_bank.shape == (2, 16, 64)

    # Step 0: EXACT zero shock!
    out0 = layer(h, e_bank, pass_bias)
    assert torch.all(out0 == 0)

    # Step 1: up_proj gets immediate non-zero gradient!
    out0.pow(2).sum()  # zero; use linear probe to simulate upstream dL/dh
    (out0 * torch.randn_like(out0)).sum().backward()
    assert layer.up_proj.weight.grad is not None and layer.up_proj.weight.grad.abs().sum().item() > 0.0

    # Step 2: once up_proj moves off zero, gate_proj, read_proj, pass_bias, AND shared 4-order bank all get grad!
    with torch.no_grad():
        layer.up_proj.weight.add_(layer.up_proj.weight.grad, alpha=-0.1)
    bank.zero_grad()
    layer.zero_grad()
    pass_bias.grad = None
    e_bank2 = bank(ids)
    out2 = layer(h, e_bank2, pass_bias)
    (out2 * torch.randn_like(out2)).sum().backward()
    assert layer.gate_proj.weight.grad is not None and layer.gate_proj.weight.grad.abs().sum().item() > 0.0
    assert layer.read_proj.weight.grad is not None and layer.read_proj.weight.grad.abs().sum().item() > 0.0
    assert pass_bias.grad is not None and pass_bias.grad.abs().sum().item() > 0.0
    for tab in (bank.tab_uni, bank.tab_bi, bank.tab_tri, bank.tab_skip):
        assert tab.weight.grad is not None and tab.weight.grad.abs().sum().item() > 0.0


def test_within_shard_goldilocks_and_band_limited_iclm() -> None:
    pytest.importorskip("torch")
    import random

    from experiments.inkling2_graft.train_cpt_inkling2 import (
        pack_band_limited_iclm,
        select_within_shard_goldilocks,
    )

    # 1. Within-shard Goldilocks selection removes boilerplate/trivia & elevates high-utility docs
    n = 100
    texts = [f"Document number {i}: " + ("scientific theorem and proof details " * 8) for i in range(n)]
    dv = [float(i) / 50.0 for i in range(n)]
    ic = [float(i) / 80.0 for i in range(n)]
    edu = [3.0 + float(i) / 100.0 for i in range(n)]
    triv = [0.35 if i >= 95 else 0.01 for i in range(n)]  # top-5 are trivia -> must be excluded!
    boil = [0.12 if 90 <= i < 95 else 0.0 for i in range(n)]  # 90..94 are boilerplate -> must be excluded!

    sel = select_within_shard_goldilocks(
        texts=texts,
        data_value=dv,
        ic_drop=ic,
        edu_score=edu,
        p_trivia=triv,
        boil_patch_frac=boil,
        top_frac=0.40,
        max_boil=0.05,
        max_trivia=0.25,
        rng=random.Random(123),
    )
    assert len(sel) == 36  # 40% of 90 clean docs
    assert all(i < 90 for i in sel)
    assert min(sel) >= 54  # strictly top 36 of 0..89

    # 2. Band-limited ICLM chains topically related docs (0.05 <= cos <= 0.65) and rejects near-dups (> 0.65)
    eos = 199999
    # 5 distinct topics x 4 docs each + 1 exact near-duplicate of topic-0 doc-0 -> df_topic = 4..5 <= 0.25 * 21
    # Each doc also gets 10 background tokens (shared with cross-topic pairs so df=2) -> sig_len=16,
    # making same-topic cos = 6/16 = 0.375 (inside [0.05, 0.65]) while duplicate cos = 16/16 = 1.0 (rejected!).
    docs: list[list[int]] = []
    for t in range(5):
        topic_shared = list(range(1000 + t * 50, 1000 + t * 50 + 6))
        for k in range(4):
            bg_a = list(range(8000 + ((t * 4 + k) % 10) * 10, 8000 + ((t * 4 + k) % 10) * 10 + 10))
            docs.append(topic_shared + bg_a + [300 + t * 10 + k] * 24 + [eos])
    # Exact near-duplicate of docs[0] (must be skipped by max_cos=0.65)
    docs.append(list(docs[0]))

    arr, stats = pack_band_limited_iclm(
        docs,
        seq_len=64,
        eos_id=eos,
        iclm_frac=1.0,
        min_cos=0.05,
        max_cos=0.65,
        sig_tokens=24,
        seed=42,
    )
    assert arr.ndim == 2 and arr.shape[1] == 64 and arr.shape[0] >= 10
    assert stats["iclm_chain_hit_rate"] > 0.5
    assert 0.05 <= stats["iclm_mean_cos"] <= 0.65
    assert stats["iclm_neardup_skipped"] >= 1.0


def test_progressive_loop_schedule_and_flop_discount() -> None:
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from experiments.inkling2_graft.fast_inkling2 import compute_inkling2_exact_flops_per_token
    from experiments.inkling2_graft.modeling_osai_inkling2_graft import OSAIGraftConfig
    from experiments.inkling2_graft.train_cpt_inkling2 import get_step_loop_passes

    sched = [
        get_step_loop_passes(s, 305, full_passes=3, loop_schedule="progressive", r2_frac=0.70, r3_anchor_every=8)
        for s in range(1, 306)
    ]
    assert sched[0] == 3  # step 1 warms full R=3 & peak VRAM
    assert sched[7] == 3  # step 8 anchor
    assert sched[1] == 2 and sched[6] == 2
    assert all(r == 3 for r in sched[214:])  # final 30% continuous R=3 cooldown
    n_r2 = sum(1 for r in sched if r == 2)
    n_r3 = sum(1 for r in sched if r == 3)
    assert n_r2 == 187 and n_r3 == 118

    cfg = SimpleNamespace(
        hidden_size=2304,
        num_hidden_layers=24,
        loop_layer_index_start=6,
        loop_layer_index_end=18,
        loop_num_passes=3,
        num_attention_heads=18,
        num_key_value_heads=8,
        head_dim=128,
        num_experts_per_tok=8,
        moe_intermediate_size=384,
        unpadded_vocab_size=200000,
        loop_gate_rank=64,
    )
    gcfg = OSAIGraftConfig()
    f2 = compute_inkling2_exact_flops_per_token(cfg, gcfg, 1024, n_passes_override=2)
    f3 = compute_inkling2_exact_flops_per_token(cfg, gcfg, 1024, n_passes_override=3)
    assert 0.77 < (f2 / f3) < 0.80  # ~0.783x (-21.7% FLOPs/tok on R=2 steps)
    sav = 1.0 - (n_r2 * f2 + n_r3 * f3) / (305 * f3)
    assert 0.13 < sav < 0.14  # ~13.3% total FLOP savings!


def test_engram_kv_tala_zero_shock_grad_flow_and_savings() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    from experiments.inkling2_graft.fast_inkling2 import (
        FusedPolarExpressNorMuonSR,
        compute_inkling2_exact_flops_per_token,
        compute_inkling2_kv_bytes_per_token,
        is_inkling2_muon_param,
    )
    from experiments.inkling2_graft.modeling_osai_inkling2_graft import (
        OSAIGraftConfig,
        Pass2KVStageResidual,
        PerLayerEngramKVProj,
        SharedMultiOrderEngramBank,
    )

    torch.manual_seed(11)
    bank = SharedMultiOrderEngramBank(uni_buckets=256, ngram_buckets=512, d_head=16).to(torch.bfloat16)
    proj = PerLayerEngramKVProj(d_bank=64, d_kv=128).to(torch.bfloat16)
    stage = Pass2KVStageResidual(d_model=128, d_kv=128, rank=64).to(torch.bfloat16)
    scale_k = nn.Parameter(torch.zeros((3, 4, 4), dtype=torch.float32))
    scale_v = nn.Parameter(torch.zeros((3, 4, 4), dtype=torch.float32))

    # 1. Verify NorMuon/AdamW routing + custom lower sparse-bank LR!
    assert not is_inkling2_muon_param("ekv_bank.tab_bi.weight", torch.zeros(512, 64, dtype=torch.bfloat16, requires_grad=True))
    assert is_inkling2_muon_param("ekv_projs.0.k_proj.weight", torch.zeros(1024, 256, dtype=torch.bfloat16, requires_grad=True))
    assert is_inkling2_muon_param("ekv_p2_stage.0.k_down.weight", torch.zeros(64, 2304, dtype=torch.bfloat16, requires_grad=True))
    assert is_inkling2_muon_param("ekv_p2_stage.0.k_up.weight", torch.zeros(1024, 64, dtype=torch.bfloat16, requires_grad=True))

    class TinyEKVWrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base_w = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
            self.ekv_bank = bank
            self.ekv_projs = nn.ModuleList([proj])
            self.ekv_p2_stage = nn.ModuleList([stage])
            self.ekv_pass_scale_k = scale_k

        def base_parameters(self) -> list[nn.Parameter]:
            return [self.base_w]

    wrap = TinyEKVWrapper()
    opt = FusedPolarExpressNorMuonSR(wrap, lr_base=1e-4, lr_graft=1e-3, lr_sparse_bank=3e-4, cautious_wd=True)
    sparse_pgs = [pg for pg in opt.param_groups if pg.get("is_sparse_bank")]
    assert len(sparse_pgs) == 1
    assert sparse_pgs[0]["lr"] == pytest.approx(3e-4)
    assert sparse_pgs[0]["lr_mult"] == pytest.approx(3.0)
    assert sum(p.numel() for p in sparse_pgs[0]["params"]) == sum(p.numel() for p in bank.parameters())

    # 2. Verify Step-0 EXACT zero output on PerLayerEngramKVProj and Pass2KVStageResidual
    ids = torch.randint(0, 200, (2, 12), dtype=torch.long)
    q_in = torch.randn(2, 12, 128, dtype=torch.bfloat16)
    eb = bank(ids)
    ek0, ev0 = proj(eb)
    dk0, dv0 = stage.forward_k(q_in), stage.forward_v(q_in)
    assert torch.all(ek0 == 0) and torch.all(ev0 == 0)
    assert torch.all(dk0 == 0) and torch.all(dv0 == 0)

    # 3. Verify Step-1 immediate non-zero grads on proj and stage *_up, and Step-2 full grads into bank + scales + *_down
    k_tot0 = ek0.view(2, 12, 4, 32) * (1.0 + scale_k[2, 0]).to(torch.bfloat16).view(1, 1, 4, 1) + dk0.view(2, 12, 4, 32)
    v_tot0 = ev0.view(2, 12, 4, 32) * (1.0 + scale_v[2, 0]).to(torch.bfloat16).view(1, 1, 4, 1) + dv0.view(2, 12, 4, 32)
    ((k_tot0 * torch.randn_like(k_tot0)).sum() + (v_tot0 * torch.randn_like(v_tot0)).sum()).backward()
    assert proj.k_proj.weight.grad is not None and proj.k_proj.weight.grad.abs().sum().item() > 0.0
    assert proj.v_proj.weight.grad is not None and proj.v_proj.weight.grad.abs().sum().item() > 0.0
    assert stage.k_up.weight.grad is not None and stage.k_up.weight.grad.abs().sum().item() > 0.0
    assert stage.v_up.weight.grad is not None and stage.v_up.weight.grad.abs().sum().item() > 0.0

    with torch.no_grad():
        proj.k_proj.weight.add_(proj.k_proj.weight.grad, alpha=-0.1)
        proj.v_proj.weight.add_(proj.v_proj.weight.grad, alpha=-0.1)
        stage.k_up.weight.add_(stage.k_up.weight.grad, alpha=-0.1)
        stage.v_up.weight.add_(stage.v_up.weight.grad, alpha=-0.1)
    for mod in (bank, proj, stage):
        mod.zero_grad()
    scale_k.grad = None
    scale_v.grad = None

    eb2 = bank(ids)
    ek2, ev2 = proj(eb2)
    dk2, dv2 = stage.forward_k(q_in), stage.forward_v(q_in)
    k_tot2 = ek2.view(2, 12, 4, 32) * (1.0 + scale_k[2, 0]).to(torch.bfloat16).view(1, 1, 4, 1) + dk2.view(2, 12, 4, 32)
    v_tot2 = ev2.view(2, 12, 4, 32) * (1.0 + scale_v[2, 0]).to(torch.bfloat16).view(1, 1, 4, 1) + dv2.view(2, 12, 4, 32)
    ((k_tot2 * torch.randn_like(k_tot2)).sum() + (v_tot2 * torch.randn_like(v_tot2)).sum()).backward()
    assert stage.k_down.weight.grad is not None and stage.k_down.weight.grad.abs().sum().item() > 0.0
    assert stage.v_down.weight.grad is not None and stage.v_down.weight.grad.abs().sum().item() > 0.0
    assert scale_k.grad is not None and scale_k.grad[2, 0].abs().sum().item() > 0.0
    assert scale_v.grad is not None and scale_v.grad[2, 0].abs().sum().item() > 0.0
    for tab in (bank.tab_uni, bank.tab_bi, bank.tab_tri, bank.tab_skip):
        assert tab.weight.grad is not None and tab.weight.grad.abs().sum().item() > 0.0

    # 4. Verify exact net FLOP reduction (~-1.72%) & KV-cache compression (~-23.2% total / -29.2% full-attn)
    cfg = SimpleNamespace(
        hidden_size=2304,
        num_hidden_layers=24,
        loop_layer_index_start=6,
        loop_layer_index_end=18,
        loop_num_passes=3,
        num_attention_heads=24,
        num_key_value_heads=8,
        head_dim=128,
        num_experts_per_tok=8,
        moe_intermediate_size=384,
        unpadded_vocab_size=200058,
        loop_gate_rank=64,
        layer_types=["hybrid_sliding" if i not in (11, 17) else "full" for i in range(24)],
    )
    g_base = OSAIGraftConfig()
    g_ekv = OSAIGraftConfig(enable_engram_kv=True, engram_kv_stage_rank=64, engram_kv_share_pass2=True)
    f_base = compute_inkling2_exact_flops_per_token(cfg, g_base, 1024)
    f_ekv = compute_inkling2_exact_flops_per_token(cfg, g_ekv, 1024)
    assert f_ekv < f_base
    flop_red = (1.0 - f_ekv / f_base) * 100.0
    assert 1.5 < flop_red < 2.0  # exact ~1.715% net fewer FLOPs/tok!
    kv = compute_inkling2_kv_bytes_per_token(cfg, g_ekv)
    assert kv["baseline_kv_bytes_per_tok"] == 192.0 * 1024.0
    assert 23.0 < kv["kv_savings_pct"] < 23.6
    assert 30.5 < kv["core_kv_savings_pct"] < 31.5
    assert 29.0 < kv["full_attn_kv_savings_pct"] < 31.5


def test_fused_normuon_triton_matches_fp32_ref() -> None:
    """Verify fused zero-alloc Triton NorMuon row-EMA + RMS-match + CautiousWD matches FP32 reference."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    from experiments.inkling2_graft.fast_inkling2 import (
        HAS_TRITON,
        FusedPolarExpressNorMuonSR,
    )

    if not (HAS_TRITON and torch.cuda.is_available()):
        pytest.skip("CUDA + Triton required for fused NorMuon parity test")

    dev = torch.device("cuda")
    torch.manual_seed(99)

    class ToyMuonNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(128, 256, bias=False, device=dev, dtype=torch.bfloat16)
            self.gate_up_proj = nn.Parameter(torch.randn(4, 256, 128, device=dev, dtype=torch.bfloat16) * 0.05)

    m_gpu = ToyMuonNet()
    m_cpu = ToyMuonNet().to("cpu")
    m_cpu.load_state_dict({k: v.cpu() for k, v in m_gpu.state_dict().items()})
    opt_gpu = FusedPolarExpressNorMuonSR(m_gpu, lr_base=1e-2, lr_graft=1e-2, weight_decay=0.05, cautious_wd=True)
    opt_cpu = FusedPolarExpressNorMuonSR(m_cpu, lr_base=1e-2, lr_graft=1e-2, weight_decay=0.05, cautious_wd=True)

    cold_w0 = m_gpu.gate_up_proj[2].detach().clone()
    for _ in range(3):
        g_proj = torch.randn_like(m_gpu.proj.weight) * 0.1
        g_moe = torch.randn_like(m_gpu.gate_up_proj) * 0.1
        g_moe[2].zero_()
        m_gpu.proj.weight.grad = g_proj
        m_gpu.gate_up_proj.grad = g_moe
        m_cpu.proj.weight.grad = g_proj.cpu()
        m_cpu.gate_up_proj.grad = g_moe.cpu()
        opt_gpu.step()
        opt_cpu.step()

    # Cold expert stayed bit-exact untouched!
    assert torch.equal(m_gpu.gate_up_proj[2], cold_w0)
    cos_proj = float(
        torch.nn.functional.cosine_similarity(
            m_gpu.proj.weight.float().cpu().flatten(), m_cpu.proj.weight.float().flatten(), dim=0
        ).item()
    )
    cos_moe = float(
        torch.nn.functional.cosine_similarity(
            m_gpu.gate_up_proj.float().cpu().flatten(), m_cpu.gate_up_proj.float().flatten(), dim=0
        ).item()
    )
    assert cos_proj > 0.999, f"NorMuon GPU vs CPU proj cos={cos_proj:.6f}"
    assert cos_moe > 0.999, f"NorMuon GPU vs CPU moe cos={cos_moe:.6f}"



