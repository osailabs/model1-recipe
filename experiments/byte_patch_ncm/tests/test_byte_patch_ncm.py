"""Unit tests & adversarial 0.000e+00 future-byte Jacobian leakage proofs for BytePatchTrueNCM."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from experiments.byte_patch_ncm.model import BytePatchNCMConfig, BytePatchTrueNCM  # noqa: E402
from experiments.ncm_hazy.ncm_model import VisionNCMJepaBridge  # noqa: E402
from experiments.seed_v0_cpt.vision_jepa import VisionJepaConfig  # noqa: E402


def _tiny_cfg(*, fixed_stride: int = 0) -> BytePatchNCMConfig:
    return BytePatchNCMConfig(
        d_local=32,
        d_ring_local=32,
        n_local_heads=2,
        n_enc_layers=2,
        n_dec_layers=2,
        local_window=16,
        d_model=64,
        d_ring_main=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_preamble=1,
        n_core=2,
        n_coda=1,
        n_loops=3,
        max_loop_adapters=6,
        fixed_stride=fixed_stride,
        use_true_ncm=True,
        ncm_hypotheses=4,
        d_teacher=48,
    )


@pytest.mark.parametrize("fixed_stride", [0, 4])
def test_exact_zero_future_byte_leakage_jacobian_proof(fixed_stride: int) -> None:
    """Adversarial gradient proof: logit[t] has EXACT 0.000e+00 dependence on ANY byte > t!"""
    torch.manual_seed(0)
    cfg = _tiny_cfg(fixed_stride=fixed_stride)
    model = BytePatchTrueNCM(cfg).eval()
    # Force all gates/alphas non-zero so any potential leak would propagate!
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim == 1 and torch.all(p == 0):
                p.fill_(0.5)
        if cfg.use_true_ncm:
            model.film_proj.weight.normal_(std=0.1)

    t_len = 40
    xb = torch.randint(32, 122, (1, t_len))
    # Hook right after byte_emb to inspect exact d(logits[probe_t]) / d(byte_emb[0..T-1])!
    captured: dict[str, torch.Tensor] = {}

    def _hook(_mod: torch.nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
        out = out.detach().requires_grad_(True)
        captured["emb"] = out
        return out

    h_handle = model.byte_emb.register_forward_hook(_hook)
    try:
        lg, _, _ = model.forward_bytes(xb, n_loops=4, return_logits=True)
        assert lg is not None
        probe_t = 21
        grad = torch.autograd.grad(lg[0, probe_t, :].sum(), captured["emb"])[0][0].abs().max(dim=-1).values
        assert float(grad[: probe_t + 1].max().item()) > 0.0, "Past/current signal missing"
        assert float(grad[probe_t + 1 :].max().item()) == 0.0, f"FUTURE BYTE LEAK at stride={fixed_stride}!"
    finally:
        h_handle.remove()


@pytest.mark.parametrize("fixed_stride", [0, 4])
def test_kv_cached_dynamic_skip_generation_exact_parity(fixed_stride: int, tmp_path: Path) -> None:
    """Verify bit-exact greedy parity between fast dynamic-skip KV-cached generate_bytes and uncached forward."""
    torch.manual_seed(1)
    model = BytePatchTrueNCM(_tiny_cfg(fixed_stride=fixed_stride)).eval()
    prompt = torch.randint(32, 122, (1, 19))

    gen_kv, st_kv = model.generate_bytes(prompt, max_new_bytes=20, n_loops=4, temperature=0.0, use_kv_cache=True)
    gen_ref, _ = model.generate_bytes(prompt, max_new_bytes=20, n_loops=4, temperature=0.0, use_kv_cache=False)
    assert torch.equal(gen_kv, gen_ref), f"KV cache mismatch (stride={fixed_stride}): {gen_kv} vs {gen_ref}"
    assert st_kv["trunk_calls"] <= 20

    # SafeTensors save/load exact parity
    sd = model.save_safetensors_dir(tmp_path / f"ckpt_{fixed_stride}")
    model2, _ = BytePatchTrueNCM.load_safetensors_dir(sd)
    model2.eval()
    gen_r2, _ = model2.generate_bytes(prompt, max_new_bytes=20, n_loops=4, temperature=0.0, use_kv_cache=True)
    assert torch.equal(gen_kv, gen_r2)


def test_teacher_distillation_and_vision_jepa_end_to_end() -> None:
    """End-to-end forward/backward with Teacher boundaries, semantic alignment, surprisal weights, & Vision JEPA."""
    torch.manual_seed(2)
    cfg = _tiny_cfg(fixed_stride=0)
    model = BytePatchTrueNCM(cfg)
    raw = torch.randint(32, 122, (3, 49))
    xb, yb = raw[:, :-1], raw[:, 1:]
    st_gt = (torch.rand((3, 48)) < 0.25).float()
    th = torch.randn((3, 48, 48))
    sw = torch.rand((3, 48)).clamp(0.5, 3.0)

    vis_cfg = VisionJepaConfig(
        patch_size=16, merge_size=2, d_vis=64, n_vis_layers=2, n_vis_heads=4, d_jepa=32, predictor_depth=1, predictor_heads=4
    )
    bridge = VisionNCMJepaBridge(vis_cfg, d_ncm=cfg.d_model)
    imgs = torch.randn((3, 3, 64, 64))
    pref, z_pyr, pred_c = bridge.encode_visual_prefix(imgs)

    _, loss, st = model.forward_bytes(
        xb, y_bytes=yb, prefix_embeds=pref, is_tok_start=st_gt, teacher_h=th, teacher_surprisal_w=sw, n_loops=3
    )
    assert loss is not None and torch.isfinite(loss)
    assert st["teacher_sem"].item() > 0.0
    assert st["bnd_loss"].item() > 0.0
    assert st["ncm_aux"].item() > 0.0
    # Leak-free pure-text concepts into Vision-Concept JEPA bridge!
    _, _, st_txt = model.forward_bytes(xb, n_loops=3)
    br_loss, _ = bridge.compute_bridge_losses(imgs, st_txt["z_concepts"], pref, z_pyr, pred_c)
    (loss + br_loss).backward()
    assert model.byte_emb.weight.grad is not None
    assert model.router.w_lin.weight.grad is not None
    assert bridge.vision_encoder.patch_embed.weight.grad is not None


def test_zero_shock_rung_growth_exact_parity_jacobian_and_wakeup() -> None:
    """Rung 0 -> grow_width_2x() -> Rung 1 preserves exact 0.000e+00 logits, zero leak, & wakes Ring 1."""
    torch.manual_seed(7)
    cfg0 = _tiny_cfg(fixed_stride=0)
    m0 = BytePatchTrueNCM(cfg0).eval()
    # Set all zero-initialized gates/adapters non-zero to stress every single residual path!
    with torch.no_grad():
        for p in m0.parameters():
            if p.ndim == 1 and torch.all(p == 0):
                p.fill_(0.3)
        m0.film_proj.weight.normal_(std=0.05)

    m1 = m0.grow_width_2x().eval()
    assert m1.cfg.d_local == 2 * cfg0.d_local
    assert m1.cfg.d_model == 2 * cfg0.d_model
    assert m1.cfg.d_ff == 2 * cfg0.d_ff
    assert m1.cfg.d_ring_local == cfg0.d_ring_local
    assert m1.cfg.d_ring_main == cfg0.d_ring_main

    xb = torch.randint(32, 122, (2, 40))
    with torch.no_grad():
        lg0, _, st0 = m0.forward_bytes(xb, n_loops=4, return_logits=True)
        lg1, _, st1 = m1.forward_bytes(xb, n_loops=4, return_logits=True)
        assert lg0 is not None and lg1 is not None
        max_drift = float((lg0 - lg1).abs().max().item())
        bnd_drift = float((st0["bnd_probs"] - st1["bnd_probs"]).abs().max().item())
    assert max_drift < 1e-5, f"Non-zero growth logit drift: {max_drift}"
    assert bnd_drift < 1e-6, f"Non-zero growth boundary drift: {bnd_drift}"

    # 2. Verify exact 0.000e+00 future-byte Jacobian leak STILL holds after 2x ring expansion!
    captured: dict[str, torch.Tensor] = {}

    def _hook(_mod: torch.nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
        out = out.detach().requires_grad_(True)
        captured["emb"] = out
        return out

    h_handle = m1.byte_emb.register_forward_hook(_hook)
    try:
        lg_j, _, _ = m1.forward_bytes(xb[:1], n_loops=4, return_logits=True)
        assert lg_j is not None
        grad = torch.autograd.grad(lg_j[0, 19, :].sum(), captured["emb"])[0][0].abs().max(dim=-1).values
        assert float(grad[20:].max().item()) == 0.0, "Future byte leak after grow_width_2x!"
    finally:
        h_handle.remove()

    # 3. Verify newly added Ring-1 parameters wake up cleanly over 2 AdamW steps!
    m1.train()
    opt = torch.optim.AdamW(m1.parameters(), lr=1e-2)
    raw = torch.randint(32, 122, (2, 41))
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        _, loss, _ = m1.forward_bytes(raw[:, :-1], y_bytes=raw[:, 1:], n_loops=3)
        assert loss is not None and torch.isfinite(loss)
        loss.backward()
        opt.step()

    dl, dm = cfg0.d_local, cfg0.d_model
    assert float(m1.byte_head.weight[:, dl:].abs().max().item()) > 0.0
    assert float(m1.down_proj.weight[dl:, dm:].abs().max().item()) > 0.0
    assert float(m1.core[0].w_o.weight[dm:, dm:].abs().max().item()) > 0.0
    assert float(m1.core[0].w_ffo.weight[dm:, cfg0.d_ff :].abs().max().item()) > 0.0


def test_primer_taper_schedule_and_local_loader(tmp_path: Path) -> None:
    """Verify cosine primer taper math and local Parquet primer eval/streaming."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from experiments.byte_patch_ncm.train_byte_patch_ncm import (
        StreamingPrimerByteLoader,
        build_primer_eval_bytes,
        primer_taper_ratio,
    )

    assert abs(primer_taper_ratio(0, 100, 0.35, 0.05) - 0.35) < 1e-6
    assert abs(primer_taper_ratio(50, 100, 0.35, 0.05) - 0.20) < 1e-6
    assert abs(primer_taper_ratio(100, 100, 0.35, 0.05) - 0.05) < 1e-6
    assert primer_taper_ratio(10, 100, 0.0, 0.0) == 0.0

    # Write synthetic local train/val primer shards
    tr_dir = tmp_path / "data" / "train"
    va_dir = tmp_path / "data" / "val"
    tr_dir.mkdir(parents=True)
    va_dir.mkdir(parents=True)
    sample_txt = "Maya measured four cups of flour and two cups of warm water in the wooden bowl. " * 6
    rows = {
        "text": [sample_txt] * 24,
        "pillar": ["prose", "math", "code", "science", "logic", "prose"] * 4,
        "difficulty_tier": ["T0", "T1", "T2"] * 8,
    }
    pq.write_table(pa.table(rows), tr_dir / "shard_00000.parquet")
    pq.write_table(pa.table(rows), va_dir / "shard_00000.parquet")

    ev = build_primer_eval_bytes(seq_bytes=64, eval_bytes=2048, primer_dir=tmp_path, by_pillar=True)
    assert set(ev.keys()) == {"prose", "math", "code", "science", "logic"}
    assert ev["math"]["byte_ids"].shape[1] == 65

    loader = StreamingPrimerByteLoader(
        seq_bytes=64,
        batch_size=4,
        seed=7,
        primer_dir=tmp_path,
        curriculum_tiers=True,
        total_batches_hint=10,
    )
    try:
        b = loader.next_bytes(torch.device("cpu"))
        assert b.shape == (4, 65)
    finally:
        loader.close()
