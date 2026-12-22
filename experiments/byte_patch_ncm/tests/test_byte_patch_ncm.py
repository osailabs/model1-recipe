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
        n_local_heads=2,
        n_enc_layers=2,
        n_dec_layers=2,
        local_window=16,
        d_model=64,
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
