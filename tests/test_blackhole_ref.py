"""Unit tests for the pure-NumPy OSAI-Kernel-1 Blackhole reference (`ref_numpy.py`).

Uses a tiny synthetic BF16/F32 safetensors checkpoint written with pure Python
`struct` + `json` (zero `torch` or `ttnn` dependencies) exercising EVERY feature:
- SWA + Full causal layers (with log-scaling tau(pos) on Full layers)
- Static + Dynamic 4-tap short convolutions
- 3-pass looped core with MessageAttentionResidual & MessageGates
- BlockAttentionResidual with block boundary pushes
- FastRPB + Dynamic Sink gate + Gated Attention Output
- Interleaved SITU MoE + LoopMoEPassBias + Contiguous SharedSwiGLUHub
- Multi-Scale Engrams + PLE + X0 anchor + Backout subtraction
- UnifiedCopyPointerHead half-shifted key fusion + scatter-add sampling
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from experiments.osai_kernel1.blackhole.ref_numpy import (
    MmapSafetensors,
    OSAIKernel1Loader,
    OSAIKernel1NumpyRef,
    bf16_to_f32,
)


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even FP32 -> BF16 bit pattern stored as uint16."""
    u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
    # Round-to-nearest-even bias
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)


def _write_safetensors(path: Path, tensors: dict[str, tuple[np.ndarray, str]]) -> None:
    """Write a valid `.safetensors` file using pure Python struct/json + NumPy."""
    header: dict[str, Any] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, (arr, st_dtype) in tensors.items():
        if st_dtype == "BF16":
            raw = _f32_to_bf16_u16(arr).tobytes()
        elif st_dtype == "F32":
            raw = np.asarray(arr, dtype=np.float32).tobytes()
        else:
            raise ValueError(f"Unsupported synthetic dtype: {st_dtype}")
        header[name] = {
            "dtype": st_dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad

    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for blob in blobs:
            fh.write(blob)


def _pcc(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    af = af - af.mean()
    bf = bf - bf.mean()
    denom = math.sqrt(float(np.dot(af, af) * np.dot(bf, bf)))
    if denom == 0.0:
        return 1.0 if np.allclose(a, b) else 0.0
    return float(np.dot(af, bf) / denom)


def _build_synthetic_checkpoint(
    root: Path,
    *,
    seed: int = 42,
    enable_copy_pointer: bool = True,
) -> tuple[Path, dict[str, Any]]:
    rng = np.random.default_rng(seed)

    def r(shape: tuple[int, ...], scale: float = 0.08) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def ones(shape: tuple[int, ...]) -> np.ndarray:
        return np.ones(shape, dtype=np.float32)

    d_model = 32
    n_layers = 4
    core_start = 1
    core_end = 3
    num_passes = 3
    n_core = core_end - core_start
    n_blk = 1  # layers 0, 1, 2, 3 are all block boundaries -> tests num_pre_blocks + 1 slicing!
    n_heads = 4
    n_kv = 2
    head_dim = 8
    d_q = n_heads * head_dim
    d_kv = n_kv * head_dim
    d_rel = 4
    rel_extent = 16
    conv_k = 4
    n_experts = 4
    top_k = 2
    moe_inter = 12
    d_hub = 10
    engram_sites = [0, 1, 3]
    engram_buckets = 64
    engram_d_head = 6
    ple_buckets = 32
    d_ple = 8
    d_ptr = 16
    vocab_size = 64
    unpadded_vocab_size = 58
    d_ctrl = 8

    # Mix SWA & Full layers: 0=SWA, 1=Full (core), 2=SWA (core), 3=Full (coda)
    layer_types = ["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"]

    config = {
        "hidden_size": d_model,
        "num_hidden_layers": n_layers,
        "loop_layer_index_start": core_start,
        "loop_layer_index_end": core_end,
        "loop_num_passes": num_passes,
        "n_layers_per_attn_res_block": n_blk,
        "layer_types": layer_types,
        "sliding_window": 4,  # tiny window so SWA truncation is actually exercised!
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv,
        "head_dim": head_dim,
        "qk_l2_clip_threshold": 16.0 * math.sqrt(2.0),
        "rel_l2_clip_threshold": 8.0,
        "d_rel": d_rel,
        "rel_extent": rel_extent,
        "log_scaling_alpha": 0.25,
        "log_scaling_n_floor": 2.0,  # > 1.0 kicks in early so tau(pos) is exercised!
        "conv_kernel_size": conv_k,
        "rms_norm_eps": 1e-6,
        "n_routed_experts": n_experts,
        "num_experts_per_tok": top_k,
        "moe_intermediate_size": moe_inter,
        "route_scale": 4.0,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "vocab_size": vocab_size,
        "unpadded_vocab_size": unpadded_vocab_size,
        "final_logit_softcapping": 30.0,
        "eos_token_id": 57,
    }
    graft_config = {
        "enable_shared_hub": True,
        "d_hub": d_hub,
        "enable_engrams": True,
        "engram_sites": engram_sites,
        "engram_buckets": engram_buckets,
        "engram_d_head": engram_d_head,
        "enable_ple": True,
        "ple_buckets": ple_buckets,
        "d_ple": d_ple,
        "enable_loop_moe_bias": True,
        "enable_x0_backout": True,
        "enable_copy_pointer": enable_copy_pointer,
        "d_ptr": d_ptr,
    }

    model_tensors: dict[str, tuple[np.ndarray, str]] = {
        "model.llm.embed.weight": (r((vocab_size, d_model), 0.25), "BF16"),
        "model.llm.embed_norm.weight": (ones((d_model,)) + r((d_model,), 0.05), "BF16"),
        "model.llm.norm.weight": (ones((d_model,)) + r((d_model,), 0.05), "BF16"),
        "model.llm.unembed.weight": (r((vocab_size, d_model), 0.25), "BF16"),
        "model.llm.attn_res.output_query": (r((d_model,), 0.2), "F32"),
        "model.llm.middle_cycle_cross_pass_queries": (r((2 * n_core, d_model), 0.2), "F32"),
        "model.llm.middle_cycle_cross_pass_kv_queries": (r((2 * n_core, d_model), 0.2), "F32"),
    }

    for li in range(n_layers):
        is_full = layer_types[li] != "hybrid_sliding"
        p = f"model.llm.layers.{li}."
        a = p + "attn."
        m = p + "mlp."

        # attn_queries.{li - 1} feeds layer li (li=0 has none)
        if li > 0:
            q_shape = (3, d_model) if is_full else (d_model,)
            model_tensors[f"model.llm.attn_res.attn_queries.{li - 1}"] = (r(q_shape, 0.2), "F32")
        model_tensors[f"model.llm.attn_res.mlp_queries.{li}"] = (r((d_model,), 0.2), "F32")

        if is_full:
            model_tensors[p + "q_input_norm.weight"] = (ones((d_model,)) + r((d_model,), 0.05), "BF16")
            model_tensors[p + "k_input_norm.weight"] = (ones((d_model,)) + r((d_model,), 0.05), "BF16")
            model_tensors[p + "v_input_norm.weight"] = (ones((d_model,)) + r((d_model,), 0.05), "BF16")
        else:
            model_tensors[p + "attn_norm.weight"] = (ones((d_model,)) + r((d_model,), 0.05), "BF16")
        model_tensors[p + "mlp_norm.weight"] = (ones((d_model,)) + r((d_model,), 0.05), "BF16")

        if core_start <= li < core_end:
            for ctrl in ("attn", "k", "v", "mlp"):
                model_tensors[p + f"controllers.{ctrl}.down_weight"] = (
                    r((d_ctrl, 2 * d_model), 0.15),
                    "BF16",
                )
                model_tensors[p + f"controllers.{ctrl}.forget_weight"] = (
                    r((d_model, d_ctrl), 0.15),
                    "F32",
                )
                model_tensors[p + f"controllers.{ctrl}.gain_weight"] = (
                    r((d_model, d_ctrl), 0.15),
                    "F32",
                )

        model_tensors[a + "wq_du.weight"] = (r((d_q, d_model), 0.15), "BF16")
        model_tensors[a + "wk_dv.weight"] = (r((d_kv, d_model), 0.15), "BF16")
        model_tensors[a + "wv_dv.weight"] = (r((d_kv, d_model), 0.15), "BF16")
        model_tensors[a + "gate_attn.weight"] = (r((d_q, d_model), 0.15), "BF16")
        model_tensors[a + "wo_ud.weight"] = (r((d_model, d_q), 0.15), "BF16")
        model_tensors[a + "wr_du.weight"] = (r((n_heads * d_rel, d_model), 0.15), "BF16")
        model_tensors[a + "rel_l2_clip.scale"] = (ones((n_heads, d_rel)) + r((n_heads, d_rel), 0.1), "F32")
        model_tensors[a + "rel_logits_proj.proj"] = (r((d_rel, rel_extent), 0.15), "F32")
        model_tensors[a + "q_l2_clip.scale"] = (ones((n_heads, head_dim)) + r((n_heads, head_dim), 0.1), "F32")
        model_tensors[a + "attn_sink_proj.weight"] = (r((n_heads, d_model), 0.15), "BF16")

        if is_full:
            model_tensors[a + "k_sconv.static_w"] = (r((conv_k, d_kv), 0.3), "BF16")
            model_tensors[a + "k_sconv.weight_proj"] = (r((n_kv * conv_k, d_model), 0.2), "BF16")
            model_tensors[a + "v_sconv.static_w"] = (r((conv_k, d_kv), 0.3), "BF16")
            model_tensors[a + "v_sconv.weight_proj"] = (r((n_kv * conv_k, d_model), 0.2), "BF16")
        else:
            model_tensors[a + "k_sconv.weight"] = (r((d_kv, 1, conv_k), 0.3), "F32")
            model_tensors[a + "v_sconv.weight"] = (r((d_kv, 1, conv_k), 0.3), "F32")

        model_tensors[p + "attn_sconv.weight"] = (r((d_model, 1, conv_k), 0.3), "F32")
        model_tensors[p + "mlp_sconv.weight"] = (r((d_model, 1, conv_k), 0.3), "F32")

        model_tensors[m + "gate.weight"] = (r((n_experts, d_model), 0.2), "F32")
        model_tensors[m + "gate.bias"] = (r((n_experts,), 0.1), "F32")
        model_tensors[m + "experts.w13_weight"] = (r((n_experts, 2 * moe_inter, d_model), 0.15), "BF16")
        model_tensors[m + "experts.w2_weight"] = (r((n_experts, d_model, moe_inter), 0.15), "BF16")

    graft_tensors: dict[str, tuple[np.ndarray, str]] = {
        "loop_router_bias": (r((num_passes, n_core, n_experts), 0.25), "F32"),
        "alpha_x0": (r((n_layers,), 0.15), "F32"),
        "alpha_backout": (np.array([0.22], dtype=np.float32), "F32"),
    }
    for li in range(n_layers):
        graft_tensors[f"shared_hubs.{li}.gate_up.weight"] = (r((2 * d_hub, d_model), 0.15), "BF16")
        graft_tensors[f"shared_hubs.{li}.down.weight"] = (r((d_model, d_hub), 0.15), "BF16")
        graft_tensors[f"ples.{li}.emb.weight"] = (r((ple_buckets, d_ple), 0.2), "BF16")
        graft_tensors[f"ples.{li}.proj.weight"] = (r((d_model, d_ple), 0.15), "BF16")

    for idx, _li in enumerate(engram_sites):
        ep = f"engrams.{idx}."
        graft_tensors[ep + "tab_bi.weight"] = (r((engram_buckets, engram_d_head), 0.2), "BF16")
        graft_tensors[ep + "tab_tri.weight"] = (r((engram_buckets, engram_d_head), 0.2), "BF16")
        graft_tensors[ep + "tab_skip.weight"] = (r((engram_buckets, engram_d_head), 0.2), "BF16")
        graft_tensors[ep + "proj.weight"] = (r((d_model, 3 * engram_d_head), 0.15), "BF16")
        graft_tensors[ep + "gate_proj.weight"] = (r((d_model, d_model), 0.15), "BF16")
        graft_tensors[ep + "gate_proj.bias"] = (r((d_model,), 0.1), "BF16")
        # Non-zero res_scale so Engram path is actively tested!
        graft_tensors[ep + "res_scale"] = (r((d_model,), 0.4) + 0.2, "F32")

    if enable_copy_pointer:
        graft_tensors["copy_pointer.q_proj.weight"] = (r((d_ptr, d_model), 0.2), "BF16")
        graft_tensors["copy_pointer.k_proj.weight"] = (r((d_ptr, d_model), 0.2), "BF16")
        graft_tensors["copy_pointer.copy_offset.weight"] = (r((1, d_model), 0.15), "BF16")
        graft_tensors["copy_pointer.copy_offset.bias"] = (np.array([-1.2], dtype=np.float32), "F32")
        graft_tensors["copy_pointer.qk_scale"] = (np.array(1.5, dtype=np.float32), "F32")
        graft_tensors["copy_pointer.log_slope_raw"] = (np.array(-0.5, dtype=np.float32), "F32")

    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (root / "graft_config.json").write_text(json.dumps(graft_config, indent=2), encoding="utf-8")
    _write_safetensors(root / "model.safetensors", model_tensors)
    _write_safetensors(root / "osai_graft.safetensors", graft_tensors)
    return root, config


def test_bf16_roundtrip_and_mmap_reader(tmp_path: Path) -> None:
    arr = np.array([-3.5, -0.0, 0.0, 1.0, 12.25, 1024.0], dtype=np.float32)
    u16 = _f32_to_bf16_u16(arr)
    restored = bf16_to_f32(u16)
    np.testing.assert_allclose(restored, arr, atol=1e-6)

    st_path = tmp_path / "mini.safetensors"
    scalar = np.array(2.75, dtype=np.float32)
    _write_safetensors(st_path, {"bf16_vec": (arr, "BF16"), "scalar": (scalar, "F32")})

    with MmapSafetensors(st_path) as st:
        assert st.has("bf16_vec")
        assert st.has("scalar")
        assert not st.has("missing")
        np.testing.assert_allclose(st.get_f32("bf16_vec"), arr, atol=1e-6)
        assert st.get_f32("scalar").shape == ()
        assert float(st.get_f32("scalar")) == pytest.approx(2.75)


def test_prefill_matches_incremental_decode_all_features(tmp_path: Path) -> None:
    ckpt_dir, cfg = _build_synthetic_checkpoint(tmp_path / "ckpt", seed=7, enable_copy_pointer=True)
    # Length 9 > sliding_window (4) and > conv_kernel_size (4) and > log_scaling_n_floor (2)
    # Includes repeated tokens so UnifiedCopyPointerHead scatter-add is exercised!
    ids = [3, 11, 27, 3, 42, 11, 5, 19, 27]

    with OSAIKernel1Loader(ckpt_dir) as loader:
        ref = OSAIKernel1NumpyRef(loader)
        assert ref.dims.n_eff_layers == cfg["num_hidden_layers"] + (cfg["loop_num_passes"] - 1) * (
            cfg["loop_layer_index_end"] - cfg["loop_layer_index_start"]
        )
        assert ref.dims.cache_slot(1, 0) == 1
        assert ref.dims.cache_slot(1, 1) == 4
        assert ref.dims.cache_slot(2, 2) == 7

        logits_full, state_full, dbg_full = ref.forward_prefill(ids, return_debug=True)
        probs_full = ref.compute_token_probs(logits_full, state_full, ids, temperature=1.0)

        # Prefill up to T-2, then run 2 exact decode steps
        logits_p, state_inc, _ = ref.forward_prefill(ids[:-2], return_debug=False)
        assert logits_p.shape == (cfg["unpadded_vocab_size"],)
        logits_s1, state_inc, _ = ref.forward_decode_step(ids[-2], len(ids) - 2, state_inc)
        assert logits_s1.shape == (cfg["unpadded_vocab_size"],)
        logits_inc, state_inc, dbg_inc = ref.forward_decode_step(
            ids[-1], len(ids) - 1, state_inc, return_debug=True
        )
        probs_inc = ref.compute_token_probs(logits_inc, state_inc, ids, temperature=1.0)

        # Verify hidden states (last position), logits, copy scores, and fused probs!
        h_full_last = dbg_full["h_final"][-1]
        h_inc_last = dbg_inc["h_final"][-1]
        assert np.max(np.abs(h_full_last - h_inc_last)) < 1e-4
        assert _pcc(h_full_last, h_inc_last) > 0.99999

        assert np.max(np.abs(logits_full - logits_inc)) < 1e-4
        assert _pcc(logits_full, logits_inc) > 0.99999

        assert np.max(np.abs(dbg_full["copy_scores"] - dbg_inc["copy_scores"])) < 1e-4
        assert _pcc(dbg_full["copy_scores"], dbg_inc["copy_scores"]) > 0.99999

        assert float(np.sum(probs_full)) == pytest.approx(1.0, abs=1e-5)
        assert float(np.sum(probs_inc)) == pytest.approx(1.0, abs=1e-5)
        assert np.max(np.abs(probs_full - probs_inc)) < 1e-4
        assert _pcc(probs_full, probs_inc) > 0.99999

        # Per-layer outputs on the last token must also match across all 8 effective layer visits!
        assert len(dbg_full["layer_outputs"]) == ref.dims.n_eff_layers
        assert len(dbg_inc["layer_outputs"]) == ref.dims.n_eff_layers
        for idx, (lf, li) in enumerate(zip(dbg_full["layer_outputs"], dbg_inc["layer_outputs"], strict=True)):
            max_diff = float(np.max(np.abs(lf[-1] - li[-1])))
            assert max_diff < 1e-4, f"Layer visit {idx} max_abs diff={max_diff}"
            assert _pcc(lf[-1], li[-1]) > 0.99999

        # Greedy and nucleus sampling both work identically on identical state/logits
        tok_full = ref.sample_next_token(logits_full, state_full, ids, temperature=0.0)
        tok_inc = ref.sample_next_token(logits_inc, state_inc, ids, temperature=0.0)
        assert tok_full == tok_inc == int(np.argmax(probs_full))

        rng1 = np.random.default_rng(123)
        rng2 = np.random.default_rng(123)
        s_full = ref.sample_next_token(logits_full, state_full, ids, temperature=0.8, top_p=0.9, rng=rng1)
        s_inc = ref.sample_next_token(logits_inc, state_inc, ids, temperature=0.8, top_p=0.9, rng=rng2)
        assert s_full == s_inc
        assert 0 <= s_full < cfg["unpadded_vocab_size"]

        # Verify max_layers early stopping works cleanly
        _, _, dbg_partial = ref.forward_prefill(ids, max_layers=3, return_debug=True)
        assert dbg_partial["layers_executed"] == 3
        assert len(dbg_partial["layer_outputs"]) == 3


def test_copy_pointer_fusion_actually_shifts_probability_onto_context_ids(tmp_path: Path) -> None:
    ckpt_cp, _ = _build_synthetic_checkpoint(tmp_path / "cp", seed=99, enable_copy_pointer=True)
    ckpt_nocp, _ = _build_synthetic_checkpoint(tmp_path / "nocp", seed=99, enable_copy_pointer=False)
    ids = [4, 9, 15, 22, 9]

    with OSAIKernel1Loader(ckpt_cp) as l_cp, OSAIKernel1Loader(ckpt_nocp) as l_nocp:
        ref_cp = OSAIKernel1NumpyRef(l_cp)
        ref_nocp = OSAIKernel1NumpyRef(l_nocp)
        logits_cp, state_cp, _ = ref_cp.forward_prefill(ids)
        logits_nocp, state_nocp, _ = ref_nocp.forward_prefill(ids)
        # Base vocab logits are identical
        np.testing.assert_allclose(logits_cp, logits_nocp, atol=1e-6)
        # Copy pointer increases total probability mass on context tokens
        p_cp = ref_cp.compute_token_probs(logits_cp, state_cp, ids)
        p_nocp = ref_nocp.compute_token_probs(logits_nocp, state_nocp, ids)
        ctx_set = sorted(set(ids))
        assert float(np.sum(p_cp[ctx_set])) > float(np.sum(p_nocp[ctx_set]))
        assert float(np.sum(p_cp)) == pytest.approx(1.0, abs=1e-5)
