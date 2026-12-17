"""Tests for canonical <-> HuggingFace/PyTorch weight key mapping & OSAILABS checkpoint metadata."""

from __future__ import annotations

from model1.common.checkpoint import (
    DEFAULT_HF_ORG,
    CheckpointManifest,
    TensorSpec,
    canonical_layer_key,
)
from model1.torch_bridge import (
    canonical_to_hf_key,
    canonical_to_jax_path,
    hf_to_canonical_key,
    jax_path_to_canonical,
    map_state_dict_to_canonical,
    map_state_dict_to_hf,
)


def test_canonical_hf_roundtrip() -> None:
    canonical_keys = [
        "embed.weight",
        canonical_layer_key(0, "attn.q_proj.weight"),
        canonical_layer_key(0, "attn.k_proj.weight"),
        canonical_layer_key(0, "attn.v_proj.weight"),
        canonical_layer_key(0, "attn.o_proj.weight"),
        canonical_layer_key(0, "attn.q_norm.weight"),
        canonical_layer_key(0, "attn.k_norm.weight"),
        canonical_layer_key(0, "attn_norm.weight"),
        canonical_layer_key(3, "mlp.gate_proj.weight"),
        canonical_layer_key(3, "mlp.up_proj.weight"),
        canonical_layer_key(3, "mlp.down_proj.weight"),
        canonical_layer_key(3, "mlp_norm.weight"),
        "final_norm.weight",
        "lm_head.weight",
    ]
    sample_state = {k: i for i, k in enumerate(canonical_keys)}
    hf_state = map_state_dict_to_hf(sample_state)
    assert "model.embed_tokens.weight" in hf_state
    assert "model.layers.0.self_attn.q_proj.weight" in hf_state
    assert "model.layers.3.post_attention_layernorm.weight" in hf_state
    assert map_state_dict_to_canonical(hf_state) == sample_state

    for k in canonical_keys:
        assert hf_to_canonical_key(canonical_to_hf_key(k)) == k
        assert jax_path_to_canonical(canonical_to_jax_path(k)) == k


def test_checkpoint_manifest_hf_org_metadata() -> None:
    manifest = CheckpointManifest(
        step=5000,
        tokens_seen=1_000_000_000,
        hf_repo_id=f"{DEFAULT_HF_ORG}/model1-small-base",
        tensors=(
            TensorSpec(name="embed.weight", shape=(32768, 768), dtype="bf16"),
            TensorSpec(name="final_norm.weight", shape=(768,), dtype="fp32"),
        ),
    )
    assert manifest.hf_url() == "https://huggingface.co/OSAILABS/model1-small-base"
    assert manifest.total_parameters() == 32768 * 768 + 768
