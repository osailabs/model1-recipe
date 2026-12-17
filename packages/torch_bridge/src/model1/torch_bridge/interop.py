"""Bidirectional JAX <-> Canonical <-> HuggingFace/PyTorch interop utilities.

Published artifacts live at https://huggingface.co/OSAILABS in standard SafeTensors /
HuggingFace conventions, while internal JAX/TPU/Blackwell/Tenstorrent training uses the
canonical key layout defined in `model1.common.checkpoint`.
"""

from __future__ import annotations

import importlib
import re
from collections.abc import Mapping
from typing import Any, TypeVar

from model1.common.checkpoint import (
    CANONICAL_EMBED_KEY,
    CANONICAL_FINAL_NORM_KEY,
    CANONICAL_LM_HEAD_KEY,
)

V = TypeVar("V")

_LAYER_SUBKEY_TO_HF: dict[str, str] = {
    "attn.q_proj.weight": "self_attn.q_proj.weight",
    "attn.k_proj.weight": "self_attn.k_proj.weight",
    "attn.v_proj.weight": "self_attn.v_proj.weight",
    "attn.o_proj.weight": "self_attn.o_proj.weight",
    "attn.q_norm.weight": "self_attn.q_norm.weight",
    "attn.k_norm.weight": "self_attn.k_norm.weight",
    "attn_norm.weight": "input_layernorm.weight",
    "mlp.gate_proj.weight": "mlp.gate_proj.weight",
    "mlp.up_proj.weight": "mlp.up_proj.weight",
    "mlp.down_proj.weight": "mlp.down_proj.weight",
    "mlp_norm.weight": "post_attention_layernorm.weight",
}
_HF_SUBKEY_TO_CANONICAL: dict[str, str] = {v: k for k, v in _LAYER_SUBKEY_TO_HF.items()}

_CANONICAL_LAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
_HF_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")


def canonical_to_hf_key(canonical_key: str) -> str:
    """Map a model1 canonical weight key to standard HuggingFace/PyTorch Llama-style naming."""
    if canonical_key == CANONICAL_EMBED_KEY:
        return "model.embed_tokens.weight"
    if canonical_key == CANONICAL_FINAL_NORM_KEY:
        return "model.norm.weight"
    if canonical_key == CANONICAL_LM_HEAD_KEY:
        return "lm_head.weight"

    match = _CANONICAL_LAYER_RE.match(canonical_key)
    if match:
        idx, subkey = match.groups()
        hf_sub = _LAYER_SUBKEY_TO_HF.get(subkey, subkey)
        return f"model.layers.{idx}.{hf_sub}"

    raise KeyError(f"Unrecognized canonical weight key: {canonical_key!r}")


def hf_to_canonical_key(hf_key: str) -> str:
    """Map a HuggingFace/PyTorch weight key back to model1 canonical naming."""
    if hf_key == "model.embed_tokens.weight":
        return CANONICAL_EMBED_KEY
    if hf_key == "model.norm.weight":
        return CANONICAL_FINAL_NORM_KEY
    if hf_key == "lm_head.weight":
        return CANONICAL_LM_HEAD_KEY

    match = _HF_LAYER_RE.match(hf_key)
    if match:
        idx, hf_sub = match.groups()
        canonical_sub = _HF_SUBKEY_TO_CANONICAL.get(hf_sub, hf_sub)
        return f"layers.{idx}.{canonical_sub}"

    raise KeyError(f"Unrecognized HuggingFace weight key: {hf_key!r}")


def canonical_to_jax_path(canonical_key: str) -> tuple[str | int, ...]:
    """Convert a canonical dotted key into a JAX pytree path tuple (layer indices as int)."""
    parts: list[str | int] = []
    for token in canonical_key.split("."):
        parts.append(int(token) if token.isdigit() else token)
    return tuple(parts)


def jax_path_to_canonical(path: tuple[str | int, ...]) -> str:
    """Convert a JAX pytree path tuple back into a canonical dotted key."""
    return ".".join(str(p) for p in path)


def map_state_dict_to_hf(canonical_state: Mapping[str, V]) -> dict[str, V]:
    """Rename a canonical weight dictionary into HuggingFace/PyTorch keys."""
    return {canonical_to_hf_key(k): v for k, v in canonical_state.items()}


def map_state_dict_to_canonical(hf_state: Mapping[str, V]) -> dict[str, V]:
    """Rename a HuggingFace/PyTorch state_dict into canonical model1 keys."""
    return {hf_to_canonical_key(k): v for k, v in hf_state.items()}


def jax_to_torch(jax_array: Any) -> Any:
    """Zero-copy convert a JAX array to a PyTorch tensor via DLPack.

    Requires both `jax` and `torch` (`uv sync --extra jax-cuda --extra torch`).
    """
    try:
        torch = importlib.import_module("torch")
    except ModuleNotFoundError as exc:
        raise ImportError(
            "PyTorch is not installed. Run `uv sync --extra torch` to enable torch_bridge."
        ) from exc
    return torch.from_dlpack(jax_array)


def torch_to_jax(torch_tensor: Any) -> Any:
    """Zero-copy convert a PyTorch tensor to a JAX array via DLPack.

    Requires both `jax` and `torch` (`uv sync --extra jax-cuda --extra torch`).
    """
    try:
        jdlpack = importlib.import_module("jax.dlpack")
    except ModuleNotFoundError as exc:
        raise ImportError(
            "JAX is not installed. Run `uv sync --extra jax-cpu` (or jax-cuda/jax-tpu)."
        ) from exc
    return jdlpack.from_dlpack(torch_tensor.detach())
