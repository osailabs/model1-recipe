"""Canonical ModelConfig shared across JAX, PyTorch bridge, inference, and recipes."""

from __future__ import annotations

from dataclasses import dataclass

from model1.common.config import BaseConfig


@dataclass(frozen=True)
class ModelConfig(BaseConfig):
    """Architecture specification for Model 1 dense or sparse-MoE decoder transformers."""

    arch: str = "decoder_transformer"
    vocab_size: int = 32768
    d_model: int = 1024
    n_layers: int = 16
    n_heads: int = 16
    n_kv_heads: int = 4
    head_dim: int | None = None
    intermediate_size: int = 2816
    max_seq_len: int = 4096
    rope_theta: float = 500_000.0
    norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    qk_norm: bool = True

    # Optional Mixture-of-Experts fields (dense when num_experts == 1)
    num_experts: int = 1
    num_experts_per_tok: int = 1
    moe_intermediate_size: int | None = None

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be > 0, got {self.vocab_size}")
        if self.d_model <= 0 or self.n_layers <= 0:
            raise ValueError("d_model and n_layers must be > 0")
        if self.n_heads <= 0 or self.n_kv_heads <= 0:
            raise ValueError("n_heads and n_kv_heads must be > 0")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if self.head_dim is None and self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads}) "
                "when head_dim is not explicitly set"
            )
        if self.num_experts < 1:
            raise ValueError(f"num_experts must be >= 1, got {self.num_experts}")
        if not (1 <= self.num_experts_per_tok <= self.num_experts):
            raise ValueError(
                f"num_experts_per_tok ({self.num_experts_per_tok}) must be in [1, {self.num_experts}]"
            )

    @property
    def resolved_head_dim(self) -> int:
        return self.head_dim if self.head_dim is not None else self.d_model // self.n_heads

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 1

    def estimate_params(self) -> tuple[int, int]:
        """Return (total_params, active_params_per_token) estimate."""
        d = self.d_model
        hd = self.resolved_head_dim
        q_dim = self.n_heads * hd
        kv_dim = self.n_kv_heads * hd

        embed_params = self.vocab_size * d
        lm_head_params = 0 if self.tie_word_embeddings else self.vocab_size * d

        attn_per_layer = (
            d * q_dim  # q_proj
            + d * kv_dim  # k_proj
            + d * kv_dim  # v_proj
            + q_dim * d  # o_proj
            + (2 * hd if self.qk_norm else 0)
        )
        norms_per_layer = 2 * d

        if self.is_moe:
            ff_dim = self.moe_intermediate_size or self.intermediate_size
            single_expert = 3 * d * ff_dim  # SwiGLU gate/up/down
            router = d * self.num_experts
            mlp_total = router + self.num_experts * single_expert
            mlp_active = router + self.num_experts_per_tok * single_expert
        else:
            mlp_total = 3 * d * self.intermediate_size
            mlp_active = mlp_total

        total = (
            embed_params
            + lm_head_params
            + d  # final_norm
            + self.n_layers * (attn_per_layer + norms_per_layer + mlp_total)
        )
        active = (
            embed_params
            + lm_head_params
            + d
            + self.n_layers * (attn_per_layer + norms_per_layer + mlp_active)
        )
        return total, active
