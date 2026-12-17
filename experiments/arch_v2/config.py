"""Typed YAML-serializable configuration and hardware presets for `arch_v2` (Causal Encoder-Decoder + JEPA)."""

from __future__ import annotations

from dataclasses import dataclass, field

from model1.common.backend import Backend, Framework
from model1.common.config import BaseConfig
from model1.distributed.mesh import MeshSpec
from model1.runtime.offload import OffloadPolicy


@dataclass(frozen=True)
class EngramBankConfig(BaseConfig):
    """Configuration for one separable conditional memory (Engram) bank."""

    name: str
    ngrams: tuple[tuple[int, ...], ...] = ((0, 1),)
    n_heads: int = 4
    n_buckets: int = 8192
    d_head: int = 16
    dropout_p: float = 0.15
    tier: str = "hot"  # "hot" (accelerator-resident) | "cold" (host-RAM offloadable)
    alpha_init: float = 0.25
    conv_kernel: int = 4
    seed_offset: int = 0

    @property
    def total_heads(self) -> int:
        return len(self.ngrams) * self.n_heads

    @property
    def d_bank(self) -> int:
        return self.total_heads * self.d_head


def default_engram_banks(
    hot_buckets: int = 8192,
    cold_buckets: int = 16384,
    d_head: int = 16,
) -> tuple[EngramBankConfig, ...]:
    """Two-tier separable Engram configuration for the causal encoder."""
    return (
        EngramBankConfig(
            name="hot_bigram",
            ngrams=((0, 1),),
            n_heads=4,
            n_buckets=hot_buckets,
            d_head=d_head,
            dropout_p=0.15,
            tier="hot",
            alpha_init=0.25,
            seed_offset=0,
        ),
        EngramBankConfig(
            name="cold_trigram",
            ngrams=((0, 1, 2),),
            n_heads=4,
            n_buckets=cold_buckets,
            d_head=d_head,
            dropout_p=0.15,
            tier="cold",
            alpha_init=0.25,
            seed_offset=17,
        ),
    )


@dataclass(frozen=True)
class ArchV2Config(BaseConfig):
    """Complete architectural & training config for Model 1 Experiment v2 (Causal Encoder-Decoder + JEPA)."""

    run_name: str = "arch-v2-dev"
    framework: Framework = Framework.JAX
    backend: Backend = Backend.CPU
    mesh: MeshSpec = field(default_factory=MeshSpec)

    # Ring-factored vocabulary & trunk width (shared between Encoder and Decoder)
    vocab_size: int = 8192
    d_vocab: int = 128
    n_vocab_rings: int = 1
    d_ring: int = 256
    n_rings: int = 1
    tie_word_embeddings: bool = True
    final_logit_softcap: float | None = 30.0
    rms_norm_eps: float = 1e-6

    # Causal Encoder depth & attention topology
    #   Fixed-depth mode: n_encoder_core == 0 -> uses n_encoder_layers
    #   Looped-core mode: n_encoder_core > 0  -> Preamble -> Core x n_encoder_loops -> Coda
    n_encoder_layers: int = 6
    encoder_global_every: int = 3  # e.g. 2:1 or 5:1 local:global; final encoder layer is always global
    encoder_sliding_window: int = 256
    encoder_attn_res_blocks: int = 3
    encoder_layer_is_global: tuple[bool, ...] = ()
    encoder_layer_block_ids: tuple[int, ...] = ()
    use_value_residual: bool = True

    # Looped Core Depth (squeeze extra reasoning depth per parameter + test-time depth extrapolation)
    n_encoder_preamble: int = 0
    n_encoder_core: int = 0
    n_encoder_coda: int = 0
    n_encoder_loops: int = 1
    max_loop_adapters: int = 4
    trained_loop_passes: int = 1
    loop_extrap_decay: float = 0.80
    loop_extrap_norm_cap: float = 1.05
    loop_extrap_replace_hist: bool = True
    loop_extrap_skip_step_bias: bool = True

    # Causal Semantic Memory Bottleneck (Shared Encoder -> Decoder Cross-KV)
    #   memory_stride = 1: exact token-aligned shared cross-KV (projected once, shared across all decoder layers)
    #   memory_stride > 1: causal attentive chunk pooling over [m*S, (m+1)*S) with strict end_pos(m) <= t mask
    memory_stride: int = 1
    cross_kv_k_eq_v: bool = True

    # Causal Decoder depth & attention topology (optional looped decoder core via n_decoder_loops > 1)
    #   Each decoder layer has:
    #     1. Fast Causal Local Sliding-Window Self-Attention (O(W) KV cache)
    #     2. Strictly-Causal Cross-Attention to Encoder Shared Cross-KV Memory
    #     3. QuatGP Sparse MoE + Shared Expert
    n_decoder_layers: int = 4
    n_decoder_loops: int = 1
    decoder_sliding_window: int = 128
    decoder_attn_res_blocks: int = 2

    # Shared GQA geometry (Encoder local/global, Decoder local self-attn & cross-attn)
    n_head_groups: int = 1
    n_heads_per_group: int = 4
    n_kv_heads_per_group: int = 2
    head_dim: int = 64
    global_kv_heads_per_group: int = 1
    global_head_dim: int = 128
    global_k_eq_v: bool = True
    qk_norm: bool = True
    local_rope_theta: float = 10_000.0
    global_rope_theta: float = 1_000_000.0
    global_partial_rotary_factor: float = 0.25

    # Sparse MoE + Quaternion Gating (QuatGP) + Auxiliary-Free Balancing
    mlp_mode: str = "quat_gp"  # "quat_gp" | "swiglu"
    num_experts: int = 8
    num_experts_per_tok: int = 2
    moe_intermediate_dim: int = 256
    shared_intermediate_dim: int = 256
    use_shared_expert: bool = True
    moe_dispatch: str = "ragged_dot"  # "ragged_dot" | "dense_einsum"
    offload: OffloadPolicy = field(default_factory=OffloadPolicy)
    router_temp_cap: float = 4.0
    router_bias_update_rate: float = 1e-3
    router_bias_clamp: float = 4.0
    norm_topk_prob: bool = True

    # Separable Conditional Memory (Engram Banks attached to Causal Encoder)
    use_engram: bool = True
    engram_sites: tuple[int, ...] = (0, 2)
    engram_banks: tuple[EngramBankConfig, ...] = field(default_factory=default_engram_banks)

    # First-Class JEPA Latent World Model
    use_jepa: bool = True
    # "ema_encoder": true deep stop-grad EMA copy of the Causal Encoder
    # "ema_projector": fast shared-trunk stop-grad EMA projector ablation
    jepa_target_mode: str = "ema_encoder"
    jepa_dim: int = 192
    jepa_predictor_depth: int = 2
    jepa_predictor_heads: int = 4
    jepa_predictor_head_dim: int = 48
    jepa_predictor_ffn_dim: int = 384
    jepa_predictor_window: int = 64
    # Multi-horizon future semantic block targets: tuples of (start_offset, end_offset)
    jepa_horizons: tuple[tuple[int, int], ...] = ((1, 5), (5, 13), (13, 21))
    # Optional contiguous span-masked JEPA branch (0.0 disables extra masked pass)
    jepa_span_mask_ratio: float = 0.0
    jepa_span_block_size: int = 4
    jepa_span_loss_weight: float = 0.25
    # Optional Zero-Init Latent Plan Bridge: feeds strictly causal short-horizon JEPA prediction
    # S_hat_next[t] into decoder hidden states via zero-initialized residual gate (0.0 Step-0 drift)
    use_latent_plan_bridge: bool = True
    # EMA momentum schedule (cosine ramp from start -> end)
    jepa_ema_decay_start: float = 0.992
    jepa_ema_decay_end: float = 0.999
    # Loss weights & FP32 isotropic Gaussian anti-collapse regularizer
    jepa_loss_weight: float = 0.35
    jepa_cosine_weight: float = 0.25
    jepa_reg_weight: float = 0.02
    jepa_reg_knots: int = 17
    jepa_reg_projections: int = 128

    # Sequence & Optimizer defaults (2 B/p FP8 Muon or BF16 Muon + AdamW + WSD)
    max_seq_len: int = 512
    lr_muon: float = 4e-3
    lr_adamw: float = 1.5e-3
    lr_engram: float = 1.0e-2
    lr_gate: float = 6e-3
    weight_decay: float = 0.1
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    grad_clip_norm: float = 1.0
    warmup_steps: int = 100
    decay_steps: int = 200
    max_steps: int = 1000
    min_lr_ratio: float = 0.1
    hf_publish_repo: str | None = None

    def __post_init__(self) -> None:
        if self.d_ring <= 0 or self.n_rings <= 0:
            raise ValueError("d_ring and n_rings must be > 0")
        if self.d_vocab <= 0 or self.n_vocab_rings <= 0:
            raise ValueError("d_vocab and n_vocab_rings must be > 0")
        if self.n_encoder_layers < 1 or self.n_decoder_layers < 1:
            raise ValueError("n_encoder_layers and n_decoder_layers must be >= 1")
        if self.n_encoder_core > 0 and self.n_encoder_loops < 1:
            raise ValueError("n_encoder_loops must be >= 1 when n_encoder_core > 0")
        if self.n_decoder_loops < 1:
            raise ValueError("n_decoder_loops must be >= 1")
        if self.memory_stride < 1:
            raise ValueError("memory_stride must be >= 1")
        if self.n_heads_per_group % self.n_kv_heads_per_group != 0:
            raise ValueError("n_heads_per_group must be divisible by n_kv_heads_per_group")
        if self.n_heads_per_group % self.global_kv_heads_per_group != 0:
            raise ValueError("n_heads_per_group must be divisible by global_kv_heads_per_group")
        if self.mlp_mode == "quat_gp":
            if self.moe_intermediate_dim % 4 != 0:
                raise ValueError("moe_intermediate_dim must be divisible by 4 for quat_gp")
            if self.use_shared_expert and self.shared_intermediate_dim % 4 != 0:
                raise ValueError("shared_intermediate_dim must be divisible by 4 for quat_gp")
            if self.jepa_predictor_ffn_dim % 4 != 0:
                raise ValueError("jepa_predictor_ffn_dim must be divisible by 4 for quat_gp")
        if self.mlp_mode not in ("quat_gp", "swiglu"):
            raise ValueError(f"Unsupported mlp_mode={self.mlp_mode!r}")
        if self.moe_dispatch not in ("ragged_dot", "dense_einsum"):
            raise ValueError(f"Unsupported moe_dispatch={self.moe_dispatch!r}")
        if not (1 <= self.num_experts_per_tok <= self.num_experts):
            raise ValueError("num_experts_per_tok must be in [1, num_experts]")
        if self.jepa_target_mode not in ("ema_encoder", "ema_projector"):
            raise ValueError(f"Unsupported jepa_target_mode={self.jepa_target_mode!r}")
        if not (0.0 <= self.jepa_span_mask_ratio < 1.0):
            raise ValueError("jepa_span_mask_ratio must be in [0.0, 1.0)")
        if self.jepa_span_block_size < 1:
            raise ValueError("jepa_span_block_size must be >= 1")

    @property
    def d_model(self) -> int:
        return self.n_rings * self.d_ring

    @property
    def d_vocab_total(self) -> int:
        return self.n_vocab_rings * self.d_vocab

    @property
    def num_heads(self) -> int:
        return self.n_head_groups * self.n_heads_per_group

    @property
    def num_kv_heads(self) -> int:
        return self.n_head_groups * self.n_kv_heads_per_group

    @property
    def num_global_kv_heads(self) -> int:
        return self.n_head_groups * self.global_kv_heads_per_group

    @property
    def is_encoder_looped(self) -> bool:
        return self.n_encoder_core > 0

    @property
    def is_decoder_looped(self) -> bool:
        return self.n_decoder_loops > 1

    def effective_encoder_layers(self, n_loops: int | None = None) -> int:
        if not self.is_encoder_looped:
            return self.n_encoder_layers
        r = self.n_encoder_loops if n_loops is None else int(n_loops)
        return self.n_encoder_preamble + self.n_encoder_core * r + self.n_encoder_coda

    def effective_decoder_layers(self, n_loops: int | None = None) -> int:
        r = self.n_decoder_loops if n_loops is None else int(n_loops)
        return self.n_decoder_layers * r

    def is_global_encoder_layer(self, layer_idx: int) -> bool:
        if self.encoder_layer_is_global:
            return bool(self.encoder_layer_is_global[layer_idx])
        if layer_idx == self.n_encoder_layers - 1:
            return True
        return (layer_idx + 1) % self.encoder_global_every == 0

    def is_global_looped_encoder_layer(self, section: str, local_idx: int) -> bool:
        if section == "preamble":
            return False
        if section == "core":
            return local_idx == self.n_encoder_core - 1
        if section == "coda":
            return local_idx == self.n_encoder_coda - 1
        raise ValueError(f"Unknown looped encoder section {section!r}")

    def encoder_block_ids(self) -> tuple[int, ...]:
        if self.encoder_layer_block_ids:
            return self.encoder_layer_block_ids
        n_blocks = max(1, min(self.encoder_attn_res_blocks, self.n_encoder_layers))
        return tuple((i * n_blocks) // self.n_encoder_layers for i in range(self.n_encoder_layers))

    def decoder_block_ids(self) -> tuple[int, ...]:
        n_blocks = max(1, min(self.decoder_attn_res_blocks, self.n_decoder_layers))
        return tuple((i * n_blocks) // self.n_decoder_layers for i in range(self.n_decoder_layers))

    @classmethod
    def tiny(
        cls,
        *,
        memory_stride: int = 1,
        looped_encoder: bool = False,
        n_encoder_loops: int = 2,
        n_decoder_loops: int = 1,
        use_engram: bool = True,
        use_jepa: bool = True,
        jepa_target_mode: str = "ema_encoder",
        jepa_span_mask_ratio: float = 0.0,
        jepa_span_block_size: int = 4,
        use_latent_plan_bridge: bool = True,
    ) -> ArchV2Config:
        """Fast CPU-friendly config for unit tests, causality audits, and local smoke runs."""
        banks = default_engram_banks(hot_buckets=256, cold_buckets=512, d_head=8)
        return cls(
            run_name="arch-v2-tiny",
            vocab_size=256,
            d_vocab=32,
            n_vocab_rings=1,
            d_ring=64,
            n_rings=1,
            n_encoder_layers=4,
            encoder_global_every=2,
            encoder_sliding_window=16,
            encoder_attn_res_blocks=2,
            n_encoder_preamble=1 if looped_encoder else 0,
            n_encoder_core=2 if looped_encoder else 0,
            n_encoder_coda=1 if looped_encoder else 0,
            n_encoder_loops=n_encoder_loops if looped_encoder else 1,
            trained_loop_passes=n_encoder_loops if looped_encoder else 1,
            memory_stride=memory_stride,
            n_decoder_layers=2,
            n_decoder_loops=n_decoder_loops,
            decoder_sliding_window=12,
            decoder_attn_res_blocks=2,
            n_head_groups=1,
            n_heads_per_group=4,
            n_kv_heads_per_group=2,
            head_dim=16,
            global_kv_heads_per_group=1,
            global_head_dim=32,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_dim=64,
            shared_intermediate_dim=64,
            use_engram=use_engram,
            engram_sites=(0, 1) if looped_encoder else (0, 2),
            engram_banks=banks if use_engram else (),
            use_jepa=use_jepa,
            jepa_target_mode=jepa_target_mode,
            jepa_dim=48,
            jepa_predictor_depth=2,
            jepa_predictor_heads=4,
            jepa_predictor_head_dim=16,
            jepa_predictor_ffn_dim=96,
            jepa_predictor_window=16,
            jepa_horizons=((1, 4), (4, 8)),
            jepa_span_mask_ratio=jepa_span_mask_ratio,
            jepa_span_block_size=jepa_span_block_size,
            use_latent_plan_bridge=use_latent_plan_bridge,
            jepa_reg_projections=32,
            max_seq_len=64,
            warmup_steps=4,
            decay_steps=4,
            max_steps=20,
        )
