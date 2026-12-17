"""Typed YAML-serializable configuration and hardware presets for `arch_v1`."""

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
    """Two-tier separable Engram configuration (hot bigrams + offloadable cold trigrams)."""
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
class ArchV1Config(BaseConfig):
    """Complete architectural & training config for Model 1 Experiment v1."""

    run_name: str = "arch-v1-dev"
    framework: Framework = Framework.JAX
    backend: Backend = Backend.CPU
    mesh: MeshSpec = field(default_factory=MeshSpec)

    # Ring-factored vocabulary & trunk width (supports zero-shock progressive growth)
    vocab_size: int = 8192
    d_vocab: int = 128
    n_vocab_rings: int = 1
    d_ring: int = 256
    n_rings: int = 1
    tie_word_embeddings: bool = True
    final_logit_softcap: float | None = 30.0
    rms_norm_eps: float = 1e-6

    # Depth topology:
    #   Fixed-depth mode: n_core == 0 -> uses n_layers with global_layer_every (default 5:1)
    #   Looped-core mode: n_core > 0  -> Preamble (n_preamble) -> Core (n_core) x n_loops -> Coda (n_coda)
    n_layers: int = 6
    global_layer_every: int = 6  # 5 local : 1 global; final layer is always global
    sliding_window_size: int = 256
    attn_res_num_blocks: int = 3  # Block AttnRes completed blocks
    # Optional explicit per-layer topology overrides (populated automatically by grow_depth / unroll_loops)
    layer_block_ids: tuple[int, ...] = ()
    layer_is_global: tuple[bool, ...] = ()

    # Optional Looped Core Depth toggle (config-gated ablation)
    n_preamble: int = 0
    n_core: int = 0
    n_coda: int = 0
    n_loops: int = 1
    max_loop_adapters: int = 4
    trained_loop_passes: int = 1
    loop_extrap_decay: float = 0.80
    loop_extrap_norm_cap: float = 1.05
    loop_extrap_replace_hist: bool = True
    loop_extrap_skip_step_bias: bool = True
    use_value_residual: bool = False

    # Hybrid Attention geometry (growable via n_head_groups)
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
    global_partial_rotary_factor: float = 0.25  # First 25% rotated, trailing 75% NoPE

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

    # Separable Conditional Memory (Engram Banks)
    use_engram: bool = True
    engram_sites: tuple[int, ...] = (0, 2)  # layer/block indices where Engram banks inject
    engram_banks: tuple[EngramBankConfig, ...] = field(default_factory=default_engram_banks)

    # Cross-KV Multi-Token Prediction (MTP) Drafter (config-gated)
    use_mtp: bool = False
    mtp_dim: int = 128
    mtp_depth: int = 2
    mtp_num_heads: int = 4
    mtp_num_kv_heads: int = 2
    mtp_head_dim: int = 32
    mtp_intermediate_dim: int = 256
    mtp_sliding_window_size: int = 64
    mtp_loss_weight: float = 0.3
    mtp_use_clustered_head: bool = False
    mtp_num_clusters: int = 64
    mtp_cluster_top_k: int = 8

    # Hierarchical Multi-Block Future Latent Predictor + Isotropic Regularizer (zero inference cost)
    use_latent_head: bool = False
    latent_dim: int = 128
    latent_hidden_dim: int = 256
    latent_depth: int = 2
    latent_horizons: tuple[tuple[int, int], ...] = ((1, 5), (5, 13), (13, 21))
    latent_ema_decay: float = 0.996
    latent_loss_weight: float = 0.15
    latent_reg_weight: float = 0.01
    latent_reg_knots: int = 17
    latent_reg_projections: int = 128

    # Sequence & Optimizer defaults (Muon + AdamW + WSD)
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
        if self.n_heads_per_group % self.n_kv_heads_per_group != 0:
            raise ValueError("n_heads_per_group must be divisible by n_kv_heads_per_group")
        if self.n_heads_per_group % self.global_kv_heads_per_group != 0:
            raise ValueError("n_heads_per_group must be divisible by global_kv_heads_per_group")
        if self.mlp_mode == "quat_gp":
            if self.moe_intermediate_dim % 4 != 0:
                raise ValueError("moe_intermediate_dim must be divisible by 4 for quat_gp")
            if self.use_shared_expert and self.shared_intermediate_dim % 4 != 0:
                raise ValueError("shared_intermediate_dim must be divisible by 4 for quat_gp")
        if self.mlp_mode not in ("quat_gp", "swiglu"):
            raise ValueError(f"Unsupported mlp_mode={self.mlp_mode!r}")
        if self.moe_dispatch not in ("ragged_dot", "dense_einsum"):
            raise ValueError(f"Unsupported moe_dispatch={self.moe_dispatch!r}")
        if not (1 <= self.num_experts_per_tok <= self.num_experts):
            raise ValueError("num_experts_per_tok must be in [1, num_experts]")
        if self.n_core > 0 and self.n_loops < 1:
            raise ValueError("n_loops must be >= 1 when n_core > 0")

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
    def is_looped(self) -> bool:
        return self.n_core > 0

    @property
    def unique_layer_count(self) -> int:
        if self.is_looped:
            return self.n_preamble + self.n_core + self.n_coda
        return self.n_layers

    def effective_layer_count(self, n_loops: int | None = None) -> int:
        if not self.is_looped:
            return self.n_layers
        r = self.n_loops if n_loops is None else n_loops
        return self.n_preamble + self.n_core * r + self.n_coda

    def is_global_fixed_layer(self, layer_idx: int) -> bool:
        if self.layer_is_global:
            return bool(self.layer_is_global[layer_idx])
        if layer_idx == self.n_layers - 1:
            return True
        return (layer_idx + 1) % self.global_layer_every == 0

    def resolved_fixed_block_ids(self) -> tuple[int, ...]:
        if self.layer_block_ids:
            return self.layer_block_ids
        n_blocks = max(1, min(self.attn_res_num_blocks, self.n_layers))
        return tuple((i * n_blocks) // self.n_layers for i in range(self.n_layers))

    def is_global_looped_layer(self, section: str, local_idx: int) -> bool:
        if section == "preamble":
            return False
        if section == "core":
            return local_idx == self.n_core - 1
        if section == "coda":
            return local_idx == self.n_coda - 1
        raise ValueError(f"Unknown looped section {section!r}")

    @classmethod
    def tiny(
        cls,
        *,
        looped: bool = False,
        use_engram: bool = True,
        use_mtp: bool = False,
        use_latent_head: bool = False,
    ) -> ArchV1Config:
        """Fast CPU-friendly config for unit tests, parity checks, and local smoke runs."""
        banks = default_engram_banks(hot_buckets=256, cold_buckets=512, d_head=8)
        return cls(
            run_name="arch-v1-tiny",
            vocab_size=256,
            d_vocab=32,
            n_vocab_rings=1,
            d_ring=64,
            n_rings=1,
            n_layers=6,
            global_layer_every=3,
            sliding_window_size=16,
            attn_res_num_blocks=3,
            n_preamble=1 if looped else 0,
            n_core=2 if looped else 0,
            n_coda=1 if looped else 0,
            n_loops=2 if looped else 1,
            trained_loop_passes=2 if looped else 1,
            use_value_residual=looped,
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
            engram_sites=(0, 2) if not looped else (0, 1),
            engram_banks=banks if use_engram else (),
            use_mtp=use_mtp,
            mtp_dim=64,
            mtp_depth=2,
            mtp_num_heads=4,
            mtp_num_kv_heads=2,
            mtp_head_dim=16,
            mtp_intermediate_dim=64,
            mtp_sliding_window_size=16,
            mtp_num_clusters=16,
            mtp_cluster_top_k=4,
            use_latent_head=use_latent_head,
            latent_dim=48,
            latent_hidden_dim=96,
            latent_depth=1,
            latent_horizons=((1, 3), (3, 6)),
            latent_reg_projections=32,
            max_seq_len=64,
            warmup_steps=4,
            decay_steps=4,
            max_steps=20,
        )
