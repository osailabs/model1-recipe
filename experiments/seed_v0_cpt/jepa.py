"""Separable Multi-Span EMA-JEPA + Latent Dynamics Head with SafeTensors I/O.

Preserves exact weight-key and mathematical parity with `jepa_head.safetensors` (`2.73M` params):
  - Multi-block future latent predictor (`block_spans=((1,5), (5,13), (13,21))`) with EMA targets
  - 17-knot FP32 Isotropic Gaussian characteristic-function regularizer (anti-collapse)
  - Action-conditioned causal AdaLN-Zero forward latent predictor
  - Shared local/goal latent-intent actor with hybrid continuous + strided discrete supervision
"""

from __future__ import annotations

import copy
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.seed_v0_cpt.kernels import chunked_linear_ce, sigreg_char_fn
from experiments.seed_v0_cpt.model import SeedV0Model


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale) + shift


class IsotropicGaussianReg(nn.Module):
    """17-knot FP32 characteristic-function regularizer against isotropic N(0, I)."""

    def __init__(self, knots: int = 17, num_proj: int = 256, min_group_samples: int = 128) -> None:
        super().__init__()
        self.num_proj = int(num_proj)
        self.min_group_samples = int(min_group_samples)
        t = torch.linspace(0.0, 3.0, knots, dtype=torch.float32)
        dt = 3.0 / float(knots - 1)
        weights = torch.full((knots,), 2.0 * dt, dtype=torch.float32)
        weights[0] = dt
        weights[-1] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z32 = z.float()
        if z32.ndim == 3:
            b, t_len, d = z32.shape
            g_t = max(1, min(t_len, (self.min_group_samples + b - 1) // max(1, b)))
            n_groups = max(1, t_len // g_t)
            use_t = n_groups * g_t
            proj32 = (
                z32[:, :use_t, :]
                .reshape(b, n_groups, g_t, d)
                .permute(1, 0, 2, 3)
                .reshape(n_groups, b * g_t, d)
            )
        elif z32.ndim == 2:
            proj32 = z32.unsqueeze(0)
        else:
            raise ValueError(f"Expected 2D or 3D tensor, got {tuple(z.shape)}")

        directions = torch.randn(proj32.size(-1), self.num_proj, device=proj32.device, dtype=torch.float32)
        directions = directions / directions.norm(p=2, dim=0).clamp_min(1e-8)
        u = proj32 @ directions
        return sigreg_char_fn(u, self.t, self.phi, self.weights)


class _CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int = 4, dim_head: int = 48) -> None:
        super().__init__()
        inner = heads * dim_head
        self.heads = heads
        self.dim_head = dim_head
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, 3 * inner, bias=False)
        self.to_out: nn.Module = nn.Linear(inner, dim, bias=False) if inner != dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        qkv = self.to_qkv(self.norm(x)).chunk(3, dim=-1)
        q, k, v = (u.view(b, t, self.heads, self.dim_head).transpose(1, 2) for u in qkv)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.to_out(y.transpose(1, 2).contiguous().view(b, t, -1))


class _AdaLNConditionalBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 4, dim_head: int = 48, mlp_mult: int = 2) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = _CausalSelfAttention(dim, heads=heads, dim_head=dim_head)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_mult), nn.GELU(), nn.Linear(dim * mlp_mult, dim)
        )
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        s_a, sc_a, g_a, s_m, sc_m, g_m = self.modulation(cond).chunk(6, dim=-1)
        x = x + g_a * self.attn(_modulate(self.norm1(x), s_a, sc_a))
        x = x + g_m * self.mlp(_modulate(self.norm2(x), s_m, sc_m))
        return x


class CausalLatentPredictor(nn.Module):
    def __init__(
        self, d_jepa: int = 192, d_act: int = 128, depth: int = 2, heads: int = 4, predict_residual: bool = True
    ) -> None:
        super().__init__()
        self.predict_residual = bool(predict_residual)
        self.cond_proj = nn.Sequential(
            nn.Linear(d_act, d_jepa), nn.SiLU(), nn.Linear(d_jepa, d_jepa)
        )
        self.blocks = nn.ModuleList(
            [_AdaLNConditionalBlock(d_jepa, heads=heads, dim_head=d_jepa // heads, mlp_mult=2) for _ in range(depth)]
        )
        self.out_norm = nn.LayerNorm(d_jepa)
        self.out_proj = nn.Linear(d_jepa, d_jepa)

    def forward(self, z: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        cond = self.cond_proj(act_emb)
        h = z
        for blk in self.blocks:
            h = blk(h, cond)
        delta = self.out_proj(self.out_norm(h))
        return (z + delta) if self.predict_residual else delta


class MultiBlockFuturePredictor(nn.Module):
    def __init__(
        self, d_jepa: int = 192, n_blocks: int = 3, hidden_dim: int = 384, depth: int = 2
    ) -> None:
        super().__init__()
        self.d_jepa = int(d_jepa)
        self.n_blocks = int(n_blocks)
        self.block_queries = nn.Parameter(torch.randn(n_blocks, d_jepa) * 0.02)
        self.in_norm = nn.LayerNorm(d_jepa)
        self.mod_layers = nn.ModuleList()
        self.ffn_layers = nn.ModuleList()
        for _ in range(depth):
            mod = nn.Sequential(nn.SiLU(), nn.Linear(d_jepa, 3 * d_jepa))
            nn.init.zeros_(mod[-1].weight)
            nn.init.zeros_(mod[-1].bias)
            self.mod_layers.append(mod)
            self.ffn_layers.append(
                nn.Sequential(
                    nn.LayerNorm(d_jepa, elementwise_affine=False, eps=1e-6),
                    nn.Linear(d_jepa, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, d_jepa),
                )
            )
        self.out_norm = nn.LayerNorm(d_jepa)
        self.out_proj = nn.Linear(d_jepa, d_jepa)

    def forward_block(
        self, z_ctx: torch.Tensor, block_idx: int, *, z_normed: torch.Tensor | None = None
    ) -> torch.Tensor:
        q = self.block_queries[block_idx].to(dtype=z_ctx.dtype)
        q_exp = q.view(*([1] * (z_ctx.ndim - 1)), self.d_jepa)
        h = (self.in_norm(z_ctx) if z_normed is None else z_normed) + q_exp
        for mod, ffn in zip(self.mod_layers, self.ffn_layers, strict=False):
            shift, scale, gate = mod(q_exp).chunk(3, dim=-1)
            h = h + gate * ffn(_modulate(h, shift, scale))
        return z_ctx + self.out_proj(self.out_norm(h))

    def forward_all(self, z_ctx: torch.Tensor) -> list[torch.Tensor]:
        z_normed = self.in_norm(z_ctx)
        return [self.forward_block(z_ctx, k, z_normed=z_normed) for k in range(self.n_blocks)]


if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable"):
    # Work around PyTorch 2.14 / Triton 3.8 Blackwell sm_120 Inductor backward reduction
    # corruption when reducing `(B, T, d_jepa)` -> `(1, 1, d_jepa)` across 3 shared block queries.
    MultiBlockFuturePredictor.forward_all = torch.compiler.disable(  # type: ignore[method-assign]
        MultiBlockFuturePredictor.forward_all
    )


class LatentIntentActor(nn.Module):
    def __init__(
        self,
        d_jepa: int = 192,
        d_act: int = 128,
        d_vocab: int = 256,
        hidden_dim: int = 512,
        depth: int = 2,
        enable_discrete: bool = True,
        min_log_std: float = -5.0,
        max_log_std: float = 2.0,
    ) -> None:
        super().__init__()
        self.min_log_std = float(min_log_std)
        self.max_log_std = float(max_log_std)
        in_dim = 3 * d_jepa + d_act
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()]
        for _ in range(max(0, depth - 1)):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()])
        self.trunk = nn.Sequential(*layers)
        self.cont_head = nn.Linear(hidden_dim, 2 * d_act)
        self.disc_head: nn.Linear | None = nn.Linear(hidden_dim, d_vocab) if enable_discrete else None

    def forward(
        self, z: torch.Tensor, intent: torch.Tensor, prev_act_emb: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        feats = torch.cat([z, intent, z * intent, prev_act_emb], dim=-1)
        h = self.trunk(feats)
        mean, log_std = self.cont_head(h).chunk(2, dim=-1)
        log_std = log_std.clamp(self.min_log_std, self.max_log_std)
        h_disc = self.disc_head(h) if self.disc_head is not None else None
        return mean, log_std, h_disc


@dataclass
class MultiSpanJepaConfig:
    d_model: int = 256
    d_vocab: int = 256
    d_jepa: int = 192
    d_act: int = 128
    block_spans: tuple[tuple[int, int], ...] = ((1, 5), (5, 13), (13, 21))
    block_hidden: int = 384
    block_depth: int = 2
    goal_block_idx: int = 1
    use_ema_target: bool = True
    ema_tau: float = 0.996
    predictor_depth: int = 2
    predictor_heads: int = 4
    actor_hidden: int = 512
    actor_depth: int = 2
    goal_horizon: int = 8
    intent_mode: str = "goal_displacement"
    action_mode: str = "hybrid"
    discrete_stride: int = 2
    sigreg_knots: int = 17
    sigreg_num_proj: int = 256
    w_jepa_total: float = 0.4
    w_block: float = 1.5
    w_forward: float = 0.5
    w_sigreg: float = 0.015
    w_local: float = 0.1
    w_goal: float = 0.05
    w_disc_scale: float = 0.25
    use_plan_bridge: bool = False
    plan_n_rings: int = 1
    plan_d_ring: int = 256
    plan_multi_horizon: bool = False

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> MultiSpanJepaConfig:
        d = dict(raw)
        if "block_spans" in d:
            d["block_spans"] = tuple((int(a), int(b)) for a, b in d["block_spans"])
        valid = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in valid})


def pool_future_blocks(
    z_tgt: torch.Tensor, block_spans: Sequence[tuple[int, int]], m_len: int
) -> list[torch.Tensor]:
    b, t_len, d = z_tgt.shape
    csum = torch.zeros((b, t_len + 1, d), device=z_tgt.device, dtype=torch.float32)
    csum[:, 1:, :] = torch.cumsum(z_tgt.float(), dim=1)
    idx_base = torch.arange(m_len, device=z_tgt.device, dtype=torch.long)
    pooled: list[torch.Tensor] = []
    for s_off, e_off in block_spans:
        s_idx = (idx_base + int(s_off)).clamp_max(t_len - 1)
        e_idx = (idx_base + int(e_off)).clamp_max(t_len)
        width = (e_idx - s_idx).clamp_min(1).to(torch.float32).view(1, m_len, 1)
        pooled.append(((csum[:, e_idx, :] - csum[:, s_idx, :]) / width).to(dtype=z_tgt.dtype))
    return pooled


class MultiSpanJepaHead(nn.Module):
    """Training-time multi-span EMA-JEPA + latent-intent auxiliary head (0 inference overhead)."""

    def __init__(self, cfg: MultiSpanJepaConfig) -> None:
        super().__init__()
        self.cfg = copy.deepcopy(cfg)
        self.state_proj = nn.Sequential(
            nn.LayerNorm(cfg.d_model),
            nn.Linear(cfg.d_model, cfg.d_jepa),
            nn.GELU(),
            nn.Linear(cfg.d_jepa, cfg.d_jepa),
        )
        if cfg.use_ema_target:
            self.target_proj: nn.Module | None = copy.deepcopy(self.state_proj)
            for p in self.target_proj.parameters():
                p.requires_grad_(False)
        else:
            self.target_proj = None

        self.action_enc = nn.Sequential(
            nn.LayerNorm(cfg.d_model),
            nn.Linear(cfg.d_model, cfg.d_act),
            nn.SiLU(),
            nn.Linear(cfg.d_act, cfg.d_act),
        )
        self.bos_act_emb = nn.Parameter(torch.zeros(1, 1, cfg.d_act))
        self.block_predictor = MultiBlockFuturePredictor(
            d_jepa=cfg.d_jepa,
            n_blocks=len(cfg.block_spans),
            hidden_dim=cfg.block_hidden,
            depth=cfg.block_depth,
        )
        self.predictor = CausalLatentPredictor(
            d_jepa=cfg.d_jepa,
            d_act=cfg.d_act,
            depth=cfg.predictor_depth,
            heads=cfg.predictor_heads,
            predict_residual=True,
        )
        self.actor = LatentIntentActor(
            d_jepa=cfg.d_jepa,
            d_act=cfg.d_act,
            d_vocab=cfg.d_vocab,
            hidden_dim=cfg.actor_hidden,
            depth=cfg.actor_depth,
            enable_discrete=(cfg.action_mode in ("discrete", "hybrid")),
        )
        self.sigreg = IsotropicGaussianReg(knots=cfg.sigreg_knots, num_proj=cfg.sigreg_num_proj)
        self.plan_norm: nn.LayerNorm | None = None
        self.plan_proj: nn.Linear | None = None
        self.plan_alphas: nn.ParameterList | None = None
        if cfg.use_plan_bridge:
            self.attach_plan_bridge_(
                n_rings=cfg.plan_n_rings,
                d_ring=cfg.plan_d_ring,
                multi_horizon=cfg.plan_multi_horizon,
            )

    def attach_plan_bridge_(
        self, n_rings: int, d_ring: int, *, multi_horizon: bool = False
    ) -> bool:
        """Attach zero-shock strictly-causal JEPA -> Core-Loop feedback bridge (`0.0` Step-0 drift)."""
        if self.plan_proj is not None:
            return False
        dev = next(self.state_proj.parameters()).device
        dt = next(self.state_proj.parameters()).dtype
        use_mh = bool(multi_horizon) and (self.block_predictor.n_blocks >= 2)
        d_in = 2 * self.cfg.d_jepa if use_mh else self.cfg.d_jepa
        d_out = int(n_rings) * int(d_ring)
        self.plan_norm = nn.LayerNorm(d_in).to(device=dev, dtype=dt)
        self.plan_proj = nn.Linear(d_in, d_out, bias=False).to(device=dev, dtype=dt)
        nn.init.normal_(self.plan_proj.weight, std=0.02 / (2.0**0.5))
        self.plan_alphas = nn.ParameterList(
            [nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32)) for _ in range(int(n_rings))]
        )
        self.cfg.use_plan_bridge = True
        self.cfg.plan_n_rings = int(n_rings)
        self.cfg.plan_d_ring = int(d_ring)
        self.cfg.plan_multi_horizon = use_mh
        return True

    def plan_bridge_named_parameters(self) -> list[tuple[str, nn.Parameter]]:
        return [
            (n, p)
            for n, p in self.named_parameters()
            if p.requires_grad and n.startswith(("plan_norm.", "plan_proj.", "plan_alphas."))
        ]

    def non_plan_bridge_parameters(self) -> list[nn.Parameter]:
        return [
            p
            for n, p in self.named_parameters()
            if p.requires_grad and not n.startswith(("plan_norm.", "plan_proj.", "plan_alphas."))
        ]

    def compute_loop_plan_delta(self, partial: torch.Tensor) -> torch.Tensor:
        """Compute strictly-causal predicted future semantic displacement `[B, T, d_model]` for loops `r >= 1`.

        Detaches the upstream JEPA encoder/block predictor so CE gradients train the bridge projection
        and ring gates without corrupting the EMA-JEPA semantic manifold (also avoids Inductor sm_120
        broadcast-reduction issues over `block_queries`).
        """
        if self.plan_proj is None or self.plan_norm is None or self.plan_alphas is None:
            return torch.zeros_like(partial)
        with torch.no_grad():
            z = self.encode_states(partial)
            if self.cfg.plan_multi_horizon and self.block_predictor.n_blocks >= 2:
                z_normed = self.block_predictor.in_norm(z)
                zp0 = self.block_predictor.forward_block(z, 0, z_normed=z_normed)
                zp1 = self.block_predictor.forward_block(z, 1, z_normed=z_normed)
                dz = torch.cat([zp0 - z, zp1 - z], dim=-1).detach()
            else:
                b_idx = min(max(0, int(self.cfg.goal_block_idx)), self.block_predictor.n_blocks - 1)
                z_plan = self.block_predictor.forward_block(z, b_idx)
                dz = (z_plan - z).detach()
        delta = self.plan_proj(self.plan_norm(dz.to(self.plan_proj.weight.dtype)))
        n_r = len(self.plan_alphas)
        if n_r == 1:
            return delta * torch.tanh(self.plan_alphas[0]).to(delta.dtype)
        b_sz, t_len, _ = delta.shape
        gates = torch.tanh(torch.cat(list(self.plan_alphas), dim=0)).to(delta.dtype)
        return (delta.view(b_sz, t_len, n_r, self.cfg.plan_d_ring) * gates.view(1, 1, n_r, 1)).reshape(
            b_sz, t_len, -1
        )

    @torch.no_grad()
    def ema_update_(self, tau: float | None = None) -> None:
        if self.target_proj is None:
            return
        t_val = float(self.cfg.ema_tau if tau is None else tau)
        for p_t, p_s in zip(self.target_proj.parameters(), self.state_proj.parameters(), strict=False):
            p_t.data.mul_(t_val).add_(p_s.data, alpha=1.0 - t_val)

    @staticmethod
    @torch.no_grad()
    def _expand_proj_input_(seq: nn.Sequential, old_d: int, new_d: int) -> None:
        """Zero-padded input width expansion for `[LayerNorm(d), Linear(d, h), ...]`."""
        ln = seq[0]
        lin = seq[1]
        assert isinstance(ln, nn.LayerNorm) and isinstance(lin, nn.Linear)
        dev, dt = lin.weight.device, lin.weight.dtype
        new_ln = nn.LayerNorm(new_d, eps=ln.eps, elementwise_affine=ln.elementwise_affine).to(
            device=dev, dtype=ln.weight.dtype if ln.weight is not None else dt
        )
        if ln.weight is not None and new_ln.weight is not None:
            new_ln.weight.data[:old_d].copy_(ln.weight.data)
            new_ln.weight.data[old_d:].fill_(1.0)
        if ln.bias is not None and new_ln.bias is not None:
            new_ln.bias.data[:old_d].copy_(ln.bias.data)
            new_ln.bias.data[old_d:].zero_()
        new_lin = nn.Linear(new_d, lin.out_features, bias=(lin.bias is not None)).to(
            device=dev, dtype=dt
        )
        new_lin.weight.data[:, :old_d].copy_(lin.weight.data)
        new_lin.weight.data[:, old_d:].zero_()
        if lin.bias is not None and new_lin.bias is not None:
            new_lin.bias.data.copy_(lin.bias.data)
        seq[0] = new_ln
        seq[1] = new_lin

    @torch.no_grad()
    def grow_d_model_(self, new_d_model: int) -> bool:
        """Zero-padded input expansion when trunk `d_model` grows (preserves `d_jepa` space)."""
        old_d = int(self.cfg.d_model)
        if new_d_model <= old_d:
            return False
        assert isinstance(self.state_proj, nn.Sequential)
        assert isinstance(self.action_enc, nn.Sequential)
        self._expand_proj_input_(self.state_proj, old_d, new_d_model)
        self._expand_proj_input_(self.action_enc, old_d, new_d_model)
        if self.target_proj is not None:
            assert isinstance(self.target_proj, nn.Sequential)
            self._expand_proj_input_(self.target_proj, old_d, new_d_model)
            for p in self.target_proj.parameters():
                p.requires_grad_(False)
        self.cfg.d_model = int(new_d_model)
        return True

    @staticmethod
    def _gaussian_nll(mean: torch.Tensor, log_std: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        m32, ls32, t32 = mean.float(), log_std.float(), target.float()
        return 0.5 * ((t32 - m32).square() * torch.exp(-2.0 * ls32) + 2.0 * ls32).mean(dim=-1)

    def compute_jepa_losses(
        self,
        model: SeedV0Model,
        idx: torch.Tensor,
        targets: torch.Tensor,
        trunk_hidden: torch.Tensor,
        *,
        use_fp8_lm_head: bool = False,
        return_stats: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        cfg = self.cfg
        z = self.state_proj(trunk_hidden)
        t_len = z.size(1)

        max_end = max(e for _, e in cfg.block_spans)
        m_blk = max(1, t_len - max_end) if t_len > max_end else max(1, t_len - 2)
        with torch.no_grad():
            z_tgt = (
                self.target_proj(trunk_hidden.detach())
                if self.target_proj is not None
                else self.state_proj(trunk_hidden.detach())
            )
            blk_targets = pool_future_blocks(z_tgt, cfg.block_spans, m_blk)

        blk_preds = self.block_predictor.forward_all(z[:, :m_blk])
        loss_block = torch.stack(
            [
                F.smooth_l1_loss(
                    F.layer_norm(yp.float(), (cfg.d_jepa,)),
                    F.layer_norm(yt.detach().float(), (cfg.d_jepa,)),
                )
                for yp, yt in zip(blk_preds, blk_targets, strict=False)
            ]
        ).mean()

        with torch.no_grad():
            cur_tok_emb = model._embed_tokens(idx).detach()
            safe_targets = targets.clamp(0, model.vocab_size - 1)
            tgt_tok_emb = model._embed_tokens(safe_targets).detach()
        act_prev = self.action_enc(cur_tok_emb)
        act_curr = self.action_enc(tgt_tok_emb)

        z_pred = self.predictor(z[:, :-1], act_curr[:, :-1])
        loss_fwd = (z_pred.float() - z[:, 1:].float()).square().mean()
        loss_sigreg = self.sigreg(z)

        g_idx = min(max(0, int(cfg.goal_block_idx)), len(blk_targets) - 1)
        g_tgt = blk_targets[g_idx]
        m_len = min(t_len - 1, g_tgt.size(1))
        z_cur = z[:, :m_len]
        m_local = z[:, 1 : m_len + 1] - z_cur
        m_goal = g_tgt[:, :m_len].detach() - z_cur
        if cfg.intent_mode == "waypoint":
            m_goal = m_goal / float(max(1, cfg.goal_horizon))

        prev_a = act_prev[:, :m_len]
        tgt_a_cont = act_curr[:, :m_len].detach()
        tgt_toks = targets[:, :m_len]

        b = z_cur.size(0)
        mean_p, log_std_p, h_disc_p = self.actor(
            torch.cat([z_cur, z_cur], dim=0),
            torch.cat([m_local, m_goal], dim=0),
            torch.cat([prev_a, prev_a], dim=0),
        )

        loss_local_cont = z.new_zeros((), dtype=torch.float32)
        loss_goal_cont = z.new_zeros((), dtype=torch.float32)
        if cfg.action_mode in ("continuous", "hybrid"):
            loss_local_cont = self._gaussian_nll(mean_p[:b], log_std_p[:b], tgt_a_cont).mean()
            loss_goal_cont = self._gaussian_nll(mean_p[b:], log_std_p[b:], tgt_a_cont).mean()

        loss_local_disc = z.new_zeros((), dtype=torch.float32)
        loss_goal_disc = z.new_zeros((), dtype=torch.float32)
        if cfg.action_mode in ("discrete", "hybrid") and h_disc_p is not None:
            stride = max(1, int(cfg.discrete_stride))
            w_lm_det = model._lm_head_weight().detach()
            y_s = tgt_toks[:, ::stride].contiguous()
            loss_local_disc = chunked_linear_ce(
                h_disc_p[:b, ::stride, :].contiguous(), w_lm_det, y_s, use_fp8=use_fp8_lm_head
            ).float()
            loss_goal_disc = chunked_linear_ce(
                h_disc_p[b:, ::stride, :].contiguous(), w_lm_det, y_s, use_fp8=use_fp8_lm_head
            ).float()

        disc_s = float(cfg.w_disc_scale) if cfg.action_mode == "hybrid" else 1.0
        loss_local = loss_local_cont + disc_s * loss_local_disc
        loss_goal = loss_goal_cont + disc_s * loss_goal_disc
        jepa_raw = (
            float(cfg.w_block) * loss_block
            + float(cfg.w_forward) * loss_fwd
            + float(cfg.w_sigreg) * loss_sigreg
            + float(cfg.w_local) * loss_local
            + float(cfg.w_goal) * loss_goal
        )
        jepa_weighted = float(cfg.w_jepa_total) * jepa_raw
        if not return_stats:
            return jepa_weighted, {}
        return jepa_weighted, {
            "jepa_loss": float(jepa_weighted.detach().item()),
            "block_sl1": float(loss_block.detach().item()),
            "fwd_mse": float(loss_fwd.detach().item()),
            "sigreg": float(loss_sigreg.detach().item()),
            "local_loss": float(loss_local.detach().item()),
            "goal_loss": float(loss_goal.detach().item()),
        }

    # --- Active JEPA-Native Inference: Self-Planned Decoding, Goal Steering & Guarded Reranking ---

    def encode_states(self, trunk_hidden: torch.Tensor) -> torch.Tensor:
        """Project trunk hidden representations `[..., d_model]` into JEPA state space `[..., d_jepa]`."""
        return self.state_proj(trunk_hidden)

    def encode_actions(self, tok_embeds: torch.Tensor) -> torch.Tensor:
        """Project token embeddings `[..., d_model]` into JEPA action space `[..., d_act]`."""
        return self.action_enc(tok_embeds)

    def _plan_intent(self, z_cur: torch.Tensor, z_plan: torch.Tensor) -> torch.Tensor:
        intent = z_plan - z_cur
        if self.cfg.intent_mode == "waypoint":
            intent = intent / float(max(1, self.cfg.goal_horizon))
        return intent

    @torch.no_grad()
    def self_planned_sequence_hidden(
        self,
        model: SeedV0Model,
        idx: torch.Tensor,
        *,
        n_loops: int = 3,
        blend_alpha: float = 0.25,
        plan_block_idx: int | None = None,
        enable_ple: bool = True,
    ) -> torch.Tensor:
        """Strictly causal `[B, T, d_vocab]` JEPA-planned blended pre-`lm_head` hidden for fast BPB eval.

        Because `lm_head` is bias-free linear, `((1 - a) * h_vocab + a * h_disc) @ W_lm^T` is
        algebraically identical to blending logits while remaining compatible with zero-HBM Cut CE.
        """
        h_vocab, partial = model.run_trunk(idx, n_loops=n_loops, enable_ple=enable_ple)
        a = float(blend_alpha)
        if self.actor.disc_head is None or a <= 0.0:
            return h_vocab
        z = self.encode_states(partial)
        b_idx = self.cfg.goal_block_idx if plan_block_idx is None else int(plan_block_idx)
        b_idx = min(max(0, b_idx), self.block_predictor.n_blocks - 1)
        z_plan = self.block_predictor.forward_block(z, b_idx)
        m_plan = self._plan_intent(z, z_plan)
        prev_a = self.encode_actions(model._embed_tokens(idx))
        _, _, h_disc = self.actor(z, m_plan, prev_a)
        assert h_disc is not None
        return (1.0 - a) * h_vocab + a * h_disc.to(dtype=h_vocab.dtype)

    @torch.no_grad()
    def self_planned_logits(
        self,
        model: SeedV0Model,
        idx: torch.Tensor,
        *,
        n_loops: int = 3,
        blend_alpha: float = 0.25,
        plan_block_idx: int | None = None,
        enable_ple: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Goal-free hierarchical JEPA decoding: plan future semantic block -> execute next token.

        Returns `(logits [B, V], planned_goal_latent [B, d_jepa])` with zero external goal required.
        """
        h_vocab, partial = model.run_trunk(idx, n_loops=n_loops, enable_ple=enable_ple)
        w_lm = model._lm_head_weight()
        base_lg = F.linear(h_vocab[:, -1], w_lm.to(h_vocab.dtype)).float()
        z_last = self.encode_states(partial[:, -1:])
        b_idx = self.cfg.goal_block_idx if plan_block_idx is None else int(plan_block_idx)
        b_idx = min(max(0, b_idx), self.block_predictor.n_blocks - 1)
        z_plan = self.block_predictor.forward_block(z_last, b_idx)
        a = float(blend_alpha)
        if self.actor.disc_head is None or a <= 0.0:
            return base_lg, z_plan[:, 0]
        m_plan = self._plan_intent(z_last, z_plan)
        prev_a = self.encode_actions(model._embed_tokens(idx[:, -1:]))
        _, _, h_disc = self.actor(z_last, m_plan, prev_a)
        assert h_disc is not None
        plan_lg = F.linear(h_disc[:, 0], w_lm.to(h_disc.dtype)).float()
        return (1.0 - a) * base_lg + a * plan_lg, z_plan[:, 0]

    @torch.no_grad()
    def direct_goal_logits(
        self,
        model: SeedV0Model,
        idx: torch.Tensor,
        goal_latent: torch.Tensor,
        *,
        n_loops: int = 3,
        blend_alpha: float = 0.35,
        enable_ple: bool = True,
    ) -> torch.Tensor:
        """Search-free goal-conditioned next-token logits `[B, V]` given an explicit target latent."""
        h_vocab, partial = model.run_trunk(idx, n_loops=n_loops, enable_ple=enable_ple)
        w_lm = model._lm_head_weight()
        base_lg = F.linear(h_vocab[:, -1], w_lm.to(h_vocab.dtype)).float()
        a = float(blend_alpha)
        if self.actor.disc_head is None or a <= 0.0:
            return base_lg
        z_last = self.encode_states(partial[:, -1:])
        z_goal = goal_latent.view(z_last.size(0), 1, -1).to(device=z_last.device, dtype=z_last.dtype)
        m_goal = self._plan_intent(z_last, z_goal)
        prev_a = self.encode_actions(model._embed_tokens(idx[:, -1:]))
        _, _, h_disc = self.actor(z_last, m_goal, prev_a)
        assert h_disc is not None
        goal_lg = F.linear(h_disc[:, 0], w_lm.to(h_disc.dtype)).float()
        return (1.0 - a) * base_lg + a * goal_lg

    @torch.no_grad()
    def guarded_world_score(
        self,
        model: SeedV0Model,
        candidate_seqs: torch.Tensor,
        prompt_len: int,
        *,
        goal_latent: torch.Tensor | None = None,
        n_loops: int = 3,
        enable_ple: bool = True,
        plan_weight: float = 0.5,
    ) -> torch.Tensor:
        """Score `K` candidate continuations `[K, P+L]` by JEPA forward surprise + self-plan alignment.

        If `goal_latent` is None, automatically predicts the prompt's own future block latent via
        `block_predictor`. Lower score = tighter world-model coherence & plan alignment (ideal for
        best-of-K reranking on math/code/logic).
        """
        t_len = candidate_seqs.size(1)
        if t_len < 2:
            return torch.zeros((candidate_seqs.size(0),), device=candidate_seqs.device, dtype=torch.float32)
        _, partial = model.run_trunk(candidate_seqs, n_loops=n_loops, enable_ple=enable_ple)
        z = self.encode_states(partial)  # [K, T, d_jepa]
        act_curr = self.encode_actions(model._embed_tokens(candidate_seqs[:, 1:]))
        z_pred = self.predictor(z[:, :-1], act_curr)
        start = min(max(0, int(prompt_len) - 1), t_len - 2)
        surprise = (z_pred[:, start:].float() - z[:, start + 1 :].float()).square().mean(dim=(1, 2))
        if goal_latent is None:
            b_idx = min(max(0, int(self.cfg.goal_block_idx)), self.block_predictor.n_blocks - 1)
            zg = self.block_predictor.forward_block(z[:, start : start + 1], b_idx)[:, 0].float()
            comp_mean = z[:, start + 1 :].float().mean(dim=1)
            plan_dist = F.smooth_l1_loss(
                F.layer_norm(comp_mean, (self.cfg.d_jepa,)),
                F.layer_norm(zg, (self.cfg.d_jepa,)),
                reduction="none",
            ).mean(dim=-1)
            return surprise + float(plan_weight) * plan_dist
        zg = goal_latent.view(1, -1).to(device=z.device, dtype=torch.float32)
        goal_dist = (z[:, -1].float() - zg).square().mean(dim=-1)
        return surprise + goal_dist

    def save_safetensors(self, out_dir: str | Path) -> tuple[Path, Path]:
        from safetensors.torch import save_file  # type: ignore[import-not-found]

        dst = Path(out_dir)
        dst.mkdir(parents=True, exist_ok=True)
        wp = dst / "jepa_head.safetensors"
        cp = dst / "jepa_head_config.json"
        sd = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(sd, str(wp))
        cp.write_text(json.dumps(asdict(self.cfg), indent=2) + "\n", encoding="utf-8")
        return wp, cp

    @classmethod
    def load_safetensors(
        cls, ckpt_dir: str | Path, *, device: torch.device | str = "cpu"
    ) -> MultiSpanJepaHead:
        from safetensors.torch import load_file  # type: ignore[import-not-found]

        root = Path(ckpt_dir)
        cfg = MultiSpanJepaConfig.from_dict(
            json.loads((root / "jepa_head_config.json").read_text(encoding="utf-8"))
        )
        head = cls(cfg)
        sd = load_file(str(root / "jepa_head.safetensors"), device="cpu")
        head.load_state_dict(sd, strict=True)
        return head.to(device)
