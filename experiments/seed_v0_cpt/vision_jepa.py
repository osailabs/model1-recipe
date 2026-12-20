"""Native-Resolution Vision Tower connected to the Text Model via Shared EMA-JEPA.

Unifies three complementary multimodal mechanisms around the shared `d_jepa` semantic latent space:
  1. **NativePatchViT (2D Axial RoPE + 2x2 Spatial Merger):**
     Processes arbitrary aspect-ratio images (`H, W` divisible by `patch_size * merge_size`) with
     RMSNorm + SwiGLU + FlashAttention SDPA, compressing 4 neighboring patches into 1 visual token.
  2. **Image-Space I-JEPA (Self-Supervised Visual Pretraining):**
     Masks spatial target blocks, encodes visible context patches online, and predicts stop-grad
     EMA target patch latents in `d_jepa` space with Smooth-L1 + 17-knot Isotropic Gaussian Reg.
  3. **Cross-Modal Vision <-> Text JEPA Bridge + Zero-Shock Visual-to-Trunk Connector:**
     - Bidirectional JEPA predictors (`P_{V->T}` predicts EMA text latents from visual latents;
       `P_{T->V}` predicts EMA visual latents from causal text latents) + contrastive alignment
       anchor + joint isotropic regularization over `cat([z_vis, z_text])` (eliminates modality gap).
     - Ring-isolated `VisualToTrunkConnector` injects merged visual tokens directly into reserved
       `<|vision_patch|>` positions (`id = 65527`) inside `SeedV0Model.run_trunk(...)`, leaving
       pure-text forward passes bit-exact `0.000e+00` unchanged.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.seed_v0_cpt.jepa import IsotropicGaussianReg
from experiments.seed_v0_cpt.kernels import (
    fast_sdpa,
    ring_rmsnorm,
    rope_qk_interleaved,
    swiglu_packed,
)

# Bound cleanly to unused reserved slots in the 64K BPE tokenizer (no vocab resize required!)
VISION_START_ID = 65526
VISION_PATCH_ID = 65527
VISION_END_ID = 65528


@dataclass
class VisionJepaConfig:
    in_channels: int = 3
    patch_size: int = 16
    merge_size: int = 2  # 2x2 spatial patch merger -> 4x visual token compression
    d_vis: int = 384
    n_vis_layers: int = 6
    n_vis_heads: int = 6
    mlp_ratio: float = 4.0
    max_grid_size: int = 64
    # Shared JEPA latent space (matches MultiSpanJepaConfig.d_jepa)
    d_jepa: int = 192
    predictor_depth: int = 2
    predictor_heads: int = 4
    ema_tau: float = 0.996
    mask_ratio: float = 0.50
    sigreg_knots: int = 17
    sigreg_num_proj: int = 256
    # Multimodal loss weights
    w_img_jepa: float = 1.0
    w_v2t_jepa: float = 1.0
    w_t2v_jepa: float = 1.0
    w_align_nce: float = 1.0
    w_joint_sigreg: float = 0.02
    # Ring-isolated trunk connector geometry
    n_rings: int = 1
    d_ring: int = 256
    rms_norm_eps: float = 1e-6

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> VisionJepaConfig:
        valid = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in raw.items() if k in valid})


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ring_rmsnorm(x, self.weight.unsqueeze(0), self.eps)


def _build_2d_axial_cos_sin(
    row_pos: torch.Tensor,
    col_pos: torch.Tensor,
    d_h: int,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute fused 2D axial `(cos, sin)` tables `[N, d_h // 2]` once per patch grid."""
    half = d_h // 2
    assert half % 2 == 0, f"2D axial RoPE requires head_dim divisible by 4, got {d_h}"
    inv_f = 1.0 / (theta ** (torch.arange(0, half, 2, device=row_pos.device, dtype=torch.float32) / half))
    ang_r = torch.outer(row_pos.float(), inv_f)
    ang_c = torch.outer(col_pos.float(), inv_f)
    ang = torch.cat([ang_r, ang_c], dim=-1)
    return torch.cos(ang).contiguous(), torch.sin(ang).contiguous()


class _ViTBlock(nn.Module):
    def __init__(self, d_vis: int, n_heads: int, mlp_ratio: float = 4.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_vis // n_heads
        self.ln1 = _RMSNorm(d_vis, eps=eps)
        self.wqkv = nn.Linear(d_vis, 3 * d_vis, bias=False)
        self.wo = nn.Linear(d_vis, d_vis, bias=False)
        self.ln2 = _RMSNorm(d_vis, eps=eps)
        d_ff = int(round(d_vis * mlp_ratio / 64.0) * 64)
        self.w_gu = nn.Linear(d_vis, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_vis, bias=False)

    def forward(
        self, x: torch.Tensor, cos_2d: torch.Tensor, sin_2d: torch.Tensor
    ) -> torch.Tensor:
        b, n, d = x.shape
        h = self.ln1(x)
        q, k, v = self.wqkv(h).chunk(3, dim=-1)
        q_v = q.view(b, n, self.n_heads, self.d_head).transpose(1, 2)
        k_v = k.view(b, n, self.n_heads, self.d_head).transpose(1, 2)
        q, k = rope_qk_interleaved(q_v, k_v, cos_2d, sin_2d)
        v = v.view(b, n, self.n_heads, self.d_head).transpose(1, 2)
        attn_out = fast_sdpa(q, k, v, is_causal=False).transpose(1, 2).reshape(b, n, d)
        x = x + self.wo(attn_out)

        x = x + self.w_down(swiglu_packed(self.w_gu(self.ln2(x))))
        return x


class NativePatchViT(nn.Module):
    """Native-resolution 2D-RoPE ViT supporting arbitrary aspect ratios and masked I-JEPA."""

    def __init__(self, cfg: VisionJepaConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.patch_embed = nn.Conv2d(
            cfg.in_channels,
            cfg.d_vis,
            kernel_size=cfg.patch_size,
            stride=cfg.patch_size,
            bias=False,
        )
        self.blocks = nn.ModuleList(
            [
                _ViTBlock(cfg.d_vis, cfg.n_vis_heads, cfg.mlp_ratio, eps=cfg.rms_norm_eps)
                for _ in range(cfg.n_vis_layers)
            ]
        )
        self.final_norm = _RMSNorm(cfg.d_vis, eps=cfg.rms_norm_eps)
        m2 = cfg.merge_size * cfg.merge_size
        self.spatial_merger = nn.Sequential(
            _RMSNorm(cfg.d_vis * m2, eps=cfg.rms_norm_eps),
            nn.Linear(cfg.d_vis * m2, cfg.d_vis, bias=False),
            nn.GELU(),
            nn.Linear(cfg.d_vis, cfg.d_vis, bias=False),
        )

    def patchify(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        """Convert `[B, C, H, W]` -> `(patches [B, N, d_vis], row_pos [N], col_pos [N], gh, gw)`."""
        feat = self.patch_embed(images)  # [B, d_vis, gh, gw]
        _b, _d, gh, gw = feat.shape
        patches = feat.flatten(2).transpose(1, 2).contiguous()  # [B, gh*gw, d_vis]
        rows = torch.arange(gh, device=images.device).unsqueeze(1).expand(gh, gw).reshape(-1)
        cols = torch.arange(gw, device=images.device).unsqueeze(0).expand(gh, gw).reshape(-1)
        return patches, rows, cols, gh, gw

    def encode_patches(
        self,
        patches: torch.Tensor,
        row_pos: torch.Tensor,
        col_pos: torch.Tensor,
        *,
        keep_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode full or visible-subset patches `[B, N_keep, d_vis]`."""
        x = patches
        rp, cp = row_pos, col_pos
        if keep_indices is not None:
            x = x.index_select(1, keep_indices)
            rp = rp.index_select(0, keep_indices)
            cp = cp.index_select(0, keep_indices)
        d_head = self.cfg.d_vis // self.cfg.n_vis_heads
        cos_2d, sin_2d = _build_2d_axial_cos_sin(rp, cp, d_head)
        for blk in self.blocks:
            x = blk(x, cos_2d, sin_2d)
        return self.final_norm(x)

    def merge_spatial(self, patch_feats: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
        """Merge `merge_size x merge_size` spatial neighborhoods -> `[B, (gh/m)*(gw/m), d_vis]`."""
        m = self.cfg.merge_size
        if m <= 1:
            return patch_feats
        assert gh % m == 0 and gw % m == 0, f"Patch grid ({gh}x{gw}) must be divisible by merge_size={m}"
        b, _, d = patch_feats.shape
        x = patch_feats.view(b, gh // m, m, gw // m, m, d)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(b, (gh // m) * (gw // m), m * m * d)
        return self.spatial_merger(x)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        """Return `(patch_feats [B, gh*gw, d_vis], merged_feats [B, N_m, d_vis], gh, gw)`."""
        patches, rp, cp, gh, gw = self.patchify(images)
        patch_feats = self.encode_patches(patches, rp, cp)
        merged = self.merge_spatial(patch_feats, gh, gw)
        return patch_feats, merged, gh, gw


class _CrossModalPredictor(nn.Module):
    """Lightweight cross-attention predictor in shared `d_jepa` semantic space."""

    def __init__(self, d_jepa: int, n_heads: int = 4, depth: int = 2) -> None:
        super().__init__()
        self.d_jepa = d_jepa
        self.n_heads = n_heads
        self.d_head = d_jepa // n_heads
        self.q_norms = nn.ModuleList([_RMSNorm(d_jepa) for _ in range(depth)])
        self.kv_norms = nn.ModuleList([_RMSNorm(d_jepa) for _ in range(depth)])
        self.wq = nn.ModuleList([nn.Linear(d_jepa, d_jepa, bias=False) for _ in range(depth)])
        self.wkv = nn.ModuleList([nn.Linear(d_jepa, 2 * d_jepa, bias=False) for _ in range(depth)])
        self.wo = nn.ModuleList([nn.Linear(d_jepa, d_jepa, bias=False) for _ in range(depth)])
        self.ffn_norms = nn.ModuleList([_RMSNorm(d_jepa) for _ in range(depth)])
        self.ffns = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(d_jepa, 2 * d_jepa), nn.GELU(), nn.Linear(2 * d_jepa, d_jepa))
                for _ in range(depth)
            ]
        )
        self.out_norm = _RMSNorm(d_jepa)
        self.out_proj = nn.Linear(d_jepa, d_jepa)

    def forward(self, queries: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        b, n_q, d = queries.shape
        n_k = context.shape[1]
        h = queries
        for i in range(len(self.wq)):
            q = self.wq[i](self.q_norms[i](h)).view(b, n_q, self.n_heads, self.d_head).transpose(1, 2)
            k, v = self.wkv[i](self.kv_norms[i](context)).chunk(2, dim=-1)
            k = k.view(b, n_k, self.n_heads, self.d_head).transpose(1, 2)
            v = v.view(b, n_k, self.n_heads, self.d_head).transpose(1, 2)
            y = fast_sdpa(q, k, v, is_causal=False).transpose(1, 2).reshape(b, n_q, d)
            h = h + self.wo[i](y)
            h = h + self.ffns[i](self.ffn_norms[i](h))
        return self.out_proj(self.out_norm(h))


class VisualToTrunkConnector(nn.Module):
    """Ring-isolated connector projecting `[h_vis, z_vis]` + global `pred_t` into `SeedV0Model` trunk.

    Anti-collapse design:
      - Parameter-free `LayerNorm` on `z_vis` and `pred_t` (no learnable bias to inject soft prompts)
      - Odd `Tanh` nonlinearity (zero mean on symmetric inputs) + direct `z_vis` linear residual skip
      - Per-ring parameter-free `LayerNorm` output scaled by `ring_alphas` (ring 0 clamped `[0.25, 0.70]`)
      - Appends global `pred_t` summary token LAST (adjacent to `<|vision_end|>` and first text token)
    """

    def __init__(self, d_vis: int, d_jepa: int, n_rings: int, d_ring: int) -> None:
        super().__init__()
        self.d_vis = d_vis
        self.d_jepa = d_jepa
        self.d_in = d_vis + d_jepa
        self.n_rings = n_rings
        self.d_ring = d_ring
        self.in_norm = _RMSNorm(self.d_in)
        self.z_norm = nn.LayerNorm(d_jepa, elementwise_affine=False)
        self.pred_norm = nn.LayerNorm(d_jepa, elementwise_affine=False)
        self.proj_rings = nn.ModuleList()
        self.z_skip_rings = nn.ModuleList()
        self.global_rings = nn.ModuleList()
        self.ring_alphas = nn.ParameterList()
        for c in range(n_rings):
            l1 = nn.Linear(self.d_in, d_ring, bias=False)
            l2 = nn.Linear(d_ring, d_ring, bias=False)
            z_sk = nn.Linear(d_jepa, d_ring, bias=False)
            g_pr = nn.Linear(d_jepa, d_ring, bias=False)
            nn.init.normal_(l1.weight, std=0.02)
            nn.init.normal_(l2.weight, std=0.02)
            nn.init.normal_(z_sk.weight, std=1.0 / math.sqrt(float(d_jepa)))
            nn.init.normal_(g_pr.weight, std=1.0 / math.sqrt(float(d_jepa)))
            self.proj_rings.append(nn.Sequential(l1, nn.Tanh(), l2))
            self.z_skip_rings.append(z_sk)
            self.global_rings.append(g_pr)
            self.ring_alphas.append(nn.Parameter(torch.full((1,), 0.40) if c == 0 else torch.zeros(1)))

    def grow_rings_(self, delta_c: int) -> list[tuple[nn.Parameter, str]]:
        dev = self.in_norm.weight.device
        dt = self.in_norm.weight.dtype
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(delta_c):
            proj = nn.Sequential(
                nn.Linear(self.d_in, self.d_ring, bias=False),
                nn.Tanh(),
                nn.Linear(self.d_ring, self.d_ring, bias=False),
            ).to(device=dev, dtype=dt)
            z_sk = nn.Linear(self.d_jepa, self.d_ring, bias=False).to(device=dev, dtype=dt)
            g_pr = nn.Linear(self.d_jepa, self.d_ring, bias=False).to(device=dev, dtype=dt)
            a = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
            self.proj_rings.append(proj)
            self.z_skip_rings.append(z_sk)
            self.global_rings.append(g_pr)
            self.ring_alphas.append(a)
            for p in (*proj.parameters(), z_sk.weight, g_pr.weight):
                added.append((p, "adamw"))
            added.append((a, "gate"))
        self.n_rings += delta_c
        return added

    def forward(
        self,
        h_vis_merged: torch.Tensor,
        z_vis_merged: torch.Tensor,
        pred_t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        z_in = self.z_norm(z_vis_merged.to(h_vis_merged.dtype))
        x = self.in_norm(torch.cat([h_vis_merged, z_in], dim=-1))
        parts: list[torch.Tensor] = []
        for c, (proj, z_sk, g_pr, alpha) in enumerate(
            zip(self.proj_rings, self.z_skip_rings, self.global_rings, self.ring_alphas, strict=True)
        ):
            patch_r = proj(x) + z_sk(z_in)
            patch_r = F.layer_norm(patch_r.float(), (self.d_ring,)).to(x.dtype)
            if pred_t is not None:
                g_tok = g_pr(self.pred_norm(pred_t.to(x.dtype))).unsqueeze(1)
                g_tok = F.layer_norm(g_tok.float(), (self.d_ring,)).to(x.dtype)
                # Place global JEPA summary token LAST, immediately adjacent to <|vision_end|>
                ring_seq = torch.cat([patch_r, g_tok], dim=1)
            else:
                ring_seq = patch_r
            a_eff = alpha.clamp(0.25, 0.70) if c == 0 else alpha
            parts.append(ring_seq * a_eff.to(x.dtype))
        return torch.cat(parts, dim=-1)


def connector_variance_loss(trunk_embeds: torch.Tensor, target_std: float = 0.25) -> torch.Tensor:
    """VICReg inter-image variance hinge preventing connector amplitude collapse."""
    if trunk_embeds.shape[0] < 2:
        return trunk_embeds.new_zeros((), dtype=torch.float32)
    b_std = torch.sqrt(trunk_embeds.float().var(dim=0, unbiased=False) + 1e-4)
    return F.relu(float(target_std) - b_std).mean()


def connector_isometry_loss(
    trunk_embeds: torch.Tensor,
    z_vis_merged: torch.Tensor,
    pred_t: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """Scale-invariant JEPA cosine isometry loss preventing constant soft-prompt collapse.

    Forces the `[B, B]` pairwise cosine geometry of `trunk_embeds` (mean-pooled patches,
    per-patch cross-image slots, and global `pred_t` token) to match the stop-grad
    pre-connector JEPA geometry `(z_vis_merged, pred_t)`.
    Returns `(loss_iso, post_patch_off_diag_cos)`.
    """
    b = trunk_embeds.shape[0]
    if b < 2:
        return trunk_embeds.new_zeros((), dtype=torch.float32), 0.0

    # Spatial patches are `[:, :-1, :]` and global JEPA summary token is `[:, -1, :]`
    patch_post = trunk_embeds[:, :-1, :].float()
    global_post = trunk_embeds[:, -1, :].float()
    patch_pre = z_vis_merged.detach().float()
    global_pre = pred_t.detach().float()

    # 1. Image-level mean-pooled patch cosine matrix [B, B]
    pre_img = F.normalize(patch_pre.mean(dim=1), dim=-1, eps=1e-6)
    post_img = F.normalize(patch_post.mean(dim=1), dim=-1, eps=1e-6)
    s_pre_img = pre_img @ pre_img.t()
    s_post_img = post_img @ post_img.t()
    loss_img = F.mse_loss(s_post_img, s_pre_img)

    # 2. Per-spatial-slot cross-image cosine matrices [N_m, B, B]
    pre_sp = F.normalize(patch_pre.transpose(0, 1), dim=-1, eps=1e-6)
    post_sp = F.normalize(patch_post.transpose(0, 1), dim=-1, eps=1e-6)
    s_pre_sp = torch.bmm(pre_sp, pre_sp.transpose(1, 2))
    s_post_sp = torch.bmm(post_sp, post_sp.transpose(1, 2))
    loss_sp = F.mse_loss(s_post_sp, s_pre_sp)

    # 3. Global pred_t token cosine matrix [B, B]
    pre_g = F.normalize(global_pre, dim=-1, eps=1e-6)
    post_g = F.normalize(global_post, dim=-1, eps=1e-6)
    s_pre_g = pre_g @ pre_g.t()
    s_post_g = post_g @ post_g.t()
    loss_g = F.mse_loss(s_post_g, s_pre_g)

    off = ~torch.eye(b, dtype=torch.bool, device=trunk_embeds.device)
    post_off_cos = float(s_post_img[off].mean().detach().item())
    return loss_img + loss_sp + loss_g, post_off_cos


class VisionJepaBridge(nn.Module):
    """Complete Vision Tower + Shared Image/Text EMA-JEPA Bridge + Ring Trunk Connector."""

    def __init__(self, cfg: VisionJepaConfig) -> None:
        super().__init__()
        self.cfg = copy.deepcopy(cfg)
        self.vision_encoder = NativePatchViT(cfg)
        self.vis_state_proj = nn.Sequential(
            nn.LayerNorm(cfg.d_vis),
            nn.Linear(cfg.d_vis, cfg.d_jepa),
            nn.GELU(),
            nn.Linear(cfg.d_jepa, cfg.d_jepa),
        )

        # Frozen EMA visual target encoder + target projector (I-JEPA stop-grad targets)
        self.target_vision_encoder = copy.deepcopy(self.vision_encoder)
        self.vis_target_proj = copy.deepcopy(self.vis_state_proj)
        for p in self.target_vision_encoder.parameters():
            p.requires_grad_(False)
        for p in self.vis_target_proj.parameters():
            p.requires_grad_(False)

        # 2D sinusoidal/learned position embeddings for masked Image I-JEPA queries
        self.mask_token = nn.Parameter(torch.randn(1, 1, cfg.d_jepa) * 0.02)
        self.row_pos_emb = nn.Embedding(cfg.max_grid_size, cfg.d_jepa)
        self.col_pos_emb = nn.Embedding(cfg.max_grid_size, cfg.d_jepa)
        nn.init.normal_(self.row_pos_emb.weight, std=0.02)
        nn.init.normal_(self.col_pos_emb.weight, std=0.02)

        # Three JEPA predictors in shared `d_jepa` space
        self.img_jepa_predictor = _CrossModalPredictor(
            cfg.d_jepa, n_heads=cfg.predictor_heads, depth=cfg.predictor_depth
        )
        self.v2t_query = nn.Parameter(torch.randn(1, 1, cfg.d_jepa) * 0.02)
        self.t2v_query = nn.Parameter(torch.randn(1, 1, cfg.d_jepa) * 0.02)
        self.v2t_predictor = _CrossModalPredictor(
            cfg.d_jepa, n_heads=cfg.predictor_heads, depth=cfg.predictor_depth
        )
        self.t2v_predictor = _CrossModalPredictor(
            cfg.d_jepa, n_heads=cfg.predictor_heads, depth=cfg.predictor_depth
        )

        # Learnable logit scale for cross-modal InfoNCE anchor + shared isotropic regularizer
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float32))
        self.sigreg = IsotropicGaussianReg(knots=cfg.sigreg_knots, num_proj=cfg.sigreg_num_proj)

        # Ring-isolated visual -> LLM trunk connector
        self.trunk_connector = VisualToTrunkConnector(
            cfg.d_vis, cfg.d_jepa, cfg.n_rings, cfg.d_ring
        )

    @torch.no_grad()
    def ema_update_(self, tau: float | None = None) -> None:
        t_val = float(self.cfg.ema_tau if tau is None else tau)
        for p_t, p_s in zip(
            self.target_vision_encoder.parameters(), self.vision_encoder.parameters(), strict=True
        ):
            p_t.data.mul_(t_val).add_(p_s.data, alpha=1.0 - t_val)
        for p_t, p_s in zip(
            self.vis_target_proj.parameters(), self.vis_state_proj.parameters(), strict=True
        ):
            p_t.data.mul_(t_val).add_(p_s.data, alpha=1.0 - t_val)

    def grow_rings_(self, delta_c: int) -> list[tuple[nn.Parameter, str]]:
        """Zero-shock ring expansion of `VisualToTrunkConnector` when trunk `n_rings` grows."""
        added = self.trunk_connector.grow_rings_(delta_c)
        self.cfg.n_rings += int(delta_c)
        return added

    def encode_for_trunk(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode images for injection into `SeedV0Model.run_trunk(...)`.

        Returns `(trunk_vis_embeds [B, N_m + 1, d_model], z_vis_merged [B, N_m, d_jepa], pred_t [B, d_jepa])`
        where the final visual token (`[:, -1, :]`) is the cross-attended `pred_t` global JEPA summary.
        """
        _, merged, _, _ = self.vision_encoder(images)
        z_vis_merged = self.vis_state_proj(merged)
        pred_t = self.predict_text_latent(z_vis_merged)
        trunk_embeds = self.trunk_connector(merged, z_vis_merged, pred_t=pred_t)
        return trunk_embeds, z_vis_merged, pred_t

    def load_pretrained_vision_only_(self, ckpt_dir: str | Path) -> tuple[int, int]:
        """Load trained ViT + JEPA weights while keeping a freshly initialized `trunk_connector`."""
        from safetensors.torch import load_file  # type: ignore[import-not-found]

        sd = load_file(str(Path(ckpt_dir) / "vision_jepa.safetensors"), device="cpu")
        filtered = {k: v for k, v in sd.items() if not k.startswith("trunk_connector.")}
        res = self.load_state_dict(filtered, strict=False)
        return len(filtered), len(res.missing_keys)

    def predict_text_latent(self, z_vis_merged: torch.Tensor) -> torch.Tensor:
        """Cross-attend visual patch latents -> predicted semantic text latent `[B, d_jepa]`."""
        b = z_vis_merged.shape[0]
        return self.v2t_predictor(self.v2t_query.expand(b, 1, -1), z_vis_merged).squeeze(1)

    @torch.no_grad()
    def encode_target_latents(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Single EMA target ViT pass returning `(z_tgt_all [B, N_p, d_jepa], z_vis_tgt [B, N_m, d_jepa])`."""
        t_patches, t_rp, t_cp, gh, gw = self.target_vision_encoder.patchify(images)
        t_all = self.target_vision_encoder.encode_patches(t_patches, t_rp, t_cp)
        t_merged = self.target_vision_encoder.merge_spatial(t_all, gh, gw)
        return self.vis_target_proj(t_all), self.vis_target_proj(t_merged)

    def compute_image_jepa_loss(
        self,
        images: torch.Tensor,
        *,
        cached_z_tgt_all: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Self-supervised Image-Space I-JEPA on unlabeled images (masked spatial latent prediction)."""
        patches, rp, cp, gh, gw = self.vision_encoder.patchify(images)
        n_patches = gh * gw
        n_mask = max(1, min(n_patches - 1, round(n_patches * self.cfg.mask_ratio)))
        perm = torch.randperm(n_patches, device=images.device)
        ctx_idx = perm[n_mask:].sort().values
        tgt_idx = perm[:n_mask].sort().values

        ctx_feats = self.vision_encoder.encode_patches(patches, rp, cp, keep_indices=ctx_idx)
        z_ctx = self.vis_state_proj(ctx_feats)

        with torch.no_grad():
            if cached_z_tgt_all is not None:
                z_tgt_all = cached_z_tgt_all
            else:
                t_patches, t_rp, t_cp, _, _ = self.target_vision_encoder.patchify(images)
                t_all = self.target_vision_encoder.encode_patches(t_patches, t_rp, t_cp)
                z_tgt_all = self.vis_target_proj(t_all)
            z_tgt = z_tgt_all.index_select(1, tgt_idx)

        pos_q = self.row_pos_emb(rp.index_select(0, tgt_idx).clamp_max(self.cfg.max_grid_size - 1)) + (
            self.col_pos_emb(cp.index_select(0, tgt_idx).clamp_max(self.cfg.max_grid_size - 1))
        )
        queries = self.mask_token.expand(images.shape[0], tgt_idx.numel(), -1) + pos_q.unsqueeze(0)
        z_pred = self.img_jepa_predictor(queries, z_ctx)

        loss_pred = F.smooth_l1_loss(
            F.layer_norm(z_pred.float(), (self.cfg.d_jepa,)),
            F.layer_norm(z_tgt.detach().float(), (self.cfg.d_jepa,)),
        )
        loss_reg = self.sigreg(z_ctx)
        total = float(self.cfg.w_img_jepa) * loss_pred + float(self.cfg.w_joint_sigreg) * loss_reg
        return total, {
            "img_jepa_sl1": float(loss_pred.detach().item()),
            "img_sigreg": float(loss_reg.detach().item()),
        }

    def compute_cross_modal_jepa_loss(
        self,
        images: torch.Tensor,
        z_text_online: torch.Tensor,
        z_text_target: torch.Tensor,
        *,
        text_mask: torch.Tensor | None = None,
        cached_z_vis: torch.Tensor | None = None,
        cached_pred_t: torch.Tensor | None = None,
        cached_z_vis_tgt: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Bidirectional Vision <-> Text JEPA alignment in shared `d_jepa` manifold.

        Accepts optional cached `(z_vis, pred_t, z_vis_tgt)` from `encode_for_trunk` and
        `encode_target_latents` to eliminate redundant online & EMA ViT passes per step
        (exact mathematical and gradient equivalence at 2x lower vision compute).
        """
        b = images.shape[0]
        if cached_z_vis is not None:
            z_vis = cached_z_vis
        else:
            _, merged, _, _ = self.vision_encoder(images)
            z_vis = self.vis_state_proj(merged)  # [B, N_m, d_jepa]

        with torch.no_grad():
            if cached_z_vis_tgt is not None:
                z_vis_tgt = cached_z_vis_tgt
            else:
                _, t_merged, _, _ = self.target_vision_encoder(images)
                z_vis_tgt = self.vis_target_proj(t_merged)  # [B, N_m, d_jepa]
            z_vis_pool_tgt = z_vis_tgt.mean(dim=1, keepdim=True)  # [B, 1, d_jepa]
            if text_mask is not None:
                w_m = text_mask.float().unsqueeze(-1)
                z_txt_pool_tgt = (z_text_target.detach().float() * w_m).sum(dim=1, keepdim=True) / (
                    w_m.sum(dim=1, keepdim=True).clamp_min(1.0)
                )
            else:
                z_txt_pool_tgt = z_text_target.detach().float().mean(dim=1, keepdim=True)

        # 1. Image -> Text JEPA prediction (reuse pred_t if already computed in encode_for_trunk)
        if cached_pred_t is not None:
            pred_t = cached_pred_t.unsqueeze(1) if cached_pred_t.ndim == 2 else cached_pred_t
        else:
            pred_t = self.v2t_predictor(self.v2t_query.expand(b, 1, -1), z_vis)
        loss_v2t = F.smooth_l1_loss(
            F.layer_norm(pred_t.float(), (self.cfg.d_jepa,)),
            F.layer_norm(z_txt_pool_tgt.float(), (self.cfg.d_jepa,)),
        )

        # 2. Text -> Image JEPA prediction
        pred_v = self.t2v_predictor(self.t2v_query.expand(b, 1, -1), z_text_online)
        loss_t2v = F.smooth_l1_loss(
            F.layer_norm(pred_v.float(), (self.cfg.d_jepa,)),
            F.layer_norm(z_vis_pool_tgt.float(), (self.cfg.d_jepa,)),
        )

        # 3. Contrastive cross-modal anchor using cross-attended `pred_t` vs pooled text latent
        if b >= 2:
            v_vec = F.normalize(pred_t.squeeze(1).float(), dim=-1, eps=1e-6)
            if text_mask is not None:
                w_m = text_mask.float().unsqueeze(-1)
                t_raw = (z_text_online.float() * w_m).sum(dim=1) / w_m.sum(dim=1).clamp_min(1.0)
            else:
                t_raw = z_text_online.float().mean(dim=1)
            t_vec = F.normalize(t_raw, dim=-1, eps=1e-6)
            scale = self.logit_scale.float().exp().clamp_max(50.0)
            logits_vt = scale * (v_vec @ t_vec.t())
            labels = torch.arange(b, device=images.device)
            loss_nce = 0.5 * (F.cross_entropy(logits_vt, labels) + F.cross_entropy(logits_vt.t(), labels))
        else:
            loss_nce = z_vis.new_zeros((), dtype=torch.float32)

        # 4. Joint isotropic regularization across BOTH visual and text latents (eliminates modality gap)
        joint_z = torch.cat([z_vis.float(), z_text_online.float()], dim=1)
        loss_reg = self.sigreg(joint_z)

        total = (
            float(self.cfg.w_v2t_jepa) * loss_v2t
            + float(self.cfg.w_t2v_jepa) * loss_t2v
            + float(self.cfg.w_align_nce) * loss_nce
            + float(self.cfg.w_joint_sigreg) * loss_reg
        )
        return total, {
            "v2t_sl1": float(loss_v2t.detach().item()),
            "t2v_sl1": float(loss_t2v.detach().item()),
            "align_nce": float(loss_nce.detach().item()),
            "joint_sigreg": float(loss_reg.detach().item()),
        }

    def save_safetensors(self, out_dir: str | Path) -> tuple[Path, Path]:
        from safetensors.torch import save_file  # type: ignore[import-not-found]

        dst = Path(out_dir)
        dst.mkdir(parents=True, exist_ok=True)
        wp = dst / "vision_jepa.safetensors"
        cp = dst / "vision_jepa_config.json"
        sd = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(sd, str(wp))
        cp.write_text(json.dumps(asdict(self.cfg), indent=2) + "\n", encoding="utf-8")
        return wp, cp

    @classmethod
    def load_safetensors(
        cls, ckpt_dir: str | Path, *, device: torch.device | str = "cpu"
    ) -> VisionJepaBridge:
        from safetensors.torch import load_file  # type: ignore[import-not-found]

        root = Path(ckpt_dir)
        cfg = VisionJepaConfig.from_dict(
            json.loads((root / "vision_jepa_config.json").read_text(encoding="utf-8"))
        )
        bridge = cls(cfg)
        sd = load_file(str(root / "vision_jepa.safetensors"), device="cpu")
        bridge.load_state_dict(sd, strict=True)
        return bridge.to(device)
