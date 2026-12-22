"""100% Shared-Trunk Omni-JEPA for `SeedV0Model` (Non-NCM, Arm A2 `OSAI-Softmax + Gaussian-Lens`).

Zero separate Vision Transformer! Instead of bolting on a separate 15M-param ViT tower:
  1. **`RingPatchRetina` (`~0.35M` params/ring):** Tiny ring-isolated pixel-to-patch stem (`256x256` ->
     `8x8 = 64` visual tokens in `R^{n_rings * d_ring}`), supporting exact FP32 zero-shock `grow_rings_()`.
  2. **100% Shared Cortex (`SeedV0Model.run_trunk`):** Raw image patches AND text tokens flow through
     the **exact same `Preamble -> Core(4) x R -> Coda` weights** (attention, `SparseQuatMoE`, loop
     adapters), using 2D axial RoPE + bidirectional attention inside images and causal 1D RoPE on text.
  3. **True Yann LeCun World-Model JEPA in Unified `d_jepa = 192` Latent Space (Zero Pixel Loss!):**
     - **Multi-Block Contiguous I-JEPA:** Masks 4 contiguous rectangular spatial blocks (~45-55% of
       patches) and predicts frozen EMA shared-trunk patch latents (`Smooth-L1` + 17-knot `SIGReg`).
     - **World-Model State-Transition JEPA:** Given `[img_before + plain-English action]` through the
       shared trunk, predicts the frozen EMA shared-trunk abstract embedding of `img_after` — with
       hard-negative contrast against BOTH other scenes AND `z(img_before)` (prevents identity shortcut!).
     - **Bidirectional Cross-Modal `V <-> T` JEPA + Symmetric InfoNCE + Joint `SIGReg`:** Aligns
       visual and text embeddings in the exact same `192`-d isotropic manifold.
     - **Grounded Prefix-LM VLM CE:** `[<|vision_start|>, 64 patches (2D bidir), <|vision_end|>, text (1D causal)]`.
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
from experiments.seed_v0_cpt.model import SeedV0Model
from experiments.seed_v0_cpt.vision_jepa import (
    VISION_END_ID,
    VISION_PATCH_ID,
    VISION_START_ID,
    _build_2d_axial_cos_sin,
    _CrossModalPredictor,
    _RMSNorm,
)


@dataclass
class OmniJepaConfig:
    in_channels: int = 3
    patch_size: int = 16
    merge_stride: int = 2  # 16*2 = 32px effective token -> 256x256 => 8x8 = 64 visual tokens
    d_stem: int = 192
    max_grid_size: int = 64
    # Ring geometry (matches SeedV0Config.n_rings & d_ring; grows zero-shock!)
    n_rings: int = 1
    d_ring: int = 256
    # Unified JEPA latent manifold (matches MultiSpanJepaConfig.d_jepa)
    d_jepa: int = 192
    predictor_depth: int = 2
    predictor_heads: int = 4
    ema_tau: float = 0.996
    n_target_blocks: int = 4
    sigreg_knots: int = 17
    sigreg_num_proj: int = 256
    # Loss weights
    w_img_jepa: float = 1.0
    w_trans_jepa: float = 1.0
    w_trans_nce: float = 0.5
    w_v2t_jepa: float = 1.0
    w_t2v_jepa: float = 1.0
    w_align_nce: float = 1.0
    w_joint_sigreg: float = 0.02

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> OmniJepaConfig:
        valid = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in raw.items() if k in valid})


class RingPatchRetina(nn.Module):
    """Tiny ring-isolated pixel-to-patch 'retina' (~0.35M params) with exact zero-shock `grow_rings_()`.

    Maps `[B, 3, H, W]` -> `(vis_embeds [B, gh*gw, n_rings*d_ring], row_pos [N], col_pos [N], gh, gw)`.
    Uses parameter-free per-ring `LayerNorm` scaled to match `tok_emb` RMS (`~0.35`) so visual patches
    enter `SeedV0Model`'s shared trunk cleanly without norm shock or constant soft-prompt collapse.
    """

    def __init__(
        self,
        in_channels: int = 3,
        patch_size: int = 16,
        merge_stride: int = 2,
        d_stem: int = 192,
        n_rings: int = 1,
        d_ring: int = 256,
    ) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        self.merge_stride = int(merge_stride)
        self.d_stem = int(d_stem)
        self.n_rings = int(n_rings)
        self.d_ring = int(d_ring)

        self.conv1 = nn.Conv2d(in_channels, d_stem, kernel_size=patch_size, stride=patch_size, bias=False)
        self.conv2 = nn.Conv2d(d_stem, d_stem, kernel_size=merge_stride, stride=merge_stride, bias=False)
        self.stem_norm = _RMSNorm(d_stem)

        self.proj_rings = nn.ModuleList()
        self.vis_mod_rings = nn.ParameterList()
        self.ring_alphas = nn.ParameterList()
        for c in range(self.n_rings):
            pr = nn.Linear(d_stem, d_ring, bias=False)
            nn.init.normal_(pr.weight, std=1.0 / math.sqrt(float(d_stem)))
            self.proj_rings.append(pr)
            self.vis_mod_rings.append(nn.Parameter(torch.zeros((1, 1, d_ring), dtype=torch.float32)))
            self.ring_alphas.append(nn.Parameter(torch.full((1,), 0.35) if c == 0 else torch.zeros(1)))

    def grow_rings_(self, delta_c: int) -> list[tuple[nn.Parameter, str]]:
        """Zero-shock ring expansion matching `SeedV0Model.grow_width_(delta_c)`."""
        dev = self.conv1.weight.device
        dt = self.conv1.weight.dtype
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(int(delta_c)):
            pr = nn.Linear(self.d_stem, self.d_ring, bias=False).to(device=dev, dtype=dt)
            nn.init.normal_(pr.weight, std=1.0 / math.sqrt(float(self.d_stem)))
            vm = nn.Parameter(torch.zeros((1, 1, self.d_ring), device=dev, dtype=torch.float32))
            al = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
            self.proj_rings.append(pr)
            self.vis_mod_rings.append(vm)
            self.ring_alphas.append(al)
            added.extend([(pr.weight, "adamw"), (vm, "nodecay"), (al, "gate")])
        self.n_rings += int(delta_c)
        return added

    def forward(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        x = F.gelu(self.conv1(images))
        x = self.conv2(x)  # [B, d_stem, gh, gw]
        _b, _d, gh, gw = x.shape
        h = self.stem_norm(x.flatten(2).transpose(1, 2).contiguous())  # [B, gh*gw, d_stem]

        parts: list[torch.Tensor] = []
        for c, (pr, vm, al) in enumerate(
            zip(self.proj_rings, self.vis_mod_rings, self.ring_alphas, strict=True)
        ):
            r_out = pr(h)
            r_out = F.layer_norm(r_out.float(), (self.d_ring,)).to(h.dtype)
            a_eff = al.clamp(0.20, 0.70) if c == 0 else al
            parts.append((r_out + vm.to(h.dtype)) * a_eff.to(h.dtype))

        vis_embeds = torch.cat(parts, dim=-1)
        rows = torch.arange(gh, device=images.device).unsqueeze(1).expand(gh, gw).reshape(-1)
        cols = torch.arange(gw, device=images.device).unsqueeze(0).expand(gh, gw).reshape(-1)
        return vis_embeds, rows, cols, gh, gw


def sample_multi_block_mask(
    gh: int,
    gw: int,
    *,
    n_blocks: int = 4,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """True LeCun I-JEPA contiguous multi-block rectangular target masking.

    Samples `n_blocks` rectangular blocks (side lengths ~25-45% of grid) covering ~40-60% of the
    spatial grid, forcing object- and scene-level semantic prediction rather than pixel interpolation.
    Returns sorted `(ctx_idx, tgt_idx)` 1D index tensors over `0 .. gh*gw - 1`.
    """
    n_tot = gh * gw
    mask = torch.zeros((gh, gw), dtype=torch.bool)
    min_side = max(1, min(gh, gw) // 4)
    max_side = max(min_side, min(gh, gw) // 2)
    for _ in range(max(1, int(n_blocks))):
        bh = int(torch.randint(min_side, max_side + 1, (1,)).item())
        bw = int(torch.randint(min_side, max_side + 1, (1,)).item())
        r0 = int(torch.randint(0, max(1, gh - bh + 1), (1,)).item())
        c0 = int(torch.randint(0, max(1, gw - bw + 1), (1,)).item())
        mask[r0 : r0 + bh, c0 : c0 + bw] = True

    flat = mask.reshape(-1)
    n_tgt = int(flat.sum().item())
    # Guarantee non-empty context and target even on tiny test grids
    if n_tgt == 0:
        flat[: max(1, n_tot // 2)] = True
    elif n_tgt >= n_tot:
        flat[: max(1, n_tot // 2)] = False

    ctx_idx = (~flat).nonzero(as_tuple=False).squeeze(-1).to(device)
    tgt_idx = flat.nonzero(as_tuple=False).squeeze(-1).to(device)
    return ctx_idx, tgt_idx


def build_prefix_lm_rope_and_mask(
    n_vis: int,
    t_total: int,
    row_pos: torch.Tensor,
    col_pos: torch.Tensor,
    d_head: int,
    device: torch.device,
    theta: float = 10000.0,
) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Build hybrid `(2D-axial on visual slots, 1D on text slots)` RoPE and Prefix-LM bool mask.

    Sequence layout:
      - pos `0`: `<|vision_start|>` (1D pos 0)
      - pos `1 .. n_vis`: visual patch tokens (2D axial `(row, col)` RoPE, bidirectional across `0 .. n_vis`)
      - pos `n_vis + 1 .. t_total - 1`: `<|vision_end|>` + text tokens (1D RoPE `0, 1, 2, ...`,
        causal over all preceding tokens including the entire image prefix!)
    """
    cos_v, sin_v = _build_2d_axial_cos_sin(row_pos.to(device), col_pos.to(device), d_head, theta=theta)
    inv_f = 1.0 / (theta ** (torch.arange(0, d_head, 2, device=device, dtype=torch.float32) / d_head))

    # Position 0 (<|vision_start|>) uses 1D pos 0; trailing text uses 1D pos 0, 1, 2, ...
    n_tail = max(0, int(t_total) - 1 - int(n_vis))
    t_0 = torch.zeros((1,), device=device, dtype=torch.float32)
    ang_0 = torch.outer(t_0, inv_f)
    cos_0, sin_0 = torch.cos(ang_0), torch.sin(ang_0)

    if n_tail > 0:
        t_tail = torch.arange(n_tail, device=device, dtype=torch.float32)
        ang_t = torch.outer(t_tail, inv_f)
        cos_t, sin_t = torch.cos(ang_t), torch.sin(ang_t)
        cos_all = torch.cat((cos_0, cos_v, cos_t), dim=0).contiguous()
        sin_all = torch.cat((sin_0, sin_v, sin_t), dim=0).contiguous()
    else:
        cos_all = torch.cat((cos_0, cos_v), dim=0).contiguous()
        sin_all = torch.cat((sin_0, sin_v), dim=0).contiguous()

    # Prefix-LM mask `[1, 1, T, T]` (True = attend)
    mask = torch.tril(torch.ones((t_total, t_total), device=device, dtype=torch.bool))
    p_end = min(t_total, 1 + int(n_vis))
    mask[:p_end, :p_end] = True
    return (cos_all, sin_all), mask.view(1, 1, t_total, t_total)


class SharedTrunkOmniJepa(nn.Module):
    """Unified Vision+Text World-Model JEPA module sharing 100% of `SeedV0Model`'s trunk weights.

    Contains ONLY:
      - `retina` (`RingPatchRetina`, ~0.35M params — grows zero-shock with `SeedV0Model.grow_width_()`)
      - `state_proj` & frozen EMA `target_proj` (`d_model -> d_jepa=192`, ring-growable!)
      - Training-only JEPA predictors (`img_predictor`, `trans_predictor`, `v2t_predictor`, `t2v_predictor`)
        — ALL dropped at inference (only `retina` remains active at inference!).
    """

    def __init__(self, cfg: OmniJepaConfig) -> None:
        super().__init__()
        self.cfg = copy.deepcopy(cfg)
        d_model = cfg.n_rings * cfg.d_ring

        self.retina = RingPatchRetina(
            in_channels=cfg.in_channels,
            patch_size=cfg.patch_size,
            merge_stride=cfg.merge_stride,
            d_stem=cfg.d_stem,
            n_rings=cfg.n_rings,
            d_ring=cfg.d_ring,
        )

        # Shared semantic projection (projects BOTH visual & text trunk hidden states into `d_jepa=192`!)
        self.state_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, cfg.d_jepa),
            nn.GELU(),
            nn.Linear(cfg.d_jepa, cfg.d_jepa),
        )
        self.target_proj = copy.deepcopy(self.state_proj)
        for p in self.target_proj.parameters():
            p.requires_grad_(False)

        # 2D spatial queries for Multi-Block I-JEPA & World-Model Transition JEPA
        self.mask_token = nn.Parameter(torch.randn(1, 1, cfg.d_jepa) * 0.02)
        self.row_pos_emb = nn.Embedding(cfg.max_grid_size, cfg.d_jepa)
        self.col_pos_emb = nn.Embedding(cfg.max_grid_size, cfg.d_jepa)
        nn.init.normal_(self.row_pos_emb.weight, std=0.02)
        nn.init.normal_(self.col_pos_emb.weight, std=0.02)

        self.img_predictor = _CrossModalPredictor(
            cfg.d_jepa, n_heads=cfg.predictor_heads, depth=cfg.predictor_depth
        )
        self.trans_query_global = nn.Parameter(torch.randn(1, 1, cfg.d_jepa) * 0.02)
        self.trans_predictor = _CrossModalPredictor(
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

        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float32))
        self.trans_logit_scale = nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float32))
        self.sigreg = IsotropicGaussianReg(knots=cfg.sigreg_knots, num_proj=cfg.sigreg_num_proj)

    @staticmethod
    @torch.no_grad()
    def _expand_state_proj_in_(seq: nn.Sequential, old_d: int, new_d: int) -> None:
        ln = seq[0]
        lin = seq[1]
        assert isinstance(ln, nn.LayerNorm) and isinstance(lin, nn.Linear)
        dev, dt = lin.weight.device, lin.weight.dtype
        new_ln = nn.LayerNorm(new_d, eps=ln.eps).to(device=dev, dtype=ln.weight.dtype)
        new_ln.weight.data.fill_(1.0)
        new_ln.bias.data.zero_()
        new_ln.weight.data[:old_d].copy_(ln.weight.data)
        new_ln.bias.data[:old_d].copy_(ln.bias.data)
        new_lin = nn.Linear(new_d, lin.out_features, bias=(lin.bias is not None)).to(device=dev, dtype=dt)
        new_lin.weight.data.zero_()
        new_lin.weight.data[:, :old_d].copy_(lin.weight.data)
        if lin.bias is not None and new_lin.bias is not None:
            new_lin.bias.data.copy_(lin.bias.data)
        seq[0] = new_ln
        seq[1] = new_lin

    def grow_rings_(self, delta_c: int) -> list[tuple[nn.Parameter, str]]:
        """Zero-shock ring growth keeping `retina` and `state_proj` aligned with `SeedV0Model.grow_width_()`."""
        old_d = self.cfg.n_rings * self.cfg.d_ring
        added = self.retina.grow_rings_(delta_c)
        self.cfg.n_rings += int(delta_c)
        new_d = self.cfg.n_rings * self.cfg.d_ring
        self._expand_state_proj_in_(self.state_proj, old_d, new_d)
        self._expand_state_proj_in_(self.target_proj, old_d, new_d)
        for p in self.target_proj.parameters():
            p.requires_grad_(False)
        for p in self.state_proj.parameters():
            added.append((p, "adamw"))
        return added

    @torch.no_grad()
    def ema_update_(self, model: SeedV0Model, ema_model: SeedV0Model, tau: float | None = None) -> None:
        t_val = float(self.cfg.ema_tau if tau is None else tau)
        for p_t, p_s in zip(self.target_proj.parameters(), self.state_proj.parameters(), strict=True):
            p_t.data.mul_(t_val).add_(p_s.data, alpha=1.0 - t_val)
        for p_t, p_s in zip(ema_model.parameters(), model.parameters(), strict=True):
            p_t.data.mul_(t_val).add_(p_s.data, alpha=1.0 - t_val)

    def encode_image_shared(
        self,
        trunk: SeedV0Model,
        images: torch.Tensor,
        *,
        n_loops: int | None = None,
        keep_indices: torch.Tensor | None = None,
        use_target_proj: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        """Run image patches directly through 100% shared `SeedV0Model` trunk with 2D axial RoPE (bidir)."""
        vis_emb, rows, cols, gh, gw = self.retina(images)
        if keep_indices is not None:
            vis_emb = vis_emb.index_select(1, keep_indices)
            rows = rows.index_select(0, keep_indices)
            cols = cols.index_select(0, keep_indices)
        d_head = trunk.cfg.d_ring // trunk.cfg.n_heads
        cos_2d, sin_2d = _build_2d_axial_cos_sin(rows, cols, d_head)
        _, h_vis = trunk.run_trunk(
            None,
            input_embeds=vis_emb,
            n_loops=n_loops,
            enable_ple=False,
            rope_cos_sin=(cos_2d, sin_2d),
            is_causal=False,
        )
        proj = self.target_proj if use_target_proj else self.state_proj
        z_vis = proj(h_vis)
        return h_vis, z_vis, rows, cols, gh, gw

    def encode_text_shared(
        self,
        trunk: SeedV0Model,
        text_idx: torch.Tensor,
        *,
        n_loops: int | None = None,
        use_target_proj: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run pure text through the shared trunk (1D causal) and project into shared `d_jepa` space."""
        _, h_txt = trunk.run_trunk(text_idx, n_loops=n_loops)
        proj = self.target_proj if use_target_proj else self.state_proj
        return h_txt, proj(h_txt)

    def forward_vlm_prefix_lm(
        self,
        model: SeedV0Model,
        images: torch.Tensor,
        full_idx: torch.Tensor,
        *,
        n_loops: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prefix-LM multimodal forward through 100% shared trunk (`[VIS_START, 64 vis (2D bidir), VIS_END, text (1D causal)]`)."""
        vis_emb, rows, cols, _gh, _gw = self.retina(images)
        n_vis = vis_emb.shape[1]
        t_tot = full_idx.shape[1]
        d_head = model.cfg.d_ring // model.cfg.n_heads
        rope_cs, p_mask = build_prefix_lm_rope_and_mask(n_vis, t_tot, rows, cols, d_head, images.device)
        vis_mask = full_idx == VISION_PATCH_ID
        h_vocab, h_trunk = model.run_trunk(
            full_idx,
            n_loops=n_loops,
            visual_embeds=vis_emb,
            visual_mask=vis_mask,
            rope_cos_sin=rope_cs,
            is_causal=True,
            attn_mask=p_mask,
        )
        return h_vocab, h_trunk

    def compute_multiblock_ijepa_loss(
        self,
        model: SeedV0Model,
        ema_model: SeedV0Model,
        images: torch.Tensor,
        *,
        n_loops: int | None = None,
        cached_ema_z_all: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """True LeCun Multi-Block Spatial I-JEPA running through 100% shared trunk weights."""
        vis_emb, rows, cols, gh, gw = self.retina(images)
        ctx_idx, tgt_idx = sample_multi_block_mask(
            gh, gw, n_blocks=self.cfg.n_target_blocks, device=images.device
        )
        d_head = model.cfg.d_ring // model.cfg.n_heads
        cos_c, sin_c = _build_2d_axial_cos_sin(rows.index_select(0, ctx_idx), cols.index_select(0, ctx_idx), d_head)
        _, h_ctx = model.run_trunk(
            None,
            input_embeds=vis_emb.index_select(1, ctx_idx),
            n_loops=n_loops,
            enable_ple=False,
            rope_cos_sin=(cos_c, sin_c),
            is_causal=False,
        )
        z_ctx = self.state_proj(h_ctx)

        with torch.no_grad():
            if cached_ema_z_all is not None:
                z_tgt_all = cached_ema_z_all
            else:
                _, z_tgt_all, _, _, _, _ = self.encode_image_shared(
                    ema_model, images, n_loops=n_loops, use_target_proj=True
                )
            z_tgt = z_tgt_all.index_select(1, tgt_idx)

        pos_q = self.row_pos_emb(rows.index_select(0, tgt_idx).clamp_max(self.cfg.max_grid_size - 1)) + (
            self.col_pos_emb(cols.index_select(0, tgt_idx).clamp_max(self.cfg.max_grid_size - 1))
        )
        queries = self.mask_token.expand(images.shape[0], tgt_idx.numel(), -1) + pos_q.unsqueeze(0)
        z_pred = self.img_predictor(queries, z_ctx)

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

    def compute_transition_jepa_loss(
        self,
        model: SeedV0Model,
        ema_model: SeedV0Model,
        img_before: torch.Tensor,
        action_full_idx: torch.Tensor,
        img_after: torch.Tensor,
        *,
        n_loops: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """World-Model State-Transition JEPA: `(img_before, action_text) -> z(img_after)` in 192-d space!

        Includes hard-negative contrast against BOTH other scenes AND `z(img_before)` so the predictor
        must capture the exact transformation delta caused by `action_text` rather than copying `img_before`.
        """
        b_sz = img_before.shape[0]
        _, h_cond = self.forward_vlm_prefix_lm(model, img_before, action_full_idx, n_loops=n_loops)
        z_cond = self.state_proj(h_cond)  # [B, 1 + N_vis + 1 + T_act, d_jepa]

        with torch.no_grad():
            _, z_after_all, rows, cols, _gh, _gw = self.encode_image_shared(
                ema_model, img_after, n_loops=n_loops, use_target_proj=True
            )
            _, z_before_all, _, _, _, _ = self.encode_image_shared(
                ema_model, img_before, n_loops=n_loops, use_target_proj=True
            )
            z_after_global = z_after_all.mean(dim=1)  # [B, d_jepa]
            z_before_global = z_before_all.mean(dim=1)  # [B, d_jepa]

        # Predict BOTH all 64 spatial target patches + 1 global summary of `img_after`!
        pos_q = self.row_pos_emb(rows.clamp_max(self.cfg.max_grid_size - 1)) + self.col_pos_emb(
            cols.clamp_max(self.cfg.max_grid_size - 1)
        )
        spatial_q = self.mask_token.expand(b_sz, rows.numel(), -1) + pos_q.unsqueeze(0)
        global_q = self.trans_query_global.expand(b_sz, 1, -1)
        all_q = torch.cat((spatial_q, global_q), dim=1)
        pred_all = self.trans_predictor(all_q, z_cond)
        pred_sp = pred_all[:, :-1, :]
        pred_g = pred_all[:, -1, :]

        loss_sp = F.smooth_l1_loss(
            F.layer_norm(pred_sp.float(), (self.cfg.d_jepa,)),
            F.layer_norm(z_after_all.detach().float(), (self.cfg.d_jepa,)),
        )
        loss_g = F.smooth_l1_loss(
            F.layer_norm(pred_g.float(), (self.cfg.d_jepa,)),
            F.layer_norm(z_after_global.detach().float(), (self.cfg.d_jepa,)),
        )

        # Hard-negative InfoNCE: candidates = [all B true z_after, all B z_before]!
        # Forces pred_after[i] to beat BOTH other scenes AND its own unedited img_before[i]!
        if b_sz >= 2:
            p_u = F.normalize(pred_g.float(), dim=-1, eps=1e-6)
            a_u = F.normalize(z_after_global.detach().float(), dim=-1, eps=1e-6)
            b_u = F.normalize(z_before_global.detach().float(), dim=-1, eps=1e-6)
            cands = torch.cat((a_u, b_u), dim=0)  # [2B, d_jepa]
            sc = self.trans_logit_scale.float().exp().clamp(1.0, 40.0)
            logits = sc * (p_u @ cands.t())
            labels = torch.arange(b_sz, device=img_before.device)
            loss_nce = F.cross_entropy(logits, labels)
            cos_after = (p_u * a_u).sum(dim=-1)
            cos_before = (p_u * b_u).sum(dim=-1)
            delta_win = float((cos_after > cos_before).float().mean().item()) * 100.0
            r1 = float(((p_u @ a_u.t()).argmax(dim=-1) == labels).float().mean().item()) * 100.0
        else:
            loss_nce = pred_g.new_zeros((), dtype=torch.float32)
            delta_win = 0.0
            r1 = 0.0

        total = float(self.cfg.w_trans_jepa) * (0.7 * loss_sp + 0.3 * loss_g) + float(self.cfg.w_trans_nce) * loss_nce
        return total, {
            "trans_sl1": float((0.7 * loss_sp + 0.3 * loss_g).detach().item()),
            "trans_nce": float(loss_nce.detach().item()),
            "trans_r1_pct": r1,
            "trans_delta_win_pct": delta_win,
        }

    def compute_cross_modal_jepa_loss(
        self,
        model: SeedV0Model,
        ema_model: SeedV0Model,
        images: torch.Tensor,
        pure_text_idx: torch.Tensor,
        text_mask: torch.Tensor | None = None,
        *,
        n_loops: int | None = None,
        cached_z_vis_online: torch.Tensor | None = None,
        cached_z_vis_ema: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Bidirectional Vision <-> Text JEPA + Symmetric InfoNCE + Joint SIGReg via 100% shared trunk."""
        b_sz = images.shape[0]
        if cached_z_vis_online is not None:
            z_vis = cached_z_vis_online
        else:
            _, z_vis, _, _, _, _ = self.encode_image_shared(model, images, n_loops=n_loops, use_target_proj=False)
        _, z_txt = self.encode_text_shared(model, pure_text_idx, n_loops=n_loops, use_target_proj=False)

        with torch.no_grad():
            if cached_z_vis_ema is not None:
                z_vis_tgt = cached_z_vis_ema
            else:
                _, z_vis_tgt, _, _, _, _ = self.encode_image_shared(
                    ema_model, images, n_loops=n_loops, use_target_proj=True
                )
            _, z_txt_tgt = self.encode_text_shared(ema_model, pure_text_idx, n_loops=n_loops, use_target_proj=True)
            z_vis_pool_tgt = z_vis_tgt.mean(dim=1, keepdim=True)
            if text_mask is not None:
                wm = text_mask.float().unsqueeze(-1)
                z_txt_pool_tgt = (z_txt_tgt.float() * wm).sum(dim=1, keepdim=True) / wm.sum(dim=1, keepdim=True).clamp_min(1.0)
            else:
                z_txt_pool_tgt = z_txt_tgt.float().mean(dim=1, keepdim=True)

        pred_t = self.v2t_predictor(self.v2t_query.expand(b_sz, 1, -1), z_vis)
        loss_v2t = F.smooth_l1_loss(
            F.layer_norm(pred_t.float(), (self.cfg.d_jepa,)),
            F.layer_norm(z_txt_pool_tgt.float(), (self.cfg.d_jepa,)),
        )
        pred_v = self.t2v_predictor(self.t2v_query.expand(b_sz, 1, -1), z_txt)
        loss_t2v = F.smooth_l1_loss(
            F.layer_norm(pred_v.float(), (self.cfg.d_jepa,)),
            F.layer_norm(z_vis_pool_tgt.float(), (self.cfg.d_jepa,)),
        )

        if b_sz >= 2:
            v_vec = F.normalize(pred_t.squeeze(1).float(), dim=-1, eps=1e-6)
            if text_mask is not None:
                wm = text_mask.float().unsqueeze(-1)
                t_raw = (z_txt.float() * wm).sum(dim=1) / wm.sum(dim=1).clamp_min(1.0)
            else:
                t_raw = z_txt.float().mean(dim=1)
            t_vec = F.normalize(t_raw, dim=-1, eps=1e-6)
            sc = self.logit_scale.float().exp().clamp_max(50.0)
            lg = sc * (v_vec @ t_vec.t())
            lbl = torch.arange(b_sz, device=images.device)
            loss_nce = 0.5 * (F.cross_entropy(lg, lbl) + F.cross_entropy(lg.t(), lbl))
        else:
            loss_nce = z_vis.new_zeros((), dtype=torch.float32)

        joint_z = torch.cat((z_vis.float(), z_txt.float()), dim=1)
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
        wp = dst / "omni_jepa.safetensors"
        cp = dst / "omni_jepa_config.json"
        sd = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(sd, str(wp))
        cp.write_text(json.dumps(asdict(self.cfg), indent=2) + "\n", encoding="utf-8")
        return wp, cp

    @classmethod
    def load_safetensors(
        cls, ckpt_dir: str | Path, *, device: torch.device | str = "cpu"
    ) -> SharedTrunkOmniJepa:
        from safetensors.torch import load_file  # type: ignore[import-not-found]

        root = Path(ckpt_dir)
        cfg = OmniJepaConfig.from_dict(
            json.loads((root / "omni_jepa_config.json").read_text(encoding="utf-8"))
        )
        mod = cls(cfg)
        sd = load_file(str(root / "omni_jepa.safetensors"), device="cpu")
        mod.load_state_dict(sd, strict=True)
        return mod.to(device)


__all__ = [
    "VISION_END_ID",
    "VISION_PATCH_ID",
    "VISION_START_ID",
    "OmniJepaConfig",
    "RingPatchRetina",
    "SharedTrunkOmniJepa",
    "build_prefix_lm_rope_and_mask",
    "sample_multi_block_mask",
]
