"""Stage 2: Deep Recurrent Block-NCM Transformer + Shared Vision-Concept EMA-JEPA Bridge.

Combines three frontier pillars into one unified coarse-to-fine model:
  1. Hazy-Research Multiscale Next-Concept Modeling with Lossless Clean-Context Block-AR:
     - Past blocks live in a lossless exact-64K-token clean stream (`1x` standard KV cache, zero
       variable-name/digit loss across blocks, arbitrary prompt lengths at inference!).
     - Each `L = 64`-token block is generated coarse-to-fine in parallel across discrete RVQ scales
       `(1 -> 2 -> 4 -> 8 -> 16 -> 32)` + a lossless parallel exact-64K-token final scale (`64`)
       in ONLY `7` parallel scale passes (+ `1` clean commit pass = `8` passes / `64` tokens!).
     - Optimizes the mathematically rigorous, leak-free generative ELBO:
       `elbo_nll = (sum_s l_s * CE_s) / L + CE_tok` (exact per-token NLL / BPB upper bound).
  2. Deep Recurrent Core (`Preamble -> Looped Core x R -> Coda`, R = 2..8) with Huginn Prelude
     anchor injection, Cross-Loop Q/K refinement, Paired DiffAttn, Qwen3 output gating, and
     QuatGP FFN so parallel positions inside a scale iteratively coordinate across loops.
  3. Multiscale Vision-Concept EMA-JEPA Bridge (`VisionNCMJepaBridge`) aligning `NativePatchViT`'s
     2D multiscale visual pyramid `(1x1, 2x2, 4x4, 8x8)` with the 1D NCM concept pyramid in a
     shared `d_jepa = 192` space (masked spatial I-JEPA + Bidirectional `V <-> C` JEPA + symmetric
     InfoNCE + 17-knot Triton SIGReg + anti-collapse cosine-isometry prefix Block `-1` connector).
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

from experiments.ncm_hazy.rvq_tokenizer import MultiscaleRVQTokenizer, _ScaleCodebook
from experiments.seed_v0_cpt.kernels import (
    chunked_linear_ce,
    quat_swiglu_packed,
    rope_qk_interleaved,
    sigreg_char_fn,
    swiglu_packed,
)
from experiments.seed_v0_cpt.vision_jepa import (
    NativePatchViT,
    VisionJepaConfig,
    _CrossModalPredictor,
    connector_isometry_loss,
)

# Type alias for per-pass KV cache: list of `(K [B, H_kv, T, D_h], V [B, H_kv, T, D_h])`
LayerKV = tuple[torch.Tensor, torch.Tensor]
TrunkKVCache = dict[str, list[LayerKV]]


@dataclass
class RecurrentBlockNCMConfig:
    vocab_size: int = 65536
    block_len: int = 64
    scales: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    codebook_size: int = 4096
    d_model: int = 512
    n_heads: int = 8
    n_kv_heads: int = 4
    d_ff: int = 1024
    n_preamble: int = 1
    n_core: int = 4
    n_coda: int = 1
    n_loops: int = 6
    max_loop_adapters: int = 8
    loop_extrap_decay: float = 0.85
    mlp_mode: str = "quat_gp"
    use_diff_attn: bool = True
    use_cross_loop_attn: bool = True
    use_huginn_prelude: bool = True
    coarse_balance_weight: float = 0.15  # mild extra gradient on coarse scales while preserving ELBO

    @property
    def n_concept_scales(self) -> int:
        return len(self.scales)

    @property
    def tokens_per_block(self) -> int:
        """Total parallel slots per NCM block: `sum(scales) + block_len` (e.g. `63 + 64 = 127`)."""
        return sum(self.scales) + self.block_len

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RecurrentBlockNCMConfig:
        d = dict(raw)
        if "scales" in d:
            d["scales"] = tuple(int(x) for x in d["scales"])
        valid = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in valid})


def build_clean_ncm_mask_and_pos(
    n_blocks: int,
    scales: tuple[int, ...],
    block_len: int,
    *,
    n_prefix: int = 0,
    n_clean_tokens: int | None = None,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact leak-free `[1, 1, S_tot, S_tot]` mask AND document-aligned RoPE positions `[S_tot]`.

    Sequence layout:
      1. Prefix (`0 .. n_prefix - 1`, e.g. 2D Visual Concept Pyramid):
         - Bidirectional within prefix; NEVER attends to clean text or NCM blocks.
         - Visible to ALL clean tokens and ALL NCM blocks.
      2. Clean exact-token history (`n_clean` tokens, default `(n_blocks - 1) * block_len`):
         - Standard causal attention (`k <= q`) + prefix; NEVER attends to any NCM block!
         - Document position of clean token `j` is `n_prefix + j`.
      3. NCM parallel blocks (`b = 0 .. n_blocks - 1`, each `sum(scales) + block_len` slots):
         - Slot `(block b, scale s)` attends ONLY to:
             * Prefix slots
             * Clean exact tokens strictly before block `b` (`clean_pos < b * block_len`)
             * Same-block NCM slots with strictly coarser or equal scale (`s' <= s`)
         - NEVER attends to clean tokens in block `>= b`, finer scales `s' > s`, or other NCM blocks!
         - Document position of `(block b, scale s, slot u)` is its exact geometric center:
           `n_prefix + b * block_len + (u + 0.5) * (block_len / l_s) - 0.5`!
    """
    l_len = int(block_len)
    n_pref = int(n_prefix)
    n_blk = int(n_blocks)
    n_clean = max(0, (n_blk - 1) * l_len) if n_clean_tokens is None else int(n_clean_tokens)
    full_scales = (*scales, l_len)
    blk_slots = sum(full_scales)
    s_tot = n_pref + n_clean + n_blk * blk_slots

    # Metadata tags per slot: kind (0=prefix, 1=clean, 2=ncm), blk_id, scale_id, clean_idx, pos
    kind: list[int] = [0] * n_pref + [1] * n_clean
    blk_ids: list[int] = [-1] * n_pref + [i // l_len for i in range(n_clean)]
    scl_ids: list[int] = [-1] * (n_pref + n_clean)
    cln_idx: list[int] = [-1] * n_pref + list(range(n_clean))
    pos_vals: list[float] = [float(i) for i in range(n_pref)] + [float(n_pref + i) for i in range(n_clean)]

    for b in range(n_blk):
        base = float(n_pref + b * l_len)
        for s_i, s_len in enumerate(full_scales):
            step = float(l_len) / float(s_len)
            kind.extend([2] * int(s_len))
            blk_ids.extend([b] * int(s_len))
            scl_ids.extend([s_i] * int(s_len))
            cln_idx.extend([-1] * int(s_len))
            for u in range(int(s_len)):
                pos_vals.append(base + (float(u) + 0.5) * step - 0.5)

    dev = torch.device(device)
    k_t = torch.tensor(kind, device=dev, dtype=torch.long)
    b_t = torch.tensor(blk_ids, device=dev, dtype=torch.long)
    s_t = torch.tensor(scl_ids, device=dev, dtype=torch.long)
    c_t = torch.tensor(cln_idx, device=dev, dtype=torch.long)
    pos_t = torch.tensor(pos_vals, device=dev, dtype=torch.float32)

    q_k, k_k = k_t[:, None], k_t[None, :]
    q_b, k_b = b_t[:, None], b_t[None, :]
    q_s, k_s = s_t[:, None], s_t[None, :]
    q_c, k_c = c_t[:, None], c_t[None, :]

    allow_pref = (q_k == 0) & (k_k == 0)
    allow_clean = (q_k == 1) & ((k_k == 0) | ((k_k == 1) & (k_c <= q_c)))
    allow_ncm = (q_k == 2) & (
        (k_k == 0)
        | ((k_k == 1) & (k_c < q_b * l_len))
        | ((k_k == 2) & (k_b == q_b) & (k_s <= q_s))
    )
    allow = (allow_pref | allow_clean | allow_ncm).view(1, 1, s_tot, s_tot)
    return allow, pos_t


def _ncm_scale_positions(base_pos: float, scale_len: int, block_len: int, device: torch.device) -> torch.Tensor:
    step = float(block_len) / float(scale_len)
    u = torch.arange(scale_len, device=device, dtype=torch.float32)
    return float(base_pos) + (u + 0.5) * step - 0.5


class _RecurrentNCMBlock(nn.Module):
    """OSAI-style Attention (GQA + Paired DiffAttn + Cross-Loop Q/K + Qwen3 Gate) + QuatGP FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_ff: int,
        n_eff_layers: int,
        *,
        mlp_mode: str = "quat_gp",
        use_diff_attn: bool = True,
        use_cross_loop_attn: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.d_head = self.d_model // self.n_heads
        self.d_kv = self.n_kv_heads * self.d_head
        self.mlp_mode = str(mlp_mode)
        self.use_diff_attn = bool(use_diff_attn and self.n_heads >= 2 and self.n_heads % 2 == 0)
        self.use_cross_loop_attn = bool(use_cross_loop_attn)
        res_std = 0.02 / math.sqrt(2.0 * max(1, n_eff_layers))

        self.ln1 = nn.RMSNorm(self.d_model, eps=1e-6)
        self.w_qkv = nn.Linear(self.d_model, self.d_model + 2 * self.d_kv, bias=False)
        self.w_gate = nn.Linear(self.d_model, self.n_heads, bias=False)
        self.b_gate = nn.Parameter(torch.zeros((self.n_heads,), dtype=torch.float32))
        self.w_o = nn.Linear(self.d_model, self.d_model, bias=False)
        if self.use_diff_attn:
            self.diff_lambda = nn.Parameter(torch.zeros((1, self.n_heads // 2, 2, 1, 1), dtype=torch.float32))
        if self.use_cross_loop_attn:
            self.alpha_loop_q = nn.Parameter(torch.zeros((1,), dtype=torch.float32))
            self.alpha_loop_k = nn.Parameter(torch.zeros((1,), dtype=torch.float32))

        self.ln2 = nn.RMSNorm(self.d_model, eps=1e-6)
        self.w_uv = nn.Linear(self.d_model, 2 * d_ff, bias=False)
        self.w_ffo = nn.Linear(d_ff, self.d_model, bias=False)

        nn.init.normal_(self.w_qkv.weight, std=0.02)
        nn.init.zeros_(self.w_gate.weight)
        nn.init.normal_(self.w_o.weight, std=res_std)
        nn.init.normal_(self.w_uv.weight, std=0.02)
        nn.init.normal_(self.w_ffo.weight, std=res_std)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
        *,
        prev_qk: tuple[torch.Tensor, torch.Tensor] | None = None,
        past_kv: LayerKV | None = None,
        attn_scale: float | torch.Tensor = 1.0,
        ffn_scale: float | torch.Tensor = 1.0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], LayerKV]:
        b_sz, t_len, _ = x.shape
        x1 = self.ln1(x)
        q_raw, k_raw, v_raw = self.w_qkv(x1).split((self.d_model, self.d_kv, self.d_kv), dim=-1)
        q = q_raw.view(b_sz, t_len, self.n_heads, self.d_head).transpose(1, 2)
        k = k_raw.view(b_sz, t_len, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = v_raw.view(b_sz, t_len, self.n_kv_heads, self.d_head).transpose(1, 2)

        if self.use_cross_loop_attn and prev_qk is not None:
            pq, pk = prev_qk
            q = q + self.alpha_loop_q.to(q.dtype) * pq.to(q.dtype)
            k = k + self.alpha_loop_k.to(k.dtype) * pk.to(k.dtype)
        cur_qk = (q, k)

        q, k = rope_qk_interleaved(q, k, cos, sin)
        if past_kv is not None:
            k_all = torch.cat((past_kv[0], k), dim=2)
            v_all = torch.cat((past_kv[1], v), dim=2)
        else:
            k_all, v_all = k, v
        new_kv: LayerKV = (k_all, v_all)

        use_gqa = self.n_heads != self.n_kv_heads
        y_h = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask, enable_gqa=use_gqa)

        if self.use_diff_attn:
            yp = y_h.view(b_sz, self.n_heads // 2, 2, t_len, self.d_head)
            lam = (0.5 * torch.tanh(self.diff_lambda.float())).to(y_h.dtype)
            y0 = yp[:, :, 0] - lam[:, :, 0] * yp[:, :, 1]
            y1 = yp[:, :, 1] - lam[:, :, 1] * yp[:, :, 0]
            y_h = torch.stack((y0, y1), dim=2).reshape(b_sz, self.n_heads, t_len, self.d_head)

        g_l = self.w_gate(x1) + self.b_gate.to(x1.dtype)
        gate = (2.0 * torch.sigmoid(g_l.float())).to(y_h.dtype).transpose(1, 2).unsqueeze(-1)
        y = (y_h * gate).transpose(1, 2).reshape(b_sz, t_len, self.d_model)
        a_out = self.w_o(y)
        x = x + (a_out * attn_scale.to(x.dtype) if isinstance(attn_scale, torch.Tensor) else a_out * float(attn_scale))

        uv = self.w_uv(self.ln2(x))
        h_ff = quat_swiglu_packed(uv) if self.mlp_mode == "quat_gp" else swiglu_packed(uv)
        f_out = self.w_ffo(h_ff)
        x = x + (f_out * ffn_scale.to(x.dtype) if isinstance(ffn_scale, torch.Tensor) else f_out * float(ffn_scale))
        return x, cur_qk, new_kv


class RecurrentBlockNCM(nn.Module):
    """Full Hazy-Research Style Clean-Context Block-AR Multiscale NCM with Deep Recurrent Core."""

    def __init__(self, cfg: RecurrentBlockNCMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        n_eff = cfg.n_preamble + cfg.n_loops * cfg.n_core + cfg.n_coda
        self.n_total_scales = cfg.n_concept_scales + 1  # coarse concept scales + lossless exact-token final scale

        # Exact token embedding for the lossless clean-context history stream
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)

        # Input conditioning for NCM parallel blocks: upsampled coarser concept prefix + scale/slot embeddings
        self.in_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.scale_emb = nn.Embedding(self.n_total_scales, cfg.d_model)
        self.slot_emb = nn.Embedding(cfg.tokens_per_block, cfg.d_model)
        self.bos_concept = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)
        nn.init.normal_(self.in_proj.weight, std=0.02)
        nn.init.normal_(self.scale_emb.weight, std=0.02)
        nn.init.normal_(self.slot_emb.weight, std=0.02)

        self.preamble = nn.ModuleList(
            [
                _RecurrentNCMBlock(
                    cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ff, n_eff,
                    mlp_mode=cfg.mlp_mode, use_diff_attn=cfg.use_diff_attn,
                    use_cross_loop_attn=False,
                )
                for _ in range(cfg.n_preamble)
            ]
        )
        self.core = nn.ModuleList(
            [
                _RecurrentNCMBlock(
                    cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ff, n_eff,
                    mlp_mode=cfg.mlp_mode, use_diff_attn=cfg.use_diff_attn,
                    use_cross_loop_attn=cfg.use_cross_loop_attn,
                )
                for _ in range(cfg.n_core)
            ]
        )
        self.coda = nn.ModuleList(
            [
                _RecurrentNCMBlock(
                    cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ff, n_eff,
                    mlp_mode=cfg.mlp_mode, use_diff_attn=cfg.use_diff_attn,
                    use_cross_loop_attn=False,
                )
                for _ in range(cfg.n_coda)
            ]
        )

        # Per-loop adapters + Huginn Prelude Anchor Injection (anchors deep recurrent passes r=1..R-1)
        n_ad = max(cfg.max_loop_adapters, cfg.n_loops)
        self.loop_step_emb = nn.Parameter(torch.randn(n_ad, 1, 1, cfg.d_model) * 0.01)
        self.loop_attn_scales = nn.Parameter(torch.ones(n_ad, cfg.n_core, dtype=torch.float32))
        self.loop_ffn_scales = nn.Parameter(torch.ones(n_ad, cfg.n_core, dtype=torch.float32))
        if cfg.use_huginn_prelude:
            self.prelude_norm = nn.RMSNorm(cfg.d_model, eps=1e-6)
            self.prelude_alpha = nn.Parameter(torch.zeros((n_ad,), dtype=torch.float32))

        self.final_norm = nn.RMSNorm(cfg.d_model, eps=1e-6)

        # Dedicated discrete code heads per concept scale (parallel 4,096-way classification!)
        self.scale_heads = nn.ModuleList(
            [nn.Linear(cfg.d_model, cfg.codebook_size, bias=False) for _ in cfg.scales]
        )
        for sh in self.scale_heads:
            nn.init.normal_(sh.weight, std=0.02)

        # Lossless exact 64K BPE token head for final scale K (eliminates VQ code/math corruption!)
        self.tok_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        nn.init.normal_(self.tok_head.weight, std=0.02)

        # Precompute per-block slot -> scale_id table and RoPE inv_f
        full_scales = (*cfg.scales, cfg.block_len)
        scale_ids: list[int] = []
        offsets: list[int] = []
        cur_off = 0
        for s_i, s_len in enumerate(full_scales):
            offsets.append(cur_off)
            scale_ids.extend([s_i] * int(s_len))
            cur_off += int(s_len)
        self._scale_offsets = tuple(offsets)
        self.register_buffer("_slot_scale_ids", torch.tensor(scale_ids, dtype=torch.long), persistent=False)
        self.register_buffer(
            "_slot_local_ids", torch.arange(cfg.tokens_per_block, dtype=torch.long), persistent=False
        )
        d_head = cfg.d_model // cfg.n_heads
        inv_f = 1.0 / (10000.0 ** (torch.arange(0, d_head, 2, dtype=torch.float32) / d_head))
        self.register_buffer("_rope_inv_f", inv_f, persistent=False)

    def _rope_from_pos(self, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ang = torch.outer(pos.float(), self._rope_inv_f.to(pos.device))
        return torch.cos(ang).contiguous(), torch.sin(ang).contiguous()

    def build_scale_input(self, s_i: int, prefix_feat: torch.Tensor | None, batch_size: int) -> torch.Tensor:
        """Build the `[B, l_s, D]` input tensor for a single scale `s_i` of ONE block."""
        full_scales = (*self.cfg.scales, self.cfg.block_len)
        s_len = int(full_scales[s_i])
        dev = self.in_proj.weight.device
        dt = self.in_proj.weight.dtype if prefix_feat is None else prefix_feat.dtype
        if s_i == 0:
            chunk = self.bos_concept.to(device=dev, dtype=dt).expand(batch_size, s_len, self.cfg.d_model)
        else:
            assert prefix_feat is not None
            l_len = prefix_feat.shape[1]
            if s_len < l_len:
                pooled = F.adaptive_avg_pool1d(prefix_feat.transpose(1, 2).float(), s_len).transpose(1, 2).to(dt)
            else:
                pooled = prefix_feat
            chunk = self.in_proj(pooled)
        off = self._scale_offsets[s_i]
        s_ids = self._slot_scale_ids[off : off + s_len]
        l_ids = self._slot_local_ids[off : off + s_len]
        return chunk + self.scale_emb(s_ids).to(dt) + self.slot_emb(l_ids).to(dt)

    def build_block_inputs(
        self,
        prefix_feats_per_scale: list[torch.Tensor],
        n_blocks: int,
    ) -> torch.Tensor:
        """Pack `[B*N_blk, L, D]` prefix features per scale into `[B, N_blk * tokens_per_block, D]`."""
        bn, _, d_m = prefix_feats_per_scale[0].shape
        b_sz = bn // int(n_blocks)
        chunks = [
            self.build_scale_input(s_i, None if s_i == 0 else prefix_feats_per_scale[s_i], bn)
            for s_i in range(self.n_total_scales)
        ]
        blk_seq = torch.cat(chunks, dim=1)  # [B*N_blk, tokens_per_block, D]
        return blk_seq.view(b_sz, int(n_blocks) * self.cfg.tokens_per_block, d_m)

    def run_recurrent_trunk(
        self,
        h_in: torch.Tensor,
        attn_mask: torch.Tensor | None,
        pos_ids: torch.Tensor,
        *,
        n_loops: int | None = None,
        past_cache: TrunkKVCache | None = None,
        return_cache: bool = False,
    ) -> tuple[torch.Tensor, TrunkKVCache | None]:
        """Run `Preamble -> Looped Core x R -> Coda` with optional exact incremental KV caching."""
        cur_loops = self.cfg.n_loops if n_loops is None else max(1, int(n_loops))
        cos, sin = self._rope_from_pos(pos_ids)
        new_cache: TrunkKVCache | None = {"pre": [], "core": [], "coda": []} if return_cache else None

        h = h_in
        for idx, ly in enumerate(self.preamble):
            pkv = None if past_cache is None else past_cache["pre"][idx]
            h, _, nkv = ly(h, cos, sin, attn_mask, past_kv=pkv)
            if new_cache is not None:
                new_cache["pre"].append(nkv)
        h_pre = h

        n_ad = self.loop_step_emb.shape[0]
        n_core = len(self.core)
        loop_qk: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * n_core
        for r in range(cur_loops):
            ad_idx = min(r, n_ad - 1)
            extra = max(0, r - (n_ad - 1))
            extrap_scale = (float(self.cfg.loop_extrap_decay) ** extra) if extra > 0 else 1.0
            if self.cfg.use_huginn_prelude and r >= 1:
                h = h + (self.prelude_alpha[ad_idx].to(h.dtype) * extrap_scale) * self.prelude_norm(h_pre)
            if extra == 0:
                h = h + self.loop_step_emb[ad_idx].to(h.dtype)
            for i, ly in enumerate(self.core):
                a_sc = self.loop_attn_scales[ad_idx, i] * extrap_scale
                f_sc = self.loop_ffn_scales[ad_idx, i] * extrap_scale
                c_idx = r * n_core + i
                pkv = None if past_cache is None else past_cache["core"][c_idx]
                h, cur_qk, nkv = ly(
                    h,
                    cos,
                    sin,
                    attn_mask,
                    prev_qk=loop_qk[i] if self.cfg.use_cross_loop_attn else None,
                    past_kv=pkv,
                    attn_scale=a_sc,
                    ffn_scale=f_sc,
                )
                if self.cfg.use_cross_loop_attn:
                    loop_qk[i] = cur_qk
                if new_cache is not None:
                    new_cache["core"].append(nkv)

        for idx, ly in enumerate(self.coda):
            pkv = None if past_cache is None else past_cache["coda"][idx]
            h, _, nkv = ly(h, cos, sin, attn_mask, past_kv=pkv)
            if new_cache is not None:
                new_cache["coda"].append(nkv)
        return self.final_norm(h), new_cache

    def forward_blocks(
        self,
        x_blocks: torch.Tensor,
        rvq: MultiscaleRVQTokenizer,
        *,
        prefix_embeds: torch.Tensor | None = None,
        n_loops: int | None = None,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Teacher-forced Stage-2 training forward over `x_blocks: [B, N_blk, L]`.

        Computes the mathematically exact, leak-free generative ELBO upper bound per token:
          `elbo_nll = (sum_{s=0}^{K-1} l_s * CE_s) / L + CE_tok`
        alongside individual scale CEs and concept hidden states (exposed for Vision-Concept JEPA).
        """
        b_sz, n_blk, l_len = x_blocks.shape
        assert l_len == self.cfg.block_len
        x_flat = x_blocks.reshape(b_sz * n_blk, l_len)

        with torch.no_grad():
            codes_list, prefix_feats = rvq.encode_to_codes(x_flat)
            last_cb = rvq.codebooks[-1]
            assert isinstance(last_cb, _ScaleCodebook)
            full_concept_feat = prefix_feats[-1] + last_cb.lookup_and_upsample(codes_list[-1], l_len)
            prefix_feats_all = [*prefix_feats, full_concept_feat]

        h_ncm = self.build_block_inputs(prefix_feats_all, n_blk)
        dt = h_ncm.dtype
        parts: list[torch.Tensor] = []
        n_pref = 0
        if prefix_embeds is not None:
            n_pref = int(prefix_embeds.shape[1])
            parts.append(prefix_embeds.to(dt))

        n_clean = 0
        if n_blk > 1:
            clean_ids = x_blocks[:, :-1, :].reshape(b_sz, (n_blk - 1) * l_len)
            h_clean = self.tok_emb(clean_ids).to(dt)
            n_clean = int(h_clean.shape[1])
            parts.append(h_clean)

        parts.append(h_ncm)
        h_in = torch.cat(parts, dim=1)
        mask, pos_ids = build_clean_ncm_mask_and_pos(
            n_blk,
            self.cfg.scales,
            l_len,
            n_prefix=n_pref,
            n_clean_tokens=n_clean,
            device=x_blocks.device,
        )
        h_out, _ = self.run_recurrent_trunk(h_in, mask, pos_ids, n_loops=n_loops)
        h_blk = h_out[:, n_pref + n_clean :, :].reshape(b_sz * n_blk, self.cfg.tokens_per_block, self.cfg.d_model)

        offset = 0
        scale_losses: list[torch.Tensor] = []
        concept_nll_sum = h_blk.new_zeros((), dtype=torch.float32)
        for s_i, s_len in enumerate(self.cfg.scales):
            h_s = h_blk[:, offset : offset + s_len, :]
            logits_s = self.scale_heads[s_i](h_s).float()
            loss_s = F.cross_entropy(logits_s.reshape(-1, self.cfg.codebook_size), codes_list[s_i].reshape(-1))
            scale_losses.append(loss_s)
            concept_nll_sum = concept_nll_sum + (float(s_len) / float(l_len)) * loss_s
            offset += s_len

        h_tok = h_blk[:, offset : offset + l_len, :]
        tok_ce = chunked_linear_ce(h_tok, self.tok_head.weight, x_flat, ignore_index=ignore_index)
        elbo_nll = concept_nll_sum + tok_ce
        scale_ce_mean = sum(scale_losses[1:], scale_losses[0]) / float(len(scale_losses))
        # Exact ELBO + optional mild coarse-scale balance so early macro scales converge rapidly
        train_loss = elbo_nll + float(self.cfg.coarse_balance_weight) * scale_ce_mean
        stats: dict[str, Any] = {
            "elbo_nll": elbo_nll.detach(),
            "concept_nll": concept_nll_sum.detach(),
            "tok_ce": tok_ce.detach(),
            "scale_ce": scale_ce_mean.detach(),
            "per_scale_ce": [float(s.detach().item()) for s in scale_losses],
            "h_blk_concepts": h_blk[:, :offset, :],  # exposed for Vision-Concept JEPA bridge!
        }
        return train_loss, stats

    @torch.no_grad()
    def prefill_clean_context(
        self,
        *,
        clean_ids: torch.Tensor | None = None,
        prefix_embeds: torch.Tensor | None = None,
        n_loops: int | None = None,
        past_cache: TrunkKVCache | None = None,
        past_pos_offset: int = 0,
    ) -> tuple[TrunkKVCache | None, int]:
        """Prefill/append prefix and/or exact clean context tokens into incremental KV cache."""
        parts: list[torch.Tensor] = []
        n_pref = 0
        dt = self.tok_emb.weight.dtype
        dev = self.tok_emb.weight.device
        if prefix_embeds is not None and prefix_embeds.shape[1] > 0:
            n_pref = int(prefix_embeds.shape[1])
            parts.append(prefix_embeds.to(device=dev, dtype=dt))
        n_clean = 0
        if clean_ids is not None and clean_ids.shape[1] > 0:
            n_clean = int(clean_ids.shape[1])
            parts.append(self.tok_emb(clean_ids).to(dt))
        if not parts:
            return past_cache, past_pos_offset

        h_in = torch.cat(parts, dim=1)
        t_new = n_pref + n_clean
        t_past = 0 if past_cache is None else int(past_cache["pre"][0][0].shape[2])
        pos_ids = torch.arange(past_pos_offset, past_pos_offset + t_new, device=dev, dtype=torch.float32)

        # Build `[1, 1, t_new, t_past + t_new]` mask:
        # Prefix attends only to prefix; clean tokens attend to all past + prefix + causal self!
        mask = torch.zeros((1, 1, t_new, t_past + t_new), device=dev, dtype=torch.bool)
        if n_pref > 0:
            mask[:, :, :n_pref, t_past : t_past + n_pref] = True
        if n_clean > 0:
            mask[:, :, n_pref:, : t_past + n_pref] = True
            tril = torch.tril(torch.ones((n_clean, n_clean), device=dev, dtype=torch.bool))
            mask[:, :, n_pref:, t_past + n_pref :] = tril

        _, new_cache = self.run_recurrent_trunk(
            h_in, mask, pos_ids, n_loops=n_loops, past_cache=past_cache, return_cache=True
        )
        return new_cache, past_pos_offset + t_new

    @torch.no_grad()
    def generate_block_parallel(
        self,
        rvq: MultiscaleRVQTokenizer,
        *,
        batch_size: int = 1,
        context_tokens: torch.Tensor | None = None,
        prefix_embeds: torch.Tensor | None = None,
        past_cache: TrunkKVCache | None = None,
        past_pos_offset: int = 0,
        n_loops: int | None = None,
        temperature: float = 0.0,
        use_kv_cache: bool = True,
        commit_to_cache: bool = False,
        device: torch.device | str = "cuda",
    ) -> tuple[torch.Tensor, list[torch.Tensor], TrunkKVCache | None, int]:
        """Generate an entire `L = 64`-token block in ONLY `7` parallel passes (`+1` optional cache commit)!"""
        l_len = self.cfg.block_len
        d_m = self.cfg.d_model
        dev = torch.device(device)
        dt = self.tok_emb.weight.dtype
        full_scales = (*self.cfg.scales, l_len)

        if context_tokens is not None:
            batch_size = int(context_tokens.shape[0])
        elif prefix_embeds is not None:
            batch_size = int(prefix_embeds.shape[0])
        elif past_cache is not None:
            batch_size = int(past_cache["pre"][0][0].shape[0])

        h_acc = torch.zeros((batch_size, l_len, d_m), device=dev, dtype=dt)
        gen_codes: list[torch.Tensor] = []

        if use_kv_cache:
            # 1. Prefill prefix + clean context once (if not already passed in)
            ctx_cache = past_cache
            base_pos = int(past_pos_offset)
            if ctx_cache is None and (prefix_embeds is not None or context_tokens is not None):
                ctx_cache, base_pos = self.prefill_clean_context(
                    clean_ids=context_tokens,
                    prefix_embeds=prefix_embeds,
                    n_loops=n_loops,
                    past_cache=None,
                    past_pos_offset=0,
                )

            # 2. Step through scales `0..K` incrementally: each scale attends unmasked to `blk_cache` + self!
            blk_cache = ctx_cache
            for s_i, s_len in enumerate(full_scales):
                h_s_in = self.build_scale_input(s_i, None if s_i == 0 else h_acc, batch_size)
                pos_s = _ncm_scale_positions(float(base_pos), s_len, l_len, dev)
                h_s_out, blk_cache = self.run_recurrent_trunk(
                    h_s_in,
                    attn_mask=None,  # ALL past + coarser scales + same-scale slots are 100% visible!
                    pos_ids=pos_s,
                    n_loops=n_loops,
                    past_cache=blk_cache,
                    return_cache=(s_i < len(full_scales) - 1),
                )
                if s_i < len(self.cfg.scales):
                    logits_s = self.scale_heads[s_i](h_s_out).float()
                    if temperature > 0.0:
                        probs = F.softmax(logits_s / temperature, dim=-1)
                        codes_s = torch.multinomial(probs.reshape(-1, probs.size(-1)), 1).view(batch_size, s_len)
                    else:
                        codes_s = logits_s.argmax(dim=-1)
                    gen_codes.append(codes_s)
                    cb = rvq.codebooks[s_i]
                    assert isinstance(cb, _ScaleCodebook)
                    h_acc = h_acc + cb.lookup_and_upsample(codes_s, l_len).to(dt)
                else:
                    tok_logits = F.linear(h_s_out, self.tok_head.weight.to(h_s_out.dtype)).float()
                    if temperature > 0.0:
                        probs = F.softmax(tok_logits / temperature, dim=-1)
                        out_toks = torch.multinomial(probs.reshape(-1, probs.size(-1)), 1).view(batch_size, l_len)
                    else:
                        out_toks = tok_logits.argmax(dim=-1)
                    if commit_to_cache:
                        # Discard temporary 127-slot scratch cache; append ONLY the 64 clean exact tokens!
                        ctx_cache, base_pos = self.prefill_clean_context(
                            clean_ids=out_toks,
                            n_loops=n_loops,
                            past_cache=ctx_cache,
                            past_pos_offset=base_pos,
                        )
                    return out_toks, gen_codes, ctx_cache, base_pos
            raise RuntimeError("Unreachable")

        # Reference uncached path (used for exact numerical parity verification!)
        n_pref = 0 if prefix_embeds is None else int(prefix_embeds.shape[1])
        n_clean = 0 if context_tokens is None else int(context_tokens.shape[1])
        gen_prefix_feats: list[torch.Tensor] = []
        for s_i, s_len in enumerate(full_scales):
            gen_prefix_feats.append(h_acc.clone())
            padded_pref = gen_prefix_feats + [h_acc] * (len(full_scales) - len(gen_prefix_feats))
            cur_blk_h = self.build_block_inputs(padded_pref, 1)
            parts: list[torch.Tensor] = []
            if prefix_embeds is not None:
                parts.append(prefix_embeds.to(dt))
            if context_tokens is not None and n_clean > 0:
                parts.append(self.tok_emb(context_tokens).to(dt))
            parts.append(cur_blk_h)
            h_in = torch.cat(parts, dim=1)

            # Build exact mask for `[prefix, clean(n_clean), ncm(1 block)]`
            s_tot = h_in.shape[1]
            mask = torch.zeros((1, 1, s_tot, s_tot), device=dev, dtype=torch.bool)
            if n_pref > 0:
                mask[:, :, :n_pref, :n_pref] = True
            if n_clean > 0:
                mask[:, :, n_pref : n_pref + n_clean, :n_pref] = True
                tril = torch.tril(torch.ones((n_clean, n_clean), device=dev, dtype=torch.bool))
                mask[:, :, n_pref : n_pref + n_clean, n_pref : n_pref + n_clean] = tril
            ncm_off = n_pref + n_clean
            mask[:, :, ncm_off:, :ncm_off] = True
            s_ids_t = self._slot_scale_ids.to(dev)
            mask[:, :, ncm_off:, ncm_off:] = s_ids_t[None, :] <= s_ids_t[:, None]

            pos_parts: list[torch.Tensor] = [
                torch.arange(0, n_pref + n_clean, device=dev, dtype=torch.float32),
            ]
            for sl in full_scales:
                pos_parts.append(_ncm_scale_positions(float(n_pref + n_clean), sl, l_len, dev))
            pos_ids = torch.cat(pos_parts, dim=0)

            h_out, _ = self.run_recurrent_trunk(h_in, mask, pos_ids, n_loops=n_loops)
            cur_out = h_out[:, ncm_off:, :]
            off = self._scale_offsets[s_i]
            h_s = cur_out[:, off : off + s_len, :]
            if s_i < len(self.cfg.scales):
                logits_s = self.scale_heads[s_i](h_s).float()
                codes_s = logits_s.argmax(dim=-1)
                gen_codes.append(codes_s)
                cb = rvq.codebooks[s_i]
                assert isinstance(cb, _ScaleCodebook)
                h_acc = h_acc + cb.lookup_and_upsample(codes_s, l_len).to(dt)
            else:
                tok_logits = F.linear(h_s, self.tok_head.weight.to(h_s.dtype)).float()
                return tok_logits.argmax(dim=-1), gen_codes, None, n_pref + n_clean + l_len
        raise RuntimeError("Unreachable")

    def save_safetensors_dir(self, out_dir: str | Path, *, extra: dict[str, Any] | None = None) -> Path:
        from safetensors.torch import save_file  # type: ignore[import-not-found]

        dst = Path(out_dir)
        dst.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(sd, str(dst / "ncm_model.safetensors"))
        meta: dict[str, Any] = {"cfg": asdict(self.cfg)}
        if extra:
            meta["extra"] = extra
        (dst / "ncm_config.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return dst

    @classmethod
    def load_safetensors_dir(
        cls, ckpt_dir: str | Path, *, device: torch.device | str = "cpu"
    ) -> tuple[RecurrentBlockNCM, dict[str, Any]]:
        from safetensors.torch import load_file  # type: ignore[import-not-found]

        root = Path(ckpt_dir)
        meta: dict[str, Any] = json.loads((root / "ncm_config.json").read_text(encoding="utf-8"))
        cfg = RecurrentBlockNCMConfig.from_dict(meta["cfg"])
        model = cls(cfg)
        sd = load_file(str(root / "ncm_model.safetensors"), device="cpu")
        model.load_state_dict(sd, strict=True)
        return model.to(device), meta


class VisionNCMJepaBridge(nn.Module):
    """Bridges a 2D Multiscale `NativePatchViT` Vision Pyramid with the 1D NCM Concept Pyramid via EMA-JEPA.

    - Extracts a 2D multiscale visual concept pyramid `(1x1, 2x2, 4x4, 8x8)` = `85` spatial visual
      concepts + `1` cross-attended global `pred_c` text-concept summary token (`86` prefix slots).
    - Aligns visual concepts <-> NCM text concepts in a shared `d_jepa = 192` isotropic latent space
      via genuine masked spatial Image I-JEPA + Bidirectional `V <-> C` predictors + symmetric
      InfoNCE + 17-knot Triton SIGReg.
    - Projects visual concepts via an anti-collapse, zero-bias LayerNorm+Tanh connector into
      `RecurrentBlockNCM`'s native prefix Block `-1` with scale-invariant cosine isometry loss.
    """

    def __init__(
        self,
        vis_cfg: VisionJepaConfig,
        d_ncm: int,
    ) -> None:
        super().__init__()
        self.vis_cfg = copy.deepcopy(vis_cfg)
        self.d_ncm = int(d_ncm)
        d_vis = vis_cfg.d_vis
        d_j = vis_cfg.d_jepa

        self.vision_encoder = NativePatchViT(vis_cfg)
        self.ema_vision_encoder = copy.deepcopy(self.vision_encoder)
        for p in self.ema_vision_encoder.parameters():
            p.requires_grad_(False)

        # Shared d_jepa=192 concept projectors for BOTH Vision pyramid & Text NCM concept pyramid
        self.vis_to_jepa = nn.Sequential(nn.RMSNorm(d_vis, eps=1e-6), nn.Linear(d_vis, d_j, bias=False))
        self.txt_to_jepa = nn.Sequential(nn.RMSNorm(self.d_ncm, eps=1e-6), nn.Linear(self.d_ncm, d_j, bias=False))
        self.ema_vis_to_jepa = copy.deepcopy(self.vis_to_jepa)
        for p in self.ema_vis_to_jepa.parameters():
            p.requires_grad_(False)

        # Genuine masked spatial Image I-JEPA predictor + Bidirectional V <-> C Cross-Attention Predictors
        self.mask_token = nn.Parameter(torch.randn(1, 1, d_j) * 0.02)
        self.row_pos_emb = nn.Embedding(vis_cfg.max_grid_size, d_j)
        self.col_pos_emb = nn.Embedding(vis_cfg.max_grid_size, d_j)
        nn.init.normal_(self.row_pos_emb.weight, std=0.02)
        nn.init.normal_(self.col_pos_emb.weight, std=0.02)
        self.img_jepa_pred = _CrossModalPredictor(d_j, n_heads=vis_cfg.predictor_heads, depth=vis_cfg.predictor_depth)

        self.v2c_query = nn.Parameter(torch.randn(1, 1, d_j) * 0.02)
        self.c2v_query = nn.Parameter(torch.randn(1, 1, d_j) * 0.02)
        self.v2c_pred = _CrossModalPredictor(d_j, n_heads=vis_cfg.predictor_heads, depth=vis_cfg.predictor_depth)
        self.c2v_pred = _CrossModalPredictor(d_j, n_heads=vis_cfg.predictor_heads, depth=vis_cfg.predictor_depth)
        self.logit_scale = nn.Parameter(torch.full((1,), math.log(10.0), dtype=torch.float32))

        # Anti-collapse Visual-Concept -> NCM Prefix Block `-1` connector (zero-bias LN + odd Tanh!)
        self.conn_lin1 = nn.Linear(d_vis + d_j, self.d_ncm, bias=False)
        self.conn_lin2 = nn.Linear(self.d_ncm, self.d_ncm, bias=False)
        self.conn_skip = nn.Linear(d_j, self.d_ncm, bias=False)
        self.conn_glob = nn.Linear(d_j, self.d_ncm, bias=False)
        self.conn_scale = nn.Parameter(torch.full((1,), 0.40, dtype=torch.float32))
        self.vis_scale_emb = nn.Embedding(5, self.d_ncm)  # 4 pyramid scales + 1 global pred_c slot
        for m in (self.conn_lin1, self.conn_lin2):
            nn.init.normal_(m.weight, std=0.02)
        for m in (self.conn_skip, self.conn_glob):
            nn.init.normal_(m.weight, std=1.0 / math.sqrt(float(d_j)))
        nn.init.normal_(self.vis_scale_emb.weight, std=0.01)

        t_sig = torch.linspace(0.0, 3.0, 17, dtype=torch.float32)
        dt_sig = 3.0 / 16.0
        w_sig = torch.full((17,), 2.0 * dt_sig, dtype=torch.float32)
        w_sig[0] = dt_sig
        w_sig[-1] = dt_sig
        phi_sig = torch.exp(-t_sig.square() / 2.0)
        self.register_buffer("_sig_t", t_sig, persistent=False)
        self.register_buffer("_sig_phi", phi_sig, persistent=False)
        self.register_buffer("_sig_w", w_sig * phi_sig, persistent=False)

    @torch.no_grad()
    def update_ema_(self, tau: float | None = None) -> None:
        t_val = float(self.vis_cfg.ema_tau if tau is None else tau)
        for po, pe in zip(self.vision_encoder.parameters(), self.ema_vision_encoder.parameters(), strict=True):
            pe.data.mul_(t_val).add_(po.data, alpha=1.0 - t_val)
        for po, pe in zip(self.vis_to_jepa.parameters(), self.ema_vis_to_jepa.parameters(), strict=True):
            pe.data.mul_(t_val).add_(po.data, alpha=1.0 - t_val)

    def _build_vis_pyramid(self, h_grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool `[B, N_m, D]` merged spatial tokens into 2D pyramid `(1x1, 2x2, 4x4, 8x8)` = 85 concepts."""
        b_sz, n_v, d_v = h_grid.shape
        side = max(1, math.isqrt(n_v))
        if side * side == n_v and side >= 8:
            g2d = h_grid.transpose(1, 2).reshape(b_sz, d_v, side, side).float()
            p1 = F.adaptive_avg_pool2d(g2d, (1, 1)).flatten(2).transpose(1, 2)
            p2 = F.adaptive_avg_pool2d(g2d, (2, 2)).flatten(2).transpose(1, 2)
            p4 = F.adaptive_avg_pool2d(g2d, (4, 4)).flatten(2).transpose(1, 2)
            p8 = F.adaptive_avg_pool2d(g2d, (8, 8)).flatten(2).transpose(1, 2)
            pyr = torch.cat((p1, p2, p4, p8), dim=1).to(h_grid.dtype)
            s_ids = torch.cat(
                [
                    torch.full((c,), idx, device=h_grid.device, dtype=torch.long)
                    for idx, c in enumerate((1, 4, 16, 64))
                ]
            )
            return pyr, s_ids
        p1 = h_grid.mean(dim=1, keepdim=True)
        pyr = torch.cat((p1, h_grid), dim=1)
        s_ids = torch.cat(
            (
                torch.zeros((1,), device=h_grid.device, dtype=torch.long),
                torch.full((n_v,), 3, device=h_grid.device, dtype=torch.long),
            )
        )
        return pyr, s_ids

    def encode_visual_prefix(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode `[B, 3, H, W]` -> `(prefix_embeds [B, 86, d_ncm], z_vis_pyr [B, 85, d_j], pred_c [B, d_j])`.

        Places the cross-attended global `pred_c` text-concept summary LAST (index `-1`), directly
        adjacent to Block 0's Scale-0 `bos_concept` token!
        """
        _, merged, _, _ = self.vision_encoder(images)
        h_pyr, s_ids = self._build_vis_pyramid(merged)
        z_pyr = self.vis_to_jepa(h_pyr)  # [B, 85, d_j]
        pred_c = self.v2c_pred(self.v2c_query.expand(images.shape[0], 1, -1), z_pyr).squeeze(1)  # [B, d_j]

        h_n = F.layer_norm(h_pyr.float(), (h_pyr.size(-1),)).to(h_pyr.dtype)
        z_n = F.layer_norm(z_pyr.float(), (z_pyr.size(-1),)).to(h_pyr.dtype)
        comb = torch.cat((h_n, z_n), dim=-1)
        mlp_out = self.conn_lin2(torch.tanh(self.conn_lin1(comb).float()).to(h_pyr.dtype))
        skip_out = self.conn_skip(z_n)
        pyr_out = F.layer_norm((mlp_out + skip_out).float(), (self.d_ncm,)).to(h_pyr.dtype)

        p_n = F.layer_norm(pred_c.float(), (pred_c.size(-1),)).to(h_pyr.dtype)
        glob_out = F.layer_norm(self.conn_glob(p_n).unsqueeze(1).float(), (self.d_ncm,)).to(h_pyr.dtype)

        sc = self.conn_scale.float().clamp(0.25, 0.70).to(h_pyr.dtype)
        all_ids = torch.cat((s_ids, torch.full((1,), 4, device=images.device, dtype=torch.long)))
        prefix = torch.cat((pyr_out, glob_out), dim=1) * sc + self.vis_scale_emb(all_ids).to(h_pyr.dtype)
        return prefix, z_pyr, pred_c

    def compute_bridge_losses(
        self,
        images: torch.Tensor,
        txt_concepts: torch.Tensor,
        prefix_embeds: torch.Tensor,
        z_vis_pyr: torch.Tensor,
        pred_c: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Joint Masked Image I-JEPA + Bidirectional V<->C JEPA + InfoNCE + Isometry + SIGReg."""
        b_sz = images.shape[0]
        # 1. Genuine masked spatial Image I-JEPA (predict stop-grad EMA patch latents from visible context)
        patches, rp, cp, gh, gw = self.vision_encoder.patchify(images)
        n_patches = gh * gw
        n_mask = max(1, min(n_patches - 1, round(n_patches * self.vis_cfg.mask_ratio)))
        perm = torch.randperm(n_patches, device=images.device)
        ctx_idx = perm[n_mask:].sort().values
        tgt_idx = perm[:n_mask].sort().values

        ctx_feats = self.vision_encoder.encode_patches(patches, rp, cp, keep_indices=ctx_idx)
        z_ctx = self.vis_to_jepa(ctx_feats)
        with torch.no_grad():
            t_patches, t_rp, t_cp, _, _ = self.ema_vision_encoder.patchify(images)
            t_all = self.ema_vision_encoder.encode_patches(t_patches, t_rp, t_cp)
            t_merged = self.ema_vision_encoder.merge_spatial(t_all, gh, gw)
            z_tgt_patch = self.ema_vis_to_jepa(t_all).index_select(1, tgt_idx)
            ema_pyr, _ = self._build_vis_pyramid(t_merged)
            z_vis_tgt_pool = self.ema_vis_to_jepa(ema_pyr).mean(dim=1, keepdim=True)  # [B, 1, d_j]

        pos_q = self.row_pos_emb(rp.index_select(0, tgt_idx).clamp_max(self.vis_cfg.max_grid_size - 1)) + (
            self.col_pos_emb(cp.index_select(0, tgt_idx).clamp_max(self.vis_cfg.max_grid_size - 1))
        )
        queries = self.mask_token.expand(b_sz, tgt_idx.numel(), -1) + pos_q.unsqueeze(0)
        z_pred_img = self.img_jepa_pred(queries, z_ctx)
        l_ijepa = F.smooth_l1_loss(
            F.layer_norm(z_pred_img.float(), (self.vis_cfg.d_jepa,)),
            F.layer_norm(z_tgt_patch.detach().float(), (self.vis_cfg.d_jepa,)),
        )

        # 2. Bidirectional Cross-Modal Vision-Concept <-> Text-Concept JEPA
        z_txt_all = self.txt_to_jepa(txt_concepts)  # [B, N_c, d_j]
        z_c_pool = 0.5 * (z_txt_all[:, 0, :] + z_txt_all.mean(dim=1))  # scale-0 macro + multiscale summary
        l_v2c = F.smooth_l1_loss(
            F.layer_norm(pred_c.float(), (self.vis_cfg.d_jepa,)),
            F.layer_norm(z_c_pool.detach().float(), (self.vis_cfg.d_jepa,)),
        )
        pred_v = self.c2v_pred(self.c2v_query.expand(b_sz, 1, -1), z_txt_all)
        l_c2v = F.smooth_l1_loss(
            F.layer_norm(pred_v.float(), (self.vis_cfg.d_jepa,)),
            F.layer_norm(z_vis_tgt_pool.detach().float(), (self.vis_cfg.d_jepa,)),
        )

        # Symmetric InfoNCE retrieval anchor between Visual Concepts (`pred_c`) and Text Concepts (`z_c_pool`)
        if b_sz > 1:
            scale = self.logit_scale.float().exp().clamp(1.0, 50.0)
            v_u = F.normalize(pred_c.float(), dim=-1, eps=1e-6)
            c_u = F.normalize(z_c_pool.float(), dim=-1, eps=1e-6)
            logits_vc = torch.matmul(v_u, c_u.t()) * scale
            lbl = torch.arange(b_sz, device=images.device)
            l_nce = 0.5 * (F.cross_entropy(logits_vc, lbl) + F.cross_entropy(logits_vc.t(), lbl))
        else:
            l_nce = images.new_zeros((), dtype=torch.float32)

        # 3. Anti-collapse connector isometry (spatial pyramid at `[:, :-1, :]`, global `pred_c` at `[:, -1, :]`)
        l_iso, post_off_cos = connector_isometry_loss(prefix_embeds, z_vis_pyr, pred_c)

        # 4. Joint isotropic Gaussian SIGReg over cat([z_vis_pyr, z_txt_all])
        z_both = torch.cat((z_vis_pyr.float(), z_txt_all.float()), dim=1)
        z_n = F.rms_norm(z_both, (z_both.size(-1),)).reshape(1, -1, z_both.size(-1))
        dirs = torch.randn(z_n.size(-1), 64, device=images.device, dtype=torch.float32)
        dirs = dirs / dirs.norm(p=2, dim=0).clamp_min(1e-8)
        l_sig = sigreg_char_fn(z_n @ dirs, self._sig_t, self._sig_phi, self._sig_w) / max(
            1.0, float(z_n.size(1)) / 128.0
        )

        total = l_ijepa + l_v2c + l_c2v + 1.0 * l_nce + 3.0 * l_iso + 0.05 * l_sig
        return total, {
            "img_jepa": float(l_ijepa.detach().item()),
            "v2c": float(l_v2c.detach().item()),
            "c2v": float(l_c2v.detach().item()),
            "nce": float(l_nce.detach().item()),
            "iso": float(l_iso.detach().item()),
            "vis_off_cos": float(post_off_cos),
            "sig": float(l_sig.detach().item()),
        }

    def save_safetensors_dir(self, out_dir: str | Path) -> Path:
        from safetensors.torch import save_file  # type: ignore[import-not-found]

        dst = Path(out_dir)
        dst.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(sd, str(dst / "vision_ncm_jepa.safetensors"))
        meta = {"vis_cfg": asdict(self.vis_cfg), "d_ncm": self.d_ncm}
        (dst / "vision_ncm_jepa_config.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return dst

    @classmethod
    def load_safetensors_dir(
        cls, ckpt_dir: str | Path, *, device: torch.device | str = "cpu"
    ) -> VisionNCMJepaBridge:
        from safetensors.torch import load_file  # type: ignore[import-not-found]

        root = Path(ckpt_dir)
        meta = json.loads((root / "vision_ncm_jepa_config.json").read_text(encoding="utf-8"))
        bridge = cls(VisionJepaConfig.from_dict(meta["vis_cfg"]), int(meta["d_ncm"]))
        sd = load_file(str(root / "vision_ncm_jepa.safetensors"), device="cpu")
        bridge.load_state_dict(sd, strict=True)
        return bridge.to(device)
