"""Exact Batched KV-Cache + Incremental Engram/Looped-Core Decode Engine for `SeedV0Model`.

Supports:
  - Looped Core (`R = 1, 2, 3, 4+`) with independent KV cache slots per effective layer
  - Value Residuals (`use_value_residual=True`, Layer-0 raw `V` blended per step before caching)
  - Ring-factored GQA (`n_rings >= 1`, `n_head_groups >= 1`) with per-sequence RoPE positions
  - Exact incremental Engram hashing (`tok_hist`) + causal `dwconv1d` state buffers
  - Per-Layer Embeddings (`ple_bank`) and Block Attention Residuals (`BlockAttnResQuery`)
  - Left-padded batched prefill + fast `T=1` decode for 10x-30x faster RLVR rollouts
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from experiments.seed_v0_cpt.engram import EngramBank, EngramSiteGate
from experiments.seed_v0_cpt.kernels import (
    causal_dwconv1d_silu_add,
    engram_dot_gate,
    ring_rmsnorm,
)
from experiments.seed_v0_cpt.model import (
    BlockAttnResQuery,
    RingCanonConv1d,
    SeedV0Layer,
    SeedV0Model,
    SparseQuatMoE,
    _RingGQAGroup,
    _scale_by_ring_alphas,
)


def _apply_rope_pos(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    pos_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply interleaved RoPE using per-sequence `pos_ids` (`[B, T]`)."""
    c = cos_table[pos_ids].to(q.dtype).unsqueeze(1)  # [B, 1, T, D/2]
    s = sin_table[pos_ids].to(q.dtype).unsqueeze(1)
    q1, q2 = q[..., ::2], q[..., 1::2]
    k1, k2 = k[..., ::2], k[..., 1::2]
    q_rot = torch.stack((q1 * c - q2 * s, q1 * s + q2 * c), dim=-1).flatten(-2)
    k_rot = torch.stack((k1 * c - k2 * s, k1 * s + k2 * c), dim=-1).flatten(-2)
    return q_rot, k_rot


class SeedV0KVCache:
    """Pre-allocated batched KV + Engram causal-conv state for exact incremental decode."""

    def __init__(
        self,
        model: SeedV0Model,
        batch_size: int,
        max_seq_len: int,
        *,
        n_loops: int | None = None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.batch_size = int(batch_size)
        self.max_seq_len = int(max_seq_len)
        self.n_loops = model.cfg.n_loops if n_loops is None else int(n_loops)
        self.device = device
        self.dtype = dtype
        self.seq_pos: int = 0
        self.pad_lens = torch.zeros((batch_size,), device=device, dtype=torch.long)

        # Build effective layer layout matching model.run_trunk
        eff_layers: list[SeedV0Layer] = []
        if model.is_looped:
            eff_layers.extend(model.block_layers[0])
            for _ in range(self.n_loops):
                eff_layers.extend(model.block_layers[1])
            eff_layers.extend(model.block_layers[2])
        else:
            eff_layers.extend(model.all_layers())

        self.k_caches: list[list[torch.Tensor]] = []
        self.v_caches: list[list[torch.Tensor]] = []
        self.canon_a_states: list[torch.Tensor | None] = []
        self.canon_c_states: list[torch.Tensor | None] = []
        d_model = model.d_model
        for ly in eff_layers:
            lk: list[torch.Tensor] = []
            lv: list[torch.Tensor] = []
            for grp in ly.attn.head_groups:
                assert isinstance(grp, _RingGQAGroup)
                lk.append(
                    torch.zeros(
                        (batch_size, grp.n_kv_heads, max_seq_len, grp.d_head),
                        device=device,
                        dtype=dtype,
                    )
                )
                lv.append(
                    torch.zeros(
                        (batch_size, grp.n_kv_heads, max_seq_len, grp.d_head),
                        device=device,
                        dtype=dtype,
                    )
                )
            self.k_caches.append(lk)
            self.v_caches.append(lv)
            if ly.canon_a is not None:
                k_prev_a = max(0, int(ly.canon_a.kernel_size) - 1)
                self.canon_a_states.append(
                    torch.zeros((batch_size, k_prev_a, d_model), device=device, dtype=dtype)
                )
            else:
                self.canon_a_states.append(None)
            if ly.canon_c is not None:
                k_prev_c = max(0, int(ly.canon_c.kernel_size) - 1)
                self.canon_c_states.append(
                    torch.zeros((batch_size, k_prev_c, d_model), device=device, dtype=dtype)
                )
            else:
                self.canon_c_states.append(None)

        # Engram token history ring & per-(bank, site) causal dwconv1d states
        self.max_engram_offset = max(
            (int(bank._max_offset) for bank in model.engram_banks), default=0
        )
        self.tok_hist = torch.zeros(
            (batch_size, self.max_engram_offset), device=device, dtype=torch.long
        )
        self.conv_states: dict[tuple[int, int], torch.Tensor] = {}
        for bi, bank in enumerate(model.engram_banks):
            assert isinstance(bank, EngramBank)
            for si, sg in enumerate(bank.site_gates):
                assert isinstance(sg, EngramSiteGate)
                k_prev = max(0, int(sg.conv_kernel) - 1)
                self.conv_states[(bi, si)] = torch.zeros(
                    (batch_size, k_prev, d_model), device=device, dtype=dtype
                )


def _attn_group_cached(
    grp: _RingGQAGroup,
    x: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    *,
    seq_pos: int,
    pos_ids: torch.Tensor,
    attn_mask: torch.Tensor | None,
    is_causal: bool,
    v0: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    b_size, t_step, _ = x.shape
    if grp.n_rings == 1:
        x_sc = x * grp.alpha_in[0].to(x.dtype)
        qkv = F.linear(x_sc, grp.wqkv_rings[0].weight)
    else:
        alphas = torch.cat(list(grp.alpha_in), dim=0).to(x.dtype)
        x_sc = (
            x.view(b_size, t_step, grp.n_rings, grp.d_ring)
            * alphas.view(1, 1, grp.n_rings, 1)
        ).reshape(b_size, t_step, -1)
        w_cat = torch.cat([r.weight for r in grp.wqkv_rings], dim=1)
        qkv = F.linear(x_sc, w_cat)

    q, k, v = qkv.split((grp.d_attn, grp.d_kv, grp.d_kv), dim=-1)
    q_v = q.view(b_size, t_step, grp.n_heads, grp.d_head).transpose(1, 2)
    k_v = k.view(b_size, t_step, grp.n_kv_heads, grp.d_head).transpose(1, 2)
    v = v.view(b_size, t_step, grp.n_kv_heads, grp.d_head).transpose(1, 2)
    v_raw = v
    if grp.use_value_residual and v0 is not None and grp.v_res_logit is not None:
        lam = torch.sigmoid(grp.v_res_logit).to(v.dtype)
        v = (1.0 - lam) * v + lam * v0.to(v.dtype)

    q_dyn_l: torch.Tensor | None = None
    q_dyn_r: torch.Tensor | None = None
    if grp.n_spin4_heads == 0:
        max_pos = int(pos_ids.max().item()) + 1 if pos_ids.numel() > 0 else 1
        cos_tab, sin_tab = grp._get_rope_cos_sin(max_pos, x.device)
        q_rot, k_rot = _apply_rope_pos(q_v, k_v, cos_tab, sin_tab, pos_ids)
    else:
        if grp.spin4_pos_mode == "hybrid_rope":
            max_pos = int(pos_ids.max().item()) + 1 if pos_ids.numel() > 0 else 1
            cos_tab, sin_tab = grp._get_rope_cos_sin(max_pos, x.device)
            q_rot, k_rot = _apply_rope_pos(q_v, k_v, cos_tab, sin_tab, pos_ids)
        else:
            h_rope = grp.n_heads - grp.n_spin4_heads
            kv_rope = grp.n_kv_heads - grp.n_spin4_kv
            if h_rope > 0:
                max_pos = int(pos_ids.max().item()) + 1 if pos_ids.numel() > 0 else 1
                cos_tab, sin_tab = grp._get_rope_cos_sin(max_pos, x.device)
                qr, kr = _apply_rope_pos(
                    q_v[:, :h_rope], k_v[:, :kv_rope], cos_tab, sin_tab, pos_ids
                )
                q_rot = torch.cat((qr, q_v[:, h_rope:]), dim=1)
                k_rot = torch.cat((kr, k_v[:, kv_rope:]), dim=1)
            else:
                q_rot, k_rot = q_v, k_v
        q_dyn_l, q_dyn_r = grp._compute_spin4_rotors(x_sc)
        q_rot, k_rot, v = grp._apply_spin4_qkv(
            q_rot, k_rot, v, q_dyn_l, q_dyn_r, pos_ids=pos_ids
        )

    end_pos = seq_pos + t_step
    k_buf[:, :, seq_pos:end_pos, :] = k_rot
    v_buf[:, :, seq_pos:end_pos, :] = v

    k_all = k_buf[:, :, :end_pos, :]
    v_all = v_buf[:, :, :end_pos, :]
    if grp.n_heads != grp.n_kv_heads:
        rep = grp.n_heads // grp.n_kv_heads
        k_sdpa = k_all.repeat_interleave(rep, dim=1)
        v_sdpa = v_all.repeat_interleave(rep, dim=1)
    else:
        k_sdpa = k_all
        v_sdpa = v_all

    y = F.scaled_dot_product_attention(
        q_rot,
        k_sdpa,
        v_sdpa,
        attn_mask=attn_mask,
        is_causal=is_causal if attn_mask is None else False,
    )
    if q_dyn_l is not None and q_dyn_r is not None:
        y = grp._unwind_spin4_out(y, q_dyn_l, q_dyn_r)
    if grp.attn_gate_mode != "none":
        y = grp._apply_attn_gate(y, x_sc)
    y = y.transpose(1, 2).reshape(b_size, t_step, grp.d_attn)
    if grp.n_rings == 1:
        out = F.linear(y, grp.wo_rings[0].weight)
    else:
        w_o_cat = torch.cat([r.weight for r in grp.wo_rings], dim=0)
        out = F.linear(y, w_o_cat)
    return out, v_raw


def _canon_conv_cached(
    canon: RingCanonConv1d,
    x: torch.Tensor,
    conv_state: torch.Tensor,
    is_pad: torch.Tensor | None,
) -> torch.Tensor:
    """Exact incremental causal `RingCanonConv1d` with left-padding mask & rolling state."""
    b_size, t_step, d_model = x.shape
    x_in = x.masked_fill(is_pad.unsqueeze(-1), 0.0) if is_pad is not None else x
    cw = (
        canon.dwconv_rings[0].weight
        if canon.n_rings == 1
        else torch.cat([m.weight for m in canon.dwconv_rings], dim=0)
    )
    ca = canon.conv_alpha[0] if canon.n_rings == 1 else torch.cat(list(canon.conv_alpha), dim=0)
    k_prev = conv_state.shape[1]

    if t_step == 1 and k_prev > 0:
        window = torch.cat([conv_state, x_in], dim=1)  # [B, K, D]
        conv_state.copy_(window[:, 1:, :])
        w_kd = cw.squeeze(1).transpose(0, 1).to(window.dtype)
        conv_out = (window * w_kd.unsqueeze(0)).sum(dim=1, keepdim=True)
        ca_v = (
            ca.to(conv_out.dtype).view(1, 1, canon.n_rings, 1)
            if canon.n_rings > 1
            else ca.to(conv_out.dtype).view(1, 1, 1, 1)
        )
        c_act = (F.silu(conv_out).view(b_size, 1, canon.n_rings, canon.d_ring) * ca_v).reshape(
            b_size, 1, d_model
        )
        return (x_in + c_act).to(x.dtype)

    if k_prev > 0:
        if t_step >= k_prev:
            new_state = x_in[:, -k_prev:, :].clone()
        else:
            new_state = torch.cat([conv_state[:, t_step:, :], x_in], dim=1).clone()
        if conv_state.abs().max() == 0:
            out = causal_dwconv1d_silu_add(x_in, cw, ca, x_in, canon._one, canon.d_ring)
        else:
            x_ext = torch.cat([conv_state, x_in], dim=1)
            out = causal_dwconv1d_silu_add(x_ext, cw, ca, x_ext, canon._one, canon.d_ring)[
                :, k_prev:, :
            ]
        conv_state.copy_(new_state)
        return out

    return causal_dwconv1d_silu_add(x_in, cw, ca, x_in, canon._one, canon.d_ring)


def _layer_cached(
    ly: SeedV0Layer,
    partial: torch.Tensor,
    block_hist: list[torch.Tensor],
    k_bufs: list[torch.Tensor],
    v_bufs: list[torch.Tensor],
    *,
    seq_pos: int,
    pos_ids: torch.Tensor,
    attn_mask: torch.Tensor | None,
    is_causal: bool,
    v0_list: list[torch.Tensor] | None = None,
    attn_res_q_ov: BlockAttnResQuery | None = None,
    moe_res_q_ov: BlockAttnResQuery | None = None,
    attn_scale_ov: torch.Tensor | None = None,
    moe_scale_ov: torch.Tensor | None = None,
    canon_a_state: torch.Tensor | None = None,
    canon_c_state: torch.Tensor | None = None,
    is_pad: torch.Tensor | None = None,
    x0: torch.Tensor | None = None,
    x0_scale: float = 1.0,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    if len(ly.pre_add_rings) > 0:
        bias = (
            torch.cat(
                [r * a for r, a in zip(ly.pre_add_rings, ly.pre_add_alphas, strict=False)], dim=0
            )
            .to(partial.dtype)
            .view(1, 1, -1)
        )
        partial = partial + bias

    if ly.use_x0_residual and x0 is not None:
        x0_delta = _scale_by_ring_alphas(x0, ly.x0_alphas, ly.d_ring).to(partial.dtype)
        partial = partial + (x0_delta * x0_scale if x0_scale != 1.0 else x0_delta)

    q_a = ly.attn_res_q if attn_res_q_ov is None else attn_res_q_ov
    q_m = ly.moe_res_q if moe_res_q_ov is None else moe_res_q_ov

    h_in = q_a([*block_hist, partial])
    x_ln1 = ly.ln1(h_in)
    if ly.canon_a is not None and canon_a_state is not None:
        x_ln1 = _canon_conv_cached(ly.canon_a, x_ln1, canon_a_state, is_pad)

    if len(ly.attn.head_groups) == 1:
        v0 = None if (v0_list is None or len(v0_list) == 0) else v0_list[0]
        grp0 = ly.attn.head_groups[0]
        assert isinstance(grp0, _RingGQAGroup)
        ay, vr = _attn_group_cached(
            grp0,
            x_ln1,
            k_bufs[0],
            v_bufs[0],
            seq_pos=seq_pos,
            pos_ids=pos_ids,
            attn_mask=attn_mask,
            is_causal=is_causal,
            v0=v0,
        )
        attn_y = ay * ly.attn.group_alphas[0].to(ay.dtype)
        v_raws = [vr]
    else:
        total: torch.Tensor | None = None
        v_raws = []
        for gi, (grp, ga) in enumerate(zip(ly.attn.head_groups, ly.attn.group_alphas, strict=False)):
            assert isinstance(grp, _RingGQAGroup)
            v0 = None if (v0_list is None or gi >= len(v0_list)) else v0_list[gi]
            yg, vr = _attn_group_cached(
                grp,
                x_ln1,
                k_bufs[gi],
                v_bufs[gi],
                seq_pos=seq_pos,
                pos_ids=pos_ids,
                attn_mask=attn_mask,
                is_causal=is_causal,
                v0=v0,
            )
            v_raws.append(vr)
            yg = yg * ga.to(yg.dtype)
            total = yg if total is None else (total + yg)
        assert total is not None
        attn_y = total

    a_mult = ly.alpha_attn.to(partial.dtype)
    if attn_scale_ov is not None:
        a_mult = a_mult * attn_scale_ov.to(partial.dtype)
    partial = partial + attn_y * a_mult

    h_in2 = q_m([*block_hist, partial])
    x_ln2 = ly.ln2(h_in2)
    if ly.canon_c is not None and canon_c_state is not None:
        x_ln2 = _canon_conv_cached(ly.canon_c, x_ln2, canon_c_state, is_pad)
    if isinstance(ly.moe, SparseQuatMoE):
        moe_y = ly.moe(x_ln2, accum_counts=False)
    else:
        moe_y = ly.moe(x_ln2)
    m_mult = ly.alpha_moe.to(partial.dtype)
    if moe_scale_ov is not None:
        m_mult = m_mult * moe_scale_ov.to(partial.dtype)
    partial = partial + moe_y * m_mult
    if ly.mhc is not None:
        partial = ly.mhc(partial)
    return partial, v_raws


def _engram_site_cached(
    sg: EngramSiteGate,
    h: torch.Tensor,
    e_bank: torch.Tensor,
    gate_scale: torch.Tensor,
    conv_state: torch.Tensor,
    is_pad: torch.Tensor | None,
) -> torch.Tensor:
    b_size, t_step, d_model = h.shape
    e_in = e_bank.to(h.dtype)

    hw = (
        sg.h_norm_w[0].unsqueeze(0)
        if sg.n_rings == 1
        else torch.stack(list(sg.h_norm_w), dim=0)
    )
    hn = ring_rmsnorm(h, hw, sg.eps)

    if sg.n_rings == 1:
        k_cat = sg.wk_rings[0](e_in)
        v_cat = sg.wv_rings[0](e_in) * sg.alpha_v[0].to(h.dtype)
    else:
        wk_w = torch.cat([m.weight for m in sg.wk_rings], dim=0)
        wv_w = torch.cat([m.weight for m in sg.wv_rings], dim=0)
        k_cat = F.linear(e_in, wk_w)
        av = torch.cat(list(sg.alpha_v), dim=0).to(h.dtype).view(1, 1, sg.n_rings, 1)
        v_cat = (
            F.linear(e_in, wv_w).view(b_size, t_step, sg.n_rings, sg.d_ring) * av
        ).reshape(b_size, t_step, -1)

    kw = (
        sg.k_norm_w[0].unsqueeze(0)
        if sg.n_rings == 1
        else torch.stack(list(sg.k_norm_w), dim=0)
    )
    kn = ring_rmsnorm(k_cat, kw, sg.eps)
    gk = sg.gamma_k[0] if sg.n_rings == 1 else torch.cat(list(sg.gamma_k), dim=0)
    u = engram_dot_gate(hn, kn, v_cat, gk, sg.d_ring)

    uw = (
        sg.u_norm_w[0].unsqueeze(0)
        if sg.n_rings == 1
        else torch.stack(list(sg.u_norm_w), dim=0)
    )
    un = ring_rmsnorm(u, uw, sg.eps)
    if is_pad is not None:
        un = un.masked_fill(is_pad.unsqueeze(-1), 0.0)

    cw = (
        sg.dwconv_rings[0].weight
        if sg.n_rings == 1
        else torch.cat([m.weight for m in sg.dwconv_rings], dim=0)
    )
    ca = sg.conv_alpha[0] if sg.n_rings == 1 else torch.cat(list(sg.conv_alpha), dim=0)
    scale = sg.site_alpha.float() * gate_scale.float()

    k_prev = conv_state.shape[1]
    if t_step == 1 and k_prev > 0:
        # Exact T=1 causal depthwise conv1d using cached [B, K-1, D] state
        window = torch.cat([conv_state, un], dim=1)  # [B, K, D]
        conv_state.copy_(window[:, 1:, :])
        w_kd = cw.squeeze(1).transpose(0, 1).to(window.dtype)  # [K, D]
        conv_out = (window * w_kd.unsqueeze(0)).sum(dim=1, keepdim=True)  # [B, 1, D]
        ca_v = (
            ca.to(conv_out.dtype).view(1, 1, sg.n_rings, 1)
            if sg.n_rings > 1
            else ca.to(conv_out.dtype).view(1, 1, 1, 1)
        )
        c_act = (F.silu(conv_out).view(b_size, 1, sg.n_rings, sg.d_ring) * ca_v).reshape(
            b_size, 1, d_model
        )
        return ((c_act + u) * scale.to(u.dtype)).to(u.dtype)

    # Prefill or multi-token chunk: concatenate prior conv_state (zeros at seq_pos=0)
    if k_prev > 0:
        if t_step >= k_prev:
            new_state = un[:, -k_prev:, :].clone()
        else:
            new_state = torch.cat([conv_state[:, t_step:, :], un], dim=1).clone()
        if conv_state.abs().max() == 0:
            out = causal_dwconv1d_silu_add(un, cw, ca, u, scale, sg.d_ring)
        else:
            un_ext = torch.cat([conv_state, un], dim=1)
            u_ext = torch.cat([torch.zeros_like(conv_state), u], dim=1)
            out = causal_dwconv1d_silu_add(un_ext, cw, ca, u_ext, scale, sg.d_ring)[:, k_prev:, :]
        conv_state.copy_(new_state)
        return out

    return causal_dwconv1d_silu_add(un, cw, ca, u, scale, sg.d_ring)


@torch.no_grad()
def forward_step_cached(
    model: SeedV0Model,
    idx: torch.Tensor,
    cache: SeedV0KVCache,
    *,
    pad_lens: torch.Tensor | None = None,
    enable_ple: bool = True,
) -> torch.Tensor:
    """Run one prefill (`T >= 1`) or decode (`T == 1`) step, returning last-position logits `[B, V]`.

    If `pad_lens` (`[B]`) is supplied on prefill (`cache.seq_pos == 0`), left-padded positions
    `t < pad_lens[b]` are strictly masked from RoPE, attention, and Engram state so every
    sequence matches unpadded single-sequence `model.forward()` bit-for-bit.
    """
    b_size, t_step = idx.shape
    seq_pos = cache.seq_pos
    dev = idx.device

    if seq_pos == 0 and pad_lens is not None:
        cache.pad_lens.copy_(pad_lens.to(device=dev, dtype=torch.long))
    pl = cache.pad_lens
    has_pad = bool((pl > 0).any().item())

    cols = torch.arange(seq_pos, seq_pos + t_step, device=dev, dtype=torch.long).unsqueeze(0)
    raw_pos = cols - pl.unsqueeze(1)
    is_pad = (raw_pos < 0) if has_pad else None
    pos_ids = raw_pos.clamp_min(0)

    # Build attention mask only when needed (left-padding present, or multi-token decode after prefill)
    end_pos = seq_pos + t_step
    attn_mask: torch.Tensor | None = None
    is_causal = (t_step > 1) and (seq_pos == 0)
    if has_pad:
        q_pos = torch.arange(seq_pos, end_pos, device=dev, dtype=torch.long).view(1, t_step, 1)
        k_pos = torch.arange(0, end_pos, device=dev, dtype=torch.long).view(1, 1, end_pos)
        valid_k = k_pos >= pl.view(b_size, 1, 1)
        causal = k_pos <= q_pos
        q_is_pad = q_pos < pl.view(b_size, 1, 1)
        mask_3d = (valid_k & causal) | (q_is_pad & (k_pos == q_pos))
        attn_mask = mask_3d.unsqueeze(1)  # [B, 1, t_step, end_pos]
        is_causal = False
    elif t_step > 1 and seq_pos > 0:
        q_pos = torch.arange(seq_pos, end_pos, device=dev, dtype=torch.long).view(1, t_step, 1)
        k_pos = torch.arange(0, end_pos, device=dev, dtype=torch.long).view(1, 1, end_pos)
        attn_mask = (k_pos <= q_pos).unsqueeze(1)
        is_causal = False

    x = model._embed_tokens(idx)

    # Exact causal Engram lookup using rolling token history
    hash_idx = idx.masked_fill(is_pad, 0) if is_pad is not None else idx
    bank_embs: list[torch.Tensor] = []
    if len(model.engram_banks) > 0:
        mo = cache.max_engram_offset
        if mo > 0:
            full_idx = torch.cat([cache.tok_hist, hash_idx], dim=1)
            for bank in model.engram_banks:
                assert isinstance(bank, EngramBank)
                bank_embs.append(bank.lookup(full_idx)[:, mo:, :])
            cache.tok_hist.copy_(full_idx[:, -mo:])
        else:
            for bank in model.engram_banks:
                assert isinstance(bank, EngramBank)
                bank_embs.append(bank.lookup(hash_idx))
        bank_gates = torch.ones((len(model.engram_banks),), device=dev, dtype=torch.float32)
    else:
        bank_gates = None

    ple_all: torch.Tensor | None = None
    if enable_ple and model.ple_bank is not None:
        ple_all = model.ple_bank.lookup_all(idx)

    def _apply_engrams(site_idx: int, h_cur: torch.Tensor) -> torch.Tensor:
        if not bank_embs or bank_gates is None:
            return h_cur
        for bi, (bank, eb) in enumerate(zip(model.engram_banks, bank_embs, strict=True)):
            assert isinstance(bank, EngramBank)
            if site_idx < bank.n_sites:
                sg = bank.site_gates[site_idx]
                assert isinstance(sg, EngramSiteGate)
                delta = _engram_site_cached(
                    sg, h_cur, eb, bank_gates[bi], cache.conv_states[(bi, site_idx)], is_pad
                )
                h_cur = h_cur + delta
        return h_cur

    block_hist: list[torch.Tensor] = [x]
    x0 = x
    partial = x
    h_mid: torch.Tensor | None = None
    v0_list: list[torch.Tensor] | None = None
    eff_i = 0

    if model.is_looped:
        n_pre = len(model.block_layers[0])
        n_core = len(model.block_layers[1])
        for pi, ly in enumerate(model.block_layers[0]):
            assert isinstance(ly, SeedV0Layer)
            partial, v_raws = _layer_cached(
                ly,
                partial,
                block_hist,
                cache.k_caches[eff_i],
                cache.v_caches[eff_i],
                seq_pos=seq_pos,
                pos_ids=pos_ids,
                attn_mask=attn_mask,
                is_causal=is_causal,
                v0_list=v0_list,
                canon_a_state=cache.canon_a_states[eff_i],
                canon_c_state=cache.canon_c_states[eff_i],
                is_pad=is_pad,
                x0=x0,
            )
            eff_i += 1
            if model.cfg.use_value_residual and v0_list is None:
                v0_list = v_raws
            if ple_all is not None and model.ple_bank is not None:
                partial = model.ple_bank.apply_layer(pi, partial, ple_all, gate_scale=1.0)
        block_hist.append(partial)
        partial = _apply_engrams(0, partial)

        limit = model.active_loop_limit(training=False)
        last_idx = max(0, limit - 1)
        norm_cap = float(model.cfg.loop_extrap_norm_cap)
        need_anchor = (cache.n_loops > limit) and (norm_cap > 0.0)
        anchor_rms: torch.Tensor | None = None
        ple_loop_gamma = (
            float(model.ple_bank.cfg.loop_decay_gamma) if model.ple_bank is not None else 1.0
        )

        for r in range(cache.n_loops):
            ad_idx, is_extrap, scale = model.resolve_loop_pass(r, training=False)
            ad = model.loop_adapters[ad_idx]
            if not (is_extrap and model.cfg.loop_extrap_skip_step_bias):
                sb = ad.step_bias(partial.dtype)
                partial = partial + (sb * scale if scale != 1.0 else sb)
            ple_r_scale = (ple_loop_gamma**r) * scale
            for i, ly in enumerate(model.block_layers[1]):
                assert isinstance(ly, SeedV0Layer)
                a_sc = ad.attn_scales[i] * scale if scale != 1.0 else ad.attn_scales[i]
                m_sc = ad.moe_scales[i] * scale if scale != 1.0 else ad.moe_scales[i]
                partial, v_raws = _layer_cached(
                    ly,
                    partial,
                    block_hist,
                    cache.k_caches[eff_i],
                    cache.v_caches[eff_i],
                    seq_pos=seq_pos,
                    pos_ids=pos_ids,
                    attn_mask=attn_mask,
                    is_causal=is_causal,
                    v0_list=v0_list,
                    attn_res_q_ov=ad.attn_res_qs[i],
                    moe_res_q_ov=ad.moe_res_qs[i],
                    attn_scale_ov=a_sc,
                    moe_scale_ov=m_sc,
                    canon_a_state=cache.canon_a_states[eff_i],
                    canon_c_state=cache.canon_c_states[eff_i],
                    is_pad=is_pad,
                    x0=x0,
                    x0_scale=scale,
                )
                eff_i += 1
                if model.cfg.use_value_residual and v0_list is None:
                    v0_list = v_raws
                if ple_all is not None and model.ple_bank is not None:
                    partial = model.ple_bank.apply_layer(
                        n_pre + i, partial, ple_all, gate_scale=ple_r_scale
                    )
            if need_anchor and r == last_idx:
                anchor_rms = (
                    partial.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                )
            elif is_extrap and need_anchor and anchor_rms is not None:
                cur_rms = partial.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                ratio = ((anchor_rms * norm_cap) / cur_rms).clamp_max(1.0).to(partial.dtype)
                partial = partial * ratio
            if is_extrap and model.cfg.loop_extrap_replace_hist:
                block_hist[-1] = partial
            else:
                block_hist.append(partial)
            if r == 0:
                partial = _apply_engrams(1, partial)
                h_mid = partial

        for ci, ly in enumerate(model.block_layers[2]):
            assert isinstance(ly, SeedV0Layer)
            partial, _ = _layer_cached(
                ly,
                partial,
                block_hist,
                cache.k_caches[eff_i],
                cache.v_caches[eff_i],
                seq_pos=seq_pos,
                pos_ids=pos_ids,
                attn_mask=attn_mask,
                is_causal=is_causal,
                v0_list=v0_list,
                canon_a_state=cache.canon_a_states[eff_i],
                canon_c_state=cache.canon_c_states[eff_i],
                is_pad=is_pad,
                x0=x0,
            )
            eff_i += 1
            if ple_all is not None and model.ple_bank is not None:
                partial = model.ple_bank.apply_layer(
                    n_pre + n_core + ci, partial, ple_all, gate_scale=1.0
                )
    else:
        site_map = {int(b): s for s, b in enumerate(model.cfg.engram_sites)}
        mid_blk = (len(model.block_layers) - 1) // 2
        phys_idx = 0
        for bi, blk in enumerate(model.block_layers):
            for ly in blk:
                assert isinstance(ly, SeedV0Layer)
                partial, v_raws = _layer_cached(
                    ly,
                    partial,
                    block_hist,
                    cache.k_caches[eff_i],
                    cache.v_caches[eff_i],
                    seq_pos=seq_pos,
                    pos_ids=pos_ids,
                    attn_mask=attn_mask,
                    is_causal=is_causal,
                    v0_list=v0_list,
                    canon_a_state=cache.canon_a_states[eff_i],
                    canon_c_state=cache.canon_c_states[eff_i],
                    is_pad=is_pad,
                    x0=x0,
                )
                eff_i += 1
                if model.cfg.use_value_residual and v0_list is None:
                    v0_list = v_raws
                if ple_all is not None and model.ple_bank is not None:
                    partial = model.ple_bank.apply_layer(phys_idx, partial, ple_all, gate_scale=1.0)
                phys_idx += 1
            block_hist.append(partial)
            if bi in site_map:
                partial = _apply_engrams(site_map[bi], partial)
            if bi == mid_blk:
                h_mid = partial

    if model.cfg.use_backout and h_mid is not None and hasattr(model, "backout_alphas"):
        partial = partial - _scale_by_ring_alphas(
            h_mid, model.backout_alphas, model.cfg.d_ring
        ).to(partial.dtype)

    cache.seq_pos = end_pos
    h_vocab_last = model._project_to_vocab_space(partial[:, -1:, :])
    w_lm = model._lm_head_weight()
    logits = F.linear(h_vocab_last, w_lm.to(h_vocab_last.dtype)).squeeze(1)
    return logits


@dataclass
class BatchedGenerationOutput:
    """Outputs from batched KV-cached rollout generation."""

    response_ids: list[list[int]]
    response_logprobs: list[list[float]]
    total_generated_tokens: int


@torch.no_grad()
def generate_batched_kv(
    model: SeedV0Model,
    prompt_ids_list: list[list[int]],
    *,
    max_new_tokens: int = 160,
    temperature: float = 0.8,
    top_p: float = 0.95,
    top_k: int = 0,
    stop_token_ids: tuple[int, ...] = (65504, 65506),
    n_loops: int | None = None,
    enable_ple: bool = True,
) -> BatchedGenerationOutput:
    """Generate responses for a batch of variable-length prompts using exact batched KV-cache."""
    was_training = model.training
    model.eval()
    try:
        b_size = len(prompt_ids_list)
        if b_size == 0:
            return BatchedGenerationOutput([], [], 0)
        dev = next(model.parameters()).device
        dt = model.tok_emb_rings[0].weight.dtype

        max_prompt = max(len(p) for p in prompt_ids_list)
        pad_lens = torch.tensor(
            [max_prompt - len(p) for p in prompt_ids_list], device=dev, dtype=torch.long
        )
        prefill = torch.zeros((b_size, max_prompt), device=dev, dtype=torch.long)
        for i, p in enumerate(prompt_ids_list):
            if p:
                prefill[i, max_prompt - len(p) :] = torch.tensor(p, device=dev, dtype=torch.long)

        cache = SeedV0KVCache(
            model,
            batch_size=b_size,
            max_seq_len=max_prompt + max_new_tokens + 2,
            n_loops=n_loops,
            device=dev,
            dtype=dt,
        )

        stop_set = set(int(s) for s in stop_token_ids)
        stop_t = torch.tensor(sorted(stop_set), device=dev, dtype=torch.long)
        finished = torch.zeros((b_size,), device=dev, dtype=torch.bool)
        gen_tokens = torch.empty((b_size, max_new_tokens), device=dev, dtype=torch.long)
        gen_lps = torch.empty((b_size, max_new_tokens), device=dev, dtype=torch.float32)
        gen_lens = torch.zeros((b_size,), device=dev, dtype=torch.long)

        logits = forward_step_cached(
            model, prefill, cache, pad_lens=pad_lens, enable_ple=enable_ple
        )

        n_steps = 0
        for step in range(max_new_tokens):
            n_steps = step + 1
            logits_f = logits.float()
            if temperature <= 1e-5:
                log_probs = F.log_softmax(logits_f, dim=-1)
                next_tok = logits_f.argmax(dim=-1)
                tok_lp = log_probs.gather(1, next_tok.unsqueeze(1)).squeeze(1)
            else:
                scaled = logits_f / float(temperature)
                if top_k > 0 and top_k < scaled.shape[-1]:
                    kth = torch.topk(scaled, k=top_k, dim=-1).values[:, -1:]
                    scaled = scaled.masked_fill(scaled < kth, float("-inf"))
                if 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                    cum_probs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
                    drop = cum_probs > float(top_p)
                    drop[:, 1:] = drop[:, :-1].clone()
                    drop[:, 0] = False
                    sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
                    scaled = torch.empty_like(scaled).scatter(1, sorted_idx, sorted_logits)
                probs = torch.softmax(scaled, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1).squeeze(1)
                # Store true policy logprob under raw temperature=1.0 distribution for exact PPO/GRPO
                raw_lp = F.log_softmax(logits_f, dim=-1)
                tok_lp = raw_lp.gather(1, next_tok.unsqueeze(1)).squeeze(1)

            still_active = ~finished
            gen_tokens[:, step] = torch.where(still_active, next_tok, torch.zeros_like(next_tok))
            gen_lps[:, step] = torch.where(still_active, tok_lp, torch.zeros_like(tok_lp))
            gen_lens += still_active.long()

            hit_stop = (next_tok.unsqueeze(1) == stop_t.unsqueeze(0)).any(dim=1)
            finished = finished | hit_stop
            if bool(finished.all().item()):
                break

            if step + 1 < max_new_tokens:
                feed = torch.where(finished, torch.zeros_like(next_tok), next_tok).unsqueeze(1)
                logits = forward_step_cached(model, feed, cache, enable_ple=enable_ple)

        toks_cpu = gen_tokens[:, :n_steps].cpu().tolist()
        lps_cpu = gen_lps[:, :n_steps].cpu().tolist()
        lens_cpu = gen_lens.cpu().tolist()

        out_ids = [toks_cpu[i][: lens_cpu[i]] for i in range(b_size)]
        out_lps = [lps_cpu[i][: lens_cpu[i]] for i in range(b_size)]
        return BatchedGenerationOutput(
            response_ids=out_ids,
            response_logprobs=out_lps,
            total_generated_tokens=int(sum(lens_cpu)),
        )
    finally:
        if was_training:
            model.train()


def sequence_token_logprobs(
    model: SeedV0Model,
    input_ids: torch.Tensor,
    target_ids: torch.Tensor,
    mask: torch.Tensor,
    *,
    n_loops: int | None = None,
    enable_ple: bool = True,
    disable_engram_dropout: bool = True,
    chunk_tokens: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Memory-efficient exact per-token log-probs `[B, T]` & mean response entropy.

    Runs `model.run_trunk` once (with deterministic `bank_gates=1` when `disable_engram_dropout=True`
    so PPO/GRPO importance ratios start at exact `1.0000`), then projects `h_vocab -> vocab_size`
    in small token chunks so RL passes never materialize `[B, T, 65536]` logits in HBM.
    """
    bank_gates = (
        torch.ones((len(model.engram_banks),), device=input_ids.device, dtype=torch.float32)
        if disable_engram_dropout and len(model.engram_banks) > 0
        else None
    )
    h_vocab, _ = model.run_trunk(
        input_ids, n_loops=n_loops, bank_gates=bank_gates, enable_ple=enable_ple
    )
    w_lm = model._lm_head_weight().to(h_vocab.dtype)
    b_size, t_len, d_v = h_vocab.shape
    n_tok = b_size * t_len
    h_flat = h_vocab.reshape(n_tok, d_v)
    tgt_flat = target_ids.reshape(n_tok).clamp_min(0)
    mask_flat = mask.reshape(n_tok).bool()

    active_idx = torch.nonzero(mask_flat, as_tuple=False).squeeze(-1)
    logp_flat = torch.zeros((n_tok,), device=input_ids.device, dtype=torch.float32)
    ent_sum = torch.zeros((), device=input_ids.device, dtype=torch.float32)

    n_active = int(active_idx.numel())
    if n_active > 0:
        lp_chunks: list[torch.Tensor] = []
        for s in range(0, n_active, chunk_tokens):
            sub_idx = active_idx[s : s + chunk_tokens]
            logits_c = F.linear(h_flat.index_select(0, sub_idx), w_lm).float()
            lse = torch.logsumexp(logits_c, dim=-1)
            tgt_c = tgt_flat.index_select(0, sub_idx)
            tgt_logit = logits_c.gather(1, tgt_c.unsqueeze(1)).squeeze(1)
            lp_c = tgt_logit - lse
            lp_chunks.append(lp_c)
            with torch.no_grad():
                p_c = torch.exp(logits_c - lse.unsqueeze(-1))
                ent_sum = ent_sum - (p_c * (logits_c - lse.unsqueeze(-1))).sum()
        logp_flat = logp_flat.scatter(0, active_idx, torch.cat(lp_chunks, dim=0))

    mean_ent = ent_sum / float(max(1, n_active))
    return logp_flat.view(b_size, t_len), mean_ent
