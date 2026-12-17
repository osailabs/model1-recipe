"""Zero-Shock Progressive Growth Operators for `Model1ArchV1`.

All five architectural mutation operators guarantee exact `0.0` Step-0 logit drift on existing
weights while keeping newly added parameters active for immediate Step-1 gradient wakeup:
  1. `grow_width`:        Append width rings (`d_model = n_rings * d_ring`)
  2. `grow_vocab_rank`:   Append factorized vocabulary rank rings (`d_vocab_total = n_vr * d_vocab`)
  3. `grow_head_groups`:  Append GQA attention head groups across all layers
  4. `grow_depth`:        Insert zero-gated residual decoder layers inside an existing AttnRes block
  5. `unroll_loops`:      Unroll a looped-core model (`Preamble -> Core x R -> Coda`) into unique layers
"""

from __future__ import annotations

import copy
import math
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp

from experiments.arch_v1.config import ArchV1Config
from experiments.arch_v1.model import _init_decoder_layer

Array = jax.Array


def _copy_tree(tree: Any) -> Any:
    return jax.tree_util.tree_map(lambda x: x, copy.deepcopy(tree))


def _grow_attn_res_width(res_p: dict[str, Array], delta_rings: int, d_ring: int) -> dict[str, Array]:
    return {
        "query": jnp.concatenate([res_p["query"], jnp.zeros((delta_rings, d_ring), dtype=jnp.float32)], axis=0),
        "key_norm": jnp.concatenate([res_p["key_norm"], jnp.ones((delta_rings, d_ring), dtype=jnp.float32)], axis=0),
        "ring_gamma": jnp.concatenate([res_p["ring_gamma"], jnp.zeros((delta_rings,), dtype=jnp.float32)], axis=0),
    }


def _grow_layer_width(
    layer: dict[str, Any],
    delta_rings: int,
    d_ring: int,
    key: Array,
) -> dict[str, Any]:
    keys = jax.random.split(key, 10)
    out = _copy_tree(layer)

    out["attn_res"] = _grow_attn_res_width(out["attn_res"], delta_rings, d_ring)
    out["moe_res"] = _grow_attn_res_width(out["moe_res"], delta_rings, d_ring)
    for norm_k in ("pre_attn_norm", "post_attn_norm", "pre_moe_norm", "post_moe_norm"):
        out[norm_k] = jnp.concatenate(
            [out[norm_k], jnp.ones((delta_rings, d_ring), dtype=jnp.float32)], axis=0
        )
    out["step_bias"] = jnp.concatenate(
        [out["step_bias"], jnp.zeros((delta_rings, d_ring), dtype=jnp.float32)], axis=0
    )

    # Attention
    attn = out["attn"]
    n_hg, _, _, q_out = attn["q_w"].shape
    kv_out = attn["k_w"].shape[-1]
    attn["q_w"] = jnp.concatenate(
        [attn["q_w"], jax.random.normal(keys[0], (n_hg, delta_rings, d_ring, q_out)) * 0.02], axis=1
    )
    attn["k_w"] = jnp.concatenate(
        [attn["k_w"], jax.random.normal(keys[1], (n_hg, delta_rings, d_ring, kv_out)) * 0.02], axis=1
    )
    if "v_w" in attn:
        attn["v_w"] = jnp.concatenate(
            [attn["v_w"], jax.random.normal(keys[2], (n_hg, delta_rings, d_ring, kv_out)) * 0.02],
            axis=1,
        )
    attn["o_w"] = jnp.concatenate(
        [attn["o_w"], jax.random.normal(keys[3], (n_hg, q_out, delta_rings, d_ring)) * 0.02], axis=2
    )
    attn["in_alpha"] = jnp.concatenate([attn["in_alpha"], jnp.zeros((delta_rings,))], axis=0)
    # Keep out_alpha=1.0 on newly grown rings (single-zero symmetry breaking):
    # existing rings are unaffected because every consumer reads new rings via in_alpha=0 / lm_ring_alpha=0,
    # while new-ring activations stay non-zero so Step-1 gradients wake up in_alpha & lm_ring_alpha immediately!
    attn["out_alpha"] = jnp.concatenate([attn["out_alpha"], jnp.ones((delta_rings,))], axis=0)

    # Sparse MoE + optional shared expert
    moe = out["moe"]
    e_num, _, _, two_d_exp = moe["w_gate_up"].shape
    d_exp = two_d_exp // 2
    moe["router_w"] = jnp.concatenate(
        [moe["router_w"], jax.random.normal(keys[4], (delta_rings, d_ring, e_num)) * 0.02], axis=0
    )
    moe["router_beta"] = jnp.concatenate([moe["router_beta"], jnp.zeros((delta_rings,))], axis=0)
    moe["w_gate_up"] = jnp.concatenate(
        [moe["w_gate_up"], jax.random.normal(keys[5], (e_num, delta_rings, d_ring, two_d_exp)) * 0.02],
        axis=1,
    )
    moe["w_down"] = jnp.concatenate(
        [moe["w_down"], jax.random.normal(keys[6], (e_num, d_exp, delta_rings, d_ring)) * 0.02],
        axis=2,
    )
    moe["in_alpha"] = jnp.concatenate([moe["in_alpha"], jnp.zeros((delta_rings,))], axis=0)
    moe["out_alpha"] = jnp.concatenate([moe["out_alpha"], jnp.ones((delta_rings,))], axis=0)

    if "shared_gate_up" in moe:
        two_d_sh = moe["shared_gate_up"].shape[-1]
        d_sh = two_d_sh // 2
        moe["shared_gate_up"] = jnp.concatenate(
            [moe["shared_gate_up"], jax.random.normal(keys[7], (delta_rings, d_ring, two_d_sh)) * 0.02],
            axis=0,
        )
        moe["shared_down"] = jnp.concatenate(
            [moe["shared_down"], jax.random.normal(keys[8], (d_sh, delta_rings, d_ring)) * 0.02],
            axis=1,
        )

    return out


def grow_width(
    params: dict[str, Any],
    cfg: ArchV1Config,
    delta_rings: int,
    key: Array,
) -> tuple[dict[str, Any], ArchV1Config]:
    """Append `delta_rings` trunk width rings with exact 0.0 Step-0 logit drift."""
    if delta_rings < 1:
        raise ValueError(f"delta_rings must be >= 1, got {delta_rings}")

    out = _copy_tree(params)
    d_ring = cfg.d_ring
    k_emb, k_lm, k_layers, k_eng, k_mtp, k_lat = jax.random.split(key, 6)

    # Vocab <-> trunk ring projections
    out["vocab_to_trunk"] = jnp.concatenate(
        [
            out["vocab_to_trunk"],
            jax.random.normal(k_emb, (cfg.n_vocab_rings, cfg.d_vocab, delta_rings, d_ring))
            / math.sqrt(float(cfg.d_vocab)),
        ],
        axis=2,
    )
    out["trunk_to_vocab"] = jnp.concatenate(
        [
            out["trunk_to_vocab"],
            jax.random.normal(k_lm, (delta_rings, d_ring, cfg.n_vocab_rings, cfg.d_vocab))
            / math.sqrt(float(d_ring)),
        ],
        axis=0,
    )
    # Keep embed_ring_alpha=1.0 so new rings carry non-zero activations from token embedding
    # while lm_ring_alpha=0.0 (and layer in_alpha=0.0, ring_gamma=0.0) keeps Step-0 drift exact 0.0.
    out["embed_ring_alpha"] = jnp.concatenate([out["embed_ring_alpha"], jnp.ones((delta_rings,))], axis=0)
    out["lm_ring_alpha"] = jnp.concatenate([out["lm_ring_alpha"], jnp.zeros((delta_rings,))], axis=0)
    out["final_attn_res"] = _grow_attn_res_width(out["final_attn_res"], delta_rings, d_ring)
    out["final_norm"] = jnp.concatenate([out["final_norm"], jnp.ones((delta_rings, d_ring))], axis=0)

    # Decoder layers
    if cfg.is_looped:
        total_l = cfg.n_preamble + cfg.n_core + cfg.n_coda
        l_keys = jax.random.split(k_layers, max(1, total_l))
        idx = 0
        for group_name in ("preamble_layers", "core_layers", "coda_layers"):
            new_group = []
            for ly in out[group_name]:
                new_group.append(_grow_layer_width(ly, delta_rings, d_ring, l_keys[idx]))
                idx += 1
            out[group_name] = new_group
        for adapter in out["loop_adapters"]:
            adapter["attn_res_list"] = [
                _grow_attn_res_width(r, delta_rings, d_ring) for r in adapter["attn_res_list"]
            ]
            adapter["moe_res_list"] = [
                _grow_attn_res_width(r, delta_rings, d_ring) for r in adapter["moe_res_list"]
            ]
            adapter["step_bias"] = jnp.concatenate(
                [adapter["step_bias"], jnp.zeros((delta_rings, d_ring))], axis=0
            )
    else:
        l_keys = jax.random.split(k_layers, len(out["layers"]))
        out["layers"] = [
            _grow_layer_width(ly, delta_rings, d_ring, lk)
            for ly, lk in zip(out["layers"], l_keys, strict=True)
        ]

    # Engram site gates
    if "engram_site_gates" in out:
        for b_i, (bank_name, site_list) in enumerate(out["engram_site_gates"].items()):
            new_sites = []
            for s_i, sg in enumerate(site_list):
                sk = jax.random.fold_in(k_eng, b_i * 100 + s_i)
                kk, kv = jax.random.split(sk, 2)
                d_bank = sg["wk"].shape[1]
                k_sz = sg["dwconv"].shape[0]
                nsg = dict(sg)
                for nk in ("h_norm", "k_norm", "u_norm"):
                    nsg[nk] = jnp.concatenate([sg[nk], jnp.ones((delta_rings, d_ring))], axis=0)
                nsg["wk"] = jnp.concatenate(
                    [sg["wk"], jax.random.normal(kk, (delta_rings, d_bank, d_ring)) / math.sqrt(float(d_bank))],
                    axis=0,
                )
                nsg["wv"] = jnp.concatenate(
                    [sg["wv"], jax.random.normal(kv, (delta_rings, d_bank, d_ring)) * 0.02],
                    axis=0,
                )
                nsg["dwconv"] = jnp.concatenate(
                    [sg["dwconv"], jnp.zeros((k_sz, delta_rings, d_ring))], axis=1
                )
                nsg["gamma_k"] = jnp.concatenate([sg["gamma_k"], jnp.zeros((delta_rings,))], axis=0)
                nsg["alpha_v"] = jnp.concatenate([sg["alpha_v"], jnp.ones((delta_rings,))], axis=0)
                nsg["conv_alpha"] = jnp.concatenate([sg["conv_alpha"], jnp.ones((delta_rings,))], axis=0)
                new_sites.append(nsg)
            out["engram_site_gates"][bank_name] = new_sites

    # Optional Cross-KV MTP hidden projection
    if "mtp" in out:
        mtp = out["mtp"]
        mtp["hidden_proj"] = jnp.concatenate(
            [mtp["hidden_proj"], jax.random.normal(k_mtp, (delta_rings, d_ring, cfg.mtp_dim)) * 0.02],
            axis=0,
        )
        mtp["hidden_in_alpha"] = jnp.concatenate([mtp["hidden_in_alpha"], jnp.zeros((delta_rings,))], axis=0)

    # Optional Hierarchical Latent Head projector
    if "latent_head" in out:
        lh = out["latent_head"]
        new_proj = jax.random.normal(k_lat, (delta_rings, d_ring, cfg.latent_dim)) / math.sqrt(
            float(cfg.d_model + delta_rings * d_ring)
        )
        lh["online_proj_w"] = jnp.concatenate([lh["online_proj_w"], new_proj], axis=0)
        lh["ema_proj_w"] = jnp.concatenate([lh["ema_proj_w"], new_proj], axis=0)
        lh["online_proj_in_alpha"] = jnp.concatenate([lh["online_proj_in_alpha"], jnp.zeros((delta_rings,))], axis=0)
        lh["ema_proj_in_alpha"] = jnp.concatenate([lh["ema_proj_in_alpha"], jnp.zeros((delta_rings,))], axis=0)

    new_cfg = replace(cfg, n_rings=cfg.n_rings + delta_rings)
    return out, new_cfg


def grow_vocab_rank(
    params: dict[str, Any],
    cfg: ArchV1Config,
    delta_vocab_rings: int,
    key: Array,
) -> tuple[dict[str, Any], ArchV1Config]:
    """Append `delta_vocab_rings` factorized vocabulary rank rings with exact 0.0 Step-0 drift."""
    if delta_vocab_rings < 1:
        raise ValueError(f"delta_vocab_rings must be >= 1, got {delta_vocab_rings}")

    out = _copy_tree(params)
    k_vt, k_vin, k_vout, k_lm = jax.random.split(key, 4)

    out["vocab_tables"] = jnp.concatenate(
        [
            out["vocab_tables"],
            jax.random.normal(k_vt, (delta_vocab_rings, cfg.vocab_size, cfg.d_vocab)) * 0.02,
        ],
        axis=0,
    )
    if "lm_head_tables" in out:
        out["lm_head_tables"] = jnp.concatenate(
            [
                out["lm_head_tables"],
                jax.random.normal(k_lm, (delta_vocab_rings, cfg.vocab_size, cfg.d_vocab)) * 0.02,
            ],
            axis=0,
        )
    out["vocab_to_trunk"] = jnp.concatenate(
        [
            out["vocab_to_trunk"],
            jax.random.normal(k_vin, (delta_vocab_rings, cfg.d_vocab, cfg.n_rings, cfg.d_ring))
            / math.sqrt(float(cfg.d_vocab)),
        ],
        axis=0,
    )
    out["trunk_to_vocab"] = jnp.concatenate(
        [
            out["trunk_to_vocab"],
            jax.random.normal(k_vout, (cfg.n_rings, cfg.d_ring, delta_vocab_rings, cfg.d_vocab))
            / math.sqrt(float(cfg.d_ring)),
        ],
        axis=2,
    )
    out["vocab_in_alpha"] = jnp.concatenate([out["vocab_in_alpha"], jnp.zeros((delta_vocab_rings,))], axis=0)
    out["vocab_out_alpha"] = jnp.concatenate([out["vocab_out_alpha"], jnp.zeros((delta_vocab_rings,))], axis=0)

    new_cfg = replace(cfg, n_vocab_rings=cfg.n_vocab_rings + delta_vocab_rings)
    return out, new_cfg


def _grow_layer_head_groups(layer: dict[str, Any], delta_groups: int, key: Array) -> dict[str, Any]:
    k_q, k_k, k_v, k_o = jax.random.split(key, 4)
    out = _copy_tree(layer)
    attn = out["attn"]
    _, n_rings, d_ring, q_out = attn["q_w"].shape
    kv_out = attn["k_w"].shape[-1]

    attn["q_w"] = jnp.concatenate(
        [attn["q_w"], jax.random.normal(k_q, (delta_groups, n_rings, d_ring, q_out)) * 0.02], axis=0
    )
    attn["k_w"] = jnp.concatenate(
        [attn["k_w"], jax.random.normal(k_k, (delta_groups, n_rings, d_ring, kv_out)) * 0.02], axis=0
    )
    if "v_w" in attn:
        attn["v_w"] = jnp.concatenate(
            [attn["v_w"], jax.random.normal(k_v, (delta_groups, n_rings, d_ring, kv_out)) * 0.02],
            axis=0,
        )
    attn["o_w"] = jnp.concatenate(
        [attn["o_w"], jax.random.normal(k_o, (delta_groups, q_out, n_rings, d_ring)) * 0.02], axis=0
    )
    attn["group_alpha"] = jnp.concatenate([attn["group_alpha"], jnp.zeros((delta_groups,))], axis=0)
    return out


def grow_head_groups(
    params: dict[str, Any],
    cfg: ArchV1Config,
    delta_groups: int,
    key: Array,
) -> tuple[dict[str, Any], ArchV1Config]:
    """Append `delta_groups` GQA attention head groups with exact 0.0 Step-0 logit drift."""
    if delta_groups < 1:
        raise ValueError(f"delta_groups must be >= 1, got {delta_groups}")

    out = _copy_tree(params)
    if cfg.is_looped:
        total_l = cfg.n_preamble + cfg.n_core + cfg.n_coda
        l_keys = jax.random.split(key, max(1, total_l))
        idx = 0
        for group_name in ("preamble_layers", "core_layers", "coda_layers"):
            new_group = []
            for ly in out[group_name]:
                new_group.append(_grow_layer_head_groups(ly, delta_groups, l_keys[idx]))
                idx += 1
            out[group_name] = new_group
    else:
        l_keys = jax.random.split(key, len(out["layers"]))
        out["layers"] = [
            _grow_layer_head_groups(ly, delta_groups, lk)
            for ly, lk in zip(out["layers"], l_keys, strict=True)
        ]

    # Expand Cross-KV MTP input matrices with zero rows so newly appended KV heads add 0.0 drift
    if "mtp" in out:
        extra_kv_dim = delta_groups * cfg.global_kv_heads_per_group * cfg.global_head_dim
        kv_mtp_out = cfg.mtp_num_kv_heads * cfg.mtp_head_dim
        for blk in out["mtp"]["blocks"]:
            blk["cross_k_w"] = jnp.concatenate(
                [blk["cross_k_w"], jnp.zeros((extra_kv_dim, kv_mtp_out), dtype=jnp.float32)], axis=0
            )
            blk["cross_v_w"] = jnp.concatenate(
                [blk["cross_v_w"], jnp.zeros((extra_kv_dim, kv_mtp_out), dtype=jnp.float32)], axis=0
            )

    new_cfg = replace(cfg, n_head_groups=cfg.n_head_groups + delta_groups)
    return out, new_cfg


def grow_depth(
    params: dict[str, Any],
    cfg: ArchV1Config,
    delta_layers: int,
    key: Array,
    *,
    insert_after_layer: int | None = None,
    new_layers_global: bool = False,
) -> tuple[dict[str, Any], ArchV1Config]:
    """Insert `delta_layers` zero-gated decoder layers inside an existing block (exact 0.0 drift)."""
    if cfg.is_looped:
        raise ValueError("Call `unroll_loops` first or grow fixed-depth models with `grow_depth`.")
    if delta_layers < 1:
        raise ValueError(f"delta_layers must be >= 1, got {delta_layers}")

    n_old = cfg.n_layers
    pos = (n_old - 2) if insert_after_layer is None else int(insert_after_layer)
    if not (0 <= pos < n_old):
        raise ValueError(f"insert_after_layer must be in [0, {n_old - 1}], got {pos}")

    out = _copy_tree(params)
    old_block_ids = list(cfg.resolved_fixed_block_ids())
    old_globals = [cfg.is_global_fixed_layer(i) for i in range(n_old)]
    target_block = old_block_ids[pos]

    l_keys = jax.random.split(key, delta_layers)
    layer_scale = 1.0 / math.sqrt(2.0 * float(n_old + delta_layers))
    inserted = [
        _init_decoder_layer(
            lk,
            cfg,
            is_global=new_layers_global,
            layer_scale=layer_scale,
            attn_gate_init=0.0,
            moe_gate_init=0.0,
        )
        for lk in l_keys
    ]

    insert_idx = pos + 1
    out["layers"] = out["layers"][:insert_idx] + inserted + out["layers"][insert_idx:]
    new_block_ids = tuple(
        old_block_ids[:insert_idx] + [target_block] * delta_layers + old_block_ids[insert_idx:]
    )
    new_globals = tuple(
        old_globals[:insert_idx] + [new_layers_global] * delta_layers + old_globals[insert_idx:]
    )
    # Shift any Engram injection sites positioned strictly after `pos`
    new_sites = tuple(s + delta_layers if s > pos else s for s in cfg.engram_sites)

    new_cfg = replace(
        cfg,
        n_layers=n_old + delta_layers,
        layer_block_ids=new_block_ids,
        layer_is_global=new_globals,
        engram_sites=new_sites,
    )
    return out, new_cfg


def unroll_loops(
    params: dict[str, Any],
    cfg: ArchV1Config,
    *,
    n_loops: int | None = None,
) -> tuple[dict[str, Any], ArchV1Config]:
    """Convert a looped-core model (`Preamble -> Core x R -> Coda`) into a unique-layer
    fixed-depth model with exact 0.0 Step-0 logit drift (for `R <= trained_loop_passes`).
    """
    if not cfg.is_looped:
        raise ValueError("Model is already fixed-depth (`n_core == 0`).")

    loops = cfg.n_loops if n_loops is None else int(n_loops)
    if loops < 1 or loops > cfg.trained_loop_passes:
        raise ValueError(
            f"unroll_loops requires 1 <= n_loops <= trained_loop_passes ({cfg.trained_loop_passes}), got {loops}"
        )

    out = _copy_tree(params)
    unrolled_layers: list[dict[str, Any]] = []
    block_ids: list[int] = []
    is_globals: list[bool] = []
    cur_block = 0
    mapped_sites: list[int] = []

    # 1. Preamble layers (Block 0)
    for i, ly in enumerate(out.pop("preamble_layers")):
        unrolled_layers.append(_copy_tree(ly))
        block_ids.append(cur_block)
        is_globals.append(cfg.is_global_looped_layer("preamble", i))
    if cfg.n_preamble > 0:
        if 0 in cfg.engram_sites:
            mapped_sites.append(len(unrolled_layers) - 1)
        cur_block += 1

    # 2. Core x R (each pass is its own Block AttnRes block with adapter baked in)
    core_layers = out.pop("core_layers")
    loop_adapters = out.pop("loop_adapters")
    for r in range(loops):
        adapter = loop_adapters[r]
        for j, core_ly in enumerate(core_layers):
            cloned = _copy_tree(core_ly)
            cloned["attn_res"] = _copy_tree(adapter["attn_res_list"][j])
            cloned["moe_res"] = _copy_tree(adapter["moe_res_list"][j])
            cloned["attn_gate"] = cloned["attn_gate"] * adapter["attn_scales"][j]
            cloned["moe_gate"] = cloned["moe_gate"] * adapter["moe_scales"][j]
            cloned["step_bias"] = (
                _copy_tree(adapter["step_bias"]) if j == 0 else jnp.zeros_like(cloned["step_bias"])
            )
            unrolled_layers.append(cloned)
            block_ids.append(cur_block)
            is_globals.append(cfg.is_global_looped_layer("core", j))
        if r == 0 and 1 in cfg.engram_sites:
            mapped_sites.append(len(unrolled_layers) - 1)
        cur_block += 1

    # 3. Coda layers (Final block)
    for i, ly in enumerate(out.pop("coda_layers")):
        unrolled_layers.append(_copy_tree(ly))
        block_ids.append(cur_block)
        is_globals.append(cfg.is_global_looped_layer("coda", i))

    out["layers"] = unrolled_layers
    new_cfg = replace(
        cfg,
        n_layers=len(unrolled_layers),
        n_preamble=0,
        n_core=0,
        n_coda=0,
        n_loops=1,
        layer_block_ids=tuple(block_ids),
        layer_is_global=tuple(is_globals),
        engram_sites=tuple(mapped_sites),
    )
    return out, new_cfg
