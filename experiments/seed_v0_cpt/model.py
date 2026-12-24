"""Model 1 Seed-v0 backbone: Ring-Factored Looped QuatGP MoE + Separable Engrams.

Preserves exact weight-key and mathematical parity with `seed-v0` SafeTensors checkpoints
while supporting 6-axis zero-shock progressive growth (`grow_width_`, `grow_vocab_rank_`,
`grow_heads_`, `grow_hub_`, `add_expert_`, `split_expert_`, `graft_experts_`).
"""

from __future__ import annotations

import contextlib
import copy
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.seed_v0_cpt.engram import EngramBank, EngramBankSpec
from experiments.seed_v0_cpt.kernels import (
    block_attn_res,
    canon_dwconv1d_silu_add,
    chunked_linear_ce,
    convnext1d_gated_norm,
    fast_sdpa,
    grouped_expert_mm,
    linear_op,
    moe_scatter_scale_add,
    pin4_ring_rmsnorm,
    quat_swiglu_packed,
    ring_rmsnorm,
    rope_qk_interleaved,
    sigreg_char_fn,
    spin4_rotate_heads,
    spin_delta_rule,
    swiglu_packed,
)
from experiments.seed_v0_cpt.ple import PerLayerEmbeddingBank


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton quaternion product `(a0, a1, a2, a3) * (b0, b1, b2, b3)` over last dim."""
    a0, a1, a2, a3 = a.unbind(-1)
    b0, b1, b2, b3 = b.unbind(-1)
    return torch.stack(
        (
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
        ),
        dim=-1,
    )


def _quat_conj(q: torch.Tensor) -> torch.Tensor:
    """Quaternion conjugate `(w, -x, -y, -z)` (exact inverse for unit quaternions)."""
    q0, q1, q2, q3 = q.unbind(-1)
    return torch.stack((q0, -q1, -q2, -q3), dim=-1)


def _su2_exp(b: torch.Tensor) -> torch.Tensor:
    """Smooth Lie exponential `su(2) -> SU(2)`: `exp(-pi/2 * tanh(||b||) * b_hat)`.

    Exact unit norm `||q|| = 1`, exact `(1, 0, 0, 0)` at `b = 0`, and non-zero finite
    derivative at `b = 0` (`dq/db|_{b=0} = -(pi/2) * I`) for zero-shock Step-1 wakeup.
    """
    b_f = b.float()
    r2 = (b_f * b_f).sum(dim=-1, keepdim=True)
    r = torch.sqrt(r2 + 1e-12)
    theta = (0.5 * math.pi) * torch.tanh(r)
    cos_t = torch.cos(theta)
    sin_over_r = torch.where(r > 1e-5, torch.sin(theta) / r, torch.full_like(r, 0.5 * math.pi))
    xyz = -b_f * sin_over_r
    return torch.cat((cos_t, xyz), dim=-1)


@dataclass
class SeedV0Config:
    vocab_size: int = 65536
    d_vocab: int = 128
    n_vocab_rings: int = 2
    n_rings: int = 1
    d_ring: int = 256
    n_layers: int = 10
    n_blocks: int = 4
    n_heads: int = 4
    n_kv_heads: int = 2
    n_head_groups: int = 1
    k_hub: int = 1
    d_hub: int = 128
    n_experts: int = 8
    active_k: int = 1
    d_exp: int = 256
    max_seq_len: int = 512
    mlp_mode: str = "quat_gp"
    moe_every: int = 1
    n_preamble: int = 1
    n_core: int = 4
    n_coda: int = 1
    n_loops: int = 2
    max_loop_adapters: int = 4
    loop_extrap_decay: float = 0.80
    loop_extrap_norm_cap: float = 1.05
    loop_extrap_replace_hist: bool = True
    loop_extrap_skip_step_bias: bool = True
    use_value_residual: bool = True
    use_pin4_norm: bool = False
    n_spin4_heads: int = 0
    spin4_pos_mode: str = "hybrid_rope"
    attn_gate_mode: str = "none"
    use_canon_conv: bool = False
    canon_kernel: int = 4
    use_x0_residual: bool = False
    use_backout: bool = False
    use_mhc: bool = False
    mhc_dyn_dim: int = 8
    use_loop_prelude: bool = False
    use_ouro_exit: bool = False
    attn_pattern: str = "gqa"
    convnext_expand: float = 1.0
    delta_rank: int = 1
    spin_delta_rotors: int = 4
    use_canon_b: bool = False
    use_key_residual: bool = False
    use_diff_attn: bool = False
    use_cross_loop_attn: bool = False
    use_gaussian_lens: bool = False
    use_oca_freeslot: bool = False
    use_canon_d: bool = False
    use_loop_moe_bias: bool = False
    moe_gate_mode: str = "softmax"
    skip_canon_a_on_convnext: bool = False
    core_hourglass_stride: int = 1
    ncm_chunk_size: int = 4
    ncm_local_window: int = 32
    use_ncm_plan_steer: bool = False
    ncm_hypotheses: int = 1
    use_ncm_sharp_loss: bool = False
    engram_sites: tuple[int, ...] = (0, 1)
    mtp_depth: int = 0
    mtp_weight: float = 0.3
    use_fp8: bool = False
    backout_block_idx: int = -1

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SeedV0Config:
        d = dict(raw)
        if "engram_sites" in d:
            d["engram_sites"] = tuple(int(x) for x in d["engram_sites"])
        valid = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in valid})


@dataclass
class SeedV0Budget:
    """Progressive growth caps (`<= 0` means unbounded / effectively infinite scaling)."""

    max_rings: int = 32
    max_vocab_rings: int = 16
    max_head_groups: int = 32
    max_layers: int = 128
    max_k_hub: int = 8
    max_experts_per_layer: int = 256
    max_total_params: int = 2_000_000_000

    @classmethod
    def unlimited(cls) -> SeedV0Budget:
        return cls(
            max_rings=0,
            max_vocab_rings=0,
            max_head_groups=0,
            max_layers=0,
            max_k_hub=0,
            max_experts_per_layer=0,
            max_total_params=0,
        )

    @staticmethod
    def within(limit: int, value: int) -> bool:
        return (int(limit) <= 0) or (int(value) <= int(limit))

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SeedV0Budget:
        valid = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in raw.items() if k in valid})


def _act_packed(uv: torch.Tensor, mlp_mode: str) -> torch.Tensor:
    if mlp_mode == "quat_gp":
        return quat_swiglu_packed(uv)
    if mlp_mode == "swiglu":
        return swiglu_packed(uv)
    raise ValueError(f"Unsupported mlp_mode={mlp_mode!r}")


def register_new_params_in_optimizer(
    optimizer: torch.optim.Optimizer | None,
    added: Sequence[tuple[nn.Parameter, str]],
) -> None:
    if optimizer is None or not added:
        return
    existing = {id(p) for pg in optimizer.param_groups for p in pg["params"]}
    by_kind: dict[str, list[nn.Parameter]] = {}
    for p, kind in added:
        if id(p) not in existing and p.requires_grad:
            by_kind.setdefault(kind, []).append(p)
            existing.add(id(p))
    for kind, ps in by_kind.items():
        target_pg = next((pg for pg in optimizer.param_groups if pg.get("tag") == kind), None)
        if target_pg is None:
            for pg in optimizer.param_groups:
                if (kind == "muon" and pg.get("kind") == "muon_2d") or (
                    kind != "muon" and pg.get("kind") == "adamw"
                ):
                    target_pg = pg
                    break
        if target_pg is not None:
            target_pg["params"].extend(ps)
        else:
            optimizer.add_param_group({"params": ps})


def replace_param_in_optimizer(
    optimizer: torch.optim.Optimizer | None,
    old_p: nn.Parameter,
    new_p: nn.Parameter,
    pad_fn: Any,
) -> None:
    if optimizer is None:
        return
    for pg in optimizer.param_groups:
        for i, p in enumerate(pg["params"]):
            if p is old_p:
                pg["params"][i] = new_p
                break
    if old_p in optimizer.state:
        old_st = optimizer.state.pop(old_p)
        new_st: dict[str, Any] = {}
        for k, v in old_st.items():
            if isinstance(v, torch.Tensor) and v.shape == old_p.shape:
                new_st[k] = pad_fn(v)
            elif k == "normuon_v":
                # Drop neuron-wise second-moment buffer on resize so NorMuon re-inits cleanly
                continue
            else:
                new_st[k] = v
        optimizer.state[new_p] = new_st


class RingRMSNorm(nn.Module):
    """Ring-local RMSNorm with optional zero-shock fused `Pin(4)` chiral reflection bridge."""

    def __init__(
        self, n_rings: int, d_ring: int, eps: float = 1e-6, *, use_pin4: bool = False
    ) -> None:
        super().__init__()
        self.n_rings = n_rings
        self.d_ring = d_ring
        self.eps = eps
        self.use_pin4 = False
        self.ring_weights = nn.ParameterList(
            [nn.Parameter(torch.ones(d_ring, dtype=torch.float32)) for _ in range(n_rings)]
        )
        if use_pin4:
            self.attach_pin4_()

    def attach_pin4_(self, optimizer: torch.optim.Optimizer | None = None) -> bool:
        """Attach zero-shock `Pin(4)` reflection + odd-shift gates (`0.0` drift at init)."""
        if self.use_pin4:
            return False
        if self.d_ring % 16 != 0:
            raise ValueError(f"Pin(4) RingRMSNorm requires d_ring % 16 == 0, got {self.d_ring}")
        m_ring = self.d_ring // 16
        dev = self.ring_weights[0].device
        self.pin4_v_rings = nn.ParameterList(
            [nn.Parameter(torch.randn(m_ring, 4, device=dev, dtype=torch.float32) * 0.5) for _ in range(self.n_rings)]
        )
        self.pin4_w_rings = nn.ParameterList(
            [nn.Parameter(torch.randn(m_ring, 4, device=dev, dtype=torch.float32) * 0.5) for _ in range(self.n_rings)]
        )
        self.pin4_c_ref = nn.ParameterList(
            [nn.Parameter(torch.zeros(m_ring, device=dev, dtype=torch.float32)) for _ in range(self.n_rings)]
        )
        self.pin4_c_odd = nn.ParameterList(
            [nn.Parameter(torch.zeros(m_ring, device=dev, dtype=torch.float32)) for _ in range(self.n_rings)]
        )
        self.use_pin4 = True
        added: list[tuple[nn.Parameter, str]] = []
        for c in range(self.n_rings):
            added.extend(
                [
                    (self.pin4_v_rings[c], "nodecay"),
                    (self.pin4_w_rings[c], "nodecay"),
                    (self.pin4_c_ref[c], "gate"),
                    (self.pin4_c_odd[c], "gate"),
                ]
            )
        register_new_params_in_optimizer(optimizer, added)
        return True

    def grow_rings_(self, delta_c: int, optimizer: torch.optim.Optimizer | None = None) -> None:
        dev = self.ring_weights[0].device
        dt = self.ring_weights[0].dtype
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(delta_c):
            w = nn.Parameter(torch.ones(self.d_ring, device=dev, dtype=dt))
            self.ring_weights.append(w)
            added.append((w, "nodecay"))
            if self.use_pin4:
                m_ring = self.d_ring // 16
                vr = nn.Parameter(torch.randn(m_ring, 4, device=dev, dtype=torch.float32) * 0.5)
                wr = nn.Parameter(torch.randn(m_ring, 4, device=dev, dtype=torch.float32) * 0.5)
                cr = nn.Parameter(torch.zeros(m_ring, device=dev, dtype=torch.float32))
                co = nn.Parameter(torch.zeros(m_ring, device=dev, dtype=torch.float32))
                self.pin4_v_rings.append(vr)
                self.pin4_w_rings.append(wr)
                self.pin4_c_ref.append(cr)
                self.pin4_c_odd.append(co)
                added.extend([(vr, "nodecay"), (wr, "nodecay"), (cr, "gate"), (co, "gate")])
        self.n_rings += delta_c
        register_new_params_in_optimizer(optimizer, added)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = (
            self.ring_weights[0].unsqueeze(0)
            if self.n_rings == 1
            else torch.stack(list(self.ring_weights), dim=0)
        )
        if not self.use_pin4:
            return ring_rmsnorm(x, w, self.eps)
        if self.n_rings == 1:
            v_raw = self.pin4_v_rings[0].unsqueeze(0)
            w_raw = self.pin4_w_rings[0].unsqueeze(0)
            c_ref = self.pin4_c_ref[0].unsqueeze(0)
            c_odd = self.pin4_c_odd[0].unsqueeze(0)
        else:
            v_raw = torch.stack(list(self.pin4_v_rings), dim=0)
            w_raw = torch.stack(list(self.pin4_w_rings), dim=0)
            c_ref = torch.stack(list(self.pin4_c_ref), dim=0)
            c_odd = torch.stack(list(self.pin4_c_odd), dim=0)
        return pin4_ring_rmsnorm(x, w, v_raw, w_raw, c_ref, c_odd, self.eps)


class BlockAttnResQuery(nn.Module):
    """Ring-isolated Block Attention Residual depth query."""

    def __init__(self, n_rings: int, d_ring: int) -> None:
        super().__init__()
        self.n_rings = n_rings
        self.d_ring = d_ring
        self.q_rings = nn.ParameterList(
            [nn.Parameter(torch.zeros(d_ring, dtype=torch.float32)) for _ in range(n_rings)]
        )
        self.gamma_rings = nn.ParameterList(
            [
                nn.Parameter(
                    torch.ones(1, dtype=torch.float32) if c == 0 else torch.zeros(1, dtype=torch.float32)
                )
                for c in range(n_rings)
            ]
        )
        self.k_norm = RingRMSNorm(n_rings, d_ring)

    def grow_rings_(self, delta_c: int, optimizer: torch.optim.Optimizer | None = None) -> None:
        dev = self.q_rings[0].device
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(delta_c):
            q = nn.Parameter(torch.randn(self.d_ring, device=dev, dtype=torch.float32) * 0.02)
            g = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
            self.q_rings.append(q)
            self.gamma_rings.append(g)
            added.extend([(q, "nodecay"), (g, "gate")])
        self.n_rings += delta_c
        self.k_norm.grow_rings_(delta_c, optimizer=optimizer)
        register_new_params_in_optimizer(optimizer, added)

    def forward(self, sources: list[torch.Tensor]) -> torch.Tensor:
        if len(sources) == 1:
            return sources[0]
        if self.n_rings == 1:
            q_w = self.q_rings[0].unsqueeze(0)
            g_w = self.gamma_rings[0]
            n_w = self.k_norm.ring_weights[0].unsqueeze(0)
        else:
            q_w = torch.stack(list(self.q_rings), dim=0)
            g_w = torch.cat(list(self.gamma_rings), dim=0)
            n_w = torch.stack(list(self.k_norm.ring_weights), dim=0)
        return block_attn_res(sources, q_w, g_w, n_w, self.k_norm.eps)


class RingCanonConv1d(nn.Module):
    """Zero-shock ring-isolated Canon causal depthwise short-conv (`x + alpha * SiLU(DWConv1d(x))`).

    Reuses our zero-transpose fused Blackwell Triton `causal_dwconv1d_silu_add` kernel directly.
    Initialized with `conv_alpha = 0` and small non-zero `dwconv_rings` weights (`std=0.02`) so
    Step-0 drift is bit-exact `0.000e+00`, Step-1 `conv_alpha` wakes up immediately, and Step-2
    conv taps receive full gradients.
    """

    def __init__(self, n_rings: int, d_ring: int, kernel_size: int = 4) -> None:
        super().__init__()
        if kernel_size < 1 or kernel_size > 4:
            raise ValueError(f"RingCanonConv1d requires 1 <= kernel_size <= 4, got {kernel_size}")
        self.n_rings = int(n_rings)
        self.d_ring = int(d_ring)
        self.kernel_size = int(kernel_size)
        self.dwconv_rings = nn.ModuleList()
        self.conv_alpha = nn.ParameterList()
        for _ in range(self.n_rings):
            conv = nn.Conv1d(
                self.d_ring, self.d_ring, kernel_size=self.kernel_size, groups=self.d_ring, bias=False
            )
            nn.init.normal_(conv.weight, std=0.02)
            self.dwconv_rings.append(conv)
            self.conv_alpha.append(nn.Parameter(torch.zeros(1, dtype=torch.float32)))
        self.register_buffer("_one", torch.ones(1, dtype=torch.float32), persistent=False)

    def grow_rings_(self, delta_c: int, optimizer: torch.optim.Optimizer | None = None) -> None:
        dev = self.dwconv_rings[0].weight.device
        dt = self.dwconv_rings[0].weight.dtype
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(delta_c):
            conv = nn.Conv1d(
                self.d_ring, self.d_ring, kernel_size=self.kernel_size, groups=self.d_ring, bias=False
            ).to(device=dev, dtype=dt)
            nn.init.normal_(conv.weight, std=0.02)
            ca = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
            self.dwconv_rings.append(conv)
            self.conv_alpha.append(ca)
            added.extend([(conv.weight, "adamw"), (ca, "gate")])
        self.n_rings += delta_c
        register_new_params_in_optimizer(optimizer, added)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cw = (
            self.dwconv_rings[0].weight
            if self.n_rings == 1
            else torch.cat([m.weight for m in self.dwconv_rings], dim=0)
        )
        ca = self.conv_alpha[0] if self.n_rings == 1 else torch.cat(list(self.conv_alpha), dim=0)
        return canon_dwconv1d_silu_add(x, cw, ca, self.d_ring)


class RingMHCMixer(nn.Module):
    """Zero-shock Sinkhorn-Knopp doubly-stochastic Manifold-Constrained Hyper-Connection (`mHC`).

    Mixes the `n_rings` parallel residual streams via a token-conditioned Birkhoff-polytope matrix:
      `P = SinkhornKnopp(M_static + alpha_dyn * Q_dyn(h) K_dyn(h)^T / sqrt(d_mhc))`
      `g = tanh(mhc_alpha)` if `mhc_alpha >= 0` else `0.15 * tanh(mhc_alpha)`
      `H = I_C + g * (P - I_C)`

    Properties:
      - `mhc_alpha = 0` -> `H = I_C` -> exact `0.000e+00` Step-0 drift.
      - `P != I_C` at init (`C >= 2`) -> strictly non-zero Step-1 gradient wakeup.
      - For all `mhc_alpha >= 0`, `H` lies strictly in the Birkhoff polytope `B_C`
        (`H >= 0`, row sums = 1, col sums = 1, `||H||_2 <= 1`), ensuring compositional stability
        across arbitrary loop depths `R`.
      - When `n_rings == 1`, acts as an exact identity no-op while staying growable via `grow_rings_`.
    """

    def __init__(
        self,
        n_rings: int,
        d_ring: int,
        *,
        dyn_dim: int = 8,
        sinkhorn_iters: int = 8,
    ) -> None:
        super().__init__()
        self.n_rings = int(n_rings)
        self.d_ring = int(d_ring)
        self.dyn_dim = int(dyn_dim)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.m_logits = nn.Parameter(torch.zeros((self.n_rings, self.n_rings), dtype=torch.float32))
        self.mhc_alpha = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.mhc_dyn_alpha = nn.Parameter(torch.full((1,), 0.5, dtype=torch.float32))
        self.q_dyn_rings = nn.ModuleList()
        self.k_dyn_rings = nn.ModuleList()
        for _ in range(self.n_rings):
            ql = nn.Linear(self.d_ring, self.dyn_dim, bias=False)
            kl = nn.Linear(self.d_ring, self.dyn_dim, bias=False)
            nn.init.normal_(ql.weight, std=0.02)
            nn.init.normal_(kl.weight, std=0.02)
            self.q_dyn_rings.append(ql)
            self.k_dyn_rings.append(kl)
        self.register_buffer("_eye", torch.eye(self.n_rings, dtype=torch.float32), persistent=False)

    def grow_rings_(self, delta_c: int, optimizer: torch.optim.Optimizer | None = None) -> None:
        old_c = self.n_rings
        new_c = old_c + delta_c
        dev = self.m_logits.device
        w_dt = self.q_dyn_rings[0].weight.dtype

        old_m = self.m_logits
        new_m_data = torch.full((new_c, new_c), -12.0, device=dev, dtype=torch.float32)
        new_m_data[:old_c, :old_c] = old_m.data
        for c in range(old_c, new_c):
            new_m_data[c, c] = 0.0
        new_m = nn.Parameter(new_m_data)
        self.m_logits = new_m

        def _pad_m(v: torch.Tensor) -> torch.Tensor:
            out = torch.zeros((new_c, new_c), device=v.device, dtype=v.dtype)
            out[:old_c, :old_c] = v
            return out

        replace_param_in_optimizer(optimizer, old_m, new_m, _pad_m)

        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(delta_c):
            ql = nn.Linear(self.d_ring, self.dyn_dim, bias=False).to(device=dev, dtype=w_dt)
            kl = nn.Linear(self.d_ring, self.dyn_dim, bias=False).to(device=dev, dtype=w_dt)
            nn.init.zeros_(ql.weight)
            nn.init.zeros_(kl.weight)
            self.q_dyn_rings.append(ql)
            self.k_dyn_rings.append(kl)
            added.extend([(ql.weight, "adamw"), (kl.weight, "adamw")])
        self.n_rings = new_c
        self._eye = torch.eye(new_c, device=dev, dtype=torch.float32)
        register_new_params_in_optimizer(optimizer, added)

    def _compute_c2_gp(self, h: torch.Tensor) -> torch.Tensor:
        """Exact analytic infinite-iteration Sinkhorn off-diagonal weight `g * p` (`[B, T]`) for `C=2`."""
        b_size, t_len, _ = h.shape
        h_r = h.view(b_size, t_len, 2, self.d_ring)
        w0 = torch.cat((self.q_dyn_rings[0].weight, self.k_dyn_rings[0].weight), dim=0)
        w1 = torch.cat((self.q_dyn_rings[1].weight, self.k_dyn_rings[1].weight), dim=0)
        qk0 = F.linear(h_r[:, :, 0, :], w0).float()
        qk1 = F.linear(h_r[:, :, 1, :], w1).float()
        q0, k0 = qk0.split(self.dyn_dim, dim=-1)
        q1, k1 = qk1.split(self.dyn_dim, dim=-1)
        q0 = q0 * torch.rsqrt(q0.square().mean(dim=-1, keepdim=True) + 1.0)
        k0 = k0 * torch.rsqrt(k0.square().mean(dim=-1, keepdim=True) + 1.0)
        q1 = q1 * torch.rsqrt(q1.square().mean(dim=-1, keepdim=True) + 1.0)
        k1 = k1 * torch.rsqrt(k1.square().mean(dim=-1, keepdim=True) + 1.0)
        m_s = self.m_logits.float()
        stat_diff = (m_s[0, 1] + m_s[1, 0]) - (m_s[0, 0] + m_s[1, 1])
        dyn_diff = -((q0 - q1) * (k0 - k1)).sum(dim=-1) * (
            self.mhc_dyn_alpha.float() * (1.0 / math.sqrt(float(self.dyn_dim)))
        )
        p = torch.sigmoid(0.5 * (stat_diff + dyn_diff))
        a = self.mhc_alpha.float()
        g = torch.where(a >= 0.0, torch.tanh(a), 0.15 * torch.tanh(a))
        return g * p

    def compute_mixing_matrix(self, h: torch.Tensor) -> torch.Tensor:
        """Compute token-wise `[B, T, C, C]` Birkhoff-polytope cross-ring mixing matrix `H`."""
        b_size, t_len, _ = h.shape
        if self.n_rings <= 1:
            return torch.ones((b_size, t_len, 1, 1), device=h.device, dtype=torch.float32)
        if self.n_rings == 2:
            gp = self._compute_c2_gp(h)
            one_m = 1.0 - gp
            return torch.stack(
                (torch.stack((one_m, gp), dim=-1), torch.stack((gp, one_m), dim=-1)),
                dim=-2,
            )
        h_r = h.view(b_size, t_len, self.n_rings, self.d_ring)
        q_dyn = torch.stack(
            [self.q_dyn_rings[c](h_r[:, :, c, :]) for c in range(self.n_rings)], dim=2
        ).float()
        k_dyn = torch.stack(
            [self.k_dyn_rings[c](h_r[:, :, c, :]) for c in range(self.n_rings)], dim=2
        ).float()
        # Soft-bounded RMS normalization keeps dynamic logits O(1) without amplifying zero-init rings
        q_dyn = q_dyn * torch.rsqrt(q_dyn.square().mean(dim=-1, keepdim=True) + 1.0)
        k_dyn = k_dyn * torch.rsqrt(k_dyn.square().mean(dim=-1, keepdim=True) + 1.0)
        m_dyn = torch.matmul(q_dyn, k_dyn.transpose(-1, -2)) * (1.0 / math.sqrt(float(self.dyn_dim)))
        m_tot = self.m_logits.float().view(1, 1, self.n_rings, self.n_rings) + m_dyn * self.mhc_dyn_alpha.float()

        log_p = m_tot
        for _ in range(self.sinkhorn_iters):
            log_p = log_p - torch.logsumexp(log_p, dim=-1, keepdim=True)
            log_p = log_p - torch.logsumexp(log_p, dim=-2, keepdim=True)
        p_mat = torch.exp(log_p)
        a = self.mhc_alpha.float()
        g = torch.where(a >= 0.0, torch.tanh(a), 0.15 * torch.tanh(a))
        eye = self._eye.to(device=h.device, dtype=torch.float32)
        return eye + g * (p_mat - eye)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if self.n_rings <= 1:
            return h
        b_size, t_len, _ = h.shape
        if self.n_rings == 2:
            gp = self._compute_c2_gp(h).to(h.dtype).unsqueeze(-1)
            h_r = h.view(b_size, t_len, 2, self.d_ring)
            h0 = h_r[:, :, 0, :]
            h1 = h_r[:, :, 1, :]
            diff = (h1 - h0) * gp
            return torch.cat((h0 + diff, h1 - diff), dim=-1)
        h_mat = self.compute_mixing_matrix(h)
        h_r = h.view(b_size, t_len, self.n_rings, self.d_ring)
        return torch.matmul(h_mat.to(h.dtype), h_r).reshape(b_size, t_len, -1)


def _gaussian_lens_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lens_raw: torch.Tensor,
    alpha_rbf: torch.Tensor,
    alpha_time: torch.Tensor,
    max_seq_len: int,
    block_mask: Any = None,
    *,
    is_causal: bool = True,
    attn_mask: torch.Tensor | None = None,
    oca_q_raw: torch.Tensor | None = None,
    oca_k_raw: torch.Tensor | None = None,
    alpha_oca_res: torch.Tensor | None = None,
    alpha_oca_sal: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact Joint Content-RBF + Dynamic Time-Window Gaussian Attention via FlashAttention.

    Computes exact logits (up to query-only constants that cancel in softmax):
        score(t, s) = (gamma_t / sqrt(D)) * (q_t . k_s - 0.5 * lam_rbf * ||k_s||^2)
                      - 0.5 * tau_t * (u_t - mu_t - u_s)^2
                      [+ optional Free-Slot OCA-v1 in the 5 pre-allocated padding slots:
                       - 0.5 * beta_t * ||eps_t - eps_s||_2^2 + gam_t . sal_s]
    using centered coordinates `u in [-0.5, +0.5]` (4x better BF16 mantissa precision) and
    augmenting `(q, k, v)` from `D` -> `D + 8` (multiple of 8 for Blackwell FlashAttention).
    When OCA-v1 is enabled, it populates the 5 already-allocated zero-padding slots of `D + 8`
    for 0.00% extra SDPA FLOPs and exact 0.000e+00 Step-0 parity (`alpha_oca_* = 0`).
    """
    b_sz, h_q, t_len, d_head = q.shape
    h_kv = k.shape[1]
    d_aug = d_head + 8
    dt = q.dtype

    # lens_raw: [B, T, H_q * 3] -> [B, H_q, T, 3]
    lr = lens_raw.float().view(b_sz, t_len, h_q, 3).permute(0, 2, 1, 3)
    z_sig, z_mu, z_tau = lr.unbind(dim=-1)
    gamma_c = (2.0 * torch.sigmoid(z_sig)).unsqueeze(-1)  # [B, H_q, T, 1], init ~1.0
    mu_t = torch.sigmoid(z_mu).unsqueeze(-1)  # [B, H_q, T, 1], dynamic lookback offset in (0, 1)
    if is_causal:
        t_scale = torch.tanh(alpha_time.float()).clamp_min(0.0).view(1, h_q, 1, 1)
    else:
        # Pure 2D bidirectional visual pass: disable 1D causal lookback bias while keeping Content-RBF
        t_scale = alpha_time.new_zeros((1, h_q, 1, 1), dtype=torch.float32)
    tau_t = (48.0 * torch.sigmoid(z_tau)).unsqueeze(-1) * t_scale  # [B, H_q, T, 1]
    lam_rbf = torch.sigmoid(alpha_rbf.float()).view(1, h_q, 1, 1)

    denom = max(1.0, float(max(t_len, int(max_seq_len)) - 1))
    u = (torch.arange(t_len, device=q.device, dtype=torch.float32) / denom - 0.5).view(
        1, 1, t_len, 1
    )
    c_t = u - mu_t

    s_c = math.sqrt(float(d_aug) / float(d_head))
    s_t = math.sqrt(float(d_aug))

    q_c = (q.float() * (s_c * gamma_c)).to(dt)
    q_e0 = (-0.5 * s_c * lam_rbf * gamma_c).to(dt)
    q_e1 = (s_t * tau_t * c_t).to(dt)
    q_e2 = (-0.5 * s_t * tau_t).to(dt)

    k_norm2 = (
        (k.float() * k.float()).sum(dim=-1, keepdim=True).clamp_max(float(d_head) * 4.0).to(dt)
    )  # [B, H_kv, T, 1]
    u_kv = u.expand(b_sz, h_kv, t_len, 1).to(dt)
    u2_kv = (u * u).expand(b_sz, h_kv, t_len, 1).to(dt)

    if (
        oca_q_raw is not None
        and oca_k_raw is not None
        and alpha_oca_res is not None
        and alpha_oca_sal is not None
    ):
        oq = oca_q_raw.float().view(b_sz, t_len, h_q, 5).permute(0, 2, 1, 3)
        z_qe1, z_qe2, z_beta, z_g1, z_g2 = oq.unbind(dim=-1)
        ok = oca_k_raw.float().view(b_sz, t_len, h_kv, 4).permute(0, 2, 1, 3)
        z_ke1, z_ke2, z_ks1, z_ks2 = ok.unbind(dim=-1)

        res_sc = (2.0 * torch.tanh(alpha_oca_res.float())).view(1, h_q, 1, 1)
        sal_sc = (2.0 * torch.tanh(alpha_oca_sal.float())).view(1, h_q, 1, 1)
        beta_q = torch.sigmoid(z_beta).unsqueeze(-1) * res_sc
        qe1 = torch.tanh(z_qe1).unsqueeze(-1)
        qe2 = torch.tanh(z_qe2).unsqueeze(-1)
        gam1_q = torch.tanh(z_g1).unsqueeze(-1) * sal_sc
        gam2_q = torch.tanh(z_g2).unsqueeze(-1) * sal_sc

        q_e3 = (s_t * beta_q * qe1).to(dt)
        q_e4 = (s_t * beta_q * qe2).to(dt)
        q_e5 = (-0.5 * s_t * beta_q).to(dt)
        q_e6 = (s_t * gam1_q).to(dt)
        q_e7 = (s_t * gam2_q).to(dt)
        q_aug = torch.cat((q_c, q_e0, q_e1, q_e2, q_e3, q_e4, q_e5, q_e6, q_e7), dim=-1)

        ke1 = torch.tanh(z_ke1).unsqueeze(-1)
        ke2 = torch.tanh(z_ke2).unsqueeze(-1)
        ke_r2 = ke1 * ke1 + ke2 * ke2
        ks1 = torch.tanh(z_ks1).unsqueeze(-1)
        ks2 = torch.tanh(z_ks2).unsqueeze(-1)
        k_aug = torch.cat(
            (k, k_norm2, u_kv, u2_kv, ke1.to(dt), ke2.to(dt), ke_r2.to(dt), ks1.to(dt), ks2.to(dt)),
            dim=-1,
        )
    else:
        q_pad = q.new_zeros((b_sz, h_q, t_len, 5))
        q_aug = torch.cat((q_c, q_e0, q_e1, q_e2, q_pad), dim=-1)
        k_pad = k.new_zeros((b_sz, h_kv, t_len, 5))
        k_aug = torch.cat((k, k_norm2, u_kv, u2_kv, k_pad), dim=-1)

    v_aug = F.pad(v, (0, 8))
    y_aug = fast_sdpa(
        q_aug, k_aug, v_aug, is_causal=is_causal, block_mask=block_mask, attn_mask=attn_mask
    )
    return y_aug[..., :d_head]


class _RingGQAGroup(nn.Module):
    """Single ring-growable GQA head group with optional `Spin(4)` rotors & Qwen3 output gate."""

    def __init__(
        self,
        n_rings: int,
        d_ring: int,
        n_heads: int,
        n_kv_heads: int,
        n_layers: int,
        max_seq_len: int = 512,
        use_value_residual: bool = False,
        zero_init_vres: bool = False,
        n_spin4_heads: int = 0,
        spin4_pos_mode: str = "hybrid_rope",
        spin4_init_alpha: float = 0.0,
        attn_gate_mode: str = "none",
        use_canon_b: bool = False,
        canon_kernel: int = 4,
        use_key_residual: bool = False,
        use_diff_attn: bool = False,
        use_cross_loop_attn: bool = False,
        use_gaussian_lens: bool = False,
        use_oca_freeslot: bool = False,
        ncm_plan_dim: int = 0,
        use_fp8: bool = False,
    ) -> None:
        super().__init__()
        self.n_rings = n_rings
        self.d_ring = d_ring
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.d_attn = d_ring
        self.d_head = self.d_attn // n_heads
        self.d_kv = n_kv_heads * self.d_head
        self.n_layers = n_layers
        self.max_seq_len = max_seq_len
        self.use_value_residual = use_value_residual
        self.n_spin4_heads = 0
        self.n_spin4_kv = 0
        self.spin4_m_h = 0
        self.spin4_pos_mode = str(spin4_pos_mode)
        self.attn_gate_mode = "none"
        self.use_canon_b = False
        self.canon_b_kernel = int(canon_kernel)
        self.use_key_residual = False
        self.use_diff_attn = False
        self.use_cross_loop_attn = False
        self.use_gaussian_lens = False
        self.use_oca_freeslot = False
        self.ncm_plan_dim = int(ncm_plan_dim)
        self.use_fp8 = bool(use_fp8)

        res_std = 0.02 / math.sqrt(2.0 * max(1, n_layers))
        self.wqkv_rings = nn.ModuleList()
        self.wo_rings = nn.ModuleList()
        self.alpha_in = nn.ParameterList()
        for c in range(n_rings):
            w_qkv = nn.Linear(d_ring, self.d_attn + 2 * self.d_kv, bias=False)
            w_o = nn.Linear(self.d_attn, d_ring, bias=False)
            nn.init.normal_(w_qkv.weight, std=0.02)
            nn.init.normal_(w_o.weight, std=res_std)
            self.wqkv_rings.append(w_qkv)
            self.wo_rings.append(w_o)
            self.alpha_in.append(nn.Parameter(torch.ones(1) if c == 0 else torch.zeros(1)))

        if use_value_residual:
            init_v = -10.0 if zero_init_vres else -3.0
            self.v_res_logit: nn.Parameter | None = nn.Parameter(
                torch.full((1, n_kv_heads, 1, 1), init_v, dtype=torch.float32)
            )
        else:
            self.register_parameter("v_res_logit", None)

        inv_f = 1.0 / (10000.0 ** (torch.arange(0, self.d_head, 2, dtype=torch.float32) / self.d_head))
        self.register_buffer("rope_inv_f", inv_f, persistent=False)
        t_init = torch.arange(max(1, max_seq_len), dtype=torch.float32)
        ang_init = torch.outer(t_init, inv_f)
        self.register_buffer("_rope_cos", torch.cos(ang_init).contiguous(), persistent=False)
        self.register_buffer("_rope_sin", torch.sin(ang_init).contiguous(), persistent=False)

        if n_spin4_heads > 0:
            self.attach_spin4_(
                n_spin4_heads,
                pos_mode=spin4_pos_mode,
                init_alpha=spin4_init_alpha,
            )
        if attn_gate_mode != "none":
            self.attach_attn_gate_(mode=attn_gate_mode)
        if use_canon_b:
            self.attach_canon_b_(kernel_size=canon_kernel)
        if use_key_residual:
            self.attach_key_residual_()
        if use_diff_attn:
            self.attach_diff_attn_()
        if use_cross_loop_attn:
            self.attach_cross_loop_attn_()
        if use_gaussian_lens or use_oca_freeslot:
            self.attach_gaussian_lens_()
        if use_oca_freeslot:
            self.attach_oca_freeslot_()
        if self.ncm_plan_dim > 0:
            self.plan_q_norm = nn.RMSNorm(self.ncm_plan_dim, eps=1e-6)
            self.w_q_ncm = nn.Linear(self.ncm_plan_dim, self.d_attn, bias=False)
            nn.init.normal_(self.w_q_ncm.weight, std=0.02)
            self.alpha_q_ncm = nn.Parameter(torch.zeros((1,), dtype=torch.float32))

    def attach_gaussian_lens_(
        self,
        *,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> bool:
        """Attach Joint Content-RBF + Moving Time-Window Gaussian-Lens FlashAttention."""
        if self.use_gaussian_lens:
            return False
        dev = self.wqkv_rings[0].weight.device
        dt = self.wqkv_rings[0].weight.dtype
        self.w_lens_rings = nn.ModuleList()
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(self.n_rings):
            wl = nn.Linear(self.d_ring, self.n_heads * 3, bias=False).to(device=dev, dtype=dt)
            nn.init.normal_(wl.weight, std=0.02)
            self.w_lens_rings.append(wl)
            added.append((wl.weight, "muon"))
        # Init alpha_rbf = 0.0 -> sigmoid(0)=0.5 RBF blend; alpha_time = 0.25 -> active time lens
        self.alpha_lens_rbf = nn.Parameter(torch.zeros((self.n_heads,), device=dev, dtype=torch.float32))
        self.alpha_lens_time = nn.Parameter(
            torch.full((self.n_heads,), 0.25, device=dev, dtype=torch.float32)
        )
        added.extend([(self.alpha_lens_rbf, "gate"), (self.alpha_lens_time, "gate")])
        self.use_gaussian_lens = True
        register_new_params_in_optimizer(optimizer, added)
        return True

    def attach_oca_freeslot_(
        self,
        *,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> bool:
        """Attach zero-shock Free-Slot Orbital Covalent Attention (OCA-v1, 0.00% extra SDPA FLOPs)."""
        if self.use_oca_freeslot:
            return False
        if not self.use_gaussian_lens:
            self.attach_gaussian_lens_(optimizer=optimizer)
        dev = self.wqkv_rings[0].weight.device
        dt = self.wqkv_rings[0].weight.dtype
        self.w_oca_q_rings = nn.ModuleList()
        self.w_oca_k_rings = nn.ModuleList()
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(self.n_rings):
            woq = nn.Linear(self.d_ring, self.n_heads * 5, bias=False).to(device=dev, dtype=dt)
            wok = nn.Linear(self.d_ring, self.n_kv_heads * 4, bias=False).to(device=dev, dtype=dt)
            nn.init.normal_(woq.weight, std=0.02)
            nn.init.normal_(wok.weight, std=0.02)
            self.w_oca_q_rings.append(woq)
            self.w_oca_k_rings.append(wok)
            added.extend([(woq.weight, "muon"), (wok.weight, "muon")])
        # Zero-init per-head gates -> bit-exact 0.000e+00 Step-0 drift with full slope on Step 1
        self.alpha_oca_res = nn.Parameter(
            torch.zeros((self.n_heads,), device=dev, dtype=torch.float32)
        )
        self.alpha_oca_sal = nn.Parameter(
            torch.zeros((self.n_heads,), device=dev, dtype=torch.float32)
        )
        added.extend([(self.alpha_oca_res, "gate"), (self.alpha_oca_sal, "gate")])
        self.use_oca_freeslot = True
        register_new_params_in_optimizer(optimizer, added)
        return True

    def attach_canon_b_(
        self,
        kernel_size: int = 4,
        *,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> bool:
        """Attach zero-shock Canon-B causal depthwise short-conv on packed Q/K/V (`0.0` Step-0 drift)."""
        if self.use_canon_b:
            return False
        qkv_dim = self.d_attn + 2 * self.d_kv
        dev = self.wqkv_rings[0].weight.device
        dt = self.wqkv_rings[0].weight.dtype
        self.canon_b_kernel = int(kernel_size)
        conv = nn.Conv1d(
            qkv_dim, qkv_dim, self.canon_b_kernel, groups=qkv_dim, bias=False
        ).to(device=dev, dtype=dt)
        nn.init.normal_(conv.weight, std=0.02)
        self.canon_b_dwconv = conv
        self.canon_b_alpha = nn.Parameter(torch.zeros((1,), device=dev, dtype=torch.float32))
        self.use_canon_b = True
        register_new_params_in_optimizer(
            optimizer, [(conv.weight, "adamw"), (self.canon_b_alpha, "gate")]
        )
        return True

    def attach_key_residual_(self, optimizer: torch.optim.Optimizer | None = None) -> bool:
        """Attach zero-shock Layer-0 Key Residual `k = k + tanh(alpha_k_res) * (k0 - k)`."""
        if self.use_key_residual:
            return False
        dev = self.wqkv_rings[0].weight.device
        self.alpha_k_res = nn.Parameter(
            torch.zeros((1, self.n_kv_heads, 1, 1), device=dev, dtype=torch.float32)
        )
        self.use_key_residual = True
        register_new_params_in_optimizer(optimizer, [(self.alpha_k_res, "gate")])
        return True

    def attach_diff_attn_(self, optimizer: torch.optim.Optimizer | None = None) -> bool:
        """Attach zero-shock paired Differential Attention noise-canceling (`0%` extra SDPA FLOPs)."""
        if self.use_diff_attn or self.n_heads < 2 or (self.n_heads % 2 != 0):
            return False
        dev = self.wqkv_rings[0].weight.device
        self.diff_lambda = nn.Parameter(
            torch.zeros((1, self.n_heads // 2, 2, 1, 1), device=dev, dtype=torch.float32)
        )
        self.use_diff_attn = True
        register_new_params_in_optimizer(optimizer, [(self.diff_lambda, "gate")])
        return True

    def attach_cross_loop_attn_(self, optimizer: torch.optim.Optimizer | None = None) -> bool:
        """Attach zero-shock Cross-Loop Iterative Q/K refinement (`q_r += alpha_q * q_{r-1}`)."""
        if self.use_cross_loop_attn:
            return False
        dev = self.wqkv_rings[0].weight.device
        self.alpha_loop_q = nn.Parameter(torch.zeros((1,), device=dev, dtype=torch.float32))
        self.alpha_loop_k = nn.Parameter(torch.zeros((1,), device=dev, dtype=torch.float32))
        self.use_cross_loop_attn = True
        register_new_params_in_optimizer(
            optimizer, [(self.alpha_loop_q, "gate"), (self.alpha_loop_k, "gate")]
        )
        return True

    @property
    def attn_gate_dim(self) -> int:
        if self.attn_gate_mode == "headwise":
            return self.n_heads
        if self.attn_gate_mode == "elementwise":
            return self.d_attn
        return 0

    def attach_attn_gate_(
        self,
        mode: str = "headwise",
        *,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> bool:
        """Attach zero-shock Qwen3 sigmoid attention output gate (`2 * sigmoid(W_g x + b_g)`).

        Initialized with `W_g = 0, b_g = 0` so `2 * sigmoid(0) = 1.0` gives exact `0.000e+00`
        Step-0 drift on pretrained checkpoints with maximum slope `0.5` for immediate Step-1 wakeup.
        """
        if mode == "none":
            return False
        if mode not in ("headwise", "elementwise"):
            raise ValueError(f"Unsupported attn_gate_mode={mode!r}; expected 'headwise' or 'elementwise'")
        if self.attn_gate_mode != "none":
            return False
        self.attn_gate_mode = str(mode)
        g_dim = self.attn_gate_dim
        dev = self.wqkv_rings[0].weight.device
        dt = self.wqkv_rings[0].weight.dtype
        self.w_gate_rings = nn.ModuleList()
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(self.n_rings):
            wg = nn.Linear(self.d_ring, g_dim, bias=False).to(device=dev, dtype=dt)
            nn.init.zeros_(wg.weight)
            self.w_gate_rings.append(wg)
            added.append((wg.weight, "muon"))
        self.b_gate = nn.Parameter(torch.zeros((g_dim,), device=dev, dtype=torch.float32))
        added.append((self.b_gate, "nodecay"))
        register_new_params_in_optimizer(optimizer, added)
        return True

    def _apply_attn_gate(self, y_h: torch.Tensor, x_sc: torch.Tensor) -> torch.Tensor:
        """Apply Qwen3 `2 * sigmoid(W_g x_sc + b_g)` gate to `[B, n_heads, T, d_head]`."""
        if self.attn_gate_mode == "none":
            return y_h
        b_size, _, t_len, _ = y_h.shape
        if self.n_rings == 1:
            w_g = self.w_gate_rings[0].weight
        else:
            w_g = torch.cat([r.weight for r in self.w_gate_rings], dim=1)
        z = F.linear(x_sc, w_g) + self.b_gate.to(x_sc.dtype)
        gate = (2.0 * torch.sigmoid(z.float())).to(y_h.dtype)
        if self.attn_gate_mode == "headwise":
            gate = gate.view(b_size, t_len, self.n_heads, 1).permute(0, 2, 1, 3)
        else:
            gate = gate.view(b_size, t_len, self.n_heads, self.d_head).permute(0, 2, 1, 3)
        return y_h * gate

    def attach_spin4_(
        self,
        n_spin4_heads: int,
        *,
        pos_mode: str = "hybrid_rope",
        init_alpha: float = 0.0,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> bool:
        """Attach zero-shock non-abelian `Spin(4)` dynamic rotors + parallel value transport.

        Converts the trailing `n_spin4_heads` query heads (and corresponding KV groups) to
        `SU(2)_L x SU(2)_R` dynamic rotors:
          - `pos_mode="hybrid_rope"` (default): applies dynamic left-rotors `D_t` on top of
            existing interleaved RoPE so `init_alpha=0.0` gives exact `0.000e+00` Step-0 drift
            on pretrained checkpoints while waking up on Step 1.
          - `pos_mode="spin4_subgroup"`: uses pure right-multiplied `SU(2)_L x SU(2)_R`
            relative-position subgroups on the Spin(4) heads (ideal for from-scratch training).
        """
        if self.n_spin4_heads > 0:
            return False
        rep = self.n_heads // self.n_kv_heads
        if n_spin4_heads <= 0 or n_spin4_heads > self.n_heads or (n_spin4_heads % rep != 0):
            raise ValueError(
                f"n_spin4_heads={n_spin4_heads} must be in (0, {self.n_heads}] and divisible by rep={rep}"
            )
        if self.d_head % 8 != 0:
            raise ValueError(f"Spin(4) heads require d_head % 8 == 0, got {self.d_head}")
        if pos_mode not in ("hybrid_rope", "spin4_subgroup"):
            raise ValueError(f"Unsupported spin4_pos_mode={pos_mode!r}")

        self.n_spin4_heads = int(n_spin4_heads)
        self.n_spin4_kv = self.n_spin4_heads // rep
        self.spin4_m_h = self.d_head // 8
        self.spin4_pos_mode = str(pos_mode)

        dev = self.wqkv_rings[0].weight.device
        dt = self.wqkv_rings[0].weight.dtype
        out_dim = self.n_spin4_kv * self.spin4_m_h * 6
        self.w_rot_rings = nn.ModuleList()
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(self.n_rings):
            w_rot = nn.Linear(self.d_ring, out_dim, bias=False).to(device=dev, dtype=dt)
            nn.init.normal_(w_rot.weight, std=0.02)
            self.w_rot_rings.append(w_rot)
            added.append((w_rot.weight, "muon"))
        self.alpha_rot = nn.Parameter(torch.full((1,), float(init_alpha), device=dev, dtype=torch.float32))
        added.append((self.alpha_rot, "gate"))

        if self.spin4_pos_mode == "spin4_subgroup":
            n_slots = self.spin4_m_h
            p_inv_f = 1.0 / (10000.0 ** (torch.arange(0, n_slots, dtype=torch.float32) / max(1, n_slots)))
            gen = torch.Generator().manual_seed(1337 + self.d_ring)
            ax_l = F.normalize(torch.randn(n_slots, 3, generator=gen), dim=-1)
            ax_r = F.normalize(torch.randn(n_slots, 3, generator=gen), dim=-1)
            self.register_buffer("spin4_pos_inv_f", p_inv_f.to(dev), persistent=False)
            self.register_buffer("spin4_pos_ax_L", ax_l.to(dev), persistent=False)
            self.register_buffer("spin4_pos_ax_R", ax_r.to(dev), persistent=False)

        register_new_params_in_optimizer(optimizer, added)
        return True

    def _spin4_pos_quats(self, pos_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact relative-position `SU(2)_L x SU(2)_R` subgroup for `[T]` or `[B, T]` positions."""
        pos_f = pos_ids.float().unsqueeze(-1)  # [..., 1]
        ang = 0.5 * pos_f * self.spin4_pos_inv_f.to(pos_ids.device)  # [..., m_h]
        c = torch.cos(ang).unsqueeze(-1)
        s = torch.sin(ang).unsqueeze(-1)
        ax_l = self.spin4_pos_ax_L.to(pos_ids.device)
        ax_r = self.spin4_pos_ax_R.to(pos_ids.device)
        p_l = torch.cat((c, s * ax_l), dim=-1)
        p_r = torch.cat((c, s * ax_r), dim=-1)
        return p_l, p_r

    def _compute_spin4_rotors(self, x_sc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute dynamic `SU(2)_L x SU(2)_R` rotors `[B, n_spin4_kv, T, m_h, 4]` from ring-scaled `x_sc`."""
        b_size, t_len, _ = x_sc.shape
        if self.n_rings == 1:
            rot_raw = F.linear(x_sc, self.w_rot_rings[0].weight)
        else:
            w_rot_cat = torch.cat([r.weight for r in self.w_rot_rings], dim=1)
            rot_raw = F.linear(x_sc, w_rot_cat)
        b_all = (rot_raw.float() * self.alpha_rot.float()).view(
            b_size, t_len, self.n_spin4_kv, self.spin4_m_h, 2, 3
        )
        b_all = b_all.permute(0, 2, 1, 3, 4, 5)
        q_dyn_l = _su2_exp(b_all[..., 0, :])
        q_dyn_r = _su2_exp(b_all[..., 1, :])
        return q_dyn_l, q_dyn_r

    def _apply_spin4_qkv(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q_dyn_l: torch.Tensor,
        q_dyn_r: torch.Tensor,
        *,
        pos_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply `Spin(4)` dynamic left-rotors (and optional subgroup pos) to trailing heads."""
        b_size, _, t_len, _ = q.shape
        dt = q.dtype
        rep = self.n_heads // self.n_kv_heads
        h_rope = self.n_heads - self.n_spin4_heads
        kv_rope = self.n_kv_heads - self.n_spin4_kv
        m_h = self.spin4_m_h

        q_dyn_lq = q_dyn_l.repeat_interleave(rep, dim=1) if rep != 1 else q_dyn_l
        q_dyn_rq = q_dyn_r.repeat_interleave(rep, dim=1) if rep != 1 else q_dyn_r

        q_sp = q[:, h_rope:].float().view(b_size, self.n_spin4_heads, t_len, m_h, 2, 4)
        k_sp = k[:, kv_rope:].float().view(b_size, self.n_spin4_kv, t_len, m_h, 2, 4)
        v_sp = v[:, kv_rope:].float().view(b_size, self.n_spin4_kv, t_len, m_h, 2, 4)

        q_l = _quat_mul(q_dyn_lq, q_sp[..., 0, :])
        q_r = _quat_mul(q_dyn_rq, q_sp[..., 1, :])
        k_l = _quat_mul(q_dyn_l, k_sp[..., 0, :])
        k_r = _quat_mul(q_dyn_r, k_sp[..., 1, :])

        if self.spin4_pos_mode == "spin4_subgroup":
            if pos_ids is None:
                p_l, p_r = self._spin4_pos_quats(torch.arange(t_len, device=q.device, dtype=torch.long))
                p_l = p_l.view(1, 1, t_len, m_h, 4)
                p_r = p_r.view(1, 1, t_len, m_h, 4)
            else:
                p_l, p_r = self._spin4_pos_quats(pos_ids)
                p_l = p_l.unsqueeze(1)
                p_r = p_r.unsqueeze(1)
            q_l = _quat_mul(q_l, p_l)
            q_r = _quat_mul(q_r, p_r)
            k_l = _quat_mul(k_l, p_l)
            k_r = _quat_mul(k_r, p_r)

        v_l = _quat_mul(q_dyn_l, v_sp[..., 0, :])
        v_r = _quat_mul(q_dyn_r, v_sp[..., 1, :])

        q_sp_out = torch.stack((q_l, q_r), dim=-2).reshape(b_size, self.n_spin4_heads, t_len, self.d_head).to(dt)
        k_sp_out = torch.stack((k_l, k_r), dim=-2).reshape(b_size, self.n_spin4_kv, t_len, self.d_head).to(dt)
        v_sp_out = torch.stack((v_l, v_r), dim=-2).reshape(b_size, self.n_spin4_kv, t_len, self.d_head).to(dt)

        if h_rope == 0:
            return q_sp_out, k_sp_out, v_sp_out
        return (
            torch.cat((q[:, :h_rope], q_sp_out), dim=1),
            torch.cat((k[:, :kv_rope], k_sp_out), dim=1),
            torch.cat((v[:, :kv_rope], v_sp_out), dim=1),
        )

    def _unwind_spin4_out(
        self, y: torch.Tensor, q_dyn_l: torch.Tensor, q_dyn_r: torch.Tensor
    ) -> torch.Tensor:
        """Apply parallel-transport inverse `D_t^{-1}` to trailing `Spin(4)` attention outputs."""
        b_size, _, t_len, _ = y.shape
        dt = y.dtype
        rep = self.n_heads // self.n_kv_heads
        h_rope = self.n_heads - self.n_spin4_heads
        m_h = self.spin4_m_h
        q_dyn_lq = q_dyn_l.repeat_interleave(rep, dim=1) if rep != 1 else q_dyn_l
        q_dyn_rq = q_dyn_r.repeat_interleave(rep, dim=1) if rep != 1 else q_dyn_r

        y_sp = y[:, h_rope:].float().view(b_size, self.n_spin4_heads, t_len, m_h, 2, 4)
        y_l = _quat_mul(_quat_conj(q_dyn_lq), y_sp[..., 0, :])
        y_r = _quat_mul(_quat_conj(q_dyn_rq), y_sp[..., 1, :])
        y_sp_out = torch.stack((y_l, y_r), dim=-2).reshape(b_size, self.n_spin4_heads, t_len, self.d_head).to(dt)
        if h_rope == 0:
            return y_sp_out
        return torch.cat((y[:, :h_rope], y_sp_out), dim=1)

    def _get_rope_cos_sin(self, t_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if t_len <= self._rope_cos.shape[0] and self._rope_cos.device == device:
            return self._rope_cos[:t_len], self._rope_sin[:t_len]
        alloc_len = max(t_len, self.max_seq_len)
        t = torch.arange(alloc_len, device=device, dtype=torch.float32)
        ang = torch.outer(t, self.rope_inv_f.to(device))
        cos = torch.cos(ang).contiguous()
        sin = torch.sin(ang).contiguous()
        if not torch.compiler.is_compiling():
            self._rope_cos = cos
            self._rope_sin = sin
        return cos[:t_len], sin[:t_len]

    def grow_rings_(self, delta_c: int, optimizer: torch.optim.Optimizer | None = None) -> None:
        dev = self.wqkv_rings[0].weight.device
        dt = self.wqkv_rings[0].weight.dtype
        res_std = 0.02 / math.sqrt(2.0 * max(1, self.n_layers))
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(delta_c):
            w_qkv = nn.Linear(self.d_ring, self.d_attn + 2 * self.d_kv, bias=False).to(
                device=dev, dtype=dt
            )
            w_o = nn.Linear(self.d_attn, self.d_ring, bias=False).to(device=dev, dtype=dt)
            nn.init.normal_(w_qkv.weight, std=0.02)
            nn.init.normal_(w_o.weight, std=res_std)
            a = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
            self.wqkv_rings.append(w_qkv)
            self.wo_rings.append(w_o)
            self.alpha_in.append(a)
            added.extend([(w_qkv.weight, "muon"), (w_o.weight, "muon"), (a, "gate")])
            if self.n_spin4_heads > 0:
                w_rot = nn.Linear(
                    self.d_ring, self.n_spin4_kv * self.spin4_m_h * 6, bias=False
                ).to(device=dev, dtype=dt)
                nn.init.normal_(w_rot.weight, std=0.02)
                self.w_rot_rings.append(w_rot)
                added.append((w_rot.weight, "muon"))
            if self.attn_gate_mode != "none":
                wg = nn.Linear(self.d_ring, self.attn_gate_dim, bias=False).to(device=dev, dtype=dt)
                nn.init.zeros_(wg.weight)
                self.w_gate_rings.append(wg)
                added.append((wg.weight, "muon"))
            if self.use_gaussian_lens:
                wl = nn.Linear(self.d_ring, self.n_heads * 3, bias=False).to(device=dev, dtype=dt)
                nn.init.normal_(wl.weight, std=0.02)
                self.w_lens_rings.append(wl)
                added.append((wl.weight, "muon"))
            if self.use_oca_freeslot:
                woq = nn.Linear(self.d_ring, self.n_heads * 5, bias=False).to(device=dev, dtype=dt)
                wok = nn.Linear(self.d_ring, self.n_kv_heads * 4, bias=False).to(device=dev, dtype=dt)
                nn.init.normal_(woq.weight, std=0.02)
                nn.init.normal_(wok.weight, std=0.02)
                self.w_oca_q_rings.append(woq)
                self.w_oca_k_rings.append(wok)
                added.extend([(woq.weight, "muon"), (wok.weight, "muon")])
        self.n_rings += delta_c
        register_new_params_in_optimizer(optimizer, added)

    def _rope(self, x: torch.Tensor) -> torch.Tensor:
        t_len = x.shape[2]
        t = torch.arange(t_len, device=x.device, dtype=torch.float32)
        ang = torch.outer(t, self.rope_inv_f.to(x.device))
        c = torch.cos(ang).to(x.dtype).view(1, 1, t_len, -1)
        s = torch.sin(ang).to(x.dtype).view(1, 1, t_len, -1)
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)

    def forward(
        self,
        x: torch.Tensor,
        v0: torch.Tensor | None = None,
        block_mask: Any = None,
        *,
        k0: torch.Tensor | None = None,
        prev_qk: tuple[torch.Tensor, torch.Tensor] | None = None,
        c_plan: torch.Tensor | None = None,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        is_causal: bool = True,
        attn_mask: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> Any:
        b_size, t_len, _ = x.shape
        if self.n_rings == 1:
            x_sc = x * self.alpha_in[0].to(x.dtype)
            qkv = linear_op(x_sc, self.wqkv_rings[0].weight, use_fp8=self.use_fp8)
        else:
            alphas = torch.cat(list(self.alpha_in), dim=0).to(x.dtype)
            x_sc = (
                x.view(b_size, t_len, self.n_rings, self.d_ring)
                * alphas.view(1, 1, self.n_rings, 1)
            ).reshape(b_size, t_len, -1)
            w_cat = torch.cat([r.weight for r in self.wqkv_rings], dim=1)
            qkv = linear_op(x_sc, w_cat, use_fp8=self.use_fp8)

        if self.use_canon_b:
            qkv = canon_dwconv1d_silu_add(
                qkv,
                self.canon_b_dwconv.weight,
                self.canon_b_alpha,
                self.d_attn + 2 * self.d_kv,
            )

        q, k, v = qkv.split((self.d_attn, self.d_kv, self.d_kv), dim=-1)
        q_v = q.view(b_size, t_len, self.n_heads, self.d_head).transpose(1, 2)
        k_v = k.view(b_size, t_len, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = v.view(b_size, t_len, self.n_kv_heads, self.d_head).transpose(1, 2)
        v_raw = v
        k_raw = k_v
        if self.use_value_residual and v0 is not None and self.v_res_logit is not None:
            lam = torch.sigmoid(self.v_res_logit).to(v.dtype)
            v = (1.0 - lam) * v + lam * v0.to(v.dtype)
        if self.use_key_residual and k0 is not None:
            lam_k = torch.tanh(self.alpha_k_res).to(k_v.dtype)
            k_v = k_v + lam_k * (k0.to(k_v.dtype) - k_v)
        if self.use_cross_loop_attn and prev_qk is not None:
            pq, pk = prev_qk
            q_v = q_v + self.alpha_loop_q.to(q_v.dtype) * pq.to(q_v.dtype)
            k_v = k_v + self.alpha_loop_k.to(k_v.dtype) * pk.to(k_v.dtype)
        if self.ncm_plan_dim > 0 and c_plan is not None:
            q_ncm = self.w_q_ncm(self.plan_q_norm(c_plan).to(q_v.dtype))
            q_v = q_v + self.alpha_q_ncm.to(q_v.dtype) * q_ncm.view(
                b_size, t_len, self.n_heads, self.d_head
            ).transpose(1, 2)
        cur_qk = (q_v, k_v)

        def _run_group_sdpa(q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor) -> torch.Tensor:
            if not self.use_gaussian_lens:
                return fast_sdpa(
                    q_in, k_in, v_in, is_causal=is_causal, block_mask=block_mask, attn_mask=attn_mask
                )
            w_l = (
                self.w_lens_rings[0].weight
                if self.n_rings == 1
                else torch.cat([r.weight for r in self.w_lens_rings], dim=1)
            )
            oca_q_raw: torch.Tensor | None = None
            oca_k_raw: torch.Tensor | None = None
            a_oca_res: torch.Tensor | None = None
            a_oca_sal: torch.Tensor | None = None
            if self.use_oca_freeslot:
                w_oq = (
                    self.w_oca_q_rings[0].weight
                    if self.n_rings == 1
                    else torch.cat([r.weight for r in self.w_oca_q_rings], dim=1)
                )
                w_ok = (
                    self.w_oca_k_rings[0].weight
                    if self.n_rings == 1
                    else torch.cat([r.weight for r in self.w_oca_k_rings], dim=1)
                )
                oca_q_raw = F.linear(x_sc, w_oq)
                oca_k_raw = F.linear(x_sc, w_ok)
                a_oca_res = self.alpha_oca_res
                a_oca_sal = self.alpha_oca_sal
            return _gaussian_lens_sdpa(
                q_in,
                k_in,
                v_in,
                F.linear(x_sc, w_l),
                self.alpha_lens_rbf,
                self.alpha_lens_time,
                self.max_seq_len,
                block_mask=block_mask,
                is_causal=is_causal,
                attn_mask=attn_mask,
                oca_q_raw=oca_q_raw,
                oca_k_raw=oca_k_raw,
                alpha_oca_res=a_oca_res,
                alpha_oca_sal=a_oca_sal,
            )

        if self.n_spin4_heads == 0:
            cos, sin = (
                rope_cos_sin if rope_cos_sin is not None else self._get_rope_cos_sin(t_len, x.device)
            )
            q, k = rope_qk_interleaved(q_v, k_v, cos, sin)
            y_h = _run_group_sdpa(q, k, v)
        else:
            if self.spin4_pos_mode == "hybrid_rope":
                cos, sin = (
                    rope_cos_sin
                    if rope_cos_sin is not None
                    else self._get_rope_cos_sin(t_len, x.device)
                )
                q, k = rope_qk_interleaved(q_v, k_v, cos, sin)
            else:
                h_rope = self.n_heads - self.n_spin4_heads
                kv_rope = self.n_kv_heads - self.n_spin4_kv
                if h_rope > 0:
                    cos, sin = (
                        rope_cos_sin
                        if rope_cos_sin is not None
                        else self._get_rope_cos_sin(t_len, x.device)
                    )
                    qr, kr = rope_qk_interleaved(q_v[:, :h_rope], k_v[:, :kv_rope], cos, sin)
                    q = torch.cat((qr, q_v[:, h_rope:]), dim=1)
                    k = torch.cat((kr, k_v[:, kv_rope:]), dim=1)
                else:
                    q, k = q_v, k_v
            q_dyn_l, q_dyn_r = self._compute_spin4_rotors(x_sc)
            q, k, v = self._apply_spin4_qkv(q, k, v, q_dyn_l, q_dyn_r)
            y_h = _run_group_sdpa(q, k, v)
            y_h = self._unwind_spin4_out(y_h, q_dyn_l, q_dyn_r)

        if self.use_diff_attn:
            y_pair = y_h.view(b_size, self.n_heads // 2, 2, t_len, self.d_head)
            lam_d = (0.5 * torch.tanh(self.diff_lambda.float())).to(y_h.dtype)
            y0_d = y_pair[:, :, 0] - lam_d[:, :, 0] * y_pair[:, :, 1]
            y1_d = y_pair[:, :, 1] - lam_d[:, :, 1] * y_pair[:, :, 0]
            y_h = torch.stack((y0_d, y1_d), dim=2).reshape(b_size, self.n_heads, t_len, self.d_head)

        if self.attn_gate_mode != "none":
            y_h = self._apply_attn_gate(y_h, x_sc)
        y = y_h.transpose(1, 2).reshape(b_size, t_len, self.d_attn)
        if self.n_rings == 1:
            out = linear_op(y, self.wo_rings[0].weight, use_fp8=self.use_fp8)
        else:
            w_o_cat = torch.cat([r.weight for r in self.wo_rings], dim=0)
            out = linear_op(y, w_o_cat, use_fp8=self.use_fp8)
        if return_aux:
            return out, v_raw, k_raw, cur_qk
        return out, v_raw


class RingGQA(nn.Module):
    """Ring- and Head-Group-growable GQA with fused multi-group batching, `Spin(4)` & Qwen3 gate."""

    def __init__(
        self,
        n_rings: int,
        d_ring: int,
        n_heads: int,
        n_kv_heads: int,
        n_layers: int,
        max_seq_len: int = 512,
        n_head_groups: int = 1,
        use_value_residual: bool = False,
        zero_init_vres: bool = False,
        n_spin4_heads: int = 0,
        spin4_pos_mode: str = "hybrid_rope",
        spin4_init_alpha: float = 0.0,
        attn_gate_mode: str = "none",
        use_canon_b: bool = False,
        canon_kernel: int = 4,
        use_key_residual: bool = False,
        use_diff_attn: bool = False,
        use_cross_loop_attn: bool = False,
        use_gaussian_lens: bool = False,
        use_oca_freeslot: bool = False,
        ncm_plan_dim: int = 0,
        use_fp8: bool = False,
    ) -> None:
        super().__init__()
        self.n_rings = n_rings
        self.d_ring = d_ring
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_layers = n_layers
        self.max_seq_len = max_seq_len
        self.use_value_residual = use_value_residual
        self.n_spin4_heads = int(n_spin4_heads)
        self.spin4_pos_mode = str(spin4_pos_mode)
        self.attn_gate_mode = str(attn_gate_mode)
        self.use_canon_b = bool(use_canon_b)
        self.canon_b_kernel = int(canon_kernel)
        self.use_key_residual = bool(use_key_residual)
        self.use_diff_attn = bool(use_diff_attn)
        self.use_cross_loop_attn = bool(use_cross_loop_attn)
        self.use_gaussian_lens = bool(use_gaussian_lens or use_oca_freeslot)
        self.use_oca_freeslot = bool(use_oca_freeslot)
        self.ncm_plan_dim = int(ncm_plan_dim)
        self.use_fp8 = bool(use_fp8)

        self.head_groups = nn.ModuleList(
            [
                _RingGQAGroup(
                    n_rings,
                    d_ring,
                    n_heads,
                    n_kv_heads,
                    n_layers,
                    max_seq_len=max_seq_len,
                    use_value_residual=use_value_residual,
                    zero_init_vres=zero_init_vres,
                    n_spin4_heads=n_spin4_heads,
                    spin4_pos_mode=spin4_pos_mode,
                    spin4_init_alpha=spin4_init_alpha,
                    attn_gate_mode=attn_gate_mode,
                    use_canon_b=use_canon_b,
                    canon_kernel=canon_kernel,
                    use_key_residual=use_key_residual,
                    use_diff_attn=use_diff_attn,
                    use_cross_loop_attn=use_cross_loop_attn,
                    use_gaussian_lens=self.use_gaussian_lens,
                    use_oca_freeslot=self.use_oca_freeslot,
                    ncm_plan_dim=ncm_plan_dim,
                    use_fp8=use_fp8,
                )
                for _ in range(n_head_groups)
            ]
        )
        self.group_alphas = nn.ParameterList(
            [nn.Parameter(torch.ones(1) if g == 0 else torch.zeros(1)) for g in range(n_head_groups)]
        )

    @property
    def n_head_groups(self) -> int:
        return len(self.head_groups)

    def attach_canon_b_(
        self,
        kernel_size: int = 4,
        *,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> int:
        n_attached = 0
        for grp in self.head_groups:
            assert isinstance(grp, _RingGQAGroup)
            if grp.attach_canon_b_(kernel_size=kernel_size, optimizer=optimizer):
                n_attached += 1
        self.use_canon_b = True
        self.canon_b_kernel = int(kernel_size)
        return n_attached

    def attach_key_residual_(self, optimizer: torch.optim.Optimizer | None = None) -> int:
        n_attached = 0
        for grp in self.head_groups:
            assert isinstance(grp, _RingGQAGroup)
            if grp.attach_key_residual_(optimizer=optimizer):
                n_attached += 1
        self.use_key_residual = True
        return n_attached

    def attach_diff_attn_(self, optimizer: torch.optim.Optimizer | None = None) -> int:
        n_attached = 0
        for grp in self.head_groups:
            assert isinstance(grp, _RingGQAGroup)
            if grp.attach_diff_attn_(optimizer=optimizer):
                n_attached += 1
        if n_attached > 0:
            self.use_diff_attn = True
        return n_attached

    def attach_cross_loop_attn_(self, optimizer: torch.optim.Optimizer | None = None) -> int:
        n_attached = 0
        for grp in self.head_groups:
            assert isinstance(grp, _RingGQAGroup)
            if grp.attach_cross_loop_attn_(optimizer=optimizer):
                n_attached += 1
        self.use_cross_loop_attn = True
        return n_attached

    def attach_gaussian_lens_(self, optimizer: torch.optim.Optimizer | None = None) -> int:
        n_attached = 0
        for grp in self.head_groups:
            assert isinstance(grp, _RingGQAGroup)
            if grp.attach_gaussian_lens_(optimizer=optimizer):
                n_attached += 1
        self.use_gaussian_lens = True
        return n_attached

    def attach_oca_freeslot_(self, optimizer: torch.optim.Optimizer | None = None) -> int:
        n_attached = 0
        for grp in self.head_groups:
            assert isinstance(grp, _RingGQAGroup)
            if grp.attach_oca_freeslot_(optimizer=optimizer):
                n_attached += 1
        self.use_gaussian_lens = True
        self.use_oca_freeslot = True
        return n_attached

    def attach_attn_gate_(
        self,
        mode: str = "headwise",
        *,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> int:
        n_attached = 0
        for grp in self.head_groups:
            assert isinstance(grp, _RingGQAGroup)
            if grp.attach_attn_gate_(mode=mode, optimizer=optimizer):
                n_attached += 1
        if mode != "none":
            self.attn_gate_mode = str(mode)
        return n_attached

    def attach_spin4_(
        self,
        n_spin4_heads: int,
        *,
        pos_mode: str = "hybrid_rope",
        init_alpha: float = 0.0,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> int:
        n_attached = 0
        for grp in self.head_groups:
            assert isinstance(grp, _RingGQAGroup)
            if grp.attach_spin4_(
                n_spin4_heads,
                pos_mode=pos_mode,
                init_alpha=init_alpha,
                optimizer=optimizer,
            ):
                n_attached += 1
        self.n_spin4_heads = int(n_spin4_heads)
        self.spin4_pos_mode = str(pos_mode)
        return n_attached

    def grow_rings_(self, delta_c: int, optimizer: torch.optim.Optimizer | None = None) -> None:
        for grp in self.head_groups:
            grp.grow_rings_(delta_c, optimizer=optimizer)
        self.n_rings += delta_c

    def grow_heads_(self, delta_groups: int = 1, optimizer: torch.optim.Optimizer | None = None) -> None:
        dev = self.head_groups[0].wqkv_rings[0].weight.device
        dt = self.head_groups[0].wqkv_rings[0].weight.dtype
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(delta_groups):
            grp = _RingGQAGroup(
                self.n_rings,
                self.d_ring,
                self.n_heads,
                self.n_kv_heads,
                self.n_layers,
                max_seq_len=self.max_seq_len,
                use_value_residual=self.use_value_residual,
                zero_init_vres=True,
                n_spin4_heads=self.n_spin4_heads,
                spin4_pos_mode=self.spin4_pos_mode,
                spin4_init_alpha=0.0,
                attn_gate_mode=self.attn_gate_mode,
                use_canon_b=self.use_canon_b,
                canon_kernel=self.canon_b_kernel,
                use_key_residual=self.use_key_residual,
                use_diff_attn=self.use_diff_attn,
                use_cross_loop_attn=self.use_cross_loop_attn,
                use_gaussian_lens=self.use_gaussian_lens,
                use_oca_freeslot=self.use_oca_freeslot,
                ncm_plan_dim=self.ncm_plan_dim,
                use_fp8=self.use_fp8,
            ).to(device=dev, dtype=dt)
            with torch.no_grad():
                for a in grp.alpha_in:
                    a.fill_(1.0)
            ga = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
            self.head_groups.append(grp)
            self.group_alphas.append(ga)
            for nm, p in grp.named_parameters():
                if "v_res_logit" in nm or "b_gate" in nm or "plan_q_norm" in nm:
                    added.append((p, "nodecay"))
                elif (
                    "alpha_" in nm
                    or "diff_lambda" in nm
                    or "canon_b_alpha" in nm
                ):
                    added.append((p, "gate"))
                elif "canon_b_dwconv" in nm:
                    added.append((p, "adamw"))
                else:
                    added.append((p, "muon"))
            added.append((ga, "gate"))
        register_new_params_in_optimizer(optimizer, added)

    def _forward_sequential_groups(
        self,
        x: torch.Tensor,
        v0_list: list[torch.Tensor] | None = None,
        block_mask: Any = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        total: torch.Tensor | None = None
        v_raws: list[torch.Tensor] = []
        for gi, (grp, ga) in enumerate(zip(self.head_groups, self.group_alphas, strict=False)):
            v0 = None if (v0_list is None or gi >= len(v0_list)) else v0_list[gi]
            yg, vr = grp(x, v0=v0, block_mask=block_mask)
            v_raws.append(vr)
            yg = yg * ga.to(yg.dtype)
            total = yg if total is None else (total + yg)
        assert total is not None
        return total, v_raws

    def _forward_fused_groups(
        self,
        x: torch.Tensor,
        v0_list: list[torch.Tensor] | None = None,
        block_mask: Any = None,
        *,
        k0_list: list[torch.Tensor] | None = None,
        prev_qk: tuple[torch.Tensor, torch.Tensor] | None = None,
        c_plan: torch.Tensor | None = None,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        is_causal: bool = True,
        attn_mask: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> Any:
        """Single-GEMM / single-SDPA fused path across all `G = n_head_groups` groups."""
        b_size, t_len, _ = x.shape
        g_cnt = len(self.head_groups)
        grp0 = self.head_groups[0]
        assert isinstance(grp0, _RingGQAGroup)
        n_heads = grp0.n_heads
        n_kv = grp0.n_kv_heads
        d_head = grp0.d_head
        d_attn = grp0.d_attn
        d_kv = grp0.d_kv
        qkv_dim = d_attn + 2 * d_kv

        # 1. Single fused QKV GEMM with per-group ring alphas folded into weights (zero [B,T,D] copies!)
        w_qkv_list: list[torch.Tensor] = []
        for grp in self.head_groups:
            assert isinstance(grp, _RingGQAGroup)
            if self.n_rings == 1:
                w_g = grp.wqkv_rings[0].weight * grp.alpha_in[0].to(grp.wqkv_rings[0].weight.dtype)
            else:
                w_g = torch.cat(
                    [
                        r.weight * a.to(r.weight.dtype)
                        for r, a in zip(grp.wqkv_rings, grp.alpha_in, strict=True)
                    ],
                    dim=1,
                )
            w_qkv_list.append(w_g)
        qkv_flat = linear_op(x, torch.cat(w_qkv_list, dim=0), use_fp8=self.use_fp8)
        if grp0.use_canon_b:
            cw_cat = torch.cat([grp.canon_b_dwconv.weight for grp in self.head_groups], dim=0)
            ca_cat = torch.cat([grp.canon_b_alpha for grp in self.head_groups], dim=0)
            qkv_flat = canon_dwconv1d_silu_add(qkv_flat, cw_cat, ca_cat, qkv_dim)
        qkv_all = qkv_flat.view(b_size, t_len, g_cnt, qkv_dim)
        q_raw, k_raw_flat, v_raw_flat = qkv_all.split((d_attn, d_kv, d_kv), dim=-1)

        q_g = q_raw.view(b_size, t_len, g_cnt, n_heads, d_head).permute(0, 2, 3, 1, 4)
        k_g = k_raw_flat.view(b_size, t_len, g_cnt, n_kv, d_head).permute(0, 2, 3, 1, 4)
        v_g = v_raw_flat.view(b_size, t_len, g_cnt, n_kv, d_head).permute(0, 2, 3, 1, 4)
        v_raws = [v_g[:, gi] for gi in range(g_cnt)]
        k_raws = [k_g[:, gi] for gi in range(g_cnt)]

        # 2. Vectorized Value Residual, Key Residual & Cross-Loop Q/K Refinement across all groups
        if (
            self.use_value_residual
            and v0_list is not None
            and len(v0_list) == g_cnt
            and grp0.v_res_logit is not None
        ):
            v0_stack = torch.stack(v0_list, dim=1).to(v_g.dtype)
            lam = torch.sigmoid(
                torch.stack(
                    [grp.v_res_logit for grp in self.head_groups if grp.v_res_logit is not None],
                    dim=1,
                )
            ).to(v_g.dtype)
            v_g = (1.0 - lam) * v_g + lam * v0_stack
        if grp0.use_key_residual and k0_list is not None and len(k0_list) == g_cnt:
            k0_stack = torch.stack(k0_list, dim=1).to(k_g.dtype)
            lam_k = torch.tanh(
                torch.stack([grp.alpha_k_res for grp in self.head_groups], dim=1)
            ).to(k_g.dtype)
            k_g = k_g + lam_k * (k0_stack - k_g)
        if grp0.use_cross_loop_attn and prev_qk is not None:
            pq, pk = prev_qk
            aq = torch.cat([grp.alpha_loop_q for grp in self.head_groups], dim=0).to(q_g.dtype)
            ak = torch.cat([grp.alpha_loop_k for grp in self.head_groups], dim=0).to(k_g.dtype)
            q_g = q_g + aq.view(1, g_cnt, 1, 1, 1) * pq.to(q_g.dtype)
            k_g = k_g + ak.view(1, g_cnt, 1, 1, 1) * pk.to(k_g.dtype)
        if grp0.ncm_plan_dim > 0 and c_plan is not None:
            q_ncm_list = [
                grp.w_q_ncm(grp.plan_q_norm(c_plan).to(q_g.dtype)) * grp.alpha_q_ncm.to(q_g.dtype)
                for grp in self.head_groups
            ]
            q_ncm_g = torch.stack(q_ncm_list, dim=2).view(
                b_size, t_len, g_cnt, n_heads, d_head
            ).permute(0, 2, 3, 1, 4)
            q_g = q_g + q_ncm_g
        cur_qk = (q_g, k_g)

        def _fused_sdpa_call(qf_in: torch.Tensor, kf_in: torch.Tensor, vf_in: torch.Tensor) -> torch.Tensor:
            if not grp0.use_gaussian_lens:
                return fast_sdpa(
                    qf_in, kf_in, vf_in, is_causal=is_causal, block_mask=block_mask, attn_mask=attn_mask
                )
            w_lens_list: list[torch.Tensor] = []
            for grp in self.head_groups:
                assert isinstance(grp, _RingGQAGroup)
                if self.n_rings == 1:
                    wl = grp.w_lens_rings[0].weight * grp.alpha_in[0].to(grp.w_lens_rings[0].weight.dtype)
                else:
                    wl = torch.cat(
                        [
                            r.weight * a.to(r.weight.dtype)
                            for r, a in zip(grp.w_lens_rings, grp.alpha_in, strict=True)
                        ],
                        dim=1,
                    )
                w_lens_list.append(wl)
            lens_raw = F.linear(x, torch.cat(w_lens_list, dim=0))
            a_rbf = torch.cat([grp.alpha_lens_rbf for grp in self.head_groups], dim=0)
            a_time = torch.cat([grp.alpha_lens_time for grp in self.head_groups], dim=0)
            oca_q_raw: torch.Tensor | None = None
            oca_k_raw: torch.Tensor | None = None
            a_oca_res: torch.Tensor | None = None
            a_oca_sal: torch.Tensor | None = None
            if grp0.use_oca_freeslot:
                w_oq_list: list[torch.Tensor] = []
                w_ok_list: list[torch.Tensor] = []
                for grp in self.head_groups:
                    assert isinstance(grp, _RingGQAGroup)
                    if self.n_rings == 1:
                        woq = grp.w_oca_q_rings[0].weight * grp.alpha_in[0].to(
                            grp.w_oca_q_rings[0].weight.dtype
                        )
                        wok = grp.w_oca_k_rings[0].weight * grp.alpha_in[0].to(
                            grp.w_oca_k_rings[0].weight.dtype
                        )
                    else:
                        woq = torch.cat(
                            [
                                r.weight * a.to(r.weight.dtype)
                                for r, a in zip(grp.w_oca_q_rings, grp.alpha_in, strict=True)
                            ],
                            dim=1,
                        )
                        wok = torch.cat(
                            [
                                r.weight * a.to(r.weight.dtype)
                                for r, a in zip(grp.w_oca_k_rings, grp.alpha_in, strict=True)
                            ],
                            dim=1,
                        )
                    w_oq_list.append(woq)
                    w_ok_list.append(wok)
                oca_q_raw = F.linear(x, torch.cat(w_oq_list, dim=0))
                oca_k_raw = F.linear(x, torch.cat(w_ok_list, dim=0))
                a_oca_res = torch.cat([grp.alpha_oca_res for grp in self.head_groups], dim=0)
                a_oca_sal = torch.cat([grp.alpha_oca_sal for grp in self.head_groups], dim=0)
            return _gaussian_lens_sdpa(
                qf_in,
                kf_in,
                vf_in,
                lens_raw,
                a_rbf,
                a_time,
                grp0.max_seq_len,
                block_mask=block_mask,
                is_causal=is_causal,
                attn_mask=attn_mask,
                oca_q_raw=oca_q_raw,
                oca_k_raw=oca_k_raw,
                alpha_oca_res=a_oca_res,
                alpha_oca_sal=a_oca_sal,
            )

        # 3. Single-launch RoPE + vectorized Spin(4) rotors + single-launch Flash/Flex/Gaussian SDPA
        if grp0.n_spin4_heads == 0:
            q_flat = q_g.reshape(b_size, g_cnt * n_heads, t_len, d_head)
            k_flat = k_g.reshape(b_size, g_cnt * n_kv, t_len, d_head)
            v_flat = v_g.reshape(b_size, g_cnt * n_kv, t_len, d_head)
            cos, sin = (
                rope_cos_sin if rope_cos_sin is not None else grp0._get_rope_cos_sin(t_len, x.device)
            )
            q_flat, k_flat = rope_qk_interleaved(q_flat, k_flat, cos, sin)
            y_flat = _fused_sdpa_call(q_flat, k_flat, v_flat)
            y_g = y_flat.view(b_size, g_cnt, n_heads, t_len, d_head)
        else:
            n_sp = grp0.n_spin4_heads
            n_sp_kv = grp0.n_spin4_kv
            m_h = grp0.spin4_m_h
            rep = n_heads // n_kv
            h_rope = n_heads - n_sp
            kv_rope = n_kv - n_sp_kv

            if grp0.spin4_pos_mode == "hybrid_rope":
                cos, sin = (
                    rope_cos_sin
                    if rope_cos_sin is not None
                    else grp0._get_rope_cos_sin(t_len, x.device)
                )
                qf, kf = rope_qk_interleaved(
                    q_g.reshape(b_size, g_cnt * n_heads, t_len, d_head),
                    k_g.reshape(b_size, g_cnt * n_kv, t_len, d_head),
                    cos,
                    sin,
                )
                q_g = qf.view(b_size, g_cnt, n_heads, t_len, d_head)
                k_g = kf.view(b_size, g_cnt, n_kv, t_len, d_head)
            elif h_rope > 0:
                cos, sin = (
                    rope_cos_sin
                    if rope_cos_sin is not None
                    else grp0._get_rope_cos_sin(t_len, x.device)
                )
                qr, kr = rope_qk_interleaved(
                    q_g[:, :, :h_rope].reshape(b_size, g_cnt * h_rope, t_len, d_head),
                    k_g[:, :, :kv_rope].reshape(b_size, g_cnt * kv_rope, t_len, d_head),
                    cos,
                    sin,
                )
                q_g = torch.cat((qr.view(b_size, g_cnt, h_rope, t_len, d_head), q_g[:, :, h_rope:]), dim=2)
                k_g = torch.cat((kr.view(b_size, g_cnt, kv_rope, t_len, d_head), k_g[:, :, kv_rope:]), dim=2)

            # Single fused Spin(4) rotor projection across all G groups
            w_rot_list: list[torch.Tensor] = []
            for grp in self.head_groups:
                assert isinstance(grp, _RingGQAGroup)
                if self.n_rings == 1:
                    wr = grp.w_rot_rings[0].weight * grp.alpha_in[0].to(grp.w_rot_rings[0].weight.dtype)
                else:
                    wr = torch.cat(
                        [
                            r.weight * a.to(r.weight.dtype)
                            for r, a in zip(grp.w_rot_rings, grp.alpha_in, strict=True)
                        ],
                        dim=1,
                    )
                w_rot_list.append(wr)
            rot_raw = F.linear(x, torch.cat(w_rot_list, dim=0)).float()
            a_rots = torch.cat([grp.alpha_rot.float() for grp in self.head_groups], dim=0)
            b_all = (
                rot_raw.view(b_size, t_len, g_cnt, n_sp_kv, m_h, 2, 3)
                * a_rots.view(1, 1, g_cnt, 1, 1, 1, 1)
            ).permute(0, 2, 3, 1, 4, 5, 6)  # [B, G, n_sp_kv, T, m_h, 2, 3]

            if grp0.spin4_pos_mode == "hybrid_rope":
                q_dyn = _su2_exp(b_all).reshape(b_size, g_cnt, n_sp_kv, t_len, d_head)
                q_sdpa = spin4_rotate_heads(q_g, q_dyn, h_rope, conjugate=False)
                k_sdpa = spin4_rotate_heads(k_g, q_dyn, kv_rope, conjugate=False)
                v_sdpa = spin4_rotate_heads(v_g, q_dyn, kv_rope, conjugate=False)
                y_flat = _fused_sdpa_call(
                    q_sdpa.reshape(b_size, g_cnt * n_heads, t_len, d_head),
                    k_sdpa.reshape(b_size, g_cnt * n_kv, t_len, d_head),
                    v_sdpa.reshape(b_size, g_cnt * n_kv, t_len, d_head),
                )
                y_g = spin4_rotate_heads(
                    y_flat.view(b_size, g_cnt, n_heads, t_len, d_head),
                    q_dyn,
                    h_rope,
                    conjugate=True,
                )
            else:
                q_dyn_l = _su2_exp(b_all[..., 0, :])
                q_dyn_r = _su2_exp(b_all[..., 1, :])
                q_dyn_lq = q_dyn_l.repeat_interleave(rep, dim=2) if rep != 1 else q_dyn_l
                q_dyn_rq = q_dyn_r.repeat_interleave(rep, dim=2) if rep != 1 else q_dyn_r

                dt = q_g.dtype
                q_sp = q_g[:, :, h_rope:].float().view(b_size, g_cnt, n_sp, t_len, m_h, 2, 4)
                k_sp = k_g[:, :, kv_rope:].float().view(b_size, g_cnt, n_sp_kv, t_len, m_h, 2, 4)
                v_sp = v_g[:, :, kv_rope:].float().view(b_size, g_cnt, n_sp_kv, t_len, m_h, 2, 4)

                q_l = _quat_mul(q_dyn_lq, q_sp[..., 0, :])
                q_r = _quat_mul(q_dyn_rq, q_sp[..., 1, :])
                k_l = _quat_mul(q_dyn_l, k_sp[..., 0, :])
                k_r = _quat_mul(q_dyn_r, k_sp[..., 1, :])
                p_l, p_r = grp0._spin4_pos_quats(torch.arange(t_len, device=x.device, dtype=torch.long))
                p_l = p_l.view(1, 1, 1, t_len, m_h, 4)
                p_r = p_r.view(1, 1, 1, t_len, m_h, 4)
                q_l = _quat_mul(q_l, p_l)
                q_r = _quat_mul(q_r, p_r)
                k_l = _quat_mul(k_l, p_l)
                k_r = _quat_mul(k_r, p_r)
                v_l = _quat_mul(q_dyn_l, v_sp[..., 0, :])
                v_r = _quat_mul(q_dyn_r, v_sp[..., 1, :])

                q_sp_out = torch.stack((q_l, q_r), dim=-2).reshape(b_size, g_cnt, n_sp, t_len, d_head).to(dt)
                k_sp_out = torch.stack((k_l, k_r), dim=-2).reshape(b_size, g_cnt, n_sp_kv, t_len, d_head).to(dt)
                v_sp_out = torch.stack((v_l, v_r), dim=-2).reshape(b_size, g_cnt, n_sp_kv, t_len, d_head).to(dt)

                if h_rope == 0:
                    q_sdpa, k_sdpa, v_sdpa = q_sp_out, k_sp_out, v_sp_out
                else:
                    q_sdpa = torch.cat((q_g[:, :, :h_rope], q_sp_out), dim=2)
                    k_sdpa = torch.cat((k_g[:, :, :kv_rope], k_sp_out), dim=2)
                    v_sdpa = torch.cat((v_g[:, :, :kv_rope], v_sp_out), dim=2)

                y_flat = _fused_sdpa_call(
                    q_sdpa.reshape(b_size, g_cnt * n_heads, t_len, d_head),
                    k_sdpa.reshape(b_size, g_cnt * n_kv, t_len, d_head),
                    v_sdpa.reshape(b_size, g_cnt * n_kv, t_len, d_head),
                )
                y_g = y_flat.view(b_size, g_cnt, n_heads, t_len, d_head)
                y_sp = y_g[:, :, h_rope:].float().view(b_size, g_cnt, n_sp, t_len, m_h, 2, 4)
                y_ul = _quat_mul(_quat_conj(q_dyn_lq), y_sp[..., 0, :])
                y_ur = _quat_mul(_quat_conj(q_dyn_rq), y_sp[..., 1, :])
                y_sp_out = torch.stack((y_ul, y_ur), dim=-2).reshape(b_size, g_cnt, n_sp, t_len, d_head).to(dt)
                y_g = y_sp_out if h_rope == 0 else torch.cat((y_g[:, :, :h_rope], y_sp_out), dim=2)

        # 3b. Paired Differential Attention noise canceling across heads sharing a KV group
        if grp0.use_diff_attn:
            y_pair = y_g.view(b_size, g_cnt, n_heads // 2, 2, t_len, d_head)
            dl_stack = torch.stack([grp.diff_lambda.float() for grp in self.head_groups], dim=1)
            lam_d = (0.5 * torch.tanh(dl_stack)).to(y_g.dtype)  # [1, G, H//2, 2, 1, 1]
            y0_d = y_pair[:, :, :, 0] - lam_d[:, :, :, 0] * y_pair[:, :, :, 1]
            y1_d = y_pair[:, :, :, 1] - lam_d[:, :, :, 1] * y_pair[:, :, :, 0]
            y_g = torch.stack((y0_d, y1_d), dim=3).reshape(b_size, g_cnt, n_heads, t_len, d_head)

        # 4. Single fused Qwen3 attention gate projection across all G groups
        if grp0.attn_gate_mode != "none":
            w_gate_list: list[torch.Tensor] = []
            b_gate_list: list[torch.Tensor] = []
            for grp in self.head_groups:
                assert isinstance(grp, _RingGQAGroup)
                if self.n_rings == 1:
                    wg = grp.w_gate_rings[0].weight * grp.alpha_in[0].to(grp.w_gate_rings[0].weight.dtype)
                else:
                    wg = torch.cat(
                        [
                            r.weight * a.to(r.weight.dtype)
                            for r, a in zip(grp.w_gate_rings, grp.alpha_in, strict=True)
                        ],
                        dim=1,
                    )
                w_gate_list.append(wg)
                b_gate_list.append(grp.b_gate)
            z = F.linear(x, torch.cat(w_gate_list, dim=0)) + torch.cat(b_gate_list, dim=0).to(x.dtype)
            gate = (2.0 * torch.sigmoid(z.float())).to(y_g.dtype)
            if grp0.attn_gate_mode == "headwise":
                gate = gate.view(b_size, t_len, g_cnt, n_heads, 1).permute(0, 2, 3, 1, 4)
            else:
                gate = gate.view(b_size, t_len, g_cnt, n_heads, d_head).permute(0, 2, 3, 1, 4)
            y_g = y_g * gate

        # 5. Single fused W_o GEMM with group_alphas folded into y_sc
        y_bt = y_g.permute(0, 3, 1, 2, 4).reshape(b_size, t_len, g_cnt, d_attn)
        ga = torch.cat(list(self.group_alphas), dim=0).to(y_bt.dtype)
        y_sc = (y_bt * ga.view(1, 1, g_cnt, 1)).reshape(b_size, t_len, g_cnt * d_attn)
        w_o_all = torch.cat(
            [
                grp.wo_rings[0].weight
                if self.n_rings == 1
                else torch.cat([r.weight for r in grp.wo_rings], dim=0)
                for grp in self.head_groups
            ],
            dim=1,
        )
        out = linear_op(y_sc, w_o_all, use_fp8=self.use_fp8)
        if return_aux:
            return out, v_raws, k_raws, cur_qk
        return out, v_raws

    def forward(
        self,
        x: torch.Tensor,
        v0_list: list[torch.Tensor] | None = None,
        block_mask: Any = None,
        *,
        k0_list: list[torch.Tensor] | None = None,
        prev_qk: tuple[torch.Tensor, torch.Tensor] | None = None,
        c_plan: torch.Tensor | None = None,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        is_causal: bool = True,
        attn_mask: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> Any:
        if len(self.head_groups) == 1:
            v0 = None if (v0_list is None or len(v0_list) == 0) else v0_list[0]
            k0 = None if (k0_list is None or len(k0_list) == 0) else k0_list[0]
            if return_aux:
                out, v_raw, k_raw, cur_qk = self.head_groups[0](
                    x,
                    v0=v0,
                    block_mask=block_mask,
                    k0=k0,
                    prev_qk=prev_qk,
                    c_plan=c_plan,
                    rope_cos_sin=rope_cos_sin,
                    is_causal=is_causal,
                    attn_mask=attn_mask,
                    return_aux=True,
                )
                return out * self.group_alphas[0].to(out.dtype), [v_raw], [k_raw], cur_qk
            out, v_raw = self.head_groups[0](
                x,
                v0=v0,
                block_mask=block_mask,
                k0=k0,
                prev_qk=prev_qk,
                c_plan=c_plan,
                rope_cos_sin=rope_cos_sin,
                is_causal=is_causal,
                attn_mask=attn_mask,
            )
            return out * self.group_alphas[0].to(out.dtype), [v_raw]
        return self._forward_fused_groups(
            x,
            v0_list=v0_list,
            block_mask=block_mask,
            k0_list=k0_list,
            prev_qk=prev_qk,
            c_plan=c_plan,
            rope_cos_sin=rope_cos_sin,
            is_causal=is_causal,
            attn_mask=attn_mask,
            return_aux=return_aux,
        )


class RingSpinDeltaAttn(nn.Module):
    """OSAI Labs Bi-Covariant Gauge `Spin(4)`-DeltaNet sequence mixer (O(T) training, O(1) decode).

    Replaces read-only O(T^2) softmax attention with an error-correcting non-abelian fast-weight
    associative memory:
        S_t = exp(g_t) * (I - beta_t * k_t k_t^T) * L(C_t) * S_{t-1} * L(D_t)^T + beta_t * k_t v_t^T
        y_t = q_t^T S_t

    Supports:
      - `n_rotors = 4` (default): 4 independent SU(2) non-abelian rotors/head on BOTH keys and values.
      - `n_rotors = 0`: plain Gated DeltaNet ablation (isolates exact lift of Spin(4) gauge transport).
      - `delta_rank = 1` or `2`: Rank-1 Spin-DeltaNet or Rank-2 Spin-DeltaProduct (2 sequential
        Householder overwrites per token via the exact same chunkwise WY Blackwell Triton kernel).
      - Zero-shock `grow_rings_` and optional Cross-Loop Q/K refinement.
    """

    def __init__(
        self,
        n_rings: int,
        d_ring: int,
        n_heads: int,
        n_layers: int,
        *,
        n_head_groups: int = 1,
        canon_kernel: int = 4,
        delta_rank: int = 1,
        n_rotors: int = 4,
        use_cross_loop_attn: bool = False,
        ncm_plan_dim: int = 0,
    ) -> None:
        super().__init__()
        self.n_rings = int(n_rings)
        self.d_ring = int(d_ring)
        self.n_heads_per_group = int(n_heads)
        self._n_head_groups = int(n_head_groups)
        self.n_heads_total = int(n_heads) * int(n_head_groups)
        self.d_head = int(d_ring) // int(n_heads)
        self.d_inner = self.n_heads_total * self.d_head
        self.n_layers = int(n_layers)
        self.canon_kernel = int(canon_kernel)
        self.delta_rank = int(delta_rank)
        self.n_rotors = int(n_rotors)
        self.use_cross_loop_attn = bool(use_cross_loop_attn)
        self.ncm_plan_dim = int(ncm_plan_dim)
        if self.delta_rank not in (1, 2):
            raise ValueError(f"delta_rank must be 1 or 2, got {self.delta_rank}")
        if self.n_rotors > 0 and ((self.d_head // 4) % self.n_rotors != 0):
            raise ValueError(
                f"d_head//4 ({self.d_head // 4}) must be divisible by n_rotors={self.n_rotors}"
            )

        res_std = 0.02 / math.sqrt(2.0 * max(1, n_layers))
        qkv_out = self.d_inner * (1 + 2 * self.delta_rank)
        ab_out = self.n_heads_total * (1 + self.delta_rank)

        self.alpha_in = nn.ParameterList(
            [nn.Parameter(torch.ones(1) if c == 0 else torch.zeros(1)) for c in range(self.n_rings)]
        )
        self.w_qkv_rings = nn.ModuleList()
        self.w_gate_rings = nn.ModuleList()
        self.w_ab_rings = nn.ModuleList()
        self.w_rot_rings = nn.ModuleList()
        self.w_o_rings = nn.ModuleList()
        for _ in range(self.n_rings):
            w_qkv = nn.Linear(self.d_ring, qkv_out, bias=False)
            w_gate = nn.Linear(self.d_ring, self.d_inner, bias=False)
            w_ab = nn.Linear(self.d_ring, ab_out, bias=False)
            w_o = nn.Linear(self.d_inner, self.d_ring, bias=False)
            nn.init.normal_(w_qkv.weight, std=0.02)
            nn.init.normal_(w_gate.weight, std=0.02)
            nn.init.normal_(w_ab.weight, std=0.02)
            nn.init.normal_(w_o.weight, std=res_std)
            self.w_qkv_rings.append(w_qkv)
            self.w_gate_rings.append(w_gate)
            self.w_ab_rings.append(w_ab)
            self.w_o_rings.append(w_o)
            if self.n_rotors > 0:
                w_rot = nn.Linear(self.d_ring, self.n_heads_total * self.n_rotors * 6, bias=False)
                nn.init.normal_(w_rot.weight, std=0.02)
                self.w_rot_rings.append(w_rot)

        # Causal K=4 depthwise short-conv on packed Q/K/V (standard Gated DeltaNet local induction)
        self.qkv_conv = nn.Conv1d(
            qkv_out, qkv_out, self.canon_kernel, groups=qkv_out, bias=False
        )
        nn.init.normal_(self.qkv_conv.weight, std=0.02)
        with torch.no_grad():
            # Anchor tap t=0 (last kernel slot) at 1.0 so Step-0 Q/K/V preserve clean identity scale
            self.qkv_conv.weight[:, 0, -1] = 1.0

        # Multi-timescale decay initialization: alpha = exp(-softplus(dt_bias)*exp(A_log)) in [0.80, 0.995]
        a_init = torch.linspace(math.log(0.5), math.log(4.0), self.n_heads_total, dtype=torch.float32)
        self.A_log = nn.Parameter(a_init)
        target_rate = torch.logspace(
            math.log10(0.005), math.log10(0.22), self.n_heads_total, dtype=torch.float32
        ) / torch.exp(a_init)
        # Invert softplus(b) = target_rate -> b = log(exp(target_rate) - 1)
        dt_init = torch.log(torch.expm1(target_rate.clamp_min(1e-4)))
        self.dt_bias = nn.Parameter(dt_init)
        # Householder learning rate beta = 2 * sigmoid(beta_raw + beta_bias) in (0, 2); init ~0.75
        self.beta_bias = nn.Parameter(
            torch.full((self.n_heads_total * self.delta_rank,), -0.5, dtype=torch.float32)
        )

        if self.n_rotors > 0:
            self.alpha_rot_c = nn.Parameter(torch.full((1,), 0.25, dtype=torch.float32))
            self.alpha_rot_d = nn.Parameter(torch.full((1,), 0.25, dtype=torch.float32))

        self.o_norm = nn.RMSNorm(self.d_head, eps=1e-6)
        if self.use_cross_loop_attn:
            self.alpha_loop_q = nn.Parameter(torch.zeros((1,), dtype=torch.float32))
            self.alpha_loop_k = nn.Parameter(torch.zeros((1,), dtype=torch.float32))
        if self.ncm_plan_dim > 0:
            self.plan_q_norm = nn.RMSNorm(self.ncm_plan_dim, eps=1e-6)
            self.w_q_ncm = nn.Linear(self.ncm_plan_dim, self.d_inner, bias=False)
            nn.init.normal_(self.w_q_ncm.weight, std=0.02)
            self.alpha_q_ncm = nn.Parameter(torch.zeros((1,), dtype=torch.float32))

    @property
    def n_head_groups(self) -> int:
        return self._n_head_groups

    def attach_cross_loop_attn_(self, optimizer: torch.optim.Optimizer | None = None) -> int:
        if self.use_cross_loop_attn:
            return 0
        dev = self.w_qkv_rings[0].weight.device
        self.alpha_loop_q = nn.Parameter(torch.zeros((1,), device=dev, dtype=torch.float32))
        self.alpha_loop_k = nn.Parameter(torch.zeros((1,), device=dev, dtype=torch.float32))
        self.use_cross_loop_attn = True
        register_new_params_in_optimizer(
            optimizer, [(self.alpha_loop_q, "gate"), (self.alpha_loop_k, "gate")]
        )
        return 1

    def grow_rings_(self, delta_c: int, optimizer: torch.optim.Optimizer | None = None) -> None:
        dev = self.w_qkv_rings[0].weight.device
        dt = self.w_qkv_rings[0].weight.dtype
        res_std = 0.02 / math.sqrt(2.0 * max(1, self.n_layers))
        qkv_out = self.d_inner * (1 + 2 * self.delta_rank)
        ab_out = self.n_heads_total * (1 + self.delta_rank)
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(delta_c):
            a = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
            w_qkv = nn.Linear(self.d_ring, qkv_out, bias=False).to(device=dev, dtype=dt)
            w_gate = nn.Linear(self.d_ring, self.d_inner, bias=False).to(device=dev, dtype=dt)
            w_ab = nn.Linear(self.d_ring, ab_out, bias=False).to(device=dev, dtype=dt)
            w_o = nn.Linear(self.d_inner, self.d_ring, bias=False).to(device=dev, dtype=dt)
            nn.init.normal_(w_qkv.weight, std=0.02)
            nn.init.normal_(w_gate.weight, std=0.02)
            nn.init.normal_(w_ab.weight, std=0.02)
            nn.init.normal_(w_o.weight, std=res_std)
            self.alpha_in.append(a)
            self.w_qkv_rings.append(w_qkv)
            self.w_gate_rings.append(w_gate)
            self.w_ab_rings.append(w_ab)
            self.w_o_rings.append(w_o)
            added.extend(
                [
                    (a, "gate"),
                    (w_qkv.weight, "muon"),
                    (w_gate.weight, "muon"),
                    (w_ab.weight, "muon"),
                    (w_o.weight, "muon"),
                ]
            )
            if self.n_rotors > 0:
                w_rot = nn.Linear(
                    self.d_ring, self.n_heads_total * self.n_rotors * 6, bias=False
                ).to(device=dev, dtype=dt)
                nn.init.normal_(w_rot.weight, std=0.02)
                self.w_rot_rings.append(w_rot)
                added.append((w_rot.weight, "muon"))
        self.n_rings += delta_c
        register_new_params_in_optimizer(optimizer, added)

    def _ring_linear(self, x_sc: torch.Tensor, rings: nn.ModuleList) -> torch.Tensor:
        if self.n_rings == 1:
            return F.linear(x_sc, rings[0].weight)
        return F.linear(x_sc, torch.cat([r.weight for r in rings], dim=1))

    def forward(
        self,
        x: torch.Tensor,
        v0_list: list[torch.Tensor] | None = None,
        block_mask: Any = None,
        *,
        k0_list: list[torch.Tensor] | None = None,
        prev_qk: tuple[torch.Tensor, torch.Tensor] | None = None,
        c_plan: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> Any:
        del v0_list, block_mask, k0_list
        b_sz, t_len, _ = x.shape
        if self.n_rings == 1:
            x_sc = x * self.alpha_in[0].to(x.dtype)
        else:
            alphas = torch.cat(list(self.alpha_in), dim=0).to(x.dtype)
            x_sc = (
                x.view(b_sz, t_len, self.n_rings, self.d_ring)
                * alphas.view(1, 1, self.n_rings, 1)
            ).reshape(b_sz, t_len, -1)

        qkv_raw = self._ring_linear(x_sc, self.w_qkv_rings)
        # Causal depthwise K=4 conv + SiLU over packed Q/K/V
        qkv_t = F.pad(qkv_raw.transpose(1, 2), (self.canon_kernel - 1, 0))
        qkv_c = F.silu(
            F.conv1d(qkv_t, self.qkv_conv.weight.to(qkv_raw.dtype), groups=qkv_raw.shape[-1])
        ).transpose(1, 2)

        r_rank = self.delta_rank
        q_raw, k_raw, v_raw = qkv_c.split(
            (self.d_inner, self.d_inner * r_rank, self.d_inner * r_rank), dim=-1
        )
        q = q_raw.view(b_sz, t_len, self.n_heads_total, self.d_head).transpose(1, 2)  # [B, H, T, D]
        k = k_raw.view(b_sz, t_len, self.n_heads_total, r_rank, self.d_head).permute(0, 2, 1, 3, 4)
        v = v_raw.view(b_sz, t_len, self.n_heads_total, r_rank, self.d_head).permute(0, 2, 1, 3, 4)

        if self.use_cross_loop_attn and prev_qk is not None:
            pq, pk = prev_qk
            q = q + self.alpha_loop_q.to(q.dtype) * pq.to(q.dtype)
            k = k + self.alpha_loop_k.to(k.dtype) * pk.to(k.dtype)
        if self.ncm_plan_dim > 0 and c_plan is not None:
            q_ncm = self.w_q_ncm(self.plan_q_norm(c_plan).to(q.dtype))
            q = q + self.alpha_q_ncm.to(q.dtype) * q_ncm.view(
                b_sz, t_len, self.n_heads_total, self.d_head
            ).transpose(1, 2)
        cur_qk = (q, k)

        # L2-normalize Q & K so Householder (I - beta k k^T) has exact eigenvalues in (-1, 1)
        q_n = F.normalize(q.float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
        k_n = F.normalize(k.float(), p=2, dim=-1, eps=1e-6).to(x.dtype)

        # Log-decay g <= 0 and Householder learning rate beta in (0, 2)
        ab_raw = self._ring_linear(x_sc, self.w_ab_rings).float()
        a_raw, beta_raw = ab_raw.split((self.n_heads_total, self.n_heads_total * r_rank), dim=-1)
        g = (
            -F.softplus(a_raw + self.dt_bias.float()) * torch.exp(self.A_log.float().clamp(-4.0, 4.0))
        ).transpose(1, 2)  # [B, H, T]
        beta = (2.0 * torch.sigmoid(beta_raw + self.beta_bias.float())).view(
            b_sz, t_len, self.n_heads_total, r_rank
        ).permute(0, 2, 1, 3)  # [B, H, T, R]

        c_rot: torch.Tensor | None = None
        d_rot: torch.Tensor | None = None
        if self.n_rotors > 0:
            rot_raw = self._ring_linear(x_sc, self.w_rot_rings).float().view(
                b_sz, t_len, self.n_heads_total, self.n_rotors, 2, 3
            ).permute(0, 2, 1, 3, 4, 5)
            c_rot = _su2_exp(rot_raw[..., 0, :] * self.alpha_rot_c.float())
            d_rot = _su2_exp(rot_raw[..., 1, :] * self.alpha_rot_d.float())

        if r_rank == 1:
            y_h = spin_delta_rule(
                q_n,
                k_n.squeeze(3),
                v.squeeze(3),
                g,
                beta.squeeze(3),
                d_rot=d_rot,
                c_rot=c_rot,
            )
        else:
            # Exact Rank-2 Spin(4)-DeltaProduct: interleave 2 Householder writes per token into 2*T!
            q_2 = q_n.unsqueeze(3).expand(-1, -1, -1, r_rank, -1).reshape(
                b_sz, self.n_heads_total, t_len * r_rank, self.d_head
            )
            k_2 = k_n.reshape(b_sz, self.n_heads_total, t_len * r_rank, self.d_head)
            v_2 = v.reshape(b_sz, self.n_heads_total, t_len * r_rank, self.d_head)
            g_2 = torch.stack((g, torch.zeros_like(g)), dim=3).reshape(
                b_sz, self.n_heads_total, t_len * r_rank
            )
            b_2 = beta.reshape(b_sz, self.n_heads_total, t_len * r_rank)
            c_2: torch.Tensor | None = None
            d_2: torch.Tensor | None = None
            if c_rot is not None and d_rot is not None:
                id_q = torch.zeros_like(c_rot)
                id_q[..., 0] = 1.0
                c_2 = torch.stack((c_rot, id_q), dim=3).reshape(
                    b_sz, self.n_heads_total, t_len * r_rank, self.n_rotors, 4
                )
                d_2 = torch.stack((d_rot, id_q), dim=3).reshape(
                    b_sz, self.n_heads_total, t_len * r_rank, self.n_rotors, 4
                )
            y_2 = spin_delta_rule(q_2, k_2, v_2, g_2, b_2, d_rot=d_2, c_rot=c_2)
            # Read out state after BOTH Householder writes (sub-step 2t + 1)
            y_h = y_2[:, :, r_rank - 1 :: r_rank, :]

        # Per-head RMSNorm + SiLU output gate + ring-factored W_o projection
        y_n = self.o_norm(y_h).transpose(1, 2).reshape(b_sz, t_len, self.d_inner)
        gate = F.silu(self._ring_linear(x_sc, self.w_gate_rings))
        y_g = (y_n * gate).to(x.dtype)
        if self.n_rings == 1:
            out = F.linear(y_g, self.w_o_rings[0].weight)
        else:
            out = F.linear(y_g, torch.cat([r.weight for r in self.w_o_rings], dim=0))
        if return_aux:
            return out, [], [], cur_qk
        return out, []


class _ConvNeXtGroup(nn.Module):
    """Zero-shock channel group appended to `RingConvNeXt1D` during `grow_heads_()`."""

    def __init__(
        self,
        n_rings: int,
        d_ring: int,
        d_mix: int,
        n_layers: int,
        *,
        kernel_size: int = 7,
        med_dilation: int = 4,
        max_passes: int = 4,
        use_fp8: bool = False,
    ) -> None:
        super().__init__()
        self.n_rings = int(n_rings)
        self.d_ring = int(d_ring)
        self.d_mix = int(d_mix)
        self.d_fine = self.d_mix // 2
        self.d_med = self.d_mix - self.d_fine
        self.n_layers = int(n_layers)
        self.kernel_size = int(kernel_size)
        self.med_dilation = int(med_dilation)
        self.max_passes = max(1, int(max_passes))
        self.use_fp8 = bool(use_fp8)

        res_std = 0.02 / math.sqrt(2.0 * max(1, self.n_layers))
        # Outer group gate zero-init -> exact 0.000e+00 Step-0 drift; active alpha_in=1 -> Step-1 slope
        self.group_alpha = nn.Parameter(torch.zeros((1,), dtype=torch.float32))
        self.alpha_in = nn.ParameterList(
            [nn.Parameter(torch.ones((1,), dtype=torch.float32)) for _ in range(self.n_rings)]
        )
        self.w_in_rings = nn.ModuleList()
        self.w_o_rings = nn.ModuleList()
        for _ in range(self.n_rings):
            w_in = nn.Linear(self.d_ring, 2 * self.d_mix, bias=False)
            w_o = nn.Linear(self.d_mix, self.d_ring, bias=False)
            nn.init.normal_(w_in.weight, std=0.02)
            nn.init.normal_(w_o.weight, std=res_std)
            self.w_in_rings.append(w_in)
            self.w_o_rings.append(w_o)

        w_f0 = torch.empty((self.d_fine, 1, self.kernel_size), dtype=torch.float32)
        w_m0 = torch.empty((self.d_med, 1, self.kernel_size), dtype=torch.float32)
        nn.init.normal_(w_f0, std=0.02)
        nn.init.normal_(w_m0, std=0.02)
        w_f0[:, 0, -1] = 1.0
        w_m0[:, 0, -1] = 1.0
        self.dw_fine_weights = nn.ParameterList(
            [nn.Parameter(w_f0.clone()) for _ in range(self.max_passes)]
        )
        self.dw_med_weights = nn.ParameterList(
            [nn.Parameter(w_m0.clone()) for _ in range(self.max_passes)]
        )
        self.alpha_loop_conv = nn.Parameter(torch.zeros((1,), dtype=torch.float32))
        self.o_norm = nn.RMSNorm(self.d_mix, eps=1e-6)

    def grow_rings_(
        self, delta_c: int, optimizer: torch.optim.Optimizer | None = None
    ) -> list[tuple[nn.Parameter, str]]:
        dev = self.w_in_rings[0].weight.device
        dt = self.w_in_rings[0].weight.dtype
        res_std = 0.02 / math.sqrt(2.0 * max(1, self.n_layers))
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(int(delta_c)):
            a = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
            w_in = nn.Linear(self.d_ring, 2 * self.d_mix, bias=False).to(device=dev, dtype=dt)
            w_o = nn.Linear(self.d_mix, self.d_ring, bias=False).to(device=dev, dtype=dt)
            nn.init.normal_(w_in.weight, std=0.02)
            nn.init.normal_(w_o.weight, std=res_std)
            self.alpha_in.append(a)
            self.w_in_rings.append(w_in)
            self.w_o_rings.append(w_o)
            added.extend([(a, "gate"), (w_in.weight, "muon"), (w_o.weight, "muon")])
        self.n_rings += int(delta_c)
        register_new_params_in_optimizer(optimizer, added)
        return added

    def grow_loop_passes_(
        self, delta_loops: int, optimizer: torch.optim.Optimizer | None = None
    ) -> list[tuple[nn.Parameter, str]]:
        dl = int(delta_loops)
        if dl <= 0:
            return []
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(dl):
            wf = nn.Parameter(self.dw_fine_weights[-1].data.clone())
            wm = nn.Parameter(self.dw_med_weights[-1].data.clone())
            self.dw_fine_weights.append(wf)
            self.dw_med_weights.append(wm)
            added.extend([(wf, "adamw"), (wm, "adamw")])
        self.max_passes = len(self.dw_fine_weights)
        register_new_params_in_optimizer(optimizer, added)
        return added

    def forward(
        self,
        x: torch.Tensor,
        *,
        prev_h: torch.Tensor | None = None,
        loop_pass_idx: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.n_rings == 1:
            w_in = self.w_in_rings[0].weight * self.alpha_in[0].to(self.w_in_rings[0].weight.dtype)
        else:
            w_in = torch.cat(
                [
                    r.weight * a.to(r.weight.dtype)
                    for r, a in zip(self.w_in_rings, self.alpha_in, strict=True)
                ],
                dim=1,
            )
        uv = linear_op(x, w_in, use_fp8=self.use_fp8)
        r_idx = min(max(0, int(loop_pass_idx)), len(self.dw_fine_weights) - 1)
        y, h_conv = convnext1d_gated_norm(
            uv,
            self.dw_fine_weights[r_idx],
            self.dw_med_weights[r_idx],
            self.o_norm.weight,
            prev_h=prev_h,
            alpha_loop=self.alpha_loop_conv,
            med_dilation=self.med_dilation,
            eps=1e-6,
        )
        y = y.to(x.dtype)
        if self.n_rings == 1:
            w_o = self.w_o_rings[0].weight
        else:
            w_o = torch.cat([r.weight for r in self.w_o_rings], dim=0)
        out = linear_op(y, w_o, use_fp8=self.use_fp8)
        return out * self.group_alpha.to(out.dtype), h_conv


class RingConvNeXt1D(nn.Module):
    """Ring-isolated Dual-Scale Strictly Causal Pass-Specific ConvNeXt-1D ("Fuzzy Skim", EXP-0013).

    Implements the five arXiv:2612.37755 findings folded into `LOOPED_CONVNEXT_OCA_SPEC.md`:
      1. Ring-factored `W_in: d_model -> 2 * d_mix` with per-ring `alpha_in` (exact `0.000e+00`
         Step-0 `grow_width_` parity) and Blackwell Rowwise FP8 support.
      2. Dual-scale strictly causal pass-specific depthwise conv banks:
         - Fine local branch (`K=7, dilation=1`, left-pad `6`)
         - Medium horizon branch (`K=7, dilation=4`, left-pad `24`)
         indexed by `min(loop_pass_idx, len(dw_fine_weights) - 1)` (`0.00%` extra FLOPs, `<0.08%`
         extra params, stationary for test-time loop extrapolation `R > max_loop_adapters`).
      3. Per-block cross-pass state carry (`h_conv + tanh(alpha_loop_conv) * prev_h_conv`,
         Sec. 4.3, bounded & zero-initialized for `0.000e+00` Step-0 parity).
      4. Instantaneous channel-competitive RMSNorm (`o_norm`) + SiLU gating (`100%` parallel,
         `0` prefix scan, `0` future leakage).
      5. Ring-factored output projection `W_o: d_mix -> d_model` (FP8-capable), plus exact
         zero-shock channel-group expansion via `grow_heads_()` (`extra_groups`).
    """

    def __init__(
        self,
        n_rings: int,
        d_ring: int,
        n_heads: int,
        n_layers: int,
        *,
        n_head_groups: int = 1,
        conv_expand: float = 1.0,
        kernel_size: int = 7,
        med_dilation: int = 4,
        max_passes: int = 4,
        use_fp8: bool = False,
        base_d_mix_override: int | None = None,
    ) -> None:
        super().__init__()
        self.n_rings = int(n_rings)
        self.d_ring = int(d_ring)
        self.n_heads_per_group = int(n_heads)
        self._n_head_groups = int(n_head_groups)
        self.d_head = int(d_ring) // int(n_heads)
        self.d_base = int(n_heads) * int(n_head_groups) * self.d_head
        self.conv_expand = float(conv_expand)
        self.d_group_unit = max(
            16, round((self.conv_expand * float(self.n_heads_per_group * self.d_head)) / 16.0) * 16
        )
        self.d_mix = (
            int(base_d_mix_override)
            if base_d_mix_override is not None
            else max(16, round((self.conv_expand * float(self.d_base)) / 16.0) * 16)
        )
        self.d_fine = self.d_mix // 2
        self.d_med = self.d_mix - self.d_fine
        self.n_layers = int(n_layers)
        self.kernel_size = int(kernel_size)
        self.med_dilation = int(med_dilation)
        self.pad_fine = self.kernel_size - 1
        self.pad_med = (self.kernel_size - 1) * self.med_dilation
        self.max_passes = max(1, int(max_passes))
        self.use_fp8 = bool(use_fp8)

        res_std = 0.02 / math.sqrt(2.0 * max(1, self.n_layers))
        self.alpha_in = nn.ParameterList(
            [nn.Parameter(torch.ones(1) if c == 0 else torch.zeros(1)) for c in range(self.n_rings)]
        )
        self.w_in_rings = nn.ModuleList()
        self.w_o_rings = nn.ModuleList()
        for _ in range(self.n_rings):
            w_in = nn.Linear(self.d_ring, 2 * self.d_mix, bias=False)
            w_o = nn.Linear(self.d_mix, self.d_ring, bias=False)
            nn.init.normal_(w_in.weight, std=0.02)
            nn.init.normal_(w_o.weight, std=res_std)
            self.w_in_rings.append(w_in)
            self.w_o_rings.append(w_o)

        # Pass-specific depthwise spatial filter banks (Sec. 6: <0.08% params, 0% extra FLOPs).
        # Anchor tap t=0 (last kernel slot) at 1.0 and clone identically across passes at Step 0.
        w_f0 = torch.empty((self.d_fine, 1, self.kernel_size), dtype=torch.float32)
        w_m0 = torch.empty((self.d_med, 1, self.kernel_size), dtype=torch.float32)
        nn.init.normal_(w_f0, std=0.02)
        nn.init.normal_(w_m0, std=0.02)
        w_f0[:, 0, -1] = 1.0
        w_m0[:, 0, -1] = 1.0
        self.dw_fine_weights = nn.ParameterList(
            [nn.Parameter(w_f0.clone()) for _ in range(self.max_passes)]
        )
        self.dw_med_weights = nn.ParameterList(
            [nn.Parameter(w_m0.clone()) for _ in range(self.max_passes)]
        )

        # Per-block cross-pass state carry gate (Sec. 4.3, bounded via tanh, zero-init)
        self.alpha_loop_conv = nn.Parameter(torch.zeros((1,), dtype=torch.float32))
        self.o_norm = nn.RMSNorm(self.d_mix, eps=1e-6)
        self.extra_groups = nn.ModuleList()

    @property
    def n_head_groups(self) -> int:
        return self._n_head_groups

    def attach_cross_loop_attn_(self, optimizer: torch.optim.Optimizer | None = None) -> int:
        del optimizer
        return 0

    def grow_rings_(self, delta_c: int, optimizer: torch.optim.Optimizer | None = None) -> None:
        dev = self.w_in_rings[0].weight.device
        dt = self.w_in_rings[0].weight.dtype
        res_std = 0.02 / math.sqrt(2.0 * max(1, self.n_layers))
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(int(delta_c)):
            a = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
            w_in = nn.Linear(self.d_ring, 2 * self.d_mix, bias=False).to(device=dev, dtype=dt)
            w_o = nn.Linear(self.d_mix, self.d_ring, bias=False).to(device=dev, dtype=dt)
            nn.init.normal_(w_in.weight, std=0.02)
            nn.init.normal_(w_o.weight, std=res_std)
            self.alpha_in.append(a)
            self.w_in_rings.append(w_in)
            self.w_o_rings.append(w_o)
            added.extend([(a, "gate"), (w_in.weight, "muon"), (w_o.weight, "muon")])
        self.n_rings += int(delta_c)
        register_new_params_in_optimizer(optimizer, added)
        for eg in self.extra_groups:
            assert isinstance(eg, _ConvNeXtGroup)
            eg.grow_rings_(delta_c, optimizer=optimizer)

    def grow_heads_(
        self,
        delta_groups: int = 1,
        optimizer: torch.optim.Optimizer | None = None,
        *,
        group_d_mix: int | None = None,
    ) -> None:
        """Zero-shock append `delta_groups` channel groups (`0.000e+00` Step-0 drift)."""
        dg = int(delta_groups)
        if dg <= 0:
            return
        dev = self.w_in_rings[0].weight.device
        dt = self.w_in_rings[0].weight.dtype
        d_new = int(self.d_group_unit if group_d_mix is None else group_d_mix)
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(dg):
            eg = _ConvNeXtGroup(
                self.n_rings,
                self.d_ring,
                d_new,
                self.n_layers,
                kernel_size=self.kernel_size,
                med_dilation=self.med_dilation,
                max_passes=len(self.dw_fine_weights),
                use_fp8=self.use_fp8,
            ).to(device=dev, dtype=dt)
            eg.group_alpha.data = eg.group_alpha.data.float()
            eg.alpha_loop_conv.data = eg.alpha_loop_conv.data.float()
            for a in eg.alpha_in:
                a.data = a.data.float()
            for wf in eg.dw_fine_weights:
                wf.data = wf.data.float()
            for wm in eg.dw_med_weights:
                wm.data = wm.data.float()
            self.extra_groups.append(eg)
            added.append((eg.group_alpha, "gate"))
            for a in eg.alpha_in:
                added.append((a, "gate"))
            for r in eg.w_in_rings:
                added.append((r.weight, "muon"))
            for r in eg.w_o_rings:
                added.append((r.weight, "muon"))
            for wf in eg.dw_fine_weights:
                added.append((wf, "adamw"))
            for wm in eg.dw_med_weights:
                added.append((wm, "adamw"))
            added.append((eg.alpha_loop_conv, "gate"))
            added.append((eg.o_norm.weight, "nodecay"))
        self._n_head_groups += dg
        register_new_params_in_optimizer(optimizer, added)

    def grow_loop_passes_(
        self, delta_loops: int, optimizer: torch.optim.Optimizer | None = None
    ) -> list[tuple[nn.Parameter, str]]:
        """Append cloned pass-specific spatial filter banks with exact `0.000e+00` Step-0 drift."""
        dl = int(delta_loops)
        if dl <= 0:
            return []
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(dl):
            wf = nn.Parameter(self.dw_fine_weights[-1].data.clone())
            wm = nn.Parameter(self.dw_med_weights[-1].data.clone())
            self.dw_fine_weights.append(wf)
            self.dw_med_weights.append(wm)
            added.extend([(wf, "adamw"), (wm, "adamw")])
        self.max_passes = len(self.dw_fine_weights)
        register_new_params_in_optimizer(optimizer, added)
        for eg in self.extra_groups:
            assert isinstance(eg, _ConvNeXtGroup)
            added.extend(eg.grow_loop_passes_(dl, optimizer=optimizer))
        return added

    def forward(
        self,
        x: torch.Tensor,
        v0_list: list[torch.Tensor] | None = None,
        block_mask: Any = None,
        *,
        k0_list: list[torch.Tensor] | None = None,
        prev_qk: tuple[torch.Tensor, torch.Tensor] | None = None,
        c_plan: torch.Tensor | None = None,
        loop_pass_idx: int = 0,
        return_aux: bool = False,
    ) -> Any:
        del v0_list, block_mask, k0_list, c_plan
        # 1. Single fused FP8/BF16 ring-factored W_in GEMM with alpha_in folded into weights
        if self.n_rings == 1:
            w_in = self.w_in_rings[0].weight * self.alpha_in[0].to(self.w_in_rings[0].weight.dtype)
        else:
            w_in = torch.cat(
                [
                    r.weight * a.to(r.weight.dtype)
                    for r, a in zip(self.w_in_rings, self.alpha_in, strict=True)
                ],
                dim=1,
            )
        uv = linear_op(x, w_in, use_fp8=self.use_fp8)

        # 2-4. Fused Blackwell Triton (or exact PyTorch ref) dual-scale strictly causal pass-specific
        # depthwise conv (K=7 d=1 fine + K=7 d=4 med) + cross-pass carry + RMSNorm + SiLU gate
        r_idx = min(max(0, int(loop_pass_idx)), len(self.dw_fine_weights) - 1)
        prev_h_all = prev_qk[0] if prev_qk is not None else None
        prev_h0 = (
            prev_h_all[..., : self.d_mix]
            if (prev_h_all is not None and len(self.extra_groups) > 0)
            else prev_h_all
        )
        y, h_conv = convnext1d_gated_norm(
            uv,
            self.dw_fine_weights[r_idx],
            self.dw_med_weights[r_idx],
            self.o_norm.weight,
            prev_h=prev_h0,
            alpha_loop=self.alpha_loop_conv,
            med_dilation=self.med_dilation,
            eps=1e-6,
        )
        y = y.to(x.dtype)

        # 5. Single fused FP8/BF16 ring-factored W_o projection
        if self.n_rings == 1:
            w_o = self.w_o_rings[0].weight
        else:
            w_o = torch.cat([r.weight for r in self.w_o_rings], dim=0)
        out = linear_op(y, w_o, use_fp8=self.use_fp8)

        if len(self.extra_groups) > 0:
            h_list = [h_conv]
            off = self.d_mix
            for eg in self.extra_groups:
                assert isinstance(eg, _ConvNeXtGroup)
                p_eg = (
                    prev_h_all[..., off : off + eg.d_mix]
                    if prev_h_all is not None
                    else None
                )
                off += eg.d_mix
                eg_out, eg_h = eg(x, prev_h=p_eg, loop_pass_idx=loop_pass_idx)
                out = out + eg_out
                h_list.append(eg_h)
            h_all = torch.cat(h_list, dim=-1)
            cur_state = (h_all, h_all)
        else:
            cur_state = (h_conv, h_conv)
        if return_aux:
            return out, [], [], cur_state
        return out, []


class RingNCMAttn(nn.Module):
    """OSAI Labs Next-Concept Modeling Attention (`NCM-Attention`).

    Turns Next-Concept Modeling (dynamic semantic chunking + concept-space reasoning + explicit
    next-concept prediction) into a strictly causal, end-to-end differentiable attention operator:
      1. Causal surprise boundary detector `p_t = sigmoid(w x_t + tau * (1 - cos(u_t, u_{t-1})))`
         with target compression `R_c` (default 4:1).
      2. O(log T) strictly causal online concept folding `c_t = (1 - p_t) c_{t-1} + p_t phi(x_t)`.
      3. Strictly causal `C_bos`-shifted windowed concept extraction (`M = ceil(T / R_c)` concepts,
         zero future leakage: concept `w` depends strictly on tokens `< R_c * w`).
      4. Concept-space self-attention (`M x M` = 16x fewer pairs, optionally with Gaussian-Lens!)
         followed by an explicit Next-Concept Predictor `C_hat[w] = Pred(C_tilde[w])` trained via
         both token CE and self-supervised latent prediction loss `SmoothL1(norm(C_hat), sg(norm(C_win)))`.
      5. Top-down Next-Concept Plan broadcast + `T x M` past-concept cross-attention + bottom-up
         local sliding-window causal precision (`W = 32` tokens).
    """

    def __init__(
        self,
        n_rings: int,
        d_ring: int,
        n_heads: int,
        n_layers: int,
        *,
        max_seq_len: int = 512,
        n_head_groups: int = 1,
        canon_kernel: int = 4,
        chunk_size: int = 4,
        local_window: int = 32,
        use_gaussian_lens: bool = False,
        use_cross_loop_attn: bool = False,
        use_plan_steer: bool = False,
        n_hypotheses: int = 1,
        use_sharp_loss: bool = False,
    ) -> None:
        super().__init__()
        self.n_rings = int(n_rings)
        self.d_ring = int(d_ring)
        self.n_heads_per_group = int(n_heads)
        self._n_head_groups = int(n_head_groups)
        self.n_heads_total = int(n_heads) * int(n_head_groups)
        self.d_head = int(d_ring) // int(n_heads)
        self.d_inner = self.n_heads_total * self.d_head
        self.n_layers = int(n_layers)
        self.max_seq_len = int(max_seq_len)
        self.canon_kernel = int(canon_kernel)
        self.chunk_size = max(2, int(chunk_size))
        self.local_window = max(4, int(local_window))
        self.use_gaussian_lens = bool(use_gaussian_lens)
        self.use_cross_loop_attn = bool(use_cross_loop_attn)
        self.use_plan_steer = bool(use_plan_steer)
        self.n_hypotheses = max(1, int(n_hypotheses))
        self.use_sharp_loss = bool(use_sharp_loss)
        self.d_bnd = 64

        res_std = 0.02 / math.sqrt(2.0 * max(1, n_layers))
        self.alpha_in = nn.ParameterList(
            [nn.Parameter(torch.ones(1) if c == 0 else torch.zeros(1)) for c in range(self.n_rings)]
        )

        # Ring-isolated token input projections
        self.w_bnd_rings = nn.ModuleList()
        self.w_fold_rings = nn.ModuleList()
        self.w_loc_qkv_rings = nn.ModuleList()
        self.w_plan_gate_rings = nn.ModuleList()
        self.w_out_gate_rings = nn.ModuleList()
        self.w_o_rings = nn.ModuleList()
        for _ in range(self.n_rings):
            wb = nn.Linear(self.d_ring, self.d_bnd + 2, bias=False)
            wf = nn.Linear(self.d_ring, self.d_inner, bias=False)
            wq = nn.Linear(self.d_ring, 3 * self.d_inner, bias=False)
            wp = nn.Linear(self.d_ring, self.d_inner, bias=False)
            wg = nn.Linear(self.d_ring, self.n_heads_total, bias=False)
            wo = nn.Linear(self.d_inner, self.d_ring, bias=False)
            nn.init.normal_(wb.weight, std=0.02)
            nn.init.normal_(wf.weight, std=0.02)
            nn.init.normal_(wq.weight, std=0.02)
            nn.init.normal_(wp.weight, std=0.02)
            nn.init.zeros_(wg.weight)
            nn.init.normal_(wo.weight, std=res_std)
            self.w_bnd_rings.append(wb)
            self.w_fold_rings.append(wf)
            self.w_loc_qkv_rings.append(wq)
            self.w_plan_gate_rings.append(wp)
            self.w_out_gate_rings.append(wg)
            self.w_o_rings.append(wo)

        self.b_out_gate = nn.Parameter(torch.zeros((self.n_heads_total,), dtype=torch.float32))
        self.tau_surp = nn.Parameter(torch.full((1,), 2.0, dtype=torch.float32))
        # Init bias so sigmoid(b_bnd_bias) ~ 1 / chunk_size (e.g. 0.25 -> -1.1)
        p_init = 1.0 / float(self.chunk_size)
        self.b_bnd_bias = nn.Parameter(
            torch.full((1,), math.log(p_init / max(1e-4, 1.0 - p_init)), dtype=torch.float32)
        )

        # Local Canon-B phrase short-conv on local Q/K/V
        self.loc_canon_dwconv = nn.Conv1d(
            3 * self.d_inner, 3 * self.d_inner, self.canon_kernel, groups=3 * self.d_inner, bias=False
        )
        nn.init.normal_(self.loc_canon_dwconv.weight, std=0.02)
        self.loc_canon_alpha = nn.Parameter(torch.zeros((1,), dtype=torch.float32))

        # Concept-space components (operate on M = ceil(T / chunk_size) concepts!)
        self.c_bos = nn.Parameter(torch.randn(1, 1, self.d_inner) * 0.02)
        self.c_norm = nn.RMSNorm(self.d_inner, eps=1e-6)
        self.w_c_qkv = nn.Linear(self.d_inner, 3 * self.d_inner, bias=False)
        self.w_c_o = nn.Linear(self.d_inner, self.d_inner, bias=False)
        nn.init.normal_(self.w_c_qkv.weight, std=0.02)
        nn.init.normal_(self.w_c_o.weight, std=res_std)

        # Optional Gaussian-Lens right inside Concept-Space Self-Attention!
        if self.use_gaussian_lens:
            self.w_c_lens = nn.Linear(self.d_inner, self.n_heads_total * 3, bias=False)
            nn.init.normal_(self.w_c_lens.weight, std=0.02)
            self.alpha_c_lens_rbf = nn.Parameter(torch.zeros((self.n_heads_total,), dtype=torch.float32))
            self.alpha_c_lens_time = nn.Parameter(
                torch.full((self.n_heads_total,), 0.25, dtype=torch.float32)
            )

        # Explicit Next-Concept Predictor (single or K-hypothesis Mixture-of-Concepts!)
        d_pred_hid = max(64, self.d_inner // 2)
        self.c_pred_norm = nn.RMSNorm(self.d_inner, eps=1e-6)
        self.w_pred_uv = nn.Linear(self.d_inner, 2 * d_pred_hid, bias=False)
        self.w_pred_o = nn.Linear(d_pred_hid, self.n_hypotheses * self.d_inner, bias=False)
        nn.init.normal_(self.w_pred_uv.weight, std=0.02)
        nn.init.normal_(self.w_pred_o.weight, std=res_std)
        if self.n_hypotheses > 1:
            self.w_pred_pi = nn.Linear(d_pred_hid, self.n_hypotheses, bias=False)
            nn.init.zeros_(self.w_pred_pi.weight)
            self.w_hyp_sel_rings = nn.ModuleList()
            for _ in range(self.n_rings):
                ws = nn.Linear(self.d_ring, self.d_inner, bias=False)
                nn.init.normal_(ws.weight, std=0.02)
                self.w_hyp_sel_rings.append(ws)

        # Optional Sharp Multi-Horizon (+2 concept) Predictor + 17-knot SIGReg isotropic concept reg
        if self.use_sharp_loss:
            self.c_h2_norm = nn.RMSNorm(self.d_inner, eps=1e-6)
            self.w_h2_uv = nn.Linear(self.d_inner, 2 * d_pred_hid, bias=False)
            self.w_h2_o = nn.Linear(d_pred_hid, self.d_inner, bias=False)
            nn.init.normal_(self.w_h2_uv.weight, std=0.02)
            nn.init.normal_(self.w_h2_o.weight, std=res_std)
            self.alpha_h2_plan = nn.Parameter(torch.zeros((1,), dtype=torch.float32))
            t_sig = torch.linspace(0.0, 3.0, 17, dtype=torch.float32)
            dt_sig = 3.0 / 16.0
            w_sig = torch.full((17,), 2.0 * dt_sig, dtype=torch.float32)
            w_sig[0] = dt_sig
            w_sig[-1] = dt_sig
            phi_sig = torch.exp(-t_sig.square() / 2.0)
            self.register_buffer("_sig_t", t_sig, persistent=False)
            self.register_buffer("_sig_phi", phi_sig, persistent=False)
            self.register_buffer("_sig_w", w_sig * phi_sig, persistent=False)

        # Optional Persistent Loop-Refined Next-Concept Plan & NCM-Steered Attention Queries
        if self.use_plan_steer:
            self.alpha_plan_carry = nn.Parameter(torch.full((1,), 0.5, dtype=torch.float32))
            self.plan_q_norm = nn.RMSNorm(self.d_inner, eps=1e-6)
            self.w_q_ncm = nn.Linear(self.d_inner, self.d_inner, bias=False)
            nn.init.normal_(self.w_q_ncm.weight, std=0.02)
            self.alpha_q_ncm = nn.Parameter(torch.zeros((1,), dtype=torch.float32))

        # Cross-attention K/V projection from contextualized concepts C_tilde
        self.c_kv_norm = nn.RMSNorm(self.d_inner, eps=1e-6)
        self.w_cross_kv = nn.Linear(self.d_inner, 2 * self.d_inner, bias=False)
        nn.init.normal_(self.w_cross_kv.weight, std=0.02)

        # Pathway blend gates (all 3 active from Step 1!)
        self.alpha_cross = nn.Parameter(torch.full((1,), 0.5, dtype=torch.float32))
        self.alpha_plan = nn.Parameter(torch.full((1,), 0.5, dtype=torch.float32))

        if self.use_cross_loop_attn:
            self.alpha_loop_q = nn.Parameter(torch.zeros((1,), dtype=torch.float32))
            self.alpha_loop_k = nn.Parameter(torch.zeros((1,), dtype=torch.float32))

        # RoPE buffers (shared for token local & concept positions)
        inv_f = 1.0 / (10000.0 ** (torch.arange(0, self.d_head, 2, dtype=torch.float32) / self.d_head))
        self.register_buffer("rope_inv_f", inv_f, persistent=False)
        t_init = torch.arange(max(1, self.max_seq_len), dtype=torch.float32)
        ang_init = torch.outer(t_init, inv_f)
        self.register_buffer("_rope_cos", torch.cos(ang_init).contiguous(), persistent=False)
        self.register_buffer("_rope_sin", torch.sin(ang_init).contiguous(), persistent=False)

    @property
    def n_head_groups(self) -> int:
        return self._n_head_groups

    def _get_rope_cos_sin(self, t_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if t_len <= self._rope_cos.shape[0] and self._rope_cos.device == device:
            return self._rope_cos[:t_len], self._rope_sin[:t_len]
        alloc_len = max(t_len, self.max_seq_len)
        t = torch.arange(alloc_len, device=device, dtype=torch.float32)
        ang = torch.outer(t, self.rope_inv_f.to(device))
        cos = torch.cos(ang).contiguous()
        sin = torch.sin(ang).contiguous()
        if not torch.compiler.is_compiling():
            self._rope_cos = cos
            self._rope_sin = sin
        return cos[:t_len], sin[:t_len]

    def attach_cross_loop_attn_(self, optimizer: torch.optim.Optimizer | None = None) -> int:
        if self.use_cross_loop_attn:
            return 0
        dev = self.w_fold_rings[0].weight.device
        self.alpha_loop_q = nn.Parameter(torch.zeros((1,), device=dev, dtype=torch.float32))
        self.alpha_loop_k = nn.Parameter(torch.zeros((1,), device=dev, dtype=torch.float32))
        self.use_cross_loop_attn = True
        register_new_params_in_optimizer(
            optimizer, [(self.alpha_loop_q, "gate"), (self.alpha_loop_k, "gate")]
        )
        return 1

    def grow_rings_(self, delta_c: int, optimizer: torch.optim.Optimizer | None = None) -> None:
        dev = self.w_fold_rings[0].weight.device
        dt = self.w_fold_rings[0].weight.dtype
        res_std = 0.02 / math.sqrt(2.0 * max(1, self.n_layers))
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(delta_c):
            a = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
            wb = nn.Linear(self.d_ring, self.d_bnd + 2, bias=False).to(device=dev, dtype=dt)
            wf = nn.Linear(self.d_ring, self.d_inner, bias=False).to(device=dev, dtype=dt)
            wq = nn.Linear(self.d_ring, 3 * self.d_inner, bias=False).to(device=dev, dtype=dt)
            wp = nn.Linear(self.d_ring, self.d_inner, bias=False).to(device=dev, dtype=dt)
            wg = nn.Linear(self.d_ring, self.n_heads_total, bias=False).to(device=dev, dtype=dt)
            wo = nn.Linear(self.d_inner, self.d_ring, bias=False).to(device=dev, dtype=dt)
            nn.init.normal_(wb.weight, std=0.02)
            nn.init.normal_(wf.weight, std=0.02)
            nn.init.normal_(wq.weight, std=0.02)
            nn.init.normal_(wp.weight, std=0.02)
            nn.init.zeros_(wg.weight)
            nn.init.normal_(wo.weight, std=res_std)
            self.alpha_in.append(a)
            self.w_bnd_rings.append(wb)
            self.w_fold_rings.append(wf)
            self.w_loc_qkv_rings.append(wq)
            self.w_plan_gate_rings.append(wp)
            self.w_out_gate_rings.append(wg)
            self.w_o_rings.append(wo)
            added.extend(
                [
                    (a, "gate"),
                    (wb.weight, "muon"),
                    (wf.weight, "muon"),
                    (wq.weight, "muon"),
                    (wp.weight, "muon"),
                    (wg.weight, "muon"),
                    (wo.weight, "muon"),
                ]
            )
            if self.n_hypotheses > 1:
                ws = nn.Linear(self.d_ring, self.d_inner, bias=False).to(device=dev, dtype=dt)
                nn.init.normal_(ws.weight, std=0.02)
                self.w_hyp_sel_rings.append(ws)
                added.append((ws.weight, "muon"))
        self.n_rings += delta_c
        register_new_params_in_optimizer(optimizer, added)

    def _ring_linear(self, x_sc: torch.Tensor, rings: nn.ModuleList) -> torch.Tensor:
        if self.n_rings == 1:
            return F.linear(x_sc, rings[0].weight)
        return F.linear(x_sc, torch.cat([r.weight for r in rings], dim=1))

    @staticmethod
    def _parallel_causal_fold(p: torch.Tensor, v_c: torch.Tensor) -> torch.Tensor:
        """Exact O(log T) Hillis-Steele parallel affine scan for `c_t = (1 - p_t) c_{t-1} + p_t v_c`."""
        t_len = p.shape[1]
        a = (1.0 - p).clamp(1e-4, 1.0 - 1e-4).unsqueeze(-1)  # [B, T, 1]
        c = p.unsqueeze(-1) * v_c.float()  # [B, T, D]
        step = 1
        while step < t_len:
            c = torch.cat((c[:, :step], c[:, step:] + a[:, step:] * c[:, :-step]), dim=1)
            a = torch.cat((a[:, :step], a[:, step:] * a[:, :-step]), dim=1)
            step <<= 1
        return c

    def forward(
        self,
        x: torch.Tensor,
        v0_list: list[torch.Tensor] | None = None,
        block_mask: Any = None,
        *,
        k0_list: list[torch.Tensor] | None = None,
        prev_qk: tuple[torch.Tensor, torch.Tensor] | None = None,
        c_plan: torch.Tensor | None = None,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        is_causal: bool = True,
        attn_mask: torch.Tensor | None = None,
        return_aux: bool = False,
        return_ncm_loss: bool = False,
        return_c_plan: bool = False,
    ) -> Any:
        del v0_list, block_mask, k0_list
        b_sz, t_len, _ = x.shape
        dt = x.dtype
        if self.n_rings == 1:
            x_sc = x * self.alpha_in[0].to(dt)
        else:
            alphas = torch.cat(list(self.alpha_in), dim=0).to(dt)
            x_sc = (
                x.view(b_sz, t_len, self.n_rings, self.d_ring)
                * alphas.view(1, 1, self.n_rings, 1)
            ).reshape(b_sz, t_len, -1)

        # 1. Causal Surprise-Driven Concept Boundary Detection (p_t in (0, 1))
        bnd_all = self._ring_linear(x_sc, self.w_bnd_rings)
        u_bnd, b_lin, e_raw = bnd_all.split((self.d_bnd, 1, 1), dim=-1)
        u_n = F.normalize(u_bnd.float(), dim=-1, eps=1e-6)
        if t_len > 1:
            cos_prev = (u_n[:, 1:] * u_n[:, :-1]).sum(dim=-1)
            surprise = F.pad(1.0 - cos_prev, (1, 0), value=2.0)
        else:
            surprise = u_n.new_full((b_sz, 1), 2.0)
        p_raw = torch.sigmoid(
            b_lin.squeeze(-1).float()
            + self.tau_surp.float() * (surprise - 1.0)
            + self.b_bnd_bias.float()
        )
        p = torch.cat((torch.ones_like(p_raw[:, :1]), p_raw[:, 1:]), dim=1)

        # 2. Strictly Causal Online Concept Folding (O(log T) parallel scan)
        v_fold = self._ring_linear(x_sc, self.w_fold_rings)
        c_run = self._parallel_causal_fold(p, v_fold).to(dt)  # [B, T, d_inner]

        # 3. Strictly Causal C_bos-Shifted Windowed Concept Extraction (M = ceil(T / R_c))
        r_c = self.chunk_size
        pad = (r_c - (t_len % r_c)) % r_c
        t_pad = t_len + pad
        m_len = t_pad // r_c
        if pad > 0:
            c_run_p = F.pad(c_run, (0, 0, 0, pad))
            e_p = F.pad(e_raw.squeeze(-1).float(), (0, pad), value=-1e4)
        else:
            c_run_p = c_run
            e_p = e_raw.squeeze(-1).float()
        w_win = F.softmax(e_p.view(b_sz, m_len, r_c), dim=-1).to(dt)
        c_win = (w_win.unsqueeze(-1) * c_run_p.view(b_sz, m_len, r_c, self.d_inner)).sum(dim=2)

        # Shift by 1 with learned C_bos so c_in[:, w] depends STRICTLY on tokens < R_c * w!
        c_bos = self.c_bos.to(dt).expand(b_sz, 1, self.d_inner)
        c_in = torch.cat((c_bos, c_win[:, :-1, :]), dim=1)  # [B, M, d_inner]

        # 4. Concept-Space Causal Self-Attention (M x M = 16x fewer pairs!)
        c_in_n = self.c_norm(c_in)
        qc_f, kc_f, vc_f = self.w_c_qkv(c_in_n).split(self.d_inner, dim=-1)
        q_c = qc_f.view(b_sz, m_len, self.n_heads_total, self.d_head).transpose(1, 2)
        k_c = kc_f.view(b_sz, m_len, self.n_heads_total, self.d_head).transpose(1, 2)
        v_c = vc_f.view(b_sz, m_len, self.n_heads_total, self.d_head).transpose(1, 2)
        cos_c, sin_c = self._get_rope_cos_sin(m_len, x.device)
        q_c, k_c = rope_qk_interleaved(q_c, k_c, cos_c, sin_c)
        if self.use_gaussian_lens:
            y_c = _gaussian_lens_sdpa(
                q_c,
                k_c,
                v_c,
                self.w_c_lens(c_in_n),
                self.alpha_c_lens_rbf,
                self.alpha_c_lens_time,
                max(m_len, self.max_seq_len // r_c),
            )
        else:
            y_c = fast_sdpa(q_c, k_c, v_c, is_causal=True)
        c_tilde = c_in + self.w_c_o(y_c.transpose(1, 2).reshape(b_sz, m_len, self.d_inner))

        # 5. Explicit Next-Concept Predictor (single or K-hypothesis Mixture-of-Concepts)
        pred_hid = swiglu_packed(self.w_pred_uv(self.c_pred_norm(c_tilde)))
        if self.n_hypotheses == 1:
            c_hat = c_tilde + self.w_pred_o(pred_hid)
            c_hat_prior = c_hat
            plan_t = c_hat.repeat_interleave(r_c, dim=1)[:, :t_len, :]
            c_hyps: torch.Tensor | None = None
            pi_logits: torch.Tensor | None = None
        else:
            k_h = self.n_hypotheses
            delta_k = self.w_pred_o(pred_hid).view(b_sz, m_len, k_h, self.d_inner)
            c_hyps = c_tilde.unsqueeze(2) + delta_k  # [B, M, K, D]
            pi_logits = self.w_pred_pi(pred_hid)  # [B, M, K]
            pi_w = F.softmax(pi_logits.float(), dim=-1).to(dt)
            c_hat_prior = (pi_w.unsqueeze(-1) * c_hyps).sum(dim=2)  # [B, M, D]
            # Strictly causal token-disambiguated concept hypothesis selection!
            q_sel = self._ring_linear(x_sc, self.w_hyp_sel_rings)  # [B, T, D]
            h_t = c_hyps.repeat_interleave(r_c, dim=1)[:, :t_len, :, :]  # [B, T, K, D]
            pi_t = pi_logits.repeat_interleave(r_c, dim=1)[:, :t_len, :]  # [B, T, K]
            sel_logits = (
                (q_sel.float().unsqueeze(2) * h_t.float()).sum(dim=-1)
                * (1.0 / math.sqrt(float(self.d_inner)))
                + pi_t.float()
            )
            sel_w = F.softmax(sel_logits, dim=-1).to(dt)
            plan_t = (sel_w.unsqueeze(-1) * h_t).sum(dim=2)  # [B, T, D]

        c_hat_2: torch.Tensor | None = None
        if self.use_sharp_loss:
            c_hat_2 = c_hat_prior + self.w_h2_o(swiglu_packed(self.w_h2_uv(self.c_h2_norm(c_hat_prior))))
            plan_t = plan_t + self.alpha_h2_plan.to(dt) * c_hat_2.repeat_interleave(r_c, dim=1)[:, :t_len, :]

        # Carry & iteratively refine the persistent Next-Concept Plan across layers & Core loops!
        if self.use_plan_steer:
            cur_c_plan = (
                plan_t if c_plan is None else (c_plan + self.alpha_plan_carry.to(dt) * plan_t)
            )
        else:
            cur_c_plan = plan_t

        ncm_loss: torch.Tensor | None = None
        if return_ncm_loss:
            l_comp = (
                (p[:, 1:].mean() - (1.0 / float(r_c))).square()
                if t_len > 1
                else p.new_zeros(())
            )
            if m_len > 1:
                tgt_n = F.rms_norm(c_win[:, 1:].detach().float(), (self.d_inner,))
                if self.n_hypotheses == 1:
                    pred_n = F.rms_norm(c_hat_prior[:, 1:].float(), (self.d_inner,))
                    l_pred = F.smooth_l1_loss(pred_n, tgt_n)
                else:
                    assert c_hyps is not None and pi_logits is not None
                    hyps_n = F.rms_norm(c_hyps[:, 1:].float(), (self.d_inner,))  # [B, M-1, K, D]
                    d_k = F.smooth_l1_loss(
                        hyps_n, tgt_n.unsqueeze(2).expand_as(hyps_n), reduction="none"
                    ).mean(dim=-1)  # [B, M-1, K]
                    q_win = F.softmax(-d_k.detach() / 0.1, dim=-1)
                    l_wta = (q_win * d_k).sum(dim=-1).mean()
                    l_prior = -(q_win * F.log_softmax(pi_logits[:, 1:].float(), dim=-1)).sum(dim=-1).mean()
                    p_bar = q_win.mean(dim=(0, 1))
                    l_bal = (p_bar - (1.0 / float(self.n_hypotheses))).square().sum()
                    l_pred = l_wta + 0.15 * l_prior + 0.5 * l_bal
            else:
                l_pred = p.new_zeros(())
            ncm_loss = l_pred + 0.1 * l_comp

            if self.use_sharp_loss:
                # 5a. Contrastive InfoNCE across in-batch concepts (sharp, non-blurry discrimination)
                if b_sz > 1 and m_len > 1:
                    p_u = F.normalize(c_hat_prior[:, 1:].float(), dim=-1, eps=1e-6).transpose(0, 1)
                    t_u = F.normalize(c_win[:, 1:].detach().float(), dim=-1, eps=1e-6).transpose(0, 1)
                    sim = torch.bmm(p_u, t_u.transpose(1, 2)) * 10.0  # [M-1, B, B]
                    lbl = torch.arange(b_sz, device=x.device).unsqueeze(0).expand(m_len - 1, b_sz)
                    l_nce = F.cross_entropy(sim.reshape(-1, b_sz), lbl.reshape(-1))
                    ncm_loss = ncm_loss + 0.10 * l_nce
                # 5b. Multi-Horizon +2 concept lookahead loss
                if c_hat_2 is not None and m_len > 2:
                    p2_n = F.rms_norm(c_hat_2[:, 1:-1].float(), (self.d_inner,))
                    t2_n = F.rms_norm(c_win[:, 2:].detach().float(), (self.d_inner,))
                    ncm_loss = ncm_loss + 0.35 * F.smooth_l1_loss(p2_n, t2_n)
                # 5c. 17-knot Blackwell Triton SIGReg isotropic Gaussian regularizer on concept space
                z_sig = F.rms_norm(c_win.float(), (self.d_inner,))
                g_t = max(1, min(m_len, (128 + b_sz - 1) // max(1, b_sz)))
                n_grp = max(1, m_len // g_t)
                z_grp = (
                    z_sig[:, : n_grp * g_t, :]
                    .reshape(b_sz, n_grp, g_t, self.d_inner)
                    .permute(1, 0, 2, 3)
                    .reshape(n_grp, b_sz * g_t, self.d_inner)
                )
                dirs = torch.randn(self.d_inner, 64, device=x.device, dtype=torch.float32)
                dirs = dirs / dirs.norm(p=2, dim=0).clamp_min(1e-8)
                l_sig = sigreg_char_fn(z_grp @ dirs, self._sig_t, self._sig_phi, self._sig_w)
                ncm_loss = ncm_loss + 0.05 * l_sig

        # 6. Top-Down Concept Plan Broadcast + NCM-Steered Queries + Cross-Attn + Local Window
        qkv_loc = self._ring_linear(x_sc, self.w_loc_qkv_rings)
        qkv_loc = canon_dwconv1d_silu_add(
            qkv_loc, self.loc_canon_dwconv.weight, self.loc_canon_alpha, 3 * self.d_inner
        )
        ql_f, kl_f, vl_f = qkv_loc.split(self.d_inner, dim=-1)
        q_loc = ql_f.view(b_sz, t_len, self.n_heads_total, self.d_head).transpose(1, 2)
        k_loc = kl_f.view(b_sz, t_len, self.n_heads_total, self.d_head).transpose(1, 2)
        v_loc = vl_f.view(b_sz, t_len, self.n_heads_total, self.d_head).transpose(1, 2)
        if self.use_cross_loop_attn and prev_qk is not None:
            pq, pk = prev_qk
            q_loc = q_loc + self.alpha_loop_q.to(dt) * pq.to(dt)
            k_loc = k_loc + self.alpha_loop_k.to(dt) * pk.to(dt)
        if self.use_plan_steer:
            q_ncm = self.w_q_ncm(self.plan_q_norm(cur_c_plan).to(dt))
            q_loc = q_loc + self.alpha_q_ncm.to(dt) * q_ncm.view(
                b_sz, t_len, self.n_heads_total, self.d_head
            ).transpose(1, 2)
        cur_qk = (q_loc, k_loc)

        # 6a. Top-down T x M cross-attention over strictly past completed concepts (m <= t // R_c)
        # Fold R_c into GQA query heads so `is_causal=True` runs mask-free FlashAttention on M x M!
        kc_x, vc_x = self.w_cross_kv(self.c_kv_norm(c_tilde)).split(self.d_inner, dim=-1)
        k_cross = kc_x.view(b_sz, m_len, self.n_heads_total, self.d_head).transpose(1, 2)
        v_cross = vc_x.view(b_sz, m_len, self.n_heads_total, self.d_head).transpose(1, 2)
        q_c_pad = F.pad(q_loc, (0, 0, 0, pad)) if pad > 0 else q_loc
        q_c_gqa = (
            q_c_pad.view(b_sz, self.n_heads_total, m_len, r_c, self.d_head)
            .permute(0, 1, 3, 2, 4)
            .reshape(b_sz, self.n_heads_total * r_c, m_len, self.d_head)
        )
        y_cross_gqa = fast_sdpa(q_c_gqa, k_cross, v_cross, is_causal=True)
        y_cross = (
            y_cross_gqa.reshape(b_sz, self.n_heads_total, r_c, m_len, self.d_head)
            .permute(0, 1, 3, 2, 4)
            .reshape(b_sz, self.n_heads_total, t_pad, self.d_head)[:, :, :t_len, :]
        )

        # 6b. Bottom-up Local Causal Sliding-Window Precision (exact O(T * W) block-chunked!)
        cos_t, sin_t = self._get_rope_cos_sin(t_len, x.device)
        q_lr, k_lr = rope_qk_interleaved(q_loc, k_loc, cos_t, sin_t)
        w_loc = self.local_window
        pad_w = (w_loc - (t_len % w_loc)) % w_loc
        t_wpad = t_len + pad_w
        n_blk = t_wpad // w_loc
        q_lp = F.pad(q_lr, (0, 0, 0, pad_w)) if pad_w > 0 else q_lr
        k_lp = F.pad(k_lr, (0, 0, w_loc, pad_w))
        v_lp = F.pad(v_loc, (0, 0, w_loc, pad_w))
        q_blk = q_lp.view(b_sz * self.n_heads_total, n_blk, w_loc, self.d_head)
        k_win = (
            k_lp.unfold(2, 2 * w_loc, w_loc)
            .transpose(-1, -2)
            .reshape(b_sz * self.n_heads_total, n_blk, 2 * w_loc, self.d_head)
        )
        v_win = (
            v_lp.unfold(2, 2 * w_loc, w_loc)
            .transpose(-1, -2)
            .reshape(b_sz * self.n_heads_total, n_blk, 2 * w_loc, self.d_head)
        )
        q_i = torch.arange(w_loc, device=x.device).view(1, w_loc, 1)
        k_j = torch.arange(2 * w_loc, device=x.device).view(1, 1, 2 * w_loc)
        b_i = torch.arange(n_blk, device=x.device).view(n_blk, 1, 1)
        diff_w = (q_i + w_loc) - k_j
        s_glob = (b_i - 1) * w_loc + k_j
        win_mask = ((diff_w >= 0) & (diff_w < w_loc) & (s_glob >= 0)).unsqueeze(0)
        y_blk = F.scaled_dot_product_attention(q_blk, k_win, v_win, attn_mask=win_mask)
        y_loc = y_blk.reshape(b_sz, self.n_heads_total, t_wpad, self.d_head)[:, :, :t_len, :]

        # 6c. Top-down NCM Next-Concept Plan direct gated injection
        plan_gate = torch.sigmoid(self._ring_linear(x_sc, self.w_plan_gate_rings).float()).to(dt)
        y_plan = plan_gate * cur_c_plan

        # Combine pathways + Qwen3 headwise output gate + ring-factored W_o
        y_tok = (
            y_loc + self.alpha_cross.to(dt) * y_cross
        ).transpose(1, 2).reshape(b_sz, t_len, self.d_inner) + self.alpha_plan.to(dt) * y_plan

        g_logits = self._ring_linear(x_sc, self.w_out_gate_rings) + self.b_out_gate.to(dt)
        out_gate = (2.0 * torch.sigmoid(g_logits.float())).to(dt).unsqueeze(-1)
        y_gated = (y_tok.view(b_sz, t_len, self.n_heads_total, self.d_head) * out_gate).reshape(
            b_sz, t_len, self.d_inner
        )
        if self.n_rings == 1:
            out = F.linear(y_gated, self.w_o_rings[0].weight)
        else:
            out = F.linear(y_gated, torch.cat([r.weight for r in self.w_o_rings], dim=0))

        if return_c_plan:
            if return_ncm_loss:
                if return_aux:
                    return out, [], [], cur_qk, ncm_loss, cur_c_plan
                return out, [], ncm_loss, cur_c_plan
            if return_aux:
                return out, [], [], cur_qk, cur_c_plan
            return out, [], cur_c_plan
        if return_ncm_loss:
            if return_aux:
                return out, [], [], cur_qk, ncm_loss
            return out, [], ncm_loss
        if return_aux:
            return out, [], [], cur_qk
        return out, []


class SharedQuatHub(nn.Module):
    """Ring- and chunk-growable shared QuatGP / SwiGLU FFN hub with optional zero-shock Canon-D."""

    def __init__(
        self,
        n_rings: int,
        d_ring: int,
        k_hub: int,
        d_hub: int,
        n_layers: int,
        mlp_mode: str = "quat_gp",
        use_canon_d: bool = False,
        canon_kernel: int = 4,
        use_fp8: bool = False,
    ) -> None:
        super().__init__()
        self.n_rings = n_rings
        self.d_ring = d_ring
        self.k_hub = k_hub
        self.d_hub = d_hub
        self.n_layers = n_layers
        self.mlp_mode = mlp_mode
        self.use_canon_d = False
        self.canon_d_kernel = int(canon_kernel)
        self.use_fp8 = bool(use_fp8)
        res_std = 0.02 / math.sqrt(2.0 * max(1, n_layers))

        self.in_alphas = nn.ParameterList(
            [nn.Parameter(torch.ones(1) if c == 0 else torch.zeros(1)) for c in range(n_rings)]
        )
        self.chunk_alphas = nn.ParameterList([nn.Parameter(torch.ones(1)) for _ in range(k_hub)])
        self.w_uv_chunks = nn.ModuleList()
        self.w_o_chunks = nn.ModuleList()
        for _ in range(k_hub):
            uv_c = nn.ModuleList()
            o_c = nn.ModuleList()
            for _ in range(n_rings):
                l_uv = nn.Linear(d_ring, 2 * d_hub, bias=False)
                l_o = nn.Linear(d_hub, d_ring, bias=False)
                nn.init.normal_(l_uv.weight, std=0.02)
                nn.init.normal_(l_o.weight, std=res_std)
                uv_c.append(l_uv)
                o_c.append(l_o)
            self.w_uv_chunks.append(uv_c)
            self.w_o_chunks.append(o_c)
        if use_canon_d:
            self.attach_canon_d_(kernel_size=canon_kernel)

    def attach_canon_d_(
        self,
        kernel_size: int = 4,
        *,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> bool:
        """Attach zero-shock Canon-D causal depthwise short-conv inside SharedQuatHub (`0.0` drift)."""
        if self.use_canon_d:
            return False
        dev = self.w_uv_chunks[0][0].weight.device
        dt = self.w_uv_chunks[0][0].weight.dtype
        self.canon_d_kernel = int(kernel_size)
        self.canon_d_dwconvs = nn.ModuleList()
        self.canon_d_alphas = nn.ParameterList()
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(self.k_hub):
            conv = nn.Conv1d(
                self.d_hub, self.d_hub, self.canon_d_kernel, groups=self.d_hub, bias=False
            ).to(device=dev, dtype=dt)
            nn.init.normal_(conv.weight, std=0.02)
            a = nn.Parameter(torch.zeros((1,), device=dev, dtype=torch.float32))
            self.canon_d_dwconvs.append(conv)
            self.canon_d_alphas.append(a)
            added.extend([(conv.weight, "adamw"), (a, "gate")])
        self.use_canon_d = True
        register_new_params_in_optimizer(optimizer, added)
        return True

    def grow_rings_(self, delta_c: int, optimizer: torch.optim.Optimizer | None = None) -> None:
        dev = self.w_uv_chunks[0][0].weight.device
        dt = self.w_uv_chunks[0][0].weight.dtype
        res_std = 0.02 / math.sqrt(2.0 * max(1, self.n_layers))
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(delta_c):
            a = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
            self.in_alphas.append(a)
            added.append((a, "gate"))
            for k in range(self.k_hub):
                l_uv = nn.Linear(self.d_ring, 2 * self.d_hub, bias=False).to(device=dev, dtype=dt)
                l_o = nn.Linear(self.d_hub, self.d_ring, bias=False).to(device=dev, dtype=dt)
                nn.init.normal_(l_uv.weight, std=0.02)
                nn.init.normal_(l_o.weight, std=res_std)
                self.w_uv_chunks[k].append(l_uv)
                self.w_o_chunks[k].append(l_o)
                added.extend([(l_uv.weight, "muon"), (l_o.weight, "muon")])
        self.n_rings += delta_c
        register_new_params_in_optimizer(optimizer, added)

    def grow_hub_(self, delta_k: int, optimizer: torch.optim.Optimizer | None = None) -> None:
        dev = self.w_uv_chunks[0][0].weight.device
        dt = self.w_uv_chunks[0][0].weight.dtype
        res_std = 0.02 / math.sqrt(2.0 * max(1, self.n_layers))
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(delta_k):
            ca = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
            self.chunk_alphas.append(ca)
            added.append((ca, "gate"))
            uv_c = nn.ModuleList()
            o_c = nn.ModuleList()
            for _ in range(self.n_rings):
                l_uv = nn.Linear(self.d_ring, 2 * self.d_hub, bias=False).to(device=dev, dtype=dt)
                l_o = nn.Linear(self.d_hub, self.d_ring, bias=False).to(device=dev, dtype=dt)
                nn.init.normal_(l_uv.weight, std=0.02)
                nn.init.normal_(l_o.weight, std=res_std)
                uv_c.append(l_uv)
                o_c.append(l_o)
                added.extend([(l_uv.weight, "muon"), (l_o.weight, "muon")])
            self.w_uv_chunks.append(uv_c)
            self.w_o_chunks.append(o_c)
            if self.use_canon_d:
                conv = nn.Conv1d(
                    self.d_hub, self.d_hub, self.canon_d_kernel, groups=self.d_hub, bias=False
                ).to(device=dev, dtype=dt)
                nn.init.normal_(conv.weight, std=0.02)
                ca_d = nn.Parameter(torch.zeros((1,), device=dev, dtype=torch.float32))
                self.canon_d_dwconvs.append(conv)
                self.canon_d_alphas.append(ca_d)
                added.extend([(conv.weight, "adamw"), (ca_d, "gate")])
        self.k_hub += delta_k
        register_new_params_in_optimizer(optimizer, added)

    def _forward_sequential_chunks(self, x_sc: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor | None = None
        for k in range(self.k_hub):
            w_uv = (
                self.w_uv_chunks[k][0].weight
                if self.n_rings == 1
                else torch.cat([m.weight for m in self.w_uv_chunks[k]], dim=1)
            )
            w_o = (
                self.w_o_chunks[k][0].weight
                if self.n_rings == 1
                else torch.cat([m.weight for m in self.w_o_chunks[k]], dim=0)
            )
            h = _act_packed(linear_op(x_sc, w_uv, use_fp8=self.use_fp8), self.mlp_mode)
            if self.use_canon_d:
                h = canon_dwconv1d_silu_add(
                    h, self.canon_d_dwconvs[k].weight, self.canon_d_alphas[k], self.d_hub
                )
            yk = linear_op(h, w_o, use_fp8=self.use_fp8) * self.chunk_alphas[k].to(h.dtype)
            out = yk if out is None else (out + yk)
        assert out is not None
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b_size, t_len, _ = x.shape
        if self.n_rings == 1:
            x_sc = x * self.in_alphas[0].to(x.dtype)
        else:
            alphas = torch.cat(list(self.in_alphas), dim=0).to(x.dtype)
            x_sc = (
                x.view(b_size, t_len, self.n_rings, self.d_ring)
                * alphas.view(1, 1, self.n_rings, 1)
            ).reshape(b_size, t_len, -1)

        if self.k_hub == 1:
            w_uv = (
                self.w_uv_chunks[0][0].weight
                if self.n_rings == 1
                else torch.cat([m.weight for m in self.w_uv_chunks[0]], dim=1)
            )
            w_o = (
                self.w_o_chunks[0][0].weight
                if self.n_rings == 1
                else torch.cat([m.weight for m in self.w_o_chunks[0]], dim=0)
            )
            h = _act_packed(linear_op(x_sc, w_uv, use_fp8=self.use_fp8), self.mlp_mode)
            if self.use_canon_d:
                h = canon_dwconv1d_silu_add(
                    h, self.canon_d_dwconvs[0].weight, self.canon_d_alphas[0], self.d_hub
                )
            return linear_op(h, w_o, use_fp8=self.use_fp8) * self.chunk_alphas[0].to(h.dtype)

        # Fused multi-hub path: 1 packed [2*k_hub*d_hub, d_model] w_uv GEMM,
        # 1 _act_packed launch, and 1 [d_model, k_hub*d_hub] w_o GEMM!
        d_h = self.d_hub
        if self.n_rings == 1:
            w_u_all = torch.cat([self.w_uv_chunks[k][0].weight[:d_h] for k in range(self.k_hub)], dim=0)
            w_v_all = torch.cat([self.w_uv_chunks[k][0].weight[d_h:] for k in range(self.k_hub)], dim=0)
            w_o_all = torch.cat([self.w_o_chunks[k][0].weight for k in range(self.k_hub)], dim=1)
        else:
            w_u_all = torch.cat(
                [torch.cat([m.weight[:d_h] for m in self.w_uv_chunks[k]], dim=1) for k in range(self.k_hub)],
                dim=0,
            )
            w_v_all = torch.cat(
                [torch.cat([m.weight[d_h:] for m in self.w_uv_chunks[k]], dim=1) for k in range(self.k_hub)],
                dim=0,
            )
            w_o_all = torch.cat(
                [torch.cat([m.weight for m in self.w_o_chunks[k]], dim=0) for k in range(self.k_hub)],
                dim=1,
            )
        h_all = _act_packed(
            linear_op(x_sc, torch.cat((w_u_all, w_v_all), dim=0), use_fp8=self.use_fp8),
            self.mlp_mode,
        )
        if self.use_canon_d:
            cw_cat = torch.cat([c.weight for c in self.canon_d_dwconvs], dim=0)
            ca_cat = torch.cat(list(self.canon_d_alphas), dim=0)
            h_all = canon_dwconv1d_silu_add(h_all, cw_cat, ca_cat, self.d_hub)
        ca = torch.cat(list(self.chunk_alphas), dim=0).to(h_all.dtype)
        h_sc = (h_all.view(b_size, t_len, self.k_hub, d_h) * ca.view(1, 1, self.k_hub, 1)).reshape(
            b_size, t_len, -1
        )
        return linear_op(h_sc, w_o_all, use_fp8=self.use_fp8)


class ExpertLeaf(nn.Module):
    """Graftable flat routed expert (`w_uv: [d_in, 2*d_exp]`, `w_o: [d_exp, d_in]`)."""

    def __init__(
        self, in_rings: int, d_ring: int, d_exp: int, n_layers: int, mlp_mode: str = "quat_gp"
    ) -> None:
        super().__init__()
        self.in_rings = in_rings
        self.d_ring = d_ring
        self.d_exp = d_exp
        self.n_layers = n_layers
        self.mlp_mode = mlp_mode
        d_in = in_rings * d_ring
        res_std = 0.02 / math.sqrt(2.0 * max(1, n_layers))
        w_uv = torch.empty(d_in, 2 * d_exp)
        w_o = torch.empty(d_exp, d_in)
        nn.init.normal_(w_uv, std=0.02)
        nn.init.normal_(w_o, std=res_std)
        self.w_uv = nn.Parameter(w_uv)
        self.w_o = nn.Parameter(w_o)

    def graft_rings_(self, target_rings: int, optimizer: torch.optim.Optimizer | None = None) -> bool:
        if target_rings <= self.in_rings:
            return False
        add_d = (target_rings - self.in_rings) * self.d_ring
        dev, dt = self.w_uv.device, self.w_uv.dtype
        old_uv, old_o = self.w_uv, self.w_o
        new_uv = nn.Parameter(
            torch.cat([old_uv.data, torch.zeros((add_d, old_uv.shape[1]), device=dev, dtype=dt)], dim=0)
        )
        new_o = nn.Parameter(
            torch.cat([old_o.data, torch.zeros((old_o.shape[0], add_d), device=dev, dtype=dt)], dim=1)
        )
        self.w_uv = new_uv
        self.w_o = new_o
        replace_param_in_optimizer(
            optimizer,
            old_uv,
            new_uv,
            lambda v: torch.cat([v, torch.zeros((add_d, v.shape[1]), device=v.device, dtype=v.dtype)], dim=0),
        )
        replace_param_in_optimizer(
            optimizer,
            old_o,
            new_o,
            lambda v: torch.cat([v, torch.zeros((v.shape[0], add_d), device=v.device, dtype=v.dtype)], dim=1),
        )
        self.in_rings = target_rings
        return True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d_in = self.in_rings * self.d_ring
        h = _act_packed(x[:, :d_in] @ self.w_uv.to(x.dtype), self.mlp_mode)
        return h @ self.w_o.to(x.dtype)


class SparseQuatMoE(nn.Module):
    """Sparse QuatGP MoE with bounded cosine ring router & aux-free `router_bias` balancing."""

    def __init__(
        self,
        n_rings: int,
        d_ring: int,
        k_hub: int,
        d_hub: int,
        n_experts: int,
        active_k: int,
        d_exp: int,
        n_layers: int,
        mlp_mode: str = "quat_gp",
        ncm_plan_dim: int = 0,
        use_canon_d: bool = False,
        canon_kernel: int = 4,
        moe_gate_mode: str = "softmax",
        use_fp8: bool = False,
    ) -> None:
        super().__init__()
        self.n_rings = n_rings
        self.d_ring = d_ring
        self.d_exp = d_exp
        self.active_k = active_k
        self.n_layers = n_layers
        self.mlp_mode = mlp_mode
        self.ncm_plan_dim = int(ncm_plan_dim)
        self.moe_gate_mode = str(moe_gate_mode)
        self.use_fp8 = bool(use_fp8)

        self.shared_hub = SharedQuatHub(
            n_rings,
            d_ring,
            k_hub,
            d_hub,
            n_layers,
            mlp_mode=mlp_mode,
            use_canon_d=use_canon_d,
            canon_kernel=canon_kernel,
            use_fp8=use_fp8,
        )
        self.router_rings = nn.ParameterList(
            [nn.Parameter(torch.randn(n_experts, d_ring) * 0.05) for _ in range(n_rings)]
        )
        self.router_beta = nn.ParameterList(
            [nn.Parameter(torch.full((1,), 4.0) if c == 0 else torch.zeros(1)) for c in range(n_rings)]
        )
        if self.ncm_plan_dim > 0:
            self.ncm_router_norm = nn.RMSNorm(self.ncm_plan_dim, eps=1e-6)
            self.w_ncm_router = nn.Parameter(torch.randn(n_experts, self.ncm_plan_dim) * 0.05)
            self.alpha_ncm_router = nn.Parameter(torch.zeros((1,), dtype=torch.float32))
        self.register_buffer("router_bias", torch.zeros(n_experts, dtype=torch.float32))
        self.register_buffer(
            "_last_expert_counts", torch.zeros(n_experts, dtype=torch.float32), persistent=False
        )
        self.experts = nn.ModuleList(
            [ExpertLeaf(n_rings, d_ring, d_exp, n_layers, mlp_mode=mlp_mode) for _ in range(n_experts)]
        )
        self.gated_experts = nn.ModuleList()
        self.gated_alphas = nn.ParameterList()

    def grow_rings_(self, delta_c: int, optimizer: torch.optim.Optimizer | None = None) -> None:
        self.shared_hub.grow_rings_(delta_c, optimizer=optimizer)
        dev, dt = self.router_rings[0].device, self.router_rings[0].dtype
        n_slots = self.router_bias.numel()
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(delta_c):
            rr = nn.Parameter(torch.randn(n_slots, self.d_ring, device=dev, dtype=dt) * 0.05)
            rb = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
            self.router_rings.append(rr)
            self.router_beta.append(rb)
            added.extend([(rr, "adamw"), (rb, "nodecay")])
        self.n_rings += delta_c
        register_new_params_in_optimizer(optimizer, added)

    def graft_experts_(self, optimizer: torch.optim.Optimizer | None = None) -> int:
        n = 0
        for exp in self.experts:
            if exp.graft_rings_(self.n_rings, optimizer=optimizer):
                n += 1
        for ge in self.gated_experts:
            if ge.graft_rings_(self.n_rings, optimizer=optimizer):
                n += 1
        return n

    @torch.no_grad()
    def split_experts_(self, factor: int = 2, *, router_noise_std: float = 0.0) -> int:
        """Zero-shock fine-grained MoE split (`E -> E*factor`, `active_k -> active_k*factor`, `d_exp -> d_exp//factor`).

        Preserves exact total expert parameters, exact active FLOPs, and `< 1e-4` Step-0 output drift
        when `router_noise_std == 0.0`. Passing a small `router_noise_std` (e.g. `0.06`) applies
        zero-mean orthogonal anti-correlated perturbations (`+eps`, `-eps` for `factor=2`) across
        sibling router rows to immediately unlock cross-pair specialization.
        """
        f = int(factor)
        if f <= 1:
            return 0
        old_d_exp = int(self.d_exp)
        if old_d_exp % f != 0:
            raise ValueError(f"Cannot split d_exp={old_d_exp} by factor={f}")
        new_d_exp = old_d_exp // f
        if self.mlp_mode == "quat_gp" and new_d_exp % 4 != 0:
            raise ValueError(f"QuatGP split requires new_d_exp % 4 == 0, got {new_d_exp}")
        if len(self.gated_experts) > 0:
            raise ValueError("split_experts_ requires gated_experts to be empty")

        dev = self.router_rings[0].device
        new_experts = nn.ModuleList()
        for old_exp in self.experts:
            assert isinstance(old_exp, ExpertLeaf)
            dt = old_exp.w_uv.dtype
            u_part, v_part = old_exp.w_uv.data.split(old_d_exp, dim=1)
            for j in range(f):
                sl = slice(j * new_d_exp, (j + 1) * new_d_exp)
                sub = ExpertLeaf(
                    old_exp.in_rings,
                    self.d_ring,
                    new_d_exp,
                    self.n_layers,
                    mlp_mode=self.mlp_mode,
                ).to(device=dev, dtype=dt)
                sub.w_uv.data.copy_(torch.cat([u_part[:, sl], v_part[:, sl]], dim=1))
                sub.w_o.data.copy_(old_exp.w_o.data[sl, :] * float(f))
                new_experts.append(sub)

        self.experts = new_experts
        noise_std = float(router_noise_std)
        for c in range(self.n_rings):
            old_r = self.router_rings[c].data
            new_r = old_r.repeat_interleave(f, dim=0).contiguous()
            if noise_std > 0.0:
                # Zero-mean orthogonal perturbation across siblings so mean router direction is preserved
                old_e = old_r.shape[0]
                r_norm = old_r.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
                r_unit = old_r.float() / r_norm
                raw = torch.randn((old_e, f, self.d_ring), device=dev, dtype=torch.float32)
                raw = raw - raw.mean(dim=1, keepdim=True)
                proj = (raw * r_unit.unsqueeze(1)).sum(dim=-1, keepdim=True) * r_unit.unsqueeze(1)
                orth = raw - proj
                orth = orth / orth.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                delta = (orth * (noise_std * r_norm.unsqueeze(1))).reshape(old_e * f, self.d_ring)
                new_r = (new_r.float() + delta).to(dtype=old_r.dtype).contiguous()
            self.router_rings[c] = nn.Parameter(new_r)
        self.router_bias = self.router_bias.repeat_interleave(f, dim=0).contiguous()
        if self.ncm_plan_dim > 0:
            self.w_ncm_router = nn.Parameter(
                self.w_ncm_router.data.repeat_interleave(f, dim=0).contiguous()
            )
        self._last_expert_counts = torch.zeros(len(new_experts), device=dev, dtype=torch.float32)
        self.d_exp = new_d_exp
        self.active_k = int(self.active_k) * f
        return len(new_experts)

    def add_experts_(
        self,
        n_new: int = 1,
        *,
        init_bias: float = -14.0,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> int:
        """Zero-shock append `n_new` routed experts spanning all current `n_rings`.

        Initializes new expert `router_bias = -14.0` (strictly below bounded cosine router scores
        `[-4, +4]` + active bias `[-4, +4]`), yielding bit-exact `0.000e+00` Step-0 drift for any
        `active_k >= 1`, then smoothly ramps them into active aux-free balancing via
        `update_load_balance_()`.
        """
        n_add = int(n_new)
        if n_add <= 0:
            return 0
        dev = self.router_rings[0].device
        dt = self.router_rings[0].dtype
        old_e = len(self.experts)
        new_e = old_e + n_add
        added: list[tuple[nn.Parameter, str]] = []

        for _ in range(n_add):
            exp = ExpertLeaf(
                self.n_rings, self.d_ring, self.d_exp, self.n_layers, mlp_mode=self.mlp_mode
            ).to(device=dev, dtype=dt)
            self.experts.append(exp)
            added.extend([(exp.w_uv, "muon_exp_uv"), (exp.w_o, "muon_exp_o")])

        for c in range(self.n_rings):
            old_r = self.router_rings[c]
            new_rows = torch.randn((n_add, self.d_ring), device=dev, dtype=dt) * 0.05
            new_r = nn.Parameter(torch.cat((old_r.data, new_rows), dim=0).contiguous())
            self.router_rings[c] = new_r

            def _pad_r(v: torch.Tensor, _n: int = n_add, _d: int = self.d_ring) -> torch.Tensor:
                return torch.cat((v, torch.zeros((_n, _d), device=v.device, dtype=v.dtype)), dim=0)

            replace_param_in_optimizer(optimizer, old_r, new_r, _pad_r)

        if self.ncm_plan_dim > 0 and hasattr(self, "w_ncm_router"):
            old_nr = self.w_ncm_router
            new_nr_rows = torch.randn((n_add, self.ncm_plan_dim), device=dev, dtype=dt) * 0.05
            new_nr = nn.Parameter(torch.cat((old_nr.data, new_nr_rows), dim=0).contiguous())
            self.w_ncm_router = new_nr

            def _pad_nr(v: torch.Tensor, _n: int = n_add, _d: int = self.ncm_plan_dim) -> torch.Tensor:
                return torch.cat((v, torch.zeros((_n, _d), device=v.device, dtype=v.dtype)), dim=0)

            replace_param_in_optimizer(optimizer, old_nr, new_nr, _pad_nr)

        new_bias = torch.full((n_add,), float(init_bias), device=dev, dtype=torch.float32)
        self.router_bias = torch.cat((self.router_bias, new_bias), dim=0).contiguous()
        self._last_expert_counts = torch.zeros(new_e, device=dev, dtype=torch.float32)
        register_new_params_in_optimizer(optimizer, added)
        return n_add

    @torch.no_grad()
    def update_load_balance_(self, gamma: float = 1e-2, clamp_val: float = 4.0) -> None:
        if gamma <= 0.0 or len(self.experts) <= self.active_k:
            return
        cnt = self._last_expert_counts
        if cnt.numel() != self.router_bias.numel():
            return
        tot = cnt.sum()
        # Newly appended experts start dormant (bias <= -clamp_val - 0.5) and smoothly ramp upward
        dormant = (self.router_bias <= (-clamp_val - 0.5)) & (self.router_bias > -50.0)
        elig = self.router_bias > (-clamp_val - 0.5)
        n_elig = elig.float().sum().clamp_min(1.0)
        target = tot / n_elig
        err = target - cnt
        step = torch.where((tot > 0.0) & elig, err.sign() * float(gamma), torch.zeros_like(err))
        updated = (self.router_bias + step).clamp(-clamp_val, clamp_val)
        mean_elig = torch.where(elig, updated, torch.zeros_like(updated)).sum() / n_elig
        updated = torch.where(elig, updated - mean_elig, self.router_bias)
        if bool(dormant.any()) and float(tot.item()) > 0.0:
            ramp = max(float(gamma), 0.05)
            updated = torch.where(
                dormant,
                (self.router_bias + ramp).clamp_max(-clamp_val + 0.01),
                updated,
            )
        self.router_bias.copy_(updated)

    def _compute_scores(
        self, xf: torch.Tensor, c_plan_f: torch.Tensor | None = None
    ) -> torch.Tensor:
        n_tok = xf.shape[0]
        x3 = xf.view(n_tok, self.n_rings, self.d_ring)
        betas = [self.router_beta[c].float() for c in range(self.n_rings)]
        beta_sum = betas[0].abs()
        for c in range(1, self.n_rings):
            beta_sum = beta_sum + betas[c].abs()
        temp_scale = 4.0 / beta_sum.clamp_min(4.0)
        scores: torch.Tensor | None = None
        for c in range(self.n_rings):
            xc = x3[:, c, :]
            wn = F.normalize(self.router_rings[c].float(), dim=-1, eps=1e-6)
            # Norm-scaled Tensor Core matmul avoids materializing [N, d_ring] FP32 normalized copy
            x_inv_norm = torch.rsqrt(xc.float().pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-12))
            dot = F.linear(xc, wn.to(xc.dtype)).float() * x_inv_norm
            term = dot * (betas[c] * temp_scale)
            scores = term if scores is None else (scores + term)
        assert scores is not None
        if self.ncm_plan_dim > 0 and c_plan_f is not None:
            cp = self.ncm_router_norm(c_plan_f)
            w_cn = F.normalize(self.w_ncm_router.float(), dim=-1, eps=1e-6)
            c_inv_norm = torch.rsqrt(cp.float().pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-12))
            c_dot = F.linear(cp.to(xf.dtype), w_cn.to(xf.dtype)).float() * c_inv_norm
            scores = scores + c_dot * (4.0 * torch.tanh(self.alpha_ncm_router.float()))
        return scores

    def _run_leaf_bucket(
        self,
        leaves: list[ExpertLeaf],
        xf: torch.Tensor,
        flat_local_e: torch.Tensor,
        flat_tok: torch.Tensor,
        flat_w: torch.Tensor,
        routed_out: torch.Tensor | None,
        in_rings: int,
        *,
        shared_out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if flat_local_e.numel() == 0:
            return shared_out
        e_b = len(leaves)
        d_in = in_rings * self.d_ring
        se, order = torch.sort(flat_local_e.to(torch.int32), stable=False)
        st = flat_tok.index_select(0, order)
        sw = flat_w.index_select(0, order)
        x_s = (xf if d_in == xf.shape[1] else xf[:, :d_in]).index_select(0, st).contiguous()

        ids = torch.arange(e_b, device=se.device, dtype=torch.int32)
        offs = torch.searchsorted(se, ids, right=True, out_int32=True)
        dt = (
            torch.get_autocast_dtype("cuda")
            if (x_s.is_cuda and torch.is_autocast_enabled("cuda"))
            else x_s.dtype
        )
        if x_s.dtype != dt:
            x_s = x_s.to(dt)
        w_uv = torch.stack([lf.w_uv for lf in leaves], dim=0).to(dt)
        w_o = torch.stack([lf.w_o for lf in leaves], dim=0).to(dt)
        uv = grouped_expert_mm(x_s, w_uv, offs, use_fp8=self.use_fp8)
        h = _act_packed(uv, self.mlp_mode)
        y_s = grouped_expert_mm(h, w_o, offs, use_fp8=self.use_fp8)
        if shared_out is not None and d_in == xf.shape[1]:
            return moe_scatter_scale_add(shared_out, y_s, sw, st)
        assert routed_out is not None
        routed_out[:, :d_in].index_add_(0, st, (y_s * sw.unsqueeze(-1)).to(routed_out.dtype))
        return None

    def forward(
        self,
        x: torch.Tensor,
        accum_counts: bool = False,
        c_plan: torch.Tensor | None = None,
        loop_router_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b_size, t_len, d_model = x.shape
        n_tok = b_size * t_len
        xf = x.reshape(n_tok, d_model)
        out = self.shared_hub(x).reshape(n_tok, d_model)

        c_plan_f = c_plan.reshape(n_tok, -1) if c_plan is not None else None
        scores = self._compute_scores(xf, c_plan_f=c_plan_f)
        if loop_router_bias is not None:
            scores = scores + (2.0 * torch.tanh(loop_router_bias.float()))
        biased = scores + self.router_bias
        if self.active_k == 1:
            sel = biased.argmax(dim=-1, keepdim=True)
        else:
            sel = torch.topk(biased, k=self.active_k, dim=-1, largest=True, sorted=True).indices
        if self.training and self._last_expert_counts.numel() == scores.size(1):
            with torch.no_grad():
                flat_s = sel.reshape(-1)
                if not accum_counts:
                    self._last_expert_counts.zero_()
                self._last_expert_counts.scatter_add_(
                    0, flat_s, torch.ones_like(flat_s, dtype=self._last_expert_counts.dtype)
                )
        if self.moe_gate_mode == "sigmoid":
            # DeepSeek-V3 variance-preserving sigmoid routing (continuous non-STE gradient for any k >= 1).
            # Mean weight per active expert == 1.0 at init -> exact 1.00x output variance across k = 1, 2, 4, 8.
            s_sel = torch.sigmoid(scores.gather(1, sel).float())
            if self.active_k == 1:
                w = 2.0 * s_sel
            else:
                w = float(self.active_k) * (s_sel / s_sel.sum(dim=-1, keepdim=True).clamp_min(1e-6))
        elif self.active_k == 1 and scores.size(1) > 1:
            p_sel = F.softmax(scores, dim=-1).gather(1, sel)
            w = (1.0 - p_sel.detach()) + p_sel
        else:
            w = F.softmax(scores.gather(1, sel), dim=-1)

        flat_e = sel.reshape(-1)
        flat_tok = torch.arange(n_tok, device=x.device).unsqueeze(1).expand(n_tok, self.active_k).reshape(-1)
        flat_w = w.reshape(-1).to(xf.dtype)

        buckets: dict[int, list[tuple[int, ExpertLeaf]]] = {}
        for ei, mod in enumerate(self.experts):
            assert isinstance(mod, ExpertLeaf)
            buckets.setdefault(mod.in_rings, []).append((ei, mod))

        if len(buckets) == 1:
            in_r, items = next(iter(buckets.items()))
            if self.active_k == 1 and in_r == self.n_rings and len(self.gated_experts) == 0:
                fused = self._run_leaf_bucket(
                    [lf for _, lf in items], xf, flat_e, flat_tok, flat_w, None, in_r, shared_out=out
                )
                assert fused is not None
                return fused.view(b_size, t_len, d_model)
            routed = torch.zeros_like(xf)
            self._run_leaf_bucket(
                [lf for _, lf in items], xf, flat_e, flat_tok, flat_w, routed, in_r
            )
        else:
            routed = torch.zeros_like(xf)
            for in_r, items in buckets.items():
                leaves = [lf for _, lf in items]
                g2l = torch.full((len(self.experts),), -1, device=x.device, dtype=torch.long)
                for loc_i, (glob_i, _) in enumerate(items):
                    g2l[glob_i] = loc_i
                loc = g2l[flat_e]
                mask = loc >= 0
                if mask.any():
                    self._run_leaf_bucket(
                        leaves, xf, loc[mask], flat_tok[mask], flat_w[mask], routed, in_r
                    )

        for ge, ga in zip(self.gated_experts, self.gated_alphas, strict=False):
            d_in = ge.in_rings * self.d_ring
            routed[:, :d_in] = routed[:, :d_in] + (ge(xf) * ga.to(routed.dtype)).to(routed.dtype)

        return (out + routed).view(b_size, t_len, d_model)


def _scale_by_ring_alphas(x: torch.Tensor, alphas: nn.ParameterList, d_ring: int) -> torch.Tensor:
    """Multiply `[B, T, C * d_ring]` per ring by scalar `ParameterList` `alphas` of length `C`."""
    n_r = len(alphas)
    if n_r == 1:
        return x * alphas[0].to(x.dtype)
    b_size, t_len, _ = x.shape
    a = torch.cat(list(alphas), dim=0).to(x.dtype)
    return (x.view(b_size, t_len, n_r, d_ring) * a.view(1, 1, n_r, 1)).reshape(b_size, t_len, -1)


class NCMRealizationHead(nn.Module):
    """Decoupled Concept-to-Token FiLM modulation right before the LM head (What vs How to Say)."""

    def __init__(self, d_plan: int, d_vocab: int) -> None:
        super().__init__()
        self.d_plan = int(d_plan)
        self.d_vocab = int(d_vocab)
        self.c_norm = nn.RMSNorm(self.d_plan, eps=1e-6)
        self.w_sb = nn.Linear(self.d_plan, 2 * self.d_vocab, bias=False)
        nn.init.normal_(self.w_sb.weight, std=0.02)
        self.alpha_film_s = nn.Parameter(torch.zeros((1,), dtype=torch.float32))
        self.alpha_film_b = nn.Parameter(torch.zeros((1,), dtype=torch.float32))

    def forward(self, h_vocab: torch.Tensor, c_plan: torch.Tensor) -> torch.Tensor:
        dt = h_vocab.dtype
        sb = self.w_sb(self.c_norm(c_plan).to(self.w_sb.weight.dtype))
        s_raw, b_raw = sb.chunk(2, dim=-1)
        scale = 1.0 + self.alpha_film_s.to(dt) * torch.tanh(s_raw.float()).to(dt)
        bias = self.alpha_film_b.to(dt) * b_raw.to(dt)
        return h_vocab * scale + bias


class SeedV0Layer(nn.Module):
    """Single Seed-v0 decoder layer: BlockAttnRes + RingRMSNorm + Canon + Attention + MoE + mHC."""

    def __init__(
        self,
        cfg: SeedV0Config,
        use_moe: bool = True,
        zero_init_gates: bool = False,
        attn_kind: str = "gqa",
    ) -> None:
        super().__init__()
        self.use_moe = use_moe
        self.attn_kind = str(attn_kind)
        self.n_rings = cfg.n_rings
        self.d_ring = cfg.d_ring
        self.attn_res_q = BlockAttnResQuery(cfg.n_rings, cfg.d_ring)
        self.ln1 = RingRMSNorm(cfg.n_rings, cfg.d_ring, use_pin4=cfg.use_pin4_norm)
        ncm_plan_dim = (
            int(cfg.n_heads) * int(cfg.n_head_groups) * (int(cfg.d_ring) // int(cfg.n_heads))
            if cfg.use_ncm_plan_steer
            else 0
        )
        if self.attn_kind == "spin_delta":
            self.attn: RingGQA | RingSpinDeltaAttn | RingNCMAttn | RingConvNeXt1D = RingSpinDeltaAttn(
                cfg.n_rings,
                cfg.d_ring,
                cfg.n_heads,
                cfg.n_layers,
                n_head_groups=cfg.n_head_groups,
                canon_kernel=cfg.canon_kernel,
                delta_rank=cfg.delta_rank,
                n_rotors=cfg.spin_delta_rotors,
                use_cross_loop_attn=cfg.use_cross_loop_attn,
                ncm_plan_dim=ncm_plan_dim,
            )
        elif self.attn_kind == "convnext":
            self.attn = RingConvNeXt1D(
                cfg.n_rings,
                cfg.d_ring,
                cfg.n_heads,
                cfg.n_layers,
                n_head_groups=cfg.n_head_groups,
                conv_expand=cfg.convnext_expand,
                max_passes=(max(cfg.max_loop_adapters, cfg.n_loops) if cfg.n_core > 0 else 1),
                use_fp8=cfg.use_fp8,
            )
        elif self.attn_kind == "ncm":
            self.attn = RingNCMAttn(
                cfg.n_rings,
                cfg.d_ring,
                cfg.n_heads,
                cfg.n_layers,
                max_seq_len=cfg.max_seq_len,
                n_head_groups=cfg.n_head_groups,
                canon_kernel=cfg.canon_kernel,
                chunk_size=cfg.ncm_chunk_size,
                local_window=cfg.ncm_local_window,
                use_gaussian_lens=cfg.use_gaussian_lens,
                use_cross_loop_attn=cfg.use_cross_loop_attn,
                use_plan_steer=cfg.use_ncm_plan_steer,
                n_hypotheses=cfg.ncm_hypotheses,
                use_sharp_loss=cfg.use_ncm_sharp_loss,
            )
        else:
            self.attn = RingGQA(
                cfg.n_rings,
                cfg.d_ring,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.n_layers,
                max_seq_len=cfg.max_seq_len,
                n_head_groups=cfg.n_head_groups,
                use_value_residual=cfg.use_value_residual,
                zero_init_vres=zero_init_gates,
                n_spin4_heads=cfg.n_spin4_heads,
                spin4_pos_mode=cfg.spin4_pos_mode,
                attn_gate_mode=cfg.attn_gate_mode,
                use_canon_b=cfg.use_canon_b,
                canon_kernel=cfg.canon_kernel,
                use_key_residual=cfg.use_key_residual,
                use_diff_attn=cfg.use_diff_attn,
                use_cross_loop_attn=cfg.use_cross_loop_attn,
                use_gaussian_lens=cfg.use_gaussian_lens,
                use_oca_freeslot=cfg.use_oca_freeslot,
                ncm_plan_dim=ncm_plan_dim,
                use_fp8=cfg.use_fp8,
            )
        self.alpha_attn = nn.Parameter(torch.zeros(1) if zero_init_gates else torch.ones(1))

        self.moe_res_q = BlockAttnResQuery(cfg.n_rings, cfg.d_ring)
        self.ln2 = RingRMSNorm(cfg.n_rings, cfg.d_ring, use_pin4=cfg.use_pin4_norm)
        if use_moe:
            self.moe: SparseQuatMoE | SharedQuatHub = SparseQuatMoE(
                cfg.n_rings,
                cfg.d_ring,
                cfg.k_hub,
                cfg.d_hub,
                cfg.n_experts,
                cfg.active_k,
                cfg.d_exp,
                cfg.n_layers,
                mlp_mode=cfg.mlp_mode,
                ncm_plan_dim=ncm_plan_dim,
                use_canon_d=cfg.use_canon_d,
                canon_kernel=cfg.canon_kernel,
                moe_gate_mode=cfg.moe_gate_mode,
                use_fp8=cfg.use_fp8,
            )
        else:
            self.moe = SharedQuatHub(
                cfg.n_rings,
                cfg.d_ring,
                cfg.k_hub,
                cfg.d_hub,
                cfg.n_layers,
                mlp_mode=cfg.mlp_mode,
                use_canon_d=cfg.use_canon_d,
                canon_kernel=cfg.canon_kernel,
                use_fp8=cfg.use_fp8,
            )
        self.alpha_moe = nn.Parameter(torch.zeros(1) if zero_init_gates else torch.ones(1))
        self.pre_add_rings = nn.ParameterList()
        self.pre_add_alphas = nn.ParameterList()

        self.canon_a: RingCanonConv1d | None = None
        self.canon_c: RingCanonConv1d | None = None
        self.skip_canon_a_on_convnext = bool(cfg.skip_canon_a_on_convnext)
        if cfg.use_canon_conv:
            self.attach_canon_conv_(
                kernel_size=cfg.canon_kernel,
                skip_canon_a=(self.skip_canon_a_on_convnext and self.attn_kind == "convnext"),
            )

        self.use_x0_residual = False
        if cfg.use_x0_residual:
            self.attach_x0_residual_()

        self.mhc: RingMHCMixer | None = None
        if cfg.use_mhc:
            self.attach_mhc_(dyn_dim=cfg.mhc_dyn_dim)

    def _attn_weight_dtype(self) -> torch.dtype:
        if isinstance(self.attn, RingGQA):
            return self.attn.head_groups[0].wqkv_rings[0].weight.dtype
        if isinstance(self.attn, RingNCMAttn):
            return self.attn.w_fold_rings[0].weight.dtype
        if isinstance(self.attn, RingConvNeXt1D):
            return self.attn.w_in_rings[0].weight.dtype
        return self.attn.w_qkv_rings[0].weight.dtype

    @torch.no_grad()
    def activate_inner_gates_(self) -> None:
        """Activate inner ring/group/hub/router gates (for newly inserted zero-shock depth layers)."""
        if isinstance(self.attn, RingGQA):
            for ga in self.attn.group_alphas:
                ga.fill_(1.0)
            for grp in self.attn.head_groups:
                assert isinstance(grp, _RingGQAGroup)
                for a in grp.alpha_in:
                    a.fill_(1.0)
                if grp.n_spin4_heads > 0:
                    grp.alpha_rot.fill_(0.25)
        elif isinstance(self.attn, RingConvNeXt1D):
            for a in self.attn.alpha_in:
                a.fill_(1.0)
            for eg in self.attn.extra_groups:
                assert isinstance(eg, _ConvNeXtGroup)
                eg.group_alpha.fill_(1.0)
                for a in eg.alpha_in:
                    a.fill_(1.0)
        else:
            for a in self.attn.alpha_in:
                a.fill_(1.0)
        hub = self.moe.shared_hub if isinstance(self.moe, SparseQuatMoE) else self.moe
        assert isinstance(hub, SharedQuatHub)
        for a in hub.in_alphas:
            a.fill_(1.0)
        for ca in hub.chunk_alphas:
            ca.fill_(1.0)
        if isinstance(self.moe, SparseQuatMoE):
            for rb in self.moe.router_beta:
                rb.fill_(4.0)

    def attach_canon_conv_(
        self,
        kernel_size: int = 4,
        *,
        skip_canon_a: bool = False,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> bool:
        """Attach zero-shock Canon-A (pre-attn) & Canon-C (pre-MoE) causal depthwise short-convs."""
        if self.canon_c is not None:
            return False
        dev = self.alpha_attn.device
        dt = self._attn_weight_dtype()
        attached_mods: list[RingCanonConv1d] = []
        if not skip_canon_a:
            self.canon_a = RingCanonConv1d(self.n_rings, self.d_ring, kernel_size=kernel_size).to(
                device=dev, dtype=dt
            )
            attached_mods.append(self.canon_a)
        self.canon_c = RingCanonConv1d(self.n_rings, self.d_ring, kernel_size=kernel_size).to(
            device=dev, dtype=dt
        )
        attached_mods.append(self.canon_c)
        # Keep conv_alpha & _one in FP32 for exact accumulation
        for ca_mod in attached_mods:
            for c_i in range(len(ca_mod.conv_alpha)):
                ca_mod.conv_alpha[c_i].data = ca_mod.conv_alpha[c_i].data.float()
            ca_mod._one = ca_mod._one.float()
        added: list[tuple[nn.Parameter, str]] = []
        for ca_mod in attached_mods:
            for conv in ca_mod.dwconv_rings:
                added.append((conv.weight, "adamw"))
            for a in ca_mod.conv_alpha:
                added.append((a, "gate"))
        register_new_params_in_optimizer(optimizer, added)
        return True

    def attach_x0_residual_(self, optimizer: torch.optim.Optimizer | None = None) -> bool:
        """Attach zero-shock per-ring `X_0` embedding residual anchors (`0.0` drift at init)."""
        if self.use_x0_residual:
            return False
        dev = self.alpha_attn.device
        self.x0_alphas = nn.ParameterList(
            [nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32)) for _ in range(self.n_rings)]
        )
        self.use_x0_residual = True
        register_new_params_in_optimizer(optimizer, [(a, "gate") for a in self.x0_alphas])
        return True

    def attach_mhc_(
        self,
        dyn_dim: int = 8,
        *,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> bool:
        """Attach zero-shock Sinkhorn-Knopp doubly-stochastic `mHC` cross-ring residual mixer."""
        if self.mhc is not None:
            return False
        dev = self.alpha_attn.device
        dt = self._attn_weight_dtype()
        mhc = RingMHCMixer(self.n_rings, self.d_ring, dyn_dim=dyn_dim).to(device=dev)
        for q_l in mhc.q_dyn_rings:
            q_l.to(dtype=dt)
        for k_l in mhc.k_dyn_rings:
            k_l.to(dtype=dt)
        self.mhc = mhc
        added: list[tuple[nn.Parameter, str]] = [
            (mhc.m_logits, "nodecay"),
            (mhc.mhc_alpha, "gate"),
            (mhc.mhc_dyn_alpha, "gate"),
        ]
        for q_l in mhc.q_dyn_rings:
            added.append((q_l.weight, "adamw"))
        for k_l in mhc.k_dyn_rings:
            added.append((k_l.weight, "adamw"))
        register_new_params_in_optimizer(optimizer, added)
        return True

    def grow_rings_(self, delta_c: int, optimizer: torch.optim.Optimizer | None = None) -> None:
        self.attn_res_q.grow_rings_(delta_c, optimizer=optimizer)
        self.ln1.grow_rings_(delta_c, optimizer=optimizer)
        self.attn.grow_rings_(delta_c, optimizer=optimizer)
        self.moe_res_q.grow_rings_(delta_c, optimizer=optimizer)
        self.ln2.grow_rings_(delta_c, optimizer=optimizer)
        self.moe.grow_rings_(delta_c, optimizer=optimizer)
        if self.canon_a is not None:
            self.canon_a.grow_rings_(delta_c, optimizer=optimizer)
        if self.canon_c is not None:
            self.canon_c.grow_rings_(delta_c, optimizer=optimizer)
        if self.use_x0_residual:
            dev = self.alpha_attn.device
            added: list[tuple[nn.Parameter, str]] = []
            for _ in range(delta_c):
                a = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
                self.x0_alphas.append(a)
                added.append((a, "gate"))
            register_new_params_in_optimizer(optimizer, added)
        if self.mhc is not None:
            self.mhc.grow_rings_(delta_c, optimizer=optimizer)
        self.n_rings += delta_c

    def forward(
        self,
        partial: torch.Tensor,
        block_hist: list[torch.Tensor],
        v0_list: list[torch.Tensor] | None = None,
        attn_res_q_ov: BlockAttnResQuery | None = None,
        moe_res_q_ov: BlockAttnResQuery | None = None,
        attn_scale_ov: torch.Tensor | None = None,
        moe_scale_ov: torch.Tensor | None = None,
        loop_router_bias_ov: torch.Tensor | None = None,
        accum_moe_counts: bool = False,
        block_mask: Any = None,
        x0: torch.Tensor | None = None,
        x0_scale: float = 1.0,
        k0_list: list[torch.Tensor] | None = None,
        prev_qk: tuple[torch.Tensor, torch.Tensor] | None = None,
        c_plan: torch.Tensor | None = None,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        is_causal: bool = True,
        attn_mask: torch.Tensor | None = None,
        loop_pass_idx: int = 0,
        return_aux: bool = False,
        return_ncm_loss: bool = False,
        return_c_plan: bool = False,
    ) -> Any:
        if len(self.pre_add_rings) > 0:
            bias = (
                torch.cat([r * a for r, a in zip(self.pre_add_rings, self.pre_add_alphas, strict=False)], dim=0)
                .to(partial.dtype)
                .view(1, 1, -1)
            )
            partial = partial + bias

        if self.use_x0_residual and x0 is not None:
            x0_delta = _scale_by_ring_alphas(x0, self.x0_alphas, self.d_ring).to(partial.dtype)
            partial = partial + (x0_delta * x0_scale if x0_scale != 1.0 else x0_delta)

        q_a = self.attn_res_q if attn_res_q_ov is None else attn_res_q_ov
        q_m = self.moe_res_q if moe_res_q_ov is None else moe_res_q_ov

        h_in = q_a([*block_hist, partial])
        x_ln1 = self.ln1(h_in)
        if self.canon_a is not None:
            x_ln1 = self.canon_a(x_ln1)
        k_raws: list[torch.Tensor] = []
        cur_qk: tuple[torch.Tensor, torch.Tensor] | None = None
        ncm_loss: torch.Tensor | None = None
        cur_c_plan: torch.Tensor | None = c_plan
        if isinstance(self.attn, RingNCMAttn) and (return_ncm_loss or return_c_plan):
            attn_res = self.attn(
                x_ln1,
                v0_list=v0_list,
                block_mask=block_mask,
                k0_list=k0_list,
                prev_qk=prev_qk,
                c_plan=c_plan,
                return_aux=return_aux,
                return_ncm_loss=return_ncm_loss,
                return_c_plan=return_c_plan,
            )
            attn_y = attn_res[0]
            v_raws = attn_res[1]
            idx_r = 2
            if return_aux:
                k_raws = attn_res[idx_r]
                cur_qk = attn_res[idx_r + 1]
                idx_r += 2
            if return_ncm_loss:
                ncm_loss = attn_res[idx_r]
                idx_r += 1
            if return_c_plan:
                cur_c_plan = attn_res[idx_r]
        elif return_aux:
            extra_kw: dict[str, Any] = {}
            if isinstance(self.attn, RingGQA):
                extra_kw["rope_cos_sin"] = rope_cos_sin
                extra_kw["is_causal"] = is_causal
                extra_kw["attn_mask"] = attn_mask
            elif isinstance(self.attn, RingConvNeXt1D):
                extra_kw["loop_pass_idx"] = loop_pass_idx
            attn_y, v_raws, k_raws, cur_qk = self.attn(
                x_ln1,
                v0_list=v0_list,
                block_mask=block_mask,
                k0_list=k0_list,
                prev_qk=prev_qk,
                c_plan=c_plan,
                return_aux=True,
                **extra_kw,
            )
        else:
            extra_kw = {}
            if isinstance(self.attn, RingGQA):
                extra_kw["rope_cos_sin"] = rope_cos_sin
                extra_kw["is_causal"] = is_causal
                extra_kw["attn_mask"] = attn_mask
            elif isinstance(self.attn, RingConvNeXt1D):
                extra_kw["loop_pass_idx"] = loop_pass_idx
            attn_y, v_raws = self.attn(
                x_ln1,
                v0_list=v0_list,
                block_mask=block_mask,
                k0_list=k0_list,
                prev_qk=prev_qk,
                c_plan=c_plan,
                **extra_kw,
            )
        a_mult = self.alpha_attn.to(partial.dtype)
        if attn_scale_ov is not None:
            a_mult = a_mult * attn_scale_ov.to(partial.dtype)
        partial = partial + attn_y * a_mult

        h_in2 = q_m([*block_hist, partial])
        x_ln2 = self.ln2(h_in2)
        if self.canon_c is not None:
            x_ln2 = self.canon_c(x_ln2)
        if isinstance(self.moe, SparseQuatMoE):
            moe_y = self.moe(
                x_ln2,
                accum_counts=accum_moe_counts,
                c_plan=cur_c_plan,
                loop_router_bias=loop_router_bias_ov,
            )
        else:
            moe_y = self.moe(x_ln2)
        m_mult = self.alpha_moe.to(partial.dtype)
        if moe_scale_ov is not None:
            m_mult = m_mult * moe_scale_ov.to(partial.dtype)
        partial = partial + moe_y * m_mult

        if self.mhc is not None:
            partial = self.mhc(partial)
        if return_c_plan:
            if return_ncm_loss:
                if return_aux:
                    return partial, v_raws, k_raws, cur_qk, ncm_loss, cur_c_plan
                return partial, v_raws, ncm_loss, cur_c_plan
            if return_aux:
                return partial, v_raws, k_raws, cur_qk, cur_c_plan
            return partial, v_raws, cur_c_plan
        if return_ncm_loss:
            if return_aux:
                return partial, v_raws, k_raws, cur_qk, ncm_loss
            return partial, v_raws, ncm_loss
        if return_aux:
            return partial, v_raws, k_raws, cur_qk
        return partial, v_raws


class LoopPassAdapter(nn.Module):
    """Per-pass BlockAttnRes queries, step bias, residual contraction scales & optional MoE router bias."""

    def __init__(self, n_core: int, n_rings: int, d_ring: int, n_experts: int = 0) -> None:
        super().__init__()
        self.n_core = n_core
        self.n_rings = n_rings
        self.d_ring = d_ring
        self.n_experts = int(n_experts)
        self.step_emb_rings = nn.ParameterList(
            [nn.Parameter(torch.randn(d_ring, dtype=torch.float32) * 0.01) for _ in range(n_rings)]
        )
        self.step_emb_alphas = nn.ParameterList(
            [nn.Parameter(torch.ones(1) if c == 0 else torch.zeros(1)) for c in range(n_rings)]
        )
        self.attn_res_qs = nn.ModuleList([BlockAttnResQuery(n_rings, d_ring) for _ in range(n_core)])
        self.moe_res_qs = nn.ModuleList([BlockAttnResQuery(n_rings, d_ring) for _ in range(n_core)])
        self.attn_scales = nn.ParameterList([nn.Parameter(torch.ones(1)) for _ in range(n_core)])
        self.moe_scales = nn.ParameterList([nn.Parameter(torch.ones(1)) for _ in range(n_core)])
        self.alpha_loop_router_biases = nn.ParameterList(
            [nn.Parameter(torch.zeros(self.n_experts, dtype=torch.float32)) for _ in range(n_core)]
            if self.n_experts > 0
            else []
        )

    def attach_loop_moe_bias_(
        self, n_experts: int, *, optimizer: torch.optim.Optimizer | None = None
    ) -> bool:
        if len(self.alpha_loop_router_biases) > 0 or int(n_experts) <= 0:
            return False
        dev = self.step_emb_rings[0].device
        self.n_experts = int(n_experts)
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(self.n_core):
            b = nn.Parameter(torch.zeros(self.n_experts, device=dev, dtype=torch.float32))
            self.alpha_loop_router_biases.append(b)
            added.append((b, "gate"))
        register_new_params_in_optimizer(optimizer, added)
        return True

    def add_experts_(
        self, n_new: int, *, optimizer: torch.optim.Optimizer | None = None
    ) -> None:
        n_add = int(n_new)
        if n_add <= 0 or len(self.alpha_loop_router_biases) == 0:
            return
        dev = self.step_emb_rings[0].device
        for i in range(len(self.alpha_loop_router_biases)):
            old_b = self.alpha_loop_router_biases[i]
            new_b = nn.Parameter(
                torch.cat((old_b.data, torch.zeros(n_add, device=dev, dtype=torch.float32)), dim=0)
            )
            self.alpha_loop_router_biases[i] = new_b
            replace_param_in_optimizer(
                optimizer,
                old_b,
                new_b,
                lambda v, _n=n_add: torch.cat((v, torch.zeros(_n, device=v.device, dtype=v.dtype)), dim=0),
            )
        self.n_experts += n_add

    @torch.no_grad()
    def split_experts_(self, factor: int) -> None:
        f = int(factor)
        if f <= 1 or len(self.alpha_loop_router_biases) == 0:
            return
        for i in range(len(self.alpha_loop_router_biases)):
            old_b = self.alpha_loop_router_biases[i]
            self.alpha_loop_router_biases[i] = nn.Parameter(
                old_b.data.repeat_interleave(f, dim=0).contiguous()
            )
        self.n_experts *= f

    def grow_layers_(
        self, delta_layers: int, optimizer: torch.optim.Optimizer | None = None
    ) -> None:
        dev = self.step_emb_rings[0].device
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(int(delta_layers)):
            qa = BlockAttnResQuery(self.n_rings, self.d_ring).to(device=dev)
            qm = BlockAttnResQuery(self.n_rings, self.d_ring).to(device=dev)
            sa = nn.Parameter(torch.ones(1, device=dev, dtype=torch.float32))
            sm = nn.Parameter(torch.ones(1, device=dev, dtype=torch.float32))
            self.attn_res_qs.append(qa)
            self.moe_res_qs.append(qm)
            self.attn_scales.append(sa)
            self.moe_scales.append(sm)
            for nm, p in list(qa.named_parameters()) + list(qm.named_parameters()):
                added.append((p, "gate" if "gamma_" in nm else "nodecay"))
            added.extend([(sa, "gate"), (sm, "gate")])
            if self.n_experts > 0:
                rb = nn.Parameter(torch.zeros(self.n_experts, device=dev, dtype=torch.float32))
                self.alpha_loop_router_biases.append(rb)
                added.append((rb, "gate"))
        self.n_core += int(delta_layers)
        register_new_params_in_optimizer(optimizer, added)

    def grow_rings_(self, delta_c: int, optimizer: torch.optim.Optimizer | None = None) -> None:
        dev = self.step_emb_rings[0].device
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(delta_c):
            se = nn.Parameter(torch.randn(self.d_ring, device=dev, dtype=torch.float32) * 0.01)
            sa = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
            self.step_emb_rings.append(se)
            self.step_emb_alphas.append(sa)
            added.extend([(se, "nodecay"), (sa, "gate")])
        for q in self.attn_res_qs:
            q.grow_rings_(delta_c, optimizer=optimizer)
        for q in self.moe_res_qs:
            q.grow_rings_(delta_c, optimizer=optimizer)
        self.n_rings += delta_c
        register_new_params_in_optimizer(optimizer, added)

    def step_bias(self, dtype: torch.dtype) -> torch.Tensor:
        if self.n_rings == 1:
            return (self.step_emb_rings[0] * self.step_emb_alphas[0]).to(dtype).view(1, 1, -1)
        return (
            torch.cat([r * a for r, a in zip(self.step_emb_rings, self.step_emb_alphas, strict=False)], dim=0)
            .to(dtype)
            .view(1, 1, -1)
        )

    @torch.no_grad()
    def is_untrained(self) -> bool:
        for s in self.attn_scales:
            if float((s - 1.0).abs().max().item()) > 0.0:
                return False
        for s in self.moe_scales:
            if float((s - 1.0).abs().max().item()) > 0.0:
                return False
        if len(self.step_emb_alphas) > 0 and float((self.step_emb_alphas[0] - 1.0).abs().max().item()) > 0.0:
            return False
        for q in self.attn_res_qs:
            if float(q.q_rings[0].abs().max().item()) > 0.0:
                return False
        return all(float(q.q_rings[0].abs().max().item()) <= 0.0 for q in self.moe_res_qs)


class LoopPreludeInjector(nn.Module):
    """Huginn-style zero-shock ring-isolated contextualized Preamble re-injector for loop passes `r >= 1`.

    Pre-computes `p_val` and `p_gate` from `e_pre` ONCE before the loop, then at each loop pass
    `r >= 1` adds `alpha_pre[r] * sigmoid(W_h(norm(h_r)) + p_gate) * p_val` with `alpha_pre = 0`
    at init (exact `0.000e+00` Step-0 drift on pretrained checkpoints).
    """

    def __init__(self, n_rings: int, d_ring: int, max_loops: int, *, use_fp8: bool = False) -> None:
        super().__init__()
        self.n_rings = int(n_rings)
        self.d_ring = int(d_ring)
        self.max_loops = max(1, int(max_loops))
        self.use_fp8 = bool(use_fp8)
        self.pre_norm = RingRMSNorm(self.n_rings, self.d_ring)
        self.h_norm = RingRMSNorm(self.n_rings, self.d_ring)
        self.w_pre_val = nn.ModuleList()
        self.w_pre_gate = nn.ModuleList()
        self.w_h_gate = nn.ModuleList()
        for _ in range(self.n_rings):
            wv = nn.Linear(self.d_ring, self.d_ring, bias=False)
            wg = nn.Linear(self.d_ring, self.d_ring, bias=False)
            wh = nn.Linear(self.d_ring, self.d_ring, bias=False)
            nn.init.normal_(wv.weight, std=1.0 / math.sqrt(float(self.d_ring)))
            nn.init.normal_(wg.weight, std=0.02)
            nn.init.normal_(wh.weight, std=0.02)
            self.w_pre_val.append(wv)
            self.w_pre_gate.append(wg)
            self.w_h_gate.append(wh)
        # Named with `alpha_` so BatchedMuonAdamW routes them to the high-LR no-decay gate group
        self.alpha_pre_loops = nn.ModuleList(
            [
                nn.ParameterList(
                    [nn.Parameter(torch.zeros(1, dtype=torch.float32)) for _ in range(self.n_rings)]
                )
                for _ in range(self.max_loops)
            ]
        )

    def grow_rings_(
        self, delta_c: int, optimizer: torch.optim.Optimizer | None = None
    ) -> list[tuple[nn.Parameter, str]]:
        dev = self.pre_norm.ring_weights[0].device
        dt = self.w_pre_val[0].weight.dtype
        self.pre_norm.grow_rings_(delta_c, optimizer=optimizer)
        self.h_norm.grow_rings_(delta_c, optimizer=optimizer)
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(delta_c):
            wv = nn.Linear(self.d_ring, self.d_ring, bias=False).to(device=dev, dtype=dt)
            wg = nn.Linear(self.d_ring, self.d_ring, bias=False).to(device=dev, dtype=dt)
            wh = nn.Linear(self.d_ring, self.d_ring, bias=False).to(device=dev, dtype=dt)
            nn.init.normal_(wv.weight, std=1.0 / math.sqrt(float(self.d_ring)))
            nn.init.normal_(wg.weight, std=0.02)
            nn.init.normal_(wh.weight, std=0.02)
            self.w_pre_val.append(wv)
            self.w_pre_gate.append(wg)
            self.w_h_gate.append(wh)
            added.extend([(wv.weight, "muon"), (wg.weight, "muon"), (wh.weight, "muon")])
            for r_alphas in self.alpha_pre_loops:
                a = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
                r_alphas.append(a)
                added.append((a, "gate"))
        self.n_rings += int(delta_c)
        register_new_params_in_optimizer(optimizer, added)
        return added

    def prepare_prelude(self, e_pre: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pn = self.pre_norm(e_pre)
        b_sz, t_len, _ = pn.shape
        pn_r = pn.view(b_sz, t_len, self.n_rings, self.d_ring)
        vals = [linear_op(pn_r[:, :, c, :], self.w_pre_val[c].weight, use_fp8=self.use_fp8) for c in range(self.n_rings)]
        gates = [linear_op(pn_r[:, :, c, :], self.w_pre_gate[c].weight, use_fp8=self.use_fp8) for c in range(self.n_rings)]
        return torch.cat(vals, dim=-1), torch.cat(gates, dim=-1)

    def inject(
        self,
        h: torch.Tensor,
        p_val: torch.Tensor,
        p_gate: torch.Tensor,
        ad_idx: int,
        scale: float = 1.0,
    ) -> torch.Tensor:
        hn = self.h_norm(h)
        b_sz, t_len, _ = hn.shape
        hn_r = hn.view(b_sz, t_len, self.n_rings, self.d_ring)
        h_gate = torch.cat(
            [linear_op(hn_r[:, :, c, :], self.w_h_gate[c].weight, use_fp8=self.use_fp8) for c in range(self.n_rings)],
            dim=-1,
        )
        delta = torch.sigmoid(h_gate + p_gate) * p_val
        r_idx = min(int(ad_idx), len(self.alpha_pre_loops) - 1)
        scaled = _scale_by_ring_alphas(delta, self.alpha_pre_loops[r_idx], self.d_ring)
        if scale != 1.0:
            scaled = scaled * float(scale)
        return h + scaled.to(h.dtype)


class OuroExitGate(nn.Module):
    """Ouro-style zero-shock per-token loop exit logit head (`[B, T, d_model] -> [B, T]`)."""

    def __init__(self, n_rings: int, d_ring: int, max_loops: int) -> None:
        super().__init__()
        self.n_rings = int(n_rings)
        self.d_ring = int(d_ring)
        self.max_loops = max(1, int(max_loops))
        self.norm = RingRMSNorm(self.n_rings, self.d_ring)
        # Zero-initialized so Step-0 exit distribution starts uniform across candidate depths
        self.alpha_exit_proj = nn.ModuleList()
        for _ in range(self.n_rings):
            lin = nn.Linear(self.d_ring, 1, bias=False)
            nn.init.zeros_(lin.weight)
            self.alpha_exit_proj.append(lin)
        self.alpha_exit_bias = nn.Parameter(torch.zeros(self.max_loops, dtype=torch.float32))

    def grow_rings_(
        self, delta_c: int, optimizer: torch.optim.Optimizer | None = None
    ) -> list[tuple[nn.Parameter, str]]:
        dev = self.norm.ring_weights[0].device
        dt = self.alpha_exit_proj[0].weight.dtype
        self.norm.grow_rings_(delta_c, optimizer=optimizer)
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(delta_c):
            lin = nn.Linear(self.d_ring, 1, bias=False).to(device=dev, dtype=dt)
            nn.init.zeros_(lin.weight)
            self.alpha_exit_proj.append(lin)
            added.append((lin.weight, "gate"))
        self.n_rings += int(delta_c)
        register_new_params_in_optimizer(optimizer, added)
        return added

    def forward(self, h: torch.Tensor, loop_idx: int) -> torch.Tensor:
        hn = self.norm(h).float()
        b_sz, t_len, _ = hn.shape
        hn_r = hn.view(b_sz, t_len, self.n_rings, self.d_ring)
        acc = F.linear(hn_r[:, :, 0, :], self.alpha_exit_proj[0].weight.float()).squeeze(-1)
        for c in range(1, self.n_rings):
            acc = acc + F.linear(hn_r[:, :, c, :], self.alpha_exit_proj[c].weight.float()).squeeze(-1)
        b_idx = min(int(loop_idx), self.alpha_exit_bias.numel() - 1)
        return acc + self.alpha_exit_bias[b_idx]


class RingHourglassBridge(nn.Module):
    """Strictly causal 1D Hierarchical Hourglass bridge for Looped Core (`T -> M = ceil(T/P) -> T`).

    Eliminates flat token-resolution Core FLOP waste (arXiv:2612.37755 Table 6) while preserving:
      1. **Exact `0.000e+00` autoregressive causality & right-pad invariance:** Every coarse vector
         `c_in[:, b]` serving tokens `t in [b*P, b*P + P - 1]` is pooled strictly from completed
         block `b - 1` (`tokens < b*P <= t`), with learned `c_bos` at `b = 0`.
      2. **Exact EOD document isolation:** When `doc_ids` are supplied, earlier-doc tokens inside a
         straddling `P`-token block are masked out before pooling so coarse states never cross EOD.
      3. **Token-conditioned gated upsampling:** Each token `t` uses its own full-res Preamble state
         `h_pre[:, t]` + intra-block offset embedding `off[t % P]` to gate the upsampled Core state.
      4. **100% ring-factored exact `0.000e+00` Step-0 `grow_width_` parity.**
    """

    def __init__(
        self,
        n_rings: int,
        d_ring: int,
        stride: int = 2,
        *,
        use_fp8: bool = False,
    ) -> None:
        super().__init__()
        if int(stride) < 2:
            raise ValueError(f"RingHourglassBridge requires stride >= 2, got {stride}")
        self.n_rings = int(n_rings)
        self.d_ring = int(d_ring)
        self.stride = int(stride)
        self.use_fp8 = bool(use_fp8)

        self.down_norm = RingRMSNorm(self.n_rings, self.d_ring)
        self.up_norm = RingRMSNorm(self.n_rings, self.d_ring)

        self.pool_q_rings = nn.ModuleList()
        self.alpha_pool = nn.ParameterList()
        self.c_bos_rings = nn.ParameterList()
        self.alpha_cbos = nn.ParameterList()
        self.w_fuse_rings = nn.ModuleList()
        self.off_emb_rings = nn.ParameterList()
        self.alpha_hg_up = nn.ParameterList()

        for c in range(self.n_rings):
            pq = nn.Linear(self.d_ring, 1, bias=False)
            nn.init.normal_(pq.weight, std=0.02)
            self.pool_q_rings.append(pq)
            self.alpha_pool.append(nn.Parameter(torch.ones(1) if c == 0 else torch.zeros(1)))

            cb = nn.Parameter(torch.randn(self.d_ring, dtype=torch.float32) * 0.02)
            self.c_bos_rings.append(cb)
            self.alpha_cbos.append(nn.Parameter(torch.ones(1) if c == 0 else torch.zeros(1)))

            wf = nn.Linear(self.d_ring, self.d_ring, bias=False)
            nn.init.normal_(wf.weight, std=0.02)
            self.w_fuse_rings.append(wf)
            self.off_emb_rings.append(
                nn.Parameter(torch.zeros((self.stride, self.d_ring), dtype=torch.float32))
            )
            self.alpha_hg_up.append(nn.Parameter(torch.ones(1) if c == 0 else torch.zeros(1)))

    @torch.no_grad()
    def activate_all_rings_(self) -> None:
        for c in range(self.n_rings):
            self.alpha_pool[c].fill_(1.0)
            self.alpha_cbos[c].fill_(1.0)
            self.alpha_hg_up[c].fill_(1.0)

    def grow_rings_(
        self, delta_c: int, optimizer: torch.optim.Optimizer | None = None
    ) -> list[tuple[nn.Parameter, str]]:
        dev = self.down_norm.ring_weights[0].device
        dt = self.w_fuse_rings[0].weight.dtype
        self.down_norm.grow_rings_(delta_c, optimizer=optimizer)
        self.up_norm.grow_rings_(delta_c, optimizer=optimizer)
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(int(delta_c)):
            pq = nn.Linear(self.d_ring, 1, bias=False).to(device=dev, dtype=dt)
            nn.init.normal_(pq.weight, std=0.02)
            ap = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
            cb = nn.Parameter(torch.randn(self.d_ring, device=dev, dtype=torch.float32) * 0.02)
            acb = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
            wf = nn.Linear(self.d_ring, self.d_ring, bias=False).to(device=dev, dtype=dt)
            nn.init.normal_(wf.weight, std=0.02)
            oe = nn.Parameter(torch.zeros((self.stride, self.d_ring), device=dev, dtype=torch.float32))
            aup = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
            self.pool_q_rings.append(pq)
            self.alpha_pool.append(ap)
            self.c_bos_rings.append(cb)
            self.alpha_cbos.append(acb)
            self.w_fuse_rings.append(wf)
            self.off_emb_rings.append(oe)
            self.alpha_hg_up.append(aup)
            added.extend(
                [
                    (pq.weight, "adamw"),
                    (ap, "gate"),
                    (cb, "nodecay"),
                    (acb, "gate"),
                    (wf.weight, "muon"),
                    (oe, "nodecay"),
                    (aup, "gate"),
                ]
            )
        self.n_rings += int(delta_c)
        register_new_params_in_optimizer(optimizer, added)
        return added

    def downsample(
        self,
        h_pre: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Strictly causal `C_bos`-shifted pooling `[B, T, D] -> [B, ceil(T/P), D]`."""
        b_sz, t_len, d_model = h_pre.shape
        p_s = self.stride
        dt = h_pre.dtype

        hp_n = self.down_norm(h_pre)
        hp_r = hp_n.view(b_sz, t_len, self.n_rings, self.d_ring)
        scores = (
            F.linear(hp_r[:, :, 0, :], self.pool_q_rings[0].weight.to(hp_r.dtype)).squeeze(-1).float()
            * self.alpha_pool[0].float()
        )
        for c in range(1, self.n_rings):
            scores = scores + (
                F.linear(hp_r[:, :, c, :], self.pool_q_rings[c].weight.to(hp_r.dtype)).squeeze(-1).float()
                * self.alpha_pool[c].float()
            )

        pad = (p_s - (t_len % p_s)) % p_s
        t_pad = t_len + pad
        m_len = t_pad // p_s
        if pad > 0:
            h_pad = F.pad(h_pre, (0, 0, 0, pad))
            s_pad = F.pad(scores, (0, pad), value=-1e4)
        else:
            h_pad = h_pre
            s_pad = scores

        s_blk = s_pad.view(b_sz, m_len, p_s)
        if doc_ids is not None:
            d_pad = F.pad(doc_ids, (0, pad), value=-2) if pad > 0 else doc_ids
            d_blk = d_pad.view(b_sz, m_len, p_s)
            # Match the document active at the END of each P-token block (last position is always valid on non-pad blocks)
            end_doc = d_blk[:, :, -1:].expand_as(d_blk)
            s_blk = s_blk.masked_fill(d_blk != end_doc, -1e4)

        w_blk = F.softmax(s_blk, dim=-1).to(dt)
        c_blk = (w_blk.unsqueeze(-1) * h_pad.view(b_sz, m_len, p_s, d_model)).sum(dim=2).to(dt)

        if self.n_rings == 1:
            c_bos = (self.c_bos_rings[0] * self.alpha_cbos[0]).to(dt)
        else:
            c_bos = torch.cat(
                [cb * a for cb, a in zip(self.c_bos_rings, self.alpha_cbos, strict=True)], dim=0
            ).to(dt)
        c_bos_exp = c_bos.view(1, 1, d_model).expand(b_sz, 1, d_model)
        if m_len <= 1:
            return c_bos_exp
        return torch.cat((c_bos_exp, c_blk[:, :-1, :]), dim=1).to(dt)

    def upsample(self, core_out: torch.Tensor, h_pre: torch.Tensor) -> torch.Tensor:
        """Token-conditioned gated upsampling `[B, M, D] + [B, T, D] -> [B, T, D]`."""
        b_sz, t_len, d_model = h_pre.shape
        p_s = self.stride
        dt = h_pre.dtype

        z_tok = self.up_norm(core_out).repeat_interleave(p_s, dim=1)[:, :t_len, :]
        hp_n = self.down_norm(h_pre)
        z_r = z_tok.view(b_sz, t_len, self.n_rings, self.d_ring)
        hp_r = hp_n.view(b_sz, t_len, self.n_rings, self.d_ring)
        pos_mod = torch.arange(t_len, device=h_pre.device) % p_s

        parts: list[torch.Tensor] = []
        for c in range(self.n_rings):
            gate_in = linear_op(hp_r[:, :, c, :], self.w_fuse_rings[c].weight, use_fp8=self.use_fp8)
            off_c = self.off_emb_rings[c].index_select(0, pos_mod).to(gate_in.dtype).unsqueeze(0)
            gate = (2.0 * torch.sigmoid((gate_in + off_c).float())).to(dt)
            delta_c = (gate * z_r[:, :, c, :]) * self.alpha_hg_up[c].to(dt)
            parts.append(delta_c)
        delta = parts[0] if self.n_rings == 1 else torch.cat(parts, dim=-1)
        return (h_pre + delta.view(b_sz, t_len, d_model)).to(dt)


class SeedV0Model(nn.Module):
    """OSAI Labs Model 1 Seed-v0: Ring-Factored Looped QuatGP MoE + Separable Engrams."""

    def __init__(
        self,
        cfg: SeedV0Config,
        budget: SeedV0Budget | None = None,
        engram_specs: Sequence[EngramBankSpec] | None = None,
    ) -> None:
        super().__init__()
        self.cfg = copy.deepcopy(cfg)
        self.budget = budget or SeedV0Budget()
        self.vocab_size = cfg.vocab_size

        self.tok_emb_rings = nn.ModuleList()
        self.emb_up_v = nn.ModuleList()
        self.emb_v_alphas = nn.ParameterList()
        self.head_down_v = nn.ModuleList()
        self.head_v_alphas = nn.ParameterList()
        self.head_alphas = nn.ParameterList(
            [nn.Parameter(torch.ones(1) if c == 0 else torch.zeros(1)) for c in range(cfg.n_rings)]
        )
        self.lm_head_rings = nn.ModuleList()

        for v in range(cfg.n_vocab_rings):
            te = nn.Embedding(cfg.vocab_size, cfg.d_vocab)
            nn.init.normal_(te.weight, std=0.02)
            self.tok_emb_rings.append(te)

            eu_c = nn.ModuleList()
            hd_c = nn.ModuleList()
            for _ in range(cfg.n_rings):
                eu = nn.Linear(cfg.d_vocab, cfg.d_ring, bias=False)
                hd = nn.Linear(cfg.d_ring, cfg.d_vocab, bias=False)
                nn.init.normal_(eu.weight, std=1.0 / math.sqrt(float(cfg.d_vocab)))
                nn.init.normal_(hd.weight, std=1.0 / math.sqrt(float(cfg.d_ring)))
                eu_c.append(eu)
                hd_c.append(hd)
            self.emb_up_v.append(eu_c)
            self.head_down_v.append(hd_c)
            self.emb_v_alphas.append(nn.Parameter(torch.ones(1) if v == 0 else torch.zeros(1)))
            self.head_v_alphas.append(nn.Parameter(torch.ones(1) if v == 0 else torch.zeros(1)))

            lm = nn.Linear(cfg.d_vocab, cfg.vocab_size, bias=False)
            nn.init.normal_(lm.weight, std=0.02)
            self.lm_head_rings.append(lm)

        def _resolve_attn_kind(blk_idx: int, in_blk_idx: int, blk_len: int, global_li: int) -> str:
            pat = str(cfg.attn_pattern)
            if pat == "gqa":
                return "gqa"
            if pat == "all_spin_delta":
                return "spin_delta"
            if pat == "all_ncm":
                return "ncm"
            if pat == "hybrid_3_1":
                if cfg.n_core > 0:
                    # Core(4): [SpinDelta, SpinDelta, SpinDelta, OSAI-Softmax]; Preamble/Coda: OSAI-Softmax
                    return "spin_delta" if (blk_idx == 1 and in_blk_idx < blk_len - 1) else "gqa"
                return "spin_delta" if ((global_li + 1) % 4 != 0) else "gqa"
            if pat == "ncm_3_1":
                if cfg.n_core > 0:
                    # Core(4): [NCM, NCM, NCM, OSAI-Softmax]; Preamble/Coda: OSAI-Softmax
                    return "ncm" if (blk_idx == 1 and in_blk_idx < blk_len - 1) else "gqa"
                return "ncm" if ((global_li + 1) % 4 != 0) else "gqa"
            if pat == "ncm_spin_delta":
                if cfg.n_core > 0:
                    # Unified Field Core(4): [SpinDelta, NCM, SpinDelta, Gaussian/OSAI-Softmax]
                    if blk_idx != 1:
                        return "gqa"
                    if in_blk_idx == blk_len - 1:
                        return "gqa"
                    return "ncm" if (in_blk_idx % 2 == 1) else "spin_delta"
                rem = global_li % 4
                return "gqa" if rem == 3 else ("ncm" if rem == 1 else "spin_delta")
            if pat == "ncm_spin_211":
                if cfg.n_core > 0:
                    # Apex 2:1:1 Core(4): [NCM, SpinDelta, NCM, Gaussian/OSAI-Softmax]
                    if blk_idx != 1:
                        return "gqa"
                    if in_blk_idx == blk_len - 1:
                        return "gqa"
                    return "spin_delta" if (in_blk_idx % 2 == 1) else "ncm"
                rem = global_li % 4
                return "gqa" if rem == 3 else ("spin_delta" if rem == 1 else "ncm")
            if pat == "convnext_3_1":
                if cfg.n_core > 0:
                    # EXP-0013 Looped 3:1 ConvNeXt-1D + OCA-v1 Hybrid:
                    # Core(4): [ConvNeXt1D, ConvNeXt1D, ConvNeXt1D, OSAI-Softmax+OCA-v1];
                    # Preamble/Coda: OSAI-Softmax+OCA-v1
                    return "convnext" if (blk_idx == 1 and in_blk_idx < blk_len - 1) else "gqa"
                return "convnext" if ((global_li + 1) % 4 != 0) else "gqa"
            raise ValueError(
                f"Unsupported attn_pattern={pat!r}; expected one of "
                "'gqa', 'hybrid_3_1', 'all_spin_delta', 'ncm_3_1', 'all_ncm', "
                "'ncm_spin_delta', 'ncm_spin_211', 'convnext_3_1'"
            )

        self.block_layers = nn.ModuleList()
        self.loop_adapters = nn.ModuleList()
        if cfg.n_core > 0:
            self.cfg.n_layers = cfg.n_preamble + cfg.n_loops * cfg.n_core + cfg.n_coda
            li = 0
            for bi, cnt in enumerate((cfg.n_preamble, cfg.n_core, cfg.n_coda)):
                bl = nn.ModuleList()
                for local_i in range(cnt):
                    use_moe = (cfg.moe_every > 0) and ((li + 1) % cfg.moe_every == 0)
                    ak = _resolve_attn_kind(bi, local_i, cnt, li)
                    bl.append(SeedV0Layer(self.cfg, use_moe=use_moe, zero_init_gates=False, attn_kind=ak))
                    li += 1
                self.block_layers.append(bl)
            for _ in range(max(cfg.max_loop_adapters, cfg.n_loops)):
                self.loop_adapters.append(
                    LoopPassAdapter(
                        cfg.n_core,
                        cfg.n_rings,
                        cfg.d_ring,
                        n_experts=(cfg.n_experts if cfg.use_loop_moe_bias else 0),
                    )
                )
        else:
            n_blk = max(1, min(cfg.n_blocks, cfg.n_layers))
            base_per, rem = divmod(cfg.n_layers, n_blk)
            li = 0
            for b in range(n_blk):
                bl = nn.ModuleList()
                cnt = base_per + (1 if b < rem else 0)
                for local_i in range(cnt):
                    use_moe = (cfg.moe_every > 0) and ((li + 1) % cfg.moe_every == 0)
                    ak = _resolve_attn_kind(b, local_i, cnt, li)
                    bl.append(SeedV0Layer(cfg, use_moe=use_moe, zero_init_gates=False, attn_kind=ak))
                    li += 1
                self.block_layers.append(bl)

        self.final_norm = RingRMSNorm(cfg.n_rings, cfg.d_ring)
        self.ln_head = RingRMSNorm(cfg.n_vocab_rings, cfg.d_vocab)
        self.engram_banks = nn.ModuleList()
        if engram_specs:
            n_sites = max(1, len(cfg.engram_sites))
            for sp in engram_specs:
                self.engram_banks.append(EngramBank(sp, cfg.n_rings, cfg.d_ring, n_sites=n_sites))
        self.register_buffer("_engram_drop_probs", torch.empty(0, dtype=torch.float32), persistent=False)
        self.register_buffer("_engram_inv_keep", torch.empty(0, dtype=torch.float32), persistent=False)
        self._sync_engram_drop_buffers_()

        # Separable Ring-Isolated Per-Layer Embeddings (attached zero-shock via attach_ple_bank_)
        self.ple_bank: PerLayerEmbeddingBank | None = None
        if cfg.use_backout:
            self.backout_alphas = nn.ParameterList(
                [nn.Parameter(torch.zeros(1, dtype=torch.float32)) for _ in range(cfg.n_rings)]
            )
        self.loop_prelude: LoopPreludeInjector | None = (
            LoopPreludeInjector(
                cfg.n_rings, cfg.d_ring, max(cfg.max_loop_adapters, cfg.n_loops), use_fp8=cfg.use_fp8
            )
            if (cfg.use_loop_prelude and cfg.n_core > 0)
            else None
        )
        self.ouro_exit_gate: OuroExitGate | None = (
            OuroExitGate(cfg.n_rings, cfg.d_ring, max(cfg.max_loop_adapters, cfg.n_loops))
            if (cfg.use_ouro_exit and cfg.n_core > 0)
            else None
        )
        self.core_hourglass: RingHourglassBridge | None = (
            RingHourglassBridge(
                cfg.n_rings,
                cfg.d_ring,
                stride=int(cfg.core_hourglass_stride),
                use_fp8=cfg.use_fp8,
            )
            if (int(cfg.core_hourglass_stride) > 1 and cfg.n_core > 0)
            else None
        )
        ncm_plan_dim = (
            int(cfg.n_heads) * int(cfg.n_head_groups) * (int(cfg.d_ring) // int(cfg.n_heads))
        )
        self.ncm_head_film: NCMRealizationHead | None = (
            NCMRealizationHead(ncm_plan_dim, self.d_vocab)
            if (cfg.use_ncm_plan_steer and self.has_ncm_attn)
            else None
        )
        self._max_trained_loops: int = 0

    def _sync_engram_drop_buffers_(self) -> None:
        dev = self.tok_emb_rings[0].weight.device
        if len(self.engram_banks) == 0:
            self._engram_drop_probs = torch.empty(0, device=dev, dtype=torch.float32)
            self._engram_inv_keep = torch.empty(0, device=dev, dtype=torch.float32)
            return
        probs = [float(bank.spec.dropout_p) for bank in self.engram_banks]
        inv_k = [1.0 / max(1e-6, 1.0 - p) for p in probs]
        self._engram_drop_probs = torch.tensor(probs, device=dev, dtype=torch.float32)
        self._engram_inv_keep = torch.tensor(inv_k, device=dev, dtype=torch.float32)

    @property
    def d_vocab(self) -> int:
        return self.cfg.n_vocab_rings * self.cfg.d_vocab

    @property
    def d_model(self) -> int:
        return self.cfg.n_rings * self.cfg.d_ring

    @property
    def is_looped(self) -> bool:
        return self.cfg.n_core > 0

    @property
    def has_ncm_attn(self) -> bool:
        return any(isinstance(ly.attn, RingNCMAttn) for ly in self.all_layers())

    @property
    def has_convnext_attn(self) -> bool:
        return any(isinstance(ly.attn, RingConvNeXt1D) for ly in self.all_layers())

    def all_layers(self) -> list[SeedV0Layer]:
        return [ly for blk in self.block_layers for ly in blk]

    @torch.no_grad()
    def infer_trained_loop_passes_(self) -> int:
        if not self.is_looped or len(self.loop_adapters) == 0:
            self._max_trained_loops = 0
            return 0
        highest = 0
        for idx, ad in enumerate(self.loop_adapters):
            if not ad.is_untrained():
                highest = idx + 1
        self._max_trained_loops = highest
        return highest

    @property
    def trained_loop_passes(self) -> int:
        if not self.is_looped or len(self.loop_adapters) == 0:
            return 0
        if self._max_trained_loops > 0:
            return min(self._max_trained_loops, len(self.loop_adapters))
        return self.infer_trained_loop_passes_()

    def active_loop_limit(self, training: bool | None = None) -> int:
        n_ad = len(self.loop_adapters)
        if n_ad == 0:
            return 0
        is_tr = self.training if training is None else bool(training)
        if is_tr:
            return n_ad
        mtl = self.trained_loop_passes
        if mtl > 0:
            return min(mtl, n_ad)
        return min(max(1, int(self.cfg.n_loops)), n_ad)

    def resolve_loop_pass(self, r: int, training: bool | None = None) -> tuple[int, bool, float]:
        limit = self.active_loop_limit(training=training)
        last_idx = max(0, limit - 1)
        is_extrap = r >= limit
        ad_idx = min(r, last_idx)
        extra = max(0, r - last_idx)
        decay = float(self.cfg.loop_extrap_decay)
        scale = (decay**extra) if (is_extrap and decay != 1.0) else 1.0
        return ad_idx, is_extrap, scale

    @torch.no_grad()
    def update_moe_load_balance_(self, gamma: float = 1e-2, clamp_val: float = 4.0) -> None:
        for ly in self.all_layers():
            if isinstance(ly.moe, SparseQuatMoE):
                ly.moe.update_load_balance_(gamma=gamma, clamp_val=clamp_val)

    def moe_balance_summary(self) -> dict[str, float]:
        actives, max_pcts = [], []
        for ly in self.all_layers():
            if isinstance(ly.moe, SparseQuatMoE):
                c = ly.moe._last_expert_counts.detach().cpu().tolist()
                tot = sum(c)
                if tot > 0:
                    actives.append(sum(1 for x in c if x > 0))
                    max_pcts.append(max(c) / tot * 100.0)
        if not actives:
            return {}
        return {
            "min_active": float(min(actives)),
            "mean_active": round(sum(actives) / len(actives), 1),
            "max_top1_pct": round(max(max_pcts), 1),
        }

    def attach_engram_bank_(
        self, bank: EngramBank, zero_init: bool = False, optimizer: torch.optim.Optimizer | None = None
    ) -> None:
        assert bank.n_rings == self.cfg.n_rings and bank.d_ring == self.cfg.d_ring
        dev = self.tok_emb_rings[0].weight.device
        dt = self.tok_emb_rings[0].weight.dtype
        bank = bank.to(device=dev, dtype=dt)
        if zero_init:
            bank.zero_init_gates_()
        self.engram_banks.append(bank)
        self._sync_engram_drop_buffers_()
        if optimizer is not None:
            added: list[tuple[nn.Parameter, str]] = [(bank.table.weight, "engram_table")]
            for nm, p in bank.site_gates.named_parameters():
                if not p.requires_grad:
                    continue
                if any(k in nm for k in ("site_alpha", "gamma_k", "alpha_v", "conv_alpha")):
                    added.append((p, "gate"))
                elif p.ndim >= 2:
                    added.append((p, "adamw"))
                else:
                    added.append((p, "nodecay"))
            register_new_params_in_optimizer(optimizer, added)

    def attach_ple_bank_(
        self, bank: PerLayerEmbeddingBank, optimizer: torch.optim.Optimizer | None = None
    ) -> None:
        """Attach separable ring-isolated Per-Layer Embeddings (`alpha_init=0` -> exact 0.0 drift)."""
        assert bank.n_rings == self.cfg.n_rings and bank.d_ring == self.cfg.d_ring
        assert bank.n_physical_layers == len(self.all_layers()), (
            f"PLE n_physical_layers={bank.n_physical_layers} != model layers={len(self.all_layers())}"
        )
        dev = self.tok_emb_rings[0].weight.device
        dt = self.tok_emb_rings[0].weight.dtype
        self.ple_bank = bank.to(device=dev, dtype=dt)
        if optimizer is not None:
            added: list[tuple[nn.Parameter, str]] = [(self.ple_bank.table.weight, "engram_table")]
            for nm, p in self.ple_bank.site_gates.named_parameters():
                if not p.requires_grad:
                    continue
                if any(k in nm for k in ("site_alpha", "alpha_in", "alpha_out")):
                    added.append((p, "gate"))
                elif p.ndim >= 2:
                    added.append((p, "adamw"))
                else:
                    added.append((p, "nodecay"))
            register_new_params_in_optimizer(optimizer, added)

    def attach_pin4_norms_(self, optimizer: torch.optim.Optimizer | None = None) -> int:
        """Attach zero-shock fused `Pin(4)` chiral bridges to all layer `ln1`/`ln2` norms."""
        n_attached = 0
        for ly in self.all_layers():
            if ly.ln1.attach_pin4_(optimizer=optimizer):
                n_attached += 1
            if ly.ln2.attach_pin4_(optimizer=optimizer):
                n_attached += 1
        self.cfg.use_pin4_norm = True
        return n_attached

    def attach_spin4_heads_(
        self,
        n_spin4_heads: int,
        *,
        pos_mode: str = "hybrid_rope",
        init_alpha: float = 0.0,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> int:
        """Attach zero-shock hybrid non-abelian `Spin(4)` rotor heads across all GQA decoder layers."""
        n_attached = 0
        for ly in self.all_layers():
            if isinstance(ly.attn, RingGQA):
                n_attached += ly.attn.attach_spin4_(
                    n_spin4_heads,
                    pos_mode=pos_mode,
                    init_alpha=init_alpha,
                    optimizer=optimizer,
                )
        self.cfg.n_spin4_heads = int(n_spin4_heads)
        self.cfg.spin4_pos_mode = str(pos_mode)
        return n_attached

    def attach_attn_gate_(
        self,
        mode: str = "headwise",
        *,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> int:
        """Attach zero-shock Qwen3 attention output gates (`2 * sigmoid(W_g x + b_g)`) across GQA layers."""
        n_attached = 0
        for ly in self.all_layers():
            if isinstance(ly.attn, RingGQA):
                n_attached += ly.attn.attach_attn_gate_(mode=mode, optimizer=optimizer)
        if mode != "none":
            self.cfg.attn_gate_mode = str(mode)
        return n_attached

    def attach_canon_b_(
        self,
        kernel_size: int = 4,
        *,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> int:
        """Attach zero-shock Canon-B Q/K/V phrase convs across all GQA layers (`0.0` Step-0 drift)."""
        n_attached = 0
        for ly in self.all_layers():
            if isinstance(ly.attn, RingGQA):
                n_attached += ly.attn.attach_canon_b_(kernel_size=kernel_size, optimizer=optimizer)
        self.cfg.use_canon_b = True
        return n_attached

    def attach_key_residual_(self, optimizer: torch.optim.Optimizer | None = None) -> int:
        """Attach zero-shock Layer-0 Key Residual (`k_0`) across all GQA layers (`0.0` Step-0 drift)."""
        n_attached = 0
        for ly in self.all_layers():
            if isinstance(ly.attn, RingGQA):
                n_attached += ly.attn.attach_key_residual_(optimizer=optimizer)
        self.cfg.use_key_residual = True
        return n_attached

    def attach_diff_attn_(self, optimizer: torch.optim.Optimizer | None = None) -> int:
        """Attach zero-shock paired Differential Attention across all GQA layers (`0.0` Step-0 drift)."""
        n_attached = 0
        for ly in self.all_layers():
            if isinstance(ly.attn, RingGQA):
                n_attached += ly.attn.attach_diff_attn_(optimizer=optimizer)
        self.cfg.use_diff_attn = True
        return n_attached

    def attach_cross_loop_attn_(self, optimizer: torch.optim.Optimizer | None = None) -> int:
        """Attach zero-shock Cross-Loop Q/K refinement across all attention layers (`0.0` Step-0 drift)."""
        n_attached = 0
        for ly in self.all_layers():
            n_attached += ly.attn.attach_cross_loop_attn_(optimizer=optimizer)
        self.cfg.use_cross_loop_attn = True
        return n_attached

    def attach_gaussian_lens_(self, optimizer: torch.optim.Optimizer | None = None) -> int:
        """Attach Joint Content-RBF + Moving Time-Window Gaussian-Lens FlashAttention to GQA layers."""
        n_attached = 0
        for ly in self.all_layers():
            if isinstance(ly.attn, RingGQA):
                n_attached += ly.attn.attach_gaussian_lens_(optimizer=optimizer)
        self.cfg.use_gaussian_lens = True
        return n_attached

    def attach_oca_freeslot_(self, optimizer: torch.optim.Optimizer | None = None) -> int:
        """Attach zero-shock Free-Slot Orbital Covalent Attention (OCA-v1, 0.00% extra SDPA FLOPs)."""
        n_attached = 0
        for ly in self.all_layers():
            if isinstance(ly.attn, RingGQA):
                n_attached += ly.attn.attach_oca_freeslot_(optimizer=optimizer)
        self.cfg.use_gaussian_lens = True
        self.cfg.use_oca_freeslot = True
        return n_attached

    def attach_canon_d_(
        self,
        kernel_size: int = 4,
        *,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> int:
        """Attach zero-shock Canon-D causal depthwise short-convs inside SharedQuatHub (`0.0` drift)."""
        n_attached = 0
        for ly in self.all_layers():
            hub = ly.moe.shared_hub if isinstance(ly.moe, SparseQuatMoE) else ly.moe
            assert isinstance(hub, SharedQuatHub)
            if hub.attach_canon_d_(kernel_size=kernel_size, optimizer=optimizer):
                n_attached += 1
        self.cfg.use_canon_d = True
        return n_attached

    def attach_loop_moe_bias_(self, optimizer: torch.optim.Optimizer | None = None) -> int:
        """Attach zero-shock per-pass MoE router biases across looped Core passes (`0.00%` FLOPs)."""
        if not self.is_looped:
            return 0
        n_attached = 0
        for ad in self.loop_adapters:
            assert isinstance(ad, LoopPassAdapter)
            if ad.attach_loop_moe_bias_(self.cfg.n_experts, optimizer=optimizer):
                n_attached += 1
        self.cfg.use_loop_moe_bias = True
        return n_attached

    @torch.no_grad()
    def activate_all_rings_(self) -> None:
        """Set all progressive-growth ring/group/vocab alphas to 1.0 for clean from-scratch training."""
        for a in self.head_alphas:
            a.fill_(1.0)
        for a in self.emb_v_alphas:
            a.fill_(1.0)
        for a in self.head_v_alphas:
            a.fill_(1.0)
        for ad in self.loop_adapters:
            for a in ad.step_emb_alphas:
                a.fill_(1.0)
        if self.core_hourglass is not None:
            self.core_hourglass.activate_all_rings_()
        for ly in self.all_layers():
            if isinstance(ly.attn, RingGQA):
                for ga in ly.attn.group_alphas:
                    ga.fill_(1.0)
                for grp in ly.attn.head_groups:
                    assert isinstance(grp, _RingGQAGroup)
                    for a in grp.alpha_in:
                        a.fill_(1.0)
                    if grp.n_spin4_heads > 0:
                        grp.alpha_rot.fill_(0.25)
            else:
                for a in ly.attn.alpha_in:
                    a.fill_(1.0)
            hub = ly.moe.shared_hub if isinstance(ly.moe, SparseQuatMoE) else ly.moe
            assert isinstance(hub, SharedQuatHub)
            for a in hub.in_alphas:
                a.fill_(1.0)
            for ca in hub.chunk_alphas:
                ca.fill_(1.0)
            if isinstance(ly.moe, SparseQuatMoE):
                for rb in ly.moe.router_beta:
                    rb.fill_(4.0)

    def attach_canon_conv_(
        self,
        kernel_size: int = 4,
        *,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> int:
        """Attach zero-shock Canon-A & Canon-C causal depthwise short-convs across all layers."""
        n_attached = 0
        for ly in self.all_layers():
            skip_a = bool(self.cfg.skip_canon_a_on_convnext and ly.attn_kind == "convnext")
            if ly.attach_canon_conv_(kernel_size=kernel_size, skip_canon_a=skip_a, optimizer=optimizer):
                n_attached += 1
        self.cfg.use_canon_conv = True
        self.cfg.canon_kernel = int(kernel_size)
        return n_attached

    def attach_x0_residual_(self, optimizer: torch.optim.Optimizer | None = None) -> int:
        """Attach zero-shock per-ring `X_0` embedding residual anchors across all layers."""
        n_attached = 0
        for ly in self.all_layers():
            if ly.attach_x0_residual_(optimizer=optimizer):
                n_attached += 1
        self.cfg.use_x0_residual = True
        return n_attached

    def attach_backout_(self, optimizer: torch.optim.Optimizer | None = None) -> bool:
        """Attach zero-shock mid-trunk `Backout` residual subtraction before `final_norm`."""
        if self.cfg.use_backout and hasattr(self, "backout_alphas"):
            return False
        dev = self.tok_emb_rings[0].weight.device
        self.backout_alphas = nn.ParameterList(
            [nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32)) for _ in range(self.cfg.n_rings)]
        )
        self.cfg.use_backout = True
        register_new_params_in_optimizer(optimizer, [(a, "gate") for a in self.backout_alphas])
        return True

    def attach_mhc_(
        self,
        dyn_dim: int = 8,
        *,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> int:
        """Attach zero-shock Sinkhorn-Knopp doubly-stochastic `mHC` cross-ring mixers across all layers."""
        n_attached = 0
        for ly in self.all_layers():
            if ly.attach_mhc_(dyn_dim=dyn_dim, optimizer=optimizer):
                n_attached += 1
        self.cfg.use_mhc = True
        self.cfg.mhc_dyn_dim = int(dyn_dim)
        return n_attached

    def attach_loop_prelude_(self, optimizer: torch.optim.Optimizer | None = None) -> bool:
        """Attach zero-shock Huginn contextualized Preamble re-injector (`0.0` Step-0 drift)."""
        if not self.is_looped or self.loop_prelude is not None:
            return False
        dev = self.tok_emb_rings[0].weight.device
        dt = self.tok_emb_rings[0].weight.dtype
        n_ad = max(len(self.loop_adapters), self.cfg.max_loop_adapters, self.cfg.n_loops)
        self.loop_prelude = LoopPreludeInjector(
            self.cfg.n_rings, self.cfg.d_ring, n_ad, use_fp8=self.cfg.use_fp8
        ).to(device=dev, dtype=dt)
        # Keep norm weights & zero-init gate alphas in fp32 for sharp updates
        self.loop_prelude.pre_norm.float()
        self.loop_prelude.h_norm.float()
        self.loop_prelude.alpha_pre_loops.float()
        self.cfg.use_loop_prelude = True
        if optimizer is not None:
            added: list[tuple[nn.Parameter, str]] = []
            for nm, p in self.loop_prelude.named_parameters():
                if not p.requires_grad:
                    continue
                if "alpha_" in nm:
                    added.append((p, "gate"))
                elif p.ndim >= 2:
                    added.append((p, "muon"))
                else:
                    added.append((p, "nodecay"))
            register_new_params_in_optimizer(optimizer, added)
        return True

    def attach_ouro_exit_gate_(self, optimizer: torch.optim.Optimizer | None = None) -> bool:
        """Attach zero-shock Ouro per-token loop exit gate (`0.0` initial exit logits)."""
        if not self.is_looped or self.ouro_exit_gate is not None:
            return False
        dev = self.tok_emb_rings[0].weight.device
        n_ad = max(len(self.loop_adapters), self.cfg.max_loop_adapters, self.cfg.n_loops)
        self.ouro_exit_gate = OuroExitGate(self.cfg.n_rings, self.cfg.d_ring, n_ad).to(
            device=dev, dtype=torch.float32
        )
        self.cfg.use_ouro_exit = True
        if optimizer is not None:
            added: list[tuple[nn.Parameter, str]] = []
            for nm, p in self.ouro_exit_gate.named_parameters():
                if not p.requires_grad:
                    continue
                added.append((p, "gate" if "alpha_" in nm else "nodecay"))
            register_new_params_in_optimizer(optimizer, added)
        return True

    @torch.no_grad()
    def unlock_dead_gates_(
        self,
        *,
        dead_thresh: float = 1e-2,
        attn_in_init: float = 0.30,
        hub_in_init: float = 0.50,
    ) -> dict[str, int]:
        """Break multiplicative double/triple-zero gate saddles with exact `0.000e+00` Step-0 drift.

        When an attention sub-layer is trapped with `|alpha_attn| < thresh` AND (`|group_alphas[0]| < thresh`
        or `|alpha_in[0]| < thresh`), gradient flow vanishes identically. Lifting the inner multipliers
        (`group_alphas[0] -> 1.0`, `alpha_in[0] -> attn_in_init`) while zeroing the single outer gate
        `alpha_attn -> 0.0` preserves exact `0.0` Step-0 output while restoring full Step-1 gradient wakeup.
        Similarly, for a `SharedQuatHub` trapped with `|in_alphas[0]| < thresh` AND `|chunk_alphas[k]| < thresh`,
        lifting `in_alphas[0] -> hub_in_init` and setting `chunk_alphas[k] -> 0.0` restores Step-1 wakeup
        with exact `0.0` Step-0 output drift.
        """
        n_attn_unlocked = 0
        n_hub_unlocked = 0
        for ly in self.all_layers():
            if isinstance(ly.attn, RingGQA):
                grp0 = ly.attn.head_groups[0]
                assert isinstance(grp0, _RingGQAGroup)
                a_attn = abs(float(ly.alpha_attn.item()))
                g0 = abs(float(ly.attn.group_alphas[0].item()))
                a_in0 = abs(float(grp0.alpha_in[0].item()))
                if (a_attn < dead_thresh and (g0 < dead_thresh or a_in0 < dead_thresh)) or (
                    g0 < dead_thresh and a_in0 < dead_thresh
                ):
                    ly.alpha_attn.zero_()
                    ly.attn.group_alphas[0].fill_(1.0)
                    if a_in0 < dead_thresh:
                        grp0.alpha_in[0].fill_(float(attn_in_init))
                    n_attn_unlocked += 1

            hub = ly.moe.shared_hub if isinstance(ly.moe, SparseQuatMoE) else ly.moe
            assert isinstance(hub, SharedQuatHub)
            h_in0 = abs(float(hub.in_alphas[0].item()))
            h_chk0 = abs(float(hub.chunk_alphas[0].item()))
            if h_in0 < dead_thresh and h_chk0 < dead_thresh:
                hub.in_alphas[0].fill_(float(hub_in_init))
                for ca in hub.chunk_alphas:
                    if abs(float(ca.item())) < dead_thresh:
                        ca.zero_()
                n_hub_unlocked += 1

        return {"attn_unlocked": n_attn_unlocked, "hub_unlocked": n_hub_unlocked}

    def make_bank_gates(
        self,
        device: torch.device,
        active_names: Sequence[str] | None = None,
        apply_dropout: bool = False,
    ) -> torch.Tensor | None:
        n_banks = len(self.engram_banks)
        if n_banks == 0:
            return None
        if active_names is not None:
            name_set = set(active_names)
            vals = [1.0 if bank.spec.name in name_set else 0.0 for bank in self.engram_banks]
            return torch.tensor(vals, device=device, dtype=torch.float32)
        if not apply_dropout:
            return torch.ones((n_banks,), device=device, dtype=torch.float32)
        p_t = self._engram_drop_probs.to(device)
        inv_k = self._engram_inv_keep.to(device)
        keep = torch.rand_like(p_t) >= p_t
        return torch.where(keep, inv_k, torch.zeros_like(p_t))

    def set_fp8_(self, enabled: bool) -> None:
        """Toggle Blackwell Rowwise/Blockwise FP8 trunk GEMMs across all layers in-place."""
        flag = bool(enabled)
        self.cfg.use_fp8 = flag
        if self.loop_prelude is not None:
            self.loop_prelude.use_fp8 = flag
        if self.core_hourglass is not None:
            self.core_hourglass.use_fp8 = flag
        for ly in self.all_layers():
            if isinstance(ly.attn, RingGQA):
                ly.attn.use_fp8 = flag
                for grp in ly.attn.head_groups:
                    assert isinstance(grp, _RingGQAGroup)
                    grp.use_fp8 = flag
            elif isinstance(ly.attn, RingConvNeXt1D):
                ly.attn.use_fp8 = flag
            if isinstance(ly.moe, SparseQuatMoE):
                ly.moe.use_fp8 = flag
                ly.moe.shared_hub.use_fp8 = flag
            elif isinstance(ly.moe, SharedQuatHub):
                ly.moe.use_fp8 = flag

    def grow_width_(self, delta_c: int = 1, optimizer: torch.optim.Optimizer | None = None) -> bool:
        """Zero-shock trunk width expansion (`n_rings -> n_rings + delta_c`)."""
        if not SeedV0Budget.within(self.budget.max_rings, self.cfg.n_rings + delta_c):
            return False
        dev = self.tok_emb_rings[0].weight.device
        dt = self.tok_emb_rings[0].weight.dtype
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(delta_c):
            for v in range(self.cfg.n_vocab_rings):
                eu = nn.Linear(self.cfg.d_vocab, self.cfg.d_ring, bias=False).to(device=dev, dtype=dt)
                hd = nn.Linear(self.cfg.d_ring, self.cfg.d_vocab, bias=False).to(device=dev, dtype=dt)
                nn.init.normal_(eu.weight, std=1.0 / math.sqrt(float(self.cfg.d_vocab)))
                nn.init.normal_(hd.weight, std=1.0 / math.sqrt(float(self.cfg.d_ring)))
                self.emb_up_v[v].append(eu)
                self.head_down_v[v].append(hd)
                added.extend([(eu.weight, "adamw"), (hd.weight, "adamw")])
            ha = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
            self.head_alphas.append(ha)
            added.append((ha, "gate"))
        for ly in self.all_layers():
            ly.grow_rings_(delta_c, optimizer=optimizer)
        for la in self.loop_adapters:
            la.grow_rings_(delta_c, optimizer=optimizer)
        for bank in self.engram_banks:
            added.extend(bank.grow_rings_(delta_c))
        if self.ple_bank is not None:
            added.extend(self.ple_bank.grow_rings_(delta_c))
        if self.cfg.use_backout and hasattr(self, "backout_alphas"):
            for _ in range(delta_c):
                ba = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
                self.backout_alphas.append(ba)
                added.append((ba, "gate"))
        if self.loop_prelude is not None:
            self.loop_prelude.grow_rings_(delta_c, optimizer=optimizer)
        if self.ouro_exit_gate is not None:
            self.ouro_exit_gate.grow_rings_(delta_c, optimizer=optimizer)
        if self.core_hourglass is not None:
            self.core_hourglass.grow_rings_(delta_c, optimizer=optimizer)
        self.final_norm.grow_rings_(delta_c, optimizer=optimizer)
        self.cfg.n_rings += delta_c
        register_new_params_in_optimizer(optimizer, added)
        return True

    def grow_vocab_rank_(
        self, delta_v: int = 1, optimizer: torch.optim.Optimizer | None = None
    ) -> bool:
        """Zero-shock vocabulary rank expansion (`n_vocab_rings -> n_vocab_rings + delta_v`).

        Adds ring-isolated token embedding, LM-head, `emb_up_v`, `head_down_v`, and `ln_head` rings
        with `emb_v_alpha = 0` and `head_v_alpha = 0` for exact `0.000e+00` Step-0 drift.
        """
        dv = int(delta_v)
        if dv <= 0:
            return False
        if not SeedV0Budget.within(self.budget.max_vocab_rings, self.cfg.n_vocab_rings + dv):
            return False
        dev = self.tok_emb_rings[0].weight.device
        dt = self.tok_emb_rings[0].weight.dtype
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(dv):
            te = nn.Embedding(self.cfg.vocab_size, self.cfg.d_vocab).to(device=dev, dtype=dt)
            nn.init.normal_(te.weight, std=0.02)
            self.tok_emb_rings.append(te)
            added.append((te.weight, "adamw"))

            eu_c = nn.ModuleList()
            hd_c = nn.ModuleList()
            for _ in range(self.cfg.n_rings):
                eu = nn.Linear(self.cfg.d_vocab, self.cfg.d_ring, bias=False).to(device=dev, dtype=dt)
                hd = nn.Linear(self.cfg.d_ring, self.cfg.d_vocab, bias=False).to(device=dev, dtype=dt)
                nn.init.normal_(eu.weight, std=1.0 / math.sqrt(float(self.cfg.d_vocab)))
                nn.init.normal_(hd.weight, std=1.0 / math.sqrt(float(self.cfg.d_ring)))
                eu_c.append(eu)
                hd_c.append(hd)
                added.extend([(eu.weight, "adamw"), (hd.weight, "adamw")])
            self.emb_up_v.append(eu_c)
            self.head_down_v.append(hd_c)

            ea = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
            ha = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
            self.emb_v_alphas.append(ea)
            self.head_v_alphas.append(ha)
            added.extend([(ea, "gate"), (ha, "gate")])

            lm = nn.Linear(self.cfg.d_vocab, self.cfg.vocab_size, bias=False).to(device=dev, dtype=dt)
            nn.init.normal_(lm.weight, std=0.02)
            self.lm_head_rings.append(lm)
            added.append((lm.weight, "adamw"))

        self.ln_head.grow_rings_(dv, optimizer=optimizer)
        self.cfg.n_vocab_rings += dv
        register_new_params_in_optimizer(optimizer, added)
        return True

    def add_experts_(
        self, n_new: int = 1, optimizer: torch.optim.Optimizer | None = None
    ) -> int:
        """Zero-shock append `n_new` routed MoE experts per layer (`n_experts -> n_experts + n_new`)."""
        n_add = int(n_new)
        if n_add <= 0:
            return 0
        if not SeedV0Budget.within(self.budget.max_experts_per_layer, self.cfg.n_experts + n_add):
            return 0
        total_added = 0
        for ly in self.all_layers():
            if isinstance(ly.moe, SparseQuatMoE):
                total_added += ly.moe.add_experts_(n_add, optimizer=optimizer)
        if total_added > 0:
            self.cfg.n_experts += n_add
            if self.cfg.use_loop_moe_bias:
                for ad in self.loop_adapters:
                    assert isinstance(ad, LoopPassAdapter)
                    ad.add_experts_(n_add, optimizer=optimizer)
        return total_added

    def grow_loop_adapters_(
        self, delta_loops: int = 1, optimizer: torch.optim.Optimizer | None = None
    ) -> int:
        """Append `delta_loops` loop-pass adapters so recurrence depth scales unboundedly."""
        dl = int(delta_loops)
        if not self.is_looped or dl <= 0:
            return 0
        dev = self.tok_emb_rings[0].weight.device
        n_core = len(self.block_layers[1])
        added: list[tuple[nn.Parameter, str]] = []
        for _ in range(dl):
            ad = LoopPassAdapter(
                n_core,
                self.cfg.n_rings,
                self.cfg.d_ring,
                n_experts=(self.cfg.n_experts if self.cfg.use_loop_moe_bias else 0),
            ).to(device=dev)
            self.loop_adapters.append(ad)
            for nm, p in ad.named_parameters():
                if any(k in nm for k in ("alpha", "gamma_", "scales")):
                    added.append((p, "gate"))
                else:
                    added.append((p, "nodecay"))
        self.cfg.max_loop_adapters = len(self.loop_adapters)
        for ly in self.all_layers():
            if isinstance(ly.attn, RingConvNeXt1D):
                ly.attn.grow_loop_passes_(dl, optimizer=optimizer)
        if self.loop_prelude is not None:
            for _ in range(dl):
                r_al = nn.ParameterList(
                    [nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32)) for _ in range(self.cfg.n_rings)]
                )
                self.loop_prelude.alpha_pre_loops.append(r_al)
                for a in r_al:
                    added.append((a, "gate"))
            self.loop_prelude.max_loops = len(self.loop_prelude.alpha_pre_loops)
        if self.ouro_exit_gate is not None:
            old_b = self.ouro_exit_gate.alpha_exit_bias
            new_b = nn.Parameter(
                torch.cat((old_b.data, torch.zeros(dl, device=dev, dtype=torch.float32)), dim=0)
            )
            self.ouro_exit_gate.alpha_exit_bias = new_b
            self.ouro_exit_gate.max_loops = int(new_b.numel())
            replace_param_in_optimizer(
                optimizer,
                old_b,
                new_b,
                lambda v: torch.cat((v, torch.zeros(dl, device=v.device, dtype=v.dtype)), dim=0),
            )
        register_new_params_in_optimizer(optimizer, added)
        return dl

    def grow_depth_(
        self,
        block: str = "core",
        delta_layers: int = 1,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> bool:
        """Zero-shock physical depth expansion (`0.000e+00` Step-0 drift across all blocks + PLE).

        Inserts `delta_layers` zero-init-gate layers (`alpha_attn=0, alpha_moe=0`, active inner
        ring/head/hub gates for immediate Step-1 wakeup) at the end of `block` (`'preamble'`,
        `'core'`, or `'coda'` for looped trunks; or block index string `'0'..'B-1'` for unrolled).
        """
        dl = int(delta_layers)
        if dl <= 0:
            return False
        cur_phys = len(self.all_layers())
        new_eff_layers = (
            self.cfg.n_layers + (dl * self.cfg.n_loops if (self.is_looped and block == "core") else dl)
        )
        if not SeedV0Budget.within(self.budget.max_layers, max(cur_phys + dl, new_eff_layers)):
            return False

        dev = self.tok_emb_rings[0].weight.device
        dt = self.tok_emb_rings[0].weight.dtype
        if self.is_looped:
            blk_map = {"preamble": 0, "core": 1, "coda": 2}
            if block not in blk_map:
                raise ValueError(f"grow_depth_ block={block!r} must be one of {tuple(blk_map)}")
            blk_idx = blk_map[block]
            insert_pos = sum(len(self.block_layers[b]) for b in range(blk_idx + 1))
        else:
            blk_idx = len(self.block_layers) - 1 if block == "core" else int(block)
            insert_pos = sum(len(self.block_layers[b]) for b in range(blk_idx + 1))

        added: list[tuple[nn.Parameter, str]] = []
        new_attn_kind = (
            "convnext"
            if (self.cfg.attn_pattern == "convnext_3_1" and block == "core")
            else "gqa"
        )
        for _ in range(dl):
            use_moe = self.cfg.moe_every > 0
            ly = SeedV0Layer(
                self.cfg, use_moe=use_moe, zero_init_gates=True, attn_kind=new_attn_kind
            ).to(device=dev, dtype=dt)
            # Keep float32 precision on scalar gates/norms/biases just like base model
            ly.alpha_attn.data = ly.alpha_attn.data.float()
            ly.alpha_moe.data = ly.alpha_moe.data.float()
            if isinstance(ly.attn, RingConvNeXt1D):
                ly.attn.alpha_loop_conv.data = ly.attn.alpha_loop_conv.data.float()
            ly.activate_inner_gates_()
            self.block_layers[blk_idx].append(ly)
            for nm, p in ly.named_parameters():
                if not p.requires_grad:
                    continue
                if nm.endswith(".w_uv") and ".experts." in nm:
                    added.append((p, "muon_exp_uv"))
                elif nm.endswith(".w_o") and ".experts." in nm:
                    added.append((p, "muon_exp_o"))
                elif "router_rings" in nm:
                    added.append((p, "router"))
                elif any(
                    k in nm
                    for k in (
                        "alpha_",
                        "group_alphas",
                        "in_alphas",
                        "chunk_alphas",
                        "gamma_rings",
                        "pin4_c_",
                        "x0_alphas",
                        "mhc_alpha",
                        "mhc_dyn_alpha",
                        "diff_lambda",
                        "canon_b_alpha",
                        "canon_d_alphas",
                        "conv_alpha",
                    )
                ):
                    added.append((p, "gate"))
                elif p.ndim == 2 and ".mhc." not in nm:
                    added.append((p, "muon"))
                elif p.ndim >= 2:
                    added.append((p, "adamw"))
                else:
                    added.append((p, "nodecay"))

        if self.is_looped:
            if blk_idx == 0:
                self.cfg.n_preamble += dl
            elif blk_idx == 1:
                self.cfg.n_core += dl
                for ad in self.loop_adapters:
                    ad.grow_layers_(dl, optimizer=optimizer)
            else:
                self.cfg.n_coda += dl
            self.cfg.n_layers = self.cfg.n_preamble + self.cfg.n_loops * self.cfg.n_core + self.cfg.n_coda
        else:
            self.cfg.n_layers += dl

        if self.ple_bank is not None:
            old_pw, new_pw, ple_added = self.ple_bank.insert_layers_(insert_pos, dl)
            old_l = self.ple_bank.n_physical_layers - dl
            d_ple = self.ple_bank.d_ple
            vocab_sz = self.ple_bank.cfg.vocab_size

            def _pad_ple(v: torch.Tensor) -> torch.Tensor:
                v3 = v.view(vocab_sz, old_l, d_ple)
                z3 = torch.zeros((vocab_sz, dl, d_ple), device=v.device, dtype=v.dtype)
                return torch.cat((v3[:, :insert_pos, :], z3, v3[:, insert_pos:, :]), dim=1).reshape(
                    vocab_sz, (old_l + dl) * d_ple
                )

            replace_param_in_optimizer(optimizer, old_pw, new_pw, _pad_ple)
            added.extend(ple_added)

        register_new_params_in_optimizer(optimizer, added)
        return True

    @torch.no_grad()
    def unroll_loops_(self, target_loops: int | None = None) -> bool:
        """Unroll looped `Preamble -> Core x R -> Coda` into explicit distinct physical blocks.

        Clones each loop pass `r = 0..R-1` into its own independent `block_layers[1 + r]` block
        and bakes `LoopPassAdapter` (`step_bias` -> `pre_add_rings`, `attn_res_qs`, `moe_res_qs`,
        `attn_scales`, `moe_scales`) + `PLE` loop-decay factors directly into the cloned layers
        for `< 1e-5` FP32 parity when graduating to huge fixed-depth compute budgets.
        """
        if not self.is_looped:
            return False
        cur_r = int(self.cfg.n_loops if target_loops is None else target_loops)
        if cur_r <= 0:
            return False
        n_pre = len(self.block_layers[0])
        n_core = len(self.block_layers[1])
        n_coda = len(self.block_layers[2])
        new_total = n_pre + cur_r * n_core + n_coda
        if not SeedV0Budget.within(self.budget.max_layers, new_total):
            return False

        dev = self.tok_emb_rings[0].weight.device
        new_blocks = nn.ModuleList()
        new_blocks.append(self.block_layers[0])

        ple_src_indices: list[int] = list(range(n_pre))
        ple_scale_factors: list[float] = [1.0] * n_pre
        ple_gamma = float(self.ple_bank.cfg.loop_decay_gamma) if self.ple_bank is not None else 1.0

        for r in range(cur_r):
            ad_idx, is_extrap, scale = self.resolve_loop_pass(r, training=False)
            ad = self.loop_adapters[ad_idx]
            pass_blk = nn.ModuleList()
            for i, src_ly in enumerate(self.block_layers[1]):
                cloned = copy.deepcopy(src_ly).to(device=dev)
                cloned.attn_res_q.load_state_dict(ad.attn_res_qs[i].state_dict())
                cloned.moe_res_q.load_state_dict(ad.moe_res_qs[i].state_dict())
                cloned.alpha_attn.mul_(ad.attn_scales[i].to(cloned.alpha_attn.dtype) * float(scale))
                cloned.alpha_moe.mul_(ad.moe_scales[i].to(cloned.alpha_moe.dtype) * float(scale))
                if cloned.use_x0_residual and scale != 1.0:
                    for a in cloned.x0_alphas:
                        a.mul_(float(scale))
                if isinstance(cloned.attn, RingConvNeXt1D):
                    r_idx = min(int(ad_idx), len(cloned.attn.dw_fine_weights) - 1)
                    cloned.attn.dw_fine_weights = nn.ParameterList(
                        [nn.Parameter(cloned.attn.dw_fine_weights[r_idx].data.clone())]
                    )
                    cloned.attn.dw_med_weights = nn.ParameterList(
                        [nn.Parameter(cloned.attn.dw_med_weights[r_idx].data.clone())]
                    )
                    cloned.attn.max_passes = 1
                if (
                    self.cfg.use_loop_moe_bias
                    and isinstance(cloned.moe, SparseQuatMoE)
                    and len(ad.alpha_loop_router_biases) > i
                ):
                    cloned.moe.router_bias.add_(
                        (2.0 * torch.tanh(ad.alpha_loop_router_biases[i].float())).to(
                            cloned.moe.router_bias.dtype
                        )
                    )
                if i == 0 and not (is_extrap and self.cfg.loop_extrap_skip_step_bias):
                    cloned.pre_add_rings = nn.ParameterList(
                        [nn.Parameter(sr.data.clone()) for sr in ad.step_emb_rings]
                    )
                    cloned.pre_add_alphas = nn.ParameterList(
                        [nn.Parameter(sa.data.clone() * float(scale)) for sa in ad.step_emb_alphas]
                    )
                pass_blk.append(cloned)
                ple_src_indices.append(n_pre + i)
                ple_scale_factors.append((ple_gamma**r) * float(scale))
            new_blocks.append(pass_blk)

        new_blocks.append(self.block_layers[2])
        for ci in range(n_coda):
            ple_src_indices.append(n_pre + n_core + ci)
            ple_scale_factors.append(1.0)

        if self.ple_bank is not None:
            self.ple_bank.remap_layers_(ple_src_indices)
            for idx_p, sc_p in enumerate(ple_scale_factors):
                if sc_p != 1.0:
                    self.ple_bank.site_gates[idx_p].site_alpha.mul_(float(sc_p))

        self.block_layers = new_blocks
        self.loop_adapters = nn.ModuleList()
        self.loop_prelude = None
        self.ouro_exit_gate = None
        self.cfg.n_core = 0
        self.cfg.n_blocks = len(new_blocks)
        self.cfg.n_layers = new_total
        self.cfg.n_loops = 1
        self.cfg.use_loop_moe_bias = False
        self.cfg.backout_block_idx = 1
        self._max_trained_loops = 0
        return True

    def graft_experts_(self, optimizer: torch.optim.Optimizer | None = None) -> int:
        """Zero-shock graft all routed MoE experts to span all current `n_rings`."""
        n = 0
        for ly in self.all_layers():
            if isinstance(ly.moe, SparseQuatMoE):
                n += ly.moe.graft_experts_(optimizer=optimizer)
        return n

    @torch.no_grad()
    def split_experts_(self, factor: int = 2, *, router_noise_std: float = 0.0) -> int:
        """Zero-shock fine-grained MoE split across all `SparseQuatMoE` layers (exact FLOPs & params)."""
        f = int(factor)
        if f <= 1:
            return 0
        if not SeedV0Budget.within(self.budget.max_experts_per_layer, self.cfg.n_experts * f):
            raise ValueError(
                f"split_experts_({f}) would exceed max_experts_per_layer={self.budget.max_experts_per_layer}"
            )
        n_layers_split = 0
        for ly in self.all_layers():
            if isinstance(ly.moe, SparseQuatMoE):
                ly.moe.split_experts_(f, router_noise_std=router_noise_std)
                n_layers_split += 1
        if n_layers_split > 0:
            self.cfg.n_experts = int(self.cfg.n_experts) * f
            self.cfg.active_k = int(self.cfg.active_k) * f
            self.cfg.d_exp = int(self.cfg.d_exp) // f
            if self.cfg.use_loop_moe_bias:
                for ad in self.loop_adapters:
                    assert isinstance(ad, LoopPassAdapter)
                    ad.split_experts_(f)
        return n_layers_split

    def grow_heads_(
        self, delta_groups: int = 1, optimizer: torch.optim.Optimizer | None = None
    ) -> bool:
        """Zero-shock attention / ConvNeXt group expansion (`n_head_groups -> n_head_groups + delta_groups`)."""
        if not SeedV0Budget.within(self.budget.max_head_groups, self.cfg.n_head_groups + delta_groups):
            return False
        for ly in self.all_layers():
            if isinstance(ly.attn, (RingGQA, RingConvNeXt1D)):
                ly.attn.grow_heads_(delta_groups, optimizer=optimizer)
        self.cfg.n_head_groups += delta_groups
        return True

    def grow_hub_(
        self, delta_k: int = 1, optimizer: torch.optim.Optimizer | None = None
    ) -> bool:
        """Zero-shock shared QuatGP hub expansion (`k_hub -> k_hub + delta_k`)."""
        if not SeedV0Budget.within(self.budget.max_k_hub, self.cfg.k_hub + delta_k):
            return False
        for ly in self.all_layers():
            hub = ly.moe.shared_hub if isinstance(ly.moe, SparseQuatMoE) else ly.moe
            assert isinstance(hub, SharedQuatHub)
            hub.grow_hub_(delta_k, optimizer=optimizer)
        self.cfg.k_hub += delta_k
        return True

    def _embed_tokens(self, idx: torch.Tensor) -> torch.Tensor:
        if self.cfg.n_vocab_rings == 1:
            e0 = self.tok_emb_rings[0](idx)
            if self.cfg.n_rings == 1:
                x0 = linear_op(e0, self.emb_up_v[0][0].weight, use_fp8=self.cfg.use_fp8)
            else:
                w_eu = torch.cat([r.weight for r in self.emb_up_v[0]], dim=0)
                x0 = linear_op(e0, w_eu, use_fp8=self.cfg.use_fp8)
            return x0 * self.emb_v_alphas[0].to(x0.dtype)

        x_tot: torch.Tensor | None = None
        for v in range(self.cfg.n_vocab_rings):
            ev = self.tok_emb_rings[v](idx)
            if self.cfg.n_rings == 1:
                xv = linear_op(ev, self.emb_up_v[v][0].weight, use_fp8=self.cfg.use_fp8)
            else:
                w_eu = torch.cat([r.weight for r in self.emb_up_v[v]], dim=0)
                xv = linear_op(ev, w_eu, use_fp8=self.cfg.use_fp8)
            xv = xv * self.emb_v_alphas[v].to(xv.dtype)
            x_tot = xv if x_tot is None else (x_tot + xv)
        assert x_tot is not None
        return x_tot

    def _project_to_vocab_space(self, h_trunk: torch.Tensor) -> torch.Tensor:
        xn = self.final_norm(h_trunk)
        b_size, t_len, _ = xn.shape
        if self.cfg.n_rings == 1:
            x_sc = xn * self.head_alphas[0].to(xn.dtype)
        else:
            alphas = torch.cat(list(self.head_alphas), dim=0).to(xn.dtype)
            x_sc = (
                xn.view(b_size, t_len, self.cfg.n_rings, self.cfg.d_ring)
                * alphas.view(1, 1, self.cfg.n_rings, 1)
            ).reshape(b_size, t_len, -1)

        if self.cfg.n_vocab_rings == 1:
            w_hd = (
                self.head_down_v[0][0].weight
                if self.cfg.n_rings == 1
                else torch.cat([r.weight for r in self.head_down_v[0]], dim=1)
            )
            h_v = linear_op(x_sc, w_hd, use_fp8=self.cfg.use_fp8)
            return self.ln_head(h_v) * self.head_v_alphas[0].to(h_v.dtype)

        parts = []
        for v in range(self.cfg.n_vocab_rings):
            w_hd = (
                self.head_down_v[v][0].weight
                if self.cfg.n_rings == 1
                else torch.cat([r.weight for r in self.head_down_v[v]], dim=1)
            )
            parts.append(linear_op(x_sc, w_hd, use_fp8=self.cfg.use_fp8))
        h_cat = self.ln_head(torch.cat(parts, dim=-1))
        va = torch.cat(list(self.head_v_alphas), dim=0).to(h_cat.dtype).view(
            1, 1, self.cfg.n_vocab_rings, 1
        )
        return (h_cat.view(b_size, t_len, self.cfg.n_vocab_rings, self.cfg.d_vocab) * va).reshape(
            b_size, t_len, -1
        )

    def _apply_engram_site(
        self,
        site_idx: int,
        partial: torch.Tensor,
        bank_embs: list[torch.Tensor],
        bank_gates: torch.Tensor | None,
        visual_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not bank_embs or bank_gates is None:
            return partial
        text_mask = (~visual_mask).to(partial.dtype).unsqueeze(-1) if visual_mask is not None else None
        for bi, (bank, eb) in enumerate(zip(self.engram_banks, bank_embs, strict=True)):
            if site_idx < bank.n_sites:
                delta = bank.apply_site(site_idx, partial, eb, bank_gates[bi])
                if text_mask is not None:
                    delta = delta * text_mask
                partial = partial + delta
        return partial

    def _lm_head_weight(self) -> torch.Tensor:
        if self.cfg.n_vocab_rings == 1:
            return self.lm_head_rings[0].weight
        return torch.cat([m.weight for m in self.lm_head_rings], dim=1)

    def run_trunk(
        self,
        idx: torch.Tensor | None,
        *,
        input_embeds: torch.Tensor | None = None,
        n_loops: int | None = None,
        bank_gates: torch.Tensor | None = None,
        active_engrams: Sequence[str] | None = None,
        visual_embeds: torch.Tensor | None = None,
        visual_mask: torch.Tensor | None = None,
        enable_ple: bool = True,
        block_mask: Any = None,
        core_block_mask: Any = None,
        eod_id: int | None = None,
        loop_bptt_depth: int = 0,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        is_causal: bool = True,
        attn_mask: torch.Tensor | None = None,
        loop_plan_fn: Any = None,
        return_early_vocab: bool = False,
        early_batch_size: int | None = None,
        early_min_loops: int = 2,
        return_loop_vocabs: bool = False,
        loop_vocab_min_r: int = 2,
        return_attn_aux: bool = False,
    ) -> Any:
        """Run full trunk returning `(h_vocab [B, T, d_vocab], trunk_partial [B, T, d_model])`
        (or `(h_vocab, trunk_partial, early_h_vocab)` when `return_early_vocab=True`).

        When `visual_embeds` (`[B, N_v, d_model]`) and `visual_mask` (`[B, T]` bool) are given,
        visual positions receive `visual_embeds` while PLE and Engram injections are strictly
        masked out on visual slots (leaving pure-text passes bit-exact `0.000e+00` unchanged).
        When `input_embeds` is provided (`idx=None`), runs pure continuous patch/latent sequences
        directly through the 100% shared trunk weights (bypassing tok_emb/Engrams/PLE cleanly).
        """
        cur_loops = self.cfg.n_loops if n_loops is None else int(n_loops)
        if self.is_looped and self.training and len(self.loop_adapters) > 0:
            target_mtl = min(cur_loops, len(self.loop_adapters))
            if target_mtl > self._max_trained_loops and not torch.compiler.is_compiling():
                self._max_trained_loops = target_mtl

        if input_embeds is not None:
            x = input_embeds
            bank_embs: list[torch.Tensor] = []
            ple_all: torch.Tensor | None = None
            ple_drop_scale: float | torch.Tensor = 1.0
        else:
            assert idx is not None, "Either `idx` or `input_embeds` must be provided to `run_trunk`."
            x = self._embed_tokens(idx)
            if visual_embeds is not None and visual_mask is not None:
                # Static-shape, zero-nonzero scatter so torch.compile Inductor traces with 0 graph breaks
                v_emb = visual_embeds.to(x.dtype)
                if v_emb.ndim == 3:
                    v_pos = (visual_mask.to(torch.long).cumsum(dim=1) - 1).clamp(0, v_emb.shape[1] - 1)
                    v_gathered = v_emb.gather(1, v_pos.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
                    x = torch.where(visual_mask.unsqueeze(-1), v_gathered, x)
                else:
                    flat_mask = visual_mask.reshape(-1)
                    v_pos = (flat_mask.to(torch.long).cumsum(dim=0) - 1).clamp(0, v_emb.shape[0] - 1)
                    v_gathered = v_emb.index_select(0, v_pos).view_as(x)
                    x = torch.where(visual_mask.unsqueeze(-1), v_gathered, x)

            # Canonicalize dummy token IDs on visual slots before causal n-gram hashing
            hash_idx = idx.masked_fill(visual_mask, 0) if visual_mask is not None else idx
            bank_embs = [bank.lookup(hash_idx) for bank in self.engram_banks]
            if bank_embs and bank_gates is None:
                bank_gates = self.make_bank_gates(
                    x.device,
                    active_names=active_engrams,
                    apply_dropout=(self.training and active_engrams is None),
                )

            ple_all = None
            ple_drop_scale = 1.0
            if enable_ple and self.ple_bank is not None:
                ple_all = self.ple_bank.lookup_all(idx, visual_mask=visual_mask)
                ple_drop_scale = self.ple_bank.sample_dropout_scale(
                    x.device, apply_dropout=self.training
                )

        block_hist: list[torch.Tensor] = [x]
        x0 = x
        partial = x
        h_mid: torch.Tensor | None = None
        v0_list: list[torch.Tensor] | None = None
        k0_list: list[torch.Tensor] | None = None
        carry_loop_state = bool(self.cfg.use_cross_loop_attn or self.has_convnext_attn)
        need_attn_aux = bool(self.cfg.use_key_residual or carry_loop_state)
        collect_ncm = bool(return_attn_aux and self.has_ncm_attn)
        carry_c_plan = bool(self.cfg.use_ncm_plan_steer and self.has_ncm_attn)
        c_plan: torch.Tensor | None = None
        ncm_losses: list[torch.Tensor] = []
        early_partial: torch.Tensor | None = None
        early_hist: list[torch.Tensor] | None = None
        early_h_mid: torch.Tensor | None = None
        early_c_plan: torch.Tensor | None = None
        early_b = (
            x.size(0)
            if early_batch_size is None
            else max(1, min(int(early_batch_size), x.size(0)))
        )

        def _call_layer(
            ly: SeedV0Layer,
            p_in: torch.Tensor,
            hist_in: list[torch.Tensor],
            *,
            attn_res_q_ov: BlockAttnResQuery | None = None,
            moe_res_q_ov: BlockAttnResQuery | None = None,
            attn_scale_ov: torch.Tensor | None = None,
            moe_scale_ov: torch.Tensor | None = None,
            loop_router_bias_ov: torch.Tensor | None = None,
            accum_moe_counts: bool = False,
            x0_scale: float = 1.0,
            prev_qk: tuple[torch.Tensor, torch.Tensor] | None = None,
            loop_pass_idx: int = 0,
            want_aux: bool = False,
            want_ncm: bool = False,
            cp_in: torch.Tensor | None = None,
            want_cp: bool = False,
            bm_ov: Any = None,
            use_bm_ov: bool = False,
            x0_ov: torch.Tensor | None = None,
            v0_ov: list[torch.Tensor] | None = None,
            k0_ov: list[torch.Tensor] | None = None,
            use_kv_ov: bool = False,
            rope_ov: tuple[torch.Tensor, torch.Tensor] | None = None,
            use_rope_ov: bool = False,
        ) -> tuple[
            torch.Tensor,
            list[torch.Tensor],
            list[torch.Tensor],
            tuple[torch.Tensor, torch.Tensor] | None,
            torch.Tensor | None,
            torch.Tensor | None,
        ]:
            is_ncm = isinstance(ly.attn, RingNCMAttn)
            r_ncm = bool(want_ncm and is_ncm)
            r_cp = bool(want_cp and is_ncm)
            res = ly(
                p_in,
                hist_in,
                v0_list=(v0_ov if use_kv_ov else v0_list),
                attn_res_q_ov=attn_res_q_ov,
                moe_res_q_ov=moe_res_q_ov,
                attn_scale_ov=attn_scale_ov,
                moe_scale_ov=moe_scale_ov,
                loop_router_bias_ov=loop_router_bias_ov,
                accum_moe_counts=accum_moe_counts,
                block_mask=(bm_ov if use_bm_ov else block_mask),
                x0=(x0_ov if x0_ov is not None else x0),
                x0_scale=x0_scale,
                k0_list=(k0_ov if use_kv_ov else k0_list),
                prev_qk=prev_qk,
                c_plan=cp_in,
                rope_cos_sin=(rope_ov if use_rope_ov else rope_cos_sin),
                is_causal=is_causal,
                attn_mask=(None if use_bm_ov else attn_mask),
                loop_pass_idx=loop_pass_idx,
                return_aux=want_aux,
                return_ncm_loss=r_ncm,
                return_c_plan=r_cp,
            )
            p_out = res[0]
            vr_out = res[1]
            kr_out: list[torch.Tensor] = []
            qk_out: tuple[torch.Tensor, torch.Tensor] | None = None
            nl_out: torch.Tensor | None = None
            cp_out: torch.Tensor | None = cp_in
            idx_r = 2
            if want_aux:
                kr_out = res[idx_r]
                qk_out = res[idx_r + 1]
                idx_r += 2
            if r_ncm:
                nl_out = res[idx_r]
                idx_r += 1
            if r_cp:
                cp_out = res[idx_r]
            return p_out, vr_out, kr_out, qk_out, nl_out, cp_out

        if self.is_looped:
            n_pre = len(self.block_layers[0])
            n_core = len(self.block_layers[1])
            for pi, ly in enumerate(self.block_layers[0]):
                partial, v_raws, k_raws, _, nl, c_plan = _call_layer(
                    ly,
                    partial,
                    block_hist,
                    want_aux=need_attn_aux,
                    want_ncm=collect_ncm,
                    cp_in=c_plan,
                    want_cp=carry_c_plan,
                )
                if nl is not None:
                    ncm_losses.append(nl)
                if self.cfg.use_key_residual and k0_list is None and len(k_raws) > 0:
                    k0_list = k_raws
                if self.cfg.use_value_residual and v0_list is None and len(v_raws) > 0:
                    v0_list = v_raws
                if ple_all is not None and self.ple_bank is not None:
                    partial = self.ple_bank.apply_layer(
                        pi, partial, ple_all, gate_scale=ple_drop_scale, visual_mask=visual_mask
                    )
            block_hist.append(partial)
            partial = self._apply_engram_site(0, partial, bank_embs, bank_gates, visual_mask)
            h_pre_tok = partial
            use_hg = self.core_hourglass is not None
            if use_hg:
                assert self.core_hourglass is not None
                hg_doc_ids: torch.Tensor | None = None
                if eod_id is not None and idx is not None:
                    eod_prev = F.pad((idx[:, :-1] == int(eod_id)).to(torch.int32), (1, 0), value=0)
                    hg_doc_ids = eod_prev.cumsum(dim=1)
                core_partial = self.core_hourglass.downsample(h_pre_tok, doc_ids=hg_doc_ids)
                core_hist: list[torch.Tensor] = [core_partial]
                core_x0 = core_partial
                core_v0: list[torch.Tensor] | None = None
                core_k0: list[torch.Tensor] | None = None
                pre_val_gate: tuple[torch.Tensor, torch.Tensor] | None = (
                    self.loop_prelude.prepare_prelude(core_partial)
                    if self.loop_prelude is not None
                    else None
                )
            else:
                core_partial = partial
                core_hist = block_hist
                core_x0 = x0
                core_v0 = v0_list
                core_k0 = k0_list
                pre_val_gate = (
                    self.loop_prelude.prepare_prelude(partial) if self.loop_prelude is not None else None
                )
            ouro_loop_snaps: list[
                tuple[int, torch.Tensor, list[torch.Tensor], torch.Tensor | None, torch.Tensor | None]
            ] = []
            loop_qk_cache: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * n_core

            limit = self.active_loop_limit()
            last_idx = max(0, limit - 1)
            norm_cap = float(self.cfg.loop_extrap_norm_cap)
            need_anchor = (cur_loops > limit) and (norm_cap > 0.0)
            anchor_rms: torch.Tensor | None = None
            ple_loop_gamma = (
                float(self.ple_bank.cfg.loop_decay_gamma) if self.ple_bank is not None else 1.0
            )
            outer_grad = torch.is_grad_enabled()
            bptt_k = int(loop_bptt_depth)
            for r in range(cur_loops):
                ad_idx, is_extrap, scale = self.resolve_loop_pass(r)
                skip_grad = outer_grad and bptt_k > 0 and (r < (cur_loops - bptt_k))
                with torch.no_grad() if skip_grad else contextlib.nullcontext():
                    if pre_val_gate is not None and r >= 1:
                        core_partial = self.loop_prelude.inject(
                            core_partial, pre_val_gate[0], pre_val_gate[1], ad_idx, scale=scale
                        )
                    ad = self.loop_adapters[ad_idx]
                    if not (is_extrap and self.cfg.loop_extrap_skip_step_bias):
                        sb = ad.step_bias(core_partial.dtype)
                        core_partial = core_partial + (sb * scale if scale != 1.0 else sb)
                    ple_r_scale = ple_drop_scale * ((ple_loop_gamma**r) * scale)
                    for i, ly in enumerate(self.block_layers[1]):
                        a_sc = ad.attn_scales[i] * scale if scale != 1.0 else ad.attn_scales[i]
                        m_sc = ad.moe_scales[i] * scale if scale != 1.0 else ad.moe_scales[i]
                        lrb = (
                            ad.alpha_loop_router_biases[i]
                            if (self.cfg.use_loop_moe_bias and len(ad.alpha_loop_router_biases) > i)
                            else None
                        )
                        use_prev_state = bool(
                            self.cfg.use_cross_loop_attn or isinstance(ly.attn, RingConvNeXt1D)
                        )
                        core_partial, v_raws, k_raws, cur_qk, nl, c_plan = _call_layer(
                            ly,
                            core_partial,
                            core_hist,
                            attn_res_q_ov=ad.attn_res_qs[i],
                            moe_res_q_ov=ad.moe_res_qs[i],
                            attn_scale_ov=a_sc,
                            moe_scale_ov=m_sc,
                            loop_router_bias_ov=lrb,
                            accum_moe_counts=(r > 0),
                            x0_scale=scale,
                            prev_qk=loop_qk_cache[i] if use_prev_state else None,
                            loop_pass_idx=ad_idx,
                            want_aux=need_attn_aux,
                            want_ncm=collect_ncm,
                            cp_in=c_plan,
                            want_cp=carry_c_plan,
                            bm_ov=core_block_mask,
                            use_bm_ov=use_hg,
                            x0_ov=(core_x0 if use_hg else None),
                            v0_ov=core_v0,
                            k0_ov=core_k0,
                            use_kv_ov=use_hg,
                            rope_ov=None,
                            use_rope_ov=use_hg,
                        )
                        if nl is not None:
                            ncm_losses.append(nl)
                        if self.cfg.use_key_residual and core_k0 is None and len(k_raws) > 0:
                            core_k0 = k_raws
                            if not use_hg:
                                k0_list = k_raws
                        if use_prev_state:
                            loop_qk_cache[i] = cur_qk
                        if self.cfg.use_value_residual and core_v0 is None and len(v_raws) > 0:
                            core_v0 = v_raws
                            if not use_hg:
                                v0_list = v_raws
                        if (not use_hg) and ple_all is not None and self.ple_bank is not None:
                            core_partial = self.ple_bank.apply_layer(
                                n_pre + i,
                                core_partial,
                                ple_all,
                                gate_scale=ple_r_scale,
                                visual_mask=visual_mask,
                            )
                    if need_anchor and r == last_idx:
                        anchor_rms = (
                            core_partial.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                        )
                    elif is_extrap and need_anchor and anchor_rms is not None:
                        cur_rms = (
                            core_partial.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                        )
                        ratio = ((anchor_rms * norm_cap) / cur_rms).clamp_max(1.0).to(core_partial.dtype)
                        core_partial = core_partial * ratio
                    if is_extrap and self.cfg.loop_extrap_replace_hist:
                        core_hist[-1] = core_partial
                    else:
                        core_hist.append(core_partial)
                    if (not use_hg) and r == 0:
                        core_partial = self._apply_engram_site(
                            1, core_partial, bank_embs, bank_gates, visual_mask
                        )
                        h_mid = core_partial
                    if loop_plan_fn is not None and r < cur_loops - 1:
                        core_partial = core_partial + loop_plan_fn(core_partial).to(core_partial.dtype)
                if return_loop_vocabs and (r + 1) >= int(loop_vocab_min_r) and r < cur_loops - 1:
                    if use_hg:
                        assert self.core_hourglass is not None
                        snap_tok = self._apply_engram_site(
                            1,
                            self.core_hourglass.upsample(core_partial, h_pre_tok),
                            bank_embs,
                            bank_gates,
                            visual_mask,
                        )
                        ouro_loop_snaps.append((r, snap_tok, [*block_hist, snap_tok], h_pre_tok, c_plan))
                    else:
                        ouro_loop_snaps.append((r, core_partial, list(core_hist), h_mid, c_plan))
                if return_early_vocab and cur_loops >= int(early_min_loops) and r == cur_loops - 2:
                    if use_hg:
                        assert self.core_hourglass is not None
                        early_tok = self._apply_engram_site(
                            1,
                            self.core_hourglass.upsample(core_partial[:early_b], h_pre_tok[:early_b]),
                            [b[:early_b] for b in bank_embs],
                            bank_gates,
                            visual_mask[:early_b] if visual_mask is not None else None,
                        )
                        early_partial = early_tok
                        early_hist = [*[h[:early_b] for h in block_hist], early_tok]
                        early_h_mid = h_pre_tok[:early_b]
                        early_c_plan = c_plan[:early_b] if c_plan is not None else None
                    else:
                        early_partial = core_partial[:early_b]
                        early_hist = [h[:early_b] for h in core_hist]
                        early_h_mid = h_mid[:early_b] if h_mid is not None else None
                        early_c_plan = c_plan[:early_b] if c_plan is not None else None

            if use_hg:
                assert self.core_hourglass is not None
                partial = self.core_hourglass.upsample(core_partial, h_pre_tok)
                partial = self._apply_engram_site(1, partial, bank_embs, bank_gates, visual_mask)
                h_mid = h_pre_tok
                block_hist.append(partial)
            else:
                partial = core_partial
                block_hist = core_hist

            final_pre_coda_partial = partial
            for ci, ly in enumerate(self.block_layers[2]):
                partial, _, _, _, nl, c_plan = _call_layer(
                    ly,
                    partial,
                    block_hist,
                    want_aux=False,
                    want_ncm=collect_ncm,
                    cp_in=c_plan,
                    want_cp=carry_c_plan,
                )
                if nl is not None:
                    ncm_losses.append(nl)
                if ple_all is not None and self.ple_bank is not None:
                    partial = self.ple_bank.apply_layer(
                        n_pre + n_core + ci,
                        partial,
                        ple_all,
                        gate_scale=ple_drop_scale,
                        visual_mask=visual_mask,
                    )
            block_hist.append(partial)
        else:
            site_map = {int(b): s for s, b in enumerate(self.cfg.engram_sites)}
            mid_blk = (
                int(self.cfg.backout_block_idx)
                if int(self.cfg.backout_block_idx) >= 0
                else (len(self.block_layers) - 1) // 2
            )
            phys_idx = 0
            prev_blk_qks: list[tuple[torch.Tensor, torch.Tensor] | None] = []
            prev_blk_kinds: list[str] = []
            for bi, blk in enumerate(self.block_layers):
                same_len = (len(blk) == len(prev_blk_qks)) and len(blk) > 0
                cur_blk_qks: list[tuple[torch.Tensor, torch.Tensor] | None] = []
                cur_blk_kinds: list[str] = []
                for loc_i, ly in enumerate(blk):
                    use_prev_state = bool(
                        self.cfg.use_cross_loop_attn or isinstance(ly.attn, RingConvNeXt1D)
                    )
                    pqk = (
                        prev_blk_qks[loc_i]
                        if (
                            use_prev_state
                            and same_len
                            and loc_i < len(prev_blk_kinds)
                            and prev_blk_kinds[loc_i] == ly.attn_kind
                        )
                        else None
                    )
                    partial, v_raws, k_raws, cur_qk, nl, c_plan = _call_layer(
                        ly,
                        partial,
                        block_hist,
                        prev_qk=pqk,
                        want_aux=need_attn_aux,
                        want_ncm=collect_ncm,
                        cp_in=c_plan,
                        want_cp=carry_c_plan,
                    )
                    cur_blk_qks.append(cur_qk if use_prev_state else None)
                    cur_blk_kinds.append(ly.attn_kind)
                    if nl is not None:
                        ncm_losses.append(nl)
                    if self.cfg.use_key_residual and k0_list is None and len(k_raws) > 0:
                        k0_list = k_raws
                    if self.cfg.use_value_residual and v0_list is None and len(v_raws) > 0:
                        v0_list = v_raws
                    if ple_all is not None and self.ple_bank is not None:
                        partial = self.ple_bank.apply_layer(
                            phys_idx,
                            partial,
                            ple_all,
                            gate_scale=ple_drop_scale,
                            visual_mask=visual_mask,
                        )
                    phys_idx += 1
                prev_blk_qks = cur_blk_qks
                prev_blk_kinds = cur_blk_kinds
                block_hist.append(partial)
                if bi in site_map:
                    partial = self._apply_engram_site(
                        site_map[bi], partial, bank_embs, bank_gates, visual_mask
                    )
                if bi == mid_blk:
                    h_mid = partial

        if self.cfg.use_backout and h_mid is not None and hasattr(self, "backout_alphas"):
            partial = partial - _scale_by_ring_alphas(
                h_mid, self.backout_alphas, self.cfg.d_ring
            ).to(partial.dtype)

        h_vocab = self._project_to_vocab_space(partial)
        if self.ncm_head_film is not None and c_plan is not None:
            h_vocab = self.ncm_head_film(h_vocab, c_plan)
        if return_loop_vocabs and self.is_looped:
            n_pre = len(self.block_layers[0])
            n_core = len(self.block_layers[1])
            loop_vocabs: list[torch.Tensor] = []
            exit_logits: list[torch.Tensor] = []
            for r_snap, p_snap, hist_snap, hmid_snap, cp_snap in ouro_loop_snaps:
                if self.ouro_exit_gate is not None:
                    exit_logits.append(self.ouro_exit_gate(p_snap, r_snap))
                ep = p_snap
                ecp = cp_snap
                for ci, ly in enumerate(self.block_layers[2]):
                    ep, _, _, _, _, ecp = _call_layer(
                        ly,
                        ep,
                        hist_snap,
                        accum_moe_counts=True,
                        want_aux=False,
                        want_ncm=False,
                        cp_in=ecp,
                        want_cp=carry_c_plan,
                    )
                    if ple_all is not None and self.ple_bank is not None:
                        ep = self.ple_bank.apply_layer(
                            n_pre + n_core + ci,
                            ep,
                            ple_all,
                            gate_scale=ple_drop_scale,
                            visual_mask=visual_mask,
                        )
                if self.cfg.use_backout and hmid_snap is not None and hasattr(self, "backout_alphas"):
                    ep = ep - _scale_by_ring_alphas(
                        hmid_snap, self.backout_alphas, self.cfg.d_ring
                    ).to(ep.dtype)
                ehv = self._project_to_vocab_space(ep)
                if self.ncm_head_film is not None and ecp is not None:
                    ehv = self.ncm_head_film(ehv, ecp)
                loop_vocabs.append(ehv)
            if self.ouro_exit_gate is not None:
                exit_logits.append(self.ouro_exit_gate(final_pre_coda_partial, cur_loops - 1))
            loop_vocabs.append(h_vocab)
            vocabs_stack = torch.stack(loop_vocabs, dim=0)
            logits_stack = (
                torch.stack(exit_logits, dim=0)
                if exit_logits
                else torch.zeros(
                    (len(loop_vocabs), x.size(0), x.size(1)),
                    device=x.device,
                    dtype=torch.float32,
                )
            )
            return h_vocab, partial, vocabs_stack, logits_stack
        if not return_early_vocab:
            if return_attn_aux:
                aux_out = (
                    sum(ncm_losses[1:], ncm_losses[0]) / float(len(ncm_losses))
                    if ncm_losses
                    else x.new_zeros((), dtype=torch.float32)
                )
                return h_vocab, partial, aux_out
            return h_vocab, partial

        early_h_vocab: torch.Tensor | None = None
        if early_partial is not None and early_hist is not None and self.is_looped:
            n_pre = len(self.block_layers[0])
            n_core = len(self.block_layers[1])
            ep = early_partial
            e_v0 = [v[:early_b] for v in v0_list] if v0_list is not None else None
            e_k0 = [k[:early_b] for k in k0_list] if k0_list is not None else None
            e_x0 = x0[:early_b]
            e_ple = ple_all[:early_b] if ple_all is not None else None
            e_vmask = visual_mask[:early_b] if visual_mask is not None else None
            e_bmask = block_mask if early_b == x.size(0) else None
            e_cp = early_c_plan
            for ci, ly in enumerate(self.block_layers[2]):
                if carry_c_plan and isinstance(ly.attn, RingNCMAttn):
                    ep, _, e_cp = ly(
                        ep,
                        early_hist,
                        v0_list=e_v0,
                        accum_moe_counts=True,
                        block_mask=e_bmask,
                        x0=e_x0,
                        k0_list=e_k0,
                        c_plan=e_cp,
                        return_c_plan=True,
                    )
                else:
                    ep, _ = ly(
                        ep,
                        early_hist,
                        v0_list=e_v0,
                        accum_moe_counts=True,
                        block_mask=e_bmask,
                        x0=e_x0,
                        k0_list=e_k0,
                        c_plan=e_cp,
                    )
                if e_ple is not None and self.ple_bank is not None:
                    ep = self.ple_bank.apply_layer(
                        n_pre + n_core + ci,
                        ep,
                        e_ple,
                        gate_scale=ple_drop_scale,
                        visual_mask=e_vmask,
                    )
            if self.cfg.use_backout and early_h_mid is not None and hasattr(self, "backout_alphas"):
                ep = ep - _scale_by_ring_alphas(
                    early_h_mid, self.backout_alphas, self.cfg.d_ring
                ).to(ep.dtype)
            early_h_vocab = self._project_to_vocab_space(ep)
            if self.ncm_head_film is not None and e_cp is not None:
                early_h_vocab = self.ncm_head_film(early_h_vocab, e_cp)
        return h_vocab, partial, early_h_vocab

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        return_logits: bool = True,
        n_loops: int | None = None,
        bank_gates: torch.Tensor | None = None,
        active_engrams: Sequence[str] | None = None,
        visual_embeds: torch.Tensor | None = None,
        visual_mask: torch.Tensor | None = None,
        enable_ple: bool = True,
        ignore_index: int = -100,
        use_fp8_lm_head: bool = False,
        block_mask: Any = None,
        core_block_mask: Any = None,
        eod_id: int | None = None,
        loop_bptt_depth: int = 0,
        loop_plan_fn: Any = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        h_vocab, _ = self.run_trunk(
            idx,
            n_loops=n_loops,
            bank_gates=bank_gates,
            active_engrams=active_engrams,
            visual_embeds=visual_embeds,
            visual_mask=visual_mask,
            enable_ple=enable_ple,
            block_mask=block_mask,
            core_block_mask=core_block_mask,
            eod_id=eod_id,
            loop_bptt_depth=loop_bptt_depth,
            loop_plan_fn=loop_plan_fn,
        )
        w_lm = self._lm_head_weight()
        if targets is not None and not return_logits:
            loss = chunked_linear_ce(
                h_vocab,
                w_lm,
                targets,
                ignore_index=ignore_index,
                use_fp8=use_fp8_lm_head,
            )
            return None, loss
        logits = F.linear(h_vocab, w_lm.to(h_vocab.dtype))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.float().reshape(-1, self.vocab_size),
                targets.long().reshape(-1),
                ignore_index=ignore_index,
            )
        return logits, loss

    def export_topology(self) -> dict[str, Any]:
        blocks_meta = []
        for blk in self.block_layers:
            b_meta = []
            for ly in blk:
                use_moe = isinstance(ly.moe, SparseQuatMoE)
                l_meta: dict[str, Any] = {
                    "attn_kind": ly.attn_kind,
                    "n_head_groups": ly.attn.n_head_groups,
                    "has_pre_add": len(ly.pre_add_rings) > 0,
                    "use_moe": use_moe,
                    "k_hub": ly.moe.shared_hub.k_hub if use_moe else ly.moe.k_hub,
                }
                if isinstance(ly.attn, RingConvNeXt1D):
                    l_meta["conv_max_passes"] = len(ly.attn.dw_fine_weights)
                    l_meta["conv_base_d_mix"] = int(ly.attn.d_mix)
                    if len(ly.attn.extra_groups) > 0:
                        l_meta["conv_extra_d_mix"] = [
                            int(eg.d_mix) for eg in ly.attn.extra_groups
                        ]
                if use_moe:
                    assert isinstance(ly.moe, SparseQuatMoE)
                    l_meta["experts"] = [{"kind": "leaf", "in_rings": e.in_rings} for e in ly.moe.experts]
                    l_meta["gated_experts"] = [
                        {"kind": "leaf", "in_rings": e.in_rings} for e in ly.moe.gated_experts
                    ]
                b_meta.append(l_meta)
            blocks_meta.append(b_meta)
        return {
            "cfg": asdict(self.cfg),
            "budget": asdict(self.budget),
            "blocks": blocks_meta,
            "n_loop_adapters": len(self.loop_adapters),
            "max_trained_loops": self.trained_loop_passes,
            "engram_specs": [],
        }

    def save_safetensors_dir(
        self,
        out_dir: str | Path,
        *,
        tag: str,
        stage: str,
        tokens_seen: int,
        step: int,
        notes: str = "",
        extra: dict[str, Any] | None = None,
    ) -> Path:
        from safetensors.torch import save_file  # type: ignore[import-not-found]

        dst = Path(out_dir)
        dst.mkdir(parents=True, exist_ok=True)
        sd = {
            k: v.detach().cpu().contiguous()
            for k, v in self.state_dict().items()
            if not k.startswith("engram_banks.") and not k.startswith("ple_bank.")
        }
        save_file(sd, str(dst / "model.safetensors"))

        engram_dir = dst / "engrams"
        for bank in self.engram_banks:
            bank.save_safetensors(engram_dir)
        if self.ple_bank is not None:
            self.ple_bank.save_safetensors(dst)

        meta: dict[str, Any] = {
            "architecture": "model1_seed_v0",
            "tag": tag,
            "stage": stage,
            "notes": notes,
            "tokens_seen": int(tokens_seen),
            "step": int(step),
            "backbone_params": sum(v.numel() for v in sd.values()),
            "tokenizer_path": "tokenizer/tokenizer_config.json",
            "topology": self.export_topology(),
        }
        if extra:
            meta["extra"] = extra
        (dst / "config.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return dst

    @classmethod
    def load_safetensors_dir(
        cls,
        ckpt_dir: str | Path,
        *,
        device: torch.device | str = "cpu",
        load_engrams: bool = True,
    ) -> tuple[SeedV0Model, dict[str, Any]]:
        from safetensors.torch import load_file  # type: ignore[import-not-found]

        root = Path(ckpt_dir)
        meta: dict[str, Any] = json.loads((root / "config.json").read_text(encoding="utf-8"))
        topo = meta["topology"]
        cfg = SeedV0Config.from_dict(topo["cfg"])
        budget = SeedV0Budget.from_dict(topo.get("budget", {}))
        model = cls(cfg=cfg, budget=budget)

        # Reconstruct non-uniform unrolled block lengths if topology blocks differ from even split
        topo_blocks = topo.get("blocks", [])
        if (
            not model.is_looped
            and topo_blocks
            and [len(b) for b in model.block_layers] != [len(b) for b in topo_blocks]
        ):
            rebuilt = nn.ModuleList()
            for b_meta in topo_blocks:
                bl = nn.ModuleList()
                for l_meta in b_meta:
                    bl.append(
                        SeedV0Layer(
                            model.cfg,
                            use_moe=bool(l_meta.get("use_moe", True)),
                            zero_init_gates=False,
                            attn_kind=str(l_meta.get("attn_kind", "gqa")),
                        )
                    )
                rebuilt.append(bl)
            model.block_layers = rebuilt

        # Match dynamically grown loop adapters, head groups, hub chunks, pre_add & partial-ring experts
        n_saved_ad = int(topo.get("n_loop_adapters", len(model.loop_adapters)))
        if model.is_looped and n_saved_ad > len(model.loop_adapters):
            model.grow_loop_adapters_(n_saved_ad - len(model.loop_adapters))

        for bi, b_meta in enumerate(topo_blocks):
            for li, l_meta in enumerate(b_meta):
                ly = model.block_layers[bi][li]
                saved_ak = l_meta.get("attn_kind")
                if saved_ak is not None and str(saved_ak) != ly.attn_kind:
                    ly = SeedV0Layer(
                        model.cfg,
                        use_moe=bool(l_meta.get("use_moe", True)),
                        zero_init_gates=False,
                        attn_kind=str(saved_ak),
                    )
                    model.block_layers[bi][li] = ly
                if isinstance(ly.attn, RingConvNeXt1D):
                    saved_base_dmix = l_meta.get("conv_base_d_mix")
                    saved_extra_dmix = list(l_meta.get("conv_extra_d_mix", []))
                    if (
                        saved_base_dmix is not None
                        and int(saved_base_dmix) != int(ly.attn.d_mix)
                    ):
                        ly.attn = RingConvNeXt1D(
                            cfg.n_rings,
                            cfg.d_ring,
                            cfg.n_heads,
                            cfg.n_layers,
                            n_head_groups=max(1, int(l_meta.get("n_head_groups", cfg.n_head_groups)) - len(saved_extra_dmix)),
                            conv_expand=cfg.convnext_expand,
                            max_passes=int(l_meta.get("conv_max_passes", len(ly.attn.dw_fine_weights))),
                            use_fp8=cfg.use_fp8,
                            base_d_mix_override=int(saved_base_dmix),
                        )
                    saved_mp = int(l_meta.get("conv_max_passes", len(ly.attn.dw_fine_weights)))
                    if saved_mp > len(ly.attn.dw_fine_weights):
                        ly.attn.grow_loop_passes_(saved_mp - len(ly.attn.dw_fine_weights))
                    elif saved_mp < len(ly.attn.dw_fine_weights):
                        ly.attn.dw_fine_weights = nn.ParameterList(
                            list(ly.attn.dw_fine_weights)[:saved_mp]
                        )
                        ly.attn.dw_med_weights = nn.ParameterList(
                            list(ly.attn.dw_med_weights)[:saved_mp]
                        )
                        ly.attn.max_passes = saved_mp
                    for eg_dmix in saved_extra_dmix:
                        ly.attn.grow_heads_(1, group_d_mix=int(eg_dmix))
                if l_meta.get("has_pre_add", False) and len(ly.pre_add_rings) == 0:
                    ly.pre_add_rings = nn.ParameterList(
                        [nn.Parameter(torch.zeros(cfg.d_ring, dtype=torch.float32)) for _ in range(cfg.n_rings)]
                    )
                    ly.pre_add_alphas = nn.ParameterList(
                        [nn.Parameter(torch.ones(1, dtype=torch.float32)) for _ in range(cfg.n_rings)]
                    )
                if isinstance(ly.attn, RingGQA) and l_meta.get("n_head_groups", 1) > ly.attn.n_head_groups:
                    ly.attn.grow_heads_(l_meta["n_head_groups"] - ly.attn.n_head_groups)
                if isinstance(ly.moe, SparseQuatMoE):
                    if l_meta.get("k_hub", 1) > ly.moe.shared_hub.k_hub:
                        ly.moe.shared_hub.grow_hub_(l_meta["k_hub"] - ly.moe.shared_hub.k_hub)
                    for ei, em in enumerate(l_meta.get("experts", [])):
                        if ei < len(ly.moe.experts) and em.get("in_rings", cfg.n_rings) != cfg.n_rings:
                            ly.moe.experts[ei] = ExpertLeaf(
                                int(em["in_rings"]), cfg.d_ring, cfg.d_exp, cfg.n_layers, cfg.mlp_mode
                            )
                elif isinstance(ly.moe, SharedQuatHub) and l_meta.get("k_hub", 1) > ly.moe.k_hub:
                    ly.moe.grow_hub_(l_meta["k_hub"] - ly.moe.k_hub)

        sd = load_file(str(root / "model.safetensors"), device="cpu")
        model.load_state_dict(sd, strict=True)
        saved_mtl = int(topo.get("max_trained_loops", 0))
        if model.is_looped and saved_mtl > 0:
            model._max_trained_loops = min(saved_mtl, len(model.loop_adapters))
        else:
            model.infer_trained_loop_passes_()
        model = model.to(device)

        if load_engrams and (root / "engrams").is_dir():
            for meta_file in sorted((root / "engrams").glob("*.json")):
                bank = EngramBank.load_safetensors(meta_file, device=device)
                model.attach_engram_bank_(bank, zero_init=False)

        if (root / "ple_config.json").exists() and (root / "ple.safetensors").exists():
            ple_bank = PerLayerEmbeddingBank.load_safetensors(root, device=device)
            model.attach_ple_bank_(ple_bank)

        return model, meta
