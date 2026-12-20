"""Optimization geometry compute multipliers: Curvature-Filtered Eigen-SWA + RMS-65 & Symmetry Teleportation.

Implements two zero-inference-overhead training multipliers tailored to `SeedV0Model` and `BatchedMuonAdamW`:
  1. **Eigen-SWA + RMS-65** (Fermion Research):
     - Curvature-filtered trailing weight averaging (`lam = lam_min + (lam_max - lam_min) * sigmoid(zscore(log(v)))`):
       averages aggressively along flat/noisy directions while keeping sharp high-curvature directions near `theta_T`.
     - Diagonal curvature via AdamW `exp_avg_sq`, plus full 2-sided Kronecker Gram eigenbasis filtering
       (`L = EMA(G G^T)`, `R = EMA(G^T G)`) for 2D Polar-Express/NS-5 Muon matrices (`256x256`, `256x512`).
     - Partial row-norm restoration (`RMS-65`, `strength=0.65`) to recover averaging norm shrinkage.
  2. **Exact Loss-Preserving Cross-Layer Symmetry Teleportation**:
     - **Block-4 `QuatGP` Teleportation (`teleport_quat_gp_`)** for `SparseQuatMoE` experts and `SharedQuatHub`:
       scales 4-channel quaternion groups `W_v[4q:4q+4] *= c_q`, `W_o[4q:4q+4] *= c_q^{-1}` to equalize
       gradient-to-weight ratios while preserving `0.5 * quat_mul(silu(u), v) @ W_o` identically to FP64
       machine precision (`Delta L = 0`), with covariant Muon `buf` and AdamW `exp_avg` / `exp_avg_sq` transport.
     - **Standard `SwiGLU` Teleportation (`teleport_swiglu_`)** for `NativePatchViT` and `MultiTokenPredictionHead`.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from experiments.seed_v0_cpt.model import ExpertLeaf, SeedV0Model, SharedQuatHub, SparseQuatMoE


def curvature_filter_weights(
    curvature: torch.Tensor,
    *,
    lam_min: float = 0.10,
    lam_max: float = 0.70,
    temp: float = 1.0,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Map curvature proxy `v >= 0` to per-coordinate SWA retention weight `lam in [lam_min, lam_max]`.

    High curvature (`log(v) >> mean`) -> `lam -> lam_max` (stay close to final iterate `theta_T`).
    Low curvature (`log(v) << mean`) -> `lam -> lam_min` (average heavily toward `theta_swa`).
    """
    if curvature.numel() <= 1:
        mid = 0.5 * (float(lam_min) + float(lam_max))
        return torch.full_like(curvature, mid, dtype=torch.float32)
    lv = torch.log(curvature.float().clamp_min(float(eps)))
    mean = lv.mean()
    std = lv.std(unbiased=False)
    z = torch.zeros_like(lv) if float(std.item()) < 1e-6 else (lv - mean) / std.clamp_min(1e-6)
    t_safe = max(1e-4, float(temp))
    return float(lam_min) + (float(lam_max) - float(lam_min)) * torch.sigmoid(z / t_safe)


@torch.no_grad()
def restore_rms_rows_(
    w_out: torch.Tensor,
    target_rms: torch.Tensor,
    *,
    strength: float = 0.65,
    eps: float = 1e-8,
) -> torch.Tensor:
    """In-place partial per-row RMS restoration (`RMS-65` when `strength=0.65`) for 2D+ weight tensors."""
    if strength <= 0.0 or w_out.ndim < 2:
        return w_out
    w32 = w_out.float()
    cur_rms = w32.pow(2).mean(dim=-1, keepdim=True).sqrt()
    tgt = target_rms.to(device=w_out.device, dtype=torch.float32)
    valid = (cur_rms > eps) & (tgt > eps)
    ratio = torch.where(valid, tgt / cur_rms.clamp_min(eps), torch.ones_like(cur_rms))
    scale = 1.0 + float(strength) * (ratio - 1.0)
    w_out.mul_(scale.to(dtype=w_out.dtype))
    return w_out


@torch.no_grad()
def apply_eigen_swa_adamw(
    theta_final: torch.Tensor,
    theta_swa: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    *,
    target_rms: torch.Tensor | None = None,
    lam_min: float = 0.10,
    lam_max: float = 0.70,
    rms_strength: float = 0.65,
    temp: float = 1.0,
) -> tuple[torch.Tensor, float]:
    """Apply diagonal curvature-filtered Eigen-SWA + optional RMS-65 restoration."""
    lam = curvature_filter_weights(
        exp_avg_sq.to(device=theta_final.device),
        lam_min=lam_min,
        lam_max=lam_max,
        temp=temp,
    )
    t_f = theta_final.float()
    t_s = theta_swa.to(device=theta_final.device, dtype=torch.float32)
    w_new = t_s + lam * (t_f - t_s)
    if target_rms is not None and rms_strength > 0.0 and w_new.ndim >= 2:
        restore_rms_rows_(w_new, target_rms, strength=rms_strength)
    return w_new.to(dtype=theta_final.dtype), float(lam.mean().item())


@torch.no_grad()
def apply_eigen_swa_kron(
    theta_final: torch.Tensor,
    theta_swa: torch.Tensor,
    gram_l: torch.Tensor,
    gram_r: torch.Tensor,
    *,
    target_rms: torch.Tensor | None = None,
    lam_min: float = 0.10,
    lam_max: float = 0.70,
    rms_strength: float = 0.65,
    temp: float = 1.0,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, float]:
    """Apply 2-sided Kronecker-factored Eigen-SWA (`L = EMA(G G^T)`, `R = EMA(G^T G)`) + RMS-65."""
    dev = theta_final.device
    gl = gram_l.to(device=dev, dtype=torch.float32)
    gr = gram_r.to(device=dev, dtype=torch.float32)
    gl = 0.5 * (gl + gl.transpose(-1, -2))
    gr = 0.5 * (gr + gr.transpose(-1, -2))

    evals_l, q_l = torch.linalg.eigh(gl)
    evals_r, q_r = torch.linalg.eigh(gr)
    v_rot = evals_l.clamp_min(eps).unsqueeze(1) * evals_r.clamp_min(eps).unsqueeze(0)
    lam_rot = curvature_filter_weights(
        v_rot, lam_min=lam_min, lam_max=lam_max, temp=temp, eps=eps
    )

    t_f = theta_final.float()
    t_s = theta_swa.to(device=dev, dtype=torch.float32)
    delta = t_f - t_s
    delta_rot = q_l.transpose(-1, -2) @ delta @ q_r
    delta_filt = q_l @ (lam_rot * delta_rot) @ q_r.transpose(-1, -2)
    w_new = t_s + delta_filt
    if target_rms is not None and rms_strength > 0.0 and w_new.ndim >= 2:
        restore_rms_rows_(w_new, target_rms, strength=rms_strength)
    return w_new.to(dtype=theta_final.dtype), float(lam_rot.mean().item())


class EigenSWATracker:
    """Tracks trailing FP32 SWA/EMA weights, row-RMS targets, and optional Muon Kronecker Grams.

    Usage:
        tracker = EigenSWATracker(start_step=int(0.8 * total_steps), gram_every=10)
        # inside training loop, after backward() (before optimizer.zero_grad()):
        tracker.update_grams(model, optimizer, step=step_i)
        # after optimizer.step():
        tracker.update_weights(model, step=step_i)
        # at end of run (before saving checkpoint):
        stats = tracker.apply_(model, optimizer)
    """

    def __init__(
        self,
        *,
        start_step: int = 1,
        mode: str = "swa",
        ema_decay: float = 0.99,
        gram_start_step: int | None = None,
        gram_every: int = 10,
        gram_beta: float = 0.95,
        max_kron_dim: int = 1024,
        offload_to_cpu: bool = False,
    ) -> None:
        if mode not in ("swa", "ema"):
            raise ValueError(f"Unsupported EigenSWATracker mode={mode!r}; expected 'swa' or 'ema'")
        self.start_step = int(start_step)
        self.mode = str(mode)
        self.ema_decay = float(ema_decay)
        self.gram_start_step = int(start_step if gram_start_step is None else gram_start_step)
        self.gram_every = max(1, int(gram_every))
        self.gram_beta = float(gram_beta)
        self.max_kron_dim = int(max_kron_dim)
        self.offload_to_cpu = bool(offload_to_cpu)

        self.weight_count: int = 0
        self.gram_count: int = 0
        self.theta_bar: dict[str, torch.Tensor] = {}
        self.rms_bar: dict[str, torch.Tensor] = {}
        self.gram_l: dict[str, torch.Tensor] = {}
        self.gram_r: dict[str, torch.Tensor] = {}

    def _store_dev(self, p: torch.Tensor) -> torch.device:
        return torch.device("cpu") if self.offload_to_cpu else p.device

    @torch.no_grad()
    def update_weights(self, model: nn.Module, *, step: int) -> bool:
        """Accumulate trailing FP32 parameter average & per-row RMS average when `step >= start_step`."""
        if step < self.start_step:
            return False
        self.weight_count += 1
        alpha = (
            1.0 / float(self.weight_count)
            if self.mode == "swa"
            else (1.0 if self.weight_count == 1 else (1.0 - self.ema_decay))
        )
        for nm, p in model.named_parameters():
            if not p.requires_grad:
                continue
            dst_dev = self._store_dev(p)
            p32 = p.detach().to(device=dst_dev, dtype=torch.float32)
            if nm not in self.theta_bar:
                self.theta_bar[nm] = p32.clone()
            else:
                self.theta_bar[nm].mul_(1.0 - alpha).add_(p32, alpha=alpha)
            if p32.ndim >= 2:
                r32 = p32.pow(2).mean(dim=-1, keepdim=True).sqrt()
                if nm not in self.rms_bar:
                    self.rms_bar[nm] = r32.clone()
                else:
                    self.rms_bar[nm].mul_(1.0 - alpha).add_(r32, alpha=alpha)
        return True

    @torch.no_grad()
    def update_grams(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        step: int,
    ) -> bool:
        """Accumulate lightweight 2-sided Kronecker Gram EMAs `(G G^T, G^T G)` for 2D Muon weights."""
        if step < self.gram_start_step or ((step - self.gram_start_step) % self.gram_every != 0):
            return False
        muon_ids: set[int] = set()
        for pg in optimizer.param_groups:
            if pg.get("kind") in ("muon_2d", "muon_exp_uv", "muon_exp_o"):
                for p in pg["params"]:
                    muon_ids.add(id(p))

        updated_any = False
        beta = self.gram_beta
        for nm, p in model.named_parameters():
            if not p.requires_grad or p.grad is None or p.ndim != 2:
                continue
            if muon_ids and id(p) not in muon_ids:
                continue
            m_dim, n_dim = p.shape
            if m_dim > self.max_kron_dim or n_dim > self.max_kron_dim:
                continue
            g = p.grad.detach().float()
            l_cur = g @ g.transpose(0, 1)
            r_cur = g.transpose(0, 1) @ g
            dst_dev = self._store_dev(p)
            l_cur = l_cur.to(device=dst_dev)
            r_cur = r_cur.to(device=dst_dev)
            if nm not in self.gram_l:
                self.gram_l[nm] = l_cur.clone()
                self.gram_r[nm] = r_cur.clone()
            else:
                self.gram_l[nm].mul_(beta).add_(l_cur, alpha=1.0 - beta)
                self.gram_r[nm].mul_(beta).add_(r_cur, alpha=1.0 - beta)
            updated_any = True

        if updated_any:
            self.gram_count += 1
        return updated_any

    @torch.no_grad()
    def apply_(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        *,
        lam_min: float = 0.10,
        lam_max: float = 0.70,
        rms_strength: float = 0.65,
        temp: float = 1.0,
        use_kron_for_muon: bool = True,
    ) -> dict[str, float]:
        """In-place apply Curvature-Filtered Eigen-SWA + RMS-65 onto `model`."""
        if self.weight_count == 0:
            return {"applied": 0.0}

        n_adamw = 0
        n_kron = 0
        n_buf = 0
        n_plain = 0
        lam_sum = 0.0
        delta_norm_sum = 0.0
        n_total = 0

        for nm, p in model.named_parameters():
            if nm not in self.theta_bar or not p.requires_grad:
                continue
            t_bar = self.theta_bar[nm]
            r_bar = self.rms_bar.get(nm)
            st: dict[str, Any] = optimizer.state.get(p, {}) if optimizer is not None else {}
            orig = p.detach().clone()

            if "exp_avg_sq" in st and isinstance(st["exp_avg_sq"], torch.Tensor):
                w_new, m_lam = apply_eigen_swa_adamw(
                    p.detach(),
                    t_bar,
                    st["exp_avg_sq"],
                    target_rms=r_bar,
                    lam_min=lam_min,
                    lam_max=lam_max,
                    rms_strength=rms_strength,
                    temp=temp,
                )
                n_adamw += 1
            elif use_kron_for_muon and nm in self.gram_l and nm in self.gram_r and p.ndim == 2:
                w_new, m_lam = apply_eigen_swa_kron(
                    p.detach(),
                    t_bar,
                    self.gram_l[nm],
                    self.gram_r[nm],
                    target_rms=r_bar,
                    lam_min=lam_min,
                    lam_max=lam_max,
                    rms_strength=rms_strength,
                    temp=temp,
                )
                n_kron += 1
            elif "buf" in st and isinstance(st["buf"], torch.Tensor):
                w_new, m_lam = apply_eigen_swa_adamw(
                    p.detach(),
                    t_bar,
                    st["buf"].float().square(),
                    target_rms=r_bar,
                    lam_min=lam_min,
                    lam_max=lam_max,
                    rms_strength=rms_strength,
                    temp=temp,
                )
                n_buf += 1
            else:
                mid = 0.5 * (float(lam_min) + float(lam_max))
                w_f = t_bar.to(device=p.device, dtype=torch.float32) * (1.0 - mid) + p.detach().float() * mid
                if r_bar is not None and rms_strength > 0.0 and w_f.ndim >= 2:
                    restore_rms_rows_(w_f, r_bar, strength=rms_strength)
                w_new = w_f.to(dtype=p.dtype)
                m_lam = mid
                n_plain += 1

            p.copy_(w_new)
            lam_sum += m_lam
            delta_norm_sum += float((p.detach().float() - orig.float()).norm().item())
            n_total += 1

        return {
            "applied": 1.0,
            "weight_count": float(self.weight_count),
            "gram_count": float(self.gram_count),
            "n_adamw": float(n_adamw),
            "n_muon_kron": float(n_kron),
            "n_muon_buf": float(n_buf),
            "n_plain": float(n_plain),
            "mean_lam": lam_sum / float(max(1, n_total)),
            "mean_delta_norm": delta_norm_sum / float(max(1, n_total)),
        }


# =============================================================================
# Exact Loss-Preserving Cross-Layer Symmetry Teleportation (QuatGP + SwiGLU)
# =============================================================================


def _get_grad_proxy(
    p: nn.Parameter,
    optimizer: torch.optim.Optimizer | None,
    *,
    use_momentum_if_no_grad: bool = True,
) -> torch.Tensor | None:
    if p.grad is not None:
        return p.grad.detach()
    if use_momentum_if_no_grad and optimizer is not None and p in optimizer.state:
        st = optimizer.state[p]
        if "buf" in st and isinstance(st["buf"], torch.Tensor):
            return st["buf"].detach()
        if "exp_avg" in st and isinstance(st["exp_avg"], torch.Tensor):
            return st["exp_avg"].detach()
    return None


def _compute_balanced_block_scales(
    wv_sq: torch.Tensor,
    gv_sq: torch.Tensor,
    wo_sq: torch.Tensor,
    go_sq: torch.Tensor,
    *,
    alpha: float = 0.5,
    max_ratio: float = 2.0,
    eps: float = 1e-8,
) -> torch.Tensor | None:
    """Compute geometric-mean-1 per-block scales `c_q` equalizing `||G_v[q]||/||W_v[q]||` and `||G_o[q]||/||W_o[q]||`."""
    if float(gv_sq.sum().item()) <= 0.0 or float(go_sq.sum().item()) <= 0.0:
        return None
    wv = wv_sq.double().sqrt().clamp_min(eps)
    gv = gv_sq.double().sqrt().clamp_min(eps)
    wo = wo_sq.double().sqrt().clamp_min(eps)
    go = go_sq.double().sqrt().clamp_min(eps)
    ratio = (gv / wv) / (go / wo)
    log_c = (0.25 * float(alpha)) * torch.log(ratio.clamp_min(1e-16))
    log_c = log_c - log_c.mean()
    max_log = math.log(max(1.01, float(max_ratio)))
    log_c = log_c.clamp(-max_log, max_log)
    log_c = log_c - log_c.mean()
    return torch.exp(log_c)


def _transport_opt_state_rows_(
    optimizer: torch.optim.Optimizer | None,
    p: nn.Parameter,
    inv_scale_1d: torch.Tensor,
    row_slice: slice | None = None,
) -> None:
    """Covariantly transport optimizer buffers when rows of `p` are scaled by `1 / inv_scale_1d`."""
    if optimizer is None or p not in optimizer.state:
        return
    st = optimizer.state[p]
    for key, power in (("buf", 1), ("exp_avg", 1), ("exp_avg_sq", 2)):
        buf = st.get(key)
        if not isinstance(buf, torch.Tensor):
            continue
        s = (inv_scale_1d if power == 1 else inv_scale_1d.square()).to(device=buf.device, dtype=buf.dtype).unsqueeze(1)
        if row_slice is None:
            buf.mul_(s)
        else:
            buf[row_slice].mul_(s)


def _transport_opt_state_cols_(
    optimizer: torch.optim.Optimizer | None,
    p: nn.Parameter,
    inv_scale_1d: torch.Tensor,
    col_slice: slice | None = None,
) -> None:
    """Covariantly transport optimizer buffers when columns of `p` are scaled by `1 / inv_scale_1d`."""
    if optimizer is None or p not in optimizer.state:
        return
    st = optimizer.state[p]
    for key, power in (("buf", 1), ("exp_avg", 1), ("exp_avg_sq", 2)):
        buf = st.get(key)
        if not isinstance(buf, torch.Tensor):
            continue
        s = (inv_scale_1d if power == 1 else inv_scale_1d.square()).to(device=buf.device, dtype=buf.dtype).unsqueeze(0)
        if col_slice is None:
            buf.mul_(s)
        else:
            buf[:, col_slice].mul_(s)


@torch.no_grad()
def _teleport_shared_hub_(
    hub: SharedQuatHub,
    optimizer: torch.optim.Optimizer | None,
    *,
    alpha: float,
    max_ratio: float,
    use_momentum_if_no_grad: bool,
) -> tuple[int, float]:
    block_size = 4 if hub.mlp_mode == "quat_gp" else 1
    d_hub = hub.d_hub
    if d_hub % block_size != 0:
        return 0, 0.0
    n_blk = d_hub // block_size
    n_teleported = 0
    log_mag_sum = 0.0

    for k in range(hub.k_hub):
        dev = hub.w_uv_chunks[k][0].weight.device
        wv_sq = torch.zeros((n_blk,), device=dev, dtype=torch.float64)
        gv_sq = torch.zeros((n_blk,), device=dev, dtype=torch.float64)
        wo_sq = torch.zeros((n_blk,), device=dev, dtype=torch.float64)
        go_sq = torch.zeros((n_blk,), device=dev, dtype=torch.float64)
        valid_grad = True
        for c in range(hub.n_rings):
            p_uv = hub.w_uv_chunks[k][c].weight  # [2*d_hub, d_ring]
            p_o = hub.w_o_chunks[k][c].weight  # [d_ring, d_hub]
            g_uv = _get_grad_proxy(p_uv, optimizer, use_momentum_if_no_grad=use_momentum_if_no_grad)
            g_o = _get_grad_proxy(p_o, optimizer, use_momentum_if_no_grad=use_momentum_if_no_grad)
            if g_uv is None or g_o is None:
                valid_grad = False
                break
            wv_sq += p_uv[d_hub:].double().square().view(n_blk, block_size, -1).sum(dim=(1, 2))
            gv_sq += g_uv[d_hub:].double().square().view(n_blk, block_size, -1).sum(dim=(1, 2))
            wo_sq += p_o.double().square().view(-1, n_blk, block_size).sum(dim=(0, 2))
            go_sq += g_o.double().square().view(-1, n_blk, block_size).sum(dim=(0, 2))
        if not valid_grad:
            continue
        c_blk = _compute_balanced_block_scales(
            wv_sq, gv_sq, wo_sq, go_sq, alpha=alpha, max_ratio=max_ratio
        )
        if c_blk is None:
            continue
        c_full = c_blk.repeat_interleave(block_size)  # [d_hub]
        inv_c_full = 1.0 / c_full
        for c in range(hub.n_rings):
            p_uv = hub.w_uv_chunks[k][c].weight
            p_o = hub.w_o_chunks[k][c].weight
            # Exact QuatGP / SwiGLU symmetry: W_v rows *= c, W_o cols *= 1/c
            p_uv.data[d_hub:].mul_(c_full.to(dtype=p_uv.dtype).unsqueeze(1))
            p_o.data.mul_(inv_c_full.to(dtype=p_o.dtype).unsqueeze(0))
            # Covariant gradient/momentum transport: dL/dW_v' = dL/dW_v * (1/c), dL/dW_o' = dL/dW_o * c
            _transport_opt_state_rows_(optimizer, p_uv, inv_c_full, row_slice=slice(d_hub, None))
            _transport_opt_state_cols_(optimizer, p_o, c_full, col_slice=None)
        n_teleported += 1
        log_mag_sum += float(torch.log(c_blk).abs().mean().item())
    return n_teleported, log_mag_sum


@torch.no_grad()
def _teleport_expert_leaf_(
    leaf: ExpertLeaf,
    optimizer: torch.optim.Optimizer | None,
    *,
    alpha: float,
    max_ratio: float,
    use_momentum_if_no_grad: bool,
) -> tuple[int, float]:
    block_size = 4 if leaf.mlp_mode == "quat_gp" else 1
    d_exp = leaf.d_exp
    if d_exp % block_size != 0:
        return 0, 0.0
    g_uv = _get_grad_proxy(leaf.w_uv, optimizer, use_momentum_if_no_grad=use_momentum_if_no_grad)
    g_o = _get_grad_proxy(leaf.w_o, optimizer, use_momentum_if_no_grad=use_momentum_if_no_grad)
    if g_uv is None or g_o is None:
        return 0, 0.0

    n_blk = d_exp // block_size
    # ExpertLeaf layout: w_uv is [d_in, 2*d_exp] (v in cols d_exp:), w_o is [d_exp, d_in] (rows)
    wv_sq = leaf.w_uv[:, d_exp:].double().square().view(-1, n_blk, block_size).sum(dim=(0, 2))
    gv_sq = g_uv[:, d_exp:].double().square().view(-1, n_blk, block_size).sum(dim=(0, 2))
    wo_sq = leaf.w_o.double().square().view(n_blk, block_size, -1).sum(dim=(1, 2))
    go_sq = g_o.double().square().view(n_blk, block_size, -1).sum(dim=(1, 2))

    c_blk = _compute_balanced_block_scales(
        wv_sq, gv_sq, wo_sq, go_sq, alpha=alpha, max_ratio=max_ratio
    )
    if c_blk is None:
        return 0, 0.0
    c_full = c_blk.repeat_interleave(block_size)
    inv_c_full = 1.0 / c_full

    leaf.w_uv.data[:, d_exp:].mul_(c_full.to(dtype=leaf.w_uv.dtype).unsqueeze(0))
    leaf.w_o.data.mul_(inv_c_full.to(dtype=leaf.w_o.dtype).unsqueeze(1))
    _transport_opt_state_cols_(optimizer, leaf.w_uv, inv_c_full, col_slice=slice(d_exp, None))
    _transport_opt_state_rows_(optimizer, leaf.w_o, c_full, row_slice=None)
    return 1, float(torch.log(c_blk).abs().mean().item())


@torch.no_grad()
def teleport_quat_gp_(
    model: SeedV0Model,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    alpha: float = 0.5,
    max_ratio: float = 2.0,
    use_momentum_if_no_grad: bool = True,
) -> dict[str, float]:
    """Exact Block-4 `QuatGP` (and Block-1 `SwiGLU`) loss-preserving symmetry teleportation across `SeedV0Model`.

    Preserves forward logits identically (`Delta L = 0` to machine precision) while equalizing
    gradient-to-weight ratios across paired `(W_v, W_o)` matrices and covariantly transporting
    Muon `buf` and AdamW `exp_avg` / `exp_avg_sq` states.
    """
    n_hubs = 0
    n_experts = 0
    log_mag_sum = 0.0
    for ly in model.all_layers():
        if isinstance(ly.moe, SparseQuatMoE):
            nh, lm = _teleport_shared_hub_(
                ly.moe.shared_hub,
                optimizer,
                alpha=alpha,
                max_ratio=max_ratio,
                use_momentum_if_no_grad=use_momentum_if_no_grad,
            )
            n_hubs += nh
            log_mag_sum += lm
            for leaf in (*ly.moe.experts, *ly.moe.gated_experts):
                assert isinstance(leaf, ExpertLeaf)
                ne, lm_e = _teleport_expert_leaf_(
                    leaf,
                    optimizer,
                    alpha=alpha,
                    max_ratio=max_ratio,
                    use_momentum_if_no_grad=use_momentum_if_no_grad,
                )
                n_experts += ne
                log_mag_sum += lm_e
        elif isinstance(ly.moe, SharedQuatHub):
            nh, lm = _teleport_shared_hub_(
                ly.moe,
                optimizer,
                alpha=alpha,
                max_ratio=max_ratio,
                use_momentum_if_no_grad=use_momentum_if_no_grad,
            )
            n_hubs += nh
            log_mag_sum += lm
    tot = n_hubs + n_experts
    return {
        "n_hubs": float(n_hubs),
        "n_experts": float(n_experts),
        "mean_abs_log_c": log_mag_sum / float(max(1, tot)),
    }


@torch.no_grad()
def teleport_swiglu_(
    w_up: nn.Parameter,
    w_down: nn.Parameter,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    alpha: float = 0.5,
    max_ratio: float = 2.0,
    block_size: int = 1,
    up_is_packed_uv: bool = False,
    use_momentum_if_no_grad: bool = True,
) -> float:
    """Exact loss-preserving symmetry teleportation for a standard `nn.Linear` SwiGLU pair.

    Args:
        w_up: `[d_hidden, d_in]` (or `[2 * d_hidden, d_in]` when `up_is_packed_uv=True`, where `v` is the second half).
        w_down: `[d_in, d_hidden]`.
    Returns:
        Mean `|log(c)|` applied across blocks (0.0 if skipped due to missing/zero gradients).
    """
    d_hid = w_down.shape[1]
    if d_hid % block_size != 0:
        raise ValueError(f"d_hidden={d_hid} must be divisible by block_size={block_size}")
    v_start = d_hid if up_is_packed_uv else 0
    if w_up.shape[0] != (2 * d_hid if up_is_packed_uv else d_hid):
        raise ValueError(f"Shape mismatch: w_up={tuple(w_up.shape)}, w_down={tuple(w_down.shape)}")

    g_up = _get_grad_proxy(w_up, optimizer, use_momentum_if_no_grad=use_momentum_if_no_grad)
    g_dn = _get_grad_proxy(w_down, optimizer, use_momentum_if_no_grad=use_momentum_if_no_grad)
    if g_up is None or g_dn is None:
        return 0.0

    n_blk = d_hid // block_size
    wv_sq = w_up[v_start:].double().square().view(n_blk, block_size, -1).sum(dim=(1, 2))
    gv_sq = g_up[v_start:].double().square().view(n_blk, block_size, -1).sum(dim=(1, 2))
    wo_sq = w_down.double().square().view(-1, n_blk, block_size).sum(dim=(0, 2))
    go_sq = g_dn.double().square().view(-1, n_blk, block_size).sum(dim=(0, 2))

    c_blk = _compute_balanced_block_scales(
        wv_sq, gv_sq, wo_sq, go_sq, alpha=alpha, max_ratio=max_ratio
    )
    if c_blk is None:
        return 0.0
    c_full = c_blk.repeat_interleave(block_size)
    inv_c_full = 1.0 / c_full

    w_up.data[v_start:].mul_(c_full.to(dtype=w_up.dtype).unsqueeze(1))
    w_down.data.mul_(inv_c_full.to(dtype=w_down.dtype).unsqueeze(0))
    _transport_opt_state_rows_(
        optimizer, w_up, inv_c_full, row_slice=slice(v_start, None) if up_is_packed_uv else None
    )
    _transport_opt_state_cols_(optimizer, w_down, c_full, col_slice=None)
    return float(torch.log(c_blk).abs().mean().item())
