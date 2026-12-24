"""Shape-batched Composite Polar Express / (Nor)Muon / SOAP + Fused AdamW + Cautious WD Optimizer."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from experiments.seed_v0_cpt.model import (
    RingConvNeXt1D,
    RingGQA,
    SeedV0Model,
    SharedQuatHub,
    SparseQuatMoE,
)
from model1.kernels.triton import polar_express_triton, symm_poly_gram_triton, symm_xxt_triton


def _batched_newton_schulz_5(grad_batch: torch.Tensor) -> torch.Tensor:
    """Batched 5-step quintic Newton-Schulz orthogonalization using symmetric Gram kernels."""
    transpose = grad_batch.shape[1] > grad_batch.shape[2]
    x = grad_batch.bfloat16() if grad_batch.is_cuda else grad_batch.float()
    if transpose:
        x = x.transpose(1, 2).contiguous()
    norms = x.float().pow(2).sum(dim=(1, 2), keepdim=True).sqrt().to(x.dtype) + 1e-7
    x = x / norms
    for _ in range(5):
        a = symm_xxt_triton(x)
        b = symm_poly_gram_triton(a, -4.7750, 2.0315)
        x = torch.baddbmm(x, b, x, beta=3.4445, alpha=1.0)
    if transpose:
        x = x.transpose(1, 2).contiguous()
    return x.to(grad_batch.dtype)


def _batched_orthogonalize(grad_batch: torch.Tensor, ortho_mode: str) -> torch.Tensor:
    if ortho_mode == "polar_express":
        return polar_express_triton(grad_batch, n_steps=5, safety_factor=1.01)
    if ortho_mode == "ns5":
        return _batched_newton_schulz_5(grad_batch)
    raise ValueError(f"Unsupported ortho_mode={ortho_mode!r}; expected 'polar_express' or 'ns5'")


def _apply_normuon_neuron_norm(
    orth_batch: torch.Tensor,
    v_stack: torch.Tensor,
    *,
    reduce_dim: int,
    beta2: float,
    eps: float = 1e-6,
    min_rel_var: float = 0.10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """NorMuon neuron-wise second-moment normalization with exact Frobenius norm preservation.

    Bounds relative neuron boost to `<= 1 / sqrt(min_rel_var)` (~3.16x at `min_rel_var=0.10`) so
    quiet or newly grown neurons cannot spike and break Polar Express's spectral norm bound.
    """
    o32 = orth_batch.float()
    v_cur = o32.square().mean(dim=reduce_dim, keepdim=True)
    v_init = torch.where(v_stack > 0.0, v_stack, v_cur)
    v_new = v_init.lerp(v_cur, 1.0 - float(beta2))

    neuron_dim = 1 if reduce_dim == 2 else 2
    v_floor = (v_new.mean(dim=neuron_dim, keepdim=True) * float(min_rel_var)).clamp_min(float(eps))
    o_norm = o32 * torch.rsqrt(torch.maximum(v_new, v_floor))
    orig_fnorm = o32.square().sum(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)
    new_fnorm = o_norm.square().sum(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)
    o_hat = o_norm * (orig_fnorm / new_fnorm)
    return o_hat, v_new


def _qr_power_update(cov: torch.Tensor, q_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One-step sorted QR power iteration for SOAP Kronecker eigenbasis (`Vyas et al. 2024`)."""
    lq = cov @ q_prev
    eig_est = (q_prev * lq).sum(dim=0)
    order = torch.argsort(eig_est, descending=True)
    z = lq.index_select(1, order)
    q_sorted = q_prev.index_select(1, order)
    q_new, _ = torch.linalg.qr(z + 1e-12 * q_sorted)
    return q_new, order


def _batched_qr_power_update(
    cov: torch.Tensor, q_prev: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched 3D sorted Cholesky-QR2 power iteration (`~21x` faster than cuSOLVER QR on GPU).

    Maintains Vyas et al. (2024) descending eigenvalue ordering and falls back per-slice to
    Householder `torch.linalg.qr` if any matrix is numerically rank-deficient (`info != 0`).
    """
    b_dim, d_dim, _ = cov.shape
    lq = torch.bmm(cov, q_prev)
    eig_est = (q_prev * lq).sum(dim=1)
    order = torch.argsort(eig_est, dim=1, descending=True)
    idx = order.unsqueeze(1).expand(-1, d_dim, -1)
    q_sorted = q_prev.gather(2, idx)
    z = lq.gather(2, idx)

    z_norm_sq = z.square().sum(dim=(1, 2))
    dead = z_norm_sq <= 1e-24
    z_scale = z.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-12)
    z_cur = z + (1e-6 * z_scale) * q_sorted

    eye_d = torch.eye(d_dim, device=cov.device, dtype=torch.float32).unsqueeze(0)
    failed = torch.zeros(b_dim, device=cov.device, dtype=torch.bool)
    for _ in range(2):
        gram = torch.bmm(z_cur.transpose(1, 2), z_cur)
        tr = (
            gram.diagonal(dim1=1, dim2=2)
            .mean(dim=1, keepdim=True)
            .unsqueeze(-1)
            .clamp_min(1e-12)
        )
        gram = gram + (1e-6 * tr) * eye_d
        chol, info = torch.linalg.cholesky_ex(gram, upper=True)
        bad = info != 0
        if bad.any():
            failed |= bad
            chol = torch.where(bad.view(b_dim, 1, 1), eye_d.expand_as(chol), chol)
        z_cur = torch.linalg.solve_triangular(chol, z_cur, upper=True, left=False)

    if failed.any():
        for bi in failed.nonzero(as_tuple=False).flatten().tolist():
            if not bool(dead[bi].item()):
                q_fb, _ = torch.linalg.qr(z[bi] + 1e-10 * q_sorted[bi])
                z_cur[bi] = q_fb
    if dead.any():
        z_cur = torch.where(dead.view(b_dim, 1, 1), q_sorted, z_cur)
    return z_cur, order


def _batched_soap_step(
    g_batch: torch.Tensor,
    m_batch: torch.Tensor,
    bucket_state: dict[str, torch.Tensor | int],
    *,
    beta1: float,
    beta2: float,
    precond_every: int,
    max_precond_dim: int = 2048,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Shape-batched 3D SOAP step (`[B, M, N]`) calibrated to exact Moonlight entry RMS (0.2).

    Implements Vyas et al. (2024) Algorithm 1 in 3D batched `bmm` + Cholesky-QR2, including
    eigenvector-aligned `V_rot` permutation whenever eigenvalues swap ordering on refresh.
    """
    b_dim, m_dim, n_dim = g_batch.shape
    dev = g_batch.device
    g32 = g_batch if g_batch.dtype == torch.float32 else g_batch.float()
    m32 = m_batch if m_batch.dtype == torch.float32 else m_batch.float()

    step_n = int(bucket_state.get("step", 0)) + 1
    bucket_state["step"] = step_n

    use_l = m_dim <= max_precond_dim
    use_r = n_dim <= max_precond_dim

    v_existing = bucket_state.get("v_rot")
    if not isinstance(v_existing, torch.Tensor) or v_existing.shape != (b_dim, m_dim, n_dim):
        bucket_state["v_rot"] = torch.zeros((b_dim, m_dim, n_dim), device=dev, dtype=torch.float32)
        if use_l:
            bucket_state["L"] = torch.zeros((b_dim, m_dim, m_dim), device=dev, dtype=torch.float32)
            bucket_state["QL"] = (
                torch.eye(m_dim, device=dev, dtype=torch.float32)
                .unsqueeze(0)
                .expand(b_dim, m_dim, m_dim)
                .clone()
            )
        if use_r:
            bucket_state["R"] = torch.zeros((b_dim, n_dim, n_dim), device=dev, dtype=torch.float32)
            bucket_state["QR"] = (
                torch.eye(n_dim, device=dev, dtype=torch.float32)
                .unsqueeze(0)
                .expand(b_dim, n_dim, n_dim)
                .clone()
            )

    # Warm in Kronecker covariances (L, R) over the first `precond_every` batches with Q = I
    # before running the first `eigh`. Running `eigh` on step 1 causes `Q_L^T G_1 Q_R = diag(S)`,
    # where FP32 roundoff (~1e-8) in off-diagonal zeros gets amplified to O(1) by `m / (sqrt(v)+eps)`.
    p_every = max(1, int(precond_every))
    use_rot = step_n >= p_every
    first_eigh = step_n == p_every
    refresh_qr = (step_n > p_every) and (step_n % p_every == 0)
    v_rot = bucket_state["v_rot"]
    assert isinstance(v_rot, torch.Tensor)

    q_l: torch.Tensor | None = None
    q_r: torch.Tensor | None = None
    if use_l:
        l_cov = bucket_state["L"]
        q_l_cur = bucket_state["QL"]
        assert isinstance(l_cov, torch.Tensor) and isinstance(q_l_cur, torch.Tensor)
        l_cov.mul_(beta2).baddbmm_(g32, g32.transpose(1, 2), beta=1.0, alpha=1.0 - beta2)
        if first_eigh:
            tr = (
                l_cov.diagonal(dim1=1, dim2=2)
                .mean(dim=1, keepdim=True)
                .unsqueeze(-1)
                .clamp_min(1e-12)
            )
            eye_m = torch.eye(m_dim, device=dev, dtype=torch.float32).unsqueeze(0)
            _, q_l_new = torch.linalg.eigh(l_cov + (1e-6 * tr) * eye_m)
            q_l_cur.copy_(q_l_new.flip(dims=(2,)))
        elif refresh_qr:
            q_l_new, order_l = _batched_qr_power_update(l_cov, q_l_cur)
            q_l_cur.copy_(q_l_new)
            v_rot = v_rot.gather(1, order_l.unsqueeze(2).expand(-1, -1, n_dim))
            bucket_state["v_rot"] = v_rot
        if use_rot:
            q_l = q_l_cur

    if use_r:
        r_cov = bucket_state["R"]
        q_r_cur = bucket_state["QR"]
        assert isinstance(r_cov, torch.Tensor) and isinstance(q_r_cur, torch.Tensor)
        r_cov.mul_(beta2).baddbmm_(g32.transpose(1, 2), g32, beta=1.0, alpha=1.0 - beta2)
        if first_eigh:
            tr = (
                r_cov.diagonal(dim1=1, dim2=2)
                .mean(dim=1, keepdim=True)
                .unsqueeze(-1)
                .clamp_min(1e-12)
            )
            eye_n = torch.eye(n_dim, device=dev, dtype=torch.float32).unsqueeze(0)
            _, q_r_new = torch.linalg.eigh(r_cov + (1e-6 * tr) * eye_n)
            q_r_cur.copy_(q_r_new.flip(dims=(2,)))
        elif refresh_qr:
            q_r_new, order_r = _batched_qr_power_update(r_cov, q_r_cur)
            q_r_cur.copy_(q_r_new)
            v_rot = v_rot.gather(2, order_r.unsqueeze(1).expand(-1, m_dim, -1))
            bucket_state["v_rot"] = v_rot
        if use_rot:
            q_r = q_r_cur

    if first_eigh and (use_l or use_r):
        # Reset rotated second moment cleanly when transitioning from Q=I to eigenbasis
        v_rot.zero_()

    g_rot = g32
    m_rot = m32
    if q_l is not None:
        ql_t = q_l.transpose(1, 2)
        g_rot = torch.bmm(ql_t, g_rot)
        m_rot = torch.bmm(ql_t, m_rot)
    if q_r is not None:
        g_rot = torch.bmm(g_rot, q_r)
        m_rot = torch.bmm(m_rot, q_r)

    v_rot.mul_(beta2).addcmul_(g_rot, g_rot, value=1.0 - beta2)

    v_step = (step_n - p_every + 1) if (use_rot and (use_l or use_r)) else step_n
    bc1 = 1.0 - (beta1**step_n)
    bc2 = 1.0 - (beta2**v_step)
    u_rot = (m_rot / max(bc1, 1e-8)) / (torch.sqrt(v_rot / max(bc2, 1e-8)) + eps)

    u_mat = u_rot
    if q_l is not None:
        u_mat = torch.bmm(q_l, u_mat)
    if q_r is not None:
        u_mat = torch.bmm(u_mat, q_r.transpose(1, 2))

    # Calibrate entry RMS to exact Moonlight Muon entry RMS (0.200) so `lr_muon` transfers 1:1
    rms = u_mat.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)
    return u_mat * (0.2 / rms)


def _soap_matrix_step(
    g_mat: torch.Tensor,
    m_mat: torch.Tensor,
    state: dict[str, torch.Tensor | int],
    *,
    beta1: float,
    beta2: float,
    precond_every: int,
    max_precond_dim: int = 2048,
    eps: float = 1e-8,
    state_prefix: str = "soap",
) -> torch.Tensor:
    """Single 2D matrix SOAP curvature-whitened update calibrated to exact Moonlight entry RMS (0.2)."""
    m_dim, n_dim = g_mat.shape
    dev = g_mat.device
    g32 = g_mat.float()
    m32 = m_mat.float()

    step_k = f"{state_prefix}_step"
    v_k = f"{state_prefix}_v_rot"
    l_k = f"{state_prefix}_L"
    r_k = f"{state_prefix}_R"
    ql_k = f"{state_prefix}_QL"
    qr_k = f"{state_prefix}_QR"

    step_n = int(state.get(step_k, 0)) + 1
    state[step_k] = step_n

    use_l = m_dim <= max_precond_dim
    use_r = n_dim <= max_precond_dim

    if v_k not in state or not isinstance(state[v_k], torch.Tensor) or state[v_k].shape != (m_dim, n_dim):
        state[v_k] = torch.zeros((m_dim, n_dim), device=dev, dtype=torch.float32)
        if use_l:
            state[l_k] = torch.zeros((m_dim, m_dim), device=dev, dtype=torch.float32)
            state[ql_k] = torch.eye(m_dim, device=dev, dtype=torch.float32)
        if use_r:
            state[r_k] = torch.zeros((n_dim, n_dim), device=dev, dtype=torch.float32)
            state[qr_k] = torch.eye(n_dim, device=dev, dtype=torch.float32)

    p_every = max(1, int(precond_every))
    use_rot = step_n >= p_every
    first_eigh = step_n == p_every
    refresh_qr = (step_n > p_every) and (step_n % p_every == 0)
    v_rot = state[v_k]
    assert isinstance(v_rot, torch.Tensor)

    q_l: torch.Tensor | None = None
    q_r: torch.Tensor | None = None
    if use_l:
        l_cov = state[l_k]
        assert isinstance(l_cov, torch.Tensor)
        l_cov.mul_(beta2).addmm_(g32, g32.t(), beta=1.0, alpha=1.0 - beta2)
        q_l_cur = state[ql_k]
        assert isinstance(q_l_cur, torch.Tensor)
        if first_eigh:
            tr = l_cov.diagonal().mean().clamp_min(1e-12)
            _, q_l_cur = torch.linalg.eigh(l_cov + (1e-6 * tr) * torch.eye(m_dim, device=dev))
            q_l_cur = q_l_cur.flip(dims=(1,))
            state[ql_k] = q_l_cur
        elif refresh_qr:
            q_l_cur, order_l = _qr_power_update(l_cov, q_l_cur)
            v_rot = v_rot.index_select(0, order_l)
            state[v_k] = v_rot
            state[ql_k] = q_l_cur
        if use_rot:
            q_l = q_l_cur
    if use_r:
        r_cov = state[r_k]
        assert isinstance(r_cov, torch.Tensor)
        r_cov.mul_(beta2).addmm_(g32.t(), g32, beta=1.0, alpha=1.0 - beta2)
        q_r_cur = state[qr_k]
        assert isinstance(q_r_cur, torch.Tensor)
        if first_eigh:
            tr = r_cov.diagonal().mean().clamp_min(1e-12)
            _, q_r_cur = torch.linalg.eigh(r_cov + (1e-6 * tr) * torch.eye(n_dim, device=dev))
            q_r_cur = q_r_cur.flip(dims=(1,))
            state[qr_k] = q_r_cur
        elif refresh_qr:
            q_r_cur, order_r = _qr_power_update(r_cov, q_r_cur)
            v_rot = v_rot.index_select(1, order_r)
            state[v_k] = v_rot
            state[qr_k] = q_r_cur
        if use_rot:
            q_r = q_r_cur

    if first_eigh and (use_l or use_r):
        v_rot.zero_()

    g_rot = g32
    m_rot = m32
    if q_l is not None:
        g_rot = q_l.t() @ g_rot
        m_rot = q_l.t() @ m_rot
    if q_r is not None:
        g_rot = g_rot @ q_r
        m_rot = m_rot @ q_r

    v_rot.mul_(beta2).addcmul_(g_rot, g_rot, value=1.0 - beta2)

    v_step = (step_n - p_every + 1) if (use_rot and (use_l or use_r)) else step_n
    bc1 = 1.0 - (beta1**step_n)
    bc2 = 1.0 - (beta2**v_step)
    u_rot = (m_rot / max(bc1, 1e-8)) / (torch.sqrt(v_rot / max(bc2, 1e-8)) + eps)

    u_mat = u_rot
    if q_l is not None:
        u_mat = q_l @ u_mat
    if q_r is not None:
        u_mat = u_mat @ q_r.t()

    # Calibrate entry RMS to exact Moonlight Muon entry RMS (0.200) so `lr_muon` transfers 1:1
    rms = u_mat.square().mean().sqrt().clamp_min(1e-8)
    return u_mat * (0.2 / rms)


@dataclass
class _CompositeSpec:
    """Describes a ring- and/or hub-split 2D linear operator assembled before orthogonalization."""

    name: str
    grid: list[list[nn.Parameter]]  # [R_blk][C_blk]; concat cols along dim=1, rows along dim=0
    uv_split: bool = False  # True splits each cell's dim=0 into top U / bottom V halves


def _discover_composite_specs(
    model: SeedV0Model, eligible_ids: set[int]
) -> tuple[list[_CompositeSpec], set[int]]:
    """Discover ring/hub/head-group composite 2D linear operators on `SeedV0Model`.

    Prevents ring-fragmented spectral orthogonalization (`C5` waste #4): instead of running
    Polar Express separately on each `[out, d_ring]` ring slice or `[2*d_hub, d_ring]` hub chunk,
    assembles the true `[M_full, N_full]` composite forward operator before orthogonalization.
    """
    specs: list[_CompositeSpec] = []
    claimed: set[int] = set()

    def _try_add(name: str, grid: list[list[nn.Parameter]], *, uv_split: bool = False) -> None:
        if not grid or not grid[0]:
            return
        flat = [p for row in grid for p in row]
        if len(flat) <= 1 and not uv_split:
            return
        if any(id(p) not in eligible_ids or id(p) in claimed or p.ndim != 2 for p in flat):
            return
        # Validate rectangular block dimensions
        r_heights = [row[0].shape[0] for row in grid]
        c_widths = [p.shape[1] for p in grid[0]]
        for ri, row in enumerate(grid):
            if len(row) != len(c_widths):
                return
            for ci, p in enumerate(row):
                if p.shape[0] != r_heights[ri] or p.shape[1] != c_widths[ci]:
                    return
                if uv_split and (p.shape[0] % 2 != 0):
                    return
        specs.append(_CompositeSpec(name=name, grid=grid, uv_split=uv_split))
        for p in flat:
            claimed.add(id(p))

    for li, ly in enumerate(model.all_layers()):
        if isinstance(ly.attn, RingConvNeXt1D):
            _try_add(
                f"L{li}.convnext.w_in",
                [[r.weight for r in ly.attn.w_in_rings]],
                uv_split=True,
            )
            _try_add(
                f"L{li}.convnext.w_o",
                [[r.weight] for r in ly.attn.w_o_rings],
            )
        elif isinstance(ly.attn, RingGQA):
            grps = list(ly.attn.head_groups)
            _try_add(
                f"L{li}.gqa.wqkv",
                [[r.weight for r in g.wqkv_rings] for g in grps],
            )
            _try_add(
                f"L{li}.gqa.wo",
                [[g.wo_rings[c].weight for g in grps] for c in range(ly.attn.n_rings)],
            )
            if grps and grps[0].attn_gate_mode != "none" and hasattr(grps[0], "w_gate_rings"):
                _try_add(
                    f"L{li}.gqa.w_gate",
                    [[r.weight for r in g.w_gate_rings] for g in grps],
                )
            if grps and grps[0].use_gaussian_lens and hasattr(grps[0], "w_lens_rings"):
                _try_add(
                    f"L{li}.gqa.w_lens",
                    [[r.weight for r in g.w_lens_rings] for g in grps],
                )
            if grps and grps[0].use_oca_freeslot and hasattr(grps[0], "w_oca_q_rings"):
                _try_add(
                    f"L{li}.gqa.w_oca_q",
                    [[r.weight for r in g.w_oca_q_rings] for g in grps],
                )
                _try_add(
                    f"L{li}.gqa.w_oca_k",
                    [[r.weight for r in g.w_oca_k_rings] for g in grps],
                )
            if grps and grps[0].n_spin4_heads > 0 and hasattr(grps[0], "w_rot_rings"):
                _try_add(
                    f"L{li}.gqa.w_rot",
                    [[r.weight for r in g.w_rot_rings] for g in grps],
                )

        hub = ly.moe.shared_hub if isinstance(ly.moe, SparseQuatMoE) else ly.moe
        if isinstance(hub, SharedQuatHub):
            _try_add(
                f"L{li}.hub.w_uv",
                [[m.weight for m in hub.w_uv_chunks[k]] for k in range(hub.k_hub)],
                uv_split=True,
            )
            _try_add(
                f"L{li}.hub.w_o",
                [[hub.w_o_chunks[k][c].weight for k in range(hub.k_hub)] for c in range(hub.n_rings)],
            )
        if isinstance(ly.moe, SparseQuatMoE):
            _try_add(
                f"L{li}.moe.router",
                [[r for r in ly.moe.router_rings]],
            )

    return specs, claimed


class BatchedMuonAdamW(torch.optim.Optimizer):
    """Shape-batched Composite Moonlight-scaled (Nor)Muon / SOAP + Fused AdamW + Cautious WD."""

    def __init__(
        self,
        model: SeedV0Model,
        *,
        lr_muon: float = 9e-4,
        lr_adamw: float = 4.5e-4,
        weight_decay: float = 0.01,
        gate_mult: float = 4.0,
        engram_lr_mult: float = 4.0,
        router_lr_mult: float = 1.0,
        ortho_mode: str = "polar_express",
        cautious_wd: bool = False,
        use_normuon: bool = False,
        normuon_beta2: float = 0.95,
        composite_muon: bool = False,
        muon_routers: bool = False,
        opt_mode: str = "muon",
        soap_precond_every: int = 10,
        soap_beta2: float = 0.95,
    ) -> None:
        if ortho_mode not in ("polar_express", "ns5"):
            raise ValueError(f"Unsupported ortho_mode={ortho_mode!r}")
        if opt_mode not in ("muon", "soap"):
            raise ValueError(f"Unsupported opt_mode={opt_mode!r}; expected 'muon' or 'soap'")
        self.ortho_mode = str(ortho_mode)
        self.cautious_wd = bool(cautious_wd)
        self.use_normuon = bool(use_normuon)
        self.normuon_beta2 = float(normuon_beta2)
        self.composite_muon = bool(composite_muon)
        self.muon_routers = bool(muon_routers)
        self.opt_mode = str(opt_mode)
        self.soap_precond_every = max(1, int(soap_precond_every))
        self.soap_beta2 = float(soap_beta2)
        self._soap_buckets: dict[
            tuple[str, tuple[int, ...], int, int], dict[str, torch.Tensor | int]
        ] = {}

        muon_2d: list[nn.Parameter] = []
        muon_exp_uv: list[nn.Parameter] = []
        muon_exp_o: list[nn.Parameter] = []
        adam_decay: list[nn.Parameter] = []
        adam_nodecay: list[nn.Parameter] = []
        adam_gates: list[nn.Parameter] = []
        adam_engram: list[nn.Parameter] = []
        adam_router: list[nn.Parameter] = []

        gate_tokens = (
            "alpha_",
            "head_alphas",
            "emb_v_alphas",
            "head_v_alphas",
            "chunk_alphas",
            "in_alphas",
            "group_alphas",
            "gated_alphas",
            "gamma_rings",
            "site_alpha",
            "gamma_k",
            "alpha_v",
            "conv_alpha",
            "step_emb_alphas",
            "pre_add_alphas",
            "attn_scales",
            "moe_scales",
            "pin4_c_ref",
            "pin4_c_odd",
            "x0_alphas",
            "backout_alphas",
            "mhc_alpha",
            "mhc_dyn_alpha",
            "diff_lambda",
            "canon_b_alpha",
            "canon_d_alphas",
            "loc_canon_alpha",
            "tau_surp",
        )

        for nm, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if (
                nm.startswith("engram_banks.") or nm.startswith("ple_bank.")
            ) and nm.endswith(".table.weight"):
                adam_engram.append(p)
            elif (
                "router_beta" in nm
                or "v_res_logit" in nm
                or "k_res_logit" in nm
                or "pin4_v_rings" in nm
                or "pin4_w_rings" in nm
                or "b_gate" in nm
                or "b_out_gate" in nm
                or "b_bnd_bias" in nm
                or "c_bos" in nm
                or "off_emb_rings" in nm
                or "m_logits" in nm
                or "A_log" in nm
                or "dt_bias" in nm
                or "beta_bias" in nm
                or "o_norm" in nm
                or "c_norm" in nm
                or "c_pred_norm" in nm
                or "c_kv_norm" in nm
                or "c_h2_norm" in nm
                or "plan_q_norm" in nm
                or "ncm_router_norm" in nm
            ):
                adam_nodecay.append(p)
            elif any(tok in nm for tok in gate_tokens):
                adam_gates.append(p)
            elif nm.endswith(".w_uv") and (".experts." in nm or ".gated_experts." in nm):
                muon_exp_uv.append(p)
            elif nm.endswith(".w_o") and (".experts." in nm or ".gated_experts." in nm):
                muon_exp_o.append(p)
            elif "router_rings" in nm or "w_ncm_router" in nm:
                if self.muon_routers and p.ndim == 2:
                    muon_2d.append(p)
                else:
                    adam_router.append(p)
            elif (
                (
                    nm.startswith("block_layers.")
                    or nm.startswith("loop_prelude.")
                    or nm.startswith("core_hourglass.")
                )
                and p.ndim == 2
                and ".mhc." not in nm
                and "pool_q_rings" not in nm
            ):
                muon_2d.append(p)
            elif p.ndim >= 2:
                adam_decay.append(p)
            else:
                adam_nodecay.append(p)

        eligible_ids = {id(p) for p in muon_2d}
        if self.composite_muon:
            self.composite_specs, self._composite_claimed = _discover_composite_specs(
                model, eligible_ids
            )
        else:
            self.composite_specs = []
            self._composite_claimed = set()

        groups = [
            {
                "params": muon_2d,
                "kind": "muon_2d",
                "tag": "muon",
                "lr": lr_muon,
                "base_lr": lr_muon,
                "momentum": 0.95,
                "weight_decay": weight_decay,
            },
            {
                "params": muon_exp_uv,
                "kind": "muon_exp_uv",
                "tag": "muon_exp_uv",
                "lr": lr_muon,
                "base_lr": lr_muon,
                "momentum": 0.95,
                "weight_decay": weight_decay,
            },
            {
                "params": muon_exp_o,
                "kind": "muon_exp_o",
                "tag": "muon_exp_o",
                "lr": lr_muon,
                "base_lr": lr_muon,
                "momentum": 0.95,
                "weight_decay": weight_decay,
            },
            {
                "params": adam_decay,
                "kind": "adamw",
                "tag": "adamw",
                "lr": lr_adamw,
                "base_lr": lr_adamw,
                "betas": (0.9, 0.95),
                "eps": 1e-8,
                "weight_decay": weight_decay,
            },
            {
                "params": adam_nodecay,
                "kind": "adamw",
                "tag": "nodecay",
                "lr": lr_adamw,
                "base_lr": lr_adamw,
                "betas": (0.9, 0.95),
                "eps": 1e-8,
                "weight_decay": 0.0,
            },
            {
                "params": adam_gates,
                "kind": "adamw",
                "tag": "gate",
                "lr": lr_adamw * gate_mult,
                "base_lr": lr_adamw * gate_mult,
                "betas": (0.9, 0.95),
                "eps": 1e-8,
                "weight_decay": 0.0,
            },
            {
                "params": adam_engram,
                "kind": "adamw",
                "tag": "engram_table",
                "lr": lr_adamw * engram_lr_mult,
                "base_lr": lr_adamw * engram_lr_mult,
                "betas": (0.9, 0.95),
                "eps": 1e-8,
                "weight_decay": 0.0,
            },
            {
                "params": adam_router,
                "kind": "adamw",
                "tag": "router",
                "lr": lr_adamw * router_lr_mult,
                "base_lr": lr_adamw * router_lr_mult,
                "betas": (0.9, 0.95),
                "eps": 1e-8,
                "weight_decay": weight_decay,
            },
        ]
        super().__init__(groups, {})

    def set_lr_scale(self, scale: float) -> None:
        for pg in self.param_groups:
            pg["lr"] = float(pg["base_lr"]) * float(scale)

    def _apply_updates(
        self,
        ps: list[torch.Tensor],
        us: list[torch.Tensor],
        *,
        lr: float,
        scale: float,
        wd: float,
    ) -> None:
        if wd != 0.0:
            if self.cautious_wd:
                masks = torch._foreach_mul(ps, us)
                torch._foreach_sign_(masks)
                torch._foreach_clamp_min_(masks, 0.0)
                torch._foreach_mul_(masks, ps)
                torch._foreach_add_(ps, masks, alpha=-lr * wd)
            else:
                torch._foreach_mul_(ps, 1.0 - lr * wd)
        torch._foreach_add_(ps, us, alpha=-lr * scale)

    def _step_composite_muon_2d(
        self,
        u_map: dict[int, torch.Tensor],
        g_map: dict[int, torch.Tensor],
        m_map: dict[int, torch.Tensor],
        *,
        lr: float,
        wd: float,
        beta: float,
    ) -> set[int]:
        """Step all active composite ring/hub/router operators as unified full matrices."""
        handled: set[int] = set()
        if not self.composite_specs:
            return handled

        # Group composite matrices by (M_full, N_full, device, dtype) for batched Polar Express
        # Each item: (spec, half_idx: -1 | 0 | 1, u_full, g_full, m_full, row_heights, col_widths)
        comp_buckets: dict[
            tuple[int, int, torch.device, torch.dtype],
            list[
                tuple[
                    _CompositeSpec,
                    int,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    list[int],
                    list[int],
                ]
            ],
        ] = {}
        ready_specs: list[_CompositeSpec] = []

        for spec in self.composite_specs:
            flat_ps = [p for row in spec.grid for p in row]
            if not all(id(p) in u_map for p in flat_ps):
                continue
            ready_specs.append(spec)
            for p in flat_ps:
                handled.add(id(p))
            p0 = flat_ps[0]
            col_widths = [p.shape[1] for p in spec.grid[0]]
            if spec.uv_split:
                row_heights = [row[0].shape[0] // 2 for row in spec.grid]
                for half_i in (0, 1):
                    u_rows = []
                    g_rows = []
                    m_rows = []
                    for row in spec.grid:
                        h2 = row[0].shape[0] // 2
                        sl = slice(0, h2) if half_i == 0 else slice(h2, 2 * h2)
                        u_rows.append(torch.cat([u_map[id(p)][sl] for p in row], dim=1))
                        g_rows.append(torch.cat([g_map[id(p)][sl] for p in row], dim=1))
                        m_rows.append(torch.cat([m_map[id(p)][sl] for p in row], dim=1))
                    u_full = torch.cat(u_rows, dim=0)
                    g_full = torch.cat(g_rows, dim=0)
                    m_full = torch.cat(m_rows, dim=0)
                    bkey = (u_full.shape[0], u_full.shape[1], p0.device, p0.dtype)
                    comp_buckets.setdefault(bkey, []).append(
                        (spec, half_i, u_full, g_full, m_full, row_heights, col_widths)
                    )
            else:
                row_heights = [row[0].shape[0] for row in spec.grid]
                u_full = torch.cat(
                    [torch.cat([u_map[id(p)] for p in row], dim=1) for row in spec.grid], dim=0
                )
                g_full = torch.cat(
                    [torch.cat([g_map[id(p)] for p in row], dim=1) for row in spec.grid], dim=0
                )
                m_full = torch.cat(
                    [torch.cat([m_map[id(p)] for p in row], dim=1) for row in spec.grid], dim=0
                )
                bkey = (u_full.shape[0], u_full.shape[1], p0.device, p0.dtype)
                comp_buckets.setdefault(bkey, []).append(
                    (spec, -1, u_full, g_full, m_full, row_heights, col_widths)
                )

        # Accumulate per-parameter updates (uv_split specs assemble both halves before applying)
        uv_halves: dict[int, list[torch.Tensor | None]] = {}
        apply_ps: list[torch.Tensor] = []
        apply_us: list[torch.Tensor] = []
        apply_scales: dict[float, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}

        for (m_dim, n_dim, _dev, p_dtype), items in comp_buckets.items():
            if self.opt_mode == "soap":
                g_stack = torch.stack([it[3] for it in items], dim=0)
                m_stack = torch.stack([it[4] for it in items], dim=0)
                b_ids = tuple(id(it[0].grid[0][0]) * 3 + (it[1] + 1) for it in items)
                b_st = self._soap_buckets.setdefault(("comp_soap", b_ids, m_dim, n_dim), {})
                u_soap = _batched_soap_step(
                    g_stack,
                    m_stack,
                    b_st,
                    beta1=beta,
                    beta2=self.soap_beta2,
                    precond_every=self.soap_precond_every,
                )
                out_mats = list(u_soap.to(p_dtype).unbind(0))
                step_scale = 1.0
            else:
                u_stack = torch.stack([it[2] for it in items], dim=0)
                u_orth = _batched_orthogonalize(u_stack, self.ortho_mode)
                if self.use_normuon:
                    v_shape = (m_dim, 1)
                    v_list: list[torch.Tensor] = []
                    v_keys: list[tuple[nn.Parameter, str]] = []
                    for spec, half_i, _uf, _gf, _mf, _rh, _cw in items:
                        anchor = spec.grid[0][0]
                        vk = f"comp_normuon_v_{half_i}" if half_i >= 0 else "comp_normuon_v"
                        st_a = self.state[anchor]
                        if vk not in st_a or st_a[vk].shape != v_shape:
                            st_a[vk] = torch.zeros(v_shape, device=anchor.device, dtype=torch.float32)
                        v_list.append(st_a[vk])
                        v_keys.append((anchor, vk))
                    v_stack = torch.stack(v_list, dim=0)
                    u_orth, v_new = _apply_normuon_neuron_norm(
                        u_orth,
                        v_stack,
                        reduce_dim=2,
                        beta2=self.normuon_beta2,
                    )
                    torch._foreach_copy_(v_list, list(v_new.unbind(0)))
                out_mats = list(u_orth.to(p_dtype).unbind(0))
                step_scale = 0.2 * math.sqrt(float(max(m_dim, n_dim)))

            for (spec, half_i, _uf, _gf, _mf, row_heights, col_widths), u_mat in zip(
                items, out_mats, strict=True
            ):
                row_chunks = u_mat.split(row_heights, dim=0)
                for ri, (row_ps, r_chunk) in enumerate(zip(spec.grid, row_chunks, strict=True)):
                    col_chunks = r_chunk.split(col_widths, dim=1)
                    for ci, (p, slice_u) in enumerate(zip(row_ps, col_chunks, strict=True)):
                        _ = (ri, ci)
                        if spec.uv_split:
                            buf = uv_halves.setdefault(id(p), [None, None])
                            buf[half_i] = slice_u
                            if buf[0] is not None and buf[1] is not None:
                                cat_u = torch.cat((buf[0], buf[1]), dim=0).contiguous()
                                b_ps, b_us = apply_scales.setdefault(step_scale, ([], []))
                                b_ps.append(p)
                                b_us.append(cat_u)
                        else:
                            b_ps, b_us = apply_scales.setdefault(step_scale, ([], []))
                            b_ps.append(p)
                            b_us.append(slice_u.contiguous())

        del apply_ps, apply_us, ready_specs
        for step_scale, (ps_b, us_b) in apply_scales.items():
            self._apply_updates(ps_b, us_b, lr=lr, scale=step_scale, wd=wd)
        return handled

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = closure() if closure is not None else None
        for pg in self.param_groups:
            kind = pg["kind"]
            lr = float(pg["lr"])
            wd = float(pg["weight_decay"])
            if kind in ("muon_2d", "muon_exp_uv", "muon_exp_o"):
                beta = float(pg["momentum"])
                ps_all: list[torch.Tensor] = []
                gs_f32: list[torch.Tensor] = []
                bufs_all: list[torch.Tensor] = []
                for p in pg["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(g, dtype=torch.float32)
                    ps_all.append(p)
                    gs_f32.append(g if g.dtype == torch.float32 else g.float())
                    bufs_all.append(st["buf"])
                if not ps_all:
                    continue

                if self.opt_mode == "soap":
                    # Standard EMA momentum in original basis (Vyas et al. 2024 Alg. 1)
                    torch._foreach_mul_(bufs_all, beta)
                    torch._foreach_add_(bufs_all, gs_f32, alpha=1.0 - beta)
                    us_in = bufs_all
                else:
                    # Vectorized multi-tensor Nesterov momentum (collapses ~300 launches -> 3!)
                    torch._foreach_mul_(bufs_all, beta)
                    torch._foreach_add_(bufs_all, gs_f32)
                    us_in = torch._foreach_add(gs_f32, bufs_all, alpha=beta)

                handled_ids: set[int] = set()
                if kind == "muon_2d" and self.composite_muon and self.composite_specs:
                    u_map = {id(p): u for p, u in zip(ps_all, us_in, strict=True)}
                    g_map = {id(p): g for p, g in zip(ps_all, gs_f32, strict=True)}
                    m_map = {id(p): b for p, b in zip(ps_all, bufs_all, strict=True)}
                    handled_ids = self._step_composite_muon_2d(
                        u_map, g_map, m_map, lr=lr, wd=wd, beta=beta
                    )

                buckets: dict[
                    tuple[int, int, torch.device, torch.dtype],
                    list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
                ] = {}
                for p, u_in, g32, m32 in zip(ps_all, us_in, gs_f32, bufs_all, strict=True):
                    if id(p) in handled_ids:
                        continue
                    buckets.setdefault((u_in.shape[0], u_in.shape[1], p.device, p.dtype), []).append(
                        (p, u_in, g32, m32)
                    )
                for (m_dim, n_dim, _dev, p_dtype), items in buckets.items():
                    ps = [p for p, _, _, _ in items]
                    if self.opt_mode == "soap":
                        p_ids = tuple(id(p) for p in ps)
                        if kind == "muon_exp_uv":
                            d_exp = n_dim // 2
                            n_items = len(items)
                            g_stack = (
                                torch.stack([g32 for _, _, g32, _ in items], dim=0)
                                .view(n_items, m_dim, 2, d_exp)
                                .transpose(1, 2)
                                .reshape(n_items * 2, m_dim, d_exp)
                                .contiguous()
                            )
                            m_stack = (
                                torch.stack([m32 for _, _, _, m32 in items], dim=0)
                                .view(n_items, m_dim, 2, d_exp)
                                .transpose(1, 2)
                                .reshape(n_items * 2, m_dim, d_exp)
                                .contiguous()
                            )
                            b_st = self._soap_buckets.setdefault(("exp_uv", p_ids, m_dim, d_exp), {})
                            u2_flat = _batched_soap_step(
                                g_stack,
                                m_stack,
                                b_st,
                                beta1=beta,
                                beta2=self.soap_beta2,
                                precond_every=self.soap_precond_every,
                            )
                            u2_cat = (
                                u2_flat.view(n_items, 2, m_dim, d_exp)
                                .transpose(1, 2)
                                .reshape(n_items, m_dim, n_dim)
                                .to(p_dtype)
                            )
                            us_soap = list(u2_cat.unbind(0))
                        else:
                            g_stack = torch.stack([g32 for _, _, g32, _ in items], dim=0)
                            m_stack = torch.stack([m32 for _, _, _, m32 in items], dim=0)
                            b_st = self._soap_buckets.setdefault((kind, p_ids, m_dim, n_dim), {})
                            u_batch = _batched_soap_step(
                                g_stack,
                                m_stack,
                                b_st,
                                beta1=beta,
                                beta2=self.soap_beta2,
                                precond_every=self.soap_precond_every,
                            )
                            us_soap = list(u_batch.to(p_dtype).unbind(0))
                        self._apply_updates(ps, us_soap, lr=lr, scale=1.0, wd=wd)
                    elif kind == "muon_exp_uv":
                        d_exp = n_dim // 2
                        scale = 0.2 * math.sqrt(float(max(m_dim, d_exp)))
                        n_items = len(items)
                        u_stack = torch.stack([u for _, u, _, _ in items], dim=0)
                        g_stack = (
                            u_stack.view(n_items, m_dim, 2, d_exp)
                            .transpose(1, 2)
                            .reshape(n_items * 2, m_dim, d_exp)
                            .contiguous()
                        )
                        u2_flat = _batched_orthogonalize(g_stack, self.ortho_mode)
                        if self.use_normuon:
                            v_shape = (2, 1, d_exp)
                            v_list: list[torch.Tensor] = []
                            for p in ps:
                                st_p = self.state[p]
                                if "normuon_v" not in st_p or st_p["normuon_v"].shape != v_shape:
                                    st_p["normuon_v"] = torch.zeros(
                                        v_shape, device=p.device, dtype=torch.float32
                                    )
                                v_list.append(st_p["normuon_v"])
                            v_stack = torch.cat(v_list, dim=0)
                            u2_flat, v_new = _apply_normuon_neuron_norm(
                                u2_flat,
                                v_stack,
                                reduce_dim=1,
                                beta2=self.normuon_beta2,
                            )
                            torch._foreach_copy_(v_list, list(v_new.view(n_items, 2, 1, d_exp).unbind(0)))
                        u2_cat = (
                            u2_flat.view(n_items, 2, m_dim, d_exp)
                            .transpose(1, 2)
                            .reshape(n_items, m_dim, n_dim)
                            .to(p_dtype)
                        )
                        us = list(u2_cat.unbind(0))
                        self._apply_updates(ps, us, lr=lr, scale=scale, wd=wd)
                    else:
                        scale = 0.2 * math.sqrt(float(max(m_dim, n_dim)))
                        u_orth = _batched_orthogonalize(
                            torch.stack([u for _, u, _, _ in items], dim=0), self.ortho_mode
                        )
                        if self.use_normuon:
                            reduce_dim = 2 if kind == "muon_2d" else 1
                            v_shape_2d = (m_dim, 1) if reduce_dim == 2 else (1, n_dim)
                            v_list_2d: list[torch.Tensor] = []
                            for p in ps:
                                st_p = self.state[p]
                                if "normuon_v" not in st_p or st_p["normuon_v"].shape != v_shape_2d:
                                    st_p["normuon_v"] = torch.zeros(
                                        v_shape_2d, device=p.device, dtype=torch.float32
                                    )
                                v_list_2d.append(st_p["normuon_v"])
                            v_stack_2d = torch.stack(v_list_2d, dim=0)
                            u_orth, v_new_2d = _apply_normuon_neuron_norm(
                                u_orth,
                                v_stack_2d,
                                reduce_dim=reduce_dim,
                                beta2=self.normuon_beta2,
                            )
                            torch._foreach_copy_(v_list_2d, list(v_new_2d.unbind(0)))
                        us = list(u_orth.to(p_dtype).unbind(0))
                        self._apply_updates(ps, us, lr=lr, scale=scale, wd=wd)
            else:
                b1, b2 = pg["betas"]
                eps = float(pg["eps"])
                cuda_buckets: dict[
                    tuple[torch.device, torch.dtype],
                    tuple[
                        list[torch.Tensor],
                        list[torch.Tensor],
                        list[torch.Tensor],
                        list[torch.Tensor],
                        list[torch.Tensor],
                    ],
                ] = {}
                cpu_items: list[torch.Tensor] = []
                for p in pg["params"]:
                    if p.grad is None:
                        continue
                    if p.is_cuda and hasattr(torch, "_fused_adamw_"):
                        st = self.state[p]
                        if "step_t" not in st:
                            st["step_t"] = torch.zeros((), device=p.device, dtype=torch.float32)
                            st["exp_avg"] = torch.zeros_like(p)
                            st["exp_avg_sq"] = torch.zeros_like(p)
                        key = (p.device, p.dtype)
                        bkt = cuda_buckets.setdefault(key, ([], [], [], [], []))
                        bkt[0].append(p)
                        bkt[1].append(p.grad.to(p.dtype))
                        bkt[2].append(st["exp_avg"])
                        bkt[3].append(st["exp_avg_sq"])
                        bkt[4].append(st["step_t"])
                    else:
                        cpu_items.append(p)

                for ps_b, gs_b, ms_b, vs_b, steps_b in cuda_buckets.values():
                    torch._foreach_add_(steps_b, 1.0)
                    fused_wd = 0.0 if (self.cautious_wd and wd != 0.0) else wd
                    torch._fused_adamw_(
                        ps_b,
                        gs_b,
                        ms_b,
                        vs_b,
                        [],
                        steps_b,
                        amsgrad=False,
                        lr=lr,
                        beta1=b1,
                        beta2=b2,
                        weight_decay=fused_wd,
                        eps=eps,
                        maximize=False,
                    )
                    if self.cautious_wd and wd != 0.0:
                        masks = torch._foreach_mul(ps_b, ms_b)
                        torch._foreach_sign_(masks)
                        torch._foreach_clamp_min_(masks, 0.0)
                        torch._foreach_mul_(masks, ps_b)
                        torch._foreach_add_(ps_b, masks, alpha=-lr * wd)

                for p in cpu_items:
                    assert p.grad is not None
                    g = p.grad.float()
                    st = self.state[p]
                    if "step" not in st:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(g)
                        st["exp_avg_sq"] = torch.zeros_like(g)
                    st["step"] += 1
                    m = st["exp_avg"]
                    v = st["exp_avg_sq"]
                    m.mul_(b1).add_(g, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    bc1 = 1.0 - b1 ** st["step"]
                    bc2 = 1.0 - b2 ** st["step"]
                    denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                    step_size = lr / bc1
                    upd = (m / denom).to(p.dtype)
                    if wd != 0.0:
                        if self.cautious_wd:
                            p.add_(p * (upd * p > 0).to(p.dtype), alpha=-lr * wd)
                        else:
                            p.mul_(1.0 - lr * wd)
                    p.add_(upd, alpha=-step_size)
        return loss
