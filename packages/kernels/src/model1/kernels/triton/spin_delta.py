"""Blackwell/CUDA Triton kernels for Bi-Covariant Gauge-Equivariant `Spin(4)`-DeltaNet.

Implements the exact gauge reduction of the non-abelian `Spin(4)` fast-weight recurrence:
    S_t = exp(g_t) * (I - beta_t * k_t k_t^T) * L(C_t) * S_{t-1} * L(D_t)^T + beta_t * k_t v_t^T
    y_t^T = q_t^T S_t

via cumulative unit-quaternion prefix scans `P_t = D_t ... D_0`, `Q_t = C_t ... C_0`:
    1. `quat_prefix_scan_triton`: O(log T) parallel `tl.associative_scan` forward and exact
       reverse affine suffix-scan backward (zero gradient explosion, exact unit norm).
    2. `chunk_gated_delta_rule_triton`: Exact chunkwise WY-representation (`C = 64`) using a
       register-resident 16x16 Block-Schur `64x64` lower-triangular inverse Triton kernel,
       register-resident inter-chunk Tensor-Core state scan (fwd + bwd), and batched
       cuBLASLt/Inductor intra-chunk GEMMs.
    3. `spin_delta_rule_triton`: Full gauge-rotated forward + backward with zero Dynamo graph
       breaks (`torch.library.custom_op` + `@register_fake` + `@register_autograd`) and clean
       CPU PyTorch fallbacks.
"""

from __future__ import annotations

from typing import Any

from model1.common.backend import Backend, Framework
from model1.kernels.registry import register_kernel
from model1.kernels.triton._utils import HAS_TORCH, HAS_TRITON, tl, torch, triton

_CHUNK_SIZE = 64


def _quat_mul_torch(a: Any, b: Any) -> Any:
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


def _quat_conj_torch(q: Any) -> Any:
    q0, q1, q2, q3 = q.unbind(-1)
    return torch.stack((q0, -q1, -q2, -q3), dim=-1)


def _apply_rotor_torch(r: Any, x: Any, *, conjugate: bool = False) -> Any:
    """Left-multiply quaternion blocks of `x [B, H, T, D]` by rotors `r [B, H, T, R, 4]`."""
    b_sz, h_cnt, t_len, d_dim = x.shape
    n_q = d_dim // 4
    n_r = r.shape[-2]
    rep = n_q // n_r
    rq = _quat_conj_torch(r.float()) if conjugate else r.float()
    if rep != 1:
        rq = rq.repeat_interleave(rep, dim=-2)
    xq = x.float().view(b_sz, h_cnt, t_len, n_q, 4)
    return _quat_mul_torch(rq, xq).reshape(b_sz, h_cnt, t_len, d_dim).to(x.dtype)


def quat_prefix_scan_torch_ref(d: Any) -> Any:
    """Exact O(log T) Hillis-Steele PyTorch reference for `P[..., t] = d[..., t] * ... * d[..., 0]`.

    Args:
        d: `[B, H, T, M, 4]` unit quaternions.
    """
    t_len = int(d.shape[-3])
    p = d.float()
    if t_len <= 1:
        return p
    step = 1
    while step < t_len:
        left = p[..., :-step, :, :]
        right = p[..., step:, :, :]
        p = torch.cat((p[..., :step, :, :], _quat_mul_torch(right, left)), dim=-3)
        step <<= 1
    return p


def _unit_tril_inv_torch_ref(m: Any) -> Any:
    """Exact `(I + M)^{-1}` for strictly lower-triangular `M [..., C, C]` in FP32."""
    c_sz = int(m.shape[-1])
    eye = torch.eye(c_sz, device=m.device, dtype=torch.float32).expand_as(m)
    l_mat = eye + torch.tril(m.float(), diagonal=-1)
    return torch.linalg.solve_triangular(l_mat, eye, upper=False, unitriangular=True)


def _inter_chunk_delta_scan_torch_ref(
    k_decay: Any,
    w: Any,
    u: Any,
    g_last: Any,
) -> tuple[Any, Any]:
    """Exact PyTorch reference for Stage-C inter-chunk state propagation.

    Args:
        k_decay: `[B, H, N_c, C, D_k]` float32
        w: `[B, H, N_c, C, D_k]` float32
        u: `[B, H, N_c, C, D_v]` float32
        g_last: `[B, H, N_c]` float32
    Returns:
        `(s_hist [B, H, N_c, D_k, D_v], z [B, H, N_c, C, D_v])`
    """
    b_sz, h_cnt, n_c, _, d_k = k_decay.shape
    d_v = u.shape[-1]
    s = k_decay.new_zeros((b_sz, h_cnt, d_k, d_v), dtype=torch.float32)
    s_list = []
    z_list = []
    for c in range(n_c):
        s_list.append(s)
        z_c = u[:, :, c].float() - torch.matmul(w[:, :, c].float(), s)
        z_list.append(z_c)
        dec = torch.exp(g_last[:, :, c].float()).unsqueeze(-1).unsqueeze(-1)
        s = dec * s + torch.matmul(k_decay[:, :, c].float().transpose(-1, -2), z_c)
    return torch.stack(s_list, dim=2), torch.stack(z_list, dim=2)


def chunk_gated_delta_rule_torch_ref(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    *,
    chunk_size: int = _CHUNK_SIZE,
) -> Any:
    """Exact chunkwise WY PyTorch reference for Gated DeltaNet (`[B, H, T, D]`)."""
    orig_dtype = q.dtype
    b_sz, h_cnt, t_len, d_k = q.shape
    d_v = v.shape[-1]
    c_sz = int(chunk_size)

    pad = (c_sz - (t_len % c_sz)) % c_sz
    if pad > 0:
        q_p = torch.nn.functional.pad(q.float(), (0, 0, 0, pad))
        k_p = torch.nn.functional.pad(k.float(), (0, 0, 0, pad))
        v_p = torch.nn.functional.pad(v.float(), (0, 0, 0, pad))
        g_p = torch.nn.functional.pad(g.float(), (0, pad))
        b_p = torch.nn.functional.pad(beta.float(), (0, pad))
    else:
        q_p, k_p, v_p, g_p, b_p = q.float(), k.float(), v.float(), g.float(), beta.float()

    t_pad = t_len + pad
    n_c = t_pad // c_sz
    qc = q_p.view(b_sz, h_cnt, n_c, c_sz, d_k)
    kc = k_p.view(b_sz, h_cnt, n_c, c_sz, d_k)
    vc = v_p.view(b_sz, h_cnt, n_c, c_sz, d_v)
    gc = g_p.view(b_sz, h_cnt, n_c, c_sz)
    bc = b_p.view(b_sz, h_cnt, n_c, c_sz)

    g_cum = gc.cumsum(dim=-1)  # [B, H, N_c, C]
    g_diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)  # [B, H, N_c, C, C]
    tril_strict = torch.ones((c_sz, c_sz), device=q.device, dtype=torch.bool).tril(diagonal=-1)
    tril_incl = torch.ones((c_sz, c_sz), device=q.device, dtype=torch.bool).tril(diagonal=0)

    exp_strict = torch.where(tril_strict, g_diff, torch.zeros_like(g_diff)).exp() * tril_strict.float()
    exp_incl = torch.where(tril_incl, g_diff, torch.zeros_like(g_diff)).exp() * tril_incl.float()

    kkt = torch.matmul(kc, kc.transpose(-1, -2))
    m_mat = kkt * (bc.unsqueeze(-1) * exp_strict)
    a_mat = _unit_tril_inv_torch_ref(m_mat)

    g_exp = g_cum.exp()
    w = torch.matmul(a_mat, kc * (bc * g_exp).unsqueeze(-1))
    u = torch.matmul(a_mat, vc * bc.unsqueeze(-1))

    g_last = g_cum[..., -1]
    k_decay = kc * (g_last.unsqueeze(-1) - g_cum).exp().unsqueeze(-1)
    s_hist, z = _inter_chunk_delta_scan_torch_ref(k_decay, w, u, g_last)

    q_decay = qc * g_exp.unsqueeze(-1)
    p_causal = torch.matmul(qc, kc.transpose(-1, -2)) * exp_incl
    y = torch.matmul(q_decay, s_hist) + torch.matmul(p_causal, z)
    y = y.reshape(b_sz, h_cnt, t_pad, d_v)[:, :, :t_len, :]
    return y.to(orig_dtype)


def spin_delta_rule_torch_ref(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    d_rot: Any | None = None,
    c_rot: Any | None = None,
    *,
    chunk_size: int = _CHUNK_SIZE,
) -> Any:
    """Exact PyTorch reference for Bi-Covariant Gauge `Spin(4)`-DeltaNet."""
    q_eff, k_eff, v_eff = q, k, v
    p_scan = None
    if c_rot is not None:
        q_scan = quat_prefix_scan_torch_ref(c_rot)
        q_eff = _apply_rotor_torch(q_scan, q_eff, conjugate=True)
        k_eff = _apply_rotor_torch(q_scan, k_eff, conjugate=True)
    if d_rot is not None:
        p_scan = quat_prefix_scan_torch_ref(d_rot)
        v_eff = _apply_rotor_torch(p_scan, v_eff, conjugate=True)

    y_eff = chunk_gated_delta_rule_torch_ref(q_eff, k_eff, v_eff, g, beta, chunk_size=chunk_size)
    if p_scan is not None:
        y_eff = _apply_rotor_torch(p_scan, y_eff, conjugate=False)
    return y_eff


if HAS_TRITON:

    @triton.jit
    def _tl_qmul_left(a0, a1, a2, a3, b0, b1, b2, b3):
        """Associative left-product operator `op(a, b) = b * a` for prefix product `D_t * ... * D_0`."""
        c0 = b0 * a0 - b1 * a1 - b2 * a2 - b3 * a3
        c1 = b0 * a1 + b1 * a0 + b2 * a3 - b3 * a2
        c2 = b0 * a2 - b1 * a3 + b2 * a0 + b3 * a1
        c3 = b0 * a3 + b1 * a2 - b2 * a1 + b3 * a0
        return c0, c1, c2, c3

    @triton.jit
    def _tl_affine_quat_combine(
        am0, am1, am2, am3, av0, av1, av2, av3,
        bm0, bm1, bm2, bm3, bv0, bv1, bv2, bv3,
    ):
        """Associative affine operator for reverse suffix scan `A_k = g_k + m_k * A_{k-1}`."""
        # m_new = bm * am
        nm0 = bm0 * am0 - bm1 * am1 - bm2 * am2 - bm3 * am3
        nm1 = bm0 * am1 + bm1 * am0 + bm2 * am3 - bm3 * am2
        nm2 = bm0 * am2 - bm1 * am3 + bm2 * am0 + bm3 * am1
        nm3 = bm0 * am3 + bm1 * am2 - bm2 * am1 + bm3 * am0
        # v_new = bv + bm * av
        nv0 = bv0 + (bm0 * av0 - bm1 * av1 - bm2 * av2 - bm3 * av3)
        nv1 = bv1 + (bm0 * av1 + bm1 * av0 + bm2 * av3 - bm3 * av2)
        nv2 = bv2 + (bm0 * av2 - bm1 * av3 + bm2 * av0 + bm3 * av1)
        nv3 = bv3 + (bm0 * av3 + bm1 * av2 - bm2 * av1 + bm3 * av0)
        return nm0, nm1, nm2, nm3, nv0, nv1, nv2, nv3

    @triton.jit
    def _quat_prefix_scan_fwd_kernel(
        d_ptr,
        p_ptr,
        stride_d_n,
        stride_d_t,
        stride_p_n,
        stride_p_t,
        T,
        BLOCK_T: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        d_base = d_ptr + pid_n * stride_d_n
        p_base = p_ptr + pid_n * stride_p_n

        offs = tl.arange(0, BLOCK_T)
        c0 = 1.0
        c1 = 0.0
        c2 = 0.0
        c3 = 0.0
        n_tiles = tl.cdiv(T, BLOCK_T)

        for tile in range(0, n_tiles):
            rt = tile * BLOCK_T + offs
            mask = rt < T
            ptr = d_base + rt.to(tl.int64) * stride_d_t
            d0 = tl.load(ptr + 0, mask=mask, other=1.0).to(tl.float32)
            d1 = tl.load(ptr + 1, mask=mask, other=0.0).to(tl.float32)
            d2 = tl.load(ptr + 2, mask=mask, other=0.0).to(tl.float32)
            d3 = tl.load(ptr + 3, mask=mask, other=0.0).to(tl.float32)

            p0, p1, p2, p3 = tl.associative_scan((d0, d1, d2, d3), axis=0, combine_fn=_tl_qmul_left)
            # Right-multiply local prefix product by carry from previous tile: p_glob = p_loc * carry
            g0 = p0 * c0 - p1 * c1 - p2 * c2 - p3 * c3
            g1 = p0 * c1 + p1 * c0 + p2 * c3 - p3 * c2
            g2 = p0 * c2 - p1 * c3 + p2 * c0 + p3 * c1
            g3 = p0 * c3 + p1 * c2 - p2 * c1 + p3 * c0

            optr = p_base + rt.to(tl.int64) * stride_p_t
            tl.store(optr + 0, g0, mask=mask)
            tl.store(optr + 1, g1, mask=mask)
            tl.store(optr + 2, g2, mask=mask)
            tl.store(optr + 3, g3, mask=mask)

            is_last = offs == (BLOCK_T - 1)
            c0 = tl.sum(tl.where(is_last, g0, 0.0), axis=0)
            c1 = tl.sum(tl.where(is_last, g1, 0.0), axis=0)
            c2 = tl.sum(tl.where(is_last, g2, 0.0), axis=0)
            c3 = tl.sum(tl.where(is_last, g3, 0.0), axis=0)

    @triton.jit
    def _quat_prefix_scan_bwd_kernel(
        gp_ptr,
        d_ptr,
        p_ptr,
        gd_ptr,
        stride_gp_n,
        stride_gp_t,
        stride_d_n,
        stride_d_t,
        stride_p_n,
        stride_p_t,
        stride_gd_n,
        stride_gd_t,
        T,
        BLOCK_T: tl.constexpr,
    ):
        """Exact reverse suffix scan `A_t = gp_t + conj(d_{t+1}) * A_{t+1}`, `gd_t = A_t * conj(p_{t-1})`."""
        pid_n = tl.program_id(0).to(tl.int64)
        gp_base = gp_ptr + pid_n * stride_gp_n
        d_base = d_ptr + pid_n * stride_d_n
        p_base = p_ptr + pid_n * stride_p_n
        gd_base = gd_ptr + pid_n * stride_gd_n

        offs = tl.arange(0, BLOCK_T)
        ca0 = 0.0
        ca1 = 0.0
        ca2 = 0.0
        ca3 = 0.0
        n_tiles = tl.cdiv(T, BLOCK_T)

        for tile in range(0, n_tiles):
            rk = tile * BLOCK_T + offs
            mask = rk < T
            rt = T - 1 - rk  # descending time index: rk=0 -> t=T-1
            rt64 = rt.to(tl.int64)

            gp_p = gp_base + rt64 * stride_gp_t
            v0 = tl.load(gp_p + 0, mask=mask, other=0.0).to(tl.float32)
            v1 = tl.load(gp_p + 1, mask=mask, other=0.0).to(tl.float32)
            v2 = tl.load(gp_p + 2, mask=mask, other=0.0).to(tl.float32)
            v3 = tl.load(gp_p + 3, mask=mask, other=0.0).to(tl.float32)

            # Multiplier m_k = conj(d[t+1]) when t+1 < T, else identity (1,0,0,0)
            has_next = mask & (rt + 1 < T)
            dn_p = d_base + (rt64 + 1) * stride_d_t
            m0 = tl.load(dn_p + 0, mask=has_next, other=1.0).to(tl.float32)
            m1 = -tl.load(dn_p + 1, mask=has_next, other=0.0).to(tl.float32)
            m2 = -tl.load(dn_p + 2, mask=has_next, other=0.0).to(tl.float32)
            m3 = -tl.load(dn_p + 3, mask=has_next, other=0.0).to(tl.float32)

            sm0, sm1, sm2, sm3, sv0, sv1, sv2, sv3 = tl.associative_scan(
                (m0, m1, m2, m3, v0, v1, v2, v3),
                axis=0,
                combine_fn=_tl_affine_quat_combine,
            )

            # Incorporate carry_a from previous (later-in-time) tile: A = sv + sm * carry_a
            a0 = sv0 + (sm0 * ca0 - sm1 * ca1 - sm2 * ca2 - sm3 * ca3)
            a1 = sv1 + (sm0 * ca1 + sm1 * ca0 + sm2 * ca3 - sm3 * ca2)
            a2 = sv2 + (sm0 * ca2 - sm1 * ca3 + sm2 * ca0 + sm3 * ca1)
            a3 = sv3 + (sm0 * ca3 + sm1 * ca2 - sm2 * ca1 + sm3 * ca0)

            # grad_d[t] = A[t] * conj(p[t-1]) for t > 0, else A[0]
            has_prev = mask & (rt > 0)
            pp_p = p_base + (rt64 - 1) * stride_p_t
            pc0 = tl.load(pp_p + 0, mask=has_prev, other=1.0).to(tl.float32)
            pc1 = -tl.load(pp_p + 1, mask=has_prev, other=0.0).to(tl.float32)
            pc2 = -tl.load(pp_p + 2, mask=has_prev, other=0.0).to(tl.float32)
            pc3 = -tl.load(pp_p + 3, mask=has_prev, other=0.0).to(tl.float32)

            gd0 = a0 * pc0 - a1 * pc1 - a2 * pc2 - a3 * pc3
            gd1 = a0 * pc1 + a1 * pc0 + a2 * pc3 - a3 * pc2
            gd2 = a0 * pc2 - a1 * pc3 + a2 * pc0 + a3 * pc1
            gd3 = a0 * pc3 + a1 * pc2 - a2 * pc1 + a3 * pc0

            gd_p = gd_base + rt64 * stride_gd_t
            tl.store(gd_p + 0, gd0, mask=mask)
            tl.store(gd_p + 1, gd1, mask=mask)
            tl.store(gd_p + 2, gd2, mask=mask)
            tl.store(gd_p + 3, gd3, mask=mask)

            is_last = offs == (BLOCK_T - 1)
            ca0 = tl.sum(tl.where(is_last, a0, 0.0), axis=0)
            ca1 = tl.sum(tl.where(is_last, a1, 0.0), axis=0)
            ca2 = tl.sum(tl.where(is_last, a2, 0.0), axis=0)
            ca3 = tl.sum(tl.where(is_last, a3, 0.0), axis=0)

    @triton.jit
    def _inv_unit_tril_16(m_blk):
        """Exact register-resident forward substitution for 16x16 `(I + M)^{-1}`."""
        r = tl.arange(0, 16)
        c = tl.arange(0, 16)
        a = tl.where(r[:, None] == c[None, :], 1.0, 0.0)
        for i in tl.static_range(1, 16):
            # Row i of strictly lower-triangular M (entries j < i)
            m_row = tl.sum(tl.where(r[:, None] == i, m_blk, 0.0), axis=0)
            # a_row = e_i - sum_{j < i} m_row[j] * a[j, :]
            a_row = tl.where(c == i, 1.0, 0.0) - tl.sum(m_row[:, None] * a, axis=0)
            a = tl.where(r[:, None] == i, a_row[None, :], a)
        return a

    @triton.jit
    def _ld_16(base_ptr, stride_r, br: tl.constexpr, bc: tl.constexpr, strict: tl.constexpr):
        r = tl.arange(0, 16)
        c = tl.arange(0, 16)
        rr = (br + r).to(tl.int64)
        cc = (bc + c).to(tl.int64)
        v = tl.load(base_ptr + rr[:, None] * stride_r + cc[None, :]).to(tl.float32)
        if strict:
            v = tl.where(r[:, None] > c[None, :], v, 0.0)
        return v

    @triton.jit
    def _st_16(base_ptr, stride_r, br: tl.constexpr, bc: tl.constexpr, val):
        r = tl.arange(0, 16)
        c = tl.arange(0, 16)
        rr = (br + r).to(tl.int64)
        cc = (bc + c).to(tl.int64)
        tl.store(base_ptr + rr[:, None] * stride_r + cc[None, :], val)

    @triton.jit
    def _unit_tril_inv_64_fwd_kernel(
        m_ptr,
        a_ptr,
        stride_m_n,
        stride_m_r,
        stride_a_n,
        stride_a_r,
    ):
        """Exact register-resident 16x16 Block-Schur inverse of 64x64 `(I + M)`."""
        pid = tl.program_id(0).to(tl.int64)
        mb = m_ptr + pid * stride_m_n
        ab = a_ptr + pid * stride_a_n

        # 1. Exact 16x16 diagonal block inverses
        a00 = _inv_unit_tril_16(_ld_16(mb, stride_m_r, 0, 0, True))
        a11 = _inv_unit_tril_16(_ld_16(mb, stride_m_r, 16, 16, True))
        a22 = _inv_unit_tril_16(_ld_16(mb, stride_m_r, 32, 32, True))
        a33 = _inv_unit_tril_16(_ld_16(mb, stride_m_r, 48, 48, True))

        # 2. Exact Block-Schur off-diagonal blocks (IEEE FP32 16x16 dot)
        l10 = _ld_16(mb, stride_m_r, 16, 0, False)
        l20 = _ld_16(mb, stride_m_r, 32, 0, False)
        l21 = _ld_16(mb, stride_m_r, 32, 16, False)
        l30 = _ld_16(mb, stride_m_r, 48, 0, False)
        l31 = _ld_16(mb, stride_m_r, 48, 16, False)
        l32 = _ld_16(mb, stride_m_r, 48, 32, False)

        a10 = -tl.dot(a11, tl.dot(l10, a00, input_precision="ieee"), input_precision="ieee")
        a21 = -tl.dot(a22, tl.dot(l21, a11, input_precision="ieee"), input_precision="ieee")
        a32 = -tl.dot(a33, tl.dot(l32, a22, input_precision="ieee"), input_precision="ieee")

        t20 = tl.dot(l20, a00, input_precision="ieee") + tl.dot(l21, a10, input_precision="ieee")
        a20 = -tl.dot(a22, t20, input_precision="ieee")

        t31 = tl.dot(l31, a11, input_precision="ieee") + tl.dot(l32, a21, input_precision="ieee")
        a31 = -tl.dot(a33, t31, input_precision="ieee")

        t30 = (
            tl.dot(l30, a00, input_precision="ieee")
            + tl.dot(l31, a10, input_precision="ieee")
            + tl.dot(l32, a20, input_precision="ieee")
        )
        a30 = -tl.dot(a33, t30, input_precision="ieee")

        zeros = tl.zeros((16, 16), dtype=tl.float32)
        _st_16(ab, stride_a_r, 0, 0, a00)
        _st_16(ab, stride_a_r, 0, 16, zeros)
        _st_16(ab, stride_a_r, 0, 32, zeros)
        _st_16(ab, stride_a_r, 0, 48, zeros)

        _st_16(ab, stride_a_r, 16, 0, a10)
        _st_16(ab, stride_a_r, 16, 16, a11)
        _st_16(ab, stride_a_r, 16, 32, zeros)
        _st_16(ab, stride_a_r, 16, 48, zeros)

        _st_16(ab, stride_a_r, 32, 0, a20)
        _st_16(ab, stride_a_r, 32, 16, a21)
        _st_16(ab, stride_a_r, 32, 32, a22)
        _st_16(ab, stride_a_r, 32, 48, zeros)

        _st_16(ab, stride_a_r, 48, 0, a30)
        _st_16(ab, stride_a_r, 48, 16, a31)
        _st_16(ab, stride_a_r, 48, 32, a32)
        _st_16(ab, stride_a_r, 48, 48, a33)

    @triton.jit
    def _inter_chunk_delta_fwd_kernel(
        kd_ptr,
        w_ptr,
        u_ptr,
        gl_ptr,
        sh_ptr,
        z_ptr,
        stride_kd_bh,
        stride_kd_nc,
        stride_kd_c,
        stride_w_bh,
        stride_w_nc,
        stride_w_c,
        stride_u_bh,
        stride_u_nc,
        stride_u_c,
        stride_gl_bh,
        stride_sh_bh,
        stride_sh_nc,
        stride_sh_k,
        stride_z_bh,
        stride_z_nc,
        stride_z_c,
        N_C,
        D_K: tl.constexpr,
        D_V: tl.constexpr,
        C_SZ: tl.constexpr,
        USE_TF32: tl.constexpr,
    ):
        """Register-resident inter-chunk DeltaNet recurrence `S_c` & `Z_c = U_c - W_c @ S_c`."""
        pid = tl.program_id(0).to(tl.int64)
        rc = tl.arange(0, C_SZ).to(tl.int64)
        rk = tl.arange(0, D_K).to(tl.int64)
        rv = tl.arange(0, D_V).to(tl.int64)

        kd_base = kd_ptr + pid * stride_kd_bh
        w_base = w_ptr + pid * stride_w_bh
        u_base = u_ptr + pid * stride_u_bh
        gl_base = gl_ptr + pid * stride_gl_bh
        sh_base = sh_ptr + pid * stride_sh_bh
        z_base = z_ptr + pid * stride_z_bh

        s = tl.zeros((D_K, D_V), dtype=tl.float32)
        prec: tl.constexpr = "tf32" if USE_TF32 else "ieee"

        for ci in range(0, N_C):
            c64 = tl.cast(ci, tl.int64)
            # Store S_hist[ci]
            tl.store(sh_base + c64 * stride_sh_nc + rk[:, None] * stride_sh_k + rv[None, :], s)

            w_c = tl.load(w_base + c64 * stride_w_nc + rc[:, None] * stride_w_c + rk[None, :]).to(tl.float32)
            u_c = tl.load(u_base + c64 * stride_u_nc + rc[:, None] * stride_u_c + rv[None, :]).to(tl.float32)
            kd_c = tl.load(kd_base + c64 * stride_kd_nc + rc[:, None] * stride_kd_c + rk[None, :]).to(tl.float32)
            gl_c = tl.load(gl_base + c64).to(tl.float32)

            z_c = u_c - tl.dot(w_c, s, input_precision=prec)
            tl.store(z_base + c64 * stride_z_nc + rc[:, None] * stride_z_c + rv[None, :], z_c)

            dec = tl.exp(gl_c)
            s = dec * s + tl.dot(tl.trans(kd_c), z_c, input_precision=prec)

    @triton.jit
    def _inter_chunk_delta_bwd_kernel(
        kd_ptr,
        w_ptr,
        gl_ptr,
        sh_ptr,
        z_ptr,
        dsh_ptr,
        dz_ptr,
        dkd_ptr,
        dw_ptr,
        du_ptr,
        dgl_ptr,
        stride_kd_bh,
        stride_kd_nc,
        stride_kd_c,
        stride_w_bh,
        stride_w_nc,
        stride_w_c,
        stride_gl_bh,
        stride_sh_bh,
        stride_sh_nc,
        stride_sh_k,
        stride_z_bh,
        stride_z_nc,
        stride_z_c,
        N_C,
        D_K: tl.constexpr,
        D_V: tl.constexpr,
        C_SZ: tl.constexpr,
        USE_TF32: tl.constexpr,
    ):
        """Exact reverse inter-chunk DeltaNet backward keeping `dS [D_K, D_V]` in registers."""
        pid = tl.program_id(0).to(tl.int64)
        rc = tl.arange(0, C_SZ).to(tl.int64)
        rk = tl.arange(0, D_K).to(tl.int64)
        rv = tl.arange(0, D_V).to(tl.int64)

        kd_base = kd_ptr + pid * stride_kd_bh
        w_base = w_ptr + pid * stride_w_bh
        gl_base = gl_ptr + pid * stride_gl_bh
        sh_base = sh_ptr + pid * stride_sh_bh
        z_base = z_ptr + pid * stride_z_bh
        dsh_base = dsh_ptr + pid * stride_sh_bh
        dz_base = dz_ptr + pid * stride_z_bh
        dkd_base = dkd_ptr + pid * stride_kd_bh
        dw_base = dw_ptr + pid * stride_w_bh
        du_base = du_ptr + pid * stride_z_bh
        dgl_base = dgl_ptr + pid * stride_gl_bh

        ds = tl.zeros((D_K, D_V), dtype=tl.float32)
        prec: tl.constexpr = "tf32" if USE_TF32 else "ieee"

        for step in range(0, N_C):
            c64 = tl.cast(N_C - 1 - step, tl.int64)
            kd_c = tl.load(kd_base + c64 * stride_kd_nc + rc[:, None] * stride_kd_c + rk[None, :]).to(tl.float32)
            w_c = tl.load(w_base + c64 * stride_w_nc + rc[:, None] * stride_w_c + rk[None, :]).to(tl.float32)
            s_c = tl.load(sh_base + c64 * stride_sh_nc + rk[:, None] * stride_sh_k + rv[None, :]).to(tl.float32)
            z_c = tl.load(z_base + c64 * stride_z_nc + rc[:, None] * stride_z_c + rv[None, :]).to(tl.float32)
            dsh_c = tl.load(dsh_base + c64 * stride_sh_nc + rk[:, None] * stride_sh_k + rv[None, :]).to(tl.float32)
            dz_c = tl.load(dz_base + c64 * stride_z_nc + rc[:, None] * stride_z_c + rv[None, :]).to(tl.float32)
            gl_c = tl.load(gl_base + c64).to(tl.float32)
            dec = tl.exp(gl_c)

            dz_tot = dz_c + tl.dot(kd_c, ds, input_precision=prec)
            dkd_c = tl.dot(z_c, tl.trans(ds), input_precision=prec)
            dgl_c = dec * tl.sum(s_c * ds)
            dw_c = -tl.dot(dz_tot, tl.trans(s_c), input_precision=prec)

            tl.store(dkd_base + c64 * stride_kd_nc + rc[:, None] * stride_kd_c + rk[None, :], dkd_c)
            tl.store(du_base + c64 * stride_z_nc + rc[:, None] * stride_z_c + rv[None, :], dz_tot)
            tl.store(dw_base + c64 * stride_w_nc + rc[:, None] * stride_w_c + rk[None, :], dw_c)
            tl.store(dgl_base + c64, dgl_c)

            ds = dsh_c + dec * ds - tl.dot(tl.trans(w_c), dz_tot, input_precision=prec)


if HAS_TORCH and HAS_TRITON:

    @torch.library.custom_op("model1_kernels::quat_prefix_scan", mutates_args=())
    def _quat_prefix_scan_op(d: torch.Tensor) -> torch.Tensor:
        # Input: [B, H, T, M, 4] -> flatten to [N, T, 4] via permute for stride-1 channel access
        b_sz, h_cnt, t_len, m_cnt, _ = d.shape
        d_nt = d.float().permute(0, 1, 3, 2, 4).contiguous().view(b_sz * h_cnt * m_cnt, t_len, 4)
        p_nt = torch.empty_like(d_nt)
        if t_len > 0 and d_nt.shape[0] > 0:
            block_t = 128 if t_len <= 128 else 256
            _quat_prefix_scan_fwd_kernel[(d_nt.shape[0],)](
                d_nt,
                p_nt,
                d_nt.stride(0),
                d_nt.stride(1),
                p_nt.stride(0),
                p_nt.stride(1),
                t_len,
                BLOCK_T=block_t,
                num_warps=4,
            )
        return p_nt.view(b_sz, h_cnt, m_cnt, t_len, 4).permute(0, 1, 3, 2, 4).contiguous()

    @_quat_prefix_scan_op.register_fake
    def _quat_prefix_scan_fake(d: torch.Tensor) -> torch.Tensor:
        return torch.empty(d.shape, device=d.device, dtype=torch.float32)

    @torch.library.custom_op("model1_kernels::quat_prefix_scan_bwd", mutates_args=())
    def _quat_prefix_scan_bwd_op(
        gp: torch.Tensor, d: torch.Tensor, p: torch.Tensor
    ) -> torch.Tensor:
        b_sz, h_cnt, t_len, m_cnt, _ = d.shape
        n_seq = b_sz * h_cnt * m_cnt
        gp_nt = gp.float().permute(0, 1, 3, 2, 4).contiguous().view(n_seq, t_len, 4)
        d_nt = d.float().permute(0, 1, 3, 2, 4).contiguous().view(n_seq, t_len, 4)
        p_nt = p.float().permute(0, 1, 3, 2, 4).contiguous().view(n_seq, t_len, 4)
        gd_nt = torch.empty_like(d_nt)
        if t_len > 0 and n_seq > 0:
            block_t = 128
            _quat_prefix_scan_bwd_kernel[(n_seq,)](
                gp_nt,
                d_nt,
                p_nt,
                gd_nt,
                gp_nt.stride(0),
                gp_nt.stride(1),
                d_nt.stride(0),
                d_nt.stride(1),
                p_nt.stride(0),
                p_nt.stride(1),
                gd_nt.stride(0),
                gd_nt.stride(1),
                t_len,
                BLOCK_T=block_t,
                num_warps=4,
            )
        return gd_nt.view(b_sz, h_cnt, m_cnt, t_len, 4).permute(0, 1, 3, 2, 4).contiguous().to(d.dtype)

    @_quat_prefix_scan_bwd_op.register_fake
    def _quat_prefix_scan_bwd_fake(
        gp: torch.Tensor, d: torch.Tensor, p: torch.Tensor
    ) -> torch.Tensor:
        return torch.empty(d.shape, device=d.device, dtype=d.dtype)

    def _quat_prefix_scan_setup(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        (d,) = inputs
        ctx.save_for_backward(d, output)

    def _quat_prefix_scan_autograd_bwd(ctx: Any, grad_p: torch.Tensor) -> torch.Tensor:
        d, p = ctx.saved_tensors
        return _quat_prefix_scan_bwd_op(grad_p, d, p)

    _quat_prefix_scan_op.register_autograd(
        _quat_prefix_scan_autograd_bwd, setup_context=_quat_prefix_scan_setup
    )

    @torch.library.custom_op("model1_kernels::unit_tril_inv_64", mutates_args=())
    def _unit_tril_inv_64_op(m: torch.Tensor) -> torch.Tensor:
        orig_shape = m.shape
        m_c = m.float().contiguous().view(-1, 64, 64)
        a_c = torch.empty_like(m_c)
        if m_c.shape[0] > 0:
            _unit_tril_inv_64_fwd_kernel[(m_c.shape[0],)](
                m_c,
                a_c,
                m_c.stride(0),
                m_c.stride(1),
                a_c.stride(0),
                a_c.stride(1),
                num_warps=4,
            )
        return a_c.view(orig_shape)

    @_unit_tril_inv_64_op.register_fake
    def _unit_tril_inv_64_fake(m: torch.Tensor) -> torch.Tensor:
        return torch.empty(m.shape, device=m.device, dtype=torch.float32)

    def _unit_tril_inv_64_setup(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        ctx.save_for_backward(output)

    def _unit_tril_inv_64_bwd(ctx: Any, grad_a: torch.Tensor) -> torch.Tensor:
        (a,) = ctx.saved_tensors
        at = a.transpose(-1, -2)
        dm = -torch.matmul(torch.matmul(at, grad_a.float()), at)
        return torch.tril(dm, diagonal=-1).to(grad_a.dtype)

    _unit_tril_inv_64_op.register_autograd(
        _unit_tril_inv_64_bwd, setup_context=_unit_tril_inv_64_setup
    )

    @torch.library.custom_op("model1_kernels::inter_chunk_delta_scan", mutates_args=())
    def _inter_chunk_delta_scan_op(
        k_decay: torch.Tensor,
        w: torch.Tensor,
        u: torch.Tensor,
        g_last: torch.Tensor,
        use_tf32: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b_sz, h_cnt, n_c, c_sz, d_k = k_decay.shape
        d_v = u.shape[-1]
        kd_c = k_decay.float().contiguous()
        w_c = w.float().contiguous()
        u_c = u.float().contiguous()
        gl_c = g_last.float().contiguous()
        s_hist = torch.empty((b_sz, h_cnt, n_c, d_k, d_v), device=k_decay.device, dtype=torch.float32)
        z = torch.empty((b_sz, h_cnt, n_c, c_sz, d_v), device=k_decay.device, dtype=torch.float32)
        if b_sz * h_cnt > 0 and n_c > 0:
            _inter_chunk_delta_fwd_kernel[(b_sz * h_cnt,)](
                kd_c,
                w_c,
                u_c,
                gl_c,
                s_hist,
                z,
                kd_c.stride(1),
                kd_c.stride(2),
                kd_c.stride(3),
                w_c.stride(1),
                w_c.stride(2),
                w_c.stride(3),
                u_c.stride(1),
                u_c.stride(2),
                u_c.stride(3),
                gl_c.stride(1),
                s_hist.stride(1),
                s_hist.stride(2),
                s_hist.stride(3),
                z.stride(1),
                z.stride(2),
                z.stride(3),
                n_c,
                D_K=d_k,
                D_V=d_v,
                C_SZ=c_sz,
                USE_TF32=use_tf32,
                num_warps=4,
                num_stages=1,
            )
        return s_hist, z

    @_inter_chunk_delta_scan_op.register_fake
    def _inter_chunk_delta_scan_fake(
        k_decay: torch.Tensor,
        w: torch.Tensor,
        u: torch.Tensor,
        g_last: torch.Tensor,
        use_tf32: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b_sz, h_cnt, n_c, c_sz, d_k = k_decay.shape
        d_v = u.shape[-1]
        return (
            torch.empty((b_sz, h_cnt, n_c, d_k, d_v), device=k_decay.device, dtype=torch.float32),
            torch.empty((b_sz, h_cnt, n_c, c_sz, d_v), device=k_decay.device, dtype=torch.float32),
        )

    @torch.library.custom_op("model1_kernels::inter_chunk_delta_scan_bwd", mutates_args=())
    def _inter_chunk_delta_scan_bwd_op(
        k_decay: torch.Tensor,
        w: torch.Tensor,
        g_last: torch.Tensor,
        s_hist: torch.Tensor,
        z: torch.Tensor,
        ds_hist: torch.Tensor,
        dz: torch.Tensor,
        use_tf32: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b_sz, h_cnt, n_c, c_sz, d_k = k_decay.shape
        d_v = z.shape[-1]
        kd_c = k_decay.float().contiguous()
        w_c = w.float().contiguous()
        gl_c = g_last.float().contiguous()
        sh_c = s_hist.float().contiguous()
        z_c = z.float().contiguous()
        dsh_c = ds_hist.float().contiguous()
        dz_c = dz.float().contiguous()

        dkd = torch.empty_like(kd_c)
        dw = torch.empty_like(w_c)
        du = torch.empty_like(z_c)
        dgl = torch.empty_like(gl_c)
        if b_sz * h_cnt > 0 and n_c > 0:
            _inter_chunk_delta_bwd_kernel[(b_sz * h_cnt,)](
                kd_c,
                w_c,
                gl_c,
                sh_c,
                z_c,
                dsh_c,
                dz_c,
                dkd,
                dw,
                du,
                dgl,
                kd_c.stride(1),
                kd_c.stride(2),
                kd_c.stride(3),
                w_c.stride(1),
                w_c.stride(2),
                w_c.stride(3),
                gl_c.stride(1),
                sh_c.stride(1),
                sh_c.stride(2),
                sh_c.stride(3),
                z_c.stride(1),
                z_c.stride(2),
                z_c.stride(3),
                n_c,
                D_K=d_k,
                D_V=d_v,
                C_SZ=c_sz,
                USE_TF32=use_tf32,
                num_warps=4,
                num_stages=1,
            )
        return dkd, dw, du, dgl

    @_inter_chunk_delta_scan_bwd_op.register_fake
    def _inter_chunk_delta_scan_bwd_fake(
        k_decay: torch.Tensor,
        w: torch.Tensor,
        g_last: torch.Tensor,
        s_hist: torch.Tensor,
        z: torch.Tensor,
        ds_hist: torch.Tensor,
        dz: torch.Tensor,
        use_tf32: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.empty(k_decay.shape, device=k_decay.device, dtype=torch.float32),
            torch.empty(w.shape, device=w.device, dtype=torch.float32),
            torch.empty(z.shape, device=z.device, dtype=torch.float32),
            torch.empty(g_last.shape, device=g_last.device, dtype=torch.float32),
        )

    def _inter_chunk_setup(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        k_decay, w, _u, g_last, use_tf32 = inputs
        s_hist, z = output
        ctx.use_tf32 = bool(use_tf32)
        ctx.save_for_backward(k_decay, w, g_last, s_hist, z)

    def _inter_chunk_autograd_bwd(
        ctx: Any, ds_hist: torch.Tensor, dz: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, None]:
        k_decay, w, g_last, s_hist, z = ctx.saved_tensors
        dkd, dw, du, dgl = _inter_chunk_delta_scan_bwd_op(
            k_decay, w, g_last, s_hist, z, ds_hist, dz, ctx.use_tf32
        )
        return dkd, dw, du, dgl, None

    _inter_chunk_delta_scan_op.register_autograd(
        _inter_chunk_autograd_bwd, setup_context=_inter_chunk_setup
    )


@register_kernel(
    "quat_prefix_scan",
    backend=Backend.CUDA,
    framework=Framework.TORCH,
    priority=100,
    dtypes=("fp32", "bf16"),
    description="Blackwell Triton O(log T) non-abelian SU(2) quaternion prefix scan (fwd+bwd)",
)
def quat_prefix_scan_triton(d: Any) -> Any:
    """Compute exact `P[..., t] = d[..., t] * ... * d[..., 0]` on `[B, H, T, M, 4]`."""
    if HAS_TORCH and HAS_TRITON and d.is_cuda and d.ndim == 5 and d.shape[-1] == 4:
        return _quat_prefix_scan_op(d)
    return quat_prefix_scan_torch_ref(d)


def chunk_gated_delta_rule_triton(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    *,
    chunk_size: int = _CHUNK_SIZE,
) -> Any:
    """Blackwell-accelerated exact chunkwise WY Gated DeltaNet (`[B, H, T, D]`)."""
    c_sz = int(chunk_size)
    b_sz, h_cnt, t_len, d_k = q.shape
    d_v = v.shape[-1]
    use_triton = (
        HAS_TORCH
        and HAS_TRITON
        and q.is_cuda
        and c_sz == 64
        and d_k in (32, 64, 128)
        and d_v in (32, 64, 128)
    )
    if not use_triton:
        return chunk_gated_delta_rule_torch_ref(q, k, v, g, beta, chunk_size=c_sz)

    orig_dtype = q.dtype
    use_tf32 = orig_dtype in (torch.bfloat16, torch.float16)

    pad = (c_sz - (t_len % c_sz)) % c_sz
    if pad > 0:
        q_p = torch.nn.functional.pad(q.float(), (0, 0, 0, pad))
        k_p = torch.nn.functional.pad(k.float(), (0, 0, 0, pad))
        v_p = torch.nn.functional.pad(v.float(), (0, 0, 0, pad))
        g_p = torch.nn.functional.pad(g.float(), (0, pad))
        b_p = torch.nn.functional.pad(beta.float(), (0, pad))
    else:
        q_p, k_p, v_p, g_p, b_p = q.float(), k.float(), v.float(), g.float(), beta.float()

    t_pad = t_len + pad
    n_c = t_pad // c_sz
    qc = q_p.view(b_sz, h_cnt, n_c, c_sz, d_k)
    kc = k_p.view(b_sz, h_cnt, n_c, c_sz, d_k)
    vc = v_p.view(b_sz, h_cnt, n_c, c_sz, d_v)
    gc = g_p.view(b_sz, h_cnt, n_c, c_sz)
    bc = b_p.view(b_sz, h_cnt, n_c, c_sz)

    g_cum = gc.cumsum(dim=-1)
    g_diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)
    tril_strict = torch.ones((c_sz, c_sz), device=q.device, dtype=torch.bool).tril(diagonal=-1)
    tril_incl = torch.ones((c_sz, c_sz), device=q.device, dtype=torch.bool).tril(diagonal=0)

    exp_strict = torch.where(tril_strict, g_diff, torch.zeros_like(g_diff)).exp() * tril_strict.float()
    exp_incl = torch.where(tril_incl, g_diff, torch.zeros_like(g_diff)).exp() * tril_incl.float()

    kkt = torch.matmul(kc, kc.transpose(-1, -2))
    m_mat = kkt * (bc.unsqueeze(-1) * exp_strict)
    a_mat = _unit_tril_inv_64_op(m_mat)

    g_exp = g_cum.exp()
    w = torch.matmul(a_mat, kc * (bc * g_exp).unsqueeze(-1))
    u = torch.matmul(a_mat, vc * bc.unsqueeze(-1))

    g_last = g_cum[..., -1]
    k_decay = kc * (g_last.unsqueeze(-1) - g_cum).exp().unsqueeze(-1)
    s_hist, z = _inter_chunk_delta_scan_op(k_decay, w, u, g_last, use_tf32)

    q_decay = qc * g_exp.unsqueeze(-1)
    p_causal = torch.matmul(qc, kc.transpose(-1, -2)) * exp_incl
    y = torch.matmul(q_decay, s_hist) + torch.matmul(p_causal, z)
    y = y.reshape(b_sz, h_cnt, t_pad, d_v)[:, :, :t_len, :]
    return y.to(orig_dtype)


@register_kernel(
    "spin_delta_rule",
    backend=Backend.CUDA,
    framework=Framework.TORCH,
    priority=100,
    dtypes=("fp32", "bf16"),
    description="Blackwell Triton Bi-Covariant Gauge Spin(4)-DeltaNet (chunkwise WY + SU(2) prefix scan)",
)
def spin_delta_rule_triton(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    d_rot: Any | None = None,
    c_rot: Any | None = None,
    *,
    chunk_size: int = _CHUNK_SIZE,
) -> Any:
    """Exact Bi-Covariant Gauge `Spin(4)`-DeltaNet on Blackwell Triton / CPU fallback."""
    q_eff, k_eff, v_eff = q, k, v
    p_scan = None
    if c_rot is not None:
        q_scan = quat_prefix_scan_triton(c_rot)
        q_eff = _apply_rotor_torch(q_scan, q_eff, conjugate=True)
        k_eff = _apply_rotor_torch(q_scan, k_eff, conjugate=True)
    if d_rot is not None:
        p_scan = quat_prefix_scan_triton(d_rot)
        v_eff = _apply_rotor_torch(p_scan, v_eff, conjugate=True)

    y_eff = chunk_gated_delta_rule_triton(q_eff, k_eff, v_eff, g, beta, chunk_size=chunk_size)
    if p_scan is not None:
        y_eff = _apply_rotor_torch(p_scan, y_eff, conjugate=False)
    return y_eff
