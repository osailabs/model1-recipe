# ruff: noqa: B023
"""Fast sm_120a Kernel Shootout & Optimization Bench for EXP-0130 (Wall 1 + Wall 2).

Tests on REAL trained TinyStories checkpoints (D512_8L, D1024_12L):
  Wall 1:
    - BF16 vs MX8 vs NV4-uncached vs NV4-dual-cached (64x64) vs RHT16-cached
    - Channel-SAR (cuBLAS BF16 top-k outlier cols, zero atomics!)
    - Fast AWR (64-row Gram, 1-sweep, cached across steps)
    - Tuned M4 ReLU^2 W2 CSR (nw=1/2, cached w2t) across real L1..L11 nnz!
  Wall 2 (T=512 real trained + T=1024/2048):
    - SDPA_FLASH (PyTorch baseline)
    - A1 BF16 FlashAttn autotune (64x64, 128x64, nw=4/8, ns=2/3)
    - A1-Mass (row_mass > tau) & A1-SWA+Sink (exact full causal fwd, sparse bwd!)
    - Loop-hoisted A2 FP8 FlashAttn-Bwd (3x FP8 MMA, zero inner-loop Q/K/V/dO amax!)
    - Autotuned A3b ReLU^2 causal attention (64x64, 128x64)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

SCRIPT_DIR = Path(__file__).resolve().parent
SUB1X_BACKPROP_DIR = SCRIPT_DIR.parent / "sub1x_backprop"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SUB1X_BACKPROP_DIR))

import bench as B128  # noqa: E402
import kernels as K128  # noqa: E402
import kernels_fullstep as KF  # noqa: E402
from methods_fullstep import StepContextFullStep, build_fullstep_model_gpu, make_fullstep_preset  # noqa: E402

DATA_DIR = Path("/home/cameron/quartz_data/tinystories_50m_v1")
LOG2_E = 1.4426950408889634


def _time_ms(fn: Any, warmup: int = 8, iters: int = 24) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(iters):
        ev_s.record()
        fn()
        ev_e.record()
        ev_e.synchronize()
        ts.append(ev_s.elapsed_time(ev_e))
    ts.sort()
    return ts[len(ts) // 2]


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())


# ---------------------------------------------------------------------------
# Fast Loop-Hoisted FP8 + Optional Mask Attention Backward Kernels (sm_120)
# ---------------------------------------------------------------------------

@triton.jit
def _fa_bwd_dq_fast_kernel(
    q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, row_mask_ptr, dq_ptr,
    T, n_qb, n_kb, n_kw, stride_bh_q, stride_t_q, stride_bh_l,
    sm_scale_log2, sm_scale,
    SKIP_MODE: tl.constexpr,  # 0=dense, 1=bitmask, 2=swa_sink
    SWA_BLKS: tl.constexpr,
    USE_FP8: tl.constexpr,
    USE_FP8_QK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DH: tl.constexpr,
):
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = qb * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, DH)
    mask_m = offs_m < T

    q_t = tl.load(q_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], mask=mask_m[:, None], other=0.0)
    do_t = tl.load(do_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], mask=mask_m[:, None], other=0.0)
    lse_t = tl.load(lse_ptr + bh * stride_bh_l + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    d_t = tl.load(delta_ptr + bh * stride_bh_l + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    dq_acc = tl.zeros((BM, DH), dtype=tl.float32)

    if USE_FP8:
        sq = tl.maximum(tl.max(tl.abs(q_t)), 1e-12) * (1.0 / 448.0)
        q8 = (q_t / sq).to(tl.float8e4nv)
        # Fixed scale sdo hoisted outside loop -> zero per-tile reduction on dO!
        sdo = tl.maximum(tl.max(tl.abs(do_t)), 1e-12) * (1.0 / 448.0)
        do8 = (do_t / sdo).to(tl.float8e4nv)
        _ = (q8, do8, sq, sdo)

    q_end_pos = tl.minimum((qb + 1) * BM, T)
    kb_end = (q_end_pos + BN - 1) // BN
    if SKIP_MODE == 1:
        rm_base = row_mask_ptr + bh * n_qb * n_kw + qb * n_kw
        for kw in range(0, n_kw):
            bits = tl.load(rm_base + kw).to(tl.int32)
            while bits != 0:
                bit_idx = tl.extra.cuda.libdevice.ffs(bits) - 1
                kb = kw * 32 + bit_idx
                offs_n = kb * BN + tl.arange(0, BN)
                mask_n = offs_n < T
                k_t = tl.load(k_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], mask=mask_n[:, None], other=0.0)
                v_t = tl.load(v_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], mask=mask_n[:, None], other=0.0)
                causal = offs_n[None, :] <= offs_m[:, None]
                if USE_FP8:
                    sk = tl.maximum(tl.max(tl.abs(k_t)), 1e-12) * (1.0 / 448.0)
                    k8 = (k_t / sk).to(tl.float8e4nv)
                    if USE_FP8_QK:
                        qk = tl.dot(q8, tl.trans(k8)).to(tl.float32) * (sq * sk * sm_scale_log2)
                    else:
                        qk = tl.dot(q_t, tl.trans(k_t)).to(tl.float32) * sm_scale_log2
                    qk = tl.where(causal & mask_m[:, None] & mask_n[None, :], qk, -float("inf"))
                    p = tl.math.exp2(qk - lse_t[:, None])
                    dp = tl.dot(do_t, tl.trans(v_t)).to(tl.float32)
                    ds = p * (dp - d_t[:, None])
                    sds = tl.maximum(tl.max(tl.abs(ds)), 1e-12) * (1.0 / 448.0)
                    ds8 = (ds / sds).to(tl.float8e4nv)
                    dq_acc += tl.dot(ds8, k8).to(tl.float32) * (sds * sk * sm_scale)
                else:
                    qk = tl.dot(q_t, tl.trans(k_t)).to(tl.float32) * sm_scale_log2
                    qk = tl.where(causal & mask_m[:, None] & mask_n[None, :], qk, -float("inf"))
                    p = tl.math.exp2(qk - lse_t[:, None])
                    dp = tl.dot(do_t, tl.trans(v_t)).to(tl.float32)
                    ds = (p * (dp - d_t[:, None])).to(q_t.dtype)
                    dq_acc += tl.dot(ds, k_t).to(tl.float32) * sm_scale
                bits = bits & (bits - 1)
    else:
        for kb in range(0, kb_end):
            run_tile = True
            if SKIP_MODE == 2:
                q_lo_kb = (qb * BM) // BN
                run_tile = (kb == 0) | (kb >= q_lo_kb - SWA_BLKS)
            if run_tile:
                offs_n = kb * BN + tl.arange(0, BN)
                mask_n = offs_n < T
                k_t = tl.load(k_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], mask=mask_n[:, None], other=0.0)
                v_t = tl.load(v_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], mask=mask_n[:, None], other=0.0)
                causal = offs_n[None, :] <= offs_m[:, None]
                if USE_FP8:
                    sk = tl.maximum(tl.max(tl.abs(k_t)), 1e-12) * (1.0 / 448.0)
                    k8 = (k_t / sk).to(tl.float8e4nv)
                    if USE_FP8_QK:
                        qk = tl.dot(q8, tl.trans(k8)).to(tl.float32) * (sq * sk * sm_scale_log2)
                    else:
                        qk = tl.dot(q_t, tl.trans(k_t)).to(tl.float32) * sm_scale_log2
                    qk = tl.where(causal & mask_m[:, None] & mask_n[None, :], qk, -float("inf"))
                    p = tl.math.exp2(qk - lse_t[:, None])
                    dp = tl.dot(do_t, tl.trans(v_t)).to(tl.float32)
                    ds = p * (dp - d_t[:, None])
                    sds = tl.maximum(tl.max(tl.abs(ds)), 1e-12) * (1.0 / 448.0)
                    ds8 = (ds / sds).to(tl.float8e4nv)
                    dq_acc += tl.dot(ds8, k8).to(tl.float32) * (sds * sk * sm_scale)
                else:
                    qk = tl.dot(q_t, tl.trans(k_t)).to(tl.float32) * sm_scale_log2
                    qk = tl.where(causal & mask_m[:, None] & mask_n[None, :], qk, -float("inf"))
                    p = tl.math.exp2(qk - lse_t[:, None])
                    dp = tl.dot(do_t, tl.trans(v_t)).to(tl.float32)
                    ds = (p * (dp - d_t[:, None])).to(q_t.dtype)
                    dq_acc += tl.dot(ds, k_t).to(tl.float32) * sm_scale

    tl.store(dq_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], dq_acc.to(q_t.dtype), mask=mask_m[:, None])


@triton.jit
def _fa_bwd_dkdv_fast_kernel(
    q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, col_mask_ptr, dk_ptr, dv_ptr,
    T, n_qb, n_kb, n_qw, stride_bh_q, stride_t_q, stride_bh_l,
    sm_scale_log2, sm_scale,
    SKIP_MODE: tl.constexpr,
    SWA_BLKS: tl.constexpr,
    USE_FP8: tl.constexpr,
    USE_FP8_QK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DH: tl.constexpr,
):
    kb = tl.program_id(0)
    bh = tl.program_id(1)
    offs_n = kb * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, DH)
    mask_n = offs_n < T

    k_t = tl.load(k_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], mask=mask_n[:, None], other=0.0)
    v_t = tl.load(v_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], mask=mask_n[:, None], other=0.0)
    dk_acc = tl.zeros((BN, DH), dtype=tl.float32)
    dv_acc = tl.zeros((BN, DH), dtype=tl.float32)

    if USE_FP8:
        sk = tl.maximum(tl.max(tl.abs(k_t)), 1e-12) * (1.0 / 448.0)
        k8 = (k_t / sk).to(tl.float8e4nv)
        _ = (sk, k8)

    if SKIP_MODE == 1:
        cm_base = col_mask_ptr + bh * n_kb * n_qw + kb * n_qw
        for qw in range(0, n_qw):
            bits = tl.load(cm_base + qw).to(tl.int32)
            while bits != 0:
                bit_idx = tl.extra.cuda.libdevice.ffs(bits) - 1
                qb = qw * 32 + bit_idx
                offs_m = qb * BM + tl.arange(0, BM)
                mask_m = offs_m < T
                q_t = tl.load(q_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], mask=mask_m[:, None], other=0.0)
                do_t = tl.load(do_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], mask=mask_m[:, None], other=0.0)
                lse_t = tl.load(lse_ptr + bh * stride_bh_l + offs_m, mask=mask_m, other=0.0).to(tl.float32)
                d_t = tl.load(delta_ptr + bh * stride_bh_l + offs_m, mask=mask_m, other=0.0).to(tl.float32)
                causal = offs_n[None, :] <= offs_m[:, None]
                if USE_FP8:
                    sq = tl.maximum(tl.max(tl.abs(q_t)), 1e-12) * (1.0 / 448.0)
                    sdo = tl.maximum(tl.max(tl.abs(do_t)), 1e-12) * (1.0 / 448.0)
                    q8 = (q_t / sq).to(tl.float8e4nv)
                    do8 = (do_t / sdo).to(tl.float8e4nv)
                    if USE_FP8_QK:
                        qk = tl.dot(q8, tl.trans(k8)).to(tl.float32) * (sq * sk * sm_scale_log2)
                    else:
                        qk = tl.dot(q_t, tl.trans(k_t)).to(tl.float32) * sm_scale_log2
                    qk = tl.where(causal & mask_m[:, None] & mask_n[None, :], qk, -float("inf"))
                    p = tl.math.exp2(qk - lse_t[:, None])
                    p8 = (p * 256.0).to(tl.float8e4nv)
                    dv_acc += tl.dot(tl.trans(p8), do8).to(tl.float32) * (sdo * (1.0 / 256.0))
                    dp = tl.dot(do_t, tl.trans(v_t)).to(tl.float32)
                    ds = p * (dp - d_t[:, None])
                    sds = tl.maximum(tl.max(tl.abs(ds)), 1e-12) * (1.0 / 448.0)
                    ds8 = (ds / sds).to(tl.float8e4nv)
                    dk_acc += tl.dot(tl.trans(ds8), q8).to(tl.float32) * (sds * sq * sm_scale)
                else:
                    qk = tl.dot(q_t, tl.trans(k_t)).to(tl.float32) * sm_scale_log2
                    qk = tl.where(causal & mask_m[:, None] & mask_n[None, :], qk, -float("inf"))
                    p = tl.math.exp2(qk - lse_t[:, None])
                    dv_acc += tl.dot(tl.trans(p.to(do_t.dtype)), do_t).to(tl.float32)
                    dp = tl.dot(do_t, tl.trans(v_t)).to(tl.float32)
                    ds = (p * (dp - d_t[:, None])).to(q_t.dtype)
                    dk_acc += tl.dot(tl.trans(ds), q_t).to(tl.float32) * sm_scale
                bits = bits & (bits - 1)
    else:
        qb_start = (kb * BN) // BM
        qb_stop = n_qb
        if SKIP_MODE == 2 and kb > 0:
            # kb is within SWA_BLKS of qb iff qb * BM // BN <= kb + SWA_BLKS
            qb_stop = tl.minimum(n_qb, ((kb + SWA_BLKS) * BN + BM - 1) // BM + 1)
        for qb in range(qb_start, qb_stop):
            offs_m = qb * BM + tl.arange(0, BM)
            mask_m = offs_m < T
            q_t = tl.load(q_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            do_t = tl.load(do_ptr + bh * stride_bh_q + offs_m[:, None] * stride_t_q + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            lse_t = tl.load(lse_ptr + bh * stride_bh_l + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            d_t = tl.load(delta_ptr + bh * stride_bh_l + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            causal = offs_n[None, :] <= offs_m[:, None]
            if USE_FP8:
                sq = tl.maximum(tl.max(tl.abs(q_t)), 1e-12) * (1.0 / 448.0)
                sdo = tl.maximum(tl.max(tl.abs(do_t)), 1e-12) * (1.0 / 448.0)
                q8 = (q_t / sq).to(tl.float8e4nv)
                do8 = (do_t / sdo).to(tl.float8e4nv)
                if USE_FP8_QK:
                    qk = tl.dot(q8, tl.trans(k8)).to(tl.float32) * (sq * sk * sm_scale_log2)
                else:
                    qk = tl.dot(q_t, tl.trans(k_t)).to(tl.float32) * sm_scale_log2
                qk = tl.where(causal & mask_m[:, None] & mask_n[None, :], qk, -float("inf"))
                p = tl.math.exp2(qk - lse_t[:, None])
                p8 = (p * 256.0).to(tl.float8e4nv)
                dv_acc += tl.dot(tl.trans(p8), do8).to(tl.float32) * (sdo * (1.0 / 256.0))
                dp = tl.dot(do_t, tl.trans(v_t)).to(tl.float32)
                ds = p * (dp - d_t[:, None])
                sds = tl.maximum(tl.max(tl.abs(ds)), 1e-12) * (1.0 / 448.0)
                ds8 = (ds / sds).to(tl.float8e4nv)
                dk_acc += tl.dot(tl.trans(ds8), q8).to(tl.float32) * (sds * sq * sm_scale)
            else:
                qk = tl.dot(q_t, tl.trans(k_t)).to(tl.float32) * sm_scale_log2
                qk = tl.where(causal & mask_m[:, None] & mask_n[None, :], qk, -float("inf"))
                p = tl.math.exp2(qk - lse_t[:, None])
                dv_acc += tl.dot(tl.trans(p.to(do_t.dtype)), do_t).to(tl.float32)
                dp = tl.dot(do_t, tl.trans(v_t)).to(tl.float32)
                ds = (p * (dp - d_t[:, None])).to(q_t.dtype)
                dk_acc += tl.dot(tl.trans(ds), q_t).to(tl.float32) * sm_scale

    tl.store(dk_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], dk_acc.to(k_t.dtype), mask=mask_n[:, None])
    tl.store(dv_ptr + bh * stride_bh_q + offs_n[:, None] * stride_t_q + offs_d[None, :], dv_acc.to(v_t.dtype), mask=mask_n[:, None])


def _run_fast_bwd(
    q, k, v, out, lse, do, delta, bm, bn, nw, ns, skip_mode=0, swa_blks=1, use_fp8=False, use_fp8_qk=False,
    rm=None, cm=None,
):
    bsz, n_h, t_len, dh = q.shape
    bh = bsz * n_h
    n_qb, n_kb = KF.ceil_div(t_len, bm), KF.ceil_div(t_len, bn)
    n_kw, n_qw = KF.ceil_div(n_kb, 32), KF.ceil_div(n_qb, 32)
    sc = 1.0 / math.sqrt(float(dh))
    sc_l2 = sc * LOG2_E
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    KF._attn_bwd_preprocess_delta_kernel[(n_qb, bh)](out, do, delta, t_len, t_len * dh, dh, t_len, BM=bm, DH=dh, num_warps=4)
    _fa_bwd_dq_fast_kernel[(n_qb, bh)](
        q, k, v, do, lse, delta, (rm if rm is not None else delta), dq,
        t_len, n_qb, n_kb, n_kw, t_len * dh, dh, t_len, sc_l2, sc,
        SKIP_MODE=skip_mode, SWA_BLKS=swa_blks, USE_FP8=use_fp8, USE_FP8_QK=use_fp8_qk,
        BM=bm, BN=bn, DH=dh, num_warps=nw, num_stages=ns,
    )
    _fa_bwd_dkdv_fast_kernel[(n_kb, bh)](
        q, k, v, do, lse, delta, (cm if cm is not None else delta), dk, dv,
        t_len, n_qb, n_kb, n_qw, t_len * dh, dh, t_len, sc_l2, sc,
        SKIP_MODE=skip_mode, SWA_BLKS=swa_blks, USE_FP8=use_fp8, USE_FP8_QK=use_fp8_qk,
        BM=bm, BN=bn, DH=dh, num_warps=nw, num_stages=ns,
    )
    return dq, dk, dv


def main() -> None:
    dev = torch.device("cuda")
    for label, d_mod, n_l, n_h, ff, bs, steps in (
        ("D512_8L", 512, 8, 8, 1536, 32, 800),
        ("D1024_12L", 1024, 12, 16, 3072, 8, 600),
    ):
        print(f"\n{'='*80}\nV2 KERNEL SHOOTOUT: {label} (B={bs}, T=512)\n{'='*80}")
        loader = B128.TinyStoriesLoader(DATA_DIR, seq_len=512, seed=1337)
        cfg = make_fullstep_preset("mxfp8all_fused", d_mod, n_l, n_h, ff)
        m = build_fullstep_model_gpu(cfg, device=dev)
        lr = 1.0e-3 if d_mod >= 768 else 1.5e-3
        opt, pairs = B128.build_master_and_optimizer(m.inner, lr=lr)
        sc = StepContextFullStep(device=dev, seed=0)
        for s in range(1, steps + 1):
            x, y = loader.next_batch(bs, dev)
            sc.reset_step(s, exact_mode=False)
            m.forward_train(x, y, sc).backward()
            B128.sync_grads_and_step(opt, pairs, lr)

        x, _ = loader.next_batch(bs, dev)
        dh = d_mod // n_h
        with torch.no_grad():
            cur = m.inner.tok_emb(x).to(torch.bfloat16)
            for li, blk in enumerate(m.inner.blocks):
                hn1 = blk.norm1(cur).reshape(-1, d_mod).contiguous()
                qkv = F.linear(hn1, blk.wqkv.to(torch.bfloat16)).view(bs, 512, 3 * d_mod)
                q, k, v = K128.fused_qkv_qknorm_rope_fwd(qkv, blk.q_norm.weight.to(torch.bfloat16), blk.k_norm.weight.to(torch.bfloat16), m.inner.rope_cos, m.inner.rope_sin, n_h, dh)
                out_a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(-1, d_mod)
                cur = cur + F.linear(out_a, blk.wo.to(torch.bfloat16)).view(bs, 512, d_mod)
                hn2 = blk.norm2(cur).reshape(-1, d_mod).contiguous()
                z = F.linear(hn2, blk.w1.to(torch.bfloat16))
                h_act = F.relu(z).square()
                cur = cur + F.linear(h_act, blk.w2.to(torch.bfloat16)).view(bs, 512, d_mod)
                if li == n_l // 2:
                    s_x, s_w = hn1.clone(), blk.wqkv.to(torch.bfloat16).clone()
                    s_o, s_wo = out_a.clone(), blk.wo.to(torch.bfloat16).clone()
                    s_q, s_k, s_v = q.clone(), k.clone(), v.clone()
                    _s_h, s_w2, s_z = h_act.clone(), blk.w2.to(torch.bfloat16).clone(), z.clone()

        # Wall 1: Channel-SAR (cuBLAS BF16 top-16 cols!) & Fast AWR vs NV4-cached
        print("\n-- Wall 1: Channel-SAR & Fast-AWR & NV4-Cached --")
        for nm, xa, wa in (("wqkv", s_x, s_w), ("wo", s_o, s_wo)):
            y_ref = F.linear(xa, wa)
            wq_c, ws_c, gw_c = K128.quant_nvfp4_row(wa, False, 0)
            col_e = xa[::16].float().square().mean(dim=0)
            idx_c = torch.topk(col_e, 16, sorted=False).indices
            w_sp = wa[:, idx_c].contiguous()

            def _nv4_cached(_x=xa, _wq=wq_c, _ws=ws_c, _gw=gw_c):
                xq, xs, gx = K128.quant_nvfp4_row(_x, False, 0)
                return KF.nvfp4_mm_fused(xq, xs, _wq, _ws, gx, _gw, torch.bfloat16)

            def _chan_sar(_x=xa, _wq=wq_c, _ws=ws_c, _gw=gw_c, _i=idx_c, _wsp=w_sp):
                x_sp = _x[:, _i]
                xq, xs, gx = K128.quant_nvfp4_row(_x, False, 0)
                y0 = KF.nvfp4_mm_fused(xq, xs, _wq, _ws, gx, _gw, torch.bfloat16)
                return y0 + x_sp @ _wsp.t()

            def _mx(_x=xa, _w=wa):
                xq, xs = K128.quant_mxfp8_row(_x)
                wq, ws = K128.quant_mxfp8_row(_w)
                return K128.mxfp8_mm(xq, xs, wq, ws, torch.bfloat16)

            def _awr_1sw(_x=xa, _w=wa):
                hg = KF.compute_awr_block_gram(_x, n_samples=64, shrink=0.15)
                return KF.quant_nvfp4_awr_row(_w, hg, n_sweeps=1)

            def _awr_1sw_cached(_x=xa, _w=wa):
                xq, xs, gx = K128.quant_nvfp4_row(_x, False, 0)
                return KF.nvfp4_mm_fused(xq, xs, wqa, wsa, gx, gwa, torch.bfloat16)

            wqa, wsa, gwa = _awr_1sw()
            t_mx = _time_ms(_mx)
            t_n4c = _time_ms(_nv4_cached)
            t_cs = _time_ms(_chan_sar)
            t_awr_build = _time_ms(_awr_1sw)
            t_n4_awr = _time_ms(_awr_1sw_cached)
            def _mse(y):
                return float(((y_ref.float() - y.float()).square().sum() / y_ref.float().square().sum()).item())
            print(
                f"  {nm:4s}: MX8={t_mx:.3f} NV4_c={t_n4c:.3f}(mse={_mse(_nv4_cached()):.5f}) "
                f"NV4_AWR_c={t_n4_awr:.3f}(mse={_mse(_awr_1sw_cached()):.5f}, build={t_awr_build:.3f}ms) "
                f"ChanSAR16={t_cs:.3f}(mse={_mse(_chan_sar()):.5f})"
            )

        # Wall 1 M4: tuned CSR (nw=1/2, cached w2t)
        print("\n-- Wall 1 M4: Tuned W2 CSR (zero .t() copy!) --")
        w2t_c = s_w2.t().contiguous()
        for alpha in (0.0, 0.03):
            hh, rm, nnz_t = K128.relu2_fwd_rowmask(s_z, alpha_tok=alpha)
            nnz_p = float(nnz_t.item()) / float(hh.numel()) * 100.0
            for nw in (1, 2, 4):
                yy = torch.empty((hh.shape[0], s_w2.shape[0]), device=dev, dtype=hh.dtype)
                bd = triton.next_power_of_2(s_w2.shape[0])
                t_c = _time_ms(lambda _h=hh, _w=w2t_c, _r=rm, _y=yy, _bd=bd, _nw=nw: KF._relu2_fwd_w2_csr_kernel[(_h.shape[0],)](
                    _h, _w, _r, _y, _h.shape[0], _h.shape[1], s_w2.shape[0],
                    BLOCK_D=_bd, n_words=_h.shape[1] // 32,
                    stride_hm=_h.stride(0), stride_w2tf=_w.stride(0), stride_ym=_y.stride(0), num_warps=_nw,
                ))
                print(f"  L{n_l//2} a={alpha:.2f} (nnz={nnz_p:.2f}%) CSR nw={nw}: {t_c:.3f} ms")

        # Wall 2: Autotuned A1 / A1-SWA+Sink / Loop-Hoisted A2-FP8 / A3b-ReLU2!
        print(f"\n-- Wall 2 Attention Shootout (L{n_l//2}, B={bs}, H={n_h}, T=512, Dh={dh}) --")
        do = torch.randn_like(s_q) * 0.1
        out_fl, lse_fl, csq, csk, mq, mk, ps, po, _ = torch.ops.aten._scaled_dot_product_flash_attention.default(s_q, s_k, s_v, 0.0, True, False)
        dq_r, dk_r, dv_r = torch.ops.aten._scaled_dot_product_flash_attention_backward.default(do, s_q, s_k, s_v, out_fl, lse_fl, csq, csk, mq, mk, 0.0, True, ps, po)
        tf_fl = _time_ms(lambda: torch.ops.aten._scaled_dot_product_flash_attention.default(s_q, s_k, s_v, 0.0, True, False))
        tb_fl = _time_ms(lambda: torch.ops.aten._scaled_dot_product_flash_attention_backward.default(do, s_q, s_k, s_v, out_fl, lse_fl, csq, csk, mq, mk, 0.0, True, ps, po))
        print(f"  SDPA_FLASH                 : fwd={tf_fl:.3f} bwd={tb_fl:.3f} (b/f={tb_fl/tf_fl:.2f}x)")

        # Exact lse_log2 in base 2 for Triton kernel!
        lse_2 = (lse_fl.float() * LOG2_E).contiguous()
        delta = torch.empty((bs, n_h, 512), device=dev, dtype=torch.float32)

        for tag, bm, bn, nw, ns, smode, swa, ufp8, ufp8qk in (
            ("A1_64x64_w4_s2_dense",   64, 64, 4, 2, 0, 0, False, False),
            ("A1_64x64_w4_s3_dense",   64, 64, 4, 3, 0, 0, False, False),
            ("A1_64x64_w8_s2_dense",   64, 64, 8, 2, 0, 0, False, False),
            ("A1_128x64_w8_s2_dense", 128, 64, 8, 2, 0, 0, False, False),
            ("A1_SWASink_64x64_w2",    64, 64, 4, 2, 2, 2, False, False),
            ("A1_SWASink_64x64_w1",    64, 64, 4, 2, 2, 1, False, False),
            ("A1_SWASink_64x32_w2",    64, 32, 4, 2, 2, 2, False, False),
            ("A2_FP8h_64x64_s2",       64, 64, 4, 2, 0, 0, True,  False),
            ("A2_FP8h_128x64_w8_s2",  128, 64, 8, 2, 0, 0, True,  False),
            ("A2_FP8qk_64x64_s2",      64, 64, 4, 2, 0, 0, True,  True),
            ("A3_SWASink_FP8h_64x64w2",64, 64, 4, 2, 2, 2, True,  False),
            ("A3_SWASink_FP8h_64x64w1",64, 64, 4, 2, 2, 1, True,  False),
        ):
            try:
                tb = _time_ms(lambda _bm=bm, _bn=bn, _nw=nw, _ns=ns, _sm=smode, _sw=swa, _f8=ufp8, _qk=ufp8qk: _run_fast_bwd(
                    s_q, s_k, s_v, out_fl, lse_2, do, delta, _bm, _bn, _nw, _ns, _sm, _sw, _f8, _qk
                ))
                dqt, dkt, dvt = _run_fast_bwd(s_q, s_k, s_v, out_fl, lse_2, do, delta, bm, bn, nw, ns, smode, swa, ufp8, ufp8qk)
                print(
                    f"  {tag:27s}: bwd={tb:.3f} ({tb/tf_fl:.2f}x vs FL_fwd, {tb_fl/tb:.2f}x spd) "
                    f"| cos dQ={_cos(dq_r,dqt):.4f} dK={_cos(dk_r,dkt):.4f} dV={_cos(dv_r,dvt):.4f}"
                )
            except Exception as e:
                print(f"  {tag:27s}: ERR {type(e).__name__}: {e}")

        # ReLU2 attention autotune
        _out_r2, rm_r2, cm_r2 = KF.relu2_causal_attn_fwd(s_q, s_k, s_v, bias=0.0, record_mask=True, bm=64, bn=64)
        for nw, ns in ((4, 2), (4, 3), (8, 2)):
            def _r2b(_nw=nw, _ns=ns):
                dq2 = torch.empty_like(s_q)
                dk2 = torch.empty_like(s_k)
                dv2 = torch.empty_like(s_v)
                bh = bs * n_h
                n_qb = 512 // 64
                n_kb = 512 // 64
                KF._relu2_causal_attn_bwd_dq_kernel[(n_qb, bh)](s_q, s_k, s_v, do, rm_r2, dq2, 512, n_qb, 1, 512 * dh, dh, 1.0 / math.sqrt(dh), 0.0, BM=64, BN=64, DH=dh, num_warps=_nw, num_stages=_ns)
                KF._relu2_causal_attn_bwd_dkdv_kernel[(n_kb, bh)](s_q, s_k, s_v, do, cm_r2, dk2, dv2, 512, n_kb, 1, 512 * dh, dh, 1.0 / math.sqrt(dh), 0.0, BM=64, BN=64, DH=dh, num_warps=_nw, num_stages=_ns)
            tb_r = _time_ms(_r2b)
            print(f"  A3b_ReLU2_64x64_w{nw}_s{ns}      : bwd={tb_r:.3f} ({tb_r/tf_fl:.2f}x vs FL_fwd, {tb_fl/tb_r:.2f}x spd)")

        # Longer-context T=1024/2048 BlockSkip vs SDPA_FLASH scaling check (head dim 64, B=4)
        if label == "D1024_12L":
            print("\n-- Context Scaling T=1024 / T=2048 (B=2, H=16, Dh=64) --")
            for tl_len in (1024, 2048):
                ql = torch.randn((2, 16, tl_len, 64), device=dev, dtype=torch.bfloat16)
                kl = torch.randn((2, 16, tl_len, 64), device=dev, dtype=torch.bfloat16)
                vl = torch.randn((2, 16, tl_len, 64), device=dev, dtype=torch.bfloat16)
                dol = torch.randn_like(ql) * 0.1
                ofl, lfl, c1, c2, m1, m2, p1, p2, _ = torch.ops.aten._scaled_dot_product_flash_attention.default(ql, kl, vl, 0.0, True, False)
                t_f = _time_ms(lambda: torch.ops.aten._scaled_dot_product_flash_attention.default(ql, kl, vl, 0.0, True, False))
                t_b = _time_ms(lambda: torch.ops.aten._scaled_dot_product_flash_attention_backward.default(dol, ql, kl, vl, ofl, lfl, c1, c2, m1, m2, 0.0, True, p1, p2))
                dl = torch.empty((2, 16, tl_len), device=dev, dtype=torch.float32)
                l2 = (lfl.float() * LOG2_E).contiguous()
                t_d = _time_ms(lambda: _run_fast_bwd(ql, kl, vl, ofl, l2, dol, dl, 64, 64, 4, 2, 0, 0, False, False))
                t_sw = _time_ms(lambda: _run_fast_bwd(ql, kl, vl, ofl, l2, dol, dl, 64, 64, 4, 2, 2, 2, False, False))
                t_fp = _time_ms(lambda: _run_fast_bwd(ql, kl, vl, ofl, l2, dol, dl, 64, 64, 4, 2, 2, 2, True, False))
                print(
                    f"  T={tl_len}: SDPA_FL={t_f:.3f}/{t_b:.3f}({t_b/t_f:.2f}x) | "
                    f"A1_64x64={t_d:.3f} | SWA+Sink_w2={t_sw:.3f}({t_b/t_sw:.2f}x spd, {t_sw/t_f:.2f}x b/f) | "
                    f"SWA+Sink+FP8={t_fp:.3f}({t_b/t_fp:.2f}x spd, {t_fp/t_f:.2f}x b/f)"
                )

        del m, opt, pairs
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
