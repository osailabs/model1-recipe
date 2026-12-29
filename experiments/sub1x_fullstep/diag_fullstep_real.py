"""Real-checkpoint diagnostics & per-kernel sm_120a microbenchmarks for EXP-0130.

Measures on real trained TinyStories checkpoints (D512_8L, D768_12L, D1024_12L):
  1. Real per-layer activation excess kurtosis, outlier % (>2.8/3.2 sigma), & M1/M2/M3 MSE vs BF16.
  2. Real per-layer causal attention P_ij sparsity (P < 1e-3, 1e-2) & BlockSkip tile skip rates
     across BMxBN in {64x64, 64x32, 32x32} and tau in {1e-4, 5e-4, 1e-3, 5e-3, 1e-2}.
  3. Exact standalone sm_120a kernel wallclock (CUDA Events) for:
     - Linear fwd: BF16 / MXFP8 / NVFP4-naive / M1-SAR / M2-SAR+AWR / M3-RHT16
     - MLP W2 fwd: BF16 / MXFP8 / M4-CSR / M4-CSC / M4-NVFP4-CSR
     - Attention fwd + bwd: SDPA_FLASH / A1-BlockSkip / A2-FP8 / A3-BlockSkip+FP8 / A3b-ReLU2-Attn
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
SUB1X_BACKPROP_DIR = SCRIPT_DIR.parent / "sub1x_backprop"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SUB1X_BACKPROP_DIR))

import bench as B128  # noqa: E402
import kernels as K128  # noqa: E402
import kernels_fullstep as KF  # noqa: E402
from methods_fullstep import StepContextFullStep, build_fullstep_model_gpu, make_fullstep_preset  # noqa: E402

DATA_DIR = Path("/home/cameron/quartz_data/tinystories_50m_v1")


def _time_ms(fn: Any, warmup: int = 5, iters: int = 20) -> float:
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


def _excess_kurt(t: torch.Tensor) -> float:
    f = t.float().reshape(-1)
    c = f - f.mean()
    v = c.square().mean().clamp(min=1e-30)
    return float((c.pow(4).mean() / (v * v)).item())


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _rel_mse(ref: torch.Tensor, approx: torch.Tensor) -> float:
    rf = ref.float()
    af = approx.float()
    return float(((rf - af).square().sum() / rf.square().sum().clamp(min=1e-30)).item())


def inspect_scale(label: str, d_mod: int, n_l: int, n_h: int, ff: int, bs: int, train_steps: int) -> dict[str, Any]:
    print(f"\n{'='*80}\nREAL CHECKPOINT DIAGNOSTIC: {label} (D={d_mod}, L={n_l}, H={n_h}, FF={ff}, B={bs}, steps={train_steps})\n{'='*80}")
    dev = torch.device("cuda")
    loader = B128.TinyStoriesLoader(DATA_DIR, seq_len=512, seed=1337)
    cfg = make_fullstep_preset("mxfp8all_fused", d_mod, n_l, n_h, ff)
    model = build_fullstep_model_gpu(cfg, device=dev)
    lr = 1.0e-3 if d_mod >= 768 else 1.5e-3
    opt, pairs = B128.build_master_and_optimizer(model.inner, lr=lr)
    sc = StepContextFullStep(device=dev, seed=0)
    for s in range(1, train_steps + 1):
        x, y = loader.next_batch(bs, dev)
        sc.reset_step(s, exact_mode=False)
        model.forward_train(x, y, sc).backward()
        B128.sync_grads_and_step(opt, pairs, lr)

    x, _y = loader.next_batch(bs, dev)
    dh = d_mod // n_h
    res: dict[str, Any] = {"scale": label, "d_model": d_mod, "n_layers": n_l, "batch_size": bs}

    # 1. Capture real activations, weights, Q, K, V, and MLP h per layer
    act_rows = []
    attn_rows = []
    sample_lin: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    sample_w2: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    sample_qkv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    with torch.no_grad():
        cur = model.inner.tok_emb(x).to(torch.bfloat16)
        cos, sin = model.inner.rope_cos, model.inner.rope_sin
        for li, blk in enumerate(model.inner.blocks):
            hn1 = blk.norm1(cur).reshape(-1, d_mod).contiguous()
            wqkv = blk.wqkv.to(torch.bfloat16)
            wo = blk.wo.to(torch.bfloat16)
            qkv = F.linear(hn1, wqkv).view(bs, 512, 3 * d_mod)
            q, k, v = K128.fused_qkv_qknorm_rope_fwd(qkv, blk.q_norm.weight.to(torch.bfloat16), blk.k_norm.weight.to(torch.bfloat16), cos, sin, n_h, dh)
            out_a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            out_2d = out_a.transpose(1, 2).contiguous().view(-1, d_mod)
            cur = cur + F.linear(out_2d, wo).view(bs, 512, d_mod)

            hn2 = blk.norm2(cur).reshape(-1, d_mod).contiguous()
            w1 = blk.w1.to(torch.bfloat16)
            w2 = blk.w2.to(torch.bfloat16)
            z = F.linear(hn2, w1)
            h_act = F.relu(z).square()
            cur = cur + F.linear(h_act, w2).view(bs, 512, d_mod)

            # Activation kurtosis & outlier rates
            k_n1, k_n2 = _excess_kurt(hn1), _excess_kurt(hn2)
            k_o = _excess_kurt(out_2d)
            h_nnz0 = float((h_act > 0).float().mean().item())
            rm = h_act.amax(dim=1, keepdim=True)
            h_nnz03 = float((h_act > rm * 0.03).float().mean().item())
            h_nnz05 = float((h_act > rm * 0.05).float().mean().item())
            act_rows.append({
                "layer": li, "kurt_n1": k_n1, "kurt_out": k_o, "kurt_n2": k_n2,
                "h_nnz0": h_nnz0, "h_nnz03": h_nnz03, "h_nnz05": h_nnz05,
            })

            # Real attention sparsity on first 4 seqs (avoid O(T^2) mem blowup)
            b_sp = min(4, bs)
            qs, ks = q[:b_sp].float(), k[:b_sp].float()
            sc_m = torch.matmul(qs, ks.transpose(-1, -2)) / math.sqrt(float(dh))
            cm = torch.triu(torch.ones((512, 512), device=dev, dtype=torch.bool), diagonal=1)
            sc_m.masked_fill_(cm, -1e9)
            p = torch.softmax(sc_m, dim=-1)
            tri_l = ~cm
            p_lt_1e3 = float((p[:, :, tri_l] < 1e-3).float().mean().item())
            p_lt_1e2 = float((p[:, :, tri_l] < 1e-2).float().mean().item())
            # Exact BlockSkip tile skip rates for 64x64, 64x32, 32x32
            sk_rates = {}
            for bm, bn in ((64, 64), (64, 32), (32, 32)):
                n_qb, n_kb = 512 // bm, 512 // bn
                p_blk = p.view(b_sp, n_h, n_qb, bm, n_kb, bn).amax(dim=(3, 5))
                causal_t = torch.arange(n_kb, device=dev)[None, :] * bn < (torch.arange(n_qb, device=dev)[:, None] + 1) * bm
                for tau in (1e-4, 5e-4, 1e-3, 5e-3, 1e-2):
                    act = (p_blk > tau) & causal_t[None, None]
                    # force diagonal active
                    diag = (torch.arange(n_kb, device=dev)[None, :] + 1) * bn > torch.arange(n_qb, device=dev)[:, None] * bm
                    diag = diag & causal_t
                    act = act | diag[None, None]
                    sk = 1.0 - float(act.float().sum().item()) / float(b_sp * n_h * causal_t.sum().item())
                    sk_rates[f"{bm}x{bn}_t{tau:.0e}"] = sk
            attn_rows.append({"layer": li, "p_lt_1e3": p_lt_1e3, "p_lt_1e2": p_lt_1e2, "skips": sk_rates})

            if li == n_l // 2:
                sample_lin["wqkv"] = (hn1.clone(), wqkv.clone())
                sample_lin["w1"] = (hn2.clone(), w1.clone())
                sample_lin["wo"] = (out_2d.clone(), wo.clone())
                sample_w2 = (h_act.clone(), w2.clone(), z.clone())
                sample_qkv = (q.clone(), k.clone(), v.clone())

    print("\n-- Per-layer real activation kurtosis & ReLU^2 sparsity --")
    for r in act_rows:
        print(
            f"  L{r['layer']:2d}: kurt(n1={r['kurt_n1']:5.1f}, out={r['kurt_out']:6.1f}, n2={r['kurt_n2']:5.1f}) "
            f"| h_nnz(a=0:{r['h_nnz0']*100:5.2f}%, a=0.03:{r['h_nnz03']*100:4.2f}%, a=0.05:{r['h_nnz05']*100:4.2f}%)"
        )

    print("\n-- Per-layer real causal attention sparsity & BlockSkip tile skip rates (T=512) --")
    for r in attn_rows:
        s = r["skips"]
        print(
            f"  L{r['layer']:2d}: P<1e-3={r['p_lt_1e3']*100:5.1f}% P<1e-2={r['p_lt_1e2']*100:5.1f}% | "
            f"64x64(1e-3:{s['64x64_t1e-03']*100:4.1f}% 5e-3:{s['64x64_t5e-03']*100:4.1f}% 1e-2:{s['64x64_t1e-02']*100:4.1f}%) | "
            f"64x32(1e-3:{s['64x32_t1e-03']*100:4.1f}% 5e-3:{s['64x32_t5e-03']*100:4.1f}% 1e-2:{s['64x32_t1e-02']*100:4.1f}%) | "
            f"32x32(1e-3:{s['32x32_t1e-03']*100:4.1f}% 1e-2:{s['32x32_t1e-02']*100:4.1f}%)"
        )
    avg_sk = {
        k_s: sum(r["skips"][k_s] for r in attn_rows) / n_l
        for k_s in attn_rows[0]["skips"]
    }
    print(
        f"  AVG: 64x64@1e-3={avg_sk['64x64_t1e-03']*100:4.1f}% @1e-2={avg_sk['64x64_t1e-02']*100:4.1f}% | "
        f"64x32@1e-3={avg_sk['64x32_t1e-03']*100:4.1f}% @5e-3={avg_sk['64x32_t5e-03']*100:4.1f}% @1e-2={avg_sk['64x32_t1e-02']*100:4.1f}% | "
        f"32x32@1e-3={avg_sk['32x32_t1e-03']*100:4.1f}% @1e-2={avg_sk['32x32_t1e-02']*100:4.1f}%"
    )
    res["act_rows"] = act_rows
    res["attn_rows"] = attn_rows
    res["attn_avg_skips"] = avg_sk

    # 2. Microbenchmark Linear Forward (L_mid w1, wqkv, wo)
    print(f"\n-- Linear Forward Microbench (L{n_l//2}) --")
    lin_bench = []
    for lname, (xa, wa) in sample_lin.items():
        y_ref = F.linear(xa, wa)
        t_bf16 = _time_ms(lambda _x=xa, _w=wa: F.linear(_x, _w))

        def _mx(_x=xa, _w=wa):
            xq, xs = K128.quant_mxfp8_row(_x)
            wq, ws = K128.quant_mxfp8_row(_w)
            return K128.mxfp8_mm(xq, xs, wq, ws, torch.bfloat16)

        def _nv4(_x=xa, _w=wa):
            xq, xs, gx = K128.quant_nvfp4_row(_x, False, 0)
            wq, ws, gw = K128.quant_nvfp4_row(_w, False, 0)
            return KF.nvfp4_mm_fused(xq, xs, wq, ws, gx, gw, torch.bfloat16)

        def _sar(_x=xa, _w=wa):
            xq, xs, gx, sr, sc_, sv, scnt, msp = KF.quant_nvfp4_sar_row(_x, k_sigma=3.2, max_sp_frac=0.04, mean_center=True)
            wq, ws, gw = K128.quant_nvfp4_row(_w, False, 0)
            yy = KF.nvfp4_mm_fused(xq, xs, wq, ws, gx, gw, torch.bfloat16)
            return KF.apply_sar_sparse_residual(yy, _w, sr, sc_, sv, scnt, msp)

        def _awr(_x=xa, _w=wa):
            xq, xs, gx, sr, sc_, sv, scnt, msp = KF.quant_nvfp4_sar_row(_x, k_sigma=3.2, max_sp_frac=0.04, mean_center=True)
            hg = KF.compute_awr_block_gram(_x, n_samples=256, shrink=0.15, ridge=1e-6)
            wq, ws, gw = KF.quant_nvfp4_awr_row(_w, hg, n_sweeps=2)
            yy = KF.nvfp4_mm_fused(xq, xs, wq, ws, gx, gw, torch.bfloat16)
            return KF.apply_sar_sparse_residual(yy, _w, sr, sc_, sv, scnt, msp)

        def _rht(_x=xa, _w=wa):
            xq, xs, gx = KF.quant_nvfp4_rht16_row(_x, seed=2026)
            wq, ws, gw = KF.quant_nvfp4_rht16_row(_w, seed=2026)
            return KF.nvfp4_mm_fused(xq, xs, wq, ws, gx, gw, torch.bfloat16)

        # Raw NVFP4 GEMM only (cached w_q upper bound!)
        wq_c, ws_c, gw_c = K128.quant_nvfp4_row(wa, False, 0)
        xq_c, xs_c, gx_c = K128.quant_nvfp4_row(xa, False, 0)
        t_nv4_mm_only = _time_ms(lambda _xq=xq_c, _xs=xs_c, _wq=wq_c, _ws=ws_c, _gx=gx_c, _gw=gw_c: KF.nvfp4_mm_fused(_xq, _xs, _wq, _ws, _gx, _gw, torch.bfloat16))

        t_mx = _time_ms(_mx)
        t_nv4 = _time_ms(_nv4)
        t_sar = _time_ms(_sar)
        t_awr = _time_ms(_awr)
        t_rht = _time_ms(_rht)
        print(
            f"  {lname:5s} {list(xa.shape)}x{wa.shape[0]}: "
            f"BF16={t_bf16:.3f} MX8={t_mx:.3f} NV4mm={t_nv4_mm_only:.3f} "
            f"NV4={t_nv4:.3f}(mse={_rel_mse(y_ref,_nv4()):.4f}) "
            f"SAR={t_sar:.3f}(mse={_rel_mse(y_ref,_sar()):.4f}) "
            f"AWR={t_awr:.3f}(mse={_rel_mse(y_ref,_awr()):.4f}) "
            f"RHT16={t_rht:.3f}(mse={_rel_mse(y_ref,_rht()):.4f})"
        )
        lin_bench.append({
            "name": lname, "bf16_ms": t_bf16, "mx8_ms": t_mx, "nv4_mm_only_ms": t_nv4_mm_only,
            "nv4_ms": t_nv4, "sar_ms": t_sar, "awr_ms": t_awr, "rht_ms": t_rht,
            "nv4_mse": _rel_mse(y_ref, _nv4()), "sar_mse": _rel_mse(y_ref, _sar()),
            "awr_mse": _rel_mse(y_ref, _awr()), "rht_mse": _rel_mse(y_ref, _rht()),
        })
    res["lin_bench"] = lin_bench

    # 3. Microbenchmark M4 Forward W2 Zero-Skipping
    assert sample_w2 is not None
    h_act, w2, z = sample_w2
    print(f"\n-- M4 Forward W2 Zero-Skipping Microbench (L{n_l//2}) --")
    y_w2_ref = F.linear(h_act, w2)
    h0, rm0, _ = K128.relu2_fwd_rowmask(z, alpha_tok=0.0)
    cm0 = K128.transpose_bitmask_row_to_col(rm0)
    h3, rm3, _ = K128.relu2_fwd_rowmask(z, alpha_tok=0.03)
    cm3 = K128.transpose_bitmask_row_to_col(rm3)
    # Build flat NVFP4 W2^T for CSR test
    w2t = w2.t().contiguous()
    gw2 = KF.fast_nvfp4_gscale(w2t, headroom=1.0)
    w2t_q, _w2t_s, gw2 = K128.quant_nvfp4_row(w2t, False, 0, gscale=gw2)
    # Flat unswizzled E4M3FN scale per 16 elements
    n_db = d_mod // 16
    wb = (w2t.float() / gw2).view(ff, n_db, 16)
    s_flat = (wb.abs().amax(dim=2) / 6.0).clamp(min=1e-12, max=448.0).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()

    def _w2_mx():
        hq, hs = K128.quant_mxfp8_row(h_act)
        wq, ws = K128.quant_mxfp8_row(w2)
        return K128.mxfp8_mm(hq, hs, wq, ws, torch.bfloat16)

    def _w2_nv4():
        hq, hs, gh = K128.quant_nvfp4_row(h_act, False, 0)
        wq, ws, gw = K128.quant_nvfp4_row(w2, False, 0)
        return KF.nvfp4_mm_fused(hq, hs, wq, ws, gh, gw, torch.bfloat16)

    t_w2_bf = _time_ms(lambda: F.linear(h_act, w2))
    t_w2_mx = _time_ms(_w2_mx)
    t_w2_nv4 = _time_ms(_w2_nv4)
    t_csr0 = _time_ms(lambda: KF.relu2_fwd_w2_csr(h0, w2, rm0))
    t_csc0 = _time_ms(lambda: KF.relu2_fwd_w2_csc(h0, w2, cm0, block_w=8))
    t_nv4csr0 = _time_ms(lambda: KF.relu2_fwd_w2_csr_nvfp4(h0, w2t_q.view(torch.uint8), s_flat, gw2, rm0, d_mod))
    t_csr3 = _time_ms(lambda: KF.relu2_fwd_w2_csr(h3, w2, rm3))
    t_csc3 = _time_ms(lambda: KF.relu2_fwd_w2_csc(h3, w2, cm3, block_w=8))
    t_nv4csr3 = _time_ms(lambda: KF.relu2_fwd_w2_csr_nvfp4(h3, w2t_q.view(torch.uint8), s_flat, gw2, rm3, d_mod))
    print(
        f"  BF16={t_w2_bf:.3f} MX8={t_w2_mx:.3f} NV4={t_w2_nv4:.3f} | "
        f"a=0.00: CSR={t_csr0:.3f} CSC8={t_csc0:.3f} NV4CSR={t_nv4csr0:.3f}(cos={_cos(y_w2_ref, KF.relu2_fwd_w2_csr_nvfp4(h0, w2t_q.view(torch.uint8), s_flat, gw2, rm0, d_mod)):.4f}) | "
        f"a=0.03: CSR={t_csr3:.3f} CSC8={t_csc3:.3f} NV4CSR={t_nv4csr3:.3f}"
    )
    res["w2_bench"] = {
        "bf16_ms": t_w2_bf, "mx8_ms": t_w2_mx, "nv4_ms": t_w2_nv4,
        "csr0_ms": t_csr0, "csc0_ms": t_csc0, "nv4csr0_ms": t_nv4csr0,
        "csr3_ms": t_csr3, "csc3_ms": t_csc3, "nv4csr3_ms": t_nv4csr3,
    }

    # 4. Microbenchmark Wall 2 Attention Fwd + Bwd (1 layer!)
    assert sample_qkv is not None
    q, k, v = sample_qkv
    do = torch.randn_like(q) * 0.1
    print(f"\n-- Wall 2 Attention Fwd + Bwd Microbench (1 layer, B={bs}, H={n_h}, T=512, Dh={dh}) --")
    out_fl, lse_fl, csq, csk, mq, mk, ps, po, _ = torch.ops.aten._scaled_dot_product_flash_attention.default(q, k, v, 0.0, True, False)
    dq_r, dk_r, dv_r = torch.ops.aten._scaled_dot_product_flash_attention_backward.default(do, q, k, v, out_fl, lse_fl, csq, csk, mq, mk, 0.0, True, ps, po)
    tf_fl = _time_ms(lambda: torch.ops.aten._scaled_dot_product_flash_attention.default(q, k, v, 0.0, True, False))
    tb_fl = _time_ms(lambda: torch.ops.aten._scaled_dot_product_flash_attention_backward.default(do, q, k, v, out_fl, lse_fl, csq, csk, mq, mk, 0.0, True, ps, po))
    print(f"  SDPA_FLASH   : fwd={tf_fl:.3f} bwd={tb_fl:.3f} (b/f={tb_fl/tf_fl:.2f}x)")

    attn_bench = [{"mode": "SDPA_FLASH", "fwd_ms": tf_fl, "bwd_ms": tb_fl, "bwd_over_fwd": tb_fl / tf_fl}]
    for bm, bn, tau in ((64, 64, 1e-3), (64, 32, 1e-3), (64, 32, 5e-3), (64, 32, 1e-2)):
        tf_bs = _time_ms(lambda _bm=bm, _bn=bn, _t=tau: KF.blockskip_fa_fwd(q, k, v, tau=_t, record_mask=True, bm=_bm, bn=_bn))
        out_bs, lse_bs, rm_bs, cm_bs = KF.blockskip_fa_fwd(q, k, v, tau=tau, record_mask=True, bm=bm, bn=bn)
        for use_bs, use_fp8, tag in (
            (True, False, f"A1_{bm}x{bn}_t{tau:.0e}"),
            (False, True, f"A2_fp8_{bm}x{bn}") if tau == 1e-3 else (False, False, ""),
            (True, True, f"A3_{bm}x{bn}_t{tau:.0e}"),
        ):
            if not tag:
                continue
            tb = _time_ms(lambda _ub=use_bs, _uf=use_fp8, _bm=bm, _bn=bn, _rm=rm_bs, _cm=cm_bs, _o=out_bs, _l=lse_bs: KF.sub1x_fa_bwd(q, k, v, _o, _l, do, _rm, _cm, use_block_skip=_ub, use_fp8=_uf, bm=_bm, bn=_bn))
            dq_t, dk_t, dv_t = KF.sub1x_fa_bwd(q, k, v, out_bs, lse_bs, do, rm_bs, cm_bs, use_block_skip=use_bs, use_fp8=use_fp8, bm=bm, bn=bn)
            print(f"  {tag:18s}: fwd={tf_bs:.3f} bwd={tb:.3f} (b/f={tb/tf_fl:.2f}x vs FL) | cos dQ={_cos(dq_r,dq_t):.4f} dK={_cos(dk_r,dk_t):.4f} dV={_cos(dv_r,dv_t):.4f}")
            attn_bench.append({"mode": tag, "fwd_ms": tf_bs, "bwd_ms": tb, "cos_dq": _cos(dq_r, dq_t), "cos_dk": _cos(dk_r, dk_t), "cos_dv": _cos(dv_r, dv_t)})

    # A3b ReLU^2 causal attn
    tf_r2 = _time_ms(lambda: KF.relu2_causal_attn_fwd(q, k, v, bias=0.0, record_mask=True, bm=64, bn=32))
    _out_r2, rm_r2, cm_r2 = KF.relu2_causal_attn_fwd(q, k, v, bias=0.0, record_mask=True, bm=64, bn=32)
    tb_r2 = _time_ms(lambda: KF.relu2_causal_attn_bwd(q, k, v, do, rm_r2, cm_r2, bias=0.0, bm=64, bn=32))
    print(f"  {'A3b_ReLU2_64x32':18s}: fwd={tf_r2:.3f} bwd={tb_r2:.3f} (b/f={tb_r2/tf_r2:.2f}x own, {tb_r2/tf_fl:.2f}x vs FL)")
    attn_bench.append({"mode": "A3b_ReLU2_64x32", "fwd_ms": tf_r2, "bwd_ms": tb_r2, "bwd_over_fwd": tb_r2 / tf_r2})
    res["attn_bench"] = attn_bench

    del model, opt, pairs
    torch.cuda.empty_cache()
    return res


def main() -> None:
    out = []
    for args in (
        ("D512_8L", 512, 8, 8, 1536, 32, 1000),
        ("D768_12L", 768, 12, 12, 2304, 16, 700),
        ("D1024_12L", 1024, 12, 16, 3072, 8, 600),
    ):
        out.append(inspect_scale(*args))
    out_path = SCRIPT_DIR / "results_diag_real.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
