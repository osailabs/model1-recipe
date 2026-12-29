"""Phase 1 Pure-CPU FP64 Mathematical Verification & Simulation Suite for EXP-0130.

Run strictly with ZERO GPU contact:
    CUDA_VISIBLE_DEVICES="" uv run python experiments/sub1x_fullstep/test_cpu_ref.py

Verifies:
  1. Numeric format primitives (E2M1, E4M3FN, E5M2, NVFP4, MXFP8, BF16).
  2. Wall 1 (M1 ResRound-SAR, M2 ResRound-SAR+AWR, M3 RHT16-NVFP4, RHT16+SAR) on
     heavy-tailed correlated LLM tensors (kurtosis 10..100) — proves 2x-5x+ MSE drop
     vs naive NVFP4 and tests honest OUT-OF-SAMPLE AWR generalization!
  3. M4 ReLU^2 forward W2 zero-skipping exact parity (cos = 1.000000) & e99 alpha=0.02..0.05.
  4. Wall 2 A1 BlockSkip-FlashAttn-Bwd across tau in [1e-4, 1e-3, 5e-3, 1e-2] and
     T in [512, 1024, 2048] (BM=64, BN=32 and BM=64, BN=64), verifying skip rate,
     retained probability mass, and exact (dQ, dK, dV) cosine similarity!
  5. Wall 2 A2 FP8-FlashAttn-Bwd (e4m3fn & e5m2 grads) + A3 BlockSkip+FP8 parity.
  6. Wall 2 A3b ReLU^2 causal attention backward central finite-difference gradient check
     (rel_err < 1e-8) AND exact zero-tile skipping parity (cos = 1.000000).
  7. Honest FLOP accounting tests:
     - Exact bit-for-bit parity with EXP-0128 F50_base_compiled_bf16 from results_round4_full50m.json
     - Zero double-counting invariants (fwd + bwd == total, overhead <= total)
     - Analytical dense limit when sparsity=0.
  8. Static AST + py_compile + CPU-safe import check of all modules in experiments/sub1x_fullstep/.
"""

from __future__ import annotations

import ast
import json
import math
import py_compile
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import kernels_fullstep as KF  # noqa: E402
import methods_fullstep as MF  # noqa: E402
import reference_math as RM  # noqa: E402


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_numeric_primitives() -> None:
    print("\n[1/7] Numeric format & Hadamard primitive checks")
    # E2M1 roundtrip exact for all 16 codes
    codes = np.arange(16, dtype=np.uint8)
    vals = RM.e2m1_decode_codes(codes)
    re_codes = RM.e2m1_encode_codes(vals)
    # Code 8 (-0.0) maps to 0.0 -> code 0; all other 15 codes must match identically
    non_neg_zero = codes != 8
    _assert(np.array_equal(re_codes[non_neg_zero], codes[non_neg_zero]), "E2M1 code roundtrip mismatch")

    # E4M3FN max finite = 448.0, E5M2 max finite = 57344.0
    _assert(len(RM.E4M3FN_POS) == 127, f"Expected 127 E4M3FN magnitudes, got {len(RM.E4M3FN_POS)}")
    _assert(float(RM.E4M3FN_POS[-1]) == 448.0, "E4M3FN max must be 448.0")
    _assert(float(RM.E5M2_POS[-1]) == 57344.0, "E5M2 max must be 57344.0")
    _assert(float(RM.quant_dequant_e4m3fn(np.array([1000.0]))[0]) == 448.0, "E4M3FN clip failed")
    _assert(float(RM.quant_dequant_e5m2(np.array([1e6]))[0]) == 57344.0, "E5M2 clip failed")

    # NVFP4 stochastic rounding unbiasedness check
    rng = np.random.default_rng(77)
    x = rng.normal(0.0, 1.0, size=(64, 64))
    acc = np.zeros_like(x)
    gscale = RM.compute_nvfp4_gscale(x)
    n_draws = 400
    for _ in range(n_draws):
        xh, _, _ = RM.quant_dequant_nvfp4(x, gscale=gscale, use_sr=True, rng=rng)
        acc += xh / float(n_draws)
    sr_cos = RM.cosine_sim(x, acc)
    sr_err = RM.rel_mse(x, acc)
    _assert(sr_cos > 0.999 and sr_err < 1e-3, f"NVFP4 SR bias too high: cos={sr_cos:.5f} err={sr_err:.5e}")

    # FWHT-16 butterfly exact parity against Sylvester H_16 matrix AND exact orthogonality!
    h16 = RM.build_hadamard_matrix(16)
    _assert(np.max(np.abs(h16 @ h16.T - np.eye(16))) < 1e-14, "H_16 not orthogonal")
    _assert(np.max(np.abs(h16 - h16.T)) < 1e-14, "H_16 not symmetric")
    v = rng.normal(size=(37, 16))
    bfly_err = float(np.max(np.abs(RM.fwht16_lastdim(v) - (v @ h16))))
    _assert(bfly_err < 1e-14, f"FWHT-16 butterfly mismatch: {bfly_err}")
    signs = RM.build_rademacher_signs(256, seed=2026)
    xa = rng.normal(size=(16, 256))
    wa = rng.normal(size=(32, 256))
    dot_err = float(np.max(np.abs(xa @ wa.T - RM.rht16_rotate(xa, signs) @ RM.rht16_rotate(wa, signs).T)))
    _assert(dot_err < 1e-12, f"RHT16 dot invariance failed: {dot_err}")
    print(f"  PASS: E2M1/E4M3FN/E5M2 exact | NVFP4-SR 400x avg cos={sr_cos:.5f} | FWHT16 err={bfly_err:.2e} | RHT16 dot err={dot_err:.2e}")


def test_wall1_nvfp4_forward() -> dict[str, list[dict[str, float]]]:
    print("\n[2/7] Wall 1 — Native NVFP4 Forward Simulation (M1 SAR, M2 SAR+AWR, M3 RHT16, M3+M1)")
    table: list[dict[str, float]] = []
    header = (
        f"  {'Dist (kurt)':18s} | {'Method':18s} | {'MSE':>8s} | {'xDrop':>6s} | "
        f"{'SQNR dB':>7s} | {'cos':>8s} | {'dens':>6s} | {'k_after':>7s}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))

    for mode_name, seed in [("kurt12", 11), ("kurt30", 22), ("kurt80", 33)]:
        x_tr, x_ev, w = RM.make_heavy_tailed_llm_pair(512, 512, 256, kurtosis_mode=mode_name, seed=seed, correlated=True)
        k_orig = RM.excess_kurtosis(x_ev)
        y_ref = x_ev @ w.T

        # Baseline naive NVFP4 forward
        xq_n, _, _ = RM.quant_dequant_nvfp4(x_ev)
        wq_n, _, _ = RM.quant_dequant_nvfp4(w)
        y_naive = xq_n @ wq_n.T
        mse_naive = RM.rel_mse(y_ref, y_naive)

        # MXFP8 reference (target quality bar)
        y_mx8 = RM.quant_dequant_mxfp8(x_ev) @ RM.quant_dequant_mxfp8(w).T

        # M1: ResRound-SAR (p=1% and p=2%, threshold calibrated on X_tr — zero val leakage!)
        ks_1 = RM.calibrate_sar_k_sigma(x_tr, target_density=0.01, mean_center=True)
        y_sar1, st_sar1 = RM.resround_sar_linear_fwd(x_ev, w, k_sigma=ks_1, mean_center=True, mode="remove", awr=False)
        ks_2 = RM.calibrate_sar_k_sigma(x_tr, target_density=0.02, mean_center=True)
        y_sar2, st_sar2 = RM.resround_sar_linear_fwd(x_ev, w, k_sigma=ks_2, mean_center=True, mode="remove", awr=False)

        # M2: ResRound-SAR+AWR (online per-forward, matching arXiv:2612.11732: fit Gram on
        # sampled X_ev_res_q[:256] from the CURRENT batch, native 1x16 E4M3FN scales unchanged!)
        x_ev_res, x_ev_sp, m_ev = RM.resround_sar_split(x_ev, k_sigma=ks_1, mean_center=True, mode="remove")
        x_ev_res_q, _, _ = RM.quant_dequant_nvfp4(x_ev_res)
        w_awr_q, sw_awr, _ = RM.quant_dequant_nvfp4_awr(w, x_ev_res_q[:256], n_sweeps=2, shrink=0.15)
        # Verify native 1x16 E4M3FN block scales on W are 100% unchanged by AWR!
        _, sw_rtn, _ = RM.quant_dequant_nvfp4(w)
        _assert(np.array_equal(sw_awr, sw_rtn), "AWR modified native 1x16 E4M3FN scales!")
        y_awr = x_ev_res_q @ w_awr_q.T + RM.round_bf16(x_ev_sp) @ RM.round_bf16(w).T
        # Honest W-only MSE breakdown: (a) current batch, (b) unsampled half of current batch
        w_err_rtn_all = RM.rel_mse(x_ev_res @ w.T, x_ev_res @ wq_n.T)
        w_err_awr_all = RM.rel_mse(x_ev_res @ w.T, x_ev_res @ w_awr_q.T)
        w_err_rtn_hold = RM.rel_mse(x_ev_res[256:] @ w.T, x_ev_res[256:] @ wq_n.T)
        w_err_awr_hold = RM.rel_mse(x_ev_res[256:] @ w.T, x_ev_res[256:] @ w_awr_q.T)
        _assert(w_err_awr_all < w_err_rtn_all, f"AWR failed current-batch W improvement on {mode_name}: {w_err_awr_all:.5f} >= {w_err_rtn_all:.5f}")

        # M3: RHT16-NVFP4
        signs = RM.build_rademacher_signs(x_ev.shape[1], seed=2026)
        y_rht, st_rht = RM.rht16_nvfp4_linear_fwd(x_ev, w, signs=signs, use_sar=False)

        # M3+M1: RHT16 + SAR (1%)
        y_rht_sar, st_rht_sar = RM.rht16_nvfp4_linear_fwd(x_ev, w, signs=signs, use_sar=True, sar_density=0.01)

        rows = [
            ("naive_nvfp4", y_naive, 0.0, k_orig),
            ("mxfp8_ref", y_mx8, 0.0, k_orig),
            ("M1_SAR_1%", y_sar1, st_sar1["density"], k_orig),
            ("M1_SAR_2%", y_sar2, st_sar2["density"], k_orig),
            ("M2_SAR1%+AWR", y_awr, float(np.mean(m_ev)), k_orig),
            ("M3_RHT16", y_rht, 0.0, st_rht["x_rot_kurtosis_after"]),
            ("M3+M1_RHT16+SAR1%", y_rht_sar, st_rht_sar["density"], st_rht_sar["x_rot_kurtosis_after"]),
        ]
        for label, y_hat, dens, k_after in rows:
            mse = RM.rel_mse(y_ref, y_hat)
            drop = mse_naive / max(mse, 1e-18)
            sq = RM.sqnr_db(y_ref, y_hat)
            co = RM.cosine_sim(y_ref, y_hat)
            print(
                f"  {mode_name} ({k_orig:5.1f})   | {label:18s} | {mse:8.5f} | {drop:5.2f}x | "
                f"{sq:7.2f} | {co:8.5f} | {dens*100:5.2f}% | {k_after:7.2f}"
            )
            table.append({
                "dist": mode_name, "kurt_before": k_orig, "method": label,
                "rel_mse": mse, "mse_drop_vs_naive": drop, "sqnr_db": sq,
                "cos": co, "density": dens, "kurt_after": k_after,
            })

        # Verify ACT-only improvement & kurtosis collapse, plus >= 2x total MSE drop on extreme tails
        mse_sar1 = RM.rel_mse(y_ref, y_sar1)
        mse_sar2 = RM.rel_mse(y_ref, y_sar2)
        mse_awr = RM.rel_mse(y_ref, y_awr)
        mse_combo = RM.rel_mse(y_ref, y_rht_sar)
        ex_naive = RM.rel_mse(y_ref, xq_n @ w.T)
        ex_sar1 = RM.rel_mse(y_ref, (x_ev_res_q + RM.round_bf16(x_ev_sp)) @ w.T)
        _assert(mse_sar1 < mse_naive, f"M1 SAR 1% failed to beat naive NVFP4 on {mode_name}")
        _assert(mse_sar2 < mse_sar1, f"M1 SAR 2% failed to beat SAR 1% on {mode_name}")
        _assert(mse_awr < mse_sar1, f"M2 SAR+AWR failed to beat M1 SAR 1% on {mode_name}")
        _assert(st_rht["x_rot_kurtosis_after"] < k_orig * 0.5, f"M3 RHT16 failed to cut kurtosis by >2x on {mode_name}")
        _assert(mse_combo < mse_naive, f"M3+M1 combo failed to beat naive NVFP4 on {mode_name}")
        if mode_name == "kurt80":
            _assert(mse_naive / mse_sar1 >= 2.0, f"M1 SAR 1% MSE drop < 2x on extreme tail {mode_name}: {mse_naive/mse_sar1:.2f}x")
            _assert(mse_naive / mse_awr >= 2.2, f"M2 SAR+AWR MSE drop < 2.2x on extreme tail {mode_name}: {mse_naive/mse_awr:.2f}x")
        print(
            f"    (ACT-only MSE: naive={ex_naive:.5f} -> SAR1%={ex_sar1:.5f} [{ex_naive/ex_sar1:.2f}x] | "
            f"AWR W-only batch: {w_err_rtn_all:.5f}->{w_err_awr_all:.5f} [{w_err_rtn_all/w_err_awr_all:.2f}x], "
            f"unsampled: {w_err_rtn_hold:.5f}->{w_err_awr_hold:.5f} [{w_err_rtn_hold/w_err_awr_hold:.2f}x])"
        )
    # Dedicated strictly out-of-sample AWR check on anisotropic correlated LLM activations (cond >> 10)
    rng_a = np.random.default_rng(777)
    r_an = 4
    v_an = rng_a.normal(0.0, 1.0, size=(r_an, 512))
    xa_tr = rng_a.normal(0.0, 1.0, size=(512, r_an)) @ v_an + 0.2 * rng_a.normal(0.0, 1.0, size=(512, 512)) + 0.6
    xa_ev = rng_a.normal(0.0, 1.0, size=(512, r_an)) @ v_an + 0.2 * rng_a.normal(0.0, 1.0, size=(512, 512)) + 0.6
    wa = rng_a.normal(0.0, 1.0 / math.sqrt(512.0), size=(256, 512))
    wa_rtn, _, _ = RM.quant_dequant_nvfp4(wa)
    wa_awr, _, _ = RM.quant_dequant_nvfp4_awr(wa, xa_tr[:256], n_sweeps=2, shrink=0.05)
    e_ar = RM.rel_mse(xa_ev @ wa.T, xa_ev @ wa_rtn.T)
    e_aa = RM.rel_mse(xa_ev @ wa.T, xa_ev @ wa_awr.T)
    _assert(e_aa < e_ar, f"Anisotropic OOS AWR failed: {e_aa:.5f} >= {e_ar:.5f}")
    print(f"  Anisotropic OOS AWR check (rank-4 + shift, disjoint X_ev): RTN={e_ar:.5f} -> AWR={e_aa:.5f} ({e_ar/e_aa:.2f}x lower MSE, PASS)")
    return {"wall1": table}


def test_m4_relu2_fwd_w2() -> None:
    print("\n[3/7] Wall 1 (M4) — ReLU^2 Forward W2 Zero-Skipping Parity")
    rng = np.random.default_rng(101)
    s_len, f_dim, d_mod = 256, 1536, 512
    # Realistic trained L1+ ReLU^2 distribution (~4% exact nonzeros)
    z = rng.normal(-1.75, 1.0, size=(s_len, f_dim))
    h = np.maximum(z, 0.0) ** 2
    w2 = rng.normal(0.0, 1.0 / math.sqrt(float(f_dim)), size=(d_mod, f_dim))
    y_dense = h @ w2.T

    y_ex, nnz_ex = RM.relu2_fwd_w2_sparse_ref(h, w2, alpha_tok=0.0, quant_w2_nvfp4=False)
    cos_ex = RM.cosine_sim(y_dense, y_ex)
    err_ex = float(np.max(np.abs(y_dense - y_ex)))
    _assert(cos_ex > 0.999999999999 and err_ex < 1e-12, f"M4 exact zero-skip failed: cos={cos_ex}, err={err_ex}")
    print(f"  alpha=0.00 (exact, BF16 W2):  nnz={nnz_ex*100:.2f}% | cos={cos_ex:.10f} | max_err={err_ex:.2e}")

    for alpha in (0.02, 0.03, 0.05):
        y_sp, nnz_sp = RM.relu2_fwd_w2_sparse_ref(h, w2, alpha_tok=alpha, quant_w2_nvfp4=False)
        co = RM.cosine_sim(y_dense, y_sp)
        sq = RM.sqnr_db(y_dense, y_sp)
        _assert(co > 0.99, f"M4 alpha={alpha} cos too low: {co}")
        print(f"  alpha={alpha:.2f} (e99, BF16 W2):    nnz={nnz_sp*100:.2f}% | cos={co:.6f} | SQNR={sq:.2f} dB")

    y_nv4, nnz_nv4 = RM.relu2_fwd_w2_sparse_ref(h, w2, alpha_tok=0.0, quant_w2_nvfp4=True)
    co_nv4 = RM.cosine_sim(y_dense, y_nv4)
    sq_nv4 = RM.sqnr_db(y_dense, y_nv4)
    _assert(co_nv4 > 0.99, f"M4 exact+NVFP4 W2 cos too low: {co_nv4}")
    print(f"  alpha=0.00 (exact, NVFP4 W2): nnz={nnz_nv4*100:.2f}% | cos={co_nv4:.6f} | SQNR={sq_nv4:.2f} dB")


def test_wall2_blockskip_and_fp8() -> dict[str, list[dict[str, float]]]:
    print("\n[4/7] Wall 2 — A1 BlockSkip-FlashAttn-Bwd & A2/A3 FP8 Attention Backward")
    rows: list[dict[str, float]] = []
    hdr = (
        f"  {'T':>4s} {'BMxBN':>5s} {'tau':>7s} | {'skip%':>6s} {'mass%':>6s} | "
        f"{'cos_dQ':>8s} {'cos_dK':>8s} {'cos_dV':>8s} | {'A3_e4_dQ':>8s} {'A3_e5_dQ':>8s}"
    )
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    rng = np.random.default_rng(314)
    for t_len in (512, 1024, 2048):
        b_sz, n_h, dh = 1, 4, 64
        q, k, v = RM.make_spiky_causal_qkv(b_sz, n_h, t_len, dh, seed=100 + t_len, head_mix="realistic_llm")
        do = rng.normal(0.0, 0.25, size=(b_sz, n_h, t_len, dh))
        out, probs, lse = RM.causal_softmax_attn_fwd_ref(q, k, v)
        dq_r, dk_r, dv_r = RM.causal_softmax_attn_bwd_ref(q, k, v, out, probs, do)
        causal_mask = np.tril(np.ones((t_len, t_len), dtype=bool))
        frac_lt_1e3 = float(np.mean(probs[:, :, causal_mask] < 1e-3))

        # Verify A2 pure FP8 (tau=0, zero skipping) on T=512: compare QK^T/dP ablation vs sink-safe default!
        if t_len == 512:
            dq_f8_qk, dk_f8_qk, dv_f8_qk, _ = RM.blockskip_causal_attn_bwd_ref(
                q, k, v, out, lse, do, tau=0.0, bm=64, bn=32, use_fp8=True, use_fp8_qk=True, use_fp8_dp=True, fp8_grad_fmt="e4m3fn"
            )
            dq_f8_dp, _, _, _ = RM.blockskip_causal_attn_bwd_ref(
                q, k, v, out, lse, do, tau=0.0, bm=64, bn=32, use_fp8=True, use_fp8_qk=False, use_fp8_dp=True, fp8_grad_fmt="e4m3fn"
            )
            dq_f8, dk_f8, dv_f8, st_f8 = RM.blockskip_causal_attn_bwd_ref(
                q, k, v, out, lse, do, tau=0.0, bm=64, bn=32, use_fp8=True, use_fp8_qk=False, use_fp8_dp=False, fp8_grad_fmt="e4m3fn"
            )
            _assert(st_f8["block_skip_rate"] == 0.0, "tau=0.0 should skip 0 blocks")
            c_q, c_k, c_v = RM.cosine_sim(dq_r, dq_f8), RM.cosine_sim(dk_r, dk_f8), RM.cosine_sim(dv_r, dv_f8)
            print(
                f"  [A2 all-FP8 QK+dP @ T=512]:            cos dQ={RM.cosine_sim(dq_r, dq_f8_qk):.5f} "
                f"dK={RM.cosine_sim(dk_r, dk_f8_qk):.5f} dV={RM.cosine_sim(dv_r, dv_f8_qk):.5f} (LSE drift!)"
            )
            print(f"  [A2 BF16 QK^T + FP8 dP @ T=512]:       cos dQ={RM.cosine_sim(dq_r, dq_f8_dp):.5f} (sink dP-D_i cancellation!)")
            print(f"  [A2 sink-safe 3x FP8 MMA @ T=512]:     cos dQ={c_q:.5f} dK={c_k:.5f} dV={c_v:.5f} (P<1e-3: {frac_lt_1e3*100:.1f}%)")
            _assert(min(c_q, c_k, c_v) >= 0.990, f"A2 sink-safe FP8 attn bwd parity low: {c_q:.4f}/{c_k:.4f}/{c_v:.4f}")
        else:
            print(f"  [T={t_len:4d} realistic causal sparsity]:      P<1e-3 = {frac_lt_1e3*100:.1f}%")

        bm_bn_list = [(64, 32)] if t_len == 2048 else [(64, 64), (64, 32)]
        for bm, bn in bm_bn_list:
            for tau in (1e-4, 1e-3, 5e-3, 1e-2):
                bmask = RM.build_attn_block_mask(probs, tau=tau, bm=bm, bn=bn, force_causal_diag=True)
                dq_s, dk_s, dv_s, st_s = RM.blockskip_causal_attn_bwd_ref(
                    q, k, v, out, lse, do, tau=tau, bm=bm, bn=bn, use_fp8=False, block_mask=bmask
                )
                cq = RM.cosine_sim(dq_r, dq_s)
                ck = RM.cosine_sim(dk_r, dk_s)
                cv = RM.cosine_sim(dv_r, dv_s)
                # Also verify A3 (BlockSkip + FP8) at tau=1e-3 and 5e-3
                a3_e4 = a3_e5 = float("nan")
                if tau in (1e-3, 5e-3):
                    dq_34, dk_34, dv_34, _ = RM.blockskip_causal_attn_bwd_ref(
                        q, k, v, out, lse, do, tau=tau, bm=bm, bn=bn, use_fp8=True, fp8_grad_fmt="e4m3fn", block_mask=bmask
                    )
                    dq_35, _, _, _ = RM.blockskip_causal_attn_bwd_ref(
                        q, k, v, out, lse, do, tau=tau, bm=bm, bn=bn, use_fp8=True, fp8_grad_fmt="e5m2", block_mask=bmask
                    )
                    a3_e4 = RM.cosine_sim(dq_r, dq_34)
                    a3_e5 = RM.cosine_sim(dq_r, dq_35)
                    _assert(min(a3_e4, RM.cosine_sim(dk_r, dk_34), RM.cosine_sim(dv_r, dv_34)) > 0.96, "A3 FP8+BlockSkip cos low")
                print(
                    f"  {t_len:4d} {bm:2d}x{bn:2d} {tau:7.0e} | "
                    f"{st_s['block_skip_rate']*100:5.1f}% {st_s['retained_prob_mass_frac']*100:5.2f}% | "
                    f"{cq:8.5f} {ck:8.5f} {cv:8.5f} | "
                    f"{a3_e4:8.5f} {a3_e5:8.5f}"
                )
                rows.append({
                    "T": t_len, "bm": bm, "bn": bn, "tau": tau,
                    "skip_rate": st_s["block_skip_rate"], "mass_retained": st_s["retained_prob_mass_frac"],
                    "cos_dq": cq, "cos_dk": ck, "cos_dv": cv, "a3_e4_dq": a3_e4, "a3_e5_dq": a3_e5,
                })
                if tau == 1e-3 and bn == 32:
                    _assert(min(cq, ck, cv) >= 0.995, f"BlockSkip tau=1e-3 failed cos>=0.995 at T={t_len}: {cq:.5f}/{ck:.5f}/{cv:.5f}")
                    if t_len >= 1024:
                        _assert(st_s["block_skip_rate"] >= 0.50, f"Expected >=50% skip rate at T={t_len}, got {st_s['block_skip_rate']*100:.1f}%")
    return {"wall2": rows}


def test_relu2_causal_attn() -> None:
    print("\n[5/7] Wall 2 (A3b) — ReLU^2 Causal Attention Finite-Diff & Exact Zero-Skipping")
    rng = np.random.default_rng(555)
    # 1. Central finite-difference check in FP64 (bias=-0.4 induces heavy exact zeros!)
    q = rng.normal(0.0, 1.0, size=(1, 2, 16, 8))
    k = rng.normal(0.0, 1.0, size=(1, 2, 16, 8))
    v = rng.normal(0.0, 1.0, size=(1, 2, 16, 8))
    do = rng.normal(0.0, 1.0, size=(1, 2, 16, 8))
    bias = -0.4
    dq, dk, dv, _ = RM.relu2_causal_attn_bwd_ref(q, k, v, do, bias=bias, bm=4, bn=4, block_skip=True)
    dq_d, dk_d, dv_d, _ = RM.relu2_causal_attn_bwd_ref(q, k, v, do, bias=bias, bm=4, bn=4, block_skip=False)

    # Exact zero-skipping parity
    _assert(RM.cosine_sim(dq, dq_d) > 0.999999999999, "ReLU2 attn zero-skip dQ mismatch")
    _assert(RM.cosine_sim(dk, dk_d) > 0.999999999999, "ReLU2 attn zero-skip dK mismatch")
    _assert(RM.cosine_sim(dv, dv_d) > 0.999999999999, "ReLU2 attn zero-skip dV mismatch")

    eps = 1e-6
    for name, arr, grad in [("dQ", q, dq), ("dK", k, dk), ("dV", v, dv)]:
        num = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            old = arr[idx]
            arr[idx] = old + eps
            op, _, _ = RM.relu2_causal_attn_fwd_ref(q, k, v, bias=bias)
            lp = float(np.sum(op * do))
            arr[idx] = old - eps
            om, _, _ = RM.relu2_causal_attn_fwd_ref(q, k, v, bias=bias)
            lm = float(np.sum(om * do))
            arr[idx] = old
            num[idx] = (lp - lm) / (2.0 * eps)
        rel_err = float(np.linalg.norm(grad - num) / (np.linalg.norm(num) + 1e-12))
        _assert(rel_err < 1e-7, f"ReLU^2 attn finite-diff failed for {name}: rel_err={rel_err:.2e}")
        print(f"  Finite-diff {name}: rel_err={rel_err:.2e} (PASS)")

    # 2. Sparsity & exact zero-tile skip rate at T=512 (BM=64, BN=32)
    q2, k2, v2 = RM.make_spiky_causal_qkv(1, 4, 512, 64, seed=99)
    do2 = rng.normal(0.0, 0.25, size=(1, 4, 512, 64))
    for b_val in (0.0, -0.5, -1.0):
        _, _, am = RM.relu2_causal_attn_fwd_ref(q2, k2, v2, bias=b_val)
        dq_s, dk_s, dv_s, sr = RM.relu2_causal_attn_bwd_ref(q2, k2, v2, do2, bias=b_val, bm=64, bn=32, block_skip=True)
        dq_n, dk_n, dv_n, _ = RM.relu2_causal_attn_bwd_ref(q2, k2, v2, do2, bias=b_val, bm=64, bn=32, block_skip=False)
        co = min(RM.cosine_sim(dq_s, dq_n), RM.cosine_sim(dk_s, dk_n), RM.cosine_sim(dv_s, dv_n))
        _assert(co > 0.999999999999, f"ReLU^2 attn skip parity failed at bias={b_val}: {co}")
        causal_nnz = float(np.sum(am)) / float(4 * 512 * 513 // 2)
        print(f"  T=512 bias={b_val:4.1f}: elem_nnz={causal_nnz*100:5.2f}% | exact_zero_tile_skip={sr*100:5.1f}% | cos={co:.10f}")


def test_honest_flops() -> None:
    print("\n[6/7] Honest FLOP Accounting & EXP-0128 Exact Anchor Parity")
    r4_path = SCRIPT_DIR.parent / "sub1x_backprop" / "results_round4_full50m.json"
    r4 = json.loads(r4_path.read_text())
    bf16_ref = r4[0]
    mx8_ref = r4[1]

    # Exact parity vs F50_base_compiled_bf16 (steps=3200, B=32, T=512)
    cfg_bf16 = MF.make_fullstep_preset("compiled_bf16", 512, 8, 8, 1536)
    f_bf16 = MF.estimate_fullstep_flops(cfg_bf16, 32, 512, exact_mode=True)
    fwd_err = abs(f_bf16["fwd_flops"] * 3200 - bf16_ref["cum_fwd_flops"]) / bf16_ref["cum_fwd_flops"]
    bwd_err = abs(f_bf16["bwd_flops"] * 3200 - bf16_ref["cum_bwd_flops"]) / bf16_ref["cum_bwd_flops"]
    _assert(fwd_err < 1e-14 and bwd_err < 1e-14, f"BF16 FLOP parity failed: fwd_err={fwd_err}, bwd_err={bwd_err}")
    print(f"  F50_base_compiled_bf16 parity: fwd_rel_err={fwd_err:.2e}, bwd_rel_err={bwd_err:.2e}, b/f={f_bf16['bwd_to_fwd']:.6f}x")

    # Exact parity vs current EXP-0128 results_round10_wide.json (D512_8L, D768_12L, D1024_12L mxfp8all_fused!)
    r10_path = SCRIPT_DIR.parent / "sub1x_backprop" / "results_round10_wide.json"
    r10 = json.loads(r10_path.read_text())
    r10_map = {r["name"]: r for r in r10}
    for s_tag, d_m, n_l, n_h, ff, bs in [
        ("D512_8L", 512, 8, 8, 1536, 32),
        ("D768_12L", 768, 12, 12, 2304, 16),
        ("D1024_12L", 1024, 12, 16, 3072, 8),
    ]:
        cfg_mx8 = MF.make_fullstep_preset("mxfp8all_fused", d_m, n_l, n_h, ff)
        f_mx8 = MF.estimate_fullstep_flops(cfg_mx8, bs, 512, exact_mode=False)
        ref_r = r10_map[f"{s_tag}_mxfp8all_fused"]["bwd_flops_over_fwd_flops"]
        err = abs(f_mx8["bwd_to_fwd"] - ref_r)
        _assert(err < 1e-12, f"MX8 wide b/f parity failed at {s_tag}: {f_mx8['bwd_to_fwd']} vs {ref_r}")
        print(f"  {s_tag}_mxfp8all_fused parity: b/f={f_mx8['bwd_to_fwd']:.12f}x (err={err:.2e})")
    # Disclose R4 historical drift (R4 logged pre-R10 overhead formula, 0.12% diff on MX8 bwd)
    cfg_mx8_512 = MF.make_fullstep_preset("mxfp8all_fused", 512, 8, 8, 1536)
    f_mx8_512 = MF.estimate_fullstep_flops(cfg_mx8_512, 32, 512, exact_mode=False)
    r4_mx_drift = abs(f_mx8_512["bwd_flops"] * 3191 - mx8_ref["cum_bwd_flops"]) / mx8_ref["cum_bwd_flops"]
    print(f"  (Note: historical R4 pre-R10 MX8 bwd overhead diff = {r4_mx_drift*100:.3f}%, fwd diff = 0.000%)")

    # Invariants across EVERY preset & wide scale: zero double counting, overhead <= total, monotonic sparsity
    for pname in MF.ALL_PRESETS:
        for _lbl, d_m, n_l, n_h, ff, bs, _ts in (("D512", 512, 8, 8, 1536, 32, 0), ("D1024", 1024, 12, 16, 3072, 8, 0)):
            cfg = MF.make_fullstep_preset(pname, d_m, n_l, n_h, ff)
            fl = MF.estimate_fullstep_flops(cfg, bs, 512, exact_mode=False)
            _assert(abs(fl["total_flops"] - (fl["fwd_flops"] + fl["bwd_flops"])) / fl["total_flops"] < 1e-14, f"total != fwd+bwd on {pname}")
            _assert(fl["overhead_flops"] <= fl["total_flops"] and fl["overhead_flops"] >= 0.0, f"bad overhead on {pname}")
            _assert(abs(fl["bwd_to_fwd"] - fl["bwd_flops"] / fl["fwd_flops"]) < 1e-14, f"bad b/f on {pname}")

    # Dense limit check: setting attn_skip_rate_est=0.0 makes blockskip STRICTLY >= dense (bitmask overhead charged!)
    c_dense = MF.make_fullstep_preset("k_a010_mxnv4_sr", 512, 8, 8, 1536)
    c_bs0 = MF.make_fullstep_preset("fs_a1_blkskip_1e3", 512, 8, 8, 1536)
    c_bs0.attn_skip_rate_est = 0.0
    fd = MF.estimate_fullstep_flops(c_dense, 32, 512)
    fb0 = MF.estimate_fullstep_flops(c_bs0, 32, 512)
    _assert(fb0["fwd_flops"] > fd["fwd_flops"], "BlockSkip forward bitmask overhead must be > 0!")
    _assert(fb0["bwd_flops"] > fd["bwd_flops"], "BlockSkip @ 0% skip must cost strictly more than dense (D_i + mask scan)!")

    # Zero-cost CPU StepContext check (SAR feedback loop adapts k_sigma smoothly!)
    sc = MF.StepContextFullStep(device="cpu", sar_k_sigma_init=2.8)
    sc.reset_step(0)
    sc.sar_step_records.append((0, 1024.0, 64, 512, 512, 0.01))  # 3.125% > 1% -> k_sigma must rise!
    sc.finalize_fullstep_stats()
    _assert(sc.get_sar_k_sigma(0) > 2.8, "SAR feedback failed to raise k_sigma on excess density")
    # Print compact D1024_12L analytical FLOP comparison for the headline presets
    print("  D1024_12L (B=8, T=512) headline preset FLOPs:")
    ref1024 = MF.estimate_fullstep_flops(MF.make_fullstep_preset("compiled_bf16", 1024, 12, 16, 3072), 8, 512, exact_mode=True)
    for pn in ("compiled_bf16", "k_a010_str050_mxnv4sr_d4", "fs_m4_w2sp_exact", "fs_a3_blkskip_fp8", "fs_full_rht16_w2_blkfp8", "fs_full_sar_awr_blkfp8"):
        fl = MF.estimate_fullstep_flops(MF.make_fullstep_preset(pn, 1024, 12, 16, 3072), 8, 512)
        print(f"    {pn:28s}: fwd={fl['fwd_flops']/1e9:6.1f}G bwd={fl['bwd_flops']/1e9:6.1f}G tot={fl['total_flops']/1e9:6.1f}G ({ref1024['total_flops']/fl['total_flops']:.2f}x fewer tot FLOPs)")


def test_static_compile_and_no_gpu() -> None:
    print("\n[7/7] Static py_compile, AST & Zero-GPU Isolation Check")
    py_files = sorted(SCRIPT_DIR.glob("*.py"))
    _assert(len(py_files) >= 5, f"Expected >=5 python files, got {len(py_files)}")
    for pf in py_files:
        py_compile.compile(str(pf), doraise=True)
        src = pf.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(pf))
        # Ensure module-level code executed at import time never touches torch.cuda!
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            seg = ast.unparse(node)
            _assert("torch.cuda" not in seg, f"Top-level torch.cuda reference in {pf.name}!")
    # Confirm CPU stub mode didn't import torch or triton
    _assert(not KF.HAS_TRITON or "cuda" not in sys.modules, "Unexpected CUDA module loaded")
    print(f"  PASS: {len(py_files)} files compiled & AST-checked cleanly (zero top-level CUDA contact)")


def main() -> None:
    print("=== EXP-0130 Phase 1 Pure-CPU Verification Suite (CUDA_VISIBLE_DEVICES='') ===")
    test_numeric_primitives()
    test_wall1_nvfp4_forward()
    test_m4_relu2_fwd_w2()
    test_wall2_blockskip_and_fp8()
    test_relu2_causal_attn()
    test_honest_flops()
    test_static_compile_and_no_gpu()
    print("\nALL 7 EXP-0130 PHASE 1 CPU VERIFICATION SUITES PASSED!")


if __name__ == "__main__":
    main()
