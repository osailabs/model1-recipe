"""CPU-safe + optional GPU tests for 8-channel KernelGym verifier, AST auditor, rewards, and 40-task bank."""

from __future__ import annotations

import ast

from model1.rl.envs import (
    KERNEL_TASK_BANK,
    GPUHardwareProfile,
    KernelGymVerifier,
    KernelVerifyResult,
    Trajectory,
    Verifier,
    audit_kernel_source_ast,
    compute_kernel_reward,
    compute_osu_kernel_score,
    compute_osu_weighted_pp,
    format_kernel_feedback,
    format_kernel_prompt,
    generate_fuzzed_kernel_tasks,
    get_kernel_task,
    list_kernel_tasks,
)


def test_kernel_task_bank_integrity_and_splits() -> None:
    assert len(KERNEL_TASK_BANK) == 40
    ids = [t.task_id for t in KERNEL_TASK_BANK]
    assert len(ids) == len(set(ids)), "Duplicate task_id in KERNEL_TASK_BANK"

    train_t = list_kernel_tasks(split="train")
    val_t = list_kernel_tasks(split="val")
    sealed_t = list_kernel_tasks(split="sealed_model1")
    assert len(train_t) == 26
    assert len(val_t) == 6
    assert len(sealed_t) == 8

    # Every reference_code must be valid Python defining `make_inputs` and `reference_op`
    for task in KERNEL_TASK_BANK:
        tree = ast.parse(task.reference_code)
        fn_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        assert "make_inputs" in fn_names, f"{task.task_id} missing make_inputs"
        assert "reference_op" in fn_names, f"{task.task_id} missing reference_op"
        assert len(task.parity_shapes) >= 2
        assert len(task.spec_hash()) == 12
        assert get_kernel_task(task.task_id) is task


def test_kernel_ast_anti_cheat_auditor() -> None:
    valid_code = """
import torch
import triton
import triton.language as tl

@triton.jit
def _add_k(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(x_ptr + offs, mask=offs < n, other=0.0)
    tl.store(y_ptr + offs, v, mask=offs < n)

def triton_op(x):
    y = torch.empty_like(x)
    _add_k[(triton.cdiv(x.numel(), 128),)](x, y, x.numel(), BLOCK=128)
    return y
"""
    ok_res = audit_kernel_source_ast(valid_code, forbidden_ops=("torch.nn.functional.rms_norm",))
    assert ok_res.ok, f"Expected valid Triton kernel to pass, got {ok_res.violations}"
    assert ok_res.triton_kernel_names == ("_add_k",)
    assert ok_res.has_triton_op and ok_res.has_grid_launch
    assert ok_res.warnings == ()

    # Non-blocking static warning when BLOCK param lacks `: tl.constexpr`
    missing_ce = valid_code.replace("BLOCK: tl.constexpr", "BLOCK")
    warn_res = audit_kernel_source_ast(missing_ce)
    assert warn_res.ok and any("tl.constexpr" in w for w in warn_res.warnings)

    # 1. Missing @triton.jit (pure PyTorch shortcut)
    no_triton = "import torch\ndef triton_op(x): return x * 2"
    r1 = audit_kernel_source_ast(no_triton)
    assert not r1.ok and any("@triton.jit" in v for v in r1.violations)

    # 2. Dead-code @triton.jit with no grid launch
    dead_jit = """
import triton
@triton.jit
def _k(x): pass
def triton_op(x): return x
"""
    r2 = audit_kernel_source_ast(dead_jit)
    assert not r2.ok and any("grid launch" in v for v in r2.violations)

    # 3. Forbidden aliased PyTorch shortcut (`F.rms_norm`)
    f_cheat = """
import torch
import torch.nn.functional as F
import triton
@triton.jit
def _k(x): pass
def triton_op(x):
    _k[(1,)](x)
    return F.rms_norm(x, (x.shape[-1],))
"""
    r3 = audit_kernel_source_ast(f_cheat, forbidden_ops=("torch.nn.functional.rms_norm",))
    assert not r3.ok and any("rms_norm" in v for v in r3.violations)

    # 4. Forbidden sealed-repo import leak (`model1.kernels.triton`)
    leak_code = """
import triton
from model1.kernels.triton import short_conv_4tap_triton
@triton.jit
def _k(x): pass
def triton_op(x, w):
    _k[(1,)](x)
    return short_conv_4tap_triton(x, w)
"""
    r4 = audit_kernel_source_ast(leak_code)
    assert not r4.ok and any("Forbidden import" in v for v in r4.violations)

    # 5. Forbidden memoization cheat (`@lru_cache`)
    memo_code = """
from functools import lru_cache
import triton
@triton.jit
def _k(x): pass
@lru_cache(maxsize=64)
def triton_op(x):
    _k[(1,)](x)
    return x
"""
    r5 = audit_kernel_source_ast(memo_code)
    assert not r5.ok and any("memoization" in v for v in r5.violations)


def test_kernel_reward_monotonicity_and_multi_signal_stages() -> None:
    r_cheat, p_cheat, st_cheat = compute_kernel_reward(
        ast_ok=False, ran_ok=False, fwd_passed=False, bwd_passed=False,
        require_backward=True, triton_fwd_launches=0, triton_bwd_launches=0,
    )
    assert r_cheat == 0.0 and not p_cheat and st_cheat == "ast_fail"

    # Wrong-arity TypeError / compile error before any Triton launch must receive 0.0 (anti-reward-hacking)
    r_run_err, p_run_err, st_run_err = compute_kernel_reward(
        ast_ok=True, ran_ok=False, fwd_passed=False, bwd_passed=False,
        require_backward=True, triton_fwd_launches=0, triton_bwd_launches=0,
    )
    assert r_run_err == 0.0 and not p_run_err and st_run_err == "runtime_error"

    # Runtime error AFTER compiling and launching a real Triton kernel gets small credit (0.04)
    r_run_launch, p_run_launch, st_run_launch = compute_kernel_reward(
        ast_ok=True, ran_ok=False, fwd_passed=False, bwd_passed=False,
        require_backward=True, triton_fwd_launches=1, triton_bwd_launches=0,
    )
    assert r_run_launch == 0.04 and not p_run_launch and st_run_launch == "runtime_error"

    # Memorized wrong-task kernel (cos=0.0, NaN/Inf, or tuple/shape mismatch) must be Grade F and < min_reward_span (0.02)
    r_wrong, p_wrong, st_wrong, bd_wrong = compute_osu_kernel_score(
        ast_ok=True, ran_ok=True, fwd_passed=False, bwd_passed=False,
        require_backward=False, triton_fwd_launches=1, triton_bwd_launches=0,
        fwd_cos_sim=0.0, fwd_max_abs_err=float("inf"),
        pow2_ok=True, non_pow2_ok=True, strided_ok=True, stress_ok=True,
        inputs_unmutated_ok=True, determinism_ok=True, max_reg_spills=0,
    )
    assert r_wrong == 0.01 and not p_wrong and st_wrong == "parity_fail"
    assert bd_wrong.grade == "F" and bd_wrong.hits_300 == 0 and bd_wrong.misses == 8

    r_dead, p_dead, st_dead = compute_kernel_reward(
        ast_ok=True, ran_ok=True, fwd_passed=True, bwd_passed=True,
        require_backward=True, triton_fwd_launches=0, triton_bwd_launches=0,
    )
    assert r_dead == 0.0 and not p_dead and st_dead == "launch_cheat"

    r_mut, p_mut, st_mut = compute_kernel_reward(
        ast_ok=True, ran_ok=True, fwd_passed=True, bwd_passed=True,
        require_backward=True, triton_fwd_launches=1, triton_bwd_launches=1,
        inputs_unmutated_ok=False,
    )
    assert r_mut == 0.05 and not p_mut and st_mut == "input_mutated"

    r_partial, p_part, st_part = compute_kernel_reward(
        ast_ok=True, ran_ok=True, fwd_passed=True, bwd_passed=False,
        require_backward=True, triton_fwd_launches=1, triton_bwd_launches=1,
        fwd_cos_sim=1.0, bwd_cos_sim=0.92, pow2_ok=True,
    )
    assert 0.25 < r_partial <= 0.53 and not p_part and st_part == "parity_fail"

    r_ndet, p_ndet, st_ndet = compute_kernel_reward(
        ast_ok=True, ran_ok=True, fwd_passed=True, bwd_passed=True,
        require_backward=True, triton_fwd_launches=1, triton_bwd_launches=1,
        determinism_ok=False,
    )
    assert 0.40 <= r_ndet <= 0.50 and not p_ndet and st_ndet == "nondeterministic"

    r_stress, p_stress, st_stress = compute_kernel_reward(
        ast_ok=True, ran_ok=True, fwd_passed=True, bwd_passed=True,
        require_backward=True, triton_fwd_launches=1, triton_bwd_launches=1,
        stress_ok=False,
    )
    assert 0.50 <= r_stress <= 0.58 and not p_stress and st_stress == "stress_fail"

    r_slow, p_slow, _ = compute_kernel_reward(
        ast_ok=True, ran_ok=True, fwd_passed=True, bwd_passed=True,
        require_backward=True, triton_fwd_launches=1, triton_bwd_launches=1,
        speedup_vs_compile=0.75,
    )
    r_spill, p_spill, _ = compute_kernel_reward(
        ast_ok=True, ran_ok=True, fwd_passed=True, bwd_passed=True,
        require_backward=True, triton_fwd_launches=1, triton_bwd_launches=1,
        speedup_vs_compile=1.00, max_reg_spills=16,
    )
    r_match, p_match, _ = compute_kernel_reward(
        ast_ok=True, ran_ok=True, fwd_passed=True, bwd_passed=True,
        require_backward=True, triton_fwd_launches=1, triton_bwd_launches=1,
        speedup_vs_compile=1.00,
    )
    r_fast, p_fast, _ = compute_kernel_reward(
        ast_ok=True, ran_ok=True, fwd_passed=True, bwd_passed=True,
        require_backward=True, triton_fwd_launches=1, triton_bwd_launches=1,
        speedup_vs_compile=2.00, vram_saving_pct=25.0,
    )
    r_fast_cc, p_fast_cc, _ = compute_kernel_reward(
        ast_ok=True, ran_ok=True, fwd_passed=True, bwd_passed=True,
        require_backward=True, triton_fwd_launches=1, triton_bwd_launches=1,
        speedup_vs_compile=2.00, vram_saving_pct=25.0, compile_compatible=True,
    )
    assert p_slow and p_spill and p_match and p_fast and p_fast_cc
    assert r_partial < r_stress < r_slow < r_spill < r_match == 1.0 < r_fast < r_fast_cc
    assert abs(r_fast - 2.65) < 1e-4
    assert abs(r_fast_cc - 2.70) < 1e-4

    # osu! hit judgements, SS/S/A/B/C/D/F grades, and 0.95^(k-1) weighted PP verification
    r_ss, p_ss, _st_ss, bd_ss = compute_osu_kernel_score(
        ast_ok=True, ran_ok=True, fwd_passed=True, bwd_passed=True, require_backward=True,
        triton_fwd_launches=1, triton_bwd_launches=1, fwd_max_abs_err=1e-4, bwd_max_abs_err=1e-4,
        pow2_ok=True, non_pow2_ok=True, strided_ok=True, stress_ok=True,
        speedup_vs_compile=1.80, hbm_roofline_pct=65.0, max_reg_spills=0, tier="L4_model1_sealed",
    )
    assert p_ss and bd_ss.full_combo and bd_ss.grade == "SS" and bd_ss.accuracy == 1.0
    assert bd_ss.hits_300 == 8 and bd_ss.misses == 0 and bd_ss.star_rating == 7.0
    assert abs(bd_ss.raw_pp - r_ss * 7.0) < 1e-3

    # Exact osu! geometric decay weighting: 100 + 0.95*50 + 0.95^2*20
    pp_tot = compute_osu_weighted_pp([20.0, 100.0, 50.0], decay=0.95)
    assert abs(pp_tot - (100.0 + 0.95 * 50.0 + (0.95**2) * 20.0)) < 1e-3


def test_multi_signal_feedback_and_verifier_protocol() -> None:
    v = KernelGymVerifier()
    assert isinstance(v, Verifier)
    task = get_kernel_task("sealed_dyn_short_conv_4tap")
    h100 = GPUHardwareProfile(
        name="NVIDIA H100 80GB HBM3",
        sm_arch="sm_90",
        num_sms=132,
        max_smem_kb=228.0,
        total_vram_gb=80.0,
        peak_bf16_tflops=989.0,
        peak_fp8_tflops=1979.0,
        peak_hbm_gbps=3350.0,
    )
    prompt = format_kernel_prompt(task, h100)
    assert "sm_90" in prompt and "132 SMs" in prompt and "sealed_dyn_short_conv_4tap" in prompt

    # 1. CPU-safe Verifier protocol scoring on invalid output
    traj = Trajectory(prompt_token_ids=(1,), response_token_ids=(2,), metadata={"task": task, "response_text": "no code"})
    rr = v.score(traj)
    assert rr.reward == 0.0 and not rr.passed

    # 2. Localized BOUNDARY/TAIL + per-input backward gradient diagnostic formatting
    parity_res = KernelVerifyResult(
        task_id=task.task_id,
        passed=False,
        reward=0.42,
        stage_reached="parity_fail",
        fwd_passed=True,
        bwd_passed=False,
        pow2_ok=True,
        non_pow2_ok=False,
        strided_ok=True,
        stress_ok=True,
        fwd_max_abs_err=1e-3,
        fwd_rel_l2_err=5e-4,
        fwd_cos_sim=0.9999,
        bwd_max_abs_err=0.82,
        bwd_rel_l2_err=0.14,
        bwd_cos_sim=0.91,
        triton_fwd_launches=1,
        triton_bwd_launches=1,
        bwd_per_input=[
            {"input_idx": 0, "ok": True, "max_abs": 1e-3, "cos": 0.9999},
            {"input_idx": 1, "ok": False, "max_abs": 0.82, "cos": 0.91},
        ],
        worst_error_detail={
            "slot": "bwd[in_1] (non_pow2, scale=1.0)",
            "is_boundary": True,
            "worst_coord": [0, 64, 3, 2],
            "shape": [2, 65, 4, 4],
            "ref_val": 0.412,
            "cand_val": 0.0,
        },
    )
    fb_parity = format_kernel_feedback(parity_res, turn_idx=1, max_turns=4)
    assert "BOUNDARY/TAIL MASK BUG" in fb_parity
    assert "in[0]:PASS" in fb_parity and "in[1]:FAIL" in fb_parity
    assert "pow2=PASS | non_pow2=FAIL" in fb_parity

    # 3. Passed kernel compiler IR + roofline + register spill feedback formatting
    pass_res = KernelVerifyResult(
        task_id=task.task_id,
        passed=True,
        reward=1.45,
        stage_reached="passed",
        fwd_passed=True,
        bwd_passed=True,
        pow2_ok=True,
        non_pow2_ok=True,
        strided_ok=True,
        stress_ok=True,
        fwd_max_abs_err=2e-3,
        fwd_cos_sim=0.9999,
        bwd_max_abs_err=4e-3,
        bwd_cos_sim=0.9998,
        cand_ms=0.42,
        fwd_ms=0.14,
        bwd_ms=0.28,
        eager_ms=1.10,
        compile_ms=0.58,
        speedup_vs_eager=2.62,
        speedup_vs_compile=1.38,
        achieved_hbm_gbps=1120.0,
        hbm_roofline_pct=62.5,
        bottleneck_tag="register_spill_bound",
        cand_peak_mb=48.0,
        compile_peak_mb=96.0,
        vram_saving_pct=50.0,
        max_regs=192,
        max_reg_spills=24,
        max_shared_bytes=16384,
        smem_util_pct=15.8,
        compile_compatible=True,
    )
    fb_pass = format_kernel_feedback(pass_res, turn_idx=2, max_turns=4)
    assert "Compiler IR/PTX: max_regs=192, reg_spills=24" in fb_pass
    assert "Roofline: 1120 GB/s (62.5% HBM peak)" in fb_pass
    assert "eliminate 24 local-memory register spills" in fb_pass
    assert "torch.compile(fullgraph=True)=PASS" in fb_pass


def test_procedural_kernel_fuzzer_integrity() -> None:
    tasks = generate_fuzzed_kernel_tasks(24, seed=2026)
    assert len(tasks) == 24
    ids = [t.task_id for t in tasks]
    assert len(ids) == len(set(ids))
    # Strictly train split and disjoint from curated bank
    curated_ids = {t.task_id for t in KERNEL_TASK_BANK}
    assert curated_ids.isdisjoint(set(ids))
    tiers_seen = {t.tier for t in tasks}
    assert tiers_seen == {"L1_elementwise", "L2_fused_reduction", "L3_sequence_moe_attn"}
    for t in tasks:
        assert t.split == "train"
        tree = ast.parse(t.reference_code)
        fns = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        assert "make_inputs" in fns and "reference_op" in fns
        assert len(t.parity_shapes) >= 2


def test_grpo_k3_kl_clamp_safety() -> None:
    import numpy as np

    from model1.rl.algos.grpo import kl_penalty_k3_np

    kl_extreme = kl_penalty_k3_np(
        np.array([-25.0, -10.0, 0.0, 10.0], dtype=np.float32),
        np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )
    assert np.all(np.isfinite(kl_extreme))
    assert float(kl_extreme.max()) <= 100.0
    assert float(kl_extreme.min()) >= 0.0


