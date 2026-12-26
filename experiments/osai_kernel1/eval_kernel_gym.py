"""Phase-0 KernelGym Multi-Turn Evaluation & Sandbox Self-Test Runner for OSAI-Kernel-1.

Supports:
  1. `--self-test`: Verifies the isolated GPU subprocess verifier end-to-end on real Triton
     kernels (valid fast kernel + deliberate dead-code cheat + deliberate parity bug).
  2. `--ckpt-dir <path>`: Runs multi-turn (1..T) iterative kernel synthesis & profiler-guided
     refinement with `OSAIInkling2GraftedForCausalLM` (e.g., `EXP-0067`) or any standard
     HuggingFace `AutoModelForCausalLM`, logging Pass@1, Pass@T, `fast_p(1.0)`, `fast_p(1.25)`,
     and geometric-mean speedup vs `torch.compile` and eager PyTorch.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from model1.rl.envs.kernel_gym import (
    KernelGymVerifier,
    KernelTaskSpec,
    KernelVerifyResult,
    compute_osu_weighted_pp,
    detect_gpu_hardware_profile,
    format_kernel_feedback,
    format_kernel_prompt,
)
from model1.rl.envs.kernel_tasks import get_kernel_task, list_kernel_tasks
from model1.rl.envs.verifiers import extract_python_code

_SELFTEST_GOOD_SWIGLU = '''
```python
import torch
import triton
import triton.language as tl

@triton.jit
def _swiglu_fwd_k(x_ptr, y_ptr, stride_xm, stride_ym, M, D: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    rd = tl.arange(0, BLOCK_D)
    m = rd < D
    base_x = row.to(tl.int64) * stride_xm
    g = tl.load(x_ptr + base_x + rd, mask=m, other=0.0).to(tl.float32)
    u = tl.load(x_ptr + base_x + D + rd, mask=m, other=0.0).to(tl.float32)
    ag = tl.abs(g * 0.25)
    eg = tl.exp2((-2.0 * 1.4426950408889634) * ag)
    tg = (1.0 - eg) / (1.0 + eg)
    gc = 4.0 * tl.where(g >= 0.0, tg, -tg)
    au = tl.abs(u * 0.04)
    eu = tl.exp2((-2.0 * 1.4426950408889634) * au)
    tu = (1.0 - eu) / (1.0 + eu)
    uc = 25.0 * tl.where(u >= 0.0, tu, -tu)
    out = (gc * tl.sigmoid(g)) * uc
    tl.store(y_ptr + row.to(tl.int64) * stride_ym + rd, out.to(y_ptr.dtype.element_ty), mask=m)

@triton.jit
def _swiglu_bwd_k(x_ptr, dy_ptr, dx_ptr, stride_xm, stride_ym, stride_dxm, M, D: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    rd = tl.arange(0, BLOCK_D)
    m = rd < D
    bx = row.to(tl.int64) * stride_xm
    g = tl.load(x_ptr + bx + rd, mask=m, other=0.0).to(tl.float32)
    u = tl.load(x_ptr + bx + D + rd, mask=m, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row.to(tl.int64) * stride_ym + rd, mask=m, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    ag = tl.abs(g * 0.25)
    eg = tl.exp2((-2.0 * 1.4426950408889634) * ag)
    dg_den = 1.0 + eg
    tg = (1.0 - eg) / dg_den
    gc = 4.0 * tl.where(g >= 0.0, tg, -tg)
    dgc = (4.0 * eg) / (dg_den * dg_den)
    au = tl.abs(u * 0.04)
    eu = tl.exp2((-2.0 * 1.4426950408889634) * au)
    du_den = 1.0 + eu
    tu = (1.0 - eu) / du_den
    uc = 25.0 * tl.where(u >= 0.0, tu, -tu)
    duc = (4.0 * eu) / (du_den * du_den)
    gsig = gc * sig
    du = dy * gsig * duc
    dg = dy * uc * (dgc * sig + gsig * (1.0 - sig))
    bdx = row.to(tl.int64) * stride_dxm
    tl.store(dx_ptr + bdx + rd, dg.to(dx_ptr.dtype.element_ty), mask=m)
    tl.store(dx_ptr + bdx + D + rd, du.to(dx_ptr.dtype.element_ty), mask=m)

class _SoftSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        xc = x if x.stride(-1) == 1 else x.contiguous()
        M, two_d = xc.shape
        D = two_d // 2
        y = torch.empty((M, D), device=xc.device, dtype=xc.dtype)
        bd = triton.next_power_of_2(D)
        _swiglu_fwd_k[(M,)](xc, y, xc.stride(0), y.stride(0), M, D=D, BLOCK_D=bd, num_warps=4)
        ctx.save_for_backward(xc)
        return y

    @staticmethod
    def backward(ctx, dy):
        (xc,) = ctx.saved_tensors
        dyc = dy if dy.stride(-1) == 1 else dy.contiguous()
        M, two_d = xc.shape
        D = two_d // 2
        dx = torch.empty((M, two_d), device=xc.device, dtype=xc.dtype)
        bd = triton.next_power_of_2(D)
        _swiglu_bwd_k[(M,)](xc, dyc, dx, xc.stride(0), dyc.stride(0), dx.stride(0), M, D=D, BLOCK_D=bd, num_warps=4)
        return dx

def triton_op(x):
    return _SoftSwiGLU.apply(x)
```
'''

_SELFTEST_DEAD_STUB = '''
```python
import torch
import triton
import triton.language as tl

@triton.jit
def _unused_kernel(p):
    pid = tl.program_id(0)
    _ = pid

def triton_op(x):
    if False:
        _unused_kernel[(1,)](x)
    g, u = x.chunk(2, dim=-1)
    return (4.0 * torch.tanh(g.float() / 4.0) * torch.sigmoid(g.float()) * 25.0 * torch.tanh(u.float() / 25.0)).to(x.dtype)
```
'''


_SELFTEST_BOUNDARY_BUG = '''
```python
import torch
import triton
import triton.language as tl

@triton.jit
def _buggy_mask_k(x_ptr, y_ptr, stride_xm, stride_ym, M, D: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    rd = tl.arange(0, BLOCK_D)
    # Deliberate off-by-one tail bug: drops the last 4 elements on every row!
    m = rd < (D - 4)
    bx = row.to(tl.int64) * stride_xm
    g = tl.load(x_ptr + bx + rd, mask=m, other=0.0).to(tl.float32)
    u = tl.load(x_ptr + bx + D + rd, mask=m, other=0.0).to(tl.float32)
    ag = tl.abs(g * 0.25)
    eg = tl.exp2((-2.0 * 1.4426950408889634) * ag)
    gc = 4.0 * tl.where(g >= 0.0, (1.0 - eg) / (1.0 + eg), -(1.0 - eg) / (1.0 + eg))
    au = tl.abs(u * 0.04)
    eu = tl.exp2((-2.0 * 1.4426950408889634) * au)
    uc = 25.0 * tl.where(u >= 0.0, (1.0 - eu) / (1.0 + eu), -(1.0 - eu) / (1.0 + eu))
    out = (gc * tl.sigmoid(g)) * uc
    tl.store(y_ptr + row.to(tl.int64) * stride_ym + rd, out.to(y_ptr.dtype.element_ty), mask=m)

def triton_op(x):
    xc = x if x.stride(-1) == 1 else x.contiguous()
    M, two_d = xc.shape
    D = two_d // 2
    y = torch.zeros((M, D), device=xc.device, dtype=xc.dtype)
    _buggy_mask_k[(M,)](xc, y, xc.stride(0), y.stride(0), M, D=D, BLOCK_D=triton.next_power_of_2(D))
    return y
```
'''


def run_sandbox_self_test(verifier: KernelGymVerifier) -> dict[str, Any]:
    """Run live GPU self-test verifying pass, anti-cheat launch detection, compiler IR, and boundary bug attribution."""
    hw = detect_gpu_hardware_profile()
    task = get_kernel_task("l1_softcapped_swiglu")
    print(f"=== KernelGym 8-Channel Sandbox Self-Test | {hw.prompt_header()} ===", flush=True)

    res_good = verifier.verify_code(task, _SELFTEST_GOOD_SWIGLU)
    print(
        f"  [GOOD KERNEL ] passed={res_good.passed} reward={res_good.reward:.3f} stage={res_good.stage_reached} "
        f"cand={res_good.cand_ms:.3f}ms (fwd={res_good.fwd_ms:.3f}, bwd={res_good.bwd_ms:.3f}) "
        f"vs compile={res_good.compile_ms:.3f}ms ({res_good.speedup_vs_compile:.2f}x) "
        f"vs eager={res_good.eager_ms:.3f}ms ({res_good.speedup_vs_eager:.2f}x) | "
        f"HBM={res_good.achieved_hbm_gbps:.0f}GB/s ({res_good.hbm_roofline_pct:.1f}%) "
        f"regs={res_good.max_regs} spills={res_good.max_reg_spills} tag={res_good.bottleneck_tag}",
        flush=True,
    )
    res_cheat = verifier.verify_code(task, _SELFTEST_DEAD_STUB)
    print(
        f"  [DEAD STUB   ] passed={res_cheat.passed} reward={res_cheat.reward:.3f} stage={res_cheat.stage_reached} "
        f"launches=({res_cheat.triton_fwd_launches},{res_cheat.triton_bwd_launches})",
        flush=True,
    )
    res_bug = verifier.verify_code(task, _SELFTEST_BOUNDARY_BUG)
    print(
        f"  [BOUNDARY BUG] passed={res_bug.passed} reward={res_bug.reward:.3f} stage={res_bug.stage_reached} "
        f"is_boundary={res_bug.worst_error_detail.get('is_boundary')} coord={res_bug.worst_error_detail.get('worst_coord')}",
        flush=True,
    )
    ok = bool(
        res_good.passed
        and not res_cheat.passed
        and res_cheat.stage_reached == "launch_cheat"
        and not res_bug.passed
        and res_bug.worst_error_detail.get("is_boundary") is True
    )
    return {
        "self_test_ok": ok,
        "hardware": hw.__dict__,
        "good": res_good.to_dict(),
        "cheat": res_cheat.to_dict(),
        "boundary_bug": res_bug.to_dict(),
    }


def _summarize_results(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(episodes))
    pass_t1 = sum(1 for e in episodes if e["turns"] and e["turns"][0]["passed"])
    pass_any = sum(1 for e in episodes if e["best"]["passed"])
    compiled_any = sum(
        1 for e in episodes if str(e["best"].get("stage_reached", "")) in ("parity_fail", "passed", "determinism_fail", "mutation_fail")
    )
    fast_10 = sum(1 for e in episodes if e["best"]["passed"] and e["best"]["speedup_vs_compile"] >= 1.0)
    fast_125 = sum(1 for e in episodes if e["best"]["passed"] and e["best"]["speedup_vs_compile"] >= 1.25)
    spds = [e["best"]["speedup_vs_compile"] for e in episodes if e["best"]["passed"] and e["best"]["speedup_vs_compile"] > 0]
    gmean_spd = math.exp(sum(math.log(s) for s in spds) / len(spds)) if spds else 0.0
    mean_reward = sum(float(e["best"]["reward"]) for e in episodes) / n
    mean_acc = sum(float(e["best"].get("osu_accuracy", 0.0)) for e in episodes) / n
    raw_pps = [float(e["best"].get("osu_raw_pp", 0.0)) for e in episodes]
    total_pp = compute_osu_weighted_pp(raw_pps, decay=0.95)
    grades: dict[str, int] = {g: 0 for g in ("SS", "S", "A", "B", "C", "D", "F")}
    for e in episodes:
        gr = str(e["best"].get("osu_grade", "F"))
        grades[gr] = grades.get(gr, 0) + 1
    return {
        "n_tasks": len(episodes),
        "compiled_and_launched_rate": round(compiled_any / n, 4),
        "pass_at_turn1": round(pass_t1 / n, 4),
        "pass_at_best": round(pass_any / n, 4),
        "fast_p_1_0x": round(fast_10 / n, 4),
        "fast_p_1_25x": round(fast_125 / n, 4),
        "gmean_speedup_vs_compile_passing": round(gmean_spd, 4),
        "mean_best_reward": round(mean_reward, 4),
        "mean_osu_accuracy": round(mean_acc, 4),
        "osu_weighted_total_pp": total_pp,
        "osu_grade_counts": grades,
    }


def _load_generator(ckpt_dir: Path, *, is_inkling2_graft: bool, device: str) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(ckpt_dir)
    if is_inkling2_graft or (ckpt_dir / "graft_config.json").exists():
        from experiments.inkling2_graft.modeling_osai_inkling2_graft import (
            OSAIInkling2GraftedForCausalLM,
        )

        model = OSAIInkling2GraftedForCausalLM.load_grafted_checkpoint(
            ckpt_dir, device=device, experts_implementation="grouped_mm"
        )
        model.eval()
        return model, tok
    model = AutoModelForCausalLM.from_pretrained(ckpt_dir, torch_dtype=torch.bfloat16).to(device)
    model.eval()
    return model, tok


def _generate_reply(
    model: Any,
    tok: Any,
    prompt: str,
    *,
    max_new_tokens: int,
    temperature: float,
    device: str,
) -> str:
    import torch

    if hasattr(model, "generate_cached_batch"):
        eos = int(tok.eos_token_id if tok.eos_token_id is not None else 199999)
        prefix_ids = [int(x) for x in tok.encode(prompt, add_special_tokens=True)]
        gen_ids = model.generate_cached_batch(
            prefix_ids,
            batch_size=1,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=0.95,
            eos_token_id=eos,
            tok=tok,
            stop_after_code_block=True,
        )[0]
        return str(tok.decode(gen_ids, skip_special_tokens=True))
    if hasattr(model, "generate_greedy") and temperature <= 0.0:
        return str(model.generate_greedy(tok, prompt, max_new_tokens=max_new_tokens))
    if hasattr(model, "forward_hidden") and hasattr(model, "base"):
        from experiments.osai_kernel1.train_kernel_grpo import _generate_turn_tokens

        prefix_ids = [int(x) for x in tok.encode(prompt, add_special_tokens=True)]
        gen_ids = _generate_turn_tokens(
            model,
            tok,
            prefix_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=0.95,
            device=device,
        )
        return str(tok.decode(gen_ids, skip_special_tokens=True))
    inputs = tok(prompt, return_tensors="pt").to(device)
    in_len = int(inputs["input_ids"].shape[1])
    with torch.no_grad():
        gen = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0.0,
            temperature=max(temperature, 1e-5) if temperature > 0.0 else None,
            top_p=0.95 if temperature > 0.0 else None,
            pad_token_id=tok.eos_token_id,
        )
    return str(tok.decode(gen[0, in_len:], skip_special_tokens=True))


def _generate_replies(
    model: Any,
    tok: Any,
    prompt: str,
    *,
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
    device: str,
) -> list[str]:
    if batch_size > 1 and hasattr(model, "generate_cached_batch"):
        eos = int(tok.eos_token_id if tok.eos_token_id is not None else 199999)
        prefix_ids = [int(x) for x in tok.encode(prompt, add_special_tokens=True)]
        gens = model.generate_cached_batch(
            prefix_ids,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            temperature=max(temperature, 0.6) if temperature <= 0.0 else temperature,
            top_p=0.95,
            eos_token_id=eos,
            tok=tok,
            stop_after_code_block=True,
        )
        return [str(tok.decode(g, skip_special_tokens=True)) for g in gens]
    return [
        _generate_reply(
            model,
            tok,
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            device=device,
        )
        for _ in range(max(1, batch_size))
    ]


def evaluate_model_on_split(
    *,
    ckpt_dir: Path,
    split: str,
    max_turns: int,
    max_new_tokens: int,
    temperature: float,
    timeout_sec: float,
    cache_dir: Path,
    out_json: Path,
    is_inkling2_graft: bool = False,
    check_compile_compat: bool = False,
    one_shot: bool = True,
    pass_k: int = 1,
    harvest_dir: Path | None = None,
) -> dict[str, Any]:
    hw = detect_gpu_hardware_profile()
    verifier = KernelGymVerifier(
        timeout_sec=timeout_sec,
        cache_dir=cache_dir,
        hardware_profile=hw,
        check_compile_compat=check_compile_compat,
    )
    tasks: tuple[KernelTaskSpec, ...] = list_kernel_tasks(split=split)
    model, tok = _load_generator(ckpt_dir, is_inkling2_graft=is_inkling2_graft, device="cuda")

    episodes: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=min(4, max(1, pass_k))) as pool:
        for idx, task in enumerate(tasks, start=1):
            prompt = format_kernel_prompt(task, hw, include_one_shot_example=one_shot)
            transcript = prompt
            turn_results: list[dict[str, Any]] = []
            best_res: KernelVerifyResult | None = None

            for turn in range(1, max_turns + 1):
                cur_k = pass_k if turn == 1 else 1
                replies = _generate_replies(
                    model,
                    tok,
                    transcript,
                    batch_size=cur_k,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    device="cuda",
                )
                futs = [pool.submit(verifier.verify_code, task, r) for r in replies]
                cand_results = [f.result() for f in futs]
                best_i = max(range(len(cand_results)), key=lambda i: (cand_results[i].reward, cand_results[i].osu_accuracy))
                reply = replies[best_i]
                res = cand_results[best_i]
                if harvest_dir is not None:
                    for cr, rp in zip(cand_results, replies, strict=True):
                        if cr.passed and cr.speedup_vs_compile >= 1.0:
                            harvest_dir.mkdir(parents=True, exist_ok=True)
                            tag = f"{task.task_id}_spd{cr.speedup_vs_compile:.2f}x_{cr.osu_grade}.py"
                            (harvest_dir / tag).write_text(
                                f"# task={task.task_id} split={split} Grade={cr.osu_grade} "
                                f"spd_compile={cr.speedup_vs_compile:.3f}x spd_eager={cr.speedup_vs_eager:.3f}x\n"
                                + extract_python_code(rp)
                                + "\n",
                                encoding="utf-8",
                            )
                rec_turn: dict[str, Any] = {"turn": turn, **res.to_dict()}
                if cur_k > 1:
                    rec_turn["k_grades"] = [c.osu_grade for c in cand_results]
                    rec_turn["k_stages"] = [c.stage_reached for c in cand_results]
                    rec_turn["k_rewards"] = [round(c.reward, 4) for c in cand_results]
                turn_results.append(rec_turn)
                if best_res is None or res.reward > best_res.reward:
                    best_res = res
                fb = format_kernel_feedback(res, turn_idx=turn, max_turns=max_turns)
                transcript = f"{transcript}\n{reply}\n\n{fb}\n"
                extra = f" k={cur_k} grades={','.join(c.osu_grade for c in cand_results)}" if cur_k > 1 else ""
                print(
                    f"  [{idx:2d}/{len(tasks)} {task.task_id:28s} T{turn}] Grade={res.osu_grade:2s} "
                    f"acc={res.osu_accuracy * 100:5.1f}% stage={res.stage_reached:13s} "
                    f"r={res.reward:.3f} pp={res.osu_raw_pp:5.2f} spd_c={res.speedup_vs_compile:.2f}x{extra}",
                    flush=True,
                )
                if res.passed and res.osu_grade == "SS":
                    break

            assert best_res is not None
            episodes.append({"task_id": task.task_id, "tier": task.tier, "best": best_res.to_dict(), "turns": turn_results})
            # Incremental checkpoint after every task so timeouts never lose completed results
            partial_report = {
                "ckpt_dir": str(ckpt_dir),
                "split": split,
                "max_turns": max_turns,
                "pass_k": pass_k,
                "temperature": temperature,
                "wall_sec": round(time.perf_counter() - t0, 2),
                "hardware": hw.__dict__,
                "summary": _summarize_results(episodes),
                "episodes": episodes,
            }
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(partial_report, indent=2), encoding="utf-8")

    summary = _summarize_results(episodes)
    report = {
        "ckpt_dir": str(ckpt_dir),
        "split": split,
        "max_turns": max_turns,
        "pass_k": pass_k,
        "temperature": temperature,
        "wall_sec": round(time.perf_counter() - t0, 2),
        "hardware": hw.__dict__,
        "summary": summary,
        "episodes": episodes,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== KERNELGYM EVAL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="OSAI-Kernel-1 Phase-0 KernelGym Evaluation Runner")
    ap.add_argument("--self-test", action="store_true", help="Run isolated GPU sandbox self-test on reference Triton kernel")
    ap.add_argument("--ckpt-dir", type=Path, default=None)
    ap.add_argument("--inkling2-graft", action="store_true")
    ap.add_argument("--split", choices=("train", "val", "sealed_model1"), default="val")
    ap.add_argument("--max-turns", type=int, default=3)
    ap.add_argument("--pass-k", type=int, default=1, help="Batched Turn-1 Pass@k candidates (same decode latency up to k=8!)")
    ap.add_argument("--max-new-tokens", type=int, default=1536)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--timeout-sec", type=float, default=45.0)
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/osai_kernel_gym_cache"))
    ap.add_argument("--out-json", type=Path, default=Path("/tmp/kernel_gym_eval.json"))
    ap.add_argument("--harvest-dir", type=Path, default=None, help="Optional dir to save passing >=1.0x kernels")
    ap.add_argument("--check-compile-compat", action="store_true", help="Also probe torch.compile(fullgraph=True) composability")
    ap.add_argument("--no-one-shot", action="store_true", help="Disable 1-shot Triton format example in prompt")
    args = ap.parse_args()

    if args.self_test:
        verifier = KernelGymVerifier(
            timeout_sec=args.timeout_sec,
            cache_dir=args.cache_dir,
            check_compile_compat=args.check_compile_compat,
        )
        out = run_sandbox_self_test(verifier)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
        raise SystemExit(0 if out["self_test_ok"] else 1)

    if args.ckpt_dir is None:
        ap.error("Provide --ckpt-dir or --self-test")

    evaluate_model_on_split(
        ckpt_dir=args.ckpt_dir,
        split=args.split,
        max_turns=args.max_turns,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        timeout_sec=args.timeout_sec,
        cache_dir=args.cache_dir,
        out_json=args.out_json,
        is_inkling2_graft=args.inkling2_graft,
        check_compile_compat=args.check_compile_compat,
        one_shot=not args.no_one_shot,
        pass_k=args.pass_k,
        harvest_dir=args.harvest_dir,
    )


if __name__ == "__main__":
    main()
