"""AlphaEvolve-Style Evolutionary Profiler-Guided KernelSearch for OSAI-Kernel-1.

Turns batched test-time compute (either via the remote Blackhole ``p150a`` OpenAI API or a local
H200/GPU checkpoint) + parallel ``KernelGymVerifier`` hardware feedback into a self-improving
superhuman kernel discovery loop:

1. **Generation 0 (Explore):** Sample ``beam_width`` diverse candidates in a single batched call
   and verify all of them in parallel on real CUDA silicon.
2. **Generation 1..G-1 (Adaptive Repair & Superhuman Speedup Evolution):**
   - Before any kernel passes: mutate top-``elites`` failing candidates using localized
     ``BOUNDARY/INTERIOR`` parity & backward ``.grad`` diagnostics.
   - Once ``>= 1`` kernel passes: switch to **Superhuman Speedup Mode**, feeding exact split
     ``fwd_ms``/``bwd_ms``, ``speedup_vs_compile``, achieved HBM roofline %, register/spill counts,
     shared-memory %, bottleneck-specific optimization directives, and optional 2-parent crossover
     (combining e.g. faster forward + faster backward strategies).
3. **Closed-Loop RLVR Distillation Export:** Streams ``rft_winners.jsonl``,
   ``multiturn_comebacks.jsonl`` (BOTH fail->pass repairs AND slow->fast speedup upgrades!),
   ``dpo_pairs.jsonl``, ``harvested_kernels/``, and ``search_summary.json`` in exact
   ``train_async_rlvr.py`` format.

CPU-safe: zero top-level ``torch`` imports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from experiments.osai_kernel1.api_exam_runner import (
    DryRunMockVerifier,
    TaskVerifier,
    post_completions,
    resolve_hardware_profile,
    sample_exam_tasks,
)
from model1.rl.envs.kernel_gym import (
    GPUHardwareProfile,
    KernelGymVerifier,
    KernelTaskSpec,
    KernelVerifyResult,
    compute_osu_weighted_pp,
    format_kernel_feedback,
    format_kernel_prompt,
)
from model1.rl.envs.verifiers import extract_python_code


class BatchGenerator(Protocol):
    """Minimal protocol for batched text generation (OpenAI API, local GPU ckpt, or CPU mock)."""

    def generate(
        self,
        prompts: list[str],
        *,
        n_per_prompt: int,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> list[list[str]]: ...


class OpenAIBatchGenerator:
    """Calls ``serve_openai.py`` on Blackhole ``p150a`` over HTTP (zero local GPU VRAM)."""

    def __init__(self, api_base: str, model: str = "osai-kernel-1", timeout_sec: float = 480.0) -> None:
        self.api_base = api_base
        self.model = model
        self.timeout_sec = timeout_sec
        self.total_completion_tokens = 0
        self.total_decode_ms = 0.0

    def generate(
        self,
        prompts: list[str],
        *,
        n_per_prompt: int,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> list[list[str]]:
        if not prompts:
            return []
        expanded: list[str] = []
        for p in prompts:
            expanded.extend([p] * max(1, n_per_prompt))
        payload: str | list[str] = prompts[0] if len(prompts) == 1 else expanded
        req_n = max(1, n_per_prompt) if len(prompts) == 1 else 1
        texts, usage, timings = post_completions(
            api_base=self.api_base,
            model=self.model,
            prompt=payload,
            n=req_n,
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=["__STOP_AFTER_CODE_BLOCK__"],
            timeout_sec=self.timeout_sec,
        )
        self.total_completion_tokens += int(usage.get("completion_tokens", 0))
        self.total_decode_ms += float(timings.get("decode_ms", 0.0))
        out: list[list[str]] = []
        k = max(1, n_per_prompt)
        for i in range(len(prompts)):
            chunk = texts[i * k : (i + 1) * k]
            while len(chunk) < k:
                chunk.append("")
            out.append(chunk)
        return out


class LocalCheckpointBatchGenerator:
    """Uses local ``OSAIInkling2GraftedForCausalLM`` / HF checkpoint on H200/GPU."""

    def __init__(self, ckpt_dir: Path, device: str = "cuda") -> None:
        from experiments.osai_kernel1.eval_kernel_gym import _load_generator

        self.model, self.tok = _load_generator(ckpt_dir, is_inkling2_graft=True, device=device)
        self.device = device
        self.total_completion_tokens = 0
        self.total_decode_ms = 0.0

    def generate(
        self,
        prompts: list[str],
        *,
        n_per_prompt: int,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> list[list[str]]:
        from experiments.osai_kernel1.eval_kernel_gym import _generate_replies

        out: list[list[str]] = []
        for p in prompts:
            t0 = time.perf_counter()
            replies = _generate_replies(
                self.model,
                self.tok,
                p,
                batch_size=max(1, n_per_prompt),
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                device=self.device,
            )
            self.total_decode_ms += (time.perf_counter() - t0) * 1000.0
            for r in replies:
                self.total_completion_tokens += len(self.tok.encode(r, add_special_tokens=False))
            out.append(replies)
        return out


@dataclass
class CandidateNode:
    """One verified candidate kernel in the evolutionary archive."""

    node_id: int
    generation: int
    parent_id: int | None
    prompt: str
    reply: str
    code: str
    code_hash: str
    result: KernelVerifyResult
    mode: str  # "explore" | "repair" | "optimize" | "crossover"
    lineage_segments: list[list[Any]] = field(default_factory=list)


def _code_fingerprint(text: str) -> str:
    code = extract_python_code(text) or text
    norm = "\n".join(line.rstrip() for line in code.strip().splitlines() if line.strip())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def rank_candidate_key(node: CandidateNode) -> tuple[int, float, float, float, int]:
    """Lexicographic Pareto rank: passing > speedup_vs_compile > reward > osu_acc > low spills."""
    r = node.result
    return (
        1 if r.passed else 0,
        float(r.speedup_vs_compile) if r.passed else 0.0,
        float(r.reward),
        float(r.osu_accuracy),
        -int(r.max_reg_spills),
    )


def bottleneck_optimization_playbook(res: KernelVerifyResult, hw: GPUHardwareProfile) -> str:
    """Produce targeted, architecture-specific Triton optimization directives from telemetry."""
    tag = (res.bottleneck_tag or "").strip().lower()
    tips: list[str] = []

    if res.max_reg_spills > 0 or tag == "register_spill_bound":
        tips.append(
            f"CRITICAL REGISTER SPILLS ({res.max_reg_spills} spills, {res.max_regs} regs): "
            "Shrink BLOCK_M/BLOCK_N/BLOCK_D, avoid holding multiple FP32 intermediate tiles live simultaneously, "
            "recompute cheap activations during backward instead of caching, and tune num_warps=4 or 8."
        )
    if tag == "backward_dominated" or (res.bwd_ms > 0 and res.fwd_ms > 0 and res.bwd_ms > 2.2 * res.fwd_ms):
        tips.append(
            f"BACKWARD-DOMINATED ({res.bwd_ms:.3f}ms bwd vs {res.fwd_ms:.3f}ms fwd): "
            "Fuse dx/dw gradient computation, eliminate tl.atomic_add contention using split-K partial buffers "
            "reduced in a lightweight epilogue, and ensure coalesced contiguous stride-1 gradient stores."
        )
    if tag in ("underutilized_hbm", "memory_bandwidth_bound") or res.hbm_roofline_pct < 55.0:
        tips.append(
            f"HBM BANDWIDTH HEADROOM ({res.achieved_hbm_gbps:.0f} GB/s = {res.hbm_roofline_pct:.1f}% of "
            f"{hw.peak_hbm_gbps:.0f} GB/s peak across {hw.num_sms} SMs): "
            "Add @triton.autotune over BLOCK sizes, num_warps in (4, 8), and num_stages in (2, 3, 4); "
            "process multiple rows per CTA or use a persistent grid sized to num_sms; maximize 128-bit coalesced "
            "loads with eviction_policy='evict_first' on streaming tensors and fuse all pointwise ops."
        )
    if tag == "launch_overhead_bound":
        tips.append(
            "LAUNCH-OVERHEAD BOUND: Fuse multiple Triton launches into a single persistent or multi-output kernel, "
            "avoid host .item() synchronizations, and avoid unnecessary .contiguous() copies when strides allow direct indexing."
        )
    if tag == "compute_or_tiling_bound" or not tips:
        tips.append(
            f"COMPUTE / TILING OPTIMIZATION ({res.cand_ms:.3f}ms vs torch.compile {res.compile_ms:.3f}ms): "
            "Add @triton.autotune over tile shapes & num_warps/num_stages, replace exp/tanh with fast tl.exp2 "
            "identities where numerically safe in FP32, fuse epilogue/activation math, and maximize L2 tile reuse."
        )
    return "\n".join(f"- {t}" for t in tips)


def build_speedup_evolution_prompt(
    *,
    task: KernelTaskSpec,
    hw: GPUHardwareProfile,
    primary: CandidateNode,
    partner: CandidateNode | None,
    generation: int,
    target_speedup: float,
    one_shot: bool = False,
) -> str:
    """Construct a profiler-guided speedup optimization / crossover prompt from passing elites."""
    base = format_kernel_prompt(task, hw, include_one_shot_example=one_shot)
    r = primary.result
    playbook = bottleneck_optimization_playbook(r, hw)

    partner_section = ""
    if partner is not None and partner.code_hash != primary.code_hash:
        pr = partner.result
        partner_section = (
            f"\n\n### Second Verified Elite Strategy (for Crossover)\n"
            f"- Candidate B metrics: cand={pr.cand_ms:.3f}ms (fwd={pr.fwd_ms:.3f}ms, bwd={pr.bwd_ms:.3f}ms), "
            f"speedup_vs_compile={pr.speedup_vs_compile:.2f}x, HBM={pr.achieved_hbm_gbps:.0f}GB/s "
            f"({pr.hbm_roofline_pct:.1f}%), regs={pr.max_regs}, spills={pr.max_reg_spills}.\n"
            f"Combine the strongest structural/tiling ideas from both kernels (e.g., faster forward + faster backward):\n"
            f"```python\n{partner.code.strip()}\n```"
        )

    return (
        f"{base}\n\n"
        f"### Evolutionary Optimization Generation {generation} (Target: >= {target_speedup:.2f}x vs torch.compile)\n"
        f"You already have a **100% VERIFIED PASSING** Triton implementation below, but we want a "
        f"**STRICTLY FASTER, SUPERHUMAN** version that preserves exact forward+backward parity across all shapes "
        f"(pow2, non-pow2, strided, stress, determinism, zero input mutation).\n\n"
        f"### Current Best Verified Kernel Telemetry ({hw.name}, {hw.sm_arch})\n"
        f"- Total time: {r.cand_ms:.3f}ms (fwd={r.fwd_ms:.3f}ms, bwd={r.bwd_ms:.3f}ms) vs "
        f"torch.compile={r.compile_ms:.3f}ms ({r.speedup_vs_compile:.2f}x) | eager={r.eager_ms:.3f}ms ({r.speedup_vs_eager:.2f}x)\n"
        f"- Roofline: {r.achieved_hbm_gbps:.0f} GB/s ({r.hbm_roofline_pct:.1f}% HBM peak) | "
        f"Compiler IR: regs={r.max_regs}, spills={r.max_reg_spills}, smem={r.max_shared_bytes}B ({r.smem_util_pct:.1f}%)\n"
        f"- Bottleneck diagnosis: `{r.bottleneck_tag}` | Grade={r.osu_grade} | osu_pp={r.osu_raw_pp:.1f}\n\n"
        f"### Targeted Optimization Directives\n{playbook}\n\n"
        f"### Current Best Verified Kernel Code\n```python\n{primary.code.strip()}\n```"
        f"{partner_section}\n\n"
        f"Reason briefly in `<think>...</think>` about the exact hardware bottleneck and tiling/fusion change, "
        f"then emit the complete, standalone faster Triton module inside a single ```python ... ``` block.\n"
    )


def build_repair_mutation_prompt(
    *,
    task: KernelTaskSpec,
    hw: GPUHardwareProfile,
    parent: CandidateNode,
    generation: int,
    max_generations: int,
    one_shot: bool = False,
) -> str:
    """Construct a localized KernelGym repair prompt from a failing elite."""
    base = format_kernel_prompt(task, hw, include_one_shot_example=one_shot)
    fb = format_kernel_feedback(parent.result, turn_idx=generation, max_turns=max_generations)
    return f"{base}\n{parent.reply}\n\n{fb}\n"


def _append_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    with path.open("a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
        fh.flush()


def _select_diverse_elites(nodes: list[CandidateNode], k: int, *, passing_only: bool) -> list[CandidateNode]:
    pool = [n for n in nodes if (n.result.passed if passing_only else True)]
    ranked = sorted(pool, key=rank_candidate_key, reverse=True)
    chosen: list[CandidateNode] = []
    seen_hashes: set[str] = set()
    for n in ranked:
        if n.code_hash in seen_hashes:
            continue
        seen_hashes.add(n.code_hash)
        chosen.append(n)
        if len(chosen) >= max(1, k):
            break
    return chosen


def run_evolutionary_search(
    *,
    generator: BatchGenerator,
    verifier: TaskVerifier,
    tasks: list[KernelTaskSpec],
    hw: GPUHardwareProfile,
    out_dir: Path,
    split: str = "train",
    generations: int = 3,
    beam_width: int = 8,
    elites: int = 2,
    max_new_tokens: int = 1280,
    temperature: float = 0.75,
    top_p: float = 0.95,
    target_speedup: float = 1.50,
    min_speedup_upgrade_ratio: float = 1.08,
    min_dpo_margin: float = 0.10,
    verify_workers: int = 3,
    one_shot: bool = False,
) -> dict[str, Any]:
    """Run evolutionary profiler-guided KernelSearch across ``tasks`` and export RLVR data."""
    out_dir.mkdir(parents=True, exist_ok=True)
    p_winners = out_dir / "rft_winners.jsonl"
    p_comebacks = out_dir / "multiturn_comebacks.jsonl"
    p_dpo = out_dir / "dpo_pairs.jsonl"
    p_all = out_dir / "all_search_nodes.jsonl"
    p_summary = out_dir / "search_summary.json"
    harvest_dir = out_dir / "harvested_kernels"

    t0 = time.perf_counter()
    task_reports: list[dict[str, Any]] = []
    total_winners = 0
    total_comebacks = 0
    total_speedup_upgrades = 0
    total_dpo = 0
    total_harvested = 0
    node_counter = 0

    with ThreadPoolExecutor(max_workers=max(1, verify_workers)) as pool:
        for t_idx, task in enumerate(tasks, start=1):
            base_prompt = format_kernel_prompt(task, hw, include_one_shot_example=one_shot)
            archive: list[CandidateNode] = []
            gen_best_spd: list[float] = []
            gen_best_reward: list[float] = []

            for gen in range(max(1, generations)):
                # Check early-stop target before launching next generation
                passing_now = _select_diverse_elites(archive, k=elites, passing_only=True)
                if (
                    gen > 0
                    and target_speedup > 0.0
                    and passing_now
                    and passing_now[0].result.speedup_vs_compile >= target_speedup
                ):
                    break

                prompts_this_gen: list[str] = []
                parents_this_gen: list[CandidateNode | None] = []
                modes_this_gen: list[str] = []

                if gen == 0:
                    prompts_this_gen = [base_prompt]
                    parents_this_gen = [None]
                    modes_this_gen = ["explore"]
                    n_per_prompt = max(1, beam_width)
                elif passing_now:
                    # SUPERHUMAN SPEEDUP EVOLUTION MODE
                    n_parents = min(len(passing_now), max(1, elites))
                    n_per_prompt = max(1, math.ceil(beam_width / n_parents))
                    for pi in range(n_parents):
                        prim = passing_now[pi]
                        part = passing_now[1 - pi] if len(passing_now) >= 2 else None
                        prompts_this_gen.append(
                            build_speedup_evolution_prompt(
                                task=task,
                                hw=hw,
                                primary=prim,
                                partner=part,
                                generation=gen,
                                target_speedup=target_speedup,
                                one_shot=one_shot,
                            )
                        )
                        parents_this_gen.append(prim)
                        modes_this_gen.append("crossover" if part is not None else "optimize")
                else:
                    # REPAIR MUTATION MODE
                    fail_elites = _select_diverse_elites(archive, k=elites, passing_only=False)
                    n_parents = max(1, len(fail_elites))
                    n_per_prompt = max(1, math.ceil(beam_width / n_parents))
                    for parent_node in fail_elites:
                        prompts_this_gen.append(
                            build_repair_mutation_prompt(
                                task=task,
                                hw=hw,
                                parent=parent_node,
                                generation=gen,
                                max_generations=generations,
                                one_shot=one_shot,
                            )
                        )
                        parents_this_gen.append(parent_node)
                        modes_this_gen.append("repair")

                cur_temp = temperature if gen == 0 else max(0.55, temperature - 0.05 * gen)
                batched_replies = generator.generate(
                    prompts_this_gen,
                    n_per_prompt=n_per_prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=cur_temp,
                    top_p=top_p,
                )

                # Flatten and verify all children in parallel on KernelGym
                pending: list[tuple[str, CandidateNode | None, str, str]] = []
                for p_txt, p_node, mode_str, rep_list in zip(
                    prompts_this_gen, parents_this_gen, modes_this_gen, batched_replies, strict=True
                ):
                    for rep in rep_list:
                        pending.append((p_txt, p_node, mode_str, rep))

                futs = [pool.submit(verifier.verify_code, task, rep) for _, _, _, rep in pending]
                gen_nodes: list[CandidateNode] = []
                for (p_txt, p_node, mode_str, rep), fut in zip(pending, futs, strict=True):
                    res = fut.result()
                    node_counter += 1
                    code = extract_python_code(rep) or rep
                    segs = [[p_txt, False], [rep, True]]
                    node = CandidateNode(
                        node_id=node_counter,
                        generation=gen,
                        parent_id=p_node.node_id if p_node is not None else None,
                        prompt=p_txt,
                        reply=rep,
                        code=code,
                        code_hash=_code_fingerprint(rep),
                        result=res,
                        mode=mode_str,
                        lineage_segments=segs,
                    )
                    gen_nodes.append(node)
                    archive.append(node)

                # Track per-generation progress
                best_so_far = max(archive, key=rank_candidate_key)
                gen_best_spd.append(round(best_so_far.result.speedup_vs_compile if best_so_far.result.passed else 0.0, 4))
                gen_best_reward.append(round(best_so_far.result.reward, 4))

                # Extract same-prompt DPO pairs within this generation (both winner>loser AND fast>slow!)
                dpo_batch: list[dict[str, Any]] = []
                by_prompt: dict[str, list[CandidateNode]] = {}
                for gn in gen_nodes:
                    by_prompt.setdefault(gn.prompt, []).append(gn)
                for p_key, grp in by_prompt.items():
                    if len(grp) < 2:
                        continue
                    ranked_g = sorted(grp, key=rank_candidate_key, reverse=True)
                    top = ranked_g[0]
                    if top.result.reward < 0.04:
                        continue
                    seen_rej: set[str] = set()
                    for cand in ranked_g[1:]:
                        if cand.code_hash == top.code_hash or cand.code_hash in seen_rej:
                            continue
                        margin = round(top.result.reward - cand.result.reward, 4)
                        is_speedup_pair = (
                            top.result.passed
                            and cand.result.passed
                            and top.result.speedup_vs_compile
                            >= cand.result.speedup_vs_compile * min_speedup_upgrade_ratio
                        )
                        if margin < min_dpo_margin and not is_speedup_pair:
                            continue
                        seen_rej.add(cand.code_hash)
                        dpo_batch.append(
                            {
                                "task_id": task.task_id,
                                "tier": task.tier,
                                "split": split,
                                "generation": gen,
                                "mode": top.mode,
                                "prompt": p_key,
                                "chosen": top.reply,
                                "rejected": cand.reply,
                                "chosen_reward": round(top.result.reward, 4),
                                "rejected_reward": round(cand.result.reward, 4),
                                "reward_margin": max(margin, min_dpo_margin),
                                "chosen_speedup": round(top.result.speedup_vs_compile, 4),
                                "rejected_speedup": round(cand.result.speedup_vs_compile, 4),
                                "chosen_passed": top.result.passed,
                                "rejected_passed": cand.result.passed,
                            }
                        )
                _append_jsonl(p_dpo, dpo_batch)
                total_dpo += len(dpo_batch)

                # Extract Repair Comebacks (fail -> pass) AND Superhuman Speedup Upgrades (slow -> fast)!
                cb_batch: list[dict[str, Any]] = []
                node_by_id = {n.node_id: n for n in archive}
                for gn in gen_nodes:
                    if not gn.result.passed or gn.parent_id is None:
                        continue
                    parent = node_by_id.get(gn.parent_id)
                    if parent is None:
                        continue
                    is_repair = not parent.result.passed
                    is_speedup_upgrade = (
                        parent.result.passed
                        and gn.result.speedup_vs_compile
                        >= max(0.01, parent.result.speedup_vs_compile) * min_speedup_upgrade_ratio
                    )
                    if is_repair or is_speedup_upgrade:
                        if is_speedup_upgrade:
                            total_speedup_upgrades += 1
                        w = max(
                            1.0,
                            min(
                                3.5,
                                (1.5 if is_speedup_upgrade else 1.2)
                                * max(0.8, gn.result.speedup_vs_compile),
                            ),
                        )
                        cb_batch.append(
                            {
                                "task_id": task.task_id,
                                "tier": task.tier,
                                "split": split,
                                "comeback_kind": "speedup_upgrade" if is_speedup_upgrade else "repair",
                                "generation": gen,
                                "parent_speedup": round(parent.result.speedup_vs_compile, 4),
                                "child_speedup": round(gn.result.speedup_vs_compile, 4),
                                "weight": round(w, 4),
                                "segments": gn.lineage_segments,
                            }
                        )
                _append_jsonl(p_comebacks, cb_batch)
                total_comebacks += len(cb_batch)

            # Export top-3 diverse passing winners for RFT + harvest >=1.0x kernels
            top_winners = _select_diverse_elites(archive, k=3, passing_only=True)
            win_batch: list[dict[str, Any]] = []
            for wi, wn in enumerate(top_winners):
                spd = max(0.5, float(wn.result.speedup_vs_compile))
                weight = round(max(0.6, min(3.5, (wn.result.osu_raw_pp / 60.0) * (spd**1.5))), 4)
                # Train both on direct prompt -> superhuman code (teaches Turn-1 mastery!)
                win_batch.append(
                    {
                        "task_id": task.task_id,
                        "tier": task.tier,
                        "split": split,
                        "generation": wn.generation,
                        "mode": wn.mode,
                        "speedup_vs_compile": round(wn.result.speedup_vs_compile, 4),
                        "osu_grade": wn.result.osu_grade,
                        "weight": weight,
                        "segments": [[base_prompt, False], [wn.reply, True]],
                    }
                )
                if wn.result.speedup_vs_compile >= 1.0:
                    harvest_dir.mkdir(parents=True, exist_ok=True)
                    tag = (
                        f"{task.task_id}_g{wn.generation}_rank{wi}_"
                        f"spd{wn.result.speedup_vs_compile:.2f}x_{wn.result.osu_grade}.py"
                    )
                    (harvest_dir / tag).write_text(
                        f"# task={task.task_id} split={split} gen={wn.generation} mode={wn.mode} "
                        f"hw={hw.name} ({hw.sm_arch}) Grade={wn.result.osu_grade} "
                        f"spd_compile={wn.result.speedup_vs_compile:.3f}x spd_eager={wn.result.speedup_vs_eager:.3f}x "
                        f"hbm={wn.result.achieved_hbm_gbps:.0f}GB/s ({wn.result.hbm_roofline_pct:.1f}%) "
                        f"regs={wn.result.max_regs} spills={wn.result.max_reg_spills}\n"
                        + wn.code.strip()
                        + "\n",
                        encoding="utf-8",
                    )
                    total_harvested += 1

            _append_jsonl(p_winners, win_batch)
            total_winners += len(win_batch)

            _append_jsonl(
                p_all,
                [
                    {
                        "task_id": task.task_id,
                        "node_id": n.node_id,
                        "generation": n.generation,
                        "parent_id": n.parent_id,
                        "mode": n.mode,
                        "passed": n.result.passed,
                        "stage_reached": n.result.stage_reached,
                        "reward": round(n.result.reward, 4),
                        "speedup_vs_compile": round(n.result.speedup_vs_compile, 4),
                        "osu_grade": n.result.osu_grade,
                        "osu_raw_pp": n.result.osu_raw_pp,
                        "bottleneck_tag": n.result.bottleneck_tag,
                    }
                    for n in archive
                ],
            )

            best_node = max(archive, key=rank_candidate_key)
            gen0_nodes = [n for n in archive if n.generation == 0]
            gen0_best = max(gen0_nodes, key=rank_candidate_key)
            t_rep = {
                "task_id": task.task_id,
                "tier": task.tier,
                "n_candidates": len(archive),
                "gen0_passed": gen0_best.result.passed,
                "gen0_speedup_compile": round(gen0_best.result.speedup_vs_compile if gen0_best.result.passed else 0.0, 4),
                "best_passed": best_node.result.passed,
                "best_generation": best_node.generation,
                "best_mode": best_node.mode,
                "best_speedup_compile": round(best_node.result.speedup_vs_compile if best_node.result.passed else 0.0, 4),
                "best_speedup_eager": round(best_node.result.speedup_vs_eager if best_node.result.passed else 0.0, 4),
                "best_grade": best_node.result.osu_grade,
                "best_osu_pp": best_node.result.osu_raw_pp,
                "best_hbm_pct": best_node.result.hbm_roofline_pct,
                "gen_best_speedup_curve": gen_best_spd,
                "gen_best_reward_curve": gen_best_reward,
            }
            task_reports.append(t_rep)
            print(
                f"  [SEARCH {t_idx:2d}/{len(tasks)} {task.task_id:26s}] "
                f"gen0_spd={t_rep['gen0_speedup_compile']:.2f}x -> best_spd={t_rep['best_speedup_compile']:.2f}x "
                f"(gen={best_node.generation}, mode={best_node.mode}, Grade={best_node.result.osu_grade}, "
                f"HBM={best_node.result.hbm_roofline_pct:.1f}%) "
                f"curve={gen_best_spd}",
                flush=True,
            )

            # Incremental summary flush
            summary = _build_search_summary(
                task_reports=task_reports,
                split=split,
                hw=hw,
                generations=generations,
                beam_width=beam_width,
                elites=elites,
                total_winners=total_winners,
                total_comebacks=total_comebacks,
                total_speedup_upgrades=total_speedup_upgrades,
                total_dpo=total_dpo,
                total_harvested=total_harvested,
                wall_sec=time.perf_counter() - t0,
            )
            p_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    final_summary = _build_search_summary(
        task_reports=task_reports,
        split=split,
        hw=hw,
        generations=generations,
        beam_width=beam_width,
        elites=elites,
        total_winners=total_winners,
        total_comebacks=total_comebacks,
        total_speedup_upgrades=total_speedup_upgrades,
        total_dpo=total_dpo,
        total_harvested=total_harvested,
        wall_sec=time.perf_counter() - t0,
    )
    p_summary.write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    return final_summary


def _build_search_summary(
    *,
    task_reports: list[dict[str, Any]],
    split: str,
    hw: GPUHardwareProfile,
    generations: int,
    beam_width: int,
    elites: int,
    total_winners: int,
    total_comebacks: int,
    total_speedup_upgrades: int,
    total_dpo: int,
    total_harvested: int,
    wall_sec: float,
) -> dict[str, Any]:
    n = max(1, len(task_reports))
    g0_pass = sum(1 for t in task_reports if t["gen0_passed"])
    best_pass = sum(1 for t in task_reports if t["best_passed"])
    fast_10 = sum(1 for t in task_reports if t["best_passed"] and t["best_speedup_compile"] >= 1.0)
    fast_125 = sum(1 for t in task_reports if t["best_passed"] and t["best_speedup_compile"] >= 1.25)
    fast_150 = sum(1 for t in task_reports if t["best_passed"] and t["best_speedup_compile"] >= 1.50)
    spds = [float(t["best_speedup_compile"]) for t in task_reports if t["best_passed"] and t["best_speedup_compile"] > 0]
    gmean_spd = math.exp(sum(math.log(s) for s in spds) / len(spds)) if spds else 0.0
    total_pp = compute_osu_weighted_pp([float(t["best_osu_pp"]) for t in task_reports], decay=0.95)
    return {
        "split": split,
        "hardware": hw.__dict__,
        "generations": generations,
        "beam_width": beam_width,
        "elites": elites,
        "tasks_completed": len(task_reports),
        "gen0_pass_rate": round(g0_pass / n, 4),
        "final_pass_rate": round(best_pass / n, 4),
        "fast_p_1_0x": round(fast_10 / n, 4),
        "fast_p_1_25x": round(fast_125 / n, 4),
        "fast_p_1_50x": round(fast_150 / n, 4),
        "gmean_speedup_vs_compile_passing": round(gmean_spd, 4),
        "osu_weighted_total_pp": total_pp,
        "rft_winners_exported": total_winners,
        "comebacks_exported": total_comebacks,
        "speedup_upgrades_exported": total_speedup_upgrades,
        "dpo_pairs_exported": total_dpo,
        "harvested_kernels": total_harvested,
        "wall_sec": round(wall_sec, 2),
        "tasks": task_reports,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Evolutionary Profiler-Guided KernelSearch for OSAI-Kernel-1")
    ap.add_argument("--api-base", type=str, default="", help="Blackhole OpenAI API base (e.g. http://100.84.216.73:8000/v1)")
    ap.add_argument("--model", type=str, default="osai-kernel-1")
    ap.add_argument("--ckpt-dir", type=Path, default=None, help="Or local GPU checkpoint dir (H200)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--split", choices=("train", "val", "sealed_model1"), default="train")
    ap.add_argument("--fuzzer-count", type=int, default=0)
    ap.add_argument("--max-tasks", type=int, default=0)
    ap.add_argument("--generations", type=int, default=3)
    ap.add_argument("--beam-width", type=int, default=8)
    ap.add_argument("--elites", type=int, default=2)
    ap.add_argument("--max-new-tokens", type=int, default=1280)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--target-speedup", type=float, default=1.50)
    ap.add_argument("--timeout-sec", type=float, default=480.0)
    ap.add_argument("--verifier-timeout-sec", type=float, default=45.0)
    ap.add_argument("--verify-workers", type=int, default=3)
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/osai_kernel_search_cache"))
    ap.add_argument("--target-hw", type=str, default="")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--one-shot", action="store_true", help="Include 1-shot Triton example in prompts")
    ap.add_argument("--dry-run-verifier", action="store_true")
    args = ap.parse_args(argv)

    hw = resolve_hardware_profile(args.target_hw or None)
    tasks = sample_exam_tasks(
        split=args.split,
        fuzzer_count=args.fuzzer_count if args.split == "train" else 0,
        seed=args.seed,
        max_tasks=args.max_tasks,
    )
    if args.api_base:
        gen: BatchGenerator = OpenAIBatchGenerator(args.api_base, model=args.model, timeout_sec=args.timeout_sec)
    elif args.ckpt_dir is not None:
        gen = LocalCheckpointBatchGenerator(args.ckpt_dir, device="cuda")
    else:
        ap.error("Provide either --api-base or --ckpt-dir")

    verifier: TaskVerifier = (
        DryRunMockVerifier()
        if args.dry_run_verifier
        else KernelGymVerifier(timeout_sec=args.verifier_timeout_sec, cache_dir=args.cache_dir, hardware_profile=hw)
    )
    print(
        f"=== Evolutionary KernelSearch | split={args.split} tasks={len(tasks)} "
        f"gens={args.generations} beam={args.beam_width} elites={args.elites} | {hw.prompt_header()} ===",
        flush=True,
    )
    summary = run_evolutionary_search(
        generator=gen,
        verifier=verifier,
        tasks=tasks,
        hw=hw,
        out_dir=args.out_dir,
        split=args.split,
        generations=args.generations,
        beam_width=args.beam_width,
        elites=args.elites,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        target_speedup=args.target_speedup,
        verify_workers=args.verify_workers,
        one_shot=args.one_shot,
    )
    print("\n=== KERNELSEARCH SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "tasks"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
