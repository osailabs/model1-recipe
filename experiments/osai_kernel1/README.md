# `OSAI-Kernel-1` — Verifiable GPU Triton Kernel Engineering Specialist

Goal: Train a specialized **`3.76B` Looped-MoE** model (starting from confirmed frontier **`EXP-0067`**, `Inkling-2-3.76B-Grafted`) via **Kernel Midtrain → Rejection-Sampled Multi-Turn SFT → Multi-Turn Verifiable RL (`Dr. GRPO + DAPO Clip-Higher`)** to write, debug, and optimize `@triton.jit` forward + backward kernels faster than `torch.compile`, hand-written baselines, and generalist LLMs across **NVIDIA H100 (`sm_90`)**, **B200 (`sm_100`)**, and **RTX PRO 6000 Blackwell (`sm_120`)**.

Every winning kernel discovered on our **8 sealed `model1-recipe` bottleneck tasks** graduates directly into `packages/kernels/src/model1/kernels/triton/` to compound our training `M_wallclock`.

---

## 8-Channel Multi-Signal Verification & Feedback Environment (`KernelGym`)

- **Core RLVR Environment:** [`stages/rl/src/model1/rl/envs/kernel_gym.py`](../../stages/rl/src/model1/rl/envs/kernel_gym.py)
  - **Hardware-Aware Prompting (`GPUHardwareProfile`):** Dynamically injects live GPU specs (`sm_90`/`sm_100`/`sm_120`, SM count, max shared memory/SM, HBM GB/s, peak BF16/FP8 TFLOPS) so one model adapts tile sizes (`BLOCK_M/N/K`, `num_warps`, `num_stages`) across GPUs.
  - **Isolated Subprocess GPU Sandbox:** Every candidate runs in a fresh worker process (CUDA illegal address / OOM / hangs never poison the GRPO trainer).
  - **8 Orthogonal Verification & Diagnostic Feedback Channels per Rollout:**
    1. **Static AST & Anti-Cheat Audit (`audit_kernel_source_ast`):** Enforces `@triton.jit`, grid launches `kernel[grid](...)`, and `triton_op`; blocks forbidden imports (`model1.kernels`, `subprocess`, `ctypes`, `inspect`), memoization (`@lru_cache`), `torch.compile`, and task-specific PyTorch shortcuts (`F.rms_norm`, `F.scaled_dot_product_attention`, `torch._grouped_mm`, etc.); emits static `tl.constexpr` lint warnings.
    2. **Runtime Triton Launch Instrumentation:** Hooks `JITFunction.__getitem__` & `Autotuner.__getitem__` to assert `>=1` real Triton kernel launch in forward (and backward when required), defeating dead-code `@triton.jit` stubs.
    3. **Multi-Regime Accuracy Matrix + Localized Coordinate Attribution:** Evaluates **4 separate accuracy regimes** — power-of-2 shapes (`pow2_ok`), non-power-of-2 tails (`non_pow2_ok`), non-contiguous strided & 4D-transposed views (`strided_ok`), and extreme-magnitude `4.0×` / near-zero `1e-3×` numerical stability stress (`stress_ok`). Reports per-input `.grad` pass/fail breakdown, `max_abs_err`, `rel_l2_err`, `cos_sim`, `nan_inf_count`, worst-error coordinate `(b, t, d)`, and explicit **`BOUNDARY/TAIL MASK BUG` vs `INTERIOR MATH/ACCUM BUG`** diagnosis!
    4. **Input Immutability Guard (`inputs_unmutated_ok`):** Verifies zero in-place clobbering of input tensors.
    5. **Determinism / Race-Condition Check (`determinism_ok`):** Runs `triton_op` twice back-to-back (`fwd+bwd`) to catch uninitialized `torch.empty` tail memory and racy `tl.atomic_add` reductions.
    6. **Triton Compiler IR / PTX Introspection (`compiler_stats`):** Captures `CompiledKernel` metadata per launched kernel — `n_regs`, `n_spills` (local-memory register spills!), `shared_bytes` (% SM limit), `num_warps`, and `num_stages`.
    7. **Split Forward/Backward L2-Flushed Benchmarking & Roofline Attribution:** 128 MB L2-cache-flushed CUDA-event timings (`fwd_ms`, `bwd_ms`, `cand_ms` vs cached `eager_ms` & `compile_ms`), achieved **HBM GB/s (% of GPU roofline)**, peak VRAM delta, and automatic bottleneck classification (`register_spill_bound`, `backward_dominated`, `launch_overhead_bound`, `underutilized_hbm`, `memory_bandwidth_bound`, `compute_or_tiling_bound`).
    8. **Optional `torch.compile(fullgraph=True)` Composability Probe (`compile_compatible`):** Verifies zero graph breaks during evaluation/graduation without adding latency to fast RL rollouts.
  - **Smooth Monotonic Reward (`compute_kernel_reward`):** `0.00` cheat/crash → `0.05` input clobber → `0.15..0.53` compiles & launches real Triton kernel with dense cosine-sim + `pow2_ok` credit → `0.55` standard shapes pass but extreme stress fails → `>= 0.65` strict pass, anchored at `1.00` matching `torch.compile`, climbing via `1.00 + clip(1.5 * log2(speedup_vs_compile), -0.35, +2.50)` + VRAM bonus (`+0.05..+0.15`) + fullgraph bonus (`+0.05`) − register-spill penalty (`-0.05`).

- **40-Task Curriculum & Sealed Lab Suite:** [`stages/rl/src/model1/rl/envs/kernel_tasks.py`](../../stages/rl/src/model1/rl/envs/kernel_tasks.py)
  - **`train` (26 tasks):** `L1_elementwise` (8), `L2_fused_reduction` (10), `L3_sequence_moe_attn` (8).
  - **`val` (6 tasks):** Held-out L1/L2/L3 tasks for GRPO checkpoint selection.
  - **`sealed_model1` (8 tasks, NEVER in Midtrain/SFT):** Real `Inkling-2` / `model1-recipe` bottlenecks (`sealed_dyn_short_conv_4tap`, `sealed_message_gate_fused`, `sealed_copy_pointer_fusion`, `sealed_gqa_dkdv_reduce`, `sealed_normuon_fused_row_apply`, `sealed_rpb_rank16_toeplitz_bwd`, `sealed_ekv_stage_norm_add`, `sealed_sliding_rpb_sink_attn`).

---

## Phased Execution Plan (All Tracked in ReiShI)

1. **Phase 0 (Ready Now — Verified Locally):**
   - 8-channel `KernelGym` + 40-task bank + CPU/GPU test suite (`tests/test_kernel_gym.py`) + multi-turn evaluation harness (`eval_kernel_gym.py`).
   - First GPU smoke (once H100/target GPU is ready): run `eval_kernel_gym.py --self-test` + baseline `EXP-0067` (`Inkling-2-3.76B-Grafted`) Pass@1 / `fast_p(1.0)` on `val` & `sealed_model1`.
2. **Phase 1 — Kernel & Systems Midtrain (`~150M–300M` curated tokens):**
   - Curate clean Triton / FlashAttention / Liger-Kernel / FlagGems / CUTLASS-CuTe / PyTorch-Inductor / `tt-metal` + ReiShI trace corpus; run CPT from `EXP-0067` using our zero-loss `--fp8-linear --fp8-moe --fp8-lm-head --fast-rpb-attn --cuda-graphs` engine.
3. **Phase 2 — Cold-Start Multi-Turn Rejection-Sampled SFT:**
   - Generate verified multi-turn `spec → Triton fwd+bwd → 8-channel compiler/roofline/error feedback → fixed & faster Triton` trajectories on `train` split + procedural fused-op variations (strictly excluding `val` and `sealed_model1`).
4. **Phase 3 — Multi-Turn Verifiable RL (`Dr. GRPO + DAPO Clip-Higher`):**
   - Online 3–5 turn RL rollouts against `KernelGymVerifier` using [`stages/rl/src/model1/rl/algos/grpo.py`](../../stages/rl/src/model1/rl/algos/grpo.py), curriculum-scheduled `L1 → L2 → L3`, archiving every checkpoint's `val` + `sealed_model1` Pass@k, `fast_p(1.0)`, and geometric-mean speedup in ReiShI.
