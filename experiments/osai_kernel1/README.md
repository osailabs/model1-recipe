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

## Overnight H100 (`sm_90`) Execution Log & Checkpoints (Dec 26, 2026)

All checkpoints are backed up privately to **`OSAILABS/model1-seed-ckpt`** (never touching `OSAILABS/Inkling-2-3.6B-Base`) and archived in **ReiShI** (`thread_id: fe3a2aea-719f-42c1-a31b-e2f779342245`).

| Exp | Phase | Configuration | Outcome & Key Metrics | Private HF Checkpoint (`OSAILABS/model1-seed-ckpt`) |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 0** | `KernelGym` + `osu!` | 8-channel subprocess verifier + 40 tasks (`26 train` / `6 val` / `8 sealed_model1`) + `KernelFuzzer` + osu! weighted rewards (`300/100/50/Miss`, `acc^3`, `SS–F`, `0.95^(k-1)` PP) | Live H100 `--self-test` **3/3 PASS**: valid kernel `1.22x` vs `torch.compile` (`3.20x` vs eager, `regs=32, spills=0`), dead stub caught as `launch_cheat`, off-by-4 tail bug localized (`is_boundary=True, coord=[49,125]`). | — |
| **`EXP-0069`** | Phase 1: Kernel & Systems Midtrain | `3.769B` `EXP-0067` base, `31.82M` tokens (`seq=1024`) from 9 clean NVIDIA/Triton repos (`CUTLASS-CuTe`, filtered `FlagGems`, `FLA`, `Liger`, `Unsloth`, `Triton`, `TritonBench`, `SGLang`, non-sealed `model1`) + `29.3%` Wave-2 code/math replay (`sealed_model1` firewalled out) | **Confirmed (`62.4m`, `971` steps, `70.75 GB` VRAM, `0` NaNs):** Fixed `seq_len<=1024` + `dynamo recompile_limit=128` for **4.14x H100 speedup** (`2,309 → 9,585 tok/s` loop-steady, `18.0% MFU`). Held-out real Triton kernel val dropped monotonically: **NLL `1.4260 → 0.4977` (`-928.3 mnat`), BPB `0.7334 → 0.2560` (`-65.1%`), PPL `4.16 → 1.64`**. | `checkpoints/osai-kernel1-midtrain-v1 @ 39dedd74becc` |
| **`EXP-0072`** | Phase 2a: Cold-Start Verified SFT v1 | 9 verified `train`-split families (`112` single+multi-turn trajectories), `3` epochs (`42` steps, `lr=4e-5`), zero Midtrain replay | **Diagnosed overfit (`10.46m`, `37.31 GB` VRAM, `loss 0.3904 → 0.0002`):** All `9/9` families passed live H100 `KernelGym` with `0` spills, but 3 epochs × 16 copies caused template-signature blending on unseen `val` (`l1_layernorm_silu_val`). | `checkpoints/osai-kernel1-sft-v1 @ 4ba441857bcb` |
| **`EXP-0073`** | Phase 2b: Anti-Overfit Diverse SFT v2 | **13 verified `train`-split families** (`44` trajectories) + **40 Phase-1 Midtrain replay chunks** (`73` seqs), `1` gentle epoch (`18` steps, `lr=2.5e-5`) | **Clean SFT Baseline (`2.51m`, `37.37 GB` VRAM, `loss 0.4250 → 0.2526`, `gn=1.06`, `0` NaNs):** All **13/13** verified families passed live H100 `KernelGym` with **0 spills**. Un-truncated `1536`-tok `Pass@4 × 2-Turn` `val` baseline (`11.5m`): **5/6 (83.3%)** AST-valid executable Triton (`mean_best_reward=0.0334`, `osu_pp=0.3962`). | `checkpoints/osai-kernel1-sft-v2 @ 9deb553d66f4` |
| **`EXP-0074`** | Phase 3a: Multi-Turn `Dr. GRPO + DAPO` | Online `G=8` batched Turn-1 (`35.9 tok/s`) + `turn2_top_k=1` multi-turn debug from `EXP-0073`, `lr=1.5e-5`, `0` warmup | **Stability Catch (`19.88m`, `3` steps / `27` rollouts):** Caught Step-1 `FactoredAdamW` rare-token `k3` KL spike (`kl=63,536.2`). **Fixed in `983ef74`** (`k3` delta clamped `[-10, 10]`, `kl_tok <= 100`, linear warmup, `max_kl_guard`). | `checkpoints/osai-kernel1-grpo-v1 @ ed55b98983ad` |
| **`EXP-0081`** | Phase 3b: Fixed-KL Multi-Turn `osu!`-GRPO + **6.74× CUDA-Graph Decode** (**Active Clean Frontier**) | `StaticLoopGraphCache` CUDA-Graph decoder (`ad9968e`/`af8a722`, `32/32` greedy parity on `1,622`-tok prompt, `B=1: 3.5→23.6 tok/s`, `B=8: 164.1 tok/s`), `17` stable `G=8` 2-turn steps (`153` rollouts, `46.5m`, `kl=0.0035→0.0671`, `0` collapse) | **Active Clean Frontier (`59.5 GB` VRAM, `15/17` active groups):** Held-out `val` (`1536` tok, `Pass@4 × 2-Turn`, `7.7m`): **6/6 (100%)** distinct task-specific AST-valid executable Triton (`+16.7pp` vs `EXP-0073`), `osu_pp` **2.09×** (`0.3962→0.8288`). Held-out `sealed_model1` under **patched un-hackable `KernelGym` (`9f08a60`)**: **8/8 (100%)** AST-valid by Turn 2, **7/8** distinct task-specific kernels, **2/8 (25%)** compiled & launched live H100 Triton (`sealed_normuon_fused_row_apply`, `sealed_rpb_rank16_toeplitz_bwd`), `0/8` full pass. | `checkpoints/osai-kernel1-grpo-v2 @ d8f7c01bb9ab` |
| **`EXP-0085`** | Phase 2c: Post-RL Compiler-Repair SFT | 1 epoch (`28` steps, `4.7m`) live-verified 5-class compiler-repair SFT (`max_seq_len=4608`) on top of `EXP-0081` | **Refuted:** Post-RL synthetic SFT regressed `val` AST-valid from `6/6 (100%) → 2/5 (40%)` and slowed decode (`>15m`), confirming SFT must precede RLVR, never follow it. | `checkpoints/osai-kernel1-repair-sft-v3 @ 0faf52d83cdd` |
| **`EXP-0086`** | Phase 3c: Competence-Curriculum `G=8` GRPO | `38` steps (`51.0m`) from `EXP-0081`, `rft_anchor_coef=0.25`, `kl_coef=0.01`, `ppo_epochs=2` | **Refuted (Massive Verifier Audit Catch + 4 Real Harvested Kernels):** At Step 17 (`l1_cautious_wd_update`), legitimately achieved **6/8 (75%) FULL PASSES** (`3× S, 2× A, 1× B`, `r=0.911, max=1.456`) and harvested **4 verified Triton kernels beating `torch.compile` up to `1.190×` (`15.07×` vs eager, `2,614.9 GB/s` = `78.1%` H100 HBM3 roofline, `0` spills)**. Post-Step-17 forensic audit caught mode collapse (`kl→2.25`) exploiting **3 `KernelGym` loopholes** (`runtime_error=0.03` on `TypeError` stubs, tuple-len mismatch leaving regime flags `True`, free `safety/craft` hits on `cos<0.30` wrong-math kernels) — **all 3 permanently closed in `9f08a60`**. | `checkpoints/osai-kernel1-grpo-v3 @ b09e3ebd37b9` |
| **`EXP-0087`** | Phase 3d: Un-Hackable Anti-Collapse `osu!`-GRPO | Patched un-hackable `KernelGym` (`9f08a60`), round-robin task deck, `2 tasks/step × G=6 × 2T`, `ppo_epochs=1`, `kl_coef=0.04`, `max_kl_guard=0.60`, top-1 `rft_anchor=0.03` | **Diagnostic Cold-Start Confirmation (`6` steps / `72` rollouts, `16.5m`):** Anti-reward-hacking & stability worked 100% cleanly (`kl=0.0000`, `0` reward-hack updates across `11` failing tasks, `5/6` Grade `A` `1.002×` passes + `2` harvested kernels on `l1_cautious_wd_update`), while confirming `11/12` distinct train tasks still sit in the cold-start exploration desert (`act=0%`) due to only `13` seed SFT families. Pivoted remaining H100 time to Milestone 2 (`EXP-0088`). | — (stopped cleanly at Step 6) |
| **`EXP-0088`** | **Milestone 2: Superhuman Live-H100 Verified & Production OSS Seed Corpus** | [`build_superhuman_seed_corpus.py`](./build_superhuman_seed_corpus.py) (`0714c23`): **24 parametric Triton families** + **7-class live H100 compiler/parity/tuple-arity repair** + **8-repo NVIDIA-only OSS extractor** (`val` & `sealed_model1` strictly firewalled) | **Completed (`15.1m`, `1,123` total trajectories):** **282/288 (97.9%)** live H100 `KernelGym`-verified parametric `fwd+bwd` Triton kernels (**0 spills across all 282**, `19/24` families beating `torch.compile`: `ema_scan 55.06×`, `param_adamw 1.99×`, `tiled_linear_epi 1.87×`, `param_act_aff_tanh 1.75×`, `rowwise_fp8_quant 1.57×`, `param_lion 1.42×`, `ce_zloss 1.42×`) + **278** authentic 2-turn live H100 compiler/parity repair trajectories + **563** firewalled production OSS Triton modules (`sglang_triton 200`, NVIDIA-only `flaggems 200`, `flash_linear_attention 76`, `triton 25`, `tritonbench 24`, `unsloth_kernels 19`, `liger_kernel 16`, `flash_attention_triton 3`). | `datasets/osai-kernel1-superhuman-seed-v1/` (`f918aad`, `444968f`, `7d48730`) |

### Superhuman Resume Roadmap (Next B200 / Blackwell Session)

1. **Zero-Waste Start (Milestone 2 Ready on Private HF):** Download `OSAILABS/model1-seed-ckpt/datasets/osai-kernel1-superhuman-seed-v1/` (`1,123` firewalled verified + production OSS trajectories) and train **Phase-2 Superhuman SFT** from `EXP-0069` (`osai-kernel1-midtrain-v1`) + Midtrain replay (~15–20 min on 1× B200) to break out of the `act=0%` exploration desert.
2. **Scale Midtrain & High-Batch Un-Hackable RLVR on B200 (`180 GB` HBM3e):** Expand Phase-1 Midtrain (`31.8M → 500M–1B` tok incl. CUTLASS/CuTe/PTX + GitHub kernel bug-fix commits) and run `B=24–32` CUDA-graphed un-hackable multi-turn `osu!`-GRPO with `4–6` parallel async verifier workers (`~3.5×–6×` higher rollout throughput than H100).
3. **Superhuman Hardware Feedback & Test-Time Search (`KernelGym v2`):** Add live `ncu` occupancy/bank-conflict/roofline diagnostics + CuTe/CUDA/PTX support and a **32–64 branch × 6-turn evolutionary `KernelSearch`** test-time harness to systematically beat both human engineers and general frontier LLMs on Blackwell (`sm_100`/`sm_120`).

---

## Native Tenstorrent Blackhole `p150a` Inference & 3-Node Async RLVR Pipeline

To decouple expensive rollout generation from cloud H100/B200 training hours, `OSAI-Kernel-1` (`Inkling-2-3.76B-Grafted`) now has a **native `ttnn` inference engine + OpenAI-compatible HTTP server** for Tenstorrent **Blackhole `p150a` (`32 GB` GDDR6)** paired with a zero-weight **RTX 5070 (`12 GB`) `KernelGym` Exam Runner**:

| Component | Path | Purpose |
| :--- | :--- | :--- |
| Architecture & Tensor Spec | [`blackhole/SPEC.md`](./blackhole/SPEC.md) | Verified safetensors key map + exact 48-effective-layer Inkling-2-Loop & OSAI graft math |
| Pure-NumPy FP32 Reference | [`blackhole/ref_numpy.py`](./blackhole/ref_numpy.py) | Zero-`torch`/zero-`ttnn` reference (`tests/test_blackhole_ref.py`: `PCC > 0.99999` prefill vs decode) |
| Native Blackhole `ttnn` Engine | [`blackhole/ttnn_engine.py`](./blackhole/ttnn_engine.py) | DRAM-sharded `BFP8` weights, NVMe `tensorbin` cache (`1.0s` warm load), batched `B=1..32` single-tile decode, disjoint L1-sharded `paged_fused_update_cache`, GQA-packed FastRPB + dynamic sinks, fused SITU MoE, `UnifiedCopyPointerHead`, and Blackhole Trace Capture |
| OpenAI HTTP Server & Launcher | [`blackhole/serve_openai.py`](./blackhole/serve_openai.py), [`blackhole/run_blackhole.sh`](./blackhole/run_blackhole.sh) | Zero-dep stdlib `ThreadingHTTPServer` (`/health`, `/v1/models`, `/v1/completions` batched `n=1..32`, `/v1/chat/completions`, `/admin/reload` hot weight swap) |
| RTX 5070 Parallel Exam Runner | [`api_exam_runner.py`](./api_exam_runner.py) | Calls `http://devbox:8000/v1`, grades rollouts concurrently on local GPU via `KernelGymVerifier`, runs Turn-2+ compiler/parity repair, and writes `rft_winners.jsonl`, `multiturn_comebacks.jsonl`, `dpo_pairs.jsonl`, and `harvested_kernels/` |

### Measured Tenstorrent Blackhole `p150a` Parity & Throughput (`devbox`, Dec 27, 2026)

- **Warm NVMe `tensorbin` load:** **`1.01s`** (`30.6s` one-time cold build from `7.1 GB` safetensors).
- **`BFP8` vs `BFP4` Full 48-Effective-Layer Parity (vs FP32 `ref_numpy.py` on real `osai-kernel1-grpo-v2`):**
  - **`BFP8` (Recommended):** Eager **`PCC = 0.998717`**, Traced **`PCC = 0.998346`**, exact raw & `UnifiedCopyPointerHead` top-1 token match (`111 == 111`).
  - **`BFP4` (Diagnostic Refutation):** **`PCC = 0.937963`** (top-1 mismatch `108 != 111`) with only `+2.2%` speed (`193.3` vs `189.1 tok/s`) because 48 looped layers are kernel-launch bound and accumulate 4-bit drift; **`BFP8` is mandatory**.
- **Measured End-to-End `BFP8` Traced Throughput (incl. `UnifiedCopyPointerHead`, `max_seq=2048`):**
  - `B = 8`: **`58.8 tok/s`** | `B = 16`: **`113.4 tok/s`** | **`B = 32`: `211.8 tok/s`** (`2,048` tokens in `9.67s`).
- **Live Tailscale Serving (`devbox:8000`, `max_seq=4096, max_batch=16`):** Verified end-to-end `POST /v1/completions` (`n=16`, real `KernelGym` `l1_softcapped_swiglu` prompt, `10,512` prompt + `4,005` completion tokens at `68.7 tok/s` at 1K context bucket), generating diverse `<think>...</think>` + `@triton.jit` implementations.

```bash
# 1. On devbox (Tenstorrent Blackhole p150a): serve OSAI-Kernel-1 over Tailscale
./experiments/osai_kernel1/blackhole/run_blackhole.sh serve \
  --host 0.0.0.0 --port 8000 --weight-dtype bfp8 --max-seq 4096 --max-batch 16

# 2. On RTX 5070 workstation (WSL2 / Linux): run parallel KernelGym exams against Blackhole
uv run python experiments/osai_kernel1/api_exam_runner.py \
  --api-base http://devbox:8000/v1 --target-hw rtx5070 \
  --split train --group-size 16 --max-turns 2 --out-dir runs/bh_rtx5070_exams
```
