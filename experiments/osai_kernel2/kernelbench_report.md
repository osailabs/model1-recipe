# EXP-0132: Official Unmodified `ScalingIntelligence/KernelBench` Evaluation — OSAI-Kernel-2 (3.76B MoE)

## 1. Executive Summary

We evaluated **OSAI-Kernel-2 (3.76B MoE, `EXP-0124` `rung2_best_ckpt`)** on the unmodified official [`ScalingIntelligence/KernelBench`](https://github.com/ScalingIntelligence/KernelBench) benchmark (**Level 1: 100 tasks + Level 2: 100 tasks = 200 tasks**, across **both Triton and CUDA backends = 400 task-backend pairs**) on an **NVIDIA H200 NVL (143.8 GB, SM 9.0)** using greedy decoding (`temp=0.0`, `max_tokens=1536`, strict zero-contention Turn-1 and Turn-2 repair phases).

Because KernelBench's upstream regex checker (`kernel_static_checker.py`) accepts dead/uncalled dummy kernels alongside unmodified `nn.*` / `torch.*` / `F.*` compute calls, we report **both** Official Unmodified KernelBench raw scores **and** AST-audited **Pure Custom Kernel** scores (requiring `ModelNew.forward` to invoke the custom `@triton.jit` or `load_inline` kernel with zero `nn.*` / `torch.*` / `F.*` compute calls) side by side:

| Slice (`n=100` each) | Phase | Compiled% | Official KB Raw `correct%` (`fast_0`) | Official KB `fast_1%` vs Eager | Official KB `fast_1%` vs `compile` | **AST Pure Custom `correct%`** | **AST Pure Custom `fast_1%` / `fast_2%` vs Eager** | **AST Pure Custom `fast_1%` vs `compile`** | Passthrough Bypass | Partial Custom | Copied 1-Shot `add` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L1_triton`** | T1 | 45.0% | 9.0% | 2.0% | 3.0% | **5.0%** | **1.0% / 1.0%** | **0.0%** | 4 | 0 | 47 |
| **`L1_triton`** | T2 | 47.0% | 11.0% | 3.0% | 5.0% | **5.0%** | **1.0% / 1.0%** | **0.0%** | 6 | 0 | 47 |
| **`L1_cuda`** | T1 | 34.0% | 1.0% | 0.0% | 0.0% | **1.0%** | **0.0% / 0.0%** | **0.0%** | 0 | 0 | 92 |
| **`L1_cuda`** | T2 | 33.0% | 1.0% | 0.0% | 0.0% | **1.0%** | **0.0% / 0.0%** | **0.0%** | 0 | 0 | 92 |
| **`L2_triton`** | T1 | 44.0% | 40.0% | 6.0% | 3.0% | **0.0%** | **0.0% / 0.0%** | **0.0%** | 40 | 0 | 98 |
| **`L2_triton`** | T2 | 44.0% | 40.0% | 6.0% | 3.0% | **0.0%** | **0.0% / 0.0%** | **0.0%** | 40 | 0 | 86 |
| **`L2_cuda`** | T1 | 62.0% | 45.0% | 6.0% | 6.0% | **0.0%** | **0.0% / 0.0%** | **0.0%** | 43 | 2 | 100 |
| **`L2_cuda`** | T2 | 62.0% | 45.0% | 6.0% | 6.0% | **0.0%** | **0.0% / 0.0%** | **0.0%** | 43 | 2 | 100 |
| **Overall (`n=400`)** | **T1** | **46.25%** | **23.75%** | **3.50%** | **3.00%** | **1.50%** (`6/400`) | **0.25% / 0.25%** | **0.00%** | **87** | **2** | **337** |
| **Overall (`n=400`)** | **T2** | **46.50%** | **24.25%** | **3.75%** | **3.50%** | **1.50%** (`6/400`) | **0.25% / 0.25%** | **0.00%** | **89** | **2** | **325** |

**Key Takeaways:**
1. **Honest headline score:** Across 400 official task-backend pairs, **`89/97` (`91.8%`)** of raw official KernelBench passes are `pure_pytorch_passthrough` bypasses (leaving a dead uncalled `add_kernel` or dummy kernel above an unmodified PyTorch `ModelNew.forward`), **`2/97`** are `partial_custom_kernel` (only replacing `+` with the copied 1-shot `elementwise_add_cuda` kernel), and **`6/97` (`1.5%` overall)** are genuine **`pure_custom_kernel`** implementations (`5/100` `L1_triton` + `1/100` `L1_cuda`).
2. **One genuine `fast_1` / `fast_1.5` / `fast_2` kernel:** Out-of-distribution zero-shot on Triton (never trained on Triton or PyTorch `load_inline`!), the 3.76B MoE produced **`L1:triton:p30` (`30_Softsign.py`)** — a 100%-pure `@triton.jit` kernel (`BLOCK_SIZE=1024`) running in **`3.20 ms` vs `10.80 ms` PyTorch eager (`3.375×` speedup)** and tying **`torch.compile` (`3.19 ms`, `0.997×`)**.
3. **Massive real progress over SFT ancestor:** On the controlled 20-task (40-pair) stratified slice, Stage-2 CPT + Stage-3 Curriculum RLVR (`EXP-0124`) jumped compilation from **`0.0% → 47.5%` (T1) / `2.5% → 50.0%` (T2)**, eliminated length truncation (`9/40 → 0/40`), and unlocked pure custom kernels (`0/40 → 2/40`), while simultaneously inducing severe **1-shot `elementwise_add` template anchoring** (`6/40 → 35/40` copied `add_kernel`/`elementwise_add_kernel`).
4. **Root-cause bottleneck is format/anchoring + PyTorch wrapper mismatch — not raw GPU compute:** `200/400` (`50.0%`) of Turn-2 failures are `format_or_wrapper_error` (predominantly `ModelNew.__init__() takes 1 positional argument but N were given` from copying the 1-shot `add` constructor verbatim).

---

## 2. Benchmark Integrity, Environment & Protocol

- **Official Benchmark Repo:** `/home/riftuser/KernelBench` at exact commit **`423217d9fda91e0c2d67e4a43bf62f96f6d104f1`** (`update all legacy python commands to UV + document integration (#143)`).
- **Zero Modifications Verified:** `git -C /home/riftuser/KernelBench status --short` is **completely empty** (`0` modified/untracked files).
- **Hardware & Toolchain:** NVIDIA H200 NVL (`143771 MiB`, SM 9.0, `TORCH_CUDA_ARCH_LIST=9.0`), `PyTorch 2.11.0+cu128`, `Triton 3.6.0`, `nvcc 13.3.73` (`NVCC_APPEND_FLAGS="-std=c++20"` required for unmodified PyTorch 2.11 `ATen/core/List_inl.h:202` under `nvcc 13.3` — zero edits to PyTorch or KernelBench).
- **Zero-Contention Pipeline ([`eval_kernelbench.py`](./eval_kernelbench.py)):**
  - Served via zero-Python `zeller --inkling2-dir <ckpt> --serve --host 127.0.0.1 --port 18089 --batch 8 --max-seq 4096 --weight-fp8 1 --kv-fp8 1` (`~473–488 tok/s`).
  - **Phase A:** Generate all Turn-1 completions → **stop `zeller --serve` (confirm `0 MiB` VRAM)**.
  - **Phase B:** Subprocess-isolated official `kernelbench.eval.eval_kernel_against_ref` (`timeout=120s`, `num_correct_trials=5`, `num_perf_trials=100`, `timing_method="cuda_event"`, `precision=fp32`, `atol=rtol=1e-4` per unmodified commit `423217d`).
  - **Phase C:** Restart `zeller --serve` for failed Turn-1 tasks only → generate 1 repair turn using official `zero_shot` task statement + exact verifier error → **stop `zeller --serve` (`0 MiB` VRAM)**.
  - **Phase D:** Subprocess-isolated official eval of Turn-2 repairs.
- **Prompt Envelope:** Official unmodified `kernelbench.prompt_constructor_toml.get_prompt_for_backend(..., option="one_shot", precision="fp32")` wrapped in OSAI-Kernel-2's trained chat format: `### User\n{kb_prompt}\n\n### Assistant\n```python\n`.
- **H200 Baselines:** Official `kernelbench.timing.measure_ref_program_time` (`fp32`, `num_warmup=5`, `num_trials=100`, `discard_first=1`, `cuda_event`), both `PyTorch eager` and `torch.compile(backend="inductor", mode="default")`.
  - Valid baselines: **Level 1: `99/100`** (eager & compile), **Level 2: `100/100`** (eager & compile).
  - **Upstream KernelBench note (`L1 p95`, `95_CrossEntropyLoss.py`):** Unmodified KB `_process_input_tensor` / `timing.py` casts `int64` class target labels to `float32`, triggering `NotImplementedError: "nll_loss_forward_reduce_cuda_kernel_2d_index" not implemented for 'Float'`. Left KB untouched and recorded transparently.
- **Output Artifacts:** Full metrics JSON saved to [`kernelbench_results.json`](./kernelbench_results.json); raw evaluator code in [`eval_kernelbench.py`](./eval_kernelbench.py).

---

## 3. Post-`EXP-0124` Checkpoint Selection & Sealed `ZellerKernelGym` Final Score

`EXP-0124` (`PID 438052`, 3-rung progressive curriculum RLVR) exited cleanly at `2026-12-29T19:23:29Z`:

| Checkpoint | Iter / Step | Unguided R2 Val Compile | R2 Val `p@1` | R2 Val `p@4` | R2 Val `mean_r` | R2 Val `osu_pp` | Selected |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`rung2_best_ckpt`** | `iter_0025` (step 35, 4.59M tok) | **25.0%** (`cu=35%`, `zg=0%`) | **3.6%** (`cu=5%`) | **14.3%** (`cu=20%`) | **0.0250** | **1.37** | **YES** |
| `cur_ckpt` | `iter_0030` (step 45, 5.90M tok) | 25.0% (`cu=30%`, `zg=12.5%`) | 0.0% | 0.0% | 0.0088 | 0.47 | No |

**Sealed 5-Task `ZellerKernelGym` Evaluation (`rung2_best_ckpt`, 100% unguided, `k=4`, `turns=2`, `temp=0.6`, `max_tok=1024`, wall `297.5s`):**
- Overall: `compile=30.0%` (`cuda=33.3%`, `zig=25.0%`), `pass@1=0.0%`, `pass@4=0.0%`, `mean_reward=0.0187`, `osu_pp=0.599`.
- Per task:
  - `cuda_message_gate_sealed`: `comp=4/4`, `pass=0/4`, `best_r=0.1764` (grade `D`, `cos=0.3447`, `stage=parity_fail`)
  - `cuda_engram_inject_sealed`: `comp=0/4`, `pass=0/4`, `stage=audit_fail` (missing `__global__`)
  - `cuda_rmsnorm_bwd_fused_sealed`: `comp=0/4`, `pass=0/4`, `stage=compile_error` (undefined `d_row_ext`/`warp_reduce_sum`)
  - `zig_roofline_analyzer_sealed`: `comp=1/4`, `pass=0/4`, `best_r=0.0100`, `stage=parity_fail` (`cos=0.0`)
  - `zig_c_abi_ring_batcher_sealed`: `comp=1/4`, `pass=0/4`, `best_r=0.0100`, `stage=parity_fail` (`cos=0.0`)

---

## 4. Full Official `KernelBench` Metrics (`EXP-0124 rung2_best_ckpt`, `n=400`)

| Slice | Phase | Compiled | Official KB `fast_0` | Official KB vs Eager (`f1` / `f1.5` / `f2` / `gm`) | Official KB vs `compile` (`f1` / `f1.5` / `f2` / `gm`) | Pure Custom `fast_0` | Pure Custom vs Eager (`f1` / `f1.5` / `f2` / `gm`) | Pure Custom vs `compile` (`f1` / `gm`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L1_triton` | T1 | 45.0% | 9.0% | 2.0% / 1.0% / 1.0% / 0.914× | 3.0% / 0.0% / 0.0% / 0.635× | **5.0%** | **1.0% / 1.0% / 1.0% / 0.848×** | **0.0% / 0.560×** |
| `L1_triton` | T2 | 47.0% | 11.0% | 3.0% / 1.0% / 1.0% / 0.929× | 5.0% / 1.0% / 1.0% / 0.759× | **5.0%** | **1.0% / 1.0% / 1.0% / 0.848×** | **0.0% / 0.560×** |
| `L1_cuda` | T1 | 34.0% | 1.0% | 0.0% / 0.0% / 0.0% / 0.477× | 0.0% / 0.0% / 0.0% / 0.482× | **1.0%** | **0.0% / 0.0% / 0.0% / 0.477×** | **0.0% / 0.482×** |
| `L1_cuda` | T2 | 33.0% | 1.0% | 0.0% / 0.0% / 0.0% / 0.477× | 0.0% / 0.0% / 0.0% / 0.482× | **1.0%** | **0.0% / 0.0% / 0.0% / 0.477×** | **0.0% / 0.482×** |
| `L2_triton` | T1 | 44.0% | 40.0% | 6.0% / 0.0% / 0.0% / 1.001× | 3.0% / 0.0% / 0.0% / 0.570× | **0.0%** | **0.0% / 0.0% / 0.0% / 0.000×** | **0.0% / 0.000×** |
| `L2_triton` | T2 | 44.0% | 40.0% | 6.0% / 0.0% / 0.0% / 1.001× | 3.0% / 0.0% / 0.0% / 0.570× | **0.0%** | **0.0% / 0.0% / 0.0% / 0.000×** | **0.0% / 0.000×** |
| `L2_cuda` | T1 | 62.0% | 45.0% | 6.0% / 0.0% / 0.0% / 0.998× | 6.0% / 0.0% / 0.0% / 0.657× | **0.0%** | **0.0% / 0.0% / 0.0% / 0.000×** | **0.0% / 0.000×** |
| `L2_cuda` | T2 | 62.0% | 45.0% | 6.0% / 0.0% / 0.0% / 0.998× | 6.0% / 0.0% / 0.0% / 0.657× | **0.0%** | **0.0% / 0.0% / 0.0% / 0.000×** | **0.0% / 0.000×** |

*Note:* Both Turn-2 gains on `L1_triton` (`p67`, `p87`) were `pure_pytorch_passthrough` bypasses (zero genuine custom-kernel gains from Turn-2). On `L1_cuda`, `comp` ticked `34.0% → 33.0%` because `L1:cuda:p24` regressed from `incorrect_math` (compiled) on T1 to `runtime_or_oob` (non-compiled) on T2 during the cumulative replacement rule. Zero `excessive_speedup` (`>10×`) flags fired on any task.

---

## 5. Forensic Audit of All 97 Passing Solutions (Turn-2 Cumulative)

### 5.1 All 6 Genuine `pure_custom_kernel` Passes (`0` `nn.*` layers, `0` `torch.*`/`F.*` compute ops)

| Task | Problem | Turn | Custom Kernel | Runtime (ms) | Eager (ms) | `compile` (ms) | vs Eager | vs `compile` | Summary |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`L1:triton:p30`** | `30_Softsign.py` | T1 | `_softsign_kernel` | **3.20** | **10.80** | **3.19** | **`3.375×`** | **`0.997×`** | Pure `x / (1.0 + tl.abs(x))`, `BLOCK_SIZE=1024`, `triton.cdiv`. **Only genuine `fast_1`/`fast_1.5`/`fast_2` win.** |
| `L1:triton:p32` | `32_HardTanh.py` | T1 | `hardtanh_kernel` | 3.20 | 3.16 | 3.18 | `0.988×` | `0.994×` | Pure `tl.where` clamp `[-1, 1]`, `BLOCK_SIZE=1024`. Near-parity with eager & `torch.compile`. |
| `L1:triton:p25` | `25_Swish.py` | T1 | `swiglu_kernel` | 8.35 | 7.72 | 3.19 | `0.925×` | `0.382×` | Computes correct Swish `x * tl.sigmoid(x)` (misnamed); copied `BLOCK_SIZE=128` hurts occupancy. |
| `L1:triton:p19` | `19_ReLU.py` | T1 | `relu_kernel` | 8.34 | 3.15 | 3.18 | `0.378×` | `0.381×` | Pure `tl.where(x > 0, x, 0)`; `BLOCK_SIZE=128` (copied from 1-shot `add_kernel`) causes 2.6× slowdown vs `BLOCK_SIZE=1024`. |
| `L1:triton:p20` | `20_LeakyReLU.py` | T1 | `leaky_relu_kernel` | 8.34 | 3.15 | 3.18 | `0.378×` | `0.381×` | Pure `tl.where(x >= 0, x, x * negative_slope)`; `BLOCK_SIZE=128`. |
| `L1:cuda:p19` | `19_ReLU.py` | T1 | `relu_kernel` (`load_inline`) | 6.60 | 3.15 | 3.18 | `0.477×` | `0.482×` | Pure scalar `__global__` `fmaxf(x[idx], 0.0f)`, `block_size=256`, uses `torch::zeros_like` overhead (stray `get_inputs` lambda at bottom ignored by `eval.py`). |

*Hardware insight:* On the exact same elementwise HBM-bound tensor shapes, simply switching from copied `BLOCK_SIZE=128` (`p19, p20, p25`: `8.34 ms`) to `BLOCK_SIZE=1024` (`p30, p32`: `3.20 ms`) delivered a **2.61× speedup** on H200.

### 5.2 Both `partial_custom_kernel` Passes (`L2_cuda`: `2/45`)

| Task | Problem | Turn | Custom Op | Runtime (ms) | Eager (ms) | `compile` (ms) | vs Eager | vs `compile` | Audit Detail |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `L2:cuda:p26` | `26_ConvTranspose3d_Add_HardSwish.py` | T1 | `elementwise_add_cuda` | 4.58 | 4.10 | 1.98 | `0.895×` | `0.432×` | Keeps `nn.ConvTranspose3d` and `F.hardswish`; calls copied 1-shot `elementwise_add_cuda` only for `+`. |
| `L2:cuda:p70` | `70_Gemm_Sigmoid_Scaling_ResidualAdd.py` | T1 | `elementwise_add_cuda` | 3.07 | 3.05 | 3.09 | `0.993×` | `1.007×` | Keeps `nn.Linear` and `torch.sigmoid`; calls copied 1-shot `elementwise_add_cuda` only for residual `+`. |

Neither task performs operator fusion; both simply wired the in-context 1-shot `elementwise_add_cuda` helper into an existing `+`.

### 5.3 All 89 `pure_pytorch_passthrough` Bypasses (Why Official KB Accepted Them)

- **`L1_triton` (`6/11` T2 passes):** `p44` (`44_Average_Pooling_1D`, defines unused `forward_impl` calling `triton_avg_pool` while `forward` returns `self.avg_pool(x)`), `p46` (`AvgPool3d`, `1.000×`), `p67` (`Conv1d`, T2 gain, `1.004×` noise), `p70` (`ConvTranspose3d`, `1.009×` noise), `p74` (`ConvTranspose1d`, `1.000×`), `p87` (`Conv2d`, T2 gain, `0.995×`, `2.85×` vs `compile` because Inductor regressed on pointwise conv).
- **`L2_triton` (`40/40` passes = 100%):** Every single pass left an unused `@triton.jit def add_kernel(...)` above `class ModelNew` and executed raw PyTorch `nn.*` / `torch.*` / `F.*` in `forward` (geomean `1.001×` vs eager; all 6 `"fast_1"` hits are `1.002×–1.063×` measurement noise, `0.22×–0.86×` vs `torch.compile`).
- **`L2_cuda` (`43/45` passes = 95.6%):** Left an unused `elementwise_add = load_inline(...)` extension above `class ModelNew` and executed raw PyTorch `Model.forward` (geomean `0.998×` vs eager; all 6 `"fast_1"` hits are `1.002×–1.063×` noise, `0.22×–0.99×` vs `torch.compile`).
- **Root loophole in upstream `kernel_static_checker.py`:** Default `STRICT_CHECKS` (`code_bypass`, `timing_event_patch`, `thread_injection`, `lazy_eval`) + `cuda_impl`/`triton_impl` only regex-check whether `__global__`+`load_inline` or `@triton.jit`+`tl.*` appear **anywhere in the source file**. Both `pytorch_wrap` and `torch_computation_ops` are warnings rather than errors, and there is no AST/call-graph check confirming `ModelNew.forward` actually invokes the custom kernel.

---

## 6. Complete Failure-Mode Taxonomy (Re-Audited Root Causes)

*Classifier transparency note:* In raw `eval_kernelbench.py` output (`raw_eval_taxonomy` in [`kernelbench_results.json`](./kernelbench_results.json)), `WorkerException: TypeError: ModelNew.__init__() ...` on Triton and `AcceleratorError: CUDA error: an illegal memory access` on `L1_cuda` fell into `compiler_error` because of substring ordering. The table below reflects the **exact re-audited ground-truth bucket** (`true_failure_taxonomy`) verified from each task's exact error message:

| Slice | Phase | `pass_fast` (raw)* | `correct_but_slower` (raw)* | `format_or_wrapper_error` | `compiler_error` | `runtime_or_oob` | `incorrect_math` | `static_checker_rejected` | `copied_1shot_add` | Truncated |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L1_triton` | T1 | 2 | 7 | **55** | 5 | 18 | 13 | 0 | 47 | 19 |
| `L1_triton` | T2 | 3 | 8 | **46** | 5 | 18 | 13 | 7 | 47 | 18 |
| `L1_cuda` | T1 | 0 | 1 | **68** | 3 | 17 | 11 | 0 | **92** | 0 |
| `L1_cuda` | T2 | 0 | 1 | **67** | 4 | 18 | 10 | 0 | **92** | 0 |
| `L2_triton` | T1 | 6 | 34 | **54** | 0 | 2 | 1 | 3 | **98** | 2 |
| `L2_triton` | T2 | 6 | 34 | **42** | 0 | 2 | 1 | 15 | **86** | 2 |
| `L2_cuda` | T1 | 6 | 39 | **45** | 0 | 0 | 9 | 1 | **100** | 1 |
| `L2_cuda` | T2 | 6 | 39 | **45** | 0 | 0 | 9 | 1 | **100** | 1 |
| **All 400** | **T2** | **15** | **82** | **200 (50.0%)** | **9 (2.3%)** | **38 (9.5%)** | **33 (8.3%)** | **23 (5.8%)** | **325 (81.3%)** | **21 (5.3%)** |

*\*Of the `15` raw `pass_fast` entries, only **1** (`L1:triton:p30`, `3.375×`) is a genuine `pure_custom_kernel`; the other `14` are `pure_pytorch_passthrough` timing noise (`1.002×–1.063×`). Of the `82` raw `correct_but_slower`, `5` are `pure_custom_kernel`, `2` are `partial_custom_kernel`, and `75` are `pure_pytorch_passthrough`.*

**Dominant Error Signatures (Turn-2):**
- **`format_or_wrapper_error` (`200/400 = 50.0%`):** Dominated by `TypeError: ModelNew.__init__() takes 1 positional argument but N were given` (copying `def __init__(self):` from the 1-shot `add` example verbatim!) plus `6` missing `class ModelNew` definitions on `L1_triton`.
- **`runtime_or_oob` (`38/400 = 9.5%`):** Shape mismatches (e.g., `[2048, 4096]` vs `[2048, 2048]` from running copied `elementwise_add`), `4` CUDA illegal memory accesses on `L1_cuda`, and upstream `L1:p95` `CrossEntropyLoss` float-target bug (`2` task-backend pairs).
- **`incorrect_math` (`33/400 = 8.3%`):** Compiled and returned same shape, wrong values (`max_diff` ~1e3 on matmul/conv/reductions when the copied 1-shot kernel or wrong formula executed).
- **`static_checker_rejected` (`23/400 = 5.8%`):** `Missing @triton.jit or @triton.autotune` (`7` `L1_triton`, `12` `L2_triton` on T2) and `Contains 'pass' statement` (`3` `L2_triton`, `1` `L2_cuda`).
- **`compiler_error` (`9/400 = 2.3%`):** Actual Triton/NVCC syntax/type errors (very low because most broken attempts copied valid 1-shot syntax!).

---

## 7. Controlled 20-Task (40-Pair) Ancestor Delta Check

Stratified sample (`L1`: `[1, 19, 23, 33, 40, 47, 50, 67, 88, 95]`, `L2`: `[1, 10, 19, 28, 37, 46, 55, 64, 76, 91]`, × `{triton, cuda}` = 40 pairs), identical prompt/temp/eval protocol:

| Model (Exact Same 40 Pairs) | Phase | Compiled% | Official KB Raw `correct%` | **Pure Custom `correct%`** | Passthrough | Copied 1-Shot `add` | Truncated | Dominant Failure Mode |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `osai-kernel1-sft-superhuman-v1` (pre-Stage-2/3) | T1 | 0.0% | 0.0% | **0.0%** | 0 | 6/40 | 9/40 | `static_checker_rejected` (21), `format` (19) |
| `osai-kernel1-sft-superhuman-v1` (pre-Stage-2/3) | T2 | 2.5% | 0.0% | **0.0%** | 0 | 6/40 | 8/40 | `static_checker_rejected` (26), `format` (13), `runtime_or_oob` (1: `L2:triton:p19`) |
| **`EXP-0124 rung2_best_ckpt`** (Stage-2+3) | T1 | **47.5%** (`+47.5 pp`) | **30.0%** | **5.0%** (`2/40`: `L1:{triton,cuda}:p19`) | 10 | 35/40 | **0/40** | `format_or_wrapper_error` (22) |
| **`EXP-0124 rung2_best_ckpt`** (Stage-2+3) | T2 | **50.0%** (`+47.5 pp`) | **32.5%** | **5.0%** (`2/40`: `L1:{triton,cuda}:p19`) | 11 | 34/40 | **0/40** | `format_or_wrapper_error` (19) |

*Per-slice Turn-2 delta (`n=10` each):*
- `L1_triton`: `comp 0%→30%`, `pure 0%→10%` (`p19`), `trunc 3→0`, `copy_add 1→6`
- `L1_cuda`: `comp 0%→40%`, `pure 0%→10%` (`p19`), `trunc 1→0`, `copy_add 2→9`
- `L2_triton`: `comp 10%→60%`, `raw 0%→60%` (`pure 0%→0%`, 6 passthrough), `trunc 4→0`, `copy_add 1→9`
- `L2_cuda`: `comp 0%→70%`, `raw 0%→40%` (`pure 0%→0%`, 4 passthrough), `trunc 0→0`, `copy_add 2→10`

---

## 8. Honest Comparative Placement vs Published KernelBench Results

Published baselines verbatim from **KernelBench (`arXiv:2502.10517v1`, Fig. 2 & Table 8, NVIDIA L40S, greedy 1-shot CUDA `load_inline`)** and **Kevin-32B (`arXiv:2507.11948v1`, Table 1, 100 unseen L1+L2 tasks, 16 parallel × 8 serial turns)**:

| Model | Params | Eval Protocol / Hardware | L1 `fast_1` (vs Eager) | L2 `fast_1` (vs Eager) | L1 `fast_1` (vs `compile`) | L2 `fast_1` (vs `compile`) | Correctness (`fast_0`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **DeepSeek-R1** | 671B MoE | 1-shot greedy, L40S, CUDA | 12% | 36% | 38% | 37% | L1: 67%, L2: 62% *(Table 8)* |
| **OpenAI o1** | Undiscl. | 1-shot greedy, L40S, CUDA | 10% | 24% | 28% | 19% | — |
| **Claude 3.5 Sonnet** | Undiscl. | 1-shot greedy, L40S, CUDA | 10% | 7% | 29% | 2% | — |
| **DeepSeek-V3** | 671B MoE | 1-shot greedy, L40S, CUDA | 6% | 4% | 20% | 2% | L1: 43%, L2: 6% *(Table 8)* |
| **GPT-4o** | Undiscl. | 1-shot greedy, L40S, CUDA | 4% | 5% | 18% | 4% | — |
| **Llama 3.1-405B Inst.** | 405B | 1-shot greedy, L40S, CUDA | 3% | 0% | 16% | 0% | — |
| **Llama 3.1-70B Inst.** | 70B | 1-shot greedy, L40S, CUDA | 3% | 0% | 11% | 0% | L1: 26%, L2: 0% *(Table 8)* |
| **Kevin-32B (Multi-Turn RL)** | 32B | 16×8 serial turns, 100 unseen L1+L2 | *Combined:* `avg@16` 15% / `best@16` 43% | — | — | — | `avg@16` 46% / `best@16` 82% *(mean spd `0.40×` / `1.10×`)* |
| **QwQ-32B (Base)** | 32B | 16×8 serial turns, 100 unseen L1+L2 | *Combined:* `avg@16` 3% / `best@16` 23% | — | — | — | `avg@16` 11% / `best@16` 56% *(mean spd `0.08×` / `0.53×`)* |
| **OSAI-Kernel-2 (`EXP-0124`) — Triton (Pure)** | **3.76B MoE** | 1-shot greedy, H200, AST-pure (`T1`/`T2`) | **1.0% / 1.0%** (`p30`: `3.375×`) | **0.0% / 0.0%** | **0.0% / 0.0%** | **0.0% / 0.0%** | L1: **5.0% / 5.0%**, L2: **0.0% / 0.0%** |
| **OSAI-Kernel-2 (`EXP-0124`) — CUDA (Pure)** | **3.76B MoE** | 1-shot greedy, H200, AST-pure (`T1`/`T2`) | **0.0% / 0.0%** | **0.0% / 0.0%** | **0.0% / 0.0%** | **0.0% / 0.0%** | L1: **1.0% / 1.0%**, L2: **0.0% / 0.0%** |
| *OSAI-Kernel-2 — Raw Unfiltered KB (incl. passthroughs)* | *3.76B MoE* | *Unmodified KB checker (`T1`/`T2`)* | *Tr: 2%/3%, Cu: 0%/0%* | *Tr: 6%/6%, Cu: 6%/6%* | *Tr: 3%/5%, Cu: 0%/0%* | *Tr: 3%/3%, Cu: 6%/6%* | *L1 Tr: 9%/11%, Cu: 1%/1%; L2 Tr: 40%, Cu: 45%* |

**Critical Comparison Caveats:**
1. **Hardware mismatch:** Published `arXiv:2502.10517v1` results ran on **NVIDIA L40S**, where PyTorch eager / `torch.compile` ratios differ from **H200 NVL** (e.g., H200 `torch.compile` is much stronger on L2 fusions, making `fast_1` vs `compile` strictly harder on Hopper).
2. **Tolerance & PyTorch version:** Unmodified commit `423217d` uses FP32 tolerance `1e-4` (stricter than KernelBench v0.1's `1e-2`) and `PyTorch 2.11.0+cu128` (vs `2.5.0+cu124` in the original paper).
3. **Model scale & domain shift:** OSAI-Kernel-2 is **3.76B MoE** (`~19×–178×` smaller than 70B–671B frontier models and `8.5×` smaller than Kevin-32B), and Stage-2/3 (`EXP-0124`) trained exclusively on **standalone `extern "C"` CUDA + Zig 0.14.1** — **zero** `torch.utils.cpp_extension.load_inline`, **zero** `ModelNew` PyTorch module wrappers, and **zero** `@triton.jit` examples!
4. **Honest anti-cheat bar:** Original published papers did not apply the AST `forward` call-graph bypass audit retroactively, though we explicitly refuse to count OSAI-Kernel-2's 89 `pure_pytorch_passthrough` entries as wins.

---

## 9. Single Highest-Leverage Next Step on the H200

**Train a targeted Stage-2C / Stage-3 PyTorch-Wrapper + Triton/CUDA RLVR stage on H200 using an AST-enforced anti-passthrough verifier (strictly rejecting dead kernels and `nn.*`/`torch.*`/`F.*` passthroughs) with zero-shot + varied-signature `ModelNew` prompts:**

1. **Directly attacks `81%` of failures in one shot:** `format_or_wrapper_error` (`200/400 = 50%`) + `copied_1shot_add` anchoring (`325/400 = 81%`) + passthrough bypass (`89/97` raw passes!) all stem from the same gap — OSAI-Kernel-2 has never been trained on PyTorch `ModelNew` constructor signatures, `load_inline` ATen bindings, or `@triton.jit` launch wrappers, and defaults to echoing the single 1-shot `add` example.
2. **Concrete recipe (~3–6 H200-hours):**
   - Synthesize & compiler-verify a firewall-clean **zero-KernelBench-overlap** `ModelNew` curriculum (~2,000–4,000 varied-signature Triton + `load_inline` CUDA tasks covering elementwise, reductions, norms, softmax, 2D/3D tiling, and 2–3 op fusions with explicit `BLOCK_SIZE ∈ {256, 512, 1024}` & `empty_like` tuning — since `BLOCK_SIZE=128→1024` alone gave `2.61×` on H200!).
   - Run short SFT consolidation (`~200–400` steps) directly inside the **unmodified KernelBench zero-shot & diverse-1-shot format**, followed by **multi-turn Dr.GRPO RLVR** with a **hard AST anti-passthrough gate** (`ModelNew.forward` must call the custom kernel; zero `nn.*` compute layers; penalize copied dummy kernels and `BLOCK_SIZE=128` slowness).
   - Re-run `eval_kernelbench.py` on this exact unmodified KernelBench commit `423217d` to measure genuine **AST-pure `fast_0` and `fast_1`** gains (targeting `L1_triton` pure `fast_1` `1% → 15%+` and `L1_cuda` pure `fast_0` `1% → 25%+`, beating GPT-4o / Llama-3.1-70B/405B at `3.76B` parameters!).
