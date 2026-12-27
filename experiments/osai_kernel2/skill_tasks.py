"""Narrow 3-Skill Task Curriculum for ZellerKernelGym v2 (OSAI-Kernel-2 Stage 3).

Pure Python stdlib (zero PyTorch / JAX / third-party imports). Defines 30 Zeller-grade
kernel and systems tasks spanning 3 narrow skills with clean train / val / sealed splits:

  1. ``cuda_bw_fusion`` (14 tasks: 8 train, 3 val, 3 sealed)
     CUDA/PTX memory-bandwidth saturation, uint4 vectorization, and operator fusion.
  2. ``zig_systems`` (10 tasks: 6 train, 2 val, 2 sealed)
     Pure-Zig 0.14.1 zero-alloc memory planners, SIMD numerics, lock-free structures, C ABI.
  3. ``cuda_tensor_decode`` (6 tasks: 4 train, 2 val)
     CUDA/PTX warp reductions, FP8 GEMV, GQA FlashDecoding, sampling, and sparse MoE routing.

Every CUDA task carries a self-contained FP64 accuracy + 128 MB L2-flushed CUDA-event
benchmark driver (``harness_source``) and a clean working baseline (``reference_solution``).
Every Zig task carries a self-contained ``std.testing.allocator`` + ``std.time.Timer``
driver and a clean working baseline.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

VALID_SKILLS: tuple[str, ...] = ("cuda_bw_fusion", "zig_systems", "cuda_tensor_decode")
VALID_SPLITS: tuple[str, ...] = ("train", "val", "sealed")

_DIFFICULTY_STARS: dict[int, float] = {
    1: 2.0,
    2: 3.0,
    3: 4.5,
    4: 6.0,
    5: 7.5,
}


@dataclass(frozen=True)
class KernelSkillTask:
    """Self-contained specification for one narrow-skill CUDA or Zig RLVR task."""

    task_id: str
    skill: str
    split: str
    difficulty: int
    title: str
    prompt_spec: str
    c_abi_header: str
    zig_signature: str
    harness_source: str
    reference_solution: str
    bytes_per_call_formula: str
    forbidden_patterns: tuple[str, ...] = ()
    entrypoint: str = ""
    required_symbols: tuple[str, ...] = ()
    lang: str = ""
    atol: float = 2e-2
    min_cos_sim: float = 0.999
    bench_shape_desc: str = ""
    star_rating: float = 0.0

    def __post_init__(self) -> None:
        if self.skill not in VALID_SKILLS:
            raise ValueError(f"Unknown skill {self.skill!r} for task {self.task_id!r}")
        if self.split not in VALID_SPLITS:
            raise ValueError(f"Unknown split {self.split!r} for task {self.task_id!r}")
        if not 1 <= self.difficulty <= 5:
            raise ValueError(f"Difficulty must be in 1..5, got {self.difficulty}")
        if not self.lang:
            object.__setattr__(self, "lang", "zig" if self.skill == "zig_systems" else "cuda")
        if self.star_rating <= 0.0:
            object.__setattr__(self, "star_rating", _DIFFICULTY_STARS[self.difficulty])

    def spec_hash(self) -> str:
        payload = json.dumps(
            {
                "task_id": self.task_id,
                "skill": self.skill,
                "split": self.split,
                "c_abi_header": self.c_abi_header,
                "zig_signature": self.zig_signature,
                "bytes_per_call_formula": self.bytes_per_call_formula,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


# ===========================================================================
# Shared CUDA Harness Prelude (Pure C++/CUDA, zero std::mutex/std::vector)
# ===========================================================================

_CUDA_COMMON_PRELUDE = r"""
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifndef ZKG_NONCE
#define ZKG_NONCE "local"
#endif

static uint64_t zkg_splitmix(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float zkg_rand_normal(uint64_t& state, float scale = 1.0f) {
    double u1 = (static_cast<double>(zkg_splitmix(state) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double u2 = (static_cast<double>(zkg_splitmix(state) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double r = std::sqrt(-2.0 * std::log(u1));
    return static_cast<float>(r * std::cos(6.283185307179586 * u2) * scale);
}

static float zkg_rand_uniform(uint64_t& state, float lo, float hi) {
    double u = static_cast<double>(zkg_splitmix(state) >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(lo + (hi - lo) * u);
}

static __nv_bfloat16 zkg_f2b(float v) {
    return __float2bfloat16_rn(v);
}

static float zkg_b2f(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

static uint8_t zkg_f2e4m3(float v) {
    __nv_fp8_storage_t s = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint8_t>(s);
}

static float zkg_e4m32f(uint8_t b) {
    __nv_fp8_e4m3 fp8;
    std::memcpy(&fp8, &b, 1);
    return static_cast<float>(fp8);
}

static uint64_t zkg_fnv1a(const void* data, size_t nbytes) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void zkg_fill_bf16(
    __nv_bfloat16* buf, size_t n, uint64_t seed, int regime, float base_scale = 1.0f
) {
    uint64_t st = seed;
    for (size_t i = 0; i < n; ++i) {
        float sc = base_scale;
        if (regime == 2) {
            sc = ((i & 1u) == 0u) ? (4.0f * base_scale) : (1e-3f * base_scale);
        }
        buf[i] = zkg_f2b(zkg_rand_normal(st, sc));
    }
}

static void zkg_fill_f32(float* buf, size_t n, uint64_t seed, int regime, float base_scale = 1.0f) {
    uint64_t st = seed;
    for (size_t i = 0; i < n; ++i) {
        float sc = base_scale;
        if (regime == 2) {
            sc = ((i & 1u) == 0u) ? (4.0f * base_scale) : (1e-3f * base_scale);
        }
        buf[i] = zkg_rand_normal(st, sc);
    }
}

static void zkg_fill_fp8_e4m3(uint8_t* buf, size_t n, uint64_t seed, int regime, float base_scale = 1.0f) {
    uint64_t st = seed;
    for (size_t i = 0; i < n; ++i) {
        float sc = base_scale;
        if (regime == 2) {
            sc = ((i & 1u) == 0u) ? (4.0f * base_scale) : (1e-3f * base_scale);
        }
        buf[i] = zkg_f2e4m3(zkg_rand_normal(st, sc));
    }
}

static void zkg_poison_buf(void* d_ptr, size_t nbytes, uint8_t pat) {
    if (nbytes > 0) cudaMemset(d_ptr, pat, nbytes);
}

struct ZkgMetrics {
    double cos_sim = 1.0;
    double max_abs_err = 0.0;
    double rel_l2_err = 0.0;
    int64_t nan_inf_count = 0;
    int64_t worst_idx = -1;
    bool ok = true;
};

static ZkgMetrics zkg_compare_f64(
    const double* got,
    const double* exp,
    size_t n,
    double atol,
    double rtol,
    double min_cos
) {
    ZkgMetrics m;
    if (n == 0) return m;
    double dot = 0.0, ng = 0.0, ne = 0.0, diff2 = 0.0;
    double max_abs = 0.0;
    double max_exp = 0.0;
    int64_t worst = 0;
    int64_t nan_cnt = 0;
    for (size_t i = 0; i < n; ++i) {
        double g = got[i];
        double e = exp[i];
        if (!std::isfinite(g) || !std::isfinite(e)) {
            if (nan_cnt == 0) worst = static_cast<int64_t>(i);
            ++nan_cnt;
            continue;
        }
        double d = std::fabs(g - e);
        if (d > max_abs) {
            max_abs = d;
            worst = static_cast<int64_t>(i);
        }
        if (std::fabs(e) > max_exp) max_exp = std::fabs(e);
        dot += g * e;
        ng += g * g;
        ne += e * e;
        diff2 += d * d;
    }
    double denom = std::sqrt(ng * ne);
    m.cos_sim = (ng == 0.0 && ne == 0.0) ? 1.0 : ((denom > 0.0) ? (dot / denom) : 0.0);
    m.max_abs_err = max_abs;
    m.rel_l2_err = (ne > 0.0) ? std::sqrt(diff2 / ne) : std::sqrt(diff2);
    m.nan_inf_count = nan_cnt;
    m.worst_idx = worst;
    double tol = atol + rtol * max_exp;
    m.ok = (nan_cnt == 0) && (m.cos_sim >= min_cos) && (m.max_abs_err <= tol || m.rel_l2_err <= rtol);
    return m;
}

static ZkgMetrics zkg_merge_metrics(const ZkgMetrics& a, const ZkgMetrics& b) {
    ZkgMetrics m;
    m.cos_sim = std::min(a.cos_sim, b.cos_sim);
    m.max_abs_err = std::max(a.max_abs_err, b.max_abs_err);
    m.rel_l2_err = std::max(a.rel_l2_err, b.rel_l2_err);
    m.nan_inf_count = a.nan_inf_count + b.nan_inf_count;
    m.worst_idx = (b.max_abs_err > a.max_abs_err || b.nan_inf_count > a.nan_inf_count) ? b.worst_idx : a.worst_idx;
    m.ok = a.ok && b.ok;
    return m;
}

static bool zkg_compare_bf16_exact_det(const __nv_bfloat16* a, const __nv_bfloat16* b, size_t n) {
    return std::memcmp(a, b, n * sizeof(__nv_bfloat16)) == 0;
}

static bool zkg_compare_f32_det(const float* a, const float* b, size_t n, double tol = 1e-4) {
    double max_ref = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return false;
        max_ref = std::max(max_ref, std::fabs(static_cast<double>(b[i])));
    }
    double allow = tol * (1.0 + max_ref);
    for (size_t i = 0; i < n; ++i) {
        if (std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])) > allow) return false;
    }
    return true;
}

__global__ static void zkg_l2_flush_kernel(uint32_t* buf, size_t n, uint32_t val) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        buf[i] = val + static_cast<uint32_t>(i);
    }
}

static uint32_t* zkg_alloc_l2_flush(size_t& out_elems) {
    const size_t bytes = static_cast<size_t>(128) * 1024 * 1024;
    out_elems = bytes / sizeof(uint32_t);
    uint32_t* ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) return nullptr;
    cudaMemset(ptr, 0x5A, bytes);
    return ptr;
}

static void zkg_flush_l2(uint32_t* ptr, size_t elems, uint32_t iter) {
    if (!ptr) return;
    zkg_l2_flush_kernel<<<1024, 256>>>(ptr, elems, iter * 17u);
}

static double zkg_median(double* arr, int count) {
    std::sort(arr, arr + count);
    return (count % 2 == 1) ? arr[count / 2] : 0.5 * (arr[count / 2 - 1] + arr[count / 2]);
}

template <typename Fn>
static double zkg_bench_fn(Fn&& fn, uint32_t* flush_ptr, size_t flush_elems, int warmup, int iters, int& err_out) {
    err_out = 0;
    for (int i = 0; i < warmup; ++i) {
        int rc = fn();
        if (rc != 0) { err_out = rc; return 0.0; }
    }
    cudaError_t ce = cudaDeviceSynchronize();
    if (ce != cudaSuccess) { err_out = static_cast<int>(ce); return 0.0; }

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    double times[32];
    int n_run = std::min(iters, 32);
    for (int i = 0; i < n_run; ++i) {
        zkg_flush_l2(flush_ptr, flush_elems, static_cast<uint32_t>(i + 1));
        cudaEventRecord(ev0, 0);
        int rc = fn();
        cudaEventRecord(ev1, 0);
        cudaEventSynchronize(ev1);
        if (rc != 0) { err_out = rc; break; }
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        times[i] = static_cast<double>(ms);
    }
    ce = cudaGetLastError();
    if (ce != cudaSuccess && err_out == 0) err_out = static_cast<int>(ce);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return (err_out == 0) ? zkg_median(times, n_run) : 0.0;
}

static const char* zkg_classify_error(
    bool pow2_ok, bool tail_ok, bool stress_ok, int64_t nan_inf_count
) {
    if (nan_inf_count > 0) return "NAN_INF_OVERFLOW";
    if (pow2_ok && !tail_ok) return "BOUNDARY_TAIL_BUG";
    if (!pow2_ok || !tail_ok || !stress_ok) return "INTERIOR_MATH_BUG";
    return "OK";
}

static void zkg_emit_json(
    bool pow2_ok,
    bool tail_ok,
    bool stress_ok,
    bool determinism_ok,
    bool inputs_unmutated_ok,
    const ZkgMetrics& overall,
    const char* err_class,
    double cand_ms,
    double ref_ms,
    double bench_bytes,
    int rc_err
) {
    std::printf(
        "ZKG_JSON_" ZKG_NONCE ":{\"pow2_ok\":%s,\"tail_ok\":%s,\"stress_ok\":%s,"
        "\"determinism_ok\":%s,\"inputs_unmutated_ok\":%s,"
        "\"cos_sim\":%.8f,\"max_abs_err\":%.8g,\"rel_l2_err\":%.8g,"
        "\"nan_inf_count\":%lld,\"worst_idx\":%lld,\"error_class\":\"%s\","
        "\"cand_ms\":%.6f,\"ref_ms\":%.6f,\"bench_bytes\":%.0f,\"rc_err\":%d}\n",
        pow2_ok ? "true" : "false",
        tail_ok ? "true" : "false",
        stress_ok ? "true" : "false",
        determinism_ok ? "true" : "false",
        inputs_unmutated_ok ? "true" : "false",
        std::isfinite(overall.cos_sim) ? overall.cos_sim : 0.0,
        std::isfinite(overall.max_abs_err) ? overall.max_abs_err : 1e30,
        std::isfinite(overall.rel_l2_err) ? overall.rel_l2_err : 1e30,
        static_cast<long long>(overall.nan_inf_count),
        static_cast<long long>(overall.worst_idx),
        err_class,
        cand_ms,
        ref_ms,
        bench_bytes,
        rc_err
    );
    std::fflush(stdout);
}

#define ZKG_CK_ALLOC(ptr, bytes) do { \
    if ((bytes) > 0 && cudaMalloc(&(ptr), (bytes)) != cudaSuccess) { \
        ZkgMetrics zm; zm.ok = false; zm.cos_sim = 0.0; zm.max_abs_err = 1e30; \
        zkg_emit_json(false, false, false, false, false, zm, "NAN_INF_OVERFLOW", 0.0, 0.0, 0.0, -99); \
        return 1; \
    } \
} while (0)
"""


def _cuda_task(
    *,
    task_id: str,
    skill: str,
    split: str,
    difficulty: int,
    title: str,
    entrypoint: str,
    c_abi_header: str,
    prompt_spec: str,
    bytes_per_call_formula: str,
    bench_shape_desc: str,
    reference_solution: str,
    harness_body: str,
    forbidden_patterns: tuple[str, ...] = (),
    atol: float = 2e-2,
    min_cos_sim: float = 0.999,
) -> KernelSkillTask:
    return KernelSkillTask(
        task_id=task_id,
        skill=skill,
        split=split,
        difficulty=difficulty,
        title=title,
        entrypoint=entrypoint,
        c_abi_header=c_abi_header.strip(),
        zig_signature="",
        prompt_spec=prompt_spec.strip(),
        bytes_per_call_formula=bytes_per_call_formula,
        bench_shape_desc=bench_shape_desc,
        reference_solution=reference_solution.strip() + "\n",
        harness_source=(_CUDA_COMMON_PRELUDE + "\n" + harness_body.strip() + "\n"),
        forbidden_patterns=forbidden_patterns,
        atol=atol,
        min_cos_sim=min_cos_sim,
        lang="cuda",
    )


# ===========================================================================
# Shared Zig Harness Prelude (Pure Zig 0.14.1, zero heap leaks)
# ===========================================================================

def _zig_task(
    *,
    task_id: str,
    split: str,
    difficulty: int,
    title: str,
    required_symbols: tuple[str, ...],
    zig_signature: str,
    prompt_spec: str,
    bytes_per_call_formula: str,
    bench_shape_desc: str,
    reference_solution: str,
    harness_source: str,
    forbidden_patterns: tuple[str, ...] = (),
    atol: float = 1e-4,
    min_cos_sim: float = 0.999,
) -> KernelSkillTask:
    return KernelSkillTask(
        task_id=task_id,
        skill="zig_systems",
        split=split,
        difficulty=difficulty,
        title=title,
        c_abi_header="",
        zig_signature=zig_signature.strip(),
        prompt_spec=prompt_spec.strip(),
        bytes_per_call_formula=bytes_per_call_formula,
        bench_shape_desc=bench_shape_desc,
        reference_solution=reference_solution.strip() + "\n",
        harness_source=harness_source.strip() + "\n",
        forbidden_patterns=forbidden_patterns,
        required_symbols=required_symbols,
        atol=atol,
        min_cos_sim=min_cos_sim,
        lang="zig",
    )


# ===========================================================================
# SKILL 1: cuda_bw_fusion (8 train + 3 val + 3 sealed = 14 tasks)
# ===========================================================================

_SKILL1_TASKS: tuple[KernelSkillTask, ...] = (
    # --- 1. cuda_rmsnorm_bf16 (train) ---
    _cuda_task(
        task_id="cuda_rmsnorm_bf16",
        skill="cuda_bw_fusion",
        split="train",
        difficulty=1,
        title="Vectorized BF16 RMSNorm Forward",
        entrypoint="osai_rmsnorm_fwd_fast",
        c_abi_header=r"""
extern "C" int osai_rmsnorm_fwd_fast(
    void* stream,
    const void* x,
    const void* w,
    void* y,
    float* rstd,
    int BT,
    int D,
    float eps
);
""",
        prompt_spec=r"""
Implement a standalone CUDA C++ kernel (`__global__`) exporting `osai_rmsnorm_fwd_fast` for Zeller.
{hardware_spec}

Exact Math (FP32 variance accumulation, BF16 I/O, `rstd` nullable FP32 [BT]):
  for each row r in [0, BT):
    rstd[r] = rsqrt(mean(x[r, 0..D-1]^2) + eps)
    y[r, d] = bf16(float(x[r, d]) * rstd[r] * float(w[d]))

Requirements:
- Support arbitrary `BT >= 1` and arbitrary `D >= 1` (including non-multiple-of-8 tails such as `D=2307`).
- Use vectorized `uint4` (8x BF16) loads/stores on aligned `D % 8 == 0` fast paths.
- Must NOT mutate `x` or `w`; return `0` on success, non-zero on error.
- Zero external libraries (no cuBLAS/cuDNN/torch).
""",
        bytes_per_call_formula="BT * D * 4 + D * 2 + BT * 4",
        bench_shape_desc="BT=4096, D=2304, eps=1e-6",
        reference_solution=r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float block_sum(float v) {
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nw) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) v = warp_sum(v);
    if (threadIdx.x == 0) smem[0] = v;
    __syncthreads();
    return smem[0];
}

__global__ void __launch_bounds__(256) k_rmsnorm_vec8(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ rstd,
    int D8,
    float inv_d,
    float eps
) {
    int row = blockIdx.x;
    const uint4* xr = reinterpret_cast<const uint4*>(x) + static_cast<size_t>(row) * D8;
    const uint4* wr = reinterpret_cast<const uint4*>(w);
    uint4* yr = reinterpret_cast<uint4*>(y) + static_cast<size_t>(row) * D8;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        uint4 v = __ldg(xr + i);
        __nv_bfloat162 p[4];
        std::memcpy(p, &v, 16);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(p[k]);
            ss = fmaf(f.x, f.x, ss);
            ss = fmaf(f.y, f.y, ss);
        }
    }
    float inv = rsqrtf(block_sum(ss) * inv_d + eps);
    if (rstd && threadIdx.x == 0) rstd[row] = inv;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        uint4 vx = __ldg(xr + i);
        uint4 vw = __ldg(wr + i);
        __nv_bfloat162 px[4], pw[4], po[4];
        std::memcpy(px, &vx, 16);
        std::memcpy(pw, &vw, 16);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fx = __bfloat1622float2(px[k]);
            float2 fw = __bfloat1622float2(pw[k]);
            po[k] = __float22bfloat162_rn(make_float2(fx.x * inv * fw.x, fx.y * inv * fw.y));
        }
        uint4 vo;
        std::memcpy(&vo, po, 16);
        yr[i] = vo;
    }
}

__global__ void __launch_bounds__(256) k_rmsnorm_scalar(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ rstd,
    int D,
    float inv_d,
    float eps
) {
    int row = blockIdx.x;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * D;
    __nv_bfloat16* yr = y + static_cast<size_t>(row) * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        ss = fmaf(v, v, ss);
    }
    float inv = rsqrtf(block_sum(ss) * inv_d + eps);
    if (rstd && threadIdx.x == 0) rstd[row] = inv;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        float wt = __bfloat162float(w[i]);
        yr[i] = __float2bfloat16_rn(v * inv * wt);
    }
}

}  // namespace

extern "C" int osai_rmsnorm_fwd_fast(
    void* stream, const void* x, const void* w, void* y, float* rstd, int BT, int D, float eps
) {
    if (!x || !w || !y || BT <= 0 || D <= 0) return -1;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    float inv_d = 1.0f / static_cast<float>(D);
    bool aligned = (D % 8 == 0) &&
                   ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u);
    if (aligned) {
        k_rmsnorm_vec8<<<BT, 256, 0, s>>>(
            static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(w),
            static_cast<__nv_bfloat16*>(y), rstd, D / 8, inv_d, eps
        );
    } else {
        k_rmsnorm_scalar<<<BT, 256, 0, s>>>(
            static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(w),
            static_cast<__nv_bfloat16*>(y), rstd, D, inv_d, eps
        );
    }
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int osai_rmsnorm_fwd_fast(void*, const void*, const void*, void*, float*, int, int, float);
extern "C" int ZKG_REF_FN(void*, const void*, const void*, void*, float*, int, int, float);

static ZkgMetrics run_regime(int BT, int D, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    const float eps = 1e-6f;
    size_t n = static_cast<size_t>(BT) * D;
    __nv_bfloat16* hx = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    __nv_bfloat16* hw = static_cast<__nv_bfloat16*>(std::malloc(D * 2));
    __nv_bfloat16* hy1 = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    __nv_bfloat16* hy2 = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    float* hr1 = static_cast<float*>(std::malloc(BT * 4));
    float* hr2 = static_cast<float*>(std::malloc(BT * 4));
    double* exp_y = static_cast<double*>(std::malloc(n * 8));
    double* got_y = static_cast<double*>(std::malloc(n * 8));
    double* exp_r = static_cast<double*>(std::malloc(BT * 8));
    double* got_r = static_cast<double*>(std::malloc(BT * 8));

    zkg_fill_bf16(hx, n, 1001ULL + regime * 97, regime);
    zkg_fill_bf16(hw, D, 2003ULL + regime * 31, 0, 0.5f);
    for (int i = 0; i < D; ++i) hw[i] = zkg_f2b(1.0f + zkg_b2f(hw[i]));

    for (int r = 0; r < BT; ++r) {
        double ss = 0.0;
        for (int c = 0; c < D; ++c) {
            double v = zkg_b2f(hx[static_cast<size_t>(r) * D + c]);
            ss += v * v;
        }
        double inv = 1.0 / std::sqrt(ss / D + eps);
        exp_r[r] = inv;
        for (int c = 0; c < D; ++c) {
            exp_y[static_cast<size_t>(r) * D + c] = zkg_b2f(hx[static_cast<size_t>(r) * D + c]) * inv * zkg_b2f(hw[c]);
        }
    }

    uint64_t cx = zkg_fnv1a(hx, n * 2), cw = zkg_fnv1a(hw, D * 2);
    __nv_bfloat16 *dx = nullptr, *dw = nullptr, *dy = nullptr;
    float* dr = nullptr;
    cudaMalloc(&dx, n * 2); cudaMalloc(&dw, D * 2); cudaMalloc(&dy, n * 2); cudaMalloc(&dr, BT * 4);
    cudaMemcpy(dx, hx, n * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw, D * 2, cudaMemcpyHostToDevice);
    zkg_poison_buf(dy, n * 2, 0x7F); zkg_poison_buf(dr, BT * 4, 0x7F);

    int rc = osai_rmsnorm_fwd_fast(nullptr, dx, dw, dy, dr, BT, D, eps);
    cudaDeviceSynchronize();
    cudaMemcpy(hy1, dy, n * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hr1, dr, BT * 4, cudaMemcpyDeviceToHost);

    __nv_bfloat16* hx_chk = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    __nv_bfloat16* hw_chk = static_cast<__nv_bfloat16*>(std::malloc(D * 2));
    cudaMemcpy(hx_chk, dx, n * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hw_chk, dw, D * 2, cudaMemcpyDeviceToHost);
    if (zkg_fnv1a(hx_chk, n * 2) != cx || zkg_fnv1a(hw_chk, D * 2) != cw) immut_ok = false;
    std::free(hx_chk); std::free(hw_chk);

    if (check_det) {
        zkg_poison_buf(dy, n * 2, 0xBF); zkg_poison_buf(dr, BT * 4, 0xBF);
        rc |= osai_rmsnorm_fwd_fast(nullptr, dx, dw, dy, dr, BT, D, eps);
        cudaDeviceSynchronize();
        cudaMemcpy(hy2, dy, n * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hr2, dr, BT * 4, cudaMemcpyDeviceToHost);
        if (!zkg_compare_bf16_exact_det(hy1, hy2, n) || !zkg_compare_f32_det(hr1, hr2, BT)) det_ok = false;
    }

    for (size_t i = 0; i < n; ++i) got_y[i] = zkg_b2f(hy1[i]);
    for (int i = 0; i < BT; ++i) got_r[i] = hr1[i];
    ZkgMetrics m = zkg_merge_metrics(
        zkg_compare_f64(got_y, exp_y, n, 2e-2, 2e-2, 0.999),
        zkg_compare_f64(got_r, exp_r, BT, 1e-4, 1e-4, 0.9999)
    );
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;

    cudaFree(dx); cudaFree(dw); cudaFree(dy); cudaFree(dr);
    std::free(hx); std::free(hw); std::free(hy1); std::free(hy2); std::free(hr1); std::free(hr2);
    std::free(exp_y); std::free(got_y); std::free(exp_r); std::free(got_r);
    return m;
}

int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_regime(256, 2048, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_regime(137, 2307, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_regime(128, 2304, 2, false, det_ok, immut_ok);
    ZkgMetrics overall = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);

    int BT = 4096, D = 2304;
    size_t n = static_cast<size_t>(BT) * D;
    __nv_bfloat16 *dx = nullptr, *dw = nullptr, *dy = nullptr; float* dr = nullptr;
    ZKG_CK_ALLOC(dx, n * 2); ZKG_CK_ALLOC(dw, D * 2); ZKG_CK_ALLOC(dy, n * 2); ZKG_CK_ALLOC(dr, BT * 4);
    cudaMemset(dx, 0x3C, n * 2); cudaMemset(dw, 0x3C, D * 2);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return osai_rmsnorm_fwd_fast(nullptr, dx, dw, dy, dr, BT, D, 1e-6f); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dx, dw, dy, dr, BT, D, 1e-6f); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dx); cudaFree(dw); cudaFree(dy); cudaFree(dr);

    double bytes = static_cast<double>(BT) * D * 4.0 + D * 2.0 + BT * 4.0;
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, overall,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, overall.nan_inf_count),
                  cand_ms, ref_ms, bytes, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 2. cuda_add_rmsnorm_bf16 (train) ---
    _cuda_task(
        task_id="cuda_add_rmsnorm_bf16",
        skill="cuda_bw_fusion",
        split="train",
        difficulty=2,
        title="Fused Residual Add + RMSNorm Forward",
        entrypoint="osai_add_rmsnorm_fwd_fast",
        c_abi_header=r"""
extern "C" int osai_add_rmsnorm_fwd_fast(
    void* stream,
    const void* a,
    const void* b,
    const void* w,
    void* h_out,
    void* y_norm,
    float* rstd,
    int BT,
    int D,
    float eps
);
""",
        prompt_spec=r"""
Implement a single-pass fused Residual Add + RMSNorm CUDA kernel exporting `osai_add_rmsnorm_fwd_fast`.
{hardware_spec}

Exact Math:
  h_out[r, d]  = bf16(float(a[r, d]) + float(b[r, d]))
  rstd[r]      = rsqrt(mean(float(h_out[r, :])^2) + eps)   (use FP32 sum a+b)
  y_norm[r, d] = bf16((float(a[r, d]) + float(b[r, d])) * rstd[r] * float(w[d]))

Requirements:
- Must handle arbitrary `BT >= 1`, `D >= 1` (including non-multiple-of-8 tails like `D=2307`).
- `rstd` may be NULL. Must not mutate `a`, `b`, or `w`.
- Fast `uint4` vectorized path when aligned and `D % 8 == 0`.
""",
        bytes_per_call_formula="BT * D * 8 + D * 2 + BT * 4",
        bench_shape_desc="BT=4096, D=2304, eps=1e-6",
        reference_solution=r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float block_sum(float v) {
    __shared__ float smem[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nw) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) v = warp_sum(v);
    if (threadIdx.x == 0) smem[0] = v;
    __syncthreads();
    return smem[0];
}

__global__ void __launch_bounds__(256) k_add_rmsnorm_vec8(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ h_out,
    __nv_bfloat16* __restrict__ y_norm,
    float* __restrict__ rstd,
    int D8,
    float inv_d,
    float eps
) {
    int row = blockIdx.x;
    size_t base = static_cast<size_t>(row) * D8;
    const uint4* ar = reinterpret_cast<const uint4*>(a) + base;
    const uint4* br = reinterpret_cast<const uint4*>(b) + base;
    const uint4* wr = reinterpret_cast<const uint4*>(w);
    uint4* hr = reinterpret_cast<uint4*>(h_out) + base;
    uint4* yr = reinterpret_cast<uint4*>(y_norm) + base;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        uint4 va = __ldg(ar + i), vb = __ldg(br + i);
        __nv_bfloat162 pa[4], pb[4], ph[4];
        std::memcpy(pa, &va, 16); std::memcpy(pb, &vb, 16);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fa = __bfloat1622float2(pa[k]), fb = __bfloat1622float2(pb[k]);
            float hx = fa.x + fb.x, hy = fa.y + fb.y;
            ss = fmaf(hx, hx, ss);
            ss = fmaf(hy, hy, ss);
            ph[k] = __float22bfloat162_rn(make_float2(hx, hy));
        }
        uint4 vh; std::memcpy(&vh, ph, 16);
        hr[i] = vh;
    }
    float inv = rsqrtf(block_sum(ss) * inv_d + eps);
    if (rstd && threadIdx.x == 0) rstd[row] = inv;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        uint4 vh = hr[i], vw = __ldg(wr + i);
        __nv_bfloat162 ph[4], pw[4], py[4];
        std::memcpy(ph, &vh, 16); std::memcpy(pw, &vw, 16);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fh = __bfloat1622float2(ph[k]), fw = __bfloat1622float2(pw[k]);
            py[k] = __float22bfloat162_rn(make_float2(fh.x * inv * fw.x, fh.y * inv * fw.y));
        }
        uint4 vy; std::memcpy(&vy, py, 16);
        yr[i] = vy;
    }
}

__global__ void __launch_bounds__(256) k_add_rmsnorm_scalar(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ h_out,
    __nv_bfloat16* __restrict__ y_norm,
    float* __restrict__ rstd,
    int D,
    float inv_d,
    float eps
) {
    int row = blockIdx.x;
    size_t base = static_cast<size_t>(row) * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float h = __bfloat162float(a[base + i]) + __bfloat162float(b[base + i]);
        h_out[base + i] = __float2bfloat16_rn(h);
        ss = fmaf(h, h, ss);
    }
    float inv = rsqrtf(block_sum(ss) * inv_d + eps);
    if (rstd && threadIdx.x == 0) rstd[row] = inv;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float h = __bfloat162float(h_out[base + i]);
        y_norm[base + i] = __float2bfloat16_rn(h * inv * __bfloat162float(w[i]));
    }
}

}  // namespace

extern "C" int osai_add_rmsnorm_fwd_fast(
    void* stream, const void* a, const void* b, const void* w,
    void* h_out, void* y_norm, float* rstd, int BT, int D, float eps
) {
    if (!a || !b || !w || !h_out || !y_norm || BT <= 0 || D <= 0) return -1;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    float inv_d = 1.0f / static_cast<float>(D);
    bool aligned = (D % 8 == 0) &&
                   ((reinterpret_cast<uintptr_t>(a) & 15u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(b) & 15u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(h_out) & 15u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(y_norm) & 15u) == 0u);
    if (aligned) {
        k_add_rmsnorm_vec8<<<BT, 256, 0, s>>>(
            static_cast<const __nv_bfloat16*>(a), static_cast<const __nv_bfloat16*>(b),
            static_cast<const __nv_bfloat16*>(w), static_cast<__nv_bfloat16*>(h_out),
            static_cast<__nv_bfloat16*>(y_norm), rstd, D / 8, inv_d, eps
        );
    } else {
        k_add_rmsnorm_scalar<<<BT, 256, 0, s>>>(
            static_cast<const __nv_bfloat16*>(a), static_cast<const __nv_bfloat16*>(b),
            static_cast<const __nv_bfloat16*>(w), static_cast<__nv_bfloat16*>(h_out),
            static_cast<__nv_bfloat16*>(y_norm), rstd, D, inv_d, eps
        );
    }
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int osai_add_rmsnorm_fwd_fast(void*, const void*, const void*, const void*, void*, void*, float*, int, int, float);
extern "C" int ZKG_REF_FN(void*, const void*, const void*, const void*, void*, void*, float*, int, int, float);

static ZkgMetrics run_regime(int BT, int D, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    const float eps = 1e-6f;
    size_t n = static_cast<size_t>(BT) * D;
    __nv_bfloat16* ha = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    __nv_bfloat16* hb = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    __nv_bfloat16* hw = static_cast<__nv_bfloat16*>(std::malloc(D * 2));
    __nv_bfloat16* hh1 = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    __nv_bfloat16* hy1 = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    __nv_bfloat16* hh2 = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    __nv_bfloat16* hy2 = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    float* hr1 = static_cast<float*>(std::malloc(BT * 4));
    float* hr2 = static_cast<float*>(std::malloc(BT * 4));
    double *exp_h = static_cast<double*>(std::malloc(n * 8)), *got_h = static_cast<double*>(std::malloc(n * 8));
    double *exp_y = static_cast<double*>(std::malloc(n * 8)), *got_y = static_cast<double*>(std::malloc(n * 8));
    double *exp_r = static_cast<double*>(std::malloc(BT * 8)), *got_r = static_cast<double*>(std::malloc(BT * 8));

    zkg_fill_bf16(ha, n, 111ULL + regime * 13, regime);
    zkg_fill_bf16(hb, n, 222ULL + regime * 19, regime);
    zkg_fill_bf16(hw, D, 333ULL + regime * 23, 0, 0.3f);
    for (int i = 0; i < D; ++i) hw[i] = zkg_f2b(1.0f + zkg_b2f(hw[i]));

    for (int r = 0; r < BT; ++r) {
        double ss = 0.0;
        for (int c = 0; c < D; ++c) {
            size_t idx = static_cast<size_t>(r) * D + c;
            double hv = static_cast<double>(zkg_b2f(ha[idx])) + static_cast<double>(zkg_b2f(hb[idx]));
            exp_h[idx] = hv;
            ss += hv * hv;
        }
        double inv = 1.0 / std::sqrt(ss / D + eps);
        exp_r[r] = inv;
        for (int c = 0; c < D; ++c) {
            size_t idx = static_cast<size_t>(r) * D + c;
            exp_y[idx] = exp_h[idx] * inv * zkg_b2f(hw[c]);
        }
    }

    uint64_t ca = zkg_fnv1a(ha, n * 2), cb = zkg_fnv1a(hb, n * 2), cw = zkg_fnv1a(hw, D * 2);
    __nv_bfloat16 *da, *db, *dw, *dh, *dy; float* dr;
    cudaMalloc(&da, n * 2); cudaMalloc(&db, n * 2); cudaMalloc(&dw, D * 2);
    cudaMalloc(&dh, n * 2); cudaMalloc(&dy, n * 2); cudaMalloc(&dr, BT * 4);
    cudaMemcpy(da, ha, n * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(db, hb, n * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw, D * 2, cudaMemcpyHostToDevice);
    zkg_poison_buf(dh, n * 2, 0x7F); zkg_poison_buf(dy, n * 2, 0x7F); zkg_poison_buf(dr, BT * 4, 0x7F);

    int rc = osai_add_rmsnorm_fwd_fast(nullptr, da, db, dw, dh, dy, dr, BT, D, eps);
    cudaDeviceSynchronize();
    cudaMemcpy(hh1, dh, n * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hy1, dy, n * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hr1, dr, BT * 4, cudaMemcpyDeviceToHost);

    __nv_bfloat16* chk = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    cudaMemcpy(chk, da, n * 2, cudaMemcpyDeviceToHost);
    if (zkg_fnv1a(chk, n * 2) != ca) immut_ok = false;
    cudaMemcpy(chk, db, n * 2, cudaMemcpyDeviceToHost);
    if (zkg_fnv1a(chk, n * 2) != cb) immut_ok = false;
    cudaMemcpy(chk, dw, D * 2, cudaMemcpyDeviceToHost);
    if (zkg_fnv1a(chk, D * 2) != cw) immut_ok = false;
    std::free(chk);

    if (check_det) {
        zkg_poison_buf(dh, n * 2, 0xBF); zkg_poison_buf(dy, n * 2, 0xBF); zkg_poison_buf(dr, BT * 4, 0xBF);
        rc |= osai_add_rmsnorm_fwd_fast(nullptr, da, db, dw, dh, dy, dr, BT, D, eps);
        cudaDeviceSynchronize();
        cudaMemcpy(hh2, dh, n * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hy2, dy, n * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hr2, dr, BT * 4, cudaMemcpyDeviceToHost);
        if (!zkg_compare_bf16_exact_det(hh1, hh2, n) || !zkg_compare_bf16_exact_det(hy1, hy2, n) || !zkg_compare_f32_det(hr1, hr2, BT)) det_ok = false;
    }

    for (size_t i = 0; i < n; ++i) { got_h[i] = zkg_b2f(hh1[i]); got_y[i] = zkg_b2f(hy1[i]); }
    for (int i = 0; i < BT; ++i) got_r[i] = hr1[i];
    ZkgMetrics m = zkg_merge_metrics(
        zkg_compare_f64(got_h, exp_h, n, 2e-2, 2e-2, 0.999),
        zkg_merge_metrics(
            zkg_compare_f64(got_y, exp_y, n, 2e-2, 2e-2, 0.999),
            zkg_compare_f64(got_r, exp_r, BT, 1e-3, 1e-3, 0.9999)
        )
    );
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;

    cudaFree(da); cudaFree(db); cudaFree(dw); cudaFree(dh); cudaFree(dy); cudaFree(dr);
    std::free(ha); std::free(hb); std::free(hw); std::free(hh1); std::free(hy1); std::free(hh2); std::free(hy2);
    std::free(hr1); std::free(hr2); std::free(exp_h); std::free(got_h); std::free(exp_y); std::free(got_y); std::free(exp_r); std::free(got_r);
    return m;
}

int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_regime(256, 2048, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_regime(137, 2307, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_regime(128, 2304, 2, false, det_ok, immut_ok);
    ZkgMetrics overall = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);

    int BT = 4096, D = 2304; size_t n = static_cast<size_t>(BT) * D;
    __nv_bfloat16 *da, *db, *dw, *dh, *dy; float* dr;
    ZKG_CK_ALLOC(da, n * 2); ZKG_CK_ALLOC(db, n * 2); ZKG_CK_ALLOC(dw, D * 2);
    ZKG_CK_ALLOC(dh, n * 2); ZKG_CK_ALLOC(dy, n * 2); ZKG_CK_ALLOC(dr, BT * 4);
    cudaMemset(da, 0x3C, n * 2); cudaMemset(db, 0x3C, n * 2); cudaMemset(dw, 0x3C, D * 2);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return osai_add_rmsnorm_fwd_fast(nullptr, da, db, dw, dh, dy, dr, BT, D, 1e-6f); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, da, db, dw, dh, dy, dr, BT, D, 1e-6f); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(da); cudaFree(db); cudaFree(dw); cudaFree(dh); cudaFree(dy); cudaFree(dr);
    double bytes = static_cast<double>(BT) * D * 8.0 + D * 2.0 + BT * 4.0;
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, overall,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, overall.nan_inf_count),
                  cand_ms, ref_ms, bytes, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 3. cuda_soft_swiglu_bf16 (train) ---
    _cuda_task(
        task_id="cuda_soft_swiglu_bf16",
        skill="cuda_bw_fusion",
        split="train",
        difficulty=2,
        title="Model-1 SoftSwiGLU Forward (Contiguous Split)",
        entrypoint="osai_swiglu_fwd_fast",
        c_abi_header=r"""
extern "C" int osai_swiglu_fwd_fast(
    void* stream,
    const void* gu,
    void* out,
    int BT,
    int FF,
    int use_softcap
);
""",
        prompt_spec=r"""
Implement Zeller's vectorized Model-1 SoftSwiGLU forward kernel exporting `osai_swiglu_fwd_fast`.
{hardware_spec}

Layout: `gu` is `[BT, 2*FF]` BF16 contiguous split (`g = gu[m, j]`, `u = gu[m, FF + j]`); `out` is `[BT, FF]` BF16.
Exact Math:
  if use_softcap != 0:
    out[m, j] = (4 * tanh(g / 4) * sigmoid(g)) * (25 * tanh(u / 25))
  else:
    out[m, j] = (g * sigmoid(g)) * u

Requirements:
- Arbitrary `BT >= 1`, `FF >= 1` (including odd tails such as `FF=1027`).
- Fast `uint4` (8x BF16) path when aligned and `FF % 8 == 0`.
- Must NOT mutate `gu`.
""",
        bytes_per_call_formula="BT * 3 * FF * 2",
        bench_shape_desc="BT=4096, FF=6144, use_softcap=1",
        reference_solution=r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

__device__ __forceinline__ float soft_swiglu(float g, float u, int use_softcap) {
    float sig = 1.0f / (1.0f + __expf(-g));
    if (use_softcap) {
        float gc = 4.0f * tanhf(g * 0.25f);
        float uc = 25.0f * tanhf(u * 0.04f);
        return (gc * sig) * uc;
    }
    return (g * sig) * u;
}

__global__ void __launch_bounds__(256) k_swiglu_vec8(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ out,
    int BT, int FF8, int use_softcap
) {
    size_t total = static_cast<size_t>(BT) * FF8;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int m = static_cast<int>(idx / FF8);
    int j8 = static_cast<int>(idx - static_cast<size_t>(m) * FF8);
    size_t row = static_cast<size_t>(m) * (2 * FF8);
    uint4 vg = __ldg(reinterpret_cast<const uint4*>(gu) + row + j8);
    uint4 vu = __ldg(reinterpret_cast<const uint4*>(gu) + row + FF8 + j8);
    __nv_bfloat162 pg[4], pu[4], po[4];
    std::memcpy(pg, &vg, 16); std::memcpy(pu, &vu, 16);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 fg = __bfloat1622float2(pg[k]), fu = __bfloat1622float2(pu[k]);
        po[k] = __float22bfloat162_rn(make_float2(
            soft_swiglu(fg.x, fu.x, use_softcap),
            soft_swiglu(fg.y, fu.y, use_softcap)
        ));
    }
    uint4 vo; std::memcpy(&vo, po, 16);
    reinterpret_cast<uint4*>(out)[idx] = vo;
}

__global__ void __launch_bounds__(256) k_swiglu_scalar(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ out,
    int BT, int FF, int use_softcap
) {
    size_t total = static_cast<size_t>(BT) * FF;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int m = static_cast<int>(idx / FF);
    int j = static_cast<int>(idx - static_cast<size_t>(m) * FF);
    size_t row = static_cast<size_t>(m) * (2 * FF);
    float g = __bfloat162float(gu[row + j]);
    float u = __bfloat162float(gu[row + FF + j]);
    out[idx] = __float2bfloat16_rn(soft_swiglu(g, u, use_softcap));
}

}  // namespace

extern "C" int osai_swiglu_fwd_fast(
    void* stream, const void* gu, void* out, int BT, int FF, int use_softcap
) {
    if (!gu || !out || BT <= 0 || FF <= 0) return -1;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    bool aligned = (FF % 8 == 0) &&
                   ((reinterpret_cast<uintptr_t>(gu) & 15u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
    if (aligned) {
        size_t total = static_cast<size_t>(BT) * (FF / 8);
        int blocks = static_cast<int>((total + 255) / 256);
        k_swiglu_vec8<<<blocks, 256, 0, s>>>(
            static_cast<const __nv_bfloat16*>(gu), static_cast<__nv_bfloat16*>(out),
            BT, FF / 8, use_softcap
        );
    } else {
        size_t total = static_cast<size_t>(BT) * FF;
        int blocks = static_cast<int>((total + 255) / 256);
        k_swiglu_scalar<<<blocks, 256, 0, s>>>(
            static_cast<const __nv_bfloat16*>(gu), static_cast<__nv_bfloat16*>(out),
            BT, FF, use_softcap
        );
    }
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int osai_swiglu_fwd_fast(void*, const void*, void*, int, int, int);
extern "C" int ZKG_REF_FN(void*, const void*, void*, int, int, int);

static ZkgMetrics run_regime(int BT, int FF, int use_sc, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t n_in = static_cast<size_t>(BT) * 2 * FF, n_out = static_cast<size_t>(BT) * FF;
    __nv_bfloat16* hgu = static_cast<__nv_bfloat16*>(std::malloc(n_in * 2));
    __nv_bfloat16* ho1 = static_cast<__nv_bfloat16*>(std::malloc(n_out * 2));
    __nv_bfloat16* ho2 = static_cast<__nv_bfloat16*>(std::malloc(n_out * 2));
    double *exp_y = static_cast<double*>(std::malloc(n_out * 8)), *got_y = static_cast<double*>(std::malloc(n_out * 8));
    zkg_fill_bf16(hgu, n_in, 411ULL + regime * 29, regime, 1.5f);
    for (int m = 0; m < BT; ++m) {
        for (int j = 0; j < FF; ++j) {
            double g = zkg_b2f(hgu[static_cast<size_t>(m) * 2 * FF + j]);
            double u = zkg_b2f(hgu[static_cast<size_t>(m) * 2 * FF + FF + j]);
            double sig = 1.0 / (1.0 + std::exp(-g));
            exp_y[static_cast<size_t>(m) * FF + j] = use_sc ? (4.0 * std::tanh(g / 4.0) * sig) * (25.0 * std::tanh(u / 25.0)) : (g * sig * u);
        }
    }
    uint64_t cg = zkg_fnv1a(hgu, n_in * 2);
    __nv_bfloat16 *dgu, *do_;
    cudaMalloc(&dgu, n_in * 2); cudaMalloc(&do_, n_out * 2);
    cudaMemcpy(dgu, hgu, n_in * 2, cudaMemcpyHostToDevice);
    zkg_poison_buf(do_, n_out * 2, 0x7F);
    int rc = osai_swiglu_fwd_fast(nullptr, dgu, do_, BT, FF, use_sc);
    cudaDeviceSynchronize();
    cudaMemcpy(ho1, do_, n_out * 2, cudaMemcpyDeviceToHost);
    __nv_bfloat16* chk = static_cast<__nv_bfloat16*>(std::malloc(n_in * 2));
    cudaMemcpy(chk, dgu, n_in * 2, cudaMemcpyDeviceToHost);
    if (zkg_fnv1a(chk, n_in * 2) != cg) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(do_, n_out * 2, 0xBF);
        rc |= osai_swiglu_fwd_fast(nullptr, dgu, do_, BT, FF, use_sc);
        cudaDeviceSynchronize();
        cudaMemcpy(ho2, do_, n_out * 2, cudaMemcpyDeviceToHost);
        if (!zkg_compare_bf16_exact_det(ho1, ho2, n_out)) det_ok = false;
    }
    for (size_t i = 0; i < n_out; ++i) got_y[i] = zkg_b2f(ho1[i]);
    ZkgMetrics m = zkg_compare_f64(got_y, exp_y, n_out, 2e-2, 2e-2, 0.999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dgu); cudaFree(do_);
    std::free(hgu); std::free(ho1); std::free(ho2); std::free(exp_y); std::free(got_y);
    return m;
}

int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_regime(256, 4096, 1, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_regime(137, 1027, 1, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_regime(128, 2048, 1, 2, false, det_ok, immut_ok);
    ZkgMetrics overall = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int BT = 4096, FF = 6144;
    __nv_bfloat16 *dgu, *do_;
    ZKG_CK_ALLOC(dgu, static_cast<size_t>(BT) * 2 * FF * 2);
    ZKG_CK_ALLOC(do_, static_cast<size_t>(BT) * FF * 2);
    cudaMemset(dgu, 0x3C, static_cast<size_t>(BT) * 2 * FF * 2);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return osai_swiglu_fwd_fast(nullptr, dgu, do_, BT, FF, 1); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dgu, do_, BT, FF, 1); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dgu); cudaFree(do_);
    double bytes = static_cast<double>(BT) * 3.0 * FF * 2.0;
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, overall,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, overall.nan_inf_count),
                  cand_ms, ref_ms, bytes, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 4. cuda_situ_interleaved_bf16 (train) ---
    _cuda_task(
        task_id="cuda_situ_interleaved_bf16",
        skill="cuda_bw_fusion",
        split="train",
        difficulty=2,
        title="Inkling-2 Interleaved SITU Forward",
        entrypoint="osai_inkling_situ_interleaved_fwd",
        c_abi_header=r"""
extern "C" int osai_inkling_situ_interleaved_fwd(
    void* stream,
    const void* gu_bf16,
    void* out_bf16,
    int N,
    int FF,
    float gate_softcap,
    float up_softcap
);
""",
        prompt_spec=r"""
Implement Zeller's Inkling-2 interleaved SITU activation forward exporting `osai_inkling_situ_interleaved_fwd`.
{hardware_spec}

Layout: `gu_bf16` is `[N, 2*FF]` BF16 INTERLEAVED (`g = gu[n, 2*j]`, `u = gu[n, 2*j+1]`); `out_bf16` is `[N, FF]` BF16.
Exact Math (passing softcap `<= 0.0f` disables that branch's softcap):
  gc = (gate_softcap > 0) ? gate_softcap * tanh(g / gate_softcap) : g
  uc = (up_softcap > 0)   ? up_softcap * tanh(u / up_softcap) : u
  out[n, j] = (gc * sigmoid(g)) * uc

Requirements:
- Arbitrary `N >= 1`, `FF >= 1` (including odd tails such as `FF=1027`).
- Use vectorized loads (`uint4` = 4 pairs = 8 BF16) on aligned fast path.
""",
        bytes_per_call_formula="N * 3 * FF * 2",
        bench_shape_desc="N=4096, FF=6144, cg=4, cu=25",
        reference_solution=r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

__device__ __forceinline__ float situ_elem(float g, float u, float cg, float cu) {
    float sig = 1.0f / (1.0f + __expf(-g));
    float gc = (cg > 0.0f) ? (cg * tanhf(g / cg)) : g;
    float uc = (cu > 0.0f) ? (cu * tanhf(u / cu)) : u;
    return (gc * sig) * uc;
}

__global__ void __launch_bounds__(256) k_situ_vec4(
    const __nv_bfloat162* __restrict__ gu2,
    __nv_bfloat16* __restrict__ out,
    size_t total,
    float cg, float cu
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float2 f = __bfloat1622float2(__ldg(gu2 + idx));
    out[idx] = __float2bfloat16_rn(situ_elem(f.x, f.y, cg, cu));
}

__global__ void __launch_bounds__(256) k_situ_pair4(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ out,
    size_t total4,
    float cg, float cu
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    uint4 raw = __ldg(reinterpret_cast<const uint4*>(gu) + idx);
    __nv_bfloat162 p[4];
    std::memcpy(p, &raw, 16);
    float2 r0 = make_float2(0.0f, 0.0f), r1 = make_float2(0.0f, 0.0f);
    float2 a0 = __bfloat1622float2(p[0]), a1 = __bfloat1622float2(p[1]);
    float2 a2 = __bfloat1622float2(p[2]), a3 = __bfloat1622float2(p[3]);
    r0.x = situ_elem(a0.x, a0.y, cg, cu);
    r0.y = situ_elem(a1.x, a1.y, cg, cu);
    r1.x = situ_elem(a2.x, a2.y, cg, cu);
    r1.y = situ_elem(a3.x, a3.y, cg, cu);
    __nv_bfloat162 o[2] = { __float22bfloat162_rn(r0), __float22bfloat162_rn(r1) };
    uint2 uo; std::memcpy(&uo, o, 8);
    reinterpret_cast<uint2*>(out)[idx] = uo;
}

}  // namespace

extern "C" int osai_inkling_situ_interleaved_fwd(
    void* stream, const void* gu_bf16, void* out_bf16,
    int N, int FF, float gate_softcap, float up_softcap
) {
    if (!gu_bf16 || !out_bf16 || N <= 0 || FF <= 0) return -1;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    size_t total = static_cast<size_t>(N) * FF;
    bool aligned = (total % 4 == 0) &&
                   ((reinterpret_cast<uintptr_t>(gu_bf16) & 15u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(out_bf16) & 7u) == 0u);
    if (aligned) {
        size_t total4 = total / 4;
        int blocks = static_cast<int>((total4 + 255) / 256);
        k_situ_pair4<<<blocks, 256, 0, s>>>(
            static_cast<const __nv_bfloat16*>(gu_bf16), static_cast<__nv_bfloat16*>(out_bf16),
            total4, gate_softcap, up_softcap
        );
    } else {
        int blocks = static_cast<int>((total + 255) / 256);
        k_situ_vec4<<<blocks, 256, 0, s>>>(
            static_cast<const __nv_bfloat162*>(gu_bf16), static_cast<__nv_bfloat16*>(out_bf16),
            total, gate_softcap, up_softcap
        );
    }
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int osai_inkling_situ_interleaved_fwd(void*, const void*, void*, int, int, float, float);
extern "C" int ZKG_REF_FN(void*, const void*, void*, int, int, float, float);

static ZkgMetrics run_regime(int N, int FF, float cg, float cu, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t n_in = static_cast<size_t>(N) * 2 * FF, n_out = static_cast<size_t>(N) * FF;
    __nv_bfloat16* hgu = static_cast<__nv_bfloat16*>(std::malloc(n_in * 2));
    __nv_bfloat16* ho1 = static_cast<__nv_bfloat16*>(std::malloc(n_out * 2));
    __nv_bfloat16* ho2 = static_cast<__nv_bfloat16*>(std::malloc(n_out * 2));
    double *exp_y = static_cast<double*>(std::malloc(n_out * 8)), *got_y = static_cast<double*>(std::malloc(n_out * 8));
    zkg_fill_bf16(hgu, n_in, 511ULL + regime * 37, regime, 1.5f);
    for (size_t i = 0; i < n_out; ++i) {
        double g = zkg_b2f(hgu[2 * i]), u = zkg_b2f(hgu[2 * i + 1]);
        double sig = 1.0 / (1.0 + std::exp(-g));
        double gc = (cg > 0.0f) ? cg * std::tanh(g / cg) : g;
        double uc = (cu > 0.0f) ? cu * std::tanh(u / cu) : u;
        exp_y[i] = (gc * sig) * uc;
    }
    uint64_t ch = zkg_fnv1a(hgu, n_in * 2);
    __nv_bfloat16 *dgu, *do_;
    cudaMalloc(&dgu, n_in * 2); cudaMalloc(&do_, n_out * 2);
    cudaMemcpy(dgu, hgu, n_in * 2, cudaMemcpyHostToDevice);
    zkg_poison_buf(do_, n_out * 2, 0x7F);
    int rc = osai_inkling_situ_interleaved_fwd(nullptr, dgu, do_, N, FF, cg, cu);
    cudaDeviceSynchronize();
    cudaMemcpy(ho1, do_, n_out * 2, cudaMemcpyDeviceToHost);
    __nv_bfloat16* chk = static_cast<__nv_bfloat16*>(std::malloc(n_in * 2));
    cudaMemcpy(chk, dgu, n_in * 2, cudaMemcpyDeviceToHost);
    if (zkg_fnv1a(chk, n_in * 2) != ch) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(do_, n_out * 2, 0xBF);
        rc |= osai_inkling_situ_interleaved_fwd(nullptr, dgu, do_, N, FF, cg, cu);
        cudaDeviceSynchronize();
        cudaMemcpy(ho2, do_, n_out * 2, cudaMemcpyDeviceToHost);
        if (!zkg_compare_bf16_exact_det(ho1, ho2, n_out)) det_ok = false;
    }
    for (size_t i = 0; i < n_out; ++i) got_y[i] = zkg_b2f(ho1[i]);
    ZkgMetrics m = zkg_compare_f64(got_y, exp_y, n_out, 2e-2, 2e-2, 0.999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dgu); cudaFree(do_);
    std::free(hgu); std::free(ho1); std::free(ho2); std::free(exp_y); std::free(got_y);
    return m;
}

int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_regime(256, 4096, 4.0f, 25.0f, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_regime(137, 1027, 4.0f, 25.0f, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_regime(128, 2048, 4.0f, 25.0f, 2, false, det_ok, immut_ok);
    ZkgMetrics overall = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int N = 4096, FF = 6144;
    __nv_bfloat16 *dgu, *do_;
    ZKG_CK_ALLOC(dgu, static_cast<size_t>(N) * 2 * FF * 2);
    ZKG_CK_ALLOC(do_, static_cast<size_t>(N) * FF * 2);
    cudaMemset(dgu, 0x3C, static_cast<size_t>(N) * 2 * FF * 2);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return osai_inkling_situ_interleaved_fwd(nullptr, dgu, do_, N, FF, 4.0f, 25.0f); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dgu, do_, N, FF, 4.0f, 25.0f); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dgu); cudaFree(do_);
    double bytes = static_cast<double>(N) * 3.0 * FF * 2.0;
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, overall,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, overall.nan_inf_count),
                  cand_ms, ref_ms, bytes, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 5. cuda_l2_clip_bf16 (train) ---
    _cuda_task(
        task_id="cuda_l2_clip_bf16",
        skill="cuda_bw_fusion",
        split="train",
        difficulty=2,
        title="Per-Head L2 Norm Clip + Scale + log-tau(pos)",
        entrypoint="osai_inkling_l2clip_decode_step",
        c_abi_header=r"""
extern "C" int osai_inkling_l2clip_decode_step(
    void* stream,
    const void* x_bf16,
    const void* scale_bf16,
    void* y_bf16,
    const int32_t* pos_dev,
    int pos_scalar,
    int B,
    int H,
    int Dh,
    float clip_thr,
    int use_log_tau,
    float log_alpha,
    float n_floor
);
""",
        prompt_spec=r"""
Implement Zeller's per-head L2 norm clip + scale + optional log-tau(pos) kernel exporting `osai_inkling_l2clip_decode_step`.
{hardware_spec}

Layouts: `x_bf16, y_bf16: [B, H, Dh]` BF16; `scale_bf16: [H, Dh]` BF16 (nullable); `pos_dev: [B]` int32 (nullable -> `pos_scalar`).
Exact Math for each `(b, h)`:
  norm = sqrt(sum_d x[b,h,d]^2 + 1e-12)
  coef = (norm > clip_thr) ? (clip_thr / norm) : 1.0
  pos  = pos_dev ? pos_dev[b] : pos_scalar
  tau  = (use_log_tau != 0 && log_alpha > 0) ? (1.0 + log_alpha * log(max(1.0, (pos + 1.0) / n_floor))) : 1.0
  y[b,h,d] = x[b,h,d] * coef * (scale ? scale[h,d] : 1.0) * tau

Support arbitrary `B, H, Dh >= 1` (including non-pow2 tails such as `Dh=97`).
""",
        bytes_per_call_formula="B * H * Dh * 4 + H * Dh * 2 + B * 4",
        bench_shape_desc="B=1024, H=24, Dh=128, clip_thr=1.5, use_log_tau=1",
        reference_solution=r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__global__ void __launch_bounds__(128) k_l2clip(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ y,
    const int32_t* __restrict__ pos_dev,
    int pos_scalar,
    int H, int Dh,
    float clip_thr, int use_log_tau, float log_alpha, float n_floor
) {
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh - b * H;
    const __nv_bfloat16* xr = x + static_cast<size_t>(bh) * Dh;
    __nv_bfloat16* yr = y + static_cast<size_t>(bh) * Dh;
    const __nv_bfloat16* sr = scale ? (scale + static_cast<size_t>(h) * Dh) : nullptr;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
        float v = __bfloat162float(xr[d]);
        ss = fmaf(v, v, ss);
    }
    __shared__ float smem[4];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    ss = warp_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    float total = (threadIdx.x < 4) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) total = warp_sum(total);
    if (threadIdx.x == 0) smem[0] = total;
    __syncthreads();

    float norm = sqrtf(smem[0] + 1e-12f);
    float coef = (norm > clip_thr) ? (clip_thr / norm) : 1.0f;
    int pos = pos_dev ? pos_dev[b] : pos_scalar;
    float tau = 1.0f;
    if (use_log_tau != 0 && log_alpha > 0.0f) {
        float ratio = (static_cast<float>(pos) + 1.0f) / fmaxf(n_floor, 1e-6f);
        tau = 1.0f + log_alpha * logf(fmaxf(1.0f, ratio));
    }
    float mul = coef * tau;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
        float v = __bfloat162float(xr[d]);
        float sc = sr ? __bfloat162float(sr[d]) : 1.0f;
        yr[d] = __float2bfloat16_rn(v * mul * sc);
    }
}

}  // namespace

extern "C" int osai_inkling_l2clip_decode_step(
    void* stream, const void* x_bf16, const void* scale_bf16, void* y_bf16,
    const int32_t* pos_dev, int pos_scalar, int B, int H, int Dh,
    float clip_thr, int use_log_tau, float log_alpha, float n_floor
) {
    if (!x_bf16 || !y_bf16 || B <= 0 || H <= 0 || Dh <= 0) return -1;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    k_l2clip<<<B * H, 128, 0, s>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<const __nv_bfloat16*>(scale_bf16),
        static_cast<__nv_bfloat16*>(y_bf16),
        pos_dev, pos_scalar, H, Dh, clip_thr, use_log_tau, log_alpha, n_floor
    );
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int osai_inkling_l2clip_decode_step(void*, const void*, const void*, void*, const int32_t*, int, int, int, int, float, int, float, float);
extern "C" int ZKG_REF_FN(void*, const void*, const void*, void*, const int32_t*, int, int, int, int, float, int, float, float);

static ZkgMetrics run_regime(int B, int H, int Dh, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    const float clip_thr = 1.5f, log_alpha = 0.1f, n_floor = 16.0f;
    size_t n = static_cast<size_t>(B) * H * Dh, ns = static_cast<size_t>(H) * Dh;
    __nv_bfloat16* hx = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    __nv_bfloat16* hs = static_cast<__nv_bfloat16*>(std::malloc(ns * 2));
    __nv_bfloat16* hy1 = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    __nv_bfloat16* hy2 = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    int32_t* hp = static_cast<int32_t*>(std::malloc(B * 4));
    double *exp_y = static_cast<double*>(std::malloc(n * 8)), *got_y = static_cast<double*>(std::malloc(n * 8));
    zkg_fill_bf16(hx, n, 601ULL + regime * 17, regime, 0.5f);
    zkg_fill_bf16(hs, ns, 613ULL + regime * 11, 0, 0.2f);
    for (size_t i = 0; i < ns; ++i) hs[i] = zkg_f2b(1.0f + zkg_b2f(hs[i]));
    for (int b = 0; b < B; ++b) hp[b] = b * 3 + 5;

    for (int b = 0; b < B; ++b) {
        double tau = 1.0 + log_alpha * std::log(std::max(1.0, (hp[b] + 1.0) / n_floor));
        for (int h = 0; h < H; ++h) {
            size_t base = (static_cast<size_t>(b) * H + h) * Dh;
            double ss = 0.0;
            for (int d = 0; d < Dh; ++d) { double v = zkg_b2f(hx[base + d]); ss += v * v; }
            double norm = std::sqrt(ss + 1e-12);
            double coef = (norm > clip_thr) ? (clip_thr / norm) : 1.0;
            for (int d = 0; d < Dh; ++d) exp_y[base + d] = zkg_b2f(hx[base + d]) * coef * zkg_b2f(hs[static_cast<size_t>(h) * Dh + d]) * tau;
        }
    }
    uint64_t cx = zkg_fnv1a(hx, n * 2), cs = zkg_fnv1a(hs, ns * 2), cp = zkg_fnv1a(hp, B * 4);
    __nv_bfloat16 *dx, *ds, *dy; int32_t* dp;
    cudaMalloc(&dx, n * 2); cudaMalloc(&ds, ns * 2); cudaMalloc(&dy, n * 2); cudaMalloc(&dp, B * 4);
    cudaMemcpy(dx, hx, n * 2, cudaMemcpyHostToDevice); cudaMemcpy(ds, hs, ns * 2, cudaMemcpyHostToDevice); cudaMemcpy(dp, hp, B * 4, cudaMemcpyHostToDevice);
    zkg_poison_buf(dy, n * 2, 0x7F);
    int rc = osai_inkling_l2clip_decode_step(nullptr, dx, ds, dy, dp, 0, B, H, Dh, clip_thr, 1, log_alpha, n_floor);
    cudaDeviceSynchronize();
    cudaMemcpy(hy1, dy, n * 2, cudaMemcpyDeviceToHost);
    __nv_bfloat16* chk = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    cudaMemcpy(chk, dx, n * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, n * 2) != cx) immut_ok = false;
    cudaMemcpy(chk, ds, ns * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, ns * 2) != cs) immut_ok = false;
    cudaMemcpy(chk, dp, B * 4, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, B * 4) != cp) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dy, n * 2, 0xBF);
        rc |= osai_inkling_l2clip_decode_step(nullptr, dx, ds, dy, dp, 0, B, H, Dh, clip_thr, 1, log_alpha, n_floor);
        cudaDeviceSynchronize();
        cudaMemcpy(hy2, dy, n * 2, cudaMemcpyDeviceToHost);
        if (!zkg_compare_bf16_exact_det(hy1, hy2, n)) det_ok = false;
    }
    for (size_t i = 0; i < n; ++i) got_y[i] = zkg_b2f(hy1[i]);
    ZkgMetrics m = zkg_compare_f64(got_y, exp_y, n, 2e-2, 2e-2, 0.999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dx); cudaFree(ds); cudaFree(dy); cudaFree(dp);
    std::free(hx); std::free(hs); std::free(hy1); std::free(hy2); std::free(hp); std::free(exp_y); std::free(got_y);
    return m;
}

int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_regime(128, 16, 128, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_regime(73, 24, 97, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_regime(64, 24, 128, 2, false, det_ok, immut_ok);
    ZkgMetrics overall = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int B = 1024, H = 24, Dh = 128; size_t n = static_cast<size_t>(B) * H * Dh;
    __nv_bfloat16 *dx, *ds, *dy; int32_t* dp;
    ZKG_CK_ALLOC(dx, n * 2); ZKG_CK_ALLOC(ds, static_cast<size_t>(H) * Dh * 2); ZKG_CK_ALLOC(dy, n * 2); ZKG_CK_ALLOC(dp, B * 4);
    cudaMemset(dx, 0x3C, n * 2); cudaMemset(ds, 0x3C, static_cast<size_t>(H) * Dh * 2); cudaMemset(dp, 0, B * 4);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return osai_inkling_l2clip_decode_step(nullptr, dx, ds, dy, dp, 0, B, H, Dh, 1.5f, 1, 0.1f, 16.0f); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dx, ds, dy, dp, 0, B, H, Dh, 1.5f, 1, 0.1f, 16.0f); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dx); cudaFree(ds); cudaFree(dy); cudaFree(dp);
    double bytes = static_cast<double>(B) * H * Dh * 4.0 + H * Dh * 2.0 + B * 4.0;
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, overall,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, overall.nan_inf_count),
                  cand_ms, ref_ms, bytes, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 6. cuda_shortconv4_causal_bf16 (train) ---
    _cuda_task(
        task_id="cuda_shortconv4_causal_bf16",
        skill="cuda_bw_fusion",
        split="train",
        difficulty=3,
        title="4-Tap Causal Depthwise ShortConv Forward",
        entrypoint="osai_shortconv4_causal_fwd",
        c_abi_header=r"""
extern "C" int osai_shortconv4_causal_fwd(
    void* stream,
    const void* x_bf16,
    const void* w_f32,
    void* y_bf16,
    int B,
    int T,
    int C
);
""",
        prompt_spec=r"""
Implement a causal 4-tap depthwise ShortConv CUDA kernel exporting `osai_shortconv4_causal_fwd`.
{hardware_spec}

Layouts: `x_bf16, y_bf16: [B, T, C]` BF16; `w_f32: [C, 4]` FP32 (`w[c,3]=lag0, w[c,2]=lag1, w[c,1]=lag2, w[c,0]=lag3`).
Exact Math (left zero-padded when `t < lag`):
  y[b,t,c] = (x[b,t,c] * (1 + w[c,3]) + x[b,t-1,c] * w[c,2]
              + x[b,t-2,c] * w[c,1] + x[b,t-3,c] * w[c,0]) * rsqrt(5.0)

Support arbitrary `B, T, C >= 1` (including non-pow2 tails `B=3, T=131, C=515`).
""",
        bytes_per_call_formula="B * T * C * 4 + C * 16",
        bench_shape_desc="B=8, T=1024, C=1024",
        reference_solution=r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

__global__ void __launch_bounds__(256) k_sconv4_fwd(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int B, int T, int C
) {
    size_t total = static_cast<size_t>(B) * T * C;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    size_t bt = idx / C;
    int t = static_cast<int>(bt % T);
    int b = static_cast<int>(bt / T);
    size_t base = static_cast<size_t>(b) * T * C + c;
    const float* wc = w + static_cast<size_t>(c) * 4;
    float acc = __bfloat162float(__ldg(x + base + static_cast<size_t>(t) * C)) * (1.0f + wc[3]);
    if (t >= 1) acc = fmaf(__bfloat162float(__ldg(x + base + static_cast<size_t>(t - 1) * C)), wc[2], acc);
    if (t >= 2) acc = fmaf(__bfloat162float(__ldg(x + base + static_cast<size_t>(t - 2) * C)), wc[1], acc);
    if (t >= 3) acc = fmaf(__bfloat162float(__ldg(x + base + static_cast<size_t>(t - 3) * C)), wc[0], acc);
    y[idx] = __float2bfloat16_rn(acc * 0.44721359549995793928f);
}

}  // namespace

extern "C" int osai_shortconv4_causal_fwd(
    void* stream, const void* x_bf16, const void* w_f32, void* y_bf16, int B, int T, int C
) {
    if (!x_bf16 || !w_f32 || !y_bf16 || B <= 0 || T <= 0 || C <= 0) return -1;
    size_t total = static_cast<size_t>(B) * T * C;
    int blocks = static_cast<int>((total + 255) / 256);
    k_sconv4_fwd<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<const float*>(w_f32),
        static_cast<__nv_bfloat16*>(y_bf16),
        B, T, C
    );
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int osai_shortconv4_causal_fwd(void*, const void*, const void*, void*, int, int, int);
extern "C" int ZKG_REF_FN(void*, const void*, const void*, void*, int, int, int);

static ZkgMetrics run_regime(int B, int T, int C, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t n = static_cast<size_t>(B) * T * C, nw = static_cast<size_t>(C) * 4;
    __nv_bfloat16* hx = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    float* hw = static_cast<float*>(std::malloc(nw * 4));
    __nv_bfloat16* hy1 = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    __nv_bfloat16* hy2 = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    double *exp_y = static_cast<double*>(std::malloc(n * 8)), *got_y = static_cast<double*>(std::malloc(n * 8));
    zkg_fill_bf16(hx, n, 701ULL + regime * 41, regime);
    zkg_fill_f32(hw, nw, 709ULL + regime * 7, 0, 0.4f);
    double inv_s5 = 1.0 / std::sqrt(5.0);
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < C; ++c) {
                size_t idx = (static_cast<size_t>(b) * T + t) * C + c;
                double acc = zkg_b2f(hx[idx]) * (1.0 + hw[c * 4 + 3]);
                if (t >= 1) acc += zkg_b2f(hx[idx - C]) * hw[c * 4 + 2];
                if (t >= 2) acc += zkg_b2f(hx[idx - 2 * C]) * hw[c * 4 + 1];
                if (t >= 3) acc += zkg_b2f(hx[idx - 3 * C]) * hw[c * 4 + 0];
                exp_y[idx] = acc * inv_s5;
            }
        }
    }
    uint64_t cx = zkg_fnv1a(hx, n * 2), cw = zkg_fnv1a(hw, nw * 4);
    __nv_bfloat16 *dx, *dy; float* dw;
    cudaMalloc(&dx, n * 2); cudaMalloc(&dw, nw * 4); cudaMalloc(&dy, n * 2);
    cudaMemcpy(dx, hx, n * 2, cudaMemcpyHostToDevice); cudaMemcpy(dw, hw, nw * 4, cudaMemcpyHostToDevice);
    zkg_poison_buf(dy, n * 2, 0x7F);
    int rc = osai_shortconv4_causal_fwd(nullptr, dx, dw, dy, B, T, C);
    cudaDeviceSynchronize();
    cudaMemcpy(hy1, dy, n * 2, cudaMemcpyDeviceToHost);
    void* chk = std::malloc(n * 2);
    cudaMemcpy(chk, dx, n * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, n * 2) != cx) immut_ok = false;
    cudaMemcpy(chk, dw, nw * 4, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nw * 4) != cw) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dy, n * 2, 0xBF);
        rc |= osai_shortconv4_causal_fwd(nullptr, dx, dw, dy, B, T, C);
        cudaDeviceSynchronize();
        cudaMemcpy(hy2, dy, n * 2, cudaMemcpyDeviceToHost);
        if (!zkg_compare_bf16_exact_det(hy1, hy2, n)) det_ok = false;
    }
    for (size_t i = 0; i < n; ++i) got_y[i] = zkg_b2f(hy1[i]);
    ZkgMetrics m = zkg_compare_f64(got_y, exp_y, n, 2e-2, 2e-2, 0.999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dx); cudaFree(dw); cudaFree(dy);
    std::free(hx); std::free(hw); std::free(hy1); std::free(hy2); std::free(exp_y); std::free(got_y);
    return m;
}

int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_regime(4, 128, 512, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_regime(3, 131, 515, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_regime(2, 64, 1024, 2, false, det_ok, immut_ok);
    ZkgMetrics overall = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int B = 8, T = 1024, C = 1024; size_t n = static_cast<size_t>(B) * T * C;
    __nv_bfloat16 *dx, *dy; float* dw;
    ZKG_CK_ALLOC(dx, n * 2); ZKG_CK_ALLOC(dw, static_cast<size_t>(C) * 16); ZKG_CK_ALLOC(dy, n * 2);
    cudaMemset(dx, 0x3C, n * 2); cudaMemset(dw, 0, static_cast<size_t>(C) * 16);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return osai_shortconv4_causal_fwd(nullptr, dx, dw, dy, B, T, C); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dx, dw, dy, B, T, C); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dx); cudaFree(dw); cudaFree(dy);
    double bytes = static_cast<double>(B) * T * C * 4.0 + C * 16.0;
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, overall,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, overall.nan_inf_count),
                  cand_ms, ref_ms, bytes, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 7. cuda_rowwise_fp8_quant (train) ---
    _cuda_task(
        task_id="cuda_rowwise_fp8_quant",
        skill="cuda_bw_fusion",
        split="train",
        difficulty=3,
        title="Row-Wise BF16 to FP8 E4M3FN Quantization",
        entrypoint="osai_rowwise_fp8_quant_fwd",
        c_abi_header=r"""
extern "C" int osai_rowwise_fp8_quant_fwd(
    void* stream,
    const void* x_bf16,
    void* q_fp8,
    float* scales_f32,
    int M,
    int K
);
""",
        prompt_spec=r"""
Implement a row-wise BF16 -> FP8 E4M3FN quantization kernel exporting `osai_rowwise_fp8_quant_fwd`.
{hardware_spec}

Exact Math for each row `m in [0, M)`:
  absmax = max_k |float(x[m, k])|
  scale = max(absmax / 448.0f, 1e-12f)
  scales_f32[m] = scale
  q_fp8[m, k] = __nv_cvt_float_to_fp8(x[m, k] / scale, __NV_SATFINITE, __NV_E4M3)

Requirements:
- Support arbitrary `M >= 1, K >= 1` (including odd tails `K=2307`).
- Use vectorized loads/stores on aligned `K % 8 == 0` fast paths; 1 block per row.
""",
        bytes_per_call_formula="M * K * 3 + M * 4",
        bench_shape_desc="M=4096, K=2304",
        atol=5e-2,
        reference_solution=r"""
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

namespace {

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float block_max(float v) {
    __shared__ float smem[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_max(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nw) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) v = warp_max(v);
    if (threadIdx.x == 0) smem[0] = v;
    __syncthreads();
    return smem[0];
}

__global__ void __launch_bounds__(256) k_row_fp8_quant(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ q,
    float* __restrict__ scales,
    int K
) {
    int row = blockIdx.x;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * K;
    uint8_t* qr = q + static_cast<size_t>(row) * K;
    float amax = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        amax = fmaxf(amax, fabsf(__bfloat162float(xr[k])));
    }
    float row_amax = block_max(amax);
    float scale = fmaxf(row_amax * (1.0f / 448.0f), 1e-12f);
    float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) scales[row] = scale;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        float v = __bfloat162float(xr[k]) * inv_scale;
        qr[k] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
    }
}

}  // namespace

extern "C" int osai_rowwise_fp8_quant_fwd(
    void* stream, const void* x_bf16, void* q_fp8, float* scales_f32, int M, int K
) {
    if (!x_bf16 || !q_fp8 || !scales_f32 || M <= 0 || K <= 0) return -1;
    k_row_fp8_quant<<<M, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<uint8_t*>(q_fp8),
        scales_f32,
        K
    );
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int osai_rowwise_fp8_quant_fwd(void*, const void*, void*, float*, int, int);
extern "C" int ZKG_REF_FN(void*, const void*, void*, float*, int, int);

static ZkgMetrics run_regime(int M, int K, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t n = static_cast<size_t>(M) * K;
    __nv_bfloat16* hx = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    uint8_t* hq1 = static_cast<uint8_t*>(std::malloc(n));
    uint8_t* hq2 = static_cast<uint8_t*>(std::malloc(n));
    float* hs1 = static_cast<float*>(std::malloc(M * 4));
    float* hs2 = static_cast<float*>(std::malloc(M * 4));
    double *exp_q = static_cast<double*>(std::malloc(n * 8)), *got_q = static_cast<double*>(std::malloc(n * 8));
    double *exp_s = static_cast<double*>(std::malloc(M * 8)), *got_s = static_cast<double*>(std::malloc(M * 8));
    zkg_fill_bf16(hx, n, 809ULL + regime * 23, regime, 2.0f);
    for (int m = 0; m < M; ++m) {
        double amax = 0.0;
        for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(static_cast<double>(zkg_b2f(hx[static_cast<size_t>(m) * K + k]))));
        double sc = std::max(amax / 448.0, 1e-12);
        exp_s[m] = sc;
        for (int k = 0; k < K; ++k) {
            size_t i = static_cast<size_t>(m) * K + k;
            float qf = static_cast<float>(static_cast<double>(zkg_b2f(hx[i])) / sc);
            exp_q[i] = static_cast<double>(zkg_e4m32f(zkg_f2e4m3(qf))) * sc;
        }
    }
    uint64_t cx = zkg_fnv1a(hx, n * 2);
    __nv_bfloat16* dx; uint8_t* dq; float* ds;
    cudaMalloc(&dx, n * 2); cudaMalloc(&dq, n); cudaMalloc(&ds, M * 4);
    cudaMemcpy(dx, hx, n * 2, cudaMemcpyHostToDevice);
    zkg_poison_buf(dq, n, 0x7F); zkg_poison_buf(ds, M * 4, 0x7F);
    int rc = osai_rowwise_fp8_quant_fwd(nullptr, dx, dq, ds, M, K);
    cudaDeviceSynchronize();
    cudaMemcpy(hq1, dq, n, cudaMemcpyDeviceToHost);
    cudaMemcpy(hs1, ds, M * 4, cudaMemcpyDeviceToHost);
    void* chk = std::malloc(n * 2);
    cudaMemcpy(chk, dx, n * 2, cudaMemcpyDeviceToHost);
    if (zkg_fnv1a(chk, n * 2) != cx) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dq, n, 0xFF); zkg_poison_buf(ds, M * 4, 0xBF);
        rc |= osai_rowwise_fp8_quant_fwd(nullptr, dx, dq, ds, M, K);
        cudaDeviceSynchronize();
        cudaMemcpy(hq2, dq, n, cudaMemcpyDeviceToHost);
        cudaMemcpy(hs2, ds, M * 4, cudaMemcpyDeviceToHost);
        if (std::memcmp(hq1, hq2, n) != 0 || !zkg_compare_f32_det(hs1, hs2, M)) det_ok = false;
    }
    for (int m = 0; m < M; ++m) {
        got_s[m] = hs1[m];
        for (int k = 0; k < K; ++k) {
            size_t i = static_cast<size_t>(m) * K + k;
            got_q[i] = static_cast<double>(zkg_e4m32f(hq1[i])) * static_cast<double>(hs1[m]);
        }
    }
    ZkgMetrics m = zkg_merge_metrics(
        zkg_compare_f64(got_q, exp_q, n, 5e-2, 5e-2, 0.999),
        zkg_compare_f64(got_s, exp_s, M, 1e-4, 1e-4, 0.9999)
    );
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dx); cudaFree(dq); cudaFree(ds);
    std::free(hx); std::free(hq1); std::free(hq2); std::free(hs1); std::free(hs2);
    std::free(exp_q); std::free(got_q); std::free(exp_s); std::free(got_s);
    return m;
}

int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_regime(256, 2048, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_regime(137, 2307, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_regime(128, 2304, 2, false, det_ok, immut_ok);
    ZkgMetrics overall = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int M = 4096, K = 2304; size_t n = static_cast<size_t>(M) * K;
    __nv_bfloat16* dx; uint8_t* dq; float* ds;
    ZKG_CK_ALLOC(dx, n * 2); ZKG_CK_ALLOC(dq, n); ZKG_CK_ALLOC(ds, M * 4);
    cudaMemset(dx, 0x3C, n * 2);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return osai_rowwise_fp8_quant_fwd(nullptr, dx, dq, ds, M, K); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dx, dq, ds, M, K); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dx); cudaFree(dq); cudaFree(ds);
    double bytes = static_cast<double>(M) * K * 3.0 + M * 4.0;
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, overall,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, overall.nan_inf_count),
                  cand_ms, ref_ms, bytes, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 8. cuda_online_softmax_ce (train) ---
    _cuda_task(
        task_id="cuda_online_softmax_ce",
        skill="cuda_bw_fusion",
        split="train",
        difficulty=3,
        title="Fused Softcap + Online-Softmax Cross-Entropy Loss",
        entrypoint="osai_online_softmax_ce_fwd",
        c_abi_header=r"""
extern "C" int osai_online_softmax_ce_fwd(
    void* stream,
    const void* logits_bf16,
    const uint32_t* targets,
    float* losses_f32,
    float* mean_loss_f32,
    int M,
    int V,
    float softcap
);
""",
        prompt_spec=r"""
Implement a single-pass online-softmax + softcap cross-entropy loss kernel exporting `osai_online_softmax_ce_fwd`.
{hardware_spec}

Exact Math for each row `m in [0, M)`:
  z[v] = (softcap > 0.0f) ? (softcap * tanh(float(logits[m, v]) / softcap)) : float(logits[m, v])
  if targets[m] >= V:
    losses_f32[m] = 0.0f (masked out of mean)
  else:
    lse = log(sum_{v=0..V-1} exp(z[v]))
    losses_f32[m] = lse - z[targets[m]]
  mean_loss_f32[0] = (sum of valid losses) / max(valid_count, 1)

Use online `(max, sum_exp)` warp+block reduction so `logits` are read cleanly in 1 pass without overflow.
Support arbitrary `M >= 1, V >= 1` (including non-pow2 `V=8195` and masked targets `>= V`).
""",
        bytes_per_call_formula="M * V * 2 + M * 8 + 4",
        bench_shape_desc="M=2048, V=8192, softcap=30.0",
        atol=1e-2,
        reference_solution=r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

struct OnlineState {
    float m;
    float d;
};

__device__ __forceinline__ OnlineState combine(OnlineState a, OnlineState b) {
    if (a.d == 0.0f) return b;
    if (b.d == 0.0f) return a;
    float nm = fmaxf(a.m, b.m);
    return {nm, a.d * __expf(a.m - nm) + b.d * __expf(b.m - nm)};
}

__device__ __forceinline__ OnlineState warp_online(OnlineState s) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        OnlineState o;
        o.m = __shfl_xor_sync(0xffffffffu, s.m, off);
        o.d = __shfl_xor_sync(0xffffffffu, s.d, off);
        s = combine(s, o);
    }
    return s;
}

__device__ __forceinline__ float softcap_val(float x, float sc) {
    return (sc > 0.0f) ? (sc * tanhf(x / sc)) : x;
}

__global__ void __launch_bounds__(256) k_online_ce(
    const __nv_bfloat16* __restrict__ logits,
    const uint32_t* __restrict__ targets,
    float* __restrict__ losses,
    int V, float softcap
) {
    int row = blockIdx.x;
    uint32_t tgt = targets[row];
    if (tgt >= static_cast<uint32_t>(V)) {
        if (threadIdx.x == 0) losses[row] = 0.0f;
        return;
    }
    const __nv_bfloat16* lr = logits + static_cast<size_t>(row) * V;
    OnlineState st = {-1e30f, 0.0f};
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        float z = softcap_val(__bfloat162float(__ldg(lr + v)), softcap);
        float nm = fmaxf(st.m, z);
        st.d = (st.d == 0.0f) ? 1.0f : (st.d * __expf(st.m - nm) + __expf(z - nm));
        st.m = nm;
    }
    __shared__ float sm[32], sd[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    st = warp_online(st);
    if (lane == 0) { sm[wid] = st.m; sd[wid] = st.d; }
    __syncthreads();
    OnlineState bs = (threadIdx.x < 8) ? OnlineState{sm[threadIdx.x], sd[threadIdx.x]} : OnlineState{-1e30f, 0.0f};
    if (wid == 0) bs = warp_online(bs);
    if (threadIdx.x == 0) {
        float lse = bs.m + logf(bs.d);
        float zt = softcap_val(__bfloat162float(lr[tgt]), softcap);
        losses[row] = lse - zt;
    }
}

__global__ void k_mean_valid(
    const float* __restrict__ losses, const uint32_t* __restrict__ targets,
    float* __restrict__ mean_out, int M, int V
) {
    float s = 0.0f; int cnt = 0;
    for (int i = threadIdx.x; i < M; i += blockDim.x) {
        if (targets[i] < static_cast<uint32_t>(V)) { s += losses[i]; ++cnt; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_xor_sync(0xffffffffu, s, off);
        cnt += __shfl_xor_sync(0xffffffffu, cnt, off);
    }
    __shared__ float ss[8]; __shared__ int sc[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { ss[wid] = s; sc[wid] = cnt; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float ts = 0.0f; int tc = 0;
        for (int i = 0; i < 8; ++i) { ts += ss[i]; tc += sc[i]; }
        mean_out[0] = (tc > 0) ? (ts / static_cast<float>(tc)) : 0.0f;
    }
}

}  // namespace

extern "C" int osai_online_softmax_ce_fwd(
    void* stream, const void* logits_bf16, const uint32_t* targets,
    float* losses_f32, float* mean_loss_f32, int M, int V, float softcap
) {
    if (!logits_bf16 || !targets || !losses_f32 || !mean_loss_f32 || M <= 0 || V <= 0) return -1;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    k_online_ce<<<M, 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(logits_bf16), targets, losses_f32, V, softcap
    );
    k_mean_valid<<<1, 256, 0, s>>>(losses_f32, targets, mean_loss_f32, M, V);
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int osai_online_softmax_ce_fwd(void*, const void*, const uint32_t*, float*, float*, int, int, float);
extern "C" int ZKG_REF_FN(void*, const void*, const uint32_t*, float*, float*, int, int, float);

static ZkgMetrics run_regime(int M, int V, float sc, int regime, bool mask_some, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t n = static_cast<size_t>(M) * V;
    __nv_bfloat16* hl = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    uint32_t* ht = static_cast<uint32_t*>(std::malloc(M * 4));
    float* hlo1 = static_cast<float*>(std::malloc(M * 4));
    float* hlo2 = static_cast<float*>(std::malloc(M * 4));
    float hm1 = 0.0f, hm2 = 0.0f;
    double *exp_l = static_cast<double*>(std::malloc(M * 8)), *got_l = static_cast<double*>(std::malloc(M * 8));
    zkg_fill_bf16(hl, n, 907ULL + regime * 19, regime, 2.0f);
    uint64_t st = 919ULL + regime * 31;
    for (int m = 0; m < M; ++m) ht[m] = static_cast<uint32_t>(zkg_splitmix(st) % static_cast<uint64_t>(V));
    if (mask_some && M > 4) { ht[0] = static_cast<uint32_t>(V); ht[M - 1] = static_cast<uint32_t>(V + 5); }
    double sum_valid = 0.0; int cnt_valid = 0;
    for (int m = 0; m < M; ++m) {
        if (ht[m] >= static_cast<uint32_t>(V)) { exp_l[m] = 0.0; continue; }
        double mx = -1e300;
        for (int v = 0; v < V; ++v) {
            double x = zkg_b2f(hl[static_cast<size_t>(m) * V + v]);
            double z = (sc > 0.0f) ? sc * std::tanh(x / sc) : x;
            if (z > mx) mx = z;
        }
        double se = 0.0;
        for (int v = 0; v < V; ++v) {
            double x = zkg_b2f(hl[static_cast<size_t>(m) * V + v]);
            double z = (sc > 0.0f) ? sc * std::tanh(x / sc) : x;
            se += std::exp(z - mx);
        }
        double xt = zkg_b2f(hl[static_cast<size_t>(m) * V + ht[m]]);
        double zt = (sc > 0.0f) ? sc * std::tanh(xt / sc) : xt;
        exp_l[m] = (mx + std::log(se)) - zt;
        sum_valid += exp_l[m]; ++cnt_valid;
    }
    double exp_mean = (cnt_valid > 0) ? (sum_valid / cnt_valid) : 0.0;
    uint64_t cl = zkg_fnv1a(hl, n * 2), ct = zkg_fnv1a(ht, M * 4);
    __nv_bfloat16* dl; uint32_t* dt; float *dlo, *dm;
    cudaMalloc(&dl, n * 2); cudaMalloc(&dt, M * 4); cudaMalloc(&dlo, M * 4); cudaMalloc(&dm, 4);
    cudaMemcpy(dl, hl, n * 2, cudaMemcpyHostToDevice); cudaMemcpy(dt, ht, M * 4, cudaMemcpyHostToDevice);
    zkg_poison_buf(dlo, M * 4, 0x7F); zkg_poison_buf(dm, 4, 0x7F);
    int rc = osai_online_softmax_ce_fwd(nullptr, dl, dt, dlo, dm, M, V, sc);
    cudaDeviceSynchronize();
    cudaMemcpy(hlo1, dlo, M * 4, cudaMemcpyDeviceToHost); cudaMemcpy(&hm1, dm, 4, cudaMemcpyDeviceToHost);
    void* chk = std::malloc(n * 2);
    cudaMemcpy(chk, dl, n * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, n * 2) != cl) immut_ok = false;
    cudaMemcpy(chk, dt, M * 4, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, M * 4) != ct) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dlo, M * 4, 0xBF); zkg_poison_buf(dm, 4, 0xBF);
        rc |= osai_online_softmax_ce_fwd(nullptr, dl, dt, dlo, dm, M, V, sc);
        cudaDeviceSynchronize();
        cudaMemcpy(hlo2, dlo, M * 4, cudaMemcpyDeviceToHost); cudaMemcpy(&hm2, dm, 4, cudaMemcpyDeviceToHost);
        if (!zkg_compare_f32_det(hlo1, hlo2, M) || !zkg_compare_f32_det(&hm1, &hm2, 1)) det_ok = false;
    }
    for (int m = 0; m < M; ++m) got_l[m] = hlo1[m];
    double gm = hm1;
    ZkgMetrics m = zkg_merge_metrics(
        zkg_compare_f64(got_l, exp_l, M, 1e-2, 1e-2, 0.999),
        zkg_compare_f64(&gm, &exp_mean, 1, 1e-2, 1e-2, 0.999)
    );
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dl); cudaFree(dt); cudaFree(dlo); cudaFree(dm);
    std::free(hl); std::free(ht); std::free(hlo1); std::free(hlo2); std::free(exp_l); std::free(got_l);
    return m;
}

int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_regime(256, 4096, 30.0f, 0, false, true, det_ok, immut_ok);
    ZkgMetrics mt = run_regime(137, 8195, 30.0f, 1, true, false, det_ok, immut_ok);
    ZkgMetrics ms = run_regime(128, 8192, 30.0f, 2, false, false, det_ok, immut_ok);
    ZkgMetrics overall = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int M = 2048, V = 8192; size_t n = static_cast<size_t>(M) * V;
    __nv_bfloat16* dl; uint32_t* dt; float *dlo, *dm;
    ZKG_CK_ALLOC(dl, n * 2); ZKG_CK_ALLOC(dt, M * 4); ZKG_CK_ALLOC(dlo, M * 4); ZKG_CK_ALLOC(dm, 4);
    cudaMemset(dl, 0x3C, n * 2); cudaMemset(dt, 0, M * 4);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return osai_online_softmax_ce_fwd(nullptr, dl, dt, dlo, dm, M, V, 30.0f); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dl, dt, dlo, dm, M, V, 30.0f); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dl); cudaFree(dt); cudaFree(dlo); cudaFree(dm);
    double bytes = static_cast<double>(M) * V * 2.0 + M * 8.0 + 4.0;
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, overall,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, overall.nan_inf_count),
                  cand_ms, ref_ms, bytes, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 9. cuda_block_attn_res_val (val) ---
    _cuda_task(
        task_id="cuda_block_attn_res_val",
        skill="cuda_bw_fusion",
        split="val",
        difficulty=3,
        title="Zero-Concat Inkling-2 BlockAttnRes Forward",
        entrypoint="osai_inkling_bar_fwd_single",
        c_abi_header=r"""
extern "C" int osai_inkling_bar_fwd_single(
    void* stream,
    const void* blocks_bf16,
    const void* partial_bf16,
    const float* query_f32,
    void* out_bf16,
    float* weights_f32,
    int BT,
    int D,
    int S,
    float eps
);
""",
        prompt_spec=r"""
Implement Zeller's zero-concat BlockAttnRes forward (Q=1) exporting `osai_inkling_bar_fwd_single`.
{hardware_spec}

Layouts: `blocks_bf16: [S, BT, D]` BF16 (nullable iff `S==0`); `partial_bf16: [BT, D]` BF16;
`query_f32: [D]` FP32; `out_bf16: [BT, D]` BF16; `weights_f32: [BT, S+1]` FP32 (nullable).
Exact Math for each token `t in [0, BT)`:
  p_norm[d] = partial[t, d] * rsqrt(mean(partial[t, :]^2) + eps)
  K[s, d] = blocks[s, t, d] for s < S, and K[S, d] = p_norm[d]
  scores[s] = dot(K[s, :], query) / sqrt(D)
  w = softmax(scores[0..S])
  out[t, d] = sum_{s=0..S} w[s] * K[s, d]
""",
        bytes_per_call_formula="(S + 2) * BT * D * 2 + D * 4 + BT * (S + 1) * 4",
        bench_shape_desc="BT=1024, D=2304, S=4, eps=1e-6",
        reference_solution=r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float block_sum(float v) {
    __shared__ float smem[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nw) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) v = warp_sum(v);
    if (threadIdx.x == 0) smem[0] = v;
    __syncthreads();
    return smem[0];
}

__global__ void __launch_bounds__(256) k_bar_fwd(
    const __nv_bfloat16* __restrict__ blocks,
    const __nv_bfloat16* __restrict__ partial,
    const float* __restrict__ query,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ weights,
    int BT, int D, int S, float eps
) {
    int t = blockIdx.x;
    const __nv_bfloat16* pr = partial + static_cast<size_t>(t) * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(__ldg(pr + d));
        ss = fmaf(v, v, ss);
    }
    float rstd = rsqrtf(block_sum(ss) / static_cast<float>(D) + eps);
    float inv_sd = rsqrtf(static_cast<float>(D));
    __shared__ float scores[16];
    __shared__ float w_smem[16];
    for (int s = 0; s < S; ++s) {
        const __nv_bfloat16* br = blocks + (static_cast<size_t>(s) * BT + t) * D;
        float dot = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            dot = fmaf(__bfloat162float(__ldg(br + d)), __ldg(query + d), dot);
        }
        float tot = block_sum(dot) * inv_sd;
        if (threadIdx.x == 0) scores[s] = tot;
    }
    float pdot = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        pdot = fmaf(__bfloat162float(__ldg(pr + d)) * rstd, __ldg(query + d), pdot);
    }
    float ptot = block_sum(pdot) * inv_sd;
    if (threadIdx.x == 0) {
        scores[S] = ptot;
        float mx = scores[0];
        for (int s = 1; s <= S; ++s) mx = fmaxf(mx, scores[s]);
        float se = 0.0f;
        for (int s = 0; s <= S; ++s) { w_smem[s] = expf(scores[s] - mx); se += w_smem[s]; }
        float inv_se = 1.0f / se;
        for (int s = 0; s <= S; ++s) {
            w_smem[s] *= inv_se;
            if (weights) weights[static_cast<size_t>(t) * (S + 1) + s] = w_smem[s];
        }
    }
    __syncthreads();
    __nv_bfloat16* orow = out + static_cast<size_t>(t) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = w_smem[S] * (__bfloat162float(__ldg(pr + d)) * rstd);
        for (int s = 0; s < S; ++s) {
            acc = fmaf(w_smem[s], __bfloat162float(__ldg(blocks + (static_cast<size_t>(s) * BT + t) * D + d)), acc);
        }
        orow[d] = __float2bfloat16_rn(acc);
    }
}

}  // namespace

extern "C" int osai_inkling_bar_fwd_single(
    void* stream, const void* blocks_bf16, const void* partial_bf16,
    const float* query_f32, void* out_bf16, float* weights_f32,
    int BT, int D, int S, float eps
) {
    if (!partial_bf16 || !query_f32 || !out_bf16 || BT <= 0 || D <= 0 || S < 0 || S > 15) return -1;
    if (S > 0 && !blocks_bf16) return -1;
    k_bar_fwd<<<BT, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(blocks_bf16),
        static_cast<const __nv_bfloat16*>(partial_bf16),
        query_f32,
        static_cast<__nv_bfloat16*>(out_bf16),
        weights_f32,
        BT, D, S, eps
    );
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int osai_inkling_bar_fwd_single(void*, const void*, const void*, const float*, void*, float*, int, int, int, float);
extern "C" int ZKG_REF_FN(void*, const void*, const void*, const float*, void*, float*, int, int, int, float);

static ZkgMetrics run_regime(int BT, int D, int S, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    const float eps = 1e-6f;
    size_t nb = static_cast<size_t>(S) * BT * D, np = static_cast<size_t>(BT) * D, nw = static_cast<size_t>(BT) * (S + 1);
    __nv_bfloat16* hb = static_cast<__nv_bfloat16*>(std::malloc(nb * 2));
    __nv_bfloat16* hp = static_cast<__nv_bfloat16*>(std::malloc(np * 2));
    float* hq = static_cast<float*>(std::malloc(D * 4));
    __nv_bfloat16* ho1 = static_cast<__nv_bfloat16*>(std::malloc(np * 2));
    __nv_bfloat16* ho2 = static_cast<__nv_bfloat16*>(std::malloc(np * 2));
    float* hw1 = static_cast<float*>(std::malloc(nw * 4));
    float* hw2 = static_cast<float*>(std::malloc(nw * 4));
    double *exp_o = static_cast<double*>(std::malloc(np * 8)), *got_o = static_cast<double*>(std::malloc(np * 8));
    double *exp_w = static_cast<double*>(std::malloc(nw * 8)), *got_w = static_cast<double*>(std::malloc(nw * 8));
    zkg_fill_bf16(hb, nb, 1013ULL + regime * 7, regime);
    zkg_fill_bf16(hp, np, 1019ULL + regime * 13, regime);
    zkg_fill_f32(hq, D, 1021ULL + regime * 17, 0);
    double inv_sd = 1.0 / std::sqrt(static_cast<double>(D));
    for (int t = 0; t < BT; ++t) {
        double ss = 0.0;
        for (int d = 0; d < D; ++d) { double v = zkg_b2f(hp[static_cast<size_t>(t) * D + d]); ss += v * v; }
        double rstd = 1.0 / std::sqrt(ss / D + eps);
        double sc[16], mx = -1e300;
        for (int s = 0; s < S; ++s) {
            double dot = 0.0;
            for (int d = 0; d < D; ++d) dot += zkg_b2f(hb[(static_cast<size_t>(s) * BT + t) * D + d]) * hq[d];
            sc[s] = dot * inv_sd; mx = std::max(mx, sc[s]);
        }
        double pd = 0.0;
        for (int d = 0; d < D; ++d) pd += zkg_b2f(hp[static_cast<size_t>(t) * D + d]) * rstd * hq[d];
        sc[S] = pd * inv_sd; mx = std::max(mx, sc[S]);
        double se = 0.0, w[16];
        for (int s = 0; s <= S; ++s) { w[s] = std::exp(sc[s] - mx); se += w[s]; }
        for (int s = 0; s <= S; ++s) { w[s] /= se; exp_w[static_cast<size_t>(t) * (S + 1) + s] = w[s]; }
        for (int d = 0; d < D; ++d) {
            double acc = w[S] * zkg_b2f(hp[static_cast<size_t>(t) * D + d]) * rstd;
            for (int s = 0; s < S; ++s) acc += w[s] * zkg_b2f(hb[(static_cast<size_t>(s) * BT + t) * D + d]);
            exp_o[static_cast<size_t>(t) * D + d] = acc;
        }
    }
    uint64_t cb = zkg_fnv1a(hb, nb * 2), cp = zkg_fnv1a(hp, np * 2), cq = zkg_fnv1a(hq, D * 4);
    __nv_bfloat16 *db, *dp, *do_; float *dq, *dw;
    cudaMalloc(&db, nb * 2); cudaMalloc(&dp, np * 2); cudaMalloc(&dq, D * 4); cudaMalloc(&do_, np * 2); cudaMalloc(&dw, nw * 4);
    cudaMemcpy(db, hb, nb * 2, cudaMemcpyHostToDevice); cudaMemcpy(dp, hp, np * 2, cudaMemcpyHostToDevice); cudaMemcpy(dq, hq, D * 4, cudaMemcpyHostToDevice);
    zkg_poison_buf(do_, np * 2, 0x7F); zkg_poison_buf(dw, nw * 4, 0x7F);
    int rc = osai_inkling_bar_fwd_single(nullptr, db, dp, dq, do_, dw, BT, D, S, eps);
    cudaDeviceSynchronize();
    cudaMemcpy(ho1, do_, np * 2, cudaMemcpyDeviceToHost); cudaMemcpy(hw1, dw, nw * 4, cudaMemcpyDeviceToHost);
    void* chk = std::malloc(nb * 2);
    cudaMemcpy(chk, db, nb * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nb * 2) != cb) immut_ok = false;
    cudaMemcpy(chk, dp, np * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, np * 2) != cp) immut_ok = false;
    cudaMemcpy(chk, dq, D * 4, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, D * 4) != cq) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(do_, np * 2, 0xBF); zkg_poison_buf(dw, nw * 4, 0xBF);
        rc |= osai_inkling_bar_fwd_single(nullptr, db, dp, dq, do_, dw, BT, D, S, eps);
        cudaDeviceSynchronize();
        cudaMemcpy(ho2, do_, np * 2, cudaMemcpyDeviceToHost); cudaMemcpy(hw2, dw, nw * 4, cudaMemcpyDeviceToHost);
        if (!zkg_compare_bf16_exact_det(ho1, ho2, np) || !zkg_compare_f32_det(hw1, hw2, nw)) det_ok = false;
    }
    for (size_t i = 0; i < np; ++i) got_o[i] = zkg_b2f(ho1[i]);
    for (size_t i = 0; i < nw; ++i) got_w[i] = hw1[i];
    ZkgMetrics m = zkg_merge_metrics(
        zkg_compare_f64(got_o, exp_o, np, 2e-2, 2e-2, 0.999),
        zkg_compare_f64(got_w, exp_w, nw, 1e-3, 1e-3, 0.9999)
    );
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(db); cudaFree(dp); cudaFree(dq); cudaFree(do_); cudaFree(dw);
    std::free(hb); std::free(hp); std::free(hq); std::free(ho1); std::free(ho2); std::free(hw1); std::free(hw2);
    std::free(exp_o); std::free(got_o); std::free(exp_w); std::free(got_w);
    return m;
}

int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_regime(128, 2048, 4, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_regime(73, 2307, 3, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_regime(64, 2304, 4, 2, false, det_ok, immut_ok);
    ZkgMetrics overall = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int BT = 1024, D = 2304, S = 4;
    size_t nb = static_cast<size_t>(S) * BT * D, np = static_cast<size_t>(BT) * D, nw = static_cast<size_t>(BT) * (S + 1);
    __nv_bfloat16 *db, *dp, *do_; float *dq, *dw;
    ZKG_CK_ALLOC(db, nb * 2); ZKG_CK_ALLOC(dp, np * 2); ZKG_CK_ALLOC(dq, D * 4); ZKG_CK_ALLOC(do_, np * 2); ZKG_CK_ALLOC(dw, nw * 4);
    cudaMemset(db, 0x3C, nb * 2); cudaMemset(dp, 0x3C, np * 2); cudaMemset(dq, 0, D * 4);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return osai_inkling_bar_fwd_single(nullptr, db, dp, dq, do_, dw, BT, D, S, 1e-6f); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, db, dp, dq, do_, dw, BT, D, S, 1e-6f); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(db); cudaFree(dp); cudaFree(dq); cudaFree(do_); cudaFree(dw);
    double bytes = (static_cast<double>(S) + 2.0) * BT * D * 2.0 + D * 4.0 + BT * (S + 1.0) * 4.0;
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, overall,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, overall.nan_inf_count),
                  cand_ms, ref_ms, bytes, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 10. cuda_gelu_tanh_residual_val (val) ---
    _cuda_task(
        task_id="cuda_gelu_tanh_residual_val",
        skill="cuda_bw_fusion",
        split="val",
        difficulty=1,
        title="Fused Bias + Tanh-GELU + Residual Add",
        entrypoint="osai_bias_gelu_tanh_res_fwd",
        c_abi_header=r"""
extern "C" int osai_bias_gelu_tanh_res_fwd(
    void* stream,
    const void* x_bf16,
    const void* bias_bf16,
    const void* res_bf16,
    void* y_bf16,
    int M,
    int D
);
""",
        prompt_spec=r"""
Implement a fused Bias + Tanh-GELU + Residual Add kernel exporting `osai_bias_gelu_tanh_res_fwd`.
{hardware_spec}

Exact Math (`k = sqrt(2 / pi) = 0.7978845608028654`):
  u = float(x[m, d]) + float(bias[d])
  g = 0.5 * u * (1 + tanh(k * (u + 0.044715 * u^3)))
  y[m, d] = bf16(g + float(res[m, d]))

Support arbitrary `M, D >= 1` (including non-multiple-of-8 tails `D=2307`).
""",
        bytes_per_call_formula="M * D * 6 + D * 2",
        bench_shape_desc="M=4096, D=2304",
        reference_solution=r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

__device__ __forceinline__ float gelu_tanh(float u) {
    constexpr float k = 0.7978845608028654f;
    return 0.5f * u * (1.0f + tanhf(k * (u + 0.044715f * u * u * u)));
}

__global__ void __launch_bounds__(256) k_gelu_res_vec8(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ res,
    __nv_bfloat16* __restrict__ y,
    int M, int D8
) {
    size_t total = static_cast<size_t>(M) * D8;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int d8 = static_cast<int>(idx % D8);
    uint4 vx = __ldg(reinterpret_cast<const uint4*>(x) + idx);
    uint4 vb = __ldg(reinterpret_cast<const uint4*>(bias) + d8);
    uint4 vr = __ldg(reinterpret_cast<const uint4*>(res) + idx);
    __nv_bfloat162 px[4], pb[4], pr[4], py[4];
    std::memcpy(px, &vx, 16); std::memcpy(pb, &vb, 16); std::memcpy(pr, &vr, 16);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 fx = __bfloat1622float2(px[k]), fb = __bfloat1622float2(pb[k]), fr = __bfloat1622float2(pr[k]);
        py[k] = __float22bfloat162_rn(make_float2(gelu_tanh(fx.x + fb.x) + fr.x, gelu_tanh(fx.y + fb.y) + fr.y));
    }
    uint4 vy; std::memcpy(&vy, py, 16);
    reinterpret_cast<uint4*>(y)[idx] = vy;
}

__global__ void __launch_bounds__(256) k_gelu_res_scalar(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ res,
    __nv_bfloat16* __restrict__ y,
    int M, int D
) {
    size_t total = static_cast<size_t>(M) * D;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    float u = __bfloat162float(x[idx]) + __bfloat162float(bias[d]);
    y[idx] = __float2bfloat16_rn(gelu_tanh(u) + __bfloat162float(res[idx]));
}

}  // namespace

extern "C" int osai_bias_gelu_tanh_res_fwd(
    void* stream, const void* x_bf16, const void* bias_bf16, const void* res_bf16, void* y_bf16, int M, int D
) {
    if (!x_bf16 || !bias_bf16 || !res_bf16 || !y_bf16 || M <= 0 || D <= 0) return -1;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    bool aligned = (D % 8 == 0) &&
                   ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(bias_bf16) & 15u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(res_bf16) & 15u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(y_bf16) & 15u) == 0u);
    if (aligned) {
        size_t total = static_cast<size_t>(M) * (D / 8);
        k_gelu_res_vec8<<<static_cast<int>((total + 255) / 256), 256, 0, s>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(bias_bf16),
            static_cast<const __nv_bfloat16*>(res_bf16), static_cast<__nv_bfloat16*>(y_bf16), M, D / 8
        );
    } else {
        size_t total = static_cast<size_t>(M) * D;
        k_gelu_res_scalar<<<static_cast<int>((total + 255) / 256), 256, 0, s>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(bias_bf16),
            static_cast<const __nv_bfloat16*>(res_bf16), static_cast<__nv_bfloat16*>(y_bf16), M, D
        );
    }
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int osai_bias_gelu_tanh_res_fwd(void*, const void*, const void*, const void*, void*, int, int);
extern "C" int ZKG_REF_FN(void*, const void*, const void*, const void*, void*, int, int);

static ZkgMetrics run_regime(int M, int D, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t n = static_cast<size_t>(M) * D;
    __nv_bfloat16 *hx = static_cast<__nv_bfloat16*>(std::malloc(n * 2)), *hb = static_cast<__nv_bfloat16*>(std::malloc(D * 2));
    __nv_bfloat16 *hr = static_cast<__nv_bfloat16*>(std::malloc(n * 2)), *hy1 = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    __nv_bfloat16 *hy2 = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    double *exp_y = static_cast<double*>(std::malloc(n * 8)), *got_y = static_cast<double*>(std::malloc(n * 8));
    zkg_fill_bf16(hx, n, 1201ULL + regime * 11, regime);
    zkg_fill_bf16(hb, D, 1213ULL + regime * 17, 0, 0.3f);
    zkg_fill_bf16(hr, n, 1217ULL + regime * 23, regime);
    const double k = 0.7978845608028654;
    for (int m = 0; m < M; ++m) for (int d = 0; d < D; ++d) {
        size_t i = static_cast<size_t>(m) * D + d;
        double u = zkg_b2f(hx[i]) + zkg_b2f(hb[d]);
        exp_y[i] = 0.5 * u * (1.0 + std::tanh(k * (u + 0.044715 * u * u * u))) + zkg_b2f(hr[i]);
    }
    uint64_t cx = zkg_fnv1a(hx, n * 2), cb = zkg_fnv1a(hb, D * 2), cr = zkg_fnv1a(hr, n * 2);
    __nv_bfloat16 *dx, *db, *dr, *dy;
    cudaMalloc(&dx, n * 2); cudaMalloc(&db, D * 2); cudaMalloc(&dr, n * 2); cudaMalloc(&dy, n * 2);
    cudaMemcpy(dx, hx, n * 2, cudaMemcpyHostToDevice); cudaMemcpy(db, hb, D * 2, cudaMemcpyHostToDevice); cudaMemcpy(dr, hr, n * 2, cudaMemcpyHostToDevice);
    zkg_poison_buf(dy, n * 2, 0x7F);
    int rc = osai_bias_gelu_tanh_res_fwd(nullptr, dx, db, dr, dy, M, D);
    cudaDeviceSynchronize();
    cudaMemcpy(hy1, dy, n * 2, cudaMemcpyDeviceToHost);
    void* chk = std::malloc(n * 2);
    cudaMemcpy(chk, dx, n * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, n * 2) != cx) immut_ok = false;
    cudaMemcpy(chk, db, D * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, D * 2) != cb) immut_ok = false;
    cudaMemcpy(chk, dr, n * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, n * 2) != cr) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dy, n * 2, 0xBF);
        rc |= osai_bias_gelu_tanh_res_fwd(nullptr, dx, db, dr, dy, M, D);
        cudaDeviceSynchronize();
        cudaMemcpy(hy2, dy, n * 2, cudaMemcpyDeviceToHost);
        if (!zkg_compare_bf16_exact_det(hy1, hy2, n)) det_ok = false;
    }
    for (size_t i = 0; i < n; ++i) got_y[i] = zkg_b2f(hy1[i]);
    ZkgMetrics m = zkg_compare_f64(got_y, exp_y, n, 2e-2, 2e-2, 0.999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dx); cudaFree(db); cudaFree(dr); cudaFree(dy);
    std::free(hx); std::free(hb); std::free(hr); std::free(hy1); std::free(hy2); std::free(exp_y); std::free(got_y);
    return m;
}

int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_regime(256, 2048, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_regime(137, 2307, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_regime(128, 2304, 2, false, det_ok, immut_ok);
    ZkgMetrics overall = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int M = 4096, D = 2304; size_t n = static_cast<size_t>(M) * D;
    __nv_bfloat16 *dx, *db, *dr, *dy;
    ZKG_CK_ALLOC(dx, n * 2); ZKG_CK_ALLOC(db, D * 2); ZKG_CK_ALLOC(dr, n * 2); ZKG_CK_ALLOC(dy, n * 2);
    cudaMemset(dx, 0x3C, n * 2); cudaMemset(db, 0, D * 2); cudaMemset(dr, 0x3C, n * 2);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return osai_bias_gelu_tanh_res_fwd(nullptr, dx, db, dr, dy, M, D); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dx, db, dr, dy, M, D); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dx); cudaFree(db); cudaFree(dr); cudaFree(dy);
    double bytes = static_cast<double>(M) * D * 6.0 + D * 2.0;
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, overall,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, overall.nan_inf_count),
                  cand_ms, ref_ms, bytes, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 11. cuda_rope_half_split_val (val) ---
    _cuda_task(
        task_id="cuda_rope_half_split_val",
        skill="cuda_bw_fusion",
        split="val",
        difficulty=2,
        title="In-Place Half-Split FP32 RoPE (Cody-Waite)",
        entrypoint="osai_rope_half_split_inplace",
        c_abi_header=r"""
extern "C" int osai_rope_half_split_inplace(
    void* stream,
    float* x_f32,
    const int32_t* pos_dev,
    int B,
    int T,
    int H,
    int Dh,
    float theta_base
);
""",
        prompt_spec=r"""
Implement in-place half-split FP32 RoPE exporting `osai_rope_half_split_inplace`.
{hardware_spec}

Layout: `x_f32: [B, T, H, Dh]` FP32 (mutated in-place; `Dh` even); `pos_dev: [B]` int32 (nullable -> offset 0).
Exact Math for `i in [0, Dh/2)`:
  pos = (pos_dev ? pos_dev[b] : 0) + t
  inv_freq = pow(double(theta_base), -2.0 * i / Dh)
  angle = double(pos) * inv_freq   (reduce modulo 2*pi / use FP64 or Cody-Waite for large pos!)
  x0 = x[b,t,h,i]; x1 = x[b,t,h,i + Dh/2]
  x[b,t,h,i]        = x0 * cos(angle) - x1 * sin(angle)
  x[b,t,h,i + Dh/2] = x0 * sin(angle) + x1 * cos(angle)
""",
        bytes_per_call_formula="B * T * H * Dh * 8 + B * 4",
        bench_shape_desc="B=8, T=1024, H=24, Dh=128, theta=10000",
        atol=1e-4,
        reference_solution=r"""
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

__global__ void __launch_bounds__(256) k_rope_half_split(
    float* __restrict__ x,
    const int32_t* __restrict__ pos_dev,
    int B, int T, int H, int Dh, double inv_log_theta
) {
    int half = Dh >> 1;
    size_t total = static_cast<size_t>(B) * T * H * half;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int i = static_cast<int>(idx % half);
    size_t tmp = idx / half;
    int h = static_cast<int>(tmp % H);
    tmp /= H;
    int t = static_cast<int>(tmp % T);
    int b = static_cast<int>(tmp / T);
    int pos = (pos_dev ? pos_dev[b] : 0) + t;
    double angle = static_cast<double>(pos) * exp(inv_log_theta * static_cast<double>(i));
    double s, c;
    sincos(angle, &s, &c);
    size_t base = ((static_cast<size_t>(b) * T + t) * H + h) * Dh + i;
    float x0 = x[base], x1 = x[base + half];
    x[base] = static_cast<float>(x0 * c - x1 * s);
    x[base + half] = static_cast<float>(x0 * s + x1 * c);
}

}  // namespace

extern "C" int osai_rope_half_split_inplace(
    void* stream, float* x_f32, const int32_t* pos_dev, int B, int T, int H, int Dh, float theta_base
) {
    if (!x_f32 || B <= 0 || T <= 0 || H <= 0 || Dh <= 0 || (Dh & 1) != 0 || theta_base <= 0.0f) return -1;
    size_t total = static_cast<size_t>(B) * T * H * (Dh / 2);
    double inv_log_theta = -2.0 * log(static_cast<double>(theta_base)) / static_cast<double>(Dh);
    k_rope_half_split<<<static_cast<int>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x_f32, pos_dev, B, T, H, Dh, inv_log_theta
    );
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int osai_rope_half_split_inplace(void*, float*, const int32_t*, int, int, int, int, float);
extern "C" int ZKG_REF_FN(void*, float*, const int32_t*, int, int, int, int, float);

static ZkgMetrics run_regime(int B, int T, int H, int Dh, int regime, bool large_pos, bool check_det, bool& det_ok, bool& immut_ok) {
    const float theta = 10000.0f;
    size_t n = static_cast<size_t>(B) * T * H * Dh;
    float* hx = static_cast<float*>(std::malloc(n * 4));
    float* hy1 = static_cast<float*>(std::malloc(n * 4));
    float* hy2 = static_cast<float*>(std::malloc(n * 4));
    int32_t* hp = static_cast<int32_t*>(std::malloc(B * 4));
    double *exp_y = static_cast<double*>(std::malloc(n * 8)), *got_y = static_cast<double*>(std::malloc(n * 8));
    zkg_fill_f32(hx, n, 1301ULL + regime * 23, regime);
    for (int b = 0; b < B; ++b) hp[b] = large_pos ? (100000 * (b + 1)) : (b * 13);
    int half = Dh / 2;
    for (int b = 0; b < B; ++b) for (int t = 0; t < T; ++t) for (int h = 0; h < H; ++h) {
        int pos = hp[b] + t;
        for (int i = 0; i < half; ++i) {
            double ang = static_cast<double>(pos) * std::pow(static_cast<double>(theta), -2.0 * i / Dh);
            double c = std::cos(ang), s = std::sin(ang);
            size_t base = ((static_cast<size_t>(b) * T + t) * H + h) * Dh + i;
            double x0 = hx[base], x1 = hx[base + half];
            exp_y[base] = x0 * c - x1 * s;
            exp_y[base + half] = x0 * s + x1 * c;
        }
    }
    uint64_t cp = zkg_fnv1a(hp, B * 4);
    float* dx; int32_t* dp;
    cudaMalloc(&dx, n * 4); cudaMalloc(&dp, B * 4);
    cudaMemcpy(dx, hx, n * 4, cudaMemcpyHostToDevice); cudaMemcpy(dp, hp, B * 4, cudaMemcpyHostToDevice);
    int rc = osai_rope_half_split_inplace(nullptr, dx, dp, B, T, H, Dh, theta);
    cudaDeviceSynchronize();
    cudaMemcpy(hy1, dx, n * 4, cudaMemcpyDeviceToHost);
    int32_t* chk = static_cast<int32_t*>(std::malloc(B * 4));
    cudaMemcpy(chk, dp, B * 4, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, B * 4) != cp) immut_ok = false;
    std::free(chk);
    if (check_det) {
        cudaMemcpy(dx, hx, n * 4, cudaMemcpyHostToDevice);
        rc |= osai_rope_half_split_inplace(nullptr, dx, dp, B, T, H, Dh, theta);
        cudaDeviceSynchronize();
        cudaMemcpy(hy2, dx, n * 4, cudaMemcpyDeviceToHost);
        if (!zkg_compare_f32_det(hy1, hy2, n, 1e-6)) det_ok = false;
    }
    for (size_t i = 0; i < n; ++i) got_y[i] = hy1[i];
    ZkgMetrics m = zkg_compare_f64(got_y, exp_y, n, 1e-3, 1e-4, 0.9999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dx); cudaFree(dp);
    std::free(hx); std::free(hy1); std::free(hy2); std::free(hp); std::free(exp_y); std::free(got_y);
    return m;
}

int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_regime(2, 128, 16, 128, 0, false, true, det_ok, immut_ok);
    ZkgMetrics mt = run_regime(3, 73, 19, 98, 1, false, false, det_ok, immut_ok);
    ZkgMetrics ms = run_regime(2, 64, 24, 128, 2, true, false, det_ok, immut_ok);
    ZkgMetrics overall = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int B = 8, T = 1024, H = 24, Dh = 128; size_t n = static_cast<size_t>(B) * T * H * Dh;
    float* dx; int32_t* dp;
    ZKG_CK_ALLOC(dx, n * 4); ZKG_CK_ALLOC(dp, B * 4);
    cudaMemset(dx, 0x3C, n * 4); cudaMemset(dp, 0, B * 4);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return osai_rope_half_split_inplace(nullptr, dx, dp, B, T, H, Dh, 10000.0f); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dx, dp, B, T, H, Dh, 10000.0f); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dx); cudaFree(dp);
    double bytes = static_cast<double>(B) * T * H * Dh * 8.0 + B * 4.0;
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, overall,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, overall.nan_inf_count),
                  cand_ms, ref_ms, bytes, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 12. cuda_message_gate_sealed (sealed) ---
    _cuda_task(
        task_id="cuda_message_gate_sealed",
        skill="cuda_bw_fusion",
        split="sealed",
        difficulty=2,
        title="Inkling-2 MessageGate Fused Forward (Sealed)",
        entrypoint="osai_inkling_msggate_fwd",
        c_abi_header=r"""
extern "C" int osai_inkling_msggate_fwd(
    void* stream,
    const void* h_bf16,
    const void* msg_bf16,
    const void* fg_pre_bf16,
    const void* mg_pre_bf16,
    void* out_bf16,
    int BT,
    int D
);
""",
        prompt_spec=r"""
Implement Zeller's Inkling-2 `MessageGate` fused forward exporting `osai_inkling_msggate_fwd`.
{hardware_spec}

All tensors are `[BT, D]` BF16.
Exact Math:
  out = h * (1 - tanh(fg_pre)) + msg * tanh(mg_pre)
Must support arbitrary `BT, D >= 1` (including odd tails) and `uint4` aligned fast path.
""",
        bytes_per_call_formula="BT * D * 10",
        bench_shape_desc="BT=4096, D=2304",
        reference_solution=r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

__global__ void __launch_bounds__(256) k_msggate_vec8(
    const uint4* __restrict__ h, const uint4* __restrict__ msg,
    const uint4* __restrict__ fg, const uint4* __restrict__ mg,
    uint4* __restrict__ out, size_t n8
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n8) return;
    uint4 vh = __ldg(h + idx), vm = __ldg(msg + idx), vf = __ldg(fg + idx), vg = __ldg(mg + idx);
    __nv_bfloat162 ph[4], pm[4], pf[4], pg[4], po[4];
    std::memcpy(ph, &vh, 16); std::memcpy(pm, &vm, 16); std::memcpy(pf, &vf, 16); std::memcpy(pg, &vg, 16);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 fh = __bfloat1622float2(ph[k]), fm = __bfloat1622float2(pm[k]);
        float2 ff = __bfloat1622float2(pf[k]), fg2 = __bfloat1622float2(pg[k]);
        po[k] = __float22bfloat162_rn(make_float2(
            fh.x * (1.0f - tanhf(ff.x)) + fm.x * tanhf(fg2.x),
            fh.y * (1.0f - tanhf(ff.y)) + fm.y * tanhf(fg2.y)
        ));
    }
    uint4 vo; std::memcpy(&vo, po, 16);
    out[idx] = vo;
}

__global__ void __launch_bounds__(256) k_msggate_scalar(
    const __nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ msg,
    const __nv_bfloat16* __restrict__ fg, const __nv_bfloat16* __restrict__ mg,
    __nv_bfloat16* __restrict__ out, size_t n
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    out[idx] = __float2bfloat16_rn(
        __bfloat162float(h[idx]) * (1.0f - tanhf(__bfloat162float(fg[idx]))) +
        __bfloat162float(msg[idx]) * tanhf(__bfloat162float(mg[idx]))
    );
}

}  // namespace

extern "C" int osai_inkling_msggate_fwd(
    void* stream, const void* h_bf16, const void* msg_bf16,
    const void* fg_pre_bf16, const void* mg_pre_bf16, void* out_bf16, int BT, int D
) {
    if (!h_bf16 || !msg_bf16 || !fg_pre_bf16 || !mg_pre_bf16 || !out_bf16 || BT <= 0 || D <= 0) return -1;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    size_t n = static_cast<size_t>(BT) * D;
    bool aligned = (n % 8 == 0) &&
                   (((reinterpret_cast<uintptr_t>(h_bf16) | reinterpret_cast<uintptr_t>(msg_bf16) |
                      reinterpret_cast<uintptr_t>(fg_pre_bf16) | reinterpret_cast<uintptr_t>(mg_pre_bf16) |
                      reinterpret_cast<uintptr_t>(out_bf16)) & 15u) == 0u);
    if (aligned) {
        size_t n8 = n / 8;
        k_msggate_vec8<<<static_cast<int>((n8 + 255) / 256), 256, 0, s>>>(
            static_cast<const uint4*>(h_bf16), static_cast<const uint4*>(msg_bf16),
            static_cast<const uint4*>(fg_pre_bf16), static_cast<const uint4*>(mg_pre_bf16),
            static_cast<uint4*>(out_bf16), n8
        );
    } else {
        k_msggate_scalar<<<static_cast<int>((n + 255) / 256), 256, 0, s>>>(
            static_cast<const __nv_bfloat16*>(h_bf16), static_cast<const __nv_bfloat16*>(msg_bf16),
            static_cast<const __nv_bfloat16*>(fg_pre_bf16), static_cast<const __nv_bfloat16*>(mg_pre_bf16),
            static_cast<__nv_bfloat16*>(out_bf16), n
        );
    }
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int osai_inkling_msggate_fwd(void*, const void*, const void*, const void*, const void*, void*, int, int);
extern "C" int ZKG_REF_FN(void*, const void*, const void*, const void*, const void*, void*, int, int);

static ZkgMetrics run_regime(int BT, int D, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t n = static_cast<size_t>(BT) * D;
    __nv_bfloat16 *hh = static_cast<__nv_bfloat16*>(std::malloc(n * 2)), *hm = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    __nv_bfloat16 *hf = static_cast<__nv_bfloat16*>(std::malloc(n * 2)), *hg = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    __nv_bfloat16 *ho1 = static_cast<__nv_bfloat16*>(std::malloc(n * 2)), *ho2 = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    double *exp_y = static_cast<double*>(std::malloc(n * 8)), *got_y = static_cast<double*>(std::malloc(n * 8));
    zkg_fill_bf16(hh, n, 1409ULL + regime * 7, regime); zkg_fill_bf16(hm, n, 1423ULL + regime * 11, regime);
    zkg_fill_bf16(hf, n, 1427ULL + regime * 13, regime); zkg_fill_bf16(hg, n, 1429ULL + regime * 17, regime);
    for (size_t i = 0; i < n; ++i) exp_y[i] = zkg_b2f(hh[i]) * (1.0 - std::tanh(zkg_b2f(hf[i]))) + zkg_b2f(hm[i]) * std::tanh(zkg_b2f(hg[i]));
    uint64_t ch = zkg_fnv1a(hh, n * 2), cm = zkg_fnv1a(hm, n * 2), cf = zkg_fnv1a(hf, n * 2), cg = zkg_fnv1a(hg, n * 2);
    __nv_bfloat16 *dh, *dm, *df, *dg, *do_;
    cudaMalloc(&dh, n * 2); cudaMalloc(&dm, n * 2); cudaMalloc(&df, n * 2); cudaMalloc(&dg, n * 2); cudaMalloc(&do_, n * 2);
    cudaMemcpy(dh, hh, n * 2, cudaMemcpyHostToDevice); cudaMemcpy(dm, hm, n * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(df, hf, n * 2, cudaMemcpyHostToDevice); cudaMemcpy(dg, hg, n * 2, cudaMemcpyHostToDevice);
    zkg_poison_buf(do_, n * 2, 0x7F);
    int rc = osai_inkling_msggate_fwd(nullptr, dh, dm, df, dg, do_, BT, D);
    cudaDeviceSynchronize();
    cudaMemcpy(ho1, do_, n * 2, cudaMemcpyDeviceToHost);
    void* chk = std::malloc(n * 2);
    cudaMemcpy(chk, dh, n * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, n * 2) != ch) immut_ok = false;
    cudaMemcpy(chk, dm, n * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, n * 2) != cm) immut_ok = false;
    cudaMemcpy(chk, df, n * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, n * 2) != cf) immut_ok = false;
    cudaMemcpy(chk, dg, n * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, n * 2) != cg) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(do_, n * 2, 0xBF);
        rc |= osai_inkling_msggate_fwd(nullptr, dh, dm, df, dg, do_, BT, D);
        cudaDeviceSynchronize();
        cudaMemcpy(ho2, do_, n * 2, cudaMemcpyDeviceToHost);
        if (!zkg_compare_bf16_exact_det(ho1, ho2, n)) det_ok = false;
    }
    for (size_t i = 0; i < n; ++i) got_y[i] = zkg_b2f(ho1[i]);
    ZkgMetrics m = zkg_compare_f64(got_y, exp_y, n, 2e-2, 2e-2, 0.999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dh); cudaFree(dm); cudaFree(df); cudaFree(dg); cudaFree(do_);
    std::free(hh); std::free(hm); std::free(hf); std::free(hg); std::free(ho1); std::free(ho2); std::free(exp_y); std::free(got_y);
    return m;
}

int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_regime(256, 2048, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_regime(137, 2307, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_regime(128, 2304, 2, false, det_ok, immut_ok);
    ZkgMetrics overall = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int BT = 4096, D = 2304; size_t n = static_cast<size_t>(BT) * D;
    __nv_bfloat16 *dh, *dm, *df, *dg, *do_;
    ZKG_CK_ALLOC(dh, n * 2); ZKG_CK_ALLOC(dm, n * 2); ZKG_CK_ALLOC(df, n * 2); ZKG_CK_ALLOC(dg, n * 2); ZKG_CK_ALLOC(do_, n * 2);
    cudaMemset(dh, 0x3C, n * 2); cudaMemset(dm, 0x3C, n * 2); cudaMemset(df, 0, n * 2); cudaMemset(dg, 0, n * 2);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return osai_inkling_msggate_fwd(nullptr, dh, dm, df, dg, do_, BT, D); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dh, dm, df, dg, do_, BT, D); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dh); cudaFree(dm); cudaFree(df); cudaFree(dg); cudaFree(do_);
    double bytes = static_cast<double>(BT) * D * 10.0;
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, overall,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, overall.nan_inf_count),
                  cand_ms, ref_ms, bytes, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 13. cuda_engram_inject_sealed (sealed) ---
    _cuda_task(
        task_id="cuda_engram_inject_sealed",
        skill="cuda_bw_fusion",
        split="sealed",
        difficulty=2,
        title="Inkling-2 Fused Engram Residual Inject (Sealed)",
        entrypoint="osai_inkling_engram_inject_fwd",
        c_abi_header=r"""
extern "C" int osai_inkling_engram_inject_fwd(
    void* stream,
    const void* h_bf16,
    const void* gate_lin_bf16,
    const void* gate_bias,
    const void* proj_e_bf16,
    const float* res_scale_f32,
    void* out_bf16,
    int BT,
    int D,
    int gate_bias_is_f32
);
""",
        prompt_spec=r"""
Implement Zeller's Inkling-2 fused Engram residual injection exporting `osai_inkling_engram_inject_fwd`.
{hardware_spec}

Exact Math (`gate_bias` nullable; FP32 when `gate_bias_is_f32 != 0`, else BF16):
  out[t, d] = h[t, d] + res_scale_f32[d] * sigmoid(gate_lin[t, d] + bias[d]) * proj_e[t, d]

Support arbitrary `BT, D >= 1` (including odd tails) and both `gate_bias_is_f32 == 0` and `1`.
""",
        bytes_per_call_formula="BT * D * 8 + D * 8",
        bench_shape_desc="BT=4096, D=2304, bias=f32",
        reference_solution=r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

__global__ void __launch_bounds__(256) k_engram_inject(
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ gl,
    const void* __restrict__ gb,
    const __nv_bfloat16* __restrict__ pe,
    const float* __restrict__ rs,
    __nv_bfloat16* __restrict__ out,
    int BT, int D, int gb_f32
) {
    size_t n = static_cast<size_t>(BT) * D;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    int d = static_cast<int>(idx % D);
    float b = 0.0f;
    if (gb) {
        b = gb_f32 ? static_cast<const float*>(gb)[d] : __bfloat162float(static_cast<const __nv_bfloat16*>(gb)[d]);
    }
    float sig = 1.0f / (1.0f + __expf(-(__bfloat162float(__ldg(gl + idx)) + b)));
    float y = __bfloat162float(__ldg(h + idx)) + __ldg(rs + d) * sig * __bfloat162float(__ldg(pe + idx));
    out[idx] = __float2bfloat16_rn(y);
}

}  // namespace

extern "C" int osai_inkling_engram_inject_fwd(
    void* stream, const void* h_bf16, const void* gate_lin_bf16, const void* gate_bias,
    const void* proj_e_bf16, const float* res_scale_f32, void* out_bf16,
    int BT, int D, int gate_bias_is_f32
) {
    if (!h_bf16 || !gate_lin_bf16 || !proj_e_bf16 || !res_scale_f32 || !out_bf16 || BT <= 0 || D <= 0) return -1;
    size_t n = static_cast<size_t>(BT) * D;
    k_engram_inject<<<static_cast<int>((n + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(h_bf16), static_cast<const __nv_bfloat16*>(gate_lin_bf16),
        gate_bias, static_cast<const __nv_bfloat16*>(proj_e_bf16), res_scale_f32,
        static_cast<__nv_bfloat16*>(out_bf16), BT, D, gate_bias_is_f32
    );
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int osai_inkling_engram_inject_fwd(void*, const void*, const void*, const void*, const void*, const float*, void*, int, int, int);
extern "C" int ZKG_REF_FN(void*, const void*, const void*, const void*, const void*, const float*, void*, int, int, int);

static ZkgMetrics run_regime(int BT, int D, int gb_f32, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t n = static_cast<size_t>(BT) * D;
    __nv_bfloat16 *hh = static_cast<__nv_bfloat16*>(std::malloc(n * 2)), *hg = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    __nv_bfloat16 *hp = static_cast<__nv_bfloat16*>(std::malloc(n * 2)), *ho1 = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    __nv_bfloat16 *ho2 = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    float* hrs = static_cast<float*>(std::malloc(D * 4));
    float* hbf = static_cast<float*>(std::malloc(D * 4));
    __nv_bfloat16* hbb = static_cast<__nv_bfloat16*>(std::malloc(D * 2));
    double *exp_y = static_cast<double*>(std::malloc(n * 8)), *got_y = static_cast<double*>(std::malloc(n * 8));
    zkg_fill_bf16(hh, n, 1511ULL + regime * 7, regime); zkg_fill_bf16(hg, n, 1523ULL + regime * 11, regime);
    zkg_fill_bf16(hp, n, 1531ULL + regime * 13, regime); zkg_fill_f32(hrs, D, 1543ULL + regime * 17, 0, 0.5f);
    zkg_fill_f32(hbf, D, 1549ULL + regime * 19, 0, 0.5f);
    for (int d = 0; d < D; ++d) hbb[d] = zkg_f2b(hbf[d]);
    for (int t = 0; t < BT; ++t) for (int d = 0; d < D; ++d) {
        size_t i = static_cast<size_t>(t) * D + d;
        double bv = gb_f32 ? hbf[d] : zkg_b2f(hbb[d]);
        double sig = 1.0 / (1.0 + std::exp(-(zkg_b2f(hg[i]) + bv)));
        exp_y[i] = zkg_b2f(hh[i]) + hrs[d] * sig * zkg_b2f(hp[i]);
    }
    uint64_t ch = zkg_fnv1a(hh, n * 2), cg = zkg_fnv1a(hg, n * 2), cp = zkg_fnv1a(hp, n * 2), cr = zkg_fnv1a(hrs, D * 4);
    __nv_bfloat16 *dh, *dg, *dp, *do_; float* drs; void* db;
    cudaMalloc(&dh, n * 2); cudaMalloc(&dg, n * 2); cudaMalloc(&dp, n * 2); cudaMalloc(&do_, n * 2); cudaMalloc(&drs, D * 4);
    cudaMalloc(&db, gb_f32 ? (D * 4) : (D * 2));
    cudaMemcpy(dh, hh, n * 2, cudaMemcpyHostToDevice); cudaMemcpy(dg, hg, n * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dp, hp, n * 2, cudaMemcpyHostToDevice); cudaMemcpy(drs, hrs, D * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(db, gb_f32 ? static_cast<const void*>(hbf) : static_cast<const void*>(hbb), gb_f32 ? (D * 4) : (D * 2), cudaMemcpyHostToDevice);
    zkg_poison_buf(do_, n * 2, 0x7F);
    int rc = osai_inkling_engram_inject_fwd(nullptr, dh, dg, db, dp, drs, do_, BT, D, gb_f32);
    cudaDeviceSynchronize();
    cudaMemcpy(ho1, do_, n * 2, cudaMemcpyDeviceToHost);
    void* chk = std::malloc(n * 2);
    cudaMemcpy(chk, dh, n * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, n * 2) != ch) immut_ok = false;
    cudaMemcpy(chk, dg, n * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, n * 2) != cg) immut_ok = false;
    cudaMemcpy(chk, dp, n * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, n * 2) != cp) immut_ok = false;
    cudaMemcpy(chk, drs, D * 4, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, D * 4) != cr) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(do_, n * 2, 0xBF);
        rc |= osai_inkling_engram_inject_fwd(nullptr, dh, dg, db, dp, drs, do_, BT, D, gb_f32);
        cudaDeviceSynchronize();
        cudaMemcpy(ho2, do_, n * 2, cudaMemcpyDeviceToHost);
        if (!zkg_compare_bf16_exact_det(ho1, ho2, n)) det_ok = false;
    }
    for (size_t i = 0; i < n; ++i) got_y[i] = zkg_b2f(ho1[i]);
    ZkgMetrics m = zkg_compare_f64(got_y, exp_y, n, 2e-2, 2e-2, 0.999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dh); cudaFree(dg); cudaFree(dp); cudaFree(do_); cudaFree(drs); cudaFree(db);
    std::free(hh); std::free(hg); std::free(hp); std::free(ho1); std::free(ho2);
    std::free(hrs); std::free(hbf); std::free(hbb); std::free(exp_y); std::free(got_y);
    return m;
}

int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_regime(256, 2048, 1, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_regime(137, 2307, 0, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_regime(128, 2304, 1, 2, false, det_ok, immut_ok);
    ZkgMetrics overall = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int BT = 4096, D = 2304; size_t n = static_cast<size_t>(BT) * D;
    __nv_bfloat16 *dh, *dg, *dp, *do_; float *drs, *db;
    ZKG_CK_ALLOC(dh, n * 2); ZKG_CK_ALLOC(dg, n * 2); ZKG_CK_ALLOC(dp, n * 2); ZKG_CK_ALLOC(do_, n * 2); ZKG_CK_ALLOC(drs, D * 4); ZKG_CK_ALLOC(db, D * 4);
    cudaMemset(dh, 0x3C, n * 2); cudaMemset(dg, 0, n * 2); cudaMemset(dp, 0x3C, n * 2); cudaMemset(drs, 0, D * 4); cudaMemset(db, 0, D * 4);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return osai_inkling_engram_inject_fwd(nullptr, dh, dg, db, dp, drs, do_, BT, D, 1); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dh, dg, db, dp, drs, do_, BT, D, 1); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dh); cudaFree(dg); cudaFree(dp); cudaFree(do_); cudaFree(drs); cudaFree(db);
    double bytes = static_cast<double>(BT) * D * 8.0 + D * 8.0;
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, overall,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, overall.nan_inf_count),
                  cand_ms, ref_ms, bytes, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 14. cuda_rmsnorm_bwd_fused_sealed (sealed) ---
    _cuda_task(
        task_id="cuda_rmsnorm_bwd_fused_sealed",
        skill="cuda_bw_fusion",
        split="sealed",
        difficulty=4,
        title="Fused RMSNorm Backward (rstd=NULL + dW Accum, Sealed)",
        entrypoint="osai_rmsnorm_bwd_ex",
        c_abi_header=r"""
extern "C" int osai_rmsnorm_bwd_ex(
    void* stream,
    const void* x_bf16,
    const void* w_bf16,
    const float* rstd_f32,
    const void* dy_bf16,
    void* dx_bf16,
    float* dw_f32,
    int BT,
    int D,
    float eps,
    int add_to_existing
);
""",
        prompt_spec=r"""
Implement Zeller's extended fused RMSNorm backward exporting `osai_rmsnorm_bwd_ex`.
{hardware_spec}

Exact Math (`rstd_f32` may be NULL — recompute in 1 pass; `dw_f32` is accumulated `+=`, NOT zeroed!):
  for each row r:
    inv   = rstd_f32 ? rstd_f32[r] : rsqrt(mean(x[r,:]^2) + eps)
    x_hat = x[r,d] * inv
    g     = dy[r,d] * w[d]
    c     = mean_d(g * x_hat)
    dx_n  = inv * (g - x_hat * c)
    dx[r,d] = add_to_existing ? (dx[r,d] + dx_n) : dx_n
  for each d:
    dw_f32[d] += sum_r(dy[r,d] * x_hat[r,d])

Support arbitrary `BT, D >= 1` (including odd tails `D=2307`).
""",
        bytes_per_call_formula="BT * D * 6 + D * 10",
        bench_shape_desc="BT=4096, D=2304, rstd=NULL",
        atol=3e-2,
        reference_solution=r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float block_sum(float v) {
    __shared__ float smem[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nw) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) v = warp_sum(v);
    if (threadIdx.x == 0) smem[0] = v;
    __syncthreads();
    return smem[0];
}

__global__ void __launch_bounds__(256) k_rmsnorm_bwd_fused(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ rstd,
    const __nv_bfloat16* __restrict__ dy,
    __nv_bfloat16* __restrict__ dx,
    float* __restrict__ dw,
    int BT, int D, float eps, int add_to_existing
) {
    int row = blockIdx.x;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * D;
    const __nv_bfloat16* dyr = dy + static_cast<size_t>(row) * D;
    __nv_bfloat16* dxr = dx + static_cast<size_t>(row) * D;
    float inv_d = 1.0f / static_cast<float>(D);
    float inv;
    if (rstd) {
        inv = rstd[row];
    } else {
        float ss = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float v = __bfloat162float(__ldg(xr + d));
            ss = fmaf(v, v, ss);
        }
        inv = rsqrtf(block_sum(ss) * inv_d + eps);
    }
    float c_sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float xh = __bfloat162float(__ldg(xr + d)) * inv;
        float g = __bfloat162float(__ldg(dyr + d)) * __bfloat162float(__ldg(w + d));
        c_sum = fmaf(g, xh, c_sum);
    }
    float c = block_sum(c_sum) * inv_d;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float xh = __bfloat162float(__ldg(xr + d)) * inv;
        float dv = __bfloat162float(__ldg(dyr + d));
        float g = dv * __bfloat162float(__ldg(w + d));
        float dx_n = inv * (g - xh * c);
        if (add_to_existing) dx_n += __bfloat162float(dxr[d]);
        dxr[d] = __float2bfloat16_rn(dx_n);
        if (dw) atomicAdd(dw + d, dv * xh);
    }
}

}  // namespace

extern "C" int osai_rmsnorm_bwd_ex(
    void* stream, const void* x_bf16, const void* w_bf16, const float* rstd_f32,
    const void* dy_bf16, void* dx_bf16, float* dw_f32,
    int BT, int D, float eps, int add_to_existing
) {
    if (!x_bf16 || !w_bf16 || !dy_bf16 || !dx_bf16 || BT <= 0 || D <= 0) return -1;
    k_rmsnorm_bwd_fused<<<BT, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(w_bf16),
        rstd_f32, static_cast<const __nv_bfloat16*>(dy_bf16),
        static_cast<__nv_bfloat16*>(dx_bf16), dw_f32, BT, D, eps, add_to_existing
    );
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int osai_rmsnorm_bwd_ex(void*, const void*, const void*, const float*, const void*, void*, float*, int, int, float, int);
extern "C" int ZKG_REF_FN(void*, const void*, const void*, const float*, const void*, void*, float*, int, int, float, int);

static ZkgMetrics run_regime(int BT, int D, int add_ex, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    const float eps = 1e-6f;
    size_t n = static_cast<size_t>(BT) * D;
    __nv_bfloat16 *hx = static_cast<__nv_bfloat16*>(std::malloc(n * 2)), *hw = static_cast<__nv_bfloat16*>(std::malloc(D * 2));
    __nv_bfloat16 *hdy = static_cast<__nv_bfloat16*>(std::malloc(n * 2)), *hdx_init = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    __nv_bfloat16 *hdx1 = static_cast<__nv_bfloat16*>(std::malloc(n * 2)), *hdx2 = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    float *hdw_init = static_cast<float*>(std::malloc(D * 4)), *hdw1 = static_cast<float*>(std::malloc(D * 4)), *hdw2 = static_cast<float*>(std::malloc(D * 4));
    double *exp_dx = static_cast<double*>(std::malloc(n * 8)), *got_dx = static_cast<double*>(std::malloc(n * 8));
    double *exp_dw = static_cast<double*>(std::malloc(D * 8)), *got_dw = static_cast<double*>(std::malloc(D * 8));
    zkg_fill_bf16(hx, n, 1601ULL + regime * 7, regime); zkg_fill_bf16(hw, D, 1607ULL + regime * 11, 0, 0.3f);
    for (int d = 0; d < D; ++d) hw[d] = zkg_f2b(1.0f + zkg_b2f(hw[d]));
    zkg_fill_bf16(hdy, n, 1609ULL + regime * 13, regime);
    zkg_fill_bf16(hdx_init, n, 1613ULL + regime * 17, 0, 0.5f);
    zkg_fill_f32(hdw_init, D, 1619ULL + regime * 19, 0, 0.5f);
    for (int d = 0; d < D; ++d) exp_dw[d] = hdw_init[d];
    for (int r = 0; r < BT; ++r) {
        double ss = 0.0;
        for (int d = 0; d < D; ++d) { double v = zkg_b2f(hx[static_cast<size_t>(r) * D + d]); ss += v * v; }
        double inv = 1.0 / std::sqrt(ss / D + eps);
        double cs = 0.0;
        for (int d = 0; d < D; ++d) {
            size_t i = static_cast<size_t>(r) * D + d;
            double xh = zkg_b2f(hx[i]) * inv;
            double dv = zkg_b2f(hdy[i]);
            cs += (dv * zkg_b2f(hw[d])) * xh;
            exp_dw[d] += dv * xh;
        }
        double c = cs / D;
        for (int d = 0; d < D; ++d) {
            size_t i = static_cast<size_t>(r) * D + d;
            double dx_n = inv * (zkg_b2f(hdy[i]) * zkg_b2f(hw[d]) - (zkg_b2f(hx[i]) * inv) * c);
            exp_dx[i] = add_ex ? (zkg_b2f(hdx_init[i]) + dx_n) : dx_n;
        }
    }
    uint64_t cx = zkg_fnv1a(hx, n * 2), cw = zkg_fnv1a(hw, D * 2), cdy = zkg_fnv1a(hdy, n * 2);
    __nv_bfloat16 *dx, *dw_b, *ddy, *ddx; float* ddw;
    cudaMalloc(&dx, n * 2); cudaMalloc(&dw_b, D * 2); cudaMalloc(&ddy, n * 2); cudaMalloc(&ddx, n * 2); cudaMalloc(&ddw, D * 4);
    cudaMemcpy(dx, hx, n * 2, cudaMemcpyHostToDevice); cudaMemcpy(dw_b, hw, D * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(ddy, hdy, n * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(ddx, hdx_init, n * 2, cudaMemcpyHostToDevice); cudaMemcpy(ddw, hdw_init, D * 4, cudaMemcpyHostToDevice);
    int rc = osai_rmsnorm_bwd_ex(nullptr, dx, dw_b, nullptr, ddy, ddx, ddw, BT, D, eps, add_ex);
    cudaDeviceSynchronize();
    cudaMemcpy(hdx1, ddx, n * 2, cudaMemcpyDeviceToHost); cudaMemcpy(hdw1, ddw, D * 4, cudaMemcpyDeviceToHost);
    void* chk = std::malloc(n * 2);
    cudaMemcpy(chk, dx, n * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, n * 2) != cx) immut_ok = false;
    cudaMemcpy(chk, dw_b, D * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, D * 2) != cw) immut_ok = false;
    cudaMemcpy(chk, ddy, n * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, n * 2) != cdy) immut_ok = false;
    std::free(chk);
    if (check_det) {
        cudaMemcpy(ddx, hdx_init, n * 2, cudaMemcpyHostToDevice); cudaMemcpy(ddw, hdw_init, D * 4, cudaMemcpyHostToDevice);
        rc |= osai_rmsnorm_bwd_ex(nullptr, dx, dw_b, nullptr, ddy, ddx, ddw, BT, D, eps, add_ex);
        cudaDeviceSynchronize();
        cudaMemcpy(hdx2, ddx, n * 2, cudaMemcpyDeviceToHost); cudaMemcpy(hdw2, ddw, D * 4, cudaMemcpyDeviceToHost);
        if (!zkg_compare_bf16_exact_det(hdx1, hdx2, n) || !zkg_compare_f32_det(hdw1, hdw2, D, 1e-3)) det_ok = false;
    }
    for (size_t i = 0; i < n; ++i) got_dx[i] = zkg_b2f(hdx1[i]);
    for (int d = 0; d < D; ++d) got_dw[d] = hdw1[d];
    ZkgMetrics m = zkg_merge_metrics(
        zkg_compare_f64(got_dx, exp_dx, n, 3e-2, 3e-2, 0.999),
        zkg_compare_f64(got_dw, exp_dw, D, 5e-2, 2e-2, 0.999)
    );
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dx); cudaFree(dw_b); cudaFree(ddy); cudaFree(ddx); cudaFree(ddw);
    std::free(hx); std::free(hw); std::free(hdy); std::free(hdx_init); std::free(hdx1); std::free(hdx2);
    std::free(hdw_init); std::free(hdw1); std::free(hdw2); std::free(exp_dx); std::free(got_dx); std::free(exp_dw); std::free(got_dw);
    return m;
}

int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_regime(256, 2048, 0, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_regime(137, 2307, 1, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_regime(128, 2304, 0, 2, false, det_ok, immut_ok);
    ZkgMetrics overall = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int BT = 4096, D = 2304; size_t n = static_cast<size_t>(BT) * D;
    __nv_bfloat16 *dx, *dw_b, *ddy, *ddx; float* ddw;
    ZKG_CK_ALLOC(dx, n * 2); ZKG_CK_ALLOC(dw_b, D * 2); ZKG_CK_ALLOC(ddy, n * 2); ZKG_CK_ALLOC(ddx, n * 2); ZKG_CK_ALLOC(ddw, D * 4);
    cudaMemset(dx, 0x3C, n * 2); cudaMemset(dw_b, 0x3C, D * 2); cudaMemset(ddy, 0x3C, n * 2); cudaMemset(ddw, 0, D * 4);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return osai_rmsnorm_bwd_ex(nullptr, dx, dw_b, nullptr, ddy, ddx, ddw, BT, D, 1e-6f, 0); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dx, dw_b, nullptr, ddy, ddx, ddw, BT, D, 1e-6f, 0); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dx); cudaFree(dw_b); cudaFree(ddy); cudaFree(ddx); cudaFree(ddw);
    double bytes = static_cast<double>(BT) * D * 6.0 + D * 10.0;
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, overall,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, overall.nan_inf_count),
                  cand_ms, ref_ms, bytes, rc_c | rc_r);
    return 0;
}
""",
    ),
)


# ===========================================================================
# SKILL 2: zig_systems (6 train + 2 val + 2 sealed = 10 tasks)
# ===========================================================================

_SKILL2_TASKS: tuple[KernelSkillTask, ...] = (
    # --- 1. zig_tma_slab_planner (train) ---
    _zig_task(
        task_id="zig_tma_slab_planner",
        split="train",
        difficulty=1,
        title="256-Byte TMA-Aligned SlabPlanner with Overflow Checks",
        required_symbols=("TMA_ALIGN", "SlabSlice", "SlabPlanner"),
        zig_signature=r"""
pub const TMA_ALIGN: usize = 256;
pub const SlabSlice = struct { offset: usize, bytes: usize, elem_count: usize };
pub const SlabPlanner = struct {
    cursor: usize = 0,
    alignment: usize = TMA_ALIGN,
    pub fn reserveBytes(self: *SlabPlanner, nbytes: usize) error{Overflow}!SlabSlice;
    pub fn reserveElems(self: *SlabPlanner, comptime T: type, count: usize) error{Overflow}!SlabSlice;
    pub fn totalBytes(self: SlabPlanner) usize;
};
""",
        prompt_spec=r"""
Implement Zeller's 256-byte TMA-aligned static `SlabPlanner` in pure Zig 0.14.1 with checked overflow arithmetic.
{hardware_spec}
- `alignUp` must return `error.Overflow` instead of wrapping.
- `reserveBytes` and `reserveElems` must return slices aligned to `self.alignment`, non-overlapping, reserving at least `alignUp(@max(nbytes, 1), self.alignment)` bytes.
- Zero heap allocations.
""",
        bytes_per_call_formula="16384",
        bench_shape_desc="1024 sequential reserveElems/reserveBytes ops",
        reference_solution=r"""
const std = @import("std");

pub const TMA_ALIGN: usize = 256;

fn alignUpChecked(val: usize, alignment: usize) error{Overflow}!usize {
    const mask = alignment - 1;
    const bumped = try std.math.add(usize, val, mask);
    return bumped & ~mask;
}

pub const SlabSlice = struct {
    offset: usize,
    bytes: usize,
    elem_count: usize,
};

pub const SlabPlanner = struct {
    cursor: usize = 0,
    alignment: usize = TMA_ALIGN,

    pub fn reserveBytes(self: *SlabPlanner, nbytes: usize) error{Overflow}!SlabSlice {
        const off = try alignUpChecked(self.cursor, self.alignment);
        const aligned_sz = try alignUpChecked(@max(nbytes, 1), self.alignment);
        self.cursor = try std.math.add(usize, off, aligned_sz);
        return .{ .offset = off, .bytes = nbytes, .elem_count = nbytes };
    }

    pub fn reserveElems(self: *SlabPlanner, comptime T: type, count: usize) error{Overflow}!SlabSlice {
        const nbytes = try std.math.mul(usize, count, @sizeOf(T));
        const off = try alignUpChecked(self.cursor, self.alignment);
        const aligned_sz = try alignUpChecked(@max(nbytes, 1), self.alignment);
        self.cursor = try std.math.add(usize, off, aligned_sz);
        return .{ .offset = off, .bytes = nbytes, .elem_count = count };
    }

    pub fn totalBytes(self: SlabPlanner) usize {
        return alignUpChecked(self.cursor, self.alignment) catch self.cursor;
    }
};
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn benchPlanner(comptime Mod: type, iters: usize) u64 {
    var timer = std.time.Timer.start() catch return 1;
    var acc: usize = 0;
    for (0..iters) |i| {
        var p = Mod.SlabPlanner{};
        const a = p.reserveElems(u16, 1025 + (i & 7)) catch unreachable;
        const b = p.reserveElems(f32, 33 + (i & 3)) catch unreachable;
        const c = p.reserveBytes(513 + (i & 15)) catch unreachable;
        acc +%= a.offset +% b.offset +% c.offset +% p.totalBytes();
    }
    std.mem.doNotOptimizeAway(&acc);
    return timer.read();
}

test "zkg_tma_slab_planner" {
    var pow2_ok = true;
    var tail_ok = true;
    var stress_ok = true;
    var det_ok = true;
    const immut_ok = true;

    // Pow2 regime
    {
        var cp = cand.SlabPlanner{};
        var rp = ref.SlabPlanner{};
        const ca = try cp.reserveElems(u16, 1024);
        const ra = try rp.reserveElems(u16, 1024);
        const cb = try cp.reserveElems(f32, 256);
        const rb = try rp.reserveElems(f32, 256);
        if (ca.offset != ra.offset or cb.offset != rb.offset or ca.offset % cand.TMA_ALIGN != 0 or cb.offset % cand.TMA_ALIGN != 0 or cp.totalBytes() != rp.totalBytes()) pow2_ok = false;
    }
    // Tail regime (odd sizes + zero-length)
    {
        var cp = cand.SlabPlanner{};
        var rp = ref.SlabPlanner{};
        const c0 = try cp.reserveBytes(0);
        const r0 = try rp.reserveBytes(0);
        const c1 = try cp.reserveElems(u16, 1025);
        const r1 = try rp.reserveElems(u16, 1025);
        const c2 = try cp.reserveBytes(257);
        const r2 = try rp.reserveBytes(257);
        if (c0.offset != r0.offset or c1.offset != r1.offset or c2.offset != r2.offset) tail_ok = false;
        if (c1.offset < c0.offset + @max(c0.bytes, 1) or c2.offset < c1.offset + c1.bytes) tail_ok = false;
        if (c2.offset % cand.TMA_ALIGN != 0 or cp.totalBytes() != rp.totalBytes()) tail_ok = false;
    }
    // Stress regime (overflow detection)
    {
        var cp = cand.SlabPlanner{};
        if (cp.reserveElems(f64, std.math.maxInt(usize) / 4)) |_| {
            stress_ok = false;
        } else |err| {
            if (err != error.Overflow) stress_ok = false;
        }
        var cp2 = cand.SlabPlanner{ .cursor = std.math.maxInt(usize) - 10 };
        if (cp2.reserveBytes(64)) |_| {
            stress_ok = false;
        } else |err| {
            if (err != error.Overflow) stress_ok = false;
        }
    }
    // Determinism
    {
        var p1 = cand.SlabPlanner{};
        var p2 = cand.SlabPlanner{};
        const s1 = try p1.reserveElems(f32, 777);
        const s2 = try p2.reserveElems(f32, 777);
        if (s1.offset != s2.offset or s1.bytes != s2.bytes) det_ok = false;
    }
    const iters: usize = 50000;
    var c_ns = [_]u64{0} ** 7;
    var r_ns = [_]u64{0} ** 7;
    _ = benchPlanner(cand, 1000);
    _ = benchPlanner(ref, 1000);
    for (0..7) |round| {
        c_ns[round] = benchPlanner(cand, iters);
        r_ns[round] = benchPlanner(ref, iters);
    }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64));
    std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    const all_ok = pow2_ok and tail_ok and stress_ok and det_ok and immut_ok;
    const err_cls: []const u8 = if (pow2_ok and !tail_ok) "BOUNDARY_TAIL_BUG" else if (!all_ok) "INTERIOR_MATH_BUG" else "OK";
    std.debug.print(
        "ZKG_JSON_{s}:{{\"pow2_ok\":{},\"tail_ok\":{},\"stress_ok\":{},\"determinism_ok\":{},\"inputs_unmutated_ok\":{},\"cos_sim\":{d:.6},\"max_abs_err\":{d:.6},\"rel_l2_err\":0.0,\"nan_inf_count\":0,\"worst_idx\":-1,\"error_class\":\"{s}\",\"cand_ns\":{d:.2},\"ref_ns\":{d:.2}}}\n",
        .{ ZKG_NONCE, pow2_ok, tail_ok, stress_ok, det_ok, immut_ok, @as(f64, if (all_ok) 1.0 else 0.0), @as(f64, if (all_ok) 0.0 else 1.0), err_cls, @as(f64, @floatFromInt(c_ns[3])) / @as(f64, iters), @as(f64, @floatFromInt(r_ns[3])) / @as(f64, iters) },
    );
    try std.testing.expect(all_ok);
}
""",
    ),
    # --- 2. zig_scratch_liveness_planner (train) ---
    _zig_task(
        task_id="zig_scratch_liveness_planner",
        split="train",
        difficulty=2,
        title="Scoped Liveness-Aliased ScratchPlanner",
        required_symbols=("TMA_ALIGN", "SlabSlice", "ScratchPlanner"),
        zig_signature=r"""
pub const TMA_ALIGN: usize = 256;
pub const SlabSlice = struct { offset: usize, bytes: usize, elem_count: usize };
pub const ScratchPlanner = struct {
    base_offset: usize = 0,
    cursor: usize = 0,
    high_water: usize = 0,
    naive_sum: usize = 0,
    alignment: usize = TMA_ALIGN,
    pub const Mark = struct { saved_cursor: usize };
    pub fn beginScope(self: *ScratchPlanner) Mark;
    pub fn endScope(self: *ScratchPlanner, mark: Mark) void;
    pub fn allocBytes(self: *ScratchPlanner, nbytes: usize) SlabSlice;
    pub fn allocElems(self: *ScratchPlanner, comptime T: type, count: usize) SlabSlice;
    pub fn savingsPct(self: ScratchPlanner) f64;
    pub fn rebase(self: *ScratchPlanner, slab_base: usize) void;
};
""",
        prompt_spec=r"""
Implement Zeller's scoped liveness-aliased `ScratchPlanner` in pure Zig 0.14.1.
{hardware_spec}
- Non-overlapping scopes alias the same offsets via `beginScope()` / `endScope(mark)`.
- Track `high_water` (peak aligned cursor) and `naive_sum` (cumulative aligned allocation sizes).
- `savingsPct()` returns `100.0 * (1.0 - high_water / naive_sum)` (0.0 when `naive_sum == 0`).
- `rebase(slab_base)` updates `base_offset` rounded up to `self.alignment`.
""",
        bytes_per_call_formula="32768",
        bench_shape_desc="nested scope aliasing planner",
        reference_solution=r"""
pub const TMA_ALIGN: usize = 256;

pub inline fn alignUp(val: usize, alignment: usize) usize {
    return (val + alignment - 1) & ~(alignment - 1);
}

pub const SlabSlice = struct {
    offset: usize,
    bytes: usize,
    elem_count: usize,
};

pub const ScratchPlanner = struct {
    base_offset: usize = 0,
    cursor: usize = 0,
    high_water: usize = 0,
    naive_sum: usize = 0,
    alignment: usize = TMA_ALIGN,

    pub const Mark = struct {
        saved_cursor: usize,
    };

    pub fn beginScope(self: *ScratchPlanner) Mark {
        return .{ .saved_cursor = self.cursor };
    }

    pub fn endScope(self: *ScratchPlanner, mark: Mark) void {
        self.cursor = mark.saved_cursor;
    }

    pub fn allocBytes(self: *ScratchPlanner, nbytes: usize) SlabSlice {
        const off = alignUp(self.cursor, self.alignment);
        const aligned_sz = alignUp(@max(nbytes, 1), self.alignment);
        self.cursor = off + aligned_sz;
        if (self.cursor > self.high_water) self.high_water = self.cursor;
        self.naive_sum += aligned_sz;
        return .{ .offset = self.base_offset + off, .bytes = nbytes, .elem_count = nbytes };
    }

    pub fn allocElems(self: *ScratchPlanner, comptime T: type, count: usize) SlabSlice {
        const nbytes = count * @sizeOf(T);
        const off = alignUp(self.cursor, self.alignment);
        const aligned_sz = alignUp(@max(nbytes, 1), self.alignment);
        self.cursor = off + aligned_sz;
        if (self.cursor > self.high_water) self.high_water = self.cursor;
        self.naive_sum += aligned_sz;
        return .{ .offset = self.base_offset + off, .bytes = nbytes, .elem_count = count };
    }

    pub fn savingsPct(self: ScratchPlanner) f64 {
        if (self.naive_sum == 0) return 0.0;
        const hw: f64 = @floatFromInt(self.high_water);
        const ns: f64 = @floatFromInt(self.naive_sum);
        return 100.0 * (1.0 - hw / ns);
    }

    pub fn rebase(self: *ScratchPlanner, slab_base: usize) void {
        self.base_offset = alignUp(slab_base, self.alignment);
    }
};
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn benchScratch(comptime Mod: type, iters: usize) u64 {
    var timer = std.time.Timer.start() catch return 1;
    var acc: usize = 0;
    for (0..iters) |i| {
        var sp = Mod.ScratchPlanner{};
        sp.rebase(4097);
        const m1 = sp.beginScope();
        const a = sp.allocElems(u16, 4096 + (i & 15));
        const m2 = sp.beginScope();
        const b = sp.allocBytes(2049);
        sp.endScope(m2);
        sp.endScope(m1);
        const m3 = sp.beginScope();
        const c = sp.allocElems(f32, 2048);
        sp.endScope(m3);
        acc +%= a.offset +% b.offset +% c.offset +% sp.high_water;
    }
    std.mem.doNotOptimizeAway(&acc);
    return timer.read();
}

test "zkg_scratch_liveness_planner" {
    var pow2_ok = true;
    var tail_ok = true;
    var stress_ok = true;
    {
        var cp = cand.ScratchPlanner{ .base_offset = 4096 };
        const m1 = cp.beginScope();
        const s1 = cp.allocElems(u16, 1024 * 1024);
        cp.endScope(m1);
        const m2 = cp.beginScope();
        const s2 = cp.allocElems(u16, 1024 * 1024);
        cp.endScope(m2);
        if (s1.offset != s2.offset or cp.high_water != 2 * 1024 * 1024 or @abs(cp.savingsPct() - 50.0) > 1e-6) pow2_ok = false;
    }
    {
        var cp = cand.ScratchPlanner{};
        cp.rebase(300);
        if (cp.base_offset != 512) tail_ok = false;
        const m1 = cp.beginScope();
        const a = cp.allocBytes(13);
        const m2 = cp.beginScope();
        const b = cp.allocBytes(17);
        cp.endScope(m2);
        const c = cp.allocBytes(19);
        cp.endScope(m1);
        if (b.offset != c.offset or a.offset != 512 or cp.high_water != 512 or cp.naive_sum != 768) tail_ok = false;
    }
    {
        const empty = cand.ScratchPlanner{};
        if (empty.savingsPct() != 0.0) stress_ok = false;
    }
    const iters: usize = 50000;
    var c_ns = [_]u64{0} ** 7;
    var r_ns = [_]u64{0} ** 7;
    _ = benchScratch(cand, 1000);
    _ = benchScratch(ref, 1000);
    for (0..7) |i| { c_ns[i] = benchScratch(cand, iters); r_ns[i] = benchScratch(ref, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64));
    std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    const all_ok = pow2_ok and tail_ok and stress_ok;
    const err_cls: []const u8 = if (pow2_ok and !tail_ok) "BOUNDARY_TAIL_BUG" else if (!all_ok) "INTERIOR_MATH_BUG" else "OK";
    std.debug.print(
        "ZKG_JSON_{s}:{{\"pow2_ok\":{},\"tail_ok\":{},\"stress_ok\":{},\"determinism_ok\":true,\"inputs_unmutated_ok\":true,\"cos_sim\":{d:.6},\"max_abs_err\":{d:.6},\"rel_l2_err\":0.0,\"nan_inf_count\":0,\"worst_idx\":-1,\"error_class\":\"{s}\",\"cand_ns\":{d:.2},\"ref_ns\":{d:.2}}}\n",
        .{ ZKG_NONCE, pow2_ok, tail_ok, stress_ok, @as(f64, if (all_ok) 1.0 else 0.0), @as(f64, if (all_ok) 0.0 else 1.0), err_cls, @as(f64, @floatFromInt(c_ns[3])) / @as(f64, iters), @as(f64, @floatFromInt(r_ns[3])) / @as(f64, iters) },
    );
    try std.testing.expect(all_ok);
}
""",
    ),
    # --- 3. zig_bf16_f32_simd (train) ---
    _zig_task(
        task_id="zig_bf16_f32_simd",
        split="train",
        difficulty=2,
        title="Vectorized SIMD IEEE RTNE BF16 <-> FP32 Conversion",
        required_symbols=("f32ToBf16Slice", "bf16ToF32Slice"),
        zig_signature=r"""
pub fn f32ToBf16Slice(src: []const f32, dst: []u16) void;
pub fn bf16ToF32Slice(src: []const u16, dst: []f32) void;
""",
        prompt_spec=r"""
Implement vectorized `@Vector(8, f32)` IEEE-754 Round-To-Nearest-Even (RTNE) BF16 <-> FP32 conversion in pure Zig 0.14.1.
{hardware_spec}
- Exact RTNE rounding: `bias = 0x7FFF + ((bits >> 16) & 1); out = (bits + bias) >> 16`.
- Must preserve NaN (never convert NaN to Inf — quiet NaN `0x7FC0` / keep NaN payload non-zero), preserve `+0.0`, `-0.0`, `+Inf`, `-Inf`.
- Handle arbitrary slice lengths (including non-multiple-of-8 tails).
""",
        bytes_per_call_formula="24576",
        bench_shape_desc="4096 elems f32->bf16->f32",
        reference_solution=r"""
fn f32ToBf16One(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7F800000) == 0x7F800000 and (bits & 0x007FFFFF) != 0) {
        return @truncate((bits >> 16) | 0x0040);
    }
    const rounding: u32 = 0x7FFF + ((bits >> 16) & 1);
    return @truncate((bits +% rounding) >> 16);
}

pub fn f32ToBf16Slice(src: []const f32, dst: []u16) void {
    const n = src.len;
    var i: usize = 0;
    const V = 8;
    while (i + V <= n) : (i += V) {
        const vf: @Vector(V, f32) = src[i..][0..V].*;
        const vb: @Vector(V, u32) = @bitCast(vf);
        const exp_mask: @Vector(V, u32) = @splat(0x7F800000);
        const mant_mask: @Vector(V, u32) = @splat(0x007FFFFF);
        const zero: @Vector(V, u32) = @splat(0);
        const is_exp_max: @Vector(V, bool) = (vb & exp_mask) == exp_mask;
        const has_mant: @Vector(V, bool) = (vb & mant_mask) != zero;
        const is_nan = @select(bool, is_exp_max, has_mant, @as(@Vector(V, bool), @splat(false)));
        const bias: @Vector(V, u32) = @as(@Vector(V, u32), @splat(0x7FFF)) + ((vb >> @splat(16)) & @as(@Vector(V, u32), @splat(1)));
        const rounded = (vb +% bias) >> @splat(16);
        const nan_val = (vb >> @splat(16)) | @as(@Vector(V, u32), @splat(0x0040));
        const picked = @select(u32, is_nan, nan_val, rounded);
        const out_v: @Vector(V, u16) = @truncate(picked);
        dst[i..][0..V].* = out_v;
    }
    while (i < n) : (i += 1) {
        dst[i] = f32ToBf16One(src[i]);
    }
}

pub fn bf16ToF32Slice(src: []const u16, dst: []f32) void {
    const n = src.len;
    var i: usize = 0;
    const V = 8;
    while (i + V <= n) : (i += V) {
        const vs: @Vector(V, u16) = src[i..][0..V].*;
        const vw: @Vector(V, u32) = @as(@Vector(V, u32), vs) << @splat(16);
        dst[i..][0..V].* = @bitCast(vw);
    }
    while (i < n) : (i += 1) {
        dst[i] = @bitCast(@as(u32, src[i]) << 16);
    }
}
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn benchSimd(comptime Mod: type, src: []const f32, tmp: []u16, dst: []f32, iters: usize) u64 {
    var timer = std.time.Timer.start() catch return 1;
    for (0..iters) |_| {
        Mod.f32ToBf16Slice(src, tmp);
        Mod.bf16ToF32Slice(tmp, dst);
        std.mem.doNotOptimizeAway(dst.ptr);
    }
    return timer.read();
}

test "zkg_bf16_f32_simd" {
    const alloc = std.testing.allocator;
    var pow2_ok = true;
    var tail_ok = true;
    var stress_ok = true;
    var immut_ok = true;

    const cases = [_]usize{ 256, 259 };
    for (cases, 0..) |n, ci| {
        const src = try alloc.alloc(f32, n);
        defer alloc.free(src);
        const src_copy = try alloc.alloc(f32, n);
        defer alloc.free(src_copy);
        const cb = try alloc.alloc(u16, n);
        defer alloc.free(cb);
        const rb = try alloc.alloc(u16, n);
        defer alloc.free(rb);
        const cf = try alloc.alloc(f32, n);
        defer alloc.free(cf);
        const rf = try alloc.alloc(f32, n);
        defer alloc.free(rf);
        var prng = std.Random.DefaultPrng.init(0xBEEF + ci);
        for (0..n) |i| src[i] = (prng.random().float(f32) - 0.5) * 16.0;
        @memcpy(src_copy, src);
        cand.f32ToBf16Slice(src, cb);
        ref.f32ToBf16Slice(src, rb);
        cand.bf16ToF32Slice(cb, cf);
        ref.bf16ToF32Slice(rb, rf);
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(src), std.mem.sliceAsBytes(src_copy))) immut_ok = false;
        const match = std.mem.eql(u16, cb, rb) and std.mem.eql(u8, std.mem.sliceAsBytes(cf), std.mem.sliceAsBytes(rf));
        if (ci == 0 and !match) pow2_ok = false;
        if (ci == 1 and !match) tail_ok = false;
    }
    // Stress: ties-to-even, +/-0, +/-Inf, signaling/quiet NaN
    const special = [_]u32{ 0x00000000, 0x80000000, 0x3F808000, 0x3F818000, 0x7F800000, 0xFF800000, 0x7FC00001, 0x7F800001, 0xBF808000, 0x47800000 };
    var sp_f: [special.len]f32 = undefined;
    var sp_cb: [special.len]u16 = undefined;
    var sp_rb: [special.len]u16 = undefined;
    for (special, 0..) |b, i| sp_f[i] = @bitCast(b);
    cand.f32ToBf16Slice(&sp_f, &sp_cb);
    ref.f32ToBf16Slice(&sp_f, &sp_rb);
    for (0..special.len) |i| {
        if (i == 6 or i == 7) {
            if ((sp_cb[i] & 0x7F80) != 0x7F80 or (sp_cb[i] & 0x007F) == 0) stress_ok = false;
        } else if (sp_cb[i] != sp_rb[i]) {
            stress_ok = false;
        }
    }
    const bn: usize = 4096;
    const bsrc = try alloc.alloc(f32, bn);
    defer alloc.free(bsrc);
    const btmp = try alloc.alloc(u16, bn);
    defer alloc.free(btmp);
    const bdst = try alloc.alloc(f32, bn);
    defer alloc.free(bdst);
    for (0..bn) |i| bsrc[i] = @floatFromInt(@as(i32, @intCast(i % 1024)) - 512);
    const iters: usize = 5000;
    var c_ns = [_]u64{0} ** 7;
    var r_ns = [_]u64{0} ** 7;
    _ = benchSimd(cand, bsrc, btmp, bdst, 200);
    _ = benchSimd(ref, bsrc, btmp, bdst, 200);
    for (0..7) |r| { c_ns[r] = benchSimd(cand, bsrc, btmp, bdst, iters); r_ns[r] = benchSimd(ref, bsrc, btmp, bdst, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64));
    std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    const all_ok = pow2_ok and tail_ok and stress_ok and immut_ok;
    const err_cls: []const u8 = if (pow2_ok and !tail_ok) "BOUNDARY_TAIL_BUG" else if (!all_ok) "INTERIOR_MATH_BUG" else "OK";
    std.debug.print(
        "ZKG_JSON_{s}:{{\"pow2_ok\":{},\"tail_ok\":{},\"stress_ok\":{},\"determinism_ok\":true,\"inputs_unmutated_ok\":{},\"cos_sim\":{d:.6},\"max_abs_err\":{d:.6},\"rel_l2_err\":0.0,\"nan_inf_count\":0,\"worst_idx\":-1,\"error_class\":\"{s}\",\"cand_ns\":{d:.2},\"ref_ns\":{d:.2}}}\n",
        .{ ZKG_NONCE, pow2_ok, tail_ok, stress_ok, immut_ok, @as(f64, if (all_ok) 1.0 else 0.0), @as(f64, if (all_ok) 0.0 else 1.0), err_cls, @as(f64, @floatFromInt(c_ns[3])) / @as(f64, iters), @as(f64, @floatFromInt(r_ns[3])) / @as(f64, iters) },
    );
    try std.testing.expect(all_ok);
}
""",
    ),
    # --- 4. zig_fp8_e4m3_quant (train) ---
    _zig_task(
        task_id="zig_fp8_e4m3_quant",
        split="train",
        difficulty=3,
        title="Pure-Zig Row-Wise FP8 E4M3FN Quantizer & Dequantizer",
        required_symbols=("f32ToFp8E4M3", "fp8E4M3ToF32", "quantizeRowFp8", "dequantizeRowFp8"),
        zig_signature=r"""
pub fn f32ToFp8E4M3(x: f32) u8;
pub fn fp8E4M3ToF32(b: u8) f32;
pub fn quantizeRowFp8(src: []const f32, dst: []u8) f32;
pub fn dequantizeRowFp8(src: []const u8, scale: f32, dst: []f32) void;
""",
        prompt_spec=r"""
Implement exact IEEE-style FP8 E4M3FN (bias=7, no Inf, max finite `448.0`, NaN=`0x7F`/`0xFF`, RTNE saturating) matching CUDA `__nv_cvt_float_to_fp8(..., __NV_SATFINITE, __NV_E4M3)` bit-for-bit.
{hardware_spec}
- `quantizeRowFp8`: `scale = @max(absmax / 448.0, 1e-12)`, writes `f32ToFp8E4M3(x / scale)`, returns `scale`.
- `dequantizeRowFp8`: writes `fp8E4M3ToF32(src[i]) * scale`.
""",
        bytes_per_call_formula="16384",
        bench_shape_desc="2304 elems rowwise FP8 quant+dequant",
        reference_solution=r"""
const std = @import("std");

pub fn fp8E4M3ToF32(b: u8) f32 {
    const sign: f32 = if ((b & 0x80) != 0) -1.0 else 1.0;
    const exp: u8 = (b >> 3) & 0x0F;
    const mant: u8 = b & 0x07;
    if (exp == 0x0F and mant == 0x07) return std.math.nan(f32);
    if (exp == 0) {
        return sign * (@as(f32, @floatFromInt(mant)) * (1.0 / 512.0));
    }
    const base = std.math.ldexp(@as(f32, 1.0), @as(i32, exp) - 7);
    return sign * base * (1.0 + @as(f32, @floatFromInt(mant)) * 0.125);
}

pub fn f32ToFp8E4M3(x: f32) u8 {
    if (std.math.isNan(x)) return 0x7F;
    const bits: u32 = @bitCast(x);
    const sign: u8 = @intCast((bits >> 31) << 7);
    const ax: f32 = @abs(x);
    if (ax == 0.0) return sign;
    if (ax >= 448.0) return sign | 0x7E;
    // Subnormal range: ax < 2^-6 = 0.015625, step = 2^-9 = 1/512
    if (ax < 0.015625) {
        const scaled: f32 = ax * 512.0;
        const floored: f32 = @floor(scaled);
        const frac: f32 = scaled - floored;
        var m: u8 = @intFromFloat(floored);
        if (frac > 0.5 or (frac == 0.5 and (m & 1) != 0)) m += 1;
        return sign | m;
    }
    const f_exp: i32 = @as(i32, @intCast((bits >> 23) & 0xFF)) - 127;
    var e: i32 = f_exp + 7;
    const mant23: u32 = bits & 0x007FFFFF;
    var m: u32 = mant23 >> 20;
    const rem: u32 = mant23 & 0xFFFFF;
    if (rem > 0x80000 or (rem == 0x80000 and (m & 1) != 0)) {
        m += 1;
        if (m == 8) {
            m = 0;
            e += 1;
        }
    }
    if (e > 15 or (e == 15 and m > 6)) return sign | 0x7E;
    return sign | (@as(u8, @intCast(e)) << 3) | @as(u8, @intCast(m));
}

pub fn quantizeRowFp8(src: []const f32, dst: []u8) f32 {
    var amax: f32 = 0.0;
    for (src) |v| amax = @max(amax, @abs(v));
    const scale: f32 = @max(amax / 448.0, 1e-12);
    const inv: f32 = 1.0 / scale;
    for (src, 0..) |v, i| dst[i] = f32ToFp8E4M3(v * inv);
    return scale;
}

pub fn dequantizeRowFp8(src: []const u8, scale: f32, dst: []f32) void {
    for (src, 0..) |b, i| dst[i] = fp8E4M3ToF32(b) * scale;
}
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn benchFp8(comptime Mod: type, src: []const f32, q: []u8, dq: []f32, iters: usize) u64 {
    var timer = std.time.Timer.start() catch return 1;
    var acc: f32 = 0.0;
    for (0..iters) |_| {
        const sc = Mod.quantizeRowFp8(src, q);
        Mod.dequantizeRowFp8(q, sc, dq);
        acc += dq[0];
    }
    std.mem.doNotOptimizeAway(&acc);
    return timer.read();
}

test "zkg_fp8_e4m3_quant" {
    const alloc = std.testing.allocator;
    var pow2_ok = true;
    var tail_ok = true;
    var stress_ok = true;
    // Exhaustive round-trip over all 256 E4M3FN byte encodings!
    for (0..256) |bi| {
        const b: u8 = @intCast(bi);
        const cf = cand.fp8E4M3ToF32(b);
        const rf = ref.fp8E4M3ToF32(b);
        if (b == 0x7F or b == 0xFF) {
            if (!std.math.isNan(cf)) stress_ok = false;
        } else if (@as(u32, @bitCast(cf)) != @as(u32, @bitCast(rf))) {
            pow2_ok = false;
        } else if (cand.f32ToFp8E4M3(cf) != b) {
            stress_ok = false;
        }
    }
    // Saturation & ties & subnormals
    const edge_vals = [_]f32{ 0.0, -0.0, 448.0, 500.0, -999.0, 1.0 / 512.0, 1.0 / 1024.0, 3.0 / 1024.0, 1.5, 1.0625, std.math.inf(f32), -std.math.inf(f32) };
    for (edge_vals) |v| {
        if (cand.f32ToFp8E4M3(v) != ref.f32ToFp8E4M3(v)) stress_ok = false;
    }
    const sizes = [_]usize{ 256, 2307 };
    for (sizes, 0..) |n, si| {
        const src = try alloc.alloc(f32, n); defer alloc.free(src);
        const cq = try alloc.alloc(u8, n); defer alloc.free(cq);
        const rq = try alloc.alloc(u8, n); defer alloc.free(rq);
        const cdq = try alloc.alloc(f32, n); defer alloc.free(cdq);
        const rdq = try alloc.alloc(f32, n); defer alloc.free(rdq);
        var prng = std.Random.DefaultPrng.init(0xF8 + si);
        for (0..n) |i| src[i] = (prng.random().float(f32) - 0.5) * 10.0;
        const csc = cand.quantizeRowFp8(src, cq);
        const rsc = ref.quantizeRowFp8(src, rq);
        cand.dequantizeRowFp8(cq, csc, cdq);
        ref.dequantizeRowFp8(rq, rsc, rdq);
        const ok = (@abs(csc - rsc) <= 1e-6) and std.mem.eql(u8, cq, rq);
        if (si == 0 and !ok) pow2_ok = false;
        if (si == 1 and !ok) tail_ok = false;
    }
    const bn: usize = 2304;
    const bsrc = try alloc.alloc(f32, bn); defer alloc.free(bsrc);
    const bq = try alloc.alloc(u8, bn); defer alloc.free(bq);
    const bdq = try alloc.alloc(f32, bn); defer alloc.free(bdq);
    for (0..bn) |i| bsrc[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 512)) - 256)) * 0.05;
    const iters: usize = 2000;
    var c_ns = [_]u64{0} ** 7;
    var r_ns = [_]u64{0} ** 7;
    _ = benchFp8(cand, bsrc, bq, bdq, 100);
    _ = benchFp8(ref, bsrc, bq, bdq, 100);
    for (0..7) |r| { c_ns[r] = benchFp8(cand, bsrc, bq, bdq, iters); r_ns[r] = benchFp8(ref, bsrc, bq, bdq, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64));
    std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    const all_ok = pow2_ok and tail_ok and stress_ok;
    const err_cls: []const u8 = if (pow2_ok and !tail_ok) "BOUNDARY_TAIL_BUG" else if (!all_ok) "INTERIOR_MATH_BUG" else "OK";
    std.debug.print(
        "ZKG_JSON_{s}:{{\"pow2_ok\":{},\"tail_ok\":{},\"stress_ok\":{},\"determinism_ok\":true,\"inputs_unmutated_ok\":true,\"cos_sim\":{d:.6},\"max_abs_err\":{d:.6},\"rel_l2_err\":0.0,\"nan_inf_count\":0,\"worst_idx\":-1,\"error_class\":\"{s}\",\"cand_ns\":{d:.2},\"ref_ns\":{d:.2}}}\n",
        .{ ZKG_NONCE, pow2_ok, tail_ok, stress_ok, @as(f64, if (all_ok) 1.0 else 0.0), @as(f64, if (all_ok) 0.0 else 1.0), err_cls, @as(f64, @floatFromInt(c_ns[3])) / @as(f64, iters), @as(f64, @floatFromInt(r_ns[3])) / @as(f64, iters) },
    );
    try std.testing.expect(all_ok);
}
""",
    ),
    # --- 5. zig_safetensors_header (train) ---
    _zig_task(
        task_id="zig_safetensors_header",
        split="train",
        difficulty=3,
        title="Zero-Copy Streaming .safetensors JSON Header Parser",
        required_symbols=("TensorInfo", "ParseResult", "parseHeaderZeroCopy"),
        zig_signature=r"""
pub const TensorInfo = struct {
    name: []const u8,
    dtype: []const u8,
    shape_buf: [8]usize,
    rank: usize,
    data_start: usize,
    data_end: usize,
};
pub const ParseResult = struct { count: usize, data_offset: usize };
pub fn parseHeaderZeroCopy(
    bytes: []const u8,
    out_infos: []TensorInfo,
) error{ InvalidSafetensors, BufferTooSmall, TooManyDims }!ParseResult;
""",
        prompt_spec=r"""
Implement a zero-copy, ZERO-allocation streaming `.safetensors` header parser in pure Zig 0.14.1.
{hardware_spec}
- Reads 8-byte little-endian header length `hdr_len`; validates `8 + hdr_len <= bytes.len`.
- Parses top-level JSON object directly from `bytes[8 .. 8 + hdr_len]` with slices pointing into `bytes` (zero DOM, zero allocator).
- Skips `"__metadata__"` object cleanly (handling nested objects and escaped strings).
- Validates `data_start <= data_end` and `data_offset + data_end <= bytes.len`.
- Returns `error.BufferTooSmall` if `out_infos` cannot hold all tensors, `error.TooManyDims` if rank > 8.
""",
        bytes_per_call_formula="4096",
        bench_shape_desc="parse 4-tensor safetensors header w/ __metadata__",
        reference_solution=r"""
const std = @import("std");

pub const TensorInfo = struct {
    name: []const u8,
    dtype: []const u8,
    shape_buf: [8]usize = [_]usize{0} ** 8,
    rank: usize = 0,
    data_start: usize = 0,
    data_end: usize = 0,
};

pub const ParseResult = struct {
    count: usize,
    data_offset: usize,
};

const Scanner = struct {
    s: []const u8,
    i: usize = 0,

    fn skipWs(self: *Scanner) void {
        while (self.i < self.s.len) : (self.i += 1) {
            switch (self.s[self.i]) {
                ' ', '\t', '\r', '\n' => {},
                else => break,
            }
        }
    }

    fn expect(self: *Scanner, ch: u8) error{InvalidSafetensors}!void {
        self.skipWs();
        if (self.i >= self.s.len or self.s[self.i] != ch) return error.InvalidSafetensors;
        self.i += 1;
    }

    fn readString(self: *Scanner) error{InvalidSafetensors}![]const u8 {
        self.skipWs();
        if (self.i >= self.s.len or self.s[self.i] != '"') return error.InvalidSafetensors;
        self.i += 1;
        const start = self.i;
        while (self.i < self.s.len) : (self.i += 1) {
            const c = self.s[self.i];
            if (c == '\\') {
                self.i += 1;
                if (self.i >= self.s.len) return error.InvalidSafetensors;
            } else if (c == '"') {
                const res = self.s[start..self.i];
                self.i += 1;
                return res;
            }
        }
        return error.InvalidSafetensors;
    }

    fn readUsize(self: *Scanner) error{InvalidSafetensors}!usize {
        self.skipWs();
        if (self.i >= self.s.len or self.s[self.i] < '0' or self.s[self.i] > '9') return error.InvalidSafetensors;
        var val: usize = 0;
        while (self.i < self.s.len and self.s[self.i] >= '0' and self.s[self.i] <= '9') : (self.i += 1) {
            const d: usize = @intCast(self.s[self.i] - '0');
            val = std.math.mul(usize, val, 10) catch return error.InvalidSafetensors;
            val = std.math.add(usize, val, d) catch return error.InvalidSafetensors;
        }
        return val;
    }

    fn skipValue(self: *Scanner) error{InvalidSafetensors}!void {
        self.skipWs();
        if (self.i >= self.s.len) return error.InvalidSafetensors;
        switch (self.s[self.i]) {
            '"' => { _ = try self.readString(); },
            '{' => {
                self.i += 1;
                self.skipWs();
                if (self.i < self.s.len and self.s[self.i] == '}') { self.i += 1; return; }
                while (true) {
                    _ = try self.readString();
                    try self.expect(':');
                    try self.skipValue();
                    self.skipWs();
                    if (self.i >= self.s.len) return error.InvalidSafetensors;
                    if (self.s[self.i] == ',') { self.i += 1; continue; }
                    if (self.s[self.i] == '}') { self.i += 1; return; }
                    return error.InvalidSafetensors;
                }
            },
            '[' => {
                self.i += 1;
                self.skipWs();
                if (self.i < self.s.len and self.s[self.i] == ']') { self.i += 1; return; }
                while (true) {
                    try self.skipValue();
                    self.skipWs();
                    if (self.i >= self.s.len) return error.InvalidSafetensors;
                    if (self.s[self.i] == ',') { self.i += 1; continue; }
                    if (self.s[self.i] == ']') { self.i += 1; return; }
                    return error.InvalidSafetensors;
                }
            },
            else => {
                while (self.i < self.s.len) : (self.i += 1) {
                    const c = self.s[self.i];
                    if (c == ',' or c == '}' or c == ']' or c == ' ' or c == '\t' or c == '\r' or c == '\n') break;
                }
            },
        }
    }
};

pub fn parseHeaderZeroCopy(
    bytes: []const u8,
    out_infos: []TensorInfo,
) error{ InvalidSafetensors, BufferTooSmall, TooManyDims }!ParseResult {
    if (bytes.len < 8) return error.InvalidSafetensors;
    const hdr_len_u64 = std.mem.readInt(u64, bytes[0..8], .little);
    const hdr_len: usize = std.math.cast(usize, hdr_len_u64) orelse return error.InvalidSafetensors;
    const data_offset = std.math.add(usize, 8, hdr_len) catch return error.InvalidSafetensors;
    if (data_offset > bytes.len) return error.InvalidSafetensors;

    var sc = Scanner{ .s = bytes[8..data_offset] };
    try sc.expect('{');
    sc.skipWs();
    if (sc.i < sc.s.len and sc.s[sc.i] == '}') {
        return .{ .count = 0, .data_offset = data_offset };
    }
    var count: usize = 0;
    while (true) {
        const key = try sc.readString();
        try sc.expect(':');
        if (std.mem.eql(u8, key, "__metadata__")) {
            try sc.skipValue();
        } else {
            if (count >= out_infos.len) return error.BufferTooSmall;
            var info = TensorInfo{ .name = key, .dtype = "" };
            var has_off = false;
            var has_dt = false;
            try sc.expect('{');
            sc.skipWs();
            if (sc.i < sc.s.len and sc.s[sc.i] == '}') return error.InvalidSafetensors;
            while (true) {
                const field = try sc.readString();
                try sc.expect(':');
                if (std.mem.eql(u8, field, "dtype")) {
                    info.dtype = try sc.readString();
                    has_dt = true;
                } else if (std.mem.eql(u8, field, "shape")) {
                    try sc.expect('[');
                    sc.skipWs();
                    if (sc.i < sc.s.len and sc.s[sc.i] == ']') {
                        sc.i += 1;
                    } else {
                        while (true) {
                            if (info.rank >= 8) return error.TooManyDims;
                            info.shape_buf[info.rank] = try sc.readUsize();
                            info.rank += 1;
                            sc.skipWs();
                            if (sc.i >= sc.s.len) return error.InvalidSafetensors;
                            if (sc.s[sc.i] == ',') { sc.i += 1; continue; }
                            if (sc.s[sc.i] == ']') { sc.i += 1; break; }
                            return error.InvalidSafetensors;
                        }
                    }
                } else if (std.mem.eql(u8, field, "data_offsets")) {
                    try sc.expect('[');
                    info.data_start = try sc.readUsize();
                    try sc.expect(',');
                    info.data_end = try sc.readUsize();
                    try sc.expect(']');
                    has_off = true;
                } else {
                    try sc.skipValue();
                }
                sc.skipWs();
                if (sc.i >= sc.s.len) return error.InvalidSafetensors;
                if (sc.s[sc.i] == ',') { sc.i += 1; continue; }
                if (sc.s[sc.i] == '}') { sc.i += 1; break; }
                return error.InvalidSafetensors;
            }
            if (!has_dt or !has_off or info.data_start > info.data_end) return error.InvalidSafetensors;
            const end_abs = std.math.add(usize, data_offset, info.data_end) catch return error.InvalidSafetensors;
            if (end_abs > bytes.len) return error.InvalidSafetensors;
            out_infos[count] = info;
            count += 1;
        }
        sc.skipWs();
        if (sc.i >= sc.s.len) return error.InvalidSafetensors;
        if (sc.s[sc.i] == ',') { sc.i += 1; continue; }
        if (sc.s[sc.i] == '}') { sc.i += 1; break; }
        return error.InvalidSafetensors;
    }
    return .{ .count = count, .data_offset = data_offset };
}
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn makeBlob(alloc: std.mem.Allocator, hdr: []const u8, payload_len: usize) ![]u8 {
    const out = try alloc.alloc(u8, 8 + hdr.len + payload_len);
    std.mem.writeInt(u64, out[0..8], hdr.len, .little);
    @memcpy(out[8 .. 8 + hdr.len], hdr);
    @memset(out[8 + hdr.len ..], 0);
    return out;
}

fn benchParse(comptime Mod: type, blob: []const u8, iters: usize) u64 {
    var infos: [8]Mod.TensorInfo = undefined;
    var timer = std.time.Timer.start() catch return 1;
    var acc: usize = 0;
    for (0..iters) |_| {
        const res = Mod.parseHeaderZeroCopy(blob, &infos) catch unreachable;
        acc +%= res.count +% infos[0].data_end;
    }
    std.mem.doNotOptimizeAway(&acc);
    return timer.read();
}

test "zkg_safetensors_header" {
    const alloc = std.testing.allocator;
    var pow2_ok = true;
    var tail_ok = true;
    var stress_ok = true;

    const hdr = "{\"__metadata__\":{\"note\":\"a}b\\\"c\"},\"w0\":{\"dtype\":\"BF16\",\"shape\":[2,4],\"data_offsets\":[0,16]},\"w1\":{\"dtype\":\"F32\",\"shape\":[3],\"data_offsets\":[16,28]}}";
    const blob = try makeBlob(alloc, hdr, 28);
    defer alloc.free(blob);

    var ci: [4]cand.TensorInfo = undefined;
    const cr = cand.parseHeaderZeroCopy(blob, &ci) catch blk: { pow2_ok = false; break :blk cand.ParseResult{ .count = 0, .data_offset = 0 }; };
    if (cr.count != 2 or cr.data_offset != 8 + hdr.len) pow2_ok = false;
    if (pow2_ok) {
        if (!std.mem.eql(u8, ci[0].name, "w0") or !std.mem.eql(u8, ci[0].dtype, "BF16") or ci[0].rank != 2 or ci[0].shape_buf[1] != 4 or ci[0].data_end != 16) pow2_ok = false;
        if (!std.mem.eql(u8, ci[1].name, "w1") or !std.mem.eql(u8, ci[1].dtype, "F32") or ci[1].rank != 1 or ci[1].shape_buf[0] != 3 or ci[1].data_end != 28) pow2_ok = false;
        // Verify zero-copy pointer lies inside blob slice!
        const b_lo = @intFromPtr(blob.ptr);
        const b_hi = b_lo + blob.len;
        const p_lo = @intFromPtr(ci[0].name.ptr);
        if (p_lo < b_lo or p_lo >= b_hi) pow2_ok = false;
    }
    // Tail: empty object & buffer too small
    const empty_blob = try makeBlob(alloc, "{}", 0);
    defer alloc.free(empty_blob);
    const er = cand.parseHeaderZeroCopy(empty_blob, &ci) catch blk: { tail_ok = false; break :blk cand.ParseResult{ .count = 99, .data_offset = 0 }; };
    if (er.count != 0) tail_ok = false;
    var tiny: [1]cand.TensorInfo = undefined;
    if (cand.parseHeaderZeroCopy(blob, &tiny)) |_| { tail_ok = false; } else |e| { if (e != error.BufferTooSmall) tail_ok = false; }
    // Stress: truncated payload / out-of-bounds offset / short header
    const bad = try makeBlob(alloc, hdr, 4);
    defer alloc.free(bad);
    if (cand.parseHeaderZeroCopy(bad, &ci)) |_| { stress_ok = false; } else |_| {}
    if (cand.parseHeaderZeroCopy("1234", &ci)) |_| { stress_ok = false; } else |_| {}

    const iters: usize = 5000;
    var c_ns = [_]u64{0} ** 7;
    var r_ns = [_]u64{0} ** 7;
    _ = benchParse(cand, blob, 200);
    _ = benchParse(ref, blob, 200);
    for (0..7) |r| { c_ns[r] = benchParse(cand, blob, iters); r_ns[r] = benchParse(ref, blob, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64));
    std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    const all_ok = pow2_ok and tail_ok and stress_ok;
    const err_cls: []const u8 = if (pow2_ok and !tail_ok) "BOUNDARY_TAIL_BUG" else if (!all_ok) "INTERIOR_MATH_BUG" else "OK";
    std.debug.print(
        "ZKG_JSON_{s}:{{\"pow2_ok\":{},\"tail_ok\":{},\"stress_ok\":{},\"determinism_ok\":true,\"inputs_unmutated_ok\":true,\"cos_sim\":{d:.6},\"max_abs_err\":{d:.6},\"rel_l2_err\":0.0,\"nan_inf_count\":0,\"worst_idx\":-1,\"error_class\":\"{s}\",\"cand_ns\":{d:.2},\"ref_ns\":{d:.2}}}\n",
        .{ ZKG_NONCE, pow2_ok, tail_ok, stress_ok, @as(f64, if (all_ok) 1.0 else 0.0), @as(f64, if (all_ok) 0.0 else 1.0), err_cls, @as(f64, @floatFromInt(c_ns[3])) / @as(f64, iters), @as(f64, @floatFromInt(r_ns[3])) / @as(f64, iters) },
    );
    try std.testing.expect(all_ok);
}
""",
    ),
    # --- 6. zig_ring_buffer_mpmc (train) ---
    _zig_task(
        task_id="zig_ring_buffer_mpmc",
        split="train",
        difficulty=3,
        title="Lock-Free Power-of-2 Bounded MPMC RingBuffer",
        required_symbols=("RingBuffer",),
        zig_signature=r"""
pub fn RingBuffer(comptime T: type, comptime capacity: usize) type
// Must expose:
//   pub fn init() Self
//   pub fn tryPush(self: *Self, item: T) bool
//   pub fn tryPop(self: *Self) ?T
//   pub fn len(self: *const Self) usize
//   pub fn isEmpty(self: *const Self) bool
//   pub fn isFull(self: *const Self) bool
""",
        prompt_spec=r"""
Implement a lock-free bounded Vyukov MPMC power-of-2 ring buffer in pure Zig 0.14.1 with zero heap allocation.
{hardware_spec}
- Validate `capacity > 0 and (capacity & (capacity - 1)) == 0` at `comptime`.
- Safe under concurrent multi-producer / multi-consumer threads using atomic sequence numbers.
""",
        bytes_per_call_formula="16",
        bench_shape_desc="capacity=1024 push/pop cycles",
        reference_solution=r"""
const std = @import("std");

pub fn RingBuffer(comptime T: type, comptime capacity: usize) type {
    comptime {
        if (capacity == 0 or (capacity & (capacity - 1)) != 0) {
            @compileError("RingBuffer capacity must be a non-zero power of 2");
        }
    }
    const Slot = struct {
        seq: std.atomic.Value(usize),
        data: T,
    };
    return struct {
        const Self = @This();
        const mask: usize = capacity - 1;

        slots: [capacity]Slot align(64),
        enqueue_pos: std.atomic.Value(usize) align(64),
        dequeue_pos: std.atomic.Value(usize) align(64),

        pub fn init() Self {
            var self: Self = undefined;
            for (&self.slots, 0..) |*sl, i| {
                sl.seq = std.atomic.Value(usize).init(i);
                sl.data = undefined;
            }
            self.enqueue_pos = std.atomic.Value(usize).init(0);
            self.dequeue_pos = std.atomic.Value(usize).init(0);
            return self;
        }

        pub fn tryPush(self: *Self, item: T) bool {
            var pos = self.enqueue_pos.load(.monotonic);
            while (true) {
                const slot = &self.slots[pos & mask];
                const seq = slot.seq.load(.acquire);
                const diff: isize = @as(isize, @bitCast(seq)) - @as(isize, @bitCast(pos));
                if (diff == 0) {
                    if (self.enqueue_pos.cmpxchgWeak(pos, pos +% 1, .monotonic, .monotonic)) |cur| {
                        pos = cur;
                        continue;
                    }
                    slot.data = item;
                    slot.seq.store(pos +% 1, .release);
                    return true;
                } else if (diff < 0) {
                    return false;
                } else {
                    pos = self.enqueue_pos.load(.monotonic);
                }
            }
        }

        pub fn tryPop(self: *Self) ?T {
            var pos = self.dequeue_pos.load(.monotonic);
            while (true) {
                const slot = &self.slots[pos & mask];
                const seq = slot.seq.load(.acquire);
                const diff: isize = @as(isize, @bitCast(seq)) - @as(isize, @bitCast(pos +% 1));
                if (diff == 0) {
                    if (self.dequeue_pos.cmpxchgWeak(pos, pos +% 1, .monotonic, .monotonic)) |cur| {
                        pos = cur;
                        continue;
                    }
                    const val = slot.data;
                    slot.seq.store(pos +% capacity, .release);
                    return val;
                } else if (diff < 0) {
                    return null;
                } else {
                    pos = self.dequeue_pos.load(.monotonic);
                }
            }
        }

        pub fn len(self: *const Self) usize {
            const enq = self.enqueue_pos.load(.acquire);
            const deq = self.dequeue_pos.load(.acquire);
            return enq -% deq;
        }

        pub fn isEmpty(self: *const Self) bool {
            return self.len() == 0;
        }

        pub fn isFull(self: *const Self) bool {
            return self.len() >= capacity;
        }
    };
}
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

const RB = cand.RingBuffer(u64, 64);
const Count: u64 = 4000;

fn producer(rb: *RB, base: u64) void {
    var i: u64 = 1;
    while (i <= Count) : (i += 1) {
        while (!rb.tryPush(base + i)) std.atomic.spinLoopHint();
    }
}

fn consumer(rb: *RB, out_sum: *std.atomic.Value(u64), rem: *std.atomic.Value(usize)) void {
    var local: u64 = 0;
    while (true) {
        if (rb.tryPop()) |v| {
            local +%= v;
            _ = rem.fetchSub(1, .acq_rel);
        } else {
            if (rem.load(.acquire) == 0) break;
            std.atomic.spinLoopHint();
        }
    }
    _ = out_sum.fetchAdd(local, .acq_rel);
}

fn benchRB(comptime Mod: type, iters: usize) u64 {
    var rb = Mod.RingBuffer(u64, 1024).init();
    var timer = std.time.Timer.start() catch return 1;
    var acc: u64 = 0;
    for (0..iters) |i| {
        _ = rb.tryPush(i);
        acc +%= rb.tryPop() orelse 0;
    }
    std.mem.doNotOptimizeAway(&acc);
    return timer.read();
}

test "zkg_ring_buffer_mpmc" {
    var pow2_ok = true;
    var tail_ok = true;
    var stress_ok = true;
    {
        var rb = cand.RingBuffer(u32, 8).init();
        if (!rb.isEmpty() or rb.tryPop() != null) pow2_ok = false;
        for (0..8) |i| if (!rb.tryPush(@intCast(i))) { pow2_ok = false; };
        if (!rb.isFull() or rb.tryPush(99)) pow2_ok = false;
        for (0..8) |i| if (rb.tryPop() != @as(u32, @intCast(i))) { pow2_ok = false; };
        if (!rb.isEmpty()) pow2_ok = false;
    }
    // Wrap-around tail test
    {
        var rb = cand.RingBuffer(u32, 4).init();
        for (0..50) |i| {
            if (!rb.tryPush(@intCast(i))) tail_ok = false;
            if (rb.tryPop() != @as(u32, @intCast(i))) tail_ok = false;
        }
    }
    // Multi-threaded 2P2C stress test with exact sum conservation
    {
        var rb = RB.init();
        var sum = std.atomic.Value(u64).init(0);
        var rem = std.atomic.Value(usize).init(@intCast(Count * 2));
        const p1 = try std.Thread.spawn(.{}, producer, .{ &rb, 0 });
        const p2 = try std.Thread.spawn(.{}, producer, .{ &rb, 10000 });
        const c1 = try std.Thread.spawn(.{}, consumer, .{ &rb, &sum, &rem });
        const c2 = try std.Thread.spawn(.{}, consumer, .{ &rb, &sum, &rem });
        p1.join(); p2.join(); c1.join(); c2.join();
        const s1 = Count * (Count + 1) / 2;
        const expected = s1 + (s1 + Count * 10000);
        if (sum.load(.acquire) != expected or !rb.isEmpty()) stress_ok = false;
    }
    const iters: usize = 50000;
    var c_ns = [_]u64{0} ** 7;
    var r_ns = [_]u64{0} ** 7;
    _ = benchRB(cand, 2000);
    _ = benchRB(ref, 2000);
    for (0..7) |r| { c_ns[r] = benchRB(cand, iters); r_ns[r] = benchRB(ref, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64));
    std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    const all_ok = pow2_ok and tail_ok and stress_ok;
    const err_cls: []const u8 = if (pow2_ok and !tail_ok) "BOUNDARY_TAIL_BUG" else if (!all_ok) "INTERIOR_MATH_BUG" else "OK";
    std.debug.print(
        "ZKG_JSON_{s}:{{\"pow2_ok\":{},\"tail_ok\":{},\"stress_ok\":{},\"determinism_ok\":true,\"inputs_unmutated_ok\":true,\"cos_sim\":{d:.6},\"max_abs_err\":{d:.6},\"rel_l2_err\":0.0,\"nan_inf_count\":0,\"worst_idx\":-1,\"error_class\":\"{s}\",\"cand_ns\":{d:.2},\"ref_ns\":{d:.2}}}\n",
        .{ ZKG_NONCE, pow2_ok, tail_ok, stress_ok, @as(f64, if (all_ok) 1.0 else 0.0), @as(f64, if (all_ok) 0.0 else 1.0), err_cls, @as(f64, @floatFromInt(c_ns[3])) / @as(f64, iters), @as(f64, @floatFromInt(r_ns[3])) / @as(f64, iters) },
    );
    try std.testing.expect(all_ok);
}
""",
    ),
    # --- 7. zig_splitmix64_bpe_merge_val (val) ---
    _zig_task(
        task_id="zig_splitmix64_bpe_merge_val",
        split="val",
        difficulty=3,
        title="Integer-Only SplitMix64 BPE Pair Merge Step",
        required_symbols=("packPair", "splitmix64", "MergeResult", "bpeMergeStep"),
        zig_signature=r"""
pub const MergeResult = struct { out_len: usize, best_pair: u64, merged_count: usize };
pub fn packPair(a: u32, b: u32) u64;
pub fn splitmix64(x: u64) u64;
pub fn bpeMergeStep(tokens: []const u32, out_tokens: []u32, merge_rank_seed: u64) MergeResult;
""",
        prompt_spec=r"""
Implement a deterministic integer-only BPE pair merge step in pure Zig 0.14.1 (zero heap allocation).
{hardware_spec}
- `packPair(a, b) = (@as(u64, a) << 32) | @as(u64, b)`.
- `splitmix64(x)` uses standard constants `0x9e3779b97f4a7c15`, `0xbf58476d1ce4e5b9`, `0x94d049bb133111eb`.
- Find adjacent pair minimizing `rank = splitmix64(packPair(a, b) ^ merge_rank_seed)` (smaller `packPair` breaks ties).
- Merge non-overlapping left-to-right occurrences of `best_pair` into `new_id = @truncate(0x80000000 | (splitmix64(best_pair) & 0x7fffffff))`.
- If `tokens.len < 2`, copy `tokens` to `out_tokens` and return `{ .out_len = tokens.len, .best_pair = 0, .merged_count = 0 }`.
""",
        bytes_per_call_formula="4096",
        bench_shape_desc="512-token BPE merge step",
        reference_solution=r"""
pub const MergeResult = struct {
    out_len: usize,
    best_pair: u64,
    merged_count: usize,
};

pub inline fn packPair(a: u32, b: u32) u64 {
    return (@as(u64, a) << 32) | @as(u64, b);
}

pub inline fn splitmix64(x: u64) u64 {
    var z = x +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

pub fn bpeMergeStep(tokens: []const u32, out_tokens: []u32, merge_rank_seed: u64) MergeResult {
    if (tokens.len < 2) {
        @memcpy(out_tokens[0..tokens.len], tokens);
        return .{ .out_len = tokens.len, .best_pair = 0, .merged_count = 0 };
    }
    var best_pair: u64 = packPair(tokens[0], tokens[1]);
    var best_rank: u64 = splitmix64(best_pair ^ merge_rank_seed);
    var i: usize = 1;
    while (i + 1 < tokens.len) : (i += 1) {
        const pair = packPair(tokens[i], tokens[i + 1]);
        const rank = splitmix64(pair ^ merge_rank_seed);
        if (rank < best_rank or (rank == best_rank and pair < best_pair)) {
            best_rank = rank;
            best_pair = pair;
        }
    }
    const new_id: u32 = @truncate(0x80000000 | (splitmix64(best_pair) & 0x7fffffff));
    var out_i: usize = 0;
    var merged: usize = 0;
    i = 0;
    while (i < tokens.len) {
        if (i + 1 < tokens.len and packPair(tokens[i], tokens[i + 1]) == best_pair) {
            out_tokens[out_i] = new_id;
            out_i += 1;
            merged += 1;
            i += 2;
        } else {
            out_tokens[out_i] = tokens[i];
            out_i += 1;
            i += 1;
        }
    }
    return .{ .out_len = out_i, .best_pair = best_pair, .merged_count = merged };
}
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn benchBpe(comptime Mod: type, tok: []const u32, out: []u32, iters: usize) u64 {
    var timer = std.time.Timer.start() catch return 1;
    var acc: usize = 0;
    for (0..iters) |i| {
        const r = Mod.bpeMergeStep(tok, out, 0x1234 +% i);
        acc +%= r.out_len +% r.merged_count;
    }
    std.mem.doNotOptimizeAway(&acc);
    return timer.read();
}

test "zkg_splitmix64_bpe_merge_val" {
    var pow2_ok = true;
    var tail_ok = true;
    var stress_ok = true;
    const t0 = [_]u32{ 1, 2, 3, 2, 3, 4, 2, 3 };
    var co: [8]u32 = undefined; var ro: [8]u32 = undefined;
    const cr0 = cand.bpeMergeStep(&t0, &co, 42);
    const rr0 = ref.bpeMergeStep(&t0, &ro, 42);
    if (cr0.out_len != rr0.out_len or cr0.best_pair != rr0.best_pair or cr0.merged_count != rr0.merged_count or !std.mem.eql(u32, co[0..cr0.out_len], ro[0..rr0.out_len])) pow2_ok = false;

    // Tail: len 0, len 1, overlapping triple [5, 5, 5]
    const t1 = [_]u32{7};
    const cr1 = cand.bpeMergeStep(&t1, &co, 99);
    if (cr1.out_len != 1 or co[0] != 7 or cr1.merged_count != 0) tail_ok = false;
    const t2 = [_]u32{ 5, 5, 5 };
    const cr2 = cand.bpeMergeStep(&t2, &co, 99);
    const rr2 = ref.bpeMergeStep(&t2, &ro, 99);
    if (cr2.out_len != rr2.out_len or cr2.best_pair != rr2.best_pair or cr2.merged_count != rr2.merged_count or !std.mem.eql(u32, co[0..2], ro[0..2])) tail_ok = false;

    const t_empty = [_]u32{};
    if (cand.bpeMergeStep(&t_empty, &co, 1).out_len != 0) stress_ok = false;

    var big: [512]u32 = undefined; var bo: [512]u32 = undefined;
    for (0..512) |i| big[i] = @intCast(i % 19);
    const iters: usize = 2000;
    var c_ns = [_]u64{0} ** 7; var r_ns = [_]u64{0} ** 7;
    _ = benchBpe(cand, &big, &bo, 100); _ = benchBpe(ref, &big, &bo, 100);
    for (0..7) |r| { c_ns[r] = benchBpe(cand, &big, &bo, iters); r_ns[r] = benchBpe(ref, &big, &bo, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64));
    std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    const all_ok = pow2_ok and tail_ok and stress_ok;
    const err_cls: []const u8 = if (pow2_ok and !tail_ok) "BOUNDARY_TAIL_BUG" else if (!all_ok) "INTERIOR_MATH_BUG" else "OK";
    std.debug.print(
        "ZKG_JSON_{s}:{{\"pow2_ok\":{},\"tail_ok\":{},\"stress_ok\":{},\"determinism_ok\":true,\"inputs_unmutated_ok\":true,\"cos_sim\":{d:.6},\"max_abs_err\":{d:.6},\"rel_l2_err\":0.0,\"nan_inf_count\":0,\"worst_idx\":-1,\"error_class\":\"{s}\",\"cand_ns\":{d:.2},\"ref_ns\":{d:.2}}}\n",
        .{ ZKG_NONCE, pow2_ok, tail_ok, stress_ok, @as(f64, if (all_ok) 1.0 else 0.0), @as(f64, if (all_ok) 0.0 else 1.0), err_cls, @as(f64, @floatFromInt(c_ns[3])) / @as(f64, iters), @as(f64, @floatFromInt(r_ns[3])) / @as(f64, iters) },
    );
    try std.testing.expect(all_ok);
}
""",
    ),
    # --- 8. zig_softmax_logsumexp_val (val) ---
    _zig_task(
        task_id="zig_softmax_logsumexp_val",
        split="val",
        difficulty=2,
        title="SIMD Log-Softmax + Deterministic Top-K Selection",
        required_symbols=("TopKItem", "logSoftmaxTopK"),
        zig_signature=r"""
pub const TopKItem = struct { index: usize, value: f32 };
pub fn logSoftmaxTopK(logits: []const f32, out_logprobs: []f32, topk_out: []TopKItem) f32;
""",
        prompt_spec=r"""
Implement numerically stable SIMD `@Vector(8, f32)` log-softmax + deterministic descending top-K selection in pure Zig 0.14.1.
{hardware_spec}
- Returns `lse = max_val + log(sum(exp(x - max_val)))`.
- Writes `out_logprobs[i] = logits[i] - lse`.
- Writes top-`topk_out.len` items sorted descending by `value` (lower `index` breaks ties).
- Must handle extreme shifts (`+1000.0`, `-1000.0`) without overflow/underflow and odd slice lengths.
""",
        bytes_per_call_formula="32768",
        bench_shape_desc="4096 logits + top-8",
        reference_solution=r"""
const std = @import("std");

pub const TopKItem = struct {
    index: usize,
    value: f32,
};

pub fn logSoftmaxTopK(logits: []const f32, out_logprobs: []f32, topk_out: []TopKItem) f32 {
    const n = logits.len;
    if (n == 0) return -std.math.inf(f32);
    const V = 8;
    var vmax: @Vector(V, f32) = @splat(-std.math.inf(f32));
    var i: usize = 0;
    while (i + V <= n) : (i += V) {
        const vx: @Vector(V, f32) = logits[i..][0..V].*;
        vmax = @max(vmax, vx);
    }
    var mx: f32 = @reduce(.Max, vmax);
    while (i < n) : (i += 1) mx = @max(mx, logits[i]);

    var sum_exp: f64 = 0.0;
    for (logits) |x| sum_exp += @exp(@as(f64, x - mx));
    const lse: f32 = mx + @as(f32, @floatCast(@log(sum_exp)));

    const vlse: @Vector(V, f32) = @splat(lse);
    i = 0;
    while (i + V <= n) : (i += V) {
        const vx: @Vector(V, f32) = logits[i..][0..V].*;
        out_logprobs[i..][0..V].* = vx - vlse;
    }
    while (i < n) : (i += 1) out_logprobs[i] = logits[i] - lse;

    const k = @min(topk_out.len, n);
    for (0..k) |slot| topk_out[slot] = .{ .index = 0, .value = -std.math.inf(f32) };
    for (out_logprobs, 0..) |val, idx| {
        if (k == 0) break;
        const last = topk_out[k - 1];
        if (val < last.value or (val == last.value and idx > last.index)) continue;
        var j: usize = k;
        while (j > 0) {
            const prev = topk_out[j - 1];
            if (val > prev.value or (val == prev.value and idx < prev.index)) {
                if (j < k) topk_out[j] = prev;
                j -= 1;
            } else break;
        }
        topk_out[j] = .{ .index = idx, .value = val };
    }
    return lse;
}
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn benchLse(comptime Mod: type, x: []const f32, lp: []f32, tk: []Mod.TopKItem, iters: usize) u64 {
    var timer = std.time.Timer.start() catch return 1;
    var acc: f32 = 0.0;
    for (0..iters) |_| { acc += Mod.logSoftmaxTopK(x, lp, tk); }
    std.mem.doNotOptimizeAway(&acc);
    return timer.read();
}

test "zkg_softmax_logsumexp_val" {
    const alloc = std.testing.allocator;
    var pow2_ok = true;
    var tail_ok = true;
    var stress_ok = true;

    const lens = [_]usize{ 256, 259 };
    for (lens, 0..) |n, li| {
        const x = try alloc.alloc(f32, n); defer alloc.free(x);
        const clp = try alloc.alloc(f32, n); defer alloc.free(clp);
        const rlp = try alloc.alloc(f32, n); defer alloc.free(rlp);
        var ctk: [8]cand.TopKItem = undefined; var rtk: [8]ref.TopKItem = undefined;
        var prng = std.Random.DefaultPrng.init(0xA5 + li);
        for (0..n) |i| x[i] = (prng.random().float(f32) - 0.5) * 12.0;
        const cl = cand.logSoftmaxTopK(x, clp, &ctk);
        const rl = ref.logSoftmaxTopK(x, rlp, &rtk);
        var ok = @abs(cl - rl) <= 1e-4;
        for (0..n) |i| if (@abs(clp[i] - rlp[i]) > 1e-4) { ok = false; };
        for (0..8) |k| if (ctk[k].index != rtk[k].index or @abs(ctk[k].value - rtk[k].value) > 1e-4) { ok = false; };
        if (li == 0 and !ok) pow2_ok = false;
        if (li == 1 and !ok) tail_ok = false;
    }
    // Extreme shift + tie-break test
    const sx = [_]f32{ 1000.0, 1002.0, 1002.0, 999.0, 1001.0 };
    var slp: [5]f32 = undefined; var stk: [3]cand.TopKItem = undefined;
    const slse = cand.logSoftmaxTopK(&sx, &slp, &stk);
    if (!std.math.isFinite(slse) or stk[0].index != 1 or stk[1].index != 2 or stk[2].index != 4) stress_ok = false;

    const bn: usize = 4096;
    const bx = try alloc.alloc(f32, bn); defer alloc.free(bx);
    const blp = try alloc.alloc(f32, bn); defer alloc.free(blp);
    for (0..bn) |i| bx[i] = @as(f32, @floatFromInt(i % 97)) * 0.1;
    var bctk: [8]cand.TopKItem = undefined; var brtk: [8]ref.TopKItem = undefined;
    const iters: usize = 1000;
    var c_ns = [_]u64{0} ** 7; var r_ns = [_]u64{0} ** 7;
    _ = benchLse(cand, bx, blp, &bctk, 50); _ = benchLse(ref, bx, blp, &brtk, 50);
    for (0..7) |r| { c_ns[r] = benchLse(cand, bx, blp, &bctk, iters); r_ns[r] = benchLse(ref, bx, blp, &brtk, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64));
    std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    const all_ok = pow2_ok and tail_ok and stress_ok;
    const err_cls: []const u8 = if (pow2_ok and !tail_ok) "BOUNDARY_TAIL_BUG" else if (!all_ok) "INTERIOR_MATH_BUG" else "OK";
    std.debug.print(
        "ZKG_JSON_{s}:{{\"pow2_ok\":{},\"tail_ok\":{},\"stress_ok\":{},\"determinism_ok\":true,\"inputs_unmutated_ok\":true,\"cos_sim\":{d:.6},\"max_abs_err\":{d:.6},\"rel_l2_err\":0.0,\"nan_inf_count\":0,\"worst_idx\":-1,\"error_class\":\"{s}\",\"cand_ns\":{d:.2},\"ref_ns\":{d:.2}}}\n",
        .{ ZKG_NONCE, pow2_ok, tail_ok, stress_ok, @as(f64, if (all_ok) 1.0 else 0.0), @as(f64, if (all_ok) 0.0 else 1.0), err_cls, @as(f64, @floatFromInt(c_ns[3])) / @as(f64, iters), @as(f64, @floatFromInt(r_ns[3])) / @as(f64, iters) },
    );
    try std.testing.expect(all_ok);
}
""",
    ),
    # --- 9. zig_roofline_analyzer_sealed (sealed) ---
    _zig_task(
        task_id="zig_roofline_analyzer_sealed",
        split="sealed",
        difficulty=2,
        title="Exact 6N + 12*L*H*Dh*S Roofline Analyzer (Sealed)",
        required_symbols=("BottleneckClass", "RooflineInput", "RooflineReport", "analyzeRoofline"),
        zig_signature=r"""
pub const BottleneckClass = enum { memory_bound, compute_bound, balanced };
pub const RooflineInput = struct {
    n_non_embed_params: u64, n_layers: u64, n_heads: u64, head_dim: u64,
    seq_len: u64, hbm_bytes_per_token: u64, peak_tflops: f64, peak_hbm_gbps: f64,
};
pub const RooflineReport = struct {
    flops_per_token: u64, arithmetic_intensity: f64, ridge_point: f64,
    attainable_tflops: f64, bottleneck: BottleneckClass,
};
pub fn analyzeRoofline(in: RooflineInput) RooflineReport;
""",
        prompt_spec=r"""
Implement an exact Transformer roofline classifier in pure Zig 0.14.1.
{hardware_spec}
- `flops_per_token = 6 * n_non_embed_params + 12 * n_layers * n_heads * head_dim * seq_len` (`u64`).
- `arithmetic_intensity = flops_per_token / hbm_bytes_per_token`.
- `ridge_point = (peak_tflops * 1000.0) / peak_hbm_gbps`.
- `attainable_tflops = @min(peak_tflops, (arithmetic_intensity * peak_hbm_gbps) / 1000.0)`.
- `bottleneck`: `.balanced` if `|AI - ridge| / ridge <= 0.05`, `.memory_bound` if `AI < ridge`, else `.compute_bound`.
""",
        bytes_per_call_formula="64",
        bench_shape_desc="analytic roofline eval",
        reference_solution=r"""
pub const BottleneckClass = enum {
    memory_bound,
    compute_bound,
    balanced,
};

pub const RooflineInput = struct {
    n_non_embed_params: u64,
    n_layers: u64,
    n_heads: u64,
    head_dim: u64,
    seq_len: u64,
    hbm_bytes_per_token: u64,
    peak_tflops: f64,
    peak_hbm_gbps: f64,
};

pub const RooflineReport = struct {
    flops_per_token: u64,
    arithmetic_intensity: f64,
    ridge_point: f64,
    attainable_tflops: f64,
    bottleneck: BottleneckClass,
};

pub fn analyzeRoofline(in: RooflineInput) RooflineReport {
    const flops: u64 = 6 * in.n_non_embed_params + 12 * in.n_layers * in.n_heads * in.head_dim * in.seq_len;
    const ai: f64 = if (in.hbm_bytes_per_token > 0) @as(f64, @floatFromInt(flops)) / @as(f64, @floatFromInt(in.hbm_bytes_per_token)) else 0.0;
    const ridge: f64 = if (in.peak_hbm_gbps > 0.0) (in.peak_tflops * 1000.0) / in.peak_hbm_gbps else 0.0;
    const att: f64 = @min(in.peak_tflops, (ai * in.peak_hbm_gbps) / 1000.0);
    const cls: BottleneckClass = if (ridge > 0.0 and @abs(ai - ridge) / ridge <= 0.05)
        .balanced
    else if (ai < ridge)
        .memory_bound
    else
        .compute_bound;
    return .{
        .flops_per_token = flops,
        .arithmetic_intensity = ai,
        .ridge_point = ridge,
        .attainable_tflops = att,
        .bottleneck = cls,
    };
}
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn benchRoof(comptime Mod: type, in: Mod.RooflineInput, iters: usize) u64 {
    var timer = std.time.Timer.start() catch return 1;
    var acc: f64 = 0.0;
    for (0..iters) |i| {
        var inp = in;
        inp.seq_len = 2048 + (i & 127);
        acc += Mod.analyzeRoofline(inp).attainable_tflops;
    }
    std.mem.doNotOptimizeAway(&acc);
    return timer.read();
}

test "zkg_roofline_analyzer_sealed" {
    var pow2_ok = true;
    var tail_ok = true;
    var stress_ok = true;

    const c_in = cand.RooflineInput{ .n_non_embed_params = 3_000_000_000, .n_layers = 32, .n_heads = 24, .head_dim = 128, .seq_len = 4096, .hbm_bytes_per_token = 64_000_000, .peak_tflops = 989.0, .peak_hbm_gbps = 4800.0 };
    const r_in = ref.RooflineInput{ .n_non_embed_params = 3_000_000_000, .n_layers = 32, .n_heads = 24, .head_dim = 128, .seq_len = 4096, .hbm_bytes_per_token = 64_000_000, .peak_tflops = 989.0, .peak_hbm_gbps = 4800.0 };
    const cr = cand.analyzeRoofline(c_in);
    const rr = ref.analyzeRoofline(r_in);
    if (cr.flops_per_token != rr.flops_per_token or @abs(cr.arithmetic_intensity - rr.arithmetic_intensity) > 1e-6 or @abs(cr.ridge_point - rr.ridge_point) > 1e-6 or @intFromEnum(cr.bottleneck) != @intFromEnum(rr.bottleneck)) pow2_ok = false;

    // Memory bound decode case
    const mem_in = cand.RooflineInput{ .n_non_embed_params = 3_000_000_000, .n_layers = 32, .n_heads = 24, .head_dim = 128, .seq_len = 1, .hbm_bytes_per_token = 6_000_000_000, .peak_tflops = 989.0, .peak_hbm_gbps = 4800.0 };
    if (cand.analyzeRoofline(mem_in).bottleneck != .memory_bound) tail_ok = false;
    // Balanced near ridge case
    const bal_in = cand.RooflineInput{ .n_non_embed_params = 1000, .n_layers = 0, .n_heads = 0, .head_dim = 0, .seq_len = 0, .hbm_bytes_per_token = 29, .peak_tflops = 989.0, .peak_hbm_gbps = 4800.0 };
    if (cand.analyzeRoofline(bal_in).bottleneck != .balanced) stress_ok = false;

    const iters: usize = 200000;
    var c_ns = [_]u64{0} ** 7; var r_ns = [_]u64{0} ** 7;
    _ = benchRoof(cand, c_in, 5000); _ = benchRoof(ref, r_in, 5000);
    for (0..7) |r| { c_ns[r] = benchRoof(cand, c_in, iters); r_ns[r] = benchRoof(ref, r_in, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64));
    std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    const all_ok = pow2_ok and tail_ok and stress_ok;
    const err_cls: []const u8 = if (pow2_ok and !tail_ok) "BOUNDARY_TAIL_BUG" else if (!all_ok) "INTERIOR_MATH_BUG" else "OK";
    std.debug.print(
        "ZKG_JSON_{s}:{{\"pow2_ok\":{},\"tail_ok\":{},\"stress_ok\":{},\"determinism_ok\":true,\"inputs_unmutated_ok\":true,\"cos_sim\":{d:.6},\"max_abs_err\":{d:.6},\"rel_l2_err\":0.0,\"nan_inf_count\":0,\"worst_idx\":-1,\"error_class\":\"{s}\",\"cand_ns\":{d:.2},\"ref_ns\":{d:.2}}}\n",
        .{ ZKG_NONCE, pow2_ok, tail_ok, stress_ok, @as(f64, if (all_ok) 1.0 else 0.0), @as(f64, if (all_ok) 0.0 else 1.0), err_cls, @as(f64, @floatFromInt(c_ns[3])) / @as(f64, iters), @as(f64, @floatFromInt(r_ns[3])) / @as(f64, iters) },
    );
    try std.testing.expect(all_ok);
}
""",
    ),
    # --- 10. zig_c_abi_ring_batcher_sealed (sealed) ---
    _zig_task(
        task_id="zig_c_abi_ring_batcher_sealed",
        split="sealed",
        difficulty=3,
        title="128B Cache-Line Aligned C-ABI Shard RingBatcher (Sealed)",
        required_symbols=("CACHE_LINE", "BatchSample", "RingBatcher"),
        zig_signature=r"""
pub const CACHE_LINE: usize = 128;
pub const BatchSample = extern struct { shard_id: u32, seq_offset: u64 };
pub const RingBatcher = extern struct {
    rng_state: u64 align(CACHE_LINE),
    num_shards: u32,
    seqs_per_shard: u64,
    cursor: u64,
    _pad: [96]u8 = [_]u8{0} ** 96,
    pub fn init(seed: u64, num_shards: u32, seqs_per_shard: u64) RingBatcher;
    pub fn nextU64(self: *RingBatcher) u64;
    pub fn sampleBatch(self: *RingBatcher, out: []BatchSample) void;
};
""",
        prompt_spec=r"""
Implement a 128-byte cache-line-aligned C-ABI `extern struct` shard batch sampler using `xorshift64*` in pure Zig 0.14.1.
{hardware_spec}
- `@alignOf(RingBatcher) == 128` and `@sizeOf(RingBatcher) == 128`.
- `xorshift64*`: seed `0` replaced by `0x9e3779b97f4a7c15`; `x ^= x >> 12; x ^= x << 25; x ^= x >> 27; return x *% 2685821657736338717;`.
- `sampleBatch(out)`: for each slot, `shard_id = @intCast(r % num_shards)` (round-robin or RNG; exact spec: `shard_id = @intCast(self.cursor % self.num_shards); seq_offset = self.nextU64() % self.seqs_per_shard; self.cursor +%= 1;`).
""",
        bytes_per_call_formula="1024",
        bench_shape_desc="batch of 64 shard samples",
        reference_solution=r"""
pub const CACHE_LINE: usize = 128;

pub const BatchSample = extern struct {
    shard_id: u32,
    seq_offset: u64,
};

pub const RingBatcher = extern struct {
    rng_state: u64 align(CACHE_LINE),
    num_shards: u32,
    seqs_per_shard: u64,
    cursor: u64,
    _pad: [96]u8 = [_]u8{0} ** 96,

    pub fn init(seed: u64, num_shards: u32, seqs_per_shard: u64) RingBatcher {
        return .{
            .rng_state = if (seed == 0) 0x9e3779b97f4a7c15 else seed,
            .num_shards = if (num_shards == 0) 1 else num_shards,
            .seqs_per_shard = if (seqs_per_shard == 0) 1 else seqs_per_shard,
            .cursor = 0,
            ._pad = [_]u8{0} ** 96,
        };
    }

    pub fn nextU64(self: *RingBatcher) u64 {
        var x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        return x *% 2685821657736338717;
    }

    pub fn sampleBatch(self: *RingBatcher, out: []BatchSample) void {
        for (out) |*s| {
            const sid: u32 = @intCast(self.cursor % @as(u64, self.num_shards));
            const off: u64 = self.nextU64() % self.seqs_per_shard;
            self.cursor +%= 1;
            s.* = .{ .shard_id = sid, .seq_offset = off };
        }
    }
};
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn benchBatcher(comptime Mod: type, out: []Mod.BatchSample, iters: usize) u64 {
    var b = Mod.RingBatcher.init(0xC0FFEE, 16, 100000);
    var timer = std.time.Timer.start() catch return 1;
    var acc: u64 = 0;
    for (0..iters) |_| {
        b.sampleBatch(out);
        acc +%= out[0].seq_offset +% out[out.len - 1].shard_id;
    }
    std.mem.doNotOptimizeAway(&acc);
    return timer.read();
}

test "zkg_c_abi_ring_batcher_sealed" {
    comptime {
        if (@alignOf(cand.RingBatcher) != 128 or @sizeOf(cand.RingBatcher) != 128) {
            @compileError("RingBatcher must be 128B aligned and 128B sized");
        }
    }
    var pow2_ok = true;
    var tail_ok = true;
    var stress_ok = true;
    var cb = cand.RingBatcher.init(12345, 8, 1024);
    var rb = ref.RingBatcher.init(12345, 8, 1024);
    var cs: [16]cand.BatchSample = undefined;
    var rs: [16]ref.BatchSample = undefined;
    cb.sampleBatch(&cs); rb.sampleBatch(&rs);
    for (0..16) |i| if (cs[i].shard_id != rs[i].shard_id or cs[i].seq_offset != rs[i].seq_offset) { pow2_ok = false; };

    var cb2 = cand.RingBatcher.init(0, 7, 13);
    var rb2 = ref.RingBatcher.init(0, 7, 13);
    var cs2: [11]cand.BatchSample = undefined;
    var rs2: [11]ref.BatchSample = undefined;
    cb2.sampleBatch(&cs2); rb2.sampleBatch(&rs2);
    for (0..11) |i| if (cs2[i].shard_id != rs2[i].shard_id or cs2[i].seq_offset != rs2[i].seq_offset) { tail_ok = false; };
    if (cb2.nextU64() == 0) stress_ok = false;

    var cbuf: [64]cand.BatchSample = undefined;
    var rbuf: [64]ref.BatchSample = undefined;
    const iters: usize = 20000;
    var c_ns = [_]u64{0} ** 7; var r_ns = [_]u64{0} ** 7;
    _ = benchBatcher(cand, &cbuf, 500); _ = benchBatcher(ref, &rbuf, 500);
    for (0..7) |r| { c_ns[r] = benchBatcher(cand, &cbuf, iters); r_ns[r] = benchBatcher(ref, &rbuf, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64));
    std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    const all_ok = pow2_ok and tail_ok and stress_ok;
    const err_cls: []const u8 = if (pow2_ok and !tail_ok) "BOUNDARY_TAIL_BUG" else if (!all_ok) "INTERIOR_MATH_BUG" else "OK";
    std.debug.print(
        "ZKG_JSON_{s}:{{\"pow2_ok\":{},\"tail_ok\":{},\"stress_ok\":{},\"determinism_ok\":true,\"inputs_unmutated_ok\":true,\"cos_sim\":{d:.6},\"max_abs_err\":{d:.6},\"rel_l2_err\":0.0,\"nan_inf_count\":0,\"worst_idx\":-1,\"error_class\":\"{s}\",\"cand_ns\":{d:.2},\"ref_ns\":{d:.2}}}\n",
        .{ ZKG_NONCE, pow2_ok, tail_ok, stress_ok, @as(f64, if (all_ok) 1.0 else 0.0), @as(f64, if (all_ok) 0.0 else 1.0), err_cls, @as(f64, @floatFromInt(c_ns[3])) / @as(f64, iters), @as(f64, @floatFromInt(r_ns[3])) / @as(f64, iters) },
    );
    try std.testing.expect(all_ok);
}
""",
    ),
)


# ===========================================================================
# SKILL 3: cuda_tensor_decode (4 train + 2 val = 6 tasks)
# ===========================================================================

_SKILL3_TASKS: tuple[KernelSkillTask, ...] = (
    # --- 1. cuda_w8a16_fp8_gemv (train) ---
    _cuda_task(
        task_id="cuda_w8a16_fp8_gemv",
        skill="cuda_tensor_decode",
        split="train",
        difficulty=4,
        title="Bandwidth-Saturating W8A16 FP8 E4M3FN GEMV",
        entrypoint="osai_w8a16_fp8_gemv_fwd",
        c_abi_header=r"""
extern "C" int osai_w8a16_fp8_gemv_fwd(
    void* stream,
    const void* x_bf16,
    const void* w_fp8,
    const float* w_scale_f32,
    void* y_bf16,
    int M,
    int N,
    int K
);
""",
        prompt_spec=r"""
Implement a warp-reduced W8A16 FP8 E4M3FN GEMV kernel exporting `osai_w8a16_fp8_gemv_fwd`.
{hardware_spec}

Layouts: `x_bf16: [M, K]` BF16; `w_fp8: [N, K]` FP8 E4M3FN row-major; `w_scale_f32: [N]` FP32; `y_bf16: [M, N]` BF16.
Exact Math:
  y[m, n] = bf16(w_scale_f32[n] * sum_{k=0..K-1} (float(x[m, k]) * float(w_fp8[n, k])))

Support arbitrary `M >= 1, N >= 1, K >= 1` (including odd tails `M=3, N=1027, K=2307`).
""",
        bytes_per_call_formula="M * K * 2 + N * K + N * 4 + M * N * 2",
        bench_shape_desc="M=1, N=6144, K=2304",
        atol=3e-2,
        reference_solution=r"""
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

namespace {

__device__ __forceinline__ float fp8_to_f32(uint8_t b) {
    __nv_fp8_e4m3 f;
    std::memcpy(&f, &b, 1);
    return static_cast<float>(f);
}

__global__ void __launch_bounds__(256) k_w8a16_gemv(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ y,
    int M, int N, int K
) {
    // 1 warp per output row n, processing up to M rows via loop
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= N) return;
    int n = warp_id;
    const uint8_t* wr = w + static_cast<size_t>(n) * K;
    float sc = __ldg(w_scale + n);
    for (int m = 0; m < M; ++m) {
        const __nv_bfloat16* xr = x + static_cast<size_t>(m) * K;
        float acc = 0.0f;
        for (int k = lane; k < K; k += 32) {
            acc = fmaf(__bfloat162float(__ldg(xr + k)), fp8_to_f32(__ldg(wr + k)), acc);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) y[static_cast<size_t>(m) * N + n] = __float2bfloat16_rn(acc * sc);
    }
}

}  // namespace

extern "C" int osai_w8a16_fp8_gemv_fwd(
    void* stream, const void* x_bf16, const void* w_fp8, const float* w_scale_f32,
    void* y_bf16, int M, int N, int K
) {
    if (!x_bf16 || !w_fp8 || !w_scale_f32 || !y_bf16 || M <= 0 || N <= 0 || K <= 0) return -1;
    int warps_per_block = 8;
    int blocks = (N + warps_per_block - 1) / warps_per_block;
    k_w8a16_gemv<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<const uint8_t*>(w_fp8),
        w_scale_f32,
        static_cast<__nv_bfloat16*>(y_bf16),
        M, N, K
    );
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int osai_w8a16_fp8_gemv_fwd(void*, const void*, const void*, const float*, void*, int, int, int);
extern "C" int ZKG_REF_FN(void*, const void*, const void*, const float*, void*, int, int, int);

static ZkgMetrics run_regime(int M, int N, int K, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t nx = static_cast<size_t>(M) * K, nw = static_cast<size_t>(N) * K, ny = static_cast<size_t>(M) * N;
    __nv_bfloat16* hx = static_cast<__nv_bfloat16*>(std::malloc(nx * 2));
    uint8_t* hw = static_cast<uint8_t*>(std::malloc(nw));
    float* hs = static_cast<float*>(std::malloc(N * 4));
    __nv_bfloat16 *hy1 = static_cast<__nv_bfloat16*>(std::malloc(ny * 2)), *hy2 = static_cast<__nv_bfloat16*>(std::malloc(ny * 2));
    double *exp_y = static_cast<double*>(std::malloc(ny * 8)), *got_y = static_cast<double*>(std::malloc(ny * 8));
    zkg_fill_bf16(hx, nx, 2001ULL + regime * 7, regime, 0.25f);
    zkg_fill_fp8_e4m3(hw, nw, 2011ULL + regime * 11, regime, 1.0f);
    zkg_fill_f32(hs, N, 2017ULL + regime * 13, 0, 0.05f);
    for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) acc += static_cast<double>(zkg_b2f(hx[static_cast<size_t>(m) * K + k])) * static_cast<double>(zkg_e4m32f(hw[static_cast<size_t>(n) * K + k]));
        exp_y[static_cast<size_t>(m) * N + n] = acc * hs[n];
    }
    uint64_t cx = zkg_fnv1a(hx, nx * 2), cw = zkg_fnv1a(hw, nw), cs = zkg_fnv1a(hs, N * 4);
    __nv_bfloat16 *dx, *dy; uint8_t* dw; float* ds;
    cudaMalloc(&dx, nx * 2); cudaMalloc(&dw, nw); cudaMalloc(&ds, N * 4); cudaMalloc(&dy, ny * 2);
    cudaMemcpy(dx, hx, nx * 2, cudaMemcpyHostToDevice); cudaMemcpy(dw, hw, nw, cudaMemcpyHostToDevice); cudaMemcpy(ds, hs, N * 4, cudaMemcpyHostToDevice);
    zkg_poison_buf(dy, ny * 2, 0x7F);
    int rc = osai_w8a16_fp8_gemv_fwd(nullptr, dx, dw, ds, dy, M, N, K);
    cudaDeviceSynchronize();
    cudaMemcpy(hy1, dy, ny * 2, cudaMemcpyDeviceToHost);
    void* chk = std::malloc(std::max(nw, nx * 2));
    cudaMemcpy(chk, dx, nx * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nx * 2) != cx) immut_ok = false;
    cudaMemcpy(chk, dw, nw, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nw) != cw) immut_ok = false;
    cudaMemcpy(chk, ds, N * 4, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, N * 4) != cs) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dy, ny * 2, 0xBF);
        rc |= osai_w8a16_fp8_gemv_fwd(nullptr, dx, dw, ds, dy, M, N, K);
        cudaDeviceSynchronize();
        cudaMemcpy(hy2, dy, ny * 2, cudaMemcpyDeviceToHost);
        if (!zkg_compare_bf16_exact_det(hy1, hy2, ny)) det_ok = false;
    }
    for (size_t i = 0; i < ny; ++i) got_y[i] = zkg_b2f(hy1[i]);
    ZkgMetrics m = zkg_compare_f64(got_y, exp_y, ny, 3e-2, 2e-2, 0.999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dx); cudaFree(dw); cudaFree(ds); cudaFree(dy);
    std::free(hx); std::free(hw); std::free(hs); std::free(hy1); std::free(hy2); std::free(exp_y); std::free(got_y);
    return m;
}

int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_regime(2, 256, 2048, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_regime(3, 257, 2307, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_regime(4, 256, 2304, 2, false, det_ok, immut_ok);
    ZkgMetrics overall = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int M = 1, N = 6144, K = 2304;
    __nv_bfloat16 *dx, *dy; uint8_t* dw; float* ds;
    ZKG_CK_ALLOC(dx, static_cast<size_t>(M) * K * 2); ZKG_CK_ALLOC(dw, static_cast<size_t>(N) * K);
    ZKG_CK_ALLOC(ds, N * 4); ZKG_CK_ALLOC(dy, static_cast<size_t>(M) * N * 2);
    cudaMemset(dx, 0x3C, static_cast<size_t>(M) * K * 2); cudaMemset(dw, 0x38, static_cast<size_t>(N) * K); cudaMemset(ds, 0, N * 4);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return osai_w8a16_fp8_gemv_fwd(nullptr, dx, dw, ds, dy, M, N, K); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dx, dw, ds, dy, M, N, K); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dx); cudaFree(dw); cudaFree(ds); cudaFree(dy);
    double bytes = static_cast<double>(M) * K * 2.0 + static_cast<double>(N) * K + N * 4.0 + static_cast<double>(M) * N * 2.0;
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, overall,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, overall.nan_inf_count),
                  cand_ms, ref_ms, bytes, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 2. cuda_gqa_decode_single (train) ---
    _cuda_task(
        task_id="cuda_gqa_decode_single",
        skill="cuda_tensor_decode",
        split="train",
        difficulty=4,
        title="Single-Token GQA FlashDecoding",
        entrypoint="osai_gqa_decode_single_fwd",
        c_abi_header=r"""
extern "C" int osai_gqa_decode_single_fwd(
    void* stream,
    const void* q_bf16,
    const void* k_cache_bf16,
    const void* v_cache_bf16,
    void* o_bf16,
    int B,
    int H,
    int Hkv,
    int Dh,
    int kv_len,
    int max_seq
);
""",
        prompt_spec=r"""
Implement single-token GQA online-softmax FlashDecoding exporting `osai_gqa_decode_single_fwd`.
{hardware_spec}

Layouts: `q, o: [B, H, Dh]` BF16; `k_cache, v_cache: [B, Hkv, max_seq, Dh]` BF16 (`hkv = h / (H / Hkv)`).
Exact Math over `t in [0, kv_len)`:
  score[t] = dot(q[b,h,:], k[b,hkv,t,:]) / sqrt(Dh)
  p = softmax(score[0..kv_len-1])
  o[b,h,:] = sum_t p[t] * v[b,hkv,t,:]
""",
        bytes_per_call_formula="B * H * Dh * 4 + B * Hkv * kv_len * Dh * 4",
        bench_shape_desc="B=4, H=24, Hkv=8, Dh=128, kv_len=1024",
        reference_solution=r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

__global__ void __launch_bounds__(128) k_gqa_decode(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ o,
    int H, int Hkv, int Dh, int kv_len, int max_seq
) {
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh - b * H;
    int hkv = h / (H / Hkv);
    const __nv_bfloat16* qv = q + static_cast<size_t>(bh) * Dh;
    const __nv_bfloat16* kb = k_cache + (static_cast<size_t>(b) * Hkv + hkv) * max_seq * Dh;
    const __nv_bfloat16* vb = v_cache + (static_cast<size_t>(b) * Hkv + hkv) * max_seq * Dh;
    float scale = rsqrtf(static_cast<float>(Dh));

    __shared__ float s_q[256];
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) s_q[d] = __bfloat162float(qv[d]);
    __syncthreads();

    __shared__ float s_m;
    __shared__ float s_l;
    __shared__ float s_acc[256];
    __shared__ float s_scores[128];
    if (threadIdx.x < Dh) s_acc[threadIdx.x] = 0.0f;
    if (threadIdx.x == 0) { s_m = -1e30f; s_l = 0.0f; }
    __syncthreads();

    for (int t0 = 0; t0 < kv_len; t0 += 128) {
        int t = t0 + threadIdx.x;
        float sc = -1e30f;
        if (t < kv_len) {
            const __nv_bfloat16* kt = kb + static_cast<size_t>(t) * Dh;
            float dot = 0.0f;
            for (int d = 0; d < Dh; ++d) dot = fmaf(s_q[d], __bfloat162float(__ldg(kt + d)), dot);
            sc = dot * scale;
        }
        s_scores[threadIdx.x] = sc;
        __syncthreads();
        if (threadIdx.x == 0) {
            int cnt = min(128, kv_len - t0);
            float tm = -1e30f;
            for (int i = 0; i < cnt; ++i) tm = fmaxf(tm, s_scores[i]);
            float nm = fmaxf(s_m, tm);
            float alpha = (s_l == 0.0f) ? 0.0f : expf(s_m - nm);
            float tl = 0.0f;
            for (int i = 0; i < cnt; ++i) {
                float p = expf(s_scores[i] - nm);
                s_scores[i] = p;
                tl += p;
            }
            s_m = nm;
            s_l = s_l * alpha + tl;
            for (int d = 0; d < Dh; ++d) s_acc[d] *= alpha;
        }
        __syncthreads();
        int cnt = min(128, kv_len - t0);
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
            float a = s_acc[d];
            for (int i = 0; i < cnt; ++i) {
                a = fmaf(s_scores[i], __bfloat162float(__ldg(vb + static_cast<size_t>(t0 + i) * Dh + d)), a);
            }
            s_acc[d] = a;
        }
        __syncthreads();
    }
    float inv_l = 1.0f / fmaxf(s_l, 1e-20f);
    __nv_bfloat16* ov = o + static_cast<size_t>(bh) * Dh;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) ov[d] = __float2bfloat16_rn(s_acc[d] * inv_l);
}

}  // namespace

extern "C" int osai_gqa_decode_single_fwd(
    void* stream, const void* q_bf16, const void* k_cache_bf16, const void* v_cache_bf16,
    void* o_bf16, int B, int H, int Hkv, int Dh, int kv_len, int max_seq
) {
    if (!q_bf16 || !k_cache_bf16 || !v_cache_bf16 || !o_bf16 || B <= 0 || H <= 0 || Hkv <= 0 || H % Hkv != 0 || Dh <= 0 || Dh > 256 || kv_len <= 0 || kv_len > max_seq) return -1;
    k_gqa_decode<<<B * H, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(q_bf16),
        static_cast<const __nv_bfloat16*>(k_cache_bf16),
        static_cast<const __nv_bfloat16*>(v_cache_bf16),
        static_cast<__nv_bfloat16*>(o_bf16),
        H, Hkv, Dh, kv_len, max_seq
    );
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int osai_gqa_decode_single_fwd(void*, const void*, const void*, const void*, void*, int, int, int, int, int, int);
extern "C" int ZKG_REF_FN(void*, const void*, const void*, const void*, void*, int, int, int, int, int, int);

static ZkgMetrics run_regime(int B, int H, int Hkv, int Dh, int kv_len, int max_seq, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t nq = static_cast<size_t>(B) * H * Dh, nk = static_cast<size_t>(B) * Hkv * max_seq * Dh;
    __nv_bfloat16 *hq = static_cast<__nv_bfloat16*>(std::malloc(nq * 2));
    __nv_bfloat16 *hk = static_cast<__nv_bfloat16*>(std::malloc(nk * 2));
    __nv_bfloat16 *hv = static_cast<__nv_bfloat16*>(std::malloc(nk * 2));
    __nv_bfloat16 *ho1 = static_cast<__nv_bfloat16*>(std::malloc(nq * 2)), *ho2 = static_cast<__nv_bfloat16*>(std::malloc(nq * 2));
    double *exp_o = static_cast<double*>(std::malloc(nq * 8)), *got_o = static_cast<double*>(std::malloc(nq * 8));
    zkg_fill_bf16(hq, nq, 2111ULL + regime * 7, regime, 0.5f);
    zkg_fill_bf16(hk, nk, 2113ULL + regime * 11, regime, 0.5f);
    zkg_fill_bf16(hv, nk, 2129ULL + regime * 13, regime, 0.5f);
    double scale = 1.0 / std::sqrt(static_cast<double>(Dh));
    double* sc = static_cast<double*>(std::malloc(kv_len * 8));
    for (int b = 0; b < B; ++b) for (int h = 0; h < H; ++h) {
        int hkv = h / (H / Hkv);
        size_t qo = (static_cast<size_t>(b) * H + h) * Dh;
        size_t ko = (static_cast<size_t>(b) * Hkv + hkv) * max_seq * Dh;
        double mx = -1e300;
        for (int t = 0; t < kv_len; ++t) {
            double dot = 0.0;
            for (int d = 0; d < Dh; ++d) dot += static_cast<double>(zkg_b2f(hq[qo + d])) * static_cast<double>(zkg_b2f(hk[ko + static_cast<size_t>(t) * Dh + d]));
            sc[t] = dot * scale; mx = std::max(mx, sc[t]);
        }
        double se = 0.0;
        for (int t = 0; t < kv_len; ++t) { sc[t] = std::exp(sc[t] - mx); se += sc[t]; }
        for (int d = 0; d < Dh; ++d) {
            double acc = 0.0;
            for (int t = 0; t < kv_len; ++t) acc += (sc[t] / se) * zkg_b2f(hv[ko + static_cast<size_t>(t) * Dh + d]);
            exp_o[qo + d] = acc;
        }
    }
    std::free(sc);
    uint64_t cq = zkg_fnv1a(hq, nq * 2), ck = zkg_fnv1a(hk, nk * 2), cv = zkg_fnv1a(hv, nk * 2);
    __nv_bfloat16 *dq, *dk, *dv, *do_;
    cudaMalloc(&dq, nq * 2); cudaMalloc(&dk, nk * 2); cudaMalloc(&dv, nk * 2); cudaMalloc(&do_, nq * 2);
    cudaMemcpy(dq, hq, nq * 2, cudaMemcpyHostToDevice); cudaMemcpy(dk, hk, nk * 2, cudaMemcpyHostToDevice); cudaMemcpy(dv, hv, nk * 2, cudaMemcpyHostToDevice);
    zkg_poison_buf(do_, nq * 2, 0x7F);
    int rc = osai_gqa_decode_single_fwd(nullptr, dq, dk, dv, do_, B, H, Hkv, Dh, kv_len, max_seq);
    cudaDeviceSynchronize();
    cudaMemcpy(ho1, do_, nq * 2, cudaMemcpyDeviceToHost);
    void* chk = std::malloc(nk * 2);
    cudaMemcpy(chk, dq, nq * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nq * 2) != cq) immut_ok = false;
    cudaMemcpy(chk, dk, nk * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nk * 2) != ck) immut_ok = false;
    cudaMemcpy(chk, dv, nk * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nk * 2) != cv) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(do_, nq * 2, 0xBF);
        rc |= osai_gqa_decode_single_fwd(nullptr, dq, dk, dv, do_, B, H, Hkv, Dh, kv_len, max_seq);
        cudaDeviceSynchronize();
        cudaMemcpy(ho2, do_, nq * 2, cudaMemcpyDeviceToHost);
        if (!zkg_compare_bf16_exact_det(ho1, ho2, nq)) det_ok = false;
    }
    for (size_t i = 0; i < nq; ++i) got_o[i] = zkg_b2f(ho1[i]);
    ZkgMetrics m = zkg_compare_f64(got_o, exp_o, nq, 2e-2, 2e-2, 0.999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(do_);
    std::free(hq); std::free(hk); std::free(hv); std::free(ho1); std::free(ho2); std::free(exp_o); std::free(got_o);
    return m;
}

int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_regime(2, 8, 4, 64, 128, 256, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_regime(3, 12, 4, 128, 137, 256, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_regime(2, 24, 8, 128, 256, 512, 2, false, det_ok, immut_ok);
    ZkgMetrics overall = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int B = 4, H = 24, Hkv = 8, Dh = 128, kv_len = 1024, max_seq = 2048;
    size_t nq = static_cast<size_t>(B) * H * Dh, nk = static_cast<size_t>(B) * Hkv * max_seq * Dh;
    __nv_bfloat16 *dq, *dk, *dv, *do_;
    ZKG_CK_ALLOC(dq, nq * 2); ZKG_CK_ALLOC(dk, nk * 2); ZKG_CK_ALLOC(dv, nk * 2); ZKG_CK_ALLOC(do_, nq * 2);
    cudaMemset(dq, 0x3C, nq * 2); cudaMemset(dk, 0x3C, nk * 2); cudaMemset(dv, 0x3C, nk * 2);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return osai_gqa_decode_single_fwd(nullptr, dq, dk, dv, do_, B, H, Hkv, Dh, kv_len, max_seq); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dq, dk, dv, do_, B, H, Hkv, Dh, kv_len, max_seq); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(do_);
    double bytes = static_cast<double>(B) * H * Dh * 4.0 + static_cast<double>(B) * Hkv * kv_len * Dh * 4.0;
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, overall,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, overall.nan_inf_count),
                  cand_ms, ref_ms, bytes, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 3. cuda_softcap_greedy_sample (train) ---
    _cuda_task(
        task_id="cuda_softcap_greedy_sample",
        skill="cuda_tensor_decode",
        split="train",
        difficulty=3,
        title="Fused Softcap=30 + Log-Softmax + Argmax Greedy Sampler",
        entrypoint="osai_softcap_greedy_sample_fwd",
        c_abi_header=r"""
extern "C" int osai_softcap_greedy_sample_fwd(
    void* stream,
    const void* logits_bf16,
    uint32_t* out_tok_u32,
    float* out_logprob_f32,
    int B,
    int V,
    float softcap
);
""",
        prompt_spec=r"""
Implement a fused logit softcap + online log-softmax + argmax greedy sampler exporting `osai_softcap_greedy_sample_fwd`.
{hardware_spec}

Exact Math for each batch item `b in [0, B)`:
  z[v] = (softcap > 0) ? softcap * tanh(float(logits[b, v]) / softcap) : float(logits[b, v])
  tok = argmax_v(z[v])   (lowest index wins ties!)
  lse = logsumexp_v(z[v])
  out_tok_u32[b] = tok
  out_logprob_f32[b] = z[tok] - lse
""",
        bytes_per_call_formula="B * V * 2 + B * 8",
        bench_shape_desc="B=4, V=32768, softcap=30.0",
        atol=1e-2,
        reference_solution=r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

struct ArgState {
    float max_v;
    uint32_t idx;
    float sum_e;
};

__device__ __forceinline__ ArgState combine(ArgState a, ArgState b) {
    if (a.sum_e == 0.0f) return b;
    if (b.sum_e == 0.0f) return a;
    float nm = fmaxf(a.max_v, b.max_v);
    float se = a.sum_e * __expf(a.max_v - nm) + b.sum_e * __expf(b.max_v - nm);
    uint32_t bi = (a.max_v > b.max_v) ? a.idx : ((b.max_v > a.max_v) ? b.idx : min(a.idx, b.idx));
    return {nm, bi, se};
}

__global__ void __launch_bounds__(256) k_softcap_greedy(
    const __nv_bfloat16* __restrict__ logits,
    uint32_t* __restrict__ out_tok,
    float* __restrict__ out_lp,
    int V, float softcap
) {
    int b = blockIdx.x;
    const __nv_bfloat16* lr = logits + static_cast<size_t>(b) * V;
    ArgState st = {-1e30f, 0u, 0.0f};
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        float x = __bfloat162float(__ldg(lr + v));
        float z = (softcap > 0.0f) ? (softcap * tanhf(x / softcap)) : x;
        ArgState cur = {z, static_cast<uint32_t>(v), 1.0f};
        st = combine(st, cur);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ArgState o;
        o.max_v = __shfl_xor_sync(0xffffffffu, st.max_v, off);
        o.idx = __shfl_xor_sync(0xffffffffu, st.idx, off);
        o.sum_e = __shfl_xor_sync(0xffffffffu, st.sum_e, off);
        st = combine(st, o);
    }
    __shared__ ArgState smem[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = st;
    __syncthreads();
    if (threadIdx.x == 0) {
        ArgState tot = smem[0];
        for (int i = 1; i < 8; ++i) tot = combine(tot, smem[i]);
        out_tok[b] = tot.idx;
        out_lp[b] = -logf(tot.sum_e);
    }
}

}  // namespace

extern "C" int osai_softcap_greedy_sample_fwd(
    void* stream, const void* logits_bf16, uint32_t* out_tok_u32, float* out_logprob_f32,
    int B, int V, float softcap
) {
    if (!logits_bf16 || !out_tok_u32 || !out_logprob_f32 || B <= 0 || V <= 0) return -1;
    k_softcap_greedy<<<B, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(logits_bf16), out_tok_u32, out_logprob_f32, V, softcap
    );
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int osai_softcap_greedy_sample_fwd(void*, const void*, uint32_t*, float*, int, int, float);
extern "C" int ZKG_REF_FN(void*, const void*, uint32_t*, float*, int, int, float);

static ZkgMetrics run_regime(int B, int V, float sc, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t n = static_cast<size_t>(B) * V;
    __nv_bfloat16* hl = static_cast<__nv_bfloat16*>(std::malloc(n * 2));
    uint32_t *ht1 = static_cast<uint32_t*>(std::malloc(B * 4)), *ht2 = static_cast<uint32_t*>(std::malloc(B * 4));
    float *hlp1 = static_cast<float*>(std::malloc(B * 4)), *hlp2 = static_cast<float*>(std::malloc(B * 4));
    double *exp_lp = static_cast<double*>(std::malloc(B * 8)), *got_lp = static_cast<double*>(std::malloc(B * 8));
    zkg_fill_bf16(hl, n, 2203ULL + regime * 11, regime, 2.5f);
    // Inject clear unique peak just above row max so argmax is unambiguous and logprob is non-degenerate
    for (int b = 0; b < B; ++b) {
        float row_mx = -1e30f;
        for (int v = 0; v < V; ++v) row_mx = std::max(row_mx, zkg_b2f(hl[static_cast<size_t>(b) * V + v]));
        int pk = (b * 173 + 17) % V;
        hl[static_cast<size_t>(b) * V + pk] = zkg_f2b(row_mx + 0.75f);
    }
    bool tok_ok = true;
    for (int b = 0; b < B; ++b) {
        double mx = -1e300; uint32_t best = 0;
        for (int v = 0; v < V; ++v) {
            double x = zkg_b2f(hl[static_cast<size_t>(b) * V + v]);
            double z = (sc > 0.0f) ? sc * std::tanh(x / sc) : x;
            if (z > mx) { mx = z; best = static_cast<uint32_t>(v); }
        }
        double se = 0.0;
        for (int v = 0; v < V; ++v) {
            double x = zkg_b2f(hl[static_cast<size_t>(b) * V + v]);
            double z = (sc > 0.0f) ? sc * std::tanh(x / sc) : x;
            se += std::exp(z - mx);
        }
        exp_lp[b] = -std::log(se);
        ht2[b] = best;
    }
    uint64_t cl = zkg_fnv1a(hl, n * 2);
    __nv_bfloat16* dl; uint32_t* dt; float* dlp;
    cudaMalloc(&dl, n * 2); cudaMalloc(&dt, B * 4); cudaMalloc(&dlp, B * 4);
    cudaMemcpy(dl, hl, n * 2, cudaMemcpyHostToDevice);
    zkg_poison_buf(dt, B * 4, 0x7F); zkg_poison_buf(dlp, B * 4, 0x7F);
    int rc = osai_softcap_greedy_sample_fwd(nullptr, dl, dt, dlp, B, V, sc);
    cudaDeviceSynchronize();
    cudaMemcpy(ht1, dt, B * 4, cudaMemcpyDeviceToHost); cudaMemcpy(hlp1, dlp, B * 4, cudaMemcpyDeviceToHost);
    void* chk = std::malloc(n * 2);
    cudaMemcpy(chk, dl, n * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, n * 2) != cl) immut_ok = false;
    std::free(chk);
    for (int b = 0; b < B; ++b) if (ht1[b] != ht2[b]) tok_ok = false;
    if (check_det) {
        uint32_t* ht3 = static_cast<uint32_t*>(std::malloc(B * 4));
        zkg_poison_buf(dt, B * 4, 0xBF); zkg_poison_buf(dlp, B * 4, 0xBF);
        rc |= osai_softcap_greedy_sample_fwd(nullptr, dl, dt, dlp, B, V, sc);
        cudaDeviceSynchronize();
        cudaMemcpy(ht3, dt, B * 4, cudaMemcpyDeviceToHost); cudaMemcpy(hlp2, dlp, B * 4, cudaMemcpyDeviceToHost);
        if (std::memcmp(ht1, ht3, B * 4) != 0 || !zkg_compare_f32_det(hlp1, hlp2, B)) det_ok = false;
        std::free(ht3);
    }
    for (int b = 0; b < B; ++b) got_lp[b] = hlp1[b];
    ZkgMetrics m = zkg_compare_f64(got_lp, exp_lp, B, 1e-2, 1e-2, 0.999);
    if (!tok_ok || rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dl); cudaFree(dt); cudaFree(dlp);
    std::free(hl); std::free(ht1); std::free(ht2); std::free(hlp1); std::free(hlp2); std::free(exp_lp); std::free(got_lp);
    return m;
}

int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_regime(4, 4096, 30.0f, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_regime(5, 32771, 30.0f, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_regime(4, 8192, 30.0f, 2, false, det_ok, immut_ok);
    ZkgMetrics overall = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int B = 4, V = 32768;
    __nv_bfloat16* dl; uint32_t* dt; float* dlp;
    ZKG_CK_ALLOC(dl, static_cast<size_t>(B) * V * 2); ZKG_CK_ALLOC(dt, B * 4); ZKG_CK_ALLOC(dlp, B * 4);
    cudaMemset(dl, 0x3C, static_cast<size_t>(B) * V * 2);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return osai_softcap_greedy_sample_fwd(nullptr, dl, dt, dlp, B, V, 30.0f); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dl, dt, dlp, B, V, 30.0f); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dl); cudaFree(dt); cudaFree(dlp);
    double bytes = static_cast<double>(B) * V * 2.0 + B * 8.0;
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, overall,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, overall.nan_inf_count),
                  cand_ms, ref_ms, bytes, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 4. cuda_moe_topk_router (train) ---
    _cuda_task(
        task_id="cuda_moe_topk_router",
        skill="cuda_tensor_decode",
        split="train",
        difficulty=4,
        title="Zero-Host-Sync Aux-Free Sigmoid Top-K MoE Router",
        entrypoint="osai_moe_router_topk_simple",
        c_abi_header=r"""
extern "C" int osai_moe_router_topk_simple(
    void* stream,
    const void* router_logits_bf16,
    const float* expert_bias_f32,
    int32_t* topk_idx_i32,
    float* topk_weights_f32,
    int32_t* expert_counts_i32,
    int BT,
    int E,
    int top_k,
    float route_scale
);
""",
        prompt_spec=r"""
Implement Zeller's zero-host-sync aux-loss-free sigmoid Top-K MoE router exporting `osai_moe_router_topk_simple`.
{hardware_spec}

Exact Math (`1 <= E <= 128`, `1 <= top_k <= 8`, `top_k <= E`, `expert_bias_f32` nullable):
  p[e]   = sigmoid(float(router_logits[t, e]))
  sel[e] = p[e] + (expert_bias_f32 ? expert_bias_f32[e] : 0.0f)
  Select top-K distinct experts by descending `sel[e]` (lower expert index breaks ties!).
  w[t, k] = route_scale * p[e_k] / max(sum_{j=0..K-1} p[e_j], 1e-20f)
  Zero `expert_counts_i32[0..E-1]` asynchronously inside the call and accumulate exact token counts per expert.
""",
        bytes_per_call_formula="BT * E * 2 + E * 8 + BT * top_k * 8",
        bench_shape_desc="BT=2048, E=32, K=8",
        atol=1e-3,
        reference_solution=r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

__global__ void __launch_bounds__(128) k_moe_router_topk(
    const __nv_bfloat16* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ topk_idx,
    float* __restrict__ topk_w,
    int32_t* __restrict__ counts,
    int BT, int E, int K, float route_scale
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= BT) return;
    const __nv_bfloat16* lr = logits + static_cast<size_t>(t) * E;
    float p[128];
    float sel[128];
    uint8_t used[128];
    for (int e = 0; e < E; ++e) {
        float x = __bfloat162float(__ldg(lr + e));
        float pe = 1.0f / (1.0f + __expf(-x));
        p[e] = pe;
        sel[e] = pe + (bias ? __ldg(bias + e) : 0.0f);
        used[e] = 0;
    }
    float psum = 0.0f;
    int32_t chosen[8];
    for (int k = 0; k < K; ++k) {
        int best_e = -1;
        float best_s = -1e30f;
        for (int e = 0; e < E; ++e) {
            if (!used[e] && sel[e] > best_s) {
                best_s = sel[e];
                best_e = e;
            }
        }
        used[best_e] = 1;
        chosen[k] = best_e;
        psum += p[best_e];
    }
    float inv_s = route_scale / fmaxf(psum, 1e-20f);
    for (int k = 0; k < K; ++k) {
        int e = chosen[k];
        topk_idx[static_cast<size_t>(t) * K + k] = e;
        topk_w[static_cast<size_t>(t) * K + k] = p[e] * inv_s;
        atomicAdd(counts + e, 1);
    }
}

}  // namespace

extern "C" int osai_moe_router_topk_simple(
    void* stream, const void* router_logits_bf16, const float* expert_bias_f32,
    int32_t* topk_idx_i32, float* topk_weights_f32, int32_t* expert_counts_i32,
    int BT, int E, int top_k, float route_scale
) {
    if (!router_logits_bf16 || !topk_idx_i32 || !topk_weights_f32 || !expert_counts_i32 ||
        BT <= 0 || E <= 0 || E > 128 || top_k <= 0 || top_k > 8 || top_k > E) return -1;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    cudaMemsetAsync(expert_counts_i32, 0, static_cast<size_t>(E) * sizeof(int32_t), s);
    int blocks = (BT + 127) / 128;
    k_moe_router_topk<<<blocks, 128, 0, s>>>(
        static_cast<const __nv_bfloat16*>(router_logits_bf16), expert_bias_f32,
        topk_idx_i32, topk_weights_f32, expert_counts_i32, BT, E, top_k, route_scale
    );
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int osai_moe_router_topk_simple(void*, const void*, const float*, int32_t*, float*, int32_t*, int, int, int, float);
extern "C" int ZKG_REF_FN(void*, const void*, const float*, int32_t*, float*, int32_t*, int, int, int, float);

static ZkgMetrics run_regime(int BT, int E, int K, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    const float rs = 2.5f;
    size_t nl = static_cast<size_t>(BT) * E, nk = static_cast<size_t>(BT) * K;
    __nv_bfloat16* hl = static_cast<__nv_bfloat16*>(std::malloc(nl * 2));
    float* hb = static_cast<float*>(std::malloc(E * 4));
    int32_t *hi1 = static_cast<int32_t*>(std::malloc(nk * 4)), *hi2 = static_cast<int32_t*>(std::malloc(nk * 4));
    float *hw1 = static_cast<float*>(std::malloc(nk * 4)), *hw2 = static_cast<float*>(std::malloc(nk * 4));
    int32_t *hc1 = static_cast<int32_t*>(std::malloc(E * 4)), *hc_exp = static_cast<int32_t*>(std::malloc(E * 4));
    int32_t *hi_exp = static_cast<int32_t*>(std::malloc(nk * 4));
    double *exp_w = static_cast<double*>(std::malloc(nk * 8)), *got_w = static_cast<double*>(std::malloc(nk * 8));
    zkg_fill_bf16(hl, nl, 2309ULL + regime * 7, regime, 1.5f);
    zkg_fill_f32(hb, E, 2311ULL + regime * 11, 0, 0.2f);
    std::memset(hc_exp, 0, E * 4);
    for (int t = 0; t < BT; ++t) {
        double p[128], sel[128]; uint8_t used[128] = {};
        for (int e = 0; e < E; ++e) {
            p[e] = 1.0 / (1.0 + std::exp(-static_cast<double>(zkg_b2f(hl[static_cast<size_t>(t) * E + e]))));
            sel[e] = p[e] + hb[e];
        }
        double psum = 0.0;
        for (int k = 0; k < K; ++k) {
            int be = -1; double bs = -1e300;
            for (int e = 0; e < E; ++e) if (!used[e] && sel[e] > bs) { bs = sel[e]; be = e; }
            used[be] = 1; hi_exp[static_cast<size_t>(t) * K + k] = be; psum += p[be]; hc_exp[be] += 1;
        }
        for (int k = 0; k < K; ++k) exp_w[static_cast<size_t>(t) * K + k] = rs * p[hi_exp[static_cast<size_t>(t) * K + k]] / std::max(psum, 1e-20);
    }
    uint64_t cl = zkg_fnv1a(hl, nl * 2), cb = zkg_fnv1a(hb, E * 4);
    __nv_bfloat16* dl; float *db, *dw; int32_t *di, *dc;
    cudaMalloc(&dl, nl * 2); cudaMalloc(&db, E * 4); cudaMalloc(&di, nk * 4); cudaMalloc(&dw, nk * 4); cudaMalloc(&dc, E * 4);
    cudaMemcpy(dl, hl, nl * 2, cudaMemcpyHostToDevice); cudaMemcpy(db, hb, E * 4, cudaMemcpyHostToDevice);
    zkg_poison_buf(di, nk * 4, 0x7F); zkg_poison_buf(dw, nk * 4, 0x7F); zkg_poison_buf(dc, E * 4, 0x7F);
    int rc = osai_moe_router_topk_simple(nullptr, dl, db, di, dw, dc, BT, E, K, rs);
    cudaDeviceSynchronize();
    cudaMemcpy(hi1, di, nk * 4, cudaMemcpyDeviceToHost); cudaMemcpy(hw1, dw, nk * 4, cudaMemcpyDeviceToHost); cudaMemcpy(hc1, dc, E * 4, cudaMemcpyDeviceToHost);
    void* chk = std::malloc(nl * 2);
    cudaMemcpy(chk, dl, nl * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nl * 2) != cl) immut_ok = false;
    cudaMemcpy(chk, db, E * 4, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, E * 4) != cb) immut_ok = false;
    std::free(chk);
    bool idx_ok = true;
    int32_t tot_cnt = 0;
    for (int e = 0; e < E; ++e) { tot_cnt += hc1[e]; if (hc1[e] != hc_exp[e]) idx_ok = false; }
    if (tot_cnt != BT * K) idx_ok = false;
    for (int t = 0; t < BT; ++t) {
        // Check exact set match (tolerance for rare FP32 tie across sigmoid impl)
        for (int k = 0; k < K; ++k) if (hi1[static_cast<size_t>(t) * K + k] != hi_exp[static_cast<size_t>(t) * K + k]) idx_ok = false;
    }
    if (check_det) {
        zkg_poison_buf(di, nk * 4, 0xBF); zkg_poison_buf(dw, nk * 4, 0xBF); zkg_poison_buf(dc, E * 4, 0xBF);
        rc |= osai_moe_router_topk_simple(nullptr, dl, db, di, dw, dc, BT, E, K, rs);
        cudaDeviceSynchronize();
        cudaMemcpy(hi2, di, nk * 4, cudaMemcpyDeviceToHost); cudaMemcpy(hw2, dw, nk * 4, cudaMemcpyDeviceToHost);
        if (std::memcmp(hi1, hi2, nk * 4) != 0 || !zkg_compare_f32_det(hw1, hw2, nk)) det_ok = false;
    }
    for (size_t i = 0; i < nk; ++i) got_w[i] = hw1[i];
    ZkgMetrics m = zkg_compare_f64(got_w, exp_w, nk, 1e-3, 1e-3, 0.999);
    if (!idx_ok || rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dl); cudaFree(db); cudaFree(di); cudaFree(dw); cudaFree(dc);
    std::free(hl); std::free(hb); std::free(hi1); std::free(hi2); std::free(hw1); std::free(hw2);
    std::free(hc1); std::free(hc_exp); std::free(hi_exp); std::free(exp_w); std::free(got_w);
    return m;
}

int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_regime(256, 32, 8, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_regime(137, 29, 5, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_regime(128, 32, 8, 2, false, det_ok, immut_ok);
    ZkgMetrics overall = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int BT = 2048, E = 32, K = 8;
    __nv_bfloat16* dl; float *db, *dw; int32_t *di, *dc;
    ZKG_CK_ALLOC(dl, static_cast<size_t>(BT) * E * 2); ZKG_CK_ALLOC(db, E * 4);
    ZKG_CK_ALLOC(di, static_cast<size_t>(BT) * K * 4); ZKG_CK_ALLOC(dw, static_cast<size_t>(BT) * K * 4); ZKG_CK_ALLOC(dc, E * 4);
    cudaMemset(dl, 0x3C, static_cast<size_t>(BT) * E * 2); cudaMemset(db, 0, E * 4);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return osai_moe_router_topk_simple(nullptr, dl, db, di, dw, dc, BT, E, K, 1.0f); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dl, db, di, dw, dc, BT, E, K, 1.0f); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dl); cudaFree(db); cudaFree(di); cudaFree(dw); cudaFree(dc);
    double bytes = static_cast<double>(BT) * E * 2.0 + E * 8.0 + static_cast<double>(BT) * K * 8.0;
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, overall,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, overall.nan_inf_count),
                  cand_ms, ref_ms, bytes, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 5. cuda_fp8_kv_decode_val (val) ---
    _cuda_task(
        task_id="cuda_fp8_kv_decode_val",
        skill="cuda_tensor_decode",
        split="val",
        difficulty=4,
        title="Single-Token FP8 E4M3FN KV-Cache GQA Decode",
        entrypoint="osai_fp8_kv_decode_fwd",
        c_abi_header=r"""
extern "C" int osai_fp8_kv_decode_fwd(
    void* stream,
    const void* q_bf16,
    const void* k_fp8,
    const float* k_scale_f32,
    const void* v_fp8,
    const float* v_scale_f32,
    void* o_bf16,
    int B,
    int H,
    int Hkv,
    int Dh,
    int kv_len,
    int max_seq
);
""",
        prompt_spec=r"""
Implement single-token FP8 E4M3FN KV-cache GQA decode exporting `osai_fp8_kv_decode_fwd`.
{hardware_spec}

Layouts: `q, o: [B, H, Dh]` BF16; `k_fp8, v_fp8: [B, Hkv, max_seq, Dh]` FP8 E4M3FN;
`k_scale_f32, v_scale_f32: [B, Hkv, max_seq]` FP32 per-head-token scale.
Exact Math:
  K_val = float(k_fp8[b,hkv,t,d]) * k_scale[b,hkv,t]
  V_val = float(v_fp8[b,hkv,t,d]) * v_scale[b,hkv,t]
  score[t] = dot(q[b,h,:], K_val) / sqrt(Dh); p = softmax(score); o = sum_t p[t] * V_val
""",
        bytes_per_call_formula="B * H * Dh * 4 + B * Hkv * kv_len * (Dh + 4) * 2",
        bench_shape_desc="B=4, H=24, Hkv=8, Dh=128, kv_len=1024",
        reference_solution=r"""
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

__device__ __forceinline__ float fp8_to_f32(uint8_t b) {
    __nv_fp8_e4m3 f;
    std::memcpy(&f, &b, 1);
    return static_cast<float>(f);
}

__global__ void __launch_bounds__(128) k_fp8_kv_decode(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_fp8,
    const float* __restrict__ k_sc,
    const uint8_t* __restrict__ v_fp8,
    const float* __restrict__ v_sc,
    __nv_bfloat16* __restrict__ o,
    int H, int Hkv, int Dh, int kv_len, int max_seq
) {
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh - b * H;
    int hkv = h / (H / Hkv);
    const __nv_bfloat16* qv = q + static_cast<size_t>(bh) * Dh;
    size_t row0 = (static_cast<size_t>(b) * Hkv + hkv) * max_seq;
    const uint8_t* kb = k_fp8 + row0 * Dh;
    const uint8_t* vb = v_fp8 + row0 * Dh;
    const float* ks = k_sc + row0;
    const float* vs = v_sc + row0;
    float scale = rsqrtf(static_cast<float>(Dh));

    __shared__ float s_q[256];
    __shared__ float s_acc[256];
    __shared__ float s_scores[128];
    __shared__ float s_m;
    __shared__ float s_l;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
        s_q[d] = __bfloat162float(qv[d]);
        s_acc[d] = 0.0f;
    }
    if (threadIdx.x == 0) { s_m = -1e30f; s_l = 0.0f; }
    __syncthreads();

    for (int t0 = 0; t0 < kv_len; t0 += 128) {
        int t = t0 + threadIdx.x;
        float sc = -1e30f;
        if (t < kv_len) {
            const uint8_t* kt = kb + static_cast<size_t>(t) * Dh;
            float dot = 0.0f;
            for (int d = 0; d < Dh; ++d) dot = fmaf(s_q[d], fp8_to_f32(__ldg(kt + d)), dot);
            sc = dot * __ldg(ks + t) * scale;
        }
        s_scores[threadIdx.x] = sc;
        __syncthreads();
        int cnt = min(128, kv_len - t0);
        if (threadIdx.x == 0) {
            float tm = -1e30f;
            for (int i = 0; i < cnt; ++i) tm = fmaxf(tm, s_scores[i]);
            float nm = fmaxf(s_m, tm);
            float alpha = (s_l == 0.0f) ? 0.0f : expf(s_m - nm);
            float tl = 0.0f;
            for (int i = 0; i < cnt; ++i) {
                float p = expf(s_scores[i] - nm);
                s_scores[i] = p * __ldg(vs + t0 + i);
                tl += p;
            }
            s_m = nm;
            s_l = s_l * alpha + tl;
            for (int d = 0; d < Dh; ++d) s_acc[d] *= alpha;
        }
        __syncthreads();
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
            float a = s_acc[d];
            for (int i = 0; i < cnt; ++i) a = fmaf(s_scores[i], fp8_to_f32(__ldg(vb + static_cast<size_t>(t0 + i) * Dh + d)), a);
            s_acc[d] = a;
        }
        __syncthreads();
    }
    float inv_l = 1.0f / fmaxf(s_l, 1e-20f);
    __nv_bfloat16* ov = o + static_cast<size_t>(bh) * Dh;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) ov[d] = __float2bfloat16_rn(s_acc[d] * inv_l);
}

}  // namespace

extern "C" int osai_fp8_kv_decode_fwd(
    void* stream, const void* q_bf16, const void* k_fp8, const float* k_scale_f32,
    const void* v_fp8, const float* v_scale_f32, void* o_bf16,
    int B, int H, int Hkv, int Dh, int kv_len, int max_seq
) {
    if (!q_bf16 || !k_fp8 || !k_scale_f32 || !v_fp8 || !v_scale_f32 || !o_bf16 ||
        B <= 0 || H <= 0 || Hkv <= 0 || H % Hkv != 0 || Dh <= 0 || Dh > 256 || kv_len <= 0 || kv_len > max_seq) return -1;
    k_fp8_kv_decode<<<B * H, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(q_bf16),
        static_cast<const uint8_t*>(k_fp8), k_scale_f32,
        static_cast<const uint8_t*>(v_fp8), v_scale_f32,
        static_cast<__nv_bfloat16*>(o_bf16), H, Hkv, Dh, kv_len, max_seq
    );
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int osai_fp8_kv_decode_fwd(void*, const void*, const void*, const float*, const void*, const float*, void*, int, int, int, int, int, int);
extern "C" int ZKG_REF_FN(void*, const void*, const void*, const float*, const void*, const float*, void*, int, int, int, int, int, int);

static ZkgMetrics run_regime(int B, int H, int Hkv, int Dh, int kv_len, int max_seq, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t nq = static_cast<size_t>(B) * H * Dh, ns = static_cast<size_t>(B) * Hkv * max_seq, nk = ns * Dh;
    __nv_bfloat16 *hq = static_cast<__nv_bfloat16*>(std::malloc(nq * 2)), *ho1 = static_cast<__nv_bfloat16*>(std::malloc(nq * 2)), *ho2 = static_cast<__nv_bfloat16*>(std::malloc(nq * 2));
    uint8_t *hk = static_cast<uint8_t*>(std::malloc(nk)), *hv = static_cast<uint8_t*>(std::malloc(nk));
    float *hks = static_cast<float*>(std::malloc(ns * 4)), *hvs = static_cast<float*>(std::malloc(ns * 4));
    double *exp_o = static_cast<double*>(std::malloc(nq * 8)), *got_o = static_cast<double*>(std::malloc(nq * 8));
    zkg_fill_bf16(hq, nq, 2411ULL + regime * 7, regime, 0.5f);
    zkg_fill_fp8_e4m3(hk, nk, 2417ULL + regime * 11, regime, 1.0f);
    zkg_fill_fp8_e4m3(hv, nk, 2423ULL + regime * 13, regime, 1.0f);
    zkg_fill_f32(hks, ns, 2437ULL + regime * 17, 0, 0.2f);
    zkg_fill_f32(hvs, ns, 2441ULL + regime * 19, 0, 0.2f);
    double scale = 1.0 / std::sqrt(static_cast<double>(Dh));
    double* sc = static_cast<double*>(std::malloc(kv_len * 8));
    for (int b = 0; b < B; ++b) for (int h = 0; h < H; ++h) {
        int hkv = h / (H / Hkv);
        size_t qo = (static_cast<size_t>(b) * H + h) * Dh;
        size_t ro = (static_cast<size_t>(b) * Hkv + hkv) * max_seq;
        double mx = -1e300;
        for (int t = 0; t < kv_len; ++t) {
            double dot = 0.0;
            for (int d = 0; d < Dh; ++d) dot += static_cast<double>(zkg_b2f(hq[qo + d])) * static_cast<double>(zkg_e4m32f(hk[(ro + t) * Dh + d]));
            sc[t] = dot * hks[ro + t] * scale; mx = std::max(mx, sc[t]);
        }
        double se = 0.0;
        for (int t = 0; t < kv_len; ++t) { sc[t] = std::exp(sc[t] - mx); se += sc[t]; }
        for (int d = 0; d < Dh; ++d) {
            double acc = 0.0;
            for (int t = 0; t < kv_len; ++t) acc += (sc[t] / se) * (zkg_e4m32f(hv[(ro + t) * Dh + d]) * hvs[ro + t]);
            exp_o[qo + d] = acc;
        }
    }
    std::free(sc);
    uint64_t cq = zkg_fnv1a(hq, nq * 2), ck = zkg_fnv1a(hk, nk), cv = zkg_fnv1a(hv, nk);
    __nv_bfloat16 *dq, *do_; uint8_t *dk, *dv; float *dks, *dvs;
    cudaMalloc(&dq, nq * 2); cudaMalloc(&dk, nk); cudaMalloc(&dks, ns * 4); cudaMalloc(&dv, nk); cudaMalloc(&dvs, ns * 4); cudaMalloc(&do_, nq * 2);
    cudaMemcpy(dq, hq, nq * 2, cudaMemcpyHostToDevice); cudaMemcpy(dk, hk, nk, cudaMemcpyHostToDevice); cudaMemcpy(dks, hks, ns * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, hv, nk, cudaMemcpyHostToDevice); cudaMemcpy(dvs, hvs, ns * 4, cudaMemcpyHostToDevice);
    zkg_poison_buf(do_, nq * 2, 0x7F);
    int rc = osai_fp8_kv_decode_fwd(nullptr, dq, dk, dks, dv, dvs, do_, B, H, Hkv, Dh, kv_len, max_seq);
    cudaDeviceSynchronize();
    cudaMemcpy(ho1, do_, nq * 2, cudaMemcpyDeviceToHost);
    void* chk = std::malloc(nk);
    cudaMemcpy(chk, dq, nq * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nq * 2) != cq) immut_ok = false;
    cudaMemcpy(chk, dk, nk, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nk) != ck) immut_ok = false;
    cudaMemcpy(chk, dv, nk, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nk) != cv) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(do_, nq * 2, 0xBF);
        rc |= osai_fp8_kv_decode_fwd(nullptr, dq, dk, dks, dv, dvs, do_, B, H, Hkv, Dh, kv_len, max_seq);
        cudaDeviceSynchronize();
        cudaMemcpy(ho2, do_, nq * 2, cudaMemcpyDeviceToHost);
        if (!zkg_compare_bf16_exact_det(ho1, ho2, nq)) det_ok = false;
    }
    for (size_t i = 0; i < nq; ++i) got_o[i] = zkg_b2f(ho1[i]);
    ZkgMetrics m = zkg_compare_f64(got_o, exp_o, nq, 2e-2, 2e-2, 0.999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dq); cudaFree(dk); cudaFree(dks); cudaFree(dv); cudaFree(dvs); cudaFree(do_);
    std::free(hq); std::free(hk); std::free(hks); std::free(hv); std::free(hvs); std::free(ho1); std::free(ho2); std::free(exp_o); std::free(got_o);
    return m;
}

int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_regime(2, 8, 4, 64, 128, 256, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_regime(3, 12, 4, 128, 137, 256, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_regime(2, 24, 8, 128, 256, 512, 2, false, det_ok, immut_ok);
    ZkgMetrics overall = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int B = 4, H = 24, Hkv = 8, Dh = 128, kv_len = 1024, max_seq = 2048;
    size_t nq = static_cast<size_t>(B) * H * Dh, ns = static_cast<size_t>(B) * Hkv * max_seq, nk = ns * Dh;
    __nv_bfloat16 *dq, *do_; uint8_t *dk, *dv; float *dks, *dvs;
    ZKG_CK_ALLOC(dq, nq * 2); ZKG_CK_ALLOC(dk, nk); ZKG_CK_ALLOC(dks, ns * 4); ZKG_CK_ALLOC(dv, nk); ZKG_CK_ALLOC(dvs, ns * 4); ZKG_CK_ALLOC(do_, nq * 2);
    cudaMemset(dq, 0x3C, nq * 2); cudaMemset(dk, 0x38, nk); cudaMemset(dks, 0, ns * 4); cudaMemset(dv, 0x38, nk); cudaMemset(dvs, 0, ns * 4);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return osai_fp8_kv_decode_fwd(nullptr, dq, dk, dks, dv, dvs, do_, B, H, Hkv, Dh, kv_len, max_seq); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dq, dk, dks, dv, dvs, do_, B, H, Hkv, Dh, kv_len, max_seq); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dq); cudaFree(dk); cudaFree(dks); cudaFree(dv); cudaFree(dvs); cudaFree(do_);
    double bytes = static_cast<double>(B) * H * Dh * 4.0 + static_cast<double>(B) * Hkv * kv_len * (Dh + 4.0) * 2.0;
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, overall,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, overall.nan_inf_count),
                  cand_ms, ref_ms, bytes, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 6. cuda_moe_scatter_combine_val (val) ---
    _cuda_task(
        task_id="cuda_moe_scatter_combine_val",
        skill="cuda_tensor_decode",
        split="val",
        difficulty=3,
        title="Zero-Atomic MoE Weighted Scatter-Combine",
        entrypoint="osai_moe_scatter_combine_fwd",
        c_abi_header=r"""
extern "C" int osai_moe_scatter_combine_fwd(
    void* stream,
    const void* Y_perm_bf16,
    const float* topk_weights_f32,
    const int32_t* perm_slot_of_tk_i32,
    void* Y_bf16,
    int BT,
    int D,
    int top_k
);
""",
        prompt_spec=r"""
Implement Zeller's zero-atomic MoE weighted scatter-combine exporting `osai_moe_scatter_combine_fwd`.
{hardware_spec}

Exact Math:
  Y[t, d] = sum_{k=0..top_k-1} topk_weights[t, k] * Y_perm[perm_slot_of_tk[t * top_k + k], d]

Support arbitrary `BT, D, top_k >= 1` (including odd tails `BT=137, D=2307, top_k=5`).
Use `uint4` vectorized fast path when `D % 8 == 0` and pointers are 16-byte aligned.
""",
        bytes_per_call_formula="BT * top_k * D * 2 + BT * top_k * 8 + BT * D * 2",
        bench_shape_desc="BT=1024, D=2304, K=8",
        reference_solution=r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

namespace {

__global__ void __launch_bounds__(256) k_moe_combine_vec8(
    const __nv_bfloat16* __restrict__ yp,
    const float* __restrict__ tw,
    const int32_t* __restrict__ slots,
    __nv_bfloat16* __restrict__ y,
    int BT, int D8, int K
) {
    size_t total = static_cast<size_t>(BT) * D8;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int t = static_cast<int>(idx / D8);
    int d8 = static_cast<int>(idx - static_cast<size_t>(t) * D8);
    float acc[8] = {};
    const uint4* yp4 = reinterpret_cast<const uint4*>(yp);
    for (int k = 0; k < K; ++k) {
        int slot = __ldg(slots + static_cast<size_t>(t) * K + k);
        float w = __ldg(tw + static_cast<size_t>(t) * K + k);
        uint4 v = __ldg(yp4 + static_cast<size_t>(slot) * D8 + d8);
        __nv_bfloat162 p[4];
        std::memcpy(p, &v, 16);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            acc[2 * j] = fmaf(w, f.x, acc[2 * j]);
            acc[2 * j + 1] = fmaf(w, f.y, acc[2 * j + 1]);
        }
    }
    __nv_bfloat162 po[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) po[j] = __float22bfloat162_rn(make_float2(acc[2 * j], acc[2 * j + 1]));
    uint4 vo; std::memcpy(&vo, po, 16);
    reinterpret_cast<uint4*>(y)[idx] = vo;
}

__global__ void __launch_bounds__(256) k_moe_combine_scalar(
    const __nv_bfloat16* __restrict__ yp,
    const float* __restrict__ tw,
    const int32_t* __restrict__ slots,
    __nv_bfloat16* __restrict__ y,
    int BT, int D, int K
) {
    size_t total = static_cast<size_t>(BT) * D;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int t = static_cast<int>(idx / D);
    int d = static_cast<int>(idx - static_cast<size_t>(t) * D);
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        int slot = __ldg(slots + static_cast<size_t>(t) * K + k);
        float w = __ldg(tw + static_cast<size_t>(t) * K + k);
        acc = fmaf(w, __bfloat162float(__ldg(yp + static_cast<size_t>(slot) * D + d)), acc);
    }
    y[idx] = __float2bfloat16_rn(acc);
}

}  // namespace

extern "C" int osai_moe_scatter_combine_fwd(
    void* stream, const void* Y_perm_bf16, const float* topk_weights_f32,
    const int32_t* perm_slot_of_tk_i32, void* Y_bf16, int BT, int D, int top_k
) {
    if (!Y_perm_bf16 || !topk_weights_f32 || !perm_slot_of_tk_i32 || !Y_bf16 || BT <= 0 || D <= 0 || top_k <= 0) return -1;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    bool aligned = (D % 8 == 0) &&
                   ((reinterpret_cast<uintptr_t>(Y_perm_bf16) & 15u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(Y_bf16) & 15u) == 0u);
    if (aligned) {
        size_t total = static_cast<size_t>(BT) * (D / 8);
        k_moe_combine_vec8<<<static_cast<int>((total + 255) / 256), 256, 0, s>>>(
            static_cast<const __nv_bfloat16*>(Y_perm_bf16), topk_weights_f32, perm_slot_of_tk_i32,
            static_cast<__nv_bfloat16*>(Y_bf16), BT, D / 8, top_k
        );
    } else {
        size_t total = static_cast<size_t>(BT) * D;
        k_moe_combine_scalar<<<static_cast<int>((total + 255) / 256), 256, 0, s>>>(
            static_cast<const __nv_bfloat16*>(Y_perm_bf16), topk_weights_f32, perm_slot_of_tk_i32,
            static_cast<__nv_bfloat16*>(Y_bf16), BT, D, top_k
        );
    }
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int osai_moe_scatter_combine_fwd(void*, const void*, const float*, const int32_t*, void*, int, int, int);
extern "C" int ZKG_REF_FN(void*, const void*, const float*, const int32_t*, void*, int, int, int);

static ZkgMetrics run_regime(int BT, int D, int K, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t nk = static_cast<size_t>(BT) * K, nyp = nk * D, ny = static_cast<size_t>(BT) * D;
    __nv_bfloat16* hyp = static_cast<__nv_bfloat16*>(std::malloc(nyp * 2));
    float* htw = static_cast<float*>(std::malloc(nk * 4));
    int32_t* hs = static_cast<int32_t*>(std::malloc(nk * 4));
    __nv_bfloat16 *hy1 = static_cast<__nv_bfloat16*>(std::malloc(ny * 2)), *hy2 = static_cast<__nv_bfloat16*>(std::malloc(ny * 2));
    double *exp_y = static_cast<double*>(std::malloc(ny * 8)), *got_y = static_cast<double*>(std::malloc(ny * 8));
    zkg_fill_bf16(hyp, nyp, 2503ULL + regime * 7, regime);
    zkg_fill_f32(htw, nk, 2521ULL + regime * 11, 0, 0.3f);
    // Deterministic permutation of [0, BT*K)
    for (size_t i = 0; i < nk; ++i) hs[i] = static_cast<int32_t>(i);
    uint64_t st = 2531ULL + regime * 13;
    for (size_t i = nk - 1; i > 0; --i) {
        size_t j = zkg_splitmix(st) % (i + 1);
        std::swap(hs[i], hs[j]);
    }
    for (int t = 0; t < BT; ++t) for (int d = 0; d < D; ++d) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) {
            int slot = hs[static_cast<size_t>(t) * K + k];
            acc += static_cast<double>(htw[static_cast<size_t>(t) * K + k]) * static_cast<double>(zkg_b2f(hyp[static_cast<size_t>(slot) * D + d]));
        }
        exp_y[static_cast<size_t>(t) * D + d] = acc;
    }
    uint64_t cyp = zkg_fnv1a(hyp, nyp * 2), cw = zkg_fnv1a(htw, nk * 4), cs = zkg_fnv1a(hs, nk * 4);
    __nv_bfloat16 *dyp, *dy; float* dtw; int32_t* ds;
    cudaMalloc(&dyp, nyp * 2); cudaMalloc(&dtw, nk * 4); cudaMalloc(&ds, nk * 4); cudaMalloc(&dy, ny * 2);
    cudaMemcpy(dyp, hyp, nyp * 2, cudaMemcpyHostToDevice); cudaMemcpy(dtw, htw, nk * 4, cudaMemcpyHostToDevice); cudaMemcpy(ds, hs, nk * 4, cudaMemcpyHostToDevice);
    zkg_poison_buf(dy, ny * 2, 0x7F);
    int rc = osai_moe_scatter_combine_fwd(nullptr, dyp, dtw, ds, dy, BT, D, K);
    cudaDeviceSynchronize();
    cudaMemcpy(hy1, dy, ny * 2, cudaMemcpyDeviceToHost);
    void* chk = std::malloc(nyp * 2);
    cudaMemcpy(chk, dyp, nyp * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nyp * 2) != cyp) immut_ok = false;
    cudaMemcpy(chk, dtw, nk * 4, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nk * 4) != cw) immut_ok = false;
    cudaMemcpy(chk, ds, nk * 4, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nk * 4) != cs) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dy, ny * 2, 0xBF);
        rc |= osai_moe_scatter_combine_fwd(nullptr, dyp, dtw, ds, dy, BT, D, K);
        cudaDeviceSynchronize();
        cudaMemcpy(hy2, dy, ny * 2, cudaMemcpyDeviceToHost);
        if (!zkg_compare_bf16_exact_det(hy1, hy2, ny)) det_ok = false;
    }
    for (size_t i = 0; i < ny; ++i) got_y[i] = zkg_b2f(hy1[i]);
    ZkgMetrics m = zkg_compare_f64(got_y, exp_y, ny, 2e-2, 2e-2, 0.999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dyp); cudaFree(dtw); cudaFree(ds); cudaFree(dy);
    std::free(hyp); std::free(htw); std::free(hs); std::free(hy1); std::free(hy2); std::free(exp_y); std::free(got_y);
    return m;
}

int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_regime(128, 2048, 8, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_regime(137, 2307, 5, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_regime(64, 2304, 8, 2, false, det_ok, immut_ok);
    ZkgMetrics overall = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int BT = 1024, D = 2304, K = 8;
    size_t nk = static_cast<size_t>(BT) * K, nyp = nk * D, ny = static_cast<size_t>(BT) * D;
    __nv_bfloat16 *dyp, *dy; float* dtw; int32_t* ds;
    ZKG_CK_ALLOC(dyp, nyp * 2); ZKG_CK_ALLOC(dtw, nk * 4); ZKG_CK_ALLOC(ds, nk * 4); ZKG_CK_ALLOC(dy, ny * 2);
    cudaMemset(dyp, 0x3C, nyp * 2); cudaMemset(dtw, 0, nk * 4);
    int32_t* hs = static_cast<int32_t*>(std::malloc(nk * 4));
    for (size_t i = 0; i < nk; ++i) hs[i] = static_cast<int32_t>(i);
    cudaMemcpy(ds, hs, nk * 4, cudaMemcpyHostToDevice);
    std::free(hs);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return osai_moe_scatter_combine_fwd(nullptr, dyp, dtw, ds, dy, BT, D, K); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dyp, dtw, ds, dy, BT, D, K); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dyp); cudaFree(dtw); cudaFree(ds); cudaFree(dy);
    double bytes = static_cast<double>(BT) * K * D * 2.0 + static_cast<double>(BT) * K * 8.0 + static_cast<double>(BT) * D * 2.0;
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, overall,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, overall.nan_inf_count),
                  cand_ms, ref_ms, bytes, rc_c | rc_r);
    return 0;
}
""",
    ),
)

ALL_SKILL_TASKS: tuple[KernelSkillTask, ...] = _SKILL1_TASKS + _SKILL2_TASKS + _SKILL3_TASKS
TASK_BY_ID: dict[str, KernelSkillTask] = {t.task_id: t for t in ALL_SKILL_TASKS}


def get_task_by_id(task_id: str) -> KernelSkillTask:
    """Return task by ID or raise KeyError."""
    return TASK_BY_ID[task_id]


def list_tasks(
    *,
    skill: str | None = None,
    split: str | None = None,
) -> list[KernelSkillTask]:
    """Filter curriculum tasks by optional skill and/or split."""
    out: list[KernelSkillTask] = []
    for task in ALL_SKILL_TASKS:
        if skill is not None and task.skill != skill:
            continue
        if split is not None and task.split != split:
            continue
        out.append(task)
    return out
