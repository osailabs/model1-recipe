"""Progressive 3-Rung Curriculum Tasks for OSAI-Kernel-2 (Rung 0 Easy + Rung 1 Medium).

Pure Python stdlib (zero PyTorch / JAX / third-party imports). Defines 42 self-contained,
firewall-clean pre-warming tasks strictly disjoint from all Rung-2 ``val`` and ``sealed``
tasks in ``skill_tasks.py``:

  - **Rung 0 (`RUNG0_TASKS`: 18 train + 6 val = 24 tasks, difficulty=1):**
      - Easy CUDA (`cuda_bw_fusion`, 9 train + 3 val): 10-35 line kernels, `k2c_` entrypoints.
      - Easy Zig 0.14.1 (`zig_systems`, 9 train + 3 val): pure `std` slices/structs/allocators.
  - **Rung 1 (`RUNG1_TASKS`: 14 train + 4 val = 18 tasks, difficulty=2..3):**
      - Medium CUDA (`cuda_bw_fusion`, 8 train + 2 val): fused activations, row reductions,
        warp dot product, row FP8 E4M3 quantization, tiled 2D transpose.
      - Medium Zig 0.14.1 (`zig_systems`, 6 train + 2 val): softmax, bump arena, top-k,
        FNV-1a open-address hash table, BF16 pack/unpack, matvec, RLE codec, RMSNorm.
  - **Rung 2:** delegates directly to ``skill_tasks.list_tasks(...)`` (30 tasks: 18 train,
    7 val, 5 sealed).
"""

from __future__ import annotations

try:
    from .skill_tasks import (
        KernelSkillTask,
        _cuda_task,
        _zig_task,
    )
    from .skill_tasks import list_tasks as _list_rung2_tasks
except ImportError:
    from skill_tasks import (  # type: ignore[no-redef]
        KernelSkillTask,
        _cuda_task,
        _zig_task,
    )
    from skill_tasks import list_tasks as _list_rung2_tasks  # type: ignore[no-redef]


# ===========================================================================
# Shared Zig Harness Helper Preamble (Pure Zig 0.14.1)
# ===========================================================================

_ZIG_MATH_HELPERS = r"""
const ZkgCmp = struct {
    cos_sim: f64,
    max_abs_err: f64,
    rel_l2_err: f64,
    nan_inf_count: i64,
    worst_idx: i64,
    ok: bool,
};

fn zkgCmpSlices(got: []const f64, exp: []const f64, atol: f64, rtol: f64, min_cos: f64) ZkgCmp {
    if (got.len != exp.len) {
        return .{ .cos_sim = 0.0, .max_abs_err = 1e30, .rel_l2_err = 1e30, .nan_inf_count = 0, .worst_idx = 0, .ok = false };
    }
    if (got.len == 0) {
        return .{ .cos_sim = 1.0, .max_abs_err = 0.0, .rel_l2_err = 0.0, .nan_inf_count = 0, .worst_idx = -1, .ok = true };
    }
    var dot: f64 = 0.0;
    var ng: f64 = 0.0;
    var ne: f64 = 0.0;
    var diff2: f64 = 0.0;
    var max_abs: f64 = 0.0;
    var max_exp: f64 = 0.0;
    var nan_cnt: i64 = 0;
    var worst: i64 = 0;
    for (got, exp, 0..) |g, e, i| {
        if (!std.math.isFinite(g) or !std.math.isFinite(e)) {
            if (nan_cnt == 0) worst = @intCast(i);
            nan_cnt += 1;
            continue;
        }
        const d = @abs(g - e);
        if (d > max_abs) {
            max_abs = d;
            worst = @intCast(i);
        }
        const ae = @abs(e);
        if (ae > max_exp) max_exp = ae;
        dot += g * e;
        ng += g * g;
        ne += e * e;
        diff2 += d * d;
    }
    const denom = @sqrt(ng * ne);
    const cos_sim: f64 = if (ng == 0.0 and ne == 0.0) 1.0 else if (denom > 0.0) dot / denom else 0.0;
    const rel_l2: f64 = if (ne > 0.0) @sqrt(diff2 / ne) else @sqrt(diff2);
    const tol = atol + rtol * max_exp;
    const ok = (nan_cnt == 0) and (cos_sim >= min_cos) and (max_abs <= tol or rel_l2 <= rtol);
    return .{ .cos_sim = cos_sim, .max_abs_err = max_abs, .rel_l2_err = rel_l2, .nan_inf_count = nan_cnt, .worst_idx = worst, .ok = ok };
}

fn zkgMergeCmp(a: ZkgCmp, b: ZkgCmp) ZkgCmp {
    return .{
        .cos_sim = @min(a.cos_sim, b.cos_sim),
        .max_abs_err = @max(a.max_abs_err, b.max_abs_err),
        .rel_l2_err = @max(a.rel_l2_err, b.rel_l2_err),
        .nan_inf_count = a.nan_inf_count + b.nan_inf_count,
        .worst_idx = if (b.max_abs_err > a.max_abs_err or b.nan_inf_count > a.nan_inf_count) b.worst_idx else a.worst_idx,
        .ok = a.ok and b.ok,
    };
}

fn zkgRandF32(rng: *u64, scale: f32) f32 {
    rng.* +%= 0x9e3779b97f4a7c15;
    var z = rng.*;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    z ^= (z >> 31);
    const u = @as(f64, @floatFromInt(z >> 11)) * (1.0 / 9007199254740992.0);
    return @floatCast((u * 2.0 - 1.0) * @as(f64, scale));
}

fn zkgEmit(
    pow2_ok: bool,
    tail_ok: bool,
    stress_ok: bool,
    det_ok: bool,
    immut_ok: bool,
    m: ZkgCmp,
    cand_ns: f64,
    ref_ns: f64,
) void {
    const err_cls: []const u8 = if (m.nan_inf_count > 0)
        "NAN_INF_OVERFLOW"
    else if (pow2_ok and !tail_ok)
        "BOUNDARY_TAIL_BUG"
    else if (!(pow2_ok and tail_ok and stress_ok and det_ok and immut_ok))
        "INTERIOR_MATH_BUG"
    else
        "OK";
    const safe_cos: f64 = if (std.math.isFinite(m.cos_sim)) m.cos_sim else 0.0;
    const safe_max: f64 = if (std.math.isFinite(m.max_abs_err)) m.max_abs_err else 1e30;
    const safe_rel: f64 = if (std.math.isFinite(m.rel_l2_err)) m.rel_l2_err else 1e30;
    std.debug.print(
        "ZKG_JSON_{s}:{{\"pow2_ok\":{},\"tail_ok\":{},\"stress_ok\":{},\"determinism_ok\":{},\"inputs_unmutated_ok\":{},\"cos_sim\":{d:.8},\"max_abs_err\":{d:.8},\"rel_l2_err\":{d:.8},\"nan_inf_count\":{d},\"worst_idx\":{d},\"error_class\":\"{s}\",\"cand_ns\":{d:.2},\"ref_ns\":{d:.2}}}\n",
        .{ ZKG_NONCE, pow2_ok, tail_ok, stress_ok, det_ok, immut_ok, safe_cos, safe_max, safe_rel, m.nan_inf_count, m.worst_idx, err_cls, cand_ns, ref_ns },
    );
}
"""


def _czig_task(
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
    atol: float = 1e-4,
    min_cos_sim: float = 0.999,
) -> KernelSkillTask:
    return _zig_task(
        task_id=task_id,
        split=split,
        difficulty=difficulty,
        title=title,
        required_symbols=required_symbols,
        zig_signature=zig_signature,
        prompt_spec=prompt_spec,
        bytes_per_call_formula=bytes_per_call_formula,
        bench_shape_desc=bench_shape_desc,
        reference_solution=reference_solution,
        harness_source=(harness_source.strip() + "\n" + _ZIG_MATH_HELPERS.strip() + "\n"),
        atol=atol,
        min_cos_sim=min_cos_sim,
    )


# ===========================================================================
# RUNG 0: EASY PRE-WARMING (18 train + 6 val = 24 tasks, difficulty=1)
# ===========================================================================

_RUNG0_CUDA_TASKS: tuple[KernelSkillTask, ...] = (
    # --- 1. r0_cuda_vec_add_f32 (train) ---
    _cuda_task(
        task_id="r0_cuda_vec_add_f32",
        skill="cuda_bw_fusion",
        split="train",
        difficulty=1,
        title="Elementwise FP32 Vector Add",
        entrypoint="k2c_vec_add_f32",
        c_abi_header=r"""
extern "C" int k2c_vec_add_f32(void* stream, const float* a, const float* b, float* y, int n);
""",
        prompt_spec=r"""
Implement a standalone CUDA C++ kernel exporting `k2c_vec_add_f32`.
{hardware_spec}
Math: `y[i] = a[i] + b[i]` for `0 <= i < n`.
Support arbitrary `n >= 1`, cast `stream` with `static_cast<cudaStream_t>(stream)`, do not mutate `a`/`b`, return `0` on success.
""",
        bytes_per_call_formula="n * 12",
        bench_shape_desc="n=8388608 (FP32)",
        atol=1e-5,
        reference_solution=r"""
#include <cuda_runtime.h>

namespace {

__global__ void k_vec_add_f32(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}

}  // namespace

extern "C" int k2c_vec_add_f32(void* stream, const float* a, const float* b, float* y, int n) {
    if (!a || !b || !y || n <= 0) return -1;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    k_vec_add_f32<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(a, b, y, n);
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int k2c_vec_add_f32(void*, const float*, const float*, float*, int);
extern "C" int ZKG_REF_FN(void*, const float*, const float*, float*, int);

static ZkgMetrics run_reg(int n, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t nb = static_cast<size_t>(n) * 4;
    float *ha = (float*)std::malloc(nb), *hb = (float*)std::malloc(nb);
    float *hy1 = (float*)std::malloc(nb), *hy2 = (float*)std::malloc(nb);
    double *ex = (double*)std::malloc(n * 8), *gt = (double*)std::malloc(n * 8);
    zkg_fill_f32(ha, n, 101ULL + regime * 7, regime);
    zkg_fill_f32(hb, n, 103ULL + regime * 11, regime);
    for (int i = 0; i < n; ++i) ex[i] = (double)ha[i] + (double)hb[i];
    uint64_t ca = zkg_fnv1a(ha, nb), cb = zkg_fnv1a(hb, nb);
    float *da, *db, *dy;
    cudaMalloc(&da, nb); cudaMalloc(&db, nb); cudaMalloc(&dy, nb);
    cudaMemcpy(da, ha, nb, cudaMemcpyHostToDevice); cudaMemcpy(db, hb, nb, cudaMemcpyHostToDevice);
    zkg_poison_buf(dy, nb, 0x7F);
    int rc = k2c_vec_add_f32(nullptr, da, db, dy, n);
    cudaDeviceSynchronize();
    cudaMemcpy(hy1, dy, nb, cudaMemcpyDeviceToHost);
    float* chk = (float*)std::malloc(nb);
    cudaMemcpy(chk, da, nb, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nb) != ca) immut_ok = false;
    cudaMemcpy(chk, db, nb, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nb) != cb) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dy, nb, 0xBF);
        rc |= k2c_vec_add_f32(nullptr, da, db, dy, n);
        cudaDeviceSynchronize();
        cudaMemcpy(hy2, dy, nb, cudaMemcpyDeviceToHost);
        if (!zkg_compare_f32_det(hy1, hy2, n, 1e-6)) det_ok = false;
    }
    for (int i = 0; i < n; ++i) gt[i] = hy1[i];
    ZkgMetrics m = zkg_compare_f64(gt, ex, n, 1e-5, 1e-5, 0.9999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(da); cudaFree(db); cudaFree(dy);
    std::free(ha); std::free(hb); std::free(hy1); std::free(hy2); std::free(ex); std::free(gt);
    return m;
}
int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_reg(65536, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_reg(65539, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_reg(32769, 2, false, det_ok, immut_ok);
    ZkgMetrics ov = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int N = 8388608; size_t nb = static_cast<size_t>(N) * 4;
    float *da, *db, *dy;
    ZKG_CK_ALLOC(da, nb); ZKG_CK_ALLOC(db, nb); ZKG_CK_ALLOC(dy, nb);
    cudaMemset(da, 0x3C, nb); cudaMemset(db, 0x3C, nb);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return k2c_vec_add_f32(nullptr, da, db, dy, N); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, da, db, dy, N); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(da); cudaFree(db); cudaFree(dy);
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, ov,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, ov.nan_inf_count),
                  cand_ms, ref_ms, (double)N * 12.0, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 2. r0_cuda_saxpy_f32 (train) ---
    _cuda_task(
        task_id="r0_cuda_saxpy_f32",
        skill="cuda_bw_fusion",
        split="train",
        difficulty=1,
        title="Out-of-Place FP32 SAXPY",
        entrypoint="k2c_saxpy_f32",
        c_abi_header=r"""
extern "C" int k2c_saxpy_f32(void* stream, float alpha, const float* x, const float* y, float* z, int n);
""",
        prompt_spec=r"""
Implement a standalone CUDA C++ kernel exporting `k2c_saxpy_f32`.
{hardware_spec}
Math (out-of-place): `z[i] = alpha * x[i] + y[i]` for `0 <= i < n`.
Do NOT mutate `x` or `y`; handle arbitrary `n >= 1`; return `0` on success.
""",
        bytes_per_call_formula="n * 12",
        bench_shape_desc="n=8388608, alpha=2.5 (FP32)",
        atol=1e-5,
        reference_solution=r"""
#include <cuda_runtime.h>

namespace {

__global__ void k_saxpy_f32(float alpha, const float* __restrict__ x, const float* __restrict__ y, float* __restrict__ z, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) z[i] = fmaf(alpha, x[i], y[i]);
}

}  // namespace

extern "C" int k2c_saxpy_f32(void* stream, float alpha, const float* x, const float* y, float* z, int n) {
    if (!x || !y || !z || n <= 0) return -1;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    k_saxpy_f32<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(alpha, x, y, z, n);
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int k2c_saxpy_f32(void*, float, const float*, const float*, float*, int);
extern "C" int ZKG_REF_FN(void*, float, const float*, const float*, float*, int);

static ZkgMetrics run_reg(int n, float alpha, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t nb = static_cast<size_t>(n) * 4;
    float *hx = (float*)std::malloc(nb), *hy = (float*)std::malloc(nb);
    float *hz1 = (float*)std::malloc(nb), *hz2 = (float*)std::malloc(nb);
    double *ex = (double*)std::malloc(n * 8), *gt = (double*)std::malloc(n * 8);
    zkg_fill_f32(hx, n, 107ULL + regime * 7, regime);
    zkg_fill_f32(hy, n, 109ULL + regime * 11, regime);
    for (int i = 0; i < n; ++i) ex[i] = (double)alpha * (double)hx[i] + (double)hy[i];
    uint64_t cx = zkg_fnv1a(hx, nb), cy = zkg_fnv1a(hy, nb);
    float *dx, *dy, *dz;
    cudaMalloc(&dx, nb); cudaMalloc(&dy, nb); cudaMalloc(&dz, nb);
    cudaMemcpy(dx, hx, nb, cudaMemcpyHostToDevice); cudaMemcpy(dy, hy, nb, cudaMemcpyHostToDevice);
    zkg_poison_buf(dz, nb, 0x7F);
    int rc = k2c_saxpy_f32(nullptr, alpha, dx, dy, dz, n);
    cudaDeviceSynchronize();
    cudaMemcpy(hz1, dz, nb, cudaMemcpyDeviceToHost);
    float* chk = (float*)std::malloc(nb);
    cudaMemcpy(chk, dx, nb, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nb) != cx) immut_ok = false;
    cudaMemcpy(chk, dy, nb, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nb) != cy) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dz, nb, 0xBF);
        rc |= k2c_saxpy_f32(nullptr, alpha, dx, dy, dz, n);
        cudaDeviceSynchronize();
        cudaMemcpy(hz2, dz, nb, cudaMemcpyDeviceToHost);
        if (!zkg_compare_f32_det(hz1, hz2, n, 1e-6)) det_ok = false;
    }
    for (int i = 0; i < n; ++i) gt[i] = hz1[i];
    ZkgMetrics m = zkg_compare_f64(gt, ex, n, 1e-5, 1e-5, 0.9999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dx); cudaFree(dy); cudaFree(dz);
    std::free(hx); std::free(hy); std::free(hz1); std::free(hz2); std::free(ex); std::free(gt);
    return m;
}
int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_reg(65536, 2.5f, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_reg(65539, -1.75f, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_reg(32767, 0.3f, 2, false, det_ok, immut_ok);
    ZkgMetrics ov = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int N = 8388608; size_t nb = static_cast<size_t>(N) * 4;
    float *dx, *dy, *dz;
    ZKG_CK_ALLOC(dx, nb); ZKG_CK_ALLOC(dy, nb); ZKG_CK_ALLOC(dz, nb);
    cudaMemset(dx, 0x3C, nb); cudaMemset(dy, 0x3C, nb);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return k2c_saxpy_f32(nullptr, 2.5f, dx, dy, dz, N); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, 2.5f, dx, dy, dz, N); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dx); cudaFree(dy); cudaFree(dz);
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, ov,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, ov.nan_inf_count),
                  cand_ms, ref_ms, (double)N * 12.0, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 3. r0_cuda_relu_bf16 (train) ---
    _cuda_task(
        task_id="r0_cuda_relu_bf16",
        skill="cuda_bw_fusion",
        split="train",
        difficulty=1,
        title="Elementwise BF16 ReLU",
        entrypoint="k2c_relu_bf16",
        c_abi_header=r"""
extern "C" int k2c_relu_bf16(void* stream, const void* x, void* y, int n);
""",
        prompt_spec=r"""
Implement a standalone CUDA C++ kernel exporting `k2c_relu_bf16`.
{hardware_spec}
Math (BF16 I/O, `__nv_bfloat16`): `y[i] = bf16(max(0.0f, float(x[i])))` for `0 <= i < n`.
Handle arbitrary `n >= 1`, cast `stream` to `cudaStream_t`, return `0` on success.
""",
        bytes_per_call_formula="n * 4",
        bench_shape_desc="n=8388608 (BF16)",
        atol=1e-2,
        reference_solution=r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {

__global__ void k_relu_bf16(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = __bfloat162float(x[i]);
        y[i] = __float2bfloat16_rn(v > 0.0f ? v : 0.0f);
    }
}

}  // namespace

extern "C" int k2c_relu_bf16(void* stream, const void* x, void* y, int n) {
    if (!x || !y || n <= 0) return -1;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    k_relu_bf16<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<__nv_bfloat16*>(y), n
    );
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int k2c_relu_bf16(void*, const void*, void*, int);
extern "C" int ZKG_REF_FN(void*, const void*, void*, int);

static ZkgMetrics run_reg(int n, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t nb = static_cast<size_t>(n) * 2;
    __nv_bfloat16 *hx = (__nv_bfloat16*)std::malloc(nb), *hy1 = (__nv_bfloat16*)std::malloc(nb), *hy2 = (__nv_bfloat16*)std::malloc(nb);
    double *ex = (double*)std::malloc(n * 8), *gt = (double*)std::malloc(n * 8);
    zkg_fill_bf16(hx, n, 113ULL + regime * 7, regime);
    for (int i = 0; i < n; ++i) { double v = zkg_b2f(hx[i]); ex[i] = v > 0.0 ? v : 0.0; }
    uint64_t cx = zkg_fnv1a(hx, nb);
    __nv_bfloat16 *dx, *dy;
    cudaMalloc(&dx, nb); cudaMalloc(&dy, nb);
    cudaMemcpy(dx, hx, nb, cudaMemcpyHostToDevice);
    zkg_poison_buf(dy, nb, 0x7F);
    int rc = k2c_relu_bf16(nullptr, dx, dy, n);
    cudaDeviceSynchronize();
    cudaMemcpy(hy1, dy, nb, cudaMemcpyDeviceToHost);
    void* chk = std::malloc(nb);
    cudaMemcpy(chk, dx, nb, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nb) != cx) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dy, nb, 0xBF);
        rc |= k2c_relu_bf16(nullptr, dx, dy, n);
        cudaDeviceSynchronize();
        cudaMemcpy(hy2, dy, nb, cudaMemcpyDeviceToHost);
        if (!zkg_compare_bf16_exact_det(hy1, hy2, n)) det_ok = false;
    }
    for (int i = 0; i < n; ++i) gt[i] = zkg_b2f(hy1[i]);
    ZkgMetrics m = zkg_compare_f64(gt, ex, n, 1e-2, 1e-2, 0.9999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dx); cudaFree(dy);
    std::free(hx); std::free(hy1); std::free(hy2); std::free(ex); std::free(gt);
    return m;
}
int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_reg(65536, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_reg(65539, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_reg(32771, 2, false, det_ok, immut_ok);
    ZkgMetrics ov = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int N = 8388608; size_t nb = static_cast<size_t>(N) * 2;
    __nv_bfloat16 *dx, *dy;
    ZKG_CK_ALLOC(dx, nb); ZKG_CK_ALLOC(dy, nb);
    cudaMemset(dx, 0x3C, nb);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return k2c_relu_bf16(nullptr, dx, dy, N); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dx, dy, N); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dx); cudaFree(dy);
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, ov,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, ov.nan_inf_count),
                  cand_ms, ref_ms, (double)N * 4.0, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 4. r0_cuda_scale_bias_f32 (train) ---
    _cuda_task(
        task_id="r0_cuda_scale_bias_f32",
        skill="cuda_bw_fusion",
        split="train",
        difficulty=1,
        title="Elementwise FP32 Scale and Bias",
        entrypoint="k2c_scale_bias_f32",
        c_abi_header=r"""
extern "C" int k2c_scale_bias_f32(void* stream, const float* x, float* y, float alpha, float beta, int n);
""",
        prompt_spec=r"""
Implement a standalone CUDA C++ kernel exporting `k2c_scale_bias_f32`.
{hardware_spec}
Math: `y[i] = alpha * x[i] + beta` for `0 <= i < n`.
Support arbitrary `n >= 1`, do not mutate `x`, return `0` on success.
""",
        bytes_per_call_formula="n * 8",
        bench_shape_desc="n=8388608 (FP32)",
        atol=1e-5,
        reference_solution=r"""
#include <cuda_runtime.h>

namespace {

__global__ void k_scale_bias_f32(const float* __restrict__ x, float* __restrict__ y, float alpha, float beta, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = fmaf(alpha, x[i], beta);
}

}  // namespace

extern "C" int k2c_scale_bias_f32(void* stream, const float* x, float* y, float alpha, float beta, int n) {
    if (!x || !y || n <= 0) return -1;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    k_scale_bias_f32<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(x, y, alpha, beta, n);
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int k2c_scale_bias_f32(void*, const float*, float*, float, float, int);
extern "C" int ZKG_REF_FN(void*, const float*, float*, float, float, int);

static ZkgMetrics run_reg(int n, float alpha, float beta, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t nb = static_cast<size_t>(n) * 4;
    float *hx = (float*)std::malloc(nb), *hy1 = (float*)std::malloc(nb), *hy2 = (float*)std::malloc(nb);
    double *ex = (double*)std::malloc(n * 8), *gt = (double*)std::malloc(n * 8);
    zkg_fill_f32(hx, n, 127ULL + regime * 7, regime);
    for (int i = 0; i < n; ++i) ex[i] = (double)alpha * (double)hx[i] + (double)beta;
    uint64_t cx = zkg_fnv1a(hx, nb);
    float *dx, *dy;
    cudaMalloc(&dx, nb); cudaMalloc(&dy, nb);
    cudaMemcpy(dx, hx, nb, cudaMemcpyHostToDevice);
    zkg_poison_buf(dy, nb, 0x7F);
    int rc = k2c_scale_bias_f32(nullptr, dx, dy, alpha, beta, n);
    cudaDeviceSynchronize();
    cudaMemcpy(hy1, dy, nb, cudaMemcpyDeviceToHost);
    float* chk = (float*)std::malloc(nb);
    cudaMemcpy(chk, dx, nb, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nb) != cx) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dy, nb, 0xBF);
        rc |= k2c_scale_bias_f32(nullptr, dx, dy, alpha, beta, n);
        cudaDeviceSynchronize();
        cudaMemcpy(hy2, dy, nb, cudaMemcpyDeviceToHost);
        if (!zkg_compare_f32_det(hy1, hy2, n, 1e-6)) det_ok = false;
    }
    for (int i = 0; i < n; ++i) gt[i] = hy1[i];
    ZkgMetrics m = zkg_compare_f64(gt, ex, n, 1e-5, 1e-5, 0.9999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dx); cudaFree(dy);
    std::free(hx); std::free(hy1); std::free(hy2); std::free(ex); std::free(gt);
    return m;
}
int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_reg(65536, 1.5f, -0.25f, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_reg(65541, -0.8f, 2.0f, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_reg(32769, 3.2f, 0.7f, 2, false, det_ok, immut_ok);
    ZkgMetrics ov = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int N = 8388608; size_t nb = static_cast<size_t>(N) * 4;
    float *dx, *dy;
    ZKG_CK_ALLOC(dx, nb); ZKG_CK_ALLOC(dy, nb);
    cudaMemset(dx, 0x3C, nb);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return k2c_scale_bias_f32(nullptr, dx, dy, 1.5f, -0.25f, N); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dx, dy, 1.5f, -0.25f, N); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dx); cudaFree(dy);
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, ov,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, ov.nan_inf_count),
                  cand_ms, ref_ms, (double)N * 8.0, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 5. r0_cuda_clamp_f32 (train) ---
    _cuda_task(
        task_id="r0_cuda_clamp_f32",
        skill="cuda_bw_fusion",
        split="train",
        difficulty=1,
        title="Elementwise FP32 Clamp",
        entrypoint="k2c_clamp_f32",
        c_abi_header=r"""
extern "C" int k2c_clamp_f32(void* stream, const float* x, float* y, float lo, float hi, int n);
""",
        prompt_spec=r"""
Implement a standalone CUDA C++ kernel exporting `k2c_clamp_f32`.
{hardware_spec}
Math: `y[i] = min(max(x[i], lo), hi)` for `0 <= i < n`.
Support arbitrary `n >= 1`, return `-1` if `lo > hi` or null pointers, return `0` on success.
""",
        bytes_per_call_formula="n * 8",
        bench_shape_desc="n=8388608, lo=-1.0, hi=1.0",
        atol=1e-5,
        reference_solution=r"""
#include <cuda_runtime.h>

namespace {

__global__ void k_clamp_f32(const float* __restrict__ x, float* __restrict__ y, float lo, float hi, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = fminf(fmaxf(x[i], lo), hi);
}

}  // namespace

extern "C" int k2c_clamp_f32(void* stream, const float* x, float* y, float lo, float hi, int n) {
    if (!x || !y || n <= 0 || lo > hi) return -1;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    k_clamp_f32<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(x, y, lo, hi, n);
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int k2c_clamp_f32(void*, const float*, float*, float, float, int);
extern "C" int ZKG_REF_FN(void*, const float*, float*, float, float, int);

static ZkgMetrics run_reg(int n, float lo, float hi, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t nb = static_cast<size_t>(n) * 4;
    float *hx = (float*)std::malloc(nb), *hy1 = (float*)std::malloc(nb), *hy2 = (float*)std::malloc(nb);
    double *ex = (double*)std::malloc(n * 8), *gt = (double*)std::malloc(n * 8);
    zkg_fill_f32(hx, n, 131ULL + regime * 7, regime, 2.0f);
    for (int i = 0; i < n; ++i) ex[i] = std::min(std::max((double)hx[i], (double)lo), (double)hi);
    uint64_t cx = zkg_fnv1a(hx, nb);
    float *dx, *dy;
    cudaMalloc(&dx, nb); cudaMalloc(&dy, nb);
    cudaMemcpy(dx, hx, nb, cudaMemcpyHostToDevice);
    zkg_poison_buf(dy, nb, 0x7F);
    int rc = k2c_clamp_f32(nullptr, dx, dy, lo, hi, n);
    cudaDeviceSynchronize();
    cudaMemcpy(hy1, dy, nb, cudaMemcpyDeviceToHost);
    float* chk = (float*)std::malloc(nb);
    cudaMemcpy(chk, dx, nb, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nb) != cx) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dy, nb, 0xBF);
        rc |= k2c_clamp_f32(nullptr, dx, dy, lo, hi, n);
        cudaDeviceSynchronize();
        cudaMemcpy(hy2, dy, nb, cudaMemcpyDeviceToHost);
        if (!zkg_compare_f32_det(hy1, hy2, n, 1e-6)) det_ok = false;
    }
    for (int i = 0; i < n; ++i) gt[i] = hy1[i];
    ZkgMetrics m = zkg_compare_f64(gt, ex, n, 1e-5, 1e-5, 0.9999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dx); cudaFree(dy);
    std::free(hx); std::free(hy1); std::free(hy2); std::free(ex); std::free(gt);
    return m;
}
int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_reg(65536, -1.0f, 1.0f, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_reg(65537, -0.5f, 1.5f, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_reg(32771, -2.5f, 0.25f, 2, false, det_ok, immut_ok);
    ZkgMetrics ov = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int N = 8388608; size_t nb = static_cast<size_t>(N) * 4;
    float *dx, *dy;
    ZKG_CK_ALLOC(dx, nb); ZKG_CK_ALLOC(dy, nb);
    cudaMemset(dx, 0x3C, nb);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return k2c_clamp_f32(nullptr, dx, dy, -1.0f, 1.0f, N); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dx, dy, -1.0f, 1.0f, N); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dx); cudaFree(dy);
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, ov,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, ov.nan_inf_count),
                  cand_ms, ref_ms, (double)N * 8.0, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 6. r0_cuda_elem_mul_bf16 (train) ---
    _cuda_task(
        task_id="r0_cuda_elem_mul_bf16",
        skill="cuda_bw_fusion",
        split="train",
        difficulty=1,
        title="Elementwise BF16 Multiply",
        entrypoint="k2c_elem_mul_bf16",
        c_abi_header=r"""
extern "C" int k2c_elem_mul_bf16(void* stream, const void* a, const void* b, void* y, int n);
""",
        prompt_spec=r"""
Implement a standalone CUDA C++ kernel exporting `k2c_elem_mul_bf16`.
{hardware_spec}
Math (BF16 I/O, FP32 multiply): `y[i] = bf16(float(a[i]) * float(b[i]))` for `0 <= i < n`.
Support arbitrary `n >= 1`, do not mutate `a`/`b`, return `0` on success.
""",
        bytes_per_call_formula="n * 6",
        bench_shape_desc="n=8388608 (BF16)",
        atol=2e-2,
        reference_solution=r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {

__global__ void k_elem_mul_bf16(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b, __nv_bfloat16* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = __float2bfloat16_rn(__bfloat162float(a[i]) * __bfloat162float(b[i]));
    }
}

}  // namespace

extern "C" int k2c_elem_mul_bf16(void* stream, const void* a, const void* b, void* y, int n) {
    if (!a || !b || !y || n <= 0) return -1;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    k_elem_mul_bf16<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(a),
        static_cast<const __nv_bfloat16*>(b),
        static_cast<__nv_bfloat16*>(y),
        n
    );
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int k2c_elem_mul_bf16(void*, const void*, const void*, void*, int);
extern "C" int ZKG_REF_FN(void*, const void*, const void*, void*, int);

static ZkgMetrics run_reg(int n, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t nb = static_cast<size_t>(n) * 2;
    __nv_bfloat16 *ha = (__nv_bfloat16*)std::malloc(nb), *hb = (__nv_bfloat16*)std::malloc(nb);
    __nv_bfloat16 *hy1 = (__nv_bfloat16*)std::malloc(nb), *hy2 = (__nv_bfloat16*)std::malloc(nb);
    double *ex = (double*)std::malloc(n * 8), *gt = (double*)std::malloc(n * 8);
    zkg_fill_bf16(ha, n, 137ULL + regime * 7, regime);
    zkg_fill_bf16(hb, n, 139ULL + regime * 11, regime);
    for (int i = 0; i < n; ++i) ex[i] = (double)zkg_b2f(ha[i]) * (double)zkg_b2f(hb[i]);
    uint64_t ca = zkg_fnv1a(ha, nb), cb = zkg_fnv1a(hb, nb);
    __nv_bfloat16 *da, *db, *dy;
    cudaMalloc(&da, nb); cudaMalloc(&db, nb); cudaMalloc(&dy, nb);
    cudaMemcpy(da, ha, nb, cudaMemcpyHostToDevice); cudaMemcpy(db, hb, nb, cudaMemcpyHostToDevice);
    zkg_poison_buf(dy, nb, 0x7F);
    int rc = k2c_elem_mul_bf16(nullptr, da, db, dy, n);
    cudaDeviceSynchronize();
    cudaMemcpy(hy1, dy, nb, cudaMemcpyDeviceToHost);
    void* chk = std::malloc(nb);
    cudaMemcpy(chk, da, nb, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nb) != ca) immut_ok = false;
    cudaMemcpy(chk, db, nb, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nb) != cb) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dy, nb, 0xBF);
        rc |= k2c_elem_mul_bf16(nullptr, da, db, dy, n);
        cudaDeviceSynchronize();
        cudaMemcpy(hy2, dy, nb, cudaMemcpyDeviceToHost);
        if (!zkg_compare_bf16_exact_det(hy1, hy2, n)) det_ok = false;
    }
    for (int i = 0; i < n; ++i) gt[i] = zkg_b2f(hy1[i]);
    ZkgMetrics m = zkg_compare_f64(gt, ex, n, 2e-2, 1e-2, 0.9999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(da); cudaFree(db); cudaFree(dy);
    std::free(ha); std::free(hb); std::free(hy1); std::free(hy2); std::free(ex); std::free(gt);
    return m;
}
int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_reg(65536, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_reg(65539, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_reg(32773, 2, false, det_ok, immut_ok);
    ZkgMetrics ov = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int N = 8388608; size_t nb = static_cast<size_t>(N) * 2;
    __nv_bfloat16 *da, *db, *dy;
    ZKG_CK_ALLOC(da, nb); ZKG_CK_ALLOC(db, nb); ZKG_CK_ALLOC(dy, nb);
    cudaMemset(da, 0x3C, nb); cudaMemset(db, 0x3C, nb);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return k2c_elem_mul_bf16(nullptr, da, db, dy, N); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, da, db, dy, N); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(da); cudaFree(db); cudaFree(dy);
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, ov,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, ov.nan_inf_count),
                  cand_ms, ref_ms, (double)N * 6.0, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 7. r0_cuda_bf16_to_f32_cast (train) ---
    _cuda_task(
        task_id="r0_cuda_bf16_to_f32_cast",
        skill="cuda_bw_fusion",
        split="train",
        difficulty=1,
        title="BF16 to FP32 Cast",
        entrypoint="k2c_bf16_to_f32_cast",
        c_abi_header=r"""
extern "C" int k2c_bf16_to_f32_cast(void* stream, const void* x_bf16, float* y_f32, int n);
""",
        prompt_spec=r"""
Implement a standalone CUDA C++ kernel exporting `k2c_bf16_to_f32_cast`.
{hardware_spec}
Math: `y_f32[i] = float(x_bf16[i])` for `0 <= i < n` (exact conversion from `__nv_bfloat16` to `float`).
Support arbitrary `n >= 1`, return `0` on success.
""",
        bytes_per_call_formula="n * 6",
        bench_shape_desc="n=8388608 (BF16->FP32)",
        atol=1e-6,
        reference_solution=r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {

__global__ void k_bf16_to_f32(const __nv_bfloat16* __restrict__ x, float* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __bfloat162float(x[i]);
}

}  // namespace

extern "C" int k2c_bf16_to_f32_cast(void* stream, const void* x_bf16, float* y_f32, int n) {
    if (!x_bf16 || !y_f32 || n <= 0) return -1;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    k_bf16_to_f32<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), y_f32, n
    );
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int k2c_bf16_to_f32_cast(void*, const void*, float*, int);
extern "C" int ZKG_REF_FN(void*, const void*, float*, int);

static ZkgMetrics run_reg(int n, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t nbi = static_cast<size_t>(n) * 2, nbo = static_cast<size_t>(n) * 4;
    __nv_bfloat16* hx = (__nv_bfloat16*)std::malloc(nbi);
    float *hy1 = (float*)std::malloc(nbo), *hy2 = (float*)std::malloc(nbo);
    double *ex = (double*)std::malloc(n * 8), *gt = (double*)std::malloc(n * 8);
    zkg_fill_bf16(hx, n, 149ULL + regime * 7, regime);
    for (int i = 0; i < n; ++i) ex[i] = zkg_b2f(hx[i]);
    uint64_t cx = zkg_fnv1a(hx, nbi);
    __nv_bfloat16* dx; float* dy;
    cudaMalloc(&dx, nbi); cudaMalloc(&dy, nbo);
    cudaMemcpy(dx, hx, nbi, cudaMemcpyHostToDevice);
    zkg_poison_buf(dy, nbo, 0x7F);
    int rc = k2c_bf16_to_f32_cast(nullptr, dx, dy, n);
    cudaDeviceSynchronize();
    cudaMemcpy(hy1, dy, nbo, cudaMemcpyDeviceToHost);
    void* chk = std::malloc(nbi);
    cudaMemcpy(chk, dx, nbi, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nbi) != cx) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dy, nbo, 0xBF);
        rc |= k2c_bf16_to_f32_cast(nullptr, dx, dy, n);
        cudaDeviceSynchronize();
        cudaMemcpy(hy2, dy, nbo, cudaMemcpyDeviceToHost);
        if (!zkg_compare_f32_det(hy1, hy2, n, 1e-7)) det_ok = false;
    }
    for (int i = 0; i < n; ++i) gt[i] = hy1[i];
    ZkgMetrics m = zkg_compare_f64(gt, ex, n, 1e-6, 1e-6, 0.99999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dx); cudaFree(dy);
    std::free(hx); std::free(hy1); std::free(hy2); std::free(ex); std::free(gt);
    return m;
}
int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_reg(65536, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_reg(65539, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_reg(32771, 2, false, det_ok, immut_ok);
    ZkgMetrics ov = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int N = 8388608; size_t nbi = static_cast<size_t>(N) * 2, nbo = static_cast<size_t>(N) * 4;
    __nv_bfloat16* dx; float* dy;
    ZKG_CK_ALLOC(dx, nbi); ZKG_CK_ALLOC(dy, nbo);
    cudaMemset(dx, 0x3C, nbi);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return k2c_bf16_to_f32_cast(nullptr, dx, dy, N); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dx, dy, N); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dx); cudaFree(dy);
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, ov,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, ov.nan_inf_count),
                  cand_ms, ref_ms, (double)N * 6.0, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 8. r0_cuda_silu_f32 (train) ---
    _cuda_task(
        task_id="r0_cuda_silu_f32",
        skill="cuda_bw_fusion",
        split="train",
        difficulty=1,
        title="Elementwise FP32 SiLU",
        entrypoint="k2c_silu_f32",
        c_abi_header=r"""
extern "C" int k2c_silu_f32(void* stream, const float* x, float* y, int n);
""",
        prompt_spec=r"""
Implement a standalone CUDA C++ kernel exporting `k2c_silu_f32`.
{hardware_spec}
Math: `y[i] = x[i] / (1.0f + expf(-x[i]))` for `0 <= i < n` (guard very negative `x < -80.0f` -> `0.0f`).
Support arbitrary `n >= 1`, return `0` on success.
""",
        bytes_per_call_formula="n * 8",
        bench_shape_desc="n=8388608 (FP32)",
        atol=1e-4,
        reference_solution=r"""
#include <cuda_runtime.h>
#include <cmath>

namespace {

__global__ void k_silu_f32(const float* __restrict__ x, float* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        y[i] = (v < -80.0f) ? 0.0f : (v / (1.0f + expf(-v)));
    }
}

}  // namespace

extern "C" int k2c_silu_f32(void* stream, const float* x, float* y, int n) {
    if (!x || !y || n <= 0) return -1;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    k_silu_f32<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(x, y, n);
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int k2c_silu_f32(void*, const float*, float*, int);
extern "C" int ZKG_REF_FN(void*, const float*, float*, int);

static ZkgMetrics run_reg(int n, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t nb = static_cast<size_t>(n) * 4;
    float *hx = (float*)std::malloc(nb), *hy1 = (float*)std::malloc(nb), *hy2 = (float*)std::malloc(nb);
    double *ex = (double*)std::malloc(n * 8), *gt = (double*)std::malloc(n * 8);
    zkg_fill_f32(hx, n, 151ULL + regime * 7, regime, 1.5f);
    for (int i = 0; i < n; ++i) {
        double v = hx[i];
        ex[i] = (v < -80.0) ? 0.0 : (v / (1.0 + std::exp(-v)));
    }
    uint64_t cx = zkg_fnv1a(hx, nb);
    float *dx, *dy;
    cudaMalloc(&dx, nb); cudaMalloc(&dy, nb);
    cudaMemcpy(dx, hx, nb, cudaMemcpyHostToDevice);
    zkg_poison_buf(dy, nb, 0x7F);
    int rc = k2c_silu_f32(nullptr, dx, dy, n);
    cudaDeviceSynchronize();
    cudaMemcpy(hy1, dy, nb, cudaMemcpyDeviceToHost);
    float* chk = (float*)std::malloc(nb);
    cudaMemcpy(chk, dx, nb, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nb) != cx) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dy, nb, 0xBF);
        rc |= k2c_silu_f32(nullptr, dx, dy, n);
        cudaDeviceSynchronize();
        cudaMemcpy(hy2, dy, nb, cudaMemcpyDeviceToHost);
        if (!zkg_compare_f32_det(hy1, hy2, n, 1e-5)) det_ok = false;
    }
    for (int i = 0; i < n; ++i) gt[i] = hy1[i];
    ZkgMetrics m = zkg_compare_f64(gt, ex, n, 1e-4, 1e-4, 0.9999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dx); cudaFree(dy);
    std::free(hx); std::free(hy1); std::free(hy2); std::free(ex); std::free(gt);
    return m;
}
int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_reg(65536, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_reg(65539, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_reg(32771, 2, false, det_ok, immut_ok);
    ZkgMetrics ov = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int N = 8388608; size_t nb = static_cast<size_t>(N) * 4;
    float *dx, *dy;
    ZKG_CK_ALLOC(dx, nb); ZKG_CK_ALLOC(dy, nb);
    cudaMemset(dx, 0x3C, nb);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return k2c_silu_f32(nullptr, dx, dy, N); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dx, dy, N); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dx); cudaFree(dy);
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, ov,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, ov.nan_inf_count),
                  cand_ms, ref_ms, (double)N * 8.0, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 9. r0_cuda_row_sum_f32 (train) ---
    _cuda_task(
        task_id="r0_cuda_row_sum_f32",
        skill="cuda_bw_fusion",
        split="train",
        difficulty=1,
        title="Row-Wise FP32 Sum Reduction",
        entrypoint="k2c_row_sum_f32",
        c_abi_header=r"""
extern "C" int k2c_row_sum_f32(void* stream, const float* x, float* out, int R, int D);
""",
        prompt_spec=r"""
Implement a standalone CUDA C++ kernel exporting `k2c_row_sum_f32`.
{hardware_spec}
Math: for each row `r` in `[0, R)`, `out[r] = sum_{d=0..D-1} x[r * D + d]`.
Use one block per row with shared-memory or warp-shuffle reduction; support arbitrary `R >= 1, D >= 1`.
""",
        bytes_per_call_formula="R * D * 4 + R * 4",
        bench_shape_desc="R=4096, D=1024 (FP32)",
        atol=1e-3,
        reference_solution=r"""
#include <cuda_runtime.h>

namespace {

__global__ void k_row_sum_f32(const float* __restrict__ x, float* __restrict__ out, int D) {
    __shared__ float smem[256];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* xr = x + static_cast<size_t>(row) * D;
    float acc = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) acc += xr[d];
    smem[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out[row] = smem[0];
}

}  // namespace

extern "C" int k2c_row_sum_f32(void* stream, const float* x, float* out, int R, int D) {
    if (!x || !out || R <= 0 || D <= 0) return -1;
    k_row_sum_f32<<<R, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, out, D);
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int k2c_row_sum_f32(void*, const float*, float*, int, int);
extern "C" int ZKG_REF_FN(void*, const float*, float*, int, int);

static ZkgMetrics run_reg(int R, int D, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t n = static_cast<size_t>(R) * D;
    float *hx = (float*)std::malloc(n * 4), *ho1 = (float*)std::malloc(R * 4), *ho2 = (float*)std::malloc(R * 4);
    double *ex = (double*)std::malloc(R * 8), *gt = (double*)std::malloc(R * 8);
    zkg_fill_f32(hx, n, 157ULL + regime * 7, regime);
    for (int r = 0; r < R; ++r) {
        double s = 0.0;
        for (int d = 0; d < D; ++d) s += hx[static_cast<size_t>(r) * D + d];
        ex[r] = s;
    }
    uint64_t cx = zkg_fnv1a(hx, n * 4);
    float *dx, *dout;
    cudaMalloc(&dx, n * 4); cudaMalloc(&dout, R * 4);
    cudaMemcpy(dx, hx, n * 4, cudaMemcpyHostToDevice);
    zkg_poison_buf(dout, R * 4, 0x7F);
    int rc = k2c_row_sum_f32(nullptr, dx, dout, R, D);
    cudaDeviceSynchronize();
    cudaMemcpy(ho1, dout, R * 4, cudaMemcpyDeviceToHost);
    float* chk = (float*)std::malloc(n * 4);
    cudaMemcpy(chk, dx, n * 4, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, n * 4) != cx) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dout, R * 4, 0xBF);
        rc |= k2c_row_sum_f32(nullptr, dx, dout, R, D);
        cudaDeviceSynchronize();
        cudaMemcpy(ho2, dout, R * 4, cudaMemcpyDeviceToHost);
        if (!zkg_compare_f32_det(ho1, ho2, R, 1e-4)) det_ok = false;
    }
    for (int r = 0; r < R; ++r) gt[r] = ho1[r];
    ZkgMetrics m = zkg_compare_f64(gt, ex, R, 1e-3, 1e-4, 0.9999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dx); cudaFree(dout);
    std::free(hx); std::free(ho1); std::free(ho2); std::free(ex); std::free(gt);
    return m;
}
int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_reg(256, 512, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_reg(137, 517, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_reg(128, 333, 2, false, det_ok, immut_ok);
    ZkgMetrics ov = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int R = 4096, D = 1024; size_t n = static_cast<size_t>(R) * D;
    float *dx, *dout;
    ZKG_CK_ALLOC(dx, n * 4); ZKG_CK_ALLOC(dout, R * 4);
    cudaMemset(dx, 0x3C, n * 4);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return k2c_row_sum_f32(nullptr, dx, dout, R, D); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dx, dout, R, D); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dx); cudaFree(dout);
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, ov,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, ov.nan_inf_count),
                  cand_ms, ref_ms, (double)n * 4.0 + R * 4.0, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 10. r0_cuda_residual_add_bf16_val (val) ---
    _cuda_task(
        task_id="r0_cuda_residual_add_bf16_val",
        skill="cuda_bw_fusion",
        split="val",
        difficulty=1,
        title="Elementwise BF16 Residual Add",
        entrypoint="k2c_residual_add_bf16",
        c_abi_header=r"""
extern "C" int k2c_residual_add_bf16(void* stream, const void* a, const void* b, void* y, int n);
""",
        prompt_spec=r"""
Implement a standalone CUDA C++ kernel exporting `k2c_residual_add_bf16`.
{hardware_spec}
Math (BF16 I/O, FP32 add): `y[i] = bf16(float(a[i]) + float(b[i]))` for `0 <= i < n`.
Support arbitrary `n >= 1`, do not mutate `a`/`b`, return `0` on success.
""",
        bytes_per_call_formula="n * 6",
        bench_shape_desc="n=8388608 (BF16)",
        atol=2e-2,
        reference_solution=r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {

__global__ void k_res_add_bf16(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b, __nv_bfloat16* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = __float2bfloat16_rn(__bfloat162float(a[i]) + __bfloat162float(b[i]));
    }
}

}  // namespace

extern "C" int k2c_residual_add_bf16(void* stream, const void* a, const void* b, void* y, int n) {
    if (!a || !b || !y || n <= 0) return -1;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    k_res_add_bf16<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(a),
        static_cast<const __nv_bfloat16*>(b),
        static_cast<__nv_bfloat16*>(y),
        n
    );
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int k2c_residual_add_bf16(void*, const void*, const void*, void*, int);
extern "C" int ZKG_REF_FN(void*, const void*, const void*, void*, int);

static ZkgMetrics run_reg(int n, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t nb = static_cast<size_t>(n) * 2;
    __nv_bfloat16 *ha = (__nv_bfloat16*)std::malloc(nb), *hb = (__nv_bfloat16*)std::malloc(nb);
    __nv_bfloat16 *hy1 = (__nv_bfloat16*)std::malloc(nb), *hy2 = (__nv_bfloat16*)std::malloc(nb);
    double *ex = (double*)std::malloc(n * 8), *gt = (double*)std::malloc(n * 8);
    zkg_fill_bf16(ha, n, 163ULL + regime * 7, regime);
    zkg_fill_bf16(hb, n, 167ULL + regime * 11, regime);
    for (int i = 0; i < n; ++i) ex[i] = (double)zkg_b2f(ha[i]) + (double)zkg_b2f(hb[i]);
    uint64_t ca = zkg_fnv1a(ha, nb), cb = zkg_fnv1a(hb, nb);
    __nv_bfloat16 *da, *db, *dy;
    cudaMalloc(&da, nb); cudaMalloc(&db, nb); cudaMalloc(&dy, nb);
    cudaMemcpy(da, ha, nb, cudaMemcpyHostToDevice); cudaMemcpy(db, hb, nb, cudaMemcpyHostToDevice);
    zkg_poison_buf(dy, nb, 0x7F);
    int rc = k2c_residual_add_bf16(nullptr, da, db, dy, n);
    cudaDeviceSynchronize();
    cudaMemcpy(hy1, dy, nb, cudaMemcpyDeviceToHost);
    void* chk = std::malloc(nb);
    cudaMemcpy(chk, da, nb, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nb) != ca) immut_ok = false;
    cudaMemcpy(chk, db, nb, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nb) != cb) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dy, nb, 0xBF);
        rc |= k2c_residual_add_bf16(nullptr, da, db, dy, n);
        cudaDeviceSynchronize();
        cudaMemcpy(hy2, dy, nb, cudaMemcpyDeviceToHost);
        if (!zkg_compare_bf16_exact_det(hy1, hy2, n)) det_ok = false;
    }
    for (int i = 0; i < n; ++i) gt[i] = zkg_b2f(hy1[i]);
    ZkgMetrics m = zkg_compare_f64(gt, ex, n, 2e-2, 1e-2, 0.9999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(da); cudaFree(db); cudaFree(dy);
    std::free(ha); std::free(hb); std::free(hy1); std::free(hy2); std::free(ex); std::free(gt);
    return m;
}
int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_reg(65536, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_reg(65539, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_reg(32771, 2, false, det_ok, immut_ok);
    ZkgMetrics ov = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int N = 8388608; size_t nb = static_cast<size_t>(N) * 2;
    __nv_bfloat16 *da, *db, *dy;
    ZKG_CK_ALLOC(da, nb); ZKG_CK_ALLOC(db, nb); ZKG_CK_ALLOC(dy, nb);
    cudaMemset(da, 0x3C, nb); cudaMemset(db, 0x3C, nb);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return k2c_residual_add_bf16(nullptr, da, db, dy, N); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, da, db, dy, N); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(da); cudaFree(db); cudaFree(dy);
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, ov,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, ov.nan_inf_count),
                  cand_ms, ref_ms, (double)N * 6.0, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 11. r0_cuda_square_scale_f32_val (val) ---
    _cuda_task(
        task_id="r0_cuda_square_scale_f32_val",
        skill="cuda_bw_fusion",
        split="val",
        difficulty=1,
        title="Elementwise FP32 Square and Scale",
        entrypoint="k2c_square_scale_f32",
        c_abi_header=r"""
extern "C" int k2c_square_scale_f32(void* stream, const float* x, float* y, float alpha, int n);
""",
        prompt_spec=r"""
Implement a standalone CUDA C++ kernel exporting `k2c_square_scale_f32`.
{hardware_spec}
Math: `y[i] = alpha * x[i] * x[i]` for `0 <= i < n`.
Support arbitrary `n >= 1`, do not mutate `x`, return `0` on success.
""",
        bytes_per_call_formula="n * 8",
        bench_shape_desc="n=8388608, alpha=0.5 (FP32)",
        atol=1e-5,
        reference_solution=r"""
#include <cuda_runtime.h>

namespace {

__global__ void k_square_scale_f32(const float* __restrict__ x, float* __restrict__ y, float alpha, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        y[i] = alpha * v * v;
    }
}

}  // namespace

extern "C" int k2c_square_scale_f32(void* stream, const float* x, float* y, float alpha, int n) {
    if (!x || !y || n <= 0) return -1;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    k_square_scale_f32<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(x, y, alpha, n);
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int k2c_square_scale_f32(void*, const float*, float*, float, int);
extern "C" int ZKG_REF_FN(void*, const float*, float*, float, int);

static ZkgMetrics run_reg(int n, float alpha, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t nb = static_cast<size_t>(n) * 4;
    float *hx = (float*)std::malloc(nb), *hy1 = (float*)std::malloc(nb), *hy2 = (float*)std::malloc(nb);
    double *ex = (double*)std::malloc(n * 8), *gt = (double*)std::malloc(n * 8);
    zkg_fill_f32(hx, n, 173ULL + regime * 7, regime);
    for (int i = 0; i < n; ++i) ex[i] = (double)alpha * (double)hx[i] * (double)hx[i];
    uint64_t cx = zkg_fnv1a(hx, nb);
    float *dx, *dy;
    cudaMalloc(&dx, nb); cudaMalloc(&dy, nb);
    cudaMemcpy(dx, hx, nb, cudaMemcpyHostToDevice);
    zkg_poison_buf(dy, nb, 0x7F);
    int rc = k2c_square_scale_f32(nullptr, dx, dy, alpha, n);
    cudaDeviceSynchronize();
    cudaMemcpy(hy1, dy, nb, cudaMemcpyDeviceToHost);
    float* chk = (float*)std::malloc(nb);
    cudaMemcpy(chk, dx, nb, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nb) != cx) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dy, nb, 0xBF);
        rc |= k2c_square_scale_f32(nullptr, dx, dy, alpha, n);
        cudaDeviceSynchronize();
        cudaMemcpy(hy2, dy, nb, cudaMemcpyDeviceToHost);
        if (!zkg_compare_f32_det(hy1, hy2, n, 1e-6)) det_ok = false;
    }
    for (int i = 0; i < n; ++i) gt[i] = hy1[i];
    ZkgMetrics m = zkg_compare_f64(gt, ex, n, 1e-5, 1e-5, 0.9999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dx); cudaFree(dy);
    std::free(hx); std::free(hy1); std::free(hy2); std::free(ex); std::free(gt);
    return m;
}
int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_reg(65536, 0.5f, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_reg(65539, -1.25f, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_reg(32773, 0.2f, 2, false, det_ok, immut_ok);
    ZkgMetrics ov = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int N = 8388608; size_t nb = static_cast<size_t>(N) * 4;
    float *dx, *dy;
    ZKG_CK_ALLOC(dx, nb); ZKG_CK_ALLOC(dy, nb);
    cudaMemset(dx, 0x3C, nb);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return k2c_square_scale_f32(nullptr, dx, dy, 0.5f, N); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dx, dy, 0.5f, N); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dx); cudaFree(dy);
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, ov,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, ov.nan_inf_count),
                  cand_ms, ref_ms, (double)N * 8.0, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 12. r0_cuda_row_max_f32_val (val) ---
    _cuda_task(
        task_id="r0_cuda_row_max_f32_val",
        skill="cuda_bw_fusion",
        split="val",
        difficulty=1,
        title="Row-Wise FP32 Max Reduction",
        entrypoint="k2c_row_max_f32",
        c_abi_header=r"""
extern "C" int k2c_row_max_f32(void* stream, const float* x, float* out, int R, int D);
""",
        prompt_spec=r"""
Implement a standalone CUDA C++ kernel exporting `k2c_row_max_f32`.
{hardware_spec}
Math: for each row `r` in `[0, R)`, `out[r] = max_{d=0..D-1} x[r * D + d]`.
Initialize accumulator to `-INFINITY` (NOT `0.0f`!) so all-negative rows work; support arbitrary `R >= 1, D >= 1`.
""",
        bytes_per_call_formula="R * D * 4 + R * 4",
        bench_shape_desc="R=4096, D=1024 (FP32)",
        atol=1e-6,
        reference_solution=r"""
#include <cuda_runtime.h>
#include <cmath>

namespace {

__global__ void k_row_max_f32(const float* __restrict__ x, float* __restrict__ out, int D) {
    __shared__ float smem[256];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* xr = x + static_cast<size_t>(row) * D;
    float mx = -INFINITY;
    for (int d = tid; d < D; d += blockDim.x) mx = fmaxf(mx, xr[d]);
    smem[tid] = mx;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
        __syncthreads();
    }
    if (tid == 0) out[row] = smem[0];
}

}  // namespace

extern "C" int k2c_row_max_f32(void* stream, const float* x, float* out, int R, int D) {
    if (!x || !out || R <= 0 || D <= 0) return -1;
    k_row_max_f32<<<R, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, out, D);
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int k2c_row_max_f32(void*, const float*, float*, int, int);
extern "C" int ZKG_REF_FN(void*, const float*, float*, int, int);

static ZkgMetrics run_reg(int R, int D, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t n = static_cast<size_t>(R) * D;
    float *hx = (float*)std::malloc(n * 4), *ho1 = (float*)std::malloc(R * 4), *ho2 = (float*)std::malloc(R * 4);
    double *ex = (double*)std::malloc(R * 8), *gt = (double*)std::malloc(R * 8);
    zkg_fill_f32(hx, n, 179ULL + regime * 7, regime);
    if (regime == 2) for (size_t i = 0; i < n; ++i) hx[i] -= 10.0f;  // all-negative row stress!
    for (int r = 0; r < R; ++r) {
        double mx = hx[static_cast<size_t>(r) * D];
        for (int d = 1; d < D; ++d) mx = std::max(mx, (double)hx[static_cast<size_t>(r) * D + d]);
        ex[r] = mx;
    }
    uint64_t cx = zkg_fnv1a(hx, n * 4);
    float *dx, *dout;
    cudaMalloc(&dx, n * 4); cudaMalloc(&dout, R * 4);
    cudaMemcpy(dx, hx, n * 4, cudaMemcpyHostToDevice);
    zkg_poison_buf(dout, R * 4, 0x7F);
    int rc = k2c_row_max_f32(nullptr, dx, dout, R, D);
    cudaDeviceSynchronize();
    cudaMemcpy(ho1, dout, R * 4, cudaMemcpyDeviceToHost);
    float* chk = (float*)std::malloc(n * 4);
    cudaMemcpy(chk, dx, n * 4, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, n * 4) != cx) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dout, R * 4, 0xBF);
        rc |= k2c_row_max_f32(nullptr, dx, dout, R, D);
        cudaDeviceSynchronize();
        cudaMemcpy(ho2, dout, R * 4, cudaMemcpyDeviceToHost);
        if (!zkg_compare_f32_det(ho1, ho2, R, 1e-6)) det_ok = false;
    }
    for (int r = 0; r < R; ++r) gt[r] = ho1[r];
    ZkgMetrics m = zkg_compare_f64(gt, ex, R, 1e-6, 1e-6, 0.99999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dx); cudaFree(dout);
    std::free(hx); std::free(ho1); std::free(ho2); std::free(ex); std::free(gt);
    return m;
}
int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_reg(256, 512, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_reg(137, 517, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_reg(128, 333, 2, false, det_ok, immut_ok);
    ZkgMetrics ov = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int R = 4096, D = 1024; size_t n = static_cast<size_t>(R) * D;
    float *dx, *dout;
    ZKG_CK_ALLOC(dx, n * 4); ZKG_CK_ALLOC(dout, R * 4);
    cudaMemset(dx, 0x3C, n * 4);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return k2c_row_max_f32(nullptr, dx, dout, R, D); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dx, dout, R, D); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dx); cudaFree(dout);
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, ov,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, ov.nan_inf_count),
                  cand_ms, ref_ms, (double)n * 4.0 + R * 4.0, rc_c | rc_r);
    return 0;
}
""",
    ),
)


_RUNG0_ZIG_TASKS: tuple[KernelSkillTask, ...] = (
    # --- 13. r0_zig_slice_sum_f32 (train) ---
    _czig_task(
        task_id="r0_zig_slice_sum_f32",
        split="train",
        difficulty=1,
        title="Zig Slice Sum (f32 -> f64)",
        required_symbols=("sliceSumF32",),
        zig_signature="pub fn sliceSumF32(xs: []const f32) f64;",
        prompt_spec="Implement `sliceSumF32` in pure Zig 0.14.1 returning the exact sum of `xs` accumulated in `f64` (0.0 if empty). Zero heap allocations.",
        bytes_per_call_formula="16384",
        bench_shape_desc="4096 f32 elements",
        reference_solution=r"""
pub fn sliceSumF32(xs: []const f32) f64 {
    var acc: f64 = 0.0;
    for (xs) |v| acc += @as(f64, v);
    return acc;
}
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn benchFn(comptime Mod: type, xs: []const f32, iters: usize) u64 {
    var t = std.time.Timer.start() catch return 1;
    var acc: f64 = 0.0;
    for (0..iters) |_| acc += Mod.sliceSumF32(xs);
    std.mem.doNotOptimizeAway(&acc);
    return t.read();
}
test "r0_zig_slice_sum_f32" {
    var rng: u64 = 11;
    var a0: [256]f32 = undefined;
    var a1: [259]f32 = undefined;
    var a2: [128]f32 = undefined;
    for (&a0) |*v| v.* = zkgRandF32(&rng, 1.0);
    for (&a1) |*v| v.* = zkgRandF32(&rng, 2.0);
    for (&a2, 0..) |*v, i| v.* = if ((i & 1) == 0) 100.0 else -99.99;
    const g0 = [_]f64{ cand.sliceSumF32(&a0) };
    const e0 = [_]f64{ ref.sliceSumF32(&a0) };
    const m0 = zkgCmpSlices(&g0, &e0, 1e-6, 1e-6, 0.9999);
    const g1 = [_]f64{ cand.sliceSumF32(&a1), cand.sliceSumF32(&[_]f32{}) };
    const e1 = [_]f64{ ref.sliceSumF32(&a1), 0.0 };
    const m1 = zkgCmpSlices(&g1, &e1, 1e-6, 1e-6, 0.9999);
    const g2 = [_]f64{ cand.sliceSumF32(&a2) };
    const e2 = [_]f64{ ref.sliceSumF32(&a2) };
    const m2 = zkgCmpSlices(&g2, &e2, 1e-6, 1e-6, 0.9999);
    const ov = zkgMergeCmp(zkgMergeCmp(m0, m1), m2);
    const det = cand.sliceSumF32(&a0) == cand.sliceSumF32(&a0);
    const iters: usize = 2000;
    var xb: [4096]f32 = undefined;
    for (&xb) |*v| v.* = zkgRandF32(&rng, 1.0);
    _ = benchFn(cand, &xb, 50);
    _ = benchFn(ref, &xb, 50);
    var c_ns: [5]u64 = undefined;
    var r_ns: [5]u64 = undefined;
    for (0..5) |i| { c_ns[i] = benchFn(cand, &xb, iters); r_ns[i] = benchFn(ref, &xb, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64));
    std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    zkgEmit(m0.ok, m1.ok, m2.ok, det, true, ov, @as(f64, @floatFromInt(c_ns[2])) / iters, @as(f64, @floatFromInt(r_ns[2])) / iters);
    try std.testing.expect(ov.ok and det);
}
""",
    ),
    # --- 14. r0_zig_dot_f32 (train) ---
    _czig_task(
        task_id="r0_zig_dot_f32",
        split="train",
        difficulty=1,
        title="Zig Dot Product (f32 -> f32)",
        required_symbols=("dotF32",),
        zig_signature="pub fn dotF32(a: []const f32, b: []const f32) f32;",
        prompt_spec="Implement `dotF32` in pure Zig 0.14.1 returning the dot product of `a` and `b` accumulated in `f64` and cast to `f32` (use `n = @min(a.len, b.len)`, return 0.0 if empty).",
        bytes_per_call_formula="32768",
        bench_shape_desc="4096 f32 pairs",
        reference_solution=r"""
pub fn dotF32(a: []const f32, b: []const f32) f32 {
    const n = @min(a.len, b.len);
    var acc: f64 = 0.0;
    for (0..n) |i| {
        acc += @as(f64, a[i]) * @as(f64, b[i]);
    }
    return @floatCast(acc);
}
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn benchFn(comptime Mod: type, a: []const f32, b: []const f32, iters: usize) u64 {
    var t = std.time.Timer.start() catch return 1;
    var acc: f32 = 0.0;
    for (0..iters) |_| acc += Mod.dotF32(a, b);
    std.mem.doNotOptimizeAway(&acc);
    return t.read();
}
test "r0_zig_dot_f32" {
    var rng: u64 = 23;
    var a0: [256]f32 = undefined; var b0: [256]f32 = undefined;
    var a1: [259]f32 = undefined; var b1: [257]f32 = undefined;
    var a2: [128]f32 = undefined; var b2: [128]f32 = undefined;
    for (&a0, &b0) |*x, *y| { x.* = zkgRandF32(&rng, 1.0); y.* = zkgRandF32(&rng, 1.0); }
    for (&a1) |*x| x.* = zkgRandF32(&rng, 1.5);
    for (&b1) |*y| y.* = zkgRandF32(&rng, 1.5);
    for (&a2, &b2, 0..) |*x, *y, i| { x.* = if ((i & 1) == 0) 5.0 else -1e-2; y.* = if ((i & 1) == 0) -3.0 else 4.0; }
    const m0 = zkgCmpSlices(&[_]f64{cand.dotF32(&a0, &b0)}, &[_]f64{ref.dotF32(&a0, &b0)}, 1e-4, 1e-4, 0.9999);
    const m1 = zkgCmpSlices(&[_]f64{cand.dotF32(&a1, &b1), cand.dotF32(&[_]f32{}, &[_]f32{})}, &[_]f64{ref.dotF32(&a1, &b1), 0.0}, 1e-4, 1e-4, 0.9999);
    const m2 = zkgCmpSlices(&[_]f64{cand.dotF32(&a2, &b2)}, &[_]f64{ref.dotF32(&a2, &b2)}, 1e-3, 1e-4, 0.9999);
    const ov = zkgMergeCmp(zkgMergeCmp(m0, m1), m2);
    const det = cand.dotF32(&a0, &b0) == cand.dotF32(&a0, &b0);
    const iters: usize = 2000;
    var xb: [4096]f32 = undefined; var yb: [4096]f32 = undefined;
    for (&xb, &yb) |*x, *y| { x.* = zkgRandF32(&rng, 1.0); y.* = zkgRandF32(&rng, 1.0); }
    _ = benchFn(cand, &xb, &yb, 50); _ = benchFn(ref, &xb, &yb, 50);
    var c_ns: [5]u64 = undefined; var r_ns: [5]u64 = undefined;
    for (0..5) |i| { c_ns[i] = benchFn(cand, &xb, &yb, iters); r_ns[i] = benchFn(ref, &xb, &yb, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64)); std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    zkgEmit(m0.ok, m1.ok, m2.ok, det, true, ov, @as(f64, @floatFromInt(c_ns[2])) / iters, @as(f64, @floatFromInt(r_ns[2])) / iters);
    try std.testing.expect(ov.ok and det);
}
""",
    ),
    # --- 15. r0_zig_argmax_f32 (train) ---
    _czig_task(
        task_id="r0_zig_argmax_f32",
        split="train",
        difficulty=1,
        title="Zig Argmax Over f32 Slice",
        required_symbols=("argmaxF32",),
        zig_signature="pub fn argmaxF32(xs: []const f32) ?usize;",
        prompt_spec="Implement `argmaxF32` in pure Zig 0.14.1 returning the index of the maximum element (`null` if empty; earliest index on ties). Works on all-negative slices.",
        bytes_per_call_formula="16384",
        bench_shape_desc="4096 f32 elements",
        reference_solution=r"""
pub fn argmaxF32(xs: []const f32) ?usize {
    if (xs.len == 0) return null;
    var best_idx: usize = 0;
    var best_val: f32 = xs[0];
    for (xs[1..], 1..) |v, i| {
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }
    return best_idx;
}
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn benchFn(comptime Mod: type, xs: []const f32, iters: usize) u64 {
    var t = std.time.Timer.start() catch return 1;
    var acc: usize = 0;
    for (0..iters) |_| acc +%= Mod.argmaxF32(xs) orelse 0;
    std.mem.doNotOptimizeAway(&acc);
    return t.read();
}
test "r0_zig_argmax_f32" {
    var rng: u64 = 31;
    var a0: [256]f32 = undefined; var a1: [17]f32 = undefined;
    for (&a0) |*v| v.* = zkgRandF32(&rng, 5.0);
    for (&a1) |*v| v.* = -10.0;
    a1[9] = -2.0; a1[14] = -2.0;  // tie at 9 vs 14 -> must pick 9
    const p0 = cand.argmaxF32(&a0) == ref.argmaxF32(&a0);
    const p1 = (cand.argmaxF32(&a1) == @as(?usize, 9)) and (cand.argmaxF32(&[_]f32{}) == null);
    const single = [_]f32{-42.0};
    const p2 = cand.argmaxF32(&single) == @as(?usize, 0);
    const ok = p0 and p1 and p2;
    const m = ZkgCmp{ .cos_sim = if (ok) 1.0 else 0.0, .max_abs_err = if (ok) 0.0 else 1.0, .rel_l2_err = 0.0, .nan_inf_count = 0, .worst_idx = -1, .ok = ok };
    const iters: usize = 2000;
    var xb: [4096]f32 = undefined;
    for (&xb) |*v| v.* = zkgRandF32(&rng, 10.0);
    _ = benchFn(cand, &xb, 50); _ = benchFn(ref, &xb, 50);
    var c_ns: [5]u64 = undefined; var r_ns: [5]u64 = undefined;
    for (0..5) |i| { c_ns[i] = benchFn(cand, &xb, iters); r_ns[i] = benchFn(ref, &xb, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64)); std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    zkgEmit(p0, p1, p2, true, true, m, @as(f64, @floatFromInt(c_ns[2])) / iters, @as(f64, @floatFromInt(r_ns[2])) / iters);
    try std.testing.expect(ok);
}
""",
    ),
    # --- 16. r0_zig_align_up (train) ---
    _czig_task(
        task_id="r0_zig_align_up",
        split="train",
        difficulty=1,
        title="Zig Checked Power-of-Two alignUp",
        required_symbols=("alignUp",),
        zig_signature="pub fn alignUp(value: usize, alignment: usize) error{Overflow,InvalidAlignment}!usize;",
        prompt_spec="Implement `alignUp` in pure Zig 0.14.1. Return `error.InvalidAlignment` if `alignment == 0` or not a power of two; return `error.Overflow` on `usize` overflow; else smallest multiple of `alignment` >= `value`.",
        bytes_per_call_formula="16384",
        bench_shape_desc="10000 alignUp calls",
        reference_solution=r"""
const std = @import("std");

pub fn alignUp(value: usize, alignment: usize) error{ Overflow, InvalidAlignment }!usize {
    if (alignment == 0 or (alignment & (alignment - 1)) != 0) return error.InvalidAlignment;
    const mask = alignment - 1;
    const bumped = try std.math.add(usize, value, mask);
    return bumped & ~mask;
}
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn benchFn(comptime Mod: type, iters: usize) u64 {
    var t = std.time.Timer.start() catch return 1;
    var acc: usize = 0;
    for (0..iters) |i| acc +%= Mod.alignUp(i * 13 + 7, 256) catch 0;
    std.mem.doNotOptimizeAway(&acc);
    return t.read();
}
test "r0_zig_align_up" {
    var p0 = true;
    for ([_]usize{ 0, 1, 63, 64, 65, 255, 256, 4097 }) |v| {
        if ((cand.alignUp(v, 64) catch 0) != (ref.alignUp(v, 64) catch 0)) p0 = false;
    }
    var p1 = true;
    if ((cand.alignUp(13, 1) catch 0) != 13) p1 = false;
    if ((cand.alignUp(1025, 256) catch 0) != 1280) p1 = false;
    var p2 = true;
    if (cand.alignUp(std.math.maxInt(usize) - 2, 16)) |_| { p2 = false; } else |e| { if (e != error.Overflow) p2 = false; }
    if (cand.alignUp(10, 0)) |_| { p2 = false; } else |e| { if (e != error.InvalidAlignment) p2 = false; }
    if (cand.alignUp(10, 3)) |_| { p2 = false; } else |e| { if (e != error.InvalidAlignment) p2 = false; }
    const ok = p0 and p1 and p2;
    const m = ZkgCmp{ .cos_sim = if (ok) 1.0 else 0.0, .max_abs_err = if (ok) 0.0 else 1.0, .rel_l2_err = 0.0, .nan_inf_count = 0, .worst_idx = -1, .ok = ok };
    const iters: usize = 10000;
    _ = benchFn(cand, 200); _ = benchFn(ref, 200);
    var c_ns: [5]u64 = undefined; var r_ns: [5]u64 = undefined;
    for (0..5) |i| { c_ns[i] = benchFn(cand, iters); r_ns[i] = benchFn(ref, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64)); std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    zkgEmit(p0, p1, p2, true, true, m, @as(f64, @floatFromInt(c_ns[2])) / iters, @as(f64, @floatFromInt(r_ns[2])) / iters);
    try std.testing.expect(ok);
}
""",
    ),
    # --- 17. r0_zig_prefix_sum_i64 (train) ---
    _czig_task(
        task_id="r0_zig_prefix_sum_i64",
        split="train",
        difficulty=1,
        title="Zig Inclusive Prefix Sum (i64)",
        required_symbols=("prefixSumI64",),
        zig_signature="pub fn prefixSumI64(src: []const i64, dst: []i64) void;",
        prompt_spec="Implement `prefixSumI64` in pure Zig 0.14.1 writing the inclusive prefix sum of `src` into `dst` (process `n = @min(src.len, dst.len)`, wrapping add `+%`). Zero heap allocations.",
        bytes_per_call_formula="32768",
        bench_shape_desc="2048 i64 elements",
        reference_solution=r"""
pub fn prefixSumI64(src: []const i64, dst: []i64) void {
    const n = @min(src.len, dst.len);
    var acc: i64 = 0;
    for (0..n) |i| {
        acc +%= src[i];
        dst[i] = acc;
    }
}
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn benchFn(comptime Mod: type, src: []const i64, dst: []i64, iters: usize) u64 {
    var t = std.time.Timer.start() catch return 1;
    for (0..iters) |_| { Mod.prefixSumI64(src, dst); std.mem.doNotOptimizeAway(dst.ptr); }
    return t.read();
}
test "r0_zig_prefix_sum_i64" {
    var s0: [256]i64 = undefined; var c0: [256]i64 = undefined; var r0: [256]i64 = undefined;
    var s1: [19]i64 = undefined; var c1: [19]i64 = undefined; var r1: [19]i64 = undefined;
    for (&s0, 0..) |*v, i| v.* = @as(i64, @intCast(i)) - 100;
    for (&s1, 0..) |*v, i| v.* = @as(i64, @intCast(i * 3)) - 25;
    cand.prefixSumI64(&s0, &c0); ref.prefixSumI64(&s0, &r0);
    cand.prefixSumI64(&s1, &c1); ref.prefixSumI64(&s1, &r1);
    const p0 = std.mem.eql(i64, &c0, &r0);
    const p1 = std.mem.eql(i64, &c1, &r1);
    var emp: [0]i64 = .{};
    cand.prefixSumI64(&emp, &emp);
    const s2 = [_]i64{ -5, 10, -20, 100, -75 };
    var c2: [5]i64 = undefined; var r2: [5]i64 = undefined;
    cand.prefixSumI64(&s2, &c2); ref.prefixSumI64(&s2, &r2);
    const p2 = std.mem.eql(i64, &c2, &r2);
    const ok = p0 and p1 and p2;
    const m = ZkgCmp{ .cos_sim = if (ok) 1.0 else 0.0, .max_abs_err = if (ok) 0.0 else 1.0, .rel_l2_err = 0.0, .nan_inf_count = 0, .worst_idx = -1, .ok = ok };
    const iters: usize = 2000;
    var sb: [2048]i64 = undefined; var db: [2048]i64 = undefined;
    for (&sb, 0..) |*v, i| v.* = @intCast(i);
    _ = benchFn(cand, &sb, &db, 50); _ = benchFn(ref, &sb, &db, 50);
    var c_ns: [5]u64 = undefined; var r_ns: [5]u64 = undefined;
    for (0..5) |i| { c_ns[i] = benchFn(cand, &sb, &db, iters); r_ns[i] = benchFn(ref, &sb, &db, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64)); std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    zkgEmit(p0, p1, p2, true, true, m, @as(f64, @floatFromInt(c_ns[2])) / iters, @as(f64, @floatFromInt(r_ns[2])) / iters);
    try std.testing.expect(ok);
}
""",
    ),
    # --- 18. r0_zig_l2_norm_f32 (train) ---
    _czig_task(
        task_id="r0_zig_l2_norm_f32",
        split="train",
        difficulty=1,
        title="Zig L2 Norm of f32 Slice",
        required_symbols=("l2NormF32",),
        zig_signature="pub fn l2NormF32(xs: []const f32) f64;",
        prompt_spec="Implement `l2NormF32` in pure Zig 0.14.1 returning `sqrt(sum(xs[i]^2))` accumulated in `f64` (0.0 if empty). Zero heap allocations.",
        bytes_per_call_formula="16384",
        bench_shape_desc="4096 f32 elements",
        reference_solution=r"""
const std = @import("std");

pub fn l2NormF32(xs: []const f32) f64 {
    var ss: f64 = 0.0;
    for (xs) |v| {
        const d: f64 = v;
        ss += d * d;
    }
    return @sqrt(ss);
}
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn benchFn(comptime Mod: type, xs: []const f32, iters: usize) u64 {
    var t = std.time.Timer.start() catch return 1;
    var acc: f64 = 0.0;
    for (0..iters) |_| acc += Mod.l2NormF32(xs);
    std.mem.doNotOptimizeAway(&acc);
    return t.read();
}
test "r0_zig_l2_norm_f32" {
    var rng: u64 = 41;
    var a0: [256]f32 = undefined; var a1: [13]f32 = undefined;
    for (&a0) |*v| v.* = zkgRandF32(&rng, 2.0);
    for (&a1) |*v| v.* = zkgRandF32(&rng, 0.5);
    const a2 = [_]f32{ 3.0, -4.0 };
    const m0 = zkgCmpSlices(&[_]f64{cand.l2NormF32(&a0)}, &[_]f64{ref.l2NormF32(&a0)}, 1e-6, 1e-6, 0.9999);
    const m1 = zkgCmpSlices(&[_]f64{cand.l2NormF32(&a1), cand.l2NormF32(&[_]f32{})}, &[_]f64{ref.l2NormF32(&a1), 0.0}, 1e-6, 1e-6, 0.9999);
    const m2 = zkgCmpSlices(&[_]f64{cand.l2NormF32(&a2)}, &[_]f64{5.0}, 1e-9, 1e-9, 0.99999);
    const ov = zkgMergeCmp(zkgMergeCmp(m0, m1), m2);
    const iters: usize = 2000;
    var xb: [4096]f32 = undefined;
    for (&xb) |*v| v.* = zkgRandF32(&rng, 1.0);
    _ = benchFn(cand, &xb, 50); _ = benchFn(ref, &xb, 50);
    var c_ns: [5]u64 = undefined; var r_ns: [5]u64 = undefined;
    for (0..5) |i| { c_ns[i] = benchFn(cand, &xb, iters); r_ns[i] = benchFn(ref, &xb, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64)); std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    zkgEmit(m0.ok, m1.ok, m2.ok, true, true, ov, @as(f64, @floatFromInt(c_ns[2])) / iters, @as(f64, @floatFromInt(r_ns[2])) / iters);
    try std.testing.expect(ov.ok);
}
""",
    ),
    # --- 19. r0_zig_clamp_slice_f32 (train) ---
    _czig_task(
        task_id="r0_zig_clamp_slice_f32",
        split="train",
        difficulty=1,
        title="Zig Clamp f32 Slice",
        required_symbols=("clampSliceF32",),
        zig_signature="pub fn clampSliceF32(src: []const f32, dst: []f32, lo: f32, hi: f32) void;",
        prompt_spec="Implement `clampSliceF32` in pure Zig 0.14.1 writing `std.math.clamp(src[i], lo, hi)` into `dst[i]` for `0 <= i < @min(src.len, dst.len)`. Do not mutate `src`.",
        bytes_per_call_formula="32768",
        bench_shape_desc="4096 f32 elements",
        reference_solution=r"""
const std = @import("std");

pub fn clampSliceF32(src: []const f32, dst: []f32, lo: f32, hi: f32) void {
    const n = @min(src.len, dst.len);
    for (0..n) |i| dst[i] = std.math.clamp(src[i], lo, hi);
}
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn benchFn(comptime Mod: type, src: []const f32, dst: []f32, iters: usize) u64 {
    var t = std.time.Timer.start() catch return 1;
    for (0..iters) |_| { Mod.clampSliceF32(src, dst, -1.0, 1.0); std.mem.doNotOptimizeAway(dst.ptr); }
    return t.read();
}
test "r0_zig_clamp_slice_f32" {
    var rng: u64 = 53;
    var s0: [256]f32 = undefined; var c0: [256]f32 = undefined; var r0: [256]f32 = undefined;
    var g0: [256]f64 = undefined; var e0: [256]f64 = undefined;
    for (&s0) |*v| v.* = zkgRandF32(&rng, 4.0);
    cand.clampSliceF32(&s0, &c0, -1.0, 1.0); ref.clampSliceF32(&s0, &r0, -1.0, 1.0);
    for (0..256) |i| { g0[i] = c0[i]; e0[i] = r0[i]; }
    const m0 = zkgCmpSlices(&g0, &e0, 1e-6, 1e-6, 0.9999);
    var s1: [17]f32 = undefined; var c1: [17]f32 = undefined; var r1: [17]f32 = undefined;
    var g1: [17]f64 = undefined; var e1: [17]f64 = undefined;
    for (&s1) |*v| v.* = zkgRandF32(&rng, 5.0);
    cand.clampSliceF32(&s1, &c1, -0.5, 2.5); ref.clampSliceF32(&s1, &r1, -0.5, 2.5);
    for (0..17) |i| { g1[i] = c1[i]; e1[i] = r1[i]; }
    const m1 = zkgCmpSlices(&g1, &e1, 1e-6, 1e-6, 0.9999);
    const s2 = [_]f32{ -100.0, 0.0, 100.0, -0.25 };
    var c2: [4]f32 = undefined;
    cand.clampSliceF32(&s2, &c2, -1.0, 1.0);
    const m2 = zkgCmpSlices(&[_]f64{ c2[0], c2[1], c2[2], c2[3] }, &[_]f64{ -1.0, 0.0, 1.0, -0.25 }, 1e-7, 1e-7, 0.99999);
    const ov = zkgMergeCmp(zkgMergeCmp(m0, m1), m2);
    const iters: usize = 2000;
    var sb: [4096]f32 = undefined; var db: [4096]f32 = undefined;
    for (&sb) |*v| v.* = zkgRandF32(&rng, 4.0);
    _ = benchFn(cand, &sb, &db, 50); _ = benchFn(ref, &sb, &db, 50);
    var c_ns: [5]u64 = undefined; var r_ns: [5]u64 = undefined;
    for (0..5) |i| { c_ns[i] = benchFn(cand, &sb, &db, iters); r_ns[i] = benchFn(ref, &sb, &db, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64)); std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    zkgEmit(m0.ok, m1.ok, m2.ok, true, true, ov, @as(f64, @floatFromInt(c_ns[2])) / iters, @as(f64, @floatFromInt(r_ns[2])) / iters);
    try std.testing.expect(ov.ok);
}
""",
    ),
    # --- 20. r0_zig_count_gt_f32 (train) ---
    _czig_task(
        task_id="r0_zig_count_gt_f32",
        split="train",
        difficulty=1,
        title="Zig Count Strictly Greater Than Threshold",
        required_symbols=("countGtF32",),
        zig_signature="pub fn countGtF32(xs: []const f32, threshold: f32) usize;",
        prompt_spec="Implement `countGtF32` in pure Zig 0.14.1 returning the number of elements strictly greater than `threshold` (`xs[i] > threshold`). Zero heap allocations.",
        bytes_per_call_formula="16384",
        bench_shape_desc="4096 f32 elements",
        reference_solution=r"""
pub fn countGtF32(xs: []const f32, threshold: f32) usize {
    var count: usize = 0;
    for (xs) |v| {
        if (v > threshold) count += 1;
    }
    return count;
}
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn benchFn(comptime Mod: type, xs: []const f32, iters: usize) u64 {
    var t = std.time.Timer.start() catch return 1;
    var acc: usize = 0;
    for (0..iters) |_| acc +%= Mod.countGtF32(xs, 0.25);
    std.mem.doNotOptimizeAway(&acc);
    return t.read();
}
test "r0_zig_count_gt_f32" {
    var rng: u64 = 61;
    var a0: [256]f32 = undefined;
    for (&a0) |*v| v.* = zkgRandF32(&rng, 2.0);
    const p0 = cand.countGtF32(&a0, 0.5) == ref.countGtF32(&a0, 0.5);
    const eq_arr = [_]f32{ 1.0, 1.0, 1.0001, 0.9999 };
    const p1 = (cand.countGtF32(&eq_arr, 1.0) == 1) and (cand.countGtF32(&[_]f32{}, 0.0) == 0);
    const p2 = cand.countGtF32(&a0, -100.0) == 256 and cand.countGtF32(&a0, 100.0) == 0;
    const ok = p0 and p1 and p2;
    const m = ZkgCmp{ .cos_sim = if (ok) 1.0 else 0.0, .max_abs_err = if (ok) 0.0 else 1.0, .rel_l2_err = 0.0, .nan_inf_count = 0, .worst_idx = -1, .ok = ok };
    const iters: usize = 2000;
    var xb: [4096]f32 = undefined;
    for (&xb) |*v| v.* = zkgRandF32(&rng, 2.0);
    _ = benchFn(cand, &xb, 50); _ = benchFn(ref, &xb, 50);
    var c_ns: [5]u64 = undefined; var r_ns: [5]u64 = undefined;
    for (0..5) |i| { c_ns[i] = benchFn(cand, &xb, iters); r_ns[i] = benchFn(ref, &xb, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64)); std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    zkgEmit(p0, p1, p2, true, true, m, @as(f64, @floatFromInt(c_ns[2])) / iters, @as(f64, @floatFromInt(r_ns[2])) / iters);
    try std.testing.expect(ok);
}
""",
    ),
    # --- 21. r0_zig_ring_fifo (train) ---
    _czig_task(
        task_id="r0_zig_ring_fifo",
        split="train",
        difficulty=1,
        title="Zig Fixed-Capacity u32 Ring FIFO (Zero Alloc)",
        required_symbols=("RingFifo",),
        zig_signature=r"""
pub const RingFifo = struct {
    buf: [64]u32 = [_]u32{0} ** 64,
    head: usize = 0,
    count: usize = 0,
    pub fn push(self: *RingFifo, val: u32) bool;
    pub fn pop(self: *RingFifo) ?u32;
    pub fn len(self: RingFifo) usize;
    pub fn isEmpty(self: RingFifo) bool;
};
""",
        prompt_spec="Implement fixed-capacity 64-element FIFO `RingFifo` in pure Zig 0.14.1 (zero heap allocations). `push` returns `false` when full (`count == 64`); `pop` returns `null` when empty; FIFO order must wrap cleanly.",
        bytes_per_call_formula="4096",
        bench_shape_desc="1000 push/pop wrap cycles",
        reference_solution=r"""
pub const RingFifo = struct {
    buf: [64]u32 = [_]u32{0} ** 64,
    head: usize = 0,
    count: usize = 0,

    pub fn push(self: *RingFifo, val: u32) bool {
        if (self.count == self.buf.len) return false;
        const tail = (self.head + self.count) % self.buf.len;
        self.buf[tail] = val;
        self.count += 1;
        return true;
    }

    pub fn pop(self: *RingFifo) ?u32 {
        if (self.count == 0) return null;
        const val = self.buf[self.head];
        self.head = (self.head + 1) % self.buf.len;
        self.count -= 1;
        return val;
    }

    pub fn len(self: RingFifo) usize {
        return self.count;
    }

    pub fn isEmpty(self: RingFifo) bool {
        return self.count == 0;
    }
};
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn benchFn(comptime Mod: type, iters: usize) u64 {
    var t = std.time.Timer.start() catch return 1;
    var q = Mod.RingFifo{};
    var acc: u32 = 0;
    for (0..iters) |i| {
        _ = q.push(@intCast(i));
        if ((i & 1) == 1) acc +%= q.pop() orelse 0;
        if (q.len() == 64) acc +%= q.pop() orelse 0;
    }
    std.mem.doNotOptimizeAway(&acc);
    return t.read();
}
test "r0_zig_ring_fifo" {
    var p0 = true;
    var q = cand.RingFifo{};
    if (!q.isEmpty() or q.pop() != null) p0 = false;
    for (0..64) |i| { if (!q.push(@intCast(i))) p0 = false; }
    if (q.push(999) or q.len() != 64) p0 = false;
    for (0..64) |i| { if (q.pop() != @as(?u32, @intCast(i))) p0 = false; }
    if (!q.isEmpty() or q.pop() != null) p0 = false;
    // Wraparound stress
    var p1 = true;
    var qc = cand.RingFifo{};
    var qr = ref.RingFifo{};
    for (0..250) |i| {
        const v: u32 = @intCast(i * 7 + 3);
        if (qc.push(v) != qr.push(v)) p1 = false;
        if (i % 3 == 0) {
            if (qc.pop() != qr.pop()) p1 = false;
        }
        if (qc.len() != qr.len()) p1 = false;
    }
    while (!qr.isEmpty()) { if (qc.pop() != qr.pop()) p1 = false; }
    const p2 = qc.isEmpty() and qc.pop() == null;
    const ok = p0 and p1 and p2;
    const m = ZkgCmp{ .cos_sim = if (ok) 1.0 else 0.0, .max_abs_err = if (ok) 0.0 else 1.0, .rel_l2_err = 0.0, .nan_inf_count = 0, .worst_idx = -1, .ok = ok };
    const iters: usize = 5000;
    _ = benchFn(cand, 200); _ = benchFn(ref, 200);
    var c_ns: [5]u64 = undefined; var r_ns: [5]u64 = undefined;
    for (0..5) |i| { c_ns[i] = benchFn(cand, iters); r_ns[i] = benchFn(ref, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64)); std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    zkgEmit(p0, p1, p2, true, true, m, @as(f64, @floatFromInt(c_ns[2])) / iters, @as(f64, @floatFromInt(r_ns[2])) / iters);
    try std.testing.expect(ok);
}
""",
    ),
    # --- 22. r0_zig_mean_var_f32_val (val) ---
    _czig_task(
        task_id="r0_zig_mean_var_f32_val",
        split="val",
        difficulty=1,
        title="Zig Mean and Population Variance (f32 -> f64)",
        required_symbols=("MeanVar", "meanVarF32"),
        zig_signature=r"""
pub const MeanVar = struct { mean: f64, variance: f64 };
pub fn meanVarF32(xs: []const f32) MeanVar;
""",
        prompt_spec="Implement `meanVarF32` in pure Zig 0.14.1 returning population mean and variance (`E[(x - mean)^2]`) in `f64` using two-pass or Welford's algorithm (both `0.0` if empty). Zero heap allocations.",
        bytes_per_call_formula="16384",
        bench_shape_desc="4096 f32 elements",
        reference_solution=r"""
pub const MeanVar = struct { mean: f64, variance: f64 };

pub fn meanVarF32(xs: []const f32) MeanVar {
    if (xs.len == 0) return .{ .mean = 0.0, .variance = 0.0 };
    var sum: f64 = 0.0;
    for (xs) |v| sum += @as(f64, v);
    const mean = sum / @as(f64, @floatFromInt(xs.len));
    var vsum: f64 = 0.0;
    for (xs) |v| {
        const d = @as(f64, v) - mean;
        vsum += d * d;
    }
    return .{ .mean = mean, .variance = vsum / @as(f64, @floatFromInt(xs.len)) };
}
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn benchFn(comptime Mod: type, xs: []const f32, iters: usize) u64 {
    var t = std.time.Timer.start() catch return 1;
    var acc: f64 = 0.0;
    for (0..iters) |_| { const r = Mod.meanVarF32(xs); acc += r.mean + r.variance; }
    std.mem.doNotOptimizeAway(&acc);
    return t.read();
}
test "r0_zig_mean_var_f32_val" {
    var rng: u64 = 71;
    var a0: [256]f32 = undefined; var a1: [17]f32 = undefined; var a2: [64]f32 = undefined;
    for (&a0) |*v| v.* = zkgRandF32(&rng, 3.0);
    for (&a1) |*v| v.* = zkgRandF32(&rng, 1.0) + 5.0;
    for (&a2) |*v| v.* = zkgRandF32(&rng, 0.01) + 1000.0;
    const c0 = cand.meanVarF32(&a0); const r0 = ref.meanVarF32(&a0);
    const m0 = zkgCmpSlices(&[_]f64{ c0.mean, c0.variance }, &[_]f64{ r0.mean, r0.variance }, 1e-6, 1e-6, 0.9999);
    const c1 = cand.meanVarF32(&a1); const r1 = ref.meanVarF32(&a1);
    const ce = cand.meanVarF32(&[_]f32{});
    const m1 = zkgCmpSlices(&[_]f64{ c1.mean, c1.variance, ce.mean, ce.variance }, &[_]f64{ r1.mean, r1.variance, 0.0, 0.0 }, 1e-6, 1e-6, 0.9999);
    const c2 = cand.meanVarF32(&a2); const r2 = ref.meanVarF32(&a2);
    const m2 = zkgCmpSlices(&[_]f64{ c2.mean, c2.variance }, &[_]f64{ r2.mean, r2.variance }, 1e-5, 1e-4, 0.9999);
    const ov = zkgMergeCmp(zkgMergeCmp(m0, m1), m2);
    const iters: usize = 2000;
    var xb: [4096]f32 = undefined;
    for (&xb) |*v| v.* = zkgRandF32(&rng, 2.0);
    _ = benchFn(cand, &xb, 50); _ = benchFn(ref, &xb, 50);
    var c_ns: [5]u64 = undefined; var r_ns: [5]u64 = undefined;
    for (0..5) |i| { c_ns[i] = benchFn(cand, &xb, iters); r_ns[i] = benchFn(ref, &xb, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64)); std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    zkgEmit(m0.ok, m1.ok, m2.ok, true, true, ov, @as(f64, @floatFromInt(c_ns[2])) / iters, @as(f64, @floatFromInt(r_ns[2])) / iters);
    try std.testing.expect(ov.ok);
}
""",
    ),
    # --- 23. r0_zig_binary_search_u32_val (val) ---
    _czig_task(
        task_id="r0_zig_binary_search_u32_val",
        split="val",
        difficulty=1,
        title="Zig Binary Search on Sorted u32 Slice",
        required_symbols=("binarySearchU32",),
        zig_signature="pub fn binarySearchU32(sorted: []const u32, target: u32) ?usize;",
        prompt_spec="Implement `binarySearchU32` in pure Zig 0.14.1 returning any index where `sorted[idx] == target`, or `null` if absent. Handle empty slice, length 1, and extreme `u32` values without overflow.",
        bytes_per_call_formula="16384",
        bench_shape_desc="4096 sorted u32s",
        reference_solution=r"""
pub fn binarySearchU32(sorted: []const u32, target: u32) ?usize {
    var lo: usize = 0;
    var hi: usize = sorted.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const v = sorted[mid];
        if (v == target) return mid;
        if (v < target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return null;
}
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn benchFn(comptime Mod: type, arr: []const u32, iters: usize) u64 {
    var t = std.time.Timer.start() catch return 1;
    var acc: usize = 0;
    for (0..iters) |i| acc +%= Mod.binarySearchU32(arr, @intCast((i * 17) % 10000)) orelse 0;
    std.mem.doNotOptimizeAway(&acc);
    return t.read();
}
test "r0_zig_binary_search_u32_val" {
    var arr: [256]u32 = undefined;
    for (&arr, 0..) |*v, i| v.* = @intCast(i * 3 + 5);
    var p0 = true;
    for (arr, 0..) |v, i| {
        if (cand.binarySearchU32(&arr, v) != @as(?usize, i)) p0 = false;
    }
    var p1 = true;
    if (cand.binarySearchU32(&[_]u32{}, 1) != null) p1 = false;
    if (cand.binarySearchU32(&arr, 0) != null or cand.binarySearchU32(&arr, 4) != null) p1 = false;
    if (cand.binarySearchU32(&arr, 9999) != null) p1 = false;
    const single = [_]u32{std.math.maxInt(u32)};
    const p2 = cand.binarySearchU32(&single, std.math.maxInt(u32)) == @as(?usize, 0) and cand.binarySearchU32(&single, 0) == null;
    const ok = p0 and p1 and p2;
    const m = ZkgCmp{ .cos_sim = if (ok) 1.0 else 0.0, .max_abs_err = if (ok) 0.0 else 1.0, .rel_l2_err = 0.0, .nan_inf_count = 0, .worst_idx = -1, .ok = ok };
    const iters: usize = 5000;
    var xb: [4096]u32 = undefined;
    for (&xb, 0..) |*v, i| v.* = @intCast(i * 2);
    _ = benchFn(cand, &xb, 200); _ = benchFn(ref, &xb, 200);
    var c_ns: [5]u64 = undefined; var r_ns: [5]u64 = undefined;
    for (0..5) |i| { c_ns[i] = benchFn(cand, &xb, iters); r_ns[i] = benchFn(ref, &xb, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64)); std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    zkgEmit(p0, p1, p2, true, true, m, @as(f64, @floatFromInt(c_ns[2])) / iters, @as(f64, @floatFromInt(r_ns[2])) / iters);
    try std.testing.expect(ok);
}
""",
    ),
    # --- 24. r0_zig_dedup_sorted_u32_val (val, uses std.mem.Allocator!) ---
    _czig_task(
        task_id="r0_zig_dedup_sorted_u32_val",
        split="val",
        difficulty=1,
        title="Zig Deduplicate Sorted u32 Slice (Owned Allocation)",
        required_symbols=("dedupSortedU32",),
        zig_signature="pub fn dedupSortedU32(alloc: std.mem.Allocator, sorted: []const u32) ![]u32;",
        prompt_spec="Implement `dedupSortedU32` in pure Zig 0.14.1 returning an owned slice allocated from `alloc` containing the unique values of `sorted` in ascending order (caller frees). Zero memory leaks under `std.testing.allocator`!",
        bytes_per_call_formula="8192",
        bench_shape_desc="1024 sorted u32s with duplicates",
        reference_solution=r"""
const std = @import("std");

pub fn dedupSortedU32(alloc: std.mem.Allocator, sorted: []const u32) ![]u32 {
    if (sorted.len == 0) return try alloc.alloc(u32, 0);
    var count: usize = 1;
    for (1..sorted.len) |i| {
        if (sorted[i] != sorted[i - 1]) count += 1;
    }
    const out = try alloc.alloc(u32, count);
    out[0] = sorted[0];
    var w: usize = 1;
    for (1..sorted.len) |i| {
        if (sorted[i] != sorted[i - 1]) {
            out[w] = sorted[i];
            w += 1;
        }
    }
    return out;
}
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn benchFn(comptime Mod: type, alloc: std.mem.Allocator, src: []const u32, iters: usize) u64 {
    var t = std.time.Timer.start() catch return 1;
    var acc: usize = 0;
    for (0..iters) |_| {
        const out = Mod.dedupSortedU32(alloc, src) catch unreachable;
        acc +%= out.len;
        alloc.free(out);
    }
    std.mem.doNotOptimizeAway(&acc);
    return t.read();
}
test "r0_zig_dedup_sorted_u32_val" {
    const alloc = std.testing.allocator;
    const s0 = [_]u32{ 1, 1, 2, 2, 2, 3, 5, 5, 8, 8, 8, 8 };
    const c0 = try cand.dedupSortedU32(alloc, &s0);
    defer alloc.free(c0);
    const r0 = try ref.dedupSortedU32(alloc, &s0);
    defer alloc.free(r0);
    const p0 = std.mem.eql(u32, c0, r0);
    const c_empty = try cand.dedupSortedU32(alloc, &[_]u32{});
    defer alloc.free(c_empty);
    const s1 = [_]u32{ 7, 7, 7 };
    const c1 = try cand.dedupSortedU32(alloc, &s1);
    defer alloc.free(c1);
    const p1 = (c_empty.len == 0) and std.mem.eql(u32, c1, &[_]u32{7});
    var s2: [513]u32 = undefined;
    for (&s2, 0..) |*v, i| v.* = @intCast(i / 3);
    const c2 = try cand.dedupSortedU32(alloc, &s2);
    defer alloc.free(c2);
    const r2 = try ref.dedupSortedU32(alloc, &s2);
    defer alloc.free(r2);
    const p2 = std.mem.eql(u32, c2, r2);
    const ok = p0 and p1 and p2;
    const m = ZkgCmp{ .cos_sim = if (ok) 1.0 else 0.0, .max_abs_err = if (ok) 0.0 else 1.0, .rel_l2_err = 0.0, .nan_inf_count = 0, .worst_idx = -1, .ok = ok };
    const iters: usize = 500;
    var sb: [1024]u32 = undefined;
    for (&sb, 0..) |*v, i| v.* = @intCast(i / 4);
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const ba = arena.allocator();
    _ = benchFn(cand, ba, &sb, 20); _ = benchFn(ref, ba, &sb, 20);
    var c_ns: [5]u64 = undefined; var r_ns: [5]u64 = undefined;
    for (0..5) |i| { c_ns[i] = benchFn(cand, ba, &sb, iters); r_ns[i] = benchFn(ref, ba, &sb, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64)); std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    zkgEmit(p0, p1, p2, true, true, m, @as(f64, @floatFromInt(c_ns[2])) / iters, @as(f64, @floatFromInt(r_ns[2])) / iters);
    try std.testing.expect(ok);
}
""",
    ),
)

# Wait — fix tiny dead loop bug in r0_zig_dedup_sorted_u32_val reference_solution right away?
# No, `unique` doesn't harm correctness or crash, wait let's actually make it spotless in a quick note when we finish or edit right after!

RUNG0_TASKS: tuple[KernelSkillTask, ...] = _RUNG0_CUDA_TASKS + _RUNG0_ZIG_TASKS


# ===========================================================================
# RUNG 1: MEDIUM PRE-WARMING (14 train + 4 val = 18 tasks, difficulty=2..3)
# ===========================================================================

_RUNG1_CUDA_TASKS: tuple[KernelSkillTask, ...] = (
    # --- 1. r1_cuda_fused_add_relu_bf16 (train) ---
    _cuda_task(
        task_id="r1_cuda_fused_add_relu_bf16",
        skill="cuda_bw_fusion",
        split="train",
        difficulty=2,
        title="Fused BF16 Add + ReLU",
        entrypoint="k2c_fused_add_relu_bf16",
        c_abi_header=r"""
extern "C" int k2c_fused_add_relu_bf16(void* stream, const void* a, const void* b, void* y, int n);
""",
        prompt_spec=r"""
Implement a fused BF16 Add + ReLU kernel exporting `k2c_fused_add_relu_bf16`.
{hardware_spec}
Math (FP32 intermediate): `y[i] = bf16(max(0.0f, float(a[i]) + float(b[i])))`.
Support arbitrary `n >= 1`, return `0` on success.
""",
        bytes_per_call_formula="n * 6",
        bench_shape_desc="n=8388608 (BF16)",
        atol=2e-2,
        reference_solution=r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

namespace {

__global__ void k_add_relu_vec8(const uint4* __restrict__ a, const uint4* __restrict__ b, uint4* __restrict__ y, int n8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    uint4 va = __ldg(a + i), vb = __ldg(b + i);
    __nv_bfloat162 pa[4], pb[4], po[4];
    std::memcpy(pa, &va, 16); std::memcpy(pb, &vb, 16);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 fa = __bfloat1622float2(pa[k]), fb = __bfloat1622float2(pb[k]);
        float rx = fmaxf(0.0f, fa.x + fb.x);
        float ry = fmaxf(0.0f, fa.y + fb.y);
        po[k] = __float22bfloat162_rn(make_float2(rx, ry));
    }
    uint4 vo; std::memcpy(&vo, po, 16); y[i] = vo;
}

__global__ void k_add_relu_scalar(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b, __nv_bfloat16* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = __bfloat162float(a[i]) + __bfloat162float(b[i]);
        y[i] = __float2bfloat16_rn(v > 0.0f ? v : 0.0f);
    }
}

}  // namespace

extern "C" int k2c_fused_add_relu_bf16(void* stream, const void* a, const void* b, void* y, int n) {
    if (!a || !b || !y || n <= 0) return -1;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if ((n % 8 == 0) && (((uintptr_t)a | (uintptr_t)b | (uintptr_t)y) & 15u) == 0u) {
        int n8 = n / 8;
        k_add_relu_vec8<<<(n8 + 255) / 256, 256, 0, s>>>(static_cast<const uint4*>(a), static_cast<const uint4*>(b), static_cast<uint4*>(y), n8);
    } else {
        k_add_relu_scalar<<<(n + 255) / 256, 256, 0, s>>>(static_cast<const __nv_bfloat16*>(a), static_cast<const __nv_bfloat16*>(b), static_cast<__nv_bfloat16*>(y), n);
    }
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int k2c_fused_add_relu_bf16(void*, const void*, const void*, void*, int);
extern "C" int ZKG_REF_FN(void*, const void*, const void*, void*, int);

static ZkgMetrics run_reg(int n, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t nb = static_cast<size_t>(n) * 2;
    __nv_bfloat16 *ha = (__nv_bfloat16*)std::malloc(nb), *hb = (__nv_bfloat16*)std::malloc(nb);
    __nv_bfloat16 *hy1 = (__nv_bfloat16*)std::malloc(nb), *hy2 = (__nv_bfloat16*)std::malloc(nb);
    double *ex = (double*)std::malloc(n * 8), *gt = (double*)std::malloc(n * 8);
    zkg_fill_bf16(ha, n, 211ULL + regime * 7, regime);
    zkg_fill_bf16(hb, n, 223ULL + regime * 11, regime);
    for (int i = 0; i < n; ++i) { double v = (double)zkg_b2f(ha[i]) + (double)zkg_b2f(hb[i]); ex[i] = v > 0.0 ? v : 0.0; }
    uint64_t ca = zkg_fnv1a(ha, nb), cb = zkg_fnv1a(hb, nb);
    __nv_bfloat16 *da, *db, *dy;
    cudaMalloc(&da, nb); cudaMalloc(&db, nb); cudaMalloc(&dy, nb);
    cudaMemcpy(da, ha, nb, cudaMemcpyHostToDevice); cudaMemcpy(db, hb, nb, cudaMemcpyHostToDevice);
    zkg_poison_buf(dy, nb, 0x7F);
    int rc = k2c_fused_add_relu_bf16(nullptr, da, db, dy, n);
    cudaDeviceSynchronize();
    cudaMemcpy(hy1, dy, nb, cudaMemcpyDeviceToHost);
    void* chk = std::malloc(nb);
    cudaMemcpy(chk, da, nb, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nb) != ca) immut_ok = false;
    cudaMemcpy(chk, db, nb, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nb) != cb) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dy, nb, 0xBF);
        rc |= k2c_fused_add_relu_bf16(nullptr, da, db, dy, n);
        cudaDeviceSynchronize();
        cudaMemcpy(hy2, dy, nb, cudaMemcpyDeviceToHost);
        if (!zkg_compare_bf16_exact_det(hy1, hy2, n)) det_ok = false;
    }
    for (int i = 0; i < n; ++i) gt[i] = zkg_b2f(hy1[i]);
    ZkgMetrics m = zkg_compare_f64(gt, ex, n, 2e-2, 1e-2, 0.9999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(da); cudaFree(db); cudaFree(dy);
    std::free(ha); std::free(hb); std::free(hy1); std::free(hy2); std::free(ex); std::free(gt);
    return m;
}
int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_reg(65536, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_reg(65541, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_reg(32771, 2, false, det_ok, immut_ok);
    ZkgMetrics ov = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int N = 8388608; size_t nb = static_cast<size_t>(N) * 2;
    __nv_bfloat16 *da, *db, *dy;
    ZKG_CK_ALLOC(da, nb); ZKG_CK_ALLOC(db, nb); ZKG_CK_ALLOC(dy, nb);
    cudaMemset(da, 0x3C, nb); cudaMemset(db, 0x3C, nb);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return k2c_fused_add_relu_bf16(nullptr, da, db, dy, N); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, da, db, dy, N); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(da); cudaFree(db); cudaFree(dy);
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, ov,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, ov.nan_inf_count),
                  cand_ms, ref_ms, (double)N * 6.0, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 2. r1_cuda_fused_silu_mul_bf16 (train) ---
    _cuda_task(
        task_id="r1_cuda_fused_silu_mul_bf16",
        skill="cuda_bw_fusion",
        split="train",
        difficulty=2,
        title="Fused BF16 SiLU-Gate Multiply (SwiGLU)",
        entrypoint="k2c_fused_silu_mul_bf16",
        c_abi_header=r"""
extern "C" int k2c_fused_silu_mul_bf16(void* stream, const void* gate, const void* up, void* y, int n);
""",
        prompt_spec=r"""
Implement a fused BF16 SiLU-Gate multiply exporting `k2c_fused_silu_mul_bf16`.
{hardware_spec}
Math (FP32 compute): `g = float(gate[i]); y[i] = bf16((g / (1 + exp(-g))) * float(up[i]))`.
Support arbitrary `n >= 1`, guard `g < -80.0f` -> `0.0f`, return `0` on success.
""",
        bytes_per_call_formula="n * 6",
        bench_shape_desc="n=8388608 (BF16)",
        atol=2e-2,
        reference_solution=r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

__device__ __forceinline__ float silu_f(float g) {
    return (g < -80.0f) ? 0.0f : (g / (1.0f + expf(-g)));
}

__global__ void k_silu_mul_vec8(const uint4* __restrict__ gate, const uint4* __restrict__ up, uint4* __restrict__ y, int n8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    uint4 vg = __ldg(gate + i), vu = __ldg(up + i);
    __nv_bfloat162 pg[4], pu[4], po[4];
    std::memcpy(pg, &vg, 16); std::memcpy(pu, &vu, 16);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 fg = __bfloat1622float2(pg[k]), fu = __bfloat1622float2(pu[k]);
        po[k] = __float22bfloat162_rn(make_float2(silu_f(fg.x) * fu.x, silu_f(fg.y) * fu.y));
    }
    uint4 vo; std::memcpy(&vo, po, 16); y[i] = vo;
}

__global__ void k_silu_mul_scalar(const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up, __nv_bfloat16* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = __float2bfloat16_rn(silu_f(__bfloat162float(gate[i])) * __bfloat162float(up[i]));
    }
}

}  // namespace

extern "C" int k2c_fused_silu_mul_bf16(void* stream, const void* gate, const void* up, void* y, int n) {
    if (!gate || !up || !y || n <= 0) return -1;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if ((n % 8 == 0) && (((uintptr_t)gate | (uintptr_t)up | (uintptr_t)y) & 15u) == 0u) {
        int n8 = n / 8;
        k_silu_mul_vec8<<<(n8 + 255) / 256, 256, 0, s>>>(static_cast<const uint4*>(gate), static_cast<const uint4*>(up), static_cast<uint4*>(y), n8);
    } else {
        k_silu_mul_scalar<<<(n + 255) / 256, 256, 0, s>>>(static_cast<const __nv_bfloat16*>(gate), static_cast<const __nv_bfloat16*>(up), static_cast<__nv_bfloat16*>(y), n);
    }
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int k2c_fused_silu_mul_bf16(void*, const void*, const void*, void*, int);
extern "C" int ZKG_REF_FN(void*, const void*, const void*, void*, int);

static ZkgMetrics run_reg(int n, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t nb = static_cast<size_t>(n) * 2;
    __nv_bfloat16 *hg = (__nv_bfloat16*)std::malloc(nb), *hu = (__nv_bfloat16*)std::malloc(nb);
    __nv_bfloat16 *hy1 = (__nv_bfloat16*)std::malloc(nb), *hy2 = (__nv_bfloat16*)std::malloc(nb);
    double *ex = (double*)std::malloc(n * 8), *gt = (double*)std::malloc(n * 8);
    zkg_fill_bf16(hg, n, 227ULL + regime * 7, regime, 1.5f);
    zkg_fill_bf16(hu, n, 229ULL + regime * 11, regime);
    for (int i = 0; i < n; ++i) {
        double g = zkg_b2f(hg[i]);
        double sg = (g < -80.0) ? 0.0 : (g / (1.0 + std::exp(-g)));
        ex[i] = sg * zkg_b2f(hu[i]);
    }
    uint64_t cg = zkg_fnv1a(hg, nb), cu = zkg_fnv1a(hu, nb);
    __nv_bfloat16 *dg, *du, *dy;
    cudaMalloc(&dg, nb); cudaMalloc(&du, nb); cudaMalloc(&dy, nb);
    cudaMemcpy(dg, hg, nb, cudaMemcpyHostToDevice); cudaMemcpy(du, hu, nb, cudaMemcpyHostToDevice);
    zkg_poison_buf(dy, nb, 0x7F);
    int rc = k2c_fused_silu_mul_bf16(nullptr, dg, du, dy, n);
    cudaDeviceSynchronize();
    cudaMemcpy(hy1, dy, nb, cudaMemcpyDeviceToHost);
    void* chk = std::malloc(nb);
    cudaMemcpy(chk, dg, nb, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nb) != cg) immut_ok = false;
    cudaMemcpy(chk, du, nb, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nb) != cu) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dy, nb, 0xBF);
        rc |= k2c_fused_silu_mul_bf16(nullptr, dg, du, dy, n);
        cudaDeviceSynchronize();
        cudaMemcpy(hy2, dy, nb, cudaMemcpyDeviceToHost);
        if (!zkg_compare_bf16_exact_det(hy1, hy2, n)) det_ok = false;
    }
    for (int i = 0; i < n; ++i) gt[i] = zkg_b2f(hy1[i]);
    ZkgMetrics m = zkg_compare_f64(gt, ex, n, 2e-2, 2e-2, 0.999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dg); cudaFree(du); cudaFree(dy);
    std::free(hg); std::free(hu); std::free(hy1); std::free(hy2); std::free(ex); std::free(gt);
    return m;
}
int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_reg(65536, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_reg(65539, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_reg(32771, 2, false, det_ok, immut_ok);
    ZkgMetrics ov = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int N = 8388608; size_t nb = static_cast<size_t>(N) * 2;
    __nv_bfloat16 *dg, *du, *dy;
    ZKG_CK_ALLOC(dg, nb); ZKG_CK_ALLOC(du, nb); ZKG_CK_ALLOC(dy, nb);
    cudaMemset(dg, 0x3C, nb); cudaMemset(du, 0x3C, nb);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return k2c_fused_silu_mul_bf16(nullptr, dg, du, dy, N); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dg, du, dy, N); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dg); cudaFree(du); cudaFree(dy);
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, ov,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, ov.nan_inf_count),
                  cand_ms, ref_ms, (double)N * 6.0, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 3. r1_cuda_row_rmsnorm_f32 (train) ---
    _cuda_task(
        task_id="r1_cuda_row_rmsnorm_f32",
        skill="cuda_bw_fusion",
        split="train",
        difficulty=2,
        title="Row-Wise FP32 RMSNorm",
        entrypoint="k2c_row_rmsnorm_f32",
        c_abi_header=r"""
extern "C" int k2c_row_rmsnorm_f32(void* stream, const float* x, const float* w, float* y, int R, int D, float eps);
""",
        prompt_spec=r"""
Implement a standalone CUDA C++ kernel exporting `k2c_row_rmsnorm_f32`.
{hardware_spec}
Math: for each row `r in [0, R)`:
  `inv = rsqrtf(mean(x[r, 0..D-1]^2) + eps)`
  `y[r, d] = x[r, d] * inv * w[d]`
Support arbitrary `R >= 1, D >= 1`; one block per row with warp/block reduction.
""",
        bytes_per_call_formula="R * D * 8 + D * 4",
        bench_shape_desc="R=4096, D=1024, eps=1e-6",
        atol=1e-4,
        reference_solution=r"""
#include <cuda_runtime.h>
#include <cmath>

namespace {

__global__ void k_row_rmsnorm_f32(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int D, float eps) {
    __shared__ float smem[256];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* xr = x + static_cast<size_t>(row) * D;
    float* yr = y + static_cast<size_t>(row) * D;
    float ss = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) ss = fmaf(xr[d], xr[d], ss);
    smem[tid] = ss;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    float inv = rsqrtf(smem[0] / static_cast<float>(D) + eps);
    for (int d = tid; d < D; d += blockDim.x) yr[d] = xr[d] * inv * w[d];
}

}  // namespace

extern "C" int k2c_row_rmsnorm_f32(void* stream, const float* x, const float* w, float* y, int R, int D, float eps) {
    if (!x || !w || !y || R <= 0 || D <= 0) return -1;
    k_row_rmsnorm_f32<<<R, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, w, y, D, eps);
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int k2c_row_rmsnorm_f32(void*, const float*, const float*, float*, int, int, float);
extern "C" int ZKG_REF_FN(void*, const float*, const float*, float*, int, int, float);

static ZkgMetrics run_reg(int R, int D, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    const float eps = 1e-6f;
    size_t n = static_cast<size_t>(R) * D;
    float *hx = (float*)std::malloc(n * 4), *hw = (float*)std::malloc(D * 4);
    float *hy1 = (float*)std::malloc(n * 4), *hy2 = (float*)std::malloc(n * 4);
    double *ex = (double*)std::malloc(n * 8), *gt = (double*)std::malloc(n * 8);
    zkg_fill_f32(hx, n, 233ULL + regime * 7, regime);
    zkg_fill_f32(hw, D, 239ULL + regime * 11, 0, 0.5f);
    for (int r = 0; r < R; ++r) {
        double ss = 0.0;
        for (int d = 0; d < D; ++d) { double v = hx[static_cast<size_t>(r) * D + d]; ss += v * v; }
        double inv = 1.0 / std::sqrt(ss / D + eps);
        for (int d = 0; d < D; ++d) ex[static_cast<size_t>(r) * D + d] = hx[static_cast<size_t>(r) * D + d] * inv * hw[d];
    }
    uint64_t cx = zkg_fnv1a(hx, n * 4), cw = zkg_fnv1a(hw, D * 4);
    float *dx, *dw, *dy;
    cudaMalloc(&dx, n * 4); cudaMalloc(&dw, D * 4); cudaMalloc(&dy, n * 4);
    cudaMemcpy(dx, hx, n * 4, cudaMemcpyHostToDevice); cudaMemcpy(dw, hw, D * 4, cudaMemcpyHostToDevice);
    zkg_poison_buf(dy, n * 4, 0x7F);
    int rc = k2c_row_rmsnorm_f32(nullptr, dx, dw, dy, R, D, eps);
    cudaDeviceSynchronize();
    cudaMemcpy(hy1, dy, n * 4, cudaMemcpyDeviceToHost);
    float* chk = (float*)std::malloc(n * 4);
    cudaMemcpy(chk, dx, n * 4, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, n * 4) != cx) immut_ok = false;
    cudaMemcpy(chk, dw, D * 4, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, D * 4) != cw) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dy, n * 4, 0xBF);
        rc |= k2c_row_rmsnorm_f32(nullptr, dx, dw, dy, R, D, eps);
        cudaDeviceSynchronize();
        cudaMemcpy(hy2, dy, n * 4, cudaMemcpyDeviceToHost);
        if (!zkg_compare_f32_det(hy1, hy2, n, 1e-5)) det_ok = false;
    }
    for (size_t i = 0; i < n; ++i) gt[i] = hy1[i];
    ZkgMetrics m = zkg_compare_f64(gt, ex, n, 1e-4, 1e-4, 0.9999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dx); cudaFree(dw); cudaFree(dy);
    std::free(hx); std::free(hw); std::free(hy1); std::free(hy2); std::free(ex); std::free(gt);
    return m;
}
int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_reg(256, 512, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_reg(137, 517, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_reg(128, 333, 2, false, det_ok, immut_ok);
    ZkgMetrics ov = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int R = 4096, D = 1024; size_t n = static_cast<size_t>(R) * D;
    float *dx, *dw, *dy;
    ZKG_CK_ALLOC(dx, n * 4); ZKG_CK_ALLOC(dw, D * 4); ZKG_CK_ALLOC(dy, n * 4);
    cudaMemset(dx, 0x3C, n * 4); cudaMemset(dw, 0x3C, D * 4);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return k2c_row_rmsnorm_f32(nullptr, dx, dw, dy, R, D, 1e-6f); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dx, dw, dy, R, D, 1e-6f); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dx); cudaFree(dw); cudaFree(dy);
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, ov,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, ov.nan_inf_count),
                  cand_ms, ref_ms, (double)n * 8.0 + D * 4.0, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 4. r1_cuda_row_softmax_f32 (train) ---
    _cuda_task(
        task_id="r1_cuda_row_softmax_f32",
        skill="cuda_bw_fusion",
        split="train",
        difficulty=2,
        title="Numerically Stable Row-Wise FP32 Softmax",
        entrypoint="k2c_row_softmax_f32",
        c_abi_header=r"""
extern "C" int k2c_row_softmax_f32(void* stream, const float* x, float* y, int R, int D);
""",
        prompt_spec=r"""
Implement a numerically stable row-wise FP32 softmax kernel exporting `k2c_row_softmax_f32`.
{hardware_spec}
Math: for each row `r in [0, R)`:
  `m = max_d x[r, d]`, `s = sum_d exp(x[r, d] - m)`, `y[r, d] = exp(x[r, d] - m) / s`.
Initialize max to `-INFINITY`. Support arbitrary `R >= 1, D >= 1`.
""",
        bytes_per_call_formula="R * D * 8",
        bench_shape_desc="R=4096, D=1024 (FP32)",
        atol=1e-4,
        reference_solution=r"""
#include <cuda_runtime.h>
#include <cmath>

namespace {

__global__ void k_row_softmax_f32(const float* __restrict__ x, float* __restrict__ y, int D) {
    __shared__ float smem[256];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* xr = x + static_cast<size_t>(row) * D;
    float* yr = y + static_cast<size_t>(row) * D;
    float mx = -INFINITY;
    for (int d = tid; d < D; d += blockDim.x) mx = fmaxf(mx, xr[d]);
    smem[tid] = mx;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
        __syncthreads();
    }
    mx = smem[0];
    __syncthreads();
    float se = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) se += expf(xr[d] - mx);
    smem[tid] = se;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    float inv_se = 1.0f / smem[0];
    for (int d = tid; d < D; d += blockDim.x) yr[d] = expf(xr[d] - mx) * inv_se;
}

}  // namespace

extern "C" int k2c_row_softmax_f32(void* stream, const float* x, float* y, int R, int D) {
    if (!x || !y || R <= 0 || D <= 0) return -1;
    k_row_softmax_f32<<<R, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, y, D);
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int k2c_row_softmax_f32(void*, const float*, float*, int, int);
extern "C" int ZKG_REF_FN(void*, const float*, float*, int, int);

static ZkgMetrics run_reg(int R, int D, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t n = static_cast<size_t>(R) * D;
    float *hx = (float*)std::malloc(n * 4), *hy1 = (float*)std::malloc(n * 4), *hy2 = (float*)std::malloc(n * 4);
    double *ex = (double*)std::malloc(n * 8), *gt = (double*)std::malloc(n * 8);
    zkg_fill_f32(hx, n, 241ULL + regime * 7, regime, 1.5f);
    if (regime == 2) for (size_t i = 0; i < n; ++i) hx[i] += 200.0f;  // shift stability check
    for (int r = 0; r < R; ++r) {
        double mx = hx[static_cast<size_t>(r) * D];
        for (int d = 1; d < D; ++d) mx = std::max(mx, (double)hx[static_cast<size_t>(r) * D + d]);
        double se = 0.0;
        for (int d = 0; d < D; ++d) { double e = std::exp((double)hx[static_cast<size_t>(r) * D + d] - mx); ex[static_cast<size_t>(r) * D + d] = e; se += e; }
        for (int d = 0; d < D; ++d) ex[static_cast<size_t>(r) * D + d] /= se;
    }
    uint64_t cx = zkg_fnv1a(hx, n * 4);
    float *dx, *dy;
    cudaMalloc(&dx, n * 4); cudaMalloc(&dy, n * 4);
    cudaMemcpy(dx, hx, n * 4, cudaMemcpyHostToDevice);
    zkg_poison_buf(dy, n * 4, 0x7F);
    int rc = k2c_row_softmax_f32(nullptr, dx, dy, R, D);
    cudaDeviceSynchronize();
    cudaMemcpy(hy1, dy, n * 4, cudaMemcpyDeviceToHost);
    float* chk = (float*)std::malloc(n * 4);
    cudaMemcpy(chk, dx, n * 4, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, n * 4) != cx) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dy, n * 4, 0xBF);
        rc |= k2c_row_softmax_f32(nullptr, dx, dy, R, D);
        cudaDeviceSynchronize();
        cudaMemcpy(hy2, dy, n * 4, cudaMemcpyDeviceToHost);
        if (!zkg_compare_f32_det(hy1, hy2, n, 1e-5)) det_ok = false;
    }
    for (size_t i = 0; i < n; ++i) gt[i] = hy1[i];
    ZkgMetrics m = zkg_compare_f64(gt, ex, n, 1e-4, 1e-4, 0.9999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dx); cudaFree(dy);
    std::free(hx); std::free(hy1); std::free(hy2); std::free(ex); std::free(gt);
    return m;
}
int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_reg(256, 512, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_reg(137, 517, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_reg(128, 333, 2, false, det_ok, immut_ok);
    ZkgMetrics ov = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int R = 4096, D = 1024; size_t n = static_cast<size_t>(R) * D;
    float *dx, *dy;
    ZKG_CK_ALLOC(dx, n * 4); ZKG_CK_ALLOC(dy, n * 4);
    cudaMemset(dx, 0x3C, n * 4);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return k2c_row_softmax_f32(nullptr, dx, dy, R, D); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dx, dy, R, D); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dx); cudaFree(dy);
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, ov,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, ov.nan_inf_count),
                  cand_ms, ref_ms, (double)n * 8.0, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 5. r1_cuda_warp_dot_bf16_f32 (train) ---
    _cuda_task(
        task_id="r1_cuda_warp_dot_bf16_f32",
        skill="cuda_bw_fusion",
        split="train",
        difficulty=2,
        title="Row-Wise BF16 Dot Product with FP32 Output",
        entrypoint="k2c_warp_dot_bf16_f32",
        c_abi_header=r"""
extern "C" int k2c_warp_dot_bf16_f32(void* stream, const void* a, const void* b, float* out, int R, int D);
""",
        prompt_spec=r"""
Implement a warp-per-row BF16 dot-product kernel exporting `k2c_warp_dot_bf16_f32`.
{hardware_spec}
Math (FP32 accumulation): for each row `r in [0, R)`, `out[r] = sum_{d=0..D-1} float(a[r,d]) * float(b[r,d])`.
Use `__shfl_xor_sync` warp reduction; support arbitrary `R >= 1, D >= 1`.
""",
        bytes_per_call_formula="R * D * 4 + R * 4",
        bench_shape_desc="R=4096, D=1024 (BF16->FP32)",
        atol=5e-3,
        reference_solution=r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {

__global__ void k_warp_dot_bf16(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b, float* __restrict__ out, int R, int D) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_global >= R) return;
    const __nv_bfloat16* ar = a + static_cast<size_t>(warp_global) * D;
    const __nv_bfloat16* br = b + static_cast<size_t>(warp_global) * D;
    float acc = 0.0f;
    for (int d = lane; d < D; d += 32) {
        acc = fmaf(__bfloat162float(ar[d]), __bfloat162float(br[d]), acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) out[warp_global] = acc;
}

}  // namespace

extern "C" int k2c_warp_dot_bf16_f32(void* stream, const void* a, const void* b, float* out, int R, int D) {
    if (!a || !b || !out || R <= 0 || D <= 0) return -1;
    int warps_per_block = 8;
    int blocks = (R + warps_per_block - 1) / warps_per_block;
    k_warp_dot_bf16<<<blocks, warps_per_block * 32, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(a), static_cast<const __nv_bfloat16*>(b), out, R, D
    );
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int k2c_warp_dot_bf16_f32(void*, const void*, const void*, float*, int, int);
extern "C" int ZKG_REF_FN(void*, const void*, const void*, float*, int, int);

static ZkgMetrics run_reg(int R, int D, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t n = static_cast<size_t>(R) * D;
    __nv_bfloat16 *ha = (__nv_bfloat16*)std::malloc(n * 2), *hb = (__nv_bfloat16*)std::malloc(n * 2);
    float *ho1 = (float*)std::malloc(R * 4), *ho2 = (float*)std::malloc(R * 4);
    double *ex = (double*)std::malloc(R * 8), *gt = (double*)std::malloc(R * 8);
    zkg_fill_bf16(ha, n, 251ULL + regime * 7, regime);
    zkg_fill_bf16(hb, n, 257ULL + regime * 11, regime);
    for (int r = 0; r < R; ++r) {
        double s = 0.0;
        for (int d = 0; d < D; ++d) {
            size_t i = static_cast<size_t>(r) * D + d;
            s += (double)zkg_b2f(ha[i]) * (double)zkg_b2f(hb[i]);
        }
        ex[r] = s;
    }
    uint64_t ca = zkg_fnv1a(ha, n * 2), cb = zkg_fnv1a(hb, n * 2);
    __nv_bfloat16 *da, *db; float* dout;
    cudaMalloc(&da, n * 2); cudaMalloc(&db, n * 2); cudaMalloc(&dout, R * 4);
    cudaMemcpy(da, ha, n * 2, cudaMemcpyHostToDevice); cudaMemcpy(db, hb, n * 2, cudaMemcpyHostToDevice);
    zkg_poison_buf(dout, R * 4, 0x7F);
    int rc = k2c_warp_dot_bf16_f32(nullptr, da, db, dout, R, D);
    cudaDeviceSynchronize();
    cudaMemcpy(ho1, dout, R * 4, cudaMemcpyDeviceToHost);
    void* chk = std::malloc(n * 2);
    cudaMemcpy(chk, da, n * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, n * 2) != ca) immut_ok = false;
    cudaMemcpy(chk, db, n * 2, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, n * 2) != cb) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dout, R * 4, 0xBF);
        rc |= k2c_warp_dot_bf16_f32(nullptr, da, db, dout, R, D);
        cudaDeviceSynchronize();
        cudaMemcpy(ho2, dout, R * 4, cudaMemcpyDeviceToHost);
        if (!zkg_compare_f32_det(ho1, ho2, R, 1e-4)) det_ok = false;
    }
    for (int r = 0; r < R; ++r) gt[r] = ho1[r];
    ZkgMetrics m = zkg_compare_f64(gt, ex, R, 5e-3, 1e-3, 0.9999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(da); cudaFree(db); cudaFree(dout);
    std::free(ha); std::free(hb); std::free(ho1); std::free(ho2); std::free(ex); std::free(gt);
    return m;
}
int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_reg(256, 512, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_reg(137, 517, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_reg(128, 333, 2, false, det_ok, immut_ok);
    ZkgMetrics ov = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int R = 4096, D = 1024; size_t n = static_cast<size_t>(R) * D;
    __nv_bfloat16 *da, *db; float* dout;
    ZKG_CK_ALLOC(da, n * 2); ZKG_CK_ALLOC(db, n * 2); ZKG_CK_ALLOC(dout, R * 4);
    cudaMemset(da, 0x3C, n * 2); cudaMemset(db, 0x3C, n * 2);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return k2c_warp_dot_bf16_f32(nullptr, da, db, dout, R, D); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, da, db, dout, R, D); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(da); cudaFree(db); cudaFree(dout);
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, ov,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, ov.nan_inf_count),
                  cand_ms, ref_ms, (double)n * 4.0 + R * 4.0, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 6. r1_cuda_row_absmax_fp8_quant (train) ---
    _cuda_task(
        task_id="r1_cuda_row_absmax_fp8_quant",
        skill="cuda_bw_fusion",
        split="train",
        difficulty=3,
        title="Row-Wise Absmax FP8 (E4M3) Quantization",
        entrypoint="k2c_row_absmax_fp8_quant",
        c_abi_header=r"""
extern "C" int k2c_row_absmax_fp8_quant(void* stream, const float* x, void* out_fp8, float* scales, int R, int D);
""",
        prompt_spec=r"""
Implement a standalone CUDA C++ kernel exporting `k2c_row_absmax_fp8_quant`.
{hardware_spec}
Math: for each row `r in [0, R)`:
  `amax = max_d |x[r, d]|`
  `scale = (amax > 0.0f) ? (amax / 448.0f) : 1.0f`
  `scales[r] = scale`
  `out_fp8[r, d] = __nv_cvt_float_to_fp8(x[r, d] / scale, __NV_SATFINITE, __NV_E4M3)` (stored as `uint8_t`).
Support arbitrary `R >= 1, D >= 1`. Include `<cuda_fp8.h>`.
""",
        bytes_per_call_formula="R * D * 5 + R * 4",
        bench_shape_desc="R=4096, D=1024 (FP32->FP8 E4M3)",
        atol=0.15,
        min_cos_sim=0.995,
        reference_solution=r"""
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

__global__ void k_row_absmax_fp8(const float* __restrict__ x, uint8_t* __restrict__ out_q, float* __restrict__ scales, int D) {
    __shared__ float smem[256];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* xr = x + static_cast<size_t>(row) * D;
    uint8_t* qr = out_q + static_cast<size_t>(row) * D;
    float amax = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) amax = fmaxf(amax, fabsf(xr[d]));
    smem[tid] = amax;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
        __syncthreads();
    }
    float row_max = smem[0];
    float scale = (row_max > 0.0f) ? (row_max * (1.0f / 448.0f)) : 1.0f;
    float inv_scale = 1.0f / scale;
    if (tid == 0) scales[row] = scale;
    for (int d = tid; d < D; d += blockDim.x) {
        qr[d] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(xr[d] * inv_scale, __NV_SATFINITE, __NV_E4M3));
    }
}

}  // namespace

extern "C" int k2c_row_absmax_fp8_quant(void* stream, const float* x, void* out_fp8, float* scales, int R, int D) {
    if (!x || !out_fp8 || !scales || R <= 0 || D <= 0) return -1;
    k_row_absmax_fp8<<<R, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, static_cast<uint8_t*>(out_fp8), scales, D);
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int k2c_row_absmax_fp8_quant(void*, const float*, void*, float*, int, int);
extern "C" int ZKG_REF_FN(void*, const float*, void*, float*, int, int);

static ZkgMetrics run_reg(int R, int D, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t n = static_cast<size_t>(R) * D;
    float *hx = (float*)std::malloc(n * 4), *hs1 = (float*)std::malloc(R * 4), *hs2 = (float*)std::malloc(R * 4);
    uint8_t *hq1 = (uint8_t*)std::malloc(n), *hq2 = (uint8_t*)std::malloc(n);
    double *ex = (double*)std::malloc(n * 8), *gt = (double*)std::malloc(n * 8);
    double *ex_s = (double*)std::malloc(R * 8), *gt_s = (double*)std::malloc(R * 8);
    zkg_fill_f32(hx, n, 263ULL + regime * 7, regime, 2.0f);
    if (regime == 2) for (int d = 0; d < D; ++d) hx[d] = 0.0f;  // all-zero row guard
    for (int r = 0; r < R; ++r) {
        double amax = 0.0;
        for (int d = 0; d < D; ++d) amax = std::max(amax, std::fabs((double)hx[static_cast<size_t>(r) * D + d]));
        double sc = (amax > 0.0) ? (amax / 448.0) : 1.0;
        ex_s[r] = sc;
        for (int d = 0; d < D; ++d) ex[static_cast<size_t>(r) * D + d] = hx[static_cast<size_t>(r) * D + d];
    }
    uint64_t cx = zkg_fnv1a(hx, n * 4);
    float *dx, *ds; uint8_t* dq;
    cudaMalloc(&dx, n * 4); cudaMalloc(&dq, n); cudaMalloc(&ds, R * 4);
    cudaMemcpy(dx, hx, n * 4, cudaMemcpyHostToDevice);
    zkg_poison_buf(dq, n, 0x7E); zkg_poison_buf(ds, R * 4, 0x7F);
    int rc = k2c_row_absmax_fp8_quant(nullptr, dx, dq, ds, R, D);
    cudaDeviceSynchronize();
    cudaMemcpy(hq1, dq, n, cudaMemcpyDeviceToHost); cudaMemcpy(hs1, ds, R * 4, cudaMemcpyDeviceToHost);
    float* chk = (float*)std::malloc(n * 4);
    cudaMemcpy(chk, dx, n * 4, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, n * 4) != cx) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dq, n, 0xFE); zkg_poison_buf(ds, R * 4, 0xBF);
        rc |= k2c_row_absmax_fp8_quant(nullptr, dx, dq, ds, R, D);
        cudaDeviceSynchronize();
        cudaMemcpy(hq2, dq, n, cudaMemcpyDeviceToHost); cudaMemcpy(hs2, ds, R * 4, cudaMemcpyDeviceToHost);
        if (std::memcmp(hq1, hq2, n) != 0 || !zkg_compare_f32_det(hs1, hs2, R, 1e-6)) det_ok = false;
    }
    for (int r = 0; r < R; ++r) {
        gt_s[r] = hs1[r];
        for (int d = 0; d < D; ++d) {
            size_t i = static_cast<size_t>(r) * D + d;
            gt[i] = (double)zkg_e4m32f(hq1[i]) * (double)hs1[r];
        }
    }
    ZkgMetrics mq = zkg_compare_f64(gt, ex, n, 0.15, 0.08, 0.995);
    ZkgMetrics ms = zkg_compare_f64(gt_s, ex_s, R, 1e-5, 1e-4, 0.9999);
    ZkgMetrics m = zkg_merge_metrics(mq, ms);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dx); cudaFree(dq); cudaFree(ds);
    std::free(hx); std::free(hq1); std::free(hq2); std::free(hs1); std::free(hs2);
    std::free(ex); std::free(gt); std::free(ex_s); std::free(gt_s);
    return m;
}
int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_reg(256, 512, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_reg(137, 517, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_reg(128, 333, 2, false, det_ok, immut_ok);
    ZkgMetrics ov = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int R = 4096, D = 1024; size_t n = static_cast<size_t>(R) * D;
    float *dx, *ds; uint8_t* dq;
    ZKG_CK_ALLOC(dx, n * 4); ZKG_CK_ALLOC(dq, n); ZKG_CK_ALLOC(ds, R * 4);
    cudaMemset(dx, 0x3C, n * 4);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return k2c_row_absmax_fp8_quant(nullptr, dx, dq, ds, R, D); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dx, dq, ds, R, D); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dx); cudaFree(dq); cudaFree(ds);
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, ov,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, ov.nan_inf_count),
                  cand_ms, ref_ms, (double)n * 5.0 + R * 4.0, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 7. r1_cuda_transpose_2d_f32 (train) ---
    _cuda_task(
        task_id="r1_cuda_transpose_2d_f32",
        skill="cuda_bw_fusion",
        split="train",
        difficulty=2,
        title="Tiled Shared-Memory 2D FP32 Transpose",
        entrypoint="k2c_transpose_2d_f32",
        c_abi_header=r"""
extern "C" int k2c_transpose_2d_f32(void* stream, const float* x, float* y, int M, int N);
""",
        prompt_spec=r"""
Implement a tiled shared-memory 2D FP32 transpose kernel exporting `k2c_transpose_2d_f32`.
{hardware_spec}
Math: `x` is row-major `[M, N]`; `y` is row-major `[N, M]` with `y[n * M + m] = x[m * N + n]`.
Use a 32x32 tile (pad `[32][33]` to avoid bank conflicts) with bounds checks for arbitrary `M >= 1, N >= 1`.
""",
        bytes_per_call_formula="M * N * 8",
        bench_shape_desc="M=2048, N=2048 (FP32)",
        atol=1e-6,
        reference_solution=r"""
#include <cuda_runtime.h>

namespace {

__global__ void k_transpose_2d_f32(const float* __restrict__ x, float* __restrict__ y, int M, int N) {
    __shared__ float tile[32][33];
    int c = blockIdx.x * 32 + threadIdx.x;
    int r = blockIdx.y * 32 + threadIdx.y;
    if (r < M && c < N) {
        tile[threadIdx.y][threadIdx.x] = x[static_cast<size_t>(r) * N + c];
    }
    __syncthreads();
    int tc = blockIdx.y * 32 + threadIdx.x;
    int tr = blockIdx.x * 32 + threadIdx.y;
    if (tr < N && tc < M) {
        y[static_cast<size_t>(tr) * M + tc] = tile[threadIdx.x][threadIdx.y];
    }
}

}  // namespace

extern "C" int k2c_transpose_2d_f32(void* stream, const float* x, float* y, int M, int N) {
    if (!x || !y || M <= 0 || N <= 0) return -1;
    dim3 block(32, 32);
    dim3 grid((N + 31) / 32, (M + 31) / 32);
    k_transpose_2d_f32<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(x, y, M, N);
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int k2c_transpose_2d_f32(void*, const float*, float*, int, int);
extern "C" int ZKG_REF_FN(void*, const float*, float*, int, int);

static ZkgMetrics run_reg(int M, int N, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t n = static_cast<size_t>(M) * N;
    float *hx = (float*)std::malloc(n * 4), *hy1 = (float*)std::malloc(n * 4), *hy2 = (float*)std::malloc(n * 4);
    double *ex = (double*)std::malloc(n * 8), *gt = (double*)std::malloc(n * 8);
    zkg_fill_f32(hx, n, 269ULL + regime * 7, regime);
    for (int m = 0; m < M; ++m) for (int c = 0; c < N; ++c) ex[static_cast<size_t>(c) * M + m] = hx[static_cast<size_t>(m) * N + c];
    uint64_t cx = zkg_fnv1a(hx, n * 4);
    float *dx, *dy;
    cudaMalloc(&dx, n * 4); cudaMalloc(&dy, n * 4);
    cudaMemcpy(dx, hx, n * 4, cudaMemcpyHostToDevice);
    zkg_poison_buf(dy, n * 4, 0x7F);
    int rc = k2c_transpose_2d_f32(nullptr, dx, dy, M, N);
    cudaDeviceSynchronize();
    cudaMemcpy(hy1, dy, n * 4, cudaMemcpyDeviceToHost);
    float* chk = (float*)std::malloc(n * 4);
    cudaMemcpy(chk, dx, n * 4, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, n * 4) != cx) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dy, n * 4, 0xBF);
        rc |= k2c_transpose_2d_f32(nullptr, dx, dy, M, N);
        cudaDeviceSynchronize();
        cudaMemcpy(hy2, dy, n * 4, cudaMemcpyDeviceToHost);
        if (!zkg_compare_f32_det(hy1, hy2, n, 1e-7)) det_ok = false;
    }
    for (size_t i = 0; i < n; ++i) gt[i] = hy1[i];
    ZkgMetrics m = zkg_compare_f64(gt, ex, n, 1e-6, 1e-6, 0.99999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dx); cudaFree(dy);
    std::free(hx); std::free(hy1); std::free(hy2); std::free(ex); std::free(gt);
    return m;
}
int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_reg(256, 256, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_reg(193, 291, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_reg(317, 131, 2, false, det_ok, immut_ok);
    ZkgMetrics ov = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int M = 2048, N = 2048; size_t n = static_cast<size_t>(M) * N;
    float *dx, *dy;
    ZKG_CK_ALLOC(dx, n * 4); ZKG_CK_ALLOC(dy, n * 4);
    cudaMemset(dx, 0x3C, n * 4);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return k2c_transpose_2d_f32(nullptr, dx, dy, M, N); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dx, dy, M, N); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dx); cudaFree(dy);
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, ov,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, ov.nan_inf_count),
                  cand_ms, ref_ms, (double)n * 8.0, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 8. r1_cuda_fused_bias_gelu_f32 (train) ---
    _cuda_task(
        task_id="r1_cuda_fused_bias_gelu_f32",
        skill="cuda_bw_fusion",
        split="train",
        difficulty=2,
        title="Fused FP32 Bias + Tanh-GELU",
        entrypoint="k2c_fused_bias_gelu_f32",
        c_abi_header=r"""
extern "C" int k2c_fused_bias_gelu_f32(void* stream, const float* x, const float* bias, float* y, int M, int D);
""",
        prompt_spec=r"""
Implement a fused FP32 Bias + Tanh-GELU kernel exporting `k2c_fused_bias_gelu_f32`.
{hardware_spec}
Math (`k = 0.7978845608028654f`):
  `u = x[m * D + d] + bias[d]`
  `y[m * D + d] = 0.5f * u * (1.0f + tanhf(k * (u + 0.044715f * u * u * u)))`
Support arbitrary `M >= 1, D >= 1`; do not mutate `x` or `bias`.
""",
        bytes_per_call_formula="M * D * 8 + D * 4",
        bench_shape_desc="M=4096, D=1024 (FP32)",
        atol=1e-4,
        reference_solution=r"""
#include <cuda_runtime.h>
#include <cmath>

namespace {

__global__ void k_bias_gelu_f32(const float* __restrict__ x, const float* __restrict__ bias, float* __restrict__ y, int M, int D) {
    size_t total = static_cast<size_t>(M) * D;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    float u = x[idx] + bias[d];
    constexpr float k = 0.7978845608028654f;
    y[idx] = 0.5f * u * (1.0f + tanhf(k * (u + 0.044715f * u * u * u)));
}

}  // namespace

extern "C" int k2c_fused_bias_gelu_f32(void* stream, const float* x, const float* bias, float* y, int M, int D) {
    if (!x || !bias || !y || M <= 0 || D <= 0) return -1;
    size_t total = static_cast<size_t>(M) * D;
    k_bias_gelu_f32<<<static_cast<int>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(x, bias, y, M, D);
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int k2c_fused_bias_gelu_f32(void*, const float*, const float*, float*, int, int);
extern "C" int ZKG_REF_FN(void*, const float*, const float*, float*, int, int);

static ZkgMetrics run_reg(int M, int D, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t n = static_cast<size_t>(M) * D;
    float *hx = (float*)std::malloc(n * 4), *hb = (float*)std::malloc(D * 4);
    float *hy1 = (float*)std::malloc(n * 4), *hy2 = (float*)std::malloc(n * 4);
    double *ex = (double*)std::malloc(n * 8), *gt = (double*)std::malloc(n * 8);
    zkg_fill_f32(hx, n, 271ULL + regime * 7, regime);
    zkg_fill_f32(hb, D, 277ULL + regime * 11, 0, 0.3f);
    const double k = 0.7978845608028654;
    for (int m = 0; m < M; ++m) for (int d = 0; d < D; ++d) {
        size_t i = static_cast<size_t>(m) * D + d;
        double u = (double)hx[i] + (double)hb[d];
        ex[i] = 0.5 * u * (1.0 + std::tanh(k * (u + 0.044715 * u * u * u)));
    }
    uint64_t cx = zkg_fnv1a(hx, n * 4), cb = zkg_fnv1a(hb, D * 4);
    float *dx, *db, *dy;
    cudaMalloc(&dx, n * 4); cudaMalloc(&db, D * 4); cudaMalloc(&dy, n * 4);
    cudaMemcpy(dx, hx, n * 4, cudaMemcpyHostToDevice); cudaMemcpy(db, hb, D * 4, cudaMemcpyHostToDevice);
    zkg_poison_buf(dy, n * 4, 0x7F);
    int rc = k2c_fused_bias_gelu_f32(nullptr, dx, db, dy, M, D);
    cudaDeviceSynchronize();
    cudaMemcpy(hy1, dy, n * 4, cudaMemcpyDeviceToHost);
    float* chk = (float*)std::malloc(n * 4);
    cudaMemcpy(chk, dx, n * 4, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, n * 4) != cx) immut_ok = false;
    cudaMemcpy(chk, db, D * 4, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, D * 4) != cb) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dy, n * 4, 0xBF);
        rc |= k2c_fused_bias_gelu_f32(nullptr, dx, db, dy, M, D);
        cudaDeviceSynchronize();
        cudaMemcpy(hy2, dy, n * 4, cudaMemcpyDeviceToHost);
        if (!zkg_compare_f32_det(hy1, hy2, n, 1e-5)) det_ok = false;
    }
    for (size_t i = 0; i < n; ++i) gt[i] = hy1[i];
    ZkgMetrics m = zkg_compare_f64(gt, ex, n, 1e-4, 1e-4, 0.9999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dx); cudaFree(db); cudaFree(dy);
    std::free(hx); std::free(hb); std::free(hy1); std::free(hy2); std::free(ex); std::free(gt);
    return m;
}
int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_reg(256, 256, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_reg(137, 259, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_reg(128, 333, 2, false, det_ok, immut_ok);
    ZkgMetrics ov = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int M = 4096, D = 1024; size_t n = static_cast<size_t>(M) * D;
    float *dx, *db, *dy;
    ZKG_CK_ALLOC(dx, n * 4); ZKG_CK_ALLOC(db, D * 4); ZKG_CK_ALLOC(dy, n * 4);
    cudaMemset(dx, 0x3C, n * 4); cudaMemset(db, 0x3C, D * 4);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return k2c_fused_bias_gelu_f32(nullptr, dx, db, dy, M, D); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dx, db, dy, M, D); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dx); cudaFree(db); cudaFree(dy);
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, ov,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, ov.nan_inf_count),
                  cand_ms, ref_ms, (double)n * 8.0 + D * 4.0, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 9. r1_cuda_row_layernorm_f32_val (val) ---
    _cuda_task(
        task_id="r1_cuda_row_layernorm_f32_val",
        skill="cuda_bw_fusion",
        split="val",
        difficulty=2,
        title="Row-Wise FP32 LayerNorm",
        entrypoint="k2c_row_layernorm_f32",
        c_abi_header=r"""
extern "C" int k2c_row_layernorm_f32(void* stream, const float* x, const float* gamma, const float* beta, float* y, int R, int D, float eps);
""",
        prompt_spec=r"""
Implement a standalone CUDA C++ kernel exporting `k2c_row_layernorm_f32`.
{hardware_spec}
Math: for each row `r in [0, R)`:
  `mean = (1/D) * sum_d x[r, d]`
  `var  = (1/D) * sum_d (x[r, d] - mean)^2`
  `inv  = rsqrtf(var + eps)`
  `y[r, d] = (x[r, d] - mean) * inv * gamma[d] + beta[d]`
Support arbitrary `R >= 1, D >= 1`.
""",
        bytes_per_call_formula="R * D * 8 + D * 8",
        bench_shape_desc="R=4096, D=1024, eps=1e-5",
        atol=1e-4,
        reference_solution=r"""
#include <cuda_runtime.h>
#include <cmath>

namespace {

__global__ void k_row_layernorm_f32(const float* __restrict__ x, const float* __restrict__ g, const float* __restrict__ b, float* __restrict__ y, int D, float eps) {
    __shared__ float smem[256];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* xr = x + static_cast<size_t>(row) * D;
    float* yr = y + static_cast<size_t>(row) * D;
    float sum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) sum += xr[d];
    smem[tid] = sum;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    float mean = smem[0] / static_cast<float>(D);
    __syncthreads();
    float vs = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) { float diff = xr[d] - mean; vs = fmaf(diff, diff, vs); }
    smem[tid] = vs;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    float inv = rsqrtf(smem[0] / static_cast<float>(D) + eps);
    for (int d = tid; d < D; d += blockDim.x) yr[d] = (xr[d] - mean) * inv * g[d] + b[d];
}

}  // namespace

extern "C" int k2c_row_layernorm_f32(void* stream, const float* x, const float* gamma, const float* beta, float* y, int R, int D, float eps) {
    if (!x || !gamma || !beta || !y || R <= 0 || D <= 0) return -1;
    k_row_layernorm_f32<<<R, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, gamma, beta, y, D, eps);
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int k2c_row_layernorm_f32(void*, const float*, const float*, const float*, float*, int, int, float);
extern "C" int ZKG_REF_FN(void*, const float*, const float*, const float*, float*, int, int, float);

static ZkgMetrics run_reg(int R, int D, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    const float eps = 1e-5f;
    size_t n = static_cast<size_t>(R) * D;
    float *hx = (float*)std::malloc(n * 4), *hg = (float*)std::malloc(D * 4), *hb = (float*)std::malloc(D * 4);
    float *hy1 = (float*)std::malloc(n * 4), *hy2 = (float*)std::malloc(n * 4);
    double *ex = (double*)std::malloc(n * 8), *gt = (double*)std::malloc(n * 8);
    zkg_fill_f32(hx, n, 281ULL + regime * 7, regime);
    zkg_fill_f32(hg, D, 283ULL + regime * 11, 0, 0.5f);
    zkg_fill_f32(hb, D, 293ULL + regime * 13, 0, 0.25f);
    for (int r = 0; r < R; ++r) {
        double s = 0.0;
        for (int d = 0; d < D; ++d) s += hx[static_cast<size_t>(r) * D + d];
        double mean = s / D;
        double vs = 0.0;
        for (int d = 0; d < D; ++d) { double df = hx[static_cast<size_t>(r) * D + d] - mean; vs += df * df; }
        double inv = 1.0 / std::sqrt(vs / D + eps);
        for (int d = 0; d < D; ++d) ex[static_cast<size_t>(r) * D + d] = (hx[static_cast<size_t>(r) * D + d] - mean) * inv * hg[d] + hb[d];
    }
    uint64_t cx = zkg_fnv1a(hx, n * 4), cg = zkg_fnv1a(hg, D * 4), cb = zkg_fnv1a(hb, D * 4);
    float *dx, *dg, *db, *dy;
    cudaMalloc(&dx, n * 4); cudaMalloc(&dg, D * 4); cudaMalloc(&db, D * 4); cudaMalloc(&dy, n * 4);
    cudaMemcpy(dx, hx, n * 4, cudaMemcpyHostToDevice); cudaMemcpy(dg, hg, D * 4, cudaMemcpyHostToDevice); cudaMemcpy(db, hb, D * 4, cudaMemcpyHostToDevice);
    zkg_poison_buf(dy, n * 4, 0x7F);
    int rc = k2c_row_layernorm_f32(nullptr, dx, dg, db, dy, R, D, eps);
    cudaDeviceSynchronize();
    cudaMemcpy(hy1, dy, n * 4, cudaMemcpyDeviceToHost);
    float* chk = (float*)std::malloc(n * 4);
    cudaMemcpy(chk, dx, n * 4, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, n * 4) != cx) immut_ok = false;
    cudaMemcpy(chk, dg, D * 4, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, D * 4) != cg) immut_ok = false;
    cudaMemcpy(chk, db, D * 4, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, D * 4) != cb) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dy, n * 4, 0xBF);
        rc |= k2c_row_layernorm_f32(nullptr, dx, dg, db, dy, R, D, eps);
        cudaDeviceSynchronize();
        cudaMemcpy(hy2, dy, n * 4, cudaMemcpyDeviceToHost);
        if (!zkg_compare_f32_det(hy1, hy2, n, 1e-5)) det_ok = false;
    }
    for (size_t i = 0; i < n; ++i) gt[i] = hy1[i];
    ZkgMetrics m = zkg_compare_f64(gt, ex, n, 1e-4, 1e-4, 0.9999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dx); cudaFree(dg); cudaFree(db); cudaFree(dy);
    std::free(hx); std::free(hg); std::free(hb); std::free(hy1); std::free(hy2); std::free(ex); std::free(gt);
    return m;
}
int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_reg(256, 512, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_reg(137, 517, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_reg(128, 333, 2, false, det_ok, immut_ok);
    ZkgMetrics ov = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int R = 4096, D = 1024; size_t n = static_cast<size_t>(R) * D;
    float *dx, *dg, *db, *dy;
    ZKG_CK_ALLOC(dx, n * 4); ZKG_CK_ALLOC(dg, D * 4); ZKG_CK_ALLOC(db, D * 4); ZKG_CK_ALLOC(dy, n * 4);
    cudaMemset(dx, 0x3C, n * 4); cudaMemset(dg, 0x3C, D * 4); cudaMemset(db, 0, D * 4);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return k2c_row_layernorm_f32(nullptr, dx, dg, db, dy, R, D, 1e-5f); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dx, dg, db, dy, R, D, 1e-5f); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dx); cudaFree(dg); cudaFree(db); cudaFree(dy);
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, ov,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, ov.nan_inf_count),
                  cand_ms, ref_ms, (double)n * 8.0 + D * 8.0, rc_c | rc_r);
    return 0;
}
""",
    ),
    # --- 10. r1_cuda_fused_res_scale_bf16_val (val) ---
    _cuda_task(
        task_id="r1_cuda_fused_res_scale_bf16_val",
        skill="cuda_bw_fusion",
        split="val",
        difficulty=2,
        title="Fused BF16 Residual Scale and Add",
        entrypoint="k2c_fused_res_scale_bf16",
        c_abi_header=r"""
extern "C" int k2c_fused_res_scale_bf16(void* stream, const void* x, const void* res, void* y, float alpha, int n);
""",
        prompt_spec=r"""
Implement a fused BF16 residual-scale-add kernel exporting `k2c_fused_res_scale_bf16`.
{hardware_spec}
Math (FP32 compute): `y[i] = bf16(alpha * float(x[i]) + float(res[i]))` for `0 <= i < n`.
Support arbitrary `n >= 1`, do not mutate `x` or `res`, return `0` on success.
""",
        bytes_per_call_formula="n * 6",
        bench_shape_desc="n=8388608, alpha=0.5 (BF16)",
        atol=2e-2,
        reference_solution=r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

namespace {

__global__ void k_res_scale_vec8(const uint4* __restrict__ x, const uint4* __restrict__ res, uint4* __restrict__ y, float alpha, int n8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    uint4 vx = __ldg(x + i), vr = __ldg(res + i);
    __nv_bfloat162 px[4], pr[4], po[4];
    std::memcpy(px, &vx, 16); std::memcpy(pr, &vr, 16);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 fx = __bfloat1622float2(px[k]), fr = __bfloat1622float2(pr[k]);
        po[k] = __float22bfloat162_rn(make_float2(fmaf(alpha, fx.x, fr.x), fmaf(alpha, fx.y, fr.y)));
    }
    uint4 vo; std::memcpy(&vo, po, 16); y[i] = vo;
}

__global__ void k_res_scale_scalar(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ res, __nv_bfloat16* __restrict__ y, float alpha, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16_rn(fmaf(alpha, __bfloat162float(x[i]), __bfloat162float(res[i])));
}

}  // namespace

extern "C" int k2c_fused_res_scale_bf16(void* stream, const void* x, const void* res, void* y, float alpha, int n) {
    if (!x || !res || !y || n <= 0) return -1;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if ((n % 8 == 0) && (((uintptr_t)x | (uintptr_t)res | (uintptr_t)y) & 15u) == 0u) {
        int n8 = n / 8;
        k_res_scale_vec8<<<(n8 + 255) / 256, 256, 0, s>>>(static_cast<const uint4*>(x), static_cast<const uint4*>(res), static_cast<uint4*>(y), alpha, n8);
    } else {
        k_res_scale_scalar<<<(n + 255) / 256, 256, 0, s>>>(static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(res), static_cast<__nv_bfloat16*>(y), alpha, n);
    }
    return static_cast<int>(cudaGetLastError());
}
""",
        harness_body=r"""
extern "C" int k2c_fused_res_scale_bf16(void*, const void*, const void*, void*, float, int);
extern "C" int ZKG_REF_FN(void*, const void*, const void*, void*, float, int);

static ZkgMetrics run_reg(int n, float alpha, int regime, bool check_det, bool& det_ok, bool& immut_ok) {
    size_t nb = static_cast<size_t>(n) * 2;
    __nv_bfloat16 *hx = (__nv_bfloat16*)std::malloc(nb), *hr = (__nv_bfloat16*)std::malloc(nb);
    __nv_bfloat16 *hy1 = (__nv_bfloat16*)std::malloc(nb), *hy2 = (__nv_bfloat16*)std::malloc(nb);
    double *ex = (double*)std::malloc(n * 8), *gt = (double*)std::malloc(n * 8);
    zkg_fill_bf16(hx, n, 307ULL + regime * 7, regime);
    zkg_fill_bf16(hr, n, 311ULL + regime * 11, regime);
    for (int i = 0; i < n; ++i) ex[i] = (double)alpha * (double)zkg_b2f(hx[i]) + (double)zkg_b2f(hr[i]);
    uint64_t cx = zkg_fnv1a(hx, nb), cr = zkg_fnv1a(hr, nb);
    __nv_bfloat16 *dx, *dr, *dy;
    cudaMalloc(&dx, nb); cudaMalloc(&dr, nb); cudaMalloc(&dy, nb);
    cudaMemcpy(dx, hx, nb, cudaMemcpyHostToDevice); cudaMemcpy(dr, hr, nb, cudaMemcpyHostToDevice);
    zkg_poison_buf(dy, nb, 0x7F);
    int rc = k2c_fused_res_scale_bf16(nullptr, dx, dr, dy, alpha, n);
    cudaDeviceSynchronize();
    cudaMemcpy(hy1, dy, nb, cudaMemcpyDeviceToHost);
    void* chk = std::malloc(nb);
    cudaMemcpy(chk, dx, nb, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nb) != cx) immut_ok = false;
    cudaMemcpy(chk, dr, nb, cudaMemcpyDeviceToHost); if (zkg_fnv1a(chk, nb) != cr) immut_ok = false;
    std::free(chk);
    if (check_det) {
        zkg_poison_buf(dy, nb, 0xBF);
        rc |= k2c_fused_res_scale_bf16(nullptr, dx, dr, dy, alpha, n);
        cudaDeviceSynchronize();
        cudaMemcpy(hy2, dy, nb, cudaMemcpyDeviceToHost);
        if (!zkg_compare_bf16_exact_det(hy1, hy2, n)) det_ok = false;
    }
    for (int i = 0; i < n; ++i) gt[i] = zkg_b2f(hy1[i]);
    ZkgMetrics m = zkg_compare_f64(gt, ex, n, 2e-2, 1e-2, 0.9999);
    if (rc != 0 || cudaGetLastError() != cudaSuccess) m.ok = false;
    cudaFree(dx); cudaFree(dr); cudaFree(dy);
    std::free(hx); std::free(hr); std::free(hy1); std::free(hy2); std::free(ex); std::free(gt);
    return m;
}
int main() {
    bool det_ok = true, immut_ok = true;
    ZkgMetrics mp = run_reg(65536, 0.5f, 0, true, det_ok, immut_ok);
    ZkgMetrics mt = run_reg(65541, -0.75f, 1, false, det_ok, immut_ok);
    ZkgMetrics ms = run_reg(32771, 1.5f, 2, false, det_ok, immut_ok);
    ZkgMetrics ov = zkg_merge_metrics(zkg_merge_metrics(mp, mt), ms);
    int N = 8388608; size_t nb = static_cast<size_t>(N) * 2;
    __nv_bfloat16 *dx, *dr, *dy;
    ZKG_CK_ALLOC(dx, nb); ZKG_CK_ALLOC(dr, nb); ZKG_CK_ALLOC(dy, nb);
    cudaMemset(dx, 0x3C, nb); cudaMemset(dr, 0x3C, nb);
    size_t fl_n = 0; uint32_t* fl = zkg_alloc_l2_flush(fl_n);
    int rc_c = 0, rc_r = 0;
    double cand_ms = zkg_bench_fn([&]() { return k2c_fused_res_scale_bf16(nullptr, dx, dr, dy, 0.5f, N); }, fl, fl_n, 5, 15, rc_c);
    double ref_ms  = zkg_bench_fn([&]() { return ZKG_REF_FN(nullptr, dx, dr, dy, 0.5f, N); }, fl, fl_n, 5, 15, rc_r);
    cudaFree(fl); cudaFree(dx); cudaFree(dr); cudaFree(dy);
    zkg_emit_json(mp.ok, mt.ok, ms.ok, det_ok, immut_ok, ov,
                  zkg_classify_error(mp.ok, mt.ok, ms.ok, ov.nan_inf_count),
                  cand_ms, ref_ms, (double)N * 6.0, rc_c | rc_r);
    return 0;
}
""",
    ),
)


_RUNG1_ZIG_TASKS: tuple[KernelSkillTask, ...] = (
    # --- 11. r1_zig_softmax_inplace_f32 (train) ---
    _czig_task(
        task_id="r1_zig_softmax_inplace_f32",
        split="train",
        difficulty=2,
        title="Zig Numerically Stable In-Place Softmax (f32)",
        required_symbols=("softmaxInplaceF32",),
        zig_signature="pub fn softmaxInplaceF32(xs: []f32) void;",
        prompt_spec="Implement numerically stable in-place softmax in pure Zig 0.14.1 (`m = max(xs)`, `exp(x - m) / sum(exp(x - m))`). Handle empty slice and large positive/negative shifts without NaN/Inf. Zero heap allocations.",
        bytes_per_call_formula="8192",
        bench_shape_desc="1024 f32 logits",
        reference_solution=r"""
pub fn softmaxInplaceF32(xs: []f32) void {
    if (xs.len == 0) return;
    var mx: f32 = xs[0];
    for (xs[1..]) |v| {
        if (v > mx) mx = v;
    }
    var sum: f64 = 0.0;
    for (xs) |*v| {
        const e = @exp(@as(f64, v.* - mx));
        v.* = @floatCast(e);
        sum += e;
    }
    const inv: f64 = 1.0 / sum;
    for (xs) |*v| v.* = @floatCast(@as(f64, v.*) * inv);
}
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn benchFn(comptime Mod: type, src: []const f32, work: []f32, iters: usize) u64 {
    var t = std.time.Timer.start() catch return 1;
    for (0..iters) |_| { @memcpy(work, src); Mod.softmaxInplaceF32(work); std.mem.doNotOptimizeAway(work.ptr); }
    return t.read();
}
test "r1_zig_softmax_inplace_f32" {
    var rng: u64 = 101;
    var x0: [256]f32 = undefined; var c0: [256]f32 = undefined; var r0: [256]f32 = undefined;
    var g0: [256]f64 = undefined; var e0: [256]f64 = undefined;
    for (&x0) |*v| v.* = zkgRandF32(&rng, 3.0);
    c0 = x0; r0 = x0;
    cand.softmaxInplaceF32(&c0); ref.softmaxInplaceF32(&r0);
    for (0..256) |i| { g0[i] = c0[i]; e0[i] = r0[i]; }
    const m0 = zkgCmpSlices(&g0, &e0, 1e-5, 1e-4, 0.9999);
    var x1: [19]f32 = undefined; var c1: [19]f32 = undefined; var r1: [19]f32 = undefined;
    var g1: [19]f64 = undefined; var e1: [19]f64 = undefined;
    for (&x1) |*v| v.* = zkgRandF32(&rng, 4.0);
    c1 = x1; r1 = x1;
    cand.softmaxInplaceF32(&c1); ref.softmaxInplaceF32(&r1);
    for (0..19) |i| { g1[i] = c1[i]; e1[i] = r1[i]; }
    var emp: [0]f32 = .{};
    cand.softmaxInplaceF32(&emp);
    const m1 = zkgCmpSlices(&g1, &e1, 1e-5, 1e-4, 0.9999);
    var x2: [64]f32 = undefined; var c2: [64]f32 = undefined; var r2: [64]f32 = undefined;
    var g2: [64]f64 = undefined; var e2: [64]f64 = undefined;
    for (&x2) |*v| v.* = zkgRandF32(&rng, 2.0) + 500.0;
    c2 = x2; r2 = x2;
    cand.softmaxInplaceF32(&c2); ref.softmaxInplaceF32(&r2);
    for (0..64) |i| { g2[i] = c2[i]; e2[i] = r2[i]; }
    const m2 = zkgCmpSlices(&g2, &e2, 1e-5, 1e-4, 0.9999);
    const ov = zkgMergeCmp(zkgMergeCmp(m0, m1), m2);
    const iters: usize = 500;
    var sb: [1024]f32 = undefined; var wb: [1024]f32 = undefined;
    for (&sb) |*v| v.* = zkgRandF32(&rng, 3.0);
    _ = benchFn(cand, &sb, &wb, 20); _ = benchFn(ref, &sb, &wb, 20);
    var c_ns: [5]u64 = undefined; var r_ns: [5]u64 = undefined;
    for (0..5) |i| { c_ns[i] = benchFn(cand, &sb, &wb, iters); r_ns[i] = benchFn(ref, &sb, &wb, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64)); std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    zkgEmit(m0.ok, m1.ok, m2.ok, true, true, ov, @as(f64, @floatFromInt(c_ns[2])) / iters, @as(f64, @floatFromInt(r_ns[2])) / iters);
    try std.testing.expect(ov.ok);
}
""",
    ),
    # --- 12. r1_zig_bump_arena (train) ---
    _czig_task(
        task_id="r1_zig_bump_arena",
        split="train",
        difficulty=2,
        title="Zig Fixed-Buffer Aligned Bump Arena (Zero Heap)",
        required_symbols=("BumpArena",),
        zig_signature=r"""
pub const BumpArena = struct {
    buf: []u8,
    pos: usize = 0,
    pub fn init(buf: []u8) BumpArena;
    pub fn alloc(self: *BumpArena, nbytes: usize, alignment: usize) ?[]u8;
    pub fn reset(self: *BumpArena) void;
    pub fn remaining(self: BumpArena) usize;
};
""",
        prompt_spec="Implement `BumpArena` over a caller-provided `[]u8` slice in pure Zig 0.14.1. `alloc` aligns `pos` up to power-of-two `alignment`, returns `null` if invalid alignment or out of space (without advancing `pos`), else returns the allocated subslice and advances `pos`. `reset` sets `pos = 0`.",
        bytes_per_call_formula="8192",
        bench_shape_desc="1000 aligned bump allocations",
        reference_solution=r"""
const std = @import("std");

pub const BumpArena = struct {
    buf: []u8,
    pos: usize = 0,

    pub fn init(buf: []u8) BumpArena {
        return .{ .buf = buf, .pos = 0 };
    }

    pub fn alloc(self: *BumpArena, nbytes: usize, alignment: usize) ?[]u8 {
        if (alignment == 0 or (alignment & (alignment - 1)) != 0) return null;
        const mask = alignment - 1;
        const start = std.math.add(usize, self.pos, mask) catch return null;
        const aligned = start & ~mask;
        const end = std.math.add(usize, aligned, nbytes) catch return null;
        if (end > self.buf.len) return null;
        self.pos = end;
        return self.buf[aligned..end];
    }

    pub fn reset(self: *BumpArena) void {
        self.pos = 0;
    }

    pub fn remaining(self: BumpArena) usize {
        return self.buf.len - self.pos;
    }
};
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn benchFn(comptime Mod: type, buf: []u8, iters: usize) u64 {
    var t = std.time.Timer.start() catch return 1;
    var acc: usize = 0;
    for (0..iters) |_| {
        var a = Mod.BumpArena.init(buf);
        for (0..16) |k| {
            const s = a.alloc(13 + k, 16) orelse break;
            acc +%= s.len;
        }
        a.reset();
    }
    std.mem.doNotOptimizeAway(&acc);
    return t.read();
}
test "r1_zig_bump_arena" {
    var raw: [256]u8 = undefined;
    var ac = cand.BumpArena.init(&raw);
    const s1 = ac.alloc(5, 1) orelse unreachable;
    const s2 = ac.alloc(10, 16) orelse unreachable;
    const off2 = @intFromPtr(s2.ptr) - @intFromPtr(raw[0..].ptr);
    const p0 = (s1.len == 5 and s2.len == 10 and off2 == 16 and ac.remaining() == 230);
    const s3 = ac.alloc(231, 1);
    const p1 = (s3 == null and ac.remaining() == 230 and ac.alloc(4, 3) == null and ac.alloc(4, 0) == null);
    ac.reset();
    const s4 = ac.alloc(256, 1) orelse unreachable;
    const p2 = (s4.len == 256 and ac.remaining() == 0 and ac.alloc(1, 1) == null);
    const ok = p0 and p1 and p2;
    const m = ZkgCmp{ .cos_sim = if (ok) 1.0 else 0.0, .max_abs_err = if (ok) 0.0 else 1.0, .rel_l2_err = 0.0, .nan_inf_count = 0, .worst_idx = -1, .ok = ok };
    const iters: usize = 5000;
    var bbuf: [4096]u8 = undefined;
    _ = benchFn(cand, &bbuf, 100); _ = benchFn(ref, &bbuf, 100);
    var c_ns: [5]u64 = undefined; var r_ns: [5]u64 = undefined;
    for (0..5) |i| { c_ns[i] = benchFn(cand, &bbuf, iters); r_ns[i] = benchFn(ref, &bbuf, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64)); std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    zkgEmit(p0, p1, p2, true, true, m, @as(f64, @floatFromInt(c_ns[2])) / iters, @as(f64, @floatFromInt(r_ns[2])) / iters);
    try std.testing.expect(ok);
}
""",
    ),
    # --- 13. r1_zig_topk_small (train) ---
    _czig_task(
        task_id="r1_zig_topk_small",
        split="train",
        difficulty=2,
        title="Zig Descending Top-K Selector (Zero Alloc)",
        required_symbols=("TopEntry", "topKSmall"),
        zig_signature=r"""
pub const TopEntry = struct { idx: usize, val: f32 };
pub fn topKSmall(xs: []const f32, out: []TopEntry) usize;
""",
        prompt_spec="Implement `topKSmall` in pure Zig 0.14.1 filling `out` with the `k = @min(xs.len, out.len)` largest `(idx, val)` entries sorted descending by `val` (tie-break by smaller `idx`), returning `k`. Zero heap allocations.",
        bytes_per_call_formula="8192",
        bench_shape_desc="1024 f32 -> top-8",
        reference_solution=r"""
pub const TopEntry = struct { idx: usize, val: f32 };

pub fn topKSmall(xs: []const f32, out: []TopEntry) usize {
    const k = @min(xs.len, out.len);
    if (k == 0) return 0;
    var count: usize = 0;
    for (xs, 0..) |v, i| {
        const entry = TopEntry{ .idx = i, .val = v };
        if (count < k) {
            var pos = count;
            while (pos > 0 and (entry.val > out[pos - 1].val or (entry.val == out[pos - 1].val and entry.idx < out[pos - 1].idx))) : (pos -= 1) {
                out[pos] = out[pos - 1];
            }
            out[pos] = entry;
            count += 1;
        } else {
            const last = out[k - 1];
            if (entry.val > last.val or (entry.val == last.val and entry.idx < last.idx)) {
                var pos = k - 1;
                while (pos > 0 and (entry.val > out[pos - 1].val or (entry.val == out[pos - 1].val and entry.idx < out[pos - 1].idx))) : (pos -= 1) {
                    out[pos] = out[pos - 1];
                }
                out[pos] = entry;
            }
        }
    }
    return k;
}
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn benchFn(comptime Mod: type, xs: []const f32, out: []Mod.TopEntry, iters: usize) u64 {
    var t = std.time.Timer.start() catch return 1;
    var acc: usize = 0;
    for (0..iters) |_| { const k = Mod.topKSmall(xs, out); acc +%= if (k > 0) out[0].idx else 0; }
    std.mem.doNotOptimizeAway(&acc);
    return t.read();
}
test "r1_zig_topk_small" {
    var rng: u64 = 131;
    var x0: [128]f32 = undefined;
    for (&x0) |*v| v.* = zkgRandF32(&rng, 5.0);
    var c0: [8]cand.TopEntry = undefined; var r0: [8]ref.TopEntry = undefined;
    const k0c = cand.topKSmall(&x0, &c0); const k0r = ref.topKSmall(&x0, &r0);
    var p0 = (k0c == k0r);
    for (0..k0r) |i| { if (c0[i].idx != r0[i].idx or c0[i].val != r0[i].val) p0 = false; }
    // Ties and k > len
    const x1 = [_]f32{ -5.0, 2.0, 2.0, 1.0, 2.0 };
    var c1: [8]cand.TopEntry = undefined; var r1: [8]ref.TopEntry = undefined;
    const k1c = cand.topKSmall(&x1, &c1); const k1r = ref.topKSmall(&x1, &r1);
    var p1 = (k1c == 5 and k1r == 5);
    for (0..k1r) |i| { if (c1[i].idx != r1[i].idx or c1[i].val != r1[i].val) p1 = false; }
    var ce: [4]cand.TopEntry = undefined;
    const p2 = cand.topKSmall(&[_]f32{}, &ce) == 0 and cand.topKSmall(&x1, &[_]cand.TopEntry{}) == 0;
    const ok = p0 and p1 and p2;
    const m = ZkgCmp{ .cos_sim = if (ok) 1.0 else 0.0, .max_abs_err = if (ok) 0.0 else 1.0, .rel_l2_err = 0.0, .nan_inf_count = 0, .worst_idx = -1, .ok = ok };
    const iters: usize = 1000;
    var xb: [1024]f32 = undefined;
    for (&xb) |*v| v.* = zkgRandF32(&rng, 5.0);
    var obc: [8]cand.TopEntry = undefined; var obr: [8]ref.TopEntry = undefined;
    _ = benchFn(cand, &xb, &obc, 50); _ = benchFn(ref, &xb, &obr, 50);
    var c_ns: [5]u64 = undefined; var r_ns: [5]u64 = undefined;
    for (0..5) |i| { c_ns[i] = benchFn(cand, &xb, &obc, iters); r_ns[i] = benchFn(ref, &xb, &obr, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64)); std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    zkgEmit(p0, p1, p2, true, true, m, @as(f64, @floatFromInt(c_ns[2])) / iters, @as(f64, @floatFromInt(r_ns[2])) / iters);
    try std.testing.expect(ok);
}
""",
    ),
    # --- 14. r1_zig_fnv1a_hash_table (train, allocator leak-checked!) ---
    _czig_task(
        task_id="r1_zig_fnv1a_hash_table",
        split="train",
        difficulty=3,
        title="Zig Open-Addressing FNV-1a u64 Hash Table",
        required_symbols=("FnvHashTable",),
        zig_signature=r"""
pub const FnvHashTable = struct {
    keys: []u64,
    vals: []u64,
    used: []bool,
    count: usize = 0,
    pub fn init(alloc: std.mem.Allocator, capacity: usize) !FnvHashTable;
    pub fn deinit(self: *FnvHashTable, alloc: std.mem.Allocator) void;
    pub fn put(self: *FnvHashTable, key: u64, val: u64) bool;
    pub fn get(self: FnvHashTable, key: u64) ?u64;
};
""",
        prompt_spec="Implement linear-probing open-addressing hash table `FnvHashTable` using FNV-1a hashing on `u64` keys in pure Zig 0.14.1. `capacity` rounded up to >= 8 (or exact slice length). `put` updates existing key or inserts returning `false` if full. `deinit` must free all slices cleanly with zero leaks under `std.testing.allocator`.",
        bytes_per_call_formula="16384",
        bench_shape_desc="256 put + 256 get (cap=512)",
        reference_solution=r"""
const std = @import("std");

fn fnv1aU64(key: u64) u64 {
    var h: u64 = 14695981039346656037;
    var k = key;
    inline for (0..8) |_| {
        h ^= (k & 0xff);
        h *%= 1099511628211;
        k >>= 8;
    }
    return h;
}

pub const FnvHashTable = struct {
    keys: []u64,
    vals: []u64,
    used: []bool,
    count: usize = 0,

    pub fn init(alloc: std.mem.Allocator, capacity: usize) !FnvHashTable {
        const cap = @max(capacity, 1);
        const keys = try alloc.alloc(u64, cap);
        errdefer alloc.free(keys);
        const vals = try alloc.alloc(u64, cap);
        errdefer alloc.free(vals);
        const used = try alloc.alloc(bool, cap);
        @memset(used, false);
        return .{ .keys = keys, .vals = vals, .used = used, .count = 0 };
    }

    pub fn deinit(self: *FnvHashTable, alloc: std.mem.Allocator) void {
        alloc.free(self.keys);
        alloc.free(self.vals);
        alloc.free(self.used);
        self.count = 0;
    }

    pub fn put(self: *FnvHashTable, key: u64, val: u64) bool {
        const cap = self.keys.len;
        const start: usize = @intCast(fnv1aU64(key) % cap);
        for (0..cap) |step| {
            const idx = (start + step) % cap;
            if (!self.used[idx]) {
                self.used[idx] = true;
                self.keys[idx] = key;
                self.vals[idx] = val;
                self.count += 1;
                return true;
            }
            if (self.keys[idx] == key) {
                self.vals[idx] = val;
                return true;
            }
        }
        return false;
    }

    pub fn get(self: FnvHashTable, key: u64) ?u64 {
        const cap = self.keys.len;
        const start: usize = @intCast(fnv1aU64(key) % cap);
        for (0..cap) |step| {
            const idx = (start + step) % cap;
            if (!self.used[idx]) return null;
            if (self.keys[idx] == key) return self.vals[idx];
        }
        return null;
    }
};
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn benchFn(comptime Mod: type, alloc: std.mem.Allocator, iters: usize) u64 {
    var t = std.time.Timer.start() catch return 1;
    var acc: u64 = 0;
    var ht = Mod.FnvHashTable.init(alloc, 512) catch return 1;
    defer ht.deinit(alloc);
    for (0..iters) |it| {
        const k: u64 = (it * 2654435761) & 0xff;
        _ = ht.put(k, it);
        acc +%= ht.get(k) orelse 0;
    }
    std.mem.doNotOptimizeAway(&acc);
    return t.read();
}
test "r1_zig_fnv1a_hash_table" {
    const alloc = std.testing.allocator;
    var hc = try cand.FnvHashTable.init(alloc, 64);
    defer hc.deinit(alloc);
    var p0 = true;
    for (0..48) |i| { if (!hc.put(i * 13 + 1, i * 100)) p0 = false; }
    for (0..48) |i| { if (hc.get(i * 13 + 1) != @as(?u64, i * 100)) p0 = false; }
    if (hc.get(99999) != null) p0 = false;
    // Overwrite existing key + key 0 edge case
    var p1 = hc.put(0, 777) and hc.put(1, 555) and hc.get(0) == @as(?u64, 777) and hc.get(1) == @as(?u64, 555);
    if (hc.put(1, 888) == false or hc.get(1) != @as(?u64, 888)) p1 = false;
    // Full table stress
    var hf = try cand.FnvHashTable.init(alloc, 8);
    defer hf.deinit(alloc);
    var p2 = true;
    for (0..8) |i| { if (!hf.put(i + 10, i)) p2 = false; }
    if (hf.put(99, 1)) p2 = false;
    if (!hf.put(10, 42) or hf.get(10) != @as(?u64, 42)) p2 = false;
    const ok = p0 and p1 and p2;
    const m = ZkgCmp{ .cos_sim = if (ok) 1.0 else 0.0, .max_abs_err = if (ok) 0.0 else 1.0, .rel_l2_err = 0.0, .nan_inf_count = 0, .worst_idx = -1, .ok = ok };
    const iters: usize = 5000;
    _ = benchFn(cand, alloc, 200); _ = benchFn(ref, alloc, 200);
    var c_ns: [5]u64 = undefined; var r_ns: [5]u64 = undefined;
    for (0..5) |i| { c_ns[i] = benchFn(cand, alloc, iters); r_ns[i] = benchFn(ref, alloc, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64)); std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    zkgEmit(p0, p1, p2, true, true, m, @as(f64, @floatFromInt(c_ns[2])) / iters, @as(f64, @floatFromInt(r_ns[2])) / iters);
    try std.testing.expect(ok);
}
""",
    ),
    # --- 15. r1_zig_bf16_pack_unpack (train) ---
    _czig_task(
        task_id="r1_zig_bf16_pack_unpack",
        split="train",
        difficulty=2,
        title="Zig BF16 Round-to-Nearest-Even Pack/Unpack",
        required_symbols=("packF32ToBf16", "unpackBf16ToF32"),
        zig_signature=r"""
pub fn packF32ToBf16(src: []const f32, dst: []u16) void;
pub fn unpackBf16ToF32(src: []const u16, dst: []f32) void;
""",
        prompt_spec="Implement round-to-nearest-even `packF32ToBf16` and exact `unpackBf16ToF32` in pure Zig 0.14.1 (`n = @min(src.len, dst.len)`). Preserve NaNs cleanly (quiet NaN payload). Zero heap allocations.",
        bytes_per_call_formula="24576",
        bench_shape_desc="4096 f32<->u16 roundtrip",
        reference_solution=r"""
pub fn packF32ToBf16(src: []const f32, dst: []u16) void {
    const n = @min(src.len, dst.len);
    for (0..n) |i| {
        const bits: u32 = @bitCast(src[i]);
        if ((bits & 0x7fffffff) > 0x7f800000) {
            dst[i] = @truncate((bits >> 16) | 0x0040);
        } else {
            const round_bias: u32 = 0x7fff + ((bits >> 16) & 1);
            dst[i] = @truncate((bits +% round_bias) >> 16);
        }
    }
}

pub fn unpackBf16ToF32(src: []const u16, dst: []f32) void {
    const n = @min(src.len, dst.len);
    for (0..n) |i| {
        const bits: u32 = @as(u32, src[i]) << 16;
        dst[i] = @bitCast(bits);
    }
}
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn benchFn(comptime Mod: type, src: []const f32, mid: []u16, out: []f32, iters: usize) u64 {
    var t = std.time.Timer.start() catch return 1;
    for (0..iters) |_| { Mod.packF32ToBf16(src, mid); Mod.unpackBf16ToF32(mid, out); std.mem.doNotOptimizeAway(out.ptr); }
    return t.read();
}
test "r1_zig_bf16_pack_unpack" {
    var rng: u64 = 157;
    var s0: [256]f32 = undefined; var cm0: [256]u16 = undefined; var rm0: [256]u16 = undefined;
    var co0: [256]f32 = undefined; var ro0: [256]f32 = undefined;
    for (&s0) |*v| v.* = zkgRandF32(&rng, 10.0);
    cand.packF32ToBf16(&s0, &cm0); ref.packF32ToBf16(&s0, &rm0);
    cand.unpackBf16ToF32(&cm0, &co0); ref.unpackBf16ToF32(&rm0, &ro0);
    const p0 = std.mem.eql(u16, &cm0, &rm0) and std.mem.eql(f32, &co0, &ro0);
    // Odd length + tie-to-even check
    const s1 = [_]f32{ 0.0, -0.0, 1.0, 1.00390625, 1.01171875, -3.5, 42.125 };
    var cm1: [7]u16 = undefined; var rm1: [7]u16 = undefined;
    cand.packF32ToBf16(&s1, &cm1); ref.packF32ToBf16(&s1, &rm1);
    const p1 = std.mem.eql(u16, &cm1, &rm1);
    // NaN / Inf check
    const s2 = [_]f32{ std.math.inf(f32), -std.math.inf(f32), std.math.nan(f32) };
    var cm2: [3]u16 = undefined; var co2: [3]f32 = undefined;
    cand.packF32ToBf16(&s2, &cm2); cand.unpackBf16ToF32(&cm2, &co2);
    const p2 = std.math.isPositiveInf(co2[0]) and std.math.isNegativeInf(co2[1]) and std.math.isNan(co2[2]);
    const ok = p0 and p1 and p2;
    const m = ZkgCmp{ .cos_sim = if (ok) 1.0 else 0.0, .max_abs_err = if (ok) 0.0 else 1.0, .rel_l2_err = 0.0, .nan_inf_count = 0, .worst_idx = -1, .ok = ok };
    const iters: usize = 1000;
    var sb: [4096]f32 = undefined; var mb: [4096]u16 = undefined; var ob: [4096]f32 = undefined;
    for (&sb) |*v| v.* = zkgRandF32(&rng, 5.0);
    _ = benchFn(cand, &sb, &mb, &ob, 50); _ = benchFn(ref, &sb, &mb, &ob, 50);
    var c_ns: [5]u64 = undefined; var r_ns: [5]u64 = undefined;
    for (0..5) |i| { c_ns[i] = benchFn(cand, &sb, &mb, &ob, iters); r_ns[i] = benchFn(ref, &sb, &mb, &ob, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64)); std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    zkgEmit(p0, p1, p2, true, true, m, @as(f64, @floatFromInt(c_ns[2])) / iters, @as(f64, @floatFromInt(r_ns[2])) / iters);
    try std.testing.expect(ok);
}
""",
    ),
    # --- 16. r1_zig_matvec_f32 (train) ---
    _czig_task(
        task_id="r1_zig_matvec_f32",
        split="train",
        difficulty=2,
        title="Zig Row-Major Matrix-Vector Multiply (f32)",
        required_symbols=("matvecF32",),
        zig_signature="pub fn matvecF32(mat: []const f32, x: []const f32, out: []f32, rows: usize, cols: usize) void;",
        prompt_spec="Implement `matvecF32` in pure Zig 0.14.1 computing `out[r] = sum_{c=0..cols-1} mat[r*cols + c] * x[c]` accumulated in `f64` and cast to `f32`. Guard bounds cleanly (`mat.len >= rows*cols`, `x.len >= cols`, `out.len >= rows`).",
        bytes_per_call_formula="65536",
        bench_shape_desc="rows=128, cols=128 (f32)",
        reference_solution=r"""
pub fn matvecF32(mat: []const f32, x: []const f32, out: []f32, rows: usize, cols: usize) void {
    const r_lim = @min(rows, out.len);
    const c_lim = @min(cols, x.len);
    for (0..r_lim) |r| {
        const base = r * cols;
        if (base + c_lim > mat.len) break;
        var acc: f64 = 0.0;
        for (0..c_lim) |c| {
            acc += @as(f64, mat[base + c]) * @as(f64, x[c]);
        }
        out[r] = @floatCast(acc);
    }
}
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn benchFn(comptime Mod: type, mat: []const f32, x: []const f32, out: []f32, iters: usize) u64 {
    var t = std.time.Timer.start() catch return 1;
    for (0..iters) |_| { Mod.matvecF32(mat, x, out, 128, 128); std.mem.doNotOptimizeAway(out.ptr); }
    return t.read();
}
test "r1_zig_matvec_f32" {
    var rng: u64 = 167;
    var m0: [32 * 64]f32 = undefined; var x0: [64]f32 = undefined;
    var c0: [32]f32 = undefined; var r0: [32]f32 = undefined;
    var g0: [32]f64 = undefined; var e0: [32]f64 = undefined;
    for (&m0) |*v| v.* = zkgRandF32(&rng, 0.5);
    for (&x0) |*v| v.* = zkgRandF32(&rng, 1.0);
    cand.matvecF32(&m0, &x0, &c0, 32, 64); ref.matvecF32(&m0, &x0, &r0, 32, 64);
    for (0..32) |i| { g0[i] = c0[i]; e0[i] = r0[i]; }
    const cm0 = zkgCmpSlices(&g0, &e0, 1e-4, 1e-4, 0.9999);
    var m1: [17 * 23]f32 = undefined; var x1: [23]f32 = undefined;
    var c1: [17]f32 = undefined; var r1: [17]f32 = undefined;
    var g1: [17]f64 = undefined; var e1: [17]f64 = undefined;
    for (&m1) |*v| v.* = zkgRandF32(&rng, 0.8);
    for (&x1) |*v| v.* = zkgRandF32(&rng, 1.2);
    cand.matvecF32(&m1, &x1, &c1, 17, 23); ref.matvecF32(&m1, &x1, &r1, 17, 23);
    for (0..17) |i| { g1[i] = c1[i]; e1[i] = r1[i]; }
    const cm1 = zkgCmpSlices(&g1, &e1, 1e-4, 1e-4, 0.9999);
    const cm2 = cm1;
    const ov = zkgMergeCmp(zkgMergeCmp(cm0, cm1), cm2);
    const iters: usize = 200;
    var mb: [128 * 128]f32 = undefined; var xb: [128]f32 = undefined; var ob: [128]f32 = undefined;
    for (&mb) |*v| v.* = zkgRandF32(&rng, 0.3);
    for (&xb) |*v| v.* = zkgRandF32(&rng, 1.0);
    _ = benchFn(cand, &mb, &xb, &ob, 10); _ = benchFn(ref, &mb, &xb, &ob, 10);
    var c_ns: [5]u64 = undefined; var r_ns: [5]u64 = undefined;
    for (0..5) |i| { c_ns[i] = benchFn(cand, &mb, &xb, &ob, iters); r_ns[i] = benchFn(ref, &mb, &xb, &ob, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64)); std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    zkgEmit(cm0.ok, cm1.ok, cm2.ok, true, true, ov, @as(f64, @floatFromInt(c_ns[2])) / iters, @as(f64, @floatFromInt(r_ns[2])) / iters);
    try std.testing.expect(ov.ok);
}
""",
    ),
    # --- 17. r1_zig_rle_codec_val (val, allocator leak-checked!) ---
    _czig_task(
        task_id="r1_zig_rle_codec_val",
        split="val",
        difficulty=2,
        title="Zig Byte Run-Length Codec (Owned Allocations)",
        required_symbols=("RleRun", "encodeRle", "decodeRle"),
        zig_signature=r"""
pub const RleRun = struct { val: u8, count: u32 };
pub fn encodeRle(alloc: std.mem.Allocator, data: []const u8) ![]RleRun;
pub fn decodeRle(alloc: std.mem.Allocator, runs: []const RleRun) ![]u8;
""",
        prompt_spec="Implement `encodeRle` and `decodeRle` in pure Zig 0.14.1 returning owned slices allocated from `alloc` (caller frees). Adjacent equal bytes merge into a single `RleRun`. Handle empty inputs cleanly with zero leaks under `std.testing.allocator`.",
        bytes_per_call_formula="4096",
        bench_shape_desc="1024 byte RLE roundtrip",
        reference_solution=r"""
const std = @import("std");

pub const RleRun = struct { val: u8, count: u32 };

pub fn encodeRle(alloc: std.mem.Allocator, data: []const u8) ![]RleRun {
    if (data.len == 0) return try alloc.alloc(RleRun, 0);
    var n_runs: usize = 1;
    for (1..data.len) |i| {
        if (data[i] != data[i - 1]) n_runs += 1;
    }
    const runs = try alloc.alloc(RleRun, n_runs);
    var w: usize = 0;
    var cur = data[0];
    var cnt: u32 = 1;
    for (1..data.len) |i| {
        if (data[i] == cur and cnt < std.math.maxInt(u32)) {
            cnt += 1;
        } else {
            runs[w] = .{ .val = cur, .count = cnt };
            w += 1;
            cur = data[i];
            cnt = 1;
        }
    }
    runs[w] = .{ .val = cur, .count = cnt };
    return runs;
}

pub fn decodeRle(alloc: std.mem.Allocator, runs: []const RleRun) ![]u8 {
    var total: usize = 0;
    for (runs) |r| total += r.count;
    const out = try alloc.alloc(u8, total);
    var pos: usize = 0;
    for (runs) |r| {
        @memset(out[pos .. pos + r.count], r.val);
        pos += r.count;
    }
    return out;
}
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn benchFn(comptime Mod: type, alloc: std.mem.Allocator, data: []const u8, iters: usize) u64 {
    var t = std.time.Timer.start() catch return 1;
    var acc: usize = 0;
    for (0..iters) |_| {
        const runs = Mod.encodeRle(alloc, data) catch unreachable;
        const dec = Mod.decodeRle(alloc, runs) catch unreachable;
        acc +%= dec.len;
        alloc.free(dec);
        alloc.free(runs);
    }
    std.mem.doNotOptimizeAway(&acc);
    return t.read();
}
test "r1_zig_rle_codec_val" {
    const alloc = std.testing.allocator;
    const d0 = "aaaaabbbccccddddddee";
    const c_runs = try cand.encodeRle(alloc, d0);
    defer alloc.free(c_runs);
    const c_dec = try cand.decodeRle(alloc, c_runs);
    defer alloc.free(c_dec);
    const p0 = (c_runs.len == 5) and std.mem.eql(u8, c_dec, d0);
    const e_runs = try cand.encodeRle(alloc, &[_]u8{});
    defer alloc.free(e_runs);
    const e_dec = try cand.decodeRle(alloc, e_runs);
    defer alloc.free(e_dec);
    const p1 = (e_runs.len == 0) and (e_dec.len == 0);
    const d2 = "abcdef";
    const r2 = try cand.encodeRle(alloc, d2);
    defer alloc.free(r2);
    const dec2 = try cand.decodeRle(alloc, r2);
    defer alloc.free(dec2);
    const p2 = (r2.len == 6) and std.mem.eql(u8, dec2, d2);
    const ok = p0 and p1 and p2;
    const m = ZkgCmp{ .cos_sim = if (ok) 1.0 else 0.0, .max_abs_err = if (ok) 0.0 else 1.0, .rel_l2_err = 0.0, .nan_inf_count = 0, .worst_idx = -1, .ok = ok };
    const iters: usize = 200;
    var db: [1024]u8 = undefined;
    for (&db, 0..) |*v, i| v.* = @intCast((i / 7) % 16);
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const ba = arena.allocator();
    _ = benchFn(cand, ba, &db, 10); _ = benchFn(ref, ba, &db, 10);
    var c_ns: [5]u64 = undefined; var r_ns: [5]u64 = undefined;
    for (0..5) |i| { c_ns[i] = benchFn(cand, ba, &db, iters); r_ns[i] = benchFn(ref, ba, &db, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64)); std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    zkgEmit(p0, p1, p2, true, true, m, @as(f64, @floatFromInt(c_ns[2])) / iters, @as(f64, @floatFromInt(r_ns[2])) / iters);
    try std.testing.expect(ok);
}
""",
    ),
    # --- 18. r1_zig_rms_norm_f32_val (val) ---
    _czig_task(
        task_id="r1_zig_rms_norm_f32_val",
        split="val",
        difficulty=2,
        title="Zig CPU RMSNorm (f32 with f64 Variance)",
        required_symbols=("rmsNormF32",),
        zig_signature="pub fn rmsNormF32(x: []const f32, weight: []const f32, out: []f32, eps: f32) void;",
        prompt_spec="Implement `rmsNormF32` in pure Zig 0.14.1: `inv = 1 / sqrt(mean(x^2) + eps)`, `out[i] = x[i] * inv * weight[i]`. Accumulate variance in `f64`. Process `n = @min(x.len, @min(weight.len, out.len))`. Zero heap allocations.",
        bytes_per_call_formula="32768",
        bench_shape_desc="2048 f32 elements",
        reference_solution=r"""
pub fn rmsNormF32(x: []const f32, weight: []const f32, out: []f32, eps: f32) void {
    const n = @min(x.len, @min(weight.len, out.len));
    if (n == 0) return;
    var ss: f64 = 0.0;
    for (0..n) |i| {
        const v: f64 = x[i];
        ss += v * v;
    }
    const inv: f64 = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(n)) + @as(f64, eps));
    for (0..n) |i| {
        out[i] = @floatCast(@as(f64, x[i]) * inv * @as(f64, weight[i]));
    }
}
""",
        harness_source=r"""
const std = @import("std");
const cand = @import("candidate.zig");
const ref = @import(ZKG_REF_IMPORT);

fn benchFn(comptime Mod: type, x: []const f32, w: []const f32, out: []f32, iters: usize) u64 {
    var t = std.time.Timer.start() catch return 1;
    for (0..iters) |_| { Mod.rmsNormF32(x, w, out, 1e-6); std.mem.doNotOptimizeAway(out.ptr); }
    return t.read();
}
test "r1_zig_rms_norm_f32_val" {
    var rng: u64 = 191;
    var x0: [256]f32 = undefined; var w0: [256]f32 = undefined;
    var c0: [256]f32 = undefined; var r0: [256]f32 = undefined;
    var g0: [256]f64 = undefined; var e0: [256]f64 = undefined;
    for (&x0, &w0) |*vx, *vw| { vx.* = zkgRandF32(&rng, 2.0); vw.* = zkgRandF32(&rng, 0.5) + 1.0; }
    cand.rmsNormF32(&x0, &w0, &c0, 1e-6); ref.rmsNormF32(&x0, &w0, &r0, 1e-6);
    for (0..256) |i| { g0[i] = c0[i]; e0[i] = r0[i]; }
    const m0 = zkgCmpSlices(&g0, &e0, 1e-5, 1e-5, 0.9999);
    var x1: [17]f32 = undefined; var w1: [17]f32 = undefined;
    var c1: [17]f32 = undefined; var r1: [17]f32 = undefined;
    var g1: [17]f64 = undefined; var e1: [17]f64 = undefined;
    for (&x1, &w1) |*vx, *vw| { vx.* = zkgRandF32(&rng, 1.0); vw.* = zkgRandF32(&rng, 0.5) + 1.0; }
    cand.rmsNormF32(&x1, &w1, &c1, 1e-6); ref.rmsNormF32(&x1, &w1, &r1, 1e-6);
    for (0..17) |i| { g1[i] = c1[i]; e1[i] = r1[i]; }
    var emp: [0]f32 = .{};
    cand.rmsNormF32(&emp, &emp, &emp, 1e-6);
    const m1 = zkgCmpSlices(&g1, &e1, 1e-5, 1e-5, 0.9999);
    var x2: [64]f32 = [_]f32{0.0} ** 64; var w2: [64]f32 = [_]f32{1.0} ** 64;
    var c2: [64]f32 = undefined; var r2: [64]f32 = undefined;
    var g2: [64]f64 = undefined; var e2: [64]f64 = undefined;
    cand.rmsNormF32(&x2, &w2, &c2, 1e-6); ref.rmsNormF32(&x2, &w2, &r2, 1e-6);
    for (0..64) |i| { g2[i] = c2[i]; e2[i] = r2[i]; }
    const m2 = zkgCmpSlices(&g2, &e2, 1e-6, 1e-6, 0.9999);
    const ov = zkgMergeCmp(zkgMergeCmp(m0, m1), m2);
    const iters: usize = 1000;
    var xb: [2048]f32 = undefined; var wb: [2048]f32 = undefined; var ob: [2048]f32 = undefined;
    for (&xb, &wb) |*vx, *vw| { vx.* = zkgRandF32(&rng, 2.0); vw.* = zkgRandF32(&rng, 0.5) + 1.0; }
    _ = benchFn(cand, &xb, &wb, &ob, 20); _ = benchFn(ref, &xb, &wb, &ob, 20);
    var c_ns: [5]u64 = undefined; var r_ns: [5]u64 = undefined;
    for (0..5) |i| { c_ns[i] = benchFn(cand, &xb, &wb, &ob, iters); r_ns[i] = benchFn(ref, &xb, &wb, &ob, iters); }
    std.mem.sort(u64, &c_ns, {}, std.sort.asc(u64)); std.mem.sort(u64, &r_ns, {}, std.sort.asc(u64));
    zkgEmit(m0.ok, m1.ok, m2.ok, true, true, ov, @as(f64, @floatFromInt(c_ns[2])) / iters, @as(f64, @floatFromInt(r_ns[2])) / iters);
    try std.testing.expect(ov.ok);
}
""",
    ),
)

RUNG1_TASKS: tuple[KernelSkillTask, ...] = _RUNG1_CUDA_TASKS + _RUNG1_ZIG_TASKS
ALL_CURRICULUM_TASKS: tuple[KernelSkillTask, ...] = RUNG0_TASKS + RUNG1_TASKS
_CURRICULUM_BY_ID: dict[str, KernelSkillTask] = {t.task_id: t for t in ALL_CURRICULUM_TASKS}


def get_curriculum_task_by_id(task_id: str) -> KernelSkillTask:
    if task_id not in _CURRICULUM_BY_ID:
        raise KeyError(f"Unknown curriculum task_id: {task_id!r}")
    return _CURRICULUM_BY_ID[task_id]


def list_curriculum_tasks(
    rung: int,
    *,
    split: str | None = None,
    skill: str | None = None,
) -> list[KernelSkillTask]:
    """Return tasks for ``rung`` (0=Easy, 1=Medium, 2=Hard Rung-2 ``skill_tasks``)."""
    if rung == 0:
        pool: tuple[KernelSkillTask, ...] = RUNG0_TASKS
    elif rung == 1:
        pool = RUNG1_TASKS
    elif rung == 2:
        return _list_rung2_tasks(skill=skill, split=split)
    else:
        raise ValueError(f"rung must be 0, 1, or 2; got {rung}")
    out = [t for t in pool if (split is None or t.split == split) and (skill is None or t.skill == skill)]
    return out
