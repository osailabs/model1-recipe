// EXP-0125: Exact Param-Matched Standard 2L Pre-Norm RoPE SwiGLU Transformer Grokking Control
// Pure CUDA + cuBLAS FP32 (zero PyTorch), exact same SplitMix64 40/60 split, V=128, T=8,
// answer-only CE at position 3, full-batch AdamW (beta1=0.9, beta2=0.98, wd=1.0).

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK_CUDA(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

#define CK_BLAS(expr) do { \
    cublasStatus_t _s = (expr); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        std::fprintf(stderr, "cuBLAS error %s:%d: status=%d\n", __FILE__, __LINE__, (int)_s); \
        std::exit(1); \
    } \
} while (0)

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double next_f64() { return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0); }
    double next_normal() {
        double u1 = next_f64();
        if (u1 < 1e-12) u1 = 1e-12;
        double u2 = next_f64();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.2831853071795864769 * u2);
    }
};

// --- CUDA Kernels (Clean FP32 Pre-Norm RoPE SwiGLU Transformer) ---

__global__ void k_embed_fwd(const uint32_t* ids, const float* emb, float* out, int BT, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < BT * D) {
        int r = idx / D, d = idx % D;
        out[idx] = emb[ids[r] * D + d];
    }
}

__global__ void k_embed_bwd(const uint32_t* ids, const float* dout, float* demb, int BT, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < BT * D) {
        int r = idx / D, d = idx % D;
        atomicAdd(demb + ids[r] * D + d, dout[idx]);
    }
}

__global__ void k_rmsnorm_fwd(const float* x, const float* w, float* y, float* rstd, int BT, int D, float eps) {
    int r = blockIdx.x;
    if (r >= BT) return;
    const float* xr = x + r * D;
    float* yr = y + r * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) ss += xr[d] * xr[d];
    __shared__ float sm[32];
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    float tot = (threadIdx.x < nw) ? sm[threadIdx.x] : 0.0f;
    if (wid == 0) {
        for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (lane == 0) sm[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float inv = sm[0];
    if (threadIdx.x == 0) rstd[r] = inv;
    for (int d = threadIdx.x; d < D; d += blockDim.x) yr[d] = xr[d] * inv * w[d];
}

__global__ void k_rmsnorm_bwd(const float* dy, const float* x, const float* w, const float* rstd, float* dx, float* dw, int BT, int D) {
    int r = blockIdx.x;
    if (r >= BT) return;
    const float* dyr = dy + r * D;
    const float* xr = x + r * D;
    float* dxr = dx + r * D;
    float inv = rstd[r];
    float dot = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float g = dyr[d];
        dot += g * w[d] * xr[d];
        atomicAdd(dw + d, g * xr[d] * inv);
    }
    __shared__ float sm[32];
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = dot;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    float tot = (threadIdx.x < nw) ? sm[threadIdx.x] : 0.0f;
    if (wid == 0) {
        for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (lane == 0) sm[0] = tot;
    }
    __syncthreads();
    float coeff = (sm[0] * inv * inv) / static_cast<float>(D);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dxr[d] = inv * (dyr[d] * w[d] - xr[d] * coeff);
    }
}

__global__ void k_rope_inplace(float* x, int B, int T, int H, int Dh, float sign) {
    int half = Dh / 2;
    int total = B * T * H * half;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int i = idx % half;
    int tmp = idx / half;
    int h = tmp % H;
    tmp /= H;
    int t = tmp % T;
    int b = tmp / T;
    float freq = powf(10000.0f, -2.0f * static_cast<float>(i) / static_cast<float>(Dh));
    float ang = static_cast<float>(t) * freq;
    float c = cosf(ang), s = sinf(ang) * sign;
    int base = ((b * T + t) * H + h) * Dh;
    float x0 = x[base + i];
    float x1 = x[base + i + half];
    x[base + i]        = x0 * c - x1 * s;
    x[base + i + half] = x0 * s + x1 * c;
}

// Causal multi-head attention for small T (T <= 16): one thread per (b, h, t)
__global__ void k_attn_fwd(
    const float* Q, const float* K, const float* V,
    float* P_save, float* O,
    int B, int T, int H, int Dh, float scale
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * H * T;
    if (idx >= total) return;
    int t = idx % T;
    int tmp = idx / T;
    int h = tmp % H;
    int b = tmp / H;
    const float* q = Q + ((b * T + t) * H + h) * Dh;
    float sc[16];
    float mx = -1e30f;
    for (int s = 0; s <= t; ++s) {
        const float* k = K + ((b * T + s) * H + h) * Dh;
        float dot = 0.0f;
        for (int d = 0; d < Dh; ++d) dot += q[d] * k[d];
        sc[s] = dot * scale;
        if (sc[s] > mx) mx = sc[s];
    }
    float sum_e = 0.0f;
    for (int s = 0; s <= t; ++s) { sc[s] = expf(sc[s] - mx); sum_e += sc[s]; }
    float inv = 1.0f / sum_e;
    float* p_row = P_save + ((b * H + h) * T + t) * T;
    for (int s = 0; s < T; ++s) p_row[s] = (s <= t) ? (sc[s] * inv) : 0.0f;
    float* o = O + ((b * T + t) * H + h) * Dh;
    for (int d = 0; d < Dh; ++d) {
        float acc = 0.0f;
        for (int s = 0; s <= t; ++s) {
            const float* v = V + ((b * T + s) * H + h) * Dh;
            acc += p_row[s] * v[d];
        }
        o[d] = acc;
    }
}

__global__ void k_attn_bwd_dq_dp(
    const float* dO, const float* Q, const float* K, const float* V, const float* P,
    float* dS_save, float* dQ,
    int B, int T, int H, int Dh, float scale
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * H * T;
    if (idx >= total) return;
    int t = idx % T;
    int tmp = idx / T;
    int h = tmp % H;
    int b = tmp / H;
    const float* do_r = dO + ((b * T + t) * H + h) * Dh;
    const float* p_r = P + ((b * H + h) * T + t) * T;
    float dp[16];
    float p_dot_dp = 0.0f;
    for (int s = 0; s <= t; ++s) {
        const float* v = V + ((b * T + s) * H + h) * Dh;
        float acc = 0.0f;
        for (int d = 0; d < Dh; ++d) acc += do_r[d] * v[d];
        dp[s] = acc;
        p_dot_dp += p_r[s] * acc;
    }
    float* ds_r = dS_save + ((b * H + h) * T + t) * T;
    for (int s = 0; s < T; ++s) ds_r[s] = (s <= t) ? (p_r[s] * (dp[s] - p_dot_dp) * scale) : 0.0f;
    float* dq_r = dQ + ((b * T + t) * H + h) * Dh;
    for (int d = 0; d < Dh; ++d) {
        float acc = 0.0f;
        for (int s = 0; s <= t; ++s) {
            const float* k = K + ((b * T + s) * H + h) * Dh;
            acc += ds_r[s] * k[d];
        }
        dq_r[d] = acc;
    }
}

__global__ void k_attn_bwd_dkv(
    const float* dO, const float* Q, const float* P, const float* dS,
    float* dK, float* dV,
    int B, int T, int H, int Dh
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * H * T;
    if (idx >= total) return;
    int s = idx % T;
    int tmp = idx / T;
    int h = tmp % H;
    int b = tmp / H;
    float* dk_r = dK + ((b * T + s) * H + h) * Dh;
    float* dv_r = dV + ((b * T + s) * H + h) * Dh;
    for (int d = 0; d < Dh; ++d) {
        float ak = 0.0f, av = 0.0f;
        for (int t = s; t < T; ++t) {
            float p_ts = P[((b * H + h) * T + t) * T + s];
            float ds_ts = dS[((b * H + h) * T + t) * T + s];
            ak += ds_ts * Q[((b * T + t) * H + h) * Dh + d];
            av += p_ts * dO[((b * T + t) * H + h) * Dh + d];
        }
        dk_r[d] = ak;
        dv_r[d] = av;
    }
}

__global__ void k_swiglu_fwd(const float* gate, const float* up, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float sg = 1.0f / (1.0f + expf(-g));
        out[i] = (g * sg) * up[i];
    }
}

__global__ void k_swiglu_bwd(const float* dout, const float* gate, const float* up, float* dgate, float* dup, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i], u = up[i], dy = dout[i];
        float sg = 1.0f / (1.0f + expf(-g));
        float silu = g * sg;
        float dsilu = sg * (1.0f + g * (1.0f - sg));
        dup[i] = dy * silu;
        dgate[i] = dy * u * dsilu;
    }
}

__global__ void k_add_inplace(float* y, const float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}

__global__ void k_ce_masked_fwd_bwd(
    const float* logits, const uint32_t* targets,
    float* dlogits, float* stats, // stats[0]=sum_loss, stats[1]=sum_correct, stats[2]=count
    int BT, int V, float inv_count
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= BT) return;
    uint32_t tgt = targets[r];
    float* dl = dlogits ? (dlogits + r * V) : nullptr;
    if (tgt >= static_cast<uint32_t>(V)) {
        if (dl) {
            for (int v = 0; v < V; ++v) dl[v] = 0.0f;
        }
        return;
    }
    const float* lg = logits + r * V;
    float mx = lg[0];
    int argmax = 0;
    for (int v = 1; v < V; ++v) {
        if (lg[v] > mx) { mx = lg[v]; argmax = v; }
    }
    float sum_e = 0.0f;
    for (int v = 0; v < V; ++v) sum_e += expf(lg[v] - mx);
    float lse = mx + logf(sum_e);
    float loss = lse - lg[tgt];
    atomicAdd(stats + 0, loss);
    atomicAdd(stats + 1, (argmax == static_cast<int>(tgt)) ? 1.0f : 0.0f);
    atomicAdd(stats + 2, 1.0f);
    if (dl) {
        float inv_s = 1.0f / sum_e;
        for (int v = 0; v < V; ++v) {
            float p = expf(lg[v] - mx) * inv_s;
            dl[v] = (p - ((v == static_cast<int>(tgt)) ? 1.0f : 0.0f)) * inv_count;
        }
    }
}

__global__ void k_sum_sq(const float* x, double* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double v = (i < n) ? static_cast<double>(x[i]) : 0.0;
    double sq = v * v;
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(out, sq);
}

__global__ void k_adamw(
    float* w, const float* g, float* m, float* v,
    int n, float lr, float b1, float b2, float inv_bc1, float inv_bc2,
    float wd, float eps, float gscale
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gr = g[i] * gscale;
    float mi = b1 * m[i] + (1.0f - b1) * gr;
    float vi = b2 * v[i] + (1.0f - b2) * gr * gr;
    m[i] = mi;
    v[i] = vi;
    float wi = w[i];
    if (wd > 0.0f) wi *= (1.0f - lr * wd);
    float mh = mi * inv_bc1;
    float vh = vi * inv_bc2;
    w[i] = wi - lr * mh / (sqrtf(vh) + eps);
}

// Row-major GEMM: C[M, N] = alpha * opA(A) @ opB(B) + beta * C
// Using column-major identity: C^T[N, M] = opB(B)^T @ opA(A)^T
static void gemm_rm(
    cublasHandle_t h,
    bool transA, bool transB,
    int M, int N, int K,
    const float* A, int ldA,
    const float* B, int ldB,
    float* C, int ldC,
    float alpha = 1.0f, float beta = 0.0f
) {
    cublasOperation_t opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t opA = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
    CK_BLAS(cublasSgemm(h, opB, opA, N, M, K, &alpha, B, ldB, A, ldA, &beta, C, ldC));
}

struct Param {
    float* w = nullptr;
    float* g = nullptr;
    float* m = nullptr;
    float* v = nullptr;
    size_t n = 0;
    bool decay = true;
    int group = 0; // 0=embed, 1=attn, 2=mlp, 3=norm
};

struct Layer {
    Param n1, wq, wk, wv, wo;
    Param n2, w1, w3, w2;
    // Activations
    float *x_in = nullptr, *xn1 = nullptr, *rstd1 = nullptr;
    float *Q = nullptr, *K = nullptr, *V = nullptr, *P = nullptr, *O = nullptr, *ao = nullptr;
    float *x_mid = nullptr, *xn2 = nullptr, *rstd2 = nullptr;
    float *h1 = nullptr, *h3 = nullptr, *h_act = nullptr, *mo = nullptr;
};

struct Transformer {
    int V, L, D, H, Dh, FF, B_max, T;
    cublasHandle_t blas = nullptr;
    Param emb, n_fin;
    std::vector<Layer> layers;
    std::vector<Param*> all_params;
    // Shared scratch
    uint32_t *d_in = nullptr, *d_tg = nullptr;
    float *x_fin = nullptr, *rstd_fin = nullptr, *logits = nullptr, *dlogits = nullptr;
    float *dx = nullptr, *dx_tmp = nullptr, *dQ = nullptr, *dK = nullptr, *dV = nullptr, *dS = nullptr;
    float *dh1 = nullptr, *dh3 = nullptr, *dh_act = nullptr;
    float *d_stats = nullptr;
    double *d_gn = nullptr;

    static float* dalloc(size_t n) {
        float* p = nullptr;
        CK_CUDA(cudaMalloc(&p, n * sizeof(float)));
        CK_CUDA(cudaMemset(p, 0, n * sizeof(float)));
        return p;
    }

    void add_param(Param& p, size_t n, bool decay, int group, const std::vector<float>& init) {
        p.n = n; p.decay = decay; p.group = group;
        p.w = dalloc(n); p.g = dalloc(n); p.m = dalloc(n); p.v = dalloc(n);
        CK_CUDA(cudaMemcpy(p.w, init.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        all_params.push_back(&p);
    }

    void init(int V_, int L_, int D_, int H_, int FF_, int B_max_, int T_, uint64_t seed) {
        V = V_; L = L_; D = D_; H = H_; Dh = D_ / H_; FF = FF_; B_max = B_max_; T = T_;
        CK_BLAS(cublasCreate(&blas));
        SplitMix64 rng(seed);
        auto norm_init = [&](size_t n, double sd) {
            std::vector<float> v(n);
            for (float& x : v) x = static_cast<float>(rng.next_normal() * sd);
            return v;
        };
        auto xav_init = [&](size_t fi, size_t fo, double scale = 1.0) {
            return norm_init(fi * fo, scale * std::sqrt(2.0 / static_cast<double>(fi + fo)));
        };

        add_param(emb, V * D, true, 0, norm_init(V * D, 0.5 / std::sqrt(static_cast<double>(D))));
        add_param(n_fin, D, false, 3, std::vector<float>(D, 1.0f));

        const size_t BT = static_cast<size_t>(B_max) * T;
        layers.resize(L);
        for (int l = 0; l < L; ++l) {
            auto& ly = layers[l];
            double resid_sc = 1.0 / std::sqrt(2.0 * static_cast<double>(L));
            add_param(ly.n1, D, false, 3, std::vector<float>(D, 1.0f));
            add_param(ly.wq, D * D, true, 1, xav_init(D, D));
            add_param(ly.wk, D * D, true, 1, xav_init(D, D));
            add_param(ly.wv, D * D, true, 1, xav_init(D, D));
            add_param(ly.wo, D * D, true, 1, xav_init(D, D, resid_sc));
            add_param(ly.n2, D, false, 3, std::vector<float>(D, 1.0f));
            add_param(ly.w1, FF * D, true, 2, xav_init(D, FF));
            add_param(ly.w3, FF * D, true, 2, xav_init(D, FF));
            add_param(ly.w2, D * FF, true, 2, xav_init(FF, D, resid_sc));

            ly.x_in = dalloc(BT * D); ly.xn1 = dalloc(BT * D); ly.rstd1 = dalloc(BT);
            ly.Q = dalloc(BT * D); ly.K = dalloc(BT * D); ly.V = dalloc(BT * D);
            ly.P = dalloc(static_cast<size_t>(B_max) * H * T * T);
            ly.O = dalloc(BT * D); ly.ao = dalloc(BT * D);
            ly.x_mid = dalloc(BT * D); ly.xn2 = dalloc(BT * D); ly.rstd2 = dalloc(BT);
            ly.h1 = dalloc(BT * FF); ly.h3 = dalloc(BT * FF); ly.h_act = dalloc(BT * FF); ly.mo = dalloc(BT * D);
        }

        CK_CUDA(cudaMalloc(&d_in, BT * sizeof(uint32_t)));
        CK_CUDA(cudaMalloc(&d_tg, BT * sizeof(uint32_t)));
        x_fin = dalloc(BT * D); rstd_fin = dalloc(BT);
        logits = dalloc(BT * V); dlogits = dalloc(BT * V);
        dx = dalloc(BT * D); dx_tmp = dalloc(BT * D);
        dQ = dalloc(BT * D); dK = dalloc(BT * D); dV = dalloc(BT * D);
        dS = dalloc(static_cast<size_t>(B_max) * H * T * T);
        dh1 = dalloc(BT * FF); dh3 = dalloc(BT * FF); dh_act = dalloc(BT * FF);
        d_stats = dalloc(4);
        CK_CUDA(cudaMalloc(&d_gn, sizeof(double)));
    }

    size_t total_params() const {
        size_t s = 0;
        for (auto* p : all_params) s += p->n;
        return s;
    }

    void zero_grad() {
        for (auto* p : all_params) CK_CUDA(cudaMemset(p->g, 0, p->n * sizeof(float)));
    }

    void forward(const uint32_t* h_in, const uint32_t* h_tg, int B, bool do_bwd, float& out_loss, float& out_acc, int& out_cnt) {
        const int BT = B * T;
        CK_CUDA(cudaMemcpy(d_in, h_in, BT * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_tg, h_tg, BT * sizeof(uint32_t), cudaMemcpyHostToDevice));

        int active_cnt = 0;
        for (int i = 0; i < BT; ++i) if (h_tg[i] < static_cast<uint32_t>(V)) ++active_cnt;
        out_cnt = active_cnt;

        float* cur = layers[0].x_in;
        k_embed_fwd<<<(BT * D + 255) / 256, 256>>>(d_in, emb.w, cur, BT, D);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(Dh));

        for (int l = 0; l < L; ++l) {
            auto& ly = layers[l];
            if (l > 0) CK_CUDA(cudaMemcpy(ly.x_in, cur, BT * D * sizeof(float), cudaMemcpyDeviceToDevice));
            k_rmsnorm_fwd<<<BT, 128>>>(ly.x_in, ly.n1.w, ly.xn1, ly.rstd1, BT, D, 1e-5f);
            // Q,K,V = xn1 @ W^T  (W is [D, D])
            gemm_rm(blas, false, true, BT, D, D, ly.xn1, D, ly.wq.w, D, ly.Q, D);
            gemm_rm(blas, false, true, BT, D, D, ly.xn1, D, ly.wk.w, D, ly.K, D);
            gemm_rm(blas, false, true, BT, D, D, ly.xn1, D, ly.wv.w, D, ly.V, D);
            int rope_n = B * T * H * (Dh / 2);
            k_rope_inplace<<<(rope_n + 255) / 256, 256>>>(ly.Q, B, T, H, Dh, 1.0f);
            k_rope_inplace<<<(rope_n + 255) / 256, 256>>>(ly.K, B, T, H, Dh, 1.0f);
            k_attn_fwd<<<(B * H * T + 255) / 256, 256>>>(ly.Q, ly.K, ly.V, ly.P, ly.O, B, T, H, Dh, attn_scale);
            gemm_rm(blas, false, true, BT, D, D, ly.O, D, ly.wo.w, D, ly.ao, D);
            CK_CUDA(cudaMemcpy(ly.x_mid, ly.x_in, BT * D * sizeof(float), cudaMemcpyDeviceToDevice));
            k_add_inplace<<<(BT * D + 255) / 256, 256>>>(ly.x_mid, ly.ao, BT * D);

            k_rmsnorm_fwd<<<BT, 128>>>(ly.x_mid, ly.n2.w, ly.xn2, ly.rstd2, BT, D, 1e-5f);
            gemm_rm(blas, false, true, BT, FF, D, ly.xn2, D, ly.w1.w, D, ly.h1, FF);
            gemm_rm(blas, false, true, BT, FF, D, ly.xn2, D, ly.w3.w, D, ly.h3, FF);
            k_swiglu_fwd<<<(BT * FF + 255) / 256, 256>>>(ly.h1, ly.h3, ly.h_act, BT * FF);
            gemm_rm(blas, false, true, BT, D, FF, ly.h_act, FF, ly.w2.w, FF, ly.mo, D);
            if (l + 1 < L) {
                cur = layers[l + 1].x_in;
            } else {
                cur = dx_tmp; // final hidden state before final norm
            }
            CK_CUDA(cudaMemcpy(cur, ly.x_mid, BT * D * sizeof(float), cudaMemcpyDeviceToDevice));
            k_add_inplace<<<(BT * D + 255) / 256, 256>>>(cur, ly.mo, BT * D);
        }

        // cur holds final residual stream [BT, D]
        k_rmsnorm_fwd<<<BT, 128>>>(cur, n_fin.w, x_fin, rstd_fin, BT, D, 1e-5f);
        // Tied unembed: logits[BT, V] = x_fin[BT, D] @ emb[V, D]^T
        gemm_rm(blas, false, true, BT, V, D, x_fin, D, emb.w, D, logits, V);

        CK_CUDA(cudaMemset(d_stats, 0, 4 * sizeof(float)));
        float inv_c = (active_cnt > 0) ? (1.0f / static_cast<float>(active_cnt)) : 0.0f;
        k_ce_masked_fwd_bwd<<<(BT + 255) / 256, 256>>>(logits, d_tg, do_bwd ? dlogits : nullptr, d_stats, BT, V, inv_c);
        float h_stats[4] = {};
        CK_CUDA(cudaMemcpy(h_stats, d_stats, 4 * sizeof(float), cudaMemcpyDeviceToHost));
        out_loss = (h_stats[2] > 0.0f) ? (h_stats[0] / h_stats[2]) : 0.0f;
        out_acc  = (h_stats[2] > 0.0f) ? (h_stats[1] / h_stats[2]) : 0.0f;
        if (!do_bwd) return;

        // Backward through unembed & final RMSNorm
        // d_x_fin[BT, D] = dlogits[BT, V] @ emb[V, D]
        // d_emb[V, D] += dlogits^T[V, BT] @ x_fin[BT, D]
        gemm_rm(blas, false, false, BT, D, V, dlogits, V, emb.w, D, dx, D);
        gemm_rm(blas, true, false, V, D, BT, dlogits, V, x_fin, D, emb.g, D, 1.0f, 1.0f);
        // dx_tmp currently holds final residual stream x_pre_fin!
        // Compute d_residual into dQ (temp [BT, D]) then copy to dx
        k_rmsnorm_bwd<<<BT, 128>>>(dx, dx_tmp, n_fin.w, rstd_fin, dQ, n_fin.g, BT, D);
        CK_CUDA(cudaMemcpy(dx, dQ, BT * D * sizeof(float), cudaMemcpyDeviceToDevice));

        for (int l = L - 1; l >= 0; --l) {
            auto& ly = layers[l];
            // MLP bwd: dx is grad wrt (x_mid + mo)
            // d_h_act = dx @ w2  (w2 is [D, FF])
            gemm_rm(blas, false, false, BT, FF, D, dx, D, ly.w2.w, FF, dh_act, FF);
            // d_w2 += dx^T @ h_act
            gemm_rm(blas, true, false, D, FF, BT, dx, D, ly.h_act, FF, ly.w2.g, FF, 1.0f, 1.0f);
            k_swiglu_bwd<<<(BT * FF + 255) / 256, 256>>>(dh_act, ly.h1, ly.h3, dh1, dh3, BT * FF);
            // d_xn2 = dh1 @ w1 + dh3 @ w3
            gemm_rm(blas, false, false, BT, D, FF, dh1, FF, ly.w1.w, D, dx_tmp, D, 1.0f, 0.0f);
            gemm_rm(blas, false, false, BT, D, FF, dh3, FF, ly.w3.w, D, dx_tmp, D, 1.0f, 1.0f);
            gemm_rm(blas, true, false, FF, D, BT, dh1, FF, ly.xn2, D, ly.w1.g, D, 1.0f, 1.0f);
            gemm_rm(blas, true, false, FF, D, BT, dh3, FF, ly.xn2, D, ly.w3.g, D, 1.0f, 1.0f);
            k_rmsnorm_bwd<<<BT, 128>>>(dx_tmp, ly.x_mid, ly.n2.w, ly.rstd2, dQ, ly.n2.g, BT, D);
            // dx = dx (residual) + dQ (from MLP)
            k_add_inplace<<<(BT * D + 255) / 256, 256>>>(dx, dQ, BT * D);

            // Attn bwd: dx is grad wrt (x_in + ao)
            // dO = dx @ wo (wo is [D, D]), put in dx_tmp
            gemm_rm(blas, false, false, BT, D, D, dx, D, ly.wo.w, D, dx_tmp, D);
            gemm_rm(blas, true, false, D, D, BT, dx, D, ly.O, D, ly.wo.g, D, 1.0f, 1.0f);
            k_attn_bwd_dq_dp<<<(B * H * T + 255) / 256, 256>>>(dx_tmp, ly.Q, ly.K, ly.V, ly.P, dS, dQ, B, T, H, Dh, attn_scale);
            k_attn_bwd_dkv<<<(B * H * T + 255) / 256, 256>>>(dx_tmp, ly.Q, ly.P, dS, dK, dV, B, T, H, Dh);
            int rope_n = B * T * H * (Dh / 2);
            k_rope_inplace<<<(rope_n + 255) / 256, 256>>>(dQ, B, T, H, Dh, -1.0f);
            k_rope_inplace<<<(rope_n + 255) / 256, 256>>>(dK, B, T, H, Dh, -1.0f);
            gemm_rm(blas, false, false, BT, D, D, dQ, D, ly.wq.w, D, dx_tmp, D, 1.0f, 0.0f);
            gemm_rm(blas, false, false, BT, D, D, dK, D, ly.wk.w, D, dx_tmp, D, 1.0f, 1.0f);
            gemm_rm(blas, false, false, BT, D, D, dV, D, ly.wv.w, D, dx_tmp, D, 1.0f, 1.0f);
            gemm_rm(blas, true, false, D, D, BT, dQ, D, ly.xn1, D, ly.wq.g, D, 1.0f, 1.0f);
            gemm_rm(blas, true, false, D, D, BT, dK, D, ly.xn1, D, ly.wk.g, D, 1.0f, 1.0f);
            gemm_rm(blas, true, false, D, D, BT, dV, D, ly.xn1, D, ly.wv.g, D, 1.0f, 1.0f);
            k_rmsnorm_bwd<<<BT, 128>>>(dx_tmp, ly.x_in, ly.n1.w, ly.rstd1, dQ, ly.n1.g, BT, D);
            k_add_inplace<<<(BT * D + 255) / 256, 256>>>(dx, dQ, BT * D);
        }
        k_embed_bwd<<<(BT * D + 255) / 256, 256>>>(d_in, dx, emb.g, BT, D);
    }

    float adamw_step(float lr, float b1, float b2, float inv_bc1, float inv_bc2, float wd, float grad_clip) {
        CK_CUDA(cudaMemset(d_gn, 0, sizeof(double)));
        for (auto* p : all_params) {
            k_sum_sq<<<(p->n + 255) / 256, 256>>>(p->g, d_gn, static_cast<int>(p->n));
        }
        double h_gn2 = 0.0;
        CK_CUDA(cudaMemcpy(&h_gn2, d_gn, sizeof(double), cudaMemcpyDeviceToHost));
        float gn = static_cast<float>(std::sqrt(h_gn2));
        float gscale = (grad_clip > 0.0f && gn > grad_clip) ? (grad_clip / gn) : 1.0f;
        for (auto* p : all_params) {
            k_adamw<<<(p->n + 255) / 256, 256>>>(
                p->w, p->g, p->m, p->v, static_cast<int>(p->n),
                lr, b1, b2, inv_bc1, inv_bc2, p->decay ? wd : 0.0f, 1e-8f, gscale
            );
        }
        return gn;
    }

    void weight_norms(double& n_emb, double& n_attn, double& n_mlp, double& n_tot) {
        double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        std::vector<float> buf;
        for (auto* p : all_params) {
            buf.resize(p->n);
            CK_CUDA(cudaMemcpy(buf.data(), p->w, p->n * sizeof(float), cudaMemcpyDeviceToHost));
            double sq = 0;
            for (float x : buf) sq += static_cast<double>(x) * static_cast<double>(x);
            if (p->group == 0) s0 += sq;
            else if (p->group == 1) s1 += sq;
            else if (p->group == 2) s2 += sq;
            else s3 += sq;
        }
        n_emb = std::sqrt(s0);
        n_attn = std::sqrt(s1);
        n_mlp = std::sqrt(s2);
        n_tot = std::sqrt(s0 + s1 + s2 + s3);
    }
};

static int run_grad_check() {
    Transformer tf;
    tf.init(16, 2, 32, 4, 48, 4, 8, 123ULL);
    std::vector<uint32_t> inp(4 * 8, 15u), tg(4 * 8, 0xFFFFFFFFu);
    SplitMix64 r(77ULL);
    for (int b = 0; b < 4; ++b) {
        inp[b * 8 + 0] = r.next_u64() % 13;
        inp[b * 8 + 1] = 13;
        inp[b * 8 + 2] = r.next_u64() % 13;
        inp[b * 8 + 3] = 14;
        uint32_t c = (inp[b * 8 + 0] + inp[b * 8 + 2]) % 13;
        inp[b * 8 + 4] = c;
        tg[b * 8 + 3] = c;
    }
    tf.zero_grad();
    float l0 = 0, a0 = 0; int cnt = 0;
    tf.forward(inp.data(), tg.data(), 4, true, l0, a0, cnt);
    const float eps = 5e-3f;
    double max_rel = 0.0;
    int checked = 0;
    for (size_t pi = 0; pi < tf.all_params.size(); ++pi) {
        Param* p = tf.all_params[pi];
        std::vector<float> hw(p->n), hg(p->n);
        CK_CUDA(cudaMemcpy(hw.data(), p->w, p->n * sizeof(float), cudaMemcpyDeviceToHost));
        CK_CUDA(cudaMemcpy(hg.data(), p->g, p->n * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t k = 0; k < std::min<size_t>(3, p->n); ++k) {
            size_t idx = (k * 17 + 3) % p->n;
            float orig = hw[idx];
            hw[idx] = orig + eps;
            CK_CUDA(cudaMemcpy(p->w, hw.data(), p->n * sizeof(float), cudaMemcpyHostToDevice));
            float lp = 0, ap = 0; tf.forward(inp.data(), tg.data(), 4, false, lp, ap, cnt);
            hw[idx] = orig - eps;
            CK_CUDA(cudaMemcpy(p->w, hw.data(), p->n * sizeof(float), cudaMemcpyHostToDevice));
            float lm = 0, am = 0; tf.forward(inp.data(), tg.data(), 4, false, lm, am, cnt);
            hw[idx] = orig;
            CK_CUDA(cudaMemcpy(p->w, hw.data(), p->n * sizeof(float), cudaMemcpyHostToDevice));
            double fd = (static_cast<double>(lp) - static_cast<double>(lm)) / (2.0 * eps);
            double an = static_cast<double>(hg[idx]);
            double rel = std::fabs(fd - an) / std::max(1e-3, std::max(std::fabs(fd), std::fabs(an)));
            if (rel > 5e-3) {
                std::printf("  MISMATCH param[%zu] (grp=%d n=%zu) idx=%zu fd=%.6e an=%.6e rel=%.6e\n", pi, p->group, p->n, idx, fd, an, rel);
            }
            if (rel > max_rel) max_rel = rel;
            ++checked;
        }
    }
    std::printf("GRAD_CHECK: checked=%d max_rel_err=%.6e => %s\n", checked, max_rel, (max_rel < 5e-3) ? "PASS" : "FAIL");
    return (max_rel < 5e-3) ? 0 : 1;
}

int main(int argc, char** argv) {
    std::string task = "mod_add";
    std::string log_jsonl = "";
    int p = 97;
    double train_frac = 0.40;
    int steps = 10000;
    int eval_every = 100;
    int warmup = 10;
    double lr = 1e-3;
    double wd = 1.0;
    int n_layers = 2;
    int d_model = 256;
    int n_heads = 4;
    int ff_dim = 725;
    int batch = 512;
    uint64_t seed = 42;
    bool grad_check = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_s = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--grad-check") grad_check = true;
        else if (a == "--task") task = next_s();
        else if (a == "--log-jsonl") log_jsonl = next_s();
        else if (a == "--p") p = std::atoi(next_s().c_str());
        else if (a == "--train-frac") train_frac = std::atof(next_s().c_str());
        else if (a == "--steps") steps = std::atoi(next_s().c_str());
        else if (a == "--eval-every") eval_every = std::atoi(next_s().c_str());
        else if (a == "--warmup") warmup = std::atoi(next_s().c_str());
        else if (a == "--lr") lr = std::atof(next_s().c_str());
        else if (a == "--wd") wd = std::atof(next_s().c_str());
        else if (a == "--layers") n_layers = std::atoi(next_s().c_str());
        else if (a == "--d-model") d_model = std::atoi(next_s().c_str());
        else if (a == "--heads") n_heads = std::atoi(next_s().c_str());
        else if (a == "--ff") ff_dim = std::atoi(next_s().c_str());
        else if (a == "--batch") batch = std::atoi(next_s().c_str());
        else if (a == "--seed") seed = static_cast<uint64_t>(std::atoll(next_s().c_str()));
    }

    if (grad_check) return run_grad_check();

    const int T = 8;
    const uint32_t TOK_OP = static_cast<uint32_t>(p);
    const uint32_t TOK_EQ = static_cast<uint32_t>(p + 1);
    const uint32_t TOK_EOS = static_cast<uint32_t>(p + 2);
    const int n_all = p * p;
    std::vector<int> perm(n_all);
    for (int i = 0; i < n_all; ++i) perm[i] = i;
    SplitMix64 split_rng(1337ULL); // IDENTICAL split to bench_grok_quartz.cu!
    for (int i = n_all - 1; i > 0; --i) {
        int j = static_cast<int>(split_rng.next_u64() % static_cast<uint64_t>(i + 1));
        std::swap(perm[i], perm[j]);
    }
    const int n_train = static_cast<int>(std::round(train_frac * n_all));
    const int n_val = n_all - n_train;

    auto make_split = [&](int start, int count, std::vector<uint32_t>& inp, std::vector<uint32_t>& tgt) {
        inp.assign(static_cast<size_t>(count) * T, TOK_EOS);
        tgt.assign(static_cast<size_t>(count) * T, 0xFFFFFFFFu);
        for (int idx = 0; idx < count; ++idx) {
            int code = perm[start + idx];
            int a = code / p, b = code % p, c = 0;
            if (task == "mod_add") c = (a + b) % p;
            else if (task == "mod_quad") c = (a * a + b * b + a * b) % p;
            else if (task == "mod_sub") c = (a - b + p) % p;
            uint32_t* ri = inp.data() + static_cast<size_t>(idx) * T;
            uint32_t* rt = tgt.data() + static_cast<size_t>(idx) * T;
            ri[0] = a; ri[1] = TOK_OP; ri[2] = b; ri[3] = TOK_EQ; ri[4] = c;
            rt[3] = c;
        }
    };
    std::vector<uint32_t> tr_in, tr_tg, va_in, va_tg;
    make_split(0, n_train, tr_in, tr_tg);
    make_split(n_train, n_val, va_in, va_tg);

    const int B_max = std::max(n_train, n_val);
    Transformer tf;
    tf.init(128, n_layers, d_model, n_heads, ff_dim, B_max, T, seed);
    const size_t total_params = tf.total_params();

    const int B_step = (batch <= 0 || batch >= n_train) ? n_train : batch;
    const bool full_batch = (B_step >= n_train);
    std::vector<uint32_t> b_in(static_cast<size_t>(B_step) * T, TOK_EOS);
    std::vector<uint32_t> b_tg(static_cast<size_t>(B_step) * T, 0xFFFFFFFFu);
    SplitMix64 batch_rng(seed + 999ULL); // IDENTICAL batch RNG to bench_grok_quartz.cu!

    std::printf(
        "=== Standard %dL Transformer Grokking (%s, p=%d, %d train / %d val) ===\n"
        "Model: L=%d D=%d H=%d FF=%d (FP32 Pre-Norm RoPE SwiGLU Tied) | params=%zu (%.3fM)\n"
        "Opt: B_step=%d lr=%.2e wd=%.3f steps=%d\n",
        n_layers, task.c_str(), p, n_train, n_val,
        n_layers, d_model, n_heads, ff_dim, total_params, static_cast<double>(total_params) / 1e6,
        B_step, lr, wd, steps
    );
    std::fflush(stdout);

    FILE* jf = log_jsonl.empty() ? nullptr : std::fopen(log_jsonl.c_str(), "w");
    const double beta1 = 0.9, beta2 = 0.98;
    double b1_pow = 1.0, b2_pow = 1.0;
    auto t0 = std::chrono::steady_clock::now();

    int step_train_99 = -1, step_val_50 = -1, step_val_95 = -1, step_val_99 = -1;
    double best_val_acc = 0.0;
    int best_val_step = 0;

    auto log_eval = [&](int st) {
        float tr_l = 0, tr_a = 0, va_l = 0, va_a = 0; int c1 = 0, c2 = 0;
        tf.forward(tr_in.data(), tr_tg.data(), n_train, false, tr_l, tr_a, c1);
        tf.forward(va_in.data(), va_tg.data(), n_val, false, va_l, va_a, c2);
        double ne = 0, na = 0, nm = 0, nt = 0;
        tf.weight_norms(ne, na, nm, nt);
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (step_train_99 < 0 && tr_a >= 0.99f) step_train_99 = st;
        if (step_val_50 < 0 && va_a >= 0.50f) step_val_50 = st;
        if (step_val_95 < 0 && va_a >= 0.95f) step_val_95 = st;
        if (step_val_99 < 0 && va_a >= 0.99f) step_val_99 = st;
        if (va_a > best_val_acc) { best_val_acc = va_a; best_val_step = st; }
        std::printf(
            "step %5d/%d | tr_loss=%.4f tr_acc=%.4f | va_loss=%.4f va_acc=%.4f | ||W||=%.2f (emb=%.2f attn=%.2f mlp=%.2f) | %.1fs\n",
            st, steps, tr_l, tr_a, va_l, va_a, nt, ne, na, nm, elapsed
        );
        std::fflush(stdout);
        if (jf) {
            std::fprintf(
                jf,
                "{\"model\":\"transformer_%dL\",\"task\":\"%s\",\"params\":%zu,\"step\":%d,"
                "\"train_loss\":%.6f,\"train_acc\":%.6f,\"val_loss\":%.6f,\"val_acc\":%.6f,"
                "\"norm_embed\":%.4f,\"norm_attn\":%.4f,\"norm_mlp\":%.4f,\"norm_total\":%.4f,"
                "\"elapsed_s\":%.2f}\n",
                n_layers, task.c_str(), total_params, st,
                tr_l, tr_a, va_l, va_a, ne, na, nm, nt, elapsed
            );
            std::fflush(jf);
        }
    };

    log_eval(0);

    for (int st = 1; st <= steps; ++st) {
        const uint32_t* step_in = tr_in.data();
        const uint32_t* step_tg = tr_tg.data();
        if (!full_batch) {
            for (int b = 0; b < B_step; ++b) {
                int idx = static_cast<int>(batch_rng.next_u64() % static_cast<uint64_t>(n_train));
                std::memcpy(b_in.data() + static_cast<size_t>(b) * T, tr_in.data() + static_cast<size_t>(idx) * T, T * sizeof(uint32_t));
                std::memcpy(b_tg.data() + static_cast<size_t>(b) * T, tr_tg.data() + static_cast<size_t>(idx) * T, T * sizeof(uint32_t));
            }
            step_in = b_in.data();
            step_tg = b_tg.data();
        }
        tf.zero_grad();
        float tr_l = 0, tr_a = 0; int cnt = 0;
        tf.forward(step_in, step_tg, B_step, true, tr_l, tr_a, cnt);
        b1_pow *= beta1; b2_pow *= beta2;
        double cur_lr = (st <= warmup) ? (lr * static_cast<double>(st) / static_cast<double>(warmup)) : lr;
        tf.adamw_step(
            static_cast<float>(cur_lr), static_cast<float>(beta1), static_cast<float>(beta2),
            static_cast<float>(1.0 / (1.0 - b1_pow)), static_cast<float>(1.0 / (1.0 - b2_pow)),
            static_cast<float>(wd), 1.0f
        );
        if (st % eval_every == 0 || st == steps) {
            log_eval(st);
            if (step_val_99 >= 0 && st >= step_val_99 + 500) break;
        }
    }

    std::printf(
        "SUMMARY [transformer_%dL | %s | params=%zu]: train>=99%% @ step %d | val>=50%% @ step %d | val>=95%% @ step %d | val>=99%% @ step %d | best_val_acc=%.4f @ step %d\n",
        n_layers, task.c_str(), total_params,
        step_train_99, step_val_50, step_val_95, step_val_99, best_val_acc, best_val_step
    );
    if (jf) std::fclose(jf);
    return 0;
}
