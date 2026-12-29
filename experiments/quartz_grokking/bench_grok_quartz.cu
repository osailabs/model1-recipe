// EXP-0125: Native CUDA Grokking Suite for Project Quartz v0.7
// Links directly against zeller/kernels/cuda/quartz/osai_quartz_v7.cu (exact real engine!)
// Uses OSAI_QUARTZ_V7_IGNORE_TARGET (0xFFFFFFFFu) for answer-only supervision on modular arithmetic.

#include "osai_quartz_v7.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>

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
    double next_f64() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    double next_normal() {
        double u1 = next_f64();
        if (u1 < 1e-12) u1 = 1e-12;
        double u2 = next_f64();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.2831853071795864769 * u2);
    }
};

static double logit64(double p) { return std::log(p / (1.0 - p)); }

static void normal_fill(std::vector<float>& buf, SplitMix64& rng, double sd) {
    for (float& v : buf) v = static_cast<float>(rng.next_normal() * sd);
}

static void xavier_fill(float* ptr, size_t n, SplitMix64& rng, size_t fan_in, size_t fan_out) {
    double sd = std::sqrt(2.0 / static_cast<double>(fan_in + fan_out));
    for (size_t i = 0; i < n; ++i) ptr[i] = static_cast<float>(rng.next_normal() * sd);
}

static void xavier_fill(std::vector<float>& buf, SplitMix64& rng, size_t fan_in, size_t fan_out) {
    xavier_fill(buf.data(), buf.size(), rng, fan_in, fan_out);
}

static void check_rc(int rc, const char* what) {
    if (rc != 0) {
        std::fprintf(stderr, "FATAL: %s returned rc=%d\n", what, rc);
        std::exit(1);
    }
}

static void init_quartz_v7_weights(OsaiQuartzV7Ctx* ctx, const OsaiQuartzV7Config& cfg, uint64_t seed) {
    SplitMix64 rng(seed);
    const size_t dm = cfg.d_mem, ns = cfg.n_scales, dk = cfg.d_k, dv = cfg.d_v;
    const size_t dlt = cfg.d_lt, dz = cfg.d_z, dexp = cfg.d_exp, dsh = cfg.d_shared;
    const size_t ne = cfg.n_experts, dp = cfg.d_phase, hep = cfg.h_ep, hlt = cfg.h_lt;
    const size_t g = cfg.ltm_grid, v = cfg.vocab_size;
    const size_t d_pk_h = dk / (2 * hlt);
    const size_t d_v_lt = dlt / hlt;
    const size_t d_bind_in = 3 * dm;
    const size_t d_q_in = dz + dp;
    const size_t d_inp = dz + dp;
    const size_t d_exp_gu = 2 * dexp;
    const size_t d_sh_gu = 2 * dsh;

    auto up = [&](int pid, const std::vector<float>& b) {
        check_rc(osai_quartz_v7_set_param_f32(ctx, pid, b.data(), b.size()), "set_param");
    };

    {
        std::vector<float> b(v * dm);
        normal_fill(b, rng, 0.5 / std::sqrt(static_cast<double>(dm)));
        up(OQV7_PARAM_EMBED, b);
    }
    {
        std::vector<float> b(4 * dm, 0.0f);
        for (size_t d = 0; d < dm; ++d) b[d] = 1.0f;
        up(OQV7_PARAM_CONV_W, b);
    }
    {
        std::vector<float> b(ns);
        if (ns == 4) {
            const double defs[4] = {0.35, 0.70, 0.90, 0.97};
            for (size_t s = 0; s < 4; ++s) b[s] = static_cast<float>(logit64(defs[s]));
        } else {
            b[0] = static_cast<float>(logit64(0.70));
        }
        up(OQV7_PARAM_LOGIT_LAMBDA, b);
    }
    {
        std::vector<float> b(ns * dm, static_cast<float>(1.0 / static_cast<double>(ns)));
        up(OQV7_PARAM_SCALE_MIX, b);
    }
    {
        std::vector<float> b(dm * d_bind_in);
        xavier_fill(b, rng, d_bind_in, dm);
        up(OQV7_PARAM_W_BIND, b);
        up(OQV7_PARAM_B_BIND, std::vector<float>(dm, 0.0f));
    }
    {
        std::vector<float> b(dk * dm);
        xavier_fill(b, rng, dm, dk);
        up(OQV7_PARAM_W_K0, b);
        std::vector<float> bv(dv * dm);
        xavier_fill(bv, rng, dm, dv);
        up(OQV7_PARAM_W_V0, bv);
        std::vector<float> bs(dz * dm);
        xavier_fill(bs, rng, dm, dz);
        for (float& x : bs) x *= 0.5f;
        up(OQV7_PARAM_W_SEED, bs);
    }
    if (cfg.k_bind > 0) {
        std::vector<float> bk(dk * dz), bv(dv * dz);
        xavier_fill(bk, rng, dz, dk); for (float& x : bk) x *= 0.5f;
        xavier_fill(bv, rng, dz, dv); for (float& x : bv) x *= 0.5f;
        up(OQV7_PARAM_W_K1, bk);
        up(OQV7_PARAM_W_V1, bv);
    }
    if (cfg.k_bind2 > 0) {
        std::vector<float> bk(dk * dz), bv(dv * dz);
        xavier_fill(bk, rng, dz, dk); for (float& x : bk) x *= 0.5f;
        xavier_fill(bv, rng, dz, dv); for (float& x : bv) x *= 0.5f;
        up(OQV7_PARAM_W_K2, bk);
        up(OQV7_PARAM_W_V2, bv);
    }
    {
        std::vector<float> b(hep);
        const double lo = std::log(0.01), hi = std::log(0.25);
        for (size_t h = 0; h < hep; ++h) {
            double frac = (hep == 1) ? 0.5 : static_cast<double>(h) / static_cast<double>(hep - 1);
            b[h] = static_cast<float>(lo + frac * (hi - lo));
        }
        up(OQV7_PARAM_LOG_DECAY, b);
        up(OQV7_PARAM_B_NULL, std::vector<float>(hep, 0.0f));
    }
    {
        const double k_std = 1.0 / std::sqrt(static_cast<double>(d_pk_h));
        std::vector<float> b1(hlt * g * d_pk_h), b2(hlt * g * d_pk_h);
        normal_fill(b1, rng, k_std);
        normal_fill(b2, rng, k_std);
        up(OQV7_PARAM_LTM_K1, b1);
        up(OQV7_PARAM_LTM_K2, b2);
        std::vector<float> bv(hlt * g * g * d_v_lt);
        normal_fill(bv, rng, 0.25 / std::sqrt(static_cast<double>(d_v_lt)));
        up(OQV7_PARAM_LTM_VMEM, bv);
    }
    {
        std::vector<float> bq(dk * d_q_in);
        xavier_fill(bq, rng, d_q_in, dk); up(OQV7_PARAM_W_QEP, bq);
        xavier_fill(bq, rng, d_q_in, dk); up(OQV7_PARAM_W_QLT, bq);
    }
    {
        std::vector<float> be(d_q_in);
        normal_fill(be, rng, 0.25 / std::sqrt(static_cast<double>(d_q_in)));
        up(OQV7_PARAM_W_E, be);
        up(OQV7_PARAM_B_E, std::vector<float>{-0.5f});
    }
    {
        std::vector<float> wep(dz * dv), wlt(dz * dlt), wgm(dz * d_q_in);
        xavier_fill(wep, rng, dv, dz); for (float& x : wep) x *= 0.5f;
        xavier_fill(wlt, rng, dlt, dz); for (float& x : wlt) x *= 0.5f;
        xavier_fill(wgm, rng, d_q_in, dz);
        up(OQV7_PARAM_W_EP_OUT, wep);
        up(OQV7_PARAM_W_LT_OUT, wlt);
        up(OQV7_PARAM_W_GMEM, wgm);
        up(OQV7_PARAM_B_GMEM, std::vector<float>(dz, 0.0f));
    }
    {
        std::vector<float> wr(ne * d_inp);
        xavier_fill(wr, rng, d_inp, ne);
        up(OQV7_PARAM_W_ROUTER, wr);
        up(OQV7_PARAM_B_ROUTER, std::vector<float>(ne, 0.0f));
        std::vector<float> eb(ne, 0.0f);
        check_rc(osai_quartz_v7_set_expert_bias(ctx, eb.data(), eb.size()), "set_expert_bias");
    }
    if (dsh > 0) {
        std::vector<float> wsh1(d_sh_gu * d_inp), wsh2(dz * dsh);
        xavier_fill(wsh1, rng, d_inp, d_sh_gu);
        xavier_fill(wsh2, rng, dsh, dz);
        up(OQV7_PARAM_W_SH1, wsh1);
        up(OQV7_PARAM_B_SH1, std::vector<float>(d_sh_gu, 0.0f));
        up(OQV7_PARAM_W_SH2, wsh2);
        up(OQV7_PARAM_B_SH2, std::vector<float>(dz, 0.0f));
    }
    {
        std::vector<float> wc1(ne * d_exp_gu * d_inp), wc2(ne * dz * dexp);
        for (size_t e = 0; e < ne; ++e) {
            xavier_fill(wc1.data() + e * d_exp_gu * d_inp, d_exp_gu * d_inp, rng, d_inp, d_exp_gu);
            xavier_fill(wc2.data() + e * dz * dexp, dz * dexp, rng, dexp, dz);
        }
        up(OQV7_PARAM_W_C1, wc1);
        up(OQV7_PARAM_B_C1, std::vector<float>(ne * d_exp_gu, 0.0f));
        up(OQV7_PARAM_W_C2, wc2);
        up(OQV7_PARAM_B_C2, std::vector<float>(ne * dz, 0.0f));
    }
    {
        std::vector<float> wg(dz * d_inp);
        xavier_fill(wg, rng, d_inp, dz);
        up(OQV7_PARAM_W_G, wg);
        up(OQV7_PARAM_B_G, std::vector<float>(dz, -0.5f));
    }
    {
        std::vector<float> wp(d_q_in);
        normal_fill(wp, rng, 0.2 / std::sqrt(static_cast<double>(d_q_in)));
        up(OQV7_PARAM_W_POP, wp);
        up(OQV7_PARAM_LOG_GAMMA, std::vector<float>{0.0f}); // gamma = 1.0
        up(OQV7_PARAM_B_POP, std::vector<float>{-3.2f});
    }
    up(OQV7_PARAM_OUT_GAIN, std::vector<float>(dz, 1.0f));
    if (cfg.tie_embed == 0) {
        std::vector<float> wo(v * dz);
        xavier_fill(wo, rng, dz, v);
        up(OQV7_PARAM_W_OUT, wo);
    }
    up(OQV7_PARAM_B_OUT, std::vector<float>(v, 0.0f));
    check_rc(osai_quartz_v7_sync_working_weights(ctx), "sync_working_weights");
    check_rc(osai_quartz_v7_sync(ctx), "sync");
}

struct WeightNorms {
    double embed = 0.0;
    double ltm = 0.0;
    double moe = 0.0;
    double loop_other = 0.0;
    double total = 0.0;
};

static WeightNorms compute_weight_norms(OsaiQuartzV7Ctx* ctx) {
    WeightNorms wn;
    std::vector<float> buf;
    double s_emb = 0.0, s_ltm = 0.0, s_moe = 0.0, s_other = 0.0;
    for (int id = 0; id < OQV7_PARAM_COUNT; ++id) {
        size_t len = 0;
        check_rc(osai_quartz_v7_param_len(ctx, id, &len), "param_len");
        if (len == 0) continue;
        buf.resize(len);
        check_rc(osai_quartz_v7_get_param_f32(ctx, id, buf.data(), len), "get_param");
        double sq = 0.0;
        for (float v : buf) sq += static_cast<double>(v) * static_cast<double>(v);
        if (id == OQV7_PARAM_EMBED) s_emb += sq;
        else if (id == OQV7_PARAM_LTM_K1 || id == OQV7_PARAM_LTM_K2 || id == OQV7_PARAM_LTM_VMEM) s_ltm += sq;
        else if (id == OQV7_PARAM_W_C1 || id == OQV7_PARAM_B_C1 || id == OQV7_PARAM_W_C2 || id == OQV7_PARAM_B_C2 ||
                 id == OQV7_PARAM_W_ROUTER || id == OQV7_PARAM_B_ROUTER) s_moe += sq;
        else s_other += sq;
    }
    wn.embed = std::sqrt(s_emb);
    wn.ltm = std::sqrt(s_ltm);
    wn.moe = std::sqrt(s_moe);
    wn.loop_other = std::sqrt(s_other);
    wn.total = std::sqrt(s_emb + s_ltm + s_moe + s_other);
    return wn;
}

static size_t count_total_params(OsaiQuartzV7Ctx* ctx) {
    size_t tot = 0;
    for (int id = 0; id < OQV7_PARAM_COUNT; ++id) {
        size_t len = 0;
        check_rc(osai_quartz_v7_param_len(ctx, id, &len), "param_len");
        tot += len;
    }
    return tot;
}

struct EvalAgg {
    double ce = 0.0, ce_fin = 0.0, ce_disc = 0.0;
    double acc = 0.0, acc_fin = 0.0;
    double ticks = 0.0, effort = 0.0, settle = 0.0;
    uint64_t active = 0;
};

static EvalAgg eval_dataset(
    OsaiQuartzV7Ctx* ctx,
    const std::vector<uint32_t>& inp,
    const std::vector<uint32_t>& tgt,
    int n_total,
    int B_chunk,
    int T
) {
    EvalAgg agg;
    double w_ce = 0, w_fin = 0, w_disc = 0, w_acc = 0, w_accf = 0, w_tk = 0, w_ef = 0, w_st = 0;
    std::vector<uint32_t> bi(B_chunk * T, 99u);
    std::vector<uint32_t> bt(B_chunk * T, OSAI_QUARTZ_V7_IGNORE_TARGET);
    for (int off = 0; off < n_total; off += B_chunk) {
        int cur = (n_total - off < B_chunk) ? (n_total - off) : B_chunk;
        std::fill(bi.begin(), bi.end(), 99u);
        std::fill(bt.begin(), bt.end(), OSAI_QUARTZ_V7_IGNORE_TARGET);
        std::memcpy(bi.data(), inp.data() + static_cast<size_t>(off) * T, static_cast<size_t>(cur) * T * sizeof(uint32_t));
        std::memcpy(bt.data(), tgt.data() + static_cast<size_t>(off) * T, static_cast<size_t>(cur) * T * sizeof(uint32_t));
        check_rc(osai_quartz_v7_upload_batch(ctx, bi.data(), bt.data(), B_chunk, T), "eval_upload");
        check_rc(osai_quartz_v7_forward(ctx, B_chunk, T, 1), "eval_fwd");
        OsaiQuartzV7Metrics m{};
        check_rc(osai_quartz_v7_get_metrics(ctx, &m), "eval_metrics");
        double w = static_cast<double>(m.active_tokens);
        w_ce += m.ce_loss * w;
        w_fin += m.ce_final * w;
        w_disc += m.ce_discrete * w;
        w_acc += m.accuracy * w;
        w_accf += m.accuracy_final * w;
        w_tk += m.mean_ticks * w;
        w_ef += m.mean_effort * w;
        w_st += m.mean_settle * w;
        agg.active += m.active_tokens;
    }
    if (agg.active > 0) {
        double inv = 1.0 / static_cast<double>(agg.active);
        agg.ce = w_ce * inv;
        agg.ce_fin = w_fin * inv;
        agg.ce_disc = w_disc * inv;
        agg.acc = w_acc * inv;
        agg.acc_fin = w_accf * inv;
        agg.ticks = w_tk * inv;
        agg.effort = w_ef * inv;
        agg.settle = w_st * inv;
    }
    return agg;
}

int main(int argc, char** argv) {
    std::string task = "mod_add";
    std::string ep_mode_s = "null_softmax";
    std::string prec_s = "bf16";
    std::string log_jsonl = "";
    int p = 97;
    double train_frac = 0.40;
    int steps = 10000;
    int eval_every = 100;
    int warmup = 10;
    double lr = 1e-3;
    double wd = 1.0;
    double ltm_lr_mult = 1.0;
    double beta_tick = 0.01;
    double beta_effort = 0.001;
    double alpha_final = 0.15;
    double target_ticks = 5.0;
    int d_model = 128;
    int n_experts = 8;
    int top_k_exp = 2;
    int d_exp = 128;
    int d_shared = 64;
    int ltm_grid = 16;
    int d_lt = 64;
    int k_max = 8;
    int batch = 1024;
    uint64_t seed = 42;
    int use_graph = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_s = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--task") task = next_s();
        else if (a == "--ep-mode") ep_mode_s = next_s();
        else if (a == "--precision") prec_s = next_s();
        else if (a == "--log-jsonl") log_jsonl = next_s();
        else if (a == "--p") p = std::atoi(next_s().c_str());
        else if (a == "--train-frac") train_frac = std::atof(next_s().c_str());
        else if (a == "--steps") steps = std::atoi(next_s().c_str());
        else if (a == "--eval-every") eval_every = std::atoi(next_s().c_str());
        else if (a == "--warmup") warmup = std::atoi(next_s().c_str());
        else if (a == "--lr") lr = std::atof(next_s().c_str());
        else if (a == "--wd") wd = std::atof(next_s().c_str());
        else if (a == "--ltm-lr-mult") ltm_lr_mult = std::atof(next_s().c_str());
        else if (a == "--beta-tick") beta_tick = std::atof(next_s().c_str());
        else if (a == "--beta-effort") beta_effort = std::atof(next_s().c_str());
        else if (a == "--alpha-final") alpha_final = std::atof(next_s().c_str());
        else if (a == "--target-ticks") target_ticks = std::atof(next_s().c_str());
        else if (a == "--d-model") d_model = std::atoi(next_s().c_str());
        else if (a == "--n-experts") n_experts = std::atoi(next_s().c_str());
        else if (a == "--top-k-exp") top_k_exp = std::atoi(next_s().c_str());
        else if (a == "--d-exp") d_exp = std::atoi(next_s().c_str());
        else if (a == "--d-shared") d_shared = std::atoi(next_s().c_str());
        else if (a == "--ltm-grid") ltm_grid = std::atoi(next_s().c_str());
        else if (a == "--d-lt") d_lt = std::atoi(next_s().c_str());
        else if (a == "--k-max") k_max = std::atoi(next_s().c_str());
        else if (a == "--batch") batch = std::atoi(next_s().c_str());
        else if (a == "--seed") seed = static_cast<uint64_t>(std::atoll(next_s().c_str()));
        else if (a == "--graph") use_graph = std::atoi(next_s().c_str());
    }

    // Build exact deterministic p*p dataset (identical SplitMix64 split to Transformer control!)
    const int T = 8;
    const uint32_t TOK_OP = static_cast<uint32_t>(p);
    const uint32_t TOK_EQ = static_cast<uint32_t>(p + 1);
    const uint32_t TOK_EOS = static_cast<uint32_t>(p + 2);
    const int n_all = p * p;
    std::vector<int> perm(n_all);
    for (int i = 0; i < n_all; ++i) perm[i] = i;
    SplitMix64 split_rng(1337ULL); // FIXED dataset split seed across all models!
    for (int i = n_all - 1; i > 0; --i) {
        int j = static_cast<int>(split_rng.next_u64() % static_cast<uint64_t>(i + 1));
        std::swap(perm[i], perm[j]);
    }
    const int n_train = static_cast<int>(std::round(train_frac * n_all));
    const int n_val = n_all - n_train;

    auto make_split = [&](int start, int count, std::vector<uint32_t>& inp, std::vector<uint32_t>& tgt) {
        inp.assign(static_cast<size_t>(count) * T, TOK_EOS);
        tgt.assign(static_cast<size_t>(count) * T, OSAI_QUARTZ_V7_IGNORE_TARGET);
        for (int idx = 0; idx < count; ++idx) {
            int code = perm[start + idx];
            int a = code / p;
            int b = code % p;
            int c = 0;
            if (task == "mod_add") {
                c = (a + b) % p;
            } else if (task == "mod_quad") {
                c = (a * a + b * b + a * b) % p;
            } else if (task == "mod_sub") {
                c = (a - b + p) % p;
            } else {
                std::fprintf(stderr, "Unknown task: %s\n", task.c_str());
                std::exit(1);
            }
            uint32_t* ri = inp.data() + static_cast<size_t>(idx) * T;
            uint32_t* rt = tgt.data() + static_cast<size_t>(idx) * T;
            // Sequence: [a, OP, b, EQ, c, EOS, EOS, EOS]
            // Position 3 (input=EQ) predicts target=c!
            ri[0] = static_cast<uint32_t>(a);
            ri[1] = TOK_OP;
            ri[2] = static_cast<uint32_t>(b);
            ri[3] = TOK_EQ;
            ri[4] = static_cast<uint32_t>(c);
            rt[3] = static_cast<uint32_t>(c);
        }
    };

    std::vector<uint32_t> tr_in, tr_tg, va_in, va_tg;
    make_split(0, n_train, tr_in, tr_tg);
    make_split(n_train, n_val, va_in, va_tg);

    // Full-batch padded to multiple of 16 if batch <= 0 or batch >= n_train
    const int B_step = (batch <= 0 || batch >= n_train) ? ((n_train + 15) & ~15) : batch;
    const int B_eval = 1024;
    const int B_max = (B_step > B_eval) ? B_step : B_eval;

    OsaiQuartzV7Config cfg{};
    cfg.vocab_size = 128;
    cfg.d_mem = d_model;
    cfg.n_scales = 4;
    cfg.d_k = d_model;
    cfg.d_v = d_model;
    cfg.d_lt = d_lt;
    cfg.d_z = d_model;
    cfg.d_exp = d_exp;
    cfg.d_shared = d_shared;
    cfg.n_experts = n_experts;
    cfg.top_k_exp = top_k_exp;
    cfg.d_phase = 16;
    cfg.h_ep = 4;
    cfg.h_lt = 4;
    cfg.ltm_grid = ltm_grid;
    cfg.ltm_top_m = 8;
    cfg.ltm_cand_w = 0;
    cfg.k_max = k_max;
    cfg.k_bind = 1;
    cfg.k_bind2 = 3;
    cfg.k_ref_phase = k_max;
    cfg.window_size = 16;
    cfg.landmark_stride = 4;
    cfg.landmark_top_m = 2;
    cfg.ep_mode = (ep_mode_s == "relu2") ? OSAI_QUARTZ_V7_EP_RELU2 : OSAI_QUARTZ_V7_EP_NULL_SOFTMAX;
    cfg.max_batch = B_max;
    cfg.max_seq_len = T;
    cfg.tie_embed = 1;
    cfg.precision = (prec_s == "fp8") ? OSAI_QUARTZ_V7_PREC_FP8 : OSAI_QUARTZ_V7_PREC_BF16;
    cfg.alpha_final = static_cast<float>(alpha_final);
    cfg.beta_tick = static_cast<float>(beta_tick);
    cfg.beta_effort = static_cast<float>(beta_effort);
    cfg.pop_threshold = 0.5f;
    cfg.rms_eps = 1e-5f;
    cfg.settle_eps = 1e-6f;
    cfg.expert_bias_lr = 1e-3f;

    int err = 0;
    OsaiQuartzV7Ctx* ctx = osai_quartz_v7_create(&cfg, &err);
    if (!ctx || err != 0) {
        std::fprintf(stderr, "osai_quartz_v7_create failed: err=%d\n", err);
        return 1;
    }
    init_quartz_v7_weights(ctx, cfg, seed);
    const size_t total_params = count_total_params(ctx);
    const uint64_t vram = osai_quartz_v7_vram_bytes(ctx);

    std::printf(
        "=== Quartz v0.7 Grokking (%s, p=%d, %d train / %d val) ===\n"
        "Model: ep=%s prec=%s D=%d E=%d K=%d d_exp=%d d_sh=%d G=%d d_lt=%d K_max=%d | params=%zu (%.3fM) VRAM=%.1f MiB\n"
        "Opt: B_step=%d lr=%.2e wd=%.3f ltm_lr_mult=%.2f beta_tick=%.4f target_ticks=%.2f steps=%d graph=%d\n",
        task.c_str(), p, n_train, n_val,
        ep_mode_s.c_str(), prec_s.c_str(), d_model, n_experts, top_k_exp, d_exp, d_shared, ltm_grid, d_lt, k_max,
        total_params, static_cast<double>(total_params) / 1e6, static_cast<double>(vram) / (1024.0 * 1024.0),
        B_step, lr, wd, ltm_lr_mult, beta_tick, target_ticks, steps, use_graph
    );
    std::fflush(stdout);

    FILE* jf = nullptr;
    if (!log_jsonl.empty()) {
        jf = std::fopen(log_jsonl.c_str(), "w");
        if (!jf) {
            std::fprintf(stderr, "Failed to open log_jsonl: %s\n", log_jsonl.c_str());
            return 1;
        }
    }

    // Prepare full-batch padded train buffers when B_step >= n_train
    const bool full_batch = (B_step >= n_train);
    std::vector<uint32_t> batch_in(static_cast<size_t>(B_step) * T, TOK_EOS);
    std::vector<uint32_t> batch_tg(static_cast<size_t>(B_step) * T, OSAI_QUARTZ_V7_IGNORE_TARGET);
    if (full_batch) {
        std::memcpy(batch_in.data(), tr_in.data(), tr_in.size() * sizeof(uint32_t));
        std::memcpy(batch_tg.data(), tr_tg.data(), tr_tg.size() * sizeof(uint32_t));
    }

    SplitMix64 batch_rng(seed + 999ULL);
    const double beta1 = 0.9, beta2 = 0.98;
    double b1_pow = 1.0, b2_pow = 1.0;
    auto t0 = std::chrono::steady_clock::now();

    int step_train_99 = -1;
    int step_val_50 = -1;
    int step_val_95 = -1;
    int step_val_99 = -1;
    double best_val_acc = 0.0;
    int best_val_step = 0;

    auto log_eval = [&](int st) {
        EvalAgg tr_e = eval_dataset(ctx, tr_in, tr_tg, n_train, B_eval, T);
        EvalAgg va_e = eval_dataset(ctx, va_in, va_tg, n_val, B_eval, T);
        OsaiQuartzV7Diagnostics dg{};
        check_rc(osai_quartz_v7_get_diagnostics(ctx, &dg), "get_diag");
        WeightNorms wn = compute_weight_norms(ctx);
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (step_train_99 < 0 && tr_e.acc >= 0.99) step_train_99 = st;
        if (step_val_50 < 0 && va_e.acc >= 0.50) step_val_50 = st;
        if (step_val_95 < 0 && va_e.acc >= 0.95) step_val_95 = st;
        if (step_val_99 < 0 && va_e.acc >= 0.99) step_val_99 = st;
        if (va_e.acc > best_val_acc) { best_val_acc = va_e.acc; best_val_step = st; }
        std::printf(
            "step %5d/%d | tr_loss=%.4f tr_acc=%.4f (fin=%.4f) | va_loss=%.4f va_acc=%.4f (fin=%.4f) | "
            "tk=%.2f/%.2f eff=%.3f/%.3f set=%.3f | cv=%.3f act=%d/%d | ||W||=%.2f (emb=%.2f ltm=%.2f moe=%.2f) | %.1fs\n",
            st, steps, tr_e.ce, tr_e.acc, tr_e.acc_fin, va_e.ce, va_e.acc, va_e.acc_fin,
            tr_e.ticks, va_e.ticks, tr_e.effort, va_e.effort, va_e.settle,
            dg.expert_load_cv, dg.active_experts, dg.n_experts,
            wn.total, wn.embed, wn.ltm, wn.moe, elapsed
        );
        std::fflush(stdout);
        if (jf) {
            std::fprintf(
                jf,
                "{\"model\":\"quartz_v7_%s\",\"task\":\"%s\",\"params\":%zu,\"step\":%d,"
                "\"train_loss\":%.6f,\"train_acc\":%.6f,\"train_acc_final\":%.6f,"
                "\"val_loss\":%.6f,\"val_acc\":%.6f,\"val_acc_final\":%.6f,"
                "\"train_ticks\":%.4f,\"val_ticks\":%.4f,\"train_effort\":%.5f,\"val_effort\":%.5f,"
                "\"train_settle\":%.5f,\"val_settle\":%.5f,"
                "\"expert_cv\":%.5f,\"active_experts\":%d,\"gamma\":%.4f,\"b_pop\":%.4f,"
                "\"norm_embed\":%.4f,\"norm_ltm\":%.4f,\"norm_moe\":%.4f,\"norm_loop\":%.4f,\"norm_total\":%.4f,"
                "\"elapsed_s\":%.2f}\n",
                ep_mode_s.c_str(), task.c_str(), total_params, st,
                tr_e.ce, tr_e.acc, tr_e.acc_fin, va_e.ce, va_e.acc, va_e.acc_fin,
                tr_e.ticks, va_e.ticks, tr_e.effort, va_e.effort,
                tr_e.settle, va_e.settle,
                dg.expert_load_cv, dg.active_experts, dg.gamma, dg.b_pop,
                wn.embed, wn.ltm, wn.moe, wn.loop_other, wn.total, elapsed
            );
            std::fflush(jf);
        }
    };

    log_eval(0);

    for (int st = 1; st <= steps; ++st) {
        if (!full_batch) {
            for (int b = 0; b < B_step; ++b) {
                int idx = static_cast<int>(batch_rng.next_u64() % static_cast<uint64_t>(n_train));
                std::memcpy(batch_in.data() + static_cast<size_t>(b) * T, tr_in.data() + static_cast<size_t>(idx) * T, T * sizeof(uint32_t));
                std::memcpy(batch_tg.data() + static_cast<size_t>(b) * T, tr_tg.data() + static_cast<size_t>(idx) * T, T * sizeof(uint32_t));
            }
        }
        b1_pow *= beta1;
        b2_pow *= beta2;
        double cur_lr = (st <= warmup) ? (lr * static_cast<double>(st) / static_cast<double>(warmup)) : lr;

        OsaiQuartzV7StepParams sp{};
        sp.lr = static_cast<float>(cur_lr);
        sp.beta1 = static_cast<float>(beta1);
        sp.beta2 = static_cast<float>(beta2);
        sp.eps = 1e-8f;
        sp.wd = static_cast<float>(wd);
        sp.grad_clip = 1.0f;
        sp.ltm_lr_mult = static_cast<float>(ltm_lr_mult);
        sp.expert_bias_lr = 1e-3f;
        sp.inv_bc1 = static_cast<float>(1.0 / (1.0 - b1_pow));
        sp.inv_bc2 = static_cast<float>(1.0 / (1.0 - b2_pow));
        sp.beta_tick = static_cast<float>(beta_tick);
        sp.beta_effort = static_cast<float>(beta_effort);
        sp.alpha_final = static_cast<float>(alpha_final);
        sp.loss_scale = 1.0f;
        sp.target_ticks = static_cast<float>(target_ticks);
        sp.ctrl_active = (beta_tick > 0.0) ? 1 : 0;
        sp.use_device_beta_tick = (beta_tick > 0.0) ? 1 : 0;
        sp.init_ema = (st == 1) ? 1 : 0;

        check_rc(osai_quartz_v7_train_step(ctx, batch_in.data(), batch_tg.data(), B_step, T, &sp, use_graph), "train_step");

        if (st % eval_every == 0 || st == steps) {
            check_rc(osai_quartz_v7_sync(ctx), "sync_before_eval");
            log_eval(st);
            if (step_val_99 >= 0 && st >= step_val_99 + 500) {
                // Grokked cleanly and held >= 99% for 500 more steps
                break;
            }
        }
    }

    // Per-tick CE & p_pop breakdown on 1024 held-out val examples at final step
    {
        std::vector<uint32_t> bi(B_eval * T, TOK_EOS), bt(B_eval * T, OSAI_QUARTZ_V7_IGNORE_TARGET);
        std::memcpy(bi.data(), va_in.data(), static_cast<size_t>(B_eval) * T * sizeof(uint32_t));
        std::memcpy(bt.data(), va_tg.data(), static_cast<size_t>(B_eval) * T * sizeof(uint32_t));
        check_rc(osai_quartz_v7_upload_batch(ctx, bi.data(), bt.data(), B_eval, T), "tick_upload");
        check_rc(osai_quartz_v7_forward(ctx, B_eval, T, 1), "tick_fwd");
        const int max_bt = B_eval * T;
        std::vector<float> eff_k(k_max * max_bt), set_k(k_max * max_bt), ppop_k(k_max * max_bt), ce_k(k_max * max_bt);
        check_rc(osai_quartz_v7_get_last_tick_stats(ctx, nullptr, eff_k.data(), set_k.data(), nullptr, ppop_k.data(), ce_k.data(), max_bt), "tick_stats");
        std::printf("--- Per-Tick Held-Out Answer Breakdown (1024 val eqs) ---\n");
        for (int k = 0; k < k_max; ++k) {
            double s_ce = 0, s_pp = 0, s_ef = 0, s_st = 0;
            for (int b = 0; b < B_eval; ++b) {
                int pos = b * T + 3;
                s_ce += ce_k[k * max_bt + pos];
                s_pp += ppop_k[k * max_bt + pos];
                s_ef += eff_k[k * max_bt + pos];
                s_st += set_k[k * max_bt + pos];
            }
            std::printf("  tick k=%d: val_ce=%.4f p_pop=%.4f effort=%.4f settle=%.4f\n",
                        k + 1, s_ce / B_eval, s_pp / B_eval, s_ef / B_eval, s_st / B_eval);
        }
    }

    std::printf(
        "SUMMARY [quartz_v7_%s | %s | params=%zu]: train>=99%% @ step %d | val>=50%% @ step %d | val>=95%% @ step %d | val>=99%% @ step %d | best_val_acc=%.4f @ step %d\n",
        ep_mode_s.c_str(), task.c_str(), total_params,
        step_train_99, step_val_50, step_val_95, step_val_99, best_val_acc, best_val_step
    );

    if (jf) std::fclose(jf);
    osai_quartz_v7_destroy(ctx);
    return 0;
}
