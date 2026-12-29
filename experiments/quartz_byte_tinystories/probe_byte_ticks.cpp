// Standalone Byte-Level Mechanistic Probe for Project Quartz v0.7 (EXP-0126).
// Loads any QRTZ07 checkpoint + held-out uint32_le val byte shard, runs batched
// osai_quartz_v7_forward + osai_quartz_v7_get_last_tick_stats, and emits a JSON
// report stratifying adaptive thought ticks E[K], discrete pop tick, LTM effort,
// and exact bits-per-byte across:
//   1. Target byte classes (word_start, capital_mid_sent, mid_word, space_word_end,
//      punctuation, eos, other)
//   2. Character index within word (pos=0 [word start] .. pos=6+ [deep mid-word])
//   3. Exact byte-by-byte trace of the first N bytes of val story #0 for plotting.

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "osai_quartz_v7.h"

namespace {

enum ByteClass : int {
    CLS_WORD_START = 0,
    CLS_CAP_MID_SENT = 1,
    CLS_MID_WORD = 2,
    CLS_SPACE_WORD_END = 3,
    CLS_PUNCT = 4,
    CLS_EOS = 5,
    CLS_OTHER = 6,
    CLS_COUNT = 7
};

const char* kClassNames[CLS_COUNT] = {
    "word_start",
    "capital_mid_sent",
    "mid_word",
    "space_word_end",
    "punctuation",
    "eos",
    "other",
};

bool is_alpha_byte(uint32_t b) {
    return (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z');
}

bool is_upper_byte(uint32_t b) {
    return (b >= 'A' && b <= 'Z');
}

bool is_punct_byte(uint32_t b) {
    switch (b) {
        case '.': case ',': case '!': case '?': case ';':
        case ':': case '\'': case '"': case '-': case '(': case ')':
            return true;
        default:
            return false;
    }
}

bool is_sent_end(uint32_t b) {
    return b == '.' || b == '!' || b == '?' || b == 0 || b == '\n';
}

struct Accum {
    uint64_t count = 0;
    double sum_e_ticks = 0.0;
    double sum_disc_ticks = 0.0;
    double sum_effort = 0.0;
    double sum_ce_disc = 0.0;
    double sum_ce_first = 0.0;
    double sum_ce_last = 0.0;
    uint64_t pop_hist[16] = {};
};

std::string json_escape_byte(uint32_t b) {
    if (b == 0) return "<|eos|>";
    if (b == ' ') return " ";
    if (b == '\n') return "\\n";
    if (b == '\r') return "\\r";
    if (b == '\t') return "\\t";
    if (b == '"') return "\\\"";
    if (b == '\\') return "\\\\";
    if (b >= 32 && b <= 126) return std::string(1, static_cast<char>(b));
    char buf[16];
    std::snprintf(buf, sizeof(buf), "<0x%02x>", b & 0xFFu);
    return std::string(buf);
}

int load_qrtz07_checkpoint(
    const std::string& path,
    OsaiQuartzV7Config* out_cfg,
    std::vector<float>* out_ebias,
    std::vector<std::vector<float>>* out_params
) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "Failed to open checkpoint: %s\n", path.c_str());
        return -1;
    }
    char magic[8] = {};
    f.read(magic, 8);
    if (std::memcmp(magic, "QRTZ07\0\0", 8) != 0) {
        std::fprintf(stderr, "Bad magic in %s\n", path.c_str());
        return -2;
    }
    uint32_t ver = 0;
    f.read(reinterpret_cast<char*>(&ver), sizeof(ver));
    if (ver != 7) {
        std::fprintf(stderr, "Bad version %u in %s\n", ver, path.c_str());
        return -3;
    }
    f.read(reinterpret_cast<char*>(out_cfg), sizeof(OsaiQuartzV7Config));
    uint64_t ne_saved = 0;
    f.read(reinterpret_cast<char*>(&ne_saved), sizeof(ne_saved));
    out_ebias->resize(static_cast<size_t>(ne_saved));
    if (ne_saved > 0) {
        f.read(reinterpret_cast<char*>(out_ebias->data()), ne_saved * sizeof(float));
    }
    out_params->resize(OQV7_PARAM_COUNT);
    for (int id = 0; id < OQV7_PARAM_COUNT; ++id) {
        uint64_t n = 0;
        f.read(reinterpret_cast<char*>(&n), sizeof(n));
        (*out_params)[id].resize(static_cast<size_t>(n));
        if (n > 0) {
            f.read(reinterpret_cast<char*>((*out_params)[id].data()), n * sizeof(float));
        }
    }
    if (!f) {
        std::fprintf(stderr, "Truncated checkpoint: %s\n", path.c_str());
        return -4;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string ckpt_path;
    std::string val_bin_path = "/home/cameron/quartz_data/tinystories_bytes_v1/val/val_tinystories.bin";
    std::string out_json_path;
    int max_batches = 64;   // 64 * 16,384 = 1,048,576 held-out val bytes (0 = all)
    int trace_len = 280;
    float pop_th_override = -1.0f;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ckpt" && i + 1 < argc) ckpt_path = argv[++i];
        else if (a == "--val-bin" && i + 1 < argc) val_bin_path = argv[++i];
        else if (a == "--out-json" && i + 1 < argc) out_json_path = argv[++i];
        else if (a == "--max-batches" && i + 1 < argc) max_batches = std::atoi(argv[++i]);
        else if (a == "--trace-len" && i + 1 < argc) trace_len = std::atoi(argv[++i]);
        else if (a == "--pop-threshold" && i + 1 < argc) pop_th_override = std::atof(argv[++i]);
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 1;
        }
    }
    if (ckpt_path.empty() || out_json_path.empty()) {
        std::fprintf(stderr, "Usage: probe_byte_ticks --ckpt <file.qrtz> --out-json <out.json> [--val-bin <val.bin>] [--max-batches 64] [--trace-len 280]\n");
        return 1;
    }

    OsaiQuartzV7Config cfg{};
    std::vector<float> ebias;
    std::vector<std::vector<float>> params;
    if (load_qrtz07_checkpoint(ckpt_path, &cfg, &ebias, &params) != 0) return 2;
    if (pop_th_override > 0.0f) cfg.pop_threshold = pop_th_override;

    int err = 0;
    OsaiQuartzV7Ctx* ctx = osai_quartz_v7_create(&cfg, &err);
    if (!ctx) {
        std::fprintf(stderr, "osai_quartz_v7_create failed: %d\n", err);
        return 3;
    }
    if (!ebias.empty()) {
        osai_quartz_v7_set_expert_bias(ctx, ebias.data(), ebias.size());
    }
    for (int id = 0; id < OQV7_PARAM_COUNT; ++id) {
        if (!params[id].empty()) {
            if (osai_quartz_v7_set_param_f32(ctx, id, params[id].data(), params[id].size()) != 0) {
                std::fprintf(stderr, "set_param_f32 failed on id=%d\n", id);
                osai_quartz_v7_destroy(ctx);
                return 4;
            }
        }
    }
    osai_quartz_v7_sync_working_weights(ctx);
    osai_quartz_v7_sync(ctx);

    // Load val uint32_le bytes
    std::ifstream vf(val_bin_path, std::ios::binary | std::ios::ate);
    if (!vf) {
        std::fprintf(stderr, "Failed to open val bin: %s\n", val_bin_path.c_str());
        osai_quartz_v7_destroy(ctx);
        return 5;
    }
    const size_t fbytes = static_cast<size_t>(vf.tellg());
    vf.seekg(0, std::ios::beg);
    const size_t n_val = fbytes / sizeof(uint32_t);
    std::vector<uint32_t> val_toks(n_val);
    vf.read(reinterpret_cast<char*>(val_toks.data()), n_val * sizeof(uint32_t));

    const int B = cfg.max_batch;
    const int T = cfg.max_seq_len;
    const int BT = B * T;
    const int K = cfg.k_max;
    const int halt_k0 = (cfg.k_bind2 > 0) ? (cfg.k_bind2 - 1) : ((cfg.k_bind > 0) ? cfg.k_bind : 0);

    std::vector<uint32_t> h_inp(BT), h_tgt(BT);
    std::vector<float> h_eff(K * BT), h_hz(K * BT), h_ppop(K * BT), h_ce(K * BT);

    const int avail_batches = static_cast<int>((n_val - 1) / static_cast<size_t>(BT));
    const int n_batches = (max_batches > 0 && max_batches < avail_batches) ? max_batches : avail_batches;

    Accum by_class[CLS_COUNT];
    constexpr int MAX_WPOS = 8; // 0..6 and 7+
    Accum by_wpos[MAX_WPOS];
    Accum overall;

    struct TraceItem {
        int pos;
        uint32_t inp;
        uint32_t tgt;
        int tgt_cls;
        int wpos;
        int pop_tick;
        float e_ticks;
        float effort;
        float ce_disc;
        float ce_first;
        float ce_last;
    };
    std::vector<TraceItem> trace;

    for (int bi = 0; bi < n_batches; ++bi) {
        const size_t base_off = static_cast<size_t>(bi) * static_cast<size_t>(BT);
        for (int b = 0; b < B; ++b) {
            const size_t seq_off = base_off + static_cast<size_t>(b) * static_cast<size_t>(T);
            for (int t = 0; t < T; ++t) {
                h_inp[b * T + t] = val_toks[seq_off + t];
                h_tgt[b * T + t] = val_toks[seq_off + t + 1];
            }
        }
        if (osai_quartz_v7_upload_batch(ctx, h_inp.data(), h_tgt.data(), B, T) != 0 ||
            osai_quartz_v7_forward(ctx, B, T, 1) != 0 ||
            osai_quartz_v7_get_last_tick_stats(ctx, nullptr, h_eff.data(), nullptr, h_hz.data(), h_ppop.data(), h_ce.data(), BT) != 0) {
            std::fprintf(stderr, "Forward/stats failed at batch %d\n", bi);
            osai_quartz_v7_destroy(ctx);
            return 6;
        }

        for (int b = 0; b < B; ++b) {
            int cur_word_len = 0;
            uint32_t prev_nonspace = 0;
            for (int t = 0; t < T; ++t) {
                const int idx = b * T + t;
                const uint32_t cur = h_inp[idx];
                const uint32_t tgt = h_tgt[idx];

                // Update running word state after seeing `cur`
                if (is_alpha_byte(cur)) {
                    cur_word_len += 1;
                    prev_nonspace = cur;
                } else {
                    cur_word_len = 0;
                    if (cur != ' ') prev_nonspace = cur;
                }

                // Classify what Quartz is predicting right now (`tgt`, given `cur` + context)
                int cls = CLS_OTHER;
                int wpos_bucket = -1;
                if (tgt == 0) {
                    cls = CLS_EOS;
                } else if (is_alpha_byte(tgt)) {
                    if (is_alpha_byte(cur)) {
                        cls = CLS_MID_WORD;
                        wpos_bucket = (cur_word_len < MAX_WPOS) ? cur_word_len : (MAX_WPOS - 1);
                    } else {
                        if (is_upper_byte(tgt) && !is_sent_end(prev_nonspace) && t > 2) {
                            cls = CLS_CAP_MID_SENT;
                        } else {
                            cls = CLS_WORD_START;
                        }
                        wpos_bucket = 0;
                    }
                } else if (tgt == ' ') {
                    cls = is_alpha_byte(cur) ? CLS_SPACE_WORD_END : CLS_OTHER;
                } else if (is_punct_byte(tgt)) {
                    cls = CLS_PUNCT;
                }

                // Compute discrete pop tick, E[ticks], mean effort up to pop tick, and CEs
                double surv = 1.0;
                int pk = K - 1;
                for (int k = halt_k0; k < K; ++k) {
                    const double hz = (k + 1 == K) ? 1.0 : static_cast<double>(h_hz[k * BT + idx]);
                    surv *= (1.0 - hz);
                    if (1.0 - surv >= static_cast<double>(cfg.pop_threshold)) {
                        pk = k;
                        break;
                    }
                }
                double e_tk = 0.0;
                for (int k = 0; k < K; ++k) {
                    e_tk += static_cast<double>(k + 1) * static_cast<double>(h_ppop[k * BT + idx]);
                }
                double eff_sum = 0.0;
                for (int k = 0; k <= pk; ++k) {
                    eff_sum += static_cast<double>(h_eff[k * BT + idx]);
                }
                const double eff_mean = eff_sum / static_cast<double>(pk + 1);
                const double ce_disc = static_cast<double>(h_ce[pk * BT + idx]);
                const double ce_first = static_cast<double>(h_ce[halt_k0 * BT + idx]);
                const double ce_last = static_cast<double>(h_ce[(K - 1) * BT + idx]);

                auto add_acc = [&](Accum& a) {
                    a.count += 1;
                    a.sum_e_ticks += e_tk;
                    a.sum_disc_ticks += static_cast<double>(pk + 1);
                    a.sum_effort += eff_mean;
                    a.sum_ce_disc += ce_disc;
                    a.sum_ce_first += ce_first;
                    a.sum_ce_last += ce_last;
                    if (pk < 16) a.pop_hist[pk] += 1;
                };
                add_acc(overall);
                add_acc(by_class[cls]);
                if (wpos_bucket >= 0) add_acc(by_wpos[wpos_bucket]);

                if (bi == 0 && b == 0 && t < trace_len) {
                    trace.push_back(TraceItem{
                        t, cur, tgt, cls, wpos_bucket, pk + 1,
                        static_cast<float>(e_tk), static_cast<float>(eff_mean),
                        static_cast<float>(ce_disc), static_cast<float>(ce_first), static_cast<float>(ce_last)
                    });
                }
            }
        }
    }

    const double ln2 = std::log(2.0);
    auto write_acc = [&](std::FILE* out, const Accum& a, bool comma) {
        const double den = (a.count > 0) ? static_cast<double>(a.count) : 1.0;
        std::fprintf(
            out,
            "{\"count\":%llu,\"e_ticks\":%.5f,\"disc_ticks\":%.5f,\"effort\":%.5f,"
            "\"nll_disc\":%.5f,\"bpb_disc\":%.5f,\"bpb_first\":%.5f,\"bpb_last\":%.5f,"
            "\"pop_hist\":[",
            static_cast<unsigned long long>(a.count),
            a.sum_e_ticks / den,
            a.sum_disc_ticks / den,
            a.sum_effort / den,
            a.sum_ce_disc / den,
            (a.sum_ce_disc / den) / ln2,
            (a.sum_ce_first / den) / ln2,
            (a.sum_ce_last / den) / ln2
        );
        for (int k = 0; k < K; ++k) {
            std::fprintf(out, "%s%llu", (k ? "," : ""), static_cast<unsigned long long>(a.pop_hist[k]));
        }
        std::fprintf(out, "]}%s\n", comma ? "," : "");
    };

    std::FILE* out = std::fopen(out_json_path.c_str(), "w");
    if (!out) {
        std::fprintf(stderr, "Failed to open out json: %s\n", out_json_path.c_str());
        osai_quartz_v7_destroy(ctx);
        return 7;
    }
    std::fprintf(out, "{\n");
    std::fprintf(out, "  \"ckpt\": \"%s\",\n", ckpt_path.c_str());
    std::fprintf(out, "  \"k_max\": %d, \"k_bind\": %d, \"k_bind2\": %d, \"halt_k0\": %d, \"ep_mode\": %d, \"pop_threshold\": %.4f,\n",
                 K, cfg.k_bind, cfg.k_bind2, halt_k0, cfg.ep_mode, cfg.pop_threshold);
    std::fprintf(out, "  \"batches\": %d, \"bytes_analyzed\": %llu,\n", n_batches, static_cast<unsigned long long>(overall.count));
    std::fprintf(out, "  \"overall\": ");
    write_acc(out, overall, true);
    std::fprintf(out, "  \"by_class\": {\n");
    for (int c = 0; c < CLS_COUNT; ++c) {
        std::fprintf(out, "    \"%s\": ", kClassNames[c]);
        write_acc(out, by_class[c], c + 1 < CLS_COUNT);
    }
    std::fprintf(out, "  },\n");
    std::fprintf(out, "  \"by_word_pos\": {\n");
    for (int p = 0; p < MAX_WPOS; ++p) {
        std::fprintf(out, "    \"%d%s\": ", p, (p == MAX_WPOS - 1) ? "+" : "");
        write_acc(out, by_wpos[p], p + 1 < MAX_WPOS);
    }
    std::fprintf(out, "  },\n");
    std::fprintf(out, "  \"trace\": [\n");
    for (size_t i = 0; i < trace.size(); ++i) {
        const auto& tr = trace[i];
        std::fprintf(
            out,
            "    {\"pos\":%d,\"inp\":%u,\"tgt\":%u,\"inp_s\":\"%s\",\"tgt_s\":\"%s\","
            "\"cls\":\"%s\",\"wpos\":%d,\"pop_tick\":%d,\"e_ticks\":%.4f,\"effort\":%.4f,"
            "\"bpb_disc\":%.4f,\"bpb_first\":%.4f,\"bpb_last\":%.4f}%s\n",
            tr.pos, tr.inp, tr.tgt,
            json_escape_byte(tr.inp).c_str(), json_escape_byte(tr.tgt).c_str(),
            kClassNames[tr.tgt_cls], tr.wpos, tr.pop_tick,
            tr.e_ticks, tr.effort,
            tr.ce_disc / ln2, tr.ce_first / ln2, tr.ce_last / ln2,
            (i + 1 < trace.size()) ? "," : ""
        );
    }
    std::fprintf(out, "  ]\n}\n");
    std::fclose(out);

    std::printf(
        "[probe_byte_ticks] Analyzed %llu bytes -> overall disc_ticks=%.3f (E=%.3f) raw_bpb=%.5f | "
        "word_start=%.3f tk (%.3f bpb) vs mid_word=%.3f tk (%.3f bpb) | cap_mid_sent=%.3f tk (%.3f bpb)\n",
        static_cast<unsigned long long>(overall.count),
        overall.sum_disc_ticks / std::max<double>(1.0, overall.count),
        overall.sum_e_ticks / std::max<double>(1.0, overall.count),
        (overall.sum_ce_disc / std::max<double>(1.0, overall.count)) / ln2,
        by_class[CLS_WORD_START].sum_disc_ticks / std::max<double>(1.0, by_class[CLS_WORD_START].count),
        (by_class[CLS_WORD_START].sum_ce_disc / std::max<double>(1.0, by_class[CLS_WORD_START].count)) / ln2,
        by_class[CLS_MID_WORD].sum_disc_ticks / std::max<double>(1.0, by_class[CLS_MID_WORD].count),
        (by_class[CLS_MID_WORD].sum_ce_disc / std::max<double>(1.0, by_class[CLS_MID_WORD].count)) / ln2,
        by_class[CLS_CAP_MID_SENT].sum_disc_ticks / std::max<double>(1.0, by_class[CLS_CAP_MID_SENT].count),
        (by_class[CLS_CAP_MID_SENT].sum_ce_disc / std::max<double>(1.0, by_class[CLS_CAP_MID_SENT].count)) / ln2
    );

    osai_quartz_v7_destroy(ctx);
    return 0;
}
