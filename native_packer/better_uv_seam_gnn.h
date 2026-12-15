// Better UV Native Engine v6.0 — Pure C++17 Multi-Threaded Anisotropic Loop+Star Edge-GNN
// Zero external dependencies (no PyTorch / no ONNX Runtime). Loads compact `better_uv_seam_net.bin` (BUVS v1).
// Exact bit-for-bit float32 parity with `training/seam_gnn_model.py`.
// Copyright (c) 2026 Naho Studio. Licensed under GPL-3.0-or-later.

#ifndef BETTER_UV_SEAM_GNN_H
#define BETTER_UV_SEAM_GNN_H

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace buv_gnn {

constexpr uint32_t kBuvsVersion  = 1u;
constexpr uint32_t kSeamFeatDim  = 16u;

struct GnnLayerWeights {
    std::vector<float> w_msg;    // [H * (3 * H)] row-major: row = out_ch, col = [self(H), loop(H), star(H)]
    std::vector<float> b_msg;    // [H]
    std::vector<float> ln_gamma; // [H]
    std::vector<float> ln_beta;  // [H]
};

struct SeamGnnModel {
    bool loaded = false;
    uint32_t in_dim = 0;
    uint32_t hidden_dim = 0;
    uint32_t num_layers = 0;
    uint32_t head_dim = 0;

    std::vector<float> feat_mean;    // [in_dim]
    std::vector<float> feat_inv_std; // [in_dim]

    std::vector<float> w_in;  // [H * in_dim]
    std::vector<float> b_in;  // [H]
    std::vector<GnnLayerWeights> layers;
    std::vector<float> w_h1;  // [head_dim * H]
    std::vector<float> b_h1;  // [head_dim]
    std::vector<float> w_h2;  // [1 * head_dim]
    float b_h2 = 0.0f;

    std::string loaded_path;

    static inline float silu(float x) {
        return x / (1.0f + std::exp(-x));
    }

    static inline float sigmoid(float x) {
        if (x >= 0.0f) {
            float z = std::exp(-x);
            return 1.0f / (1.0f + z);
        } else {
            float z = std::exp(x);
            return z / (1.0f + z);
        }
    }

    bool load_from_file(const char* filepath) {
        if (!filepath || filepath[0] == '\0') return false;
        std::ifstream ifs(filepath, std::ios::binary);
        if (!ifs.is_open()) return false;

        char magic[4] = {0, 0, 0, 0};
        ifs.read(magic, 4);
        if (!ifs || std::memcmp(magic, "BUVS", 4) != 0) return false;

        uint32_t hdr[5] = {0, 0, 0, 0, 0};
        ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (!ifs) return false;

        const uint32_t ver = hdr[0];
        const uint32_t d_in = hdr[1];
        const uint32_t d_h  = hdr[2];
        const uint32_t n_l  = hdr[3];
        const uint32_t d_hd = hdr[4];

        if (ver != kBuvsVersion || d_in != kSeamFeatDim ||
            d_h < 8 || d_h > 256 || n_l < 1 || n_l > 12 || d_hd < 4 || d_hd > 256) {
            return false;
        }

        auto read_vec = [&](std::vector<float>& dst, size_t n) -> bool {
            dst.resize(n);
            ifs.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(n * sizeof(float)));
            return static_cast<bool>(ifs);
        };

        SeamGnnModel tmp;
        tmp.in_dim = d_in;
        tmp.hidden_dim = d_h;
        tmp.num_layers = n_l;
        tmp.head_dim = d_hd;

        if (!read_vec(tmp.feat_mean, d_in)) return false;
        if (!read_vec(tmp.feat_inv_std, d_in)) return false;
        if (!read_vec(tmp.w_in, static_cast<size_t>(d_h) * d_in)) return false;
        if (!read_vec(tmp.b_in, d_h)) return false;

        tmp.layers.resize(n_l);
        for (uint32_t l = 0; l < n_l; ++l) {
            if (!read_vec(tmp.layers[l].w_msg, static_cast<size_t>(d_h) * (3u * d_h))) return false;
            if (!read_vec(tmp.layers[l].b_msg, d_h)) return false;
            if (!read_vec(tmp.layers[l].ln_gamma, d_h)) return false;
            if (!read_vec(tmp.layers[l].ln_beta, d_h)) return false;
        }

        if (!read_vec(tmp.w_h1, static_cast<size_t>(d_hd) * d_h)) return false;
        if (!read_vec(tmp.b_h1, d_hd)) return false;
        if (!read_vec(tmp.w_h2, d_hd)) return false;
        ifs.read(reinterpret_cast<char*>(&tmp.b_h2), sizeof(float));
        if (!ifs) return false;

        tmp.loaded = true;
        tmp.loaded_path = filepath;
        *this = std::move(tmp);
        return true;
    }

    // Multi-threaded forward pass over all `num_edges` edges (only manifold edges are active!).
    // `feats`        : [num_edges * 16] float32
    // `is_manifold`  : [num_edges] uint8
    // `loop_nbs`     : [num_edges * 2] int32 (-1 if empty)
    // `star_offsets` : [num_edges + 1] int32
    // `star_indices` : [star_offsets[num_edges]] int32
    // `out_probs`    : [num_edges] float32 in [0, 1] (0 for non-manifold)
    void infer(
        int32_t num_edges,
        const float* feats,
        const uint8_t* is_manifold,
        const int32_t* loop_nbs,
        const int32_t* star_offsets,
        const int32_t* star_indices,
        float* out_probs,
        int n_threads
    ) const {
        if (!loaded || num_edges <= 0 || !feats || !out_probs) return;
        const uint32_t H = hidden_dim;
        const uint32_t H3 = 3u * H;
        const uint32_t HD = head_dim;

        std::vector<float> h_cur(static_cast<size_t>(num_edges) * H, 0.0f);
        std::vector<float> h_nxt(static_cast<size_t>(num_edges) * H, 0.0f);

        int nt = std::max(1, std::min(n_threads, (num_edges + 511) / 512));

        auto run_parallel = [&](auto&& fn) {
            if (nt <= 1) {
                fn(0, num_edges);
                return;
            }
            std::atomic<int32_t> cursor{0};
            constexpr int32_t kChunk = 256;
            std::vector<std::thread> pool;
            pool.reserve(static_cast<size_t>(nt));
            for (int t = 0; t < nt; ++t) {
                pool.emplace_back([&]() {
                    while (true) {
                        int32_t s = cursor.fetch_add(kChunk, std::memory_order_relaxed);
                        if (s >= num_edges) break;
                        int32_t e = std::min(num_edges, s + kChunk);
                        fn(s, e);
                    }
                });
            }
            for (auto& th : pool) th.join();
        };

        // 1. Input normalization + Linear(16 -> H) + SiLU
        run_parallel([&](int32_t s, int32_t e_end) {
            float xnorm[kSeamFeatDim];
            for (int32_t e = s; e < e_end; ++e) {
                if (!is_manifold[e]) continue;
                const float* frow = feats + static_cast<size_t>(e) * kSeamFeatDim;
                for (uint32_t k = 0; k < kSeamFeatDim; ++k) {
                    xnorm[k] = (frow[k] - feat_mean[k]) * feat_inv_std[k];
                }
                float* dst = h_cur.data() + static_cast<size_t>(e) * H;
                for (uint32_t o = 0; o < H; ++o) {
                    const float* wr = w_in.data() + static_cast<size_t>(o) * kSeamFeatDim;
                    float acc = b_in[o];
                    for (uint32_t k = 0; k < kSeamFeatDim; ++k) {
                        acc += wr[k] * xnorm[k];
                    }
                    dst[o] = silu(acc);
                }
            }
        });

        // 2. Anisotropic Loop + Star Residual Message-Passing Blocks
        for (uint32_t l = 0; l < num_layers; ++l) {
            const GnnLayerWeights& lw = layers[l];
            run_parallel([&](int32_t s, int32_t e_end) {
                std::vector<float> cat_buf(H3, 0.0f);
                std::vector<float> res_buf(H, 0.0f);
                for (int32_t e = s; e < e_end; ++e) {
                    if (!is_manifold[e]) continue;
                    const float* h_self = h_cur.data() + static_cast<size_t>(e) * H;
                    std::memcpy(cat_buf.data(), h_self, static_cast<size_t>(H) * sizeof(float));

                    // Loop-continuation mean aggregator
                    float* m_loop = cat_buf.data() + H;
                    std::memset(m_loop, 0, static_cast<size_t>(H) * sizeof(float));
                    int32_t l0 = loop_nbs[static_cast<size_t>(e) * 2 + 0];
                    int32_t l1 = loop_nbs[static_cast<size_t>(e) * 2 + 1];
                    int lcnt = 0;
                    if (l0 >= 0 && is_manifold[l0]) {
                        const float* hl = h_cur.data() + static_cast<size_t>(l0) * H;
                        for (uint32_t c = 0; c < H; ++c) m_loop[c] += hl[c];
                        ++lcnt;
                    }
                    if (l1 >= 0 && is_manifold[l1]) {
                        const float* hl = h_cur.data() + static_cast<size_t>(l1) * H;
                        for (uint32_t c = 0; c < H; ++c) m_loop[c] += hl[c];
                        ++lcnt;
                    }
                    if (lcnt == 2) {
                        for (uint32_t c = 0; c < H; ++c) m_loop[c] *= 0.5f;
                    }

                    // Local-star mean aggregator
                    float* m_star = cat_buf.data() + 2u * H;
                    std::memset(m_star, 0, static_cast<size_t>(H) * sizeof(float));
                    int32_t so = star_offsets[e];
                    int32_t se = star_offsets[e + 1];
                    int scnt = 0;
                    for (int32_t si = so; si < se; ++si) {
                        int32_t nb = star_indices[si];
                        if (nb >= 0 && is_manifold[nb]) {
                            const float* hs = h_cur.data() + static_cast<size_t>(nb) * H;
                            for (uint32_t c = 0; c < H; ++c) m_star[c] += hs[c];
                            ++scnt;
                        }
                    }
                    if (scnt > 1) {
                        float inv_sc = 1.0f / static_cast<float>(scnt);
                        for (uint32_t c = 0; c < H; ++c) m_star[c] *= inv_sc;
                    }

                    // Message MLP + Residual Add
                    float mean_v = 0.0f;
                    for (uint32_t o = 0; o < H; ++o) {
                        const float* wr = lw.w_msg.data() + static_cast<size_t>(o) * H3;
                        float acc = lw.b_msg[o];
                        for (uint32_t c = 0; c < H3; ++c) {
                            acc += wr[c] * cat_buf[c];
                        }
                        float v = h_self[o] + silu(acc);
                        res_buf[o] = v;
                        mean_v += v;
                    }
                    mean_v /= static_cast<float>(H);

                    // Exact PyTorch LayerNorm (eps = 1e-5)
                    float var_v = 0.0f;
                    for (uint32_t o = 0; o < H; ++o) {
                        float d = res_buf[o] - mean_v;
                        var_v += d * d;
                    }
                    float inv_std = 1.0f / std::sqrt(var_v / static_cast<float>(H) + 1e-5f);
                    float* dst = h_nxt.data() + static_cast<size_t>(e) * H;
                    for (uint32_t o = 0; o < H; ++o) {
                        dst[o] = ((res_buf[o] - mean_v) * inv_std) * lw.ln_gamma[o] + lw.ln_beta[o];
                    }
                }
            });
            h_cur.swap(h_nxt);
        }

        // 3. Output Head: Linear(H -> HD) + SiLU + Linear(HD -> 1) + Sigmoid
        run_parallel([&](int32_t s, int32_t e_end) {
            std::vector<float> zbuf(HD, 0.0f);
            for (int32_t e = s; e < e_end; ++e) {
                if (!is_manifold[e]) {
                    out_probs[e] = 0.0f;
                    continue;
                }
                const float* hf = h_cur.data() + static_cast<size_t>(e) * H;
                for (uint32_t o = 0; o < HD; ++o) {
                    const float* wr = w_h1.data() + static_cast<size_t>(o) * H;
                    float acc = b_h1[o];
                    for (uint32_t c = 0; c < H; ++c) acc += wr[c] * hf[c];
                    zbuf[o] = silu(acc);
                }
                float logit = b_h2;
                for (uint32_t c = 0; c < HD; ++c) logit += w_h2[c] * zbuf[c];
                out_probs[e] = sigmoid(logit);
            }
        });
    }
};

inline std::mutex& global_model_mutex() {
    static std::mutex m;
    return m;
}

inline SeamGnnModel& global_model() {
    static SeamGnnModel inst;
    return inst;
}

} // namespace buv_gnn

#endif // BETTER_UV_SEAM_GNN_H
