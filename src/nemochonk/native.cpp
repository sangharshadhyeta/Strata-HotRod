// Experimental Nano 95B reference decode for HotRod. No external model runtime.
// Architecture reference: Mistral NemoChonk Nano GGUF and Niko1221/Strata
// 60ae5d10 (MIT), engine/src/nemochonk. GGUF factors are already transformed.
#include "strata/artifact/dequant.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include <array>
#include <charconv>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <omp.h>
#ifdef HOTROD_NEMO_CUDA
#include "strata/kernels/iq_kernels.hpp"
#include <cuda_runtime_api.h>
#endif

namespace strata::nemo {
using V = std::vector<float>;
using S = std::string;
constexpr int H = 3072, L = 768, E = 512, K = 10, Vocab = 262144;
void require(bool ok, const S &msg) {
    if (!ok)
        throw std::runtime_error(msg);
}
float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
float dot(const float *a, const float *b, int n) {
    float sum = 0;
#pragma omp simd reduction(+ : sum)
    for (int i = 0; i < n; i++)
        sum += a[i] * b[i];
    return sum;
}
void norm(float *x, int n, const float *w, float eps = 1e-5f, const float *b = nullptr) {
    if (b) {
        float avg = std::accumulate(x, x + n, 0.f) / n;
        for (int i = 0; i < n; i++)
            x[i] -= avg;
    }
    float scale = 1.f / std::sqrt(dot(x, x, n) / n + eps);
    for (int i = 0; i < n; i++)
        x[i] = x[i] * scale * w[i] + (b ? b[i] : 0);
}
void activate(V &x) {
    for (float &v : x) {
        float c = 16.f * std::tanh(std::max(v, 0.f) / 16.f);
        v = c * c;
    }
}
std::vector<int> best(const V &scores, int n) {
    std::vector<int> ids(scores.size());
    std::iota(ids.begin(), ids.end(), 0);
    for (float x : scores)
        if (!std::isfinite(x))
            throw std::runtime_error("non-finite score");
    std::partial_sort(ids.begin(), ids.begin() + n, ids.end(),
                      [&](int i, int j) { return scores[i] == scores[j] ? i < j : scores[i] > scores[j]; });
    ids.resize(n);
    return ids;
}
struct Matrix {
    const uint8_t *data;
    int type, cols, rows;
    size_t stride;
};
#ifdef HOTROD_NEMO_CUDA
void check(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
// Keep a bounded set of matrices on device. Misses run through the CPU path.
struct Resident {
    size_t left = 0;
    std::map<const uint8_t *, void *> weights;
    void *input = nullptr, *output = nullptr, *packed = nullptr;
    ~Resident() {
        for (auto &p : weights)
            cudaFree(p.second);
        if (input)
            cudaFree(input);
        if (output)
            cudaFree(output);
        if (packed)
            cudaFree(packed);
    }
    static constexpr size_t reserve = size_t(600) << 20;
    void limitBudget(size_t requested) {
        if (!requested) return;
        size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free, &total));
        left = std::min(requested, free > reserve ? free - reserve : size_t(0));
        std::cerr << "[HotRod Nemo] CUDA free " << (free >> 20) << " MiB, weight cap "
                  << (left >> 20) << " MiB, reserve " << (reserve >> 20) << " MiB\n";
    }
    bool allocate(void **dst, size_t bytes) {
        size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free, &total));
        if (free > reserve && bytes <= free - reserve) {
            cudaError_t status = cudaMalloc(dst, bytes);
            if (status == cudaSuccess) return true;
            if (status != cudaErrorMemoryAllocation) check(status);
            // Consume only the allocation failure, never suppress a kernel error.
            const auto last = cudaGetLastError();
            if (last != cudaErrorMemoryAllocation) check(last);
        }
        std::cerr << "[HotRod Nemo] CUDA cache capped: free=" << (free >> 20)
                  << " MiB, requested=" << bytes << " bytes, resident matrices=" << weights.size()
                  << ". New misses will run on CPU.\n";
        left = 0;
        return false;
    }
    bool stage(Matrix m) {
        if (!kernels::iq_supported(m.type) || kernels::iq_row_bytes(m.type, m.cols) != m.stride)
            return false;
        auto it = weights.find(m.data);
        if (it == weights.end()) {
            size_t bytes = m.rows * m.stride;
            if (bytes > left)
                return false;
            if (!input && (!allocate(&input, 12288 * 4) || !allocate(&packed, 12288 / 32 * 36) ||
                           !allocate(&output, Vocab * 4)))
                return false;
            void *w = nullptr;
            if (!allocate(&w, bytes)) return false;
            it = weights.emplace(m.data, w).first;
            check(cudaMemcpy(w, m.data, bytes, cudaMemcpyHostToDevice));
            left -= bytes;
        }
        return true;
    }
    bool run(Matrix m, const V &x, V &y) {
        if (!stage(m))
            return false;
        auto it = weights.find(m.data);
        check(cudaMemcpy(input, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        kernels::quantize_q8_1_rows(static_cast<float *>(input), 1, m.cols, packed, nullptr);
        kernels::iq_mmvq(m.type, it->second, packed, static_cast<float *>(output), m.cols, m.rows, 1, nullptr);
        check(cudaGetLastError());
        check(cudaMemcpy(y.data(), output, y.size() * 4, cudaMemcpyDeviceToHost));
        return true;
    }
};
#endif
struct State {
    V conv, ssm, index;
    struct KV {
        struct Block {
            float scale;
            int8_t q[32];
        };
        V raw;
        std::vector<Block> packed;
        void append(const V &x, bool quant) {
            if (!quant) {
                raw.insert(raw.end(), x.begin(), x.end());
                return;
            }
            for (int j = 0; j < 256; j += 32) {
                float peak = 0;
                for (int i = 0; i < 32; i++) {
                    require(std::isfinite(x[j + i]), "invalid KV");
                    peak = std::max(peak, std::abs(x[j + i]));
                }
                Block b{};
                b.scale = peak / 127;
                if (b.scale > 0)
                    for (int i = 0; i < 32; i++)
                        b.q[i] = int8_t(std::round(x[j + i] / b.scale));
                packed.push_back(b);
            }
        }
        float get(int i) const {
            return packed.empty() ? raw[i] : packed[i / 32].scale * packed[i / 32].q[i % 32];
        }
    } keys, values;
};
struct Engine {
    GgufFile file;
    std::array<State, 40> state;
    std::map<S, Matrix> weights;
    std::map<S, const float *> vectors;
    int position = 0;
    bool int8 = false;
    std::vector<uint32_t> counts = std::vector<uint32_t>(40 * E, 0);
    void save(const S &path) {
        // HotRod STRP v1, physical block IDs. Only rank observed routes.
        std::vector<int> order;
        for (int i = 0; i < 40 * E; i++)
            if (counts[i])
                order.push_back(i);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return counts[a] > counts[b]; });
        require(!std::filesystem::exists(path) && !std::filesystem::is_symlink(path), "choose a new profile filename");
        std::ofstream f(path, std::ios::binary);
        const uint32_t n = uint32_t(order.size()), hdr[] = {1, 40, E, n, n};
        f.write("STRP", 4);
        f.write(reinterpret_cast<const char *>(hdr), sizeof hdr);
        for (int i : order) {
            uint16_t pair[] = {uint16_t(i / E), uint16_t(i % E)};
            f.write(reinterpret_cast<const char *>(pair), sizeof pair);
        }
        f.write(reinterpret_cast<const char *>(counts.data()), counts.size() * 4);
        f.close();
        require(bool(f), "profile write failed");
    }
#ifdef HOTROD_NEMO_CUDA
    Resident gpu;
#endif
    explicit Engine(const S &path) : file(path) {
        auto eq = [&](S key, double v) {
            auto m = file.get("nemochonk." + key);
            require(m && m->is_num() && m->num() == v, "invalid " + key);
        };
        auto a = file.get("general.architecture");
        require(a && model_family_from_arch(a->s) == ModelFamily::NemoChonk, "expected nemochonk");
        eq("embedding_length", H);
        eq("expert_count", E);
        eq("expert_used_count", K);
        eq("moe_latent_size", L);
        eq("block_count", 40);
        eq("hyper_connection.count", 3);
        eq("attention.indexer.top_k", 2048);
        eq("vocab_size", Vocab);
        eq("attention.head_count", 16);
        eq("ssm.group_count", 24);
        eq("ssm.state_size", 128);
        eq("ssm.conv_kernel", 4);
        auto bias = file.get("nemochonk.router_bias_space");
        require(bias && bias->s == "score", "router bias space");
        auto scale = file.get("nemochonk.expert_weights_scale");
        require(scale && std::abs(scale->num() - 3.16) < 1e-5, "expert scale");
        std::map<uint64_t, uint64_t> spans;
        auto bind = [&](S name, int cols, int rows = 0, int experts = 0, bool vec = false) {
            const auto *t = file.find(name);
            std::vector<uint64_t> shape{uint64_t(cols)};
            if (rows)
                shape.push_back(rows);
            if (experts)
                shape.push_back(experts);
            require(t && t->shape == shape, "missing or wrong shape: " + name);
            int block = 0, bytes = 0;
            int ty = int(t->type);
            require(block_geometry(t->type, block, bytes) && cols % block == 0, "bad block: " + name);
            bool iq = ty == 16 || ty == 17 || ty == 18 || ty == 21 || ty == 22 || ty == 23;
            require(vec ? ty == 0 : iq || ty == 0 || ty == 30 || ty == 8 || ty == 12,
                    "unsupported type: " + name);
            size_t stride = size_t(cols / block) * bytes;
            uint64_t len = stride * std::max(rows, 1) * std::max(experts, 1),
                     available = file.file_size() - file.data_start();
            require(t->offset % 4 == 0 && t->offset <= available && len <= available - t->offset,
                    "truncated or unaligned: " + name);
            require(spans.emplace(t->offset, t->offset + len).second, "duplicate offset: " + name);
            auto data = file.tensor_data(*t);
            if (vec)
                vectors[name] = reinterpret_cast<const float *>(data);
            else
                weights[name] = {data, ty, cols, rows, stride};
        };
        auto vec = [&](S s, int n, int m = 0) { bind(s, n, m, 0, true); };
        bind("token_embd.weight", H, Vocab);
        require(weights.at("token_embd.weight").type == 30, "expected BF16 embedding");
        bind("output.weight", H, Vocab);
        vec("output_norm.weight", H);
        vec("hc_head_read.weight", 3);
        for (int i = 0; i < 40; i++) {
            S p = "blk." + std::to_string(i) + ".";
            auto hc = [&](S part) {
                vec(p + "hc_" + part + "_read.weight", 3);
                vec(p + "hc_" + part + "_write.weight", 3);
                vec(p + "hc_" + part + "_mix.weight", 3, 3);
                vec(p + part + "_norm.weight", H);
            };
            hc("attn");
            if (file.find(p + "ssm_a.weight")) {
                bind(p + "attn_q.weight", H, H);
                bind(p + "attn_k.weight", H, 9216);
                bind(p + "attn_v.weight", H, 4608);
                bind(p + "attn_gate.weight", H, 1536);
                bind(p + "attn_output.weight", 1536, H);
                vec(p + "ssm_a.weight", 24);
                vec(p + "ssm_dt.bias", 24);
                vec(p + "ssm_norm.weight", 1536);
                vec(p + "ssm_conv1d.weight", 4, 16896);
                bind(p + "ssm_alpha.weight", H, 24);
                bind(p + "ssm_beta.weight", H, 72);
            } else {
                bind(p + "attn_q.weight", H, 4096);
                bind(p + "attn_k.weight", H, 256);
                bind(p + "attn_v.weight", H, 256);
                bind(p + "attn_output.weight", 4096, H);
                bind(p + "indexer.attn_k.weight", H, 128);
                bind(p + "indexer.attn_q_b.weight", H, 512);
                bind(p + "indexer.proj.weight", H, 4);
                for (auto suffix : {".weight", ".bias"}) {
                    vec(p + "indexer.k_norm" + suffix, 128);
                    vec(p + "indexer.q_norm" + suffix, H);
                }
            }
            if (!file.find(p + "ffn_norm.weight"))
                continue;
            hc("ffn");
            if (file.find(p + "ffn_up.weight")) {
                bind(p + "ffn_up.weight", H, 12288);
                bind(p + "ffn_down.weight", 12288, H);
                continue;
            }
            vec(p + "hc_moe_read.weight", 3);
            vec(p + "ffn_pre_exp_norm.weight", H);
            vec(p + "ffn_routed_norm.weight", L);
            vec(p + "exp_probs_b.bias", E);
            bind(p + "ffn_gate_inp.weight", H, E);
            bind(p + "ffn_latent_down.weight", H, L);
            bind(p + "ffn_latent_up.weight", L, H);
            bind(p + "ffn_up_exps.weight", L, 4096, E);
            bind(p + "ffn_down_exps.weight", 4096, L, E);
            bind(p + "ffn_up_shexp.weight", H, 4096);
            bind(p + "ffn_down_shexp.weight", 4096, H);
        }
        require(spans.size() == 1048 && file.tensors().size() == 1048, "unexpected Nano layout");
        uint64_t end = 0;
        for (auto [off, limit] : spans) {
            require(off >= end, "overlapping tensors");
            end = limit;
        }
    }
    V linear(const S &name, const V &x, int expert = -1) {
        auto m = weights.at(name + ".weight");
        require(int(x.size()) == m.cols, "input width: " + name);
        require((name.find("_exps") != S::npos) ? expert >= 0 && expert < E : expert == -1, "expert index");
        if (expert >= 0)
            m.data += size_t(expert) * m.rows * m.stride;
        V y(m.rows);
#ifdef HOTROD_NEMO_CUDA
        if (gpu.run(m, x, y))
            return y;
#endif
        if (m.type != 0 && m.type != 30 && m.type != 12 && m.type != 8) {
            namespace cpu = kernels::cpu;
            // ggml block_q8_K: float scale, 256 int8 values and 16 int16 sums.
            std::vector<uint32_t> packed(size_t(m.cols / 256) * 73);
            cpu::q8k_quant_avx2(x.data(), packed.data(), m.cols);
            const void *a = packed.data();
            float *out = y.data();
#pragma omp parallel
            {
                int n = omp_get_num_threads(), t = omp_get_thread_num();
                cpu::iq256_rows(m.type, m.data, m.stride, m.cols, &a, 1, &out, m.rows * t / n,
                                m.rows * (t + 1) / n);
            }
        } else {
#pragma omp parallel for schedule(static)
            for (int r = 0; r < m.rows; r++) {
                auto w = m.data + r * m.stride;
                if (m.type == 0) {
                    y[r] = dot(reinterpret_cast<const float *>(w), x.data(), m.cols);
                    continue;
                }
                float sum = 0, buf[256];
                int block = m.type == 8 ? 32 : 256;
                for (int j = 0; j < m.cols; j += block) {
                    if (m.type == 30) {
                        for (int k = 0; k < block; k++)
                            buf[k] = bf16_to_fp32(read_u16(w + 2 * k));
                        w += 512;
                    } else if (m.type == 8) {
                        dequantize_q8_0(w, buf);
                        w += 34;
                    } else {
                        dequantize_q4_K(w, buf);
                        w += 144;
                    }
                    sum += dot(buf, x.data() + j, block);
                }
                y[r] = sum;
            }
        }
        return y;
    }
    const float *v(const S &name) { return vectors.at(name + ".weight"); }
    V gdp(State &s, const S &p, const V &x) {
        auto q = linear(p + "attn_q", x), k = linear(p + "attn_k", x), val = linear(p + "attn_v", x);
        auto gate = linear(p + "attn_gate", x), alpha = linear(p + "ssm_alpha", x),
             beta = linear(p + "ssm_beta", x);
        s.conv.resize(16896 * 3);
        s.ssm.resize(24 * 64 * 128);
        auto w = v(p + "ssm_conv1d");
        int c = 0;
        for (V *z : {&q, &k, &val})
            for (float &u : *z) {
                auto a = s.conv.data() + 3 * c;
                float y = dot(a, w + 4 * c, 3) + u * w[4 * c + 3];
                a[0] = a[1];
                a[1] = a[2];
                a[2] = u;
                u = y * sigmoid(y);
                ++c;
            }
        auto decay = v(p + "ssm_a"), bias = vectors.at(p + "ssm_dt.bias"), gn = v(p + "ssm_norm");
        V out(1536);
#pragma omp parallel for
        for (int h = 0; h < 24; h++) {
            float a = alpha[h] + bias[h];
            float d = std::exp((decay[h] < 0 ? decay[h] : -std::exp(decay[h])) *
                               (std::max(a, 0.f) + std::log1p(std::exp(-std::abs(a)))));
            float *state = s.ssm.data() + h * 64 * 128;
            for (int i = 0; i < 64 * 128; i++)
                state[i] *= d;
            // In the raw GGUF each of the three updates contains all 24 heads.
            for (int b = h; b < 72; b += 24) {
                auto key = k.data() + 128 * b;
                float scale = 1 / std::sqrt(dot(key, key, 128) + 1e-6f);
                for (int j = 0; j < 128; j++)
                    key[j] *= scale;
                for (int i = 0; i < 64; i++) {
                    auto row = state + 128 * i;
                    float delta = sigmoid(beta[b]) * (val[64 * b + i] - dot(row, key, 128));
                    for (int j = 0; j < 128; j++)
                        row[j] += delta * key[j];
                }
            }
            auto query = q.data() + h * 128;
            float scale = 1 / std::sqrt(128 * (dot(query, query, 128) + 1e-6f));
            for (int i = 0; i < 64; i++) {
                int z = h * 64 + i;
                out[z] = dot(state + 128 * i, query, 128) * scale * gate[z] * sigmoid(gate[z]);
            }
            norm(out.data() + h * 64, 64, gn + h * 64);
        }
        return linear(p + "attn_output", out);
    }
    V dsa(State &s, const S &p, const V &x) {
        auto q = linear(p + "attn_q", x), k = linear(p + "attn_k", x), val = linear(p + "attn_v", x);
        auto idx = linear(p + "indexer.attn_k", x);
        norm(idx.data(), 128, v(p + "indexer.k_norm"), 1e-6f, vectors.at(p + "indexer.k_norm.bias"));
        s.keys.append(k, int8);
        s.values.append(val, int8);
        s.index.insert(s.index.end(), idx.begin(), idx.end());
        std::vector<int> ids(position + 1);
        std::iota(ids.begin(), ids.end(), 0);
        if (position >= 2048) {
            auto z = x;
            norm(z.data(), H, v(p + "indexer.q_norm"), 1e-6f, vectors.at(p + "indexer.q_norm.bias"));
            auto iq = linear(p + "indexer.attn_q_b", z), mix = linear(p + "indexer.proj", x);
            V scores(position + 1);
            for (int t = 0; t <= position; t++)
                for (int j = 0; j < 4; j++)
                    scores[t] +=
                        mix[j] * std::max(0.f, dot(iq.data() + j * 128, s.index.data() + t * 128, 128));
            ids = best(scores, 2048);
        }
        V out(4096);
#pragma omp parallel for
        for (int h = 0; h < 16; h++) {
            V scores(ids.size());
            for (size_t i = 0; i < ids.size(); i++)
                for (int j = 0; j < 256; j++)
                    scores[i] += q[256 * h + j] * s.keys.get(256 * ids[i] + j) / 16;
            float max = *std::max_element(scores.begin(), scores.end()), sum = 0;
            for (float &u : scores) {
                u = std::exp(u - max);
                sum += u;
            }
            for (size_t i = 0; i < ids.size(); i++)
                for (int j = 0; j < 256; j++)
                    out[h * 256 + j] += scores[i] / sum * s.values.get(256 * ids[i] + j);
        }
        return linear(p + "attn_output", out);
    }
    V moe(int block, const S &p, const V &x) {
        auto prob = linear(p + "ffn_gate_inp", x);
        auto bias = vectors.at(p + "exp_probs_b.bias");
        V scores(E);
        for (int i = 0; i < E; i++) {
            prob[i] = sigmoid(prob[i]);
            scores[i] = prob[i] + bias[i];
        }
        auto ids = best(scores, K);
        float sum = 0;
        for (int i : ids)
            sum += prob[i];
        require(sum > 0, "empty route");
        auto latent = linear(p + "ffn_latent_down", x);
        V combine(L);
        for (int i : ids) {
            ++counts[block * E + i];
            auto y = linear(p + "ffn_up_exps", latent, i);
            activate(y);
            y = linear(p + "ffn_down_exps", y, i);
            for (int j = 0; j < L; j++)
                combine[j] += prob[i] * 3.16f / sum * y[j];
        }
        norm(combine.data(), L, v(p + "ffn_routed_norm"));
        return linear(p + "ffn_latent_up", combine);
    }
    V step(int token, bool logits) {
        require(token >= 0 && token < Vocab && position < 1048576, "token or position out of range");
        auto emb = weights.at("token_embd.weight");
        V streams(3 * H);
        for (int j = 0; j < 3 * H; j++)
            streams[j] = bf16_to_fp32(read_u16(emb.data + token * emb.stride + 2 * (j % H)));
        auto read = [&](const S &factor, const S &scale) {
            auto r = v(factor);
            V x(H);
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < H; j++)
                    x[j] += r[i] * streams[i * H + j];
            norm(x.data(), H, v(scale));
            return x;
        };
        auto write = [&](const S &base, const V &u) {
            auto w = v(base + "_write"), m = v(base + "_mix");
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < H; j++)
                    streams[i * H + j] = m[i * 4] * streams[i * H + j] + w[i] * u[j];
        };
        for (int i = 0; i < 40; i++) {
            S p = "blk." + std::to_string(i) + ".";
            V route;
            if (vectors.count(p + "hc_moe_read.weight"))
                route = moe(i, p, read(p + "hc_moe_read", p + "ffn_pre_exp_norm"));
            auto x = read(p + "hc_attn_read", p + "attn_norm");
            write(p + "hc_attn", vectors.count(p + "ssm_a.weight") ? gdp(state[i], p, x) : dsa(state[i], p, x));
            if (!vectors.count(p + "ffn_norm.weight"))
                continue;
            auto suffix = route.empty() ? "" : "_shexp";
            auto y = linear(p + "ffn_up" + suffix, read(p + "hc_ffn_read", p + "ffn_norm"));
            activate(y);
            y = linear(p + "ffn_down" + suffix, y);
            if (!route.empty())
                for (int j = 0; j < H; j++)
                    y[j] += route[j];
            write(p + "hc_ffn", y);
        }
        ++position;
        return logits ? linear("output", read("hc_head_read", "output_norm")) : V{};
    }
};
int number(const S &s, int max) {
    int i = 0;
    auto r = std::from_chars(s.data(), s.data() + s.size(), i);
    require(r.ec == std::errc{} && r.ptr == s.data() + s.size() && i >= 0 && i <= max, "invalid number: " + s);
    return i;
}
int run(int argc, char **argv) {
    try {
        require(argc >= 3, "usage: strata nemo MODEL [--check | --tokens ID,ID,...] [--predict N] "
                           "[--pool-workers N] [--gpu-mib N]");
        int predict = 1, workers = std::min(8, omp_get_max_threads()), budget = 0;
        bool check_only = false;
        S kv = "f32", save_path, profile;
        int max_context = 1048576;
        std::vector<int> ids;
        for (int i = 3; i < argc; i++) {
            S arg = argv[i];
            if (arg == "--check") {
                check_only = true;
                continue;
            }
            require(i + 1 < argc, "missing value: " + arg);
            S val = argv[++i];
            if (arg == "--tokens") {
                size_t pos = 0;
                while (true) {
                    auto end = val.find(',', pos);
                    ids.push_back(number(val.substr(pos, end - pos), Vocab - 1));
                    if (end == S::npos)
                        break;
                    pos = end + 1;
                }
            } else if (arg == "--predict")
                predict = number(val, 1048576);
            else if (arg == "--pool-workers")
                workers = number(val, 256);
            else if (arg == "--kv") {
                require(val == "int8" || val == "f32", "expected --kv int8 or f32");
                kv = val;
            } else if (arg == "--max-context")
                max_context = number(val, 1048576);
            else if (arg == "--expert-profile-save")
                save_path = val;
            else if (arg == "--expert-profile")
                profile = val;
            else if (arg == "--gpu-mib")
                budget = number(val, 1048576);
            else
                throw std::runtime_error("unknown flag: " + arg);
        }
        require(workers > 0 && predict > 0 && ids.size() + predict - 1 <= size_t(max_context),
                "invalid token or worker budget");
        Engine engine(argv[2]);
        std::cerr << "[HotRod] Nano GGUF: 1048 tensors, 40 blocks validated\n";
        if (check_only)
            return 0;
        require(!ids.empty(), "provide --tokens");
        require(kernels::cpu::cpu_avx2_ok(), "AVX2 CPU required");
        omp_set_num_threads(workers);
        engine.int8 = kv == "int8";
#ifdef HOTROD_NEMO_CUDA
        engine.gpu.limitBudget(size_t(budget) << 20);
        if (!profile.empty()) {
            require(budget > 0, "profile needs a GPU budget");
            std::ifstream f(profile, std::ios::binary);
            char magic[4];
            uint32_t hdr[5];
            f.read(magic, 4);
            f.read(reinterpret_cast<char *>(hdr), sizeof hdr);
            require(f && std::memcmp(magic, "STRP", 4) == 0 && hdr[0] == 1 && hdr[1] == 40 && hdr[2] == E &&
                        hdr[4] <= hdr[3] && hdr[4] <= 40 * E,
                    "bad Nano STRP profile");
            for (uint32_t i = 0; i < hdr[4]; i++) {
                uint16_t pair[2];
                f.read(reinterpret_cast<char *>(pair), sizeof pair);
                require(f && pair[0] < 40 && pair[1] < E, "invalid profile pair");
                S prefix = "blk." + std::to_string(pair[0]) + ".ffn_";
                for (S part : {"up", "down"}) {
                    auto m = engine.weights.at(prefix + part + "_exps.weight");
                    m.data += size_t(pair[1]) * m.rows * m.stride;
                    engine.gpu.stage(m);
                }
            }
        }
#else
        require(!budget && profile.empty(), "no CUDA in this build");
#endif
        V y;
        for (size_t i = 0; i < ids.size(); i++)
            y = engine.step(ids[i], i + 1 == ids.size());
        for (int i = 0; i < predict; i++) {
            auto top = best(y, 5);
            std::cout << "token " << top[0] << " top5";
            for (int t : top)
                std::cout << " " << t << "=" << y[t];
            std::cout << std::endl;
            if (top[0] == 2 || i + 1 == predict)
                break;
            y = engine.step(top[0], true);
        }
        if (!save_path.empty())
            engine.save(save_path);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "[HotRod Nemo] " << e.what() << "\n";
        return 2;
    }
}
} // namespace strata::nemo
#ifdef HOTROD_NEMO_STANDALONE
int main(int argc, char **argv) { return strata::nemo::run(argc, argv); }
#endif
