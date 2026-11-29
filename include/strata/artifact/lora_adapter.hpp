// include/strata/artifact/lora_adapter.hpp - LoRA adapters for the Qwen engine: the host-side loader and whole-file
// validation, the float reference of the low-rank apply, and the GPU-free self-test.
//
// FORMAT.  llama.cpp's GGUF LoRA, which its convert_lora_to_gguf.py writes from a PEFT folder:
//   general.type = "adapter", adapter.type = "lora", adapter.lora.alpha (f32),
//   general.architecture = the base model's ("qwen4exp"), and per adapted weight two tensors
//   "<base>.lora_a" and "<base>.lora_b" with <base> = "blk.<L>.<proj>.weight".
// For a base weight of shape [in, out] (GGUF order, dim 0 first): lora_a = [in, r], lora_b = [r, out].
// The adapted projection is   y = W x + scale * B (A x),   scale = alpha / r   (llama.cpp:
// adapter_scale * alpha / rank, rank = lora_b's dim 0).  The engine's --lora-scale is the adapter_scale.
//
// HOST CODE ONLY.  Nothing here touches a GPU or changes a weight.  The run-time apply is NOT built: the option
// refuses after validation (src/program/generate.cpp), and docs/LORA-design.md lists where it would go.
#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/geometry.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace strata::lora {

inline constexpr int64_t kMaxRank = 64;                       // a larger r is refused: the apply's cost is linear in r
inline constexpr uint64_t kMaxFileBytes = 512ull << 20;       // the whole adapter file: at most 512 MiB
inline constexpr const char* kBaseArchitecture = "qwen4exp";  // the only base model this engine reads
inline constexpr const char* kKeyType = "general.type";
inline constexpr const char* kKeyArchitecture = "general.architecture";
inline constexpr const char* kKeyAdapterType = "adapter.type";
inline constexpr const char* kKeyAlpha = "adapter.lora.alpha";
inline constexpr const char* kTypeAdapter = "adapter";
inline constexpr const char* kAdapterTypeLora = "lora";
inline constexpr const char* kSuffixA = ".lora_a";
inline constexpr const char* kSuffixB = ".lora_b";
inline constexpr uint32_t kGgmlF32 = 0;     // ggml type ids the adapter's tensors may carry
inline constexpr uint32_t kGgmlF16 = 1;
inline constexpr uint32_t kGgmlBF16 = 30;
inline constexpr uint64_t kWidthF32 = 4;    // bytes per element for each of them
inline constexpr uint64_t kWidthHalf = 2;

inline constexpr const char* kReasonRouter =
    "the router (ffn_gate_inp) picks the experts, so an adapter on it would change the routing: not applied";
inline constexpr const char* kReasonExperts =
    "a routed expert: an adapter per expert multiplies the expert reads (each expert streams from disk): not applied";
inline constexpr const char* kReasonEmbedding = "the embedding or the output head: not applied";

// ---- element decoding: the three types an adapter may carry, to float ----

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {  // subnormal: value = man * 2^-24; shift its leading one into the float's implicit bit
            int32_t e = 1 - 15 + 127;
            while ((man & 0x400u) == 0) {
                man <<= 1;
                --e;
            }
            man &= 0x3FFu;
            bits = sign | ((uint32_t) e << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

inline float bf16_to_f32(uint16_t h) {
    const uint32_t bits = (uint32_t) h << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

// ---- the expected tensors for a geometry: every dense projection the engine could take an adapter on ----

struct Expect {
    std::string base;               // the base weight the adapter tensor extends, e.g. "blk.5.attn_q.weight"
    bool is_a = false;              // lora_a (true) or lora_b
    int64_t in = 0;                 // the base weight's shape: ne0 (input width) and ne1 (output width)
    int64_t out = 0;
    const char* refused = nullptr;  // not null: the engine refuses this tensor, and this is why
};

inline void expect_pair(std::map<std::string, Expect>& m, const std::string& base, int64_t in, int64_t out,
                        const char* refused) {
    for (const bool is_a : {true, false}) {
        Expect e;
        e.base = base;
        e.is_a = is_a;
        e.in = in;
        e.out = out;
        e.refused = refused;
        m[base + (is_a ? kSuffixA : kSuffixB)] = e;
    }
}

// Keyed by the full adapter tensor name (exact lookups only).  Dense projections on every trunk layer: the
// full-attention layers (every qsa_interval-th) take attn_q/k/v/output, the others attn_qkv/attn_gate/ssm_out; all
// take the shared expert.  The router, the routed experts and the embedding/head are listed as refused.
inline std::map<std::string, Expect> expected_tensors(const core::ModelGeometry& g) {
    std::map<std::string, Expect> m;
    const int64_t N = g.n_embd;
    const int64_t attn_in = g.n_head * g.head_dim;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        if (core::is_qsa_layer(g, l)) {
            expect_pair(m, b + "attn_q.weight", N, 2 * g.n_head * g.head_dim, nullptr);
            expect_pair(m, b + "attn_k.weight", N, g.n_head_kv * g.head_dim, nullptr);
            expect_pair(m, b + "attn_v.weight", N, g.n_head_kv * g.head_dim, nullptr);
            expect_pair(m, b + "attn_output.weight", attn_in, N, nullptr);
        } else {
            expect_pair(m, b + "attn_qkv.weight", N, g.ssm_conv_channels, nullptr);
            expect_pair(m, b + "attn_gate.weight", N, g.ssm_value_dim, nullptr);
            expect_pair(m, b + "ssm_out.weight", g.ssm_value_dim, N, nullptr);
        }
        expect_pair(m, b + "ffn_gate_shexp.weight", N, g.n_ff_shexp, nullptr);
        expect_pair(m, b + "ffn_up_shexp.weight", N, g.n_ff_shexp, nullptr);
        expect_pair(m, b + "ffn_down_shexp.weight", g.n_ff_shexp, N, nullptr);
        expect_pair(m, b + "ffn_gate_inp.weight", N, g.n_expert, kReasonRouter);
        expect_pair(m, b + "ffn_gate_exps.weight", N, g.n_ff, kReasonExperts);
        expect_pair(m, b + "ffn_up_exps.weight", N, g.n_ff, kReasonExperts);
        expect_pair(m, b + "ffn_down_exps.weight", g.n_ff, N, kReasonExperts);
    }
    expect_pair(m, "token_embd.weight", N, g.n_vocab, kReasonEmbedding);
    expect_pair(m, "output.weight", N, g.n_vocab, kReasonEmbedding);
    return m;
}

// ---- one adapted projection, both factors in float ----

struct Pair {
    std::string base;      // "blk.5.attn_q.weight"
    int64_t in = 0;        // the base weight's input width
    int64_t out = 0;       // its output width
    int64_t rank = 0;      // r
    std::vector<float> a;  // lora_a: element (k, i) at a[k * in + i]   (k < r, i < in)
    std::vector<float> b;  // lora_b: element (o, k) at b[o * rank + k] (o < out, k < r)
};

struct Adapter {
    std::string path;
    float alpha = 0.0f;    // adapter.lora.alpha, finite and above 0
    std::vector<Pair> pairs;
};

// The scale of one projection: adapter_scale * alpha / rank (llama.cpp's get_scale).
inline float lora_scale(const Adapter& a, const Pair& p, float user_scale) {
    return user_scale * a.alpha / (float) p.rank;
}

// ---- the low-rank apply in float (the reference; the engine's kernels must match it) ----
// y[o] += scale * sum_k B[o][k] * (sum_i A[k][i] * x[i])
inline void add_lora_reference(const Pair& p, float scale, const float* x, float* y) {
    const size_t r = (size_t) p.rank;
    const size_t in = (size_t) p.in;
    const size_t out = (size_t) p.out;
    std::vector<float> t(r, 0.0f);
    for (size_t k = 0; k < r; ++k) {
        float acc = 0.0f;
        for (size_t i = 0; i < in; ++i) acc += p.a[k * in + i] * x[i];
        t[k] = acc;
    }
    for (size_t o = 0; o < out; ++o) {
        float acc = 0.0f;
        for (size_t k = 0; k < r; ++k) acc += p.b[o * r + k] * t[k];
        y[o] += scale * acc;
    }
}

// ---- the loader ----

inline std::string dims_text(const TensorInfo& t) {
    std::string s = "[";
    for (size_t i = 0; i < t.shape.size(); ++i) {
        if (i != 0) s += ", ";
        s += std::to_string(t.shape[i]);
    }
    return s + "]";
}

// Decodes one tensor to float after checking its type and that its bytes lie inside the file.  Refuses a
// non-finite value, so a NaN or an inf never reaches the apply.
inline bool read_floats(const GgufFile& f, const TensorInfo& t, const std::string& name, std::vector<float>& v,
                        std::string& err) {
    uint64_t width = 0;
    if (t.type == kGgmlF32) width = kWidthF32;
    else if (t.type == kGgmlF16 || t.type == kGgmlBF16) width = kWidthHalf;
    if (width == 0) {
        err = "tensor '" + name + "' has type " + t.type_name() + ", expected F32, F16 or BF16";
        return false;
    }
    const uint64_t n = t.elements();
    const uint64_t avail = f.file_size() - f.data_start();
    if (t.offset > avail || n > (avail - t.offset) / width) {
        err = "tensor '" + name + "' runs past the end of the file";
        return false;
    }
    const uint8_t* p = f.tensor_data(t);
    v.assign((size_t) n, 0.0f);
    for (uint64_t i = 0; i < n; ++i) {
        float x = 0.0f;
        if (width == kWidthF32) {
            std::memcpy(&x, p + kWidthF32 * i, sizeof x);
        } else {
            uint16_t h = 0;
            std::memcpy(&h, p + kWidthHalf * i, sizeof h);
            x = t.type == kGgmlF16 ? f16_to_f32(h) : bf16_to_f32(h);
        }
        if (!std::isfinite(x)) {
            err = "tensor '" + name + "' has a non-finite value";
            return false;
        }
        v[(size_t) i] = x;
    }
    return true;
}

inline bool meta_equals(const GgufFile& f, const char* key, const char* want, std::string& err) {
    const MetaValue* v = f.get(key);
    if (v == nullptr || v->type != MetaType::STRING) {
        err = std::string(key) + " is missing";
        return false;
    }
    if (v->s != want) {
        err = std::string(key) + " is '" + v->s + "', expected '" + want + "'";
        return false;
    }
    return true;
}

// Loads and validates a whole adapter file against the base model's geometry.  On any unexpected thing it returns
// false with one line in `err` (wrong base model, an unsupported or foreign tensor, a shape that does not fit, a
// rank out of range, a non-finite value, a file over the size limit).  `adapter` is filled only on success.
inline bool load_adapter(const std::string& path, const core::ModelGeometry& g, Adapter& adapter, std::string& err) {
    adapter = Adapter{};
    adapter.path = path;
    try {
        GgufFile f(path);
        if (f.file_size() > kMaxFileBytes) {
            err = "the file is " + std::to_string(f.file_size()) + " bytes, over the " + std::to_string(kMaxFileBytes) +
                  "-byte limit";
            return false;
        }
        if (!meta_equals(f, kKeyType, kTypeAdapter, err)) return false;
        if (!meta_equals(f, kKeyAdapterType, kAdapterTypeLora, err)) return false;
        if (!meta_equals(f, kKeyArchitecture, kBaseArchitecture, err)) {
            err += " (an adapter for another base model)";
            return false;
        }
        const MetaValue* alpha = f.get(kKeyAlpha);
        if (alpha == nullptr || alpha->type != MetaType::F32) {
            err = std::string(kKeyAlpha) + " (f32) is missing";
            return false;
        }
        if (!std::isfinite(alpha->f) || alpha->f <= 0.0) {
            err = std::string(kKeyAlpha) + " must be a finite number above 0";
            return false;
        }
        adapter.alpha = (float) alpha->f;

        // every tensor must be one the table expects: exact lookups, a refusal for the known-unsupported ones
        const std::map<std::string, Expect> want = expected_tensors(g);
        struct Slot {
            std::string base;
            const TensorInfo* a = nullptr;
            const TensorInfo* b = nullptr;
            int64_t in = 0;
            int64_t out = 0;
        };
        std::map<std::string, Slot> slots;
        for (const TensorInfo& t : f.tensors()) {
            const auto it = want.find(t.name);
            if (it == want.end()) {
                err = "tensor '" + t.name + "' is not a dense projection of this model";
                return false;
            }
            if (it->second.refused != nullptr) {
                err = "tensor '" + t.name + "': " + it->second.refused;
                return false;
            }
            Slot& s = slots[it->second.base];
            s.base = it->second.base;
            s.in = it->second.in;
            s.out = it->second.out;
            const TensorInfo*& ref = it->second.is_a ? s.a : s.b;
            if (ref != nullptr) {
                err = "tensor '" + t.name + "' appears twice";
                return false;
            }
            ref = &t;
        }
        if (slots.empty()) {
            err = "the adapter has no tensors";
            return false;
        }

        for (const auto& kv : slots) {
            const Slot& s = kv.second;
            if (s.a == nullptr || s.b == nullptr) {
                err = "'" + s.base + "' has " + (s.a != nullptr ? "lora_a without lora_b" : "lora_b without lora_a");
                return false;
            }
            const TensorInfo& A = *s.a;
            const TensorInfo& B = *s.b;
            if (A.shape.size() != 2 || B.shape.size() != 2) {
                err = "'" + s.base + "' has a tensor that is not two-dimensional";
                return false;
            }
            const int64_t rank = (int64_t) A.shape[1];
            if (rank < 1 || rank > kMaxRank) {
                err = "rank " + std::to_string(rank) + " of '" + s.base + "' is outside 1.." + std::to_string(kMaxRank);
                return false;
            }
            if ((int64_t) A.shape[0] != s.in || (int64_t) B.shape[0] != rank || (int64_t) B.shape[1] != s.out) {
                err = "'" + s.base + "' does not fit this model: the base weight is [" + std::to_string(s.in) + ", " +
                      std::to_string(s.out) + "], lora_a is " + dims_text(A) + ", lora_b is " + dims_text(B);
                return false;
            }
            Pair p;
            p.base = s.base;
            p.in = s.in;
            p.out = s.out;
            p.rank = rank;
            if (!read_floats(f, A, s.base + kSuffixA, p.a, err)) return false;
            if (!read_floats(f, B, s.base + kSuffixB, p.b, err)) return false;
            adapter.pairs.push_back(std::move(p));
        }
        return true;
    } catch (const std::exception& e) {
        err = std::string("cannot read the adapter: ") + e.what();
        return false;
    }
}

// ---- the self-test (GPU-free; the engine runs it under STRATA_LORA_SELFTEST=1) ----
// Returns true and leaves `why` empty when every check holds; otherwise `why` names the first failing check.
inline bool selftest_reference(std::string& why) {
    // in = 4, out = 3, rank = 2, alpha = 4 gives scale 2.  x = (1, 2, 3, 4), y0 = (1, 1, 1).
    // A rows (1,1,0,0) and (0,1,1,0): A x = (3, 5).  B rows (1,2), (3,4), (5,6): B (A x) = (13, 29, 45).
    // y = y0 + 2 * (13, 29, 45) = (27, 59, 91).
    Pair p;
    p.base = "synthetic";
    p.in = 4;
    p.out = 3;
    p.rank = 2;
    p.a = {1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f};
    p.b = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const float x[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float y[3] = {1.0f, 1.0f, 1.0f};
    const float want[3] = {27.0f, 59.0f, 91.0f};
    add_lora_reference(p, 2.0f, x, y);
    for (int i = 0; i < 3; ++i) {
        if (y[i] != want[i]) {
            why = "the reference apply gave a wrong value at row " + std::to_string(i);
            return false;
        }
    }
    Adapter a;
    a.alpha = 4.0f;
    if (lora_scale(a, p, 1.0f) != 2.0f || lora_scale(a, p, 0.5f) != 1.0f) {
        why = "the scale is not adapter_scale * alpha / rank";
        return false;
    }
    // f16: 1.0 = 0x3C00, -2.0 = 0xC000, the smallest subnormal 2^-24 = 0x0001, inf = 0x7C00
    // bf16: 1.0 = 0x3F80, -3.0 = 0xC040
    if (f16_to_f32(0x3C00) != 1.0f || f16_to_f32(0xC000) != -2.0f || f16_to_f32(0x0001) != std::ldexp(1.0f, -24) ||
        std::isfinite(f16_to_f32(0x7C00))) {
        why = "the f16 decoding is wrong";
        return false;
    }
    if (bf16_to_f32(0x3F80) != 1.0f || bf16_to_f32(0xC040) != -3.0f) {
        why = "the bf16 decoding is wrong";
        return false;
    }
    return true;
}

}  // namespace strata::lora
