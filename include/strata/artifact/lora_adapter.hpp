// include/strata/artifact/lora_adapter.hpp - LoRA adapters for the Qwen engine: the host-side loader and whole-file
// validation, the float reference of the low-rank apply, and the GPU-free self-test.
//
// FORMAT.  llama.cpp's GGUF LoRA, which its convert_lora_to_gguf.py writes from a PEFT folder:
//   general.type = "adapter", adapter.type = "lora", adapter.lora.alpha (f32; absent or 0: no alpha scaling, as llama.cpp),
//   general.architecture = the base model's ("qwen4exp"), and per adapted weight two tensors
//   "<base>.lora_a" and "<base>.lora_b" with <base> = "blk.<L>.<proj>.weight".
// For a base weight of shape [in, out] (GGUF order, dim 0 first): lora_a = [in, r], lora_b = [r, out].
// The adapted projection is   y = W x + scale * B (A x),   scale = alpha / r   (llama.cpp:
// adapter_scale * alpha / rank, rank = lora_b's dim 0; adapter_scale alone without an alpha).  The engine's --lora-scale is
// the adapter_scale.  The fused GDN names (attn_qkv_gate, ssm_beta_alpha) are split into their two projections at load.
//
// FORMAT 2.  A PEFT folder (adapter_config.json + adapter_model.safetensors), read by load_peft.  Its tensors are
//   "base_model.model.model.layers.<L>.<module>.lora_A.weight" with shape [r, in] and ".lora_B.weight" with [out, r]
//   (torch order, which is the same layout the Pair holds).  The module names are mapped to the GGUF base names above
//   (name_map_peft).  The scale is lora_alpha / r, or lora_alpha / sqrt(r) with use_rslora.
//   Refused by name: DoRA, modules_to_save, the router (mlp.gate), routed experts, embed_tokens, lm_head, the MTP block,
//   any key the map does not hold, a rank outside 1..512, a shape that does not fit, a layer type that does not fit.
//
// HOST CODE ONLY.  Nothing here touches a GPU or changes a weight.  The run-time apply is NOT built: the option
// refuses after validation (src/program/generate.cpp), and docs/LORA-design.md lists where it would go.
#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/safetensors.hpp"
#include "strata/core/geometry.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace strata::lora {

namespace st = strata::safetensors;

inline constexpr int64_t kMaxRank = 512;                      // a larger r is refused: the apply's cost is linear in r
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
        if (!core::is_qsa_layer(g, l)) {
            // the GDN gate and beta projections (in_proj_a, in_proj_b in PEFT names): N -> one value per value head
            expect_pair(m, b + "ssm_alpha.weight", N, g.ssm_v_heads, nullptr);
            expect_pair(m, b + "ssm_beta.weight", N, g.ssm_v_heads, nullptr);
            // llama.cpp's fused names for this architecture; split_fused turns them into the pairs above
            expect_pair(m, b + "attn_qkv_gate.weight", N, g.ssm_conv_channels + g.ssm_value_dim, nullptr);
            expect_pair(m, b + "ssm_beta_alpha.weight", N, 2 * g.ssm_v_heads, nullptr);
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
    float alpha = 0.0f;    // adapter.lora.alpha (GGUF; 0: the file has none) or lora_alpha (PEFT), finite
    bool rslora = false;   // PEFT use_rslora: the scale divides by sqrt(r) instead of r
    std::vector<Pair> pairs;
};

// A fused GDN pair becomes its two projections.  lora_b holds one row per output, so each half is a contiguous run of rows;
// both halves keep the whole lora_a and the fused rank (so alpha / rank stays the file's own).  Row order as the model's own
// fused tensors are split (tools/iq_pack.py): attn_qkv_gate = qkv then gate, ssm_beta_alpha = beta then alpha.
inline bool split_fused(const core::ModelGeometry& g, Adapter& adapter, std::string& err) {
    struct Fused { const char* name; const char* first; int64_t n_first; const char* second; };
    const Fused table[] = {{"attn_qkv_gate.weight", "attn_qkv.weight", g.ssm_conv_channels, "attn_gate.weight"},
                           {"ssm_beta_alpha.weight", "ssm_beta.weight", g.ssm_v_heads, "ssm_alpha.weight"}};
    std::vector<Pair> out;
    for (Pair& p : adapter.pairs) {
        const Fused* f = nullptr;
        for (const Fused& t : table)
            if (p.base.size() > std::strlen(t.name) && p.base.compare(p.base.size() - std::strlen(t.name), std::string::npos, t.name) == 0) f = &t;
        if (f == nullptr) { out.push_back(std::move(p)); continue; }
        const std::string blk = p.base.substr(0, p.base.size() - std::strlen(f->name));
        const size_t cut = (size_t) (f->n_first * p.rank);
        Pair one = p, two = p;
        one.base = blk + f->first;
        one.out = f->n_first;
        one.b.assign(p.b.begin(), p.b.begin() + (std::ptrdiff_t) cut);
        two.base = blk + f->second;
        two.out = p.out - f->n_first;
        two.b.assign(p.b.begin() + (std::ptrdiff_t) cut, p.b.end());
        out.push_back(std::move(one));
        out.push_back(std::move(two));
    }
    for (size_t i = 0; i < out.size(); ++i)
        for (size_t j = i + 1; j < out.size(); ++j)
            if (out[i].base == out[j].base) {
                err = "'" + out[i].base + "' is adapted twice (by its own tensors and by a fused one)";
                return false;
            }
    adapter.pairs = std::move(out);
    return true;
}

// The scale of one projection: adapter_scale * alpha / rank (llama.cpp's get_scale), or adapter_scale * alpha /
// sqrt(rank) for a PEFT adapter trained with use_rslora.
inline float lora_scale(const Adapter& a, const Pair& p, float user_scale) {
    if (a.alpha == 0.0f) return user_scale;                 // no alpha in the file: llama.cpp applies the adapter scale alone
    const float div = a.rslora ? std::sqrt((float) p.rank) : (float) p.rank;
    return user_scale * a.alpha / div;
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
        adapter.alpha = 0.0f;
        if (alpha != nullptr) {
            if (alpha->type != MetaType::F32 || !std::isfinite(alpha->f) || alpha->f < 0.0) {
                err = std::string(kKeyAlpha) + " must be a finite f32 number, 0 or above";
                return false;
            }
            adapter.alpha = (float) alpha->f;
        }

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
        return split_fused(g, adapter, err);
    } catch (const std::exception& e) {
        err = std::string("cannot read the adapter: ") + e.what();
        return false;
    }
}

// llama.cpp's converter stores the GDN value heads tiled ([K0 K1 ... K0 K1 ...]) where Hugging Face groups them by key head
// (conversion/qwen.py, _LinearAttentionVReorderBase).  A GGUF adapter comes through that converter and already matches the
// model; a PEFT folder does not, so its GDN pairs are reordered here: the value rows of lora_B (the output side) for
// attn_qkv, attn_gate, ssm_alpha and ssm_beta, the columns of lora_A (the input side) for ssm_out.
inline void reorder_peft_value_heads(const core::ModelGeometry& g, Pair& p) {
    const int64_t K = g.ssm_k_heads, V = g.ssm_v_heads;
    if (K <= 0 || V <= K || V % K != 0) return;
    const int64_t per_k = V / K, width = g.ssm_value_dim / V;
    auto ends = [&](const char* t) {
        const size_t n = std::strlen(t);
        return p.base.size() > n && p.base.compare(p.base.size() - n, n, t) == 0;
    };
    // `lines` runs of `stride` floats; inside each, the value part starts at `first` and holds V blocks of `block` entries
    auto tile = [&](std::vector<float>& m, int64_t lines, int64_t stride, int64_t first, int64_t block) {
        std::vector<float> was(m);
        for (int64_t line = 0; line < lines; ++line)
            for (int64_t k = 0; k < K; ++k)
                for (int64_t v = 0; v < per_k; ++v) {
                    const size_t from = (size_t) (line * stride + first + (k * per_k + v) * block);
                    const size_t to = (size_t) (line * stride + first + (v * K + k) * block);
                    std::copy(was.begin() + (std::ptrdiff_t) from, was.begin() + (std::ptrdiff_t) (from + block),
                              m.begin() + (std::ptrdiff_t) to);
                }
    };
    // the output side is whole rows of lora_B (row = rank floats), so it is one "line" of blocks width * rank long
    if (ends("attn_qkv.weight")) tile(p.b, 1, 0, (g.ssm_conv_channels - g.ssm_value_dim) * p.rank, width * p.rank);
    else if (ends("attn_gate.weight")) tile(p.b, 1, 0, 0, width * p.rank);
    else if (ends("ssm_alpha.weight") || ends("ssm_beta.weight")) tile(p.b, 1, 0, 0, p.rank);
    else if (ends("ssm_out.weight")) tile(p.a, p.rank, p.in, 0, width);
}

// ---- PEFT folders: the name map, the loader, the dispatch between the two formats ----

inline constexpr const char* kPeftPrefix = "base_model.model.";
inline constexpr const char* kPeftSuffixA = ".lora_A.weight";
inline constexpr const char* kPeftSuffixB = ".lora_B.weight";
inline constexpr const char* kReasonEmbeddingPeft = "the embedding or the output head (embed_tokens, lm_head): not applied";
inline constexpr const char* kReasonMtp = "the MTP block (mtp.*) is not part of the trunk: not applied";

enum class PeftKind { Unknown, Refused, QsaOnly, GdnOnly, AnyLayer };
struct PeftMapped {
    PeftKind kind = PeftKind::Unknown;
    const char* ggml = nullptr;    // the GGUF projection name: blk.<L>.<ggml>.weight
    const char* refused = nullptr; // for Refused: the reason
};

// A PEFT module path under "layers.<L>." -> the projection it adapts.  Refused for the router, the routed experts; a
// module not in the table is Unknown (the caller refuses it by name, never skips it).
inline PeftMapped name_map_peft(const std::string& module) {
    struct Row { const char* peft; const char* ggml; PeftKind kind; };
    static const Row rows[] = {
        {"self_attn.q_proj", "attn_q", PeftKind::QsaOnly},
        {"self_attn.k_proj", "attn_k", PeftKind::QsaOnly},
        {"self_attn.v_proj", "attn_v", PeftKind::QsaOnly},
        {"self_attn.o_proj", "attn_output", PeftKind::QsaOnly},
        {"linear_attn.in_proj_qkv", "attn_qkv", PeftKind::GdnOnly},
        {"linear_attn.in_proj_z", "attn_gate", PeftKind::GdnOnly},
        {"linear_attn.in_proj_a", "ssm_alpha", PeftKind::GdnOnly},
        {"linear_attn.in_proj_b", "ssm_beta", PeftKind::GdnOnly},
        {"linear_attn.out_proj", "ssm_out", PeftKind::GdnOnly},
        {"mlp.shared_expert.gate_proj", "ffn_gate_shexp", PeftKind::AnyLayer},
        {"mlp.shared_expert.up_proj", "ffn_up_shexp", PeftKind::AnyLayer},
        {"mlp.shared_expert.down_proj", "ffn_down_shexp", PeftKind::AnyLayer},
    };
    for (const Row& r : rows) {
        if (module == r.peft) {
            PeftMapped m;
            m.kind = r.kind;
            m.ggml = r.ggml;
            return m;
        }
    }
    PeftMapped m;
    if (module == "mlp.gate") {
        m.kind = PeftKind::Refused;
        m.refused = kReasonRouter;
    } else if (module.rfind("mlp.experts", 0) == 0) {
        m.kind = PeftKind::Refused;
        m.refused = kReasonExperts;
    }
    return m;
}

inline bool peft_ends_with(const std::string& s, const char* suffix) {
    const size_t n = std::strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}
inline bool peft_starts_with(const std::string& s, const char* prefix) {
    return s.rfind(prefix, 0) == 0;
}
// `s` is the module name or starts with it as a path component ("lm_head" or "lm_head.weight")
inline bool peft_is_module(const std::string& s, const char* name) {
    return s == name || peft_starts_with(s, (std::string(name) + ".").c_str());
}

// The adapter_config.json fields the loader reads.  An absent field is false/null; a field of the wrong JSON type
// is an error.  Returns false with `err` on a wrong type.
inline bool peft_flag(const std::map<std::string, st::JsonVal>& obj, const char* key, bool& out, std::string& err) {
    out = false;
    const auto it = obj.find(key);
    if (it == obj.end() || it->second.type == st::JsonVal::kNull) return true;
    if (it->second.type != st::JsonVal::kBool) {
        err = std::string(key) + " in adapter_config.json is not true or false";
        return false;
    }
    out = it->second.b;
    return true;
}

// Loads a PEFT adapter: `arg` is the folder (with adapter_config.json and adapter_model.safetensors) or the
// adapter_model.safetensors file itself (its config is read from the same folder).  Fills `adapter` on success.
inline bool load_peft(const std::string& arg, const core::ModelGeometry& g, Adapter& adapter, std::string& err) {
    namespace fs = std::filesystem;
    adapter = Adapter{};
    adapter.path = arg;
    try {
        const fs::path given(arg);
        std::error_code ec;
        const bool is_dir = fs::is_directory(given, ec);
        const fs::path dir = is_dir ? given : given.parent_path();
        const fs::path weights = is_dir ? dir / "adapter_model.safetensors" : given;
        const fs::path cfg_path = dir / "adapter_config.json";

        std::ifstream cf(cfg_path, std::ios::binary);
        if (!cf) {
            err = "no adapter_config.json next to " + weights.string();
            return false;
        }
        const std::string text((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
        st::JsonVal root;
        if (!st::parse_json(text, root) || root.type != st::JsonVal::kObj) {
            err = "adapter_config.json is not a JSON object";
            return false;
        }
        const std::map<std::string, st::JsonVal>& obj = root.obj;
        auto num = [&](const char* key, double& out) -> bool {
            const auto it = obj.find(key);
            if (it == obj.end() || it->second.type != st::JsonVal::kNum) return false;
            out = it->second.num;
            return true;
        };

        // refused: the features the engine does not apply
        bool dora = false;
        if (!peft_flag(obj, "use_dora", dora, err)) return false;
        if (dora) {
            err = "use_dora is true: DoRA's magnitude vector is not applied: refused";
            return false;
        }
        const auto ms = obj.find("modules_to_save");
        if (ms != obj.end() && ms->second.type != st::JsonVal::kNull &&
            !(ms->second.type == st::JsonVal::kArr && ms->second.arr.empty())) {
            err = "modules_to_save is set: full copies of modules are not applied: refused";
            return false;
        }
        for (const char* pat : {"rank_pattern", "alpha_pattern"}) {
            const auto it = obj.find(pat);
            if (it != obj.end() && it->second.type == st::JsonVal::kObj && !it->second.obj.empty()) {
                err = std::string(pat) + " is set (per-module ranks or alphas): not supported: refused";
                return false;
            }
        }
        const auto tm = obj.find("target_modules");
        // target_modules as a pattern string (PEFT allows a regex, e.g. ".*layers\.39\.self_attn\.(q_proj|v_proj)$"): the string is not
        // interpreted. What an adapter changes is decided by the tensor keys in adapter_model.safetensors, each of which must name a module
        // this engine maps (a key that does not is refused by name_map_peft), so the pattern cannot widen or narrow anything.
        if (tm != obj.end() && tm->second.type == st::JsonVal::kArr) {
            for (const st::JsonVal& t : tm->second.arr) {
                if (t.type != st::JsonVal::kStr) {
                    err = "target_modules holds a value that is not a module name: refused";
                    return false;
                }
                const std::string& n = t.str;
                static const char* const mapped[] = {"q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z",
                                                     "in_proj_a", "in_proj_b", "out_proj", "gate_proj", "up_proj", "down_proj"};
                bool ok = false;
                const std::string last = n.substr(n.rfind('.') + 1);   // "linear_attn.in_proj_a" names in_proj_a (the tensor keys decide what loads)
                for (const char* m : mapped) ok = ok || last == m;
                if (ok) continue;
                err = "target module '" + n + "' is not one this engine maps" +
                      (n == "gate" ? std::string(": ") + kReasonRouter : std::string(" (the routed experts, the embedding and the head are refused)"));
                return false;
            }
        }
        double r = 0.0;
        if (!num("r", r) || r != std::floor(r) || r < 1.0 || r > (double) kMaxRank) {
            err = "r in adapter_config.json is missing, not a whole number, or outside 1.." + std::to_string(kMaxRank);
            return false;
        }
        double alpha = 0.0;
        if (!num("lora_alpha", alpha) || !std::isfinite(alpha) || alpha <= 0.0) {
            err = "lora_alpha in adapter_config.json is missing, or not a finite number above 0";
            return false;
        }
        bool rslora = false;
        if (!peft_flag(obj, "use_rslora", rslora, err)) return false;
        adapter.alpha = (float) alpha;
        adapter.rslora = rslora;

        if (fs::file_size(weights, ec) > kMaxFileBytes || ec) {
            err = "the adapter file is over the " + std::to_string(kMaxFileBytes) + "-byte limit (or cannot be read)";
            return false;
        }
        std::map<std::string, st::HostTensor> tensors;
        if (!st::load_safetensors_cpu(weights.string(), tensors, err, "adapter_model.safetensors")) return false;
        if (tensors.empty()) {
            err = "the adapter has no tensors";
            return false;
        }

        // every key: a LoRA matrix of a mapped module in a layer of this model, or a refusal by name
        struct Slot {
            std::string a, b;   // the safetensors keys of lora_A and lora_B
        };
        std::map<std::string, Slot> slots;   // keyed by the GGUF base name (blk.<L>.<ggml>.weight)
        for (const auto& kv : tensors) {
            const std::string& key = kv.first;
            const bool is_a = peft_ends_with(key, kPeftSuffixA);
            const bool is_b = peft_ends_with(key, kPeftSuffixB);
            if (!is_a && !is_b) {
                err = "tensor '" + key + "' is not a LoRA matrix (lora_A.weight or lora_B.weight): refused";
                return false;
            }
            const std::string stem = key.substr(0, key.size() - std::strlen(is_a ? kPeftSuffixA : kPeftSuffixB));
            if (!peft_starts_with(stem, kPeftPrefix)) {
                err = "tensor '" + key + "' does not start with base_model.model.: not a PEFT name: refused";
                return false;
            }
            std::string rest = stem.substr(std::strlen(kPeftPrefix));
            if (peft_starts_with(rest, "mtp.")) {
                err = "tensor '" + key + "': " + kReasonMtp;
                return false;
            }
            if (peft_starts_with(rest, "model.")) rest = rest.substr(6);
            if (peft_starts_with(rest, "language_model.")) rest = rest.substr(15);
            if (peft_is_module(rest, "embed_tokens") || peft_is_module(rest, "lm_head")) {
                err = "tensor '" + key + "': " + kReasonEmbeddingPeft;
                return false;
            }
            if (!peft_starts_with(rest, "layers.")) {
                err = "tensor '" + key + "' is not a layer projection of this model: refused";
                return false;
            }
            rest = rest.substr(7);
            const size_t dot = rest.find('.');
            const std::string num_text = dot == std::string::npos ? std::string() : rest.substr(0, dot);
            if (num_text.empty() || num_text.find_first_not_of("0123456789") != std::string::npos) {
                err = "tensor '" + key + "': the layer number is not a number: refused";
                return false;
            }
            const int64_t layer = (int64_t) std::strtoll(num_text.c_str(), nullptr, 10);
            if (layer >= g.n_layers) {
                err = "tensor '" + key + "': layer " + std::to_string((long long) layer) + " is past this model's " +
                      std::to_string((long long) g.n_layers) + " layers (architecture mismatch)";
                return false;
            }
            const std::string module = rest.substr(dot + 1);
            const PeftMapped mp = name_map_peft(module);
            if (mp.kind == PeftKind::Refused) {
                err = "tensor '" + key + "': " + mp.refused;
                return false;
            }
            if (mp.kind == PeftKind::Unknown) {
                err = "tensor '" + key + "': module '" + module + "' is not one this engine maps: refused";
                return false;
            }
            const bool qsa = core::is_qsa_layer(g, layer);
            if (mp.kind == PeftKind::QsaOnly && !qsa) {
                err = "tensor '" + key + "': layer " + std::to_string((long long) layer) +
                      " is a linear-attention layer in this model, so " + module + " does not fit (architecture mismatch)";
                return false;
            }
            if (mp.kind == PeftKind::GdnOnly && qsa) {
                err = "tensor '" + key + "': layer " + std::to_string((long long) layer) +
                      " is a full-attention layer in this model, so " + module + " does not fit (architecture mismatch)";
                return false;
            }
            const std::string base = "blk." + std::to_string((long long) layer) + "." + mp.ggml + ".weight";
            Slot& s = slots[base];
            std::string& ref = is_a ? s.a : s.b;
            if (!ref.empty()) {
                err = "'" + base + "' appears twice in the adapter";
                return false;
            }
            ref = key;
        }

        // every adapted projection: the shapes against the model's own geometry, the rank against r
        const std::map<std::string, Expect> want = expected_tensors(g);
        for (const auto& kv : slots) {
            const std::string& base = kv.first;
            const Slot& s = kv.second;
            if (s.a.empty() || s.b.empty()) {
                err = "'" + base + "' has " + (s.a.empty() ? "lora_b without lora_a" : "lora_a without lora_b");
                return false;
            }
            const auto it = want.find(base + kSuffixA);
            if (it == want.end() || it->second.refused != nullptr) {
                err = "'" + base + "' does not fit this model: no such projection here (architecture mismatch)";
                return false;
            }
            const int64_t in = it->second.in, out = it->second.out;
            const st::HostTensor& A = tensors.at(s.a);
            const st::HostTensor& B = tensors.at(s.b);
            auto dims = [](const st::HostTensor& t) {
                std::string d = "[";
                for (size_t i = 0; i < t.shape.size(); ++i) d += (i ? ", " : "") + std::to_string((long long) t.shape[i]);
                return d + "]";
            };
            if (A.shape.size() != 2 || B.shape.size() != 2) {
                err = "'" + base + "' has a tensor that is not two-dimensional";
                return false;
            }
            const int64_t rank = A.shape[0];
            if (rank < 1 || rank > kMaxRank) {
                err = "rank " + std::to_string((long long) rank) + " of '" + base + "' is outside 1.." + std::to_string(kMaxRank);
                return false;
            }
            if (rank != (int64_t) r) {
                err = "'" + base + "' has rank " + std::to_string((long long) rank) + " but adapter_config.json says r = " +
                      std::to_string((long long) r);
                return false;
            }
            if (A.shape[1] != in || B.shape[0] != out || B.shape[1] != rank) {
                err = "'" + base + "' does not fit this model: the base weight is [" + std::to_string((long long) in) + ", " +
                      std::to_string((long long) out) + "], lora_A (torch) is " + dims(A) + ", lora_B is " + dims(B) +
                      " (expected [r, in] and [out, r])";
                return false;
            }
            for (const std::vector<float>* v : {&A.data, &B.data}) {
                for (float x : *v) {
                    if (!std::isfinite(x)) {
                        err = "'" + base + "' has a non-finite value";
                        return false;
                    }
                }
            }
            Pair p;
            p.base = base;
            p.in = in;
            p.out = out;
            p.rank = rank;
            p.a = A.data;   // torch [r, in] row-major: element (k, i) at k * in + i, as Pair holds it
            p.b = B.data;   // torch [out, r] row-major: element (o, k) at o * r + k, as Pair holds it
            reorder_peft_value_heads(g, p);
            adapter.pairs.push_back(std::move(p));
        }
        if (adapter.pairs.empty()) {
            err = "the adapter has no projection this engine maps";
            return false;
        }
        return true;
    } catch (const std::exception& e) {
        err = std::string("cannot read the adapter: ") + e.what();
        return false;
    }
}

// Loads either format: a PEFT folder or adapter_model.safetensors goes to load_peft, anything else is a GGUF file.
inline bool load_adapter_any(const std::string& path, const core::ModelGeometry& g, Adapter& adapter, std::string& err) {
    std::error_code ec;
    const bool ok = (std::filesystem::is_directory(std::filesystem::path(path), ec) || peft_ends_with(path, ".safetensors"))
                        ? load_peft(path, g, adapter, err)
                        : load_adapter(path, g, adapter, err);
    if (!ok) return false;
    return true;
}

// ---- the command line: --lora PATH[:SCALE] ----

struct AdapterSpec {
    std::string path;
    float scale = 1.0f;   // this adapter's own scale (times the global --lora-scale)
};

// Splits on the LAST ':' only when the text after it parses as a finite number; otherwise the whole text is the path
// (so a Windows path such as C:\adapters\x stays whole).  Returns false for an empty path.
inline bool parse_lora_spec(const std::string& text, AdapterSpec& out) {
    out.path = text;
    out.scale = 1.0f;
    const size_t cut = text.rfind(':');
    if (cut != std::string::npos && cut > 0 && cut + 1 < text.size()) {
        const std::string tail = text.substr(cut + 1);
        char* end = nullptr;
        const double v = std::strtod(tail.c_str(), &end);
        if (!std::isspace((unsigned char) tail[0]) && end == tail.c_str() + tail.size() && std::isfinite(v)) {
            out.path = text.substr(0, cut);
            out.scale = (float) v;
        }
    }
    return !out.path.empty();
}

// ---- the adapter digest: the cache and learned-state keys of a run with adapters ----

// FNV-1a, 64 bit, over the bytes of each adapter file (for a PEFT folder: its adapter_config.json and
// adapter_model.safetensors; for a GGUF file: the file), then the adapter's scale.  The hex id changes with any byte
// of an adapter and with its scale.  Empty when there are no adapters: the callers then keep their old keys unchanged.
inline bool adapter_digest(const std::vector<AdapterSpec>& specs, std::string& hex, std::string& err) {
    hex.clear();
    if (specs.empty()) return true;
    namespace fs = std::filesystem;
    uint64_t total = 0xcbf29ce484222325ull;
    std::vector<char> buf(1u << 20);
    for (const AdapterSpec& s : specs) {
        std::error_code ec;
        const fs::path p(s.path);
        std::vector<fs::path> files;
        if (fs::is_directory(p, ec)) {
            files = {p / "adapter_config.json", p / "adapter_model.safetensors"};
        } else if (peft_ends_with(s.path, ".safetensors")) {
            files = {p, p.parent_path() / "adapter_config.json"};
        } else {
            files = {p};
        }
        uint64_t h = 0xcbf29ce484222325ull;
        for (const fs::path& f : files) {
            std::ifstream in(f, std::ios::binary);
            if (!in) {
                err = "cannot read " + f.string() + " for the adapter digest";
                return false;
            }
            while (in) {
                in.read(buf.data(), (std::streamsize) buf.size());
                const std::streamsize n = in.gcount();
                for (std::streamsize i = 0; i < n; ++i) {
                    h ^= (unsigned char) buf[(size_t) i];
                    h *= 0x100000001b3ull;
                }
            }
        }
        uint32_t sbits = 0;
        std::memcpy(&sbits, &s.scale, sizeof sbits);
        for (int i = 0; i < 4; ++i) {
            h ^= (sbits >> (8 * i)) & 0xFFu;
            h *= 0x100000001b3ull;
        }
        for (int i = 0; i < 8; ++i) {
            total ^= (h >> (8 * i)) & 0xFFu;
            total *= 0x100000001b3ull;
        }
    }
    char text[17];
    std::snprintf(text, sizeof text, "%016llx", (unsigned long long) total);
    hex = text;
    return true;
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
