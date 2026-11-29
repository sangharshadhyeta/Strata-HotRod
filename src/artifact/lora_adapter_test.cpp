// src/artifact/lora_adapter_test.cpp - the LoRA loader accepts a well-formed adapter and refuses everything else with
// one clear line (synthetic GGUF files written here: no model, no GPU).
//
//   0. the reference apply, the scale and the f16/bf16 decoding (lora::selftest_reference);
//   1. a valid rank-1 adapter (attn_q on full-attention layer 3, ssm_out on GDN layer 0): loads, alpha read;
//   2. refused: the wrong base model (general.architecture), a wrong general.type or adapter.type, no alpha,
//      alpha 0;
//   3. refused: the router, a routed expert, the embedding/head, an unknown tensor name;
//   4. refused: a shape that does not fit the model, a rank above 64, lora_a without lora_b, a NaN.
//
// The files are GGUF v3 with F32 tensors and 32-byte alignment.  Each one is closed (its GgufFile goes out of scope
// inside load_adapter) before it is removed: on Windows an open mapping keeps it.
#include "strata/artifact/lora_adapter.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace lora = strata::lora;
namespace core = strata::core;

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-70s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

template <class T> void put(std::vector<uint8_t>& b, T v) {
    const auto n = b.size();
    b.resize(n + sizeof(T));
    std::memcpy(b.data() + n, &v, sizeof(T));
}
void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}
void put_kv_str(std::vector<uint8_t>& b, const std::string& key, const std::string& value) {
    put_str(b, key);
    put<uint32_t>(b, 8);   // GGUF string
    put_str(b, value);
}
size_t padded32(size_t n) { return (n + 31) / 32 * 32; }

struct Tensor {
    std::string name;
    std::vector<uint64_t> ne;   // GGUF order: ne[0] first
    std::vector<float> data;
};

struct Meta {
    std::string type = "adapter";
    std::string adapter_type = "lora";
    std::string arch = "qwen4exp";
    bool has_alpha = true;
    float alpha = 4.0f;
};

std::filesystem::path write_adapter(const std::string& tag, const Meta& m, const std::vector<Tensor>& ts) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);   // "GGUF"
    put<uint32_t>(b, 3);
    put<uint64_t>(b, ts.size());
    put<uint64_t>(b, m.has_alpha ? 4 : 3);
    put_kv_str(b, "general.type", m.type);
    put_kv_str(b, "adapter.type", m.adapter_type);
    put_kv_str(b, "general.architecture", m.arch);
    if (m.has_alpha) {
        put_str(b, "adapter.lora.alpha");
        put<uint32_t>(b, 6);   // f32
        put<float>(b, m.alpha);
    }
    uint64_t off = 0;
    for (const Tensor& t : ts) {
        put_str(b, t.name);
        put<uint32_t>(b, (uint32_t) t.ne.size());
        for (uint64_t d : t.ne) put<uint64_t>(b, d);
        put<uint32_t>(b, 0);   // F32
        put<uint64_t>(b, off);
        off += padded32(t.data.size() * sizeof(float));
    }
    b.resize((b.size() + 31) / 32 * 32, 0);
    for (const Tensor& t : ts) {
        const size_t start = b.size();
        const size_t bytes = t.data.size() * sizeof(float);
        b.resize(start + padded32(bytes), 0);
        std::memcpy(b.data() + start, t.data.data(), bytes);
    }
    const auto path = std::filesystem::temp_directory_path() / ("strata_lora_test_" + tag + ".gguf");
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
    return path;
}

std::vector<float> filled(size_t n, float v) { return std::vector<float>(n, v); }

// rank 1: attn_q on full-attention layer 3 (in 2560, out 12288) and ssm_out on GDN layer 0 (in 6144, out 2560)
std::vector<Tensor> valid_set() {
    return {
        {"blk.0.ssm_out.weight.lora_a", {6144, 1}, filled(6144, 0.25f)},
        {"blk.0.ssm_out.weight.lora_b", {1, 2560}, filled(2560, 0.5f)},
        {"blk.3.attn_q.weight.lora_a", {2560, 1}, filled(2560, 0.25f)},
        {"blk.3.attn_q.weight.lora_b", {1, 12288}, filled(12288, 0.5f)},
    };
}

// Loads `path` and expects a refusal whose line contains `needle`.  Removes the file.
void expect_refused(const char* what, const std::filesystem::path& path, const char* needle) {
    lora::Adapter ad;
    std::string err;
    const bool ok = lora::load_adapter(path.string(), core::kCompiledGeometry, ad, err);
    const bool hit = !ok && err.find(needle) != std::string::npos;
    if (!hit) std::printf("    got: %s\n", ok ? "loaded" : err.c_str());
    check(hit, what);
    std::filesystem::remove(path);
}

// valid_set() plus one extra tensor pair or single tensor
std::vector<Tensor> with(std::vector<Tensor> base, std::vector<Tensor> extra) {
    for (Tensor& t : extra) base.push_back(std::move(t));
    return base;
}
}  // namespace

int main() {
    std::printf("lora_adapter_test\n");

    std::string why;
    check(lora::selftest_reference(why), "reference apply, scale, f16/bf16 decoding (synthetic values)");
    if (!why.empty()) std::printf("    %s\n", why.c_str());

    {
        const auto path = write_adapter("valid", Meta{}, valid_set());
        lora::Adapter ad;
        std::string err;
        const bool ok = lora::load_adapter(path.string(), core::kCompiledGeometry, ad, err);
        if (!ok) std::printf("    %s\n", err.c_str());
        check(ok && ad.pairs.size() == 2, "valid rank-1 adapter: 2 projections load");
        check(ok && ad.alpha == 4.0f, "valid adapter: adapter.lora.alpha read as 4");
        bool dims_ok = false;
        bool scale_ok = false;
        if (ok) {
            for (const lora::Pair& p : ad.pairs) {
                if (p.base == "blk.3.attn_q.weight") dims_ok = p.in == 2560 && p.out == 12288 && p.rank == 1 && p.a.size() == 2560 && p.b.size() == 12288;
                if (p.base == "blk.3.attn_q.weight") scale_ok = lora::lora_scale(ad, p, 1.0f) == 4.0f && lora::lora_scale(ad, p, 0.5f) == 2.0f;
            }
        }
        check(dims_ok, "valid adapter: attn_q pair holds [2560, 1] and [1, 12288] as read");
        check(scale_ok, "valid adapter: scale = adapter_scale * alpha / rank (4 at rank 1)");
        std::filesystem::remove(path);
    }

    {
        Meta m;
        m.arch = "qwen35moe";
        expect_refused("refused: another base model (qwen35moe)", write_adapter("arch", m, valid_set()), "another base model");
    }
    {
        Meta m;
        m.type = "model";
        expect_refused("refused: general.type is not adapter", write_adapter("type", m, valid_set()), "general.type");
    }
    {
        Meta m;
        m.adapter_type = "loha";
        expect_refused("refused: adapter.type is not lora", write_adapter("atype", m, valid_set()), "adapter.type");
    }
    {
        Meta m;
        m.has_alpha = false;
        expect_refused("refused: adapter.lora.alpha missing", write_adapter("noalpha", m, valid_set()), "adapter.lora.alpha");
    }
    {
        Meta m;
        m.alpha = 0.0f;
        expect_refused("refused: alpha 0", write_adapter("alpha0", m, valid_set()), "above 0");
    }
    {
        const std::vector<Tensor> ts = with(valid_set(), {
            {"blk.0.ffn_gate_inp.weight.lora_a", {2560, 1}, filled(2560, 0.1f)},
            {"blk.0.ffn_gate_inp.weight.lora_b", {1, 512}, filled(512, 0.1f)},
        });
        expect_refused("refused: router (ffn_gate_inp)", write_adapter("router", Meta{}, ts), "the router");
    }
    {
        const std::vector<Tensor> ts = with(valid_set(), {
            {"blk.0.ffn_down_exps.weight.lora_a", {640, 1}, filled(640, 0.1f)},
            {"blk.0.ffn_down_exps.weight.lora_b", {1, 2560}, filled(2560, 0.1f)},
        });
        expect_refused("refused: a routed expert (ffn_down_exps)", write_adapter("exps", Meta{}, ts), "per expert");
    }
    {
        const std::vector<Tensor> ts = with(valid_set(), {
            {"token_embd.weight.lora_a", {2560, 1}, filled(2560, 0.1f)},
            {"token_embd.weight.lora_b", {1, 248320}, filled(248320, 0.1f)},
        });
        expect_refused("refused: the embedding (token_embd)", write_adapter("embd", Meta{}, ts), "embedding");
    }
    {
        const std::vector<Tensor> ts = with(valid_set(), {
            {"blk.0.foo.weight.lora_a", {2560, 1}, filled(2560, 0.1f)},
            {"blk.0.foo.weight.lora_b", {1, 2560}, filled(2560, 0.1f)},
        });
        expect_refused("refused: a tensor that is not a projection of this model", write_adapter("unknown", Meta{}, ts),
                       "not a dense projection");
    }
    {
        const std::vector<Tensor> ts = {
            {"blk.3.attn_q.weight.lora_a", {2560, 2}, filled(5120, 0.1f)},
            {"blk.3.attn_q.weight.lora_b", {1, 12288}, filled(12288, 0.1f)},
        };
        expect_refused("refused: lora_a rank 2 against lora_b rank 1", write_adapter("rankmix", Meta{}, ts), "does not fit");
    }
    {
        const std::vector<Tensor> ts = {
            {"blk.3.attn_q.weight.lora_a", {2560, 65}, filled(2560 * 65, 0.1f)},
            {"blk.3.attn_q.weight.lora_b", {65, 12288}, filled(65 * 12288, 0.1f)},
        };
        expect_refused("refused: rank 65 (above the limit of 64)", write_adapter("rank65", Meta{}, ts), "outside 1..64");
    }
    {
        const std::vector<Tensor> ts = {
            {"blk.3.attn_q.weight.lora_a", {2560, 1}, filled(2560, 0.1f)},
        };
        expect_refused("refused: lora_a without lora_b", write_adapter("lonea", Meta{}, ts), "without lora_b");
    }
    {
        std::vector<Tensor> ts = valid_set();
        ts[2].data[5] = std::nanf("");
        expect_refused("refused: a NaN value in the adapter", write_adapter("nan", Meta{}, ts), "non-finite");
    }
    {
        const std::vector<Tensor> ts = {
            {"blk.3.attn_q.weight.lora_a", {2560, 1}, filled(2560, 0.1f)},
            {"blk.3.attn_q.weight.lora_b", {1, 12287}, filled(12287, 0.1f)},
        };
        expect_refused("refused: lora_b width 12287 against the model's 12288", write_adapter("outw", Meta{}, ts), "does not fit");
    }

    std::printf(g_fail ? "lora_adapter_test: FAIL (%d)\n" : "lora_adapter_test: PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
