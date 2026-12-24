// src/artifact/lora_adapter_test.cpp - the LoRA loader accepts a well-formed adapter and refuses everything else with
// one clear line (synthetic GGUF files written here: no model, no GPU).
//
//   0. the reference apply, the scale and the f16/bf16 decoding (lora::selftest_reference);
//   1. a valid rank-1 adapter (attn_q on full-attention layer 3, ssm_out on GDN layer 0): loads, alpha read;
//   2. refused: the wrong base model (general.architecture), a wrong general.type or adapter.type, no alpha,
//      alpha 0;
//   3. refused: the router, a routed expert, the embedding/head, an unknown tensor name;
//   4. refused: a shape that does not fit the model, a rank above 64, lora_a without lora_b, a NaN;
//   5. the PEFT folder loader: a valid folder for each geometry (Qwen4 and Qwen3.8), the scale rule (alpha / r, and
//      alpha / sqrt(r) with use_rslora), the refusals by name (DoRA, modules_to_save, the router, experts, embedding,
//      head, MTP, unknown keys and modules, rank 0, a rank that differs from r, shapes, architecture, layers past the end);
//   6. the dense reference: y + scale * B (A x) equals (W + scale * B A) x, for ranks 1, 8, 16, 64 and sizes that are
//      not multiples of 32;
//   7. the command-line spec (PATH[:SCALE]) and the adapter digest (changes with the bytes and the scale; none = empty).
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
#include <random>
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

// ---- PEFT folders: a safetensors writer (F32) and the adapter_config.json text ----

struct PTensor {
    std::string name;
    std::vector<int64_t> shape;   // torch order: A is [r, in], B is [out, r]
    std::vector<float> data;
};

// Writes a safetensors file (F32, data offsets in order, JSON header padded to 8 bytes with spaces).
void write_safetensors(const std::filesystem::path& p, const std::vector<PTensor>& ts) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
        const PTensor& t = ts[i];
        const uint64_t bytes = t.data.size() * sizeof(float);
        hdr += (i ? "," : "") + std::string("\"") + t.name + "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d) hdr += (d ? "," : "") + std::to_string((long long) t.shape[d]);
        hdr += "],\"data_offsets\":[" + std::to_string((unsigned long long) off) + "," +
               std::to_string((unsigned long long) (off + bytes)) + "]}";
        off += bytes;
    }
    hdr += "}";
    while (hdr.size() % 8 != 0) hdr += ' ';
    std::vector<char> out;
    const uint64_t hlen = hdr.size();
    out.insert(out.end(), reinterpret_cast<const char*>(&hlen), reinterpret_cast<const char*>(&hlen) + 8);
    out.insert(out.end(), hdr.begin(), hdr.end());
    for (const PTensor& t : ts) {
        const char* b = reinterpret_cast<const char*>(t.data.data());
        out.insert(out.end(), b, b + t.data.size() * sizeof(float));
    }
    std::ofstream(p, std::ios::binary).write(out.data(), (std::streamsize) out.size());
}

// A PEFT folder: adapter_config.json (`config`, the JSON object text) and adapter_model.safetensors.
std::filesystem::path write_peft(const std::string& tag, const std::string& config, const std::vector<PTensor>& ts) {
    const auto dir = std::filesystem::temp_directory_path() / ("strata_lora_peft_" + tag);
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "adapter_config.json") << config;
    write_safetensors(dir / "adapter_model.safetensors", ts);
    return dir;
}

std::string peft_config(int r, double alpha, const std::string& extra = "") {
    return "{\"r\": " + std::to_string(r) + ", \"lora_alpha\": " + std::to_string(alpha) +
           ", \"use_rslora\": false, \"use_dora\": false, \"target_modules\": [\"q_proj\", \"in_proj_qkv\"]" + extra +
           ", \"base_model_name_or_path\": \"local/synthetic\"}";
}

PTensor pt(const std::string& name, int64_t rows, int64_t cols, float v) {
    return PTensor{name, {rows, cols}, std::vector<float>((size_t) (rows * cols), v)};
}

// The PEFT keys of one projection: `prefix` = "base_model.model.model.layers.<L>.<module>".
std::vector<PTensor> peft_pair(const std::string& prefix, int64_t in, int64_t out, int64_t r, float v) {
    return {pt(prefix + ".lora_A.weight", r, in, v), pt(prefix + ".lora_B.weight", out, r, v)};
}

// The valid Qwen4 set, rank 8: q_proj on full-attention layer 3 (8192 out), in_proj_qkv / in_proj_z / in_proj_a /
// out_proj on GDN layer 0, the shared expert on layer 0.  Qwen4: n_embd 2048, 16 query heads (2 * 16 * 256 = 8192),
// GDN channels 8192, value dim 4096, 32 value heads, shared expert 512.
std::vector<PTensor> qwen4_set(int64_t r, const std::string& base = "base_model.model.model.") {
    std::vector<PTensor> ts;
    auto add = [&](std::vector<PTensor> v) { for (auto& t : v) ts.push_back(std::move(t)); };
    add(peft_pair(base + "layers.3.self_attn.q_proj", 2048, 8192, r, 0.25f));
    add(peft_pair(base + "layers.0.linear_attn.in_proj_qkv", 2048, 8192, r, 0.25f));
    add(peft_pair(base + "layers.0.linear_attn.in_proj_z", 2048, 4096, r, 0.25f));
    add(peft_pair(base + "layers.1.mlp.shared_expert.up_proj", 2048, 512, r, 0.25f));
    add(peft_pair(base + "layers.0.linear_attn.out_proj", 4096, 2048, r, 0.25f));
    add(peft_pair(base + "layers.0.mlp.shared_expert.gate_proj", 2048, 512, r, 0.25f));
    return ts;
}

// The valid Qwen3.8 (kCompiledGeometry) set: n_embd 2560, 24 query heads (12288), GDN channels 10240, value dim 6144.
std::vector<PTensor> qwen38_set(int64_t r) {
    std::vector<PTensor> ts;
    auto add = [&](std::vector<PTensor> v) { for (auto& t : v) ts.push_back(std::move(t)); };
    add(peft_pair("base_model.model.model.layers.3.self_attn.q_proj", 2560, 12288, r, 0.25f));
    add(peft_pair("base_model.model.model.layers.0.linear_attn.in_proj_qkv", 2560, 10240, r, 0.25f));
    return ts;
}

// Loads `path` (a folder or a file) against `g`; expects a refusal whose line contains `needle`.  Removes the folder.
void expect_peft_refused(const char* what, const std::filesystem::path& dir, const char* needle,
                         const core::ModelGeometry& g = core::kQwen4Geometry) {
    lora::Adapter ad;
    std::string err;
    const bool ok = lora::load_adapter_any(dir.string(), g, ad, err);
    const bool hit = !ok && err.find(needle) != std::string::npos;
    if (!hit) std::printf("    got: %s\n", ok ? "loaded" : err.c_str());
    check(hit, what);
    std::filesystem::remove_all(dir);
}

// The reference of the dense apply: y = (W + scale * B A) x, in double.
double dense_ref_row(const std::vector<double>& W, const lora::Pair& p, double scale, const std::vector<float>& x, int64_t o) {
    double acc = 0.0;
    for (int64_t i = 0; i < p.in; ++i) {
        double w = W[(size_t) (o * p.in + i)];
        double ba = 0.0;
        for (int64_t k = 0; k < p.rank; ++k) ba += (double) p.b[(size_t) (o * p.rank + k)] * (double) p.a[(size_t) (k * p.in + i)];
        acc += (w + scale * ba) * (double) x[(size_t) i];
    }
    return acc;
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
        strata::lora::Adapter ad;
        std::string err;
        const bool ok = lora::load_adapter(write_adapter("noalpha", m, valid_set()).string(), core::kCompiledGeometry, ad, err);
        check(ok && ad.alpha == 0.0f && !ad.pairs.empty() && strata::lora::lora_scale(ad, ad.pairs[0], 0.5f) == 0.5f,
              "adapter without alpha: loads, scale = the adapter scale");
    }
    {
        Meta m;
        m.alpha = -1.0f;
        expect_refused("refused: alpha below 0", write_adapter("alpha0", m, valid_set()), "0 or above");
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
            {"blk.3.attn_q.weight.lora_a", {2560, 513}, filled(2560 * 513, 0.001f)},
            {"blk.3.attn_q.weight.lora_b", {513, 12288}, filled(513 * 12288, 0.001f)},
        };
        expect_refused("refused: rank 513 (above the limit of 512)", write_adapter("rank513", Meta{}, ts), "outside 1..512");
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

    // ---- 5. PEFT folders ----
    {
        const auto dir = write_peft("q4", peft_config(8, 16.0), qwen4_set(8));
        lora::Adapter ad;
        std::string err;
        const bool ok = lora::load_adapter_any(dir.string(), core::kQwen4Geometry, ad, err);
        if (!ok) std::printf("    %s\n", err.c_str());
        check(ok && ad.pairs.size() == 6, "PEFT folder (Qwen4): six projections load (GDN qkv, z, out, the shared expert gate and up, QSA q)");
        bool dims_ok = false, scale_ok = false, bases_ok = false;
        if (ok) {
            for (const lora::Pair& p : ad.pairs) {
                if (p.base != "blk.3.attn_q.weight") continue;
                dims_ok = p.in == 2048 && p.out == 8192 && p.rank == 8 && p.a.size() == 2048 * 8 && p.b.size() == 8192 * 8;
                scale_ok = lora::lora_scale(ad, p, 1.0f) == 2.0f && lora::lora_scale(ad, p, 0.5f) == 1.0f;
            }
            int found = 0;
            for (const char* want : {"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_out.weight",
                                     "blk.1.ffn_up_shexp.weight", "blk.0.ffn_gate_shexp.weight"})
                for (const lora::Pair& p : ad.pairs) found += p.base == want;
            bases_ok = found == 5;
        }
        check(dims_ok, "PEFT (Qwen4): attn_q pair holds [8, 2048] and [8192, 8] (torch order, as read)");
        check(scale_ok, "PEFT: scale = lora_alpha / r (16 / 8 = 2), times the user scale");
        check(bases_ok, "PEFT: GDN and shared-expert names map to the GGUF base names");
        lora::Adapter one;
        check(lora::load_adapter_any((dir / "adapter_model.safetensors").string(), core::kQwen4Geometry, one, err) &&
                  one.pairs.size() == 6,
              "PEFT: the adapter_model.safetensors file itself loads (its config is read from the folder)");
        std::filesystem::remove_all(dir);
    }
    {
        const auto dir = write_peft("q4lm", peft_config(8, 16.0), qwen4_set(8, "base_model.model.model.language_model."));
        lora::Adapter ad;
        std::string err;
        check(lora::load_adapter_any(dir.string(), core::kQwen4Geometry, ad, err) && ad.pairs.size() == 6,
              "PEFT: the language_model key prefix variant loads");
        std::filesystem::remove_all(dir);
    }
    {
        const auto dir = write_peft("rs", "{\"r\": 8, \"lora_alpha\": 16, \"use_rslora\": true}", qwen4_set(8));
        lora::Adapter ad;
        std::string err;
        const bool ok = lora::load_adapter_any(dir.string(), core::kQwen4Geometry, ad, err);
        bool scale_ok = false;
        if (ok && !ad.pairs.empty()) {
            const float want = 16.0f / std::sqrt(8.0f);
            scale_ok = ad.rslora && std::fabs(lora::lora_scale(ad, ad.pairs[0], 1.0f) - want) < 1e-5f;
        }
        check(ok && scale_ok, "PEFT use_rslora: scale = lora_alpha / sqrt(r) (16 / sqrt(8))");
        std::filesystem::remove_all(dir);
    }
    {
        const auto d38 = write_peft("q38", peft_config(8, 16.0), qwen38_set(8));
        lora::Adapter ad;
        std::string err;
        check(lora::load_adapter_any(d38.string(), core::kCompiledGeometry, ad, err) && ad.pairs.size() == 2,
              "PEFT folder (Qwen3.8 geometry, 12288 query width): loads against kCompiledGeometry");
        expect_peft_refused("PEFT (Qwen3.8 shapes) refused against the Qwen4 geometry", d38, "does not fit",
                            core::kQwen4Geometry);
    }
    {
        const auto d4 = write_peft("q4geo", peft_config(8, 16.0), qwen4_set(8));
        lora::Adapter ad;
        std::string err;
        const bool refused38 = !lora::load_adapter_any(d4.string(), core::kCompiledGeometry, ad, err) &&
                               err.find("does not fit") != std::string::npos;
        check(refused38, "PEFT (Qwen4 shapes) refused against the Qwen3.8 geometry");
        std::filesystem::remove_all(d4);
    }
    {   // the GGUF loader against the Qwen3.8 shape: attn_q out 12288 fits Qwen3.8 and not Qwen4
        const auto path = write_adapter("g38", Meta{}, valid_set());
        lora::Adapter ad;
        std::string err;
        check(lora::load_adapter(path.string(), core::kCompiledGeometry, ad, err) &&
                  !lora::load_adapter(path.string(), core::kQwen4Geometry, ad, err) &&
                  err.find("does not fit") != std::string::npos,
              "GGUF: the Qwen3.8 shapes load against kCompiledGeometry and are refused against the Qwen4 geometry");
        std::filesystem::remove(path);
    }
    expect_peft_refused("PEFT refused: use_dora", write_peft("dora", "{\"r\": 8, \"lora_alpha\": 16, \"use_dora\": true}", qwen4_set(8)),
                        "DoRA");
    expect_peft_refused("PEFT refused: modules_to_save",
                        write_peft("mts", "{\"r\": 8, \"lora_alpha\": 16, \"modules_to_save\": [\"lm_head\"]}", qwen4_set(8)),
                        "modules_to_save");
    {
        auto ts = qwen4_set(8);
        for (auto& t : peft_pair("base_model.model.model.layers.0.mlp.gate", 2048, 256, 8, 0.1f)) ts.push_back(t);
        expect_peft_refused("PEFT refused: the router (mlp.gate)", write_peft("router", peft_config(8, 16.0), ts), "the router");
    }
    {
        auto ts = qwen4_set(8);
        ts.push_back(pt("base_model.model.model.layers.0.mlp.experts.gate_up_proj.lora_A.weight", 8, 2048, 0.1f));
        ts.push_back(pt("base_model.model.model.layers.0.mlp.experts.gate_up_proj.lora_B.weight", 8, 8, 0.1f));
        expect_peft_refused("PEFT refused: routed experts", write_peft("experts", peft_config(8, 16.0), ts), "per expert");
    }
    {
        auto ts = qwen4_set(8);
        for (auto& t : peft_pair("base_model.model.model.embed_tokens", 2048, 8, 8, 0.1f)) ts.push_back(t);
        expect_peft_refused("PEFT refused: embed_tokens", write_peft("embed", peft_config(8, 16.0), ts), "embedding");
    }
    {
        auto ts = qwen4_set(8);
        for (auto& t : peft_pair("base_model.model.lm_head", 2048, 8, 8, 0.1f)) ts.push_back(t);
        expect_peft_refused("PEFT refused: lm_head", write_peft("head", peft_config(8, 16.0), ts), "embedding");
    }
    {
        auto ts = qwen4_set(8);
        for (auto& t : peft_pair("base_model.model.mtp.layers.0.self_attn.q_proj", 2048, 8192, 8, 0.1f)) ts.push_back(t);
        expect_peft_refused("PEFT refused: the MTP block", write_peft("mtp", peft_config(8, 16.0), ts), "MTP");
    }
    {
        auto ts = qwen4_set(8);
        for (auto& t : peft_pair("base_model.model.model.layers.0.mlp.shared_expert_gate", 2048, 1, 8, 0.1f)) ts.push_back(t);
        expect_peft_refused("PEFT refused: a module the map does not hold (shared_expert_gate)",
                            write_peft("unmapped", peft_config(8, 16.0), ts), "not one this engine maps");
    }
    {
        auto ts = qwen4_set(8);
        ts.push_back(pt("base_model.model.model.layers.0.input_layernorm.weight", 1, 2048, 1.0f));
        expect_peft_refused("PEFT refused: a key that is not a LoRA matrix", write_peft("nonlora", peft_config(8, 16.0), ts),
                            "not a LoRA matrix");
    }
    {
        auto ts = qwen4_set(8);
        for (auto& t : peft_pair("base_model.model.model.layers.0.linear_attn.in_proj_a", 2048, 32, 8, 0.1f)) ts.push_back(t);
        const auto dir = write_peft("gdna", peft_config(8, 16.0), ts);
        lora::Adapter ad;
        std::string err;
        const bool ok = lora::load_adapter_any(dir.string(), core::kQwen4Geometry, ad, err);
        if (!ok) std::printf("    got: %s\n", err.c_str());
        bool named = false;
        for (const auto& p : ad.pairs) named = named || p.base == "blk.0.ssm_alpha.weight";
        check(ok && named, "PEFT: GDN in_proj_a loads as ssm_alpha");
        std::filesystem::remove_all(dir);
    }
    {   // a real adapter (AtomicChat/Qwen4-35B-A3B-Pi-LoRA) gives target_modules as a regex string: it is not interpreted, the tensor keys decide
        const auto dir = write_peft("tstr",
                                    "{\"r\": 8, \"lora_alpha\": 16, \"target_modules\": \".*layers\\\\.3\\\\.self_attn\\\\.(q_proj|v_proj)$\"}",
                                    qwen4_set(8));
        lora::Adapter ad;
        std::string err;
        const bool ok = lora::load_adapter_any(dir.string(), core::kQwen4Geometry, ad, err);
        if (!ok) std::printf("    got: %s\n", err.c_str());
        check(ok && ad.pairs.size() == 6, "PEFT: target_modules as a pattern string loads (the tensor keys decide)");
        std::filesystem::remove_all(dir);
    }
    {   // llama.cpp's fused names: qkv rows then gate rows, beta rows then alpha rows, both halves at the fused rank
        const auto& g = core::kQwen4Geometry;
        const uint64_t N = g.n_embd, C = g.ssm_conv_channels, V = g.ssm_value_dim, H = g.ssm_v_heads;
        auto ramp = [](uint64_t rank, uint64_t out) {          // lora_b: every row holds its own output index
            std::vector<float> v(rank * out);
            for (uint64_t o = 0; o < out; ++o)
                for (uint64_t k = 0; k < rank; ++k) v[o * rank + k] = (float) o;
            return v;
        };
        const std::vector<Tensor> ts = {
            {"blk.0.attn_qkv_gate.weight.lora_a", {N, 2}, filled(N * 2, 0.5f)},
            {"blk.0.attn_qkv_gate.weight.lora_b", {2, C + V}, ramp(2, C + V)},
            {"blk.0.ssm_beta_alpha.weight.lora_a", {N, 2}, filled(N * 2, 0.5f)},
            {"blk.0.ssm_beta_alpha.weight.lora_b", {2, 2 * H}, ramp(2, 2 * H)},
        };
        const auto path = write_adapter("fused", Meta{}, ts);
        lora::Adapter ad;
        std::string err;
        const bool ok = lora::load_adapter(path.string(), g, ad, err);
        if (!ok) std::printf("    got: %s\n", err.c_str());
        auto is = [&](const char* base, uint64_t out, uint64_t first_row) {
            for (const auto& p : ad.pairs)
                if (p.base == std::string("blk.0.") + base + ".weight")
                    return (uint64_t) p.out == out && p.rank == 2 && p.a.size() == N * 2 && p.b.size() == out * 2 &&
                           p.b.front() == (float) first_row && p.b.back() == (float) (first_row + out - 1);
            return false;
        };
        check(ok && ad.pairs.size() == 4 && is("attn_qkv", C, 0) && is("attn_gate", V, C) && is("ssm_beta", H, 0) && is("ssm_alpha", H, H),
              "GGUF: the fused GDN names split into their two projections, the right rows each");
        std::filesystem::remove(path);
    }
    expect_peft_refused("PEFT refused: target_modules names the router (gate)",
                        write_peft("tgate", "{\"r\": 8, \"lora_alpha\": 16, \"target_modules\": [\"gate\"]}", qwen4_set(8)),
                        "the router");
    expect_peft_refused("PEFT refused: lora_alpha missing", write_peft("noalpha", "{\"r\": 8}", qwen4_set(8)), "lora_alpha");
    expect_peft_refused("PEFT refused: r = 0 in adapter_config.json", write_peft("r0", "{\"r\": 0, \"lora_alpha\": 16}", qwen4_set(8)),
                        "outside 1..512");
    {
        std::vector<PTensor> ts = {pt("base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight", 0, 2048, 0.0f),
                                   pt("base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight", 8192, 0, 0.0f)};
        expect_peft_refused("PEFT refused: rank 0 in the tensors", write_peft("rank0", peft_config(8, 16.0), ts), "outside 1..512");
    }
    expect_peft_refused("PEFT refused: the tensors' rank differs from r",
                        write_peft("rmis", peft_config(4, 16.0), qwen4_set(8)), "says r = 4");
    {
        auto ts = qwen4_set(8);
        ts[0] = pt("base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight", 8, 2049, 0.1f);
        expect_peft_refused("PEFT refused: a shape that does not fit (in 2049)", write_peft("shape", peft_config(8, 16.0), ts),
                            "does not fit");
    }
    {
        std::vector<PTensor> ts = peft_pair("base_model.model.model.layers.0.self_attn.q_proj", 2048, 8192, 8, 0.1f);
        expect_peft_refused("PEFT refused: architecture (self_attn on GDN layer 0)", write_peft("arch1", peft_config(8, 16.0), ts),
                            "architecture mismatch");
    }
    {
        std::vector<PTensor> ts = peft_pair("base_model.model.model.layers.3.linear_attn.in_proj_qkv", 2048, 8192, 8, 0.1f);
        expect_peft_refused("PEFT refused: architecture (linear_attn on full-attention layer 3)",
                            write_peft("arch2", peft_config(8, 16.0), ts), "architecture mismatch");
    }
    {
        std::vector<PTensor> ts = peft_pair("base_model.model.model.layers.40.self_attn.q_proj", 2048, 8192, 8, 0.1f);
        expect_peft_refused("PEFT refused: a layer past the model's 40 layers", write_peft("past", peft_config(8, 16.0), ts),
                            "past this model's");
    }
    {
        std::vector<PTensor> ts = {pt("base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight", 8192, 8, 0.1f)};
        expect_peft_refused("PEFT refused: lora_B without lora_A", write_peft("loneb", peft_config(8, 16.0), ts), "without lora_a");
    }
    {
        const auto dir = write_peft("dig", peft_config(8, 16.0), qwen4_set(8));
        std::string hex;
        std::string err;
        const bool ok = lora::adapter_digest({{dir.string(), 1.0f}}, hex, err);
        check(ok && hex.size() == 16, "PEFT folder: the digest covers its config and weights (16 hex digits)");
        std::filesystem::remove_all(dir);
    }

    // ---- 6. the dense reference, ranks 1, 8, 16, 64 and sizes that are not multiples of 32 ----
    {
        bool all = true;
        std::mt19937 rng(20251217u);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        for (const int64_t rank : {1, 8, 16, 64}) {
            for (const auto& shape : std::vector<std::pair<int64_t, int64_t>>{{37, 45}, {70, 33}}) {
                const int64_t in = shape.first, out = shape.second;
                lora::Pair p;
                p.base = "synthetic";
                p.in = in;
                p.out = out;
                p.rank = rank;
                p.a.resize((size_t) (rank * in));
                p.b.resize((size_t) (out * rank));
                for (float& v : p.a) v = u(rng);
                for (float& v : p.b) v = u(rng);
                std::vector<double> W((size_t) (in * out));
                for (double& w : W) w = u(rng);
                std::vector<float> x((size_t) in);
                for (float& v : x) v = u(rng);
                const float scale = 0.75f;
                std::vector<float> y((size_t) out, 0.0f);
                for (int64_t o = 0; o < out; ++o)
                    for (int64_t i = 0; i < in; ++i) y[(size_t) o] += (float) W[(size_t) (o * in + i)] * x[(size_t) i];
                lora::add_lora_reference(p, scale, x.data(), y.data());
                for (int64_t o = 0; o < out; ++o) {
                    const double want = dense_ref_row(W, p, scale, x, o);
                    if (std::fabs((double) y[(size_t) o] - want) > 1e-4 * (1.0 + std::fabs(want))) all = false;
                }
            }
        }
        check(all, "low-rank apply = dense (W + scale B A) x: ranks 1, 8, 16, 64; in/out 37x45, 70x33");
    }

    // ---- 7. the command-line spec and the adapter digest ----
    {
        lora::AdapterSpec s;
        bool ok = lora::parse_lora_spec("a.gguf", s) && s.path == "a.gguf" && s.scale == 1.0f;
        ok = ok && lora::parse_lora_spec("a.gguf:0.5", s) && s.path == "a.gguf" && s.scale == 0.5f;
        ok = ok && lora::parse_lora_spec("C:\\adapters\\x.gguf", s) && s.path == "C:\\adapters\\x.gguf" && s.scale == 1.0f;
        ok = ok && lora::parse_lora_spec("C:\\adapters\\x.gguf:2.5", s) && s.path == "C:\\adapters\\x.gguf" && s.scale == 2.5f;
        ok = ok && lora::parse_lora_spec("a:b:1.5", s) && s.path == "a:b" && s.scale == 1.5f;
        ok = ok && lora::parse_lora_spec("a:nan", s) && s.path == "a:nan" && s.scale == 1.0f;
        ok = ok && lora::parse_lora_spec("a:", s) && s.path == "a:" && s.scale == 1.0f;
        ok = ok && lora::parse_lora_spec("a: 2", s) && s.path == "a: 2" && s.scale == 1.0f;
        ok = ok && lora::parse_lora_spec("a:1e-3", s) && s.path == "a" && std::fabs(s.scale - 0.001f) < 1e-9f;
        ok = ok && !lora::parse_lora_spec("", s);
        check(ok, "--lora PATH[:SCALE]: split on the last ':' only for a number; Windows drive paths stay whole");

        const auto p1 = write_adapter("dig1", Meta{}, valid_set());
        std::string h1, h2, h3, h4, h0, err;
        const bool none = lora::adapter_digest({}, h0, err) && h0.empty();
        const bool a = lora::adapter_digest({{p1.string(), 1.0f}}, h1, err) && h1.size() == 16;
        const bool again = lora::adapter_digest({{p1.string(), 1.0f}}, h2, err) && h2 == h1;
        const bool scaled = lora::adapter_digest({{p1.string(), 0.5f}}, h3, err) && h3 != h1;
        std::vector<Tensor> changed = valid_set();
        changed[0].data = filled(6144, 0.125f);
        const auto p2 = write_adapter("dig1", Meta{}, changed);   // the same path, other bytes
        const bool bytes = lora::adapter_digest({{p2.string(), 1.0f}}, h4, err) && h4 != h1;
        check(none && a && again && scaled && bytes,
              "adapter digest: none = empty; same bytes and scale = same id; a new scale or new bytes = new id");
        std::filesystem::remove(p2);
    }

    std::printf(g_fail ? "lora_adapter_test: FAIL (%d)\n" : "lora_adapter_test: PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
