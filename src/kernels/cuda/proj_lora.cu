// src/kernels/cuda/proj_lora.cu - run-time apply of user LoRA adapters (--lora), keyed by (layer, target), no pass.
// The apply itself is loop_adapter.cu's lora_apply_f32 / lora_apply_f16 (the loop adapter's kernels and cuBLAS path), so a
// user pair and a loop pair run the same launches.  See include/strata/kernels/proj_lora.hpp.
#include "strata/kernels/proj_lora.hpp"

#include "strata/artifact/lora_adapter.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace strata::kernels {

namespace {

constexpr int kProjCount = (int) LoopTarget::kCount;
constexpr int kProjMaxRank = (int) strata::lora::kMaxRank;   // 64: the scratch is sized by it

struct ProjRegistry {
    bool active = false;                        // at least one pair is loaded
    int64_t n_layers = 0;
    int f16_max_in = 0;                         // the widest input among the loaded pairs (the f16 scratch)
    std::vector<std::vector<LoopLoraPair>> tab; // [layer * kProjCount + target]: the pairs, in load order
    std::vector<void*> blocks;                  // one device block per adapter (its A and B_eff)
    cublasHandle_t blas = nullptr;              // null: the custom kernels only
    float* tmp[kProjLoraSlots] = {nullptr, nullptr, nullptr};      // [kLoraChunkTok, kProjMaxRank] per slot
    float* f16_tmp[kProjLoraSlots] = {nullptr, nullptr, nullptr};  // [kLoraChunkTok, f16_max_in] per slot
};

ProjRegistry& reg() {
    static ProjRegistry r;
    return r;
}

void release(ProjRegistry& r) {
    for (void* b : r.blocks) cudaFree(b);
    r.blocks.clear();
    for (int s = 0; s < kProjLoraSlots; ++s) {
        if (r.tmp[s] != nullptr) cudaFree(r.tmp[s]);
        if (r.f16_tmp[s] != nullptr) cudaFree(r.f16_tmp[s]);
        r.tmp[s] = nullptr;
        r.f16_tmp[s] = nullptr;
    }
    if (r.blas != nullptr) cublasDestroy(r.blas);
    r.blas = nullptr;
    r.tab.clear();
    r.active = false;
    r.n_layers = 0;
    r.f16_max_in = 0;
}

const std::vector<LoopLoraPair>* slot_of(int64_t layer, LoopTarget target) {
    const ProjRegistry& r = reg();
    if (!r.active || layer < 0 || layer >= r.n_layers) return nullptr;
    const int ti = (int) target;
    if (ti < 0 || ti >= kProjCount) return nullptr;
    const std::vector<LoopLoraPair>& v = r.tab[(size_t) layer * (size_t) kProjCount + (size_t) ti];
    return v.empty() ? nullptr : &v;
}

bool finite_all(const std::vector<float>& v) {
    for (const float x : v)
        if (!std::isfinite(x)) return false;
    return true;
}

}  // namespace

bool proj_lora_target_of(const std::string& base, int64_t& layer, LoopTarget& target) {
    // "blk.<L>.<ggml>.weight"
    if (base.compare(0, 4, "blk.") != 0) return false;
    const size_t dot = base.find('.', 4);
    if (dot == std::string::npos || dot == 4) return false;
    for (size_t i = 4; i < dot; ++i)
        if (base[i] < '0' || base[i] > '9') return false;
    const std::string ggml = base.substr(dot + 1);
    if (ggml.size() <= 7 || ggml.compare(ggml.size() - 7, 7, ".weight") != 0) return false;
    const std::string name = ggml.substr(0, ggml.size() - 7);
    struct Row { const char* ggml; LoopTarget t; };
    static const Row rows[] = {
        {"attn_qkv", LoopTarget::kGdnQkv},       {"attn_gate", LoopTarget::kGdnZ},
        {"ssm_alpha", LoopTarget::kGdnA},        {"ssm_beta", LoopTarget::kGdnB},
        {"ssm_out", LoopTarget::kGdnOut},        {"attn_q", LoopTarget::kQsaQ},
        {"attn_k", LoopTarget::kQsaK},           {"attn_v", LoopTarget::kQsaV},
        {"attn_output", LoopTarget::kQsaO},      {"ffn_gate_shexp", LoopTarget::kShGate},
        {"ffn_up_shexp", LoopTarget::kShUp},     {"ffn_down_shexp", LoopTarget::kShDown},
    };
    for (const Row& row : rows) {
        if (name == row.ggml) {
            layer = std::stoll(base.substr(4, dot - 4));
            target = row.t;
            return true;
        }
    }
    return false;   // the router (ffn_gate_inp), the experts, the embedding and the head: not user targets
}

bool proj_lora_load(const std::vector<ProjLoraSource>& sources, int64_t n_layers, std::vector<ProjLoraReport>& report,
                    std::string& err) {
    report.clear();
    ProjRegistry& r = reg();
    release(r);
    if (sources.empty()) return true;
    if (n_layers <= 0) {
        err = "proj_lora: the model has no layers";
        return false;
    }

    // ---- check everything before the first allocation: a refused load leaves nothing behind
    struct Item { int64_t layer; LoopTarget t; const strata::lora::Pair* pair; float scale; size_t src; };
    std::vector<Item> items;
    for (size_t si = 0; si < sources.size(); ++si) {
        const ProjLoraSource& src = sources[si];
        if (src.adapter == nullptr) {
            err = src.label + ": no adapter data";
            return false;
        }
        if (src.adapter->pairs.empty()) {
            err = src.label + ": the adapter has no projections";
            return false;
        }
        for (const strata::lora::Pair& p : src.adapter->pairs) {
            int64_t layer = -1;
            LoopTarget t = LoopTarget::kGdnQkv;
            if (!proj_lora_target_of(p.base, layer, t)) {
                err = src.label + ": " + p.base + " is not a projection a user adapter can take";
                return false;
            }
            if (layer >= n_layers) {
                err = src.label + ": " + p.base + " is past the model's " + std::to_string((long long) n_layers) + " layers";
                return false;
            }
            if (p.rank < 1 || p.rank > kProjMaxRank || p.in <= 0 || p.out <= 0) {
                err = src.label + ": " + p.base + " has a bad shape (rank " + std::to_string((long long) p.rank) + ")";
                return false;
            }
            if ((int64_t) p.a.size() != p.rank * p.in || (int64_t) p.b.size() != p.out * p.rank) {
                err = src.label + ": " + p.base + " has tensors that do not match its shape";
                return false;
            }
            if (!finite_all(p.a) || !finite_all(p.b)) {
                err = src.label + ": " + p.base + " holds a non-finite value";
                return false;
            }
            items.push_back({layer, t, &p, strata::lora::lora_scale(*src.adapter, p, src.scale), si});
        }
    }

    // ---- allocate: one device block per adapter (its A and B_eff, scale folded into B), then upload
    r.n_layers = n_layers;
    r.tab.assign((size_t) n_layers * (size_t) kProjCount, {});
    for (size_t si = 0; si < sources.size(); ++si) {
        size_t bytes = 0;
        for (const Item& it : items)
            if (it.src == si) bytes += (size_t) (it.pair->rank * it.pair->in + it.pair->out * it.pair->rank) * sizeof(float);
        if (bytes == 0) continue;
        void* block = nullptr;
        if (cudaMalloc(&block, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            release(r);
            err = sources[si].label + ": cannot allocate " + std::to_string((unsigned long long) (bytes >> 20)) +
                  " MiB on the device for the adapter";
            return false;
        }
        r.blocks.push_back(block);
        char* cur = static_cast<char*>(block);
        for (const Item& it : items) {
            if (it.src != si) continue;
            const strata::lora::Pair& p = *it.pair;
            const size_t na = (size_t) (p.rank * p.in) * sizeof(float);
            const size_t nb = (size_t) (p.out * p.rank) * sizeof(float);
            std::vector<float> beff(p.b.size());
            for (size_t i = 0; i < beff.size(); ++i) beff[i] = it.scale * p.b[i];   // scale folded into B
            if (cudaMemcpy(cur, p.a.data(), na, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(cur + na, beff.data(), nb, cudaMemcpyHostToDevice) != cudaSuccess) {
                (void) cudaGetLastError();
                release(r);
                err = sources[si].label + ": the upload to the device failed";
                return false;
            }
            LoopLoraPair lp;
            lp.a = reinterpret_cast<const float*>(cur);
            lp.b_eff = reinterpret_cast<const float*>(cur + na);
            lp.in_dim = (int) p.in;
            lp.out_dim = (int) p.out;
            lp.rank = (int) p.rank;
            r.tab[(size_t) it.layer * (size_t) kProjCount + (size_t) it.t].push_back(lp);
            r.f16_max_in = std::max(r.f16_max_in, (int) p.in);
            cur += na + nb;
        }
    }

    // ---- scratch per slot, and the cuBLAS handle (null when it cannot be made: the custom kernels run)
    for (int s = 0; s < kProjLoraSlots; ++s) {
        if (cudaMalloc((void**) &r.tmp[s], (size_t) kLoraChunkTok * kProjMaxRank * sizeof(float)) != cudaSuccess) {
            (void) cudaGetLastError();
            release(r);
            err = "proj_lora: cannot allocate the scratch on the device";
            return false;
        }
        if (cudaMalloc((void**) &r.f16_tmp[s], (size_t) kLoraChunkTok * (size_t) r.f16_max_in * sizeof(float)) != cudaSuccess) {
            (void) cudaGetLastError();
            release(r);
            err = "proj_lora: cannot allocate the FP16 scratch on the device";
            return false;
        }
    }
    if (cublasCreate(&r.blas) != CUBLAS_STATUS_SUCCESS) r.blas = nullptr;
    r.active = true;

    // ---- the report: one line per adapter
    for (size_t si = 0; si < sources.size(); ++si) {
        ProjLoraReport rep;
        rep.label = sources[si].label;
        size_t bytes = 0;
        bool first = true;
        for (const Item& it : items) {
            if (it.src != si) continue;
            rep.rank = std::max(rep.rank, it.pair->rank);   // a GGUF may mix ranks: the report gives the largest
            if (first) {
                rep.scale = it.scale;
                first = false;
            }
            rep.projections += 1;
            bytes += (size_t) (it.pair->rank * it.pair->in + it.pair->out * it.pair->rank) * sizeof(float);
        }
        rep.device_mib = (double) bytes / 1048576.0;
        report.push_back(rep);
    }
    return true;
}

void proj_lora_free() { release(reg()); }

bool proj_lora_active() { return reg().active; }

bool proj_lora_has(int64_t layer, LoopTarget target) { return slot_of(layer, target) != nullptr; }

bool proj_lora_has_any_layer(LoopTarget target) {
    const ProjRegistry& r = reg();
    if (!r.active) return false;
    for (int64_t l = 0; l < r.n_layers; ++l)
        if (slot_of(l, target) != nullptr) return true;
    return false;
}

bool proj_lora_has_gdn(int64_t layer) {
    return proj_lora_has(layer, LoopTarget::kGdnQkv) || proj_lora_has(layer, LoopTarget::kGdnZ) ||
           proj_lora_has(layer, LoopTarget::kGdnA) || proj_lora_has(layer, LoopTarget::kGdnB) ||
           proj_lora_has(layer, LoopTarget::kGdnOut);
}

bool proj_lora_has_ab(int64_t layer) {
    return proj_lora_has(layer, LoopTarget::kGdnA) || proj_lora_has(layer, LoopTarget::kGdnB);
}

bool proj_lora_has_qsa(int64_t layer) {
    return proj_lora_has(layer, LoopTarget::kQsaQ) || proj_lora_has(layer, LoopTarget::kQsaK) ||
           proj_lora_has(layer, LoopTarget::kQsaV) || proj_lora_has(layer, LoopTarget::kQsaO);
}

bool proj_lora_has_sh(int64_t layer) {
    return proj_lora_has(layer, LoopTarget::kShGate) || proj_lora_has(layer, LoopTarget::kShUp) ||
           proj_lora_has(layer, LoopTarget::kShDown);
}

void proj_lora_add(const float* x, int x_ld, float* y, int y_ld, int64_t layer, LoopTarget target, int n_tok, void* stream,
                   int slot) {
    if (n_tok <= 0) return;
    const std::vector<LoopLoraPair>* v = slot_of(layer, target);
    if (v == nullptr) return;
    const ProjRegistry& r = reg();
    const int s = std::min(std::max(slot, 0), kProjLoraSlots - 1);
    for (const LoopLoraPair& lp : *v) lora_apply_f32(lp, x, x_ld, y, y_ld, n_tok, stream, r.tmp[s], r.blas);
}

void proj_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int64_t layer, LoopTarget target, int n_tok,
                       void* stream, int slot) {
    if (n_tok <= 0) return;
    const std::vector<LoopLoraPair>* v = slot_of(layer, target);
    if (v == nullptr) return;
    const ProjRegistry& r = reg();
    const int s = std::min(std::max(slot, 0), kProjLoraSlots - 1);
    for (const LoopLoraPair& lp : *v)
        lora_apply_f16(lp, x_f16, x_ld, y, y_ld, n_tok, stream, r.tmp[s], r.blas, r.f16_tmp[s], r.f16_max_in);
}

}  // namespace strata::kernels
