// STRATA_ROUTER_DELTA (opt-in): a side file of rank-1 terms for the routers' matrices, W'[e][j] = W[e][j] + alpha * b[e] * w[j]
// per layer, so that logit'_e = logit_e + alpha * b_e * (w . x).  The model's own files are never written: the side file is
// read once at start and applied in memory to the bf16 router arena (weights.cpp, WeightTable::apply_router_delta), which is
// the one copy every router consumer reads.  This header is CUDA-free (parse, check, bf16 helpers only).
//
// File layout (all little-endian; tools/qdh/router_delta.py writes and reads it):
//   bytes 0..3    magic "RDL1"
//   u32           version (1)
//   u64           model identity, as the engine prints it (INFO model_identity=0x...)
//   u32           n_layers, n_expert, n_embd      (the model's shape; checked against the loaded model)
//   u32           n_present                       (layer records that follow)
//   n_present x:  u32 layer, f32 alpha, f32 b[n_expert], f32 w[n_embd]
// A layer not listed is untouched. A listed layer with alpha == 0 is skipped entirely.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace strata::core {

struct RouterDeltaLayer {
    int64_t layer = 0;
    float alpha = 0.f;
    std::vector<float> b;   ///< n_expert values: the per-expert weight of the term
    std::vector<float> w;   ///< n_embd values: the direction the router input is projected on
};

struct RouterDelta {
    uint64_t identity = 0;
    int64_t n_layers = 0, n_expert = 0, n_embd = 0;
    std::vector<RouterDeltaLayer> layers;   ///< the present layers only, in file order
    uint64_t digest = 0;                    ///< FNV-1a 64 of the whole file (set by the loader; folded into the session identity)
    float max_abs_alpha() const {
        float m = 0.f;
        for (const RouterDeltaLayer& L : layers) m = std::fmax(m, std::fabs(L.alpha));
        return m;
    }
};

// Parse the bytes of a side file.  Refuses (returns false, `why` set) on a bad magic or version, a size that does not
// match its own header, a layer outside [0, n_layers), a layer listed twice, or a non-finite value.  It does NOT compare
// the identity or the shape with the loaded model: that is router_delta_check.
inline bool router_delta_parse(const uint8_t* p, size_t n, RouterDelta& out, std::string& why) {
    auto u32 = [&](size_t at) { uint32_t v; std::memcpy(&v, p + at, 4); return v; };
    auto f32 = [&](size_t at) { float v; std::memcpy(&v, p + at, 4); return v; };
    const size_t head = 4 + 4 + 8 + 4 + 4 + 4 + 4;
    if (n < head) { why = "the file is shorter than its header"; return false; }
    if (std::memcmp(p, "RDL1", 4) != 0) { why = "not a router delta file (bad magic)"; return false; }
    if (u32(4) != 1) { why = "router delta version " + std::to_string(u32(4)) + " is not 1"; return false; }
    uint64_t ident;
    std::memcpy(&ident, p + 8, 8);
    const uint32_t nl = u32(16), ne = u32(20), nd = u32(24), np = u32(28);
    if (nl == 0 || ne == 0 || nd == 0) { why = "router delta header has a zero shape"; return false; }
    const size_t rec = 4 + 4 + 4 * (size_t) ne + 4 * (size_t) nd;
    if (n != head + (size_t) np * rec) {
        why = "router delta size " + std::to_string(n) + " B does not match its header (" + std::to_string(np) + " layers)";
        return false;
    }
    out = RouterDelta{};
    out.identity = ident;
    out.n_layers = nl;
    out.n_expert = ne;
    out.n_embd = nd;
    std::set<int64_t> seen;
    size_t at = head;
    for (uint32_t i = 0; i < np; ++i, at += rec) {
        RouterDeltaLayer L;
        L.layer = u32(at);
        L.alpha = f32(at + 4);
        if (L.layer >= nl) { why = "router delta layer " + std::to_string(L.layer) + " is outside " + std::to_string(nl); return false; }
        if (!seen.insert(L.layer).second) { why = "router delta lists layer " + std::to_string(L.layer) + " twice"; return false; }
        if (!std::isfinite(L.alpha)) { why = "router delta alpha of layer " + std::to_string(L.layer) + " is not finite"; return false; }
        L.b.resize(ne);
        L.w.resize(nd);
        for (uint32_t e = 0; e < ne; ++e) L.b[e] = f32(at + 8 + 4 * (size_t) e);
        for (uint32_t j = 0; j < nd; ++j) L.w[j] = f32(at + 8 + 4 * (size_t) ne + 4 * (size_t) j);
        for (float v : L.b) if (!std::isfinite(v)) { why = "router delta b of layer " + std::to_string(L.layer) + " is not finite"; return false; }
        for (float v : L.w) if (!std::isfinite(v)) { why = "router delta w of layer " + std::to_string(L.layer) + " is not finite"; return false; }
        out.layers.push_back(std::move(L));
    }
    return true;
}

// The identity and the shape of the loaded model against the file's header.  Any mismatch refuses the whole file.
inline bool router_delta_check(const RouterDelta& d, uint64_t identity, int64_t n_layers, int64_t n_expert, int64_t n_embd,
                               std::string& why) {
    if (identity == 0) { why = "the model identity is unknown"; return false; }
    if (d.identity != identity) {
        char buf[160];
        std::snprintf(buf, sizeof buf, "the file is for model identity 0x%016llx, this model is 0x%016llx",
                      (unsigned long long) d.identity, (unsigned long long) identity);
        why = buf;
        return false;
    }
    if (d.n_layers != n_layers || d.n_expert != n_expert || d.n_embd != n_embd) {
        why = "the file's shape " + std::to_string(d.n_layers) + " x " + std::to_string(d.n_expert) + " x " +
              std::to_string(d.n_embd) + " is not the model's " + std::to_string(n_layers) + " x " + std::to_string(n_expert) +
              " x " + std::to_string(n_embd);
        return false;
    }
    return true;
}

// Read a side file from disk (implemented in weights.cpp, which has the engine's FNV-1a for `digest`).  Refuses an unreadable file.
bool router_delta_read_file(const std::string& path, RouterDelta& out, std::string& why);

// bf16 <-> f32.  bf16 -> f32 is exact.  f32 -> bf16 is round-to-nearest-even (the rounding the engine's own bf16 uses);
// NaN stays a NaN.  The rounding is the whole story of this feature: see docs/qdh-proposals/router_delta_notes.md.
inline float router_delta_bf16_to_f32(uint16_t h) {
    const uint32_t v = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &v, 4);
    return f;
}

inline uint16_t router_delta_f32_to_bf16(float f) {
    uint32_t v;
    std::memcpy(&v, &f, 4);
    if ((v & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((v >> 16) | 0x0040u);   // NaN: keep it a NaN
    const uint32_t lsb = (v >> 16) & 1u;
    v += 0x7fffu + lsb;
    return (uint16_t) (v >> 16);
}

}  // namespace strata::core
