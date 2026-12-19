// Strata. src/dsv41/ds4_standin_pool.hpp - DS4_STANDIN_LEARN's pooled estimates (host logic, no CUDA).
//
// Port of the Qwen engine's include/strata/core/standin_pool.hpp (commit 4e0b5d18d).  A pair (layer, true expert e, stand-in s) keeps decayed
// least-squares sums over its samples (num = y_s.y_e, den = y_s.y_s, ee = y_e.y_e).  The same sums are kept per group: (layer, e) and per
// layer.  A pair's estimate adds a prior from its parent group: the expert group when it has >= kReady samples, else the layer group, else no
// prior.  The prior is the parent's mean sums (its sums over its decayed weight w) times K*K/(K+n) pseudo-samples (n: the pair's own count),
// so a pair with a few samples borrows from its expert / layer and fades to its own sums as they grow.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>

namespace strata::ds4::pool {

constexpr int kReady = 32;          // samples a pair (or a group) needs before its estimate is used (= kLearnReady)
constexpr double kShrinkK = 16.0;   // the prior's pseudo-samples at n = 0
constexpr double kDecay = 0.98;     // every sum decays by this per sample (the learner's)

// A group's decayed sums.  w is the decayed sample weight (the mean is the sums over w); n the raw sample count.
struct Sums {
    double num = 0.0, den = 0.0, ee = 0.0, w = 0.0;
    int64_t n = 0;
};

inline uint64_t expert_key(int64_t l, int64_t e) { return ((uint64_t) l << 20) | (uint64_t) e; }

// One sample into a group (the same decay as a pair's sums).
inline void add_sample(Sums& g, double sxy, double sxx, double syy) {
    g.num = kDecay * g.num + sxy;
    g.den = kDecay * g.den + sxx;
    g.ee = kDecay * g.ee + syy;
    g.w = kDecay * g.w + 1.0;
    ++g.n;
}

// The decayed weight of n unit samples: what a pair (or a rebuilt group) holds for its count.
inline double decayed_weight(int64_t n) { return (1.0 - std::pow(kDecay, (double) n)) / (1.0 - kDecay); }

struct Est {
    bool ready = false;    // usable: the parent group exists, or the pair's own count reached kReady (and ee > 0)
    bool pooled = false;   // the estimate took a parent's prior
    double c = 1.0;        // the measured least-squares scale num / den (>= 0: a mixture weight cannot be negative)
    double err = 0.0;      // sqrt((ee - 2 c num + c^2 den) / ee) over the shrunk sums
};

// The pair's estimate from its own sums (num, den, ee, n samples).  expert: the (layer, e) group, layer: the layer group (either may be null).
inline Est estimate(double pnum, double pden, double pee, int pn, const Sums* expert, const Sums* layer) {
    Est r;
    const Sums* par = nullptr;
    if (expert != nullptr && expert->n >= kReady) par = expert;
    else if (layer != nullptr && layer->n >= kReady) par = layer;
    double num = pnum, den = pden, ee = pee;
    if (par != nullptr && par->w > 0.0) {
        const double prior = kShrinkK * kShrinkK / (kShrinkK + (double) pn);
        num += prior * par->num / par->w;
        den += prior * par->den / par->w;
        ee += prior * par->ee / par->w;
        r.pooled = true;
    }
    r.ready = (r.pooled || pn >= kReady) && ee > 0.0 && std::isfinite(ee);
    r.c = std::max(0.0, num / std::max(den, 1e-30));
    if (ee > 0.0) {
        double e2 = (ee - 2.0 * r.c * num + r.c * r.c * den) / ee;
        if (!(e2 > 0.0)) e2 = 0.0;
        r.err = std::sqrt(e2);
    }
    return r;
}

// The groups from the pairs (each pair's sums go to its (layer, e) group and its layer); replaces the groups.  Pairs: any map whose
// values have num, den, ee, n and whose keys are layer << 40 | e << 20 | s.
template <class Map, class LayerVec>
inline void rebuild_groups(const Map& pairs, LayerVec& layer_g, std::unordered_map<uint64_t, Sums>& exp_g) {
    for (auto& g : layer_g) g = Sums{};
    exp_g.clear();
    const int64_t nl = (int64_t) layer_g.size();
    for (const auto& kv : pairs) {
        const int64_t l = (int64_t) (kv.first >> 40), e = (int64_t) ((kv.first >> 20) & 0xFFFFFu);
        if (l < 0 || l >= nl) continue;
        const auto& p = kv.second;
        Sums add;
        add.num = p.num;
        add.den = p.den;
        add.ee = p.ee;
        add.w = decayed_weight(p.n);
        add.n = p.n;
        for (Sums* g : {&layer_g[(size_t) l], &exp_g[expert_key(l, e)]}) {
            g->num += add.num;
            g->den += add.den;
            g->ee += add.ee;
            g->w += add.w;
            g->n += add.n;
        }
    }
}

}  // namespace strata::ds4::pool
