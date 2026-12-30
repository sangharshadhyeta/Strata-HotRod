// Strata. src/dsv41/ds4_standin_pool.hpp - DS4_STANDIN_LEARN's pooled estimates: names for the Qwen engine's pooling (host logic, no CUDA).
//
// The pooling is include/strata/core/standin_pool.hpp (commit 4e0b5d18d): a pair (layer, true expert e, stand-in s) keeps decayed
// least-squares sums; each pair's estimate borrows a prior from its expert or layer group.  This header only gives those names the DeepSeek
// call sites use: the estimate takes the pair's sums as numbers (the engine's learner keeps its own pair record), and rebuild_groups takes
// no expert count (every pair is kept).
#pragma once

#include <cstdint>
#include <unordered_map>

#include "strata/core/standin_pool.hpp"

namespace strata::ds4::pool {

using ::strata::standin::kReady;     // samples a pair (or a group) needs before its estimate is used
using ::strata::standin::kShrinkK;   // the prior's pseudo-samples at n = 0
using ::strata::standin::kDecay;     // every sum decays by this per sample
using ::strata::standin::Sums;
using ::strata::standin::Est;
using ::strata::standin::expert_key;
using ::strata::standin::add_sample;
using ::strata::standin::decayed_weight;

// The pair's estimate from its own sums (num, den, ee, n samples).  expert: the (layer, e) group, layer: the layer group (either may be null).
inline Est estimate(double pnum, double pden, double pee, int pn, const Sums* expert, const Sums* layer) {
    ::strata::standin::Pair p;
    p.num = pnum;
    p.den = pden;
    p.ee = pee;
    p.n = pn;
    return ::strata::standin::estimate(p, expert, layer);
}

// The groups from the pairs (each pair's sums go to its (layer, e) group and its layer); replaces the groups.  Pairs: any map whose values
// have num, den, ee, n and whose keys are layer << 40 | e << 20 | s.
template <class Map, class LayerVec>
inline void rebuild_groups(const Map& pairs, LayerVec& layer_g, std::unordered_map<uint64_t, Sums>& exp_g) {
    ::strata::standin::rebuild_groups(pairs, layer_g, exp_g);
}

}  // namespace strata::ds4::pool
