// Which experts take which GPU slots: the one rule both engines use.
//
// Each engine keeps, per layer and expert, how often the router picked it, multiplied by kExpertMemory after every round.
// A waiting expert takes the least used resident's slot when it leads it by kExpertMinGain; the swaps with the largest
// lead over all layers go first, at most so many a round.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata::core {

constexpr float kExpertMemory = 0.9f;    ///< the usage counts are multiplied by this after each round
constexpr float kExpertMinGain = 1.5f;   ///< the lead in usage a waiting expert needs over the one it replaces
constexpr float kExpertMinUse = 2.0f;    ///< a waiting expert below this usage is not considered
constexpr int kExpertMaxSwaps = 64;      ///< swaps in one round, over all layers

/// One layer's round: `cand` are the waiting experts, `vict` the residents, both as (score, expert). The pairs worth
/// swapping are appended to `swaps`, whose element starts with {gain, layer, in, out}. Both lists are reordered.
template <class Swap>
inline void pair_expert_swaps(std::vector<std::pair<float, int32_t>>& cand, std::vector<std::pair<float, int32_t>>& vict,
                              float min_gain, int32_t layer, std::vector<Swap>& swaps) {
    if (cand.empty() || vict.empty()) return;
    std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
    const size_t nc = std::min(cand.size(), vict.size());
    std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                      [](auto& a, auto& b) { return a.first < b.first; });
    for (size_t i = 0; i < nc; ++i) {
        if (cand[i].first < vict[i].first + min_gain) break;
        swaps.push_back({cand[i].first - vict[i].first, layer, cand[i].second, vict[i].second});
    }
}

/// All layers' pairs, largest lead first.
template <class Swap>
inline void order_expert_swaps(std::vector<Swap>& swaps) {
    std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
}

}  // namespace strata::core
