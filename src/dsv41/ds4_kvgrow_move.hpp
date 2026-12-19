// Strata. src/dsv41/ds4_kvgrow_move.hpp - the choosing of --kv-grow step 2 for DeepSeek, with no GPU in it.
//
// The expert arena (ds4_kvgrow.hpp, arena_layout) is one VMM range. The K/V takes its chunks from the top of it, so the
// expert slots that lie in those chunks must leave the card first. This header decides, per layer, which slots stay, which
// expert moves into which kept slot, and which experts are evicted to the CPU lane. The engine (ds4_model.cu, kvg_*) does the
// copies; this file only chooses, so tests/dsv41/kvgrow_move_test.cpp can check the choices on a CPU.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::ds4::kvgrow {

/// Whole chunks of `gran` bytes that `bytes` needs (rounded up).  gran 0: none.
inline int64_t chunks_for(uint64_t bytes, uint64_t gran) {
    return gran == 0 ? 0 : (int64_t) ((bytes + gran - 1) / gran);
}

/// How many slots of an array lie wholly below byte `cut` of the arena.  The array starts at arena offset `off`, its slots are
/// `unit` bytes, it holds `n` slots.  A slot that straddles `cut` does not count: its bytes are partly unmapped.
inline int64_t slots_below(uint64_t cut, uint64_t off, uint64_t unit, int64_t n) {
    if (unit == 0 || n <= 0 || cut <= off) return 0;
    return std::min<int64_t>((int64_t) ((cut - off) / unit), n);
}

/// One expert leaving a slot for the CPU lane: its slot's data goes to the host first.
struct Evict {
    int64_t expert = -1;
    int slot = -1;
};

/// One expert moving from a removed slot (or from a slot that is kept but given to a hotter expert) into a kept slot.
struct Move {
    int64_t expert = -1;
    int from = -1, to = -1;
};

/// What happens to one layer when its slots [cap, n) leave the card.  Execution order: evictions (their slots are still
/// readable), then moves (targets are kept slots, never the spare), then the table and the counts.
struct CutPlan {
    int cap = 0;                 ///< slots kept: [0, cap)
    int spare = -1;              ///< the empty kept slot the cache swaps through (-1: none)
    std::vector<Evict> evict;
    std::vector<Move> moves;
};

/// occ[s]: the expert in slot s, -1 empty (s in [0, n)); heat_of[s]: that expert's heat (ignored when empty); cap <= n.
/// want_spare: the layer keeps a spare slot (the cache's rule: at least 2 slots and fewer slots than experts).
/// Choice, for the removed occupants hottest first:
///   1. a free kept slot takes the expert (it moves);
///   2. else the coldest kept occupant goes to the CPU lane and the expert takes its slot, when that occupant is colder;
///   3. else the expert goes to the CPU lane.
/// The spare is chosen first, from the free kept slots, else the coldest kept occupant goes to the CPU lane to free one.
inline CutPlan plan_cut(int n, int cap, const std::vector<int64_t>& occ, const std::vector<float>& heat_of, bool want_spare) {
    CutPlan p;
    cap = std::max(0, std::min(cap, n));
    p.cap = cap;
    std::vector<int> free_kept;                     // kept, empty, ascending
    std::vector<int> kept_occ;                      // kept, occupied, coldest first
    std::vector<int> removed_occ;                   // removed, occupied, hottest first
    for (int s = 0; s < cap; ++s) {
        if (occ[(size_t) s] < 0) free_kept.push_back(s);
        else kept_occ.push_back(s);
    }
    for (int s = cap; s < n; ++s)
        if (occ[(size_t) s] >= 0) removed_occ.push_back(s);
    auto heat = [&](int s) { return heat_of[(size_t) s]; };
    std::stable_sort(kept_occ.begin(), kept_occ.end(), [&](int a, int b) { return heat(a) < heat(b); });
    std::stable_sort(removed_occ.begin(), removed_occ.end(), [&](int a, int b) { return heat(a) > heat(b); });
    auto evict_slot = [&](int s) {
        p.evict.push_back(Evict{occ[(size_t) s], s});
    };

    if (want_spare && cap >= 2) {
        if (!free_kept.empty()) {
            p.spare = free_kept.front();
            free_kept.erase(free_kept.begin());
        } else if (!kept_occ.empty()) {
            const int s = kept_occ.front();
            kept_occ.erase(kept_occ.begin());
            evict_slot(s);
            p.spare = s;
        }
    }
    for (const int s : removed_occ) {
        if (!free_kept.empty()) {
            p.moves.push_back(Move{occ[(size_t) s], s, free_kept.front()});
            free_kept.erase(free_kept.begin());
        } else if (!kept_occ.empty() && heat(kept_occ.front()) < heat(s)) {
            const int c = kept_occ.front();
            kept_occ.erase(kept_occ.begin());
            evict_slot(c);
            p.moves.push_back(Move{occ[(size_t) s], s, c});
        } else {
            evict_slot(s);
        }
    }
    return p;
}

/// The fills of a layer whose kept slots grow to `cap`: occ[s] for s in [0, cap) (-1 empty), spare_old (-1 none), and the
/// candidates (experts that are not on the card), hottest first.  The spare: the old one if it is still empty, else the lowest
/// empty slot (when want_spare and cap >= 2).  Every other empty slot takes the next candidate.
struct ExpandPlan {
    int spare = -1;
    std::vector<Move> fills;   ///< expert in .expert, slot in .to (from is -1)
};

inline ExpandPlan plan_expand(int cap, const std::vector<int64_t>& occ, int spare_old, bool want_spare,
                              const std::vector<int64_t>& cand) {
    ExpandPlan p;
    if (want_spare && cap >= 2) {
        if (spare_old >= 0 && spare_old < cap && occ[(size_t) spare_old] < 0) p.spare = spare_old;
        else
            for (int s = 0; s < cap; ++s)
                if (occ[(size_t) s] < 0) {
                    p.spare = s;
                    break;
                }
    }
    size_t k = 0;
    for (int s = 0; s < cap && k < cand.size(); ++s) {
        if (occ[(size_t) s] >= 0 || s == p.spare) continue;
        p.fills.push_back(Move{cand[k++], -1, s});
    }
    return p;
}

}  // namespace strata::ds4::kvgrow
