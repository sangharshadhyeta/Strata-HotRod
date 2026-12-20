// Strata. src/dsv41/ds4_arena_bands.hpp - the two-band layout of DeepSeek's expert arena (--arena-max-mib, DS4_ARENA_BANDS), with
// no GPU in it.
//
// Why: the arena of ds4_model.cu holds one contiguous array per layer, so a mapped prefix of the arena maps the early layers
// first. A later layer whose array starts past the prefix gets no slots at all, so the floor (k+1 experts per layer) is not
// mapped for it. Here the arena is two bands in one VMM range:
//   floor band   [0, floor_bytes): every layer's floor slots, back to back, always mapped (whole chunks);
//   growth band  rounds: round r holds slot (floor_l + r) of every layer that has one, layers in demand order (hottest first).
// Mapping the first P bytes of the band therefore adds one slot to every layer per whole round: growth is even across layers,
// and a partial round goes to the hottest layers first. Slot indices stay 0 .. n-1 per layer, so the cache's slot numbering and the
// cut rule (keep slots [0, cap)) are unchanged; only the byte offset of a slot changes (slot_offset).
//
// Pure: tests/dsv41/arena_bands_test.cpp checks the arithmetic on a CPU. The engine wiring is a separate step (see the design note
// in the commit message and /root/.claude/jobs/743230e4/tmp/duo/34_dsgrow_gpu_plan.md).
#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

namespace strata::ds4::arena_bands {

constexpr uint64_t kNone = ~(uint64_t) 0;   ///< no offset: the slot is not in the layout
constexpr uint64_t kAlign = 256;            ///< the alignment every array and every growth slot starts on (as cudaMalloc gives)

inline uint64_t round_up(uint64_t x, uint64_t a) { return a == 0 ? x : (x + a - 1) / a * a; }

/// One layer of the arena: its floor (slots kept always), its full array (slots at the maximum, >= floor), its slot bytes, and its
/// static demand (the profile heat); the demand orders the layers inside a partial growth round.
struct LayerIn {
    int64_t floor = 0;
    int64_t full = 0;
    uint64_t unit = 0;
    double demand = 0.0;
};

struct Layout {
    uint64_t gran = 0;                  ///< chunk size of the VMM range (0: bytes, no chunks)
    uint64_t floor_bytes = 0;           ///< the floor band: [0, floor_bytes), whole chunks, always mapped
    uint64_t total = 0;                 ///< the arena's bytes (floor band + every growth slot)
    int64_t rounds = 0;                 ///< the largest growth count of any layer (full - floor)
    std::vector<LayerIn> in;
    std::vector<uint64_t> floor_off;    ///< per layer: slot s < floor sits at floor_off + s * unit
    std::vector<uint64_t> ext_off;      ///< [l * rounds + r]: slot floor_l + r of layer l; kNone where the layer has no such slot
};

/// Builds the layout. Layers with full < floor are clamped to full = floor (the floor never exceeds the array).
inline Layout make(const std::vector<LayerIn>& in_, uint64_t gran) {
    Layout L;
    L.gran = gran;
    L.in = in_;
    for (LayerIn& l : L.in) {
        l.floor = std::max<int64_t>(l.floor, 0);
        l.full = std::max(l.full, l.floor);
    }
    const size_t n = L.in.size();
    uint64_t at = 0;
    L.floor_off.assign(n, kNone);
    for (size_t i = 0; i < n; ++i) {
        L.floor_off[i] = at;
        at += round_up((uint64_t) L.in[i].floor * L.in[i].unit, kAlign);
    }
    L.floor_bytes = round_up(at, gran);
    at = L.floor_bytes;
    for (const LayerIn& l : L.in) L.rounds = std::max<int64_t>(L.rounds, l.full - l.floor);
    L.ext_off.assign(n * (size_t) L.rounds, kNone);
    for (int64_t r = 0; r < L.rounds; ++r) {
        std::vector<size_t> order;
        for (size_t i = 0; i < n; ++i)
            if (L.in[i].full - L.in[i].floor > r) order.push_back(i);
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return L.in[a].demand > L.in[b].demand; });
        for (size_t i : order) {
            L.ext_off[i * (size_t) L.rounds + (size_t) r] = at;
            at += round_up(L.in[i].unit, kAlign);
        }
    }
    L.total = at;
    return L;
}

/// The byte offset of slot s of layer l, or kNone when the layout has no such slot (s outside [0, full)).
inline uint64_t slot_offset(const Layout& L, size_t l, int64_t s) {
    if (l >= L.in.size() || s < 0 || s >= L.in[l].full) return kNone;
    if (s < L.in[l].floor) return L.floor_off[l] + (uint64_t) s * L.in[l].unit;
    const int64_t r = s - L.in[l].floor;
    return L.ext_off[l * (size_t) L.rounds + (size_t) r];
}

/// The bytes of the arena a budget of `budget_bytes` maps: the whole chunks it covers, never below the floor band and never above the
/// arena. gran 0: the budget itself, clamped to [floor_bytes, total].
inline uint64_t mapped_for_budget(const Layout& L, uint64_t budget_bytes) {
    if (L.gran == 0) return std::clamp<uint64_t>(budget_bytes, L.floor_bytes, L.total);
    const uint64_t chunks = std::max<uint64_t>(budget_bytes / L.gran, L.floor_bytes / L.gran);
    const uint64_t all = (L.total + L.gran - 1) / L.gran;
    return std::min(chunks, all) * L.gran;
}

/// Per layer, the slots whose bytes lie wholly inside the first `mapped` bytes of the arena. Slots of a layer come in increasing
/// offset order, so the count is the first run of slots that fit.
inline std::vector<int64_t> slots_mapped(const Layout& L, uint64_t mapped) {
    std::vector<int64_t> out(L.in.size(), 0);
    for (size_t l = 0; l < L.in.size(); ++l) {
        for (int64_t s = 0; s < L.in[l].full; ++s) {
            const uint64_t off = slot_offset(L, l, s);
            if (off == kNone || off + L.in[l].unit > mapped) break;
            ++out[l];
        }
    }
    return out;
}

/// True when every layer's floor slots lie inside the first `mapped` bytes (the floor is always mapped when this holds).
inline bool floor_mapped(const Layout& L, uint64_t mapped) {
    return mapped >= L.floor_bytes;
}

/// Min and max of a per-layer count (both 0 for no layers).
inline void min_max(const std::vector<int64_t>& v, int64_t& lo, int64_t& hi) {
    if (v.empty()) {
        lo = hi = 0;
        return;
    }
    lo = *std::min_element(v.begin(), v.end());
    hi = *std::max_element(v.begin(), v.end());
}

}  // namespace strata::ds4::arena_bands
