// include/strata/program/vram_reserve_rules.hpp - the arithmetic of the automatic VRAM reserve, with no GPU needed.
//
// The reserve is what the expert cache leaves free for everything allocated after it.  Two cases:
//   - a key with a closed loop (vram-reserve.json: "<key> used" and "<key> minfree"): the reserve the last run USED, less the
//     lowest free VRAM a request saw in that run, plus the safe line.  The measurement already contains everything allocated
//     after the cache (window graphs, batch buffers, other programs), so nothing is priced twice.  Window graphs this start
//     captures beyond the ones the last run captured are added at their measured cost.
//   - a first start or a new key: the base (the learned value, else the nearest seed, else the default) plus each window graph
//     this start captures, priced at the measured cost or the seed.
// Values are in MiB unless the name says bytes.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::program::vram_reserve_rules {

constexpr int64_t kMiB = 1ll << 20;
constexpr int64_t kFloorMib = 700;          ///< the default --vram-reserve-mib: a computed reserve never goes below it
constexpr int64_t kStepMib = 64;            ///< the closed loop rounds its reserve up to this step (as the serve path's
                                            ///< corrections do), after half a step of headroom: a run stays above the safe line
/// Per CUDA-graph window capture (the free VRAM the capture takes): a measured seed from an RTX 3060, used until this run
/// or an earlier one has measured the captures (vram-reserve.json, "<key> wincost").
constexpr int64_t kWindowSeedBytes = 14 * kMiB;

/// Everything the reserve is made of.  Bytes unless the name says MiB.
struct Terms {
    int64_t default_mib = kFloorMib;   ///< the default this start would use anyway (the closed loop's floor)
    int64_t base_mib = kFloorMib;      ///< first start: the old number (the learned value of this key, or the seed, or the default)
    int64_t windows = 0;               ///< window graphs this start captures (the verify sizes, 1 .. max window)
    int64_t window_bytes = kWindowSeedBytes;   ///< what one capture takes (measured, or the seed)
    int64_t used_mib = -1;             ///< closed loop: the reserve the last run used (-1: none)
    int64_t min_free_mib = -1;         ///< closed loop: the lowest free VRAM a request saw in that run (-1: none)
    int64_t windows_prev = 0;          ///< closed loop: the window graphs that run captured
};

/// True when the closed loop applies: the last run's reserve and its lowest free are both known.
inline bool closed_loop(const Terms& t) { return t.used_mib >= 0 && t.min_free_mib >= 0; }

/// Bytes rounded up to whole MiB.
inline int64_t to_mib_ceil(int64_t bytes) { return (std::max<int64_t>(0, bytes) + kMiB - 1) / kMiB; }

/// The closed loop's base in MiB (everything but the window graphs this start adds): the last run's reserve, less the lowest
/// free it saw, plus the safe line, never below the default.  safe_free_mib is the line the serve path calls LOW (kVramSafeMib).
inline int64_t loop_base_mib(const Terms& t, int64_t safe_free_mib) {
    const int64_t need = std::max<int64_t>(0, t.used_mib - t.min_free_mib + safe_free_mib);
    // half a step of headroom before rounding up: the lowest free then lands at least kStepMib / 2 above the safe line (a run's
    // dip varies by a few MiB; rounding alone gives none when the need is already a multiple of the step)
    return std::max<int64_t>(t.default_mib, (need + kStepMib / 2 + kStepMib - 1) / kStepMib * kStepMib);
}

/// The window graphs priced on top of the base, in MiB.  A first start prices all of them; the closed loop prices only the ones
/// this start captures beyond the last run's (the reserve that run ended with already holds those).
inline int64_t window_mib(const Terms& t) {
    const int64_t priced = closed_loop(t) ? std::max<int64_t>(0, t.windows - t.windows_prev) : std::max<int64_t>(0, t.windows);
    return to_mib_ceil(priced * std::max<int64_t>(0, t.window_bytes));
}

/// The automatic reserve in MiB: the closed loop when it applies, else the first-start base plus the window graphs.
inline int64_t reserve_mib(const Terms& t, int64_t safe_free_mib) {
    const int64_t base = closed_loop(t) ? loop_base_mib(t, safe_free_mib) : t.base_mib;
    return base + window_mib(t);
}

/// The base a NEW key seeds from, in MiB: the same as reserve_mib without the window graphs the last run held (a new key prices
/// its own windows on top), never below the default.  First start: the base itself.
inline int64_t seed_base_mib(const Terms& t, int64_t safe_free_mib) {
    if (!closed_loop(t)) return t.base_mib;
    const int64_t held = to_mib_ceil(std::max<int64_t>(0, t.windows_prev) * std::max<int64_t>(0, t.window_bytes));
    return std::max<int64_t>(t.default_mib, loop_base_mib(t, safe_free_mib) - held);
}

/// The base of a start: its own learned value, else the nearest seed (same GPU, closest context), never below the default
/// the start would use anyway (default_mib: 700, or the Windows floor).  learned_mib / seed_mib < 0: none.
inline int64_t base_mib(int64_t default_mib, int64_t learned_mib, int64_t seed_mib) {
    if (learned_mib >= 0) return std::max(default_mib, learned_mib);
    if (seed_mib >= 0) return std::max(default_mib, seed_mib);
    return default_mib;
}

/// A seed: the reserve learned for one context size on this GPU.
struct Seed {
    int64_t ctx = 0;
    int64_t reserve_mib = 0;
};

/// The reserve of the seed whose context is closest to ctx (ties: the first one listed); -1 when there is none.
inline int64_t nearest_seed(const std::vector<Seed>& seeds, int64_t ctx) {
    int64_t best = -1, best_d = INT64_MAX;
    for (const Seed& s : seeds) {
        const int64_t d = s.ctx > ctx ? s.ctx - ctx : ctx - s.ctx;
        if (d < best_d) {
            best_d = d;
            best = s.reserve_mib;
        }
    }
    return best;
}

}  // namespace strata::program::vram_reserve_rules
