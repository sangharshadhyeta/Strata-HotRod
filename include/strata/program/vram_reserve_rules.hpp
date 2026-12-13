// include/strata/program/vram_reserve_rules.hpp - the arithmetic of the automatic VRAM reserve, with no GPU needed.
//
// The reserve is what the expert cache leaves free for everything allocated after it.  Its base is the old number
// (kFloorMib, or a value learned on this machine and setup, or the nearest seed for a new context size).  On top of the base
// come the terms the sizing can price or the engine measures: one CUDA-graph window per verify size, each a measured
// VRAM cost (a seed until measured), the VRAM the run found missing after the cache was sized, and a margin that keeps a
// free-VRAM floor.  The extras are never negative, so the computed reserve is never below the base (the old number).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::program::vram_reserve_rules {

constexpr int64_t kMiB = 1ll << 20;
constexpr int64_t kFloorMib = 700;          ///< the default --vram-reserve-mib: a computed reserve never goes below it
constexpr int64_t kMarginMinMib = 128;      ///< the margin is at least this much
/// Per CUDA-graph window capture (the free VRAM the capture takes): a measured seed from an RTX 3060, used until this run
/// or an earlier one has measured the captures (vram-reserve.json, "<key> wincost").
constexpr int64_t kWindowSeedBytes = 14 * kMiB;

/// Everything the reserve is made of.  Bytes unless the name says MiB.
struct Terms {
    int64_t base_mib = kFloorMib;   ///< the old number: the default, the learned value of this key, or the seed
    int64_t windows = 0;            ///< CUDA-graph window captures priced (the verify sizes, 1 .. max window)
    int64_t window_bytes = kWindowSeedBytes;   ///< what one capture takes (measured, or the seed)
    int64_t overhead_bytes = 0;     ///< measured: free VRAM right after the cache was sized minus the lowest free a request saw
    int64_t min_free_mib = -1;      ///< the lowest free VRAM a request saw in an earlier run (-1: none measured yet)
};

/// The margin in MiB: the free VRAM a start should keep, less the lowest that was seen (at least kMarginMinMib); 0 when nothing
/// was measured yet.  safe_free_mib is the line the serve path calls LOW (kVramSafeMib).
inline int64_t margin_mib(const Terms& t, int64_t safe_free_mib) {
    if (t.min_free_mib < 0) return 0;
    return std::max<int64_t>(kMarginMinMib, safe_free_mib - t.min_free_mib);
}

/// The extra MiB on top of the base: windows x window cost + measured overhead + margin, rounded up to a whole MiB.
inline int64_t extra_mib(const Terms& t, int64_t safe_free_mib) {
    const int64_t bytes = std::max<int64_t>(0, t.windows) * std::max<int64_t>(0, t.window_bytes) +
                          std::max<int64_t>(0, t.overhead_bytes) + margin_mib(t, safe_free_mib) * kMiB;
    return (bytes + kMiB - 1) / kMiB;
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
