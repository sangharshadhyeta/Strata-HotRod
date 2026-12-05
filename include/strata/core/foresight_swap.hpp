#pragma once
// Foresight swap space (opt-in: STRATA_FS_SLOTS > 0; unset = nothing here exists and the engine is unchanged).
//
// A few VRAM slots per layer on each card, apart from the expert cache, refilled on their own copy stream with experts
// that just missed.  The verify pool asks, for every expert it would otherwise give the CPU, whether that expert sits
// in a slot whose copy has landed; if so the expert becomes a plain GPU group (kind 0) pointing at the slot, exactly
// like a cache hit - the grouped kernel reads whatever address the plan carries, so no kernel changes.  The host pool
// decides and the GPU follows the plan, so both always agree on who computes an expert.
//
// Safety: a slot is refilled only when every window that may have read it has finished: each plan reference stamps
// the slot with the count of finished verify windows, and a slot is reusable once `depth` more windows finished
// (STRATA_FS_DEPTH, default 4; --pipeline-windows 2 keeps at most two windows in flight).  A copy that has not landed
// is simply not used (the CPU computes the expert as before).  Not with STRATA_VERIFY_DEVICE_PLAN (the device would
// plan resident layers without the host).
//
// With STRATA_FS_AHEAD=1 (default 1 when the swap space is on) the router look-ahead (RouterLookahead, one layer ahead on the
// previous layer's MoE input) also feeds the slots, not only the page warming of the file tier.
//
// Switches: STRATA_FS_SLOTS (per layer and card), STRATA_FS_BUDGET (copies per card per finished window, default 32),
// STRATA_FS_ADMIT (misses within the last 4 windows before an expert is copied, default 1), STRATA_FS_DEPTH,
// STRATA_FS_VERIFY=1 (test mode: every slot is read back and compared with its source the first time it is used).
//
// STRATA_RING=2 is the hybrid: the same ring, but an expert whose predicted copy has not landed at the plan is computed by the CPU as
// without the ring (the GPU never waits).  STRATA_RING=1 (below) takes it only if its copy has already landed (no wait either).
// STRATA_RING=1 (the look-ahead ring, after solid.cpp's lookahead admission; opt-in): the swap space becomes the GPU-only path for
// the ranks the stand-in floor would otherwise replace (STRATA_RING_RANKS, default 2: ranks 0-1).  The router look-ahead predicts
// those ranks for the next TWO layers; filler threads (STRATA_RING_THREADS, default 4) read each predicted expert from the file tier
// (page cache or drive) into a small pinned buffer and copy it into a slot of its layer; after the copy the expert's byte in the
// router's ring table (route_ring_alloc) is set on the same stream.  The router counts a landed ring expert as resident, so a
// rank 0-1 pick it holds is computed exactly on the GPU, and a pick whose copy has not landed is replaced by a resident stand-in
// (STRATA_ROUTE_RESIDENT_RANKS=0-9): the GPU never waits for a copy.  At the plan a copy that has not landed is a CPU miss.  A slot of layer T is refilled
// only while the pool works on a layer before T - 1 (the router of T cannot have read its flag yet), or when the cache already
// holds its expert; its flag is cleared on the copy stream before the new copy.  STRATA_FS_SLOTS defaults to 8 with the ring.
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::core {

class ExpertSource;

struct ForesightSwap {
    struct Slot {
        int32_t expert = -1;
        bool ready = false;                  ///< the copy has landed (dispatch thread only)
        bool loading = false;                ///< a copy is assigned and not yet seen landed (dispatch thread only)
        std::atomic<bool> issued{false};     ///< the filler has queued the copy and recorded `ev`
        uint64_t last_ref = 0;               ///< finished-window count when a plan last pointed here
        unsigned long long dptr = 0;         ///< the slot's device address
        const uint8_t* src = nullptr;        ///< the host blob being copied in
        uint64_t bytes = 0;
        void* ev = nullptr;                  ///< cudaEvent_t on the layer's card
        ExpertSource* from = nullptr;         ///< STRATA_RING: the source the filler reads the expert from (src stays null)
    };

    int slots = 0, budget = 32, admit = 1, depth = 4;
    int64_t n_layers = 0, n_expert = 0;
    std::unique_ptr<Slot[]> slot;            ///< n_layers x slots
    std::vector<int16_t> where;              ///< (layer, expert) -> slot in its layer, -1
    std::vector<uint8_t> miss_cnt;           ///< STRATA_FS_ADMIT > 1: recent misses per (layer, expert)
    std::vector<uint64_t> miss_at;
    std::vector<int> layer_card, layer_dev;
    std::vector<void*> card_stream;          ///< cudaStream_t per card
    std::vector<void*> card_mem;             ///< the slots' allocation per card
    std::vector<int> card_dev;
    std::vector<uint64_t> card_round;
    std::vector<int> card_used;
    std::atomic<uint64_t> completed{0};      ///< finished verify windows (the serve loops count them)
    std::atomic<bool> failed{false};
    // counters (dispatch thread)
    uint64_t hits = 0, copies = 0, busy = 0, over_budget = 0, pending = 0, predicted = 0;   // (under smu_)
    bool verify = false;                     ///< STRATA_FS_VERIFY=1: read every landed slot back and compare (slow, tests)
    // STRATA_RING
    bool ring = false;
    bool ring_wait = true;                   ///< STRATA_RING=1: fetch_now is tried at the plan (never waits: a copy not landed is a CPU miss); STRATA_RING=2: not tried
    int ring_threads = 4;
    bool ring_direct = false;                ///< STRATA_RING_DIRECT=1: a blob page-locked in RAM is the copy's source (no staging copy)
    std::atomic<uint64_t> ring_direct_reads{0};   ///< copies made straight from a page-locked RAM blob
    // STRATA_RING_COST=1 (with the ring; unset = nothing here is used): the ring weighs its guesses and its evictions by each layer's
    // live CPU cost per MB (c_l = us of CPU compute per CPU-miss expert / blob MB, EMA alpha 0.05 over decode windows).  Layers
    // with fewer than 32 samples use the median of the measured layers (1.0 if none).  The guesses of a plan are copied in order of
    // c_l (higher first) and a layer's guess depth is R_l = base + round(STRATA_RING_COST_EXTRA * (c_l - c_min) / (c_max - c_min)).
    bool ring_cost = false;
    double ring_cost_extra = 2.0;            ///< STRATA_RING_COST_EXTRA: the most guesses a layer gains over the base depth
    uint8_t* ready_dev = nullptr;           ///< the router's ring table (route_ring_ptr), n_layers x n_expert bytes
    const int32_t* host_res = nullptr;       ///< the cache's residency (n_layers x n_expert, slot or -1): a ring slot whose expert it holds is free
    std::atomic<int64_t> at_layer{-1};       ///< the layer the pool works on (set first thing in each dispatch)
    std::atomic<uint64_t> ring_reads{0}, ring_read_fail{0};
    uint64_t ring_too_late = 0, ring_guarded = 0, ring_all_fresh = 0;   // (under smu_)
    uint64_t now_hits = 0, now_waited = 0, now_none = 0, now_timeout = 0, now_wait_us = 0;   // fetch_now (dispatch thread)
    uint64_t ring_taken = 0, ring_skipped = 0;   // STRATA_RING at the plan (under smu_): landed copies used / plan misses with no landed copy
    uint64_t verify_ok = 0, verify_bad = 0;
    uint64_t dropped = 0;                    ///< slots dropped because an exchange moved their expert's bytes (under smu_)
    static constexpr int16_t kHeld = -2;     ///< `where`: an exchange is moving this expert's bytes, no copy now (#2134)
    static constexpr int32_t kDropped = -2;  ///< Slot::expert: dropped by `hold`, reusable under the same depth rule

    /// Allocates the slots on each card and starts the filler.  `card_of_layer[l]` indexes `devices` (CUDA ids).
    bool init(int slots_per_layer, int64_t layers, int64_t experts, const std::vector<int>& card_of_layer,
              const std::vector<int>& devices, std::string& err);
    ~ForesightSwap();

    /// The pool, for a routed expert that is not in the cache: true and its device address when a landed slot holds it.
    bool take(int64_t layer, int32_t expert, unsigned long long& ptr);
    /// The pool, for an expert the CPU computes now: maybe copy it into a slot of its layer for the next windows.
    void note_miss(ExpertSource* src, int64_t layer, int32_t expert);
    /// STRATA_RING, the pool, for an expert no cache and no landed slot holds: it is queued into a slot of its layer (if one is
    /// free) and true with its address only if that copy has ALREADY landed (cudaEventQuery).  Never waits: false otherwise, and the
    /// copy is left in its slot to serve a later window.  The caller computes a false expert on the CPU as without the ring.
    bool fetch_now(ExpertSource* src, int64_t layer, int32_t expert, unsigned long long& ptr);
    /// STRATA_RING, the plan: counts one expert of this plan that the ring did not serve landed (-> "skipped" in report()).
    void ring_skip_plan();
    /// STRATA_RING_COST: allocates the per-layer cost state (after init; `layers` = n_layers).
    void cost_setup(int64_t layers);
    /// STRATA_RING_COST, the dispatch thread: one decode window's CPU-miss compute of `layer`, as us per MB of its blob.
    void ring_cost_sample(int64_t layer, double us_per_mb);
    /// STRATA_RING_COST: the effective c_l of `layer` (us/MB; read without a lock).
    double ring_cost_of(int64_t layer) const;
    /// STRATA_RING_COST: the guess depth of `layer` (R_l above); `base` when the switch is off.
    int ring_depth(int64_t layer, int base) const;
    /// The router look-ahead (any thread), for an expert the next layer's router predicts and no cache holds: maybe copy
    /// it into a slot of that layer now, so that the copy has landed when the layer's plan is made.  One prefetch design
    /// with note_miss (the same slots, budget and reuse rule); a prediction only ever moves bytes, the plan is still made
    /// by the host pool and the model's own router stays authoritative.
    void predict(ExpertSource* src, int64_t layer, int32_t expert);
    /// #2134: the adaptive tier moves this expert's bytes in the RAM copy (an exchange, its two halves or a rotation),
    /// so a copy issued from its old place may land holding another expert's bytes.  Its slot is dropped (never served;
    /// refilled only once `depth` windows finished, like any slot a window may still read; a copy in flight finishes
    /// first) and no copy of it is issued until `unhold`, when its bytes sit at their new place.  Any thread.
    void hold(int64_t layer, int32_t expert);
    void unhold(int64_t layer, int32_t expert);
    std::string report() const;

private:
    void request_locked(ExpertSource* src, int64_t layer, int32_t expert, bool predicted);
    void cost_refresh();                     ///< STRATA_RING_COST: the effective c_l of every layer, their min and max (dispatch thread)
    /// STRATA_RING_COST: the eviction score of a slot of `layer` last read at `last_ref` (lower is evicted first): c_l / (1 + age).
    double evict_score(int64_t layer, uint64_t last_ref, uint64_t now) const;
    std::vector<std::atomic<double>> cost_ema_, cost_eff_;   // per layer (dispatch thread writes)
    std::vector<std::atomic<uint32_t>> cost_n_;              // per layer: decode windows sampled
    std::atomic<double> cost_min_{1.0}, cost_max_{1.0};
    std::mutex smu_;                         ///< slot, where, card_* and the counters: the pool thread and the look-ahead thread
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<int64_t> queue_;              ///< slot indices whose copy the filler issues
    bool stop_ = false;
    std::thread filler_;
    std::vector<std::thread> ring_fillers_;
    void fill_loop();
    void ring_fill_loop(int t);
};

ForesightSwap* foresight_swap_from_env(int64_t layers, int64_t experts, const std::vector<int>& card_of_layer,
                                       const std::vector<int>& devices);

}  // namespace strata::core
