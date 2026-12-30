// Strata. include/strata/core/gpu_budget.hpp - a fixed VRAM byte budget per engine (milestone 4 of
// docs/DESIGN-single-engine-process.md: two engines in one process share one card).
//
// Today every engine sizes its VRAM from the device-wide free figure (cudaMemGetInfo), so the engine that loads second sees
// the first one's allocations as used and the load order decides the split.  GpuBudget gives each engine a grant in bytes
// instead.  Engines LOAD ONE AT A TIME while the other one is idle, so an engine's own usage during its load is
//     held(id) = (device free when its load began) - (device free now)
// and what it may still take is  avail(id, device_free) = min(device_free, grant - held(id)).
//
// Rules:
//   - no grant for the engine (grant 0, the default): avail() returns its argument unchanged.  A process with no grant
//     (every single-engine run) therefore sizes exactly as before.
//   - the free figure comes from the caller: set_free_fn() takes the engine's existing device-free reader (this header
//     includes no CUDA header).  Without a free_fn, held() is 0.
//   - all state is per engine (PerEngine<T>, keyed by the engine id of the calling thread, see engine_scope.hpp).
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <utility>

#include "strata/core/engine_scope.hpp"

namespace strata::core {

class GpuBudget {
public:
    // the device-free reader (bytes); set once by the process before any engine loads
    void set_free_fn(std::function<int64_t()> fn) {
        std::lock_guard<std::mutex> lk(mutex_);
        free_fn_ = std::move(fn);
    }

    // the grant of engine `id` in bytes; 0 = no grant (the engine is unconstrained, today's behaviour)
    void set_grant(EngineId id, int64_t bytes) { state(id).grant.store(bytes > 0 ? bytes : 0, std::memory_order_release); }

    int64_t granted(EngineId id) { return state(id).grant.load(std::memory_order_acquire); }

    // records the device free figure at the start of engine `id`'s load (call before its first allocation)
    void begin_load(EngineId id) { state(id).start_free.store(read_free(), std::memory_order_release); }

    // the bytes engine `id` has taken since its begin_load: start free - free now, never negative
    int64_t held(EngineId id) {
        const int64_t start = state(id).start_free.load(std::memory_order_acquire);
        if (start < 0) return 0;   // begin_load was not called
        const int64_t now = read_free();
        return now < start ? start - now : 0;
    }

    // what engine `id` may still take, given the device free figure the caller read
    int64_t avail(EngineId id, int64_t device_free) {
        const int64_t g = granted(id);
        if (g <= 0) return device_free;
        const int64_t left = g - held(id);
        return device_free < left ? device_free : (left > 0 ? left : 0);
    }

private:
    struct EngineState {
        std::atomic<int64_t> grant{0};
        std::atomic<int64_t> start_free{-1};   // -1: begin_load not called
    };

    EngineState& state(EngineId id) { return states_.get_for(id); }

    // no free_fn set: 0 (held() is then 0 and an engine's grant still caps its share by the device figure it is given)
    int64_t read_free() {
        std::function<int64_t()> fn;
        {
            std::lock_guard<std::mutex> lk(mutex_);
            fn = free_fn_;
        }
        return fn ? fn() : 0;
    }

    std::mutex mutex_;
    std::function<int64_t()> free_fn_;
    PerEngine<EngineState> states_;
};

// the process object (one per process: the engines of a duo share it)
inline GpuBudget& gpu_budget() {
    static GpuBudget* b = new GpuBudget();   // leaked on purpose: valid at any point of process exit
    return *b;
}

}  // namespace strata::core
