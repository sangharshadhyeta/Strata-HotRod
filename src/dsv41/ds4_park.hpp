#pragma once
// PARK / UNPARK bookkeeping for the donor (Model::Impl::park_command, unpark_command in ds4_model.cu): what PARK took, by part.
// Pure arithmetic, no device calls, so it can be tested on the CPU.

#include <cstddef>
#include <cstdint>

namespace strata::ds4::park {

struct Ledger {
    int64_t arena_chunks = 0;   // expert arena chunks released (the arena's mapped prefix at PARK)
    uint64_t gran = 0;          // the arena's chunk size (VMM granularity)
    int ring_slots = 0;         // dense ring slots freed
    uint64_t ring_img = 0;      // bytes of one dense ring slot

    uint64_t arena_bytes() const { return (uint64_t) arena_chunks * gran; }
    uint64_t ring_bytes() const { return (uint64_t) ring_slots * ring_img; }
    uint64_t total_bytes() const { return arena_bytes() + ring_bytes(); }
    bool any() const { return arena_chunks > 0 || ring_slots > 0; }
};

// bytes as whole MiB (rounded down)
inline uint64_t mib(uint64_t bytes) { return bytes >> 20; }

}  // namespace strata::ds4::park
