#pragma once

// STRATA_HARM_IDLE (opt-in, qdh harm-idle): the host-side record of the serving decode, kept per request, that the idle exact
// pass (docs/qdh-proposals/harm_idle_notes.md, "As built") reads back when no request is in flight.
//
// Off (STRATA_HARM_IDLE unset): nothing here is allocated or called; the decode path is the old one, bit for bit.
// On: one row per committed decode position of the request, host memory only, bounded by STRATA_HARM_IDLE_ROWS (default
// 4096 rows = 64 KiB).  Once full, later rows are counted in `dropped` and not stored.  No CUDA call is made here.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::core {

/// STRATA_HARM_IDLE=1: the idle exact pass is armed.  Read once.
inline bool harm_idle_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HARM_IDLE");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

/// STRATA_HARM_IDLE_ROWS=n: the row cap of one request's record (clamped to [64, 65536]).  Read once.
inline size_t harm_idle_row_cap() {
    static const size_t cap = [] {
        const char* v = std::getenv("STRATA_HARM_IDLE_ROWS");
        long long n = v != nullptr ? std::atoll(v) : 4096;
        if (n < 64) n = 64;
        if (n > 65536) n = 65536;
        return (size_t) n;
    }();
    return cap;
}

/// One committed decode position of a request: where it is, the stand-in window's top-1 id of its row (the id the flip test
/// compares against the exact top-1 of the same position), and the budget arm (0 or 1) of the window that produced it.
struct HarmIdleRow {
    int64_t pos = 0;
    int32_t standin_top1 = -1;
    int32_t arm = 0;
};

/// The bounded per-request record.  clear() at the request's start.  Every row is 16 bytes (the struct above, padded).
class HarmIdleStore {
public:
    void clear() {
        rows_.clear();
        dropped_ = 0;
    }
    /// Stores the row if the cap allows; false (and counted in dropped()) when full.
    bool push(const HarmIdleRow& r) {
        if (rows_.size() >= harm_idle_row_cap()) {
            ++dropped_;
            return false;
        }
        rows_.push_back(r);
        return true;
    }
    const std::vector<HarmIdleRow>& rows() const { return rows_; }
    size_t size() const { return rows_.size(); }
    size_t dropped() const { return dropped_; }
    /// Host bytes held by the rows (the figure the idle log line reports).
    size_t bytes() const { return rows_.capacity() * sizeof(HarmIdleRow); }

private:
    std::vector<HarmIdleRow> rows_;
    size_t dropped_ = 0;
};

/// The exact argmax of one vocabulary row, with the same rule as Verifier::window_logprobs (the first maximal id wins).
/// n_vocab must be > 0.
inline int64_t harm_idle_argmax(const float* row, int64_t n_vocab) {
    int64_t top = 0;
    for (int64_t v = 1; v < n_vocab; ++v)
        if (row[v] > row[top]) top = v;
    return top;
}

} // namespace strata::core
