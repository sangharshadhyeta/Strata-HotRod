// include/strata/core/capture_ring.hpp - a bounded byte ring for capture records (docs/SPEC-capture.md).
//
// Producers append WHOLE encoded records and never wait: a record that does not fit is dropped and counted (SPEC: "the
// sample is dropped and counted, never waited for").  One drain thread takes everything written so far and writes it
// out, between the producers' work, so the producer side never makes a system call.
//
// Only host memory and std::mutex are used here: no CUDA call, so it is safe to use from any host path (the CPU pool's
// dispatch, which runs inside a verify window's host callback).  Generic on purpose: the router samples (SPEC D) use the
// same ring.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace strata::core {

class CaptureRing {
public:
    explicit CaptureRing(size_t capacity_bytes) : buf_(capacity_bytes) {}
    CaptureRing(const CaptureRing&) = delete;
    CaptureRing& operator=(const CaptureRing&) = delete;

    /// Appends `n` bytes (one whole record) if they fit.  False (and counted in dropped()) when they do not: never waits.
    bool put(const uint8_t* p, size_t n) {
        std::lock_guard<std::mutex> lk(mu_);
        if (n == 0 || n > buf_.size() - used_) {
            ++dropped_;
            return false;
        }
        const size_t first = std::min(n, buf_.size() - head_);
        std::memcpy(buf_.data() + head_, p, first);
        std::memcpy(buf_.data(), p + first, n - first);
        head_ = (head_ + n) % buf_.size();
        used_ += n;
        return true;
    }

    /// Moves everything written so far into `out` (in order) and frees the ring.  Returns the bytes taken.
    size_t take(std::vector<uint8_t>& out) {
        std::lock_guard<std::mutex> lk(mu_);
        out.resize(used_);
        const size_t first = std::min(used_, buf_.size() - tail_);
        std::memcpy(out.data(), buf_.data() + tail_, first);
        std::memcpy(out.data() + first, buf_.data(), used_ - first);
        tail_ = (tail_ + used_) % buf_.size();
        const size_t taken = used_;
        used_ = 0;
        return taken;
    }

    uint64_t dropped() const {
        std::lock_guard<std::mutex> lk(mu_);
        return dropped_;
    }

private:
    mutable std::mutex mu_;
    std::vector<uint8_t> buf_;
    size_t head_ = 0, tail_ = 0, used_ = 0;
    uint64_t dropped_ = 0;
};

}  // namespace strata::core
