// src/core/capture_cold.cpp - record E of the capture: cold-expert samples (docs/SPEC-capture.md; header capture_cold.hpp).
#include "strata/core/capture_cold.hpp"

#include "strata/capture/capture_writer.hpp"   // reply_id(): the per-reply id the E record carries (LOOP-SIGNAL-2 §5.1)
#include "strata/core/capture_ring.hpp"
#include "strata/kernels/f16_bits.hpp"   // the tree's proven round-to-nearest-even f32 -> fp16 conversion

#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>

#include <csignal>
#include <signal.h>
#include <unistd.h>

namespace strata::core {
namespace {

static_assert(std::endian::native == std::endian::little, "the record's arrays are little-endian raw bytes");

constexpr uint8_t kKindE = 5;                       // serve/capture_format.py: KINDS["E"]
constexpr uint64_t kColdEveryDefault = 64;          // SPEC: a sampled 1-in-64 of the SSD-read experts
constexpr size_t kRingBytes = size_t(8) << 20;      // 8 MiB: about 800 records of ~10 KB (2560 x 2 x 2 bytes + meta), a few seconds of samples
constexpr int kDrainPollMs = 5;                     // the drain thread's pause when the ring is empty (it is not on the decode path)

struct ColdConfig {
    bool on = false;
    int fd = -1;
    uint64_t every = kColdEveryDefault;
    std::atomic<uint64_t> seen{0};                  // cold entries seen (the 1-in-N counter: a host atomic, the CPU path is not in a graph)
    std::unique_ptr<CaptureRing> ring;
};

void ignore_sigpipe() {   // a server that stops reading must not kill the engine: the write fails, the ring fills and drops
    struct sigaction cur {};
    if (sigaction(SIGPIPE, nullptr, &cur) == 0 && cur.sa_handler == SIG_DFL) std::signal(SIGPIPE, SIG_IGN);
}

bool write_all(int fd, const uint8_t* p, size_t n) {
    while (n > 0) {
        const ssize_t w = ::write(fd, p, n);
        if (w < 0) return false;
        p += w;
        n -= (size_t) w;
    }
    return true;
}

void drain_loop(int fd, CaptureRing* ring) {
    std::vector<uint8_t> buf;
    for (;;) {
        if (ring->take(buf) == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(kDrainPollMs));
            continue;
        }
        if (!write_all(fd, buf.data(), buf.size())) return;   // the server is gone: later samples fill the ring and are dropped
    }
}

// Fills `k` from the environment.  Anything unusable leaves it off (one line says so: a silent off would hide a typo).
void configure(ColdConfig& k) {
    const char* on = std::getenv("STRATA_CAPTURE");
    const char* fdv = std::getenv("STRATA_CAPTURE_FD");
    if (on == nullptr || on[0] != '1') return;
    if (fdv == nullptr || fdv[0] == '\0') return;   // the engine's own run, not the server's: nothing to write to
    char* end = nullptr;
    const long fd = std::strtol(fdv, &end, 10);
    if (end == fdv || *end != '\0' || fd < 0) {
        std::fprintf(stderr, "[strata] capture: STRATA_CAPTURE_FD=%s is not a file descriptor; the cold-expert samples are off\n", fdv);
        return;
    }
    if (const char* ev = std::getenv("STRATA_CAPTURE_COLD_EVERY")) {
        char* e2 = nullptr;
        const long long n = std::strtoll(ev, &e2, 10);
        if (e2 == ev || *e2 != '\0' || n < 1) {
            std::fprintf(stderr, "[strata] capture: STRATA_CAPTURE_COLD_EVERY=%s is not a count of 1 or more; the cold-expert samples are off\n", ev);
            return;
        }
        k.every = (uint64_t) n;
    }
    ignore_sigpipe();
    k.fd = (int) fd;
    k.ring = std::make_unique<CaptureRing>(kRingBytes);
    k.on = true;
    std::thread(drain_loop, k.fd, k.ring.get()).detach();   // lives with the process
}

ColdConfig& config() {
    static ColdConfig c;
    static const bool once = [] { configure(c); return true; }();
    (void) once;
    return c;
}

uint32_t crc32_of(const uint8_t* p, size_t n) {   // zlib's CRC-32 (reflected 0xEDB88320), as capture_format's zlib.crc32
    static const auto table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
        return t;
    }();
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) c = table[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

void put_u32(std::vector<uint8_t>& v, uint32_t x) {
    for (int i = 0; i < 4; ++i) v.push_back((uint8_t) (x >> (8 * i)));
}

}  // namespace

bool cold_capture_on() { return config().on; }

uint16_t cold_to_half(float f) {
    // The tree's proven round-to-nearest-even f32 -> fp16 conversion (include/strata/kernels/f16_bits.hpp, checked
    // against numpy's float16 oracle).  `_Float16` is not portable: gcc < 12 on x86-64 and MSVC do not have the type,
    // so this file would not compile on those toolchains.  Same bits, same rounding.
    return strata::kernels::f16_from_f32(f);
}

std::vector<uint8_t> cold_pack_frame(int64_t layer, int64_t expert, int64_t token, int64_t standin, bool standin_rule_on,
                                     const uint16_t* x, int64_t n_x, const uint16_t* y, int64_t n_y) {
    // no stand-in rule: there is no stand-in, whatever the caller passed (-1, and the record says "off")
    const long long sv = standin_rule_on ? (long long) standin : -1LL;
    char json[352];
    const int jn = std::snprintf(json, sizeof json,
                                 "{\"layer\":%lld,\"expert\":%lld,\"token\":%lld,\"reply\":%llu,\"standin\":%lld,\"standin_rule\":\"%s\","
                                 "\"n_embd\":%lld,\"n_out\":%lld,"
                                 "\"arrays\":[[\"x\",\"f2\",%lld],[\"y\",\"f2\",%lld]]}",
                                 (long long) layer, (long long) expert, (long long) token,
                                 (unsigned long long) strata::capture::reply_id(), sv, standin_rule_on ? "device" : "off",
                                 (long long) n_x, (long long) n_y, (long long) n_x, (long long) n_y);
    std::vector<uint8_t> body;
    body.reserve(1 + 4 + (size_t) jn + 2 * ((size_t) n_x + (size_t) n_y));
    body.push_back(kKindE);
    put_u32(body, (uint32_t) jn);
    body.insert(body.end(), json, json + jn);
    for (int64_t i = 0; i < n_x; ++i) { body.push_back((uint8_t) (x[i] & 0xFFu)); body.push_back((uint8_t) (x[i] >> 8)); }
    for (int64_t i = 0; i < n_y; ++i) { body.push_back((uint8_t) (y[i] & 0xFFu)); body.push_back((uint8_t) (y[i] >> 8)); }
    std::vector<uint8_t> frame;
    frame.reserve(8 + body.size());
    put_u32(frame, (uint32_t) body.size());
    put_u32(frame, crc32_of(body.data(), body.size()));
    frame.insert(frame.end(), body.begin(), body.end());
    return frame;
}

void cold_capture_sample(int64_t layer, int64_t expert, int64_t token, int64_t standin, bool standin_rule_on, const float* x,
                         int64_t n_x, const float* y, int64_t n_y) {
    ColdConfig& c = config();
    if (!c.on) return;
    if (c.seen.fetch_add(1, std::memory_order_relaxed) % c.every != 0) return;
    std::vector<uint16_t> xh((size_t) n_x), yh((size_t) n_y);
    for (int64_t i = 0; i < n_x; ++i) xh[(size_t) i] = cold_to_half(x[i]);
    for (int64_t i = 0; i < n_y; ++i) yh[(size_t) i] = cold_to_half(y[i]);
    const std::vector<uint8_t> frame =
        cold_pack_frame(layer, expert, token, standin, standin_rule_on, xh.data(), n_x, yh.data(), n_y);
    c.ring->put(frame.data(), frame.size());   // never waits: a full ring drops the sample (CaptureRing counts it)
}

}  // namespace strata::core
