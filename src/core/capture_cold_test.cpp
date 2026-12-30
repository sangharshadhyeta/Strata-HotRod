// src/core/capture_cold_test.cpp - CPU-only test of the cold-expert record packing (capture_cold.cpp) against the layout
// serve/capture_format.py reads.  No GPU, no model: built with g++ directly (see the Python test that pins the same golden bytes).
//
//   g++ -std=c++20 -O1 -I include src/core/capture_cold_test.cpp src/core/capture_cold.cpp -o /tmp/cold_test -lpthread
//   /tmp/cold_test            (exit 0 = every check passed; prints the golden frame's hex)
#include "strata/core/capture_cold.hpp"
#include "strata/core/capture_ring.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

uint32_t u32(const std::vector<uint8_t>& v, size_t at) {
    return (uint32_t) v[at] | ((uint32_t) v[at + 1] << 8) | ((uint32_t) v[at + 2] << 16) | ((uint32_t) v[at + 3] << 24);
}

std::string hex(const std::vector<uint8_t>& v) {
    static const char* d = "0123456789abcdef";
    std::string s;
    for (uint8_t b : v) { s += d[b >> 4]; s += d[b & 15]; }
    return s;
}

// zlib's CRC-32, written independently of capture_cold.cpp, to check the frame's crc field
uint32_t crc32_ref(const uint8_t* p, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        c ^= p[i];
        for (int b = 0; b < 8; ++b) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
    }
    return c ^ 0xFFFFFFFFu;
}

}  // namespace

int main() {
    // fp16 bit patterns (IEEE binary16, round to nearest even)
    check(strata::core::cold_to_half(1.0f) == 0x3C00, "1.0 -> 0x3C00");
    check(strata::core::cold_to_half(-2.0f) == 0xC000, "-2.0 -> 0xC000");
    check(strata::core::cold_to_half(0.5f) == 0x3800, "0.5 -> 0x3800");
    check(strata::core::cold_to_half(65504.0f) == 0x7BFF, "65504 -> 0x7BFF (largest finite)");
    check(strata::core::cold_to_half(2049.0f) == 0x6800, "2049 -> 0x6800 (ties to even: 2048)");
    check(strata::core::cold_to_half(0.0f) == 0x0000, "0 -> 0x0000");

    // the CRC reference itself: "123456789" -> 0xCBF43926 (the standard check value)
    const std::vector<uint8_t> nine = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    check(crc32_ref(nine.data(), nine.size()) == 0xCBF43926u, "crc32 reference check value");

    const uint16_t xs[4] = {0x3C00, 0xC000, 0x3800, 0x0000};
    const uint16_t ys[4] = {0x7BFF, 0x6800, 0x0000, 0x3C00};
    std::vector<uint8_t> f = strata::core::cold_pack_frame(3, 17, 0, -1, false, xs, 4, ys, 4);   // golden: stand-in rule off
    const uint32_t body_len = u32(f, 0), crc = u32(f, 4);
    check(f.size() == 8 + body_len, "frame length = 8 + body length");
    check(crc == crc32_ref(f.data() + 8, body_len), "frame crc is the body's crc32");
    // body: kind 5, u32 json length, json, x (4 x 2 bytes), y (4 x 2 bytes)
    check(f[8] == 5, "kind code 5 (E)");
    const uint32_t jn = u32(f, 9);
    const std::string json((const char*) f.data() + 13, jn);
    const std::string want_json =
        "{\"layer\":3,\"expert\":17,\"token\":0,\"reply\":0,\"standin\":-1,\"standin_rule\":\"off\",\"n_embd\":4,\"n_out\":4,\"arrays\":[[\"x\",\"f2\",4],[\"y\",\"f2\",4]]}";
    check(json == want_json, "meta json (reply 0: no reply_begin ran in this test)");
    const size_t xo = 13 + jn;
    check(f.size() == xo + 16, "x then y bytes after the json");
    check(f[xo] == 0x00 && f[xo + 1] == 0x3C, "x[0] little-endian 0x3C00");
    check(f[xo + 4] == 0x00 && f[xo + 5] == 0x38, "x[2] little-endian 0x3800");
    check(f[xo + 8] == 0xFF && f[xo + 9] == 0x7B, "y[0] little-endian 0x7BFF");
    check(body_len == f.size() - 8, "body length field");

    // a float row through the float entry point: sample is taken only when STRATA_CAPTURE is on (off here: no write, no crash)
    const float x[3] = {1.0f, -2.0f, 0.5f};
    const float y[3] = {2049.0f, 0.0f, 1.0f};
    strata::core::cold_capture_sample(0, 0, 0, -1, false, x, 3, y, 3);
    check(!strata::core::cold_capture_on(), "off without STRATA_CAPTURE=1 and STRATA_CAPTURE_FD");

    // the stand-in field: a rule-on record carries the stand-in id and says "device"; a rule-off record says "off" and
    // is -1 whatever the caller passed (the stand-in is the device rule's: with the rule off there is none)
    const std::vector<uint8_t> on42 = strata::core::cold_pack_frame(3, 17, 0, 42, true, xs, 4, ys, 4);
    const uint32_t jn_on = u32(on42, 9);
    const std::string json_on((const char*) on42.data() + 13, jn_on);
    check(json_on.find("\"standin\":42,\"standin_rule\":\"device\"") != std::string::npos, "rule on: standin 42 and \"device\"");
    const std::vector<uint8_t> off42 = strata::core::cold_pack_frame(3, 17, 0, 42, false, xs, 4, ys, 4);
    const std::string json_off((const char*) off42.data() + 13, u32(off42, 9));
    check(json_off.find("\"standin\":-1,\"standin_rule\":\"off\"") != std::string::npos, "rule off: standin forced to -1 and \"off\"");
    check(off42 == f, "rule off with any standin equals the golden frame byte for byte");
    const std::vector<uint8_t> neg = strata::core::cold_pack_frame(3, 17, 0, -1, true, xs, 4, ys, 4);
    check(std::string((const char*) neg.data() + 13, u32(neg, 9)).find("\"standin\":-1,\"standin_rule\":\"device\"") != std::string::npos,
          "rule on, no candidate: standin -1 and \"device\"");

    // the ring: whole records, in order, a full ring drops and counts
    strata::core::CaptureRing ring(f.size() * 2);
    check(ring.put(f.data(), f.size()), "first record fits");
    check(ring.put(f.data(), f.size()), "second record fits");
    check(!ring.put(f.data(), f.size()), "third record does not fit: dropped");
    check(ring.dropped() == 1, "one drop counted");
    std::vector<uint8_t> out;
    check(ring.take(out) == 2 * f.size(), "take returns both records");
    check(out.size() == 2 * f.size() && std::memcmp(out.data(), f.data(), f.size()) == 0, "records in order");
    check(ring.put(f.data(), f.size()), "space is free again after take");

    // a size that wraps the ring's end is copied in two parts and comes back whole
    std::vector<uint8_t> small(7, 0xAB);
    strata::core::CaptureRing wrap(10);
    wrap.put(small.data(), 7);
    std::vector<uint8_t> tmp;
    wrap.take(tmp);                       // tail/head now at 7
    std::vector<uint8_t> five = {1, 2, 3, 4, 5};
    check(wrap.put(five.data(), 5), "record that wraps fits");
    check(wrap.take(tmp) == 5 && tmp == five, "wrapped record comes back intact");

    std::printf("%s\n", hex(f).c_str());
    if (failures == 0) std::printf("capture_cold_test: all checks passed\n");
    return failures == 0 ? 0 : 1;
}
