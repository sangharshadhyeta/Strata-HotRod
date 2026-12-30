// capture_act_pack_test.cpp - pure CPU test of the engine's kind-C record packing (include/strata/capture/record_pack.hpp)
// against the layout serve/capture_format.py reads.  No GPU, no CUDA.  Build and run by hand (g++, not the project's build):
//
//   g++ -std=c++20 -O1 -I include tools/capture/capture_act_pack_test.cpp -o /tmp/capa_pack_test
//   /tmp/capa_pack_test <segment path> [hex]
//
// It packs one C record (the answer's activation summaries: 3 captured layers every 4th of 40, hidden 8, one row summed
// into each layer's sum, counts 5) into a segment file at <segment path> (named eng-<8 digits>-<8 digits>.cap so
// serve/capture_read.py finds it), unpacks it again with its own reader, and prints "ok".  With the word "hex" it prints
// the record's bytes (for serve/test_capture.py's golden record).
#include "strata/capture/record_pack.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::capture;

static int fail(const char* what) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    return 1;
}

static uint32_t get_u32(const uint8_t* p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

int main(int argc, char** argv) {
    if (argc < 2) return fail("usage: capture_act_pack_test <segment path> [hex]");

    // the answer: layers 0, 4, 8 (every 4th of 40), hidden 8, 5 rows summed into each layer's sum, 6 produced tokens
    const int32_t layers[3] = {0, 4, 8};
    const uint32_t counts[3] = {5, 5, 5};
    float sums[3 * 8];
    for (int l = 0; l < 3; ++l)
        for (int i = 0; i < 8; ++i) sums[l * 8 + i] = (float) (l * 100 + i) - 1.5f;   // fixed, so the Python test can pin the bytes

    std::vector<uint8_t> seg = segment_header("fp-test", "qwen-test", 0, 1000.0);
    std::vector<uint8_t> rec;
    pack_c_record(rec, "e1-2-0", 1000.5, 5, 6, 7, 4, 8, layers, 3, counts, sums);
    seg.insert(seg.end(), rec.begin(), rec.end());

    // the reader: header, then the record (u32 length, u32 crc, body; body = kind, u32 json length, json, arrays)
    if (std::memcmp(seg.data(), kSegMagic, 9) != 0) return fail("magic");
    if (get_u32(seg.data() + 9) != kFormatVersion) return fail("version");
    const uint32_t hlen = get_u32(seg.data() + 13);
    const size_t pos = 17 + hlen;
    const uint32_t blen = get_u32(seg.data() + pos);
    const uint32_t crc = get_u32(seg.data() + pos + 4);
    const uint8_t* body = seg.data() + pos + 8;
    if (crc32_bytes(body, blen) != crc) return fail("record crc");
    if (body[0] != kKindC) return fail("kind code");
    const uint32_t jlen = get_u32(body + 1);
    const std::string json((const char*) body + 5, jlen);
    const std::string want = "\"req\":\"e1-2-0\",\"t\":1000.500,\"n\":5,\"produced\":6,\"reply\":7,\"every\":4,\"hidden\":8,"
                             "\"layers\":[0,4,8],\"arrays\":[[\"sums\",\"f4\",24],[\"counts\",\"i4\",3]]}";
    if (json.find(want) == std::string::npos) { std::fprintf(stderr, "FAIL: meta json: %s\n", json.c_str()); return 1; }
    const uint8_t* arr = body + 5 + jlen;
    if (std::memcmp(arr, sums, sizeof sums) != 0) return fail("sums bytes");
    if (std::memcmp(arr + sizeof sums, counts, sizeof counts) != 0) return fail("counts bytes");
    if (pos + 8 + blen != seg.size()) return fail("trailing bytes");

    FILE* f = std::fopen(argv[1], "wb");
    if (f == nullptr) return fail("open segment");
    std::fwrite(seg.data(), 1, seg.size(), f);
    std::fclose(f);

    if (argc > 2 && std::string(argv[2]) == "hex") {
        for (uint8_t b : rec) std::printf("%02x", b);
        std::printf("\n");
    }
    std::printf("ok\n");
    return 0;
}