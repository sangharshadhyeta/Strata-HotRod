// capture_pack_test.cpp - pure CPU test of the engine's record packing (include/strata/capture/record_pack.hpp) against the layout that
// serve/capture_format.py reads.  No GPU, no CUDA.  Build and run by hand (g++, not the project's build):
//
//   g++ -std=c++20 -O1 -I include tools/capture/capture_pack_test.cpp -o /tmp/capd_pack_test
//   /tmp/capd_pack_test <segment path> [hex]
//
// It checks the CRC-32 vector, packs four D records with known ids and logits into a segment file at <segment path>
// (named eng-<8 digits>-<8 digits>.cap so serve/capture_read.py finds it) - three at the default top-32 with the per-reply
// id, one at a wider tail (STRATA_CAPTURE_TAIL=64, LOOP-SIGNAL-2 §5.4) - plus a fifth with the extensible meta (the
// per-window drafter state and the change-rate reduction, LOOP-SIGNAL-2 §5.2/§3), unpacks them again with its own reader,
// and prints "ok".  With the word "hex" it prints the bytes of the first record (for serve/test_capture.py's golden record).
#include "strata/capture/record_pack.hpp"
#include "strata/kernels/capture_router.hpp"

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
    if (argc < 2) return fail("usage: capture_pack_test <segment path> [hex]");

    // CRC-32 check value (IEEE, as zlib.crc32): "123456789" -> 0xCBF43926
    const char* check = "123456789";
    if (crc32_bytes((const uint8_t*) check, 9) != 0xCBF43926u) return fail("crc32 check value");

    // the sample: 32 ids (descending by logit) and their logits, fixed so the Python test can pin the golden bytes
    constexpr int kN = strata::kernels::kCaptureTopK;
    static_assert(kN == 32, "the spec's top-32");
    int32_t ids[kN];
    float logits[kN];
    for (int i = 0; i < kN; ++i) {
        ids[i] = 511 - 3 * i;
        logits[i] = 0.5f * (float) i - 3.0f;
    }
    // the wider-tail sample (STRATA_CAPTURE_TAIL=64): 64 ids and logits, the same rule past the top-32
    constexpr int kN2 = 64;
    static int32_t ids2[kN2];
    static float logits2[kN2];
    for (int i = 0; i < kN2; ++i) {
        ids2[i] = i < kN ? ids[i] : 511 - 3 * i;
        logits2[i] = i < kN ? logits[i] : 0.5f * (float) i - 3.0f;
    }

    std::vector<uint8_t> seg = segment_header("fp-test", "qwen-test", 0, 1000.0);
    std::vector<uint8_t> golden;
    for (int r = 0; r < 3; ++r) {
        std::vector<uint8_t> rec;
        pack_d_record(rec, "e1-2", 1000.5 + r, 64u * (uint32_t) (r + 1), 3 + r, (uint64_t) (r + 1), ids, logits, kN);
        if (r == 0) golden = rec;
        seg.insert(seg.end(), rec.begin(), rec.end());
    }
    {
        std::vector<uint8_t> rec;   // the wider tail: reply 4, n = 64
        pack_d_record(rec, "e1-2", 1003.5, 256, 3, 4, ids2, logits2, kN2);
        seg.insert(seg.end(), rec.begin(), rec.end());
    }
    // the extensible meta (step 2): the per-window drafter state (LOOP-SIGNAL-2 §5.2, with the reply's running sums) and
    // the change-rate reduction (§3)
    std::vector<uint8_t> rec5;
    DExtras x5;
    x5.spec = true;
    x5.spec_ta = 12;
    x5.spec_to = 15;
    x5.spec_wa = 3;
    x5.spec_wo = 4;
    x5.spec_c = 0.875;
    x5.spec_t = 1004.25;
    x5.chg = true;
    x5.chg_changes = 7;
    x5.chg_total = 12;
    pack_d_record(rec5, "e1-2", 1004.5, 512, 3, 5, ids, logits, kN, x5);
    seg.insert(seg.end(), rec5.begin(), rec5.end());

    // the reader: header, then records (u32 length, u32 crc, body; body = kind, u32 json length, json, arrays)
    if (std::memcmp(seg.data(), kSegMagic, 9) != 0) return fail("magic");
    if (get_u32(seg.data() + 9) != kFormatVersion) return fail("version");
    const uint32_t hlen = get_u32(seg.data() + 13);
    size_t pos = 17 + hlen;
    for (int r = 0; r < 3; ++r) {
        const uint32_t blen = get_u32(seg.data() + pos);
        const uint32_t crc = get_u32(seg.data() + pos + 4);
        const uint8_t* body = seg.data() + pos + 8;
        if (crc32_bytes(body, blen) != crc) return fail("record crc");
        if (body[0] != kKindD) return fail("kind code");
        const uint32_t jlen = get_u32(body + 1);
        const std::string json((const char*) body + 5, jlen);
        const std::string want = "\"layer\":" + std::to_string(3 + r) + ",\"reply\":" + std::to_string(r + 1) +
                                 ",\"arrays\":[[\"ids\",\"i4\",32],[\"logits\",\"f4\",32]]}";
        if (json.find(want) == std::string::npos) return fail("meta json");
        const uint8_t* arr = body + 5 + jlen;
        if (std::memcmp(arr, ids, sizeof ids) != 0) return fail("ids bytes");
        if (std::memcmp(arr + sizeof ids, logits, sizeof logits) != 0) return fail("logits bytes");
        pos += 8 + blen;
    }
    {
        // the wider-tail record: 64 ids then 64 logits, and the meta says n = 64
        const uint32_t blen = get_u32(seg.data() + pos);
        const uint32_t crc = get_u32(seg.data() + pos + 4);
        const uint8_t* body = seg.data() + pos + 8;
        if (crc32_bytes(body, blen) != crc) return fail("wide record crc");
        if (body[0] != kKindD) return fail("wide record kind");
        const uint32_t jlen = get_u32(body + 1);
        const std::string json((const char*) body + 5, jlen);
        const std::string want = "\"reply\":4,\"arrays\":[[\"ids\",\"i4\",64],[\"logits\",\"f4\",64]]}";
        if (json.find(want) == std::string::npos) return fail("wide record meta json");
        const uint8_t* arr = body + 5 + jlen;
        if (std::memcmp(arr, ids2, sizeof ids2) != 0) return fail("wide ids bytes");
        if (std::memcmp(arr + sizeof ids2, logits2, sizeof logits2) != 0) return fail("wide logits bytes");
        pos += 8 + blen;
    }
    {
        // the extensible-meta record: the drafter state and the change rate, and the arrays after them
        const uint32_t blen = get_u32(seg.data() + pos);
        const uint32_t crc = get_u32(seg.data() + pos + 4);
        const uint8_t* body = seg.data() + pos + 8;
        if (crc32_bytes(body, blen) != crc) return fail("extras record crc");
        if (body[0] != kKindD) return fail("extras record kind");
        const uint32_t jlen = get_u32(body + 1);
        const std::string json((const char*) body + 5, jlen);
        const std::string want = "\"spec_ta\":12,\"spec_to\":15,\"spec_wa\":3,\"spec_wo\":4,\"spec_t\":1004.250,"
                                 "\"spec_c\":0.875000,\"chg\":[7,12],"
                                 "\"arrays\":[[\"ids\",\"i4\",32],[\"logits\",\"f4\",32]]}";
        if (json.find(want) == std::string::npos) { std::fprintf(stderr, "FAIL: extras record meta json: %s\n", json.c_str()); return 1; }
        const uint8_t* arr = body + 5 + jlen;
        if (std::memcmp(arr, ids, sizeof ids) != 0) return fail("extras ids bytes");
        if (std::memcmp(arr + sizeof ids, logits, sizeof logits) != 0) return fail("extras logits bytes");
        pos += 8 + blen;
    }
    if (pos != seg.size()) return fail("trailing bytes");

    FILE* f = std::fopen(argv[1], "wb");
    if (f == nullptr) return fail("open segment");
    std::fwrite(seg.data(), 1, seg.size(), f);
    std::fclose(f);

    if (argc > 2 && std::string(argv[2]) == "hex") {
        for (uint8_t b : golden) std::printf("%02x", b);
        std::printf("\n");
    }
    std::printf("ok\n");
    return 0;
}
