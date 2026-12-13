// record_pack.hpp - the engine's writer of the capture ring's segment format (serve/capture_format.py is the reader and the spec of this
// file: docs/SPEC-capture.md "Storage").  Header-only and CPU-only, so the pure CPU test (tools/capture/capture_pack_test.cpp) can
// pack and check records without a GPU.
//
//   segment header:  "STRATACAP" | u32 version (1) | u32 json length | JSON {format, fingerprint, model, seq, created}
//   record:          u32 body length | u32 crc32 of the body | body
//   body:            u8 kind (4 = D) | u32 json length | JSON meta | the arrays, raw, in meta["arrays"] order
//   D meta:          {"req", "t", "ord", "layer", "arrays": [["ids", "i4", 32], ["logits", "f4", 32]]}
//
// All numbers are little-endian.  The JSON holds only ASCII the engine writes itself (no escaping is needed: the request id and the
// fingerprint are checked by json_safe).
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "capture records are little-endian: the engine's raw array copies assume a little-endian host"
#endif

namespace strata::capture {

constexpr char kSegMagic[] = "STRATACAP";       // 9 bytes, no terminator written
constexpr uint32_t kFormatVersion = 1;         // capture_format.VERSION
constexpr uint8_t kKindD = 4;                  // capture_format.KINDS["D"]

inline uint32_t crc32_bytes(const uint8_t* p, size_t n) {
    static const auto table = [] {
        std::vector<uint32_t> t(256);
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[i] = c;
        }
        return t;
    }();
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) c = table[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

/// True for the ASCII the engine writes into JSON strings unescaped: letters, digits and - _ . : (no quotes, backslashes or controls).
inline bool json_safe(const std::string& s) {
    for (unsigned char c : s) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '-' || c == '_' || c == '.' || c == ':';
        if (!ok) return false;
    }
    return true;
}

inline void put_u32(std::vector<uint8_t>& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
}

inline void put_raw(std::vector<uint8_t>& out, const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    out.insert(out.end(), b, b + n);
}

/// The segment header for a new segment file.  fingerprint and model must be json_safe (the caller checks).
inline std::vector<uint8_t> segment_header(const std::string& fingerprint, const std::string& model, uint32_t seq, double created) {
    char json[512];
    std::snprintf(json, sizeof json,
                  "{\"format\":%u,\"fingerprint\":\"%s\",\"model\":\"%s\",\"seq\":%u,\"created\":%.3f}",
                  (unsigned) kFormatVersion, fingerprint.c_str(), model.c_str(), (unsigned) seq, created);
    const std::string j(json);
    std::vector<uint8_t> out;
    put_raw(out, kSegMagic, 9);
    put_u32(out, kFormatVersion);
    put_u32(out, (uint32_t) j.size());
    put_raw(out, j.data(), j.size());
    return out;
}

/// One D record (SPEC-capture section D): a sampled row's layer, its top-32 ids and logits.  `req`, `t` (seconds), `ord` (the decode
/// ordinal) and `layer` go into the meta; the two arrays are raw little-endian int32 ids and float32 logits, n each.  Appends to out.
inline void pack_d_record(std::vector<uint8_t>& out, const std::string& req, double t, uint32_t ord, int32_t layer, const int32_t* ids,
                          const float* logits, uint32_t n) {
    char json[512];
    std::snprintf(json, sizeof json,
                  "{\"req\":\"%s\",\"t\":%.3f,\"ord\":%u,\"layer\":%d,\"arrays\":[[\"ids\",\"i4\",%u],[\"logits\",\"f4\",%u]]}",
                  req.c_str(), t, (unsigned) ord, (int) layer, (unsigned) n, (unsigned) n);
    const std::string j(json);
    std::vector<uint8_t> body;
    body.push_back(kKindD);
    put_u32(body, (uint32_t) j.size());
    put_raw(body, j.data(), j.size());
    put_raw(body, ids, sizeof(int32_t) * n);
    put_raw(body, logits, sizeof(float) * n);
    put_u32(out, (uint32_t) body.size());
    put_u32(out, crc32_bytes(body.data(), body.size()));
    out.insert(out.end(), body.begin(), body.end());
}

}  // namespace strata::capture
