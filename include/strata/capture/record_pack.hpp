// record_pack.hpp - the engine's writer of the capture ring's segment format (serve/capture_format.py is the reader and the spec of this
// file: docs/SPEC-capture.md "Storage").  Header-only and CPU-only, so the pure CPU test (tools/capture/capture_pack_test.cpp) can
// pack and check records without a GPU.
//
//   segment header:  "STRATACAP" | u32 version (1) | u32 json length | JSON {format, fingerprint, model, seq, created}
//   record:          u32 body length | u32 crc32 of the body | body
//   body:            u8 kind (4 = D, 3 = C) | u32 json length | JSON meta | the arrays, raw, in meta["arrays"] order
//   D meta:          {"req", "t", "ord", "layer", "reply", "arrays": [["ids", "i4", n], ["logits", "f4", n]]}
//                     (n is STRATA_CAPTURE_TAIL, default 32; "reply" is the per-reply id, LOOP-SIGNAL-2 §5.1 - records written
//                     before it lacked it and the reader tolerates that; 0 = a sample from outside a reply, the prompt's rows, which carry
//                     neither drafter state nor "chg").  The meta is extensible (LOOP-SIGNAL-2 §5.2, step 2):
//                     a record may also carry the per-window drafter state ("spec_ta", "spec_to": the reply's running
//                     accepted/offered draft counts; "spec_wa", "spec_wo": the last window's; "spec_c": the window's re-check
//                     confidence - the smallest drafter probability, or absent when the window had none; "spec_t": the
//                     window's timestamp) and the top-1 expert change-rate
//                     reduction ("chg": [changes, totals], cumulative per layer since the reply's start, LOOP-SIGNAL-2 §3)
//   C meta:          {"req", "t", "n", "produced", "reply", "every", "hidden", "layers": [...],
//                     "arrays": [["sums", "f4", Lc*hidden], ["counts", "i4", Lc]]}
//
// All numbers are little-endian.  The JSON holds only ASCII the engine writes itself (no escaping is needed: the request id and the
// fingerprint are checked by json_safe).
#pragma once
#include <cmath>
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
constexpr uint8_t kKindC = 3;                  // capture_format.KINDS["C"]
constexpr uint8_t kKindD2 = 6;                 // capture_format.KINDS["D2"]: the donor's second D stream (baby step 17)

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

/// The extensible meta of a D record beyond req/t/ord/layer/reply (LOOP-SIGNAL-2 §5.2, step 2): the per-window drafter
/// state the engine sets after each decode window's commit, and the on-device top-1 expert change-rate reduction.  Default:
/// neither field, and the record is byte-identical to one packed without them.
struct DExtras {
    bool spec = false;                 ///< the record carries the window's drafter state
    int64_t spec_ta = 0;               ///< the reply's running drafts accepted (its windows' sums since the reply's start)
    int64_t spec_to = 0;               ///< the reply's running drafts offered
    int64_t spec_wa = 0;               ///< the last window's accepted (the committed rows minus one)
    int64_t spec_wo = 0;               ///< the last window's offered (the window's rows minus one)
    double spec_c = std::nan("");      ///< the window's re-check confidence (the smallest drafter probability); NaN: the window had none
    double spec_t = 0;                 ///< the window's timestamp (seconds, when the engine set the state)
    bool chg = false;                  ///< the record carries the change-rate reduction
    uint64_t chg_changes = 0;          ///< sampled rows whose top-1 expert changed from the previous sampled row's (this layer)
    uint64_t chg_total = 0;            ///< sampled rows compared (this layer, since the reply's start; the reply's first
                                       ///< sample has nothing to compare with, so the rate is changes / (total - 1))
};

/// One D record (SPEC-capture section D): a sampled row's layer, its top-`n` ids and logits (n = STRATA_CAPTURE_TAIL, default
/// 32).  `req`, `t` (seconds), `ord` (the decode ordinal), `layer` and `reply` (the per-reply id, LOOP-SIGNAL-2 §5.1) go into
/// the meta; the two arrays are raw little-endian int32 ids and float32 logits, n each.  `x` adds the extensible fields
/// (DExtras: the drafter state and the change rate).  Appends to out.
inline void pack_d_record(std::vector<uint8_t>& out, const std::string& req, double t, uint32_t ord, int32_t layer,
                          uint64_t reply, const int32_t* ids, const float* logits, uint32_t n, const DExtras& x = DExtras()) {
    char json[800];
    char extra[256] = "";
    size_t el = 0;
    if (x.spec) {
        el += (size_t) std::snprintf(extra + el, sizeof extra - el, ",\"spec_ta\":%lld,\"spec_to\":%lld,\"spec_wa\":%lld,\"spec_wo\":%lld,\"spec_t\":%.3f",
                                     (long long) x.spec_ta, (long long) x.spec_to, (long long) x.spec_wa, (long long) x.spec_wo, x.spec_t);
        if (!std::isnan(x.spec_c)) el += (size_t) std::snprintf(extra + el, sizeof extra - el, ",\"spec_c\":%.6f", x.spec_c);
    }
    if (x.chg) el += (size_t) std::snprintf(extra + el, sizeof extra - el, ",\"chg\":[%llu,%llu]",
                                            (unsigned long long) x.chg_changes, (unsigned long long) x.chg_total);
    std::snprintf(json, sizeof json,
                  "{\"req\":\"%s\",\"t\":%.3f,\"ord\":%u,\"layer\":%d,\"reply\":%llu%s,\"arrays\":[[\"ids\",\"i4\",%u],[\"logits\",\"f4\",%u]]}",
                  req.c_str(), t, (unsigned) ord, (int) layer, (unsigned long long) reply, extra, (unsigned) n, (unsigned) n);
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

/// One D2 record (the donor's second D stream, baby step 17): the donor router's top-`n` ids and logits on the same sampled
/// decode rows as a D record, for the QDH row's donor layer.  The same body shape as D (kind 6, "D2" in capture_format.py),
/// with the donor's name in the meta ("donor", json_safe) and the same join keys: "ord" (the engine's decode ordinal) and
/// "reply" (the per-reply id), so a D2 record joins its reply's D records on (reply, ord).  `layer` is the DONOR's layer;
/// `host_layer` is the row's host layer (baby step 22: the offline translators read it from the record, not the spec).
inline void pack_d2_record(std::vector<uint8_t>& out, const std::string& req, double t, uint32_t ord, int32_t layer,
                           int32_t host_layer, uint64_t reply, const std::string& donor,
                           const int32_t* ids, const float* logits, uint32_t n) {
    char json[840];
    std::snprintf(json, sizeof json,
                  "{\"req\":\"%s\",\"t\":%.3f,\"ord\":%u,\"layer\":%d,\"host_layer\":%d,\"reply\":%llu,\"donor\":\"%s\","
                  "\"arrays\":[[\"ids\",\"i4\",%u],[\"logits\",\"f4\",%u]]}",
                  req.c_str(), t, (unsigned) ord, (int) layer, (int) host_layer, (unsigned long long) reply,
                  donor.c_str(), (unsigned) n, (unsigned) n);
    const std::string j(json);
    std::vector<uint8_t> body;
    body.push_back(kKindD2);
    put_u32(body, (uint32_t) j.size());
    put_raw(body, j.data(), j.size());
    put_raw(body, ids, sizeof(int32_t) * n);
    put_raw(body, logits, sizeof(float) * n);
    put_u32(out, (uint32_t) body.size());
    put_u32(out, crc32_bytes(body.data(), body.size()));
    out.insert(out.end(), body.begin(), body.end());
}

/// One C record (SPEC-capture section C): one answer's activation summaries.  `req` (the engine's answer id), `t` (seconds),
/// `n` (the rows accumulated into the sums), `produced` (the answer's emitted token count), `reply` (the per-reply id, the
/// same one this answer's D records carry), `every` (the layer interval),
/// `hidden` (the model's hidden size), `layers` (the n_captured captured layer ids, every-th from 0) and `counts` (n_captured
/// u32) go into the meta; the arrays are the raw little-endian fp32 sums [n_captured][hidden] (row-major, in `layers` order)
/// and the int32 counts [n_captured].  Appends to out.
inline void pack_c_record(std::vector<uint8_t>& out, const std::string& req, double t, uint64_t n, int64_t produced,
                          uint64_t reply, int every, int hidden, const int32_t* layers, int n_captured, const uint32_t* counts,
                          const float* sums) {
    // the layer list, as JSON: "layers":[0,4,8]
    std::string ls;
    ls.reserve((size_t) n_captured * 8);
    ls += '[';
    for (int i = 0; i < n_captured; ++i) {
        if (i) ls += ',';
        ls += std::to_string(layers[i]);
    }
    ls += ']';
    const uint64_t n_sums = (uint64_t) n_captured * (uint64_t) hidden;
    char json[1280];
    std::snprintf(json, sizeof json,
                  "{\"req\":\"%s\",\"t\":%.3f,\"n\":%llu,\"produced\":%lld,\"reply\":%llu,\"every\":%d,\"hidden\":%d,\"layers\":%s,"
                  "\"arrays\":[[\"sums\",\"f4\",%llu],[\"counts\",\"i4\",%d]]}",
                  req.c_str(), t, (unsigned long long) n, (long long) produced, (unsigned long long) reply, every, hidden, ls.c_str(),
                  (unsigned long long) n_sums, n_captured);
    const std::string j(json);
    std::vector<uint8_t> body;
    body.push_back(kKindC);
    put_u32(body, (uint32_t) j.size());
    put_raw(body, j.data(), j.size());
    put_raw(body, sums, sizeof(float) * n_sums);
    put_raw(body, counts, sizeof(uint32_t) * (size_t) n_captured);
    put_u32(out, (uint32_t) body.size());
    put_u32(out, crc32_bytes(body.data(), body.size()));
    out.insert(out.end(), body.begin(), body.end());
}

}  // namespace strata::capture
