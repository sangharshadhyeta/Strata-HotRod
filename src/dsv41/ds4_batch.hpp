// --batch on the DeepSeek engine, stage 2 (docs/BATCH-ds-stage2.md): two slots, one conversation's state each, decoded in
// turn.  This header holds the parts that need no GPU (tests/dsv41/batch_test.cpp): the switches that cannot run with
// two slots, the BGEN / BSTOP lines, and the batch slots' own expert profile.
#pragma once

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

namespace strata::ds4::batch {

constexpr int kSlots = 2;
constexpr int kSets = kSlots + 1;   // the states: the batch slots and the main one
constexpr int kMain = kSlots;       // the main one's number

inline bool set_nonzero(const char* v) { return v != nullptr && *v != 0 && std::strcmp(v, "0") != 0; }

// The opt-in switches that are on (`get`: getenv) and learn across conversations or make choices that depend on the request's
// own history: with any of them the engine does not start with --batch.  Empty: none.
// STRATA_STANDIN (the decode stand-ins) is NOT here: the Qwen engine reads it with no batch gate (src/core/verify.cpp:465-467),
// so its stand-ins run in batch windows, and the decode rule acts on one token per step, which is what a slot is. Its learners
// are refused below, or switched off at the batch start (ds4_main.cpp: DS4_MASK defaults to learn when STRATA_STANDIN is on).
template <class Get>
std::vector<std::string> refused_env(Get get) {
    static const char* const k[] = {
        "STRATA_PREFILL_STANDIN", "DS4_MASK_RESIDENT", "DS4_STANDIN_LEARN",
        "DS4_STANDIN_BALANCE", "DS4_SUBFIT", "DS4_SWAP_SECOND_PASS", "STRATA_LOWRANK", "STRATA_DS4_DISK_SKIP_W",
        "DS4_LAYER_LIVE", "DS4_LAYER_SHARE", "DS4_LAYER_LEARN", "DS4_LAYER_SUB", "DS4_ROLLBACK", "STRATA_ROLLBACK", "DS4_KV_REFRESH",
        "DS4_RING", "DS4_LEND", "STRATA_LA_LEARN", "DS4_CHUNK_LEARN"};
    std::vector<std::string> on;
    for (const char* n : k)
        if (set_nonzero(get(n))) on.push_back(n);
    // DS4_MASK=<p> is a fixed fraction of the profile's least-used experts, masked by a static rule (no learning): it runs in batch.
    // DS4_MASK=learn learns from the request's flips and stays refused.
    const char* mask = get("DS4_MASK");
    if (mask != nullptr && std::strcmp(mask, "learn") == 0) on.push_back("DS4_MASK=learn");
    const char* pick = get("DS4_PICK");   // (the adaptive path model learns from timings)
    if (pick != nullptr && std::strcmp(pick, "adaptive") == 0) on.push_back("DS4_PICK=adaptive");
    return on;
}

// "BGEN <slot> <max_new> <rest>": slot, max_new and the rest (it starts with its space).  False: not that.
inline bool parse_bgen(const std::string& line, int& slot, long long& max_new, std::string& rest) {
    if (line.rfind("BGEN ", 0) != 0) return false;
    const char* p = line.c_str() + 5;
    char* e1 = nullptr;
    const long b = std::strtol(p, &e1, 10);
    if (e1 == p || *e1 != ' ') return false;
    char* e2 = nullptr;
    const long long mn = std::strtoll(e1, &e2, 10);
    if (e2 == e1 || *e2 != ' ' || b < 0 || b >= kSlots || mn < 1) return false;
    slot = (int) b;
    max_new = mn;
    rest = e2;
    return true;
}

// "BSTOP <slot>": the slot, or -1
inline int parse_bstop(const std::string& line) {
    if (line.rfind("BSTOP ", 0) != 0) return -1;
    const char* p = line.c_str() + 6;
    char* e = nullptr;
    const long b = std::strtol(p, &e, 10);
    return e != p && b >= 0 && b < kSlots ? (int) b : -1;
}

// The expert profile --batch places by and saves to: "<profile>.batch2", so a batch start never changes what a
// one-at-a-time start learned.  The first time it starts from a copy of the profile (and of the files beside it).
inline std::string own_profile(const std::string& base) {
    const std::string own = base + ".batch2";
    for (const char* side : {"", ".slots", ".by-miss"}) {
        std::error_code ec;
        if (!std::filesystem::exists(own + side, ec) && std::filesystem::exists(base + side, ec))
            std::filesystem::copy_file(base + side, own + side, ec);
    }
    return own;
}

}  // namespace strata::ds4::batch
