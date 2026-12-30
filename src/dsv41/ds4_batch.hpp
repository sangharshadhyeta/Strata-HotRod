// --batch on the DeepSeek engine (docs/BATCH-ds-*.md): N slots (N from the command line, 2 or more), one conversation's state each,
// decoded in turn.  State numbers: 0 .. N-1 are the batch slots, N is the main one (0 without --batch: there is one state).
// Nothing here fixes N: the slot count comes from --batch, and what limits it is the memory that is free at start (Model::load
// computes that; largest_slots / largest_cells below are the arithmetic).  This header holds the parts that need no GPU
// (tests/dsv41/batch_test.cpp): the parsers, the expert profile's name and the fit arithmetic.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

namespace strata::ds4::batch {

// The rows one combined window (Model::step_rows) takes at most: its per-row buffers are kWin rows (ds4_kernels.cuh: kWin = 16,
// the window's token capacity; ds4_model.cu asserts that this equals kWin).  A combined window with more rows is not run.
constexpr int kCombinedRows = 16;

inline bool set_nonzero(const char* v) { return v != nullptr && *v != 0 && std::strcmp(v, "0") != 0; }

// The number of states for N slots: the N slots and the main one.  N = 0 (no batch): one state, the main one.
inline int states(int slots) { return slots > 0 ? slots + 1 : 1; }
// The main state's number: N (0 without batch).
inline int main_state(int slots) { return slots > 0 ? slots : 0; }

// The number as the start lines say it: "two" for 2 (as they always have), the digits otherwise.
inline std::string words(int n) {
    static const char* const w[] = {"zero", "one", "two"};
    return n >= 0 && n <= 2 ? w[n] : std::to_string(n);
}

// "--batch N" as the engine reads it (a whole number; it is checked against the memory at start, not here).
inline bool parse_slots(const char* v, long long& n) {
    if (v == nullptr || *v == 0) return false;
    char* e = nullptr;
    const long long x = std::strtoll(v, &e, 10);
    if (e == v || *e != 0) return false;
    n = x;
    return true;
}

// The opt-in switches that are on (`get`: getenv) that the batch engine does not run: with any of them the engine does not start with
// --batch. Empty: every feature runs with --batch (per slot, or as a shared learner with accounting: docs/BATCH-ds-features.md).
template <class Get>
std::vector<std::string> refused_env(Get get) {
    (void) get;
    return {};
}

// "BGEN <slot> <max_new> <rest>": slot (0 .. slots-1), max_new and the rest (it starts with its space).  False: not that.
inline bool parse_bgen(const std::string& line, int slots, int& slot, long long& max_new, std::string& rest) {
    if (line.rfind("BGEN ", 0) != 0) return false;
    const char* p = line.c_str() + 5;
    char* e1 = nullptr;
    const long b = std::strtol(p, &e1, 10);
    if (e1 == p || *e1 != ' ') return false;
    char* e2 = nullptr;
    const long long mn = std::strtoll(e1, &e2, 10);
    if (e2 == e1 || *e2 != ' ' || b < 0 || b >= slots || mn < 1) return false;
    slot = (int) b;
    max_new = mn;
    rest = e2;
    return true;
}

// "BSTOP <slot>": the slot (0 .. slots-1), or -1
inline int parse_bstop(const std::string& line, int slots) {
    if (line.rfind("BSTOP ", 0) != 0) return -1;
    const char* p = line.c_str() + 6;
    char* e = nullptr;
    const long b = std::strtol(p, &e, 10);
    return e != p && b >= 0 && b < slots ? (int) b : -1;
}

// The expert profile --batch places by and saves to: "<profile>.batch<N>" (N = 2: ".batch2", as before), so a batch start never
// changes what a one-at-a-time start learned.  The first time it starts from a copy of the profile (and of the files beside it).
inline std::string own_profile(const std::string& base, int slots) {
    const std::string own = base + ".batch" + std::to_string(slots);
    for (const char* side : {"", ".slots", ".by-miss"}) {
        std::error_code ec;
        if (!std::filesystem::exists(own + side, ec) && std::filesystem::exists(base + side, ec))
            std::filesystem::copy_file(base + side, own + side, ec);
    }
    return own;
}

// The memory of a state, in bytes: `fixed` (what does not depend on its length: the layers' rings and compressor groups) and
// `per_cell` (what grows with its tokens: the sources' compressed rows, about cells / ratio rows each).  A state of `cells`
// tokens takes fixed + per_cell * cells.

// The largest number of states of `cells` tokens that fit in `avail` bytes (0 when none does).
inline long long largest_slots(uint64_t avail, uint64_t fixed, double per_cell, int64_t cells) {
    const double one = (double) fixed + per_cell * (double) cells;
    if (one <= 0.0) return 0;
    return (long long) ((double) avail / one);
}

// The longest state (at most `max_cells` tokens) that `n` states fit in `avail` bytes: -1 when even an empty one does not.
inline int64_t largest_cells(uint64_t avail, int64_t n, uint64_t fixed, double per_cell, int64_t max_cells) {
    if (n <= 0) return max_cells;
    const double room = (double) avail / (double) n - (double) fixed;
    if (room < 0.0) return -1;
    if (per_cell <= 0.0) return max_cells;
    const double c = room / per_cell;
    return c >= (double) max_cells ? max_cells : (int64_t) c;
}

}  // namespace strata::ds4::batch
