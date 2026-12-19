// Strata. src/dsv41/ds4_standin_req.hpp - S14: the stand-in strictness a request may declare (host only: no GPU, no model).
//
// A request can carry two keys (the server's "strata_standin" object becomes them): standin_floor=<0..9> (the first router rank whose pick may be
// replaced by a resident stand-in; lower = looser, 9 = none) and standin_mult=<0..8> (a factor on the stand-ins' budget, w x gap <= budget x
// mult).  The engine NEVER reads the strictness from the prompt: only these two keys.  Absent = today's behaviour, byte for byte.
//
// What a request may ask is bounded by the operator's ceilings (environment, read once per request):
//   STRATA_REQ_STANDIN_MIN_FLOOR   the lowest floor a request may ask for (default: the engine's own floor = no loosening allowed)
//   STRATA_REQ_STANDIN_MAX_MULT    the largest budget factor a request may ask for (default 1 = no loosening allowed)
// A value outside what is allowed is clamped and said (a note for the caller's stderr line), never accepted silently.  Stricter than the
// default (a higher floor, a factor below 1) is always allowed within the absolute range.
//
// The pure parts are here so the self-test (DS4_STANDIN_REQ_SELFTEST=1|2, or tests/dsv41/ds4_standin_req_selftest.cpp) can run them:
// parsing a key's value, resolving it against the ceilings, and applying / restoring the per-request setting on a stand-in block.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace strata::ds4::standin_req {

constexpr int kAbsent = -1;            // no floor asked
constexpr int kFloorMax = 9;           // above the last rank (8 picks, ranks 0-7): no pick is replaced
constexpr float kMultAbsent = -1.0f;   // no factor asked
constexpr float kMultHard = 8.0f;      // the absolute ceiling of the factor, whatever the environment says
constexpr float kMultDefault = 1.0f;
constexpr float kEps = 1e-6f;

/// The operator's bounds: the engine's own floor and the two ceilings.
struct Limits {
    int def_floor = 0;
    int min_floor = 0;     // the lowest floor a request may ask for (<= def_floor in effect)
    float max_mult = 1.0f; // the largest factor (>= 1 in effect)
};

/// What a request asked (absent fields keep kAbsent / kMultAbsent).
struct Asked {
    int floor = kAbsent;
    float mult = kMultAbsent;
};

/// What the request will run with.
struct Applied {
    int floor = 0;
    float mult = kMultDefault;
    bool active = false;    // true: differs from the default (the engine changes its block and says so)
    bool clamped = false;   // true: an asked value was moved into the allowed range or dropped
};

/// A whole decimal integer in [lo, hi] (the whole text is the number); false and `out` untouched for anything else.  A bare atoi would read
/// "abc" as 0, the loosest floor.
inline bool parse_int(const std::string& s, int lo, int hi, int& out) {
    if (s.empty()) return false;
    char* e = nullptr;
    const long v = std::strtol(s.c_str(), &e, 10);
    if (e == s.c_str() || *e != '\0' || v < (long) lo || v > (long) hi) return false;
    out = (int) v;
    return true;
}

/// A finite real number (the whole text is the number); NaN and infinity are refused.  Range is the caller's (resolve clamps).
inline bool parse_real(const std::string& s, float& out) {
    if (s.empty()) return false;
    char* e = nullptr;
    const double v = std::strtod(s.c_str(), &e);
    if (e == s.c_str() || *e != '\0' || !std::isfinite(v)) return false;
    out = (float) v;
    return true;
}

/// The limits from the engine's floor and the two ceilings' texts (nullptr = unset).  A ceiling that does not parse is ignored (the safe default).
inline Limits limits_from(int def_floor, const char* min_floor_text, const char* max_mult_text) {
    Limits l;
    l.def_floor = std::max(0, std::min(kFloorMax, def_floor));
    l.min_floor = l.def_floor;
    l.max_mult = kMultDefault;
    int mf = 0;
    if (min_floor_text != nullptr && parse_int(min_floor_text, 0, kFloorMax, mf)) l.min_floor = std::min(mf, l.def_floor);
    float mm = 0.0f;
    if (max_mult_text != nullptr && parse_real(max_mult_text, mm)) l.max_mult = std::max(kMultDefault, std::min(kMultHard, mm));
    return l;
}

/// The limits as the environment gives them.
inline Limits limits_from_env(int def_floor) {
    return limits_from(def_floor, std::getenv("STRATA_REQ_STANDIN_MIN_FLOOR"), std::getenv("STRATA_REQ_STANDIN_MAX_MULT"));
}

/// The asked values against the limits.  `note` (optional) gets one sentence per value that was moved.  The result's `active` is false when the
/// request ends up with the engine's own settings (nothing to apply).
inline Applied resolve(const Asked& a, const Limits& lim, std::string* note) {
    Applied r;
    r.floor = lim.def_floor;
    r.mult = kMultDefault;
    auto say = [&](const std::string& s) {
        r.clamped = true;
        if (note != nullptr) *note += (note->empty() ? "" : "; ") + s;
    };
    if (a.floor != kAbsent) {
        const int lo = std::min(lim.min_floor, lim.def_floor);
        int f = a.floor;
        if (f < lo) {
            say("standin_floor " + std::to_string(a.floor) + " is below the allowed " + std::to_string(lo) + " (STRATA_REQ_STANDIN_MIN_FLOOR), using " + std::to_string(lo));
            f = lo;
        } else if (f > kFloorMax) {
            say("standin_floor " + std::to_string(a.floor) + " is above " + std::to_string(kFloorMax) + ", using " + std::to_string(kFloorMax));
            f = kFloorMax;
        }
        r.floor = f;
    }
    if (a.mult != kMultAbsent) {
        const float hi = std::max(kMultDefault, std::min(kMultHard, lim.max_mult));
        float m = a.mult;
        char b[160];
        if (!std::isfinite(m) || m < 0.0f) {
            std::snprintf(b, sizeof b, "standin_mult %g is not a number from 0 up, using 1", (double) m);
            say(b);
            m = kMultDefault;
        } else if (m > hi) {
            std::snprintf(b, sizeof b, "standin_mult %g is above the allowed %g (STRATA_REQ_STANDIN_MAX_MULT), using %g", (double) m, (double) hi, (double) hi);
            say(b);
            m = hi;
        }
        r.mult = m;
    }
    r.active = r.floor != lim.def_floor || std::fabs(r.mult - kMultDefault) > kEps;
    return r;
}

/// The two fields of the engine's stand-in block that a request changes (the device block's floor and budget, or a host copy of them).
struct Block {
    int floor = 0;
    float budget = 0.0f;
};

/// The per-request setting: begin() gives the block the request runs with, end() the block to put back.  One request at a time (the engine reads
/// one command at a time); a second begin() while one is active keeps the first one's saved values, so end() always restores the default.
struct Session {
    bool active = false;
    Block saved;
    /// `cur` is the block as it is now (the engine's floor and the tuner's current budget).
    Block begin(const Applied& a, const Block& cur) {
        if (!active) {
            saved = cur;
            active = true;
        }
        Block b;
        b.floor = a.floor;
        b.budget = saved.budget * a.mult;
        return b;
    }
    /// The block to put back; the session is inactive afterwards (a call without begin() returns `saved` as it is: the caller checks `active` first).
    Block end() {
        active = false;
        return saved;
    }
};

/// One line for the request's log: what it ran with.
inline std::string describe(const Applied& a, const Limits& lim) {
    char b[220];
    std::snprintf(b, sizeof b, "stand-in strictness: floor %d (engine default %d), budget x%g (default 1); ceilings: floor >= %d, budget x <= %g",
                  a.floor, lim.def_floor, (double) a.mult, std::min(lim.min_floor, lim.def_floor), (double) lim.max_mult);
    return b;
}

/// DS4_STANDIN_REQ_SELFTEST: the pure parts on built-in cases; one line per check, then PASS or FAIL.  Returns true on PASS.
inline bool selftest() {
    int fails = 0;
    auto check = [&](bool ok, const char* what) {
        std::fprintf(stderr, "ds4 STANDIN-REQ-SELFTEST: %s: %s\n", ok ? "ok  " : "FAIL", what);
        if (!ok) ++fails;
    };
    // parsing: only whole numbers in range; text, empty, trailing junk, NaN, infinity are refused
    int iv = 77;
    float fv = 77.0f;
    check(parse_int("4", 0, kFloorMax, iv) && iv == 4, "parse_int accepts 4");
    iv = 77;
    check(!parse_int("abc", 0, kFloorMax, iv) && iv == 77, "parse_int refuses text (atoi would give 0, the loosest floor)");
    check(!parse_int("", 0, kFloorMax, iv) && !parse_int("3x", 0, kFloorMax, iv) && !parse_int("10", 0, kFloorMax, iv) && !parse_int("-1", 0, kFloorMax, iv),
          "parse_int refuses empty, trailing junk, out of range");
    check(parse_real("2.5", fv) && std::fabs(fv - 2.5f) < 1e-6f, "parse_real accepts 2.5");
    check(!parse_real("nan", fv) && !parse_real("inf", fv) && !parse_real("1.0z", fv) && !parse_real("", fv), "parse_real refuses nan, inf, junk, empty");
    // limits: the default ceilings allow no loosening; a bad ceiling text is ignored
    const Limits d = limits_from(3, nullptr, nullptr);
    check(d.def_floor == 3 && d.min_floor == 3 && d.max_mult == 1.0f, "default ceilings: no loosening allowed");
    const Limits bad = limits_from(3, "zzz", "nan");
    check(bad.min_floor == 3 && bad.max_mult == 1.0f, "an unreadable ceiling keeps the safe default");
    const Limits lo = limits_from(3, "1", "2.5");
    check(lo.min_floor == 1 && std::fabs(lo.max_mult - 2.5f) < 1e-6f, "ceilings from the environment's texts");
    const Limits hard = limits_from(3, "0", "100");
    check(hard.max_mult == kMultHard, "the factor ceiling is capped at the absolute 8");
    // resolve: absent = default and inactive
    Asked none;
    std::string note;
    Applied a = resolve(none, lo, &note);
    check(!a.active && !a.clamped && a.floor == 3 && a.mult == 1.0f && note.empty(), "no field: the default, nothing active, no note");
    // within the ceiling
    Asked ask;
    ask.floor = 1;
    ask.mult = 2.0f;
    note.clear();
    a = resolve(ask, lo, &note);
    check(a.active && !a.clamped && a.floor == 1 && std::fabs(a.mult - 2.0f) < 1e-6f && note.empty(), "floor 1 x2 within the ceilings: applied as asked");
    // beyond the ceiling: clamped and said
    ask.floor = 0;
    ask.mult = 6.0f;
    note.clear();
    a = resolve(ask, lo, &note);
    check(a.active && a.clamped && a.floor == 1 && std::fabs(a.mult - 2.5f) < 1e-6f && !note.empty(), "floor 0 x6 beyond the ceilings: clamped to 1 x2.5, with a note");
    // with the default ceilings a loosening request is brought back to the default (inactive) and said
    note.clear();
    a = resolve(ask, d, &note);
    check(!a.active && a.clamped && a.floor == 3 && a.mult == 1.0f && !note.empty(), "default ceilings: a loosening request runs as the default, with a note");
    // stricter than the default is allowed, up to the absolute range
    ask.floor = 6;
    ask.mult = 0.5f;
    note.clear();
    a = resolve(ask, d, &note);
    check(a.active && !a.clamped && a.floor == 6 && std::fabs(a.mult - 0.5f) < 1e-6f, "stricter than the default (floor 6, x0.5): allowed");
    ask.floor = 12;
    ask.mult = kMultAbsent;
    note.clear();
    a = resolve(ask, d, &note);
    check(a.clamped && a.floor == kFloorMax && !note.empty(), "floor above 9 is clamped to 9, with a note");
    // a field equal to the default is not active
    ask.floor = 3;
    ask.mult = 1.0f;
    note.clear();
    a = resolve(ask, lo, &note);
    check(!a.active && !a.clamped, "a field equal to the default changes nothing");
    // a negative or NaN factor is dropped to the default, with a note
    ask.floor = kAbsent;
    ask.mult = std::nanf("");
    note.clear();
    a = resolve(ask, lo, &note);
    check(!a.active && a.clamped && a.mult == 1.0f && !note.empty(), "a NaN factor runs as 1, with a note");
    // apply and restore on a block: the next request starts from the default, even after a clamped or repeated begin
    Block blk;
    blk.floor = 3;
    blk.budget = 0.1f;
    const Block original = blk;
    Session ses;
    ask.floor = 1;
    ask.mult = 2.0f;
    a = resolve(ask, lo, nullptr);
    blk = ses.begin(a, blk);
    check(ses.active && blk.floor == 1 && std::fabs(blk.budget - 0.2f) < 1e-6f, "begin: the block holds the request's floor and budget x factor");
    blk = ses.begin(a, blk);   // (a second begin while active must not save the loosened block as the default)
    check(std::fabs(blk.budget - 0.2f) < 1e-6f, "a second begin does not compound the factor");
    blk = ses.end();
    check(!ses.active && blk.floor == original.floor && blk.budget == original.budget, "end: the default block is back, exactly");
    // the next request, no field: nothing to begin; the block is the original
    check(!resolve(none, lo, nullptr).active, "the next request without a field is inactive");
    std::fprintf(stderr, "ds4 STANDIN-REQ-SELFTEST: %s (%d failed)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0;
}

}  // namespace strata::ds4::standin_req
