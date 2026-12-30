// Strata. src/dsv41/ds4_penalty.hpp - the repetition / frequency / presence penalties of a DeepSeek request, with no GPU in it.
//
// GEN keys (serve/server.py's sampling_keys sends them): penalty_repeat=F, penalty_freq=F, penalty_present=F, penalty_last_n=N,
// and pen_from=N (a continued request: its reply began at prompt token N).  The semantics are the Qwen engine's (repo
// Strata-edge0, branch next): include/strata/kernels/sampler.hpp and src/kernels/cuda/sampler.cu (apply_penalties, the bitmap
// count), the reply-only window of 566ea9da1 (#4590, STRATA_PENALTY_PROMPT=1 = the old window), the window cap of
// src/program/generate.cpp (kPenaltyWindowCap).  The device side is src/dsv41/vendor/sampler.cu (apply_penalties in
// sampler_kernel and sampler_greedy_kernel); this header is the pure part: the arithmetic, the window rows, the validation
// and a self-test (DS4_PEN_SELFTEST=1).  See docs/PENALTIES-ds.md.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "strata/kernels/sampler.hpp"   // Qwen's penalty_counts_prompt / penalty_window_from (host-only inline functions)

namespace strata::ds4::penalty {

constexpr int kWindowCap = 4096;     ///< the longest window (main's kPenaltyWindowCap): a penalty_last_n above it is cut to it
constexpr float kIdentity = 1.0f;    ///< penalty_repeat 1 is no penalty (the logit is divided by 1)

/// One request's penalties.  Off unless active(): a window of 0 or the identity values leaves every logit as it was.
struct Params {
    int last_n = 0;                  ///< the window: the last last_n tokens of the request's history (0: off)
    float repeat = kIdentity;        ///< > 0: a logit <= 0 is multiplied by it, a logit > 0 divided by it (once, when the token occurs)
    float freq = 0.0f;               ///< subtracted once per occurrence in the window
    float present = 0.0f;            ///< subtracted once when the token occurs in the window at all (a flag, not a count)

    /// true when the penalties change any logit: the only test the serve path makes before it copies a window to the device
    bool active() const { return last_n > 0 && (repeat != kIdentity || freq != 0.0f || present != 0.0f); }
};

/// penalty_last_n as the engine takes it: negative or absent is 0 (off), above kWindowCap is kWindowCap.
inline int window_len(long long n) {
    if (n <= 0) return 0;
    return n > kWindowCap ? kWindowCap : (int) n;
}

/// A penalty_repeat value the engine can use: finite and above 0 (0 would divide by zero, a negative flips the sign of every penalty).
inline bool usable_repeat(float v) { return std::isfinite(v) && v > 0.0f; }
/// A penalty_freq / penalty_present value the engine can use: finite (the server only sends 0 or more; main takes any finite value).
inline bool usable_additive(float v) { return std::isfinite(v); }

/// penalty_counts_prompt: STRATA_PENALTY_PROMPT=1 counts the whole prompt; any other value (or none) is the reply-only default.
inline bool counts_prompt(const char* env) { return strata::kernels::penalty_counts_prompt(env); }

/// The first index of the request's prompt ids the history counts (main's pen_gen0).  By default the window starts at the LAST
/// prompt token, the one the first decode step feeds in, and holds the reply after it: the prompt's own tokens, earlier
/// assistant turns included, are not counted (#4590).  counts_prompt: the whole prompt.  pen_from = N (>= 0): starts at N when
/// that is earlier (a continued request whose reply began at N).
inline size_t history_start(size_t n_prompt, bool whole_prompt, long long pen_from) {
    if (n_prompt == 0) return 0;
    size_t s = strata::kernels::penalty_window_from(n_prompt - 1, whole_prompt);   // Qwen: 0 when the whole prompt counts, else the last prompt token
    if (pen_from >= 0 && (size_t) pen_from < s) s = (size_t) pen_from;
    return s;
}

/// The count of `v` in window[0..n).  The window's -1 padding never equals a token id, so it is never counted.
inline int count_in(const int32_t* window, int n, int32_t v) {
    int c = 0;
    for (int i = 0; i < n; ++i)
        if (window[i] == v) ++c;
    return c;
}

/// One logit's penalty given the occurrences `count` of its token in the window.  Transcribed from the engine's
/// apply_penalties: count 0 returns the logit itself (bit for bit); the repeat penalty multiplies a logit <= 0 and divides a
/// logit > 0; then the frequency penalty (count x freq) and the presence penalty (freq of presence: count > 0) are subtracted.
inline float apply(float logit, int count, const Params& p) {
    if (count <= 0) return logit;
    if (logit <= 0.0f) logit *= p.repeat;
    else logit /= p.repeat;
    logit -= (float) count * p.freq + (count > 0 ? 1.0f : 0.0f) * p.present;
    return logit;
}

/// The window one pick reads: the last n entries of `seq` (the request's history, oldest first) right-aligned in out[0..n), with
/// -1 in the unused front slots.  n is the Params' last_n (> 0).
inline void window_row(const std::vector<int32_t>& seq, int n, int32_t* out) {
    const size_t avail = seq.size() < (size_t) n ? seq.size() : (size_t) n;
    const size_t front = (size_t) n - avail;
    for (size_t i = 0; i < front; ++i) out[i] = -1;
    for (size_t j = 0; j < avail; ++j) out[front + j] = seq[seq.size() - avail + j];
}

/// Host reference of the whole row: every logit v in [0, V) gets apply(logit, count of v in the window, p).  Not used by the engine
/// (the device kernels do it); the self-test checks the arithmetic and the greedy pick against it.
inline void apply_row(float* logits, int V, const int32_t* window, int n, const Params& p) {
    for (int v = 0; v < V; ++v) logits[v] = apply(logits[v], count_in(window, n, (int32_t) v), p);
}

/// DS4_PEN_SELFTEST=1 (GPU-free): the arithmetic on hand-computed values, the window's edges, the start of the history, the value
/// checks, and "zero penalties change nothing".  Prints one line per check and PASS or FAIL.  Returns true on PASS.
inline bool selftest() {
    int fails = 0, checks = 0;
    auto check = [&](const char* name, bool ok) {
        ++checks;
        if (!ok) ++fails;
        std::printf("  %-58s %s\n", name, ok ? "ok" : "FAIL");
    };
    auto close_to = [](float a, float b) { return std::fabs(a - b) <= 1e-5f; };

    Params rep;
    rep.last_n = 4;
    rep.repeat = 1.5f;
    check("repeat divides a positive logit (2.0 / 1.5)", close_to(apply(2.0f, 1, rep), 2.0f / 1.5f));
    check("repeat multiplies a negative logit (-2.0 * 1.5 = -3.0)", close_to(apply(-2.0f, 1, rep), -3.0f));
    check("repeat multiplies a zero logit (stays 0)", apply(0.0f, 2, rep) == 0.0f);
    check("repeat is applied once, not per occurrence", close_to(apply(2.0f, 3, rep), 2.0f / 1.5f));

    Params fp;
    fp.last_n = 4;
    fp.freq = 0.5f;
    fp.present = 1.0f;
    check("freq x count plus presence (2.0 - (3*0.5 + 1) = -0.5)", close_to(apply(2.0f, 3, fp), -0.5f));
    check("presence term is a flag: count 2 -> 1.0, count 5 -> -0.5", close_to(apply(3.0f, 2, fp), 1.0f) &&
                                                                  close_to(apply(3.0f, 5, fp), -0.5f));
    Params pres;
    pres.last_n = 4;
    pres.present = 1.0f;
    check("presence alone (3.0 - 1 = 2.0), count 1 == count 2", close_to(apply(3.0f, 1, pres), 2.0f) && close_to(apply(3.0f, 2, pres), 2.0f));
    check("count 0 returns the logit bit for bit", apply(1.25f, 0, rep) == 1.25f && apply(-7.5f, 0, fp) == -7.5f);

    // window edges: seq = [5, 7, 5, 9]
    const std::vector<int32_t> seq = {5, 7, 5, 9};
    int32_t w[8];
    window_row(seq, 2, w);
    check("window of 2 is the last two tokens [5, 9]", w[0] == 5 && w[1] == 9);
    check("window of 2 counts 5 once", count_in(w, 2, 5) == 1 && count_in(w, 2, 7) == 0);
    window_row(seq, 4, w);
    check("window of 4 counts 5 twice", count_in(w, 4, 5) == 2);
    window_row(seq, 8, w);
    check("window longer than the history: -1 front, history right-aligned",
          w[0] == -1 && w[3] == -1 && w[4] == 5 && w[5] == 7 && w[6] == 5 && w[7] == 9 && count_in(w, 8, 9) == 1);
    const std::vector<int32_t> none;
    window_row(none, 3, w);
    check("empty history: the whole window is padding", w[0] == -1 && w[1] == -1 && w[2] == -1);

    // greedy pick with a penalty: logits [0.5, 3.0, 2.9, -1.0], token 1 was in the window
    float logits[4] = {0.5f, 3.0f, 2.9f, -1.0f};
    const int32_t win1[2] = {1, 1};
    Params greedy;
    greedy.last_n = 2;
    greedy.repeat = 1.2f;
    int plain = 0;
    for (int v = 1; v < 4; ++v)
        if (logits[v] > logits[plain]) plain = v;
    apply_row(logits, 4, win1, 2, greedy);
    int pen = 0;
    for (int v = 1; v < 4; ++v)
        if (logits[v] > logits[pen]) pen = v;
    check("greedy: unpenalised argmax is token 1", plain == 1);
    check("greedy: the penalised argmax is token 2 (3.0 / 1.2 = 2.5 < 2.9)", pen == 2 && close_to(logits[1], 2.5f));

    // zero penalties: inactive, and the logits are bit-identical after the row
    Params zero;
    zero.last_n = 64;
    float z[4] = {0.5f, -3.0f, 2.9f, 1.0f};
    float z0[4];
    std::memcpy(z0, z, sizeof z);
    apply_row(z, 4, win1, 2, zero);
    check("zero penalties (repeat 1, freq 0, present 0): not active", !zero.active());
    check("zero penalties leave the row bit for bit", std::memcmp(z, z0, sizeof z) == 0);
    Params no_window = rep;
    no_window.last_n = 0;
    check("window 0 is off even with a repeat penalty", !no_window.active());
    check("a repeat penalty with a window is active", rep.active());

    // validation and the window / history parameters
    check("penalty_last_n: negative -> 0, huge -> cap, 64 -> 64",
          window_len(-3) == 0 && window_len(100000) == kWindowCap && window_len(64) == 64);
    check("penalty_repeat: NaN, inf, 0 and -1 are not usable; 1.2 is",
          !usable_repeat(NAN) && !usable_repeat(INFINITY) && !usable_repeat(0.0f) && !usable_repeat(-1.0f) && usable_repeat(1.2f));
    check("penalty_freq / penalty_present: NaN and inf are not usable", !usable_additive(NAN) && !usable_additive(-INFINITY) && usable_additive(0.5f));
    check("history starts at the last prompt token (n 10 -> 9)", history_start(10, false, -1) == 9);
    check("STRATA_PENALTY_PROMPT=1 counts the whole prompt (0)", history_start(10, true, -1) == 0);
    check("pen_from=4 starts at 4; pen_from past the last token starts at 9", history_start(10, false, 4) == 4 && history_start(10, false, 20) == 9);
    check("STRATA_PENALTY_PROMPT: '1' counts, '0' and absent do not", counts_prompt("1") && !counts_prompt("0") && !counts_prompt(nullptr));

    std::printf("DS4_PEN_SELFTEST %s (%d of %d checks)\n", fails == 0 ? "PASS" : "FAIL", checks - fails, checks);
    return fails == 0;
}

}  // namespace strata::ds4::penalty
