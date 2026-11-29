// Strata. src/dsv41/ds4_paired_test.hpp - the DeepSeek engine's paired sequential test for the on-line tuners (host logic, no CUDA).
//
// Port of the Qwen engine's include/strata/core/paired_test.hpp (commit 8d788837a, "the budget and mask tests move only on a paired
// sequential win") with the cut guard (f4dcc9ddd change 4) and the margin test's explore veto (5839758f1 H2).
//
// A test compares a candidate arm with the base arm over adjacent interleaved runs.  Two runs (one per arm) are a PAIR; each pair gives
// d = ln(rate_cand / rate_base).  The test moves to the candidate only when the mean of d is above the minimum effect delta with ~97.7%
// confidence (mean - 2 se > delta), keeps the base when the mean is below it with the same confidence (mean + 2 se < delta) or at the pair
// cap, and otherwise continues.  A quality veto (flips per token), a cut guard (re-checks per token) and, for the margin test, an explore
// veto end the test as a keep.  Self-contained, so the unit test and DS4_TUNE_SELFTEST run the same code the tuner runs.
#pragma once

#include <algorithm>
#include <cmath>

namespace strata::ds4::paired {

// Welford mean and variance over the pair differences.
struct PairStats {
    long long n = 0;
    double mean = 0.0;
    double m2 = 0.0;
    void add(double d) {
        ++n;
        const double dl = d - mean;
        mean += dl / (double) n;
        m2 += dl * (d - mean);
    }
    double var() const { return n > 1 ? m2 / (double) (n - 1) : 0.0; }
    double se() const { return n > 1 ? std::sqrt(var() / (double) n) : 0.0; }
};

// The rule of one kind of test.
struct Rule {
    long long min_pairs;   // no decision before this many pairs
    long long cap;         // at this many pairs without a decision: keep
    double delta;          // the minimum effect, ln(1 + min effect)
    double z;
};

enum class Verdict { Continue, Move, Keep };
enum class Reason { None, Move, BelowDelta, Cap, Quality, Cuts };

// A run is kRunTokens decode tokens (the tuner's kAutoRun); a pair is two runs, so one arm sees kRunTokens tokens per pair.
// DeepSeek decodes one token per step, where the Qwen engine's runs are windows of several tokens: the pair minimum here keeps a test as
// long as the point test of before was in TOKENS (400 per arm = 50 pairs), so the quality gate (200 tokens per arm) and the learned clean
// ceiling (400 tokens per arm) still act; the paired rule decides after that, and extends an unclear test up to the cap.
constexpr long long kRunTokens = 8;
constexpr long long kBudgetMinPairs = 50, kBudgetCapPairs = 160;   // 400 .. 1280 tokens per arm
constexpr long long kMaskMinPairs = 50, kMaskCapPairs = 240;       // 400 .. 1920 tokens per arm (the point test of before ran 1600)
constexpr double kMinEffectDefault = 0.03;                         // STRATA_TUNE_MIN_EFFECT: a move needs 3% more speed
constexpr double kZ = 2.0;                                         // one-sided ~97.7% for each look, conservative for the repeated looks
constexpr long long kExploreMinRc = 16;                            // the margin test's explore veto needs this many explore cuts in the candidate

inline Rule budget_rule(double min_effect) { return Rule{kBudgetMinPairs, kBudgetCapPairs, std::log(1.0 + min_effect), kZ}; }
inline Rule mask_rule(double min_effect) { return Rule{kMaskMinPairs, kMaskCapPairs, std::log(1.0 + min_effect), kZ}; }

// The per-pair value.  False (no pair) when a rate is not positive: a run with no tokens or no wall time.
inline bool pair_diff(double tok_base, double secs_base, double tok_cand, double secs_cand, double& d) {
    if (!(tok_base > 0.0) || !(secs_base > 0.0) || !(tok_cand > 0.0) || !(secs_cand > 0.0)) return false;
    d = std::log((tok_cand / secs_cand) / (tok_base / secs_base));
    return true;
}

// Wilson score bounds of f successes in n trials at z = 1.645 (the 90% two-sided interval the tuners use).
inline void wilson90(long long f, long long n, double& lo, double& hi) {
    if (n <= 0) {
        lo = 0.0;
        hi = 1.0;
        return;
    }
    const double z = 1.645, z2 = z * z, nn = (double) n, p = (double) f / nn;
    const double centre = p + z2 / (2.0 * nn);
    const double half = z * std::sqrt(p * (1.0 - p) / nn + z2 / (4.0 * nn * nn));
    const double den = 1.0 + z2 / nn;
    lo = (centre - half) / den;
    hi = (centre + half) / den;
}

// The quality veto on flips per token.  It needs >= min_tok tokens in both arms; then it blocks when the candidate's Wilson lower bound
// exceeds the base's upper bound, or when its point rate exceeds 1.5 times the base's with >= min_flips flips.  True: the candidate is blocked.
inline bool quality_veto(long long flips_base, long long tok_base, long long flips_cand, long long tok_cand, long long min_tok,
                         long long min_flips) {
    if (tok_base < min_tok || tok_cand < min_tok) return false;
    double base_lo = 0.0, base_hi = 0.0, cand_lo = 0.0, cand_hi = 0.0;
    wilson90(flips_base, tok_base, base_lo, base_hi);
    wilson90(flips_cand, tok_cand, cand_lo, cand_hi);
    const double pb = (double) flips_base / (double) tok_base;
    const double pc = (double) flips_cand / (double) tok_cand;
    return cand_lo > base_hi || (pc > 1.5 * pb && flips_cand >= min_flips);
}

// The cut guard: the candidate's re-checks per token.  Blocked when the candidate's Wilson 90% lower bound exceeds twice the base's upper
// bound.  Needs >= min_tok tokens in both arms (else not blocked).
inline bool cut_veto(long long cuts_base, long long tok_base, long long cuts_cand, long long tok_cand, long long min_tok) {
    if (tok_base < min_tok || tok_cand < min_tok) return false;
    double base_lo = 0.0, base_hi = 0.0, cand_lo = 0.0, cand_hi = 0.0;
    wilson90(std::min(cuts_base, tok_base), tok_base, base_lo, base_hi);
    wilson90(std::min(cuts_cand, tok_cand), tok_cand, cand_lo, cand_hi);
    return cand_lo > 2.0 * base_hi;
}

// The margin test's explore veto: the candidate arm's explore flip rate has a Wilson 90% lower bound above the larger of the control's upper
// bound and the base arm's explore upper bound (the rows it stopped re-checking flip above noise).  Needs >= min_rc explore cuts in the
// candidate arm; else not blocked.
inline bool explore_veto(long long xfl_base, long long xrc_base, long long xfl_cand, long long xrc_cand, double ctrl_hi, long long min_rc) {
    if (xrc_cand < min_rc) return false;
    double b_lo = 0.0, b_hi = 0.0, c_lo = 0.0, c_hi = 0.0;
    wilson90(xfl_base, xrc_base, b_lo, b_hi);
    wilson90(xfl_cand, xrc_cand, c_lo, c_hi);
    return c_lo > std::max(ctrl_hi, b_hi);
}

// One look after a pair.  quality_blocked: the quality veto (or the explore veto) holds: a keep, reason Quality.  cuts_blocked: the cut guard
// holds: a keep, reason Cuts (the quality veto takes precedence).  The sequential rule: move when mean - z se > delta; keep when
// mean + z se < delta, or at the cap; else continue.
inline Verdict decide(const PairStats& s, const Rule& r, bool quality_blocked, Reason* why = nullptr, bool cuts_blocked = false) {
    Reason reason = Reason::None;
    Verdict v = Verdict::Continue;
    if (quality_blocked) {
        v = Verdict::Keep;
        reason = Reason::Quality;
    } else if (cuts_blocked) {
        v = Verdict::Keep;
        reason = Reason::Cuts;
    } else if (s.n >= r.min_pairs) {
        const double half = r.z * s.se();
        if (s.mean - half > r.delta) {
            v = Verdict::Move;
            reason = Reason::Move;
        } else if (s.mean + half < r.delta) {
            v = Verdict::Keep;
            reason = Reason::BelowDelta;
        } else if (s.n >= r.cap) {
            v = Verdict::Keep;
            reason = Reason::Cap;
        }
    } else if (s.n >= r.cap) {
        v = Verdict::Keep;
        reason = Reason::Cap;
    }
    if (why != nullptr) *why = reason;
    return v;
}

inline const char* reason_name(Reason why) {
    switch (why) {
        case Reason::Move: return "move";
        case Reason::BelowDelta: return "keep: below the minimum effect";
        case Reason::Cap: return "keep: pair cap";
        case Reason::Quality: return "keep: quality";
        case Reason::Cuts: return "keep: cuts";
        default: return "keep";
    }
}

// The direction state of a test (the budget's, the mask's and the margin's, the same rule): a win keeps the direction first; a loss tries
// the other direction against the same base; both lost: the other direction first next round.  The candidate's direction is first (stage 0)
// or -first (stage 1).
struct DirState {
    int first = 1;
    int stage = 0;
    int dir() const { return stage == 0 ? first : -first; }
    void update(bool won, int d) {
        if (won) {
            first = d;
            stage = 0;
        } else if (stage == 0) {
            stage = 1;
        } else {
            first = -first;
            stage = 0;
        }
    }
};

// A step factor s (candidate = x * s^d): a win in the same direction as the last win grows it (x1.25, to 2); a loss shrinks it toward 1.1
// (square root, floor 1.1).
struct BudgetStep {
    float step = 1.25f;
    int last_win = 0;
    void update(bool won, int d) {
        if (won) {
            if (d == last_win) step = std::min(step * 1.25f, 2.0f);
            last_win = d;
        } else {
            step = std::max((float) std::sqrt((double) step), 1.1f);
        }
    }
};

// The margin m of the cut threshold (k_eff = m x k_safe): candidates m x step^d inside [kMarginLo, kMarginHi], start 1.0.
constexpr double kMarginLo = 0.6, kMarginHi = 1.5;

// The candidate of a margin test in direction d (+1 up, -1 down).  False when it clamps to m (at a bound): nothing to test.
inline bool margin_candidate(double m, double step, int d, double& out) {
    if (!(step > 0.0)) return false;
    const double cand = std::max(kMarginLo, std::min(kMarginHi, m * std::pow(step, (double) (d < 0 ? -1 : 1))));
    if (std::fabs(cand - m) < 1e-12) return false;
    out = cand;
    return true;
}

}  // namespace strata::ds4::paired
