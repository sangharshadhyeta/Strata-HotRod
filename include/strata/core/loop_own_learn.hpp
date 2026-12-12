// include/strata/core/loop_own_learn.hpp - the live learner of own mode's parameters (--loop-adapter own), and the decision skeleton of the
// pass-2 skip (STRATA_LOOP_SKIP=measure).
//
// Live only: the learner sees the decode windows as they are served, as running sums.  No stored sample set, no training run, no step
// before or after serving.  Every change is a trial between two kinds of window, the incumbent value (base) and the candidate value
// (base + sign * delta), alternating; a pair is (base window, candidate window) and d = ln(e_base / e_cand) on the relative stand-in error of
// the extra pass the parameter belongs to (positive: the candidate lowers the error).  The noise floor is measured from the base windows
// themselves (two consecutive base windows at unchanged parameters differ only by noise), and a trial decides once it has the pairs that
// resolve that floor at 90% one-sided (pairs_needed).  A move is kept only when the held-out pairs also agree in sign at 90% one-sided.
// Otherwise the candidate is dropped and the incumbent stays (no-op).  The held-out pairs are chosen by held_index (no fixed share).
//
// The step bound is learned, not set per machine: the caller measures, per window, how large the change of the parameter's term can be
// relative to the residual (the callers pass `step`, the largest |delta| that keeps the change within the own step bound), and the
// candidate's delta is that bound (no further cap).  Nothing here touches CUDA: the caller reads its device sums and writes the
// parameters (loop_own_set) between windows, never inside a prompt read.
#pragma once

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "strata/core/paired_test.hpp"

namespace strata::core::own_learn {

// The constants below are not tuned.  kZ90 is the normal 90% one-sided quantile.  kSampleMin is the fewest values a sample variance
// exists for (two).  kNoDataReport only sets how often a silent learner says so in the log.  The held-out pairs, the decision's pair count
// and the noise floor are computed from the run's own pairs (held_index, pairs_needed, Learner::noise_).
constexpr double kZ90 = 1.2816;            ///< normal quantile: one-sided 90%, for the held-out agreement, the decision and the skip's bound
constexpr long long kSampleMin = 2;        ///< the fewest values a sample variance (and so a standard error) exists for
/// The fewest HELD-OUT confident samples a validation needs, derived (not typed): the smallest n at which ZERO disagreements already bound the
/// disagreement rate at or below `risk`, at the confidence kZ90 stands for.  With n samples and no disagreement the exact one-sided upper bound on
/// the rate is 1 - alpha^(1/n), alpha = 1 - confidence = P(Z > kZ90) = 0.5 erfc(kZ90 / sqrt 2) (about 0.1), so the bound is at or below `risk` when
/// n >= ln(alpha) / ln(1 - risk).  At risk 0.1 that is 22 samples (not 2: two zero samples say nothing).  kSampleMin stays the floor of the variance.
inline long long validation_min_n(double risk) {
    if (!(risk > 0.0 && risk < 1.0)) return kSampleMin;
    const double alpha = 0.5 * std::erfc(kZ90 / std::sqrt(2.0));
    const double n = std::ceil(std::log(alpha) / std::log1p(-risk));
    return std::max<long long>(kSampleMin, (long long) n);
}
constexpr long long kNoDataReport = 256;   ///< windows in a row without a stand-in error before the learner says so once (log cadence)

/// One learnable parameter of own mode: the extra pass it belongs to (1..T-1; its error scores it), its own_params slot, and its kept value.
/// kind 0 (C1, the entry gate and the mixer scalars): `slot` is the own_params slot.  kind 1 (C2, the low-rank entry): `slot` is the rank
/// direction r, and the value is the coefficient of that direction's fixed unit column in the entry's up-projection (loop_own_set_entry_column).
/// Both kinds run the same ladder, the same held-out check and the same log; only the write differs.
struct Param {
    int pass = 1;
    int slot = 0;
    double value = 0.0;
    int kind = 0;
};

/// What the learner did at a window's end.  kind None: nothing to log.
struct Event {
    enum Kind { None, Start, Keep, RejectRule, RejectHeld, NoData } kind = None;
    int param = -1;
    int pass = 0;
    int slot = 0;
    double from = 0.0, to = 0.0;   ///< the kept value before and after (Keep), or the candidate (Start / Reject)
    double delta = 0.0;            ///< the candidate's step
    long long n = 0, nh = 0;       ///< training and held-out pairs
    double mean = 0.0, mean_h = 0.0;
};

/// The held-out pairs, from the count alone: pair i is held out when floor(sqrt(i + 1)) steps up at it, i.e. at i = 0, 3, 8, 15, ...  After n
/// pairs, floor(sqrt(n)) of them are held out.  Why this rule: the held-out check is a veto whose error shrinks more slowly than the
/// training decision's, so its count grows as sqrt(n) (its standard error falls as n^-1/4 against the training n^-1/2): the held-out share
/// falls as the run goes on, the decision stays dominated by the training pairs, and the veto keeps a few pairs at every size.  This is a
/// heuristic, not an optimum; no share is tuned.
inline bool held_index(size_t i) {
    return std::floor(std::sqrt((double) (i + 1))) > std::floor(std::sqrt((double) i));
}

class Learner {
public:
    void init(std::vector<Param> params) {
        params_ = std::move(params);
        applied_.clear();
        for (const Param& p : params_) applied_.push_back(p.value);
        tries_.assign(params_.size(), 0);
        trial_ = false;
        next_try_ = 0;
    }

    bool active() const { return !params_.empty(); }
    const std::vector<Param>& params() const { return params_; }

    /// The writes the next window needs: (parameter index, value) for each parameter whose value differs from what was last written.
    /// Returns false when nothing changed.
    bool next_writes(std::vector<std::pair<int, double>>& out) {
        out.clear();
        for (size_t j = 0; j < params_.size(); ++j) {
            const double want = desired(j);
            if (want != applied_[j]) {
                out.push_back({(int) j, want});
                applied_[j] = want;
            }
        }
        return !out.empty();
    }

    /// The window that just ran.  err[q]: the relative stand-in error of extra pass q + 1 over that window (negative: none measured).
    /// step[j]: this window's largest safe |delta| for parameter j (<= 0: none measured).  ev gets what happened, for the log.
    /// prio (nullable, one value per parameter): the measured contribution of each parameter, the order of the next trials when given
    /// (C2's rank directions: largest first, each one tried once per sweep).  Null keeps C1's order: parameters in turn, both directions.
    void window_end(const std::vector<double>& err, const std::vector<double>& step, Event& ev, const std::vector<double>* prio = nullptr) {
        ev = Event{};
        ++windows_;
        if (!active()) return;
        if (!trial_ && !start_trial(step, prio, ev)) {
            note_no_data(ev);
            return;
        }
        const int ran = phase_;   // the kind of the window that just ran: 0 base, 1 candidate
        const size_t q = (size_t) (params_[(size_t) cur_].pass - 1);
        const double e = q < err.size() ? err[q] : -1.0;
        if (!(e > 0.0)) {   // no stand-in error in this window: it runs again as the same kind
            note_no_data(ev);
            return;
        }
        nodata_ = 0;
        if (ran == 0) {
            // two base windows in a row at unchanged parameters differ only by window noise (the trial's base windows, and a dropped
            // candidate leaves the parameters as they were); a kept move breaks the chain (have_base_ is cleared there)
            if (have_base_) noise_.add(std::log(last_base_ / e));
            last_base_ = e;
            have_base_ = true;
            base_err_ = e;
            phase_ = 1;
            return;
        }
        // a candidate window closes a pair with the base window before it
        const double d = std::log(base_err_ / e);
        if (held_index((size_t) pairs_)) held_.add(d);
        else train_.add(d);
        ++pairs_;
        phase_ = 0;
        // The decision: once the training pairs reach pairs_needed (the pairs that resolve the noise floor at 90% one-sided), the test
        // decides.  No fixed count: a trial never spans a move (a kept move ends it), so its pairs are one regime.
        const long long need = pairs_needed();
        if (need < 0 || train_.n < need) return;
        const bool move = train_.mean - kZ90 * train_.se() > 0.0;   // the candidate lowers the error by more than the noise at 90%
        const int sign = dir();
        Param& p = params_[(size_t) cur_];
        ev.param = cur_;
        ev.pass = p.pass;
        ev.slot = p.slot;
        ev.delta = delta_;
        ev.n = train_.n;
        ev.nh = held_.n;
        ev.mean = train_.mean;
        ev.mean_h = held_.mean;
        ev.to = p.value + sign * delta_;
        ev.from = p.value;
        if (move && held_ok()) {
            ev.kind = Event::Keep;
            p.value = ev.to;
            ++kept_;
            have_base_ = false;   // the next base window is after the move: no noise pair across it
        } else {
            ev.kind = move ? Event::RejectHeld : Event::RejectRule;
            if (move) ++rej_held_;
            else ++rej_rule_;
        }
        trial_ = false;
        ++next_try_;
    }

    /// The noise floor: the per-window sd of the log error at unchanged parameters.  Two base windows differ by sqrt(2) times it.
    double noise_floor() const { return std::sqrt(noise_.var() / 2.0); }

    /// Pairs a trial needs before it decides: n = ceil((z * sd / sigma)^2), the sample at which the one-sided 90% test resolves an effect
    /// as large as the noise floor (sigma) when the pairs' sd is sd.  At least kSampleMin.  -1 while the noise floor is not measured.
    long long pairs_needed() const {
        if (noise_.n < kSampleMin || train_.n < kSampleMin) return -1;
        const double sigma = noise_floor();
        if (!(sigma > 0.0)) return kSampleMin;   // no measurable noise: any sample of the trial judges it
        const double sd = std::sqrt(train_.var());
        const double n = std::ceil(std::pow(kZ90 * sd / sigma, 2.0));
        return std::max<long long>(kSampleMin, (long long) n);
    }

    bool held_ok() const { return held_.n >= kSampleMin && held_.mean - kZ90 * held_.se() > 0.0; }

    long long windows() const { return windows_; }
    long long trials() const { return trials_; }
    long long kept() const { return kept_; }
    long long rejected_rule() const { return rej_rule_; }
    long long rejected_held() const { return rej_held_; }

private:
    /// The value parameter j should have for the next window.
    double desired(size_t j) const {
        if (trial_ && (int) j == cur_ && phase_ == 1) return params_[j].value + dir() * delta_;
        return params_[j].value;
    }

    int dir() const { return dir_; }   // the trial's sign, set when the trial starts: + first, then -, on each parameter in turn

    /// Starts the next trial whose parameter has a measured step.  Without prio, parameters are tried in turn, each in both directions.
    /// With prio (C2), the eligible parameter tried the fewest times goes next, ties to the larger prio; its own tries alternate + then -.
    bool start_trial(const std::vector<double>& step, const std::vector<double>* prio, Event& ev) {
        if (prio != nullptr) {
            bool found = false;
            size_t j = 0;
            for (size_t i = 0; i < params_.size(); ++i) {
                const double si = i < step.size() ? step[i] : 0.0;
                if (!(si > 0.0)) continue;
                const double pi = i < prio->size() ? (*prio)[i] : 0.0;
                const double pj = j < prio->size() ? (*prio)[j] : 0.0;
                if (!found || tries_[i] < tries_[j] || (tries_[i] == tries_[j] && pi > pj)) {
                    j = i;
                    found = true;
                }
            }
            if (!found) return false;
            dir_ = (tries_[j] % 2 == 0) ? 1 : -1;
            begin_trial(j, step[j], ev);
            return true;
        }
        const size_t tries = 2 * params_.size();
        for (size_t k = 0; k < tries; ++k) {
            const size_t idx = (size_t) (next_try_ + (long long) k);
            const size_t j = (idx / 2) % params_.size();
            const double s = j < step.size() ? step[j] : 0.0;
            if (!(s > 0.0)) continue;
            // this trial: parameter j, direction from idx's parity
            next_try_ = (long long) idx;
            dir_ = (next_try_ % 2 == 0) ? 1 : -1;
            begin_trial(j, s, ev);
            return true;
        }
        return false;
    }

    void begin_trial(size_t j, double s, Event& ev) {
        cur_ = (int) j;
        delta_ = s;   // the step bound itself (STRATA_LOOP_OWN_STEP_MAX via the caller): no second cap
        phase_ = 0;
        pairs_ = 0;
        train_ = paired::PairStats{};
        held_ = paired::PairStats{};
        trial_ = true;
        ++trials_;
        ++tries_[j];
        nodata_ = 0;
        ev.kind = Event::Start;
        ev.param = cur_;
        ev.pass = params_[j].pass;
        ev.slot = params_[j].slot;
        ev.from = params_[j].value;
        ev.to = params_[j].value + dir() * delta_;
        ev.delta = delta_;
    }

    void note_no_data(Event& ev) {
        ++nodata_;
        if (nodata_ == kNoDataReport) ev.kind = Event::NoData;
    }

    std::vector<Param> params_;
    std::vector<double> applied_;   ///< the values last written (the loaded values at first)
    bool trial_ = false;
    int cur_ = 0;                   ///< the trial's parameter
    int phase_ = 0;                 ///< the kind of the next window: 0 base, 1 candidate
    long long next_try_ = 0;        ///< index over (parameter, direction) pairs: parity = direction
    int dir_ = 1;                   ///< the running trial's sign (+1 or -1)
    std::vector<long long> tries_;  ///< trials started per parameter (the order with prio; each parameter's sign alternates by it)
    double delta_ = 0.0;
    double base_err_ = 0.0;
    long long pairs_ = 0;
    paired::PairStats train_, held_;
    paired::PairStats noise_;       ///< d between consecutive base windows at unchanged parameters (pure window noise)
    double last_base_ = 0.0;        ///< the last base window's error (valid while have_base_)
    bool have_base_ = false;        ///< false after a kept move, so no noise pair spans it
    long long nodata_ = 0;
    long long windows_ = 0, trials_ = 0, kept_ = 0, rej_rule_ = 0, rej_held_ = 0;
};

/// The pass-2 skip's decision skeleton (STRATA_LOOP_SKIP=measure prints its verdict; nothing skips).  Each measured window gives (s1, s2):
/// s1 = the relative step of the later pass's entry, s2 = the relative change its core makes.  A skip at threshold theta would not run
/// the pass for windows with s1 < theta; the change it would leave is bounded by s2 there.  theta is the largest training quantile of
/// s1 whose windows have mean s2 + kZ90 se <= eps; the held-out windows (held_index) must agree at the same theta.
struct SkipVerdict {
    bool found = false;        ///< a threshold cleared the training windows
    double theta = 0.0;
    double share = 0.0;        ///< share of all windows below theta (the share that would skip)
    bool held_ok = false;
    long long n_train = 0, n_held = 0;
    double mean_held = 0.0;
};

inline SkipVerdict skip_verdict(const std::vector<std::pair<double, double>>& w, double eps) {
    SkipVerdict v;
    std::vector<double> train_s1;
    for (size_t i = 0; i < w.size(); ++i)
        if (!held_index(i)) train_s1.push_back(w[i].first);
    v.n_train = (long long) train_s1.size();
    if (train_s1.size() < 2 * (size_t) kSampleMin) return v;
    std::sort(train_s1.begin(), train_s1.end());
    // the candidate thresholds: the 10% .. 90% quantiles of the training s1
    for (int qi = 9; qi >= 1; --qi) {
        const double theta = train_s1[(size_t) (train_s1.size() * (size_t) qi / 10)];
        paired::PairStats st;
        for (size_t i = 0; i < w.size(); ++i)
            if (!held_index(i) && w[i].first < theta) st.add(w[i].second);
        if (st.n < kSampleMin || !(st.mean + kZ90 * st.se() <= eps)) continue;
        v.found = true;
        v.theta = theta;
        break;
    }
    if (!v.found) return v;
    paired::PairStats held;
    long long below = 0;
    for (size_t i = 0; i < w.size(); ++i) {
        if (w[i].first < v.theta) ++below;
        if (held_index(i) && w[i].first < v.theta) held.add(w[i].second);
    }
    v.share = w.empty() ? 0.0 : (double) below / (double) w.size();
    v.n_held = held.n;
    v.mean_held = held.mean;
    v.held_ok = held.n >= kSampleMin && held.mean + kZ90 * held.se() <= eps;
    return v;
}

/// One live sample of the pass-2 skip (STRATA_LOOP_SKIP=on: a decode window; token: one row of a window).  margin: the router's top-1
/// minus top-2 weight at the core's exit (for a window, the smallest over its rows).  ratio: the own-delta size relative to the residual
/// over the later passes (for a window, the largest over its rows).  change: what a skipped pass would leave (the first later pass's
/// relative core change, for a window; the row's last mixer step, for a row).  The rule skips a sample when its margin is at or above
/// theta and its ratio is at or below the bound (the measured skip bound: the change quantile at the risk share, verify.cpp).
struct SkipSample {
    double margin = 0.0, ratio = 0.0, change = 0.0;
};

/// The live skip rule learned from the samples so far.  found: a theta cleared the training samples (mean change + kZ90 se <= bound on
/// the samples the rule skips).  held_ok: the held-out samples the rule skips agree at the same one-sided 90% bound, so the rule may be
/// applied; until then the skip is a no-op.
struct SkipLive {
    bool found = false;
    double theta = 0.0;
    bool held_ok = false;
    double share = 0.0;          ///< share of all samples the rule would skip
    long long n_train = 0, n_held = 0;
    double mean_held = 0.0;
    double se_held = 0.0;        ///< conf_verdict_fixed: the held-out confident samples' standard error of the miss rate
    bool worse = false;          ///< conf_verdict_fixed: the held-out confident samples PROVE the stop worse than the risk (miss - kZ90 se > risk)
};

/// Whether the rule (theta, bound) skips a sample.  A NaN theta or bound skips nothing.
inline bool skip_eligible(const SkipSample& s, double theta, double bound) {
    return s.margin >= theta && s.ratio <= bound;
}

/// The live rule of the pass-2 skip.  The candidate thresholds are the 10% .. 90% quantiles of the training samples' margins (among
/// those whose ratio is within the bound); the lowest one that still clears the bound skips the most samples, so the scan goes up from
/// the 10% quantile and takes the first that clears.  The held-out samples (held_index, as in skip_verdict) must clear it too.  Same
/// statistics as skip_verdict: a mean with kZ90 standard error against the bound.
inline SkipLive skip_decide(const std::vector<SkipSample>& s, double bound) {
    SkipLive v;
    if (!(bound == bound) || s.empty()) return v;
    std::vector<double> margins;
    for (size_t i = 0; i < s.size(); ++i)
        if (!held_index(i) && s[i].ratio <= bound) margins.push_back(s[i].margin);
    v.n_train = (long long) margins.size();
    if (margins.size() < 2 * (size_t) kSampleMin) return v;
    std::sort(margins.begin(), margins.end());
    for (int qi = 1; qi <= 9; ++qi) {
        const double theta = margins[margins.size() * (size_t) qi / 10];
        paired::PairStats st;
        for (size_t i = 0; i < s.size(); ++i)
            if (!held_index(i) && skip_eligible(s[i], theta, bound)) st.add(s[i].change);
        if (st.n < kSampleMin || !(st.mean + kZ90 * st.se() <= bound)) continue;
        v.found = true;
        v.theta = theta;
        break;
    }
    if (!v.found) return v;
    paired::PairStats held;
    long long skipped = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        if (!skip_eligible(s[i], v.theta, bound)) continue;
        ++skipped;
        if (held_index(i)) held.add(s[i].change);
    }
    v.share = (double) skipped / (double) s.size();
    v.n_held = held.n;
    v.mean_held = held.mean;
    v.held_ok = held.n >= kSampleMin && held.mean + kZ90 * held.se() <= bound;
    return v;
}

/// THE CONFIDENCE RULE of the per-window pass choice (verify.cpp seg_*; docs/OWN_MODE_LEARNER.md 9.12).  One sample per shadow window and cut j:
/// margin = the window's smallest row margin (top-1 minus top-2 logit) of the readout after pass j, change = 0 when every row's argmax there
/// equals its argmax after the last pass (the early exit would have emitted the same tokens), else 1; ratio 0 (within every bound).  The rule
/// stops at cut j when the margin is at or above theta; theta is the lowest margin quantile whose stopped samples have a mean miss rate + kZ90 se
/// at or below `risk` (STRATA_LOOP_SKIP_RISK: an agreement of at least 1 - risk), and the held-out samples (held_index) must clear it too.  It
/// is skip_decide with the miss as the change and the risk as the bound: one ladder, one held-out check, one z.  mean_held is the held-out miss rate.
inline SkipLive conf_verdict(const std::vector<SkipSample>& samples, double risk) { return skip_decide(samples, risk); }

/// The same verdict for a FIXED threshold (the pass choice's rule since the re-check gate's P_HI replaced the learned ladder: a window is
/// confident when every draft row's drafter probability is at or above P_HI, which for c = the smallest of them is c >= theta).  No scan: the
/// stopped samples (margin >= theta) of the training set must have a mean miss + kZ90 se at or below `risk`, and so must the held-out ones
/// (held_index).  found = the training samples clear it, held_ok = the held-out ones too, share = the share of all samples that are confident,
/// mean_held = the held-out miss rate of the confident samples.  The ladder's conf_verdict stays for a comparison in the log only.
inline SkipLive conf_verdict_fixed(const std::vector<SkipSample>& s, double risk, double theta) {
    SkipLive v;
    v.theta = theta;
    if (!(risk == risk) || !(theta == theta) || s.empty()) return v;
    paired::PairStats train, held;
    long long conf = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        if (!(s[i].margin >= theta)) continue;
        ++conf;
        if (held_index(i)) held.add(s[i].change);
        else train.add(s[i].change);
    }
    v.n_train = train.n;
    v.n_held = held.n;
    v.mean_held = held.mean;
    v.se_held = held.se();
    v.worse = held.n >= kSampleMin && held.mean - kZ90 * held.se() > risk;   // (the upper bound of the agreement is below 1 - risk)
    v.share = (double) conf / (double) s.size();
    v.found = train.n >= kSampleMin && train.mean + kZ90 * train.se() <= risk;
    v.held_ok = v.found && held.n >= validation_min_n(risk) && held.mean + kZ90 * held.se() <= risk;   // validated: enough held-out samples AND the bound
    return v;
}

}  // namespace strata::core::own_learn
