// include/strata/core/loop_own_learn.hpp - the live learner of own mode's parameters (--loop-adapter own), and the decision skeleton of the
// pass-2 skip (STRATA_LOOP_SKIP=measure).
//
// Live only: the learner sees the decode windows as they are served, as running sums.  No stored sample set, no training run, no step
// before or after serving.  Every change is a trial between two kinds of window, the incumbent value (base) and the candidate value
// (base + sign * delta), alternating; a pair is (base window, candidate window) and d = ln(e_base / e_cand) on the relative stand-in error of
// the extra pass the parameter belongs to (positive: the candidate lowers the error).  Every fourth pair is held out and never decides a
// move; a move is kept only when the training pairs clear the minimum effect (paired::decide, z = 2) AND the held-out pairs agree in sign
// at 90% one-sided.  Otherwise the candidate is dropped and the incumbent stays (no-op).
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

constexpr long long kHoldEvery = 4;        ///< every fourth pair (index % 4 == 3) is held out (as the subfit learner)
constexpr long long kHeldMin = 4;          ///< held-out pairs needed before a move can be kept
constexpr double kZ90 = 1.2816;            ///< one-sided 90% for the held-out agreement and the skip's bound
constexpr long long kMinPairs = 12;        ///< no decision on fewer training pairs
constexpr long long kCapPairs = 64;        ///< at this many training pairs without a decision the candidate is dropped
constexpr long long kNoDataReport = 256;   ///< windows in a row without a stand-in error before the learner says so once

/// One learnable parameter of own mode: the extra pass it belongs to (1..T-1; its error scores it), its own_params slot, and its kept value.
struct Param {
    int pass = 1;
    int slot = 0;
    double value = 0.0;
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

class Learner {
public:
    void init(std::vector<Param> params) {
        params_ = std::move(params);
        applied_.clear();
        for (const Param& p : params_) applied_.push_back(p.value);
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
    void window_end(const std::vector<double>& err, const std::vector<double>& step, Event& ev) {
        ev = Event{};
        ++windows_;
        if (!active()) return;
        if (!trial_ && !start_trial(step, ev)) {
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
            base_err_ = e;
            phase_ = 1;
            return;
        }
        // a candidate window closes a pair with the base window before it
        const double d = std::log(base_err_ / e);
        if (pairs_ % kHoldEvery == kHoldEvery - 1) held_.add(d);
        else train_.add(d);
        ++pairs_;
        phase_ = 0;
        paired::Reason why = paired::Reason::None;
        const paired::Verdict v = paired::decide(train_, rule(), false, &why);
        if (v == paired::Verdict::Continue) return;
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
        if (v == paired::Verdict::Move && held_ok()) {
            ev.kind = Event::Keep;
            p.value = ev.to;
            ++kept_;
        } else {
            ev.kind = v == paired::Verdict::Move ? Event::RejectHeld : Event::RejectRule;
            if (v == paired::Verdict::Move) ++rej_held_;
            else ++rej_rule_;
        }
        trial_ = false;
        ++next_try_;
    }

    bool held_ok() const { return held_.n >= kHeldMin && held_.mean - kZ90 * held_.se() > 0.0; }

    long long windows() const { return windows_; }
    long long trials() const { return trials_; }
    long long kept() const { return kept_; }
    long long rejected_rule() const { return rej_rule_; }
    long long rejected_held() const { return rej_held_; }

private:
    // A move is kept when its held-out-style lower bound on the error drop is positive at the same one-sided 90% as the held-out check:
    // no separate minimum-effect number (the statistical test is the bar; delta 0).
    paired::Rule rule() const { return paired::Rule{kMinPairs, kCapPairs, 0.0, kZ90}; }

    /// The value parameter j should have for the next window.
    double desired(size_t j) const {
        if (trial_ && (int) j == cur_ && phase_ == 1) return params_[j].value + dir() * delta_;
        return params_[j].value;
    }

    int dir() const { return (next_try_ % 2 == 0) ? 1 : -1; }   // the trial's sign: + first, then -, on each parameter in turn

    /// Starts the next trial whose parameter has a measured step.  Parameters are tried in turn, each in both directions.
    bool start_trial(const std::vector<double>& step, Event& ev) {
        const size_t tries = 2 * params_.size();
        for (size_t k = 0; k < tries; ++k) {
            const size_t idx = (size_t) (next_try_ + (long long) k);
            const size_t j = (idx / 2) % params_.size();
            const double s = j < step.size() ? step[j] : 0.0;
            if (!(s > 0.0)) continue;
            // this trial: parameter j, direction from idx's parity
            next_try_ = (long long) idx;
            cur_ = (int) j;
            delta_ = s;   // the step bound itself (STRATA_LOOP_OWN_STEP_MAX via the caller): no second cap
            phase_ = 0;
            pairs_ = 0;
            train_ = paired::PairStats{};
            held_ = paired::PairStats{};
            trial_ = true;
            ++trials_;
            nodata_ = 0;
            ev.kind = Event::Start;
            ev.param = cur_;
            ev.pass = params_[j].pass;
            ev.slot = params_[j].slot;
            ev.from = params_[j].value;
            ev.to = params_[j].value + dir() * delta_;
            ev.delta = delta_;
            return true;
        }
        return false;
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
    double delta_ = 0.0;
    double base_err_ = 0.0;
    long long pairs_ = 0;
    paired::PairStats train_, held_;
    long long nodata_ = 0;
    long long windows_ = 0, trials_ = 0, kept_ = 0, rej_rule_ = 0, rej_held_ = 0;
};

/// The pass-2 skip's decision skeleton (STRATA_LOOP_SKIP=measure prints its verdict; nothing skips).  Each measured window gives (s1, s2):
/// s1 = the relative step of the later pass's entry, s2 = the relative change its core makes.  A skip at threshold theta would not run
/// the pass for windows with s1 < theta; the change it would leave is bounded by s2 there.  theta is the largest training quantile of
/// s1 whose windows have mean s2 + kZ90 se <= eps; the held-out windows (every fourth) must agree at the same theta.
struct SkipVerdict {
    bool found = false;        ///< a threshold cleared the training windows
    double theta = 0.0;
    double share = 0.0;        ///< share of all windows below theta (the share that would skip)
    bool held_ok = false;
    long long n_train = 0, n_held = 0;
    double mean_held = 0.0;
};

/// Every fourth window (index % kHoldEvery == kHoldEvery - 1) is held out.
inline bool held_index(size_t i) { return static_cast<long long>(i % (size_t) kHoldEvery) == kHoldEvery - 1; }

inline SkipVerdict skip_verdict(const std::vector<std::pair<double, double>>& w, double eps) {
    SkipVerdict v;
    std::vector<double> train_s1;
    for (size_t i = 0; i < w.size(); ++i)
        if (!held_index(i)) train_s1.push_back(w[i].first);
    v.n_train = (long long) train_s1.size();
    if (train_s1.size() < 2 * kMinPairs) return v;
    std::sort(train_s1.begin(), train_s1.end());
    // the candidate thresholds: the 10% .. 90% quantiles of the training s1
    for (int qi = 9; qi >= 1; --qi) {
        const double theta = train_s1[(size_t) (train_s1.size() * (size_t) qi / 10)];
        paired::PairStats st;
        for (size_t i = 0; i < w.size(); ++i)
            if (!held_index(i) && w[i].first < theta) st.add(w[i].second);
        if (st.n < kMinPairs || !(st.mean + kZ90 * st.se() <= eps)) continue;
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
    v.held_ok = held.n >= kHeldMin && held.mean + kZ90 * held.se() <= eps;
    return v;
}

}  // namespace strata::core::own_learn
