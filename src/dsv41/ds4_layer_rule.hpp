// Strata. src/dsv41/ds4_layer_rule.hpp - the DeepSeek engine's per-layer thresholds, per-layer cost learning and per-layer stand-in budget
// (host logic, no CUDA, no engine state: DS4_LAYER_SELFTEST=1 in ds4_model.cu runs it on a built-in example).
//
// Ported from the Qwen engine ("main", src/core/expert_source.cpp: the live per-layer thresholds, STRATA_LAYER_LEARN, STRATA_LAYER_SUB), live
// only: nothing here reads a table made offline, a capture or an outside expert list.  What main has and this file keeps:
//  - THRESHOLDS (main 7bfa736b3, c39063d2b, 20e4f763d): a running log-binned histogram of the router weights of the picks the weight rule
//    looks at, per layer.  The SHAPE of the thresholds comes from the histogram (tau_l ~ 1 / the mean weight of the layer's weakest 10% of
//    picks: a layer whose weakest picks carry more weight loses more from skipping them), the SCALE is solved so that the layers together
//    skip as many picks as the flat rule (or a share of them).  Re-solved every 64 windows, smoothed (0.7 old + 0.3 new), and once no layer
//    moved more than 3% over 6 re-solves it is "settled": the histogram is fed 1 window in 16 and re-solved every 1024, nothing is
//    rewritten while the move stays within 3%, a move over 10% wakes it.
//  - LEARNING (main 6cd16415c, the FULL mode): a layer that has not settled runs exact (no weight-rule skip there) and every pick the CPU lane
//    computes anyway is a free measurement of what dropping it costs: w^2 |y_e|^2 (its router weight and the size of its own output).  When
//    the layer's mean is stable (standard error within 10%, at least 64 picks, capped at 4096) it settles.  NEW here (the user's rule that every
//    learner has its own held-out check): the samples alternate between a fit half and a hold-out half, and a layer settles only when the two
//    halves agree within 25%; at the cap with no agreement the layer starts over (counted) and keeps the flat value meanwhile.
//  - BUDGET (main 6cd16415c, STRATA_LAYER_SUB): a per-layer multiplier of the stand-ins' budget, from the measured cost of a drop in each
//    settled layer (1 / sqrt(cost), mean 1 over the settled layers, x0.25..x2), the live weight shape (mean 1) where a layer has not settled,
//    1 where there is nothing.
// A layer without enough samples keeps today's global value (the flat threshold, a budget multiplier of 1).  The state lives in one file
// written whole or not at all (.tmp, then std::filesystem::rename) and read whole or not at all; a file that does not match the model
// (fingerprint, layer count, size) is moved aside to <file>.rejected and never applied.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <system_error>
#include <vector>

namespace strata::ds4 {
namespace lr {

constexpr int kMaxLayers = 128;
constexpr int kBins = 48;
constexpr double kBinLo = 1e-4, kBinHi = 1.0;           // bins: log-spaced over the picks' share of their token's route weights
constexpr double kShapeMin = 0.25, kShapeMax = 4.0;     // the shape's clamp (main's)
constexpr double kTauMax = 0.5;                         // a pick that carries more than half of its token's weights is never skipped
constexpr double kWeakFrac = 0.10;                      // the weakest tenth of a layer's picks give its shape
constexpr double kMinLayerPicks = 100.0;                // fewer picks seen: the layer keeps the flat threshold
constexpr double kMinTotalPicks = 2000.0;               // fewer picks seen in all: every layer keeps the flat threshold
constexpr double kMinTarget = 20.0;                     // a target below this many skipped picks is not solved for
constexpr uint32_t kFastEvery = 64, kSettledEvery = 1024, kSettledFeedEvery = 16, kForgetEvery = 4096, kReportEvery = 1024;
constexpr uint32_t kCalmNeeded = 6;
constexpr double kCalmMove = 0.03, kWakeMove = 0.10, kSmoothOld = 0.7;
constexpr double kLearnSe = 0.10, kHoldTol = 0.25, kSubLo = 0.25, kSubHi = 2.0;
constexpr uint32_t kLearnMin = 64, kLearnCap = 4096, kHoldMin = 32;
constexpr uint32_t kMagic = 0x524c3444u, kVersion = 1u;   // "D4LR"

struct Hist {
    double cnt[kBins];
    double wsum[kBins];
    Hist() { clear(); }
    void clear() {
        for (int b = 0; b < kBins; ++b) cnt[b] = wsum[b] = 0.0;
    }
};
inline double bin_pos(double x) { return std::log(x / kBinLo) / std::log(kBinHi / kBinLo) * kBins; }
inline int bin_of(double x) {
    const double p = bin_pos(x);
    return p < 0.0 ? 0 : (p >= kBins ? kBins - 1 : (int) p);
}
inline void hist_add(Hist& h, double x) {
    const int b = bin_of(x);
    h.cnt[b] += 1.0;
    h.wsum[b] += x;
}
inline double hist_total(const Hist& h) {
    double c = 0.0;
    for (int b = 0; b < kBins; ++b) c += h.cnt[b];
    return c;
}
// the count of the picks below threshold t: whole bins plus a log-interpolated part of the bin t falls in
inline double hist_below(const Hist& h, double t) {
    if (!(t > kBinLo)) return 0.0;
    const double pos = bin_pos(t);
    const int full = (int) std::min<double>(pos, (double) kBins);
    double c = 0.0;
    for (int b = 0; b < full; ++b) c += h.cnt[b];
    if (full < kBins) c += (pos - (double) full) * h.cnt[full];
    return c;
}
// the mean weight of the weakest `frac` of the layer's picks (0 when it has none)
inline double weakest_mean(const Hist& h, double frac) {
    const double n = hist_total(h);
    if (!(n > 0.0)) return 0.0;
    const double want = frac * n;
    double c = 0.0, ws = 0.0;
    for (int b = 0; b < kBins && c < want; ++b) {
        if (h.cnt[b] <= 0.0) continue;
        const double take = std::min(h.cnt[b], want - c);
        c += take;
        ws += h.wsum[b] * (take / h.cnt[b]);
    }
    return c > 0.0 ? ws / c : 0.0;
}
// shape_l = (mean over the covered layers of the weakest-tenth means) / this layer's, clamped; 0 for a layer that is not eligible or has too few picks
inline std::vector<double> shapes(const std::vector<Hist>& h, const std::vector<char>& elig) {
    const size_t n = h.size();
    std::vector<double> m10(n, 0.0), s(n, 0.0);
    double sum = 0.0;
    int cnt = 0;
    for (size_t l = 0; l < n; ++l)
        if (elig[l] && hist_total(h[l]) >= kMinLayerPicks) {
            m10[l] = weakest_mean(h[l], kWeakFrac);
            if (m10[l] > 0.0) sum += m10[l], ++cnt;
        }
    if (cnt == 0) return s;
    const double mean = sum / cnt;
    for (size_t l = 0; l < n; ++l)
        if (m10[l] > 0.0) s[l] = std::min(kShapeMax, std::max(kShapeMin, mean / m10[l]));
    return s;
}
struct Solve {
    bool ok = false;
    double c = 0.0, target = 0.0, total = 0.0;
    int covered = 0;             // layers with a shape (they get c * shape)
    std::vector<double> tau;     // per layer: c * shape where covered, else the flat threshold
    std::vector<double> shape;   // 0 where not covered
};
// The equal-skip allocation: the scale c with  sum over covered layers of hist_below(l, c * shape_l) = target - (what the uncovered layers skip at the
// flat threshold).  target = share * all picks seen when share > 0, else what the flat threshold would skip.  !ok: too few picks seen (every layer
// keeps the flat threshold in r.tau).
inline Solve solve(const std::vector<Hist>& h, const std::vector<char>& elig, double tau_flat, double share) {
    Solve r;
    const size_t n = h.size();
    r.tau.assign(n, tau_flat);
    r.shape = shapes(h, elig);
    double target = 0.0, total = 0.0, fixed = 0.0;
    for (size_t l = 0; l < n; ++l) {
        if (!elig[l]) continue;
        total += hist_total(h[l]);
        target += hist_below(h[l], tau_flat);
        if (r.shape[l] > 0.0) ++r.covered;
        else fixed += hist_below(h[l], tau_flat);
    }
    if (share > 0.0 && share < 1.0) target = share * total;
    r.total = total;
    r.target = target;
    const double want = target - fixed;
    if (total < kMinTotalPicks || target < kMinTarget || r.covered == 0 || !(want > 0.0)) return r;
    double lo = kBinLo, hi = kTauMax;
    for (int it = 0; it < 40; ++it) {
        const double c = std::sqrt(lo * hi);
        double f = 0.0;
        for (size_t l = 0; l < n; ++l)
            if (r.shape[l] > 0.0) f += hist_below(h[l], std::min(kTauMax, c * r.shape[l]));
        (f < want ? lo : hi) = c;
    }
    r.c = std::sqrt(lo * hi);
    for (size_t l = 0; l < n; ++l)
        if (r.shape[l] > 0.0) r.tau[l] = std::min(kTauMax, r.c * r.shape[l]);
    r.ok = true;
    return r;
}

struct Welf {
    uint32_t n = 0;
    double mean = 0.0, m2 = 0.0;
    void add(double x) {
        ++n;
        const double d = x - mean;
        mean += d / (double) n;
        m2 += d * (x - mean);
    }
    double se() const { return n > 1 ? std::sqrt(m2 / (double) (n - 1) / (double) n) : 1e300; }
};
struct LearnState {
    Welf all, fit, hold;
    bool settled = false;
    double cost = 0.0;      // the settled value: the mean of w^2 |y|^2 over all the layer's samples
    double tau_at = 0.0;    // the layer's threshold when it settled
    uint32_t resets = 0;    // starts over at the cap without agreement between the halves
};
// one measured cost into a layer's state: false when it is settled already.  `verdict` (nullable) gets 1 when this sample settled the layer,
// 2 when the layer started over, 0 otherwise.
inline bool learn_add(LearnState& L, double cost, double tau_now, int* verdict) {
    if (verdict != nullptr) *verdict = 0;
    if (L.settled || !(cost >= 0.0) || !std::isfinite(cost)) return false;
    ((L.all.n & 1u) ? L.hold : L.fit).add(cost);
    L.all.add(cost);
    if (L.all.n < kLearnMin || L.fit.n < kHoldMin || L.hold.n < kHoldMin) return true;
    const bool cap = L.all.n >= kLearnCap;
    const bool stable = L.all.se() <= kLearnSe * L.all.mean;
    if (!stable && !cap) return true;
    const bool agree = L.fit.mean > 0.0 && std::fabs(L.fit.mean - L.hold.mean) <= kHoldTol * L.fit.mean;
    if (agree) {
        L.settled = true;
        L.cost = L.all.mean;
        L.tau_at = tau_now;
        if (verdict != nullptr) *verdict = 1;
    } else if (cap) {
        const uint32_t rs = L.resets + 1u;
        L = LearnState();
        L.resets = rs;
        if (verdict != nullptr) *verdict = 2;
    }
    return true;
}
// the per-layer stand-in budget multiplier from the settled layers' costs: (1 / sqrt(cost)) over its mean over the settled layers, x0.25..x2.
// 0 for a layer that has not settled (the caller uses the shape or 1).
inline std::vector<double> budget_from_cost(const std::vector<LearnState>& ls) {
    std::vector<double> m(ls.size(), 0.0);
    double sum = 0.0;
    int cnt = 0;
    for (const LearnState& L : ls)
        if (L.settled && L.cost > 0.0) sum += 1.0 / std::sqrt(L.cost), ++cnt;
    if (cnt == 0) return m;
    for (size_t l = 0; l < ls.size(); ++l)
        if (ls[l].settled && ls[l].cost > 0.0) m[l] = std::min(kSubHi, std::max(kSubLo, (1.0 / std::sqrt(ls[l].cost)) / (sum / cnt)));
    return m;
}

// ---- the saved state: one header, then one fixed record a layer; written whole, read whole ----
struct Head {
    uint32_t magic, version;
    uint64_t fp;
    uint32_t nl, bins;
};
struct Rec {
    double cnt[kBins], wsum[kBins];
    double a_mean, a_m2, f_mean, f_m2, h_mean, h_m2, cost, tau_at;
    uint32_t a_n, f_n, h_n, settled, resets, pad;
};
inline bool rec_ok(const Rec& r) {
    for (int b = 0; b < kBins; ++b)
        if (!std::isfinite(r.cnt[b]) || !std::isfinite(r.wsum[b]) || r.cnt[b] < 0.0 || r.wsum[b] < 0.0) return false;
    const double v[8] = {r.a_mean, r.a_m2, r.f_mean, r.f_m2, r.h_mean, r.h_m2, r.cost, r.tau_at};
    for (double x : v)
        if (!std::isfinite(x)) return false;
    return r.settled <= 1u;
}

class LayerRule {
public:
    struct Cfg {
        int nl = 0;               // trunk layers
        int first = 0;            // the first layer the weight rule may skip in (DS4_DISK_SKIP_FROM): earlier layers stay out of the allocation
        double tau = 0.0;         // the flat threshold (DS4_DISK_SKIP_W; 0 = the weight rule is off)
        bool live = true;         // DS4_LAYER_LIVE (default on): per-layer thresholds when the weight rule is on
        double share = 0.0;       // DS4_LAYER_SHARE: skip this share of the candidate picks (0: the flat rule's own count)
        bool learn = false;       // DS4_LAYER_LEARN (opt-in)
        bool sub = false;         // DS4_LAYER_SUB (opt-in)
        bool verbose = false;     // DS4_LAYER_LOG_LAYERS: the report lists every layer
        std::string path;         // the state file ("" = not kept)
        uint64_t fp = 0;          // the model's fingerprint
    };

    void configure(const Cfg& c) {
        std::lock_guard<std::mutex> lk(mu_);
        cfg_ = c;
        nl_ = std::min(std::max(c.nl, 0), kMaxLayers);
        rule_ = c.live && c.tau > 0.0;
        learn_ = c.learn;
        sub_ = c.sub;
        want_hist_ = rule_ || sub_;
        on_ = nl_ > 0 && (rule_ || learn_ || sub_);
        hist_.assign((size_t) nl_, Hist());
        ls_.assign((size_t) nl_, LearnState());
        elig_.assign((size_t) nl_, 0);
        shape_.assign((size_t) nl_, 0.0);
        covered_.assign((size_t) nl_, 0);
        for (int l = 0; l < nl_; ++l) elig_[(size_t) l] = l >= c.first ? 1 : 0;
        for (int l = 0; l < kMaxLayers; ++l) {
            tau_[l].store((float) c.tau, std::memory_order_relaxed);
            bm_[l].store(1.0f, std::memory_order_relaxed);
        }
        win_.store(0, std::memory_order_relaxed);
        feed_.store(true, std::memory_order_relaxed);
        settled_ = false;
        first_ = true;
        calm_ = 0;
        gen_.store(1, std::memory_order_relaxed);
        n_lay_ = n_flat_ = n_diff_ = n_fed_ = 0;
        n_lay_i_ = n_flat_i_ = n_diff_i_ = 0;
        if (!on_) return;
        const char* st = load_locked();
        rebuild_budget_locked();
        std::fprintf(stderr,
                     "ds4: layer rule: on - per-layer weight thresholds %s (flat %.3f%s), cost learning %s, per-layer stand-in budget %s; %d layers (the weight rule from layer %d); state: %s%s%s\n",
                     rule_ ? "ON" : "off", c.tau, c.share > 0.0 && rule_ ? ", the skip count set by DS4_LAYER_SHARE" : (rule_ ? ", the flat rule's own skip count" : ""),
                     learn_ ? "ON (a layer runs exact until its measured cost settles)" : "off", sub_ ? "ON" : "off", nl_, c.first, st,
                     c.path.empty() ? "" : " in ", c.path.c_str());
    }
    bool active() const { return on_; }
    bool rule_on() const { return rule_; }
    bool learn_on() const { return learn_; }
    bool sub_on() const { return sub_; }

    // the first trunk layer of a decode window: counts the window, decides whether it feeds the histogram, re-solves when it is time, reports
    void window_begin() {
        if (!on_) return;
        const uint32_t win = win_.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(mu_);
        feed_.store(!settled_ || (win % kSettledFeedEvery) == 0, std::memory_order_relaxed);
        if (win > 0 && (win % kReportEvery) == 0) report_locked(win);
        if ((win % (settled_ ? kSettledEvery : kFastEvery)) != 0) return;
        refresh_locked(win);
        if (win > 0 && (win % kSettledEvery) == 0) save_locked();
    }
    bool feeding() const { return on_ && want_hist_ && feed_.load(std::memory_order_relaxed); }
    // the threshold of layer l (the flat one until the layer has its own)
    float tau(int l) const { return l >= 0 && l < kMaxLayers ? tau_[l].load(std::memory_order_relaxed) : (float) cfg_.tau; }
    float budget_mult(int l) const { return l >= 0 && l < kMaxLayers ? bm_[l].load(std::memory_order_relaxed) : 1.0f; }
    uint32_t generation() const { return gen_.load(std::memory_order_relaxed); }
    // DS4_LAYER_LEARN: true while layer l has not settled (it runs exact and measures); a settled layer wakes when its threshold moved > 10%
    bool learning(int l) {
        if (!on_ || !learn_ || l < 0 || l >= nl_) return false;
        std::lock_guard<std::mutex> lk(mu_);
        LearnState& L = ls_[(size_t) l];
        if (!L.settled) return true;
        const double t = (double) tau_[l].load(std::memory_order_relaxed);
        if (std::fabs(t - L.tau_at) <= kWakeMove * std::max(L.tau_at, 1e-6)) return false;
        const uint32_t rs = L.resets;
        std::fprintf(stderr, "ds4: layer rule: layer %d woke (its threshold moved from %.4f to %.4f): learning again until it settles\n", l, L.tau_at, t);
        L = LearnState();
        L.resets = rs;
        dirty_ = true;
        rebuild_budget_locked();
        return true;
    }
    // n picks' shares of their token's weights (w / sum of the token's weights) of layer l, the candidates the weight rule looks at
    void note_candidates(int l, const float* x, int n) {
        if (!on_ || !want_hist_ || l < 0 || l >= nl_ || n <= 0) return;
        std::lock_guard<std::mutex> lk(mu_);
        for (int i = 0; i < n; ++i)
            if (x[i] > 0.0f) hist_add(hist_[(size_t) l], (double) x[i]);
        n_fed_ += (uint64_t) n;
        dirty_ = true;
    }
    // a pick the CPU lane would have left out (not in RAM) under the per-layer rule and / or the flat rule
    void note_decision(bool layer_skip, bool flat_skip) {
        if (layer_skip) ++n_lay_, ++n_lay_i_;
        if (flat_skip) ++n_flat_, ++n_flat_i_;
        if (layer_skip != flat_skip) ++n_diff_, ++n_diff_i_;
    }
    // DS4_LAYER_LEARN: one measured cost (w^2 |y_e|^2) of a pick the CPU lane computed in layer l
    void note_cost(int l, double cost) {
        if (!on_ || !learn_ || l < 0 || l >= nl_) return;
        std::lock_guard<std::mutex> lk(mu_);
        int verdict = 0;
        LearnState& L = ls_[(size_t) l];
        const uint32_t n0 = L.all.n;
        if (!learn_add(L, cost, (double) tau_[l].load(std::memory_order_relaxed), &verdict)) return;
        dirty_ = true;
        if (verdict == 1) {
            std::fprintf(stderr, "ds4: layer rule: layer %d settled after %u picks: weighted drop cost %.4g (+-%.1f%%), the held-out half differs by %.1f%%\n", l, L.all.n,
                         std::sqrt(L.cost), 100.0 * L.all.se() / std::max(L.all.mean, 1e-30), 100.0 * hold_gap(L));
            rebuild_budget_locked();
        } else if (verdict == 2) {
            std::fprintf(stderr, "ds4: layer rule: layer %d started over after %u picks: the fit half and the held-out half do not agree (start %u): it keeps the flat value\n", l, n0 + 1u,
                         ls_[(size_t) l].resets);
        }
    }
    void save() {
        std::lock_guard<std::mutex> lk(mu_);
        save_locked();
    }

    // ---- reads for the self-test ----
    void refresh_now(uint32_t win) {
        std::lock_guard<std::mutex> lk(mu_);
        refresh_locked(win);
    }
    bool settled_layer(int l) const { return l >= 0 && l < nl_ && ls_[(size_t) l].settled; }
    uint32_t cost_samples(int l) const { return l >= 0 && l < nl_ ? ls_[(size_t) l].all.n : 0u; }
    uint32_t resets(int l) const { return l >= 0 && l < nl_ ? ls_[(size_t) l].resets : 0u; }
    double picks_seen(int l) const { return l >= 0 && l < nl_ ? hist_total(hist_[(size_t) l]) : 0.0; }
    bool thresholds_settled() const { return settled_; }
    uint64_t diff_picks() const { return n_diff_; }

private:
    static double hold_gap(const LearnState& L) { return L.fit.mean > 0.0 ? std::fabs(L.fit.mean - L.hold.mean) / L.fit.mean : 0.0; }

    // every 64 windows (every 1024 once settled), at layer 0: the shape, the scale that keeps the skip count, then the smoothed thresholds
    void refresh_locked(uint32_t win) {
        if (win > 0 && (win % kForgetEvery) == 0)   // forget slowly: halve the counts
            for (Hist& h : hist_)
                for (int b = 0; b < kBins; ++b) h.cnt[b] *= 0.5, h.wsum[b] *= 0.5;
        if (!want_hist_) return;
        const Solve s = solve(hist_, elig_, cfg_.tau, rule_ ? cfg_.share : 0.0);
        shape_ = s.shape;
        for (int l = 0; l < nl_; ++l) covered_[(size_t) l] = s.shape[(size_t) l] > 0.0 ? 1 : 0;
        if (rule_ && s.ok) {
            double mn = 1e300, mx = 0.0, delta = 0.0;
            float nv[kMaxLayers];
            for (int l = 0; l < nl_; ++l) {
                const double old = (double) tau_[l].load(std::memory_order_relaxed);
                const double tgt = s.tau[(size_t) l];
                nv[l] = (float) (first_ ? tgt : kSmoothOld * old + (1.0 - kSmoothOld) * tgt);   // smoothed: one noisy window cannot move a threshold much
                delta = std::max(delta, std::fabs((double) nv[l] - old) / std::max(old, 1e-6));
                if (covered_[(size_t) l]) mn = std::min(mn, (double) nv[l]), mx = std::max(mx, (double) nv[l]);
            }
            const bool was = settled_;
            if (!(was && delta <= kCalmMove)) {   // settled and still: nothing is rewritten
                for (int l = 0; l < nl_; ++l) tau_[l].store(nv[l], std::memory_order_relaxed);
                gen_.fetch_add(1, std::memory_order_relaxed);
            }
            if (!first_ && delta < kCalmMove) ++calm_;
            else if (delta > kWakeMove || first_) calm_ = 0;
            const bool now = calm_ >= kCalmNeeded && !(was && delta > kWakeMove);
            if (was && delta > kWakeMove) calm_ = 0;
            settled_ = now;
            if (now != was)
                std::fprintf(stderr, "ds4: layer rule: thresholds %s (window %u, largest move %.1f%%)\n",
                             now ? "settled: the histogram is now fed 1 window in 16, re-solved every 1024, nothing is rewritten while it stays within 3%" : "moving again", win,
                             100.0 * delta);
            first_ = false;
            dirty_ = true;
            (void) mn;
            (void) mx;
        }
        rebuild_budget_locked();
    }
    // the per-layer stand-in budget multipliers: the settled layers' measured cost, else the live weight shape (mean 1), else 1
    void rebuild_budget_locked() {
        if (!sub_) return;
        std::vector<double> mc(ls_.size(), 0.0);
        if (learn_) mc = budget_from_cost(ls_);
        double ssum = 0.0;
        int scnt = 0;
        for (int l = 0; l < nl_; ++l)
            if (shape_[(size_t) l] > 0.0) ssum += shape_[(size_t) l], ++scnt;
        bool changed = false;
        for (int l = 0; l < nl_; ++l) {
            double m = 1.0;
            if (mc[(size_t) l] > 0.0) m = mc[(size_t) l];
            else if (scnt > 0 && shape_[(size_t) l] > 0.0) m = std::min(kShapeMax, std::max(kShapeMin, shape_[(size_t) l] / (ssum / scnt)));
            if (std::fabs(m - (double) bm_[l].load(std::memory_order_relaxed)) > 1e-6) {
                bm_[l].store((float) m, std::memory_order_relaxed);
                changed = true;
            }
        }
        if (changed) gen_.fetch_add(1, std::memory_order_relaxed);   // whoever copies the table elsewhere asks again only when this moved
    }

    static double median_of(std::vector<double> v) {
        if (v.empty()) return 0.0;
        std::nth_element(v.begin(), v.begin() + (std::ptrdiff_t) (v.size() / 2), v.end());
        return v[v.size() / 2];
    }
    // one line a kReportEvery windows: what was learned and whether it acts (picks decided differently from the flat rule)
    void report_locked(uint32_t win) {
        std::vector<double> seen, cs;
        double tmn = 1e300, tmx = 0.0;
        int ncov = 0, nset = 0, nrs = 0;
        double gap_sum = 0.0, gap_max = 0.0;
        for (int l = 0; l < nl_; ++l) {
            if (elig_[(size_t) l]) seen.push_back(hist_total(hist_[(size_t) l]));
            cs.push_back((double) ls_[(size_t) l].all.n);
            if (covered_[(size_t) l]) {
                ++ncov;
                tmn = std::min(tmn, (double) tau_[l].load(std::memory_order_relaxed));
                tmx = std::max(tmx, (double) tau_[l].load(std::memory_order_relaxed));
            }
            if (ls_[(size_t) l].settled) {
                ++nset;
                const double g = hold_gap(ls_[(size_t) l]);
                gap_sum += g;
                gap_max = std::max(gap_max, g);
            }
            nrs += (int) ls_[(size_t) l].resets;
        }
        const double smin = seen.empty() ? 0.0 : *std::min_element(seen.begin(), seen.end());
        const double smax = seen.empty() ? 0.0 : *std::max_element(seen.begin(), seen.end());
        const double cmin = cs.empty() ? 0.0 : *std::min_element(cs.begin(), cs.end());
        const double cmax = cs.empty() ? 0.0 : *std::max_element(cs.begin(), cs.end());
        double bmn = 1e300, bmx = 0.0;
        int bchg = 0;
        for (int l = 0; l < nl_; ++l) {
            const double b = (double) bm_[l].load(std::memory_order_relaxed);
            bmn = std::min(bmn, b);
            bmx = std::max(bmx, b);
            bchg += std::fabs(b - 1.0) > 1e-6 ? 1 : 0;
        }
        std::fprintf(stderr,
                     "ds4: layer rule: window %u: weight samples per layer min/median/max %.0f/%.0f/%.0f (%llu fed since start, %s); thresholds: %d layers have their own value, %.4f..%.4f "
                     "(x%.2f..x%.2f of the flat %.4f)%s; picks left out: %llu by the per-layer rule, %llu by the flat rule, %llu decided differently (%.1f%% of the flat count; this interval "
                     "%llu / %llu / %llu); cost learning: %d of %d layers settled, cost samples per layer min/median/max %.0f/%.0f/%.0f, held-out gap mean %.1f%% max %.1f%%, %d restarts; "
                     "stand-in budget multipliers %.2f..%.2f (%d layers off 1)\n",
                     win, smin, median_of(seen), smax, (unsigned long long) n_fed_, feed_.load(std::memory_order_relaxed) ? "feeding" : "sampling", ncov, ncov > 0 ? tmn : 0.0,
                     ncov > 0 ? tmx : 0.0, ncov > 0 && cfg_.tau > 0.0 ? tmn / cfg_.tau : 1.0, ncov > 0 && cfg_.tau > 0.0 ? tmx / cfg_.tau : 1.0, cfg_.tau,
                     settled_ ? " (settled)" : "", (unsigned long long) n_lay_, (unsigned long long) n_flat_, (unsigned long long) n_diff_,
                     n_flat_ > 0 ? 100.0 * (double) n_diff_ / (double) n_flat_ : 0.0, (unsigned long long) n_lay_i_, (unsigned long long) n_flat_i_, (unsigned long long) n_diff_i_, nset,
                     nl_, cmin, median_of(cs), cmax, nset > 0 ? 100.0 * gap_sum / nset : 0.0, 100.0 * gap_max, nrs, bmn > bmx ? 1.0 : bmn, bmn > bmx ? 1.0 : bmx, bchg);
        n_lay_i_ = n_flat_i_ = n_diff_i_ = 0;
        if (cfg_.verbose)
            for (int l = 0; l < nl_; ++l)
                std::fprintf(stderr, "ds4: layer rule:   layer %2d: picks seen %.0f, tau %.4f, budget x%.2f, cost samples %u%s\n", l, hist_total(hist_[(size_t) l]),
                             (double) tau_[l].load(std::memory_order_relaxed), (double) bm_[l].load(std::memory_order_relaxed), ls_[(size_t) l].all.n,
                             ls_[(size_t) l].settled ? " (settled)" : "");
    }

    // ---- the state file ----
    void save_locked() {
        if (!on_ || cfg_.path.empty() || !dirty_) return;
        const std::string tmp = cfg_.path + ".tmp";
        std::FILE* f = std::fopen(tmp.c_str(), "wb");
        if (f == nullptr) return;
        Head hd{kMagic, kVersion, cfg_.fp, (uint32_t) nl_, (uint32_t) kBins};
        bool ok = std::fwrite(&hd, sizeof hd, 1, f) == 1;
        for (int l = 0; l < nl_ && ok; ++l) {
            Rec r;
            std::memset(&r, 0, sizeof r);
            const LearnState& L = ls_[(size_t) l];
            std::memcpy(r.cnt, hist_[(size_t) l].cnt, sizeof r.cnt);
            std::memcpy(r.wsum, hist_[(size_t) l].wsum, sizeof r.wsum);
            r.a_mean = L.all.mean, r.a_m2 = L.all.m2, r.f_mean = L.fit.mean, r.f_m2 = L.fit.m2, r.h_mean = L.hold.mean, r.h_m2 = L.hold.m2;
            r.cost = L.cost, r.tau_at = L.tau_at;
            r.a_n = L.all.n, r.f_n = L.fit.n, r.h_n = L.hold.n, r.settled = L.settled ? 1u : 0u, r.resets = L.resets;
            ok = std::fwrite(&r, sizeof r, 1, f) == 1;
        }
        ok = std::fflush(f) == 0 && ok;
        ok = std::fclose(f) == 0 && ok;   // a write error that only shows at the close must not replace the good file
        std::error_code ec;
        if (ok) std::filesystem::rename(tmp, cfg_.path, ec);
        if (!ok || ec) {
            std::error_code rm;
            std::filesystem::remove(tmp, rm);
            std::fprintf(stderr, "ds4: layer rule: could not write %s (the file is unchanged)\n", cfg_.path.c_str());
            return;
        }
        dirty_ = false;
    }
    // whole or nothing: the size, the header (magic, version, model fingerprint, layers, bins) and every record must fit; a file that does not
    // is moved aside to <file>.rejected (never deleted, never applied).  Returns the words of the start line.
    const char* load_locked() {
        if (cfg_.path.empty()) return "not kept (no pack directory)";
        std::error_code ec;
        if (!std::filesystem::exists(cfg_.path, ec)) return "new";
        const uintmax_t sz = std::filesystem::file_size(cfg_.path, ec);
        bool ok = !ec && sz == (uintmax_t) (sizeof(Head) + (size_t) nl_ * sizeof(Rec));
        std::vector<Rec> recs((size_t) nl_);
        Head hd{};
        if (ok) {
            std::FILE* f = std::fopen(cfg_.path.c_str(), "rb");
            ok = f != nullptr && std::fread(&hd, sizeof hd, 1, f) == 1 && hd.magic == kMagic && hd.version == kVersion && hd.fp == cfg_.fp && hd.nl == (uint32_t) nl_ &&
                 hd.bins == (uint32_t) kBins && std::fread(recs.data(), sizeof(Rec), (size_t) nl_, f) == (size_t) nl_;
            if (f != nullptr) std::fclose(f);
        }
        for (size_t l = 0; ok && l < recs.size(); ++l) ok = rec_ok(recs[l]);
        if (!ok) {
            std::error_code mv;
            std::filesystem::rename(cfg_.path, cfg_.path + ".rejected", mv);   // kept, not deleted
            std::fprintf(stderr, "ds4: layer rule: %s does not match this model or is incomplete: not applied, kept as %s.rejected, starting fresh\n", cfg_.path.c_str(), cfg_.path.c_str());
            return "fresh (the file did not match)";
        }
        for (int l = 0; l < nl_; ++l) {
            const Rec& r = recs[(size_t) l];
            Hist& h = hist_[(size_t) l];
            std::memcpy(h.cnt, r.cnt, sizeof h.cnt);
            std::memcpy(h.wsum, r.wsum, sizeof h.wsum);
            LearnState& L = ls_[(size_t) l];
            L.all.n = r.a_n, L.all.mean = r.a_mean, L.all.m2 = r.a_m2;
            L.fit.n = r.f_n, L.fit.mean = r.f_mean, L.fit.m2 = r.f_m2;
            L.hold.n = r.h_n, L.hold.mean = r.h_mean, L.hold.m2 = r.h_m2;
            L.settled = r.settled != 0u && learn_;   // (a state saved by a run that learned is applied only to a run that learns)
            L.cost = r.cost, L.tau_at = r.tau_at, L.resets = r.resets;
        }
        return "loaded";
    }

    std::mutex mu_;
    Cfg cfg_;
    int nl_ = 0;
    bool on_ = false, rule_ = false, learn_ = false, sub_ = false, want_hist_ = false;
    std::vector<Hist> hist_;
    std::vector<LearnState> ls_;
    std::vector<char> elig_, covered_;
    std::vector<double> shape_;
    std::atomic<float> tau_[kMaxLayers];
    std::atomic<float> bm_[kMaxLayers];
    std::atomic<uint32_t> win_{0}, gen_{1};
    std::atomic<bool> feed_{true};
    bool settled_ = false, first_ = true, dirty_ = false;
    uint32_t calm_ = 0;
    uint64_t n_fed_ = 0;
    std::atomic<uint64_t> n_lay_{0}, n_flat_{0}, n_diff_{0}, n_lay_i_{0}, n_flat_i_{0}, n_diff_i_{0};
};

}  // namespace lr
}  // namespace strata::ds4
