// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
// src/ds4/ds4_model.cu - DeepSeek-V4.1-Flash on Maya (see ds4_model.hpp).
//
// The layer, for one token at position p (DeepSeek's inference/model.py, Block.forward with the lagged pre-mix):
//   [Engram, layers 1 and 14]  h += gate(h, key) * value from 24 n-gram rows of the FP8 tables
//   a_pre, a_post, a_comb = hc_mixes(h);  x = rmsnorm(sum_s pre[s] h[s])   (pre: the previous layer's f_pre)
//   attention(x): q from the low-rank wq_a / wq_b, one shared K = V row per token in a 128-slot window ring, plus
//                 (compress ratio > 0) up to 512 compressed rows the indexer picks; a learned sink per head; the
//                 output's rotary part rotated back, rounded to FP8, through the grouped wo_a and wo_b
//   h = post * attn + comb^T h;  f_* = hc_mixes(h);  x = rmsnorm(sum_s a_pre[s] h[s])
//   moe(x): 6 of 384 routed experts (sqrt-softplus scores, biased top-k) + the shared expert
//   h = post * moe + comb^T h;  pre = f_pre
// and after the last layer logits = head(rmsnorm(sum_s pre[s] h[s])).
#include "ds4_launch.h"   // strata_ds4_launch: <<<>>> on CUDA and HIP, a dispatch on Metal
#include "ds4_model.hpp"
#include "ds4_pick_rule.hpp"
#include "ds4_experts_rule.hpp"
#include "ds4_engram_io.hpp"

#include "ds4_gguf.cuh"
#include "ds4_iq.cuh"
#include "ds4_lalearn.cuh"
#include "ds4_gguf_cpu.hpp"
#include "ds4_kernels.cuh"
#include "ds4_os.hpp"
#include "ds4_pool.hpp"
#include "ds4_store.hpp"
#include "ds4_timeline.hpp"
#include "ds4_standin_tune.hpp"
#include "ds4_layer_rule.hpp"
#include "ds4_subfit.hpp"
#include "ds4_standin_pool.hpp"
#include "ds4_vision.cuh"
#include "strata/dsv41/exl3_cpu.hpp"
#include "strata/dsv41/exl3.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/dsv41/moe_win.hpp"
#include "strata/dsv41/sampler.hpp"
#if defined(STRATA_USE_HIP)
#include "wmma_gemm.h"   // strata_pf_gemm_f16_ld: the RDNA3 WMMA dense GEMM (gemm() prefers it over hipBLAS on gfx11; -Isrc/prefill)
#endif

#include <cublas_v2.h>
#include <cuda_runtime.h>

#if defined(STRATA_METAL)
extern "C" void ds4_busy_begin();
extern "C" void ds4_busy_end();
#include <sys/sysctl.h>
#include <mach/mach.h>
#endif
#include <algorithm>
#include <array>
#include <condition_variable>
#include <deque>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <queue>
#include <future>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#if defined(_MSC_VER)
#define strtok_r strtok_s
#endif

namespace strata::ds4 {
namespace x3 = strata::dsv41k::exl3;
namespace kc = strata::dsv41k::cpu;
namespace gf = strata::dsv41k::glmf;
namespace gg = strata::ds4::gguf;

#define CK(call)                                                                            \
    do {                                                                                    \
        cudaError_t e_ = (call);                                                            \
        if (e_ != cudaSuccess) {                                                            \
            err = std::string(#call) + ": " + cudaGetErrorString(e_);                       \
            return false;                                                                   \
        }                                                                                   \
    } while (0)

namespace {

// A HIP build (the share-based defaults below are gated on the devices being RDNA4, Impl::rdna4()).
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
constexpr bool kHipBuild = true;
#else
constexpr bool kHipBuild = false;
#endif

// an environment variable as 0 / 1, or -1 when it is not set (the rules in ds4_experts_rule.hpp take this form)
int env_tri(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
}

// ---- S6 (DS4_CROSS_SWAP): the pure target / role / pairing computation (no engine state; DS4_XS_SELFTEST=1 runs it on a built-in example) ----
// Integer targets, one per layer (non-eligible layers 0): each eligible layer's share of the TOTAL resident count in proportion to its factor, kept
// within clamp_lo..clamp_hi x the mean (as whole experts: ceil(lo)..floor(hi)); a layer clamped at a bound is fixed there and the rest are scaled
// over what remains (repeated); the sum of the targets is EXACTLY the total (largest remainder), so a layer above its target always has a layer below.
std::vector<int> xs_targets(const std::vector<int>& cnt, const std::vector<float>& fac, const std::vector<char>& elig, double clamp_lo, double clamp_hi) {
    const size_t NL = cnt.size();
    std::vector<int> ti(NL, 0);
    long tot = 0;
    int n = 0;
    for (size_t il = 0; il < NL; ++il)
        if (elig[il]) { tot += cnt[il]; ++n; }
    if (n == 0) return ti;
    const double mean = (double) tot / n, lo = clamp_lo * mean, hi = clamp_hi * mean;
    const int lo_i = (int) std::ceil(lo - 1e-9), hi_i = std::max(lo_i, (int) std::floor(hi + 1e-9));
    std::vector<double> t(NL, mean);
    std::vector<char> fixed(NL, 0);
    for (int round = 0; round < 16; ++round) {
        double fsum = 0.0, ffree = 0.0;
        for (size_t il = 0; il < NL; ++il) {
            if (!elig[il]) continue;
            if (fixed[il]) fsum += t[il]; else ffree += fac[il];
        }
        bool changed = false;
        for (size_t il = 0; il < NL; ++il) {
            if (!elig[il] || fixed[il]) continue;
            const double v = ((double) tot - fsum) * fac[il] / std::max(1e-9, ffree);
            if (v < lo) { t[il] = lo; fixed[il] = 1; changed = true; }
            else if (v > hi) { t[il] = hi; fixed[il] = 1; changed = true; }
            else t[il] = v;
        }
        if (!changed) break;
    }
    long sum = 0;
    for (size_t il = 0; il < NL; ++il) {
        if (!elig[il]) continue;
        ti[il] = std::min(hi_i, std::max(lo_i, (int) std::floor(t[il] + 1e-9)));
        sum += ti[il];
    }
    // the remainder, one expert at a time: to the layers whose real target is furthest above their whole one (or from those furthest below)
    for (long guard = 0; sum != tot && guard < 4L * (long) NL + std::labs(tot - sum); ++guard) {
        const bool add = sum < tot;
        int best = -1;
        double bv = 0.0;
        for (size_t il = 0; il < NL; ++il) {
            if (!elig[il] || (add ? ti[il] >= hi_i : ti[il] <= lo_i)) continue;
            const double r = t[il] - (double) ti[il];   // (>0: the layer's real target is above its whole one)
            const double v = add ? r : -r;
            if (best < 0 || v > bv) { best = (int) il; bv = v; }
        }
        if (best < 0) break;
        ti[(size_t) best] += add ? 1 : -1;
        sum += add ? 1 : -1;
    }
    return ti;
}
// each layer's role against its target: +1 donor, -1 receiver, 0 on target.  A layer is outside its tolerance when its count differs from its target by
// more than tol (tol_frac of the mean, at least ONE slot - not two: with a mean of 7 resident experts a layer, factors of +-25% are +-2 slots, which
// a floor of 2 hid completely).  When one side is empty but the other is not (a layer far over and every other within tolerance, or the reverse) the
// within-tolerance layers on the missing side that are off target at all are taken as that side, so a layer outside its tolerance always finds a
// partner and the state is never settled while a donor-receiver pair exists.  Returns {donors, receivers}.
std::pair<int, int> xs_roles(const std::vector<int>& cnt, const std::vector<int>& target, const std::vector<char>& elig, double tol, std::vector<signed char>& role) {
    const size_t NL = cnt.size();
    role.assign(NL, 0);
    int nd = 0, nr = 0;
    for (size_t il = 0; il < NL; ++il) {
        if (!elig[il]) continue;
        const double dev = (double) (cnt[il] - target[il]);
        nd += dev > tol ? 1 : 0;
        nr += dev < -tol ? 1 : 0;
    }
    const bool relax_r = nd > 0 && nr == 0, relax_d = nr > 0 && nd == 0;
    nd = nr = 0;
    for (size_t il = 0; il < NL; ++il) {
        if (!elig[il]) continue;
        const double dev = (double) (cnt[il] - target[il]);
        if (dev > (relax_d ? 0.0 : tol)) { role[il] = 1; ++nd; }
        else if (dev < -(relax_r ? 0.0 : tol)) { role[il] = -1; ++nr; }
    }
    return {nd, nr};
}
// the whole plan as {from layer, to layer, slots}: the most over-target donor gives to the receiver with the highest factor (its miss share), each
// move as many slots as both can take; the counts after the plan are returned in `after`
std::vector<std::array<int, 3>> xs_plan_moves(const std::vector<int>& cnt, const std::vector<int>& target, const std::vector<float>& fac, const std::vector<char>& elig,
                                              double tol, std::vector<int>& after) {
    std::vector<signed char> role;
    xs_roles(cnt, target, elig, tol, role);
    after = cnt;
    std::vector<std::array<int, 3>> mv;
    const size_t NL = cnt.size();
    for (;;) {
        int d = -1, r = -1;
        for (size_t il = 0; il < NL; ++il) {
            if (!elig[il]) continue;
            if (role[il] > 0 && after[il] > target[il] && (d < 0 || after[il] - target[il] > after[(size_t) d] - target[(size_t) d])) d = (int) il;
            if (role[il] < 0 && after[il] < target[il] && (r < 0 || fac[il] > fac[(size_t) r])) r = (int) il;
        }
        if (d < 0 || r < 0) break;
        const int k = std::min(after[(size_t) d] - target[(size_t) d], target[(size_t) r] - after[(size_t) r]);
        mv.push_back({d, r, k});
        after[(size_t) d] -= k;
        after[(size_t) r] += k;
    }
    return mv;
}
// DS4_XS_SELFTEST=1: Maya-XS's logged situation (28 layers of one slot size; resident counts mostly 6-8, one layer holding 39; miss shares 0.37..0.89)
// run through the functions above.  Prints the targets, the planned moves and PASS / FAIL.  Returns true on PASS.
bool xs_selftest() {
    const int NL = 28;
    std::vector<int> cnt((size_t) NL, 6);
    cnt[0] = 39;
    for (int i : {3, 8, 12, 17, 21, 26}) cnt[(size_t) i] = 7;
    for (int i : {5, 10, 15, 20}) cnt[(size_t) i] = 8;   // (17 layers of 6, six of 7, four of 8, one of 39: 215 in all, mean 7.68)
    std::vector<double> share((size_t) NL);
    for (int i = 0; i < NL; ++i) share[(size_t) i] = 0.37 + 0.52 * (double) ((i * 11) % NL) / (NL - 1);   // (a spread of 0.37..0.89; layer 0 the lowest)
    double sm = 0.0;
    for (double s : share) sm += s;
    sm /= NL;
    std::vector<float> fac((size_t) NL);
    for (int i = 0; i < NL; ++i) fac[(size_t) i] = (float) std::min(2.0, std::max(0.5, share[(size_t) i] / sm));
    const std::vector<char> elig((size_t) NL, 1);
    long tot = 0;
    for (int c : cnt) tot += c;
    const double mean = (double) tot / NL;
    const std::vector<int> tg = xs_targets(cnt, fac, elig, 0.5, 2.0);
    const double tol = std::max(1.0, 0.05 * mean);
    std::vector<int> after;
    const auto mv = xs_plan_moves(cnt, tg, fac, elig, tol, after);
    std::vector<signed char> role;
    const auto nr = xs_roles(cnt, tg, elig, tol, role);
    std::fprintf(stderr, "ds4 XS-SELFTEST: %d layers, %ld resident experts (mean %.2f), tolerance %.2f; before the plan: %d donors, %d receivers\n", NL, tot, mean, tol, nr.first, nr.second);
    for (int i = 0; i < NL; ++i)
        std::fprintf(stderr, "ds4 XS-SELFTEST: layer %2d share %.3f factor %.2f count %2d target %2d after %2d\n", i, share[(size_t) i], (double) fac[(size_t) i], cnt[(size_t) i], tg[(size_t) i], after[(size_t) i]);
    long moved = 0;
    int from0 = 0;
    for (const auto& m : mv) {
        std::fprintf(stderr, "ds4 XS-SELFTEST: move %2d slots: layer %2d (share %.3f) -> layer %2d (share %.3f)\n", m[2], m[0], share[(size_t) m[0]], m[1], share[(size_t) m[1]]);
        moved += m[2];
        if (m[0] == 0) from0 += m[2];
    }
    const int lo_i = (int) std::ceil(0.5 * mean - 1e-9), hi_i = (int) std::floor(2.0 * mean + 1e-9);
    long tsum = 0, asum = 0;
    bool in_bounds = true;
    int top = 0;
    for (int i = 0; i < NL; ++i) {
        tsum += tg[(size_t) i];
        asum += after[(size_t) i];
        in_bounds = in_bounds && tg[(size_t) i] >= lo_i && tg[(size_t) i] <= hi_i && after[(size_t) i] >= lo_i && after[(size_t) i] <= hi_i;
        if (share[(size_t) i] > share[(size_t) top]) top = i;
    }
    const bool conserved = tsum == tot && asum == tot;
    const bool from_pile = from0 == cnt[0] - tg[0] && after[0] == tg[0];       // (the 39-layer gives everything above its target)
    const bool to_top = after[(size_t) top] > cnt[(size_t) top];               // (the highest-share layer gains)
    bool top_ok = true;                                                        // (every layer with a share of 0.80+ ends at or above the mean's floor)
    for (int i = 0; i < NL; ++i)
        if (share[(size_t) i] >= 0.80 && after[(size_t) i] < (int) std::floor(mean)) top_ok = false;
    bool roles_ok = true;                                                      // (only donors give, only receivers take)
    for (const auto& m : mv) roles_ok = roles_ok && role[(size_t) m[0]] > 0 && role[(size_t) m[1]] < 0;
    const bool ok = conserved && in_bounds && from_pile && to_top && top_ok && roles_ok && nr.first > 0 && nr.second > 0 && moved > 0;
    std::fprintf(stderr, "ds4 XS-SELFTEST: %ld slots planned in %zu moves; total conserved %s (targets %ld, after %ld, before %ld); every count within %d..%d: %s; "
                         "layer 0 gives its %d surplus: %s; highest-share layer %d %d -> %d: %s; shares >= 0.80 end >= floor(mean): %s; only donors give, only receivers take: %s\n",
                 moved, mv.size(), conserved ? "yes" : "NO", tsum, asum, tot, lo_i, hi_i, in_bounds ? "yes" : "NO", cnt[0] - tg[0], from_pile ? "yes" : "NO", top,
                 cnt[(size_t) top], after[(size_t) top], to_top ? "yes" : "NO", top_ok ? "yes" : "NO", roles_ok ? "yes" : "NO");
    std::fprintf(stderr, "ds4 XS-SELFTEST: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ---- DS4_LAYER_SELFTEST=1: the per-layer thresholds, cost learning, budget multipliers and the state file (ds4_layer_rule.hpp) on a built-in example, no GPU ----
// 12 layers; layer l's picks have shares of x = s_l (0.2 + 1.6 u), s_l = 0.02 + 0.012 (l % 6), 3000 picks a layer (layers 10, 11: 40, too few); the true cost of
// dropping a pick in layer l is made to grow as s_l^2, so the shape taken from the router weights alone should put the tight thresholds on the costly layers.
bool lr_selftest() {
    namespace lr = strata::ds4::lr;
    bool all = true;
    auto chk = [&all](const char* what, bool ok, double a, double b) {
        std::fprintf(stderr, "ds4 LAYER-SELFTEST: %-62s %s (%.5g vs %.5g)\n", what, ok ? "ok" : "FAIL", a, b);
        all = all && ok;
    };
    const int NL = 12;
    const double tau = 0.05;
    uint64_t seed = 88172645463325252ull;
    auto u01 = [&seed]() {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return (double) ((seed >> 11) + 1ull) / 9007199254740993.0;
    };
    std::vector<lr::Hist> h((size_t) NL);
    std::vector<std::vector<double>> xs((size_t) NL);
    std::vector<double> cost((size_t) NL), sc((size_t) NL);
    for (int l = 0; l < NL; ++l) {
        sc[(size_t) l] = 0.02 + 0.012 * (double) (l % 6);
        cost[(size_t) l] = (sc[(size_t) l] / 0.02) * (sc[(size_t) l] / 0.02);
        const int n = l < 10 ? 3000 : 40;
        for (int i = 0; i < n; ++i) {
            const double x = sc[(size_t) l] * (0.2 + 1.6 * u01());
            xs[(size_t) l].push_back(x);
            lr::hist_add(h[(size_t) l], x);
        }
    }
    const std::vector<char> elig((size_t) NL, 1);
    const lr::Solve s = lr::solve(h, elig, tau, 0.0);
    chk("solve ok, 10 layers covered (2 have too few picks)", s.ok && s.covered == 10, (double) s.covered, 10.0);
    chk("a layer with too few picks keeps the flat threshold", s.tau[10] == tau && s.tau[11] == tau, s.tau[10], tau);
    double f = 0.0, fixed = 0.0;
    for (int l = 0; l < NL; ++l) {
        if (s.shape[(size_t) l] > 0.0) f += lr::hist_below(h[(size_t) l], s.tau[(size_t) l]);
        else fixed += lr::hist_below(h[(size_t) l], tau);
    }
    chk("equal skip count: the layers together skip what the flat rule skips", std::fabs(f - (s.target - fixed)) <= 0.005 * s.target + 1.0, f, s.target - fixed);
    bool mono = true;
    for (int l = 1; l < 6; ++l) mono = mono && s.tau[(size_t) l] < s.tau[(size_t) l - 1];
    chk("a layer whose weakest picks weigh more gets a tighter threshold", mono, s.tau[0], s.tau[5]);
    auto proxy = [&](const std::vector<double>& t) {
        double p = 0.0;
        for (int l = 0; l < NL; ++l)
            for (double x : xs[(size_t) l])
                if (x < t[(size_t) l]) p += cost[(size_t) l] * x * x;
        return p;
    };
    const double pl = proxy(s.tau), pf = proxy(std::vector<double>((size_t) NL, tau));
    chk("cost-weighted error of the skipped picks: per-layer <= flat", pl <= pf, pl, pf);
    const lr::Solve sh = lr::solve(h, elig, tau, 0.3);
    double fs = 0.0, total = 0.0;
    for (int l = 0; l < NL; ++l) {
        fs += lr::hist_below(h[(size_t) l], sh.tau[(size_t) l]);
        total += lr::hist_total(h[(size_t) l]);
    }
    chk("share mode: 30% of the picks are left out", sh.ok && std::fabs(fs - 0.3 * total) <= 0.01 * total, fs, 0.3 * total);
    // learning, the hold-out check, the budget
    lr::LayerRule::Cfg c;
    c.nl = 4;
    c.tau = tau;
    c.learn = true;
    c.sub = true;
    c.fp = 7;
    lr::LayerRule a;
    a.configure(c);
    for (int i = 0; i < 600; ++i) {
        a.note_cost(0, 1.0 * (0.5 + u01()));
        a.note_cost(3, 4.0 * (0.5 + u01()));
    }
    for (int i = 0; i < 4096; ++i) a.note_cost(1, (i & 1) ? 3.0 : 1.0);   // the two halves disagree: never settles, starts over at the cap
    for (int i = 0; i < 10; ++i) a.note_cost(2, 1.0);
    chk("stable layers settle (0 and 3)", a.settled_layer(0) && a.settled_layer(3), a.settled_layer(0), a.settled_layer(3));
    chk("a layer whose halves disagree does not settle and starts over", !a.settled_layer(1) && a.resets(1) == 1u, (double) a.resets(1), 1.0);
    chk("a layer with 10 samples does not settle", !a.settled_layer(2), (double) a.cost_samples(2), 10.0);
    chk("a settled layer is not asked to learn, the others are", !a.learning(0) && a.learning(1) && a.learning(2), 0.0, 0.0);
    const double b0 = a.budget_mult(0), b3 = a.budget_mult(3);
    chk("budget: the layer that costs 4x gets the tighter budget", b3 < b0 && std::fabs(0.5 * (b0 + b3) - 1.0) < 1e-3, b3, b0);
    chk("budget: unsettled layers keep 1", a.budget_mult(1) == 1.0f && a.budget_mult(2) == 1.0f, a.budget_mult(1), a.budget_mult(2));
    // the state file: whole or nothing, kept aside when it does not fit
    namespace fsys = std::filesystem;
    const std::string p = (fsys::temp_directory_path() / "ds4-layer-rule-selftest.bin").string();
    std::error_code ec;
    fsys::remove(p, ec);
    fsys::remove(p + ".rejected", ec);
    fsys::remove(p + ".tmp", ec);
    c.path = p;
    lr::LayerRule w;
    w.configure(c);
    for (int i = 0; i < 600; ++i) w.note_cost(0, 1.0 * (0.5 + u01()));
    for (int l = 0; l < 4; ++l) {
        std::vector<float> x(500);
        for (float& v : x) v = (float) (0.02 + 0.05 * u01());
        w.note_candidates(l, x.data(), (int) x.size());
    }
    w.save();
    lr::LayerRule r;
    r.configure(c);
    chk("state file: a fresh run reads back what was saved", r.settled_layer(0) && r.picks_seen(2) == 500.0 && r.cost_samples(0) == w.cost_samples(0), r.picks_seen(2), 500.0);
    lr::LayerRule::Cfg c2 = c;
    c2.fp = 8;
    lr::LayerRule r2;
    r2.configure(c2);
    chk("state file: another model's fingerprint is not applied, file kept aside", !r2.settled_layer(0) && r2.picks_seen(2) == 0.0 && fsys::exists(p + ".rejected", ec), r2.picks_seen(2), 0.0);
    fsys::remove(p + ".rejected", ec);
    const float one_x = 0.03f;
    w.note_candidates(0, &one_x, 1);
    w.save();
    const uintmax_t sz = fsys::file_size(p, ec);
    fsys::resize_file(p, sz > 10 ? sz - 10 : 0, ec);
    lr::LayerRule r3;
    r3.configure(c);
    chk("state file: a file cut short is rejected as a whole, kept aside", !r3.settled_layer(0) && r3.picks_seen(2) == 0.0 && fsys::exists(p + ".rejected", ec), r3.picks_seen(2), 0.0);
    fsys::remove(p, ec);
    fsys::remove(p + ".rejected", ec);
    fsys::remove(p + ".tmp", ec);
    std::fprintf(stderr, "ds4 LAYER-SELFTEST: %s\n", all ? "PASS" : "FAIL");
    return all;
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
// rows past the chunk that the Metal expert tile may read (its 16-row load of the last partial tile); CUDA and HIP allocate none
#if defined(STRATA_METAL)
constexpr size_t kH16Pad = 16;
#else
constexpr size_t kH16Pad = 0;
#endif
// the embedding rows' upload: asynchronous on the device's stream; on Metal a synchronous copy (the batched dispatches read the rows when
// they are committed, and h_emb is written again by the next window)
inline cudaError_t emb_upload(void* dst, const void* src, size_t n, cudaStream_t s) {
#if defined(STRATA_METAL)
    (void) s;
    return cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice);
#else
    return cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, s);
#endif
}

size_t align256(size_t n) { return (n + 255) & ~(size_t) 255; }

// part p of np of `whole` (a multiple of 128) in 128-blocks, as even as they go (whole / 128 % np parts a block more:
// those from part rot on, cyclically - so a group's layers, each its own rot, even out what each member holds):
// tensor parallel's columns of an FFN or of the head - an even split is what whole / np gave before
void split128(int whole, int np, int p, int& off, int& n, int rot = 0) {
    const int b = whole / 128, q = b / np, r = b % np;
    auto blocks = [&](int i) { return q + (((i - rot) % np + np) % np < r ? 1 : 0); };
    int at = 0;
    for (int i = 0; i < p; ++i) at += blocks(i);
    off = 128 * at;
    n = 128 * blocks(p);
}

std::string read_file(const std::string& p) {
    std::ifstream f(p);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}
std::vector<int> cpu_list(const std::string& s) {   // "0-3,8,10-11"
    std::vector<int> v;
    std::stringstream ss(s);
    std::string part;
    while (std::getline(ss, part, ',')) {
        if (part.empty() || part == "\n") continue;
        const size_t dash = part.find('-');
        const int a = std::atoi(part.c_str());
        const int b = dash == std::string::npos ? a : std::atoi(part.c_str() + dash + 1);
        for (int c = a; c <= b; ++c) v.push_back(c);
    }
    return v;
}
// each NUMA node's physical cores (the first logical CPU of each core), in order
std::vector<std::vector<int>> node_cores() {
#if defined(_WIN32)
    static const bool smt = [] {   // DS4_CPU_SMT=1: the second hardware thread of every core as well (memory-bound rows gain from it)
        const char* v = std::getenv("DS4_CPU_SMT");
        return v != nullptr && std::atoi(v) != 0;
    }();
    std::vector<std::vector<int>> nodes = os::node_cores(smt);
#else
    std::vector<std::vector<int>> nodes;
    for (int n = 0; n < 64; ++n) {
        const std::string cl = read_file("/sys/devices/system/node/node" + std::to_string(n) + "/cpulist");
        if (cl.empty()) break;
        std::vector<int> cores;
        for (int c : cpu_list(cl)) {
            const std::vector<int> sib = cpu_list(
                read_file("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list"));
            if (sib.empty() || sib[0] == c) cores.push_back(c);
        }
        if (!cores.empty()) nodes.push_back(cores);
    }
#endif
    if (nodes.empty()) {
        std::vector<int> all;
        for (unsigned c = 0; c < std::max(1u, std::thread::hardware_concurrency() / 2); ++c) all.push_back((int) c);
        nodes.push_back(all);
    }
    return nodes;
}
// anonymous memory on one NUMA node (node < 0: wherever the first touch puts it), transparent huge pages
void* node_map(size_t bytes, int node, int n_nodes) { return os::anon_alloc(bytes, node, n_nodes); }
void pin_self(int cpu) { os::pin_self(cpu); }
// the RAM this process can still get: MemAvailable, and below it the tightest cgroup v2 limit on the way to the root
// (its limit less what is charged, the page cache counted as free: the kernel takes it back); ~0: not known
uint64_t ram_avail() {
#if defined(_WIN32)
    return os::ram_avail();
#endif
    uint64_t avail = ~uint64_t{0};
    {
        std::istringstream mi(read_file("/proc/meminfo"));
        std::string k;
        uint64_t kb = 0;
        while (mi >> k >> kb) {
            if (k == "MemAvailable:") avail = kb << 10;
            mi.ignore(64, '\n');
        }
    }
    std::string cg = read_file("/proc/self/cgroup");   // "0::/user.slice/..."
    const size_t at = cg.find("0::");
    if (at == std::string::npos) return avail;
    cg = cg.substr(at + 3);
    cg = cg.substr(0, cg.find('\n'));
    for (;;) {
        const std::string dir = "/sys/fs/cgroup" + (cg == "/" ? std::string() : cg);
        const std::string mx = read_file(dir + "/memory.max");
        if (!mx.empty() && mx.compare(0, 3, "max") != 0) {
            const uint64_t lim = std::strtoull(mx.c_str(), nullptr, 10);
            const uint64_t cur = std::strtoull(read_file(dir + "/memory.current").c_str(), nullptr, 10);
            uint64_t file = 0;
            std::istringstream st(read_file(dir + "/memory.stat"));
            std::string k;
            uint64_t v = 0;
            while (st >> k >> v)
                if (k == "file") file = v;
            const uint64_t used = cur > file ? cur - file : 0;
            avail = std::min(avail, lim > used ? lim - used : 0);
        }
        if (cg.empty() || cg == "/") break;
        const size_t sl = cg.rfind('/');
        cg = sl == 0 || sl == std::string::npos ? "/" : cg.substr(0, sl);
    }
    return avail;
}

// the device memory the experts' placement may count on: cudaMemGetInfo's free, but on an integrated NVIDIA GPU on Linux
// (a DGX Spark's GB10, one memory with the CPU) what the kernel can still give back, MemAvailable less
// DS4_UMA_HEADROOM_GIB (6): cudaMemGetInfo counts only MemFree there, and the model's files just read fill the page cache
// (measured on a GB10: 55 GB "free" with 115 GB available).  Not on HIP: a Strix Halo's GPU memory is its carve-out plus
// the GTT pool, which hipMemGetInfo already counts and MemAvailable may exceed
size_t uma_free(int dev, size_t fr) {
#if !defined(_WIN32) && !defined(STRATA_USE_HIP)
    int integrated = 0;
    if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return fr;
    }
    if (!integrated) return fr;
    const char* h = std::getenv("DS4_UMA_HEADROOM_GIB");
    const uint64_t head = (uint64_t) (h ? std::atof(h) : 6.0) << 30, avail = ram_avail();
    if (avail != ~uint64_t{0} && avail > head && avail - head > fr) return (size_t) (avail - head);
#else
    (void) dev;
#endif
    return fr;
}
// a GPU that shares the PC's memory (a Mac, a Spark's GB10, a Strix Halo, an APU): nothing to give back by keeping the tower in host memory
bool gpu_integrated(int dev) {
#if defined(STRATA_METAL)
    (void) dev;
    return true;
#else
    int v = 0;
    if (cudaDeviceGetAttribute(&v, cudaDevAttrIntegrated, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return v != 0;
#endif
}
// cudaMemGetInfo for the current device, with uma_free's view on an integrated GPU (Maya v1.1.20's mem_info; the Windows APU
// dedicated-memory clamp (strata/platform/dedicated.hpp) is not ported: commit_charged covers that PC here)
cudaError_t mem_info(size_t* free_b, size_t* total_b) {
    int dev = 0;
    (void) cudaGetDevice(&dev);
    const cudaError_t e = cudaMemGetInfo(free_b, total_b);
    if (e == cudaSuccess) *free_b = uma_free(dev, *free_b);
    return e;
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {   // subnormal
            int ee = -1;
            uint32_t mm = m;
            do {
                ++ee;
                mm <<= 1;
            } while ((mm & 0x400) == 0);
            u = s | (uint32_t) (127 - 15 - ee) << 23 | (mm & 0x3ff) << 13;
        }
    } else if (e == 31) u = s | 0x7f800000u | m << 13;
    else u = s | (e - 15 + 127) << 23 | m << 13;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ------------------------------------------------------------------ the pack
struct Tensor {
    std::string dtype;
    int file = -1;
    uint64_t off = 0, bytes = 0;
    std::vector<int64_t> shape;
};

struct Pack {
    std::string dir, model_dir;
    std::unordered_map<std::string, std::string> kv;
    std::vector<std::string> files;
    std::vector<os::fd_t> fds;
    std::unordered_map<std::string, Tensor> t;
    int eg_vocab = 0, eg_layers = 0, eg_ngram = 0, eg_heads = 0, eg_hd = 0, eg_pad = 0;
    std::vector<int32_t> eg_map;
    std::vector<int64_t> eg_mult, eg_primes, eg_off;
    // format gguf (tools/ds4/pack_gguf.py): the files are a GGUF's shards, every one mapped at load (map()) - the
    // routed experts are always read in place (the OS page cache their RAM tier, the disk the rest)
    bool gguf = false;

    std::vector<std::pair<uint8_t*, size_t>> maps;   // file -> its read-only mapping (map(): the experts in place)
    std::vector<os::fd_t> dfds;   // (gguf) file -> unbuffered (os::open_direct; kBadFd: buffered reads only)
    std::vector<os::fd_t> pfds;   // (gguf) file -> for reads from many threads at once (os::open_par)

    ~Pack() {
        for (auto& m : maps) os::unmap(m.first, m.second);
        for (os::fd_t fd : fds) os::close_fd(fd);
        for (os::fd_t fd : dfds) os::close_fd(fd);
        for (os::fd_t fd : pfds) os::close_fd(fd);
    }
    // file i mapped whole, read-only (once; not thread-safe: called while loading)
    const uint8_t* map(int file) {
        if (maps.size() < fds.size()) maps.resize(fds.size(), {nullptr, 0});
        auto& m = maps[(size_t) file];
        if (m.first == nullptr) {
            const uint64_t size = os::file_size(fds[(size_t) file]);
            void* p = os::map_ro(fds[(size_t) file], size);
            if (p == nullptr) return nullptr;
            m = {(uint8_t*) p, (size_t) size};
        }
        return m.first;
    }

    bool load(const std::string& d, std::string& err) {
        dir = d;
        {
            std::ifstream f(d + "/ds4.txt");
            if (!f) {
                err = d + "/ds4.txt: not found (run tools/ds4/pack.py --model <model>)";
                return false;
            }
            std::string line;
            while (std::getline(f, line)) {
                const size_t sp = line.find(' ');
                if (sp == std::string::npos) continue;
                kv[line.substr(0, sp)] = line.substr(sp + 1);
            }
        }
        model_dir = str("model_dir");
        std::FILE* f = std::fopen((d + "/tensors.txt").c_str(), "r");
        if (f == nullptr) {
            err = d + "/tensors.txt: not found";
            return false;
        }
        std::vector<char> buf(1 << 16);
        while (std::fgets(buf.data(), (int) buf.size(), f) != nullptr) {
            char* s = buf.data();
            if (s[0] == 'f') {   // file <i> <name>
                char name[4096];
                int i = 0;
                if (std::sscanf(s, "file %d %4095s", &i, name) == 2) {
                    if ((int) files.size() <= i) files.resize((size_t) i + 1);
                    files[(size_t) i] = name;
                }
                continue;
            }
            if (s[0] != 't') continue;
            char* save = nullptr;
            ::strtok_r(s, " \n", &save);
            const char* name = ::strtok_r(nullptr, " \n", &save);
            const char* dt = ::strtok_r(nullptr, " \n", &save);
            const char* fi = ::strtok_r(nullptr, " \n", &save);
            const char* off = ::strtok_r(nullptr, " \n", &save);
            const char* nb = ::strtok_r(nullptr, " \n", &save);
            if (name == nullptr || nb == nullptr) continue;
            Tensor x;
            x.dtype = dt;
            x.file = std::atoi(fi);
            x.off = std::strtoull(off, nullptr, 10);
            x.bytes = std::strtoull(nb, nullptr, 10);
            while (const char* dim = ::strtok_r(nullptr, " \n", &save)) x.shape.push_back(std::atoll(dim));
            t.emplace(name, std::move(x));
        }
        std::fclose(f);
        for (const std::string& fn : files) {
            const std::string p = model_dir + "/" + fn;
            const os::fd_t fd = os::open_ro(p);
            if (fd == os::kBadFd) {
                err = p + ": cannot open";
                return false;
            }
            fds.push_back(fd);
        }
        gguf = str("format") == "gguf";
        if (gguf)
            for (size_t i = 0; i < fds.size(); ++i) {
                if (map((int) i) == nullptr) {
                    err = model_dir + "/" + files[i] + ": cannot map";
                    return false;
                }
                dfds.push_back(os::open_direct(model_dir + "/" + files[i]));
                pfds.push_back(os::open_par(model_dir + "/" + files[i]));
            }
        // the Engram tables
        std::FILE* e = std::fopen((d + "/engram.bin").c_str(), "rb");
        if (e == nullptr) {
            err = d + "/engram.bin: not found";
            return false;
        }
        char magic[4];
        int32_t hdr[6];
        bool ok = std::fread(magic, 1, 4, e) == 4 && std::memcmp(magic, "DSE1", 4) == 0 &&
                  std::fread(hdr, 4, 6, e) == 6;
        if (ok) {
            eg_vocab = hdr[0], eg_layers = hdr[1], eg_ngram = hdr[2], eg_heads = hdr[3], eg_hd = hdr[4], eg_pad = hdr[5];
            const int cols = (eg_ngram - 1) * eg_heads;
            eg_map.resize((size_t) eg_vocab);
            eg_mult.resize((size_t) eg_layers * eg_ngram);
            eg_primes.resize((size_t) eg_layers * cols);
            eg_off.resize((size_t) eg_layers * cols);
            ok = std::fread(eg_map.data(), 4, eg_map.size(), e) == eg_map.size() &&
                 std::fread(eg_mult.data(), 8, eg_mult.size(), e) == eg_mult.size() &&
                 std::fread(eg_primes.data(), 8, eg_primes.size(), e) == eg_primes.size() &&
                 std::fread(eg_off.data(), 8, eg_off.size(), e) == eg_off.size();
        }
        std::fclose(e);
        if (!ok) {
            err = d + "/engram.bin: unreadable";
            return false;
        }
        return true;
    }

    std::string str(const std::string& k, const std::string& def = "") const {
        auto it = kv.find(k);
        return it == kv.end() ? def : it->second;
    }
    double num(const std::string& k, double def) const {
        auto it = kv.find(k);
        return it == kv.end() ? def : std::atof(it->second.c_str());
    }
    std::vector<int> list(const std::string& k) const {
        std::vector<int> v;
        std::stringstream ss(str(k));
        std::string x;
        while (std::getline(ss, x, ','))
            if (!x.empty()) v.push_back(std::atoi(x.c_str()));
        return v;
    }
    const Tensor* get(const std::string& n) const {
        auto it = t.find(n);
        return it == t.end() ? nullptr : &it->second;
    }
    bool read_at(int file, uint64_t off, uint64_t n, void* dst) const {   // (any thread; side by side where pfds is)
        if ((size_t) file < pfds.size() && pfds[(size_t) file] != os::kBadFd)
            return os::pread_par(pfds[(size_t) file], dst, n, off);
        return os::pread_full(fds[(size_t) file], dst, n, off);
    }
    bool read(const Tensor& x, void* dst) const { return read_at(x.file, x.off, x.bytes, dst); }
    const uint8_t* at(int file, uint64_t off) const { return maps[(size_t) file].first + off; }   // (gguf: mapped)
};

// ------------------------------------------------------------------ geometry
struct Geo {
    int vocab = 0, dim = 0, nl = 0, heads = 0, hd = 0, rd = 0, q_lora = 0, o_lora = 0, o_groups = 0, n_exp = 0,
        k_exp = 0, ff = 0, win = 0, hc = 0, sinkhorn = 0, ix_heads = 0, ix_hd = 0, ix_topk = 0, cand_src = -1,
        cand_topk = 0, cand_blk = 0, orig_ctx = 0, eos = 1;
    float eps = 1e-20f, hc_eps = 1e-6f, route_scale = 1.0f, lim = 0.0f;
    double rope_theta = 1e4, comp_theta = 1e4, factor = 1.0, beta_fast = 32, beta_slow = 1;
    std::vector<int> ratios, kv_src, ix_src, eg_layers;
    // the DSpark drafter (the checkpoint's mtp.* blocks): a block of [seed, noise x (block - 1)] through n_mtp blocks
    int n_mtp = 0, d_block = 0, d_noise = 0, d_rank = 0, d_n_exp = 0, d_k = 0;
    std::vector<int> d_targets;

    void from(const Pack& p) {
        vocab = (int) p.num("vocab_size", 0), dim = (int) p.num("hidden_size", 0);
        nl = (int) p.num("num_hidden_layers", 0), heads = (int) p.num("num_attention_heads", 0);
        hd = (int) p.num("head_dim", 0), rd = (int) p.num("qk_rope_head_dim", 0);
        q_lora = (int) p.num("q_lora_rank", 0), o_lora = (int) p.num("o_lora_rank", 0);
        o_groups = (int) p.num("o_groups", 0), n_exp = (int) p.num("n_routed_experts", 0);
        k_exp = (int) p.num("num_experts_per_tok", 0), ff = (int) p.num("moe_intermediate_size", 0);
        win = (int) p.num("sliding_window", 0), hc = (int) p.num("hc_mult", 0);
        sinkhorn = (int) p.num("hc_sinkhorn_iters", 0), ix_heads = (int) p.num("index_n_heads", 0);
        ix_hd = (int) p.num("index_head_dim", 0), ix_topk = (int) p.num("index_topk", 0);
        cand_src = (int) p.num("candidate_source_layer_id", -1), cand_topk = (int) p.num("candidate_topk_blocks", 0);
        cand_blk = (int) p.num("candidate_block_size", 0);
        orig_ctx = (int) p.num("rope_scaling.original_max_position_embeddings", 0);
        eos = (int) p.num("eos_token_id", 1);
        eps = (float) p.num("rms_norm_eps", 1e-20), hc_eps = (float) p.num("hc_eps", 1e-6);
        route_scale = (float) p.num("routed_scaling_factor", 1.0), lim = (float) p.num("swiglu_limit", 0.0);
        rope_theta = p.num("rope_theta", 1e4), comp_theta = p.num("compress_rope_theta", 1e4);
        factor = p.num("rope_scaling.factor", 1.0), beta_fast = p.num("rope_scaling.beta_fast", 32);
        beta_slow = p.num("rope_scaling.beta_slow", 1);
        ratios = p.list("compress_ratios"), kv_src = p.list("kv_source_layer_ids");
        ix_src = p.list("index_source_layer_ids"), eg_layers = p.list("engram_layer_ids");
        d_block = (int) p.num("dspark_block_size", 0), d_noise = (int) p.num("dspark_noise_token_id", 0);
        d_rank = (int) p.num("dspark_markov_rank", 0), d_n_exp = (int) p.num("dspark_n_routed_experts", 0);
        d_k = (int) p.num("dspark_num_experts_per_tok", 0), d_targets = p.list("dspark_target_layer_ids");
        // the DSpark blocks: an EXL3 pack's, or a GGUF pack's from DeepSeek's checkpoint (tools/ds4/drafter_pack.py)
        n_mtp = d_block > 0 && (int) ratios.size() > nl &&
                        (p.get("mtp.0.attn.wq_a.trellis") != nullptr || p.get("mtp.0.attn.wq_a.weight") != nullptr)
                    ? (int) ratios.size() - nl : 0;
    }
};

// DeepSeek's precompute_freqs_cis frequencies (YaRN when original_seq_len > 0), in F32 as torch computes them
std::vector<float> rope_freqs(int dim, int original, double base, double factor, double beta_fast, double beta_slow) {
    std::vector<float> f((size_t) dim / 2);
    for (int i = 0; i < dim / 2; ++i) {
        const float e = (float) (2 * i) / (float) dim;
        f[(size_t) i] = 1.0f / std::pow((float) base, e);
    }
    if (original > 0) {
        auto corr = [&](double rot) {
            return dim * std::log(original / (rot * 2 * 3.14159265358979323846)) / (2 * std::log(base));   // (M_PI: not MSVC's)
        };
        const double low = std::max(std::floor(corr(beta_fast)), 0.0);
        const double high = std::min(std::ceil(corr(beta_slow)), (double) dim - 1);
        const float den = (float) std::max(high - low, 1e-3);
        for (int i = 0; i < dim / 2; ++i) {
            float ramp = ((float) i - (float) low) / den;
            ramp = std::min(1.0f, std::max(0.0f, ramp));
            const float smooth = 1.0f - ramp;
            f[(size_t) i] = f[(size_t) i] / (float) factor * (1.0f - smooth) + f[(size_t) i] * smooth;
        }
    }
    return f;
}

// ------------------------------------------------------------------ devices, layers
struct Dev {
    int id = 0;
    cudaStream_t st = nullptr;
    cudaEvent_t ev = nullptr, ev2 = nullptr;   // (ev2: the lookahead's guesses are on the host)
    int* ridx_a = nullptr;                      // (Metal) the next layers' guessed picks (2 x kPicks)
    float* rw_a = nullptr;
    size_t free0 = 0, total = 0, weights = 0, experts = 0, caches = 0, scratch = 0;
    std::vector<void*> allocs;
    // a window's scratch, rows of up to kWin tokens (the routed experts' rows: kWin * kPicks)
    float *h = nullptr, *h2 = nullptr, *x = nullptr, *qr = nullptr, *q = nullptr, *kvr = nullptr, *ckr = nullptr,
          *cgr = nullptr, *latent = nullptr, *ikr = nullptr, *iq = nullptr, *iw = nullptr, *scores = nullptr,
          *bm = nullptr, *o = nullptr, *oa = nullptr, *ao = nullptr, *mix = nullptr, *a_pre = nullptr,
          *a_post = nullptr, *a_comb = nullptr, *f_pre = nullptr, *f_post = nullptr, *f_comb = nullptr, *pre = nullptr,
          *glog = nullptr, *rw = nullptr, *moe_out = nullptr, *sg = nullptr, *su = nullptr, *sh = nullptr,
          *sh_out = nullptr, *cpu_part = nullptr, *eg_x = nullptr, *eg_kv = nullptr, *logits = nullptr,
          *freqs_win = nullptr, *freqs_comp = nullptr, *xe = nullptr, *xg = nullptr, *xu = nullptr, *xhh = nullptr,
          *ed = nullptr;
    float* glog_a = nullptr;   // lookahead: the next layers' gate logits on this layer's FFN input (rows 1024 apart; row dd for the learner's dist kDist[dd])
    int *ridx = nullptr, *topk = nullptr, *cand = nullptr, *tok = nullptr;
    unsigned long long* plan_ptr = nullptr;           // the decode path's VRAM experts (0: on the CPU lane)
    uint8_t* eg_rows = nullptr;
    uint16_t *emb_rows = nullptr, *ext = nullptr;   // the window's embedding rows; the window attention's rows
    AttnScratch attn_scr;   // a few queries' selected compressed rows decoded (sparse_attn)
    // the hand-off to the next device through pinned host memory (these cards copy peer to peer only through the
    // driver's staging, ~1.7 ms a copy): h | pre | topk | cand
    uint8_t* bounce = nullptr;
    cudaEvent_t ev_out = nullptr;
    float* tap = nullptr;   // a window's stream means before a DSpark target layer
    // threads / tensor parallelism: its group and its index in it, the group's all-reduces it took part in, xfer_put's
    // block counter, the hand-off to the next group (host-mapped: h | pre | topk | cand, then its flag), the window
    // MoE's grouping scratch
    int grp = 0, mi = 0;
    unsigned ar_seq = 0;
    unsigned* xcnt = nullptr;
    unsigned* hccnt = nullptr;   // [kWin] hc_mix_split's per-token block counters (zeroed at allocation, left zero)
    // the head group's members (the last layer's group): each its columns (split128 of V) of the head and the norms;
    // logits_part: a member's share of the logits (the lead's: where the others' land before they join its rows)
    x3::Mat head;
    float *norm_w = nullptr, *d_norm = nullptr, *logits_part = nullptr;
    unsigned head_seq = 0;
    // the drafter's markov bias over the head group (markov_share): this member's rows [mk_v0, mk_v0 + mk_vn) of the
    // markov head, the previous token's E row, the drafted tokens (the lead's: d_ints)
    uint16_t *mk_share = nullptr, *mk_erow = nullptr;
    int* mk_ints = nullptr;
    int mk_v0 = 0, mk_vn = 0;
    uint8_t* hand = nullptr;
    unsigned* hand_flag = nullptr;
    unsigned long long* grp_ptr = nullptr;
    int *grp_start = nullptr, *grp_ent = nullptr, *n_groups = nullptr;
};

// the chunked prompt path's buffers on a device: a chunk of C tokens through a layer at once (the attention in slabs of
// A queries, the indexer in slabs of AI), its GEMMs through FP16 reconstructions of the weights and cuBLAS
// DS4_PRED_DUMP: a fixed +-1 random projection of the router input (D -> 256), one block a token
__global__ void pred_proj_k(const float* x, int D, float* out) {
    const int t = blockIdx.x, j = threadIdx.x;   // 256 threads
    const float* xr = x + (size_t) t * D;
    float a = 0.0f;
    for (int d = 0; d < D; ++d) {
        unsigned h = (unsigned) d * 2654435761u ^ ((unsigned) j + 1u) * 40503u;
        h ^= h >> 15; h *= 2246822519u; h ^= h >> 13; h *= 3266489917u; h ^= h >> 16;
        a += (h & 1u) ? xr[d] : -xr[d];
    }
    out[(size_t) t * 256 + j] = a * rsqrtf((float) D);
}

struct Chunk {
    int C = 0, A = 0, AI = 0;
    float *h = nullptr, *x = nullptr, *acc = nullptr, *qr = nullptr, *kvr = nullptr, *ckr = nullptr, *cgr = nullptr,
          *latent = nullptr, *ikr = nullptr, *q = nullptr, *o = nullptr, *oa = nullptr, *iq = nullptr, *iw = nullptr,
          *scores = nullptr, *bm = nullptr, *mix = nullptr, *a_pre = nullptr, *a_post = nullptr, *a_comb = nullptr,
          *f_pre = nullptr, *f_post = nullptr, *f_comb = nullptr, *pre = nullptr, *glog = nullptr, *rw = nullptr,
          *sg = nullptr, *su = nullptr, *y = nullptr, *eg_x = nullptr, *eg_kv = nullptr;
    uint16_t *x16 = nullptr, *qr16 = nullptr, *o16 = nullptr, *oa16 = nullptr, *lat16 = nullptr, *sh16 = nullptr,
             *h16 = nullptr, *eg_x16 = nullptr, *ext = nullptr, *w16 = nullptr, *emb = nullptr;
    size_t w16_elems = 0;
    int *ridx = nullptr, *topk = nullptr, *cand = nullptr, *bounds = nullptr, *row_tok = nullptr, *pos = nullptr;
    uint8_t* eg_rows = nullptr;
    int* bounds_pin = nullptr;   // pinned: the sort's bounds, read back
    // the CPU lane's experts streamed in: ring_n VRAM slots of ring_stride bytes in kParts parts, a batch a part,
    // kParts batches in flight on the copy stream (filled / freed: each part's last copy, its last use)
    static constexpr int kParts = 4;
    uint8_t* ring = nullptr;
    size_t ring_stride = 0;
    int ring_n = 0;
    cudaStream_t cs = nullptr;
    cudaEvent_t filled[kParts] = {}, freed[kParts] = {};
    // in place (file_experts): each streamed expert's file region read into pinned staging (ring_n slots of
    // stage_stride bytes, a part's slots free again once its `filled` copies are done) by the readers, in parallel,
    // and DMA'd from there - a copy from the files' pages goes through the driver's staging, one thread at ~1.3 GB/s
    uint8_t* stage = nullptr;
    size_t stage_stride = 0;
    std::unique_ptr<Pool> readers;
    cublasHandle_t blas = nullptr;
    // host-mapped: a chunk's hand-off to the next group (h | pre | topk | cand), two in flight (slot = chunk % 2), each
    // with its flag, and the next group's members' acknowledgements [slot][member] (32 apart)
    uint8_t* hand[2] = {nullptr, nullptr};
    unsigned* hand_flag[2] = {nullptr, nullptr};
    unsigned* hand_ack = nullptr;
    unsigned arb_seq = 0;        // the group's chunk all-reduces
    // pinned, two chunks in flight: the embedding rows (the first layer's device), the Engram rows (an Engram layer's)
    uint16_t* emb_host[2] = {nullptr, nullptr};
    uint8_t* eg_host[2] = {nullptr, nullptr};
    cudaEvent_t emb_ev[2] = {nullptr, nullptr}, eg_ev[2] = {nullptr, nullptr};
    double stream_bytes = 0;     // the experts streamed in, in all
    // the flow (a GGUF's in-place experts, every layer of the device on it alone; DS4_FLOW=0: the batches above): a
    // (chunk, layer)'s streamed experts are those it routes to - its likely ones (the profile's chance of a pick by the
    // chunk's tokens) queued once the layer before it routed, read while that one computes, the rest of its picks once
    // it routed itself; never an expert no token of the chunk picked unless it was a likely one.  Each item read by io
    // (unbuffered: the disk straight into its staging slot, every part of every item in flight at once - none waits
    // for a batch) or taken from its RAM-tier slot as it lies, then DMA'd into the ring in order, item i into slot
    // i % ring_n; the compute takes the items as they land, in runs of what has.
    struct Item {
        int il = 0, k = 0, e = 0, v = 0, stage = -1;   // layer, chunk, expert, virtual slot, staging slot (-1: RAM)
        int mi = 0;                                    // the device's member index in the layer's group
        bool direct = false;                           // (Metal) read straight into its ring slot: no staging, no DMA
        const uint8_t* src[3] = {nullptr, nullptr, nullptr};   // where its gate / up / down (its parts) lie once read
        const uint8_t* ram = nullptr;                  // its RAM-tier blob, copied into staging (not pinned there)
        uint8_t* keep = nullptr;                       // (layer-major) its layer-cache slot: what is read kept there
        int64_t after = -1;                            // (layer-major) the items up to this one read first
        std::atomic<int> left{0};                      // parts still being read
        std::atomic<bool> bad{false};
    };
    bool flow = false;
    bool direct = false;                     // (Metal, unified memory) the flow reads the files straight into the ring
    int dev = -1;                            // the device (index into devs) this chunk state belongs to
    std::unique_ptr<IoQueue> io;
    std::deque<Item> items;                  // items[0] is item `base`; the indices below are absolute
    size_t base = 0, n_read = 0, n_dma = 0, n_comp = 0;
    uint64_t n_file = 0;                     // file items so far (staging slot = ordinal % S)
    int S = 0;                               // staging slots, stage_stride apart
    std::vector<int64_t> stage_item;         // staging slot -> the item last read into it (-1: none)
    std::vector<cudaEvent_t> stage_ev, ring_fill, ring_free;   // a staging slot's DMA out; a ring slot's DMA in, its use
    int spec_k = -1, spec_il = -1, n_spec = 0;   // the likely items queued last: (chunk, layer), how many, from where
    size_t spec_begin = 0;
    std::vector<int> fl_layers, fl_T;        // the device's trunk layers in order; the run's chunk sizes
    int fl_yoco = -1, fl_cut_k = 0, fl_cut_r = 0;   // Run::yoco / cut_k / cut_r: what a layer's chunk streams for
    int bc_n = 0, bc_w = 0;                  // a batch's compacted bounds: bc_n regions of bc_w, by batch count
    int *bc_pin = nullptr, *bc_dev = nullptr;
    uint64_t n_batch = 0;
    double wait_ms = 0;                      // the compute waiting for a read
    // (DS4_PROF: where copy_ahead's time goes - the host staging copy, the DMA issues, the waits for a slot)
    double dbg_stage_ms = 0, dbg_dma_ms = 0, dbg_evt_ms = 0;
    uint64_t it_file = 0, it_ram = 0, it_spec = 0, it_spec_unused = 0;
    uint64_t io_d0 = 0, io_b0 = 0;           // io's unbuffered / buffered bytes when the run started
    double io_busy0 = 0;                     // io's busy time when the run started (DS4_PROF)
    // layer-major (a run of several chunks, every layer on this device): the layers one after another, each through
    // all the chunks; a chunk's state between its layers (h | pre | topk | cand, chunk k at k chunk_hand_bytes()) in
    // host memory, and the layer cache - RAM slots where the experts a layer's chunk reads from the files are kept for
    // its later chunks, so each is read once a run
    bool lm = false, lm_pinned = false;
    uint8_t* lm_state = nullptr;
    size_t lm_state_bytes = 0;
    uint8_t* lc = nullptr;                   // lc_bytes of slots, a layer's experts' blobs side by side
    size_t lc_bytes = 0;
    int lc_il = -1, lc_used = 0, lc_n = 0;   // the layer the cache holds, its slots taken, its slots in all
    size_t lc_first = 0, lc_chk = 0;         // the layer's first item; the items before lc_chk all read
    std::vector<int> lc_of;                  // expert -> its slot (-1: none)
    std::vector<int64_t> lc_writer;          // slot -> the item reading its expert into it
    uint64_t it_lc = 0;                      // items taken from the layer cache
};

struct Layer {
    int il = 0, dev = 0, ratio = 0;
    // its group (tensor parallel: nm members, each a copy of the device state in mates, member mi's share of the
    // heads, of wo_a's groups, of wo_b's rows and of the FFNs: gate / up columns, down rows; its part of an expert
    // laid out as hlay, hblob bytes - the host state, the CPU lane and the full blob layout stay with member 0)
    int grp = 0, nm = 1, mi = 0;
    std::vector<Layer> mates;
    x3::ExpertLayout hlay;
    size_t hblob = 0;
    int ff0 = 0, ffn = 0;     // this member's FFN columns [ff0, ff0 + ffn) (split128 of n_ff; the whole one alone)
    // this member's heads [ah0, ah0 + ahn) and wo_a groups [og0, og0 + ogn) - all of them alone; in a group of more
    // members than the heads split among evenly (head_members: 9, 7 or 6 over 64 heads), the first ones none: their
    // attention adds nothing to the sum
    int ah0 = 0, ahn = 0, og0 = 0, ogn = 0;
    // the chunked prompt path: each expert's virtual slot (its VRAM slot, or n_slots + its place among the CPU lane's
    // experts, which a chunk streams in that order) - pinned on member 0, a device copy on each member
    int* vs_pin = nullptr;
    int* vs_dev = nullptr;
    std::vector<int> host_list;
    std::string name;         // "layers.N." or, for the DSpark drafter's blocks, "mtp.N."
    int n_exp = 0, k_exp = 0; // routed experts, and how many a token takes (the drafter's: 128, 3)
    bool mtp = false;         // a DSpark block (index stage = il - n_layers)
    bool kv_src = false, ix_src = false, owns_k = false, cand_src = false, uses_cand = false;
    int src = -1;      // the kv source whose compressed KV this layer reads (index into Impl::srcs)
    int ik_src = -1;   // the kv source whose index keys its indexer reads
    int eg = -1;       // engram layer index, or -1
    x3::Mat wq_a, wq_b, wkv, wo_a[16], wo_b, s1, s2, s3, c_wkv, c_wgate, i_wq_b, i_wk, eg_wkv;
    float *q_norm = nullptr, *kv_norm = nullptr, *attn_norm = nullptr, *ffn_norm = nullptr, *c_norm = nullptr,
          *ik_norm = nullptr, *sink = nullptr, *hca_fn = nullptr, *hca_scale = nullptr, *hca_base = nullptr,
          *hcf_fn = nullptr, *hcf_scale = nullptr, *hcf_base = nullptr, *gate_bias = nullptr, *eg_w = nullptr,
          *gate_bias_vl = nullptr;   // (the image tokens' routing bias, with the vision tower)
    uint16_t* i_wproj = nullptr;
    float* gate_w = nullptr;   // the router's weights, F32 (DeepSeek's inference computes the gate in F32)
    uint8_t* win = nullptr;                     // [win] rows of kKvFp8 (kv_row_bytes)
    float *c_kv = nullptr, *c_score = nullptr;  // the compressor's partial group (ratio > 1)
    // a run of chunks' mid-run checkpoint (feed_mark): the ring and the partial group as they were before a row
    uint8_t* snap_win = nullptr;
    float *snap_kv = nullptr, *snap_sc = nullptr;
    // routed experts
    x3::ExpertLayout lay;
    size_t blob = 0;                            // bytes of one expert's blob
    int n_vram = 0;
    bool cpu_only = false;   // a role's type has no device kernel: every expert of this layer is the CPU lane's
    uint8_t* vram_base = nullptr;
    std::vector<int> slot;                      // expert -> VRAM slot or -1
    std::vector<int> ram;                       // expert -> RAM-tier slot or -1 (a GGUF's in-place experts; empty: none)
    std::vector<uint8_t*> host;                 // expert -> host (non-null: on the CPU lane; its halves in hh)
    // the CPU lane keeps an expert as NH column parts, part X on NUMA node X: gate / up columns [X n_ff / NH, ..),
    // down columns [X dim / NH, ..), each a standalone EXL3 matrix (its own trellis, the full suh, its part of svh)
    struct Half {
        size_t trellis[3], suh[3], svh[3], bytes;
        int k[3], n[3];
    } hl;
    std::vector<std::array<uint8_t*, 4>> hh;     // expert -> its parts on the nodes
    // the expert cache: one VRAM slot and one set of host parts kept free, so an expert can move in while the one it
    // replaces moves out; heat is how much each expert was used lately (the profile's share to start with)
    int n_slots = 0, spare_vram = -1;
    // DS4_CROSS_SWAP (S6): slots that live in ANOTHER layer's arena.  A slot index s >= n_slots names xptr[s - n_slots], a device address
    // inside some layer's vram_base arena (nullptr: that entry is free).  Sized once, never resized (empty: the feature is off).
    std::vector<uint8_t*> xptr;
    std::array<uint8_t*, 4> spare_host = {nullptr, nullptr, nullptr, nullptr};
    std::vector<float> heat;
    std::vector<int> cpu_hits;                  // CPU-lane experts used since the cache last looked
    // DS4_SWAP_SECOND_PASS (S9): per expert, the replaced picks the stand-ins hid from the heat (decayed with it); empty when the switch is off
    std::vector<float> rep2;
    bool swap_pending = false;
    unsigned long long* tab_pin = nullptr;      // pinned: the table entries a swap writes
    // a speculative window's backups (trunk layers): the ring rows it replaced, and a compressor's state before it and
    // the window's raw rows (kv, then score) to replay the accepted ones
    uint8_t* ring_bak = nullptr;
    float *c_snap = nullptr, *c_rows = nullptr;
    unsigned long long* vram_tab = nullptr;     // device [n_exp]
    unsigned char* route_mask = nullptr;        // DS4_MASK: device [n_exp], 1 = masked (trunk layers, when on; else null)
    std::vector<uint8_t> zc;                    // (the RAM store) expert -> 1: its store slot is GPU-visible, the device computes it over PCIe
    unsigned long long* zc_tab = nullptr;       // device [n_exp]: those slots' device addresses (0: none) - the decode token's zc_stage reads it
    std::vector<std::array<x3::Mat, 3>> vm;     // expert -> its gate, up, down as EXL3 views of its VRAM blob
    std::vector<uint64_t> region_off;           // expert -> file region (offset, bytes, file)
    std::vector<uint64_t> region_bytes;
    std::vector<int> region_file;
    size_t piece_src[3][3];                     // part (gate, up, down) x (trellis, suh, svh): offset in the region
    size_t piece_bytes[3][3];
    size_t dense_bytes = 0;
    // a GGUF's MXFP4 experts (lay.fmt == gg::kFmtMXFP4): matrix r (gate, up, down) of expert e lies at mx_off[r] +
    // e mx_stride[r] in file mx_file[r] - loaded from there, and read in place (the file's mapping) by the CPU lane
    int mx_file[3] = {-1, -1, -1};
    uint64_t mx_off[3] = {0, 0, 0}, mx_stride[3] = {0, 0, 0};
};

struct Src {
    int layer = 0, ratio = 1;
    int64_t cap = 0;
    // per device (nullptr where no layer reads it): rows of kKvFp4 (the compressed KV), kKvFp4p (the index keys)
    std::vector<uint8_t*> ckv, ik;
    uint8_t *h_ckv = nullptr, *h_ik = nullptr;   // pinned: a window's new rows, on their way to the other devices
    cudaEvent_t ev_ckv = nullptr, ev_ik = nullptr;
    // threads: whether devices outside the source's group read it, and the host-mapped hand-off of a window's new rows
    // (ckv rows, then ik rows at kWin * hd) and its flag
    bool remote = false;
    uint8_t* x_stage = nullptr;
    unsigned* x_flag = nullptr;
    // pipelined chunks: a second staging slot (slot 1; slot 0 is x_stage), its flag, and the readers' acknowledgements
    // [slot][device] (32 apart); readers: the devices outside the source's group that read it
    uint8_t* x_stage1 = nullptr;
    unsigned* x_flag1 = nullptr;
    unsigned* x_ack = nullptr;
    std::vector<int> readers;
    uint8_t* stage(int slot) const { return slot ? x_stage1 : x_stage; }
    unsigned* flag(int slot) const { return slot ? x_flag1 : x_flag; }
};

// a host thread that enqueues one device's work (threads mode)
struct Worker {
    std::thread th;
    std::mutex mu;
    std::condition_variable cv;
    std::function<void()> job;
    bool busy = false, quit = false;
    void start() {
        th = std::thread([this] {
            for (;;) {
                std::function<void()> j;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&] { return quit || job != nullptr; });
                    if (quit) return;
                    j = std::move(job);
                    job = nullptr;
                }
                j();
                {
                    std::lock_guard<std::mutex> lk(mu);
                    busy = false;
                }
                cv.notify_all();
            }
        });
    }
    void submit(std::function<void()> f) {
        {
            std::lock_guard<std::mutex> lk(mu);
            job = std::move(f);
            busy = true;
        }
        cv.notify_all();
    }
    void wait() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return !busy; });
    }
    bool idle() {
        std::lock_guard<std::mutex> lk(mu);
        return !busy;
    }
    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
        }
        cv.notify_all();
        if (th.joinable()) th.join();
    }
};

struct Group {
    std::vector<int> mem;   // device indices, member order (member 0 the lead)
    ArGroup ar, arb;        // a window's all-reduces, a chunk's
    // the head group: the members' logits shares on their way to the lead, two slots (by seq), their flags and the
    // lead's acknowledgements (host-mapped)
    float* lg_stage = nullptr;
    unsigned *lg_flag = nullptr, *lg_ack = nullptr;
};

constexpr int kMaxL = 64;   // layers (the trunk's and the drafter's) a window plan covers

// DS4_PLACE_BY_MISS (opt-in, default off): the VRAM split and the RAM tier's order by the layers' measured misses (docs/S7-placement-by-miss-ds.md)
constexpr uint64_t kPlaceMinPicks = 4096;      // a trunk layer's picks in a run before the run's counts are saved (fewer: the file stays as it was)
constexpr double kPlaceBandLo = 0.5;           // a layer's VRAM count stays within kPlaceBandLo .. kPlaceBandHi of its uniform count (frac x n_exp)
constexpr double kPlaceBandHi = 2.0;
constexpr double kPlaceWeightLo = 0.25;        // the stored per-layer weights (mean 1 within a group) stay in this range
constexpr double kPlaceWeightHi = 4.0;
constexpr uint64_t kPlaceLogEvery = 1024;      // decode passes between two counter lines
constexpr double kPlaceDead = 0.08;            // a layer whose miss rate is within this of the group's mean is left alone (the noise between runs)
constexpr double kPlaceWake = 0.15;            // a settled layout wakes when a layer's miss rate, under it, is further than this from the mean
constexpr double kPlaceAlpha = 0.5;            // the step: w x r^alpha (damped; its fixed point is r = 1, equal miss rates)
constexpr uint32_t kPlaceMagic2 = 0x32534d44u; // "DMS2": as "DMS1" with a settled flag after the layer count
constexpr uint32_t kPlaceMagic = 0x31534d44u;  // the file's first 4 bytes ("DMS1"); then n layers, weights[n] (float), picks[n] (u64), misses[n] (u64)

// what a window's layers need from the host, decided before they run (threads enqueue the layers concurrently): the
// mailbox seq of each layer (async: the device publishes its routing), the indexer's selection sizes and the candidate
// blocks as each layer sees them, the window's hand-off seq
struct WinPlan {
    bool par = false, async = false;
    unsigned win = 0;
    int k = 0;              // (a run of chunks) the chunk's index: its hand-off slot k % 2
    int snap_t = -1;        // (a run of chunks) the chunk's row whose state before it the layers keep (-1: none)
    int eg_slot = -1;       // (a run of chunks, layer-major) the Engram rows' slot (-1: k % 2)
    unsigned vl = 0;        // (a window) bit t: token t is inside a picture's span (routed with the image bias)
    unsigned seq[kMaxL] = {};
    int topk[kMaxL][kWin] = {}, cand[kMaxL][kWin] = {};
};

}  // namespace

// ------------------------------------------------------------------ the model
struct Model::Impl {
    Options o;
    Pack pk;
    Geo g;
    std::vector<Dev> devs;
    std::vector<Layer> L;
    std::vector<Src> srcs;
    std::vector<Group> groups;
    std::vector<std::unique_ptr<Worker>> workers;   // threads mode: one per device
    bool par = false;                 // threads mode (the windows: decode)
    mutable int all_gfx12 = -1;       // rdna4(): -1 not asked yet
    // Every GPU the engine uses is a gfx1200 / gfx1201 (RDNA4: R9700, RX 9000) in a HIP build.  The DeepSeek engine's share-based defaults (the small
    // chunk for multi-card tp runs, the whole-chunk slab, the small staging ring, the pinned copy at share >= 0.5) and the drafter's cumulative cut are
    // the 4 x R9700 measurements, so only RDNA4 takes them until another AMD part is tested (Strix Halo next).
    bool rdna4() const {
        if (all_gfx12 < 0) {
            bool yes = false;
#if defined(STRATA_USE_HIP)
            yes = !devs.empty();
            for (const auto& d : devs) {
                cudaDeviceProp prop{};
                yes = yes && cudaGetDeviceProperties(&prop, d.id) == cudaSuccess &&
                      (std::strncmp(prop.gcnArchName, "gfx1200", 7) == 0 || std::strncmp(prop.gcnArchName, "gfx1201", 7) == 0);
            }
#endif
            all_gfx12 = yes ? 1 : 0;
        }
        return all_gfx12 == 1;
    }
    bool prompt_par = false;          // the prompt path's chunks (a thread a GPU), as --tp / --threads asked
    unsigned win_seq = 0;             // the windows the threads ran (the hand-offs' seq)
    // the chunked prompt path (threads mode): chunk tokens a pass, runs shorter than chunk_min in windows
    int chunk = 0, chunk_min = 512;
    static constexpr bool kChunkedPromptDefault = true;   // the layer-major prompt is the default (gate: KL 0.1685 vs 0.1686, 8K prompt 6x, decode within 2% - ds4 notes-dsv41-r97)
    static constexpr int kFlowChunkMin = 2;   // chunk_min with every device's layers on the flow (see load)
    // --prefill-chunk at most (route() runs in kVlRows-row slabs).  The default stays kVlRows: a 16384-token chunk
    // reads a 16K prompt's experts once instead of twice (V100: 461.8 -> 321.3 s, 736 -> 506 GB read) but its buffers
    // take ~1.9 GB of VRAM experts (745 -> 644 on a 32 GB V100) from every decoded token
    static constexpr int kMaxChunk = 4 * kVlRows;
    std::vector<std::unique_ptr<Chunk>> chunks;   // per device
    size_t eg_cap = kWin;             // tokens h_eg holds
    int tap_cap = kWin;               // rows h_taps holds (a chunk seeds the drafter with its last 128)
    static constexpr int kYocoMin = 1024;   // a long prompt's skip (forward_chunks): the fewest rows worth skipping
    bool logits_all = false;          // the last feed was a chunk with logits for every row (chunk_logits)
    std::vector<float> chunk_logits;
    std::function<void(int64_t)> progress;   // a run of chunks: the tokens done so far (the main thread, while it waits)
    // a Stop while a run of chunks goes through the layers (Model::set_cancel, asked while forward_chunks waits): one
    // GPU stops after the layer (or the layer's chunk) it is on (halt); several stop at a chunk every one of them
    // reaches - none starts chunk halt_k or later, halt_k one past the latest any started - so no device waits on a
    // hand-off that never comes (Project Maya v1.1.20)
    std::function<bool()> cancel;
    std::atomic<bool> halt{false};
    std::mutex halt_mu;
    int halt_k = INT_MAX, halt_seen = -1;
    bool halted = false;                      // the last run ended early on a Stop
    static constexpr const char* kHalted = "stopped";
    bool chunk_go(int k) {   // chunk k may start on this device (several GPUs)
        std::lock_guard<std::mutex> lk(halt_mu);
        if (k >= halt_k) return false;
        halt_seen = std::max(halt_seen, k);
        return true;
    }
    bool halt_now() const { return devs.size() == 1 && halt.load(std::memory_order_acquire); }
    // a run's early end on device di: the expert reads still in flight land first (they count down items the next run
    // clears), then its streams are idle
    bool halt_end(int di, std::string& err) {
        Chunk& c = *chunks[(size_t) di];
        cudaSetDevice(devs[(size_t) di].id);
        if (c.flow)
            for (size_t i = c.base; i < c.n_read; ++i)
                while (fit(c, i).left.load(std::memory_order_acquire) != 0) c.io->wait_any(500);
        if (c.cs != nullptr) cudaStreamSynchronize(c.cs);
        cudaStreamSynchronize(devs[(size_t) di].st);
        err = kHalted;
        return false;
    }
    // a prompt the flow could take: the flow or windows of 16, whichever this PC runs it faster (pick_path) - this
    // PC's speeds measured at load (calibrate_paths), each path's predictions scaled by how long it really took
    struct PathModel {
        bool on = false;
        double dma = 0, copy = 0, disk = 0, cpu = 0, cpu_cold = 0;   // bytes/s (disk, cpu_cold 0: not measured)
        // the flow's taken / predicted so far [0] by the prompt's size class (2-31, 32-127, 128-511, 512 tokens and
        // more: a short one's fixed costs weigh more), and how many prompts set it ([1] unused)
        double k[2][4] = {{1, 1, 1, 1}, {1, 1, 1, 1}};
        int64_t kn[2][4] = {};
        double win_s = 0;                                              // windows: seconds a window took, so far
        int64_t win_n = 0;
        int last_cls = 0, last_nw = 0;                                 // the last pick's size class, its windows
        double m = 1;                                                  // the picks' spread, against the profile's
        int64_t n_m = 0;
        int last = -1;                                                 // the last pick: 1 the flow, 0 windows
        double last_pred = 0;                                          // its prediction (s, before its k)
    } pm;
    static constexpr int kPickMax = 2048;   // (from here on the flow: windows' work grows with every 16 tokens)
    static constexpr double kPickRes = 0.9;  // (this share of the CPU-lane experts in RAM: windows if predicted faster)
    std::atomic<int64_t> prog_rows{0};       // the running pass's prompt progress: rows x layers issued (every chunk's every layer)
    WinPlan wplan;
    int head_dev = 0;
    x3::Mat head;
    float* norm_w = nullptr;          // on the head device
    // the drafter: main_proj / main_norm (on its first block's device), its final norm, the markov head and the
    // confidence head (on the head device: the drafts' logits come from the trunk's head)
    x3::Mat d_main_proj;
    float *d_main_norm = nullptr, *d_norm = nullptr, *d_conf = nullptr;
    uint16_t *d_mk_embed = nullptr, *d_mk_head = nullptr;   // BF16 [vocab][rank], F16 [vocab][rank]
    uint8_t* d_mk_head_q8 = nullptr;   // the markov head as Q8_0 blocks (the same bias, half the bytes a step)
    // a head group of two or more: the markov steps over its members (each its rows of the bias and an argmax of its
    // share, the global one through host-mapped slots [step][member] {value, index, seq}) in place of the lead's whole
    // rows - E host-mapped (each member reads the picked token's row), a draft's seq in mk_seq
    bool mk_split = false;
    uint16_t* h_mk_embed = nullptr;
    unsigned* mk_slots = nullptr;
    unsigned mk_seq = 0;
    int d_dev = 0;                    // the drafter's first block's device
    bool spec_win = false;            // the window being run is a draft's verification (layer() keeps backups)
    float* h_taps = nullptr;          // pinned [kWin][targets][dim]: the last window's taps
    cudaEvent_t ev_seed = nullptr;    // the drafter's seeding read h_taps: the next window's taps wait for it
    float* d_confv = nullptr;         // on the head device
    int* d_ints = nullptr;            // on the head device: drafts in, picks out
    float conf_threshold = std::getenv("DS4_DSPARK_CONF") ? (float) std::atof(std::getenv("DS4_DSPARK_CONF")) : 0.5f;
    // a sampled round's drafts: the distribution q each one was drawn from (its kept list, on the head device) for
    // verify()'s rule - a point at the draft for the drafter's argmax; and the chain they were drawn with (verify()
    // checks it is its own)
    strata::dsv41k::SpecList* d_specq = nullptr;
    std::vector<strata::dsv41k::SpecList> h_specq = std::vector<strata::dsv41k::SpecList>(kWin);
    bool drafts_q = false;
    float dq_temp = 0.0f, dq_top_p = 1.0f, dq_min_p = 0.0f;
    int dq_top_k = 0;
    uint64_t dq_seed = 0, dq_counter = 0;
    // (tests) DS4_DSPARK_SAMPLE=1: a sampled request's drafts drawn from the drafter's distribution through the
    // request's chain, as DeepSeek's reference does (else its argmax: the same acceptance on Uranus, 31-32% of 5
    // drafts a round either way); DS4_DSPARK_QTEMP=f: those draws at f x the request's temperature (any q keeps the
    // rule exact); DS4_DSPARK_MAX=n: at most n drafts a round; DS4_DSPARK_DUMP=file: the drafter's inputs and outputs
    // (tools/ds4/dspark_ref.py checks them against DeepSeek's checkpoint)
    bool sample_drafts = std::getenv("DS4_DSPARK_SAMPLE") != nullptr && std::atoi(std::getenv("DS4_DSPARK_SAMPLE")) != 0;
    float q_temp_scale = std::getenv("DS4_DSPARK_QTEMP") ? (float) std::atof(std::getenv("DS4_DSPARK_QTEMP")) : 1.0f;
    int max_drafts = std::getenv("DS4_DSPARK_MAX") ? std::atoi(std::getenv("DS4_DSPARK_MAX")) : 0;
    std::FILE* dump_d = std::getenv("DS4_DSPARK_DUMP") ? std::fopen(std::getenv("DS4_DSPARK_DUMP"), "wb") : nullptr;
    float* h_dump = nullptr;          // (the dump's pinned copies: each block's stream, each block's ring)
    uint16_t* h_dump_ring = nullptr;

    uint16_t* embed_pinned = nullptr;
    std::vector<float> freqs_win, freqs_comp;
    std::vector<std::unique_ptr<Pool>> pools;   // one per NUMA node, its workers on that node's cores
    std::vector<std::vector<int>> cores;        // each node's physical cores
    int NH = 1;                                 // the CPU lane's parts of an expert (the NUMA nodes)
    // the CPU lane's experts read in place from the model's files (one part, the files' layout; the page cache keeps
    // what fits) instead of copied into RAM, and how much of them the load reads ahead (the most-routed first)
    bool file_experts = false;
    uint64_t warm_bytes = 0;
    static constexpr uint64_t kRamMargin = 8ull << 30;   // RAM left to the rest (the system, the page cache's churn)
    uint8_t* file_part(const Layer& l, int e) const {
        return pk.maps[(size_t) l.region_file[(size_t) e]].first + l.region_off[(size_t) e];
    }
    // host side of the CPU lane, a window's rows
    float *h_x = nullptr, *h_w = nullptr, *h_part = nullptr;
    int* h_idx = nullptr;
    int* h_idx_a = nullptr;   // (Metal) the lookahead's guessed picks, 2 x kPicks
    uint8_t* h_eg = nullptr;          // the window's Engram rows: [engram layer][token] of [cols][hd] then the scales
    // the Engram rows' reader (its own threads and file handles), the rows already fetched, the window's batches (one
    // an Engram layer: asked for when the window's tokens are known, collected right before that layer)
    EgReader eg_io;
    EgRowCache eg_cache;
    std::mutex eg_cache_mu;
    std::vector<std::unique_ptr<EgBatch>> eg_win;
    // Engram layer li's embed rows, as the pack stores them: 0 MXFP8 ([scale, 32 codes] blocks, 33 bytes a 32), 1
    // ggml Q6_K (210 bytes a 256), 2 ggml IQ4_NL (18 bytes a 32: an fp16 d and 16 nibble bytes), 3 an old pack's FP8
    // codes with their E8M0 scales in a tensor of their own (see eg_issue)
    std::vector<uint8_t> eg_fmt;
    std::atomic<int64_t> eg_rows_n{0}, eg_hits_n{0}, eg_reads_n{0}, eg_wait_ns{0}, eg_io_ns{0};
    uint16_t* h_emb = nullptr;        // the window's embedding rows
    std::vector<float> c_xh, c_xsb, c_acc, c_xhd, c_xsd, c_accd, c_yd;
    // the state
    int64_t pos = 0;
    std::vector<int32_t> toks, ctoks;
    struct Check {                    // the state at a position: every window ring, the compressors' partial groups
        int64_t pos = -1;
        std::vector<std::vector<uint8_t>> win;
        std::vector<std::vector<float>> comp;
    };
    static constexpr int kChecks = 4;
    Check ck[kChecks];                // the end of the last prompt, the position before it, the anchor (the position
                                      // before the end of the first prompt of the run of prompts that each continued
                                      // the last in place: a chat template that drops earlier turns' reasoning at a new
                                      // user message re-renders the history from about there) and the prefix (where the
                                      // server said the prompt's shared start - system prompt and tools - ends: another
                                      // agent behind the same start goes back to it)
    bool slot_held = false;           // slot_save took this state and nothing has changed it since
    std::vector<uint32_t> prof;       // [nl][n_exp] routed-expert hits
    // DS4_PLACE_BY_MISS: per trunk layer, this run's routed picks and non-skippable misses (the picks the CPU lane computes:
    // not in VRAM, not skipped), relaxed atomics, counted only when pl_on.  pl_w: the weights this run places by (the
    // file's weights, moved by its misses; mean 1 over the trunk), saved with the counts beside the profile (pl_path)
    bool pl_settled = false, pl_on = false, pl_loaded = false;
    std::vector<std::atomic<uint64_t>> pl_pick, pl_miss;   // [nl]
    std::atomic<uint64_t> pl_win{0};                       // decode passes (layer 0's calls on the serve lane)
    std::vector<float> pl_w;                               // [nl]
    std::string pl_path;
    Stats st;
    int cur_topk_n[kWin] = {}, cur_cand_n[kWin] = {};   // what the latest indexer / candidate source left, per query
                                                        // (plan_window's: the windows' plans are made in order)
    int n_logits = 0;                 // the last forward's logit rows
    // the decode path (windows of one): the device publishes each layer's routing into reqs, the service thread
    // answers in resps with the CPU lane's part, and the device waits for the answer only before the expert sum
    Req* reqs = nullptr;
    Resp* resps = nullptr;
    unsigned seq_issued = 0;
    std::atomic<int> layer_of[kRing];
    std::thread service;
    std::atomic<bool> quit{false};
    std::thread store_bg;   // the RAM store's fill beyond the first 48 GB, read after the model is ready (preload_store)
#if defined(STRATA_METAL)
    // (the async decode has the GPU wait on flags the CPU lane sets while it runs: the Metal queue cannot be waited on in the
    // middle of a command buffer, so a decode step takes the host-routed path, as the prompt windows do)
    bool sync_decode = std::getenv("DS4_ASYNC") == nullptr;
#else
    bool sync_decode = std::getenv("DS4_SYNC") != nullptr;
#endif
    // a window of one through moe_gate_up / moe_down (DS4_MOE_TOKEN=0: win_experts, whose down rows run
    // before the wait for the CPU lane - the same bits, no faster)
    bool moe_token_path = std::getenv("DS4_MOE_TOKEN") == nullptr || std::atoi(std::getenv("DS4_MOE_TOKEN")) != 0;
    int async_max_t = std::getenv("DS4_ASYNC_T") ? std::atoi(std::getenv("DS4_ASYNC_T")) : 8;   // windows up to this
    // lookahead: while layer L runs, the device guesses the next layer's picks (its gate on L's FFN input, the same
    // choice) and publishes them with L's routing; the CPU lane asks for the guessed experts it will read from the files
    // at once (a thread of its own, os::prefetch), so the SSD reads them while L computes instead of on the next
    // layer's critical path.  Only the page cache sees it - the outputs are the same.  DS4_AHEAD=0: off, 2: also the
    // layer after (from L's input too); DS4_AHEAD_EXTRA: guesses past the next layer's top k (< 0: fewer - the guess's
    // picks by rank on Sun: 97 91 81 70 57 41 %, past the top 6 29 20 %: reads wasted on an SSD-bound PC).
    int ahead_mode = std::getenv("DS4_AHEAD") ? std::atoi(std::getenv("DS4_AHEAD")) : 1;
    int ahead_extra = std::getenv("DS4_AHEAD_EXTRA") ? std::atoi(std::getenv("DS4_AHEAD_EXTRA")) : 0;
    // DS4_LA_AHEAD2=1 (opt-in): with the learner's stage on a layer, the guesses 2 layers ahead are published too (la_stage already computes
    // that row of glog_a for every layer; only the top-k pass over it is added) - for the ring's pass 1 and the store's read-ahead
    bool la_ahead2 = std::getenv("DS4_LA_AHEAD2") != nullptr && std::atoi(std::getenv("DS4_LA_AHEAD2")) != 0;
    // STRATA_LA_LEARN (ds4_lalearn.cuh): the learned look-ahead.  la_on: the learner is up; la_win: this window is a decode token that
    // runs the learner's stages (set in forward); la_toks: the decode tokens counted for the periodic save
    bool la_on = false, la_win = false;
    // STRATA_STANDIN=1 (Strata-HotRod's rank rule, ds4_kernels.cuh Standin): on a decode token a pick that is off the card may take the
    // best card-resident expert instead.  STRATA_ROUTE_RESIDENT_RANKS (the floor, 3): ranks below floor - 1 exact; rank floor - 1 within
    // STRATA_ROUTE_RESIDENT_EDGE logits (1; 0: exact too); ranks from the floor on when weight x logit gap <= STRATA_ROUTE_BUDGET (0.1).
    // Its block is device memory on the trunk's GPU (null: off, the router as it was); a single-GPU trunk only (the members of a
    // tensor-parallel layer must make the same plan).
    Standin* d_standin = nullptr;
    // STRATA_PREFILL_STANDIN=1 (opt-in; unset or 0: nothing of it runs), with the decode stand-ins on (Strata-HotRod's prompt
    // stand-ins and their agree rule): every layer chunk's picks take the stand-in rule with the settings' floor, edge and budget (not
    // the tuner's live budget), then route_standin_agree.  The counts (profile, heat, CPU-lane hits, trace, the path model) keep the
    // router's own picks.  The flow's path only: the batched stream (DS4_FLOW=0) copies every CPU-lane expert, whatever is picked.
    // pf_end: this run's rows from this position on (the ones whose logits are returned) route exactly.  pf_exact
    // (Model::set_prompt_exact): runs that route exactly (DS4_KV_REFRESH).  pf_pre / pf_pre_h: the router's picks of a layer's chunk
    // (device, pinned host); pf_need / pf_need_h: the agree rule's marks (the off-card experts some row still takes after the
    // stand-ins).  An expert flow_spec queued before the layer routed is read whatever is picked, so the agree rule counts it as
    // needed.  pf_chunks .. pf_kept, since the last report (a request's): layer chunks, picks replaced, expert reads saved, and
    // queued experts no row took after the stand-ins, whose picks went back for the queue alone.
    bool pf_on = false, pf_exact = false;
    float standin_edge = 0.0f, standin_budget = 0.0f;   // (the settings' values, as standin_init read them)
    int64_t pf_end = 0;
    int *pf_pre = nullptr, *pf_pre_h = nullptr, *pf_need = nullptr, *pf_need_h = nullptr;
    int64_t pf_chunks = 0, pf_picks = 0, pf_saved = 0, pf_kept = 0;
    // DS4_MASK=<fraction> (opt-in; unset or 0: the router as it was): per trunk layer the least-picked experts of the profile are masked, and the
    // router moves a masked pick by the stand-ins' ranks (STRATA_ROUTE_RESIDENT_RANKS / _EDGE, read as standin_init reads them; see RouteMask).
    // d_mask: one device block [nl][n_exp] on the trunk's GPU (null: off); d_mask_moved: the picks moved so far (device counter).
    unsigned char* d_mask = nullptr;
    unsigned long long* d_mask_moved = nullptr;
    double mask_p = 0.0;
    int mask_floor = 3;
    int mask_gate = 3;   // DS4_MASK_RESIDENT: the stand-ins' floor (STRATA_ROUTE_RESIDENT_RANKS): below it a mask move is gated by mask_edge
    float mask_edge = 1.0f;
    // DS4_MASK=learn (mask_init, the ml_* functions): the buffers and the learned table (see the comment above mask_init)
    bool mask_learn_on = false;
    MaskEvs* d_mev = nullptr;               // device (trunk GPU): the decode token's replaced picks (route_publish writes them)
    // DS4_MASK_RESIDENT (default on, learn only; 0: the old rule): the masked pick moves only to a card expert (a resident swap), and the
    // masked set is the experts whose picks cost the most reads. d_mcost [nl][n_exp] u32 (trunk GPU): each decode pick off the card, counted
    // by route_publish; ml_cost (host, decayed) and ml_cost_last (the counter's value at the last fold) take its deltas in ml_fold_cost.
    bool mask_resident = false;
    // DS4_MASK_FIRST (opt-in; unset: as now): the masked experts are the first to leave the RAM store (mask_low_push). DS4_MASK_POOL (opt-in, with
    // DS4_MASK_RESIDENT; unset: as now): the learner's candidate pool is the first pool_n experts not masked yet by cost (ml_levels).
    bool mask_first = false, mask_pool = false;
    unsigned* d_mcost = nullptr;
    std::vector<double> ml_cost;            // [nl][n_exp]
    std::vector<uint32_t> ml_cost_last;     // [nl][n_exp]
    double ml_fold_all = 0.0, ml_fold_mask = 0.0;   // the cost folded since the request's line: all experts, and those at level >= 1
    long long ml_lv_up = 0, ml_lv_down = 0;         // DS4_MASK_RESIDENT: the entries whose level rose / fell in ml_relevel since the request's line
    int* ml_ctrl_h = nullptr;               // DS4_MASK_RESIDENT: the control flag (host-mapped; ml_ctrl_d goes into RouteMask::ctrl; null: no control tokens)
    const int* ml_ctrl_d = nullptr;
    long long ml_ctrl_n = 0, ml_ctrl_req = 0;   // the learner's decode tokens (kMlControlEvery's phase); the control tokens since the request's line
    float* d_logit0 = nullptr;              // device (head GPU) [vocab]: a re-checked token's first-pass logits
    float* d_kl = nullptr;                  // device (head GPU) [1]: the re-check's KL
    std::vector<double> ml_harm, ml_expo;   // [nl][n_exp]: the harm and the exposure (decayed)
    std::vector<uint8_t> ml_lv;             // [nl][n_exp]: 0 unmasked, 1 masked (the rank rule), 2 masked at every rank
    double ml_g = 0.25;                     // the mask's depth: the fraction of the masked experts allowed at level 2 (a mask test's second number)
    std::vector<uint8_t> ml_dev_lv;         // the levels the device holds (host copy; an upload sends the rows that differ)
    // the running mask test (STRATA_MASK=learn x STRATA_ROUTE_BUDGET_AUTO, mask_test_begin): its candidate (p, g) and direction, its arms' levels
    // (0 base, 1 candidate), the arm on the device (-1: none yet), the direction state (as the budget test's: first direction, stage 0 / 1)
    bool mt_on = false;                     // a mask test runs: the levels are fixed (ml_update does not move p)
    int mt_d = -1, mt_cur = -1, mt_first = -1, mt_stage = 0;
    int mt_win_d = 0;
    double mt_step = 1.0;   // the step's multiple: x2 after a move the same way as the last move (to 8), halved after a loss (Qwen's)
    int mt_last_move = 0;   // the direction of an unconfirmed mask-test win (0: none): a move needs two wins in a row (Qwen's 330a6dc3)
    double mt_cand_p = 0.0, mt_cand_g = 0.0;
    std::vector<uint8_t> mt_lv[2];
    double ml_ag_ok = 0.0, ml_ag_tot = 0.0; // the re-checks: no change of the top token / all (decayed)
    // the re-checks split by whether the mask moved a pick in the token (flips, count; decayed): the share follows the flips the mask ADDS
    // beyond the stand-ins' (6 Nov: re-checks are close calls, ~25% flip whatever the mask does, so raw agreement only ever shrank p)
    double ml_fm = 0.0, ml_nm = 0.0, ml_fs = 0.0, ml_ns = 0.0;
    long long ml_tok = 0, ml_nrc = 0;       // the learning steps; the used tokens not re-checked (every 64th is sampled)
    double ml_dsum = 0.0;                   // this request's re-check D
    long long ml_dn = 0;
    // STRATA_FRAGILE_RECHECK (on with the stand-ins; 0: off): a decode token that took stand-ins is a close call when its top-two logit
    // gap is under fr_k (STRATA_FRAGILE_K0, 4) x its risk (the sum of weight x logit gap its stand-ins carried); a close call is run
    // again exactly at the same position (step(); standin_bypass), and the exact run's logits are the ones sampled.  The ring row,
    // the compressor's slot (position % ratio) and the index keys of a position are written, not added to, so the re-run leaves the
    // state as an exact run would.  fr_used / fr_checks / fr_flips: tokens that took stand-ins, re-checked, whose argmax changed.
    bool fr_on = false, standin_bypass = false;
    // STRATA_LA_TAIL_READ (with the learner and the stand-ins on, and the RAM store up): 2 (default) the guesses are read ahead into the
    // store, only those ranked below the stand-in floor (standin_floor); 1 every guess (upstream's reading); 0 none (upstream's default
    // with the store).  DS4_AHEAD, when set, decides as before.
    int la_tail_read = 2, standin_floor = 0;
    // DS4_STORE_EARLY=N (opt-in; unset or 0: as now): the guesses 2 and 4 layers ahead are read into the RAM store for ranks i < N (ahead_ask),
    // not only below the stand-in floor. rc_early counts the reads started beyond the mode-2 ranks (the request line's ` early <n>`).
    int store_early = 0;
    std::atomic<uint64_t> rc_early{0};
    // DS4_STORE_PROTECT=1 (opt-in; unset: as now): the RAM store keeps the experts the guesses (ahead_ask) want for the positions ahead
    // (store->want; set_pos once per layer request, serve thread). prot_tok: the token counter of the serve thread, bumped at each token's
    // first trunk layer (ring_tok only moves with the ring on, so it is not used).
    bool store_protect = false;
    uint64_t prot_tok = 0;
    // STRATA_LA_TAIL_READ=3 (with the learner, the stand-ins and the store; else mode 2): the ranks below the floor as mode 2; a guess at or
    // above the floor is read ahead when its predicted stand-in failure p (the guessed expert's own rate once it has 8 samples, else the
    // rank's) is above tail_thr, which moves with the store's read queue. Learned live from the picks' stand-in outcomes (Req::sub): tail_sfail
    // [layer][rank] (EMA, alpha 1/64, from 0.5) and tail_efail [layer][2 * expert] (ok, fail counts, halved at 255). Serve thread only, except
    // tail_thr (atomic: set on the host thread at each window, read by ahead_ask).
    bool tail3_on = false;
    std::atomic<float> tail_thr{0.5f};
    // DS4_PCIE_BALANCE=1 (opt-in; with the ring and the RAM store): a decode token's CPU-lane misses that the store holds are split per layer between
    // the CPU lane and a PCIe copy (store blob -> this use's staging, the device computes it after the copy's flag). See pcie_window().
    bool pcie_on = false;
    static constexpr int kPcSlots = 256;   // the uses per parity whose cycles and events are kept
    struct PcFit {                         // Qwen's PcieModel, per layer: the CPU lane's a + c n_c + d n_p, the GPU's g0 + g n_p (lam 0.995)
        double A[9] = {}, B[3] = {}, C[4] = {}, D[2] = {};
        double a = 0, c = 0, d = 0, g0 = 0, g = 0;
        int nc = 0, ng = 0;
        bool cok = false, gok = false;
    };
    std::vector<PcFit> pc_fit;
    size_t pc_blob = 0, pc_nexp = 0;
    uint8_t* pc_stage = nullptr;        // device: 2 parities x kPicks blobs (pick r of a use at (parity * kPicks + r) * pc_blob)
    uint8_t* pc_hstage = nullptr;       // pinned host: the same, for a use whose blob is not in the store (the layer's host parts)
    unsigned* pc_done = nullptr;        // host-mapped: [parity] the seq of its last copy's flag
    int* pc_need = nullptr;             // device: the marks of the token (written by the route kernel)
    unsigned long long* pc_wait = nullptr;   // device: [parity * kPcSlots + use index] the cycles a use's wait spun; [2 kPcSlots]: the dummy
    int* pc_mt = nullptr;               // device: [layer][9] m by the number of eligible misses
    unsigned char* pc_el = nullptr;     // device: [layer][pc_nexp] the expert is in the store (a copy source)
    std::vector<unsigned char> pc_el_h; // host mirror of pc_el (written at each window's end)
    uint64_t pc_use[2] = {0, 0};        // the allowed uses per parity (their index % kPcSlots)
    cudaEvent_t pc_last[2] = {nullptr, nullptr};   // the MoE end of each parity's last allowed use
    struct PcUse {
        int layer = 0, par = 0, n_c = 0, n_p = 0;
        unsigned seq = 0;
        size_t idx = 0;
        double cpu_ms = -1.0;
        cudaEvent_t t0 = nullptr, t1 = nullptr, prev = nullptr;
    };
    std::mutex pc_mu;                   // pc_uses: the layer thread (push, finish), the serve thread (its fields)
    std::vector<PcUse> pc_uses;
    struct PcPin {                      // serve thread only: a store slot pinned for a copy until the copy's flag
        int layer, expert, slot;
        unsigned* flag;
        unsigned seq;
    };
    std::vector<PcPin> pc_pins;
    std::thread pc_th;                  // the copies' thread: its own stream and queue (never the ring's)
    cudaStream_t pc_st = nullptr;
    std::mutex pc_qmu;
    std::condition_variable pc_qcv;
    bool pc_qquit = false;
    int* pc_err = nullptr;              // device: the waits that gave up (the bound: pc_maxcyc cycles)
    long long pc_maxcyc = 0;
    uint64_t pc_timeouts = 0;
    struct PcCb {
        unsigned* flag;
        unsigned seq;
    };
    static void pcie_done_cb(void* p) {   // (a host function: no CUDA call in it)
        PcCb* c = static_cast<PcCb*>(p);
        std::atomic_thread_fence(std::memory_order_release);
        *(volatile unsigned*) c->flag = c->seq;
        delete c;
    }
    uint64_t pc_sent = 0, pc_late = 0, pc_landed = 0, pc_fail = 0, pc_m_n = 0, pc_m_sum = 0;
    int pc_khz = 1000000;
    // card_n[layer]: the experts of the layer whose table entry (vram_tab) is set now: the resident slots, the ring's landed slots, DS4_LEND's
    // published copies. Kept at each change (card_init; ring_reap / ring_free_slot / ring_evict_ahead_slot; lend_publish / lend_reclaim; the
    // swap-in of a lent expert). Read unlocked by serve_lane (an int, the ring_own pattern). A stand-in can only use a card-held expert, so the
    // stand-in failure rate depends on it: tail_sfail[layer][bucket * kAhead1 + rank], bucket = card_bucket(card_n), tail_bcount[layer][bucket]
    // the samples of a bucket, tail_pool[layer][rank] the EMA over all buckets (the fallback while a bucket has < 16 samples).
    std::vector<int> card_n;
    std::vector<std::vector<float>> tail_sfail;
    std::vector<std::vector<uint32_t>> tail_bcount;
    std::vector<std::vector<float>> tail_pool;
    std::vector<std::vector<uint8_t>> tail_efail;
    uint64_t tail_g = 0, tail_gr = 0, tail_off = 0, tail_fail = 0;   // guesses at/above the floor seen / read; off-card picks at/above it / that stayed
    // STRATA_KV_HOST (Strata-HotRod's K/V streaming, this model's way): unset = on when --max-context is above 131072, 1 on, 0 off.  The
    // compressed K/V rows (288 bytes a row) go to host-mapped RAM instead of the card: the sparse attention reads only the top-k rows each
    // query picks (a few MB a token over PCIe), the compressor writes a row every `ratio` positions through the same pointer, and the card
    // memory they leave goes to the experts.  The index keys, scanned in full for every token, stay on the card.  A long prompt reads
    // more rows per chunk, so short contexts keep them on the card.  kv_host_bytes: what went to RAM.
    int kv_host = -1;
    size_t kv_host_bytes = 0;
    // STRATA_ROUTE_BUDGET_AUTO (on with the stand-ins and their re-check; 0: off): the budget searches itself by measured speed under the
    // flips (ds4_standin_tune.hpp: Strata-HotRod's interleaved A/B, the learned clean ceiling, the per-request brake, k from the re-checks),
    // kept in <pack>/standin-tune.txt.  tune_b: the budget the device block holds (written before each decode token when it changes);
    // tune_last_pos: the position after the last decode step (a request starts when a decode step does not follow the last one).
    bool tune_on = false;
    StandinTune tune;
    std::string tune_path;
    float tune_b = -1.0f;
    int64_t tune_last_pos = -1;
    long long tune_toks = 0;
    float fr_k = 4.0f;
    float* d_top2 = nullptr;
    long long fr_used = 0, fr_checks = 0, fr_flips = 0;
    // stop re-checks: a re-checked token whose top-1 is one of the model's stop ids (stop_ids), whatever its gap; fr_stop_kept: the exact
    // run's top-1 is that stop too (the reply really ends there)
    long long fr_stop_checks = 0, fr_stop_kept = 0;
    // the model's own stop ids, from its GGUF eos_token_id (Geo::eos, set at load): the ids a reply ends on
    std::set<int> stop_ids;
    // the re-check study (6 Nov): fr_pc[prev close][this close] decode tokens, fr_pf[prev close] flips, fr_prev the last token's close
    // call; fr_fl[8-layer bin][0 re-checks, 1 flips] by the re-checked token's first substituted layer (DS4_STANDIN_LEARN's record)
    long long fr_pc[2][2] = {{0, 0}, {0, 0}}, fr_pf[2] = {0, 0}, fr_fl[8][2] = {};
    long long fr_ff[2][2] = {{0, 0}, {0, 0}};   // [the last token flipped][0 tokens, 1 flips]: does an actual flip predict the next one
    int fr_prev = 0, fr_prev_flip = 0;
    // DS4_STANDIN_LEARN=1 (opt-in; unset: as now): a stand-in's output differs from the true expert's, so each (layer, true expert e,
    // stand-in s) pair learns a correction from the flip re-checks: a re-checked token's first stand-in (its layer's inputs are the same in
    // both passes, the layers before it took none) gives y_s (pass 1, the stand-in's down output) and y_e (the exact re-run, the true
    // expert's). Their least squares over the channels with decay 0.98: c = sum(num) / sum(den), num += y_s . y_e, den += y_s . y_s; the
    // route scales the stand-in's weight by c once the pair has kLearnReady samples (the measured scale, >= 0; no clip since 9 Nov), 1 before. Per pair two numbers.
    static constexpr int kLearnMaxL = 128, kLearnPerLayer = 4096, kLearnReady = 32;
    bool learn_on = false;
    bool learn_observe = false;         // DS4_STANDIN_LEARN=observe: samples collected and saved, no correction applied
    int learn_slot = -1;                // the re-checked token's stand-in slot at its first substituted layer (learn_prepare)
    int learn_pass = 0;                // 1: the first pass of a token (captures y_s), 2: the exact re-run (captures y_e), 0: none
    // S11 / S12 (docs/S11-S12-ds.md): launch fusions that change no result.  Default on; DS4_FUSE_LEARN=0 / DS4_FUSE_ROUTE=0 keep the separate launches.
    static constexpr const char* kEnvFuseLearn = "DS4_FUSE_LEARN";
    static constexpr const char* kEnvFuseRoute = "DS4_FUSE_ROUTE";
    static constexpr long long kFuseReportEvery = 1024;   // windows between two report lines
    bool fuse_learn_on = false;   // the re-run's y_e copy rides moe_down's combine kernel (needs the learner)
    bool fuse_route_on = false;   // the publish launch folds into the router's (T == 1), the look-ahead guesses of a layer share one launch
    std::atomic<long long> fuse_windows{0};        // decode-or-prefill windows seen at the first trunk layer while a fusion is on
    std::atomic<long long> fuse_pub_saved{0};      // publish_kernel launches not made
    std::atomic<long long> fuse_ahead_saved{0};    // route_ahead launches not made (jobs - 1 per layer)
    std::atomic<long long> fuse_learn_saved{0};    // standin_capture launches (y_e) not made
    int* d_cap_rec = nullptr;           // [nl][4] device: each trunk layer's first stand-in of the token (slot, true expert, stand-in; slot -1 none)
    int* d_want = nullptr;              // [nl] device: the slot the re-run captures in each layer (-1 none)
    float* d_pair_c = nullptr;          // [nl][n][n] device: the correction per (layer, e, s); 1 until the pair is ready
    float* d_ys = nullptr;              // [nl][D] device: the stand-in's down output (pass 1)
    float* d_ye = nullptr;              // [nl][D] device: the true expert's down output (re-run, GPU picks)
    std::atomic<int> learn_want_r[kLearnMaxL] = {};   // the host's copy of d_want, read by the CPU lane (-1 none)
    std::atomic<bool> learn_lane{false};              // set once learn_init has set learn_want_r (the lane reads it only then)
    std::atomic<int> learn_ye_ok{0};                  // the CPU lane wrote learn_ye for the re-run's layer
    std::vector<float> learn_ye;                      // [D] host: the CPU lane's y_e
    struct LearnPair {
        double num = 0.0, den = 0.0;
        double ee = 0.0;   // (DS4_STANDIN_BALANCE: the true expert's energy, y_e . y_e, decayed like num and den)
        int n = 0;
        float c = 1.0f;
        uint64_t used = 0;
    };
    std::unordered_map<uint64_t, LearnPair> learn_pairs;   // key: layer << 40 | e << 20 | s
    // Q6 (4e0b5d18d, docs/Q6-ds.md): pooled estimates.  The same decayed sums per layer and per (layer, e); a pair with few samples borrows its
    // parent's mean (ds4_standin_pool.hpp).  DS4_STANDIN_POOL=0 turns it off (each pair on its own, as before); the balance's err always takes
    // the pooled estimate when on; the corrections table takes the pooled c only with DS4_STANDIN_POOL_APPLY=1 (main's default: off).
    std::vector<pool::Sums> learn_layer_g;
    std::unordered_map<uint64_t, pool::Sums> learn_exp_g;
    bool pool_on = true, pool_apply = false;
    long long pool_borrowed = 0;   // balance rounds' ready pairs that rest on a parent's prior (the pair's own count is under kLearnReady)
    pool::Est learn_est(uint64_t key, const LearnPair& p) const {
        const pool::Sums* eg = nullptr;
        const pool::Sums* lg = nullptr;
        if (pool_on) {
            const int64_t l = (int64_t) (key >> 40), e = (int64_t) ((key >> 20) & 0xFFFFFu);
            const auto it = learn_exp_g.find(pool::expert_key(l, e));
            if (it != learn_exp_g.end()) eg = &it->second;
            if (l >= 0 && l < (int64_t) learn_layer_g.size()) lg = &learn_layer_g[(size_t) l];
        }
        return pool::estimate(p.num, p.den, p.ee, p.n, eg, lg);
    }
    std::vector<int> learn_count;                          // the pairs held per layer
    uint64_t learn_tick = 0;
    long long learn_samples_req = 0;
    // Q1 DS4_SUBFIT (opt-in; unset: as now; docs/Q1-ds.md): the per-pair fit of a stand-in's output.  The learner (ds4_subfit.hpp) takes the
    // flip re-check's samples (x, y_s, y_e) beside the scalar learner's and fits y = c y_s + B (A x) per pair, held out; the route reads each
    // pair's fit slot from d_sf_lut and the combine applies it.  =observe: learns and reports, applies nothing (also when the scalar learner observes).
    bool sf_on = false, sf_apply = false, sf_save_ok = true;
    std::unique_ptr<ds4sf::Learner> sf;
    int16_t* d_sf_lut = nullptr;       // [nl][n][n] device: the pair's fit slot, -1 none
    uint16_t* d_sf_A = nullptr;        // [nl][r][D] fp16 features
    uint16_t* d_sf_B = nullptr;        // [slots][D][r] fp16
    float* d_sf_c = nullptr;           // [slots]
    float* d_sf_z = nullptr;           // [r] the layer's features of the token
    int* d_sf_slot = nullptr;          // [nl][kPicks] the route's fit slot per pick (the combine reads it)
    float* d_sf_xs = nullptr;          // [nl][D] the first pass's layer input (the route copies it)
    unsigned long long* d_sf_cnt = nullptr;   // [1] picks corrected
    long long sf_windows = 0, sf_cnt_seen = 0, sf_writes = 0;
    // DS4_STANDIN_BALANCE=1 (opt-in; needs DS4_STANDIN_LEARN; unset: as now): the stand-in or the swap is decided per (layer, e). A pair's error
    // err(l,e,s) = sqrt((ee - 2 c num + c^2 den) / ee) of the corrected stand-in (the pair's decayed sums), -1 until the pair is ready; the kernel
    // exposes a stand-in by it (d_pair_err [nl][n][n]). Every kBalRound decode tokens (bal_round, between tokens): value = use(e) x best(e), best
    // the lowest err over the ready s, use the router-weighted decode picks; cost = the read cost (the store's demand wait per miss, decayed) x the
    // expert's misses (decayed). Per layer the experts are ranked by value / cost: the top decile is kept fast (state +1: its store priority
    // raised, the ring fills its guesses at any rank), the bottom decile gives its slot up (-1: store priority lowered). One step a round; back to 0
    // only after 2 rounds on the other side (bal_opp).
    static constexpr int kBalRound = 256;
    bool bal_on = false;
    float* d_pair_err = nullptr;                    // [nl][n][n] device (on the trunk's GPU): the measured error per pair, -1 not ready
    std::vector<float> bal_err_h, bal_err_new;      // [nl][n][n] host: the table the device holds / the round's values
    std::unique_ptr<std::atomic<float>[]> bal_use;  // [nl][n]: router-weighted decode picks, halved each round (the serve lane adds)
    std::unique_ptr<std::atomic<int>[]> bal_state;  // [nl][n]: -1 soft, 0 as it was, +1 kept fast (read by the ring's fills)
    std::vector<double> bal_miss;                   // [nl][n]: the expert's store misses, decayed
    std::vector<uint32_t> bal_miss_last, bal_mc;    // [nl][n]: the store's counts at the last round / a copy of one layer's
    std::vector<int> bal_opp, bal_want;             // [nl][n] rounds on the other side / [n] this layer's desire (+1, -1, 0)
    std::vector<std::pair<double, int>> bal_rank;   // (value / cost, e) of a layer's ranked experts
    int64_t bal_wait_last = 0, bal_misses_last = 0; // the store's wait (ns) and demand misses at the last round
    double bal_cw = 0.0, bal_cm = 0.0;              // decayed store wait (ns) and misses
    double bal_cost_ms = 0.0;                       // the read cost of the last round (ms per miss)
    int bal_ready = 0;                              // the ready pairs of the last round
    long long bal_toks = 0;
    long la_toks = 0;
    std::string la_path;
    // (DS4_AHEAD_ORDER=0: the CPU lane computes a layer's experts in expert order, not the ones asked for early first)
    bool ahead_order = std::getenv("DS4_AHEAD_ORDER") == nullptr || std::atoi(std::getenv("DS4_AHEAD_ORDER")) != 0;
    std::vector<uint8_t> ahead_fl;     // [layer][1024]: 1 the top-k guess, 2 any guess, a layer before; 4 two layers before;
                                       // 8 asked for (prefetch); 32 wanted by the store (DS4_STORE_PROTECT, once per request)
    std::vector<uint8_t> ahead_rank;   // [layer][1024]: 1 + the expert's rank in the guess a layer before (0: not guessed)
    std::vector<unsigned> ahead_for;   // [layer]: the request (seq) its flags are for
    // DS4_RING=<slots> (opt-in): a ring of VRAM slots filled ahead from the RAM store with the next layers' guessed experts, on a copy
    // stream.  A ring slot's expert is served by the device when its table entry (vram_tab) was set when the router ran; the host lane
    // follows the device's own per-pick flag (Req::gpu).  Nothing waits for a copy.
    struct RingSlot {
        int layer = -1, expert = -1;
        bool used = false, done = false, counted = false;   // done: the copy has landed (its flag is set); counted: its layer's request came
        uint64_t fill_tok = 0;   // the token counter when the fill was issued
        bool picked_once = false;   // sticky: some request picked its expert since the fill (the eviction's first tier is the others)
        int8_t dq = 0;   // the pass q that filled it (0: 1 layer ahead, 1: 2 ahead, 2: 4 ahead)
        int8_t rk = 0;   // the guess's rank i within its pass (0-based): DS4_RING_WORTH's cell (dq, rk)
    };
    bool ring_want = false, ring_on = false;
    int ring_n = 0, ring_inflight_max = 12;
    // DS4_RING_INFLIGHT=auto: the in-flight cap climbs on decode speed (ring_inflight_adjust, every 32 decode tokens, serve thread under ring_mu):
    // a hill climb - the step is 2 in dir, and dir flips when the window's tokens/s fell under 0.98 of the previous window's. A window with a
    // prompt pass in it (forward_chunks, or a feed of 2+ tokens) is not measured: its baseline is reset. The cap and its range since start,
    // and the last window's tokens/s, are on the request line.
    bool ring_inflight_auto = false;
    int ring_inflight_min_seen = 12, ring_inflight_max_seen = 12;
    int ring_dir = 1;
    bool ring_have_base = false;
    double ring_last_tps = 0.0;
    double ring_win[8] = {0, 0, 0, 0, 0, 0, 0, 0};   // the last 8 measured windows' tokens/s (a ring: ring_wpos is the next slot)
    int ring_wpos = 0, ring_nwin = 0;                 // the windows held (<= 8); cleared after each step
    int ring_flips = 0, ring_base_step = 2, ring_last_step = 0;
    uint64_t ring_adj_tok = 0, ring_adj_chunk = 0;   // the token counter and the prompt-pass counter at the window's start
    std::chrono::steady_clock::time_point ring_adj_t0;
    std::atomic<uint64_t> prompt_passes{0};   // the prompt passes (forward_chunks, feed of 2+ tokens) so far: a window with one is not measured
    // DS4_LEND_RING (with DS4_LEND): the ring's own slots are [0, ring_n0) (ring_buf); the slots from ring_n0 up are the chunk arena's
    // (lend_base), which the ring takes while no chunked pass runs (ring_x_on). Without DS4_LEND_RING ring_n0 == ring_n, always.
    int ring_n0 = 0;
    std::atomic<bool> ring_x_on{true};   // (DS4_LEND_RING) false while the chunked pass owns the arena: no fill takes a slot >= ring_n0
    int ring_ranks = 0;   // DS4_RING_RANKS=n (read at ring start): only guesses ranked below n are filled (0: every guess)
    // DS4_RING_FAR=1 (opt-in, read at ring start; unset: as now): ring_request also fills from the learner's guesses 4 layers ahead (layer li + 4),
    // after the near guesses (li + 1, li + 2) of the same request. A far fill takes only a slot of a layer before li (never an ahead slot), so the
    // near guesses keep theirs. rc_far counts the far fills (the request line's ` far <n>`).
    bool ring_far = false;
    uint64_t rc_far = 0;
    // DS4_RING_WORTH=1 (opt-in, read at ring start; implies ring_far): ring_request runs its passes (q 0, 1, 2) in the order of each pass's
    // worth (rw_pay / rw_n, a decayed window per pass), once every pass has 32 counts; else the order is 0, 1, 2. Per-distance counters (always
    // on, logging only): rd_n (copies counted, by the pass that filled them), rd_pay (picked and landed in time: paid), rd_late_pick (picked, late).
    bool ring_worth = false;
    uint64_t rd_n[3] = {0, 0, 0}, rd_pay[3] = {0, 0, 0}, rd_late_pick[3] = {0, 0, 0};
    double rw_n[3] = {0.0, 0.0, 0.0}, rw_pay[3] = {0.0, 0.0, 0.0};   // (halved together when rw_n exceeds 512)
    uint64_t ring_wreq = 0;   // the worth-ordered requests (every 8th: the pass with the fewest counts goes first)
    int ring_order[3] = {0, 1, 2};   // the pass order of the last request (the request line's ` order`)
    // DS4_RING_WORTH=2 (read at ring start; ring_worth stays set): every guess is ranked on its own. A cell (dq, rank) gets, per copy counted
    // at its layer's request, the value 1 when the copy was paid (picked, landed in time) and needed: need = 1 for a pick ranked below the
    // stand-in floor (or with the stand-ins off), else sfail[pick rank]. cw_val / cw_n is the cell's paid-and-needed worth (decayed: halved
    // past 256). sf_off / sf_fail: the stand-in outcomes by the router's pick rank (Req::sub: 1 replaced, 2 stayed off the card = a failure),
    // sfail[r] = (sf_fail + 1) / (sf_off + 2), decayed past 1024. Measured live; no routing decision reads them.
    bool ring_worth2 = false;
    int ring_only_mask = 7;   // DS4_RING_ONLY: bit q = pass q (1, 2, 4 ahead) may fill; 7 (unset): every pass
    double cw_n[3][kAhead1] = {}, cw_val[3][kAhead1] = {};
    double sf_off[kPicks] = {}, sf_fail[kPicks] = {};
    // DS4_RING_STICKY=1 (read at ring start): a landed slot stays (its table entry set) until a fill needs its room. A fill with no free slot
    // evicts the landed slot of a layer before the request's, the least recently picked (ring_last). DS4_RING_MOVE=1 (needs sticky): a
    // landed expert's RAM-store slot is given back (store->drop), so the store's room goes to other experts.
    bool ring_sticky = false, ring_move = false;
    // DS4_RING_COST=1 (read at ring start, with or without sticky): each layer's live CPU cost c_l (us per MB per expert: the CPU lane's
    // compute after its reads, single-token windows) as an EMA (alpha 0.05) in ring_cost_ema/ring_cost_n (one writer per layer: the CPU lane,
    // plain atomics). serve_lane (ring_cost_snapshot, each ring_request) turns them into ring_cl (c_l, the median of the measured layers
    // until a layer has kCostMin samples), ring_rl (the layer's rank limit R_l = base + round(extra (c_l - c_min) / (c_max - c_min))) and
    // the eviction's cost. base = DS4_RING_RANKS, or 2 when unset.
    bool ring_cost = false;
    double ring_cost_extra = 2.0;   // DS4_RING_COST_EXTRA
    static constexpr int kCostMin = 32;
    std::unique_ptr<std::atomic<double>[]> ring_cost_ema;
    std::unique_ptr<std::atomic<int>[]> ring_cost_n;
    std::vector<double> ring_cl;
    std::vector<int> ring_rl;
    double ring_cmin = 1.0, ring_cmax = 1.0, ring_rmean = 0.0;
    uint64_t ring_tok = 0;   // the token counter: bumped at each token's first trunk layer (serve_lane only)
    std::unique_ptr<std::atomic<uint64_t>[]> ring_last;   // [ring_n]: the token a slot's expert was last picked (sticky)
    uint64_t rc_reused = 0, rc_evicted = 0, rc_moved = 0;
    size_t ring_stride = 0;
    uint8_t* ring_buf = nullptr;
    cudaStream_t ring_st = nullptr;
    std::vector<RingSlot> ring_s;
    std::vector<std::vector<int>> ring_own;   // trunk layer -> expert -> its ring slot (-1: none)
    std::vector<unsigned char> mask_host;     // DS4_MASK: [nl][n_exp] 1 = masked (empty: no mask) - the Monitor's expert map
    unsigned long long* ring_pin = nullptr;   // pinned: [0, ring_n) the fills' table entries, [ring_n, 2 ring_n) the frees', [2 ring_n, 3 ring_n) the evict-aheads'
    // DS4_RING_STICKY: an evict-ahead (a slot of a layer >= the request's) is queued by serve_lane (ring_aq, try_lock only) and drained by the
    // layer thread at the start of a layer's enqueue (ring_ahead_drain): the table write-back on devs[0].st, then the slot's event (ring_ev[k]),
    // published as ring_ev_ready[k] = seq. The ring thread's fill for the slot waits for that seq, then for the event on ring_st.
    std::vector<cudaEvent_t> ring_ev;
    struct AheadRec {
        int k = -1, layer = -1, expert = -1, slot_seen = -1;
        unsigned long long value = 0;
        uint64_t seq = 0;
    };
    std::mutex ring_aq_mu;   // the evict-ahead queue (serve_lane: try_lock; the layer thread and the host at a request end: lock)
    std::deque<AheadRec> ring_aq;
    uint64_t ring_aseq = 0;   // (under ring_aq_mu) the records' seqs
    std::unique_ptr<std::atomic<uint64_t>[]> ring_ev_ready;   // [ring_n]: the seq of the slot's last evict-ahead event recorded
    uint64_t rc_issued = 0, rc_landed = 0, rc_used = 0, rc_late = 0, rc_unused = 0, rc_throttled = 0, rc_noslot = 0, rc_nostore = 0, rc_skipped = 0, rc_beyond = 0;
    std::atomic<uint64_t> ra_wins{0};   // S13: the windows the read-ahead order's line counts (layer-0 requests)
    uint64_t rc_xfill = 0;   // (DS4_LEND_RING) the fills that went into the arena's slots (>= ring_n0)
    uint64_t rc_evicted_ahead = 0;
    std::mutex ring_mu;   // the ring's bookkeeping (the slots, ring_own, the table entries' decisions) and cache_tick_swaps; never held in a CUDA call
    // The ring's CUDA work is on ring_th (ring_loop): serve_lane and the host thread only queue items.  Items run in order; ring_handled
    // is the seq of the last one done.  A barrier item syncs ring_st (ring_barrier).
    struct RingItem {
        bool fill = true, barrier = false, clear_only = false;   // clear_only: a free that only clears the slot's flag
        uint64_t wait_seq = 0;   // fill: after an evict-ahead of its slot, the record's seq (its event is waited for first)
        int layer = -1, expert = -1, k = -1;
        size_t bytes = 0;                 // fill: the copy's size
        const uint8_t* src = nullptr;     // fill: the store's blob
        unsigned long long value = 0;     // free: the table entry to write
        int slot_seen = -1;               // free: the expert's VRAM slot when the free was decided (a swap since: its write stands)
        uint64_t seq = 0;
        // DS4_PCIE_BALANCE: a copy of a store blob (or of the layer's host parts when src is null: zeros) to the device address dst_dev,
        // after wait_ev (the previous use's MoE end), then the flag pc_flag = pc_seq
        bool pc = false;
        unsigned* pc_flag = nullptr;
        unsigned pc_seq = 0;
        cudaEvent_t wait_ev = nullptr;
        unsigned long long dst_dev = 0;
    };
    // ---- DS4_PCIE_BALANCE copies (their own thread, stream and queue: a copy never waits behind a ring fill - the ring's fills wait for layers the
    // copy's flag would be needed to reach, so sharing a queue deadlocked). Its only wait is the previous use's MoE end, which depends on that
    // use's copy only and on earlier layers, all enqueued already.
    void pc_do(const RingItem& it) {
        if (it.wait_ev != nullptr) (void) cudaStreamWaitEvent(pc_st, it.wait_ev, 0);   // (the previous use's MoE: the staging is free)
        uint8_t* dst = (uint8_t*) (uintptr_t) it.dst_dev;
        bool ok = it.src != nullptr ? cudaMemcpyAsync(dst, it.src, it.bytes, cudaMemcpyHostToDevice, pc_st) == cudaSuccess
                                    : cudaMemsetAsync(dst, 0, it.bytes, pc_st) == cudaSuccess;
        if (!ok) {
            (void) cudaGetLastError();
            ++pc_fail;
            (void) cudaMemsetAsync(dst, 0, it.bytes, pc_st);   // (the device computes zeros for it: no hang, no stale blob)
        }
        PcCb* cb = new PcCb{it.pc_flag, it.pc_seq};
        if (cudaLaunchHostFunc(pc_st, pcie_done_cb, cb) != cudaSuccess) {
            (void) cudaGetLastError();
            delete cb;
            (void) cudaStreamSynchronize(pc_st);
            std::atomic_thread_fence(std::memory_order_release);
            *(volatile unsigned*) it.pc_flag = it.pc_seq;
        }
        return;
    }
    void pc_loop() {
        cudaSetDevice(devs[0].id);
        std::unique_lock<std::mutex> lk(pc_qmu);
        for (;;) {
            pc_qcv.wait(lk, [this] { return !pc_q.empty() || pc_qquit; });
            if (pc_q.empty()) break;
            const RingItem it = pc_q.front();
            pc_q.pop_front();
            lk.unlock();
            pc_do(it);
            lk.lock();
        }
    }
    // the PCIe copy thread's stop (at shutdown: nothing is queued then)
    void pc_stop() {
        if (!pc_th.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(pc_qmu);
            pc_qquit = true;
        }
        pc_qcv.notify_all();
        pc_th.join();
        if (pc_st != nullptr) cudaStreamDestroy(pc_st);
        pc_st = nullptr;
    }
    std::thread ring_th;
    std::mutex ring_qmu;
    std::condition_variable ring_qcv, ring_donecv;
    std::deque<RingItem> ring_q;
    std::deque<RingItem> pc_q;   // DS4_PCIE_BALANCE: the copies' queue (pc_loop); after RingItem
    uint64_t ring_pushed = 0, ring_handled = 0;
    bool ring_qquit = false;
    // DS4_LEND=1 (Avalon point 1): the chunked prompt pass's buffers (the big chain of alloc_chunks) live in one arena, and while no
    // prompt pass runs the arena holds experts. lend_on: the switch is on and the arena is in use; lend_carve: dalloc carves from the
    // arena; lend_measure: dalloc only sums the bytes. Experts in the arena are published in vram_tab between windows (cache_tick_swaps),
    // taken back before a chunked pass (lend_reclaim) and planned again after it (lend_request). Every CUDA call of the fill is on lend_th.
    bool lend_on = false, lend_carve = false, lend_measure = false;
    bool lend_ring = false;   // DS4_LEND_RING: the arena's slots are the ring's (ring_start); no fixed experts are planned
    uint8_t* lend_base = nullptr;
    size_t lend_bytes = 0, lend_off = 0;
    struct LendEnt { int layer = 0, expert = 0; uint8_t* ptr = nullptr; };
    std::vector<LendEnt> lend_ents;             // published: their vram_tab entries point into the arena
    std::vector<std::vector<int>> lend_of;      // [layer][expert] -> index in lend_ents, -1 (none), -2 (planned or in flight)
    std::thread lend_th;
    std::mutex lend_mu;                         // lend_of, lend_plan, lend_ready, the fill's reads of hh/slot/swap_pending, the arena's use
    std::condition_variable lend_cv;
    bool lend_want = false, lend_quit = false, lend_dirty = false;  // (lend_mu): dirty = a copy landed in the arena since it was zeroed
    std::atomic<bool> lend_stop{false};         // the fill in progress stops at its next expert
    std::atomic<int> lend_busy{0};              // 1 while the fill runs (set under lend_mu together with lend_want's clear)
    std::vector<LendEnt> lend_ready;            // copied, not yet published (lend_mu)
    std::vector<std::pair<int, int>> lend_plan; // (layer, expert) to fill, in order (lend_mu)
    size_t lend_plan_n = 0, lend_plan_bytes = 0;   // the last plan: experts and bytes
    uint64_t lend_published = 0;
    bool lend_pub_said = false, lend_mx_said = false, lend_arena_said = false;
    cudaStream_t lend_st = nullptr;
    uint8_t* lend_stage = nullptr;              // pinned: one expert's blob, parts_to_blob's output
    unsigned long long* lend_pin = nullptr;     // pinned: [0, ntot) the publishes' table values, [ntot, 2 ntot) the reclaims' zeros
    size_t lend_ntot = 0;
    bool ring_pin_on = false;   // DS4_RING_PIN=1: the store's chunks page-locked (true async DMA); else the store as it is (staged by the driver)
    std::unique_ptr<std::atomic<bool>[]> ring_bad;   // [ring_n]: the slot's blob copy failed (its table entry was not written)
    std::unique_ptr<std::atomic<int>[]> ring_landed; // [ring_n]: 1 once the slot's copies have run on ring_st (set by a stream callback)
    std::thread pf_th;
    tl::Writer tl_writer;   // the Monitor's decode timeline (ds4_timeline.hpp): its file, every 0.5 s, when the server asks
    std::mutex pf_mu;
    std::condition_variable pf_cv;
    std::vector<std::pair<const void*, size_t>> pf_q;
    // the expert cache: swaps prepared on threads of their own (DS4_CACHE_THREADS, 1 by default - 4 measured no faster
    // on one V100 - more for a PC to try: each its staging buffers and
    // copy streams), switched between windows
    struct Swap {
        int layer = 0, in = -1, out = -1;
        int ram = -1;   // (copy_mode, `in` held in RAM) the spare slot `out` is copied into from VRAM
        bool p2 = false;    // S9 (DS4_SWAP_SECOND_PASS): a second-pass swap; a failed copy of it means nothing is switched
        bool bad = false;   // S9: that copy failed (cache_loop / swap_in_mx); cache_tick_swaps only undoes the queue's marks
        // DS4_CROSS_SWAP: a cross-layer swap (xdst != nullptr) copies `in` into xdst, the slot a victim of ANOTHER layer left (already evicted
        // from its own tables); layer's xptr[xidx] names it; `out` is unused.  ok: the copy thread's verdict.
        uint8_t* xdst = nullptr;
        int xidx = -1, xfrom = -1;
        bool ok = true;
    };
    static constexpr int kMaxSwaps = 8;
    // the swap rule: a CPU-lane expert in when its heat passes the coldest VRAM one's x margin + bonus; heat x decay
    // every 256 tokens; at most `inflight` swaps under way (DS4_CACHE_MARGIN / _BONUS / _DECAY / _INFLIGHT)
    static float env_f(const char* k, float d) { return std::getenv(k) ? (float) std::atof(std::getenv(k)) : d; }
    const float c_margin = env_f("DS4_CACHE_MARGIN", 1.25f), c_bonus = env_f("DS4_CACHE_BONUS", 1.0f),
                c_decay = env_f("DS4_CACHE_DECAY", 0.9f);
    const int c_inflight = std::max(1, (int) env_f("DS4_CACHE_INFLIGHT", (float) kMaxSwaps));
    static constexpr int kDecayTokens = 256;   // the tokens between two decays of the heat
    // S9 (DS4_SWAP_SECOND_PASS=1, opt-in; unset or 0: nothing of it runs): the router's pick that a stand-in replaced is demand the swap round never
    // saw - the heat and the CPU-lane hits count the substitute.  Its expert is counted in Layer::rep2 (only where the stand-in's logit gap is at least
    // DS4_SWAP2_GAP), decayed with the heat; after the demand swaps, a layer whose spare slot is free takes its hottest replaced expert that is off
    // the card in place of its coldest card expert below DS4_SWAP2_COLD, at most DS4_SWAP2_MAX a tick.  The units are the heat's (about ten times the
    // picks of the last 256 tokens); the defaults are not measured.  It needs the stand-ins (STRATA_STANDIN=1): nothing is replaced without them.
    static constexpr int kSwap2Every = 1024;       // windows between two log lines
    static constexpr int kSwap2MaxDefault = 2;     // second-pass swaps a tick
    static constexpr float kSwap2MinDefault = 3.0f, kSwap2ColdDefault = 1.0f, kSwap2GapDefault = 1.0f;
    const bool swap2_on = env_f("DS4_SWAP_SECOND_PASS", 1.0f) != 0.0f;   // (default ON; =0 off)
    const int swap2_max = std::max(0, (int) env_f("DS4_SWAP2_MAX", (float) kSwap2MaxDefault));
    const float swap2_min = env_f("DS4_SWAP2_MIN", kSwap2MinDefault), swap2_cold = env_f("DS4_SWAP2_COLD", kSwap2ColdDefault),
                swap2_gap = env_f("DS4_SWAP2_GAP", kSwap2GapDefault);
    uint64_t swap2_win = 0;   // the windows the cache has ticked (the log line every kSwap2Every)
    // STRATA_PROMPT_TAIL=1 (opt-in; unset or 0: nothing here runs) - main's prompt tail: the experts the prompt's last chunk (a
    // chunked pass of feed_mark, the prompt's end) routed to get, on top of the heat the pass gave them, the heat a decode that
    // kept picking them at that rate would hold: picks / rows (ranks 0-1 count twice, main's rule) x kDecayTokens / (1 - c_decay),
    // before cache_settle's swap rounds; the next lend plan (DS4_LEND's fixed experts) takes them first.  A stopped or failed
    // read seeds nothing.  No change to which experts a token computes.
    const bool tail_on = env_f("STRATA_PROMPT_TAIL", 0.0f) != 0.0f;
    int tail_k = -1;                 // the running pass's chunk whose picks are counted (its last); -1: none
    std::vector<float> tail_n;       // its picks per (trunk layer, expert)
    std::vector<int> tail_rows;      // ... and the rows each trunk layer routed in it (a long prompt's skip: fewer in some)
    std::vector<float> tail_rate;    // picks / rows, for the lend plan after the pass; empty: none
    int tail_tok = 0;                // the seeded pass's tail tokens (0: nothing seeded)
    size_t tail_cold = 0, tail_vram = 0, tail_lent = 0;   // its experts not in VRAM then; of them in VRAM after the settle, planned to be lent
    // the RAM tier (a GGUF's in-place experts, as GLM's: the hottest in VRAM, the next hottest here, the coldest in the
    // files): RAM slots of one expert blob each, filled at load with the hottest experts VRAM does not hold, so the
    // CPU lane reads them from RAM; between windows (cache_tick) a hotter expert from the files takes the place of the
    // layer's coldest held one - read into a free slot by ram_th, switched while nothing reads them.  Opt-in
    // (STRATA_DS4_RAM_TIER=1): on a V100 with 64 GB of RAM it was slower than the page cache alone (1.4 against 2.2-2.4
    // tokens/s sampled) - the cache follows a conversation's experts at once, the tier's moves lag behind.
    struct RamSwap {
        int layer = 0, in = -1, out = -1, slot = -1;
    };
    std::vector<uint8_t*> ram_slots, ram_chunks;
    std::vector<size_t> ram_chunk_bytes;
    bool ram_pinned = false;   // the slots are pinned memory (the prompt path DMAs them from where they lie)
    size_t flow_part[3] = {0, 0, 0};   // the flow's staging room for each part: its largest over the trunk's layers
    std::vector<int> ram_free;
    std::deque<RamSwap> ram_queue;
    std::vector<RamSwap> ram_ready;
    std::condition_variable ram_cv;
    std::thread ram_th;
    int ram_inflight = 0, ram_held = 0;
    bool ram_tier = std::getenv("STRATA_DS4_RAM_TIER") != nullptr && std::atoi(std::getenv("STRATA_DS4_RAM_TIER")) != 0;
    // STRATA_DS4_DISK_SKIP_W (experimental opt-in, CHANGES THE ANSWERS; 0 = off): on the small windows (decode, a
    // draft's check - never the prompt path) the CPU lane leaves out a routed expert whose share of its token's route
    // weights is below this and whose pages are not in RAM now (the page cache or the RAM tier; os::in_ram - Linux every
    // page, Windows sampled pages of the working set), so a token waits on the SSD only for the experts that weigh; the
    // weight it carried is lost (no renormalisation).  On layers from STRATA_DS4_DISK_SKIP_FROM (0) on.  An expert left
    // out still counts as used (the expert cache, the profile).  The top ranks are never left out (Strata-HotRod's rank
    // floor): only picks from the stand-ins' floor rank on, which is the setting STRATA_ROUTE_RESIDENT_RANKS.
    const float disk_skip_w = [] {
        const char* v = std::getenv("STRATA_DS4_DISK_SKIP_W");
        return v != nullptr ? std::max(0.0f, (float) std::atof(v)) : 0.0f;
    }();
    const int disk_skip_rank_set = [] {   // (the setting, for a run without stand-ins; unset: no rank floor)
        const char* v = std::getenv("STRATA_ROUTE_RESIDENT_RANKS");
        return v != nullptr ? std::max(0, std::atoi(v)) : 0;
    }();
    // DS4_LAYER_LIVE / _SHARE / _LEARN / _SUB (ds4_layer_rule.hpp): the weight rule's threshold per layer (equal skip count), the per-layer cost of a
    // drop measured from the CPU lane's own outputs, and a per-layer multiplier of the stand-ins' budget.  Null: none of them is on.
    std::unique_ptr<strata::ds4::lr::LayerRule> lrule;
    const int disk_skip_from = [] {
        const char* v = std::getenv("STRATA_DS4_DISK_SKIP_FROM");
        return v != nullptr ? std::max(0, std::atoi(v)) : 0;
    }();
    // the RAM store (--ssd-cache): the CPU lane's experts in slots a policy owns, read unbuffered (null: off)
    std::unique_ptr<ExpertStore> store;
    uint8_t* zc_stage_buf = nullptr;   // device: k staging slots for the store's experts of a decode token
    size_t zc_stride = 0;
    bool zc_copy = true;               // DS4_STORE_STAGE=0: the expert kernels read the arena over PCIe themselves
    bool in_ram(const Layer& l, int e) const {   // (DISK_SKIP_W) expert e's pages in RAM now
        if (!l.ram.empty() && l.ram[(size_t) e] >= 0) return true;
        if (l.lay.fmt == gg::kFmtMXFP4) {
            for (int r = 0; r < 3; ++r)
                if (!os::in_ram(mx_mat(l, e, r), mx_part_bytes(l, r))) return false;
            return true;
        }
        return !file_experts || os::in_ram(file_part(l, e), l.blob);
    }
    // a GGUF's CPU-lane experts copied into RAM (copy_experts, after VRAM took its share: --mmap-experts off - auto reads
    // them in place; DS4_COPY_GB=<n>: the hottest n GB, the rest in place - static, no moves between
    // them): RAM slots (l.ram, as the tier's) of NH parts, part X on NUMA node X with rows [X n / NH, (X + 1) n / NH) of
    // each matrix at cp_lay[layer][r] - whole rows, so the split never cuts a GGUF block (MXFP4's 32, the IQ / K types'
    // 256 values: blocks run along a row); one spare slot a layer for the cache's swaps (the expert VRAM gives back takes
    // the RAM place of the one it takes in)
    // Windows' commit on an integrated GPU: its allocations are charged to the commit (RAM + page file) like any private
    // memory - measured on a Radeon 8065S with 160 GiB of its own: the system's free commit fell by each one, whatever
    // its size (one above ~3 GiB also counts as the process's private bytes, a smaller one does not, the commit the
    // same), so a page file at least the GPU's share is what lets it hold experts at all.  The experts it holds
    // (place_experts) and the copies stay within what Windows can still commit, less max(8 GB, 10% of the RAM) for the
    // other programs - commit_kept: the experts that kept off the GPU, pagefile_hint: the page file (GB) that would hold
    // them (the log's WARNING, a NOTE and INFO for the server)
    double commit_kept = 0, pagefile_hint = 0;
    double commit_margin() const {
        const os::Commit c = os::commit();
        return std::max(8.0 * (double) (1ull << 30), c.ram == ~uint64_t{0} ? 0.0 : 0.1 * (double) c.ram);
    }
    // what may still be committed beside the margin (~inf: nothing limits it; DS4_COMMIT_CAP_GB: at most that, tests)
    double commit_room() const {
        const os::Commit c = os::commit();
        double avail = c.avail == ~uint64_t{0} ? 1e300 : (double) c.avail;
        if (const char* v = std::getenv("DS4_COMMIT_CAP_GB")) avail = std::min(avail, std::atof(v) * 1e9);
        return avail >= 1e300 ? 1e300 : std::max(0.0, avail - commit_margin());
    }
    // a device whose allocations Windows charges to the commit: an integrated GPU (DS4_COMMIT_CAP_GB: any, tests)
    bool commit_charged(const Dev& d) const {
        if (std::getenv("DS4_COMMIT_CAP_GB") != nullptr) return true;
#if defined(_WIN32)
        int v = 0;
        if (cudaDeviceGetAttribute(&v, cudaDevAttrIntegrated, d.id) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return v != 0;
#else
        (void) d;
        return false;
#endif
    }
    bool copy_mode = false;
    std::vector<std::array<uint8_t*, 2>> ram_part;   // slot -> its parts
    std::vector<std::array<size_t, 4>> cp_lay;       // layer -> part offsets of gate, up, down rows; a part's bytes
    std::vector<int> copy_spare;                      // layer -> its spare slot (-1: none)
    std::mutex sw_mu;
    std::condition_variable sw_cv;
    std::deque<Swap> sw_queue;
    std::vector<Swap> sw_ready;
    struct SwapBufs {
        uint8_t *a = nullptr, *b = nullptr, *h = nullptr;
        std::vector<cudaStream_t> st;   // a copy stream a device
    };
    std::vector<SwapBufs> sw_bufs;
    std::vector<std::thread> cache_ths;
    int sw_inflight = 0;
    int64_t decay_tokens = 0;
    bool check_swaps = std::getenv("DS4_CHECK_SWAPS") != nullptr;
    std::vector<float> host_logits;
    std::vector<void*> host_allocs;
    std::FILE* dump_h = std::getenv("DS4_DUMP_H") ? std::fopen(std::getenv("DS4_DUMP_H"), "wb") : nullptr;
    // DS4_DUMP_L: (threads) every layer's residual streams as records [layer, p0, T, T x hc x dim floats], window or
    // chunk path (tests: where the two part)
    std::FILE* dump_l = std::getenv("DS4_DUMP_L") ? std::fopen(std::getenv("DS4_DUMP_L"), "wb") : nullptr;
    // DS4_DUMP_S: the sub-steps inside the layers named by DS4_DUMP_S_LAYERS (default 0,1,2,3), records
    // [char name[16], int64 il, p0, T, nbytes][nbytes raw bytes] (window path, the same on CUDA and Metal)
    std::FILE* dump_s = std::getenv("DS4_DUMP_S") ? std::fopen(std::getenv("DS4_DUMP_S"), "wb") : nullptr;
    std::vector<int> dump_s_layers = [] {
        std::vector<int> v;
        const char* e = std::getenv("DS4_DUMP_S_LAYERS");
        std::string str = e ? e : "0,1,2,3";
        size_t a = 0;
        while (a < str.size()) {
            size_t b = str.find(',', a);
            if (b == std::string::npos) b = str.size();
            if (b > a) v.push_back(std::atoi(str.substr(a, b - a).c_str()));
            a = b + 1;
        }
        return v;
    }();
    // DS4_DUMP_R: the chunk path's routing, a record a layer [layer, p0, T, k, n_exp, n_vs, n_slots, kPicks] (int64),
    // then the picks' experts [T kPicks] (the first k of each token's), each expert's virtual slot [n_exp], the
    // slots' row bounds [n_vs + 1], the sorted rows' tokens [T k] (int32), the gate's logits [T n_exp] and its bias
    // [n_exp] (F32)
    std::FILE* dump_r = std::getenv("DS4_DUMP_R") ? std::fopen(std::getenv("DS4_DUMP_R"), "wb") : nullptr;
    // DS4_DUMP_Y=<layer>:<file> (layer -1: every layer): its expert sets on the chunk path, a record a piece [layer,
    // row0, rows, n_exp, wbase kind (0 VRAM, 1 ring), max_rows] (int64), its bounds [n_exp + 1], its h rows [rows ff]
    // (F16) and y rows [rows dim] (F32)
    int dump_y_layer = std::getenv("DS4_DUMP_Y") ? std::atoi(std::getenv("DS4_DUMP_Y")) : -1;
    std::FILE* dump_y = [] {
        const char* v = std::getenv("DS4_DUMP_Y");
        const char* f = v != nullptr ? std::strchr(v, ':') : nullptr;
        return f != nullptr ? std::fopen(f + 1, "wb") : nullptr;
    }();
    std::mutex dump_mu;
    // DS4_PROF: the GPU's time a decoded token by stage - events in stream order at a layer's start, after its
    // attention, after the routing and the shared expert, after the experts' gate / up, after the wait for the CPU
    // lane, after the down pass and the post - read after the token's sync, each the time since the mark before it
    bool prof_on = std::getenv("DS4_PROF") != nullptr;
    // DS4_PRED_DUMP=file (predictor data, the chunked prompt path): per layer and chunk u8 layer, u16 T, T x 384 fp16 router
    // logits, T x 256 fp16 projection of the router input.  DS4_XIN_DUMP=file (expert similarity inputs): u8 layer, u16 T,
    // T x D fp32 router inputs, the first DS4_XIN_N (1024) tokens of each layer.
    std::FILE* pred_f = std::getenv("DS4_PRED_DUMP") != nullptr ? std::fopen(std::getenv("DS4_PRED_DUMP"), "wb") : nullptr;
    std::FILE* xin_f = std::getenv("DS4_XIN_DUMP") != nullptr ? std::fopen(std::getenv("DS4_XIN_DUMP"), "wb") : nullptr;
    int xin_n = std::getenv("DS4_XIN_N") ? std::atoi(std::getenv("DS4_XIN_N")) : 1024;
    std::array<int, 64> xin_got{};
    std::FILE* trace_f = std::getenv("DS4_TRACE") != nullptr ? std::fopen(std::getenv("DS4_TRACE"), "wb") : nullptr;
    struct ProfMark {
        const Dev* d;
        cudaEvent_t ev;
        int stage;
    };
    std::mutex prof_mu;
    std::vector<ProfMark> prof_marks;
    std::map<int, std::vector<cudaEvent_t>> prof_pool;   // by device: an event belongs to the device it was made on
    bool prof_window = false;   // (decode windows only: T == 1)
    // ... and a run of chunks' (prof_chunk): a layer's start, after its attention, after the routing and the shared
    // expert, after its experts (the streamed ones' waits for their reads in it); printed after the run
    bool prof_chunk = false;
    // DS4_PROF stages of the chunked prompt (finer ones than the decode's 0..5): 0 between layers, 1 attention rest (wq_b, wo,
    // hc_post), 2 router-side tail (shared expert), 3 experts (+ waits), 4 Engram, 5 attn mHC (mix, split, norm), 6 attention
    // projections (wq_a, wkv, compressor), 7 compressor + indexer, 8 q_b + rope, 9 sparse attention, 10 ffn mHC + router + sort
    double cprof_ms[16] = {};
    // DS4_PROF: the experts' kernels alone, by type (events around the gate/up and down calls of run_set)
    struct EkMark {
        cudaEvent_t e0, e1, e2;
        int tg, td, nrows, nexp, maxrows, dev, ff;
    };
    std::vector<EkMark> ek_marks;
    std::map<int, std::vector<cudaEvent_t>> ek_pool;   // by device
    cudaEvent_t ek_ev() {
        int cur = 0;
        cudaGetDevice(&cur);
        std::vector<cudaEvent_t>& pl = ek_pool[cur];
        if (!pl.empty()) {
            cudaEvent_t e = pl.back();
            pl.pop_back();
            return e;
        }
        cudaEvent_t e = nullptr;
        cudaEventCreate(&e);
        return e;
    }
    void prof_mark(const Dev& d, int stage) {
        if (ds4_dbg("DS4_TLOG")) {   // the host's own phase times (what the GPU meters do not see)
            static double t_last = 0, acc[5] = {0, 0, 0, 0, 0}; static long n = 0; static bool reg = false;
            if (!reg) {
                reg = true;
                std::atexit([] {
                    std::fprintf(stderr,
                                 "tlog: %ld layers | host ms: attn %.0f  moe_pre %.0f  gate_up %.0f  cpu_wait %.0f  down+post %.0f\n",
                                 n, acc[0], acc[1], acc[2], acc[3], acc[4]);
                });
            }
            const double t = now_ms();
            if (t_last > 0) {
                const int b = stage == 0 ? 4 : stage - 1;
                acc[b >= 0 && b < 5 ? b : 4] += t - t_last;
            }
            t_last = t;
            if (stage == 3) ++n;
        }
        if (!prof_window && !prof_chunk) return;
        std::lock_guard<std::mutex> lk(prof_mu);
        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(d.id);   // (events of another device are an "invalid resource handle")
        cudaEvent_t e = nullptr;
        std::vector<cudaEvent_t>& pool = prof_pool[d.id];
        if (pool.empty()) cudaEventCreate(&e);
        else {
            e = pool.back();
            pool.pop_back();
        }
        cudaEventRecord(e, d.st);
        cudaSetDevice(cur);
        prof_marks.push_back({&d, e, stage});
    }
    void prof_collect() {
        if (!prof_window && !prof_chunk) return;
        std::lock_guard<std::mutex> lk(prof_mu);
        std::vector<std::pair<const Dev*, cudaEvent_t>> last;
        for (const ProfMark& m : prof_marks) {
            auto it = std::find_if(last.begin(), last.end(), [&](const auto& x) { return x.first == m.d; });
            if (it != last.end()) {
                float ms = 0.0f;
                cudaSetDevice(m.d->id);
                if (cudaEventElapsedTime(&ms, it->second, m.ev) == cudaSuccess)
                    (prof_chunk ? cprof_ms : st.prof_ms)[m.stage] += ms;
                it->second = m.ev;
            } else {
                last.push_back({m.d, m.ev});
            }
        }
        for (const ProfMark& m : prof_marks) prof_pool[m.d->id].push_back(m.ev);
        prof_marks.clear();
        if (!prof_chunk) ++st.prof_tokens;
    }
    void dump_layer(Dev& d, const float* h, int il, int64_t p0, int T) {
        std::vector<float> v((size_t) T * g.hc * g.dim);
        cudaSetDevice(d.id);
#if defined(STRATA_METAL)
        ds4_metal_flush();   // (the residual stream is read back here: commit the batched dispatches first)
        cudaDeviceSynchronize();
#endif
        cudaMemcpyAsync(v.data(), h, v.size() * 4, cudaMemcpyDeviceToHost, d.st);
        cudaStreamSynchronize(d.st);
        std::lock_guard<std::mutex> lk(dump_mu);
        const int64_t hdr[3] = {il, p0, T};
        std::fwrite(hdr, 8, 3, dump_l);
        std::fwrite(v.data(), 4, v.size(), dump_l);
        std::fflush(dump_l);
    }

    bool dump_s_on(int il) const {
        if (dump_s == nullptr) return false;
        for (int x : dump_s_layers)
            if (x == il) return true;
        return false;
    }
    bool dump_s_name(const char* name) const {   // DS4_DUMP_S_NAMES=a,b,c: only these points (default all)
        static const std::string names = [] { const char* e = std::getenv("DS4_DUMP_S_NAMES"); return std::string(e ? "," : "") + (e ? e : "") + (e ? "," : ""); }();
        return names.empty() || names.find(std::string(",") + name + ",") != std::string::npos;
    }
    void dump_sub(Dev& d, const char* name, int il, int64_t p0, int T, const void* dev, size_t nbytes) {
        if (!dump_s_on(il) || !dump_s_name(name)) return;
        std::vector<uint8_t> v(nbytes);
        cudaSetDevice(d.id);
#if defined(STRATA_METAL)
        ds4_metal_flush();
        cudaDeviceSynchronize();   // (the batched dispatches have finished before the read)
#endif
        cudaMemcpyAsync(v.data(), dev, nbytes, cudaMemcpyDeviceToHost, d.st);
        cudaStreamSynchronize(d.st);
        dump_sub_host(name, il, p0, T, v.data(), nbytes);
    }
    void dump_sub_host(const char* name, int il, int64_t p0, int T, const void* host, size_t nbytes) {
        if (!dump_s_on(il) || !dump_s_name(name)) return;
        std::lock_guard<std::mutex> lk(dump_mu);
        char nm[16] = {};
        std::strncpy(nm, name, 15);
        const int64_t hdr[4] = {il, p0, T, (int64_t) nbytes};
        std::fwrite(nm, 1, 16, dump_s);
        std::fwrite(hdr, 8, 4, dump_s);
        std::fwrite(host, 1, nbytes, dump_s);
        std::fflush(dump_s);
    }

    // a request's end: the HotRod features report and save what they have so far (the counters are cumulative and
    // stay; the destructor reports the same at a clean shutdown, which a server's kill never reaches)
    void request_end(int64_t generated) {
        (void) generated;   // (the RAM store's learning is at the next request's start: request_begin)
        pf_report();   // (STRATA_PREFILL_STANDIN: this request's prompt)
        if (d_standin != nullptr) {
            cudaSetDevice(devs[(size_t) L[0].dev].id);
            Standin h{};
            if (cudaMemcpy(&h, d_standin, sizeof h, cudaMemcpyDeviceToHost) == cudaSuccess) {
                std::string line = "ds4: request: stand-ins (rank: taken / offered):";
                for (int r = 0; r < kPicks; ++r)
                    if (h.offered[r] > 0) line += " " + std::to_string(r) + ": " + std::to_string(h.taken[r]) + " / " + std::to_string(h.offered[r]);
                std::fprintf(stderr, "%s\n", line.c_str());
            }
            if (fr_on) {
                std::fprintf(stderr, "ds4: request: stand-ins: %lld decode tokens took them, %lld re-checked exactly, %lld of those changed the top token; stop re-checks %lld (%lld kept, %lld continued)\n",
                             fr_used, fr_checks, fr_flips, fr_stop_checks, fr_stop_kept, fr_stop_checks - fr_stop_kept);
                // 6 Nov (cumulative): does the last token's close call predict this one's? (prev close / not -> tokens, close calls, flips),
                // and where the re-checked tokens' first substitution falls (8-layer bins; flips in brackets): a re-run from there would
                // skip the layers before it
                std::string fl = "ds4: request: re-check study: after a close call " + std::to_string(fr_pc[1][0] + fr_pc[1][1]) + " tokens, " +
                                 std::to_string(fr_pc[1][1]) + " close, " + std::to_string(fr_pf[1]) + " flips; after none " +
                                 std::to_string(fr_pc[0][0] + fr_pc[0][1]) + " tokens, " + std::to_string(fr_pc[0][1]) + " close, " +
                                 std::to_string(fr_pf[0]) + " flips; after a FLIP " + std::to_string(fr_ff[1][0]) + " tokens, " +
                                 std::to_string(fr_ff[1][1]) + " flips; after no flip " + std::to_string(fr_ff[0][0]) + " tokens, " +
                                 std::to_string(fr_ff[0][1]) + " flips; first substituted layer:";
                for (int b = 0; b < 8; ++b)
                    if (fr_fl[b][0] > 0) fl += " " + std::to_string(8 * b) + "-" + std::to_string(8 * b + 7) + ": " + std::to_string(fr_fl[b][0]) + " (" + std::to_string(fr_fl[b][1]) + ")";
                std::fprintf(stderr, "%s\n", fl.c_str());
            }
            if (learn_on) learn_print();
            if (bal_on) bal_print();
            if (tune_on) {
                std::fprintf(stderr, "ds4: request: the budget's search: %s\n", tune.stats().c_str());
                if (!tune.save(tune_path)) std::fprintf(stderr, "ds4: stand-ins: %s not written\n", tune_path.c_str());
            }
        }
        // the learner's report (a device sync + reads) and its save (several MB) at most every 2 minutes, not after every request
        // (6 Nov overhead audit: the largest per-request cost; it also saves every 4096 learning tokens and at the engine's end)
        static auto la_last = std::chrono::steady_clock::now() - std::chrono::hours(1);
        if (la_on && std::chrono::steady_clock::now() - la_last >= std::chrono::minutes(2)) {
            la_last = std::chrono::steady_clock::now();
            cudaSetDevice(devs[(size_t) L[0].dev].id);
            std::fputs(la::report().c_str(), stderr);
            la_save();
        }
        if (ring_on) {   // (DS4_RING: the slots back to the CPU lane between requests)
            ring_drain();
            ring_print();
        }
        if (d_mask_moved != nullptr) {   // (DS4_MASK: the picks moved so far, cumulative like the stand-ins' counts)
            cudaSetDevice(devs[(size_t) L[0].dev].id);
            unsigned long long mvd = 0;
            const char* what = mask_resident ? "picks moved off the card to a resident expert (reads avoided)" : "picks moved to the next unmasked expert";
            if (cudaMemcpy(&mvd, d_mask_moved, sizeof mvd, cudaMemcpyDeviceToHost) == cudaSuccess)
                std::fprintf(stderr, "ds4: request: mask: p=%.2f F %d E %.2f, %llu %s\n", mask_p, mask_floor, (double) mask_edge, mvd, what);
        }
        if (mask_learn_on) {   // (DS4_MASK=learn: the request's line, and the table saved with the stand-in tune file's saves)
            cudaSetDevice(devs[(size_t) L[0].dev].id);
            ml_print();
            mask_test_arm(0);   // a running mask test: the next request's prompt reads with the base levels
            ml_save();
        }
        if (lend_on) lend_print();   // (DS4_LEND: the experts lent now, of the last plan)
        if (tail3_on) tail_print();
        if (pcie_on) pcie_print();  // (STRATA_LA_TAIL_READ=3: the read threshold, the reads, the stand-in failures)
    }

    ~Impl() {
        pf_report();   // (STRATA_PREFILL_STANDIN: a run without request_end)
        if (d_standin != nullptr) {   // the stand-ins' counts by rank, before the devices go
            cudaSetDevice(devs[(size_t) L[0].dev].id);
            Standin h{};
            if (cudaMemcpy(&h, d_standin, sizeof h, cudaMemcpyDeviceToHost) == cudaSuccess) {
                std::string line = "stand-ins (rank: taken / offered):";
                for (int r = 0; r < kPicks; ++r)
                    if (h.offered[r] > 0) line += " " + std::to_string(r) + ": " + std::to_string(h.taken[r]) + " / " + std::to_string(h.offered[r]);
                std::fprintf(stderr, "%s\n", line.c_str());
            }
            if (fr_on)
                std::fprintf(stderr, "stand-ins: %lld decode tokens took them, %lld re-checked exactly, %lld of those changed the top token\n",
                             fr_used, fr_checks, fr_flips);
            if (tune_on) {
                std::fprintf(stderr, "stand-ins: the budget's search: %s\n", tune.stats().c_str());
                if (!tune.save(tune_path)) std::fprintf(stderr, "ds4: stand-ins: %s not written\n", tune_path.c_str());
            }
            learn_free();
            cudaFree(d_standin);
            d_standin = nullptr;
            if (d_top2 != nullptr) {
                cudaSetDevice(devs[(size_t) head_dev].id);
                cudaFree(d_top2);
                d_top2 = nullptr;
            }
        }
        if (mask_learn_on) {   // DS4_MASK=learn: the table, then its buffers
            ml_save();
            cudaSetDevice(devs[(size_t) head_dev].id);
            if (d_logit0 != nullptr) cudaFree(d_logit0);
            if (d_kl != nullptr) cudaFree(d_kl);
            cudaSetDevice(devs[(size_t) L[0].dev].id);
            if (d_mev != nullptr) cudaFree(d_mev);
            d_logit0 = nullptr;
            d_kl = nullptr;
            d_mev = nullptr;
            mask_learn_on = false;
        }
        if (d_mask != nullptr || d_mask_moved != nullptr || d_mcost != nullptr || ml_ctrl_h != nullptr) {   // DS4_MASK's blocks (the counter printed by request_end)
            cudaSetDevice(devs[(size_t) L[0].dev].id);
            if (d_mask != nullptr) cudaFree(d_mask);
            if (d_mask_moved != nullptr) cudaFree(d_mask_moved);
            if (d_mcost != nullptr) cudaFree(d_mcost);
            if (ml_ctrl_h != nullptr) cudaFreeHost(ml_ctrl_h);
            d_mask = nullptr;
            d_mask_moved = nullptr;
            d_mcost = nullptr;
            ml_ctrl_h = nullptr;
            ml_ctrl_d = nullptr;
            for (Layer& l : L) l.route_mask = nullptr;
        }
        if (la_on) {   // the learner's report and its file, before the devices go
            cudaSetDevice(devs[(size_t) L[0].dev].id);
            std::fputs(la::report().c_str(), stderr);
            la_save();
            la::release();
            la_on = false;
        }
        quit.store(true);
        if (warm_bg.joinable()) warm_bg.join();   // (the warm-up uses the BLAS handles destroyed below)
        pc_stop();   // (DS4_PCIE_BALANCE: the copies' thread and stream)
        if (lend_th.joinable()) {   // (DS4_LEND: the fill stops and its thread joins before the arena's streams and the devices go)
            {
                std::lock_guard<std::mutex> lk(lend_mu);
                lend_quit = true;
                lend_stop.store(true);
            }
            lend_cv.notify_all();
            lend_th.join();
        }
        if (lend_st != nullptr) {
            cudaSetDevice(devs[0].id);
            cudaStreamDestroy(lend_st);
            lend_st = nullptr;
        }
        eg_io.stop();   // (its threads write into h_eg)
        for (auto& w : workers) w->stop();
        for (size_t i = 0; i < chunks.size(); ++i)
            if (chunks[i] && chunks[i]->blas) {
                cudaSetDevice(devs[i].id);
                cublasDestroy(chunks[i]->blas);
            }
        quit.store(true);
        if (service.joinable()) service.join();
        if (ring_on) {   // (DS4_RING: the copies done, the slots freed, the report)
            ring_drain(true);
            ring_print();
        }
        ring_stop();     // (the ring thread joined before its streams, events and slots are freed)
        ring_free_mem();
        if (store_bg.joinable()) store_bg.join();   // (the store's background fill: it checks quit between its pieces)
        {
            std::lock_guard<std::mutex> lk(pf_mu);
        }
        pf_cv.notify_all();
        if (pf_th.joinable()) pf_th.join();
        {
            std::lock_guard<std::mutex> lk(sw_mu);
        }
        sw_cv.notify_all();
        ram_cv.notify_all();
        for (std::thread& t : cache_ths)
            if (t.joinable()) t.join();
        if (ram_th.joinable()) ram_th.join();
        for (size_t i = 0; i < ram_chunks.size(); ++i) {
            if (ram_pinned) (void) cudaHostUnregister(ram_chunks[i]);
            os::anon_free(ram_chunks[i], ram_chunk_bytes[i]);
        }
        for (Dev& d : devs) {
            cudaSetDevice(d.id);
            for (void* p : d.allocs) cudaFree(p);
            if (d.st) cudaStreamDestroy(d.st);
            if (d.ev) cudaEventDestroy(d.ev);
        }
        for (void* p : host_allocs) cudaFreeHost(p);
        for (Layer& l : L)
            for (uint8_t* b : l.host)
                if (b != nullptr) {
                    (void) b;   // host blobs live in one mapping per layer, unmapped below
                }
        for (auto& m : host_maps) {
            if (chunk > 0) cudaHostUnregister(m.first);
            os::anon_free(m.first, m.second);
        }
    }
    std::vector<std::pair<void*, size_t>> host_maps;

    template <class T>
    bool dalloc(Dev& d, T*& p, size_t n, std::string& err, size_t* acct = nullptr) {
        if (lend_carve) {   // (DS4_LEND: the chunk buffers carved from the arena; the measure pass only sums them)
            const size_t b = align256(n * sizeof(T));
            if (lend_measure) {
                lend_bytes += b;
                p = nullptr;
                return true;
            }
            if (lend_base == nullptr || lend_off + b > lend_bytes) {
                err = "DS4_LEND: the chunk arena is too small";
                return false;
            }
            p = (T*) (lend_base + lend_off);
            lend_off += b;
            if (acct) *acct += b;
            else d.scratch += b;
            return true;
        }
        void* v = nullptr;
        cudaSetDevice(d.id);
        const size_t b = align256(n * sizeof(T));
        if (cudaMalloc(&v, b) != cudaSuccess) {
            err = "cudaMalloc " + std::to_string(b >> 20) + " MiB on CUDA" + std::to_string(d.id) + " failed";
            return false;
        }
        // zeroed before anything lands in it: the loads copy in on the default stream, which the non-blocking d.st
        // does not order against - a zeroing still queued there could wipe the weights just copied
        if (cudaMemsetAsync(v, 0, b, d.st) != cudaSuccess || cudaStreamSynchronize(d.st) != cudaSuccess) {
            cudaFree(v);
            err = "zeroing " + std::to_string(b >> 20) + " MiB on CUDA" + std::to_string(d.id) + " failed";
            return false;
        }
        d.allocs.push_back(v);
        if (acct) *acct += b;
        else d.scratch += b;
        p = (T*) v;
        return true;
    }
    static Layer& member(Layer& l, int m) { return m == 0 ? l : l.mates[(size_t) m - 1]; }
    static const Layer& member(const Layer& l, int m) { return m == 0 ? l : l.mates[(size_t) m - 1]; }
    // bytes of a VRAM slot of l's experts (a member's part of each, in a group)
    static size_t unit(const Layer& l) { return l.nm > 1 ? l.hblob : l.blob; }
    // the device address of slot index s of layer l, through member x (x == l alone): an own slot is vram_base + s * u, a slot index
    // past n_slots (DS4_CROSS_SWAP) a slot that lives in another layer's arena.  The ONE place that turns a slot index into an address.
    static uint8_t* slot_addr(const Layer& l, const Layer& x, int s, size_t u) {
        if (s >= l.n_slots && s - l.n_slots < (int) l.xptr.size()) return l.xptr[(size_t) (s - l.n_slots)];
        return x.vram_base + (size_t) s * u;
    }
    // the members of a group of nm that take heads: the most the heads and the wo_a groups split among evenly (64
    // heads and 8 groups: 9 -> 8, 7 or 6 -> 4, 5 -> 4, 3 -> 2); the first members the rest, only their FFN share
    int head_members(int nm) const {
        int na = nm;
        while (na > 1 && (g.heads % na != 0 || g.o_groups % na != 0)) --na;
        return na;
    }
    // host-mapped memory (the same address on the host and every device), zeroed
    template <class T>
    bool hmap(T*& p, size_t n, std::string& err) {
        void* v = nullptr;
        if (cudaHostAlloc(&v, n * sizeof(T) + 64, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            err = "host-mapped memory (" + std::to_string((n * sizeof(T)) >> 20) + " MiB)";
            return false;
        }
        std::memset(v, 0, n * sizeof(T) + 64);
        host_allocs.push_back(v);
        p = (T*) v;
        return true;
    }
    template <class T>
    bool halloc(T*& p, size_t n, std::string& err) {
        void* v = nullptr;
        if (cudaHostAlloc(&v, n * sizeof(T) + 64, cudaHostAllocPortable) != cudaSuccess) {
            err = "cudaHostAlloc " + std::to_string((n * sizeof(T)) >> 20) + " MiB failed";
            return false;
        }
        host_allocs.push_back(v);
        p = (T*) v;
        return true;
    }

    // ---- weights
    bool upload(Dev& d, const Tensor& t, void* dst, std::string& err) {
        std::vector<uint8_t> tmp(t.bytes);
        if (!pk.read(t, tmp.data())) {
            err = "read failed";
            return false;
        }
        cudaSetDevice(d.id);
        CK(cudaMemcpy(dst, tmp.data(), t.bytes, cudaMemcpyHostToDevice));
        return true;
    }
    // a dense matrix in a ggml block type (x3::Mat fmt kFmtGG, row = k / 256 blocks): whole, or part of its rows / inputs
    bool mat_gg(Dev& d, const std::string& pre, const Tensor& t, int ggt, x3::Mat& m, std::string& err, size_t* acct, int part,
                int np, bool cols) {
        if (t.shape.size() != 2 || t.shape[1] % 256 != 0) {
            err = pre + ": a " + t.dtype + " tensor that is not a matrix of whole blocks";
            return false;
        }
        int n = (int) t.shape[0], k = (int) t.shape[1];
        const size_t rb = gg::type_row_bytes(ggt, k), bb = rb / ((size_t) k / 256);
        std::vector<uint8_t> w((size_t) n * rb);
        if (t.bytes != w.size() || !pk.read(t, w.data())) {
            err = pre + ": read failed";
            return false;
        }
        if (np > 1) {
            const int whole = cols ? n : k, wd = whole / np;
            if (whole % np != 0 || wd % (cols ? 1 : 256) != 0) {
                err = pre + ": " + std::to_string(whole) + (cols ? " outputs" : " inputs") + " do not split in " + std::to_string(np) + " parts";
                return false;
            }
            std::vector<uint8_t> p;
            if (cols) {
                p.assign(w.begin() + (long) ((size_t) part * wd * rb), w.begin() + (long) ((size_t) (part + 1) * wd * rb));
                n = wd;
            } else {
                const size_t pb = (size_t) (wd / 256) * bb, off = (size_t) (part * wd / 256) * bb;
                p.resize((size_t) n * pb);
                for (size_t r = 0; r < (size_t) n; ++r) std::memcpy(p.data() + r * pb, w.data() + r * rb + off, pb);
                k = wd;
            }
            w.swap(p);
        }
        uint8_t* dp = nullptr;
        if (!dalloc(d, dp, w.size(), err, acct)) return false;
        cudaSetDevice(d.id);
        CK(cudaMemcpy(dp, w.data(), w.size(), cudaMemcpyHostToDevice));
        m = x3::Mat{};
        m.fmt = gg::kFmtGG;
        m.K = ggt;
        m.raw = dp;
        m.k = k;
        m.n = n;
        m.ld = (int) gg::type_row_bytes(ggt, k);
        return true;
    }
    // a GGUF's BF16 or Q8_0 matrix ([out][in]) onto the device, as mat() takes an EXL3 one: whole, or part `part` of its
    // columns (outputs: a range of its rows) or of its rows (inputs: a range of each row, whole Q8_0 blocks) - a
    // standalone [n][k] matrix
    bool mat_bf16(Dev& d, const std::string& pre, const Tensor& t, x3::Mat& m, std::string& err, size_t* acct, int part,
                  int np, bool cols) {
        const bool q8 = t.dtype == "Q8_0";
        // a ggml K-quant dense matrix (Q4_K / Q5_K / Q6_K: 256 values a block; the GEMV path of ds4_iq)
        const int ggt = (t.dtype == "Q4_K" || t.dtype == "Q5_K" || t.dtype == "Q6_K") ? gg_type_of(t.dtype) : -1;
        if (ggt > 0) return mat_gg(d, pre, t, ggt, m, err, acct, part, np, cols);
        if (t.shape.size() != 2 || (q8 && t.shape[1] % 32 != 0)) {
            err = pre + ": a " + t.dtype + " tensor that is not a matrix";
            return false;
        }
        int n = (int) t.shape[0], k = (int) t.shape[1];
        // a row's bytes, and the bytes of v of its values (BF16: 2 each; Q8_0: 34 every 32)
        auto bytes_of = [&](size_t v) { return q8 ? v / 32 * gg::kQ8Bytes : v * 2; };
        std::vector<uint8_t> w((size_t) n * bytes_of((size_t) k));
        if (t.bytes != w.size() || !pk.read(t, w.data())) {
            err = pre + ": read failed";
            return false;
        }
        if (np > 1) {
            const int whole = cols ? n : k, wd = whole / np;
            if (whole % np != 0 || wd % (q8 ? 32 : 8) != 0) {
                err = pre + ": " + std::to_string(whole) + (cols ? " outputs" : " inputs") + " do not split in " +
                      std::to_string(np) + " parts";
                return false;
            }
            const size_t rb = bytes_of((size_t) k);
            std::vector<uint8_t> p;
            if (cols) {
                p.assign(w.begin() + (long) ((size_t) part * wd * rb), w.begin() + (long) ((size_t) (part + 1) * wd * rb));
                n = wd;
            } else {
                const size_t pb = bytes_of((size_t) wd);
                p.resize((size_t) n * pb);
                for (size_t r = 0; r < (size_t) n; ++r)
                    std::memcpy(p.data() + r * pb, w.data() + r * rb + bytes_of((size_t) part * wd), pb);
                k = wd;
            }
            w.swap(p);
        }
        uint8_t* dp = nullptr;
        if (!dalloc(d, dp, w.size(), err, acct)) return false;
        cudaSetDevice(d.id);
        CK(cudaMemcpy(dp, w.data(), w.size(), cudaMemcpyHostToDevice));
        m = x3::Mat{};
        m.fmt = q8 ? gg::kFmtQ8_0 : gg::kFmtBF16;
        m.raw = dp;
        m.k = k;
        m.n = n;
        m.ld = q8 ? (int) bytes_of((size_t) k) : k;
        return true;
    }
    // a Q8_0 tensor's values as F32 (host)
    static std::vector<float> q8_values(const uint8_t* q, size_t n) {
        std::vector<float> v(n);
        for (size_t b = 0; b < n / 32; ++b) {
            const uint8_t* p = q + b * gg::kQ8Bytes;
            const float d = f16_to_f32((uint16_t) (p[0] | p[1] << 8));
            for (int j = 0; j < 32; ++j) v[b * 32 + j] = d * (float) (int8_t) p[2 + j];
        }
        return v;
    }
    // an EXL3 matrix onto the device: whole, or (np > 1) part `part` of its columns (cols) or of its rows - a standalone
    // matrix of its own (the rotations' 128-blocks stay whole)
    // (rot: split128's - an EXL3 matrix's uneven 128-block shares going round the members; a GGUF's BF16 / Q8_0 matrix
    // splits evenly, its groups only as wide as that goes)
    bool mat(Dev& d, const std::string& pre, x3::Mat& m, std::string& err, size_t* acct, int part = 0, int np = 1,
             bool cols = true, int rot = 0) {
        if (const Tensor* tw = pk.get(pre + ".weight"); tw != nullptr && (tw->dtype == "BF16" || tw->dtype == "Q8_0" || tw->dtype == "Q4_K" || tw->dtype == "Q5_K" || tw->dtype == "Q6_K"))
            return mat_bf16(d, pre, *tw, m, err, acct, part, np, cols);
        const Tensor* tr = pk.get(pre + ".trellis");
        const Tensor* su = pk.get(pre + ".suh");
        const Tensor* sv = pk.get(pre + ".svh");
        if (tr == nullptr || su == nullptr || sv == nullptr || tr->shape.size() != 3) {
            err = pre + ": not an EXL3 matrix in the pack";
            return false;
        }
        if (pk.get(pre + ".mul1") == nullptr) {
            err = pre + ": only the mul1 codebook is covered";
            return false;
        }
        m.k = (int) tr->shape[0] * 16;
        m.n = (int) tr->shape[1] * 16;
        m.K = (int) tr->shape[2] / 16;
        m.cb = 2;
        m.ld = 0;
        if (np > 1) {
            const int whole = cols ? m.n : m.k;
            int at = 0, w = 0;
            if (whole % 128 != 0 || whole / 128 < np) {
                err = pre + ": " + std::to_string(whole) + (cols ? " columns" : " rows") + " do not split in " +
                      std::to_string(np) + " parts of 128-blocks";
                return false;
            }
            split128(whole, np, part, at, w, rot);
            std::vector<uint8_t> t0(tr->bytes), u0(su->bytes), v0(sv->bytes);
            if (!pk.read(*tr, t0.data()) || !pk.read(*su, u0.data()) || !pk.read(*sv, v0.data())) {
                err = pre + ": read failed";
                return false;
            }
            const size_t tile = tr->bytes / ((size_t) (m.k / 16) * (m.n / 16));
            std::vector<uint8_t> t1, u1, v1;
            if (cols) {   // the tiles [c0 / 16, (c0 + w) / 16) of each 16-row slice, svh [c0, c0 + w)
                const size_t c0 = (size_t) at, nt = (size_t) m.n / 16, nth = (size_t) w / 16;
                t1.resize((size_t) (m.k / 16) * nth * tile);
                for (size_t sl = 0; sl < (size_t) m.k / 16; ++sl)
                    std::memcpy(t1.data() + sl * nth * tile, t0.data() + (sl * nt + c0 / 16) * tile, nth * tile);
                u1 = u0;
                v1.assign(v0.begin() + (long) (c0 * 2), v0.begin() + (long) ((c0 + w) * 2));
                m.n = w;
            } else {      // the 16-row slices [r0 / 16, (r0 + w) / 16), suh [r0, r0 + w)
                const size_t r0 = (size_t) at, row = (size_t) (m.n / 16) * tile;
                t1.assign(t0.begin() + (long) (r0 / 16 * row), t0.begin() + (long) ((r0 + w) / 16 * row));
                u1.assign(u0.begin() + (long) (r0 * 2), u0.begin() + (long) ((r0 + w) * 2));
                v1 = v0;
                m.k = w;
            }
            uint32_t* dt = nullptr;
            uint16_t *ds = nullptr, *dv = nullptr;
            if (!dalloc(d, dt, t1.size() / 4, err, acct) || !dalloc(d, ds, u1.size() / 2, err, acct) ||
                !dalloc(d, dv, v1.size() / 2, err, acct))
                return false;
            cudaSetDevice(d.id);
            CK(cudaMemcpy(dt, t1.data(), t1.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(ds, u1.data(), u1.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dv, v1.data(), v1.size(), cudaMemcpyHostToDevice));
            m.trellis = dt;
            m.suh = ds;
            m.svh = dv;
            return x3::supported(m) || (err = pre + ": a part not covered by the EXL3 kernels", false);
        }
        uint32_t* dt = nullptr;
        uint16_t *ds = nullptr, *dv = nullptr;
        if (!dalloc(d, dt, tr->bytes / 4, err, acct) || !dalloc(d, ds, su->bytes / 2, err, acct) ||
            !dalloc(d, dv, sv->bytes / 2, err, acct))
            return false;
        if (!upload(d, *tr, dt, err) || !upload(d, *su, ds, err) || !upload(d, *sv, dv, err)) return false;
        m.trellis = dt;
        m.suh = ds;
        m.svh = dv;
        if (!x3::supported(m)) {
            err = pre + ": k " + std::to_string(m.k) + " n " + std::to_string(m.n) + " K " + std::to_string(m.K) +
                  " not covered by the EXL3 kernels";
            return false;
        }
        return true;
    }
    // a float tensor (F32 / F16 / BF16) as F32 on the device
    bool f32(Dev& d, const std::string& name, float*& p, std::string& err, size_t* acct, size_t want = 0) {
        const Tensor* t = pk.get(name);
        if (t == nullptr) {
            err = name + ": not in the pack";
            return false;
        }
        std::vector<uint8_t> raw(t->bytes);
        if (!pk.read(*t, raw.data())) {
            err = name + ": read failed";
            return false;
        }
        size_t n = 0;
        std::vector<float> v;
        if (t->dtype == "F32") {
            n = t->bytes / 4;
            v.resize(n);
            std::memcpy(v.data(), raw.data(), t->bytes);
        } else if (t->dtype == "F16" || t->dtype == "BF16") {
            n = t->bytes / 2;
            v.resize(n);
            const uint16_t* s = (const uint16_t*) raw.data();
            for (size_t i = 0; i < n; ++i) v[i] = t->dtype == "F16" ? f16_to_f32(s[i]) : bf16_to_f32(s[i]);
        } else if (t->dtype == "Q8_0") {   // (a GGUF's router may come so)
            n = t->bytes / gg::kQ8Bytes * 32;
            v = q8_values(raw.data(), n);
        } else {
            err = name + ": dtype " + t->dtype + " is not a float";
            return false;
        }
        if (want != 0 && n != want) {
            err = name + ": " + std::to_string(n) + " values, expected " + std::to_string(want);
            return false;
        }
        if (!dalloc(d, p, n, err, acct)) return false;
        cudaSetDevice(d.id);
        CK(cudaMemcpy(p, v.data(), n * 4, cudaMemcpyHostToDevice));
        return true;
    }
    bool f16raw(Dev& d, const std::string& name, uint16_t*& p, std::string& err, size_t* acct) {
        const Tensor* t = pk.get(name);
        if (t != nullptr && (t->dtype == "F32" || t->dtype == "BF16" || t->dtype == "Q8_0")) {   // (a GGUF's)
            const size_t n = t->dtype == "Q8_0" ? t->bytes / gg::kQ8Bytes * 32 : t->bytes / (t->dtype == "F32" ? 4 : 2);
            std::vector<uint8_t> raw(t->bytes);
            if (!pk.read(*t, raw.data())) {
                err = name + ": read failed";
                return false;
            }
            const std::vector<float> q = t->dtype == "Q8_0" ? q8_values(raw.data(), n) : std::vector<float>();
            std::vector<uint16_t> h(n);
            for (size_t i = 0; i < n; ++i) {
                float v;
                if (t->dtype == "F32") std::memcpy(&v, raw.data() + i * 4, 4);
                else if (t->dtype == "Q8_0") v = q[i];
                else v = bf16_to_f32(((const uint16_t*) raw.data())[i]);
                h[i] = strata::kernels::f16_from_f32(v);
            }
            if (!dalloc(d, p, n, err, acct)) return false;
            cudaSetDevice(d.id);
            CK(cudaMemcpy(p, h.data(), n * 2, cudaMemcpyHostToDevice));
            return true;
        }
        if (t == nullptr || t->dtype != "F16") {
            err = name + ": not an F16 tensor in the pack";
            return false;
        }
        if (!dalloc(d, p, t->bytes / 2, err, acct)) return false;
        return upload(d, *t, p, err);
    }

    // The markov bias's head as Q8_0 blocks of 32 (34 B: F16 d + 32 int8) instead of F16 values: the same bias sums with the
    // quantisation's error, half the bytes the drafter's five markov steps read (66 MB -> 33 MB) and half the memory.  The
    // pack is untouched: the F32 / F16 / BF16 tensor is quantised as it is loaded.
    bool mk_head_q8(Dev& d, const std::string& name, uint8_t*& p, std::string& err, size_t* acct) {
        const Tensor* t = pk.get(name);
        if (t == nullptr || (t->dtype != "F32" && t->dtype != "F16" && t->dtype != "BF16")) {
            err = name + ": not an F32 / F16 / BF16 tensor";
            return false;
        }
        const size_t n = t->bytes / (t->dtype == "F32" ? 4 : 2);
        if (n == 0 || n % 32 != 0) {
            err = name + ": not a whole number of 32-value blocks";
            return false;
        }
        std::vector<uint8_t> raw(t->bytes);
        if (!pk.read(*t, raw.data())) {
            err = name + ": read failed";
            return false;
        }
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) {
            if (t->dtype == "F32") std::memcpy(&v[i], raw.data() + i * 4, 4);
            else v[i] = t->dtype == "F16" ? f16_to_f32(((const uint16_t*) raw.data())[i])
                                          : bf16_to_f32(((const uint16_t*) raw.data())[i]);
        }
        const size_t nb = n / 32;
        std::vector<uint8_t> q(nb * 34);
        for (size_t b = 0; b < nb; ++b) {
            const float* s = v.data() + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(s[i]));
            const float dd = amax > 0.0f ? amax / 127.0f : 0.0f;
            const uint16_t dh = strata::kernels::f16_from_f32(dd);
            std::memcpy(q.data() + b * 34, &dh, 2);
            int8_t* o = (int8_t*) (q.data() + b * 34 + 2);
            for (int i = 0; i < 32; ++i) {
                const float x = dd > 0.0f ? s[i] / dd : 0.0f;
                o[i] = (int8_t) std::max(-127.0f, std::min(127.0f, std::round(x)));
            }
        }
        if (!dalloc(d, p, nb * 34, err, acct)) return false;
        cudaSetDevice(d.id);
        CK(cudaMemcpy(p, q.data(), nb * 34, cudaMemcpyHostToDevice));
        return true;
    }

    size_t mat_bytes(const std::string& pre) const {
        if (const Tensor* t = pk.get(pre + ".weight")) return align256(t->bytes);
        size_t b = 0;
        for (const char* s : {".trellis", ".suh", ".svh"})
            if (const Tensor* t = pk.get(pre + s)) b += align256(t->bytes);
        return b;
    }    size_t tensor_bytes(const std::string& name) const {
        const Tensor* t = pk.get(name);
        return t ? align256(t->bytes * (t->dtype == "F32" ? 1 : 2)) : 0;
    }

    // ---- expert regions and blob layout
    // a GGUF's MXFP4 experts: the blob is gate | up | down ([out][in / 32] blocks each, as the file holds them), every
    // expert's matrix r at the same stride from expert 0's in one file (the GGUF's [n_exp][out][in] tensor)
    // (the other block types: lay.fmt stays kFmtMXFP4 - read in place as these - and lay.K[r] is role r's ggml type)
    static int gg_type_of(const std::string& dtype) {
        for (int t : {gg::kTypeMXFP4, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 145, 146, 224, 225, 226, 227})
            if (dtype == gg::type_name(t)) return t;
        return -1;
    }
    bool expert_layout_mx(Layer& l, std::string& err) {
        const std::string P = l.name + "ffn.experts.";
        const char* parts[3] = {"w1", "w3", "w2"};   // gate, up, down
        size_t off = 0;
        for (int r = 0; r < 3; ++r) {
            const int n = r < 2 ? g.ff : g.dim, k = r < 2 ? g.dim : g.ff;
            const Tensor* t0 = pk.get(P + "0." + parts[r] + ".weight");
            const Tensor* t1 = l.n_exp > 1 ? pk.get(P + "1." + parts[r] + ".weight") : t0;
            const int ty = t0 != nullptr ? gg_type_of(t0->dtype) : -1;
            const size_t bytes = ty > 0 ? (size_t) n * gg::type_row_bytes(ty, k) : 0;
            if (t0 == nullptr || t1 == nullptr || bytes == 0 || t0->bytes != bytes) {
                err = P + "0." + parts[r] + ": not an MXFP4 or low-bit [" + std::to_string(n) + "][" + std::to_string(k) +
                      "] matrix the engine reads (" + (t0 != nullptr ? t0->dtype : std::string("missing")) + ")";
                return false;
            }
            l.mx_file[r] = t0->file;
            l.mx_off[r] = t0->off;
            l.mx_stride[r] = l.n_exp > 1 ? t1->off - t0->off : bytes;
            for (int e = 0; e < l.n_exp; ++e) {
                const Tensor* t = pk.get(P + std::to_string(e) + "." + parts[r] + ".weight");
                if (t == nullptr || t->dtype != t0->dtype || t->bytes != bytes || t->file != l.mx_file[r] ||
                    t->off != l.mx_off[r] + (uint64_t) e * l.mx_stride[r]) {
                    err = P + std::to_string(e) + "." + parts[r] + ": missing, or not where the layer's others are";
                    return false;
                }
            }
            l.lay.trellis[r] = off;
            l.lay.suh[r] = l.lay.svh[r] = off;
            l.lay.K[r] = ty;
            off += align256(bytes) + (store_gb() > 0 ? ExpertStore::kSlack : 0);   // (the store's aligned reads spill into the gaps)
        }
        l.lay.fmt = gg::kFmtMXFP4;
        if (!gg::mx_experts(l.lay) && (gg::expert_type(l.lay, 0) != gg::expert_type(l.lay, 1) ||
                                       gg::expert_type(l.lay, 0) == gg::kTypeMXFP4 ||
                                       gg::expert_type(l.lay, 2) == gg::kTypeMXFP4)) {
            err = P + ": gate / up / down of types " + gg::type_name(l.lay.K[0]) + " / " + gg::type_name(l.lay.K[1]) +
                  " / " + gg::type_name(l.lay.K[2]) + " (gate and up must match; MXFP4 does not mix with the others)";
            return false;
        }
        l.blob = off;
        // a type the device kernels do not take (none of the i-quants now: gg::type_on_device lists them): the layer stays on the CPU lane, where
        // ggml-cpu's row dots read it - one warning, then the placement code keeps it out of VRAM
        for (int r = 0; r < 3; ++r)
            if (!gg::type_on_device(l.lay.K[r])) {
                l.cpu_only = true;
#if defined(STRATA_METAL)
                static bool said = false;   // (a mixed pack has many such layers: one line, not one a layer)
                if (!said) {
                    said = true;
                    std::fprintf(stderr,
                                 "ds4: this pack has %s experts: no GPU kernel for that type, every such layer's "
                                 "experts stay on the CPU lane (ggml-cpu's rows; VRAM tier: none)\n",
                                 gg::type_name(l.lay.K[r]));
                }
#else
                std::fprintf(stderr,
                             "ds4: layer %d %s is %s: no GPU kernel for it, its experts stay on the CPU lane "
                             "(ggml-cpu's rows; VRAM tier: none)\n", l.il, r == 2 ? "down" : "gate/up",
                             gg::type_name(l.lay.K[r]));
#endif
                break;
            }
        return true;
    }
    const uint8_t* mx_mat(const Layer& l, int e, int r) const {   // expert e's matrix r: its RAM-tier slot, else the file's
        if (store) {
            const int s = store->find(l.il, e);
            if (s >= 0) return store->mat(s, r);
        }
        if (!l.ram.empty() && l.ram[(size_t) e] >= 0)   // (a copy with NH > 1: part 0's rows only - whole: read_mx)
            return copy_mode ? ram_part[(size_t) l.ram[(size_t) e]][0] + cp_lay[(size_t) l.il][(size_t) r]
                             : ram_slots[(size_t) l.ram[(size_t) e]] + l.lay.trellis[r];
        return pk.at(l.mx_file[r], l.mx_off[r] + (uint64_t) e * l.mx_stride[r]);
    }
    size_t mx_part_bytes(const Layer& l, int r) const {   // (its type's)
        return r < 2 ? (size_t) g.ff * gg::type_row_bytes(gg::expert_type(l.lay, r), g.dim)
                     : (size_t) g.dim * gg::type_row_bytes(gg::expert_type(l.lay, 2), g.ff);
    }
    // (copy_mode) matrix r's rows, and the rows of one NUMA part of it
    int mx_n(int r) const { return r < 2 ? g.ff : g.dim; }
    size_t mx_row_b(const Layer& l, int r) const { return mx_part_bytes(l, r) / (size_t) mx_n(r); }
    // part X's rows [X n / NH, ..) of expert e's matrix r: its copy's part on node X, else where the file has them
    const uint8_t* mx_part_ptr(const Layer& l, int e, int r, int X) const {
        if (copy_mode && l.ram[(size_t) e] >= 0)
            return ram_part[(size_t) l.ram[(size_t) e]][(size_t) X] + cp_lay[(size_t) l.il][(size_t) r];
        return mx_mat(l, e, r) + (size_t) X * (size_t) (mx_n(r) / NH) * mx_row_b(l, r);
    }
    // a copy's NH parts -> the blob, and back (each matrix's rows of part X at X n / NH rows into the blob's matrix)
    void ram_to_blob(const Layer& l, int s, uint8_t* blob) const {
        for (int r = 0; r < 3; ++r) {
            const size_t nb = (size_t) (mx_n(r) / NH) * mx_row_b(l, r);
            for (int X = 0; X < NH; ++X)
                std::memcpy(blob + l.lay.trellis[r] + (size_t) X * nb, ram_part[(size_t) s][(size_t) X] + cp_lay[(size_t) l.il][(size_t) r], nb);
        }
    }
    void blob_to_ram(const Layer& l, const uint8_t* blob, int s) const {
        for (int r = 0; r < 3; ++r) {
            const size_t nb = (size_t) (mx_n(r) / NH) * mx_row_b(l, r);
            for (int X = 0; X < NH; ++X)
                std::memcpy(ram_part[(size_t) s][(size_t) X] + cp_lay[(size_t) l.il][(size_t) r], blob + l.lay.trellis[r] + (size_t) X * nb, nb);
        }
    }
    // expert e (from the file) -> its blob; and member m of nm's part of a blob (gate / up rows [m n_ff / nm, ..), down
    // inputs of the same range: in each row the blocks [m n_ff / nm / 32, ..)) and back
    bool read_mx(const Layer& l, int e, uint8_t* blob) const {   // (from its RAM-tier slot or copy when it has one)
        if (!l.ram.empty() && l.ram[(size_t) e] >= 0) {
            if (copy_mode) ram_to_blob(l, l.ram[(size_t) e], blob);
            else std::memcpy(blob, ram_slots[(size_t) l.ram[(size_t) e]], l.blob);
            return true;
        }
        return read_mx_file(l, e, blob);
    }
    bool read_mx_file(const Layer& l, int e, uint8_t* blob) const {   // (the movers: never a slot that may change)
        for (int r = 0; r < 3; ++r)
            if (!pk.read_at(l.mx_file[r], l.mx_off[r] + (uint64_t) e * l.mx_stride[r], mx_part_bytes(l, r),
                            blob + l.lay.trellis[r]))
                return false;
        return true;
    }
    void mx_blob_to_half(const Layer& l, const uint8_t* blob, int m, uint8_t* dst) const {
        const int ffh = g.ff / l.nm;
        const size_t gr = gg::type_row_bytes(gg::expert_type(l.lay, 0), g.dim),
                     dr = gg::type_row_bytes(gg::expert_type(l.lay, 2), g.ff),
                     dh = gg::type_row_bytes(gg::expert_type(l.lay, 2), ffh);
        for (int r = 0; r < 2; ++r)
            std::memcpy(dst + l.hlay.trellis[r], blob + l.lay.trellis[r] + (size_t) m * ffh * gr, (size_t) ffh * gr);
        for (size_t row = 0; row < (size_t) g.dim; ++row)
            std::memcpy(dst + l.hlay.trellis[2] + row * dh, blob + l.lay.trellis[2] + row * dr + (size_t) m * dh, dh);
    }
    void mx_half_to_blob(const Layer& l, const uint8_t* src, int m, uint8_t* blob) const {
        const int ffh = g.ff / l.nm;
        const size_t gr = gg::type_row_bytes(gg::expert_type(l.lay, 0), g.dim),
                     dr = gg::type_row_bytes(gg::expert_type(l.lay, 2), g.ff),
                     dh = gg::type_row_bytes(gg::expert_type(l.lay, 2), ffh);
        for (int r = 0; r < 2; ++r)
            std::memcpy(blob + l.lay.trellis[r] + (size_t) m * ffh * gr, src + l.hlay.trellis[r], (size_t) ffh * gr);
        for (size_t row = 0; row < (size_t) g.dim; ++row)
            std::memcpy(blob + l.lay.trellis[2] + row * dr + (size_t) m * dh, src + l.hlay.trellis[2] + row * dh, dh);
    }

    bool expert_layout(Layer& l, std::string& err) {
        if (const Tensor* t = pk.get(l.name + "ffn.experts.0.w1.weight"); t != nullptr && gg_type_of(t->dtype) > 0)
            return expert_layout_mx(l, err);
        const std::string P = l.name + "ffn.experts.";
        const char* parts[3] = {"w1", "w3", "w2"};   // gate, up, down
        const char* pieces[3] = {".trellis", ".suh", ".svh"};
        l.region_off.resize((size_t) l.n_exp);
        l.region_bytes.resize((size_t) l.n_exp);
        l.region_file.resize((size_t) l.n_exp);
        size_t off = 0;
        for (int r = 0; r < 3; ++r) {
            const Tensor* tr = pk.get(P + "0." + parts[r] + ".trellis");
            if (tr == nullptr || pk.get(P + "0." + parts[r] + ".mul1") == nullptr) {
                err = P + "0." + parts[r] + ": not an EXL3 (mul1) matrix";
                return false;
            }
            l.lay.K[r] = (int) tr->shape[2] / 16;
            l.lay.trellis[r] = off;
            off += align256(tr->bytes);
            l.lay.suh[r] = off;
            off += align256(pk.get(P + "0." + parts[r] + ".suh")->bytes);
            l.lay.svh[r] = off;
            off += align256(pk.get(P + "0." + parts[r] + ".svh")->bytes);
        }
        l.lay.cb = 2;
        l.blob = off;
        for (int e = 0; e < l.n_exp; ++e) {
            const std::string E = P + std::to_string(e) + ".";
            uint64_t lo = UINT64_MAX, hi = 0;
            int file = -1;
            for (int r = 0; r < 3; ++r)
                for (int q = 0; q < 3; ++q) {
                    const Tensor* t = pk.get(E + parts[r] + pieces[q]);
                    if (t == nullptr) {
                        err = E + parts[r] + pieces[q] + ": missing";
                        return false;
                    }
                    if (file < 0) file = t->file;
                    if (t->file != file) {
                        err = E + ": split across files";
                        return false;
                    }
                    lo = std::min(lo, t->off);
                    hi = std::max(hi, t->off + t->bytes);
                    if (e == 0) l.piece_bytes[r][q] = t->bytes;
                    else if (t->bytes != l.piece_bytes[r][q]) {
                        err = E + parts[r] + ": not the shape of expert 0's";
                        return false;
                    }
                }
            l.region_off[(size_t) e] = lo;
            l.region_bytes[(size_t) e] = hi - lo;
            l.region_file[(size_t) e] = file;
            for (int r = 0; r < 3; ++r)
                for (int q = 0; q < 3; ++q) {
                    const size_t src = pk.get(E + parts[r] + pieces[q])->off - lo;
                    if (e == 0) l.piece_src[r][q] = src;
                    else if (src != l.piece_src[r][q]) {
                        err = E + ": the pieces lie differently from expert 0's";
                        return false;
                    }
                }
        }
        return true;
    }
    // the region of expert e (read from the file) -> its blob
    void repack(const Layer& l, const uint8_t* region, uint8_t* blob) const {
        for (int r = 0; r < 3; ++r) {
            const size_t dst[3] = {l.lay.trellis[r], l.lay.suh[r], l.lay.svh[r]};
            for (int q = 0; q < 3; ++q) std::memcpy(blob + dst[q], region + l.piece_src[r][q], l.piece_bytes[r][q]);
        }
    }

    // the region of expert e -> its CPU-lane part X (columns [X n / NH, (X + 1) n / NH) of each matrix)
    void repack_part(const Layer& l, const uint8_t* region, int X, uint8_t* dst) const {
        for (int r = 0; r < 3; ++r) {
            const size_t tile = (size_t) 32 * l.lay.K[r];
            const int k = l.hl.k[r], nt = l.hl.n[r] * NH / 16, nth = l.hl.n[r] / 16;
            const uint8_t* tr = region + l.piece_src[r][0];
            for (int sl = 0; sl < k / 16; ++sl)
                std::memcpy(dst + l.hl.trellis[r] + (size_t) sl * nth * tile, tr + ((size_t) sl * nt + (size_t) X * nth) * tile,
                            (size_t) nth * tile);
            std::memcpy(dst + l.hl.suh[r], region + l.piece_src[r][1], (size_t) k * 2);
            std::memcpy(dst + l.hl.svh[r], region + l.piece_src[r][2] + (size_t) X * l.hl.n[r] * 2, (size_t) l.hl.n[r] * 2);
        }
    }

    // ---- loading
    bool load(const Options& opt, std::string& err) {
        o = opt;
        const double t0 = now_ms();
        if (!pk.load(o.pack, err)) return false;
        g.from(pk);
        stop_ids = {g.eos};   // (the stop re-check: the GGUF's eos_token_id; ds4_main's serve --eos defaults to "1", the server's family sets its eos from the tokenizer)
        if (g.dim == 0 || g.nl == 0 || (int) g.ratios.size() < g.nl) {
            err = o.pack + "/ds4.txt: incomplete geometry";
            return false;
        }
        if (g.hd != 512 || g.ix_hd != 128 || g.k_exp > 8 || g.hc > 8) {
            err = "geometry not covered (head_dim " + std::to_string(g.hd) + ", index_head_dim " +
                  std::to_string(g.ix_hd) + ", experts per token " + std::to_string(g.k_exp) + ")";
            return false;
        }
        freqs_win = rope_freqs(g.rd, 0, g.rope_theta, g.factor, g.beta_fast, g.beta_slow);
        freqs_comp = rope_freqs(g.rd, g.orig_ctx, g.comp_theta, g.factor, g.beta_fast, g.beta_slow);

        // devices
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
            err = "no CUDA device";
            return false;
        }
        std::vector<int> ids = o.gpus;
        if (ids.empty())
            for (int i = 0; i < ndev; ++i) ids.push_back(i);
        devs.resize(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) {
            Dev& d = devs[i];
            d.id = ids[i];
            CK(cudaSetDevice(d.id));
            CK(la::decode_stream_create(&d.st));   // S13 (DS4_LEARN_TIMING=1): the decode stream at the greatest priority; off: as before
            CK(cudaEventCreateWithFlags(&d.ev, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&d.ev2, cudaEventDisableTiming));
            if (!x3::prepare(d.st) || (pk.gguf && !gg::prepare(d.st))) {
                err = "exl3 scratch on CUDA" + std::to_string(d.id);
                return false;
            }
            CK(cudaMemGetInfo(&d.free0, &d.total));
            d.free0 = uma_free(d.id, d.free0);
        }
        vram_reserve_apply();   // (before anything is sized from o.reserve_mib)
        // the groups' width: o.tp, less while the experts' blocks do not split in it (a member takes n_ff / tp of each
        // expert: the down's inputs in whole blocks - a GGUF's 256-value types split n_ff 2304 in 1, 3 or 9 parts)
        int tp = o.tp;
        if (pk.gguf && tp > 1) {
            int blk = 32;
            for (const auto& kv : pk.t) {
                const std::string& n = kv.first;
                if (n.find(".ffn.experts.") == std::string::npos || n.size() < 9 ||
                    n.compare(n.size() - 9, 9, "w2.weight") != 0)
                    continue;
                const int ty = gg_type_of(kv.second.dtype);
                if (ty >= 0) blk = std::max(blk, gg::type_block(ty));
            }
            while (tp > 1 && (g.ff % tp != 0 || (g.ff / tp) % blk != 0 || (g.ff / tp) % (std::getenv("DS4_TP_ALIGN") ? std::atoi(std::getenv("DS4_TP_ALIGN")) : 128) != 0 || g.heads % tp != 0 ||
                              g.o_groups % tp != 0))
                --tp;
            if (tp != o.tp)
                std::fprintf(stderr, "ds4: tensor parallel %d -> %d: the experts' %d-value blocks split n_ff %d no other way "
                                     "(each GPU its own layers)\n", o.tp, tp, blk, g.ff);
        }
        // the groups: runs of tp devices of one kind (their memory), a device unlike the next alone
        // - or, tp the number of GPUs, one group of all of them whatever their kind (its tightest member sets the
        // experts' room); threads mode for the windows (decode) where a group is 2 wide or more or --threads on, the
        // prompt path (its own thread a GPU) as asked for - also where the experts' blocks took the groups' width down
        // to 1 (a 256-value type's: Maya's quants), which left every prompt in windows of 16
        par = o.threads || tp > 1;
        // the chunked (layer-major) prompt path: with --tp / --threads as before; --prefill-chunk N (N > 0) or
        // kChunkedPromptDefault bring it to a single card's default run too (a host thread a GPU for the prompt only;
        // decode stays as asked).  --prefill-chunk 0 keeps the windows of 16 (DS4_WINDOWS=1 the same).  Off by default
        // until a prompt costs the decode nothing: its buffers hold VRAM the windowed path gives to experts
        prompt_par = par || o.tp > 1 ||
                     ((o.prefill_chunk > 0 || (o.prefill_chunk < 0 && kChunkedPromptDefault)) &&
                      std::getenv("DS4_WINDOWS") == nullptr);
#if defined(STRATA_METAL)
        if (std::getenv("DS4_NO_CHUNKS") == nullptr) prompt_par = true;   // the chunked prompt path on one device, the decode steps stay on the host-routed path
#endif
        const bool tp_all = tp > 1 && tp == (int) devs.size();
        for (size_t i = 0; i < devs.size();) {
            Group G;
            G.mem.push_back((int) i);
            size_t j = i + 1;
            while ((int) G.mem.size() < tp && j < devs.size() && (tp_all || devs[j].total == devs[i].total))
                G.mem.push_back((int) j++);
            if ((int) G.mem.size() < tp && G.mem.size() > 1) {   // a short run at the end: devices of their own
                for (int m : G.mem) {
                    Group one;
                    one.mem.push_back(m);
                    groups.push_back(one);
                }
            } else groups.push_back(G);
            i = j;
        }
        for (size_t gi = 0; gi < groups.size(); ++gi)
            for (size_t m = 0; m < groups[gi].mem.size(); ++m) {
                devs[(size_t) groups[gi].mem[m]].grp = (int) gi;
                devs[(size_t) groups[gi].mem[m]].mi = (int) m;
            }
        // whether the CPU lane's experts are read in place (--mmap-experts; auto: the pack's expert bytes beyond what the
        // GPUs can take - their free memory less the other weights and the prompt path's buffers - do not fit the RAM
        // this process can get beside kRamMargin), decided here because it sets the prompt chunk's default: in place
        // every chunk streams every expert VRAM does not hold from the files, so the larger the chunk the fewer times
        if (pk.gguf) file_experts = true;   // (a GGUF's: the files stay their source - copy_experts copies them into RAM
                                            // after VRAM's are in, by --mmap-experts)
        else if (o.mmap_experts >= 0) file_experts = o.mmap_experts > 0;
        else {
            double exp_b = 0, other_b = 0, room = 0;
            for (const auto& kt : pk.t) {
                const std::string& n = kt.first;
                if (n.find(".engram.embed.") != std::string::npos || n.rfind("vision.", 0) == 0 || n == "embed.weight" ||
                    (!o.dspark && n.rfind("mtp.", 0) == 0))
                    continue;
                (n.find(".ffn.experts.") != std::string::npos ? exp_b : other_b) += (double) kt.second.bytes;
            }
            for (const Dev& d : devs)
                room += std::max(0.0, (double) d.free0 - (double) ((size_t) o.reserve_mib << 20) -
                                          (prompt_par ? 1.5 : 0.4) * (1 << 30)) *
                        o.vram_experts;
            file_experts = exp_b - std::max(0.0, room - other_b) + (double) kRamMargin > (double) ram_avail();
        }
        // The default prompt chunk, one rule (ds4_experts_rule.hpp: prefill_chunk_default).  Measured: the chunked pass streams the experts the GPUs
        // do not hold once per chunk, so where they hold less than half of them a larger chunk is fewer passes (1 x R9700 + 251 GB, 8K prompt:
        // 1024 200, 2048 277, 4096 353, 8192 431 tok/s; RTX 5070 / 3060 12 GB in place: 8192 244 / 228 against 1024 186 / 175); where they hold
        // most (4 x R9700: 8192 214, 1024 370) the small one wins; with the experts copied into RAM (--mmap-experts off) 4096 beats 8192 by 7-9%
        // (H100 32 GiB: 2048 502, 4096 538, 8192 495).  A GGUF pack always has file_experts set (copied only by --mmap-experts off).
        const bool own_default = !(par || o.tp > 1);   // (a run with tp 1 and no --threads: `strata launch` writes --tp 1 for 4+ AMD cards, --tp 2 for 2-3 and nothing for one card = the engine's tp 2)
        const bool multi_tp = rdna4() && !own_default && !o.threads && devs.size() >= 2;   // (the 4-card default-tp run the 1024 chunk was also measured on; an explicit --prefill-chunk below wins over the rule)
        const bool gguf_copy = pk.gguf && (o.mmap_experts == 0 || (store_gb() <= 0.0 && auto_copy_all));
        uint64_t vmin_bytes = ~0ull;
        for (const Dev& dv : devs) vmin_bytes = std::min<uint64_t>(vmin_bytes, (uint64_t) dv.total);
        if (devs.empty()) vmin_bytes = 0;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
        const bool hip_build = true;
#else
        const bool hip_build = false;
#endif
        const int rule_chunk = prefill_chunk_default(own_default, gpu_expert_share(), gguf_copy, file_experts, hip_build, vmin_bytes, kVlRows, multi_tp, defaults_026());
        chunk = prompt_par ? (o.prefill_chunk >= 0 ? o.prefill_chunk : rule_chunk) : 0;
        if (prompt_par && o.prefill_chunk < 0 && chunk > 0 && std::getenv("DS4_CHUNK") == nullptr) {   // (the learned chunk: chunk_learn_pass)
            int lv = 0, ls = 0;
            double lf = -1;
            if (chunk_learned_read(lv, ls, lf)) {
                chunk = std::min(rule_chunk, std::min(kMaxChunk, std::max(1024, lv)));
                chunk_settled = ls;
                cl_done = ls != 0;
                cl_stage = ls != 0 ? 1 : 1;   // (an unsettled file holds the candidate: its first long read is the test)
                cl_fref = lf;
                std::fprintf(stderr, "ds4: prompt chunk: %d tokens (learned for this machine%s; the rule said %d)\n", chunk, ls ? ", settled" : ", the candidate to test", rule_chunk);
            }
            chunk_rule = rule_chunk;
            chunk_eff = chunk;
        }
        if (prompt_par && o.prefill_chunk < 0 && rule_chunk == 4096 && gguf_copy)
            std::fprintf(stderr, "ds4: prompts in chunks of 4096 tokens (the experts are copied into RAM, %.0f GiB of graphics memory; --prefill-chunk N changes it)\n",
                         (double) vmin_bytes / (double) (1ull << 30));
        const char* dc = std::getenv("DS4_CHUNK");   // (tests: down to 16, a short prompt in several chunks)
        if (dc != nullptr) chunk = prompt_par ? std::atoi(dc) : 0;
        if (const char* v = std::getenv("DS4_CHUNK_MIN")) chunk_min = std::max(1, std::atoi(v));
        if (chunk > 0) {
            chunk = std::min(kMaxChunk, std::max(dc != nullptr ? 16 : 256, chunk / 16 * 16));
            eg_cap = (size_t) chunk;
            tap_cap = std::max(kWin, 128);
        } else   // (only as asked for: --prefill-chunk 0, or --tp 1 with --threads off)
            std::fprintf(stderr,
                         "ds4: prompts run in windows of %d tokens (%s): long prompts prefill far slower than in\n"
                         "     chunks (a 7-GPU RTX 3090 rig, Maya-S read in place: 8K / 32K tokens 115 / 99 tokens/s,\n"
                         "     461 / 1010 in chunks of %d) - %s\n",
                         kWin, o.prefill_chunk == 0 ? "--prefill-chunk 0" : "--tp 1 with --threads off", kVlRows,
                         o.prefill_chunk == 0 ? "leave --prefill-chunk out for chunks"
                                              : "leave --tp 1 out, or pass --threads on, for chunks");
        // the vision tower on the first GPU, before the split: the layers get what it leaves
        if (o.vision && !load_vision(err)) {   // (a tower that cannot load leaves the model reading text: said loudly,
            if (o.vision_only) return false;   // and the server is told pictures are off - info_lines)
            std::fprintf(stderr, "ds4: WARNING: the vision tower did not load (%s): pictures are OFF, the model reads "
                                 "text only\n", err.c_str());
            vision_err = err.empty() ? "unknown reason" : err;
            err.clear();
            vt.release();
            img_tok = -1;
        }
        if (o.vision_only) return true;

        // layers: roles and the sources they read
#if defined(STRATA_METAL)
        // On a Mac the drafter is off unless it is asked for outright: it gave the same answers and no speed-up there, and the head of its
        // quantised Markov bias has no Metal kernel (the engine stopped with "kernel launch with no Metal dispatch" on the setup test).
        if (o.dspark && g.n_mtp > 0) {
            if (o.dspark_auto) {
                o.dspark = false;
                std::fprintf(stderr, "ds4: the DSpark drafter is not supported on a Mac yet, so it is not loaded\n");
            } else {   // --dspark on / off: loaded as asked
                std::fprintf(stderr, "ds4: WARNING: the DSpark drafter is not supported on a Mac yet; --dspark on will probably stop at the Markov bias step (kernel launch with no Metal dispatch)\n");
            }
        }
#endif
        if (o.dspark_auto && o.dspark && g.n_mtp > 0) {   // (see Options::dspark_auto)
            double exp_b = 0, room_b = 0;
            for (const auto& kt : pk.t)
                if (kt.first.rfind("layers.", 0) == 0 && kt.first.find(".ffn.experts.") != std::string::npos) exp_b += (double) kt.second.bytes;
            for (const Dev& d : devs) room_b += std::max(0.0, (double) d.free0 - (double) ((size_t) o.reserve_mib << 20));
            if (exp_b > 1.5 * room_b) {
                o.dspark = false;
                std::fprintf(stderr, "ds4: DSpark not loaded: the routed experts (%.0f GB) are far more than the GPU holds (%.0f GB), where its verify "
                                     "rounds read 3.3x a token's bytes and gain nothing (--dspark on loads it anyway)\n", exp_b / 1e9, room_b / 1e9);
            }
        }
        if (!o.dspark) g.n_mtp = 0;
        if (o.dspark_block > 0 && std::getenv("DS4_DSPARK_MAX") == nullptr) max_drafts = o.dspark_block;   // (--dspark-block N: at most N drafts a round)
        L.resize((size_t) (g.nl + g.n_mtp));
        int last_src = -1;
        int experts_used = 1 << 20;
        for (int il = 0; il < g.nl + g.n_mtp; ++il) {
            Layer& l = L[(size_t) il];
            l.il = il;
            l.mtp = il >= g.nl;
            l.name = l.mtp ? "mtp." + std::to_string(il - g.nl) + "." : "layers." + std::to_string(il) + ".";
            l.n_exp = l.mtp ? g.d_n_exp : g.n_exp;
            l.k_exp = l.mtp ? g.d_k : g.k_exp;
            if (!l.mtp) {   // experts a word takes: --experts N / the faster-mode rule (ds4_experts_rule.hpp), DS4_TOPK=N over both (a test)
                if (il == 0) {
                    uint64_t vram_all = 0;
                    bool integrated = false;   // (a GPU that shares the PC's RAM: Strix Halo)
                    for (const Dev& dv : devs) {
                        vram_all += (uint64_t) dv.total;
                        cudaDeviceProp ip{};
                        if (cudaGetDeviceProperties(&ip, dv.id) == cudaSuccess && ip.integrated) integrated = true;
                    }
                    // two or more RDNA4 cards holding at least half of the experts (the 4 x R9700 class): Faster by default too
                    const bool multi_rdna4 = rdna4() && devs.size() >= 2 && gpu_expert_share() >= 0.5;
                    const int n = experts_test_override(experts_per_word(o.experts, vram_all, l.k_exp, integrated, multi_rdna4, defaults_026()), l.k_exp);
                    experts_used = n;
                    if (n < l.k_exp)
                        std::fprintf(stderr, "ds4: experts per word: %d (%s; full quality: --experts %d)\n", n,
                                     o.experts >= 1 ? "as asked" : multi_rdna4 ? "faster mode: the cards hold most of the experts" : "faster mode", l.k_exp);
                    else if (o.experts >= 1)
                        std::fprintf(stderr, "ds4: experts per word: %d (full quality)\n", n);
                }
                l.k_exp = std::min(l.k_exp, experts_used);
            }
            l.ratio = g.ratios[(size_t) il];
            if (l.mtp) {   // window attention only: no compressor, indexer or Engram
                if (l.ratio != 0 || l.n_exp <= 0 || l.k_exp <= 0 || l.k_exp > kPicks) {
                    err = l.name + ": a DSpark block of compress ratio " + std::to_string(l.ratio) + ", " +
                          std::to_string(l.n_exp) + " experts / " + std::to_string(l.k_exp) + " is not covered";
                    return false;
                }
                if (!expert_layout(l, err)) return false;
                continue;
            }
            l.kv_src = std::find(g.kv_src.begin(), g.kv_src.end(), il) != g.kv_src.end();
            l.ix_src = std::find(g.ix_src.begin(), g.ix_src.end(), il) != g.ix_src.end();
            l.owns_k = l.kv_src;
            l.cand_src = il == g.cand_src;
            l.uses_cand = g.cand_src >= 0 && g.cand_src < il && l.ix_src;
            if (l.kv_src) {
                Src s;
                s.layer = il;
                s.ratio = l.ratio;
                s.cap = (o.max_context + l.ratio - 1) / l.ratio + 1;
                srcs.push_back(s);
                last_src = (int) srcs.size() - 1;
            }
            if (l.ratio > 0) {
                if (last_src < 0 || srcs[(size_t) last_src].ratio != l.ratio) {
                    err = "layer " + std::to_string(il) + ": compress ratio " + std::to_string(l.ratio) +
                          " without a KV source of that ratio before it";
                    return false;
                }
                l.src = last_src;
                l.ik_src = last_src;
            }
            auto eg = std::find(g.eg_layers.begin(), g.eg_layers.end(), il);
            if (eg != g.eg_layers.end()) l.eg = (int) (eg - g.eg_layers.begin());
            if (!expert_layout(l, err)) return false;
        }

        // A layer whose experts the chunk path's tile GEMM cannot take (IQ1_M on Metal today) would be streamed to the
        // GPU for every prompt and stop in "kernel launch with no Metal dispatch".  Prompts then run in windows of 16,
        // which is slower but correct; say so instead of failing at the first prompt.
        {
            bool chunk_unsupported = false;
            const char* why = "";
            for (const Layer& l : L) {
                for (int r = 0; r < 3; ++r)
                    if (!gg::type_on_chunk(gg::expert_type(l.lay, r))) { chunk_unsupported = true; why = gg::type_name(gg::expert_type(l.lay, r)); break; }
                if (chunk_unsupported) break;
            }
            if (chunk > 0 && chunk_unsupported) {
                chunk = 0;
                std::fprintf(stderr,
                             "ds4: the prompt chunk path has no GPU kernel for %s: prompts run in windows of %d instead "
                             "of chunks - slower prompts, and the only correct path on this build\n",
                             why, kWin);
            }
        }

        // the split: each layer's dense weights + its experts, the head on the last GPU
        for (Layer& l : L) {
            const std::string& P = l.name;
            size_t b = 0;
            if (l.mtp && l.il == g.nl) b += mat_bytes("mtp.0.main_proj");
            for (const char* m : {"attn.wq_a", "attn.wq_b", "attn.wkv", "attn.wo_b", "ffn.shared_experts.w1",
                                  "ffn.shared_experts.w2", "ffn.shared_experts.w3", "attn.compressor.wkv",
                                  "attn.compressor.wgate", "attn.indexer.wq_b", "attn.indexer.wk", "engram.wkv"})
                b += mat_bytes(P + m);
            for (int gi = 0; gi < g.o_groups; ++gi) b += mat_bytes(P + "attn.wo_a.slice." + std::to_string(gi));
            b += tensor_bytes(P + "hc_attn_fn") + tensor_bytes(P + "hc_ffn_fn") + tensor_bytes(P + "ffn.gate.weight");
            b += (size_t) g.win * win_rb() + (2u << 20);
            l.dense_bytes = b;
        }
        const size_t head_b = mat_bytes("head") + (size_t) g.vocab * 4 + (16u << 20);
        const size_t per_dev_fixed = (size_t) o.reserve_mib << 20;
        const size_t kv_per_src_dev = 0;   // counted after the split
        (void) kv_per_src_dev;
        std::vector<double> avail(groups.size(), 0.0);
        double avail_sum = 0;
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            for (int m : groups[gi].mem)
                avail[gi] += std::max(0.0, (double) devs[(size_t) m].free0 - (double) per_dev_fixed - 400.0 * (1 << 20));
            avail_sum += avail[gi];
        }
        double need_sum = (double) head_b;
        for (const Layer& l : L) need_sum += (double) l.dense_bytes + (double) l.blob * l.n_exp;
        {
            // contiguous layer ranges, each group's share of the total by its free memory
            size_t d = 0;
            double cum = 0, target = avail[0] / avail_sum * need_sum;
            std::vector<Layer*> order;   // the drafter's blocks first (the first GPU), then the trunk's layers
            for (Layer& l : L)
                if (l.mtp) order.push_back(&l);
            for (Layer& l : L)
                if (!l.mtp) order.push_back(&l);
            for (Layer* lp : order) {
                Layer& l = *lp;
                const double lb = (double) l.dense_bytes + (double) l.blob * l.n_exp;
                if (cum + lb / 2 > target && d + 1 < groups.size()) {
                    ++d;
                    target += avail[d] / avail_sum * need_sum;
                }
                l.grp = (int) d;
                cum += lb;
            }
            // with the chunked prompt path: the contiguous split that streams the least into its busiest member (its
            // VRAM short of its layers' experts, per member) - a chunk's groups run as a pipeline, its slowest stage
            // sets the pace; a token's decode passes every layer either way, the experts in VRAM the same in all
            if (chunk > 0 && groups.size() > 1 && groups.size() <= 6 && std::getenv("DS4_SPLIT") == nullptr) {
                const int G = (int) groups.size(), NL = g.nl;
                std::vector<double> cap(groups.size());
                for (int gi = 0; gi < G; ++gi) {
                    const int nm = (int) groups[(size_t) gi].mem.size();
                    double mn = 1e300;
                    for (int m : groups[(size_t) gi].mem)
                        mn = std::min(mn, std::max(0.0, (double) devs[(size_t) m].free0 - (double) per_dev_fixed -
                                                            400.0 * (1 << 20) - 1.1 * (1 << 30)));   // (the chunk's buffers)
                    cap[(size_t) gi] = mn * nm;
                }
                for (const Layer& l : L)
                    if (l.mtp) cap[0] -= (double) l.dense_bytes + (double) l.blob * l.n_exp;
                cap[(size_t) G - 1] -= (double) head_b;
                std::vector<double> pe(NL + 1, 0.0), pd(NL + 1, 0.0);   // prefix sums: experts, dense
                for (int il = 0; il < NL; ++il) {
                    pe[(size_t) il + 1] = pe[(size_t) il] + (double) L[(size_t) il].blob * L[(size_t) il].n_exp;
                    pd[(size_t) il + 1] = pd[(size_t) il] + (double) L[(size_t) il].dense_bytes;
                }
                auto cost = [&](int gi, int a, int b) {   // per-member streaming of layers [a, b) on group gi
                    const int nm = (int) groups[(size_t) gi].mem.size();
                    const double dense = (pd[(size_t) b] - pd[(size_t) a]) * (nm > 1 ? 1.3 : 1.0);
                    return std::max(0.0, pe[(size_t) b] - pe[(size_t) a] - (cap[(size_t) gi] - dense)) / nm;
                };
                // best[gi][b]: the least max cost of layers [0, b) over groups 0..gi (each at least one layer)
                std::vector<std::vector<double>> best((size_t) G, std::vector<double>((size_t) NL + 1, 1e300));
                std::vector<std::vector<int>> cut((size_t) G, std::vector<int>((size_t) NL + 1, 0));
                for (int b = 1; b <= NL; ++b) best[0][(size_t) b] = cost(0, 0, b);
                for (int gi = 1; gi < G; ++gi)
                    for (int b = gi + 1; b <= NL; ++b)
                        for (int a = gi; a < b; ++a) {
                            const double v = std::max(best[(size_t) gi - 1][(size_t) a], cost(gi, a, b));
                            if (v < best[(size_t) gi][(size_t) b]) {
                                best[(size_t) gi][(size_t) b] = v;
                                cut[(size_t) gi][(size_t) b] = a;
                            }
                        }
                int b = NL;
                for (int gi = G - 1; gi >= 0; --gi) {
                    const int a = gi > 0 ? cut[(size_t) gi][(size_t) b] : 0;
                    for (int il = a; il < b; ++il) L[(size_t) il].grp = gi;
                    b = a;
                }
            }
            // DS4_SPLIT=a,b,..: the trunk layers each group takes (the drafter stays with the first)
            if (const char* sp = std::getenv("DS4_SPLIT")) {
                std::vector<int> n;
                for (const char* q = sp; *q;) {
                    n.push_back(std::atoi(q));
                    while (*q && *q != ',') ++q;
                    if (*q == ',') ++q;
                }
                int il = 0;
                for (size_t gi = 0; gi < n.size() && gi < groups.size(); ++gi)
                    for (int j = 0; j < n[gi] && il < g.nl; ++j) L[(size_t) il++].grp = (int) gi;
                for (; il < g.nl; ++il) L[(size_t) il].grp = (int) groups.size() - 1;
            }
            for (Layer& l : L) {
                l.dev = groups[(size_t) l.grp].mem[0];
                l.nm = l.mtp ? 1 : (int) groups[(size_t) l.grp].mem.size();   // (the drafter's blocks: on the lead alone)
            }
            head_dev = L[(size_t) g.nl - 1].dev;
            d_dev = g.n_mtp > 0 ? L[(size_t) g.nl].dev : 0;
        }
        // the groups' members: copies of each layer's device state, a member's part of an expert
        for (Layer& l : L) {
            l.ff0 = 0;
            l.ffn = g.ff;
            l.ah0 = l.og0 = 0;
            l.ahn = g.heads;
            l.ogn = g.o_groups;
            if (l.nm == 1) continue;
            const int na = head_members(l.nm);
            if (g.heads % na != 0 || g.o_groups % na != 0 || g.ff % 128 != 0 || g.ff / 128 < l.nm) {
                err = "tensor parallel " + std::to_string(l.nm) + ": the heads, output groups or FFN do not split";
                return false;
            }
            for (int m = 1; m < l.nm; ++m) {
                Layer c = l;
                c.mates.clear();
                c.mi = m;
                c.dev = groups[(size_t) l.grp].mem[(size_t) m];
                l.mates.push_back(std::move(c));
            }
            // each member's FFN columns and its part of an expert's layout: an EXL3 expert's in whole 128-blocks, as even
            // as they go (split128, the odd blocks going round the members layer by layer); a GGUF's in even shares (its
            // groups are only as wide as its experts' blocks split evenly: mx_blob_to_half's n_ff / nm)
            const bool gguf_x = l.lay.fmt == gg::kFmtMXFP4;
            for (int m = 0; m < l.nm; ++m) {
                Layer& x = member(l, m);
                const int ha = m - (l.nm - na);   // (its place among the members with heads)
                x.ahn = ha < 0 ? 0 : g.heads / na;
                x.ah0 = ha < 0 ? 0 : ha * x.ahn;
                x.ogn = ha < 0 ? 0 : g.o_groups / na;
                x.og0 = ha < 0 ? 0 : ha * x.ogn;
                if (gguf_x) {
                    x.ffn = g.ff / l.nm;
                    x.ff0 = m * x.ffn;
                } else
                    split128(g.ff, l.nm, m, x.ff0, x.ffn, l.il % l.nm);   // (rot: the odd blocks go round the members)
                size_t off = 0;
                for (int r = 0; r < 3; ++r) {
                    const int k = r < 2 ? g.dim : x.ffn, n = r < 2 ? x.ffn : g.dim;
                    x.hlay.K[r] = l.lay.K[r];
                    x.hlay.trellis[r] = off;
                    if (gguf_x) {   // gate / up rows, down inputs: [n][k / block] blocks
                        const int ty = gg::expert_type(l.lay, r);
                        if (k % gg::type_block(ty) != 0) {
                            err = "tensor parallel " + std::to_string(l.nm) + ": the experts' " + gg::type_name(ty) +
                                  " blocks do not split";
                            return false;
                        }
                        x.hlay.suh[r] = x.hlay.svh[r] = off;
                        off += align256((size_t) n * gg::type_row_bytes(ty, k));
                        continue;
                    }
                    off += align256(x3::trellis_bytes(k, n, l.lay.K[r]));
                    x.hlay.suh[r] = off;
                    off += align256((size_t) k * 2);
                    x.hlay.svh[r] = off;
                    off += align256((size_t) n * 2);
                }
                x.hlay.cb = l.lay.cb;
                x.hlay.fmt = l.lay.fmt;
                x.hblob = off;
            }
        }
        // which devices hold each source's compressed KV / index keys
        for (Src& s : srcs) {
            s.ckv.assign(devs.size(), nullptr);
            s.ik.assign(devs.size(), nullptr);
        }
        for (const Layer& l0 : L)
            for (int m = 0; m < l0.nm; ++m) {
                const Layer& l = member(l0, m);
                if (l.src >= 0) {
                    srcs[(size_t) l.src].ckv[(size_t) l.dev] = (uint8_t*) 1;
                    if (l0.grp != L[(size_t) srcs[(size_t) l.src].layer].grp) srcs[(size_t) l.src].remote = true;
                }
                if (l.ix_src && l.ik_src >= 0) {
                    srcs[(size_t) l.ik_src].ik[(size_t) l.dev] = (uint8_t*) 1;
                    if (l0.grp != L[(size_t) srcs[(size_t) l.ik_src].layer].grp) srcs[(size_t) l.ik_src].remote = true;
                }
            }

        // per device: the scratch, the caches, the dense weights
        for (size_t di = 0; di < devs.size(); ++di) {
            Dev& d = devs[di];
            const int D = g.dim, H = g.hc;
            const size_t W = kWin, P = (size_t) kWin * kPicks, cap = (size_t) o.max_context + 64;
            bool ok = dalloc(d, d.h, W * H * D, err) && dalloc(d, d.h2, W * H * D, err) && dalloc(d, d.x, W * D, err) &&
                      dalloc(d, d.qr, W * g.q_lora, err) && dalloc(d, d.q, W * g.heads * g.hd, err) &&
                      dalloc(d, d.kvr, W * g.hd, err) && dalloc(d, d.ckr, W * g.hd, err) &&
                      dalloc(d, d.cgr, W * g.hd, err) && dalloc(d, d.latent, W * g.hd, err) &&
                      dalloc(d, d.ikr, W * g.ix_hd, err) && dalloc(d, d.iq, W * g.ix_heads * g.ix_hd, err) &&
                      dalloc(d, d.iw, W * 64, err) && dalloc(d, d.scores, W * cap, err) &&
                      dalloc(d, d.bm, W * bm_stride(), err) && dalloc(d, d.o, W * g.heads * g.hd, err) &&
                      dalloc(d, d.oa, W * g.o_groups * g.o_lora, err) && dalloc(d, d.ao, W * D, err) &&
                      dalloc(d, d.mix, W * 32, err) && dalloc(d, d.a_pre, W * 8, err) && dalloc(d, d.a_post, W * 8, err) &&
                      dalloc(d, d.a_comb, W * 64, err) && dalloc(d, d.f_pre, W * 8, err) &&
                      dalloc(d, d.f_post, W * 8, err) && dalloc(d, d.f_comb, W * 64, err) && dalloc(d, d.pre, W * 8, err) &&
                      dalloc(d, d.glog, W * 1024, err) && dalloc(d, d.glog_a, 3 * W * 1024, err) &&
                      dalloc(d, d.rw, W * kPicks, err) &&
                      dalloc(d, d.ridx, W * kPicks, err) && dalloc(d, d.ridx_a, 2 * kPicks, err) && dalloc(d, d.rw_a, 2 * kPicks, err) &&
                      dalloc(d, d.moe_out, W * D, err) &&
                      dalloc(d, d.sg, W * g.ff, err) && dalloc(d, d.su, W * g.ff, err) && dalloc(d, d.sh, W * g.ff, err) &&
                      dalloc(d, d.sh_out, W * D, err) && dalloc(d, d.cpu_part, W * D, err) &&
                      dalloc(d, d.freqs_win, 64, err) && dalloc(d, d.freqs_comp, 64, err) &&
                      dalloc(d, d.topk, W * topk_stride(), err) && dalloc(d, d.cand, W * cand_stride(), err) &&
                      dalloc(d, d.tok, 16, err) && dalloc(d, d.emb_rows, W * D, err) &&
                      dalloc(d, d.ext, ((size_t) g.win + W) * g.hd, err) && dalloc(d, d.xe, P * D, err) &&
                      dalloc(d, d.xg, P * g.ff, err) && dalloc(d, d.xu, P * g.ff, err) && dalloc(d, d.xhh, P * g.ff, err) &&
                      dalloc(d, d.ed, P * D, err) && dalloc(d, d.plan_ptr, P, err);
        if (ok && ds4_dbg("DS4_DBG_DEVH"))
            std::fprintf(stderr, "DBG devh: id=%d h=%p h2=%p\n", d.id, (void*) d.h, (void*) d.h2);
            if (!ok) return false;
            d.attn_scr.max_t = kAttnScratchT;
            d.attn_scr.cap = (int) topk_stride();
            if (!dalloc(d, d.attn_scr.rows, (size_t) kAttnScratchT * topk_stride() * g.hd, err)) return false;
            if (!g.eg_layers.empty()) {
                const int cols = (pk.eg_ngram - 1) * pk.eg_heads;
                ok = dalloc(d, d.eg_rows, W * cols * (pk.eg_hd + pk.eg_hd / 32), err) &&
                     dalloc(d, d.eg_x, W * cols * pk.eg_hd, err) && dalloc(d, d.eg_kv, W * (g.hc + 1) * D, err);
                if (!ok) return false;
            }
            if ((int) di == head_dev && !dalloc(d, d.logits, (size_t) kWin * g.vocab, err)) return false;
            if (!halloc(d.bounce, bounce_bytes(), err)) return false;
            if (!dalloc(d, d.xcnt, 4, err) || !dalloc(d, d.hccnt, kWin, err) || !hmap(d.hand, bounce_bytes(), err) || !hmap(d.hand_flag, 32, err) ||
                !dalloc(d, d.grp_ptr, P, err) || !dalloc(d, d.grp_start, P + 1, err) || !dalloc(d, d.grp_ent, P, err) ||
                !dalloc(d, d.n_groups, 4, err))
                return false;
            if (g.n_mtp > 0 && !dalloc(d, d.tap, (size_t) tap_cap * D, err)) return false;
            if (g.n_mtp > 0 && (int) di == head_dev &&
                (!dalloc(d, d_confv, kWin, err) || !dalloc(d, d_ints, 64, err) || !dalloc(d, d_specq, kWin, err)))
                return false;
            CK(cudaEventCreateWithFlags(&d.ev_out, cudaEventDisableTiming));
            cudaSetDevice(d.id);
            CK(cudaMemcpy(d.freqs_win, freqs_win.data(), freqs_win.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d.freqs_comp, freqs_comp.data(), freqs_comp.size() * 4, cudaMemcpyHostToDevice));
            for (Src& s : srcs) {
                if (s.h_ckv == nullptr) {   // (its events belong to the source layer's device: it records them)
                    if (!halloc(s.h_ckv, (size_t) kWin * ckv_rb(), err) || !halloc(s.h_ik, (size_t) kWin * ik_rb(), err))
                        return false;
                    CK(cudaSetDevice(devs[(size_t) L[(size_t) s.layer].dev].id));
                    CK(cudaEventCreateWithFlags(&s.ev_ckv, cudaEventDisableTiming));
                    CK(cudaEventCreateWithFlags(&s.ev_ik, cudaEventDisableTiming));
                    CK(cudaSetDevice(d.id));
                }
                if (kv_host < 0) {
                    const char* v = std::getenv("STRATA_KV_HOST");
                    kv_host = v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : (o.max_context > 131072 ? 1 : 0);
                }
                if (s.ckv[di] != nullptr) {
                    if (kv_host == 1) {
                        if (!hmap(s.ckv[di], (size_t) s.cap * ckv_rb(), err)) return false;
                        kv_host_bytes += (size_t) s.cap * ckv_rb();
                    } else if (!dalloc(d, s.ckv[di], (size_t) s.cap * ckv_rb(), err, &d.caches)) {
                        return false;
                    }
                }
                if (s.ik[di] != nullptr && !dalloc(d, s.ik[di], (size_t) s.cap * ik_rb(), err, &d.caches))
                    return false;
            }
        }
        if (kv_host_bytes > 0)
            std::fprintf(stderr, "ds4: K/V streaming: the compressed K/V rows in RAM (%.2f GB, read over PCIe; the index keys stay on the card)\n",
                         kv_host_bytes / 1e9);
        for (Src& sr : srcs) {
            if (sr.remote && (!hmap(sr.x_stage, x_cap() * (ckv_rb() + ik_rb()), err) || !hmap(sr.x_flag, 32, err)))
                return false;
            if (sr.remote && chunk > 0 &&
                (!hmap(sr.x_stage1, x_cap() * (ckv_rb() + ik_rb()), err) || !hmap(sr.x_flag1, 32, err) ||
                 !hmap(sr.x_ack, (size_t) 2 * devs.size() * 32, err)))
                return false;
            const int sg = L[(size_t) sr.layer].grp;
            for (size_t di = 0; di < devs.size(); ++di)
                if ((sr.ckv[di] != nullptr || sr.ik[di] != nullptr) && devs[di].grp != sg) sr.readers.push_back((int) di);
        }
        for (Group& G : groups) {
            G.ar.nm = (int) G.mem.size();
            G.ar.slots = 4;
            G.ar.stride = (size_t) kWin * g.dim;
            if (G.ar.nm > 1 && (!hmap(G.ar.data, (size_t) G.ar.nm * G.ar.slots * G.ar.stride, err) ||
                                !hmap(G.ar.flags, (size_t) G.ar.nm * G.ar.slots * 32, err)))
                return false;
            // three members or more: the reduce-scatter's sums and its per-block flags (allreduce)
            if (G.ar.nm > 2 && (!hmap(G.ar.sums, (size_t) G.ar.slots * G.ar.stride, err) ||
                                !hmap(G.ar.bflags, (size_t) 2 * G.ar.nm * G.ar.slots * kArBlocks * 8, err)))
                return false;
            if (G.ar.nm > 1 && &G == &groups[(size_t) devs[(size_t) head_dev].grp] &&
                (!hmap(G.lg_stage, (size_t) 2 * (G.ar.nm - 1) * kWin * ((g.vocab / 128 + G.ar.nm - 1) / G.ar.nm * 128), err) ||
                 !hmap(G.lg_flag, (size_t) 2 * (G.ar.nm - 1) * 32, err) || !hmap(G.lg_ack, (size_t) 2 * 32, err)))
                return false;
            G.arb = G.ar;   // (a chunk's: two slots of chunk rows)
            G.arb.slots = 2;
            G.arb.stride = (size_t) chunk * g.dim;
            if (chunk > 0 && G.arb.nm > 1 && (!hmap(G.arb.data, (size_t) G.arb.nm * G.arb.slots * G.arb.stride, err) ||
                                              !hmap(G.arb.flags, (size_t) G.arb.nm * G.arb.slots * 32, err)))
                return false;
            if (chunk > 0 && G.arb.nm > 2 &&
                (!hmap(G.arb.sums, (size_t) G.arb.slots * G.arb.stride, err) ||
                 !hmap(G.arb.bflags, (size_t) 2 * G.arb.nm * G.arb.slots * kArBlocks * 8, err)))
                return false;
        }
        if (g.n_mtp > 0) {
            if (!halloc(h_taps, (size_t) tap_cap * g.d_targets.size() * g.dim, err)) return false;
            CK(cudaSetDevice(devs[(size_t) d_dev].id));
            CK(cudaEventCreateWithFlags(&ev_seed, cudaEventDisableTiming));
            CK(cudaEventRecord(ev_seed, devs[(size_t) d_dev].st));
        }
        // the dense weights, each device's layers by a thread of its own
        {
            std::vector<std::string> errs(devs.size());
            std::vector<std::thread> th;
            for (size_t di = 0; di < devs.size(); ++di)
                th.emplace_back([this, di, &errs] {
                    std::string e;
                    if (!load_dense((int) di, e)) errs[di] = e;
                });
            for (auto& t : th) t.join();
            for (auto& e : errs)
                if (!e.empty()) {
                    err = e;
                    return false;
                }
        }
        if (o.verbose)
            std::fprintf(stderr, "ds4: dense weights loaded in %.1f s\n", (now_ms() - t0) / 1000.0);
        // the markov steps over a head group of two or more (DS4_MK_SPLIT=0: the lead's whole rows, as before): E
        // host-mapped, the steps' slots
        // (only where every member holds its rows of the markov head: a type load_dense does not take keeps the lead's)
        bool mk_rows = g.n_mtp > 0 && head_nm() > 1;
        for (int m : groups[(size_t) devs[(size_t) head_dev].grp].mem) mk_rows = mk_rows && devs[(size_t) m].mk_share != nullptr;
        if (mk_rows && !(std::getenv("DS4_MK_SPLIT") != nullptr && std::atoi(std::getenv("DS4_MK_SPLIT")) == 0)) {
            const Tensor* te = pk.get("mtp." + std::to_string(g.n_mtp - 1) + ".markov_head.embed.weight");
            if (te == nullptr || te->dtype != "BF16" || te->bytes != (uint64_t) g.vocab * g.d_rank * 2) {
                err = "the markov embed: not a BF16 [vocab][rank] table";
                return false;
            }
            if (!hmap(h_mk_embed, (size_t) g.vocab * g.d_rank, err) || !pk.read(*te, h_mk_embed) ||
                !hmap(mk_slots, (size_t) kWin * head_nm() * 4, err)) {
                if (err.empty()) err = "the markov embed: read failed";
                return false;
            }
            devs[(size_t) head_dev].mk_ints = d_ints;   // (the lead's drafted tokens: where the confidence head reads them)
            mk_split = true;
        }

        // the embedding table, pinned on the host
        {
            const Tensor* t = pk.get("embed.weight");
            const size_t nv = (size_t) g.vocab * g.dim;
            const bool q8 = t != nullptr && t->dtype == "Q8_0" && t->bytes == nv / 32 * gg::kQ8Bytes;
            // other block types (a GGUF whose dense tensors are Q4_K / Q5_K / Q6_K: the IST-DAS sets' Q5_K embed.weight):
            // each row through ggml's to_float, to the same BF16 the host table holds
            const int ety = t != nullptr ? gg_type_of(t->dtype) : -1;
            const size_t erb = ety > 0 ? gg::type_row_bytes(ety, g.dim) : 0;
            const bool qrow = t != nullptr && !(t->dtype == "BF16") && erb > 0 && t->bytes == (size_t) g.vocab * erb;
            if (t == nullptr || (!q8 && !qrow && (t->dtype != "BF16" || t->bytes != nv * 2))) {
                err = "embed.weight: not a BF16 (or Q8_0 / a ggml block type) [vocab][dim] table";
                return false;
            }
            if (!halloc(embed_pinned, nv, err)) return false;
            if (qrow) {   // (ggml's decode of each row, rounded to BF16 as the Q8_0 path rounds)
                std::vector<uint8_t> row(erb);
                for (size_t r = 0; r < (size_t) g.vocab; ++r) {
                    if (!pk.read_at(t->file, t->off + r * erb, erb, row.data())) {
                        err = "embed.weight: read failed";
                        return false;
                    }
                    if (!gg::gg_row_to_bf16(ety, row.data(), g.dim, embed_pinned + r * g.dim)) {
                        err = "embed.weight: ggml has no decode for " + t->dtype;
                        return false;
                    }
                }
            } else if (q8) {   // (a GGUF's: each value rounded to BF16, a row at a time)
                std::vector<uint8_t> row((size_t) g.dim / 32 * gg::kQ8Bytes);
                for (size_t r = 0; r < (size_t) g.vocab; ++r) {
                    if (!pk.read_at(t->file, t->off + r * row.size(), row.size(), row.data())) {
                        err = "embed.weight: read failed";
                        return false;
                    }
                    const std::vector<float> v = q8_values(row.data(), (size_t) g.dim);
                    for (size_t c = 0; c < (size_t) g.dim; ++c) {
                        uint32_t u;
                        std::memcpy(&u, &v[c], 4);
                        u += 0x7fffu + ((u >> 16) & 1u);   // round to nearest even
                        embed_pinned[r * g.dim + c] = (uint16_t) (u >> 16);
                    }
                }
            } else if (!pk.read(*t, embed_pinned)) {
                err = "embed.weight: read failed";
                return false;
            }
            if (ds4_dbg("DS4_DBG_EMB")) std::fprintf(stderr,
                    "DBG emb pinned: %04x %04x %04x %04x  (row1: %04x %04x)\n",
                    (unsigned) embed_pinned[0], (unsigned) embed_pinned[1],
                    (unsigned) embed_pinned[2], (unsigned) embed_pinned[3],
                    (unsigned) embed_pinned[(size_t) g.dim], (unsigned) embed_pinned[(size_t) g.dim + 1]);

        }
        // the host side of the CPU lane and the Engram rows
        const int cols = (pk.eg_ngram - 1) * pk.eg_heads;
        if (!halloc(h_x, (size_t) kWin * g.dim, err) || !halloc(h_w, (size_t) kWin * kPicks, err) ||
            !halloc(h_part, (size_t) kWin * g.dim, err) || !halloc(h_idx, (size_t) kWin * kPicks, err) || !halloc(h_idx_a, (size_t) 2 * kPicks, err) ||
            !halloc(h_emb, (size_t) std::max(kWin, chunk) * g.dim, err) ||
            !halloc(h_eg, (size_t) std::max(1, pk.eg_layers) * eg_cap * cols * (pk.eg_hd + pk.eg_hd / 32) + 64, err))
            return false;
        if (pk.eg_layers > 0) {
            // the Engram rows' reader: threads enough to keep an SSD's queue busy (reads from the page cache need few);
            // the row cache a small share of the RAM free (DS4_ENGRAM_CACHE_MB: its size, 0 off; DS4_ENGRAM_THREADS)
            const size_t row = (size_t) pk.eg_hd + pk.eg_hd / 32;
#if defined(_WIN32)
            // (Windows: each thread's ReadFile is synchronous, so the threads are the queue depth - Project Maya: a 28K-token
            //  prompt in one chunk, 10 threads 17.1 s, 64 13.4 s on a 20-core PC.  Here (6 cores, shipped profile) 64 readers
            //  gave +4.5% on a 4K prompt but no decode gain in every pair: DS4_ENGRAM_THREADS=64 turns them on)
#endif
            const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
            int nth = (int) std::min(16u, std::max(4u, hw / 2));
#if defined(STRATA_METAL)
            // A Mac reads the Engram rows with two threads: with more, a decode of the same prompt gave slightly different words run to run
            // (3 to 9 runs of 16 differed from the serial reference, against none of 24 with one or two threads; the cause is not found yet).  DS4_ENGRAM_THREADS=N sets another number.
            nth = 2;
            if (std::getenv("DS4_ENGRAM_THREADS") == nullptr) std::fprintf(stderr, "ds4: Engram rows are read with 2 threads (DS4_ENGRAM_THREADS=N sets another number)\n");
#endif
            if (const char* e = std::getenv("DS4_ENGRAM_THREADS")) nth = std::max(1, std::atoi(e));
            const uint64_t avail = ram_avail();
            uint64_t mb = avail == ~uint64_t{0} ? 64 : std::min<uint64_t>(256, std::max<uint64_t>(16, (avail >> 20) / 64));
            if (const char* e = std::getenv("DS4_ENGRAM_CACHE_MB")) mb = std::strtoull(e, nullptr, 10);
            eg_cache.init((size_t) ((mb << 20) / row), row);
            std::vector<std::string> paths;
            for (const std::string& fn : pk.files) paths.push_back(pk.model_dir + "/" + fn);
            // Windows: the Engram tables' files that hold nothing else are unmapped and read unbuffered - an SSD's
            // queue kept by the reader threads instead of the page cache's (whose reads of one file from many threads
            // went ~255K rows a second here); unbuffered reads of a mapped file take a slow path, so only unmapped
            // ones (off by default: -8% on a 4K prompt here; DS4_EG_DIRECT=1 turns it on)
            std::vector<char> eg_direct(pk.files.size(), 0);
#if defined(_WIN32)
            if (pk.gguf && std::getenv("DS4_EG_DIRECT") != nullptr && std::atoi(std::getenv("DS4_EG_DIRECT")) != 0) {
                std::vector<char> eg_file(pk.files.size(), 0), other(pk.files.size(), 0);
                for (const auto& kt : pk.t)
                    if (kt.second.file >= 0 && (size_t) kt.second.file < pk.files.size())
                        (kt.first.find(".engram.embed.") != std::string::npos ? eg_file : other)[(size_t) kt.second.file] = 1;
                for (size_t i = 0; i < pk.files.size(); ++i)
                    if (eg_file[i] && !other[i]) {
                        if (i < pk.maps.size() && pk.maps[i].first != nullptr) {
                            os::unmap(pk.maps[i].first, pk.maps[i].second);
                            pk.maps[i] = {nullptr, 0};
                        }
                        eg_direct[i] = 1;
                        if (o.verbose) std::fprintf(stderr, "ds4: %s unmapped, its Engram rows read unbuffered\n",
                                                    pk.files[i].c_str());
                    }
            }
#endif
            eg_io.start(paths, nth, eg_direct);
            for (int li = 0; li < pk.eg_layers; ++li) {
                eg_win.emplace_back(new EgBatch());
                const std::string id = std::to_string(g.eg_layers[(size_t) li]);
                const Tensor* tw = pk.get("layers." + id + ".engram.embed.weight");
                // The row layout the reader and the dequant take.  A type not here (or no tensor at all) would be read
                // as some other format's bytes - the old code then read the scale tensor of a pack that has none and
                // crashed in eg_issue - so refuse the pack once, with the type's name, before any token is read.
                int fmt;
                if (tw == nullptr) {
                    std::fprintf(stderr, "ds4: Engram layer %s: engram.embed.weight is missing from the pack\n", id.c_str());
                    std::exit(2);
                } else if (tw->dtype == "MXFP8") {
                    fmt = 0;
                } else if (tw->dtype == "Q6_K") {
                    fmt = 1;
                } else if (tw->dtype == "IQ4_NL") {
                    fmt = 2;
                } else if (pk.get("layers." + id + ".engram.embed.scale") != nullptr) {
                    fmt = 3;   // (an old pack: FP8 codes in one tensor, their E8M0 scales in another)
                } else {
                    std::fprintf(stderr,
                                 "ds4: Engram layer %s: engram.embed.weight type %s is not one the Engram reader handles "
                                 "(MXFP8, Q6_K, IQ4_NL)\n",
                                 id.c_str(), tw->dtype.c_str());
                    std::exit(2);
                }
                if (fmt == 1 && pk.eg_hd % 256 != 0) {
                    err = "Engram layer " + id + ": Q6_K rows of " + std::to_string(pk.eg_hd) +
                          " values (not whole superblocks of 256)";
                    return false;
                }
                if (fmt == 2 && pk.eg_hd % 32 != 0) {
                    err = "Engram layer " + id + ": IQ4_NL rows of " + std::to_string(pk.eg_hd) +
                          " values (not whole blocks of 32)";
                    return false;
                }
                eg_fmt.push_back((uint8_t) fmt);
            }
            if (o.verbose)
                std::fprintf(stderr, "ds4: Engram rows read on %d threads, issued with the tokens, collected before "
                                     "their layer; row cache %llu MB (%zu rows)\n",
                             nth, (unsigned long long) mb, eg_cache.capacity());
        }
        prof.assign((size_t) (g.nl + g.n_mtp) * g.n_exp, 0u);
        if (!o.profile.empty()) {
            std::FILE* f = std::fopen(o.profile.c_str(), "rb");
            if (f != nullptr) {
                std::vector<uint32_t> p(prof.size());
                const size_t n = std::fread(p.data(), 4, p.size(), f);
                if (n == p.size() || n == (size_t) g.nl * g.n_exp) std::copy(p.begin(), p.begin() + (long) n, prof.begin());
                std::fclose(f);
            }
        }
        pl_setup(g.nl);   // DS4_PLACE_BY_MISS: the counters, and the weights the last run's file gives (off: nothing is touched)

        lend_check();   // (DS4_LEND=1: whether the chunk buffers can be one arena that holds experts between prompt passes)
        // the chunked prompt path's buffers (before the experts: they take what is left)
        if (chunk > 0) {
            // recommend, never force: a chunk the cards cannot hold in buffers is halved (down to 256 rows) and then the
            // prompt runs in windows of 16, said in one line - the load only fails for a reason that is not this
            std::vector<size_t> na0, sc0;
            for (Dev& d : devs) {
                na0.push_back(d.allocs.size());
                sc0.push_back(d.scratch);
            }
            const size_t nh = host_allocs.size();
            std::string aerr;
            while (chunk > 0 && !alloc_chunks(aerr)) {
                for (size_t di = 0; di < devs.size(); ++di) {
                    Dev& d = devs[di];
                    cudaSetDevice(d.id);
                    cudaDeviceSynchronize();
                    if (di < chunks.size() && chunks[di]) {
                        if (chunks[di]->blas) cublasDestroy(chunks[di]->blas);
                        if (chunks[di]->cs) cudaStreamDestroy(chunks[di]->cs);
                    }
                    while (d.allocs.size() > na0[di]) {
                        cudaFree(d.allocs.back());
                        d.allocs.pop_back();
                    }
                    d.scratch = sc0[di];
                }
                while (host_allocs.size() > nh) {
                    cudaFreeHost(host_allocs.back());
                    host_allocs.pop_back();
                }
                chunks.clear();
                lend_base = nullptr;   // (DS4_LEND: the arena was in the allocs freed above)
                lend_bytes = lend_off = 0;
                if (slab_auto_grew_) {   // the automatic slab did not fit: the 0.2.6 slab first, the chunk only if that does not fit either
                    slab_auto_grew_ = false;
                    slab_force_base_ = true;
                    std::fprintf(stderr, "ds4: the automatic attention slab did not fit (%s): trying the 256-row slab\n", aerr.c_str());
                    aerr.clear();
                    continue;
                }
                const int was = chunk;
                chunk = chunk > 512 ? chunk / 2 / 16 * 16 : 0;
                if (chunk > 0) {
                    eg_cap = (size_t) chunk;
                    std::fprintf(stderr, "ds4: the prompt path's buffers for chunks of %d rows did not fit (%s): trying %d\n",
                                 was, aerr.c_str(), chunk);
                } else {
                    prompt_par = false;
                    eg_cap = (size_t) kWin;
                    tap_cap = kWin;
                    std::fprintf(stderr, "ds4: the prompt path's buffers did not fit (%s): prompts run in windows of %d "
                                         "tokens (slower on long prompts; more free GPU memory or a lower --reserve-mib "
                                         "brings the chunks back)\n", aerr.c_str(), kWin);
                }
                aerr.clear();
            }
            if (chunk > 0 && aerr.empty()) err.clear();
            if (chunk <= 0) lend_on = false;   // (DS4_LEND: no chunk buffers, nothing to lend from)
        }
        // the CPU lane's experts read in place (decided above): how much of them the load reads ahead, from what VRAM
        // now leaves over
        if (file_experts) {
            double room = 0, all = 0;   // the VRAM place_experts will find for experts; every expert's bytes
            for (Dev& d : devs) {
                cudaSetDevice(d.id);
                size_t fr = 0, tot = 0;
                CK(cudaMemGetInfo(&fr, &tot));
                fr = uma_free(d.id, fr);
                room += std::max(0.0, (double) fr - (double) ((size_t) o.reserve_mib << 20)) * o.vram_experts;
            }
            for (const Layer& l : L) all += (double) l.blob * l.n_exp;
            const double need = std::max(0.0, all - room);
            const uint64_t avail = ram_avail();
            warm_bytes = avail > kRamMargin ? std::min<uint64_t>(avail - kRamMargin, (uint64_t) need) : 0;
            if (avail == ~uint64_t{0}) warm_bytes = (uint64_t) need;
            if (store_gb() > 0) warm_bytes = 0;   // (the store is the RAM tier: nothing to warm in the OS cache)
            std::fprintf(stderr,
                         "ds4: the experts VRAM leaves over (~%.1f GB) are read in place from the model's files%s "
                         "(%.1f GB of RAM free to keep them: the most-routed %.1f GB read ahead; prompts in chunks of %d)\n",
                         need / 1e9, o.mmap_experts > 0 ? " (--mmap-experts on)"
                                     : pk.gguf ? " (--mmap-experts off copies them into RAM)" : ", not copied into RAM",
                         avail == ~uint64_t{0} ? 0.0 : avail / 1e9, warm_bytes / 1e9, chunk);
        }
        // the CPU lane: one pool of workers per NUMA node, each expert split in NH column parts (part X on node X); in
        // place, one part (the files' layout) and one pool over every node's cores (the pages lie where the cache put them)
        cores = node_cores();
        NH = file_experts ? 1 : (int) std::min<size_t>(2, cores.size());
        if (NH > 1 && ((g.ff / NH) % 128 != 0 || (g.dim / NH) % 128 != 0)) NH = 1;
        if (!pk.gguf) make_pools();   // (a GGUF's after its experts: copy_experts decides NH)
        {
            const size_t E = (size_t) g.dim, FF = (size_t) g.ff, GQ = E / 256, DQ = FF / 128, S = kSlots;
            c_xh.resize((size_t) NH * S * 2 * E);
            c_xsb.resize((size_t) NH * S * 2 * (E / 128));
            c_acc.resize((size_t) NH * S * 2 * GQ * (FF / NH));
            c_xhd.resize(S * FF);
            c_xsd.resize(S * (FF / 128));
            c_accd.resize((size_t) NH * S * DQ * (E / NH));
            c_yd.resize(S * E);
        }
        // the experts: VRAM slots in what each device has left, the rest on the host
        if (!place_experts(err)) return false;
        card_init();   // (the resident experts: card_n's start; the ring's and DS4_LEND's changes follow)
        if (!load_experts(err)) return false;
        if (pk.gguf) make_pools();
        if (chunk > 0) {
            // the CPU lane's parts pinned (the chunks stream them to the GPUs by DMA), each layer's virtual slots
            const double tr = now_ms();
            for (auto& m : host_maps)
                if (cudaHostRegister(m.first, m.second, cudaHostRegisterPortable) != cudaSuccess) {
                    err = "pinning the CPU lane's experts (" + std::to_string(m.second >> 20) + " MiB) failed";
                    return false;
                }
            if (o.verbose) std::fprintf(stderr, "ds4: CPU lane's experts pinned in %.1f s\n", (now_ms() - tr) / 1000.0);
            if (file_experts) {   // in place: each device's staging for its ring, and its readers (DS4_READERS; default: the hardware threads, 8..32)
                size_t mr = 0;
                for (const Layer& l : L)
                    if (!l.mtp) {
                        for (uint64_t r : l.region_bytes) mr = std::max<size_t>(mr, r);
                        if (l.lay.fmt == gg::kFmtMXFP4) {   // (a GGUF's: read as its blob)
                            mr = std::max(mr, l.blob);
                            for (int r = 0; r < 3; ++r) flow_part[r] = std::max(flow_part[r], mx_part_bytes(l, r));
                        }
                    }
                const char* nr = std::getenv("DS4_READERS");
                // S5 (main 588c3ef61, prompt read concurrency): the default follows the machine - its hardware threads, kept within 8..32 (the old fixed 8 is
                // the floor; 8, 16 and 32 tested equal on a 12-thread box where the drive is the floor, so a bigger box is where more readers help); DS4_READERS sets it
                const int n_readers = std::max(1, nr != nullptr ? std::atoi(nr) : (int) std::min(32u, std::max(8u, std::thread::hardware_concurrency())));
                const bool flow_on = std::getenv("DS4_FLOW") == nullptr || std::atoi(std::getenv("DS4_FLOW")) != 0;
                // (a tensor-parallel group's members on the flow only with DS4_FLOW_TP=1 for now: each reads the
                // whole down of every expert it streams, 25 MB an expert for a pair, 18.8 alone - 3x V100, the
                // 17-token prompt from the page cache: 2.5-2.7 s on the flow, 1.3-1.6 s in the group's windows)
                const bool flow_tp = std::getenv("DS4_FLOW_TP") != nullptr && std::atoi(std::getenv("DS4_FLOW_TP")) != 0;
                for (size_t di = 0; di < chunks.size(); ++di) {
                    auto& cp = chunks[di];
                    if (cp == nullptr || cp->ring == nullptr) continue;
                    cp->stage_stride = (mr + 4095) & ~(size_t) 4095;
                    // the flow: every trunk layer of the device a GGUF's (alone or a tensor-parallel group's member)
                    bool fl = flow_on;
                    int n_exp_max = 0;
                    for (const Layer& l : L)
                        if (!l.mtp)
                            for (int m = 0; m < l.nm; ++m)
                                if (member(l, m).dev == (int) di) {
                                    // (a group's members: each its share of the down's blocks in every row)
                                    fl = fl && l.lay.fmt == gg::kFmtMXFP4 &&
                                         (l.nm == 1 || (flow_tp && (g.ff / l.nm) %
                                                        std::max(1, gg::type_block(gg::expert_type(l.lay, 2))) == 0));
                                    n_exp_max = std::max(n_exp_max, l.n_exp);
                                }
                    if (fl)   // (each part read unbuffered from its offset rounded down: a page more each)
                        cp->stage_stride = std::max(cp->stage_stride, flow_stride());
                    cp->S = cp->ring_n;
                    if (!halloc(cp->stage, (size_t) cp->S * cp->stage_stride, err)) return false;
                    cp->readers = std::make_unique<Pool>(n_readers - 1, std::vector<int>{}, 50);
                    if (!fl) continue;
                    cudaSetDevice(devs[di].id);
                    cp->flow = true;
#if defined(STRATA_METAL)
                    cp->direct = std::getenv("DS4_FLOW_DIRECT") == nullptr || std::atoi(std::getenv("DS4_FLOW_DIRECT")) != 0;
#endif
                    cp->dev = (int) di;
                    cp->io = std::make_unique<IoQueue>(n_readers);
                    cp->stage_item.assign((size_t) cp->S, -1);
                    cp->stage_ev.resize((size_t) cp->S);
                    cp->ring_fill.resize((size_t) cp->ring_n);
                    cp->ring_free.resize((size_t) cp->ring_n);
                    for (auto* v : {&cp->stage_ev, &cp->ring_fill, &cp->ring_free})
                        for (cudaEvent_t& e : *v) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
                    // (a region is written again only bc_n batches later - more than a layer's items, so after that
                    // layer's bounds wait, which every copy from it precedes)
                    cp->bc_n = n_exp_max + 2;
                    cp->bc_w = cp->ring_n + 1;
                    if (!halloc(cp->bc_pin, (size_t) cp->bc_n * cp->bc_w, err) ||
                        !dalloc(devs[di], cp->bc_dev, (size_t) cp->bc_n * cp->bc_w, err))
                        return false;
                }
                // every device with layers on the flow: a prompt reads only the experts it picks, once, so a short one
                // takes the chunked path too (one pass, where windows of 16 read the CPU lane's picks again for each
                // window, a page fault at a time) - DS4_CHUNK_MIN still overrides
                bool all_flow = true;
                for (const auto& cp : chunks) all_flow = all_flow && (cp == nullptr || cp->ring == nullptr || cp->flow);
                if (all_flow && std::getenv("DS4_CHUNK_MIN") == nullptr) chunk_min = kFlowChunkMin;
            }
            for (Layer& l : L) {
                if (l.mtp) continue;
                for (int m = 0; m < l.nm; ++m) {   // (each member its own: the flow's members decide them each)
                    Layer& x = member(l, m);
                    if (!halloc(x.vs_pin, (size_t) l.n_exp, err)) return false;
                    if (!dalloc(devs[(size_t) x.dev], x.vs_dev, (size_t) l.n_exp, err)) return false;
                }
            }
        }
        {
            void* m = nullptr;
            if (cudaHostAlloc(&m, sizeof(Req) * kRing, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                err = "host-mapped memory for the decode path's requests";
                return false;
            }
            host_allocs.push_back(m);
            reqs = (Req*) m;
            if (cudaHostAlloc(&m, sizeof(Resp) * kRing, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                err = "host-mapped memory for the decode path's answers";
                return false;
            }
            host_allocs.push_back(m);
            resps = (Resp*) m;
            std::memset((void*) reqs, 0, sizeof(Req) * kRing);
            std::memset((void*) resps, 0, sizeof(Resp) * kRing);
            for (auto& x : layer_of) x.store(-1);
            ahead_fl.assign(L.size() * 1024, 0);
            ahead_rank.assign(L.size() * 1024, 0);
            ahead_for.assign(L.size(), 0);
            const int core = !cores.empty() && !cores[0].empty() ? cores[0][0] : -1;
            service = std::thread([this, core] {
                if (core >= 0) pin_self(core);
                serve_lane();
            });
            if (ahead_mode > 0) pf_th = std::thread([this] { prefetch_loop(); });
            tl_writer.start();
        }
        if (o.expert_cache) {
            size_t maxb = 0;
            for (const Layer& l : L) maxb = std::max(maxb, l.blob);
            const int nt = std::max(1, std::min(c_inflight, std::getenv("DS4_CACHE_THREADS") ? std::atoi(std::getenv("DS4_CACHE_THREADS")) : 1));
            sw_bufs.resize((size_t) nt);
            for (SwapBufs& B : sw_bufs) {
                if (!halloc(B.a, maxb, err) || !halloc(B.b, maxb, err) || !halloc(B.h, maxb, err)) return false;
                for (Dev& d : devs) {
                    cudaSetDevice(d.id);
                    cudaStream_t cs = nullptr;
                    CK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
                    B.st.push_back(cs);
                }
            }
            for (SwapBufs& B : sw_bufs) cache_ths.emplace_back([this, &B] { cache_loop(B); });
        }
        for (Dev& d : devs) {
            cudaSetDevice(d.id);
            CK(cudaStreamSynchronize(d.st));
        }
        lend_init();   // (DS4_LEND: the arena's fill thread and its streams; the first fill is asked for once the warm-up is done)
        la_init();   // (STRATA_LA_LEARN: the learner, on the trunk's GPU; on unless STRATA_LA_LEARN=0)
        standin_init();
        layer_rule_init();   // (DS4_LAYER_*: after the stand-ins, whose floor and budget it refines)
        fuse_init();   // (S11 / S12: after the learner is known; one start line says which launch fusions are on)
        pf_init();     // (STRATA_PREFILL_STANDIN: after the stand-ins and the chunk buffers)
        mask_init();   // (DS4_MASK: after the placement, which says which experts are on the card; the profile is loaded by now)
        if (par || chunk > 0)   // (the windows' threads; the prompt path's, whatever mode the windows take)
            for (size_t di = 0; di < devs.size(); ++di) {
                workers.push_back(std::make_unique<Worker>());
                workers.back()->start();
            }
        calibrate_paths();
        ring_setup();      // (DS4_RING: its staging is page-locked before the store's arena is)
        init_store();      // (last: the store's arena is registered with the driver - page-locked memory the other pinned allocations must come before)
        ring_start();
        tail_read_init();  // (after the store: it turns the read-ahead off, this may turn the learned one back on)
        vram_reserve_learn();
        preload_store();
        if (o.verbose) std::fprintf(stderr, "ds4: loaded in %.1f s\n%s", (now_ms() - t0) / 1000.0, describe().c_str());
        if (chunk > 0) (void) pick_flow_min();   // (the startup line)
        reset();
        start_warm();
        return true;
    }


    // STRATA_LA_LEARN (ds4_lalearn.cuh): the learned look-ahead.  Unset: on (the pack's saved file is loaded when it exists, else the
    // learner learns from scratch); "0": off; any other value: on.  Its state lives on the trunk's GPU (all trunk layers on one device).
    // A saved file that does not fit this model is refused, and the learner starts new.
    void la_init() {
        const char* env = std::getenv("STRATA_LA_LEARN");
        la_path = o.pack + "/hotrod-predictor.bin";
        const bool saved = std::ifstream(la_path).good();
        if (env != nullptr && std::strcmp(env, "0") == 0) {
            std::fprintf(stderr, "ds4: look-ahead learner: off\n");
            return;
        }
        for (int il = 0; il < g.nl; ++il)
            if (L[(size_t) il].dev != L[0].dev || L[(size_t) il].gate_w == nullptr || L[(size_t) il].n_exp != g.n_exp) {
                std::fprintf(stderr, "ds4: look-ahead learner: off (the trunk is not on one GPU, or a layer has no router)\n");
                return;
            }
        cudaSetDevice(devs[(size_t) L[0].dev].id);
        // STRATA_LA_EXACT_W (Qwen's la_learn_alloc reads it the same way; 1: off): the loss weight of a true pick below the stand-in floor,
        // which is STRATA_ROUTE_RESIDENT_RANKS as standin_init reads it.  lo (3) is the learner's own scoring floor, unchanged.
        const char* ew = std::getenv("STRATA_LA_EXACT_W");
        float exact_w = ew != nullptr ? (float) std::atof(ew) : 4.0f;   // (default 4 since 7 Nov, as Qwen's; =1 the old loss)
        if (!(exact_w > 0.0f)) exact_w = 1.0f;
        const char* rr = std::getenv("STRATA_ROUTE_RESIDENT_RANKS");
        const int exact_floor = std::max(0, rr != nullptr ? (int) std::atof(rr) : 3);
        std::string msg;
        if (!la::alloc(g.nl, g.dim, g.n_exp, 3, exact_floor, exact_w, msg)) {
            std::fprintf(stderr, "ds4: look-ahead learner: off (%s)\n", msg.c_str());
            return;
        }
        std::vector<const unsigned long long*> tabs((size_t) g.nl);
        for (int il = 0; il < g.nl; ++il) tabs[(size_t) il] = L[(size_t) il].vram_tab;
        if (!la::set_resident_tables(tabs.data(), g.nl)) {
            la::release();
            std::fprintf(stderr, "ds4: look-ahead learner: off (the resident tables)\n");
            return;
        }
        std::string how = "new";
        if (saved) {
            std::string lm;
            if (la::load(la_path.c_str(), lm))
                how = "loaded " + la_path;
            else
                std::fprintf(stderr, "ds4: look-ahead learner: %s not loaded (%s)\n", la_path.c_str(), lm.c_str());
        }
        la_on = true;
        std::fprintf(stderr, "ds4: look-ahead learner: on (%s)\n", how.c_str());
    }
    // DS4_MASK's start: per trunk layer, the masked experts are the ones with the fewest picks in the profile (prof[il * n_exp + e], the
    // hit counts the engine keeps and saves: the profile file's uint32 counts, read at start; a layer with no counts at all is not masked).
    // The masks are one device block on the trunk's GPU (a single-GPU trunk only, as the stand-ins); the rule is route_mask_apply's.
    void mask_init() {
        // default since 7 Nov: unset -> learn when the stand-ins it learns from are on (STRATA_STANDIN); DS4_MASK=0 turns it off
        const char* on = std::getenv("DS4_MASK");
        if (on == nullptr) {
            const char* si = std::getenv("STRATA_STANDIN");
            if (si != nullptr && std::atoi(si) != 0) on = "learn";
        }
        const bool learn = on != nullptr && std::strcmp(on, "learn") == 0;   // (DS4_MASK=learn: the scores decide, see ml_*)
        // DS4_MASK_RESIDENT (opt-in, =1; unset or 0: the old rule, byte for byte). Only with the learner: the fixed-fraction mask keeps its
        // rule. Opt-in since 7 Nov: on Qwen's twin it cut SSD reads ~20% but not decode time, and with the mask floor at every rank its
        // MMLU-Pro reasoning ran longer (7 of 40 past 3000 tokens).
        const char* rs = std::getenv("DS4_MASK_RESIDENT");
        const bool resident_env = rs != nullptr && std::atoi(rs) != 0;
        const double p0 = learn ? kMlP0 : (on != nullptr ? std::atof(on) : 0.0);
        if (!(p0 > 0.0)) return;
        if (learn && (!fr_on || d_standin == nullptr)) {
            std::fprintf(stderr, "ds4: DS4_MASK=learn: off (it learns from the stand-ins' flip re-checks: STRATA_STANDIN on, the re-check on)\n");
            return;
        }
        const double p = std::min(0.95, p0);
        for (int il = 0; il < g.nl; ++il)
            if (L[(size_t) il].dev != L[0].dev || L[(size_t) il].nm != 1) {
                std::fprintf(stderr, "ds4: DS4_MASK: off (the trunk is not on one GPU)\n");
                return;
            }
        auto envf = [](const char* k, float d) { const char* v = std::getenv(k); return v != nullptr ? (float) std::atof(v) : d; };
        const int floor_r = std::max(0, (int) envf("STRATA_ROUTE_RESIDENT_RANKS", 3.0f));
        const float edge = std::max(0.0f, envf("STRATA_ROUTE_RESIDENT_EDGE", 1.0f));
        // DS4_MASK_FLOOR (testing): the mask's own floor. Unset or "standin": the stand-ins' floor (floor_r); "all": floor 0, masked picks move
        // at every rank; a plain number 0..kPicks is taken as the floor. The stand-ins' floor is not changed.
        int mask_fl = floor_r;
        std::string mask_fl_how = "the stand-ins'";
        if (const char* mf = std::getenv("DS4_MASK_FLOOR")) {
            if (std::strcmp(mf, "all") == 0) {
                mask_fl = 0;
                mask_fl_how = "all ranks (DS4_MASK_FLOOR=all)";
            } else if (std::strcmp(mf, "standin") != 0) {
                // a number only when every character is a digit (atoi reads "abc" as 0, which would move every rank)
                bool digits = mf[0] != '\0';
                for (const char* c = mf; *c != '\0'; ++c) digits = digits && *c >= '0' && *c <= '9';
                const int v = digits ? std::atoi(mf) : -1;
                if (v >= 0 && v <= kPicks) {
                    mask_fl = v;
                    mask_fl_how = "DS4_MASK_FLOOR=" + std::to_string(v);
                } else {
                    std::fprintf(stderr, "ds4: DS4_MASK_FLOOR=%s: not all, standin or 0..%d: the stand-ins' floor\n", mf, kPicks);
                }
            }
        }
        const int ne = g.n_exp;
        const int per = (int) std::floor(p * ne);
        const std::string pf = o.profile.empty() ? std::string("none") : o.profile;
        bool any = false;
        for (int il = 0; il < g.nl && !any; ++il)
            for (int e = 0; e < ne && !any; ++e) any = prof[(size_t) il * ne + e] != 0;
        if (!any) {
            std::fprintf(stderr, "ds4: DS4_MASK=%.2f: no profile counts (%s), no mask\n", p, pf.c_str());
            return;
        }
        std::vector<unsigned char> host((size_t) g.nl * ne, 0);
        mask_resident = learn && resident_env;
        if (mask_resident) {   // the cost counter first: ml_init's levels read the costs (none yet: none masked)
            const size_t cnt = (size_t) g.nl * (size_t) ne;
            cudaSetDevice(devs[(size_t) L[0].dev].id);
            if (cudaMalloc((void**) &d_mcost, sizeof(unsigned) * cnt) != cudaSuccess ||
                cudaMemset(d_mcost, 0, sizeof(unsigned) * cnt) != cudaSuccess) {
                (void) cudaGetLastError();
                if (d_mcost != nullptr) cudaFree(d_mcost);
                d_mcost = nullptr;
                mask_resident = false;
                std::fprintf(stderr, "ds4: DS4_MASK_RESIDENT: the old rule (no device memory for the cost counter)\n");
            }
        }
        mask_pool = mask_resident && std::getenv("DS4_MASK_POOL") != nullptr && std::atoi(std::getenv("DS4_MASK_POOL")) != 0;
        if (learn) {
            ml_init();   // the saved scores (or none) and the levels they give now; the profile's counts seed the candidates
            host = ml_lv;
        } else {
            for (int il = 0; il < g.nl; ++il) {
                const uint32_t* pr = prof.data() + (size_t) il * ne;
                uint64_t sum = 0;
                for (int e = 0; e < ne; ++e) sum += pr[e];
                if (sum == 0) continue;   // (no counts for this layer: nothing says which of its experts are unused)
                std::vector<int> order((size_t) ne);
                std::iota(order.begin(), order.end(), 0);
                std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return pr[a] < pr[b]; });   // fewest picks first
                for (int q = 0; q < per; ++q) host[(size_t) il * ne + (size_t) order[(size_t) q]] = 1;
            }
        }
        int masked = 0, on_card = 0, all_ranks = 0;
        for (int il = 0; il < g.nl; ++il)
            for (int e = 0; e < ne; ++e) {
                const unsigned char v = host[(size_t) il * ne + (size_t) e];
                if (v == 0) continue;
                ++masked;
                all_ranks += v == 2;
                on_card += L[(size_t) il].slot[(size_t) e] >= 0;
            }
        mask_host = host;   // (the Monitor's expert map shows the masked experts)
        ml_dev_lv = host;   // (what the device holds: the upload sends the rows that differ from it)
        cudaSetDevice(devs[(size_t) L[0].dev].id);
        unsigned char* dm = nullptr;
        unsigned long long* mv = nullptr;
        if (cudaMalloc(&dm, host.size()) != cudaSuccess ||
            cudaMemcpy(dm, host.data(), host.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMalloc(&mv, sizeof(unsigned long long)) != cudaSuccess ||
            cudaMemset(mv, 0, sizeof(unsigned long long)) != cudaSuccess) {
            (void) cudaGetLastError();
            if (dm != nullptr) cudaFree(dm);
            if (mv != nullptr) cudaFree(mv);
            std::fprintf(stderr, "ds4: DS4_MASK: off (no device memory)\n");
            return;
        }
        // DS4_MASK=learn's buffers: the first pass's logits of a re-checked token and its KL (the head's GPU), the token's list of replaced
        // picks (the trunk's GPU)
        float* l0 = nullptr;
        float* kl = nullptr;
        MaskEvs* mev = nullptr;
        if (learn) {
            cudaSetDevice(devs[(size_t) head_dev].id);
            if (cudaMalloc(&l0, sizeof(float) * (size_t) g.vocab) != cudaSuccess || cudaMalloc(&kl, sizeof(float)) != cudaSuccess) {
                (void) cudaGetLastError();
                if (l0 != nullptr) cudaFree(l0);
                cudaSetDevice(devs[(size_t) L[0].dev].id);
                cudaFree(dm);
                cudaFree(mv);
                std::fprintf(stderr, "ds4: DS4_MASK=learn: off (no device memory for the re-check's logits)\n");
                return;
            }
            cudaSetDevice(devs[(size_t) L[0].dev].id);
            if (cudaMalloc(&mev, sizeof(MaskEvs)) != cudaSuccess) {
                (void) cudaGetLastError();
                cudaFree(l0);
                cudaFree(kl);
                cudaFree(dm);
                cudaFree(mv);
                std::fprintf(stderr, "ds4: DS4_MASK=learn: off (no device memory for the replaced picks)\n");
                return;
            }
        }
        if (mask_resident) {   // DS4_MASK_RESIDENT: the control flag, host-mapped as Req is (the kernels read it; a failure: no control tokens)
            void* cm = nullptr;
            void* cd = nullptr;
            if (cudaHostAlloc(&cm, sizeof(int), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                cudaHostGetDevicePointer(&cd, cm, 0) == cudaSuccess) {
                *(int*) cm = 0;
                ml_ctrl_h = (int*) cm;
                ml_ctrl_d = (const int*) cd;
            } else {
                (void) cudaGetLastError();
                if (cm != nullptr) cudaFreeHost(cm);
                std::fprintf(stderr, "ds4: DS4_MASK_RESIDENT: no control tokens (no host-mapped memory for the flag)\n");
            }
        }
        d_mask = dm;
        d_mask_moved = mv;
        mask_p = learn ? mask_p : p;
        mask_floor = mask_fl;
        mask_gate = floor_r;   // (the stand-ins' own floor, whatever DS4_MASK_FLOOR says)
        mask_edge = edge;
        mask_first = std::getenv("DS4_MASK_FIRST") != nullptr && std::atoi(std::getenv("DS4_MASK_FIRST")) != 0;
        for (int il = 0; il < g.nl; ++il) L[(size_t) il].route_mask = dm + (size_t) il * ne;
        if (learn) {
            d_logit0 = l0;
            d_kl = kl;
            d_mev = mev;
            mask_learn_on = true;
            // (resident: the levels follow the live flip comparison only, no A/B mask test)
            if (!mask_resident) tune.mask_learn([this] { return mask_test_begin(); }, [this](const StandinTune::MaskEnd& r) { mask_test_end(r); });
        }
        char rk[160];
        if (mask_fl == 0)
            std::snprintf(rk, sizeof rk, "every rank may move");
        else if (edge > 0.0f)
            std::snprintf(rk, sizeof rk, "rank %d within %.2f logits", mask_fl - 1, (double) edge);
        else
            std::snprintf(rk, sizeof rk, "rank %d exact", mask_fl - 1);
        if (learn)
            std::fprintf(stderr,
                         "ds4: DS4_MASK=learn: p %.3f at the start (the scores move the masks every %d decode tokens; all ranks from %d exposures), "
                         "%s, from rank %d moved; mask floor: %s; %s; profile %s, %d masked (%d at all ranks), %d of them on the card\n",
                         mask_p, kMlMaskEvery, (int) kMlMinExpo, rk, mask_fl, mask_fl_how.c_str(),
                         mask_resident ? "resident swap, expensive experts, live" : "the old rule (DS4_MASK_RESIDENT=0)", pf.c_str(), masked,
                         all_ranks, on_card);
        else
            std::fprintf(stderr,
                         "ds4: DS4_MASK=%.2f: per layer the %d least-picked experts masked (ranks below %d exact, %s, from rank %d moved; "
                         "mask floor: %s; profile %s), %d of the %d masked on the card\n",
                         p, per, std::max(0, mask_fl - 1), rk, mask_fl, mask_fl_how.c_str(), pf.c_str(), on_card, masked);
    }
    // ---- DS4_MASK=learn (opt-in): the mask learns from the model's own divergence on the user's traffic. A flip re-check runs a fragile token
    // twice (the stand-ins, then exactly): KL(exact || stand-in run) over the vocab is RCO's objective on real traffic (ml_recheck). Each
    // replaced pick of the token (route_publish's list: the mask's moves and the stand-ins' swaps, with weight x gap) takes its share of that
    // divergence as harm; every replaced pick is exposure. A (layer, expert) harm rate = harm / exposure (both decayed). The masked experts
    // are the lowest-rate ones among the least-used (the profile seeds them), up to the share p; p follows the re-checks' agreement; an expert
    // with enough exposure and a rate under its layer's 10th percentile is masked at every rank (level 2). The table is in <pack>/mask-learn.bin.
    // (kMlPMax: no chosen ceiling - the re-checks' agreement decides how much is masked; 0.95 only keeps a layer more experts than a
    // token picks: 19 of 384 at k 5 - the user, 6 Nov: "the masking itself will decide")
    static constexpr double kMlP0 = 0.05, kMlPMax = 0.95;
    static constexpr int kMlMaskEvery = 256, kMlDecayEvery = 8192, kMlSampleEvery = 64, kMlSaveEvery = 4096;
    static constexpr double kMlMinAg = 32.0, kMlMinExpo = 256.0;
    static constexpr double kMlMinSide = 16.0, kMlPMin = 0.025;   // re-checks needed on each side of the comparison; the share's floor
    static constexpr int kMlMinPop = 8;
    static constexpr long long kMlControlEvery = 8;   // DS4_MASK_RESIDENT: one decode token in 8 runs with no mask move, so the re-checks have a "without" side
    static constexpr double kMtStepP = 0.025, kMtStepG = 0.1;   // a mask test's candidate: one step of the share p and of the level-2 fraction g
    std::string ml_path() const { return o.pack + "/mask-learn.bin"; }
    size_t ml_at(int il, int e) const { return (size_t) il * (size_t) g.n_exp + (size_t) e; }
    // the file: "MLRN", version 4, nl, ne, p, the agreement's two sums, the re-checks' split (4 sums), the token count, g, then harm and exposure
    // (double), the levels (bytes) and the cost (double).  Versions 1 and 2 have no g: it is the loaded levels' level-2 share (0.25 when nothing
    // is masked).  Versions 1..3 have no cost: it starts at zero.
    void ml_save() const {
        const std::string path = ml_path(), tmp = path + ".tmp";
        std::FILE* f = std::fopen(tmp.c_str(), "wb");
        if (f == nullptr) {
            std::fprintf(stderr, "ds4: DS4_MASK=learn: %s not written\n", path.c_str());
            return;
        }
        const uint32_t ver = 4;   // 2: + the mask/stand-in split of the re-checks (ml_fm, ml_nm, ml_fs, ml_ns); 3: + g; 4: + ml_cost after the levels
        const int32_t nl = g.nl, ne = g.n_exp;
        const long long tok = ml_tok;
        const double split[4] = {ml_fm, ml_nm, ml_fs, ml_ns};
        const double gf = ml_g;
        bool ok = std::fwrite("MLRN", 1, 4, f) == 4 && std::fwrite(&ver, sizeof ver, 1, f) == 1 && std::fwrite(&nl, sizeof nl, 1, f) == 1 &&
                  std::fwrite(&ne, sizeof ne, 1, f) == 1 && std::fwrite(&mask_p, sizeof mask_p, 1, f) == 1 &&
                  std::fwrite(&ml_ag_ok, sizeof ml_ag_ok, 1, f) == 1 && std::fwrite(&ml_ag_tot, sizeof ml_ag_tot, 1, f) == 1 &&
                  std::fwrite(split, sizeof(double), 4, f) == 4 &&
                  std::fwrite(&tok, sizeof tok, 1, f) == 1 && std::fwrite(&gf, sizeof gf, 1, f) == 1 &&
                  std::fwrite(ml_harm.data(), sizeof(double), ml_harm.size(), f) == ml_harm.size() &&
                  std::fwrite(ml_expo.data(), sizeof(double), ml_expo.size(), f) == ml_expo.size() &&
                  std::fwrite(ml_lv.data(), 1, ml_lv.size(), f) == ml_lv.size() &&
                  std::fwrite(ml_cost.data(), sizeof(double), ml_cost.size(), f) == ml_cost.size();
        ok = std::fclose(f) == 0 && ok;
        std::error_code ec;
        if (ok) std::filesystem::rename(tmp, path, ec);
        if (!ok || ec) {   // (the temp file goes; the table on disk stays as it was)
            std::error_code rm;
            std::filesystem::remove(tmp, rm);
            std::fprintf(stderr, "ds4: DS4_MASK=learn: %s not written\n", path.c_str());
        }
    }
    // the saved table, when its shape and version are this model's (else the start is fresh)
    bool ml_load() {
        std::FILE* f = std::fopen(ml_path().c_str(), "rb");
        if (f == nullptr) return false;
        char magic[4] = {0, 0, 0, 0};
        uint32_t ver = 0;
        int32_t nl = 0, ne = 0;
        double p = 0.0, ok = 0.0, tot = 0.0;
        long long tok = 0;
        double split[4] = {0.0, 0.0, 0.0, 0.0};
        double gf = 0.0;
        bool good = std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "MLRN", 4) == 0 && std::fread(&ver, sizeof ver, 1, f) == 1 &&
                    (ver >= 1 && ver <= 4) && std::fread(&nl, sizeof nl, 1, f) == 1 && std::fread(&ne, sizeof ne, 1, f) == 1 && nl == g.nl &&
                    ne == g.n_exp && std::fread(&p, sizeof p, 1, f) == 1 && std::fread(&ok, sizeof ok, 1, f) == 1 &&
                    std::fread(&tot, sizeof tot, 1, f) == 1 && (ver == 1 || std::fread(split, sizeof(double), 4, f) == 4) &&
                    std::fread(&tok, sizeof tok, 1, f) == 1 && (ver < 3 || std::fread(&gf, sizeof gf, 1, f) == 1);   // (version 1: the split starts empty)
        std::vector<double> lharm(ml_harm.size()), lexpo(ml_expo.size());   // (into temporaries: a truncated file changes nothing)
        std::vector<uint8_t> llv(ml_lv.size());
        std::vector<double> lcost(ml_cost.size(), 0.0);   // (versions 1..3: no costs - zero)
        good = good && std::fread(lharm.data(), sizeof(double), lharm.size(), f) == lharm.size() &&
               std::fread(lexpo.data(), sizeof(double), lexpo.size(), f) == lexpo.size() &&
               std::fread(llv.data(), 1, llv.size(), f) == llv.size() &&
               (ver < 4 || std::fread(lcost.data(), sizeof(double), lcost.size(), f) == lcost.size());
        std::fclose(f);
        if (good) {
            ml_harm.swap(lharm);
            ml_expo.swap(lexpo);
            ml_lv.swap(llv);
            ml_cost.swap(lcost);
        }
        if (!good) {
            std::fprintf(stderr, "ds4: DS4_MASK=learn: %s is not this model's table (version or shape): a fresh start\n", ml_path().c_str());
            return false;
        }
        if (ver < 3) {   // g: the loaded levels' level-2 share of the masked pairs (0.25 when nothing is masked)
            long long masked = 0, level2 = 0;
            for (uint8_t v : ml_lv) {
                masked += v != 0;
                level2 += v == 2;
            }
            gf = masked > 0 ? (double) level2 / (double) masked : 0.25;
        }
        ml_g = std::min(1.0, std::max(0.0, gf));
        mask_p = std::min(kMlPMax, std::max(kMlPMin, p));
        ml_ag_ok = ok;
        ml_ag_tot = tot;
        ml_fm = split[0];
        ml_nm = split[1];
        ml_fs = split[2];
        ml_ns = split[3];
        ml_tok = tok;
        return true;
    }
    void ml_init() {
        const size_t cnt = (size_t) g.nl * (size_t) g.n_exp;
        ml_harm.assign(cnt, 0.0);
        ml_expo.assign(cnt, 0.0);
        ml_lv.assign(cnt, 0);
        ml_cost.assign(cnt, 0.0);
        ml_cost_last.assign(cnt, 0u);
        ml_fold_all = ml_fold_mask = 0.0;
        ml_lv_up = ml_lv_down = 0;
        mask_p = kMlP0;
        ml_ag_ok = ml_ag_tot = 0.0;
        ml_fm = ml_nm = ml_fs = ml_ns = 0.0;
        ml_tok = 0;
        ml_nrc = 0;
        ml_dsum = 0.0;
        ml_dn = 0;
        ml_g = 0.25;
        mt_on = false;
        mt_cur = -1;
        mt_first = -1;   // (the first direction: shallower, as the budget test's)
        mt_stage = 0;
        const bool loaded = ml_load();
        ml_relevel();
        std::fprintf(stderr, "ds4: DS4_MASK=learn: %s, p %.3f, g %.3f (%s)\n", loaded ? "the saved table" : "a fresh table", mask_p, ml_g,
                     ml_path().c_str());
    }
    // the levels of every trunk layer for the share and the level-2 fraction, from the scores (ml_lv only orders the keep set).  The masked set
    // (share n per layer) keeps the current level-2 pairs first (the lowest rates first), then the pool's least-used experts (the fewest picks
    // first, ties by the lower id; the lowest rates within it).  Level 2 goes to the graduated ones (enough exposure, a rate under the layer's
    // 10th percentile), the lowest rates first, at most round(frac x the layer's masked count).  A layer with no profile counts gets none.
    // DS4_MASK_RESIDENT (mask_resident): the pool is the experts whose picks cost the most reads off the card (ml_cost, the most first; a layer with
    // no cost yet gets none), and only the ones with measured exposure (kMlMinAg) qualify; the pool's lowest rates go first, as before.
    void ml_levels(double share, double frac, std::vector<uint8_t>& out) const {
        const int ne = g.n_exp;
        const int per = (int) std::floor(share * ne + 1e-9);
        const int pool_n = std::min(ne, 2 * per);
        out.assign((size_t) g.nl * (size_t) ne, 0);
        std::vector<double> rate((size_t) ne), pop;
        std::vector<int> ord((size_t) ne), keep, cand, grad_set;
        for (int il = 0; il < g.nl; ++il) {
            const uint8_t* lv = ml_lv.data() + (size_t) il * ne;
            uint8_t* nlv = out.data() + (size_t) il * ne;
            const double* hm = ml_harm.data() + (size_t) il * ne;
            const double* ex = ml_expo.data() + (size_t) il * ne;
            const double* cs = ml_cost.data() + (size_t) il * ne;
            const uint32_t* pr = prof.data() + (size_t) il * ne;
            if (mask_resident) {
                double csum = 0.0;
                for (int e = 0; e < ne; ++e) csum += cs[e];
                if (csum == 0.0) continue;   // (no cost yet for the layer: nothing is masked)
            } else {
                uint64_t sum = 0;
                for (int e = 0; e < ne; ++e) sum += pr[e];
                if (sum == 0) continue;   // (no counts for the layer: nothing says which of its experts are unused - none masked, as mask_init)
            }
            pop.clear();
            for (int e = 0; e < ne; ++e) {
                rate[(size_t) e] = hm[e] / std::max(1.0, ex[e]);
                if (ex[e] >= kMlMinExpo) pop.push_back(rate[(size_t) e]);
            }
            const bool grad = (int) pop.size() >= kMlMinPop;
            double p10 = 0.0;
            if (grad) {
                std::sort(pop.begin(), pop.end());
                p10 = pop[pop.size() / 10];
            }
            int masked = 0;
            keep.clear();
            for (int e = 0; e < ne; ++e)
                if (lv[e] == 2) keep.push_back(e);
            std::stable_sort(keep.begin(), keep.end(), [&](int a, int b) { return rate[(size_t) a] < rate[(size_t) b]; });
            for (int e : keep) {
                if (masked >= per) break;
                nlv[(size_t) e] = 1;
                ++masked;
            }
            for (int e = 0; e < ne; ++e) ord[(size_t) e] = e;
            if (mask_resident) {   // the most expensive first (ties: the lower id, the stable order)
                std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return cs[a] > cs[b]; });
            } else {
                std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return pr[a] < pr[b]; });
            }
            cand.clear();
            if (mask_pool) {   // DS4_MASK_POOL: the first pool_n experts not masked yet, in the cost order (main's mlr_levels), not the first pool_n
                int64_t pooled = 0;
                for (int q = 0; q < ne && pooled < pool_n; ++q) {
                    const int e = ord[(size_t) q];
                    if (nlv[(size_t) e] != 0) continue;
                    ++pooled;
                    if (ex[e] >= kMlMinAg) cand.push_back(e);
                }
            } else {
                for (int q = 0; q < pool_n; ++q)
                    if (nlv[(size_t) ord[(size_t) q]] == 0 && (!mask_resident || ex[ord[(size_t) q]] >= kMlMinAg))
                        cand.push_back(ord[(size_t) q]);
            }
            std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return rate[(size_t) a] < rate[(size_t) b]; });
            for (int e : cand) {
                if (masked >= per) break;
                nlv[(size_t) e] = 1;
                ++masked;
            }
            if (grad) {   // level 2: the graduated masked pairs, at most round(frac x masked), lowest first
                grad_set.clear();
                for (int e = 0; e < ne; ++e)
                    if (nlv[(size_t) e] == 1 && ex[e] >= kMlMinExpo && rate[(size_t) e] < p10) grad_set.push_back(e);
                std::stable_sort(grad_set.begin(), grad_set.end(), [&](int a, int b) { return rate[(size_t) a] < rate[(size_t) b]; });
                const int64_t cap = (int64_t) std::lround(frac * (double) masked);
                for (size_t i = 0; i < grad_set.size() && (int64_t) i < cap; ++i) nlv[(size_t) grad_set[i]] = 2;
            }
        }
    }
    // DS4_MASK_FIRST: the store's masked set by the level rule - a level 2 expert only under DS4_MASK_RESIDENT (the learner's rule; a fixed share and
    // the old rule keep "every masked expert"). The learner's table (ml_lv) while it learns, else the fixed mask (mask_host). A no-op unless the
    // setting is on, the mask is set and the store exists; called at each change of the levels and once the store is made (init_store).
    void mask_low_push() {
        if (!mask_first || !store || d_mask == nullptr) return;
        const std::vector<uint8_t>& lv = mask_learn_on ? ml_lv : mask_host;
        std::vector<uint8_t> low(lv.size(), 0);
        for (size_t i = 0; i < lv.size(); ++i) low[i] = ((mask_resident ? (lv[i] == 2) : (lv[i] != 0))) ? 1 : 0;
        store->set_mask_low(low, g.n_exp);
    }
    // the levels for the table's (p, g); true when they changed
    bool ml_relevel() {
        std::vector<uint8_t> nlv;
        ml_levels(mask_p, ml_g, nlv);
        const bool changed = nlv != ml_lv;
        // DS4_MASK_RESIDENT: the churn since the request's line - the entries whose level rose (+) or fell (-) in this change
        if (mask_resident && changed && nlv.size() == ml_lv.size())
            for (size_t i = 0; i < nlv.size(); ++i) {
                ml_lv_up += nlv[i] > ml_lv[i];
                ml_lv_down += nlv[i] < ml_lv[i];
            }
        ml_lv = std::move(nlv);
        if (changed) mask_low_push();   // (DS4_MASK_FIRST: the store's masked set follows the levels)
        return changed;
    }
    // the levels to the device (the rows the router reads) and the Monitor's map: only the layers whose row differs from the device's
    void ml_upload_rows(const std::vector<uint8_t>& want) {
        const size_t ne = (size_t) g.n_exp;
        if (ml_dev_lv.size() != want.size()) ml_dev_lv.assign(want.size(), 0xFF);   // (unknown device rows: every row is sent)
        if (ml_dev_lv == want) return;   // nothing differs: no wait, no copy
        cudaSetDevice(devs[(size_t) L[0].dev].id);
        // the look-ahead learner's batch reads these rows on its non-blocking side stream: wait for all work before rewriting them (7 Nov
        // review: a synchronous copy does not order against non-blocking streams).  Rare: a mask change, every 256 tokens at most.
        if (cudaDeviceSynchronize() != cudaSuccess) { (void) cudaGetLastError(); return; }
        for (int il = 0; il < g.nl; ++il) {
            const size_t off = (size_t) il * ne;
            if (std::memcmp(ml_dev_lv.data() + off, want.data() + off, ne) == 0) continue;
            if (cudaMemcpy(d_mask + off, want.data() + off, ne, cudaMemcpyHostToDevice) != cudaSuccess) {
                (void) cudaGetLastError();
                std::fprintf(stderr, "ds4: DS4_MASK=learn: the table not uploaded\n");
                return;
            }
            std::memcpy(ml_dev_lv.data() + off, want.data() + off, ne);
            for (size_t e = 0; e < ne; ++e) mask_host[off + e] = want[off + e] != 0 ? 1 : 0;
        }
    }
    void ml_upload() { ml_upload_rows(ml_lv); }
    // every kMlMaskEvery decode tokens: p follows the re-checks' agreement (>= 98%: up; < 95%: down), then the levels
    // every kMlMaskEvery decode tokens: p follows the flips the mask adds - the flip rate of re-checked tokens with a mask move against
    // those without one (the stand-ins' own rate): more than 2 standard errors above -> p -= 0.05; within 1 -> p += 0.025; else held.
    // p never falls below kMlPMin, so mask moves keep coming and the comparison keeps its evidence.
    // DS4_MASK_RESIDENT: the device's cost counts since the last fold go into ml_cost (uint32 deltas: the counter is not reset, it wraps safely)
    void ml_fold_cost() {
        if (d_mcost == nullptr) return;
        const size_t cnt = ml_cost.size();
        std::vector<uint32_t> cur(cnt);
        cudaSetDevice(devs[(size_t) L[0].dev].id);
        if (cudaMemcpy(cur.data(), d_mcost, sizeof(uint32_t) * cnt, cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();   // (the fold is skipped; the next one counts these picks too)
            return;
        }
        for (size_t i = 0; i < cnt; ++i) {
            const uint32_t delta = cur[i] - ml_cost_last[i];
            ml_cost[i] += (double) delta;
            ml_cost_last[i] = cur[i];
            ml_fold_all += (double) delta;
            if (ml_lv[i] != 0) ml_fold_mask += (double) delta;
        }
    }
    void ml_update() {
        ml_fold_cost();   // (the demand the learner counts since the last fold; before the levels that read it)
        if (mt_on) return;   // (a mask test runs: its arms' levels are fixed; the harm and exposure keep learning)
        if (ml_nm >= kMlMinSide && ml_ns >= kMlMinSide) {
            const double rm = ml_fm / ml_nm, rs = ml_fs / ml_ns, r = (ml_fm + ml_fs) / (ml_nm + ml_ns);
            const double se = std::sqrt(std::max(1e-9, r * (1.0 - r) * (1.0 / ml_nm + 1.0 / ml_ns)));
            // (resident: the depth g moves with the share p, by the same comparison)
            if (rm - rs > 2.0 * se) {
                mask_p = std::max(kMlPMin, mask_p - 0.05);
                if (mask_resident) ml_g = std::max(0.0, ml_g - 0.1);
            } else if (rm - rs < se) {
                mask_p = std::min(kMlPMax, mask_p + 0.025);
                if (mask_resident) ml_g = std::min(1.0, ml_g + 0.1);
            }
        }
        if (ml_relevel()) ml_upload();
    }
    // ---- DS4_MASK=learn x STRATA_ROUTE_BUDGET_AUTO: the mask test (the budget test's method, on the mask's depth).  Every other test is one
    // (StandinTune's mask_learn hooks).  Base = (p, g) now; the candidate one step deeper (p + 0.025, g + 0.1) or shallower (the minus signs),
    // clamped; the direction starts shallower.  Both arms run at the request's budget.  The arms' levels are computed once, here; an arm's rows go
    // to the device when the arm changes (mask_test_arm).  A win keeps the candidate's (p, g); the levels are recomputed and uploaded at the end.
    // The direction state is the budget test's (a win keeps the direction, a loss tries the other, both lost: the other first next round).
    static void mt_next_stage(int& first, int& stage, bool won, int d) {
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
    bool mask_test_begin() {
        if (!mask_learn_on || mt_on) return false;
        for (int tries = 0; tries < 2; ++tries) {   // the two directions of the stage machine: one of them may be at a bound
            const int d = mt_stage == 0 ? mt_first : -mt_first;
            const double cp = std::min(kMlPMax, std::max(kMlPMin, mask_p + kMtStepP * mt_step * d));
            const double cg = std::min(1.0, std::max(0.0, ml_g + kMtStepG * mt_step * d));
            if (cp != mask_p || cg != ml_g) {
                mt_d = d;
                mt_cand_p = cp;
                mt_cand_g = cg;
                ml_levels(mask_p, ml_g, mt_lv[0]);
                ml_levels(cp, cg, mt_lv[1]);
                mt_cur = -1;   // the first window uploads its arm
                mt_on = true;
                return true;
            }
            mt_next_stage(mt_first, mt_stage, false, d);   // at both bounds: nothing to test this way
        }
        return false;
    }
    // the arm of the token being run: its levels on the device, only when the arm changes
    void mask_test_arm(int arm) {
        if (!mt_on || arm == mt_cur || (arm != 0 && arm != 1)) return;
        mt_cur = arm;
        ml_upload_rows(mt_lv[arm]);
    }
    // the verdict: a win keeps the candidate's (p, g); the levels are recomputed for the final (p, g) and uploaded; the table is saved
    void mask_test_end(const StandinTune::MaskEnd& r) {
        const double base_p = mask_p, base_g = ml_g;
        // Point mode (STRATA_TUNE_PAIRED=0): a move needs two wins in a row in the same direction: a first win is remembered and the next
        // mask test repeats it against the same base; a loss forgets it (6 Nov night on Qwen: single short tests walked the depth back and forth
        // on noise).  Paired mode (default, Q6): the paired sequential test already decided on the pairs' evidence - a win is a move.
        bool moved = false;
        if (r.won && (r.paired || mt_win_d == mt_d)) {
            mask_p = mt_cand_p;
            ml_g = mt_cand_g;
            moved = true;
            mt_win_d = 0;
            if (mt_d == mt_last_move) mt_step = std::min(8.0, mt_step * 2.0);
            mt_last_move = mt_d;
        } else {
            mt_win_d = r.won ? mt_d : 0;
            if (!r.won) mt_step = std::max(1.0, mt_step * 0.5);
        }
        mt_next_stage(mt_first, mt_stage, r.won, mt_d);
        mt_on = false;
        mt_cur = -1;
        ml_relevel();
        ml_upload();
        const double fc = r.tok[1] > 0 ? 100.0 * r.pc : 0.0, fb = r.tok[0] > 0 ? 100.0 * r.pb : 0.0;
        std::fprintf(stderr, "ds4: request: auto mask test (%.3f,%.3f) vs (%.3f,%.3f): pairs %lld, mean d %+.4f (se %.4f), -> %s (%s); "
                     "%.1f vs %.1f tok/s over %lld+%lld tokens -> (%.3f,%.3f)%s; flips/100 tok %.2f vs %.2f (%lld vs %lld re-checks)%s\n",
                     mt_cand_p, mt_cand_g, base_p, base_g, r.pairs, r.mean_d, r.se_d, moved ? "move" : "keep",
                     r.paired ? paired::reason_name((paired::Reason) r.reason) : "point test", r.sc, r.sb, r.tok[1], r.tok[0], mask_p, ml_g,
                     r.won && !moved ? " (a first win: the next test repeats it)" : "",
                     fc, fb, r.rc[1], r.rc[0], r.quality ? "" : ", quality lost");
        ml_save();
    }
    // the decode token's end (step(): every learning step): the decays, the mask's moves, the saves
    void ml_end() {
        ++ml_tok;
        if (ml_tok % kMlDecayEvery == 0) {
            for (double& v : ml_harm) v *= 0.5;
            for (double& v : ml_expo) v *= 0.5;
            for (double& v : ml_cost) v *= 0.5;
            ml_ag_ok *= 0.5;
            ml_ag_tot *= 0.5;
            // DS4_MASK_RESIDENT: the flip split that moves p and g is halved 4x less often than the scores, so it keeps its evidence long
            // enough to act (Qwen's twin on 8095, 7 Nov: the "without" side reached kMlMinSide and was halved back before the next update)
            if (!mask_resident || (ml_tok / kMlDecayEvery) % 4 == 0) {
                ml_fm *= 0.5;
                ml_nm *= 0.5;
                ml_fs *= 0.5;
                ml_ns *= 0.5;
            }
        }
        if (ml_tok % kMlMaskEvery == 0) ml_update();
        if (ml_tok % kMlSaveEvery == 0) ml_save();
    }
    // the token's list (the first pass's: the exact re-run writes none); the copy is small
    void ml_events(MaskEvs& ev) {
        cudaSetDevice(devs[(size_t) L[0].dev].id);
        ev = MaskEvs{};
        if (cudaMemcpy(&ev, d_mev, sizeof ev, cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();
            ev.n = 0;
        }
    }
    // exposure: each (layer, expert) the list names, once per token, by w
    void ml_expose(const MaskEvs& ev, double w) {
        const unsigned n = std::min<unsigned>(ev.n, (unsigned) kMaskEvCap);
        for (unsigned i = 0; i < n; ++i) {
            const MaskEv& a = ev.e[i];
            if (a.layer < 0 || a.layer >= g.nl || a.expert < 0 || a.expert >= g.n_exp) continue;
            bool dup = false;
            for (unsigned j = 0; j < i && !dup; ++j) dup = ev.e[j].layer == a.layer && ev.e[j].expert == a.expert;
            if (!dup) ml_expo[ml_at(a.layer, a.expert)] += w;
        }
    }
    // a re-checked token: D = KL(exact || first pass) on the head's GPU; its harm split over the list by weight x gap; the agreement; the request's mean
    void ml_recheck(bool flipped) {
        Dev& hd = devs[(size_t) head_dev];
        cudaSetDevice(hd.id);
        logit_kl(hd.logits, d_logit0, g.vocab, d_kl, hd.st);
        float D = 0.0f;
        if (cudaMemcpyAsync(&D, d_kl, sizeof D, cudaMemcpyDeviceToHost, hd.st) != cudaSuccess || cudaStreamSynchronize(hd.st) != cudaSuccess) {
            (void) cudaGetLastError();
            std::fprintf(stderr, "ds4: DS4_MASK=learn: the re-check's divergence not read\n");
            return;
        }
        MaskEvs ev;
        ml_events(ev);
        const unsigned n = std::min<unsigned>(ev.n, (unsigned) kMaskEvCap);
        double sx = 0.0;
        for (unsigned i = 0; i < n; ++i) sx += std::max(0.0f, ev.e[i].x);
        for (unsigned i = 0; i < n; ++i) {
            const MaskEv& a = ev.e[i];
            if (sx > 0.0 && a.layer >= 0 && a.layer < g.nl && a.expert >= 0 && a.expert < g.n_exp)
                ml_harm[ml_at(a.layer, a.expert)] += (double) D * std::max(0.0f, a.x) / sx;
        }
        ml_expose(ev, 1.0);
        ml_ag_tot += 1.0;
        ml_ag_ok += flipped ? 0.0 : 1.0;
        bool masked = false;
        for (unsigned i = 0; i < n && !masked; ++i) masked = ev.e[i].kind == 1;
        (masked ? ml_nm : ml_ns) += 1.0;
        (masked ? ml_fm : ml_fs) += flipped ? 1.0 : 0.0;
        ml_dsum += (double) D;
        ++ml_dn;
    }
    // a used token that is not re-checked: every kMlSampleEvery-th one stands for kMlSampleEvery (its list read, its exposure only)
    void ml_sample() {
        MaskEvs ev;
        ml_events(ev);
        ml_expose(ev, (double) kMlSampleEvery);
    }
    // the request's line: the share, the masks, the re-check divergence, the experts with exposure
    void ml_print() {
        int m = 0, a = 0;
        long long scored = 0;
        for (size_t i = 0; i < ml_lv.size(); ++i) {
            m += ml_lv[i] != 0;
            a += ml_lv[i] == 2;
            scored += ml_expo[i] > 0.0;
        }
        const double dm = ml_dn > 0 ? ml_dsum / (double) ml_dn : 0.0;
        char dem[160] = "";
        if (mask_resident)   // (the demand folded since the last line: the picks that cost reads, and how many of them were on masked experts)
            std::snprintf(dem, sizeof dem, "; demand reads this request: %.0f on masked experts of %.0f (%.1f%%)", ml_fold_mask, ml_fold_all,
                          ml_fold_all > 0.0 ? 100.0 * ml_fold_mask / ml_fold_all : 0.0);
        char ctl[64] = "";
        if (mask_resident) {   // (the control tokens since the last line: their re-checks are the flips' "without" side)
            std::snprintf(ctl, sizeof ctl, "; control tokens %lld", ml_ctrl_req);
            ml_ctrl_req = 0;
        }
        char lch[64] = "";
        if (mask_resident) {   // (the churn since the last line: the entries whose level rose (+) and fell (-))
            std::snprintf(lch, sizeof lch, "; levels changed +%lld -%lld", ml_lv_up, ml_lv_down);
            ml_lv_up = ml_lv_down = 0;
        }
        std::fprintf(stderr, "ds4: request: mask learn: p %.3f, g %.3f, %d masked (%d at all ranks), re-check D mean %.4f (%lld), %lld experts scored; "
                     "re-check flips with a mask move %.0f/%.0f, without %.0f/%.0f%s%s%s\n",
                     mask_p, ml_g, m, a, dm, ml_dn, scored, ml_fm, ml_nm, ml_fs, ml_ns, dem, ctl, lch);
        ml_dsum = 0.0;
        ml_dn = 0;
        ml_fold_all = 0.0;
        ml_fold_mask = 0.0;
    }
    // the mask and the rule for one trunk layer's router (no mask: the router as it was); the picks moved are counted in d_mask_moved
    RouteMask route_mask_of(const Layer& l) const {
        RouteMask r;
        if (l.route_mask != nullptr) {
            r.m = l.route_mask;
            r.floor = mask_floor;
            r.edge = mask_edge;
            r.moved = d_mask_moved;
            if (mask_resident) r.vram = l.vram_tab;   // (the layer's table: a masked pick moves only onto the card)
        }
        if (mask_resident) r.ctrl = ml_ctrl_d;   // (the control flag: this step's moves are off when it is set)
        if (mask_resident) r.gate = mask_gate;   // (below the stand-ins' floor a move is gated by the stand-ins' edge)
        if (mask_resident && d_standin != nullptr) {   // (at and above the floor a move takes the stand-ins' budget test: the live budget, route_scale)
            r.budget = &d_standin->budget;
            r.scale = g.route_scale;
        }
        return r;
    }
    // DS4_LAYER_SELFTEST=1: the pure per-layer computation on a built-in example (=2 also ends the process)
    void layer_rule_init() {
        {
            static bool st_done = false;
            const char* st = std::getenv("DS4_LAYER_SELFTEST");
            if (!st_done && st != nullptr && std::atoi(st) != 0) {
                st_done = true;
                const bool pass = lr_selftest();
                if (std::atoi(st) >= 2) std::exit(pass ? 0 : 1);
            }
        }
        strata::ds4::lr::LayerRule::Cfg c;
        c.nl = g.nl;
        c.first = disk_skip_from;
        c.tau = disk_skip_w;
        c.live = env_tri("DS4_LAYER_LIVE") != 0;   // (default on, with the weight rule)
        const char* sh = std::getenv("DS4_LAYER_SHARE");
        c.share = sh != nullptr ? std::min(0.95, std::max(0.0, std::atof(sh))) : 0.0;
        c.learn = env_tri("DS4_LAYER_LEARN") == 1;
        c.sub = env_tri("DS4_LAYER_SUB") == 1;
        c.verbose = env_tri("DS4_LAYER_LOG_LAYERS") == 1;
        if (g.nl > strata::ds4::lr::kMaxLayers) {
            if (c.learn || c.sub || (c.live && c.tau > 0.0)) std::fprintf(stderr, "ds4: layer rule: off (%d layers, at most %d)\n", g.nl, strata::ds4::lr::kMaxLayers);
            return;
        }
        if (c.sub && d_standin == nullptr) {
            std::fprintf(stderr, "ds4: layer rule: DS4_LAYER_SUB=1 has no effect: the stand-ins are off (STRATA_STANDIN=1)\n");
            c.sub = false;
        }
        if (!o.pack.empty()) c.path = o.pack + "/layer-rule.bin";
        uint64_t fp = 1469598103934665603ull;   // FNV-1a over what identifies the model's geometry and expert format
        auto mix = [&fp](uint64_t v) {
            for (int b = 0; b < 8; ++b) fp = (fp ^ ((v >> (8 * b)) & 0xffu)) * 1099511628211ull;
        };
        uint32_t rs = 0;
        std::memcpy(&rs, &g.route_scale, sizeof rs);
        mix((uint64_t) g.nl); mix((uint64_t) g.n_exp); mix((uint64_t) g.k_exp); mix((uint64_t) g.dim); mix((uint64_t) rs);
        if (!L.empty()) mix((uint64_t) L[0].blob);
        c.fp = fp;
        auto r = std::make_unique<strata::ds4::lr::LayerRule>();
        r->configure(c);
        if (r->active()) lrule = std::move(r);
    }
    void standin_init() {
        const char* on = std::getenv("STRATA_STANDIN");
        if (on == nullptr || std::atoi(on) == 0) {
            if (swap2_on) std::fprintf(stderr, "ds4: second-pass swaps: on, but the stand-ins are off (STRATA_STANDIN=1): no pick is replaced, nothing is counted\n");
            return;
        }
        for (int il = 0; il < g.nl; ++il)
            if (L[(size_t) il].dev != L[0].dev || L[(size_t) il].nm != 1) {
                std::fprintf(stderr, "ds4: stand-ins: off (the trunk is not on one GPU)\n");
                return;
            }
        auto envf = [](const char* k, float d) { const char* v = std::getenv(k); return v != nullptr ? (float) std::atof(v) : d; };
        Standin h{};
        h.floor = std::max(0, (int) envf("STRATA_ROUTE_RESIDENT_RANKS", 3.0f));
        h.edge = std::max(0.0f, envf("STRATA_ROUTE_RESIDENT_EDGE", 1.0f));
        h.budget = std::max(0.0f, envf("STRATA_ROUTE_BUDGET", 0.1f));
        h.gap_on = swap2_on ? 1 : 0;   // S9: the kernel writes each stand-in's logit gap (Req::gap) only then
        cudaSetDevice(devs[(size_t) L[0].dev].id);
        if (cudaMalloc(&d_standin, sizeof(Standin)) != cudaSuccess ||
            cudaMemcpy(d_standin, &h, sizeof h, cudaMemcpyHostToDevice) != cudaSuccess) {
            (void) cudaGetLastError();
            if (d_standin != nullptr) cudaFree(d_standin);
            d_standin = nullptr;
            std::fprintf(stderr, "ds4: stand-ins: off (no device memory)\n");
            return;
        }
        std::fprintf(stderr, "ds4: stand-ins: on (ranks below %d exact, rank %d within %.2f logits, from rank %d w x gap <= %.3f)\n",
                     std::max(0, h.floor - 1), h.floor - 1, h.edge, h.floor, h.budget);
        standin_floor = h.floor;
        standin_edge = h.edge;
        standin_budget = h.budget;
        const char* fr = std::getenv("STRATA_FRAGILE_RECHECK");
        if (fr == nullptr || std::atoi(fr) != 0) {
            cudaSetDevice(devs[(size_t) head_dev].id);
            if (cudaMalloc(&d_top2, 4 * sizeof(float)) == cudaSuccess) {
                fr_on = true;
                fr_k = std::max(0.0f, envf("STRATA_FRAGILE_K0", 4.0f));
                std::fprintf(stderr, "ds4: stand-ins: flip re-check on (a token with gap < %.2f x risk runs again exactly)\n", fr_k);
                const char* au = std::getenv("STRATA_ROUTE_BUDGET_AUTO");
                if (au == nullptr || std::atoi(au) != 0) {
                    const char* br = std::getenv("STRATA_FRAGILE_BRAKE");
                    tune.configure(h.budget, fr_k, std::getenv("STRATA_FRAGILE_K0") != nullptr, br == nullptr || std::atoi(br) != 0);
                    tune_path = o.pack + "/standin-tune.txt";
                    if (const char* ce = std::getenv("STRATA_FRAGILE_CTRL_EVERY")) tune.set_ctrl_every(std::atoll(ce));
                    if (const char* bl = std::getenv("STRATA_FRAGILE_BRAKE_LEGACY")) if (std::atoi(bl) != 0) tune.set_brake_legacy(true);
                    // Q6 (docs/Q6-ds.md): the paired sequential tests (default on, =0 the point comparison of before), the minimum effect, the
                    // cut guard (default on), the explore cuts (opt-in: about 1/n extra exact passes) and the margin test (opt-in; needs them)
                    if (const char* tp = std::getenv("STRATA_TUNE_PAIRED")) tune.set_paired(std::atoi(tp) != 0);
                    if (const char* te = std::getenv("STRATA_TUNE_MIN_EFFECT")) tune.set_min_effect(std::atof(te));
                    if (const char* tg = std::getenv("STRATA_TUNE_CUT_GUARD")) tune.set_cut_guard(std::atoi(tg) != 0);
                    if (const char* tx = std::getenv("STRATA_FRAGILE_EXPLORE_EVERY")) tune.set_explore_every(std::atoll(tx));
                    const char* tk = std::getenv("STRATA_TUNE_K");
                    const bool want_margin = tk != nullptr && std::atoi(tk) != 0;
                    tune.set_margin_test(want_margin, envf("STRATA_FRAGILE_K_MULT", 1.0f));
                    const bool loaded = tune.load(tune_path);
                    tune_on = true;
                    {
                        const std::string xs = tune.explore_every() > 0 ? "every " + std::to_string(tune.explore_every()) : std::string("off");
                        std::fprintf(stderr, "ds4: stand-ins: tuner tests: %s, cut guard %s, explore cuts %s, margin test %s\n",
                                     tune.paired_mode() ? "paired sequential (STRATA_TUNE_MIN_EFFECT, default 3%)" : "point comparison (STRATA_TUNE_PAIRED=0)",
                                     tune.paired_mode() ? "on" : "off", xs.c_str(),
                                     tune.margin_on() ? "on" : (want_margin ? "off (needs the paired test and STRATA_FRAGILE_EXPLORE_EVERY)" : "off"));
                    }
                    std::fprintf(stderr, "ds4: stand-ins: the budget tunes itself (%s): %s\n", loaded ? ("loaded " + tune_path).c_str() : "new",
                                 tune.stats().c_str());
                }
            } else {
                (void) cudaGetLastError();
                d_top2 = nullptr;
            }
        }
        subfit_selftest_once();    // (DS4_SUBFIT_SELFTEST: pure host)
        if (fr_on) learn_init();   // (DS4_STANDIN_LEARN: the flip re-check gives its samples)
        subfit_init();             // (DS4_SUBFIT: needs the learner)
        bal_init();                // (DS4_STANDIN_BALANCE: needs the learner)
    }
    // ---- S11 / S12: which launch fusions are on (one start line), the saved-launch counters and their report line
    // An env value of "0" turns a fusion off; unset or anything else leaves it on.  A fusion that cannot be exactly equivalent here
    // refuses, with the reason on stderr once.
    void fuse_init() {
        const char* el = std::getenv(kEnvFuseLearn);
        const char* er = std::getenv(kEnvFuseRoute);
        const bool want_l = el == nullptr || std::atoi(el) != 0;
        const bool want_r = er == nullptr || std::atoi(er) != 0;
        const char* why_l = nullptr;
        const char* why_r = nullptr;
        if (want_l) {
            if (!learn_on) why_l = "the learner (DS4_STANDIN_LEARN) is off: no record to fold";
            else if (!gg::moe_learn_tap_ok()) why_l = "this backend's combine has no tap";
        }
        if (want_r) {
#if defined(STRATA_METAL)
            why_r = "the Metal path has no request publish or look-ahead launches";
#endif
        }
        fuse_learn_on = want_l && why_l == nullptr;
        fuse_route_on = want_r && why_r == nullptr;
        std::fprintf(stderr, "ds4: launch fusions: learn-record %s%s%s%s, route %s%s%s%s\n", fuse_learn_on ? "on" : "off",
                     !want_l ? " (DS4_FUSE_LEARN=0)" : "", why_l != nullptr ? " (" : "", why_l != nullptr ? why_l : "",
                     fuse_route_on ? "on" : "off", !want_r ? " (DS4_FUSE_ROUTE=0)" : "", why_r != nullptr ? " (" : "",
                     why_r != nullptr ? why_r : "");
        if (why_l != nullptr || why_r != nullptr) std::fprintf(stderr, "ds4: launch fusions: refused: %s\n", why_l != nullptr ? why_l : why_r);
    }
    // one first-trunk-layer window with fusion on: every kFuseReportEvery of them a line says what the fusions saved so far
    void fuse_tick() {
        const long long w = fuse_windows.fetch_add(1, std::memory_order_relaxed) + 1;
        if (w % kFuseReportEvery != 0) return;
        const long long p = fuse_pub_saved.load(std::memory_order_relaxed), a = fuse_ahead_saved.load(std::memory_order_relaxed),
                        c = fuse_learn_saved.load(std::memory_order_relaxed);
        std::fprintf(stderr,
                     "ds4: launch fusions: %lld windows: %lld launches saved (route: %lld publish + %lld look-ahead; learn: %lld y_e capture), "
                     "%.2f a window\n", w, p + a + c, p, a, c, (double) (p + a + c) / (double) w);
    }
    void fuse_publish_note(bool folded, bool win_start) {
        if (folded) fuse_pub_saved.fetch_add(1, std::memory_order_relaxed);
        if (win_start) fuse_tick();
    }
    // this layer's look-ahead guesses: one launch for the collected jobs, else (nothing collected, or a refusal) the separate calls
    void fuse_ahead_launch(const AheadJobs& jobs, int T, Req* req, cudaStream_t s) {
        if (jobs.n <= 0) return;
        if (route_ahead_multi(jobs, T, req, s)) {
            fuse_ahead_saved.fetch_add(jobs.n - 1, std::memory_order_relaxed);
            return;
        }
        for (int i = 0; i < jobs.n; ++i) {
            const AheadJob& j = jobs.j[i];
            route_ahead(j.logits, j.bias, j.n, j.m, T, req, j.off, s, &j.rm);
        }
    }
    // STRATA_PREFILL_STANDIN's start, after standin_init (whose rule it takes): see pf_on
    void pf_init() {
        const char* on = std::getenv("STRATA_PREFILL_STANDIN");
        if (on == nullptr || std::atoi(on) == 0) return;
        const char* why = nullptr;
        const size_t di = (size_t) L[0].dev;
        if (d_standin == nullptr)
            why = "the decode stand-ins are off";
        else if (chunk <= 0 || di >= chunks.size() || chunks[di] == nullptr || !chunks[di]->flow)
            why = "the prompt path does not stream experts by their picks";
#if defined(STRATA_METAL)
        why = "not on Metal";
#endif
        std::string e;
        if (why == nullptr && !(dalloc(devs[di], pf_pre, (size_t) chunk * kPicks, e) && dalloc(devs[di], pf_need, (size_t) g.n_exp, e) &&
                                halloc(pf_pre_h, (size_t) chunk * kPicks, e) && halloc(pf_need_h, (size_t) g.n_exp, e)))
            why = "no memory";
        if (why != nullptr) {
            std::fprintf(stderr, "ds4: prompt stand-ins: off (%s)\n", why);
            return;
        }
        pf_on = true;
        std::fprintf(stderr, "ds4: prompt stand-ins: on, agree (ranks below %d exact, rank %d within %.2f logits, from rank %d w x gap <= %.3f; "
                             "the rows whose logits are returned exact)\n",
                     std::max(0, standin_floor - 1), standin_floor - 1, standin_edge, standin_floor, standin_budget);
    }
    // the prompt stand-ins since the last report, in one line (nothing when no layer chunk took them)
    void pf_report() {
        if (pf_chunks == 0) return;
        std::fprintf(stderr, "ds4: request: prompt stand-ins: %lld picks replaced, %lld expert reads saved (%lld experts kept only because "
                             "their read was queued already) (STRATA_PREFILL_STANDIN, agree)\n",
                     (long long) pf_picks, (long long) pf_saved, (long long) pf_kept);
        pf_chunks = pf_picks = pf_saved = pf_kept = 0;
    }
    // ---- the learned VRAM reserve (Strata-HotRod): <pack>/vram-reserve.txt, "<key> <MiB>" a line.  The key: the first GPU's name (spaces as
    // _), its total MiB, the context, where the compressed K/V rows live (STRATA_KV_HOST: ram / card) and whether the drafter loads.
    // Without --reserve-mib a start uses its key's value; a load that ends with less than 512 MiB free on a GPU raises it by the shortfall
    // and 128 MiB, one that ends with more than 1.5 GiB free lowers it by half the excess over 768 MiB, never below kReserveFloor.
    static constexpr int64_t kReserveFloor = 600;
    std::string vram_reserve_key() const {
        cudaDeviceProp pr{};
        std::string name = "unknown";
        if (!devs.empty() && cudaGetDeviceProperties(&pr, devs[0].id) == cudaSuccess) name = pr.name;
        for (char& c : name)
            if (c == ' ') c = '_';
        const char* kv = std::getenv("STRATA_KV_HOST");
        const bool ram = kv != nullptr ? std::atoi(kv) != 0 : o.max_context > 131072;
        const size_t total = devs.empty() ? 0 : devs[0].total >> 20;
        return name + "/" + std::to_string(total) + "MiB/ctx" + std::to_string((long long) o.max_context) + "/kv-" + (ram ? "ram" : "card") +
               "/dspark-" + (o.dspark ? "on" : "off");
    }
    std::map<std::string, int64_t> vram_reserve_read() const {
        std::map<std::string, int64_t> m;
        std::ifstream f(o.pack + "/vram-reserve.txt");
        std::string line;
        while (std::getline(f, line)) {   // whole or nothing: a file cut short (no newline at its end, a line without its number) is none
            if (f.eof()) return {};
            std::istringstream ls(line);
            std::string k, extra;
            long long v = 0;
            if (!(ls >> k >> v) || (ls >> extra)) return {};
            m[k] = v;
        }
        return m;
    }
    void vram_reserve_apply() {
        if (o.reserve_set) return;
        const auto m = vram_reserve_read();
        const auto it = m.find(vram_reserve_key());
        if (it == m.end()) return;
        o.reserve_mib = std::max<int64_t>(kReserveFloor, it->second);
        std::fprintf(stderr, "ds4: VRAM reserve: %lld MiB (learned for %s)\n", (long long) o.reserve_mib, vram_reserve_key().c_str());
    }
    void vram_reserve_learn() {
        if (o.reserve_set || devs.empty()) return;
        size_t low = SIZE_MAX;
        for (const Dev& d : devs) {
            size_t fr = 0, tot = 0;
            cudaSetDevice(d.id);
            if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) {
                (void) cudaGetLastError();
                return;
            }
            low = std::min(low, fr);
        }
        // DS4_RING: its slots are planned use taken after the placement, not headroom the load lacked - counted back as free, so the
        // next start does not keep fewer experts on the card for them (the ring itself starts only with 256 MiB left over; single GPU)
        const size_t ring_bytes = ring_buf != nullptr ? (size_t) ring_n0 * ring_stride : 0;   // (the ring's own buffer; DS4_LEND_RING's slots are the chunk arena's, counted there)
        low += ring_bytes;
        const int64_t free_mib = (int64_t) (low >> 20), old = o.reserve_mib;
        int64_t now = old;
        if (free_mib < 512) now = old + (512 - free_mib) + 128;
        else if (free_mib > 1536) now = std::max<int64_t>(kReserveFloor, old - (free_mib - 768) / 2);
        if (now == old) return;
        auto m = vram_reserve_read();
        m[vram_reserve_key()] = now;
        const std::string path = o.pack + "/vram-reserve.txt", tmp = path + ".tmp";
        bool wrote_ok = false;
        {
            std::ofstream f(tmp, std::ios::trunc);
            for (const auto& kv : m) f << kv.first << " " << kv.second << "\n";
            f.close();   // (the close is checked too: a full disk can fail there)
            wrote_ok = static_cast<bool>(f);   // a write that failed (a full disk) must not replace the good file with a short one
        }
        std::error_code ec;
        if (wrote_ok) std::filesystem::rename(tmp, path, ec);
        if (!wrote_ok || ec) std::filesystem::remove(tmp, ec);   // (a temp file a failed rename leaves goes too)
        std::fprintf(stderr, "ds4: VRAM reserve: the load ended with %lld MiB free%s; the next start keeps %lld MiB (was %lld)\n",
                     (long long) free_mib, ring_bytes != 0 ? " (the ring's slots counted as free)" : "", (long long) now, (long long) old);
    }
    // ---- the learned prompt chunk (Strata-HotRod): <pack>/prefill-chunk.txt, "<key> <chunk> <settled 0|1> <f_ref in 1/1000>" a line, the key the GPU's name and
    // memory.  The chunk sizes the chunked pass's arena (VRAM that is then not experts on the card), and every chunk streams the experts it needs from
    // the SSD again, so a smaller chunk keeps more experts on the card and asks more of the SSD - and of the read time.  The balance is searched live,
    // read by read, and settles:
    //  - a pass reports how long the compute waited for the SSD's reads, f = wait / pass time (the engine counts it).  The first figure is the reference
    //    f_ref (at the chunk the arena was sized for).  The compute per token does not change with the chunk below that (3.0 ms on the RTX 3060 here at 4096,
    //    3072 and 2048), so what a smaller chunk costs in read time is its extra wait: p = f - f_ref.  The cost accepted is eps (DS4_CHUNK_READ_COST,
    //    default 0.05: reads up to ~5% slower for the VRAM the smaller arena gives the experts; measured: 3072 +3%, 2048 +16%).
    //  - f falls about as chunk^-0.66, so one step goes to the chunk where p = eps: chunk' = chunk * (f / (f_ref + eps))^1.5, rounded to 256, within
    //    [1024, kMaxChunk].  The next read (of >= 2 chunks of the new size, six chunks' worth in all, from one read or several, so small reads count)
    //    is cut in chunks of that size - the arena allows any size up to its own - and judged the same way: p within 0.6 .. 1.2 eps settles it; a step
    //    that overshoots (p > 1.2 eps) turns back between the tested sizes; at most five steps.  Settled, it is kept unless a read shows p outside -0.02 .. 1.8 eps.
    //  - the arena itself is sized at load, so the VRAM follows at the next start, from the file.  --prefill-chunk and DS4_CHUNK are not learned over.
    std::string chunk_learn_path() const { return o.pack + "/prefill-chunk.txt"; }
    std::string chunk_learn_key() const {
        if (devs.empty()) return "";
        cudaDeviceProp pr{};
        std::string name = "unknown";
        if (cudaGetDeviceProperties(&pr, devs[0].id) == cudaSuccess) name = pr.name;
        for (char& c : name)
            if (c == ' ') c = '_';
        return name + "/" + std::to_string(devs[0].total >> 20) + "MiB";
    }
    // the file's lines: key, chunk, settled, f_ref.  Whole or nothing: a file cut short (no newline at its end, a line without its four
    // fields) is read as empty
    std::map<std::string, std::array<long long, 3>> chunk_learn_read() const {
        std::map<std::string, std::array<long long, 3>> m;
        std::ifstream f(chunk_learn_path());
        std::string line;
        while (std::getline(f, line)) {
            if (f.eof()) return {};
            std::istringstream ls(line);
            std::string k, extra;
            long long v = 0, s = 0, fr = 0;
            if (!(ls >> k >> v >> s >> fr) || (ls >> extra)) return {};
            m[k] = {v, s, fr};
        }
        return m;
    }
    bool chunk_learned_read(int& val, int& settled, double& fref) const {
        const std::string key = chunk_learn_key();
        if (key.empty()) return false;
        const auto m = chunk_learn_read();
        const auto it = m.find(key);
        if (it == m.end()) return false;
        const long long v = it->second[0];
        if (v < 256 || v > (1 << 20)) return false;   // (bounded before the cast: a damaged file's 2^32 + 1024 must not become 1024)
        val = (int) v;
        settled = (int) it->second[1];
        fref = (double) it->second[2] / 1000.0;
        return true;
    }
    int chunk_eff = 0;               // the chunk a pass is cut in (<= chunk, the arena's): the search's candidate; 0: chunk
    int chunk_settled = 0;           // 1: the file (or the search) settled it
    double cl_ms = 0, cl_wait = 0, cl_fref = -1;
    int64_t cl_tok = 0;
    int cl_stage = 0;                // 0: no figure yet (the reference comes first); 1: the candidate is being read
    bool cl_done = false;            // settled: never tested again (delete prefill-chunk.txt to search anew)
    int chunk_rule = 4096;           // the rule's chunk: the search starts here and does not go above it
    void chunk_learn_write(int value, int settled) {
        auto m = chunk_learn_read();
        m[chunk_learn_key()] = {(long long) value, (long long) settled, std::llround(cl_fref * 1000.0)};
        const std::string path = chunk_learn_path(), tmp = path + ".tmp";
        bool wrote_ok = false;
        {
            std::ofstream f3(tmp, std::ios::trunc);
            for (const auto& kv : m) f3 << kv.first << " " << kv.second[0] << " " << kv.second[1] << " " << kv.second[2] << "\n";
            f3.close();   // (the close is checked too: a full disk can fail there)
            wrote_ok = static_cast<bool>(f3);   // a failed write (a full disk) must not replace the settled chunk with a short file
        }
        std::error_code ec;
        if (wrote_ok) std::filesystem::rename(tmp, path, ec);
        if (!wrote_ok || ec) std::filesystem::remove(tmp, ec);   // (a temp file a failed rename leaves goes too)
    }
    void chunk_learn_pass(int n, double ms, double wait_ms) {
        static const bool off = std::getenv("DS4_CHUNK_LEARN") != nullptr && std::atoi(std::getenv("DS4_CHUNK_LEARN")) == 0;
        if (off || cl_done || chunk <= 0 || o.prefill_chunk >= 0 || std::getenv("DS4_CHUNK") != nullptr || devs.empty() || ms <= 0) return;
        const int ce = chunk_eff > 0 ? std::min(chunk_eff, chunk) : chunk;
        if (n < 2 * ce) return;   // (a pass of at least two chunks)
        cl_ms += ms;
        cl_wait += wait_ms;
        cl_tok += n;
        if (cl_tok < 6 * (int64_t) ce) return;   // (a steady figure: six chunks' worth, from one read or several)
        const double f = std::min(1.0, cl_wait / cl_ms);
        const int64_t toks = cl_tok;
        cl_ms = cl_wait = 0;
        cl_tok = 0;
        const double eps = std::getenv("DS4_CHUNK_READ_COST") != nullptr ? std::min(0.3, std::max(0.01, std::atof(std::getenv("DS4_CHUNK_READ_COST")))) : 0.05;
        auto r256 = [](double c) { return (int) (std::lround(c / 256.0) * 256); };
        const int top = std::max(1024, std::min(kMaxChunk, chunk_rule));   // (the search starts at the rule's chunk and goes down, never up: larger chunks read no faster)
        if (cl_fref < 0) cl_fref = f;   // (the first figure is the reference: the chunk the arena was sized for)
        const double ft = cl_fref + eps, p = f - cl_fref;
        int final_c = ce;
        bool settle = false;
        if (cl_stage == 0) {   // the reference was just measured: one step to the chunk where the read costs eps more
            int next = r256((double) ce * std::pow(std::max(f, 0.01) / ft, 1.5));
            next = std::max(1024, std::min(top, next));
            if (std::abs(next - ce) < 256) {
                settle = true;   // (no room to go down)
            } else {
                cl_stage = 1;
                chunk_eff = std::min(next, chunk);
                chunk_learn_write(next, 0);
                std::fprintf(stderr, "ds4: prompt chunk %d: waited %.0f%% for the SSD over %lld tokens (the reference; the read cost accepted: %.0f%%): the next read tests %d\n", ce,
                             100.0 * f, (long long) toks, 100.0 * eps, next);
                return;
            }
        } else {   // the candidate was read: accept it when its extra read time is within 1.6 eps, else back off once by the same model and stop
            if (p <= 1.6 * eps) settle = true;
            else {
                final_c = std::max(ce + 256, std::min(top, r256((double) ce * std::pow(f / ft, 1.5))));
                settle = true;
            }
        }
        if (settle) {
            cl_done = true;
            chunk_settled = 1;
            chunk_eff = std::min(final_c, chunk);
            chunk_learn_write(final_c, 1);
            std::fprintf(stderr, "ds4: prompt chunk %d: waited %.0f%% for the SSD over %lld tokens (reference %.0f%%, read cost %+.0f%% of the %.0f%% accepted): settled at %d%s; not tested again\n", ce,
                         100.0 * f, (long long) toks, 100.0 * cl_fref, 100.0 * p, 100.0 * eps, final_c,
                         final_c < chunk ? " (the arena follows at the next start)" : (final_c > chunk ? " (a larger arena at the next start)" : ""));
        }
    }
    void tail_read_init() {
        if (const char* v = std::getenv("STRATA_LA_TAIL_READ")) la_tail_read = std::max(0, std::min(3, std::atoi(v)));
        if (const char* v = std::getenv("DS4_STORE_EARLY")) store_early = std::max(0, std::atoi(v));   // (DS4_STORE_EARLY=N: unset or 0 as now)
        if (la_tail_read == 3 && (!la_on || d_standin == nullptr || !store)) {
            std::fprintf(stderr, "ds4: STRATA_LA_TAIL_READ=3 needs the learner, the stand-ins and the RAM store: mode 2\n");
            la_tail_read = 2;
        }
        // (ahead_mode is not a bail: with the ring on it stays at its default 1 - the ring's guesses need it (ring_request reads r.ahead, and
        // the layer's gate guesses come from ahead_mode >= 1) - and the learned read decision applies on top; only an explicit DS4_AHEAD, or a
        // missing part, turns this off)
        if (!la_on || d_standin == nullptr || !store || la_tail_read == 0 || std::getenv("DS4_AHEAD") != nullptr) return;
        if (la_tail_read == 3) {   // (the learning tables: a prior of 0.5 for every rank and bucket, no outcome seen for any expert)
            tail_sfail.assign(L.size(), std::vector<float>((size_t) 4 * kAhead1, 0.5f));
            tail_bcount.assign(L.size(), std::vector<uint32_t>(4, 0));
            tail_pool.assign(L.size(), std::vector<float>((size_t) kAhead1, 0.5f));
            tail_efail.assign(L.size(), std::vector<uint8_t>());
            for (size_t il = 0; il < L.size(); ++il) tail_efail[il].assign((size_t) L[il].n_exp * 2, 0);
            tail3_on = true;
        }
        ahead_mode = 1;   // (the store reads the guesses: the page-cache prefetch thread is not needed)
        std::fprintf(stderr, "ds4: read-ahead: the learned guesses into the RAM store (%s)\n",
                     la_tail_read == 2 ? "the exact ranks only" : la_tail_read == 3 ? "the ranks below the floor, the rest where the stand-in would fail" : "every guess");
    }
    // card_n at the placement: the resident experts of each layer (the slots placed); the ring and the arena add and remove theirs as they change
    // ---- DS4_PCIE_BALANCE (see the members). Per decode token of a trunk layer (the routed MoE path, the lead member): the layer's use takes
    // the PCIe lane when its staging parity is free (the last use's MoE ended) and the copy queue has room; the route kernel marks the last m of
    // the eligible misses (m = mt[their number]); the host copies each marked blob (serve thread enqueues, the ring thread copies and sets the
    // flag); the device waits for the flag before the expert kernels (wait_pcie). mt: the fit's optimum max(GPU, CPU) per count; until both
    // fits have 16 samples, m = 1 when a token has >= 2 eligible misses.
    static bool pc_solve(int n, const double* M, const double* b, double* x) {   // M: n x n (stride n), Gauss-Jordan with pivoting
        double m[3][4] = {};
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) m[i][j] = M[i * n + j];
            m[i][n] = b[i];
        }
        for (int col = 0; col < n; ++col) {
            int piv = col;
            for (int r = col + 1; r < n; ++r)
                if (std::fabs(m[r][col]) > std::fabs(m[piv][col])) piv = r;
            if (std::fabs(m[piv][col]) < 1e-12) return false;
            for (int j = 0; j <= n; ++j) std::swap(m[col][j], m[piv][j]);
            for (int r = 0; r < n; ++r)
                if (r != col) {
                    const double f = m[r][col] / m[col][col];
                    for (int j = col; j <= n; ++j) m[r][j] -= f * m[col][j];
                }
        }
        for (int i = 0; i < n; ++i) x[i] = m[i][n] / m[i][i];
        return true;
    }
    static void pc_sample(PcFit& f, int n_c, int n_p, double cpu_ms, double gpu_ms) {
        constexpr double lam = 0.995;
        if (n_c > 0) {
            const double x[3] = {1.0, (double) n_c, (double) n_p};
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) f.A[i * 3 + j] = lam * f.A[i * 3 + j] + x[i] * x[j];
                f.B[i] = lam * f.B[i] + x[i] * cpu_ms;
            }
            if (++f.nc >= 16) {
                double s[3];
                if (pc_solve(3, f.A, f.B, s)) {
                    f.a = s[0];
                    f.c = s[1];
                    f.d = s[2];
                    f.cok = true;
                }
            }
        }
        const double y[2] = {1.0, (double) n_p};
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) f.C[i * 2 + j] = lam * f.C[i * 2 + j] + y[i] * y[j];
            f.D[i] = lam * f.D[i] + y[i] * gpu_ms;
        }
        if (++f.ng >= 16) {
            double s[2];
            if (pc_solve(2, f.C, f.D, s)) {
                f.g0 = s[0];
                f.g = s[1];
                f.gok = true;
            }
        }
    }
    // mt[n] for a layer: the m in [0, n] minimizing max(GPU(m), CPU(n - m, m)), CPU(k, m) = a + c k + d m (0 with no CPU pick), GPU(m) = g0 + g m;
    // the fixed rule (m = 1 from 2 eligible misses) until both fits are ready
    void pc_table(size_t il, int* mt) const {
        const PcFit& f = pc_fit[il];
        for (int n = 0; n <= kPicks; ++n) {
            if (!(f.cok && f.gok)) {
                mt[n] = n >= 2 ? 1 : 0;
                continue;
            }
            int best = 0;
            double bt = 1e300;
            for (int k = 0; k <= n; ++k) {
                const double cpu = n - k > 0 ? f.a + f.c * (n - k) + f.d * k : 0.0;
                const double t = std::max(cpu, f.g0 + f.g * k);
                if (t < bt - 1e-9) {
                    bt = t;
                    best = k;
                }
            }
            mt[n] = best;
        }
    }
    void pcie_upload_mt() {
        std::vector<int> mt(L.size() * 9, 0);
        for (size_t il = 0; il < L.size(); ++il) pc_table(il, &mt[il * 9]);
        (void) cudaMemcpyAsync(pc_mt, mt.data(), mt.size() * sizeof(int), cudaMemcpyHostToDevice, devs[0].st);
    }
    // after the ring's start (DS4_PCIE_BALANCE=1): the staging, the flags, the tables; off with a reason otherwise
    void pcie_init() {
        const char* v = std::getenv("DS4_PCIE_BALANCE");
        if (v == nullptr || std::atoi(v) != 1) return;
        if (!ring_on || store == nullptr) {
            std::fprintf(stderr, "ds4: DS4_PCIE_BALANCE: off (no ring or RAM store)\n");
            return;
        }
        if (devs.size() != 1) {
            std::fprintf(stderr, "ds4: DS4_PCIE_BALANCE: off (more than one device)\n");
            return;
        }
        size_t blob = 0, nexp = 0;
        for (const Layer& l : L) {
            if (l.mtp) continue;
            if (l.nm != 1) {
                std::fprintf(stderr, "ds4: DS4_PCIE_BALANCE: off (a trunk layer's experts are in a group)\n");
                return;
            }
            blob = std::max(blob, l.blob);
            nexp = std::max(nexp, (size_t) l.n_exp);
        }
        if (blob == 0 || nexp == 0) return;
        blob = (blob + 255) & ~(size_t) 255;
        cudaSetDevice(devs[0].id);
        std::string err;
        const bool ok = cudaMalloc((void**) &pc_stage, 2 * kPicks * blob) == cudaSuccess && halloc(pc_hstage, 2 * kPicks * blob, err) &&
                        hmap(pc_done, 2, err) && cudaMalloc((void**) &pc_need, sizeof(int)) == cudaSuccess &&
                        cudaMalloc((void**) &pc_wait, sizeof(unsigned long long) * (2 * kPcSlots + 1)) == cudaSuccess &&
                        cudaMalloc((void**) &pc_mt, sizeof(int) * L.size() * 9) == cudaSuccess &&
                        cudaMalloc((void**) &pc_el, L.size() * nexp) == cudaSuccess && cudaMalloc((void**) &pc_err, sizeof(int)) == cudaSuccess;
        if (!ok) {
            (void) cudaGetLastError();
            std::fprintf(stderr, "ds4: DS4_PCIE_BALANCE: off (the staging would not allocate: %.2f GB)\n", 2.0 * kPicks * (double) blob / 1e9);
            return;
        }
        (void) cudaMemset(pc_need, 0, sizeof(int));
        (void) cudaMemset(pc_err, 0, sizeof(int));
        if (cudaStreamCreateWithFlags(&pc_st, cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            std::fprintf(stderr, "ds4: DS4_PCIE_BALANCE: off (the copy stream would not create)\n");
            return;
        }
        (void) cudaMemset(pc_wait, 0, sizeof(unsigned long long) * (2 * kPcSlots + 1));
        (void) cudaMemset(pc_el, 0, L.size() * nexp);
        pc_blob = blob;
        pc_nexp = nexp;
        pc_fit.assign(L.size(), PcFit{});
        pc_done[0] = pc_done[1] = 0u - 1u;   // (a flag below every seq: a use waits for its own copy's flag, seq 0 included)
        pc_el_h.assign(L.size() * nexp, 0);
        int khz = 0;
        if (cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, devs[0].id) == cudaSuccess && khz > 0) pc_khz = khz;
        pcie_upload_mt();
        pc_maxcyc = (long long) (0.05 * (double) pc_khz * 1000.0);   // 50 ms of SM cycles
        pc_th = std::thread([this] { pc_loop(); });
        pcie_on = true;
        std::fprintf(stderr, "ds4: DS4_PCIE_BALANCE: on (the misses the store holds may take a PCIe copy; staging %.2f GB)\n",
                     2.0 * kPicks * (double) blob / 1e9);
    }
    // the window's end (host thread): the uses whose MoE ended are read (their waits, their times: the fits), the store's residency is mirrored to
    // the device, the tables are refreshed
    void pcie_window() {
        std::vector<PcUse> done;
        if (cudaStreamSynchronize(devs[0].st) != cudaSuccess) (void) cudaGetLastError();   // (the window's work is done: the reads below are safe)
        {
            int errs = 0;
            (void) cudaMemcpy(&errs, pc_err, sizeof(int), cudaMemcpyDeviceToHost);
            if (errs > 0) {
                pc_timeouts += (uint64_t) errs;
                std::fprintf(stderr, "ds4: DS4_PCIE_BALANCE: ERROR: %d copy wait(s) passed their %.0f ms bound (the picks taken over PCIe in them are wrong)\n",
                             errs, 1000.0 * (double) pc_maxcyc / ((double) pc_khz * 1000.0));
                (void) cudaMemset(pc_err, 0, sizeof(int));
            }
        }
        {
            std::lock_guard<std::mutex> lk(pc_mu);
            for (size_t i = 0; i < pc_uses.size();) {
                if (cudaEventQuery(pc_uses[i].t1) == cudaSuccess) {   // (the uses finish in order)
                    done.push_back(pc_uses[i]);
                    pc_uses.erase(pc_uses.begin() + (long) i);
                } else
                    ++i;
            }
        }
        if (!done.empty()) {
            std::vector<unsigned long long> wv(2 * kPcSlots + 1, 0ull);
            (void) cudaMemcpy(wv.data(), pc_wait, wv.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
            for (const PcUse& u : done) {
                float ms = 0.0f;
                (void) cudaEventElapsedTime(&ms, u.t0, u.t1);
                const double wait_ms = (double) wv[(size_t) u.par * kPcSlots + u.idx] / (double) pc_khz;
                if (u.n_p > 0) {
                    if (wait_ms > 0.1) ++pc_late;
                    else ++pc_landed;
                }
                pc_m_sum += (uint64_t) u.n_p;
                ++pc_m_n;
                pc_sample(pc_fit[(size_t) u.layer], u.cpu_ms >= 0.0 ? u.n_c : 0, u.n_p, u.cpu_ms >= 0.0 ? u.cpu_ms : 0.0, (double) ms);
                if (u.prev != nullptr) cudaEventDestroy(u.prev);   // (the previous use ended: its event is done with)
                cudaEventDestroy(u.t0);
            }
            pcie_upload_mt();
        }
        // the store's residency for the device's copy sources
        for (size_t il = 0; il < L.size(); ++il) {
            const Layer& l = L[il];
            if (l.mtp) continue;
            for (int e = 0; e < l.n_exp; ++e) pc_el_h[il * pc_nexp + (size_t) e] = store->find((int) il, e) >= 0 ? 1 : 0;
        }
        (void) cudaMemcpyAsync(pc_el, pc_el_h.data(), pc_el_h.size(), cudaMemcpyHostToDevice, devs[0].st);
    }
    // serve thread (no CUDA call): the copies of this use's PCIe picks, into this use's staging. A blob the store holds is pinned for the copy
    // (released once its flag is seen); else the layer's host parts are built (pc_hstage). The copy waits for the previous use's MoE end.
    void pcie_enqueue(int li, const Req& r, unsigned seq) {
        const int par = li & 1;
        for (size_t i = 0; i < pc_pins.size();) {   // the pins of the copies that landed
            if ((int) (*(volatile unsigned*) pc_pins[i].flag - pc_pins[i].seq) >= 0) {
                const std::vector<char> one(1, 1);
                store->release(pc_pins[i].layer, &pc_pins[i].expert, 1, one);
                pc_pins.erase(pc_pins.begin() + (long) i);
            } else
                ++i;
        }
        bool any = false;
        for (int i = 0; i < L[(size_t) li].k_exp && i < kPicks; ++i) any = any || r.pcie[0][i] != 0;
        if (!any) return;
        cudaEvent_t prev = nullptr;
        {
            std::lock_guard<std::mutex> lk(pc_mu);
            for (size_t i = pc_uses.size(); i-- > 0;)
                if (pc_uses[i].layer == li && pc_uses[i].seq == seq) {
                    prev = pc_uses[i].prev;
                    break;
                }
        }
        Layer& l = L[(size_t) li];
        for (int i = 0; i < l.k_exp && i < kPicks; ++i) {
            if (!r.pcie[0][i]) continue;
            const int e = r.ids[0][i];
            if (e < 0 || e >= l.n_exp) continue;
            uint8_t* dst = pc_stage + (size_t) (par * kPicks + i) * pc_blob;
            const uint8_t* src = nullptr;
            int pin = -1;
            if (store->find(li, e) >= 0) {   // a hit: pinned now (begin does not read a resident slot)
                std::vector<char> ok;
                std::vector<int> sl;
                store->begin(li, &e, 1, ok, sl);
                if (sl[0] >= 0 && store->find(li, e) == sl[0] && store->loaded(sl[0])) {
                    src = store->blob(sl[0]);
                    pin = sl[0];
                } else if (sl[0] >= 0) {
                    const std::vector<char> one(1, 1);
                    store->release(li, &e, 1, one);
                }
            }
            if (src == nullptr && !l.hh.empty() && l.hh[(size_t) e][0] != nullptr) {   // the layer's host parts (the store lost it)
                uint8_t* hs = pc_hstage + (size_t) (par * kPicks + i) * pc_blob;
                parts_to_blob(l, l.hh[(size_t) e], hs);
                src = hs;
            }
            RingItem it;
            it.pc = true;
            it.layer = li;
            it.expert = e;
            it.bytes = l.blob;
            it.src = src;   // (null: zeros, so the device computes nothing wrong and never waits forever)
            it.dst_dev = (unsigned long long) (uintptr_t) dst;
            it.pc_flag = &pc_done[par];
            it.pc_seq = seq;
            it.wait_ev = prev;
            {
                std::lock_guard<std::mutex> qk(pc_qmu);
                pc_q.push_back(it);
            }
            pc_qcv.notify_one();
            if (pin >= 0) pc_pins.push_back({li, e, pin, &pc_done[par], seq});
            ++pc_sent;
        }
    }
    // serve thread, at the publish: the use's counts (the CPU lane's picks, the PCIe picks, the eligible ones) and its CPU time
    void pcie_publish(int li, const Req& r, unsigned seq, int n_c, std::chrono::steady_clock::time_point t0) {
        const double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        int n_p = 0;
        for (int i = 0; i < L[(size_t) li].k_exp && i < kPicks; ++i) n_p += r.pcie[0][i] != 0;
        std::lock_guard<std::mutex> lk(pc_mu);
        for (size_t i = pc_uses.size(); i-- > 0;)
            if (pc_uses[i].layer == li && pc_uses[i].seq == seq) {
                pc_uses[i].n_c = n_c;
                pc_uses[i].n_p = n_p;
                pc_uses[i].cpu_ms = cpu_ms;
                break;
            }
    }
    void pcie_print() {
        int ready = 0;
        for (const PcFit& f : pc_fit) ready += f.cok && f.gok ? 1 : 0;
        std::fprintf(stderr,
                     "ds4: request: pcie-balance: %llu picks sent, %llu landed in time, %llu late (waited > 0.1 ms), %llu copies failed, "
                     "last m mean %.2f per use, fits ready %d of %zu, timeouts %llu\n",
                     (unsigned long long) pc_sent, (unsigned long long) pc_landed, (unsigned long long) pc_late, (unsigned long long) pc_fail,
                     pc_m_n ? (double) pc_m_sum / (double) pc_m_n : 0.0, ready, pc_fit.size(), (unsigned long long) pc_timeouts);
    }
    void card_init() {
        card_n.assign(L.size(), 0);
        for (size_t il = 0; il < L.size(); ++il)
            for (int e = 0; e < L[il].n_exp && e < (int) L[il].slot.size(); ++e) card_n[il] += L[il].slot[(size_t) e] >= 0;
    }
    // the card's bucket of a layer's count of card-held experts: 0 under 8, 1 under 12, 2 under 20, 3 from there on
    static int card_bucket(int n) { return n < 8 ? 0 : n < 12 ? 1 : n < 20 ? 2 : 3; }
    // STRATA_LA_TAIL_READ=3: the probability that a guess (layer j, expert e, rank i >= the floor) would stay on the CPU lane (its stand-in
    // failing): the expert's own rate once it has 8 outcomes; else the rate of the layer's current card bucket if that bucket has 16 samples;
    // else the layer's pooled rate for the rank (0.5 until sampled). Serve thread (ahead_ask).
    float tail_pred(int j, int e, int i) const {
        const uint8_t* c = tail_efail[(size_t) j].data() + 2 * (size_t) e;
        if (c[0] + c[1] >= 8) return (float) c[1] / (float) (c[0] + c[1]);
        const int b = card_bucket(card_n[(size_t) j]);
        if (tail_bcount[(size_t) j][(size_t) b] >= 16) return tail_sfail[(size_t) j][(size_t) b * kAhead1 + (size_t) i];
        return tail_pool[(size_t) j][(size_t) i];
    }
    // STRATA_LA_TAIL_READ=3: one pick's stand-in outcome (sub 1 or 2) at rank i >= the floor, of the router's expert orig in layer li, under the
    // layer's card bucket at this token's routing (card_n read now). Serve thread.
    void tail_learn(int li, int orig, int i, unsigned char sub) {
        const float x = sub == 2 ? 1.0f : 0.0f;
        const size_t b = (size_t) card_bucket(card_n[(size_t) li]);
        float& s = tail_sfail[(size_t) li][b * kAhead1 + (size_t) i];
        s += (x - s) / 64.0f;
        float& p = tail_pool[(size_t) li][(size_t) i];
        p += (x - p) / 64.0f;
        ++tail_bcount[(size_t) li][b];
        uint8_t* c = tail_efail[(size_t) li].data() + 2 * (size_t) orig;
        const int k = sub == 2 ? 1 : 0;
        if (c[k] == 255) {   // (saturating: both halved, the ratio kept)
            c[0] >>= 1;
            c[1] >>= 1;
        }
        ++c[k];
        ++tail_off;
        if (sub == 2) ++tail_fail;
    }
    // STRATA_LA_TAIL_READ=3: the read threshold follows the store's read queue (host thread, once per window): above half its limit it rises
    // 0.02 (to 0.95), below a quarter it falls 0.02 (to 0.05).
    void tail_adapt() {
        if (!tail3_on || !store) return;
        const size_t d = store->io_depth(), lim = store->io_limit();
        float t = tail_thr.load(std::memory_order_relaxed);
        if (2 * d > lim) t = std::min(0.95f, t + 0.02f);
        else if (4 * d < lim) t = std::max(0.05f, t - 0.02f);
        tail_thr.store(t, std::memory_order_relaxed);
    }
    void tail_print() const {
        double sum = 0.0;
        size_t n = 0;
        for (size_t il = 0; il < L.size(); ++il)
            if (!L[il].mtp) {
                sum += (double) card_n[il];
                ++n;
            }
        std::fprintf(stderr,
                     "ds4: request: tail-read3: thr %.2f, read %llu of %llu rank>=floor guesses, stand-in failed %.0f%% of off-card picks at ranks >= floor, "
                     "card %.1f experts per layer (mean)\n",
                     (double) tail_thr.load(std::memory_order_relaxed), (unsigned long long) tail_gr, (unsigned long long) tail_g,
                     tail_off != 0 ? 100.0 * (double) tail_fail / (double) tail_off : 0.0, n ? sum / (double) n : 0.0);
    }
    // the learner's stage for trunk layer l on its stream s (a decode token, after the router's GEMV): its label, then for each
    // distance the next layer's plain logits on this layer's FFN input (rows of glog_a) and the learner's forward, which corrects them
    void la_stage(Dev& d, const Layer& l, cudaStream_t s) {
        la::label(l.il, d.glog, 1, s);
        for (int dd = 0; dd < la::kNd; ++dd) {
            const int dist = la::kDist[dd];
            if (l.il + dist >= g.nl) break;
            const Layer& n = L[(size_t) (l.il + dist)];
            float* gl = d.glog_a + (size_t) dd * kWin * 1024;
            gemv_f32(n.gate_w, d.x, n.n_exp, g.dim, 1, gl, 1024, s);
            la::forward(l.il, dist, d.x, gl, 1, s);
        }
    }
    void la_save() {
        if (!la_on) return;
        cudaSetDevice(devs[(size_t) L[0].dev].id);
        std::string msg;
        if (!la::save(la_path.c_str(), msg)) std::fprintf(stderr, "ds4: look-ahead learner: not saved to %s (%s)\n", la_path.c_str(), msg.c_str());
    }

    // the caches' row bytes, packed as DeepSeek keeps them (ds4_kernels.cuh): the window ring's (FP8), the compressed
    // KV's (FP4 + E4M3 scales), the index keys' (FP4 + power-of-two scales)
    size_t win_rb() const { return kv_row_bytes(kKvFp8, g.hd); }
    size_t ckv_rb() const { return kv_row_bytes(kKvFp4, g.hd); }
    size_t ik_rb() const { return kv_row_bytes(kKvFp4p, g.ix_hd); }

    // The chunked prompt's first GEMM of each kind pays the BLAS library's start (its handle's heuristics, the code objects of its
    // kernels loaded on first use): ~1 s of hipModuleLoad plus ~2.5 s of library time on the R9700 (rocprofv3), 1-2 s on CUDA, once a
    // process - 3.6 s on the first prompt that went through the flow, measured as 4.9 s for a 25-token pass against 1.0 s for the
    // next one.  Paid here instead, at load, on a thread beside the store's read: the chunk GEMMs on tiny inputs into the chunk's own
    // scratch buffers (the mHC mix GEMM in F32, the FP16 GEMM the projections and the indexer weights use) - no engine state is
    // touched (heat, profile, stats, positions, KV), so the answers are what they were.  DS4_WARM=0 turns it off.
    void warm_flow() {
        const int T = 16, D = g.dim, hcd = g.hc * g.dim, n_mix = (2 + g.hc) * g.hc;
        const float one = 1.0f, zero = 0.0f;
        for (size_t di = 0; di < chunks.size(); ++di) {
            if (!chunks[di] || chunks[di]->blas == nullptr) continue;
            Chunk& c = *chunks[di];
            if (c.C < T) continue;
            cudaSetDevice(devs[di].id);
            (void) cublasSgemm(c.blas, CUBLAS_OP_T, CUBLAS_OP_N, n_mix, T, hcd, &one, c.h, hcd, c.h, hcd, &zero, c.mix, 32);
            const int ns[2] = {256, 32};
            for (int n : ns)
                (void) cublasGemmEx(c.blas, CUBLAS_OP_T, CUBLAS_OP_N, n, T, D, &one, c.w16, CUDA_R_16F, D, c.x16, CUDA_R_16F, D, &zero,
                                    c.y, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            (void) cudaStreamSynchronize(devs[di].st);
            (void) cudaGetLastError();
        }
    }
    // The warm-up runs once the model is loaded, on a thread of its own: HIP serialises the BLAS start with the store's page-locked
    // arena (measured: beside the store's read it finished only when the read did, 21 s, and load still grew by its 3.5 s), so
    // it cannot hide inside the load; after it, a person typing gives it the seconds it needs.  A chunked pass that starts first
    // waits for it (warm_mu) - never later than that pass would have been without it - and a warm-up that finds the flow already
    // used does nothing.  DS4_WARM=0 turns it off.
    std::mutex warm_mu;
    std::atomic<bool> flow_used{false};
    std::thread warm_bg;
    void start_warm() {
        if (chunk <= 0 || (std::getenv("DS4_WARM") && std::atoi(std::getenv("DS4_WARM")) == 0)) {
            if (lend_on) lend_request();   // (DS4_LEND: no warm-up to wait for: the first fill now)
            return;
        }
        warm_bg = std::thread([this] {
            std::lock_guard<std::mutex> lk(warm_mu);
            if (flow_used.load() || quit.load()) return;
            const double tw = now_ms();
            warm_flow();   // (it writes the chunk buffers: the arena's fills start after it)
            if (o.verbose) std::fprintf(stderr, "ds4: prompt path warmed up in %.0f ms\n", now_ms() - tw);
            vram_reserve_check_tower();   // (everything the load takes is taken now: what is free is what a picture turn gets)
            if (lend_on) lend_request();
        });
    }
    // A lazy picture tower (in host memory between pictures) takes its graphics memory for a picture turn from what is free at rest.  The load-end
    // learner (vram_reserve_learn) measures before the warm-up and counts the ring's slots back as free, so a reserve learned without pictures can
    // leave less than the tower needs once everything is up (RTX 3060, 920 MiB reserve: 147-183 MiB free at rest, 319 + 192 MiB needed; a picture turn
    // then failed to allocate).  Measured here, after the warm-up: a shortfall raises the learned reserve by the shortfall and 128 MiB for the next
    // start, the same step the load-end learner takes.  The ring also keeps that much free when it is sized (ring_setup), so the next start needs no
    // more than it.
    void vram_reserve_check_tower() {
        if (!(o.vision_lazy && vt.lazy()) || o.reserve_set || devs.empty()) return;
        if (tower_can_borrow()) {
            std::fprintf(stderr, "ds4: the picture tower runs in the chunked pass's arena (%.0f MiB of %.0f MiB): no VRAM is kept free for it\n",
                         (double) (vt.device_bytes() >> 20), (double) (lend_bytes >> 20));
            return;
        }
        size_t fr = 0, tot = 0;
        cudaSetDevice(devs[0].id);
        if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        const int64_t free_mib = (int64_t) (fr >> 20);
        // (half the margin must be there at rest: the ring left the whole margin free when it was sized, and the load took ~30 MiB after that;
        // the margin is for what an encode takes besides the tower's own buffers)
        const int64_t need = (int64_t) (vt.device_bytes() >> 20) + VisionTower::kLazyMargin / 2;
        if (free_mib >= need) return;
        auto m = vram_reserve_read();
        const std::string key = vram_reserve_key();
        const int64_t old = m.count(key) != 0 ? m[key] : o.reserve_mib;
        const int64_t now = old + (need - free_mib) + 128;
        m[key] = now;
        const std::string path = o.pack + "/vram-reserve.txt", tmp = path + ".tmp";
        bool wrote_ok = false;
        {
            std::ofstream f(tmp, std::ios::trunc);
            for (const auto& kv : m) f << kv.first << " " << kv.second << "\n";
            f.close();   // (the close is checked too: a full disk can fail there)
            wrote_ok = static_cast<bool>(f);   // a write that failed (a full disk) must not replace the good file with a short one
        }
        std::error_code ec;
        if (wrote_ok) std::filesystem::rename(tmp, path, ec);
        if (!wrote_ok || ec) std::filesystem::remove(tmp, ec);   // (a temp file a failed rename leaves goes too)
        std::fprintf(stderr, "ds4: the picture tower needs %lld MiB free at rest (%lld + %lld) and %lld MiB are free: the next start keeps %lld MiB (was %lld)\n",
                     (long long) need, (long long) (vt.device_bytes() >> 20), (long long) VisionTower::kLazyMargin / 2, (long long) free_mib, (long long) now,
                     (long long) old);
    }
    // ---- the chunked prompt path
    size_t x_cap() const { return (size_t) std::max<int>(kWin, chunk + 2); }   // a window's / chunk's new source rows
    size_t chunk_hand_bytes() const {
        return (size_t) chunk * ((size_t) g.hc * g.dim * 4 + 8 * 4 + topk_stride() * 4 + cand_stride() * 4);
    }

    // the staging ring's size (MB) for the experts a chunk streams from the CPU lane: 400 where a good part of them are
    // streamed; 16 where the cards hold most of the experts (they are within 30% of fitting) (a 4-card box) - the ring's VRAM is then worth more
    // as expert slots, and the decode after a prompt keeps the windowed path's speed (R9700 x4: 29.6 -> 31.7 tok/s)
    // The share of the routed experts the GPUs can hold, from what is known at layout (their free memory less the reserve, the
    // prompt path's buffers and the dense weights; the trunk's experts only when no drafter is loaded): 1 = all of them.
    double gpu_expert_share(double* exp_out = nullptr, double* room_out = nullptr, double* other_out = nullptr) const {
        double exp_b = 0, other_b = 0, room = 0;
        for (const auto& kt : pk.t) {
            const std::string& n = kt.first;
            if (n.find(".engram.embed.") != std::string::npos || n.rfind("vision.", 0) == 0 || n == "embed.weight" ||
                (!o.dspark && n.rfind("mtp.", 0) == 0))
                continue;
            (n.find(".ffn.experts.") != std::string::npos ? exp_b : other_b) += (double) kt.second.bytes;
        }
        for (const Dev& d : devs)
            room += std::max(0.0, (double) d.free0 - (double) ((size_t) o.reserve_mib << 20) - 1.5 * (1 << 30)) * o.vram_experts;
        if (exp_out) *exp_out = exp_b;
        if (room_out) *room_out = room;
        if (other_out) *other_out = other_b;
        return exp_b > 0 ? std::min(1.0, std::max(0.0, room - other_b) / exp_b) : 1.0;
    }
    size_t ring_mb_auto() const {
        double exp_b = 0, other_b = 0, room = 0;
        const double share = gpu_expert_share(&exp_b, &room, &other_b);
        // One rule for the staging ring (ds4_experts_rule.hpp: staging_ring_mb): 16 MB where the cards hold the experts, a small
        // ring from each device's room where they hold most of them (4 x R9700), the larger streamed ring from the summed room on a
        // unified-memory GPU (Strix Halo: 400 -> 1200 MB) and where the cards hold under half.  DS4_RING_MB overrides.
        bool unified = false;
        for (const Dev& d : devs) {
            cudaDeviceProp ip{};
            if (cudaGetDeviceProperties(&ip, d.id) == cudaSuccess && ip.integrated != 0) unified = true;
        }
        const size_t mb = (size_t) strata::ds4::staging_ring_mb(exp_b > 0 ? share : 0.0, room, (int) devs.size(), unified, rdna4(), defaults_026());
        if (o.verbose)
            std::fprintf(stderr, "ds4: staging ring: experts %.1f GB, VRAM room %.1f GB, dense %.1f GB -> %d MB\n", exp_b / 1e9,
                         room / 1e9, other_b / 1e9, (int) mb);
        return mb;
    }
    bool slab_auto_grew_ = false, slab_force_base_ = false;   // the automatic attention slab: grew this try / must not grow (it did not fit)
    bool alloc_chunks(std::string& err) {
        slab_auto_grew_ = false;
        chunks.resize(devs.size());
        const int D = g.dim, H = g.hc, HD = g.hd;
        const int cols = (pk.eg_ngram - 1) * pk.eg_heads, ehd = pk.eg_hd;
        for (size_t di = 0; di < devs.size(); ++di) {
            Dev& d = devs[di];
            cudaSetDevice(d.id);
            chunks[di] = std::make_unique<Chunk>();
            Chunk& c = *chunks[di];
            const int nm = (int) groups[(size_t) d.grp].mem.size();
            const int NHL = g.heads / head_members(nm), HQ = NHL * HD, OG = g.o_groups / head_members(nm);
            int FF = 0, ff0_ = 0;
            split128(g.ff, nm, 0, ff0_, FF);   // (the widest member's share: member 0 takes the odd blocks)
            const size_t C = (size_t) chunk;
            c.C = chunk;
            // the base slab: STRATA_DS4_A_MB megabytes of q.  Every dense GEMM of a layer is issued once a slab, so the slab width divides
            // the prompt's dense weight traffic.  A unified-memory GPU (Strix Halo, main 3133160ed) takes 32 MB: measured 8 -> 32 MB took
            // its 32K prompt 325.89 -> 357.78 tok/s, 16K 315.01 -> 328.04, 8K +1.6%, 4K flat, decode unmoved.  A discrete card keeps 8 MB
            // (the 0.2.6 slab): its VRAM is the expert tier's, and on the RTX 5070 a bigger slab bought +2% prompt for -3% decode.
            // STRATA_DS4_A_MB overrides the base on any GPU (8 restores the old slab).
            bool unified = false;
            {
                cudaDeviceProp ip{};
                unified = cudaGetDeviceProperties(&ip, d.id) == cudaSuccess && ip.integrated != 0;
            }
            static const size_t a_mb_env = [] {
                const char* v = std::getenv("STRATA_DS4_A_MB");
                return (size_t) (v != nullptr ? std::max(1, std::atoi(v)) : 0);
            }();
            const size_t a_mb = strata::ds4::attn_slab_base_mb(unified, a_mb_env, defaults_026());
            c.A = std::max(64, (int) ((a_mb << 20) / (size_t) HQ) / 64 * 64);
            // DS4_ATTN_SLAB=N: the attention slab's rows.  The dense projections (q_b, wo_a/b) are dequantized and GEMM'd
            // once a slab, so a slab of 256 rows dequantizes the same weights 32 times for an 8K prompt (measured: the
            // dense dequant 916 ms of the 8K prompt, rocBLAS 867 ms); a larger slab costs VRAM for c.q/c.o and the oa
            // buffers (A * HQ x 4 bytes each).  0.2.7: unset = automatic (attn_slab_rows: up to 2048 rows where the buffers
            // take VRAM no expert would have used), 0 = the 0.2.6 rule above, N = that many rows.
            {
                int env = -1;
                if (const char* v = std::getenv("DS4_ATTN_SLAB")) env = std::max(0, std::atoi(v));
                if ((slab_force_base_ || unified || a_mb_env != 0) && env < 0) env = 0;   // (no automatic growth on a unified-memory GPU, or when STRATA_DS4_A_MB chose the base)
                // per row: c.q + c.o (float), c.o16 (half), c.oa (float), c.oa16 (half)
                const double bpr = (double) HQ * 10.0 + (double) OG * (double) g.o_lora * 6.0;
                double spare = 1e18;   // the expert tier off (--vram-experts 0): the buffers cost no expert
                double share = 0.0;    // the share of the routed experts the cards hold (0 with the tier off)
                if (o.vram_experts > 0.0) {
                    double exp_b = 0, room = 0, other_b = 0;
                    share = gpu_expert_share(&exp_b, &room, &other_b);
                    spare = (room - other_b - exp_b) / (double) std::max<size_t>(1, devs.size());
                }
                const int base = c.A;
                // one rule (ds4_experts_rule.hpp: attn_slab_rows): the chunk's whole slab (<= 1024 rows) where the cards hold half the
                // experts or more (4 x R9700, +9% prompt), up to 2048 rows where the VRAM is spare, the base otherwise
                c.A = strata::ds4::attn_slab_rows(env, chunk, base, spare, bpr, rdna4() ? share : 0.0, defaults_026());
                if (env < 0 && c.A > base) {
                    slab_auto_grew_ = true;
                    if (di == 0 && o.verbose) {
                        if (rdna4() && share >= 0.5)
                            std::fprintf(stderr, "ds4: attention slab %d rows (automatic: the cards hold %.0f%% of the experts; DS4_ATTN_SLAB=0 keeps %d)\n",
                                         c.A, share * 100.0, base);
                        else
                            std::fprintf(stderr, "ds4: attention slab %d rows (automatic: %.1f GB of VRAM to spare beyond the experts; DS4_ATTN_SLAB=0 keeps %d)\n",
                                         c.A, spare / 1e9, base);
                    }
                }
            }
            // (the indexer's slab: its scores rows are the context wide - about 64 MB of them)
            c.AI = std::max(32, std::min(128, (int) (((size_t) 64 << 20) / (((size_t) o.max_context + 64) * 4)) / 32 * 32));
            c.w16_elems = (size_t) 8 << 20;
            bool has_eg = false, has_first = false;
            size_t stride = 0;
            for (const Layer& l : L)
                for (int m = 0; m < l.nm; ++m)
                    if (member(l, m).dev == (int) di && !l.mtp) {
                        has_eg = has_eg || l.eg >= 0;
                        has_first = has_first || l.il == 0;
                        stride = std::max(stride, align256(unit(member(l, m))));
                    }
            const size_t A = (size_t) c.A, AI = (size_t) c.AI, ss = (size_t) o.max_context + 64;
            // (the chain as a function: DS4_LEND runs it twice on the arena, measure then carve)
            auto big = [&]() -> bool {
                return dalloc(d, c.h, C * H * D, err) && dalloc(d, c.x, C * D, err) && dalloc(d, c.acc, C * D, err) &&
                      dalloc(d, c.x16, C * D, err) && dalloc(d, c.qr, C * g.q_lora, err) &&
                      dalloc(d, c.qr16, C * g.q_lora, err) && dalloc(d, c.kvr, C * HD, err) &&
                      dalloc(d, c.ckr, C * HD, err) && dalloc(d, c.cgr, C * HD, err) &&
                      dalloc(d, c.latent, (C + 2) * HD, err) && dalloc(d, c.lat16, (C + 2) * HD, err) &&
                      dalloc(d, c.ikr, (C + 2) * g.ix_hd, err) && dalloc(d, c.ext, ((size_t) g.win + C) * HD, err) &&
                      dalloc(d, c.q, A * HQ, err) && dalloc(d, c.o, A * HQ, err) && dalloc(d, c.o16, A * HQ, err) &&
                      dalloc(d, c.oa, A * OG * g.o_lora, err) && dalloc(d, c.oa16, A * OG * g.o_lora, err) &&
                      dalloc(d, c.iq, AI * g.ix_heads * g.ix_hd, err) && dalloc(d, c.iw, C * 64, err) &&
                      dalloc(d, c.scores, AI * ss, err) && dalloc(d, c.bm, AI * bm_stride(), err) &&
                      dalloc(d, c.topk, C * topk_stride(), err) && dalloc(d, c.cand, C * cand_stride(), err) &&
                      dalloc(d, c.mix, C * 32, err) && dalloc(d, c.a_pre, C * 8, err) && dalloc(d, c.a_post, C * 8, err) &&
                      dalloc(d, c.a_comb, C * 64, err) && dalloc(d, c.f_pre, C * 8, err) &&
                      dalloc(d, c.f_post, C * 8, err) && dalloc(d, c.f_comb, C * 64, err) && dalloc(d, c.pre, C * 8, err) &&
                      dalloc(d, c.glog, C * 1024, err) && dalloc(d, c.ridx, C * kPicks, err) &&
                      dalloc(d, c.rw, C * kPicks, err) && dalloc(d, c.bounds, 2048, err) &&
                      dalloc(d, c.row_tok, C * kPicks, err) && dalloc(d, c.pos, C * kPicks, err) &&
                      dalloc(d, c.sg, C * FF, err) && dalloc(d, c.su, C * FF, err) && dalloc(d, c.sh16, C * FF, err) &&
                      dalloc(d, c.h16, (C + kH16Pad) * FF, err) && dalloc(d, c.y, C * D, err) && dalloc(d, c.w16, c.w16_elems, err) &&
                      (lend_measure || halloc(c.bounds_pin, 2048, err));   // (the measure pass allocates nothing)
            };
            // DS4_LEND: the chain's buffers of device 0 in one arena: measured, one cudaMalloc (its allocation is d.allocs' like the
            // others, freed with them), zeroed, then carved. An arena that does not allocate turns DS4_LEND off (said once) and the
            // chain takes its own buffers as it always did.
            bool arena = lend_on && di == 0;
            if (arena) {
                lend_bytes = lend_off = 0;
                lend_base = nullptr;
                lend_carve = lend_measure = true;
                (void) big();
                lend_carve = lend_measure = false;
                if (lend_bytes > 0 && cudaMalloc((void**) &lend_base, lend_bytes) == cudaSuccess) {
                    d.allocs.push_back(lend_base);
                    if (cudaMemsetAsync(lend_base, 0, lend_bytes, d.st) != cudaSuccess || cudaStreamSynchronize(d.st) != cudaSuccess) {
                        (void) cudaGetLastError();
                        err = "zeroing the chunk arena (" + std::to_string(lend_bytes >> 20) + " MiB)";
                        return false;
                    }
                    if (!lend_arena_said)
                        std::fprintf(stderr, "ds4: DS4_LEND: the chunked pass's buffers in one %.2f GB arena: experts in it while no prompt pass runs\n",
                                     (double) lend_bytes / 1e9);
                    lend_arena_said = true;
                } else {
                    (void) cudaGetLastError();
                    lend_base = nullptr;
                    lend_bytes = 0;
                    lend_on = false;
                    arena = false;
                    std::fprintf(stderr, "ds4: DS4_LEND: off (the chunk buffers' arena would not allocate)\n");
                }
            }
            lend_carve = arena;
            lend_off = 0;
            const bool ok = big();
            lend_carve = false;
            if (!ok) return false;
            if (has_first && !dalloc(d, c.emb, C * D, err)) return false;
            if (has_eg) {
                const size_t ES = 256, per = (size_t) cols * (ehd + ehd / 32);
                if (!dalloc(d, c.eg_x, ES * cols * ehd, err) || !dalloc(d, c.eg_x16, ES * cols * ehd, err) ||
                    !dalloc(d, c.eg_kv, ES * (H + 1) * D, err) || !dalloc(d, c.eg_rows, C * per, err))
                    return false;
            }
            if (stride > 0) {   // DS4_RING_MB (400) of slots in kParts batches
                const size_t mb = std::getenv("DS4_RING_MB") ? (size_t) std::atoi(std::getenv("DS4_RING_MB")) : ring_mb_auto();
                c.ring_stride = stride;
                c.ring_n = std::max(Chunk::kParts, (int) ((mb << 20) / stride) / Chunk::kParts * Chunk::kParts);
                if (!dalloc(d, c.ring, (size_t) c.ring_n * stride, err)) return false;
            }
            CK(cudaStreamCreateWithFlags(&c.cs, cudaStreamNonBlocking));
            for (int i = 0; i < Chunk::kParts; ++i) {
                CK(cudaEventCreateWithFlags(&c.filled[i], cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&c.freed[i], cudaEventDisableTiming));
            }
            if (cublasCreate(&c.blas) != CUBLAS_STATUS_SUCCESS || cublasSetStream(c.blas, d.st) != CUBLAS_STATUS_SUCCESS) {
                err = "cuBLAS on CUDA" + std::to_string(d.id);
                return false;
            }
            for (int sl = 0; sl < 2; ++sl) {
                if (d.mi == 0 && (!hmap(c.hand[sl], chunk_hand_bytes(), err) || !hmap(c.hand_flag[sl], 32, err))) return false;
                if (has_first && !halloc(c.emb_host[sl], C * D, err)) return false;
                if (has_eg && !halloc(c.eg_host[sl], C * pk.eg_layers * (size_t) cols * (ehd + ehd / 32), err)) return false;
                CK(cudaEventCreateWithFlags(&c.emb_ev[sl], cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&c.eg_ev[sl], cudaEventDisableTiming));
            }
            if (d.mi == 0 && !hmap(c.hand_ack, (size_t) 2 * 8 * 32, err)) return false;
        }
        return true;
    }

    // y[r][c] = x16[r] . W[:, c] (+ beta y) for r < rows: W reconstructed to FP16 in whole 128-column blocks, then the product.
    // The product prefers the engine's own RDNA3 WMMA kernel (src/prefill/wmma_gemm.cu) over hipBLAS: on gfx1151 hipBLAS
    // measures 4.97 TFLOPS at this call convention while that kernel measures 20-40 (BM 128 x BN 256, grouped tile order), and
    // the chunked prompt's dense GEMM is 11.1 s of a 4K prompt at the library's rate.  Same operands and the same values (the
    // k order differs, so it is rounding-level: the quality gate and the acceptance gate cover it); STRATA_DENSE_PFGEMM=0 keeps
    // hipBLAS for an A/B.
    bool gemm(Dev& d, Chunk& c, const x3::Mat& m, const uint16_t* x16, int ldx, int rows, float* y, int ldy, float beta,
              std::string& err) {
        if (rows <= 0) return true;
#if defined(STRATA_USE_HIP)   // (wmma_gemm.cu is part of the AMD builds only: a CUDA build has no such kernel and keeps cuBLAS)
        static const bool pf = strata::ds4::dense_pfgemm_default(env_tri("STRATA_DENSE_PFGEMM"), defaults_026());
#endif
        const int cols = std::max(128, (int) std::min<size_t>((size_t) m.n, c.w16_elems / (size_t) m.k) / 128 * 128);
        for (int c0 = 0; c0 < m.n; c0 += cols) {
            const int nc = std::min(cols, m.n - c0);
            if (m.fmt != 0) gg::rows(nc == m.n ? m : gg::view(m, c0, nc), c.w16, false, d.st);   // (a GGUF's)
            else x3::reconstruct_rows(nc == m.n ? m : x3::view(m, c0, nc), c.w16, false, d.st);
#if defined(STRATA_USE_HIP)
            if (pf && rows >= 64 && ((uintptr_t) x16 & 15u) == 0 &&
                strata_pf_gemm_f16_ld(x16, ldx, c.w16, m.k, y + c0, rows, nc, m.k, ldy, beta, d.st))
                continue;
#endif
            const float one = 1.0f;
            const cublasStatus_t st = cublasGemmEx(c.blas, CUBLAS_OP_T, CUBLAS_OP_N, nc, rows, m.k, &one, c.w16, CUDA_R_16F,
                                                   m.k, x16, CUDA_R_16F, ldx, &beta, y + c0, CUDA_R_32F, ldy,
                                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (st != CUBLAS_STATUS_SUCCESS) {
                err = "cublasGemmEx: status " + std::to_string((int) st);
                return false;
            }
        }
        return true;
    }
    // y[r][c] = alpha x16[r] . W[c] for F16 weights W [n][k] (the indexer's weights_proj)
    bool gemm_f16w(Chunk& c, const uint16_t* W, int n, int k, const uint16_t* x16, int ldx, int rows, float alpha,
                   float* y, int ldy, std::string& err) {
        const float zero = 0.0f;
        const cublasStatus_t st = cublasGemmEx(c.blas, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k, &alpha, W, CUDA_R_16F, k,
                                               x16, CUDA_R_16F, ldx, &zero, y, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F,
                                               CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            err = "cublasGemmEx (F16 weights): status " + std::to_string((int) st);
            return false;
        }
        return true;
    }
    // hc_mix over a chunk: the dots by an F32 GEMM, then the rms scale
    bool hc_mix_chunk(Dev& d, Chunk& c, const float* h, const float* fn, int T, float* mixes, std::string& err) {
        const int hcd = g.hc * g.dim, n_mix = (2 + g.hc) * g.hc;
#if defined(STRATA_METAL)
        if (!std::getenv("DS4_CHUNK_SGEMM")) {   // the window path's fused kernel: no F32 GEMM, no second pass
            hc_mix(h, fn, hcd, n_mix, T, g.eps, mixes, d.st);
            return true;
        }
#endif
        const float one = 1.0f, zero = 0.0f;
        if (cublasSgemm(c.blas, CUBLAS_OP_T, CUBLAS_OP_N, n_mix, T, hcd, &one, fn, hcd, h, hcd, &zero, mixes, 32) !=
            CUBLAS_STATUS_SUCCESS) {
            err = "cublasSgemm (mHC mixes)";
            return false;
        }
        hc_mix_scale(h, hcd, n_mix, T, g.eps, mixes, d.st);
        return true;
    }

    // expert e of l (on the CPU lane: its NH column parts) -> member m's VRAM copy at dst, in the GPU layout (the full
    // blob, or a group member's part), by DMA from the pinned parts on the copy stream (in place: from `src`, its file
    // region read into pinned staging)
    bool stream_expert(const Layer& l, int m, int e, uint8_t* dst, cudaStream_t cs, std::string& err,
                       const uint8_t* src = nullptr) {
        if (l.lay.fmt == gg::kFmtMXFP4) {   // the blob, or member m's rows / blocks: from `src` (the expert read into
            // pinned staging as its blob) or from the file's mapping
            auto mat_r = [&](int r) { return src != nullptr ? src + l.lay.trellis[r] : mx_mat(l, e, r); };
            bool ok = true;
            if (l.nm == 1) {
                if (src != nullptr)
                    ok = cudaMemcpyAsync(dst, src, l.blob, cudaMemcpyHostToDevice, cs) == cudaSuccess;
                else
                    for (int r = 0; r < 3; ++r)
                        ok = ok && cudaMemcpyAsync(dst + l.lay.trellis[r], mat_r(r), mx_part_bytes(l, r),
                                                   cudaMemcpyHostToDevice, cs) == cudaSuccess;
            } else {
                const int ffh = g.ff / l.nm;
                const size_t gr = gg::type_row_bytes(gg::expert_type(l.lay, 0), g.dim),
                             dr = gg::type_row_bytes(gg::expert_type(l.lay, 2), g.ff),
                             dh = gg::type_row_bytes(gg::expert_type(l.lay, 2), ffh);
                for (int r = 0; r < 2; ++r)
                    ok = ok && cudaMemcpyAsync(dst + l.hlay.trellis[r], mat_r(r) + (size_t) m * ffh * gr,
                                               (size_t) ffh * gr, cudaMemcpyHostToDevice, cs) == cudaSuccess;
                ok = ok && cudaMemcpy2DAsync(dst + l.hlay.trellis[2], dh, mat_r(2) + (size_t) m * dh, dr, dh,
                                             (size_t) g.dim, cudaMemcpyHostToDevice, cs) == cudaSuccess;
            }
            if (!ok) err = "streaming layer " + std::to_string(l.il) + " expert " + std::to_string(e) + " failed";
            return ok;
        }
        const auto& parts = l.hh[(size_t) e];
        const int D = g.dim, FF = g.ff;
        auto cp2 = [&](uint8_t* d0, size_t dp, const uint8_t* s0, size_t sp, size_t w, size_t h) {
            return cudaMemcpy2DAsync(d0, dp, s0, sp, w, h, cudaMemcpyHostToDevice, cs) == cudaSuccess;
        };
        auto cp = [&](uint8_t* d0, const uint8_t* s0, size_t n) {
            return cudaMemcpyAsync(d0, s0, n, cudaMemcpyHostToDevice, cs) == cudaSuccess;
        };
        bool ok = true;
        if (NH == 1) {   // one part: the whole expert in exllamav3's layout, its pieces at hl's offsets
            const uint8_t* p = src != nullptr ? src : parts[0];
            if (l.nm == 1) {
                for (int r = 0; r < 3; ++r)
                    ok = ok && cp(dst + l.lay.trellis[r], p + l.hl.trellis[r], l.piece_bytes[r][0]) &&
                         cp(dst + l.lay.suh[r], p + l.hl.suh[r], (size_t) l.hl.k[r] * 2) &&
                         cp(dst + l.lay.svh[r], p + l.hl.svh[r], (size_t) l.hl.n[r] * 2);
            } else {   // member m's part (its FFN columns [f0, f0 + fn)), cut as blob_to_half cuts a blob
                const Layer& x = member(l, m);
                const int f0 = x.ff0, fn = x.ffn;
                for (int r = 0; r < 2; ++r) {
                    const size_t tile = (size_t) 32 * l.lay.K[r], nt = (size_t) FF / 16, nth = (size_t) fn / 16;
                    ok = ok && cp2(dst + x.hlay.trellis[r], nth * tile, p + l.hl.trellis[r] + (size_t) (f0 / 16) * tile,
                                   nt * tile, nth * tile, (size_t) D / 16) &&
                         cp(dst + x.hlay.suh[r], p + l.hl.suh[r], (size_t) D * 2) &&
                         cp(dst + x.hlay.svh[r], p + l.hl.svh[r] + (size_t) f0 * 2, (size_t) fn * 2);
                }
                const size_t row = (size_t) (D / 16) * 32 * l.lay.K[2];
                ok = ok && cp(dst + x.hlay.trellis[2], p + l.hl.trellis[2] + (size_t) (f0 / 16) * row,
                              (size_t) (fn / 16) * row) &&
                     cp(dst + x.hlay.suh[2], p + l.hl.suh[2] + (size_t) f0 * 2, (size_t) fn * 2) &&
                     cp(dst + x.hlay.svh[2], p + l.hl.svh[2], (size_t) D * 2);
            }
        } else if (l.nm == 1) {   // the full blob: each matrix's columns from the two parts side by side
            for (int r = 0; r < 3; ++r) {
                const size_t tile = (size_t) 32 * l.lay.K[r];
                const int k = l.hl.k[r], nh = l.hl.n[r];   // part: k x nh
                for (int X = 0; X < 2; ++X) {
                    ok = ok && cp2(dst + l.lay.trellis[r] + (size_t) X * (nh / 16) * tile, (size_t) (2 * nh / 16) * tile,
                                   parts[(size_t) X] + l.hl.trellis[r], (size_t) (nh / 16) * tile, (size_t) (nh / 16) * tile,
                                   (size_t) (k / 16));
                    ok = ok && cp(dst + l.lay.svh[r] + (size_t) X * nh * 2, parts[(size_t) X] + l.hl.svh[r], (size_t) nh * 2);
                }
                ok = ok && cp(dst + l.lay.suh[r], parts[0] + l.hl.suh[r], (size_t) k * 2);
            }
        } else {   // member m (FFN columns [f0, f0 + fn)): gate / up from the parts holding them; down rows [f0, ..) of
                   // both parts' columns
            const Layer& x = member(l, m);
            const int f0 = x.ff0, fn = x.ffn;
            for (int r = 0; r < 2; ++r) {
                const size_t tile = (size_t) 32 * l.lay.K[r];
                const int hn = l.hl.n[r];   // part X: columns [X hn, (X + 1) hn)
                for (int X = 0; X < 2; ++X) {
                    const int a = std::max(f0, X * hn), b = std::min(f0 + fn, (X + 1) * hn);
                    if (a >= b) continue;
                    ok = ok && cp2(dst + x.hlay.trellis[r] + (size_t) ((a - f0) / 16) * tile, (size_t) (fn / 16) * tile,
                                   parts[(size_t) X] + l.hl.trellis[r] + (size_t) ((a - X * hn) / 16) * tile,
                                   (size_t) (hn / 16) * tile, (size_t) ((b - a) / 16) * tile, (size_t) (D / 16)) &&
                         cp(dst + x.hlay.svh[r] + (size_t) (a - f0) * 2, parts[(size_t) X] + l.hl.svh[r] + (size_t) (a - X * hn) * 2,
                            (size_t) (b - a) * 2);
                }
                ok = ok && cp(dst + x.hlay.suh[r], parts[0] + l.hl.suh[r], (size_t) D * 2);
            }
            const size_t tile = (size_t) 32 * l.lay.K[2];
            const int nh = D / 2;
            for (int X = 0; X < 2; ++X) {
                ok = ok && cp2(dst + x.hlay.trellis[2] + (size_t) X * (nh / 16) * tile, (size_t) (D / 16) * tile,
                               parts[(size_t) X] + l.hl.trellis[2] + (size_t) (f0 / 16) * (nh / 16) * tile,
                               (size_t) (nh / 16) * tile, (size_t) (nh / 16) * tile, (size_t) (fn / 16));
                ok = ok && cp(dst + x.hlay.svh[2] + (size_t) X * nh * 2, parts[(size_t) X] + l.hl.svh[2], (size_t) nh * 2);
            }
            ok = ok && cp(dst + x.hlay.suh[2], parts[0] + l.hl.suh[2] + (size_t) f0 * 2, (size_t) fn * 2);
        }
        if (!ok) err = "streaming layer " + std::to_string(l.il) + " expert " + std::to_string(e) + " failed";
        return ok;
    }

    // a device's streamed experts: batches of ring_n / kParts of each of its layers' CPU-lane experts, chunk by chunk
    // in layer order; the copies run at most kParts batches ahead of the compute
    struct Batch {
        int k = 0, il = 0, j0 = 0, n = 0;   // chunk, layer, its host_list range
    };
    struct Streamer {
        std::vector<Batch> b;
        size_t cp = 0, kp = 0;        // the next batch to copy, to compute
        std::atomic<size_t> done{0};  // cp, for read_ahead's thread
    };
    // in place (file_experts): the batches' file regions read ahead of their copies - POSIX_FADV_WILLNEED, the kernel
    // reading them in the background in large requests, where the copies alone fault the pages in a few at a time -
    // at most DS4_READAHEAD_MB (2048) beyond the batch being copied; each region by its layer's first member alone
    void read_ahead(const Streamer& S, int di, const std::atomic<bool>& stop) const {
        static const double cap = (std::getenv("DS4_READAHEAD_MB") ? std::atof(std::getenv("DS4_READAHEAD_MB")) : 2048.0) *
                                  1048576.0;
        std::deque<std::pair<size_t, double>> issued;   // (batch, bytes) not yet copied
        double ahead = 0;
        for (size_t q = 0; q < S.b.size() && !stop.load(std::memory_order_relaxed);) {
            const size_t done = S.done.load(std::memory_order_relaxed);
            while (!issued.empty() && issued.front().first < done) {
                ahead -= issued.front().second;
                issued.pop_front();
            }
            if (ahead > cap) {
                std::this_thread::sleep_for(std::chrono::microseconds(500));
                continue;
            }
            const Batch& bt = S.b[q];
            const Layer& l0 = L[(size_t) bt.il];
            double nb = 0;
            if (l0.dev == di)
                for (int i = 0; i < bt.n; ++i) {
                    const int e = l0.host_list[(size_t) (bt.j0 + i)];
                    if (l0.lay.fmt == gg::kFmtMXFP4) {
                        if (copy_mode && l0.ram[(size_t) e] >= 0) continue;   // (in RAM: nothing to read)
                        for (int r = 0; r < 3; ++r)
                            os::advise(pk.fds[(size_t) l0.mx_file[r]], (l0.mx_off[r] + (uint64_t) e * l0.mx_stride[r]), mx_part_bytes(l0, r), true);
                        nb += (double) l0.blob;
                        continue;
                    }
                    os::advise(pk.fds[(size_t) l0.region_file[(size_t) e]], l0.region_off[(size_t) e], l0.region_bytes[(size_t) e], true);
                    nb += (double) l0.region_bytes[(size_t) e];
                }
            issued.push_back({q++, nb});
            ahead += nb;
        }
    }
    bool copy_ahead(Dev& d, Chunk& c, Streamer& S, int di, std::string& err) {
        const int P = Chunk::kParts;
        while (S.cp < S.b.size() && S.cp < S.kp + P) {
            const Batch& bt = S.b[S.cp];
            const int half = (int) (S.cp % P);
            const Layer& l0 = L[(size_t) bt.il];
            int mi = 0;
            for (int m = 0; m < l0.nm; ++m)
                if (member(l0, m).dev == di) mi = m;
            if (S.cp >= (size_t) P) CK(cudaStreamWaitEvent(c.cs, c.freed[half], 0));
            uint8_t* sb = nullptr;   // in place: the batch's regions in the part's staging slots
            if (c.stage != nullptr) {
                const double t_evt = now_ms();
                if (S.cp >= (size_t) P) CK(cudaEventSynchronize(c.filled[half]));   // (its last batch's copies out)
                c.dbg_evt_ms += now_ms() - t_evt;
                sb = c.stage + (size_t) half * (c.ring_n / P) * c.stage_stride;
                std::atomic<bool> bad{false};
                const double t_st = now_ms();
                c.readers->run(bt.n, [&](int i) {
                    const int e = l0.host_list[(size_t) (bt.j0 + i)];
                    if (l0.lay.fmt == gg::kFmtMXFP4 ? !read_mx(l0, e, sb + (size_t) i * c.stage_stride)
                                                    : !pk.read_at(l0.region_file[(size_t) e], l0.region_off[(size_t) e],
                                                                  l0.region_bytes[(size_t) e],
                                                                  sb + (size_t) i * c.stage_stride))
                        bad.store(true);
                });
                c.dbg_stage_ms += now_ms() - t_st;
                if (bad.load()) {
                    err = "reading layer " + std::to_string(l0.il) + "'s experts from the model's files failed";
                    return false;
                }
            }
            const double t_dma = now_ms();
            for (int i = 0; i < bt.n; ++i) {
                uint8_t* dst = c.ring + ((size_t) half * (c.ring_n / P) + i) * c.ring_stride;
                if (!stream_expert(l0, mi, l0.host_list[(size_t) (bt.j0 + i)], dst, c.cs, err,
                                   sb != nullptr ? sb + (size_t) i * c.stage_stride : nullptr))
                    return false;
                c.stream_bytes += (double) unit(member(l0, mi));
            }
            c.dbg_dma_ms += now_ms() - t_dma;
            CK(cudaEventRecord(c.filled[half], c.cs));
            ++S.cp;
            S.done.store(S.cp, std::memory_order_relaxed);
        }
        return true;
    }

    // ---- the flow (see Chunk)
    // Windows (WDDM: HIP's runtime and CUDA's driver alike) submits queued work only when the host waits on the GPU:
    // the flow's copies and the compute it queued between its waits are submitted at once (win_submit); elsewhere
    // nothing.  (CUDA too since #303: two RTX 3080s hung before the first layer, one GPU spinning on the other's flow)
    static void kick(cudaStream_t s) { win_submit(s); }
    size_t flow_region(int r) const {   // a part's room in a staging slot (read from its offset rounded down)
        return ((flow_part[r] + os::kDirectAlign - 1) & ~(size_t) (os::kDirectAlign - 1)) + os::kDirectAlign;
    }
    size_t flow_stride() const { return flow_region(0) + flow_region(1) + flow_region(2); }
    static Chunk::Item& fit(Chunk& c, size_t i) { return c.items[i - c.base]; }
    // what member m of l's group reads of matrix r of an expert: gate / up its rows [m n_ff / nm, ..) - one run, from
    // this offset in the matrix, this long; the down the whole matrix (its part, the blocks [m n_ff / nm / 32, ..) of
    // every row, is DMA'd out of it row by row); alone (nm 1) every matrix whole
    size_t mx_read_off(const Layer& l, int m, int r) const {
        return r < 2 && l.nm > 1 ? (size_t) m * (size_t) (g.ff / l.nm) * gg::type_row_bytes(gg::expert_type(l.lay, r), g.dim)
                                 : 0;
    }
    size_t mx_read_len(const Layer& l, int r) const {
        return r < 2 && l.nm > 1 ? (size_t) (g.ff / l.nm) * gg::type_row_bytes(gg::expert_type(l.lay, r), g.dim)
                                 : mx_part_bytes(l, r);
    }
    // the device's member index in L0's group (0 alone)
    int flow_mi(const Chunk& c, const Layer& L0) const {
        for (int m = 0; m < L0.nm; ++m)
            if (member(L0, m).dev == c.dev) return m;
        return 0;
    }
    void flow_push(Chunk& c, const Layer& l, int mi, int k, int e, int v) {
        c.items.emplace_back();
        Chunk::Item& it = c.items.back();
        it.il = l.il;
        it.mi = mi;
        it.k = k;
        it.e = e;
        it.v = v;
        bool in_ram = !l.ram.empty() && l.ram[(size_t) e] >= 0;
        const uint8_t* store_blob = nullptr;   // (the RAM store holds it: copied into staging like a RAM-tier slot, no read)
        if (!in_ram && store && l.nm == 1) {
            const int ss = store->find(l.il, e);
            if (ss >= 0) {
                store_blob = store->blob(ss);
                in_ram = true;
            }
        }
        if (in_ram && ram_pinned && store_blob == nullptr) {   // (DMA'd from where it lies)
            const uint8_t* p = copy_mode ? ram_part[(size_t) l.ram[(size_t) e]][0]
                                         : ram_slots[(size_t) l.ram[(size_t) e]];
            for (int r = 0; r < 3; ++r)
                it.src[r] = p + (copy_mode ? cp_lay[(size_t) l.il][(size_t) r] : l.lay.trellis[r]) + mx_read_off(l, mi, r);
            ++c.it_ram;
            return;
        }
        if (in_ram)   // (copied into staging by io, then DMA'd; copy_mode: from its NH parts, flow_pump)
            it.ram = store_blob != nullptr ? store_blob
                     : copy_mode ? ram_part[(size_t) l.ram[(size_t) e]][0] : ram_slots[(size_t) l.ram[(size_t) e]];
        bool hit = false;
        if (!in_ram && c.lc != nullptr && l.nm == 1) {   // layer-major: from the layer cache, or kept for the chunks after
            const size_t i = c.base + c.items.size() - 1, stride = (l.blob + 63) & ~(size_t) 63;
            if (c.lc_il != l.il) {   // (a layer's first item: the slots the layer before used are its own again
                c.lc_il = l.il;      // once that layer's items are all read - `after` below)
                c.lc_used = 0;
                c.lc_n = (int) std::min<size_t>(c.lc_of.size(), c.lc_bytes / stride);
                c.lc_first = i;
                std::fill(c.lc_of.begin(), c.lc_of.end(), -1);
            }
            const int j = c.lc_of[(size_t) e];
            if (j >= 0) {   // (copied into staging by io once its reader is done, then DMA'd)
                it.ram = c.lc + (size_t) j * stride;
                it.after = c.lc_writer[(size_t) j];
                hit = true;
            } else if (k + 1 < (int) c.fl_T.size() && c.lc_used < c.lc_n) {   // (a later chunk may pick it)
                const int jn = c.lc_used++;
                c.lc_of[(size_t) e] = jn;
                c.lc_writer[(size_t) jn] = (int64_t) i;
                it.keep = c.lc + (size_t) jn * stride;
                it.after = (int64_t) c.lc_first - 1;
            }
        }
        if (c.direct && l.nm == 1 && !(in_ram && copy_mode)) {   // (the ring slot is the destination: filled by flow_pump when its turn comes)
            it.direct = true;
            it.stage = -1;
            it.left.store(3, std::memory_order_relaxed);
            ++(in_ram ? c.it_ram : hit ? c.it_lc : c.it_file);
            return;
        }
        it.stage = (int) (c.n_file++ % (uint64_t) c.S);
        uint8_t* sb = c.stage + (size_t) it.stage * c.stage_stride;
        for (int r = 0; r < 3; ++r) {
            const uint64_t off = l.mx_off[r] + (uint64_t) e * l.mx_stride[r] + mx_read_off(l, mi, r);
            it.src[r] = sb + (in_ram || hit ? 0 : off % os::kDirectAlign);
            sb += flow_region(r);
        }
        it.left.store(in_ram && copy_mode && store_blob == nullptr ? 3 * NH : 3, std::memory_order_relaxed);
        ++(in_ram ? c.it_ram : hit ? c.it_lc : c.it_file);
    }
    // the likely experts of (chunk k, layer il) for T tokens, first in its stream: the CPU lane's experts whose chance
    // to be picked at least once, 1 - (1 - share)^(picks), is at least DS4_SPEC_Q (0.9: the reads are what takes the
    // time, an unpicked one costs a whole read, and the routing is known a few ms after the layer before is done -
    // early reads pay where a chunk's long attention keeps the disk otherwise idle, and there nearly every expert is
    // that likely), likeliest first, at most what the staging and the ring hold (no more can be read before the layer
    // routes); the layer's virtual slots put them first, then its other CPU-lane experts in index order (the order the
    // rest of its picks are streamed in)
    // (a tensor-parallel group's members each decide their own stream and virtual slots - the same, from the same
    // profile and the same routing - and each reads only its part of every expert)
    void flow_spec(Chunk& c, int k, int il, int T) {
        static const double spec_q = std::getenv("DS4_SPEC_Q") ? std::atof(std::getenv("DS4_SPEC_Q")) : 0.9;
        Layer& l = L[(size_t) il];
        const int mi = flow_mi(c, l);
        int* vs = member(l, mi).vs_pin;
        c.spec_k = k;
        c.spec_il = il;
        c.spec_begin = c.base + c.items.size();
        const uint32_t* pr = prof.data() + (size_t) il * g.n_exp;
        double sum = 0;
        for (int e = 0; e < l.n_exp; ++e) sum += pr[e];
        std::vector<std::pair<double, int>> cand;
        const double picks = (double) l.k_exp * T;
        // (early reads only while they hit: once a run's likely ones went unpicked more often than DS4_SPEC_WASTE
        // (0.2) of the time, the rest of the run reads only what the routing picked - an unpicked one costs a whole
        // read, and how well the profile guesses depends on the PC's history and the prompt: V100, 64 tokens - 376
        // of 921 likely ones unpicked, 7 GB of 84 read for nothing; Radeon 8065S, 128 and 512 tokens - 44 of 945 and
        // 21 of 1568, the early reads 9-12% faster there)
        static const double waste = std::getenv("DS4_SPEC_WASTE") ? std::atof(std::getenv("DS4_SPEC_WASTE")) : 0.2;
        const bool early = c.it_spec < 2u * (uint64_t) c.ring_n || (double) c.it_spec_unused <= waste * (double) c.it_spec;
        for (int e : l.host_list) {
            if (!early) break;
            const double p = sum > 0 ? pr[e] / sum : 0.0;
            const double q = p >= 1.0 ? 1.0 : 1.0 - std::exp(picks * std::log1p(-p));
            if (q >= spec_q && spec_q <= 1.0) cand.push_back({q, e});
        }
        std::stable_sort(cand.begin(), cand.end(), [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
            return a.first > b.first;
        });
        if (cand.size() > (size_t) (c.S + c.ring_n)) cand.resize((size_t) (c.S + c.ring_n));
        std::vector<char> is((size_t) l.n_exp, 0);
        int j = 0;
        for (const auto& x : cand) {
            vs[x.second] = l.n_slots + j++;
            is[(size_t) x.second] = 1;
        }
        for (int e : l.host_list)
            if (!is[(size_t) e]) vs[e] = l.n_slots + j++;
        for (const auto& x : cand) flow_push(c, l, mi, k, x.second, vs[x.second]);
        c.n_spec = (int) cand.size();
        c.it_spec += cand.size();
    }
    // (chunk k, layer il) routed (bounds b by virtual slot): the rest of its picks after its likely ones
    void flow_rest(Chunk& c, int k, int il, const std::vector<int>& b) {
        const Layer& l = L[(size_t) il];
        const int mi = flow_mi(c, l);
        const int* vs = member(l, mi).vs_pin;
        for (size_t i = c.spec_begin; i < c.spec_begin + (size_t) c.n_spec; ++i) {
            const int v = fit(c, i).v;
            // (STRATA_PREFILL_STANDIN moves no pick away from a queued expert, so unused still means the router did not pick it)
            if (b[(size_t) v + 1] == b[(size_t) v]) ++c.it_spec_unused;
        }
        for (int e : l.host_list) {   // (index order: their virtual slots ascending)
            const int v = vs[e];
            if (v >= l.n_slots + c.n_spec && b[(size_t) v + 1] > b[(size_t) v]) flow_push(c, l, mi, k, e, v);
        }
    }
    // the next (chunk, layer) of the device after (k, il) in the run's order that streams experts (false: none) - a
    // long prompt's skip leaves out its early chunks' layers from Run::yoco on (kv_only there: no experts)
    bool flow_next(const Chunk& c, int k, int il, int& k2, int& il2) const {
        while (flow_next1(c, k, il, k2, il2)) {
            if (c.fl_yoco < 0 || k2 >= c.fl_cut_k || il2 < c.fl_yoco) return true;
            k = k2;
            il = il2;
        }
        return false;
    }
    // the rows chunk k runs layer il on (a long prompt's skip: the cut chunk's from cut_r on, from the yoco layer on)
    static int fl_rows(const Chunk& c, int k, int il) {
        const int T = c.fl_T[(size_t) k];
        return c.fl_yoco >= 0 && k == c.fl_cut_k && il >= c.fl_yoco ? T - c.fl_cut_r : T;
    }
    bool flow_next1(const Chunk& c, int k, int il, int& k2, int& il2) const {
        const auto it = std::find(c.fl_layers.begin(), c.fl_layers.end(), il);
        const size_t i = (size_t) (it - c.fl_layers.begin());
        if (c.lm) {   // (layer-major: the layer's next chunk, then the next layer's first)
            if (k + 1 < (int) c.fl_T.size()) {
                k2 = k + 1;
                il2 = il;
                return true;
            }
            if (i + 1 >= c.fl_layers.size()) return false;
            k2 = 0;
            il2 = c.fl_layers[i + 1];
            return true;
        }
        if (i + 1 < c.fl_layers.size()) {
            k2 = k;
            il2 = c.fl_layers[i + 1];
            return true;
        }
        if (k + 1 < (int) c.fl_T.size() && !c.fl_layers.empty()) {
            k2 = k + 1;
            il2 = c.fl_layers[0];
            return true;
        }
        return false;
    }
    // the reads (in order, each into its staging slot once that slot's last DMA is done) and the DMAs (in order, each
    // into its ring slot once that slot's last use is queued: the copy stream waits for it) as far as they can go now
    bool flow_pump(Chunk& c, std::string& err) {
        const size_t end = c.base + c.items.size();
        IoQueue::Job jobs[6];
        while (c.n_read < end) {
            Chunk::Item& it = fit(c, c.n_read);
            if (it.after >= 0) {   // layer-major: a slot's expert copied out of it once its reader is done; a slot
                // written again once the layer before's items are all read (none still copies out of it)
                bool wait = false;
                if (it.keep == nullptr)
                    wait = (size_t) it.after >= c.base && fit(c, (size_t) it.after).left.load(std::memory_order_acquire) != 0;
                else {
                    while (c.lc_chk < c.n_read &&
                           (c.lc_chk < c.base || fit(c, c.lc_chk).left.load(std::memory_order_acquire) == 0))
                        ++c.lc_chk;
                    wait = c.lc_chk <= (size_t) it.after;
                }
                if (wait) break;
            }
            if (it.direct) {
                const size_t R = (size_t) c.ring_n, r = c.n_read % R;
                if (c.n_read >= R) {   // the slot's last use has to be computed - and finished: the CPU writes it
                    if (c.n_comp <= c.n_read - R) break;
                    CK(cudaEventSynchronize(c.ring_free[r]));
                }
                const Layer& l = L[(size_t) it.il];
#if defined(STRATA_METAL)
                uint8_t* dst = (uint8_t*) strata::gpu::host_view(c.ring + r * c.ring_stride);   // (device addresses are the GPU's: the CPU writes through the host view)
#else
                uint8_t* dst = c.ring + r * c.ring_stride;
#endif
                const x3::ExpertLayout& lay = l.lay;
                int nj = 0;
                for (int q = 0; q < 3; ++q) {
                    IoQueue::Job& j = jobs[nj++];
                    j = IoQueue::Job{};
                    const os::fd_t pf = pk.pfds.empty() ? os::kBadFd : pk.pfds[(size_t) l.mx_file[q]];
                    j.fd = pf != os::kBadFd ? pf : pk.fds[(size_t) l.mx_file[q]];
                    j.dfd = pk.dfds.empty() ? os::kBadFd : pk.dfds[(size_t) l.mx_file[q]];
                    j.off = l.mx_off[q] + (uint64_t) it.e * l.mx_stride[q];
                    j.len = mx_part_bytes(l, q);
                    j.dst = dst + lay.trellis[q];
                    j.exact = true;
                    j.left = &it.left;
                    j.bad = &it.bad;
                    j.mem = it.ram != nullptr ? it.ram + lay.trellis[q] : nullptr;
                    j.map = pk.at(l.mx_file[q], j.off);
                    j.keep = it.keep != nullptr ? it.keep + lay.trellis[q] : nullptr;
                }
                c.io->push(jobs, nj);
            } else if (it.stage >= 0) {
                const int64_t prev = c.stage_item[(size_t) it.stage];
                if (prev >= 0) {
                    if ((size_t) prev >= c.n_dma) break;
                    const cudaError_t q = cudaEventQuery(c.stage_ev[(size_t) it.stage]);
                    if (q == cudaErrorNotReady) break;
                    CK(q);
                }
                c.stage_item[(size_t) it.stage] = (int64_t) c.n_read;
                const Layer& l = L[(size_t) it.il];
                uint8_t* sb = c.stage + (size_t) it.stage * c.stage_stride;
                const int cs = copy_mode && it.ram != nullptr ? l.ram[(size_t) it.e] : -1;   // (a copy's slot)
                int nj = 0;
                for (int r = 0; r < 3; ++r) {
                    if (cs >= 0) {   // a copy: each matrix's NH parts of rows, side by side into staging
                        const size_t nb = (size_t) (mx_n(r) / NH) * mx_row_b(l, r);
                        for (int X = 0; X < NH; ++X) {
                            IoQueue::Job& j = jobs[nj++];
                            j = IoQueue::Job{};
                            j.len = nb;
                            j.dst = sb + (size_t) X * nb;
                            j.left = &it.left;
                            j.bad = &it.bad;
                            j.mem = ram_part[(size_t) cs][(size_t) X] + cp_lay[(size_t) l.il][(size_t) r];
                        }
                        sb += flow_region(r);
                        continue;
                    }
                    IoQueue::Job& j = jobs[nj++];
                    const os::fd_t pf = pk.pfds.empty() ? os::kBadFd : pk.pfds[(size_t) l.mx_file[r]];
                    j.fd = pf != os::kBadFd ? pf : pk.fds[(size_t) l.mx_file[r]];
                    j.dfd = pk.dfds.empty() ? os::kBadFd : pk.dfds[(size_t) l.mx_file[r]];
                    j.off = l.mx_off[r] + (uint64_t) it.e * l.mx_stride[r] + mx_read_off(l, it.mi, r);
                    j.len = mx_read_len(l, r);
                    j.dst = sb;
                    j.left = &it.left;
                    j.bad = &it.bad;
                    j.mem = it.ram != nullptr ? it.ram + l.lay.trellis[r] + mx_read_off(l, it.mi, r) : nullptr;
                    j.map = pk.at(l.mx_file[r], j.off);
                    j.keep = it.keep != nullptr ? it.keep + l.lay.trellis[r] : nullptr;
                    sb += flow_region(r);
                }
                c.io->push(jobs, nj);
            }
            ++c.n_read;
        }
        const size_t R = (size_t) c.ring_n, dma0 = c.n_dma;
        struct Kick {   // (every way out: what was queued is submitted)
            cudaStream_t s;
            const size_t &a, b;
            ~Kick() {
                if (a != b) kick(s);
            }
        } kq{c.cs, c.n_dma, dma0};
        while (c.n_dma < c.n_read && c.n_dma < c.n_comp + R) {
            Chunk::Item& it = fit(c, c.n_dma);
            if (it.left.load(std::memory_order_acquire) != 0) break;
            if (it.bad.load(std::memory_order_acquire)) {
                err = "reading layer " + std::to_string(it.il) + " expert " + std::to_string(it.e) +
                      " from the model's files failed";
                return false;
            }
            const size_t r = c.n_dma % R;
            if (c.n_dma >= R) CK(cudaStreamWaitEvent(c.cs, c.ring_free[r], 0));
            const Layer& l = L[(size_t) it.il];
            uint8_t* dst = c.ring + r * c.ring_stride;
            const x3::ExpertLayout& lay = l.nm > 1 ? l.hlay : l.lay;
            if (it.direct) {   // (already in the slot)
                CK(cudaEventRecord(c.ring_fill[r], c.cs));
                c.stream_bytes += (double) unit(l);
                ++c.n_dma;
                continue;
            }
            for (int p = 0; p < 2; ++p)
                CK(cudaMemcpyAsync(dst + lay.trellis[p], it.src[p], mx_read_len(l, p), cudaMemcpyHostToDevice, c.cs));
            if (l.nm > 1) {   // (the down's part: in each of its rows the member's blocks)
                const int t2 = gg::expert_type(l.lay, 2);
                const size_t dr = gg::type_row_bytes(t2, g.ff), dh = gg::type_row_bytes(t2, g.ff / l.nm);
                CK(cudaMemcpy2DAsync(dst + lay.trellis[2], dh, it.src[2] + (size_t) it.mi * dh, dr, dh, (size_t) g.dim,
                                     cudaMemcpyHostToDevice, c.cs));
            } else
                CK(cudaMemcpyAsync(dst + lay.trellis[2], it.src[2], mx_part_bytes(l, 2), cudaMemcpyHostToDevice, c.cs));
            CK(cudaEventRecord(c.ring_fill[r], c.cs));
            if (it.stage >= 0) CK(cudaEventRecord(c.stage_ev[(size_t) it.stage], c.cs));
            c.stream_bytes += (double) unit(l);
            ++c.n_dma;
        }
        return true;
    }
    // layer L0 of chunk k routed (bounds b, the device's copy d_bounds): its streamed experts as they land, the VRAM
    // ones in shares between them (the device works while the reads run)
    bool flow_layer(Dev& d, Chunk& c, Layer& L0, int mi, int k, int T, const std::vector<int>& b, std::string& err) {
        cudaStream_t s = d.st;
        const uint8_t* vbase = member(L0, mi).vram_base;   // (a member's: its part of each VRAM expert, L0's slots)
        if (c.spec_k != k || c.spec_il != L0.il) {
            err = "the prompt path's expert stream is out of step (layer " + std::to_string(L0.il) + ")";
            return false;
        }
        flow_rest(c, k, L0.il, b);
        const size_t lb = c.spec_begin, le = c.base + c.items.size(), n_lay = le - lb;
        int k2 = 0, il2 = 0;
        if (flow_next(c, k, L0.il, k2, il2)) flow_spec(c, k2, il2, fl_rows(c, k2, il2));
        const size_t R = (size_t) c.ring_n, bmax = std::max<size_t>(1, R / 2);
        int v_done = 0;
        while (c.n_comp < le) {
            // a batch's bounds are fixed by the stream alone (bmax items, never across the ring's end), never by what
            // has landed: the experts' outputs are summed batch after batch (the VRAM ones' shares between them), so
            // the sums come out the same on every run whatever the reads' timing
            const size_t i0 = c.n_comp, i1 = std::min({le, i0 + bmax, (i0 / R + 1) * R});
            if (!flow_pump(c, err)) return false;
            if (c.n_dma < i1) {   // not all of the batch landed: wait for a read, or for a staging slot's copy
                const double tw = now_ms();
                kick(s);
                if (c.n_read > c.n_dma) c.io->wait_any(500);
                else {
                    const Chunk::Item& it = fit(c, c.n_read);
                    if (it.stage >= 0) CK(cudaEventSynchronize(c.stage_ev[(size_t) it.stage]));
                }
                c.wait_ms += now_ms() - tw;
                continue;
            }
            const int n = (int) (i1 - i0);
            int* bc = c.bc_pin + (size_t) (c.n_batch % (uint64_t) c.bc_n) * c.bc_w;
            int* bcd = c.bc_dev + (size_t) (c.n_batch % (uint64_t) c.bc_n) * c.bc_w;
            ++c.n_batch;
            // (the items' virtual slots ascend and the slots between them have no rows: their bounds side by side)
            for (int m = 0; m < n; ++m) bc[m] = b[(size_t) fit(c, i0 + (size_t) m).v];
            bc[n] = b[(size_t) fit(c, i1 - 1).v + 1];
            if (bc[n] > bc[0]) {
                CK(cudaStreamWaitEvent(s, c.ring_fill[(i1 - 1) % R], 0));
                CK(cudaMemcpyAsync(bcd, bc, (size_t) (n + 1) * 4, cudaMemcpyHostToDevice, s));
                if (!run_set(d, c, L0, c.ring + (i0 % R) * c.ring_stride, 0, c.ring_stride, bcd, bc, 0, n, T, err))
                    return false;
            }
            for (size_t i = i0; i < i1; ++i) CK(cudaEventRecord(c.ring_free[i % R], s));
            kick(s);
            c.n_comp = i1;
            if (!flow_pump(c, err)) return false;
            const int v_to = (int) ((int64_t) L0.n_slots * (int64_t) (c.n_comp - lb) / (int64_t) std::max<size_t>(1, n_lay));
            if (!run_set(d, c, L0, vbase, 0, unit(L0), c.bounds, b.data(), v_done, v_to, T, err)) return false;
            v_done = v_to;
        }
        if (!run_set(d, c, L0, vbase, 0, unit(L0), c.bounds, b.data(), v_done, L0.n_slots, T, err)) return false;
        while (c.base < c.n_comp && c.items.size() > 4096) {   // (done with: read, copied and used)
            c.items.pop_front();
            ++c.base;
        }
        return true;
    }

    // the experts [i0, i1) of a sorted set (blobs at wbase + i * stride; bounds b on the host, d_bounds on the device)
    // over the chunk's rows, in pieces of at most C rows, each added into acc in pick order
    bool run_set(Dev& d, Chunk& c, const Layer& l, const uint8_t* wbase, int wb0, size_t stride, const int* d_bounds,
                 const int* b, int i0, int i1, int T, std::string& err) {
        const int D = g.dim, FF = l.ffn;
        while (i0 < i1) {
            int j = i0 + 1;
            while (j < i1 && b[j + 1] - b[i0] <= c.C) ++j;
            const int a = b[i0], nrows = b[j] - a;
            int max_rows = 0;
            for (int i = i0; i < j; ++i) max_rows = std::max(max_rows, b[i + 1] - b[i]);
            if (nrows > 0) {
                x3::SetArgs sa;
                sa.wbase = wbase + (size_t) (i0 - wb0) * stride;   // (wbase: set member wb0's blob)
                sa.stride = stride;
                sa.lay = l.nm > 1 ? l.hlay : l.lay;
                sa.n_exp = j - i0;
                sa.bounds = d_bounds + i0;
                sa.row0 = a;
                sa.max_rows = max_rows;
#if defined(STRATA_METAL)
                sa.hbounds = b + i0;
                sa.total_rows = nrows;
#endif
                sa.n_embd = D;
                sa.n_ff = FF;
                sa.limit = g.lim;
                // gate / up read the layer's F16 copy of the activations (the same rounding the tiles make for their
                // shared tile): with 18-36 column blocks an expert the F32 rows were read that many times
                sa.x16 = strata::ds4::gate_up_x16_default(defaults_026()) ? c.x16 : nullptr;
                EkMark ek{};
                const bool ekp = prof_chunk;
                if (ekp) {
                    std::lock_guard<std::mutex> lk(prof_mu);
                    ek.e0 = ek_ev();
                    ek.e1 = ek_ev();
                    ek.e2 = ek_ev();
                    ek.tg = gg::expert_type(sa.lay, 0);
                    ek.td = gg::expert_type(sa.lay, 2);
                    ek.nrows = nrows;
                    ek.nexp = j - i0;
                    ek.maxrows = max_rows;
                    ek.ff = FF;
                    cudaGetDevice(&ek.dev);
                    cudaEventRecord(ek.e0, d.st);
                }
                if (sa.lay.fmt == gg::kFmtMXFP4) {
                    gg::set_gate_up(sa, c.x, D, c.row_tok + a, c.h16, FF, d.st);
                    if (ekp) cudaEventRecord(ek.e1, d.st);
                    gg::set_down(sa, c.h16, FF, c.y, D, d.st);
                } else {
                    x3::set_gate_up(sa, c.x, D, c.row_tok + a, c.h16, FF, d.st);
                    if (ekp) cudaEventRecord(ek.e1, d.st);
                    x3::set_down(sa, c.h16, FF, c.y, D, d.st);
                }
                if (ekp) {
                    cudaEventRecord(ek.e2, d.st);
                    std::lock_guard<std::mutex> lk(prof_mu);
                    ek_marks.push_back(ek);
                }
                if (dump_y != nullptr && (dump_y_layer < 0 || l.il == dump_y_layer)) {
                    std::vector<int> bb(b + i0, b + j + 1);
                    std::vector<uint16_t> hv((size_t) nrows * FF);
                    std::vector<float> yv((size_t) nrows * D);
                    CK(cudaStreamSynchronize(d.st));
                    CK(cudaMemcpy(hv.data(), c.h16, hv.size() * 2, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(yv.data(), c.y, yv.size() * 4, cudaMemcpyDeviceToHost));
                    std::lock_guard<std::mutex> lk(dump_mu);
                    const int64_t hdr[6] = {l.il, a, nrows, j - i0, wbase == c.ring || (wbase > c.ring &&
                                            wbase < c.ring + (size_t) c.ring_n * c.ring_stride) ? 1 : 0, max_rows};
                    std::fwrite(hdr, 8, 6, dump_y);
                    std::fwrite(bb.data(), 4, bb.size(), dump_y);
                    std::fwrite(hv.data(), 2, hv.size(), dump_y);
                    std::fwrite(yv.data(), 4, yv.size(), dump_y);
                    std::fflush(dump_y);
                }
                moe_combine(c.acc, c.y, c.pos, c.rw, T, l.k_exp, a, a + nrows, D, d.st);
            }
            i0 = j;
        }
        (void) err;
        return true;
    }

    bool load_dense(int di, std::string& err) {
        Dev& d = devs[(size_t) di];
        cudaSetDevice(d.id);
        size_t* acct = &d.weights;
        for (Layer& l0 : L)
          for (int mi = 0; mi < l0.nm; ++mi) {
            Layer& l = member(l0, mi);
            if (l.dev != di) continue;
            // (a group's member: its share of the heads (wq_b columns, the sinks), of wo_a's groups and wo_b's rows,
            // of the shared expert's FFN; the rest whole)
            const int nm = l0.nm, na = g.heads / std::max(1, l.ahn), ha = l.ah0 / std::max(1, l.ahn);
            const std::string& P = l.name;
            const std::string A = P + "attn.";
            bool ok = mat(d, A + "wq_a", l.wq_a, err, acct) &&
                      (l.ahn == 0 || mat(d, A + "wq_b", l.wq_b, err, acct, ha, na, true)) &&
                      mat(d, A + "wkv", l.wkv, err, acct) &&
                      (l.ahn == 0 || mat(d, A + "wo_b", l.wo_b, err, acct, ha, na, false)) &&
                      f32(d, A + "q_norm.weight", l.q_norm, err, acct, (size_t) g.q_lora) &&
                      f32(d, A + "kv_norm.weight", l.kv_norm, err, acct, (size_t) g.hd) &&
                      f32(d, A + "attn_sink", l.sink, err, acct, (size_t) g.heads) &&
                      f32(d, P + "attn_norm.weight", l.attn_norm, err, acct, (size_t) g.dim) &&
                      f32(d, P + "ffn_norm.weight", l.ffn_norm, err, acct, (size_t) g.dim) &&
                      f32(d, P + "hc_attn_fn", l.hca_fn, err, acct) && f32(d, P + "hc_attn_scale", l.hca_scale, err, acct) &&
                      f32(d, P + "hc_attn_base", l.hca_base, err, acct) && f32(d, P + "hc_ffn_fn", l.hcf_fn, err, acct) &&
                      f32(d, P + "hc_ffn_scale", l.hcf_scale, err, acct) &&
                      f32(d, P + "hc_ffn_base", l.hcf_base, err, acct) &&
                      f32(d, P + "ffn.gate.weight", l.gate_w, err, acct, (size_t) l.n_exp * g.dim) &&
                      f32(d, P + "ffn.gate.bias", l.gate_bias, err, acct, (size_t) l.n_exp) &&
                      (l.mtp || img_tok < 0 || pk.get(P + "ffn.gate.bias_vl") == nullptr ||
                       f32(d, P + "ffn.gate.bias_vl", l.gate_bias_vl, err, acct, (size_t) l.n_exp)) &&
                      mat(d, P + "ffn.shared_experts.w1", l.s1, err, acct, mi, nm, true, l.il % nm) &&
                      mat(d, P + "ffn.shared_experts.w2", l.s2, err, acct, mi, nm, false, l.il % nm) &&
                      mat(d, P + "ffn.shared_experts.w3", l.s3, err, acct, mi, nm, true, l.il % nm);
            if (!ok) return false;
            l.sink += (size_t) l.ah0;
            for (int gi = 0; gi < l.ogn; ++gi)
                if (!mat(d, A + "wo_a.slice." + std::to_string(l.og0 + gi), l.wo_a[gi], err, acct)) return false;
            if (l.kv_src) {
                const std::string C = A + "compressor.";
                if (!mat(d, C + "wkv", l.c_wkv, err, acct) || !f32(d, C + "norm.weight", l.c_norm, err, acct)) return false;
                if (l.ratio > 1 && !mat(d, C + "wgate", l.c_wgate, err, acct)) return false;
                if (l.ratio > 1 && (!dalloc(d, l.c_kv, (size_t) l.ratio * g.hd, err) ||
                                    !dalloc(d, l.c_score, (size_t) l.ratio * g.hd, err)))
                    return false;
            }
            if (l.ix_src) {
                const std::string I = A + "indexer.";
                if (!mat(d, I + "wq_b", l.i_wq_b, err, acct) || !f16raw(d, I + "weights_proj.weight", l.i_wproj, err, acct))
                    return false;
                if (l.owns_k && (!mat(d, I + "wk", l.i_wk, err, acct) || !f32(d, I + "k_norm.weight", l.ik_norm, err, acct)))
                    return false;
            }
            if (l.eg >= 0) {
                if (!mat(d, P + "engram.wkv", l.eg_wkv, err, acct)) return false;
                if (pk.get(P + "engram.gate.weight") != nullptr) {   // a GGUF: q_weight * k_weight, folded already
                    if (!f32(d, P + "engram.gate.weight", l.eg_w, err, acct, (size_t) g.hc * g.dim)) return false;
                } else {
                    float *qw = nullptr, *kw = nullptr;
                    if (!f32(d, P + "engram.q_weight", qw, err, acct) || !f32(d, P + "engram.k_weight", kw, err, acct))
                        return false;
                    std::vector<float> a((size_t) g.hc * g.dim), b(a.size());
                    CK(cudaMemcpy(a.data(), qw, a.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(b.data(), kw, b.size() * 4, cudaMemcpyDeviceToHost));
                    for (size_t i = 0; i < a.size(); ++i) a[i] *= b[i];   // only ever used as a product
                    CK(cudaMemcpy(qw, a.data(), a.size() * 4, cudaMemcpyHostToDevice));
                    l.eg_w = qw;
                }
            }
            if (!dalloc(d, l.win, (size_t) g.win * win_rb(), err, &d.caches)) return false;
            if (g.n_mtp > 0 && !l.mtp) {
                if (!dalloc(d, l.ring_bak, (size_t) kWin * win_rb(), err)) return false;
                if (l.kv_src && l.ratio > 1 && (!dalloc(d, l.c_snap, (size_t) 2 * l.ratio * g.hd, err) ||
                                                !dalloc(d, l.c_rows, (size_t) 2 * kWin * g.hd, err)))
                    return false;
            }
            if (!dalloc(d, l.vram_tab, (size_t) l.n_exp, err, acct)) return false;
          }
        if (d.grp == devs[(size_t) head_dev].grp) {   // the head: each member of its group a share of the columns
            const int hn = head_nm();
            if (!mat(d, "head", d.head, err, acct, d.mi, hn, true) || !f32(d, "norm.weight", d.norm_w, err, acct, (size_t) g.dim))
                return false;
            if (g.n_mtp > 0 && !f32(d, "mtp." + std::to_string(g.n_mtp - 1) + ".norm.weight", d.d_norm, err, acct, (size_t) g.dim))
                return false;
            if (!dalloc(d, d.logits_part, (size_t) kWin * ((g.vocab / 128 + hn - 1) / hn * 128), err)) return false;
            if (g.n_mtp > 0 && hn > 1) {   // the markov steps over the group (mk_split): this member's rows of the head
                const Tensor* th = pk.get("mtp." + std::to_string(g.n_mtp - 1) + ".markov_head.head.weight");
                const int R = g.d_rank;
                head_cols(hn, d.mi, d.mk_v0, d.mk_vn);   // (its share of the head's columns: the same rows)
                // F16 as the pack holds it, or a GGUF drafter's BF16 rounded to F16 as f16raw rounds d_mk_head (the same
                // values as the lead's whole rows); another type: no mk_split (the lead's whole rows)
                if (th != nullptr && (th->dtype == "F16" || th->dtype == "BF16") && th->bytes == (uint64_t) g.vocab * R * 2) {
                    std::vector<uint16_t> rows((size_t) d.mk_vn * R);
                    if (!pk.read_at(th->file, th->off + (uint64_t) d.mk_v0 * R * 2, rows.size() * 2, rows.data())) {
                        err = "the markov head: read failed";
                        return false;
                    }
                    if (th->dtype == "BF16")
                        for (uint16_t& h : rows) h = strata::kernels::f16_from_f32(bf16_to_f32(h));
                    if (!dalloc(d, d.mk_share, rows.size(), err, acct) || !dalloc(d, d.mk_erow, (size_t) R, err) ||
                        !dalloc(d, d.mk_ints, (size_t) kWin + 2, err))
                        return false;
                    CK(cudaMemcpy(d.mk_share, rows.data(), rows.size() * 2, cudaMemcpyHostToDevice));
                }
            }
        }
        if (di == head_dev) {
            head = d.head;
            norm_w = d.norm_w;
            d_norm = d.d_norm;
            if (g.n_mtp > 0) {
                const std::string Z = "mtp." + std::to_string(g.n_mtp - 1) + ".";
                if (!f32(d, Z + "confidence_head.proj.weight", d_conf, err, acct, (size_t) (g.dim + g.d_rank)))
                    return false;
                const Tensor* te = pk.get(Z + "markov_head.embed.weight");
                const Tensor* th = pk.get(Z + "markov_head.head.weight");
                if (te == nullptr || th == nullptr || te->dtype != "BF16" || (th->dtype != "F16" && th->dtype != "BF16")) {
                    err = Z + "markov_head: not the BF16 embed and F16 / BF16 head expected";
                    return false;
                }
                if (!dalloc(d, d_mk_embed, te->bytes / 2, err, acct) || !upload(d, *te, d_mk_embed, err) ||
                    (strata::ds4::markov_head_q8_default(defaults_026())
                         ? !mk_head_q8(d, Z + "markov_head.head.weight", d_mk_head_q8, err, acct)
                         : !f16raw(d, Z + "markov_head.head.weight", d_mk_head, err, acct)))   // (0.2.6: the head as F16)
                    return false;
            }
        }
        if (g.n_mtp > 0 && di == d_dev) {
            if (!mat(d, "mtp.0.main_proj", d_main_proj, err, acct) ||
                !f32(d, "mtp.0.main_norm.weight", d_main_norm, err, acct, (size_t) g.dim))
                return false;
        }
        return true;
    }

#if defined(STRATA_METAL)
    // The most the VRAM experts may add on a Mac: the engine's anonymous memory (Metal buffers + host memory, all counted) stays
    // under the cap metal/src/engine/arena_budget.h derived from the freezes of the 128 GB M5 Max (macOS keeps a file-cache floor and
    // compresses / swaps anonymous memory past it): max(15% of the RAM, 40% of the RAM, the floor + 12 GB) left to macOS, at most
    // the GPU working set; what the process holds now (task_info phys_footprint) is already inside it.
    double metal_expert_cap() const {
        uint64_t phys = 0;
        size_t len = sizeof phys;
        sysctlbyname("hw.memsize", &phys, &len, nullptr, 0);
        unsigned long long pages = 0;
        size_t pl = sizeof pages;
        double floor_b = 0;
        if (sysctlbyname("vm.vm_page_filecache_min", &pages, &pl, nullptr, 0) == 0) floor_b = (double) pages * (double) vm_page_size;
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        const double gb = 1e9, P = (double) phys;
        double keep = std::max(7.0 * gb, 0.15 * P);
        if (const char* e = std::getenv("STRATA_METAL_KEEP_FREE_GB")) keep = std::atof(e) * gb;
        double share = 0.40;
        if (const char* e = std::getenv("STRATA_METAL_LEAVE_SHARE")) share = std::atof(e);
        double leave = keep;
        if (P >= 64.0 * gb) leave = std::max({leave, share * P, floor_b > 0 ? floor_b + 12.0 * gb : 0.0});
        const double cap = std::min((double) tot, P - leave);
        task_vm_info_data_t ti;
        mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
        double foot = 0;
        if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) &ti, &cnt) == KERN_SUCCESS) foot = (double) ti.phys_footprint;
        // Other programs' anonymous memory (a browser, another model's server).  The cap above was measured with a small server beside
        // the engine (NEIGHBOUR_ALLOWANCE); with more anonymous memory held elsewhere the same share leaves macOS too little and the Mac
        // pages (a 128 GB M5 Max froze twice with a 60 GB Qwen server running next to this engine).  The rest comes off the experts, so
        // they stream from the SSD a little more.  STRATA_METAL_NEIGHBOURS=0 turns it off.
        double neighbours = 0;
        const char* ne = std::getenv("STRATA_METAL_NEIGHBOURS");
        if (ne == nullptr || std::atoi(ne) != 0) {
            vm_statistics64_data_t vs;
            mach_msg_type_number_t vc = HOST_VM_INFO64_COUNT;
            if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vs, &vc) == KERN_SUCCESS) {
                const double anon = ((double) vs.internal_page_count + (double) vs.total_uncompressed_pages_in_compressor) * (double) vm_page_size;
                constexpr double NEIGHBOUR_ALLOWANCE = 8.0e9;
                neighbours = std::max(0.0, anon - foot - NEIGHBOUR_ALLOWANCE);
                if (neighbours > 0.5e9)
                    std::fprintf(stderr, "ds4: other programs hold %.1f GB of anonymous memory: %.1f GB less for the experts\n", anon / gb, neighbours / gb);
            }
        }
        return std::max(4.0 * gb, cap - foot - 1.0 * gb - neighbours);
    }
#endif
#if defined(STRATA_METAL)
    // Metal (unified memory): a CPU-lane expert's matrices through no-copy buffers over the model's own pages, so the GPU computes it
    // like a VRAM one (no CPU lane, no second pass).  false: not mappable / the cap is reached (the CPU lane has it).
    bool zc_try(Layer& l, int e) {
        static const bool on = std::getenv("DS4_ZC") != nullptr;   // (measured: no faster than the CPU lane - cold pages come from the SSD either way)
        if (!on || l.lay.fmt != gg::kFmtMXFP4 || l.nm != 1 || l.vm.empty()) return false;
        if (l.vm[(size_t) e][0].raw != nullptr) return true;
        uint64_t a[3];
        for (int r = 0; r < 3; ++r) {
            a[r] = ::strata::dsv41::metal_host::zc_map(mx_mat(l, e, r), mx_part_bytes(l, r));
            if (a[r] == 0) return false;
        }
        for (int r = 0; r < 3; ++r) {
            x3::Mat& m = l.vm[(size_t) e][(size_t) r];
            m = x3::Mat{};
            m.K = gg::expert_type(l.lay, r);
            m.fmt = m.K == gg::kTypeMXFP4 ? gg::kFmtMXFP4 : gg::kFmtGG;
            m.raw = (const void*) a[r];
            m.k = r < 2 ? g.dim : g.ff;
            m.n = r < 2 ? g.ff : g.dim;
        }
        return true;
    }
#endif
    void set_vm(Layer& l, int e, int slot) {
        uint8_t* b = slot_addr(l, l, slot, l.blob);
        if (l.lay.fmt == gg::kFmtMXFP4) {
            for (int r = 0; r < 3; ++r) {
                x3::Mat& m = l.vm[(size_t) e][(size_t) r];
                m = x3::Mat{};
                m.K = gg::expert_type(l.lay, r);   // (a low-bit type: its GEMV, ds4_iq's)
                m.fmt = m.K == gg::kTypeMXFP4 ? gg::kFmtMXFP4 : gg::kFmtGG;
                m.raw = b + l.lay.trellis[r];
                m.k = r < 2 ? g.dim : g.ff;
                m.n = r < 2 ? g.ff : g.dim;
            }
            return;
        }
        for (int r = 0; r < 3; ++r) {
            x3::Mat& m = l.vm[(size_t) e][(size_t) r];
            m.trellis = (const uint32_t*) (b + l.lay.trellis[r]);
            m.suh = (const uint16_t*) (b + l.lay.suh[r]);
            m.svh = (const uint16_t*) (b + l.lay.svh[r]);
            m.k = r < 2 ? g.dim : g.ff;
            m.n = r < 2 ? g.ff : g.dim;
            m.K = l.lay.K[r];
            m.cb = 2;
            m.ld = 0;
        }
    }
    // an expert's VRAM blob -> its CPU-lane part X, and its NH parts -> the blob (the cache's swaps)
    void blob_to_part(const Layer& l, const uint8_t* blob, int X, uint8_t* dst) const {
        for (int r = 0; r < 3; ++r) {
            const size_t tile = (size_t) 32 * l.lay.K[r];
            const int k = l.hl.k[r], nt = l.hl.n[r] * NH / 16, nth = l.hl.n[r] / 16;
            const uint8_t* tr = blob + l.lay.trellis[r];
            for (int sl = 0; sl < k / 16; ++sl)
                std::memcpy(dst + l.hl.trellis[r] + (size_t) sl * nth * tile, tr + ((size_t) sl * nt + (size_t) X * nth) * tile,
                            (size_t) nth * tile);
            std::memcpy(dst + l.hl.suh[r], blob + l.lay.suh[r], (size_t) k * 2);
            std::memcpy(dst + l.hl.svh[r], blob + l.lay.svh[r] + (size_t) X * l.hl.n[r] * 2, (size_t) l.hl.n[r] * 2);
        }
    }
    void parts_to_blob(const Layer& l, const std::array<uint8_t*, 4>& parts, uint8_t* blob) const {
        for (int r = 0; r < 3; ++r) {
            const size_t tile = (size_t) 32 * l.lay.K[r];
            const int k = l.hl.k[r], nt = l.hl.n[r] * NH / 16, nth = l.hl.n[r] / 16;
            uint8_t* tr = blob + l.lay.trellis[r];
            for (int X = 0; X < NH; ++X)
                for (int sl = 0; sl < k / 16; ++sl)
                    std::memcpy(tr + ((size_t) sl * nt + (size_t) X * nth) * tile,
                                parts[(size_t) X] + l.hl.trellis[r] + (size_t) sl * nth * tile, (size_t) nth * tile);
            std::memcpy(blob + l.lay.suh[r], parts[0] + l.hl.suh[r], (size_t) k * 2);
            for (int X = 0; X < NH; ++X)
                std::memcpy(blob + l.lay.svh[r] + (size_t) X * l.hl.n[r] * 2, parts[(size_t) X] + l.hl.svh[r],
                            (size_t) l.hl.n[r] * 2);
        }
    }

    // an expert's blob -> member m's part (gate / up columns [ff0, ff0 + ffn), down rows of the same), and back
    void blob_to_half(const Layer& l, const uint8_t* blob, int m, uint8_t* dst) const {
        if (l.lay.fmt == gg::kFmtMXFP4) return mx_blob_to_half(l, blob, m, dst);
        const Layer& x = member(l, m);
        const int f0 = x.ff0, fn = x.ffn;
        for (int r = 0; r < 2; ++r) {
            const size_t tile = (size_t) 32 * l.lay.K[r], nt = (size_t) g.ff / 16, nth = (size_t) fn / 16;
            for (size_t sl = 0; sl < (size_t) g.dim / 16; ++sl)
                std::memcpy(dst + x.hlay.trellis[r] + sl * nth * tile,
                            blob + l.lay.trellis[r] + (sl * nt + (size_t) f0 / 16) * tile, nth * tile);
            std::memcpy(dst + x.hlay.suh[r], blob + l.lay.suh[r], (size_t) g.dim * 2);
            std::memcpy(dst + x.hlay.svh[r], blob + l.lay.svh[r] + (size_t) f0 * 2, (size_t) fn * 2);
        }
        const size_t row = (size_t) (g.dim / 16) * 32 * l.lay.K[2];
        std::memcpy(dst + x.hlay.trellis[2], blob + l.lay.trellis[2] + (size_t) (f0 / 16) * row, (size_t) (fn / 16) * row);
        std::memcpy(dst + x.hlay.suh[2], blob + l.lay.suh[2] + (size_t) f0 * 2, (size_t) fn * 2);
        std::memcpy(dst + x.hlay.svh[2], blob + l.lay.svh[2], (size_t) g.dim * 2);
    }
    void half_to_blob(const Layer& l, const uint8_t* src, int m, uint8_t* blob) const {
        if (l.lay.fmt == gg::kFmtMXFP4) return mx_half_to_blob(l, src, m, blob);
        const Layer& x = member(l, m);
        const int f0 = x.ff0, fn = x.ffn;
        for (int r = 0; r < 2; ++r) {
            const size_t tile = (size_t) 32 * l.lay.K[r], nt = (size_t) g.ff / 16, nth = (size_t) fn / 16;
            for (size_t sl = 0; sl < (size_t) g.dim / 16; ++sl)
                std::memcpy(blob + l.lay.trellis[r] + (sl * nt + (size_t) f0 / 16) * tile,
                            src + x.hlay.trellis[r] + sl * nth * tile, nth * tile);
            if (m == 0) std::memcpy(blob + l.lay.suh[r], src + x.hlay.suh[r], (size_t) g.dim * 2);
            std::memcpy(blob + l.lay.svh[r] + (size_t) f0 * 2, src + x.hlay.svh[r], (size_t) fn * 2);
        }
        const size_t row = (size_t) (g.dim / 16) * 32 * l.lay.K[2];
        std::memcpy(blob + l.lay.trellis[2] + (size_t) (f0 / 16) * row, src + x.hlay.trellis[2], (size_t) (fn / 16) * row);
        std::memcpy(blob + l.lay.suh[2] + (size_t) f0 * 2, src + x.hlay.suh[2], (size_t) fn * 2);
        if (m == 0) std::memcpy(blob + l.lay.svh[2], src + x.hlay.svh[2], (size_t) g.dim * 2);
    }

    bool place_experts(std::string& err) {
        // (Windows, an integrated GPU: what its experts may commit - commit_room - and what that kept off the GPU)
        double room = 1e300, kept = 0;
        for (const Dev& d : devs)
            if (commit_charged(d)) room = commit_room();
        const double room0 = room;
        // DS4_DSPARK_VRAM=f (0 < f < 1): the drafter keeps only its hottest f of its experts on the GPU, the rest computed
        // from RAM like a trunk layer's misses.  Unset (or invalid): all of them, as before
        double dsp_f = 0.0;
        if (const char* dv = std::getenv("DS4_DSPARK_VRAM")) {
            char* dend = nullptr;
            const double f = std::strtod(dv, &dend);
            if (dend != dv && *dend == '\0' && f > 0.0 && f < 1.0)
                dsp_f = f;
            else if (g.n_mtp > 0)
                std::fprintf(stderr, "ds4: DS4_DSPARK_VRAM=%s is not a fraction in (0, 1): ignored, the drafter keeps all its experts on the GPU\n", dv);
        }
        // per group: what its tightest member has left (each member holds its part of every VRAM expert of the
        // group's layers, its unit bytes a slot - counted at the members' mean: an uneven split's odd blocks go round
        // the members layer by layer, so each member's total comes to about the mean's)
        auto ucount = [](const Layer& l) {
            double s = 0;
            for (int m = 0; m < l.nm; ++m) s += (double) unit(member(l, m));
            return s / l.nm;
        };
        // DS4_PLACE_BY_MISS (a file was read): a trunk layer's count is its uniform one (frac x n_exp, real) times its weight over
        // the group's mean, kept within kPlaceBandLo .. kPlaceBandHi of the uniform one (floor of the low end, ceiling of the high
        // end, never more than n_exp).  The total is then brought under the budget (the layers furthest above their uniform count
        // give back first), and what is left goes one expert a round to the heaviest layers under their high end.  One line says it.
        auto split_by_miss = [&](int gi, double frac, double budget_t) {
            std::vector<size_t> el;   // the group's trunk layers with VRAM experts (a cpu_only layer has none)
            for (size_t i = 0; i < L.size(); ++i)
                if (L[i].grp == gi && !L[i].mtp && !L[i].cpu_only) el.push_back(i);
            if (el.empty()) return;
            double wm = 0.0;
            for (size_t i : el) wm += pl_layer_w(L[i]);
            wm /= (double) el.size();
            const size_t n = el.size();
            std::vector<double> w(n), ref(n), cost(n);
            std::vector<int> lo_n(n), hi_n(n), cnt(n);
            double wlo = 1e300, whi = -1e300, ref_sum = 0.0;
            for (size_t k = 0; k < n; ++k) {
                const Layer& l = L[el[k]];
                w[k] = wm > 0.0 ? pl_layer_w(l) / wm : 1.0;
                ref[k] = frac * l.n_exp;
                cost[k] = (double) ucount(l);
                lo_n[k] = (int) std::floor(kPlaceBandLo * ref[k]);
                hi_n[k] = std::min(l.n_exp, (int) std::ceil(kPlaceBandHi * ref[k]));
                cnt[k] = std::max(lo_n[k], std::min(hi_n[k], (int) std::lround(ref[k] * w[k])));
                wlo = std::min(wlo, w[k]);
                whi = std::max(whi, w[k]);
                ref_sum += ref[k];
            }
            double used = 0.0;
            for (size_t k = 0; k < n; ++k) used += cost[k] * cnt[k];
            // the low ends fit the budget (their sum is frac x the experts' bytes, at most budget_t), so this stops at the budget
            while (used > budget_t) {
                size_t best = n;
                double bs = -1.0;
                for (size_t k = 0; k < n; ++k)
                    if (cnt[k] > lo_n[k] && (double) cnt[k] / std::max(ref[k], 1e-9) > bs) {
                        bs = (double) cnt[k] / std::max(ref[k], 1e-9);
                        best = k;
                    }
                if (best == n) break;
                --cnt[best];
                used -= cost[best];
            }
            std::vector<size_t> by_w(n);
            std::iota(by_w.begin(), by_w.end(), size_t{0});
            std::stable_sort(by_w.begin(), by_w.end(), [&](size_t a, size_t b) { return w[a] > w[b]; });
            for (bool grew = true; grew;) {
                grew = false;
                for (size_t k : by_w)
                    if (cnt[k] < hi_n[k] && used + cost[k] <= budget_t) {
                        ++cnt[k];
                        used += cost[k];
                        grew = true;
                    }
            }
            int mn = INT_MAX, mx = 0, at_lo = 0, at_hi = 0;
            for (size_t k = 0; k < n; ++k) {
                L[el[k]].n_vram = cnt[k];
                mn = std::min(mn, cnt[k]);
                mx = std::max(mx, cnt[k]);
                at_lo += cnt[k] == lo_n[k] && cnt[k] != hi_n[k];
                at_hi += cnt[k] == hi_n[k];
            }
            std::fprintf(stderr,
                         "ds4 place-by-miss (DS4_PLACE_BY_MISS=1): group %d: loaded %s; weights x%.2f..x%.2f (mean 1 over %zu layers); "
                         "VRAM experts per layer %d..%d (uniform %.1f); %d layers at the low end, %d at the high end; %.2f of %.2f GB\n",
                         gi, pl_path.c_str(), wlo, whi, n, mn, mx, ref_sum / (double) n, at_lo, at_hi, used / 1e9, budget_t / 1e9);
        };
        // DS4_PLACE_BY_VALUE (default ON, =0 off): the VRAM slots by marginal value.  The profile counts every (layer, expert) pick; the next slot goes to
        // the layer whose next-best uncached expert is hottest (per byte), until the budget is used - the allocation that maximises the profile's picks served from
        // VRAM.  A layer's count stays within kPlaceBandLo .. kPlaceBandHi of the uniform one.  It reads the profile only, so there is no feedback to oscillate and
        // nothing to settle.  Returns false (the original split runs) when the group's layers have no counts yet (a first start) or the floors would not fit.
        const bool place_val_on = env_f("DS4_PLACE_BY_VALUE", 1.0f) != 0.0f;
        auto split_by_value = [&](int gi, double frac, double budget_t) -> bool {
            std::vector<size_t> el;
            for (size_t i = 0; i < L.size(); ++i)
                if (L[i].grp == gi && !L[i].mtp && !L[i].cpu_only) el.push_back(i);
            if (el.empty()) return false;
            const size_t n = el.size();
            std::vector<std::vector<uint32_t>> sc(n);
            std::vector<double> cost(n), ref(n);
            std::vector<int> lo_n(n), hi_n(n), cnt(n), uni(n);
            uint64_t any = 0;
            for (size_t k = 0; k < n; ++k) {
                const Layer& l = L[el[k]];
                const uint32_t* pp = prof.data() + (size_t) l.il * g.n_exp;
                sc[k].assign(pp, pp + l.n_exp);
                std::sort(sc[k].begin(), sc[k].end(), std::greater<uint32_t>());
                for (uint32_t v : sc[k]) any += v;
                cost[k] = (double) ucount(l);
                ref[k] = frac * l.n_exp;
                lo_n[k] = (int) std::floor(kPlaceBandLo * ref[k]);
                hi_n[k] = std::min(l.n_exp, (int) std::ceil(kPlaceBandHi * ref[k]));
                uni[k] = std::min(l.n_exp, (int) std::floor(ref[k]));
                cnt[k] = lo_n[k];
            }
            if (any == 0) return false;
            double used = 0.0;
            for (size_t k = 0; k < n; ++k) used += cost[k] * cnt[k];
            if (used > budget_t) return false;
            using Cand = std::pair<double, size_t>;   // (value per byte of the layer's next expert, n - layer: the lower layer first on a tie)
            std::priority_queue<Cand> pq;
            auto push = [&](size_t k) {
                if (cnt[k] < hi_n[k]) pq.push({(double) sc[k][(size_t) cnt[k]] / cost[k], n - k});
            };
            for (size_t k = 0; k < n; ++k) push(k);
            while (!pq.empty()) {
                const size_t k = n - pq.top().second;
                pq.pop();
                if (used + cost[k] > budget_t) continue;   // (this layer's slot does not fit; a cheaper layer's may)
                ++cnt[k];
                used += cost[k];
                push(k);
            }
            double hit_v = 0.0, hit_u = 0.0, tot = 0.0;
            int mn = INT_MAX, mx = 0;
            for (size_t k = 0; k < n; ++k) {
                L[el[k]].n_vram = cnt[k];
                mn = std::min(mn, cnt[k]);
                mx = std::max(mx, cnt[k]);
                for (size_t e = 0; e < sc[k].size(); ++e) {
                    tot += sc[k][e];
                    if ((int) e < cnt[k]) hit_v += sc[k][e];
                    if ((int) e < uni[k]) hit_u += sc[k][e];
                }
            }
            std::fprintf(stderr, "ds4 place-by-value (DS4_PLACE_BY_VALUE): group %d: VRAM experts per layer %d..%d (uniform %.1f); the profile's picks served from VRAM %.2f%% "
                                 "(uniform split %.2f%%); %.2f of %.2f GB\n", gi, mn, mx, ref[0], tot > 0 ? 100.0 * hit_v / tot : 0.0, tot > 0 ? 100.0 * hit_u / tot : 0.0,
                         used / 1e9, budget_t / 1e9);
            return true;
        };
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            double budget = 1e300;
            bool charged = false;
            for (int m : groups[gi].mem) {
                cudaSetDevice(devs[(size_t) m].id);
                size_t fr = 0, tot = 0;
                CK(cudaMemGetInfo(&fr, &tot));
                fr = uma_free(devs[(size_t) m].id, fr);
                // (an integrated GPU, Windows: its memory is the system's.  What it allocates after the experts - the long
                // prompt's buffers, the GEMM workspaces - spills into RAM when the experts took every byte of the GPU's
                // address space, and on a 32K prompt that ran the machine out of RAM.  So the experts leave room for them,
                // growing with the context.  DS4_UMA_GPU_RESERVE_GB: that room, tests)
                double uma_extra = 0.0;
                if (commit_charged(devs[(size_t) m])) {
                    uma_extra = (4.0 + 2.0e-4 * std::max(0.0, (double) o.max_context - 16384.0)) * (double) (1ull << 30);
                    if (const char* v = std::getenv("DS4_UMA_GPU_RESERVE_GB")) uma_extra = std::atof(v) * (double) (1ull << 30);
                }
                budget = std::min(budget, std::max(0.0, ((double) fr - (double) ((size_t) o.reserve_mib << 20) - uma_extra)) *
                                              o.vram_experts);
#if defined(STRATA_METAL)
                if (o.vram_experts_auto && std::getenv("DS4_NO_AUTO_VX") == nullptr) {
                    const double cap = metal_expert_cap();
                    if (cap < budget) {
                        std::fprintf(stderr, "ds4: expert share: %.1f GB of VRAM experts (the RAM cap leaves %.1f GB; --vram-experts sets it)\n",
                                     cap / 1e9, cap / 1e9);
                        budget = cap;
                    }
                }
#endif
                charged = charged || commit_charged(devs[(size_t) m]);
            }
            if (charged && room < 1e300) {   // (each member's slots charged: the group's share of the room)
                double all = 0;
                for (const Layer& l : L)
                    if (l.grp == (int) gi) all += (double) unit(l) * l.n_exp;
                const double nm = (double) groups[gi].mem.size(), capped = std::min(budget, room / nm);
                kept += std::max(0.0, std::min(budget, all) - std::min(capped, all)) * nm;
                budget = capped;
                room = std::max(0.0, room - std::min(budget, all) * nm);
            }
            double budget_t = budget;   // the drafter's experts first, all of them (every draft uses its blocks)
            for (Layer& l : L)
                if (l.grp == (int) gi && l.mtp) {
                    if (dsp_f > 0.0)   // DS4_DSPARK_VRAM: its hottest fraction (the profile's order, in place_experts' layer loop)
                        l.n_vram = std::min({l.n_exp, (int) std::floor(dsp_f * l.n_exp), (int) std::floor(budget_t / (double) ucount(l))});
                    else
                        l.n_vram = std::min(l.n_exp, (int) std::floor(budget_t / (double) ucount(l)));
                    budget_t -= (double) l.n_vram * ucount(l);
                }
            double want = 0;
            for (const Layer& l : L)
                if (l.grp == (int) gi && !l.mtp && !l.cpu_only) want += (double) ucount(l) * l.n_exp;
            const double frac = want > 0 ? std::min(1.0, std::max(0.0, budget_t) / want) : 0.0;
            for (Layer& l : L) {
                if (l.grp != (int) gi || l.mtp) continue;
                if (l.cpu_only) {   // (its type has no device kernel: the CPU lane reads every expert of it)
                    l.n_vram = 0;
                    continue;
                }
                l.n_vram = std::min(l.n_exp, (int) std::floor(frac * l.n_exp));
                // never more than fits: the floor of each layer's share can still round up the total
                while (l.n_vram > 0 && (double) ucount(l) * l.n_vram > budget) --l.n_vram;
            }
            double used = 0;
            for (Layer& l : L)
                if (l.grp == (int) gi) used += (double) ucount(l) * l.n_vram;
            if (place_val_on && split_by_value((int) gi, frac, budget_t)) {
                // DS4_PLACE_BY_VALUE: the split by the profile's marginal value (its own band and budget) replaced the floors-left pass
            } else if (pl_on && pl_loaded) {   // DS4_PLACE_BY_MISS: the split by the measured misses (its own band and budget) replaces the floors-left pass
                split_by_miss((int) gi, frac, budget_t);
            } else {
                // what the floors left: whole experts, layer by layer
                // (one expert per layer per round, in layer order, so the leftovers spread evenly: a layer-by-layer fill piled about 40 on the first
                // layer against a mean of 7; same total and the same budget test, cpu_only layers (and the drafter's, which got its share above) untouched)
                for (bool grew = true; grew;) {
                    grew = false;
                    for (Layer& l : L) {
                        if (l.grp != (int) gi || l.cpu_only || l.mtp) continue;
                        if (l.n_vram < l.n_exp && used + (double) ucount(l) <= budget) {
                            ++l.n_vram;
                            used += (double) ucount(l);
                            grew = true;
                        }
                    }
                }
            }
            xs_layout_apply((int) gi, ucount);   // (DS4_SLOT_SHARE / DS4_CROSS_SWAP with a saved layout file: the same total, shared by the layers' miss shares)
        }
        if (kept > 0) {   // the commit kept experts off the GPU: say so, and the page file that keeps them on it
            const os::Commit c = os::commit();
            const double gib = (double) (1ull << 30);
            const double pf = c.limit != ~uint64_t{0} && c.ram != ~uint64_t{0} && c.limit > c.ram ? (double) (c.limit - c.ram) : 0.0;
            commit_kept = kept;
            pagefile_hint = std::ceil((pf + kept) / gib);
            std::fprintf(stderr,
                         "ds4: WARNING: %.1f GB of experts stay off the GPU - Windows charges the GPU's memory to its "
                         "commit (RAM + page file) and can commit only %.1f GB more for them (%.0f GB kept for the "
                         "other programs). A page file of %.0f GB (%.0f MB; now %.0f GB) keeps them on the GPU: System "
                         "> About > Advanced system settings > Performance > Advanced > Virtual memory, then restart\n",
                         kept / 1e9, room0 / 1e9, commit_margin() / 1e9, pagefile_hint, pagefile_hint * 1024.0, pf / gib);
        } else if (room0 < 1e300 && o.verbose) {
            std::fprintf(stderr, "ds4: Windows' commit has room for the GPU's experts (%.1f GB beside %.0f GB for the other "
                                 "programs)\n", room0 / 1e9, commit_margin() / 1e9);
        }
        for (Layer& l : L) {
            // the hottest experts of the profile first, then by index
            std::vector<int> order((size_t) l.n_exp);
            std::iota(order.begin(), order.end(), 0);
            const uint32_t* p = prof.data() + (size_t) l.il * g.n_exp;
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return p[a] > p[b]; });
            l.slot.assign((size_t) l.n_exp, -1);
            l.host.assign((size_t) l.n_exp, nullptr);
            // a layer with experts on both sides keeps one VRAM slot free for the cache's swaps
            l.n_slots = std::min(l.n_vram, l.n_exp);
            if (o.expert_cache && l.n_slots >= 2 && l.n_slots < l.n_exp) {   // (every expert fits: nothing to swap)
                l.n_vram = l.n_slots - 1;
                l.spare_vram = l.n_slots - 1;
            } else {
                l.n_vram = l.n_slots;
                l.spare_vram = -1;
            }
            for (int i = 0; i < l.n_vram; ++i) l.slot[(size_t) order[(size_t) i]] = i;
            for (int m = 0; m < l.nm && l.n_slots > 0; ++m) {
                Layer& x = member(l, m);
                Dev& d = devs[(size_t) x.dev];
                cudaSetDevice(d.id);
                void* v = nullptr;
                if (cudaMalloc(&v, (size_t) l.n_slots * unit(x)) != cudaSuccess) {
                    err = "cudaMalloc of layer " + std::to_string(l.il) + "'s " + std::to_string(l.n_slots) +
                          " experts on CUDA" + std::to_string(d.id) + " failed";
                    return false;
                }
                d.allocs.push_back(v);
                d.experts += (size_t) l.n_slots * unit(x);
                x.vram_base = (uint8_t*) v;
            }
            l.heat.assign((size_t) l.n_exp, 0.0f);
            if (swap2_on) l.rep2.assign((size_t) l.n_exp, 0.0f);   // S9: the replaced picks (empty when the switch is off)
            {   // the profile as the starting heat: its counts scaled to ~512 hits a layer
                double sum = 0;
                for (int e = 0; e < l.n_exp; ++e) sum += p[e];
                const double sc = sum > 0 ? 512.0 / sum : 0.0;
                for (int e = 0; e < l.n_exp; ++e) l.heat[(size_t) e] = (float) (p[e] * sc);
            }
            const int n_host = l.n_exp - l.n_vram;
            {   // the CPU lane's parts of an expert (in place: the whole expert, its pieces where the file has them)
                size_t off = 0;
                for (int r = 0; r < 3; ++r) {
                    const int k = r < 2 ? g.dim : g.ff, nf = r < 2 ? g.ff : g.dim, n = nf / NH;
                    l.hl.k[r] = k;
                    l.hl.n[r] = n;
                    l.hl.trellis[r] = file_experts ? l.piece_src[r][0] : off;
                    off += align256((size_t) (k / 16) * (n / 16) * 32 * l.lay.K[r]);
                    l.hl.suh[r] = file_experts ? l.piece_src[r][1] : off;
                    off += align256((size_t) k * 2);
                    l.hl.svh[r] = file_experts ? l.piece_src[r][2] : off;
                    off += align256((size_t) n * 2);
                }
                l.hl.bytes = off;
            }
            l.hh.assign((size_t) l.n_exp, {nullptr, nullptr, nullptr, nullptr});
            if (l.lay.fmt == gg::kFmtMXFP4) {   // a GGUF's: read in place from the file's mapping
                for (int e = 0; e < l.n_exp; ++e)
                    if (l.slot[(size_t) e] < 0) l.host[(size_t) e] = (uint8_t*) mx_mat(l, e, 0);
            } else if (file_experts) {   // every expert's file mapped (the cache's swaps hand VRAM experts back to the files)
                for (int e = 0; e < l.n_exp; ++e)
                    if (pk.map(l.region_file[(size_t) e]) == nullptr) {
                        err = "mapping " + pk.files[(size_t) l.region_file[(size_t) e]] + " failed";
                        return false;
                    }
                for (int e = 0; e < l.n_exp; ++e)
                    if (l.slot[(size_t) e] < 0) {
                        l.hh[(size_t) e][0] = file_part(l, e);
                        l.host[(size_t) e] = l.hh[(size_t) e][0];
                    }
            } else if (n_host > 0) {
                const int n_parts = n_host + (l.spare_vram >= 0 ? 1 : 0);   // (+ the cache's spare)
                const size_t bytes = (size_t) n_parts * l.hl.bytes;
                for (int X = 0; X < NH; ++X) {
                    void* m = node_map(bytes, X, NH);
                    if (m == nullptr) {
                        err = "host memory for layer " + std::to_string(l.il) + "'s " + std::to_string(n_host) +
                              " CPU experts (" + std::to_string(bytes >> 20) + " MiB on node " + std::to_string(X) + ")";
                        return false;
                    }
                    host_maps.emplace_back(m, bytes);
                    int hi = 0;
                    for (int e = 0; e < l.n_exp; ++e)
                        if (l.slot[(size_t) e] < 0) l.hh[(size_t) e][(size_t) X] = (uint8_t*) m + (size_t) (hi++) * l.hl.bytes;
                    if (l.spare_vram >= 0) l.spare_host[(size_t) X] = (uint8_t*) m + (size_t) hi * l.hl.bytes;
                }
                for (int e = 0; e < l.n_exp; ++e)
                    if (l.slot[(size_t) e] < 0) l.host[(size_t) e] = l.hh[(size_t) e][0];
            }
            l.vm.assign((size_t) l.n_exp, {});
            if (l.nm == 1)   // (the host-routed window path's views: a group's members take the device-routed path)
                for (int e = 0; e < l.n_exp; ++e)
                    if (l.slot[(size_t) e] >= 0) set_vm(l, e, l.slot[(size_t) e]);
            if (!halloc(l.tab_pin, (size_t) 2 * l.nm, err)) return false;
            for (int m = 0; m < l.nm; ++m) {
                Layer& x = member(l, m);
                std::vector<unsigned long long> tab((size_t) l.n_exp, 0ull);
                for (int e = 0; e < l.n_exp; ++e)
                    if (l.slot[(size_t) e] >= 0)
                        tab[(size_t) e] = (unsigned long long) (x.vram_base + (size_t) l.slot[(size_t) e] * unit(x));
                cudaSetDevice(devs[(size_t) x.dev].id);
                CK(cudaMemcpy(x.vram_tab, tab.data(), tab.size() * 8, cudaMemcpyHostToDevice));
            }
        }
        if (dsp_f > 0.0 && g.n_mtp > 0) {   // (after the spare: the counts are the final ones)
            const Layer& m0 = L[(size_t) g.nl];
            double saved = 0.0;
            for (const Layer& l : L)
                if (l.mtp) saved += (double) (l.n_exp - l.n_vram) * ucount(l);
            std::fprintf(stderr, "ds4: DS4_DSPARK_VRAM=%.2f: the drafter keeps %d of its %d experts a block on the GPU (%.2f GB), "
                                 "the rest computed from RAM like the trunk's misses; %.2f GB more for the trunk's experts\n",
                         dsp_f, m0.n_vram, m0.n_exp, (double) m0.n_vram * ucount(m0) / 1e9, saved / 1e9);
        }
        return true;
    }

    // a GGUF's VRAM experts, in file order, by a few threads through pinned staging blobs (the CPU lane's stay in the
    // file: the mapping reads them on first use)
    bool load_experts_mx(std::string& err) {
        struct Job {
            int layer, e;
        };
        std::vector<Job> jobs;
        size_t maxb = 0;
        for (const Layer& l : L) {
            maxb = std::max(maxb, l.blob);
            for (int e = 0; e < l.n_exp; ++e)
                if (l.slot[(size_t) e] >= 0) jobs.push_back({l.il, e});
        }
        std::sort(jobs.begin(), jobs.end(), [&](const Job& a, const Job& b) {
            const Layer &la = L[(size_t) a.layer], &lb = L[(size_t) b.layer];
            if (la.mx_file[0] != lb.mx_file[0]) return la.mx_file[0] < lb.mx_file[0];
            return la.mx_off[0] + (uint64_t) a.e * la.mx_stride[0] < lb.mx_off[0] + (uint64_t) b.e * lb.mx_stride[0];
        });
        std::atomic<size_t> next{0};
        std::atomic<bool> failed{false};
        std::mutex emu;
        std::string ferr;
        std::atomic<int64_t> done_bytes{0};
        const double t0 = now_ms();
        std::vector<std::thread> th;
        for (int t = 0; t < 12; ++t)
            th.emplace_back([&] {
                uint8_t *stage = nullptr, *stage2 = nullptr;
                cudaHostAlloc((void**) &stage, maxb, cudaHostAllocPortable);
                cudaHostAlloc((void**) &stage2, maxb, cudaHostAllocPortable);
                for (;;) {
                    const size_t i = next.fetch_add(1);
                    if (i >= jobs.size() || failed.load()) break;
                    const Layer& l = L[(size_t) jobs[i].layer];
                    const int e = jobs[i].e;
                    bool ok = stage != nullptr && stage2 != nullptr && read_mx(l, e, stage);
                    for (int m = 0; m < l.nm && ok; ++m) {   // (a group: each member its part)
                        const Layer& x = member(l, m);
                        cudaSetDevice(devs[(size_t) x.dev].id);
                        if (l.nm > 1) blob_to_half(l, stage, m, stage2);
                        ok = cudaMemcpy(x.vram_base + (size_t) l.slot[(size_t) e] * unit(l), l.nm > 1 ? stage2 : stage,
                                        unit(l), cudaMemcpyHostToDevice) == cudaSuccess;
                    }
                    if (!ok) {
                        std::lock_guard<std::mutex> lk(emu);
                        ferr = "loading layer " + std::to_string(l.il) + " expert " + std::to_string(e) + " failed";
                        failed.store(true);
                        break;
                    }
                    const int64_t db = done_bytes.fetch_add((int64_t) l.blob) + (int64_t) l.blob;
                    if (o.verbose && (i % 1024) == 0)
                        std::fprintf(stderr, "ds4: experts %zu / %zu (%.1f GB, %.2f GB/s)\n", i, jobs.size(), db / 1e9,
                                     db / 1e6 / std::max(1.0, now_ms() - t0));
                }
                if (stage) cudaFreeHost(stage);
                if (stage2) cudaFreeHost(stage2);
            });
        for (auto& t : th) t.join();
        if (failed.load()) {
            err = ferr;
            return false;
        }
        // as load_experts in place: the VRAM experts' pages leave the cache, the most-routed of the others (the
        // profile's share of their layer, then by index) are read once, up to warm_bytes, so the cache starts with them
        struct Warm {
            int layer, e;
            double share;
        };
        std::vector<Warm> warm;
        for (const Layer& l : L) {
            const uint32_t* p = prof.data() + (size_t) l.il * g.n_exp;
            double sum = 0;
            for (int e = 0; e < l.n_exp; ++e) sum += p[e];
            for (int e = 0; e < l.n_exp; ++e) {
                if (l.slot[(size_t) e] >= 0) {
                    for (int r = 0; r < 3; ++r)
                        os::advise(pk.fds[(size_t) l.mx_file[r]], (l.mx_off[r] + (uint64_t) e * l.mx_stride[r]), mx_part_bytes(l, r), false);
                } else {
                    warm.push_back({l.il, e, (sum > 0 ? p[e] / sum : 0.0) * pl_layer_w(l)});   // (DS4_PLACE_BY_MISS: the layer's weight; 1 when off)
                }
            }
        }
        std::stable_sort(warm.begin(), warm.end(), [](const Warm& a, const Warm& b) { return a.share > b.share; });
        if (!ram_tier && !warm.empty()) {   // copied into RAM (copy_experts decides), the rest read ahead into what is left
            std::vector<std::pair<int, int>> hot;
            for (const Warm& w : warm) hot.push_back({w.layer, w.e});
            if (!copy_experts(hot, err)) return false;
            if (copy_mode) {
                warm.erase(std::remove_if(warm.begin(), warm.end(),
                                          [&](const Warm& w) { return L[(size_t) w.layer].ram[(size_t) w.e] >= 0; }),
                           warm.end());
                const uint64_t av = ram_avail();
                if (av != ~uint64_t{0}) warm_bytes = av > kRamMargin ? std::min<uint64_t>(warm_bytes, av - kRamMargin) : 0;
            }
        }
        if (ram_tier && warm_bytes > 0 && !warm.empty()) {
            // chunks of 32 slots up to warm_bytes (all the RAM the rest leaves, kRamMargin kept), one slot kept free for
            // a move in; the hottest experts read in, their pages then dropped from the page cache.  Plain memory, not
            // pinned: only the CPU reads it (what goes to a GPU passes the pinned staging), and pinned memory is capped on
            // Windows - the engine's own pinned buffers come after this
            const size_t want = std::min(warm.size(), (size_t) (warm_bytes / maxb));
            while (ram_slots.size() < want + 1) {
                const size_t n = std::min<size_t>(32, want + 1 - ram_slots.size());
                uint8_t* c = (uint8_t*) os::anon_alloc(n * maxb, -1, 1);
                if (c == nullptr) break;
                ram_chunks.push_back(c);
                ram_chunk_bytes.push_back(n * maxb);
                for (size_t i = 0; i < n; ++i) ram_slots.push_back(c + i * maxb);
            }
            ram_held = ram_slots.empty() ? 0 : (int) ram_slots.size() - 1;
            for (Layer& l : L)
                if (l.lay.fmt == gg::kFmtMXFP4) l.ram.assign((size_t) l.n_exp, -1);
            std::atomic<size_t> ri{0};
            std::atomic<bool> rfail{false};
            std::vector<std::thread> rt;
            for (int t = 0; t < 12 && ram_held > 0; ++t)
                rt.emplace_back([&] {
                    for (size_t i; (i = ri.fetch_add(1)) < (size_t) ram_held;) {
                        const Layer& l = L[(size_t) warm[i].layer];
                        if (!read_mx_file(l, warm[i].e, ram_slots[i])) rfail.store(true);
                        for (int r = 0; r < 3; ++r)
                            os::advise(pk.fds[(size_t) l.mx_file[r]], l.mx_off[r] + (uint64_t) warm[i].e * l.mx_stride[r],
                                       mx_part_bytes(l, r), false);
                    }
                });
            for (auto& t : rt) t.join();
            if (rfail.load()) {
                err = "reading the RAM tier's experts from the model's files failed";
                return false;
            }
            for (int i = 0; i < ram_held; ++i) L[(size_t) warm[(size_t) i].layer].ram[(size_t) warm[(size_t) i].e] = i;
            if (ram_held > 0) ram_free.push_back(ram_held);
            if (o.expert_cache && ram_held > 0) ram_th = std::thread([this] { ram_loop(); });
            if (o.verbose)
                std::fprintf(stderr, "ds4: RAM tier: %d experts (%.1f GB of RAM), the hottest after VRAM's; the other %zu "
                                     "read from the model's files (%.1f s)\n",
                             ram_held, ram_slots.size() * (double) maxb / 1e9, warm.size() - (size_t) ram_held,
                             (now_ms() - t0) / 1000.0);
            return true;
        }
        size_t nw = 0;
        for (double b = 0; nw < warm.size() && b + (double) L[(size_t) warm[nw].layer].blob <= (double) warm_bytes; ++nw)
            b += (double) L[(size_t) warm[nw].layer].blob;
        std::atomic<size_t> wi{0};
        std::vector<std::thread> wt;
        for (int t = 0; t < 12 && nw > 0; ++t)
            wt.emplace_back([&] {
                std::vector<uint8_t> buf(maxb);
                for (size_t i; (i = wi.fetch_add(1)) < nw;) read_mx(L[(size_t) warm[i].layer], warm[i].e, buf.data());
            });
        for (auto& t : wt) t.join();
        if (o.verbose && nw > 0)
            std::fprintf(stderr, "ds4: %zu CPU-lane experts read ahead (%.1f GB) in %.1f s\n", nw,
                         nw * (double) L[0].blob / 1e9, (now_ms() - t0) / 1000.0);
        return true;
    }

    // a GGUF's CPU-lane experts copied into RAM (copy_mode), decided once VRAM's are in - on a unified-memory APU the GPU
    // has taken its share of the RAM by then, so the copies only get what it leaves.  `hot`: the CPU lane's experts, the
    // most-routed first.  --mmap-experts off: all that fit beside kRamMargin (a warning if not all do); on and auto:
    // none - read in place: the page cache follows a conversation's experts where a static set (the profile's
    // hottest) does not (the RAM tier's lesson), and copies that all fit were no faster; DS4_COPY_GB=<n>: the
    // hottest n GB (the static hybrid, for tests).  Each copy in NH parts on the NUMA nodes (DS4_COPY_NUMA=1: one), read from the files in file
    // order by a few threads, anonymous memory on huge pages (Windows: plain), not pinned (only the CPU reads it; what
    // goes to a GPU passes the pinned staging) - a layer that cannot get its memory keeps its experts in place
    bool copy_experts(const std::vector<std::pair<int, int>>& hot, std::string& err) {
        if (o.mmap_experts > 0 || hot.empty()) return true;
        const double t0 = now_ms();
        auto spare_of = [&](const Layer& l) { return o.expert_cache && l.spare_vram >= 0 ? 1 : 0; };
        double all = 0;
        {
            std::vector<char> seen(L.size(), 0);
            for (const auto& h : hot) {
                const Layer& l = L[(size_t) h.first];
                all += (double) l.blob * (1 + (seen[(size_t) l.il]++ == 0 ? spare_of(l) : 0));
            }
        }
        const uint64_t avail = ram_avail();
        // (Windows: the copies are committed memory, within what its commit still has beside the other programs' margin)
        // DS4_COPY_HUGETLB: the arena comes from the kernel's huge-page pool, which MemAvailable does not count: add
        // its free bytes so the full copy is taken when the pool holds it.
        // 0.2.7: DS4_COPY_HUGETLB unset = ON when the reserved pool already holds the whole copy (HugePages_Free), else the
        // ordinary arena exactly as before; =0 is the off switch, =1 asks for it anyway (a smaller pool is used, the rest warns).
        const uint64_t pool_free = os::huge_free_bytes();
        const bool huge_arena = strata::ds4::copy_hugetlb_default(env_tri("DS4_COPY_HUGETLB"), (double) pool_free, all, defaults_026());
        if (huge_arena && std::getenv("DS4_COPY_HUGETLB") == nullptr)
            std::fprintf(stderr, "ds4: the reserved huge-page pool (%.1f GB free) holds the whole copy (%.1f GB): the arena on 2 MB pages "
                                 "(DS4_COPY_HUGETLB=0 keeps the ordinary arena)\n", (double) pool_free / 1e9, all / 1e9);
        bool arena_all_huge = huge_arena;   // (every chunk really from the pool: the pin below needs that)
        const double pool = huge_arena ? (double) pool_free : 0.0;
        const double can = std::min(avail == ~uint64_t{0} ? 1e300 : std::max(0.0, (double) avail - (double) kRamMargin) + pool,
                                    commit_room());
        // (auto: none - copies that all fit were measured no faster than the page cache: the CPU lane's rows are
        // compute-bound, ~46 GB/s from either on 2 Xeon sockets, NUMA parts included; a part copied cost decode speed
        // on 64 GB and on 32 GB of RAM)
        double budget = o.mmap_experts == 0 ? std::min(all, can) : auto_copy_all && all <= can ? all : 0.0;   // (auto: all or none)
        if (const char* v = std::getenv("DS4_COPY_GB")) budget = std::atof(v) * 1e9;
        if (o.mmap_experts < 0 && auto_copy_all && all > can)
            std::fprintf(stderr, "ds4: the CPU lane's experts (%.1f GB) do not all fit the RAM this process can get now (%.1f GB beside %.0f GB for "
                                 "the rest): read in place from the model's files (--mmap-experts off copies what fits)\n", all / 1e9, can / 1e9, kRamMargin / 1e9);
        if (o.mmap_experts == 0 && all > can)
            std::fprintf(stderr, "ds4: --mmap-experts off: the CPU lane's experts (%.1f GB) do not all fit the RAM this "
                                 "process can get (%.1f GB beside %.0f GB for the rest) - the most-routed copied, the "
                                 "others read in place\n", all / 1e9, can / 1e9, kRamMargin / 1e9);
        if (auto_copy_all && budget > 0)
            std::fprintf(stderr, "ds4: --mmap-experts auto: the CPU lane's experts (%.1f GB) fit the RAM this process can get (%.1f GB beside %.0f GB for "
                                 "the rest): copied in at load, no demand store (--mmap-experts on keeps them in place)\n", all / 1e9, can / 1e9, kRamMargin / 1e9);
        if (budget <= 0) {
            if (o.verbose)
                std::fprintf(stderr, "ds4: the CPU lane's experts (%.1f GB) stay in place: the RAM this process can get "
                                     "(%.1f GB beside %.0f GB for the rest) does not hold them all\n",
                             all / 1e9, can / 1e9, kRamMargin / 1e9);
            return true;
        }
        // NUMA parts: whole rows of each matrix, so any row count the nodes divide
        int nh = (int) std::min<size_t>(2, std::max<size_t>(1, cores.size()));
        if (const char* v = std::getenv("DS4_COPY_NUMA"))   // (0 / 1: one part; 2: two, even on one node - a test)
            nh = std::atoi(v) >= 2 ? 2 : 1;
        if (g.ff % nh != 0 || g.dim % nh != 0) nh = 1;
        NH = nh;
        cp_lay.assign(L.size(), {0, 0, 0, 0});
        for (const Layer& l : L) {
            size_t off = 0;
            for (int r = 0; r < 3; ++r) {
                cp_lay[(size_t) l.il][(size_t) r] = off;
                off += align256((size_t) (mx_n(r) / NH) * mx_row_b(l, r));
            }
            cp_lay[(size_t) l.il][3] = off;
        }
        // the hottest that fit the budget (a layer's first one brings its spare)
        std::vector<int> n_copy(L.size(), 0);
        double used = 0;
        size_t take = 0;
        for (; take < hot.size(); ++take) {
            const Layer& l = L[(size_t) hot[take].first];
            const double add = (double) l.blob * (1 + (n_copy[(size_t) l.il] == 0 ? spare_of(l) : 0));
            if (used + add > budget) break;
            used += add;
            ++n_copy[(size_t) l.il];
        }
        // each layer's slots: one block per node of (copies + spare) parts
        std::vector<int> first(L.size(), -1);
        copy_spare.assign(L.size(), -1);
        for (Layer& l : L) {
            l.ram.assign((size_t) l.n_exp, -1);
            const int ns = n_copy[(size_t) l.il] + (n_copy[(size_t) l.il] > 0 ? spare_of(l) : 0);
            if (ns == 0) continue;
            const size_t part = cp_lay[(size_t) l.il][3], bytes = (size_t) ns * part;
            std::array<uint8_t*, 2> base = {nullptr, nullptr};
            // DS4_COPY_HUGETLB=1: the arena on explicit 2 MB pages (the pool must be reserved), so a pin of it keeps
            // 2 MB pages and the prompt's DMA reads stay stable (a THP arena pinned by cudaHostRegister runs in 4 KB
            // pages: measured 11.9 s one prompt, 30.4 s the next for the same 140 GB)
            const bool huge = huge_arena;
            bool ok = true;
            for (int X = 0; X < NH && ok; ++X) {
                size_t got = bytes;
                base[(size_t) X] = (uint8_t*) (huge ? os::huge_alloc(bytes, &got) : node_map(bytes, X, NH));
                if (huge && base[(size_t) X] == nullptr) {   // no pool on this machine: the ordinary arena instead
                    static bool warned = false;
                    if (!warned) {
                        std::fprintf(stderr, "ds4: the 2 MB huge-page arena was asked for but the pool ran out (reserve more: sysctl "
                                             "vm.nr_hugepages=N); using the ordinary arena\n");
                        warned = true;
                    }
                    arena_all_huge = false;
                    got = bytes;
                    base[(size_t) X] = (uint8_t*) node_map(bytes, X, NH);
                }
                ok = base[(size_t) X] != nullptr;
                if (ok) {
                    ram_chunks.push_back(base[(size_t) X]);
                    ram_chunk_bytes.push_back(got);
                }
            }
            if (!ok) {
                std::fprintf(stderr, "ds4: no RAM for layer %d's %d copied experts (%.1f GB): they stay in place\n", l.il,
                             ns, (double) bytes * NH / 1e9);
                n_copy[(size_t) l.il] = 0;
                continue;
            }
            first[(size_t) l.il] = (int) ram_part.size();
            for (int i = 0; i < ns; ++i)
                ram_part.push_back({base[0] + (size_t) i * part, NH > 1 ? base[1] + (size_t) i * part : nullptr});
            if (spare_of(l)) copy_spare[(size_t) l.il] = first[(size_t) l.il] + ns - 1;
        }
        struct Job {
            int layer, e, slot;
        };
        std::vector<Job> jobs;
        {
            std::vector<int> next = first;
            for (size_t i = 0; i < take; ++i) {
                const int il = hot[i].first;
                if (n_copy[(size_t) il] == 0) continue;
                jobs.push_back({il, hot[i].second, next[(size_t) il]++});
            }
        }
        std::sort(jobs.begin(), jobs.end(), [&](const Job& a, const Job& b) {   // (file order: the disk reads ahead)
            const Layer &la = L[(size_t) a.layer], &lb = L[(size_t) b.layer];
            if (la.mx_file[0] != lb.mx_file[0]) return la.mx_file[0] < lb.mx_file[0];
            return la.mx_off[0] + (uint64_t) a.e * la.mx_stride[0] < lb.mx_off[0] + (uint64_t) b.e * lb.mx_stride[0];
        });
        std::atomic<size_t> ji{0};
        std::atomic<bool> bad{false};
        std::atomic<int64_t> done_b{0};
        std::vector<std::thread> th;
        for (int t = 0; t < 12 && !jobs.empty(); ++t)
            th.emplace_back([&] {
                for (size_t i; (i = ji.fetch_add(1)) < jobs.size() && !bad.load();) {
                    const Job& j = jobs[i];
                    const Layer& l = L[(size_t) j.layer];
                    for (int r = 0; r < 3; ++r) {
                        const size_t nb = (size_t) (mx_n(r) / NH) * mx_row_b(l, r);
                        for (int X = 0; X < NH; ++X)
                            if (!pk.read_at(l.mx_file[r], l.mx_off[r] + (uint64_t) j.e * l.mx_stride[r] + (uint64_t) X * nb, nb,
                                            ram_part[(size_t) j.slot][(size_t) X] + cp_lay[(size_t) l.il][(size_t) r]))
                                bad.store(true);
                    }
                    const int64_t db = done_b.fetch_add((int64_t) l.blob) + (int64_t) l.blob;
                    if (o.verbose && i % 2048 == 0)
                        std::fprintf(stderr, "ds4: copying experts %zu / %zu (%.1f GB, %.2f GB/s)\n", i, jobs.size(), db / 1e9,
                                     db / 1e6 / std::max(1.0, now_ms() - t0));
                }
            });
        for (auto& t : th) t.join();
        if (bad.load()) {
            err = "copying the CPU lane's experts from the model's files failed";
            return false;
        }
        for (const Job& j : jobs) L[(size_t) j.layer].ram[(size_t) j.e] = j.slot;
        copy_mode = true;
        ram_held = (int) jobs.size();
        double cb = 0;
        for (const Job& j : jobs) cb += (double) L[(size_t) j.layer].blob;
        std::fprintf(stderr, "ds4: %zu of the CPU lane's %zu experts copied into RAM (%.1f GB, %d NUMA part%s) in %.1f s%s\n",
                     jobs.size(), hot.size(), cb / 1e9, NH, NH > 1 ? "s" : "", (now_ms() - t0) / 1000.0,
                     jobs.size() < hot.size() ? "; the others read in place" : "");
        // DS4_COPY_PIN: pin the copies, so the prompt path DMAs each expert from where it lies instead of copying it to
        // the pinned staging first (the pass streams 122 GB at 6.8 GB/s through the staging, where the RAM-to-staging
        // and DMA probes are 24 and 28 GB/s).  The CPU lane reads the same memory, and pinned 4 KB pages can cost its
        // TLB (an earlier registration measured -15% decode on a 12 GB card, where the CPU lane does nearly all of the
        // decode) - so AUTO (unset) pins when the cards hold at least half the routed experts: the CPU lane is then a
        // minority of the decode and the prompt stream is what hurts.  Measured on 4x R9700, 2.25 bpw (share 0.72),
        // three interleaved pairs: the second 8K prompt of a process 12.0/11.9/11.9 s against 28.8/13.8/12.3 s unpinned,
        // decode 35.42/35.50/34.9-36.0 against 35.43/35.45/34.9-36.0 tok/s (no cost).  DS4_COPY_PIN=0/1 forces it.
        // DS4_COPY_PIN_RO=1: cudaHostRegisterReadOnly (the GPU only reads it).
        // 0.2.7: DS4_COPY_PIN unset = ON when EITHER condition measured reliable holds: (a) the whole arena is on explicit 2 MB pages (a pin of a
        // THP arena registers 4 KB pages and the DMA rate was erratic on the 12 GB cell: 11.9 s one prompt, 30.4 s the next), or (b) the
        // cards hold at least half the routed experts on RDNA4 (4 x R9700: the pin was reliable in 4/4 runs there, see above).  =0 is the off
        // switch, =1 pins any arena.
        const bool pin_copies = strata::ds4::copy_pin_default(env_tri("DS4_COPY_PIN"), arena_all_huge, rdna4(), gpu_expert_share(),
                                                              !ram_chunks.empty(), defaults_026());
        if (pin_copies) {
            const bool ro = std::getenv("DS4_COPY_PIN_RO") != nullptr && std::atoi(std::getenv("DS4_COPY_PIN_RO")) != 0;
            const double tr = now_ms();
            bool ok = true;
            for (size_t i = 0; i < ram_chunks.size() && ok; ++i)
                ok = cudaHostRegister(ram_chunks[i], ram_chunk_bytes[i],
                                      ro ? cudaHostRegisterReadOnly : cudaHostRegisterPortable) == cudaSuccess;
            if (ok) {
                ram_pinned = true;
                std::fprintf(stderr, "ds4: the copied experts pinned in %.1f s (%s): the prompt path DMAs them in place\n",
                             (now_ms() - tr) / 1000.0, ro ? "read-only" : "read-write");
            } else {
                std::fprintf(stderr, "ds4: pinning the copied experts failed: the prompt path stages them\n");
            }
        }
        return true;
    }

    bool load_experts(std::string& err) {
        if (!L.empty() && L[0].lay.fmt == gg::kFmtMXFP4) return load_experts_mx(err);
        // every expert's region, in file order, by a few threads; VRAM ones through a pinned staging blob.  In place
        // (file_experts) the CPU lane's experts are not copied: the most-routed of them (the profile's share of their
        // layer) are read once, up to warm_bytes, so the page cache starts with them, and the VRAM ones' pages are
        // dropped from it again
        struct Job {
            int layer, e;
        };
        std::vector<Job> jobs;
        for (const Layer& l : L)
            for (int e = 0; e < l.n_exp; ++e)
                if (!file_experts || l.slot[(size_t) e] >= 0) jobs.push_back({l.il, e});
        uint64_t warm = 0;
        if (file_experts) {
            std::vector<std::pair<double, Job>> cand;
            for (const Layer& l : L) {
                const uint32_t* p = prof.data() + (size_t) l.il * g.n_exp;
                double sum = 0;
                for (int e = 0; e < l.n_exp; ++e) sum += p[e];
                for (int e = 0; e < l.n_exp; ++e)
                    if (l.slot[(size_t) e] < 0) cand.push_back({(sum > 0 ? p[e] / sum : 0.0) * pl_layer_w(l), Job{l.il, e}});   // (DS4_PLACE_BY_MISS: the layer's weight)
            }
            std::stable_sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            for (const auto& c : cand) {
                const uint64_t b = L[(size_t) c.second.layer].region_bytes[(size_t) c.second.e];
                if (warm + b > warm_bytes) break;
                warm += b;
                jobs.push_back(c.second);
            }
        }
        std::sort(jobs.begin(), jobs.end(), [&](const Job& a, const Job& b) {
            const Layer &la = L[(size_t) a.layer], &lb = L[(size_t) b.layer];
            if (la.region_file[(size_t) a.e] != lb.region_file[(size_t) b.e])
                return la.region_file[(size_t) a.e] < lb.region_file[(size_t) b.e];
            return la.region_off[(size_t) a.e] < lb.region_off[(size_t) b.e];
        });
        std::atomic<size_t> next{0};
        std::atomic<bool> failed{false};
        std::mutex emu;
        std::string ferr;
        const int nth = 12;
        size_t maxr = 0, maxb = 0;
        for (const Layer& l : L) {
            maxb = std::max(maxb, l.blob);
            for (uint64_t r : l.region_bytes) maxr = std::max<size_t>(maxr, r);
        }
        std::atomic<int64_t> done_bytes{0};
        const double t0 = now_ms();
        std::vector<std::thread> th;
        for (int t = 0; t < nth; ++t)
            th.emplace_back([&] {
                std::vector<uint8_t> region(maxr);
                uint8_t *stage = nullptr, *stage2 = nullptr;
                cudaHostAlloc((void**) &stage, maxb, cudaHostAllocPortable);
                cudaHostAlloc((void**) &stage2, maxb, cudaHostAllocPortable);
                int cur_dev = -1;
                for (;;) {
                    const size_t i = next.fetch_add(1);
                    if (i >= jobs.size() || failed.load()) break;
                    const Layer& l = L[(size_t) jobs[i].layer];
                    const int e = jobs[i].e;
                    if (!pk.read_at(l.region_file[(size_t) e], l.region_off[(size_t) e], l.region_bytes[(size_t) e],
                                    region.data())) {
                        std::lock_guard<std::mutex> lk(emu);
                        ferr = "reading layer " + std::to_string(l.il) + " expert " + std::to_string(e) + " failed";
                        failed.store(true);
                        break;
                    }
                    if (l.slot[(size_t) e] >= 0) {
                        repack(l, region.data(), stage);
                        bool up = true;
                        for (int m = 0; m < l.nm && up; ++m) {   // (a group: each member its part)
                            const Layer& x = member(l, m);
                            const Dev& d = devs[(size_t) x.dev];
                            if (cur_dev != d.id) {
                                cudaSetDevice(d.id);
                                cur_dev = d.id;
                            }
                            if (l.nm > 1) blob_to_half(l, stage, m, stage2);
                            up = cudaMemcpy(x.vram_base + (size_t) l.slot[(size_t) e] * unit(x), l.nm > 1 ? stage2 : stage,
                                            unit(x), cudaMemcpyHostToDevice) == cudaSuccess;
                        }
                        if (!up) {
                            std::lock_guard<std::mutex> lk(emu);
                            ferr = "uploading layer " + std::to_string(l.il) + " expert " + std::to_string(e);
                            failed.store(true);
                            break;
                        }
                        if (file_experts)
                            os::advise(pk.fds[(size_t) l.region_file[(size_t) e]], l.region_off[(size_t) e], l.region_bytes[(size_t) e], false);
                    } else if (!file_experts) {
                        for (int X = 0; X < NH; ++X) repack_part(l, region.data(), X, l.hh[(size_t) e][(size_t) X]);
                    }
                    const int64_t db = done_bytes.fetch_add((int64_t) l.region_bytes[(size_t) e]) +
                                       (int64_t) l.region_bytes[(size_t) e];
                    if (o.verbose && (i % 1024) == 0)
                        std::fprintf(stderr, "ds4: experts %zu / %zu (%.1f GB, %.2f GB/s)\n", i, jobs.size(),
                                     db / 1e9, db / 1e6 / std::max(1.0, now_ms() - t0));
                }
                if (stage) cudaFreeHost(stage);
                if (stage2) cudaFreeHost(stage2);
            });
        for (auto& t : th) t.join();
        if (failed.load()) {
            err = ferr;
            return false;
        }
        if (file_experts)
            std::fprintf(stderr, "ds4: experts loaded in %.1f s (%.1f GB of the CPU lane's read ahead)\n",
                         (now_ms() - t0) / 1000.0, warm / 1e9);
        return true;
    }

    std::string describe() const {
        std::ostringstream s;
        for (size_t di = 0; di < devs.size(); ++di) {
            const Dev& d = devs[di];
            int a = -1, b = -1, ev = 0, et = 0;
            for (const Layer& l : L)
                for (int m = 0; m < l.nm; ++m)
                    if (member(l, m).dev == (int) di) {
                        if (a < 0) a = l.il;
                        b = l.il;
                        ev += l.n_vram;
                        et += l.n_exp;
                    }
            size_t fr = 0, tot = 0;
            cudaSetDevice(d.id);
            cudaMemGetInfo(&fr, &tot);
            const size_t gsz = groups.empty() ? 1 : groups[(size_t) d.grp].mem.size();
            char tp[64] = "";
            if (gsz > 1) std::snprintf(tp, sizeof tp, " (tensor parallel %zu, part %d)", gsz, d.mi);
            char line[384];
            std::snprintf(line, sizeof line,
                          "ds4: CUDA%d layers [%d, %d]%s%s: weights %.2f GB, experts %.2f GB (%d of %d in VRAM), caches "
                          "%.2f GB, %.0f MiB free\n",
                          d.id, a, b, tp, (int) di == head_dev ? " + head" : "", d.weights / 1e9, d.experts / 1e9, ev, et,
                          d.caches / 1e9, fr / 1048576.0);
            s << line;
        }
        int nh = 0;
        size_t hb_ = 0;
        for (const Layer& l : L) {
            nh += l.n_exp - l.n_vram;
            hb_ += (size_t) (l.n_exp - l.n_vram) * l.blob;
        }
        if (std::getenv("DS4_PLACE_HASH")) {   // debugging: which experts hold a VRAM slot, as one hash (is the placement the same from run to run?)
            uint64_t h = 1469598103934665603ull;
            for (const Layer& l : L)
                for (int e = 0; e < l.n_exp; ++e) { h ^= (uint64_t) (l.slot[(size_t) e] >= 0 ? 1 + l.il * 1000 + e : 0); h *= 1099511628211ull; }
            char hl[96];
            std::snprintf(hl, sizeof hl, "ds4: placement hash %016llx\n", (unsigned long long) h);
            s << hl;
        }
        char line[200];
        if (copy_mode)
            std::snprintf(line, sizeof line, "ds4: %d routed experts on the CPU lane (%.1f GB): %d copied into RAM (%d NUMA "
                                             "parts), the rest in place in the model's files; %d threads\n",
                          nh, hb_ / 1e9, ram_held, NH, cpu_threads());
        else if (file_experts)
            std::snprintf(line, sizeof line,
                          "ds4: %d routed experts on the CPU lane (%.1f GB, in place in the model's files), %d threads\n",
                          nh, hb_ / 1e9, cpu_threads());
        else
            std::snprintf(line, sizeof line, "ds4: %d routed experts on the CPU lane (%.1f GB of RAM, %d NUMA parts), %d threads\n", nh,
                          hb_ / 1e9, NH, cpu_threads());
        s << line;
        return s.str();
    }

    // The most the automatic store may take: all of the trunk's routed experts (the CPU lane's are a part of them; a store larger
    // than they are is never filled), never less than the old 48 GB.  A PC whose free RAM holds them all (the 251 GB R9700 box:
    // 115 GB of CPU-lane experts, 1 card, 2.00 set: 12.6 -> 21.4 tokens/s with the whole set resident, misses 15.4 -> 1.5 a token)
    // gets every one; the RAM that the room below leaves (free - 12 GB) is what bounds it elsewhere.
    // Whether the experts the GPUs will not hold (the CPU lane's: the pack's less the GPUs' share) all fit the RAM this process can get beside
    // kRamMargin, so that --mmap-experts auto copies them in (a copied expert is the CPU lane's own memory: no page cache to lose to the
    // Engram tables and the files' churn, no store indirection or miss path).  Measured, 1 x R9700 + 251 GB, 2.00 pack, warm: decode +10-15%.
    // --mmap-experts on/off and --ssd-cache N stand as given.
    bool cpu_lane_fits_ram() const {
        if (!pk.gguf || o.mmap_experts >= 0 || o.ssd_cache_gb >= 0.0 || std::getenv("DS4_STORE_GB") || std::getenv("DS4_COPY_GB")) return false;
        if (const char* v = std::getenv("DS4_COPY_ALL")) return std::atoi(v) != 0 && ram_avail() != ~uint64_t{0};
        // An integrated GPU's experts are already in this same RAM (and, above the RAM, in the page file it commits): copying
        // the CPU lane's in beside them takes the pages the GPU's experts live on.  Measured on Strix Halo (64 GB, 2.00 set):
        // 82 GB of experts on the GPU, then 53 GB copied in, and an 8K prompt did not finish in 11 minutes (the in-place path is
        // what the 8-hour soak ran).  DS4_COPY_ALL=1 still forces it; DS4_COPY_ALL=0 leaves it off everywhere.
        for (const Dev& d : devs)
            if (commit_charged(d)) return false;
        const uint64_t avail = ram_avail();
        if (avail == ~uint64_t{0}) return false;
        double exp_b = 0, room = 0, other_b = 0;
        const double share = gpu_expert_share(&exp_b, &room, &other_b);
        if (exp_b <= 0) return false;
        const double lane = exp_b * (1.0 - std::min(1.0, share));
        return copy_all_fits(lane, avail, (double) kRamMargin, commit_room());   // (Windows: the commit room too, not only the free RAM)
    }
    mutable bool auto_copy_all = false;   // (set by store_gb(): the auto size is the CPU lane's experts copied in, no demand store)
    double store_cap_gb() const {
        double b = 0;
        for (const auto& kt : pk.t)
            if (kt.first.find(".ffn.experts.") != std::string::npos && kt.first.rfind("mtp.", 0) != 0) b += (double) kt.second.bytes;
        return std::max(48.0, b / 1e9);
    }
    // ---- the learned RAM sizing of the auto store (Qwen's ram-reserve.json, the same key and units as its VRAM reserve): <pack>/ram-reserve.json,
    // { "<key> gap": MiB, "<key> margin": MiB }, the key the VRAM reserve's key plus " floor2560".  The auto store is the RAM left after the GPU's
    // weights less gap + margin + floor (2560 MiB, Qwen's memory floor), at most store_cap_gb().  Until a start has learned one of them, the
    // reserve is 12 GB (the first start's guess).  gap: what the engine allocates after the store was sized, learned from the first served
    // request of a start: the gap grows by how far the available RAM at that request's start was short of floor + margin (over; a surplus
    // takes it down, never below 0), accumulated across starts (Qwen's rule).  margin: this start's second-largest drop in available RAM over
    // one request (see request_begin), taken from the second measured request on; the file keeps the largest such value this start saw.
    // DS4_STORE_HEADROOM_GB=<GB> pins the reserve (no learning); the explicit store sizes never reach this.
    static constexpr int64_t kRamFloorMib = 2560;
    static constexpr double kRamReserveDefaultGb = 12.0;
    static double mib_to_gb(double mib) { return mib * 1048576.0 / 1e9; }
    mutable bool store_rr_ready_ = false, store_rr_learn_ = false, store_rr_margin_loaded_ = false;
    mutable double store_rr_gb_ = kRamReserveDefaultGb;      // the reserve this process leaves free (GB)
    mutable std::string store_rr_key_;
    mutable int64_t store_rr_gap_ = 0, store_rr_margin_ = 0;   // MiB: the file's values at the load; the margin in use is this start's drop (from the 2nd measure)
    mutable int64_t store_rr_margin_seen_ = 0;                  // MiB: the largest second-largest drop this start has seen (what the file holds)
    mutable int64_t store_rr_gap_saved_ = -1, store_rr_margin_saved_ = -1;   // MiB: what the file holds for the key (-1: no entry)
    // Qwen's guard state (bytes): the two largest drops, the reference (available RAM after the last guard), the free given-back RAM then,
    // the RAM the store took back since the last request's start, and the last give-back; measured requests; the first request of a start
    uint64_t rw_drop1_ = 0, rw_drop2_ = 0, rw_prev_after_ = 0, rw_prev_free_ = 0, rw_unparked_ = 0, rw_last_given_ = 0;
    int rw_measured_ = 0;
    bool rw_first_ = true;
    std::string store_rr_key() const {
        std::string k = vram_reserve_key();
        for (char& c : k)
            if (c == '"' || c == '\\') c = '_';   // (the file is read back by its quotes)
        return k + " floor" + std::to_string((long long) kRamFloorMib);
    }
    std::map<std::string, int64_t> store_rr_read() const {
        std::map<std::string, int64_t> m;
        std::ifstream f(o.pack + "/ram-reserve.json", std::ios::binary);
        if (!f) return m;
        std::stringstream ss;
        ss << f.rdbuf();
        const std::string s = ss.str();
        const size_t last = s.find_last_not_of(" \t\r\n");
        if (last == std::string::npos || s[last] != '}') return m;   // whole or nothing: the file ends with its "}" (a cut-short file is none)
        size_t i = 0;
        while (i < s.size()) {
            const size_t q1 = s.find('"', i);
            if (q1 == std::string::npos) break;
            const size_t q2 = s.find('"', q1 + 1);
            if (q2 == std::string::npos) break;
            const size_t c = s.find(':', q2 + 1);
            if (c == std::string::npos) break;
            const char* vb = s.c_str() + c + 1;
            char* ve = nullptr;
            const long long v = std::strtoll(vb, &ve, 10);
            if (ve == vb) {
                i = q2 + 1;
                continue;
            }
            m[s.substr(q1 + 1, q2 - q1 - 1)] = (int64_t) v;
            i = (size_t) (ve - s.c_str());
        }
        return m;
    }
    // (the first call of the auto size loads it; an explicit size never calls it, so it prints nothing then)
    void store_rr_load() const {
        if (store_rr_ready_) return;
        store_rr_ready_ = true;
        store_rr_key_ = store_rr_key();
        if (const char* v = std::getenv("DS4_STORE_HEADROOM_GB")) {
            store_rr_gb_ = std::max(0.0, std::atof(v));
            std::fprintf(stderr, "ds4: RAM store: headroom %.1f GB (DS4_STORE_HEADROOM_GB)\n", store_rr_gb_);
            return;
        }
        store_rr_learn_ = true;
        const auto m = store_rr_read();
        const auto g = m.find(store_rr_key_ + " gap"), mg = m.find(store_rr_key_ + " margin");
        if (g != m.end()) store_rr_gap_saved_ = std::max<int64_t>(0, g->second);
        if (mg != m.end()) {
            store_rr_margin_saved_ = std::max<int64_t>(0, mg->second);
            store_rr_margin_loaded_ = true;
        }
        store_rr_gap_ = std::max<int64_t>(0, store_rr_gap_saved_);
        store_rr_margin_ = std::max<int64_t>(0, store_rr_margin_saved_);
        if (g == m.end() && mg == m.end()) {
            store_rr_gb_ = kRamReserveDefaultGb;
            std::fprintf(stderr, "ds4: RAM store: leaves %.1f GB free (not learned yet: %.1f GB headroom)\n", kRamReserveDefaultGb,
                         kRamReserveDefaultGb);
            return;
        }
        store_rr_gb_ = mib_to_gb((double) (store_rr_gap_ + store_rr_margin_ + kRamFloorMib));
        std::fprintf(stderr, "ds4: RAM store: leaves gap %.0f + margin %.0f + floor %.0f MiB free (learned for %s)\n", (double) store_rr_gap_,
                     (double) store_rr_margin_, (double) kRamFloorMib, store_rr_key_.c_str());
    }
    // a request's start (Model::request_begin), Qwen's guard calculation on the store (see store_guard for the give-back and take-back):
    // - the first request of a start: the gap learns over = floor + margin - available (MiB, rounded up when short, as Qwen); the
    //   file's margin is reset to 0 (this start's margins come from its own drops)
    // - every later request is a measurement: drop = max(0, available at the previous request's start-after-guard - available now)
    //   minus the RAM the store took back in between (refill, at most what it took back); the two largest drops of the start are kept,
    //   and from the second measured request the margin in use is the second-largest drop; the file keeps the largest it saw
    // Then the guard, then the reference for the next request (available and free given-back RAM, after the guard).
    void request_begin() {
        pf_chunks = pf_picks = pf_saved = pf_kept = 0;   // (STRATA_PREFILL_STANDIN: a request stopped in its prompt never reported)
        if (!store || !store_watch_on()) return;
        const uint64_t avail0 = ram_avail();
        if (avail0 == ~uint64_t{0}) return;
        const uint64_t unparked_prev = rw_unparked_;   // (the RAM the store took back since the last request's start, Qwen's ram_unparked)
        rw_unparked_ = 0;
        if (rw_first_) {
            rw_first_ = false;
            if (store_rr_learn_) {
                const int64_t over = (int64_t) ((kRamFloorMib + store_rr_margin_) << 20) - (int64_t) avail0;
                const int64_t over_mib = over >= 0 ? (over + (1ll << 20) - 1) >> 20 : over / (1ll << 20);
                store_rr_gap_ = std::max<int64_t>(0, store_rr_gap_ + over_mib);
                store_rr_margin_seen_ = 0;
                std::fprintf(stderr, "ds4: RAM store: sizing gap %lld MiB learned for the next start (first request: %.2f GiB available against "
                                     "a floor of %.2f GiB plus a margin of %.2f GiB)\n",
                             (long long) store_rr_gap_, avail0 / 1073741824.0, (double) kRamFloorMib / 1024.0,
                             store_rr_margin_ / 1024.0);
                store_rr_save();
            }
        } else if (store_rr_learn_ && rw_prev_after_ > 0) {   // (every request after the first is a measurement; a rise is a drop of 0)
            const uint64_t free_now = store_gone_bytes();
            const uint64_t refill = std::min(rw_prev_free_ > free_now ? rw_prev_free_ - free_now : 0, unparked_prev);
            const uint64_t raw = avail0 < rw_prev_after_ ? rw_prev_after_ - avail0 : 0;
            const uint64_t drop = raw > refill ? raw - refill : 0;
            if (drop > rw_drop1_) {
                rw_drop2_ = rw_drop1_;
                rw_drop1_ = drop;
            } else if (drop > rw_drop2_) {
                rw_drop2_ = drop;
            }
            if (++rw_measured_ >= 2) {
                const int64_t m2 = (int64_t) ((rw_drop2_ + (1ull << 20) - 1) >> 20);
                if (m2 != store_rr_margin_) {
                    const int64_t was = store_rr_margin_;
                    store_rr_margin_ = m2;
                    if (rw_measured_ == 2 || std::llabs(m2 - was) > 64)
                        std::fprintf(stderr, "ds4: RAM store: margin %lld -> %lld MiB (this start's second-largest drop in available RAM over one "
                                             "request, %d measured)\n", (long long) was, (long long) m2, rw_measured_);
                }
                if (m2 > store_rr_margin_seen_) {
                    store_rr_margin_seen_ = m2;
                    store_rr_save();
                }
            }
        }
        store_guard();
        rw_prev_after_ = ram_avail();
        rw_prev_free_ = store_gone_bytes();
    }
    void store_rr_save() {
        const bool gap_moved = store_rr_gap_saved_ < 0 || store_rr_gap_ != store_rr_gap_saved_;
        const bool margin_moved = store_rr_margin_saved_ < 0 || store_rr_margin_seen_ != store_rr_margin_saved_;
        if (!gap_moved && !margin_moved) return;
        auto m = store_rr_read();
        if (gap_moved) m[store_rr_key_ + " gap"] = store_rr_gap_;
        if (margin_moved) m[store_rr_key_ + " margin"] = store_rr_margin_seen_;
        const std::string path = o.pack + "/ram-reserve.json", tmp = path + ".tmp";
        bool wrote_ok = false;
        {
            std::ofstream f(tmp, std::ios::trunc);
            f << "{\n";
            size_t n = 0;
            for (const auto& kv : m) f << "  \"" << kv.first << "\": " << kv.second << (++n < m.size() ? ",\n" : "\n");
            f << "}\n";
            f.close();   // (the close is checked too: a full disk can fail there)
            wrote_ok = static_cast<bool>(f);   // a failed write (a full disk) must not replace the good file with a short one
        }
        std::error_code ec;
        if (wrote_ok) std::filesystem::rename(tmp, path, ec);
        if (!wrote_ok || ec) {
            std::filesystem::remove(tmp, ec);   // (a temp file a failed rename leaves goes too)
            ec = std::make_error_code(std::errc::io_error);
        }
        if (ec) std::fprintf(stderr, "ds4: RAM store: %s cannot be written (the learned values stay for this run)\n", path.c_str());
        std::fprintf(stderr, "ds4: RAM store: gap %.0f MiB, margin %.0f MiB learned for the next start\n", (double) store_rr_gap_,
                     (double) store_rr_margin_seen_);
        store_rr_gap_saved_ = store_rr_gap_;
        store_rr_margin_saved_ = store_rr_margin_seen_;
    }
    double store_gb() const {
        static double cached = -2.0;   // (decided once: the layout of the blobs depends on it)
        if (cached > -1.5) return cached;
        double gb = o.ssd_cache_gb;
        if (const char* v = std::getenv("DS4_STORE_GB")) gb = std::atof(v);
        if (!pk.gguf) gb = 0.0;
        else if (gb < 0.0 && cpu_lane_fits_ram()) {   // auto, and the RAM holds every CPU-lane expert beside kRamMargin: they are copied in at load
            auto_copy_all = true;                       // (copy_experts), the demand store would only be a second, smaller copy of them
            gb = 0.0;
        } else if (gb < 0.0) {   // auto: the RAM free now less the learned reserve (gap + margin + floor; 12 GB until learned), all the experts at most
            store_rr_load();
            const uint64_t avail = ram_avail();
            avail0_ = avail;
            const double room = avail == ~uint64_t{0} ? 0.0 : (double) avail / 1e9 - store_rr_gb_;
            gb = room >= 4.0 ? std::min(store_cap_gb(), room) : 0.0;
        }
        return cached = gb;
    }
    // The auto size is decided again here, after the weights are on the GPU: on a unified-memory machine (Strix Halo) the GPU's
    // allocations come out of the same RAM the store would use, and the first estimate (made at the layout, before any upload)
    // saw all of it free.  The explicit sizes (--ssd-cache, DS4_STORE_GB) stand.
    mutable uint64_t avail0_ = ~uint64_t{0};   // (free RAM when the first estimate was made, before the weights went to the GPU)
    double store_gb_now() const {
        const double gb = store_gb();
        if (gb <= 0.0 || o.ssd_cache_gb >= 0.0 || std::getenv("DS4_STORE_GB")) return gb;
        const uint64_t avail = ram_avail();
        if (avail == ~uint64_t{0}) return gb;
        // (the prompt buffers and the context's caches are touched after this point and, on such a machine, take RAM too: measured on
        // Strix Halo about 0.11 MB a token of context beyond 16384, a 40960 context ending 2.5 GB lower than a 16384 one)
        // (a unified-memory machine is the device's own answer - cudaDeviceProp.integrated - and the RAM drop only confirms it: on a
        // discrete card the vision tower's host weights dropped free RAM by 4 GB and more, so the store was sized 0 at 262144 and
        // the ring turned off, 1 Nov)
        bool integrated = false;
        if (!devs.empty()) {
            cudaDeviceProp ip{};
            integrated = cudaGetDeviceProperties(&ip, devs[0].id) == cudaSuccess && ip.integrated != 0;
        }
        const bool uma = integrated && avail0_ != ~uint64_t{0} && avail0_ > avail && (double) (avail0_ - avail) / 1e9 >= 4.0;
        const double ctx_gb = uma ? 1.1e-4 * std::max(0.0, (double) o.max_context - 16384.0) : 0.0;
        store_rr_load();
        const double room = (double) avail / 1e9 - store_rr_gb_ - ctx_gb;
        const double now = room >= 4.0 ? std::min(store_cap_gb(), room) : 0.0;
        if (now < gb)
            std::fprintf(stderr, "ds4: RAM store: %.1f GB of RAM free after the GPU's weights: store sized %.1f GB, not %.1f\n",
                         (double) avail / 1e9, now, gb);
        return std::min(gb, now);
    }
    void init_store() {
        const double gb = store_gb_now();
        if (gb <= 0.0 || L.empty() || L[0].lay.fmt != gg::kFmtMXFP4 || !file_experts) return;
        if (o.ssd_cache_gb < 0.0 && !std::getenv("DS4_STORE_GB")) {   // (the auto size: say when it holds less than the CPU lane's experts)
            double exp_b = 0;
            const double share = gpu_expert_share(&exp_b), lane_gb = exp_b * (1.0 - std::min(1.0, share)) / 1e9;
            if (lane_gb > gb + 1.0 && o.verbose)
                std::fprintf(stderr, "ds4: RAM store: the auto size (%.1f GB) holds less than the CPU lane's experts (%.1f GB): the hottest are kept, the "
                                     "rest is read from the SSD as the prompt picks it (--ssd-cache N sets the size)\n", gb, lane_gb);
        }
        std::vector<ExpertStore::LayerGeo> geo((size_t) g.nl);   // (the trunk's layers: the drafter's bigger experts stay in place)
        for (const Layer& l : L) {
            if (l.il >= g.nl) continue;
            ExpertStore::LayerGeo& gl = geo[(size_t) l.il];
            gl.n_exp = l.n_exp;
            for (int r = 0; r < 3; ++r) {
                gl.file[r] = l.mx_file[r];
                gl.off[r] = l.mx_off[r];
                gl.stride[r] = l.mx_stride[r];
                gl.bytes[r] = mx_part_bytes(l, r);
                gl.tr[r] = l.lay.trellis[r];
            }
            gl.blob = l.blob;
        }
        ExpertStore::Cfg cfg;
        cfg.budget_bytes = (size_t) (gb * 1e9);
        cfg.threads = std::getenv("DS4_STORE_THREADS") ? std::atoi(std::getenv("DS4_STORE_THREADS")) : 8;
        cfg.floor_bytes = (size_t) (std::getenv("DS4_STORE_FLOOR_GB") ? std::atof(std::getenv("DS4_STORE_FLOOR_GB")) : 8.0) << 30;
        cfg.policy = (ExpertStore::Policy) (std::getenv("DS4_STORE_POLICY") ? std::atoi(std::getenv("DS4_STORE_POLICY")) : o.ssd_policy);
        cfg.ram_avail = [] { return ram_avail(); };
        cfg.reserve = (size_t) (std::getenv("DS4_STORE_RESERVE") ? std::atoi(std::getenv("DS4_STORE_RESERVE")) : 192);
        cfg.vis_percent = std::getenv("DS4_STORE_ZC_FRAC") ? std::atoi(std::getenv("DS4_STORE_ZC_FRAC")) : 50;
        // (the GPU computing the store's experts over PCIe is opt-in, DS4_STORE_ZC=1: measured slower than the CPU lane alone on a
        // 5070 / PCIe 5.0 - the staging copy sits in the layer's critical path - and its answers depend on the timing of which lane
        // took which expert, the CPU lane's are the mmap path's byte for byte)
        const bool want_zc = std::getenv("DS4_STORE_ZC") && std::atoi(std::getenv("DS4_STORE_ZC")) != 0 && devs.size() == 1 &&
                             L[0].nm == 1;
        if (want_zc) {   // the arena's chunks registered for the GPU to read in place (zero-copy over PCIe)
            const int dev0 = devs[0].id;
            {   // (a unified-memory GPU whose budget the weights already fill: the registered store is the same RAM, past the budget the GPU faults)
                cudaDeviceProp zp{};
                size_t zfree = 0, ztotal = 0;
                cudaSetDevice(dev0);
                if (cudaGetDeviceProperties(&zp, dev0) == cudaSuccess && zp.integrated && cudaMemGetInfo(&zfree, &ztotal) == cudaSuccess &&
                    (double) zfree < gb * 1e9)
                    std::fprintf(stderr,
                                 "ds4: DS4_STORE_ZC=1 on a GPU that shares the PC's RAM: the weights already fill its memory budget (%.1f GB left, the store would "
                                 "register up to %.1f GB more), so this will likely fail with a GPU fault. The store is the same RAM either way, zero-copy gains nothing here; "
                                 "leave DS4_STORE_ZC off.\n", (double) zfree / 1e9, gb);
            }
            cfg.map_chunk = [dev0](void* h, size_t n) -> void* {
                cudaSetDevice(dev0);
                unsigned reg_flags = cudaHostRegisterMapped | cudaHostRegisterPortable;
#if defined(STRATA_USE_HIP)
                // (test arm: DS4_ZC_COARSE=1, hipExtHostRegisterCoarseGrained, which ROCm Core SDK 10.1 honors on Windows; the store is read-only to the GPU)
                if (std::getenv("DS4_ZC_COARSE") && std::atoi(std::getenv("DS4_ZC_COARSE")) != 0) reg_flags |= 0x8u;
#endif
                if (cudaHostRegister(h, n, reg_flags) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return nullptr;
                }
                void* d = nullptr;
                if (cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
                    (void) cudaGetLastError();
                    cudaHostUnregister(h);
                    return nullptr;
                }
                if (d != h) std::fprintf(stderr, "ds4: RAM store: chunk host %p -> device %p (not the identity)\n", h, d);
                return d;
            };
            cfg.unmap_chunk = [dev0](void* h) {
                cudaSetDevice(dev0);
                cudaHostUnregister(h);
            };
        }
        if (ring_want && !want_zc && ring_pin_on) {   // (DS4_RING_PIN=1: the arena's chunks page-locked for the copies, no device mapping; before the first kernel)
            const int dev1 = devs[0].id;
            cfg.pin_chunk = [dev1](void* h, size_t n) {
                cudaSetDevice(dev1);
                if (cudaHostRegister(h, n, cudaHostRegisterPortable) != cudaSuccess) (void) cudaGetLastError();
            };
            cfg.unpin_chunk = [dev1](void* h) {
                cudaSetDevice(dev1);
                if (cudaHostUnregister(h) != cudaSuccess) (void) cudaGetLastError();
            };
            cfg.force_pregrow = true;   // (every chunk registered at start: none on the CPU lane's thread later)
        }
        bool direct = true;
        for (os::fd_t f : pk.dfds) direct = direct && f != os::kBadFd;
        auto st = std::make_unique<ExpertStore>();
        if (!st->init(cfg, geo, pk.dfds, pk.pfds)) {
            std::fprintf(stderr, "ds4: --ssd-cache: the store could not start\n");
            return;
        }
        store = std::move(st);
        // S13 start line: the read queue's switches (DS4_RA_ORDER on by default, =0 the queue's own FIFO order; DS4_RA_YIELD opt-in)
        std::fprintf(stderr, "ds4: S13 read-ahead: order %s (DS4_RA_ORDER), yield %s (DS4_RA_YIELD)\n", store->ra_order_on() ? "next layer first" : "queue order",
                     store->ra_yield_on() ? "on" : "off");
        mask_low_push();   // (DS4_MASK_FIRST: the masked set, now that the store exists; a no-op otherwise)
        if (store_watch_on()) {   // (the marks the watcher uses from here on, once)
            const uint64_t low = store_low_bytes();
            std::fprintf(stderr, "ds4: RAM store: gives back below %.1f GB available, takes back above %.1f GB\n", low / 1e9,
                         (low + store_band_bytes()) / 1e9);
        }
        if (const char* pv = std::getenv("DS4_STORE_PROTECT"); pv != nullptr && std::atoi(pv) != 0) {   // (DS4_STORE_PROTECT=1: a guess's slot kept until its position)
            store_protect = true;
            store->set_protect(true);
            std::fprintf(stderr, "ds4: DS4_STORE_PROTECT=1: the RAM store keeps the experts the guesses want until their layer\n");
        }
        // (the router lookahead's guesses are not read ahead with the store: measured 4.5 against 4.7 tok/s, 62% of the guesses are right and
        // the SSD is the narrow part; DS4_AHEAD=1 turns them on)
        if (std::getenv("DS4_AHEAD") == nullptr && !ring_want) ahead_mode = 0;
        for (Layer& l : L)
            if (l.il < g.nl && want_zc) l.zc.assign((size_t) l.n_exp, 0);
        std::fprintf(stderr, "ds4: RAM store: up to %zu slots of %.1f MB (%.1f GB), policy %d, %d reader threads, %s reads\n",
                     store->slots_max(), store->slot_bytes() / 1e6, store->slots_max() * (double) store->slot_bytes() / 1e9,
                     (int) cfg.policy, cfg.threads, direct ? "unbuffered" : "BUFFERED (no direct handle)");
        if (want_zc) {
            if (!store->gpu_mapped()) {
                std::fprintf(stderr, "ds4: RAM store: the arena could not be mapped for the GPU: zero-copy off\n");
                for (Layer& l : L) l.zc.clear();
            } else {
                zc_stride = (store->max_blob() + 4095) & ~(size_t) 4095;
                cudaSetDevice(devs[0].id);
                if (cudaMalloc((void**) &zc_stage_buf, zc_stride * kPicks) != cudaSuccess) {
                    (void) cudaGetLastError();
                    zc_stage_buf = nullptr;
                    for (Layer& l : L) l.zc.clear();
                } else {
                    for (Layer& l : L)
                        if (!l.zc.empty() && cudaMalloc((void**) &l.zc_tab, (size_t) l.n_exp * 8) == cudaSuccess) cudaMemset(l.zc_tab, 0, (size_t) l.n_exp * 8);
                        else if (!l.zc.empty()) {
                            (void) cudaGetLastError();
                            l.zc.clear();
                        }
                }
            }
            std::fprintf(stderr, "ds4: RAM store: the GPU takes its slots over PCIe (%s), %zu slots kept evictable\n",
                         zc_stage_buf != nullptr ? "copied into a staging area at the PCIe rate first" : "off", cfg.reserve);
        }
    }
    // the profile's hottest experts (VRAM's left out) read into the store before the first token (DS4_STORE_PRELOAD=0: not)
    void preload_store() {
        if (!store) return;
        if (std::getenv("DS4_STORE_PRELOAD") && std::atoi(std::getenv("DS4_STORE_PRELOAD")) == 0) return;
        std::vector<std::pair<double, std::pair<int, int>>> cand;
        double tot = 0;
        for (const Layer& l : L) {
            if (l.il >= g.nl) continue;
            const uint32_t* p = prof.data() + (size_t) l.il * g.n_exp;
            for (int e = 0; e < l.n_exp; ++e) tot += p[e];
        }
        if (tot <= 0) return;   // (no profile yet: the first tokens fill it)
        for (const Layer& l : L) {
            if (l.il >= g.nl) continue;
            const uint32_t* p = prof.data() + (size_t) l.il * g.n_exp;
            for (int e = 0; e < l.n_exp; ++e)
                if (l.slot[(size_t) e] < 0 && p[e] > 0) cand.push_back({(double) p[e] / (double) l.blob, {l.il, e}});
        }
        std::stable_sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        std::vector<std::pair<int, int>> list;
        list.reserve(cand.size());
        for (const auto& c : cand) list.push_back(c.second);
        // The slots the CPU lane's experts leave over: the experts the VRAM cache holds that the profile counts least (the cache gives
        // up its coldest to the CPU lane, and a store without them reads each from the SSD while the CPU lane waits - 1.8 misses a
        // token on the 251 GB R9700 box, 2.9 ms of a 49 ms token), then the lane's experts the profile never saw.  Last in the list: they
        // take only the slots the likely ones left.  DS4_STORE_SPARE=0: off.
        if (strata::ds4::store_feature_default(env_tri("DS4_STORE_SPARE"), defaults_026())) {
            std::vector<std::pair<double, std::pair<int, int>>> vr, zero;
            for (const Layer& l : L) {
                if (l.il >= g.nl) continue;
                const uint32_t* p = prof.data() + (size_t) l.il * g.n_exp;
                for (int e = 0; e < l.n_exp; ++e) {
                    if (l.slot[(size_t) e] >= 0) vr.push_back({(double) p[e] / (double) l.blob, {l.il, e}});
                    else if (p[e] == 0) zero.push_back({0.0, {l.il, e}});
                }
            }
            std::stable_sort(vr.begin(), vr.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            for (const auto& c : vr) list.push_back(c.second);
            for (const auto& c : zero) list.push_back(c.second);
        }
        const double t0 = now_ms();
        // (with the spare experts in the list the reserve is theirs: last in the list, so the oldest ticks, so the first a demand read replaces)
        const bool spare_on = strata::ds4::store_feature_default(env_tri("DS4_STORE_SPARE"), defaults_026());
        const size_t leave = spare_on ? 0 : (size_t) (std::getenv("DS4_STORE_RESERVE") ? std::atoi(std::getenv("DS4_STORE_RESERVE")) : 192) + 64;
        // The first 48 GB (what a store held before it could take every expert) are read before the first token; the rest of the
        // hottest-first list is read after it, in pieces of 128 experts on a thread of its own, behind the model's own reads (a
        // guess's priority) - the same bytes.  Opt-in (DS4_STORE_BG=1): "ready" comes 9 s sooner on the 251 GB R9700 box (24 s against 34), but a prompt sent at
        // once then waits for the same SSD (200 tokens: 18.7 s against 9.0), so the first answer starts no sooner and decode after
        // it measured 3.7% lower; it only pays when the first prompt comes more than ~10 s after ready.
        const size_t first = !(std::getenv("DS4_STORE_BG") && std::atoi(std::getenv("DS4_STORE_BG")) == 1)
                                 ? list.size()
                                 : std::min(list.size(), (size_t) (48e9 / (double) std::max<size_t>(1, L[0].blob)));
        const std::vector<std::pair<int, int>> head(list.begin(), list.begin() + (long) first), tail(list.begin() + (long) first, list.end());
        const size_t n = store->preload(head, leave);
        std::fprintf(stderr, "ds4: RAM store: %zu of the profile's hottest experts read in (%.1f GB) in %.1f s%s\n", n,
                     (double) n * (double) L[0].blob / 1e9, (now_ms() - t0) / 1000.0,
                     tail.empty() ? "" : "; the rest is read in the background");
        if (tail.empty()) return;
        store_bg = std::thread([this, tail, leave] {
            const double tb = now_ms();
            size_t got = 0;
            std::vector<std::pair<int, int>> piece;
            for (size_t i = 0; i < tail.size() && !quit.load(std::memory_order_relaxed); i += 128) {
                piece.assign(tail.begin() + (long) i, tail.begin() + (long) std::min(tail.size(), i + 128));
                got += store->preload(piece, leave);
            }
            std::fprintf(stderr, "ds4: RAM store: %zu more experts (%.1f GB) read in the background in %.1f s\n", got,
                         (double) got * (double) L[0].blob / 1e9, (now_ms() - tb) / 1000.0);
        });
    }
    // at a window boundary: the store's ready slots become the device's (zero-copy) experts, taken back when it needs the room;
    // each touched layer's whole table is written again (VRAM slots, the store's, 0), in stream order before the next window
    void store_sync() {
        if (!store || !store->gpu_mapped()) return;
        std::vector<ExpertStore::Vis> ev;
        store->sync(ev, [&](int layer, int e) { return L[(size_t) layer].slot[(size_t) e] < 0; });
        if (ev.empty()) return;
        std::vector<char> dirty(L.size(), 0);
        for (const auto& v : ev) {
            Layer& l = L[(size_t) v.layer];
            if (l.zc.empty()) continue;
            l.zc[(size_t) v.e] = v.dev != 0 ? 1 : 0;
            dirty[(size_t) v.layer] = 1;
        }
        for (Layer& l : L) {
            if (!dirty[(size_t) l.il]) continue;
            if (l.zc_tab == nullptr) continue;
            std::vector<unsigned long long> tab((size_t) l.n_exp, 0ull);
            for (int e = 0; e < l.n_exp; ++e)
                if (l.zc[(size_t) e]) {
                    const int s = l.slot[(size_t) e] < 0 ? store->find(l.il, e) : -1;
                    tab[(size_t) e] = s >= 0 ? store->dev_blob(s) : 0ull;
                    if (s < 0) l.zc[(size_t) e] = 0;
                }
            cudaSetDevice(devs[0].id);
            cudaMemcpyAsync(l.zc_tab, tab.data(), tab.size() * 8, cudaMemcpyHostToDevice, devs[0].st);
        }
    }

    int cpu_threads() const {
        int n = 0;
        for (const auto& pl : pools) n += pl->size() - 1;
        return n + 1;
    }
    // the CPU lane's workers: a pool per NUMA node (NH of them) on its cores; in place with one part, one pool over
    // every node's cores (the pages lie where the cache put them)
    void make_pools() {
        std::vector<std::vector<int>> cs = cores;
        if ((int) cs.size() < NH && !cs.empty()) {   // (DS4_COPY_NUMA=2 on one node, a test: its cores split in NH)
            std::vector<int> all = cs[0];
            cs.assign((size_t) NH, {});
            for (size_t i = 0; i < all.size(); ++i) cs[i * (size_t) NH / all.size()].push_back(all[i]);
        }
        static const int lane_free = [] {
            const char* v = std::getenv("STRATA_DS4_LANE_FREE");
            return v != nullptr ? std::max(0, std::atoi(v)) : 2;
        }();
        size_t lane_cpus = 0;
        for (const auto& v : cs) lane_cpus += v.size();
        const bool lane_takes_all = lane_cpus >= (size_t) std::max(1u, std::thread::hardware_concurrency());
        for (int X = 0; X < (int) cs.size() && X < std::max(NH, 1); ++X) {
            std::vector<int> c = cs[(size_t) X];
            if (file_experts && NH == 1)
                for (size_t Y = 1; Y < cs.size(); ++Y) c.insert(c.end(), cs[Y].begin(), cs[Y].end());
            if (X == 0 && !c.empty()) c.erase(c.begin());   // the host thread's core (it helps node 0's pool)
            // cores of the first pool left free beside the host thread's, for the thread that launches the decode's kernels
            // (and waits on the device) and whatever else the PC runs: with a worker spinning on every other logical CPU
            // that thread waits for a core (Project Maya #359, a 20-core Windows 11 PC: decode 28.3 -> 55.5 tok/s).  Only
            // when the lane would take every logical CPU and --cpu-threads is not given.
            // STRATA_DS4_LANE_FREE: the cores left free (2 by default, 0: as before)
            if (X == 0 && o.cpu_threads <= 0 && lane_free > 0 && (int) c.size() > lane_free + 1 && lane_takes_all)
                c.resize(c.size() - (size_t) lane_free);
            int nw = (int) c.size();
            if (o.cpu_threads > 0) nw = std::max(X == 0 ? 0 : 1, std::min(nw, o.cpu_threads / NH - (X == 0 ? 1 : 0)));
            pools.push_back(std::make_unique<Pool>(nw, c, 20000));   // spin through a token's layers (20 ms)
        }
        (void) gg::mx_tier();   // (measured here, not on the first token)
        if (o.verbose) {
            int nthr = 0;
            for (auto& p : pools) nthr += p->size();
            std::fprintf(stderr, "ds4: CPU lane: %d threads, MXFP4 rows %s (%s)\n", nthr, gg::mx_tier_name(gg::mx_tier()),
                         gg::mx_tier_report());
        }
    }

    void reset() {
        pos = 0;
        toks.clear();
        ctoks.clear();
        slot_held = false;
        for (Check& c0 : ck) c0.pos = -1;
        for (Layer& l0 : L)
            for (int m = 0; m < l0.nm; ++m) {
                Layer& l = member(l0, m);
                Dev& d = devs[(size_t) l.dev];
                cudaSetDevice(d.id);
                cudaMemsetAsync(l.win, 0, (size_t) g.win * win_rb(), d.st);
                if (l.c_kv) cudaMemsetAsync(l.c_kv, 0, (size_t) l.ratio * g.hd * 4, d.st);
                if (l.c_score) cudaMemsetAsync(l.c_score, 0, (size_t) l.ratio * g.hd * 4, d.st);
            }
        for (Dev& d : devs) {
            cudaSetDevice(d.id);
            cudaStreamSynchronize(d.st);
        }
    }

    // the state at pos into checkpoint `slot` (the window rings and the compressors' partial groups: the rest of the
    // state is indexed by position, and what lies past a restored position is written again)
    void checkpoint(int slot) {
        Check& c = ck[slot & (kChecks - 1)];
        c.pos = pos;
        c.win.resize(L.size());
        c.comp.resize(L.size() * 2);
        for (size_t i = 0; i < L.size(); ++i) {
            Layer& l = L[i];
            Dev& d = devs[(size_t) l.dev];
            cudaSetDevice(d.id);
            c.win[i].resize((size_t) g.win * win_rb());
            cudaMemcpyAsync(c.win[i].data(), l.win, c.win[i].size(), cudaMemcpyDeviceToHost, d.st);
            if (l.c_kv) {
                c.comp[2 * i].resize((size_t) l.ratio * g.hd);
                c.comp[2 * i + 1].resize((size_t) l.ratio * g.hd);
                cudaMemcpyAsync(c.comp[2 * i].data(), l.c_kv, c.comp[2 * i].size() * 4, cudaMemcpyDeviceToHost, d.st);
                cudaMemcpyAsync(c.comp[2 * i + 1].data(), l.c_score, c.comp[2 * i + 1].size() * 4,
                                cudaMemcpyDeviceToHost, d.st);
            }
        }
        for (Dev& d : devs) {
            cudaSetDevice(d.id);
            cudaStreamSynchronize(d.st);
        }
    }

    // the checkpoint at or before position limit (the state's tokens agree with a new prompt up to there), or -1
    int best_check(int64_t limit) const {
        int b = -1;
        for (int i = 0; i < kChecks; ++i)
            if (ck[i].pos >= 0 && ck[i].pos <= limit && ck[i].pos <= pos && (b < 0 || ck[i].pos > ck[b].pos)) b = i;
        return b;
    }
    int64_t restorable(int64_t limit) const {
        const int b = best_check(limit);
        return b < 0 ? -1 : ck[b].pos;
    }

    // checkpoint 1 (the position before the last prompt's end) becomes the anchor too
    void pin() {
        if (ck[1].pos > 0) ck[2] = ck[1];
    }
    // the checkpoints the state can go back to (what a slot of it keeps), latest first
    std::vector<int64_t> check_positions() const {
        std::vector<int64_t> v;
        for (const Check& c : ck)
            if (c.pos > 0 && c.pos <= pos && c.win.size() == L.size() &&
                std::find(v.begin(), v.end(), c.pos) == v.end())
                v.push_back(c.pos);
        std::sort(v.rbegin(), v.rend());
        return v;
    }
    // the checkpoints a slot keeps (each with its role: 0, 1 or the anchor)
    std::vector<int> slot_checks() const {
        std::vector<int> v;
        for (int i = 0; i < kChecks; ++i)
            if (ck[i].pos > 0 && ck[i].pos <= pos && ck[i].win.size() == L.size()) v.push_back(i);
        return v;
    }
    size_t check_bytes() const {
        size_t n = 16;
        for (const Layer& l : L) n += (size_t) g.win * win_rb() + (l.c_kv ? 2 * (size_t) l.ratio * g.hd * 4 : 0);
        return n;
    }

    bool restore(int64_t limit) {
        const int b = best_check(limit);
        if (b < 0) return false;
        const Check& c = ck[b];
        for (size_t i = 0; i < L.size(); ++i)
            for (int m = 0; m < L[i].nm; ++m) {   // (a group's members hold the same state: the lead's copy)
                Layer& l = member(L[i], m);
                Dev& d = devs[(size_t) l.dev];
                cudaSetDevice(d.id);
                cudaMemcpyAsync(l.win, c.win[i].data(), c.win[i].size(), cudaMemcpyHostToDevice, d.st);
                if (l.c_kv) {
                    cudaMemcpyAsync(l.c_kv, c.comp[2 * i].data(), c.comp[2 * i].size() * 4, cudaMemcpyHostToDevice, d.st);
                    cudaMemcpyAsync(l.c_score, c.comp[2 * i + 1].data(), c.comp[2 * i + 1].size() * 4,
                                    cudaMemcpyHostToDevice, d.st);
                }
            }
        for (Dev& d : devs) {
            cudaSetDevice(d.id);
            cudaStreamSynchronize(d.st);
        }
        pos = c.pos;
        toks.resize((size_t) pos);
        ctoks.resize((size_t) pos);
        slot_held = false;
        for (Check& o2 : ck)   // a later checkpoint saw tokens the state no longer has
            if (o2.pos > pos) o2.pos = -1;
        return true;
    }

    // ---- the kept conversations (a slot): the state out of the model and back, through a file or a host buffer.
    // A prompt that continues the state is reused in place (checkpoint / restore, the compressed KV left where it is);
    // a conversation that leaves the model for another one is a slot - the whole state: the position, its tokens,
    // every window ring (the DSpark blocks' included), the compressors' partial groups and each KV source's compressed
    // KV and index keys up to it (rows 0 .. pos / ratio, the groups its position completed; one the prompt has not
    // completed yet lives in the compressor's partial group).  A tensor parallel group's members hold the same state,
    // so one member's ring is saved and written back into all of them.  Text only: a conversation that holds pictures
    // is not a slot (the Engram history's rows are the tokens' again, no -1 among them).
    static constexpr uint64_t kSlotMagic = 0x31544f4c53345344ull;   // "DS4SLOT1" (little endian)

    int64_t src_rows(const Src& s) const { return pos / std::max(1, s.ratio); }

    // the slot's bytes: the header, the tokens, every layer's ring and partial group, every source's rows, the end
    size_t slot_bytes() const {
        size_t n = 8 + 8 + slot_identity().size() + 8 + (size_t) pos * 4;
        for (const Layer& l : L) n += 8 + (size_t) g.win * win_rb() + 8 + (l.c_kv ? 2 * (size_t) l.ratio * g.hd * 4 : 0);
        for (const Src& s : srcs) n += 8 + (size_t) src_rows(s) * (ckv_rb() + ik_rb());
        n += 8 + slot_checks().size() * check_bytes();   // (the checkpoints: what the slot can be taken back at)
        return n + 8;
    }

    uint64_t slot_save(std::vector<uint8_t>& out, std::string& err) {
        if (slot_held) {
            err = "it is already set aside";
            return 0;
        }
        if (pos <= 0) {
            err = "there is no conversation";
            return 0;
        }
        if ((int64_t) toks.size() != pos) {
            err = "the state's tokens do not match its position";
            return 0;
        }
        if (!imgs.empty()) {
            err = "it holds pictures";
            return 0;
        }
        const std::string id = slot_identity();
        out.assign(slot_bytes(), 0);
        uint8_t* p = out.data();
        size_t off = 0;
        const auto put = [&](const void* s, size_t b) {
            std::memcpy(p + off, s, b);
            off += b;
        };
        const uint64_t il = id.size(), n = (uint64_t) pos;
        put(&kSlotMagic, 8);
        put(&il, 8);
        put(id.data(), (size_t) il);
        put(&n, 8);
        put(toks.data(), (size_t) n * 4);
        for (Dev& d : devs) {   // (the devices' work ends before their state is read)
            cudaSetDevice(d.id);
            cudaStreamSynchronize(d.st);
        }
        for (size_t i = 0; i < L.size(); ++i) {
            const Layer& l = L[i];
            const Dev& d = devs[(size_t) l.dev];
            cudaSetDevice(d.id);
            const uint64_t wb = (uint64_t) g.win * win_rb();
            put(&wb, 8);
            if (cudaMemcpy(p + off, l.win, (size_t) wb, cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = l.name + "window ring: " + cudaGetErrorString(cudaGetLastError());
                return 0;
            }
            off += (size_t) wb;
            const uint64_t cn = l.c_kv ? (uint64_t) l.ratio * (uint64_t) g.hd : 0;
            put(&cn, 8);
            if (cn > 0) {
                const size_t cb = (size_t) cn * 4;
                if (cudaMemcpy(p + off, l.c_kv, cb, cudaMemcpyDeviceToHost) != cudaSuccess ||
                    cudaMemcpy(p + off + cb, l.c_score, cb, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    err = l.name + "compressor's group: " + cudaGetErrorString(cudaGetLastError());
                    return 0;
                }
                off += 2 * cb;
            }
        }
        for (const Src& s : srcs) {
            const uint64_t rows = (uint64_t) src_rows(s);
            put(&rows, 8);
            if (rows == 0) continue;
            const int di = L[(size_t) s.layer].dev;
            const uint8_t* ckv = s.ckv[(size_t) di];
            const uint8_t* ik = s.ik[(size_t) di];   // (a pack whose sources are not index sources: none, zeros)
            if (ckv == nullptr) {
                err = "source layer " + std::to_string(s.layer) + "'s rows are not on its device";
                return 0;
            }
            const size_t cb = (size_t) rows * ckv_rb(), ib = (size_t) rows * ik_rb();
            cudaSetDevice(devs[(size_t) di].id);
            if (cudaMemcpy(p + off, ckv, cb, cudaMemcpyDefault) != cudaSuccess ||   // (Default: the rows may be in RAM, STRATA_KV_HOST)
                (ik != nullptr && cudaMemcpy(p + off + cb, ik, ib, cudaMemcpyDeviceToHost) != cudaSuccess)) {
                err = "source layer " + std::to_string(s.layer) + "'s compressed KV: " + cudaGetErrorString(cudaGetLastError());
                return 0;
            }
            off += cb + ib;
        }
        {
            const std::vector<int> cs = slot_checks();
            const uint64_t nc = cs.size();
            put(&nc, 8);
            for (int k : cs) {
                const Check& c = ck[k];
                const uint64_t role = (uint64_t) k, cp = (uint64_t) c.pos;
                put(&role, 8);
                put(&cp, 8);
                for (size_t i = 0; i < L.size(); ++i) {
                    put(c.win[i].data(), (size_t) g.win * win_rb());
                    if (L[i].c_kv) {
                        put(c.comp[2 * i].data(), (size_t) L[i].ratio * g.hd * 4);
                        put(c.comp[2 * i + 1].data(), (size_t) L[i].ratio * g.hd * 4);
                    }
                }
            }
        }
        if (off + 8 != out.size()) {
            err = "the state's size does not add up";
            return 0;
        }
        put(&kSlotMagic, 8);
        slot_held = true;
        return (uint64_t) off;
    }

    // a device's router that had no pick to make (every score NaN: the gate's input went non-finite) since the last call: the
    // kernels took a stand-in expert so nothing read out of bounds, and this is how the request hears of it (ds4_main polls
    // it a few tokens apart) - once per device in the log, and the caller ends the request with an error
    bool router_nonfinite() {
        bool bad = false;
        for (Dev& d : devs) {
            cudaSetDevice(d.id);
            if (router_nonfinite_take(d.st)) {
                static std::atomic<bool> said{false};
                if (!said.exchange(true))
                    std::fprintf(stderr, "ds4: WARNING: the router met scores that are not numbers (NaN) on CUDA%d - the model's "
                                         "activations went non-finite; its picks are stand-ins and the answer is not reliable\n", d.id);
                bad = true;
            }
        }
        return bad;
    }
    bool slot_load(const uint8_t* data, size_t bytes, int64_t n_pos, std::string& err) {
        size_t off = 0;
        bool wrote = false, ok = false;
        // a load that stops after some of another conversation's state went into the layers leaves a state no
        // checkpoint can repair: it is reset (the prompt is read from token 0), never served from the mix
        struct FailClosed {
            Impl& p;
            const bool& wrote;
            const bool& ok;
            ~FailClosed() {
                if (!ok && wrote) p.reset();
            }
        } guard{*this, wrote, ok};
        const auto room = [&](size_t b) { return b <= bytes && off <= bytes - b; };
        uint64_t magic = 0, il = 0, n = 0;
        if (!room(16)) {
            err = "the slot is cut short";
            return false;
        }
        std::memcpy(&magic, data + off, 8);
        std::memcpy(&il, data + off + 8, 8);
        off += 16;
        if (magic != kSlotMagic || il == 0 || il > (1u << 20)) {
            err = "not a saved conversation";
            return false;
        }
        if (!room((size_t) il + 8)) {
            err = "the slot is cut short";
            return false;
        }
        {
            std::string id((size_t) il, '\0');
            std::memcpy(id.data(), data + off, (size_t) il);
            off += (size_t) il;
            std::memcpy(&n, data + off, 8);
            off += 8;
            if (id != slot_identity()) {
                err = "another model's, or another engine version's, conversation";
                return false;
            }
        }
        if (n != (uint64_t) n_pos || n_pos <= 0 || n_pos > o.max_context || !room((size_t) n * 4)) {
            err = "the conversation's position is not this prompt's";
            return false;
        }
        std::vector<int32_t> toks_in((size_t) n);
        std::memcpy(toks_in.data(), data + off, (size_t) n * 4);
        off += (size_t) n * 4;
        for (Dev& d : devs) {   // (their work ends before the state is written over)
            cudaSetDevice(d.id);
            cudaStreamSynchronize(d.st);
        }
        for (size_t i = 0; i < L.size(); ++i) {
            Layer& l = L[i];
            const Dev& d = devs[(size_t) l.dev];
            cudaSetDevice(d.id);
            uint64_t wb = 0, cn = 0;
            if (!room(8)) {
                err = "the slot is cut short";
                return false;
            }
            std::memcpy(&wb, data + off, 8);
            off += 8;
            if (wb != (uint64_t) g.win * win_rb() || !room((size_t) wb + 8)) {
                err = l.name + "window ring of another size";
                return false;
            }
            wrote = true;
            for (int m = 0; m < l.nm; ++m) {
                Layer& lm = member(l, m);
                if (cudaMemcpy(lm.win, data + off, (size_t) wb, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = l.name + "window ring: " + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            }
            off += (size_t) wb;
            std::memcpy(&cn, data + off, 8);
            off += 8;
            if (cn != (l.c_kv ? (uint64_t) l.ratio * (uint64_t) g.hd : 0)) {
                err = l.name + "compressor's group of another size";
                return false;
            }
            if (cn > 0) {
                const size_t cb = (size_t) cn * 4;
                if (!room(2 * cb)) {
                    err = "the slot is cut short";
                    return false;
                }
                for (int m = 0; m < l.nm; ++m) {
                    Layer& lm = member(l, m);
                    if (cudaMemcpy(lm.c_kv, data + off, cb, cudaMemcpyHostToDevice) != cudaSuccess ||
                        cudaMemcpy(lm.c_score, data + off + cb, cb, cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = l.name + "compressor's group: " + cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                }
                off += 2 * cb;
            }
        }
        for (const Src& s : srcs) {
            uint64_t rows = 0;
            if (!room(8)) {
                err = "the slot is cut short";
                return false;
            }
            std::memcpy(&rows, data + off, 8);
            off += 8;
            if (rows != (uint64_t) (n_pos / std::max(1, s.ratio))) {
                err = "source layer " + std::to_string(s.layer) + "'s rows are not this conversation's";
                return false;
            }
            if (rows == 0) continue;
            const size_t cb = (size_t) rows * ckv_rb(), ib = (size_t) rows * ik_rb();
            if (!room(cb + ib)) {
                err = "the slot is cut short";
                return false;
            }
            for (size_t di = 0; di < devs.size(); ++di) {
                if (s.ckv[di] == nullptr && s.ik[di] == nullptr) continue;
                cudaSetDevice(devs[di].id);
                if (s.ckv[di] != nullptr && cudaMemcpy(s.ckv[di], data + off, cb, cudaMemcpyDefault) != cudaSuccess) {   // (STRATA_KV_HOST)
                    err = "source layer " + std::to_string(s.layer) + "'s compressed KV: " + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                if (s.ik[di] != nullptr &&
                    cudaMemcpy(s.ik[di], data + off + cb, ib, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "source layer " + std::to_string(s.layer) + "'s index keys: " + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            }
            off += cb + ib;
        }
        Check got[kChecks];   // the slot's checkpoints: the positions it can be taken back at
        {
            uint64_t nc = 0;
            if (!room(8)) {
                err = "the slot is cut short";
                return false;
            }
            std::memcpy(&nc, data + off, 8);
            off += 8;
            if (nc > (uint64_t) kChecks) {
                err = "the slot's checkpoints are damaged";
                return false;
            }
            for (uint64_t k = 0; k < nc; ++k) {
                uint64_t role = 0, cp = 0;
                if (!room(16)) {
                    err = "the slot is cut short";
                    return false;
                }
                std::memcpy(&role, data + off, 8);
                std::memcpy(&cp, data + off + 8, 8);
                off += 16;
                if (role >= (uint64_t) kChecks || got[role].pos >= 0 || cp == 0 || cp > (uint64_t) n_pos) {
                    err = "the slot's checkpoints are damaged";
                    return false;
                }
                Check& c = got[role];
                c.pos = (int64_t) cp;
                c.win.resize(L.size());
                c.comp.resize(L.size() * 2);
                for (size_t i = 0; i < L.size(); ++i) {
                    const size_t wb = (size_t) g.win * win_rb(), cb = L[i].c_kv ? (size_t) L[i].ratio * g.hd * 4 : 0;
                    if (!room(wb + 2 * cb)) {
                        err = "the slot is cut short";
                        return false;
                    }
                    c.win[i].assign(data + off, data + off + wb);
                    off += wb;
                    if (cb > 0) {
                        c.comp[2 * i].resize(cb / 4);
                        c.comp[2 * i + 1].resize(cb / 4);
                        std::memcpy(c.comp[2 * i].data(), data + off, cb);
                        std::memcpy(c.comp[2 * i + 1].data(), data + off + cb, cb);
                        off += 2 * cb;
                    }
                }
            }
        }
        uint64_t end = 0;
        if (!room(8)) {
            err = "the slot is cut short";
            return false;
        }
        std::memcpy(&end, data + off, 8);
        off += 8;
        if (end != kSlotMagic) {
            err = "the slot does not end where it should";
            return false;
        }
        pos = n_pos;
        toks.swap(toks_in);
        ctoks.resize((size_t) pos);
        for (size_t i = 0; i < (size_t) pos; ++i)
            ctoks[i] = toks[i] < pk.eg_vocab ? pk.eg_map[(size_t) toks[i]] : 0;
        for (int k = 0; k < kChecks; ++k) ck[k] = std::move(got[k]);   // (the slot's own; the old ones held the state
                                                               // this one replaced)
        slot_held = false;
        ok = true;
        return true;
    }

    std::string slot_identity() const {
        const auto size_of = [](const std::string& p) {
            std::error_code ec;
            const auto s = std::filesystem::file_size(p, ec);
            return ec ? 0ull : (unsigned long long) s;
        };
        std::ostringstream id;
        id << "strata-ds4-session-3 engine=" << STRATA_VERSION << " mtp=" << g.n_mtp << " dim=" << g.dim << " hd=" << g.hd
           << " win=" << g.win << " ratios=";
        for (int r : g.ratios) id << r << ",";
        id << " kv=";
        for (int v : g.kv_src) id << v << ",";
        id << " ix=";
        for (int v : g.ix_src) id << v << ",";
        id << " ds4.txt:" << size_of(pk.dir + "/ds4.txt") << " engram.bin:" << size_of(pk.dir + "/engram.bin")
           << " tensors.txt:" << size_of(pk.dir + "/tensors.txt");
        for (size_t i = 0; i < pk.files.size(); ++i)
            id << " " << pk.files[i] << ":" << os::file_size(pk.fds[i]);
        return id.str();
    }

    size_t bounce_bytes() const {
        return (size_t) kWin * ((size_t) g.hc * g.dim * 4 + 8 * 4 + topk_stride() * 4 + cand_stride() * 4);
    }
    size_t topk_stride() const { return (size_t) std::max(g.ix_topk, 32); }
    size_t cand_stride() const { return (size_t) std::max(g.cand_topk, 32); }
    size_t bm_stride() const { return (size_t) (o.max_context + 64) / std::max(1, g.cand_blk) + 64; }
    static constexpr int kSlots = kWin * kPicks;   // the CPU lane's (token, expert) rows a window can need

    // ---- the vision tower (the checkpoint's vision.* / aligner.*) on the first GPU, its weights streamed from the
    // host; a prompt's pictures as their spans' rows (set_images)
    VisionTower vt;
    VisionGeo vg;
    int img_tok = -1;
    std::string vision_err;              // why the tower did not load (pictures off), or empty
    std::vector<uint16_t> img_mark[3];   // image_start, image_newline, image_end: BF16 [dim]
    std::vector<Image> imgs;             // the pictures of the prompt being fed, by start
    // a BF16 (or, rounded to nearest even, F32) tensor of n values into dst
    bool read_bf16(const Tensor& t, size_t n, void* dst) {
        if (t.dtype == "BF16") return t.bytes == n * 2 && pk.read(t, dst);
        if (t.dtype != "F32" || t.bytes != n * 4) return false;
        std::vector<float> f(n);
        if (!pk.read(t, f.data())) return false;
        uint16_t* o = (uint16_t*) dst;
        for (size_t i = 0; i < n; ++i) {
            uint32_t u;
            std::memcpy(&u, &f[i], 4);
            o[i] = (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        }
        return true;
    }
    bool load_vision(std::string& err) {
        vg.layers = (int) pk.num("vision.num_hidden_layers", 0);
        const int tok = (int) pk.num("image_token_id", -1);
        if (vg.layers <= 0 || tok < 0 || pk.get("vision.patch_embed.proj.weight") == nullptr) return true;   // none
        vg.dim = (int) pk.num("vision.hidden_size", 1024), vg.heads = (int) pk.num("vision.num_attention_heads", 16);
        vg.inter = (int) pk.num("vision.intermediate_size", 2816), vg.patch = (int) pk.num("vision.patch_size", 14);
        vg.merge = (int) pk.num("vision.downsample_ratio", 3), vg.theta = (float) pk.num("vision.rope_theta", 1e4);
        vg.max_tokens = (int) pk.num("vision.max_image_tokens", 1024), vg.out = g.dim;
        const char* mark[3] = {"image_start", "image_newline", "image_end"};
        for (int i = 0; i < 3; ++i) {
            const Tensor* t = pk.get(mark[i]);
            img_mark[i].resize((size_t) g.dim);
            if (t == nullptr || !read_bf16(*t, (size_t) g.dim, img_mark[i].data())) {
                err = std::string(mark[i]) + ": not a BF16 (or F32) row of the model's width";
                return false;
            }
        }
        const double t0 = now_ms();
        Dev& d = devs[0];
        // the tower's tensors as BF16: the checkpoint's own, or a GGUF's mmproj (F32 norms / biases / marker rows, which
        // came from BF16, converted back exactly; mlp.w1 as the two files' gate and up, the halves of its rows)
        auto read = [this](const std::string& n, std::vector<int64_t>& shape, void* dst) {
            const Tensor* t = pk.get(n);
            if (t == nullptr && n.size() > 13 && n.compare(n.size() - 13, 13, "mlp.w1.weight") == 0) {
                const std::string pre = n.substr(0, n.size() - 13);
                const Tensor* tg = pk.get(pre + "mlp.gate.weight");
                const Tensor* tu = pk.get(pre + "mlp.up.weight");
                if (tg == nullptr || tu == nullptr || tg->shape.size() != 2 || tg->shape != tu->shape) return false;
                shape = {tg->shape[0] * 2, tg->shape[1]};
                const size_t half = (size_t) tg->shape[0] * (size_t) tg->shape[1];
                return dst == nullptr || (read_bf16(*tg, half, dst) && read_bf16(*tu, half, (uint16_t*) dst + half));
            }
            if (t == nullptr) return false;
            shape = t->shape;
            size_t n_el = 1;
            for (int64_t x : t->shape) n_el *= (size_t) x;
            return dst == nullptr || read_bf16(*t, n_el, dst);
        };
        // lazy: the reserve every GPU keeps free is what the tower takes its graphics memory from for a picture turn
        const int64_t lazy_reserve = o.vision_lazy && !gpu_integrated(d.id) ? o.reserve_mib : -1;
        if (!vt.load(vg, d.id, read, err, lazy_reserve)) return false;
        img_tok = tok;
        CK(cudaSetDevice(d.id));
        CK(cudaMemGetInfo(&d.free0, &d.total));   // (the split sees what the tower left)
        d.free0 = uma_free(d.id, d.free0);
        if (o.verbose)
            std::fprintf(stderr, "ds4: vision tower (%d blocks) on CUDA%d: %.0f MiB%s, up to %d patches, %.1f s\n",
                         vg.layers, d.id, (double) vt.device_bytes() / (1 << 20),
                         vt.lazy() ? " (in host memory between pictures)" : "", vt.max_patches(), (now_ms() - t0) / 1000.0);
        if (o.vision_lazy && !vt.lazy())
            std::fprintf(stderr, "ds4: the picture tower stays on the card (%.0f MiB): %s\n", (double) vt.device_bytes() / (1 << 20),
                         gpu_integrated(d.id) ? "this GPU shares the PC's memory" : "--reserve-mib is too small to take it from");
        return true;
    }
    // the lazy picture tower can run in the chunked pass's arena: a lazy tower, the arena there and with room for its buffers
    bool tower_borrowed = false;
    bool tower_can_borrow() const {
        return o.vision_lazy && vt.lazy() && lend_on && lend_base != nullptr && lend_bytes >= vt.device_bytes() + ((size_t) 8 << 20);
    }
    // the picture turn is over: the tower's graphics memory back (a borrowed block is simply let go), and the arena to the ring
    void vision_idle_impl() {
        vt.release_device();
        if (tower_borrowed) {
            vt.clear_borrow();
            tower_borrowed = false;
            lend_request();
        }
    }
    bool encode_image(const uint8_t* rgb, int w, int h, std::vector<uint16_t>& span, std::string& err) {
        if (img_tok < 0) {
            err = "this model has no vision tower (or it is off)";
            return false;
        }
        std::vector<uint16_t> rows;
        int nh = 0, nw = 0;
        // A lazy tower takes its graphics memory for the picture turn from the chunked pass's arena (the ring gives the arena's slots back, as it does
        // for a prompt pass), not from VRAM kept free for it: the arena is idle between the picture and the prompt that follows it.  The ring gets
        // the slots back in vision_idle().  Without the arena (or one too small) it takes cudaMalloc, from the reserve, as before.
        if (tower_can_borrow() && !tower_borrowed) {
            lend_reclaim();
            vt.set_borrow(lend_base, lend_bytes);
            tower_borrowed = true;
            {   // the tower writes its weights and scratch into the arena: the next reclaim must zero it before a prompt pass uses it as chunk buffers
                // (lend_reclaim zeroes only a dirty arena, and only the ring's and the fill's copies marked it so far)
                std::lock_guard<std::mutex> lk(lend_mu);
                lend_dirty = true;
            }
        }
        if (!vt.encode(rgb, w, h, rows, nh, nw, err)) return false;
        const size_t D = (size_t) g.dim;
        span.resize(((size_t) nh * (nw + 1) + 2) * D);
        uint16_t* o = span.data();
        auto put = [&](const uint16_t* r) {
            std::memcpy(o, r, D * 2);
            o += D;
        };
        put(img_mark[0].data());
        for (int i = 0; i < nh; ++i) {
            for (int j = 0; j < nw; ++j) put(rows.data() + ((size_t) i * nw + j) * D);
            put(img_mark[1].data());
        }
        put(img_mark[2].data());
        return true;
    }
    // the row of a picture's span at position p (null: p is in none)
    const uint16_t* image_row(int64_t p) const {
        if (imgs.empty()) return nullptr;
        auto it = std::upper_bound(imgs.begin(), imgs.end(), p, [](int64_t v, const Image& im) { return v < im.start; });
        if (it == imgs.begin()) return nullptr;
        const Image& im = *(it - 1);
        const int64_t r = p - im.start;
        if (!im.rows || r >= (int64_t) (im.rows->size() / (size_t) g.dim)) return nullptr;
        return im.rows->data() + (size_t) r * g.dim;
    }
    // token tk's embedding row at position p: inside a picture's span, the picture's
    const uint16_t* emb_row(int64_t p, int tk) const {
        const uint16_t* r = tk == img_tok ? image_row(p) : nullptr;
        return r != nullptr ? r : embed_pinned + (size_t) tk * g.dim;
    }
    bool in_image(int64_t p) const { return img_tok >= 0 && toks[(size_t) p] == img_tok && image_row(p) != nullptr; }
    // the Engram's compressed id of token tk at p (-1: a picture's, which no n-gram spans)
    int32_t ctok(int64_t p, int tk) const {
        if (tk == img_tok && image_row(p) != nullptr) return -1;
        return tk < pk.eg_vocab ? pk.eg_map[(size_t) tk] : 0;
    }
    // a chunk's image rows (route()'s bits); false: none
    bool vl_bits(int64_t p0, int T, VlBits& b) const {
        if (imgs.empty()) return false;
        std::memset(&b, 0, sizeof b);
        bool any = false;
        for (int t = 0; t < T && t < kVlRows; ++t)
            if (in_image(p0 + t)) {
                b.w[t >> 5] |= 1u << (t & 31);
                any = true;
            }
        return any;
    }

    // ---- Engram: a window's rows of one table (Engram layer li), tokens p0 .. p0 + T - 1 into dst ([token] of [cols]
    // [hd] codes then the scales; nullptr: h_eg).  eg_issue serves the rows already fetched from the row cache (and a
    // row the window needs twice from one read) and hands the rest to the reader's threads; eg_finish waits for them,
    // copies the repeats and keeps the new rows in the cache.  The rows are the file's bytes either way.
    void eg_issue(int64_t p0, int T, int li, uint8_t* dst, EgBatch& b) {
        const int cols = (pk.eg_ngram - 1) * pk.eg_heads, hd = pk.eg_hd;
        const size_t per = (size_t) cols * (hd + hd / 32);
        b.clear();
        b.reads.reserve((size_t) T * cols);
        const std::string P = "layers." + std::to_string(g.eg_layers[(size_t) li]) + ".engram.embed.";
        const Tensor* tw = pk.get(P + "weight");
        const Tensor* ts = pk.get(P + "scale");
        const int fmt = eg_fmt[(size_t) li];
        const bool mx8 = fmt == 0;   // (a GGUF: the scales between the codes, one per 32)
        const bool q6k = fmt == 1;   // (a GGUF: one Q6_K superblock a 256 values, its scales inside)
        const bool iq4 = fmt == 2;   // (a GGUF: 18-byte blocks a 32 values, d and 16 nibble bytes, no scales)
        std::unordered_map<uint64_t, int> first;   // a row this batch reads already -> its read
        int64_t hits = 0;
        {
            std::lock_guard<std::mutex> lk(eg_cache_mu);
            for (int t = 0; t < T; ++t) {
                const int64_t p = p0 + t;
                uint8_t* rows = dst != nullptr ? dst + (size_t) t * per : h_eg + ((size_t) li * eg_cap + t) * per;
                uint8_t* scales = rows + (size_t) cols * hd;
                if (ctoks[(size_t) p] < 0) {   // a picture's token: no rows (zeros: its gate adds nothing)
                    std::memset(rows, 0, per);
                    continue;
                }
                int64_t prod[8];
                bool blocked = false;
                for (int s = 0; s < pk.eg_ngram; ++s) {   // (the look-back stops at the start and at a picture)
                    blocked = blocked || p < s || ctoks[(size_t) (p - s)] < 0;
                    const int64_t tk = blocked ? pk.eg_pad : ctoks[(size_t) (p - s)];
                    prod[s] = tk * pk.eg_mult[(size_t) li * pk.eg_ngram + s];
                }
                int64_t rolling = prod[0];
                for (int n = 1; n < pk.eg_ngram; ++n) {
                    rolling ^= prod[n];
                    for (int h = 0; h < pk.eg_heads; ++h) {
                        const int c = (n - 1) * pk.eg_heads + h;
                        const int64_t id = rolling % pk.eg_primes[(size_t) li * cols + c] + pk.eg_off[(size_t) li * cols + c];
                        uint8_t* rd = rows + (size_t) c * hd;
                        uint8_t* sd = scales + (size_t) c * (hd / 32);
                        const uint64_t key = (uint64_t) id * 8 + (uint64_t) li;
                        if (const uint8_t* hit = eg_cache.find(key)) {
                            std::memcpy(rd, hit, (size_t) hd);
                            std::memcpy(sd, hit + hd, (size_t) hd / 32);
                            ++hits;
                            continue;
                        }
                        const auto fi = first.find(key);
                        if (fi != first.end()) {
                            b.dups.push_back({fi->second, {rd, sd}});
                            continue;
                        }
                        first.emplace(key, (int) b.reads.size());
                        EgRead r;
                        r.file = tw->file;
                        r.dst = rd;
                        r.scales = sd;
                        r.key = key;
                        if (mx8) {
                            r.mx8 = true;
                            r.n = (uint32_t) (hd / 32 * 33);
                            r.off = tw->off + (uint64_t) id * r.n;
                        } else if (q6k || iq4) {   // (into the row's code bytes; its scale bytes unused)
                            r.n = (uint32_t) (q6k ? hd / 256 * 210 : hd / 32 * 18);
                            r.off = tw->off + (uint64_t) id * r.n;
                        } else {
                            r.n = (uint32_t) hd;
                            r.off = tw->off + (uint64_t) id * hd;
                            r.file2 = ts->file;
                            r.n2 = (uint32_t) (hd / 32);
                            r.off2 = ts->off + (uint64_t) id * (hd / 32);
                        }
                        b.reads.push_back(r);
                    }
                }
            }
        }
        eg_rows_n += hits + (int64_t) b.reads.size() + (int64_t) b.dups.size();
        eg_hits_n += hits + (int64_t) b.dups.size();
        eg_reads_n += (int64_t) b.reads.size();
        eg_io.submit(b);
    }
    // b's rows all in place (any thread; a group's members may ask at once: one finishes, the others wait for it)
    void eg_finish(EgBatch& b) {
        if (b.post.load(std::memory_order_acquire) == 2) return;
        const int64_t t0 = now_ns();
        eg_io.wait(b);
        int want = 0;
        if (b.post.compare_exchange_strong(want, 1, std::memory_order_acq_rel)) {
            const int hd = pk.eg_hd;
            for (const auto& d : b.dups) {
                const EgRead& r = b.reads[(size_t) d.first];
                std::memcpy(d.second.first, r.dst, (size_t) hd);
                std::memcpy(d.second.second, r.scales, (size_t) hd / 32);
            }
            if (ds4_dbg("DS4_DBG_EG") && pk.eg_hd >= 32) {   // DBG: a row whose IQ4_NL block scale is not finite
                for (size_t i = 0; i < b.reads.size(); ++i) {
                    const EgRead& r = b.reads[i];
                    for (int k = 0; k < hd / 32; ++k) {
                        uint16_t hb;
                        std::memcpy(&hb, r.dst + (size_t) k * 18, 2);
                        if ((hb & 0x7c00) == 0x7c00)
                            std::fprintf(stderr, "DBG eg bad scale: read %zu/%zu file=%d off=%llu n=%u block=%d half=%04x ok=%d\n", i, b.reads.size(),
                                         r.file, (unsigned long long) r.off, r.n, k, hb, (int) b.ok[i]);
                    }
                }
            }
            {
                std::lock_guard<std::mutex> lk(eg_cache_mu);
                for (size_t i = 0; i < b.reads.size(); ++i) {
                    const EgRead& r = b.reads[i];
                    if (!b.ok[i]) {   // (a failed read: zeros, its gate adds nothing; not kept)
#if defined(STRATA_METAL)
                        std::fprintf(stderr, "ds4: WARNING: an Engram row could not be read (file %d, offset %llu, %u bytes): it counts as zeros\n", r.file,
                                     (unsigned long long) r.off, r.n);
#endif
                        std::memset(r.dst, 0, (size_t) hd);
                        std::memset(r.scales, 0, (size_t) hd / 32);
                        continue;
                    }
                    if (uint8_t* c = eg_cache.put(r.key)) {
                        std::memcpy(c, r.dst, (size_t) hd);
                        std::memcpy(c + hd, r.scales, (size_t) hd / 32);
                    }
                }
            }
            eg_io_ns += b.t1.load() - b.t0;
            b.live = false;
            b.post.store(2, std::memory_order_release);
        } else {
            while (b.post.load(std::memory_order_acquire) != 2) std::this_thread::yield();
        }
        eg_wait_ns += now_ns() - t0;
    }
    void eg_stats() {
        st.eg_rows = eg_rows_n.load();
        st.eg_hits = eg_hits_n.load();
        st.eg_reads = eg_reads_n.load();
        st.eg_io_ms = (double) eg_io_ns.load() / 1e6;
        std::lock_guard<std::mutex> lk(eg_cache_mu);
        st.eg_cached = (int64_t) eg_cache.size();
        st.eg_cache_cap = (int64_t) eg_cache.capacity();
    }
    // the chunked prompt path: rows of Engram layer `only` into dst, now (a helper thread, a chunk ahead)
    void engram_rows(int64_t p0, int T, int only, uint8_t* dst) {
        EgBatch b;
        eg_issue(p0, T, only, dst, b);
        eg_finish(b);
    }

    // ---- the CPU lane: a window's routed experts that live on the host, as entries (an expert and up to 8 of its
    // tokens, in rows slot0 ..) computed together: each node its column part of every matrix, from memory on that node,
    // in four rounds (the gate / up split-K pieces, each preparing its two input blocks of every token; each band's
    // sums / codebook / Hadamard / swiglu and that block of the down input, which both nodes then read whole; the down
    // pieces; the down bands).  yd[slot] gets each row's expert output.
    static constexpr int kEntMax = kWin > kc::kExl3CpuMaxN ? kWin : kc::kExl3CpuMaxN;
    struct Ent {
        int e = 0, n = 0, slot0 = 0;
        int tok[kEntMax] = {};
    };
    // tokens an entry holds: the i-quant GGUF experts take a whole window's tokens of an expert in one call (the CPU
    // lane's exact multi-token rows, 7+ tokens an expert: decoded once for all), the others (MXFP4, EXL3) up to 8
    static int ent_cap(const Layer& l) {
        return l.lay.fmt == gg::kFmtMXFP4 && !gg::mx_experts(l.lay) ? kEntMax : kc::kExl3CpuMaxN;
    }
    void run_nodes(int n, const std::function<void(int)>* f) {
        for (int X = 0; X < NH; ++X) pools[(size_t) X]->start(n, f[X]);
        pools[0]->help();
        for (int X = 0; X < NH; ++X) pools[(size_t) X]->wait();
    }

    // a GGUF's MXFP4 experts on the CPU lane, read from the file's mapping or their copy in RAM (mx_part_ptr): each
    // node its rows of every matrix - the gate / up rows [X n_ff / NH, ..) of each entry (the swiglu into its h row),
    // then (h whole) the down rows [X dim / NH, ..) into yd.  A row's sum is the same whatever the split: the same bits
    // in a copy as in place.  The device's arithmetic (gg::mx_rows: int8 activations rounded as the device rounds
    // them, exact integer sums a block; every CPU tier the same bits): each token's input quantized once, whatever
    // number of entries take it, and each job its band of h straight into the down's int8 input.
    // (ord: the order the entries are computed in - their slots, so the sums, stay the same; null: as they are)
    void cpu_experts_mx(const Layer& l, const float* x, const std::vector<Ent>& ents, size_t ldx, const int* ord) {
        if (!gg::mx_experts(l.lay)) return cpu_experts_iq(l, x, ents, ldx, ord);
        constexpr int RB = 64;   // rows a job (whole blocks of h: RB % 32 == 0)
        const int E = g.dim, FF = g.ff, FFh = FF / NH, Eh = E / NH;
        const int GB = (FFh + RB - 1) / RB, DB = (Eh + RB - 1) / RB, ne = (int) ents.size();
        const size_t gr = gg::mx_row_bytes(E), dr = gg::mx_row_bytes(FF);
        const size_t xa = gg::mx_act_bytes(E), ha = gg::mx_act_bytes(FF);
        const bool band_q = FFh % 32 == 0;   // (each job's rows whole blocks of h)
        const float lim = g.lim;
        static_assert(kc::kExl3CpuMaxN <= gg::kMxCpuMaxN, "a CPU-lane entry's tokens in one call");
        {   // the experts read from the files (not in the RAM tier) that are not resident: all their pages asked for at
            // once, so the SSD reads them with large requests side by side while the first entries compute
            // (os::prefetch_cold: the resident ones are left alone - the hint walks every page of a range, which cost
            // more than computing a warm expert, 0.34 ms a 6.3 MB matrix on Windows)
            std::vector<std::pair<const void*, size_t>> want;
            for (const Ent& en : ents)
                if (!store && (l.ram.empty() || l.ram[(size_t) en.e] < 0))
                    for (int r = 0; r < 3; ++r) want.push_back({mx_mat(l, en.e, r), mx_part_bytes(l, r)});
            os::prefetch_cold(want);
        }
        // the int8 inputs in c_xh's bytes: token t's (t < kWin) at t xa, then the slots' h at (kWin + slot) ha; a token
        // index past the window (none on the decode or chunk paths) gets a row of its own after them
        uint8_t* xq = (uint8_t*) c_xh.data();
        uint8_t* hq = xq + (size_t) kWin * xa;
        uint8_t* xq_extra = hq + (size_t) kSlots * ha;
        auto x_act = [&](const Ent& en, int i) -> const void* {
            const int t = en.tok[i];
            return t < kWin ? xq + (size_t) t * xa : xq_extra + (size_t) (en.slot0 + i) * xa;
        };
        {
            bool done[kWin] = {};
            for (const Ent& en : ents)
                for (int i = 0; i < en.n; ++i) {
                    const int t = en.tok[i];
                    if (t < kWin && done[t]) continue;
                    if (t < kWin) done[t] = true;
                    gg::mx_quant(x + (size_t) t * ldx, E, (void*) x_act(en, i));
                }
        }
        std::function<void(int)> f[4];
        for (int X = 0; X < NH; ++X)
            f[X] = [&, X](int j) {
                const Ent& en = ents[(size_t) (ord != nullptr ? ord[j / GB] : j / GB)];
                const int r0 = X * FFh + (j % GB) * RB, r1 = std::min(X * FFh + FFh, r0 + RB);
                const void* ap[gg::kMxCpuMaxN];
                float yg[gg::kMxCpuMaxN][RB], yu[gg::kMxCpuMaxN][RB];
                float *gp[gg::kMxCpuMaxN], *up[gg::kMxCpuMaxN];
                for (int i = 0; i < en.n; ++i) {
                    ap[i] = x_act(en, i);
                    gp[i] = yg[i];
                    up[i] = yu[i];
                }
                // (part X's rows, from where they are: a copy's part on node X, or the file's)
                gg::mx_rows(mx_part_ptr(l, en.e, 0, X), gr, E, r0 - X * FFh, r1 - X * FFh, ap, en.n, gp);
                gg::mx_rows(mx_part_ptr(l, en.e, 1, X), gr, E, r0 - X * FFh, r1 - X * FFh, ap, en.n, up);
                for (int i = 0; i < en.n; ++i) {
                    float* h = band_q ? yg[i] : c_xhd.data() + (size_t) (en.slot0 + i) * FF + r0;
                    for (int r = r0; r < r1; ++r) {
                        float gv = yg[i][r - r0], uv = yu[i][r - r0];
                        if (lim > 0.0f) {
                            gv = std::min(gv, lim);
                            uv = std::min(std::max(uv, -lim), lim);
                        }
                        h[r - r0] = gv / (1.0f + std::exp(-gv)) * uv;
                    }
                    if (band_q) gg::mx_quant_blocks(h, r0 / 32, r1 / 32, hq + (size_t) (en.slot0 + i) * ha, FF);
                }
            };
        run_nodes(ne * GB, f);
        if (!band_q)
            for (const Ent& en : ents)
                for (int i = 0; i < en.n; ++i)
                    gg::mx_quant(c_xhd.data() + (size_t) (en.slot0 + i) * FF, FF, hq + (size_t) (en.slot0 + i) * ha);
        for (int X = 0; X < NH; ++X)
            f[X] = [&, X](int j) {
                const Ent& en = ents[(size_t) (ord != nullptr ? ord[j / DB] : j / DB)];
                const int r0 = X * Eh + (j % DB) * RB, r1 = std::min(X * Eh + Eh, r0 + RB);
                const void* ap[gg::kMxCpuMaxN];
                float* yp[gg::kMxCpuMaxN];
                for (int i = 0; i < en.n; ++i) {
                    ap[i] = hq + (size_t) (en.slot0 + i) * ha;
                    yp[i] = c_yd.data() + (size_t) (en.slot0 + i) * E + r0;
                }
                gg::mx_rows(mx_part_ptr(l, en.e, 2, X), dr, FF, r0 - X * Eh, r1 - X * Eh, ap, en.n, yp);
            };
        run_nodes(ne * DB, f);
    }
    // ... the low-bit ones (ds4_iq's types): as above, through ggml-cpu's dots (gg::iq_cpu_*) - each token's input
    // quantized once to the weight type's activation (Q8_K) in its c_xh row's bytes, then (h whole) its h the same
#if defined(STRATA_METAL)
    // The CPU lane's cold reads were 78% of its time (a madvise(WILLNEED) of a range that is not in the page cache blocks while the SSD
    // reads it).  Stale-router lookahead (no training): the GPU applies layer L+a's gate (+ bias, the router's own rule) to layer L's FFN
    // input (a gemv and a route a layer, queued behind the shared expert) and the host reads the guessed picks with the real ones; the
    // guessed CPU-lane experts whose pages are not in the page cache are read in on helper threads while this layer computes.  Bytes per
    // layer capped (DS4_LA_MAX experts, default 4); DS4_LOOKAHEAD layers ahead (default 2; 0 off).
    static bool la_enabled() { return la_depth() > 0; }
    static int la_depth() {
        static const int d = std::getenv("DS4_LOOKAHEAD") ? std::atoi(std::getenv("DS4_LOOKAHEAD")) : 0;   // (off by default until it is measured faster)
        return std::min(d, 2);
    }
    struct LaPool {
        std::mutex m;
        std::condition_variable cv;
        std::deque<std::pair<const void*, size_t>> q;
        LaPool() {
            const int nth = std::getenv("DS4_LA_THREADS") ? std::atoi(std::getenv("DS4_LA_THREADS")) : 3;
            for (int i = 0; i < nth; ++i)
                std::thread([this] {
                    for (;;) {
                        std::pair<const void*, size_t> r;
                        {
                            std::unique_lock<std::mutex> lk(m);
                            cv.wait(lk, [&] { return !q.empty(); });
                            r = q.front();
                            q.pop_front();
                            while (q.size() > 64) q.pop_front();   // (stale reads are worth nothing)
                        }
                        const uintptr_t a = (uintptr_t) r.first & ~(uintptr_t) 16383;
                        const size_t len = r.second + ((uintptr_t) r.first - a);
                        std::vector<unsigned char> vec((len + 16383) / 16384);
                        bool cold = true;
                        if (mincore((void*) a, len, (char*) vec.data()) == 0) {
                            cold = false;
                            for (unsigned char c : vec) if (!(c & 1)) { cold = true; break; }
                        }
                        if (cold) os::prefetch({r});
                    }
                }).detach();
        }
        void push(const void* p, size_t n) {
            { std::lock_guard<std::mutex> lk(m); q.push_back({p, n}); }
            cv.notify_one();
        }
    };
    std::mutex la_mu;
    std::vector<std::vector<int>> la_guess;   // per layer: the CPU-lane experts its last lookahead guessed
    long la_hit = 0, la_all = 0, la_issued = 0;
    void lookahead_prefetch(Layer& l, cudaEvent_t ev2, int la_n, const std::vector<Ent>& ents) {
        if (l.nm != 1) return;
        static LaPool* pool = nullptr;
        static bool reg = false;
        if (pool == nullptr) {
            la_guess.assign(L.size(), {});
            pool = new LaPool();
        }
        if (ds4_dbg("DS4_CPU_LOG") && !reg) {
            reg = true;
            static Impl* self = this;
            std::atexit([] { std::fprintf(stderr, "lookahead: %ld of %ld CPU-lane experts were guessed; %ld matrices queued\n", self->la_hit, self->la_all, self->la_issued); });
        }
        for (const Ent& en : ents) {
            ++la_all;
            const auto& gs = la_guess[(size_t) l.il];
            if (std::find(gs.begin(), gs.end(), en.e) != gs.end()) ++la_hit;
        }
        if (la_n <= 0) return;
        cudaEventSynchronize(ev2);
        static const int cap = std::getenv("DS4_LA_MAX") ? std::atoi(std::getenv("DS4_LA_MAX")) : 4;
        for (int a = 1; a <= la_n; ++a) {
            Layer& nx = L[(size_t) (l.il + a)];
            std::vector<int> cpu;
            for (int r = 0; r < nx.k_exp; ++r) {
                const int e = h_idx_a[(a - 1) * kPicks + r];
                if (e >= 0 && e < nx.n_exp && nx.slot[(size_t) e] < 0 && (int) cpu.size() < cap) cpu.push_back(e);
            }
            la_guess[nx.il] = cpu;
            for (int e : cpu)
                for (int r = 0; r < 3; ++r) { pool->push(mx_mat(nx, e, r), mx_part_bytes(nx, r)); ++la_issued; }
        }
    }
#endif
    void cpu_experts_iq(const Layer& l, const float* x, const std::vector<Ent>& ents, size_t ldx, const int* ord) {
        constexpr int RB = 64;   // rows a job
        const int E = g.dim, FF = g.ff, FFh = FF / NH, Eh = E / NH;
        const int GB = (FFh + RB - 1) / RB, DB = (Eh + RB - 1) / RB, ne = (int) ents.size();
        gg::IqCpu fm;
        std::string ferr;
        if (!gg::iq_cpu_fmt(gg::expert_type(l.lay, 0), gg::expert_type(l.lay, 2), E, FF, fm, ferr) ||
            fm.act_bytes > (size_t) E * 4 || fm.h_bytes > (size_t) E * 4) {
            static std::atomic<bool> said{false};
            if (!said.exchange(true)) std::fprintf(stderr, "ds4: layer %d's CPU-lane experts: %s\n", l.il, ferr.c_str());
            for (const Ent& en : ents) std::memset(c_yd.data() + (size_t) en.slot0 * E, 0, (size_t) en.n * E * 4);
            return;
        }
        static double t_pre = 0, t_q1 = 0, t_r1 = 0, t_q2 = 0, t_r2 = 0; static long n_calls = 0; static bool reg = false;
        if (ds4_dbg("DS4_CPU_LOG") && !reg) { reg = true; std::atexit([] { std::fprintf(stderr, "cpu_experts_iq phases (ms over %ld calls): prefetch %.1f, quant1 %.1f, gate_up %.1f, quant2 %.1f, down %.1f\n", n_calls, t_pre, t_q1, t_r1, t_q2, t_r2); }); }
        const bool cpulog = ds4_dbg("DS4_CPU_LOG");   // (the Mac engine's counters; false elsewhere)
        if (cpulog) ++n_calls;
        double tp0 = now_ms();
        const float lim = g.lim;
        {   // (os::prefetch_cold, as above: the resident ones are left alone - on Windows the hint walks every page of a
            // range, ~0.13 ms an IQ2_XXS expert, on the lane's critical path before the first entry computes.
            // off by default (the mmap path, owner PC: not faster in every pair); DS4_IQ_PF_COLD=1 turns it on)
            std::vector<std::pair<const void*, size_t>> want;
            for (const Ent& en : ents)
                if (!store && (l.ram.empty() || l.ram[(size_t) en.e] < 0))
                    for (int r = 0; r < 3; ++r) want.push_back({mx_mat(l, en.e, r), mx_part_bytes(l, r)});
            static const bool pf_all = std::getenv("DS4_IQ_PF_COLD") == nullptr || std::atoi(std::getenv("DS4_IQ_PF_COLD")) == 0;
#if defined(__APPLE__)   // (macOS: the cold reads of a call's matrices in parallel, and a page-cache census under DS4_CPU_LOG)
            if (pf_all && ds4_dbg("DS4_CPU_LOG")) {   // how many of the experts' matrices are in the page cache (mincore, the first 64 pages)
                static long cold_n = 0, warm_n = 0; static double cold_ms = 0, warm_ms = 0; static bool reg2 = false;
                if (!reg2) { reg2 = true; std::atexit([] { std::fprintf(stderr, "prefetch: %ld matrices cold (%.1f ms), %ld warm (%.1f ms)\n", cold_n, cold_ms, warm_n, warm_ms); }); }
                for (const auto& w : want) {
                    const uintptr_t a = (uintptr_t) w.first & ~(uintptr_t) 16383;
                    unsigned char vec[64];
                    const size_t len = std::min<size_t>(w.second, 64 * 16384);
                    bool cold = false;
                    if (mincore((void*) a, len, (char*) vec) == 0) for (size_t i = 0; i < (len + 16383) / 16384; ++i) if (!(vec[i] & 1)) cold = true;
                    const double t0 = now_ms();
                    os::prefetch({w});
                    (cold ? cold_ms : warm_ms) += now_ms() - t0;
                    (cold ? cold_n : warm_n)++;
                }
            } else if (pf_all && want.size() > 1 && std::getenv("DS4_SERIAL_PREFETCH") == nullptr) {
                // (a madvise(WILLNEED) of a cold range blocks while the SSD reads it: queue depth 1 reads 3.9 GB/s; the matrices of
                // all the call's experts at once keep the SSD busy)
                std::function<void(int)> pf[4];
                for (int X = 0; X < NH; ++X) pf[X] = [&](int j) { os::prefetch({want[(size_t) j]}); };
                run_nodes((int) want.size(), pf);
            } else
            if (pf_all) os::prefetch(want);
            else os::prefetch_cold(want);
#else
            if (pf_all) os::prefetch(want);
            else os::prefetch_cold(want);
#endif
        }
        double tp1 = now_ms(); if (cpulog) t_pre += tp1 - tp0;
        // the activations in c_xh's bytes, E 4 apart: token t's (t < kWin) at row t - quantized once, whatever number of
        // entries take it - then a row a slot (kWin + slot): a token past the window's input (none on the decode or
        // chunk paths), then (x no longer needed) the slot's h
        uint8_t* aq = (uint8_t*) c_xh.data();
        auto x_act = [&](const Ent& en, int i) -> uint8_t* {
            const int t = en.tok[i];
            return aq + (size_t) (t < kWin ? t : kWin + en.slot0 + i) * E * 4;
        };
        {
            bool done[kWin] = {};
            for (const Ent& en : ents)
                for (int i = 0; i < en.n; ++i) {
                    const int t = en.tok[i];
                    if (t < kWin && done[t]) continue;
                    if (t < kWin) done[t] = true;
                    gg::iq_cpu_quant(fm.gu_act, x + (size_t) t * ldx, E, x_act(en, i));
                }
        }
        double tq1 = now_ms(); if (cpulog) t_q1 += tq1 - tp1;
        std::function<void(int)> f[4];
        for (int X = 0; X < NH; ++X)
            f[X] = [&, X](int j) {
                const Ent& en = ents[(size_t) (ord != nullptr ? ord[j / GB] : j / GB)];
                const int r0 = X * FFh + (j % GB) * RB, r1 = std::min(X * FFh + FFh, r0 + RB);
                const void* ap[kEntMax];
                float* hp[kEntMax];
                for (int i = 0; i < en.n; ++i) {
                    ap[i] = x_act(en, i);
                    hp[i] = c_xhd.data() + (size_t) (en.slot0 + i) * FF + (size_t) X * FFh;   // (part X's rows of h)
                }
                // (part X's rows, from where they are: a copy's part on node X, or the file's - whole rows, so any
                // block size of the type)
                gg::iq_cpu_gate_up(fm, mx_part_ptr(l, en.e, 0, X), mx_part_ptr(l, en.e, 1, X), ap, en.n, hp,
                                   r0 - X * FFh, r1 - X * FFh, lim);
            };
        run_nodes(ne * GB, f);
        double tr1 = now_ms(); if (cpulog) t_r1 += tr1 - tq1;
        for (const Ent& en : ents)
            for (int i = 0; i < en.n; ++i)
                gg::iq_cpu_quant(fm.d_act, c_xhd.data() + (size_t) (en.slot0 + i) * FF, FF,
                                 aq + (size_t) (kWin + en.slot0 + i) * E * 4);
        double tq2 = now_ms(); if (cpulog) t_q2 += tq2 - tr1;
        for (int X = 0; X < NH; ++X)
            f[X] = [&, X](int j) {
                const Ent& en = ents[(size_t) (ord != nullptr ? ord[j / DB] : j / DB)];
                const int r0 = X * Eh + (j % DB) * RB, r1 = std::min(X * Eh + Eh, r0 + RB);
                const void* hp[kEntMax];
                float* yp[kEntMax];
                for (int i = 0; i < en.n; ++i) {
                    hp[i] = aq + (size_t) (kWin + en.slot0 + i) * E * 4;
                    yp[i] = c_yd.data() + (size_t) (en.slot0 + i) * E + (size_t) X * Eh;   // (part X's rows of it)
                }
                gg::iq_cpu_down(fm, mx_part_ptr(l, en.e, 2, X), hp, en.n, yp, r0 - X * Eh, r1 - X * Eh);
            };
        run_nodes(ne * DB, f);
        if (cpulog) t_r2 += now_ms() - tq2;
        {   // DS4_PROF: where the CPU lane's time goes (act prep + prefetch, gate/up, h quant, down), summed
            static const bool on = std::getenv("DS4_PROF") != nullptr;
            if (on) {
                static double acc[6] = {};
                const double te = now_ms();
                acc[0] += tq1 - tp0; acc[1] += tr1 - tq1; acc[2] += tq2 - tr1; acc[3] += te - tq2; acc[4] += 1; acc[5] += ne;
                if (((long long) acc[4]) % 1000 == 0)
                    std::fprintf(stderr, "ds4 prof CPU lane (IQ rows) per call: n %.0f, entries/call %.2f, prep %.3f ms, gate+up %.3f ms, h-quant %.3f ms, down %.3f ms\n", acc[4], acc[5] / acc[4], acc[0] / acc[4], acc[1] / acc[4], acc[2] / acc[4], acc[3] / acc[4]);
            }
        }
    }

    // the window's CPU-lane experts made ready (and pinned) in the store for the length of the call
    struct StoreHold {
        Impl* m = nullptr;
        int layer = 0;
        std::vector<int> es, sl;
        std::vector<char> ok;
        // lazy: the reads are started here and waited for by wait_all() / wait_expert(); the destructor releases
        StoreHold(Impl* m_, const Layer& l, const std::vector<Ent>& ents) {
            if (!m_->store) return;
            m = m_;
            layer = l.il;
            for (const Ent& en : ents)
                if ((l.ram.empty() || l.ram[(size_t) en.e] < 0) && std::find(es.begin(), es.end(), en.e) == es.end()) es.push_back(en.e);
            m->store->begin(layer, es.data(), (int) es.size(), ok, sl);
        }
        int idx(int e) const {
            for (size_t i = 0; i < es.size(); ++i)
                if (es[i] == e) return (int) i;
            return -1;
        }
        // expert e needs no waiting: not a store expert (RAM copy) or its reads are done
        bool ready(int e) const {
            if (!m) return true;
            const int i = idx(e);
            return i < 0 || m->store->loaded(sl[(size_t) i]);
        }
        void wait_expert(int e) {
            if (!m) return;
            const int i = idx(e);
            if (i >= 0) m->store->wait_slots(sl, ok, i, i + 1);
        }
        void wait_all() {
            if (m) m->store->wait_slots(sl, ok, 0, (int) es.size());
        }
        ~StoreHold() {
            if (m) m->store->release(layer, es.data(), (int) es.size(), ok);
        }
    };
    // DS4_MISS_SPLIT=0: the old order (wait for every read, then compute); default: the entries whose reads are done
    // computed first, the others each as its read lands (the same bits: every entry's rows are independent)
    void cpu_experts(const Layer& l, const float* x, const std::vector<Ent>& ents, size_t ldx = 0,
                     const int* ord = nullptr) {
        if (ldx == 0) ldx = (size_t) g.dim;
        if (l.lay.fmt == gg::kFmtMXFP4) {
            StoreHold hold(this, l, ents);
            static const bool split = std::getenv("DS4_MISS_SPLIT") == nullptr || std::atoi(std::getenv("DS4_MISS_SPLIT")) != 0;
            if (!split || ord != nullptr || !hold.m || ents.size() < 2) {
                hold.wait_all();
                return cpu_experts_mx(l, x, ents, ldx, ord);
            }
            std::vector<Ent> hot, cold;
            for (const Ent& en : ents) (hold.ready(en.e) ? hot : cold).push_back(en);
            if (cold.empty()) {
                hold.wait_all();
                return cpu_experts_mx(l, x, ents, ldx, ord);
            }
            for (const Ent& en : hot) hold.wait_expert(en.e);   // (done reading: only the bookkeeping)
            if (!hot.empty()) cpu_experts_mx(l, x, hot, ldx, nullptr);
            // the ones that came in meanwhile first, then the rest in the order they land
            std::vector<char> done(cold.size(), 0);
            for (size_t left = cold.size(); left > 0;) {
                size_t pick = cold.size();
                for (size_t i = 0; i < cold.size(); ++i)
                    if (!done[i] && hold.ready(cold[i].e)) {
                        pick = i;
                        break;
                    }
                if (pick == cold.size())
                    for (size_t i = 0; i < cold.size(); ++i)
                        if (!done[i]) {
                            pick = i;
                            break;
                        }
                hold.wait_expert(cold[pick].e);
                std::vector<Ent> one(1, cold[pick]);
                cpu_experts_mx(l, x, one, ldx, nullptr);
                done[pick] = 1;
                --left;
            }
            return;
        }
        const int E = g.dim, FF = g.ff, FFh = FF / NH, Eh = E / NH, GQ = E / 256, DQ = FF / 128;
        const int GB = FFh / 128, DB = Eh / 128, EB = E / 128, FB = FF / 128;
        const int ne = (int) ents.size();
        const float lim = g.lim;
        auto part = [&](int e, int X, int r) {
            const uint8_t* b = l.hh[(size_t) e][(size_t) X];
            kc::Exl3Part p;
            p.trellis = (const uint32_t*) (b + l.hl.trellis[r]);
            p.suh = (const uint16_t*) (b + l.hl.suh[r]);
            p.svh = (const uint16_t*) (b + l.hl.svh[r]);
            p.k = l.hl.k[r];
            p.n = l.hl.n[r];
            p.K = l.lay.K[r];
            return p;
        };
        auto xh = [&](int X, int sl, int r) { return c_xh.data() + ((size_t) (X * kSlots + sl) * 2 + r) * E; };
        auto xsb = [&](int X, int sl, int r) { return c_xsb.data() + ((size_t) (X * kSlots + sl) * 2 + r) * EB; };
        auto acc = [&](int X, int sl, int r, int q) {
            return c_acc.data() + (((size_t) (X * kSlots + sl) * 2 + r) * GQ + q) * FFh;
        };
        auto xhd = [&](int sl) { return c_xhd.data() + (size_t) sl * FF; };
        auto xsd = [&](int sl) { return c_xsd.data() + (size_t) sl * FB; };
        auto accd = [&](int X, int sl, int q) { return c_accd.data() + ((size_t) (X * kSlots + sl) * DQ + q) * Eh; };
        std::function<void(int)> f[4];
        for (int X = 0; X < NH; ++X)
            f[X] = [&, X](int j) {
                const Ent& en = ents[(size_t) (j / (2 * GQ))];
                const int r = (j / GQ) % 2, q = j % GQ;
                const kc::Exl3Part p = part(en.e, X, r);
                const float* xp[kc::kExl3CpuMaxN];
                float* ap[kc::kExl3CpuMaxN];
                for (int i = 0; i < en.n; ++i) {
                    const int sl = en.slot0 + i;
                    const float* xt = x + (size_t) en.tok[i] * ldx;
                    for (int b = 2 * q; b < 2 * q + 2; ++b)
                        xsb(X, sl, r)[b] = kc::exl3_cpu_prepare_block(p.suh + b * 128, xt + b * 128, xh(X, sl, r) + b * 128);
                    xp[i] = xh(X, sl, r);
                    ap[i] = acc(X, sl, r, q);
                }
                if (en.n == 1) kc::exl3_cpu_rows_acc(p, xp[0], q * 16, (q + 1) * 16, ap[0]);
                else kc::exl3_cpu_rows_acc_n(p, xp, en.n, q * 16, (q + 1) * 16, ap);
            };
        run_nodes(ne * 2 * GQ, f);
        for (int X = 0; X < NH; ++X)
            f[X] = [&, X](int j) {
                const Ent& en = ents[(size_t) (j / GB)];
                const int b = j % GB;
                const kc::Exl3Part pg = part(en.e, X, 0), pu = part(en.e, X, 1), pd = part(en.e, X, 2);
                for (int i = 0; i < en.n; ++i) {
                    const int sl = en.slot0 + i;
                    float y[2][128], a[128], hb[128];
                    for (int r = 0; r < 2; ++r) {
                        for (int c = 0; c < 128; ++c) a[c] = 0.0f;
                        for (int q = 0; q < GQ; ++q) {
                            const float* aq = acc(X, sl, r, q) + b * 128;
                            for (int c = 0; c < 128; ++c) a[c] += aq[c];
                        }
                        double xs = 0.0;
                        for (int k = 0; k < EB; ++k) xs += xsb(X, sl, r)[k];
                        kc::exl3_cpu_band_out(r == 0 ? pg : pu, a, (float) xs, b * 128, y[r]);
                    }
                    for (int c = 0; c < 128; ++c) {
                        float gv = y[0][c], uv = y[1][c];
                        if (lim > 0.0f) {
                            gv = std::min(gv, lim);
                            uv = std::min(std::max(uv, -lim), lim);
                        }
                        hb[c] = gv / (1.0f + std::exp(-gv)) * uv;
                    }
                    const int gb = X * GB + b;
                    xsd(sl)[gb] = kc::exl3_cpu_prepare_block(pd.suh + gb * 128, hb, xhd(sl) + gb * 128);
                }
            };
        run_nodes(ne * GB, f);
        for (int X = 0; X < NH; ++X)
            f[X] = [&, X](int j) {
                const Ent& en = ents[(size_t) (j / DQ)];
                const int q = j % DQ;
                const kc::Exl3Part p = part(en.e, X, 2);
                const float* xp[kc::kExl3CpuMaxN];
                float* ap[kc::kExl3CpuMaxN];
                for (int i = 0; i < en.n; ++i) {
                    xp[i] = xhd(en.slot0 + i);
                    ap[i] = accd(X, en.slot0 + i, q);
                }
                if (en.n == 1) kc::exl3_cpu_rows_acc(p, xp[0], q * 8, (q + 1) * 8, ap[0]);
                else kc::exl3_cpu_rows_acc_n(p, xp, en.n, q * 8, (q + 1) * 8, ap);
            };
        run_nodes(ne * DQ, f);
        for (int X = 0; X < NH; ++X)
            f[X] = [&, X](int j) {
                const Ent& en = ents[(size_t) (j / DB)];
                const int b = j % DB;
                const kc::Exl3Part pd = part(en.e, X, 2);
                for (int i = 0; i < en.n; ++i) {
                    const int sl = en.slot0 + i;
                    float a[128];
                    for (int c = 0; c < 128; ++c) a[c] = 0.0f;
                    for (int q = 0; q < DQ; ++q) {
                        const float* aq = accd(X, sl, q) + b * 128;
                        for (int c = 0; c < 128; ++c) a[c] += aq[c];
                    }
                    double xs = 0.0;
                    for (int k = 0; k < FB; ++k) xs += xsd(sl)[k];
                    kc::exl3_cpu_band_out(pd, a, (float) xs, b * 128, c_yd.data() + (size_t) sl * E + (size_t) X * Eh + b * 128);
                }
            };
        run_nodes(ne * DB, f);
    }

    // ---- the expert cache.  A swap moves a CPU-lane expert (`in`) into the layer's spare VRAM slot and the VRAM expert it
    // replaces (`out`) into the spare host parts - both copies of weights that do not change, made while the model runs
    // (the copy stream, the host's repacking) - and cache_tick switches the tables between windows, so the device's
    // table and the host's view of a layer always agree within a window.  In place (file_experts) `out` needs no copy:
    // the CPU lane reads it from the file again.
    void ram_loop() {   // the RAM tier's moves in: an expert read from the file into a free slot
        for (;;) {
            RamSwap rs;
            {
                std::unique_lock<std::mutex> lk(sw_mu);
                ram_cv.wait(lk, [&] { return quit.load() || !ram_queue.empty(); });
                if (quit.load()) return;
                rs = ram_queue.front();
                ram_queue.pop_front();
            }
            const Layer& l = L[(size_t) rs.layer];
            if (read_mx_file(l, rs.in, ram_slots[(size_t) rs.slot])) {
                for (int r = 0; r < 3; ++r)   // (one copy of it in RAM)
                    os::advise(pk.fds[(size_t) l.mx_file[r]], l.mx_off[r] + (uint64_t) rs.in * l.mx_stride[r],
                               mx_part_bytes(l, r), false);
            } else {
                rs.in = -1;   // (failed: the slot goes back)
            }
            std::lock_guard<std::mutex> lk(sw_mu);
            ram_ready.push_back(rs);
        }
    }

    void cache_loop(SwapBufs& B) {
        for (;;) {
            Swap sw;
            {
                std::unique_lock<std::mutex> lk(sw_mu);
                sw_cv.wait(lk, [&] { return quit.load() || !sw_queue.empty(); });
                if (quit.load()) return;
                sw = sw_queue.front();
                sw_queue.pop_front();
            }
            Layer& l = L[(size_t) sw.layer];
            if (sw.xdst != nullptr) {   // DS4_CROSS_SWAP: into the slot another layer's victim left (no `out` to keep: the file has it)
                swap_in_cross(l, sw, B);
                std::lock_guard<std::mutex> lk(sw_mu);
                sw_ready.push_back(sw);
                continue;
            }
            if (l.lay.fmt == gg::kFmtMXFP4) {   // in: from the file; out: nothing to keep (the file has it)
                swap_in_mx(l, sw, B);
                std::lock_guard<std::mutex> lk(sw_mu);
                sw_ready.push_back(sw);
                continue;
            }
            parts_to_blob(l, l.hh[(size_t) sw.in], B.a);
            if (l.nm == 1) {
                const Dev& d = devs[(size_t) l.dev];
                cudaSetDevice(d.id);
                cudaStream_t cs = B.st[(size_t) l.dev];
                const bool c_in = cudaMemcpyAsync(slot_addr(l, l, l.spare_vram, l.blob), B.a, l.blob, cudaMemcpyHostToDevice, cs) == cudaSuccess;
                bool c_out = true;
                if (!file_experts)
                    c_out = cudaMemcpyAsync(B.b, slot_addr(l, l, l.slot[(size_t) sw.out], l.blob), l.blob,
                                            cudaMemcpyDeviceToHost, cs) == cudaSuccess;
                const bool c_sync = cudaStreamSynchronize(cs) == cudaSuccess;
                if (sw.p2 && !(c_in && c_out && c_sync)) sw.bad = true;   // S9: a failed second-pass copy: the switch is not made (ready pass)
            } else {   // a group: each member's part in, each member's part out
                for (int m = 0; m < l.nm; ++m) {
                    const Layer& x = member(l, m);
                    cudaSetDevice(devs[(size_t) x.dev].id);
                    cudaStream_t cs = B.st[(size_t) x.dev];
                    blob_to_half(l, B.a, m, B.h);
                    cudaMemcpyAsync(x.vram_base + (size_t) l.spare_vram * x.hblob, B.h, x.hblob, cudaMemcpyHostToDevice, cs);
                    cudaStreamSynchronize(cs);
                    if (file_experts) continue;
                    cudaMemcpyAsync(B.h, x.vram_base + (size_t) l.slot[(size_t) sw.out] * x.hblob, x.hblob,
                                    cudaMemcpyDeviceToHost, cs);
                    cudaStreamSynchronize(cs);
                    half_to_blob(l, B.h, m, B.b);
                }
            }
            if (!file_experts)
                for (int X = 0; X < NH; ++X) blob_to_part(l, B.b, X, l.spare_host[(size_t) X]);
            if (check_swaps) {   // DS4_CHECK_SWAPS: both moves against the model file, byte for byte
                std::vector<uint8_t> reg, blob(l.blob), part(l.hl.bytes);
                bool ok = true;
                for (int pass = 0; pass < (file_experts ? 1 : 2); ++pass) {   // (in place: no host copy of `out`)
                    const int e = pass == 0 ? sw.in : sw.out;
                    reg.resize(l.region_bytes[(size_t) e]);
                    pk.read_at(l.region_file[(size_t) e], l.region_off[(size_t) e], reg.size(), reg.data());
                    if (pass == 0) {
                        repack(l, reg.data(), blob.data());
                        std::vector<uint8_t> dev(l.blob);
                        if (l.nm == 1)
                            cudaMemcpy(dev.data(), slot_addr(l, l, l.spare_vram, l.blob), l.blob, cudaMemcpyDeviceToHost);
                        else
                            for (int m = 0; m < l.nm; ++m) {   // (the members' parts, put together again)
                                std::vector<uint8_t> h(member(l, m).hblob);
                                cudaSetDevice(devs[(size_t) member(l, m).dev].id);
                                cudaMemcpy(h.data(), member(l, m).vram_base + (size_t) l.spare_vram * member(l, m).hblob, member(l, m).hblob,
                                           cudaMemcpyDeviceToHost);
                                half_to_blob(l, h.data(), m, dev.data());
                            }
                        for (int r = 0; r < 3; ++r)
                            ok = ok && std::memcmp(dev.data() + l.lay.trellis[r], blob.data() + l.lay.trellis[r], l.piece_bytes[r][0]) == 0 &&
                                 std::memcmp(dev.data() + l.lay.suh[r], blob.data() + l.lay.suh[r], l.piece_bytes[r][1]) == 0 &&
                                 std::memcmp(dev.data() + l.lay.svh[r], blob.data() + l.lay.svh[r], l.piece_bytes[r][2]) == 0;
                    } else {
                        for (int X = 0; X < NH; ++X) {
                            repack_part(l, reg.data(), X, part.data());
                            for (int r = 0; r < 3; ++r) {
                                const size_t tb = (size_t) (l.hl.k[r] / 16) * (l.hl.n[r] / 16) * 32 * l.lay.K[r];
                                ok = ok && std::memcmp(part.data() + l.hl.trellis[r], l.spare_host[(size_t) X] + l.hl.trellis[r], tb) == 0 &&
                                     std::memcmp(part.data() + l.hl.suh[r], l.spare_host[(size_t) X] + l.hl.suh[r], (size_t) l.hl.k[r] * 2) == 0 &&
                                     std::memcmp(part.data() + l.hl.svh[r], l.spare_host[(size_t) X] + l.hl.svh[r], (size_t) l.hl.n[r] * 2) == 0;
                            }
                        }
                    }
                }
                std::fprintf(stderr, "ds4 cache: layer %d expert %d in, %d out: %s\n", l.il, sw.in, sw.out,
                             ok ? "both match the model file" : "MISMATCH");
            }
            std::lock_guard<std::mutex> lk(sw_mu);
            sw_ready.push_back(sw);
        }
    }

    // DS4_CROSS_SWAP's copy: expert sw.in, from its file (a GGUF's MXFP4 by read_mx_file; an in-place EXL3 expert's parts by parts_to_blob), into
    // sw.xdst - a slot no table names (its victim was evicted between windows).  The copy thread's whole part; sw.ok says whether it landed.
    void swap_in_cross(Layer& l, Swap& sw, SwapBufs& B) {
        const double t0 = now_ms();
        bool ok = true;
        if (l.lay.fmt == gg::kFmtMXFP4) {
            ok = read_mx_file(l, sw.in, B.a);
        } else {
            parts_to_blob(l, l.hh[(size_t) sw.in], B.a);
        }
        if (ok) {
            cudaSetDevice(devs[(size_t) l.dev].id);
            cudaStream_t cs = B.st[(size_t) l.dev];
            ok = cudaMemcpyAsync(sw.xdst, B.a, l.blob, cudaMemcpyHostToDevice, cs) == cudaSuccess && cudaStreamSynchronize(cs) == cudaSuccess;
        }
        if (ok && check_swaps) {   // DS4_CHECK_SWAPS: the slot read back and compared with the bytes just read from the file (B.a)
            std::vector<uint8_t> back(l.blob);
            cudaSetDevice(devs[(size_t) l.dev].id);
            const bool got = cudaMemcpy(back.data(), sw.xdst, l.blob, cudaMemcpyDeviceToHost) == cudaSuccess;
            if (!got || std::memcmp(back.data(), B.a, l.blob) != 0) {
                ok = false;
                xs_mismatch.fetch_add(1, std::memory_order_relaxed);
                std::fprintf(stderr, "ds4 cross-swap: layer %d expert %d: BYTE MISMATCH in the slot %p (xptr[%d] of layer %d; it left layer %d)%s\n", l.il, sw.in,
                             (void*) sw.xdst, sw.xidx, l.il, sw.xfrom, got ? "" : " (the read-back failed)");
            }
        }
        sw.ok = ok;
        const double ms = now_ms() - t0;
        const double prev = xs_copy_ms.load(std::memory_order_relaxed);
        xs_copy_ms.store(prev <= 0.0 ? ms : 0.8 * prev + 0.2 * ms, std::memory_order_relaxed);   // (the measured cost of one expert's copy)
    }

    // a GGUF's swap: expert sw.in from the file (copy_mode: its copy) into the spare VRAM slot (each member its part);
    // the expert it replaces goes back to the CPU lane, which reads it from the file's mapping - or (copy_mode, sw.ram)
    // from the layer's spare RAM slot, which it is copied into from VRAM here
    void swap_in_mx(Layer& l, Swap& sw, SwapBufs& B) {
        uint8_t *sw_a = B.a, *sw_b = B.b, *sw_h = B.h;   // (this thread's)
        const std::vector<cudaStream_t>& copy_st = B.st;
        bool ok = copy_mode ? read_mx(l, sw.in, sw_a) : read_mx_file(l, sw.in, sw_a);   // (a copy holds its slot till
                                                                                          // this swap's switch)
        for (int m = 0; m < l.nm && ok; ++m) {
            const Layer& x = member(l, m);
            cudaSetDevice(devs[(size_t) x.dev].id);
            cudaStream_t cs = copy_st[(size_t) x.dev];
            if (l.nm > 1) blob_to_half(l, sw_a, m, sw_h);
            ok = cudaMemcpyAsync(slot_addr(l, x, l.spare_vram, unit(l)), l.nm > 1 ? sw_h : sw_a, unit(l),
                                 cudaMemcpyHostToDevice, cs) == cudaSuccess &&
                 cudaStreamSynchronize(cs) == cudaSuccess;
        }
        if (sw.p2 && !ok) sw.bad = true;   // S9: a failed second-pass read or copy: the switch is not made (ready pass)
        if (sw.ram >= 0) {   // `out` from its VRAM slot (each member its part) into the spare RAM slot
            bool got = ok;
            for (int m = 0; m < l.nm && got; ++m) {
                const Layer& x = member(l, m);
                cudaSetDevice(devs[(size_t) x.dev].id);
                cudaStream_t cs = copy_st[(size_t) x.dev];
                got = cudaMemcpyAsync(l.nm > 1 ? sw_h : sw_b, slot_addr(l, x, l.slot[(size_t) sw.out], unit(l)),
                                      unit(l), cudaMemcpyDeviceToHost, cs) == cudaSuccess &&
                      cudaStreamSynchronize(cs) == cudaSuccess;
                if (got && l.nm > 1) half_to_blob(l, sw_h, m, sw_b);
            }
            if (got) blob_to_ram(l, sw_b, sw.ram);
            else sw.ram = -1;   // (back to the file's pages then)
        } else if (ok && store && l.nm == 1 && l.lay.fmt == gg::kFmtMXFP4 && strata::ds4::store_feature_default(env_tri("DS4_STORE_PUT"), defaults_026())) {
            // `out` goes back to the CPU lane: its blob is in VRAM, so it is copied into a store slot now - the lane would otherwise read it from
            // the SSD and wait for it (1-2 misses a token on the 251 GB R9700 box).  DS4_STORE_PUT=0: off.
            uint8_t* dst = store->put_begin(l.il, sw.out);
            if (dst != nullptr) {
                const Layer& x = member(l, 0);
                cudaSetDevice(devs[(size_t) x.dev].id);
                cudaStream_t cs = copy_st[(size_t) x.dev];
                const bool got = cudaMemcpyAsync(dst, slot_addr(l, x, l.slot[(size_t) sw.out], unit(l)), l.blob, cudaMemcpyDeviceToHost, cs) ==
                                     cudaSuccess &&
                                 cudaStreamSynchronize(cs) == cudaSuccess;
                store->put_done(l.il, sw.out, got);
            }
        }
        if (check_swaps) {   // DS4_CHECK_SWAPS: the slot (and `out`'s RAM copy) against the model file, byte for byte
            std::vector<uint8_t> dev(l.blob), h(unit(l)), file(l.blob);
            for (int m = 0; m < l.nm && ok; ++m) {
                const Layer& x = member(l, m);
                cudaSetDevice(devs[(size_t) x.dev].id);
                cudaMemcpy(l.nm > 1 ? h.data() : dev.data(), slot_addr(l, x, l.spare_vram, unit(l)), unit(l),
                           cudaMemcpyDeviceToHost);
                if (l.nm > 1) half_to_blob(l, h.data(), m, dev.data());
            }
            ok = ok && read_mx_file(l, sw.in, file.data());
            for (int r = 0; r < 3 && ok; ++r)
                ok = std::memcmp(dev.data() + l.lay.trellis[r], file.data() + l.lay.trellis[r], mx_part_bytes(l, r)) == 0;
            bool ok_out = true;
            if (sw.ram >= 0) {
                ok_out = read_mx_file(l, sw.out, file.data());
                ram_to_blob(l, sw.ram, dev.data());
                for (int r = 0; r < 3 && ok_out; ++r)
                    ok_out = std::memcmp(dev.data() + l.lay.trellis[r], file.data() + l.lay.trellis[r], mx_part_bytes(l, r)) == 0;
            }
            std::fprintf(stderr, "ds4 cache: layer %d expert %d in, %d out%s: %s\n", l.il, sw.in, sw.out,
                         sw.ram >= 0 ? " (into RAM)" : "", ok && ok_out ? "matches the model file" : "MISMATCH");
        } else if (!ok) {
            std::fprintf(stderr, "ds4 cache: layer %d expert %d: the move into VRAM failed\n", l.il, sw.in);
        }
    }

    // after a chunked prompt: the expert cache catches up with what the prompt picked at once - a window prompt gets
    // its swaps one tick at a time over its hundreds of windows, a chunked one has a single tick - so the decode that
    // follows finds the hot experts in VRAM.  Rounds of the ordinary swap rule (the hottest CPU-lane pick of each layer
    // in, its coldest VRAM expert out) until nothing is worth moving or DS4_SETTLE_MS (6000) is spent
    void cache_settle() {
        if (!o.expert_cache || cache_ths.empty()) return;
        static const double budget = env_f("DS4_SETTLE_MS", 6000.0f);
        if (budget <= 0.0) return;
        const double t0 = now_ms();
        const int64_t s0 = st.swaps;
        while (now_ms() - t0 < budget) {
            for (Layer& l : L) {
                if (l.mtp || l.spare_vram < 0 || l.swap_pending) continue;
                l.cpu_hits.clear();
                for (int e = 0; e < l.n_exp; ++e)
                    if (l.slot[(size_t) e] < 0 && l.heat[(size_t) e] >= 2.0f) l.cpu_hits.push_back(e);
            }
            cache_tick_swaps(0);
            if (sw_inflight == 0) break;   // (nothing queued: every layer's best CPU-lane expert is not hotter than its coldest VRAM one)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        // The RAM store's preload after a chunked prompt is off by default: measured on Strix Halo (code fixture, prompt +
        // 256 tokens, 3 runs a side) it costs the prompt 4.7 s and the decode that follows gains nothing (13.9/14.4 s with it
        // against 14.2 s without).  The swaps above are what the decode actually uses; DS4_SETTLE_STORE=1 restores it.
        if (store && env_f("DS4_SETTLE_STORE", strata::ds4::settle_store_default(defaults_026())) != 0.0f) {   // the RAM store too: a window prompt fills it through the CPU
            // lane's picks, a chunked one streams past it - the hottest CPU-lane experts of the prompt into its free slots
            // (copy_mode: an expert already in the CPU lane's RAM copy gains nothing from a second copy of the same bytes -
            // measured on the R9700 12 GB cell: 4152 such experts, 40 GB read at 6.4 GB/s, 6.2 s of an 8K prompt, 0.0 store
            // hits in the decode after it; the VRAM swaps above already read them from the copy)
            std::vector<std::pair<float, std::pair<int, int>>> hot;
            for (const Layer& l : L) {
                if (l.mtp) continue;
                for (int e = 0; e < l.n_exp; ++e)
                    if (l.slot[(size_t) e] < 0 && !(strata::ds4::settle_skips_copy_experts(defaults_026()) && copy_mode && !l.ram.empty() && l.ram[(size_t) e] >= 0) &&
                        l.heat[(size_t) e] >= 4.0f) hot.push_back({l.heat[(size_t) e], {l.il, e}});
            }
            std::sort(hot.begin(), hot.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            std::vector<std::pair<int, int>> list;
            for (const auto& h : hot) {
                if (list.size() >= store->slots_max()) break;
                list.push_back(h.second);
            }
            const double ts = now_ms();
            const size_t n = store->preload(list, 0);
            if (o.verbose) std::fprintf(stderr, "ds4: RAM store: %zu hot experts read after the prompt (%.0f ms)\n", n, now_ms() - ts);
        }
        if (o.verbose && st.swaps > s0)
            std::fprintf(stderr, "ds4: expert cache: %lld swaps after the prompt (%.0f ms)\n", (long long) (st.swaps - s0),
                         now_ms() - t0);
    }
    // (STRATA_PROMPT_TAIL; the host, after a chunked pass that read every layer of its last chunk, of T tokens) that chunk's
    // routing into the heat and the next lend plan's order (see the members); cold: its experts not in VRAM now.  A Stop that
    // arrived meanwhile: nothing
    void tail_seed(int T, std::vector<std::pair<int, int>>& cold) {
        tail_k = -1;
        if (cancel && cancel()) return;
        const float keep = 1.0f - c_decay;   // (<= 1e-3, as main: no steady state, the heat as it is)
        tail_rate.assign(tail_n.size(), 0.0f);
        for (int il = 0; il < g.nl; ++il) {
            Layer& l = L[(size_t) il];
            const int rows = tail_rows[(size_t) il];
            for (int e = 0; rows > 0 && e < l.n_exp; ++e) {
                const size_t j = (size_t) il * g.n_exp + e;
                if (tail_n[j] <= 0.0f) continue;
                tail_rate[j] = tail_n[j] / (float) rows;
                if (keep > 1e-3f) l.heat[(size_t) e] += tail_rate[j] * (float) kDecayTokens / keep;
                if (l.slot[(size_t) e] < 0) cold.push_back({il, e});
            }
        }
        tail_tok = T;
        tail_cold = cold.size();
    }
    // (STRATA_PROMPT_TAIL) the request's line, after the prompt's last run and its lend plan
    void tail_report() {
        if (!tail_on) return;
        if (tail_tok > 0)
            std::fprintf(stderr, "ds4: prompt tail: %d tokens, %zu experts not in VRAM among those they routed to; heat %s; %zu of them in "
                                 "VRAM after the settle, %zu planned to be lent%s\n",
                         tail_tok, tail_cold, 1.0f - c_decay > 1e-3f ? "seeded" : "not seeded (DS4_CACHE_DECAY)", tail_vram, tail_lent,
                         lend_on && lend_ring ? " (the arena is the ring's: no fixed plan)" : "");
        else
            std::fprintf(stderr, "ds4: prompt tail: none (the prompt's last run was not a chunked pass, or it was stopped or failed)\n");
        tail_tok = 0;
    }
    void cache_tick(int T) {
        cache_tick_swaps(T);
        store_sync();
        store_watch();
        tail_adapt();   // (STRATA_LA_TAIL_READ=3: the read threshold from the store's queue; host thread)
        if (pcie_on) pcie_window();   // (DS4_PCIE_BALANCE: the uses ended, the fits, the store's residency)
        residency_write();
    }
    // STRATA_RESIDENCY_FILE=<path> (the server sets it for the Monitor's experts map; Strata-HotRod's format v 1): at most every 2 s,
    // between windows, one JSON snapshot of which trunk experts are in VRAM - a character per expert, 0 not on the card, 1 on it and
    // cold, 2 warm, 3 hot - written aside and renamed.  Heat here is the cache's own (+1 a use, x DS4_CACHE_DECAY every 256 tokens:
    // about ten times the uses of the last 256 tokens), so cold is under 10 (less than one use in 256 tokens) and hot 40 or more.
    void residency_write() {
        static const char* file = std::getenv("STRATA_RESIDENCY_FILE");
        if (file == nullptr || file[0] == '\0') return;
        static auto last = std::chrono::steady_clock::now() - std::chrono::hours(1);
        const auto now = std::chrono::steady_clock::now();
        if (now - last < std::chrono::seconds(2)) return;
        last = now;
        std::string js = "{\"v\":1,\"time\":" + std::to_string((long long) std::time(nullptr)) + ",\"layers\":" + std::to_string(g.nl) +
                         ",\"experts\":" + std::to_string(g.n_exp) + ",\"round\":0,\"swaps\":" + std::to_string((long long) st.swaps) +
                         ",\"quality_swaps\":0,\"rows\":[";
        long long n_res = 0;
        for (int il = 0; il < g.nl; ++il) {
            const Layer& l = L[(size_t) il];
            js += il ? ",\"" : "\"";
            for (int e = 0; e < g.n_exp; ++e) {
                const bool in = e < (int) l.slot.size() && l.slot[(size_t) e] >= 0;
                const float h = e < (int) l.heat.size() ? l.heat[(size_t) e] : 0.0f;
                n_res += in;
                // 6 Nov: the states beside the card, most telling first: 7 in a ring slot (copied ahead), 4 masked (DS4_MASK), 6 kept
                // fast by the balance, 5 soft-masked by it, 8 in the RAM store, 0 only on the drive ('1'-'3' unchanged: on the card)
                char c = '0';
                if (in) c = h < 10.0f ? '1' : h < 40.0f ? '2' : '3';
                else if (il < (int) ring_own.size() && e < (int) ring_own[(size_t) il].size() && ring_own[(size_t) il][(size_t) e] >= 0) c = '7';
                else if (!mask_host.empty() && mask_host[(size_t) il * g.n_exp + (size_t) e]) c = '4';
                else {
                    const int bs = bal_on && bal_state ? bal_state[(size_t) il * g.n_exp + (size_t) e].load(std::memory_order_relaxed) : 0;
                    if (bs > 0) c = '6';
                    else if (bs < 0) c = '5';
                    else if (store && store->find(il, e) >= 0) c = '8';
                }
                js += c;
            }
            js += '"';
        }
        js += "],\"resident\":" + std::to_string(n_res) + "}";
        const std::string tmp = std::string(file) + ".tmp";   // (the name the server's cleanup knows: an engine that ends mid-write)
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            f << js;
        }
        std::error_code ec;
        std::filesystem::rename(tmp, file, ec);
    }
    // the RAM store gives chunks back when the PC runs short and takes them back when it is free again (Qwen's guard, ported: the same
    // floor, margin, band and refill accounting; the unit is a store chunk). Checked at each request's start (request_begin) and every 16
    // windows (store_watch). DS4_STORE_WATCH=0 turns all of it off; DS4_STORE_HEADROOM_GB pins the reserve (no learning).
    static bool store_watch_on() {
        static const bool on = [] {
            const char* v = std::getenv("DS4_STORE_WATCH");
            return v == nullptr || *v == '\0' || std::atoi(v) != 0;
        }();
        return on;
    }
    // the margin is known once this start measured two requests or the file held one; until then the legacy 4 GB mark (12 GB reserve)
    bool store_margin_known() const { return store_rr_learn_ && (store_rr_margin_loaded_ || rw_measured_ >= 2); }
    // low = floor + margin (the RAM that must stay available); below it the store gives back, above low + band (with chunks given back) it takes back
    uint64_t store_low_bytes() const {
        if (!store_margin_known()) return 4ull << 30;
        return (uint64_t) (kRamFloorMib + store_rr_margin_) << 20;
    }
    // the band: the margin once measured (two requests, or a margin > 0), else what the last give-back had to release (Qwen's G5)
    uint64_t store_band_bytes() const {
        return (rw_measured_ >= 2 || store_rr_margin_ > 0) ? (uint64_t) store_rr_margin_ << 20 : rw_last_given_;
    }
    uint64_t store_gone_bytes() const {   // the given-back RAM not taken back yet (Qwen's free places)
        return store ? (uint64_t) store->gone_chunks() * store->chunk_bytes() : 0;
    }
    // below low: chunks given back, the deficit rounded up to whole chunks; above low + band with chunks given back: the excess, in whole chunks, taken back
    void store_guard() {
        if (!store) return;
        const uint64_t avail = ram_avail();
        if (avail == ~uint64_t{0}) return;
        const uint64_t low = store_low_bytes(), band = store_band_bytes(), chunk = std::max<uint64_t>(store->chunk_bytes(), 1ull << 20);
        if (avail < low) {
            const uint64_t deficit = low - avail;
            const size_t want = (size_t) ((deficit + chunk - 1) / chunk);
            size_t coldest = 0;
            double use = 0.0;
            const size_t n = store->shrink_chunks(want, &coldest, &use);
            rw_last_given_ = (uint64_t) n * chunk;
            const uint64_t after = ram_avail();
            std::fprintf(stderr, "ds4: RAM below the floor plus margin (%.2f GiB available, floor + margin %.2f): the RAM store gave back %.2f GiB "
                                 "(%zu chunks, %.2f GiB available now)\n",
                         avail / 1073741824.0, low / 1073741824.0, rw_last_given_ / 1073741824.0, n,
                         after == ~uint64_t{0} ? 0.0 : after / 1073741824.0);
        } else if (avail > low + band && store->gone_chunks() > 0) {
            const uint64_t budget = avail - (low + band);
            const size_t want = (size_t) (budget / chunk);
            if (want == 0) return;
            const size_t took = store->regrow_chunks(want);
            if (took == 0) return;
            rw_unparked_ += (uint64_t) took * chunk;
            if (store->gone_chunks() == 0) rw_last_given_ = 0;   // nothing given back: the band is measured again
            std::fprintf(stderr, "ds4: RAM above the floor plus margin (%.2f GiB available, floor + margin %.2f): %.2f GiB of RAM store chunks "
                                 "back (%.2f GiB still given back)\n",
                         avail / 1073741824.0, low / 1073741824.0, (double) took * chunk / 1073741824.0,
                         store_gone_bytes() / 1073741824.0);
        }
    }
    void store_watch() {
        if (!store || !store_watch_on()) return;
        static int tick = 0;
        if (++tick % 16 != 0) return;
        store_guard();
    }

    // ======================= S6: DS4_CROSS_SWAP / DS4_SLOT_SHARE (both opt-in, default off; design: docs/S6-cross-layer-swap-ds.md) =======================
    // The VRAM slots follow the layers' NON-SKIPPABLE misses (a pick the CPU lane / PCIe computes exactly, as a share of the layer's picks;
    // a skipped low-weight pick is free).  A layer's factor = its share over the mean of the layers' shares, clamped; swaps rank experts by
    // heat x factor; a cross-layer swap evicts a victim of ANOTHER layer and copies the candidate into the slot it left (that slot is then
    // named by the receiver's Layer::xptr, slot index n_slots + k - see slot_addr).  DS4_SLOT_SHARE=1 alone: the counters, the factors, the log
    // and the layout file (the next start gives the layers slots in proportion), no slot moves.  DS4_CROSS_SWAP=1: also the moves.
    const bool xs_cross_req = env_f("DS4_CROSS_SWAP", 1.0f) != 0.0f;   // (default ON; =0 off; it refuses by itself where it cannot run: ring, lend, ...)
    const bool xs_share_req = env_f("DS4_SLOT_SHARE", 1.0f) != 0.0f;   // (default ON; =0 off)
    const bool xs_any = xs_cross_req || xs_share_req;
    const int xs_picks_real = std::max(1, (int) env_f("DS4_XS_PICKS", 4000.0f));      // a layer's factor is real after this many counted picks
    const float xs_budget_frac = env_f("DS4_XS_BUDGET", 0.10f);                       // the copies' share of a window's time
    const float xs_clamp_lo = env_f("DS4_XS_CLAMP_LO", 0.5f), xs_clamp_hi = env_f("DS4_XS_CLAMP_HI", 2.0f);   // factors AND a layer's count / the mean
    const int xs_idle_max = std::max(1, (int) env_f("DS4_XS_IDLE", 6.0f));            // calm looks (room to move, nothing moved) before it settles
    const float xs_wake_frac = env_f("DS4_XS_WAKE", 0.10f);                           // a layer's factor moving this much wakes a settled state
    const float xs_tol_frac = env_f("DS4_XS_TOL", 0.05f);                             // a layer within this share of the mean (and 2 slots) of its target is on it
    const int xs_probe = std::max(1, (int) env_f("DS4_XS_PROBE", 4.0f));              // swaps a round until the copy time is measured
    static constexpr uint32_t kXsSampleEvery = 16, kXsWakeEvery = 64, kXsLogEvery = 1024, kXsSaveEvery = 4096;
    static constexpr uint32_t kXsHalveAt = 1u << 22;                                   // a layer's counters halve when its picks pass this
    std::atomic<bool> xs_count{false};     // the serve lanes count picks (read by them; set by cache_tick_swaps)
    bool xs_inited = false, xs_active = false, xs_settled = false;
    int xs_n_elig = 0;
    size_t xs_unit = 0;                    // the one slot size the moves work in
    std::vector<char> xs_elig;             // [layer] may give and take slots
    std::unique_ptr<std::atomic<uint32_t>[]> xs_pick, xs_miss;   // [layer] counted picks / non-skippable misses
    std::vector<float> xs_fac, xs_fac_settled, xs_w_used, xs_w_written;
    bool xs_w_loaded = false;
    std::string ring_lend_why;
    std::vector<uint8_t*> xs_pool;         // slots whose copy failed: no table names them; the next receiver takes one
    std::atomic<double> xs_copy_ms{0.0};
    std::atomic<int64_t> xs_mismatch{0};   // DS4_CHECK_SWAPS: cross-layer copies whose bytes differed from the file's
    double xs_win_ms = 0.0;
    std::chrono::steady_clock::time_point xs_last{};
    uint32_t xs_round = 0;
    int xs_idle = 0;
    int64_t xs_moved = 0, xs_moved_period = 0, xs_errors = 0, xs_noidx = 0, xs_refused_pairs = 0;

    std::string xs_layout_path() const { return o.profile.empty() ? std::string() : o.profile + ".slots"; }
    // the saved layout weights ("LLW1", n layers, n floats; ratios, mean 1): the shape the next start gives the layers' slots
    void xs_layout_load() {
        if (xs_w_loaded) return;
        xs_w_loaded = true;
        const std::string path = xs_layout_path();
        if (path.empty()) return;
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (f == nullptr) return;
        uint32_t mg = 0, n = 0;
        std::vector<float> w((size_t) g.nl, 1.0f);
        bool ok = std::fread(&mg, 4, 1, f) == 1 && std::fread(&n, 4, 1, f) == 1 && mg == 0x31574c4cu && n == (uint32_t) g.nl &&
                  std::fread(w.data(), 4, (size_t) g.nl, f) == (size_t) g.nl;
        std::fclose(f);
        for (float x : w) ok = ok && std::isfinite(x) && x >= 0.1f && x <= 10.0f;
        if (!ok) {
            std::fprintf(stderr, "ds4: DS4_SLOT_SHARE: %s is not this model's layout file: ignored\n", path.c_str());
            return;
        }
        xs_w_used = w;
        xs_w_written = w;
    }
    // load time, after a group's per-layer counts are final: the layers of one slot size share the group's slots in proportion to the saved
    // weights (between lo and hi x the mean, never above the layer's experts); the total is kept, so the bytes are the same
    void xs_layout_apply(int gi, const std::function<double(const Layer&)>& uc) {
        {   // DS4_XS_SELFTEST=1: the pure target / pairing code on a built-in example (once, at the first group's placement); =2 also ends the process
            static bool st_done = false;
            const char* st = std::getenv("DS4_XS_SELFTEST");
            if (!st_done && st != nullptr && std::atoi(st) != 0) {
                st_done = true;
                const bool pass = xs_selftest();
                if (std::atoi(st) >= 2) std::exit(pass ? 0 : 1);
            }
        }
        if (!xs_any) return;
        xs_layout_load();
        if (xs_w_used.empty()) return;
        std::vector<Layer*> S;
        double u0 = -1.0;
        for (Layer& l : L) {
            if (l.grp != gi || l.mtp || l.cpu_only || l.il >= g.nl || l.n_vram <= 0) continue;
            const double u = uc(l);
            if (u0 < 0.0) u0 = u;
            if (u == u0) S.push_back(&l);
        }
        if (S.size() < 2) return;
        long tot = 0;
        for (Layer* l : S) tot += l->n_vram;
        const double mean = (double) tot / (double) S.size();
        if (mean < 4.0) return;
        double wm = 0.0;
        for (Layer* l : S) wm += xs_w_used[(size_t) l->il];
        wm /= (double) S.size();
        std::vector<double> t(S.size()), cap(S.size());
        std::vector<char> fixed(S.size(), 0);
        for (size_t i = 0; i < S.size(); ++i) {
            t[i] = mean * xs_w_used[(size_t) S[i]->il] / wm;
            cap[i] = std::min((double) S[i]->n_exp, (double) xs_clamp_hi * mean);
        }
        for (int round = 0; round < 12; ++round) {   // clamp, fix the clamped, spread the rest over the others, repeat
            double fsum = 0.0, wfree = 0.0;
            for (size_t i = 0; i < S.size(); ++i) {
                if (fixed[i]) fsum += t[i];
                else wfree += xs_w_used[(size_t) S[i]->il];
            }
            bool changed = false;
            for (size_t i = 0; i < S.size(); ++i) {
                if (fixed[i]) continue;
                const double v = ((double) tot - fsum) * xs_w_used[(size_t) S[i]->il] / std::max(1e-9, wfree);
                const double lo = (double) xs_clamp_lo * mean;
                if (v < lo) { t[i] = lo; fixed[i] = 1; changed = true; }
                else if (v > cap[i]) { t[i] = cap[i]; fixed[i] = 1; changed = true; }
                else t[i] = v;
            }
            if (!changed) break;
        }
        std::vector<int> n(S.size());
        long sum = 0;
        for (size_t i = 0; i < S.size(); ++i) { n[i] = std::max(1, (int) std::floor(t[i])); sum += n[i]; }
        while (sum < tot) {   // the remainder to the largest fractions that still have room
            int bi = -1;
            double bf = -1.0;
            for (size_t i = 0; i < S.size(); ++i)
                if ((double) n[i] + 1.0 <= cap[i] + 1e-9 && t[i] - n[i] > bf) { bf = t[i] - n[i]; bi = (int) i; }
            if (bi < 0) break;
            ++n[(size_t) bi];
            ++sum;
        }
        if (sum > tot) return;   // (never more bytes than before)
        int mn = 1 << 30, mx = 0;
        for (size_t i = 0; i < S.size(); ++i) {
            S[i]->n_vram = n[i];
            mn = std::min(mn, n[i]);
            mx = std::max(mx, n[i]);
        }
        std::fprintf(stderr, "ds4: DS4_SLOT_SHARE: group %d: %zu layers of one slot size got their VRAM experts by the saved layout weights: %d..%d each (mean %.1f), %ld of %ld places used\n",
                     gi, S.size(), mn, mx, mean, sum, tot);
    }
    // write the next start's weights: used x sqrt(factor), damped, mean 1; whole-or-nothing (a temp file, then rename); nothing when no layer moves 3%
    void xs_layout_save(const std::vector<float>& fac) {
        const std::string path = xs_layout_path();
        if (path.empty() || xs_elig.empty()) return;
        const size_t NL = xs_elig.size();
        std::vector<float> nx(NL, 1.0f);
        double sum = 0.0;
        int cnt = 0;
        for (size_t il = 0; il < NL; ++il) {
            if (!xs_elig[il]) continue;
            const float u = xs_w_used.size() == NL ? xs_w_used[il] : 1.0f;
            nx[il] = std::min(3.0f, std::max(0.5f, u * std::sqrt(std::max(0.01f, fac[il]))));
            sum += nx[il];
            ++cnt;
        }
        if (cnt == 0) return;
        for (size_t il = 0; il < NL; ++il)
            if (xs_elig[il]) nx[il] = (float) (nx[il] / (sum / cnt));
        double mv = 1.0;
        if (xs_w_written.size() == NL) {
            mv = 0.0;
            for (size_t il = 0; il < NL; ++il) mv = std::max(mv, (double) std::fabs(nx[il] - xs_w_written[il]) / std::max(1e-3, (double) xs_w_written[il]));
        }
        if (mv <= 0.03) return;
        const std::string tmp = path + ".tmp";
        std::FILE* f = std::fopen(tmp.c_str(), "wb");
        bool ok = f != nullptr;
        const uint32_t mg = 0x31574c4cu, n = (uint32_t) NL;
        if (ok) ok = std::fwrite(&mg, 4, 1, f) == 1 && std::fwrite(&n, 4, 1, f) == 1 && std::fwrite(nx.data(), 4, NL, f) == NL;
        if (f != nullptr) ok = std::fclose(f) == 0 && ok;
        std::error_code ec;
        if (ok) std::filesystem::rename(tmp, path, ec);
        if (!ok || ec) {
            std::error_code rm;
            std::filesystem::remove(tmp, rm);
            std::fprintf(stderr, "ds4: DS4_SLOT_SHARE: could not write %s (the file is unchanged)\n", path.c_str());
        } else {
            xs_w_written = nx;
        }
    }
    // first tick: which layers take part, the counters, and whether the moves can run at all (else say once why not)
    void xs_init() {
        xs_inited = true;
        const size_t NL = (size_t) g.nl;
        xs_pick = std::make_unique<std::atomic<uint32_t>[]>(NL);
        xs_miss = std::make_unique<std::atomic<uint32_t>[]>(NL);
        xs_elig.assign(NL, 0);
        xs_fac.assign(NL, 1.0f);
        const Layer* ref = nullptr;
        for (const Layer& l : L)
            if (!l.mtp && !l.cpu_only && l.il < g.nl && l.n_slots > 0 && !l.slot.empty() && l.nm == 1) { ref = &l; break; }
        if (ref != nullptr) {
            xs_unit = unit(*ref);
            for (const Layer& l : L)
                if (!l.mtp && !l.cpu_only && l.il < g.nl && l.n_slots > 0 && !l.slot.empty() && l.nm == 1 && unit(l) == xs_unit &&
                    l.blob == ref->blob && l.lay.fmt == ref->lay.fmt && l.dev == ref->dev) {
                    xs_elig[(size_t) l.il] = 1;
                    ++xs_n_elig;
                }
        }
        xs_count.store(true, std::memory_order_release);   // (the counters run for DS4_SLOT_SHARE alone as well)
        if (!xs_cross_req) {
            std::fprintf(stderr, "ds4: DS4_SLOT_SHARE: counting each layer's non-skippable misses (%d layers take part); no slot moves between layers (DS4_CROSS_SWAP unset)\n", xs_n_elig);
            return;
        }
        const char* why = nullptr;
        bool any_group = false;
        for (const Layer& l : L) any_group = any_group || (!l.mtp && l.nm > 1);
        if (ref == nullptr || xs_n_elig < 2) why = "fewer than two layers share one slot size";
        else if (devs.size() != 1) why = "more than one GPU";
        else if (any_group) why = "a layer is split over a group of GPUs";
        else if (ring_on || lend_on) {
            ring_lend_why = std::string("blocked by ") + (ring_on ? "DS4_RING (its table entries name slots)" : "") + (ring_on && lend_on ? " and by " : "") +
                            (lend_on ? "DS4_LEND (its arena lends the slots)" : "") + ": in the ring/lend configuration this feature does not run";
            why = ring_lend_why.c_str();
        } else if (copy_mode) why = "the RAM tier holds copies (copy_mode)";
        else if (ref->lay.fmt != gg::kFmtMXFP4 && !file_experts) why = "the CPU lane's experts are not read in place from the files (no host copy to give a victim back to)";
        if (why != nullptr) {
            std::fprintf(stderr, "ds4: DS4_CROSS_SWAP: refused (%s): every layer keeps its slots\n", why);
            return;
        }
        double mean = 0.0;
        for (const Layer& l : L)
            if (l.il < g.nl && xs_elig[(size_t) l.il]) mean += l.n_slots;
        mean /= xs_n_elig;
        const size_t cap = (size_t) std::ceil((double) xs_clamp_hi * mean) + 4;
        for (Layer& l : L)
            if (l.il < g.nl && xs_elig[(size_t) l.il]) l.xptr.assign(cap, nullptr);   // (sized once: the copy threads read entries, never a reallocation)
        xs_active = true;
        std::fprintf(stderr, "ds4: DS4_CROSS_SWAP: on: %d layers of one slot size (%.2f MB) trade slots; factors clamp %.2g..%.2g, copies at most %.0f%% of a window, "
                             "%d calm looks to settle, %d picks a layer for a real factor%s\n",
                     xs_n_elig, (double) xs_unit / 1e6, (double) xs_clamp_lo, (double) xs_clamp_hi, 100.0 * xs_budget_frac, xs_idle_max, xs_picks_real,
                     xs_share_req ? "" : " (DS4_SLOT_SHARE unset: the factors still drive the moves)");
    }
    // each eligible layer's factor (its non-skippable miss share over the mean share, clamped); returns how many layers had enough picks
    int xs_factors(std::vector<float>& f, std::vector<double>* shares) {
        const size_t NL = xs_elig.size();
        f.assign(NL, 1.0f);
        std::vector<double> sh(NL, -1.0);
        double sum = 0.0;
        int inf = 0;
        for (size_t il = 0; il < NL; ++il) {
            if (!xs_elig[il]) continue;
            const uint32_t p = xs_pick[il].load(std::memory_order_relaxed), m = xs_miss[il].load(std::memory_order_relaxed);
            if (p >= kXsHalveAt) {   // (older picks count less)
                xs_pick[il].fetch_sub(p / 2, std::memory_order_relaxed);
                xs_miss[il].fetch_sub(m / 2, std::memory_order_relaxed);
            }
            if (p >= (uint32_t) xs_picks_real) {
                sh[il] = (double) std::min(m, p) / (double) p;
                sum += sh[il];
                ++inf;
            }
        }
        if (inf > 0 && sum > 0.0) {
            const double mean = sum / inf;
            for (size_t il = 0; il < NL; ++il)
                if (sh[il] >= 0.0) f[il] = (float) std::min((double) xs_clamp_hi, std::max((double) xs_clamp_lo, sh[il] / mean));
        }
        if (shares != nullptr) *shares = sh;
        return inf;
    }
    int xs_resident(const Layer& l) const {
        int n = 0;
        for (int e = 0; e < l.n_exp; ++e) n += l.slot[(size_t) e] >= 0;
        return n;
    }
    // a cross-layer swap's table work, between windows: the victim (layer vb, expert vo) leaves its layer - its slot is free - or a pooled slot is
    // taken (vb < 0); the candidate's copy is queued into that slot.  Returns false (nothing changed) when the receiver has no free xptr entry.
    bool xs_queue(int la, int in, int vb, int vo) {
        Layer& A = L[(size_t) la];
        int xi = -1;
        for (size_t k = 0; k < A.xptr.size(); ++k)
            if (A.xptr[k] == nullptr) { xi = (int) k; break; }
        if (xi < 0) { ++xs_noidx; return false; }
        uint8_t* dst = nullptr;
        if (vb < 0) {
            dst = xs_pool.back();
            xs_pool.pop_back();
        } else {
            Layer& B = L[(size_t) vb];
            const int iv = B.slot[(size_t) vo];
            dst = slot_addr(B, B, iv, B.blob);
            if (iv >= B.n_slots) B.xptr[(size_t) (iv - B.n_slots)] = nullptr;   // (the entry is free; the slot is the receiver's now)
            B.slot[(size_t) vo] = -1;
            if (B.lay.fmt == gg::kFmtMXFP4) {   // (the file has it: the CPU lane reads it there)
                B.host[(size_t) vo] = (uint8_t*) mx_mat(B, vo, 0);
            } else {
                B.hh[(size_t) vo] = {file_part(B, vo), nullptr, nullptr, nullptr};
                B.host[(size_t) vo] = B.hh[(size_t) vo][0];
            }
            B.tab_pin[1] = 0ull;
            cudaSetDevice(devs[(size_t) B.dev].id);   // (stream order: before the next window the victim's table entry is 0 - the CPU lane computes it)
            cudaMemcpyAsync(B.vram_tab + vo, &B.tab_pin[1], 8, cudaMemcpyHostToDevice, devs[(size_t) B.dev].st);
            // the copy thread's stream knows nothing of this one: wait here until the entry is 0 and no earlier window still reads the victim's
            // bytes (between windows the stream is idle, so this costs nothing; same-layer swaps rely on the same quiet but copy later)
            cudaStreamSynchronize(devs[(size_t) B.dev].st);
        }
        A.xptr[(size_t) xi] = dst;
        A.swap_pending = true;
        ++sw_inflight;
        Swap sw;
        sw.layer = la;
        sw.in = in;
        sw.out = -1;
        sw.xdst = dst;
        sw.xidx = xi;
        sw.xfrom = vb;
        {
            std::lock_guard<std::mutex> lk(sw_mu);
            sw_queue.push_back(sw);
        }
        return true;
    }
    // a cross-layer copy landed (cache_tick_swaps, between windows): the receiver's tables switch to the new slot, or on a failed copy the slot
    // goes to the pool (nothing names it, the expert stays on the CPU lane) and the error is counted
    void xs_finish(const Swap& sw) {
        Layer& l = L[(size_t) sw.layer];
        l.swap_pending = false;
        --sw_inflight;
        if (!sw.ok || l.slot[(size_t) sw.in] >= 0) {
            l.xptr[(size_t) sw.xidx] = nullptr;
            xs_pool.push_back(sw.xdst);
            if (!sw.ok) {
                ++xs_errors;
                std::fprintf(stderr, "ds4 cross-swap: layer %d expert %d: the move into a slot of layer %d failed; the slot is pooled for the next move\n", l.il, sw.in, sw.xfrom);
            }
            return;
        }
        if (!l.ram.empty() && l.ram[(size_t) sw.in] >= 0) {   // (in VRAM now: its RAM slot for the next hottest)
            ram_free.push_back(l.ram[(size_t) sw.in]);
            l.ram[(size_t) sw.in] = -1;
        }
        l.slot[(size_t) sw.in] = l.n_slots + sw.xidx;
        if (!l.zc.empty() && l.zc[(size_t) sw.in]) {   // (VRAM's now: not the store's to compute any more)
            l.zc[(size_t) sw.in] = 0;
            if (l.zc_tab != nullptr) {
                cudaSetDevice(devs[0].id);
                cudaMemsetAsync(l.zc_tab + sw.in, 0, 8, devs[0].st);
            }
            store->unmark(l.il, sw.in);
        }
        set_vm(l, sw.in, l.slot[(size_t) sw.in]);
        l.hh[(size_t) sw.in] = {nullptr, nullptr, nullptr, nullptr};
        l.host[(size_t) sw.in] = nullptr;
        const Dev& dm = devs[(size_t) l.dev];
        l.tab_pin[0] = (unsigned long long) sw.xdst;
        cudaSetDevice(dm.id);
        cudaMemcpyAsync(l.vram_tab + sw.in, &l.tab_pin[0], 8, cudaMemcpyHostToDevice, dm.st);
        ++st.swaps;
        ++xs_moved;
        ++xs_moved_period;
    }
    void xs_log() {
        const size_t NL = xs_elig.size();
        int mn = 1 << 30, mx = 0;
        double tot = 0.0;
        int nres = 0;
        for (size_t il = 0; il < NL; ++il) {
            if (!xs_elig[il]) continue;
            const int r = xs_resident(L[il]);
            mn = std::min(mn, r);
            mx = std::max(mx, r);
            tot += r;
            ++nres;
        }
        std::vector<float> f;
        std::vector<double> sh;
        const int inf = xs_factors(f, &sh);
        double smin = 1e30, smax = -1.0;
        float fmin = 1e30f, fmax = 0.0f;
        for (size_t il = 0; il < NL; ++il) {
            if (!xs_elig[il] || sh[il] < 0.0) continue;
            smin = std::min(smin, sh[il]);
            smax = std::max(smax, sh[il]);
            fmin = std::min(fmin, f[il]);
            fmax = std::max(fmax, f[il]);
        }
        if (inf == 0) { smin = smax = 0.0; fmin = fmax = 1.0f; }
        std::fprintf(stderr,
                     "ds4 cross-swap: %u windows: %lld slots moved between layers (%lld this period), %lld copy errors, %lld byte mismatches, %zu slots pooled; resident experts a layer min %d max %d "
                     "(mean %.1f); non-skippable miss share min %.4f max %.4f spread %.2fx over %d layers with %d+ picks, factors %.2f..%.2f; %s%s\n",
                     xs_round, (long long) xs_moved, (long long) xs_moved_period, (long long) xs_errors, (long long) xs_mismatch.load(std::memory_order_relaxed), xs_pool.size(), nres ? mn : 0, mx, nres ? tot / nres : 0.0,
                     smin, smax, smin > 0.0 ? smax / smin : 0.0, inf, xs_picks_real, fmin, fmax,
                     !xs_active ? "no moves (counting only)" : xs_settled ? "settled" : "moving",
                     xs_copy_ms.load(std::memory_order_relaxed) > 0.0 ? "" : " (copy cost not yet measured)");
        xs_moved_period = 0;
    }
    // one window's round (T > 0), after the landed copies were switched
    void xs_tick(int T) {
        if (!xs_inited) xs_init();
        if (T <= 0) return;
        ++xs_round;
        const auto now = std::chrono::steady_clock::now();
        if (xs_round > 1) {
            const double dt = std::chrono::duration<double, std::milli>(now - xs_last).count();
            if (dt > 0.0 && dt < 2000.0) xs_win_ms = xs_win_ms <= 0.0 ? dt : 0.9 * xs_win_ms + 0.1 * dt;
        }
        xs_last = now;
        // settled means quiet: the counters sample every kXsSampleEvery-th window (ratios stay comparable between layers)
        xs_count.store(!xs_settled || (xs_round % kXsSampleEvery) == 0, std::memory_order_release);
        if ((xs_round % kXsLogEvery) == 0) xs_log();
        if (!xs_active) {
            if ((xs_round % kXsSaveEvery) == 0) {
                std::vector<float> f;
                if (xs_factors(f, nullptr) >= std::max(1, xs_n_elig * 9 / 10)) xs_layout_save(f);
            }
            return;
        }
        if (xs_settled && (xs_round % kXsWakeEvery) != 0) return;
        std::vector<float> fac;
        const int informed = xs_factors(fac, nullptr);
        const bool ready = informed >= std::max(1, xs_n_elig * 9 / 10);   // nothing moves or settles before the factors are real
        if (ready && (xs_round % kXsSaveEvery) == 0) xs_layout_save(fac);
        const size_t NL = xs_elig.size();
        if (ready && xs_settled) {
            double mv = 0.0;
            for (size_t il = 0; il < NL && il < xs_fac_settled.size(); ++il)
                if (xs_elig[il]) mv = std::max(mv, (double) std::fabs(fac[il] - xs_fac_settled[il]) / std::max(1e-3, (double) xs_fac_settled[il]));
            if (mv > xs_wake_frac) {
                xs_settled = false;
                xs_idle = 0;
                xs_count.store(true, std::memory_order_release);
                std::fprintf(stderr, "ds4 cross-swap: woke (a layer's miss share moved %.0f%%): moving toward the new targets\n", 100.0 * mv);
            }
        }
        if (!ready || xs_settled) return;
        xs_fac = fac;
        // each layer's target count (xs_targets, above: integer, normalised to the layers' total, kept between lo..hi x the mean) and its role
        std::vector<int> cnt(NL, 0);
        long tot = 0;
        for (size_t il = 0; il < NL; ++il)
            if (xs_elig[il]) { cnt[il] = xs_resident(L[il]); tot += cnt[il]; }
        const double mean = (double) tot / (double) xs_n_elig;
        const std::vector<int> target = xs_targets(cnt, fac, xs_elig, (double) xs_clamp_lo, (double) xs_clamp_hi);
        const double tol = std::max(1.0, (double) xs_tol_frac * mean);   // (one slot at least: the old floor of 2 was a quarter of a 7-expert layer)
        std::vector<signed char> role;
        const std::pair<int, int> ndr = xs_roles(cnt, target, xs_elig, tol, role);
        const int nd = ndr.first, nr = ndr.second;
        // settled only when no layer is left outside its tolerance with a partner (xs_roles pairs a layer far off target with any layer off target
        // on the other side), or when a pooled slot has nobody to take it, or after xs_idle_max calm looks (room to move, nothing could be moved)
        if ((nd == 0 && xs_pool.empty()) || nr == 0 || xs_idle >= xs_idle_max) {
            xs_settled = true;
            xs_fac_settled = fac;
            xs_count.store(false, std::memory_order_release);
            xs_layout_save(fac);
            std::fprintf(stderr, "ds4 cross-swap: settled (%s): %d layers over their target, %d under, %lld slots moved in all, %lld pairs refused (too hot a victim), %lld without a free table entry; counters sample every %uth window until a layer's miss share moves %.0f%%\n",
                         nd == 0 || nr == 0 ? "every layer within its tolerance" : "nothing more could be moved", nd, nr, (long long) xs_moved, (long long) xs_refused_pairs,
                         (long long) xs_noidx, kXsSampleEvery, 100.0 * xs_wake_frac);
            return;
        }
        // the copies' allowance: xs_budget_frac of a window at the measured copy time per expert; the moves that fix the allocation keep at least half of it
        const double cms = xs_copy_ms.load(std::memory_order_relaxed);
        const int allow = cms > 0.0 && xs_win_ms > 0.0 ? (int) ((double) xs_budget_frac * xs_win_ms / cms) : xs_probe;
        int budget = std::max(allow / 2, allow - sw_inflight);
        budget = std::min(budget, c_inflight - sw_inflight);
        if (budget <= 0) return;   // (no room this round: not counted as a calm look)
        struct CV { float v; int layer, e; };
        std::vector<CV> cc, vv;
        for (size_t il = 0; il < NL; ++il) {
            if (!xs_elig[il]) continue;
            Layer& l = L[il];
            if (l.swap_pending) continue;
            const bool recv = role[il] < 0, donor = role[il] > 0;
            for (int e = 0; e < l.n_exp; ++e) {
                if (recv && l.slot[(size_t) e] < 0) {
                    if (l.heat[(size_t) e] >= 2.0f) cc.push_back({l.heat[(size_t) e] * fac[il], l.il, e});
                } else if (donor && l.slot[(size_t) e] >= 0) {
                    vv.push_back({l.heat[(size_t) e] * fac[il], l.il, e});
                }
            }
        }
        std::sort(cc.begin(), cc.end(), [](const CV& a, const CV& b) { return a.v > b.v; });
        std::sort(vv.begin(), vv.end(), [](const CV& a, const CV& b) { return a.v < b.v; });
        const int floor_cnt = std::max(1, (int) std::ceil((double) xs_clamp_lo * mean - 1e-9)), ceil_cnt = std::max(floor_cnt, (int) std::floor((double) xs_clamp_hi * mean + 1e-9));   // (whole experts: a layer is never taken below ceil(lo) nor given above floor(hi))
        int added = 0;
        std::vector<char> got(NL, 0);   // (a receiver takes one slot a round: its swap_pending)
        for (const CV& c : cc) {
            if (added >= budget) break;
            if (got[(size_t) c.layer] || cnt[(size_t) c.layer] >= target[(size_t) c.layer] || cnt[(size_t) c.layer] >= ceil_cnt) continue;
            if (!xs_pool.empty()) {   // a pooled slot needs no victim
                if (xs_queue(c.layer, c.e, -1, -1)) { got[(size_t) c.layer] = 1; ++cnt[(size_t) c.layer]; ++added; }
                continue;
            }
            for (CV& v : vv) {
                if (v.layer < 0 || v.layer == c.layer) continue;
                if (cnt[(size_t) v.layer] <= target[(size_t) v.layer] || cnt[(size_t) v.layer] <= floor_cnt) continue;
                if (c.v <= v.v * c_margin + c_bonus) { ++xs_refused_pairs; break; }   // (the victims only get hotter down the list)
                if (xs_queue(c.layer, c.e, v.layer, v.e)) {
                    got[(size_t) c.layer] = 1;
                    --cnt[(size_t) v.layer];
                    ++cnt[(size_t) c.layer];
                    v.layer = -1;
                    ++added;
                }
                break;
            }
        }
        if (added > 0) xs_idle = 0;
        else ++xs_idle;
    }
    // ======================= end S6 =======================
    void cache_tick_swaps(int T) {
        if (!o.expert_cache || cache_ths.empty()) return;
        std::unique_lock<std::mutex> rlk(ring_mu, std::defer_lock);   // (DS4_RING: the ring's table entries are the host thread's too)
        if (ring_on) rlk.lock();
        std::unique_lock<std::mutex> llk(lend_mu, std::defer_lock);   // (DS4_LEND: the fill reads the layers' hh, slots and pending swaps under it)
        if (lend_on) llk.lock();
        std::vector<Swap> ready;
        std::vector<RamSwap> rready;
        {
            std::lock_guard<std::mutex> lk(sw_mu);
            ready.swap(sw_ready);
            rready.swap(ram_ready);
        }
        for (const RamSwap& rs : rready) {   // (nothing reads the tier between windows)
            --ram_inflight;
            Layer& l = L[(size_t) rs.layer];
            if (rs.in < 0 || l.ram[(size_t) rs.in] >= 0 || l.slot[(size_t) rs.in] >= 0) {
                ram_free.push_back(rs.slot);
                continue;
            }
            l.ram[(size_t) rs.in] = rs.slot;
            if (rs.out >= 0 && l.ram[(size_t) rs.out] >= 0) {
                ram_free.push_back(l.ram[(size_t) rs.out]);
                l.ram[(size_t) rs.out] = -1;
            }
            ++st.ram_moves;
        }
        for (const Swap& sw : ready) {
            if (sw.bad) {   // S9: the second-pass copy failed: nothing moved, the layer's spare slot is free again
                L[(size_t) sw.layer].swap_pending = false;
                --sw_inflight;
                ++st.swap2_copy_err;
                continue;
            }
            if (sw.xdst != nullptr) {   // DS4_CROSS_SWAP: a landed cross-layer copy (no `out` here: its victim left its layer when it was queued)
                xs_finish(sw);
                continue;
            }
            Layer& l = L[(size_t) sw.layer];
            const int old_slot = l.slot[(size_t) sw.out];
            const std::array<uint8_t*, 4> old_parts = l.hh[(size_t) sw.in];
            if (copy_mode) {   // (`out` takes the RAM place `in` leaves: through the spare, which `in`'s slot becomes)
                const int s_in = l.ram[(size_t) sw.in];
                l.ram[(size_t) sw.in] = -1;
                if (sw.ram >= 0) {
                    l.ram[(size_t) sw.out] = sw.ram;
                    copy_spare[(size_t) l.il] = s_in;
                } else if (s_in >= 0) {   // (the move into RAM failed: `out` back to the file, one copy fewer)
                    --ram_held;
                    if (copy_spare[(size_t) l.il] < 0) copy_spare[(size_t) l.il] = s_in;
                }
            } else if (!l.ram.empty() && l.ram[(size_t) sw.in] >= 0) {   // (in VRAM now: its RAM slot for the next hottest)
                ram_free.push_back(l.ram[(size_t) sw.in]);
                l.ram[(size_t) sw.in] = -1;
            }
            l.slot[(size_t) sw.in] = l.spare_vram;
            if (lend_on && lend_of[(size_t) sw.layer][(size_t) sw.in] != -1) {   // (DS4_LEND: the swap's table entry stands; a lent copy is unused)
                // card_n: the lent copy's entry is replaced by the swap's (the resident +1 of `in` and the -1 of `out` cancel out)
                if (lend_of[(size_t) sw.layer][(size_t) sw.in] >= 0) card_n[(size_t) sw.layer] -= 1;
                lend_of[(size_t) sw.layer][(size_t) sw.in] = -1;
            }
            if (!l.zc.empty() && l.zc[(size_t) sw.in]) {   // (VRAM's now: not the store's to compute any more)
                l.zc[(size_t) sw.in] = 0;
                if (l.zc_tab != nullptr) {   // (the device's table too: its entry pointed into the slot the store now reuses - when `in` left VRAM later,
                                             // zc_stage copied whatever lay there, another expert's blob, into the plan)
                    cudaSetDevice(devs[0].id);
                    cudaMemsetAsync(l.zc_tab + sw.in, 0, 8, devs[0].st);
                }
                store->unmark(l.il, sw.in);
            }
            if (l.nm == 1) set_vm(l, sw.in, l.spare_vram);
            l.hh[(size_t) sw.in] = {nullptr, nullptr, nullptr, nullptr};
            l.host[(size_t) sw.in] = nullptr;
            l.slot[(size_t) sw.out] = -1;
            if (l.lay.fmt == gg::kFmtMXFP4) {   // (the file has it)
                l.host[(size_t) sw.out] = (uint8_t*) mx_mat(l, sw.out, 0);
            } else if (file_experts) {   // (back to its pages in the file)
                l.hh[(size_t) sw.out] = {file_part(l, sw.out), nullptr, nullptr, nullptr};
                l.host[(size_t) sw.out] = l.hh[(size_t) sw.out][0];
            } else {
                l.hh[(size_t) sw.out] = l.spare_host;
                l.host[(size_t) sw.out] = l.spare_host[0];
                l.spare_host = old_parts;
            }
            l.spare_vram = old_slot;
            for (int m = 0; m < l.nm; ++m) {
                Layer& x = member(l, m);
                const Dev& dm = devs[(size_t) x.dev];
                l.tab_pin[2 * m] = (unsigned long long) slot_addr(l, x, l.slot[(size_t) sw.in], unit(x));
                l.tab_pin[2 * m + 1] = 0ull;
                cudaSetDevice(dm.id);   // (stream order: before the next window)
                cudaMemcpyAsync(x.vram_tab + sw.in, &l.tab_pin[2 * m], 8, cudaMemcpyHostToDevice, dm.st);
                cudaMemcpyAsync(x.vram_tab + sw.out, &l.tab_pin[2 * m + 1], 8, cudaMemcpyHostToDevice, dm.st);
            }
            l.swap_pending = false;
            --sw_inflight;
            ++st.swaps;
            if (sw.p2) ++st.swap2_done;
        }
        if (lend_on) lend_publish();   // (DS4_LEND: the copies the fill made, into the table - between windows, as the swaps)
        decay_tokens += T;
        if (decay_tokens >= kDecayTokens) {   // older use counts less: x0.9 every 256 tokens
            decay_tokens = 0;
            for (Layer& l : L)
                for (float& h : l.heat) h *= c_decay;
            if (swap2_on)   // (S9: the replaced picks age with the heat)
                for (Layer& l : L)
                    for (float& h : l.rep2) h *= c_decay;
        }
        if (xs_any) xs_tick(T);   // (DS4_CROSS_SWAP / DS4_SLOT_SHARE: unset, this is the only cost - one branch on a const)
        bool queued = false, rqueued = false;
        for (Layer& l : L) {
            if (l.cpu_hits.empty()) continue;
            std::vector<int> hits;
            hits.swap(l.cpu_hits);
            int best = -1, vin = -1;
            for (int e : hits)
                if (l.slot[(size_t) e] < 0 && !lend_has(l.il, e) && (best < 0 || l.heat[(size_t) e] > l.heat[(size_t) best])) best = e;
            if (best >= 0 && l.spare_vram >= 0 && !l.swap_pending && sw_inflight < c_inflight) {   // VRAM: the hottest in
                int cold = -1;
                for (int e = 0; e < l.n_exp; ++e)
                    if (l.slot[(size_t) e] >= 0 && (cold < 0 || l.heat[(size_t) e] < l.heat[(size_t) cold])) cold = e;
                if (cold >= 0 && l.heat[(size_t) best] > l.heat[(size_t) cold] * c_margin + c_bonus) {
                    l.swap_pending = true;
                    ++sw_inflight;
                    vin = best;
                    Swap sw{l.il, best, cold};
                    if (copy_mode && l.ram[(size_t) best] >= 0) sw.ram = copy_spare[(size_t) l.il];   // (-1: none)
                    std::lock_guard<std::mutex> lk(sw_mu);
                    sw_queue.push_back(sw);
                    queued = true;
                }
            }
            if (l.ram.empty() || ram_free.empty() || ram_inflight >= kMaxSwaps) continue;
            int rb = -1;   // RAM: the hottest read from the file, in place of the layer's coldest held (or a free slot)
            for (int e : hits)
                if (e != vin && l.slot[(size_t) e] < 0 && l.ram[(size_t) e] < 0 && !lend_has(l.il, e) &&
                    (rb < 0 || l.heat[(size_t) e] > l.heat[(size_t) rb]))
                    rb = e;
            if (rb < 0) continue;
            int rc = -1;
            for (int e = 0; e < l.n_exp; ++e)
                if (l.ram[(size_t) e] >= 0 && (rc < 0 || l.heat[(size_t) e] < l.heat[(size_t) rc])) rc = e;
            const bool room = ram_free.size() > 1;   // (slots VRAM freed: filled at once)
            if (!room && !(rc >= 0 && l.heat[(size_t) rb] > l.heat[(size_t) rc] * 1.25f + 1.0f)) continue;
            RamSwap rs;
            rs.layer = l.il;
            rs.in = rb;
            rs.out = room ? -1 : rc;
            rs.slot = ram_free.back();
            ram_free.pop_back();
            ++ram_inflight;
            std::lock_guard<std::mutex> lk(sw_mu);
            ram_queue.push_back(rs);
            rqueued = true;
        }
        if (swap2_on) {   // S9 (DS4_SWAP_SECOND_PASS=1): after the demand swaps, see the notes on swap2_on
            if (++swap2_win % kSwap2Every == 0)
                std::fprintf(stderr, "ds4: second-pass swaps: %lld replaced picks counted, %lld queued, %lld made, %lld copies failed (%llu windows)\n",
                             (long long) st.swap2_repl, (long long) st.swap2_queued, (long long) st.swap2_done, (long long) st.swap2_copy_err,
                             (unsigned long long) swap2_win);
            int nq = 0;
            for (Layer& l : L) {
                if (nq >= swap2_max || sw_inflight >= c_inflight) break;
                // one swap a layer at a time (the spare slot is the layer's one); only the trunk's single-GPU layers move (the copy's failure is checked there;
                // ring_own is sized for the trunk alone, and the stand-ins never replace an MTP layer's pick)
                if (l.mtp || l.rep2.empty() || l.nm != 1 || l.spare_vram < 0 || l.swap_pending) continue;
                int in = -1, out = -1;
                for (int e = 0; e < l.n_exp; ++e) {   // the hottest replaced expert that is off the card and may move
                    if (l.slot[(size_t) e] >= 0 || l.host[(size_t) e] == nullptr || l.rep2[(size_t) e] < swap2_min || lend_has(l.il, e)) continue;
                    if (ring_on && ring_own[(size_t) l.il][(size_t) e] >= 0) continue;
                    if (in < 0 || l.rep2[(size_t) e] > l.rep2[(size_t) in]) in = e;
                }
                if (in < 0) continue;
                for (int e = 0; e < l.n_exp; ++e)   // the coldest card expert, when it is cold enough
                    if (l.slot[(size_t) e] >= 0 && l.heat[(size_t) e] < swap2_cold && (out < 0 || l.heat[(size_t) e] < l.heat[(size_t) out])) out = e;
                if (out < 0) continue;
                Swap sw{l.il, in, out};
                if (copy_mode && !l.ram.empty() && l.ram[(size_t) in] >= 0) sw.ram = copy_spare[(size_t) l.il];   // (-1: none)
                sw.p2 = true;
                l.swap_pending = true;
                ++sw_inflight;
                ++nq;
                ++st.swap2_queued;
                std::lock_guard<std::mutex> lk(sw_mu);
                sw_queue.push_back(sw);
                queued = true;
            }
        }
        if (queued || (xs_any && sw_inflight > 0)) sw_cv.notify_all();   // (cross-layer swaps are queued by xs_tick: a notify is harmless when nothing waits)
        if (rqueued) ram_cv.notify_one();
    }

    // lookahead's thread: the ranges the CPU lane asked for, read in (os::prefetch) off the lane, which computes
    void prefetch_loop() {
        std::vector<std::pair<const void*, size_t>> b;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(pf_mu);
                pf_cv.wait(lk, [&] { return quit.load(std::memory_order_relaxed) || !pf_q.empty(); });
                if (quit.load(std::memory_order_relaxed)) return;
                b.swap(pf_q);
            }
            os::prefetch_cold(b);   // (the resident ones would only cost the page walk)
            b.clear();
        }
    }
    // an expert the CPU lane reads from the files (neither in VRAM nor in the RAM tier)
    static bool file_read(const Layer& l, int e) {
        return l.slot[(size_t) e] < 0 && (l.ram.empty() || l.ram[(size_t) e] < 0);
    }
    // the layer whose picks layer l0 guesses a layers ahead (1, 2): the next ones of its stack on its device, MXFP4
    // experts read in place, some of them from the files now (none: nothing to read early - null)
    const Layer* ahead_layer(const Layer& l0, int a) const {
        const int j = l0.il + a, end = l0.mtp ? g.nl + g.n_mtp : g.nl;
        if (j >= end || j >= (int) L.size()) return nullptr;
        const Layer& n = L[(size_t) j];
        if (n.dev != l0.dev || n.mtp != l0.mtp || n.lay.fmt != gg::kFmtMXFP4 || n.gate_w == nullptr || n.n_exp > 1024 ||
            (int) n.slot.size() < n.n_exp)
            return nullptr;
        for (int e = 0; e < n.n_exp; ++e)
            if (file_read(n, e)) return &n;
        return nullptr;
    }
    // ---- DS4_RING (see the members): setup before the store (decided here, its arena is page-locked for the copies as it grows),
    // the slots after it (ring_start).  Single GPU, one member a layer, not with DS4_STORE_ZC.  The guesses are the lookahead's:
    // with DS4_AHEAD unset the lookahead stays on when the ring is.
    void ring_free_mem() {
        for (cudaEvent_t ev : ring_ev)
            if (ev != nullptr) cudaEventDestroy(ev);
        ring_ev.clear();
        ring_ev_ready.reset();
        ring_aq.clear();
        if (ring_st != nullptr) cudaStreamDestroy(ring_st);
        ring_st = nullptr;
        ring_s.clear();
        if (ring_buf != nullptr) cudaFree(ring_buf);
        ring_buf = nullptr;
        ring_n = 0;
        ring_n0 = 0;
    }
    // the address of ring slot k: the ring's own buffer, or (DS4_LEND_RING) the chunk arena's slot k - ring_n0. Without DS4_LEND_RING
    // ring_n0 == ring_n, so every k is ring_buf's: the old address.
    uint8_t* ring_dst(size_t k) const {
        return k < (size_t) ring_n0 ? ring_buf + k * ring_stride : lend_base + (k - (size_t) ring_n0) * ring_stride;
    }
    void ring_setup() {
        const char* env = std::getenv("DS4_RING");
        int n = env != nullptr ? std::atoi(env) : 0;
        if (n <= 0) return;
#if defined(STRATA_METAL)
        std::fprintf(stderr, "ds4: ring: off (the Metal path publishes no per-pick flags)\n");
        return;
#else
        if (devs.size() != 1) {
            std::fprintf(stderr, "ds4: ring: off (%zu GPUs: one only)\n", devs.size());
            return;
        }
        for (int il = 0; il < g.nl; ++il)
            if (L[(size_t) il].nm != 1) {
                std::fprintf(stderr, "ds4: ring: off (layer %d has %d members)\n", il, L[(size_t) il].nm);
                return;
            }
        if (std::getenv("DS4_STORE_ZC") && std::atoi(std::getenv("DS4_STORE_ZC")) != 0) {
            std::fprintf(stderr, "ds4: ring: off (DS4_STORE_ZC is on: the store's slots are the device's experts there)\n");
            return;
        }
        size_t stride = 0;
        for (int il = 0; il < g.nl; ++il) stride = std::max(stride, unit(L[(size_t) il]));
        stride = (stride + 255) & ~(size_t) 255;
        cudaSetDevice(devs[0].id);
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) {
            (void) cudaGetLastError();
            fr = 0;
        }
        // What the ring leaves free at rest: 256 MiB, and with a lazy picture tower (in host memory between pictures, loaded onto the card for a
        // picture turn) the tower's size plus its margin - the reserve the tower was accepted lazy against (VisionTower::load) is spent by the
        // ring otherwise, and the picture turn then fails to allocate ("vision: no graphics memory free for the picture tower"; seen on the RTX 3060
        // with a 920 MiB reserve: 183 MiB free at rest, 319 MiB needed).  When the ring does not fit beside that, it takes the slots that do.
        size_t keep = (size_t) 256 << 20;
        if (o.vision_lazy && vt.lazy() && !tower_can_borrow())   // (a tower that runs in the chunked pass's arena needs no free VRAM of its own)
            keep = std::max(keep, vt.device_bytes() + ((size_t) VisionTower::kLazyMargin << 20));
        if (fr < (size_t) n * stride + keep) {
            const int fit = fr > keep ? (int) ((fr - keep) / stride) : 0;
            if (fit < 4) {
                std::fprintf(stderr, "ds4: ring: off (%.2f GB of VRAM free: %d slots of %.1f MB and %.2f GB kept would not fit)\n", (double) fr / 1e9, n,
                             (double) stride / 1e6, (double) keep / 1e9);
                return;
            }
            std::fprintf(stderr, "ds4: ring: %d slots, not %d (%.2f GB of VRAM free, %.2f GB kept free%s)\n", fit, n, (double) fr / 1e9, (double) keep / 1e9,
                         keep > ((size_t) 256 << 20) ? " for the picture tower's turns" : "");
            n = fit;
        }
        if (cudaMalloc((void**) &ring_buf, (size_t) n * stride) != cudaSuccess) {
            (void) cudaGetLastError();
            ring_buf = nullptr;
            std::fprintf(stderr, "ds4: ring: off (the slots would not allocate)\n");
            return;
        }
        ring_n = n;
        ring_n0 = n;
        ring_stride = stride;
        ring_s.assign((size_t) n, RingSlot{});
        ring_bad.reset(new std::atomic<bool>[(size_t) n]);
        ring_landed.reset(new std::atomic<int>[(size_t) n]);
        ring_last.reset(new std::atomic<uint64_t>[(size_t) n]);
        ring_cost_ema.reset(new std::atomic<double>[(size_t) g.nl]);
        ring_cost_n.reset(new std::atomic<int>[(size_t) g.nl]);
        for (int il = 0; il < g.nl; ++il) {
            ring_cost_ema[(size_t) il] = 0.0;
            ring_cost_n[(size_t) il] = 0;
        }
        ring_cl.assign((size_t) g.nl, 1.0);
        ring_rl.assign((size_t) g.nl, 0);
        for (int k = 0; k < n; ++k) {
            ring_bad[(size_t) k] = false;
            ring_landed[(size_t) k] = 0;
            ring_last[(size_t) k] = 0;
        }
        ring_pin_on = std::getenv("DS4_RING_PIN") != nullptr && std::atoi(std::getenv("DS4_RING_PIN")) != 0;
        std::string err;
        const bool ok = cudaStreamCreateWithFlags(&ring_st, cudaStreamNonBlocking) == cudaSuccess && halloc(ring_pin, (size_t) 3 * n, err);
        if (!ok) {
            (void) cudaGetLastError();
            std::fprintf(stderr, "ds4: ring: off (the copy stream or staging would not allocate)\n");
            ring_free_mem();
            return;
        }
        ring_own.assign((size_t) g.nl, std::vector<int>());
        for (int il = 0; il < g.nl; ++il) ring_own[(size_t) il].assign((size_t) L[(size_t) il].n_exp, -1);
        // DS4_RING_INFLIGHT: unset or "auto" = the cap adapts (from 12); a number = that fixed cap; "fixed" = 12, fixed
        const char* inv = std::getenv("DS4_RING_INFLIGHT");
        if (inv == nullptr || std::strcmp(inv, "auto") == 0) {
            ring_inflight_auto = true;
            ring_inflight_max = 12;
        } else if (std::strcmp(inv, "fixed") == 0) {
            ring_inflight_auto = false;
            ring_inflight_max = 12;
        } else {
            ring_inflight_auto = false;
            ring_inflight_max = std::max(1, std::atoi(inv));
        }
        ring_inflight_min_seen = ring_inflight_max_seen = ring_inflight_max;
        ring_want = true;
#endif
    }
    // after the store: the ring is on when the store is up
    void ring_start() {
        if (!ring_want) return;
        if (store == nullptr) {
            std::fprintf(stderr, "ds4: ring: off (no RAM store)\n");
            ring_want = false;
            ring_free_mem();
            return;
        }
        if (const char* v = std::getenv("DS4_RING_RANKS")) ring_ranks = std::max(0, std::atoi(v));   // (read once here; <= 0: every guess)
        if (const char* v = std::getenv("DS4_RING_FAR")) ring_far = std::atoi(v) != 0;   // (DS4_RING_FAR=1: the guesses 4 layers ahead too)
        if (const char* v = std::getenv("DS4_RING_WORTH")) ring_worth = std::atoi(v) != 0;   // (DS4_RING_WORTH=1: the passes by measured worth; implies the far pass)
        if (ring_worth) ring_far = true;
        // DS4_RING_ONLY=<distances> (opt-in; unset: every pass): the ring copies only the guesses of the distances named - "4": only the
        // 4-ahead ones (implies the far pass), "1,4", "2,4"... (6 Nov: 4-ahead copies paid 46-58%, next-layer ones 22-27%)
        if (const char* v = std::getenv("DS4_RING_ONLY")) {
            ring_only_mask = 0;
            for (const char* c = v; *c; ++c) ring_only_mask |= *c == '1' ? 1 : *c == '2' ? 2 : *c == '4' ? 4 : 0;
            if (ring_only_mask == 0) ring_only_mask = 7;
            if (ring_only_mask & 4) ring_far = true;
            std::fprintf(stderr, "ds4: ring: copies only from the guesses %s%s%s layers ahead (DS4_RING_ONLY)\n", ring_only_mask & 1 ? "1 " : "",
                         ring_only_mask & 2 ? "2 " : "", ring_only_mask & 4 ? "4 " : "");
        }
        ring_worth2 = ring_worth && std::atoi(std::getenv("DS4_RING_WORTH")) == 2;   // (=2: every guess ranked by its own cell)
        ring_sticky = on_with_ring("DS4_RING_STICKY");   // (on with the ring: DS4_RING_STICKY=0 for the old ring)
        if (const char* v = std::getenv("DS4_RING_MOVE")) ring_move = std::atoi(v) != 0;
        if (ring_move && !ring_sticky) {
            std::fprintf(stderr, "ds4: ring: DS4_RING_MOVE needs DS4_RING_STICKY=1: off\n");
            ring_move = false;
        }
        // DS4_LEND_RING (with DS4_LEND; on with the ring, DS4_LEND_RING=0 for the fixed-expert lend): the chunk arena's slots become ring slots
        // [ring_n0, ring_n0 + ring_nx). Every per-slot array is sized here, before the sticky event block and the ring thread (started below) use
        // ring_n. The old ring_pin stays allocated (in host_allocs, freed at shutdown) and unused: the new one replaces it.
        if (lend_on && on_with_ring("DS4_LEND_RING")) {
            const int nx = lend_base != nullptr && ring_stride > 0 ? (int) (lend_bytes / ring_stride) : 0;
            std::string perr;
            unsigned long long* np = nullptr;
            if (nx <= 0) {
                std::fprintf(stderr, "ds4: DS4_LEND_RING: off (the arena holds no slot)\n");
                lend_on = false;
            } else if (!halloc(np, (size_t) 3 * (size_t) (ring_n + nx), perr)) {
                std::fprintf(stderr, "ds4: DS4_LEND_RING: off (the ring's table staging would not allocate)\n");
                lend_on = false;
            } else {
                const int n0 = ring_n, n = ring_n + nx;
                ring_n0 = n0;
                ring_n = n;
                lend_ring = true;
                ring_x_on.store(false, std::memory_order_release);   // (the warm-up writes the arena: the first lend_request gives the slots to the ring)
                ring_s.assign((size_t) n, RingSlot{});
                ring_bad.reset(new std::atomic<bool>[(size_t) n]);
                ring_landed.reset(new std::atomic<int>[(size_t) n]);
                ring_last.reset(new std::atomic<uint64_t>[(size_t) n]);
                for (int k = 0; k < n; ++k) {
                    ring_bad[(size_t) k] = false;
                    ring_landed[(size_t) k] = 0;
                    ring_last[(size_t) k] = 0;
                }
                ring_pin = np;
                std::fprintf(stderr, "ds4: DS4_LEND_RING: the ring takes the chunk arena too: %d + %d slots (%.2f GB more)\n", n0, nx,
                             (double) nx * (double) ring_stride / 1e9);
            }
        }
        if (ring_sticky) {   // (the evict-aheads' events: one per slot, on the compute stream's order)
            cudaSetDevice(devs[0].id);
            ring_ev.assign((size_t) ring_n, nullptr);
            ring_ev_ready.reset(new std::atomic<uint64_t>[(size_t) ring_n]);
            for (int k = 0; k < ring_n; ++k) ring_ev_ready[(size_t) k] = 0;
            for (int k = 0; k < ring_n; ++k)
                if (cudaEventCreateWithFlags(&ring_ev[(size_t) k], cudaEventDisableTiming) != cudaSuccess) {
                    (void) cudaGetLastError();
                    ring_sticky = false;
                    std::fprintf(stderr, "ds4: ring: DS4_RING_STICKY off (the events would not create)\n");
                    break;
                }
        }
        if (const char* v = std::getenv("DS4_RING_COST")) ring_cost = std::atoi(v) != 0;
        if (const char* v = std::getenv("DS4_RING_COST_EXTRA")) ring_cost_extra = std::max(0.0, std::atof(v));
        ring_on = true;
        ring_th = std::thread([this] { ring_loop(); });
        pcie_init();   // (DS4_PCIE_BALANCE: the copies run on the ring thread, so after it)
        std::fprintf(stderr,
                     "ds4: ring: %d VRAM slots (%.2f GB) filled ahead from the RAM store (guesses 1-2 layers ahead), %s; a pick uses its slot only if the copy landed before its layer\n",
                     ring_n, (double) ring_n * (double) ring_stride / 1e9,
                     ring_pin_on ? "pinned store, DMA (DS4_RING_PIN=1: the store's whole arena grown and registered at start, none after it)"
                                 : "the store as it is, staged by the driver on the ring thread");
        if (ring_ranks > 0) std::fprintf(stderr, "ds4: ring: guesses ranked below %d only (DS4_RING_RANKS)\n", ring_ranks);
        if (ring_far) std::fprintf(stderr, "ds4: ring: the guesses 4 layers ahead are filled too, after the near ones (DS4_RING_FAR)\n");
        if (ring_worth && !ring_worth2) std::fprintf(stderr, "ds4: ring: the passes run in the order of their measured worth (DS4_RING_WORTH, far pass on)\n");
        if (ring_worth2) std::fprintf(stderr, "ds4: ring: every guess is ranked by its measured paid-and-needed worth (DS4_RING_WORTH=2, far pass on)\n");
        if (ring_sticky || ring_move || ring_cost) {
            std::string line = "ds4: ring: ";
            if (ring_sticky) line += "sticky (slots kept until needed)";
            if (ring_move) line += std::string(ring_sticky ? ", " : "") + "moves (the store's copy given back)";
            if (ring_cost)
                line += std::string(ring_sticky || ring_move ? ", " : "") + "cost-weighted (live CPU us/MB per layer)";
            std::fprintf(stderr, "%s\n", line.c_str());
        }
    }
    // (DS4_RING_COST; serve_lane's thread) the live costs and rank limits: c_l (the layer's EMA once it has kCostMin samples, else the
    // median of the measured layers, or 1.0), c_min / c_max over the measured layers, R_l = base + round(extra (c_l - c_min) / (c_max - c_min))
    static double ring_median(std::vector<double> v) {
        std::sort(v.begin(), v.end());
        const size_t n = v.size();
        return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    }
    void ring_cost_snapshot() {
        const int nl = (int) ring_cl.size();
        std::vector<double> meas;
        for (int il = 0; il < nl; ++il)
            if (ring_cost_n[(size_t) il].load(std::memory_order_relaxed) >= kCostMin) meas.push_back(ring_cost_ema[(size_t) il].load(std::memory_order_relaxed));
        const double med = meas.empty() ? 1.0 : ring_median(meas);
        ring_cmin = meas.empty() ? med : *std::min_element(meas.begin(), meas.end());
        ring_cmax = meas.empty() ? med : *std::max_element(meas.begin(), meas.end());
        const int base = ring_ranks > 0 ? ring_ranks : 2;
        double sum = 0.0;
        for (int il = 0; il < nl; ++il) {
            const bool m = ring_cost_n[(size_t) il].load(std::memory_order_relaxed) >= kCostMin;
            const double c = m ? ring_cost_ema[(size_t) il].load(std::memory_order_relaxed) : med;
            ring_cl[(size_t) il] = c;
            int R = base;
            if (ring_cmax > ring_cmin) R = base + (int) std::lround(ring_cost_extra * (c - ring_cmin) / (ring_cmax - ring_cmin));
            ring_rl[(size_t) il] = R;
            sum += R;
        }
        ring_rmean = nl > 0 ? sum / nl : (double) base;
    }
    // the CPU lane's sample (its thread; one writer per layer): us per MB per expert, EMA alpha 0.05 (the first sample as it is)
    void ring_cost_add(int il, double us_per_mb) {
        const int n = ring_cost_n[(size_t) il].load(std::memory_order_relaxed);
        const double old = ring_cost_ema[(size_t) il].load(std::memory_order_relaxed);
        ring_cost_ema[(size_t) il].store(n == 0 ? us_per_mb : old + 0.05 * (us_per_mb - old), std::memory_order_relaxed);
        ring_cost_n[(size_t) il].store(n + 1, std::memory_order_relaxed);
    }
    // the ring thread: every CUDA call of the ring (fills, frees, barriers) runs here, in queue order, on ring_st
    void ring_loop() {
        cudaSetDevice(devs[0].id);
        std::unique_lock<std::mutex> lk(ring_qmu);
        for (;;) {
            ring_qcv.wait(lk, [this] { return !ring_q.empty() || ring_qquit; });
            if (ring_q.empty()) break;
            const RingItem it = ring_q.front();
            ring_q.pop_front();
            lk.unlock();
            ring_do(it);
            lk.lock();
            ring_handled = it.seq;
            ring_donecv.notify_all();
        }
    }
    // the stream callback after a fill's copies: the slot's flag (no CUDA call in it)
    static void landed_cb(void* p) { static_cast<std::atomic<int>*>(p)->store(1, std::memory_order_release); }
    void ring_do(const RingItem& it) {
        if (it.barrier) {
            if (cudaStreamSynchronize(ring_st) != cudaSuccess) (void) cudaGetLastError();
            return;
        }
        Layer& l = L[(size_t) it.layer];
        const size_t k = (size_t) it.k;
        if (it.fill) {
            if (it.wait_seq != 0) {   // (sticky: the slot's evict-ahead written back and its event recorded by the layer thread; only this thread waits)
                while (ring_ev_ready[k].load(std::memory_order_acquire) < it.wait_seq && !quit.load(std::memory_order_relaxed))
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                if (ring_ev_ready[k].load(std::memory_order_acquire) < it.wait_seq) return;   // (shutdown: the record never came)
                if (cudaStreamWaitEvent(ring_st, ring_ev[k], 0) != cudaSuccess) (void) cudaGetLastError();
            }
            uint8_t* dst = ring_dst(k);
            if (k >= (size_t) ring_n0) {   // (DS4_LEND_RING: an arena slot is written: the arena is zeroed again before a chunked pass)
                std::lock_guard<std::mutex> lk(lend_mu);
                lend_dirty = true;
            }
            ring_pin[it.k] = (unsigned long long) (uintptr_t) dst;   // (the previous use of this entry landed: its flag was seen before the slot was reused)
            const bool copied = cudaMemcpyAsync(dst, it.src, it.bytes, cudaMemcpyHostToDevice, ring_st) == cudaSuccess;
            bool ok = copied;
            if (copied) ok = cudaMemcpyAsync(l.vram_tab + it.expert, &ring_pin[it.k], 8, cudaMemcpyHostToDevice, ring_st) == cudaSuccess;
            if (!ok) (void) cudaGetLastError();
            ring_bad[k] = !copied;
            if (cudaLaunchHostFunc(ring_st, landed_cb, &ring_landed[k]) != cudaSuccess) {   // (the flag set after the copies, here: the callback is missing)
                (void) cudaGetLastError();
                ring_bad[k] = true;
                ring_landed[k].store(1, std::memory_order_release);
            }
            return;
        }
        // a free (or a clear): the slot's flag back to 0 before any reuse (the slot was freed only after its flag was seen)
        ring_landed[k].store(0, std::memory_order_release);
        if (it.clear_only) return;
        // re-checked under ring_mu, then released before the CUDA call: still no newer fill of this expert, and its VRAM slot unchanged
        // (a swap that installed it wrote its own entry)
        {
            std::lock_guard<std::mutex> lk(ring_mu);
            if (ring_own[(size_t) it.layer][(size_t) it.expert] != -1 || l.slot[(size_t) it.expert] != it.slot_seen) return;
        }
        ring_pin[ring_n + it.k] = it.value;
        if (cudaMemcpyAsync(l.vram_tab + it.expert, &ring_pin[ring_n + it.k], 8, cudaMemcpyHostToDevice, ring_st) != cudaSuccess)
            (void) cudaGetLastError();
    }
    // queue an item; the caller holds ring_qmu
    uint64_t ring_push_l(RingItem it) {
        it.seq = ++ring_pushed;
        ring_q.push_back(it);
        ring_qcv.notify_one();
        return it.seq;
    }
    // (host thread only: blocking)
    uint64_t ring_push(RingItem it) {
        std::lock_guard<std::mutex> lk(ring_qmu);
        return ring_push_l(it);
    }
    // waits until the ring thread has done everything queued before (and ring_st is synced): the host thread's only wait on it
    void ring_barrier() {
        RingItem it;
        it.barrier = true;
        const uint64_t seq = ring_push(it);
        std::unique_lock<std::mutex> lk(ring_qmu);
        ring_donecv.wait(lk, [this, seq] { return ring_handled >= seq; });
    }
    // the ring thread joined (after ring_drain: nothing is queued then)
    void ring_stop() {
        if (!ring_th.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(ring_qmu);
            ring_qquit = true;
        }
        ring_qcv.notify_all();
        ring_th.join();
    }
    // a slot's copies have landed (its flag is set): the store's read-pin on its expert is dropped. No CUDA call, no wait.
    void ring_reap() {
        for (size_t k = 0; k < ring_s.size(); ++k) {
            RingSlot& s = ring_s[k];
            if (!s.used || s.done) continue;
            if (ring_landed[k].load(std::memory_order_acquire) == 0) continue;
            s.done = true;
            card_n[(size_t) s.layer] += 1;   // (card_n: the landed slot's expert is card-held; ring_mu held by the callers)
            const int e = s.expert;
            const std::vector<char> one(1, 1);
            store->release(s.layer, &e, 1, one);
            if (ring_move && store->drop(s.layer, e)) ++rc_moved;   // (DS4_RING_MOVE: landed, so the copy is done; the store's slot back)
        }
    }
    // (DS4_RING_STICKY; caller holds ring_mu) the slot a fill of layer j (requested while layer li runs) may take over. Only landed slots
    // (done: a slot still copying is never one), never layer j's own. Tiers in order: (a) never picked, of a layer < li, oldest fill first;
    // (b) picked, of a layer < li, by the key (least recently picked, or with DS4_RING_COST the lowest c_layer / (1 + age in tokens));
    // (c) never picked, of a layer >= li, oldest fill first; (d) picked, of a layer >= li, by the key. Layers < li are safe (their expert
    // kernels for this token are done); (c)/(d) are evict-aheads (the ring thread's compute-stream write-back and event). -1: none.
    int ring_evict_pick(int li, int j, bool ahead_ok) const {
        int best = -1, btier = 0;
        double bv = 0.0;
        for (int k = 0; k < ring_n; ++k) {
            if (k >= ring_n0 && !ring_x_on.load(std::memory_order_relaxed)) continue;   // (DS4_LEND_RING: the arena is the pass's)
            const RingSlot& s = ring_s[(size_t) k];
            if (!s.used || !s.done || s.layer == j) continue;
            if (s.layer >= li && !ahead_ok) continue;
            const int tier = (s.layer < li ? 0 : 2) + (s.picked_once ? 1 : 0);
            double v;
            if (!s.picked_once) v = (double) s.fill_tok;
            else {
                const double last = (double) ring_last[(size_t) k].load(std::memory_order_relaxed);
                v = ring_cost ? ring_cl[(size_t) s.layer] / (1.0 + ((double) ring_tok - last)) : last;
            }
            if (best < 0 || tier < btier || (tier == btier && v < bv)) {
                best = k;
                btier = tier;
                bv = v;
            }
        }
        return best;
    }
    // the slot k is free again (its copies landed, its layer is done): the expert's table entry goes back to its VRAM slot, or 0. Always
    // a queued item (the ring thread clears the slot's flag with it); the write itself only when the expert is still the slot's.
    // Caller holds ring_mu and ring_qmu.
    void ring_free_slot(int k) {
        RingSlot& s = ring_s[(size_t) k];
        Layer& l = L[(size_t) s.layer];
        RingItem it;
        it.fill = false;
        it.layer = s.layer;
        it.expert = s.expert;
        it.k = k;
        if (ring_own[(size_t) s.layer][(size_t) s.expert] == k) {
            ring_own[(size_t) s.layer][(size_t) s.expert] = -1;
            const int sl = l.slot[(size_t) s.expert];
            it.value = sl >= 0 ? (unsigned long long) (uintptr_t) slot_addr(l, l, sl, unit(l)) : 0ull;
            it.slot_seen = sl;
        } else {
            it.clear_only = true;
        }
        ring_push_l(it);
        if (s.done) card_n[(size_t) s.layer] -= 1;   // (card_n: the landed slot leaves the card)
        s.used = s.done = s.counted = false;
        s.layer = s.expert = -1;
    }
    // layer li's request (serve_lane's thread, before its CPU lane). It never blocks: if ring_mu or the queue is held by someone else
    // (cache_tick_swaps holds ring_mu across its copies), this request's ring work is skipped and counted. The copies that landed and the
    // picks the device took from the ring are counted; the slots of the layers before li are given back; the guesses for the next two
    // layers are queued (decode windows only).
    // (DS4_RING_STICKY; caller holds ring_mu and ring_qmu) slot k, landed, of a layer >= the request's, taken for a fill: queued as an
    // evict-ahead: the record goes to ring_aq (the layer thread writes the table back and records the slot's event: ring_ahead_drain). The
    // slot's next fill waits for the record's seq. Caller holds ring_mu and ring_aq_mu (try_lock); serve_lane makes no CUDA call.
    uint64_t ring_evict_ahead_slot(int k) {
        RingSlot& s = ring_s[(size_t) k];
        Layer& l = L[(size_t) s.layer];
        AheadRec r;
        r.k = k;
        r.layer = s.layer;
        r.expert = s.expert;
        if (ring_own[(size_t) s.layer][(size_t) s.expert] == k) ring_own[(size_t) s.layer][(size_t) s.expert] = -1;
        const int sl = l.slot[(size_t) s.expert];
        r.value = sl >= 0 ? (unsigned long long) (uintptr_t) slot_addr(l, l, sl, unit(l)) : 0ull;
        r.slot_seen = sl;
        r.seq = ++ring_aseq;
        ring_aq.push_back(r);
        if (s.done) card_n[(size_t) s.layer] -= 1;   // (card_n: the evicted landed slot leaves the card; its write-back is queued)
        s.used = s.done = s.counted = false;
        s.layer = s.expert = -1;
        return r.seq;
    }
    // (DS4_RING_STICKY; the layer thread) at the start of a layer's enqueue on devs[0].st, before its router: the queued evict-aheads, in
    // order. Each: the owner marker re-checked under ring_mu (try_lock; busy: the record waits for the next layer), the table write-back for
    // (layer, expert) from its pinned entry on the compute stream, the slot's event on the same stream, ring_ev_ready[k] = seq. Everything this
    // thread queued before the event (any layer's router and expert kernels) precedes it; every later layer sees the cleared entry.
    // force (the host at a request's end, when the layer thread is done): blocking locks.
    void ring_ahead_drain(bool force) {
        if (!ring_sticky || !ring_on) return;
        std::unique_lock<std::mutex> aq(ring_aq_mu, std::defer_lock);
        if (force) aq.lock();
        else if (!aq.try_lock()) return;
        while (!ring_aq.empty()) {
            const AheadRec r = ring_aq.front();
            Layer& l = L[(size_t) r.layer];
            const size_t k = (size_t) r.k;
            bool same = false;
            {
                std::unique_lock<std::mutex> lk(ring_mu, std::defer_lock);
                if (force) lk.lock();
                else if (!lk.try_lock()) break;
                same = ring_own[(size_t) r.layer][(size_t) r.expert] == -1 && l.slot[(size_t) r.expert] == r.slot_seen;
            }
            if (same) {
                ring_pin[2 * (size_t) ring_n + k] = r.value;
                if (cudaMemcpyAsync(l.vram_tab + r.expert, &ring_pin[2 * (size_t) ring_n + k], 8, cudaMemcpyHostToDevice, devs[0].st) != cudaSuccess)
                    (void) cudaGetLastError();
            }
            if (cudaEventRecord(ring_ev[k], devs[0].st) != cudaSuccess) (void) cudaGetLastError();
            ring_ev_ready[k].store(r.seq, std::memory_order_release);
            ring_aq.pop_front();
        }
    }
    // (DS4_RING_INFLIGHT=auto; caller holds ring_mu; serve thread) the in-flight cap climbs on decode speed. Every 32 decode tokens a window's
    // tokens/s (steady_clock) is held in ring_win (the last 8). A window with a prompt pass in it is not measured: the baseline restarts. With 8
    // held: avg_now = the mean of the last 4, avg_prev = the mean of the 4 before. |avg_now / avg_prev - 1| < 0.03 holds. Else a fall flips dir
    // (the base step halves at each flip, to 1); cap += step dir, kept in [8, ring_n], and the 8 windows are cleared (the next comparison is at
    // the new cap).
    void ring_inflight_adjust() {
        const auto now = std::chrono::steady_clock::now();
        const uint64_t passes = prompt_passes.load(std::memory_order_acquire);
        if (!ring_have_base || passes != ring_adj_chunk) {   // (no baseline yet, or a prompt pass ran in the window: start a new one)
            ring_have_base = true;
            ring_adj_chunk = passes;
            ring_adj_tok = ring_tok;
            ring_adj_t0 = now;
            return;
        }
        const double secs = std::chrono::duration<double>(now - ring_adj_t0).count();
        const uint64_t toks = ring_tok - ring_adj_tok;
        ring_adj_tok = ring_tok;
        ring_adj_t0 = now;
        ring_adj_chunk = passes;
        if (secs <= 0.0 || toks == 0) return;
        const double tps = (double) toks / secs;
        ring_last_tps = tps;
        ring_win[ring_wpos] = tps;
        ring_wpos = (ring_wpos + 1) % 8;
        if (ring_nwin < 8) ++ring_nwin;
        if (ring_nwin < 8) return;
        double avg_now = 0.0, avg_prev = 0.0;
        for (int k = 1; k <= 4; ++k) {
            avg_now += ring_win[(ring_wpos - k + 8) % 8];
            avg_prev += ring_win[(ring_wpos - k - 4 + 16) % 8];
        }
        avg_now /= 4.0;
        avg_prev /= 4.0;
        if (avg_prev <= 0.0 || std::fabs(avg_now / avg_prev - 1.0) < 0.03) return;   // (the dead band: hold)
        if (avg_now < avg_prev) {
            ring_dir = -ring_dir;
            ++ring_flips;
            ring_base_step = std::max(1, ring_base_step / 2);
        }
        const int step = std::max(1, ring_base_step);
        int c = ring_inflight_max + step * ring_dir;
        c = std::min(ring_n, std::max(8, c));
        if (c != ring_inflight_max) {
            ring_inflight_max = c;
            ring_inflight_min_seen = std::min(ring_inflight_min_seen, c);
            ring_inflight_max_seen = std::max(ring_inflight_max_seen, c);
        }
        ring_last_step = step;
        ring_nwin = 0;   // (the next comparison uses 8 fresh windows at the new cap)
    }
    void ring_request(int li, const Req& r, int T) {
        if (li == 0) ++ring_tok;   // (serve_lane's thread only: the token's first trunk layer)
        if (ring_cost) ring_cost_snapshot();
        std::unique_lock<std::mutex> lk(ring_mu, std::try_to_lock);
        if (!lk.owns_lock()) {
            ++rc_skipped;
            return;
        }
        std::unique_lock<std::mutex> aqk(ring_aq_mu, std::try_to_lock);   // (sticky evict-aheads: the queue is free; else none this request)
        const bool ahead_ok = ring_sticky && aqk.owns_lock();
        std::unique_lock<std::mutex> qk(ring_qmu, std::try_to_lock);
        if (!qk.owns_lock()) {
            ++rc_skipped;
            return;
        }
        ring_reap();
        if (ring_inflight_auto && ring_tok - ring_adj_tok >= 32) ring_inflight_adjust();   // (DS4_RING_INFLIGHT=auto: every 32 decode tokens, ring_mu held)
        Layer& l = L[(size_t) li];
        if (ring_worth) {   // (DS4_RING_WORTH: the stand-in outcomes by the router's pick rank, once per layer request; Req::sub is 0 without stand-ins)
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < l.k_exp && i < kPicks; ++i) {
                    const int sb = r.sub[t][i];
                    if (sb == 0) continue;
                    sf_off[i] += 1.0;
                    if (sb == 2) sf_fail[i] += 1.0;
                    if (sf_off[i] > 1024.0) {
                        sf_off[i] *= 0.5;
                        sf_fail[i] *= 0.5;
                    }
                }
        }
        for (int k = 0; k < ring_n; ++k) {
            RingSlot& s = ring_s[(size_t) k];
            if (!s.used || s.layer != li || s.counted) continue;
            s.counted = true;
            bool picked = false;
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < l.k_exp; ++i) picked = picked || r.ids[t][i] == s.expert;
            if (s.done && !ring_bad[(size_t) k]) ++rc_landed;
            else ++rc_late;
            if (picked) ++rc_used;
            else if (s.done) ++rc_unused;
            // per distance: the pass that filled the slot; paid = the copy was picked and had landed (the rest of the picked are right but late)
            const int dq = s.dq;
            const bool paid = picked && s.done && !ring_bad[(size_t) k];
            ++rd_n[dq];
            rw_n[dq] += 1.0;
            if (paid) {
                ++rd_pay[dq];
                rw_pay[dq] += 1.0;
            } else if (picked) {
                ++rd_late_pick[dq];
            }
            if (rw_n[dq] > 512.0) {
                rw_n[dq] *= 0.5;
                rw_pay[dq] *= 0.5;
            }
            if (ring_worth) {   // (DS4_RING_WORTH=2's cell (dq, rank): the copy's worth = paid and needed; the pick's rank is its router's rank)
                const int rk = s.rk;
                double v = 0.0;
                if (paid) {
                    int pr = -1;   // (the router's pick: Req::orig; a stand-in's pick has its ids entry, which is what picked means)
                    for (int t = 0; t < T && pr < 0; ++t)
                        for (int i = 0; i < l.k_exp && pr < 0; ++i)
                            if (r.orig[t][i] == s.expert) pr = i;
                    for (int t = 0; t < T && pr < 0; ++t)
                        for (int i = 0; i < l.k_exp && pr < 0; ++i)
                            if (r.ids[t][i] == s.expert) pr = i;
                    if (pr >= 0) {
                        if (d_standin == nullptr || pr < standin_floor) v = 1.0;
                        else v = (sf_fail[pr] + 1.0) / (sf_off[pr] + 2.0);
                    }
                }
                cw_n[dq][rk] += 1.0;
                cw_val[dq][rk] += v;
                if (cw_n[dq][rk] > 256.0) {
                    cw_n[dq][rk] *= 0.5;
                    cw_val[dq][rk] *= 0.5;
                }
            }
        }
        if (ring_sticky) {   // (the landed slots stay: a pick of layer li's expert is its use now, the last one is its eviction's order)
            for (int k = 0; k < ring_n; ++k) {
                RingSlot& s = ring_s[(size_t) k];
                if (!s.used || s.layer != li) continue;
                bool picked = false;
                for (int t = 0; t < T; ++t)
                    for (int i = 0; i < l.k_exp; ++i) picked = picked || r.ids[t][i] == s.expert;
                if (!picked) continue;
                s.picked_once = true;
                ring_last[(size_t) k].store(ring_tok, std::memory_order_relaxed);
                if (s.done && !ring_bad[(size_t) k] && s.fill_tok < ring_tok) ++rc_reused;
            }
        } else {
            for (int k = 0; k < ring_n; ++k) {
                const RingSlot& s = ring_s[(size_t) k];
                if (s.used && s.done && (li == 0 || s.layer < li)) ring_free_slot(k);
            }
        }
        if (T != 1 || ahead_mode <= 0) return;
        int inflight = 0;
        for (const RingSlot& s : ring_s) inflight += s.used && !s.done;
        bool full = false;   // (non-sticky: no free slot this request - every later guess of it is counted in rc_noslot, none is queued)
        // the passes' order: 0, 1, 2 (the guesses 1 and 2 layers ahead, and (DS4_RING_FAR) 4 ahead); DS4_RING_WORTH: by worth, see ring_worth
        const int np = ring_far ? 3 : 2;
        int order[3] = {0, 1, 2};
        if (ring_worth && !ring_worth2) {
            // (until every pass that has guesses this request has 32 counts: the fixed order; a pass with none - e.g. no 2-ahead guesses
            // without DS4_LA_AHEAD2 - is not waited for: 6 Nov, rw1 never left the fixed order because pass 1 made no copies)
            bool live[3] = {false, false, false}, warm = false;
            for (int d = 0; d < np; ++d) live[d] = r.na[d] > 0;
            for (int d = 0; d < np; ++d)
                if (live[d]) warm = true;
            for (int d = 0; d < np; ++d) warm = warm && (!live[d] || rw_n[d] >= 32.0);
            if (warm) {
                const double w[3] = {rw_n[0] < 1.0 ? 0.0 : rw_pay[0] / rw_n[0], rw_n[1] < 1.0 ? 0.0 : rw_pay[1] / rw_n[1],
                                     rw_n[2] < 1.0 ? 0.0 : rw_pay[2] / rw_n[2]};
                for (int a = 1; a < 3; ++a)   // (insertion sort by worth, descending; a pass moves up only past a strictly lower one: stable)
                    for (int b = a; b > 0 && w[order[b - 1]] < w[order[b]]; --b) {
                        const int tmp = order[b - 1];
                        order[b - 1] = order[b];
                        order[b] = tmp;
                    }
                if (++ring_wreq % 8 == 0) {   // (exploration: the pass with the fewest counts goes first, the rest keep the worth order)
                    int lo = -1;   // (among the passes with guesses this request)
                    for (int d = 0; d < np; ++d)
                        if (live[d] && (lo < 0 || rw_n[d] < rw_n[lo])) lo = d;
                    if (lo < 0) lo = order[0];
                    int pos = 0;
                    while (order[pos] != lo) ++pos;
                    for (; pos > 0; --pos) order[pos] = order[pos - 1];
                    order[0] = lo;
                }
            }
            for (int pi = 0; pi < 3; ++pi) ring_order[pi] = order[pi];
        }
        // fill(q, i0, i1): the guesses i0 .. i1-1 of pass q (its own q keys the layer offset, guess offset, count and the eviction's
        // restriction). The body is the same for every ordering; a continue skips that guess, a return that pass.
        auto fill = [&](int q, int i0, int i1) {
            const int j = li + (q == 2 ? 4 : q + 1);
            if (j >= g.nl) return;   // (not break: with the worth order a later pass may still have a layer)
            Layer& n = L[(size_t) j];
            const int m = std::min(r.na[q], q == 0 ? kAhead1 : kPicks), off = q == 0 ? 0 : q == 1 ? kAhead1 : kAhead1 + kPicks;
            for (int i = i0; i < i1 && i < m; ++i) {
                const int e = r.ahead[0][off + i];
                if (e < 0 || e >= n.n_exp || e >= (int) n.slot.size()) continue;
                if (n.slot[(size_t) e] >= 0 || n.swap_pending || ring_own[(size_t) j][(size_t) e] >= 0) continue;
                if (lend_has(j, e)) continue;   // (DS4_LEND: lent or planned: the copy is in the arena, or coming)
                const int rl = ring_cost ? ring_rl[(size_t) j] : ring_ranks;   // (DS4_RING_RANKS, or DS4_RING_COST's R_j: only the guesses ranked below it are filled; the stand-ins cover the rest)
                // (DS4_STANDIN_BALANCE: an expert the balance keeps fast, state +1, is filled at any rank)
                const bool pref = bal_on && bal_state[(size_t) j * g.n_exp + (size_t) e].load(std::memory_order_relaxed) > 0;
                if (rl > 0 && i >= rl && !pref) {
                    ++rc_beyond;
                    continue;
                }
                if (store->find(j, e) < 0) {   // (not read yet: the read-ahead's, a later guess may find it)
                    ++rc_nostore;
                    continue;
                }
                if (full) {   // (no free slot earlier in this request: this guess would have been filled had one been free)
                    ++rc_noslot;
                    continue;
                }
                if (inflight >= ring_inflight_max) {
                    ++rc_throttled;
                    continue;
                }
                if (ring_q.size() > 4 * (size_t) ring_n) {   // the ring thread is behind: this fill is dropped (counted as throttled)
                    ++rc_throttled;
                    continue;
                }
                int k = -1, kev = -1;
                uint64_t aseq = 0;   // (an evict-ahead's record: the fill waits for it on the ring thread)
                for (int c = 0; c < ring_n && k < 0; ++c)
                    if (!ring_s[(size_t) c].used && (c < ring_n0 || ring_x_on.load(std::memory_order_acquire))) k = c;
                if (k < 0) {
                    if (!ring_sticky) {   // (the rest of this request's guesses: counted, not queued - the break's behaviour)
                        full = true;
                        ++rc_noslot;
                        continue;
                    }
                    // (a far fill, q 2, takes only a slot of a layer before li: an ahead slot is a nearer guess's, kept)
                    kev = ring_evict_pick(li, j, ahead_ok && q < 2);   // (sticky: the room of a landed slot (layers before li first), or none: this fill is dropped)
                    if (kev < 0) {
                        ++rc_throttled;
                        continue;
                    }
                }
                // the store's slot pinned while the copy is in flight (begin: no read, the slot is ready or not found here)
                std::vector<char> ok;
                std::vector<int> sl;
                store->begin(j, &e, 1, ok, sl);
                if (sl[0] < 0 || store->find(j, e) != sl[0]) {   // (given up in between: its pin dropped)
                    const std::vector<char> one(1, 1);
                    store->release(j, &e, 1, one);
                    continue;
                }
                if (kev >= 0) {   // (the eviction is queued before this fill's copy: the table entry back, then the copy, on ring_st)
                    if (ring_s[(size_t) kev].layer < li) {
                        ring_free_slot(kev);
                        ++rc_evicted;
                    } else {   // (a layer >= li: the write-back on the compute stream, ring_st waits for its event before the copy)
                        aseq = ring_evict_ahead_slot(kev);
                        ++rc_evicted_ahead;
                    }
                    k = kev;
                }
                RingSlot& s = ring_s[(size_t) k];
                RingItem it;
                it.fill = true;
                it.layer = j;
                it.expert = e;
                it.k = k;
                it.wait_seq = aseq;
                it.bytes = unit(n);
                it.src = store->blob(sl[0]);
                if (k >= ring_n0) ++rc_xfill;   // (DS4_LEND_RING: an arena slot; host counter only)
                // the slot's landed flag down before the fill is queued: the ring thread sets it only after this fill's copy, and a flag
                // still 1 from the slot's last copy would let ring_reap drop the store's pin before this copy has run
                ring_landed[(size_t) k].store(0, std::memory_order_release);
                ring_bad[(size_t) k] = false;   // (before the push: the ring thread sets it when the copy fails)
                ring_push_l(it);
                s.layer = j;
                s.expert = e;
                s.dq = (int8_t) q;
                s.rk = (int8_t) i;
                s.used = true;
                s.done = false;
                s.counted = false;
                s.fill_tok = ring_tok;
                s.picked_once = false;
                if (ring_sticky) ring_last[(size_t) k].store(ring_tok, std::memory_order_relaxed);
                ring_own[(size_t) j][(size_t) e] = k;
                ++rc_issued;
                if (q == 2) ++rc_far;   // (DS4_RING_FAR: a fill from the guesses 4 layers ahead)
                ++inflight;
            }
        };
        if (ring_worth2) {
            // DS4_RING_WORTH=2: every guess of every live pass, each by its own cell (cw_val / cw_n; under 16 counts: 0.5, so such cells keep the
            // order 0, 1, 2 then rank among themselves, the sort being stable). Every 8th request the least counted guesses go first.
            struct Cand {
                int q, i;
                double sc;
            };
            Cand cs[kAhead1 + 2 * kPicks];
            int nc = 0;
            const bool explore = ++ring_wreq % 8 == 0;
            for (int q = 0; q < np; ++q) {
                if (r.na[q] <= 0 || li + (q == 2 ? 4 : q + 1) >= g.nl || !(ring_only_mask & (1 << q))) continue;
                const int m = std::min(r.na[q], q == 0 ? kAhead1 : kPicks);
                for (int i = 0; i < m; ++i) {
                    const double cn = cw_n[q][i];
                    const double sc = explore ? -cn : cn < 16.0 ? 0.5 : cw_val[q][i] / cn;
                    cs[nc++] = Cand{q, i, sc};
                }
            }
            for (int a = 1; a < nc; ++a)   // (insertion sort, descending; a guess moves up only past a strictly lower one: stable)
                for (int b = a; b > 0 && cs[b - 1].sc < cs[b].sc; --b) {
                    const Cand tmp = cs[b - 1];
                    cs[b - 1] = cs[b];
                    cs[b] = tmp;
                }
            for (int c = 0; c < nc; ++c) fill(cs[c].q, cs[c].i, cs[c].i + 1);
        } else {
            for (int pi = 0; pi < np; ++pi)
                if (ring_only_mask & (1 << order[pi])) fill(order[pi], 0, kAhead1);   // (DS4_RING_ONLY: the passes it names only)
        }
    }
    // (the host thread at request end and at shutdown: queued fills synced and reaped, then the frees queued and synced; the frees' table
    // writes are on ring_st, so the barrier orders them before the next request)
    // (all: the shutdown's; with sticky the request ends keep the landed slots, so only all frees them then)
    void ring_drain(bool all = false) {
        if (!ring_on) return;
        ring_ahead_drain(true);   // (the queued evict-aheads: their records are the fills' waits, so they go before the barrier)
        ring_barrier();
        {
            std::lock_guard<std::mutex> lk(ring_mu);
            std::lock_guard<std::mutex> qk(ring_qmu);
            ring_reap();
            if (all || !ring_sticky)
                for (int k = 0; k < ring_n; ++k)
                    if (ring_s[(size_t) k].used) ring_free_slot(k);
        }
        ring_barrier();
    }
    void ring_print() const {
        std::fprintf(stderr,
                     "ds4: request: ring: %llu copies, %llu landed in time, %llu used, %llu late, %llu unused, %llu throttled, %llu no free slot, %llu not in the store, %llu skipped (busy)",
                     (unsigned long long) rc_issued, (unsigned long long) rc_landed, (unsigned long long) rc_used, (unsigned long long) rc_late,
                     (unsigned long long) rc_unused, (unsigned long long) rc_throttled, (unsigned long long) rc_noslot, (unsigned long long) rc_nostore, (unsigned long long) rc_skipped);
        if (ring_ranks > 0 || ring_cost) std::fprintf(stderr, ", %llu beyond the ranks", (unsigned long long) rc_beyond);
        if (ring_sticky)
            std::fprintf(stderr, ", %llu reused, %llu evicted, %llu evicted ahead", (unsigned long long) rc_reused, (unsigned long long) rc_evicted,
                         (unsigned long long) rc_evicted_ahead);
        if (ring_move) std::fprintf(stderr, ", %llu moved", (unsigned long long) rc_moved);
        if (ring_cost) std::fprintf(stderr, ", cost %.2f..%.2f us/MB, mean R %.2f", ring_cmin, ring_cmax, ring_rmean);
        if (lend_ring) std::fprintf(stderr, " x %llu", (unsigned long long) rc_xfill);   // (DS4_LEND_RING: fills into the chunk arena's slots)
        if (ring_inflight_auto)
            std::fprintf(stderr, " cap %d (min %d, max %d, last window %.2f tok/s, step %d)", ring_inflight_max, ring_inflight_min_seen, ring_inflight_max_seen, ring_last_tps, ring_last_step);   // (DS4_RING_INFLIGHT=auto)
        if (ring_far) std::fprintf(stderr, " far %llu", (unsigned long long) rc_far);   // (DS4_RING_FAR: the fills from the guesses 4 layers ahead)
        for (int d = 0; d < 3; ++d)   // (per distance, the pass that filled the copies: 1, 2 or 4 layers ahead)
            if (rd_n[d] > 0)
                std::fprintf(stderr, " d%d %llu/%llu paid (%llu right but late)", d == 2 ? 4 : d + 1, (unsigned long long) rd_pay[d],
                             (unsigned long long) rd_n[d], (unsigned long long) rd_late_pick[d]);
        if (ring_worth && !ring_worth2)
            std::fprintf(stderr, " order %d,%d,%d", ring_order[0] == 2 ? 4 : ring_order[0] + 1, ring_order[1] == 2 ? 4 : ring_order[1] + 1,
                         ring_order[2] == 2 ? 4 : ring_order[2] + 1);   // (DS4_RING_WORTH=1: the distances in the last request's pass order)
        if (ring_worth2) {   // (DS4_RING_WORTH=2: the five best warm cells (16+ counts) by worth, then the stand-in failure rate by pick rank)
            bool taken[3][kAhead1] = {};
            for (int b = 0; b < 5; ++b) {
                int bq = -1, bi = -1;
                double bs = -1.0;
                for (int q = 0; q < 3; ++q)
                    for (int i = 0; i < (q == 0 ? kAhead1 : kPicks); ++i)
                        if (!taken[q][i] && cw_n[q][i] >= 16.0 && cw_val[q][i] / cw_n[q][i] > bs) {
                            bs = cw_val[q][i] / cw_n[q][i];
                            bq = q;
                            bi = i;
                        }
                if (bq < 0) break;
                taken[bq][bi] = true;
                std::fprintf(stderr, " best d%dr%d %.2f", bq == 2 ? 4 : bq + 1, bi + 1, bs);
            }
            std::fprintf(stderr, " sfail");
            for (int rk = 0; rk < kPicks; ++rk) std::fprintf(stderr, " %.2f", (sf_fail[rk] + 1.0) / (sf_off[rk] + 2.0));
        }
        if (store_early > 0) std::fprintf(stderr, " early %llu", (unsigned long long) rc_early.load(std::memory_order_relaxed));   // (DS4_STORE_EARLY)
        if (store_protect && store)   // (DS4_STORE_PROTECT: guess reads given up for a want, demand reads that took a wanted slot)
            std::fprintf(stderr, " protect drop %lld forced %lld", (long long) store->stats().protect_drop.load(), (long long) store->stats().protect_forced.load());
        std::fprintf(stderr, "\n");
    }

    // ---- DS4_LEND (Avalon point 1): the chunk buffers' arena holds experts while no chunked prompt pass runs.
    // Measured 1 Nov: the chunk buffers take ~1.76 GB of the card; without them 475 experts fit instead of 270. Here the same bytes
    // hold experts between passes: lend_request plans them (hottest first, the trunk's experts the cards do not hold), the lend thread
    // copies them in, cache_tick_swaps publishes the copies into vram_tab between windows, and lend_reclaim takes the arena back
    // before a chunked pass (fill stopped, the published entries zeroed, the arena zeroed) - the pass then runs as it always did.
    // Default: on with the ring (DS4_RING asks for it; DS4_LEND=0 turns it off); with the ring off it is off unless DS4_LEND=1.
    static bool ring_requested() {
        const char* r = std::getenv("DS4_RING");
        return r != nullptr && std::atoi(r) > 0;
    }
    // a switch that is on with the ring: unset = on when the ring is asked for, "0" = off, any other value = on
    static bool on_with_ring(const char* name) {
        const char* v = std::getenv(name);
        return v != nullptr ? std::atoi(v) != 0 : ring_requested();
    }
    void lend_check() {
        lend_on = false;
        const char* env = std::getenv("DS4_LEND");
        if (env != nullptr ? std::strcmp(env, "1") != 0 : !ring_requested()) return;
        const char* why = nullptr;
#if defined(STRATA_METAL)
        why = "a Metal build";
#else
        if (devs.size() != 1) why = "more than one device";
        else if (chunk <= 0) why = "no chunked prompt path";
        else if (!o.expert_cache) why = "the expert cache is off";
        else
            for (const Layer& l : L)
                if (!l.mtp && l.n_exp > 0 && l.nm != 1) {
                    why = "a trunk layer's experts are in a group";
                    break;
                }
#endif
        if (why != nullptr) {
            std::fprintf(stderr, "ds4: DS4_LEND: off (%s)\n", why);
            return;
        }
        lend_on = true;
    }
    // after the expert cache's threads (the layers' experts are placed): the bookkeeping, the fill's stream and staging, the fill thread.
    // The first plan is asked for by start_warm, once the warm-up has run (it writes the same buffers).
    void lend_init() {
        if (!lend_on) return;
        cudaSetDevice(devs[0].id);
        std::string err;
        size_t maxb = 0;
        lend_ntot = 0;
        lend_of.assign(L.size(), std::vector<int>());
        for (size_t il = 0; il < L.size(); ++il) {
            const Layer& l = L[il];
            lend_of[il].assign((size_t) l.n_exp, -1);
            lend_ntot += (size_t) l.n_exp;
            if (!l.mtp) maxb = std::max(maxb, lend_esize(l));
        }
        if (!halloc(lend_stage, maxb, err) || !halloc(lend_pin, 2 * lend_ntot + 2, err) ||
            cudaStreamCreateWithFlags(&lend_st, cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            lend_on = false;
            std::fprintf(stderr, "ds4: DS4_LEND: off (the fill's staging or stream would not allocate)\n");
            return;
        }
        lend_th = std::thread([this] { lend_loop(); });
    }
    // the fill thread: each planned expert's blob is built from its host parts (parts_to_blob, the cache's own layout) into the staging
    // buffer and copied into the arena on lend_st. Between two copies it looks at lend_stop; lend_reclaim waits for lend_busy to fall.
    void lend_loop() {
        cudaSetDevice(devs[0].id);
        for (;;) {
            std::vector<std::pair<int, int>> plan;
            {
                std::unique_lock<std::mutex> lk(lend_mu);
                lend_cv.wait(lk, [this] { return lend_quit || lend_want; });
                if (lend_quit) return;
                lend_want = false;
                plan.swap(lend_plan);
                lend_busy.store(1);
            }
            size_t off = 0;
            for (const std::pair<int, int>& pe : plan) {
                if (lend_stop.load()) break;
                const int il = pe.first, e = pe.second;
                Layer& l = L[(size_t) il];
                bool go = false;
                std::array<uint8_t*, 4> parts{};
                {   // (the host's hh / slot / swap_pending writes are under lend_mu too: cache_tick_swaps)
                    std::lock_guard<std::mutex> lk(lend_mu);
                    go = lend_of[(size_t) il][(size_t) e] == -2 && l.slot[(size_t) e] < 0 && !l.swap_pending;
                    // a GGUF layer (MXFP4) is read from its file as swap_in_mx does (read_mx_file: pread into the caller's buffer, reentrant)
                    const bool mx = l.lay.fmt == gg::kFmtMXFP4;
                    if (go && !mx)
                        for (int X = 0; go && X < NH; ++X) go = l.hh[(size_t) e][(size_t) X] != nullptr;
                    if (go && !mx) parts = l.hh[(size_t) e];   // (snapshot: the blob is built outside the lock - a cold file page may fault)
                    if (!go && lend_of[(size_t) il][(size_t) e] == -2) lend_of[(size_t) il][(size_t) e] = -1;
                }
                if (!go) continue;
                if (l.lay.fmt == gg::kFmtMXFP4) {
                    if (!read_mx_file(l, e, lend_stage)) {
                        std::lock_guard<std::mutex> lk(lend_mu);
                        if (lend_of[(size_t) il][(size_t) e] == -2) lend_of[(size_t) il][(size_t) e] = -1;
                        continue;
                    }
                } else {
                    parts_to_blob(l, parts, lend_stage);   // (no lock held: lend_mu is taken by cache_tick_swaps between windows)
                }
                {   // re-check: the expert may have moved (a swap, a drop) while its blob was built
                    std::lock_guard<std::mutex> lk(lend_mu);
                    go = lend_of[(size_t) il][(size_t) e] == -2 && l.slot[(size_t) e] < 0 && !l.swap_pending &&
                         (l.lay.fmt == gg::kFmtMXFP4 || l.hh[(size_t) e] == parts);
                    if (!go && lend_of[(size_t) il][(size_t) e] == -2) lend_of[(size_t) il][(size_t) e] = -1;
                }
                if (!go) continue;
                const size_t bytes = lend_esize(l);
                const size_t need = align256(bytes);
                if (off + need > lend_bytes) break;   // (the plan was cut to the arena: a guard)
                uint8_t* dst = lend_base + off;
                if (cudaMemcpyAsync(dst, lend_stage, bytes, cudaMemcpyHostToDevice, lend_st) != cudaSuccess ||
                    cudaStreamSynchronize(lend_st) != cudaSuccess) {
                    (void) cudaGetLastError();
                    std::lock_guard<std::mutex> lk(lend_mu);
                    if (lend_of[(size_t) il][(size_t) e] == -2) lend_of[(size_t) il][(size_t) e] = -1;
                    continue;
                }
                {
                    std::lock_guard<std::mutex> lk(lend_mu);
                    lend_ready.push_back({il, e, dst});
                    lend_dirty = true;
                }
                off += need;
            }
            lend_busy.store(0);
        }
    }
    // the host: the next fill's plan - the trunk's experts the cards do not hold (not the ring's, not planned, not lent), hottest first,
    // as many as the arena takes; they are marked -2 (planned). Nothing is planned while a plan, a fill or a lent set is still there.
    void lend_request() {
        if (!lend_on) return;
        if (lend_ring) {   // (DS4_LEND_RING: the arena is the ring's again; no fixed experts are planned)
            ring_x_on.store(true, std::memory_order_release);
            return;
        }
        std::unique_lock<std::mutex> rlk(ring_mu, std::defer_lock);   // (DS4_RING: the ring's ownership of the experts)
        if (ring_on) rlk.lock();
        std::lock_guard<std::mutex> lk(lend_mu);
        if (lend_want || lend_busy.load() != 0 || !lend_plan.empty() || !lend_ents.empty() || !lend_ready.empty()) return;
        struct Cand {
            float heat;
            int il, e;
            float tail;   // (STRATA_PROMPT_TAIL: its rate in the prompt's last chunk; 0: none, or the switch off)
        };
        std::vector<Cand> cand;
        for (size_t il = 0; il < L.size(); ++il) {
            const Layer& l = L[il];
            if (l.mtp || l.cpu_only || l.n_exp <= 0) continue;
            if (copy_mode && l.lay.fmt == gg::kFmtMXFP4) {   // (copy mode: read_mx reads the RAM slots the cache's RAM swaps move)
                if (!lend_mx_said) {
                    lend_mx_said = true;
                    std::fprintf(stderr, "ds4: DS4_LEND: copy mode's GGUF layers are not lent\n");
                }
                continue;
            }
            for (int e = 0; e < l.n_exp; ++e) {
                if (l.slot[(size_t) e] >= 0 || lend_of[il][(size_t) e] != -1) continue;
                if (ring_on && ring_own[il][(size_t) e] != -1) continue;
                const size_t j = il * g.n_exp + (size_t) e;
                cand.push_back({l.heat[(size_t) e], (int) il, e, j < tail_rate.size() ? tail_rate[j] : 0.0f});
            }
        }
        // (STRATA_PROMPT_TAIL, as main's refill: the tail's experts first, the highest rate first, ties by the lower index; the rest by
        // heat - all of them when there is no tail)
        std::stable_sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) {
            return a.tail != b.tail ? a.tail > b.tail : a.tail == 0.0f && a.heat > b.heat;
        });
        tail_rate.clear();   // (this plan only)
        size_t tot = 0;
        for (const Cand& c : cand) {
            const size_t need = align256(lend_esize(L[(size_t) c.il]));
            if (tot + need > lend_bytes) break;
            tot += need;
            lend_plan.push_back({c.il, c.e});
            lend_of[(size_t) c.il][(size_t) c.e] = -2;
            tail_lent += c.tail > 0.0f;
        }
        lend_plan_n = lend_plan.size();
        lend_plan_bytes = tot;
        if (!lend_plan.empty()) {
            lend_want = true;
            lend_cv.notify_one();
        }
    }
    // the host, before a chunked pass: the fill stops at its next expert and is waited for; the published entries leave vram_tab (zeroed on
    // devs[0].st - only those still theirs: a swap that took the expert since keeps its table entry); the plan and the copies not yet
    // published are dropped; the arena is zeroed as at load. The pass then owns the arena.
    // (DS4_LEND_RING) the host, before a chunked pass: no fill takes an arena slot any more (ring_x_on), and the arena's slots in use are freed
    // as their copies land (ring_reap, then ring_free_slot: their table entries go back on the ring thread). Waits up to 5 s; then a barrier
    // syncs the ring's copies (every issued copy has landed) and whatever is still in use is freed. Lock order as ring_drain: ring_mu, ring_qmu.
    void ring_x_release() {
        {
            std::lock_guard<std::mutex> lk(ring_mu);
            ring_x_on.store(false, std::memory_order_release);
        }
        ring_ahead_drain(true);   // (the queued evict-aheads of the arena's slots: their records first)
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            bool busy = false;
            {
                std::lock_guard<std::mutex> lk(ring_mu);
                std::lock_guard<std::mutex> qk(ring_qmu);
                ring_reap();
                for (int k = ring_n0; k < ring_n; ++k) {
                    if (!ring_s[(size_t) k].used) continue;
                    if (ring_landed[(size_t) k].load(std::memory_order_acquire) == 1) ring_free_slot(k);
                    else busy = true;
                }
            }
            if (!busy) break;
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5)) {
                std::fprintf(stderr, "ds4: DS4_LEND_RING: a copy into the arena did not land in 5 s: a barrier, then the rest are freed\n");
                break;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        ring_barrier();   // (the ring thread's queue done and ring_st synced: every copy issued has landed)
        {
            std::lock_guard<std::mutex> lk(ring_mu);
            std::lock_guard<std::mutex> qk(ring_qmu);
            ring_reap();
            for (int k = ring_n0; k < ring_n; ++k)
                if (ring_s[(size_t) k].used) ring_free_slot(k);
        }
        ring_barrier();   // (the frees' table writes done)
        cudaSetDevice(devs[0].id);
        if (cudaStreamSynchronize(devs[0].st) != cudaSuccess) (void) cudaGetLastError();
    }
    void lend_reclaim() {
        if (!lend_on) return;
        {
            std::lock_guard<std::mutex> lk(lend_mu);
            lend_want = false;
            lend_stop.store(true);
        }
        while (lend_busy.load() != 0) std::this_thread::sleep_for(std::chrono::microseconds(100));
        lend_stop.store(false);
        if (lend_ring) ring_x_release();   // (DS4_LEND_RING: the arena's ring slots given back first - the zeroing below follows)
        std::vector<std::pair<int, int>> zero;
        bool dirty = false;   // (a fill wrote the arena since it was last zeroed)
        {
            std::unique_lock<std::mutex> rlk(ring_mu, std::defer_lock);   // (card_n: the ring's writes are under ring_mu; the order ring_mu, lend_mu as elsewhere)
            if (ring_on) rlk.lock();
            std::lock_guard<std::mutex> lk(lend_mu);
            dirty = lend_dirty;
            lend_dirty = false;
            for (size_t i = 0; i < lend_ents.size(); ++i) {
                const LendEnt& x = lend_ents[i];
                if (lend_of[(size_t) x.layer][(size_t) x.expert] == (int) i) {
                    zero.push_back({x.layer, x.expert});
                    card_n[(size_t) x.layer] -= 1;   // (card_n: its table entry is zeroed below)
                }
            }
            lend_ents.clear();
            lend_plan.clear();
            lend_ready.clear();
            for (std::vector<int>& v : lend_of) std::fill(v.begin(), v.end(), -1);
        }
        if (!zero.empty()) {
            cudaSetDevice(devs[0].id);
            for (size_t k = 0; k < zero.size(); ++k) {
                lend_pin[lend_ntot + k] = 0ull;
                (void) cudaMemcpyAsync(L[(size_t) zero[k].first].vram_tab + zero[k].second, &lend_pin[lend_ntot + k], 8,
                                       cudaMemcpyHostToDevice, devs[0].st);
            }
        }
        cudaSetDevice(devs[0].id);
        if (cudaStreamSynchronize(devs[0].st) != cudaSuccess) (void) cudaGetLastError();
        if (cudaStreamSynchronize(lend_st) != cudaSuccess) (void) cudaGetLastError();
        if (ring_on) ring_barrier();   // (the ring's own work: queued before, done now)
        if (dirty && lend_base != nullptr && lend_bytes > 0) {
            (void) cudaMemsetAsync(lend_base, 0, lend_bytes, devs[0].st);
            if (cudaStreamSynchronize(devs[0].st) != cudaSuccess) (void) cudaGetLastError();
        }
    }
    // (cache_tick_swaps, under lend_mu and ring_mu when DS4_RING): the copies that landed go into vram_tab, unless their expert got onto the
    // card another way meanwhile (a swap, the ring) - then the copy is simply unused
    void lend_publish() {
        if (lend_ready.empty()) return;
        cudaSetDevice(devs[0].id);
        std::vector<LendEnt> ready;
        ready.swap(lend_ready);
        for (const LendEnt& r : ready) {
            Layer& l = L[(size_t) r.layer];
            const size_t e = (size_t) r.expert;
            const bool took = l.slot[e] >= 0 || (ring_on && ring_own[(size_t) r.layer][e] != -1);
            if (took) {
                lend_of[(size_t) r.layer][e] = -1;
                continue;
            }
            const size_t i = lend_ents.size();
            lend_pin[i] = (unsigned long long) r.ptr;
            (void) cudaMemcpyAsync(l.vram_tab + e, &lend_pin[i], 8, cudaMemcpyHostToDevice, devs[0].st);
            lend_of[(size_t) r.layer][e] = (int) i;
            card_n[(size_t) r.layer] += 1;   // (card_n: the published copy's entry is set above)
            lend_ents.push_back(r);
            ++lend_published;
        }
        if (!lend_pub_said && !lend_ents.empty()) {
            lend_pub_said = true;
            double gb = 0;
            size_t inv = 0;
            for (const LendEnt& x : lend_ents) gb += (double) lend_esize(L[(size_t) x.layer]);
            for (const Layer& l : L)
                if (!l.mtp)
                    for (int e = 0; e < l.n_exp; ++e) inv += l.slot[(size_t) e] >= 0;
            std::fprintf(stderr, "ds4: DS4_LEND: %zu experts lent (%.2f GB) on top of the %zu in VRAM\n", lend_ents.size(), gb / 1e9, inv);
        }
    }
    // a lent expert is not a swap candidate (its copy is in the arena, not in a slot): lend_on only
    bool lend_has(int il, int e) const { return lend_on && lend_of[(size_t) il][(size_t) e] != -1; }
    // bytes of one lent expert in the arena: a GGUF layer's (MXFP4) is what swap_in_mx copies into a slot, else its blob
    static size_t lend_esize(const Layer& l) { return l.lay.fmt == gg::kFmtMXFP4 ? unit(l) : l.blob; }
    void lend_print() {
        std::lock_guard<std::mutex> lk(lend_mu);
        double gb = 0;
        for (const LendEnt& x : lend_ents) gb += (double) lend_esize(L[(size_t) x.layer]);
        std::fprintf(stderr, "ds4: request: lend %zu/%zu experts (%.2f GB)\n", lend_ents.size(), lend_plan_n, gb / 1e9);
    }

    // lookahead on the CPU lane: request r (layer li, seq) carries the device's guesses for the next layers - the
    // guessed experts read from the files asked for now (each once a window), the guesses kept for the hit counts
    std::vector<std::pair<const void*, size_t>> pf_want;
    void ahead_ask(int li, const Req& r, unsigned seq, int T) {
        pf_want.clear();
        // DS4_STORE_PROTECT: each guess is for its layer's position in the token it is made in (past the last trunk layer: the next token's)
        const bool prot = store_protect && store && !L[(size_t) li].mtp;
        for (int q = 0; q < 3; ++q) {   // the guesses 1, 2 and (the learner's) 4 layers ahead
            const int a = q == 2 ? 4 : q + 1, off = q == 0 ? 0 : q == 1 ? kAhead1 : kAhead1 + kPicks;
            const int m = std::min(r.na[q], q == 0 ? kAhead1 : kPicks), j = li + a;
            if (m <= 0 || j >= (int) L.size()) continue;
            const Layer& n = L[(size_t) j];
            const uint64_t wpos = prot_tok * (uint64_t) g.nl + (uint64_t) j;
            uint8_t* fl = ahead_fl.data() + (size_t) j * 1024;
            uint8_t* rk = ahead_rank.data() + (size_t) j * 1024;
            if (ahead_for[(size_t) j] != seq + (unsigned) a) {
                std::memset(fl, 0, 1024);
                std::memset(rk, 0, 1024);
                ahead_for[(size_t) j] = seq + (unsigned) a;
            }
            // STRATA_LA_TAIL_READ=2 with the stand-ins on: only the guesses ranked below the floor are read (the rest are counted)
            const int lim = d_standin != nullptr && la_tail_read == 2 && standin_floor > 0 ? std::min(m, standin_floor) : m;
            // DS4_STORE_EARLY=N: the guesses 2 and 4 layers ahead (not the next layer's) read ranks i < N as well (lim_new >= lim)
            const int lim_new = store_early > 0 && a != 1 ? std::max(lim, std::min(m, store_early)) : lim;
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < m; ++i) {
                    const int e = r.ahead[t][off + i];
                    if (e < 0 || e >= n.n_exp || e >= (int) n.slot.size()) continue;
                    fl[e] |= a == 4 ? 16 : a == 2 ? 4 : (i < n.k_exp ? 3 : 2);   // (16: 4 layers before)
                    if (a == 1 && (rk[e] == 0 || rk[e] > i + 1)) rk[e] = (uint8_t) (i + 1);
                    if (prot && !(fl[e] & 32)) {   // (once per expert and request: its slot, if it has one, is kept until the position)
                        fl[e] |= 32;
                        store->want(j, e, wpos);
                    }
                    if (i >= lim_new || (fl[e] & 8)) continue;
                    // STRATA_LA_TAIL_READ=3: a guess at or above the floor is read only when its stand-in would likely fail
                    const bool tail_gate = tail3_on && i >= standin_floor;
                    if (tail_gate) {
                        ++tail_g;
                        if (!(tail_pred(j, e, i) > tail_thr.load(std::memory_order_relaxed))) continue;
                    }
                    if (!file_read(n, e)) continue;
                    fl[e] |= 8;
                    if (i >= lim) rc_early.fetch_add(1, std::memory_order_relaxed);   // (DS4_STORE_EARLY: a read beyond the mode-2 ranks)
                    if (tail_gate) ++tail_gr;
                    if (store) store->prefetch(j, e, prot ? wpos : 0, li);   // (S13: li is the look-ahead that asks: DS4_RA_ORDER's freshest-first key)
                    else
                        for (int q = 0; q < 3; ++q) pf_want.push_back({mx_mat(n, e, q), mx_part_bytes(n, q)});
                    ++st.ahead_pf;
                }
        }
        if (pf_want.empty()) return;
        {
            std::lock_guard<std::mutex> lk(pf_mu);
            pf_q.insert(pf_q.end(), pf_want.begin(), pf_want.end());
        }
        pf_cv.notify_one();
    }

    // the decode path's host side: each published routing in turn - its CPU lane experts (if any) into the answer's
    // part, then the answer's seq.  Spins while requests come (a token's 40 layers), naps after 2 ms without one (DS4_LANE_SPIN_MS
    // sets the spin in ms: a decode layer can take longer than 2 ms on some cards, then the thread naps before every request).
    void serve_lane() {
        unsigned next = 1;
        auto last = std::chrono::steady_clock::now();
        std::vector<Ent> ents;
        static const long spin_ms = std::getenv("DS4_LANE_SPIN_MS") ? std::atol(std::getenv("DS4_LANE_SPIN_MS")) : 2;
        while (!quit.load(std::memory_order_relaxed)) {
            Req& r = reqs[next % kRing];
            if (*(volatile unsigned*) &r.seq != next) {
                cpu_relax();
                if (std::chrono::steady_clock::now() - last > std::chrono::milliseconds(spin_ms))
                    std::this_thread::sleep_for(std::chrono::microseconds(20));
                continue;
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            const int li = layer_of[next % kRing].load(std::memory_order_acquire);
            Resp& rp = resps[next % kRing];
            const int T = std::max(1, std::min(kWin, r.T));
            for (int t = 0; t < T; ++t) rp.cpu[t] = 0;
            const auto pc_t0 = std::chrono::steady_clock::now();
            if (li >= 0 && li < (int) L.size()) {
                Layer& l = L[(size_t) li];
                if (pcie_on && !l.mtp) pcie_enqueue(li, r, next);   // (DS4_PCIE_BALANCE: the PCIe picks' copies, before the CPU lane's work)
                uint32_t* pr = prof.data() + (size_t) li * g.n_exp;
                ents.clear();
                // the Monitor's timeline (ds4_timeline.hpp): this layer's stamps, the trunk's layers only (no effect on the work)
                const bool tlo = tl::on() && !l.mtp;
                int64_t tlt[7] = {};
                int64_t tl_w0 = 0, tl_m0 = 0;
                if (tlo) tlt[0] = tlt[1] = tlt[2] = tl::ns();
                if (store && li > 0 && li < g.nl) store->cancel_stale(li - 1);   // (guesses for layers the token has passed: dropped unread)
                // S13 (DS4_RA_ORDER): one window = the layer-0 request of a token (or prompt chunk); one line per 1024 windows
                if (store && li == 0 && !l.mtp && store->ra_order_on() && (ra_wins.fetch_add(1, std::memory_order_relaxed) + 1) % 1024 == 0) {
                    uint64_t picks = 0, moved = 0;
                    store->ra_order_counts(picks, moved);
                    std::fprintf(stderr, "ds4: read-ahead order: %llu guess reads, %llu taken out of queue order (next layer first), %llu windows\n",
                                 (unsigned long long) picks, (unsigned long long) moved, (unsigned long long) (ra_wins.load(std::memory_order_relaxed)));
                }
                if (store_protect && store && !l.mtp && li < g.nl) {   // (DS4_STORE_PROTECT: this layer's position; the token's first trunk layer counts the token)
                    if (li == 0) ++prot_tok;
                    store->set_pos(prot_tok * (uint64_t) g.nl + (uint64_t) li);
                }
                // lookahead: the guesses made for this layer (when they are for this request), counted on decode
                const uint8_t* fl = T == 1 && !ahead_for.empty() && ahead_for[(size_t) li] == next
                                        ? ahead_fl.data() + (size_t) li * 1024 : nullptr;
                // the window's CPU-lane picks by expert (up to 8 tokens an entry), their weights by entry row
                float wv[kWin * kPicks];
                int tok_of[kWin * kPicks];
                int nslots = 0;
                std::vector<std::pair<int, int>> picks;   // (expert, t * kPicks + i), CPU-lane only
                // (T <= 127 only: the header's T is 7 bits beside the guesses flag - a prompt chunk of more tokens wrapped it and broke every
                //  record after it, 6 Nov)
                if (trace_f != nullptr && !l.mtp && T <= 127) {   // DS4_TRACE=file: one record a route request: u8 layer, u8 T, T x k int16 expert ids
                    // DS4_TRACE_AHEAD=1: T has bit 7 set and the guesses follow: u8 na1, u8 na2, T x (na1 + na2) int16 (the
                    // next layer's likely picks by rank, then the one after's), as the lookahead made them for THIS layer's
                    // predecessors (the request carries the guesses for the layers after it)
                    // (the record is built first and written in one fwrite under a lock: lanes of several threads interleaved their
                    //  pieces and broke the file, 6 Nov)
                    static const bool with_ahead = std::getenv("DS4_TRACE_AHEAD") != nullptr;
                    static std::mutex trace_mu;
                    std::vector<uint8_t> rec;
                    rec.reserve(4 + (size_t) T * 2 * (size_t) (l.k_exp + kAhead1 + kPicks));
                    auto put16 = [&rec](int v) {
                        const int16_t s = (int16_t) v;
                        rec.push_back((uint8_t) (s & 0xff));
                        rec.push_back((uint8_t) ((s >> 8) & 0xff));
                    };
                    rec.push_back((uint8_t) li);
                    rec.push_back((uint8_t) (T | (with_ahead ? 0x80 : 0)));
                    for (int t = 0; t < T; ++t)
                        for (int i = 0; i < l.k_exp; ++i) put16(r.ids[t][i]);
                    if (with_ahead) {
                        const uint8_t na[2] = {(uint8_t) std::max(0, std::min(r.na[0], kAhead1)), (uint8_t) std::max(0, std::min(r.na[1], kPicks))};
                        rec.push_back(na[0]);
                        rec.push_back(na[1]);
                        for (int t = 0; t < T; ++t) {
                            for (int i = 0; i < na[0]; ++i) put16(r.ahead[t][i]);
                            for (int i = 0; i < na[1]; ++i) put16(r.ahead[t][kAhead1 + i]);
                        }
                    }
                    std::lock_guard<std::mutex> tk(trace_mu);
                    std::fwrite(rec.data(), 1, rec.size(), trace_f);
                }
                const bool xc = xs_any && !l.mtp && l.il < g.nl && xs_count.load(std::memory_order_acquire);   // (DS4_CROSS_SWAP / DS4_SLOT_SHARE: count this window's picks)
                const bool dsk = disk_skip_w > 0.0f && !l.mtp && li >= disk_skip_from && li < g.nl;
                // DS4_LAYER_*: this trunk layer's per-layer rule (null: the flat rule as before)
                const bool lrt = lrule != nullptr && !l.mtp && li < g.nl;
                if (lrt && li == 0) lrule->window_begin();
                const bool lr_feed = lrt && li >= disk_skip_from && lrule->feeding();
                const bool lr_exact = lrt && lrule->learning(li);   // (DS4_LAYER_LEARN: not settled yet: no weight-rule skip here, the CPU lane's picks are measured)
                const float dsk_tau = lrt ? lrule->tau(li) : disk_skip_w;
                float lr_x[kWin * kPicks];
                int lr_n = 0;
                const int dsk_rank = d_standin != nullptr ? standin_floor : disk_skip_rank_set;   // (DISK_SKIP_W: the first rank it may leave out)
                const bool plo = pl_on && !l.mtp && li < g.nl;   // DS4_PLACE_BY_MISS: this trunk layer's picks and non-skippable misses (flushed after the loop)
                uint32_t pk_n = 0, ms_n = 0;
                for (int t = 0; t < T; ++t) {
                    float wsum = 0.0f;   // (DISK_SKIP_W: the token's route weights)
                    if (dsk || lr_feed)
                        for (int i = 0; i < l.k_exp; ++i)
                            if (r.ids[t][i] >= 0 && r.ids[t][i] < l.n_exp) wsum += r.w[t][i];
                    for (int i = 0; i < l.k_exp; ++i) {
                        const int e = r.ids[t][i];
                        if (e < 0 || e >= l.n_exp) continue;
                        ++pr[e];
                        if (plo) ++pk_n;
                        l.heat[(size_t) e] += 1.0f;
                        // S9 (DS4_SWAP_SECOND_PASS): a pick a stand-in replaced is demand for the expert it replaced (the second pass of the swap round),
                        // where the stand-in's logit gap is at least DS4_SWAP2_GAP; the heat above counted the substitute
                        if (swap2_on && r.sub[t][i] == 1 && r.gap[t][i] >= swap2_gap && r.orig[t][i] >= 0 && r.orig[t][i] < l.n_exp && !l.rep2.empty()) {
                            l.rep2[(size_t) r.orig[t][i]] += 1.0f;
                            ++st.swap2_repl;
                        }
                        if (xc) xs_pick[(size_t) l.il].fetch_add(1, std::memory_order_relaxed);
                        if (bal_on && T == 1 && !l.mtp && li < g.nl) {   // (DS4_STANDIN_BALANCE: the decode picks' router weights; the serve lane is the only writer)
                            std::atomic<float>& u = bal_use[(size_t) li * g.n_exp + (size_t) e];
                            u.store(u.load(std::memory_order_relaxed) + r.w[t][i], std::memory_order_relaxed);
                        }
                        if (fl != nullptr) {
                            ++st.ahead_picks;
                            st.ahead_hit_k += fl[e] & 1;
                            st.ahead_hit += (fl[e] & 6) != 0;
                            st.ahead_hit2 += (fl[e] >> 2) & 1;
                        }
                        if (tail3_on && r.sub[t][i] != 0 && i >= standin_floor && !l.mtp && r.orig[t][i] >= 0 && r.orig[t][i] < l.n_exp)
                            tail_learn(li, r.orig[t][i], i, r.sub[t][i]);   // (STRATA_LA_TAIL_READ=3: the stand-in outcome of this pick)
                        // (DS4_RING / DS4_LEND: the device's own choice - a lent expert's table entry is set, so the device computes it)
                        const bool cpu_pick = (ring_on || lend_on) ? !r.gpu[t][i] : l.slot[(size_t) e] < 0;
                        if (cpu_pick) {
                            l.cpu_hits.push_back(e);
                            if (T == 1 && !l.zc.empty() && l.zc[(size_t) e]) {   // the device computed it from the store's slot
                                store->touch(li, e);
                                ++st.store_zc;
                                if (plo) ++ms_n;   // (computed, not skipped: a non-skippable miss)
                                if (xc) xs_miss[(size_t) l.il].fetch_add(1, std::memory_order_relaxed);   // (PCIe exact: a miss that cannot be skipped)
                                continue;
                            }
                            if (lr_feed && i >= dsk_rank && wsum > 0.0f && lr_n < kWin * kPicks) lr_x[lr_n++] = r.w[t][i] / wsum;   // (the candidate's share of its token's weights)
                            if (dsk && !lr_exact && i >= dsk_rank) {
                                const bool sk_lay = r.w[t][i] < dsk_tau * wsum, sk_flat = r.w[t][i] < disk_skip_w * wsum;
                                if ((sk_lay || sk_flat) && !in_ram(l, e)) {
                                    if (lrt) lrule->note_decision(sk_lay, sk_flat);
                                    if (sk_lay) {
                                        ++st.skipped;
                                        continue;
                                    }
                                }
                            }
                            if (xc) xs_miss[(size_t) l.il].fetch_add(1, std::memory_order_relaxed);   // (the CPU lane computes it exactly)
                            if (!l.ram.empty() && l.ram[(size_t) e] >= 0) ++st.ram_experts;
                            else if (fl != nullptr) {
                                ++st.ahead_cold;
                                st.ahead_cold_hit += (fl[e] >> 3) & 1;
                            }
                            if (plo) ++ms_n;
                            picks.push_back({e, t * kPicks + i});
                        }
                    }
                }
                if (lr_n > 0) lrule->note_candidates(li, lr_x, lr_n);
                if (plo) {   // DS4_PLACE_BY_MISS: the counts of this pass (relaxed; the save and the log read them)
                    pl_pick[(size_t) li].fetch_add(pk_n, std::memory_order_relaxed);
                    pl_miss[(size_t) li].fetch_add(ms_n, std::memory_order_relaxed);
                    if (li == 0) pl_window();   // (one decode pass: layer 0 is every pass's first trunk call)
                }
                if (fl != nullptr) {   // the guesses by rank: how many were picked
                    const uint8_t* rk = ahead_rank.data() + (size_t) li * 1024;
                    for (int e = 0; e < l.n_exp && e < 1024; ++e) {
                        if (rk[e] == 0 || rk[e] > 16) continue;
                        bool hit = false;
                        for (int i = 0; i < l.k_exp; ++i) hit = hit || r.ids[0][i] == e;
                        ++st.ahead_rank_n[rk[e] - 1];
                        st.ahead_rank_hit[rk[e] - 1] += hit;
                    }
                }
                if (ring_on && !l.mtp) ring_request(li, r, T);
                if (ahead_mode > 0 && !ahead_for.empty()) ahead_ask(li, r, next, T);
                std::sort(picks.begin(), picks.end());
                // DS4_STANDIN_LEARN's re-run: the slot of the pick the learner wants from this layer (t 0, its rank), if this lane computes it
                // (learn_ye_ok: 1 the lane's copy is in learn_ye; 2 the pick was computed on the device (its d_ye copy holds it); 0 neither)
                int learn_sl = -1;
                if (learn_lane.load(std::memory_order_acquire) && li >= 0 && li < kLearnMaxL) {
                    const int lw = learn_want_r[li].load(std::memory_order_acquire);
                    for (size_t q = 0; lw >= 0 && q < picks.size(); ++q)
                        if (picks[q].second == lw) {
                            learn_sl = (int) q;   // (slots are numbered in this sorted order)
                            break;
                        }
                    if (lw >= 0 && learn_sl < 0 && r.gpu[0][lw] != 0) learn_ye_ok.store(2, std::memory_order_release);
                }
                for (size_t a = 0; a < picks.size();) {
                    Ent en;
                    en.e = picks[a].first;
                    en.slot0 = nslots;
                    en.n = 0;
                    while (a < picks.size() && picks[a].first == en.e && en.n < ent_cap(l)) {
                        const int t = picks[a].second / kPicks, i = picks[a].second % kPicks;
                        en.tok[en.n++] = t;
                        tok_of[nslots] = t;
                        wv[nslots] = r.w[t][i];
                        ++nslots;
                        ++a;
                    }
                    ents.push_back(en);
                }
                // lookahead: the entries asked for early (or in the RAM tier) computed first, so the ones asked for
                // only now get the others' time to come in from the SSD (their slots, so the sums, stay the same)
                int ord[kWin * kPicks];
                const int* po = nullptr;
                if (ahead_order && !ahead_for.empty() && ahead_for[(size_t) li] == next && ents.size() > 1 &&
                    ents.size() <= (size_t) (kWin * kPicks)) {
                    const uint8_t* fa = ahead_fl.data() + (size_t) li * 1024;
                    int n = 0;
                    for (int pass = 0; pass < 2; ++pass)
                        for (size_t q = 0; q < ents.size(); ++q) {
                            const int e = ents[q].e;
                            const bool early = !file_read(l, e) || (fa[e] & 8) != 0;
                            if (early == (pass == 0)) ord[n++] = (int) q;
                        }
                    po = ord;
                }
                if (tlo) {
                    tlt[3] = tlt[4] = tl::ns();   // the picks built; the store's reads start with the experts' call
                    if (store) {
                        tl_w0 = store->stats().wait_ns.load(std::memory_order_relaxed);
                        tl_m0 = store->stats().misses.load(std::memory_order_relaxed);
                    }
                }
                if (!ents.empty()) {
                    const double tc = now_ms();
                    // (DS4_RING_COST: the compute after the reads, i.e. the window less the store's wait; single-token windows)
                    const auto tc0 = std::chrono::steady_clock::now();
                    const int64_t cw0 = ring_cost && store ? store->stats().wait_ns.load(std::memory_order_relaxed) : 0;
                    cpu_experts(l, &r.x[0][0], ents, (size_t) kMaxDim, po);
                    if (ring_cost && store && T == 1 && nslots > 0) {
                        const int64_t all = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - tc0).count();
                        const int64_t comp = std::max<int64_t>(0, all - (store->stats().wait_ns.load(std::memory_order_relaxed) - cw0));
                        ring_cost_add(li, ((double) comp / 1e3) / nslots / ((double) unit(l) / 1e6));
                    }
                    const int D = g.dim;
                    for (int t = 0; t < T; ++t) {
                        bool any = false;
                        for (int sl = 0; sl < nslots; ++sl) any = any || tok_of[sl] == t;
                        if (!any) continue;
                        float* o = rp.part[t];
                        for (int e = 0; e < D; ++e) o[e] = 0.0f;
                        for (int sl = 0; sl < nslots; ++sl) {
                            if (tok_of[sl] != t) continue;
                            const float* y = c_yd.data() + (size_t) sl * D;
                            for (int e = 0; e < D; ++e) o[e] += wv[sl] * y[e];
                        }
                        rp.cpu[t] = 1;
                    }
                    if (lr_exact)   // (DS4_LAYER_LEARN: what dropping each pick at or above the floor would have cost: w^2 |y_e|^2, from the output the CPU lane just computed)
                        for (int sl = 0; sl < nslots; ++sl) {
                            if (picks[(size_t) sl].second % kPicks < dsk_rank) continue;
                            const float* y = c_yd.data() + (size_t) sl * D;
                            double s2 = 0.0;
                            for (int e = 0; e < D; ++e) s2 += (double) y[e] * y[e];
                            lrule->note_cost(li, (double) wv[sl] * wv[sl] * s2);
                        }
                    if (learn_sl >= 0) {   // (DS4_STANDIN_LEARN: the pick's own down output, before its weight; the host reads it after the layer's wait)
                        std::memcpy(learn_ye.data(), c_yd.data() + (size_t) learn_sl * D, sizeof(float) * (size_t) D);
                        learn_ye_ok.store(1, std::memory_order_release);
                    }
                    st.cpu_ms += now_ms() - tc;
                    st.cpu_experts += nslots;
                }
                if (tlo) {   // the lane's waits on reads drawn first, then its experts (the two interleave as reads land)
                    tlt[6] = tl::ns();
                    int64_t wait = 0;
                    int32_t mis = 0;
                    if (store) {
                        wait = store->stats().wait_ns.load(std::memory_order_relaxed) - tl_w0;
                        mis = (int32_t) (store->stats().misses.load(std::memory_order_relaxed) - tl_m0);
                    }
                    tlt[5] = std::min(tlt[6], tlt[4] + std::max<int64_t>(0, wait));
                    tl::layer(li, T, mis, nslots, tlt);
                }
                if (pcie_on && !l.mtp) pcie_publish(li, r, next, (int) picks.size(), pc_t0);
            }
            std::atomic_thread_fence(std::memory_order_release);
            *(volatile unsigned*) &rp.seq = next;
            ++next;
            last = std::chrono::steady_clock::now();
        }
    }

    // a GGUF's matrices (BF16 / MXFP4) to its own kernels, EXL3 ones to x3's
    static bool mv_any(const x3::MvJob* j, int n, cudaStream_t s) {
        bool g = false;
        for (int i = 0; i < n; ++i) g = g || j[i].m->fmt != 0;
        return g ? gg::mv(j, n, s) : x3::mv(j, n, s);
    }
    bool mv(Dev& d, std::initializer_list<x3::MvJob> jobs, std::string& err) {
        x3::MvJob j[x3::kMaxMvJobs];
        int n = 0;
        for (const x3::MvJob& x : jobs) j[n++] = x;
        if (!mv_any(j, n, d.st)) {
            err = "exl3 mv failed";
            return false;
        }
        return true;
    }
    bool mv_n(Dev& d, x3::MvJob* j, int n, std::string& err) {
        for (int a = 0; a < n; a += x3::kMaxMvJobs)
            if (!mv_any(j + a, std::min(x3::kMaxMvJobs, n - a), d.st)) {
                err = "exl3 mv failed";
                return false;
            }
        return true;
    }
    // y[c] = x[c] W for the T activations x + c * x_cs (floats), into y + c * y_cs
    static x3::MvJob job(const x3::Mat& m, const float* x, float* y, int T = 1, size_t x_cs = 0, size_t y_cs = 0,
                         float alpha = 1.0f) {
        x3::MvJob j;
        j.m = &m;
        j.xf = x;
        j.y = y;
        j.alpha = alpha;
        j.ncol = T;
        j.xf_cs = x_cs;
        j.y_cs = y_cs;
        return j;
    }

    // ---- the DSpark drafter (DeepSeek's DSparkBlock / forward_spec).  Its blocks' rings hold the trunk's main KV:
    // seed() turns a window's taps (the streams' mean entering layers 37..39) into it, through main_proj / main_norm
    // and each block's wkv / kv_norm / rope / FP8, for the positions the trunk kept.  draft() runs the block [y, noise x
    // (block - 1)] at positions pos .. through the blocks (each query attending to the ring and to the whole block),
    // the trunk's head, the markov bias token by token (greedy) and the confidence head.
    bool seed_drafter(int64_t p0, int n, int row0, std::string& err) {
        if (g.n_mtp == 0 || n <= 0) return true;
        if (n > kWin * kPicks) {
            err = "seeding the drafter with " + std::to_string(n) + " rows";
            return false;
        }
        Dev& d = devs[(size_t) d_dev];
        cudaSetDevice(d.id);
        const int nt = (int) g.d_targets.size(), D = g.dim, HD = g.hd;
        if (dump_d != nullptr) {   // DS4_DSPARK_DUMP: 'S', the first position, the rows, then the taps
            for (Dev& e : devs) {
                cudaSetDevice(e.id);
                CK(cudaStreamSynchronize(e.st));
            }
            cudaSetDevice(d.id);
            const int64_t hdr[4] = {'S', p0, n, (int64_t) nt * D};
            std::fwrite(hdr, 8, 4, dump_d);
            std::fwrite(h_taps + (size_t) row0 * nt * D, 4, (size_t) n * nt * D, dump_d);
            std::fflush(dump_d);
        }
        for (int a = 0; a < n; a += kWin) {   // (a chunk's last 128 rows: 16 a GEMV)
            const int na = std::min(kWin, n - a);
            CK(cudaMemcpyAsync(d.xe, h_taps + (size_t) (row0 + a) * nt * D, (size_t) na * nt * D * 4,
                               cudaMemcpyHostToDevice, d.st));
            if (!mv(d, {job(d_main_proj, d.xe, d.ed + (size_t) a * D, na, (size_t) nt * D, D)}, err)) return false;
        }
        CK(cudaEventRecord(ev_seed, d.st));
        Finish fm;
        fm.w = d_main_norm;
        fm.eps = g.eps;
        finish(d.ed, n, D, D, fm, d.st);
        for (int i = 0; i < g.n_mtp; ++i) {
            Layer& l = L[(size_t) (g.nl + i)];
            if (l.dev != d_dev) {
                err = "the DSpark blocks are split across devices";
                return false;
            }
            for (int a = 0; a < n; a += kWin) {
                const int na = std::min(kWin, n - a);
                if (!mv(d, {job(l.wkv, d.ed + (size_t) a * D, d.kvr, na, D, HD)}, err)) return false;
                Finish fk;
                fk.w = l.kv_norm;
                fk.eps = g.eps;
                fk.rd = g.rd;
                fk.pos = (int) (p0 + a);
                fk.freqs = d.freqs_win;
                fk.quant = 1;
                fk.dst = d.ext + (size_t) g.win * HD;
                fk.dst_stride = HD;
                finish(d.kvr, na, HD, HD, fk, d.st);
                ext_to_ring(d.ext, l.win, p0 + a, g.win, na, HD, d.st);
            }
        }
        return true;
    }

    bool draft(int y, std::vector<int>& out, std::vector<float>& conf, std::string& err, float temperature, float top_p,
               int top_k, float min_p, uint64_t seed, uint64_t counter) {
        const double t0 = now_ms();
        drafts_q = temperature > 0.0f && sample_drafts;
        dq_temp = temperature;
        dq_top_p = top_p;
        dq_top_k = top_k;
        dq_min_p = min_p;
        dq_seed = seed;
        dq_counter = counter;
        const bool ok = draft_(y, out, conf, err);
        if (!ok) drafts_q = false;
        if (max_drafts > 0 && (int) out.size() > max_drafts) {
            out.resize((size_t) max_drafts);
            conf.resize((size_t) max_drafts);
        }
        st.draft_ms += now_ms() - t0;
        ++st.drafts_rounds;
        return ok;
    }
    bool draft_(int y, std::vector<int>& out, std::vector<float>& conf, std::string& err) {
        out.clear();
        conf.clear();
        const int T = g.d_block, D = g.dim, H = g.hc, V = g.vocab, R = g.d_rank;
        const int64_t p0 = pos;
        if (g.n_mtp == 0 || T < 1 || T > kWin || p0 + T > o.max_context) return true;
        int tk[kWin];
        tk[0] = y;
        for (int t = 1; t < T; ++t) tk[t] = g.d_noise;
        Dev& d = devs[(size_t) d_dev];
        cudaSetDevice(d.id);
        for (int t = 0; t < T; ++t) std::memcpy(h_emb + (size_t) t * D, embed_pinned + (size_t) tk[t] * D, (size_t) D * 2);
        CK(emb_upload(d.emb_rows, h_emb, (size_t) T * D * 2, d.st));
        embed(d.emb_rows, T, d.h, D, H, d.st);
        if (ds4_dbg("DS4_DBG_EMB")) {
            ds4_metal_flush();
            float *hp = d.h;
            float hh[4] = {0,0,0,0};
            cudaMemcpy(hh, hp, sizeof(hh), cudaMemcpyDeviceToHost);
            std::fprintf(stderr, "DBG at embed site %d: h[0..3] = %g %g %g %g\n", __LINE__, hh[0], hh[1], hh[2], hh[3]);
        }
        if (ds4_dbg("DS4_DBG_EMB")) {
            ds4_metal_flush();
            float hh[4] = {0, 0, 0, 0};
            cudaMemcpy(hh, d.h, sizeof(hh), cudaMemcpyDeviceToHost);
            std::fprintf(stderr, "DBG after embed: h[0..3] = %g %g %g %g\n", hh[0], hh[1], hh[2], hh[3]);
        }
        init_pre(d.pre, T, d.st);
        WinPlan dp;   // (window attention alone: the mailbox seqs)
        dp.async = !sync_decode && T <= async_max_t;
        for (int i = 0; i < g.n_mtp && dp.async; ++i) {
            const int il = g.nl + i;
            dp.seq[il] = ++seq_issued;
            layer_of[dp.seq[il] % kRing].store(il, std::memory_order_release);
        }
        const size_t hs = (size_t) T * H * D, rs = (size_t) g.win * g.hd;
        if (dump_d != nullptr && h_dump == nullptr &&
            (!halloc(h_dump, (size_t) g.n_mtp * kWin * H * D, err) || !halloc(h_dump_ring, (size_t) g.n_mtp * rs, err)))
            return false;
        for (int i = 0; i < g.n_mtp; ++i) {
            Layer& l = L[(size_t) (g.nl + i)];
            if (dump_d != nullptr) {   // (stream order: the ring the block reads - as BF16 rows - the stream it leaves)
                ring_to_ext(l.win, d.ext, g.win, g.win, g.hd, d.st);
                CK(cudaMemcpyAsync(h_dump_ring + (size_t) i * rs, d.ext, rs * 2, cudaMemcpyDeviceToHost, d.st));
            }
            if (!layer(l, 0, p0, T, dp, err)) return false;
            if (dump_d != nullptr) {
                cudaSetDevice(d.id);
                CK(cudaMemcpyAsync(h_dump + (size_t) i * hs, d.h, hs * 4, cudaMemcpyDeviceToHost, d.st));
            }
        }
        cudaSetDevice(d.id);
        hc_pre_norm(d.h, d.pre, nullptr, D, H, T, g.eps, d.x, d.st);   // (the confidence head reads it before the norm)
        Dev& hd = devs[(size_t) head_dev];
        // (through the host to the head's device, and to the head group's other members - the drafter's device can be
        // the head group's lead itself, a group of every GPU)
        if (d_dev != head_dev || groups[(size_t) hd.grp].mem.size() > 1) {
            CK(cudaMemcpyAsync(d.bounce, d.x, (size_t) T * D * 4, cudaMemcpyDeviceToHost, d.st));
            CK(cudaEventRecord(d.ev_out, d.st));
        }
        if (d_dev != head_dev) {
            cudaSetDevice(hd.id);
            CK(cudaStreamWaitEvent(hd.st, d.ev_out, 0));
            CK(cudaMemcpyAsync(hd.x, d.bounce, (size_t) T * D * 4, cudaMemcpyHostToDevice, hd.st));
        }
        // the drafter's final norm and the trunk's head, on every member of the head group (the others' shares first)
        const std::vector<int>& hg = groups[(size_t) hd.grp].mem;
        const bool mk = mk_split && !drafts_q;   // (sampled drafts: the lead's whole rows, gathered)
        for (int m = (int) hg.size() - 1; m >= 0; --m) {
            Dev& e = devs[(size_t) hg[(size_t) m]];
            cudaSetDevice(e.id);
            if (m > 0) {
                CK(cudaStreamWaitEvent(e.st, d.ev_out, 0));
                CK(cudaMemcpyAsync(e.ao, d.bounce, (size_t) T * D * 4, cudaMemcpyHostToDevice, e.st));
            } else
                CK(cudaMemcpyAsync(e.ao, e.x, (size_t) T * D * 4, cudaMemcpyDeviceToDevice, e.st));
            Finish fn;
            fn.w = e.d_norm;
            fn.eps = g.eps;
            finish(e.ao, T, D, D, fn, e.st);
            if (!head_share(e, m, e.ao, T, err, !mk)) return false;
        }
        h_idx[0] = y;
        if (mk) {
            // the markov steps over the group: each member its rows of the bias and its share's argmax, every member
            // then the global one (the sampler's tie rule) and its E row - the same drafts as the lead's whole rows,
            // each step ~1/nm of their 66 MB and no gather of the shares
            const int nm = (int) hg.size();
            const unsigned seq = ++mk_seq;
            for (int m = 0; m < nm; ++m) {
                Dev& e = devs[(size_t) hg[(size_t) m]];
                cudaSetDevice(e.id);
                CK(cudaMemcpyAsync(e.mk_ints, h_idx, 4, cudaMemcpyHostToDevice, e.st));
                CK(cudaMemcpyAsync(e.mk_erow, h_mk_embed + (size_t) y * R, (size_t) R * 2, cudaMemcpyHostToDevice, e.st));
            }
            for (int i = 0; i < T; ++i)
                for (int m = 0; m < nm; ++m) {
                    Dev& e = devs[(size_t) hg[(size_t) m]];
                    cudaSetDevice(e.id);
                    float* row = m == 0 ? hd.logits + (size_t) i * V : e.logits_part + (size_t) i * e.mk_vn;
                    markov_share(row, e.mk_share, e.mk_erow, e.mk_vn, R, e.st);
                    argmax_share(row, e.mk_vn, e.mk_v0, mk_slots + ((size_t) i * nm + m) * 4, seq, e.st);
                    markov_pick(mk_slots + (size_t) i * nm * 4, nm, seq, e.mk_ints + i + 1, h_mk_embed, e.mk_erow, R,
                                e.st);
                }
            cudaSetDevice(hd.id);
        } else {
            CK(cudaMemcpyAsync(d_ints, h_idx, 4, cudaMemcpyHostToDevice, hd.st));
            strata::dsv41k::SamplerParams sp;
            sp.greedy = true;
            sp.temperature = 0.0f;
            if (drafts_q) {   // the request's own chain: draft i drawn as the model's token i would be (verify's counter + i)
                sp.greedy = false;
                sp.temperature = dq_temp * (q_temp_scale > 0.0f ? q_temp_scale : 1.0f);
                sp.top_p = dq_top_p;
                sp.top_k = dq_top_k;
                sp.min_p = dq_min_p;
                sp.seed = dq_seed;
            }
            for (int i = 0; i < T; ++i) {   // the markov bias of the token before, then that position's draft
                if (d_mk_head_q8 != nullptr) markov_add_q8(hd.logits + (size_t) i * V, d_mk_embed, d_mk_head_q8, d_ints + i, V, R, hd.st);
                else markov_add(hd.logits + (size_t) i * V, d_mk_embed, d_mk_head, d_ints + i, V, R, hd.st);
                if (drafts_q) {
                    sp.counter = dq_counter + (uint64_t) i;
                    strata::dsv41k::sample_draft(hd.logits + (size_t) i * V, 1, V, sp, d_specq + i, d_ints + i + 1, hd.st);
                } else
                    strata::dsv41k::sample_tokens(hd.logits + (size_t) i * V, 1, V, nullptr, 0, sp, d_ints + i + 1, hd.st);
            }
        }
        confidence(hd.x, d_mk_embed, d_ints, d_conf, T, D, R, d_confv, hd.st);
        int tok[kWin + 1];
        float cf[kWin];
#if defined(STRATA_METAL)
        ds4_metal_flush();   // (a host read of a device result: commit the batched dispatches first)
#endif
        CK(cudaMemcpyAsync(h_idx, d_ints, (size_t) (T + 1) * 4, cudaMemcpyDeviceToHost, hd.st));
        CK(cudaMemcpyAsync(h_w, d_confv, (size_t) T * 4, cudaMemcpyDeviceToHost, hd.st));
        CK(cudaStreamSynchronize(hd.st));
        for (int i = 0; i <= T; ++i) tok[i] = h_idx[i];
        for (int i = 0; i < T; ++i) cf[i] = h_w[i];
        if (dump_d != nullptr) {   // 'D', the block's position, y, T, then the drafts, their confidences, the hidden
            std::vector<float> xs((size_t) T * D);   // rows before the final norm; then each block's ring and stream
            CK(cudaMemcpy(xs.data(), hd.x, xs.size() * 4, cudaMemcpyDeviceToHost));
            cudaSetDevice(d.id);
            CK(cudaStreamSynchronize(d.st));
            const int64_t hdr[4] = {'D', p0, y, T};
            std::fwrite(hdr, 8, 4, dump_d);
            std::fwrite(tok + 1, 4, (size_t) T, dump_d);
            std::fwrite(cf, 4, (size_t) T, dump_d);
            std::fwrite(xs.data(), 4, xs.size(), dump_d);
            for (int i = 0; i < g.n_mtp; ++i) {
                std::fwrite(h_dump_ring + (size_t) i * rs, 2, rs, dump_d);
                std::fwrite(h_dump + (size_t) i * hs, 4, hs, dump_d);
            }
            std::fflush(dump_d);
            cudaSetDevice(hd.id);
        }
        for (int i = 0; i < T; ++i) {
            out.push_back(tok[i + 1]);
            conf.push_back(cf[i]);
        }
        return true;
    }

    int sample_row(int row, float temperature, float top_p, int top_k, float min_p, uint64_t seed, uint64_t counter,
                   const float* bias) {
        Dev& d = devs[(size_t) head_dev];
        cudaSetDevice(d.id);
        strata::dsv41k::SamplerParams sp;
        sp.temperature = temperature;
        sp.greedy = temperature <= 0.0f;
        sp.top_p = top_p;
        sp.top_k = top_k;
        sp.min_p = min_p;
        sp.seed = seed;
        sp.counter = counter;
        sp.logit_bias = bias;
        strata::dsv41k::sample_tokens(d.logits + (size_t) row * g.vocab, 1, g.vocab, nullptr, 0, sp, d.tok, d.st);
        int t = -1;
#if defined(STRATA_METAL)
        ds4_metal_flush();   // (a host read of a device result: commit the batched dispatches first)
#endif
        cudaMemcpyAsync(&t, d.tok, 4, cudaMemcpyDeviceToHost, d.st);
        cudaStreamSynchronize(d.st);
        return t;
    }

    // [y, drafts] at positions pos ..: the trunk's verdict, its next token, and the state back to what it kept.
    // Greedy: the drafts the trunk's argmax agrees with.  Sampled: the speculative-sampling rule over the request's own
    // chain (top_k, top_p, min_p, temperature): draft d stands with probability min(1, p(d) / q(d)), q the distribution
    // it was drawn from (the drafter's argmax: a point at d, so p(d)), a rejected one is replaced by a draw from the
    // residual max(0, p - q) - so each kept token is distributed as the trunk's own draw.
    bool verify(int y, const std::vector<int>& drafts, float temperature, float top_p, int top_k, float min_p,
                uint64_t seed, uint64_t counter, int& accepted, int& next, std::string& err) {
        const int n = (int) std::min<size_t>(drafts.size(), (size_t) kWin - 1);
        const int T = n + 1, V = g.vocab;
        const int64_t p0 = pos;
        int tk[kWin];
        tk[0] = y;
        for (int i = 0; i < n; ++i) tk[i + 1] = drafts[(size_t) i];
        spec_win = true;
        const double tv = now_ms();
        const bool ok = forward(tk, T, T, err, 0);
        st.verify_ms += now_ms() - tv;
        spec_win = false;
        if (!ok) return false;
        Dev& hd = devs[(size_t) head_dev];
        cudaSetDevice(hd.id);
        int m = 0;
        if (temperature <= 0.0f) {
            strata::dsv41k::SamplerParams sp;
            sp.greedy = true;
            sp.temperature = 0.0f;
            strata::dsv41k::sample_tokens(hd.logits, T, V, nullptr, 0, sp, d_ints + 16, hd.st);   // (the T rows at once)
#if defined(STRATA_METAL)
        ds4_metal_flush();   // (a host read of a device result: commit the batched dispatches first)
#endif
            CK(cudaMemcpyAsync(h_idx, d_ints + 16, (size_t) T * 4, cudaMemcpyDeviceToHost, hd.st));
            CK(cudaStreamSynchronize(hd.st));
            while (m < n && h_idx[m] == drafts[(size_t) m]) ++m;
            next = h_idx[m];
        } else {
            // row i keeps draft i with probability min(1, p(d) / q(d)), else draws from the residual max(0, p - q)
            // (never d itself): each row a token distributed as the model's own draw at that position, p through the
            // request's chain - the top_k / top_p / min_p cut included (the drafter's argmax can lie outside it: p(d) 0,
            // never kept); past the first rejection the rows do not count
            const bool own = drafts_q && dq_temp == temperature && dq_top_p == top_p && dq_top_k == top_k &&
                             dq_min_p == min_p && dq_seed == seed && dq_counter == counter;
            if (!own) {   // the drafter's argmax: q a point at each draft
                for (int i = 0; i < n; ++i) {
                    h_specq[(size_t) i].n = 1;
                    h_specq[(size_t) i].ids[0] = drafts[(size_t) i];
                    h_specq[(size_t) i].p[0] = 1.0;
                }
                CK(cudaMemcpyAsync(d_specq, h_specq.data(), (size_t) n * sizeof(strata::dsv41k::SpecList),
                                   cudaMemcpyHostToDevice, hd.st));
            }
            for (int i = 0; i < n; ++i) h_idx[i] = drafts[(size_t) i];
            CK(cudaMemcpyAsync(d_ints + 32, h_idx, (size_t) n * 4, cudaMemcpyHostToDevice, hd.st));
            strata::dsv41k::SamplerParams sp;
            sp.greedy = false;
            sp.temperature = temperature;
            sp.top_p = top_p;
            sp.top_k = top_k;
            sp.min_p = min_p;
            sp.seed = seed;
            sp.counter = counter;
            strata::dsv41k::sample_verify(hd.logits, n, V, sp, d_specq, d_ints + 32, d_ints + 16, hd.st);
#if defined(STRATA_METAL)
        ds4_metal_flush();   // (a host read of a device result: commit the batched dispatches first)
#endif
            CK(cudaMemcpyAsync(h_idx, d_ints + 16, (size_t) n * 4, cudaMemcpyDeviceToHost, hd.st));
            CK(cudaStreamSynchronize(hd.st));
            while (m < n && h_idx[m] == drafts[(size_t) m]) ++m;
            next = m < n ? h_idx[m] : sample_row(n, temperature, top_p, top_k, min_p, seed, counter + (uint64_t) n, nullptr);
        }
        drafts_q = false;
        rollback(p0, T, m + 1);
        if (!seed_drafter(p0, m + 1, 0, err)) return false;
        accepted = m;
        st.drafts_offered += n;
        st.drafts_accepted += m;
        for (int i = 0; i < n && i <= m && i < 8; ++i) {
            ++st.draft_reached[i];
            if (i < m) ++st.draft_kept[i];
        }
        return true;
    }

    // a verified window keeps its first `keep` positions: the ring rows and the compressors' state of the rest undone
    // (the compressed KV and the index keys past them are written again when those positions come)
    void rollback(int64_t p0, int T, int keep) {
        if (keep >= T) return;
        // the ring rows: one launch a device for all its layers (a launch a layer and member was ~300 on 8-way tensor
        // parallel, a millisecond of the host's before the next draft)
        std::vector<RingBatch> rb(devs.size());
        for (int il = 0; il < g.nl; ++il)
            for (int m = 0; m < L[(size_t) il].nm; ++m) {
                Layer& l = member(L[(size_t) il], m);
                RingBatch& b = rb[(size_t) l.dev];
                if (b.n == kMaxRingBatch) {   // (more layers on a device than a batch takes: this one alone)
                    cudaSetDevice(devs[(size_t) l.dev].id);
                    ring_restore(l.win, l.ring_bak, p0, g.win, keep, T, g.hd, devs[(size_t) l.dev].st);
                    continue;
                }
                b.ring[b.n] = l.win;
                b.bak[b.n++] = l.ring_bak;
            }
        for (size_t di = 0; di < devs.size(); ++di)
            if (rb[di].n > 0) {
                cudaSetDevice(devs[di].id);
                ring_restore_batch(rb[di], p0, g.win, keep, T, g.hd, devs[di].st);
            }
        for (int il = 0; il < g.nl; ++il)
            for (int m = 0; m < L[(size_t) il].nm; ++m) {
                Layer& l = member(L[(size_t) il], m);
                Dev& d = devs[(size_t) l.dev];
                if (l.c_snap != nullptr) {
                    cudaSetDevice(d.id);
                    const size_t ns = (size_t) l.ratio * g.hd * 4;
                    cudaMemcpyAsync(l.c_kv, l.c_snap, ns, cudaMemcpyDeviceToDevice, d.st);
                    cudaMemcpyAsync(l.c_score, l.c_snap + (size_t) l.ratio * g.hd, ns, cudaMemcpyDeviceToDevice, d.st);
                    compress_win(l.c_rows, l.c_rows + (size_t) kWin * g.hd, l.c_kv, l.c_score, l.ratio, (int) p0, keep,
                                 g.hd, l.c_norm, g.eps, d.latent, d.st);
                }
            }
        pos = p0 + keep;
        toks.resize((size_t) pos);
        ctoks.resize((size_t) pos);
        slot_held = false;
    }

    // ---- DS4_STANDIN_LEARN (see the members): the device blocks on the trunk's GPU; needs the flip re-check and the GGUF experts (their
    // per-slot down outputs, gguf's moe_part) of one expert count on every trunk layer
    void learn_init() {
        const char* on = std::getenv("DS4_STANDIN_LEARN");
        // DS4_STANDIN_LEARN=observe: the samples are collected and the table saved, but no correction is applied (the answers stay the
        // default's) - so a server always learns, and the corrections are switched on (=1) only once a test has shown they help
        learn_observe = on != nullptr && std::strcmp(on, "observe") == 0;
        if (on == nullptr || (!learn_observe && std::atoi(on) == 0) || d_standin == nullptr || !fr_on) return;
        const int nl = g.nl, n = g.n_exp, D = g.dim;
        bool gguf = nl > 0 && nl <= kLearnMaxL && n > 0 && D > 0;
        for (int il = 0; il < nl && gguf; ++il)
            gguf = L[(size_t) il].lay.fmt == gg::kFmtMXFP4 && L[(size_t) il].n_exp == n && L[(size_t) il].nm == 1;
        if (!gguf) {
            std::fprintf(stderr, "ds4: stand-ins: learn off (it needs the GGUF experts, one expert count, up to %d layers)\n", kLearnMaxL);
            return;
        }
        const size_t tab = (size_t) nl * n * n * sizeof(float);
        if (tab > ((size_t) 512 << 20)) {
            std::fprintf(stderr, "ds4: stand-ins: learn off (its table would be %.0f MB)\n", (double) tab / 1048576.0);
            return;
        }
        cudaSetDevice(devs[(size_t) L[0].dev].id);
        std::vector<float> one((size_t) nl * n * n, 1.0f);
        const bool ok = cudaMalloc(&d_cap_rec, sizeof(int) * 4 * (size_t) nl) == cudaSuccess &&
                        cudaMalloc(&d_want, sizeof(int) * (size_t) nl) == cudaSuccess &&
                        cudaMalloc(&d_ys, sizeof(float) * (size_t) nl * kPicks * D) == cudaSuccess &&   // ([nl][8][D]: the first pass's slices)
                        cudaMalloc(&d_ye, sizeof(float) * (size_t) nl * D) == cudaSuccess &&
                        cudaMalloc(&d_pair_c, tab) == cudaSuccess &&
                        cudaMemcpy(d_pair_c, one.data(), tab, cudaMemcpyHostToDevice) == cudaSuccess;
        if (!ok) {
            (void) cudaGetLastError();
            learn_free();
            std::fprintf(stderr, "ds4: stand-ins: learn off (no device memory)\n");
            return;
        }
        for (int il = 0; il < kLearnMaxL; ++il) learn_want_r[il].store(-1, std::memory_order_relaxed);
        learn_ye.assign((size_t) D, 0.0f);
        learn_count.assign((size_t) nl, 0);
        learn_layer_g.assign((size_t) nl, pool::Sums{});
        learn_exp_g.clear();
        if (const char* pe = std::getenv("DS4_STANDIN_POOL")) pool_on = std::atoi(pe) != 0;
        if (const char* pa = std::getenv("DS4_STANDIN_POOL_APPLY")) pool_apply = pool_on && std::atoi(pa) != 0;
        learn_lane.store(true, std::memory_order_release);
        learn_on = true;
        const size_t got = learn_load(one);
        std::fprintf(stderr, "ds4: stand-ins: learn pooling %s (DS4_STANDIN_POOL), corrections %s (DS4_STANDIN_POOL_APPLY)\n",
                     pool_on ? "on: the balance's err borrows from the pair's expert / layer" : "off", pool_apply ? "pooled" : "per pair");
        if (got > 0 && cudaMemcpy(d_pair_c, one.data(), tab, cudaMemcpyHostToDevice) != cudaSuccess) (void) cudaGetLastError();
        std::fprintf(stderr, learn_observe ? "ds4: stand-ins: learn on, OBSERVE only (samples collected and saved, no correction applied; table %.0f MB; "
                                           : "ds4: stand-ins: learn on (each stand-in's weight scaled by its pair's learned correction; table %.0f MB; "
                             "%zu pairs loaded from %s)\n", (double) tab / 1048576.0, got, learn_path().c_str());
    }
    // the learned pairs kept across runs (6 Nov: ~180 re-checks in 2,000 tokens - a pair needs 32 samples, so a fresh engine every run
    // would never get there): the pack's standin-learn.bin, written with the profile after each request
    std::string learn_path() const { return o.pack + "/standin-learn.bin"; }
    static constexpr uint32_t kLearnMagic = 0x4C534434u;   // "4DSL"
    // fills learn_pairs / learn_count from the file and the ready pairs' corrections into c ([nl][n][n]); returns the pairs read
    size_t learn_load(std::vector<float>& c) {
        std::FILE* f = std::fopen(learn_path().c_str(), "rb");
        if (f == nullptr) return 0;
        uint32_t hd[4] = {0, 0, 0, 0};
        size_t got = 0;
        const int nl = g.nl, n = g.n_exp;
        // whole or nothing: every pair is read first, and a file cut short takes none (the learner starts fresh)
        std::vector<std::pair<uint64_t, LearnPair>> rows;
        bool whole = std::fread(hd, 4, 4, f) == 4 && hd[0] == kLearnMagic && (int) hd[1] == nl && (int) hd[2] == n;
        for (uint32_t i = 0; whole && i < hd[3]; ++i) {
            uint64_t key = 0;
            LearnPair p;
            if (std::fread(&key, 8, 1, f) != 1 || std::fread(&p.num, 8, 1, f) != 1 || std::fread(&p.den, 8, 1, f) != 1 ||
                std::fread(&p.ee, 8, 1, f) != 1 || std::fread(&p.n, 4, 1, f) != 1 || std::fread(&p.c, 4, 1, f) != 1)
                whole = false;
            else
                rows.emplace_back(key, p);
        }
        std::fclose(f);
        if (!whole) return 0;
        for (auto& row : rows) {
            const uint64_t key = row.first;
            LearnPair& p = row.second;
            const int il = (int) (key >> 40), e = (int) ((key >> 20) & 0xFFFFFu), s = (int) (key & 0xFFFFFu);
            if (il >= nl || e >= n || s >= n || learn_count[(size_t) il] >= kLearnPerLayer || !std::isfinite(p.c)) continue;
            p.used = ++learn_tick;
            learn_pairs[key] = p;
            ++learn_count[(size_t) il];
            if (p.n >= kLearnReady) c[((size_t) il * n + e) * n + s] = p.c;
            ++got;
        }
        // the groups are rebuilt from the pairs (the file keeps no groups; samples of pairs the LRU dropped before the save are not in them)
        pool::rebuild_groups(learn_pairs, learn_layer_g, learn_exp_g);
        if (pool_apply) {
            for (const auto& kv : learn_pairs) {
                const int il = (int) (kv.first >> 40), e = (int) ((kv.first >> 20) & 0xFFFFFu), s = (int) (kv.first & 0xFFFFFu);
                const pool::Est es = learn_est(kv.first, kv.second);
                if (il < nl && e < n && s < n && es.ready) c[((size_t) il * n + e) * n + s] = (float) es.c;
            }
        }
        return got;
    }
    void learn_save() const {
        if (!learn_on || learn_pairs.empty()) return;
        const std::string path = learn_path(), tmp = path + ".tmp";
        std::FILE* f = std::fopen(tmp.c_str(), "wb");
        if (f == nullptr) return;
        const uint32_t hd[4] = {kLearnMagic, (uint32_t) g.nl, (uint32_t) g.n_exp, (uint32_t) learn_pairs.size()};
        bool ok = std::fwrite(hd, 4, 4, f) == 4;
        for (const auto& kv : learn_pairs) {
            const LearnPair& p = kv.second;
            ok = ok && std::fwrite(&kv.first, 8, 1, f) == 1 && std::fwrite(&p.num, 8, 1, f) == 1 && std::fwrite(&p.den, 8, 1, f) == 1 &&
                 std::fwrite(&p.ee, 8, 1, f) == 1 && std::fwrite(&p.n, 4, 1, f) == 1 && std::fwrite(&p.c, 4, 1, f) == 1;
        }
        ok = std::fclose(f) == 0 && ok;   // a write error that only shows at the close (a full disk) must not replace the good file
        if (!ok || !os::replace_file(tmp, path)) std::remove(tmp.c_str());
    }
    void learn_free() {
        if (devs.empty() || L.empty()) return;
        cudaSetDevice(devs[(size_t) L[0].dev].id);
        cudaFree(d_cap_rec);
        cudaFree(d_want);
        cudaFree(d_ys);
        cudaFree(d_ye);
        cudaFree(d_pair_c);
        cudaFree(d_pair_err);   // (DS4_STANDIN_BALANCE's table: the balance is on only with the learner)
        d_cap_rec = d_want = nullptr;
        d_ys = d_ye = nullptr;
        d_pair_c = d_pair_err = nullptr;
        learn_on = false;
        bal_on = false;
        subfit_free();
    }
    // the layer's down outputs of the stand-in pass (1) or the re-run (2): the record's slot (pass 1) or d_want's, copied to d_ys / d_ye
    void learn_capture(int il, cudaStream_t s) {
        float* part = gg::moe_part(s);
        if (part == nullptr) return;
        const int D = g.dim;
        const int* sel = learn_pass == 1 ? d_cap_rec + (size_t) 4 * il : d_want + il;
        float* dst = (learn_pass == 1 ? d_ys : d_ye) + (size_t) il * D;
        standin_capture(part, D, sel, dst, s);
    }
    // the re-checked token's sample: its first layer with a stand-in (the record's first); sets the re-run's capture (d_want) and the CPU lane's
    // (learn_want_r). false: no record (nothing to learn from).
    bool learn_prepare(int& il, int& e, int& s, std::string& err) {
        Dev& ld = devs[(size_t) L[0].dev];
        cudaSetDevice(ld.id);
        std::vector<int> rec((size_t) g.nl * 4, -1);
        CK(cudaMemcpyAsync(rec.data(), d_cap_rec, sizeof(int) * rec.size(), cudaMemcpyDeviceToHost, ld.st));
        CK(cudaStreamSynchronize(ld.st));
        il = -1;
        for (int i = 0; i < g.nl && il < 0; ++i)
            if (rec[(size_t) i * 4] >= 0) il = i;
        if (il < 0) return false;
        e = rec[(size_t) il * 4 + 1];
        s = rec[(size_t) il * 4 + 2];
        learn_slot = rec[(size_t) il * 4];   // (the stand-in's slot: its output in the first pass's slice of layer il)
        std::vector<int> want((size_t) g.nl, -1);
        want[(size_t) il] = rec[(size_t) il * 4];
        CK(cudaMemcpyAsync(d_want, want.data(), sizeof(int) * want.size(), cudaMemcpyHostToDevice, ld.st));
        CK(cudaStreamSynchronize(ld.st));
        learn_ye_ok.store(0, std::memory_order_release);
        learn_want_r[il].store(want[(size_t) il], std::memory_order_release);
        return true;
    }
    // the sample of a re-checked token: y_s (pass 1) and y_e (the re-run: the CPU lane's copy, else the device's) for the pair
    bool learn_finish(int il, int e, int s, std::string& err) {
        learn_want_r[il].store(-1, std::memory_order_release);   // (the lane's capture for this layer is over)
        const int D = g.dim, n = g.n_exp;
        Dev& ld = devs[(size_t) L[0].dev];
        cudaSetDevice(ld.id);
        std::vector<float> ys((size_t) D), ye((size_t) D);
        if (learn_slot < 0 || learn_slot >= kPicks) return true;
        CK(cudaMemcpyAsync(ys.data(), d_ys + ((size_t) il * kPicks + (size_t) learn_slot) * D, sizeof(float) * (size_t) D,
                           cudaMemcpyDeviceToHost, ld.st));
        CK(cudaStreamSynchronize(ld.st));
        const int ye_from = learn_ye_ok.load(std::memory_order_acquire);
        if (ye_from == 1) {
            ye = learn_ye;
        } else if (ye_from == 2) {
            CK(cudaMemcpyAsync(ye.data(), d_ye + (size_t) il * D, sizeof(float) * (size_t) D, cudaMemcpyDeviceToHost, ld.st));
            CK(cudaStreamSynchronize(ld.st));
        } else {   // (the true expert was neither computed here nor on the device: no sample)
            return true;
        }
        double sxy = 0.0, sxx = 0.0, syy = 0.0;
        for (int d = 0; d < D; ++d) {
            sxy += (double) ys[(size_t) d] * ye[(size_t) d];
            sxx += (double) ys[(size_t) d] * ys[(size_t) d];
            syy += (double) ye[(size_t) d] * ye[(size_t) d];
        }
        if (!std::isfinite(sxy) || !std::isfinite(sxx) || !(sxx > 0.0)) return true;
        const uint64_t key = ((uint64_t) il << 40) | ((uint64_t) e << 20) | (uint64_t) s;
        auto it = learn_pairs.find(key);
        if (it == learn_pairs.end()) {
            if (learn_count[(size_t) il] >= kLearnPerLayer) {   // the layer's least recently used pair goes
                auto old = learn_pairs.end();
                for (auto q = learn_pairs.begin(); q != learn_pairs.end(); ++q)
                    if ((q->first >> 40) == (uint64_t) il && (old == learn_pairs.end() || q->second.used < old->second.used)) old = q;
                if (old != learn_pairs.end()) {
                    if (old->second.n >= kLearnReady) {   // (its table entry goes back to 1)
                        const int oe = (int) ((old->first >> 20) & 0xFFFFFu), os = (int) (old->first & 0xFFFFFu);
                        const float one = 1.0f;
                        CK(cudaMemcpyAsync(d_pair_c + ((size_t) il * n + oe) * n + os, &one, sizeof one, cudaMemcpyHostToDevice, ld.st));
                        CK(cudaStreamSynchronize(ld.st));
                    }
                    learn_pairs.erase(old);
                    --learn_count[(size_t) il];
                }
            }
            it = learn_pairs.emplace(key, LearnPair{}).first;
            ++learn_count[(size_t) il];
        }
        LearnPair& p = it->second;
        const double c_today = (!learn_observe && p.n >= kLearnReady) ? (double) p.c : 1.0;   // (the scale the route used for this pair)
        subfit_sample(il, e, s, ys, ye, c_today);   // (DS4_SUBFIT: the same sample, with the layer input)
        p.num = 0.98 * p.num + sxy;
        p.den = 0.98 * p.den + sxx;
        p.ee = 0.98 * p.ee + syy;
        p.used = ++learn_tick;
        ++p.n;
        ++learn_samples_req;
        if (il < (int) learn_layer_g.size()) {   // (the pooled sums: every sample updates the layer's and the expert's group; evicted pairs keep theirs)
            pool::add_sample(learn_layer_g[(size_t) il], sxy, sxx, syy);
            pool::add_sample(learn_exp_g[pool::expert_key(il, e)], sxy, sxx, syy);
        }
        if (pool_apply) {
            // the pooled c of every pair in the layer may have moved: the layer's slab, one upload (opt-in)
            std::vector<float> slab((size_t) n * n, 1.0f);
            for (const auto& kv : learn_pairs) {
                if ((int) (kv.first >> 40) != il) continue;
                const pool::Est es = learn_est(kv.first, kv.second);
                if (es.ready) slab[(size_t) ((kv.first >> 20) & 0xFFFFFu) * n + (size_t) (kv.first & 0xFFFFFu)] = (float) es.c;
            }
            CK(cudaMemcpyAsync(d_pair_c + (size_t) il * n * n, slab.data(), sizeof(float) * slab.size(), cudaMemcpyHostToDevice, ld.st));
            CK(cudaStreamSynchronize(ld.st));
        } else if (p.n >= kLearnReady) {
            const float c = (float) std::max(0.0, p.num / std::max(p.den, 1e-30));   // the measured scale (9 Nov: no [0.5, 2] clip; a weight is >= 0)
            if (c != p.c) {
                p.c = c;
                CK(cudaMemcpyAsync(d_pair_c + ((size_t) il * n + e) * n + s, &c, sizeof c, cudaMemcpyHostToDevice, ld.st));
                CK(cudaStreamSynchronize(ld.st));
            }
        }
        return true;
    }
    // ---- Q1 DS4_SUBFIT (see the members and docs/Q1-ds.md)
    std::string subfit_path() const { return o.pack + "/standin-subfit.bin"; }
    uint64_t subfit_fp() const {   // the model's shape; the file also lives in the pack's own directory
        uint64_t h = 0xcbf29ce484222325ULL;
        for (int v : {g.vocab, g.dim, g.nl, g.n_exp, g.k_exp, g.ff, g.heads, g.hd}) h = (h ^ (uint64_t) (uint32_t) v) * 0x100000001b3ULL;
        return h;
    }
    void subfit_free() {
        if (devs.empty() || L.empty()) return;
        cudaSetDevice(devs[(size_t) L[0].dev].id);
        cudaFree(d_sf_lut);
        cudaFree(d_sf_A);
        cudaFree(d_sf_B);
        cudaFree(d_sf_c);
        cudaFree(d_sf_z);
        cudaFree(d_sf_slot);
        cudaFree(d_sf_xs);
        cudaFree(d_sf_cnt);
        d_sf_lut = nullptr;
        d_sf_A = d_sf_B = nullptr;
        d_sf_c = d_sf_z = d_sf_xs = nullptr;
        d_sf_slot = nullptr;
        d_sf_cnt = nullptr;
        sf_on = sf_apply = false;
    }
    // the learner's device writes (between tokens): the slots' data first, then the LUT entries that point at them; false: a device error
    bool subfit_upload(const ds4sf::Changes& ch) {
        if (!sf_apply || !ch.any()) return true;
        const int D = g.dim, R = sf->config().rank, n = g.n_exp;
        Dev& ld = devs[(size_t) L[0].dev];
        cudaSetDevice(ld.id);
        std::vector<int16_t> vals(ch.lut.size());
        bool ok = true;
        for (const ds4sf::SlotChange& sc : ch.slots) {
            if (sc.b.empty()) continue;   // (freed: its LUT entries go to -1 below; the data is left)
            ok = ok && cudaMemcpyAsync(d_sf_B + (size_t) sc.slot * D * R, sc.b.data(), sc.b.size() * 2, cudaMemcpyHostToDevice, ld.st) == cudaSuccess;
            ok = ok && cudaMemcpyAsync(d_sf_c + sc.slot, &sc.c, sizeof(float), cudaMemcpyHostToDevice, ld.st) == cudaSuccess;
        }
        for (size_t i = 0; i < ch.lut.size(); ++i) {
            const ds4sf::LutChange& lc = ch.lut[i];
            vals[i] = (int16_t) lc.slot;
            ok = ok && cudaMemcpyAsync(d_sf_lut + ((size_t) lc.layer * n + lc.e) * n + lc.s, &vals[i], sizeof(int16_t), cudaMemcpyHostToDevice, ld.st) == cudaSuccess;
        }
        ok = cudaStreamSynchronize(ld.st) == cudaSuccess && ok;
        sf_writes += (long long) (ch.slots.size() + ch.lut.size());
        if (!ok) {
            (void) cudaGetLastError();
            sf_apply = false;   // the table state is unknown: the route stops reading it (every pair back to today's scale)
            std::fprintf(stderr, "ds4: subfit: a device write failed, the fits are no longer applied\n");
        }
        return ok;
    }
    void subfit_init() {
        const char* on = std::getenv("DS4_SUBFIT");
        if (on == nullptr || *on == 0 || std::strcmp(on, "0") == 0) return;
        const bool obs = std::strcmp(on, "observe") == 0 || learn_observe;
        if (!learn_on) {
            std::fprintf(stderr, "ds4: subfit: off (it needs DS4_STANDIN_LEARN=1 or observe, and the flip re-check)\n");
            return;
        }
        if (!gg::moe_subfit_ok()) {
            std::fprintf(stderr, "ds4: subfit: off (this backend's combine cannot carry the correction)\n");
            return;
        }
        for (int il = 0; il < g.nl; ++il)
            if (L[(size_t) il].dev != L[0].dev) {
                std::fprintf(stderr, "ds4: subfit: off (the trunk spans several GPUs; the tables live on one)\n");
                return;
            }
        ds4sf::Config cfg;
        cfg.n = g.dim;
        cfg.n_layers = g.nl;
        cfg.n_exp = g.n_exp;
        cfg.rank = ds4sf::env_int(std::getenv("DS4_SUBFIT_RANK"), ds4sf::kDefRank, 1, ds4sf::kMaxRank);
        cfg.max_pairs = ds4sf::env_int(std::getenv("DS4_SUBFIT_PAIRS"), ds4sf::kDefPairs, 1, 8192);
        cfg.max_slots = ds4sf::env_int(std::getenv("DS4_SUBFIT_SLOTS"), ds4sf::kDefSlots, 1, ds4sf::kMaxSlots);
        cfg.hold = ds4sf::env_int(std::getenv("DS4_SUBFIT_HOLD"), ds4sf::kDefHold, ds4sf::kMinHold, ds4sf::kMaxHold);
        cfg.gain_fit = ds4sf::env_gain(std::getenv("DS4_SUBFIT_GAIN"), ds4sf::kGainFit);
        cfg.gain_revoke = cfg.gain_fit - ds4sf::kGainRevokeGap;
        cfg.fp = subfit_fp();
        sf = std::make_unique<ds4sf::Learner>(cfg);
        const int D = g.dim, nl = g.nl, n = g.n_exp, R = sf->config().rank, S = sf->config().max_slots;
        const size_t lut_n = (size_t) nl * n * n;
        cudaSetDevice(devs[(size_t) L[0].dev].id);
        bool ok = cudaMalloc(&d_sf_xs, sizeof(float) * (size_t) nl * D) == cudaSuccess;
        if (ok && !obs) {
            ok = cudaMalloc(&d_sf_lut, lut_n * 2) == cudaSuccess && cudaMalloc(&d_sf_A, (size_t) nl * R * D * 2) == cudaSuccess &&
                 cudaMalloc(&d_sf_B, (size_t) S * D * R * 2) == cudaSuccess && cudaMalloc(&d_sf_c, sizeof(float) * (size_t) S) == cudaSuccess &&
                 cudaMalloc(&d_sf_z, sizeof(float) * (size_t) R) == cudaSuccess &&
                 cudaMalloc(&d_sf_slot, sizeof(int) * kPicks * (size_t) nl) == cudaSuccess &&
                 cudaMalloc(&d_sf_cnt, sizeof(unsigned long long)) == cudaSuccess && cudaMemset(d_sf_lut, 0xff, lut_n * 2) == cudaSuccess &&
                 cudaMemset(d_sf_B, 0, (size_t) S * D * R * 2) == cudaSuccess && cudaMemset(d_sf_c, 0, sizeof(float) * (size_t) S) == cudaSuccess &&
                 cudaMemset(d_sf_z, 0, sizeof(float) * (size_t) R) == cudaSuccess &&
                 cudaMemset(d_sf_slot, 0xff, sizeof(int) * kPicks * (size_t) nl) == cudaSuccess &&
                 cudaMemset(d_sf_cnt, 0, sizeof(unsigned long long)) == cudaSuccess;
            for (int il = 0; ok && il < nl; ++il) {
                const std::vector<uint16_t> a = sf->features_f16(il);
                ok = cudaMemcpy(d_sf_A + (size_t) il * R * D, a.data(), a.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess;
            }
        }
        if (!ok) {
            (void) cudaGetLastError();
            subfit_free();
            sf.reset();
            std::fprintf(stderr, "ds4: subfit: off (no device memory)\n");
            return;
        }
        sf_on = true;
        sf_apply = !obs;
        std::string err;
        ds4sf::Changes ch;
        size_t got = 0;
        if (!sf->load(subfit_path(), err, ch, &got)) {
            sf_save_ok = false;   // the file stays as it is: a refused file is never overwritten by a fresh start
            std::fprintf(stderr, "ds4: subfit: %s refused (%s); starting empty, this run will not overwrite it\n", subfit_path().c_str(), err.c_str());
        }
        subfit_upload(ch);
        const double mb = sf_apply ? (double) ((size_t) S * D * R * 2 + (size_t) nl * R * D * 2 + lut_n * 2) / 1048576.0 : 0.0;
        std::fprintf(stderr,
                     "ds4: subfit: on%s (rank %d, pairs %d, slots %d, hold %d, gain bar %.2f; device %.1f MB; %zu pairs loaded from %s; "
                     "each fitted stand-in pick reads %zu KB of B and costs %d x %d MACs, the layer %d x %d MACs once)\n",
                     sf_apply ? "" : " OBSERVE only (learns and reports, applies nothing)", R, sf->config().max_pairs, S, sf->config().hold,
                     sf->config().gain_fit, mb, got, subfit_path().c_str(), (size_t) D * R * 2 / 1024, D, R, R, D);
    }
    // one sample of the flip re-check: the first pass's layer input, with y_s and y_e of the scalar learner
    void subfit_sample(int il, int e, int s, const std::vector<float>& ys, const std::vector<float>& ye, double c_today) {
        if (!sf_on || !sf) return;
        const int D = g.dim;
        Dev& ld = devs[(size_t) L[0].dev];
        cudaSetDevice(ld.id);
        std::vector<float> x((size_t) D);
        if (cudaMemcpyAsync(x.data(), d_sf_xs + (size_t) il * D, sizeof(float) * (size_t) D, cudaMemcpyDeviceToHost, ld.st) != cudaSuccess ||
            cudaStreamSynchronize(ld.st) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        ds4sf::Changes ch;
        sf->add_sample(il, e, s, x.data(), ys.data(), ye.data(), c_today, ch);
        subfit_upload(ch);
    }
    void subfit_report() {
        if (!sf_on || !sf) return;
        unsigned long long cnt = 0;
        if (d_sf_cnt != nullptr) {
            cudaSetDevice(devs[(size_t) L[0].dev].id);
            if (cudaMemcpy(&cnt, d_sf_cnt, sizeof cnt, cudaMemcpyDeviceToHost) != cudaSuccess) (void) cudaGetLastError();
        }
        const ds4sf::Summary sm = sf->summary();
        std::fprintf(stderr,
                     "ds4: subfit: %lld windows, %lld samples, pairs %zu (held-out window full %zu, fitted %zu, no slot %zu), held-out error "
                     "before/after: ready pairs %.3f/%.3f, fitted pairs %.3f/%.3f, picks the fit changed %llu (+%lld), table writes %lld%s\n",
                     sf_windows, sf->samples(), sm.pairs, sm.ready, sm.fitted, sm.unslotted, sm.before_ready, sm.after_ready, sm.before_fit, sm.after_fit,
                     cnt, (long long) cnt - sf_cnt_seen, sf_writes, sf_apply ? "" : " (observe: nothing applied)");
        sf_cnt_seen = (long long) cnt;
    }
    void subfit_save() const {
        if (!sf_on || !sf || !sf_save_ok || !sf->dirty()) return;
        std::string err;
        if (sf->save(subfit_path(), err)) sf->clear_dirty();
        else std::fprintf(stderr, "ds4: subfit: not saved (%s)\n", err.c_str());
    }
    // DS4_SUBFIT_SELFTEST=1: the fitting math on synthetic pairs, no GPU (once); =2 also ends the process
    static void subfit_selftest_once() {
        static bool done = false;
        const char* st = std::getenv("DS4_SUBFIT_SELFTEST");
        if (done || st == nullptr || std::atoi(st) == 0) return;
        done = true;
        const bool pass = ds4sf::selftest();
        if (std::atoi(st) >= 2) std::exit(pass ? 0 : 1);
    }
    // ---- DS4_STANDIN_BALANCE (see the members): the device table, the host's round (bal_round, between tokens) and its report
    void bal_init() {
        const char* on = std::getenv("DS4_STANDIN_BALANCE");
        if (on == nullptr || std::atoi(on) == 0) return;
        if (!learn_on || learn_observe) {   // (observe: the table learns, nothing acts on it)
            std::fprintf(stderr, "ds4: stand-ins: balance off (it needs DS4_STANDIN_LEARN=1%s)\n", learn_observe ? "; =observe applies nothing" : "");
            return;
        }
        const int nl = g.nl, n = g.n_exp;
        const size_t cnt = (size_t) nl * n * n;
        cudaSetDevice(devs[(size_t) L[0].dev].id);
        if (cudaMalloc(&d_pair_err, sizeof(float) * cnt) != cudaSuccess) {
            (void) cudaGetLastError();
            d_pair_err = nullptr;
            std::fprintf(stderr, "ds4: stand-ins: balance off (no device memory)\n");
            return;
        }
        bal_err_h.assign(cnt, -1.0f);
        bal_err_new.assign(cnt, -1.0f);
        if (cudaMemcpy(d_pair_err, bal_err_h.data(), sizeof(float) * cnt, cudaMemcpyHostToDevice) != cudaSuccess) {
            (void) cudaGetLastError();
            cudaFree(d_pair_err);
            d_pair_err = nullptr;
            std::fprintf(stderr, "ds4: stand-ins: balance off (the table did not upload)\n");
            return;
        }
        const size_t ne = (size_t) nl * n;
        bal_use.reset(new std::atomic<float>[ne]);
        bal_state.reset(new std::atomic<int>[ne]);
        for (size_t k = 0; k < ne; ++k) {
            bal_use[k].store(0.0f, std::memory_order_relaxed);
            bal_state[k].store(0, std::memory_order_relaxed);
        }
        bal_miss.assign(ne, 0.0);
        bal_miss_last.assign(ne, 0u);
        bal_opp.assign(ne, 0);
        bal_want.assign((size_t) n, 0);
        bal_rank.reserve((size_t) n);
        bal_on = true;
        std::fprintf(stderr, "ds4: stand-ins: balance on (every %d decode tokens: the stand-ins by measured error, the top decile of each layer kept "
                             "in the store, the bottom decile given up; table %.0f MB)\n", kBalRound, (double) (sizeof(float) * cnt) / 1048576.0);
    }
    // one round (between tokens; the serve lane has finished the last token's records): the errors of the ready pairs (rows of a changed layer
    // are uploaded), the read cost, the misses and use halved, then per layer the ranking and the one-step moves with their store priorities
    bool bal_round(std::string& err) {
        const int nl = g.nl, n = g.n_exp;
        const size_t nn = (size_t) n * n;
        Dev& ld = devs[(size_t) L[0].dev];
        cudaSetDevice(ld.id);
        bal_err_new.assign((size_t) nl * nn, -1.0f);
        bal_ready = 0;
        for (const auto& kv : learn_pairs) {
            const LearnPair& p = kv.second;
            if (!(p.ee > 0.0) || !std::isfinite(p.ee)) continue;
            const int il = (int) (kv.first >> 40), e = (int) ((kv.first >> 20) & 0xFFFFFu), s = (int) (kv.first & 0xFFFFFu);
            if (il >= nl || e >= n || s >= n) continue;
            // Q6: the pooled estimate (a pair under kLearnReady samples is ready when its expert / layer group is); off: the pair's own, as before
            const pool::Est es = learn_est(kv.first, p);
            if (!es.ready) continue;
            if (p.n < kLearnReady) ++pool_borrowed;
            bal_err_new[((size_t) il * n + e) * n + s] = (float) es.err;
            ++bal_ready;
        }
        // (6 Nov review: the kernel scales the gap by the pair's error RELATIVE to its layer's mean, so the budget keeps the gap's units -
        //  a raw output error in place of the gap made measured pairs look far safer than the budget was tuned for)
        for (int il = 0; il < nl; ++il) {
            float* row = bal_err_new.data() + (size_t) il * nn;
            double sum = 0.0;
            size_t cnt = 0;
            for (size_t i = 0; i < nn; ++i)
                if (row[i] >= 0.0f) sum += row[i], ++cnt;
            if (cnt == 0) continue;
            const double mean = std::max(1e-6, sum / (double) cnt);
            for (size_t i = 0; i < nn; ++i)
                if (row[i] >= 0.0f) row[i] = (float) std::min(4.0, std::max(0.25, (double) row[i] / mean));
        }
        for (int il = 0; il < nl; ++il) {   // (only the layers whose values changed go to the device)
            const size_t off = (size_t) il * nn;
            if (std::memcmp(bal_err_new.data() + off, bal_err_h.data() + off, nn * sizeof(float)) == 0) continue;
            std::memcpy(bal_err_h.data() + off, bal_err_new.data() + off, nn * sizeof(float));
            CK(cudaMemcpyAsync(d_pair_err + off, bal_err_h.data() + off, nn * sizeof(float), cudaMemcpyHostToDevice, ld.st));
        }
        CK(cudaStreamSynchronize(ld.st));
        // the read cost: the store's demand wait per demand miss, both halved each round
        if (store) {
            const auto& st = store->stats();
            const int64_t w = st.wait_ns.load(), m = st.misses.load();
            bal_cw = 0.5 * bal_cw + (double) (w - bal_wait_last);
            bal_cm = 0.5 * bal_cm + (double) (m - bal_misses_last);
            bal_wait_last = w;
            bal_misses_last = m;
        }
        bal_cost_ms = bal_cm > 0.0 ? bal_cw / bal_cm / 1e6 : 0.0;
        for (int il = 0; il < nl; ++il) {
            const size_t base = (size_t) il * n;
            if (store) {
                store->miss_counts(il, bal_mc);
                for (int e = 0; e < n && (size_t) e < bal_mc.size(); ++e) {
                    const size_t k = base + (size_t) e;
                    bal_miss[k] = 0.5 * bal_miss[k] + (double) (bal_mc[(size_t) e] - bal_miss_last[k]);
                    bal_miss_last[k] = bal_mc[(size_t) e];
                }
            }
            // the ranking: experts with a ready pair only; value / cost, the top and bottom tenth get a desire
            bal_rank.clear();
            for (int e = 0; e < n; ++e) {
                const size_t k = base + (size_t) e;
                bal_want[(size_t) e] = 0;
                const float* row = bal_err_h.data() + ((size_t) il * n + e) * n;
                float best = -1.0f;
                for (int s = 0; s < n; ++s)
                    if (row[s] >= 0.0f && (best < 0.0f || row[s] < best)) best = row[s];
                if (best < 0.0f) continue;
                const double value = (double) bal_use[k].load(std::memory_order_relaxed) * (double) best;
                const double cost = bal_cost_ms * bal_miss[k];
                bal_rank.push_back({value / (cost + 1e-9), e});
            }
            std::sort(bal_rank.begin(), bal_rank.end(), [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            const size_t m = bal_rank.size() / 10;
            for (size_t i = 0; i < m; ++i) {
                bal_want[(size_t) bal_rank[i].second] = 1;
                bal_want[(size_t) bal_rank[bal_rank.size() - 1 - i].second] = -1;
            }
            for (int e = 0; e < n; ++e) {
                const size_t k = base + (size_t) e;
                const int d = bal_want[(size_t) e];
                const int st0 = bal_state[k].load(std::memory_order_relaxed);
                int st1 = st0;
                if (d == 0) {
                    bal_opp[k] = 0;
                } else if (st0 == 0) {
                    st1 = d;
                    bal_opp[k] = 0;
                } else if (d == st0) {
                    bal_opp[k] = 0;
                } else if (++bal_opp[k] >= 2) {   // (back to 0 only after two rounds on the other side)
                    st1 = 0;
                    bal_opp[k] = 0;
                }
                if (st1 != st0) {
                    bal_state[k].store(st1, std::memory_order_relaxed);
                    if (store) store->set_prio(il, e, st1);
                }
            }
        }
        for (size_t k = 0; k < (size_t) nl * n; ++k)
            bal_use[k].store(0.5f * bal_use[k].load(std::memory_order_relaxed), std::memory_order_relaxed);
        return true;
    }
    void bal_print() const {
        long long up = 0, down = 0;
        for (size_t k = 0; k < (size_t) g.nl * g.n_exp; ++k) {
            const int s = bal_state[k].load(std::memory_order_relaxed);
            up += s > 0;
            down += s < 0;
        }
        std::fprintf(stderr, "ds4: request: balance: %d pairs measured, %lld swapped in, %lld soft-masked, read cost %.3f ms/miss\n", bal_ready,
                     up, down, bal_cost_ms);
    }
    void learn_print() {
        int ready = 0;
        double dev = 0.0;
        for (const auto& kv : learn_pairs)
            if (kv.second.n >= kLearnReady) {
                ++ready;
                dev += std::fabs((double) kv.second.c - 1.0);
            }
        size_t pooled = 0;
        for (const auto& kv : learn_exp_g)
            if (kv.second.n >= pool::kReady) ++pooled;
        std::fprintf(stderr, "ds4: request: stand-in learn: %d pairs ready (own), %zu experts pooled, %lld balance-ready pairs borrowed since start, "
                     "%lld samples this request, mean |c-1| %.4f\n", ready, pooled, pool_borrowed,
                     learn_samples_req, ready > 0 ? dev / ready : 0.0);
        learn_samples_req = 0;
    }

    // ---- a window: T tokens at positions pos .. pos + T - 1 through every layer; the logits of its last `logits` rows
    bool step(int token, bool want_logits, std::string& err) {
        if (!fr_on || !want_logits || d_standin == nullptr) return forward(&token, 1, want_logits ? 1 : 0, err);
        struct MlEnd {   // (DS4_MASK=learn: the token's end, whichever way the step ends)
            Impl* m;
            ~MlEnd() {
                if (m->mask_learn_on) m->ml_end();
            }
        } mle{this};
        if (bal_on && ++bal_toks % kBalRound == 0 && !bal_round(err)) return false;   // (DS4_STANDIN_BALANCE: between tokens)
        const int64_t p0 = pos;
        const double t_step = now_ms();
        bool rc = false, flipped = false, explore_cut = false;
        float gap = 0.0f, rk = 0.0f;
        if (tune_on) {   // the budget this token runs at (a request starts when this step does not follow the last decode step)
            if (p0 != tune_last_pos) tune.begin_request();
            const float b = tune.budget_for_next_token();
            fr_k = tune.k();
            if (tune.mask_testing()) mask_test_arm(tune.arm());   // (DS4_MASK=learn: this arm's levels, when the arm changes)
            if (b != tune_b) {
                tune_b = b;
                Dev& sd = devs[(size_t) L[0].dev];
                cudaSetDevice(sd.id);
                CK(cudaMemcpyAsync(&d_standin->budget, &tune_b, sizeof tune_b, cudaMemcpyHostToDevice, sd.st));
            }
        }
        // the tuner's report of this token (its wall time with a re-run, the re-check and its verdict), whichever way the step ends
        struct Report {
            Impl* m;
            const double& t0;
            const bool& rc;
            const float& gap;
            const float& risk;
            const bool& flipped;
            const bool& explore;
            ~Report() {
                if (!m->tune_on) return;
                m->tune_last_pos = m->pos;
                m->tune.end_token((now_ms() - t0) / 1000.0, rc, gap, risk, flipped, explore);
                if (++m->tune_toks % 4096 == 0) m->tune.save(m->tune_path);
            }
        } report{this, t_step, rc, gap, rk, flipped, explore_cut};
        // (the record needs no reset: this pass's router writes every trunk layer's entry - its first stand-in, or -1 - 6 Nov review)
        if (sf_on && ++sf_windows % ds4sf::kReportEvery == 0) subfit_report();
        if (learn_on) learn_pass = 1;   // this pass keeps each layer's per-slot down outputs in its own slice (gg::moe_part_override)
        const bool fwd1 = forward(&token, 1, 1, err);
        learn_pass = 0;
        if (!fwd1) return false;
        // the stand-ins' flip re-check: did this token take any, and is its top-two gap a close call against their risk
        Dev& sd = devs[(size_t) L[0].dev];
        cudaSetDevice(sd.id);
        int used = 0;
        float risk = 0.0f;
        CK(cudaMemcpyAsync(&used, &d_standin->used[0], sizeof used, cudaMemcpyDeviceToHost, sd.st));
        CK(cudaMemcpyAsync(&risk, &d_standin->risk[0], sizeof risk, cudaMemcpyDeviceToHost, sd.st));
        CK(cudaStreamSynchronize(sd.st));
        // (the re-check study: a token that took no stand-in, or no close call, is "not close" and cannot flip)
        auto study_quiet = [&] {
            ++fr_pc[fr_prev][0];
            ++fr_ff[fr_prev_flip][0];
            fr_prev = 0;
            fr_prev_flip = 0;
        };
        if (!used) {
            study_quiet();
            return true;
        }
        ++fr_used;
        rk = risk;
        Dev& hd = devs[(size_t) head_dev];
        cudaSetDevice(hd.id);
        float t2[3];
        logit_top2(hd.logits, g.vocab, d_top2, hd.st);
        CK(cudaMemcpyAsync(t2, d_top2, sizeof t2, cudaMemcpyDeviceToHost, hd.st));
        CK(cudaStreamSynchronize(hd.st));
        gap = t2[0] - t2[1];
        // a stop id on top (the reply's end) is re-run exactly whatever its gap: a stand-in's error can turn a token into the end (8 Nov)
        const bool stop_tok = stop_ids.count((int) t2[2]) > 0;
        if (gap >= fr_k * risk && !stop_tok) {
            // Q6 (STRATA_FRAGILE_EXPLORE_EVERY, opt-in): every n-th such token with gap / risk in [k, 8k) is re-checked anyway, so the ring
            // sees flips above k too (1757a7d3f); the tuner counts it as an explore cut
            if (tune_on && tune.explore_due(gap, risk)) {
                explore_cut = true;
            } else {
                if (tune_on) tune.note_skipped();   // (the k gate: it took stand-ins, its gap is not a close call)
                if (mask_learn_on && ++ml_nrc % kMlSampleEvery == 0) ml_sample();
                study_quiet();
                return true;
            }
        }
        rc = true;
        const int before = (int) t2[2];
        int lil = -1, le = -1, ls = -1;   // (DS4_STANDIN_LEARN: this token's sample, when the record has a stand-in)
        std::string lerr;
        const bool lrn = learn_on && learn_prepare(lil, le, ls, lerr);
        if (!lerr.empty()) {
            err = lerr;
            return false;
        }
        if (mask_learn_on) {   // DS4_MASK=learn: the first pass's logits, kept before the exact run overwrites them
            cudaSetDevice(hd.id);
            CK(cudaMemcpyAsync(d_logit0, hd.logits, sizeof(float) * (size_t) g.vocab, cudaMemcpyDeviceToDevice, hd.st));
            CK(cudaStreamSynchronize(hd.st));
        }
        pos = p0;   // the same position again, exactly (forward appends the token again)
        toks.resize((size_t) p0);
        ctoks.resize((size_t) p0);
        standin_bypass = true;
        learn_pass = lrn ? 2 : 0;
        const bool ok = forward(&token, 1, 1, err);
        learn_pass = 0;
        standin_bypass = false;
        if (lrn) learn_want_r[lil].store(-1, std::memory_order_release);
        if (!ok) return false;
        if (lrn && !learn_finish(lil, le, ls, err)) return false;
        --st.tokens;   // (one token, run twice)
        ++fr_checks;
        cudaSetDevice(hd.id);
        logit_top2(hd.logits, g.vocab, d_top2, hd.st);
        CK(cudaMemcpyAsync(t2, d_top2, sizeof t2, cudaMemcpyDeviceToHost, hd.st));
        CK(cudaStreamSynchronize(hd.st));
        flipped = (int) t2[2] != before;
        fr_flips += flipped;
        // 9 Nov: a control re-check - the exact pass once more; the two exact top tokens differ only by noise (the k evidence's floor)
        if (tune_on && tune.control_due()) {
            const int exact1 = (int) t2[2];
            pos = p0;
            toks.resize((size_t) p0);
            ctoks.resize((size_t) p0);
            standin_bypass = true;
            const bool ok2 = forward(&token, 1, 1, err);
            standin_bypass = false;
            if (!ok2) return false;
            --st.tokens;
            cudaSetDevice(hd.id);
            logit_top2(hd.logits, g.vocab, d_top2, hd.st);
            CK(cudaMemcpyAsync(t2, d_top2, sizeof t2, cudaMemcpyDeviceToHost, hd.st));
            CK(cudaStreamSynchronize(hd.st));
            tune.note_control((int) t2[2] != exact1);
        }
        if (stop_tok) {   // (the exact run's top-1 is the same stop: the reply really ends here)
            ++fr_stop_checks;
            fr_stop_kept += !flipped;
        }
        if (mask_learn_on) ml_recheck(flipped);
        // the re-check study: this token was a close call (and flipped or not)
        ++fr_pc[fr_prev][1];
        fr_pf[fr_prev] += flipped;
        ++fr_ff[fr_prev_flip][0];
        fr_ff[fr_prev_flip][1] += flipped;
        if (lil >= 0) {
            ++fr_fl[std::min(7, lil / 8)][0];
            fr_fl[std::min(7, lil / 8)][1] += flipped;
        }
        fr_prev = 1;
        fr_prev_flip = flipped ? 1 : 0;
        return true;
    }


    // layer L0 for a chunk of T tokens at p0 as group member mi: layer()'s arithmetic over the chunk's rows (the
    // projections as GEMMs, the attention and the indexer in slabs, the routed experts as sorted rows: the VRAM ones in
    // place, the CPU lane's streamed in batches).  kv_only (a long prompt's first pass, Run::stop): only what the layers
    // after it read of these rows - its compressed KV and index keys - and nothing of its own attention or experts
    bool layer_chunk(Layer& L0, int mi, int64_t p0, int T, const WinPlan& wp, Streamer& S, std::string& err,
                     bool kv_only = false) {
        Layer& l = member(L0, mi);
        Dev& d = devs[(size_t) l.dev];
        Chunk& c = *chunks[(size_t) l.dev];
        cudaSetDevice(d.id);
        cudaStream_t s = d.st;
        prof_mark(d, 0);
        const int nm = L0.nm;
        const int D = g.dim, H = g.hc, HD = g.hd, NHL = l.ahn, HQ = NHL * HD, OG = l.ogn, FF = l.ffn;
        const ArGroup& ab = groups[(size_t) L0.grp].arb;
        const float* freqs = l.ratio ? d.freqs_comp : d.freqs_win;
        // Engram, in slabs of 256 tokens
        if (l.eg >= 0) {
            const int cols = (pk.eg_ngram - 1) * pk.eg_heads, ehd = pk.eg_hd;
            const size_t per = (size_t) cols * (ehd + ehd / 32);
            const int slot = wp.eg_slot >= 0 ? wp.eg_slot : wp.k % 2;   // (read ahead by the run: two in flight)
            uint8_t* host = c.eg_host[slot] + (size_t) l.eg * c.C * per;
            CK(cudaMemcpyAsync(c.eg_rows, host, (size_t) T * per, cudaMemcpyHostToDevice, s));
            CK(cudaEventRecord(c.eg_ev[slot], s));
            for (int s0 = 0; s0 < T; s0 += 256) {
                const int ns = std::min(256, T - s0);
                engram_dequant_tok(c.eg_rows + (size_t) s0 * per, per, cols, ns, ehd, c.eg_x, s, (int) eg_fmt[(size_t) l.eg]);
                x3::rows_f16(c.eg_x, cols * ehd, nullptr, ns, cols * ehd, c.eg_x16, s);
                if (!gemm(d, c, l.eg_wkv, c.eg_x16, cols * ehd, ns, c.eg_kv, (H + 1) * D, 0.0f, err)) return false;
                engram_gate(c.h + (size_t) s0 * H * D, c.eg_kv, l.eg_w, H, D, ns, g.eps, s);
            }
        }
        prof_mark(d, 4);
        // attention
#if defined(STRATA_METAL)
        // the mix and the split in one dispatch (hc_mix + hc_split were two, back to back on the same token)
        hc_mix_split(c.h, l.hca_fn, g.hc * g.dim, (2 + g.hc) * g.hc, T, g.eps, c.mix, l.hca_scale, l.hca_base, H,
                     g.sinkhorn, g.hc_eps, c.a_pre, c.a_post, c.a_comb, s);
#else
        if (!hc_mix_chunk(d, c, c.h, l.hca_fn, T, c.mix, err)) return false;
        hc_split(c.mix, l.hca_scale, l.hca_base, H, g.sinkhorn, g.hc_eps, T, c.a_pre, c.a_post, c.a_comb, s);
#endif
        dump_sub(d, "mix0", l.il, p0, T, c.mix, (size_t) T * 32 * 4);
        hc_pre_norm(c.h, c.pre, l.attn_norm, D, H, T, g.eps, c.x, s);
        dump_sub(d, "a_mix", l.il, p0, T, c.mix, (size_t) T * 32 * 4);
        dump_sub(d, "a_pre", l.il, p0, T, c.a_pre, (size_t) T * 8 * 4);
        dump_sub(d, "a_post", l.il, p0, T, c.a_post, (size_t) T * 8 * 4);
        dump_sub(d, "a_comb", l.il, p0, T, c.a_comb, (size_t) T * 64 * 4);
        dump_sub(d, "attn_x", l.il, p0, T, c.x, (size_t) T * D * 4);
        x3::rows_f16(c.x, D, nullptr, T, D, c.x16, s);
        prof_mark(d, 5);
        if (!kv_only && (!gemm(d, c, l.wq_a, c.x16, D, T, c.qr, g.q_lora, 0.0f, err) ||
                         !gemm(d, c, l.wkv, c.x16, D, T, c.kvr, HD, 0.0f, err)))
            return false;
        if (l.kv_src && !gemm(d, c, l.c_wkv, c.x16, D, T, c.ckr, HD, 0.0f, err)) return false;
        if (l.kv_src && l.ratio > 1 && !gemm(d, c, l.c_wgate, c.x16, D, T, c.cgr, HD, 0.0f, err)) return false;
        prof_mark(d, 6);
        const bool snap = !kv_only && wp.snap_t >= 0 && mi == 0 && L0.snap_win != nullptr;
        if (!kv_only) {
            dump_sub(d, "qr_raw", l.il, p0, T, c.qr, (size_t) T * g.q_lora * 4);
            dump_sub(d, "kvr_raw", l.il, p0, T, c.kvr, (size_t) T * HD * 4);
            Finish fq;
            fq.w = l.q_norm;
            fq.eps = g.eps;
            finish(c.qr, T, g.q_lora, g.q_lora, fq, s);
            x3::rows_f16(c.qr, g.q_lora, nullptr, T, g.q_lora, c.qr16, s);
            // the window rows: the ring's (positions p0 - win ..) then the chunk's
            ring_to_ext(l.win, c.ext, p0, g.win, HD, s);
            Finish fk;
            fk.w = l.kv_norm;
            fk.eps = g.eps;
            fk.rd = g.rd;
            fk.pos = (int) p0;
            fk.freqs = freqs;
            fk.quant = 1;
            fk.dst = c.ext + (size_t) g.win * HD;
            fk.dst_stride = HD;
            finish(c.kvr, T, HD, HD, fk, s);
            // feed_mark's checkpoint: the ring as it was before row snap_t - the old ring, then the chunk's rows before it
            if (snap) {
                CK(cudaMemcpyAsync(L0.snap_win, l.win, (size_t) g.win * win_rb(), cudaMemcpyDeviceToDevice, s));
                if (wp.snap_t > 0) ext_to_ring(c.ext, L0.snap_win, p0, g.win, wp.snap_t, HD, s, nullptr);
            }
            ext_to_ring(c.ext, l.win, p0, g.win, T, HD, s, nullptr);
        }
        const uint8_t* ckv = nullptr;
        const long long ss = (long long) o.max_context + 64;
        if (l.ratio > 0) {
            Src& sr = srcs[(size_t) l.src];
            const int R = l.ratio;
            const int64_t g_first = p0 / R, g_end = (p0 + T) / R;
            const int ng = (int) std::max<int64_t>(0, g_end - g_first);
            const float* latent = c.latent;
            if (l.kv_src) {
                if (R == 1) {
                    Finish fc;
                    fc.w = l.c_norm;
                    fc.eps = g.eps;
                    finish(c.ckr, T, HD, HD, fc, s);
                    latent = c.ckr;
                } else {
                    if (snap && L0.snap_kv != nullptr) {   // (each slot: the latest row before snap_t that holds it)
                        const int64_t ps = p0 + wp.snap_t;
                        for (int sl = 0; sl < R; ++sl) {
                            const int64_t q = ps - 1 - (((ps - 1 - sl) % R) + R) % R;
                            const float* kv = q >= p0 ? c.ckr + (size_t) (q - p0) * HD : l.c_kv + (size_t) sl * HD;
                            const float* sc = q >= p0 ? c.cgr + (size_t) (q - p0) * HD : l.c_score + (size_t) sl * HD;
                            CK(cudaMemcpyAsync(L0.snap_kv + (size_t) sl * HD, kv, (size_t) HD * 4, cudaMemcpyDeviceToDevice, s));
                            CK(cudaMemcpyAsync(L0.snap_sc + (size_t) sl * HD, sc, (size_t) HD * 4, cudaMemcpyDeviceToDevice, s));
                        }
                    }
                    compress_win(c.ckr, c.cgr, l.c_kv, l.c_score, R, (int) p0, T, HD, l.c_norm, g.eps, c.latent, s);
                }
            }
            const int clen_max = (int) ((p0 + T) / R);
            if (l.ix_src) {
                Src& ks = srcs[(size_t) l.ik_src];
                if (l.owns_k && ng > 0) {
                    x3::rows_f16(latent, HD, nullptr, ng, HD, c.lat16, s);
                    if (!gemm(d, c, l.i_wk, c.lat16, HD, ng, c.ikr, g.ix_hd, 0.0f, err)) return false;
                    Finish fi;
                    fi.w = l.ik_norm;
                    fi.eps = g.eps;
                    fi.rd = g.rd;
                    fi.pos = (int) (g_first * R);
                    fi.pos_step = R;
                    fi.freqs = freqs;
                    fi.quant = 3;
                    fi.pdst = ks.ik[(size_t) l.dev] + (size_t) g_first * ik_rb();
                    fi.pdst_stride = (long long) ik_rb();
                    finish(c.ikr, ng, g.ix_hd, g.ix_hd, fi, s);
                }
                if (clen_max > 0 && !kv_only) {
                    if (!gemm_f16w(c, l.i_wproj, g.ix_heads, D, c.x16, D, T,
                                   1.0f / std::sqrt((float) g.ix_hd) / std::sqrt((float) g.ix_heads), c.iw, 64, err))
                        return false;
                    for (int a0 = 0; a0 < T; a0 += c.AI) {
                        const int na = std::min(c.AI, T - a0);
                        const int64_t pa = p0 + a0;
                        if (!gemm(d, c, l.i_wq_b, c.qr16 + (size_t) a0 * g.q_lora, g.q_lora, na, c.iq,
                                  g.ix_heads * g.ix_hd, 0.0f, err))
                            return false;
                        Finish fi;
                        fi.rd = g.rd;
                        fi.pos = (int) pa;
                        fi.vpp = g.ix_heads;
                        fi.freqs = freqs;
                        fi.quant = 3;
                        finish(c.iq, na * g.ix_heads, g.ix_hd, g.ix_hd, fi, s);
                        Rows lim;
                        lim.gen = 1;
                        lim.p0 = pa;
                        lim.R = R;
                        lim.kcap = g.ix_topk;
                        lim.ccap = g.cand_topk;
                        lim.blk = std::max(1, g.cand_blk);
                        const int nlast = (int) ((pa + na) / R);   // the slab's widest query
                        int* tk = c.topk + (size_t) a0 * topk_stride();
                        int* cd = c.cand + (size_t) a0 * cand_stride();
                        const float* iw = c.iw + (size_t) a0 * 64;
                        if (nlast <= 0) continue;
                        if (l.uses_cand && (nlast + g.cand_blk - 1) / g.cand_blk > g.cand_topk) {
                            Rows cl = lim;
                            cl.gen = 2;
                            index_score(c.iq, iw, ks.ik[(size_t) l.dev], g.ix_heads, g.ix_hd, na, g.cand_topk * g.cand_blk,
                                        cd, (int) cand_stride(), g.cand_blk, cl, c.scores, ss, s);
                            Rows tr = lim;
                            tr.gen = 3;
                            topk(c.scores, ss, na, tr, cd, (int) cand_stride(), g.cand_blk, tk, (int) topk_stride(), s);
                        } else {
                            index_score(c.iq, iw, ks.ik[(size_t) l.dev], g.ix_heads, g.ix_hd, na, nlast, nullptr, 0, 1,
                                        lim, c.scores, ss, s);
                            if (l.cand_src) {
                                Rows cr = lim;
                                cr.kcap = g.cand_topk;
                                cand_blocks(c.scores, ss, na, cr, g.cand_blk, c.bm, (long long) bm_stride(), cd,
                                            (int) cand_stride(), s);
                            }
                            topk(c.scores, ss, na, lim, nullptr, 0, 1, tk, (int) topk_stride(), s);
                        }
                    }
                }
            }
            if (l.kv_src && ng > 0) {
                Finish fc;
                fc.rd = g.rd;
                fc.pos = (int) (g_first * R);
                fc.pos_step = R;
                fc.freqs = freqs;
                fc.quant = 2;
                fc.pdst = sr.ckv[(size_t) l.dev] + (size_t) g_first * ckv_rb();
                fc.pdst_stride = (long long) ckv_rb();
                finish(const_cast<float*>(latent), ng, HD, HD, fc, s);
                if (mi == 0 && sr.remote) {   // the new rows for the other groups' readers (slot k % 2, once
                    const int slot = wp.k % 2;  // they took the chunk before last's)
                    if (wp.k >= 2)
                        for (int r : sr.readers) wait_flags(sr.x_ack + ((size_t) slot * devs.size() + r) * 32, 1, 32, wp.win - 2, s);
                    Xfer x;
                    x.src[0] = fc.pdst;
                    x.dst[0] = sr.stage(slot);
                    x.bytes[0] = (size_t) ng * ckv_rb();
                    x.n = 1;
                    if (l.owns_k && srcs[(size_t) l.ik_src].ik[(size_t) l.dev] != nullptr) {
                        x.src[1] = srcs[(size_t) l.ik_src].ik[(size_t) l.dev] + (size_t) g_first * ik_rb();
                        x.dst[1] = sr.stage(slot) + x_cap() * ckv_rb();
                        x.bytes[1] = (size_t) ng * ik_rb();
                        x.n = 2;
                    }
                    xfer_put(x, sr.flag(slot), wp.win, d.xcnt, s);
                }
            }
            ckv = sr.ckv[(size_t) l.dev];
        }
        if (kv_only) return true;
        prof_mark(d, 7);
        // the attention in slabs: q, the sparse attention, wo_a, wo_b (this member's share) into acc
        if (NHL == 0) CK(cudaMemsetAsync(c.acc, 0, (size_t) T * D * sizeof(*c.acc), s));   // (no heads)
        for (int a0 = 0; a0 < T && NHL > 0; a0 += c.A) {
            const int na = std::min(c.A, T - a0);
            if (!gemm(d, c, l.wq_b, c.qr16 + (size_t) a0 * g.q_lora, g.q_lora, na, c.q, HQ, 0.0f, err)) return false;
            Finish fr;
            fr.rd = g.rd;
            fr.pos = (int) (p0 + a0);
            fr.vpp = NHL;
            fr.freqs = freqs;
            finish(c.q, na * NHL, HD, HD, fr, s);
            prof_mark(d, 8);
            if (a0 == 0 && na == T) dump_sub(d, "q", l.il, p0, T, c.q, (size_t) T * HQ * 4);
            AttnRows ar;
            ar.gen = 1;
            ar.p0 = p0;
            ar.t0 = a0;
            ar.win = g.win;
            ar.R = l.ratio;
            ar.kcap = g.ix_topk;
            sparse_attn(c.q, c.ext, ckv, c.topk + (size_t) a0 * topk_stride(), (int) topk_stride(), ar, l.sink, NHL, HD,
                        na, 1.0f / std::sqrt((float) HD), c.o, s, kKvFp4, 0, &d.attn_scr);   // (a short last slab)
            prof_mark(d, 9);
            if (a0 == 0 && na == T) dump_sub(d, "o", l.il, p0, T, c.o, (size_t) T * HQ * 4);
            Finish fo;
            fo.rd = g.rd;
            fo.pos = (int) (p0 + a0);
            fo.vpp = NHL;
            fo.freqs = freqs;
            fo.inverse = 1;
            fo.quant = 1;
            finish(c.o, na * NHL, HD, HD, fo, s);
            if (a0 == 0 && na == T) dump_sub(d, "o_fin", l.il, p0, T, c.o, (size_t) T * HQ * 4);
            x3::rows_f16(c.o, HQ, nullptr, na, HQ, c.o16, s);
            const int per = HQ / OG;
            for (int gi = 0; gi < OG; ++gi)
                if (!gemm(d, c, l.wo_a[gi], c.o16 + (size_t) gi * per, HQ, na, c.oa + (size_t) gi * g.o_lora,
                          OG * g.o_lora, 0.0f, err))
                    return false;
            x3::rows_f16(c.oa, OG * g.o_lora, nullptr, na, OG * g.o_lora, c.oa16, s);
            if (!gemm(d, c, l.wo_b, c.oa16, OG * g.o_lora, na, c.acc + (size_t) a0 * D, D, 0.0f, err)) return false;
            if (a0 == 0 && na == T) dump_sub(d, "ao", l.il, p0, T, c.acc, (size_t) T * D * 4);
        }
        if (nm > 1) allreduce(c.acc, T * D, ab, mi, ++c.arb_seq, d.xcnt, s);
        dump_sub(d, "h_in", l.il, p0, T, c.h, (size_t) T * H * D * 4);
        hc_post_inplace(c.acc, c.h, c.a_post, c.a_comb, D, H, T, s);
        if (dump_l != nullptr && mi == 0) dump_layer(d, c.h, 1000 + l.il, p0, T);   // (after the attention, as the window path)
        prof_mark(d, 1);
        // the MoE
#if defined(STRATA_METAL)
        // the FFN half of the same fusion: mix and split in one dispatch
        hc_mix_split(c.h, l.hcf_fn, g.hc * g.dim, (2 + g.hc) * g.hc, T, g.eps, c.mix, l.hcf_scale, l.hcf_base, H,
                     g.sinkhorn, g.hc_eps, c.f_pre, c.f_post, c.f_comb, s);
#else
        if (!hc_mix_chunk(d, c, c.h, l.hcf_fn, T, c.mix, err)) return false;
        hc_split(c.mix, l.hcf_scale, l.hcf_base, H, g.sinkhorn, g.hc_eps, T, c.f_pre, c.f_post, c.f_comb, s);
#endif
        hc_pre_norm(c.h, c.a_pre, l.ffn_norm, D, H, T, g.eps, c.x, s);
        x3::rows_f16(c.x, D, nullptr, T, D, c.x16, s);
        gemv_f32(l.gate_w, c.x, l.n_exp, D, T, c.glog, 1024, s);   // (F32 x: the token path's bits)
        const RouteMask rmk = route_mask_of(l);   // (DS4_MASK: the trunk layer's mask; none when off)
        for (int r0 = 0; r0 < T; r0 += kVlRows) {   // (route()'s image bits cover kVlRows rows a call)
            const int nr = std::min(kVlRows, T - r0);
            VlBits vb;
            const bool vl = l.gate_bias_vl != nullptr && vl_bits(p0 + r0, nr, vb);
            route(c.glog + (size_t) r0 * 1024, l.gate_bias, l.n_exp, l.k_exp, nr, g.route_scale,
                  c.ridx + (size_t) r0 * kPicks, c.rw + (size_t) r0 * kPicks, s, l.gate_bias_vl, vl ? &vb : nullptr, &rmk);
        }
        const int n_vs = L0.n_slots + (int) L0.host_list.size();
        CK(cudaMemcpyAsync(l.vs_dev, l.vs_pin, (size_t) l.n_exp * 4, cudaMemcpyHostToDevice, s));   // (this member's)
        // STRATA_PREFILL_STANDIN: the stand-ins on this chunk's picks (after the mask, which route() applied), before they are
        // sorted and streamed: the first sa_rows rows (up to pf_end), then the agree rule over all T.  On the card here: a virtual
        // slot below n_slots, what is not streamed (the ring's and DS4_LEND's table entries do not serve a chunk).  n_queued: the
        // experts flow_spec queued for this layer's chunk (virtual slots from n_slots on), read whatever is picked.  spec_k, spec_il,
        // n_spec and vs_pin are this thread's alone (flow_spec runs on it, before this layer): the readers see the items only, and
        // what is queued does not depend on how far they are
        const int sa_rows = pf_on && !pf_exact && c.flow ? (int) std::max<int64_t>(0, std::min<int64_t>(T, pf_end - p0)) : 0;
        const int n_queued = sa_rows > 0 && c.spec_k == wp.k && c.spec_il == L0.il ? c.n_spec : 0;
        if (sa_rows > 0) {
            const size_t nb = (size_t) T * kPicks * 4;
            CK(cudaMemcpyAsync(pf_pre, c.ridx, nb, cudaMemcpyDeviceToDevice, s));
            CK(cudaMemcpyAsync(pf_pre_h, c.ridx, nb, cudaMemcpyDeviceToHost, s));   // (the router's own: the counts')
            for (int r0 = 0; r0 < sa_rows; r0 += kVlRows) {
                const int nr = std::min(kVlRows, sa_rows - r0);
                VlBits vb;
                const bool vl = l.gate_bias_vl != nullptr && vl_bits(p0 + r0, nr, vb);
                route_standin(c.glog + (size_t) r0 * 1024, l.gate_bias, l.n_exp, l.k_exp, nr, c.ridx + (size_t) r0 * kPicks,
                              c.rw + (size_t) r0 * kPicks, l.vs_dev, L0.n_slots, standin_floor, standin_edge, standin_budget,
                              rmk.m != nullptr, s, l.gate_bias_vl, vl ? &vb : nullptr);
            }
            route_standin_agree(c.ridx, pf_pre, T, l.k_exp, l.vs_dev, L0.n_slots, l.n_exp, pf_need, s, n_queued);
            CK(cudaMemcpyAsync(pf_need_h, pf_need, (size_t) l.n_exp * 4, cudaMemcpyDeviceToHost, s));   // (for the report)
        }
        moe_sort(c.ridx, T, l.k_exp, l.vs_dev, n_vs, c.bounds, c.row_tok, c.pos, s);
        CK(cudaMemcpyAsync(c.bounds_pin, c.bounds, (size_t) (n_vs + 1) * 4, cudaMemcpyDeviceToHost, s));
        prof_mark(d, 10);
        // the shared expert into acc while the host waits for the bounds
        if (!gemm(d, c, l.s1, c.x16, D, T, c.sg, FF, 0.0f, err) || !gemm(d, c, l.s3, c.x16, D, T, c.su, FF, 0.0f, err))
            return false;
        swiglu(c.sg, c.su, T * FF, g.lim, c.sg, s);
        x3::rows_f16(c.sg, FF, nullptr, T, FF, c.sh16, s);
        if (!gemm(d, c, l.s2, c.sh16, FF, T, c.acc, D, 0.0f, err)) return false;
        prof_mark(d, 2);
        // the expert stream's copies keep going while the device runs this layer's attention, routing and shared expert:
        // the next items (this layer's likely experts, queued when the layer before routed) go out as they are ready and
        // ring slots free, not only once the bounds are back (Project Maya #360; DS4_FLOW_PUMP_WAIT=0: wait as before)
        static const bool pump_wait = std::getenv("DS4_FLOW_PUMP_WAIT") == nullptr ||
                                      std::atoi(std::getenv("DS4_FLOW_PUMP_WAIT")) != 0;
        if (c.flow && pump_wait)
            while (cudaStreamQuery(s) == cudaErrorNotReady) {
                if (!flow_pump(c, err)) return false;
                std::this_thread::yield();
            }
        CK(cudaStreamSynchronize(s));
        std::vector<int> b(c.bounds_pin, c.bounds_pin + n_vs + 1);
        if (dump_r != nullptr && mi == 0) {
            const size_t nk = (size_t) T * l.k_exp, np = (size_t) T * kPicks;
            std::vector<int> ri(np), rt(nk);
            std::vector<float> gl((size_t) T * l.n_exp), gb((size_t) l.n_exp);
            CK(cudaMemcpy(ri.data(), c.ridx, np * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(rt.data(), c.row_tok, nk * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy2D(gl.data(), (size_t) l.n_exp * 4, c.glog, 1024 * 4, (size_t) l.n_exp * 4, (size_t) T,
                            cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(gb.data(), l.gate_bias, gb.size() * 4, cudaMemcpyDeviceToHost));
            std::lock_guard<std::mutex> lk(dump_mu);
            const int64_t hdr[8] = {l.il, p0, T, l.k_exp, l.n_exp, n_vs, L0.n_slots, kPicks};
            std::fwrite(hdr, 8, 8, dump_r);
            std::fwrite(ri.data(), 4, np, dump_r);
            std::fwrite(L0.vs_pin, 4, (size_t) l.n_exp, dump_r);
            std::fwrite(b.data(), 4, b.size(), dump_r);
            std::fwrite(rt.data(), 4, nk, dump_r);
            std::fwrite(gl.data(), 4, gl.size(), dump_r);
            std::fwrite(gb.data(), 4, gb.size(), dump_r);
            std::fflush(dump_r);
        }
        if (mi == 0 && !l.mtp && (pred_f != nullptr || xin_f != nullptr)) {
            std::lock_guard<std::mutex> lk(dump_mu);
            if (pred_f != nullptr) {
                float* dp = nullptr;
                CK(cudaMalloc(&dp, (size_t) T * 256 * 4));
                strata_ds4_launch(pred_proj_k, T, 256, 0, s, c.x, (int) D, dp);
                std::vector<float> hp((size_t) T * 256), hl((size_t) T * l.n_exp);
                CK(cudaMemcpyAsync(hp.data(), dp, hp.size() * 4, cudaMemcpyDeviceToHost, s));
                CK(cudaMemcpy2DAsync(hl.data(), (size_t) l.n_exp * 4, c.glog, 1024 * 4, (size_t) l.n_exp * 4, (size_t) T,
                                     cudaMemcpyDeviceToHost, s));
                CK(cudaStreamSynchronize(s));
                CK(cudaFree(dp));
                std::vector<uint16_t> o(hp.size() + hl.size());
                for (size_t i = 0; i < hl.size(); ++i) o[i] = strata::kernels::f16_from_f32(hl[i]);
                for (size_t i = 0; i < hp.size(); ++i) o[hl.size() + i] = strata::kernels::f16_from_f32(hp[i]);
                const uint8_t hd[3] = {(uint8_t) l.il, (uint8_t) (T & 255), (uint8_t) (T >> 8)};
                std::fwrite(hd, 1, 3, pred_f);
                std::fwrite(o.data(), 2, o.size(), pred_f);
            }
            if (xin_f != nullptr && xin_got[(size_t) l.il] < xin_n) {   // up to 32 evenly spaced tokens of the chunk
                const int tk = std::min(std::min(T, 32), xin_n - xin_got[(size_t) l.il]);
                const int stride = std::max(1, T / tk);
                std::vector<float> hx((size_t) T * D);
                CK(cudaMemcpyAsync(hx.data(), c.x, hx.size() * 4, cudaMemcpyDeviceToHost, s));
                CK(cudaStreamSynchronize(s));
                const uint8_t hd[3] = {(uint8_t) l.il, (uint8_t) (tk & 255), (uint8_t) (tk >> 8)};
                std::fwrite(hd, 1, 3, xin_f);
                for (int i = 0; i < tk; ++i) std::fwrite(hx.data() + (size_t) std::min(T - 1, i * stride) * D, 4, (size_t) D, xin_f);
                xin_got[(size_t) l.il] += tk;
            }
        }
        if (mi == 0 && trace_f != nullptr && !l.mtp) {   // DS4_TRACE: a chunk's picks, u8 (layer | 0x80), u16 T, T x k int16 ids
            std::vector<int> ri((size_t) T * kPicks);
            if (sa_rows > 0)   // (the router's own picks, not the prompt stand-ins')
                std::memcpy(ri.data(), pf_pre_h, ri.size() * 4);
            else
                CK(cudaMemcpy(ri.data(), c.ridx, ri.size() * 4, cudaMemcpyDeviceToHost));
            std::lock_guard<std::mutex> lk(dump_mu);
            const uint8_t hd[3] = {(uint8_t) (l.il | 0x80), (uint8_t) (T & 255), (uint8_t) (T >> 8)};
            std::fwrite(hd, 1, 3, trace_f);
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < l.k_exp; ++i) {
                    const int16_t v = (int16_t) ri[(size_t) t * kPicks + i];
                    std::fwrite(&v, 2, 1, trace_f);
                }
        }
        if (mi == 0) {   // the profile (the CPU lane's experts: by the plan's order)
            uint32_t* pr = prof.data() + (size_t) l.il * g.n_exp;
            // STRATA_PREFILL_STANDIN: the counts keep the router's own picks (own; b holds the dispatched ones)
            std::vector<int> own(sa_rows > 0 ? (size_t) l.n_exp : 0, 0);
            for (int t = 0; t < T && sa_rows > 0; ++t)
                for (int i = 0; i < l.k_exp; ++i) {
                    const int e = pf_pre_h[(size_t) t * kPicks + i];
                    if (e >= 0 && e < l.n_exp) ++own[(size_t) e];
                }
            pf_chunks += sa_rows > 0;
            for (int e = 0; e < l.n_exp; ++e) {
                const int v = L0.vs_pin[e];
                int cnt = b[(size_t) v + 1] - b[(size_t) v];
                if (sa_rows > 0) {
                    if (v >= L0.n_slots) {   // (only picks off the card are ever replaced)
                        pf_picks += own[(size_t) e] - cnt;
                        if (own[(size_t) e] > 0 && cnt == 0) ++pf_saved;   // (never a queued one: its picks all went back)
                        if (own[(size_t) e] > 0 && v - L0.n_slots < n_queued && pf_need_h[e] == 0) ++pf_kept;
                    }
                    cnt = own[(size_t) e];
                }
                pr[e] += (uint32_t) cnt;
                if (cnt > 0) {   // (the expert cache learns from a chunked prompt as from windows: heat, and the CPU lane's hits)
                    l.heat[(size_t) e] += (float) cnt;
                    if (l.slot[(size_t) e] < 0) l.cpu_hits.push_back(e);
                }
            }
            st.experts += (int64_t) T * l.k_exp;
        }
        if (mi == 0 && wp.k == tail_k && !l.mtp) {   // (STRATA_PROMPT_TAIL: the last chunk's picks by rank; s is idle since the bounds' sync)
            std::vector<int> ri((size_t) T * kPicks);
            if (sa_rows > 0) {   // (the router's own picks, not the prompt stand-ins')
                std::memcpy(ri.data(), pf_pre_h, ri.size() * 4);
            } else {
                CK(cudaMemcpyAsync(ri.data(), c.ridx, ri.size() * 4, cudaMemcpyDeviceToHost, s));
                CK(cudaStreamSynchronize(s));
            }
            float* tn = tail_n.data() + (size_t) l.il * g.n_exp;
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < l.k_exp; ++i) {
                    const int e = ri[(size_t) t * kPicks + i];
                    if (e >= 0 && e < l.n_exp) tn[e] += i < 2 ? 2.0f : 1.0f;
                }
            tail_rows[(size_t) l.il] += T;
        }
        if (c.flow) {
            if (!flow_layer(d, c, L0, mi, wp.k, T, b, err)) return false;
            if (nm > 1) allreduce(c.acc, T * D, ab, mi, ++c.arb_seq, d.xcnt, s);
            hc_post_inplace(c.acc, c.h, c.f_post, c.f_comb, D, H, T, s);
            CK(cudaMemcpyAsync(c.pre, c.f_pre, (size_t) T * 8 * 4, cudaMemcpyDeviceToDevice, s));
            prof_mark(d, 3);
            return true;
        }
        // the streamed experts as their batches arrive (each batch's slots freed for the copies at once), the VRAM ones
        // in shares between them (the device works while the copies run)
        const int di = l.dev, P = Chunk::kParts;
        int nb = 0;
        for (size_t q = S.kp; q < S.b.size() && S.b[q].il == L0.il && S.b[q].k == wp.k; ++q) ++nb;
        int v_done = 0;
        for (int bi = 0; bi < nb; ++bi) {
            const Batch& bt = S.b[S.kp];
            const int half = (int) (S.kp % P);
            CK(cudaStreamWaitEvent(s, c.filled[half], 0));
            const int v0 = L0.n_slots + bt.j0;
            if (!run_set(d, c, l, c.ring + (size_t) half * (c.ring_n / P) * c.ring_stride, v0, c.ring_stride, c.bounds,
                         b.data(), v0, v0 + bt.n, T, err))
                return false;
            CK(cudaEventRecord(c.freed[half], s));
            ++S.kp;
            if (!copy_ahead(d, c, S, di, err)) return false;
            const int v_to = (int) ((int64_t) L0.n_slots * (bi + 1) / nb);
            if (!run_set(d, c, l, l.vram_base, 0, unit(l), c.bounds, b.data(), v_done, v_to, T, err)) return false;
            v_done = v_to;
        }
        if (!run_set(d, c, l, l.vram_base, 0, unit(l), c.bounds, b.data(), v_done, L0.n_slots, T, err)) return false;
        if (nm > 1) allreduce(c.acc, T * D, ab, mi, ++c.arb_seq, d.xcnt, s);
        hc_post_inplace(c.acc, c.h, c.f_post, c.f_comb, D, H, T, s);
        CK(cudaMemcpyAsync(c.pre, c.f_pre, (size_t) T * 8 * 4, cudaMemcpyDeviceToDevice, s));
        prof_mark(d, 3);
        return true;
    }

    // the CPU lane's experts of every layer, in index order, and each expert's virtual slot (before a chunk)
    void plan_streams() {
        for (Layer& l : L) {
            if (l.mtp || l.vs_pin == nullptr) continue;
            l.host_list.clear();
            // (DS4_CROSS_SWAP: an expert in a slot of ANOTHER layer's arena - slot index >= n_slots - is not in the arena the chunk path's
            // run_set reads for this layer: it is streamed from the file like a CPU-lane expert)
            for (int e = 0; e < l.n_exp; ++e)
                if (l.slot[(size_t) e] < 0 || l.slot[(size_t) e] >= l.n_slots) l.host_list.push_back(e);
            for (int m = 0; m < l.nm; ++m) {   // (a group's members: each its own copy)
                Layer& x = member(l, m);
                int j = 0;
                for (int e = 0; e < l.n_exp; ++e)
                    x.vs_pin[e] = l.slot[(size_t) e] >= 0 && l.slot[(size_t) e] < l.n_slots ? l.slot[(size_t) e] : l.n_slots + j++;
            }
        }
    }

    // a chunk's hand-off between groups: h | pre | topk | cand of a chunk of T rows
    Xfer chunk_xfer(uint8_t* host, Chunk& c, int T, bool put) const {
        const size_t nh = (size_t) T * g.hc * g.dim * 4, np = (size_t) T * 8 * 4, nk = (size_t) T * topk_stride() * 4,
                     nc = (size_t) T * cand_stride() * 4;
        void* dv[4] = {c.h, c.pre, c.topk, c.cand};
        uint8_t* hv[4] = {host, host + nh, host + nh + np, host + nh + np + nk};
        const size_t nb[4] = {nh, np, nk, nc};
        Xfer x;
        x.n = 4;
        for (int i = 0; i < 4; ++i) {
            x.src[i] = put ? (const void*) dv[i] : (const void*) hv[i];
            x.dst[i] = put ? (void*) hv[i] : dv[i];
            x.bytes[i] = nb[i];
        }
        return x;
    }

    // a run of chunks (start positions p0[k], sizes T[k], seqs seq[k]) on device di: its layers chunk after chunk, the
    // groups pipelined (a group takes chunk k + 1 while the next takes chunk k: the hand-offs and the sources' rows
    // two deep, each slot reused once its readers acknowledged it), the streamed experts' copies running ahead across
    // layers and chunks
    struct Run {
        std::vector<int64_t> p0;
        std::vector<int> T;
        std::vector<unsigned> seq;
        int64_t snap_pos = -1;   // feed_mark: the position whose state before it the layers keep (-1: none)
        // a long prompt's skip (forward_chunks): the cut at row cut_r of chunk cut_k - the chunks before it go through
        // the layers before `yoco`, that layer as layer_chunk's kv_only and none after it; chunk cut_k's rows before
        // cut_r the same, its rows from cut_r on and the chunks after it through every layer (yoco -1: no skip)
        int yoco = -1, cut_k = 0, cut_r = 0;
        bool runs(int k, int il) const { return yoco < 0 || k >= cut_k || il <= yoco; }
        bool kv_only(int k, int il) const { return yoco >= 0 && k < cut_k && il == yoco; }
        int r0(int k, int il) const { return yoco >= 0 && k == cut_k && il >= yoco ? cut_r : 0; }   // the first row
    };
    // layer L0 over chunk k per a long prompt's skip (Run): its kv_only, or its rows from Run::r0 on - the chunk's
    // buffers seen from that row (the yoco layer: its kv_only over the rows before it first)
    bool run_layer(Layer& L0, int mi, int64_t p0, int T, const WinPlan& wp, Streamer& S, std::string& err,
                   const Run& run, int k, int il) {
        if (run.kv_only(k, il)) return layer_chunk(L0, mi, p0, T, wp, S, err, true);
        const int r0 = run.r0(k, il);
        if (r0 <= 0) return layer_chunk(L0, mi, p0, T, wp, S, err);
        if (il == run.yoco) {
            WinPlan w0 = wp;
            w0.snap_t = -1;
            if (!layer_chunk(L0, mi, p0, r0, w0, S, err, true)) return false;
        }
        Chunk& c = *chunks[(size_t) member(L0, mi).dev];
        float* const h0 = c.h;
        float* const pre0 = c.pre;
        c.h += (size_t) r0 * g.hc * g.dim;
        c.pre += (size_t) r0 * 8;
        WinPlan w1 = wp;
        w1.snap_t = wp.snap_t >= r0 ? wp.snap_t - r0 : -1;
        const bool ok = layer_chunk(L0, mi, p0 + r0, T - r0, w1, S, err);
        c.h = h0;
        c.pre = pre0;
        return ok;
    }

    // layer-major (c.lm: a run of several chunks, device di every trunk layer, the flow set up by run_dev_chunks):
    // layer after layer, each through all the chunks in order - a chunk's state to host memory after each of its
    // layers and back before the next - so a layer's experts are read from the files once for the whole run (the
    // layer cache keeps what a chunk read for the chunks after it), where chunk after chunk reads them once a chunk
    bool run_dev_layers(int di, const Run& run, std::string& err) {
        Dev& d = devs[(size_t) di];
        Chunk& c = *chunks[(size_t) di];
        cudaSetDevice(d.id);
        cudaStream_t s = d.st;
        const int D = g.dim, H = g.hc, nk = (int) run.T.size();
        Streamer S;   // (none: the flow streams)
        const size_t hb = chunk_hand_bytes();
        // the Engram rows: (layer, chunk) after (layer, chunk) in the run's order, each read on a helper thread while
        // the one before runs (slot u % 2, once unit u - 2's copy of it is done)
        std::vector<std::pair<int, int>> egu;   // (Engram layer, chunk)
        for (int il : c.fl_layers)
            if (L[(size_t) il].eg >= 0)
                for (int k = 0; k < nk; ++k)
                    if (run.runs(k, il)) egu.push_back({L[(size_t) il].eg, k});
        const size_t eg_per = (size_t) (pk.eg_ngram - 1) * pk.eg_heads * (pk.eg_hd + pk.eg_hd / 32);
        auto read_eg = [this, &c, &run, &egu, eg_per](size_t u) {
            if (u >= 2) cudaEventSynchronize(c.eg_ev[u % 2]);
            const int li = egu[u].first, k = egu[u].second;
            engram_rows(run.p0[(size_t) k], run.T[(size_t) k], li, c.eg_host[u % 2] + (size_t) li * c.C * eg_per);
        };
        size_t eg_u = 0;
        std::future<void> eg_next;
        if (!egu.empty()) eg_next = std::async(std::launch::async, read_eg, (size_t) 0);
        for (size_t li = 0; li < c.fl_layers.size(); ++li) {
            const int il = c.fl_layers[li];
            Layer& L0 = L[(size_t) il];
            const bool last_l = li + 1 == c.fl_layers.size();
            for (int k = 0; k < nk; ++k) {
                if (!run.runs(k, il)) continue;   // (a skipped early chunk: nothing after the yoco layer)
                if (halt_now()) return halt_end(di, err);   // (a Stop: one GPU, this one)
                const int64_t p0 = run.p0[(size_t) k];
                const int T = run.T[(size_t) k], slot = k % 2;
                const bool last_k = k + 1 == nk;
                WinPlan wp;
                wp.par = true;
                wp.async = true;
                wp.win = run.seq[(size_t) k];
                wp.k = k;
                wp.snap_t = run.snap_pos >= p0 && run.snap_pos < p0 + T ? (int) (run.snap_pos - p0) : -1;
                if (L0.eg >= 0) {   // this unit's rows ready, the next one's on their way
                    const double te = now_ms();
                    eg_next.get();
                    st.engram_ms += now_ms() - te;
                    wp.eg_slot = (int) (eg_u % 2);
                    if (++eg_u < egu.size()) eg_next = std::async(std::launch::async, read_eg, eg_u);
                }
                if (li == 0) {   // the chunk's input: its embedding rows
                    if (k >= 2) CK(cudaEventSynchronize(c.emb_ev[slot]));
                    for (int t = 0; t < T; ++t)
                        std::memcpy(c.emb_host[slot] + (size_t) t * D, emb_row(p0 + t, toks[(size_t) (p0 + t)]),
                                    (size_t) D * 2);
                    CK(cudaMemcpyAsync(c.emb, c.emb_host[slot], (size_t) T * D * 2, cudaMemcpyHostToDevice, s));
                    CK(cudaEventRecord(c.emb_ev[slot], s));
                    embed(c.emb, T, c.h, D, H, s);
                    if (ds4_dbg("DS4_DBG_EMB")) {
                        ds4_metal_flush();
                        float *hp = c.h;
                        float hh[4] = {0,0,0,0};
                        cudaMemcpy(hh, hp, sizeof(hh), cudaMemcpyDeviceToHost);
                        std::fprintf(stderr, "DBG at embed site %d: h[0..3] = %g %g %g %g\n", __LINE__, hh[0], hh[1], hh[2], hh[3]);
                    }
                    init_pre(c.pre, T, s);
                } else {   // or its state after the layer before
                    const Xfer x = chunk_xfer(c.lm_state + (size_t) k * hb, c, T, false);
                    for (int i = 0; i < x.n; ++i)
                        CK(cudaMemcpyAsync(x.dst[i], x.src[i], x.bytes[i], cudaMemcpyHostToDevice, s));
                }
                if (last_k && g.n_mtp > 0) {   // the drafter's taps: the last chunk's last rows
                    const auto it = std::find(g.d_targets.begin(), g.d_targets.end(), il);
                    if (it != g.d_targets.end()) {
                        const size_t j = (size_t) (it - g.d_targets.begin()), nt = g.d_targets.size();
                        const int nr = std::min(T, tap_cap);
                        hc_mean(c.h + (size_t) (T - nr) * H * D, nr, H, D, d.tap, D, s);
                        CK(cudaStreamWaitEvent(s, ev_seed, 0));
                        CK(cudaMemcpy2DAsync(h_taps + j * D, nt * D * 4, d.tap, (size_t) D * 4, (size_t) D * 4,
                                             (size_t) nr, cudaMemcpyDeviceToHost, s));
                    }
                }
                const bool kvo = run.kv_only(k, il);
                if (!run_layer(L0, 0, p0, T, wp, S, err, run, k, il)) return false;
                prog_rows.fetch_add(T, std::memory_order_relaxed);
                if (dump_l != nullptr) dump_layer(d, c.h, il, p0, T);
                if (kvo) continue;   // (no layer after it reads this chunk's state)
                if (!last_l) {   // the chunk's state kept for the next layer
                    const Xfer x = chunk_xfer(c.lm_state + (size_t) k * hb, c, T, true);
                    for (int i = 0; i < x.n; ++i)
                        CK(cudaMemcpyAsync(x.dst[i], x.src[i], x.bytes[i], cudaMemcpyDeviceToHost, s));
                    continue;
                }
                // through every layer: the chunk's end, and the logits
                if (logits_all) {   // every row's logits (tests): the head over the chunk's rows, 16 at a time
                    const size_t base = (size_t) (p0 - run.p0[0]) * g.vocab;
                    for (int r0 = 0; r0 < T; r0 += kWin) {
                        const int nr = std::min(kWin, T - r0);
                        hc_pre_norm(c.h + (size_t) r0 * H * D, c.pre + (size_t) r0 * 8, d.norm_w, D, H, nr, g.eps, d.x, s);
                        if (!head_share(d, d.mi, d.x, nr, err)) return false;
                        CK(cudaMemcpyAsync(chunk_logits.data() + base + (size_t) r0 * g.vocab, d.logits,
                                           (size_t) nr * g.vocab * 4, cudaMemcpyDeviceToHost, s));
                        CK(cudaStreamSynchronize(s));
                    }
                } else if (last_k && n_logits > 0) {   // (the last rows' logits, into the window path's buffers)
                    const int t0 = T - n_logits;
                    hc_pre_norm(c.h + (size_t) t0 * H * D, c.pre + (size_t) t0 * 8, d.norm_w, D, H, n_logits, g.eps, d.x, s);
                    if (!head_share(d, d.mi, d.x, n_logits, err)) return false;
                }
            }
        }
        return true;
    }
    bool run_dev_chunks(int di, const Run& run, std::string& err) {
        Dev& d = devs[(size_t) di];
        Chunk& c = *chunks[(size_t) di];
        cudaSetDevice(d.id);
        cudaStream_t s = d.st;
        const int D = g.dim, H = g.hc, nk = (int) run.T.size();
        Streamer S;
        const int B = std::max(1, c.ring_n / Chunk::kParts);
        if (c.flow) {   // (the flow decides its streams as the layers route; nothing planned here)
            CK(cudaStreamSynchronize(s));
            CK(cudaStreamSynchronize(c.cs));
            c.items.clear();
            c.base = c.n_read = c.n_dma = c.n_comp = 0;
            c.n_file = 0;
            std::fill(c.stage_item.begin(), c.stage_item.end(), -1);
            c.fl_layers.clear();
            for (int il = 0; il < g.nl; ++il)   // (a group's layers: on each member)
                for (int m = 0; m < L[(size_t) il].nm; ++m)
                    if (member(L[(size_t) il], m).dev == di) c.fl_layers.push_back(il);
            c.fl_T = run.T;
            c.fl_yoco = run.yoco;
            c.fl_cut_k = run.cut_k;
            c.fl_cut_r = run.cut_r;
            c.spec_k = c.spec_il = -1;
            c.wait_ms = 0;
            c.it_file = c.it_ram = c.it_spec = c.it_spec_unused = c.it_lc = 0;
            c.lc_il = -1;
            c.lc_used = 0;
            c.lc_first = c.lc_chk = 0;
            c.io_d0 = c.io->direct_bytes();
            c.io_b0 = c.io->buffered_bytes();
            c.io_busy0 = c.io->busy_ms();
            if (!c.fl_layers.empty()) {
                flow_spec(c, 0, c.fl_layers[0], run.T[0]);
                if (!flow_pump(c, err)) return false;
            }
            if (c.lm) return run_dev_layers(di, run, err);
        }
        for (int k = 0; k < nk && !c.flow; ++k)
            for (int il = 0; il < g.nl; ++il) {
                if (!run.runs(k, il) || run.kv_only(k, il)) continue;   // (a long prompt's skip: no experts there)
                const Layer& L0 = L[(size_t) il];
                bool here = false;
                for (int m = 0; m < L0.nm; ++m) here = here || member(L0, m).dev == di;
                if (!here) continue;
                for (int j0 = 0; j0 < (int) L0.host_list.size(); j0 += B)
                    S.b.push_back({k, il, j0, std::min(B, (int) L0.host_list.size() - j0)});
            }
        if (!S.b.empty() && c.ring == nullptr) {
            err = "no slots to stream experts into on CUDA" + std::to_string(d.id);
            return false;
        }
        std::atomic<bool> ra_stop{false};
        std::thread ra;
        if (file_experts && !S.b.empty()) ra = std::thread([this, &S, di, &ra_stop] { read_ahead(S, di, ra_stop); });
        struct Join {   // (every way out of the run: the read-ahead ends before S does)
            std::atomic<bool>& stop;
            std::thread& th;
            ~Join() {
                stop.store(true);
                if (th.joinable()) th.join();
            }
        } ra_join{ra_stop, ra};
        if (!copy_ahead(d, c, S, di, err)) return false;
        // this device's Engram layers: chunk k's rows read on a helper thread while chunk k - 1 runs (slot k % 2, once
        // chunk k - 2's copy of it is done)
        std::vector<int> egs;
        for (const Layer& l0 : L)
            for (int m = 0; m < l0.nm; ++m)
                if (member(l0, m).dev == di && !l0.mtp && l0.eg >= 0) egs.push_back(l0.eg);
        const size_t eg_per = (size_t) (pk.eg_ngram - 1) * pk.eg_heads * (pk.eg_hd + pk.eg_hd / 32);
        auto read_eg = [this, &c, &run, &egs, eg_per](int k) {
            if (k >= 2) cudaEventSynchronize(c.eg_ev[k % 2]);
            for (int li : egs)
                engram_rows(run.p0[(size_t) k], run.T[(size_t) k], li, c.eg_host[k % 2] + (size_t) li * c.C * eg_per);
        };
        std::future<void> eg_next;
        if (!egs.empty()) eg_next = std::async(std::launch::async, read_eg, 0);
        for (int k = 0; k < nk; ++k) {
            if (!chunk_go(k)) return halt_end(di, err);   // (a Stop: the chunks every device reaches are done)
            const int64_t p0 = run.p0[(size_t) k];
            const int T = run.T[(size_t) k], slot = k % 2;
            const bool last_k = k + 1 == nk;
            if (!egs.empty()) {   // chunk k's rows ready, chunk k + 1's on their way
                const double te = now_ms();
                eg_next.get();
                if (d.mi == 0) st.engram_ms += now_ms() - te;
                if (k + 1 < nk) eg_next = std::async(std::launch::async, read_eg, k + 1);
            }
            WinPlan wp;
            wp.par = true;
            wp.async = true;
            wp.win = run.seq[(size_t) k];
            wp.k = k;
            wp.snap_t = run.snap_pos >= p0 && run.snap_pos < p0 + T ? (int) (run.snap_pos - p0) : -1;
            bool started = false;
            std::vector<char> got(srcs.size(), 0);
            for (int il = 0; il < g.nl && run.runs(k, il); ++il) {
                if (halt_now()) return halt_end(di, err);   // (one GPU: after the layer it is on)
                Layer& L0 = L[(size_t) il];
                int mi = -1;
                for (int m = 0; m < L0.nm; ++m)
                    if (member(L0, m).dev == di) mi = m;
                if (mi < 0) continue;
                if (!started) {   // the chunk's input: its embedding rows, or the previous group's hand-off
                    started = true;
                    if (il == 0) {
                        if (k >= 2) CK(cudaEventSynchronize(c.emb_ev[slot]));
                        for (int t = 0; t < T; ++t)
                            std::memcpy(c.emb_host[slot] + (size_t) t * D, emb_row(p0 + t, toks[(size_t) (p0 + t)]),
                                        (size_t) D * 2);
                        CK(cudaMemcpyAsync(c.emb, c.emb_host[slot], (size_t) T * D * 2, cudaMemcpyHostToDevice, s));
                        CK(cudaEventRecord(c.emb_ev[slot], s));
                        embed(c.emb, T, c.h, D, H, s);
                        if (ds4_dbg("DS4_DBG_EMB")) {
                            ds4_metal_flush();
                            float *hp = c.h;
                            float hh[4] = {0,0,0,0};
                            cudaMemcpy(hh, hp, sizeof(hh), cudaMemcpyDeviceToHost);
                            std::fprintf(stderr, "DBG at embed site %d: h[0..3] = %g %g %g %g\n", __LINE__, hh[0], hh[1], hh[2], hh[3]);
                        }
                        init_pre(c.pre, T, s);
                    } else {
                        Chunk& a = *chunks[(size_t) L[(size_t) il - 1].dev];
                        xfer_get(chunk_xfer(a.hand[slot], c, T, false), a.hand_flag[slot], wp.win, s);
                        set_flag(a.hand_ack + ((size_t) slot * 8 + mi) * 32, wp.win, s);
                    }
                }
                for (int sidx : {L0.src, L0.ix_src ? L0.ik_src : -1}) {
                    if (sidx < 0 || got[(size_t) sidx]) continue;
                    got[(size_t) sidx] = 1;
                    Src& sr = srcs[(size_t) sidx];
                    if (L[(size_t) sr.layer].grp == L0.grp) continue;
                    const int64_t g_first = p0 / sr.ratio;
                    const int ng = (int) std::max<int64_t>(0, (p0 + T) / sr.ratio - g_first);
                    Xfer x;
                    if (ng > 0 && sr.ckv[(size_t) di] != nullptr) {
                        x.src[x.n] = sr.stage(slot);
                        x.dst[x.n] = sr.ckv[(size_t) di] + (size_t) g_first * ckv_rb();
                        x.bytes[x.n++] = (size_t) ng * ckv_rb();
                    }
                    if (ng > 0 && sr.ik[(size_t) di] != nullptr) {
                        x.src[x.n] = sr.stage(slot) + x_cap() * ckv_rb();
                        x.dst[x.n] = sr.ik[(size_t) di] + (size_t) g_first * ik_rb();
                        x.bytes[x.n++] = (size_t) ng * ik_rb();
                    }
                    if (x.n > 0) xfer_get(x, sr.flag(slot), wp.win, s);
                    set_flag(sr.x_ack + ((size_t) slot * devs.size() + di) * 32, wp.win, s);   // (taken, or none)
                }
                if (last_k && mi == 0 && g.n_mtp > 0) {   // the drafter's taps: the last chunk's last rows
                    const auto it = std::find(g.d_targets.begin(), g.d_targets.end(), il);
                    if (it != g.d_targets.end()) {
                        const size_t j = (size_t) (it - g.d_targets.begin()), nt = g.d_targets.size();
                        const int nr = std::min(T, tap_cap);
                        hc_mean(c.h + (size_t) (T - nr) * H * D, nr, H, D, d.tap, D, s);
                        CK(cudaStreamWaitEvent(s, ev_seed, 0));
                        CK(cudaMemcpy2DAsync(h_taps + j * D, nt * D * 4, d.tap, (size_t) D * 4, (size_t) D * 4,
                                             (size_t) nr, cudaMemcpyDeviceToHost, s));
                    }
                }
                if (!run_layer(L0, mi, p0, T, wp, S, err, run, k, il)) return false;
                if (mi == 0) prog_rows.fetch_add(T, std::memory_order_relaxed);
                if (dump_l != nullptr && mi == 0) dump_layer(d, c.h, il, p0, T);
                const bool last = il + 1 == g.nl || L[(size_t) il + 1].grp != L0.grp;
                if (last && mi == 0 && il + 1 < g.nl) {   // the hand-off, once the next group took the chunk before last
                    const int nnext = L[(size_t) il + 1].nm;
                    if (k >= 2) wait_flags(c.hand_ack + (size_t) slot * 8 * 32, nnext, 32, wp.win - 2, s);
                    xfer_put(chunk_xfer(c.hand[slot], c, T, true), c.hand_flag[slot], wp.win, d.xcnt, s);
                }
            }
            if (d.grp == devs[(size_t) head_dev].grp) {   // the head group: each member its share of the logits
                if (logits_all) {   // every row's logits (tests): the head over the chunk's rows, 16 at a time
                    const size_t base = (size_t) (p0 - run.p0[0]) * g.vocab;
                    for (int r0 = 0; r0 < T; r0 += kWin) {
                        const int nr = std::min(kWin, T - r0);
                        hc_pre_norm(c.h + (size_t) r0 * H * D, c.pre + (size_t) r0 * 8, d.norm_w, D, H, nr, g.eps, d.x, s);
                        if (!head_share(d, d.mi, d.x, nr, err)) return false;
                        if (di != head_dev) continue;
                        CK(cudaMemcpyAsync(chunk_logits.data() + base + (size_t) r0 * g.vocab, d.logits,
                                           (size_t) nr * g.vocab * 4, cudaMemcpyDeviceToHost, s));
                        CK(cudaStreamSynchronize(s));
                    }
                } else if (last_k && n_logits > 0) {   // (the last rows' logits, into the window path's buffers)
                    const int t0 = T - n_logits;
                    hc_pre_norm(c.h + (size_t) t0 * H * D, c.pre + (size_t) t0 * 8, d.norm_w, D, H, n_logits, g.eps, d.x, s);
                    if (!head_share(d, d.mi, d.x, n_logits, err)) return false;
                }
            }
        }
        return true;
    }

    // ---- a prompt's path: the flow or windows of 16
    // this PC's speeds for pick_path (every device on the flow, the experts in place): the DMA from pinned staging to a
    // GPU; the readers copying RAM into staging; the disk read by them (experts not in RAM); the CPU lane on experts in
    // RAM and on ones it reads from the disk first - each timed once, a few experts' worth (DS4_PATH_PICK=0: always the
    // flow, as before)
    void calibrate_paths() {
        if (chunk <= 0 || chunk_min != kFlowChunkMin || std::getenv("DS4_CHUNK_MIN") != nullptr) return;
        if (const char* v = std::getenv("DS4_PATH_PICK"))
            if (std::atoi(v) == 0) return;
        int di = -1;
        for (size_t i = 0; i < chunks.size() && di < 0; ++i)
            if (chunks[i] != nullptr && chunks[i]->flow && chunks[i]->S >= 2) di = (int) i;
        if (di < 0) return;
        Chunk& c = *chunks[(size_t) di];
        Dev& d = devs[(size_t) di];
        cudaSetDevice(d.id);
        const double t0 = now_ms();
        // the DMA: staging -> the ring (once to warm up, once timed)
        const size_t nb = std::min({(size_t) 256 << 20, (size_t) c.S * c.stage_stride, (size_t) c.ring_n * c.ring_stride});
        double ms = 0;
        for (int rep = 0; rep < 2; ++rep) {
            const double a = now_ms();
            if (cudaMemcpyAsync(c.ring, c.stage, nb, cudaMemcpyHostToDevice, c.cs) != cudaSuccess ||
                cudaStreamSynchronize(c.cs) != cudaSuccess) {
                cudaGetLastError();
                return;
            }
            ms = now_ms() - a;
        }
        pm.dma = (double) nb / std::max(1e-3, ms / 1000.0);
        // the readers: RAM -> staging (a buffer of its own, touched first), in as many jobs as they are
        auto run_jobs = [&](std::vector<IoQueue::Job>& jobs, std::atomic<int>& left) {
            const double a = now_ms();
            left.store((int) jobs.size());
            c.io->push(jobs.data(), (int) jobs.size());
            while (left.load(std::memory_order_acquire) != 0) c.io->wait_any(500);
            return now_ms() - a;
        };
        {
            const size_t part = std::min(nb, (size_t) 64 << 20) / 8 / 4096 * 4096;
            std::vector<uint8_t> src(part * 8, 1);
            std::vector<IoQueue::Job> jobs(8);
            std::atomic<int> left{0};
            std::atomic<bool> bad{false};
            for (int i = 0; i < 8; ++i) {
                jobs[(size_t) i].mem = src.data() + (size_t) i * part;
                jobs[(size_t) i].dst = c.stage + (size_t) i * part;
                jobs[(size_t) i].len = part;
                jobs[(size_t) i].left = &left;
                jobs[(size_t) i].bad = &bad;
            }
            run_jobs(jobs, left);
            const double t1 = run_jobs(jobs, left), t2 = run_jobs(jobs, left);
            pm.copy = (double) (part * 8) / std::max(1e-3, std::min(t1, t2) / 1000.0);
        }
        // experts not in RAM (none of their sampled pages resident), of the trunk layer with the most CPU-lane ones:
        // up to min(8, staging slots) read by the readers as the flow reads them, then 8 others through the CPU lane
        // three times (from the disk, then in RAM: the faster of two)
        int best = -1, most = 0;
        for (int il = 0; il < g.nl; ++il) {
            int n = 0;
            for (int e = 0; e < L[(size_t) il].n_exp; ++e) n += L[(size_t) il].slot[(size_t) e] < 0;
            if (n > most) most = n, best = il;
        }
        if (best < 0) return;
        const Layer& l = L[(size_t) best];
        std::vector<int> cold;
        const int n_read = std::min(8, c.S), n_cpu = 8;
        for (int e = 0; e < l.n_exp && (int) cold.size() < n_read + n_cpu; ++e) {
            if (l.slot[(size_t) e] >= 0 || (!l.ram.empty() && l.ram[(size_t) e] >= 0)) continue;
            bool res = false;
            for (int r = 0; r < 3; ++r) res = res || os::resident_sampled(mx_mat(l, e, r), mx_part_bytes(l, r), 4);
            if (!res) cold.push_back(e);
        }
        if ((int) cold.size() >= n_read + n_cpu) {
            std::vector<IoQueue::Job> jobs;
            std::atomic<int> left{0};
            std::atomic<bool> bad{false};
            for (int i = 0; i < n_read; ++i) {
                uint8_t* sb = c.stage + (size_t) i * c.stage_stride;
                for (int r = 0; r < 3; ++r) {
                    IoQueue::Job j;
                    const os::fd_t pf = pk.pfds.empty() ? os::kBadFd : pk.pfds[(size_t) l.mx_file[r]];
                    j.fd = pf != os::kBadFd ? pf : pk.fds[(size_t) l.mx_file[r]];
                    j.dfd = pk.dfds.empty() ? os::kBadFd : pk.dfds[(size_t) l.mx_file[r]];
                    j.off = l.mx_off[r] + (uint64_t) cold[(size_t) i] * l.mx_stride[r];
                    j.len = mx_part_bytes(l, r);
                    j.dst = sb;
                    j.left = &left;
                    j.bad = &bad;
                    j.map = pk.at(l.mx_file[r], j.off);
                    jobs.push_back(j);
                    sb += flow_region(r);
                }
            }
            const double rd = run_jobs(jobs, left);
            if (!bad.load()) pm.disk = (double) n_read * (double) l.blob / std::max(1e-3, rd / 1000.0);
        }
        {   // the CPU lane: entries of one token (as most of a window's are), from the disk (if any were cold), then RAM
            const size_t first = (int) cold.size() >= n_read + n_cpu ? (size_t) n_read : 0;
            std::vector<Ent> ents;
            for (int i = 0; i < n_cpu; ++i) {
                Ent en;
                en.e = first + (size_t) i < cold.size() ? cold[first + (size_t) i] : -1;
                if (en.e < 0)   // (no cold ones: the first CPU-lane experts, wherever they are)
                    for (int e = 0, k = 0; e < l.n_exp && en.e < 0; ++e)
                        if (l.slot[(size_t) e] < 0 && k++ == i) en.e = e;
                if (en.e < 0) break;
                en.n = 1;
                en.slot0 = i;
                en.tok[0] = 0;
                ents.push_back(en);
            }
            if (ents.empty()) return;
            std::vector<float> x((size_t) g.dim);
            for (size_t i = 0; i < x.size(); ++i) x[i] = 0.02f * std::sin(0.37f * (float) i);
            const double bytes = (double) ents.size() * (double) l.blob;
            double a = now_ms();
            cpu_experts(l, x.data(), ents, (size_t) g.dim);
            const double t_first = now_ms() - a;
            double t_warm = 1e30;
            for (int rep = 0; rep < 2; ++rep) {
                a = now_ms();
                cpu_experts(l, x.data(), ents, (size_t) g.dim);
                t_warm = std::min(t_warm, now_ms() - a);
            }
            pm.cpu = bytes / std::max(1e-3, t_warm / 1000.0);
            if (first > 0 || (int) cold.size() >= n_cpu) pm.cpu_cold = bytes / std::max(1e-3, t_first / 1000.0);
        }
        pm.on = pm.dma > 0 && pm.copy > 0 && pm.cpu > 0;
        if (o.verbose) {
            char dk[32] = "not measured", cc[32] = "not measured";
            if (pm.disk > 0) std::snprintf(dk, sizeof dk, "%.2f GB/s", pm.disk / 1e9);
            if (pm.cpu_cold > 0) std::snprintf(cc, sizeof cc, "%.2f GB/s", pm.cpu_cold / 1e9);
            std::fprintf(stderr,
                         "ds4: prompts through the flow or windows by this PC's speeds: DMA %.1f GB/s, RAM to staging "
                         "%.1f GB/s, the disk %s; the CPU lane %.1f GB/s in RAM, %s from the disk (%.0f ms)\n",
                         pm.dma / 1e9, pm.copy / 1e9, dk, pm.cpu / 1e9, cc, now_ms() - t0);
        }
    }
    // layer l's CPU-lane experts (VRAM holds the rest) and the chance a token picks a given one of them: the profile's
    // share of the layer's picks they took, spread evenly over them, times pm.m (what the flow's runs found)
    double pm_rate(const Layer& l, int& n_cold) const {
        const uint32_t* pr = prof.data() + (size_t) l.il * g.n_exp;
        double sum = 0, cold = 0;
        n_cold = 0;
        for (int e = 0; e < l.n_exp; ++e) {
            sum += pr[e];
            if (l.slot[(size_t) e] < 0) cold += pr[e], ++n_cold;
        }
        if (n_cold == 0) return 0.0;
        const double share = sum > 0 && cold > 0 ? cold / sum : (double) n_cold / l.n_exp;
        return pm.m * (double) l.k_exp * share / n_cold;
    }
    // the CPU-lane experts n tokens pick in the trunk's layers, expected (each layer's n_cold (1 - e^(-rate n)))
    double pm_picks(int n) const {
        double d = 0;
        for (int il = 0; il < g.nl; ++il) {
            int nc = 0;
            const double a = pm_rate(L[(size_t) il], nc);
            d += nc * (1.0 - std::exp(-a * n));
        }
        return d;
    }
    // a run of one chunk of n tokens on the flow picked `picked` CPU-lane experts: pm.m to what makes the expectation
    // that (bisection over its log; a running mean of the log)
    void pm_learn(int n, double picked) {
        if (!pm.on || n < 2 || picked < 1) return;
        const double m0 = pm.m;
        double lo = std::log(1e-3), hi = std::log(1e3);
        for (int it = 0; it < 40; ++it) {
            pm.m = std::exp(0.5 * (lo + hi));
            (pm_picks(n) < picked ? lo : hi) = 0.5 * (lo + hi);
        }
        const double obs = 0.5 * (lo + hi);
        pm.m = std::exp(pm.n_m == 0 ? obs : 0.7 * std::log(m0) + 0.3 * obs);
        ++pm.n_m;
    }
    // a prompt of n tokens that the flow could take (n >= chunk_min): true the flow, false windows of 16 - each path's
    // time predicted from the bytes of CPU-lane experts it would move (the flow: each picked one once, n_cold (1 -
    // e^(-rate n)) a layer, pm_rate) or compute (windows: each window's own picks), those in RAM (each layer's share:
    // sampled pages of up to 32 of its CPU-lane experts, mincore / QueryWorkingSetEx; the RAM tier's) and those not at
    // this PC's speeds - the flow's times what it really took against its predictions so far for prompts of that size
    // (pm_k), windows' once some ran what a window took times the windows; the flow unless windows are predicted
    // faster (by half, with less than kPickRes in RAM); said with --verbose
    // The choice is made from the prompt's length alone (pick_flow_min): the same prompt takes the same path - and so
    // gives the same bits, the two paths round differently - in every session and on every restart.  The timing prediction below
    // (DS4_PICK=adaptive) used measured speeds and sampled page residency, so it flipped between runs: r9700, one 16-token feed
    // through the flow in one run, another feed in the next, three different logits checksums in six runs.  Measured on 4 and 1 R9700
    // (first prompt of a run, windows against the flow, ms): 28 tokens 594 / 4966 (4 cards), 1094 / 5588 (1 card); 100: 1164 / 5375,
    // 3279 / 7299; 300: 2831 / 5874, 9018 / 9803; 600: 5304 / 6808, 16969 / 11327; 1500: 13325 / 8012, 41547 / 18187 - the flow pays a
    // fixed ~5 s the first time (its buffers and GEMM libraries), then wins from about 400 tokens up.
    // The length from which the flow is taken: one number for every box (ds4_pick_rule.hpp says why 96), DS4_PICK_MIN=N overrides.
    int pick_flow_min() {
        if (pick_min_ > 0) return pick_min_;
        pick_min_ = prompt_flow_min(std::getenv("DS4_PICK_MIN"));
        std::fprintf(stderr, "ds4: prompt path: the chunked pass from %d tokens, windows of 16 below\n", pick_min_);
        return pick_min_;
    }
    int pick_min_ = 0;
    bool pick_path(int n) {
        static const bool adaptive = [] {
            const char* e = std::getenv("DS4_PICK");
            return e != nullptr && std::strcmp(e, "adaptive") == 0;
        }();
        pm.last = -1;
        if (!adaptive) return n >= pick_flow_min();
        if (!pm.on || n >= kPickMax) return true;
        double f_res = 0, f_cold = 0, w = 0;
        const int nw = n / kWin, rem = n % kWin;
        for (int il = 0; il < g.nl; ++il) {
            const Layer& l = L[(size_t) il];
            int nc = 0;
            const double a = pm_rate(l, nc);
            if (nc == 0) continue;
            int sampled = 0, res = 0, seen = 0;
            const int step = std::max(1, nc / 32);
            for (int e = 0; e < l.n_exp; ++e) {
                if (l.slot[(size_t) e] >= 0 || seen++ % step != 0) continue;
                bool r = !l.ram.empty() && l.ram[(size_t) e] >= 0;
                if (!r) {
                    r = true;
                    for (int p = 0; p < 3 && r; ++p) r = os::resident_sampled(mx_mat(l, e, p), mx_part_bytes(l, p), 2);
                }
                ++sampled;
                res += r;
            }
            const double share = sampled > 0 ? (double) res / sampled : 0.0, b = (double) l.blob;
            auto u = [&](int t) { return nc * (1.0 - std::exp(-a * t)); };
            f_res += share * u(n) * b;
            f_cold += (1.0 - share) * u(n) * b;
            w += ((double) nw * u(kWin) + (rem > 0 ? u(rem) : 0.0)) * b;
        }
        const double r_fr = std::min(pm.copy, pm.dma), r_fc = pm.disk > 0 ? std::min(pm.disk, pm.dma) : r_fr;
        const double r_wc = pm.cpu_cold > 0 ? pm.cpu_cold : 1.0 / (1.0 / r_fc + 1.0 / pm.cpu);
        const double t_flow = f_res / r_fr + f_cold / r_fc;
        const double t_win = std::max(0.0, w - f_cold) / pm.cpu + f_cold / r_wc;
        const int cls = pm_cls(n), n_win = (n + kWin - 1) / kWin;
        // (windows: once some ran, what a window took on average times the windows the prompt needs - each pays the
        // fixed costs of every layer on every GPU again, which a pass of the flow pays once)
        const double pf = pm_k(cls) * t_flow, pw = pm.win_n > 0 ? pm.win_s * n_win : t_win;
        // (the flow unless windows are predicted faster - in half its time at least, unless kPickRes of the CPU-lane
        // experts' bytes are in RAM: the flow wins on every PC whose experts come from an SSD, where a wrong pick would
        // cost the most; windows win where they are all in RAM)
        const double res_share = f_res / std::max(1.0, f_res + f_cold);
        const bool flow = !(pw < pf && (res_share >= kPickRes || 2.0 * pw <= pf));
        pm.last = flow ? 1 : 0;
        pm.last_cls = cls;
        pm.last_nw = n_win;
        pm.last_pred = flow ? t_flow : t_win;
        if (o.verbose)
            std::fprintf(stderr,
                         "ds4: a prompt of %d tokens through %s: predicted %.2f s, %s %.2f s (%.0f%% of its CPU-lane "
                         "experts' %.1f GB in RAM)\n",
                         n, flow ? "the flow" : "windows", flow ? pf : pw, flow ? "windows" : "the flow", flow ? pw : pf,
                         100.0 * res_share, (f_res + f_cold) / 1e9);
        return flow;
    }
    // a prompt's size class for pm.k: 2-31, 32-127, 128-511, 512 tokens and more
    static int pm_cls(int n) { return n < 32 ? 0 : n < 128 ? 1 : n < 512 ? 2 : 3; }
    // the flow's time factor for size class c: its own, else its nearest class's, else 1 (never the windows': theirs
    // is mostly the fixed costs a window pays again and again)
    double pm_k(int c) const {
        for (int dc = 0; dc < 4; ++dc)
            for (int cc : {c - dc, c + dc})
                if (cc >= 0 && cc < 4 && pm.kn[0][cc] > 0) return pm.k[0][cc];
        return 1.0;
    }
    // n tokens through windows of 16, the last one's logits_rows rows of logits
    bool feed_windows(const int* tokens, int n, int logits_rows, std::string& err) {
        logits_all = false;
        for (int a = 0; a < n; a += kWin) {
            const int T = std::min(kWin, n - a);
            if (!forward(tokens + a, T, a + T == n ? logits_rows : 0, err)) return false;
        }
        return true;
    }
    // the picked path took ms: the flow's predictions for the prompt's size class scaled by what it really takes (taken
    // / predicted), windows' time a window - running means
    void path_done(double ms) {
        if (pm.last < 0 || pm.last_pred <= 0) return;
        if (pm.last == 0) {
            const double w = ms / 1000.0 / std::max(1, pm.last_nw);
            pm.win_s = pm.win_n == 0 ? w : 0.7 * pm.win_s + 0.3 * w;
            ++pm.win_n;
        } else {
            const double ratio = std::min(8.0, std::max(0.25, ms / 1000.0 / pm.last_pred));
            double& k = pm.k[0][pm.last_cls];
            int64_t& n = pm.kn[0][pm.last_cls];
            k = n == 0 ? ratio : 0.7 * k + 0.3 * ratio;
            ++n;
        }
        pm.last = -1;
    }
    // a run layer-major? - one device holding every layer on the flow, several chunks, and what the chunks after the
    // first would read from the files again more than the chunks' states moved to host memory and back at every layer
    // (DS4_LAYER_MAJOR=0: never); then its host memory: the chunks' states (pinned, else pageable) and the layer cache,
    // the largest layer's experts read from the files if RAM allows (ram_avail() less kRamMargin; DS4_LAYER_CACHE_MB
    // sets it) - at least one expert, or not layer-major
    bool lm_begin(const Run& run) {
        static const char* env = std::getenv("DS4_LAYER_MAJOR");
        if (devs.size() != 1 || run.T.size() < 2 || (env != nullptr && std::atoi(env) == 0)) return false;
        Chunk& c = *chunks[0];
        if (!c.flow) return false;
        size_t need = 0, n_exp = 0, blob_max = 0;
        double file_b = 0;
        for (int il = 0; il < g.nl; ++il) {
            const Layer& l = L[(size_t) il];
            size_t ne = 0;
            for (int e : l.host_list)
                if (l.ram.empty() || l.ram[(size_t) e] < 0) ++ne;
            const size_t stride = (l.blob + 63) & ~(size_t) 63;
            need = std::max(need, ne * stride);
            n_exp = std::max(n_exp, (size_t) l.n_exp);
            blob_max = std::max(blob_max, stride);
            file_b += (double) ne * (double) l.blob;
        }
        int64_t rows = 0;
        for (int T : run.T) rows += T;
        const size_t hb = chunk_hand_bytes(), state_b = run.T.size() * hb;
        const double moved = 2.0 * (double) rows * ((double) hb / (double) chunk) * (double) g.nl;
        if (need == 0 || (double) (run.T.size() - 1) * file_b <= moved) return false;
        size_t lc_bytes = need;
        if (const char* mb = std::getenv("DS4_LAYER_CACHE_MB")) lc_bytes = std::min(need, (size_t) std::atoll(mb) << 20);
        else {
            const uint64_t avail = ram_avail();
            if (avail != ~uint64_t{0})
                lc_bytes = std::min<uint64_t>(need, avail > kRamMargin + state_b ? avail - kRamMargin - state_b : 0);
        }
        if (lc_bytes < blob_max) return false;
        void* st_p = nullptr;
        c.lm_pinned = cudaHostAlloc(&st_p, state_b, cudaHostAllocPortable) == cudaSuccess;
        if (!c.lm_pinned) {
            cudaGetLastError();
            st_p = os::anon_alloc(state_b, -1, 1);
            if (st_p == nullptr) return false;
        }
        c.lc = (uint8_t*) os::anon_alloc(lc_bytes, -1, 1);
        if (c.lc == nullptr) {
            if (c.lm_pinned) cudaFreeHost(st_p);
            else os::anon_free(st_p, state_b);
            return false;
        }
        c.lm_state = (uint8_t*) st_p;
        c.lm_state_bytes = state_b;
        c.lc_bytes = lc_bytes;
        c.lc_of.assign(n_exp, -1);
        c.lc_writer.assign(n_exp, -1);
        c.lm = true;
        return true;
    }
    void lm_end() {
        for (size_t di = 0; di < chunks.size(); ++di) {
            Chunk& c = *chunks[di];
            if (!c.lm) continue;
            cudaSetDevice(devs[di].id);
            cudaStreamSynchronize(devs[di].st);   // (nothing of the run's still reads or writes them: the device's
            cudaStreamSynchronize(c.cs);          // copies done, every read the run issued done - a failed run's too)
            for (size_t i = c.base; i < c.n_read; ++i)
                while (fit(c, i).left.load(std::memory_order_acquire) != 0) c.io->wait_any(500);
            if (c.lm_pinned) cudaFreeHost(c.lm_state);
            else os::anon_free(c.lm_state, c.lm_state_bytes);
            os::anon_free(c.lc, c.lc_bytes);
            c.lm_state = c.lc = nullptr;
            c.lm_state_bytes = c.lc_bytes = 0;
            c.lm = c.lm_pinned = false;
        }
    }

    // the first layer of a long prompt's second half (forward_chunks' two passes), or -1: the first with compress ratio 1
    // (V4.1: 20), every one after it ratio 1 too and owning no compressed KV or index keys of its own (they read its),
    // every trunk layer on one GPU.  The settings' MAYA_DS4_PROMPT_SKIP (STRATA_DS4_PROMPT_SKIP; DS4_YOCO for tests):
    // 1 (the default) the skip, 2 DeepSeek's own serving's (the last 128 rows only: faster, the answers shift a
    // little), 0 off
    static int yoco_mode() {
        static const int m = [] {
            const char* v = std::getenv("DS4_YOCO");
            if (v == nullptr) v = std::getenv("STRATA_DS4_PROMPT_SKIP");
            return v != nullptr ? std::atoi(v) : 1;
        }();
        return m;
    }
    int yoco_layer() const {
        if (yoco_mode() == 0 || chunk <= 0 || g.nl < 2 || (int) g.ratios.size() < g.nl) return -1;
        int yl = -1;
        for (int il = 0; il < g.nl && yl < 0; ++il)
            if (g.ratios[(size_t) il] == 1) yl = il;
        if (yl <= 0 || !L[(size_t) yl].kv_src) return -1;
        for (int il = 0; il < g.nl; ++il) {
            const Layer& l = L[(size_t) il];
            if (l.nm != 1 || l.dev != L[0].dev) return -1;
            if (il > yl && (g.ratios[(size_t) il] != 1 || l.kv_src)) return -1;
        }
        return yl;
    }

    // n tokens at positions pos .. in chunks of equal size (at most `chunk`), pipelined over the groups; the logits of
    // the last min(logits_rows, 16) rows (logits_rows > 16: a run of one chunk, every row's into chunk_logits)
    bool forward_chunks(const int* tk, int n, int logits_rows, std::string& err, int snap_slot = -1) {
        if (n < 1) return true;
        prompt_passes.fetch_add(1, std::memory_order_acq_rel);   // (DS4_RING_INFLIGHT=auto: the window with it is not measured)
        flow_used.store(true);
        std::lock_guard<std::mutex> warm_lk(warm_mu);   // (the warm-up, if it is running, finishes first)
        if (lend_on) lend_reclaim();   // (DS4_LEND: the warm-up's end may have asked for a fill after the feed's reclaim: stopped before the pass writes the arena)
        tail_k = -1;   // (STRATA_PROMPT_TAIL: nothing of an earlier pass's tail is left)
        tail_tok = 0;
        tail_cold = tail_vram = tail_lent = 0;
        tail_rate.clear();
        if (pos + n > o.max_context) {
            err = "the context is full";
            return false;
        }
        for (int t = 0; t < n; ++t)
            if (tk[t] < 0 || tk[t] >= g.vocab) {
                err = "token " + std::to_string(tk[t]) + " out of range";
                return false;
            }
        // a long prompt's skip: the layers from yoco_layer() on (V4.1: 20-39) read the earlier positions only through
        // that layer's compressed KV and index keys, and each looks back one window (win - 1 positions) more than the
        // layer before - so they need their own work only on the last keep = (nl - yoco) (win - 1) + win rows for the
        // run's last rows and the rings the decode reads to be what the full work gives (up to the experts' summing
        // order).  The chunks stay as they are: the ones before the cut go through the layers before yoco and its
        // kv_only, the cut's chunk through those over all its rows and through the rest from the cut on (Run::r0, a
        // view of its buffers), the chunks after it through every layer - each layer's experts read as without the
        // skip.  One GPU (DS4_YOCO=1; 0: off); not with every row's logits (tests)
        const int yl = logits_rows > kWin ? -1 : yoco_layer();
        // (DS4_YOCO_KEEP=<rows>: fewer - DeepSeek's own serving replays the last 128 tokens through those layers
        //  (DeepInfer's "SWA bounded replay"), which shifts the answers a little; at least one window)
        static const int keep_env = std::getenv("DS4_YOCO_KEEP") ? std::atoi(std::getenv("DS4_YOCO_KEEP")) : 0;
        const int keep = yl <= 0 ? 0
                         : keep_env > 0 ? std::max(keep_env, g.win)
                         : yoco_mode() == 2 ? g.win : (g.nl - yl) * (g.win - 1) + g.win;
        const int a = yl > 0 && n - keep >= kYocoMin ? n - keep : 0;
        const int ce_use = chunk_eff > 0 ? std::min(chunk_eff, chunk) : chunk;   // (the learned-chunk search's candidate: any size up to the arena's)
        const int nc = (n + ce_use - 1) / ce_use, per = (n + nc - 1) / nc;
        if (ds4_dbg("DS4_DBG_CHUNK")) std::fprintf(stderr, "forward_chunks n %d nc %d per %d\n", n, nc, per);
        Run run;
        for (int x = 0; x < n; x += per) {
            run.p0.push_back(pos + x);
            run.T.push_back(std::min(per, n - x));
            run.seq.push_back(++win_seq);
        }
        if (a > 0) {
            run.yoco = yl;
            run.cut_k = a / per;
            run.cut_r = a - run.cut_k * per;
        }
        logits_all = logits_rows > kWin;
        if (logits_all) chunk_logits.resize((size_t) n * g.vocab);
        for (int t = 0; t < n; ++t) {
            toks.push_back(tk[t]);
            ctoks.push_back(ctok(pos + t, tk[t]));
        }
        plan_streams();
        if (snap_slot >= 0) {   // feed_mark: the state before the run's last row, kept by its layers on the way
            run.snap_pos = pos + n - 1;
            for (int il = 0; il < g.nl; ++il) {
                Layer& l = L[(size_t) il];
                Dev& d = devs[(size_t) l.dev];
                if (l.snap_win == nullptr && !dalloc(d, l.snap_win, (size_t) g.win * win_rb(), err)) return false;
                if (l.c_kv != nullptr && l.snap_kv == nullptr &&
                    (!dalloc(d, l.snap_kv, (size_t) l.ratio * g.hd, err) || !dalloc(d, l.snap_sc, (size_t) l.ratio * g.hd, err)))
                    return false;
            }
        }
        const int T_last = run.T.back();
        n_logits = logits_all ? 0 : std::min(logits_rows, T_last);
        pf_end = pos + n - n_logits;   // (STRATA_PREFILL_STANDIN: the rows whose logits are returned route exactly)
        const int64_t pf_gone0 = pf_saved;
        if (tail_on && snap_slot >= 0) {   // (STRATA_PROMPT_TAIL: the prompt's end - feed_mark's run: its last chunk's picks are counted)
            tail_n.assign((size_t) g.nl * g.n_exp, 0.0f);
            tail_rows.assign((size_t) g.nl, 0);
            tail_k = (int) run.T.size() - 1;
        }
        const double tl = now_ms();
        prof_chunk = prof_on;
        const bool lm = lm_begin(run);
        struct LmEnd {   // (every way out: its host memory freed once the device is done with it)
            Impl* p;
            bool on;
            ~LmEnd() {
                if (on) p->lm_end();
            }
        } lm_end_{this, lm};
        std::vector<std::string> errs(devs.size());
        halted = false;
        halt.store(false);
        {
            std::lock_guard<std::mutex> lk(halt_mu);
            halt_k = INT_MAX;
            halt_seen = -1;
        }
        bool halting = false;
        prog_rows.store(0, std::memory_order_relaxed);
        int64_t prog_all = 0, prog_said = 0;   // (the rows x layers the pass runs; the tokens' worth last reported)
        for (size_t k = 0; k < run.T.size(); ++k)
            for (int il = 0; il < g.nl; ++il)
                if (run.runs((int) k, il)) prog_all += run.T[k];
        for (size_t di = 0; di < devs.size(); ++di)
            workers[di]->submit([this, di, &run, &errs] {
                std::string e;
                if (!run_dev_chunks((int) di, run, e)) errs[di] = e.empty() ? "a device's thread failed" : e;
            });
        for (;;) {
            bool all = true;
            for (auto& w : workers) all = all && w->idle();
            if (!all && !halting && cancel && cancel()) {   // a Stop: the devices end the run early
                halting = true;
                std::lock_guard<std::mutex> lk(halt_mu);
                halt_k = halt_seen + 1;
                halt.store(true, std::memory_order_release);
            }
            // the prompt's progress: the share of the layer steps done, as tokens - and only when it moved: a report that repeats
            // the same count makes the reader's tokens-per-second sag until the next step lands
            if (progress && prog_all > 0) {
                const int64_t got = (int64_t) ((double) n * (double) prog_rows.load(std::memory_order_relaxed) / (double) prog_all);
                if (got > prog_said && got < n) {
                    prog_said = got;
                    progress(got);
                }
            }
            if (all) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        for (const std::string& e : errs)   // (a device's failure first: a Stop's early end is not one)
            if (!e.empty() && e != kHalted) {
                err = e;
                return false;
            }
        for (const std::string& e : errs)
            if (e == kHalted) {
                halted = true;
                err = "stopped while reading the prompt";
                return false;
            }
        st.layer_ms += now_ms() - tl;
        eg_stats();
        Dev& d = devs[(size_t) head_dev];
        cudaSetDevice(d.id);
        const double th = now_ms();
        CK(cudaStreamSynchronize(d.st));
        st.head_ms += now_ms() - th;
        if (prof_chunk) {   // DS4_PROF: the run's GPU time by stage, every device's summed
            for (Dev& dv : devs) {
                cudaSetDevice(dv.id);
                CK(cudaStreamSynchronize(dv.st));
            }
            cudaSetDevice(d.id);
            prof_collect();
            std::fprintf(stderr,
                         "ds4 prompt GPU time, %d tokens: attention %.0f ms, routing + shared expert %.0f ms, experts %.0f ms "
                         "(with the waits for streamed ones), between layers %.0f ms\n",
                         n, cprof_ms[1], cprof_ms[2], cprof_ms[3], cprof_ms[0]);
            {   // the finer table (ms, % of the sum)
                static const char* nm_[16] = {"between layers", "attn rest (q_b, wo_a/b, hc_post)", "shared expert", "experts (incl waits)",
                                              "engram", "attn mHC (mix/split/norm)", "attn projections", "compressor + indexer",
                                              "q_b + rope", "sparse attention", "ffn mHC + router + sort", "", "", "", "", ""};
                double sum = 0;
                for (double v : cprof_ms) sum += v;
                for (int i = 0; i < 11; ++i)
                    std::fprintf(stderr, "ds4 prof  %-34s %9.1f ms %5.1f%%\n", nm_[i], cprof_ms[i], sum > 0 ? 100.0 * cprof_ms[i] / sum : 0.0);
                struct Agg {
                    double ms = 0, flops = 0;
                    long calls = 0, rows = 0, experts = 0;
                };
                std::map<std::pair<int, int>, Agg> agg;   // (type, role 0 gate+up, 1 down)
                {
                    std::lock_guard<std::mutex> lk(prof_mu);
                    for (const EkMark& m : ek_marks) {
                        float a = 0, b = 0;
                        cudaSetDevice(m.dev);
                        cudaEventElapsedTime(&a, m.e0, m.e1);
                        cudaEventElapsedTime(&b, m.e1, m.e2);
                        Agg& x = agg[{m.tg, 0}];
                        x.ms += a;
                        x.flops += 2.0 * 2.0 * m.nrows * (double) g.dim * (double) m.ff;
                        x.calls++, x.rows += m.nrows, x.experts += m.nexp;
                        Agg& y = agg[{m.td, 1}];
                        y.ms += b;
                        y.flops += 2.0 * m.nrows * (double) g.dim * (double) m.ff;
                        y.calls++, y.rows += m.nrows, y.experts += m.nexp;
                        ek_pool[m.dev].push_back(m.e0);
                        ek_pool[m.dev].push_back(m.e1);
                        ek_pool[m.dev].push_back(m.e2);
                    }
                    ek_marks.clear();
                }
                double tot = 0;
                for (auto& kv : agg) tot += kv.second.ms;
                for (auto& kv : agg)
                    std::fprintf(stderr,
                                 "ds4 prof  expert kernels type %-8s %-7s %9.1f ms  calls %5ld  experts %6ld (%.1f us each, %.1f a call)  rows/expert %6.1f  ~%5.1f TFLOPS\n",
                                 gg::iq::name(kv.first.first), kv.first.second ? "down" : "gate+up", kv.second.ms, kv.second.calls,
                                 kv.second.experts, kv.second.experts > 0 ? 1e3 * kv.second.ms / (double) kv.second.experts : 0.0,
                                 kv.second.calls > 0 ? (double) kv.second.experts / (double) kv.second.calls : 0.0,
                                 kv.second.experts > 0 ? (double) kv.second.rows / (double) kv.second.experts : 0.0,
                                 kv.second.ms > 0 ? kv.second.flops / kv.second.ms / 1e9 : 0.0);
                std::fprintf(stderr, "ds4 prof  expert kernels total %.1f ms\n", tot);
            }
            for (double& v : cprof_ms) v = 0;
            prof_chunk = false;
        }
        {   // the learned chunk: this pass's tokens and time, and how long the compute waited for the SSD's reads (the busiest device's)
            double w = 0;
            bool flow = false;
            for (size_t di = 0; di < chunks.size(); ++di)
                if (chunks[di]->flow) {
                    flow = true;
                    w = std::max(w, chunks[di]->wait_ms);
                }
            if (flow) chunk_learn_pass(n, now_ms() - tl, w);
        }
        if (o.verbose || std::getenv("DS4_FLOW_STATS") != nullptr) {
            const double ms = now_ms() - tl;
            for (size_t di = 0; di < chunks.size(); ++di) {
                const Chunk& c = *chunks[di];
                if (!c.flow) continue;
                const double db = (double) (c.io->direct_bytes() - c.io_d0) / 1e9;
                const double bb = (double) (c.io->buffered_bytes() - c.io_b0) / 1e9;
                const double fb = db + bb, rb = (double) c.it_ram * (double) L[0].blob / 1e9;   // (a member: its parts)
                char lcs[160] = "";
                if (c.lm)
                    std::snprintf(lcs, sizeof lcs, ", %llu again from the layer cache (layer-major, %d chunks, %.1f GB "
                                  "of RAM)", (unsigned long long) c.it_lc, (int) run.T.size(), (double) c.lc_bytes / 1e9);
                char dbgs[200] = "";
                if (pm.on)
                    std::snprintf(dbgs, sizeof dbgs,
                                  "; io threads busy %.0f ms, copy_ahead staging %.0f ms, DMA issues %.0f ms, slot waits %.0f ms",
                                  c.io->busy_ms() - c.io_busy0, c.dbg_stage_ms, c.dbg_dma_ms, c.dbg_evt_ms);
                std::fprintf(stderr,
                             "ds4 prompt stream, CUDA%d: %d tokens in %.0f ms; %llu experts streamed: %llu from the files "
                             "(%.1f GB, %.2f GB/s: %.1f GB from the disk unbuffered, %.1f GB through the page cache), %llu "
                             "from RAM (%.1f GB)%s; %llu likely ones queued early, %llu of them unpicked; the compute waited "
                             "%.0f ms for reads%s\n",
                             devs[di].id, n, ms, (unsigned long long) (c.it_file + c.it_ram + c.it_lc),
                             (unsigned long long) c.it_file, fb, fb / std::max(1e-3, ms / 1000.0), db, bb,
                             (unsigned long long) c.it_ram, rb, lcs, (unsigned long long) c.it_spec,
                             (unsigned long long) c.it_spec_unused, c.wait_ms, dbgs);
            }
        }
        if (pm.on && run.T.size() == 1) {   // (the picks' spread for pick_path: the CPU-lane experts this run picked)
            bool tp = false;
            for (const Layer& l : L) tp = tp || l.nm > 1;
            double picked = 0;
            for (const auto& cp : chunks)
                if (cp != nullptr && cp->flow) picked += (double) (cp->it_file + cp->it_ram) - (double) cp->it_spec_unused;
            if (!tp) pm_learn(n, picked + (double) (pf_saved - pf_gone0));   // (the router's picks, stand-ins or not)
        }
        if (logits_all) n_logits = (T_last - 1) % kWin + 1;   // (sample() takes the last row of d.logits)
        pos += n;
        st.tokens += n;
        cache_tick(n);
        if (lm_end_.on) {   // (the layer cache's RAM back before the store and the swaps want it)
            lm_end();
            lm_end_.on = false;
        }
        std::vector<std::pair<int, int>> cold;   // (STRATA_PROMPT_TAIL: after the tick's decay, before the settle's swap rounds)
        if (tail_k >= 0) tail_seed(T_last, cold);
        cache_settle();
        for (const auto& x : cold) tail_vram += L[(size_t) x.first].slot[(size_t) x.second] >= 0;
        const int nr = std::min(T_last, tap_cap);
        if (!seed_drafter(pos - nr, nr, 0, err)) return false;
        if (snap_slot >= 0) {   // checkpoint `snap_slot` from what the layers kept (the drafter's blocks: as they are -
            // the next feed seeds them again from its own rows, past this position)
            Check& ckp = ck[snap_slot & 1];
            ckp.pos = run.snap_pos;
            ckp.win.resize(L.size());
            ckp.comp.resize(L.size() * 2);
            for (size_t i = 0; i < L.size(); ++i) {
                Layer& l = L[i];
                Dev& dv = devs[(size_t) l.dev];
                cudaSetDevice(dv.id);
                const bool kept = !l.mtp && l.snap_win != nullptr;
                ckp.win[i].resize((size_t) g.win * win_rb());
                CK(cudaMemcpyAsync(ckp.win[i].data(), kept ? l.snap_win : l.win, ckp.win[i].size(),
                                   cudaMemcpyDeviceToHost, dv.st));
                if (l.c_kv) {
                    ckp.comp[2 * i].resize((size_t) l.ratio * g.hd);
                    ckp.comp[2 * i + 1].resize((size_t) l.ratio * g.hd);
                    CK(cudaMemcpyAsync(ckp.comp[2 * i].data(), kept && l.snap_kv ? l.snap_kv : l.c_kv,
                                       ckp.comp[2 * i].size() * 4, cudaMemcpyDeviceToHost, dv.st));
                    CK(cudaMemcpyAsync(ckp.comp[2 * i + 1].data(), kept && l.snap_sc ? l.snap_sc : l.c_score,
                                       ckp.comp[2 * i + 1].size() * 4, cudaMemcpyDeviceToHost, dv.st));
                }
            }
            for (Dev& dv : devs) {
                cudaSetDevice(dv.id);
                CK(cudaStreamSynchronize(dv.st));
            }
        }
        return true;
    }

    // the window's plan, in window order (the indexer's and the candidate source's sizes carry from window to window)
    void plan_window(int64_t p0, int T, WinPlan& wp) {
        wp.par = par;
        wp.async = par || (!sync_decode && T <= async_max_t);
        wp.vl = 0;
        for (int t = 0; t < T && !imgs.empty(); ++t)
            if (in_image(p0 + t)) wp.vl |= 1u << t;
        for (int il = 0; il < g.nl; ++il) {
            const Layer& l = L[(size_t) il];
            if (l.ratio > 0) {
                const int R = l.ratio;
                int n[kWin], k[kWin], clen_max = 0;
                for (int t = 0; t < T; ++t) {
                    n[t] = (int) ((p0 + t + 1) / R);
                    k[t] = std::min(g.ix_topk, n[t]);
                    clen_max = std::max(clen_max, n[t]);
                }
                if (l.ix_src) {
                    for (int t = 0; t < T; ++t) wp.cand[il][t] = cur_cand_n[t];
                    if (clen_max > 0 && l.cand_src)
                        for (int t = 0; t < T; ++t) cur_cand_n[t] = std::min(g.cand_topk, (n[t] + g.cand_blk - 1) / g.cand_blk);
                    for (int t = 0; t < T; ++t) cur_topk_n[t] = k[t];
                }
                for (int t = 0; t < T; ++t) wp.topk[il][t] = cur_topk_n[t];
            }
            if (wp.async) {
                wp.seq[il] = ++seq_issued;
                layer_of[wp.seq[il] % kRing].store(il, std::memory_order_release);
            }
        }
    }

    int head_nm() const { return (int) groups[(size_t) devs[(size_t) head_dev].grp].mem.size(); }
    // the head's columns on member mi of its group of nm: an EXL3 head's split128 of the vocabulary (mat's), a GGUF's
    // BF16 / Q8_0 head's even shares (mat_bf16's) - head_share's, its gather's and the markov steps' rows
    void head_cols(int nm, int mi, int& v0, int& vn) const {
        const Tensor* tw = pk.get("head.weight");
        if (tw != nullptr && (tw->dtype == "BF16" || tw->dtype == "Q8_0")) {
            vn = g.vocab / nm;
            v0 = mi * vn;
        } else
            split128(g.vocab, nm, mi, v0, vn);
    }
    // the head over `rows` (<= 16) normed rows xn on member mi of the head group (device d): its share of each row's
    // logits (columns [v0, v0 + vn), head_cols); the lead gathers the others' into d.logits (rows V apart) - two
    // slots by seq (Vmax apart, the widest share's), a member reusing one once the lead acknowledged it.  gather
    // false: each member keeps its share (the drafter's markov steps over the group, mk_split)
    bool head_share(Dev& d, int mi, const float* xn, int rows, std::string& err, bool gather = true) {
        const int V = g.vocab, D = g.dim, nm = head_nm();
        int v0 = 0, vn = 0, Vmax = 0, z = 0;
        head_cols(nm, mi, v0, vn);
        head_cols(nm, 0, z, Vmax);
        Group& G = groups[(size_t) d.grp];
        float* out = mi == 0 ? d.logits : d.logits_part;
        const size_t ld = mi == 0 ? (size_t) V : (size_t) vn;
        cudaSetDevice(d.id);
        // (an EXL3 head: as many activations at a time as its split-K partials fit the scratch - 8 for a shared head, 4
        // for a whole one, each pass reading the whole share; a GGUF's: 8, so that every window the engine can build (rows
        // <= kWin = 8) walks the head once instead of twice - measured on the drafter's fixed T=5: 4.55 -> 2.83 ms, its
        // round 14.49 -> 13.46; the verify window's head 3.48 -> 2.68 ms, the same logits.  DS4_HEAD_PER overrides.)
        const int per = d.head.fmt != 0 ? (std::getenv("DS4_HEAD_PER") ? std::atoi(std::getenv("DS4_HEAD_PER")) :
#if defined(STRATA_METAL)
                                                                                   4   // (8 columns a pass on Metal moved the KL by +0.002: the mvn8 kernel sums in another order)
#else
                                                                                   strata::ds4::head_per_default(defaults_026())
#endif
                                                                                   )
                                        : std::max(1, x3::mv_cols(d.head));
        for (int c = 0; c < rows; c += per)
            if (!mv(d, {job(d.head, xn + (size_t) c * D, out + (size_t) c * ld, std::min(per, rows - c), D, ld)}, err))
                return false;
        if (nm == 1 || !gather) return true;
        const unsigned seq = ++d.head_seq;
        const int slot = (int) (seq % 2);
        auto stage = [&](int m) { return G.lg_stage + ((size_t) slot * (nm - 1) + (m - 1)) * kWin * Vmax; };
        auto flag = [&](int m) { return G.lg_flag + ((size_t) slot * (nm - 1) + (m - 1)) * 32; };
        if (mi > 0) {
            if (seq > 2) wait_flags(G.lg_ack + (size_t) slot * 32, 1, 32, seq - 2, d.st);
            Xfer x;
            x.n = 1;
            x.src[0] = d.logits_part;
            x.dst[0] = stage(mi);
            x.bytes[0] = (size_t) rows * vn * 4;
            xfer_put(x, flag(mi), seq, d.xcnt, d.st);
            return true;
        }
        for (int m = 1; m < nm; ++m) {
            int m0 = 0, mn = 0;
            head_cols(nm, m, m0, mn);
            Xfer x;
            x.n = 1;
            x.src[0] = stage(m);
            x.dst[0] = d.logits_part;
            x.bytes[0] = (size_t) rows * mn * 4;
            xfer_get(x, flag(m), seq, d.st);
            CK(cudaMemcpy2DAsync(d.logits + (size_t) m0, (size_t) V * 4, d.logits_part, (size_t) mn * 4,
                                 (size_t) mn * 4, (size_t) rows, cudaMemcpyDeviceToDevice, d.st));
        }
        set_flag(G.lg_ack + (size_t) slot * 32, seq, d.st);
        return true;
    }

    // the head's rows (the last n_logits of the window) on head group member di (its h / pre: the group's)
    bool head_rows_dev(int di, int T, std::string& err) {
        Dev& d = devs[(size_t) di];
        cudaSetDevice(d.id);
        const int D = g.dim, H = g.hc;
        if (n_logits <= 0) return true;
        const int t0 = T - n_logits;
        hc_pre_norm(d.h + (size_t) t0 * H * D, d.pre + (size_t) t0 * 8, d.norm_w, D, H, n_logits, g.eps, d.x, d.st);
        return head_share(d, d.mi, d.x, n_logits, err);
    }

    // the DSpark drafter's taps: the streams' mean entering target layer il, on device d (after the last seeding read
    // h_taps)
    bool tap(Dev& d, int il, int T, std::string& err) {
        const auto it = std::find(g.d_targets.begin(), g.d_targets.end(), il);
        if (g.n_mtp == 0 || it == g.d_targets.end()) return true;
        const size_t j = (size_t) (it - g.d_targets.begin()), nt = g.d_targets.size();
        const int D = g.dim;
        cudaSetDevice(d.id);
        hc_mean(d.h, T, g.hc, D, d.tap, D, d.st);
        CK(cudaStreamWaitEvent(d.st, ev_seed, 0));
        CK(cudaMemcpy2DAsync(h_taps + j * D, nt * D * 4, d.tap, (size_t) D * 4, (size_t) D * 4, (size_t) T,
                             cudaMemcpyDeviceToHost, d.st));
        return true;
    }

    bool forward(const int* tk, int T, int logits_rows, std::string& err, int seed_rows = -1) {
#if defined(STRATA_METAL)
        struct BusyAll {   // DS4_BUSY_ALL: the GPU is held busy for the whole step (the host gaps between its bursts too)
            bool on;
            BusyAll() : on(std::getenv("DS4_BUSY_ALL") != nullptr) { if (on) ds4_busy_begin(); }
            ~BusyAll() { if (on) ds4_busy_end(); }
        } busy_all;
#endif
        if (T < 1 || T > kWin) {
            err = "a window of " + std::to_string(T) + " tokens";
            return false;
        }
        if (pos + T > o.max_context) {
            err = "the context is full";
            return false;
        }
        for (int t = 0; t < T; ++t)
            if (tk[t] < 0 || tk[t] >= g.vocab) {
                err = "token " + std::to_string(tk[t]) + " out of range";
                return false;
            }
        const int64_t p0 = pos;
        slot_held = false;   // (the state grows now: what slot_save took is no longer the conversation)
        for (int t = 0; t < T; ++t) {
            toks.push_back(tk[t]);
            ctoks.push_back(ctok(pos + t, tk[t]));
        }
        // the Engram rows asked for now (the first Engram layer's first), collected right before their layer: what is
        // left of their reads by then is the window's Engram time
        const double te = now_ms();
        const int64_t eg_w0 = eg_wait_ns.load();
        for (int li = 0; li < pk.eg_layers; ++li) {
            EgBatch& b = *eg_win[(size_t) li];
            if (b.live) eg_finish(b);   // (a window that failed midway: its reads end before h_eg is reused)
            eg_issue(p0, T, li, nullptr, b);
        }
        st.engram_ms += now_ms() - te;
        const int D = g.dim;
        for (int t = 0; t < T; ++t)   // (h_emb is written again by the next window, after this one's last sync)
            std::memcpy(h_emb + (size_t) t * D, emb_row(p0 + t, tk[t]), (size_t) D * 2);
        plan_window(p0, T, wplan);
        if (ml_ctrl_h != nullptr) {   // DS4_MASK_RESIDENT: this step's control flag, before any layer of the step is enqueued
            // (a control token: the learner's decode token every kMlControlEvery-th; its first pass only - the exact re-run is not counted)
            // (the share follows the evidence: every (kMlControlEvery / 2)-th while the "without" side has fewer than kMlMinSide re-checks -
            // halved every kMlDecayEvery tokens, at 1 in 8 it stayed under kMlMinSide on Qwen's twin, 7 Nov, and p never moved)
            const long long every = ml_ns < kMlMinSide ? kMlControlEvery / 2 : kMlControlEvery;
            const bool ctl = T == 1 && mask_learn_on && !standin_bypass && ++ml_ctrl_n % every == 0;
            if (ctl) ++ml_ctrl_req;
            if (*ml_ctrl_h != (ctl ? 1 : 0)) {   // (written only on a change, and after the trunk stream is idle: the previous step's route kernels read it)
                cudaSetDevice(devs[(size_t) L[0].dev].id);
                CK(cudaStreamSynchronize(devs[(size_t) L[0].dev].st));
                *ml_ctrl_h = ctl ? 1 : 0;
            }
        }
        la_win = la_on && T == 1 && wplan.async;   // the learner's window: a decode token on the async path
        if (d_standin != nullptr && T == 1) {   // the stand-ins' per-token flags start at 0 for this token's layers
            cudaSetDevice(devs[(size_t) L[0].dev].id);
            CK(cudaMemsetAsync(&d_standin->used[0], 0, sizeof(int) * kWin + sizeof(float) * kWin, devs[(size_t) L[0].dev].st));
        }
        if (la_win) {
            cudaSetDevice(devs[(size_t) L[0].dev].id);
            la::pre_launch(devs[(size_t) L[0].dev].st);
        }
        prof_window = prof_on && T == 1;
        n_logits = std::min(logits_rows, T);
        const double tl = now_ms();
        if (par) {
            if (!forward_par(p0, T, err)) return false;
        } else if (!forward_serial(p0, T, err)) return false;
        if (la_win) {   // the window's batch on the learner's side stream, after the window's last layer
            try {
                // DS4_MASK=learn's levels (the base the mask updates in place); nullptr when not learning or no mask
                la::post_launch(devs[(size_t) L[0].dev].st, 1, mask_learn_on && d_mask != nullptr ? d_mask : nullptr);
            } catch (const std::exception& e) {
                err = std::string("look-ahead learner: ") + e.what();
                return false;
            }
        }
        st.layer_ms += now_ms() - tl;
        for (auto& b : eg_win)
            if (b->live) eg_finish(*b);
        st.engram_ms += (double) (eg_wait_ns.load() - eg_w0) / 1e6;
        eg_stats();
        Dev& d = devs[(size_t) head_dev];
        cudaSetDevice(d.id);
        const double th = now_ms();
        CK(cudaStreamSynchronize(d.st));
        st.head_ms += now_ms() - th;
        prof_collect();
        pos += T;
        st.tokens += T;
        cache_tick(T);
        if (la_win && ++la_toks % 4096 == 0) la_save();
        la_win = false;   // (the window's learner stages end here: the drafter's blocks after it are not learned)
        if (seed_rows != 0 && !seed_drafter(p0, seed_rows < 0 ? T : seed_rows, 0, err)) return false;
        return true;
    }

    // one thread: the layers device after device, the hand-offs through pinned memory and events
    void dbg_nf(const char* tag, int il, const float* dev, size_t n) {   // DBG: non-finite count of a device buffer
        ds4_metal_flush();
        const float* hp = (const float*) strata::gpu::host_view(dev);
        size_t nf = 0, first = 0; float mx = 0.0f;
        for (size_t i = 0; i < n; ++i) { const float v = hp[i]; if (!(v == v)) { if (!nf) first = i; ++nf; } else if (std::fabs(v) > mx) mx = std::fabs(v); }
        std::fprintf(stderr, "DBG nf il=%d %s n=%zu nonfinite=%zu first=%zu max=%.4g\n", il, tag, n, nf, first, mx);
    }
    void dbg_h(const char* tag, Dev& d, int T) {   // DBG: max |h| of the window's residual stream, after the queue drains
        ds4_metal_flush();
        const float* hp = (const float*) strata::gpu::host_view(d.h);
        float mx = 0.0f; size_t nf = 0;
        const size_t n = (size_t) T * g.hc * g.dim;
        for (size_t i = 0; i < n; ++i) { const float v = hp[i]; if (!(v == v)) ++nf; else if (std::fabs(v) > mx) mx = std::fabs(v); }
        std::fprintf(stderr, "DBG hmax %s T=%d max=%.4g nonfinite=%zu h0=%g\n", tag, T, mx, nf, hp[0]);
    }
    bool forward_serial(int64_t p0, int T, std::string& err) {
        const int D = g.dim, H = g.hc;
        int cur = L[0].dev;
        if (ds4_dbg("DS4_SYNC_WIN")) cudaDeviceSynchronize();
        {
            Dev& d = devs[(size_t) cur];
            cudaSetDevice(d.id);
            CK(emb_upload(d.emb_rows, h_emb, (size_t) T * D * 2, d.st));
            embed(d.emb_rows, T, d.h, D, H, d.st);
            if (ds4_dbg("DS4_DBG_EMB")) {
                ds4_metal_flush();
                float *hp = d.h;
                float hh[4] = {0,0,0,0};
                cudaMemcpy(hh, hp, sizeof(hh), cudaMemcpyDeviceToHost);
                std::fprintf(stderr, "DBG at embed site %d: h[0..3] = %g %g %g %g\n", __LINE__, hh[0], hh[1], hh[2], hh[3]);
            }
            init_pre(d.pre, T, d.st);
            if (ds4_dbg("DS4_DBG_EMB")) dbg_h("after init_pre", d, T);
        }
        std::vector<float> dump;
        if (dump_h != nullptr) dump.resize((size_t) T * g.nl * H * D);
        for (int il = 0; il < g.nl; ++il) {
            Layer& l = L[(size_t) il];
            if (l.dev != cur) {
                Dev& a = devs[(size_t) cur];
                Dev& b = devs[(size_t) l.dev];
                cudaSetDevice(a.id);
                const size_t nh = (size_t) T * H * D * 4, np = (size_t) T * 8 * 4, nk = (size_t) T * topk_stride() * 4,
                             nc = (size_t) T * cand_stride() * 4;
                uint8_t* bb = a.bounce;
                CK(cudaMemcpyAsync(bb, a.h, nh, cudaMemcpyDeviceToHost, a.st));
                CK(cudaMemcpyAsync(bb + nh, a.pre, np, cudaMemcpyDeviceToHost, a.st));
                CK(cudaMemcpyAsync(bb + nh + np, a.topk, nk, cudaMemcpyDeviceToHost, a.st));
                CK(cudaMemcpyAsync(bb + nh + np + nk, a.cand, nc, cudaMemcpyDeviceToHost, a.st));
                CK(cudaEventRecord(a.ev_out, a.st));
                cudaSetDevice(b.id);
                CK(cudaStreamWaitEvent(b.st, a.ev_out, 0));
                CK(cudaMemcpyAsync(b.h, bb, nh, cudaMemcpyHostToDevice, b.st));
                CK(cudaMemcpyAsync(b.pre, bb + nh, np, cudaMemcpyHostToDevice, b.st));
                CK(cudaMemcpyAsync(b.topk, bb + nh + np, nk, cudaMemcpyHostToDevice, b.st));
                CK(cudaMemcpyAsync(b.cand, bb + nh + np + nk, nc, cudaMemcpyHostToDevice, b.st));
                cur = l.dev;
            }
            if (!tap(devs[(size_t) l.dev], il, T, err)) return false;
            if (il == 0 && ds4_dbg("DS4_DBG_EMB")) dbg_h("after tap", devs[(size_t) l.dev], T);
            if (!layer(l, 0, p0, T, wplan, err)) return false;
            if (dump_h != nullptr) {   // DS4_DUMP_H: every layer's residual stream, for tools/ds4/compare.py --layers
                Dev& dd = devs[(size_t) l.dev];
                std::vector<float> hv((size_t) T * H * D);
                cudaSetDevice(dd.id);
                CK(cudaMemcpyAsync(hv.data(), dd.h, hv.size() * 4, cudaMemcpyDeviceToHost, dd.st));
                CK(cudaStreamSynchronize(dd.st));
                for (int t = 0; t < T; ++t)
                    std::memcpy(dump.data() + ((size_t) t * g.nl + l.il) * H * D, hv.data() + (size_t) t * H * D,
                                (size_t) H * D * 4);
            }
        }
        if (dump_h != nullptr) std::fwrite(dump.data(), 4, dump.size(), dump_h);
        if (cur != head_dev) {
            err = "the head is not on the last layer's GPU";
            return false;
        }
        return head_rows_dev(head_dev, T, err);
    }

    // threads: each device's thread enqueues its layers (a group's members each their share) at once, the
    // devices waiting on each other through host-mapped flags (the window's seq)
    bool forward_par(int64_t p0, int T, std::string& err) {
        wplan.win = ++win_seq;
        std::vector<std::string> errs(devs.size());
        for (size_t di = 0; di < devs.size(); ++di)
            workers[di]->submit([this, di, p0, T, &errs] {
                std::string e;
                if (!run_dev((int) di, p0, T, wplan, e)) errs[di] = e.empty() ? "a device's thread failed" : e;
            });
        for (auto& w : workers) w->wait();
        for (const std::string& e : errs)
            if (!e.empty()) {
                err = e;
                return false;
            }
        return true;
    }

    // the hand-off between groups: h | pre | topk | cand of device d <-> the host-mapped buffer
    Xfer hand_xfer(uint8_t* host, Dev& d, int T, bool put) const {
        const size_t nh = (size_t) T * g.hc * g.dim * 4, np = (size_t) T * 8 * 4, nk = (size_t) T * topk_stride() * 4,
                     nc = (size_t) T * cand_stride() * 4;
        void* dv[4] = {d.h, d.pre, d.topk, d.cand};
        uint8_t* hv[4] = {host, host + nh, host + nh + np, host + nh + np + nk};
        const size_t nb[4] = {nh, np, nk, nc};
        Xfer x;
        x.n = 4;
        for (int i = 0; i < 4; ++i) {
            x.src[i] = put ? (const void*) dv[i] : (const void*) hv[i];
            x.dst[i] = put ? (void*) hv[i] : dv[i];
            x.bytes[i] = nb[i];
        }
        return x;
    }

    bool run_dev(int di, int64_t p0, int T, const WinPlan& wp, std::string& err) {
        Dev& d = devs[(size_t) di];
        cudaSetDevice(d.id);
        cudaStream_t s = d.st;
        const int D = g.dim, H = g.hc;
        bool started = false;
        std::vector<char> got(srcs.size(), 0);
        for (int il = 0; il < g.nl; ++il) {
            Layer& L0 = L[(size_t) il];
            int mi = -1;
            for (int m = 0; m < L0.nm; ++m)
                if (member(L0, m).dev == di) mi = m;
            if (mi < 0) continue;
            if (!started) {   // the window's input: the embedding rows, or the previous group's hand-off
                started = true;
                if (il == 0) {
                    CK(emb_upload(d.emb_rows, h_emb, (size_t) T * D * 2, s));
                    embed(d.emb_rows, T, d.h, D, H, s);
                    if (ds4_dbg("DS4_DBG_EMB")) {
                        ds4_metal_flush();
                        float *hp = d.h;
                        float hh[4] = {0,0,0,0};
                        cudaMemcpy(hh, hp, sizeof(hh), cudaMemcpyDeviceToHost);
                        std::fprintf(stderr, "DBG at embed site %d: h[0..3] = %g %g %g %g\n", __LINE__, hh[0], hh[1], hh[2], hh[3]);
                    }
                    init_pre(d.pre, T, s);
                } else {
                    const Dev& a = devs[(size_t) L[(size_t) il - 1].dev];
                    xfer_get(hand_xfer(a.hand, d, T, false), a.hand_flag, wp.win, s);
                }
            }
            // the compressed KV / index keys another group's source layer wrote this window
            for (int sidx : {L0.src, L0.ix_src ? L0.ik_src : -1}) {
                if (sidx < 0 || got[(size_t) sidx]) continue;
                got[(size_t) sidx] = 1;
                Src& sr = srcs[(size_t) sidx];
                if (L[(size_t) sr.layer].grp == L0.grp) continue;
                const int64_t g_first = p0 / sr.ratio;
                const int ng = (int) std::max<int64_t>(0, (p0 + T) / sr.ratio - g_first);
                if (ng == 0) continue;
                Xfer x;
                if (sr.ckv[(size_t) di] != nullptr) {
                    x.src[x.n] = sr.x_stage;
                    x.dst[x.n] = sr.ckv[(size_t) di] + (size_t) g_first * ckv_rb();
                    x.bytes[x.n++] = (size_t) ng * ckv_rb();
                }
                if (sr.ik[(size_t) di] != nullptr) {
                    x.src[x.n] = sr.x_stage + x_cap() * ckv_rb();
                    x.dst[x.n] = sr.ik[(size_t) di] + (size_t) g_first * ik_rb();
                    x.bytes[x.n++] = (size_t) ng * ik_rb();
                }
                if (x.n > 0) xfer_get(x, sr.x_flag, wp.win, s);
            }
            if (mi == 0 && !tap(d, il, T, err)) return false;
            if (!layer(L0, mi, p0, T, wp, err)) return false;
            if (dump_l != nullptr && mi == 0) dump_layer(d, d.h, il, p0, T);
            const bool last = il + 1 == g.nl || L[(size_t) il + 1].grp != L0.grp;
            if (last && mi == 0 && il + 1 < g.nl) xfer_put(hand_xfer(d.hand, d, T, true), d.hand_flag, wp.win, d.xcnt, s);
        }
        if (d.grp == devs[(size_t) head_dev].grp) return head_rows_dev(di, T, err);
        return true;
    }

    // a source's new cache rows (src on device `from`, bytes of them) to the same place of its other devices' copies,
    // through pinned memory: the copy out on the source's stream, each copy in on its device's stream after it
    bool replicate(std::vector<uint8_t*>& copies, uint8_t* stage, cudaEvent_t ev, const uint8_t* src, size_t at,
                   size_t bytes, int from, std::string& err) {
        bool any = false;
        for (size_t od = 0; od < devs.size(); ++od) any = any || (copies[od] != nullptr && (int) od != from);
        if (!any) return true;
        Dev& d = devs[(size_t) from];
        CK(cudaMemcpyAsync(stage, src, bytes, cudaMemcpyDeviceToHost, d.st));
        CK(cudaEventRecord(ev, d.st));
        for (size_t od = 0; od < devs.size(); ++od) {
            if (copies[od] == nullptr || (int) od == from) continue;
            Dev& o2 = devs[od];
            cudaSetDevice(o2.id);
            CK(cudaStreamWaitEvent(o2.st, ev, 0));
            CK(cudaMemcpyAsync(copies[od] + at, stage, bytes, cudaMemcpyHostToDevice, o2.st));
        }
        cudaSetDevice(d.id);
        return true;
    }

    // layer L0 for the window, as group member mi (its share of the heads, of the output projection and of the FFNs;
    // the partial sums all-reduced across the group)
    bool layer(Layer& L0, int mi, int64_t p0, int T, const WinPlan& wp, std::string& err) {
        Layer& l = member(L0, mi);
        Dev& d = devs[(size_t) l.dev];
        cudaSetDevice(d.id);
        cudaStream_t s = d.st;
        ring_ahead_drain(false);   // (DS4_RING_STICKY: the queued evict-aheads go on this thread's stream order, before this layer's router)
        const int nm = L0.nm;
        const int D = g.dim, H = g.hc, HD = g.hd, NHL = l.ahn, HQ = NHL * HD, OG = l.ogn, FF = l.ffn;
        const ArGroup& ag = groups[(size_t) L0.grp].ar;
        const float* freqs = l.ratio ? d.freqs_comp : d.freqs_win;
        if (ds4_dbg("DS4_DBG_SLOTS") && l.il < 2 && l.lay.fmt == gg::kFmtMXFP4) {   // DBG: a resident expert's bytes against its file's
            ds4_metal_flush();
            int shown = 0;
            for (int e = 0; e < l.n_exp && shown < 3; ++e) {
                if (l.slot[(size_t) e] < 0) continue;
                std::vector<uint8_t> want(l.blob, 0);
                read_mx_file(l, e, want.data());
                const uint8_t* have = (const uint8_t*) strata::gpu::host_view(slot_addr(l, l, l.slot[(size_t) e], unit(l)));
                size_t bad = 0, first = 0;
                for (size_t i = 0; i < l.blob; ++i)
                    if (want[i] != have[i]) { if (!bad) first = i; ++bad; }
                std::fprintf(stderr, "DBG slot il=%d e=%d slot=%d blob=%zu mismatching bytes=%zu first=%zu\n", l.il, e, l.slot[(size_t) e], l.blob, bad, first);
                ++shown;
            }
        }
        if (ds4_dbg("DS4_TRACE_DISP")) std::fprintf(stderr, "TRACE layer %d p0=%lld T=%d\n", l.il, (long long) p0, T);
        if (ds4_dbg("DS4_DBG_H") && mi == 0 && (l.il < 2 || ds4_dbg("DS4_DBG_ALL"))) {   // DBG
            std::vector<float> hv((size_t) T * H * D);
            cudaSetDevice(d.id);
            ds4_metal_flush();
            {
                const float* hvp = (const float*) strata::gpu::host_view(d.h);
                if (hvp) std::memcpy(hv.data(), hvp, hv.size() * 4);
            }
            int nf = 0, nzv = 0;
            float mx = 0.0f;
            size_t firstnan = 0, lastnan = 0;
            for (size_t i = 0; i < hv.size(); ++i) {
                const float v = hv[i];
                if (!(v == v)) { if (nf == 0) firstnan = i; lastnan = i; ++nf; continue; }
                if (v != 0.0f) ++nzv;
                if (std::fabs(v) > mx) mx = std::fabs(v);
            }
            std::fprintf(stderr, "DBG h: il=%d dev=%d h=%p p0=%lld T=%d p0tok=%d zeros=%zu ninf=%d max=%.4g first=%.5g %.5g nan_range=%zu..%zu\n",
                         l.il, (int) l.dev, (void*) d.h, (long long) p0, T, toks.empty() ? -1 : toks[(size_t) p0],
                         hv.size() - (size_t) nzv - (size_t) nf, nf, mx, hv[0], hv.size() > 1 ? hv[1] : 0.0f, firstnan, lastnan);
        }
        prof_mark(d, 0);
        // Engram
        if (l.eg >= 0) {
            const int cols = (pk.eg_ngram - 1) * pk.eg_heads, ehd = pk.eg_hd;
            const size_t per = (size_t) cols * (ehd + ehd / 32);
            eg_finish(*eg_win[(size_t) l.eg]);   // (asked for when the window began)
            uint8_t* src = h_eg + (size_t) l.eg * eg_cap * per;
            for (int t = 0; t < T; ++t)   // [token][rows | scales] -> [all rows][all scales]
                CK(cudaMemcpyAsync(d.eg_rows + (size_t) t * cols * ehd, src + (size_t) t * per, (size_t) cols * ehd,
                                   cudaMemcpyHostToDevice, s));
            uint8_t* sc = d.eg_rows + (size_t) T * cols * ehd;
            for (int t = 0; t < T; ++t)
                CK(cudaMemcpyAsync(sc + (size_t) t * cols * (ehd / 32), src + (size_t) t * per + (size_t) cols * ehd,
                                   (size_t) cols * (ehd / 32), cudaMemcpyHostToDevice, s));
            engram_dequant(d.eg_rows, sc, T * cols, ehd, d.eg_x, s, (int) eg_fmt[(size_t) l.eg]);
            dump_sub(d, "eg_rows", l.il, p0, T, d.eg_rows, (size_t) T * cols * ehd);
            dump_sub(d, "eg_x", l.il, p0, T, d.eg_x, (size_t) T * cols * ehd * 4);
            if (ds4_dbg("DS4_DBG_EG")) {
                dbg_nf("eg_x", l.il, d.eg_x, (size_t) T * cols * ehd);
                const float* xv = (const float*) strata::gpu::host_view(d.eg_x);
                for (size_t i = 0; i < (size_t) T * cols * ehd; ++i)
                    if (!std::isfinite(xv[i])) {
                        const size_t t = i / ((size_t) cols * ehd), c = (i / ehd) % cols;
                        const uint8_t* dv = (const uint8_t*) strata::gpu::host_view(d.eg_rows) + (t * cols + c) * ehd;
                        const uint8_t* hv = src + t * per + c * ehd;
                        std::fprintf(stderr, "DBG eg bad x: t=%zu c=%zu e=%zu | dev/host row bytes:", t, c, i % ehd);
                        for (int b = 0; b < 80; ++b) std::fprintf(stderr, "%s%02x/%02x", b % 18 == 0 ? " |" : " ", dv[b], hv[b]);
                        std::fprintf(stderr, "\n");
                        break;
                    }
            }
            if (!mv(d, {job(l.eg_wkv, d.eg_x, d.eg_kv, T, (size_t) cols * ehd, (size_t) (H + 1) * D)}, err)) return false;
            if (ds4_dbg("DS4_DBG_EG")) dbg_nf("eg_kv", l.il, d.eg_kv, (size_t) T * (H + 1) * D);
            dump_sub(d, "eg_kv", l.il, p0, T, d.eg_kv, (size_t) T * (H + 1) * D * 4);
            dump_sub(d, "eg_h0", l.il, p0, T, d.h, (size_t) T * H * D * 4);
            dump_sub(d, "eg_w", l.il, p0, 1, l.eg_w, (size_t) H * D * 4);
            engram_gate(d.h, d.eg_kv, l.eg_w, H, D, T, g.eps, s);
            dump_sub(d, "eg_h", l.il, p0, T, d.h, (size_t) T * H * D * 4);
            if (ds4_dbg("DS4_DBG_EG")) dbg_nf("h_after_gate", l.il, d.h, (size_t) T * H * D);
        }
        dump_sub(d, "h_in", l.il, p0, T, d.h, (size_t) T * H * D * 4);
        dump_sub(d, "ring_in", l.il, p0, T, l.win, (size_t) g.win * kv_row_bytes(kKvFp8, HD));
        // attention
#if defined(STRATA_METAL)
        hc_mix_split(d.h, l.hca_fn, H * D, (2 + H) * H, T, g.eps, d.mix, l.hca_scale, l.hca_base, H,
                     g.sinkhorn, g.hc_eps, d.a_pre, d.a_post, d.a_comb, s);
#else
        hc_mix_split(d.h, l.hca_fn, H * D, (2 + H) * H, T, g.eps, d.mix, d.hccnt, l.hca_scale, l.hca_base, H, g.sinkhorn, g.hc_eps,
                     d.a_pre, d.a_post, d.a_comb, s);
#endif
        dump_sub(d, "a_mix", l.il, p0, T, d.mix, (size_t) T * 32 * 4);
        dump_sub(d, "a_pre", l.il, p0, T, d.a_pre, (size_t) T * 8 * 4);
        dump_sub(d, "a_post", l.il, p0, T, d.a_post, (size_t) T * 8 * 4);
        dump_sub(d, "a_comb", l.il, p0, T, d.a_comb, (size_t) T * 64 * 4);
        hc_pre_norm(d.h, d.pre, l.attn_norm, D, H, T, g.eps, d.x, s);
        dump_sub(d, "pre_in", l.il, p0, T, d.pre, (size_t) T * 8 * 4);
        dump_sub(d, "attn_x", l.il, p0, T, d.x, (size_t) T * D * 4);
        {
            x3::MvJob j[4];
            int nj = 0;
            j[nj++] = job(l.wq_a, d.x, d.qr, T, D, g.q_lora);
            j[nj++] = job(l.wkv, d.x, d.kvr, T, D, HD);
            if (l.kv_src) j[nj++] = job(l.c_wkv, d.x, d.ckr, T, D, HD);
            if (l.kv_src && l.ratio > 1) j[nj++] = job(l.c_wgate, d.x, d.cgr, T, D, HD);
            if (!mv_n(d, j, nj, err)) return false;
        }
        dump_sub(d, "qr_raw", l.il, p0, T, d.qr, (size_t) T * g.q_lora * 4);
        dump_sub(d, "kvr_raw", l.il, p0, T, d.kvr, (size_t) T * HD * 4);
        Finish fq;
        fq.w = l.q_norm;
        fq.eps = g.eps;
        finish(d.qr, T, g.q_lora, g.q_lora, fq, s);
        dump_sub(d, "qr", l.il, p0, T, d.qr, (size_t) T * g.q_lora * 4);
        if (NHL > 0) {
            if (!mv(d, {job(l.wq_b, d.qr, d.q, T, g.q_lora, HQ)}, err)) return false;
            Finish fr;
            fr.rd = g.rd;
            fr.pos = (int) p0;
            fr.vpp = NHL;
            fr.freqs = freqs;
            finish(d.q, T * NHL, HD, HD, fr, s);
        }
        if (NHL > 0) dump_sub(d, "q", l.il, p0, T, d.q, (size_t) T * HQ * 4);
        // the window rows: the ring's (positions p0 - win ..) then this window's, each query its own 128.  A DSpark
        // block's ring holds the trunk's main KV (positions <= p0 - 1, seeded); its block of drafts attends to all of
        // that ring and to the whole block, and leaves the ring as it was
        ring_to_ext(l.win, d.ext, l.mtp ? (int64_t) g.win : p0, g.win, HD, s);   // (a block's ring: its rows as they lie)
        Finish fk;
        fk.w = l.kv_norm;
        fk.eps = g.eps;
        fk.rd = g.rd;
        fk.pos = (int) p0;
        fk.freqs = freqs;
        fk.quant = 1;
        fk.dst = d.ext + (size_t) g.win * HD;
        fk.dst_stride = HD;
        finish(d.kvr, T, HD, HD, fk, s);
        if (!l.mtp) ext_to_ring(d.ext, l.win, p0, g.win, T, HD, s, spec_win ? l.ring_bak : nullptr);
        dump_sub(d, "kv_win", l.il, p0, T, d.ext + (size_t) g.win * HD, (size_t) T * HD * 4);
        dump_sub(d, "ext", l.il, p0, T, d.ext, ((size_t) g.win + T) * HD * 2);   // (BF16 rows: the ring's, then this window's)
        AttnRows ar;
        for (int t = 0; t < T; ++t) {
            if (l.mtp) {
                ar.win0[t] = 0;
                ar.nwin[t] = (int) std::min<int64_t>(g.win, p0);
                ar.nsel[t] = T;
                continue;
            }
            const int first = (int) std::max<int64_t>(g.win - p0, t + 1);   // ext row of position max(0, p - win + 1)
            ar.win0[t] = first;
            ar.nwin[t] = g.win + t - first + 1;
            ar.nsel[t] = 0;
        }
        const void* ckv = nullptr;
        int ckv_fmt = kKvFp4;
        if (l.ratio > 0) {
            Src& sr = srcs[(size_t) l.src];
            const int R = l.ratio;
            // the groups this window completes: g_first .. g_first + ng - 1
            const int64_t g_first = p0 / R;              // the first group whose last position is >= p0
            const int64_t g_end = (p0 + T) / R;          // groups completed by p0 + T - 1
            const int ng = (int) std::max<int64_t>(0, g_end - g_first);
            if (l.kv_src) {
                if (R == 1) {
                    Finish fc;
                    fc.w = l.c_norm;
                    fc.eps = g.eps;
                    finish(d.ckr, T, HD, HD, fc, s);
                    CK(cudaMemcpyAsync(d.latent, d.ckr, (size_t) T * HD * 4, cudaMemcpyDeviceToDevice, s));
                } else {
                    if (spec_win && l.c_snap != nullptr) {   // to replay the accepted rows if drafts are rejected
                        const size_t ns = (size_t) R * HD * 4, nr = (size_t) T * HD * 4;
                        CK(cudaMemcpyAsync(l.c_snap, l.c_kv, ns, cudaMemcpyDeviceToDevice, s));
                        CK(cudaMemcpyAsync(l.c_snap + (size_t) R * HD, l.c_score, ns, cudaMemcpyDeviceToDevice, s));
                        CK(cudaMemcpyAsync(l.c_rows, d.ckr, nr, cudaMemcpyDeviceToDevice, s));
                        CK(cudaMemcpyAsync(l.c_rows + (size_t) kWin * HD, d.cgr, nr, cudaMemcpyDeviceToDevice, s));
                    }
                    compress_win(d.ckr, d.cgr, l.c_kv, l.c_score, R, (int) p0, T, HD, l.c_norm, g.eps, d.latent, s);
                    dump_sub(d, "ckr", l.il, p0, T, d.ckr, (size_t) T * HD * 4);
                    dump_sub(d, "cgr", l.il, p0, T, d.cgr, (size_t) T * HD * 4);
                }
            }
            Rows lim;
            int clen_max = 0;
            for (int t = 0; t < T; ++t) {
                lim.n[t] = (int) ((p0 + t + 1) / R);
                lim.k[t] = std::min(g.ix_topk, lim.n[t]);
                clen_max = std::max(clen_max, lim.n[t]);
            }
            if (l.ix_src) {
                Src& ks = srcs[(size_t) l.ik_src];
                if (l.owns_k && ng > 0) {
                    if (!mv(d, {job(l.i_wk, d.latent, d.ikr, ng, HD, g.ix_hd)}, err)) return false;
                    Finish fi;
                    fi.w = l.ik_norm;
                    fi.eps = g.eps;
                    fi.rd = g.rd;
                    fi.pos = (int) (g_first * R);
                    fi.pos_step = R;
                    fi.freqs = freqs;
                    fi.quant = 3;
                    fi.pdst = ks.ik[(size_t) l.dev] + (size_t) g_first * ik_rb();
                    fi.pdst_stride = (long long) ik_rb();
                    finish(d.ikr, ng, g.ix_hd, g.ix_hd, fi, s);
                    if (!wp.par && !replicate(ks.ik, ks.h_ik, ks.ev_ik, fi.pdst, (size_t) g_first * ik_rb(),
                                              (size_t) ng * ik_rb(), l.dev, err))
                        return false;
                }
                if (clen_max > 0) {
                    if (!mv(d, {job(l.i_wq_b, d.qr, d.iq, T, g.q_lora, (size_t) g.ix_heads * g.ix_hd)}, err)) return false;
                    Finish fi;
                    fi.rd = g.rd;
                    fi.pos = (int) p0;
                    fi.vpp = g.ix_heads;
                    fi.freqs = freqs;
                    fi.quant = 3;
                    finish(d.iq, T * g.ix_heads, g.ix_hd, g.ix_hd, fi, s);
                    // (iw rows are 64 apart)
                    gemv_f16_rows(l.i_wproj, d.x, (size_t) D, g.ix_heads, D, T,
                                  1.0f / std::sqrt((float) g.ix_hd) / std::sqrt((float) g.ix_heads), d.iw, 64, s);
                    const long long ss = (long long) o.max_context + 64;
                    bool restrict_ = false;
                    for (int t = 0; t < T; ++t)
                        restrict_ = restrict_ || (lim.n[t] + g.cand_blk - 1) / g.cand_blk > g.cand_topk;
                    if (l.uses_cand && restrict_) {
                        Rows cl;   // the candidate positions of each query: its blocks x blk
                        int nmax = 0;
                        for (int t = 0; t < T; ++t) {
                            cl.n[t] = lim.n[t];
                            cl.k[t] = wp.cand[l.il][t];
                            nmax = std::max(nmax, wp.cand[l.il][t] * g.cand_blk);
                        }
                        index_score(d.iq, d.iw, ks.ik[(size_t) l.dev], g.ix_heads, g.ix_hd, T, nmax, d.cand,
                                    (int) cand_stride(), g.cand_blk, cl, d.scores, ss, s);
                        Rows tr;
                        for (int t = 0; t < T; ++t) {
                            tr.n[t] = wp.cand[l.il][t] * g.cand_blk;
                            tr.k[t] = lim.k[t];
                        }
                        topk(d.scores, ss, T, tr, d.cand, (int) cand_stride(), g.cand_blk, d.topk, (int) topk_stride(), s);
                    } else {
                        index_score(d.iq, d.iw, ks.ik[(size_t) l.dev], g.ix_heads, g.ix_hd, T, clen_max, nullptr, 0, 1,
                                    lim, d.scores, ss, s);
                        if (l.cand_src) {
                            Rows cr;
                            for (int t = 0; t < T; ++t) {
                                cr.n[t] = lim.n[t];
                                cr.k[t] = g.cand_topk;
                            }
                            cand_blocks(d.scores, ss, T, cr, g.cand_blk, d.bm, (long long) bm_stride(), d.cand,
                                        (int) cand_stride(), s);
                        }
                        topk(d.scores, ss, T, lim, nullptr, 0, 1, d.topk, (int) topk_stride(), s);
                    }
                }
            }
            if (l.kv_src && ng > 0) {
                Finish fc;
                fc.rd = g.rd;
                fc.pos = (int) (g_first * R);
                fc.pos_step = R;
                fc.freqs = freqs;
                fc.quant = 2;
                fc.pdst = sr.ckv[(size_t) l.dev] + (size_t) g_first * ckv_rb();
                fc.pdst_stride = (long long) ckv_rb();
                finish(d.latent, ng, HD, HD, fc, s);
                if (!wp.par && !replicate(sr.ckv, sr.h_ckv, sr.ev_ckv, fc.pdst, (size_t) g_first * ckv_rb(),
                                          (size_t) ng * ckv_rb(), l.dev, err))
                    return false;
                if (wp.par && mi == 0 && sr.remote) {   // the new rows for the other groups' readers
                    Xfer x;
                    x.src[0] = fc.pdst;
                    x.dst[0] = sr.x_stage;
                    x.bytes[0] = (size_t) ng * ckv_rb();
                    x.n = 1;
                    if (l.owns_k && srcs[(size_t) l.ik_src].ik[(size_t) l.dev] != nullptr) {
                        x.src[1] = srcs[(size_t) l.ik_src].ik[(size_t) l.dev] + (size_t) g_first * ik_rb();
                        x.dst[1] = sr.x_stage + x_cap() * ckv_rb();
                        x.bytes[1] = (size_t) ng * ik_rb();
                        x.n = 2;
                    }
                    xfer_put(x, sr.x_flag, wp.win, d.xcnt, s);
                }
            }
            if (ng > 0) dump_sub(d, "latent", l.il, p0, ng, d.latent, (size_t) ng * HD * 4);
            dump_sub(d, "topk", l.il, p0, T, d.topk, (size_t) T * topk_stride() * 4);
            for (int t = 0; t < T; ++t) ar.nsel[t] = lim.n[t] > 0 ? wp.topk[l.il][t] : 0;
            ckv = sr.ckv[(size_t) l.dev];
        }
        if (l.mtp) {   // the block's rows (BF16), after the ring's in ext, as every query's selection
            ckv = d.ext + (size_t) g.win * HD;
            ckv_fmt = kKvBf16;
            iota_rows(d.topk, T, T, (int) topk_stride(), s);
        }
        if (NHL > 0) {
            sparse_attn(d.q, d.ext, ckv, d.topk, (int) topk_stride(), ar, l.sink, NHL, HD, T,
                        1.0f / std::sqrt((float) HD), d.o, s, ckv_fmt, 0, &d.attn_scr);
            dump_sub(d, "o", l.il, p0, T, d.o, (size_t) T * HQ * 4);
            Finish fo;
            fo.rd = g.rd;
            fo.pos = (int) p0;
            fo.vpp = NHL;
            fo.freqs = freqs;
            fo.inverse = 1;
            fo.quant = 1;
            finish(d.o, T * NHL, HD, HD, fo, s);
            dump_sub(d, "o_fin", l.il, p0, T, d.o, (size_t) T * HQ * 4);
            x3::MvJob j[16];
            const int per = HQ / OG;
            for (int gi = 0; gi < OG; ++gi)
                j[gi] = job(l.wo_a[gi], d.o + (size_t) gi * per, d.oa + (size_t) gi * g.o_lora, T, HQ, (size_t) OG * g.o_lora);
            if (!mv_n(d, j, OG, err)) return false;
            if (!mv(d, {job(l.wo_b, d.oa, d.ao, T, (size_t) OG * g.o_lora, D)}, err)) return false;
        } else CK(cudaMemsetAsync(d.ao, 0, (size_t) T * D * sizeof(*d.ao), s));   // (no heads: nothing to add)
        dump_sub(d, "ao", l.il, p0, T, d.ao, (size_t) T * D * 4);
        if (nm > 1) allreduce(d.ao, T * D, ag, mi, ++d.ar_seq, d.xcnt, s);
        hc_post(d.ao, d.h, d.a_post, d.a_comb, D, H, T, d.h2, s);
        std::swap(d.h, d.h2);
        if (dump_l != nullptr && mi == 0) dump_layer(d, d.h, 1000 + l.il, p0, T);   // (DS4_DUMP_L: after the attention)
        dump_sub(d, "h_attn", l.il, p0, T, d.h, (size_t) T * H * D * 4);
        prof_mark(d, 1);
        // the MoE
#if defined(STRATA_METAL)
        hc_mix_split(d.h, l.hcf_fn, H * D, (2 + H) * H, T, g.eps, d.mix, l.hcf_scale, l.hcf_base, H,
                     g.sinkhorn, g.hc_eps, d.f_pre, d.f_post, d.f_comb, s);
#else
        hc_mix_split(d.h, l.hcf_fn, H * D, (2 + H) * H, T, g.eps, d.mix, d.hccnt, l.hcf_scale, l.hcf_base, H, g.sinkhorn, g.hc_eps,
                     d.f_pre, d.f_post, d.f_comb, s);
#endif
        hc_pre_norm(d.h, d.a_pre, l.ffn_norm, D, H, T, g.eps, d.x, s);
        dump_sub(d, "f_pre", l.il, p0, T, d.f_pre, (size_t) T * 8 * 4);
        dump_sub(d, "f_post", l.il, p0, T, d.f_post, (size_t) T * 8 * 4);
        dump_sub(d, "f_comb", l.il, p0, T, d.f_comb, (size_t) T * 64 * 4);
        dump_sub(d, "ffn_x", l.il, p0, T, d.x, (size_t) T * D * 4);
        if (wp.async) {
            // the routing goes to the service thread through the mailbox (a group's lead publishes it, the members
            // make the same plan) while the device runs the shared expert and the VRAM experts (from the plan the
            // router made), and waits for the answer only before the experts' sum
            gemv_f32(l.gate_w, d.x, l.n_exp, D, T, d.glog, 1024, s);
            // the learner (la_win: a decode token): this layer's label, and the next layers' logits corrected before they pick
            const bool la_lay = la_win && !l.mtp && mi == 0;
            if (la_lay) la_stage(d, l, s);
            const unsigned sq = wp.seq[l.il];
            const int slot = (int) (sq % kRing);
            const bool lead = mi == 0;
            int na[3] = {0, 0, 0};   // lookahead: the next layers' guesses (their gate on this FFN input), published below
            AheadJobs fuse_jobs;     // (DS4_FUSE_ROUTE: this layer's route_ahead calls, at most kAheadJobs)
            const int a_max = la_lay && la_ahead2 && ahead_mode > 0 ? 2 : std::min(2, ahead_mode);   // (DS4_LA_AHEAD2: the learner's 2-ahead row too)
            for (int a = 1; lead && a <= a_max; ++a) {
                const Layer* nx = ahead_layer(L0, a);
                if (nx == nullptr) break;
                const int m = a == 1 ? std::max(1, std::min(kAhead1, nx->k_exp + ahead_extra)) : std::min(kPicks, nx->k_exp);
                float* gl = d.glog_a + (size_t) (a - 1) * kWin * 1024;
                if (!la_lay) gemv_f32(nx->gate_w, d.x, nx->n_exp, D, T, gl, 1024, s);   // (normed with the next layer's FFN
                                                                         // weights instead: the same hit rate)
                const RouteMask nrm = route_mask_of(*nx);   // (DS4_MASK: the guesses follow the layer's mask)
                if (fuse_route_on) {   // (DS4_FUSE_ROUTE: collected, launched together below)
                    fuse_jobs.j[fuse_jobs.n++] = AheadJob{gl, nx->gate_bias, nx->n_exp, m, (a - 1) * kAhead1, nrm};
                } else {
                    route_ahead(gl, nx->gate_bias, nx->n_exp, m, T, reqs + slot, (a - 1) * kAhead1, s, &nrm);
                }
                na[a - 1] = m;
            }
            // the learner's 4-layers-ahead guesses (row 2 of glog_a, corrected by la_stage) for the read-ahead: their reads start three
            // layers before the 1-ahead ones would
            if (lead && la_lay && ahead_mode > 0 && la_tail_read > 0)
                if (const Layer* n4 = ahead_layer(L0, 4)) {
                    const int m = std::min(kPicks, n4->k_exp);
                    const RouteMask n4m = route_mask_of(*n4);
                    if (fuse_route_on)
                        fuse_jobs.j[fuse_jobs.n++] = AheadJob{d.glog_a + (size_t) 2 * kWin * 1024, n4->gate_bias, n4->n_exp, m, kAhead1 + kPicks, n4m};
                    else
                        route_ahead(d.glog_a + (size_t) 2 * kWin * 1024, n4->gate_bias, n4->n_exp, m, T, reqs + slot, kAhead1 + kPicks, s, &n4m);
                    na[2] = m;
                }
            fuse_ahead_launch(fuse_jobs, T, reqs + slot, s);   // (DS4_FUSE_ROUTE: the collected guesses in one launch, else the separate calls)
            // DS4_PCIE_BALANCE: this use may take the PCIe lane (decode token, the routed MoE path, the lead member); the staging of its parity must be
            // free (the last use's MoE ended) and the copy queue short - else nothing is marked. need is written by the route either way.
            PcieRoute pr;
            const bool pc_try = pcie_on && T == 1 && moe_token_path && lead && !l.mtp && mi == 0 && nm == 1;
            bool pc_allowed = false;
            const int pc_par = l.il & 1;
            cudaEvent_t pc_t1 = nullptr;
            size_t pc_slot = 2 * (size_t) kPcSlots;   // (the dummy cycles slot when the use takes no PCIe lane)
            if (pc_try) {
                pr.need = pc_need;
                bool room = false;
                {
                    std::lock_guard<std::mutex> qk(pc_qmu);   // (the copies' own queue: copies are never dropped, so a full one means no use)
                    room = pc_q.size() < 64;
                }
                const bool staging_free = pc_last[pc_par] == nullptr || cudaEventQuery(pc_last[pc_par]) == cudaSuccess;
                if (room && staging_free) {
                    pc_allowed = true;
                    pr.allow = 1;
                    pr.el = pc_el + (size_t) l.il * pc_nexp;
                    pr.mt = pc_mt + (size_t) l.il * 9;
                    pr.stage = (unsigned long long) (uintptr_t) (pc_stage + (size_t) pc_par * kPicks * pc_blob);
                    pr.blob = (unsigned) pc_blob;
                    PcUse u;
                    u.layer = l.il;
                    u.par = pc_par;
                    u.seq = sq;
                    u.idx = (size_t) (pc_use[pc_par] % kPcSlots);
                    ++pc_use[pc_par];
                    u.prev = pc_last[pc_par];
                    (void) cudaEventCreate(&u.t0);
                    (void) cudaEventCreate(&u.t1);
                    (void) cudaEventRecord(u.t0, s);
                    pc_t1 = u.t1;
                    pc_last[pc_par] = u.t1;
                    pc_slot = (size_t) pc_par * kPcSlots + u.idx;
                    std::lock_guard<std::mutex> lk(pc_mu);
                    pc_uses.push_back(u);
                }
            }
            const RouteMask rmp = route_mask_of(l);   // (DS4_MASK: the trunk layer's mask; none when off)
            const bool lrn = learn_on && T == 1 && !l.mtp && !standin_bypass;   // (DS4_STANDIN_LEARN: the layer's pair table and record)
            const bool mlv = mask_learn_on && T == 1 && !l.mtp && !standin_bypass;   // (DS4_MASK=learn: this layer's replaced picks)
            SubfitRoute sfr;   // Q1 (DS4_SUBFIT): the first pass banks its layer input; the apply reads the fit table and writes the picks' slots
            if (lrn && sf_on) {
                if (learn_pass == 1) sfr.xbank = d_sf_xs + (size_t) l.il * g.dim;
                if (sf_apply && !learn_observe) {
                    sfr.fit = d_sf_lut + (size_t) l.il * g.n_exp * g.n_exp;
                    sfr.slot = d_sf_slot + (size_t) l.il * kPicks;
                    sfr.cnt = d_sf_cnt;
                }
            }
            route_publish(d.glog, l.gate_bias, l.n_exp, l.k_exp, T, g.route_scale, l.vram_tab, d.x, D, d.ridx, d.rw,
                          d.plan_ptr, lead ? reqs + slot : nullptr, sq, s, l.gate_bias_vl, l.mtp ? 0u : wp.vl, na[0],
                          // (the flip re-check's exact re-run, standin_bypass, runs without the mask too: 6 Nov review - it was masked)
                          na[1], na[2], T == 1 && !l.mtp && !standin_bypass ? d_standin : nullptr, &pr, standin_bypass ? nullptr : &rmp,
                          lrn && !learn_observe ? d_pair_c + (size_t) l.il * g.n_exp * g.n_exp : nullptr, lrn ? d_cap_rec + (size_t) 4 * l.il : nullptr,
                          lrn && bal_on ? d_pair_err + (size_t) l.il * g.n_exp * g.n_exp : nullptr,   // (stand-ins: decode tokens of the trunk only)
                          mlv ? d_mev : nullptr, l.il, l.il == 0,   // (DS4_MASK=learn: the first trunk layer resets the token's list)
                          mlv ? d_mcost : nullptr, mlv ? l.il : -1,   // (DS4_MASK_RESIDENT: this layer's off-card picks, on the same tokens)
                          fuse_route_on, lrule != nullptr && lrule->sub_on() && T == 1 && !l.mtp && !standin_bypass ? lrule->budget_mult(l.il) : 1.0f,   // (DS4_LAYER_SUB)
                          lrn && sf_on ? &sfr : nullptr);
            if (fuse_route_on) fuse_publish_note(lead && T == 1, lead && l.il == 0 && !l.mtp);   // (T == 1 with a request: the publish launch folded into the router's)
            if (!mv(d, {job(l.s1, d.x, d.sg, T, D, FF), job(l.s3, d.x, d.su, T, D, FF)}, err)) return false;
            swiglu(d.sg, d.su, T * FF, g.lim, d.sh, s);
            if (!mv(d, {job(l.s2, d.sh, d.sh_out, T, FF, D)}, err)) return false;
            prof_mark(d, 2);
            const x3::ExpertLayout& lay = nm > 1 ? l.hlay : l.lay;
            if (T == 1 && moe_token_path) {
                x3::MoeArgs ma;
                ma.plan_ptr = d.plan_ptr;
                ma.plan_w = d.rw;
                ma.cpu_part = lead ? resps[slot].part[0] : nullptr;
                ma.cpu_flag = lead ? &resps[slot].cpu[0] : nullptr;
                ma.lay = lay;
                ma.k = l.k_exp;
                ma.n_embd = D;
                ma.n_ff = FF;
                ma.limit = g.lim;
                const bool mx = lay.fmt == gg::kFmtMXFP4;
                if (zc_stage_buf != nullptr && l.zc_tab != nullptr)   // (the store's experts copied to VRAM at the PCIe rate first)
                    zc_stage(d.plan_ptr, d.ridx, l.zc_tab, l.k_exp, zc_stage_buf, zc_stride, l.blob, s);
                // DS4_TLOG2: the expert stage's three host spans (gate/up issue, the CPU-lane wait, down issue)
                static const bool tlog2 = ds4_dbg("DS4_TLOG2");
                static double t_moe_gu = 0, t_moe_wait = 0, t_moe_dn = 0; static long t_moe_n = 0; static bool t_moe_reg = false;
                if (tlog2 && !t_moe_reg) {
                    t_moe_reg = true;
                    std::atexit([] {
                        std::fprintf(stderr, "tlog2: %ld stages | host ms a stage: gate_up %.2f  cpu_wait %.2f  down %.2f\n",
                                     t_moe_n, t_moe_n ? t_moe_gu / (double) t_moe_n : 0.0,
                                     t_moe_n ? t_moe_wait / (double) t_moe_n : 0.0,
                                     t_moe_n ? t_moe_dn / (double) t_moe_n : 0.0);
                    });
                }
                const double m0 = tlog2 ? now_ms() : 0.0;
                if (pc_try) wait_pcie(pc_need, &pc_done[pc_par], sq, pc_wait + pc_slot, pc_err, pc_maxcyc, s);   // (the PCIe copies' flag, before the gate_up reads them)
                if (mx) gg::moe_gate_up(ma, d.x, d.xg, s);
                else x3::moe_gate_up(ma, d.x, d.xg, s);
                const double m1 = tlog2 ? now_ms() : 0.0;
                prof_mark(d, 3);
                if (lead) wait_seq(&resps[slot].seq, sq, s);
                const double m2 = tlog2 ? now_ms() : 0.0;
                prof_mark(d, 4);
                // DS4_STANDIN_LEARN, first pass: the layer's per-slot down outputs go to its own slice of d_ys (no copy afterwards: a
                // re-check's sample reads the slice; 6 Nov - a copy kernel per layer on every token was the learner's only per-token cost)
                const bool bank = learn_pass == 1 && mx && !l.mtp && l.il < g.nl;
                if (bank) gg::moe_part_override(d_ys + (size_t) l.il * kPicks * g.dim);
                // DS4_FUSE_LEARN: the re-run's y_e copy rides moe_down's combine kernel (no capture launch of its own)
                const bool cap2 = learn_pass == 2 && mx && !l.mtp && l.il < g.nl;
                const bool tap = cap2 && fuse_learn_on;
                if (tap) gg::moe_learn_tap(d_want + l.il, d_ye + (size_t) l.il * g.dim);
                // Q1: a layer with fitted pairs computes the token's features once, and its combine corrects the picks the route marked
                const bool sfa = sfr.slot != nullptr && mx && sf && sf->fit_count(l.il) > 0;
                if (sfa) {
                    subfit_z(d.x, d_sf_A + (size_t) l.il * sf->config().rank * g.dim, sfr.slot, kPicks, g.dim, sf->config().rank, d_sf_z, s);
                    gg::moe_subfit(sfr.slot, d_sf_z, d_sf_B, d_sf_c, sf->config().rank);
                }
                if (mx) gg::moe_down(ma, d.xg, d.sh_out, d.moe_out, s);
                else x3::moe_down(ma, d.xg, d.sh_out, d.moe_out, s);
                if (sfa) gg::moe_subfit(nullptr, nullptr, nullptr, nullptr, 0);
                if (tap) {
                    gg::moe_learn_tap(nullptr, nullptr);
                    fuse_learn_saved.fetch_add(1, std::memory_order_relaxed);
                }
                if (bank) gg::moe_part_override(nullptr);
                if (cap2 && !tap) learn_capture(l.il, s);   // (the re-run only: its true expert's output)
                if (tlog2) { t_moe_gu += m1 - m0; t_moe_wait += m2 - m1; t_moe_dn += now_ms() - m2; ++t_moe_n; }
                if (pc_allowed) (void) cudaEventRecord(pc_t1, s);   // (DS4_PCIE_BALANCE: this use's end: the next use of the parity waits for it)
            } else {   // each distinct expert read once for the window's tokens
                gf::MoeWin mw;
                mw.plan_ptr = d.plan_ptr;
                mw.T = T;
                mw.k = l.k_exp;
                mw.grp_ptr = d.grp_ptr;
                mw.grp_start = d.grp_start;
                mw.grp_ent = d.grp_ent;
                mw.n_groups = d.n_groups;
                gf::moe_win_group(mw, s);
                x3::WinArgs wa;
                wa.grp_ptr = d.grp_ptr;
                wa.grp_start = d.grp_start;
                wa.grp_ent = d.grp_ent;
                wa.n_groups = d.n_groups;
                wa.plan_ptr = d.plan_ptr;
                wa.plan_w = d.rw;
                wa.cpu_part = lead ? &resps[slot].part[0][0] : nullptr;
                wa.cpu_stride = kMaxDim;
                wa.cpu_flag = lead ? resps[slot].cpu : nullptr;
                wa.wait_ptr = lead ? &resps[slot].seq : nullptr;
                wa.wait_val = sq;
                wa.x = d.x;
                wa.x_stride = (size_t) D;
                wa.h = d.xg;
                wa.part = d.ed;
                wa.sh_out = d.sh_out;
                wa.out = d.moe_out;
                wa.out_stride = (size_t) D;
                wa.lay = lay;
                wa.T = T;
                wa.k = l.k_exp;
                wa.n_embd = D;
                wa.n_ff = FF;
                wa.limit = g.lim;
                if (!(lay.fmt == gg::kFmtMXFP4 ? gg::win_experts(wa, s) : x3::win_experts(wa, s))) {
                    err = "exl3 win_experts failed";
                    return false;
                }
            }
            if (lead) st.experts += (int64_t) T * l.k_exp;
            if (nm > 1) allreduce(d.moe_out, T * D, ag, mi, ++d.ar_seq, d.xcnt, s);
            hc_post(d.moe_out, d.h, d.f_post, d.f_comb, D, H, T, d.h2, s);
            std::swap(d.h, d.h2);
            CK(cudaMemcpyAsync(d.pre, d.f_pre, (size_t) T * 8 * 4, cudaMemcpyDeviceToDevice, s));
            prof_mark(d, 5);
            return true;
        }
        if (nm > 1) {
            err = "a tensor-parallel layer on the host-routed path";
            return false;
        }
        // (glog rows are 1024 apart: route reads them so)
        static const bool phases = ds4_dbg("DS4_PHASES");   // debugging: where a decode layer's host time goes
        static double ph[8] = {0}, ph_prev = 0; static long ph_n = 0;
        const double ph0 = phases ? now_ms() : 0.0;
        gemv_f32(l.gate_w, d.x, l.n_exp, D, T, d.glog, 1024, s);
        VlBits vb = {};
        vb.w[0] = l.mtp ? 0u : wp.vl;
        const RouteMask rmr = route_mask_of(l);   // (DS4_MASK: the trunk layer's mask; none when off)
        route(d.glog, l.gate_bias, l.n_exp, l.k_exp, T, g.route_scale, d.ridx, d.rw, s, l.gate_bias_vl,
              vb.w[0] != 0 ? &vb : nullptr, &rmr);
        CK(cudaMemcpyAsync(h_idx, d.ridx, (size_t) T * kPicks * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(h_w, d.rw, (size_t) T * kPicks * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(h_x, d.x, (size_t) T * D * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaEventRecord(d.ev, s));
        // the shared expert while the host looks at the picks
        if (!mv(d, {job(l.s1, d.x, d.sg, T, D, g.ff), job(l.s3, d.x, d.su, T, D, g.ff)}, err)) return false;
#if defined(STRATA_METAL)
        int la_n = 0;   // the next layers' guessed picks (their gate on this FFN input), on the GPU: a gemv and a route a layer
        if (T == 1 && la_enabled()) {
            for (int a = 1; a <= la_depth(); ++a) {
                const int il = l.il + a;
                if (il >= g.nl) break;
                const Layer& nx = L[(size_t) il];
                if (nx.nm != 1 || nx.lay.fmt != gg::kFmtMXFP4 || nx.gate_bias == nullptr || nx.gate_w == nullptr) break;
                gemv_f32(nx.gate_w, d.x, nx.n_exp, D, 1, d.glog_a + (size_t) (a - 1) * kWin * 1024, 1024, s);
                route(d.glog_a + (size_t) (a - 1) * kWin * 1024, nx.gate_bias, nx.n_exp, nx.k_exp, 1, g.route_scale, d.ridx_a + (a - 1) * kPicks,
                      d.rw_a + (a - 1) * kPicks, s, nullptr, nullptr);
                CK(cudaMemcpyAsync(h_idx_a + (a - 1) * kPicks, d.ridx_a + (a - 1) * kPicks, (size_t) kPicks * 4, cudaMemcpyDeviceToHost, s));
                la_n = a;
            }
            if (la_n > 0) CK(cudaEventRecord(d.ev2, s));
        }
#endif
        if (ds4_dbg("DS4_DBG_MOE")) { dbg_nf("x", l.il, d.x, (size_t) T * D); dbg_nf("sg", l.il, d.sg, (size_t) T * g.ff); dbg_nf("su", l.il, d.su, (size_t) T * g.ff);
            std::fprintf(stderr, "DBG s1 fmt=%d K=%d k=%d n=%d ld=%d raw=%p\n", l.s1.fmt, l.s1.K, l.s1.k, l.s1.n, l.s1.ld, (void*) l.s1.raw); }
        swiglu(d.sg, d.su, T * g.ff, g.lim, d.sh, s);
        if (ds4_dbg("DS4_DBG_MOE")) dbg_nf("sh", l.il, d.sh, (size_t) T * g.ff);
        if (!mv(d, {job(l.s2, d.sh, d.sh_out, T, g.ff, D)}, err)) return false;
        const double tw = now_ms();
        CK(cudaEventSynchronize(d.ev));
        st.gpu_wait_ms += now_ms() - tw;
        const double ph2 = phases ? now_ms() : 0.0;
        dump_sub(d, "glog", l.il, p0, T, d.glog, (size_t) T * 1024 * 4);
        dump_sub_host("ridx", l.il, p0, T, h_idx, (size_t) T * kPicks * 4);
        dump_sub_host("rw", l.il, p0, T, h_w, (size_t) T * kPicks * 4);
        dump_sub(d, "sh_out", l.il, p0, T, d.sh_out, (size_t) T * D * 4);
        // the picks by expert: the VRAM ones' rows (gathered inputs, one GEMV per matrix for all their tokens), the
        // CPU lane's entries
        Combine cm;
        Gather ga;
        uint32_t* pr = prof.data() + (size_t) l.il * g.n_exp;
        int vex[kWin * kPicks], vrow0[kWin * kPicks], vn[kWin * kPicks];
        int nvex = 0, nrows = 0;
        std::vector<Ent> ents;
        std::vector<std::pair<int, float>> cpu_rows;   // slot -> (token, weight)
        std::vector<std::vector<std::pair<int, int>>> per((size_t) l.n_exp);   // expert -> (token, pick)
        for (int t = 0; t < T; ++t) {
            cm.n[t] = 0;
            cm.cpu[t] = 0;
            for (int i = 0; i < l.k_exp; ++i) {
                const int e = h_idx[t * kPicks + i];
                if (e < 0 || e >= l.n_exp) {
                    err = "router picked expert " + std::to_string(e) + " (layer " + std::to_string(l.il) + ", token " + std::to_string(t) + ", pick " + std::to_string(i) + ", of " + std::to_string(l.k_exp) + ")";
                    return false;
                }
                // (a non-finite gate input: route_kernel then gave a valid pick but a NaN weight - the layer's output would be
                //  garbage; said here, where the picks are on the host anyway, instead of a request that answers nonsense)
                if (!std::isfinite(h_w[t * kPicks + i])) {
                    err = "the router's weight is not finite (layer " + std::to_string(l.il) + ", token " + std::to_string(t) + ", pick " + std::to_string(i) + "): the gate's input went NaN or infinite";
                    return false;
                }
                ++pr[e];
                l.heat[(size_t) e] += 1.0f;
                if (l.slot[(size_t) e] < 0) l.cpu_hits.push_back(e);
                if (xs_any && !l.mtp && l.il < g.nl && xs_count.load(std::memory_order_acquire)) {   // (DS4_CROSS_SWAP / DS4_SLOT_SHARE; this path skips nothing)
                    xs_pick[(size_t) l.il].fetch_add(1, std::memory_order_relaxed);
                    if (l.slot[(size_t) e] < 0) xs_miss[(size_t) l.il].fetch_add(1, std::memory_order_relaxed);
                }
                per[(size_t) e].push_back({t, i});
            }
        }
        int nslots = 0;
        for (int e = 0; e < l.n_exp; ++e) {
            const auto& pe = per[(size_t) e];
            if (pe.empty()) continue;
#if defined(STRATA_METAL)
            const bool on_gpu = l.slot[(size_t) e] >= 0 || (T == 1 && zc_try(l, e));
#else
            const bool on_gpu = l.slot[(size_t) e] >= 0;
#endif
            if (on_gpu) {
                vex[nvex] = e;
                vrow0[nvex] = nrows;
                vn[nvex] = (int) pe.size();
                for (const auto& tp : pe) {
                    ga.src[nrows] = tp.first;
                    const int t = tp.first;
                    cm.row[t][cm.n[t]] = nrows;
                    cm.w[t][cm.n[t]] = h_w[t * kPicks + tp.second];
                    ++cm.n[t];
                    ++nrows;
                }
                ++nvex;
            } else {
                for (size_t a = 0; a < pe.size(); a += (size_t) ent_cap(l)) {
                    Ent en;
                    en.e = e;
                    en.slot0 = nslots;
                    en.n = (int) std::min<size_t>((size_t) ent_cap(l), pe.size() - a);
                    for (int i = 0; i < en.n; ++i) {
                        en.tok[i] = pe[a + (size_t) i].first;
                        cpu_rows.push_back({pe[a + (size_t) i].first, h_w[pe[a + (size_t) i].first * kPicks + pe[a + (size_t) i].second]});
                        cm.cpu[en.tok[i]] = 1;
                    }
                    nslots += en.n;
                    ents.push_back(en);
                }
            }
        }
        st.experts += (int64_t) T * l.k_exp;
        st.cpu_experts += nslots;
#if defined(STRATA_METAL)
        if (T == 1) lookahead_prefetch(l, d.ev2, la_n, ents);
#endif
        if (nrows > 0) {
            gather_rows(d.x, ga, nrows, D, d.xe, s);
            dump_sub(d, "xe", l.il, p0, nrows, d.xe, (size_t) nrows * D * 4);
            if (dump_s != nullptr) { std::vector<int> vmap; for (int i = 0; i < nvex; ++i) { vmap.push_back(vex[i]); vmap.push_back(vrow0[i]); vmap.push_back(vn[i]); }
              dump_sub_host("vmap", l.il, p0, nvex, vmap.data(), vmap.size() * 4); }
            x3::MvJob j[2 * kWin * kPicks];
            int nj = 0;
            for (int i = 0; i < nvex; ++i) {
                const auto& vm = l.vm[(size_t) vex[i]];
                j[nj++] = job(vm[0], d.xe + (size_t) vrow0[i] * D, d.xg + (size_t) vrow0[i] * g.ff, vn[i], D, g.ff);
                j[nj++] = job(vm[1], d.xe + (size_t) vrow0[i] * D, d.xu + (size_t) vrow0[i] * g.ff, vn[i], D, g.ff);
            }
            if (!mv_n(d, j, nj, err)) return false;
            dump_sub(d, "xg", l.il, p0, nrows, d.xg, (size_t) nrows * g.ff * 4);
            dump_sub(d, "xu", l.il, p0, nrows, d.xu, (size_t) nrows * g.ff * 4);
            swiglu(d.xg, d.xu, nrows * g.ff, g.lim, d.xhh, s);
            dump_sub(d, "xhh", l.il, p0, nrows, d.xhh, (size_t) nrows * g.ff * 4);
            nj = 0;
            for (int i = 0; i < nvex; ++i)
                j[nj++] = job(l.vm[(size_t) vex[i]][2], d.xhh + (size_t) vrow0[i] * g.ff, d.ed + (size_t) vrow0[i] * D,
                              vn[i], g.ff, D);
            if (!mv_n(d, j, nj, err)) return false;
            dump_sub(d, "ed", l.il, p0, nrows, d.ed, (size_t) nrows * D * 4);
        }
        const double ph3 = phases ? now_ms() : 0.0;
        if (!ents.empty()) {
            const double tc = now_ms();
#if defined(STRATA_METAL)
            ds4_metal_kick();   // (the VRAM experts run on the GPU while the CPU lane works)
            ds4_busy_begin();   // (and the GPU is kept out of its idle clocks until the lane is done)
#endif
            static const bool skip_cpu = ds4_dbg("DS4_SKIP_CPU");   // (timing only: the CPU lane's experts left out)
            if (!skip_cpu) cpu_experts(l, h_x, ents);
            else if (ds4_dbg("DS4_FAKE_CPU_US")) std::this_thread::sleep_for(std::chrono::microseconds(std::atoi(std::getenv("DS4_FAKE_CPU_US"))));   // (timing only)
#if defined(STRATA_METAL)
            ds4_busy_end();
#endif
            std::fill(h_part, h_part + (size_t) T * D, 0.0f);
            for (int sl = 0; sl < nslots; ++sl) {
                float* o = h_part + (size_t) cpu_rows[(size_t) sl].first * D;
                const float wv = cpu_rows[(size_t) sl].second;
                const float* y = c_yd.data() + (size_t) sl * D;
                for (int e = 0; e < D; ++e) o[e] += wv * y[e];
            }
            if (ds4_dbg("DS4_CPU_LOG")) { static double ms = 0; static long calls = 0, exps = 0; static bool reg = false;
              ms += now_ms() - tc; ++calls; exps += (long) ents.size();
              if (ds4_dbg("DS4_CPU_LOG") && !reg) { reg = true; std::atexit([] { std::fprintf(stderr, "cpu lane calls: %ld, experts %ld, %.1f ms (%.3f ms a call, %.3f ms an expert)%c", calls, exps, ms, ms / (double) calls, ms / (double) exps, 10); }); }
              (void) 0; (void) ms; }
            st.cpu_ms += now_ms() - tc;
            dump_sub_host("cpu_part", l.il, p0, T, h_part, (size_t) T * D * 4);
            CK(cudaMemcpyAsync(d.cpu_part, h_part, (size_t) T * D * 4, cudaMemcpyHostToDevice, s));
        }
        combine(d.ed, ents.empty() ? nullptr : d.cpu_part, d.sh_out, cm, T, D, d.moe_out, s);
        dump_sub(d, "moe_out", l.il, p0, T, d.moe_out, (size_t) T * D * 4);
        if (ds4_dbg("DS4_DBG_MOE")) {
            float hp = 0.0f;
            for (size_t i = 0; i < (size_t) T * D; ++i) hp = std::max(hp, std::fabs(h_part[i]));
            std::fprintf(stderr, "DBG moe il=%d T=%d vram_rows=%d cpu_slots=%d max|h_part|=%.4g", l.il, T, nrows, nslots, (double) hp);
            dbg_nf("moe_out", l.il, d.moe_out, (size_t) T * D);
            dbg_nf("sh_out", l.il, d.sh_out, (size_t) T * D);
        }
        hc_post(d.moe_out, d.h, d.f_post, d.f_comb, D, H, T, d.h2, s);
        std::swap(d.h, d.h2);
        dump_sub(d, "h_out", l.il, p0, T, d.h, (size_t) T * H * D * 4);
        if (dump_l != nullptr && mi == 0) dump_layer(d, d.h, l.il, p0, T);   // (post-layer residual, as the chunk path writes it)
        CK(cudaMemcpyAsync(d.pre, d.f_pre, (size_t) T * 8 * 4, cudaMemcpyDeviceToDevice, s));
        if (phases && T == 1) {
            const double ph4 = now_ms();
            ph[0] += ph2 - ph0; ph[1] += ph3 - ph2; ph[2] += ph4 - ph3; if (ph_prev > 0 && ph0 - ph_prev < 5.0) ph[3] += ph0 - ph_prev; ph_prev = ph4; ++ph_n;
            static bool reg = false;
            if (!reg) { reg = true; std::atexit([] { std::fprintf(stderr, "phases per layer call (%ld): route enqueue + shared expert + wait %.3f ms, routing analysis + GPU experts enqueue %.3f ms, CPU lane + combine + hc_post %.3f ms, attention enqueue %.3f ms%s", ph_n, ph[0] / ph_n, ph[1] / ph_n, ph[2] / ph_n, ph[3] / ph_n, "\n"); }); }
        }
        // (h_part / h_x are written again only after the next layer's route has synchronized, which follows these)
        return true;
    }

    int sample(float temperature, float top_p, int top_k, float min_p, uint64_t seed, uint64_t counter) {
        Dev& d = devs[(size_t) head_dev];
        cudaSetDevice(d.id);
        strata::dsv41k::SamplerParams sp;
        sp.temperature = temperature;
        sp.greedy = temperature <= 0.0f;
        sp.top_p = top_p;
        sp.top_k = top_k;
        sp.min_p = min_p;
        sp.seed = seed;
        sp.counter = counter;
        strata::dsv41k::sample_tokens(d.logits + (size_t) std::max(0, n_logits - 1) * g.vocab, 1, g.vocab, nullptr, 0,
                                       sp, d.tok, d.st);
        int t = -1;
#if defined(STRATA_METAL)
        ds4_metal_flush();   // (a host read of a device result: commit the batched dispatches first)
#endif
        cudaMemcpyAsync(&t, d.tok, 4, cudaMemcpyDeviceToHost, d.st);
        cudaStreamSynchronize(d.st);
        return t;
    }

    bool logits(std::vector<float>& out) {
        if (logits_all) {
            out = chunk_logits;
            return true;
        }
        Dev& d = devs[(size_t) head_dev];
        cudaSetDevice(d.id);
        out.resize((size_t) std::max(1, n_logits) * g.vocab);
#if defined(STRATA_METAL)
        ds4_metal_flush();   // (a host read of a device result: commit the batched dispatches first)
#endif
        return cudaMemcpy(out.data(), d.logits, out.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    }

    // DS4_PLACE_BY_MISS: the counters, and the next start's weights from the file the last run saved.  That file holds the
    // run's weights (w0), a settled flag, and its picks and misses per trunk layer.  A layer whose misses per pick (ratio r to the
    // mean) is further than kPlaceDead from level gets w0 x r^kPlaceAlpha: a damped step whose fixed point is equal miss rates.  When
    // every layer is level the weights SETTLE (frozen, flagged in the file); a settled layout wakes only when a layer's miss rate under
    // it is further than kPlaceWake from the mean.  Whole-or-nothing: a file that does not read in full is ignored.
    void pl_setup(int nl) {
        const char* v = std::getenv("DS4_PLACE_BY_MISS");
        pl_on = v != nullptr && std::atoi(v) != 0 && !o.profile.empty() && nl > 0;   // (OFF by default: its weights did not settle - DS4_PLACE_BY_VALUE replaces it)
        if (!pl_on) return;
        pl_pick = std::vector<std::atomic<uint64_t>>((size_t) nl);
        pl_miss = std::vector<std::atomic<uint64_t>>((size_t) nl);
        for (size_t l = 0; l < (size_t) nl; ++l) {
            pl_pick[l].store(0, std::memory_order_relaxed);
            pl_miss[l].store(0, std::memory_order_relaxed);
        }
        pl_path = o.profile + ".by-miss";
        std::vector<float> w0((size_t) nl, 1.0f);
        std::vector<uint64_t> pkc((size_t) nl, 0), msc((size_t) nl, 0);
        bool file_settled = false;
        pl_settled = false;
        if (std::FILE* f = std::fopen(pl_path.c_str(), "rb")) {
            uint32_t mg = 0, n = 0;
            bool ok = std::fread(&mg, 4, 1, f) == 1 && std::fread(&n, 4, 1, f) == 1 && (mg == kPlaceMagic || mg == kPlaceMagic2) && n == (uint32_t) nl;
            uint32_t was_settled = 0;
            if (ok && mg == kPlaceMagic2) ok = std::fread(&was_settled, 4, 1, f) == 1;
            file_settled = ok && was_settled != 0;
            ok = ok && std::fread(w0.data(), 4, (size_t) nl, f) == (size_t) nl;
            ok = ok && std::fread(pkc.data(), 8, (size_t) nl, f) == (size_t) nl;
            ok = ok && std::fread(msc.data(), 8, (size_t) nl, f) == (size_t) nl;
            std::fclose(f);
            if (!ok) {
                std::fill(w0.begin(), w0.end(), 1.0f);
                std::fill(pkc.begin(), pkc.end(), uint64_t{0});
                std::fill(msc.begin(), msc.end(), uint64_t{0});
            }
            pl_loaded = ok;
        }
        pl_w = w0;
        if (!pl_loaded) {   // (the first start, or a file that does not read in full: the uniform split this start, and the run's counts are saved)
            std::fprintf(stderr, "ds4 place-by-miss (DS4_PLACE_BY_MISS=1): no usable %s: uniform placement this start; the run's misses are saved there\n", pl_path.c_str());
            return;
        }
        double sum = 0.0;
        int k = 0;
        for (int l = 0; l < nl; ++l)
            if (pkc[(size_t) l] >= kPlaceMinPicks) {
                sum += (double) msc[(size_t) l] / (double) pkc[(size_t) l];
                ++k;
            }
        if (k == 0 || sum <= 0.0) return;   // (no layer with enough picks, or none missed: the weights stay)
        const double mean = sum / k;
        double dev = 0.0;   // the largest distance of a layer's miss rate from the mean, under the layout the file's run used
        for (int l = 0; l < nl; ++l)
            if (pkc[(size_t) l] >= kPlaceMinPicks)
                dev = std::max(dev, std::fabs(((double) msc[(size_t) l] / (double) pkc[(size_t) l]) / mean - 1.0));
        if (file_settled) {
            if (dev <= kPlaceWake) {   // still level under the settled layout: the weights stay as they are
                pl_settled = true;
                std::fprintf(stderr, "ds4 place-by-miss: settled layout kept (every layer's miss rate within %.0f%% of the mean, wake at %.0f%%)\n", 100.0 * dev, 100.0 * kPlaceWake);
                return;
            }
            std::fprintf(stderr, "ds4 place-by-miss: woke (a layer's miss rate is %.0f%% from the mean under the settled layout): learning again\n", 100.0 * dev);
        }
        int moved = 0;
        for (int l = 0; l < nl; ++l) {
            if (pkc[(size_t) l] < kPlaceMinPicks) continue;   // (a layer without enough picks keeps its weight)
            const double r = ((double) msc[(size_t) l] / (double) pkc[(size_t) l]) / mean;
            if (std::fabs(r - 1.0) <= kPlaceDead) continue;   // (level enough: left alone)
            pl_w[(size_t) l] = (float) std::min(kPlaceWeightHi, std::max(kPlaceWeightLo, (double) w0[(size_t) l] * std::pow(r, kPlaceAlpha)));
            ++moved;
        }
        if (moved == 0) {
            pl_settled = true;
            std::fprintf(stderr, "ds4 place-by-miss: settled (every layer's miss rate within %.0f%% of the mean): the weights are frozen until one moves %.0f%%\n", 100.0 * kPlaceDead, 100.0 * kPlaceWake);
        } else {
            std::fprintf(stderr, "ds4 place-by-miss: learning: %d layers moved a step (largest miss-rate distance from the mean %.0f%%)\n", moved, 100.0 * dev);
        }
    }
    // a trunk layer's weight for the placement (1 when off, or the layer is the drafter's)
    double pl_layer_w(const Layer& l) const {
        return pl_loaded && !l.mtp && l.il >= 0 && l.il < (int) pl_w.size() ? (double) pl_w[(size_t) l.il] : 1.0;
    }
    // called by the serve lane once per decode pass (layer 0's call): one counter line every kPlaceLogEvery passes
    void pl_window() {
        const uint64_t n = pl_win.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n % kPlaceLogEvery != 0) return;
        uint64_t P = 0, M = 0;
        double lo = 0.0, hi = 0.0;
        int with = 0;
        for (size_t l = 0; l < pl_pick.size(); ++l) {
            const uint64_t p = pl_pick[l].load(std::memory_order_relaxed), m = pl_miss[l].load(std::memory_order_relaxed);
            P += p;
            M += m;
            if (p < kPlaceMinPicks) continue;
            const double r = (double) m / (double) p;
            lo = with == 0 ? r : std::min(lo, r);
            hi = with == 0 ? r : std::max(hi, r);
            ++with;
        }
        std::fprintf(stderr, "ds4 place-by-miss: %llu passes: picks %llu, non-skippable misses %llu (%.1f%%); per-layer miss rate %.3f..%.3f over %d of %zu layers\n",
                     (unsigned long long) n, (unsigned long long) P, (unsigned long long) M,
                     P > 0 ? 100.0 * (double) M / (double) P : 0.0, lo, hi, with, pl_pick.size());
    }
    // this run's counts and weights beside the profile: a .tmp, then renamed over the file (whole-or-nothing).  Nothing is
    // written until every trunk layer has kPlaceMinPicks picks, so a short run keeps the file it read.  --profile-readonly: never.
    void pl_save() const {
        if (!pl_on || o.profile_readonly) return;
        const size_t nl = pl_pick.size();
        std::vector<uint64_t> pkc(nl), msc(nl);
        for (size_t l = 0; l < nl; ++l) {
            pkc[l] = pl_pick[l].load(std::memory_order_relaxed);
            msc[l] = pl_miss[l].load(std::memory_order_relaxed);
            if (pkc[l] < kPlaceMinPicks) return;
        }
        const std::string tmp = pl_path + ".tmp";
        std::FILE* f = std::fopen(tmp.c_str(), "wb");
        if (f == nullptr) return;
        const uint32_t mg = kPlaceMagic2, n = (uint32_t) nl, st = pl_settled ? 1u : 0u;
        const bool wrote = std::fwrite(&mg, 4, 1, f) == 1 && std::fwrite(&n, 4, 1, f) == 1 && std::fwrite(&st, 4, 1, f) == 1 &&
                           std::fwrite(pl_w.data(), 4, nl, f) == nl && std::fwrite(pkc.data(), 8, nl, f) == nl &&
                           std::fwrite(msc.data(), 8, nl, f) == nl;
        const bool closed = std::fclose(f) == 0;
        if (!(wrote && closed) || !os::replace_file(tmp, pl_path)) std::remove(tmp.c_str());
    }

    void save_profile() const {
        learn_save();   // (DS4_STANDIN_LEARN: the learned pairs, with the profile after each request)
        if (lrule) lrule->save();   // (DS4_LAYER_*: the per-layer state, whole or not at all)
        subfit_save();  // (DS4_SUBFIT: the fit's statistics, beside them)
        pl_save();      // (DS4_PLACE_BY_MISS: the counts beside the profile; it checks its own flag and --profile-readonly)
        if (o.profile.empty() || o.profile_readonly) return;   // (--profile-readonly: a test keeps the file it read)
        const std::string tmp = o.profile + ".tmp";
        std::FILE* f = std::fopen(tmp.c_str(), "wb");
        if (f == nullptr) return;
        const bool wrote = std::fwrite(prof.data(), 4, prof.size(), f) == prof.size();
        const bool closed = std::fclose(f) == 0;   // (a write that only fails at the close, on a full disk, counts too)
        const bool ok = wrote && closed;
        // (the old profile replaced: std::rename does not replace an existing file on Windows, so there the profile
        // never moved on and only .tmp files were left)
        if (!ok || !os::replace_file(tmp, o.profile)) std::remove(tmp.c_str());
    }

    std::vector<std::string> info_lines() const {
        std::vector<std::string> v;
        int nh = 0;
        for (const Layer& l : L) nh += l.n_exp - l.n_vram;
        size_t ecb = 0;   // the experts' bytes on the cards (the Monitor's "Experts in VRAM" size; the ring's slots are not in it)
        for (const Dev& d : devs) ecb += d.experts;
        char b[512];
        // kv=fp4: DeepSeek's own cache layout (the compressed KV and the index keys FP4, the window FP8)
        std::snprintf(b, sizeof b, "INFO context=%lld kv=fp4 kv_resident=%lld expert_slots=%d expert_cache_mib=%lld engine_kind=ds4 "
                                   "cpu_experts=%d ram_experts=%d engine=ds4-0.1",
                      (long long) o.max_context, (long long) o.max_context, g.nl * g.n_exp - nh, (long long) (ecb >> 20), nh, ram_held);
        v.push_back(b);
        if (commit_kept > 0) {   // (Windows, an integrated GPU: the commit kept experts off the GPU - the server says so)
            std::snprintf(b, sizeof b,
                          "NOTE experts: %.0f GB stay off the GPU - Windows' page file is too small to hold them there; "
                          "a page file of %.0f GB keeps them on the GPU (System > About > Advanced system settings > "
                          "Performance > Advanced > Virtual memory), then restart Maya", commit_kept / 1e9, pagefile_hint);
            v.push_back(b);
            std::snprintf(b, sizeof b, "INFO gpu_commit_capped_gb=%.0f pagefile_hint_gb=%.0f", std::ceil(commit_kept / 1e9),
                          pagefile_hint);
            v.push_back(b);
        }
        if (pk.eg_layers > 0) {   // the n-gram memory's (Engram's) table rows a token reads, for the Monitor
            std::snprintf(b, sizeof b, "INFO engram_layers=%d engram_lookups=%d", pk.eg_layers,
                          pk.eg_layers * (pk.eg_ngram - 1) * pk.eg_heads);
            v.push_back(b);
        }
        if (img_tok >= 0) {   // the server's image resize (DeepSeek's image_processor.py)
            std::snprintf(b, sizeof b,
                          "INFO vision=ds4 vision_patch=%d vision_merge=%d vision_min_pixels=%lld vision_max_tokens=%d "
                          "vision_max_wh_ratio=%lld image_token=%d vision_gpu=%d vision_mib=%lld vision_lazy=%d",
                          vg.patch, vg.merge, (long long) pk.num("vision.min_pixels", 0), vg.max_tokens,
                          (long long) pk.num("vision.max_wh_ratio", 0), img_tok, vt.device(),
                          (long long) (vt.device_bytes() >> 20), vt.lazy() ? 1 : 0);
            v.push_back(b);
        } else if (!vision_err.empty()) {   // (the server offers no pictures and says why)
            std::string why = vision_err;
            for (char& ch : why)
                if (ch == '\n' || ch == '\r') ch = ' ';
            v.push_back("NOTE images: OFF - the model's vision tower did not load (" + why + ")");
            v.push_back("INFO vision=off");
        }
        return v;
    }
};

Model::Model() : p_(new Impl) {}
Model::~Model() = default;
bool Model::load(const Options& o, std::string& err) { return p_->load(o, err); }
bool Model::step(int token, bool logits, std::string& err) { return p_->step(token, logits, err); }
bool Model::feed(const int* tokens, int n, int logits_rows, std::string& err) {
    Impl& p = *p_;
    p.pm.last = -1;
    p.halted = false;
    if (n >= 2) p.prompt_passes.fetch_add(1, std::memory_order_acq_rel);   // (DS4_RING_INFLIGHT=auto: a multi-token feed is a prompt's, not decode)
    if (ds4_dbg("DS4_DBG_CHUNK")) std::fprintf(stderr, "feed n %d chunk %d chunk_min %d\n", n, p.chunk, p.chunk_min);
    if (p.chunk > 0 && n >= p.chunk_min) {   // a long run - or one the flow could take, if it is the faster path here
        const double t0 = now_ms();   // (every row's logits (tests): the chunked path, which keeps them all)
        const bool chunked = logits_rows > kWin || p.pick_path(n);
        if (chunked && p.lend_on) p.lend_reclaim();   // (DS4_LEND: the arena is the pass's while it runs)
        const bool ok = chunked ? p.forward_chunks(tokens, n, logits_rows, err) : p.feed_windows(tokens, n, logits_rows, err);
        if (chunked && p.lend_on) p.lend_request();   // (DS4_LEND: the experts again, after the pass, failed or not)
        if (ok) p.path_done(now_ms() - t0);
        return ok;
    }
    return p.feed_windows(tokens, n, logits_rows, err);
}
bool Model::feed_mark(const int* tokens, int n, int logits_rows, int slot, std::string& err) {
    Impl& p = *p_;
    p.pm.last = -1;
    p.halted = false;
    if (n >= 2) p.prompt_passes.fetch_add(1, std::memory_order_acq_rel);   // (as feed: a prompt's run)
    const double t0 = now_ms();
    if (n >= 2 && p.chunk > 0 && n >= p.chunk_min && p.pick_path(n)) {   // (the last token rides along; its layers
        if (p.lend_on) p.lend_reclaim();   // (DS4_LEND: as feed's)
        const bool ok = p.forward_chunks(tokens, n, logits_rows, err, slot);   // keep the state before it)
        if (p.lend_on) p.lend_request();
        p.tail_report();
        if (ok) p.path_done(now_ms() - t0);
        return ok;
    }
    if (n > 1 && !p.feed_windows(tokens, n - 1, 0, err)) return false;
    p.checkpoint(slot);
    const bool ok = n < 1 || p.feed_windows(tokens + n - 1, 1, logits_rows, err);
    p.tail_report();
    if (ok) p.path_done(now_ms() - t0);   // (windows, when pick_path chose them)
    return ok;
}
int Model::feed_unit() const { return p_->chunk > 0 ? std::max(p_->chunk, (int) p_->o.max_context) : kWin; }
void Model::set_progress(std::function<void(int64_t)> f) { p_->progress = std::move(f); }
void Model::set_cancel(std::function<bool()> f) { p_->cancel = std::move(f); }
void Model::set_prompt_exact(bool on) { p_->pf_exact = on; }
bool Model::cancelled() const { return p_->halted; }
int Model::sample(float t, float tp, int tk, float mp, uint64_t seed, uint64_t counter) {
    return p_->sample(t, tp, tk, mp, seed, counter);
}
bool Model::logits(std::vector<float>& out) { return p_->logits(out); }
int Model::image_token() const { return p_->img_tok; }
int Model::dim() const { return p_->g.dim; }
bool Model::encode_image(const uint8_t* rgb, int width, int height, std::vector<uint16_t>& span, std::string& err) {
    return p_->encode_image(rgb, width, height, span, err);
}
void Model::vision_idle() { p_->vision_idle_impl(); }
bool Model::vision_lazy() const { return p_->vt.lazy(); }
void Model::set_images(std::vector<Image> images) {
    std::sort(images.begin(), images.end(), [](const Image& a, const Image& b) { return a.start < b.start; });
    p_->imgs = std::move(images);
}
int Model::draft_block() const { return p_->g.n_mtp > 0 ? p_->g.d_block : 0; }
bool Model::gpus_are_gfx12() const { return p_->rdna4(); }
bool Model::draft(int y, std::vector<int>& d, std::vector<float>& c, std::string& err, float t, float tp, int tk,
                  float mp, uint64_t seed, uint64_t counter) {
    return p_->draft(y, d, c, err, t, tp, tk, mp, seed, counter);
}
bool Model::verify(int y, const std::vector<int>& d, float t, float tp, int tk, float mp, uint64_t seed, uint64_t counter,
                   int& accepted, int& next, std::string& err) {
    return p_->verify(y, d, t, tp, tk, mp, seed, counter, accepted, next, err);
}
int64_t Model::pos() const { return p_->pos; }
int64_t Model::max_context() const { return p_->o.max_context; }
int Model::vocab() const { return p_->g.vocab; }
const std::vector<int32_t>& Model::tokens() const { return p_->toks; }
void Model::reset() { p_->reset(); }
void Model::checkpoint(int slot) { p_->checkpoint(slot); }
bool Model::restore(int64_t limit) { return p_->restore(limit); }
void Model::pin() { p_->pin(); }
std::vector<int64_t> Model::check_positions() const { return p_->check_positions(); }
int64_t Model::restorable(int64_t limit) const { return p_->restorable(limit); }
uint64_t Model::slot_save(std::vector<uint8_t>& out, std::string& err) { return p_->slot_save(out, err); }
bool Model::slot_load(const uint8_t* data, size_t bytes, int64_t n_pos, std::string& err) {
    return p_->slot_load(data, bytes, n_pos, err);
}
std::string Model::slot_identity() const { return p_->slot_identity(); }
void Model::save_profile() const { p_->save_profile(); }
bool Model::router_nonfinite() { return p_->router_nonfinite(); }
void Model::request_end(int64_t generated) { p_->request_end(generated); }
void Model::request_begin() { p_->request_begin(); }
const Stats& Model::stats() const {
    Stats& st = p_->st;
    if (p_->store) {   // (the store keeps its own counters: copied in when asked)
        const ExpertStore& x = *p_->store;
        st.store_hits = x.stats().hits.load();
        st.store_misses = x.stats().misses.load();
        st.store_prefetched = x.stats().prefetched.load();
        st.store_pf_used = x.stats().prefetch_used.load();
        st.store_pf_wasted = x.stats().prefetch_wasted.load();
        st.store_evictions = x.stats().evictions.load();
        st.store_bytes = x.stats().bytes_read.load();
        st.store_fails = x.stats().fails.load();
        st.store_wait_ms = x.stats().wait_ns.load() / 1e6;
        st.store_busy_ms = x.busy_ms();
        st.store_zc_visible = (int64_t) x.visible_count();
        st.store_slots = (int64_t) x.slots_allocated();
        st.store_slots_max = (int64_t) x.slots_max();
    }
    return st;
}
std::string Model::describe() const { return p_->describe(); }
std::vector<std::string> Model::info_lines() const { return p_->info_lines(); }

}  // namespace strata::ds4
