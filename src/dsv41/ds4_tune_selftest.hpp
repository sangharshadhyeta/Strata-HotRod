// Strata. src/dsv41/ds4_tune_selftest.hpp - DS4_TUNE_SELFTEST=1: the Q6 statistics on synthetic examples (host only: no GPU, no model).
//
// Runs the code the tuner and the learner run (ds4_paired_test.hpp, ds4_standin_tune.hpp, ds4_standin_pool.hpp) on built-in numbers and
// prints one line per check and a final PASS / FAIL.  ds4_main.cpp calls it at start (=1: then the engine goes on; =2: the process ends with
// the result as its exit code); tests/dsv41/ds4_tune_selftest.cpp is the same thing as a program of its own.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

#include "ds4_paired_test.hpp"
#include "ds4_standin_pool.hpp"
#include "ds4_standin_tune.hpp"

namespace strata::ds4 {

namespace tune_selftest_detail {
// a deterministic standard-normal-ish draw (sum of 12 uniforms from a 64-bit LCG)
struct Noise {
    uint64_t s = 0x9E3779B97F4A7C15ull;
    double u() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (double) (s >> 11) / 9007199254740992.0;
    }
    double n() {
        double a = 0.0;
        for (int i = 0; i < 12; ++i) a += u();
        return a - 6.0;
    }
};
// feeds pairs d = mu + sd * noise until the rule decides; returns the verdict and the pair count
inline paired::Verdict run_pairs(double mu, double sd, paired::Reason& why, long long& pairs) {
    Noise z;
    paired::PairStats st;
    const paired::Rule rule = paired::budget_rule(paired::kMinEffectDefault);
    for (long long i = 0; i < 1000; ++i) {
        st.add(mu + sd * z.n());
        const paired::Verdict v = paired::decide(st, rule, false, &why);
        if (v != paired::Verdict::Continue) {
            pairs = st.n;
            return v;
        }
    }
    pairs = st.n;
    return paired::Verdict::Continue;
}
}  // namespace tune_selftest_detail

inline bool tune_selftest() {
    using namespace tune_selftest_detail;
    int fails = 0;
    auto check = [&](bool ok, const char* what, const std::string& detail) {
        std::fprintf(stderr, "ds4 TUNE-SELFTEST: %s: %s%s%s\n", ok ? "ok  " : "FAIL", what, detail.empty() ? "" : " - ", detail.c_str());
        if (!ok) ++fails;
    };
    char b[160];
    paired::Reason why = paired::Reason::None;
    long long pairs = 0;
    {   // a true +10% speed effect with 3% noise per pair: a move, at the pair minimum or soon after
        const paired::Verdict v = run_pairs(std::log(1.10), 0.03, why, pairs);
        std::snprintf(b, sizeof b, "%lld pairs, %s", pairs, paired::reason_name(why));
        check(v == paired::Verdict::Move && pairs <= paired::kBudgetCapPairs, "a +10% candidate moves", b);
    }
    {   // no effect: never a move (a keep below the minimum effect, or at the cap)
        const paired::Verdict v = run_pairs(0.0, 0.03, why, pairs);
        std::snprintf(b, sizeof b, "%lld pairs, %s", pairs, paired::reason_name(why));
        check(v == paired::Verdict::Keep, "an A/A test keeps the base", b);
    }
    {   // a true +1.5% effect (under the 3% minimum): a keep
        const paired::Verdict v = run_pairs(std::log(1.015), 0.03, why, pairs);
        std::snprintf(b, sizeof b, "%lld pairs, %s", pairs, paired::reason_name(why));
        check(v == paired::Verdict::Keep, "a +1.5% candidate (under the minimum effect) keeps", b);
    }
    {   // the vetoes
        paired::PairStats st;
        for (int i = 0; i < 60; ++i) st.add(0.2);   // a clear win on speed
        paired::Reason w1 = paired::Reason::None, w2 = paired::Reason::None;
        const paired::Rule rule = paired::budget_rule(paired::kMinEffectDefault);
        const paired::Verdict vq = paired::decide(st, rule, paired::quality_veto(0, 300, 30, 300, 200, 3), &w1, false);
        const paired::Verdict vc = paired::decide(st, rule, false, &w2, paired::cut_veto(20, 400, 120, 400, 200));
        check(vq == paired::Verdict::Keep && w1 == paired::Reason::Quality, "the quality veto (0/300 vs 30/300 flips) keeps a fast candidate", "");
        check(vc == paired::Verdict::Keep && w2 == paired::Reason::Cuts, "the cut guard (5% vs 30% re-checks) keeps a fast candidate", "");
        check(!paired::cut_veto(20, 400, 30, 400, 200), "the cut guard lets a mild rise through (5% vs 7.5%)", "");
        check(paired::explore_veto(2, 40, 20, 40, 0.1, 16), "the explore veto blocks 20/40 explore flips against 2/40", "");
        check(!paired::explore_veto(2, 40, 20, 10, 0.1, 16), "the explore veto needs 16 explore cuts in the candidate", "");
        double m = 0.0;
        check(paired::margin_candidate(1.0, 1.25, 1, m) && std::fabs(m - 1.25) < 1e-9, "the margin candidate 1.0 -> 1.25", "");
        check(!paired::margin_candidate(1.5, 1.25, 1, m) && !paired::margin_candidate(0.6, 1.25, -1, m), "no margin candidate past 0.6 .. 1.5", "");
    }
    {   // the pooled estimate: a pair with 3 samples borrows its expert's mean; without a parent it is not ready
        pool::Sums g;
        for (int i = 0; i < 40; ++i) pool::add_sample(g, 2.0, 2.0, 2.0);   // y_s = y_e: c = 1, err = 0
        const pool::Est with = pool::estimate(6.0, 6.0, 6.0, 3, &g, nullptr);
        const pool::Est none = pool::estimate(6.0, 6.0, 6.0, 3, nullptr, nullptr);
        const pool::Est own = pool::estimate(80.0, 80.0, 80.0, 40, nullptr, nullptr);
        std::snprintf(b, sizeof b, "c %.4f err %.4f", with.c, with.err);
        check(with.ready && with.pooled && std::fabs(with.c - 1.0) < 1e-9 && with.err < 1e-6, "a 3-sample pair is ready through its expert group", b);
        check(!none.ready, "a 3-sample pair with no parent is not ready (today's rule)", "");
        check(own.ready && !own.pooled, "a pair with 40 samples is ready on its own, unpooled", "");
        pool::Sums lay;
        for (int i = 0; i < 40; ++i) pool::add_sample(lay, 4.0, 2.0, 5.0);   // a layer whose stand-ins scale 2 with a residual
        const pool::Est weak = pool::estimate(3.0, 3.0, 3.0, 3, nullptr, &lay);
        check(weak.ready && weak.pooled, "the layer group is the fallback parent", "");
    }
    {   // the tuner's saved state: the control ring and its cumulative counts round-trip; a bad ring is ignored, the rest is taken
        const std::string path = (std::filesystem::temp_directory_path() / "ds4_tune_selftest.txt").string();
        StandinTune a;
        a.configure(0.2f, 4.0f, false, true);
        for (int i = 0; i < 450; ++i) a.note_control(i % 10 == 0);   // 450 kept: the ring holds the last 400, the counts all 450
        const bool saved = a.save(path);
        StandinTune r;
        r.configure(0.3f, 3.0f, false, true);
        const bool loaded = r.load(path);
        std::snprintf(b, sizeof b, "ring %d, seen %lld, flips %lld", r.ctrl_count(), r.ctrl_seen(), r.ctrl_flips());
        check(saved && loaded && r.ctrl_count() == 400 && r.ctrl_seen() == 450 && r.ctrl_flips() == 45, "control ring (400) and counts round-trip", b);
        {
            std::ofstream f(path);
            f << "budget 0.2\nctrl 0101x1\nctrlseen 6\n";
        }
        StandinTune x;
        x.configure(0.3f, 3.0f, false, true);
        const bool lx = x.load(path);
        check(lx && x.ctrl_count() == 0 && x.ctrl_seen() == 0 && x.b() == 0.2f, "a ring with a bad character is ignored, the budget is still taken", "");
        std::filesystem::remove(path);
    }
    std::fprintf(stderr, "ds4 TUNE-SELFTEST: %s (%d failed)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0;
}

}  // namespace strata::ds4
