// Strata. src/dsv41/ds4_paired_test.hpp - the DeepSeek engine's names for the paired sequential test (host logic, no CUDA).
//
// The test is the Qwen engine's: include/strata/core/paired_test.hpp (the pair statistics, decide, the quality veto, the cut guard, the
// direction and step states, reason_name) and include/strata/core/tune_steps.hpp (the explore veto and the margin candidate).  This header
// re-exports them under strata::ds4::paired and keeps what is DeepSeek's own: one token per decode step, so a run is kRunTokens = 8 tokens,
// and the pair minimums below (50 pairs = 400 tokens per arm, the length of the point test before).
#pragma once

#include <cmath>

#include "strata/core/paired_test.hpp"
#include "strata/core/tune_steps.hpp"

namespace strata::ds4::paired {

using ::strata::core::paired::PairStats;
using ::strata::core::paired::Rule;
using ::strata::core::paired::Verdict;
using ::strata::core::paired::Reason;
using ::strata::core::paired::BudgetStep;
using ::strata::core::paired::DirState;
using ::strata::core::paired::pair_diff;
using ::strata::core::paired::wilson90;
using ::strata::core::paired::quality_veto;
using ::strata::core::paired::cut_veto;
using ::strata::core::paired::decide;
using ::strata::core::paired::reason_name;
using ::strata::core::tune::explore_veto;

// A run is kRunTokens decode tokens (the tuner's kAutoRun); a pair is two runs, so one arm sees kRunTokens tokens per pair.
constexpr long long kRunTokens = 8;
constexpr long long kBudgetMinPairs = 50, kBudgetCapPairs = 160;   // 400 .. 1280 tokens per arm
constexpr long long kMaskMinPairs = 50, kMaskCapPairs = 240;       // 400 .. 1920 tokens per arm (the point test of before ran 1600)
constexpr double kMinEffectDefault = 0.03;                         // STRATA_TUNE_MIN_EFFECT: a move needs 3% more speed
constexpr double kZ = 2.0;                                         // one-sided ~97.7% for each look, conservative for the repeated looks
constexpr long long kExploreMinRc = 16;                            // the margin test's explore veto needs this many explore cuts in the candidate

// The DeepSeek pair minimums and caps (the Qwen engine's budget_rule has 12 / 160 and mask_rule 12 / 240: its runs are windows of tokens).
inline Rule budget_rule(double min_effect) { return Rule{kBudgetMinPairs, kBudgetCapPairs, std::log(1.0 + min_effect), kZ}; }
inline Rule mask_rule(double min_effect) { return Rule{kMaskMinPairs, kMaskCapPairs, std::log(1.0 + min_effect), kZ}; }

// The margin m of the cut threshold (k_eff = m x k_safe): the candidates' range and the candidate (the Qwen engine's tune::k_mult_candidate).
constexpr double kMarginLo = ::strata::core::tune::kKMultLo, kMarginHi = ::strata::core::tune::kKMultHi;
inline bool margin_candidate(double m, double step, int d, double& out) {
    return ::strata::core::tune::k_mult_candidate(m, step, d, out);
}

}  // namespace strata::ds4::paired
