// include/strata/qdh/donor_readahead.hpp - learned read-ahead of a donor row's experts into the donor RAM tier.
//
// The row sees every donor pick on the CPU.  From the experts it picked in one window it predicts the ones it will pick in the next,
// so the tier can read them before they are asked for.  Learned live: counts[a][b] = how often expert b was picked in the window after
// one in which a was picked.  Every prediction is made before the window it is scored on, so the score is held out by construction.
//
// A prediction is the top n by score, n = the number of experts the row has just picked (the next window is taken to need about as
// many).  Nothing is predicted before anything has been learned.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata::qdh {

class DonorReadahead {
public:
    struct Counters {
        uint64_t windows = 0;     ///< windows scored (there was a prediction for them)
        uint64_t picked = 0;      ///< distinct experts picked in those windows
        uint64_t predicted = 0;   ///< of those, predicted
        uint64_t fresh = 0;       ///< of the picked, not picked in the window before (recently-used memory alone cannot have them ready)
        uint64_t fresh_hit = 0;   ///< of the fresh, predicted
        uint64_t guesses = 0;     ///< experts predicted in those windows (predicted / guesses: how often a guess was right)
    };

    void configure(int n_expert) {
        n_ = n_expert > 0 ? n_expert : 0;
        co_.assign((size_t) n_ * (size_t) n_, 0.0f);
        total_.assign((size_t) n_, 0.0f);
        prev_.clear();
        guess_.clear();
        c_ = Counters{};
    }

    /// The window's picked experts (any order, repeats and out-of-range ids allowed).  Scores the standing prediction against them,
    /// learns the step from the previous window, and returns the prediction for the next one.
    const std::vector<int32_t>& observe(const int32_t* experts, size_t count) {
        std::vector<int32_t> cur;
        for (size_t i = 0; i < count; ++i)
            if (experts[i] >= 0 && experts[i] < n_) cur.push_back(experts[i]);
        std::sort(cur.begin(), cur.end());
        cur.erase(std::unique(cur.begin(), cur.end()), cur.end());
        if (cur.empty()) return guess_;   // a window without donor picks: the prediction still stands

        if (!guess_.empty()) {
            ++c_.windows;
            c_.picked += cur.size();
            c_.guesses += guess_.size();
            for (int32_t e : cur) {
                const bool hit = std::find(guess_.begin(), guess_.end(), e) != guess_.end();
                const bool fresh = !std::binary_search(prev_.begin(), prev_.end(), e);
                c_.predicted += hit;
                c_.fresh += fresh;
                c_.fresh_hit += hit && fresh;
            }
        }
        for (int32_t a : prev_) {
            for (int32_t b : cur) co_[(size_t) a * (size_t) n_ + (size_t) b] += 1.0f;
            total_[(size_t) a] += (float) cur.size();
        }

        std::vector<float> score((size_t) n_, 0.0f);
        for (int32_t a : cur) {
            if (total_[(size_t) a] <= 0.0f) continue;
            const float* row = co_.data() + (size_t) a * (size_t) n_;
            for (int b = 0; b < n_; ++b) score[(size_t) b] += row[b] / total_[(size_t) a];
        }
        std::vector<std::pair<float, int32_t>> best;
        for (int b = 0; b < n_; ++b)
            if (score[(size_t) b] > 0.0f) best.push_back({-score[(size_t) b], b});
        const size_t n = std::min(cur.size(), best.size());
        std::partial_sort(best.begin(), best.begin() + (std::ptrdiff_t) n, best.end());
        guess_.clear();
        for (size_t i = 0; i < n; ++i) guess_.push_back(best[i].second);
        prev_ = std::move(cur);
        return guess_;
    }

    const Counters& counters() const { return c_; }

private:
    int n_ = 0;
    std::vector<float> co_, total_;
    std::vector<int32_t> prev_, guess_;
    Counters c_;
};

}  // namespace strata::qdh
