#pragma once
// include/strata/core/state_gate.hpp - the give-up state rule (docs/LOOP-SIGNAL-2.md, living-model): a reply's router
// state is sampled every `stride` committed decode rows; a sample's share is the fraction of layers whose router top-1
// expert differs from the previous sample's; the rule fires when the mean of the last `window` shares is above `level`.
// The reference is serve/state_gate.py's StateGate (its _row/_close/poll), with the sampling made by the engine: rows, not
// capture-ring records.  Header-only and host-only, so tests/core/state_gate_test.cpp checks it without a GPU.
//
// Off unless the caller enables it (generate.cpp: --state-gate, or STRATA_STATE_GATE=1); nothing here runs when it is off.

#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

namespace strata::core {

struct StateGateConfig {
    bool on = false;
    int stride = 8;          ///< a sample every `stride` committed decode rows (rows 0, stride, 2 stride, ...)
    int window = 16;         ///< the shares averaged (one share per sample after the first)
    double level = 0.966;    ///< the rule fires when the window's mean is above this
    bool latch = true;       ///< true: nothing more is read once fired.  false: it keeps reading, and hot() follows the signal

    /// The settings the rule can take; a bad value is refused by the caller with a message.
    bool valid() const { return stride >= 1 && window >= 1 && level > 0.0 && level <= 1.0; }
};

class StateGate {
public:
    StateGate(const StateGateConfig& cfg, int n_layers) : cfg_(cfg), n_layers_(n_layers) {}

    /// Offers committed decode row `row` (counted from 0 across the reply) with its router top-1 expert for every layer
    /// (`top1[l]`, l < n_layers).  Returns true when this row was a sample.  Once the rule has fired, nothing more is read.
    bool offer(int64_t row, const int32_t* top1) {
        if ((fired_ && cfg_.latch) || row < 0 || row % cfg_.stride != 0) return false;
        ++sampled_;
        if (have_prev_) {
            int64_t changed = 0;
            for (int l = 0; l < n_layers_; ++l)
                if (top1[l] != prev_[static_cast<size_t>(l)]) ++changed;
            shares_.push_back((double) changed / (double) n_layers_);
            if ((int) shares_.size() > cfg_.window) shares_.pop_front();
            ++shares_taken_;
            if ((int) shares_.size() == cfg_.window) {
                double sum = 0.0;
                for (double s : shares_) sum += s;
                last_mean_ = sum / (double) cfg_.window;
                if (last_mean_ > peak_) peak_ = last_mean_;
                if (last_mean_ > cfg_.level && !fired_) {
                    fired_ = true;
                    fired_row_ = row;
                    fired_share_ = shares_taken_;   // the sample index the rule fired at (the shares taken so far)
                }
            }
        }
        prev_.assign(top1, top1 + n_layers_);
        have_prev_ = true;
        return true;
    }

    bool fired() const { return fired_; }
    bool hot() const { return last_mean_ > cfg_.level; }   ///< the signal at the latest full window
    int64_t fired_sample() const { return fired_share_; }   ///< the number of shares taken when it fired
    int64_t fired_row() const { return fired_row_; }        ///< the committed decode row of that sample
    int64_t samples() const { return sampled_; }            ///< samples taken (each one row)
    int64_t shares() const { return shares_taken_; }        ///< shares computed (samples after the first)
    double peak() const { return peak_; }                   ///< the highest full-window mean seen
    double last_mean() const { return last_mean_; }
    const StateGateConfig& config() const { return cfg_; }

private:
    StateGateConfig cfg_;
    int n_layers_;
    std::vector<int32_t> prev_;
    bool have_prev_ = false;
    std::deque<double> shares_;
    int64_t sampled_ = 0, shares_taken_ = 0, fired_share_ = 0, fired_row_ = -1;
    double peak_ = 0.0, last_mean_ = 0.0;
    bool fired_ = false;
};

}  // namespace strata::core
