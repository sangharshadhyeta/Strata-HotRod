// include/strata/qdh/demand_gate.hpp - QDH demand gate: the donor row runs only while the model signals that it needs help.
//
// Spec key (per row):  gate <signal> [on T] [off T] [ema A] [dwell W] [warm N]
//   signal  `entropy`: the entropy (nats) of the main model's next-token distribution at the LAST ACCEPTED row of the verify window
//           (computed on the device by logits_entropy_rows from the head's own logits; one 4-byte copy after the window).
//   on T    enter ON when the EMA of the signal is above T          (default 2.5 nats: mostly off)
//   off T   leave ON when the EMA is below T; must be below `on`    (default 1.5: hysteresis)
//   ema A   the EMA weight of the newest sample, 0 < A <= 1          (default 0.5)
//   dwell W a state holds for at least W windows before it may change (default 4)
//   warm N  the gate is OFF for the first N windows                 (default 8)
// No `gate` key: the row is always on (the ungated path, unchanged).
//
// The state machine (tools/qdh/gate/gate_sim.py is the Python reference; the two must agree line by line):
//   observe(sig, rows) is called once per window, after the window has ended, with that window's signal (NaN: not observed)
//   and its row count.  The window ran with the state `on()` had BEFORE the call (so accounting uses the old state).  Then:
//     windows++; if sig is finite: ema = sig for the first sample, else A * sig + (1 - A) * ema; obs++.
//     since++ (windows since the last switch; starts at W, so the first switch is not held back by the dwell).
//     if windows >= warm and since >= W and obs > 0:  off -> on when ema > on;  on -> off when ema < off.  A switch sets since = 0.
//   The decision it returns is for the NEXT window, so it uses only windows before that one (no look-ahead).
#pragma once

#include <cmath>
#include <cstdint>

namespace strata::qdh {

struct DemandGateParams {
    int signal = 0;          ///< 0: no gate (always on); 1: entropy
    double t_on = 2.5;       ///< enter ON when ema > t_on (nats)
    double t_off = 1.5;      ///< leave ON when ema < t_off (nats); t_off < t_on
    double ema = 0.5;        ///< EMA weight of the newest sample, (0, 1]
    int64_t dwell = 4;       ///< minimum windows in a state (>= 0)
    int64_t warm = 8;        ///< windows held OFF at the start (>= 0)
};

class DemandGate {
public:
    struct Counters {
        uint64_t win_on = 0, win_off = 0;     ///< windows run with the gate on / off
        uint64_t tok_on = 0, tok_off = 0;     ///< window rows run with the gate on / off
        uint64_t switches = 0;                ///< state changes
        double sum_on = 0.0, sum_off = 0.0;   ///< sum of the finite signals observed in on / off windows
        uint64_t n_on = 0, n_off = 0;         ///< count of those
    };

    void configure(const DemandGateParams& p) {
        p_ = p;
        on_ = false;
        windows_ = 0;
        obs_ = 0;
        since_ = p.dwell;
        ema_ = 0.0;
        c_ = Counters{};
    }
    bool on() const { return on_; }
    double ema() const { return ema_; }
    const Counters& counters() const { return c_; }
    const DemandGateParams& params() const { return p_; }

    /// One window has ended: account it under the current state, update the EMA and the state for the next window.  Returns true when
    /// the state changed (the caller uploads the new flag between windows).
    bool observe(double sig, int64_t rows) {
        const uint64_t r = rows > 0 ? (uint64_t) rows : 0;
        const bool finite = std::isfinite(sig);
        if (on_) {
            ++c_.win_on;
            c_.tok_on += r;
            if (finite) {
                c_.sum_on += sig;
                ++c_.n_on;
            }
        } else {
            ++c_.win_off;
            c_.tok_off += r;
            if (finite) {
                c_.sum_off += sig;
                ++c_.n_off;
            }
        }
        ++windows_;
        if (finite) {
            ema_ = obs_ == 0 ? sig : p_.ema * sig + (1.0 - p_.ema) * ema_;
            ++obs_;
        }
        ++since_;
        const bool was = on_;
        if (windows_ >= p_.warm && since_ >= p_.dwell && obs_ > 0) {
            if (!on_ && ema_ > p_.t_on) on_ = true;
            else if (on_ && ema_ < p_.t_off) on_ = false;
        }
        if (on_ != was) {
            ++c_.switches;
            since_ = 0;
        }
        return on_ != was;
    }

private:
    DemandGateParams p_;
    bool on_ = false;
    int64_t windows_ = 0, obs_ = 0, since_ = 0;
    double ema_ = 0.0;
    Counters c_;
};

}  // namespace strata::qdh
