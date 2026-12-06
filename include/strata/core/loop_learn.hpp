// include/strata/core/loop_learn.hpp - the live learner of the own loop scalars (--loop-adapter own, STRATA_LOOP_LEARN).
//
// The scalars (kernels/loop_adapter.hpp, loop_own_set) are [pass][1 + 2 core_len]: slot 0 is the entry gate g (R = m_prev + g (anchor -
// m_prev)); slot 1 + 2i is core step i's mixer delta_kappa dk and slot 2 + 2i its mixer scale mp (R = x + dk x + mp (m_prev - x)).  All zero
// is the identity the adapter starts from.
//
// The signal is the stand-in error of the reused real picks (the STRATA_LOOP_SUBERR sums, read by the engine): E of a window = sum over the
// core steps of sum (w (stand-in - real))^2 divided by sum (w real)^2.  The update is a paired coordinate search, one scalar at a time (round
// robin).  Windows alternate strictly A (the current values) and B (the current values with the scalar moved by +-delta); a pair gives
// d = E_B - E_A.  B is accepted when the mean d is below 0 and the sign test of the negative pairs gives p < alpha.  Guards refuse a B that
// passes that test:
//   stop:    the mean |log p_with - log p_ref| of the model's stop ids (p_with: the window's head; p_ref: the head on the pass-1 residual,
//            i.e. without the second pass) is larger for B than for A by more than stop_margin, sign test p < alpha.  Sampled windows only.
//   accept:  the draft acceptance of B is lower than A's by more than acc_margin (a fraction; run-to-run noise is 1-2 points).
// A refused candidate tries the other sign in the next round; when both signs lost, delta halves for that scalar.  The learner settles when
// every delta is below delta_min or after rounds_max rounds with no accepted move.  Settled, a paired control runs every control_every windows
// (learned against identity: E above identity is worse), and control_bad such controls in a row re-open the learning from the identity.
//
// Header only and CUDA-free: the engine (verify.cpp) measures each decode window, calls observe(), writes the values the next window runs with
// (device_changes) and prints the log lines (take_log).  The file (save/load) is whole-or-nothing: written to <path>.tmp, then renamed.
#pragma once

#include "strata/core/paired_test.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace strata::core::loop_learn {

struct Config {
    int pairs = 24;             ///< STRATA_LOOP_LEARN_PAIRS: window pairs per test
    int stop_every = 4;         ///< STRATA_LOOP_LEARN_STOP_EVERY: the stop guard samples both arms of every (this / 2)th pair (0: no stop guard)
    double delta0 = 0.05;       ///< the first step of every scalar
    double delta_min = 0.004;   ///< settle when every delta is below this
    int rounds_max = 40;        ///< settle after this many rounds with no accepted move
    int control_every = 256;    ///< a control pair every this many settled windows
    int control_bad = 5;       ///< this many worse controls in a row re-open the learning
    double stop_margin = 0.1;   ///< log units
    double acc_margin = 0.02;   ///< a fraction (2 points): B's mean acceptance must also be this far BELOW A's (a mean over the pairs, with the sign test)
    double alpha = 0.1;         ///< the sign tests' level
    int save_every = 32;        ///< windows between saves of the in-progress values (accepted moves)
    int no_signal_max = 500;    ///< windows without a stand-in pair before the learner goes idle
};

/// What the engine measured for one window (the window that ran with the values the learner last gave).
struct Observation {
    bool has_e = false;        ///< the window had stand-in pairs (E is valid)
    double e = 0.0;            ///< E of the window
    int accepted = 0;          ///< drafts accepted in the window
    int drafted = 0;           ///< drafts in the window (0: the window is not counted for acceptance)
    bool has_stop = false;     ///< the stop guard sampled this window
    double stop = 0.0;         ///< mean |log p_with - log p_ref| over the emitted rows
};

enum class Phase { Off, Frozen, Test, Settled, Control, Idle };

class Learner {
public:
    Config cfg;
    std::string path;   ///< the file the values are saved to ("" = not saved)

    /// The layout: `passes` extra passes, the core [core_start, core_end), the loop type (the file's header).  Values start at identity.
    void init(int passes, int core_start, int core_end, int loop_type) {
        passes_ = passes;
        core_start_ = core_start;
        core_end_ = core_end;
        type_ = loop_type;
        stride_ = 1 + 2 * (core_end - core_start);
        n_ = std::max(0, passes) * stride_;
        v_.assign((size_t) n_, 0.0f);
        dl_.assign((size_t) n_, (float) cfg.delta0);
        dir_.assign((size_t) n_, 1);
        lost_.assign((size_t) n_, 0);
        dev_.assign((size_t) n_, 0.0f);
        w_ = v_;
    }

    int n() const { return n_; }
    int stride() const { return stride_; }
    Phase phase() const { return phase_; }
    bool learning() const { return phase_ == Phase::Test || phase_ == Phase::Settled || phase_ == Phase::Control; }
    bool loaded_settled() const { return loaded_settled_; }

    /// Starts the learner: `learn` false: the values stay as they are (Frozen).  A loaded settled set goes to Settled (its controls);
    /// otherwise the search starts from the current values.
    void begin(bool learn) {
        if (!learn) {
            phase_ = Phase::Frozen;
            refresh();
            return;
        }
        if (loaded_settled_) {
            phase_ = Phase::Settled;
            since_ctrl_ = 0;
            ctrl_bad_ = 0;
        } else {
            phase_ = Phase::Test;
            rr_ = 0;
            round_started_ = false;
            rounds_ = 0;
            rounds_noacc_ = 0;
            acc_in_round_ = false;
            start_test();
        }
        refresh();
    }

    /// The values the next window runs with.
    const std::vector<float>& want() const { return w_; }

    /// The stop guard samples this window (decode windows of a test; the engine computes the stop sample only then).
    /// Sampled by PAIR, both arms of the pair: sampling by window count put every sample on one arm (the arms alternate and a test is an even
    /// number of windows), so the B list stayed empty and the guard never fired.  stop_every counts windows: every stop_every / 2 pairs.
    bool want_stop() const {
        return phase_ == Phase::Test && cfg.stop_every > 0 && (pair_ % std::max(1, cfg.stop_every / 2)) == 0;
    }

    /// The scalars whose value the next window needs written (index, value); the device mirror is updated.
    std::vector<std::pair<int, float>> device_changes() {
        std::vector<std::pair<int, float>> out;
        for (int i = 0; i < n_; ++i)
            if (w_[(size_t) i] != dev_[(size_t) i]) {
                out.emplace_back(i, w_[(size_t) i]);
                dev_[(size_t) i] = w_[(size_t) i];
            }
        return out;
    }

    /// Stops the learning (the values stay as they are): the engine calls it when a measurement or a device write fails.
    void disable(const std::string& why) {
        phase_ = Phase::Idle;
        log_.push_back("strata loop learn: idle (" + why + ")");
        refresh();
    }

    /// One window's measurement: advances the learner (the next window's values are then in want()).
    void observe(const Observation& o) {
        if (phase_ == Phase::Test) {
            ++win_;
            observe_test(o);
        } else if (phase_ == Phase::Control) {
            ++win_;
            observe_control(o);
        } else if (phase_ == Phase::Settled) {
            ++win_;
            if (++since_ctrl_ >= cfg.control_every) {
                phase_ = Phase::Control;
                arm_ = Arm::A;
                since_ctrl_ = 0;
            }
        } else {
            ++win_;
        }
        // in-progress values are saved too (settled or not): every save_every windows when anything changed since the last save
        if (dirty_ && !path.empty() && learning() && win_ - saved_win_ >= (long long) cfg.save_every) save_now();
        refresh();
    }

    /// The engine's exit: writes the values as they are (in progress or settled) when anything changed since the last save.
    void save_at_exit() {
        if (dirty_ && !path.empty() && learning()) save_now();
    }

    /// Log lines since the last call (the engine prints them to stderr).
    std::vector<std::string> take_log() {
        std::vector<std::string> out;
        out.swap(log_);
        return out;
    }

    /// The table of the current values: one line per pass (the entry gate) and one per core step (dk, mp).
    void table(std::vector<std::string>& out) const {
        if (n_ == 0) return;
        char buf[160];
        for (int p = 0; p < passes_; ++p) {
            const size_t base = (size_t) p * (size_t) stride_;
            std::snprintf(buf, sizeof buf, "strata loop learn: table pass %d entry g %.5f", p + 1, (double) v_[base]);
            out.emplace_back(buf);
            for (int i = 0; i < core_end_ - core_start_; ++i) {
                std::snprintf(buf, sizeof buf, "strata loop learn: table pass %d layer %d dk %.5f mp %.5f", p + 1, core_start_ + i,
                              (double) v_[base + 1 + 2 * (size_t) i], (double) v_[base + 2 + 2 * (size_t) i]);
                out.emplace_back(buf);
            }
        }
    }

    /// Writes the values (and the settled flag) to `path`, whole or nothing.  Empty path: nothing to do.
    bool save(std::string& msg) const {
        if (path.empty()) return true;
        const std::string tmp = path + ".tmp";
        FILE* f = std::fopen(tmp.c_str(), "wb");
        if (f == nullptr) {
            msg = "cannot write " + tmp;
            return false;
        }
        const Header h = header(phase_ == Phase::Settled || (phase_ == Phase::Control));
        bool ok = std::fwrite(&h, sizeof h, 1, f) == 1;
        ok = ok && std::fwrite(v_.data(), sizeof(float), (size_t) n_, f) == (size_t) n_;
        ok = ok && std::fwrite(dl_.data(), sizeof(float), (size_t) n_, f) == (size_t) n_;
        std::vector<int8_t> d8((size_t) n_), l8((size_t) n_);
        for (int i = 0; i < n_; ++i) {
            d8[(size_t) i] = (int8_t) dir_[(size_t) i];
            l8[(size_t) i] = (int8_t) lost_[(size_t) i];
        }
        ok = ok && std::fwrite(d8.data(), 1, d8.size(), f) == d8.size();
        ok = ok && std::fwrite(l8.data(), 1, l8.size(), f) == l8.size();
        ok = std::fclose(f) == 0 && ok;
        std::error_code ec;
        if (ok) std::filesystem::rename(tmp, path, ec);
        if (!ok || ec) {
            std::filesystem::remove(tmp, ec);
            msg = "cannot write " + path;
            return false;
        }
        return true;
    }

    /// Reads `path` when its header is this layout (magic, version, loop type, scalar count, core range, passes).  False with the reason.
    bool load(const std::string& p, std::string& msg) {
        FILE* f = std::fopen(p.c_str(), "rb");
        if (f == nullptr) {
            msg = "no file";
            return false;
        }
        Header h{};
        bool ok = std::fread(&h, sizeof h, 1, f) == 1;
        const Header want_h = header(false);
        ok = ok && std::equal(h.magic, h.magic + 4, want_h.magic) && h.version == want_h.version && h.loop_type == want_h.loop_type &&
             h.n == want_h.n && h.core_start == want_h.core_start && h.core_end == want_h.core_end && h.passes == want_h.passes;
        if (!ok) {
            std::fclose(f);
            msg = "its header differs (magic, version, loop type, layout or core range)";
            return false;
        }
        std::vector<float> v((size_t) n_), dl((size_t) n_);
        std::vector<int8_t> d8((size_t) n_), l8((size_t) n_);
        ok = std::fread(v.data(), sizeof(float), v.size(), f) == v.size();
        ok = ok && std::fread(dl.data(), sizeof(float), dl.size(), f) == dl.size();
        ok = ok && std::fread(d8.data(), 1, d8.size(), f) == d8.size();
        ok = ok && std::fread(l8.data(), 1, l8.size(), f) == l8.size();
        std::fclose(f);
        if (!ok) {
            msg = "truncated";
            return false;
        }
        for (int i = 0; i < n_; ++i) {
            const float x = v[(size_t) i];
            v_[(size_t) i] = clamp_value(i, std::isfinite(x) ? x : 0.0f);
            dl_[(size_t) i] = std::min(0.5f, std::max(0.0f, dl[(size_t) i]));
            dir_[(size_t) i] = d8[(size_t) i] < 0 ? -1 : 1;
            lost_[(size_t) i] = l8[(size_t) i] != 0 ? 1 : 0;
        }
        loaded_settled_ = h.settled != 0;
        msg = loaded_settled_ ? "settled" : "in progress";
        return true;
    }

private:
    enum class Arm { A, B };

    struct Header {
        char magic[4];
        uint32_t version;
        int32_t loop_type, n, core_start, core_end, passes, settled;
    };
    Header header(bool settled) const {
        Header h{};
        h.magic[0] = 'S';
        h.magic[1] = 'L';
        h.magic[2] = 'L';
        h.magic[3] = 'O';
        h.version = 1;
        h.loop_type = type_;
        h.n = n_;
        h.core_start = core_start_;
        h.core_end = core_end_;
        h.passes = passes_;
        h.settled = settled ? 1 : 0;
        return h;
    }

    float clamp_value(int i, float x) const {
        const bool entry = i % stride_ == 0;
        const float lo = entry ? 0.0f : -0.5f, hi = entry ? 1.0f : 0.5f;
        return std::min(hi, std::max(lo, x));
    }

    /// The values of the window that runs next.
    void refresh() {
        w_ = v_;
        if (phase_ == Phase::Test && arm_ == Arm::B) w_[(size_t) s_] = cand_;
        if (phase_ == Phase::Control && arm_ == Arm::B) std::fill(w_.begin(), w_.end(), 0.0f);
    }

    /// The next scalar to test and its candidate.  False (with why) when the learner settles instead.
    bool pick(std::string& why) {
        for (int k = 0; k < n_; ++k) {
            if (rr_ == 0 && round_started_ && !round_end(why)) return false;
            round_started_ = true;
            const int s = rr_;
            rr_ = (rr_ + 1) % n_;
            for (int t = 0; t < 2; ++t) {
                const int d = t == 0 ? dir_[(size_t) s] : -dir_[(size_t) s];
                const float c = clamp_value(s, v_[(size_t) s] + (float) d * dl_[(size_t) s]);
                if (c != v_[(size_t) s]) {
                    s_ = s;
                    cand_ = c;
                    test_dir_ = d;
                    return true;
                }
            }
        }
        why = "no scalar can move";
        return false;
    }

    /// The end of a round (every scalar tested once).  False: the settle condition holds.
    bool round_end(std::string& why) {
        ++rounds_;
        rounds_noacc_ = acc_in_round_ ? 0 : rounds_noacc_ + 1;
        acc_in_round_ = false;
        bool small = true;
        for (float d : dl_)
            if (d >= cfg.delta_min) {
                small = false;
                break;
            }
        if (small) {
            why = "every delta below the minimum";
            return false;
        }
        if (rounds_noacc_ >= cfg.rounds_max) {
            why = "no accepted move in the last rounds";
            return false;
        }
        return true;
    }

    void start_test() {
        std::string why;
        if (!pick(why)) {
            settle(why);
            return;
        }
        phase_ = Phase::Test;
        arm_ = Arm::A;
        pair_ = 0;
        no_sig_ = 0;
        dstat_ = paired::PairStats{};
        neg_ = pos_ = 0;
        fa_ = acc_sum_ = 0.0;
        fa_ok_ = false;
        acc_n_ = acc_neg_ = acc_pos_ = 0;
        stop_a_.clear();
        stop_b_.clear();
    }

    void observe_test(const Observation& o) {
        if (!o.has_e) {
            if (++no_sig_ >= cfg.no_signal_max) {
                disable("no signal: " + std::to_string(no_sig_) + " windows without a stand-in pair");
            }
            return;
        }
        no_sig_ = 0;
        if (arm_ == Arm::A) {
            ea_ = o.e;
            fa_ok_ = o.drafted > 0;
            fa_ = fa_ok_ ? (double) o.accepted / (double) o.drafted : 0.0;
            if (o.has_stop) stop_a_.push_back(o.stop);
            arm_ = Arm::B;
            return;
        }
        const double d = o.e - ea_;
        dstat_.add(d);
        if (d < 0) ++neg_;
        else if (d > 0) ++pos_;
        if (fa_ok_ && o.drafted > 0) {   // a pair counts for the acceptance when both windows drafted
            const double da = (double) o.accepted / (double) o.drafted - fa_;
            acc_sum_ += da;
            ++acc_n_;
            if (da < 0) ++acc_neg_;
            else if (da > 0) ++acc_pos_;
        }
        if (o.has_stop) stop_b_.push_back(o.stop);
        arm_ = Arm::A;
        if (++pair_ >= cfg.pairs) decide();
    }

    void decide() {
        const size_t s = (size_t) s_;
        const long long n = neg_ + pos_;
        const double p_err = n > 0 ? paired::sign_test_upper(neg_, n) : 1.0;
        const bool err_ok = n > 0 && dstat_.mean < 0.0 && p_err < cfg.alpha;
        // the stop guard: B's stop-id error against A's, paired in sample order
        const size_t m = std::min(stop_a_.size(), stop_b_.size());
        long long sp = 0, sn = 0;
        double sg = 0.0;
        for (size_t i = 0; i < m; ++i) {
            const double g = stop_b_[i] - stop_a_[i];
            sg += g;
            if (g > 0) ++sp;
            else if (g < 0) ++sn;
        }
        const double stop_mean = m > 0 ? sg / (double) m : 0.0;
        const double stop_p = sp + sn > 0 ? paired::sign_test_upper(sp, sp + sn) : 1.0;
        const bool stop_block = m > 0 && stop_mean > cfg.stop_margin && stop_p < cfg.alpha;
        // the draft acceptance guard
        // a clear drop only: the mean of the pairs' (B - A) acceptance is below -acc_margin AND the sign test of the pairs where B was lower
        // gives p < alpha (a raw difference of two small counts is mostly noise: 1-2 points run to run)
        const double acc_mean = acc_n_ > 0 ? acc_sum_ / (double) acc_n_ : 0.0;
        const double acc_p = acc_neg_ + acc_pos_ > 0 ? paired::sign_test_upper(acc_neg_, acc_neg_ + acc_pos_) : 1.0;
        const bool acc_block = acc_n_ > 0 && acc_mean < -cfg.acc_margin && acc_p < cfg.alpha;
        const bool accept = err_ok && !stop_block && !acc_block;
        const char* guard = stop_block ? "stop" : (acc_block ? "accept" : "ok");
        const float old = v_[s];
        dirty_ = true;
        if (accept) {
            v_[s] = cand_;
            lost_[s] = 0;
            dir_[s] = test_dir_;
            acc_in_round_ = true;
            line("accept", s_, old, cand_, dstat_.mean, p_err, guard);
        } else {
            if (lost_[s]) {
                dl_[s] *= 0.5f;
                dir_[s] = 1;
                lost_[s] = 0;
            } else {
                lost_[s] = 1;
                dir_[s] = -test_dir_;
            }
            line("reject", s_, old, old, dstat_.mean, p_err, guard);
        }
        start_test();
    }

    void observe_control(const Observation& o) {
        if (!o.has_e) {
            if (++no_sig_ >= cfg.no_signal_max) disable("no signal in the controls");
            return;
        }
        no_sig_ = 0;
        if (arm_ == Arm::A) {
            ea_ = o.e;   // the learned values
            arm_ = Arm::B;
            return;
        }
        const double d = ea_ - o.e;   // learned minus identity
        arm_ = Arm::A;
        ctrl_bad_ = d > 0.0 ? ctrl_bad_ + 1 : 0;
        char buf[200];
        std::snprintf(buf, sizeof buf, "strata loop learn: control param -1 v - -> - dE %.6g p - guard ok (%d worse in a row of %d)", d,
                      ctrl_bad_, cfg.control_bad);
        log_.push_back(buf);
        if (ctrl_bad_ >= cfg.control_bad) {
            reopen();
        } else {
            phase_ = Phase::Settled;
            since_ctrl_ = 0;
        }
    }

    void settle(const std::string& why) {
        phase_ = Phase::Settled;
        since_ctrl_ = 0;
        ctrl_bad_ = 0;
        char buf[220];
        std::snprintf(buf, sizeof buf, "strata loop learn: settle param -1 v - -> - dE 0 p 1 guard ok (%s, after %lld windows)", why.c_str(),
                      win_);
        log_.push_back(buf);
        table(log_);
        save_now();
    }

    void reopen() {
        std::fill(v_.begin(), v_.end(), 0.0f);
        std::fill(dl_.begin(), dl_.end(), (float) cfg.delta0);
        std::fill(dir_.begin(), dir_.end(), 1);
        std::fill(lost_.begin(), lost_.end(), 0);
        rr_ = 0;
        round_started_ = false;
        rounds_ = 0;
        rounds_noacc_ = 0;
        acc_in_round_ = false;
        loaded_settled_ = false;
        char buf[220];
        std::snprintf(buf, sizeof buf, "strata loop learn: reopen param -1 v - -> - dE 0 p 1 guard ok (%d controls worse in a row; values back to identity)",
                      ctrl_bad_);
        log_.push_back(buf);
        save_now();
        start_test();
    }

    void line(const char* what, int s, float old, float now, double de, double p, const char* guard) {
        char buf[240];
        std::snprintf(buf, sizeof buf, "strata loop learn: %s param %d v %.5f -> %.5f dE %.6g p %.3g guard %s", what, s, (double) old,
                      (double) now, de, p, guard);
        log_.push_back(buf);
    }

    void save_now() {
        std::string msg;
        if (!save(msg) && !msg.empty()) log_.push_back("strata loop learn: " + msg);
        saved_win_ = win_;
        dirty_ = false;
    }

    // ---- state
    int passes_ = 0, core_start_ = 0, core_end_ = 0, type_ = 0, stride_ = 1, n_ = 0;
    std::vector<float> v_, dl_, w_, dev_;
    std::vector<int> dir_;
    std::vector<char> lost_;
    Phase phase_ = Phase::Off;
    bool loaded_settled_ = false;
    std::vector<std::string> log_;
    long long win_ = 0, saved_win_ = 0;

    int rr_ = 0;                 // round robin: the next scalar
    bool round_started_ = false;
    long long rounds_ = 0, rounds_noacc_ = 0;
    bool acc_in_round_ = false;
    int s_ = 0;                  // the scalar under test
    float cand_ = 0.0f;         // its B value
    int test_dir_ = 1;
    Arm arm_ = Arm::A;
    int pair_ = 0;
    double ea_ = 0.0;            // E of the last A window
    paired::PairStats dstat_;
    long long neg_ = 0, pos_ = 0, no_sig_ = 0;
    double fa_ = 0.0;            // the acceptance fraction of the last A window
    bool fa_ok_ = false;         // ... and whether it had drafts
    double acc_sum_ = 0.0;       // the pairs' B - A acceptance fractions
    long long acc_n_ = 0, acc_neg_ = 0, acc_pos_ = 0;
    bool dirty_ = false;         // values or search state changed since the last save
    std::vector<double> stop_a_, stop_b_;
    long long since_ctrl_ = 0;
    int ctrl_bad_ = 0;
};

}  // namespace strata::core::loop_learn
