// Strata. src/dsv41/ds4_standin_tune.hpp - the DeepSeek engine's stand-in budget tuner (host logic, no CUDA).
//
// The rules are the Qwen engine's (src/core/verify.cpp: STRATA_ROUTE_BUDGET_AUTO, STRATA_FRAGILE_BRAKE, the fragile_k learning,
// the standin-tune.txt file), ported to one token per decode step.  Left out on purpose: the per-size-class learning, the rollback and
// the DYN budget.  (The control ring is here since 9 Nov; Q6, 29 Nov: the paired sequential tests, the cut guard, the explore cuts and the
// margin test, docs/Q6-ds.md.)
//
// The engine asks budget_for_next_token() before each decode token, runs the token at that budget, and reports it with
// end_token(): its wall seconds, whether stand-ins were taken and, when the token was re-checked, its top-two logit gap, its risk
// and whether the top token flipped.  A re-check happens when gap < k * risk (k: this header's k()).
//
// Two loops run on top of each other:
//  - The AUTO search keeps ONE base budget b.  An INTERLEAVED test runs two arms over the same stretch of decode, so content drift
//    cancels: the base arm at req_b and the candidate arm at req_b * s^d (s: the step, 1.25 at the start; d: the direction, +1 up
//    or -1 down).  Runs of kAutoRun tokens alternate between the arms.  A test ends when both arms have kAutoMin tokens.  The
//    candidate wins at >= 1.02 times the base's speed (tokens per second); then b moves to it.  (Q6: STRATA_TUNE_PAIRED, default on:
//    every pair of runs, one per arm, gives d = ln(rate_cand / rate_base) and the test decides on mean(d) +- 2 se against ln(1.03)
//    - ds4_paired_test.hpp; =0 restores the point comparison above.)
//  - The BRAKE gives each request its own budget req_b, which the arms scale.  It brakes on evidence against measured references
//    (no fixed thresholds): band re-checks that flip against the control re-checks' noise floor, or a request's flip rate against
//    the lifetime's.  Clean stretches grow it back.  set_brake_legacy(true) restores the old fixed-threshold rule.
//  - With the mask learner on (DS4_MASK=learn), every other test is a MASK test: the same interleaved arms, both at req_b, the arms being
//    the mask's levels for the base (p, g) and for a candidate one step deeper or shallower.  The model decides the step and what a win
//    keeps (begin / end hooks); this header only schedules it and reports the verdict.  A mask test does not move b.
// k (the close-call factor) learns from the flips of every 50 re-checks.
//
// State that outlives a process is kept in a text file (save / load): lines "budget", "k", "step", "clean", "tests", "lastwin",
// "alltok", "allfl" (the brake's lifetime counts), "ctrl".
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "ds4_paired_test.hpp"

namespace strata::ds4 {

class StandinTune {
public:
    // Q7 (STRATA_FRAGILE_CLASS=1, opt-in; port of the Qwen engine's per-size-class brake, route_class_end): each request size class
    // c = floor(log2(state tokens at the decode start)), the last class taking the rest, learns its start fraction s of b (initial 0.5,
    // x0.8 after a braked request, x1.1 after a clean one, at least 0.05 and at most 1) and its clean level L (the highest budget a clean
    // request finished at; 0 = unknown).  A clean request: >= kBrakeTokMin tokens and a Wilson 90% upper bound of its flips per token
    // <= 0.01.  A brake stops at L while L is known; a flip at L lowers L.  Kept in standin-tune.txt as "class <c> start <s> clean <L>".
    void set_classes(bool on) { classes_on_ = on; }
    bool classes() const { return classes_on_; }
    // The request's class learning, once per request: begin_request runs it for the request before, and the engine calls it at a
    // request's end so the state file holds it.  Off, or no brake: nothing changes.
    void learn_request() {
        if (!req_started_ || req_learned_) return;
        req_learned_ = true;
        if (!classes_on_ || !brake_on_) return;
        const int k = req_cls_;
        cls_seen_[k] = true;
        double lo = 0.0, hi = 0.0;
        wilson90(req_fl_all_, req_tok_all_, lo, hi);
        const bool clean = req_tok_all_ >= kBrakeTokMin && hi <= 0.01;
        if (req_brakes_ > 0) cls_start_[k] = std::max(0.05f, 0.8f * cls_start_[k]);
        if (clean) {
            cls_start_[k] = std::min(1.0f, 1.1f * cls_start_[k]);
            cls_clean_[k] = std::max(cls_clean_[k], (double) req_b_);
        }
    }
    // The request's class line for the stats.
    std::string class_line() const {
        char buf[160];
        std::snprintf(buf, sizeof buf, "size class %d: start %.3f, clean level %.3f", req_cls_, (double) cls_start_[req_cls_],
                      cls_clean_[req_cls_]);
        return buf;
    }

    // b0: the start of the base budget (also the ceiling's base while nothing is learned); k0: the start of k (k_pinned: k never
    // learns or updates); brake_on: the per-request brake (off: every request runs at b).  Call once, before the first request.
    void configure(float b0, float k0, bool k_pinned, bool brake_on) {
        b0_ = clamp_b((double) b0);
        b_ = b0_;
        k_ = clamp_k((double) k0);
        k_pinned_ = k_pinned;
        brake_on_ = brake_on;
        req_b_ = brake_on_ ? 0.5f * b_ : b_;
    }

    // A request starts: its budget is half the base budget (the class start of the Qwen engine) when the brake is on, else b.
    // The finished request's tokens and flips join the lifetime counts (the brake's reference); when the lifetime passes 200000 tokens
    // both halve, a slow decay.  The request's band counts reset.
    // size: the state's tokens at the decode start (the size class of STRATA_FRAGILE_CLASS; ignored when classes are off).
    void begin_request(long long size = 0) {
        learn_request();   // (the request before: its class, when on; the counts below are still its own)
        all_tok_ += req_tok_all_;
        all_fl_ += req_fl_all_;
        req_tok_all_ = req_fl_all_ = 0;
        if (all_tok_ > 200000) {
            all_tok_ /= 2;
            all_fl_ /= 2;
        }
        req_b_ = brake_on_ ? start_budget(size) : b_;
        req_rc_ = req_fl_ = req_tok_ = req_wins_ = 0;
        req_band_n_ = req_band_f_ = 0;
        req_brakes_ = 0;
        rb_flip_pos_.clear();
        rb_brake_taken_ = rb_brake_seq_;   // (a brake of the request before is not this one's)
        req_started_ = true;
        req_learned_ = false;
    }

    // The budget the next decode token runs at.  Chooses its arm (a scheduled run of the running test, or the base arm when no test
    // can start); the brake's grow check runs every kBrakeWindows tokens of the request.
    float budget_for_next_token() {
        if (brake_on_ && ++req_wins_ % kBrakeWindows == 0) grow_check();
        schedule();
        return arm_budget();
    }

    // STRATA_MASK=learn: mask tests alternate with the budget tests.  begin() starts a mask test when it can (false: none testable now,
    // the budget test runs instead); end() gets the verdict (won: keep the candidate's (p, g)).  Call once, after configure().
    struct MaskEnd {
        bool won = false, quality = true;          ///< the speed rule (candidate >= 1.02 x base) and the quality rule
        double sb = 0.0, sc = 0.0;                 ///< base and candidate tokens per second
        double pb = 0.0, pc = 0.0;                 ///< base and candidate flips per token
        long long tok[2] = {0, 0}, rc[2] = {0, 0}; ///< tokens and re-checks per arm (0 base, 1 candidate)
        // Q6 (the paired test): won is then the paired verdict (a move), and the model keeps the candidate at once (no "two wins" rule)
        bool paired = false;                       ///< the verdict is the paired sequential test's
        long long pairs = 0;                       ///< pairs made
        double mean_d = 0.0, se_d = 0.0;           ///< mean of d = ln(rate_cand / rate_base) and its standard error
        int reason = 0;                            ///< paired::Reason as an int (paired::reason_name)
    };
    void mask_learn(std::function<bool()> begin, std::function<void(const MaskEnd&)> end) {
        mask_begin_ = std::move(begin);
        mask_end_ = std::move(end);
        mask_ok_ = true;
    }

    // ---- Q6 switches (docs/Q6-ds.md); call after configure(), before the first request ----
    // The paired sequential test (default on): a budget / mask / margin test decides on the pairs' mean log speed ratio (ds4_paired_test.hpp);
    // off: the point comparison of before (candidate >= 1.02 x base) and, for the mask, the model's two-wins rule.
    void set_paired(bool on) { paired_on_ = on; }
    bool paired_mode() const { return paired_on_; }
    // 5 Dec: the calibration burst (shorter budget tests) and the settled rule (see kSettleQuiet).  settled() is a count of the tuner's own
    // tests, so it is saved with the state and a later start begins settled when the last tests kept the base.
    void set_burst(bool on) { burst_ = on; }
    bool burst() const { return burst_; }
    long long auto_min() const { return burst_ ? (long long) kAutoMinBurst : (long long) kAutoMin; }
    void set_settle_quiet(int n) { if (n >= 1 && n <= 1000) settle_quiet_ = n; }
    bool settled() const { return quiet_ >= (long long) settle_quiet_; }
    long long quiet_tests() const { return quiet_; }
    // The minimum effect of a move (a fraction: 0.03 = 3%); values outside (0, 1) are ignored.
    void set_min_effect(double me) {
        if (me > 0.0 && me < 1.0) min_effect_ = me;
    }
    // The cut guard (default on, with the paired test): the candidate's re-checks per token against twice the base's blocks a move.
    void set_cut_guard(bool on) { cut_guard_ = on; }
    // Explore cuts (default off, 0): with no normal cut, every n-th token that took stand-ins and has gap / risk in [k_eff, 8 k_eff) is
    // re-checked anyway (explore_due), so the ring sees flips ABOVE k and k can rise as well as fall.  Costs about 1/n extra exact passes.
    void set_explore_every(long long n) { explore_every_ = n < 0 ? 0 : n; }
    long long explore_every() const { return explore_every_; }
    // The margin test (default off; needs the paired test and the explore cuts): k_eff = m x k_safe is the cut threshold; m (0.6 .. 1.5,
    // start m0) is a third kind of test in the rotation budget -> mask -> margin -> budget.
    void set_margin_test(bool on, double m0 = 1.0) {
        margin_want_ = on;
        m_ = std::max(paired::kMarginLo, std::min(paired::kMarginHi, m0));
    }
    bool margin_on() const { return margin_want_ && paired_on_ && explore_every_ > 0; }
    double margin() const { return m_; }

    // The token's re-check is skipped by the k gate (it took stand-ins; its gap is not a close call): a counter for the report line.
    void note_skipped() { ++stat_skipped_; }
    // True when this token (no normal cut: gap >= k x risk) is an explore cut: every explore_every-th such token whose gap / risk lies in
    // [k, 8k).  The caller then re-checks it and reports end_token(..., explore = true).  Deterministic, not a random draw.
    bool explore_due(float gap, float risk) {
        if (explore_every_ <= 0 || !(risk > 0.0f) || !std::isfinite(gap / risk)) return false;
        if (++explore_elig_ % explore_every_ != 0) return false;
        const double ke = (double) k(), ratio = (double) (gap / risk);
        return ratio >= ke && ratio < 8.0 * ke;
    }

    /// The close-call factor the next token is cut at: k_safe (the evidence's) times the arm's margin m.  Valid after budget_for_next_token.
    float k() const { return (float) ((double) k_ * (margin_testing_ && arm_ == 1 ? cand_m_ : m_eff())); }
    float k_safe() const { return k_; }      ///< the evidence's k (what is saved, what the ring and the band brake use)
    float b() const { return b_; }           ///< the base budget (the search's b)
    bool mask_testing() const { return mask_testing_; }   ///< the running test is a mask test
    int arm() const { return arm_; }                      ///< the arm of the token being run (valid after budget_for_next_token)
    float req_b() const { return req_b_; }   ///< this request's budget (the base arm's)
    long long lifetime_tok() const { return all_tok_; }   ///< the brake's lifetime tokens (finished requests)
    long long lifetime_fl() const { return all_fl_; }     ///< and its flips
    // The legacy brake (STRATA_FRAGILE_BRAKE_LEGACY=1): the fixed Wilson thresholds of the first port. Default off.
    void set_brake_legacy(bool on) { brake_legacy_ = on; }
    bool brake_enabled() const { return brake_on_; }   ///< the per-request brake is on (configure's brake_on)

    // DS4_ROLLBACK=1 (opt-in; docs/ROLLBACK-ds.md): the flips' state positions, a faster brake (>= kBrakeFlips flips within the last
    // kRecentTok positions, besides the evidence brakes) and the brake's evidence for the caller's rewind.  Off: nothing is recorded
    // and brake_check is unchanged.  token_pos: the state position the token about to be reported was fed at (call before end_token).
    void set_rollback(bool on) { rb_on_ = on; }
    bool rollback() const { return rb_on_; }
    void token_pos(long long p) { rb_tok_pos_ = p; }
    /// True once per brake since the last call: the first and last flip position the brake rests on, and the budget before and after.
    bool take_brake(long long& first, long long& last, float& old_b, float& new_b) {
        if (rb_brake_seq_ == rb_brake_taken_) return false;
        rb_brake_taken_ = rb_brake_seq_;
        first = rb_first_;
        last = rb_last_;
        old_b = rb_old_;
        new_b = rb_new_;
        return true;
    }
    /// A rewind: the flips recorded so far belong to tokens that are gone.
    void rollback_reset() { rb_flip_pos_.clear(); }

    // After a decode token.  secs: its wall time, a re-run included.  rechecked: stand-ins were taken and the gap test sent it to a
    // re-run; gap / risk: its top-two logit gap and risk (used when rechecked); flipped: the re-run's top token differs.
    // explore (Q6): the re-check was an explore cut (explore_due), not a normal one.
    void end_token(double secs, bool rechecked, float gap, float risk, bool flipped, bool explore = false) {
        const int a = arm_;
        if (testing_) {   // an arm's time and tokens: the test's own tokens only
            secs_[a] += secs;
            pt_secs_[a] += secs;
            ++tok_[a];
            pt_tok_[a] += 1.0;
            ++n_[a];
        }
        ++req_tok_;
        ++req_tok_all_;
        if (rechecked) {
            ++stat_rechecks_;
            if (explore) {
                ++stat_explore_;
                if (testing_) {   // the margin test's quality veto: the explore cuts of the arm and their flips
                    ++xrc_[a];
                    if (flipped) ++xfl_[a];
                }
            }
            ++req_rc_;
            if (flipped) {
                ++req_fl_;
                ++req_fl_all_;
                if (rb_on_) {   // DS4_ROLLBACK: where the flip is (the state position its token was fed at)
                    rb_flip_pos_.push_back(rb_tok_pos_);
                    if ((int) rb_flip_pos_.size() > kFlipPosCap) rb_flip_pos_.erase(rb_flip_pos_.begin());
                }
            }
            ++rc_[a];
            if (flipped) ++fl_[a];
            // the k ring: this re-check's ratio and flip, the last kKWindow re-checks
            const float ratio = risk > 0.0f && std::isfinite(gap / risk) ? gap / risk : 0.0f;
            ring_ratio_[ring_pos_] = ratio;
            ring_flip_[ring_pos_] = flipped;
            // the brake's boundary band: a re-check at ratio >= 0.5 k; its flips there mean flips leak past k
            if (ratio >= 0.5f * k_) {
                ++req_band_n_;
                if (flipped) ++req_band_f_;
            }
            ring_pos_ = (ring_pos_ + 1) % kKRing;
            if (ring_n_ < kKRing) ++ring_n_;
            if (++rc_total_ % kKWindow == 0) k_update();
            brake_check();
        }
        if (testing_) {
            if (paired_on_) {
                // the second run of a pair (runs 2j, 2j+1: one run per arm) ended with this token: one more sample, then the look
                if (run_left_ == 0 && (runs_ - 1) % 2 == 1) pair_done();
            } else {
                const long long need = mask_testing_ ? (long long) kMaskMin : (long long) auto_min();   // (a mask test: 4x, see kMaskMin)
                if (n_[0] >= need && n_[1] >= need) test_done_point();
            }
        }
        if (++stat_tok_ % kReportEvery == 0) report_line();
    }

    // ---- the noise floor (9 Nov, the Qwen engine's control re-checks): a control re-check runs the exact pass a second time and
    // compares the two exact top tokens.  A difference is noise (no stand-in is involved); their rate's Wilson upper bound is the floor the
    // k evidence must clear.  Due on every 2nd re-check until kCtrlMin controls are kept, then every ctrl_every-th
    // (STRATA_FRAGILE_CTRL_EVERY, default 32; 0 off).
    void set_ctrl_every(long long n) { ctrl_every_ = n < 0 ? 0 : n; }
    bool control_due() {
        if (ctrl_every_ <= 0) return false;
        const long long every = ctrl_cnt_ < kCtrlMin ? 2 : ctrl_every_;
        return ++ctrl_tick_ % every == 0;
    }
    void note_control(bool differed) {
        push_ctrl(differed);
        ++ctrl_req_;
        // 6fa52a9c5 (Q6): the cumulative count and flips of every control ever kept (saved), beside the last kCtrlRing in the ring
        ++ctrl_seen_;
        if (differed) ++ctrl_flips_;
        ++stat_controls_;
    }
    int ctrl_count() const { return ctrl_cnt_; }
    long long ctrl_seen() const { return ctrl_seen_; }      ///< all control re-checks kept (this and earlier processes)
    long long ctrl_flips() const { return ctrl_flips_; }    ///< and how many of them differed
    double ctrl_hi() const {
        long long f = 0;
        for (int i = 0; i < ctrl_cnt_; ++i) f += ctrl_ring_[i] ? 1 : 0;
        double lo = 0.0, hi = 1.0;
        wilson90(f, ctrl_cnt_, lo, hi);
        return hi;
    }
    long long take_ctrl_req() { const long long v = ctrl_req_; ctrl_req_ = 0; return v; }

    // Writes the state to path (through a temp file, then renamed).  False when the file cannot be written.
    bool save(const std::string& path) const {
        const std::string tmp = path + ".tmp";
        FILE* f = std::fopen(tmp.c_str(), "w");
        if (f == nullptr) return false;
        bool ok = std::fprintf(f, "budget %.9g\n", (double) b_) > 0;
        ok = ok && std::fprintf(f, "k %.9g\n", (double) k_) > 0;
        ok = ok && std::fprintf(f, "step %.9g\n", (double) step_) > 0;
        ok = ok && std::fprintf(f, "clean %.9g\n", b_clean_) > 0;
        ok = ok && std::fprintf(f, "tests %lld\n", tests_) > 0;
        ok = ok && std::fprintf(f, "lastwin %d\n", last_win_) > 0;
        // 5 Dec: the settled rule's count, and the derived line the calibration reads ("settled 1" once the tuner has settled)
        ok = ok && std::fprintf(f, "quiet %lld\n", quiet_) > 0;
        ok = ok && std::fprintf(f, "settled %d\n", settled() ? 1 : 0) > 0;
        ok = ok && std::fprintf(f, "alltok %lld\n", all_tok_) > 0;
        ok = ok && std::fprintf(f, "allfl %lld\n", all_fl_) > 0;
        // Q6: the margin m and its step (m is kept whether or not the margin test is on: the file never loses what was learned)
        ok = ok && std::fprintf(f, "margin %.9g\n", m_) > 0;
        ok = ok && std::fprintf(f, "mstep %.9g\n", (double) mstep_.step) > 0;
        for (int k = 0; k < kClasses && ok; ++k)   // (Q7) the size classes seen: "class <c> start <s> clean <L>"
            if (cls_seen_[(size_t) k])
                ok = ok && std::fprintf(f, "class %d start %.9g clean %.9g\n", k, (double) cls_start_[(size_t) k], cls_clean_[(size_t) k]) > 0;
        {   // the control ring, oldest first, as 0/1 characters; and the cumulative counts of every control kept (6fa52a9c5)
            std::string bits;
            for (int i = 0; i < ctrl_cnt_; ++i) bits += ctrl_ring_[(ctrl_pos_ - ctrl_cnt_ + i + kCtrlRing) % kCtrlRing] ? '1' : '0';
            if (!bits.empty()) ok = ok && std::fprintf(f, "ctrl %s\n", bits.c_str()) > 0;
            if (ctrl_seen_ > 0) {
                ok = ok && std::fprintf(f, "ctrlseen %lld\n", ctrl_seen_) > 0;
                ok = ok && std::fprintf(f, "ctrlflips %lld\n", ctrl_flips_) > 0;
            }
        }
        ok = std::fclose(f) == 0 && ok;
        std::error_code ec;
        if (ok) std::filesystem::rename(tmp, path, ec);   // (std::filesystem, not std::rename: Windows' rename fails on an existing file)
        if (ok && !ec) return true;
        std::remove(tmp.c_str());
        return false;
    }

    // Reads the state from path.  False when the file is missing, has no budget line, or is cut short (a line without its newline:
    // then nothing is taken).  b and clean, step, tests and lastwin are taken as saved; k is taken unless k is pinned.  Call before the
    // first request.
    bool load(const std::string& path) {
        std::ifstream f(path);
        if (!f) return false;
        double budget = -1.0, k = -1.0, step = -1.0, clean = -1.0, tests = -1.0, lastwin = 2.0, alltok = 0.0, allfl = 0.0;
        double quiet = -1.0;   // (5 Dec; a file of before has none: the tuner starts unsettled)
        double margin = -1.0, mstep = -1.0, ctrlseen = 0.0, ctrlflips = 0.0;   // (Q6; a file of before has none of them)
        std::string ctrl;   // the control ring (0/1 characters, oldest first): applied only once the whole file has been read
        bool has_ctrl = false;
        std::string line;
        while (std::getline(f, line)) {
            if (f.eof()) return false;   // the last line has no newline: the file was cut short
            char key[32] = "";
            double v = 0.0;
            if (line.compare(0, 6, "class ") == 0) {   // (Q7) "class <c> start <s> clean <L>": a size class's learned start and clean level
                int c = -1;
                double s = 0.0, cl = -1.0;
                if (std::sscanf(line.c_str(), "class %d start %lf clean %lf", &c, &s, &cl) == 3 && c >= 0 && c < kClasses && s > 0.0 && cl >= 0.0) {
                    cls_start_[(size_t) c] = std::min(1.0f, std::max(0.05f, (float) s));
                    cls_clean_[(size_t) c] = cl;
                    cls_seen_[(size_t) c] = true;
                }
                continue;
            }
            if (line.compare(0, 5, "ctrl ") == 0) {
                ctrl = line.substr(5);
                has_ctrl = true;
                continue;
            }
            if (std::sscanf(line.c_str(), "%31s %lf", key, &v) != 2) continue;
            if (std::strcmp(key, "budget") == 0) budget = v;
            else if (std::strcmp(key, "k") == 0) k = v;
            else if (std::strcmp(key, "step") == 0) step = v;
            else if (std::strcmp(key, "clean") == 0) clean = v;
            else if (std::strcmp(key, "tests") == 0) tests = v;
            else if (std::strcmp(key, "lastwin") == 0) lastwin = v;
            else if (std::strcmp(key, "alltok") == 0) alltok = v;
            else if (std::strcmp(key, "allfl") == 0) allfl = v;
            else if (std::strcmp(key, "quiet") == 0) quiet = v;
            else if (std::strcmp(key, "margin") == 0) margin = v;
            else if (std::strcmp(key, "mstep") == 0) mstep = v;
            else if (std::strcmp(key, "ctrlseen") == 0) ctrlseen = v;
            else if (std::strcmp(key, "ctrlflips") == 0) ctrlflips = v;
        }
        if (budget < 0.0) return false;
        // the control ring is checked whole before anything is applied (6fa52a9c5: refuses values other than 0/1 and more than the ring
        // holds): a bad ring is ignored - the controls are measured again - and the rest of the file is still taken
        bool ctrl_ok = has_ctrl && ctrl.size() <= (size_t) kCtrlRing;
        for (size_t i = 0; ctrl_ok && i < ctrl.size(); ++i) ctrl_ok = ctrl[i] == '0' || ctrl[i] == '1';
        if (has_ctrl && !ctrl_ok) ++ctrl_refused_;
        b_ = clamp_b(budget);
        req_b_ = brake_on_ ? 0.5f * b_ : b_;
        if (k > 0.0 && !k_pinned_) k_ = clamp_k(k);
        if (step > 0.0) step_ = std::min(2.0f, std::max(1.1f, (float) step));
        if (clean >= 0.0) b_clean_ = clean;
        if (tests >= 0.0) tests_ = (long long) tests;
        if (quiet >= 0.0) quiet_ = (long long) quiet;
        if (lastwin == -1.0 || lastwin == 0.0 || lastwin == 1.0) last_win_ = (int) lastwin;
        all_tok_ = alltok > 0.0 ? (long long) alltok : 0;   // (a missing line is 0)
        all_fl_ = allfl > 0.0 ? (long long) allfl : 0;
        if (margin >= paired::kMarginLo && margin <= paired::kMarginHi) m_ = margin;
        if (mstep > 0.0) mstep_.step = std::min(2.0f, std::max(1.1f, (float) mstep));
        if (ctrl_ok) {
            ctrl_cnt_ = 0;
            ctrl_pos_ = 0;
            long long fl = 0;
            for (char c : ctrl) {
                push_ctrl(c == '1');
                if (c == '1') ++fl;
            }
            ctrl_req_ = 0;
            // the cumulative counts: the saved ones when they hold together (seen >= the ring, flips between the ring's and seen), else the ring's
            const long long n = (long long) ctrl.size();
            const long long seen = ctrlseen >= (double) n && ctrlseen < 1e15 ? (long long) ctrlseen : n;
            long long cf = ctrlflips >= (double) fl && ctrlflips <= (double) seen ? (long long) ctrlflips : fl;
            if (seen == n) cf = fl;
            ctrl_seen_ = seen;
            ctrl_flips_ = cf;
        }
        return true;
    }

    // One line: b, k, req_b, tests, wins, brakes.
    std::string stats() const {
        char buf[384];
        const double all_rate = all_tok_ > 0 ? (double) all_fl_ / (double) all_tok_ : 0.0;
        std::snprintf(buf, sizeof buf,
                      "b %.3f k %.3f req_b %.3f tests %lld wins %lld brakes %lld; noise floor %.3f from %d control re-checks"
                      "; lifetime flips/token %.4f over %lld tokens; %s tests, margin %.3f, %lld controls ever",
                      (double) b_, (double) k_, (double) req_b_, tests_, wins_, brakes_, ctrl_hi(), ctrl_cnt_, all_rate, all_tok_,
                      paired_on_ ? "paired" : "point", m_eff(), ctrl_seen_);
        return buf;
    }

private:
    // (kAutoMin counts tokens here: our Qwen engine's 96 were decode windows of several tokens each.  At 96 tokens an arm never reaches
    // kAutoTokMin or kCleanTok, so the quality gate and the clean ceiling would never act; 400 lets both act as they do there.)
    // kMaskMin: a mask test's tokens per arm, 4x the budget test's - shorter tests walked the mask's depth back and forth on noise (Qwen, 6 Nov)
    enum { kAutoRun = 8, kAutoMin = 400, kAutoTokMin = 200, kCleanTok = 400, kMaskMin = 1600 };
    // 5 Dec, the calibration burst (STRATA_STANDIN_BURST=1, tools/calibrate_ds.py): a budget test ends at kAutoMinBurst tokens an arm
    // (kAutoTokMin still applies: the quality gate acts at the burst's length; the clean ceiling needs kCleanTok, so the burst does not
    // raise it). The tuner is settled after kSettleQuiet budget tests in a row that kept the base (STRATA_STANDIN_SETTLE overrides it).
    enum { kAutoMinBurst = 200, kSettleQuiet = 4 };
    enum { kBrakeMin = 15, kBrakeWindows = 64, kBrakeTokMin = 100, kBrakeFlips = 3, kKWindow = 50 };
    enum { kRecentTok = 64, kFlipPosCap = 256 };   // DS4_ROLLBACK: the fast brake's window (state positions) and the flip positions kept
    enum { kClasses = 32 };   // Q7: request size classes (STRATA_FRAGILE_CLASS)
    // the k evidence (9 Nov port): the ring keeps kKRing re-checks; a threshold needs kEvidenceMinN entries, a raise kKRaiseMinN; the
    // lowering needs kKRingMin ring entries and kCtrlMin controls and stops at kKFloor
    enum { kKRing = 200, kEvidenceMinN = 8, kKRaiseMinN = 30, kKRingMin = 50, kCtrlMin = 20, kCtrlRing = 400 };   // (kCtrlRing 400: 6fa52a9c5 keeps the last 400 controls; was 256)
    enum { kReportEvery = 1024, kKindBudget = 0, kKindMask = 1, kKindMargin = 2 };   // (the report line's period in tokens; the test kinds)
    static constexpr float kKFloor = 0.005f;
    static constexpr double kZ = 1.6448536;   // the Wilson score's z for 90%

    // ---- the search state ----
    float b0_ = 0.1f;                  ///< the start of b: the ceiling's base while no clean level is learned
    float b_ = 0.1f;                   ///< the base budget (the search's b)
    float step_ = 1.25f;               ///< the candidate's step factor s (after a win in the same direction it grows to 2; after a loss it shrinks toward 1.1)
    int last_win_ = 0;                 ///< the direction of the last win (0: none yet)
    int first_ = 1;                    ///< the direction the next round tests first
    int stage_ = 0;                    ///< 0: the round tests first_; 1: the other direction against the same base
    double b_clean_ = 0.0;             ///< the learned ceiling: the largest candidate of a clean test (0: none yet)
    long long tests_ = 0, wins_ = 0, brakes_ = 0;   ///< tests finished, candidates that won, brakes (process total)
    long long quiet_ = 0;              ///< budget tests in a row that kept the base (the settled rule; saved as "quiet")
    bool burst_ = false;               ///< the calibration burst: shorter budget tests (auto_min)
    int settle_quiet_ = kSettleQuiet;  ///< how many quiet tests settle the tuner
    bool settle_said_ = false;         ///< the settled line was printed once in this process

    // ---- the running test ----
    bool testing_ = false;             ///< a test is running
    float cand_b_ = 0.1f;              ///< its candidate's search budget (b * s^d, clamped)
    int dir_ = 1;                      ///< its direction d
    long long n_[2] = {0, 0};          ///< its scheduled tokens per arm (0 base, 1 candidate)
    long long tok_[2] = {0, 0};        ///< its tokens per arm
    double secs_[2] = {0.0, 0.0};      ///< its wall seconds per arm
    long long rc_[2] = {0, 0};         ///< its re-checks per arm
    long long fl_[2] = {0, 0};         ///< its flips per arm
    long long runs_ = 0;               ///< its runs started
    int run_left_ = 0;                 ///< tokens left in the current run
    int run_arm_ = 0;                  ///< the current run's arm
    int arm_ = 0;                      ///< the arm of the token being run (set by budget_for_next_token)
    bool mask_testing_ = false;        ///< the running test is a mask test (both arms at req_b; the model's levels differ per arm)
    bool margin_testing_ = false;      ///< the running test is a margin test (both arms at req_b; arm 1 cuts at k_safe x cand_m_)
    int kind_ = kKindBudget;           ///< the running test's kind
    int next_kind_ = kKindBudget;      ///< the kind the next test is (the rotation budget -> mask -> margin -> budget)

    // ---- Q6: the paired test, the cut guard, the explore cuts, the margin ----
    bool paired_on_ = true;            ///< STRATA_TUNE_PAIRED (default on)
    bool cut_guard_ = true;            ///< STRATA_TUNE_CUT_GUARD (default on, with the paired test)
    double min_effect_ = paired::kMinEffectDefault;
    paired::PairStats pair_;           ///< the running test's pair statistics
    double pt_tok_[2] = {0.0, 0.0}, pt_secs_[2] = {0.0, 0.0};   ///< the running pair's tokens and seconds per arm
    long long explore_every_ = 0, explore_elig_ = 0;
    long long xrc_[2] = {0, 0}, xfl_[2] = {0, 0};               ///< the running test's explore cuts and their flips per arm
    bool margin_want_ = false;
    double m_ = 1.0;                   ///< the margin m (k_eff = m x k_safe)
    double cand_m_ = 1.0;              ///< the running margin test's candidate
    paired::BudgetStep mstep_;         ///< the margin test's step factor
    paired::DirState mdir_;            ///< and its direction state
    // counters for the report line (one line per kReportEvery tokens)
    long long stat_tok_ = 0, stat_rechecks_ = 0, stat_controls_ = 0, stat_explore_ = 0, stat_skipped_ = 0;
    long long stat_pairs_ = 0, stat_tests_ = 0, stat_changed_ = 0, stat_k_moves_ = 0;
    long long stat_reason_[6] = {0, 0, 0, 0, 0, 0};
    long long ctrl_seen_ = 0, ctrl_flips_ = 0, ctrl_refused_ = 0;   ///< every control kept (saved) and how many differed; refused ring loads
    double m_eff() const { return margin_on() ? m_ : 1.0; }

    // ---- the mask learner's hooks (mask_learn) ----
    bool mask_ok_ = false;             ///< the mask learner is on: the tests alternate
    std::function<bool()> mask_begin_;
    std::function<void(const MaskEnd&)> mask_end_;

    // ---- the brake (per request) ----
    bool brake_on_ = true;
    float req_b_ = 0.05f;              ///< this request's budget
    long long req_rc_ = 0, req_fl_ = 0;   ///< this request's re-checks and flips since its last brake
    long long req_tok_ = 0;            ///< this request's tokens since its last brake
    long long req_wins_ = 0;           ///< this request's tokens (the grow check every kBrakeWindows)
    long long req_tok_all_ = 0, req_fl_all_ = 0;   ///< this request's tokens and flips, never reset by a brake (joins the lifetime at begin_request)
    long long req_band_n_ = 0, req_band_f_ = 0;    ///< this request's boundary band: re-checks at ratio >= 0.5 k, and their flips (reset by a brake)
    long long all_tok_ = 0, all_fl_ = 0;           ///< the lifetime's tokens and flips (finished requests; saved as "alltok" / "allfl")
    bool brake_legacy_ = false;        ///< the legacy fixed-threshold brake (set_brake_legacy)
    // DS4_ROLLBACK (set_rollback): the flips' state positions since the last brake, the position of the token being reported, and the
    // evidence of the last brake (take_brake)
    bool rb_on_ = false;
    long long rb_tok_pos_ = 0;
    std::vector<long long> rb_flip_pos_;
    long long rb_brake_seq_ = 0, rb_brake_taken_ = 0;
    long long rb_first_ = -1, rb_last_ = -1;
    float rb_old_ = 0.0f, rb_new_ = 0.0f;
    // Q7 (STRATA_FRAGILE_CLASS): per size class, the start fraction, the clean level (0 = none) and whether it was seen; this request's
    // class and its brakes; the request's begin / learn state.
    bool classes_on_ = false;
    bool req_started_ = false, req_learned_ = false;
    int req_cls_ = 0;
    long long req_brakes_ = 0;
    std::vector<float> cls_start_ = std::vector<float>(kClasses, 0.5f);
    std::vector<double> cls_clean_ = std::vector<double>(kClasses, 0.0);
    std::vector<bool> cls_seen_ = std::vector<bool>(kClasses, false);

    // ---- k ----
    float k_ = 4.0f;
    bool k_pinned_ = false;
    float ring_ratio_[kKRing] = {};    ///< the last kKRing re-checks: gap / risk
    bool ring_flip_[kKRing] = {};      ///< and whether each flipped
    int ring_pos_ = 0, ring_n_ = 0;
    bool ctrl_ring_[kCtrlRing] = {};   ///< the last control re-checks: did the two exact passes differ
    int ctrl_pos_ = 0, ctrl_cnt_ = 0;
    long long ctrl_tick_ = 0, ctrl_every_ = 32, ctrl_req_ = 0;
    long long rc_total_ = 0;           ///< re-checks in this process (the k update every kKWindow)

    static double clamp_d(double v, double lo, double hi) { return std::min(hi, std::max(lo, v)); }
    static float clamp_b(double b) { return (float) clamp_d(b, 0.02, 4.0); }
    static float clamp_k(double k) { return (float) clamp_d(k, 0.005, 50.0); }

    // Wilson score interval at 90% for f flips in n: the flip rate's lower and upper bounds (0 and 1 when n is 0).
    static void wilson90(long long f, long long n, double& lo, double& hi) {
        if (n <= 0) {
            lo = 0.0;
            hi = 1.0;
            return;
        }
        const double z2 = kZ * kZ, nn = (double) n, p = (double) f / nn;
        const double centre = p + z2 / (2.0 * nn);
        const double half = kZ * std::sqrt(p * (1.0 - p) / nn + z2 / (4.0 * nn * nn));
        const double den = 1.0 + z2 / nn;
        lo = (centre - half) / den;
        hi = (centre + half) / den;
    }

    // The budget of the arm of the token being run: the base arm runs at req_b, the candidate at req_b * s^d (clamped; 0 stays 0).
    float arm_budget() const {
        if (arm_ == 0 || req_b_ <= 0.0f || kind_ != kKindBudget) return req_b_;   // (a mask or margin test runs both arms at req_b)
        return clamp_b((double) req_b_ * std::pow((double) step_, (double) dir_));
    }

    // Clears the arms' counts and times and starts the running test.
    void reset_arms() {
        n_[0] = n_[1] = tok_[0] = tok_[1] = rc_[0] = rc_[1] = fl_[0] = fl_[1] = 0;
        secs_[0] = secs_[1] = 0.0;
        runs_ = 0;
        run_left_ = 0;
        pair_ = paired::PairStats();
        pt_tok_[0] = pt_tok_[1] = 0.0;
        pt_secs_[0] = pt_secs_[1] = 0.0;
        xrc_[0] = xrc_[1] = xfl_[0] = xfl_[1] = 0;
        testing_ = true;
    }

    void push_ctrl(bool differed) {
        ctrl_ring_[ctrl_pos_] = differed;
        ctrl_pos_ = (ctrl_pos_ + 1) % kCtrlRing;
        if (ctrl_cnt_ < kCtrlRing) ++ctrl_cnt_;
    }

    // The rotation: the kind after cur (budget -> mask -> margin -> budget), skipping the kinds that are off; budget is always on.
    int rot_next(int cur) const {
        const bool on[3] = {true, mask_ok_, margin_on()};
        for (int s = 1; s <= 3; ++s) {
            const int k = (cur + s) % 3;
            if (on[k]) return k;
        }
        return kKindBudget;
    }

    // A margin test: the candidate m x step^d of its direction; at a bound it is a loss at once (no test, false).
    bool margin_begin() {
        const int d = mdir_.dir();
        double cand = 0.0;
        if (!paired::margin_candidate(m_, (double) mstep_.step, d, cand)) {
            mdir_.update(false, d);
            return false;
        }
        dir_ = d;
        cand_m_ = cand;
        margin_testing_ = true;
        kind_ = kKindMargin;
        reset_arms();
        return true;
    }

    // Starts a budget test of direction d at the base b.
    void begin_test(int d) {
        dir_ = d;
        kind_ = kKindBudget;
        cand_b_ = clamp_b((double) b_ * std::pow((double) step_, (double) d));
        reset_arms();
    }

    // The next direction: a win moves b to the candidate and tests that direction first next round; a loss tests the other direction
    // against the same base (stage 1); a second loss keeps b and tests the other direction first next round.
    void next_stage(bool won, int d) {
        if (won) {
            b_ = cand_b_;
            first_ = d;
            stage_ = 0;
        } else if (stage_ == 0) {
            stage_ = 1;
        } else {
            first_ = -first_;
            stage_ = 0;
        }
    }

    // Chooses the arm of the next token.  When no test is running, a test starts in a direction that can be tested: a candidate that
    // clamps to the base is not tested, nor is one above the ceiling (2 * b_clean, or 2 * b0 while none is learned).  Each call tries
    // both directions at most once; when neither can be tested the token runs the base arm unscheduled.
    void schedule() {
        // after a test the rotation (budget -> mask -> margin -> budget) names the next kind; a kind that cannot start now is skipped
        for (int guard = 0; guard < 3 && !testing_ && next_kind_ != kKindBudget; ++guard) {
            const int k = next_kind_;
            bool started = false;
            if (k == kKindMask) {   // DS4_MASK=learn: the mask's depth is tested when it can be now
                if (mask_begin_ && mask_begin_()) {
                    mask_testing_ = true;
                    kind_ = kKindMask;
                    reset_arms();
                    started = true;
                }
            } else if (k == kKindMargin) {
                started = margin_begin();
            }
            next_kind_ = started ? (int) kKindBudget : rot_next(k);
        }
        for (int tries = 0; !testing_ && tries < 2; ++tries) {
            const int d = stage_ == 0 ? first_ : -first_;
            const double cand = clamp_d((double) b_ * std::pow((double) step_, (double) d), 0.02, 4.0);
            const double ceiling = b_clean_ > 0.0 ? 2.0 * b_clean_ : 2.0 * (double) b0_;
            if (cand != (double) b_ && !(cand > (double) b_ && cand > ceiling))
                begin_test(d);
            else
                next_stage(false, d);   // clamped to the base, or above the ceiling: a loss without a test
        }
        if (!testing_) {
            arm_ = 0;
            return;
        }
        if (run_left_ == 0) {   // runs of kAutoRun tokens; run r is arm (r % 2) ^ ((r / 2) % 2), so each pair of runs alternates which arm is first
            run_arm_ = (int) ((runs_ % 2) ^ ((runs_ / 2) % 2));
            ++runs_;
            run_left_ = kAutoRun;
        }
        --run_left_;
        arm_ = run_arm_;
    }

    // The band brake: the request's boundary band (re-checks at ratio >= 0.5 k) has >= kEvidenceMinN entries and the Wilson 90% lower
    // bound of its flip rate is above the noise floor (ctrl_hi: the control re-checks' upper bound; 1 with no controls, so no brake
    // without a measured floor).  Flips just below k mean flips are leaking past k.
    bool band_brake() const {
        if (req_band_n_ < kEvidenceMinN) return false;
        double lo = 0.0, hi = 0.0;
        wilson90(req_band_f_, req_band_n_, lo, hi);
        return lo > ctrl_hi();
    }

    // The rate brake: the request has >= kBrakeTokMin tokens and >= kBrakeFlips flips, and the Wilson 90% lower bound of its flips per
    // token is above the lifetime's flips-per-token upper bound (1 with no history: no brake without history).
    bool rate_brake() const {
        if (req_tok_ < kBrakeTokMin || req_fl_ < kBrakeFlips) return false;
        double lo = 0.0, hi = 0.0, all_lo = 0.0, all_hi = 0.0;
        wilson90(req_fl_, req_tok_, lo, hi);
        wilson90(all_fl_, all_tok_, all_lo, all_hi);
        return lo > all_hi;
    }

    // The new grow check (every kBrakeWindows tokens of the request; no minimum re-check count): it does not grow while the band brake
    // holds, nor while the request's flips per token (point rate, with >= kBrakeFlips flips) are above the lifetime's upper bound.
    // Otherwise the first check sets req_b = b at once, later checks grow it x 1.25 up to b, and from 0 they go to 0.25 b.
    void grow_check() {
        if (brake_legacy_) {
            grow_check_legacy();
            return;
        }
        if (band_brake()) return;
        double all_lo = 0.0, all_hi = 0.0;
        wilson90(all_fl_, all_tok_, all_lo, all_hi);
        if (req_fl_ >= kBrakeFlips && req_tok_ > 0 && (double) req_fl_ / (double) req_tok_ > all_hi) return;
        if (req_wins_ == kBrakeWindows) {
            req_b_ = b_;
            return;
        }
        req_b_ = req_b_ <= 0.0f ? 0.25f * b_ : std::min(b_, req_b_ * 1.25f);
    }

    // The new brake (after each re-check): the request brakes when the band brake or the rate brake holds.  The budget halves (below
    // 0.01 it is 0) and the request's counts, band included, reset.  Nothing brakes without history or a measured noise floor.
    void brake_check() {
        if (brake_legacy_) {
            brake_check_legacy();
            return;
        }
        if (!brake_on_ || req_b_ <= 0.0f) return;
        const bool by_recent = rb_on_ && recent_brake();   // (DS4_ROLLBACK's faster brake; false when the switch is off)
        const bool by_evidence = band_brake() || rate_brake();
        if (!by_evidence && !by_recent) return;
        const float old_b = req_b_;
        float cut = req_b_ * 0.5f;
        bool at_known = false;
        if (classes_on_) {   // (Q7) the class's clean level stops the cut; a flip while the request runs at it lowers the level
            const float known = (float) cls_clean_[req_cls_];
            at_known = known > 0.0f && req_b_ <= known;
            if (known > 0.0f && !at_known) cut = std::max(known, cut);
        }
        req_b_ = cut < 0.01f ? 0.0f : cut;
        if (classes_on_ && at_known) cls_clean_[req_cls_] = (double) req_b_;
        ++brakes_;
        ++req_brakes_;
        req_rc_ = req_fl_ = req_tok_ = 0;
        req_band_n_ = req_band_f_ = 0;
        if (rb_on_) rb_note_brake(old_b, by_recent && !by_evidence);
    }

    // DS4_ROLLBACK: >= kBrakeFlips flips within the last kRecentTok state positions of the token being reported
    bool recent_brake() const {
        int n = 0;
        for (long long q : rb_flip_pos_)
            if (q >= rb_tok_pos_ - kRecentTok) ++n;
        return n >= kBrakeFlips;
    }
    // DS4_ROLLBACK: the brake's evidence for the caller: the flips since the last brake (the recent ones only when the fast brake alone fired),
    // the budget before and after; the flip positions are then spent.
    void rb_note_brake(float old_b, bool recent_only) {
        long long first = -1, last = -1;
        for (long long q : rb_flip_pos_) {
            if (recent_only && q < rb_tok_pos_ - kRecentTok) continue;
            if (first < 0 || q < first) first = q;
            if (q > last) last = q;
        }
        rb_first_ = first;
        rb_last_ = last;
        rb_old_ = old_b;
        rb_new_ = req_b_;
        ++rb_brake_seq_;
        rb_flip_pos_.clear();
    }

    // Q7: the size class of a state of n tokens: floor(log2(max(1, n))), the last class taking the rest.
    static int size_class(long long n) {
        long long v = std::max(1LL, n);
        int c = 0;
        while (v > 1) {
            v >>= 1;
            ++c;
        }
        return std::min(c, kClasses - 1);
    }
    // Q7: a request's start budget: its class's start fraction of b, at least the class's clean level when known, never above b.
    // Classes off: the brake's usual 0.5 b.  Also sets this request's class.
    float start_budget(long long size) {
        req_cls_ = size_class(size);
        if (!classes_on_) return 0.5f * b_;
        const float start = cls_start_[req_cls_] * b_;
        const float clean = (float) cls_clean_[req_cls_];
        return std::min(b_, std::max(clean, start));
    }

    // LEGACY (set_brake_legacy): the fixed-threshold grow check. A grow check every kBrakeWindows tokens of the request: with >= kBrakeMin re-checks and the Wilson 90% upper bounds of its flip
    // rate per re-check (<= 0.2) and of its flips per token (<= 0.01) the budget grows: x 1.25, never above b; from 0 to 0.25 b.
    // The first check of a request (token kBrakeWindows) sets req_b = b at once when the bounds hold.
    void grow_check_legacy() {
        if (req_rc_ < kBrakeMin) return;
        double lo = 0.0, hi = 0.0, tok_lo = 0.0, tok_hi = 0.0;
        wilson90(req_fl_, req_rc_, lo, hi);
        wilson90(req_fl_, req_tok_, tok_lo, tok_hi);
        if (hi > 0.2 || tok_hi > 0.01) return;
        if (req_wins_ == kBrakeWindows) {
            req_b_ = b_;
            return;
        }
        req_b_ = req_b_ <= 0.0f ? 0.25f * b_ : std::min(b_, req_b_ * 1.25f);
    }

    // LEGACY (set_brake_legacy): after a re-check the request brakes when (>= kBrakeMin re-checks and the Wilson 90% lower bound of its
    // flip rate per re-check is above 0.2) or (>= kBrakeFlips flips, >= kBrakeTokMin tokens and the lower bound of flips per token is
    // above 0.01).  The budget halves (below 0.01 it is 0) and the request's counts reset.
    void brake_check_legacy() {
        if (!brake_on_ || req_b_ <= 0.0f) return;
        double lo = 0.0, hi = 0.0, tok_lo = 0.0, tok_hi = 0.0;
        wilson90(req_fl_, req_rc_, lo, hi);
        wilson90(req_fl_, req_tok_, tok_lo, tok_hi);
        const bool by_recheck = req_rc_ >= kBrakeMin && lo > 0.2;
        const bool by_token = req_tok_ >= kBrakeTokMin && req_fl_ >= kBrakeFlips && tok_lo > 0.01;
        if (!by_recheck && !by_token) return;
        const float old_b = req_b_;
        const float cut = req_b_ * 0.5f;
        req_b_ = cut < 0.01f ? 0.0f : cut;
        ++brakes_;
        req_rc_ = req_fl_ = req_tok_ = 0;
        if (rb_on_) rb_note_brake(old_b, false);   // (DS4_ROLLBACK: the legacy brake's evidence too)
    }

    // Every kKWindow re-checks (9 Nov: the Qwen engine's rule, which replaced "1.25 x the largest flipped ratio"): r* is the LARGEST
    // flipped ratio t whose entries with ratio >= t (n_t >= kEvidenceMinN) flip with a Wilson 90% lower bound above the noise floor (the
    // control re-checks' upper bound).  With r*: target 1.25 r*, but a raise needs n_t >= kKRaiseMinN (one flip in a few re-checks once
    // pushed Qwen's k from 0.02 to 0.107).  Without: k is halved only when the ring has kKRingMin entries and the floor kCtrlMin controls
    // (no measured noise is no evidence), never below kKFloor; else kept.  Each update moves k at most 0.5x-1.5x.
    void k_update() {
        if (k_pinned_) return;
        const double floor_hi = ctrl_hi();
        bool found = false;
        double r_star = 0.0;
        long long n_star = 0;
        for (int i = 0; i < ring_n_; ++i) {
            if (!ring_flip_[i]) continue;
            const double t = (double) ring_ratio_[i];
            if (!(t == t)) continue;
            long long nt = 0, ft = 0;
            for (int j = 0; j < ring_n_; ++j)
                if ((double) ring_ratio_[j] >= t) {
                    ++nt;
                    if (ring_flip_[j]) ++ft;
                }
            if (nt < kEvidenceMinN) continue;
            double lo = 0.0, hi = 0.0;
            wilson90(ft, nt, lo, hi);
            if (lo > floor_hi && (!found || t > r_star)) {
                found = true;
                r_star = t;
                n_star = nt;
            }
        }
        const float old = k_;
        float target = old;
        if (found) {
            target = (float) clamp_d(1.25 * r_star, 0.005, 50.0);
            if (target > old && n_star < kKRaiseMinN) target = old;
        } else if (ring_n_ >= kKRingMin && ctrl_cnt_ >= kCtrlMin) {
            target = old > kKFloor ? std::max(kKFloor, 0.5f * old) : old;
        }
        k_ = clamp_k((double) std::min(1.5f * old, std::max(0.5f * old, target)));
        if (k_ != old) {
            ++stat_k_moves_;
            ++stat_changed_;
        }
    }

    // Paired mode: the pair block that just ended is one more sample, then the look (paired::decide).  Quality first (the quality veto: flips
    // per token with >= kAutoTokMin tokens per arm; for a margin test also the explore veto), then the cut guard, then the sequential rule.
    void pair_done() {
        double d = 0.0;
        if (paired::pair_diff(pt_tok_[0], pt_secs_[0], pt_tok_[1], pt_secs_[1], d)) pair_.add(d);
        pt_tok_[0] = pt_tok_[1] = 0.0;
        pt_secs_[0] = pt_secs_[1] = 0.0;
        ++stat_pairs_;
        bool blocked = paired::quality_veto(fl_[0], tok_[0], fl_[1], tok_[1], kAutoTokMin, kBrakeFlips);
        if (kind_ == kKindMargin)   // (speed alone never passes a margin test: the explore cuts' flips are its quality)
            blocked = blocked || paired::explore_veto(xfl_[0], xrc_[0], xfl_[1], xrc_[1], ctrl_hi(), paired::kExploreMinRc);
        const bool cuts_blocked = cut_guard_ && paired::cut_veto(rc_[0], tok_[0], rc_[1], tok_[1], kAutoTokMin);
        const paired::Rule rule = kind_ == kKindMask ? paired::mask_rule(min_effect_) : paired::budget_rule(min_effect_);
        paired::Reason why = paired::Reason::None;
        const paired::Verdict v = paired::decide(pair_, rule, blocked, &why, cuts_blocked);
        if (v != paired::Verdict::Continue) finish_test(v == paired::Verdict::Move, why != paired::Reason::Quality, why);
    }

    // Point mode (STRATA_TUNE_PAIRED=0, the rule of before): both arms have kAutoMin tokens (a mask test kMaskMin): the candidate wins at
    // >= 1.02 times the base's speed, unless its quality is lost.  Quality (Wilson 90% on flips per token, once both arms have kAutoTokMin
    // tokens): lost when the candidate's lower bound is above the base's upper bound, or its rate is above 1.5 times the base's with
    // >= kBrakeFlips flips.
    void test_done_point() {
        const double sb = secs_[0] > 0.0 ? (double) tok_[0] / secs_[0] : 0.0;
        const double sc = secs_[1] > 0.0 ? (double) tok_[1] / secs_[1] : 0.0;
        const bool quality = !paired::quality_veto(fl_[0], tok_[0], fl_[1], tok_[1], kAutoTokMin, kBrakeFlips);
        finish_test(sc >= sb * 1.02 && quality, quality, paired::Reason::None);
    }

    // The end of a test, either mode.  A candidate with <= 0.5 flips per 100 tokens over >= kCleanTok tokens raises the learned ceiling b_clean.
    // The step: a win in the same direction as the last win grows it (x 1.25, to 2); a loss shrinks it toward 1.1 (square root, at least 1.1).
    void finish_test(bool won, bool quality, paired::Reason why) {
        const int d = dir_;
        const double sb = secs_[0] > 0.0 ? (double) tok_[0] / secs_[0] : 0.0;
        const double sc = secs_[1] > 0.0 ? (double) tok_[1] / secs_[1] : 0.0;
        const double pb = tok_[0] > 0 ? (double) fl_[0] / (double) tok_[0] : 0.0;
        const double pc = tok_[1] > 0 ? (double) fl_[1] / (double) tok_[1] : 0.0;
        const double cb = tok_[0] > 0 ? 100.0 * (double) rc_[0] / (double) tok_[0] : 0.0;   // re-checks per 100 tokens
        const double cc = tok_[1] > 0 ? 100.0 * (double) rc_[1] / (double) tok_[1] : 0.0;
        ++stat_tests_;
        ++stat_reason_[(int) why];
        if (won) ++stat_changed_;
        const char* mode = paired_on_ ? "paired" : "point";
        if (kind_ == kKindMask) {   // a mask test decides the mask's (p, g); the budget's state does not move (the model prints its line)
            MaskEnd r;
            r.won = won;
            r.quality = quality;
            r.sb = sb;
            r.sc = sc;
            r.pb = pb;
            r.pc = pc;
            for (int a = 0; a < 2; ++a) {
                r.tok[a] = tok_[a];
                r.rc[a] = rc_[a];
            }
            r.paired = paired_on_;
            r.pairs = pair_.n;
            r.mean_d = pair_.mean;
            r.se_d = pair_.se();
            r.reason = (int) why;
            mask_testing_ = false;
            testing_ = false;
            kind_ = kKindBudget;
            next_kind_ = rot_next(kKindMask);
            if (mask_end_) mask_end_(r);
            return;
        }
        if (kind_ == kKindMargin) {
            std::fprintf(stderr,
                         "ds4: tune: margin test m %.3f vs %.3f (k_eff %.4f vs %.4f): %s, pairs %lld, mean d %+.4f (se %.4f), -> %s (%s); "
                         "explore flips %lld/%lld vs %lld/%lld; %.1f vs %.1f tok/s over %lld+%lld tokens; re-checks/100 tok %.1f vs %.1f\n",
                         cand_m_, m_, cand_m_ * (double) k_, m_ * (double) k_, mode, pair_.n, pair_.mean, pair_.se(), won ? "move" : "keep",
                         paired::reason_name(why), xfl_[1], xrc_[1], xfl_[0], xrc_[0], sc, sb, tok_[1], tok_[0], cc, cb);
            mstep_.update(won, d);
            mdir_.update(won, d);
            if (won) m_ = cand_m_;
            margin_testing_ = false;
            testing_ = false;
            kind_ = kKindBudget;
            next_kind_ = rot_next(kKindMargin);
            return;
        }
        if (tok_[1] >= kCleanTok && 100.0 * (double) fl_[1] <= 0.5 * (double) tok_[1] && (double) cand_b_ > b_clean_)
            b_clean_ = (double) cand_b_;
        const float b_old = b_, cand = cand_b_, step = step_;
        if (won) {
            if (d == last_win_) step_ = std::min(step_ * 1.25f, 2.0f);
            last_win_ = d;
            ++wins_;
        } else {
            step_ = std::max((float) std::sqrt((double) step_), 1.1f);
        }
        next_stage(won, d);
        std::fprintf(stderr,
                     "ds4: tune: budget test %.3f vs %.3f: %s, pairs %lld, mean d %+.4f (se %.4f), -> %s (%s); %.1f vs %.1f tok/s over %lld+%lld "
                     "tokens, step %.2f -> %.3f; flips/100 tok %.2f vs %.2f; re-checks/100 tok %.1f vs %.1f\n",
                     (double) cand, (double) b_old, mode, pair_.n, pair_.mean, pair_.se(), won ? "move" : "keep", paired::reason_name(why), sc, sb,
                     tok_[1], tok_[0], (double) step, (double) b_, 100.0 * pc, 100.0 * pb, cc, cb);
        testing_ = false;
        ++tests_;
        quiet_ = won ? 0 : quiet_ + 1;        // the settled rule: budget tests in a row that kept the base
        if (settled() && !settle_said_) {
            settle_said_ = true;
            std::fprintf(stderr, "ds4: stand-ins: tuner settled after %lld budget tests in a row kept the base (b %.3f, %s)\n",
                         quiet_, (double) b_, burst_ ? "calibration burst" : "normal tests");
        }
        next_kind_ = rot_next(kKindBudget);   // with the mask learner on, the next test is a mask test
    }

    // One line per kReportEvery tokens (cumulative): the counters that show the re-check logic acts.
    void report_line() const {
        std::fprintf(stderr,
                     "ds4: tune: %lld tokens: re-checks %lld (controls %lld, explore %lld), skipped by the k gate %lld; paired pairs %lld in %lld tests "
                     "(keeps: below effect %lld, cap %lld, quality %lld, cuts %lld); decisions changed %lld (k moves %lld); k_safe %.3f x margin %.3f\n",
                     stat_tok_, stat_rechecks_, stat_controls_, stat_explore_, stat_skipped_, stat_pairs_, stat_tests_,
                     stat_reason_[(int) paired::Reason::BelowDelta], stat_reason_[(int) paired::Reason::Cap],
                     stat_reason_[(int) paired::Reason::Quality], stat_reason_[(int) paired::Reason::Cuts], stat_changed_, stat_k_moves_,
                     (double) k_, m_eff());
    }
};

}  // namespace strata::ds4
