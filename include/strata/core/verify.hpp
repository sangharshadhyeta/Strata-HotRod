// include/strata/core/verify.hpp - plan v0.3 P6: the speculative VERIFY window.
//
// T tokens at consecutive positions p0 .. p0+T-1 - the last accepted token and T-1 drafts - go through all 48
// layers in ONE captured graph, and the head's argmax is produced for every one of them.  Token t's argmax is
// what plain greedy decode would produce after token t, BIT FOR BIT: every kernel here is either the single-token
// kernel applied per token, or a multi-token kernel whose per-token arithmetic is the single-token kernel's
// (multi-column MMVQ in exact mode, the T-token GDN kernels, the per-token hit activation, the multi-token CPU
// expert rows).  So a draft is accepted exactly when greedy decode would have produced it.
//
// What the window costs is the dense weights read ONCE for T tokens and the union of the T tokens' missed
// experts on the CPU (measured on decode traces: 1.75x one token's misses for T=2, 2.4x for 3, 3.05x for 4).
//
// STATE.  The window appends K/V and indexer keys for all T positions and leaves the GDN state untouched.
// `commit(n_keep)` then makes the first `n_keep` tokens permanent: the GDN conv history and recurrent state are
// advanced by replaying those tokens from inputs the window stored, the indexer's key tail is restored from a
// snapshot and the accepted keys re-appended (a rejected key can land in a slot the current block still needs),
// and the PLE history is set to its snapshot after token n_keep-1.  K/V cells past the accepted prefix are simply
// overwritten when those positions are processed again, before any query can read them.
//
// Requires the default native decode configuration (native projections, fused GR, fused GDN, fast attention and
// selection, native indexer) and a profile-filled VRAM expert tier with its residency table on the device.
#pragma once

#include <cstdio>

#include "strata/core/recheck_cheap.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/flag_order.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/loop_own_learn.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/loop_adapter.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/subfit_capture.hpp"
#include "strata/kernels/subfit_apply.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::kernels {
struct MaskEvs;
}

namespace strata::core {

/// STRATA_MASK=learn (opt-in): the mask learns from the flip re-checks' divergence (the Verifier's mask_learn_* hooks; the state is kept
/// here).  _env: the switch is "learn".  _begin(nl, ne, pos): the state and the seed levels (pos = the profile rank of each pair, higher =
/// less used; empty when off).  _open / _save: the table file of this model.  _report: the request's line (counts reset).
bool mask_learn_env();
/// STRATA_MASK as it applies: the env value, else "learn" when route-resident stand-ins are configured (STRATA_ROUTE_RESIDENT, which the
/// learner needs), else nullptr (no mask).  "0" turns it off.  (Default since 7 Nov.)
const char* mask_env();
/// STRATA_MASK=learn's mask test: put this arm's levels on the device (0 base, 1 candidate; no-op when no test runs or it is there)
void mask_test_arm(int arm);
bool mask_learn_seeded();   ///< _begin ran: the state exists (the Verifier's buffers follow it)
std::vector<uint8_t> mask_learn_begin(int64_t n_layers, int64_t n_expert, const std::vector<int64_t>& pos);
bool mask_learn_open(const std::string& path, std::string& msg);
bool mask_learn_save(const std::string& path, std::string& msg);
std::string mask_learn_report();
/// The request's swap risk concentration line (SPEC-substitute-fit); empty without STRATA_MASK=learn rows. Clears the counts.
std::string mask_risk_line();
/// --loop-adapter, STRATA_LOOP_SLOTS=1: every looped pass counts the demand that drives the slot layout (the swap round's
/// wanted-expert and per-row counters).  Unset / 0 (default): only pass 0 counts it, so the loop does not move slots toward
/// the core layers.  Without the loop adapter this has no effect.
bool loop_slot_counting_on();
/// Does a step of `pass` count its demand for the slot layout?  True without the loop adapter, and for pass 0 always.
bool loop_counts_step(int pass);
/// --loop-adapter (E10): the pick policy of one core visit, the single table both the decode and the prompt path read.  `type` is the
/// loop type in force, `pass` the visit's pass, `core` whether its layer is a core layer; `orig` / `sub` are that layer's pass-1 record
/// rows for this window (null for a non-core visit).  Pass 1 (pass 0) gets the default pick (no fields set).
strata::kernels::LoopPick loop_visit_policy(int type, int pass, bool core, const int32_t* orig, const uint16_t* sub);

/// 0.1.43 (STRATA_ADAPT_OVERLAP): the adaptive tier's copies still landing while a decode window runs.  The window's
/// residency tables are the baseline's (the swapped-in experts are resident from the window's first layer), but their
/// bytes arrive layer by layer: `run` holds a layer's plan (the first thing that lets the GPU read the layer's expert
/// slots) back until `landed >= layer` for a layer with a swap (`has[layer]`).  Set `active` only around one window.
struct AdaptGate {
    struct Tick { AdaptGate* gate; int32_t layer; };
    std::atomic<int32_t> landed{-1};      ///< the highest layer whose swap copies have landed (n_layers: all of them)
    std::atomic<bool> active{false};
    std::vector<uint8_t> has;             ///< per layer: a swap copies into this layer's slots
    std::vector<Tick> ticks;              ///< host-function contexts, one per layer and the final one (stable storage)
    const int32_t* dvals = nullptr;       ///< device [0..n_layers]: the source of those copies
    volatile int32_t* hland = nullptr;   ///< pinned host int the copy stream writes (a D2H copy of the layer number), instead of a host function; null: host functions
    int32_t reached() const {
        const int32_t a = landed.load(std::memory_order_acquire);
        if (hland == nullptr) return a;
        const int32_t b = *hland;
        return a > b ? a : b;
    }
};

class NativeHead;
class RemoteExpertOpt;

/// The CPU pool for a window: x_f (n_tok, n_embd), ids (n_tok, k) -> out (n_tok * k, n_embd), hit rows zeroed.
using PoolMultiFn = void (*)(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                             int64_t layer);

struct VerifyHits {
    const int32_t* d_res = nullptr;      ///< device [n_layers * n_expert] slot or -1
    const int32_t* h_res = nullptr;      ///< host [n_layers * n_expert] slot or -1 (when all >= 0 in stage: zero-doorbell)
    const uint8_t* cache_base = nullptr; ///< slot 0 of the VRAM expert arena
    const uint64_t* slot_off = nullptr;   ///< E-6: host per-slot offsets when slots differ in size (null: slot * blob)
    int64_t n_slots = 0;                  ///< E-6: how many (for the device copy)
    int64_t blob = 0;
    /// every expert is in VRAM (no miss can reach the PCIe share): the PCIe staging is not allocated.  false when unknown.
    bool all_in_vram = false;
    /// nothing reads the look-ahead's picks (every expert in VRAM or in RAM, no ring, no learner asked for by the user): the learner is not allocated
    bool lookahead_idle = false;
};

namespace subfit_learn {
struct Changes;
struct UploadPacker;
}

/// Called when a window graph cannot be instantiated for want of VRAM even after older graphs were freed.  The serve start
/// registers one that learns a larger --vram-reserve-mib for the next start: a start with no learned reserve for its context
/// size (the key includes it) otherwise fails every request the same way, because the start-up learner never sees this capture.
void set_graph_oom_hook(std::function<void()> hook);

/// The window graph captures of this run and the free VRAM they took (the sum of the drops in cudaMemGetInfo across each capture):
/// the reserve's per-window term (vram-reserve.json, "<key> wincost").  captures = 0: not measured yet.
struct WindowCaptureStats {
    uint64_t captures = 0;
    uint64_t drop_bytes = 0;
};
WindowCaptureStats window_capture_stats();

class Verifier {
public:
    Verifier() = default;
    ~Verifier();
    Verifier(const Verifier&) = delete;
    Verifier& operator=(const Verifier&) = delete;
    void set_remote_expert_opt(RemoteExpertOpt* opt) { remote_opt_ = opt; } // before init/capture

    /// The watchdog's view of the window in flight (issue #31): the layer, the GPU's sequence, the flags.
    void diag(std::FILE* f) const;
    /// #649 (STRATA_VERIFY_TRACE=1, opt-in): the last windows' host-side handshake events and the GPU's breadcrumbs
    /// (in mapped memory, so they read while the GPU hangs).  Nothing when the trace is off.
    void trace_dump(std::FILE* f) const;

    /// #267: raise every flag the window's spin kernels wait on past any ring (UINT32_MAX), so a window the GPU
    /// cannot finish drains instead of staying resident, then wait up to `timeout_ms` for its streams.  For the
    /// paths that give up on the engine (a timed-out window, the serve watchdog): the window then ran on whatever
    /// the flags guarded, so this verifier refuses every later window.  True when the streams finished.
    bool release_gpu_waits(int timeout_ms);

    /// `max_t` <= kVerifyMaxT.  `head` may be null (the canonical head is then run per token).
    bool init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
              const NativeHead* head, int max_t, std::string& err);

    /// One window: `tokens[0..T)` at positions pos0.., the pool served per layer; `out[t]` = argmax after token t.
    /// The PLE rows are gathered here from `ss.ple_prev` and the tokens.  Captures the T-token graph on first use.
    bool run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out, std::string& err);
    /// Diagnostics: row `t` of the last window's head logits (n_vocab floats) to the host. Valid after run().
    bool copy_logits(int t, float* host) const;
    /// --state-gate: the router's raw top-1 expert of every layer for each row of the last decode window, read after run():
    /// out[t * n_layers + l] for t < T (T <= kVerifyMaxT).  Off unless set_route_top1 was called before init (a single
    /// stage, no pass-choice window): false then, and nothing is read.
    bool route_top1_last(int T, int32_t* out) const;
    /// The router's raw picks (before any mask or stand-in move one) are copied to the device in every decode window's
    /// graph, and route_top1_last reads them.  Before init (the graphs are captured after it).
    void set_route_top1(bool on) { rt_req_ = on; }
    int64_t vocab() const { return next_ ? next_->vocab() : n_vocab_; }
    /// #879 GUARD: the first row of the last finished window (run, run_slot_rows, batch_poll, pl_finish) whose head
    /// logits held a NaN or an infinity, else -1; nonfinite_pos() is that row's position.  Every window graph
    /// checks its T rows on the device beside the greedy pick (logits_nonfinite_rows into mapped flags, read after
    /// the sync the window already does: no extra sync).  On the stage with the head (a layer split asks the last
    /// stage).  STRATA_NAN_GUARD=0: off (always -1).  STRATA_NAN_INJECT=<n>[,<n>...] (debug): the n-th window the
    /// guard checks in this process (counted from 1 over every stage-with-head verifier: prompt-tail windows, decode
    /// windows and batch windows alike) reports row 0 as non-finite, so the whole response can be tested.
    int nonfinite_row() const { return next_ != nullptr && !last_stage() ? next_->nonfinite_row() : nf_row_; }
    int64_t nonfinite_pos() const { return next_ != nullptr && !last_stage() ? next_->nonfinite_pos() : nf_pos_; }
    /// Row t of the last window (a batch window: each slot's own rows) held a non-finite logit.
    bool nonfinite_in(int t) const {
        if (next_ != nullptr && !last_stage()) return next_->nonfinite_in(t);
        return t >= 0 && t < 32 && ((nf_mask_ >> t) & 1u) != 0;
    }
    static bool nan_guard_on();
    /// The most tokens one window holds (`init`'s `max_t`; 0 before it).
    int max_t() const { return max_t_; }
    /// The sampling the verify window's head applies (temperature / top_p / top_k / seed).  Set per
    /// request; greedy by default.  The sampling itself runs OUTSIDE the captured graph - its
    /// parameters would otherwise be baked forever - so this can change between requests freely.
    void set_sampling(const strata::kernels::SamplerParams& sp) {
        sampling_ = sp;   // row t of a window at pos0 draws Philox(seed, pos0 + t): see run()
        sampling_.logit_bias = logit_bias_host_.empty() ? nullptr : logit_bias_device_;
        if (next_) next_->set_sampling(sp);
    }
    // One request's fixed vocabulary bias. Empty clears it; copied only when changed, on the final stage's device.
    bool set_logit_bias(const std::vector<float>& bias, std::string& err);
    // The next window's per-row facts bias (docs/MEMORY.md): row t adds `val[t]` to the logit of token `tok[t]` (-1: none), for the rows 0..n-1 of the
    // window about to run; the rows past n get none.  n = 0 clears it.  Applied with the sampling, outside the captured graph, so it changes
    // freely from window to window.  Greedy windows take the generic sampler while it is set.  Forwarded to the final stage of a layer split.
    void set_pos_bias(const int32_t* tok, const float* val, int n);

    /// The penalty histories for `sampling_.penalty_last_n`: ONE ROW PER WINDOW ROW, T rows of `history_len`
    /// int32 slots at that stride (`strata::kernels::penalty_rows` builds them), most recent token LAST, unused
    /// front slots -1 (the kernel reads only the tail window).  Row t follows the window's drafts 1..t - staging
    /// row 0 alone (before 0.1.19) left the drafted rows with unwritten histories.  Null disables the penalties
    /// entirely - the neutral run's sampling call is byte-for-byte what it was.  The engine re-uploads the rows
    /// before every window; the buffer must hold kVerifyMaxT rows and stay alive across the request.
    void set_history(const int32_t* history, int history_len) {
        hist_d_ = history;
        hist_len_ = history_len;
        if (next_) next_->set_history(history, history_len);
    }
    /// PROBABILISTIC DRAFT ACCEPTANCE (core/spec_prob.hpp, STRATA_SPEC_PROB=1): for the NEXT run() only, judge the
    /// window's first `n_q` drafts against the drafter's distributions `q` (host memory, n_q rows of kSpecQStride
    /// int32: ids, -1 terminated, then probabilities as float bits) with rejection sampling instead of exact match; the
    /// drafts past `n_q` (a lookup chain's tail) are point masses.  Has no effect on a greedy request, a window of one
    /// token, or where the split sampler cannot run - those take the exact-match path.  Cleared by run().
    void set_spec_q(const int32_t* q, int n_q) {
        spec_q_ = q;
        spec_nq_ = n_q;
        if (next_) next_->set_spec_q(q, n_q);
    }
    /// THE PER-WINDOW PASS CHOICE (STRATA_LOOP_SKIP=on / STRATA_LOOP_MORE=on): for the NEXT run() only, the window's confidence c = the smallest
    /// drafter probability over its draft rows (the dprob the decode loop already holds before it launches the window; the value the re-check by
    /// draft confidence buckets).  NaN (the default, and what run() leaves behind) = no drafter signal: the window runs every pass.  Cleared by run().
    void set_pass_confidence(double c) { seg_conf_in_ = c; }
    /// STRATA_LOOP_SKIP=detector: a window runs one pass unless the serve loop asks for every pass (set_pass_loop, for the
    /// next run(); it stays until changed).  The drafter's confidence plays no part.
    static bool loop_detector_mode();
    void set_pass_loop(bool on) { seg_det_loop_ = on; }
    bool pass_loop() const { return seg_det_loop_; }
    bool seg_det_loop_ = false;
    /// Counters of the rejection path (windows judged, drafts kept / offered over its rows with a q list).
    int64_t spec_windows = 0;

    /// Off: `run` skips the request's head sampling and `out` is the recorded greedy pick.  For windows whose
    /// picks are discarded - a prompt read through windows commits every token - so they cost no sampler launch
    /// or sync and never read a history staged for another position.
    void set_head_sampling(bool on) { head_sampling_ = on; if (next_) next_->set_head_sampling(on); }

    /// LAYER SPLIT (multi-GPU): this verifier runs layers [layer_begin, layer_end) of every window.  A stage that
    /// does not start at layer 0 takes its residual from `handoff_in` instead of embedding the tokens; a stage that
    /// does not end at the last layer writes its residual to `handoff_out` and has no head.  The hand-off holds,
    /// per token, the residual R (hc x n_embd), the last layer's pending write bo (n_embd) and inject (hc): the next
    /// stage folds that write into its first read exactly as the unsplit window does, so the split is bit-exact.
    /// Both pointers must be device-visible (mapped pinned memory, portable when the stages are on two devices).
    /// Set before `init`.  Default: the whole model, no hand-off.
    void set_stage(int64_t layer_begin, int64_t layer_end, const float* handoff_in, float* handoff_out) {
        lb_ = layer_begin; le_ = layer_end; hand_in_ = handoff_in; hand_out_ = handoff_out;
    }
    /// The rows the hand-off buffers of `set_stage` hold (0: kVerifyMaxT, the default).  More than --batch's 8 slots on a
    /// layer split: the pipelined slot groups write their rows at hbase = group * rows-per-group, one row per slot.
    void set_handoff_rows(int rows) { handoff_rows_ = rows; }
    /// Is the zero-doorbell graph the one a batch window would run now (every expert of the stage in VRAM by the host
    /// table)?  Looks at the table, as each window does.  (STRATA_ADMIT_MERGE_FIRST's gate.)
    bool ar_live() { refresh_ar(); return ar_on(); }
    /// STRATA_SPLIT_OVERLAP=1 (opt-in; stages on DIFFERENT devices only): the hand-off carries a ready flag (one
    /// mapped word per hand-off buffer: host and device addresses).  The writing stage raises it from the GPU when
    /// its hand-off is out (handoff_publish); the reading stage's window graph waits on it (wait_flag_ge) - so the
    /// next stage's graph is launched while this stage is still running, and the host no longer syncs between the
    /// stages.  Null (the default): the old order - sync, then launch the next stage.  Set before `init`.
    void set_handoff_flags(uint32_t* in_host, uint32_t* in_dev, uint32_t* out_host, uint32_t* out_dev) {
        hflag_in_h_ = in_host; hflag_in_d_ = in_dev; hflag_out_h_ = out_host; hflag_out_d_ = out_dev;
    }
    /// The next stage: `run` and `commit` continue into it (its pool calls get `next_user`); sampling settings
    /// and `final_R` are the last stage's.
    void set_next(Verifier* next, void* next_user) { next_ = next; next_user_ = next_user; }
    /// floats per token in a hand-off buffer
    static int64_t handoff_floats(const ModelGeometry& g) { return (int64_t) g.hc * g.n_embd + g.n_embd + g.hc; }
    /// floats per token in a cyclic split's hand-off: the residual hand-off, then a relayed m_prev (hc x n_embd)
    static int64_t cyclic_handoff_floats(const ModelGeometry& g) { return handoff_floats(g) + (int64_t) g.hc * g.n_embd; }
    /// The batch windows' device arena that init_slots takes AFTER the expert cache is sized: the commit rows (slots x (2 + max_t)
    /// ints, 256-byte aligned), then the tail snapshot (per slot, per QSA visit of the loop's schedule, TS floats each).  `tail_off`
    /// is where the snapshot starts, `total` the arena's size.  init_slots allocates with it and the start's fallback sizing
    /// (generate.cpp) reads the same number, so the two cannot disagree.
    struct BatchTailLayout { uint64_t tail_off = 0, total = 0; };
    static BatchTailLayout batch_tail_layout(const ModelGeometry& g, int64_t slots, int max_t);

    /// CYCLIC LAYER SPLIT (looped adapter, a stage boundary inside the recurrent core): the window visits the
    /// physical stages in the order of `hops` (shared by every stage; each entry is a stage's verifier and its
    /// visit), one captured graph per visit and window size.  This stage runs `visits` (from
    /// build_loop_itinerary, owner == this stage) and writes visit j's residual to `hand_out[j]` (null on the
    /// final visit); every visit but the first reads `hand_in`, sized for cyclic_handoff_floats rows.  `run` on
    /// the first stage runs the whole itinerary; `commit` and the tap gather keep following the physical chain.
    /// Set before `init`, after set_stage; overlapped hand-offs and pipelined windows are not used with it.
    struct CycHop {
        Verifier* ver = nullptr;
        int visit = 0;
    };
    void set_cyclic(std::vector<strata::kernels::LoopVisit> visits, std::vector<float*> hand_out, const float* hand_in,
                    const std::vector<CycHop>* hops) {
        cyc_visits_ = std::move(visits);
        cyc_out_ = std::move(hand_out);
        hand_in_ = hand_in;
        cyc_hops_ = hops;
        cyc_graphs_.assign(cyc_visits_.size(), CycGraphs{});
        cyc_loaded_ = 0;
    }
    bool cyclic() const { return cyc_hops_ != nullptr; }

    /// Keep the first `n_keep` (1..T) tokens of the last window; advances `ss.ple_prev` by them.
    bool commit(int n_keep, std::string& err);
    /// STRATA_ROUTE_BUDGET_DYN (decode only; verify.cpp): the route budget of the next window.  The serve decode loop calls
    /// route_budget_begin at a request's first window, route_budget_window before each window (decode or prompt), and
    /// route_budget_after after a decode window's sync and before its commit.  Off (no calls change anything) when unset.
    static void route_budget_begin(int64_t prompt_tokens);
    /// S14 (per-request stand-in strictness, serve GEN keys standin_floor / standin_mult; generate.cpp): the floor the stand-ins run with
    /// (the first rank a stand-in may replace; a value at or above the model's last rank + 1 = none) and the factor on the budgets.
    struct StandinSetting {
        int floor = 0;
        float mult = 1.0f;
    };
    static StandinSetting standin_setting();
    static void set_standin_setting(StandinSetting s);   // between requests and windows; off (no-op on the device) when the stand-ins are off
    /// `auto_ok` = false (a decode-loop window that holds prompt tokens, a merged one): the decode budget stays the static one, not the AUTO search's
    void route_budget_window(bool decode, bool auto_ok = true);
    void route_budget_after(int n_keep);
    /// STRATA_ROUTE_BUDGET_AUTO (decode loop only; verify.cpp): one budget b for all ranks, chosen by the measured decode speed.  route_auto_on
    /// is the switch; route_auto_window after each non-merged decode window's commit (its start = the window's ver.run start, its end = the
    /// commit's end); route_auto_take gives the AUTO budget and the tests finished since the last call (false when off).
    static bool route_auto_on();
    static void route_auto_window(int n_keep, std::chrono::steady_clock::time_point start, std::chrono::steady_clock::time_point end);
    /// STRATA_FRAGILE_BRAKE: a non-merged decode window's committed tokens (n_keep) for the request's flips per token (verify.cpp).
    static void route_req_commit(int n_keep);
    static bool route_auto_take(float& budget, long long& tests);
    /// The decode windows run at b_hi and at b_lo since the last call, with the switch's values (false when the switch is off);
    /// resets both counts.
    static bool route_budget_take(long long& n_hi, long long& n_lo, float& b_hi, float& b_lo, float& gap_min);
    /// STRATA_FRAGILE_RECHECK (decode loop only; verify.cpp).  Before a decode run: route_budget_window zeroes each stage's row_shift
    /// (the stand-ins' moves per row).  After it: when route_fragile_pending(), route_fragile_gaps(1, ...) of the exact window and
    /// route_fragile_settle(its row-0 top-1 id), then, when route_fragile_wants(), the gaps and top-1 ids of rows 0..n-1 (route_fragile_gaps),
    /// the moves (route_fragile_shifts, summed over the stages) and route_fragile_first.  A cut row r >= 1 is kept out of the commit and the
    /// next window runs exact (route_fragile_cut).  A cut at row 0 is not made: that window's rows stand (a re-run would step the state
    /// twice, see verify.cpp).  Flips compare argmax ids, never the sampled tokens.
    static bool route_fragile_wants();
    static bool route_fragile_pending();
    /// top1 (optional): the rows' top-1 ids (the argmax; int32 per row).
    bool route_fragile_gaps(int n, float* out, int32_t* top1 = nullptr);
    bool route_fragile_shifts(int n, float* out);   ///< adds each stage's row_shift for rows 0..n-1 into out (zeroed by the caller)
    void route_fragile_zero_shift();
    /// explore (optional): set true when the cut is an explore cut (no normal cut; every 16th eligible window; ratio in [k, 8k)).
    /// control (optional): set true when the cut is a control re-check (no normal or explore cut; every 32nd eligible window; a row
    /// no stand-in moved, shift 0): its flip is the noise floor, kept apart from the k / brake / guard evidence.
    /// eligible (optional, SPEC-recheck-gated rule 1-3): per row, 1 = the row may be cut (the gate's eligibility); a close row that is not
    /// eligible is not cut and counted as skipped (route_gate_take).  nullptr: every row is eligible (the gate off).
    static int route_fragile_first(const float* gap, const float* shift, int n, bool* explore = nullptr, bool* control = nullptr,
                                   const uint8_t* eligible = nullptr);
    static void route_fragile_cut(float ratio, int32_t stand_top1, bool explore = false, bool control = false);
    /// Stop re-check (serve loop, after route_fragile_cut): marks the pending cut as a stop cut, its row's stand-in token being a stop id.
    static void route_fragile_stop_cut();
    /// exact_ok false: the exact row could not be read, so the pending cut is dropped without a verdict.
    static void route_fragile_settle(bool exact_ok, int32_t exact_top1);
    /// STRATA_ROLLBACK (opt-in; serve decode loop, verify.cpp).  route_gen_now: the request's committed decode tokens before the window;
    /// route_fragile_pos: the pending cut row's token position (call after route_fragile_cut).  route_brake_take: true once per brake, with its
    /// flips' first and last position and the budget before and after.  route_rollback_reset: a rewind's reset of the pending cut.
    /// route_low_open_used / route_low_open_redo: STRATA_ROUTE_LOW_OPEN's early redo (ranks < lo open this request / closed from now on).
    static void route_gen_now(int64_t n);
    static void route_fragile_pos(int64_t pos);
    static bool route_brake_take(int64_t& first, int64_t& last, float& old_b, float& new_b);
    static void route_rollback_reset();
    static bool route_low_open_used();
    static void route_low_open_redo();
    /// This request's cuts, rows moved by stand-ins and flipped re-decisions, the current k, and the medians of the moved rows' shift and gap
    /// (false when the switch is off); resets the counts.  Also this request's decode budget at its end (req_b) and its brakes.
    static bool route_fragile_take(long long& cuts, long long& explores, long long& moved, long long& flips, float& k, float& med_shift, float& med_gap,
                                   float& req_b, long long& brakes, long long& ctrl_rc, long long& ctrl_fl, long long& stop_cuts, long long& stop_kept);
    /// STRATA_FRAGILE_BRAKE (default on): the per-request decode budget brake (route_fragile_take's req_b and brakes are its).
    static bool route_brake_on();
    /// STRATA_FRAGILE_CTRL_EVERY / STRATA_MASK_CTRL (SPEC-control-windows).  route_window_done, after each decode window of the serve loop: clears
    /// the fragile control flag and counts the window under its kind (control or other) with its committed tokens (kept; 0 for a merged window)
    /// and its wall seconds.  route_control_take: this request's control windows against the others, as one line (false: none ran; resets).
    static void route_window_done(int kept, double secs);
    /// SPEC-recheck-gated (STRATA_RECHECK_GATE, on by default with the fragile re-check; off restores the re-check of before exactly).
    /// route_gate_on: the gate is active.  route_gate_audit_next: call once per non-merged decode window before route_gate_rows; true when
    /// the window is an audit window (rule 4: the rule is suspended, every row eligible).  route_gate_rows(bits, audit): this window's hold
    /// bitmask of the uncertain rows (rule 2; 0 in an audit window), set before route_budget_window, which composes the device flag from it.
    /// route_gate_p_hi: the current P_HI (rule 1).  route_gate_window(a0, bucket, shift, eligible, audit): after route_fragile_shifts, for rows
    /// 1..a0: the eligible moved rows count into the learner's totals (drafter buckets), then rule 5 may move P_HI.  route_gate_cut(row, bucket,
    /// audit, control, picks): the cut row's accounting and its rank-wise swaps (picks from route_recheck_picks; control cuts are not counted).
    /// route_gate_settled(exact_ok, flipped): the pending cut's verdict (after route_fragile_settle's exact row).  route_gate_take: this
    /// request's gate line and rank line (false when nothing ran); resets the request counts.
    bool route_gate_on() const;
    bool route_gate_audit_next();
    void route_gate_rows(uint32_t bits, bool audit);
    float route_gate_p_hi() const;
    void route_gate_window(int a0, const int* bucket, const float* shift, const uint8_t* eligible, bool audit);
    void route_gate_cut(int row, int bucket, bool audit, bool control, const std::vector<strata::core::recheck::Pick>& picks, float shift);
    void route_gate_settled(bool exact_ok, bool flipped);
    static bool route_gate_take(std::string& gate_line, std::string& rank_line, int64_t n_layers);   // n_layers: the active model's, for the band labels
    /// SPEC-recheck-gated step F: route_shift_cap_window(bucket, p, T, audit): before the window, the device caps of its rows (the class's
    /// multiplier times the running median of the moved rows' final shifts; an audit window caps nothing).  route_shift_take: this request's
    /// refused moves and their row launches (device counters), the current caps, and the calibration decile line (false when nothing ran).
    void route_shift_cap_window(const int* bucket, const float* p, int T, bool audit);
    static bool route_shift_take(std::string& cap_line, std::string& cal_line);
    static bool route_control_take(std::string& out);
    /// STRATA_ROUTE_WEIGHT_STATS: the router's own weights per rank before any stand-in, as the request's end lines (false: off, or no row counted; resets).
    static bool route_weight_stats_take(std::string& out);
    /// STRATA_FRAGILE_BRAKE: at a request's end, its size class learns its start fraction and clean level (route_class_end; the tune file is
    /// written); route_class_state gives the request's class and that class's start and clean level.
    static void route_class_end();
    static void route_class_state(int& cls, float& start, float& clean);
    /// The FRAGILE switch (STRATA_FRAGILE_RECHECK).  route_tune_open(path, model_fp), once at serve start before the first decode window
    /// (FRAGILE on): loads the learned b, k, step and counts from `path` when its fingerprint is model_fp, and keeps writing that file
    /// after each finished AUTO test and each k update.  An empty path keeps nothing.
    static bool route_fragile_on();
    /// --state-gate without a control vector: the re-check's cuts alone.  The stand-in budgets, the tuners, the learners and
    /// the brake stay as with STRATA_FRAGILE_RECHECK off; a cut's next window decides row 0 exactly.  The serve loop decides
    /// when a cut is taken.  Before init.  False (and nothing changes) when the re-check is on or the row-only successor is off.
    static bool set_route_cuts_only();
    static bool route_cuts_only();
    static void route_tune_open(const std::string& path, uint64_t model_fp);
    /// STRATA_LA_LEARN=1 (opt-in): the look-ahead's learned corrections.  la_learn_open(path, msg) loads the saved state of this model
    /// (false with msg when there is none); la_learn_request_end(path, report) saves it to path (when not empty) and returns the stats
    /// line(s) for the request's log.  Both are no-ops when the feature is off.
    static bool la_learn_on();
    /// STRATA_STANDIN_LEARN=1 (opt-in; needs STRATA_FRAGILE_RECHECK; whole model on one GPU, else off): each stand-in learns a correction
    /// for its (layer, true expert, stand-in) pair from the flip re-checks (y_s of the cut window, y_e of the exact successor).
    /// standin_learn_active(): the buffers exist.  _open / _save: the pairs of this model (file in data/, see generate.cpp).  _cut(r): the
    /// window was cut at row r (after route_fragile_cut).  _settle(exact_ok): after the exact successor (with route_fragile_settle).
    /// _report: the request's stats line (and the counts reset).
    bool standin_learn_active() const;
    bool standin_learn_open(const std::string& path, std::string& msg);
    bool standin_learn_save(const std::string& path, std::string& msg) const;
    void standin_learn_cut(int row);
    void standin_learn_settle(bool exact_ok);
    /// One sample's three sums (y_s.y_e, y_s.y_s, y_e.y_e) for the pair (layer, true expert e, stand-in s) into the stand-in learner: the pair, its (layer, e) group and its layer group, and the device
    /// table once the pair is ready.  standin_learn_settle ends in it; the samples a prompt read takes enter here.  Between windows only (it may write the device table).  A no-op when the learner is off.
    void standin_learn_add_sums(int64_t layer, int64_t e, int64_t s, double sxy, double sxx, double syy);
    /// STRATA_SUBFIT_LOG=1 (static: one sample file per process): the path is set at startup, the file opens at the first decode window,
    /// and subfit_probe_collect() runs after each window that was a probe window (between windows: the host reads the probe buffers).
    static void subfit_set_path(const std::string& path);
    /// SPEC-substitute-fit shadow samples: the pack directory whose experts.bin the idle-time CPU evaluator reads (generate.cpp, --pack)
    static void subfit_set_pack(const std::string& pack);
    void subfit_shadow_collect(int layer, int e, int s);   ///< shadow samples after the exact successor (verify.cpp)
    void subfit_probe_collect();
    /// SPEC-substitute-fit stage 2 step 1 (STRATA_SUBFIT_LEARN=1, opt-in; needs the stand-in learner): the live per-pair learner.  Its file
    /// opens at start (false with msg when there is none, the learner starts empty); subfit_learn_report() refits at a request's end
    /// (between windows), saves the file when path is not empty, and returns the request-end line.  "" when the learner is off.
    bool subfit_learn_open(const std::string& path, uint64_t fp, std::string& msg);
    bool subfit_learn_save(const std::string& path, uint64_t fp, std::string& msg) const;
    std::string subfit_learn_report();
    /// STRATA_SUBFIT_LEARN is on (the learner and the layer-input capture)
    bool subfit_learn_active() const;
    /// SPEC-substitute-fit stage 2 steps 2-5: the device tables' start (A uploaded once; the learner's fits written) and the upload of the
    /// learner's changes (between windows: the request's end and the start).  Both no-ops with STRATA_SUBFIT_APPLY off.
    void subfit_tables_start();
    void subfit_tables_sync(const strata::core::subfit_learn::Changes& ch);
    strata::kernels::SubfitRoute subfit_route_(int64_t l, int tb) const;
    /// STRATA_MASK=learn: the mask_learn_* hooks, after the window that ran (cut / settle as the stand-in learn's; window: every decode window
    /// of n <= 8 rows with `kept` rows kept; cut: true when the window was cut at its row kept).  active: the buffers and the state exist.
    bool mask_learn_active() const;
    void mask_learn_cut(int row, int32_t stand_top1, int T, bool control);
    /// SPEC-recheck-cheap change 2: the replaced picks (layer, expert) of decode row `row` (>= 1) of the window that was cut, from the
    /// mask-learn event list (STRATA_MASK=learn; none without it).  Call after the window ran and before the successor.  Returns the count.
    size_t route_recheck_picks(int row, std::vector<strata::core::recheck::Pick>& out);
    /// STRATA_RECHECK_PREFETCH (default on, =0 off) and STRATA_RECHECK_PREFETCH_MAX (default 96): the cut row's prefetch switch and its cap.
    static bool route_recheck_prefetch_on();
    static size_t route_recheck_prefetch_max();
    void mask_learn_settle(bool exact_ok, int32_t exact_top1);
    void mask_learn_window(int T, int kept, bool cut);
    std::string standin_learn_report();
    /// QDH M5 (STRATA_QDH_ROW on the window path): the request's counter line, "" when the decode row is off.  Called at the request's end
    /// whatever the stand-in learner's state (the line and the dump file do not depend on it).
    std::string qdh_row_report();
    /// QDH demand gate (spec key `gate`): after a window has ended and its tokens and out are final, the signal of its last accepted row
    /// (the head's entropy, logits_entropy_rows) goes to every gated row (DecodeRow::gate_window).  Head stage only; nothing when no row is gated.
    void qdh_gate_window(int T, const int32_t* tokens, const int32_t* out);
    /// STRATA_STANDIN_BALANCE=1 (opt-in; needs STRATA_STANDIN_LEARN): the stand-ins' risk per pair and the per-expert keep / give-up decision.
    /// standin_balance_on(): the switch.  standin_balance_commit(n, use, miss, keep): n committed decode tokens; every 256 of them one round:
    /// per layer, experts ranked by use x best err / (decayed demand misses + 1); the top decile gets factor 4 (kept), the bottom decile 0.25
    /// (given up first), one step a round, back to 1 only after 2 rounds on the other side.  Writes keep (flat [layers][experts]).  True when a round ran.
    static bool standin_balance_on();
    bool standin_balance_commit(int n_tok, const std::vector<float>& use, const std::vector<float>& miss, std::vector<float>& keep);
private:
    void standin_learn_fill_table();
    void standin_learn_pe_layer(int64_t l);
    void standin_learn_begin_window(bool decode, bool exact);
public:
    /// STRATA_LA_LEARN unset (auto): the serve start reports whether a learned predictor file exists, before init allocates
    static void la_learn_set_saved(bool saved);
    static bool la_learn_open(const std::string& path, std::string& msg);
    static void la_learn_request_end(const std::string& path, std::string& report);
    /// STRATA_LA_TIMING=1 (opt-in; off: nothing runs): the GPU look-ahead's cost, cumulative since the start (a request's line is the difference).
    /// pred_ms: the look-ahead node's time on the capturing stream, summed over the decode windows (its learner forward included);
    /// learner: the learner's windows, the batches that trained, the host time of the training launches and the main stream's timed waits.
    struct LaCost { int64_t windows = 0; double pred_ms = 0.0; bool learner = false, timed = false; int64_t learn_windows = 0, trained = 0, waited = 0;
                    double launch_ms = 0.0, wait_ms = 0.0;
                    /// STRATA_LA_NEED: the decode windows the look-ahead node ran in, and how many computed each dist (by route_pred_slot: 1, 2, 4)
                    int64_t need_windows = 0; int64_t gemv_windows[kPredNeedSlots] = {}, sel_windows[kPredNeedSlots] = {};
                    int64_t why_windows[kPredNeedSlots][kNeedReasons] = {};
                    /// STRATA_LA_TIMING: the look-ahead node's parts (cumulative ms; all zero unless the node was split for timing):
                    /// the router GEMV per dist (gemv_ms_dist, by route_pred_slot), the learner's forward, the top-k (select), the mask/edge/tail (tail)
                    double gemv_ms_dist[kPredNeedSlots] = {}, learner_ms = 0.0, select_ms = 0.0, tail_ms = 0.0; };
    LaCost la_cost() const;
    static bool la_timing_on();
    /// STRATA_MTP_LA=1 (opt-in): the drafter's look-ahead reads layer src's router input in each learning window: gate is the drafter's
    /// router weight (bf16 [ne x n_embd], MtpDrafter::gate_weight), src the layer, ne and k the drafter's own experts and top-k
    /// (MtpDrafter::experts / top_k; the trunk's route config is not the drafter's).  Set before any window is captured.
    void set_mtp_la(const uint16_t* gate, int src_layer, int64_t ne, int64_t k) { mtp_gate_ = gate; mtp_src_ = src_layer; mtp_ne_ = ne; mtp_k_ = k; }

    // ================================ SEVERAL SEQUENCES IN ONE WINDOW ================================
    //
    // A batch window holds S INDEPENDENT sequences, one token each: row s is slot s, at slot s's own position,
    // reading and writing slot s's own state (GDN recurrence and conv history, QSA K/V and indexer, PLE history),
    // which lives in `slots[s]` - a session carved like this verifier's own (same layer range, same max_cells).
    // Everything that is per row already (hyper-connections, dense projections, router, shared expert, the
    // routed experts on the GPU and the CPU, the head) runs once over the S rows, so the weights are read once
    // per window for all the sequences.  Row s's arithmetic is the single-token window's, so a slot's greedy
    // tokens are its solo greedy tokens (modulo the multi-token CPU kernel choice: STRATA_IQ_MT_MIN=1).
    //
    // Greedy only, no drafts (MTP) in a batch window.  `init_slots` once after `init` (S <= max_t); a layer
    // split's stages each get their own sessions, and run_slots/commit_slots continue into the next stage.
    bool init_slots(const std::vector<SessionState*>& slots, std::string& err);
    /// The opposite of init_slots (the live BATCHSET command, docs/LIVE_BATCH.md): destroys every captured batch graph (they were captured against the
    /// slots' memory), frees the batch arena and the commit staging, and forgets the slots, so init_slots can run again over new sessions.  The caller has
    /// synchronized the device and no batch window is in flight.  A no-op when no slots are set.
    void release_slots();
    int n_slots() const { return (int) slots_.size(); }
    /// One batch window over slots [0, S): tokens[s] at positions pos[s]; out[s] = the greedy pick after it.
    bool run_slots(int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err);
    /// The same over the S slots `rows` (row t is slot rows[t], any distinct slots in any order): the slots not
    /// listed are not touched, so an idle slot keeps its state (a finished conversation it may continue later).
    bool run_slot_rows(const int* rows, int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void* user,
                       int32_t* out, std::string& err);
    /// Keep every row of the last batch window.
    bool commit_slots(std::string& err);
    /// Commit an accepted prefix in each contiguous slot group of the last window. `keep` has
    /// one entry per slot (indexed by slot ID), each in 1..that slot's group length.
    bool commit_slot_prefixes(const int* keep, std::string& err);
    /// --batch-mtp: slot rotation makes many row layouts, so bound the captured batch graph pairs (LRU). 0 = unbounded.
    void set_batch_graph_limit(size_t n) { batch_graph_limit_ = n; }
    /// The VRAM the batch graphs leave free (the engine's --vram-reserve-mib): a new batch window graph is captured only above it; below it the least recently used
    /// layouts are freed first (they are captured again when needed).  Without it the captures took the last free MiB and the next long prompt's buffers found none:
    /// the engine died with "out of memory" (--batch 8 --batch-mtp on a 12 GB card, 21 Nov).  0 = no floor (the old behaviour).
    void set_batch_graph_floor(uint64_t bytes) { batch_graph_floor_ = bytes; }

    // ---- The stages of a layer split as a PIPELINE.  A batch window over the slot GROUP
    // [base, base + S) is launched on ONE stage with its commit right behind it on the stage's stream (a batch window
    // keeps every row, so the commit needs no host decision), and the host serves the rings of every stage that has
    // a window in flight from one thread (batch_poll does not block).  Stage k can then run group g while stage k+1
    // runs group g-1.  Rows of group `base` use hand-off rows [base, base + S), so groups never share a hand-off row.
    bool batch_launch(int base, int S, const int32_t* tokens, const int64_t* pos, std::string& err);
    /// 1 = this stage's window and commit are done (the last stage's picks are in batch_out), 0 = still running,
    /// -1 = an error (err).  Serves every layer that has rung so far.
    int batch_poll(PoolMultiFn pool, void* user, std::string& err);
    bool batch_busy() const { return b_running_.load(std::memory_order_acquire); }
    /// Serves the layers of this stage's window that have rung (the CPU pool and the flags), with no CUDA call: 1 once
    /// every layer is served (or the window raises no host doorbells), 0 while one is still to ring.  batch_poll
    /// calls it, unless set_external_serve(true) moved it to a thread of its own (STRATA_PIPED_CONCURRENT: a CUDA
    /// call can wait for the driver's lock while another thread holds it waiting for the GPU, whose window waits
    /// for its doorbell, #31); batch_poll then makes no CUDA call before every layer is served.
    int batch_serve(PoolMultiFn pool, void* user);
    void set_external_serve(bool on) { ext_serve_.store(on, std::memory_order_release); }
    /// A slot's sampling (temperature / top_p / top_k / min_p / seed; penalties are not applied in batch windows):
    /// its row is drawn again on the last stage with Philox(seed, position), as a solo window draws it.  Greedy by
    /// default.  Set on the first stage, it reaches the last.
    void set_slot_sampling(int slot, const strata::kernels::SamplerParams& sp) {
        if (slot >= 0 && slot < (int) slot_sp_.size()) slot_sp_[(size_t) slot] = sp;
        if (next_) next_->set_slot_sampling(slot, sp);
    }
    /// PROBABILISTIC DRAFT ACCEPTANCE in batch windows (spec_prob.hpp; the flag the solo path uses, STRATA_SPEC_PROB): the drafter's q list (host, kSpecQStride int32s)
    /// for the proposal in `slot`'s NEXT batch window.  sample_rows then judges that slot's two rows (the token and its proposal) by rejection sampling - accept with
    /// min(1, p/q), the residual sample on a reject, out[t] = the proposal when kept - instead of keeping the proposal only when it equals the target's sample.  Taken
    /// once: the pointer is forgotten after the window.  Single GPU only (the caller does not set it on a layer split).
    void set_slot_spec_q(int slot, const int32_t* q) {
        if (slot >= 0 && slot < (int) slot_q_.size()) slot_q_[(size_t) slot] = q;
    }
    const int32_t* batch_out() const { return b_out_; }
    bool last_stage() const { return g_ != nullptr && le_ == g_->n_layers; }
    /// commit() returns without waiting for its graph (a single-GPU session sets it): the next window follows it on
    /// the same stream and the drafter reads nothing it writes, so it overlaps the draft. Whoever reads or writes
    /// the session from another stream or the host afterwards (a new request, a checkpoint, a snapshot, the prompt
    /// path, the end of a run) calls wait_commit() first.  STRATA_COMMIT_SYNC=1 keeps the wait.
    static void set_commit_async(bool on);
    /// Waits for the last commit graph when commit() did not (an event recorded after it, not the whole device);
    /// false with `err` when it failed.  Free when nothing is pending.
    bool wait_commit(std::string& err);

    // ---- PIPELINED WINDOWS (--pipeline-windows, a layer split on two GPUs).  One conversation's windows with the
    // stages overlapped: stage 0 runs window K+1 while stage 1 still runs window K.  The same window as `run`, driven
    // without blocking the host, so one host thread keeps a window in flight on each stage (the batch pipeline's
    // pattern, batch_launch / batch_poll, for one sequence with drafts).  Two verifiers per stage (one per window
    // parity) share the stage's stream and each has its own hand-off.  `pl_launch` stages and launches (it never
    // captures: `capture_all` first, with nothing in flight), `service` serves the layers whose doorbells have rung
    // and returns at once, `done` polls the window's completion, `pl_finish` reads the picks, `pl_commit_async`
    // queues the commit.  Nothing chains to `next_`: the caller drives every stage.
    /// The compute stream to use instead of a private one (the two verifiers of one stage share it).  Before `init`.
    void set_stream(cudaStream_t s) { ext_stream_ = s; }
    /// Every layer copies the token rows to the host (doorbell_publish), not only the layers with a routed expert
    /// outside the VRAM tier by the device's residency table: with windows in flight the adaptive tier marks an
    /// expert evicted on the host (the pool then computes it on the CPU) before the device table follows.  Also turns
    /// the device-planned layers (E-6) off, which read the device table this mode lets lag.  Before the first window
    /// (its graphs are captured there).
    void set_always_publish(bool on) {
        always_publish_ = on;
        if (on) device_plan_ = false;
    }
    /// 0.1.43: the adaptive tier's overlap gate (see AdaptGate).  Refused (false) with the device-planned layers (E-6),
    /// which never ask the host.  The pointer must outlive the verifier's windows.
    bool set_adapt_gate(AdaptGate* g) {
        if (g != nullptr && device_plan_) return false;
        adapt_gate_ = g;
        return true;
    }
    double ms_gate = 0;   ///< host time spent holding a layer's plan for the adaptive copies (decode timing prints it)
    cudaStream_t stream() const { return cs_; }
    int device() const { return device_; }
    /// Capture every window size and the commit graph now (a capture syncs the stream: never with a window in flight).
    bool capture_all(std::string& err);
    bool pl_launch(int T, const int32_t* tokens, int64_t pos0, std::string& err);
    /// Stage a window ahead of its launch (positions, and the PLE rows from `ple_prev` = the two tokens before the
    /// window as they WILL be, their pages prefetched).  A later `pl_launch` of the same window (T, pos0, tokens, and
    /// `ss.ple_prev` equal to `ple_prev` by then) skips the staging; anything else stages again.
    bool prestage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2], std::string& err);
    /// 1: every layer served; 0: the GPU has not reached the next layer yet; -1: an error (`err`).
    int service(PoolMultiFn pool, void* user, std::string& err);
    bool in_flight() const { return fl_active_; }
    /// The window's graph (and its profile copy) completed; false while it runs.  An error sets `err`.
    bool done(std::string& err);
    /// After `done`: the profile, the last stage's host sampling and picks (`out` may be null on an earlier stage).
    bool pl_finish(int32_t* out, std::string& err);
    /// The commit without a host sync; `ss.ple_prev` advances now (host side).  A second call for the same window
    /// (after its state was restored) replays it with another count.
    bool pl_commit_async(int n_keep, std::string& err);
    /// Fold another verifier's counters and GPU profile into this one's (the two verifiers of one stage report once).
    void absorb_stats(Verifier& o);
    /// The watchdog's line for a pipelined verifier: in flight, layers served, the GPU's ring and flags, its events.
    void diag_pipelined(std::FILE* f, const char* name) const;

    /// Measurement hook (STRATA_LOGPOS): after run(), write one line per row t of the last window's head -
    /// "pos target logprob top top_logprob hit extra_logprob target_logprob_without_extra" - where row t is the
    /// distribution at pos0 + t, targets[t] is the token at pos0 + t + 1, extra_logprob is the log-probability of
    /// `extra_id` in the same row, and the last column is the target's log-probability in that row renormalized
    /// over every token but `extra_id` (both nan when they do not apply).  A layer split's earlier stage forwards
    /// to the stage that holds the head.
    bool window_logprobs(const int32_t* targets, int T, int64_t pos0, int32_t extra_id, std::FILE* out,
                         std::string& err);

    /// STRATA_HARM_IDLE (harm_idle.hpp): the exact top-1 id of each of the last window's T rows, into top1[0..T), kept in
    /// memory (no file).  The same head-logits read and argmax rule as window_logprobs.  A layer split's earlier stage
    /// forwards to the stage that holds the head.
    bool window_exact_top1(int T, int32_t* top1, std::string& err);

    /// STRATA_HARM_IDLE: the budget test's flip verdict for one replayed row, the sibling of route_fragile_settle for the idle
    /// pass.  It touches only the running test's per-arm counts (auto_rc, auto_fl) and its own ho_rc / ho_fl; it never touches
    /// the pending cut state or the request's brake counts (req_rc, req_fl), which belong to a live re-check.
    static void route_harm_idle_settle(int arm, bool flipped);

    /// Token t's residual after the last layer, (hc, n_embd) on the device, valid until the next `run`.
    const float* final_R(int t) const;
    const float* final_R_all() const { return next_ ? next_->final_R_all() : R_; }

    /// The GPU plan the pool writes each layer (VRAM hits + the PCIe share of the misses); give it to the
    /// dispatch (`ExpertDispatch::plan`) before the first `run`.
    GpuPlanSink* plan_sink() { return &sink_; }
    /// Plan v0.3 P6: split the window into two token groups and pipeline the CPU experts of one with the GPU work
    /// of the other (default on).  Set before the first `run`.
    void set_split(bool on) { split_ = on; }
    /// Plan v0.3 P6: how the PCIe share of the misses reaches the GPU: 0 = DMA into staging (the copy engine works
    /// beside the CPU; best when the CPU is compute-bound, the i-quants), 1 = the grouped kernel reads the mapped
    /// arena directly, 2 = a copy kernel stages it inside the graph (no API calls on the pool's thread; best when
    /// the CPU is RAM-bound, Q2_0).  Set before the first `run`.
    void set_pcie_mode(int mode) { sink_.pcie_mode = mode; }
    /// Called before every window this verifier launches (run, the batch and pipelined launches): the device's
    /// residency table catches up with the host's (the adaptive tier's evictions while its copies are in flight).
    /// It gets this verifier's stream; false (with the message in `err`) fails the launch.
    void set_pre_launch(std::function<bool(cudaStream_t cs, std::string& err)> f) { pre_launch_ = std::move(f); }
    /// the pool never plans a PCIe share (--pcie-frac 0): the window skips that path.  Before the first run.

    /// The PCIe count of each layer from measured costs (PcieModel) instead of a fixed share: the spin kernels stamp
    /// each step's GPU work (the plan's arrival, the PCIe part's start, the wait for the CPU's rows; GPU clock), the host
    /// times its pool, and after each window *model (the dispatch's) takes the costs. One GPU, no batch slots. Set
    /// before `init` (the stamps are captured). `paused`: a request's own --pcie-frac holds meanwhile.
    void set_pcie_balance(PcieModel* model) { bal_ = model; }
    /// STRATA_LA_NEED: the dispatch whose readers say which look-ahead dists each decode window computes (null: all dists, as before).
    void set_pred_need_dispatch(const ExpertDispatch* d) { pred_need_d_ = d; }
    /// DFlash2 drafter taps (CUDA builds with STRATA_HAVE_DFLASH2): the layers whose hidden state the drafter reads.  block_input: the tensor each
    /// layer's attention reads, after its hyper-connection mix and norm (the Qwen4 DFlash2 tap; default off = no tap, no cost).  Set before
    /// `init`; tap_dev() = [max_t][taps][n_embd] floats, valid until the next window.
    void set_taps(const std::vector<int>& layers, bool block_input = true) { tap_req_ = layers; tap_block_ = block_input; }
    const float* tap_dev() const { return tap_dev_; }
    bool tapping() const { return tap_on_; }
    const std::vector<int>& tap_layers() const { return tap_layers_; }
    void pause_pcie_balance(bool paused) {
        bal_paused_ = paused;
        if (bal_ != nullptr && m_bal_ != nullptr) bal_->on = !paused;
    }
    bool pcie_balance_on() const { return bal_ != nullptr && m_bal_ != nullptr; }

    double ms_wait = 0, ms_pool = 0, ms_host = 0, ms_commit = 0;
    int64_t windows = 0;
    /// STRATA_VERIFY_PROFILE=1 - GPU stage times of the windows since the last call (ms per
    /// window), as one line; empty when off.
    std::string profile_report();

    /// Loop Detection at startup: every window size's graphs and its pass chain are built now, so the card memory they take is seen
    /// before the first request.  False: one could not be built (err says which).
    bool prebuild_windows(std::string& err);

private:
    RemoteExpertOpt* remote_opt_ = nullptr;
    bool capture(int T, std::string& err);
    // batch windows (see init_slots)
    std::vector<SessionState*> slots_;
    bool batch_rec_ = false;               ///< record_window is capturing a batch window
    int row_base_ = 0;                     ///< ... its hand-off rows start here (a pipeline group's own rows)
    int brow_[8] = {};                     ///< ... and row t is slot brow_[t]
    bool last_batch_ = false;              ///< the last run was a batch window (set_plan_slot: one group)
    std::map<std::vector<int>, cudaGraphExec_t> exec_bm_, commit_bm_;   ///< full row layout avoids slot-ID collisions
    std::map<std::vector<int>, uint64_t> bm_used_;   ///< last use of each captured layout (LRU)
    uint64_t bm_tick_ = 0;
    size_t batch_graph_limit_ = 0;         ///< 0: keep every captured batch graph (0.1.39); N: LRU-evict beyond N layouts
    uint64_t batch_graph_floor_ = 0;       ///< set_batch_graph_floor
    int last_rows_[8] = {};                ///< the slots of the last batch window's rows
    bool bm_loop_ = false;                 ///< Loop Detection: the batch window being recorded or run takes every pass
    std::map<int, int64_t> slot_loop_pos_; ///< per slot: the position of its last looped window (-1 or absent: its last window was plain)
    std::vector<int> bkey(const int* rows, int S, int hbase) const {   // #871: the doorbell variant has its own graphs
        std::vector<int> k = batch_key(rows, S, hbase);
        k.push_back(ar_off_ ? 1 : 0);
        k.push_back(bm_loop_ ? 1 : 0);   // Loop Detection: a looped batch window has its own graphs
        return k;
    }
    static std::vector<int> batch_key(const int* rows, int S, int hbase) {
        std::vector<int> k;
        k.reserve((size_t) S + 1);
        k.push_back(hbase);
        for (int t = 0; t < S; ++t) k.push_back(rows[t]);
        return k;
    }
    // batch_launch / batch_poll (with external serving, batch_serve runs on another thread: running and the served
    // layer count are atomics, set by batch_launch before running)
    std::atomic<bool> b_running_{false};
    std::atomic<int64_t> b_k_{0};
    int64_t b_steps_ = 0;
    std::atomic<bool> ext_serve_{false};
    // when a layer was last served (steady clock ticks): the serving thread writes it, batch_poll's checks read it
    std::atomic<int64_t> b_last_{0};
    void ring_now() {
        b_last_.store((int64_t) std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_release);
    }
    std::chrono::steady_clock::time_point last_ring() const {
        return std::chrono::steady_clock::time_point(
            std::chrono::steady_clock::duration(b_last_.load(std::memory_order_acquire)));
    }
    std::chrono::steady_clock::time_point ext_checked_{};   ///< batch_poll's last check with external serving
    int32_t b_out_[8] = {};
    std::vector<strata::kernels::SamplerParams> slot_sp_;
    std::vector<const int32_t*> slot_q_;   ///< set_slot_spec_q: the drafter's q list per slot for the next window (nullptr: none)
    bool sample_rows(int S, std::string& err);   ///< the sampled slots' rows of the last batch window
    int32_t* h_commitb_ = nullptr; int32_t* m_commitb_ = nullptr;   // per slot [1, 0, pos, -1 ..], stride 2 + max_t
    int32_t* commitb_ = nullptr;
    float* tail_snap_b_ = nullptr;         ///< per (slot, QSA layer) indexer tail snapshot
    void* arena_b_ = nullptr;
    int64_t last_pos_b_[8] = {};
    bool capture_batch(const int* rows, int S, int hbase, std::string& err);
    /// Free the graph pair of the least recently used batch layout other than `keep` (`evicted`: there was one).
    bool evict_batch_graph(const std::vector<int>& keep, bool& evicted, std::string& err);
    /// cudaGraphInstantiate; out of VRAM, batch layouts other than `key` are evicted (LRU) until it fits.
    bool instantiate_evicting(cudaGraphExec_t& ex, cudaGraph_t graph, const std::vector<int>& key, const char* what,
                              std::string& err);
    void collect_profile();   ///< STRATA_VERIFY_PROFILE: add the last window's stamps to prof_sum_
    void accumulate_profile(const unsigned long long* stamps);   ///< one window's stamps (host copy) into prof_sum_
    // pipelined windows (pl_launch ...)
    cudaStream_t ext_stream_ = nullptr;   ///< set_stream: the stage's shared stream (not destroyed here)
    bool always_publish_ = false;
    bool adapt_gate_wait(int32_t layer, std::string& err);
    AdaptGate* adapt_gate_ = nullptr;     ///< 0.1.43: STRATA_ADAPT_OVERLAP's gate (null: off)
    void pl_stage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2]);
    cudaEvent_t ev_done_ = nullptr, ev_commit_ = nullptr;
    unsigned long long* prof_pin_ = nullptr;   ///< pinned host copy of the stamps (pipelined windows)
    bool fl_active_ = false, fl_prof_ = false, fl_ple_ = false, commit_live_ = false, pl_prestaged_ = false;
    int fl_T_ = 0;
    int64_t fl_k_ = 0, fl_total_ = 0;
    double fl_since_ms_ = 0, fl_flush_ms_ = 0, fl_launch_ms_ = 0;
    int32_t pl_prev_[2] = {-1, -1};
    std::vector<uint32_t> pl_ple_rows_;   ///< the window's PLE rows (T x PLE_N_HEADS), gathered when layer 0 is served
    bool capture_commit_batch(const int* rows, int S, int hbase, std::string& err);
    bool stage_batch(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos, std::string& err);
    strata::kernels::SamplerParams sampling_ = [] {
        strata::kernels::SamplerParams s;
        s.greedy = true;
        s.temperature = 0.0f;
        return s;
    }();   ///< greedy by default; per-request via set_sampling
    const int32_t* hist_d_ = nullptr;   ///< penalty-history row (set_history); null = no penalties apply
    const int32_t* spec_q_ = nullptr;   ///< set_spec_q: the drafter's q rows for the next window (host)
    int spec_nq_ = 0;
    int32_t* d_spec_ = nullptr;          ///< device: kVerifyMaxT draft ids, then kVerifyMaxT q rows
    int hist_len_ = 0;
    bool head_sampling_ = true;          ///< set_head_sampling
#if defined(STRATA_GPU_METAL)
    void* metal_ = nullptr;              ///< the Metal decode window (metal/src/engine/window.cpp): init/run/commit go there
#endif
    std::vector<float> logit_bias_host_;
    float* logit_bias_device_ = nullptr;
    int32_t* pos_bias_tok_d_ = nullptr;   ///< set_pos_bias: [kVerifyMaxT] on the device
    float* pos_bias_val_d_ = nullptr;
    bool pos_bias_on_ = false;
    int device_ = -1;                    ///< the device `init` ran on: run/commit switch to it (layer split)
    unsigned long long* rr_stats_ = nullptr;   ///< STRATA_ROUTE_RESIDENT's counters on device_ (#1578); null: none
    // --loop-adapter, loop types 1-4 (STRATA_LOOP_TYPE): the pass-1 record of each core layer, one slice per core layer, rows = the window's
    // rows (max_t_).  lp_orig_ [core_len][rows][K] router picks of pass 1 (K picks, the model's top-k); lp_sub_ [core_len][rows] substituted-rank bits; lp_cnt_ [8].
    // (E8/C6) These tables lie in the window arena (the carve in init; sizes from loop_record_sizes), freed with it.
    int32_t* lp_orig_ = nullptr;
    uint16_t* lp_sub_ = nullptr;
    unsigned long long* lp_cnt_ = nullptr;   ///< [8]: pass-1 substitutes, later-pass picks of them, later-pass picks, reused entries (type 4); [4] later-pass plan calls, [5] device-planned, [6] reused entries not resident (loop_plan_count)
    int64_t lp_rows_ = 0;
    // --loop-adapter type 4: the pass-1 real outputs (fp16) [core_len][rows][K][N], the reuse map [core_len][rows][K] (the pass-1 rank a later
    // entry reuses, or -1), and the encoded ids the host dispatch reads ([rows][K]: -(id)-2 = reused; K picks, the model's top-k).  Allocated for type 4 only.
    uint16_t* lp_rec_ = nullptr;
    int32_t* lp_reuse_ = nullptr;
    int32_t* lp_enc_ = nullptr;
    // STRATA_LOOP_SUBERR (type 4/6, measurement only; null when off): the stand-in shadow of each reused pick - its expert [rows][10] (-1: none),
    // its plan (pl layout), its expert output [rows][10][N] (fp32) - and the error sums [core_len][3] (double: sum diff^2, sum real^2, count).
    int32_t* lp_shid_ = nullptr;
    int32_t* lp_shplan_ = nullptr;
    float* lp_shout_ = nullptr;
    double* lp_sube_ = nullptr;
    // STRATA_LOOP_SKIP=measure (measurement only; null when off or not loaded): device double [3 * T], running sums: the first later pass's
    // entry (sum ||m1 - m0||^2, sum ||m1||^2, rows) at [0..2] and each later pass p's core end (sum ||m_p - m_(p-1)||^2, sum ||m_p||^2, rows)
    // at [3p..3p+2] (pass 1 at [3..5], as before; passes 3 and up are the depth measurement).
    // loop_skip_window reads them after each window's sync and keeps the per-window differences on the host.
    double* lp_skip_ = nullptr;
    // STRATA_LOOP_SKIP=measure, per-row signals (loop_own_row_* in loop_adapter.hpp): device double [4][P][rows][3] (P = extra passes, rows =
    // lp_rows_): the own-delta sizes of the entry and the mixer's two boundary steps (own mode only) and the router margin at the core's exit
    // (kind 3).  Zeroed before each decode window; read after its sync (loop_skip_window).  Null when off.
    double* lp_row_ = nullptr;
    void loop_skip_window();   ///< host: after a window's sync, this window's step sizes (no-op when lp_skip_ is null)

    // ---- THE PER-WINDOW PASS CHOICE (STRATA_LOOP_SKIP=on = skip, STRATA_LOOP_MORE=on = more; docs/OWN_MODE_LEARNER.md 9.11 / 9.12) ----
    // A window is recorded as a CHAIN of graphs cut at each pass boundary: P[0] = the prelude and pass 0 (up to the core's exit), P[j] = pass j,
    // the last P = the last pass, the coda, the head.  The host launches either the next P or Fin[j] = the state of the passes not run (seg
    // fill) + the coda + the head.  Which one is known AT LAUNCH (seg_plan_window: the drafter's confidence against the learned thresholds), so
    // the graphs go out back to back with no decision round trip.  The full single graph (exec_) is kept: every path that cannot take the chain
    // (pre-launch, the pipelined path, a layer split, a batch) runs it, and it runs every pass.
    static constexpr int kSegMax = 8;   ///< the schedule's pass limit (loop_adapter_load: 2..8)
    cudaGraphExec_t seg_p_[2][9][kSegMax] = {};     ///< [ar_off_][T][j]: the pass graphs
    cudaGraphExec_t seg_fin_[2][9][kSegMax] = {};   ///< [ar_off_][T][j]: stop after pass j (j <= passes - 2)
    bool seg_state_[2][9] = {};                     ///< the chain of [ar_off_][T] is captured (and usable)
    bool seg_tried_[2][9] = {};                     ///< the chain of [ar_off_][T] was attempted (once: a refusal or a failure is logged once)
    int seg_rec_ = 0;                  ///< recording: 0 the single graph, 1 the pass graphs (cuts end captures), 2 the fin graph of seg_fin_j_
    int seg_fin_j_ = 0;
    std::vector<cudaGraph_t> seg_graphs_;   ///< mode 1: the graphs ended at each cut, in order (pass graph j at each cut)
    bool seg_refused_logged_ = false;
    double* seg_acc_ = nullptr;        ///< device double [3 * kSegMax]: this window's change triples (index 3j: pass j's change; entry change at 0; logged for comparison)
    float* seg_thr_h_ = nullptr;       ///< host float [kSegMax]: tau_j, the confidence at or above which a window stops after pass j (NaN = never)
    float* seg_gap_h_ = nullptr;       float* seg_gap_d_ = nullptr;      ///< mapped float [kSegMax][8]: unused since the readout was dropped (allocated; the eligibility check names the block)
    int32_t* seg_top1_h_ = nullptr;    int32_t* seg_top1_d_ = nullptr;   ///< mapped int [kSegMax][8]: unused likewise
    float* seg_kv_ = nullptr;          ///< device: the K and V rows of each core QSA layer's last run pass (the fill reads them)
    int seg_passes_run_ = 0;           ///< the passes the last window ran (0: not a chain window)
    // THE CONFIDENCE RULE: the signal is the drafter's probability (set_pass_confidence), free and known before the launch.  Its meaning is
    // calibrated in SHADOW windows only.  A shadow window first runs the STOP PATH for real, once per owned cut j: the same window (same tokens,
    // same positions) as a genuine stop after pass j (P[0..j], the fill, the coda, the head; the very graphs a stopped window launches), through
    // run() itself (seg_probing_), then rewinds the one piece of state such a run leaves behind that the real window would read (the indexer
    // tails: seg_restore_tails) and runs the window with every pass.  The tokens the stop path emitted are compared with the full window's
    // (seg_probe_tok_ against out): a sample is "stopping here changed what the window emits".  Nothing here compares a logit lens: the coda is
    // always run, as in a real stop.  An ordinary window carries no probe.
    double seg_conf_in_ = NAN;         ///< set_pass_confidence: the next window's c (NaN: none); cleared by run()
    double seg_conf_win_ = NAN;        ///< the c of the window that ran last (what its sample is filed under)
    bool seg_shadow_now_ = false;      ///< this window is a shadow (it runs every pass after its probes; the samples of the learner)
    bool seg_shadow_next_ = true;      ///< the next window is a shadow (the learner sets it after each window; true until the first samples are in)
    int seg_stop_cut_ = -1;            ///< this window stops after pass seg_stop_cut_ (-1: runs every pass); decided at launch from c and the thresholds
    bool seg_probing_ = false;         ///< run() is executing a probe: a genuine stop at seg_probe_cut_ whose tokens are only measured
    int seg_probe_cut_ = -1;
    double seg_probe_conf_ = NAN;      ///< the probed window's c (seg_plan_window hands it back to the probe's own run)
    bool seg_probes_ran_ = false;      ///< this window's probes ran (all of them valid): its shadow samples count
    double seg_probe_ms_[kSegMax] = {};            ///< [j]: the wall ms of the probe at cut j (host start to host end, the sync included): the true price of a sample
    int32_t seg_probe_tok_[kSegMax][8] = {};       ///< [j][t]: the tokens the stop path at cut j put out (valid when seg_probe_have_[j])
    bool seg_probe_have_[kSegMax] = {};
    signed char seg_probe_agree_[kSegMax] = {};    ///< [j]: 1 the stop at j emits what the full window emits, 0 not, -1 not measured (every emitted row)
    signed char seg_probe_agree0_[kSegMax] = {};   ///< [j]: 1 the stop at j emits the same ROW 0 as the full window, 0 not, -1 not measured (the validated quantity)
    // timing of the chain's graphs: kind 1 = pass graph j (j = 0 the first), 2 = fin graph j.  Each launch records ONE event after it; a graph's
    // time is the interval from the previous graph's event (the window's start event for the first) to its own: the GPU's time from the end of
    // the graph before to the end of this one, which includes any idle gap the host left (a launch that came late, a doorbell round trip) -
    // that gap is a real cost of continuing, and an event recorded BEFORE the launch (the old bracket) measured the host's enqueue latency
    // as if it were GPU time (docs/OWN_MODE_LEARNER.md 9.12).  seg_ev_[kind][j][0] is the window's start event (kind 1, j 0 only), [1] the end event.
    cudaEvent_t seg_ev_[3][kSegMax][2] = {};
    cudaEvent_t seg_ev_from_[3][kSegMax] = {};   ///< the event each graph's interval starts at (set at launch; not owned)
    cudaEvent_t seg_ev_last_ = nullptr;          ///< the end event of the last graph launched in this window (not owned)
    bool seg_ev_used_[3][kSegMax] = {};
    void seg_restore_tails();         ///< rewind the indexer state of every QSA visit after a probe: the tails to the window's own snapshot, the dead key, pooled rows and block position to seg_save_tails' copy (see run())
    size_t seg_save_stride() const;   ///< floats per QSA visit in seg_tail_save_: the tail, the dead key, the pooled rows and the block position (largest visit)
    bool seg_copy_indexer(int qi, bool save, cudaStream_t s);   ///< one visit's dead key, pooled rows and block position: to seg_tail_save_ (save) or back to the slot
    bool seg_cut_on(int j) const;     ///< whether a button owns cut j (SKIP: cut 0; MORE: cuts 1 .. passes - 2)
    bool seg_probe_shadow(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, std::string& err);   ///< host, start of run(): a shadow window's stop-path probes
    void seg_plan_window();           ///< host, at launch: this window's shadow flag and stop cut, from c and the learned thresholds
    bool seg_chain_wanted(int T) const;                       ///< host: whether this window takes the chain (a shadow window or a stop is planned, and the chain is captured)
    bool seg_eligible(int T, std::string& why) const;         ///< host: whether the chain may be built at all for window size T
    bool capture_seg(int T, std::string& err);                ///< the chain's graphs (after the single graph)
    bool seg_decide(int T, int j, bool& stop, std::string& err);   ///< host: at cut j, launch the next graph or the fin graph
    float* seg_tail_save_ = nullptr;   ///< device [nQ * seg_save_stride()]: the QSA indexer state at the start of the last pass-choice window (what seg_fail and a probe's rewind go back to)
    bool seg_tail_saved_ = false;      ///< seg_tail_save_ holds the start state of the pass-choice window that is running
    cudaEvent_t seg_end_ev_ = nullptr; ///< the event seg_sync_bounded polls (created on first use, destroyed with the verifier)
    bool seg_save_tails(std::string& err);                    ///< host, before a pass-choice window launches: the QSA indexer state (tails, dead key, pooled rows, block position) to seg_tail_save_ (queued on cs_)
    cudaError_t seg_sync_bounded(cudaStream_t s);            ///< host: a stream's end for a pass-choice window, polled up to 20 s (cudaErrorNotReady: it never came)
    /// host: a pass-choice window (or probe) that cannot finish: names the wait in ONE log line, switches the pass choice off for the process, drains the
    /// GPU (release_gpu_waits), rewinds the indexer tails to the window's start, and runs the window again as a plain window (a probe returns with
    /// seg_passes_run_ 0: its caller takes it as no sample).  Returns run()'s result.
    bool seg_fail(int T, const std::string& where, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out, std::string& err);
    // Own-mode learner (STRATA_LOOP_OWN_GATE / STRATA_LOOP_OWN_MIXER, include/strata/core/loop_own_learn.hpp): on only in own mode with a flag
    // set.  Its objective is the stand-in error per extra pass (lp_sube_, measured while on); its step bounds are the own measurements
    // (loop_own_acc_*, zeroed before each decode window).  sube_snap_ is lp_sube_ at the last window (the per-window difference).
    bool own_learn_on_ = false;
    bool own_learn_gate_ = false, own_learn_mixer_ = false;
    bool own_learn_entry_ = false;          ///< STRATA_LOOP_OWN_ENTRY (C2): the low-rank entry's rank directions are learned too
    int own_learn_passes_ = 0;
    int own_learn_rank_ = 0;                ///< the entry rank the C2 measurements are laid out for (0: no C2 parameters)
    strata::core::own_learn::Learner own_learn_;
    std::vector<double> sube_snap_;
    void own_learn_init(bool keeps_real);   ///< at init: reads the flags, allocates the learner's measurements, sets the parameters
    void own_learn_window();                ///< decode window end (after its sync): the objective and step bounds in, the next window's values out
    void own_learn_report();                ///< at destruction: the learner's totals
    // device copy of VerifyHits::slot_off for the shadow plan (sized arenas): slot_off_d_ is uploaded only for the all-resident / device
    // plans, so the shadow plan cannot read it.  Null with slot_off null (the plan uses slot * blob, as the host plan does).
    unsigned long long* lp_slot_off_d_ = nullptr;
    // STRATA_LOOP_STOPP (opt-in, measurement only; null when off): the stop ids (mapped host memory: [0] count, [1..8] ids, written before
    // each window) and the probability of the stop ids per row of the window (mapped: written by the window graph, read after its sync).
    int32_t* h_stopid_ = nullptr;
    int32_t* m_stopid_ = nullptr;
    float* h_stopp_ = nullptr;
    float* m_stopp_ = nullptr;
    bool stopp_on_ = false;
    void stopp_prepare();                                       ///< host: the stop ids into the mapped buffer (before a window)
    void stopp_window(int T, const int32_t* tokens, const int32_t* out);   ///< host: after a window's sync, record its emitted rows
    std::atomic<bool> released_{false};  ///< #267: release_gpu_waits ran (maybe on the watchdog thread): no more windows
    bool all_resident_ = false;           ///< 100% of experts in [lb_, le_) resident in VRAM: zero-doorbell graph
    /// #871: the zero-doorbell graph plans from the device residency table alone, so it is only right while every
    /// expert of the stage is in VRAM.  A prompt loan, a VRAM shrink or an adaptive swap marks some -1 for a while:
    /// every window then runs the doorbell graph (exec_nr_ / the batch key's top bit), the same as a stage that never
    /// was all-resident.  refresh_ar() looks at the host table before each window.
    bool ar_off_ = false;
    bool ar_on() const { return all_resident_ && !ar_off_; }
    void refresh_ar();
    uint32_t* h_plan_err_ = nullptr; uint32_t* m_plan_err_ = nullptr;   // set by resident_plan on a -1 (all-resident graph)
#if defined(STRATA_GPU_SYCL)
    /// #5160 / #6016 (upstream bba1a0e92): this verifier's wait record (strata/core/window_wait.hpp), 4 words of mapped host memory.
    /// A GPU wait on the host that runs out writes it; stage_inputs() arms it with the window's epoch; wait_failed() reads it and
    /// fails the window (its tokens are never returned or committed) instead of letting the GPU go on with stale expert rows.
    uint32_t* h_wrec_ = nullptr; uint32_t* m_wrec_ = nullptr;
    uint32_t wepoch_ = 0;
    double wpool_ms_ = 0;   ///< the slowest CPU step of the current window (ms), for the message
    bool wait_failed(int64_t pos0, int T, int G, bool drain, std::string& err);
    bool drain_failed_window(int timeout_ms);
public:
    int64_t waits_expired = 0;   ///< windows discarded because a GPU wait on the host ran out
private:
#endif
    const int32_t* h_res_ = nullptr;      ///< the host residency table (VerifyHits::h_res)
    bool device_plan_ = false;            ///< E-6: resident-only layers planned on the device (STRATA_VERIFY_DEVICE_PLAN)
    /// --loop-adapter later passes: planned on the device whatever STRATA_VERIFY_DEVICE_PLAN says (allocated with skip_ at init; off when the
    /// loop is off, with always_publish, with the adaptive gate or a stage split - see verify.cpp "later-pass device plan")
    bool loop_dplan_ = false;
    uint32_t* skip_ = nullptr;            ///< E-6: per group, the ring whose plan the device built (0: the host's)
    unsigned* qcnt_ = nullptr;             ///< S26 STRATA_QFUSE: the HC read's q8_1 group counters (n_embd / 32)
    unsigned long long* slot_off_d_ = nullptr;   ///< E-6: the slot offsets on the device
    int64_t lb_ = 0, le_ = -1;           ///< set_stage: the layers this verifier runs (-1: to the last)
    int handoff_rows_ = 0;               ///< set_handoff_rows (0: kVerifyMaxT)
    const float* hand_in_ = nullptr;
    float* hand_out_ = nullptr;
    uint32_t* hflag_in_h_ = nullptr;     ///< set_handoff_flags: the incoming hand-off's ready word (host / device)
    uint32_t* hflag_in_d_ = nullptr;
    uint32_t* hflag_out_h_ = nullptr;    ///< ... and the outgoing one's
    uint32_t* hflag_out_d_ = nullptr;
    uint32_t* hcount_d_ = nullptr;       ///< handoff_publish's block counter (device memory)
    uint32_t* herr_h_ = nullptr;         ///< the bounded hand-off wait gave up (mapped; the reading stage's)
    uint32_t* herr_d_ = nullptr;
    uint32_t* hdrop_h_ = nullptr;        ///< STRATA_TEST_HANDOFF_DROP: the writing stage withholds its flag (mapped)
    uint32_t* hdrop_d_ = nullptr;
    bool handoff_failed(std::string& err) const;   ///< the bounded hand-off wait timed out in the last window
    int prelaunched_ = 0;                ///< prelaunch ran for a window of this size: run skips staging + launch
    /// The overlapped split: stage this window's inputs and launch its graph now (the graph waits on the hand-off
    /// flag); `run` then only serves the host side.  Called on a helper thread while the previous stage runs.
    bool prelaunch(int T, const int32_t* tokens, int64_t pos0, std::string& err);
    bool chain_overlap() const;          ///< this stage hands off through a flag to a next stage that waits on it
    Verifier* next_ = nullptr;
    void* next_user_ = nullptr;
    // set_cyclic: this stage's visits, their hand-offs, the shared itinerary, the visit being recorded / run, and
    // the window graphs of the visits not loaded into exec_ / exec_nr_ (cyc_select swaps them in)
    // exec / exec_nr: one graph per window size T (as exec_ / exec_nr_ are indexed); a visit's graphs are swapped in
    struct CycGraphs {
        cudaGraphExec_t exec[strata::kernels::kVerifyMaxT + 1] = {};
        cudaGraphExec_t exec_nr[strata::kernels::kVerifyMaxT + 1] = {};
    };
    std::vector<strata::kernels::LoopVisit> cyc_visits_;
    std::vector<float*> cyc_out_;
    const std::vector<CycHop>* cyc_hops_ = nullptr;
    std::vector<CycGraphs> cyc_graphs_;
    int cyc_loaded_ = 0;      ///< the visit whose graphs are in exec_ / exec_nr_
    int cyc_visit_ = 0;       ///< the visit being recorded / run
    int cyc_hop_ = 0;         ///< its place in the itinerary (set by the hop before it)
    std::vector<strata::kernels::LoopStep> sched_;   ///< this stage's step order (build_loop_schedule), built once in init
    // Loop Detection, detector on the side: a window the detector has not fired on runs the model's own layer order (sched_'s pass 0)
    // with the loop code off, as one graph, and fills the later passes' state (seg_fill) so that a later window can still be looped
    std::vector<strata::kernels::LoopStep> plain_sched_;
    cudaGraphExec_t plain_[2][9] = {};               ///< [ar_off_][T]
    bool plain_rec_ = false;                         ///< record_window is capturing such a graph
    int64_t full_pos_ = -1;                          ///< the last full window's position (-1: the last window was plain)
    bool cyc_entered_ = false;   ///< run() was entered from the previous hop (not from the caller)
    void cyc_select(int visit);
    std::vector<strata::kernels::LoopStep> cyc_owner_steps() const;   ///< every step this stage runs in a window
    bool ple_stage() const { return lb_ <= 1 && 1 < le_; }   ///< holds layer 1, where the PLE block runs
    void stage_inputs(int T, const int32_t* tokens, int64_t pos0);
    bool staged_ = false;
    bool copy_used_ = false;
    bool capture_commit(std::string& err);
    bool record_window(int T, cudaStream_t cs, std::string& err);
#if defined(STRATA_GPU_SYCL)
public:
    /// SYCL engine: capture every window graph now (one per window size) instead of on first use, so the first
    /// request does not pay for them (a 2,400-node graph takes tens of ms to finalize on this backend).
    bool warm(std::string& err);
private:
    // STRATA_VERIFY_STEPPED=1 (opt-in; Arc A-series / DG2): DG2 has no usm_atomic_host_allocations, so a running kernel
    // does not see the host's flag stores.  Stepped mode records the window as one graph per segment between host serves
    // and serves each layer group's CPU experts at a queue boundary.  step_hook_ after a group's doorbell publish (a
    // serve point), step_hook2_ after its VRAM expert groups (a split point).
    std::function<bool(int64_t, int)> step_hook_;
    std::function<bool(int64_t, int)> step_hook2_;
    std::vector<cudaGraphExec_t> seg_[9];
    std::vector<std::pair<int64_t, int>> seg_at_[9];   ///< the (layer, group) after segment i; the last has none
    std::vector<char> seg_kind_[9];                    ///< 1: a serve point, 0: a split point
    bool capture_segments(int T, std::string& err);
    float* dbgR_ = nullptr;   ///< STRATA_VERIFY_DEBUG: R (token 0) after every layer, n_layers x n_embd
    float* dbgM_ = nullptr;   ///< STRATA_VERIFY_DEBUG: mixed_ (token 0) after every layer
#endif
    /// The one-token self-commit for a window of T tokens: the window advances its own state (see verify.cpp).
    bool window_self_commits(int T) const;
    // #649: STRATA_VERIFY_TRACE=1 - a host event ring (trace_ev) and GPU breadcrumbs: the profiler's stamp points,
    // per layer and token group, written to mapped memory (null when the trace is off)
    void trace_ev(const char* what, int64_t step, int64_t layer, int64_t aux) const;
    unsigned long long* trace_h_ = nullptr;
    unsigned long long* trace_m_ = nullptr;
    size_t trace_n_ = 0;
    static constexpr int kProfPer = 33;              // stamps per layer (32 left the hc-read second
                                      // half's up-stamp at slot 32 = the next layer's slot 0: D8)
    bool prof_on_ = false;
    unsigned long long* prof_ = nullptr;              // device: n_layers * kProfPer + 4 stamps
    std::vector<unsigned long long> prof_h_;
    double prof_sum_[2][kProfPer] = {};   // [GDN / QSA layers][stage]
    int64_t prof_windows_ = 0;
    // STRATA_DECODE_STAGE_TIMERS=1 (off: no events, the graphs unchanged): stage boundaries recorded on the capturing
    // stream as event-record nodes inside each decode window graph, read back after the window's own sync in run().
    // Keyed by the window size and the graph variant (T * 2 + ar_off_).  The times of one window are the intervals
    // between consecutive boundaries in the stream's order; the forked shared-expert stream is a separate pair.
    static constexpr int kStageN = 22;         // other, hc-read, attn, gdn, ffn-read, router, doorbell, shared, plan-wait, vram-experts, pcie-wait, pcie-experts, cpu-wait, rows+combine, hc-write, look-ahead node, then (STRATA_LA_TIMING) the look-ahead's parts: gemv per dist (3), learner, select, tail
    static constexpr int kStagePerLayer = 24;  // boundaries per layer and token group (7 pre, the shared stream's pair, 7 post, the look-ahead node's 2, its 6 parts under STRATA_LA_TIMING)
    struct StageMark { cudaEvent_t ev; int stage; };
    struct StageChain {
        std::vector<cudaEvent_t> owned;   // created before the capture, destroyed with the verifier
        size_t used = 0;
        std::vector<StageMark> marks;     // the capturing stream's boundaries in its order; marks[0] = the window's start
        std::vector<std::pair<cudaEvent_t, cudaEvent_t>> shared;   // the forked shared stream: (fork on cs, end on sh)
    };
    std::map<int, StageChain> stage_chains_;
    StageChain* stage_cur_ = nullptr;   // set by capture() around record_window (null: off, or a batch window)
    double stage_ms_[kStageN] = {};     // summed over the windows harvested, all layers and groups (loop on: the first pass only)
    double stage_ms2_[kStageN] = {};    // loop on: the later passes (pass > 0) of the same stages; stage_mark tags them with kStLater
    double stage_shared_ms_ = 0.0;      // the forked shared stream's time (it overlaps the chain: not in the sum)
    bool stage_later_ = false;          // the step being recorded is a later pass (set by pre / post)
    int64_t lp_host_jobs_ = 0;          // loop on, later passes: the steps whose host pool made at least one CPU job (host only)
    int64_t stage_windows_ = 0;
    void stage_prepare(int key, int64_t n_layers);
    cudaEvent_t stage_event(cudaStream_t s, std::string& err);
    bool stage_mark(cudaStream_t s, int stage, std::string& err);
    void stage_harvest(int key);
    void stage_report() const;

    const WeightTable* wt_ = nullptr;
    const ModelGeometry* g_ = nullptr;
    SessionState* ss_ = nullptr;
    VerifyHits hits_;
    const NativeHead* head_ = nullptr;
    int max_t_ = 0;
    bool tap_on_ = false;               ///< set_taps and the buffer exist (init)
    bool tap_block_ = false;            ///< set_taps: the block-input tap (else no tap)
    std::vector<int> tap_req_;          ///< set_taps
    std::vector<int> tap_layers_;       ///< the tapped layer ids
    std::vector<int> tap_slot_;         ///< layer -> slot in tap_layers_, or -1
    float* tap_dev_ = nullptr;          ///< [max_t][taps][n_embd]
    float* ple_key_ = nullptr;   ///< STRATA_PLE_BATCH: the window rows' PLE key / value projections
    float* ple_val_ = nullptr;
    int last_t_ = 0;
    int64_t last_pos0_ = 0;
    int32_t last_tokens_[8] = {};
    int64_t n_vocab_ = 0;
#if defined(STRATA_GPU_SYCL)
    cudaStream_t cs_ = &dpct::get_in_order_queue();   // never null on SYCL: the SYCL-written paths use cs_-> directly
    cudaStream_t sh_cs_ = &dpct::get_in_order_queue();
#else
    cudaStream_t cs_ = nullptr;
    cudaStream_t sh_cs_ = nullptr;
#endif
    cudaEvent_t ev_fork_ = nullptr, ev_join_ = nullptr;
    cudaEvent_t ev_q8_ = nullptr;   // STRATA_VERIFY_QDEDUP with the forked shared stream: cs's q8_1 of the MoE input, waited on by sh_cs_
    // STRATA_PCIE_EARLY (pcie mode 2, the missed experts fetched by a copy kernel): the fetch runs on pf_cs_, forked from cs once the
    // layer's plan is on the device and joined back before the PCIe groups, so it overlaps the VRAM groups instead of following them
    cudaStream_t pf_cs_ = nullptr;
    cudaEvent_t ev_pf_fork_ = nullptr, ev_pf_join_ = nullptr;
    // STRATA_LOOKAHEAD_GPU_STREAM (CUDA): the look-ahead node on its own stream, forked from cs after the layer's MoE input
    // (mixed_) is complete and before the router; cs waits on ev_la_read_done_ before it next writes mixed_ (pre of the next
    // layer, grp 0) and joins ev_la_done_ at the window's end.  nullptr: the node stays on cs
    cudaStream_t la_cs_ = nullptr;
    cudaEvent_t ev_la_fork_ = nullptr, ev_la_read_done_ = nullptr, ev_la_done_ = nullptr;
    // STRATA_DF_BRANCH: a layer's mixer work that reads only the layer's input, captured as parallel graph branches
    // on these side streams (record_window); the same kernels on the same inputs, only their order is freer
    bool df_branch_ = false;
    cudaStream_t df_side_[2] = {};
    cudaEvent_t df_fork_ = nullptr;
    cudaEvent_t df_join_[2] = {};
    cudaGraphExec_t exec_[9] = {};
    cudaGraphExec_t exec_nr_[9] = {};   // #871: the doorbell variant of a stage that is all-resident otherwise
    bool la_win_[9] = {};               // STRATA_LA_LEARN: this window size's graph runs the learner (its batch follows each launch)
    const uint16_t* mtp_gate_ = nullptr; // STRATA_MTP_LA: the drafter's router weight (set_mtp_la)
    int mtp_src_ = -1;                   // STRATA_MTP_LA: the source layer whose router input the drafter's learner reads
    int64_t mtp_ne_ = 0, mtp_k_ = 0;     // STRATA_MTP_LA: the drafter's experts and top-k (set_mtp_la): the GEMV's rows, the learner's K
    // the learner's visits: the position of (layer, pass) in the full schedule, la_visit_of_[pass * la_visit_L_ + layer] (-1: none);
    // set in init with the learner (no loop: the visit is the layer)
    std::vector<int> la_visit_of_;
    int64_t la_visit_L_ = 0;
    int la_visit(int64_t layer, int pass) const;
    void la_learn_before_launch(int T);   // before a window's graph launch: the last batch's weights are done (and la_need_before_launch)
    bool la_learn_after_launch(int T, std::string& err);   // after a learning window's launch: its batch, on the side stream
    // STRATA_LA_NEED: the look-ahead dists each decode window computes, decided from the readers' state before its launch (la_need_before_launch)
    void la_need_before_launch(int T);
    const struct ExpertDispatch* pred_need_d_ = nullptr;   // the dispatch whose readers decide the dists (set_pred_need_dispatch)
    uint64_t la_dist_win_[kPredNeedSlots] = {};   // decode windows whose GEMV computed each dist slot (route_pred_slot), cumulative
    uint64_t la_sel_win_[kPredNeedSlots] = {};    // ... whose picks (top-10, mask, tail) were computed for each slot
    uint64_t la_why_win_[kPredNeedSlots][kNeedReasons] = {};   // ... per reason (PredNeedReason) that asked for the slot
    int64_t la_need_wins_ = 0;                    // decode windows the look-ahead node ran in (with its dist bits)
    // fork 34a35db (STRATA_SIDE_MIXER=1): the GDN gates and the QSA indexer on a branch of the window's graph beside the
    // mixer's projections, joined before the recurrence / the attention
    cudaStream_t side_ = nullptr;
    cudaEvent_t mfork_ = nullptr, mjoin_ = nullptr;
    // fork b063c13 (STRATA_SIDE_MIXER=2): a second branch for the GDN gate projection and the QSA queries' chain
    cudaStream_t side2_ = nullptr;
    cudaEvent_t pfork_ = nullptr, pjoin_ = nullptr;
    cudaGraphExec_t commit_exec_ = nullptr;

    // mapped staging (host pointer, device alias)
    int32_t* h_tok_ = nullptr;   int32_t* m_tok_ = nullptr;     // T
    int32_t* h_step_ = nullptr;  int32_t* m_step_ = nullptr;    // T * kStepCount
    int32_t* h_pos_ = nullptr;   int32_t* m_pos_ = nullptr;     // T * n_head
    int32_t* h_commit_ = nullptr; int32_t* m_commit_ = nullptr; // [n_keep, n_keep-1, pos_0 .. pos_{T-1}]
    float* h_ple_ = nullptr;     float* m_ple_ = nullptr;       // T * n_embd
    int32_t* h_out_ = nullptr;   int32_t* m_out_ = nullptr;     // T argmax ids
    uint32_t* h_nf_ = nullptr;   uint32_t* m_nf_ = nullptr;     // #879: kVerifyMaxT * kNonfiniteBlocks flags
    int nf_row_ = -1;                     ///< nonfinite_row()
    int64_t nf_pos_ = -1;                 ///< nonfinite_pos()
    uint32_t nf_mask_ = 0;                ///< nonfinite_in(): bit t = row t
    void note_nonfinite(int T, const int64_t* pos_b);   ///< the window's flags (+ STRATA_NAN_INJECT) -> nf_row_
    unsigned long long* h_dbg_ = nullptr; unsigned long long* m_dbg_ = nullptr;   // STRATA_DBG_SUMS: [layer][stage][row] checksums
    int dbg_T_ = 0; int64_t dbg_pos0_ = 0;
    float* h_x_ = nullptr;       float* m_x_ = nullptr;         // doorbell payload: T * n_embd
    int32_t* h_ids_ = nullptr;   int32_t* m_ids_ = nullptr;     // T * k
    int32_t* h_cand_ = nullptr;  int32_t* m_cand_ = nullptr;    // T * k, STRATA_CAPTURE only (null when off): the stand-in rule's candidate per pick
    float* h_w_ = nullptr;       float* m_w_ = nullptr;         // T * k
    uint16_t* h_rs_ids_ = nullptr; uint16_t* m_rs_ids_ = nullptr;   // STRATA_ROUTER_TRACE_SCORES: the router's top-N ids per row (T * rs_n_), host-mapped
    float* h_rs_lg_ = nullptr;     float* m_rs_lg_ = nullptr;        // the same picks' raw logits (T * rs_n_); both null unless rs_n_ > 0
    int rs_n_ = 0;                 // STRATA_ROUTER_TRACE_SCORES = N; 0: off (no buffers, no kernel launch, no pool hand-off)
    // STRATA_ATTNW_DECODE=M (stage 1, recording only; docs/DESIGN-router.md 16.7): the head-mean window of each decode row at each QSA
    // layer, host-mapped per layer: h_aw_ [aw_layers_][max_t_][M] floats, h_aw_pos_ [aw_layers_][max_t_] positions.  aw_M_ 0: off (nothing
    // allocated, launched or handed to the pool).  aw_have_[l] is set when layer l's window is recorded (at capture or at run time).
    int64_t aw_M_ = 0;
    int aw_layers_ = 0;
    float* h_aw_ = nullptr;        float* m_aw_ = nullptr;
    int32_t* h_aw_pos_ = nullptr;  int32_t* m_aw_pos_ = nullptr;
    std::vector<uint8_t> aw_have_;
    strata::kernels::QsaShapes aw_shapes_;
    // one window for `n` rows t0.. of layer l, right after that layer's attention over `p` (the rows' own pools); nothing when off
    void attnw_decode_record(int64_t l, int t0, int n, const strata::kernels::QsaAttnPools& p, cudaStream_t cs);
    // the pool call of layer l for rows tb.. (n rows) gets their window (or none when layer l has none)
    void attnw_dispatch(int64_t l, int tb, int n);
    uint32_t* h_seq_ = nullptr;  uint32_t* m_seq_ = nullptr;
    uint32_t* h_flag_ = nullptr; uint32_t* m_flag_ = nullptr;
    uint32_t* h_flagA_ = nullptr; uint32_t* m_flagA_ = nullptr;  // the GPU plan is in place
    uint32_t* h_flagB_ = nullptr; uint32_t* m_flagB_ = nullptr;  // the PCIe share's DMA copies have landed
    // set_pcie_balance: per step (layer x group, stride 2 groups) the GPU's clock as the plan arrives, as the PCIe
    // part starts and as it waits for the CPU rows (4 words a step); the pool's ms, its experts, the PCIe ones, and
    // whether the step had a plan
    unsigned long long* h_bal_ = nullptr; unsigned long long* m_bal_ = nullptr;
    std::vector<double> bal_p_;
    std::vector<int32_t> bal_nc_, bal_np_;
    std::vector<char> bal_ok_;
    PcieModel* bal_ = nullptr;
    bool bal_paused_ = false;
    void pcie_balance_window(int64_t steps, int G);
    cudaEvent_t commit_done_ = nullptr;   // recorded after an async commit (set_commit_async); see wait_commit
    bool commit_pending_ = false;
    cudaStream_t copy_ = nullptr;                                 // the copy engine's stream (DMA of missed experts)
    using FlagSet = strata::core::FlagRaise;
    FlagSet flag_sets_[2 * 160 * 2] = {};                         // host-function arguments, one per (step, group)
    static void fetch_dma(void* ctx, const uint8_t* const* src, int n, size_t bytes);
    static void raise_flag(uint32_t* flag, uint32_t value);
    /// Flag B for `want`, behind every copy queued on copy_ (an empty plan must not overtake an earlier layer's DMA).
    void raise_flag_b_ordered(uint32_t want);
    int32_t* h_plan_ = nullptr;  int32_t* m_plan_ = nullptr;     // counts | start | dst | tok | ptr (as int32 pairs)
    int64_t plan_i32_ = 0;                                        // int32 words in the plan block
    GpuPlanSink sink_;
    uint32_t cur_layer_ = 0;
    static void publish_plan(void* ctx);
    void set_plan_slot(int grp);
    bool split_ = false;   // opt-in (--spec-split): exact but slower, see the overlap study
    std::function<bool(cudaStream_t, std::string&)> pre_launch_;   // set_pre_launch
    int groups_[9] = {};
    float* h_ymiss_ = nullptr;   float* m_ymiss_ = nullptr;     // T * k * n_embd

    // latent MoE (latent-experts branch): every pointer stays null for an ordinary pack.  The experts of a latent pack run in a latent
    // space: D (hidden -> one latent vector per group) before them, U (latent -> hidden, per group) after.  The D/U pair, the group labels
    // and the sizes come from the session-level LatentTab (core/latent_share.hpp); nothing here is sized by a constant.
    bool latent_ = false;
    int lat_fmt_ = 8, lat_G_ = 0;
    bool lat_u_packed_ = false;   // the device U was repacked (LatentTab): latent_u_grouped takes the int4-load kernel
    int64_t lat_ELL_ = 0, lat_E_ = 0;
    size_t lat_d_layer_ = 0, lat_u_layer_ = 0;                // one layer's D and U bytes
    const uint8_t *lat_d_ = nullptr, *lat_u_ = nullptr;       // the session pair (device, not owned)
    const int32_t* lat_labels_dev_ = nullptr;                 // [n_layers * n_expert] (device, not owned)
    uint8_t *lat_xq_ = nullptr, *lat_xlq_ = nullptr, *lat_uq_ = nullptr;   // q8_1 of x [T], of xl [T*G], of yl [T*K]
    float *lat_xl_ = nullptr, *lat_yl_ = nullptr;             // [T*G, ELL] (D's output), [T*K, ELL] (the GPU's A output)
    float* lat_yfull_ = nullptr;                              // [T*K, ELL]: the GPU's and the CPU pool's A rows together, U's input
    float* h_latxl_ = nullptr;   float* m_latxl_ = nullptr;    // mapped: the D rows for the CPU pool (row t*G + g)
    uint32_t* h_xlseq_ = nullptr; uint32_t* m_xlseq_ = nullptr;   // mapped: the D stage's doorbell (layer + 1 once layer's rows landed)

    // device
    void* arena_ = nullptr;
    int32_t *tok_ = nullptr, *step_ = nullptr, *pos_ = nullptr, *commit_ = nullptr;
    float *ple_ = nullptr, *emb_ = nullptr, *R_ = nullptr, *mixed_ = nullptr, *bo_ = nullptr;
    float *R_anchor_ = nullptr, *R_mprev_ = nullptr, *R_m0_ = nullptr;   // Looped adapter residual checkpoints
    float *ab_alpha_ = nullptr, *ab_beta_ = nullptr;                     // Looped adapter GDN a/b LoRA scratch
    float *inj_ = nullptr, *inj2_ = nullptr, *lo_ = nullptr, *rs_ = nullptr, *xn_ = nullptr;
    uint8_t* xq_ = nullptr;                                   // T columns of q8_1
    uint8_t* xil_ = nullptr;                                  // fork F4: the interleaved copy of xq_'s 2-4 columns
    uint8_t* sh_xq_ = nullptr;                                // T columns of q8_1 for shared expert branch
    float *qkv_L_ = nullptr, *h_L_ = nullptr, *gate_L_ = nullptr, *beta_L_ = nullptr;   // per GDN layer
    float *z_ = nullptr, *y_ = nullptr, *y_dummy_ = nullptr;
    // STRATA_DRAFT_TRACE (measurement only; zero-sized when off): the window's residual after each traced layer, [layer][max_t][hc * n_embd]
    float* dtr_ = nullptr;
    void draft_trace_write(int T, const int32_t* tokens, int64_t pos0, const int32_t* out);
    float *qfull_ = nullptr, *qcur_ = nullptr, *kcur_ = nullptr, *vcur_ = nullptr, *idx_raw_L_ = nullptr;
    float *qidx_ = nullptr, *scores_ = nullptr, *attn_ = nullptr, *attn32_ = nullptr, *attn_scratch_ = nullptr;
    float* tail_snap_ = nullptr;                              // per QSA layer
    int32_t* sel_ = nullptr;
    float *logits_ = nullptr, *w_ = nullptr, *shared_ = nullptr, *parts_ = nullptr, *hit_out_ = nullptr;
    int32_t *ids_ = nullptr, *hit_slot_ = nullptr, *hit_dst_ = nullptr, *hit_count_ = nullptr;
    int32_t* plan_ = nullptr;                                     // device copy of the plan block
    uint8_t* staging_ = nullptr;                                  // VRAM slots for the PCIe share of the misses
    static constexpr int64_t kStagingBlobs = 16;
    static constexpr int64_t kPcieGroupRows = 4;                  // the PCIe call's groups side by side (of <= 16)
    uint8_t* hit_xq_ = nullptr;
    uint8_t* nat_xq_ = nullptr;   // plan v0.3 P6: q8_1 activations for a native pack's grouped experts
    float* hit_xs_ = nullptr;
    void* hit_scratch_ = nullptr;
    float *head_mixed_ = nullptr, *head_inj_ = nullptr, *head_logits_ = nullptr;
    uint16_t* sh_bf16_ = nullptr;
    uint8_t* arg_scratch_ = nullptr;   ///< argmax_rows' partials and counters
    float* gate_ent_ = nullptr;        ///< QDH demand gate: the head's entropy per row (T floats; null unless STRATA_QDH_ROW is set)
    bool gate_ent_live_ = false;       ///< the head's window graph holds the entropy launch (set at record time when a gated row exists)
    float* dyn_gap_ = nullptr;         ///< STRATA_ROUTE_BUDGET_DYN: the head's top-1 minus top-2 raw logit per row (T floats; off: none)
    int32_t* dyn_top1_ = nullptr;      ///< STRATA_FRAGILE_RECHECK: the head's top-1 id per row (T ints; off: none); flips are judged on it
    float* row_shift_ = nullptr;       ///< STRATA_FRAGILE_RECHECK: per row, the stand-ins' moves this stage's layers made (T floats; off: none)
    // STRATA_STANDIN_LEARN (opt-in, whole model on one GPU, needs STRATA_FRAGILE_RECHECK; null when off): the stand-in corrections
    float* lrn_c_ = nullptr;           ///< device [n_layers][experts][experts]: the learned weight scale per (layer, true expert e, stand-in s); 1 until ready
    int32_t* lrn_rec_ = nullptr;       ///< device [T][4]: each row's first stand-in (layer, rank, true expert, stand-in); layer -1 none (reset per decode window)
    float* lrn_ys_ = nullptr;          ///< device [T][N]: the cut window's stand-in down output per row (y_s)
    float* lrn_ye_ = nullptr;          ///< device [N]: the exact re-run's true-expert down output (y_e) at the pending layer
    int32_t* lrn_gate_ = nullptr;      ///< device [4]: mode (0 off, 1 capture y_s, 2 capture y_e), layer, rank
    float* lrn_pe_ = nullptr;          ///< device [n_layers][experts][experts] (STRATA_STANDIN_BALANCE): the risk factor per pair (1 until ready)
    strata::kernels::MaskEvs* mev_ = nullptr;   ///< STRATA_MASK=learn: device, the replaced picks of each decode row (native_router.hpp)
    float* mlr_logit0_ = nullptr;               ///< STRATA_MASK=learn: device [vocab] the cut row's first-pass logits (head stage)
    float* mlr_kl_ = nullptr;                   ///< STRATA_MASK=learn: device [1] the re-check's KL
    struct StandinLearnState;
    float* lrn_x_ = nullptr;           ///< device [T][N] (STRATA_SUBFIT_LOG): each stand-in row's layer input at its first stand-in's layer
    strata::kernels::SubfitProbeBufs sp_{};   ///< STRATA_SUBFIT_LOG: the probe buffers (kernels/subfit_capture.hpp)
    // SPEC-substitute-fit stage 2 (STRATA_SUBFIT_APPLY set, not off; the learner on): the original pick of each substituted slot (int16
    // [T][10], -1 none) and its corrected flag ([T][10]); both consumed by subfit_apply.  The device tables: LUT, A, B, c, resid, nfit.
    int16_t* sub_orig_ = nullptr;
    uint8_t* sub_flag_ = nullptr;
    strata::kernels::SubfitTables sub_tab_{};
    bool sub_on_ = false;              ///< the apply path exists (buffers, tables, the route wiring, the apply launch)
    int sub_mode_ = 0;                 ///< 1 dynamic, 2 all (0 when off)
    bool sub_started_ = false;         ///< A uploaded and the learner's state written to the tables
    // SPEC-substitute-fit shadow samples (the learner on, STRATA_SUBFIT_SHADOW > 0): the router's list of each row's substitutions
    // ([T][cap][4], counts [T]) and the exact successor's capture of row 0 per layer (picks [L][10], input [L][N], outputs [L][10][N])
    int32_t* shd_list_ = nullptr;
    uint32_t* shd_n_ = nullptr;
    int32_t* shd_ids_ = nullptr;
    float* shd_x_ = nullptr;
    float* shd_y_ = nullptr;
    int shd_cap_ = 0;
    bool shd_on_ = false;
    // --state-gate (set_route_top1): the router's raw top-1 per layer and row of the window, copied in the graph (device
    // [n_layers][kVerifyMaxT]); rt_last_ok_: the last run() was a plain window whose copies are all of its layers
    bool rt_req_ = false;
    bool rt_on_ = false;
    int32_t* rt_top1_ = nullptr;
    bool rt_last_ok_ = false;
    uint32_t shd_salt_ = 0;
    bool sp_on_ = false;               ///< the logger's buffers exist
    bool x_on_ = false;                ///< the layer-input capture exists (STRATA_SUBFIT_LOG or STRATA_SUBFIT_LEARN: lrn_x_ and its launch)
    bool sp_win_ = false;              ///< this window is a probe window (set at its begin)
    int sp_every_ = 64;                ///< STRATA_SUBFIT_PROBE_EVERY: decode windows per probe window
    uint64_t sp_decode_ = 0;           ///< decode windows seen
    std::shared_ptr<StandinLearnState> lrn_st_;   ///< host: the pairs, the pending sample, this request's counts (verify.cpp)
    int32_t* one_ = nullptr;           ///< device {1}: the n_keep of a one-token window, which commits itself
    float *sh_gate_ = nullptr, *sh_up_ = nullptr, *sh_g_ = nullptr;
    float* hist_snap_ = nullptr;                              // T * NG_HIST * NG_HC_DIM
    int64_t cap_ = 0, max_blocks_ = 0, attn_scratch_floats_ = 0;
};

/// The stop ids the engine ends requests on (the generate options' eos_ids); STRATA_LOOP_STOPP reads them.  Process-wide.
void verify_set_loop_stop_ids(const std::vector<int64_t>& ids);

}  // namespace strata::core
