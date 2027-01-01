// src/core/verify.cpp - see include/strata/core/verify.hpp.
#include "strata/qdh/engram_feed.hpp"
#include "strata/core/engine_scope.hpp"
#include "strata/core/batch_rows.hpp"
#include "strata/kernels/proj_lora.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/verify.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"   // STRATA_ATTNW_DECODE: qsa_decode_attn_window and its dump
#include "strata/core/standin_pool.hpp"
#include "strata/core/subfit_samples.hpp"
#include "strata/core/subfit_shadow.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/core/subfit_learn.hpp"
#include "strata/core/risk_concentration.hpp"
#include "strata/core/harm_idle.hpp"
#include "strata/kernels/subfit_capture.hpp"
#include "strata/kernels/qdh_row_apply.hpp"   // QDH phase 2, M5: the donor row on the decode path
#include "strata/qdh/row_decode.hpp"
#include "strata/core/capture_cold.hpp"   // STRATA_CAPTURE: cold_capture_on() decides whether the stand-in candidates are mapped
#include <random>
#include "strata/core/route_control.hpp"
#include <cstring>
#include <system_error>
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
#include "strata/core/host_graph_launch.hpp"
#endif
#include "strata/core/remote_expert_opt.hpp"
#include "strata/core/dma_batch.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/core/paired_test.hpp"
#include "strata/core/recheck_cheap.hpp"
#include "strata/core/recheck_gate.hpp"
#include "strata/kernels/capture_router.hpp"   // SPEC-capture section D: the router samples (STRATA_CAPTURE=1)
#include "strata/kernels/capture_act.hpp"     // SPEC-capture section C: the activation summaries (STRATA_CAPTURE=1)
#include "strata/capture/capture_writer.hpp"
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <intrin.h>
#endif

#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/route_prior.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/loop_adapter.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_gr_postops.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/core/latent_share.hpp"   // latent-experts branch: the session's latent D/U tables
#include "strata/kernels/latent.hpp"      // latent-experts branch: latent_plan_rows, latent_u_grouped
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/core/progress.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"
#if defined(STRATA_HAVE_DFLASH2)
#include "strata/kernels/dflash2.hpp"   // df2_tap_rows: the DFlash2 block-input tap
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <filesystem>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <optional>
#include <thread>
#include <vector>
#include <chrono>
#include <cmath>
#include <unordered_map>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <immintrin.h>

#if defined(STRATA_GPU_METAL)
// The Metal backend's decode window (metal/src/engine/window.cpp): this file's init/run/commit hand over to it.
namespace strata::metal_engine {
void window_destroy(void* w);
void* window_create();
bool window_init(void* w, const strata::core::ModelGeometry& g, strata::core::SessionState& ss, int max_t, int64_t max_cells,
                 int64_t* n_vocab, std::string& err);
bool window_run(void* w, int T, const int32_t* tokens, int64_t pos0, bool head, int32_t* out, std::string& err);
bool window_commit(void* w, int n_keep, std::string& err);
bool window_copy_logits(void* w, int t, float* host);
}  // namespace strata::metal_engine
#endif

namespace strata::core {
namespace {

constexpr float EPS = 1e-6f;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
const bool g_dbg = std::getenv("STRATA_VERIFY_DEBUG") != nullptr;
// STRATA_DECODE_STAGE_TIMERS=1: the decode window's stage boundaries (Verifier::stage_mark); the ids index stage_ms_
inline bool g_stage_timers() { static const bool on = [] { const char* v = std::getenv("STRATA_DECODE_STAGE_TIMERS"); return v != nullptr && v[0] == '1'; }(); return on; }
// STRATA_PCIE_EARLY (on by default on CUDA; =0 off): the PCIe share's fetch kernel runs on its own stream beside the VRAM groups (Verifier::pf_cs_).
// Measured on an RTX 3060 (Qwen UD-Q4_K_XL): about 7% off the decode window.  Not measured on AMD (HIP): there it stays opt-in (=1).
inline bool pcie_early_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PCIE_EARLY");
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
        return v != nullptr && v[0] == '1';
#else
        return v == nullptr || v[0] != '0';
#endif
    }();
    return on;
}
enum StageId : int { kStOther = 0, kStHc, kStAttn, kStGdn, kStFfn, kStRouter, kStDoor, kStShared,
                     kStPlan, kStVram, kStPcieWait, kStPcieExp, kStCpuWait, kStRows, kStHcWrite, kStLa,
                     // STRATA_LA_TIMING's split of the look-ahead node (lookahead_node, the fused path): the GEMV of dist slot s is kStLaGemv + s
                     kStLaGemv, kStLaGemv2, kStLaGemv4, kStLaLearn, kStLaSel, kStLaTail };
constexpr int kStLater = 0x100;   // --loop-adapter: a stage mark recorded by a later pass (pass > 0) is charged to stage_ms2_
inline bool g_lfuse() { static const bool on = [] { const char* v = std::getenv("STRATA_LFUSE"); return v != nullptr && v[0] == '1'; }(); return on; }
// STRATA_ROUTE_RESIDENT=<margin logits> (+ STRATA_ROUTE_RESIDENT_RANKS=lo-hi, default 6-9): residency-biased routing.
struct RouteResidentCfg;
RouteResidentCfg& route_resident_cfg();
// STRATA_LA_LEARN=1 (opt-in): the look-ahead's learned correction (native_router.cu la_learn_*); STRATA_LA_LEARN_TIMING=1 times its training
// STRATA_LA_LEARN unset = auto: on.  A learned predictor already on disk (data/predictor-*.bin; the serve start says so through
// la_learn_set_saved, before the verifier allocates) is loaded; without one the learner starts from the plain router and learns from scratch.
// =1 on, the same; =0 off.
static int g_la_saved = 0;
static bool la_learn_env_on() {
    static const int mode = [] { const char* e = std::getenv("STRATA_LA_LEARN"); return e == nullptr ? 2 : (e[0] == '0' ? 0 : 1); }();
    return mode != 0;   // auto (2) and =1: on; =0: off (g_la_saved only decides whether a file is loaded)
}
// the engine found nothing to read the look-ahead's picks (VerifyHits::lookahead_idle): the learner was not allocated (Verifier::init)
static bool la_learn_idle_ = false;
// STRATA_LA_TIMING=1 (opt-in): the GPU look-ahead's cost per decode window (Verifier::la_cost, one line per request): the look-ahead node's
// time in the window (stage marks, kStLa) and the learner's timing (training launch, main-stream wait).  Off: nothing here runs.
static bool la_timing_env() {
    static const bool on = [] { const char* e = std::getenv("STRATA_LA_TIMING"); return e != nullptr && e[0] == '1'; }();
    return on;
}
// STRATA_LA_GEMV_Q8=1 (opt-in): the look-ahead's router GEMVs read an 8-bit copy of each layer's router (made at init, route_pred_q8_*).
// Off: the bf16 routers, as before.  Read once.
static bool la_gemv_q8_env() {
    static const bool on = [] { const char* e = std::getenv("STRATA_LA_GEMV_Q8"); return e != nullptr && e[0] == '1'; }();
    return on;
}
// the stage marks run when the stage timers or the look-ahead timing are on (the same window events, the same harvest after the sync)
inline bool stage_timing_on() { return g_stage_timers() || la_timing_env(); }
static bool la_learn_timing_on() {
    static const bool on = [] { const char* e = std::getenv("STRATA_LA_LEARN_TIMING"); return e != nullptr && e[0] == '1'; }();
    return on || la_timing_env();
}
// STRATA_MASK_RESIDENT (opt-in, =1; unset or 0: the old rule): the mask moves a pick only onto a cheap expert, the masked set is chosen by
// the measured SSD demand, and p and g move only by the live flip comparison (no mask test).  Read once.  Opt-in since 7 Nov: on 8095 it
// cut SSD reads ~20% but not decode time, and with STRATA_MASK_FLOOR=all its MMLU-Pro reasoning ran longer (7 of 40 past 3000 tokens).
static bool mask_resident_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_MASK_RESIDENT"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}
// SPEC-router-fuse (STRATA_ROUTER_FUSE=0: all off; STRATA_ROUTER_FUSE_LA=0: the look-ahead's step off; STRATA_ROUTER_FUSE_POST=0: the
// post-routing step off).  Default on.  Read once.
static bool router_fuse_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_ROUTER_FUSE"); return v == nullptr || v[0] != '0'; }();
    return on;
}
static bool la_fuse_la_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_ROUTER_FUSE_LA"); return router_fuse_on() && (v == nullptr || v[0] != '0'); }();
    return on;
}
static bool router_post_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_ROUTER_FUSE_POST"); return router_fuse_on() && (v == nullptr || v[0] != '0'); }();
    return on;
}
// STRATA_MASK_CTRL (default on, =0 off): the mask's control windows also run without STRATA_MASK_RESIDENT (SPEC-control-windows): the
// "without" side of the mask's re-checks then comes from them.  Off: only the resident rule runs control windows (the old gate).
static bool mask_ctrl_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_MASK_CTRL"); return v == nullptr || std::atoi(v) != 0; }();
    return on;
}
struct RouteResidentCfg {
    float margin = 0.0f;
    int lo = 6, hi = 9;
    bool count = false;   ///< decode windows count the router's own top-10 on the device (route_want_*)
    float repl_gap = strata::kernels::route_swap2_gap(); ///< STRATA_SWAP2_GAP=<logits>: a replaced pick counts for a quality swap only when its stand-in scores at least this far below it
    float want_lo = 1.0f; ///< STRATA_WANT_LOW=<w>: the swap round's demand counts a pick the floor replaces (rank >= lo) as w, a pick below the floor as 1
    int maxrank = 0;      ///< STRATA_ROUTE_MAXRANK=<n>: a stand-in must be within the router's first n places of all 512 (0: any)
    float bias = 0.0f;    ///< STRATA_ROUTE_BIAS=<beta>: the CCE bias, ln(1 + beta) added to a resident expert's logit before the top-10
    float wmax = strata::kernels::kStandinWmaxDefault;   ///< STRATA_ROUTE_WMAX=<w>: a missed pick is replaced only when the router's weight on it is below w (0: no limit)
    float budget = 0.0f;  ///< STRATA_ROUTE_BUDGET=<b>: a missed pick of rank < lo is replaced only when w * gap <= b (w: its weight, gap: its logit minus the stand-in's); 0: off
    float budget_tail = 0.0f;  ///< STRATA_ROUTE_BUDGET_TAIL=<b>: a missed pick of rank >= lo is replaced only when w * gap <= b (the margin does not apply); 0: off
    float edge = -1.0f;   ///< STRATA_ROUTE_RESIDENT_EDGE=<logits>: the rank below `lo` is replaced only by a close substitute
    float req_mult = 1.0f;  ///< S14: this request's factor on the budgets pushed to the kernels (standin_mult; 1 when the request asked nothing)
    // STRATA_ROUTE_BUDGET_DYN=<b_hi>,<gap_min>[,<b_lo>]: decode only, and it overrides `budget` there.  The next decode window runs at
    // b_lo when the smallest top-1 minus top-2 raw-logit gap over the rows the last window kept is below gap_min (a NaN counts as
    // below), else at b_hi.  A request's first decode window runs at b_lo.  Prompt windows keep `budget`, or b_lo when that is 0.
    bool dyn_on = false;
    float dyn_hi = 0.0f, dyn_gap = 0.0f, dyn_lo = 0.0f;
    bool dyn_cur_hi = false;                  ///< the next decode window runs at b_hi
    long long dyn_n_hi = 0, dyn_n_lo = 0;     ///< decode windows run at b_hi / at b_lo since the stats line last took them
    // STRATA_FRAGILE_RECHECK=1 (decode only; the serial decode loop): a row r of a window with stand-ins is a close call when a stand-in
    // moved it (row_shift[r] > 0, route_resident_k) and gap[r] < fragile_k * row_shift[r] (gap: its top-1 minus top-2 raw logit).
    // The window is cut before its first close call: rows before it are kept, and the close-call row is decided exactly by the next
    // window (ranks < lo with no stand-in).  A close call at row 0 makes no cut: a re-run would step the GDN/PLE state twice.
    // fragile_k is learned: from the first 64 decode windows (route_fragile_first: the 10th percentile of the moved rows' gap / shift, no
    // cut meanwhile), then by the re-checks (route_fragile_settle: every 50 re-checks of this process, k = 1.25 times the largest flipped ratio
    // in the ring; k never shrinks without a flip; a raise needs the ring's flip rate above the control ring's noise (Wilson 90%), and each
    // update moves k at most to 1.5 times or 0.5 times its value).  Flips are argmax changes (route_fragile_settle).
    // STRATA_FRAGILE_K0=<k> pins k: no learning, no updates, the file's k is not loaded over it.
    // Exploration: when no normal cut is found, every 16th eligible window cuts at the first moved row r >= 1 with ratio in [k, 8k) (explore cut).
    bool fragile_on = false;
    bool cuts_only = false;                   ///< set_route_cuts_only: cuts without the rest of the re-check (--state-gate)
    bool cuts() const { return fragile_on || cuts_only; }
    float fragile_k = 4.0f;                   ///< the close-call factor (set by the learning below, or STRATA_FRAGILE_K0)
    bool fragile_k_set = false;               ///< k is set: STRATA_FRAGILE_K0, or learned from the first kFragileLearn windows (no cut before)
    bool fragile_k_pinned = false;            ///< STRATA_FRAGILE_K0 is set: k never learns or updates, and the file's k does not replace it
    float fragile_k_file = 0.0f;              ///< the k the tune file holds (loaded); written back in place of a pinned k (0: none)
    // SPEC-substitute-fit stage 2 step 3: STRATA_SUBFIT_APPLY's mode slot (0 off, 1 dynamic, 2 all), read once.  The k and the control ring
    // of this slot are the process's; the other slots stay in the gate file as they were (gate::KByMode).
    int subfit_mode = 1;
    enum { kFragileLearn = 64, kFragileSamples = 20000, kFragileK = 50 };
    long long fr_eligible = 0;                ///< eligible windows (k set, stand-in moves) counted by route_fragile_first: every 16th may explore
    long long fr_session = 0;                 ///< re-checks settled in this process (the ring's entries; the k update every 50)
    int fr_learn_windows = 0;                 ///< the learning windows counted so far
    std::vector<float> fr_learn_ratio;        ///< the learning windows' gap / shift of their moved rows 1.. (cleared when k is set)
    std::vector<float> fr_samp_shift, fr_samp_gap;   ///< this request's moved rows: stand-in shift and gap (medians on the stats line)
    enum { kFragileRing = 200 };              ///< the re-checks kept for the k update (collected in this process only)
    float fr_ratio[kFragileRing] = {};        ///< per re-check (ring): gap / row_shift of the cut row
    bool fr_flip[kFragileRing] = {};          ///< per re-check (ring): the exact row differed from the stand-in's token
    bool fr_explore[kFragileRing] = {};       ///< per re-check (ring): the cut was an explore cut
    int fr_pos = 0, fr_n = 0;                 ///< the ring's next slot and its filled count
    // Noise control (STRATA_FRAGILE_RECHECK): every kCtrlEvery eligible windows with no normal or explore cut, the first accepted row r >= 1
    // that no stand-in moved (row_shift 0) is re-checked the same way.  Its flips are the noise of a re-decision (two windows of the same
    // tokens differ on their own), so they never enter fr_flip / req_fl / auto_fl.  The last kCtrlRing control re-checks are kept.
    enum { kCtrlEvery = 32, kCtrlRing = 400 };   // (400 = the gate's persisted control re-checks, gate::kCtrlKeep: the seed fills it whole)
    // STRATA_FRAGILE_CTRL_EVERY=<n> (default 128, 0 = the old selection below): every n-th eligible decode window (a non-merged window of a
    // learned k, with a stand-in budget or AUTO, not an exact re-run) is a control window decided BEFORE it runs: route_fragile_control sets
    // the device flag, so route_resident_k and the mask kernel move no pick and row_shift stays 0.  Its selection then takes the first
    // row r >= 1 (every row is unmoved), so the re-check compares exact with exact.  A mask control window waits for the next window.
    long long fr_ctrl_every = 128;
    bool win_fctl = false;                    ///< this window is a fragile control window (set by route_budget_window; route_fragile_first selects its row)
    bool fr_ctrl[kCtrlRing] = {};             ///< per control re-check (ring): the exact row's top-1 differed from the stand-in's
    int fr_ctrl_pos = 0, fr_ctrl_n = 0;       ///< the control ring's next slot and its filled count
    long long fr_ctrl_win = 0;                ///< eligible windows counted for the control cadence (the old selection's counter when fr_ctrl_every is 0)
    // control windows' counts and tokens / seconds per window kind (0 other decode, 1 fragile control, 2 mask control, 3 exact re-run, not counted),
    // this request's (route_control_take takes and resets them)
    long long kn[4] = {0, 0, 0, 0}, ktok[4] = {0, 0, 0, 0};
    double ksec[4] = {0.0, 0.0, 0.0, 0.0};
    int win_kind = 0;                         ///< the kind of the window being run (set by route_budget_window)
    long long fr_ctrl_rc = 0, fr_ctrl_fl = 0; ///< this request's control re-checks and their flips (the stats line takes them)
    long long fragile_rechecks = 0, fragile_flips = 0;   ///< all re-checks and flips
    float fragile_pend_ratio = 0.0f;          ///< the pending cut's gap / row_shift
    bool fragile_pend_explore = false;        ///< the pending cut is an explore cut
    bool fragile_pend_control = false;        ///< the pending cut is a control re-check (its verdict is the noise floor)
    bool fragile_exact = false;               ///< the next decode window runs ranks < lo exact (after a cut)
    bool win_exact = false;                   ///< this window is a flip re-check's exact re-run (set by route_budget_window): no STRATA_MASK moves in it
    // SPEC-recheck-cheap change 1: STRATA_RECHECK_ROW_ONLY (default on): the exact successor of a cut makes only its row 0 exact (the fragile
    // flag's row count is 1 for it); the request's budget stays for the other rows.  Off: the whole-window exact successor (budget 0, win_exact).
    bool recheck_row_only = true;
    // SPEC-recheck-gated: STRATA_RECHECK_GATE (default on, needs the fragile re-check; 0 = the re-check of before).  Rule 1-3 per row from the
    // drafter's probability (the decode loop computes the uncertain rows' bits, route_gate_rows); eligibility for a cut (route_fragile_first);
    // rule 4 audit windows; rule 5 the threshold mover on gs (the learner's totals, eligible rows only).
    bool gate_on = false;                     ///< the gate is active (STRATA_RECHECK_GATE, and the fragile re-check)
    long long gate_audit_every = 256;         ///< STRATA_RECHECK_AUDIT_EVERY: every n-th decode window is an audit window (0 = none)
    long long gate_win = 0;                   ///< decode windows counted for the audit cadence (process-wide)
    uint32_t gate_bits = 0;                   ///< this window's uncertain-row hold bits (route_gate_rows; consumed by route_budget_window)
    bool gate_bits_set = false;               ///< route_gate_rows was called for this window
    bool gate_audit_win = false;              ///< route_gate_rows said this window is an audit window (consumed by route_budget_window)
    // THE PER-WINDOW PASS CHOICE meets the re-check: this window must run every pass and feeds the pass-choice learner nothing (set by
    // route_budget_window, consumed by seg_plan_window).  True for a control window (win_kind 1 fragile, 2 mask), a cut's exact successor
    // (win_kind 3: they compare exact with exact or measure the noise, which a stopped window would corrupt), an audit window, and a window
    // the gate holds rows of (the drafter is unsure of a row: it keeps every pass).
    bool win_pass_all = false;
    gate::State gs;                          ///< the learner's state: totals (eligible rows), P_HI, rank table (in-process for now)
    struct GateReq {                          ///< this request's gate counts (route_gate_take takes and resets them)
        long long held = 0, skipped = 0, audit_wins = 0, cuts = 0;
        long long au_moved[gate::kNone + 1] = {}, au_cut[gate::kNone + 1] = {}, au_flip[gate::kNone + 1] = {};
        gate::RankTable rk;
    } gq;
    struct ShiftReq {                         ///< step F: this request's calibration by shift decile and its refusals (route_shift_take resets them)
        gate::ShiftCal cal;
        long long cap_moves = 0, cap_rows = 0;   ///< refused moves and row launches with a refusal (the device counters, read at the request's end)
    } sq;
    // SPEC-recheck-gated step F: the per-row shift cap (STRATA_SHIFT_CAP, with the gate) and its multipliers; the calibration by shift decile
    bool cap_on = false;                      ///< caps are set before each non-audit window (the gate on, STRATA_SHIFT_CAP not 0)
    gate::CapMult cap_mult;                   ///< STRATA_SHIFT_CAP_CONF / _UNC / _NONE: multipliers of the running median (conf default +inf)
    float cap_last[3] = {INFINITY, INFINITY, INFINITY};   ///< the caps of the last window's classes (conf, unc, none), for the request line
    int gate_pend_sdec = 0;                   ///< the pending cut's shift decile (calibration)
    bool gate_pend = false, gate_pend_audit = false;   ///< a gate cut is waiting for its verdict
    int gate_pend_bucket = gate::kNone;
    long long gate_pend_rank[gate::kRankSlots][gate::kBands] = {};   ///< the pending cut's rank-wise swaps
    bool fragile_pend = false;                ///< a cut's row is waiting for the exact window that re-decides it
    int32_t fragile_pend_tok = 0;             ///< the stand-in window's top-1 id at the cut row (argmax, not the sampled token)
    bool fragile_pend_stop = false;           ///< the pending cut is a stop re-check (route_fragile_stop_cut: its row's stand-in token is a stop id)
    long long fr_stop_cuts = 0, fr_stop_kept = 0;   ///< this request's stop re-checks, and those whose exact top-1 agreed with the stand-in's (kept)
    float win_low = 0.0f, win_tail = 0.0f;   ///< the budgets (ranks < lo, ranks >= lo) the last window ran with
    long long fr_cuts = 0, fr_explore_cuts = 0, fr_moved = 0, fr_flips = 0;   ///< this request's cuts (explore ones too), explore cuts, rows moved by stand-ins, flipped re-decisions (the stats line takes them)
    // STRATA_ROUTE_BUDGET_AUTO=1 (needs fragile_on; decode loop only): the engine chooses ONE budget b for ranks < lo and ranks >= lo alike.
    // Process-wide (kept across requests).  An INTERLEAVED test compares two arms over the same stretch of decode, so content drift cancels:
    // the base arm at b and the candidate arm at b * s^d (s: auto_step, 1.25 at the start; auto_dir d: +1 up, -1 down).  Runs of kAutoRun non-merged decode windows
    // alternate between the arms; the first run of each pair alternates: arm of run r = (r % 2) ^ ((r / 2) % 2) (base, cand, cand, base, ...).
    // A test is a PAIRED sequential test (core/paired_test.hpp): the runs come in blocks of two (runs 2k, 2k+1 hold one run per arm), and
    // each block is a pair with d = ln(rate_cand / rate_base).  After each pair the test moves (mean d - 2 se > ln(1 + STRATA_TUNE_MIN_EFFECT)),
    // keeps (mean d + 2 se < that delta, or the pair cap: 160 budget, 240 mask), or continues.  The look waits while a cut is pending, so the
    // exact successor is charged to its block first.
    // An arm's speed = its committed tokens / its wall seconds: each window adds end - max(start, the previous window's end) when the previous
    // window was the same request, else end - start.  A cut window's exact successor is charged to the cut window's arm (its re-checks
    // cost that arm) but is not a scheduled window.
    // State machine: a round tests auto_first (stage 0).  A move (paired decision) sets b to the candidate and the next round starts with
    // that direction.  A keep starts the other direction (stage 1) against the same base; a keep there keeps b, and the next round starts
    // with the other direction (paired::DirState).  b is clamped to [0.02, 4].
    // The static STRATA_ROUTE_BUDGET / _TAIL / _DYN are ignored for decode (DYN is switched off); a prompt window keeps them.
    // The test's length is set by its pair count (paired::budget_rule / mask_rule), not by windows.
    enum { kAutoRun = 8 };
    bool auto_on = false;
    float auto_b = 0.1f, auto_b0 = 0.1f;      ///< the base budget of ranks < lo and of ranks >= lo; the start (STRATA_ROUTE_BUDGET_AUTO_B0)
    bool auto_testing = false;                ///< a test is running (its arms below)
    float auto_cand_b = 0.1f;                 ///< the running test's candidate budget (b * s^d, clamped)
    int auto_dir = 1;                         ///< the running test's candidate direction
    int auto_first = 1;                       ///< the direction the next round tests first
    int auto_stage = 0;                       ///< 0: the round tests auto_first; 1: the other direction
    long long auto_n[2] = {0, 0};             ///< the running test's scheduled windows per arm (0 base, 1 candidate)
    long long auto_tok[2] = {0, 0};           ///< its committed tokens per arm (scheduled and exact windows)
    double auto_secs[2] = {0.0, 0.0};         ///< its wall seconds per arm
    long long auto_runs = 0;                  ///< the running test's runs started
    int auto_run_left = 0;                    ///< windows left in the current run
    int auto_run_arm = 0;                     ///< the current run's arm
    int auto_win_arm = 0;                     ///< the arm of the window being run (set before its run)
    bool auto_win_sched = false;              ///< that window is a scheduled one (a run's window)
    int auto_cut_arm = 0;                     ///< the arm of the last cut window (its exact successor runs at this arm's budget)
    long long auto_req = 0;                   ///< the request counter (route_budget_begin)
    bool auto_have_last = false;              ///< a window of the search ran before (auto_last_end / auto_last_req are its)
    std::chrono::steady_clock::time_point auto_last_end{};
    long long auto_last_req = -1;
    long long auto_tests = 0, auto_tests_take = 0;   ///< tests finished; tests since the stats line took them
    // SPEC-recheck-cheap change 4: the running test's cuts per arm (route_fragile_cut, charged to the cut window's arm; control re-checks and
    // windows not timed by the arms are left out, as their tokens are).  Printed in the test line; the cut guard in the paired decision.
    long long auto_cuts[2] = {0, 0};
    // STRATA_MASK=learn x AUTO: after each budget test the next one is a MASK test (the mask's depth (p, g), see mask_test_begin): the same
    // interleaved arms, both at req_b; the arms are the mask's levels (uploaded when the arm changes).  Its state (p, g) lives in the learner.
    bool auto_mask = false;                   ///< the running test is a mask test
    // SPEC-recheck-gated step G: the rotation budget -> mask -> cap -> prefetch -> budget (tune_steps.hpp).  auto_next_kind: the kind the
    // scheduler starts next; auto_kind: the running test's kind (tune::Kind).  The cap and prefetch tests use the budget test's rule and
    // decision (paired::decide, the quality veto, the cut guard); their candidates are in auto_cap_cu / _cn and auto_pf_cand.
    int auto_next_kind = 0;                   ///< tune::Kind of the next test
    int auto_kind = 0;                        ///< tune::Kind of the running test (Budget when none runs)
    bool tune_cap_on = false, tune_pf_on = false;   ///< STRATA_TUNE_CAP / STRATA_TUNE_PREFETCH (with the gate; 0 = fixed)
    double auto_cap_cu = 0.0, auto_cap_cn = 0.0;    ///< the running cap test's candidate multipliers (the arm 1 values)
    long long auto_pf_cand = 0;               ///< the running prefetch test's candidate count (the arm 1 value)
    // SPEC-recheck-gated step H2: the margin test (m, the rotation's fifth kind).  The explore cuts per arm (route_fragile_settle: the first row
    // with ratio in [k_eff, 8 k_eff), every 16th window), flipped or not: the quality veto of the margin test (tune_steps.hpp explore_veto).
    double auto_k_cand = 1.0;                 ///< the running margin test's candidate m (the arm 1 value)
    long long auto_xrc[2] = {0, 0}, auto_xfl[2] = {0, 0};   ///< explore cuts / their flips per arm (base, candidate)
    bool tune_k_on = false;                   ///< STRATA_TUNE_K (with the gate; 0 = m fixed at 1.0)
    bool auto_mask_ok = false;                ///< the mask learner is active for this window (route_budget_window sets it before the scheduler)
    // Learned state across restarts (route_tune_open): standin-tune.txt beside the expert profile, keyed to the model fingerprint.
    // Written after each finished test and each k update; read once at serve start (AUTO / FRAGILE on).
    bool tune_open = false;                   ///< the file is kept (a model fingerprint and a path are known)
    uint64_t tune_fp = 0;                     ///< the model fingerprint the file is keyed to
    std::string tune_path;                    ///< the file
    bool auto_b0_env = false;                 ///< STRATA_ROUTE_BUDGET_AUTO_B0 is set: it overrides the file's b
    float auto_step = 1.25f;                  ///< the candidate's step factor s: candidate = b * s^d (saved; after a win in the same direction as the last win s grows to 2, after a loss it shrinks toward 1.1)
    int auto_last_win = 0;                    ///< the direction of the last win (0: no win yet)
    // The paired test (paired_test.hpp): the running test's pair statistics, the sums of the running pair block per arm (its two runs), a
    // block that ended and waits for a cut's exact successor (auto_pair_ready), and the minimum effect (STRATA_TUNE_MIN_EFFECT, 0.03 = 3%).
    paired::PairStats auto_pair;
    double auto_pt_tok[2] = {0.0, 0.0}, auto_pt_secs[2] = {0.0, 0.0};
    bool auto_pair_ready = false;
    double auto_min_effect = 0.03;
    // STRATA_FRAGILE_BRAKE (default on, =0 off; with FRAGILE and AUTO): each request has its own decode budget req_b, used for its decode
    // windows instead of auto_b.  route_budget_begin sets req_b = s[c] * auto_b (at least the class's clean level L[c], at most auto_b; per-class
    // learned, see cls_start).  A brake stops at L[c] while L[c] is known (route_fragile_settle).  The AUTO arms scale it: base req_b, candidate req_b * s^d.
    // A settled re-check of the request counts into req_rc / req_fl.  Evidence (route_wilson90, z = 1.645): the brake acts only with >= 15
    // re-checks and a Wilson 90% lower bound of flips / rechecks above 0.2; then req_b halves (below 0.01 it is 0) and the counts reset,
    // so it takes 15 more re-checks to act again.  Flips per committed token (the harm rises with it; the re-check rate does not): the
    // request's flips and committed decode tokens since its last brake (req_fl, req_tok) brake it when >= 3 flips, >= 100 tokens and the
    // Wilson 90% lower bound of flips / tokens is above 0.01.  Every 64 decode windows of the request, req_b grows by 1.25 (never above
    // auto_b; from 0 it becomes 0.25 * auto_b) when the request has >= 15 re-checks, a Wilson 90% upper bound <= 0.2 of its re-check
    // flip rate and a Wilson 90% upper bound <= 0.01 of flips per token.  The request's first grow check (window 64) sets req_b = auto_b
    // at once when that holds.  The search (auto_b) is unchanged by the brake.
    enum { kBrakeMin = 15, kBrakeWindows = 64, kAutoTokMin = 200, kBrakeTokMin = 100, kBrakeFlips = 3, kCleanTok = 400, kExploreMinRc = 16 };   // (kExploreMinRc: step H2)
    bool brake_on = true;                     ///< STRATA_FRAGILE_BRAKE: the per-request brake (off: req_b is auto_b for every request)
    float req_b = 0.1f;                       ///< this request's decode budget
    long long req_rc = 0, req_fl = 0;         ///< this request's re-checks and flips since its last brake
    long long ho_rc = 0, ho_fl = 0;           ///< STRATA_HARM_IDLE: replayed rows settled and flipped (route_harm_idle_settle; the idle log line)
    long long req_tok = 0;                    ///< this request's committed decode tokens since its last brake (route_req_commit)
    long long req_wins = 0;                   ///< this request's decode windows (the grow check every kBrakeWindows)
    long long req_brakes = 0;                 ///< this request's brakes (the stats line takes it at the end)
    long long auto_rc[2] = {0, 0}, auto_fl[2] = {0, 0};   ///< the running test's re-checks and flips per arm (of the cut window's arm)
    // The learned ceiling (kept in standin-tune.txt as "clean"): b_clean is the largest candidate budget of a completed test whose
    // candidate arm had <= 0.5 flips per 100 committed tokens over >= kCleanTok tokens.  A candidate above 2 * b_clean is not tested
    // (a loss); while b_clean is 0 the ceiling is 2 * auto_b0 (the start).
    double b_clean = 0.0;
    // STRATA_FRAGILE_BRAKE, learned per request size class c = floor(log2(prompt tokens)) (route_size_class; kClasses of them, the last
    // one takes the rest): cls_start[c] is the start fraction s of auto_b (initial 0.5); cls_clean[c] is the clean level L, the highest
    // req_b at which a request of the class finished with >= 100 committed tokens and a Wilson 90% upper bound of flips per token <= 0.01
    // (0 = unknown).  Kept in standin-tune.txt as "class <c> start <s> clean <L>" lines, for the classes seen (route_class_end).
    enum { kClasses = 32 };
    std::vector<float> cls_start = std::vector<float>(kClasses, 0.5f);
    std::vector<double> cls_clean = std::vector<double>(kClasses, 0.0);
    std::vector<bool> cls_seen = std::vector<bool>(kClasses, false);
    int req_class = 0;                        ///< this request's size class (route_budget_begin)
    long long req_tok_all = 0, req_fl_all = 0;   ///< this request's committed decode tokens and flips over the whole request (a brake does not reset them)
    // STRATA_ROLLBACK=1 (opt-in, --serve decode): the flips' token positions (generate.cpp's committed count: gen_now before the window,
    // fragile_pend_pos = gen_now + the cut row).  A brake also fires when >= kBrakeFlips flips fall within the last kRecentTok committed
    // tokens; the brake's evidence (first and last flip position, old and new budget) is kept for the caller (route_brake_take).
    enum { kRecentTok = 64, kFlipPosCap = 256 };
    bool rollback_on = false;                 ///< STRATA_ROLLBACK (read once)
    long long gen_now = 0;                    ///< the request's committed decode tokens before the window (route_gen_now)
    long long fragile_pend_pos = 0;           ///< the pending cut row's token position (route_fragile_pos)
    std::vector<long long> req_flip_pos;      ///< flips' positions since the request's last brake (capped, oldest dropped)
    long long brake_seq = 0;                  ///< brakes so far in the process (route_brake_take compares it)
    long long brake_taken = 0;                ///< the last brake_seq the caller took
    long long brake_first = -1, brake_last = -1;   ///< the evidence of the last brake: its first and last flip positions
    float brake_old = 0.0f, brake_new = 0.0f;
    bool low_open_off = false;                ///< STRATA_ROUTE_LOW_OPEN's rollback redo: ranks < lo follow the learned budget from the start
    bool low_open_seen = false;               ///< this request's windows ran with ranks < lo open (route_low_open_used)
    // #1578: one counter block per GPU.  A layer split inits a verifier per stage; a block allocated on whichever device
    // was current at the first init is unreachable from the other stage's kernels without P2P (illegal memory access).
    // The Verifier asks for its device's block in init (outside graph capture) and keeps the pointer: a launch never
    // picks the block by the host thread's current device.  nullptr (the allocation failed): the kernel runs without counters.
    std::mutex mu;
    std::map<int, unsigned long long*> blocks;
    unsigned long long* stats_on(int dev) {
        if (margin <= 0.0f || dev < 0) return nullptr;
        std::lock_guard<std::mutex> lk(mu);
        const auto it = blocks.find(dev);
        if (it != blocks.end()) return it->second;
        unsigned long long* p = nullptr;
        {
            const OnDevice on(dev);
            // 9 counters: [0..3] the prompt windows (T>8), [4..7] the decode windows (T<=8), [8] the decode windows' rank 0-1 stand-ins for an
            // expert outside the RAM tier (STRATA_ROUTE_RAM_FLOOR; the prompt windows never take that path), [9..11] the STRATA_ROUTE_BUDGET
            // replacements of ranks 0, 1 and 2 (both kinds of window), [12] the STRATA_ROUTE_BUDGET_TAIL replacements of ranks >= lo and
            // [13] the tail picks the bound kept exact (a stand-in existed); the kernel's bstats pointer is this block + 9
            if (cudaMalloc((void**) &p, 14 * sizeof(unsigned long long)) != cudaSuccess ||
                cudaMemset(p, 0, 14 * sizeof(unsigned long long)) != cudaSuccess) {
                (void) cudaGetLastError();
                if (p != nullptr) cudaFree(p);
                p = nullptr;
                std::fprintf(stderr, "route-resident: the counters could not be allocated on GPU %d; it runs without them\n", dev);
            }
        }
        if (blocks.empty()) {
            std::atexit([] {
                RouteResidentCfg& c = route_resident_cfg();
                for (const auto& kv : c.blocks) {
                    if (kv.second == nullptr) continue;
                    unsigned long long h[14] = {};
                    if (cudaSetDevice(kv.first) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess ||
                        cudaMemcpy(h, kv.second, sizeof(h), cudaMemcpyDeviceToHost) != cudaSuccess) {
                        (void) cudaGetLastError();
                        continue;
                    }
                    char who[32] = "";
                    if (c.blocks.size() > 1) std::snprintf(who, sizeof who, " (GPU %d)", kv.first);
                    std::fprintf(stderr, "route-resident%s: margin=%g ranks=%d-%d windows T>8 (prompt reads): tail_nonres=%llu swaps=%llu (%.1f%%) nonres_entries before=%llu after=%llu\n",
                                 who, c.margin, c.lo, c.hi, h[0], h[1], h[0] ? 100.0 * h[1] / h[0] : 0.0, h[2], h[3]);
                    std::fprintf(stderr, "route-resident%s: margin=%g ranks=%d-%d windows T<=8 (decode): tail_nonres=%llu swaps=%llu (%.1f%%) nonres_entries before=%llu after=%llu\n",
                                 who, c.margin, c.lo, c.hi, h[4], h[5], h[4] ? 100.0 * h[5] / h[4] : 0.0, h[6], h[7]);
                    if (strata::kernels::route_ram_floor_on())   // STRATA_ROUTE_RAM_FLOOR: rank 0-1 picks outside the RAM tier that took a stand-in
                        std::fprintf(stderr, "route-resident%s: ram floor (STRATA_ROUTE_RAM_FLOOR) rank 0-1 stand-ins for an expert not in the RAM tier (decode): %llu\n",
                                     who, h[8]);
                    if (c.budget > 0.0f)   // STRATA_ROUTE_BUDGET: the replacements of ranks 0, 1, 2 (prompt and decode windows together)
                        std::fprintf(stderr, "route-resident: budget %g: rank0 %llu rank1 %llu rank2 %llu replaced\n", c.budget, h[9], h[10], h[11]);
                    if (c.budget_tail > 0.0f)   // STRATA_ROUTE_BUDGET_TAIL: the ranks >= lo replaced by the bound, and the picks it kept exact
                        std::fprintf(stderr, "route-resident: tail budget %g: %llu replaced, %llu kept exact\n", c.budget_tail, h[12], h[13]);
                }
            });
        }
        blocks[dev] = p;
        return p;
    }
};
RouteResidentCfg& route_resident_cfg() {
    static RouteResidentCfg c;
    static const bool parsed = [] {
        RouteResidentCfg& r = c;
        // STRATA_STANDIN=1 (SPEC.md 13.20): every non-resident pick of every rank gets the best resident expert, whatever its
        // score (an unlimited margin over ranks 0-9 is exactly "the k best resident experts, softmax over the chosen"), and
        // the router's own top-10 is counted for the swap round. An explicit STRATA_ROUTE_RESIDENT / _RANKS still wins.
        const char* si = std::getenv("STRATA_STANDIN");
        if (si != nullptr && std::atoi(si) != 0) { r.margin = 1e30f; r.lo = 0; r.hi = strata::core::model_last_rank(9); r.count = true; }
        if (const char* v = std::getenv("STRATA_ROUTE_RESIDENT")) r.margin = (float) std::atof(v);
        if (const char* v = std::getenv("STRATA_ROUTE_RESIDENT_RANKS")) { std::sscanf(v, "%d-%d", &r.lo, &r.hi); strata::core::clamp_rank_range(r.lo, r.hi, "STRATA_ROUTE_RESIDENT_RANKS"); }
        // STRATA_ROUTE_RESIDENT_COUNT=1|0: count what the unmasked router wanted (decode windows) for the swap round
        if (const char* v = std::getenv("STRATA_ROUTE_RESIDENT_COUNT")) r.count = std::atoi(v) != 0;
        // a fractional floor: STRATA_ROUTE_RESIDENT_RANKS=2-9 with STRATA_ROUTE_RESIDENT_EDGE=1 is "floor 1.5" (rank 1 is
        // replaced only by a substitute within 1 logit of it)
        if (const char* v = std::getenv("STRATA_ROUTE_RESIDENT_EDGE")) r.edge = (float) std::atof(v);
        if (const char* v = std::getenv("STRATA_WANT_LOW")) r.want_lo = std::max(0.0f, (float) std::atof(v));
        if (const char* v = std::getenv("STRATA_ROUTE_MAXRANK")) r.maxrank = std::max(0, std::atoi(v));
        r.wmax = strata::kernels::standin_wmax_default(strata::core::model_last_rank(9) + 1);   // unset: by the model's top-k
        if (const char* v = std::getenv("STRATA_ROUTE_WMAX")) r.wmax = std::max(0.0f, (float) std::atof(v));
        // STRATA_ROUTE_BUDGET=<b> (> 0): the ranks below lo replace a missed pick only when w * gap <= b (see route_resident_k); off when unset or <= 0
        if (const char* v = std::getenv("STRATA_ROUTE_BUDGET")) r.budget = std::max(0.0f, (float) std::atof(v));
        // STRATA_ROUTE_BUDGET_TAIL=<b> (> 0): the ranks lo and up replace a missed pick only when w * max(gap, 0) <= b; off when unset or <= 0
        if (const char* v = std::getenv("STRATA_ROUTE_BUDGET_TAIL")) r.budget_tail = std::max(0.0f, (float) std::atof(v));
        // STRATA_ROUTE_BUDGET_DYN=<b_hi>,<gap_min>[,<b_lo>] (see RouteResidentCfg); off when unset or malformed
        if (const char* v = std::getenv("STRATA_ROUTE_BUDGET_DYN")) {
            float hi = 0.0f, gap = 0.0f, lo = 0.0f;
            const int n = std::sscanf(v, "%f,%f,%f", &hi, &gap, &lo);
            if (n >= 2 && hi >= 0.0f && gap > 0.0f) {
                r.dyn_on = true;
                r.dyn_hi = hi;
                r.dyn_gap = gap;
                r.dyn_lo = n >= 3 ? std::max(0.0f, lo) : 0.0f;
            } else {
                std::fprintf(stderr, "strata: STRATA_ROUTE_BUDGET_DYN=%s: want <b_hi>,<gap_min>[,<b_lo>] (b_hi >= 0, gap_min > 0); off\n", v);
            }
        }
        // STRATA_FRAGILE_RECHECK (default on, =0 off): close calls of a stand-in window are decided exactly (see RouteResidentCfg);
        // STRATA_FRAGILE_K0 its start.  Default since 24 Oct: with AUTO, 21 of 21 answers clean where a fixed 0.25 budget broke words
        // STRATA_FRAGILE_RECHECK: opt-in since 9 Nov (=1 on). Off by default: on 8095 (Qwen IQ3_S) re-check off ran 42.4-43.6 tok/s against
        // 31.0-33.7 with it on, and every answer read (3 short, 3 long x2, thinking text included) was correct and clean in both arms. The
        // re-check and everything that lives in it (gate, k learning, cap, stand-in learner, substitute-fit learner and flip mode) stay: =1.
        { const char* v = std::getenv("STRATA_FRAGILE_RECHECK"); r.fragile_on = v != nullptr && std::atoi(v) != 0; }
        // STRATA_FRAGILE_BRAKE (default on, =0 off): the per-request decode budget brake (see RouteResidentCfg)
        { const char* v = std::getenv("STRATA_FRAGILE_BRAKE"); r.brake_on = v == nullptr || std::atoi(v) != 0; }
        // SPEC-recheck-cheap change 1 (default on, =0 the whole-window exact successor of before): the exact successor makes row 0 only exact
        { const char* v = std::getenv("STRATA_RECHECK_ROW_ONLY"); r.recheck_row_only = v == nullptr || std::atoi(v) != 0; }
        // SPEC-recheck-gated: the gate (default on, needs the fragile re-check), its start P_HI and the audit cadence
        { const char* v = std::getenv("STRATA_RECHECK_GATE"); r.gate_on = r.fragile_on && (v == nullptr || std::atoi(v) != 0); }
        if (const char* v = std::getenv("STRATA_RECHECK_P_HI")) r.gs.p_hi = gate::clamp_p_hi((float) std::atof(v));
        if (const char* v = std::getenv("STRATA_RECHECK_AUDIT_EVERY")) r.gate_audit_every = std::max(0LL, std::atoll(v));
        // SPEC-recheck-gated step F: the shift cap (opt-in since 9 Nov, STRATA_SHIFT_CAP=1 with the gate; off = +inf everywhere), its multipliers.
        // Off by default: two frozen-state A/Bs on 8095 (8-9 Nov) had the cap off faster in every run (+3.5%, +3.7%): each refused move is an
        // exact pick and a read, and the re-check on flip already guards the rows the cap protects.
        { const char* v = std::getenv("STRATA_SHIFT_CAP"); r.cap_on = r.gate_on && v != nullptr && std::atoi(v) != 0; }
        // SPEC-recheck-gated step G: the cap multipliers and the prefetch count are the paired tuner's (persisted in the .gate file); the env
        // values are their start values only when no saved state exists (route_gate_read sets tune.set)
        if (const char* v = std::getenv("STRATA_SHIFT_CAP_UNC")) r.gs.tune.cap_unc = std::atof(v);
        if (const char* v = std::getenv("STRATA_SHIFT_CAP_NONE")) r.gs.tune.cap_none = std::atof(v);
        if (const char* v = std::getenv("STRATA_RECHECK_PREFETCH_MAX")) r.gs.tune.prefetch = std::max(0LL, std::min(64LL, std::atoll(v)));
        else if (r.gate_on) r.gs.tune.prefetch = 12;
        { const char* v = std::getenv("STRATA_TUNE_CAP"); r.tune_cap_on = r.gate_on && (v == nullptr || std::atoi(v) != 0); }
        { const char* v = std::getenv("STRATA_TUNE_PREFETCH"); r.tune_pf_on = r.gate_on && std::getenv("STRATA_RECHECK_PREFETCH_MAX") == nullptr && (v == nullptr || std::atoi(v) != 0); }
        // SPEC-recheck-gated step H2: the margin m (start 1.0; STRATA_FRAGILE_K_MULT sets the start value; STRATA_TUNE_K=0 fixes it)
        { const char* v = std::getenv("STRATA_TUNE_K"); r.tune_k_on = r.gate_on && (v == nullptr || std::atoi(v) != 0); }
        if (const char* v = std::getenv("STRATA_FRAGILE_K_MULT")) r.gs.tune.k_mult = std::min(1.5, std::max(0.6, std::atof(v)));
        if (const char* v = std::getenv("STRATA_SHIFT_CAP_CONF")) r.cap_mult.conf = (float) std::atof(v);
        // STRATA_FRAGILE_CTRL_EVERY=<n> (default 128, 0 off): every n-th eligible decode window is a fragile control window (see RouteResidentCfg)
        if (const char* v = std::getenv("STRATA_FRAGILE_CTRL_EVERY")) r.fr_ctrl_every = std::max(0LL, std::atoll(v));
        r.subfit_mode = strata::core::gate::mode_slot((int) strata::core::subfit_learn::apply_env(std::getenv("STRATA_SUBFIT_APPLY")));
        if (const char* v = std::getenv("STRATA_FRAGILE_K0")) {
            const float k0 = (float) std::atof(v);
            if (k0 > 0.0f) {
                r.fragile_k = k0;
                r.fragile_k_set = true;
                r.fragile_k_pinned = true;
            }
        }
        // STRATA_ROUTE_BUDGET_AUTO (default on, =0 off): one decode budget for all ranks, searched by the measured speed (see
        // RouteResidentCfg).  It needs the FRAGILE re-check (the quality guard); it replaces DYN for decode.
        // STRATA_ROUTE_BUDGET_AUTO_B0=<b> starts the search (0.1, or the saved standin-tune.txt)
        {
            const char* v = std::getenv("STRATA_ROUTE_BUDGET_AUTO");
            if (v == nullptr) v = "1";
            if (std::atoi(v) != 0) {
                if (!r.fragile_on) {
                    if (std::getenv("STRATA_ROUTE_BUDGET_AUTO") != nullptr)
                        std::fprintf(stderr, "strata: STRATA_ROUTE_BUDGET_AUTO=%s needs STRATA_FRAGILE_RECHECK=1; off\n", v);
                } else {
                    r.auto_on = true;
                    if (r.dyn_on) {
                        std::fprintf(stderr, "strata: STRATA_ROUTE_BUDGET_AUTO: STRATA_ROUTE_BUDGET_DYN is ignored (decode) and off\n");
                        r.dyn_on = false;
                    }
                    if (r.budget > 0.0f || r.budget_tail > 0.0f)
                        std::fprintf(stderr, "strata: STRATA_ROUTE_BUDGET_AUTO: STRATA_ROUTE_BUDGET / _TAIL are ignored for decode (prompt windows keep them)\n");
                }
            }
        }
        if (const char* v = std::getenv("STRATA_ROUTE_BUDGET_AUTO_B0")) {
            const float b0 = (float) std::atof(v);
            if (b0 > 0.0f) {
                r.auto_b0 = std::min(4.0f, std::max(0.02f, b0));
                r.auto_b0_env = true;
            }
        }
        r.auto_b = r.auto_b0;
        // STRATA_TUNE_MIN_EFFECT (0.03): the smallest speed gain a tuner's move needs (a fraction; ln(1 + it) is the paired test's delta)
        if (const char* v = std::getenv("STRATA_TUNE_MIN_EFFECT")) {
            const double me = std::atof(v);
            if (me > 0.0 && me < 1.0) r.auto_min_effect = me;
        }
        // STRATA_ROUTE_BIAS=<beta>: the CCE bias.  (v0.1.42 has the same idea as STRATA_ROUTE_PRIOR, route_prior.cu: to be merged into one)
        if (const char* v = std::getenv("STRATA_ROUTE_BIAS")) { const double b = std::atof(v); r.bias = b > 0.0 ? (float) std::log1p(b) : 0.0f; }
        return true;
    }();
    (void) parsed;
    return c;
}
inline bool g_lfuse_gate() { static const bool on = [] { const char* v = std::getenv("STRATA_LFUSE_GATE"); return v == nullptr || v[0] != '0'; }(); return on; }
inline bool g_lfuse_pair() { static const bool on = [] { const char* v = std::getenv("STRATA_LFUSE_PAIR"); return v == nullptr || v[0] != '0'; }(); return on; }
inline bool g_qdedup() { static const bool on = [] { const char* v = std::getenv("STRATA_VERIFY_QDEDUP"); return v != nullptr && std::atoi(v) != 0; }(); return on; }
// S26 STRATA_QFUSE=1: activation q8_1 images written by their producers (the GDN output norm) - the same bytes
// fork F4 (Eddoursul): 2-4 token dense projections read an interleaved copy of the q8_1 activations (bitwise the same
// outputs); STRATA_MMVQ_IL=0 keeps native_mmvq's multi-column kernels
inline bool g_mmvq_il() { static const bool on = [] { const char* v = std::getenv("STRATA_MMVQ_IL"); return v == nullptr || v[0] != '0'; }(); return on; }
// 143-amdk: STRATA_QFUSE_HC - only the hyper-connection read writes its consumer's q8_1 image (not the GDN recurrence): gfx12 default (=0 / 1 forces off / on)
inline bool g_qfuse_hc() {
#if defined(STRATA_USE_HIP)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QFUSE_HC");
        if (v != nullptr) return std::atoi(v) != 0;
        int dev = 0;
        cudaDeviceProp p;
        return cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
               strata::kernels::gfx_arch_is_gfx12(p.gcnArchName);
    }();
    return on;
#else
    return false;
#endif
}
// fork 34a35db + b063c13 (Eddoursul), STRATA_SIDE_MIXER=1 / =2 (opt-in): the mixer's work that reads only the layer's
// input on branches of the window's graph (bitwise the same outputs); 0 / unset = in line, and no branch stream is created
inline int g_side_mixer() { static const int m = [] { const char* v = std::getenv("STRATA_SIDE_MIXER"); return v ? std::max(0, std::min(2, std::atoi(v))) : 0; }(); return m; }
inline bool g_qfuse() { static const bool on = [] { const char* v = std::getenv("STRATA_QFUSE"); return v != nullptr && std::atoi(v) != 0; }(); return on; }
#define VDBG(...) do { if (g_dbg) { std::fprintf(stderr, "verify dbg: " __VA_ARGS__); std::fflush(stderr); } } while (0)

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

// --loop-adapter (E8, C6): the element counts of the pass-1 record, the one place they are computed.  The record is one table set per core
// layer, not per visit: pass 1 writes a core layer's slice and every later pass reads it, so `core` is the number of core layers (the
// loop's core_len) and `rows` the window's row count.  orig: [core][rows][10] int32 router picks; sub: [core][rows] u16 substitute bits;
// cnt: the 8 loop counters; keeps (types 4, 6, 7): rec [core][rows][10][n_embd] fp16 real outputs, reuse [core][rows][10] int32 (the pass-1
// rank a later pass reuses, or -1), enc [rows][10] int32 (the encoder's scratch).  Without keeps those three are 0.
struct LoopRecordSizes {
    uint64_t orig = 0, sub = 0, cnt = 0, rec = 0, reuse = 0, enc = 0;
};
static LoopRecordSizes loop_record_sizes(uint64_t core, uint64_t rows, uint64_t k, uint64_t n_embd, bool keeps) {
    LoopRecordSizes s;
    s.orig = core * rows * k;
    s.sub = core * rows;
    s.cnt = 8;
    if (keeps) {
        s.rec = core * rows * k * n_embd;
        s.reuse = core * rows * k;
        s.enc = rows * k;
    }
    return s;
}

// #649 (HIP, opt-in A/Bs for the gfx1030 verify timeouts; CUDA never reads them)
//   STRATA_VERIFY_COHERENT=1  the handshake words and rows in explicitly coherent (fine-grained) host memory
//   STRATA_DOORBELL_STORE=1   the GPU stores each step's ring instead of read-modify-writing it over PCIe
bool env_on(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] != 0 && e[0] != '0';
}
#if defined(STRATA_USE_HIP)
const bool g_coherent = env_on("STRATA_VERIFY_COHERENT");
const bool g_doorbell_store = env_on("STRATA_DOORBELL_STORE");
#endif
const bool g_trace = env_on("STRATA_VERIFY_TRACE");
const bool g_no_multi_gr = env_on("STRATA_NO_MULTI_GR");   // #783 PR-g: per-token GR reads/writes and generic-T kernels again
const bool g_no_batch_kv = env_on("STRATA_NO_BATCH_KV_STEP");   // #783 PR-d: per-token K/V and indexer appends again
// debug switches (off by default), each turns one DEC_BATCH sub-path off alone so a window bug can be bisected:
const bool g_no_qb = env_on("STRATA_NO_QB");                       // per-row QSA projections, norm-rope and indexer queries again
const bool g_no_qb_idxk = env_on("STRATA_NO_QB_IDXK");             // inside the qb block: per-row indexer key projection
const bool g_no_qb_idxq = env_on("STRATA_NO_QB_IDXQ");             // inside the qb block: per-row indexer query projection + norm-rope
const bool g_no_qb_q = env_on("STRATA_NO_QB_Q");                   // inside the qb block: per-row attention query split, norm-rope, rotation
const bool g_dbg_sums = env_on("STRATA_DBG_SUMS");                      // debug: per-window, per-layer, per-row checksums of the mixer and MoE outputs to STRATA_DBG_SUMS_FILE
const int g_verify_host_sync = [] { const char* v = std::getenv("STRATA_VERIFY_HOST_SYNC"); return v ? std::atoi(v) : 0; }();   // diagnostic: 1 = wait for all GPU work before a window's host inputs are overwritten; 2 = only count how often the stream is still busy there
// STRATA_VERIFY_HOST_SYNC=2: at each place that stages a window's host inputs, is the window stream still busy with earlier work?
static void host_stage_probe(cudaStream_t s, int site) {
    static unsigned long long calls[3] = {0, 0, 0}, busy[3] = {0, 0, 0};
    if (site < 0 || site > 2) return;
    ++calls[site];
    if (cudaStreamQuery(s) == cudaErrorNotReady) ++busy[site];
    cudaGetLastError();
    if (calls[site] % 100 == 0)
        std::fprintf(stderr, "strata verify: host-stage probe, site %s: stream still busy %llu of %llu stagings\n",
                     site == 0 ? "run" : site == 1 ? "prelaunch" : "pl_stage", busy[site], calls[site]);
}
const bool g_always_publish = env_on("STRATA_ALWAYS_PUBLISH");        // debug: publish the window's expert input to the host workers whatever the device residency table says
const bool g_no_qb_gate = env_on("STRATA_NO_QB_GATE");              // inside the qb block: per-row attention gate apply
const bool g_no_qb_k = env_on("STRATA_NO_QB_K");                   // inside the qb block: per-row key norm-rope
const bool g_no_combine_multi = env_on("STRATA_NO_COMBINE_MULTI"); // per-row expert combine again
const bool g_no_batch_router = env_on("STRATA_NO_BATCH_ROUTER");   // debug: per-row router (moe_route) for non-512x10 window routing
const bool g_no_copy_rows = env_on("STRATA_NO_COPY_ROWS");         // whole-window copy of the CPU rows again
// STRATA_BATCH_SELF_COMMIT=1 (opt-in): a batch window whose rows are each another slot's one token keeps them itself,
// as a one-token window does (record_window): the GDN conv histories and states advance inside the window graph, and
// no commit graph runs after it.  Such a window's commit is unconditional (each slot keeps its one row), and the rest
// of the commit graph only repeats what the window wrote: the indexer tails are put back and appended again from the
// same rows, the PLE histories are put back to the window's own snapshot.
const bool g_batch_self_commit = env_on("STRATA_BATCH_SELF_COMMIT");
// STRATA_QSA_SLOTS=1 (opt-in): in a batch window, a QSA layer's block scores, top-k and attention run as one launch
// each over the window's rows (up to 8 per launch, each row reading its own slot's indexer keys and K/V) instead of
// one call per row; every row is computed by the same kernel with the same arithmetic as its own call.  Not with a
// streamed KV cache (a row's block resolve could evict the blocks an earlier row of the same slot selected).
const bool g_qsa_slots = env_on("STRATA_QSA_SLOTS");

// every row of a batch window is another slot's (no slot has proposal rows)
bool one_row_per_slot(const int* rows, int S) {
    for (int i = 0; i < S; ++i)
        for (int j = i + 1; j < S; ++j)
            if (rows[i] == rows[j]) return false;
    return S >= 1;
}
bool batch_self_commits(const int* rows, int S) { return g_batch_self_commit && one_row_per_slot(rows, S); }

// STRATA_DRAFT_TRACE=<file> (measurement only, off by default): for every single-GPU, single-sequence verify window, its rows' tokens, the
// model's picks and the residual after each layer of STRATA_DRAFT_TRACE_LAYERS (default 5,15,25,35,45: the layers the DFlash 2 drafter
// for this model reads, incoai/Qwen3.8-Flash-Next-DFlash2), averaged over the hyper-connection streams as that drafter was trained.
// tools/drafter/dflash_offline.py replays the drafter on it.  The capture is a device copy per traced layer inside the window graph;
// the host writes the window once it has finished.  File: u32 "DFT1", u32 L, u32 n_embd, u32 hc, i32 layer[L]; then per window
// i64 pos0 | i32 T | i32 tokens[T] | i32 picks[T] | u16 bf16 [T][L][n_embd].  Later windows rewrite a position its rejected drafts held.
struct DraftTrace {
    std::mutex mu;
    FILE* f = nullptr;
    bool header = false;
    std::vector<int> layers;
};
DraftTrace& draft_trace() {
    static DraftTrace d;   // (a mutex: filled in place, once)
    static const bool opened = [] {
        const char* p = std::getenv("STRATA_DRAFT_TRACE");
        if (p == nullptr || *p == 0) return false;
        const char* lv = std::getenv("STRATA_DRAFT_TRACE_LAYERS");
        std::string ls = lv != nullptr && *lv != 0 ? lv : "5,15,25,35,45";
        for (size_t i = 0; i < ls.size();) {
            const size_t j = ls.find(',', i);
            d.layers.push_back(std::atoi(ls.substr(i, j == std::string::npos ? std::string::npos : j - i).c_str()));
            i = j == std::string::npos ? ls.size() : j + 1;
        }
        d.f = std::fopen(p, "wb");
        if (d.f == nullptr) std::fprintf(stderr, "strata: STRATA_DRAFT_TRACE: cannot open %s\n", p);
        else std::fprintf(stderr, "strata: STRATA_DRAFT_TRACE=%s (measurement: the residual after layers %s of every verify window)\n", p, ls.c_str());
        return d.f != nullptr;
    }();
    (void) opened;
    return d;
}
bool draft_trace_on() { return draft_trace().f != nullptr; }
int draft_trace_slot(int64_t l) {
    const std::vector<int>& ls = draft_trace().layers;
    for (size_t i = 0; i < ls.size(); ++i)
        if (ls[i] == l) return (int) i;
    return -1;
}

// The shared expert runs on its own stream, forked off and joined back per layer (`sh_fork` in record_window).  The
// overlap pays off on CUDA, where it was added (cfd3b72).  On HIP a cross-stream event dependency costs more than the
// shared expert takes to run, so there the fork starts off: same binary, same 48,067-token prompt, three runs each on a
// Radeon AI PRO R9700 (gfx1201, ROCm 6.4.3), the fork off decodes at 62.9 t/s against 43.4 t/s with it on.  The
// profiler turns the fork off to time the stages, so a profiled run never showed that.  #816 reports the same fall on a
// gfx1030 (RX 6800, Windows, 42.5 -> 56.4 t/s).  STRATA_SH_STREAM overrides either default: `=1` forks, `=0` does not.
// Strix Halo (gfx1151, unified memory) is the exception: the fork pays there (+1.8% UD-IQ4_XS, +6.7% UD-Q4_K_XL decode
// at 8K, ids identical), so the gfx1151 arch table sets STRATA_SH_STREAM=1.  Read on first use, after that table ran.
bool sh_stream_on() {
    static const bool on = [] {
        if (const char* v = std::getenv("STRATA_SH_STREAM")) return v[0] != '0';
#if defined(STRATA_USE_HIP)
        return false;
#else
        return true;
#endif
    }();
    return on;
}

// A one-token window always keeps its token, so its graph advances the sequence state itself (the GDN conv history
// and recurrence state) and Verifier::commit launches no commit graph after it (eddoursul's fork, F7).  CUDA only:
// HIP keeps the commit graph after every window (STRATA_ONE_TOKEN_COMMIT=0 does too).
// The head's hyper-connection read for the window's tokens in one launch set (CUDA; HIP keeps gr_read per token;
// STRATA_HEAD_MIX_MULTI=0 does too): bitwise the same sums.
bool head_mix_multi_enabled() {
#if defined(STRATA_USE_HIP)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HEAD_MIX_MULTI");   // HIP: opt-in (=1)
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HEAD_MIX_MULTI");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
#endif
}

// 143-amdk: the wait for a host flag folded into the copy that follows it (wait_copy_i32_from_mapped,
// copy_rows_from_mapped_after): same reads, same values, one kernel node fewer each.  A dependent kernel costs ~2.4 us in a
// gfx1201 graph whatever it does; measured on gfx12 only, so it is on there by default.  STRATA_FUSE_WAIT=0 / 1 forces it
// off / on (HIP builds; a CUDA build never fuses).
// the Turing series (STRATA_SM75_PERF=1, sm75_series.hpp) defaults of the CUDA build's switches below, read per device
bool device_is_sm75() {
#if defined(STRATA_USE_HIP)
    return false;
#else
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = ok && strata::sm75_default(maj, mnr) ? 2 : 1;   // a Turing card with STRATA_SM75_PERF=1
    }
    return per_dev[dev] == 2;
#endif
}

bool fuse_wait_on() {
#if defined(STRATA_USE_HIP)
    static const int env = [] {
        const char* v = std::getenv("STRATA_FUSE_WAIT");
        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp p;
        per_dev[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#else
    // CUDA: STRATA_FUSE_WAIT=1 folds both waits (the plan's and the CPU rows'), =2 only the plan's, =0 neither.  Turing
    // default 2 (RTX 2080 Ti, Flash-Next Q2_0, two runs each: +0.6..+1.4 % decode); the rows' version makes every row
    // block of the copy poll the flag over PCIe and was -1.5 % there, so it stays opt-in.
    static const int env = [] { const char* v = std::getenv("STRATA_FUSE_WAIT"); return v != nullptr ? std::atoi(v) : -1; }();
    if (env >= 0) return env == 1 || env == 2;
    return device_is_sm75();
#endif
}
// 143-amdk's rows version of the folded wait (copy_rows_from_mapped_after): HIP with fuse_wait_on, CUDA STRATA_FUSE_WAIT=1
bool fuse_rows_on() {
#if defined(STRATA_USE_HIP)
    return fuse_wait_on();
#else
    static const bool on = [] { const char* v = std::getenv("STRATA_FUSE_WAIT"); return v != nullptr && std::atoi(v) == 1; }();
    return on;
#endif
}

// 143-amdk: STRATA_FUSE_CONVAB=1 - the GDN conv and the a/b projections in one launch.  Opt-in: measured -0.3% on gfx1201 (the a/b dot chain is the longer one).
bool fuse_convab_on() {
#if defined(STRATA_USE_HIP)
    static const bool on = [] { const char* v = std::getenv("STRATA_FUSE_CONVAB"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
#else
    return false;
#endif
}

// 143-amdk: STRATA_FUSE_HITS - moe_hit_add folded into the combine (gfx12 default; =0 / 1 forces off / on)
bool fuse_hits_on() {
#if defined(STRATA_USE_HIP)
    static const int env = [] { const char* v = std::getenv("STRATA_FUSE_HITS"); return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp p;
        per_dev[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#else
    return false;
#endif
}

bool one_token_self_commit() {
#if defined(STRATA_USE_HIP)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ONE_TOKEN_COMMIT");   // HIP: opt-in (=1)
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ONE_TOKEN_COMMIT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
#endif
}

bool mapped(size_t bytes, void** h, void** d) {
#if defined(STRATA_USE_HIP)
    if (g_coherent) {
        if (hipHostMalloc(h, bytes, hipHostMallocMapped | hipHostMallocCoherent |
                                        (peer_portable() ? hipHostMallocPortable : 0)) != hipSuccess)
            return false;
        std::memset(*h, 0, bytes);
        return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
    }
#endif
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped | (peer_portable() ? cudaHostAllocPortable : 0)) != cudaSuccess) return false;   // multi-GPU: portable only with a peer - the peer card writes its rows into them
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

strata::kernels::QsaShapes shapes_of(const ModelGeometry& g) { return qsa_shapes(g); }

const WeightRef* need(const LayerView& v, const char* suffix, std::string& err) {
    const WeightRef* r = v.get(suffix);
    if (r == nullptr && err.empty()) err = v.name(suffix) + " is missing";
    return r;
}

bool native_of(const WeightRef* w, const std::string& name, std::string& err) {
    if (w == nullptr) return false;
    if (w->native_data == nullptr) {
        err = "verify: " + name + " is not served natively (run with --native)";
        return false;
    }
    return true;
}

}  // namespace

namespace {
std::atomic<const Verifier*> g_diag_verifier{nullptr};
void diag_active_verifier(std::FILE* f) {
    if (const Verifier* v = g_diag_verifier.load()) v->diag(f);
}
// #267: every live verifier (a layer split has one per stage), for the release before the engine ends
constexpr int kLiveMax = 16;
std::atomic<Verifier*> g_live[kLiveMax];
void release_live_verifiers(std::FILE* f) {
    for (auto& slot : g_live)
        if (Verifier* v = slot.load()) {
            const Clock::time_point t0 = Clock::now();
            const bool done = v->release_gpu_waits(5000);
            if (f != nullptr)
                std::fprintf(f, "strata: released the verify window's GPU waits (#267): the GPU %s\n",
                             done ? ("finished in " + std::to_string((long long) ms_since(t0)) + " ms").c_str()
                                  : "did not finish within 5 s");
        }
    if (f != nullptr) std::fflush(f);
}
// #649: the host side of STRATA_VERIFY_TRACE - a ring of the last kTraceN handshake events of every verifier
struct TraceEv {
    int64_t t_ns;
    const void* who;
    int64_t window, step, layer, aux;
    uint32_t seq, flag, a, b;
    const char* what;
};
constexpr uint64_t kTraceN = 4096;
TraceEv g_trace_ring[kTraceN];
std::atomic<uint64_t> g_trace_next{0};
int64_t trace_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}
std::string released_note(bool drained) {
    return drained ? "; its GPU waits were released and the GPU finished (#267)"
                   : "; its GPU waits were released but the GPU did not finish within 5 s (#267)";
}
// #267 test hook: STRATA_TEST_VERIFY_STALL=N withholds the last layer's flag in the N-th window (1-based), so the
// GPU spins on a flag nobody raises - the bounded window wait and the release are then what ends it.  Unset: never.
const int64_t g_test_stall = [] {
    const char* e = std::getenv("STRATA_TEST_VERIFY_STALL");
    return e != nullptr ? (int64_t) std::atoll(e) : (int64_t) 0;
}();
// The overlapped split's hand-off wait on the GPU is bounded: STRATA_SPLIT_WAIT_MS (default 30000, 0 = no bound).
// The host's own per-layer wait (20 s, #267) normally ends a stalled window first; this bound is the backstop for
// a host that is gone (a killed process must not leave a kernel spinning on its card).
const unsigned long long g_split_wait_ns = [] {
    const char* e = std::getenv("STRATA_SPLIT_WAIT_MS");
    return (unsigned long long) (e != nullptr ? std::atoll(e) : 30000) * 1000000ull;
}();
// test hook: STRATA_TEST_HANDOFF_DROP=N - the writing stage's N-th window (1-based) leaves its hand-off flag down, as
// if the publish were lost; the reading stage's bounded wait (or the host's) must then end the window cleanly.
const int64_t g_test_drop = [] {
    const char* e = std::getenv("STRATA_TEST_HANDOFF_DROP");
    return e != nullptr ? (int64_t) std::atoll(e) : (int64_t) 0;
}();
}  // namespace

bool Verifier::release_gpu_waits(int timeout_ms) {
    released_.store(true);
    trace_ev("RELEASE", -1, -1, timeout_ms);
    // the words the spin kernels read (wait_flag_ge, wait_flag_ge_or) are mapped host memory, so a store here
    // reaches them with no API call; UINT32_MAX is past every ring.  (E-6's skip words are device memory, but
    // wait_flag_ge_or also returns on its flag.)  A host function raising flag B later only raises.
    for (uint32_t* p : {h_flag_, h_flagA_, h_flagB_, hflag_in_h_})   // + an overlapped split's hand-off wait
        if (p != nullptr) *(volatile uint32_t*) p = UINT32_MAX;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    _mm_sfence();
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    for (cudaStream_t s : {cs_, copy_}) {
        if (s == nullptr) continue;
        while (cudaStreamQuery(s) == cudaErrorNotReady) {
            if (ms_since(t0) > timeout_ms) {
                trace_ev("RELEASE-NOT-DRAINED", -1, -1, (int64_t) ms_since(t0));
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    trace_ev("RELEASE-DRAINED", -1, -1, (int64_t) ms_since(t0));   // aux: ms the GPU took to finish once released
    return true;
}

void Verifier::trace_ev(const char* what, int64_t step, int64_t layer, int64_t aux) const {
    if (!g_trace) return;
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    TraceEv& e = g_trace_ring[g_trace_next.fetch_add(1) % kTraceN];
    e = {trace_now_ns(), this, windows, step, layer, aux, rd(h_seq_), rd(h_flag_), rd(h_flagA_), rd(h_flagB_), what};
}

void Verifier::trace_dump(std::FILE* f) const {
    if (!g_trace || f == nullptr) return;
    static const char* names[kProfPer] = {"pre", "hc-read0", "qkv gemv", "conv", "ab", "z", "rec", "kv-idx",
                                          "k/v rope", "kv append", "q", "scores+topk", "kv-resolve", "attention",
                                          "gate", "", "out-proj", "router+ring", "shared", "waitA", "VRAM hits", "waitB",
                                          "PCIe grp", "waitCPU", "combine", "", "head", "", "", "", "", "", ""};
    const uint64_t end = g_trace_next.load();
    const uint64_t n = end < 160 ? end : 160;
    std::fprintf(f, "strata verify trace (#649): the last %llu handshake events (host clock, us before the last; "
                    "words: seq = GPU rang, flag = CPU served, A = plan, B = copies)\n", (unsigned long long) n);
    const int64_t t_last = n ? g_trace_ring[(end - 1) % kTraceN].t_ns : 0;
    for (uint64_t i = end - n; i < end; ++i) {
        const TraceEv& e = g_trace_ring[i % kTraceN];
        if (e.what == nullptr) continue;
        std::fprintf(f, "  %10.1f %-20s v%p window %lld step %lld layer %lld aux %lld | seq %u flag %u A %u B %u\n",
                     (double) (t_last - e.t_ns) / 1000.0, e.what, e.who, (long long) e.window, (long long) e.step,
                     (long long) e.layer, (long long) e.aux, e.seq, e.flag, e.a, e.b);
    }
    if (trace_h_ == nullptr || g_ == nullptr) return;
    // the breadcrumbs: every stamp point the GPU passed in this window (ns of the GPU clock after the window's first)
    unsigned long long t0 = ~0ull;
    for (size_t i = 0; i < trace_n_; ++i) {
        const unsigned long long t = *(const volatile unsigned long long*) (trace_h_ + i);
        if (t != 0 && t < t0) t0 = t;
    }
    if (t0 == ~0ull) {
        std::fprintf(f, "strata verify trace: no GPU breadcrumb in this window (the GPU never started it)\n");
        return;
    }
    int64_t last_l = -1;
    for (int64_t l = 0; l <= g_->n_layers; ++l)
        for (int i = 0; i < kProfPer; ++i)
            for (int grp = 0; grp < 2; ++grp)
                if (trace_h_[(size_t) ((l * kProfPer + i) * 2 + grp)] != 0) last_l = l;
    std::fprintf(f, "strata verify trace: GPU breadcrumbs (us after the window's first), the GPU got as far as layer "
                    "%lld:\n", (long long) last_l);
    for (int64_t l = std::max<int64_t>(0, last_l - 2); l <= std::min<int64_t>(g_->n_layers, last_l + 1); ++l)
        for (int grp = 0; grp < 2; ++grp) {
            std::string line;
            char b[64];
            for (int i = 0; i < kProfPer; ++i) {
                const unsigned long long t = trace_h_[(size_t) ((l * kProfPer + i) * 2 + grp)];
                if (t == 0) continue;
                std::snprintf(b, sizeof b, " %s(%d)=%.1f", names[i], i, (double) (t - t0) / 1000.0);
                line += b;
            }
            if (!line.empty())
                std::fprintf(f, "  layer %lld group %d:%s\n", (long long) l, grp, line.c_str());
        }
    std::fflush(f);
}

void Verifier::diag(std::FILE* f) const {
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    // #251: outside a verify stage these are the LAST window's numbers (it finished), not the stalled work's
    const char* where = progress().where.load();
    const bool current = where != nullptr && std::strncmp(where, "verify window", 13) == 0;
    std::fprintf(f, "  verify window%s: %d tokens at position %lld, host at layer step %u; the GPU rang %u; flags: "
                    "served %u, plan (A) %u, copies (B) %u\n", current ? "" : " (last window, not the current stage)",
                 last_t_, (long long) last_pos0_, cur_layer_ + 1, rd(h_seq_), rd(h_flag_), rd(h_flagA_), rd(h_flagB_));
    trace_dump(f);   // #649: STRATA_VERIFY_TRACE=1 only
}


// STRATA_DECODE_STAGE_TIMERS: the event pool of one window graph (its capture's events, created before the capture)
void Verifier::stage_prepare(int key, int64_t n_layers) {
    StageChain& c = stage_chains_[key];
    for (cudaEvent_t e : c.owned) cudaEventDestroy(e);
    c.owned.clear();
    c.used = 0;
    c.marks.clear();
    c.shared.clear();
    // (a looped window runs up to n_layers * T steps: the core's layers once per pass; without the adapter T is 1)
    const size_t passes = strata::kernels::loop_adapter().loaded() ? (size_t) strata::kernels::loop_adapter().num_passes : 1;
    const size_t need = (size_t) n_layers * passes * 2 * kStagePerLayer + 8;   // two token groups at most, plus the window's ends
    c.owned.reserve(need);
    for (size_t i = 0; i < need; ++i) {
        cudaEvent_t e = nullptr;
        if (cudaEventCreateWithFlags(&e, cudaEventDefault) != cudaSuccess) {   // timing on: cudaEventElapsedTime reads it
            (void) cudaGetLastError();
            break;
        }
        c.owned.push_back(e);
    }
}

// The next pooled event, recorded on `s` while it is captured as an external event-record node: the graph node records
// the event each time the graph replays (a plain capture-time record would leave no timing at replay).
cudaEvent_t Verifier::stage_event(cudaStream_t s, std::string& err) {
    StageChain& c = *stage_cur_;
    if (c.used >= c.owned.size()) {
        err = "verify: the decode stage timers ran out of events";
        return nullptr;
    }
#if defined(cudaEventRecordExternal)
    cudaEvent_t e = c.owned[c.used++];
    if (cudaEventRecordWithFlags(e, s, cudaEventRecordExternal) != cudaSuccess) {
        err = "verify: a decode stage timer could not be recorded in the window graph";
        return nullptr;
    }
    return e;
#else
    (void) s;
    err = "verify: STRATA_DECODE_STAGE_TIMERS needs cudaEventRecordExternal (CUDA 12.3 or newer)";
    return nullptr;
#endif
}

bool Verifier::stage_mark(cudaStream_t s, int stage, std::string& err) {
    if (stage_cur_ == nullptr) return true;
    cudaEvent_t e = stage_event(s, err);
    if (e == nullptr) return false;
    stage_cur_->marks.push_back({e, stage | (stage_later_ ? kStLater : 0)});
    return true;
}

// After a window's sync: the time of each interval of the chain, charged to the stage that ends it
void Verifier::stage_harvest(int key) {
    auto it = stage_chains_.find(key);
    if (it == stage_chains_.end()) return;
    const StageChain& c = it->second;
    for (size_t k = 1; k < c.marks.size(); ++k) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, c.marks[k - 1].ev, c.marks[k].ev) == cudaSuccess) {
            const int st = c.marks[k].stage;
            if ((st & kStLater) != 0) stage_ms2_[st & ~kStLater] += (double) ms;
            else stage_ms_[st] += (double) ms;
        } else
            (void) cudaGetLastError();
    }
    for (const auto& p : c.shared) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, p.first, p.second) == cudaSuccess) stage_shared_ms_ += (double) ms;
        else (void) cudaGetLastError();
    }
    if (++stage_windows_ % 200 == 0 && g_stage_timers()) stage_report();
}

void Verifier::stage_report() const {
    if (stage_windows_ == 0 || !g_stage_timers()) return;   // (STRATA_LA_TIMING alone: the per-request line, la_cost, carries it)
    const double w = (double) stage_windows_;
    if (!strata::kernels::loop_adapter().loaded()) {   // loop off: the line as it has always been
        std::fprintf(stderr,
                     "strata decode stages (ms/window over %lld windows): plan-wait %.3f, vram-experts %.3f, pcie-wait %.3f, "
                     "pcie-experts %.3f, cpu-wait %.3f, rows+combine %.3f, hc-write %.3f, hc-read %.3f, attn %.3f, gdn %.3f, "
                     "ffn-read %.3f, router %.3f, doorbell %.3f, shared %.3f, other %.3f; shared stream %.3f (forked, overlaps, "
                     "not in the sum)\n",
                     (long long) stage_windows_, stage_ms_[kStPlan] / w, stage_ms_[kStVram] / w, stage_ms_[kStPcieWait] / w,
                     stage_ms_[kStPcieExp] / w, stage_ms_[kStCpuWait] / w, stage_ms_[kStRows] / w, stage_ms_[kStHcWrite] / w,
                     stage_ms_[kStHc] / w, stage_ms_[kStAttn] / w, stage_ms_[kStGdn] / w, stage_ms_[kStFfn] / w,
                     stage_ms_[kStRouter] / w, stage_ms_[kStDoor] / w, stage_ms_[kStShared] / w, stage_ms_[kStOther] / w,
                     stage_shared_ms_ / w);
        return;
    }
    // --loop-adapter: the first pass and the later passes, the same stages each (the shared stream is not split)
    std::fprintf(stderr,
                 "strata decode stages pass1 (ms/window over %lld windows): plan-wait %.3f, vram-experts %.3f, pcie-wait %.3f, "
                 "pcie-experts %.3f, cpu-wait %.3f, rows+combine %.3f, hc-write %.3f, hc-read %.3f, attn %.3f, gdn %.3f, "
                 "ffn-read %.3f, router %.3f, doorbell %.3f, shared %.3f, other %.3f; shared stream %.3f (forked, overlaps, "
                 "not in the sum)\n",
                 (long long) stage_windows_, stage_ms_[kStPlan] / w, stage_ms_[kStVram] / w, stage_ms_[kStPcieWait] / w,
                 stage_ms_[kStPcieExp] / w, stage_ms_[kStCpuWait] / w, stage_ms_[kStRows] / w, stage_ms_[kStHcWrite] / w,
                 stage_ms_[kStHc] / w, stage_ms_[kStAttn] / w, stage_ms_[kStGdn] / w, stage_ms_[kStFfn] / w,
                 stage_ms_[kStRouter] / w, stage_ms_[kStDoor] / w, stage_ms_[kStShared] / w, stage_ms_[kStOther] / w,
                 stage_shared_ms_ / w);
    std::fprintf(stderr,
                 "strata decode stages pass2+ (ms/window over %lld windows): plan-wait %.3f, vram-experts %.3f, pcie-wait %.3f, "
                 "pcie-experts %.3f, cpu-wait %.3f, rows+combine %.3f, hc-write %.3f, hc-read %.3f, attn %.3f, gdn %.3f, "
                 "ffn-read %.3f, router %.3f, doorbell %.3f, shared %.3f, other %.3f\n",
                 (long long) stage_windows_, stage_ms2_[kStPlan] / w, stage_ms2_[kStVram] / w, stage_ms2_[kStPcieWait] / w,
                 stage_ms2_[kStPcieExp] / w, stage_ms2_[kStCpuWait] / w, stage_ms2_[kStRows] / w, stage_ms2_[kStHcWrite] / w,
                 stage_ms2_[kStHc] / w, stage_ms2_[kStAttn] / w, stage_ms2_[kStGdn] / w, stage_ms2_[kStFfn] / w,
                 stage_ms2_[kStRouter] / w, stage_ms2_[kStDoor] / w, stage_ms2_[kStShared] / w, stage_ms2_[kStOther] / w);
    // the later-pass counters (device, read here): calls = steps x groups of pass > 0; planned = those the device planned; skipped = the
    // ones it found all resident (no host wait); reused_miss = reused real picks whose id was not resident at plan time (the H1 count)
    if (lp_cnt_ != nullptr) {
        unsigned long long h[8] = {};
        const OnDevice on(device_);
        if (cudaDeviceSynchronize() == cudaSuccess && cudaMemcpy(h, lp_cnt_, sizeof h, cudaMemcpyDeviceToHost) == cudaSuccess) {
            std::fprintf(stderr,
                         "strata loop later passes (GPU %d, %lld windows): plan calls %llu (steps x groups), skipped on the device (all "
                         "resident, no host wait) %llu, reused picks not resident at plan time %llu, host CPU jobs in %lld steps\n",
                         device_, (long long) stage_windows_, h[4], h[5], h[6], (long long) lp_host_jobs_);
        } else {
            (void) cudaGetLastError();
        }
    }
}

// --loop-adapter (loop types 1-4): each verifier's pass-1 counters ([0] pass-1 stand-in picks, [1] later-pass picks of those experts, [2]
// later-pass picks), printed at process exit like the route-resident block.  Read once there: no host round trip during a window.
static std::vector<std::pair<int, unsigned long long*>> g_lp_cnt_blocks;   // (device, counters) of each verifier that allocated them
static void loop_pick_print(const std::pair<int, unsigned long long*>& b) {
    {
        unsigned long long h[8] = {};
        if (cudaSetDevice(b.first) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess ||
            cudaMemcpy(h, b.second, sizeof h, cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        std::fprintf(stderr, "strata loop: type %d (GPU %d): pass-1 picks served by a stand-in %llu; later-pass picks of those experts %llu "
                             "(%.2f per such pick); later-pass picks %llu; reused real picks (type 4) %llu\n",
                     strata::kernels::loop_type(), b.first, h[0], h[1], h[0] ? (double) h[1] / (double) h[0] : 0.0, h[2], h[3]);
    }
}
static void loop_pick_report() {   // (only counters whose verifier is still alive at exit; a destroyed verifier printed its own)
    for (const auto& b : g_lp_cnt_blocks) loop_pick_print(b);
}
static void loop_pick_register(int dev, unsigned long long* counters) {
    if (g_lp_cnt_blocks.empty()) std::atexit(loop_pick_report);
    g_lp_cnt_blocks.emplace_back(dev, counters);
}
// STRATA_LOOP_SUBERR (opt-in, read once; measurement only): the stand-in error of the reused real picks, per core step (verify.hpp lp_sube_).
static bool loop_suberr_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_LOOP_SUBERR");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}
struct LoopSubErrBlock {
    int dev;
    double* sums;   // [steps][3]: sum (w (stand-in - real))^2, sum (w real)^2, count.  steps = passes x per: pass p (1-based) at steps (p-1)*per ..
    int steps;
    int per;        // core layers per pass (the steps of one extra pass); 0: no per-pass lines
};
static std::vector<LoopSubErrBlock> g_lp_sub_blocks;
static void loop_suberr_print(const LoopSubErrBlock& b) {
    std::vector<double> h((size_t) b.steps * 3, 0.0);
    if (cudaSetDevice(b.dev) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess ||
        cudaMemcpy(h.data(), b.sums, h.size() * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    double all_d = 0.0, all_r = 0.0, all_n = 0.0;
    for (int i = 0; i < b.steps; ++i) {
        const double sd = h[(size_t) i * 3], sr = h[(size_t) i * 3 + 1], cnt = h[(size_t) i * 3 + 2];
        std::fprintf(stderr, "strata loop suberr: step %d rel_err %.6g n %.0f\n", i, sr > 0.0 ? std::sqrt(sd / sr) : NAN, cnt);
        all_d += sd;
        all_r += sr;
        all_n += cnt;
    }
    // per later pass (depth measurement, passes 3 and up included): the same error summed over that pass's core layers
    if (b.per > 0 && b.steps > b.per) {
        for (int p = 0; p * b.per < b.steps; ++p) {
            double pd = 0.0, pr = 0.0, pn = 0.0;
            for (int i = p * b.per; i < (p + 1) * b.per && i < b.steps; ++i) {
                pd += h[(size_t) i * 3];
                pr += h[(size_t) i * 3 + 1];
                pn += h[(size_t) i * 3 + 2];
            }
            std::fprintf(stderr, "strata loop suberr: extra pass %d rel_err %.6g n %.0f\n", p + 1, pr > 0.0 ? std::sqrt(pd / pr) : NAN, pn);
        }
    }
    std::fprintf(stderr, "strata loop suberr: all rel_err %.6g n %.0f\n", all_r > 0.0 ? std::sqrt(all_d / all_r) : NAN, all_n);
}
static void loop_suberr_report() {   // (only blocks whose verifier is still alive at exit; a destroyed verifier printed its own)
    for (const auto& b : g_lp_sub_blocks) loop_suberr_print(b);
}
static void loop_suberr_register(int dev, double* sums, int steps, int per) {
    if (g_lp_sub_blocks.empty()) std::atexit(loop_suberr_report);
    g_lp_sub_blocks.push_back({dev, sums, steps, per});
}
// STRATA_LOOP_SKIP (read once): how big a later pass's change is, per decode window (verify.hpp lp_skip_).  off (the default); measure
// (the signals, no decision); on (the window-level rule is learned live and each window's decision is logged; nothing is skipped yet);
// token (the same rule per row of a window).  Any other value prints one line and is off.
enum class SkipMode { kOff, kMeasure, kOn, kToken };
// STRATA_LOOP_MORE (read once): the second button of the per-window pass choice.  on: a pass beyond the second runs only while the window is
// still unconfident after the pass before it.  The window is CONFIDENT when every draft row classifies Confident under the re-check gate's P_HI
// (recheck_gate.hpp classify: drafter probability >= P_HI; the live value when the gate is on, else the static 0.9 or STRATA_RECHECK_P_HI), and the
// rule is armed at cut j only when shadow windows have shown that the confident windows' stop after pass j emits what the full window emits in at
// least 1 - STRATA_LOOP_SKIP_RISK of the cases (held-out checked).  off (the default): every window runs the loaded pass count.  --loop-auto turns it on
// (generate.cpp) unless the variable is set.  STRATA_LOOP_SKIP=on is the other button (the same rule at cut 0: stop after one pass); the two
// are independent and one shadow window measures both.  The old change-between-passes signal is still measured (STRATA_LOOP_SKIP=measure's
// lines), so MORE alone switches that measurement on too (loop_skip_mode returns kMeasure then).
static bool loop_more_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_LOOP_MORE");
        if (v == nullptr || std::strcmp(v, "off") == 0 || std::strcmp(v, "0") == 0) return false;
        if (std::strcmp(v, "on") == 0 || std::strcmp(v, "1") == 0) return true;
        std::fprintf(stderr, "STRATA_LOOP_MORE=%s: only off and on are built; off used\n", v);
        return false;
    }();
    return on;
}
static SkipMode loop_skip_mode() {
    static const SkipMode m = [] {
        const char* v = std::getenv("STRATA_LOOP_SKIP");
        if (v == nullptr || std::strcmp(v, "off") == 0) return loop_more_on() ? SkipMode::kMeasure : SkipMode::kOff;
        if (std::strcmp(v, "measure") == 0) return SkipMode::kMeasure;
        if (std::strcmp(v, "on") == 0 || std::strcmp(v, "detector") == 0) return SkipMode::kOn;
        if (std::strcmp(v, "token") == 0) return SkipMode::kToken;
        std::fprintf(stderr, "STRATA_LOOP_SKIP=%s: only off, measure, on and token are built; off used\n", v);
        return loop_more_on() ? SkipMode::kMeasure : SkipMode::kOff;
    }();
    return m;
}
// The skip skeleton's bound on a later pass's relative change, computed from the measured pass-2 changes: the bound is the quantile of
// those changes at the risk share (skip_risk).  A skipped change at or below it is larger than at most that share of what pass 2 normally
// changes.  Returns NaN when no window measured pass 2 (then the verdict reports nothing found).
// STRATA_LOOP_SKIP_RISK: the one risk appetite on this path, so it is a setting: the share of the measured pass-2 changes a skipped change may
// exceed.  Default 0.1 (the bottom decile); valid 0 < r <= 1.
constexpr double kSkipRiskDefault = 0.1;
static double skip_risk() {
    static const double r = [] {
        const char* e = std::getenv("STRATA_LOOP_SKIP_RISK");
        if (e == nullptr || e[0] == '\0') return kSkipRiskDefault;
        char* end = nullptr;
        const double d = std::strtod(e, &end);
        if (end == e || *end != '\0' || !(d > 0.0 && d <= 1.0)) {
            std::fprintf(stderr, "strata loop: STRATA_LOOP_SKIP_RISK='%s' is not a fraction in (0, 1] (%g used)\n", e, kSkipRiskDefault);
            return kSkipRiskDefault;
        }
        return d;
    }();
    return r;
}
// The bound from a list of measured later-pass changes (the risk share's quantile of them).  Taken by value: sorted here.
static double skip_bound_of(std::vector<double> later) {
    if (later.empty()) return NAN;
    std::sort(later.begin(), later.end());
    const size_t i = std::min(later.size() - 1, (size_t) ((double) later.size() * skip_risk()));
    return later[i];
}
static double skip_bound_from(const std::vector<std::pair<double, double>>& pairs) {
    std::vector<double> later;
    for (const auto& p : pairs) later.push_back(p.second);   // (entry change, pass-2 core change) per window
    return skip_bound_of(std::move(later));
}
// The live learner of STRATA_LOOP_SKIP=on (windows) and token (rows): the samples so far, the rule learned from them (own_learn::skip_decide
// over the samples, the bound from their changes), and what the rule would have done.  A sample is judged by the rule learned BEFORE it, so a
// decision never sees its own window.  The rule is refreshed when the samples have grown by an eighth (a geometric schedule: the cost of a
// refresh is linear in the samples, so the total stays linear).  Nothing is applied: would_* only counts.
struct LiveLearner {
    const char* name = "";
    std::vector<strata::core::own_learn::SkipSample> s;
    strata::core::own_learn::SkipLive v;
    double bound = NAN;
    size_t cached = 0;
    unsigned long long samples = 0, eligible = 0, would = 0, would_matched = 0;
    int state = -1;   // the logged state: 0 no threshold, 1 threshold found, 2 held-out check met
    void judge(const strata::core::own_learn::SkipSample& x) {
        ++samples;
        if (!v.found || !strata::core::own_learn::skip_eligible(x, v.theta, bound)) return;
        ++eligible;
        if (!v.held_ok) return;
        ++would;
        if (x.change <= bound) ++would_matched;   // the skipped change would have stayed at or below the bound
    }
    void refresh() {
        if (s.size() < cached + std::max<size_t>(1, cached / 8)) return;
        cached = s.size();
        std::vector<double> changes;
        changes.reserve(s.size());
        for (const auto& x : s) changes.push_back(x.change);
        bound = skip_bound_of(std::move(changes));
        v = strata::core::own_learn::skip_decide(s, bound);
        const int st = !v.found ? 0 : v.held_ok ? 2 : 1;
        if (st != state) {
            state = st;
            const char* what = st == 0 ? "no margin threshold clears the training samples"
                               : st == 1 ? "a margin threshold clears the training samples, the held-out check is not met"
                                         : "the held-out check is met: this rule would skip";
            std::fprintf(stderr, "STRATA_LOOP_SKIP %s: %s (%zu samples, bound %.4g, theta %.4g, share %.4g); logged only: the window skip runs on the drafter confidence\n",
                         name, what, s.size(), bound, v.theta, v.share);
        }
    }
};
// The windows measured before the own step max follows their median (STRATA_LOOP_OWN_STEP_MAX unset).  16: the median of fewer values moves
// with a single window, so a run's first windows do not set the step.  A stated count, not tuned.
constexpr size_t kStepMinWindows = 16;
// The learner of the per-window pass choice (STRATA_LOOP_SKIP=on = skip, STRATA_LOOP_MORE=on = more; verify.hpp seg_*): THE CONFIDENCE RULE.
// The signal is the drafter's own confidence, known BEFORE the window launches: c = the smallest drafter probability over the window's draft
// rows (generate.cpp: dprob[r], the probability the MTP drafter gave the token row r must output; the same value the re-check by draft
// confidence buckets).  A window with no drafter signal (one token, a suffix or chain draft, the first window, a path that does not hand one in)
// has c = NaN and runs every pass.  The window stops after pass j when c is at or above tau_j; the host knows it at launch, so the chain's graphs
// are launched back to back with no decision round trip (verify.cpp seg_plan_window).
//  skip (cut 0): stop after one pass.   more (cuts 1 .. N-2): stop after pass j, i.e. a pass beyond the second runs only while the window is
//  still unconfident after the pass before it.  One shadow window measures both buttons.
// Ground truth: a SHADOW window never stops itself.  Before it runs every pass it runs the STOP PATH for real at every owned cut j (verify.cpp
// seg_probe_shadow: the same window as a genuine stop after pass j - the pass graphs up to j, the fill, the CODA and the head), measures the
// tokens that window emitted, rewinds the indexer tails, and then runs the full window.  The comparison is what a stop changes: the tokens the
// window emits (its first row, then each next row while the draft was confirmed) with the stop against without it.  There is no logit lens: the
// coda is always run, as in a real stop (a first version compared the coda-less early-exit head with the final token: agreement was 0 of 16-60
// samples in every leg, because that comparison measures what no stop does).  A sample is (c, whether the stop's emitted tokens equal the full window's).
// The decision is the USER's confidence threshold, not a learned one (the old ladder, own_learn::conf_verdict, is printed for comparison only): the
// window stops after cut j when it is confident, i.e. every draft row classifies Confident under the re-check gate's P_HI (c >= P_HI), and only
// once the cut is VALIDATED: the held-out confident shadow samples, judged on ROW 0 (the stop's row 0 against the full window's row 0), clear the risk
// (conf_verdict_fixed.found and held_ok).  Until then the user's threshold selects the shadows only: every confident window is a shadow and runs
// every pass, so no stop is taken on the drafter's confidence alone.  A validated cut is WITHDRAWN (not validated any more) only when the held-out
// samples prove the stop worse than STRATA_LOOP_SKIP_RISK allows (conf_verdict_fixed.worse), and it is validated again when they recover.  The pays-check
// (share of windows stopped x the pass time a stop saves, against the probe time a window carries on average) is a log line and the cadence's input,
// not a veto.  Once every owned cut is validated, one confident window in `every` is a shadow, every = ceil(1 / risk) (the share the risk allows),
// stretched when a shadow window's probes cost more than risk x the best saving (seg_learn).
struct SegLearn {
    bool skip_on = false, more_on = false;
    int N = 0;
    double p_hi = 0.9;                             // the re-check gate's P_HI now (route_resident_cfg().gs.p_hi; set by loop_skip_window before each step)
    bool gate_live = false;                        // the gate is on (P_HI moves with its rule 5); false: P_HI is the static start value (or STRATA_RECHECK_P_HI)
    unsigned long long every = 0;                  // a shadow every `every` windows; 0 until seg_learn's first step sets it to ceil(1 / risk), then the measured costs move it
    unsigned long long every_logged = 0;
    struct Cut {
        std::vector<strata::core::own_learn::SkipSample> s;   // the shadow samples of this cut: c (margin), miss (change)
        size_t cached = 0;                          // samples at the last verdict (it refreshes when they have grown by an eighth)
        strata::core::own_learn::SkipLive v;        // the LEARNED LADDER's verdict: logged for comparison, never decides
        strata::core::own_learn::SkipLive fx;       // the decision: the fixed rule c >= P_HI of the re-check gate (conf_verdict_fixed)
        size_t fx_n = 0;                            // samples at the last fixed verdict
        double fx_p = NAN;                          // the P_HI of the last fixed verdict
        int state = -1;                             // the logged state: 0 no threshold, 1 clears training only, 2 clears both but does not pay, 3 armed
        double tau = NAN;                           // the armed threshold
        double csum = 0.0;                          // sum of the samples' c
        unsigned long long agree = 0;               // samples whose every row agreed with the final token (log only)
        unsigned long long agree0 = 0;              // samples whose row 0 agreed with the full window's row 0 (the validated quantity)
        double ro_ms = 0.0, p_ms = 0.0, fin_ms = 0.0;           // summed times: the probe at this cut (wall ms), the pass graph j, the fin graph of this cut (GPU event intervals)
        unsigned long long ro_n = 0, p_n = 0, fin_n = 0;
    };
    std::vector<Cut> cut;                          // [j], j = 0 .. N - 1 (the probe and fin sums exist for j <= N - 2, the pass sums for j >= 1)
    bool shadow_cur = false;                       // the window now running (or just run) is a shadow
    bool shadow_pending = false;                   // a shadow is due and has not run yet (a window with no signal cannot be one)
    unsigned long long windows = 0, c_windows = 0, chain_windows = 0, shadows = 0;
    double total_ms = 0.0;                         // the chain windows' GPU time (events: every graph they launched)
    double shadow_ro_ms = 0.0;                     // the probe wall time of the shadow windows that ran every pass
    unsigned long long shadow_full = 0;
    unsigned long long chain_by_t[9] = {};          // [T]: windows of T tokens (1..8) that took the chain (the exit line shows which sizes it ran)
    std::vector<unsigned long long> k_hist;        // [k]: windows that ran k passes
};
// What one chain window measured (loop_skip_window fills it after the window's sync; NaN / -1 = not measured).
struct SegWin {
    bool chain = false, shadow = false;
    bool probe = false;             // the window was a stop-path probe of a shadow: only its graph times count (seg_learn)
    int krun = 0, T = 0;
    double conf = NAN;              // the window's c (the drafter signal handed in before the launch; NaN: none)
    std::vector<signed char> agree; // [j]: 1 a stop after pass j emits what the full window emitted (every row), 0 not, -1 unknown
    std::vector<signed char> agree0;   // [j]: 1 the stop after pass j emits the full window's ROW 0, 0 not, -1 unknown (the validated quantity)
    std::vector<double> ro_ms, p_ms, fin_ms;   // [j]: the stop-path probe at cut j (wall ms), the pass graph j, the fin graph of cut j
    double total_ms = 0.0;
};
struct LoopSkipBlock {
    double* sums = nullptr;          // the device sums (verify.hpp lp_skip_): 3 x passes
    int passes = 0;                  // T: index 0 is the first later pass's entry, index 3p the core end of later pass p (p = 1 .. T-1)
    std::vector<double> snap;        // the device sums at the last window: a window's own sums are the difference
    unsigned long long n1 = 0, n2 = 0, np = 0;   // windows with the first later pass's entry (s1), with the last pass's core end (s2), with both
    unsigned long long below[4] = {};            // windows whose s1 is below 0.01, 0.02, 0.05, 0.1
    double rows1 = 0.0, rows2 = 0.0;             // rows measured at the entry / at the last core end
    double sum1 = 0.0, sum2 = 0.0;               // sums of s1 over n1 windows, of s2 over n2 windows
    double p1 = 0.0, p2 = 0.0, q1 = 0.0, q2 = 0.0, c12 = 0.0;   // over np windows: sum s1, sum s2, sum s1^2, sum s2^2, sum s1 s2
    std::vector<std::pair<double, double>> pairs;   // (s1, the first later pass's core end s) of each window with both: the skip skeleton's input
    struct Depth {                                   // one later pass's core end (the depth measurement)
        unsigned long long n = 0, below[4] = {};
        double sum = 0.0, rows = 0.0;
    };
    std::vector<Depth> depth;                        // [p] for later pass p (index 0 unused)
    // per-row signals (STRATA_LOOP_SKIP=measure): dist[kind * P + q] = one value per measured row (kind 0 entry delta, 1 and 2 the mixer's
    // first and last step delta, 3 the router margin at q 0), each as |delta| / |state| or the margin; corr[q] = (margin, entry delta) per row
    // that has both.  P = later passes.
    std::vector<std::vector<double>> dist;
    std::vector<std::vector<std::pair<double, double>>> corr;
    // STRATA_LOOP_SKIP=on / token: the live learners (see LiveLearner).  win: one sample per window (its rows' smallest margin, largest
    // own-delta ratio, the first later pass's change).  rw: one sample per row (token only).  Both stay empty in measure mode.
    SkipMode mode = SkipMode::kOff;
    LiveLearner win{"on (window)"};
    LiveLearner rw{"token (row)"};
    SegLearn sg;                     // the per-window pass choice (STRATA_LOOP_SKIP=on / STRATA_LOOP_MORE=on)
};
static std::vector<LoopSkipBlock> g_lp_skip_blocks;
static LoopSkipBlock* loop_skip_find(const double* sums) {
    for (auto& b : g_lp_skip_blocks)
        if (b.sums == sums) return &b;
    return nullptr;
}
// One window's step of the pass-choice learner (after the window's sync, from loop_skip_window): the window's measurements in (SegWin), the next
// window's thresholds out (thr: the verifier's host words, NaN = never stop) and whether the next window is a shadow.
static void seg_learn(SegLearn& sg, const SegWin& w, float* thr, bool& shadow_next) {
    if (!sg.skip_on && !sg.more_on) return;
    namespace ol = strata::core::own_learn;
    const int N = sg.N;
    const double risk = skip_risk();
    if (sg.every == 0) {   // the first step: the cadence the risk allows (ceil(1 / risk)), which the measured costs then stretch
        sg.every = std::max<unsigned long long>(1ull, (unsigned long long) std::ceil(1.0 / risk));
        sg.every_logged = sg.every;
    }
    if (w.probe) {   // a probe is a genuine stop run only to be measured: its graph times are measurements, it is no window of the cadence
        for (int j = 0; j < N && (size_t) j < w.p_ms.size(); ++j) {
            SegLearn::Cut& c = sg.cut[(size_t) j];
            if (j >= 1 && w.p_ms[(size_t) j] == w.p_ms[(size_t) j]) { c.p_ms += w.p_ms[(size_t) j]; ++c.p_n; }
            if (w.fin_ms[(size_t) j] == w.fin_ms[(size_t) j]) { c.fin_ms += w.fin_ms[(size_t) j]; ++c.fin_n; }
        }
        return;
    }
    // a cut is owned by a button: SKIP the first (stop after one pass), MORE the cuts before a pass beyond the second
    auto active = [&](int j) { return j == 0 ? sg.skip_on : (sg.more_on && j >= 1 && j <= N - 2); };
    auto mean = [](double sum, unsigned long long n) { return n != 0 ? sum / (double) n : (double) NAN; };
    const int krun = std::max(1, std::min(w.krun > 0 ? w.krun : N, N));
    ++sg.windows;
    if (w.conf == w.conf) ++sg.c_windows;
    sg.k_hist[(size_t) krun] += 1;
    if (w.chain) sg.total_ms += w.total_ms;
    for (int j = 0; j < N && (size_t) j < w.ro_ms.size(); ++j) {   // the event times of the graphs this window launched
        SegLearn::Cut& c = sg.cut[(size_t) j];
        if (w.ro_ms[(size_t) j] == w.ro_ms[(size_t) j]) { c.ro_ms += w.ro_ms[(size_t) j]; ++c.ro_n; }   // (the probe at this cut, wall ms)
        if (j >= 1 && w.p_ms[(size_t) j] == w.p_ms[(size_t) j]) { c.p_ms += w.p_ms[(size_t) j]; ++c.p_n; }
        if (w.fin_ms[(size_t) j] == w.fin_ms[(size_t) j]) { c.fin_ms += w.fin_ms[(size_t) j]; ++c.fin_n; }
    }
    if (w.chain && w.shadow) sg.shadow_pending = false;   // (this window was the due shadow)
    // the ground truth: a shadow window that ran every pass gives one sample per cut it read out
    if (w.chain && w.shadow) {
        ++sg.shadows;
        if (krun == N) {
            ++sg.shadow_full;
            for (int j = 0; j < N - 1; ++j)
                if ((size_t) j < w.ro_ms.size() && w.ro_ms[(size_t) j] == w.ro_ms[(size_t) j]) sg.shadow_ro_ms += w.ro_ms[(size_t) j];
            for (int j = 0; j < N - 1; ++j) {
                // THE SAMPLE IS ROW 0: the change is whether the stop's row 0 differs from the full window's row 0.  That is what the stop is
                // validated on (the held-out check and the withdrawal both read it); the every-row agreement is counted for the log only
                if (!active(j) || !(w.conf == w.conf) || (size_t) j >= w.agree0.size() || w.agree0[(size_t) j] < 0) continue;
                SegLearn::Cut& c = sg.cut[(size_t) j];
                ol::SkipSample x;
                x.margin = w.conf;
                x.ratio = 0.0;
                x.change = w.agree0[(size_t) j] != 0 ? 0.0 : 1.0;
                c.s.push_back(x);
                c.csum += x.margin;
                if (w.agree0[(size_t) j] != 0) ++c.agree0;
                if ((size_t) j < w.agree.size() && w.agree[(size_t) j] == 1) ++c.agree;
            }
        }
    }
    // The pass time a stop at cut j saves: the passes after j, each at its measured graph time (the last one includes the coda and the head, as
    // the fin graph does too), minus the fin graph's own time.  The fin graph's time comes from the probes (each is a genuine stop), so it is measured
    // before the first sample.  NaN while any of it is unmeasured (the cut then does not pay).
    auto saved = [&](int j) {
        double s = 0.0;
        for (int i = j + 1; i < N; ++i) {
            const double p = mean(sg.cut[(size_t) i].p_ms, sg.cut[(size_t) i].p_n);
            if (!(p == p)) return (double) NAN;
            s += p;
        }
        const SegLearn::Cut& c = sg.cut[(size_t) j];
        const double fin = mean(c.fin_ms, c.fin_n);
        return fin == fin ? s - fin : (double) NAN;
    };
    // the probes' time per window on average: only shadow windows probe, one in `every`
    double r_tot = 0.0;
    for (int j = 0; j < N - 1; ++j)
        if (active(j)) {
            const double r = mean(sg.cut[(size_t) j].ro_ms, sg.cut[(size_t) j].ro_n);
            if (r == r) r_tot += r;
        }
    // the verdict of each owned cut: refreshed when its samples have grown by an eighth (the live learners' schedule: the total cost stays linear)
    // and judged against its measured costs every window (the costs move without new samples)
    for (int j = 0; j < N - 1; ++j) {
        if (!active(j)) continue;
        SegLearn::Cut& c = sg.cut[(size_t) j];
        if (c.s.size() >= kStepMinWindows && c.s.size() >= c.cached + std::max<size_t>(1, c.cached / 8)) {
            c.cached = c.s.size();
            c.v = ol::conf_verdict(c.s, risk);   // (the learned ladder: only for the log line's comparison)
        }
        // THE DECISION RULE is the USER'S threshold: a window is confident when every draft row classifies Confident under the re-check gate's
        // current P_HI (gate::classify: p >= p_hi), i.e. when c, the smallest draft-row probability, is at or above P_HI; P_HI is the gate's start
        // value 0.9 or STRATA_RECHECK_P_HI, static when the gate is off, moved by its rule 5 when it is on (read live).  Nothing learned decides.
        // The shadows are a GUARD and a measurement: per cut, the confident windows' true stop-path tokens against the full window's.  The cut is
        // WITHDRAWN (windows run every pass, one log line) only when the held-out confident samples prove the stop worse than the risk (mean miss -
        // kZ90 se > risk, i.e. the upper bound of their agreement is below 1 - risk), and is armed again when that stops being true.  Until
        // the derived validation minimum of held-out confident samples exists the user's threshold acts, unvalidated.  Refreshed when the samples or P_HI changed.
        if (c.fx_n != c.s.size() || !(c.fx_p == sg.p_hi)) {
            c.fx_n = c.s.size();
            c.fx_p = sg.p_hi;
            c.fx = ol::conf_verdict_fixed(c.s, risk, sg.p_hi);
        }
        // the pays-check is a log line and the cadence's input only, never a veto of the user's threshold
        const double r = mean(c.ro_ms, c.ro_n), sv = saved(j);
        const double signal_share = sg.windows > 0 ? (double) sg.c_windows / (double) sg.windows : 0.0;   // (a window with no signal never stops)
        const double stop_share = c.fx.share * signal_share;
        const bool validated = c.fx.found && c.fx.held_ok;
        const bool unvalidated = c.fx.n_held < ol::validation_min_n(risk);
        {
            static bool said_min = false;   // once per process: the derived validation floor (held-out confident samples)
            if (!said_min) {
                said_min = true;
                std::fprintf(stderr, "strata loop confidence: validation needs %lld held-out confident row-0 samples (derived: zero disagreements bound the disagreement rate at the risk %.4g)\n",
                             ol::validation_min_n(risk), risk);
            }
        }
        const bool pays = r == r && sv == sv && stop_share * sv > r_tot / (double) sg.every;
        // 0 withdrawn (proven worse), 1 armed by the user's threshold and not yet validated, 2 armed, samples inconclusive, 3 armed and validated
        // A cut is ARMED (a stop may be taken at it) only when it is VALIDATED: a row-0 held-out check that clears the risk.  Until then every
        // confident window is a shadow (seg_plan_window) and runs every pass, so no stop is taken on the drafter's confidence alone.  A withdrawn
        // cut is simply not validated any more.
        const int st = c.fx.worse ? 0 : validated ? 3 : unvalidated ? 1 : 2;
        c.tau = st == 3 ? sg.p_hi : (double) NAN;
        if (st == c.state) continue;
        c.state = st;
        const double n = (double) c.s.size();
        const double cn = (double) c.fx.n_train + (double) c.fx.n_held;   // confident samples at the verdict
        std::fprintf(stderr,
                     "STRATA_LOOP_%s on: cut %d (after pass %d): %s (rule: every draft row at or above the re-check gate's P_HI = %.4g, %s; %zu shadow samples, "
                     "%.0f confident (share %.4g); ROW 0 agreement of the stop with the full window: confident held-out %.4g (+-%.3g) over %lld windows, "
                     "all samples %.4g; every row (log only) %.4g; for comparison the learned ladder would use c >= %.4g (%s, held-out agreement %.4g); stops %.4g of windows, "
                     "shadow stop-path probes %.3f ms per window of %.3f ms, a stop saves %.3f ms, %s)\n",
                     j == 0 ? "SKIP" : "MORE", j, j + 1,
                     st == 0 ? "WITHDRAWN (not validated): the confident windows' stops are proven worse than the risk allows; until they validate again every confident window is a shadow and runs every pass"
                     : st == 1 ? "armed by the user's threshold, not yet validated: windows run every pass (shadows only; fewer than the derived validation minimum of held-out confident shadow samples)"
                     : st == 2 ? "armed by the user's threshold, not yet validated: the shadow samples neither validate nor prove it worse yet: windows run every pass (shadows only)"
                               : "armed by the user's threshold and validated by the held-out row-0 check: confident windows stop here, one confident window in `every` is a shadow",
                     sg.p_hi, sg.gate_live ? "live: the gate is on and moves it" : "static: the gate is off (the start value, or STRATA_RECHECK_P_HI)",
                     c.s.size(), cn, c.fx.share,
                     1.0 - c.fx.mean_held, c.fx.se_held, c.fx.n_held, n > 0.0 ? (double) c.agree0 / n : (double) NAN,
                     n > 0.0 ? (double) c.agree / n : (double) NAN, c.v.theta,
                     c.v.found ? (c.v.held_ok ? "clears both" : "clears training only") : "clears nothing", 1.0 - c.v.mean_held, stop_share,
                     r_tot / (double) sg.every, r_tot, sv, pays ? "the stops would pay for the probes" : "the stops would not pay for the probes at this measure");
    }
    // the cadence: a shadow every ceil(1 / risk) windows, stretched so that the probes of one shadow window cost at most the risk share of the best
    // saving a stop can make (the learning must not cost what the rule is meant to save)
    double best = NAN;
    bool any = false;
    for (int j = 0; j < N - 1; ++j) {
        if (!active(j)) continue;
        any = true;
        const double sv = saved(j);
        if (sv == sv && !(best >= sv)) best = sv;
    }
    unsigned long long every = std::max<unsigned long long>(1ull, (unsigned long long) std::ceil(1.0 / risk));
    if (r_tot > 0.0 && best == best && best > 0.0) every = std::max(every, (unsigned long long) std::ceil(r_tot / (risk * best)));
    sg.every = every;
    if (every >= 2 * sg.every_logged || 2 * every <= sg.every_logged) {   // (only a change of the order, not a tick of the estimate)
        sg.every_logged = every;
        std::fprintf(stderr,
                     "strata loop confidence: shadow cadence one window in %llu (the stop-path probes of a shadow window cost %.3f ms against up to %.3f ms saved by a stop; risk %.4g)\n",
                     every, r_tot, best, risk);
    }
    if (any && (sg.windows % sg.every) == sg.every - 1) sg.shadow_pending = true;   // due; it stays due until a window with a signal has run it
    shadow_next = any && sg.shadow_pending;   // (the first shadow is the verifier's start value; none is a warm-up: the user's threshold acts from the start)
    if (thr != nullptr) {
        for (int j = 0; j < 8; ++j) thr[j] = NAN;
        for (int j = 0; j < N - 1 && j < 8; ++j)
            if (active(j)) thr[j] = (float) sg.cut[(size_t) j].tau;   // (NaN unless validated: a cut that is not validated never stops; seg_plan_window tests c >= the live P_HI)
    }
}
// The deciles 10% .. 90% of v (sorted here; v is the caller's copy).  An empty list says so.
static void loop_skip_deciles(std::vector<double>& v, const char* label) {
    if (v.empty()) {
        std::fprintf(stderr, "STRATA_LOOP_SKIP measure: %s: no rows measured\n", label);
        return;
    }
    std::sort(v.begin(), v.end());
    std::fprintf(stderr, "STRATA_LOOP_SKIP measure: %s, %zu rows, deciles", label, v.size());
    for (int d = 1; d <= 9; ++d) {
        const size_t i = std::min(v.size() - 1, v.size() * (size_t) d / 10);
        std::fprintf(stderr, " %.4g", v[i]);
    }
    std::fprintf(stderr, "\n");
}
// One live learner's totals: the samples, what its learned rule would skip, and how many of those kept the change at or below the bound.
static void live_print(const LiveLearner& l) {
    const double n = (double) l.samples, e = (double) l.eligible, w = (double) l.would;
    std::fprintf(stderr,
                 "STRATA_LOOP_SKIP %s: samples %llu, the rule would skip %llu (share %.4g), of them %llu once the held-out check was met, "
                 "and %llu of those kept the change at or below the bound (%.4g); logged only\n",
                 l.name, l.samples, l.eligible, n > 0.0 ? e / n : NAN, l.would, l.would_matched,
                 w > 0.0 ? (double) l.would_matched / w : NAN);
}
static void loop_skip_print(const LoopSkipBlock& b) {
    if (b.sg.skip_on || b.sg.more_on) {   // the per-window pass choice (the confidence rule): how often it fired, what it cost, honestly
        const SegLearn& g = b.sg;
        std::fprintf(stderr, "strata loop pass choice: %llu windows (%llu had a drafter confidence, %llu took the chain, %llu of them shadows, %llu of those ran every pass)",
                     g.windows, g.c_windows, g.chain_windows, g.shadows, g.shadow_full);
        std::fprintf(stderr, "; windows by passes run:");
        for (size_t k = 1; k < g.k_hist.size(); ++k) std::fprintf(stderr, " %zu:%llu", k, g.k_hist[k]);
        std::fprintf(stderr, "; chain windows by window size (tokens):");
        for (int t = 1; t <= 8; ++t)
            if (g.chain_by_t[t] != 0) std::fprintf(stderr, " %d:%llu", t, g.chain_by_t[t]);
        if (g.chain_windows == 0) std::fprintf(stderr, " none");
        std::fprintf(stderr, "\n");
        // per cut j (a stop after pass j + 1, counting from 1): the shadow samples, the verdict, the share of windows that stopped here
        for (int j = 0; j + 1 < g.N && (size_t) j < g.cut.size(); ++j) {
            const bool owned = j == 0 ? g.skip_on : (g.more_on && j >= 1);
            const SegLearn::Cut& c = g.cut[(size_t) j];
            if (!owned) continue;
            const double n = (double) c.s.size();
            const double stopped = (size_t) (j + 1) < g.k_hist.size() ? (double) g.k_hist[(size_t) (j + 1)] : 0.0;
            std::fprintf(stderr,
                         "strata loop confidence cut %d (%s, after pass %d): shadow samples %zu, mean c %.4g, agreement of the stop with the full window %.4g, P_HI %.4g (%s), "
                         "confident held-out agreement %.4g over %lld windows (learned ladder: c >= %.4g, held-out agreement %.4g), state %s, windows stopped here %.0f (share %.4g), stop-path probe %.3f ms wall (n %llu), "
                         "pass graph %.3f ms, fin graph %.3f ms (n %llu)\n",
                         j, j == 0 ? "SKIP" : "MORE", j + 1, c.s.size(), n > 0.0 ? c.csum / n : NAN, n > 0.0 ? (double) c.agree / n : NAN,
                         g.p_hi, g.gate_live ? "live" : "static", 1.0 - c.fx.mean_held, c.fx.n_held, c.v.theta, 1.0 - c.v.mean_held,
                         c.state == 3 ? "armed, validated" : c.state == 2 ? "armed, samples inconclusive" : c.state == 1 ? "armed by the user's threshold, not yet validated" : c.state == 0 ? "withdrawn (proven worse)" : "no verdict yet",
                         stopped, g.windows > 0 ? stopped / (double) g.windows : NAN, c.ro_n ? c.ro_ms / (double) c.ro_n : NAN, c.ro_n,
                         c.p_n ? c.p_ms / (double) c.p_n : NAN, c.fin_n ? c.fin_ms / (double) c.fin_n : NAN, c.fin_n);
        }
        // what the confidence rule costs: the stop-path probes run in shadow windows only
        double ro_all = 0.0;
        for (const auto& c : g.cut) ro_all += c.ro_ms;
        std::fprintf(stderr,
                     "strata loop confidence cost: a shadow window's stop-path probes take %.3f ms wall (%llu shadows that ran every pass), the probes total %.3f ms = %.4g of the "
                     "chain windows' GPU time (%.3f ms); cadence one window in %llu\n",
                     g.shadow_full > 0 ? g.shadow_ro_ms / (double) g.shadow_full : NAN, g.shadow_full, ro_all, g.total_ms > 0.0 ? ro_all / g.total_ms : NAN,
                     g.total_ms, g.every);
    }
    const double n1 = (double) b.n1, n2 = (double) b.n2, np = (double) b.np;
    std::fprintf(stderr,
                 "STRATA_LOOP_SKIP measure: later pass entry windows %llu rows %.0f mean_s1 %.6g; last pass core end windows %llu rows %.0f "
                 "mean_s2 %.6g\n",
                 b.n1, b.rows1, n1 > 0.0 ? b.sum1 / n1 : NAN, b.n2, b.rows2, n2 > 0.0 ? b.sum2 / n2 : NAN);
    const double cov = np * b.c12 - b.p1 * b.p2, va = np * b.q1 - b.p1 * b.p1, vb = np * b.q2 - b.p2 * b.p2;
    std::fprintf(stderr, "STRATA_LOOP_SKIP measure: pearson(s1, s2) %.6g over %llu windows with both\n",
                 np > 1.0 && va > 0.0 && vb > 0.0 ? cov / std::sqrt(va * vb) : NAN, b.np);
    std::fprintf(stderr, "STRATA_LOOP_SKIP measure: share of windows with s1 below 0.01 %.4g, 0.02 %.4g, 0.05 %.4g, 0.1 %.4g\n",
                 n1 > 0.0 ? (double) b.below[0] / n1 : NAN, n1 > 0.0 ? (double) b.below[1] / n1 : NAN,
                 n1 > 0.0 ? (double) b.below[2] / n1 : NAN, n1 > 0.0 ? (double) b.below[3] / n1 : NAN);
    // depth (passes 3 and up; with two passes the last pass is the line above): each later pass's core-end step and its share below the cuts
    for (int p = 1; p < b.passes && b.passes > 2 && p < (int) b.depth.size(); ++p) {
        const auto& d = b.depth[(size_t) p];
        const double nd = (double) d.n;
        std::fprintf(stderr,
                     "STRATA_LOOP_SKIP measure: later pass %d core end windows %llu rows %.0f mean_s %.6g; share below 0.01 %.4g, 0.02 %.4g, "
                     "0.05 %.4g, 0.1 %.4g\n",
                     p + 1, d.n, d.rows, nd > 0.0 ? d.sum / nd : NAN, nd > 0.0 ? (double) d.below[0] / nd : NAN,
                     nd > 0.0 ? (double) d.below[1] / nd : NAN, nd > 0.0 ? (double) d.below[2] / nd : NAN,
                     nd > 0.0 ? (double) d.below[3] / nd : NAN);
    }
    // per-row signals (STRATA_LOOP_SKIP=measure): deciles of each row's own-delta size per later pass (|delta| / |state|, the state the
    // delta is added to) and of the router margin (top-1 minus top-2 weight at the core's exit, pass 0), with the margin's correlation to the
    // entry delta over the rows that have both.  The pass-2 shadow (whether the verified token changes) is not in these numbers: it needs
    // the pass-1 reference (the coda on the core's exit), which this report does not run.
    if (!b.dist.empty() && b.dist.size() == 4 * (size_t) (b.passes - 1)) {
        const int P = b.passes - 1;
        static const char* const kind_name[3] = {"own entry delta/|R|", "own mixer first-step delta/|x|", "own mixer last-step delta/|x|"};
        for (int q = 0; q < P; ++q) {
            for (int k = 0; k < 3; ++k) {
                std::vector<double> v = b.dist[(size_t) k * (size_t) P + (size_t) q];
                char label[96];
                std::snprintf(label, sizeof label, "later pass %d %s", q + 1, kind_name[k]);
                loop_skip_deciles(v, label);
            }
            const auto& c = b.corr[(size_t) q];
            double n = 0.0, sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0, sxy = 0.0;
            for (const auto& xy : c) {
                n += 1.0;
                sx += xy.first;
                sy += xy.second;
                sxx += xy.first * xy.first;
                syy += xy.second * xy.second;
                sxy += xy.first * xy.second;
            }
            const double cov = n * sxy - sx * sy, va = n * sxx - sx * sx, vb = n * syy - sy * sy;
            std::fprintf(stderr, "STRATA_LOOP_SKIP measure: later pass %d corr(router margin, entry delta/|R|) %.4g over %.0f rows\n", q + 1,
                         n > 1.0 && va > 0.0 && vb > 0.0 ? cov / std::sqrt(va * vb) : NAN, n);
        }
        std::vector<double> mg = b.dist[3 * (size_t) P];
        loop_skip_deciles(mg, "router margin top-1 minus top-2 at the core exit (pass 0)");
    }
    // the skip skeleton (decides nothing; the held-out check is printed, the skip is not built)
    const double bound = skip_bound_from(b.pairs);
    const auto v = strata::core::own_learn::skip_verdict(b.pairs, bound);
    if (!v.found)
        std::fprintf(stderr, "STRATA_LOOP_SKIP measure: skip skeleton (not applied): no threshold keeps the later pass's change under the measured bound %.4g on the %lld training windows\n",
                     bound, v.n_train);
    else
        std::fprintf(stderr,
                     "STRATA_LOOP_SKIP measure: skip skeleton (not applied): theta %.4g would skip %.4g of the windows; held-out check %s "
                     "(%lld held-out windows, mean change %.4g, measured bound %.4g)\n",
                     v.theta, v.share, v.held_ok ? "met" : "not met", v.n_held, v.mean_held, bound);
    // the live learners (STRATA_LOOP_SKIP=on / token): what the learned rule would have done, sample by sample; nothing is applied
    if (b.mode == SkipMode::kOn || b.mode == SkipMode::kToken) {
        live_print(b.win);
        if (b.mode == SkipMode::kToken) live_print(b.rw);
    }
}
static void loop_skip_report() {   // (only blocks whose verifier is still alive at exit; a destroyed verifier printed its own)
    for (const auto& b : g_lp_skip_blocks) loop_skip_print(b);
}
static void loop_skip_register(double* sums, int passes) {
    if (g_lp_skip_blocks.empty()) std::atexit(loop_skip_report);
    LoopSkipBlock b;
    b.sums = sums;
    b.passes = passes;
    b.snap.assign((size_t) 3 * (size_t) passes, 0.0);
    b.depth.assign((size_t) passes, LoopSkipBlock::Depth{});
    const size_t P = (size_t) (passes - 1);
    b.dist.assign(4 * P, std::vector<double>());
    b.corr.assign(P, std::vector<std::pair<double, double>>());
    b.mode = loop_skip_mode();
    // the per-window pass choice's two buttons (verify.hpp seg_*): skip = STRATA_LOOP_SKIP=on, more = STRATA_LOOP_MORE=on, independent
    b.sg.skip_on = b.mode == SkipMode::kOn;
    b.sg.more_on = loop_more_on() && passes > 2;
    b.sg.N = passes;
    b.sg.every = std::max<unsigned long long>(1ull, (unsigned long long) std::ceil(1.0 / skip_risk()));   // (risk is in (0, 1]: never 0, never a modulo by 0)
    b.sg.every_logged = b.sg.every;
    b.sg.cut.assign((size_t) passes, SegLearn::Cut{});
    b.sg.k_hist.assign((size_t) passes + 1, 0);
    if (loop_more_on() && passes <= 2)
        std::fprintf(stderr, "STRATA_LOOP_MORE on: the loop has %d passes, so there is no pass beyond the second to add (load more with --loop-passes N or --loop-auto)\n", passes);
    if (b.sg.skip_on || b.sg.more_on) {
        std::fprintf(stderr,
                     "strata loop: the per-window pass choice is on (skip %s, more %s, up to %d passes): the rule is the re-check gate's confidence P_HI = %.4g (%s): "
                     "a window whose every draft row has a drafter probability at or above it stops (skip: after one pass; more: a pass beyond the second only while it is "
                     "not confident); a window with no drafter probability runs every pass.  Every cut is armed by that threshold from the start, not yet validated; "
                     "one confident window in %llu or fewer is a SHADOW (it first runs the stop path for real at every owned cut, a genuine stop whose emitted tokens "
                     "are compared with the full window's, then runs every pass), and a cut is withdrawn only when the held-out confident samples prove its agreement "
                     "below 1 - %.4g (STRATA_LOOP_SKIP_RISK)\n",
                     b.sg.skip_on ? "on" : "off", b.sg.more_on ? "on" : "off", passes, (double) route_resident_cfg().gs.p_hi,
                     route_resident_cfg().gate_on ? "the gate is on and moves it" : "static: the gate is off", b.sg.every, skip_risk());
    }
    if (b.mode == SkipMode::kOn || b.mode == SkipMode::kToken) {
        b.win.name = b.mode == SkipMode::kOn ? "on (window)" : "token (window)";
        // what runs: the window rule on the own-delta ratio and router margin is learned and logged only (the window skip itself runs on the entry
        // change: seg_learn).  token is log-only: a skipped row cannot leave the sequence (docs/OWN_MODE_LEARNER.md 9.13)
        std::fprintf(stderr, "STRATA_LOOP_SKIP %s: %s\n", b.mode == SkipMode::kOn ? "on" : "token",
                     b.mode == SkipMode::kOn ? "the margin and ratio rule below learns and logs only; the window skip runs on the drafter confidence (see the pass-choice lines)"
                                             : "learns and logs only: a row cannot skip a pass inside a window (the recurrence of the later rows reads it); see docs/OWN_MODE_LEARNER.md 9.13");
        if (!strata::kernels::loop_own())   // the own-delta signal is written by the own mode's launches only: the file adapter has no ratio to judge by
            std::fprintf(stderr, "STRATA_LOOP_SKIP %s: the own-delta signal exists only with --loop-adapter own; the rule has no samples\n",
                         b.mode == SkipMode::kOn ? "on" : "token");
    }
    g_lp_skip_blocks.push_back(b);
}
static void loop_skip_drop(const double* sums) {   // the report of a verifier that is going: printed, then forgotten
    for (auto it = g_lp_skip_blocks.begin(); it != g_lp_skip_blocks.end(); ++it) {
        if (it->sums == sums) {
            loop_skip_print(*it);
            g_lp_skip_blocks.erase(it);
            return;
        }
    }
}
// STRATA_LOOP_STOPP (opt-in, read once; measurement only): the probability the model gives the stop ids at each emitted row of a window
// (verify.hpp stopp_*).  Process-wide totals, printed at exit.
static bool loop_stopp_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_LOOP_STOPP");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}
// The engine's stop ids: set by generate.cpp from its eos_ids (the same list the requests end on, --eos-ids).  Empty until then: no id is
// counted as a stop, so no end-of-turn statistic is made from a made-up list.
static std::vector<int64_t> g_stop_ids;
struct LoopStoppStats {
    unsigned long long windows = 0, rows = 0, ends = 0;
    double sum_p = 0.0, end_sum = 0.0;
    unsigned long long hist[7] = {};   // 0, <1e-4, <1e-3, <1e-2, <0.1, <0.5, >=0.5
};
static LoopStoppStats g_stopp;
static int loop_stopp_bucket(double p) {
    if (p <= 0.0) return 0;
    if (p < 1e-4) return 1;
    if (p < 1e-3) return 2;
    if (p < 1e-2) return 3;
    if (p < 0.1) return 4;
    if (p < 0.5) return 5;
    return 6;
}
static void loop_stopp_report() {
    const LoopStoppStats& s = g_stopp;
    std::fprintf(stderr, "strata loop stopp: windows %llu mean_p %.6g buckets [%llu, %llu, %llu, %llu, %llu, %llu, %llu] ended_at_p %.6g (ends %llu)\n",
                 s.windows, s.rows ? s.sum_p / (double) s.rows : NAN, s.hist[0], s.hist[1], s.hist[2], s.hist[3], s.hist[4], s.hist[5], s.hist[6],
                 s.ends ? s.end_sum / (double) s.ends : NAN, s.ends);
}
void verify_set_loop_stop_ids(const std::vector<int64_t>& ids) { g_stop_ids = ids; }
void Verifier::stopp_prepare() {
    if (!stopp_on_ || h_stopid_ == nullptr) return;
    const int cnt = (int) std::min<size_t>(g_stop_ids.size(), 8);
    h_stopid_[0] = cnt;
    for (int q = 0; q < 8; ++q) h_stopid_[1 + q] = q < cnt ? (int32_t) g_stop_ids[(size_t) q] : -1;
}
void Verifier::stopp_window(int T, const int32_t* tokens, const int32_t* out) {
    if (!stopp_on_ || h_stopp_ == nullptr || T < 1 || tokens == nullptr || out == nullptr) return;
    // the emitted rows: row 0, and row t while every earlier row's pick was the next input (the draft it was checked against)
    int last = T - 1;
    for (int j = 1; j < T; ++j)
        if (tokens[j] != out[j - 1]) {
            last = j - 1;
            break;
        }
    ++g_stopp.windows;
    for (int t = 0; t <= last; ++t) {
        const double p = ((volatile float*) h_stopp_)[t];
        if (!(p == p)) continue;   // NaN: not counted
        ++g_stopp.rows;
        g_stopp.sum_p += p;
        ++g_stopp.hist[loop_stopp_bucket(p)];
        bool stop = false;
        for (int64_t e : g_stop_ids) stop |= (int64_t) out[t] == e;
        if (stop) {
            ++g_stopp.ends;
            g_stopp.end_sum += p;
            break;
        }
    }
}

// STRATA_LOOP_SKIP=measure: this window's step sizes, from the device sums' difference to the last window.  After the window's sync; two
// small copies, no kernel and no sync of its own.
// The own step max's move (the STEP MOVE line in loop_skip_window): the median of the clean windows' pass-2 changes is the new clamp.  The
// clamp is the largest added change of an own step as a fraction of the residual's RMS (loop_adapter.cu own_step_max); loop_own_step_update
// writes it between windows and changes nothing when STRATA_LOOP_OWN_STEP_MAX fixes it.  Logged when it moves.
static void own_step_move(const std::vector<std::pair<double, double>>& pairs) {
    std::vector<double> later;
    later.reserve(pairs.size());
    for (const auto& p : pairs) later.push_back(p.second);
    std::sort(later.begin(), later.end());
    const size_t n = later.size();
    const double med = n % 2 == 1 ? later[n / 2] : 0.5 * (later[n / 2 - 1] + later[n / 2]);   // the median (the mean of the two middle values when n is even)
    const double before = (double) strata::kernels::loop_own_step_bound();
    if (strata::kernels::loop_own_step_update((float) med))
        std::fprintf(stderr, "strata loop own: step max %.4g -> %.4g (median of %zu clean full-window later-pass changes)\n", before, med, n);
}
void Verifier::loop_skip_window() {
    if (lp_skip_ == nullptr) return;
    LoopSkipBlock* b = loop_skip_find(lp_skip_);
    if (b == nullptr) return;
    const size_t K = (size_t) 3 * (size_t) b->passes;
    std::vector<double> cur(K, 0.0);
    {
        const OnDevice on_device(device_);
        if (cudaMemcpy(cur.data(), lp_skip_, K * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
    }
    // the same rule for every index: the window's own sums are the difference to the last window (the snapshot)
    auto diff = [&](size_t i) { return cur[i] - b->snap[i]; };
    const double d1 = diff(0), e1 = diff(1), r1 = diff(2);
    // A PROBE (seg_probing_) is a stopped run, not a window of the measure: its sums are no measurement of the passes a window runs, so no statistic
    // takes them (n1, n2, depth, pairs, rows).  The snapshot still moves to the probe's end below, so the next run's difference starts there; and
    // la_learn_before_launch zeroes these sums at the start of every run, so a probe is never counted twice.
    const bool measure = !seg_probing_;
    // A FULL run (every pass ran) is the only kind whose change is the window's own: only those pairs drive the own step bound (see below)
    const bool full_run = seg_passes_run_ == 0 || seg_passes_run_ >= b->passes;
    const bool has1 = r1 > 0.0 && e1 > 0.0;
    const double s1 = has1 ? std::sqrt(d1 / e1) : 0.0;   // the relative step of the first later pass's entry: ||m1 - m0|| / ||m1||
    // each later pass p's core end: ||m_p - m_(p-1)|| / ||m_p||, from the sums at index 3p
    const int last = b->passes - 1;
    std::vector<double> s((size_t) b->passes, 0.0);
    std::vector<char> has((size_t) b->passes, 0);
    for (int p = 1; p <= last; ++p) {
        const size_t o = 3 * (size_t) p;
        const double dp = diff(o), ep = diff(o + 1), rp = diff(o + 2);
        has[(size_t) p] = rp > 0.0 && ep > 0.0;
        s[(size_t) p] = has[(size_t) p] ? std::sqrt(dp / ep) : 0.0;
        if (!measure) continue;
        LoopSkipBlock::Depth& dd = b->depth[(size_t) p];
        dd.rows += rp;
        if (has[(size_t) p]) {
            static const double cut_d[4] = {0.01, 0.02, 0.05, 0.1};
            ++dd.n;
            dd.sum += s[(size_t) p];
            for (int k = 0; k < 4; ++k)
                if (s[(size_t) p] < cut_d[k]) ++dd.below[k];
        }
    }
    const double rows2_now = diff(3 * (size_t) last + 2);
    const bool has2 = has[(size_t) last] != 0;
    const double s2 = s[(size_t) last];   // the last pass's core change, as before: ||m_last - m_(last-1)|| / ||m_last||
    for (size_t i = 0; i < K; ++i) b->snap[i] = cur[i];
    if (measure) {
        b->rows1 += r1;
        b->rows2 += rows2_now;
        if (has1) {
            static const double cut[4] = {0.01, 0.02, 0.05, 0.1};
            ++b->n1;
            b->sum1 += s1;
            for (int k = 0; k < 4; ++k)
                if (s1 < cut[k]) ++b->below[k];
        }
        if (has2) {
            ++b->n2;
            b->sum2 += s2;
        }
        if (has1 && has2) {
            ++b->np;
            b->p1 += s1;
            b->p2 += s2;
            b->q1 += s1 * s1;
            b->q2 += s2 * s2;
            b->c12 += s1 * s2;
        }
        // the skip skeleton's pair: the entry against the first later pass's own core change (the change a skip of that pass would leave).
        // The own step bound is the median of these, so only a CLEAN window's pair counts: a full run (a stopped window's later passes did not run),
        // not a probe (its tokens are discarded), and not a shadow (a shadow's full run follows its probes, whose cache and indexer effects it
        // inherits).  So the step can move only after kStepMinWindows clean windows.
        if (full_run && !seg_shadow_now_ && has1 && b->passes > 1 && has[1] != 0) b->pairs.push_back({s1, s[1]});
    }
    // the per-window pass choice (STRATA_LOOP_SKIP=on / STRATA_LOOP_MORE=on): this window's samples in, the next window's thresholds out
    {
        const bool chain_win = seg_passes_run_ != 0;
        const int krun = chain_win ? seg_passes_run_ : b->passes;
        if (chain_win && !seg_probing_) {
            ++b->sg.chain_windows;
            if (last_t_ >= 1 && last_t_ <= 8) ++b->sg.chain_by_t[last_t_];
        }
        SegWin sw;
        sw.chain = chain_win;
        sw.probe = seg_probing_;   // a probe is a genuine stop run to be measured: seg_learn takes its graph times only
        sw.shadow = chain_win && seg_shadow_now_ && seg_probes_ran_;   // (a shadow whose probes did not all run is no sample: it ran every pass, nothing more)
        sw.krun = krun;
        sw.T = last_t_;
        sw.conf = seg_conf_win_;
        const int Np = b->passes;
        sw.agree.assign((size_t) Np, (signed char) -1);
        sw.agree0.assign((size_t) Np, (signed char) -1);
        sw.ro_ms.assign((size_t) Np, (double) NAN);
        sw.p_ms.assign((size_t) Np, (double) NAN);
        sw.fin_ms.assign((size_t) Np, (double) NAN);
        if (chain_win) {
            const OnDevice on_device(device_);
            for (int k = 1; k < 3; ++k)
                for (int j = 0; j < Np && j < kSegMax; ++j) {
                    if (!seg_ev_used_[k][j]) continue;
                    // the interval from the end of the graph before to the end of this one (seg_ev_from_; the first graph's starts at the window's start event)
                    cudaEvent_t from = seg_ev_from_[k][j];
                    if (from == nullptr || seg_ev_[k][j][1] == nullptr) continue;
                    float ms = 0.0f;
                    if (cudaEventElapsedTime(&ms, from, seg_ev_[k][j][1]) != cudaSuccess) { (void) cudaGetLastError(); continue; }
                    (k == 1 ? sw.p_ms : sw.fin_ms)[(size_t) j] = (double) ms;
                    sw.total_ms += (double) ms;
                }
            // a shadow window's ground truth: the stop path's probe at each cut (seg_probe_shadow ran them before this window) against what this window emitted
            if (sw.shadow && !seg_probing_)
                for (int j = 0; j + 1 < Np && j < kSegMax; ++j) {
                    sw.agree[(size_t) j] = seg_probe_agree_[j];
                    sw.agree0[(size_t) j] = seg_probe_agree0_[j];
                    sw.ro_ms[(size_t) j] = seg_probe_have_[j] ? seg_probe_ms_[j] : (double) NAN;
                }
        }
        for (int k = 0; k < 3; ++k)
            for (int j = 0; j < kSegMax; ++j) seg_ev_used_[k][j] = false;
        bool shadow_next = seg_shadow_next_;
        {   // the decision rule's threshold: the re-check gate's current P_HI (verify.hpp seg_*; the live value when the gate is on, else the static start / env value)
            const RouteResidentCfg& rcg = route_resident_cfg();
            b->sg.p_hi = (double) rcg.gs.p_hi;
            b->sg.gate_live = rcg.gate_on;
        }
        seg_learn(b->sg, sw, seg_thr_h_, shadow_next);
        seg_shadow_next_ = shadow_next;
    }
    // STEP MOVE: the own step max follows the median of the clean windows' pass-2 changes.  DELETE THIS ONE LINE to switch the move off in measure
    // runs (the coordinator decides after the S0 / S4 legs).  STRATA_LOOP_OWN_STEP_MAX, when set, wins: loop_own_step_update then changes nothing.
    if (strata::kernels::loop_own() && measure && b->pairs.size() >= kStepMinWindows) own_step_move(b->pairs);
    // per-row signals: this window's rows (a row with a count of 0 was not measured; the buffer was zeroed before the window)
    if (lp_row_ != nullptr && measure && b->dist.size() == 4 * (size_t) (b->passes - 1)) {
        const int P = b->passes - 1;
        const int R = lp_rows_;
        const size_t n = (size_t) 4 * (size_t) P * (size_t) R * 3;
        std::vector<double> rb(n, 0.0);
        {
            const OnDevice on_device(device_);
            if (cudaMemcpy(rb.data(), lp_row_, n * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) {
                (void) cudaGetLastError();
                return;
            }
        }
        for (int row = 0; row < R; ++row) {
            const double* mg = &rb[(size_t) strata::kernels::loop_own_row_index(3, P, R, 0, row)];
            if (mg[2] > 0.0) b->dist[3 * (size_t) P].push_back(mg[0]);   // the router margin (kind 3, q 0)
            for (int q = 0; q < P; ++q) {
                double entry = -1.0;
                for (int k = 0; k < 3; ++k) {
                    const double* a = &rb[(size_t) strata::kernels::loop_own_row_index(k, P, R, q, row)];
                    if (!(a[2] > 0.0 && a[1] > 0.0)) continue;
                    const double ratio = std::sqrt(a[0] / a[1]);   // |delta| / |state|
                    b->dist[(size_t) k * (size_t) P + (size_t) q].push_back(ratio);
                    if (k == 0) entry = ratio;
                }
                if (entry >= 0.0 && mg[2] > 0.0) b->corr[(size_t) q].push_back({mg[0], entry});
            }
        }
        // STRATA_LOOP_SKIP=on|token: the live samples.  A row's sample: its router margin, its largest own-delta ratio over the later passes
        // and the change of its last mixer step on the first later pass (kind 2, q 0).  A window's sample: the smallest margin over its rows,
        // the largest ratio over them (every row must have a ratio: the own mode writes them), and the first later pass's change (s[1]).  Each
        // sample is judged by the rule learned from the samples before it; then it is added, and the rule is refreshed.
        if (b->mode == SkipMode::kOn || b->mode == SkipMode::kToken) {
            double mmin = INFINITY, rmax = -INFINITY;
            bool all_rows = true;
            for (int row = 0; row < R; ++row) {
                const double* mg = &rb[(size_t) strata::kernels::loop_own_row_index(3, P, R, 0, row)];
                if (!(mg[2] > 0.0)) continue;
                double rrow = -INFINITY, chg = NAN;
                for (int q = 0; q < P; ++q) {
                    for (int k = 0; k < 3; ++k) {
                        const double* a = &rb[(size_t) strata::kernels::loop_own_row_index(k, P, R, q, row)];
                        if (!(a[2] > 0.0 && a[1] > 0.0)) continue;
                        const double ratio = std::sqrt(a[0] / a[1]);
                        rrow = std::max(rrow, ratio);
                        if (q == 0 && k == 2) chg = ratio;
                    }
                }
                if (!(rrow > -INFINITY)) {   // no own-delta signal on this row
                    all_rows = false;
                    continue;
                }
                mmin = std::min(mmin, mg[0]);
                rmax = std::max(rmax, rrow);
                if (b->mode == SkipMode::kToken && chg == chg) {
                    const strata::core::own_learn::SkipSample x{mg[0], rrow, chg};
                    b->rw.judge(x);
                    b->rw.s.push_back(x);
                }
            }
            if (b->mode == SkipMode::kToken) b->rw.refresh();
            if (has[1] != 0 && all_rows && mmin < INFINITY) {
                const strata::core::own_learn::SkipSample x{mmin, rmax, s[1]};
                b->win.judge(x);
                b->win.s.push_back(x);
            }
            b->win.refresh();
        }
    }
}

// --- own-mode learner (STRATA_LOOP_OWN_GATE, STRATA_LOOP_OWN_MIXER; include/strata/core/loop_own_learn.hpp) ---
// Off unless set (read once, here).  The objective is each extra pass's relative stand-in error over the reused real picks: STRATA_LOOP_SUBERR's
// shadow, which the learner turns on for itself.  The step bounds are the own measurements of the entry and the mixer's boundary steps
// (loop_adapter.cu, zeroed before each decode window).  A value is written only here, after a decode window's sync and before the next one.
static bool own_learn_flag(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1';
}

void Verifier::own_learn_init(bool keeps_real) {
    own_learn_on_ = false;
    own_learn_gate_ = own_learn_flag("STRATA_LOOP_OWN_GATE");
    own_learn_mixer_ = own_learn_flag("STRATA_LOOP_OWN_MIXER");
    own_learn_entry_ = own_learn_flag("STRATA_LOOP_OWN_ENTRY");
    own_learn_rank_ = 0;
    if (!own_learn_gate_ && !own_learn_mixer_ && !own_learn_entry_) return;
    if (!strata::kernels::loop_own()) {
        std::fprintf(stderr, "strata loop own: STRATA_LOOP_OWN_GATE, STRATA_LOOP_OWN_MIXER and STRATA_LOOP_OWN_ENTRY need --loop-adapter own; off\n");
        return;
    }
    if (!keeps_real) {
        std::fprintf(stderr,
                     "strata loop own: this loop type has no stand-in target (only the keep types 4, 6 and 7 keep pass 1's real outputs); "
                     "the parameters stay at identity\n");
        return;
    }
    const int P = strata::kernels::loop_adapter().extra_passes();
    const int loop_cl = strata::kernels::loop_adapter().core_len();   // the mixer's per-core-step measurements (loop_own_acc_block)
    // C2: the entry's rank directions (STRATA_LOOP_OWN_ENTRY) need one energy sum per extra pass and direction after the blocks per pass
    // (loop_own_acc_rank); the rank is the loaded entry's, and a rank of 0 has no directions to learn
    const int R = own_learn_entry_ ? strata::kernels::loop_adapter().entry_rank : 0;
    if (own_learn_entry_ && R < 1) {
        std::fprintf(stderr, "strata loop own: STRATA_LOOP_OWN_ENTRY: the own entry has no rank; the entry learner stays off\n");
        own_learn_entry_ = false;
    }
    own_learn_rank_ = own_learn_entry_ ? R : 0;
    std::string err;
    {
        const OnDevice on_device(device_);
        if (!strata::kernels::loop_own_acc_alloc(strata::kernels::loop_own_acc_total(P, loop_cl, own_learn_rank_), err)) {
            std::fprintf(stderr, "strata loop own: the learner is off: %s\n", err.c_str());
            (void) cudaGetLastError();
            own_learn_rank_ = 0;
            return;
        }
    }
    strata::kernels::loop_own_entry_energy_on(own_learn_rank_);   // 0 unless C2: then the entry measures its energy per direction
    // the starting values are the device's (a saved file may have set them); each parameter's slot is read at its pass's block
    std::vector<strata::core::own_learn::Param> params;
    {
        const OnDevice on_device(device_);
        int n_floats = 0;
        float* dp = strata::kernels::loop_own_params(&n_floats);
        const int64_t stride = P > 0 ? strata::kernels::loop_own_pass_stride() : 0;
        for (int p = 1; p <= P; ++p) {
            // slot 0: the entry gate; slot 1 + s: the mixer's gate offset at core step s (both per pass)
            std::vector<int> slots;
            if (own_learn_gate_) slots.push_back(0);
            if (own_learn_mixer_)
                for (int sidx = 0; sidx < loop_cl; ++sidx) slots.push_back(1 + sidx);
            for (int slot : slots) {
                float v = 0.0f;
                if (dp != nullptr && stride > 0 &&
                    cudaMemcpy(&v, dp + (size_t) (p - 1) * (size_t) stride + (size_t) slot, sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                    v = 0.0f;
                    (void) cudaGetLastError();
                }
                strata::core::own_learn::Param prm;
                prm.pass = p;
                prm.slot = slot;
                prm.value = (double) v;
                params.push_back(prm);
            }
        }
    }
    // C2: one parameter per entry rank direction and extra pass (kind 1, slot = the direction); the start value is the device's coefficient
    // (zero at identity, or the loaded file's).  Same ladder, held-out check and log as C1; only its write differs (loop_own_set_entry_column).
    if (own_learn_rank_ > 0) {
        const size_t c1 = params.size();
        bool read_ok = true;
        for (int p = 1; p <= P && read_ok; ++p) {
            std::vector<double> coeff((size_t) own_learn_rank_, 0.0);
            {
                const OnDevice on_device(device_);
                read_ok = strata::kernels::loop_own_entry_coeff(p - 1, coeff.data());
                if (!read_ok) (void) cudaGetLastError();
            }
            for (int r = 0; read_ok && r < own_learn_rank_; ++r) {
                strata::core::own_learn::Param prm;
                prm.pass = p;
                prm.slot = r;
                prm.value = coeff[(size_t) r];
                prm.kind = 1;
                params.push_back(prm);
            }
        }
        if (!read_ok) {   // the entry's start values cannot be read: C2 stays off rather than start from a guess
            std::fprintf(stderr, "strata loop own: STRATA_LOOP_OWN_ENTRY: the entry's coefficients cannot be read; the entry learner stays off\n");
            params.resize(c1);
            own_learn_rank_ = 0;
            strata::kernels::loop_own_entry_energy_on(0);
        }
    }
    if (params.empty()) {
        own_learn_rank_ = 0;
        strata::kernels::loop_own_entry_energy_on(0);
        return;
    }
    own_learn_.init(params);
    own_learn_on_ = true;
    own_learn_passes_ = P;
    sube_snap_.clear();
    std::fprintf(stderr,
                 "strata loop own: learner on (gate %s, mixer %s, entry %s): %zu parameters over %d extra passes; the objective is each pass's "
                 "relative stand-in error (STRATA_LOOP_SUBERR's shadow, measured while on); step bound %g of the residual RMS "
                 "(STRATA_LOOP_OWN_STEP_MAX)\n",
                 own_learn_gate_ ? "on" : "off", own_learn_mixer_ ? "on" : "off", own_learn_rank_ > 0 ? "on" : "off", params.size(), P,
                 (double) strata::kernels::loop_own_step_bound());
}

void Verifier::own_learn_window() {
    if (!own_learn_on_) return;
    // a window of the pass-choice chain that stopped early measured only the passes it ran: its error and step sums are partial, so it teaches
    // nothing (the learner's snapshots stay at the last full window; the next full window's difference then spans the stopped ones as zeros)
    if (seg_passes_run_ != 0 && seg_passes_run_ < strata::kernels::loop_adapter().num_passes) {
        // the stopped run's sums are cumulative in lp_sube_ (never zeroed per window): absorb them into the snapshot, so the next full window's
        // difference does not count the stopped run's stand-in error.  Without this the difference spanned the stopped run (the comment below
        // said "as zeros": it was not)
        if (lp_sube_ != nullptr) {
            const int64_t cl0 = strata::kernels::loop_adapter().core_len();
            const size_t n0 = (size_t) cl0 * (size_t) own_learn_passes_ * 3;
            std::vector<double> cur0(n0, 0.0);
            const OnDevice on0(device_);
            if (cudaMemcpy(cur0.data(), lp_sube_, n0 * sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess) sube_snap_ = cur0;
            else (void) cudaGetLastError();
        }
        return;
    }
    const int P = own_learn_passes_;
    const int64_t cl = strata::kernels::loop_adapter().core_len();
    // the objective: each extra pass's relative stand-in error over this window (the difference to the last window's sums)
    std::vector<double> err((size_t) P, -1.0);
    const size_t nsum = (size_t) cl * (size_t) P * 3;
    if (lp_sube_ != nullptr) {
        std::vector<double> cur(nsum, 0.0);
        const OnDevice on_device(device_);
        if (cudaMemcpy(cur.data(), lp_sube_, nsum * sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess) {
            if (sube_snap_.size() != nsum) sube_snap_.assign(nsum, 0.0);
            for (int q = 0; q < P; ++q) {
                double sd = 0.0, sr = 0.0, sn = 0.0;
                for (int64_t i = 0; i < cl; ++i) {
                    const size_t k = ((size_t) q * (size_t) cl + (size_t) i) * 3;
                    sd += cur[k] - sube_snap_[k];
                    sr += cur[k + 1] - sube_snap_[k + 1];
                    sn += cur[k + 2] - sube_snap_[k + 2];
                }
                if (sn > 0.0 && sr > 0.0) err[(size_t) q] = std::sqrt(sd / sr);
            }
            sube_snap_ = cur;
        } else {
            (void) cudaGetLastError();
        }
    }
    // the step bounds: this window's own measurements (zeroed before the window, read after its sync)
    const size_t nacc = (size_t) strata::kernels::loop_own_acc_total(P, (int) cl, own_learn_rank_);   // C2: the entry's energy after the blocks
    std::vector<double> acc(nacc, 0.0);
    bool have = false;
    {
        const OnDevice on_device(device_);
        have = strata::kernels::loop_own_acc_read(acc.data(), (int) nacc);
        if (!have) (void) cudaGetLastError();
    }
    const auto& params = own_learn_.params();
    const double eps = (double) strata::kernels::loop_own_step_bound();
    std::vector<double> step(params.size(), 0.0);
    std::vector<double> prio(params.size(), 0.0);   // C2's trial order: a direction's measured contribution (larger first)
    for (size_t j = 0; j < params.size() && have; ++j) {
        const int q = params[j].pass - 1;
        if (params[j].kind == 1) {   // C2, the entry's direction r: |dc| * rms(H_r) / sqrt(n) <= eps * rms(R), rms(R) ~ rms(m_prev): |dc| <= eps * sqrt(e / h2_r)
            const size_t oe = (size_t) strata::kernels::loop_own_acc_entry((int) cl, q);
            const double e = acc[oe + 1];
            const double h2 = acc[(size_t) strata::kernels::loop_own_acc_rank(P, (int) cl, own_learn_rank_, q, params[j].slot)];
            if (acc[oe + 2] > 0.0 && e > 0.0 && h2 > 0.0) {
                step[j] = eps * std::sqrt(e / h2);
                prio[j] = std::sqrt(h2 / e);   // the direction's contribution per unit coefficient, relative to the residual
            }
        } else if (params[j].slot == 0) {   // the entry gate: |dg| * rms(anchor - m_prev) <= eps * rms(m_prev)
            const size_t o = (size_t) strata::kernels::loop_own_acc_entry((int) cl, q);
            const double d = acc[o], e = acc[o + 1];
            if (acc[o + 2] > 0.0 && d > 0.0 && e > 0.0) step[j] = eps / std::sqrt(d / e);
        } else {   // the mixer's gate offset at core step s = slot - 1: |doff| * slope * rms(delta) <= eps * rms(x), slope = the sigmoid's max
            const size_t o = (size_t) strata::kernels::loop_own_acc_mix((int) cl, q, params[j].slot - 1);
            const double d = acc[o], e = acc[o + 1];
            if (acc[o + 2] > 0.0 && d > 0.0 && e > 0.0) step[j] = eps / (strata::kernels::loop_own_gate_slope * std::sqrt(d / e));
        }
    }
    strata::core::own_learn::Event ev;
    own_learn_.window_end(err, step, ev, own_learn_rank_ > 0 ? &prio : nullptr);
    using strata::core::own_learn::Event;
    // the log names a C2 move's rank direction as such; the C1 lines keep their text
    const bool col = ev.param >= 0 && (size_t) ev.param < params.size() && params[(size_t) ev.param].kind == 1;
    const char* what = col ? "entry direction" : "slot";
    switch (ev.kind) {
    case Event::Start:
        std::fprintf(stderr, "strata loop own: trial pass %d %s %d: %.6g -> candidate %.6g (step %.3g)\n", ev.pass, what, ev.slot, ev.from, ev.to,
                     ev.delta);
        break;
    case Event::Keep:
        std::fprintf(stderr,
                     "strata loop own: KEPT pass %d %s %d: %.6g -> %.6g (training pairs %lld, mean ln ratio %.4g; held-out pairs %lld, mean %.4g)\n",
                     ev.pass, what, ev.slot, ev.from, ev.to, ev.n, ev.mean, ev.nh, ev.mean_h);
        break;
    case Event::RejectRule:
        std::fprintf(stderr, "strata loop own: dropped pass %d %s %d candidate %.6g (training pairs %lld, mean ln ratio %.4g)\n", ev.pass,
                     what, ev.slot, ev.to, ev.n, ev.mean);
        break;
    case Event::RejectHeld:
        std::fprintf(stderr,
                     "strata loop own: dropped pass %d %s %d candidate %.6g (the held-out pairs do not agree: %lld pairs, mean %.4g)\n",
                     ev.pass, what, ev.slot, ev.to, ev.nh, ev.mean_h);
        break;
    case Event::NoData:
        std::fprintf(stderr,
                     "strata loop own: no stand-in error in %lld windows in a row (STRATA_LOOP_SUBERR's shadow is not measured for this "
                     "residency or loop type); the learner waits\n",
                     (long long) strata::core::own_learn::kNoDataReport);
        break;
    default:
        break;
    }
    // the next window's values, written between windows (never during a prompt read: the prompt read is not a window)
    std::vector<std::pair<int, double>> w;
    if (own_learn_.next_writes(w)) {
        const OnDevice on_device(device_);
        for (const auto& kv : w) {
            const auto& prm = params[(size_t) kv.first];
            // C2 writes the whole column of the entry's up-projection (coefficient times its fixed direction); C1 writes one own float
            const bool ok = prm.kind == 1 ? strata::kernels::loop_own_set_entry_column(prm.pass - 1, prm.slot, kv.second)
                                          : strata::kernels::loop_own_set(prm.pass - 1, prm.slot, (float) kv.second);
            if (!ok) std::fprintf(stderr, "strata loop own: could not write pass %d %s %d\n", prm.pass, prm.kind == 1 ? "entry direction" : "slot", prm.slot);
        }
    }
}

void Verifier::own_learn_report() {
    if (!own_learn_on_) return;
    std::fprintf(stderr,
                 "strata loop own: learner totals: %lld windows, %lld trials, %lld kept, %lld dropped by the rule, %lld dropped by the held-out check\n",
                 own_learn_.windows(), own_learn_.trials(), own_learn_.kept(), own_learn_.rejected_rule(), own_learn_.rejected_held());
}

Verifier::~Verifier() {
#if defined(STRATA_GPU_METAL)
    strata::metal_engine::window_destroy(metal_);
    metal_ = nullptr;
#endif
    const Verifier* self = this;
    g_diag_verifier.compare_exchange_strong(self, nullptr);
    for (auto& slot : g_live) {
        Verifier* me = this;
        slot.compare_exchange_strong(me, nullptr);
    }
    // a window left spinning on a flag (an error path that returned without serving it) would make the syncs below wait forever,
    // and the watchdog no longer sees this verifier: release its waits first - only when work is still in flight on its streams
    // (a normal shutdown leaves the flags, a split's hand-off flag among them, as they are)
    {
        const OnDevice on_device(device_);
        bool busy = false;
        for (cudaStream_t s : {cs_, copy_})
            if (s != nullptr && cudaStreamQuery(s) == cudaErrorNotReady) busy = true;
        (void) cudaGetLastError();
        if (busy) (void) release_gpu_waits(5000);
    }
    if (cs_) cudaStreamSynchronize(cs_);
    if (sh_cs_) cudaStreamSynchronize(sh_cs_);
    if (pf_cs_) cudaStreamSynchronize(pf_cs_);
    if (la_cs_) cudaStreamSynchronize(la_cs_);
    stage_report();   // STRATA_DECODE_STAGE_TIMERS: the cumulative per-window averages, if any window was timed
    own_learn_report();   // the own learner's totals (no-op when off)
    if (lp_orig_ != nullptr || lp_sub_ != nullptr || lp_cnt_ != nullptr || lp_sube_ != nullptr) {   // --loop-adapter: the pass-1 record (loop types 1-4)
        const OnDevice on_device(device_);
        // (the record's tables lie in the window arena: freed with it, below)
        if (lp_cnt_ != nullptr) loop_pick_print({device_, lp_cnt_});   // the loop counters, before the arena goes (the exit report would read freed memory)
        if (lp_sube_ != nullptr) {   // STRATA_LOOP_SUBERR: the error sums, printed before they go
            for (auto it = g_lp_sub_blocks.begin(); it != g_lp_sub_blocks.end();) {
                if (it->sums == lp_sube_) {
                    loop_suberr_print(*it);
                    it = g_lp_sub_blocks.erase(it);
                } else {
                    ++it;
                }
            }
            cudaFree(lp_sube_);
        }
        if (lp_shid_ != nullptr) cudaFree(lp_shid_);
        if (lp_shplan_ != nullptr) cudaFree(lp_shplan_);
        if (lp_shout_ != nullptr) cudaFree(lp_shout_);
        if (lp_slot_off_d_ != nullptr) cudaFree(lp_slot_off_d_);
        for (auto it = g_lp_cnt_blocks.begin(); it != g_lp_cnt_blocks.end();)
            it = it->second == lp_cnt_ ? g_lp_cnt_blocks.erase(it) : it + 1;   // (the exit report reads only live counters)
        (void) cudaGetLastError();
        lp_orig_ = nullptr;
        lp_sub_ = nullptr;
        lp_cnt_ = nullptr;
        lp_rec_ = nullptr;
        lp_reuse_ = nullptr;
        lp_enc_ = nullptr;
        lp_sube_ = nullptr;
        lp_shid_ = nullptr;
        lp_shplan_ = nullptr;
        lp_shout_ = nullptr;
        lp_slot_off_d_ = nullptr;
    }
    if (lp_skip_ != nullptr) {   // STRATA_LOOP_SKIP=measure: this run's report, before the sums go (windows are read as they finish)
        const OnDevice on_device(device_);
        loop_skip_drop(lp_skip_);
        cudaFree(lp_skip_);
        lp_skip_ = nullptr;
        (void) cudaGetLastError();
    }
    for (auto& kv : stage_chains_)
        for (cudaEvent_t e : kv.second.owned) cudaEventDestroy(e);
    for (auto& e : exec_)
        if (e) cudaGraphExecDestroy(e);
    for (auto& e : exec_nr_)
        if (e) cudaGraphExecDestroy(e);
    for (size_t v = 0; v < cyc_graphs_.size(); ++v) {   // (the loaded visit's graphs are exec_ / exec_nr_ above)
        if ((int) v == cyc_loaded_) continue;
        for (auto* tab : {&cyc_graphs_[v].exec, &cyc_graphs_[v].exec_nr})
            for (auto& e : *tab)
                if (e) cudaGraphExecDestroy(e);
    }
    if (commit_exec_) cudaGraphExecDestroy(commit_exec_);
    for (auto& tab : seg_p_)   // the per-window pass choice's chain (verify.hpp seg_*)
        for (auto& row : tab)
            for (auto& e : row)
                if (e) cudaGraphExecDestroy(e);
    for (auto& tab : seg_fin_)
        for (auto& row : tab)
            for (auto& e : row)
                if (e) cudaGraphExecDestroy(e);
    for (auto& k : seg_ev_)
        for (auto& j : k)
            for (auto& e : j)
                if (e) cudaEventDestroy(e);
    if (seg_acc_) cudaFree(seg_acc_);
    if (seg_kv_) cudaFree(seg_kv_);
    if (seg_thr_h_) cudaFreeHost(seg_thr_h_);   // (the one mapped block holding the thresholds; its margin and argmax rows are unused since the readout was dropped)
    for (auto& e : seg_graphs_)
        if (e) cudaGraphDestroy(e);
    for (auto& kv : exec_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    for (auto& kv : commit_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    if (arena_b_) cudaFree(arena_b_);
    if (h_commitb_) cudaFreeHost(h_commitb_);
    if (qcnt_) cudaFree(qcnt_);
    if (d_spec_) cudaFree(d_spec_);
    if (logit_bias_device_) cudaFree(logit_bias_device_);
    if (pos_bias_tok_d_) cudaFree(pos_bias_tok_d_);
    if (pos_bias_val_d_) cudaFree(pos_bias_val_d_);
    if (cs_ && cs_ != ext_stream_) cudaStreamDestroy(cs_);   // set_stream: the stage's stream, shared, not ours
    if (sh_cs_) cudaStreamDestroy(sh_cs_);
    if (pf_cs_) cudaStreamDestroy(pf_cs_);
    if (ev_pf_fork_) cudaEventDestroy(ev_pf_fork_);
    if (ev_pf_join_) cudaEventDestroy(ev_pf_join_);
    if (la_cs_) cudaStreamDestroy(la_cs_);
    if (copy_) { cudaStreamSynchronize(copy_); cudaStreamDestroy(copy_); }
    if (side_) cudaStreamDestroy(side_);
    if (side2_) cudaStreamDestroy(side2_);
    for (cudaEvent_t e : {mfork_, mjoin_, pfork_, pjoin_})
        if (e) cudaEventDestroy(e);
    if (commit_done_) cudaEventDestroy(commit_done_);
    if (ev_done_) cudaEventDestroy(ev_done_);
    if (ev_commit_) cudaEventDestroy(ev_commit_);
    if (prof_pin_) cudaFreeHost(prof_pin_);
    if (ev_fork_) cudaEventDestroy(ev_fork_);
    if (ev_q8_) cudaEventDestroy(ev_q8_);
    if (ev_join_) cudaEventDestroy(ev_join_);
    for (cudaEvent_t e : {ev_la_fork_, ev_la_read_done_, ev_la_done_})
        if (e) cudaEventDestroy(e);
    for (cudaStream_t s : df_side_)
        if (s) cudaStreamDestroy(s);
    if (df_fork_) cudaEventDestroy(df_fork_);
    for (cudaEvent_t e : df_join_)
        if (e) cudaEventDestroy(e);
    if (tap_dev_) cudaFree(tap_dev_);
    if (arena_) cudaFree(arena_);
    if (hcount_d_) cudaFree(hcount_d_);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_commit_, h_ple_, h_out_, h_x_, h_ids_, h_cand_, h_w_, h_seq_, h_flag_, h_ymiss_,
                     h_flagA_, h_plan_, h_flagB_, h_plan_err_, h_nf_, herr_h_, hdrop_h_, h_bal_, h_latxl_, h_xlseq_, h_stopid_, h_stopp_,
                     h_rs_ids_, h_rs_lg_, h_aw_, h_aw_pos_};
    for (void* h : hosts)
        if (h) cudaFreeHost(h);
    h_stopid_ = nullptr;
    h_stopp_ = nullptr;
    m_stopid_ = nullptr;
    m_stopp_ = nullptr;
}

void Verifier::set_pos_bias(const int32_t* tok, const float* val, int n) {
    constexpr int KT = strata::kernels::kVerifyMaxT;
    if (next_) next_->set_pos_bias(tok, val, n);
    if (n <= 0 || tok == nullptr || val == nullptr) { pos_bias_on_ = false; return; }
    if (n > KT) n = KT;
    if (!pos_bias_tok_d_ && (cudaMalloc((void**) &pos_bias_tok_d_, KT * sizeof(int32_t)) != cudaSuccess ||
                             cudaMalloc((void**) &pos_bias_val_d_, KT * sizeof(float)) != cudaSuccess)) {
        (void) cudaGetLastError();
        if (pos_bias_tok_d_) { cudaFree(pos_bias_tok_d_); pos_bias_tok_d_ = nullptr; }
        pos_bias_on_ = false;                                // no memory for it: the window runs without the bias
        return;
    }
    int32_t t[KT];
    float v[KT];
    for (int i = 0; i < KT; ++i) { t[i] = i < n ? tok[i] : -1; v[i] = i < n ? val[i] : 0.0f; }
    pos_bias_on_ = cudaMemcpy(pos_bias_tok_d_, t, sizeof t, cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(pos_bias_val_d_, v, sizeof v, cudaMemcpyHostToDevice) == cudaSuccess;
}

bool Verifier::set_logit_bias(const std::vector<float>& bias, std::string& err) {
    if (next_ && !next_->set_logit_bias(bias, err)) return false;
    if (le_ < g_->n_layers) return true;
    const OnDevice on_device(device_);
    if (!bias.empty() && bias.size() != (size_t) n_vocab_) {
        err = "logit_bias vocabulary size mismatch"; return false;
    }
    if (bias != logit_bias_host_ && !bias.empty()) {
        const size_t bytes = bias.size() * sizeof(float);
        if ((!logit_bias_device_ && cudaMalloc((void**) &logit_bias_device_, bytes) != cudaSuccess) ||
            cudaMemcpy(logit_bias_device_, bias.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "cannot upload logit_bias"; return false;
        }
    }
    logit_bias_host_ = bias;
    sampling_.logit_bias = bias.empty() ? nullptr : logit_bias_device_;
    return true;
}

// ---- STRATA_STANDIN_LEARN (opt-in).  A stand-in's output differs from the true expert's.  A flip re-check cuts the window at row r with
// a stand-in (its first stand-in: layer l, rank k, true expert e, stand-in s).  The cut window captured y_s (the stand-in's down output at
// layer l, rank k, per row); the exact successor (row 0, same position and prefix) captures y_e at the same layer and rank.  Per pair the
// decayed least squares over the channels: num += y_s.y_e, den += y_s.y_s, ee += y_e.y_e (decay 0.98); c = num / den (>= 0, no clip),
// used (the table's scale on the stand-in's weight) after kLrnReady samples, 1 before.  Pairs per layer: LRU of kLrnPerLayer.
// The pairs persist across runs (standin-learn-<fp>.bin in data/).
namespace sdp = strata::standin;
namespace {
constexpr int kLrnPerLayer = sdp::kPerLayer, kLrnReady = sdp::kReady;
constexpr double kLrnDecay = sdp::kDecay;
constexpr uint32_t kLrnMagic = sdp::kMagic;   // "STSL"
// STRATA_STANDIN_POOL_APPLY=1: the corrections table takes the pooled c (the pair's estimate with its parent groups, standin_pool.hpp);
// unset, it takes each pair's own c after its own kLrnReady samples, as before pooling.  The risk table and the balance always pool.
bool standin_pool_apply_env() {
    const char* e = std::getenv("STRATA_STANDIN_POOL_APPLY");
    return e != nullptr && std::atoi(e) != 0;
}
// STRATA_STANDIN_LEARN=observe: the samples are collected and the table saved, but no correction is applied and the balance stays off
// (the answers stay the default's) - so a server always learns; =1 applies the corrections
// STRATA_SUBFIT_LOG=1 (SPEC-substitute-fit stage 1a): the sample logger.  It needs the learn tap, so it turns the learner on in observe
// mode when STRATA_STANDIN_LEARN is unset or 0 (no correction applied; the answers stay the default's).
bool subfit_log_env_on() { return strata::core::subfit::log_on_env(std::getenv("STRATA_SUBFIT_LOG")); }
// SPEC-substitute-fit stage 2 step 1 (STRATA_SUBFIT_LEARN=1, opt-in): the live per-pair learner and its layer-input capture.
// STRATA_SUBFIT_LEARN unset: on when STRATA_SUBFIT_APPLY is set to something but off (the apply needs the learner)
bool subfit_apply_env_on() {
    const char* e = std::getenv("STRATA_SUBFIT_APPLY");
    return e != nullptr && std::strcmp(e, "off") != 0;
}
bool subfit_learn_env_on() {
    const char* e = std::getenv("STRATA_SUBFIT_LEARN");
    return e != nullptr ? strata::core::subfit::log_on_env(e) : subfit_apply_env_on();
}
// the apply mode when on: 1 dynamic (unset or any other value), 2 all; 0 off
int subfit_apply_mode_env() {
    if (!subfit_apply_env_on()) return 0;
    return (int) strata::core::subfit_learn::apply_env(std::getenv("STRATA_SUBFIT_APPLY"));
}
// the APPLY mode for the request-end lines: 'off' unless STRATA_SUBFIT_APPLY is set (the gate's own slot index is not changed by this)
const char* subfit_mode_text(const RouteResidentCfg& c) {
    return subfit_apply_env_on() ? strata::core::subfit_learn::apply_name((strata::core::subfit_learn::Apply) c.subfit_mode) : "off";
}
bool g_sub_apply_on = false;                 // SPEC-substitute-fit stage 2: the apply path exists (the Verifier's sub_on_, for the static readers)
long long g_sub_req_corr = 0, g_sub_req_subs = 0, g_sub_req_refused = 0;   // this request's counters (route_shift_take reads them)
std::unique_ptr<strata::core::subfit_learn::Learner> g_sub_learn;   // created with the stand-in learner's dims (make_sub_learn)
std::unique_ptr<strata::core::subfit_learn::UploadPacker> g_sub_packer;   // the host side of the device tables (the mirror, the writes)
uint64_t g_sub_learn_req = 0;                                         // the learner's samples since the request's end (the stats line)

// QDH phase 2, M5 (STRATA_QDH_ROW on the window path; docs/qdh-proposals/engine_m5_notes.md).  Opened once, from Verifier::run (host code,
// before any window is captured: the device allocations must not happen under a capture).  Unset: nothing is opened or allocated.
std::vector<std::unique_ptr<strata::qdh::DecodeRow>> g_qdh_decs;   // one per row of the spec (v3 rows; one for v2)
bool g_qdh_dec_tried = false;
void qdh_decode_start(int64_t n_embd, int64_t n_layers, int64_t max_t, bool blocked) {
    if (g_qdh_dec_tried) return;
    const char* spec = std::getenv("STRATA_QDH_ROW");
    if (spec == nullptr || spec[0] == '\0') return;
    g_qdh_dec_tried = true;
    if (std::getenv("STRATA_QDH_TRIGGER") != nullptr && std::getenv("STRATA_QDH_TRIGGER")[0] != '\0') {
        std::fprintf(stderr, "strata qdh: STRATA_QDH_TRIGGER is set, but the router's risk writer is not wired yet; the decode row is off\n");
        return;
    }
    if (blocked) {
        std::fprintf(stderr, "strata qdh: STRATA_QDH_ROW refused on the window path (the latent experts or the remote expert "
                             "option is on); the decode row is off\n");
        return;
    }
    std::vector<strata::qdh::RowSpec> rows;
    std::string err;
    if (!strata::qdh::load_spec_rows(spec, rows, err)) {
        std::fprintf(stderr, "strata qdh: STRATA_QDH_ROW refused on the window path: %s; the decode row is off\n", err.c_str());
        return;
    }
    // the donor RAM tier: one per process, shared by the pool rows (budget: the largest pool_ram_mib of the spec).  Baby step 27:
    // a v2 router row above STRATA_QDH_ROW_POOL_ABOVE's candidates also becomes a pool-style row (its experts compute on the host
    // from the tier), so the tier is created for any spec, with the v2 rows' default budget when none says pool.
    uint64_t tier_mib = 0;
    int n_pool = 0;
    for (const auto& rs : rows) {
        if (rs.pool) {
            tier_mib = std::max<uint64_t>(tier_mib, (uint64_t) rs.pool_ram_mib);
            ++n_pool;
        }
    }
    if (tier_mib == 0) {
        // no pool row of the spec said its budget: the v2 pool-style rows' default.  Baby step 27: the loop rows share one tier
        // (the whole resident sets of every looping layer), so the default is raised from 512 to 2048 MiB; STRATA_QDH_TIER_MIB
        // overrides it.
        tier_mib = 512;
        if (const char* v = std::getenv("STRATA_QDH_TIER_MIB")) {
            const long long m = std::atoll(v);
            if (m > 0) tier_mib = (uint64_t) m;
        }
    }
    std::shared_ptr<strata::qdh::DonorTier> tier = std::make_shared<strata::qdh::DonorTier>(tier_mib << 20, (int) rows.size());
    std::vector<std::unique_ptr<strata::qdh::DecodeRow>> ds;
    for (size_t ri = 0; ri < rows.size(); ++ri) {
        const auto& rs = rows[ri];
        auto d = std::make_unique<strata::qdh::DecodeRow>();
        if (!d->open(rs, n_embd, n_layers, max_t, tier, (int) ri, err)) {
            std::fprintf(stderr, "strata qdh: STRATA_QDH_ROW refused on the window path: %s; the decode row is off\n", err.c_str());
            return;
        }
        ds.push_back(std::move(d));
    }
    for (const auto& d : ds) {
        const char* lp = d->loop_pass() ? (d->replace() ? ", loop extra passes, REPLACE" : ", loop extra passes") : "";
        if (d->pool()) {
            std::fprintf(stderr, "strata qdh: donor pool on layer %lld (donor layer %lld, weight %.3f%s, device memory %.1f MB, pinned host %.1f MB, "
                                 "RAM tier %llu MiB)\n",
                         (long long) d->host_layer(), (long long) d->donor_layer(), (double) d->spec_weight(), lp,
                         (double) d->device_bytes() / 1048576.0, (double) d->host_bytes() / 1048576.0, (unsigned long long) tier_mib);
        } else {
            std::fprintf(stderr, "strata qdh: decode row on layer %lld (weight %.3f%s, %lld rows per window, device memory %.1f MB)\n",
                         (long long) d->host_layer(), (double) d->spec_weight(), lp, (long long) max_t, (double) d->device_bytes() / 1048576.0);
        }
    }
    g_qdh_decs = std::move(ds);
    // Baby step 17 (docs/PLAN-living-model.md): the donor's router state joins the capture as a second D stream.  When
    // capture is on and a row runs the donor's router, the donor ring takes the donor's expert count and the host ring's
    // sampling rule and tail, so the donor's D2 slots land on the same sampled decode rows as the host's D records.
    if (strata::kernels::capture_router_env_on()) {
        for (auto& d : g_qdh_decs) {
            if (!d->router_mode()) continue;
            std::string dmsg;
            const int tail = strata::kernels::capture_router_tail();
            if (strata::kernels::capture_router_donor_alloc((int) d->n_expert(), strata::capture::router_every_from_env(), tail, dmsg)) {
                strata::kernels::capture_router_donor_set_host_layer((int) d->host_layer());   // baby step 22: the D2 meta carries it
                std::fprintf(stderr, "strata qdh: the donor's router state joins the capture (D2 records: donor layer %lld, %lld experts, tail %d)\n",
                             (long long) d->donor_layer(), (long long) d->n_expert(), tail);
            } else {
                std::fprintf(stderr, "strata qdh: the donor ring is off: %s\n", dmsg.c_str());
            }
            break;   // one donor ring per process: the first router-mode row's donor
        }
    }
}
// The donor's Engram rows of a window's tokens, filled where the table rows are gathered.  prev: the two tokens before tokens[0].
static void engram_window(const int32_t* tokens, int T, const int32_t prev[2]) {
    if (!strata::qdh::engram_feed_on()) return;
    for (int t = 0; t < T; ++t)
        strata::qdh::engram_feed_row(t, t >= 2 ? tokens[t - 2] : t == 1 ? prev[1] : prev[0], t >= 1 ? tokens[t - 1] : prev[1], tokens[t]);
}
// Between windows (before the window's graph is launched on `cs`): each row's dump poll, and the pool update (no-op for a v2 row).
void qdh_between_windows() {
    for (auto& d : g_qdh_decs) d->poll_dump();
}
// Pool rows (v3): the device part before the host's expert compute, at the router stage of layer l (before the doorbell); and the host's
// compute of the picks, after the layer's doorbell wait and before the pool call of the layer.  Unset or no pool row: nothing.
void qdh_pre_stage(int64_t l, int64_t tb, int n, const float* x_tb, cudaStream_t cs, int pass, int64_t pos0, const float* host_w, int KH, const float* ple_tb) {
    for (auto& d : g_qdh_decs)
        // Baby step 27: a loop row's device part runs with its pass (the post that fills the dump is skipped on pass 0, so the
        // slot-taking pre must be too - otherwise pass 0 takes the slots and the dump stays zero).  pos0: the window's first
        // position, for the supported map's donor-state gather.
        if (d->pool() && d->host_layer() == l && n > 0 && !(d->loop_pass() && pass == 0)) d->pre_launch(tb, n, x_tb, pos0, cs, host_w, KH, ple_tb);
}
void qdh_host_hop(int64_t l, int64_t tb, int n, int pass) {
    for (auto& d : g_qdh_decs)
        if (d->pool() && d->host_layer() == l && n > 0 && !(d->loop_pass() && pass == 0)) d->host_hop(tb, n);
}
bool qdh_pool_rows_open() {
    for (auto& d : g_qdh_decs)
        if (d->pool()) return true;
    return false;
}
// QDH demand gate: some row of the spec has a `gate` key (the head then records the entropy launch).
bool qdh_gate_entropy_on() {
    for (auto& d : g_qdh_decs)
        if (d->gated()) return true;
    return false;
}
// SPEC-substitute-fit shadow samples: the idle-time CPU evaluation of the stand-in on the exact input (subfit_shadow.hpp)
std::unique_ptr<strata::core::subfit_shadow::Queue> g_shadow;
std::string g_subfit_pack;                                            // --pack (Verifier::subfit_set_pack)
uint64_t g_shadow_taken = 0, g_shadow_listed = 0, g_shadow_nomatch = 0;   // this request: fed to the learner, listed, pick not found
strata::core::subfit_shadow::Eval make_shadow_eval(int64_t layers, int64_t experts) {
    // a read-only view of the pack's experts.bin of its own (opened on the worker's first call; the engine's source is not touched)
    auto src = std::make_shared<strata::core::FileExpertSource>();
    auto state = std::make_shared<int>(0);   // 0 not tried, 1 open, -1 failed
    const std::string pack = g_subfit_pack;
    return [src, state, pack, layers, experts](int layer, int s, const float* x, float* ys) -> bool {
        if (*state == 0) {
            std::string err;
            *state = (!pack.empty() && src->open(pack, layers, experts, err)) ? 1 : -1;
            if (*state < 0) std::fprintf(stderr, "strata subfit: shadow samples off (%s)\n", pack.empty() ? "no pack" : err.c_str());
        }
        if (*state < 0) return false;
        const auto& lay = strata::kernels::cpu::expert_layout();
        if (layer < 0 || (size_t) layer >= lay.fmt.size()) return false;
        const auto& fm = lay.fmt[(size_t) layer];
        const uint8_t* blob = src->blob_stable(layer, s);
        if (blob == nullptr) return false;
        std::vector<float> h((size_t) fm.n_ff);
        strata::kernels::cpu::native_expert_forward(fm, blob, x, h.data(), ys);
        return true;
    };
}
void make_sub_learn(int64_t dim, int64_t layers, int64_t experts) {
    if (g_sub_learn || dim <= 0 || layers <= 0 || experts <= 0) return;
    strata::core::subfit_learn::Config cfg;
    cfg.experts = (int) experts;
    cfg.n = (int) dim;
    cfg.n_layers = (int) layers;
    cfg.rank = strata::core::subfit_learn::rank_env(std::getenv("STRATA_SUBFIT_RANK"));
    cfg.max_pairs = strata::core::subfit_learn::pairs_env(std::getenv("STRATA_SUBFIT_PAIRS"));
    cfg.ladder = strata::core::subfit_learn::ladder_env(std::getenv("STRATA_SUBFIT_LADDER"));
    cfg.gain_fit = strata::core::subfit_learn::gain_env(std::getenv("STRATA_SUBFIT_GAIN_FIT"), strata::core::subfit_learn::kGainFit);
    cfg.gain_revoke = strata::core::subfit_learn::gain_env(std::getenv("STRATA_SUBFIT_GAIN_REVOKE"), cfg.gain_fit - 0.10);
    if (const char* v = std::getenv("STRATA_SUBFIT_PAIR_MIN_SEEN")) cfg.pair_min_seen = std::max(1, std::atoi(v));
    g_sub_learn = std::make_unique<strata::core::subfit_learn::Learner>(cfg);
    g_sub_packer = std::make_unique<strata::core::subfit_learn::UploadPacker>(cfg.n_layers, cfg.experts);
}
bool standin_learn_observe_env() {
    const char* e = std::getenv("STRATA_STANDIN_LEARN");
    if (e != nullptr && std::strcmp(e, "observe") == 0) return true;
    // (STRATA_SUBFIT_LEARN=1 alone is observe too: the live learner runs and no stand-in correction is applied)
    return (subfit_log_env_on() || subfit_learn_env_on()) && (e == nullptr || std::atoi(e) == 0);
}
std::unique_ptr<strata::core::subfit::SampleWriter> g_subfit;   // STRATA_SUBFIT_LOG: the sample file (opened at the first decode window)
std::string g_subfit_path;                                        // where it goes (Verifier::subfit_set_path); cleared when it cannot be opened
bool standin_balance_env() {
    const char* e = std::getenv("STRATA_STANDIN_BALANCE");
    return e != nullptr && std::atoi(e) != 0 && !standin_learn_observe_env();
}
constexpr int kLrnBalRound = 256;
bool standin_learn_env() {
    const char* e = std::getenv("STRATA_STANDIN_LEARN");
    return (e != nullptr && (std::atoi(e) != 0 || standin_learn_observe_env())) || subfit_log_env_on() || subfit_learn_env_on();
}
uint64_t lrn_key(int64_t l, int64_t e, int64_t s) { return ((uint64_t) l << 40) | ((uint64_t) e << 20) | (uint64_t) s; }
}  // namespace

struct Verifier::StandinLearnState {
    using Pair = sdp::Pair;
    struct Pending {   // the cut row's sample, copied at the cut (the next windows overwrite the device buffers)
        bool valid = false;
        int layer = -1, rank = -1, e = -1, s = -1;
        std::vector<float> ys;
        std::vector<float> x;   // STRATA_SUBFIT_LOG: the cut row's layer input (the stand-in window's)
        std::vector<int32_t> shadow;   // shadow samples: the cut row's listed substitutions, 4 ints each (layer, rank, e, s)
    } pend;
    std::unordered_map<uint64_t, Pair> pairs;
    std::vector<int> count;      // pairs held per layer
    // the pooled sums: per layer, and per (layer, e) (sdp::expert_key); every sample updates both (pairs evicted by the LRU keep theirs)
    std::vector<sdp::Sums> layer_g;
    std::unordered_map<uint64_t, sdp::Sums> exp_g;
    // a pair's estimate with its parent groups (standin_pool.hpp)
    sdp::Est est(uint64_t key, const Pair& p) const {
        const int64_t l = (int64_t) (key >> 40), e = (int64_t) ((key >> 20) & 0xFFFFFu);
        const auto it = exp_g.find(sdp::expert_key(l, e));
        const sdp::Sums* eg = it == exp_g.end() ? nullptr : &it->second;
        const sdp::Sums* lg = l >= 0 && l < (int64_t) layer_g.size() ? &layer_g[(size_t) l] : nullptr;
        return sdp::estimate(p, eg, lg);
    }
    uint64_t tick = 0;
    bool table_ready = false;    // the device table holds the pairs' scales (filled at the first decode window)
    int64_t dim = 0, layers = 0;
    int64_t experts = 0;         // the model's routed experts per layer: the pair tables' side (lrn_c_, lrn_pe_, the samples)
    int64_t k = 0;               // the router's top-k: the per-row sample and probe layout
    long long samples_req = 0;   // this request's samples (the stats line takes them)
    // STRATA_SUBFIT_LOG: this request's probe windows, those with no candidate, and the probe records written; the rng picks one candidate
    long long probe_win = 0, probe_none = 0, probe_recs = 0;
    std::mt19937_64 rng{0x51u};
    // STRATA_STANDIN_BALANCE
    bool bal_on = false;
    std::vector<int8_t> bal_state;     // [layers][experts]: -1 given up first, 0 as it was, +1 kept
    std::vector<uint8_t> bal_opp;      // [layers][experts]: rounds on the other side of the current state
    std::vector<float> miss_dec, miss_last;   // [layers][experts]: decayed demand misses; the counts at the last round
    int tok_since = 0;                 // committed decode tokens since the last round
    long long bal_rounds = 0;
};

// The risk factor of the layer's ready pairs: err = sqrt((ee - 2c num + c^2 den) / ee), factor = err / mean err (no clip); 1 otherwise.
void Verifier::standin_learn_pe_layer(int64_t l) {
    StandinLearnState& st = *lrn_st_;
    const int64_t ne = st.experts;
    std::vector<float> host((size_t) ne * ne, 1.0f);
    std::vector<std::pair<int64_t, double>> errs;
    double sum = 0.0;
    for (const auto& kv : st.pairs) {
        if ((int64_t) (kv.first >> 40) != l) continue;
        const sdp::Est es = st.est(kv.first, kv.second);
        if (!es.ready) continue;
        const double err = es.err;
        const int64_t e = (int64_t) ((kv.first >> 20) & 0xFFFFFu), s = (int64_t) (kv.first & 0xFFFFFu);
        errs.emplace_back(e * ne + s, err);
        sum += err;
    }
    if (!errs.empty() && sum > 0.0) {
        const double mean = sum / (double) errs.size();
        for (const auto& x : errs) {   // the measured relative error (9 Nov: no [0.25, 4] clip); a mean of 0 leaves the factor 1
            const double f = mean > 0.0 ? x.second / mean : 1.0;
            host[(size_t) x.first] = std::isfinite(f) ? (float) f : 1.0f;
        }
    }
    const OnDevice on(device_);
    if (cudaMemcpy(lrn_pe_ + (size_t) l * ne * ne, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
        (void) cudaGetLastError();
}

bool Verifier::standin_balance_on() { return standin_balance_env() && standin_learn_env(); }

// One round every kLrnBalRound committed decode tokens.  Value = use x the best err of the expert's ready pairs; cost = its decayed misses
// + 1 (the read cost is one number per layer, so it does not change the ranking inside a layer).  Layers with fewer than 10 ranked experts
// make no decision.  Top decile desires +1, bottom decile -1; a state moves one step a round, and leaves +1 / -1 for 0 only after 2 rounds
// on the other side.  Experts outside the ranking keep their state.
bool Verifier::standin_balance_commit(int n_tok, const std::vector<float>& use, const std::vector<float>& miss, std::vector<float>& keep) {
    if (lrn_st_ == nullptr || !lrn_st_->bal_on || lrn_pe_ == nullptr || n_tok < 1) return false;
    StandinLearnState& st = *lrn_st_;
    st.tok_since += n_tok;
    if (st.tok_since < kLrnBalRound) return false;
    st.tok_since = 0;
    const int64_t nl = st.layers, ne = st.experts, cnt = nl * ne;
    if ((int64_t) use.size() < cnt || (int64_t) miss.size() < cnt) return false;
    if ((int64_t) st.bal_state.size() != cnt) {
        st.bal_state.assign((size_t) cnt, 0);
        st.bal_opp.assign((size_t) cnt, 0);
        st.miss_dec.assign((size_t) cnt, 0.0f);
        st.miss_last.assign((size_t) cnt, 0.0f);
    }
    std::vector<double> best((size_t) cnt, -1.0);
    for (const auto& kv : st.pairs) {
        // pooled: an expert whose (layer, e) group is ready ranks with no ready pair of its own.  An expert known only through its layer's
        // mean does not rank: its err is the layer's, so its place would follow use and misses, not how well it is stood in for
        // (8 Nov live: the hit rate slid 96.1 -> 94.8% while such experts were given up)
        const sdp::Est es = st.est(kv.first, kv.second);
        if (!es.own_expert) continue;
        const int64_t i = (int64_t) (kv.first >> 40) * ne + (int64_t) ((kv.first >> 20) & 0xFFFFFu);
        if (i < cnt && (best[(size_t) i] < 0.0 || es.err < best[(size_t) i])) best[(size_t) i] = es.err;
    }
    for (int64_t i = 0; i < cnt; ++i) {
        const float dm = miss[(size_t) i] - st.miss_last[(size_t) i];
        st.miss_dec[(size_t) i] = 0.5f * st.miss_dec[(size_t) i] + std::max(0.0f, dm);
        st.miss_last[(size_t) i] = miss[(size_t) i];
    }
    keep.assign((size_t) cnt, 1.0f);
    sdp::balance_step(st.bal_state, st.bal_opp, best, use, st.miss_dec, nl, ne);
    for (int64_t i = 0; i < cnt; ++i) {
        const int8_t s = st.bal_state[(size_t) i];
        keep[(size_t) i] = s > 0 ? 4.0f : s < 0 ? 0.25f : 1.0f;
    }
    ++st.bal_rounds;
    return true;
}



// Sets the device table from the host pairs: 1 everywhere, the ready pairs' c.  Called once the table exists (the first decode window).
void Verifier::standin_learn_fill_table() {
    StandinLearnState& st = *lrn_st_;
    const int64_t nl = st.layers, ne = st.experts;
    std::vector<float> host((size_t) nl * ne * ne, 1.0f);
    const bool pool = standin_pool_apply_env();
    for (const auto& kv : st.pairs) {
        const StandinLearnState::Pair& p = kv.second;
        const int64_t l = (int64_t) (kv.first >> 40), e = (int64_t) ((kv.first >> 20) & 0xFFFFFu), s = (int64_t) (kv.first & 0xFFFFFu);
        if (l >= nl || e >= ne || s >= ne) continue;
        if (pool) {
            const sdp::Est es = st.est(kv.first, p);
            if (es.ready) host[((size_t) l * ne + (size_t) e) * ne + (size_t) s] = (float) es.c;
        } else if (p.n >= kLrnReady) {
            host[((size_t) l * ne + (size_t) e) * ne + (size_t) s] = p.c;
        }
    }
    const OnDevice on(device_);
    if (cudaMemcpy(lrn_c_, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) (void) cudaGetLastError();
    st.table_ready = true;
    if (st.bal_on && lrn_pe_ != nullptr)
        for (int64_t l = 0; l < nl; ++l) standin_learn_pe_layer(l);
}

bool Verifier::standin_learn_active() const { return lrn_st_ != nullptr && lrn_gate_ != nullptr; }

// Each decode window: the first-stand-in records are reset; the capture mode is 2 (the exact successor of a cut: y_e at the pending layer
// and rank) or 1 (the stand-in windows: y_s per row).  Other windows: 0.  The gate is copied before the launch (device-gated, graph-safe).
void Verifier::standin_learn_begin_window(bool decode, bool exact) {
    if (lrn_st_ == nullptr) return;
    StandinLearnState& st = *lrn_st_;
    const OnDevice on(device_);
    if (!st.table_ready) standin_learn_fill_table();
    int32_t gate[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (decode) {
        if (cudaMemset(lrn_rec_, 0xff, (size_t) max_t_ * 4 * sizeof(int32_t)) != cudaSuccess) (void) cudaGetLastError();
        if (shd_on_ && cudaMemset(shd_n_, 0, (size_t) max_t_ * sizeof(uint32_t)) != cudaSuccess) (void) cudaGetLastError();
        if (g_shadow) g_shadow->set_paused(true);   // shadow samples: no CPU evaluation or expert read while this request decodes
        const bool y_e = exact && st.pend.valid;
        gate[0] = y_e ? 2 : 1;
        gate[1] = st.pend.layer;
        gate[2] = st.pend.rank;
        gate[4] = exact ? 1 : 0;   // STRATA_SUBFIT_APPLY=flip: this is a flip re-check's exact window (the router corrects fitted stand-ins in it)
    }
    // STRATA_SUBFIT_LEARN: the live learner exists from the first decode window (the stand-in learner's dims are known)
    if (x_on_ && decode && subfit_learn_env_on()) make_sub_learn(st.dim, st.layers, st.experts);
    if (sub_on_ && !sub_started_ && g_sub_learn) subfit_tables_start();   // SPEC-substitute-fit stage 2: A and the fits, before the window
    // STRATA_SUBFIT_LOG: the sample file opens here (the dims are known now); one decode window in sp_every_ is a probe window (gate[3])
    sp_win_ = false;
    if (sp_on_ && decode) {
        if (!g_subfit && !g_subfit_path.empty()) {
            g_subfit = std::make_unique<strata::core::subfit::SampleWriter>();
            std::string msg;
            if (g_subfit->open(g_subfit_path, (uint32_t) st.dim, (uint32_t) st.layers, msg)) {
                std::fprintf(stderr, "strata subfit: samples to %s\n", g_subfit_path.c_str());
            } else {
                std::fprintf(stderr, "strata subfit: %s (the logger is off)\n", msg.c_str());
                g_subfit.reset();
                g_subfit_path.clear();
            }
        }
        if (sp_decode_++ % (uint64_t) sp_every_ == 0) {
            gate[3] = 1;
            sp_win_ = true;
        }
    }
    // shadow samples: the exact successor of a cut whose row listed substitutions captures row 0 per layer (gate[3] = 2; the logger's
    // probe, gate[3] = 1, gives way for this window)
    if (shd_on_ && decode && exact && st.pend.valid && !st.pend.shadow.empty()) {
        gate[3] = 2;
        sp_win_ = false;
    }
    ++shd_salt_;
    if (cudaMemcpy(lrn_gate_, gate, sizeof gate, cudaMemcpyHostToDevice) != cudaSuccess) (void) cudaGetLastError();
}

// After a window cut at row `row` (the stand-in window, synced): the row's first stand-in and its y_s are kept on the host.
void Verifier::standin_learn_cut(int row) {
    if (lrn_st_ == nullptr || row < 0 || row >= max_t_) return;
    StandinLearnState& st = *lrn_st_;
    st.pend.valid = false;
    st.pend.shadow.clear();
    const OnDevice on(device_);
    int32_t rec[4] = {-1, -1, -1, -1};
    if (cudaMemcpy(rec, lrn_rec_ + (size_t) row * 4, sizeof rec, cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    if (rec[0] < 0) return;   // no stand-in in this row (a control re-check, or a window that moved none)
    std::vector<float> ys((size_t) st.dim);
    if (cudaMemcpy(ys.data(), lrn_ys_ + (size_t) row * st.dim, sizeof(float) * (size_t) st.dim, cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    if (x_on_ && lrn_x_ != nullptr) {   // STRATA_SUBFIT_LOG / STRATA_SUBFIT_LEARN: the cut row's layer input (this stand-in window's)
        std::vector<float> x((size_t) st.dim);
        if (cudaMemcpy(x.data(), lrn_x_ + (size_t) row * st.dim, sizeof(float) * (size_t) st.dim, cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        st.pend.x = std::move(x);
    }
    if (shd_on_) {   // shadow samples: the row's listed substitutions (all layers, reservoir past the cap)
        uint32_t cnt = 0;
        if (cudaMemcpy(&cnt, shd_n_ + row, sizeof cnt, cudaMemcpyDeviceToHost) == cudaSuccess) {
            const size_t m = std::min<size_t>(cnt, (size_t) shd_cap_);
            st.pend.shadow.resize(m * 4);
            if (m > 0 && cudaMemcpy(st.pend.shadow.data(), shd_list_ + (size_t) row * shd_cap_ * 4, m * 4 * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost) != cudaSuccess) {
                (void) cudaGetLastError();
                st.pend.shadow.clear();
            }
        } else {
            (void) cudaGetLastError();
        }
    }
    st.pend.valid = true;
    st.pend.layer = rec[0];
    st.pend.rank = rec[1];
    st.pend.e = rec[2];
    st.pend.s = rec[3];
    st.pend.ys = std::move(ys);
}

// After the exact successor of a cut (its window ran, exact_ok): the sample (y_s, y_e) updates the pair.
void Verifier::standin_learn_settle(bool exact_ok) {
    if (lrn_st_ == nullptr) return;
    StandinLearnState& st = *lrn_st_;
    if (!st.pend.valid) return;
    st.pend.valid = false;
    if (!exact_ok) return;
    const int64_t D = st.dim, n_exp = st.experts;
    std::vector<float> ye((size_t) D);
    {
        const OnDevice on(device_);
        if (cudaMemcpy(ye.data(), lrn_ye_, sizeof(float) * (size_t) D, cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
    }
    const std::vector<float>& ys = st.pend.ys;
    double sxy = 0.0, sxx = 0.0, syy = 0.0;
    for (int64_t d = 0; d < D; ++d) {
        sxy += (double) ys[(size_t) d] * ye[(size_t) d];
        sxx += (double) ys[(size_t) d] * ys[(size_t) d];
        syy += (double) ye[(size_t) d] * ye[(size_t) d];
    }
    if (!std::isfinite(sxy) || !std::isfinite(sxx) || !std::isfinite(syy) || !(sxx > 0.0)) return;
    const int64_t l = st.pend.layer, e = st.pend.e, s = st.pend.s;
    if (l < 0 || l >= st.layers || e < 0 || e >= n_exp || s < 0 || s >= n_exp) return;
    // STRATA_SUBFIT_LOG: the sample (x, y_s, y_e) of this stand-in, between windows (issue #31: no CUDA call inside a window)
    if (g_subfit && g_subfit->is_open() && (int64_t) st.pend.x.size() == D)
        g_subfit->write_stand_in((uint16_t) l, (uint16_t) e, (uint16_t) s, (uint8_t) st.pend.rank, st.pend.x.data(), ys.data(), ye.data());
    // STRATA_SUBFIT_LEARN: the same sample feeds the live learner (between windows; its refit is at the request's end)
    if (g_sub_learn && (int64_t) st.pend.x.size() == D) {
        g_sub_learn->add_sample((int) l, (int) e, (int) s, st.pend.x.data(), ys.data(), ye.data());
        ++g_sub_learn_req;
    }
    if (shd_on_ && g_sub_learn && !st.pend.shadow.empty()) subfit_shadow_collect((int) l, (int) e, (int) s);
    standin_learn_add_sums(l, e, s, sxy, sxx, syy);
}

// One sample's three sums (y_s.y_e, y_s.y_s, y_e.y_e) for the pair (layer l, true expert e, stand-in s): the pair, its (layer, e) group and its layer group, the device table when the pair is
// ready.  standin_learn_settle ends in it (a flip re-check's sample); the samples a prompt read takes enter here.  Between windows only: it may write the device table.
void Verifier::standin_learn_add_sums(int64_t l, int64_t e, int64_t s, double sxy, double sxx, double syy) {
    if (lrn_st_ == nullptr) return;
    StandinLearnState& st = *lrn_st_;
    const int64_t n_exp = st.experts;
    if (!std::isfinite(sxy) || !std::isfinite(sxx) || !std::isfinite(syy) || !(sxx > 0.0)) return;
    if (l < 0 || l >= st.layers || e < 0 || e >= n_exp || s < 0 || s >= n_exp) return;
    const uint64_t key = lrn_key(l, e, s);
    const bool pool = standin_pool_apply_env();
    if ((int64_t) st.count.size() < st.layers) st.count.resize((size_t) st.layers, 0);
    if ((int64_t) st.layer_g.size() < st.layers) st.layer_g.resize((size_t) st.layers);
    auto it = st.pairs.find(key);
    if (it == st.pairs.end()) {
        if (st.count[(size_t) l] >= kLrnPerLayer) {   // the layer's least recently used pair goes (its table entry back to 1)
            auto old = st.pairs.end();
            for (auto q = st.pairs.begin(); q != st.pairs.end(); ++q)
                if ((int64_t) (q->first >> 40) == l && (old == st.pairs.end() || q->second.used < old->second.used)) old = q;
            if (old != st.pairs.end()) {
                if (!pool && old->second.n >= kLrnReady && st.table_ready) {
                    const int64_t oe = (int64_t) ((old->first >> 20) & 0xFFFFFu), os = (int64_t) (old->first & 0xFFFFFu);
                    const float one = 1.0f;
                    const OnDevice on(device_);
                    if (cudaMemcpy(lrn_c_ + ((size_t) l * n_exp + (size_t) oe) * n_exp + (size_t) os, &one, sizeof one, cudaMemcpyHostToDevice) != cudaSuccess)
                        (void) cudaGetLastError();
                }
                st.pairs.erase(old);
                --st.count[(size_t) l];
            }
        }
        it = st.pairs.emplace(key, StandinLearnState::Pair{}).first;
        ++st.count[(size_t) l];
    }
    StandinLearnState::Pair& p = it->second;
    p.num = kLrnDecay * p.num + sxy;
    p.den = kLrnDecay * p.den + sxx;
    p.ee = kLrnDecay * p.ee + syy;
    p.used = ++st.tick;
    ++p.n;
    ++st.samples_req;
    sdp::add_sample(st.layer_g[(size_t) l], sxy, sxx, syy);
    sdp::add_sample(st.exp_g[sdp::expert_key(l, e)], sxy, sxx, syy);
    if (!pool && p.n >= kLrnReady) {
        const float c = (float) std::max(0.0, p.num / std::max(p.den, 1e-30));   // the measured scale (9 Nov: no [0.5, 2] clip; a weight is >= 0)
        if (c != p.c) {
            p.c = c;
            if (st.table_ready) {
                const OnDevice on(device_);
                if (cudaMemcpy(lrn_c_ + ((size_t) l * n_exp + (size_t) e) * n_exp + (size_t) s, &c, sizeof c, cudaMemcpyHostToDevice) != cudaSuccess)
                    (void) cudaGetLastError();
            }
        }
    } else if (pool && st.table_ready) {
        // the pooled c of every pair in the layer may have moved (the layer and (layer, e) groups): the layer's slab, one upload
        std::vector<float> slab((size_t) n_exp * n_exp, 1.0f);
        for (const auto& kv : st.pairs) {
            if ((int64_t) (kv.first >> 40) != l) continue;
            const sdp::Est es = st.est(kv.first, kv.second);
            if (!es.ready) continue;
            slab[((size_t) ((kv.first >> 20) & 0xFFFFFu)) * n_exp + (size_t) (kv.first & 0xFFFFFu)] = (float) es.c;
        }
        const OnDevice on(device_);
        if (cudaMemcpy(lrn_c_ + (size_t) l * n_exp * n_exp, slab.data(), slab.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
            (void) cudaGetLastError();
    }
    if (st.bal_on && lrn_pe_ != nullptr) standin_learn_pe_layer(l);
}

// The pairs kept across runs: "STSL", layers, experts, count (u32 each), then per pair key (u64), num, den, ee (f64), n (u32), c (f32).
bool Verifier::standin_learn_open(const std::string& path, std::string& msg) {
    if (lrn_st_ == nullptr) { msg = "not on"; return false; }
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) { msg = "no saved state yet"; return false; }
    StandinLearnState& st = *lrn_st_;
    std::vector<uint8_t> buf;
    uint8_t chunk[1 << 14];
    for (size_t k; (k = std::fread(chunk, 1, sizeof chunk, f)) > 0;) buf.insert(buf.end(), chunk, chunk + k);
    std::fclose(f);
    std::vector<sdp::Loaded> recs;
    if (!sdp::parse_table(buf.data(), buf.size(), st.layers, st.experts, recs)) { msg = "not this model's state (layers or experts differ)"; return false; }
    if ((int64_t) st.count.size() < st.layers) st.count.resize((size_t) st.layers, 0);
    size_t got = 0;
    for (const sdp::Loaded& r : recs) {
        const size_t l = (size_t) (r.key >> 40);
        if (st.count[l] >= kLrnPerLayer) continue;
        StandinLearnState::Pair p = r.p;
        p.used = ++st.tick;
        st.pairs[r.key] = p;
        ++st.count[l];
        ++got;
    }
    // the groups are rebuilt from the pairs (the file keeps no groups; samples of pairs the LRU dropped before the save are not in them)
    sdp::rebuild_groups(st.pairs, st.layer_g, st.exp_g, st.experts);
    if (st.table_ready) standin_learn_fill_table();
    msg = std::to_string(got) + " pairs";
    return true;
}

bool Verifier::standin_learn_save(const std::string& path, std::string& msg) const {
    if (lrn_st_ == nullptr) { msg = "not on"; return false; }
    const StandinLearnState& st = *lrn_st_;
    if (st.pairs.empty()) { msg = "no pairs"; return true; }
    const std::string tmp = path + ".tmp";
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) { msg = "cannot open"; return false; }
    const uint32_t hd[4] = {kLrnMagic, (uint32_t) st.layers, (uint32_t) st.experts, (uint32_t) st.pairs.size()};
    bool ok = std::fwrite(hd, 4, 4, f) == 4;
    for (const auto& kv : st.pairs) {
        const StandinLearnState::Pair& p = kv.second;
        ok = ok && std::fwrite(&kv.first, 8, 1, f) == 1 && std::fwrite(&p.num, 8, 1, f) == 1 && std::fwrite(&p.den, 8, 1, f) == 1 &&
             std::fwrite(&p.ee, 8, 1, f) == 1 && std::fwrite(&p.n, 4, 1, f) == 1 && std::fwrite(&p.c, 4, 1, f) == 1;
    }
    ok = std::fclose(f) == 0 && ok;
    std::error_code ec;
    if (ok) std::filesystem::rename(tmp, path, ec);
    if (!ok || ec) {
        std::filesystem::remove(tmp, ec);
        msg = "write failed";
        return false;
    }
    msg = "saved";
    return true;
}

// The request's line: the ready pairs, this request's samples, and the mean |c - 1| of the ready pairs (the counts reset).
void Verifier::subfit_set_path(const std::string& path) { g_subfit_path = path; }
void Verifier::subfit_set_pack(const std::string& pack) { g_subfit_pack = pack; }

// Shadow samples, after the exact successor of a cut (between windows): for each substitution the cut row listed, the successor's row-0
// input of that layer and the true pick's output (found among the layer's exact picks) are queued; the CPU adds the stand-in's output
// on that same input in idle time.  The primary sample (the first stand-in, its y_s from the GPU) is not queued again.
void Verifier::subfit_shadow_collect(int l0, int e0, int s0) {
    StandinLearnState& st = *lrn_st_;
    const std::vector<int32_t> list = std::move(st.pend.shadow);
    st.pend.shadow.clear();
    const int64_t D = st.dim, L = st.layers, K = st.k;
    if (!g_shadow) {
        g_shadow = std::make_unique<strata::core::subfit_shadow::Queue>();
        g_shadow->set_eval(make_shadow_eval(L, st.experts));
        g_shadow->set_paused(true);   // made inside a request: evaluated after it
    }
    std::vector<int32_t> ids((size_t) (L * K));
    std::vector<float> xs((size_t) (L * D));
    const OnDevice on(device_);
    if (cudaMemcpy(ids.data(), shd_ids_, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(xs.data(), shd_x_, xs.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    for (size_t i = 0; i + 3 < list.size(); i += 4) {
        const int l = list[i], e = list[i + 2], s = list[i + 3];
        if (l < 0 || l >= L || e < 0 || e >= st.experts || s < 0 || s >= st.experts) continue;
        ++g_shadow_listed;
        if (l == l0 && e == e0 && s == s0) continue;   // the primary sample
        int k = -1;
        for (int q = 0; q < K; ++q)
            if (ids[(size_t) (l * K + q)] == e) { k = q; break; }
        // the exact row did not pick e at this layer (its input moved): skipped, or with STRATA_SUBFIT_SHADOW_CPU_YE=1 the idle-time CPU
        // computes y_e = e(x) as well (e is not resident: one more expert read, at the idle I/O class)
        static const bool cpu_ye = strata::core::subfit_shadow::cpu_ye_env(std::getenv("STRATA_SUBFIT_SHADOW_CPU_YE"));
        if (k < 0) ++g_shadow_nomatch;
        if (k < 0 && !cpu_ye) continue;
        strata::core::subfit_shadow::Item it;
        it.layer = l;
        it.e = e;
        it.s = s;
        it.x.assign(xs.begin() + l * D, xs.begin() + (l + 1) * D);
        if (k < 0) {
            it.need_ye = true;
            g_shadow->push(std::move(it));
            continue;
        }
        it.ye.resize((size_t) D);
        if (cudaMemcpy(it.ye.data(), shd_y_ + (size_t) (l * K + k) * D, sizeof(float) * (size_t) D, cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();
            continue;
        }
        g_shadow->push(std::move(it));
    }
}

// STRATA_SUBFIT_LOG: after a probe window (the host is between windows; the window's buffers are complete).  One candidate
// (layer, rank) of row 0 is drawn at random among the resident, unreplaced picks, and its input, raw output and router weight are written.
void Verifier::subfit_probe_collect() {
    if (!sp_win_ || !sp_on_ || lrn_st_ == nullptr) return;
    sp_win_ = false;
    StandinLearnState& st = *lrn_st_;
    const int64_t L = st.layers, N = st.dim, K = st.k;
    ++st.probe_win;
    if (!g_subfit || !g_subfit->is_open() || L <= 0 || N <= 0) return;
    std::vector<int32_t> flag((size_t) L * K), pre((size_t) L * K);
    std::vector<float> w((size_t) L * K);
    {
        const OnDevice on(device_);
        if (cudaMemcpy(flag.data(), sp_.flag, sizeof(int32_t) * flag.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(pre.data(), sp_.pre, sizeof(int32_t) * pre.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(w.data(), sp_.w, sizeof(float) * w.size(), cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
    }
    std::vector<std::pair<int64_t, int64_t>> cand;
    for (int64_t l = 0; l < L; ++l)
        for (int64_t k = 0; k < K; ++k)
            if (flag[(size_t) (l * K + k)] == 1 && pre[(size_t) (l * K + k)] >= 0) cand.push_back({l, k});
    if (cand.empty()) {
        ++st.probe_none;
        return;
    }
    std::uniform_int_distribution<size_t> pick(0, cand.size() - 1);
    const auto chosen = cand[pick(st.rng)];
    const int64_t l = chosen.first, k = chosen.second;
    std::vector<float> x((size_t) N), y((size_t) N);
    {
        const OnDevice on(device_);
        if (cudaMemcpy(x.data(), sp_.x + (size_t) l * N, sizeof(float) * (size_t) N, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(y.data(), sp_.y + (size_t) (l * K + k) * N, sizeof(float) * (size_t) N, cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
    }
    if (g_subfit->write_probe((uint16_t) l, (uint16_t) pre[(size_t) (l * K + k)], (uint8_t) k, w[(size_t) (l * K + k)], x.data(), y.data()))
        ++st.probe_recs;
}

// SPEC-substitute-fit stage 2 step 1: the live learner's file (per model fingerprint), its request-end refit and its stats line.
bool Verifier::subfit_learn_active() const { return lrn_st_ != nullptr && subfit_learn_env_on(); }

bool Verifier::subfit_learn_open(const std::string& path, uint64_t fp, std::string& msg) {
    if (!subfit_learn_active()) {
        msg = "not on";
        return false;
    }
    make_sub_learn(lrn_st_->dim, lrn_st_->layers, lrn_st_->experts);
    if (!g_sub_learn) {
        msg = "no dims";
        return false;
    }
    if (!std::filesystem::exists(path)) {
        msg = "no saved state yet";
        return false;
    }
    std::string err;
    if (g_sub_learn->load(path, fp, err)) {
        msg = "loaded";
        return true;
    }
    msg = err;
    return false;
}

bool Verifier::subfit_learn_save(const std::string& path, uint64_t fp, std::string& msg) const {
    if (!g_sub_learn) {
        msg = "not on";
        return false;
    }
    return g_sub_learn->save(path, fp, msg);
}

strata::kernels::SubfitRoute Verifier::subfit_route_(int64_t l, int tb) const {
    strata::kernels::SubfitRoute r;   // all null: the kernels do what they did before the learner
    if (shd_on_) {   // shadow samples: the router lists each row's substitutions (the learner on; the apply need not be)
        r.list = shd_list_ + (size_t) tb * (size_t) shd_cap_ * 4;
        r.list_n = shd_n_ + tb;
        r.list_cap = shd_cap_;
        r.salt = shd_salt_;
    }
    if (!sub_on_ || sub_tab_.lut == nullptr || lrn_st_ == nullptr) return r;
    const size_t ne = (size_t) lrn_st_->experts, K = (size_t) lrn_st_->k;
    {
        const size_t L = (size_t) sub_tab_.layers, pair_n = L * ne * ne;
        r.elut = sub_tab_.lut + pair_n + (size_t) l * ne;   // the ladder: the (layer, expert) slots, then the layer's slot
        r.llut = sub_tab_.lut + pair_n + L * ne + (size_t) l;
    }
    r.orig = sub_orig_ + (size_t) tb * K;
    r.flag = sub_flag_ + (size_t) tb * K;
    r.lut = sub_tab_.lut + (size_t) l * ne * ne;
    r.resid = sub_tab_.resid;
    r.mode = sub_mode_;
    r.gate = lrn_gate_;
    return r;
}

// SPEC-substitute-fit stage 2 (steps 2, 3): A_l once per layer (fp16), then the learner's current fits.  Between windows only.
void Verifier::subfit_tables_start() {
    if (!sub_on_ || sub_started_ || !g_sub_learn || sub_tab_.lut == nullptr) return;
    const size_t per = (size_t) sub_tab_.r * (size_t) sub_tab_.N;
    const OnDevice on(device_);
    for (int l = 0; l < sub_tab_.layers; ++l) {
        const std::vector<uint16_t> A = g_sub_learn->features_f16(l);
        if (A.size() != per) return;
        if (cudaMemcpy(sub_tab_.A + (size_t) l * per, A.data(), per * sizeof(uint16_t), cudaMemcpyDefault) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
    }
    sub_started_ = true;
    subfit_tables_sync(g_sub_learn->all_fitted());
}

// The learner's changes as device writes: LUT entries, each slot's B (fp16), c and resid, and the fitted counts per layer.
void Verifier::subfit_tables_sync(const strata::core::subfit_learn::Changes& ch) {
    if (!sub_on_ || sub_tab_.lut == nullptr || !g_sub_packer) return;
    std::vector<strata::core::subfit_learn::LutWrite> lw;
    std::vector<strata::core::subfit_learn::SlotWrite> sw;
    g_sub_packer->pack(ch, lw, sw);
    const OnDevice on(device_);
    const size_t N = (size_t) sub_tab_.N, r = (size_t) sub_tab_.r;
    for (const auto& w : lw) {
        if (cudaMemcpy(sub_tab_.lut + w.index, &w.value, sizeof(int16_t), cudaMemcpyDefault) != cudaSuccess) (void) cudaGetLastError();
    }
    for (const auto& w : sw) {
        if (w.slot < 0 || w.slot >= sub_tab_.slots) continue;
        if (!w.freed && w.b.size() == N * r &&
            cudaMemcpy(sub_tab_.B + (size_t) w.slot * N * r, w.b.data(), w.b.size() * sizeof(uint16_t), cudaMemcpyDefault) != cudaSuccess)
            (void) cudaGetLastError();
        if (cudaMemcpy(sub_tab_.c + w.slot, &w.c, sizeof(float), cudaMemcpyDefault) != cudaSuccess) (void) cudaGetLastError();
        if (cudaMemcpy(sub_tab_.resid + w.slot, &w.resid, sizeof(float), cudaMemcpyDefault) != cudaSuccess) (void) cudaGetLastError();
    }
    const std::vector<int32_t>& nf = g_sub_packer->fit_n();
    if ((int) nf.size() == sub_tab_.layers && cudaMemcpy(sub_tab_.nfit, nf.data(), nf.size() * sizeof(int32_t), cudaMemcpyDefault) != cudaSuccess)
        (void) cudaGetLastError();
}

std::string Verifier::subfit_learn_report() {
    if (!subfit_learn_active() || !g_sub_learn) return "";
    // shadow samples finished by the idle-time CPU evaluator since the last request's end feed the learner first
    strata::core::subfit_shadow::Stats sst{};
    if (g_shadow) g_shadow->set_paused(false);   // the request has ended: the idle-time evaluation may run until the next one
    if (g_shadow) {
        for (const auto& it : g_shadow->take_done()) {
            g_sub_learn->add_sample(it.layer, it.e, it.s, it.x.data(), it.ys.data(), it.ye.data());
            ++g_shadow_taken;
        }
        sst = g_shadow->take_stats();
    }
    // the request's end: the pairs with new samples refit and the gate moves; the changes go to the device tables (between windows)
    const strata::core::subfit_learn::Changes ch = g_sub_learn->refit();
    subfit_tables_sync(ch);
    const strata::core::subfit_learn::Summary s = g_sub_learn->summary();
    const size_t ready = g_sub_learn->pairs_with_holdout(strata::core::subfit_learn::kHoldWindow);
    const char* mode = sub_on_ ? strata::core::subfit_learn::apply_name((strata::core::subfit_learn::Apply) sub_mode_) : "off";
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "strata serve: subfit: mode %s, pairs sampled %zu, fitted %zu (held-out gain median %.3f, min %.3f), corrected moves %lld of "
                  "%lld substituted, refusals left %lld, samples this request %llu, pairs with >=32 held-out %zu\n",
                  mode, s.pairs, s.fitted, s.gain_median, s.gain_min, g_sub_req_corr, g_sub_req_subs, g_sub_req_refused,
                  (unsigned long long) g_sub_learn_req, ready);
    g_sub_learn_req = 0;
    g_sub_req_corr = g_sub_req_subs = g_sub_req_refused = 0;
    char b2[1024];
    std::snprintf(b2, sizeof b2,
                  "strata serve: subfit ladder: groups pair/expert/layer %zu/%zu/%zu, held-out ready %zu/%zu/%zu (gain median %.3f/%.3f/%.3f, best %.3f/%.3f/%.3f), "
                  "fitted %zu/%zu/%zu (median gain %.3f/%.3f/%.3f); "
                  "shadow: listed %llu, queued %llu, evaluated %llu, fed %llu, dropped %llu, failed %llu, pick not found %llu, waiting %zu\n",
                  s.groups[0], s.groups[1], s.groups[2], s.ready_lv[0], s.ready_lv[1], s.ready_lv[2], s.ready_median_lv[0], s.ready_median_lv[1],
                  s.ready_median_lv[2], s.ready_best_lv[0], s.ready_best_lv[1], s.ready_best_lv[2], s.fitted_lv[0], s.fitted_lv[1], s.fitted_lv[2], s.gain_median_lv[0],
                  s.gain_median_lv[1], s.gain_median_lv[2], (unsigned long long) g_shadow_listed, (unsigned long long) sst.queued,
                  (unsigned long long) sst.evaluated, (unsigned long long) g_shadow_taken, (unsigned long long) sst.dropped,
                  (unsigned long long) sst.failed, (unsigned long long) g_shadow_nomatch, g_shadow ? g_shadow->pending() : (size_t) 0);
    g_shadow_taken = g_shadow_listed = g_shadow_nomatch = 0;
    return std::string(buf) + b2;
}

// QDH M5: the donor row's counter line for the request (rows applied / seen, and in router mode the picks and misses), "" when the row is
// off.  Its own function, not part of the stand-in line: the row runs without the stand-in learner.
std::string Verifier::qdh_row_report() {
    std::string out;
    for (auto& d : g_qdh_decs) out += d->report();
    return out;
}

// QDH demand gate (between windows: the window has synced).  The signal is the entropy of row `last`: the last row the window emits (the
// rule of emitted() in run(): the window ends at the first draft its row before did not confirm), i.e. the model's own next-token
// distribution at the last accepted position.  The gate of every gated row observes it and sets its weight for the NEXT window.
void Verifier::qdh_gate_window(int T, const int32_t* tokens, const int32_t* out) {
    if (next_ != nullptr || gate_ent_ == nullptr || T <= 0 || !qdh_gate_entropy_on()) return;   // (only the head stage has the entropy)
    if (!gate_ent_live_) {
        static bool said = false;
        if (!said) {
            said = true;
            std::fprintf(stderr, "strata qdh gate: the head's entropy is not in the window graph; the gated rows stay off\n");
        }
        return;
    }
    int last = T - 1;
    for (int t = 1; t < T; ++t)
        if (tokens[t] != out[t - 1]) {
            last = t - 1;
            break;
        }
    const OnDevice on(device_);
    float h = std::nanf("");
    if (cudaMemcpy(&h, gate_ent_ + last, sizeof h, cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        h = std::nanf("");
    }
    for (auto& d : g_qdh_decs)
        if (d->gated()) d->gate_window((double) h, T);
}

std::string Verifier::standin_learn_report() {
    if (lrn_st_ == nullptr) return "";
    StandinLearnState& st = *lrn_st_;
    int ready = 0, own = 0;
    double dev = 0.0;
    for (const auto& kv : st.pairs) {
        if (kv.second.n >= kLrnReady) ++own;
        const sdp::Est es = st.est(kv.first, kv.second);
        if (!es.ready) continue;
        ++ready;
        dev += std::fabs(es.c - 1.0);
    }
    int pooled = 0;
    for (const auto& kv : st.exp_g)
        if (kv.second.n >= kLrnReady) ++pooled;
    char buf[224];
    std::snprintf(buf, sizeof buf,
                  "strata serve: stand-in learn: %d pairs ready (%d own), %d experts pooled, %lld samples this request, mean |c-1| %.4f\n",
                  ready, own, pooled, st.samples_req, ready > 0 ? dev / ready : 0.0);
    st.samples_req = 0;
    std::string out = buf;
    if (g_subfit && g_subfit->is_open()) {   // STRATA_SUBFIT_LOG: this request's records, the file's size, the probe windows
        char sb[224];
        std::snprintf(sb, sizeof sb, "strata serve: subfit log: %llu samples written (file %.1f MB), probe windows %lld, no candidate %lld\n",
                      (unsigned long long) g_subfit->take_request_count(), (double) g_subfit->bytes() / 1048576.0, st.probe_win, st.probe_none);
        out += sb;
        st.probe_win = 0;
        st.probe_none = 0;
        st.probe_recs = 0;
    }
    if (st.bal_on) {
        int kept = 0, soft = 0;
        for (const int8_t s : st.bal_state) {
            if (s > 0) ++kept;
            else if (s < 0) ++soft;
        }
        char b2[160];
        std::snprintf(b2, sizeof b2, "strata serve: stand-in balance: %lld rounds, %d experts kept fast, %d given up\n", st.bal_rounds, kept, soft);
        out += b2;
    }
    return out;
}

static void la_loop_set_pairs(int64_t n_layers, int64_t qsa_interval);   // (defined with loop_slot_counting_on, below)

// STRATA_ROUTE_WEIGHT_STATS: the switch, the model's k (the buffer's), and the first stand-in rank the stats line's tail starts at when the
// stand-ins are off (the default config's 3-9 window starts at 3).
static bool g_wstat_on = false;
static int g_wstat_k = 0;
constexpr int kWeightStatsLoOff = 3;
bool Verifier::init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
                    const NativeHead* head, int max_t, std::string& err) {
    g_diag_verifier.store(this);
    if (strata::kernels::native_router_fused_on()) strata::kernels::native_router_fused_init();   // STRATA_ROUTER_FUSED: its counter, before any capture
    // (STRATA_PROFILE_RECORD=wanted counts the router's picks too; without STRATA_ROUTE_RESIDENT_COUNT for the profile only)
    const char* prec = std::getenv("STRATA_PROFILE_RECORD");
    const bool record = prec != nullptr && std::strcmp(prec, "wanted") == 0;
    if (route_resident_cfg().margin > 0.0f && (route_resident_cfg().count || record)) {
        strata::kernels::route_want_alloc((size_t) (g.n_layers * g.n_expert));
        strata::kernels::route_want_swaps(route_resident_cfg().count);
    }
    if (route_resident_cfg().margin > 0.0f && strata::kernels::route_swap2_max() > 0)
        strata::kernels::route_repl_alloc((size_t) (g.n_layers * g.n_expert));
    // SPEC 13.40 (T5): STRATA_COUNT_KEPT=1 counts only the kept rows of a verify window (the host applies them after the acceptance)
    if (route_resident_cfg().margin > 0.0f && route_resident_cfg().count && std::getenv("STRATA_COUNT_KEPT") != nullptr &&
        std::atoi(std::getenv("STRATA_COUNT_KEPT")) != 0) {
        strata::kernels::route_rows_alloc(g.n_layers, (int) ss.k);
        strata::kernels::route_rows_set_counting();
    }
    // STRATA_PICK_TRACE=<file> (measurement): the same per-row record, only read by the host
    if (route_resident_cfg().margin > 0.0f && std::getenv("STRATA_PICK_TRACE") != nullptr)
        strata::kernels::route_rows_alloc(g.n_layers, (int) ss.k);
    if (route_resident_cfg().margin > 0.0f && std::getenv("STRATA_TRACE_ADAPT") != nullptr)
        strata::kernels::route_detail_alloc();
    // STRATA_ROUTE_WEIGHT_STATS=1 (measurement, default off): the buffer for the router's weights, before any capture; off: nothing here or in the windows
    if (const char* ws = std::getenv("STRATA_ROUTE_WEIGHT_STATS"); ws != nullptr && std::atoi(ws) != 0) {
        strata::kernels::route_weight_stats_alloc((int) ss.k);
        g_wstat_k = (int) ss.k;
        g_wstat_on = strata::kernels::route_weight_stats_size() > 0;
    }
    // STRATA_RING_GPU (default on with the ring): the look-ahead as a graph node, its table (allocated here, before any graph capture)
    // STRATA_LOOKAHEAD_GPU (default on; =0 off): the same table without the ring - the GPU look-ahead warms the file tier
    // (20 Oct A/B: 48.1 -> 47.2 ms a decode window, the host's per-layer time 15.8 -> 12.6 ms: the CPU's router recompute is gone)
    // The look-ahead runs at the model's own (experts, k) whenever the router has a compiled instance for it (native_router_topk_supported).
    if (route_resident_cfg().margin > 0.0f &&
        ((std::getenv("STRATA_RING") != nullptr && std::atoi(std::getenv("STRATA_RING")) != 0 &&
          (std::getenv("STRATA_RING_GPU") == nullptr || std::atoi(std::getenv("STRATA_RING_GPU")) != 0)) ||
         (std::getenv("STRATA_LOOKAHEAD_GPU") == nullptr || std::atoi(std::getenv("STRATA_LOOKAHEAD_GPU")) != 0))) {
        if (!strata::kernels::route_pred_alloc(g.n_layers, (int) g.n_expert, (int) ss.k))
            std::fprintf(stderr, "strata verify: the look-ahead is off: no router instance for %lld experts, top-%lld\n", (long long) g.n_expert, (long long) ss.k);
    }
    // STRATA_LA_GEMV_Q8=1 (opt-in): every layer's router at 8 bits (n_layers x n_expert x n_embd bytes + n_layers x n_expert x 4 scale bytes of
    // VRAM), made here before any capture.  A layer without a bf16 router keeps no copy; the GEMV then runs bf16 for the dists that need it.
    if (la_gemv_q8_env() && strata::kernels::route_pred_active()) {
        bool ok = strata::kernels::route_pred_q8_alloc(g.n_layers, g.n_embd);
        int64_t made = 0;
        for (int64_t l = 0; ok && l < g.n_layers; ++l) {
            const LayerView vl(wt, l);
            const WeightRef* wr = vl.get("ffn_gate_inp.weight");
            if (wr == nullptr || wr->kind != WeightKind::Bf16InF32) continue;
            ok = strata::kernels::router_q8_quantize((const uint16_t*) wr->data, strata::kernels::route_pred_q8_w(l),
                                                     strata::kernels::route_pred_q8_s(l), g.n_embd, (int64_t) g.n_expert, nullptr);
            ++made;
        }
        if (ok && made > 0) cudaStreamSynchronize(nullptr);   // the copies are whole before any window reads them
        strata::kernels::route_pred_q8_set_ready(ok && made > 0);
        if (ok && made > 0)
            std::fprintf(stderr, "strata verify: STRATA_LA_GEMV_Q8: %lld layers' routers at 8 bits, %.1f MiB of VRAM\n", (long long) made,
                         (double) strata::kernels::route_pred_q8_bytes() / (1024.0 * 1024.0));
        else
            std::fprintf(stderr, "strata verify: STRATA_LA_GEMV_Q8 not on: no bf16 router to copy (or the copy was refused): the bf16 GEMV runs\n");
    }
    // STRATA_LA_MODEL=<file> (opt-in): the next-layer guess from the published linear predictors instead of the next layer's router
    // (tools/predictor: rank 0-1 found in the top 2 on 71.7% of tokens against 55.3%, in the top 4 on 89.4% against 74.4%)
    if (const char* lam = std::getenv("STRATA_LA_MODEL"); lam != nullptr && lam[0] != '\0' && strata::kernels::route_pred_active()) {
        std::string msg;
        const bool ok = strata::kernels::route_pred_model_load(lam, g.n_layers, g.n_embd, (int) g.n_expert, (int) ss.k,
                                                               strata::kernels::la_learn_model(), msg);
        std::fprintf(stderr, "strata verify: STRATA_LA_MODEL %s: %s%s\n", lam, ok ? "loaded, " : "NOT loaded (the routers stay the look-ahead): ",
                     msg.c_str());
    }
    // STRATA_LA_EDGE_SKIP (opt-in =1 since 24 Oct: under the confidence budget its skipped rank-2 reads became misses, reasoning wait 5.2 -> 11.8 s): the look-ahead's edge-skip counter, allocated before any graph capture
    if ((std::getenv("STRATA_LA_EDGE_SKIP") != nullptr && std::atoi(std::getenv("STRATA_LA_EDGE_SKIP")) != 0) && strata::kernels::route_pred_active())
        strata::kernels::route_pred_edge_skip_alloc();
    // STRATA_LA_LEARN=1 (opt-in): the look-ahead's learned correction, its buffers allocated before any graph capture
    // the learner's tables are 512 x 10 (kLaE, native_router.cu): another shape is refused here, said once, not silently skipped
    // (the learner's (experts, k) shapes are the kernels' instances: la_learn_alloc refuses any other, with the reason below)
    // hits.lookahead_idle (the engine's call from the residency: every expert in VRAM, or in VRAM or RAM, and no ring): nothing reads the picks,
    // so the learner's VRAM (about 100-170 MiB) is not taken.  It is taken when the look-ahead has a reader, or when the user turned it on (=1).
    la_learn_idle_ = hits.lookahead_idle;
    if (la_learn_idle_ && la_learn_env_on() && strata::kernels::route_pred_active())
        std::fprintf(stderr, "strata verify: look-ahead learner not allocated: nothing reads its picks (every expert in VRAM or RAM, no ring)\n");
    if (la_learn_env_on() && strata::kernels::route_pred_active() && !la_learn_idle_) {
        std::string lm;
        // the learner's visits: every step of the full schedule (no loop: one per layer, visit == layer)
        // Loop Detection: the learner learns on the plain windows, over the model's own layers (the layout loop-off learns)
        const auto full = strata::kernels::build_loop_schedule(g.n_layers, g.qsa_interval, 0, g.n_layers, strata::kernels::loop_detector_shared());
        la_visit_L_ = g.n_layers;
        int passes = 0;
        for (const auto& st : full) passes = std::max(passes, st.pass + 1);
        la_visit_of_.assign((size_t) passes * (size_t) g.n_layers, -1);
        for (size_t v = 0; v < full.size(); ++v)
            la_visit_of_[(size_t) full[v].pass * (size_t) g.n_layers + (size_t) full[v].layer] = (int) v;
        const bool ok = strata::kernels::la_learn_alloc(g.n_layers, g.n_embd, route_resident_cfg().lo, la_learn_timing_on(), lm, (int64_t) full.size());
        std::fprintf(stderr, "strata verify: STRATA_LA_LEARN: %s%s\n", ok ? "on, " : "NOT on: ", lm.c_str());
        if (ok && strata::kernels::loop_adapter().loaded() && !strata::kernels::loop_detector_shared()) la_loop_set_pairs(g.n_layers, g.qsa_interval);   // --loop-adapter: each visit learns its next step
    }
    // SPEC-capture section D (STRATA_CAPTURE=1): the router samples' writer and mapped ring, allocated before any graph capture.  Off:
    // nothing here runs, and the windows' graphs carry no capture node (cap_win is false).
    if (strata::kernels::capture_router_env_on()) {
        std::string wmsg, cmsg, amsg;
        const int act_every = strata::capture::act_every_from_env();
        const int tail = strata::capture::router_tail_from_env();
        const bool act_ok = strata::kernels::capture_act_alloc((int) g.n_layers, (int) g.n_embd, act_every, amsg);
        const bool ok = strata::capture::writer_start(strata::capture::writer_config_from_env(), wmsg) &&
                        strata::kernels::capture_router_alloc((int) g.n_expert, strata::capture::router_every_from_env(), tail, cmsg);
        std::fprintf(stderr, "strata verify: STRATA_CAPTURE router samples (every %d decode rows, top-%d of the router distribution): %s%s | activation summaries %s%s\n",
                     strata::capture::router_every_from_env(), strata::kernels::capture_router_tail(), ok ? "on" : "NOT on: ",
                     ok ? "" : (wmsg + cmsg).c_str(),
                     act_ok && strata::kernels::capture_act_active() ? "on, every " + std::to_string(act_every) + " layers, " +
                                                             std::to_string(strata::kernels::capture_act_n_captured()) + " captured"
                                                                     : "off: ",
                     amsg.c_str());
    }
    // STRATA_LA_TAIL_READ=1: its stand-in counter (the same rule: allocated before any graph capture)
    if (strata::core::la_tail_read_level() != 0 && strata::kernels::route_pred_active())
        strata::kernels::route_pred_tail_read_alloc();
    // STRATA_RING=1: the look-ahead ring's landed flags, read by the router (allocated here, before any graph capture)
    if (route_resident_cfg().margin > 0.0f && std::getenv("STRATA_RING") != nullptr && std::atoi(std::getenv("STRATA_RING")) != 0)
        strata::kernels::route_ring_alloc((size_t) (g.n_layers * g.n_expert));
    // STRATA_ROUTE_RAM_FLOOR=1: the RAM-tier table the router reads (host-mapped; FileExpertSource keeps it equal to the tier)
    if (route_resident_cfg().margin > 0.0f && strata::kernels::route_ram_floor_on())
        strata::kernels::route_cheap_alloc((size_t) (g.n_layers * g.n_expert));
    // STRATA_LA_STANDIN_READ: the landed table the router reads (stand-ins on, and the tail read that queues the candidates; allocated before any graph capture)
    if (route_resident_cfg().margin > 0.0f && strata::core::standin_read_on() && strata::core::la_tail_read_level() != 0)
        strata::kernels::route_landed_alloc((size_t) (g.n_layers * g.n_expert));
    // STRATA_FRAGILE_CTRL_EVERY: the fragile control flag, allocated here so every kernel captured after this reads it (the mask kernel too)
    // (SPEC-recheck-cheap: the row-only successor needs the flag too, so it is allocated for STRATA_RECHECK_ROW_ONLY as well)
    if (route_resident_cfg().cuts() && (route_resident_cfg().fr_ctrl_every > 0 || route_resident_cfg().recheck_row_only) &&
        !strata::kernels::route_fragile_control_alloc())
        std::fprintf(stderr, "strata: STRATA_FRAGILE_CTRL_EVERY: no host-mapped control flag, so no fragile control windows\n");
    // SPEC-recheck-gated step F: the shift cap's array and counters (before any capture, as the flag); without them nothing is capped
    if (route_resident_cfg().cap_on && !strata::kernels::route_shift_cap_alloc()) {
        route_resident_cfg().cap_on = false;
        std::fprintf(stderr, "strata: STRATA_SHIFT_CAP: no host-mapped cap array, so no shift cap\n");
    }
    // the loop's later passes launch the router's kernels with the stand-ins off too: the model's shape must be set then as well
    if (strata::kernels::loop_adapter().loaded() && !(route_resident_cfg().margin > 0.0f))
        strata::kernels::route_cfg_set_experts((int) g.n_expert, (int) g.n_expert_used);
    if (route_resident_cfg().margin > 0.0f) {
        // the one floor, in host-mapped memory the router kernel reads at every launch (so the floor can be moved between
        // windows, which a controller that follows the drive's load needs, SPEC 19.8; nothing moves it today)
        // the ranks are the model's (k-1 is the last): the default range 6-9 on a top-8 model ends at 7
        strata::kernels::route_cfg_init(strata::core::clamp_rank(route_resident_cfg().lo),
                                        // STRATA_RANK_CUTOFF=R: ranks R..k-1 are not computed at all, so no stand-in either - the stand-in range ends at rank R-1
                                        // (the read-ahead leaves those ranks unread: expert_source.cpp's warm loop; the plan skips them: the tail skip block)
                                        strata::core::rank_cutoff() > 0 && !(std::getenv("STRATA_RANK_CUTOFF_CLIP") != nullptr && std::atoi(std::getenv("STRATA_RANK_CUTOFF_CLIP")) == 0)
                                            ? std::min<int>(strata::core::clamp_rank(route_resident_cfg().hi), strata::core::rank_cutoff() - 1) : strata::core::clamp_rank(route_resident_cfg().hi),
                                        route_resident_cfg().margin,
                                        route_resident_cfg().edge, route_resident_cfg().bias, route_resident_cfg().maxrank, route_resident_cfg().want_lo, route_resident_cfg().repl_gap, route_resident_cfg().wmax,
                                        route_resident_cfg().budget, route_resident_cfg().budget_tail);
        // The router's shape: (512, 10) for Qwen3.8, (256, 8) for Qwen4-35B-A3B; anything else throws. The launchers
        // refuse to run until this is set, so it precedes every route launch and route_mask_set.
        strata::kernels::route_cfg_set_experts((int) g.n_expert, (int) g.n_expert_used);
    }
    if (route_resident_cfg().margin > 0.0f)
        std::fprintf(stderr, "strata verify: residency-biased routing ON (margin %g, ranks %d-%d, edge %g, router bias ln(1+beta) %g, stand-in within the router's first %d places, decode windows %s)\n",
                     route_resident_cfg().margin, route_resident_cfg().lo, route_resident_cfg().hi, route_resident_cfg().edge, route_resident_cfg().bias,
                     route_resident_cfg().maxrank,
                     strata::kernels::route_want_active() ? "counted from the router's own top-10 for the swap round" : "counted as routed");
    diag_verify_fn().store(&diag_active_verifier);
    for (auto& slot : g_live) {
        Verifier* none = nullptr;
        if (slot.load() == this || slot.compare_exchange_strong(none, this)) break;
    }
    release_gpu_fn().store(&release_live_verifiers);
    cudaGetDevice(&device_);   // a layer split's stage on another GPU: its streams, graphs and buffers live there
    rr_stats_ = route_resident_cfg().stats_on(device_);   // STRATA_ROUTE_RESIDENT: this GPU's counters, outside graph capture
    strata::kernels::fused_gr_check();   // once per card: which bitwise-equal hyper-connection read runs there
    strata::kernels::fused_gr_persist_init();   // opt-in STRATA_HC_PERSIST=1 (HIP)
    wt_ = &wt;
    g_ = &g;
    ss_ = &ss;
    hits_ = hits;
    head_ = head;
    max_t_ = max_t;
    // --loop-adapter, loop types 1-4 (STRATA_LOOP_TYPE): refused at start when the type is not built or unknown (type 4); the pass-1 record
    // of the core layers (a slice per core layer, a row per window row) is placed in the window carve below (loop_record_sizes, E8/C6): one
    // arena with the rest of the window's buffers, so one sizing function and one free
    if (!strata::kernels::loop_type_check(err)) return false;
    const bool skip_measure = loop_skip_mode() != SkipMode::kOff;   // STRATA_LOOP_SKIP (read once: an unknown value is reported here, once)
    if (strata::kernels::loop_adapter().loaded() && max_t > 0) {
        const int64_t cl = strata::kernels::loop_adapter().core_len();
        const OnDevice on_device(device_);
        lp_rows_ = max_t;
        // type 4 keeps each real pick's output (fp16, K x n_embd per row and core layer): core_len x rows x K x n_embd x 2 bytes
        const bool lp4 = strata::kernels::loop_keeps(strata::kernels::loop_type());
        own_learn_init(lp4);   // own-mode learner (opt-in): before the error sums below, which it needs as its objective
        // STRATA_LOOP_SUBERR (types 4 and 6, opt-in; also while the own learner runs): the stand-in shadow of the reused picks and the error
        // sums, per extra pass.  A failed allocation leaves the measurement off (the loop itself is unchanged).
        if (lp4 && (loop_suberr_env() || own_learn_on_)) {
            const size_t capw = (size_t) max_t * (size_t) ss.k;
            const size_t plan_words = (size_t) (((4 + (capw + 1) + 2 * capw + 1) & ~1ull) + 4 * capw + 16);
            const size_t sum_n = (size_t) cl * 3 * (size_t) strata::kernels::loop_adapter().extra_passes();
            lp_shid_ = nullptr;
            lp_shplan_ = nullptr;
            lp_shout_ = nullptr;
            lp_sube_ = nullptr;
            lp_slot_off_d_ = nullptr;
            // the shadow plan's slot offsets: the host table as the host plan reads it (sized arenas); null: slot * blob (uniform arenas)
            const bool sized_slots = hits.slot_off != nullptr && hits.n_slots > 0;
            if (cudaMalloc((void**) &lp_shid_, capw * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc((void**) &lp_shplan_, plan_words * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc((void**) &lp_shout_, capw * (size_t) g.n_embd * sizeof(float)) != cudaSuccess ||
                cudaMalloc((void**) &lp_sube_, sum_n * sizeof(double)) != cudaSuccess ||
                (sized_slots && (cudaMalloc((void**) &lp_slot_off_d_, (size_t) hits.n_slots * sizeof(unsigned long long)) != cudaSuccess ||
                                 cudaMemcpy(lp_slot_off_d_, hits.slot_off, (size_t) hits.n_slots * sizeof(unsigned long long),
                                            cudaMemcpyHostToDevice) != cudaSuccess))) {
                (void) cudaGetLastError();
                if (lp_shid_ != nullptr) cudaFree(lp_shid_);
                if (lp_shplan_ != nullptr) cudaFree(lp_shplan_);
                if (lp_shout_ != nullptr) cudaFree(lp_shout_);
                if (lp_sube_ != nullptr) cudaFree(lp_sube_);
                if (lp_slot_off_d_ != nullptr) cudaFree(lp_slot_off_d_);
                lp_shid_ = nullptr;
                lp_shplan_ = nullptr;
                lp_shout_ = nullptr;
                lp_sube_ = nullptr;
                lp_slot_off_d_ = nullptr;
                std::fprintf(stderr, "strata loop suberr: the measurement buffers could not be allocated (off)\n");
            } else {
                (void) cudaMemset(lp_sube_, 0, sum_n * sizeof(double));
                (void) cudaMemset(lp_shid_, 0xff, capw * sizeof(int32_t));   // -1: no stand-in (every entry is written before it is read; this is a guard)
                (void) cudaMemset(lp_shplan_, 0, plan_words * sizeof(int32_t));
                if (loop_suberr_env())   // (the printed report is the measurement's; the learner reads the sums without it)
                    loop_suberr_register(device_, lp_sube_, (int) ((size_t) cl * (size_t) strata::kernels::loop_adapter().extra_passes()),
                                         (int) cl);
            }
        }
        // STRATA_LOOP_SKIP=measure (any loaded loop type has a later pass): 3 running sums per pass index (entry, then each later pass's core
        // end; see verify.hpp lp_skip_).  A failed allocation leaves the measurement off (the loop itself is unchanged).
        if (skip_measure) {
            const size_t skip_n = 3 * (size_t) strata::kernels::loop_adapter().num_passes;
            if (cudaMalloc((void**) &lp_skip_, skip_n * sizeof(double)) != cudaSuccess) {
                (void) cudaGetLastError();
                lp_skip_ = nullptr;
                std::fprintf(stderr, "STRATA_LOOP_SKIP measure: the measurement buffer could not be allocated (off)\n");
            } else {
                (void) cudaMemset(lp_skip_, 0, skip_n * sizeof(double));
                loop_skip_register(lp_skip_, strata::kernels::loop_adapter().num_passes);
            }
        }
        // STRATA_LOOP_SKIP=measure, per-row signals (loop_own_row_* in loop_adapter.hpp): one row each for the own-delta sizes (own mode's launches
        // write it through the store's attachment) and the router margin (written by the window's own launch).  A failed allocation leaves these
        // off; the sums above are unchanged.
        if (skip_measure && lp_skip_ != nullptr) {
            const int P = strata::kernels::loop_adapter().extra_passes();
            const size_t row_n = 4 * (size_t) P * (size_t) max_t * 3;
            if (cudaMalloc((void**) &lp_row_, row_n * sizeof(double)) != cudaSuccess) {
                (void) cudaGetLastError();
                lp_row_ = nullptr;
                std::fprintf(stderr, "STRATA_LOOP_SKIP measure: the per-row buffer could not be allocated (off)\n");
            } else {
                (void) cudaMemset(lp_row_, 0, row_n * sizeof(double));
                if (strata::kernels::loop_own()) strata::kernels::loop_own_row_attach(lp_row_, (int) max_t, P);
            }
        }
        // STRATA_LOOP_SKIP=on / STRATA_LOOP_MORE=on: the buffers of the per-window pass choice (verify.hpp seg_*).  One mapped block (the thresholds
        // [kSegMax] floats, the readouts' row margins [kSegMax][8] floats and argmax ids [kSegMax][8] ints), the window's change triples (logged
        // for comparison with the old rule), and the K/V rows each core QSA layer's last run pass leaves for the fill of the passes not run.  A
        // failed allocation leaves the choice off (every window runs every pass, as before).
        if (lp_skip_ != nullptr && (loop_skip_mode() == SkipMode::kOn || loop_more_on())) {
            const strata::kernels::LoopAdapter& la = strata::kernels::loop_adapter();
            const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
            const int64_t core_q = la.core_end / I - la.core_start / I;   // QSA layers (l % I == I - 1) inside [core_start, core_end)
            const size_t kv_floats = (size_t) std::max<int64_t>(core_q, 1) * 2 * (size_t) max_t * (size_t) g.n_head_kv * (size_t) g.head_dim;
            void* hm = nullptr;
            void* dm = nullptr;
            bool ok = mapped((size_t) kSegMax * 4 + 2 * (size_t) kSegMax * 8 * 4 + 64, &hm, &dm) &&
                      cudaMalloc((void**) &seg_acc_, 3 * (size_t) kSegMax * sizeof(double)) == cudaSuccess &&
                      cudaMalloc((void**) &seg_kv_, kv_floats * sizeof(float)) == cudaSuccess;
            for (int k = 0; ok && k < 3; ++k)   // (the timing events of the chain's graphs: pass graph, fin graph, each start and stop)
                for (int j = 0; ok && j < kSegMax; ++j)
                    for (int e = 0; ok && e < 2; ++e) ok = cudaEventCreate(&seg_ev_[k][j][e]) == cudaSuccess;
            if (!ok) {
                (void) cudaGetLastError();
                if (hm != nullptr) cudaFreeHost(hm);
                if (seg_acc_ != nullptr) cudaFree(seg_acc_);
                if (seg_kv_ != nullptr) cudaFree(seg_kv_);
                for (auto& k : seg_ev_)
                    for (auto& j : k)
                        for (auto& e : j)
                            if (e) { cudaEventDestroy(e); e = nullptr; }
                seg_acc_ = nullptr;
                seg_kv_ = nullptr;
                std::fprintf(stderr, "strata loop: the per-window pass choice's buffers could not be allocated (every window runs every pass)\n");
            } else {
                (void) cudaMemset(seg_acc_, 0, 3 * (size_t) kSegMax * sizeof(double));
                (void) cudaMemset(seg_kv_, 0, kv_floats * sizeof(float));
                auto* h = (uint8_t*) hm;
                auto* d = (uint8_t*) dm;
                seg_thr_h_ = (float*) h;
                seg_gap_h_ = (float*) (h + 4 * kSegMax);       seg_gap_d_ = (float*) (d + 4 * kSegMax);
                seg_top1_h_ = (int32_t*) (h + 36 * kSegMax);   seg_top1_d_ = (int32_t*) (d + 36 * kSegMax);
                for (int j = 0; j < kSegMax; ++j) seg_thr_h_[j] = NAN;   // never stop until the learner has a threshold
                for (int i = 0; i < kSegMax * 8; ++i) { seg_gap_h_[i] = NAN; seg_top1_h_[i] = -2; }
            }
        }
    }
    sampling_.greedy = true;      // a fresh verifier samples greedily until set_sampling says otherwise
    sampling_.temperature = 0.0f;
#if defined(STRATA_GPU_METAL)
    if (metal_ == nullptr) metal_ = strata::metal_engine::window_create();
    return strata::metal_engine::window_init(metal_, g, ss, max_t, ss.qsa_states[ss.qsa_primary()].max_cells, &n_vocab_,
                                             err);
#endif
    if (max_t < 2 || max_t > strata::kernels::kVerifyMaxT || max_t > strata::kernels::cpu::MAXT) {
        err = "verify: the window must hold 2.." + std::to_string(strata::kernels::kVerifyMaxT) + " tokens";
        return false;
    }
    // d_res is set only when a profile is loaded (graph_hits: no profile, or no_pool, leaves it null); checked first, so a
    // run without a profile is told about the profile even when its cache is off too
    if (hits.d_res == nullptr) {
        err = "verify: needs a profile-filled VRAM expert tier, and this run has no --expert-profile - start it with "
              "--expert-profile (a profile.bin) and --expert-cache; the verify windows need that tier";
        return false;
    }
    // cache_base is null when the expert cache is off (--expert-cache 0, or --expert-cache auto found no VRAM for it)
    if (hits.cache_base == nullptr) {
        err = "verify: no VRAM was left for the profile-filled expert tier (--expert-cache auto) - the 'no VRAM is left "
              "for the expert cache' line above says how much is short and what makes room (a smaller --max-context, "
              "--kv q4_0, setup --draft-vocab en, images on the CPU)";
        return false;
    }
    if (hits.blob <= 0) {
        err = "verify: no VRAM was left for the profile-filled expert tier (--expert-cache auto) - the 'no VRAM is left "
              "for the expert cache' line above says how much is short and what makes room (a smaller --max-context, "
              "--kv q4_0, setup --draft-vocab en, images on the CPU)";
        return false;
    }
    std::string why;
    if (!layer_verify_compatible(why)) {
        err = "verify: " + why + " (the verify window reproduces the default native decode path)";
        return false;
    }
    if (!strata::kernels::fused_gr_supported(g.n_embd, g.hc, g.hc_lr) || ss.k != g.n_expert_used || !strata::kernels::route_k_supported((int) ss.k) || g.ssm_state_size != 128 ||
        g.ssm_d_conv != 4) {
        err = "verify: geometry differs from the artifact's";
        return false;
    }
    if (le_ < 0) le_ = g.n_layers;
    if (lb_ < 0 || lb_ >= le_ || le_ > g.n_layers || (lb_ > 0 && hand_in_ == nullptr) ||
        (le_ < g.n_layers && hand_out_ == nullptr)) {
        err = "verify: the stage's layer range or its hand-off buffers are wrong";
        return false;
    }
    if (cyclic()) {
        bool ok_c = !cyc_visits_.empty() && cyc_out_.size() == cyc_visits_.size();
        for (size_t j = 0; ok_c && j < cyc_visits_.size(); ++j) {
            const auto& v = cyc_visits_[j];
            ok_c = !v.steps.empty() && (v.embed || hand_in_ != nullptr) && (v.head || cyc_out_[j] != nullptr);
            for (const auto& s : v.steps) ok_c = ok_c && s.layer >= lb_ && s.layer < le_;
        }
        if (!ok_c) { err = "verify: the cyclic split's visits or their hand-off buffers are wrong"; return false; }
    }
    sched_ = strata::kernels::build_loop_schedule(g.n_layers, g.qsa_interval, lb_, le_);
    plain_sched_ = strata::kernels::build_loop_schedule(g.n_layers, g.qsa_interval, lb_, le_, true);
    const WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) { err = "verify: output.weight is missing"; return false; }
    n_vocab_ = wo->ne1;

    const strata::kernels::QsaShapes s = shapes_of(g);
    cap_ = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    max_blocks_ = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    attn_scratch_floats_ = (int64_t) strata::kernels::qsa_decode_attn_scratch_floats(cap_, s);

    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) ss.k;
#if defined(STRATA_HAVE_DFLASH2)
    // DFlash2 taps (set_taps): [max_t][taps][n_embd] floats on this card.  Off (no set_taps): nothing is allocated and no layer records a tap.
    if (!tap_req_.empty() && tap_block_ && lb_ == 0 && le_ == g.n_layers) {
        tap_layers_.clear();
        // a tap id names the block input of the layer after it (upstream core/tap_plan.hpp layer_of, BlockInput: requested + 1; the
        // RadixArk/Qwen4 pack's ids 19..35 read the inputs of layers 20..36).  The id must leave a layer after it: id < n_layers - 1.
        for (int l : tap_req_) if (l >= 0 && l < g.n_layers - 1) tap_layers_.push_back(l + 1);
        tap_slot_.assign((size_t) g.n_layers, -1);
        for (size_t i = 0; i < tap_layers_.size(); ++i) tap_slot_[(size_t) tap_layers_[i]] = (int) i;
        const size_t nt = tap_layers_.size();
        if (nt == 0 || cudaMalloc((void**) &tap_dev_, (size_t) T * nt * (size_t) N * 4) != cudaSuccess) {
            err = "verify: the DFlash2 tap buffer could not be allocated";
            return false;
        }
        tap_on_ = true;
    }
#endif
    const uint64_t C = (uint64_t) g.ssm_conv_channels, ZV = (uint64_t) g.ssm_value_dim, HV = (uint64_t) g.ssm_v_heads;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t IQ = (uint64_t) g.idx_q_heads, ID = (uint64_t) g.idx_key_dim;
    // the state rows of each kind: one per visit of that kind (no loop: the plain layer count)
    const uint64_t nG = (uint64_t) strata::kernels::loop_visit_count(strata::kernels::LoopStateKind::kGdn, g.qsa_interval, 0, g.n_layers);
    const uint64_t nQ = (uint64_t) strata::kernels::loop_visit_count(strata::kernels::LoopStateKind::kQsa, g.qsa_interval, 0, g.n_layers);
    const uint64_t HS = (uint64_t) strata::kernels::NG_HIST * HC * N;
    const uint64_t TS = (uint64_t) (s.idx_block - 1) * ID;
    const int max_in = (int) std::max<uint64_t>(std::max<uint64_t>(N, ZV), NH * HD);

    // ---- latent MoE (latent-experts branch): a pack whose experts run in a latent space.  Everything comes from the pack's layout and the
    // session-level LatentTab (core/latent_tab.hpp), which the engine loads before the expert cache is sized; no constant of a model or a card.
    {
        const auto& lay0 = strata::kernels::cpu::expert_layout();
        latent_ = lay0.native && lay0.latent;
        // --loop-adapter with latent experts (E14): the D stage's doorbell and the CPU share's wait count the visit (the plan step), so a
        // later pass's visit of a layer waits for its own D rows (latent_visit_current); the weights and the scratch are per layer / per step
        if (latent_) {
            const strata::core::LatentShared& li = strata::core::latent_shared_info();
            if (strata::core::latent_shared_d() == nullptr || strata::core::latent_shared_u() == nullptr || li.labels_dev == nullptr ||
                li.groups <= 0) {
                err = "verify: this pack's experts are latent, and the session's latent D/U tables are not loaded (the engine loads them before the verifier)";
                return false;
            }
            if (lay0.expert_embd % 32 != 0 || (int64_t) N != g.n_embd) { err = "verify: a latent width that is not a multiple of 32"; return false; }
            lat_fmt_ = li.fmt;
            lat_G_ = li.groups;
            lat_ELL_ = lay0.expert_embd;
            lat_E_ = lay0.n_expert;
            lat_d_layer_ = li.d_layer_bytes;
            lat_u_layer_ = li.u_layer_bytes;
            lat_d_ = strata::core::latent_shared_d();
            lat_u_ = strata::core::latent_shared_u();
            lat_labels_dev_ = li.labels_dev;
            lat_u_packed_ = li.u_packed;
            {   // STRATA_LATENT_STANDIN_GROUP: 0 (default) counts the stand-ins that cross groups, 1 forbids them
                const char* gv = std::getenv("STRATA_LATENT_STANDIN_GROUP");
                const char* gb = std::getenv("STRATA_LATENT_STANDIN_GROUP_BONUS");   // logits; > 0: the soft preference (mode 2)
                const float bonus = gb != nullptr ? (float) std::atof(gb) : 0.0f;
                const int mode = gv != nullptr ? std::atoi(gv) : (bonus > 0.0f ? 2 : 0);
                strata::kernels::route_group_set(li.labels_dev, mode, bonus);
            }
        }
    }
    // STRATA_LOOP_STOPP (opt-in, measurement only): the stop ids and the per-row stop probabilities, mapped (read after the window's sync)
    stopp_on_ = false;
    if (loop_stopp_env()) {
        if (mapped(16 * 4, (void**) &h_stopid_, (void**) &m_stopid_) && mapped(T * 4, (void**) &h_stopp_, (void**) &m_stopp_)) {
            stopp_on_ = true;
            static const bool reg = [] {
                std::atexit(loop_stopp_report);
                return true;
            }();
            (void) reg;
        } else {
            std::fprintf(stderr, "strata loop stopp: the mapped buffers could not be allocated (off)\n");
        }
    }
    // ---- mapped staging
    bool ok = mapped(T * 4, (void**) &h_tok_, (void**) &m_tok_) &&
              mapped(T * strata::kernels::kStepCount * 4, (void**) &h_step_, (void**) &m_step_) &&
              mapped(T * (NH + NKV + IQ) * 4, (void**) &h_pos_, (void**) &m_pos_) &&
              mapped((2 + T) * 4 + 16, (void**) &h_commit_, (void**) &m_commit_) &&
              mapped(T * N * 4, (void**) &h_ple_, (void**) &m_ple_) &&
              mapped(T * 4 + 16, (void**) &h_out_, (void**) &m_out_) &&
              mapped((size_t) strata::kernels::kVerifyMaxT * strata::kernels::kNonfiniteBlocks * 4, (void**) &h_nf_,
                     (void**) &m_nf_) &&
              mapped(T * N * 4, (void**) &h_x_, (void**) &m_x_) &&
              mapped(T * K * 4, (void**) &h_ids_, (void**) &m_ids_) &&
              mapped(T * K * 4, (void**) &h_w_, (void**) &m_w_) &&
              (!cold_capture_on() || mapped(T * K * 4, (void**) &h_cand_, (void**) &m_cand_)) &&   // STRATA_CAPTURE: the stand-in candidates (off: none)
              mapped(64, (void**) &h_seq_, (void**) &m_seq_) &&
              mapped(64, (void**) &h_flag_, (void**) &m_flag_) &&
              mapped(64, (void**) &h_flagA_, (void**) &m_flagA_) &&
              mapped(64, (void**) &h_flagB_, (void**) &m_flagB_) &&
              mapped(64, (void**) &h_plan_err_, (void**) &m_plan_err_) &&
              mapped(T * K * N * 4, (void**) &h_ymiss_, (void**) &m_ymiss_);
    if (!ok) { err = "verify: mapped staging allocation failed"; return false; }
    // STRATA_ROUTER_TRACE_SCORES (opt-in): the router's top-N per row, host-mapped like the picks; nothing is allocated when it is off
    rs_n_ = strata::core::router_trace_scores_n();
    if (rs_n_ > 0 && g.n_expert != 256 && g.n_expert != 512) {
        std::fprintf(stderr, "strata: STRATA_ROUTER_TRACE_SCORES: no kernel for %lld experts (256 and 512 only): off\n", (long long) g.n_expert);
        rs_n_ = 0;
    }
    if (rs_n_ > 0 && !(mapped((size_t) T * (size_t) rs_n_ * 2, (void**) &h_rs_ids_, (void**) &m_rs_ids_) &&
                       mapped((size_t) T * (size_t) rs_n_ * 4, (void**) &h_rs_lg_, (void**) &m_rs_lg_))) {
        err = "verify: router scores allocation failed";
        return false;
    }
    // STRATA_ATTNW_DECODE=M (stage 1, recording only; docs/DESIGN-router.md 16.7): nothing is allocated when it is off.  Refused with one line
    // (the switch is then off) for KV streaming or a ring, the split attention, or a chunk variant the window does not cover.
    aw_M_ = strata::core::router_trace_attnw_decode_m();
    if (aw_M_ > 0) {
        aw_shapes_ = shapes_of(g);
        aw_layers_ = (int) g.n_layers;
        const char* why = nullptr;
        for (int64_t i = ss.qsa_ord0; i < ss.qsa_ord0 + ss.qsa_alloc; ++i)   // the allocated QSA states (global ordinals)
            if (ss.qsa_states[i].kv_mode != 0) why = "KV streaming or a ring keeps the cells elsewhere (cell id == position is not guaranteed)";
        const char* spl = std::getenv("STRATA_QSA_SPLIT_ATTN");
        if (why == nullptr && spl != nullptr && std::atoi(spl) != 0) why = "STRATA_QSA_SPLIT_ATTN selects the split attention (not covered)";
        if (why == nullptr)
            why = strata::kernels::qsa_decode_attn_window_refusal(qsa_attn_pools(ss.qsa_states[(size_t) ss.qsa_primary()]), aw_shapes_, aw_M_);
        if (why != nullptr) {
            std::fprintf(stderr, "strata: STRATA_ATTNW_DECODE=%lld: off: %s\n", (long long) aw_M_, why);
            aw_M_ = 0;
        } else {
            aw_have_.assign((size_t) aw_layers_, 0);
            if (!mapped((size_t) aw_layers_ * (size_t) max_t_ * (size_t) aw_M_ * 4, (void**) &h_aw_, (void**) &m_aw_) ||
                !mapped((size_t) aw_layers_ * (size_t) max_t_ * 4, (void**) &h_aw_pos_, (void**) &m_aw_pos_)) {
                err = "verify: decode window allocation failed";
                return false;
            }
        }
    }
    if (g_dbg_sums && !mapped((size_t) g.n_layers * 2 * max_t_ * 8, (void**) &h_dbg_, (void**) &m_dbg_)) {
        err = "verify: mapped debug sums allocation failed";
        return false;
    }
    if (latent_ && (!mapped(T * (uint64_t) lat_G_ * (uint64_t) lat_ELL_ * 4, (void**) &h_latxl_, (void**) &m_latxl_) ||
                    !mapped(64, (void**) &h_xlseq_, (void**) &m_xlseq_))) {
        err = "verify: mapped latent staging allocation failed";
        return false;
    }
    if (bal_ != nullptr) {   // set_pcie_balance: four stamp words per (step, group)
        const size_t bal_n = std::max<size_t>((size_t) g.n_layers,
                                              strata::kernels::build_loop_schedule(g.n_layers, g.qsa_interval, lb_, le_).size());
        if (!mapped(bal_n * 2 * 4 * 8, (void**) &h_bal_, (void**) &m_bal_)) {
            err = "verify: mapped balance stamps allocation failed";
            return false;
        }
        bal_p_.assign(bal_n * 2, 0.0);
        bal_nc_.assign(bal_n * 2, 0);
        bal_np_.assign(bal_n * 2, 0);
        bal_ok_.assign(bal_n * 2, 0);
        bal_->on = true;
    }
    // the GPU plan: counts(4) | start(cap+1) | dst(cap) | tok(cap) | pad | ptr(cap u64) | ptr2(cap u64) | start2(cap+1)
    {
        const int64_t cap = (int64_t) (T * K);
        const int64_t i32 = 4 + (cap + 1) + cap + cap;
        const int64_t ptr_off = (i32 + 1) & ~1ll;
        // even: the second group's plan starts plan_i32_ + 16 words in, and its u64 pointers must stay 8-byte aligned (T*K odd -
        // an odd K - made the stride odd: a misaligned-address fault)
        plan_i32_ = (ptr_off + 4 * cap + (cap + 1) + 1 + 1) & ~1ll;
        if (!mapped((size_t) plan_i32_ * 4 * 2 + 64, (void**) &h_plan_, (void**) &m_plan_)) {
            err = "verify: mapped plan allocation failed";
            return false;
        }
        sink_.counts = h_plan_;
        sink_.start = h_plan_ + 4;
        sink_.dst = sink_.start + cap + 1;
        sink_.tok = sink_.dst + cap;
        sink_.ptr = (unsigned long long*) (h_plan_ + ptr_off);
        sink_.ptr2 = sink_.ptr + cap;
        sink_.start2 = h_plan_ + ptr_off + 4 * cap;
        sink_.cap = cap;
        sink_.publish = &Verifier::publish_plan;
        sink_.fetch = &Verifier::fetch_dma;
        sink_.ctx = this;
    }

    // ---- the device arena: the same sequence counted, then carved
    auto carve = [&](Bump& b) {
        tok_ = b.take<int32_t>(T); step_ = b.take<int32_t>(T * strata::kernels::kStepCount);
        pos_ = b.take<int32_t>(T * (NH + NKV + IQ)); commit_ = b.take<int32_t>(2 + T);
        ple_ = b.take<float>(T * N); emb_ = b.take<float>(T * N); R_ = b.take<float>(T * HC * N);
        if (strata::kernels::loop_adapter().loaded()) {
            // E9, C5: the two checkpoints every later visit reads (the entry's and the mixer's residuals); R_m0 (the first pass's output) only
            // with LoopCD, the only reader; the GDN A/B gate buffers only when some visit has a GDN A or B LoRA (the step writes them only then)
            R_anchor_ = b.take<float>(T * HC * N);
            R_mprev_ = b.take<float>(T * HC * N);
            R_m0_ = strata::kernels::loop_adapter().cd_omega != 0.0f ? b.take<float>(T * HC * N) : nullptr;
            bool gdn_ab_used = false;
            for (int p = 0; p < strata::kernels::loop_adapter().num_passes && !gdn_ab_used; ++p)
                for (int64_t l = 0; l < g.n_layers && !gdn_ab_used; ++l)
                    gdn_ab_used = strata::kernels::loop_adapter().has_lora(p, l, strata::kernels::LoopTarget::kGdnA) ||
                                  strata::kernels::loop_adapter().has_lora(p, l, strata::kernels::LoopTarget::kGdnB);
            // a user adapter's GDN a/b pair (proj_lora) takes the same scratch
            gdn_ab_used = gdn_ab_used || strata::kernels::proj_lora_has_any_layer(strata::kernels::LoopTarget::kGdnA) ||
                          strata::kernels::proj_lora_has_any_layer(strata::kernels::LoopTarget::kGdnB);
            ab_alpha_ = gdn_ab_used ? b.take<float>(T * HV) : nullptr;
            ab_beta_ = gdn_ab_used ? b.take<float>(T * HV) : nullptr;
            // E8, C6: the pass-1 record (the loop types; a keep type adds the real outputs and the reuse map) is placed here with the rest
            // of the window, so its sizes come from loop_record_sizes and its free is the arena's.  No loop: none of it is taken.
            const bool lp_keeps = strata::kernels::loop_keeps(strata::kernels::loop_type());
            const LoopRecordSizes rs = loop_record_sizes((uint64_t) strata::kernels::loop_adapter().core_len(), T, (uint64_t) ss.k, N, lp_keeps);
            lp_orig_ = b.take<int32_t>(rs.orig);
            lp_sub_ = b.take<uint16_t>(rs.sub);
            lp_cnt_ = b.take<unsigned long long>(rs.cnt);
            lp_rec_ = lp_keeps ? b.take<uint16_t>(rs.rec) : nullptr;
            lp_reuse_ = lp_keeps ? b.take<int32_t>(rs.reuse) : nullptr;
            lp_enc_ = lp_keeps ? b.take<int32_t>(rs.enc) : nullptr;
        } else {   // no loop: a user adapter's GDN a/b pair still needs the gate scratch (none otherwise, as before)
            const bool user_ab = strata::kernels::proj_lora_has_any_layer(strata::kernels::LoopTarget::kGdnA) ||
                                 strata::kernels::proj_lora_has_any_layer(strata::kernels::LoopTarget::kGdnB);
            ab_alpha_ = user_ab ? b.take<float>(T * HV) : nullptr;
            ab_beta_ = user_ab ? b.take<float>(T * HV) : nullptr;
        }
        mixed_ = b.take<float>(T * N); bo_ = b.take<float>(T * N);
        inj_ = b.take<float>(T * HC); inj2_ = b.take<float>(T * HC);
        lo_ = b.take<float>(T * (uint64_t) g.hc_lr); rs_ = b.take<float>(T * HC); xn_ = b.take<float>(T * HC * N);
        xq_ = b.take<uint8_t>(strata::kernels::native_q8_1_bytes(max_in, (int) T));
        sh_xq_ = b.take<uint8_t>(strata::kernels::native_q8_1_bytes(max_in, (int) T));
        xil_ = b.take<uint8_t>(strata::kernels::native_q8_1_il_bytes(max_in, 4));
        qkv_L_ = b.take<float>(nG * T * C); h_L_ = b.take<float>(nG * T * C);
        gate_L_ = b.take<float>(nG * T * HV); beta_L_ = b.take<float>(nG * T * HV);
        z_ = b.take<float>(T * ZV); y_ = b.take<float>(T * ZV); y_dummy_ = b.take<float>(T * ZV);
        qfull_ = b.take<float>(T * NH * 2 * HD); qcur_ = b.take<float>(T * NH * HD);
        kcur_ = b.take<float>(T * NKV * HD); vcur_ = b.take<float>(T * NKV * HD);
        idx_raw_L_ = b.take<float>(nQ * T * ID); qidx_ = b.take<float>(T * IQ * ID);
        scores_ = b.take<float>(T * (uint64_t) max_blocks_); sel_ = b.take<int32_t>(T * (uint64_t) cap_);
        attn_ = b.take<float>(T * NH * HD); attn32_ = b.take<float>(T * NH * HD);
        attn_scratch_ = b.take<float>(T * (uint64_t) attn_scratch_floats_);
        tail_snap_ = b.take<float>(nQ * TS);
        // STRATA_DRAFT_TRACE (one GPU, the whole model): nothing is taken otherwise, so the arena is unchanged and dtr_ stays null
        dtr_ = draft_trace_on() && lb_ == 0 && le_ >= g.n_layers ? b.take<float>((uint64_t) draft_trace().layers.size() * T * HC * N)
                                                                 : nullptr;
        logits_ = b.take<float>(T * (uint64_t) g.n_expert); w_ = b.take<float>(T * K); ids_ = b.take<int32_t>(T * K);
        // --state-gate: the raw top-1 of each layer and row (device [n_layers][kVerifyMaxT]); one stage only, where every layer is this verifier's
        rt_on_ = rt_req_ && max_t <= strata::kernels::kVerifyMaxT && g.n_layers > 0 && lb_ == 0 && le_ >= g.n_layers;
        rt_top1_ = rt_on_ ? b.take<int32_t>((uint64_t) g.n_layers * strata::kernels::kVerifyMaxT) : nullptr;
        shared_ = b.take<float>(T * N); parts_ = b.take<float>(T * K * N); hit_out_ = b.take<float>(T * K * N);
        hit_slot_ = b.take<int32_t>(T * K); hit_dst_ = b.take<int32_t>(T * K); hit_count_ = b.take<int32_t>(4);
        plan_ = b.take<int32_t>(2 * ((uint64_t) plan_i32_ + 16));
        // the PCIe share's staging: taken only when an expert can miss (VerifyHits::all_in_vram: every expert in VRAM, nothing to copy)
        staging_ = hits.all_in_vram ? nullptr : b.take<uint8_t>((uint64_t) kStagingBlobs * strata::kernels::cpu::expert_layout().max_blob);
        hit_xq_ = b.take<uint8_t>(T * (N / 32) * 34); hit_xs_ = b.take<float>(T * (N / 32));
        nat_xq_ = b.take<uint8_t>(T * (N / 32) * 36);
        hit_scratch_ = b.take<uint8_t>(std::max<uint64_t>(
            strata::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff),
            strata::kernels::native_expert_scratch_bytes((int64_t) (T * K), latent_ ? strata::kernels::cpu::expert_layout().expert_ff : g.n_ff)));
        head_mixed_ = b.take<float>(T * N); head_inj_ = b.take<float>(HC);
        sh_bf16_ = b.take<uint16_t>(T * N); sh_gate_ = b.take<float>(T * (uint64_t) g.n_ff);
        sh_up_ = b.take<float>(T * (uint64_t) g.n_ff); sh_g_ = b.take<float>(T + 4);
        head_logits_ = b.take<float>(T * (uint64_t) n_vocab_);
        dyn_gap_ = b.take<float>(route_resident_cfg().dyn_on || route_resident_cfg().cuts() ? T : 0);   // STRATA_ROUTE_BUDGET_DYN, STRATA_FRAGILE_RECHECK
        dyn_top1_ = b.take<int32_t>(route_resident_cfg().dyn_on || route_resident_cfg().fragile_on ? T : 0);   // the rows' top-1 ids (the flips' argmax)
        // QDH demand gate: the head's entropy per row (STRATA_QDH_ROW set; the launch is recorded only when a row is gated)
        const char* qdh_env = std::getenv("STRATA_QDH_ROW");
        const bool gate_arena = qdh_env != nullptr && qdh_env[0] != '\0';
        gate_ent_ = b.take<float>(gate_arena ? T : 0);
        if (!gate_arena) gate_ent_ = nullptr;
        row_shift_ = b.take<float>(route_resident_cfg().cuts() ? T : 0);   // STRATA_FRAGILE_RECHECK: the stand-ins' moves per row (decode windows)
        // a zero-size take returns the NEXT buffer's address (Bump::take), not null: a switched-off feature must hold no pointer, or
        // a kernel that tests it for null writes into that buffer (row_shift_ into arg_scratch_ broke every token with the re-check off)
        if (!(route_resident_cfg().dyn_on || route_resident_cfg().cuts())) { dyn_gap_ = nullptr; dyn_top1_ = nullptr; }
        if (!route_resident_cfg().cuts()) row_shift_ = nullptr;
        // STRATA_MASK=learn (opt-in): the replaced picks of each decode row and the cut row's first-pass logits; the whole model on one GPU
        const bool mlr_on = mask_learn_seeded() && route_resident_cfg().fragile_on && route_resident_cfg().margin > 0.0f && lb_ == 0 &&
                            le_ >= g.n_layers;   // (any expert count and top-k the route config takes: the learner's tables are [layer][ne])
        uint32_t* mev_raw = b.take<uint32_t>(mlr_on ? (sizeof(strata::kernels::MaskEvs) + 3) / 4 : 0);
        mev_ = mlr_on ? reinterpret_cast<strata::kernels::MaskEvs*>(mev_raw) : nullptr;
        mlr_logit0_ = b.take<float>(mlr_on ? (uint64_t) n_vocab_ : 0);
        mlr_kl_ = b.take<float>(mlr_on ? 1 : 0);
        if (!mlr_on) { mlr_logit0_ = nullptr; mlr_kl_ = nullptr; }
        // STRATA_STANDIN_LEARN (opt-in): the whole model on one GPU, the flip re-check and route-resident on; else nothing is taken
        // (the pair tables are [layer][expert][stand-in] at the model's expert count: any count the route config takes, any compiled k)
        const bool lrn_on = standin_learn_env() && route_resident_cfg().fragile_on && route_resident_cfg().margin > 0.0f && lb_ == 0 &&
                            le_ >= g.n_layers && g.n_expert >= 1 && g.n_expert <= strata::core::subfit_learn::kMaxExperts &&
                            strata::kernels::route_k_supported((int) ss.k);
        const uint64_t NEx = (uint64_t) g.n_expert;   // the pair tables' side (the router's expert count, not a fixed 512)
        lrn_c_ = b.take<float>(lrn_on ? (uint64_t) g.n_layers * NEx * NEx : 0);
        lrn_rec_ = b.take<int32_t>(lrn_on ? T * 4 : 0);
        lrn_ys_ = b.take<float>(lrn_on ? T * N : 0);
        lrn_ye_ = b.take<float>(lrn_on ? N : 0);
        lrn_gate_ = b.take<int32_t>(lrn_on ? 8 : 0);
        // STRATA_SUBFIT_LOG=1 (opt-in): the stand-in rows' layer inputs and row 0's probe buffers (K = the router's k); nothing else is taken
        const bool sp_on = lrn_on && subfit_log_env_on();
        const uint64_t spL = (uint64_t) g.n_layers;
        // STRATA_SUBFIT_LEARN=1 (opt-in, stage 2): the layer input of each stand-in row too (the learner's x); off: nothing extra is taken
        x_on_ = lrn_on && (sp_on || subfit_learn_env_on());
        lrn_x_ = b.take<float>(x_on_ ? (uint64_t) T * N : 0);
        sp_.x = b.take<float>(sp_on ? spL * N : 0);
        sp_.y = b.take<float>(sp_on ? spL * K * N : 0);
        sp_.w = b.take<float>(sp_on ? spL * K : 0);
        sp_.flag = b.take<int32_t>(sp_on ? spL * K : 0);
        sp_.pre = b.take<int32_t>(sp_on ? spL * K : 0);
        sp_.clean = b.take<int32_t>(sp_on ? spL : 0);
        sp_on_ = sp_on;
        sp_every_ = strata::core::subfit::probe_every_env(std::getenv("STRATA_SUBFIT_PROBE_EVERY"));
        if (!sp_on) sp_ = strata::kernels::SubfitProbeBufs{};
        if (!x_on_) lrn_x_ = nullptr;
        // SPEC-substitute-fit stage 2: the apply's orig / flag rows and the device tables, only with STRATA_SUBFIT_APPLY set (not off)
        const bool sub_on = lrn_on && subfit_apply_env_on();
        sub_orig_ = b.take<int16_t>(sub_on ? T * K : 0);
        sub_flag_ = b.take<uint8_t>(sub_on ? T * K : 0);
        sub_on_ = false;
        sub_mode_ = 0;
        if (sub_on && strata::kernels::route_shift_cap_alloc()) {
            const int rk = strata::core::subfit_learn::rank_env(std::getenv("STRATA_SUBFIT_RANK"));
            if (cudaMemset(sub_orig_, 0xff, (size_t) T * K * sizeof(int16_t)) == cudaSuccess && cudaMemset(sub_flag_, 0, (size_t) T * K) == cudaSuccess &&
                strata::kernels::subfit_tables_alloc(sub_tab_, (int) g.n_layers, strata::core::subfit_learn::kMaxFitted, (int) N, rk, (int) g.n_expert)) {
                sub_on_ = true;
                sub_mode_ = subfit_apply_mode_env();
                if (sub_tab_.host_bytes > 0)
                    std::fprintf(stderr, "strata: STRATA_SUBFIT_APPLY: %.1f MiB of the correction tables in pinned host memory (kept out of VRAM: the window graphs need its margin)\n",
                                 (double) sub_tab_.host_bytes / 1048576.0);
                g_sub_apply_on = true;
            } else if (sub_orig_ != nullptr) {   // (the sizing pass has no arena: nothing to report there)
                std::fprintf(stderr, "strata: STRATA_SUBFIT_APPLY: no device tables, so no correction applied\n");
            }
        }
        if (!sub_on_) { sub_orig_ = nullptr; sub_flag_ = nullptr; }
        // SPEC-substitute-fit shadow samples (the learner on, STRATA_SUBFIT_SHADOW > 0, default 64): nothing taken otherwise
        const int shd_cap = (x_on_ && subfit_learn_env_on())
                                ? strata::core::subfit_shadow::per_cut_env(std::getenv("STRATA_SUBFIT_SHADOW")) : 0;
        shd_list_ = b.take<int32_t>(shd_cap > 0 ? T * (uint64_t) shd_cap * 4 : 0);
        shd_n_ = b.take<uint32_t>(shd_cap > 0 ? T : 0);
        shd_ids_ = b.take<int32_t>(shd_cap > 0 ? spL * K : 0);
        shd_x_ = b.take<float>(shd_cap > 0 ? spL * N : 0);
        shd_y_ = b.take<float>(shd_cap > 0 ? spL * K * N : 0);
        shd_cap_ = shd_cap;
        shd_on_ = shd_cap > 0;
        if (!shd_on_) { shd_list_ = nullptr; shd_n_ = nullptr; shd_ids_ = nullptr; shd_x_ = nullptr; shd_y_ = nullptr; }
        lrn_pe_ = b.take<float>(lrn_on && standin_balance_env() ? (uint64_t) g.n_layers * NEx * NEx : 0);
        if (!(lrn_on && standin_balance_env())) lrn_pe_ = nullptr;
        if (!lrn_on) { lrn_c_ = nullptr; lrn_rec_ = nullptr; lrn_ys_ = nullptr; lrn_ye_ = nullptr; lrn_gate_ = nullptr; }
        if (lrn_on) {
            lrn_st_ = std::make_shared<StandinLearnState>();
            lrn_st_->dim = (int64_t) N;
            lrn_st_->layers = g.n_layers;
            lrn_st_->experts = g.n_expert;
            lrn_st_->k = ss.k;
            lrn_st_->layer_g.assign((size_t) g.n_layers, sdp::Sums{});
            lrn_st_->bal_on = standin_balance_env();
        } else {
            lrn_st_.reset();
        }
        arg_scratch_ = b.take<uint8_t>(strata::kernels::argmax_rows_scratch_bytes((int) T));
        one_ = b.take<int32_t>(4);
        hist_snap_ = b.take<float>(T * HS);
        ple_key_ = b.take<float>(T * (HC * N)); ple_val_ = b.take<float>(T * N);
        if (latent_) {   // the latent stages' scratch: all sized from T, K, the group count and the latent width
            const uint64_t LG = (uint64_t) lat_G_, LELL = (uint64_t) lat_ELL_;
            lat_xq_ = b.take<uint8_t>(T * (N / 32) * 36);
            lat_xlq_ = b.take<uint8_t>(T * LG * (LELL / 32) * 36);
            lat_uq_ = b.take<uint8_t>(T * K * (LELL / 32) * 36);
            lat_xl_ = b.take<float>(T * LG * LELL);
            lat_yl_ = b.take<float>(T * K * LELL);
            lat_yfull_ = b.take<float>(T * K * LELL);
        }
    };
    Bump count;
    carve(count);
    if (cudaMalloc(&arena_, count.used) != cudaSuccess) {
        err = "verify: the device arena (" + std::to_string(count.used >> 20) + " MiB) does not fit";
        return false;
    }
    cudaMemset(arena_, 0, count.used);
    if (hflag_out_d_ != nullptr && hcount_d_ == nullptr) {   // the overlapped split's hand-off counter
        if (cudaMalloc((void**) &hcount_d_, 64) != cudaSuccess) { err = "verify: hand-off counter allocation failed"; return false; }
        cudaMemset(hcount_d_, 0, 64);
        if (!mapped(64, (void**) &hdrop_h_, (void**) &hdrop_d_)) { err = "verify: hand-off test word allocation failed"; return false; }
    }
    if (hflag_in_d_ != nullptr && herr_h_ == nullptr &&
        !mapped(64, (void**) &herr_h_, (void**) &herr_d_)) { err = "verify: hand-off error word allocation failed"; return false; }
    if (g_trace && trace_h_ == nullptr) {   // #649: the breadcrumbs, mapped so they read while the GPU hangs
        trace_n_ = (size_t) (g.n_layers + 1) * kProfPer * 2;
        if (!mapped(trace_n_ * 8, (void**) &trace_h_, (void**) &trace_m_)) {
            (void) cudaGetLastError();
            trace_h_ = trace_m_ = nullptr;
            trace_n_ = 0;
        }
#if defined(STRATA_USE_HIP)
        std::fprintf(stderr, "strata verify trace (#649): on; coherent words %s, doorbell %s, HIP_HOST_COHERENT=%s "
                             "HSA_ENABLE_SDMA=%s GPU_MAX_HW_QUEUES=%s\n", g_coherent ? "explicit" : "default",
                     g_doorbell_store ? "stored" : "incremented", std::getenv("HIP_HOST_COHERENT") ? std::getenv("HIP_HOST_COHERENT") : "-",
                     std::getenv("HSA_ENABLE_SDMA") ? std::getenv("HSA_ENABLE_SDMA") : "-",
                     std::getenv("GPU_MAX_HW_QUEUES") ? std::getenv("GPU_MAX_HW_QUEUES") : "-");
#else
        std::fprintf(stderr, "strata verify trace (#649): on\n");
#endif
    }
    prof_on_ = std::getenv("STRATA_VERIFY_PROFILE") != nullptr;
    if (prof_on_) {
        const size_t np = (size_t) g.n_layers * kProfPer + 4;
        if (cudaMalloc((void**) &prof_, np * 8) != cudaSuccess) { prof_on_ = false; prof_ = nullptr; cudaGetLastError(); }
        else { cudaMemset(prof_, 0, np * 8); prof_h_.assign(np, 0); }
    }
    Bump real;
    real.base = (uint8_t*) arena_;
    carve(real);
    if (lp_cnt_ != nullptr) {   // E8/C6: the record's counters (zeroed with the arena) are registered for the exit report
        loop_pick_register(device_, lp_cnt_);
        // -1 (0xff): no entry is reused until a later pass marks it (the arena is zeroed, so this is the only fill the record needs)
        const uint64_t reuse_n = loop_record_sizes((uint64_t) strata::kernels::loop_adapter().core_len(), T, (uint64_t) ss.k, N, true).reuse;
        if (lp_reuse_ != nullptr && cudaMemset(lp_reuse_, 0xff, reuse_n * sizeof(int32_t)) != cudaSuccess) (void) cudaGetLastError();
    }
    {
        const int32_t one = 1;
        if (cudaMemcpy(one_, &one, sizeof one, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "verify: the arena could not be set";
            return false;
        }
    }
    sink_.staging = (unsigned long long) staging_;
    sink_.staging_cap = staging_ != nullptr ? kStagingBlobs : 0;
    (void) TS;
    // STRATA_PIPED_CONCURRENT=1 (opt-in): a prompt can run on the same GPU while the batch windows run, so the windows'
    // streams get the device's highest priority (HIP: the default priority, as the drafter's)
    auto make_stream = [](cudaStream_t* s) -> cudaError_t {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
        static const bool hi = [] {   // (STRATA_PIPED_CONCURRENT_PRIO=0: the default priority)
            const char* v = std::getenv("STRATA_PIPED_CONCURRENT");
            const char* p = std::getenv("STRATA_PIPED_CONCURRENT_PRIO");
            return v != nullptr && std::atoi(v) != 0 && (p == nullptr || std::atoi(p) != 0);
        }();
        int lo = 0, top = 0;
        if (hi) {
            if (cudaDeviceGetStreamPriorityRange(&lo, &top) == cudaSuccess &&
                cudaStreamCreateWithPriority(s, cudaStreamNonBlocking, top) == cudaSuccess)
                return cudaSuccess;
            cudaGetLastError();   // (only the failed priority call's error: the default path clears nothing)
        }
#endif
        return cudaStreamCreateWithFlags(s, cudaStreamNonBlocking);
    };
    bool copy_made = false;
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    // engine-latency, STRATA_COPY_HIP_PRIO=1 (opt-in): the copy stream at high priority, so it gets a hardware queue of
    // its own (ROCm hands queues out per priority).  Sharing one with the window's stream, --pcie-mode dma's copies and
    // their host function queue behind the window's graph, which spins on the flag they raise (a timeout at layer 1).
    {
        static const bool cp = [] { const char* v = std::getenv("STRATA_COPY_HIP_PRIO"); return v != nullptr && std::atoi(v) != 0; }();
        int lo = 0, hi = 0;
        if (cp && hipDeviceGetStreamPriorityRange(&lo, &hi) == hipSuccess)
            copy_made = hipStreamCreateWithPriority(&copy_, hipStreamNonBlocking, hi) == hipSuccess;
        (void) cudaGetLastError();
    }
#endif
    if (!copy_made && make_stream(&copy_) != cudaSuccess) {
        err = "verify: copy stream create failed";
        return false;
    }
    // STRATA_LA_PRIO (default 1, 0 = the priorities as before): the window's decode streams (cs_, sh_cs_) at the device's greatest
    // priority, the learner's batch stream (la_cs_, below) at the least, so the batch runs on the SMs the window leaves idle.
    // A stage's shared stream (set_stream) keeps the priority its owner gave it.
    static const bool la_prio_on = [] { const char* v = std::getenv("STRATA_LA_PRIO"); return v == nullptr || std::atoi(v) != 0; }();
    auto make_stream_at = [](cudaStream_t* s, bool least) -> cudaError_t {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
        int lo = 0, top = 0;
        if (cudaDeviceGetStreamPriorityRange(&lo, &top) == cudaSuccess &&
            cudaStreamCreateWithPriority(s, cudaStreamNonBlocking, least ? lo : top) == cudaSuccess)
            return cudaSuccess;
        cudaGetLastError();   // (the priority call failed: the default priority, as make_stream)
#else
        (void) least;
#endif
        return cudaStreamCreateWithFlags(s, cudaStreamNonBlocking);
    };
    auto make_decode_stream = [&](cudaStream_t* s) { return la_prio_on ? make_stream_at(s, false) : make_stream(s); };
    if (ext_stream_ != nullptr) cs_ = ext_stream_;   // set_stream (pipelined windows): the stage's shared stream
    else if (make_decode_stream(&cs_) != cudaSuccess) cs_ = nullptr;
    if (cs_ == nullptr || make_decode_stream(&sh_cs_) != cudaSuccess) {
        err = "verify: stream create failed";
        return false;
    }
    if (cudaEventCreateWithFlags(&commit_done_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_q8_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming) != cudaSuccess) {
        err = "verify: event create failed";
        return false;
    }
    if (pcie_early_env()) {   // optional: on any failure it stays off (pf_cs_ nullptr) and the fetch stays on cs
        if (make_decode_stream(&pf_cs_) != cudaSuccess || cudaEventCreateWithFlags(&ev_pf_fork_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_pf_join_, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            if (pf_cs_) { cudaStreamDestroy(pf_cs_); pf_cs_ = nullptr; }
            if (ev_pf_fork_) { cudaEventDestroy(ev_pf_fork_); ev_pf_fork_ = nullptr; }
            if (ev_pf_join_) { cudaEventDestroy(ev_pf_join_); ev_pf_join_ = nullptr; }
            std::fprintf(stderr, "strata verify: STRATA_PCIE_EARLY: the side stream could not be made, the PCIe fetch stays on the window's stream\n");
        } else {
            std::fprintf(stderr, "strata verify: STRATA_PCIE_EARLY: the PCIe share's fetch overlaps the VRAM experts (own stream, pcie mode 2; STRATA_PCIE_EARLY=0 turns it off)\n");
        }
    }
#if !defined(STRATA_USE_HIP)
    // the look-ahead node's own stream (record_window, STRATA_LOOKAHEAD_GPU_STREAM), made like sh_cs_.  Optional: on any
    // failure it is left off (nullptr) and the node stays on cs
    if ((la_prio_on ? make_stream_at(&la_cs_, true) : make_stream(&la_cs_)) != cudaSuccess) la_cs_ = nullptr;
    if (la_cs_ != nullptr &&
        (cudaEventCreateWithFlags(&ev_la_fork_, cudaEventDisableTiming) != cudaSuccess ||
         cudaEventCreateWithFlags(&ev_la_read_done_, cudaEventDisableTiming) != cudaSuccess ||
         cudaEventCreateWithFlags(&ev_la_done_, cudaEventDisableTiming) != cudaSuccess)) {
        cudaStreamDestroy(la_cs_);   // the events created so far are freed with the rest in the destructor
        la_cs_ = nullptr;
    }
    (void) cudaGetLastError();
#endif
    {   // STRATA_DF_BRANCH=1 (opt-in): the mixer's side branches.  Off by default: on Linux (open modules, GSP) a
        // stage's window with the branches stopped inside its graph when an NVML query (nvidia-smi) came between
        // requests (2x RTX 3090 and 2x RTX 2080 Ti, #905); never seen on Windows.  0 / unset: one stream, as before
        const char* v = std::getenv("STRATA_DF_BRANCH");
        df_branch_ = v != nullptr && std::atoi(v) != 0;
        if (df_branch_ && df_fork_ == nullptr) {
            bool okb = cudaEventCreateWithFlags(&df_fork_, cudaEventDisableTiming) == cudaSuccess;
            for (int i = 0; i < 2 && okb; ++i)
                okb = cudaStreamCreateWithFlags(&df_side_[i], cudaStreamNonBlocking) == cudaSuccess &&
                      cudaEventCreateWithFlags(&df_join_[i], cudaEventDisableTiming) == cudaSuccess;
            if (!okb) { cudaGetLastError(); df_branch_ = false; }
        }
    }
    // Check whether 100% of experts across [lb_, le_) are resident in this stage's VRAM cache.
    // When true, every layer plans on device and writes directly into parts_ without any CPU doorbells,
    // wait_flag_ge spins, PCIe empty launches, or moe_hit_add copies.
    all_resident_ = false;
    ar_off_ = false;
    h_res_ = hits.h_res;
    if (h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    if (hits.h_res != nullptr && hits.d_res != nullptr && hits.cache_base != nullptr) {
        const char* v_ar = std::getenv("STRATA_VERIFY_ALL_RESIDENT");
        if (v_ar == nullptr || std::atoi(v_ar) != 0) {
            bool all_ok = true;
            for (int64_t l = lb_; l < le_ && all_ok; ++l) {
                for (int64_t e = 0; e < g.n_expert; ++e) {
                    if (hits.h_res[l * g.n_expert + e] < 0) {
                        all_ok = false;
                        break;
                    }
                }
            }
            // QDH pool rows (v3): the host computes the donor picks in every window, so the doorbell must ring: no zero-doorbell graph
            qdh_decode_start(g_->n_embd, g_->n_layers, max_t_, remote_opt_ != nullptr || latent_);
            all_ok = all_ok && !qdh_pool_rows_open();
            all_resident_ = all_ok;
        }
    }
    if (g_side_mixer() > 0 &&
        (cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&mfork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&mjoin_, cudaEventDisableTiming) != cudaSuccess ||
        cudaStreamCreateWithFlags(&side2_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&pfork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pjoin_, cudaEventDisableTiming) != cudaSuccess)) {
        err = "verify: the mixer branch's stream / events could not be created";
        return false;
    }
    // E-6: a layer whose routed experts are all resident is planned on the device (STRATA_VERIFY_DEVICE_PLAN=1: on;
    // exact, but neutral on RIBPC 1-2 GPUs: off by default)
    {
        const char* v = std::getenv("STRATA_VERIFY_DEVICE_PLAN");
        // (not with set_always_publish: the device table may lag the host's while windows are in flight)
        device_plan_ = !all_resident_ && !always_publish_ && (v != nullptr && std::atoi(v) != 0);
    }
    // --loop-adapter later passes: device-planned whatever STRATA_VERIFY_DEVICE_PLAN says, the skip decided per step from the ids on the
    // device (a reused real pick is neutral there).  Off with always_publish (the table may lag) and, per window, with the adaptive gate,
    // a stage split or a remote helper (see run): those keep the host's waits.
    loop_dplan_ = strata::kernels::loop_adapter().loaded() && !always_publish_ && !all_resident_;
    // (halo's STRATA_VERIFY_RESIDENT=1 is this window's all_resident_ graph above, which 0.1.39 has on by default)
    if (g_qfuse() || g_qfuse_hc()) {   // S26: the HC read's q8_1 group counters, zeroed once (each launch leaves them zero)
        if (cudaMalloc((void**) &qcnt_, sizeof(unsigned) * (size_t) (g.n_embd / 32)) != cudaSuccess ||
            cudaMemset(qcnt_, 0, sizeof(unsigned) * (size_t) (g.n_embd / 32)) != cudaSuccess) {
            cudaGetLastError();
            if (qcnt_) cudaFree(qcnt_);
            qcnt_ = nullptr;
        }
    }
    if (all_resident_ || device_plan_ || loop_dplan_) {
        bool ok2 = true;
        if (device_plan_ || loop_dplan_)
            ok2 = cudaMalloc((void**) &skip_, 64) == cudaSuccess && cudaMemset(skip_, 0, 64) == cudaSuccess;
        if (ok2 && hits.slot_off != nullptr && hits.n_slots > 0) {
            ok2 = cudaMalloc((void**) &slot_off_d_, (size_t) hits.n_slots * sizeof(unsigned long long)) == cudaSuccess &&
                  cudaMemcpy(slot_off_d_, hits.slot_off, (size_t) hits.n_slots * sizeof(unsigned long long),
                             cudaMemcpyHostToDevice) == cudaSuccess;
        }
        if (!ok2) { cudaGetLastError(); all_resident_ = false; device_plan_ = false; loop_dplan_ = false; }
    }
    std::fprintf(stderr, "strata verify: window up to %d tokens, %.1f MiB of device buffers%s\n", max_t,
                 (double) count.used / 1048576.0,
                 all_resident_ ? " (100% VRAM resident: zero-doorbell graph)" : "");
    return true;
}

const float* Verifier::final_R(int t) const { return R_ + (size_t) t * (size_t) (g_->hc * g_->n_embd); }

// The one-token self-commit: record_window advances the window's own state, and Verifier::commit then skips the commit graph.
// Keep the two in step: batch_rec_ is true only while a batch window is recorded, so commit() (where it reads false) does
// not share that term; a QFUSE window (g_qfuse) must not self-commit on either side.
bool Verifier::window_self_commits(int T) const {
    return T == 1 && !always_publish_ && !batch_rec_ && !g_qfuse() && one_token_self_commit();
}

// --loop-adapter: the learner's (visit, dist) pairs.  Each visit is one step of the full schedule and has its own input, label and
// pair buffers, so a pair learns whenever its target is the next schedule step at that dist and that step is the physical layer
// `dist` on (any pass).  A pair with no such target (the schedule's end, or a wrap from a core layer back to core_start) has ok 0.
static void la_loop_set_pairs(int64_t n_layers, int64_t qsa_interval) {
    const auto plan = strata::kernels::build_loop_schedule(n_layers, qsa_interval, 0, n_layers);
    const int nd = strata::kernels::la_learn_num_dists();
    static constexpr int kDists[3] = {1, 2, 4};   // the learner's distances (native_router.cu kLaDist)
    const int V = (int) plan.size();
    std::vector<int> vl((size_t) V), vp((size_t) V);
    std::vector<int> tgt((size_t) V * (size_t) nd, -1), ok((size_t) V * (size_t) nd, 0);
    for (int k = 0; k < V; ++k) {
        vl[(size_t) k] = (int) plan[(size_t) k].layer;
        vp[(size_t) k] = plan[(size_t) k].pass;
    }
    for (int k = 0; k < V; ++k) {
        for (int dist : kDists) {
            const int di = strata::kernels::la_learn_dist_index(dist);
            if (di < 0 || di >= nd) continue;
            const int t = k + dist;
            if (t >= V || plan[(size_t) t].layer != plan[(size_t) k].layer + dist) continue;
            tgt[(size_t) k * (size_t) nd + (size_t) di] = t;
            ok[(size_t) k * (size_t) nd + (size_t) di] = 1;
        }
    }
    strata::kernels::la_learn_set_pairs(vl.data(), vp.data(), tgt.data(), ok.data(), V);
}

bool loop_slot_counting_on() {
    static const bool on = [] { const char* e = std::getenv("STRATA_LOOP_SLOTS"); return e != nullptr && e[0] == '1'; }();
    return on;
}

bool loop_counts_step(int pass) {
    return !strata::kernels::loop_adapter().loaded() || pass == 0 || loop_slot_counting_on();
}

// E10: the pick policy of a core visit, one table for the decode and the prompt path.  The rules are the ones the decode path ran before
// (its comments are kept at each case); a visit that is not a later pass of a core layer gets the default pick.
strata::kernels::LoopPick loop_visit_policy(int type, int pass, bool core, const int32_t* orig, const uint16_t* sub) {
    using strata::kernels::LoopPick;
    using strata::kernels::loop_keeps;
    LoopPick lp{};
    const bool later = core && pass > 0;                          // a later pass of a core layer: its picks are the loop's to decide
    const bool repair = later && (type == 3 || loop_keeps(type));   // types 3 and 4 (and 6, 7): the repair rule, the pass-1 record decides per pick
    if (later && strata::kernels::loop_p2_open()) lp.open = true;   // STRATA_LOOP_P2_OPEN: a later pass has no budget bound
    if (later && type == 5) lp.lo = 0;   // type 5: pass 1 runs the configured rules, a later pass puts a stand-in on every rank (floor 0, no exact edge)
    {   // STRATA_LOOP_P2_STANDIN_RANKS: a later pass's stand-in ranks (whatever the type; below lo is exact)
        int rlo = -1, rhi = -1;
        if (later && strata::kernels::loop_p2_ranks(rlo, rhi)) { lp.lo = rlo; lp.hi = rhi; }
    }
    if (repair) {
        lp.on = true;
        lp.reuse = loop_keeps(type);   // type 4: a reused real pick stays real (its output is restored at the combine), no stand-in
        lp.sub_stay = type == 6 || type == 7 || type == 8;   // type 6: a pass-1 stand-in pick takes a stand-in again
        if (type == 7) { lp.new_sub = true; lp.lo = 0; }   // type 7: new picks are stand-ins too (floor 0, no edge, no budget)
        lp.pin = type == 8;   // type 8: the later pass takes pass 1's ten picks of the row (no new pick, no stand-in decision for one)
        lp.orig = orig;
        lp.sub = sub;
    }
    return lp;
}

void Verifier::cyc_select(int visit) {
    if (visit == cyc_loaded_ || visit < 0 || visit >= (int) cyc_graphs_.size()) return;
    CycGraphs& out = cyc_graphs_[(size_t) cyc_loaded_];
    std::memcpy(out.exec, exec_, sizeof exec_);
    std::memcpy(out.exec_nr, exec_nr_, sizeof exec_nr_);
    const CycGraphs& in = cyc_graphs_[(size_t) visit];
    std::memcpy(exec_, in.exec, sizeof exec_);
    std::memcpy(exec_nr_, in.exec_nr, sizeof exec_nr_);
    cyc_loaded_ = visit;
}

std::vector<strata::kernels::LoopStep> Verifier::cyc_owner_steps() const {
    std::vector<strata::kernels::LoopStep> all;
    for (const auto& v : cyc_visits_) all.insert(all.end(), v.steps.begin(), v.steps.end());
    return all;
}

// ================================ THE WINDOW, AS CAPTURED ================================
//
// Plan v0.3 P6 (split window): with `groups_ == 2` the window's tokens are cut into two groups A = [0, T/2 up) and
// B = the rest, and the stream is ordered
//
//     pre(0,A) pre(0,B) | post(0,A) pre(1,A) | post(0,B) pre(1,B) | post(1,A) pre(2,A) | ...
//
// so the CPU computes A's experts of layer l while the GPU runs B's mixer and router of layer l, and B's experts
// while the GPU combines A and runs A's layer l+1.  B's mixer only needs A's mixer of the same layer (K/V, GDN
// state), never A's experts, so nothing waits that did not wait before.  Every token's arithmetic is unchanged.
bool Verifier::la_learn_on() { return la_learn_env_on() && !la_learn_idle_; }
// the learner's visit of (layer, pass): its position in the full schedule (no loop: the layer); -1 when there is none
int Verifier::la_visit(int64_t layer, int pass) const {
    if (pass < 0 || layer < 0 || layer >= la_visit_L_) return -1;
    const size_t i = (size_t) pass * (size_t) la_visit_L_ + (size_t) layer;
    return i < la_visit_of_.size() ? la_visit_of_[i] : -1;
}
void Verifier::la_learn_set_saved(bool saved) { g_la_saved = saved ? 1 : 0; }
bool Verifier::la_learn_open(const std::string& path, std::string& msg) {
    if (!strata::kernels::la_learn_active()) { msg = "not on"; return false; }
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) { msg = "no saved state yet"; return false; }
    return strata::kernels::la_learn_load(path.c_str(), msg);
}
void Verifier::la_learn_request_end(const std::string& path, std::string& report) {
    if (!strata::kernels::la_learn_active()) return;
    if (!path.empty()) {
        std::string msg;
        if (!strata::kernels::la_learn_save(path.c_str(), msg))
            std::fprintf(stderr, "strata serve: look-ahead learner: cannot save %s (%s)\n", path.c_str(), msg.c_str());
    }
    report = strata::kernels::la_learn_report();
}
bool Verifier::la_timing_on() { return la_timing_env(); }
Verifier::LaCost Verifier::la_cost() const {
    LaCost c;
    c.windows = stage_windows_;
    c.pred_ms = stage_ms_[kStLa] + stage_ms2_[kStLa];
    c.need_windows = la_need_wins_;
    // the split parts (zero unless STRATA_LA_TIMING split the node): they are the node's time, so pred_ms counts them too
    auto part = [this](int id) { return stage_ms_[id] + stage_ms2_[id]; };
    for (int s = 0; s < kPredNeedSlots; ++s) c.gemv_ms_dist[s] = part(kStLaGemv + s);
    c.learner_ms = part(kStLaLearn);
    c.select_ms = part(kStLaSel);
    c.tail_ms = part(kStLaTail);
    c.pred_ms += c.learner_ms + c.select_ms + c.tail_ms;
    for (int s = 0; s < kPredNeedSlots; ++s) c.pred_ms += c.gemv_ms_dist[s];
    for (int s = 0; s < kPredNeedSlots; ++s) {
        c.gemv_windows[s] = (int64_t) la_dist_win_[s];
        c.sel_windows[s] = (int64_t) la_sel_win_[s];
        for (int r = 0; r < kNeedReasons; ++r) c.why_windows[s][r] = (int64_t) la_why_win_[s][r];
    }
    strata::kernels::LaLearnCost lc;
    strata::kernels::la_learn_cost(lc);
    c.learner = lc.on;
    c.timed = lc.timed;
    c.learn_windows = (int64_t) lc.windows;
    c.trained = (int64_t) lc.trained;
    c.waited = (int64_t) lc.waited;
    c.launch_ms = lc.launch_ms;
    c.wait_ms = lc.wait_ms;
    return c;
}
// STRATA_LA_NEED: which look-ahead dists this window computes (bit = route_pred_slot).  The readers decide the picks (expert_pred_need_bits, from
// their own state, before the launch).  A graph with the learner (la_win_[T]) runs its forward in EVERY window of that size, and the forward's
// prediction is p0 (the router GEMV's logits) + correction, so the GEMV is on for every dist the learner learns; the picks stay on the readers'
// bits.  Both words go to the device on cs_ before the graph, so the captured kernels run exactly these dists.  Counted per decode window.
static_assert(kPredNeedSlots == strata::kernels::kRoutePredDists, "the reason table's slots are the look-ahead's dist slots");
void Verifier::la_need_before_launch(int T) {
    if (!strata::kernels::route_pred_active() || strata::kernels::route_pred_need_dev() == nullptr) return;
    const bool unset = pred_need_d_ == nullptr;   // no dispatch wired: every dist on (the reason line says so)
    const uint32_t picks = unset ? ~0u : strata::core::expert_pred_need_bits(*pred_need_d_);
    const bool learn = T >= 0 && T < 9 && la_win_[T];
    // (a learner dist's GEMV: the node's live mask keeps only the dists it learns).  STRATA_LA_SCORE_ON_TRAIN: the picks here, and the device
    // gate (la_learn_window_gate, after the pre launch) sets the learned dists' bits in a window that trains
    const uint32_t gemv = learn && !strata::kernels::la_learn_score_on_train() ? ~0u : picks;
    strata::kernels::route_pred_need_set(picks, gemv, cs_);
    ++la_need_wins_;
    for (int s = 0; s < kPredNeedSlots; ++s) {
        const bool pick_on = ((picks >> s) & 1u) != 0u, gemv_on = ((gemv >> s) & 1u) != 0u;
        if (gemv_on) ++la_dist_win_[s];
        if (pick_on) ++la_sel_win_[s];
        if (unset) ++la_why_win_[s][strata::core::kNeedUnset];
        else
            for (int r = 0; r < kNeedReasons; ++r)
                if (((strata::core::expert_pred_why_load(s) >> r) & 1u) != 0u) ++la_why_win_[s][r];
        if (learn && !pick_on) ++la_why_win_[s][strata::core::kNeedLearner];   // computed for the learner alone
    }
}

void Verifier::la_learn_before_launch(int T) {
    // every decode window launches through here (prelaunch, run, pl_launch): the own learner's sums start at zero for this window
    if (own_learn_on_) strata::kernels::loop_own_acc_reset(cs_);
    if (T >= 1 && T <= 8) la_need_before_launch(T);   // STRATA_LA_NEED: this window's dists (before the launch that reads them)
    if (lp_row_ != nullptr)   // STRATA_LOOP_SKIP=measure: this window's per-row sums start at zero (whether or not own mode attached them)
        cudaMemsetAsync(lp_row_, 0, (size_t) 4 * (size_t) strata::kernels::loop_adapter().extra_passes() * (size_t) lp_rows_ * 3 * sizeof(double),
                        cs_);
    // STRATA_LOOP_SKIP / MORE: the pass-change sums of this RUN start at zero, as the per-row sums do.  Every run launches through here, a probe's
    // stop path included, so a probe's sums never sit in the next window's difference; the snapshot that loop_skip_window differences against is
    // zeroed with them (the difference of a run is then the run's own sums).
    if (lp_skip_ != nullptr) {
        if (LoopSkipBlock* b = loop_skip_find(lp_skip_); b != nullptr) {
            cudaMemsetAsync(lp_skip_, 0, b->snap.size() * sizeof(double), cs_);
            std::fill(b->snap.begin(), b->snap.end(), 0.0);
        }
    }
    // SPEC-capture section D: the device ring's samples so far go to the writer (host only, between windows: no CUDA call here)
    if (strata::kernels::capture_router_active()) strata::capture::router_drain();
    if (la_learn_env_on()) strata::kernels::la_learn_pre_launch(cs_);
    // STRATA_LA_LEARN_NEXT=2: the learning window's input copy and published slot (its word, on cs; no-op otherwise)
    if (la_learn_env_on() && T >= 0 && T < 9 && la_win_[T]) strata::kernels::la_learn_pipe_window(cs_);
    if (la_learn_env_on() && T >= 0 && T < 9 && la_win_[T]) strata::kernels::la_learn_window_gate(cs_);   // STRATA_LA_SCORE_ON_TRAIN (no-op off)
    if (strata::kernels::la_mtp_active()) strata::kernels::la_mtp_pre_launch(cs_);   // STRATA_MTP_LA: the drafter's batch and copies first
}
bool Verifier::la_learn_after_launch(int T, std::string& err) {
    if (T < 0 || T >= 9 || !la_win_[T]) return true;
    try {
        strata::kernels::la_learn_post_launch(cs_, hits_.d_res, T);
    } catch (const std::exception& e) { err = "verify look-ahead learner: " + std::string(e.what()); return false; }
    return true;
}

// ---- STRATA_ATTNW_DECODE (stage 1; docs/DESIGN-router.md 16.7): the decode window's recording.  Everything here runs only when aw_M_ > 0.
namespace {
// STRATA_ATTNW_DECODE_DUMP=<file> (debug, the stage-1 gate): AWD1 records, one per dumped row (see docs/DESIGN-router.md 16.7); the
// window must be eager (not captured): a captured window skips the dump with one note.  Env: STRATA_ATTNW_DECODE_DUMP_LAYER (default:
// the first recorded layer), STRATA_ATTNW_DECODE_DUMP_N (rows, default 4).
struct AttnwDump {
    FILE* f = nullptr;
    bool init = false;
    bool said = false;
    int64_t left = 0;
    int64_t layer = -1;
    float* dev = nullptr;
    size_t dev_floats = 0;
};
AttnwDump& attnw_dump() {
    static AttnwDump d;
    return d;
}
void attnw_dump_init(AttnwDump& d, int64_t M, const strata::kernels::QsaShapes& s) {
    d.init = true;
    const char* path = std::getenv("STRATA_ATTNW_DECODE_DUMP");
    if (path == nullptr || *path == 0) return;
    const char* lv = std::getenv("STRATA_ATTNW_DECODE_DUMP_LAYER");
    const char* nv = std::getenv("STRATA_ATTNW_DECODE_DUMP_N");
    d.layer = lv != nullptr ? (int64_t) std::atoll(lv) : -1;
    d.left = nv != nullptr ? std::max<int64_t>(1, (int64_t) std::atoll(nv)) : 4;
    d.f = std::fopen(path, "wb");
    if (d.f == nullptr) {
        std::fprintf(stderr, "strata: STRATA_ATTNW_DECODE_DUMP: cannot open %s, off\n", path);
        return;
    }
    const uint32_t magic = 0x31445741u;   // "AWD1"
    const uint32_t hdr[5] = {(uint32_t) M, (uint32_t) s.n_head, (uint32_t) s.n_head_kv, (uint32_t) s.head_dim, 0xFFFFFFFFu};   // count: read to EOF
    std::fwrite(&magic, 4, 1, d.f);
    std::fwrite(hdr, 4, 5, d.f);
    std::fprintf(stderr, "strata: STRATA_ATTNW_DECODE_DUMP: %lld rows of layer %lld in %s\n", (long long) d.left, (long long) d.layer, path);
}
// one record: u32 layer | i32 pos | u32 width | i32 ids[width] | f32 q[n_head][256] | f32 k[width][n_kv][256] (the selection's K rows,
// dequantised as the attention reads them, in ids order) | f32 w[M] (the kernel's output for the row)
void attnw_dump_row(AttnwDump& d, const float* q_dev, const int32_t* sel_dev, const int32_t* step_dev, int64_t cap,
                    const strata::kernels::QsaShapes& s, const strata::kernels::QsaAttnPools& p, const float* w_host, int64_t M,
                    int64_t layer, cudaStream_t cs) {
    const size_t NH = (size_t) s.n_head, HDn = (size_t) s.head_dim, NKV = (size_t) s.n_head_kv;
    std::vector<int32_t> stp((size_t) strata::kernels::kStepCount, 0);
    cudaMemcpy(stp.data(), step_dev, stp.size() * 4, cudaMemcpyDeviceToHost);
    const int32_t pos = stp[(size_t) strata::kernels::kStepPos];
    int64_t width = stp[(size_t) strata::kernels::kStepWidth];
    if (width > cap) width = cap;
    if (width < 0) width = 0;
    std::vector<int32_t> ids((size_t) width, 0);
    if (width > 0) cudaMemcpy(ids.data(), sel_dev, (size_t) width * 4, cudaMemcpyDeviceToHost);
    std::vector<float> q(NH * HDn);
    cudaMemcpy(q.data(), q_dev, q.size() * 4, cudaMemcpyDeviceToHost);
    const size_t need = (size_t) cap * NKV * HDn;
    if (d.dev_floats < need) {
        if (d.dev != nullptr) cudaFree(d.dev);
        d.dev = nullptr;
        if (cudaMalloc((void**) &d.dev, need * 4) != cudaSuccess) { d.dev = nullptr; d.dev_floats = 0; return; }
        d.dev_floats = need;
    }
    strata::kernels::qsa_decode_attn_window_dump_k(p, sel_dev, step_dev, cap, s, d.dev, cs);
    cudaStreamSynchronize(cs);
    std::vector<float> kc((size_t) width * NKV * HDn);
    if (width > 0) cudaMemcpy(kc.data(), d.dev, kc.size() * 4, cudaMemcpyDeviceToHost);
    const uint32_t l32 = (uint32_t) layer, w32 = (uint32_t) width;
    std::fwrite(&l32, 4, 1, d.f);
    std::fwrite(&pos, 4, 1, d.f);
    std::fwrite(&w32, 4, 1, d.f);
    std::fwrite(ids.data(), 4, ids.size(), d.f);
    std::fwrite(q.data(), 4, q.size(), d.f);
    std::fwrite(kc.data(), 4, kc.size(), d.f);
    std::fwrite(w_host, 4, (size_t) M, d.f);
}
}  // namespace

void Verifier::attnw_dispatch(int64_t l, int tb, int n) {
    const bool have = l >= 0 && l < aw_layers_ && (size_t) l < aw_have_.size() && aw_have_[(size_t) l] != 0 && n > 0;
    if (!have) {
        strata::core::expert_dispatch_set_attnw(nullptr, nullptr, 0);
        return;
    }
    const size_t slot = (size_t) l * (size_t) max_t_ + (size_t) tb;
    strata::core::expert_dispatch_set_attnw(h_aw_ + slot * (size_t) aw_M_, h_aw_pos_ + slot, n);
}

void Verifier::attnw_decode_record(int64_t l, int t0, int n, const strata::kernels::QsaAttnPools& p, cudaStream_t cs) {
    if (aw_M_ <= 0 || n <= 0 || l < 0 || l >= aw_layers_ || t0 < 0 || t0 + n > max_t_) return;
    const size_t NH = (size_t) aw_shapes_.n_head, HDn = (size_t) aw_shapes_.head_dim, M = (size_t) aw_M_;
    const size_t slot = (size_t) l * (size_t) max_t_ + (size_t) t0;
    strata::kernels::qsa_decode_attn_window(qcur_ + (size_t) t0 * NH * HDn, p, sel_ + (size_t) t0 * (size_t) cap_,
                                            step_ + (size_t) t0 * strata::kernels::kStepCount, cap_, aw_shapes_,
                                            attn_scratch_ + (size_t) t0 * (size_t) attn_scratch_floats_, aw_M_, m_aw_ + slot * M,
                                            m_aw_pos_ + slot, n, cs);
    aw_have_[(size_t) l] = 1;
    AttnwDump& d = attnw_dump();
    if (!d.init) attnw_dump_init(d, aw_M_, aw_shapes_);
    if (d.f == nullptr || d.left <= 0 || (d.layer >= 0 && d.layer != l)) return;
    cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cs, &cst) == cudaSuccess && cst != cudaStreamCaptureStatusNone) {
        if (!d.said) {
            d.said = true;
            std::fprintf(stderr, "strata: STRATA_ATTNW_DECODE_DUMP: skipped, the window is captured (the dump needs an eager window)\n");
        }
        return;
    }
    cudaStreamSynchronize(cs);
    d.layer = l;
    for (int r = t0; r < t0 + n && d.left > 0; ++r) {
        attnw_dump_row(d, qcur_ + (size_t) r * NH * HDn, sel_ + (size_t) r * (size_t) cap_, step_ + (size_t) r * strata::kernels::kStepCount, cap_,
                       aw_shapes_, p, h_aw_ + ((size_t) l * (size_t) max_t_ + (size_t) r) * M, aw_M_, l, cs);
        --d.left;
    }
}

bool Verifier::record_window(int T, cudaStream_t cs, std::string& err) {
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const WeightTable& wt = *wt_;
    SessionState& ss = *ss_;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, C = g.ssm_conv_channels, ZV = g.ssm_value_dim;
    const int64_t HV = g.ssm_v_heads, HK = g.ssm_k_heads, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const int64_t IQ = g.idx_q_heads, ID = g.idx_key_dim, NE = g.n_expert, MT = max_t_;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t HS = (int64_t) NG_HIST * HC * N;
    const int64_t TS = (s.idx_block - 1) * ID;
    const bool ple_on = ss.ple.ready() && ple_stage();
    auto Rt = [&](int t) { return R_ + (size_t) t * HC * N; };
    const int G = (split_ && T >= 2 && !batch_rec_) ? 2 : 1;   // a batch window is one group
    // Pipelined windows must wait for the host verdict/snapshot fence before mutating state.
    // (a one-token window advances its state in place (window_self_commits); Verifier::commit then skips the commit graph)
    const bool self_commit = window_self_commits(T);
    static const bool dec_batch = [] { const char* v = std::getenv("STRATA_DEC_BATCH"); return v == nullptr || std::atoi(v) != 0; }();
    // fork 34a35db: the GDN gates and the QSA indexer beside the projections (STRATA_SIDE_MIXER=1; 0 / unset = in line).  With a loop each
    // visit has its own staging rows (gate, beta, qkv, indexer) and its own fork and join inside its step (E2), so the branch stays on
    const int side_mixer_mode = g_side_mixer();
    const bool side_mixer = side_mixer_mode >= 1;
    const bool side_proj = side_mixer_mode >= 2 && !batch_rec_;   // fork b063c13: the GDN gate projection, the QSA queries
    auto branch = [&](cudaEvent_t e, cudaStream_t from, cudaStream_t to, const char* what) {
        if (cudaEventRecord(e, from) == cudaSuccess && cudaStreamWaitEvent(to, e, 0) == cudaSuccess) return true;
        err = std::string("verify: the mixer branch could not ") + what;
        return false;
    };
    // a batch window's rows each read their own slot's indexer: in line there
    const bool sidem = side_mixer && !batch_rec_;
    auto stamp = [&](int64_t l, int i, int grp) {
        if (prof_on_ && grp == 0) gpu_stamp(prof_, (int) (l * kProfPer + i), cs);
        if (trace_m_ != nullptr) gpu_stamp(trace_m_, (int) ((l * kProfPer + i) * 2 + grp), cs);   // #649
    };
    const int tb_[2] = {0, (T + 1) / 2}, te_[2] = {G == 2 ? (T + 1) / 2 : T, T};
    // S26 STRATA_LFUSE=1: where the shared expert's gate / scale fusions apply (the paths they replace are the ones taken)
    auto lfuse_on = [&](int n) {
        return g_lfuse() && ar_on() && native_moe_combine_enabled() && dec_batch && n > 1 && n <= 8 &&
               shared_expert_native_bf16_enabled();
    };
    bool sg_gated_[2] = {false, false};   // per group: the combine applies the shared gate
    if (!batch_rec_) groups_[T] = G;
    // Programmatic dependent launch (pdl.hpp; sm_90+, opt-in: STRATA_DF_PDL=1): the window's quantizations and dense
    // projections may start while the kernel before them finishes, loading their weights before they wait for its
    // output.  Only a launch whose predecessors in the graph are all kernels gets programmatic edges; every value is
    // the same as without them.
    struct PdlScope {
        bool prev;
        explicit PdlScope(bool on) : prev(pdl_scope()) { pdl_scope() = on; }
        ~PdlScope() { pdl_scope() = prev; }
    } pdl_window(G == 1 && pdl_supported() && seg_rec_ == 0);   // (a chain graph starts mid-window: a programmatic edge needs a kernel before it)
    // STRATA_DF_BRANCH: mixer work that reads only the layer's input runs on a side stream inside the graph.  fork(i)
    // makes side i depend on everything captured on `cs` so far, join(i) makes `cs` depend on everything captured on
    // side i: a branch never races with what came before its fork or after its join.  Not in a split or batch window,
    // nor under the stage profiler (whose stamps are on `cs`).
    const bool br = df_branch_ && G == 1 && !batch_rec_ && !prof_on_ && !side_mixer;   // STRATA_SIDE_MIXER wins
    auto fork = [&](int i) {
        cudaEventRecord(df_fork_, cs);
        cudaStreamWaitEvent(df_side_[i], df_fork_, 0);
    };
    auto join = [&](int i) {
        cudaEventRecord(df_join_[i], df_side_[i]);
        cudaStreamWaitEvent(cs, df_join_[i], 0);
    };
    // the batch's per-slot tail snapshot is indexed by the QSA VISIT (qi = stp.qsa_slot): its stride is the whole model's visit count,
    // which is the layer count when no loop is loaded (loop_visit_count then equals it), and the count the slots' qsa_states are carved with
    const int64_t nQall = (int64_t) strata::kernels::loop_visit_count(strata::kernels::LoopStateKind::kQsa, g.qsa_interval, 0, g.n_layers);
    // a batch window: row t is slot t, whose state lives in its own session
    auto slot_ss = [&](int t) -> SessionState& { return batch_rec_ ? *slots_[(size_t) brow_[t]] : ss; };
    const int hrow0 = batch_rec_ ? row_base_ : 0;   // a slot group's own hand-off rows
    // STRATA_BATCH_SELF_COMMIT: the window keeps its rows (no commit graph, nothing to snapshot for one)
    const bool keep_rows = batch_rec_ && batch_self_commits(brow_, T);

    // ---- the window's inputs, from mapped staging.  With branches the steps and positions (first read by the first
    // layer's mixer) cross PCIe on side 1 beside the embedding and the first hyper-connection read.
    copy_i32_from_mapped(tok_, m_tok_, T, cs);
    if (seg_rec_ == 1) cudaMemsetAsync(seg_acc_, 0, 3 * (size_t) kSegMax * sizeof(double), cs);   // this window's change triples start at zero
    bool inputs_pending = false;
    cudaStream_t in_s = cs;
    if (br) {
        fork(1);
        in_s = df_side_[1];
        inputs_pending = true;
    }
    copy_i32_from_mapped(step_, m_step_, (int64_t) T * kStepCount, in_s);
    copy_i32_from_mapped(pos_, m_pos_, (int64_t) MT * (NH + NKV + IQ), in_s);
    // per-ROW positions of the K rows [t][NKV] and the indexer query rows [t][IQ] (for batched RoPE)
    const int32_t* pos_k = pos_ + MT * NH;
    const int32_t* pos_i = pos_ + MT * (NH + NKV);

    // ---- the embeddings, broadcast to the hc streams - or, in a later stage of a layer split, the previous stage's
    // residual, pending write and inject (see set_stage)
    const int64_t HB = Verifier::handoff_floats(g);
    const bool cyc = cyclic() && !batch_rec_;
    const strata::kernels::LoopVisit* cvis = cyc ? &cyc_visits_[(size_t) cyc_visit_] : nullptr;
    if (cyc ? !cvis->embed : lb_ > 0) {
        const float* hin = hand_in_ + (size_t) hrow0 * HB;   // the group's rows: [R][bo][inj] contiguous
        // the overlapped split: this graph was launched before the previous stage finished - wait for its hand-off
        if (hflag_in_d_ != nullptr && !batch_rec_ && !cyc) wait_handoff(hflag_in_d_, 1u, herr_d_, g_split_wait_ns, cs);
        copy_from_mapped(R_, hin, (int64_t) T * HC * N, cs);
        copy_from_mapped(bo_, hin + (size_t) T * HC * N, (int64_t) T * N, cs);
        copy_from_mapped(inj2_, hin + (size_t) T * (HC + 1) * N, (int64_t) T * HC, cs);
        // a cyclic visit on a later pass: the previous pass's core output - the residual itself on the wrap into the
        // core's first stage, else relayed after the hand-off (the workspace entry overwrites R, so never an alias)
        if (cyc && cvis->mprev_in == 1)
            cudaMemcpyAsync(R_mprev_, R_, (size_t) T * HC * N * sizeof(float), cudaMemcpyDeviceToDevice, cs);
        else if (cyc && cvis->mprev_in == 2)
            copy_from_mapped(R_mprev_, hin + (size_t) T * HB, (int64_t) T * HC * N, cs);
    } else if (const NativeEmbed* ne = native_embed()) {       // plan v0.3 P6: the GGUF-form table
        ne->gather_dev(tok_, T, emb_, cs);
        broadcast_streams(emb_, R_, N, (int) HC, T, cs);
    } else {
        const WeightRef* w = wt.find("token_embd.weight");
        if (w == nullptr || w->codebook_iq4nl || (w->code_bits != 2 && w->code_bits != 4 && w->code_bits != 8)) {
            err = "verify: token_embd.weight is missing or not an S2/S4/S8 tensor";
            return false;
        }
        const auto* codes = (const uint8_t*) w->data;
        const auto* scales = (const float*) (codes + w->codes_bytes);
        const auto* offsets = w->has_offset ? (const float*) (codes + w->codes_bytes + w->scales_bytes) : nullptr;
        const uint64_t row_codes = (uint64_t) (w->ne0 / (8 / w->code_bits));
        const uint64_t row_groups = (uint64_t) (w->ne0 / w->group_elems);
        embedding_gather_dev(codes, scales, offsets, tok_, T, w->ne0, w->code_bits, w->code_bias, w->group_elems,
                             row_codes, row_groups, emb_, cs);
        broadcast_streams(emb_, R_, N, (int) HC, T, cs);
    }

    // execution schedule (0..n_layers-1 when the loop adapter is off; expands the core passes when on): each step's
    // state ordinals (gdn_slot / qsa_slot) are the layer's own, as the old per-layer index tables were
    const bool shared = strata::kernels::loop_detector_shared() && loop_adapter().loaded();
    const bool plain = plain_rec_ || (batch_rec_ && shared && !bm_loop_);
    const auto loop_plan = cyc ? cvis->steps : build_loop_schedule(g.n_layers, g.qsa_interval, lb_, le_, plain);
    const bool loop_on = loop_adapter().loaded() && !plain;
    // --loop-adapter, loop types 1-4 (STRATA_LOOP_TYPE, read once): the pass-1 record is the route's K picks per window row (max_t rows)
    const int lp_type = strata::kernels::loop_type();
    // Later-pass device plan (loop_dplan_, see init) for this window.  Off where the host must see each step: the adaptive gate (it holds a
    // layer's plan for the adaptive copies), a chain or a cyclic split, the remote helpers, the PCIe balance, the spec split, the layer-major
    // latent branch and the profiler.  Off, a later pass waits on the host as before.
    const bool dpl = loop_dplan_ && loop_on && !(batch_rec_ && bm_loop_) && adapt_gate_ == nullptr && next_ == nullptr && !cyc && !split_ && remote_opt_ == nullptr &&
                     m_bal_ == nullptr && !ar_on() && !latent_ && !prof_on_ && skip_ != nullptr;
    if (loop_on && (!strata::kernels::loop_records_k_supported(K) || lp_orig_ == nullptr || (int64_t) T > lp_rows_)) {
        err = "verify: --loop-adapter's pass-1 record needs a top-k the route kernels have an instance for and a window within max_t";
        return false;
    }

    // STRATA_LOOKAHEAD_GPU_STREAM: set once this window has recorded a look-ahead node on la_cs_ (the join and the wait below)
    bool la_stream_used = false;
    // STRATA_LA_LEARN: this window learns its look-ahead (a single stage, one group of n <= 8 rows, every layer's look-ahead on cs,
    // every layer's router with its two look-ahead GEMVs): the forward and the training steps are recorded in the window
    bool la_all_gates = true;
    for (int64_t l = 0; l < g.n_layers && la_all_gates && la_learn_env_on(); ++l) {
        const WeightRef* wr = LayerView(wt, l).get("ffn_gate_inp.weight");
        la_all_gates = wr != nullptr && wr->kind == WeightKind::Bf16InF32;
    }
    // (under the loop adapter every visit learns its own pairs: la_loop_set_pairs and la_visit)
    const bool la_learn_win = (!strata::kernels::loop_detector_shared() || plain_rec_ || !loop_adapter().loaded()) && la_learn_env_on() && la_all_gates && strata::kernels::la_learn_active() && G == 1 && !batch_rec_ &&
                              T <= 8 && lb_ == 0 && le_ == g.n_layers && strata::kernels::la_learn_shape_ok(NE, K) && hits_.d_res != nullptr &&
                              native_router_enabled() && strata::kernels::route_pred_active() &&
                              strata::kernels::route_pred_logits() != nullptr;
    // the launches of this window size run the batch after them (a --batch-mtp capture of the same size must not clear the flag
    // of the single-request graph, whose learner nodes would then run without their training batch: 24 Oct review)
    // (Loop Detection: the flag is the plain graph's; the full loop graph of the same size has no learner nodes)
    if (T >= 0 && T < 9 && !batch_rec_ && (plain_rec_ || !strata::kernels::loop_detector_shared() || !loop_adapter().loaded())) la_win_[T] = la_learn_win;
    // SPEC-capture section D: this window carries the router-sample nodes (one per layer, and the window end) only when the capture is on,
    // for a single-request decode window of up to 8 rows over every layer (the same shape rule as the learner's window)
    const bool cap_win = strata::kernels::capture_router_active() && G == 1 && !batch_rec_ && T >= 1 && T <= 8 && lb_ == 0 &&
                         le_ == g.n_layers;

    // ---------------------------------------------------------------- pre(sidx, group): up to the ring
    // (E13, --loop-adapter) step i's residual write stays pending for its successor's cross-pass mixer, which folds it (the fused write
    // is bitwise the separate one only at a compiled hyper-connection instance (fused_gr_supported: the measured hc 4 geometries of
    // Qwen3.8 and Qwen4), so a fold needs one).  The audit: nothing reads R between the step's end and the mixer, because
    // a checkpoint (save_anchor / save_mprev) reads R at the step's end (so such a step writes), LoopCD is a checkpoint, the cvec and the
    // cyclic / split paths read R at the step's end (so they are excluded), and the look-ahead, the learner and the drafter read mixed_ and
    // not R before the head.  Both the successor's pending flag and the predecessor's write skip use this one predicate.
    auto defers_at = [&](size_t i) -> bool {
        if (!loop_on || cyc || split_ || i >= loop_plan.size() || i + 1 >= loop_plan.size()) return false;
        const LoopStep& s = loop_plan[i];
        return s.defer_write_after && loop_plan[i + 1].fold_pending_write && fused_gr_supported(g.n_embd, HC, g.hc_lr) && !s.save_anchor_after && !s.save_mprev_after &&
               !cvec().covers(s.layer);
    };
    auto pre = [&](size_t sidx, int grp) -> bool {
        const LoopStep& stp = loop_plan[sidx];
        const int64_t l = stp.layer;
        const int pass = stp.pass;
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
        stage_later_ = loop_on && pass > 0;   // STRATA_DECODE_STAGE_TIMERS: the later passes' marks go to their own set
        stamp(l, 0, grp);
        // --loop-adapter (loop types 1-4): this step's core layer and its slice of the pass-1 record.  Pass 1 (pass 0) records the router's
        // picks and the served substitutes; a later pass counts the picks that a pass-1 substitute served; by type (lp_type) it serves them.
        const auto& lpad = strata::kernels::loop_adapter();
        const bool lp_core = loop_on && l >= lpad.core_start && l < lpad.core_end;
        const int64_t lp_lr = lp_core ? l - lpad.core_start : 0;
        int32_t* const lp_or = lp_core ? lp_orig_ + lp_lr * lp_rows_ * K : nullptr;   // [rows][K]
        uint16_t* const lp_sb = lp_core ? lp_sub_ + lp_lr * lp_rows_ : nullptr;        // [rows]
        const bool lp_first = lp_core && pass == 0;
        const bool lp_later = lp_core && pass > 0;
        const bool lp_exact = lp_later && lp_type == 1;    // type 1: every pick of a later pass is real (no stand-in, mask or prefetch skip)
        // type 4: pass 1 keeps its real outputs (rec) and a later pass's reused entries (reuse: the pass-1 rank, or -1) take them at the combine
        int32_t* const lp_ru = lp_core && strata::kernels::loop_keeps(lp_type) ? lp_reuse_ + lp_lr * lp_rows_ * K : nullptr;   // [rows][K]
        uint16_t* const lp_rc = lp_core && strata::kernels::loop_keeps(lp_type) ? lp_rec_ + lp_lr * lp_rows_ * K * N : nullptr;   // [rows][K][N]
        // E10: the pick policy of this visit, from the table both paths read (loop_visit_policy)
        strata::kernels::LoopPick lp_pick = loop_visit_policy(lp_type, pass, lp_core, lp_or, lp_sb);
        if (stp.save_anchor_before) {
            cudaMemcpyAsync(R_anchor_ + (size_t) tb * HC * N, Rt(tb), (size_t) n * HC * N * sizeof(float),
                            cudaMemcpyDeviceToDevice, cs);
        }
        // the previous step's FFN write, folded into this step's first read (unless already materialized).  Computed before the entry and the
        // mixer below, which need it (E13): the predecessor's write is pending when it was not materialized (pending_before) or when it was
        // deferred into this step's cross-pass mixer (defers_at, which that mixer folds)
        bool pending = loop_on
                           ? (sidx > 0 && (stp.pending_before || defers_at(sidx - 1)) && !cvec().covers(loop_plan[sidx - 1].layer))
                           : (l > 0 && !cvec().covers(l - 1));
        // STRATA_LOOP_SKIP=measure (measurement only; lp_skip_ null when off): a later pass's entry reads m0 = R_anchor_ (the pass-1 entry) and
        // m1 = R_mprev_ (the previous pass's core output), so their step ||m1 - m0||^2 and ||m1||^2 are taken here, before the entry writes R
        // (the first later pass only: index 0 of lp_skip_; the later passes' steps are taken at their core ends)
        if (lp_skip_ != nullptr && pass == 1 && stp.run_workspace_entry)
            strata::kernels::loop_skip_measure(R_mprev_ + (size_t) tb * HC * N, R_anchor_ + (size_t) tb * HC * N, (int64_t) n * HC * N, n,
                                               lp_skip_, cs);
        // (E13) the entry reads R, which a deferred write has not yet written: a deferred write must never reach an entry step
        if (stp.run_workspace_entry && sidx > 0 && defers_at(sidx - 1)) {
            err = "verify loop: a pending residual write reached the entry";
            return false;
        }
        // STRATA_LOOP_SKIP=measure: the own launches below record their per-row deltas for this group's rows (tb ..): on only while recording
        loop_own_row_capture(lp_row_ != nullptr && loop_on, (int) tb);
        if (stp.run_workspace_entry && !loop_ablate("entry")) {
            loop_workspace_entry(R_anchor_ + (size_t) tb * HC * N, R_mprev_ + (size_t) tb * HC * N, Rt(tb),
                                 pass - 1, n, cs);
        }
        if (stp.run_cross_pass_mixer && !loop_ablate("mixer")) {
            if (pending && stp.fold_pending_write && defers_at(sidx - 1)) {
                // the predecessor's write, folded: the fused mixer reads the pre-write residual and bo / inj2 (the write's inputs, unchanged
                // since the predecessor's post) and writes R itself; the separate gr_read below then has nothing pending
                loop_cross_pass_mixer_fused(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, (int) HC, (int) N, R_mprev_ + (size_t) tb * HC * N,
                                            Rt(tb), pass - 1, stp.core_step, n, cs);
                pending = false;
            } else {
                loop_cross_pass_mixer(Rt(tb), R_mprev_ + (size_t) tb * HC * N, Rt(tb), pass - 1, stp.core_step, n, cs);
            }
        }
        loop_own_row_capture(false, 0);
        // the previous layer's look-ahead node reads mixed_ (its MoE input); this layer's gr_read_group writes mixed_ on cs.
        // One wait per layer, on grp 0: the latest record on la_cs_ is the previous layer's last group's node, and la_cs_ runs
        // in order, so it covers both groups.  The node was forked a whole post() earlier, so the wait is normally free.
        if (la_stream_used && grp == 0) cudaStreamWaitEvent(cs, ev_la_read_done_, 0);
        const LayerView v(wt, l);
        const char* pfx[2] = {"hc_attn_", "hc_ffn_"};
        const WeightRef *wn[2], *wd[2], *wu[2], *wi[2];
        for (int h = 0; h < 2; ++h) {
            wn[h] = need(v, (std::string(pfx[h]) + "norm.weight").c_str(), err);
            wd[h] = need(v, (std::string(pfx[h]) + "down.weight").c_str(), err);
            wu[h] = need(v, (std::string(pfx[h]) + "up.weight").c_str(), err);
            wi[h] = need(v, (std::string(pfx[h]) + "inject.weight").c_str(), err);
            if (!wn[h] || !wd[h] || !wu[h] || !wi[h]) return false;
        }
        // the previous step's FFN write, folded into this step's first read (unless already materialized)
        if (l == 1 && pass == 0 && ple_on) {
            if (grp == 0) {
                if (ar_on()) wait_flag_ge(m_flag_, 1, cs);
                copy_from_mapped(ple_, m_ple_, (int64_t) T * N, cs);
            }
            float* normalized = (float*) ((uint8_t*) ss.ple.scratch + ple_block_scratch_bytes((int) N));
            static const bool ple_batch_env = [] {
                const char* e = std::getenv("STRATA_PLE_BATCH");
                return !e || e[0] != '0';
            }();
            const bool ple_batch_kv = ple_batch_env && dec_batch && n > 1 && ss.ple.w.key_bf16 != nullptr &&
                                      ss.ple.w.value_bf16 != nullptr && ple_native_bf16_enabled() &&
                                      ple_native_postops_enabled();
            // S25 (STRATA_PLE_BATCH=1): the key and value projections depend only on each row's n-gram embedding, so
            // the group's rows run through the multi-row forms of the same kernels (the weights read once); every
            // row's arithmetic is the single-row call's. The history-dependent rest stays row by row.
            static const bool ple_batch = [] { const char* e = std::getenv("STRATA_PLE_BATCH"); return e && e[0] == '1'; }();
            PleWeights pw = ss.ple.w;
            const bool nkey = pw.key_native_data != nullptr && pw.key_bf16 == nullptr;
            const bool batched = !ple_batch_kv && ple_batch && n > 1 && (pw.key_bf16 != nullptr || nkey) && ple_native_bf16_enabled();
            if (ple_batch_kv) {
                try {
                    bf16_gemv_fp32_mmvf_multi(ple_ + (size_t) tb * N, N, ss.ple.w.key_bf16,
                                              xn_ + (size_t) tb * HC * N, HC * N, N, HC * N, n, cs);
                    bf16_gemv_fp32_mmvf_multi(ple_ + (size_t) tb * N, N, ss.ple.w.value_bf16,
                                              z_ + (size_t) tb * N, N, N, N, n, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE multi: ") + e.what();
                    return false;
                }
            } else if (batched) {
                try {
                    if (pw.key_bf16 != nullptr)
                        bf16_gemv_fp32_mmvf_multi(ple_ + tb * N, N, pw.key_bf16, ple_key_ + (size_t) tb * (HC * N),
                                                  (HC * N), N, (HC * N), n, cs);
                    else {
                        native_quantize_q8_1(ple_ + tb * N, xq_, (int) N, n, cs);
                        native_mmvq(pw.key_native_type, pw.key_native_data, xq_, ple_key_ + (size_t) tb * (HC * N),
                                    (int) N, (HC * N), n, cs);
                    }
                    bf16_gemv_fp32_mmvf_multi(ple_ + tb * N, N, pw.value_bf16, ple_val_ + tb * N, N, N, N, n, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE batch: ") + e.what();
                    return false;
                }
            }
            // STRATA_DF_PLE (opt-in: STRATA_DF_PLE=1): the window's post-projection steps in one pass, bitwise the per-token loop
            // below (the norms divide at run time as its norms do; the history advances token by token), which also
            // writes the commit's history snapshots.  Scratch: layer 0's expert rows, combined by now, and the
            // hyper-connection read's `lo_`, which the read below rewrites.
            static const bool ple_post_env = [] {
                const char* e = std::getenv("STRATA_DF_PLE");
                return e != nullptr && std::atoi(e) != 0;
            }();
            const bool ple_post = ple_batch_kv && ple_post_env && !batch_rec_;
            // #783 PR-g (stuchapin909): the window's residual writes in one launch (STRATA_NO_MULTI_GR=1: per token)
            const bool multi_write = !ple_post && dec_batch && !g_no_multi_gr && n > 1;
            if (multi_write) gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs);
            if (ple_post) {
                float* qn = parts_ + (size_t) tb * K * N;           // n x 10240 (K * N = 25600 per row)
                float* gated = hit_out_ + (size_t) tb * K * N;      // n x 10240
                float* pgate = lo_ + (size_t) tb * g.hc_lr;         // n x 4
                try {
                    if (gr_native_mmvf_enabled())   // gr_write's native write for the n rows in one launch
                        native_gr_post_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, Rt(tb), (int) N, (int) HC, n, HC * N,
                                             N, HC, cs);
                    else
                        for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                    native_ple_postops_batch_snap((int) N, xn_ + (size_t) tb * HC * N, Rt(tb), z_ + (size_t) tb * N, ss.ple.hist,
                                                  ss.ple.w, qn, gated, pgate, n, hist_snap_ + (size_t) tb * HS, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE (window): ") + e.what();
                    return false;
                }
            } else
            for (int t = tb; t < te; ++t) {
                if (batched) { pw.pre_key = ple_key_ + (size_t) t * (HC * N); pw.pre_value = ple_val_ + t * N; }
                if (!multi_write) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                PleOut po;
                po.normalized = normalized;
                po.result = Rt(t);
                float* hist = batch_rec_ ? slot_ss(t).ple_hist : ss.ple.hist;   // the row's own history
                try {
                    if (ple_batch_kv) {
                        ple_block_projected((int) N, xn_ + (size_t) t * HC * N, z_ + (size_t) t * N, Rt(t), hist,
                                            ss.ple.w, po, ss.ple.scratch, cs);
                    } else {
                        ple_block((int) N, ple_ + t * N, Rt(t), hist, pw, po, ss.ple.scratch, cs);
                    }
                    ple_history_advance((int) N, hist, normalized, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE: ") + e.what();
                    return false;
                }
                if (!keep_rows) copy_from_mapped(hist_snap_ + (size_t) t * HS, hist, HS, cs);
            }
            pending = false;
        }
        auto gr_read_group = [&](int half, bool apply, float* inj_prev, float* inj_out) {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = tb; t < te; ++t) {
                FusedGrArgs& a = fa[t - tb];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = apply;
                a.bo_prev = bo_ + t * N; a.inj_prev = inj_prev + t * HC;
                a.w_norm = (const float*) wn[half]->data; a.w_down = (const uint16_t*) wd[half]->data;
                a.w_up = (const uint16_t*) wu[half]->data; a.w_inject = (const uint16_t*) wi[half]->data;
                a.q8_down = (const uint8_t*) wd[half]->hc_q8; a.q8_up = (const uint8_t*) wu[half]->hc_q8;
                a.q8_inject = (const uint8_t*) wi[half]->hc_q8;
                a.s_down = wd[half]->q8_scale; a.s_up = wu[half]->q8_scale;
                a.eps = EPS; a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC;
                a.inject_out = inj_out + t * HC; a.mixed = mixed_ + t * N;
                if (qcnt_ != nullptr) {   // S26 STRATA_QFUSE: the consumer's q8_1 image written by the read itself
                    a.q8_cnt = qcnt_;
                    if (half == 0) a.q8_mixed = xq_ + (size_t) (t - tb) * (N / 32) * 36;
                    else if (strata::kernels::cpu::expert_layout().native) a.q8_mixed = nat_xq_ + (size_t) t * (N / 32) * 36;
                }
            }
            if (strata::kernels::fused_gr_read_persist(fa, n, cs)) return false;   // STRATA_HC_PERSIST=1; q8_mixed is never set there
            return fused_gr_read_multi(fa, n, xn_ + (size_t) tb * HC * N, cs, (prof_on_ && grp == 0) ? prof_ : nullptr,
                                (int) (l * kProfPer + (half == 0 ? 27 : 30)));
        };
        static const bool capact_dump = std::getenv("STRATA_CAPACT_DUMP") != nullptr;
        const bool q8_attn = gr_read_group(0, pending, inj2_, inj_);   // true: xq_ holds mixed's q8_1 (STRATA_QFUSE)
        if (capact_dump && cap_win && n == 1 && l == 0) {
            try { strata::kernels::capture_act_dump_point(0, mixed_ + (size_t) tb * N, N, cs); } catch (const std::exception& e) { err = "verify capact dump: " + std::string(e.what()); return false; }
        }
#if defined(STRATA_HAVE_DFLASH2)
        // --draft-tap block-input (set_taps with block_input): the tensor this layer's attention reads, after the hyper-connection mix and the
        // per-stream norm (gr_read_group above, into mixed_) and before any attention kernel: the Qwen4/RadixArk DFlash2 tap.  Each layer writes
        // its own tap slot only; with no taps requested nothing is recorded.
        if (tap_on_ && !batch_rec_ && l >= 0 && l < (int64_t) tap_slot_.size() && tap_slot_[(size_t) l] >= 0) {
            const int64_t nt = (int64_t) tap_layers_.size();
            strata::kernels::df2_tap_rows(mixed_ + (size_t) tb * N, tap_dev_ + ((size_t) tb * nt + (size_t) tap_slot_[(size_t) l]) * N, nt * N, N, 1, n, cs);
        }
#endif
        {   // measurement only: STRATA_DUMMY_NODES=k adds k empty kernel nodes per layer (what one node costs in a window)
            static const int dummy = [] { const char* e = std::getenv("STRATA_DUMMY_NODES"); return e != nullptr ? std::atoi(e) : 0; }();
            for (int d = 0; d < dummy; ++d) gpu_noop(cs);
        }
        if (inputs_pending) {   // the window's steps and positions, before the first mixer reads them
            join(1);
            inputs_pending = false;
        }
        stamp(l, 1, grp);
        if (!stage_mark(cs, kStHc, err)) return false;
        float* xm = mixed_ + tb * N;
        bool il_ready = false;   // xil_ holds xq_'s interleaved copy (reset whenever xq_ is rewritten)
        // a projection input's q8_1 blocks and their interleaved copy in one launch (native_quantize_q8_1_il, the same
        // bytes): Turing default (+0.5..+1 % decode, two launches fewer per GDN layer and per QSA layer); STRATA_QIL=0 / 1
        // forces it off / on
        auto quant_in = [&](const float* x, int n_in) {
#if !defined(STRATA_USE_HIP)
            static const int qil_env = [] { const char* v = std::getenv("STRATA_QIL"); return v != nullptr ? std::atoi(v) : -1; }();
            const bool qil = qil_env >= 0 ? qil_env != 0 : device_is_sm75();
            if (qil && n >= 2 && n <= 4 && g_mmvq_il()) {
                strata::kernels::native_quantize_q8_1_il(x, xq_, xil_, n_in, n, cs);
                il_ready = true;
                return;
            }
#endif
            native_quantize_q8_1(x, xq_, n_in, n, cs);
            il_ready = false;
        };
        auto mm = [&](const WeightRef* w, float* out, int n_in, int n_out) {
            if (g_mmvq_il() && strata::kernels::native_mmvq_il_supported(w->native_type, n, n_out)) {
                if (!il_ready && n >= 2) {   // one column reads the plain q8_1 blocks
                    strata::kernels::native_q8_1_interleave(xq_, xil_, n_in, n, cs);
                    il_ready = true;
                }
                strata::kernels::native_mmvq_il(w->native_type, w->native_data, xq_, xil_, out, n_in, n_out, n, cs);
            } else {
                native_mmvq(w->native_type, w->native_data, xq_, out, n_in, n_out, n, cs);
            }
        };
        try {
            if (!is_qsa_layer(g, l)) {
                // ======================= GDN =======================
                const WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                                *wout = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                                *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                                *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                                *wsa = need(v, "ssm_a", err);
                if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
                if (!native_of(wqkv, v.name("attn_qkv.weight"), err) || !native_of(wg, v.name("attn_gate.weight"), err) ||
                    !native_of(wout, v.name("ssm_out.weight"), err))
                    return false;
                const int64_t gi = stp.gdn_slot;
                float* state = ss.gdn_state + (size_t) (gi - ss.gdn_ord0) * gdn_floats;
                float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                float* qkv = qkv_L_ + (size_t) gi * MT * C;
                float* hb = h_L_ + (size_t) gi * MT * C;
                float* gate = gate_L_ + (size_t) gi * MT * HV;
                float* beta = beta_L_ + (size_t) gi * MT * HV;
                // looped adapter: this layer's LoRA on the GDN projections (the side branches and the fused a/b path step aside)
                // (a user adapter's pair on this layer counts too: its apply needs the same unfused order; proj_lora.hpp)
                const bool has_gdn_l = (loop_on && loop_adapter().has_gdn_lora(pass, l)) || proj_lora_has_gdn(l);
                const bool has_ab_l = (loop_on && (loop_adapter().has_lora(pass, l, LoopTarget::kGdnA) ||
                                                   loop_adapter().has_lora(pass, l, LoopTarget::kGdnB))) ||
                                      proj_lora_has_ab(l);
                const bool gdn_sidem = sidem && !has_gdn_l;
                const bool gdn_side_proj = side_proj && !has_gdn_l;
                const bool gdn_br = br && !has_gdn_l;
                if (gdn_sidem) {   // the gates (a few blocks, latency-bound) beside the projections, joined below
                    if (!branch(mfork_, cs, side_, "fork")) return false;
                    gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                 (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                 (int) HV, n, side_);
                    if (cudaEventRecord(mjoin_, side_) != cudaSuccess) { err = "verify: the GDN gates' branch could not join"; return false; }
                }
                if (!q8_attn) quant_in(xm, (int) N);
                if (gdn_side_proj) {   // the gate projection (compute-bound for i-quants) beside qkv and the conv
                    // the branch reads F4's interleaved copy too (written on cs before the fork; bitwise native_mmvq's
                    // output), and qkv is recorded before the branch's launch, so its grid is dispatched first and the
                    // conv / recurrence that wait for it start sooner (z is read only after the recurrence)
                    const bool g_il = g_mmvq_il() && strata::kernels::native_mmvq_il_supported(wg->native_type, n, (int) ZV);
                    if (g_il && !il_ready && n >= 2) {
                        strata::kernels::native_q8_1_interleave(xq_, xil_, (int) N, n, cs);
                        il_ready = true;
                    }
                    if (!branch(pfork_, cs, side2_, "fork")) return false;
                    mm(wqkv, qkv + (size_t) tb * C, (int) N, (int) C);
                    if (g_il) strata::kernels::native_mmvq_il(wg->native_type, wg->native_data, xq_, xil_, z_ + (size_t) tb * ZV,
                                                              (int) N, (int) ZV, n, side2_);
                    else native_mmvq(wg->native_type, wg->native_data, xq_, z_ + (size_t) tb * ZV, (int) N, (int) ZV, n, side2_);
                    if (cudaEventRecord(pjoin_, side2_) != cudaSuccess) { err = "verify: the gate projection's branch could not join"; return false; }
                }
                if (gdn_br) {   // STRATA_DF_BRANCH: a/b and z beside q/k/v and the conv; all of them read only this layer's input
                    fork(0);
                    gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                 (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                 (int) HV, n, df_side_[0]);
                    fork(1);
                    native_mmvq(wg->native_type, wg->native_data, xq_, z_ + (size_t) tb * ZV, (int) N, (int) ZV, n,
                                df_side_[1]);
                }
                const bool fuse_ab = fuse_convab_on() && !gdn_br && !batch_rec_ && !prof_on_ && !gdn_sidem && !has_ab_l;   // the side mixer computes the gates on its branch
                if (!gdn_side_proj) mm(wqkv, qkv + (size_t) tb * C, (int) N, (int) C);   // with side_proj: above, first
                if (has_gdn_l) {
                    loop_lora_add(xm, (int) N, qkv + (size_t) tb * C, (int) C, pass, l, LoopTarget::kGdnQkv, n, cs);
                    proj_lora_add(xm, (int) N, qkv + (size_t) tb * C, (int) C, l, LoopTarget::kGdnQkv, n, cs, kProjLoraSlotMain);
                }
                stamp(l, 2, grp);
                if (batch_rec_) {   // contiguous rows may be proposals for the same slot
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        const float* cx = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats +
                                          (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                        gdn_conv_l2_multi(cx, qkv + (size_t) first * C, (const float*) wc->data,
                                          hb + (size_t) first * C, (int) C, (int) (2 * HK), EPS, t - first, cs, 0,
                                          keep_rows);
                    }
                } else
                // a one-token window keeps its token: it advances the conv history and the state itself (commit)
                if (fuse_ab)   // 143-amdk: the conv and the a/b projections in one launch
                    gdn_conv_ab_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, tb, self_commit,
                                      xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                      (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                      (int) HV, cs);
                else
                gdn_conv_l2_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, cs, tb,
                                  self_commit);
                stamp(l, 3, grp);
                if (gdn_br) {   // gate, beta and z, before the recurrence reads them
                    join(0);
                    join(1);
                } else {
                if (has_ab_l) {
                    bf16_gemv_fp32_mmvf_multi(xm, N, (const uint16_t*) wa->data, ab_alpha_ + (size_t) tb * HV, HV, N, HV, n, cs);
                    bf16_gemv_fp32_mmvf_multi(xm, N, (const uint16_t*) wb->data, ab_beta_ + (size_t) tb * HV, HV, N, HV, n, cs);
                    loop_lora_add(xm, (int) N, ab_alpha_ + (size_t) tb * HV, (int) HV, pass, l, LoopTarget::kGdnA, n, cs);
                    loop_lora_add(xm, (int) N, ab_beta_ + (size_t) tb * HV, (int) HV, pass, l, LoopTarget::kGdnB, n, cs);
                    proj_lora_add(xm, (int) N, ab_alpha_ + (size_t) tb * HV, (int) HV, l, LoopTarget::kGdnA, n, cs, kProjLoraSlotMain);
                    proj_lora_add(xm, (int) N, ab_beta_ + (size_t) tb * HV, (int) HV, l, LoopTarget::kGdnB, n, cs, kProjLoraSlotMain);
                    loop_gdn_ab_epilogue(ab_alpha_ + (size_t) tb * HV, ab_beta_ + (size_t) tb * HV,
                                         (const float*) wdt->data, (const float*) wsa->data,
                                         gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) HV, n, cs);
                } else if (!fuse_ab && !gdn_sidem)   // the gates: the HIP fused conv kernel (143-amdk) or the side mixer's branch, else here
                gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                             (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N, (int) HV,
                             n, cs);
                stamp(l, 4, grp);
                if (!gdn_side_proj) mm(wg, z_ + (size_t) tb * ZV, (int) N, (int) ZV);
                if (has_gdn_l) {
                    loop_lora_add(xm, (int) N, z_ + (size_t) tb * ZV, (int) ZV, pass, l, LoopTarget::kGdnZ, n, cs);
                    proj_lora_add(xm, (int) N, z_ + (size_t) tb * ZV, (int) ZV, l, LoopTarget::kGdnZ, n, cs, kProjLoraSlotMain);
                }
                stamp(l, 5, grp);
                if (gdn_side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                    err = "verify: the gate projection's branch could not join";
                    return false;
                }
                if (gdn_sidem && cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                    err = "verify: the GDN gates' branch could not join";
                    return false;
                }
                }
                // the recurrence from the untouched state over tokens [0, te); outputs only for this group's
                static const bool gdn_groups_on = [] {   // STRATA_BATCH_GDN_GROUPS=1, all slots in one launch
                    const char* v = std::getenv("STRATA_BATCH_GDN_GROUPS");
                    return v != nullptr && std::atoi(v) != 0;
                }();
                // (not when the window self-commits: the groups kernel never stores the state, and no commit graph replays it then -
                // the conv history would advance while the recurrent state stayed frozen; the per-slot branch commits it)
                if (batch_rec_ && gdn_groups_on && te - tb <= 8 && !keep_rows) {
                    strata::kernels::GdnGroups gg;
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        gg.state[gg.n] = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats;
                        gg.first[gg.n] = first;
                        gg.ntok[gg.n] = t - first;
                        ++gg.n;
                    }
                    strata::kernels::gdn_step_norm_groups(gg, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS,
                                                          y_, (int) HK, (int) HV, false, cs);
                } else
                if (batch_rec_) {   // each slot's recurrence over its own proposed-token group
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        float* stx = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats;
                        gdn_step_norm_multi(stx, hb + (size_t) first * C, (int) C, gate + (size_t) first * HV,
                                            beta + (size_t) first * HV, z_ + (size_t) first * ZV,
                                            (const float*) wnm->data, EPS, y_ + (size_t) first * ZV,
                                            (int) HK, (int) HV, t - first, keep_rows ? one_ : nullptr, cs, 0);
                    }
                } else
                gdn_step_norm_multi(state, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS, y_, (int) HK,
                                    (int) HV, te, self_commit ? one_ : nullptr, cs, tb, g_qfuse() ? (void*) xq_ : nullptr);
                stamp(l, 6, grp);
                // STRATA_QFUSE: done above by gdn_step_norm_multi - but a batch's per-slot recurrence passes it no q8_1
                // destination (#1139: the out-projection read stale bytes), so that case quantizes here as without it
                if (!g_qfuse() || batch_rec_) quant_in(y_ + (size_t) tb * ZV, (int) ZV);
                else il_ready = false;
                mm(wout, bo_ + tb * N, (int) ZV, (int) N);
                if (has_gdn_l) {
                    loop_lora_add(y_ + (size_t) tb * ZV, (int) ZV, bo_ + (size_t) tb * N, (int) N, pass, l, LoopTarget::kGdnOut, n, cs);
                    proj_lora_add(y_ + (size_t) tb * ZV, (int) ZV, bo_ + (size_t) tb * N, (int) N, l, LoopTarget::kGdnOut, n, cs,
                                  kProjLoraSlotMain);
                }
            } else {
                // ======================= QSA =======================
                const int64_t qi = stp.qsa_slot;
                // looped adapter: this layer's LoRA on the QSA projections
                const bool has_qsa_l = (loop_on && (loop_adapter().has_lora(pass, l, LoopTarget::kQsaQ) ||
                                                    loop_adapter().has_lora(pass, l, LoopTarget::kQsaK) ||
                                                    loop_adapter().has_lora(pass, l, LoopTarget::kQsaV) ||
                                                    loop_adapter().has_lora(pass, l, LoopTarget::kQsaO))) ||
                                       proj_lora_has_qsa(l);
                const QsaState& st = ss.qsa_states[qi];
                const WeightRef *wik = need(v, "indexer.k_proj.weight", err), *wq = need(v, "attn_q.weight", err),
                                *wk = need(v, "attn_k.weight", err), *wv = need(v, "attn_v.weight", err),
                                *wo = need(v, "attn_output.weight", err), *wiq = need(v, "indexer.q_proj.weight", err),
                                *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                                *wiqn = need(v, "indexer.q_norm.weight", err), *wikn = need(v, "indexer.k_norm.weight", err);
                if (!wik || !wq || !wk || !wv || !wo || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
                // a plain BF16 K or V (bf16_projection) is served by the BF16 GEMV below, not by native blocks
                if (!native_of(wq, v.name("attn_q.weight"), err) || (!wk->bf16_projection() && !native_of(wk, v.name("attn_k.weight"), err)) ||
                    (!wv->bf16_projection() && !native_of(wv, v.name("attn_v.weight"), err)) || !native_of(wo, v.name("attn_output.weight"), err))
                    return false;
                auto norm_rope_on = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos,
                                        cudaStream_t sx) {
                    if (native_qsa_enabled()) native_qsa_rms_norm_weighted(data, (const float*) norm->data, data, cols, rows, EPS, sx);
                    else rms_norm_weighted(data, (const float*) norm->data, rows, cols, EPS, sx);
                    if (native_rope_enabled()) native_rope_apply(data, data, rows, cols, (int) s.n_rot, rope_scaling(), pos, sx);
                    else rope_neox_apply(data, data, rows, cols, (int) s.n_rot, st.cos_tab, st.sin_tab, pos, sx);
                };
                // #783 PR-f (stuchapin909): the per-head RMSNorm and the rope in one launch, bit-identical to the pair
                // (rope_parity check 6); STRATA_NO_NORM_ROPE=1 keeps the two; off on HIP until its parity check passes
                const bool fuse_nr = native_qsa_enabled() && native_rope_enabled() && native_norm_rope_usable((int) HD, (int) s.n_rot);
                auto norm_rope = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos) {
                    if (fuse_nr && native_norm_rope_usable(cols, (int) s.n_rot)) {
                        native_qsa_rms_norm_rope(data, cols, (const float*) norm->data, data, rows, cols, (int) s.n_rot, EPS,
                                                 rope_scaling(), pos, cs);
                        return;
                    }
                    norm_rope_on(data, norm, rows, cols, pos, cs);
                };
                float* idx_raw = idx_raw_L_ + (size_t) qi * MT * ID;
                // the per-token GEMVs / norms / RoPEs / copies of this layer as one launch over the
                // window's rows each - row-wise identical arithmetic (STRATA_DEC_BATCH=0: token by token)
                // STRATA_DF_QB_Q4 (default on since 0.1.45; STRATA_DF_QB_Q4=0 gives the old token-by-token path): a Q4_0 KV cache
                // takes the batched window too - its one per-token extra, the query's rotation, is row-wise and the batched
                // path rotates (270650e).  The generated ids are identical (p620 gfx1201, A4000 sm_86, P100 sm_60, short and
                // long prompts), and the 6-token verify graph is 1950 nodes instead of 2610 (#2403: an RX 6900 XT faulted in
                // the first verify graph launch with --kv q4_0 + KV streaming + MTP; whether the graph size is the cause is
                // not confirmed)
                static const bool qb_q4 = [] {
                    const char* e = std::getenv("STRATA_DF_QB_Q4");
                    return e == nullptr || std::atoi(e) != 0;
                }();
                const bool qb = dec_batch && !g_no_qb && n > 1 && native_qsa_enabled() && native_rope_enabled() && (!st.kv_q4 || qb_q4);
                if (!q8_attn) quant_in(xm, (int) N);
                // STRATA_DF_BRANCH: the query side (q and its norm/RoPE/rotation on side 0, the indexer query on side 1)
                // beside the K/V side; the indexer query joins before the block scores, the query before attention
                const bool qbr = br && qb && !has_qsa_l;
                if (qbr) {
                    fork(0);
                    native_mmvq(wq->native_type, wq->native_data, xq_, qfull_ + tb * NH * 2 * HD, (int) N,
                                (int) (NH * 2 * HD), n, df_side_[0]);
                    copy_rows_strided(qcur_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, (int64_t) n * NH, HD, 2 * HD,
                                      df_side_[0]);
                    norm_rope_on(qcur_ + tb * NH * HD, wqn, (int) (n * NH), (int) HD, pos_ + tb * NH, df_side_[0]);
                    if (st.kv_rot) fwht256_inplace_cuda(qcur_ + tb * NH * HD, (int64_t) n * NH, df_side_[0]);   // <Hq, Hk> = <q, k>
                    fork(1);
                    bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID,
                                              IQ * ID, N, IQ * ID, n, df_side_[1]);
                    norm_rope_on(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ, df_side_[1]);
                }
                // STRATA_SIDE_MIXER=1 / =2 (fork Eddoursul 34a35db + b063c13): the indexer's key projection,
                // the tail's snapshot, its keys appended, its query projection, norm and RoPE, the block scores and the
                // top-k read only the mixer's input and the indexer's own state - =1 runs them on a branch beside the
                // attention's projections; =2 also the queries' chain on a second branch.  Each step below is
                // the in-line code with its stream as a parameter; with the switch off they run on cs in the same order
                // as before (STRATA_DF_BRANCH, the same idea for fewer of these steps, is off whenever this is on).
                auto norm_rope_s = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos, cudaStream_t ns) {
                    if (fuse_nr && native_norm_rope_usable(cols, (int) s.n_rot)) {
                        native_qsa_rms_norm_rope(data, cols, (const float*) norm->data, data, rows, cols, (int) s.n_rot, EPS,
                                                 rope_scaling(), pos, ns);
                        return;
                    }
                    norm_rope_on(data, norm, rows, cols, pos, ns);
                };
                auto idx_key = [&](cudaStream_t ns) {
                    if (qb && !g_no_qb_idxk) bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wik->data, idx_raw + tb * ID, ID, N, ID, n, ns);
                    else for (int t = tb; t < te; ++t)
                        bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wik->data, idx_raw + t * ID, (int) N, (int) ID, ns);
                };
                auto idx_snap = [&](cudaStream_t ns) {
                    if (batch_rec_) {   // snapshot each slot's indexer tail before its first proposed row
                        for (int t = tb; t < te && !keep_rows; ++t)
                            if (t == tb || brow_[t] != brow_[t - 1])
                                copy_from_mapped(tail_snap_b_ + ((size_t) brow_[t] * nQall + qi) * TS,
                                                 slot_ss(t).qsa_states[qi].idx_tail, TS, ns);
                    } else
                    if (grp == 0) {
                        if (shared && pass > 0) copy_from_mapped(st.idx_tail, tail_snap_ + (size_t) qi * TS, TS, ns);
                        else copy_from_mapped(tail_snap_ + (size_t) qi * TS, st.idx_tail, TS, ns);
                    }
                };
                auto idx_append = [&](cudaStream_t ns) {
                    if (dec_batch && !g_no_batch_kv && !batch_rec_) {
                        const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                        native_qsa_indexer_append_steps(idx_raw + tb * ID, step_ + tb * kStepCount + kStepPos, kStepCount,
                                                        n, 0, (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                        rope_scaling(), ns);
                    } else {
                        for (int t = tb; t < te; ++t) {
                            const QsaState& sx = slot_ss(t).qsa_states[qi];
                            const QsaIndexerBuffers ib{sx.idx_tail, sx.idx_dead, sx.idx_pooled, sx.idx_block_pos};
                            native_qsa_indexer_append(idx_raw + t * ID, step_ + t * kStepCount + kStepPos, 0,
                                                      (const float*) wikn->data, EPS, ib, s, sx.max_cells,
                                                      rope_scaling(), ns);
                        }
                    }
                };
                auto idx_query = [&](cudaStream_t ns) {
                    if (qb && !g_no_qb_idxq) {
                        bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID, IQ * ID,
                                                  N, IQ * ID, n, ns);
                        norm_rope_s(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ, ns);
                    } else
                        for (int t = tb; t < te; ++t) {
                            float* qx = qidx_ + t * IQ * ID;
                            bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wiq->data, qx, (int) N, (int) (IQ * ID), ns);
                            norm_rope_s(qx, wiqn, (int) IQ, (int) ID, pos_ + t * NH, ns);
                        }
                };
                auto idx_select = [&](cudaStream_t ns) {
                    qsa_block_scores(st.idx_pooled, st.idx_dead, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, n, max_blocks_,
                                     s, scores_ + (size_t) tb * max_blocks_, ns);
                    qsa_block_topk(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n, max_blocks_, cap_, s,
                                   sel_ + (size_t) tb * cap_, ns);
                };
                // the attention's queries: the projection (mm on cs, which may read F4's interleaved copy; on a branch
                // F4's kernel too, its copy written on cs before the fork - bitwise the same), the q/gate
                // split with norm and RoPE, the rotation
                const bool q_il = side_proj && g_mmvq_il() &&
                                  strata::kernels::native_mmvq_il_supported(wq->native_type, n, (int) (NH * 2 * HD));
                auto q_chain = [&](cudaStream_t ns) -> bool {
                    if (ns == cs) mm(wq, qfull_ + tb * NH * 2 * HD, (int) N, (int) (NH * 2 * HD));
                    else if (q_il) strata::kernels::native_mmvq_il(wq->native_type, wq->native_data, xq_, xil_,
                                                                   qfull_ + tb * NH * 2 * HD, (int) N, (int) (NH * 2 * HD), n, ns);
                    else native_mmvq(wq->native_type, wq->native_data, xq_, qfull_ + tb * NH * 2 * HD, (int) N,
                                     (int) (NH * 2 * HD), n, ns);
                    if (has_qsa_l) {
                        loop_lora_add(xm, (int) N, qfull_ + (size_t) tb * NH * 2 * HD, (int) (NH * 2 * HD), pass, l,
                                      LoopTarget::kQsaQ, n, ns);
                        // the queries may run on the side branch (ns != cs): its own scratch slot
                        proj_lora_add(xm, (int) N, qfull_ + (size_t) tb * NH * 2 * HD, (int) (NH * 2 * HD), l, LoopTarget::kQsaQ, n, ns,
                                      ns == cs ? kProjLoraSlotMain : kProjLoraSlotSide);
                    }
                    if (qb && !g_no_qb_q) {
                        if (fuse_nr) {   // the q/gate split reads q straight out of the q|gate rows (stride 2 * HD)
                            native_qsa_rms_norm_rope(qfull_ + tb * NH * 2 * HD, (int) (2 * HD), (const float*) wqn->data,
                                                     qcur_ + tb * NH * HD, (int) (n * NH), (int) HD, (int) s.n_rot, EPS,
                                                     rope_scaling(), pos_ + tb * NH, ns);
                        } else {
                            copy_rows_strided(qcur_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, (int64_t) n * NH, HD, 2 * HD, ns);
                            norm_rope_s(qcur_ + tb * NH * HD, wqn, (int) (n * NH), (int) HD, pos_ + tb * NH, ns);
                        }
                        if (st.kv_rot) fwht256_inplace_cuda(qcur_ + tb * NH * HD, (int64_t) n * NH, ns);   // <Hq, Hk> = <q, k>
                    } else {
                        for (int t = tb; t < te; ++t) {
                            float* qc = qcur_ + t * NH * HD;
                            if (fuse_nr) {
                                native_qsa_rms_norm_rope(qfull_ + t * NH * 2 * HD, (int) (2 * HD), (const float*) wqn->data, qc,
                                                         (int) NH, (int) HD, (int) s.n_rot, EPS, rope_scaling(), pos_ + t * NH, ns);
                            } else {
                                if (cudaMemcpy2DAsync(qc, (size_t) HD * 4, qfull_ + t * NH * 2 * HD, (size_t) HD * 2 * 4,
                                                      (size_t) HD * 4, (size_t) NH, cudaMemcpyDeviceToDevice, ns) != cudaSuccess) {
                                    err = "verify: the q/gate split failed";
                                    return false;
                                }
                                norm_rope_s(qc, wqn, (int) NH, (int) HD, pos_ + t * NH, ns);
                            }
                            if (st.kv_rot) fwht256_inplace_cuda(qc, NH, ns);   // <Hq, Hk> = <q, k>
                        }
                    }
                    return true;
                };
                if (sidem) {
                    if (!branch(mfork_, cs, side_, "fork")) return false;
                    idx_key(side_);
                    idx_snap(side_);
                    idx_append(side_);
                    idx_query(side_);
                    idx_select(side_);
                    if (cudaEventRecord(mjoin_, side_) != cudaSuccess) { err = "verify: the indexer's branch could not join"; return false; }
                }
                if (side_proj) {   // the queries beside the keys and values (fork b063c13)
                    if (q_il && !il_ready && n >= 2) {   // the copy before the fork (mm(wk) / mm(wv) on cs reuse it)
                        strata::kernels::native_q8_1_interleave(xq_, xil_, (int) N, n, cs);
                        il_ready = true;
                    }
                    if (!branch(pfork_, cs, side2_, "fork") || !q_chain(side2_)) return false;
                    if (cudaEventRecord(pjoin_, side2_) != cudaSuccess) { err = "verify: the queries' branch could not join"; return false; }
                }
                if (!sidem) idx_key(cs);
                stamp(l, 7, grp);
                // a plain BF16 K or V: the window's float rows (xm, as the indexer's keys read them) through the BF16 GEMV,
                // one launch over the group's rows (idx_key's form); quantized K/V keep the native mm
                if (wk->bf16_projection()) bf16_gemv_fp32_mmvf_multi(xm, N, (const uint16_t*) wk->data, kcur_ + tb * NKV * HD, NKV * HD, N, NKV * HD, n, cs);
                else mm(wk, kcur_ + tb * NKV * HD, (int) N, (int) (NKV * HD));
                if (wv->bf16_projection()) bf16_gemv_fp32_mmvf_multi(xm, N, (const uint16_t*) wv->data, vcur_ + tb * NKV * HD, NKV * HD, N, NKV * HD, n, cs);
                else mm(wv, vcur_ + tb * NKV * HD, (int) N, (int) (NKV * HD));
                if (has_qsa_l) {
                    loop_lora_add(xm, (int) N, kcur_ + (size_t) tb * NKV * HD, (int) (NKV * HD), pass, l,
                                  LoopTarget::kQsaK, n, cs);
                    loop_lora_add(xm, (int) N, vcur_ + (size_t) tb * NKV * HD, (int) (NKV * HD), pass, l,
                                  LoopTarget::kQsaV, n, cs);
                    proj_lora_add(xm, (int) N, kcur_ + (size_t) tb * NKV * HD, (int) (NKV * HD), l, LoopTarget::kQsaK, n, cs,
                                  kProjLoraSlotMain);
                    proj_lora_add(xm, (int) N, vcur_ + (size_t) tb * NKV * HD, (int) (NKV * HD), l, LoopTarget::kQsaV, n, cs,
                                  kProjLoraSlotMain);
                }
                if (qb && !g_no_qb_k) norm_rope(kcur_ + tb * NKV * HD, wkn, (int) (n * NKV), (int) HD, pos_k + tb * NKV);
                else for (int t = tb; t < te; ++t) norm_rope(kcur_ + t * NKV * HD, wkn, (int) NKV, (int) HD, pos_ + t * NH);
                if (st.kv_rot) {   // K and V rotated before they are stored (kv_q4.hpp)
                    fwht256_inplace_cuda(kcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                    fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                } else if (st.kv_hybrid) {   // K8V4: only V is rotated
                    fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                }
                stamp(l, 8, grp);
                // the pass-choice chain (seg_rec_ != 0): a core layer's stored K and V rows are kept, so the fill of the passes not run can
                // append the same rows to their slots (seg_fill).  Each pass of the layer overwrites the copy: it holds the last run pass's.
                if (seg_rec_ != 0 && lp_core) {
                    const strata::kernels::LoopAdapter& lpk = strata::kernels::loop_adapter();
                    const int64_t Ik = std::max<int64_t>(g.qsa_interval, 1);
                    float* kk = seg_kv_ + (size_t) (l / Ik - lpk.core_start / Ik) * 2 * (size_t) MT * NKV * HD;
                    cudaMemcpyAsync(kk + (size_t) tb * NKV * HD, kcur_ + (size_t) tb * NKV * HD, (size_t) n * NKV * HD * sizeof(float),
                                    cudaMemcpyDeviceToDevice, cs);
                    cudaMemcpyAsync(kk + (size_t) MT * NKV * HD + (size_t) tb * NKV * HD, vcur_ + (size_t) tb * NKV * HD,
                                    (size_t) n * NKV * HD * sizeof(float), cudaMemcpyDeviceToDevice, cs);
                }
                if (!sidem) idx_snap(cs);
                // #783 PR-d (stuchapin909): the window's K/V cells in one launch per pool instead of one per token (a
                // batch's rows each have their own K/V, so that case keeps the loop)
                if (dec_batch && !g_no_batch_kv && !batch_rec_) {
                    const int32_t* step_b = step_ + tb * kStepCount;
                    const float* kc_b = kcur_ + tb * NKV * HD;
                    const float* vc_b = vcur_ + tb * NKV * HD;
                    if (st.kv_hybrid) {   // K8V4: the unused half's lanes folded onto the used pool (layer.cpp)
                        // #1188: a streamed state's host copy gets the window's cells too, as the per-token path below
                        // writes them - without it a block that was not resident when its cells were appended came
                        // back from the host copy without them, and free generation degenerated into repetition
                        const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
                        const bool mirror = st.host.present();
                        kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_b, kStepCount,
                                           kc_b, kc_b, (int) (NKV * HD), n, s, cs, mirror ? &hk : nullptr);
                        kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, step_b, kStepCount, n, vc_b, vc_b, s, cs,
                                           mirror ? &hv : nullptr);
                    } else if (st.kv_q4)
                        kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, step_b, kStepCount, n, kc_b, vc_b, s, cs,
                                           &st.host);
                    else if (st.kv_int8)
                        kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_b, kStepCount,
                                           kc_b, vc_b, (int) (NKV * HD), n, s, cs, &st.host);
                    else
                        for (int t = tb; t < te; ++t)
                            kv_append_step(st.k_pool, st.v_pool, st.page_table, step_ + t * kStepCount,
                                           kcur_ + t * NKV * HD, vcur_ + t * NKV * HD, s, cs, &st.host);
                } else
                for (int t = tb; t < te; ++t) {
                    const QsaState& st = slot_ss(t).qsa_states[qi];   // the row's own K/V (ss's outside a batch)
                    const int32_t* step_t = step_ + t * kStepCount;
                    if (st.kv_hybrid) {   // K8V4: the unused half's lanes folded onto the used pool (layer.cpp)
                        const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
                        const bool mirror = st.host.present();   // streamed: the host copy too
                        kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_t,
                                          kcur_ + t * NKV * HD, kcur_ + t * NKV * HD, s, cs, mirror ? &hk : nullptr);
                        kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, step_t, vcur_ + t * NKV * HD,
                                          vcur_ + t * NKV * HD, s, cs, mirror ? &hv : nullptr);
                    } else if (st.kv_q4)
                        kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, step_t, kcur_ + t * NKV * HD,
                                          vcur_ + t * NKV * HD, s, cs, &st.host);
                    else if (st.kv_int8)
                        kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_t,
                                          kcur_ + t * NKV * HD, vcur_ + t * NKV * HD, s, cs, &st.host);
                    else
                        kv_append_step(st.k_pool, st.v_pool, st.page_table, step_t, kcur_ + t * NKV * HD,
                                       vcur_ + t * NKV * HD, s, cs, &st.host);
                }
                if (!sidem) idx_append(cs);
                stamp(l, 9, grp);
                if (qbr) {
                    join(1);   // the indexer query, for the block scores
                } else {
                    if (!side_proj && !q_chain(cs)) return false;
                    if (!sidem) idx_query(cs);
                }
                stamp(l, 10, grp);
                bool streamed = false;   // a streamed KV cache keeps the per-row resolve-then-attend order
                if (batch_rec_ && g_qsa_slots)
                    for (int t = tb; t < te; ++t) streamed = streamed || slot_ss(t).qsa_states[qi].kv_mode == 1;
                // STRATA_BATCH_ATTN_ROWS=1: the window's rows in ONE launch per step - scores with each row's
                // own indexer keys, the top-k over all rows (row-independent), attention with each row's own pools -
                // instead of 3-4 one-row launches per row; the same per-row arithmetic.  Not with KV streaming
                // (qsa_kv_resolve has work per slot then).
                static const bool attn_rows = [] {
                    const char* v = std::getenv("STRATA_BATCH_ATTN_ROWS");
                    return v != nullptr && std::atoi(v) != 0;
                }();
                bool rows_ok = batch_rec_ && attn_rows && te - tb <= strata::kernels::kAttnRowsMax;
                for (int t = tb; rows_ok && t < te; ++t) rows_ok = slot_ss(t).qsa_states[qi].kv_mode != 1;
                if (rows_ok) {
                    const int n_rows = te - tb;
                    strata::kernels::QsaScoreRows sr;
                    strata::kernels::QsaAttnPoolsRows pr;
                    sr.n = pr.n = n_rows;
                    for (int t = tb; t < te; ++t) {
                        const QsaState& sx = slot_ss(t).qsa_states[qi];
                        sr.pooled[t - tb] = sx.idx_pooled;
                        sr.dead[t - tb] = sx.idx_dead;
                        pr.p[t - tb] = qsa_attn_pools(sx);
                    }
                    qsa_block_scores_rows(sr, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, n_rows, max_blocks_, s,
                                          scores_ + (size_t) tb * max_blocks_, cs);
                    qsa_block_topk(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n_rows, max_blocks_, cap_,
                                   s, sel_ + (size_t) tb * cap_, cs);
                    qsa_decode_attn_batch_rows(qcur_ + tb * NH * HD, pr, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount,
                                               cap_, s, attn_scratch_ + (size_t) tb * attn_scratch_floats_,
                                               attn_ + tb * NH * HD, n_rows, cs);
                    if (aw_M_ > 0)   // STRATA_ATTNW_DECODE: each row's window over its own pools (off: nothing)
                        for (int t = tb; t < te; ++t) attnw_decode_record(l, t, 1, pr.p[t - tb], cs);
                } else
                if (batch_rec_ && g_qsa_slots && !streamed) {
                    // the rows' block scores, top-k and attention, up to 8 rows per launch.  The rows only read
                    // their slots' keys and K/V here and write their own scores/sel/scratch/attn rows, so running
                    // each step for all rows before the next is the per-row loop's result
                    for (int t0 = tb; t0 < te; t0 += kQsaAttnMaxSlots) {
                        const int m = std::min(te - t0, kQsaAttnMaxSlots);
                        const float* pooled[kQsaAttnMaxSlots];
                        const float* dead[kQsaAttnMaxSlots];
                        QsaAttnSlotPools px;
                        for (int i = 0; i < m; ++i) {
                            const QsaState& sx = slot_ss(t0 + i).qsa_states[qi];
                            pooled[i] = sx.idx_pooled;
                            dead[i] = sx.idx_dead;
                            px.p[i] = qsa_attn_pools(sx);
                        }
                        // a launcher that would not run the per-row call's kernel launches nothing: per-row calls
                        if (!qsa_block_scores_slots(pooled, dead, qidx_ + t0 * IQ * ID, step_ + t0 * kStepCount, m,
                                                    max_blocks_, s, scores_ + (size_t) t0 * max_blocks_, cs))
                            for (int t = t0; t < t0 + m; ++t)
                                qsa_block_scores(pooled[t - t0], dead[t - t0], qidx_ + t * IQ * ID, step_ + t * kStepCount,
                                                 1, max_blocks_, s, scores_ + (size_t) t * max_blocks_, cs);
                        qsa_block_topk(scores_ + (size_t) t0 * max_blocks_, step_ + t0 * kStepCount, m, max_blocks_,
                                       cap_, s, sel_ + (size_t) t0 * cap_, cs);
                        if (!qsa_decode_attn_slots(qcur_ + t0 * NH * HD, px, sel_ + (size_t) t0 * cap_,
                                                   step_ + t0 * kStepCount, cap_, s,
                                                   attn_scratch_ + (size_t) t0 * attn_scratch_floats_,
                                                   attn_ + t0 * NH * HD, m, cs))
                            for (int t = t0; t < t0 + m; ++t)
                                qsa_decode_attn_batch(qcur_ + t * NH * HD, px.p[t - t0], sel_ + (size_t) t * cap_,
                                                      step_ + t * kStepCount, cap_, s,
                                                      attn_scratch_ + (size_t) t * attn_scratch_floats_,
                                                      attn_ + t * NH * HD, 1, cs);
                        if (aw_M_ > 0)   // STRATA_ATTNW_DECODE: each row's window over its own pools (off: nothing)
                            for (int t = t0; t < t0 + m; ++t) attnw_decode_record(l, t, 1, px.p[t - t0], cs);
                    }
                } else if (batch_rec_) {   // each row selects and attends over its own slot's K/V
                    for (int t = tb; t < te; ++t) {
                        const QsaState& sx = slot_ss(t).qsa_states[qi];
                        qsa_block_scores(sx.idx_pooled, sx.idx_dead, qidx_ + t * IQ * ID, step_ + t * kStepCount, 1,
                                         max_blocks_, s, scores_ + (size_t) t * max_blocks_, cs);
                        qsa_block_topk(scores_ + (size_t) t * max_blocks_, step_ + t * kStepCount, 1, max_blocks_, cap_, s,
                                       sel_ + (size_t) t * cap_, cs);
                        qsa_kv_resolve(sx, *g_, sel_ + (size_t) t * cap_, step_ + t * kStepCount, 1, cap_, cs);
                        const QsaAttnPools px = qsa_attn_pools(sx);
                        qsa_decode_attn_batch(qcur_ + t * NH * HD, px, sel_ + (size_t) t * cap_, step_ + t * kStepCount,
                                              cap_, s, attn_scratch_ + (size_t) t * attn_scratch_floats_,
                                              attn_ + t * NH * HD, 1, cs);
                        if (aw_M_ > 0) attnw_decode_record(l, t, 1, px, cs);   // STRATA_ATTNW_DECODE (off: nothing)
                    }
                } else {
                if (!sidem) idx_select(cs);
                else if (cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                    err = "verify: the indexer's branch could not join";
                    return false;
                }
                if (side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                    err = "verify: the queries' branch could not join";
                    return false;
                }
                stamp(l, 11, grp);
                // KV streaming: the n selections' blocks resident (device-side, inside the graph)
                qsa_kv_resolve(st, *g_, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount, n, cap_, cs);
                stamp(l, 12, grp);
                if (qbr) join(0);   // the query, for attention
                const QsaAttnPools pools = qsa_attn_pools(st);
                // STRATA_QSA_SPLIT_ATTN=1: the split tensor-core attention where it applies (int8 KV, sm_80+)
                static const bool split_attn = [] { const char* v = std::getenv("STRATA_QSA_SPLIT_ATTN"); return v != nullptr && std::atoi(v) != 0; }();
                if (!(split_attn && qsa_decode_attn_split(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_,
                                                          step_ + tb * kStepCount, cap_, s,
                                                          attn_scratch_ + (size_t) tb * attn_scratch_floats_,
                                                          (uint64_t) n * (uint64_t) attn_scratch_floats_, attn_ + tb * NH * HD, n, cs)))
                qsa_decode_attn_batch(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount, cap_,
                                      s, attn_scratch_ + (size_t) tb * attn_scratch_floats_, attn_ + tb * NH * HD, n, cs);
                if (aw_M_ > 0) attnw_decode_record(l, tb, n, pools, cs);   // STRATA_ATTNW_DECODE: the rows' window (off: nothing)
                }
                stamp(l, 13, grp);
                if (st.kv_rot || st.kv_hybrid) fwht256_inplace_cuda(attn_ + tb * NH * HD, (int64_t) n * NH, cs);   // back: H^-1 = H
                if (qb && !g_no_qb_gate) native_qsa_gate_apply(attn_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, attn32_ + tb * NH * HD,
                                              (int) (n * NH), (int) HD, cs);
                else
                for (int t = tb; t < te; ++t) {
                    if (native_qsa_enabled())
                        native_qsa_gate_apply(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, attn32_ + t * NH * HD,
                                              (int) NH, (int) HD, cs);
                    else
                        qsa_gate_apply_f32(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, s, attn32_ + t * NH * HD, cs);
                }
                stamp(l, 14, grp);
                quant_in(attn32_ + tb * NH * HD, (int) (NH * HD));
                mm(wo, bo_ + tb * N, (int) (NH * HD), (int) N);
                if (has_qsa_l) {
                    loop_lora_add(attn32_ + (size_t) tb * NH * HD, (int) (NH * HD), bo_ + (size_t) tb * N, (int) N,
                                  pass, l, LoopTarget::kQsaO, n, cs);
                    proj_lora_add(attn32_ + (size_t) tb * NH * HD, (int) (NH * HD), bo_ + (size_t) tb * N, (int) N, l,
                                  LoopTarget::kQsaO, n, cs, kProjLoraSlotMain);
                }
            }
        } catch (const std::exception& e) {
            err = "verify layer " + std::to_string(l) + ": " + e.what();
            return false;
        }
        stamp(l, 16, grp);
        if (g_dbg_sums && m_dbg_ != nullptr) strata::kernels::native_debug_row_sums(bo_ + tb * N, (int) n, (int) N, m_dbg_ + ((size_t) l * 2 + 0) * max_t_ + tb, cs);
        if (!stage_mark(cs, is_qsa_layer(g, l) ? kStAttn : kStGdn, err)) return false;
        const bool q8_ffn = gr_read_group(1, true, inj_, inj2_);   // true: nat_xq_ holds the MoE input's q8_1 (STRATA_QFUSE)
        if (latent_) {   // latent-experts branch: the D stage for this group's rows, before the router and the doorbell
            // not ported yet: these fail loudly instead of running wrong
            if (G != 1 || lb_ != 0 || device_plan_ || ar_on() || remote_opt_ != nullptr || m_bal_ != nullptr) {
                err = "verify: a latent pack runs in single-group windows on one GPU without the device plan, the all-resident plan, helper GPUs or the PCIe balance (not ported yet)";
                return false;
            }
            const size_t xrow = (size_t) (N / 32) * 36, xlrow = (size_t) (lat_ELL_ / 32) * 36;
            quantize_q8_1_rows(mixed_ + (size_t) tb * N, n, (int) N, lat_xq_ + (size_t) tb * xrow, cs);
            iq_mmvq(lat_fmt_ == 4 ? 2 : 8, lat_d_ + (size_t) l * lat_d_layer_, lat_xq_ + (size_t) tb * xrow,
                    lat_xl_ + (size_t) tb * lat_G_ * lat_ELL_, (int) N, (int) (lat_G_ * lat_ELL_), n, cs);   // Q8_0 / Q4_0 D, one latent vector per group
            quantize_q8_1_rows(lat_xl_ + (size_t) tb * lat_G_ * lat_ELL_, n * lat_G_, (int) lat_ELL_, lat_xlq_ + (size_t) tb * lat_G_ * xlrow, cs);
            // the D rows to the host for the CPU pool, then the doorbell (one stream: the copy has landed when the word is written)
            cudaMemcpyAsync(m_latxl_ + (size_t) tb * lat_G_ * lat_ELL_, lat_xl_ + (size_t) tb * lat_G_ * lat_ELL_,
                            (size_t) n * lat_G_ * lat_ELL_ * sizeof(float), cudaMemcpyDeviceToHost, cs);
            // E14: the doorbell counts the visit (the step's index in the plan), not the layer: a loop revisits a layer on a later pass, and
            // the CPU pool waits for the visit's D rows (latent_visit_current).  Without a loop the visit is the layer (latent: lb_ == 0)
            doorbell_publish_value(nullptr, nullptr, nullptr, 0, 0, nullptr, nullptr, nullptr, m_xlseq_, (uint32_t) sidx + 1, cs);
        }
        stamp(l, 32, grp);   // the profile only: the FFN-side read ends here, the router starts
        if (!stage_mark(cs, kStFfn, err)) return false;
        // with CPU experts in the window the shared expert forks off once the doorbell is published (it no longer
        // competes with it for the GPU's first microseconds); STRATA_SH_FORK_LATE=0 forks at the top as before
        static const bool sh_fork_late_env = [] {
            const char* e = std::getenv("STRATA_SH_FORK_LATE");
            return !e || e[0] != '0';
        }();
        const bool sh_fork = sh_stream_on() && !prof_on_ && sh_cs_ != nullptr && ev_fork_ != nullptr && ev_join_ != nullptr;
        const bool sh_fork_late = sh_fork && sh_fork_late_env && !ar_on();
        cudaStream_t sh_stream = sh_fork ? sh_cs_ : cs;
        cudaEvent_t sh_fk = nullptr;   // STRATA_DECODE_STAGE_TIMERS: the fork's boundary on cs (paired with the shared stream's end)
        if (sh_fork && !sh_fork_late) {
            cudaEventRecord(ev_fork_, cs);
            cudaStreamWaitEvent(sh_cs_, ev_fork_, 0);
            if (stage_cur_ != nullptr && (sh_fk = stage_event(cs, err)) == nullptr) return false;
        }
        // STRATA_RING_GPU: the look-ahead as a graph node.  Layers l+1 and l+2's routers on THIS layer's MoE input (the residual stream
        // changes little from one layer to the next), their top-10 into host-mapped memory before the doorbell below.
        // STRATA_LOOKAHEAD_GPU_STREAM=1 (opt-in; default off: the node on cs).  20 Oct A/B: router stage 4.21 -> 3.55 ms, read wait
        // unchanged (9.30 / 9.29: the hints keep their lead time), but cpu-wait +0.5 ms and decode 52.2 / 52.3, 40.1 / 40.0 tok/s:
        // neutral - decode waits on the CPU miss path, so GPU time saved before the doorbell becomes cpu-wait.  The node runs on its own stream la_cs_, forked
        // here, after gr_read_group(1) has completed mixed_ and before cs's router, so it runs beside the router and is done about
        // when it was on cs, before the doorbell.  It joins back into cs only at the window's end (after the layer loop).
        // STRATA_LOOKAHEAD_GPU_FORK=1 (opt-in; the node on the shared stream sh_cs_, after its fork): the shared stream forks after
        // the doorbell by default, so the hints land later (20 Oct A/B: read wait 9.0 -> 11.4 ms, decode 52.1 -> 51.5 tok/s).
        // With sh_fork the node on sh_cs_ is the opt-in path; with neither, the node stays on cs.
        // The node reads only mixed_ (complete here) and writes only route_pred_logits/dev/weights, which nothing else touches.
        // Host reads of route_pred_host(): each slot is one int32 stored by a single 32-bit kernel store, so the host never sees a
        // torn id; a reader may see the old or the new value of a slot, each a valid expert id or -1, and the readers range-check both.
        // A table that lands later on another stream only makes a hint later.
        static const bool la_gpu_fork_env = [] {
            const char* e = std::getenv("STRATA_LOOKAHEAD_GPU_FORK");
            return e != nullptr && e[0] == '1';
        }();
        static const bool la_gpu_stream_env = [] {
            const char* e = std::getenv("STRATA_LOOKAHEAD_GPU_STREAM");
            return e != nullptr && e[0] == '1';
        }();
        // (route_pred_logits is null on a GPU other than the scratch's - a layer split's later stage: no look-ahead node there)
        const bool la_gpu = strata::kernels::route_pred_active() && strata::kernels::route_pred_logits() != nullptr && n <= 8 &&
                            native_router_topk_supported((int) NE, (int) K) && native_router_enabled();
        const bool la_on_sh = la_gpu && sh_fork && la_gpu_fork_env && !la_learn_win;
        // STRATA_LA_LEARN_NEXT=1 (opt-in, default off): a learning window's look-ahead node (the learner's forward, the GEMVs, the select and
        // the tail) runs on la_cs_ like any other window's node, not on cs.  The window joins la_cs_ before its end (ev_la_done_), so the
        // batch (which waits for the window's end) reads the forward's output as before.  Not with the MTP drafter (its forward shares the node).
        // (STRATA_LA_LEARN_NEXT=2: the same node placement, and the pipelined batch: la_learn_pipe_window, native_router.cu)
        static const bool la_learn_next_env = [] { const char* e = std::getenv("STRATA_LA_LEARN_NEXT"); return e != nullptr && (e[0] == '1' || e[0] == '2'); }();
        const bool la_learn_next = la_learn_next_env && la_learn_win && !strata::kernels::la_mtp_active();
#if !defined(STRATA_USE_HIP)
        const bool la_on_stream = la_gpu && !la_gpu_fork_env && (la_gpu_stream_env || la_learn_next) && la_cs_ != nullptr && ev_la_fork_ != nullptr &&
                                  ev_la_read_done_ != nullptr && ev_la_done_ != nullptr && (!la_learn_win || la_learn_next);
#else
        const bool la_on_stream = false;   // HIP: the node stays on cs (the shared stream's cross-stream cost, as sh_stream_on)
#endif
        static const bool la_edge_skip = [] { const char* e = std::getenv("STRATA_LA_EDGE_SKIP"); return e != nullptr && std::atoi(e) != 0; }();
        static const int la_tail_read_v = strata::core::la_tail_read_level();
        static const bool la_tail_read = la_tail_read_v != 0;   // =2: ranks below lo take the predicted stand-in test too
        auto lookahead_node = [&](cudaStream_t s) -> bool {
            try {
                // STRATA_MTP_LA: in a learning window, the drafter's plain router on the source layer's input, then the learner's forward (once
                // per window: this layer only, before the dists)
                if (la_learn_win && (!loop_on || pass == 0) && l == mtp_src_ && mtp_gate_ != nullptr && strata::kernels::la_mtp_active()) {
                    // the drafter's gate rows: its own expert count mtp_ne_ (set_mtp_la; the route buffer is that wide), not the trunk's NE
                    bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, mtp_gate_, strata::kernels::la_mtp_route(), mtp_ne_, N, mtp_ne_, n, s);
                    strata::kernels::la_mtp_forward(mixed_ + tb * N, n, s);
                }
                // dist 4 (STRATA_LA_LEARN=1 only, after dists 1 and 2: the nearest deadline first in the warm loop); without the learner, dists 1 and 2
                static constexpr int kLookDist[3] = {1, 2, 4};
                const int n_look = la_learn_env_on() ? 3 : 2;
                // the physical layer that runs `dist` steps after this one (-1: none).  Without the loop adapter that is the
                // old l + dist; under it, the schedule's next steps (a core layer's next visit may be on a later pass)
                int64_t tgt[3] = {-1, -1, -1};
                for (int di = 0; di < 3; ++di) {
                    const size_t d = (size_t) kLookDist[di];
                    if (!loop_on) tgt[di] = l + (int64_t) d < g.n_layers ? l + (int64_t) d : -1;
                    else tgt[di] = sidx + d < loop_plan.size() ? loop_plan[sidx + d].layer : -1;
                }
                // SPEC-router-fuse step 1 (STRATA_ROUTER_FUSE=0 or STRATA_ROUTER_FUSE_LA=0: off): the dists' router GEMVs in ONE launch
                // (bf16_gemv_fp32_mmvf_multi3, each output bitwise its single call), the learner's forward per dist where it learns, then the
                // post-GEMV chain of all dists in ONE launch (route_pred_select).  Off, when a predictor replaces dist 1's router (STRATA_LA_MODEL),
                // or when the GEMV declines: the per-dist loop below, as before.
                // --loop-adapter (E4): the predicted ids of a later-pass target feed the prefetch only (the warm, and the edge / tail skip and the
                // mask change only which of them are read ahead).  The visit plans its own real picks from the ids it routes: resident_plan plans
                // on the device only when every pick is resident, and otherwise the host plans every miss at the visit.  So a guess that skipped a
                // read the repair later serves real costs that visit a miss, never a wrong pick; the skip and the mask run on every visit alike.
                bool la_done = false;
                if (la_fuse_la_on() && strata::kernels::route_pred_model_w(tgt[0]) == nullptr) {
                    const uint16_t* wgt[3] = {nullptr, nullptr, nullptr};
                    uint32_t live = 0;
                    for (int di = 0; di < n_look; ++di) {
                        if (tgt[di] < 0) break;
                        const LayerView vt(wt, tgt[di]);
                        const WeightRef* w_next = vt.get("ffn_gate_inp.weight");
                        if (w_next == nullptr || w_next->kind != WeightKind::Bf16InF32) continue;
                        wgt[di] = (const uint16_t*) w_next->data;
                        live |= 1u << di;
                    }
                    // STRATA_LA_NEED: the dists this window computes are read from the device word (null: all of `live`, as before)
                    const uint32_t* need_dev = strata::kernels::route_pred_need_dev();              // the picks (route_pred_select)
                    const uint32_t* gemv_dev = strata::kernels::route_pred_need_gemv_dev();         // the GEMV (learner dists stay on)
                    // STRATA_LA_TIMING under the stage marks (la_parts): one GEMV launch per dist, each stage-marked.  The dists are independent
                    // and each output is the fused launch's own, so only the launch count changes.  Off: the one fused launch, as before.
                    const bool la_parts = la_timing_env() && stage_cur_ != nullptr;
                    // STRATA_LA_GEMV_Q8 (opt-in; route_pred_q8_ready): the GEMV reads the 8-bit copies of the live dists' target routers when each
                    // has one; otherwise the bf16 routers, as before.  The outputs are the same kind (fp32 logits in the same rows).
                    const int8_t* wq[3] = {nullptr, nullptr, nullptr};
                    const float* ws[3] = {nullptr, nullptr, nullptr};
                    bool q8 = la_gemv_q8_env() && strata::kernels::route_pred_q8_ready() && live != 0u;
                    for (int di = 0; q8 && di < n_look; ++di) {
                        if (((live >> di) & 1u) == 0u) continue;
                        wq[di] = strata::kernels::route_pred_q8_w(tgt[di]);
                        ws[di] = strata::kernels::route_pred_q8_s(tgt[di]);
                        q8 = wq[di] != nullptr && ws[di] != nullptr;
                    }
                    // the GEMV of the dists in `bits` (need: the device word of the dists computed, or nullptr)
                    auto gemv_bits = [&](uint32_t bits, const uint32_t* need) -> bool {
                        if (q8)
                            return strata::kernels::bf16_gemv_fp32_mmvf_multi3_q8_need(mixed_ + tb * N, N, wq, ws, bits, need,
                                                                                       strata::kernels::route_pred_logits(), NE, (int64_t) 8 * NE, N, NE, n, s);
                        return strata::kernels::bf16_gemv_fp32_mmvf_multi3_need(mixed_ + tb * N, N, wgt, bits, need,
                                                                                strata::kernels::route_pred_logits(), NE, (int64_t) 8 * NE, N, NE, n, s);
                    };
                    bool gemv_ok = false;
                    if (la_parts) {
                        gemv_ok = live != 0u;
                        for (int di = 0; gemv_ok && di < n_look; ++di) {
                            if (((live >> di) & 1u) != 0u) gemv_ok = gemv_bits(1u << di, gemv_dev);
                            if (!stage_mark(s, kStLaGemv + di, err)) return false;
                        }
                    } else {
                        gemv_ok = live != 0u && gemv_bits(live, gemv_dev);
                    }
                    if (gemv_ok) {
                        for (int di = 0; di < n_look; ++di) {
                            if (((live >> di) & 1u) == 0u) continue;
                            if (la_learn_win) {   // the visit's own buffers: every pass forwards the same way
                                float* const route_di = strata::kernels::route_pred_logits_at(strata::kernels::route_pred_slot(kLookDist[di]));
                                strata::kernels::la_learn_forward_at(la_visit(l, pass), kLookDist[di], mixed_ + tb * N, n, s, route_di);
                            }
                        }
                        if (la_parts && !stage_mark(s, kStLaLearn, err)) return false;   // the learner's forwards (~0 when it does not learn)
                        strata::kernels::RoutePredDist pd[3];
                        for (int di = 0; di < 3; ++di) {
                            strata::kernels::RoutePredDist& p = pd[di];
                            p = strata::kernels::RoutePredDist{};
                            if (((live >> di) & 1u) == 0u) continue;
                            const int dist = kLookDist[di];
                            const int slot = strata::kernels::route_pred_slot(dist);
                            p.logits = strata::kernels::route_pred_logits_at(slot);
                            p.ids = strata::kernels::route_pred_dev(tgt[di], dist);
                            p.w = strata::kernels::route_pred_weights_at(slot);
                            p.layer = tgt[di];
                            if (native_router_topk_supported((int) NE, (int) K) && !route_resident_cfg().win_exact)
                                p.mask = strata::kernels::route_mask_layer(tgt[di], g.n_expert);
                            const bool mres_on = mask_resident_on();
                            p.mres = mres_on && hits_.d_res != nullptr ? hits_.d_res + (tgt[di]) * g.n_expert : nullptr;
                            p.ring = mres_on ? strata::kernels::route_ring_layer(tgt[di], g.n_expert) : nullptr;
                            p.cheap = mres_on ? strata::kernels::route_cheap_layer(tgt[di], g.n_expert) : nullptr;
                            p.res = hits_.d_res != nullptr ? hits_.d_res + (tgt[di]) * g.n_expert : nullptr;
                            p.edge_on = la_edge_skip;
                            p.tail_on = la_tail_read;
                        }
                        if (la_parts) {   // the top-k, then the mask / edge / tail steps: two launches, each stage-marked
                            strata::kernels::route_pred_select(pd, n, la_tail_read_v == 2 ? 1 : 0, s, need_dev, 1);
                            if (!stage_mark(s, kStLaSel, err)) return false;
                            strata::kernels::route_pred_select(pd, n, la_tail_read_v == 2 ? 1 : 0, s, need_dev, 2);
                            if (!stage_mark(s, kStLaTail, err)) return false;
                        } else {
                            strata::kernels::route_pred_select(pd, n, la_tail_read_v == 2 ? 1 : 0, s, need_dev);
                        }
                        la_done = true;
                    }
                }
                for (int di = 0; !la_done && di < n_look; ++di) {
                    const int dist = kLookDist[di];
                    if (tgt[di] < 0) break;
                    const LayerView vt(wt, tgt[di]);
                    const WeightRef* w_next = vt.get("ffn_gate_inp.weight");
                    if (w_next == nullptr || w_next->kind != WeightKind::Bf16InF32) continue;
                    // STRATA_LA_MODEL: the next layer's guess from its trained predictor (on this layer's router input, as it was trained)
                    const uint16_t* w_lam = dist == 1 ? strata::kernels::route_pred_model_w(tgt[0]) : nullptr;
                    bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, w_lam != nullptr ? w_lam : (const uint16_t*) w_next->data,
                                              strata::kernels::route_pred_logits(), NE, N, NE, n, s);
                    if (w_lam != nullptr)
                        strata::kernels::route_pred_bias_add(strata::kernels::route_pred_logits(), strata::kernels::route_pred_model_b(tgt[0]), n, s);
                    // STRATA_LA_LEARN: the leader's slot of the learned correction replaces the guess; this window's input is kept for the training steps
                    if (la_learn_win) strata::kernels::la_learn_forward(la_visit(l, pass), dist, mixed_ + tb * N, n, s);   // (the visit's own buffers, any pass)
                    // the model's own (experts, k): native_router_topk picks the compiled instance by shape (512 x 10 the pinned top-10)
                    native_router_topk(strata::kernels::route_pred_logits(), strata::kernels::route_pred_dev(tgt[di], dist),
                                       strata::kernels::route_pred_weights(), (int) NE, (int) K, n, s);
                    // STRATA_MASK: the guesses follow the target layer's mask by the router's rule (no row_shift: a prefetch, not an output)
                    if (native_router_topk_supported((int) NE, (int) K) && !route_resident_cfg().win_exact)
                        if (const uint8_t* mk = strata::kernels::route_mask_layer(tgt[di], g.n_expert)) {
                            // STRATA_MASK_RESIDENT: the same residency tables of the target layer, so the guesses follow the router's new rule
                            const bool mres = mask_resident_on();
                            strata::kernels::native_route_mask(strata::kernels::route_pred_logits(), strata::kernels::route_pred_dev(tgt[di], dist),
                                                               strata::kernels::route_pred_weights(), mk, n, nullptr, s, nullptr, (int) (tgt[di]), 0,
                                                               mres && hits_.d_res != nullptr ? hits_.d_res + (tgt[di]) * g.n_expert : nullptr,
                                                               mres ? strata::kernels::route_ring_layer(tgt[di], g.n_expert) : nullptr,
                                                               mres ? strata::kernels::route_cheap_layer(tgt[di], g.n_expert) : nullptr);
                        }
                    // STRATA_LA_EDGE_SKIP (decode windows: this node runs only for n <= 8): a predicted rank lo-1 pick that a resident
                    // stand-in within the edge would replace is not read ahead (its id becomes -1; route_pred_edge_skip)
                    if (la_edge_skip && hits_.d_res != nullptr)
                        strata::kernels::route_pred_edge_skip(strata::kernels::route_pred_logits(), strata::kernels::route_pred_dev(tgt[di], dist),
                                                              hits_.d_res + (tgt[di]) * g.n_expert, n, s);
                    // STRATA_LA_TAIL_READ (opt-in): a predicted rank >= lo that the router would serve with a resident stand-in is not read
                    // (its id becomes -1).  The window's budgets are read on the device; under the open rule the kernel returns at once.
                    if (la_tail_read && hits_.d_res != nullptr)
                        strata::kernels::route_pred_tail_read(hits_.d_res + (tgt[di]) * g.n_expert, strata::kernels::route_pred_dev(tgt[di], dist), n, s,
                                                              la_tail_read_v == 2 ? 1 : 0);
                }
            } catch (const std::exception& e) { err = "verify look-ahead node: " + std::string(e.what()); return false; }
            return true;
        };
        if (la_on_stream) {
            cudaEventRecord(ev_la_fork_, cs);
            cudaStreamWaitEvent(la_cs_, ev_la_fork_, 0);
            if (!lookahead_node(la_cs_)) return false;
            cudaEventRecord(ev_la_read_done_, la_cs_);
            la_stream_used = true;
        }
        // the window's rows routed in 2 launches (one router GEMV reading the weight once, one
        // top-10) instead of 2 per token; every row's arithmetic is the single-token call's (STRATA_DEC_BATCH=0: old)
        const WeightRef* w_router = v.get("ffn_gate_inp.weight");
        // S26 STRATA_LFUSE=1: the shared expert's gate row rides in the router GEMV launch, its sigmoid + row scale
        // move into the combine, gate + up share one launch (all bitwise; resident combine path, 2-8 rows only)
        // looped adapter: this pass's router gate LoRA is added to the logits before the top-k (the shared expert's gate row
        // then stays in its own launch, below)
        const bool has_gate_l = loop_on && loop_adapter().has_lora(pass, l, LoopTarget::kMoeGate);
        if (capact_dump && cap_win && n == 1 && l == 0) {
            std::fprintf(stderr, "CAPACT_PTRS pass=%d T=%llu tb=%d n=%d mixed_=%p mixed+tbN=%p logits_=%p w_router=%p x_bf16=%p\n",
                         pass, (unsigned long long) T, tb, n, (const void*) mixed_, (const void*) (mixed_ + (size_t) tb * N),
                         (const void*) logits_, (const void*) (w_router ? w_router->data : nullptr), (const void*) ss.moe.x_bf16);
            try { strata::kernels::capture_act_dump_point(4, mixed_ + (size_t) tb * N, (int) N, cs); } catch (const std::exception& e) { err = "verify capact dump: " + std::string(e.what()); return false; }
            try { strata::kernels::capture_act_dump_point(5, xn_ + (size_t) tb * HC * N, (int) N, cs); } catch (const std::exception& e) { err = "verify capact dump: " + std::string(e.what()); return false; }
            try { strata::kernels::capture_act_dump_point(6, bo_ + (size_t) tb * N, (int) N, cs); } catch (const std::exception& e) { err = "verify capact dump: " + std::string(e.what()); return false; }
            try { strata::kernels::capture_act_dump_point(7, (const float*) w_router->data, 1024, cs); } catch (const std::exception& e) { err = "verify capact dump: " + std::string(e.what()); return false; }
        }
        const WeightRef* w_sgi = (!has_gate_l && lfuse_on(n) && g_lfuse_gate()) ? v.get("ffn_gate_inp_shexp.weight") : nullptr;
        bool sg_ready = false;
        if (has_gate_l && w_router != nullptr) {
            try {
                bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE, N,
                                          NE, n, cs);
                loop_lora_add(mixed_ + (size_t) tb * N, (int) N, logits_ + (size_t) tb * NE, (int) NE, pass, l,
                              LoopTarget::kMoeGate, n, cs);
                if (native_router_enabled() && native_router_topk_supported((int) NE, (int) K))
                    native_router_topk(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, (int) NE, (int) K, n, cs);
                else
                    router_top10(logits_ + tb * NE, n, (int) NE, (int) K, ids_ + tb * K, w_ + tb * K, cs);
            } catch (const std::exception& e) { err = "verify router (loop): " + std::string(e.what()); return false; }
        } else if (dec_batch && n > 1 && w_router != nullptr && native_router_enabled() && native_router_topk_supported((int) NE, (int) K)) {
            try {
                // STRATA_ROUTER_FUSED=1: the GEMV and the top-k in one launch (native_router.cu), for each compiled (experts, k) pair.
                // Taken only without the _aux (STRATA_LFUSE shared-gate) row, which needs the GEMV launch of its own; n <= 4 rows (shared memory).
                if (w_sgi == nullptr && native_router_fused_on() &&
                    native_router_fused_topk_supported(N, NE, (int) K, n, mixed_ + tb * N, N, w_router->data)) {
                    native_router_gemv_topk_fused(mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE,
                                                  ids_ + tb * K, w_ + tb * K, N, NE, (int) K, n, cs);
                } else {
                if (w_sgi != nullptr)
                    sg_ready = bf16_gemv_fp32_mmvf_multi_aux(mixed_ + tb * N, N, (const uint16_t*) w_router->data,
                                                             logits_ + tb * NE, NE, N, NE, n,
                                                             (const uint16_t*) w_sgi->data, sh_g_ + tb, 1, cs);
                if (!sg_ready)
                bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE, N,
                                          NE, n, cs);
                native_router_topk(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, (int) NE, (int) K, n, cs);
                }
            } catch (const std::exception& e) { err = "verify router: " + std::string(e.what()); return false; }
#if defined(STRATA_HIP_GFX906)
        } else if (dec_batch) {
            // gfx906: the Coder's 256-expert router (the native router is 512 x 10 only) for the whole window in one
            // multi-column BF16 projection and one top-k, bitwise the per-token calls (route_window_parity); ~3 ms
            // of a ~55 ms verify window on 2x MI50.  STRATA_ROUTE_PER_TOKEN=1: the per-token calls.
            if (!moe_route_window(wt, g, l, K, ss.moe, mixed_ + tb * N, logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n,
                                  cs, err))
                return false;
#endif
        } else if (dec_batch && !g_no_batch_router && n > 1 && w_router != nullptr && w_sgi == nullptr) {
            // Every shape not taken by the branch above (native routing off, or no compiled instance for (NE, K)): the window router
            // (layer.cpp moe_route_window, until now gfx906-only here) - the window's logits in one column-batched BF16
            // projection and its top-k in one launch, each row bitwise moe_route's own (it falls back to moe_route per row
            // where the native BF16 projection is off, so it is the per-token path exactly).  Row strides are the runtime NE and K.
            if (!moe_route_window(wt, g, l, K, ss.moe, mixed_ + tb * N, logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n,
                                  cs, err))
                return false;
        } else {
        if (capact_dump && cap_win && n == 1 && l == 0) {
            try { strata::kernels::capture_act_dump_point(9, mixed_ + (size_t) tb * N, (int) N, cs); } catch (const std::exception& e) { err = "verify capact dump: " + std::string(e.what()); return false; }
        }
        for (int t = tb; t < te; ++t) {
            MoEBuffers mb = ss.moe;
            mb.logits = logits_ + t * NE; mb.ids = ids_ + t * K; mb.weights = w_ + t * K;
            if (!moe_route(wt, g, l, K, mb, mixed_ + t * N, cs, err, nullptr)) return false;
        }
        if (capact_dump && cap_win && n == 1 && l == 0) {
            try { strata::kernels::capture_act_dump_point(10, mixed_ + (size_t) tb * N, (int) N, cs); } catch (const std::exception& e) { err = "verify capact dump: " + std::string(e.what()); return false; }
            try { strata::kernels::capture_act_dump_point(11, logits_ + (size_t) tb * NE, (int) NE, cs); } catch (const std::exception& e) { err = "verify capact dump: " + std::string(e.what()); return false; }
        }
        }
        // STRATA_ROUTER_TRACE_SCORES (opt-in; off: nothing here): the router's top-N of this group's rows, read from the logits the router just wrote
        // (no second evaluation of the router); its ids and logits go to the host-mapped buffers before the doorbell publishes the picks
        if (rs_n_ > 0) {
            try {
                native_router_topn_record(logits_ + tb * NE, m_rs_ids_ + (size_t) tb * rs_n_, m_rs_lg_ + (size_t) tb * rs_n_, (int) NE, rs_n_, n, cs);
            } catch (const std::exception& e) { err = "verify router scores: " + std::string(e.what()); return false; }
        }
        // SPEC-capture section D: this layer's router top-32 of the group's rows, pass 0 only (a loop pass re-routes the same rows).  The
        // logits are the router's own output on cs, so the sample is ordered after the router and before the next layer overwrites them.
        if (capact_dump && cap_win && n == 1 && l == 0) {
            try { strata::kernels::capture_act_dump_point(1, mixed_ + (size_t) tb * N, N, cs); } catch (const std::exception& e) { err = "verify capact dump: " + std::string(e.what()); return false; }
        }
        if (cap_win && pass == 0) {
            if (capact_dump && l == 0)
                std::fprintf(stderr, "CAPACT_WIN T=%llu tb=%d n=%d pass=%d\n", (unsigned long long) T, tb, n, pass);
            if (capact_dump && n == 1 && l == 0) {
                try { strata::kernels::capture_act_dump_point(8, (const float*) ss.moe.x_bf16, 1024, cs); } catch (const std::exception& e) { err = "verify capact dump: " + std::string(e.what()); return false; }
                std::fprintf(stderr, "CAPACT_DSAMPLE layer=%d tb=%d n=%d logits_+tbNE=%p mixed_+tbN=%p x_bf16=%p\n", l, tb, n,
                             (const void*) (logits_ + (size_t) tb * NE), (const void*) (mixed_ + (size_t) tb * N), (const void*) ss.moe.x_bf16);
            }
            try {
                strata::kernels::capture_router_sample((int) l, logits_ + tb * NE, (int) n, (int) tb, (int) NE, cs);
            } catch (const std::exception& e) { err = "verify capture: " + std::string(e.what()); return false; }
        }
        // SPEC-capture section C: this layer's residual sum of the group's rows, on the captured layers only (every
        // STRATA_CAPTURE_ACT_EVERY-th, default 4), pass 0 only (a loop pass re-runs the same rows).  x is mixed_ - the layer's
        // router input, the residual stream - on cs, where gr_read_group(1) wrote it and before the next layer overwrites it;
        // the sums and the count accumulate on the device into the mapped accumulator (capture_act.cu), which the host reads
        // once at the request's end.  Capture off: no node here (cap_win is false).
        if (cap_win && pass == 0 && strata::kernels::capture_act_active() && strata::kernels::capture_act_captures((int) l)) {
        if (capact_dump && cap_win && n == 1 && l == 0) {
            try { strata::kernels::capture_act_dump_point(2, mixed_ + (size_t) tb * N, N, cs); } catch (const std::exception& e) { err = "verify capact dump: " + std::string(e.what()); return false; }
            try { strata::kernels::capture_act_dump_point(3, logits_ + (size_t) tb * NE, NE, cs); } catch (const std::exception& e) { err = "verify capact dump: " + std::string(e.what()); return false; }
            }
            try {
                strata::kernels::capture_act_accum((int) l, mixed_ + (size_t) tb * N, (int) n, cs);
            } catch (const std::exception& e) { err = "verify capture: " + std::string(e.what()); return false; }
        }
        // STRATA_LOOP_SKIP=measure: the router's top-1 minus top-2 weight of each row of this group, at the core's last layer on pass 1 (the
        // router's own output, before any mask or stand-in).  Kind 3 of the per-row buffer, q 0; one row per token.
        if (lp_row_ != nullptr && loop_on && pass == 0 && l == loop_adapter().core_end - 1)
            strata::kernels::loop_row_margin(w_ + tb * K, (int) K, (int) n,
                                             lp_row_ + strata::kernels::loop_own_row_index(3, loop_adapter().extra_passes(), (int) lp_rows_, 0, (int) tb),
                                             cs);
        // --state-gate: the router's raw top-1 (rank 0, descending order) of each row of this group, before any mask or stand-in moves a pick.
        // Pass 0 of a decode window only (n <= kVerifyMaxT); a device copy, so the window graph stays one graph.
        if (rt_on_ && pass == 0 && n <= strata::kernels::kVerifyMaxT &&
            cudaMemcpy2DAsync(rt_top1_ + l * strata::kernels::kVerifyMaxT + tb, sizeof(int32_t), ids_ + tb * K, K * sizeof(int32_t), sizeof(int32_t),
                              (size_t) n, cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
            err = "verify: the state gate's router copy failed";
            return false;
        }
        // --loop-adapter: the router's own picks of this group, before any mask or stand-in move of this pass.  Pass 1 saves them (the record);
        // a later pass counts the picks that a pass-1 substitute served.  Both are device launches only (no host round trip).
        if (lp_first) strata::kernels::loop_pick_save(ids_ + tb * K, lp_or, n, tb, cs);
        if (lp_later) strata::kernels::loop_pick_count(ids_ + tb * K, lp_or, lp_sb, n, tb, lp_cnt_, cs);
        // STRATA_ROUTE_WEIGHT_STATS (measurement): the router's own weights of this group, before the prior, the mask and the stand-ins move a pick
        if (g_wstat_on) strata::kernels::route_weight_stats_record(w_ + tb * K, (int) n, (int) K, cs);
        // type 4: the later pass's entries that pass 1 served real (the pass-1 rank to reuse, or -1); the stand-ins and the mask keep them real
        if (lp_later && strata::kernels::loop_keeps(lp_type)) strata::kernels::loop_reuse_mark(ids_ + tb * K, lp_or, lp_sb, (int) n, (int) tb, lp_ru, lp_cnt_, cs);
        // the look-ahead node: on la_cs_ (above) or the shared stream (STRATA_LOOKAHEAD_GPU_FORK=1), else here on cs
        // (the node on cs is the window's prediction stage: a mark before it, one after; the node's learner forward is inside it)
        if (la_gpu && !la_on_sh && !la_on_stream && (!stage_mark(cs, kStOther, err) || !lookahead_node(cs) || !stage_mark(cs, kStLa, err))) return false;
        // SPEC-router-fuse step 2 (STRATA_ROUTER_FUSE_POST=0 or STRATA_ROUTER_FUSE=0: off): the layer's mask, its stand-in stage and the learner's
        // label are one launch (native_route_post, below) when the mask or the stand-ins are on; the label is copied there, after route_prior
        // (which writes ids and weights, not the logits).  Otherwise the separate calls, as before.
        // STRATA_CAPTURE: this group's stand-in candidates start at -1 (0xFF bytes); the route stage writes the kept picks' candidates, and
        // a group the route stage does not run (the loop's exact pass) keeps -1.  Off: no buffer, no call.
        if (m_cand_ != nullptr) cudaMemsetAsync(m_cand_ + (size_t) tb * K, 0xFF, (size_t) n * K * sizeof(int32_t), cs);
        const strata::kernels::SubfitRoute sub_r = subfit_route_(l, (int) tb);   // SPEC-substitute-fit stage 2 (all null: off)
        // (--loop-adapter type 1, a later pass: no mask and no stand-in stage, so the picks are the router's)
        const bool own_mask_on = !lp_exact && native_router_topk_supported((int) NE, (int) K) && !route_resident_cfg().win_exact && strata::kernels::route_mask_layer(l, g.n_expert) != nullptr;
        const bool own_res_on = !lp_exact && route_resident_cfg().margin > 0.0f && native_router_topk_supported((int) NE, (int) K) && hits_.d_res != nullptr;
        const bool post_own = router_post_on() && native_router_topk_supported((int) NE, (int) K) && (own_mask_on || own_res_on);   // (an unsupported shape: the separate calls below)
        // The mask and the post have kernels for the pinned shapes (512 x 10, 256 x 8) only: for another shape they are off, with one note each
        // (route_shape_off_note). The stand-ins run for any k (route_resident_k_supported). The plain routing above and below takes the generic path.
        if (!lp_exact && !native_router_topk_supported((int) NE, (int) K) && strata::kernels::route_mask_layer(l, g.n_expert) != nullptr)
            strata::kernels::route_shape_off_note("STRATA_MASK", (int) NE, (int) K);
        const bool label_pass = la_learn_win;   // every visit labels its own rows (la_visit): a later pass no longer overwrites pass 0
        float* const lab_dev = post_own && label_pass ? strata::kernels::la_learn_label_dev(la_visit(l, pass), n) : nullptr;
        // STRATA_LA_LEARN: this layer's router logits are the label of this window's batch (copied here; the batch runs after the window)
        if (label_pass && lab_dev == nullptr) {
            try {
                strata::kernels::la_learn_label(la_visit(l, pass), logits_ + tb * NE, n, cs);
            } catch (const std::exception& e) { err = "verify look-ahead learner: " + std::string(e.what()); return false; }
        }
        // STRATA_ROUTE_PRIOR=lambda (opt-in, changes the output): the top-10 picked again with a logit bonus for the
        // resident experts; the weights stay the router's (route_prior.cu)
        // STRATA_SUBFIT_LOG (opt-in): row 0's router picks before route-resident (the probe's "not replaced" test compares against them)
        if (sp_on_ && lrn_gate_ != nullptr && tb == 0)
            strata::kernels::subfit_probe_pre(ids_, lrn_rec_, lrn_gate_, (int) l, K, sp_.pre, sp_.clean, sp_.flag, cs);
        static const float route_prior = [] { const char* v = std::getenv("STRATA_ROUTE_PRIOR"); return v ? (float) std::atof(v) : 0.0f; }();
        if (route_prior > 0.0f && strata::kernels::route_shape_generic((int) NE, (int) K) && hits_.d_res != nullptr && !lp_exact)
            route_prior_top10(logits_ + tb * NE, hits_.d_res + l * g.n_expert, route_prior, ids_ + tb * K, w_ + tb * K, n, (int) NE,
                              (int) K, cs);
        if (post_own) {
            try {
                strata::kernels::RoutePostArgs pa{};
                pa.logits = logits_ + tb * NE; pa.ids = ids_ + tb * K; pa.weights = w_ + tb * K;
                pa.n_tok = (int) n; pa.layer = (int) l; pa.row_base = (int) tb;
                pa.mask = own_mask_on ? strata::kernels::route_mask_layer(l, g.n_expert) : nullptr;
                const bool mres = mask_resident_on();   // STRATA_MASK_RESIDENT: this layer's residency tables (the rule's `cheap`)
                pa.mev = n <= 8 ? mev_ : nullptr;
                pa.mres = mres && hits_.d_res != nullptr ? hits_.d_res + l * g.n_expert : nullptr;
                pa.mring = mres ? strata::kernels::route_ring_layer(l, g.n_expert) : nullptr;
                pa.mcheap = mres ? strata::kernels::route_cheap_layer(l, g.n_expert) : nullptr;
                pa.row_shift = n <= 8 && row_shift_ != nullptr ? row_shift_ + tb : nullptr;
                pa.res = own_res_on ? hits_.d_res + l * g.n_expert : nullptr;
                pa.rstats = rr_stats_ != nullptr ? rr_stats_ + (n <= 8 ? 4 : 0) : nullptr;
                // the swap round's demand (want, rows) decides the slot layout: with the loop adapter an extra pass counts
                // only under STRATA_LOOP_SLOTS=1 (loop_counts_step); the stand-ins, mask and learners count every pass
                const bool slot_count = loop_counts_step(pass);
                pa.want = slot_count && n <= 8 && !strata::kernels::route_rows_counting() ? strata::kernels::route_want_layer(l, g.n_expert) : nullptr;
                pa.rows = slot_count && n <= 8 ? strata::kernels::route_rows_layer(l) : nullptr;
                pa.repl = n <= 8 ? strata::kernels::route_repl_layer(l, g.n_expert) : nullptr;
                pa.rring = n <= 8 ? strata::kernels::route_ring_layer(l, g.n_expert) : nullptr;
                pa.rcheap = n <= 8 ? strata::kernels::route_cheap_layer(l, g.n_expert) : nullptr;
                pa.bstats = rr_stats_ != nullptr ? rr_stats_ + 9 : nullptr;
                pa.pair_c = lrn_c_ != nullptr && !standin_learn_observe_env() ? lrn_c_ + (size_t) l * NE * NE : nullptr;
                pa.lrn_rec = lrn_rec_ != nullptr ? lrn_rec_ + (size_t) tb * 4 : nullptr;
                pa.sub = &sub_r;
                pa.lp = &lp_pick;   // --loop-adapter type 3 (off: lp_pick.on is false)
                pa.cand = m_cand_ != nullptr ? m_cand_ + (size_t) tb * K : nullptr;   // STRATA_CAPTURE: the stand-in candidates (device)
                pa.pair_pe = lrn_pe_ != nullptr ? lrn_pe_ + (size_t) l * NE * NE : nullptr;
                pa.label = lab_dev;
                strata::kernels::native_route_post(pa, cs);
            } catch (const std::exception& e) { err = "verify route-post: " + std::string(e.what()); return false; }
        }
        // STRATA_MASK (opt-in, changes the output): the layer's masked picks move before the stand-ins see them; each move adds its w x gap to
        // the row's row_shift (the flip re-check's risk).  The flip re-check's exact re-run (win_exact) runs unmasked.
        if (!post_own) {
        if (native_router_topk_supported((int) NE, (int) K) && !route_resident_cfg().win_exact && !lp_exact) {
            if (const uint8_t* mk = strata::kernels::route_mask_layer(l, g.n_expert)) {
                try {
                    // STRATA_MASK_RESIDENT: this layer's residency tables (the rule's `cheap`); none when it is off (the old rule)
                    const bool mres = mask_resident_on();
                    strata::kernels::native_route_mask(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, mk, n,
                                                       n <= 8 && row_shift_ != nullptr ? row_shift_ + tb : nullptr, cs,
                                                       n <= 8 ? mev_ : nullptr, (int) l, (int) tb,   // (STRATA_MASK=learn: the list)
                                                       mres && hits_.d_res != nullptr ? hits_.d_res + l * g.n_expert : nullptr,
                                                       mres ? strata::kernels::route_ring_layer(l, g.n_expert) : nullptr,
                                                       mres ? strata::kernels::route_cheap_layer(l, g.n_expert) : nullptr, &sub_r, &lp_pick);
                } catch (const std::exception& e) { err = "verify mask: " + std::string(e.what()); return false; }
            }
        }
        if (route_resident_cfg().margin > 0.0f && NE <= 512 && strata::kernels::route_resident_k_supported((int) K) && hits_.d_res != nullptr && !lp_exact) {   // any expert count up to 512 (RouteCfg::ne), any compiled top-k
            // STRATA_ROUTE_RESIDENT: after the router, before the plan/doorbell read ids_/w_ (opt-in, changes the output)
            try {
                native_route_resident(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, hits_.d_res + l * g.n_expert, n,
                                      rr_stats_ != nullptr ? rr_stats_ + (n <= 8 ? 4 : 0) : nullptr, cs,
                                      n <= 8 && !strata::kernels::route_rows_counting() ? strata::kernels::route_want_layer(l, g.n_expert) : nullptr,
                                      n <= 8 ? strata::kernels::route_rows_layer(l) : nullptr,
                                      n <= 8 ? strata::kernels::route_repl_layer(l, g.n_expert) : nullptr,
                                      n <= 8 ? strata::kernels::route_ring_layer(l, g.n_expert) : nullptr,
                                      n <= 8 ? strata::kernels::route_cheap_layer(l, g.n_expert) : nullptr,
                                      rr_stats_ != nullptr ? rr_stats_ + 9 : nullptr,   // STRATA_ROUTE_BUDGET counters [9..11], STRATA_ROUTE_BUDGET_TAIL [12..13]
                                      n <= 8 && row_shift_ != nullptr ? row_shift_ + tb : nullptr,   // STRATA_FRAGILE_RECHECK: this group's rows
                                      lrn_c_ != nullptr && !standin_learn_observe_env() ? lrn_c_ + (size_t) l * NE * NE : nullptr,   // STRATA_STANDIN_LEARN: the layer's corrections (=observe: none applied)
                                      lrn_rec_ != nullptr ? lrn_rec_ + (size_t) tb * 4 : nullptr, (int) l,
                                      lrn_pe_ != nullptr ? lrn_pe_ + (size_t) l * NE * NE : nullptr,
                                      n <= 8 ? mev_ : nullptr, (int) tb, nullptr, &sub_r, &lp_pick,   // (STRATA_MASK=learn: this layer's replaced picks, by row; SPEC-substitute-fit: sub_r; --loop-adapter: lp_pick)
                                      m_cand_ != nullptr ? m_cand_ + (size_t) tb * K : nullptr);   // STRATA_CAPTURE: the stand-in candidates (device)
            } catch (const std::exception& e) { err = "verify route-resident: " + std::string(e.what()); return false; }
        }
        }   // !post_own
        // --loop-adapter: pass 1 marks the ranks whose served pick is not the router's (a substitute or a mask move), after every stage above
        if (lp_first) strata::kernels::loop_pick_mark(ids_ + tb * K, lp_or, lp_sb, n, tb, lp_cnt_, cs);
        // STRATA_SUBFIT_LOG (opt-in): the stand-in rows' layer input; row 0's probe flags, weights and input after route-resident
        if ((sp_on_ || x_on_) && lrn_gate_ != nullptr) {   // (x_on_ alone: the layer input only, for the learner)
            strata::kernels::subfit_capture_x(mixed_ + (size_t) tb * N, lrn_rec_ + (size_t) tb * 4, lrn_gate_, (int) l,
                                              lrn_x_ + (size_t) tb * N, N, n, cs);
        }
        if (shd_on_ && lrn_gate_ != nullptr && tb == 0)   // shadow samples: row 0's picks and input (device-gated: gate[3] == 2)
            strata::kernels::subfit_shadow_xi(ids_, mixed_, lrn_gate_, (int) l, (int) K, N, shd_ids_, shd_x_, cs);
        if (sp_on_ && lrn_gate_ != nullptr) {
            if (tb == 0 && hits_.d_res != nullptr)
                strata::kernels::subfit_probe_post(ids_ + tb * K, w_ + tb * K, hits_.d_res + l * g.n_expert, sp_.pre, sp_.clean, lrn_gate_,
                                                   mixed_ + (size_t) tb * N, (int) l, K, N, sp_.x, sp_.w, sp_.flag, cs);
        }
        if (!stage_mark(cs, kStRouter, err)) return false;
        qdh_pre_stage(l, tb, n, mixed_ + (size_t) tb * N, cs, pass, last_pos0_, w_ + tb * K, (int) K,
                      (ss.ple.ready() && ple_stage()) ? ple_ + (size_t) tb * N : nullptr);   // QDH pool rows: the donor's device part before the doorbell (no-op unless a pool row)
        if (ar_on()) {
            resident_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                          hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                          plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, nullptr, 0, cs, m_plan_err_);
        } else {
            // --loop-adapter types 4/6, a later pass: the reused entries are encoded (-(id)-2, what the host publishes) before the device plan
            // reads the ids, so a reused real pick is neither planned nor a miss there (its output is restored at the combine)
            const bool enc = lp_later && strata::kernels::loop_keeps(lp_type);
            if (enc) strata::kernels::loop_reuse_encode(ids_ + tb * K, lp_ru, lp_enc_ + tb * K, (int) n, (int) tb, cs);
            // E-6 (STRATA_VERIFY_DEVICE_PLAN) or the later-pass device plan: every routed expert resident, this group's plan without the host
            const bool dplan_s = device_plan_ || dpl;   // (E7: every visit of a window with dpl plans on the device, pass 0 included)
            // the later-pass device plan lets a step skip the host's wait, so this step's doorbell must not overwrite the group's ids, x and
            // weights before the host has read the previous step of the group (its flag is raised after its pool): a bound, one step deep
            if (dpl && sidx >= 1)
                wait_flag_ge(m_flag_, (uint32_t) ((int64_t) (sidx - 1) * G + grp + 1), cs);
            if (dplan_s)
                resident_plan(enc ? lp_enc_ + tb * K : ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                              hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                              plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, skip_ + grp,
                              (uint32_t) ((int64_t) sidx * G + grp + 1), cs);
            // STRATA_DECODE_STAGE_TIMERS counters of a later pass (device, read at the print): the calls, the skips, the reused misses
            if (lp_later && hits_.d_res != nullptr)
                strata::kernels::loop_plan_count(ids_ + tb * K, enc ? lp_ru : nullptr, hits_.d_res + l * g.n_expert, (int) g.n_expert, (int) n,
                                                 (int) tb, dplan_s ? skip_ + grp : nullptr, (uint32_t) ((int64_t) sidx * G + grp + 1), lp_cnt_, cs);
#if defined(STRATA_USE_HIP)
            if (g_doorbell_store)   // #649 A/B: the step's ring stored, not incremented over PCIe
                doorbell_publish_value(xm, ids_ + tb * K, w_ + tb * K, (int64_t) n * N, (int64_t) n * K, m_x_ + tb * N,
                                       m_ids_ + tb * K, m_w_ + tb * K, m_seq_, (uint32_t) ((int64_t) sidx * G + grp + 1), cs);
            else
#endif
            // #578: the helper GPUs reduce with the routing weights - publish them; set_always_publish: the rows
            // whatever the device's residency table says (pipelined windows)
            if (remote_opt_ || always_publish_ || g_always_publish)
                doorbell_publish(xm, ids_ + tb * K, w_ + tb * K, (int64_t) n * N, (int64_t) n * K, m_x_ + tb * N,
                                 m_ids_ + tb * K, m_w_ + tb * K, m_seq_, cs);
            else {
                // --loop-adapter type 4: a later pass publishes its reused entries encoded (-(id)-2) so that the host dispatch computes nothing
                // for them; the combine restores their pass-1 outputs whether or not the host skipped them
                const int32_t* pub_ids = ids_ + tb * K;
                if (enc) pub_ids = lp_enc_ + tb * K;   // (encoded above, before the device plan)
                const int32_t* layer_res = hits_.d_res != nullptr ? (hits_.d_res + l * g.n_expert) : nullptr;
                // the routing weights go with the ids (k floats): STRATA_TAIL_WEIGHT and the live per-layer thresholds read them on the host.  Until 24 Nov this publish left them
                // out, so h_w_ stayed zero and the weight rule skipped every missed tail expert whatever its weight.
                doorbell_publish_res(xm, pub_ids, layer_res, (int) g.n_expert, (int64_t) n * N, (int64_t) n * K,
                                     m_x_ + tb * N, m_ids_ + tb * K, m_seq_, cs, w_ + tb * K, m_w_ + tb * K);
            }
            if (sh_fork_late) {
                cudaEventRecord(ev_fork_, cs);
                cudaStreamWaitEvent(sh_cs_, ev_fork_, 0);
                if (stage_cur_ != nullptr && (sh_fk = stage_event(cs, err)) == nullptr) return false;
            }
        }
        if (!stage_mark(cs, kStDoor, err)) return false;
        if (!stage_mark(cs, kStOther, err)) return false;   // what came after the doorbell before the shared expert's stamp
        stamp(l, 17, grp);
        bool qdedup = false;   // STRATA_VERIFY_QDEDUP took effect: the experts' q8_1 image of xm is already made
        {
            const WeightRef *wgi = need(v, "ffn_gate_inp_shexp.weight", err), *wsg = need(v, "ffn_gate_shexp.weight", err),
                            *wsu = need(v, "ffn_up_shexp.weight", err), *wsd = need(v, "ffn_down_shexp.weight", err);
            if (!wgi || !wsg || !wsu || !wsd) return false;
            if (!native_of(wsg, v.name("ffn_gate_shexp.weight"), err) || !native_of(wsu, v.name("ffn_up_shexp.weight"), err) ||
                !native_of(wsd, v.name("ffn_down_shexp.weight"), err))
                return false;
            NativeSharedWeights nsw;
            nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
            nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
            nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
            nsw.q8_1 = sh_fork ? sh_xq_ : xq_;
            // STRATA_LOOKAHEAD_GPU_FORK: the look-ahead node first on the shared stream (after the fork, before ev_join_)
            if (la_on_sh && !lookahead_node(sh_stream)) return false;
            // STRATA_VERIFY_QDEDUP=1 (not with the forked shared-expert stream, which quantizes into its own buffer): the
            // experts' q8_1 image of xm is made first and the shared expert's gate/up read it (quantize_q8_1_rows and
            // native_quantize_q8_1 write the same bytes)
            // With the forked shared stream (sh_fork): the experts' quantize goes on cs first, and sh_cs_ waits on an event
            // recorded after it, so the shared expert reads the same image (q8_ffn keeps the old path: no qdedup with sh_fork)
            const bool sh_q8_first = sh_fork && g_qdedup() && strata::kernels::cpu::expert_layout().native && !q8_ffn;
            qdedup = sh_q8_first || (g_qdedup() && !sh_fork && strata::kernels::cpu::expert_layout().native);
            if (sh_q8_first) {
                quantize_q8_1_rows(xm, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
                cudaEventRecord(ev_q8_, cs);
                cudaStreamWaitEvent(sh_stream, ev_q8_, 0);
            } else if (qdedup && !q8_ffn) quantize_q8_1_rows(xm, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
            if (!shared_expert_native_bf16_enabled()) {
                static const bool no_sh_batch = [] { const char* v = std::getenv("STRATA_NO_SH_BATCH"); return v != nullptr && std::atoi(v) != 0; }();
                if (dec_batch && !no_sh_batch) f32_to_bf16_bulk(mixed_ + tb * N, sh_bf16_ + tb * N, (int64_t) n * N, sh_stream);   // contiguous rows
                else for (int t = tb; t < te; ++t) f32_to_bf16_bulk(mixed_ + t * N, sh_bf16_ + t * N, N, sh_stream);
            }
            try {
                shared_expert_multi(n, xm, sh_bf16_ + tb * N, nsw, (const uint16_t*) wgi->data, sh_gate_ + (size_t) tb * g.n_ff,
                                    sh_up_ + (size_t) tb * g.n_ff, sh_g_ + tb, shared_ + tb * N, N, g.n_ff, sh_stream,
                                    qdedup ? (const void*) (nat_xq_ + (size_t) tb * (N / 32) * 36) : nullptr,
                                    (sg_ready ? 1 : 0) | (lfuse_on(n) && g_lfuse_pair() ? 2 : 0),
                                    loop_on ? pass : -1, l);
                sg_gated_[grp] = sg_ready;
            } catch (const std::exception& e) {
                err = std::string("verify shared expert: ") + e.what();
                return false;
            }
            if (sh_fk != nullptr) {   // the shared stream's end, paired with its fork (not in the cs chain)
                cudaEvent_t sh_end = stage_event(sh_cs_, err);   // before ev_join_: the join back to cs covers this node
                if (sh_end == nullptr) return false;
                stage_cur_->shared.push_back({sh_fk, sh_end});
            }
            if (sh_fork) cudaEventRecord(ev_join_, sh_cs_);
        }
        if (strata::kernels::cpu::expert_layout().native) {
            if (!qdedup)
                if (!q8_ffn) quantize_q8_1_rows(xm, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
        } else
            quantize_q8_0_scaled(xm, hit_xq_ + (size_t) tb * (N / 32) * 34, hit_xs_ + (size_t) tb * (N / 32), (int64_t) n * N, cs);
        stamp(l, 18, grp);
        if (!stage_mark(cs, kStShared, err)) return false;   // the cs side of the shared expert (its stream: the pair above)
        return true;
    };

    // ---------------------------------------------------------------- post(l, group): experts, combine
    static const bool fuse_head_gr_env = [] {
        const char* e = std::getenv("STRATA_FUSE_HEAD_GR");
        return e && e[0] == '1';
    }();
    // (E12) with a loop the fused head stays on: the final step's R_mprev copy runs after the head's write (the head section).  One case
    // keeps its own write: a LoopCD on the final residual must run before the head reads it.  LOOP_SKIP=measure reads the residual
    // before the write, so it keeps the write too.
    const bool loop_mprev_last = loop_on && loop_plan.back().materialize_after && loop_plan.back().save_mprev_after;
    const bool loop_cd_last = loop_mprev_last && loop_plan.back().pass == loop_adapter().num_passes - 1 && loop_adapter().cd_omega != 0.0f;
    const bool fuse_head_gr = fuse_head_gr_env && (le_ == g.n_layers) && (head_ != nullptr && head_->loaded()) &&
                              !cvec().covers(g.n_layers - 1) && !loop_cd_last && !(loop_on && lp_skip_ != nullptr);
    auto post = [&](size_t sidx, int grp) -> bool {
        const LoopStep& stp = loop_plan[sidx];
        const int64_t l = stp.layer;
        const int pass = stp.pass;
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
        const uint32_t ring = (uint32_t) ((int64_t) sidx * G + grp + 1);
        stage_later_ = loop_on && pass > 0;
        const bool dplan_s = device_plan_ || dpl;   // this step's device plan (E-6, or the loop's device plan for every visit): the same as in pre
        const int64_t cap = (int64_t) n * K, capx = (int64_t) max_t_ * K;
        int32_t* pl = plan_ + (size_t) grp * (size_t) (plan_i32_ + 16);
        const int32_t* p_counts = pl;
        const int32_t* p_start = pl + 4;
        const int32_t* p_dst = p_start + capx + 1;
        const int32_t* p_tok = p_dst + capx;
        const int64_t ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        const unsigned long long* p_ptr = (const unsigned long long*) (pl + ptr_off);
        const unsigned long long* p_ptr2 = p_ptr + capx;
        const int32_t* p_start2 = pl + ptr_off + 4 * capx;
        float* hit_out = hit_out_ + (size_t) tb * K * N;
        float* parts_out = parts_ + (size_t) tb * K * N;
        const auto& lay = strata::kernels::cpu::expert_layout();
        // plan v0.3 P6: the VRAM groups now; the PCIe groups once the copy engine has landed them in staging.
        // `gy`: the native launch's groups side by side (0: cap, one block row per possible group).
        auto grouped = [&](const unsigned long long* gp, const int32_t* gs, const int32_t* gn, int64_t gy, float* dst_buf) {
            if (lay.native) {
                // the layer's GGUF formats (i-quant gate/up, Q2_0 / IQ4_NL down)
                const auto& f = lay.fmt[(size_t) l];
                const NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
                native_expert_grouped(L, gp, gs, gn, p_dst, p_tok, cap, cap,
                                      nat_xq_ + (size_t) tb * (N / 32) * 36, hit_scratch_, dst_buf, cs, gy);
            } else {
                moe_grouped_s2(gp, gs, gn, p_dst, p_tok, cap, cap, hit_xq_ + (size_t) tb * (N / 32) * 34,
                               hit_xs_ + (size_t) tb * (N / 32), hit_scratch_, dst_buf, cs);
            }
        };
        bool hits_in_combine = false;
        bool lp_reuse_fused = false;   // E3: a later pass's combine takes the reused picks from the record (the restore is then folded in)
        if (latent_) {
            // latent-experts branch: the experts at the latent width.  D ran in `pre` (xlq = the q8_1 rows of xl, row token*G + group).  Here: the GPU's
            // share (the VRAM groups, the PCIe groups) as A, the CPU pool's A rows merged in, then U for every route into `parts_out`, which
            // the combine reads as it reads any expert rows - so none of the old hit-add or CPU-row paths below applies.
            wait_flag_ge(m_flagA_, ring, cs);                  // the pool published this group's GPU plan
            copy_i32_from_mapped(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
            if (!stage_mark(cs, kStPlan, err)) return false;
            stamp(l, 19, grp);
            strata::kernels::latent_plan_rows(const_cast<int32_t*>(p_tok), p_dst, p_counts, ids_ + (size_t) tb * K,
                                              lat_labels_dev_ + (size_t) l * (size_t) lat_E_, lat_E_, tb, lat_G_, (int) K, cs);
            float* ylg = lat_yl_ + (size_t) tb * K * (size_t) lat_ELL_;
            float* yfull = lat_yfull_ + (size_t) tb * K * (size_t) lat_ELL_;
            const auto& LF = lay.fmt[(size_t) l];
            const NativeExpertLayout La = native_expert_layout(LF.gu_type, LF.d_type, (int) lat_ELL_, LF.n_ff);
            native_expert_grouped(La, p_ptr, p_start, p_counts, p_dst, p_tok, cap, cap, lat_xlq_, hit_scratch_, ylg, cs, 0);   // the VRAM groups
            stamp(l, 20, grp);
            if (!stage_mark(cs, kStVram, err)) return false;
            wait_flag_ge(m_flagB_, ring, cs);                  // the PCIe share is in staging (DMA) or mapped
            if (!stage_mark(cs, kStPcieWait, err)) return false;
            if (sink_.pcie_mode == 2 && staging_ != nullptr) { // stage it with a copy kernel, then point at staging (G == 1 here)
                uint8_t* stage = staging_ + (size_t) (grp * kStagingBlobs) * lay.max_blob;
                fetch_blobs(p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), (int) kStagingBlobs, cs);
                rebase_ptrs((unsigned long long*) p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), cs);
            }
            stamp(l, 21, grp);
            native_expert_grouped(La, p_ptr2, p_start2, p_counts + 2, p_dst, p_tok, cap, cap, lat_xlq_, hit_scratch_, ylg, cs, kPcieGroupRows);
            stamp(l, 22, grp);
            if (!stage_mark(cs, kStPcieExp, err)) return false;
            wait_flag_ge(m_flag_, ring, cs);                   // the CPU pool's A rows are in the mapped rows (latent width, stride ELL)
            if (!stage_mark(cs, kStCpuWait, err)) return false;
            stamp(l, 23, grp);
            // the CPU rows into yfull (the GPU's own rows zeroed there), then the GPU's A rows added at their routes: yfull = every route's A row
            copy_rows_from_mapped(yfull, m_ymiss_ + (size_t) tb * K * (size_t) lat_ELL_, (int64_t) n * K, lat_ELL_, p_dst, p_counts + 1, cs);
            moe_hit_add(yfull, ylg, p_dst, p_counts + 1, cap, lat_ELL_, cs);
            const size_t xlrow = (size_t) (lat_ELL_ / 32) * 36;
            quantize_q8_1_rows(yfull, cap, (int) lat_ELL_, lat_uq_ + (size_t) tb * K * xlrow, cs);
            strata::kernels::latent_u_grouped(lat_u_ + (size_t) l * lat_u_layer_, lat_uq_ + (size_t) tb * K * xlrow, ids_ + (size_t) tb * K,
                                              lat_labels_dev_ + (size_t) l * (size_t) lat_E_, lat_E_, cap, (int) lat_ELL_, (int) N, parts_out, cs, lat_fmt_, (int) lat_G_, lat_u_packed_);
            stamp(l, 24, grp);
        } else
        if (ar_on()) {
            if (!stage_mark(cs, kStPlan, err)) return false;   // no plan wait on this path: plan-wait reads ~0
            stamp(l, 19, grp);
            grouped(p_ptr, p_start, p_counts, 0, parts_out);
            stamp(l, 20, grp);
            if (!stage_mark(cs, kStVram, err)) return false;
        } else {
            if (dplan_s) {   // E-6 / later pass: skipped when the device planned this group (all its experts resident)
                wait_flag_ge_or(m_flagA_, ring, skip_ + grp, cs);
                copy_i32_from_mapped_unless(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, skip_ + grp, ring, cs);
            } else {
                if (fuse_wait_on() && !prof_on_ && m_bal_ == nullptr) {   // 143-amdk: one launch for the wait and the copy
                    wait_copy_i32_from_mapped(m_flagA_, ring, pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
                } else {
                if (m_bal_ != nullptr)   // set_pcie_balance: the GPU's share starts as the plan arrives
                    wait_flag_ge_stamped(m_flagA_, ring, nullptr, m_bal_ + ((int64_t) sidx * 2 + grp) * 4, cs);
                else
                    wait_flag_ge(m_flagA_, ring, cs);              // the pool published this group's GPU plan
                copy_i32_from_mapped(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
                }
            }
            if (!stage_mark(cs, kStPlan, err)) return false;   // plan-wait: the GPU plan's flag and its copy
            stamp(l, 19, grp);
            // STRATA_PCIE_EARLY: the PCIe share's fetch starts on pf_cs_ as soon as the plan is on the device and the host has published the
            // share (flag B), while cs runs the VRAM groups; the join below makes the PCIe groups wait for it.  cs keeps its own (stamped)
            // wait on flag B, so the balance's timestamps mean what they did.  The staging region is this group's, reused only by the same
            // group of the next layer, whose fork comes after this layer's PCIe groups on cs.
            // (E7) with a device plan (dplan_s) the fork is recorded after the plan copy above, so the PCIe share's plan is on the stream; the
            // host's flag B is waited with the same skip word as the main path below (a device-planned group may not raise it)
            const bool pf_early = pf_cs_ != nullptr && sink_.pcie_mode == 2 && staging_ != nullptr && !prof_on_;
            if (pf_early) {
                cudaEventRecord(ev_pf_fork_, cs);
                cudaStreamWaitEvent(pf_cs_, ev_pf_fork_, 0);
                if (dplan_s) wait_flag_ge_or(m_flagB_, ring, skip_ + grp, pf_cs_);
                else wait_flag_ge(m_flagB_, ring, pf_cs_);
                const int64_t per_e = G == 2 ? kStagingBlobs / 2 : kStagingBlobs;
                uint8_t* stage_e = staging_ + (size_t) (grp * per_e) * lay.max_blob;
                fetch_blobs(p_ptr2, p_counts + 2, stage_e, (int64_t) lay.blob_bytes(l), (int) per_e, pf_cs_);
                rebase_ptrs((unsigned long long*) p_ptr2, p_counts + 2, stage_e, (int64_t) lay.blob_bytes(l), pf_cs_);
                cudaEventRecord(ev_pf_join_, pf_cs_);
            }
            grouped(p_ptr, p_start, p_counts, 0, hit_out);
            stamp(l, 20, grp);
            if (!stage_mark(cs, kStVram, err)) return false;   // vram-experts: the resident groups
            if (dplan_s) wait_flag_ge_or(m_flagB_, ring, skip_ + grp, cs);
            else if (m_bal_ != nullptr)   // set_pcie_balance: the PCIe part starts
                wait_flag_ge_stamped(m_flagB_, ring, m_bal_ + ((int64_t) sidx * 2 + grp) * 4 + 1, nullptr, cs);
            else wait_flag_ge(m_flagB_, ring, cs);                 // the PCIe share is in staging (DMA) or mapped
            if (!stage_mark(cs, kStPcieWait, err)) return false;   // pcie-wait: the PCIe share's flag
            if (pf_early) {
                cudaStreamWaitEvent(cs, ev_pf_join_, 0);           // STRATA_PCIE_EARLY: the fetch ran beside the VRAM groups
            } else if (sink_.pcie_mode == 2 && staging_ != nullptr) {   // stage it with a copy kernel, then point at staging
                const int64_t per = G == 2 ? kStagingBlobs / 2 : kStagingBlobs;
                uint8_t* stage = staging_ + (size_t) (grp * per) * lay.max_blob;
                fetch_blobs(p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), (int) per, cs);
                rebase_ptrs((unsigned long long*) p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), cs);
            }
            stamp(l, 21, grp);
            // the PCIe share is pcie_frac of the misses: a few groups when the cache is cold, usually none (always none at
            // pcie_frac 0), so its launch is kPcieGroupRows block rows striding over the groups, not cap of them
            grouped(p_ptr2, p_start2, p_counts + 2, kPcieGroupRows, hit_out);
            stamp(l, 22, grp);
            if (!stage_mark(cs, kStPcieExp, err)) return false;   // pcie-experts: the fetch and the PCIe groups (no fetch at pcie mode 0)
            if (dplan_s) {   // no CPU share when the device planned the group: its rows are zeros
                wait_flag_ge_or(m_flag_, ring, skip_ + grp, cs);
                if (!stage_mark(cs, kStCpuWait, err)) return false;
                copy_or_zero_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (long long) n * K * N,
                                         skip_ + grp, ring, cs);
            } else {
                const bool fuse_rows = fuse_rows_on() && !prof_on_ && !remote_opt_ && dec_batch && m_bal_ == nullptr;   // 143-amdk
                if (!fuse_rows) {
                    if (m_bal_ != nullptr)   // set_pcie_balance: ... and ends as it waits for the CPU's rows
                        wait_flag_ge_stamped(m_flag_, ring, m_bal_ + ((int64_t) sidx * 2 + grp) * 4 + 2, nullptr, cs);
                    else
                        wait_flag_ge(m_flag_, ring, cs);           // the CPU's share is in the mapped rows
                }
                if (!stage_mark(cs, kStCpuWait, err)) return false;   // cpu-wait: the CPU's rows (~0 when fused into the copy)
                stamp(l, 23, grp);
                if (remote_opt_)   // #578: the helper's rows come back reduced; skip them as well
                    remote_opt_->copy_rows(parts_out, m_ymiss_ + (size_t) tb * K * N, tb, n, p_dst, p_counts + 1, cs);
                else if (fuse_rows)   // the wait folded into the copy's blocks
                    copy_rows_from_mapped_after(m_flag_, ring, parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                                p_dst, p_counts + 1, cs);
                else if (dec_batch && !g_no_copy_rows)   // only the CPU rows cross PCIe (p_dst[0, counts[1]) = the GPU's own rows)
                    copy_rows_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                          p_dst, p_counts + 1, cs);
                else
                    copy_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K * N, cs);
            }
            // 143-amdk: the add of the GPU's hit rows is done by the combine that follows (one launch fewer)
            // (SPEC-substitute-fit stage 2: with the apply on, the hit rows are added before the combine, so the apply reads the whole parts)
            // (--loop-adapter type 4, E3: a core layer's pass 1 saves its picks' outputs, so the hit rows go into parts first, as the saved
            // outputs must be the whole per-pick outputs.  A later pass does not save: its combine takes each reused pick from the record
            // (the restore folded in) and adds the hit rows of the others, so it fuses like any visit.  STRATA_LOOP_SUBERR reads the restored
            // rows after the restore, so with it the later pass keeps the separate restore.)
            const bool lp_keep_core = loop_on && strata::kernels::loop_keeps(lp_type) && l >= loop_adapter().core_start && l < loop_adapter().core_end;
            const bool lp_save_pass = lp_keep_core && pass == 0;
            // (the loop's pick maps and records are [rows][K]: the combine reads them with the route's K, native_moe.cu)
            hits_in_combine = !lp_save_pass && !(lp_keep_core && lp_sube_ != nullptr) && fuse_hits_on() && !prof_on_ && !remote_opt_ && !sg_gated_[grp] &&
                              dec_batch && n > 1 && !sub_on_ && !shd_on_ && native_moe_combine_enabled() && n <= 8 &&
                              native_moe_combine_hits_supported(parts_ + (size_t) tb * K * N, shared_ + tb * N, bo_ + tb * N, N, K, n);
            lp_reuse_fused = hits_in_combine && lp_keep_core;   // (lp_save_pass is excluded above, so this is a later pass)
            if (!hits_in_combine) moe_hit_add(parts_out, hit_out, p_dst, p_counts + 1, cap, N, cs);
        }
        // --loop-adapter type 4: pass 1 keeps its real picks' outputs (fp16); a later pass writes the reused picks' pass-1 outputs over their
        // rows, so the combine below adds them with the later pass's router weights (the expert of a reused pick is not recomputed where the
        // host skipped it, and its row is overwritten here either way)
        if (loop_on && strata::kernels::loop_keeps(lp_type) && l >= loop_adapter().core_start && l < loop_adapter().core_end) {
            const int64_t lr4 = l - loop_adapter().core_start;
            uint16_t* const rc4 = lp_rec_ + lr4 * lp_rows_ * K * N;
            if (pass == 0)
                strata::kernels::loop_reuse_save(parts_out, nullptr, nullptr, lp_sub_ + lr4 * lp_rows_, rc4, (int) n, (int) tb, (int) N, cs);
            else if (!lp_reuse_fused)   // (the fused combine below writes the reused picks from the record itself)
                strata::kernels::loop_reuse_restore(parts_out, nullptr, lp_reuse_ + lr4 * lp_rows_ * K, rc4, (int) n, (int) tb, (int) N, nullptr,
                                                    cs);
        }
        // STRATA_LOOP_SUBERR (measurement only; off = lp_sube_ null): a reused real pick's stand-in, the resident expert the rule would take
        // for it, run on this group's activations (its own plan, one group per entry) and compared with the pass-1 output that the restore
        // above wrote.  Both are weighted by the combine's routing weight.  The stand-in experts are resident, so no PCIe or host work.
        if (lp_sube_ != nullptr && loop_on && pass > 0 && strata::kernels::loop_keeps(lp_type) && l >= loop_adapter().core_start &&
            l < loop_adapter().core_end && strata::kernels::loop_records_k_supported(K) && n * K <= 128 && hits_.d_res != nullptr && hits_.cache_base != nullptr &&
            hits_.n_slots > 0 && (hits_.slot_off == nullptr || lp_slot_off_d_ != nullptr) &&   // sized arena: its offsets on the device, or not measured
            !latent_ && strata::kernels::cpu::expert_layout().native) {   // (latent experts run at the latent width: not measured)
            const int64_t lrs = l - loop_adapter().core_start;
            const int32_t* lres = hits_.d_res + l * g.n_expert;
            const int n_el = (int) n * (int) K;
            const int64_t capx = (int64_t) max_t_ * K;
            // the stand-ins' slots index the arena through the table the host plan uses (lp_slot_off_d_; null: slot * blob)
            strata::kernels::loop_suberr_pick(ids_ + (size_t) tb * K, lp_reuse_ + (size_t) (lrs * lp_rows_ + tb) * K,
                                              logits_ + (size_t) tb * g.n_expert, lres, (int) g.n_expert, (int) hits_.n_slots, n_el, lp_shid_,
                                              cs);
            strata::kernels::loop_suberr_plan(lp_shid_, lres, hits_.cache_base, lp_slot_off_d_, (long long) hits_.blob, (int) hits_.n_slots, n_el,
                                              (int) K, lp_shplan_, (long long) capx, cs);
            const auto& fs = strata::kernels::cpu::expert_layout().fmt[(size_t) l];
            const NativeExpertLayout Ls = native_expert_layout(fs.gu_type, fs.d_type, fs.n_embd, fs.n_ff);
            const int32_t* sp = lp_shplan_;   // the plan's layout: counts | start | dst | tok | pad | ptr (as the group's plan)
            const int64_t ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
            const int32_t* s_start = sp + 4;
            const int32_t* s_dst = s_start + capx + 1;
            const int32_t* s_tok = s_dst + capx;
            const unsigned long long* s_ptr = (const unsigned long long*) (sp + ptr_off);
            native_expert_grouped(Ls, s_ptr, s_start, sp, s_dst, s_tok, cap, cap, nat_xq_ + (size_t) tb * (N / 32) * 36, hit_scratch_,
                                  lp_shout_ + (size_t) tb * K * N, cs, 0);
            strata::kernels::loop_suberr(lp_shout_ + (size_t) tb * K * N, lp_rec_ + (size_t) lrs * lp_rows_ * K * N,
                                         lp_reuse_ + (size_t) (lrs * lp_rows_ + tb) * K, w_ + (size_t) tb * K, lp_shid_, n_el, (int) tb,
                                         (int) N, lp_sube_ + ((size_t) (pass - 1) * (size_t) loop_adapter().core_len() + (size_t) lrs) * 3, cs);
        }
        // Same condition as `sh_fork` above, which is per group and out of scope here: wait only when the fork
        // actually ran (a wait on an event never recorded is a no-op, but saying it outright reads better).
        if (sh_stream_on() && !prof_on_ && sh_cs_ != nullptr && ev_fork_ != nullptr && ev_join_ != nullptr) {
            cudaStreamWaitEvent(cs, ev_join_, 0);
        }
        // STRATA_STANDIN_LEARN: the combine kernels copy the learner's y_s / y_e from the parts they already read (learn_tap.hpp).
        // The tap is built per call's first row; the kernels' row index is the call's own.  Null when learning is off.
        // STRATA_SUBFIT_LOG (opt-in): row 0's raw expert outputs of this layer, after the experts and their join, before the combine
        if (sp_on_ && lrn_gate_ != nullptr && tb == 0)
            strata::kernels::subfit_probe_y(parts_, lrn_gate_, (int64_t) K * N, sp_.y + (size_t) l * K * N, cs);
        if (shd_on_ && lrn_gate_ != nullptr && tb == 0)   // shadow samples: row 0's raw expert outputs (device-gated: gate[3] == 2)
            strata::kernels::subfit_shadow_y(parts_, lrn_gate_, (int) l, (int64_t) K * N, shd_y_, cs);
        // SPEC-substitute-fit stage 2 (step 3): the substituted slots' outputs are corrected before the combine: parts = c parts + B A x.
        // One launch per layer and group whenever the apply is on (the window graph is captured once); a layer with no fit is a no-op on device.
        if (sub_on_ && sub_tab_.lut != nullptr) {
            strata::kernels::SubfitApplyArgs aa;
            aa.parts = parts_ + (size_t) tb * K * N;
            aa.x = mixed_ + (size_t) tb * N;
            aa.ids = ids_ + (size_t) tb * K;
            aa.orig = sub_orig_ + (size_t) tb * K;
            aa.flag = sub_flag_ + (size_t) tb * K;
            aa.lut = sub_tab_.lut + (size_t) l * NE * NE;
            aa.A = sub_tab_.A + (size_t) l * sub_tab_.r * sub_tab_.N;
            aa.B = sub_tab_.B;
            aa.c = sub_tab_.c;
            aa.nfit = sub_tab_.nfit + l;
            aa.elut = sub_tab_.lut + (size_t) sub_tab_.layers * NE * NE + (size_t) l * NE;
            aa.llut = sub_tab_.lut + (size_t) sub_tab_.layers * NE * NE + (size_t) sub_tab_.layers * NE + (size_t) l;
            aa.ne = (int) NE;
            aa.r = sub_tab_.r;
            aa.N = (int) N;
            aa.K = (int) K;
            aa.n = n;
            aa.mode = sub_mode_;
            strata::kernels::subfit_apply(aa, cs);
        }
        const bool learn = lrn_gate_ != nullptr;
        auto learn_tap_at = [&](int row) {
            strata::kernels::MoeLearnTap t;
            t.ys = lrn_ys_ + (size_t) row * N; t.ye = lrn_ye_; t.rec = lrn_rec_ + (size_t) row * 4; t.gate = lrn_gate_;
            t.layer = (int32_t) l; t.row0 = row == 0 ? 1 : 0;
            return t;
        };
        const strata::kernels::MoeLearnTap tap_grp = learn ? learn_tap_at(tb) : strata::kernels::MoeLearnTap{};
        const strata::kernels::MoeLearnTap* tap_p = learn ? &tap_grp : nullptr;
        if (sg_gated_[grp]) {   // STRATA_LFUSE: the shared expert's gate was not applied: the combine applies it (all rows are hits)
            try {
                native_moe_combine_multi_hits_gated(parts_out, w_ + tb * K, shared_ + tb * N, sh_g_ + tb, bo_ + tb * N, N, K, n, cs, tap_p);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else
        if (hits_in_combine) {
            // E3: a later pass's reused picks of this group's rows, read from the core layer's record (the map and the record at row tb)
            const int32_t* fuse_map = nullptr;
            const uint16_t* fuse_rec = nullptr;
            if (lp_reuse_fused) {
                const int64_t lrf = l - loop_adapter().core_start;
                fuse_map = lp_reuse_ + lrf * lp_rows_ * K + (size_t) tb * K;
                fuse_rec = lp_rec_ + lrf * lp_rows_ * K * N + (size_t) tb * K * N;
            }
            try {
                native_moe_combine_multi_hits_added(parts_ + (size_t) tb * K * N, hit_out, p_dst, p_counts + 1, w_ + tb * K,
                                                    shared_ + tb * N, bo_ + tb * N, N, K, n, cs, tap_p, fuse_map, fuse_rec);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else
        if (dec_batch && !g_no_combine_multi && n > 1 && native_moe_combine_enabled()) {   // one launch for the window's rows
            try {
                native_moe_combine_multi(parts_ + (size_t) tb * K * N, w_ + tb * K, shared_ + tb * N, bo_ + tb * N, N, K, n, cs, tap_p);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else
        for (int t = tb; t < te; ++t) {
            if (learn) {   // one row at a time, the same combine as moe_combine_parts with the row's tap
                const strata::kernels::MoeLearnTap tt = learn_tap_at(t);
                try {
                    if (native_moe_combine_enabled())
                        strata::kernels::native_moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, bo_ + t * N, g.n_embd, K, cs, &tt);
                    else
                        strata::kernels::moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, bo_ + t * N, g.n_embd, K, cs, &tt);
                } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
                continue;
            }
            MoEBuffers mb = ss.moe;
            mb.weights = w_ + t * K; mb.shared = shared_ + t * N;
            if (!moe_combine_parts(g, l, K, mb, parts_ + (size_t) t * K * N, bo_ + t * N, cs, err)) return false;
        }
        // QDH phase 2, M5 (STRATA_QDH_ROW): the donor row of the host layer, after the combine (bo_ is whole) and before the stream write.
        // The routed part is the same combine with the shared row zeroed (the same variant as above, so the same hit rows); then
        // bo_ += g[t] * (y - routed) on the device (rows with g == 0 untouched).  Unset: g_qdh_decs is empty and nothing here runs.
        for (auto& dp : g_qdh_decs) {   // (one row per host layer: at most one matches l)
            if (dp->host_layer() != l || n <= 0) continue;
            // Baby step 27: a loop row runs only on the EXTRA passes of a looping window.  With STRATA_LOOP_SKIP=detector the plain window
            // runs the plain graph (every step pass 0), so the row never runs there; the detector firing on the window runs the full loop
            // graph, and the row runs on its passes > 0.  The normal pass stays pure host.
            if (dp->loop_pass() && pass == 0) continue;
            strata::qdh::DecodeRow& qd = *dp;
            float* const rt = qd.routed_dev() + (size_t) tb * N;
            if (sg_gated_[grp]) {
                native_moe_combine_multi_hits_gated(parts_out, w_ + tb * K, qd.zero_dev(), sh_g_ + tb, rt, N, K, n, cs, nullptr);
            } else if (hits_in_combine) {
                native_moe_combine_multi_hits_added(parts_ + (size_t) tb * K * N, hit_out, p_dst, p_counts + 1, w_ + tb * K, qd.zero_dev(), rt,
                                                    N, K, n, cs, nullptr, nullptr, nullptr);
            } else if (dec_batch && !g_no_combine_multi && n > 1 && native_moe_combine_enabled()) {
                native_moe_combine_multi(parts_ + (size_t) tb * K * N, w_ + tb * K, qd.zero_dev(), rt, N, K, n, cs, nullptr);
            } else {
                for (int t = tb; t < te; ++t) {
                    float* const ro = qd.routed_dev() + (size_t) t * N;
                    if (learn) {   // the stand-in learner's per-row combine, without its tap (the tap records the shared-row sums; the row needs none)
                        if (native_moe_combine_enabled())
                            strata::kernels::native_moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, qd.zero_dev(), ro, g.n_embd, K, cs, nullptr);
                        else
                            strata::kernels::moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, qd.zero_dev(), ro, g.n_embd, K, cs, nullptr);
                    } else {
                        MoEBuffers mb = ss.moe;
                        mb.weights = w_ + t * K; mb.shared = qd.zero_dev();
                        if (!moe_combine_parts(g, l, K, mb, parts_ + (size_t) t * K * N, ro, cs, err)) return false;
                    }
                }
            }
            if (qd.pool())
                qd.post_launch(tb, n, mixed_ + (size_t) tb * N, bo_ + (size_t) tb * N, rt, cs);
            else {
                strata::kernels::qdh_row_apply(qd.args(mixed_ + (size_t) tb * N, bo_ + (size_t) tb * N, rt, tb, n), cs);
                // Baby step 17: the donor's router state joins the capture beside the host's D samples.  The row's device
                // logits (the donor router on the mapped input, this window's rows) get one donor slot per sampled row -
                // the donor ring's own sampling rule (the host ring's every/tail, the same ordinal counter), so the D2
                // records join the reply's D records on (reply, ord).  The maps into the host's expert space are baby
                // step 18's; the record carries the donor's raw picks and logits.
                if (cap_win && pass == 0 && qd.router_mode() && strata::kernels::capture_router_donor_active())
                    strata::kernels::capture_router_donor_sample((int) qd.donor_layer(),
                                                                 qd.logits_dev() + (size_t) tb * qd.n_expert(),
                                                                 (int) n, (int) tb, (int) qd.n_expert(), cs);
            }
        }
        if (remote_opt_) remote_opt_->combine(bo_ + tb * N, y_dummy_ + tb * N, tb, n,
                              device_plan_ ? skip_ + grp : nullptr, ring, cs);
        if (!stage_mark(cs, kStRows, err)) return false;   // rows+combine: the copy, the hit add, the shared join, the combine
        stamp(l, 24, grp);
        if (g_dbg_sums && m_dbg_ != nullptr) strata::kernels::native_debug_row_sums(bo_ + tb * N, (int) n, (int) N, m_dbg_ + ((size_t) l * 2 + 1) * max_t_ + tb, cs);
        // looped adapter: LoopCD-Hidden on this step's rows (the core's last layer on the last pass), and the core's
        // materialized checkpoints after this step's write
        const bool cd_here = loop_on && stp.save_mprev_after && pass == loop_adapter().num_passes - 1 &&
                             loop_adapter().cd_omega != 0.0f;
        auto loop_after = [&] {
            if (stp.save_anchor_after) {
                cudaMemcpyAsync(R_anchor_ + (size_t) tb * HC * N, Rt(tb), (size_t) n * HC * N * sizeof(float),
                                cudaMemcpyDeviceToDevice, cs);
            }
            if (stp.save_mprev_after) {
                // STRATA_LOOP_SKIP=measure: a later pass's core output m_p against the previous pass's output m_(p-1) (R_mprev_ is written below,
                // so it still holds m_(p-1) here); before LoopCD, so the residual measured is the core's own.  Every later pass (index 3p)
                if (lp_skip_ != nullptr && pass > 0)
                    strata::kernels::loop_skip_measure(Rt(tb), R_mprev_ + (size_t) tb * HC * N, (int64_t) n * HC * N, n,
                                                       lp_skip_ + 3 * (size_t) pass, cs);
                // the pass-choice chain (pass graphs only): the same change into this window's own triple, which the decision at this cut reads
                if (seg_rec_ == 1 && pass > 0)
                    strata::kernels::loop_skip_measure(Rt(tb), R_mprev_ + (size_t) tb * HC * N, (int64_t) n * HC * N, n,
                                                       seg_acc_ + 3 * (size_t) pass, cs);
                if (pass == 0 && loop_adapter().cd_omega != 0.0f) {
                    cudaMemcpyAsync(R_m0_ + (size_t) tb * HC * N, Rt(tb), (size_t) n * HC * N * sizeof(float),
                                    cudaMemcpyDeviceToDevice, cs);
                }
                if (cd_here) loop_cd_hidden(Rt(tb), R_m0_ + (size_t) tb * HC * N, Rt(tb), loop_adapter().cd_omega, n, cs);
                cudaMemcpyAsync(R_mprev_ + (size_t) tb * HC * N, Rt(tb), (size_t) n * HC * N * sizeof(float),
                                cudaMemcpyDeviceToDevice, cs);
            }
        };
        // the model's final step: the head reads the materialized rows (a core ending at the last layer runs its
        // checkpoints and LoopCD on them first)
        if (cyc ? (cvis->head && sidx + 1 == loop_plan.size()) : (l == g.n_layers - 1 && sidx + 1 == loop_plan.size())) {
            if (!fuse_head_gr) {
                if (dec_batch && !g_no_multi_gr) gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs);
                else for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                if (cvec().covers(l)) cvec_apply(Rt(tb), l, n, HC * N, nullptr, 0, nullptr, 0, false, cs);
                if (loop_on && stp.materialize_after) loop_after();
            }
        } else if (loop_on && stp.materialize_after && !defers_at(sidx)) {   // (E13: a deferred write is folded by the next step's mixer)
            if (dec_batch && !g_no_multi_gr) gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs);
            else for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
            if (cvec().covers(l)) cvec_apply(Rt(tb), l, n, HC * N, nullptr, 0, nullptr, 0, false, cs);
            loop_after();
        } else if (cvec().covers(l)) {
            cvec_apply(Rt(tb), l, n, HC * N, bo_ + tb * N, N, inj2_ + tb * HC, HC, true, cs);
        }
        if (!stage_mark(cs, kStHcWrite, err)) return false;   // hc-write: the gr_write (or the cvec apply) that follows the combine
        return true;
    };

    // ---- THE PER-WINDOW PASS CHOICE (seg_rec_ != 0; verify.hpp seg_*): the passes a window does not run still owe the state the next window
    // expects.  Every core layer's visit of pass p has its own state slot (K/V cells of a QSA layer, the conv history and the recurrent state of a
    // GDN layer, the indexer's tail), and the next window's pass p reads it as the history of the tokens up to now.  seg_fill gives the slot of
    // each pass NOT run the SAME update the run pass `jrun` (the last pass that ran) gave its own slot, from that pass's own inputs:
    //  - a QSA layer: the K and V rows the layer just stored for pass jrun (kept in seg_kv_ by the record below) are appended to the slot of
    //    every later pass with the same append kernels at the same cells, and the indexer's key row is copied to the slot's staging row and
    //    appended after the tail snapshot, as the window does for a visit it runs.
    //  - a GDN layer: the staging rows (q|k|v input, conv output, gate, beta) of pass jrun's visit are copied to the slot's rows.  A window of
    //    one token that commits itself (window_self_commits) also advances the slot's conv history and recurrent state here with the window's
    //    own two kernels; a longer window leaves that to the commit graph, which replays the staging rows of every visit.
    // The slot of a pass not run therefore continues from its own earlier history with the inputs of the pass that ran: a defined state, the
    // same shape of update a run pass gives it.  It is an approximation of what the pass would have stored (that is what skipping a pass
    // means); docs/OWN_MODE_LEARNER.md 9.12 states it.  Nothing else of a pass outlives its window (the pass-1 record is rewritten by pass 0).
    auto seg_fill = [&](int jrun) -> bool {
        const strata::kernels::LoopAdapter& lpad = strata::kernels::loop_adapter();
        const int Np = lpad.num_passes;
        auto slot_of = [&](int64_t layer, int p, bool qsa) -> int64_t {
            for (const LoopStep& q : loop_plan)
                if (q.layer == layer && q.pass == p) return qsa ? q.qsa_slot : q.gdn_slot;
            return -1;
        };
        const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
        for (int64_t l = lpad.core_start; l < lpad.core_end; ++l) {
            const bool isq = is_qsa_layer(g, l);
            const LayerView v(wt, l);
            const int64_t src = slot_of(l, jrun, isq);
            if (src < 0) { err = "verify loop: the pass-choice fill found no slot of layer " + std::to_string((long long) l); return false; }
            for (int p = jrun + 1; p < Np; ++p) {
                const int64_t dst = slot_of(l, p, isq);
                if (dst < 0) { err = "verify loop: the pass-choice fill found no slot of layer " + std::to_string((long long) l); return false; }
                try {
                    if (!isq) {
                        const WeightRef* wc = need(v, "ssm_conv1d.weight", err);
                        const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                        if (!wc || !wnm) return false;
                        const size_t ca = (size_t) T * C * sizeof(float), ga = (size_t) T * HV * sizeof(float);
                        cudaMemcpyAsync(qkv_L_ + (size_t) dst * MT * C, qkv_L_ + (size_t) src * MT * C, ca, cudaMemcpyDeviceToDevice, cs);
                        cudaMemcpyAsync(h_L_ + (size_t) dst * MT * C, h_L_ + (size_t) src * MT * C, ca, cudaMemcpyDeviceToDevice, cs);
                        cudaMemcpyAsync(gate_L_ + (size_t) dst * MT * HV, gate_L_ + (size_t) src * MT * HV, ga, cudaMemcpyDeviceToDevice, cs);
                        cudaMemcpyAsync(beta_L_ + (size_t) dst * MT * HV, beta_L_ + (size_t) src * MT * HV, ga, cudaMemcpyDeviceToDevice, cs);
                        if (self_commit) {
                            float* state = ss.gdn_state + (size_t) (dst - ss.gdn_ord0) * gdn_floats;
                            float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                            float* hb = h_L_ + (size_t) dst * MT * C;
                            gdn_conv_l2_multi(conv, qkv_L_ + (size_t) dst * MT * C, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, T, cs, 0, true);
                            gdn_step_norm_multi(state, hb, (int) C, gate_L_ + (size_t) dst * MT * HV, beta_L_ + (size_t) dst * MT * HV, z_,
                                                (const float*) wnm->data, EPS, y_, (int) HK, (int) HV, T, one_, cs, 0, nullptr);
                        }
                    } else {
                        const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                        if (!wikn) return false;
                        const QsaState& st = ss.qsa_states[dst];
                        const int64_t qrank = l / I - lpad.core_start / I;
                        const float* kc = seg_kv_ + (size_t) qrank * 2 * (size_t) MT * NKV * HD;
                        const float* vc = kc + (size_t) MT * NKV * HD;
                        if (dec_batch && !g_no_batch_kv) {   // the window's own append forms, over the T rows
                            if (st.kv_hybrid) {
                                const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
                                const bool mirror = st.host.present();
                                kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_, kStepCount, kc, kc,
                                                   (int) (NKV * HD), T, s, cs, mirror ? &hk : nullptr);
                                kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, step_, kStepCount, T, vc, vc, s, cs, mirror ? &hv : nullptr);
                            } else if (st.kv_q4)
                                kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, step_, kStepCount, T, kc, vc, s, cs, &st.host);
                            else if (st.kv_int8)
                                kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_, kStepCount, kc, vc,
                                                   (int) (NKV * HD), T, s, cs, &st.host);
                            else
                                for (int t = 0; t < T; ++t)
                                    kv_append_step(st.k_pool, st.v_pool, st.page_table, step_ + t * kStepCount, kc + (size_t) t * NKV * HD,
                                                   vc + (size_t) t * NKV * HD, s, cs, &st.host);
                        } else {
                            for (int t = 0; t < T; ++t) {
                                const int32_t* step_t = step_ + t * kStepCount;
                                const float* kt = kc + (size_t) t * NKV * HD;
                                const float* vt = vc + (size_t) t * NKV * HD;
                                if (st.kv_hybrid) {
                                    const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
                                    const bool mirror = st.host.present();
                                    kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_t, kt, kt, s, cs, mirror ? &hk : nullptr);
                                    kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, step_t, vt, vt, s, cs, mirror ? &hv : nullptr);
                                } else if (st.kv_q4)
                                    kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, step_t, kt, vt, s, cs, &st.host);
                                else if (st.kv_int8)
                                    kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_t, kt, vt, s, cs, &st.host);
                                else
                                    kv_append_step(st.k_pool, st.v_pool, st.page_table, step_t, kt, vt, s, cs, &st.host);
                            }
                        }
                        // the indexer: the visit's key rows (staging), the tail snapshot the commit restores, then the append
                        float* idx_d = idx_raw_L_ + (size_t) dst * MT * ID;
                        cudaMemcpyAsync(idx_d, idx_raw_L_ + (size_t) src * MT * ID, (size_t) T * ID * sizeof(float), cudaMemcpyDeviceToDevice, cs);
                        copy_from_mapped(tail_snap_ + (size_t) dst * TS, st.idx_tail, TS, cs);
                        const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                        if (dec_batch && !g_no_batch_kv)
                            native_qsa_indexer_append_steps(idx_d, step_ + kStepPos, kStepCount, T, 0, (const float*) wikn->data, EPS, ib, s,
                                                            st.max_cells, rope_scaling(), cs);
                        else
                            for (int t = 0; t < T; ++t)
                                native_qsa_indexer_append(idx_d + (size_t) t * ID, step_ + t * kStepCount + kStepPos, 0, (const float*) wikn->data,
                                                          EPS, ib, s, st.max_cells, rope_scaling(), cs);
                    }
                } catch (const std::exception& e) {
                    err = std::string("verify loop pass-choice fill: ") + e.what();
                    return false;
                }
            }
        }
        return true;
    };
    // The cut points of a chain recording.  After the step that ends pass j's core (save_mprev_after, materialized: R and R_mprev_ hold the core's
    // output, nothing pending), and before the next step's pre():
    //  mode 1 (the pass graphs), j below the last pass: join the look-ahead stream, end the pass graph and begin the next one;
    //  mode 2 (the fin graph that stops after pass seg_fin_j_), at the last pass's end: everything recorded so far was only walked for the host
    //    state the later steps read (locals such as the pending flags), so it is dropped, a new graph begins, and the fill of the passes not run
    //    is recorded first.  The coda and the head that follow are then the same code as a full window's.
    auto seg_at = [&](size_t sidx, int grp) -> bool {
        const LoopStep& stp = loop_plan[sidx];
        if (seg_rec_ == 0 || grp != 0 || !stp.save_mprev_after) return true;
        const int j = stp.pass, Np = strata::kernels::loop_adapter().num_passes;
        auto join_la = [&] {
            if (la_stream_used) {   // the look-ahead stream joins into cs here, and its per-layer wait is not carried into the next graph
                cudaEventRecord(ev_la_done_, la_cs_);
                cudaStreamWaitEvent(cs, ev_la_done_, 0);
                la_stream_used = false;
            }
        };
        if (seg_rec_ == 1 && j < Np - 1) {
            join_la();
            cudaGraph_t gx = nullptr;
            if (cudaStreamEndCapture(cs, &gx) != cudaSuccess) { err = "verify loop: the pass-choice cut could not end the capture"; return false; }
            seg_graphs_.push_back(gx);
            if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                err = "verify loop: the pass-choice cut could not begin the next pass graph";
                return false;
            }
        } else if (seg_rec_ == 2 && j == Np - 1) {
            join_la();
            cudaGraph_t junk = nullptr;
            if (cudaStreamEndCapture(cs, &junk) != cudaSuccess) { err = "verify loop: the fin graph could not end the walked prefix"; return false; }
            if (junk != nullptr) cudaGraphDestroy(junk);
            if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                err = "verify loop: the fin graph could not begin";
                return false;
            }
            if (!seg_fill(seg_fin_j_)) return false;
        }
        return true;
    };

    stage_later_ = false;
    if (!stage_mark(cs, kStOther, err)) return false;   // the window's start (marks[0]: no time of its own)
    for (int grp = 0; grp < G; ++grp)
        if (!pre(0, grp)) return false;
    for (size_t sidx = 0; sidx < loop_plan.size(); ++sidx)
        for (int grp = 0; grp < G; ++grp) {
            if (!post(sidx, grp)) return false;
            const int64_t l = loop_plan[sidx].layer;
            // STRATA_DRAFT_TRACE: this group's rows of the residual after layer l (single-sequence windows; read once the window is done).
            // Under the loop adapter the trace keeps the first pass only: one row per layer, as without the adapter
            if (dtr_ != nullptr && !batch_rec_ && (!loop_on || loop_plan[sidx].pass == 0))
                if (const int slot = draft_trace_slot(l); slot >= 0 &&
                    cudaMemcpyAsync(dtr_ + ((size_t) slot * MT + tb_[grp]) * HC * N, Rt(tb_[grp]),
                                    (size_t) (te_[grp] - tb_[grp]) * HC * N * sizeof(float), cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                    err = "verify: the draft trace's copy failed";
                    return false;
                }
            if (!seg_at(sidx, grp)) return false;   // (a chain recording's cut or resume point; nothing for the single graph)
            if (sidx + 1 < loop_plan.size() && !pre(sidx + 1, grp)) return false;
        }
    // STRATA_LOOKAHEAD_GPU_STREAM: the look-ahead stream joins back into cs once per window, after the last layer's node.
    // Before the layer-split return too: graph capture needs every forked stream joined to the origin stream.
    if (la_stream_used) {
        cudaEventRecord(ev_la_done_, la_cs_);
        cudaStreamWaitEvent(cs, ev_la_done_, 0);
    }
    // SPEC-capture section D: the window's decode ordinal advances by its rows, after the last layer's samples
    if (cap_win) {
        try {
            strata::kernels::capture_router_window_end((int) T, cs);
        } catch (const std::exception& e) { err = "verify capture: " + std::string(e.what()); return false; }
    }
    // STRATA_LA_LEARN: the window's decisions (the leader, the freeze, a reset) are device code, after the last layer's training
    if (la_learn_win) {
        try {
            strata::kernels::la_learn_window_end(cs);
        } catch (const std::exception& e) { err = "verify look-ahead learner: " + std::string(e.what()); return false; }
    }
    if (cyc && !cvis->head) {   // a cyclic visit before the last: the materialized residual (and m_prev) on
        float* hout = cyc_out_[(size_t) cyc_visit_];
        copy_from_mapped(hout, R_, (int64_t) T * HC * N, cs);
        copy_from_mapped(hout + (size_t) T * HC * N, bo_, (int64_t) T * N, cs);
        copy_from_mapped(hout + (size_t) T * (HC + 1) * N, inj2_, (int64_t) T * HC, cs);
        if (cvis->mprev_out) copy_from_mapped(hout + (size_t) T * HB, R_mprev_, (int64_t) T * HC * N, cs);
        return true;
    }
    if (!cyc && le_ < g.n_layers) {   // a layer split's earlier stage: hand the residual on, no head
        float* hout = hand_out_ + (size_t) hrow0 * HB;
        if (hflag_out_d_ != nullptr && !batch_rec_) {   // the overlapped split: payload + the next stage's flag
            handoff_publish(hout, R_, (int64_t) T * HC * N, bo_, (int64_t) T * N, inj2_, (int64_t) T * HC, hcount_d_,
                            hflag_out_d_, cs, g_test_drop > 0 ? hdrop_d_ : nullptr);   // the test word only with the hook on
            return true;
        }
        copy_from_mapped(hout, R_, (int64_t) T * HC * N, cs);
        copy_from_mapped(hout + (size_t) T * HC * N, bo_, (int64_t) T * N, cs);
        copy_from_mapped(hout + (size_t) T * (HC + 1) * N, inj2_, (int64_t) T * HC, cs);
        return true;
    }

    // ---- the head, T columns, and the argmax of each
    stamp(g.n_layers, 0, 0);
    {
        const WeightRef *hn = wt.find("output_hc_norm.weight"), *hd = wt.find("output_hc_down.weight"),
                        *hu = wt.find("output_hc_up.weight");
        if (!hn || !hd || !hu) { err = "verify: an output_hc_* weight is missing"; return false; }
        // S25 (STRATA_HC_Q8=1): the final mixer from the GGUF's Q8_0 projections too, through the same multi read.
        // Without STRATA_FUSE_HEAD_GR there is no pending write (post() wrote the last layer's residual).  With it, post()
        // skipped that write, so this read folds it in (apply: R_out = R + bo_prev * 2 sigmoid(inj_prev / hc)), exactly as
        // the bf16 fused head below does; the Q8_0 kernels honour `apply` like the bf16 ones.  Without this the head read
        // the residual from before the last layer (this branch comes first in the chain, so the bf16 fused branch never ran).
        const bool mix_q8 = hd->hc_q8 != nullptr && hu->hc_q8 != nullptr && head_ != nullptr && head_->loaded();
        if (mix_q8) {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                FusedGrArgs& a = fa[t];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = fuse_head_gr;
                if (fuse_head_gr) { a.bo_prev = bo_ + t * N; a.inj_prev = inj2_ + t * HC; a.inject_out = head_inj_; }
                a.w_norm = (const float*) hn->data; a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data; a.w_inject = nullptr;
                a.q8_down = (const uint8_t*) hd->hc_q8; a.q8_up = (const uint8_t*) hu->hc_q8;
                a.eps = EPS; a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC;
                a.mixed = head_mixed_ + t * N;
            }
            fused_gr_read_multi(fa, T, xn_, cs);
            // (E12) the final step's checkpoint, as in the bf16 fused head: its residual is the write this read just made
            if (fuse_head_gr && loop_mprev_last) cudaMemcpyAsync(R_mprev_, Rt(0), (size_t) T * HC * N * sizeof(float), cudaMemcpyDeviceToDevice, cs);
        }
        else if (fuse_head_gr) {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                FusedGrArgs& a = fa[t];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = true;
                a.bo_prev = bo_ + t * N; a.inj_prev = inj2_ + t * HC;
                a.w_norm = (const float*) hn->data;
                a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data;
                a.w_inject = nullptr;
                a.eps = EPS;
                a.lo = lo_ + t * g.hc_lr;
                a.rs = rs_ + t * HC;
                a.inject_out = head_inj_;
                a.mixed = head_mixed_ + t * N;
            }
            fused_gr_read_multi(fa, T, xn_, cs);
            // (E12) the final step's checkpoint: its residual is the one the head's write just made (post() left the copy to here)
            if (loop_mprev_last) cudaMemcpyAsync(R_mprev_, Rt(0), (size_t) T * HC * N * sizeof(float), cudaMemcpyDeviceToDevice, cs);
        } else if (head_mix_multi_enabled() && head_ != nullptr && head_->loaded()) {
            // the final mixer, the window's tokens in one read (fused_gr_read_multi without the pending write: the
            // last layer's write was done above; its sums are gr_read's)
            if (hn->kind != WeightKind::F32 || hd->kind != WeightKind::Bf16InF32 || hu->kind != WeightKind::Bf16InF32) {
                err = "verify: the output_hc_* weights have the wrong engine forms";
                return false;
            }
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = Rt(t); fa[t].R_out = Rt(t); fa[t].apply = false;
                fa[t].w_norm = (const float*) hn->data; fa[t].w_down = (const uint16_t*) hd->data;
                fa[t].w_up = (const uint16_t*) hu->data; fa[t].eps = EPS;
                fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC; fa[t].mixed = head_mixed_ + t * N;
            }
            fused_gr_read_multi(fa, T, xn_, cs);
        } else {
            for (int t = 0; t < T; ++t) {
                BlockBuffers bb = ss.block;
                bb.R = Rt(t);
                bb.mixed = head_mixed_ + t * N;
                if (head_ != nullptr && head_->loaded()) {
                    if (!lm_head_mix(wt, g, bb, cs, err)) return false;
                } else if (!lm_head(wt, g, bb, head_logits_ + (size_t) t * n_vocab_, cs, err)) {
                    return false;
                }
            }
        }
        if (head_ != nullptr && head_->loaded()) {
            try {
                native_quantize_q8_1(head_mixed_, xq_, (int) N, T, cs);
                if (g_mmvq_il() && strata::kernels::native_mmvq_il_supported(head_->type(), (int) T, (int) n_vocab_)) {
                    if (T >= 2) strata::kernels::native_q8_1_interleave(xq_, xil_, (int) N, (int) T, cs);
                    strata::kernels::native_mmvq_il(head_->type(), head_->weights(), xq_, xil_, head_logits_, (int) N,
                                                    (int) n_vocab_, (int) T, cs);
                } else
                native_mmvq(head_->type(), head_->weights(), xq_, head_logits_, (int) N, (int) n_vocab_, T, cs);
            } catch (const std::exception& e) {
                err = std::string("verify head: ") + e.what();
                return false;
            }
        }
        // Greedy, the default, is recorded here as before (no extra launch or sync per window). A request that
        // samples or penalizes is sampled again host-side after the replay (run()) with its own parameters and a
        // fresh draw counter: a captured sampler would bake them in and replay the same draws forever.
        if (argmax_rows_wanted()) {   // sm_80 to sm_89: the pick over many blocks a row (bitwise the one-block kernel's)
            argmax_rows(head_logits_, T, (int) n_vocab_, arg_scratch_, m_out_, cs);
        } else {
            SamplerParams sp;
            sp.greedy = true;
            sp.temperature = 0.0f;
            sample_tokens(head_logits_, T, (int) n_vocab_, nullptr, 0, sp, m_out_, cs);
        }
        // STRATA_LOOP_STOPP (opt-in): each row's probability of the stop ids, into the mapped buffer (no extra sync)
        if (stopp_on_) loop_stopp_rows(head_logits_, (int) n_vocab_, T, m_stopid_, m_stopp_, cs);
        // #879: whether each row's logits are all finite, beside the pick (read after the window's own sync)
        if (nan_guard_on()) strata::kernels::logits_nonfinite_rows(head_logits_, T, (int) n_vocab_, m_nf_, cs);
        // STRATA_ROUTE_BUDGET_DYN: each row's top-1 minus top-2 raw logit (read by route_budget_after, after the window's sync)
        if ((route_resident_cfg().dyn_on || route_resident_cfg().cuts()) && dyn_gap_ != nullptr) strata::kernels::logits_margin_rows(head_logits_, T, (int) n_vocab_, dyn_gap_, dyn_top1_, cs);
        // QDH demand gate: each row's entropy beside the pick (read by qdh_gate_window after the window's sync; nothing when no row is gated)
        if (gate_ent_ != nullptr && qdh_gate_entropy_on()) {
            strata::kernels::logits_entropy_rows(head_logits_, T, (int) n_vocab_, gate_ent_, cs);
            gate_ent_live_ = true;
        }
    }
    if (!stage_mark(cs, kStOther, err)) return false;   // the head
    stamp(g.n_layers, 1, 0);
    return true;
}

std::string Verifier::profile_report() {
    if (!prof_on_ || prof_windows_ == 0) return std::string();
    static const char* names[kProfPer] = {"-", "hc-read0", "q8+qkv/q-idx gemv", "conv", "ab", "z", "rec", "q8+kv-idx",
                                          "k/v+norm-rope", "kv+idx append", "q+q-idx", "scores+topk", "kv-resolve",
                                          "attention", "gate", "", "out-proj", "router+plan+bell", "shared+quant",
                                          "waitA", "VRAM hits", "waitB", "PCIe grp", "waitCPU", "copy+combine",
                                          "(gap)", "head", "  hc0 norm", "  hc0 down", "  hc0 up", "  hc1 norm", "  hc1 down", "  hc1 up"};
    std::string out;
    char b[80];
    double total = 0;
    for (int k = 0; k < 2; ++k) {
        out += k == 0 ? " GDN layers:" : " | QSA layers:";
        for (int i = 0; i < kProfPer; ++i) {
            if (prof_sum_[k][i] <= 0) continue;
            total += prof_sum_[k][i];
            std::snprintf(b, sizeof b, " %s %.2f", names[i], prof_sum_[k][i] / 1e6 / (double) prof_windows_);
            out += b;
        }
    }
    std::snprintf(b, sizeof b, " | total %.2f ms/window over %lld windows", total / 1e6 / (double) prof_windows_, (long long) prof_windows_);
    out += b;
    for (auto& r : prof_sum_) for (double& d : r) d = 0;
    prof_windows_ = 0;
    return out;
}

// #871: is the zero-doorbell graph right for the next window?  Only while every expert of [lb_, le_) is in VRAM now
// (the host table is the one the device copy was uploaded from; a loan, a VRAM shrink or a swap in flight has
// marked some -1).  Not: the doorbell graph, which asks the pool for what the device does not hold.
void Verifier::refresh_ar() {
    if (!all_resident_ || h_res_ == nullptr || g_ == nullptr) return;
    const int64_t ne = g_->n_expert;
    const int32_t* r = h_res_ + lb_ * ne;
    const int64_t n = (le_ < 0 ? g_->n_layers : le_) * ne - lb_ * ne;
    int32_t lo = 0;
    for (int64_t i = 0; i < n; ++i) lo = std::min(lo, r[i]);
    const bool off = lo < 0;
    if (off != ar_off_) {
        ar_off_ = off;
        std::fprintf(stderr, "strata verify: layers [%lld, %lld) %s\n", (long long) lb_, (long long) (le_ < 0 ? g_->n_layers : le_),
                     off ? "have experts out of VRAM (a prompt loan, a shrink or a swap): the doorbell graph runs the windows"
                         : "are 100% VRAM resident again: the zero-doorbell graph");
    }
}

// ---- THE PER-WINDOW PASS CHOICE (verify.hpp seg_*): which windows may take the chain, its capture, and its host walk ----

// Whether the chain may be built at all for window size T; `why` names the first thing that forbids it.  Every item is a path whose graph or host
// protocol cannot be cut at a pass boundary, or whose state the fill below does not cover.  A refusal leaves the single graph (every pass, as
// before) and is logged once.  Checked here: the loop's shape (a coda follows the core, no LoopCD that reads m_prev after the last pass), the stage
// (one stage, no layer split, no cyclic visit, no overlapped hand-off), the host serving paths whose per-step doorbell numbers cannot skip a range
// (remote helpers only: the later-pass device plan, the PCIe balance and the latent branch coexist with a stopped window, see the end of this
// function and the stop branch of run()), the measurements that read every step (profiler, stage
// timers, draft trace, the look-ahead learner), and the buffers.  Record types 4, 6 and 8 are fine: the pass-1 record is written by pass 0 of the
// same window and read only by that window's later passes.
// Set once by any host wait of the pass-choice code that ran out of time (run(): the doorbell wait of a chain or probe window, the window's sync):
// from then on no window of this process is a shadow or a stop, every window runs plain (one log line said why).  Process-wide, never cleared.
static std::atomic<bool> g_seg_off{false};

bool Verifier::seg_eligible(int T, std::string& why) const {
    if (g_seg_off.load()) { why = "disabled after a wait timed out"; return false; }
    if (T >= 1 && T <= 8 && groups_[T] > 1) { why = "the window runs in two token groups (a cut would fall between the groups)"; return false; }
    const strata::kernels::LoopAdapter& la = strata::kernels::loop_adapter();
    if (!la.loaded() || la.num_passes < 2 || la.num_passes > kSegMax) { why = "no loop of 2 to 8 passes"; return false; }
    if (seg_acc_ == nullptr || seg_kv_ == nullptr || seg_thr_h_ == nullptr || seg_top1_d_ == nullptr || lp_skip_ == nullptr) { why = "the buffers are not allocated"; return false; }
    if (T < 1 || T > max_t_ || T > 8) { why = "window size"; return false; }
    if (g_ == nullptr || ss_ == nullptr) { why = "not initialised"; return false; }
    if (cyclic() || split_ || lb_ != 0 || le_ < g_->n_layers || next_ != nullptr) { why = "a layer split or a cyclic stage"; return false; }
    if (batch_rec_) { why = "a batch window"; return false; }
    if (la.core_end >= g_->n_layers) { why = "the core reaches the last layer (no coda: the head folds the last write)"; return false; }
    if (la.cd_omega != 0.0f) { why = "LoopCD reads the first pass's output after the last pass (--loop-cd-omega)"; return false; }
    if (prof_on_ || stage_timing_on() || dtr_ != nullptr || trace_m_ != nullptr) { why = "a profiler, stage timers or a trace reads every step"; return false; }
    // (STRATA_LA_LEARN is no reason to refuse: its forward/label nodes are plain nodes of the visits that run, and its batch is launched by
    // run() after the window's LAST graph, only for a window that ran every pass; a window the chain stopped trains nothing: see
    // la_learn_stopped_window, native_router.cu)
    // The PCIe balance is NOT a reason: its device words are timestamps the graph writes (wait_flag_ge_stamped) and the host reads after the window
    // (pcie_balance_window); a step that did not run leaves its four stamps at the zero the launch wrote, which the sampler skips ("not stamped in
    // this window"), and run() clears the per-step host arrays of the skipped range at a stop.  The latent branch is not either: its D-rows doorbell
    // (m_xlseq_) is an "at least" word counting visits, the coda's value is higher than the skipped visits', and it restarts with every window.
    // The later-pass device plan is not: its one wait on a skipped step (the previous step's CPU flag) is raised by run() at a stop (see there).
    // A remote helper stays a reason: its per-layer launches on the helper's own stream and pinned buffers are consumed by device events that
    // are not "at least" words, and no run has shown that a skipped range leaves them consistent.
    if (remote_opt_ != nullptr) { why = "a remote helper (--remote-expert-opt) launches on its own device per served step"; return false; }
    return true;
}

// Whether a button owns cut j (after pass j): SKIP the first cut (stop after one pass), MORE the cuts before a pass beyond the second.
bool Verifier::seg_cut_on(int j) const {
    const int Np = strata::kernels::loop_adapter().num_passes;
    if (j < 0 || j > Np - 2) return false;
    return j == 0 ? loop_skip_mode() == SkipMode::kOn : (loop_more_on() && Np > 2);
}

// At launch (run(), after the graphs exist, before anything is staged): this window's confidence c (set_pass_confidence; consumed here, so a window
// the decode loop did not hand one to has none) decides the plan, with no device round trip and no host wait at the cuts.
//  - no signal (NaN: one token, a suffix or chain draft, the first window, a caller that hands none) or no armed button: every pass, no probe.
//  - a SHADOW window: the stop-path probes at every owned cut, then every pass: the validation of the rule.  Until every owned cut is validated every
//    confident window is one; afterwards the learner's cadence (seg_shadow_next_) picks them.
//  - otherwise the window stops after the first owned cut that is ARMED (seg_thr_h_ holds a number: a cut is armed only once the held-out row-0 check
//    validates it, and is not armed while it is withdrawn or unvalidated) when the
//    window is CONFIDENT under the re-check gate's current P_HI: c, the smallest draft-row probability, is at or above it, i.e. every draft row
//    classifies Confident (gate::classify: p >= p_hi).  P_HI is read live (the gate's rule 5 moves it when the gate is on; else it is the static
//    start value or STRATA_RECHECK_P_HI), so the rule follows the gate between the learner's windows.
void Verifier::seg_plan_window() {
    RouteResidentCfg& rc = route_resident_cfg();
    if (seg_probing_) {   // a probe is a genuine stop at seg_probe_cut_ for the window seg_probe_shadow is probing: the plan is its own
        seg_conf_win_ = seg_probe_conf_;
        seg_shadow_now_ = false;
        seg_stop_cut_ = seg_probe_cut_;
        return;
    }
    // The re-check's windows (route_budget_window: a control window, a cut's exact successor, an audit window, a window the gate holds rows
    // of) always run every pass and are no sample of the pass choice: c is dropped for them, so they are no shadow and no stop.  An audit
    // window is therefore NOT a shadow window either (its noise measurement must be a plain window); a shadow that falls on one waits for the next.
    const bool protect = rc.win_pass_all;
    rc.win_pass_all = false;
    const double c = (protect || g_seg_off.load()) ? (double) NAN : seg_conf_in_;
    seg_conf_in_ = NAN;
    seg_conf_win_ = c;
    seg_shadow_now_ = false;
    seg_stop_cut_ = -1;
    if (loop_detector_mode()) {   // one pass unless asked (or the re-check holds this window): no thresholds, no shadows
        seg_conf_win_ = NAN;
        if (seg_thr_h_ != nullptr && seg_cut_on(0) && !protect && !seg_det_loop_) seg_stop_cut_ = 0;
        return;
    }
    if (seg_thr_h_ == nullptr || !(c == c) || (loop_skip_mode() != SkipMode::kOn && !loop_more_on())) return;
    const int Np = strata::kernels::loop_adapter().num_passes;
    bool any = false;
    for (int j = 0; j + 1 < Np; ++j) any |= seg_cut_on(j);
    if (!any) return;
    // only a CONFIDENT window can stop, so only a confident window is a useful shadow (the guard judges the confident windows' stops): a due shadow
    // waits for the next confident one
    if (!(c >= (double) rc.gs.p_hi)) return;
    // UNTIL VALIDATED, every confident window is a shadow: the held-out row-0 samples arrive at the rate the drafter is confident, not at the
    // cadence, and no owned cut stops before it is validated (seg_thr_h_ is NaN for it).  Once every owned cut is validated the cadence (one in
    // `every`) decides which confident windows are shadows, as before.
    bool all_validated = true;
    for (int j = 0; j + 1 < Np; ++j)
        if (seg_cut_on(j) && !(seg_thr_h_[j] == seg_thr_h_[j])) all_validated = false;
    if (seg_shadow_next_ || !all_validated) { seg_shadow_now_ = true; return; }
    for (int j = 0; j + 1 < Np; ++j)
        if (seg_cut_on(j) && seg_thr_h_[j] == seg_thr_h_[j]) { seg_stop_cut_ = j; return; }
}

// The indexer tail of every QSA visit back to the snapshot the window took at its start (tail_snap_, one per visit slot).  A stop-path probe
// is a window that ran the coda and the fill: each QSA visit snapshotted the tail and then appended the window's key rows to it.  The window
// that follows would snapshot the APPENDED tail as its own start (and the commit would restore that), so the tails go back first.  Everything
// else a window leaves in the persistent slots is overwritten by the next window of the same positions (K/V cells, indexer pooled blocks by
// position, the GDN staging rows; a window of 2 or more tokens does not advance the GDN state or conv history until the commit graph).
// THE INDEXER STATE A PROBE LEAVES.  A stop-path run writes, for each QSA visit, its tail (the raw block being filled), the dead key, the pooled rows
// and the block position.  The full window that follows reads the tail before it writes it (restored from the window's own snapshot, tail_snap_), and
// the other three are the same state the probe's own stop path wrote: restored from seg_tail_save_ (taken by seg_save_tails before the probe's run, so
// it is the state before the probe), which makes the probe leave the indexer exactly as it found it, whichever of them the full window reads first.
size_t Verifier::seg_save_stride() const {
    const ModelGeometry& g = *g_;
    const SessionState& ss = *ss_;
    const strata::kernels::QsaShapes sh = shapes_of(g);
    const size_t TS = (size_t) ((sh.idx_block - 1) * g.idx_key_dim);
    const size_t D = (size_t) g.idx_key_dim;
    size_t rows = 0;
    for (const strata::kernels::LoopStep& stp : sched_)
        if (is_qsa_layer(g, stp.layer)) rows = std::max(rows, (size_t) ss.qsa_states[(size_t) stp.qsa_slot].idx_pooled_rows);
    // (tail | dead key | pooled rows | block position: the int32 bit for bit), rounded to 4 floats: copy_from_mapped needs 16-byte bases
    return (TS + D + rows * D + 4) & ~(size_t) 3;
}

// One QSA visit's dead key, pooled rows and block position: to seg_tail_save_ (save) or back into the slot.  The layout is the one seg_save_stride sizes.
bool Verifier::seg_copy_indexer(int qi, bool save, cudaStream_t s) {
    if (seg_tail_save_ == nullptr) return false;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const strata::kernels::QsaShapes sh = shapes_of(g);
    const int64_t TS = (sh.idx_block - 1) * g.idx_key_dim;
    const int64_t D = g.idx_key_dim;
    auto& st = ss.qsa_states[(size_t) qi];
    const int64_t rows = st.idx_pooled_rows;
    float* const base = seg_tail_save_ + (size_t) qi * seg_save_stride();
    float* const sv_dead = base + TS;
    float* const sv_pool = sv_dead + D;
    float* const sv_pos = sv_pool + rows * D;
    if (save) {
        strata::kernels::copy_from_mapped(sv_dead, st.idx_dead, D, s);
        strata::kernels::copy_from_mapped(sv_pool, st.idx_pooled, rows * D, s);
        (void) cudaMemcpyAsync(sv_pos, st.idx_block_pos, sizeof(int32_t), cudaMemcpyDefault, s);   // one word: below the kernel's 4
    } else {
        strata::kernels::copy_from_mapped(st.idx_dead, sv_dead, D, s);
        strata::kernels::copy_from_mapped(st.idx_pooled, sv_pool, rows * D, s);
        (void) cudaMemcpyAsync(st.idx_block_pos, sv_pos, sizeof(int32_t), cudaMemcpyDefault, s);
    }
    return true;
}

void Verifier::seg_restore_tails() {
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const strata::kernels::QsaShapes sh = shapes_of(g);
    const int64_t TS = (sh.idx_block - 1) * g.idx_key_dim;
    for (const strata::kernels::LoopStep& stp : sched_)
        if (is_qsa_layer(g, stp.layer)) {
            const int64_t qi = stp.qsa_slot;
            strata::kernels::copy_from_mapped(ss.qsa_states[(size_t) qi].idx_tail, tail_snap_ + (size_t) qi * TS, TS, cs_);
            if (seg_tail_saved_) seg_copy_indexer((int) qi, false, cs_);
        }
}

// The start state of a pass-choice window, saved on the device before its first graph launches (seg_fail rewinds to it).  Only the indexer tails
// need it: they are the one state a window reads before it writes (the rest is rewritten by the window that runs again, see the probe's notes
// below), and a window that stops mid-way has appended to some of them.  Each visit's tail goes to its own slot of seg_tail_save_ (the same
// indexing as seg_restore_tails).  The buffer is allocated on first use, so a process that never runs the pass choice never has it.
bool Verifier::seg_save_tails(std::string& err) {
    seg_tail_saved_ = false;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const strata::kernels::QsaShapes sh = shapes_of(g);
    const int64_t TS = (sh.idx_block - 1) * g.idx_key_dim;
    const size_t stride = seg_save_stride();
    if (seg_tail_save_ == nullptr) {
        const uint64_t nQ = (uint64_t) strata::kernels::loop_visit_count(strata::kernels::LoopStateKind::kQsa, g.qsa_interval, 0, g.n_layers);
        if (cudaMalloc((void**) &seg_tail_save_, (size_t) nQ * stride * sizeof(float)) != cudaSuccess) {
            (void) cudaGetLastError();
            seg_tail_save_ = nullptr;
            return true;   // (no save: seg_fail then refuses to rewind and the error stands, as it did before the pass choice had a rewind)
        }
    }
    for (const strata::kernels::LoopStep& stp : sched_)
        if (is_qsa_layer(g, stp.layer)) {
            const int64_t qi = stp.qsa_slot;
            strata::kernels::copy_from_mapped(seg_tail_save_ + (size_t) qi * stride, ss.qsa_states[(size_t) qi].idx_tail, TS, cs_);
            seg_copy_indexer((int) qi, true, cs_);
        }
    seg_tail_saved_ = true;
    (void) err;
    return true;
}

// The end of a pass-choice window, bounded.  cudaStreamSynchronize has no timeout, and a spin kernel that waits on a word nobody raises would hold
// the host there for ever with no message (the step loop's own 20 s wait names its layer; this one did not).  The event is recorded after the
// stream's last work and polled; the poll sleeps after the first few thousand spins so it does not load a core beside the expert workers.
cudaError_t Verifier::seg_sync_bounded(cudaStream_t s) {
    if (seg_end_ev_ == nullptr && cudaEventCreateWithFlags(&seg_end_ev_, cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        seg_end_ev_ = nullptr;
        return cudaErrorMemoryAllocation;   // (no event: the caller reports the error; an unbounded sync here would be the silent hang again)
    }
    if (cudaEventRecord(seg_end_ev_, s) != cudaSuccess) {
        (void) cudaGetLastError();
        return cudaErrorLaunchFailure;
    }
    const Clock::time_point t0 = Clock::now();
    uint32_t spins = 0;
    for (;;) {
        const cudaError_t q = cudaEventQuery(seg_end_ev_);
        if (q != cudaErrorNotReady) return q;
        if (Clock::now() - t0 > std::chrono::seconds(20)) return cudaErrorNotReady;
        if ((++spins & 1023u) != 0) _mm_pause();
        else std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
}

// A pass-choice window (or probe) that cannot finish.  The one log line names the wait, the window size, the cut and whether it is a probe; then the
// GPU is released and drained, the tails are rewound to the start state saved by seg_save_tails, the flags of the window are cleared, and the window
// runs again as a plain window (g_seg_off: seg_chain_wanted and seg_plan_window answer no from now on).  A probe does not run again: it returns
// with seg_passes_run_ 0, and seg_probe_shadow stops probing and runs the window plain.  Without a save (the allocation failed) the rewind is not
// possible, so the error is returned as before the pass choice existed.  A GPU that does not drain after the release is an error (restart).
bool Verifier::seg_fail(int T, const std::string& where, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                        std::string& err) {
    const bool probe = seg_probing_;
    const int cut = probe ? seg_probe_cut_ : seg_stop_cut_;
    const char* kind = probe ? "probe" : (seg_shadow_now_ ? "shadow" : "chain");
    std::fprintf(stderr,
                 "strata loop: the pass choice's %s window timed out waiting for %s (%d tokens, cut %d, probe %s, passes run %d): the pass choice is OFF "
                 "for this process; the engine keeps serving and this window runs again plain\n",
                 kind, where.c_str(), T, cut, probe ? "yes" : "no", seg_passes_run_);
    g_seg_off.store(true);
    if (g_trace) diag(stderr);
    const bool drained = release_gpu_waits(5000);
    seg_probing_ = false;
    seg_shadow_now_ = false;
    seg_stop_cut_ = -1;
    seg_passes_run_ = 0;
    if (!drained) {
        err = "verify: the pass choice's window never finished after its release (restart the engine)";
        return false;
    }
    if (!seg_tail_saved_) {
        err = "verify: the pass choice's window timed out and its start state was not saved (restart the engine)" + std::string(" (") + where + ")";
        return false;
    }
    // the GPU is drained: no spin kernel of the window is left, every flag is restaged by the window that follows, and the copy stream's host
    // functions have run (its queue is empty)
    released_.store(false);
    copy_used_ = false;
    {
        const ModelGeometry& g = *g_;
        SessionState& ss = *ss_;
        const strata::kernels::QsaShapes sh = shapes_of(g);
        const int64_t TS = (sh.idx_block - 1) * g.idx_key_dim;
        const size_t stride = seg_save_stride();
        for (const strata::kernels::LoopStep& stp : sched_)
            if (is_qsa_layer(g, stp.layer)) {
                const int64_t qi = stp.qsa_slot;
                strata::kernels::copy_from_mapped(ss.qsa_states[(size_t) qi].idx_tail, seg_tail_save_ + (size_t) qi * stride, TS, cs_);
                seg_copy_indexer((int) qi, false, cs_);
            }
        const cudaError_t se = cudaStreamSynchronize(cs_);
        if (se != cudaSuccess) {
            err = std::string("verify: the rewind of the pass choice's window failed: ") + cudaGetErrorString(se);
            return false;
        }
    }
    if (probe) return true;   // seg_probe_shadow: no sample from this probe, and no further probes (g_seg_off)
    return run(T, tokens, pos0, pool, user, out, err);
}

// A SHADOW window's ground truth.  For every owned cut j this runs the stop path for real: run() itself on the same tokens and positions as a
// genuine stop after pass j (seg_probing_: seg_plan_window gives it stop cut j), i.e. the pass graphs up to j, the fill, the CODA and the head, the
// graphs and the host walk a stopped window uses - through the doorbell path and the all-resident path alike, because it IS a stopped window.  The
// tokens it put out are kept (seg_probe_tok_), the indexer tails go back (seg_restore_tails), and the caller then runs the window with every pass.
// What a probe leaves behind, and why the window after it is unaffected (T >= 2, no self-committing window; the caller checks):
//  - GDN: the base and visit slots' conv history and recurrent state are advanced only by the commit graph (or by a one-token self-committing window,
//    excluded here); the probe wrote staging rows (qkv, conv output, gate, beta) of the visits it ran and the fill copied them to later passes' slots;
//    the full window writes every visit's staging rows again before anything reads them.
//  - QSA: K/V rows at the window's cells of every visit slot (the fill included), the indexer's raw rows, pooled blocks (addressed by position)
//    and the tail: the full window rewrites the same cells and blocks; the tail is the one state it READS before writing, restored here.
//  - residual, R_mprev_, anchors, scratch, the head's logits and tokens (m_out_): rewritten by the full window; the probe's tokens were copied out.
//  - host: the doorbell/flag/ticket words restart with every window (as after any stopped window); expert reads, the cache and the look-ahead
//    take the probe's picks as touches (statistics); the learners that read a window after its sync (the pass choice's, the own learner's) count the
//    probe as a stopped window (see loop_skip_window, own_learn_window); spec_q_/spec_nq_ (consumed by the head's sampling) and the window count are
//    put back.
bool Verifier::seg_probe_shadow(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, std::string& err) {
    const int Np = strata::kernels::loop_adapter().num_passes;
    const double c = seg_conf_win_;
    const int32_t* const sq = spec_q_;
    const int snq = spec_nq_;
    const int64_t swin = spec_windows;
    const auto wn = windows;
    for (int j = 0; j < kSegMax; ++j) { seg_probe_have_[j] = false; seg_probe_agree_[j] = -1; seg_probe_agree0_[j] = -1; seg_probe_ms_[j] = NAN; }
    bool all = true;
    int owned = 0;
    std::vector<int32_t> o((size_t) std::max(T, 8), -2);
    // the first probe of the process is said twice (when it starts, and when it ends with its time), so the next GPU test shows how far it gets
    static bool first_probe_said = false;
    for (int j = 0; j + 1 < Np; ++j) {
        if (!seg_cut_on(j)) continue;
        ++owned;
        seg_probing_ = true;
        seg_probe_cut_ = j;
        seg_probe_conf_ = c;
        spec_q_ = nullptr;   // (the probe's own head sampling is the plain one; the judged one belongs to the real window)
        spec_nq_ = 0;
        const bool say = !first_probe_said;
        if (say) {
            first_probe_said = true;
            std::fprintf(stderr, "strata loop: the first shadow probe starts: cut %d, %d tokens\n", j, T);
        }
        // the indexer state before this probe (its own run's stop path writes it; seg_restore_tails puts it back): saved here, not left to the
        // probe's run, so the rewind never depends on whether that run took the chain
        if (!seg_save_tails(err)) {
            seg_probing_ = false;
            return false;
        }
        const Clock::time_point t0 = Clock::now();
        const bool ok = run(T, tokens, pos0, pool, user, o.data(), err);
        seg_probing_ = false;
        if (!ok) {   // the probe's window failed: the request fails; the tails and the state the probe touched go back as far as they can
            seg_restore_tails();
            seg_conf_win_ = c;
            seg_shadow_now_ = false;
            seg_stop_cut_ = -1;
            seg_passes_run_ = 0;
            spec_q_ = sq;
            spec_nq_ = snq;
            spec_windows = swin;
            windows = wn;
            return false;
        }
        const double ms = ms_since(t0);
        if (seg_passes_run_ == j + 1) {   // it stopped where it should have (a window that ran the single graph would agree with itself trivially)
            for (int t = 0; t < T && t < 8; ++t) seg_probe_tok_[j][t] = o[(size_t) t];
            seg_probe_have_[j] = true;
            seg_probe_ms_[j] = ms;
            if (say) std::fprintf(stderr, "strata loop: the first shadow probe ran: cut %d, %d tokens, %.1f ms\n", j, T, ms);
        } else {
            all = false;
        }
        seg_restore_tails();
        if (g_seg_off.load()) {   // the probe's window timed out (seg_fail): the pass choice is off now, so no further probes and no shadow
            all = false;
            break;
        }
    }
    seg_conf_win_ = c;
    seg_shadow_now_ = !g_seg_off.load();
    seg_stop_cut_ = -1;
    seg_passes_run_ = 0;
    spec_q_ = sq;
    spec_nq_ = snq;
    spec_windows = swin;
    windows = wn;
    seg_probes_ran_ = all && owned > 0;
    return true;
}

bool Verifier::prebuild_windows(std::string& err) {
    refresh_ar();
    for (int T = 1; T <= max_t_ && T <= 8; ++T) {
        if (!capture(T, err)) return false;
        std::string why;
        if (seg_eligible(T, why) && !seg_state_[ar_off_ ? 1 : 0][T]) {   // capture() goes on without the chain: every window would loop
            err = "the pass graphs of the " + std::to_string(T) + "-token window could not be built";
            return false;
        }
    }
    return true;
}

bool Verifier::seg_chain_wanted(int T) const {
    if (g_seg_off.load()) return false;   // a timed-out pass-choice window switched the pass choice off for the process: every window runs plain
    if (T < 1 || T > 8 || !seg_state_[ar_off_ ? 1 : 0][T] || seg_thr_h_ == nullptr || cyclic() || next_ != nullptr) return false;
    if (loop_detector_mode()) return false;          // (no split graphs: plain_ or the full loop graph)
    return seg_shadow_now_ || seg_stop_cut_ >= 0;   // (seg_plan_window ran at the start of this window)
}

bool Verifier::capture_seg(int T, std::string& err) {
    const int ai = ar_off_ ? 1 : 0;
    if (T < 1 || T > 8) return false;
    if (seg_tried_[ai][T]) return seg_state_[ai][T];
    if (loop_skip_mode() != SkipMode::kOn && !loop_more_on()) return false;   // both buttons off: nothing to build, nothing to say
    seg_tried_[ai][T] = true;
    std::string why;
    // one line per cause per start, not one per window size or per graph variant: the causes do not depend on T (the window size one cannot
    // reach here: capture_seg returns for T outside 1..8 above), so the first window size to ask says it for all
    static std::set<std::string> said_causes;
    if (!seg_eligible(T, why)) {
        if (said_causes.insert(why).second)
            std::fprintf(stderr, "strata loop: the per-window pass choice is off for every window size: %s (every window runs every pass)\n",
                         why.c_str());
        return false;
    }
    const int Np = strata::kernels::loop_adapter().num_passes;
    auto stop_capture = [&] {   // a failed recording must not leave the stream capturing
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cs_, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) {
            cudaGraph_t gx = nullptr;
            (void) cudaStreamEndCapture(cs_, &gx);
            if (gx != nullptr) cudaGraphDestroy(gx);
        }
        (void) cudaGetLastError();
    };
    auto drop_graphs = [&] {
        for (auto& gx : seg_graphs_)
            if (gx != nullptr) cudaGraphDestroy(gx);
        seg_graphs_.clear();
    };
    auto fail = [&](const std::string& m) {
        seg_rec_ = 0;
        stop_capture();
        drop_graphs();
        for (int j = 0; j < kSegMax; ++j) {
            if (seg_p_[ai][T][j]) { cudaGraphExecDestroy(seg_p_[ai][T][j]); seg_p_[ai][T][j] = nullptr; }
            if (seg_fin_[ai][T][j]) { cudaGraphExecDestroy(seg_fin_[ai][T][j]); seg_fin_[ai][T][j] = nullptr; }
        }
        if (plain_[ai][T]) { cudaGraphExecDestroy(plain_[ai][T]); plain_[ai][T] = nullptr; }
        seg_state_[ai][T] = false;
        if (said_causes.insert("build: " + m).second)
            std::fprintf(stderr, "strata loop: the per-window pass choice could not be built for the %d-token window (%s); every window runs every pass\n", T,
                         m.c_str());
        err = m;
        return false;
    };
    if (loop_detector_mode()) {
        if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return fail("begin capture failed (plain)");
        std::string werr;
        plain_rec_ = true;
        const bool okw = record_window(T, cs_, werr);
        plain_rec_ = false;
        cudaGraph_t gp = nullptr;
        const cudaError_t cep = cudaStreamEndCapture(cs_, &gp);
        if (!okw || cep != cudaSuccess || gp == nullptr) {
            if (gp != nullptr) cudaGraphDestroy(gp);
            return fail(!okw ? werr : std::string("end capture (plain): ") + cudaGetErrorString(cep));
        }
        std::string ierr;
        const bool made = instantiate_evicting(plain_[ai][T], gp, {}, "verify: instantiate: ", ierr);
        cudaGraphDestroy(gp);
        if (!made) return fail(ierr);
        seg_state_[ai][T] = true;
        std::fprintf(stderr, "strata verify: captured the plain graph of the %d-token window (the detector runs beside it)\n", T);
        return true;
    }
    // the pass graphs: one capture, cut at every pass boundary below the last (seg_at)
    seg_graphs_.clear();
    seg_rec_ = 1;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return fail("begin capture failed");
    std::string rerr;
    const bool ok1 = record_window(T, cs_, rerr);
    cudaGraph_t last = nullptr;
    const cudaError_t ce1 = cudaStreamEndCapture(cs_, &last);
    seg_rec_ = 0;
    if (!ok1 || ce1 != cudaSuccess || last == nullptr) {
        if (last != nullptr) cudaGraphDestroy(last);
        return fail(!ok1 ? rerr : std::string("end capture: ") + cudaGetErrorString(ce1));
    }
    seg_graphs_.push_back(last);
    // the graphs come in order: pass graph 0, pass graph 1, ..., the last pass graph
    if ((int) seg_graphs_.size() != Np) return fail("the pass graphs number " + std::to_string(seg_graphs_.size()) + ", not " + std::to_string(Np));
    for (int j = 0; j < Np; ++j) {
        std::string ierr;
        if (!instantiate_evicting(seg_p_[ai][T][j], seg_graphs_[(size_t) j], {}, "verify: instantiate: ", ierr)) return fail(ierr);
    }
    drop_graphs();
    // the fin graphs: stop after pass j (j = 0 .. passes - 2): the fill of the passes not run, the coda, the head
    for (int j = 0; j + 1 < Np; ++j) {
        seg_rec_ = 2;
        seg_fin_j_ = j;
        if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return fail("begin capture failed (fin)");
        std::string ferr;
        const bool okf = record_window(T, cs_, ferr);
        cudaGraph_t gf = nullptr;
        const cudaError_t cef = cudaStreamEndCapture(cs_, &gf);
        seg_rec_ = 0;
        if (!okf || cef != cudaSuccess || gf == nullptr) {
            if (gf != nullptr) cudaGraphDestroy(gf);
            return fail(!okf ? ferr : std::string("end capture (fin): ") + cudaGetErrorString(cef));
        }
        std::string ierr;
        const bool made = instantiate_evicting(seg_fin_[ai][T][j], gf, {}, "verify: instantiate: ", ierr);
        cudaGraphDestroy(gf);
        if (!made) return fail(ierr);
    }
    seg_state_[ai][T] = true;
    std::fprintf(stderr, "strata verify: captured the pass-choice chain of the %d-token window (%d pass graphs, %d fin graphs)\n", T, Np, Np - 1);
    return true;
}

// Host: the step at cut j.  The plan of the window was made at launch (seg_plan_window), so nothing is waited for here: the graph that follows
// goes out on the window's stream at once: the fin graph of cut j when the window stops here (a real stop or a shadow's probe), else the next pass
// graph.  Each launch is followed by ONE event; a graph's time is the interval from the end event of the graph launched before it (the window's start
// event for the first) to its own, read after the window's sync (verify.hpp seg_ev_): the GPU's span from the end of the graph before to the end of
// this one.  The old bracket (an event before the launch, one after) started its clock when the HOST enqueued, so a late or slow cudaGraphLaunch
// (a doorbell round trip, a host thread beside the expert workers) was counted as graph time: the same readout read 0.235, 1.153 and 2.346 ms in identical
// legs.  A gap the host leaves between two graphs is still in the interval, and should be: it is what continuing the window costs.
bool Verifier::seg_decide(int T, int j, bool& stop, std::string& err) {
    const int ai = ar_off_ ? 1 : 0;
    stop = seg_stop_cut_ == j;
    auto launch = [&](cudaGraphExec_t gx, int kind, int idx) -> bool {
        if (gx == nullptr) { err = "verify loop: the pass choice's next graph is missing"; return false; }
        const bool timed = seg_ev_[kind][idx][1] != nullptr && seg_ev_last_ != nullptr;
        const cudaError_t le = cudaGraphLaunch(gx, cs_);
        if (le != cudaSuccess) { err = std::string("verify loop: the pass choice's launch: ") + cudaGetErrorString(le); return false; }
        if (timed) {
            cudaEventRecord(seg_ev_[kind][idx][1], cs_);
            seg_ev_from_[kind][idx] = seg_ev_last_;
            seg_ev_last_ = seg_ev_[kind][idx][1];
            seg_ev_used_[kind][idx] = true;
        }
        return true;
    };
    return stop ? launch(seg_fin_[ai][T][j], 2, j) : launch(seg_p_[ai][T][j + 1], 1, j + 1);
}

// the window captures' measured VRAM (window_capture_stats): summed over this run, read by the serve path's reserve file
static std::atomic<uint64_t> g_wc_captures{0};
static std::atomic<uint64_t> g_wc_drop_bytes{0};

bool Verifier::capture(int T, std::string& err) {
    cudaGraphExec_t& exec_t = ar_off_ ? exec_nr_[T] : exec_[T];
    if (exec_t != nullptr) {
        std::string ignore;
        (void) capture_seg(T, ignore);   // (a no-op once tried; the single graph above is the fallback either way)
        return true;
    }
    // the VRAM this capture takes (the reserve's per-window term, vram-reserve-rules): the free figure before and after, read on
    // every exit of this function
    struct CaptureDrop {
        size_t before = 0;
        CaptureDrop() {
            size_t t = 0;
            if (cudaMemGetInfo(&before, &t) != cudaSuccess) { before = 0; (void) cudaGetLastError(); }
        }
        ~CaptureDrop() {
            size_t after = 0, t = 0;
            if (before == 0 || cudaMemGetInfo(&after, &t) != cudaSuccess) { (void) cudaGetLastError(); return; }
            g_wc_drop_bytes += after < before ? (uint64_t) (before - after) : 0;
            ++g_wc_captures;
        }
    } capture_drop;
    {   // said before the capture: a process that exits inside it (#1275: Windows, 313 MiB free) leaves this line as the trace
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess)
            std::fprintf(stderr, "strata verify: capturing the %d-token window (%zu MiB of VRAM free)\n", T, free_b >> 20);
        else
            (void) cudaGetLastError();
    }
    // STRATA_DECODE_STAGE_TIMERS: the stage events are created before the capture starts (its thread-local mode)
    const int stage_key = T * 2 + (ar_off_ ? 1 : 0);
    const bool stage_on = stage_timing_on();
    if (stage_on) stage_prepare(stage_key, g_->n_layers);
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin capture failed";
        return false;
    }
    std::string rerr;
    stage_cur_ = stage_on ? &stage_chains_[stage_key] : nullptr;
    const bool ok = record_window(T, cs_, rerr);
    stage_cur_ = nullptr;
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        err = rerr;
        return false;
    }
    if (ce != cudaSuccess) {
        err = std::string("verify: end capture: ") + cudaGetErrorString(ce);
        return false;
    }
#if defined(STRATA_USE_HIP)   // 143-amdk: the same listing on HIP (kernel names by hipKernelNameRefByPtr); STRATA_VERIFY_NODES=2 also lists the first nodes in graph order
    if (std::getenv("STRATA_VERIFY_NODES") != nullptr) {
        size_t nn = 0;
        hipGraphGetNodes(graph, nullptr, &nn);
        std::vector<hipGraphNode_t> nodes(nn);
        hipGraphGetNodes(graph, nodes.data(), &nn);
        std::map<std::string, int> kinds;
        std::string seq;
        size_t shown = 0;
        for (hipGraphNode_t nd : nodes) {
            hipGraphNodeType ty;
            hipGraphNodeGetType(nd, &ty);
            std::string name = "type" + std::to_string((int) ty);
            if (ty == hipGraphNodeTypeKernel) {
                hipKernelNodeParams kp{};
                if (hipGraphKernelNodeGetParams(nd, &kp) == hipSuccess && kp.func != nullptr) {
#if defined(_WIN32)
                    using Fn_hipKernelNameRefByPtr = const char* (*)(const void*, hipStream_t);
                    static auto p_hipKernelNameRefByPtr = reinterpret_cast<Fn_hipKernelNameRefByPtr>(
                        GetProcAddress(GetModuleHandleA("amdhip64_7.dll"), "hipKernelNameRefByPtr"));
                    const char* fn = p_hipKernelNameRefByPtr ? p_hipKernelNameRefByPtr(kp.func, nullptr) : nullptr;
#else
                    const char* fn = hipKernelNameRefByPtr(kp.func, nullptr);
#endif
                    if (fn != nullptr) name = fn;
                }
            } else if (ty == hipGraphNodeTypeMemcpy) name = "memcpy";
            else if (ty == hipGraphNodeTypeMemset) name = "memset";
            ++kinds[name];
            if (std::atoi(std::getenv("STRATA_VERIFY_NODES")) >= 2 && shown++ < 400) seq += "\n  " + name.substr(0, 110);
        }
        std::vector<std::pair<int, std::string>> v;
        for (auto& [k2, c] : kinds) v.push_back({c, k2});
        std::sort(v.rbegin(), v.rend());
        std::fprintf(stderr, "strata verify: the %d-token window graph has %zu nodes:", T, nn);
        for (size_t i = 0; i < v.size() && i < 80; ++i) std::fprintf(stderr, "\n %4d x %.110s", v[i].first, v[i].second.c_str());
        std::fprintf(stderr, "\n%s\n", seq.c_str());
    }
#endif
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)   // a CUDA debug listing (node types, kernel names)
    if (std::getenv("STRATA_VERIFY_NODES") != nullptr) {   // what the window graph holds
        size_t nn = 0;
        cudaGraphGetNodes(graph, nullptr, &nn);
        std::vector<cudaGraphNode_t> nodes(nn);
        cudaGraphGetNodes(graph, nodes.data(), &nn);
        std::map<std::string, int> kinds;
        for (cudaGraphNode_t nd : nodes) {
            cudaGraphNodeType ty;
            cudaGraphNodeGetType(nd, &ty);
            std::string name = "type" + std::to_string((int) ty);
            if (ty == cudaGraphNodeTypeKernel) {
                cudaKernelNodeParams kp{};
                if (cudaGraphKernelNodeGetParams(nd, &kp) == cudaSuccess) {
#if CUDART_VERSION >= 12030   // cudaFuncGetName arrived in CUDA 12.3
                    const char* fn = nullptr;
                    if (cudaFuncGetName(&fn, kp.func) == cudaSuccess && fn) name = fn;
#endif
                }
            } else if (ty == cudaGraphNodeTypeMemcpy) name = "memcpy";
            else if (ty == cudaGraphNodeTypeMemset) name = "memset";
            ++kinds[name];
        }
        std::vector<std::pair<int, std::string>> v;
        for (auto& [k2, c] : kinds) v.push_back({c, k2});
        std::sort(v.rbegin(), v.rend());
        std::fprintf(stderr, "strata verify: the %d-token window graph has %zu nodes:", T, nn);
        for (size_t i = 0; i < v.size() && i < 40; ++i) std::fprintf(stderr, " %d x %.60s;", v[i].first, v[i].second.c_str());
        std::fprintf(stderr, "\n");
#if CUDART_VERSION >= 12030   // the programmatic (PDL) edges: CUDA allows them only from a kernel node to a kernel node
        size_t ne = 0;
#if CUDART_VERSION >= 13000
        cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &ne);
#else
        cudaGraphGetEdges_v2(graph, nullptr, nullptr, nullptr, &ne);
#endif
        std::vector<cudaGraphNode_t> from(ne), to(ne);
        std::vector<cudaGraphEdgeData> ed(ne);
#if CUDART_VERSION >= 13000
        const cudaError_t ge = cudaGraphGetEdges(graph, from.data(), to.data(), ed.data(), &ne);
#else
        const cudaError_t ge = cudaGraphGetEdges_v2(graph, from.data(), to.data(), ed.data(), &ne);
#endif
        size_t prog = 0, bad = 0;
        for (size_t i = 0; ge == cudaSuccess && i < ne; ++i) {
            if (ed[i].type != cudaGraphDependencyTypeProgrammatic) continue;
            ++prog;
            cudaGraphNodeType ta, tb2;
            if (cudaGraphNodeGetType(from[i], &ta) != cudaSuccess || cudaGraphNodeGetType(to[i], &tb2) != cudaSuccess ||
                ta != cudaGraphNodeTypeKernel || tb2 != cudaGraphNodeTypeKernel)
                ++bad;
        }
        if (ge != cudaSuccess) cudaGetLastError();
        std::fprintf(stderr, "strata verify: %zu edges, %zu programmatic (PDL), %zu of them not kernel to kernel%s\n", ne,
                     prog, bad, ge != cudaSuccess ? " (the edge query failed)" : "");
#endif
    }
#endif
    const bool made = instantiate_evicting(exec_t, graph, {}, "verify: instantiate: ", err);
    cudaGraphDestroy(graph);
    if (!made) return false;
    const cudaError_t ue = cudaGraphUpload(exec_t, cs_);
    const cudaError_t us = cudaStreamSynchronize(cs_);
    std::fprintf(stderr, "strata verify: captured the %d-token window (upload %s, sync %s)\n", T,
                 cudaGetErrorString(ue), cudaGetErrorString(us));
    {
        std::string ignore;
        (void) capture_seg(T, ignore);   // the per-window pass choice's chain, beside the single graph (a refusal or a failure leaves the single graph)
    }
    return true;
}

bool Verifier::capture_commit(std::string& err) {
    if (commit_exec_ != nullptr) return true;
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ID = g.idx_key_dim, MT = max_t_;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * g.hc * g.n_embd;   // the model's own hc_dim (8192 on Qwen4, 10240 on Qwen3.8)
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        copy_i32_from_mapped(commit_, m_commit_, 2 + MT, cs_);
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        // engine-latency (STRATA_COMMIT_BATCH, default on; =0 keeps the per-layer loop): every GDN layer's conv history and
        // state in two launches instead of two per layer (~70 graph nodes fewer; the same arithmetic per layer, bitwise).
        // The commit runs between a window and the draft round, which on HIP waits for it.
#if defined(STRATA_GPU_METAL)   // no batched commit kernels on Metal: the per-layer loop (the Mac engine's gated path)
        static const bool commit_batch = false;
#else
        static const bool commit_batch = [] { const char* e = std::getenv("STRATA_COMMIT_BATCH"); return !e || e[0] != '0'; }();
#endif
        const bool commit_batch_eff = commit_batch;
        // E1: the stage's visits of a kind take the consecutive state slots [first, first + count) (the base rows, then the extra passes'
        // rows: build_loop_schedule).  A batch covers one such block, one slot per visit, so the visit order does not matter: every
        // slot's commit reads and writes its own state and staging rows.  The per-layer loop below keeps the same slots.
        auto commit_plan = cyclic() ? cyc_owner_steps() : build_loop_schedule(g.n_layers, g.qsa_interval, lb_, le_);
        if (strata::kernels::loop_detector_shared())   // a later pass's QSA visit is pass 0's slot: committed once (the batched form needs it)
            commit_plan.erase(std::remove_if(commit_plan.begin(), commit_plan.end(),
                                             [&](const auto& stp) { return stp.pass > 0 && is_qsa_layer(g, stp.layer); }),
                              commit_plan.end());
        int64_t n_gdn_vis = 0, n_qsa_vis = 0;
        for (const auto& stp : commit_plan) (is_qsa_layer(g, stp.layer) ? n_qsa_vis : n_gdn_vis) += 1;
        auto slots_block = [&](bool qsa, int64_t first, int64_t count) {
            std::vector<char> seen((size_t) count, 0);
            for (const auto& stp : commit_plan) {
                if (is_qsa_layer(g, stp.layer) != qsa) continue;
                const int64_t s_rel = (qsa ? stp.qsa_slot : stp.gdn_slot) - first;
                if (s_rel < 0 || s_rel >= count || seen[(size_t) s_rel]) return false;
                seen[(size_t) s_rel] = 1;
            }
            return true;
        };
        bool gdn_batched = false;
        if (commit_batch_eff && slots_block(false, gdn_index, n_gdn_vis)) {
            bool norms_ok = true;   // the per-layer loop checks each layer's ssm_norm.weight: keep that check
            for (int64_t l = lb_; l < le_ && norms_ok; ++l)
                if (!is_qsa_layer(g, l)) norms_ok = need(LayerView(*wt_, l), "ssm_norm.weight", err) != nullptr;
            if (!norms_ok) ok = false;
            else if (n_gdn_vis > 0)
                gdn_batched = gdn_commit_layers(
                    ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats, (int64_t) gdn_floats,
                    (int64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size, qkv_L_ + (size_t) gdn_index * MT * C,
                    MT * C, h_L_ + (size_t) gdn_index * MT * C, MT * C, gate_L_ + (size_t) gdn_index * MT * HV,
                    beta_L_ + (size_t) gdn_index * MT * HV, MT * HV, (int) C, (int) g.ssm_k_heads, (int) HV, (int) MT,
                    (int) n_gdn_vis, commit_, cs_);
        }
        // the QSA layers' tail restore + indexer append, one launch for all of them (one block per layer)
        // (E1) with a loop a stage can hold more QSA visits than one launch takes (kMax layers): the block is split into launches of kMax
        // consecutive slots.  Without a loop it is one launch, or none when there are more layers than kMax, as before.
        bool qsa_batched = false;
        if (commit_batch_eff && ok && !g_no_batch_kv && slots_block(true, qsa_index, n_qsa_vis)) {
            const bool split = loop_adapter().loaded();
            std::vector<int64_t> q_layer((size_t) n_qsa_vis, 0);
            for (const auto& stp : commit_plan)
                if (is_qsa_layer(g, stp.layer)) q_layer[(size_t) (stp.qsa_slot - qsa_index)] = stp.layer;
            int64_t mc = -1;
            bool fits = split || n_qsa_vis <= QsaIndexerLayers::kMax;
            for (int64_t i = 0; i < n_qsa_vis && fits; ++i) {
                const WeightRef* wikn = need(LayerView(*wt_, q_layer[(size_t) i]), "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; fits = false; break; }
                const QsaState& st = ss.qsa_states[(size_t) (qsa_index + i)];
                if (mc >= 0 && st.max_cells != mc) { fits = false; break; }
                mc = st.max_cells;
            }
            if (ok && fits && n_qsa_vis > 0) {
                for (int64_t c0 = 0; c0 < n_qsa_vis; c0 += QsaIndexerLayers::kMax) {
                    const int nq = (int) std::min<int64_t>(QsaIndexerLayers::kMax, n_qsa_vis - c0);
                    QsaIndexerLayers il;
                    for (int j = 0; j < nq; ++j) {
                        const int64_t qi = qsa_index + c0 + j;
                        const WeightRef* wikn = need(LayerView(*wt_, q_layer[(size_t) (c0 + j)]), "indexer.k_norm.weight", err);
                        const QsaState& st = ss.qsa_states[(size_t) qi];
                        il.gamma[j] = (const float*) wikn->data;
                        il.tail_src[j] = tail_snap_ + (size_t) qi * TS;
                        il.tail[j] = st.idx_tail; il.dead[j] = st.idx_dead; il.pooled[j] = st.idx_pooled;
                        il.block_pos[j] = st.idx_block_pos;
                    }
                    native_qsa_indexer_append_steps_layers(idx_raw_L_ + (size_t) (qsa_index + c0) * MT * ID, MT * ID, commit_ + 2, 1,
                                                           (int) MT, 0, EPS, il, nq, s, mc, rope_scaling(), cs_);
                }
                qsa_batched = true;
            }
        }
        for (size_t sidx = 0; sidx < commit_plan.size() && ok; ++sidx) {
            const LoopStep& stp = commit_plan[sidx];
            const int64_t l = stp.layer;
            const LayerView v(*wt_, l);
            if (is_qsa_layer(g, l) && qsa_batched) {
                ++qsa_index;
            } else if (!is_qsa_layer(g, l) && gdn_batched) {
                ++gdn_index;
            } else if (!is_qsa_layer(g, l)) {
                const int64_t gi = stp.gdn_slot;
                const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                if (!wnm) { ok = false; break; }
                float* state = ss.gdn_state + (size_t) (gi - ss.gdn_ord0) * gdn_floats;
                float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                const float* qkv = qkv_L_ + (size_t) gi * MT * C;
                gdn_conv_commit(conv, qkv, (int) C, commit_, cs_);
                gdn_step_norm_multi(state, h_L_ + (size_t) gi * MT * C, (int) C, gate_L_ + (size_t) gi * MT * HV,
                                    beta_L_ + (size_t) gi * MT * HV, z_, (const float*) wnm->data, EPS, y_dummy_,
                                    (int) g.ssm_k_heads, (int) HV, (int) MT, commit_, cs_,
                                    (int) MT);   // S26: t_out_begin = MT - the replay's outputs (y_dummy_) are never read
                ++gdn_index;
            } else {
                const int64_t qi = stp.qsa_slot;
                const QsaState& st = ss.qsa_states[qi];
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
                copy_from_mapped(st.idx_tail, tail_snap_ + (size_t) qi * TS, TS, cs_);
                const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                if (!g_no_batch_kv) {
                    native_qsa_indexer_append_steps(idx_raw_L_ + (size_t) qi * MT * ID, commit_ + 2, 1, (int) MT, 0,
                                                    (const float*) wikn->data, EPS, ib, s, st.max_cells, rope_scaling(), cs_);
                } else {
                    for (int64_t t = 0; t < MT; ++t)
                        native_qsa_indexer_append(idx_raw_L_ + (size_t) (qi * MT + t) * ID, commit_ + 2 + t, 0,
                                                  (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                  rope_scaling(), cs_);
                }
                ++qsa_index;
            }
        }
        if (ok && ss.ple.ready() && ple_stage()) copy_indexed(ss.ple.hist, hist_snap_, HS, commit_ + 1, HS, cs_);
    } catch (const std::exception& e) {
        err = std::string("verify commit: ") + e.what();
        ok = false;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (ce != cudaSuccess || cudaGraphInstantiate(&commit_exec_, graph, 0) != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("verify: commit capture: ") + cudaGetErrorString(ce);
        return false;
    }
    cudaGraphDestroy(graph);
    return true;
}

void Verifier::stage_inputs(int T, const int32_t* tokens, int64_t pos0) {
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    int32_t* const pk = h_pos_ + (size_t) max_t_ * g.n_head;
    int32_t* const pi = pk + (size_t) max_t_ * g.n_head_kv;
    dbg_T_ = T; dbg_pos0_ = pos0;
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + t * kStepCount, pos0 + t, s);
        const int32_t pos_t = (int32_t) (pos0 + t);
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = pos_t;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = pos_t;
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = pos_t;
    }
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    if (h_xlseq_ != nullptr) {   // latent-experts branch: the D stage's doorbell restarts with the window, and the CPU pool finds this verifier's D rows
        *(volatile uint32_t*) h_xlseq_ = 0;
        strata::core::latent_xl_current() = (const uint8_t*) h_latxl_;
        strata::core::latent_xlseq_current() = h_xlseq_;
    }
    // the overlapped split: the next stage's graph is launched after this, and must see THIS window's raise
    if (hflag_out_h_ != nullptr) *(volatile uint32_t*) hflag_out_h_ = 0;
    if (herr_h_ != nullptr) *(volatile uint32_t*) herr_h_ = 0;
    if (hdrop_h_ != nullptr) *(volatile uint32_t*) hdrop_h_ = (g_test_drop > 0 && windows + 1 == g_test_drop) ? 1u : 0u;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    _mm_sfence();
    last_t_ = T;
    last_pos0_ = pos0;
    for (int t = 0; t < T; ++t) last_tokens_[t] = tokens[t];
    staged_ = true;
}

void Verifier::collect_profile() {
    cudaMemcpy(prof_h_.data(), prof_, prof_h_.size() * 8, cudaMemcpyDeviceToHost);
    accumulate_profile(prof_h_.data());
}

void Verifier::accumulate_profile(const unsigned long long* stamps) {
    const ModelGeometry& g = *g_;
    const int64_t L = g.n_layers;
    auto at = [&](int64_t l, int i) { return stamps[(size_t) (l * kProfPer + i)]; };
    // D8: the derived columns below read stamps the hc-read kernels write themselves or the next
    // layer's first.  A slot no kernel stamped is 0 and its unsigned difference wrapped to ~1e19 ns -
    // which is why (gap)/head/hc0 printed ~1e14 ms per window.  A missing or out-of-order stamp now
    // contributes nothing.
    const auto gap = [](unsigned long long to, unsigned long long from) {
        return (from != 0 && to != 0 && to >= from) ? (double) (to - from) : 0.0;
    };
    // only this stage's layers [lb_, le_) are ever stamped (a layer split); the head only on the last stage
    for (int64_t l = lb_; l < le_; ++l) {
        const int kind = is_qsa_layer(g, l) ? 1 : 0;
        unsigned long long prev = at(l, 0);
        for (int i = 1; i <= 24; ++i) {
            const unsigned long long x = at(l, i);
            if (x == 0 || x < prev) continue;
            prof_sum_[kind][i] += (double) (x - prev);
            prev = x;
        }
        {   // the FFN-side read split like hc-read0: norm 30, down 31, up 32; what is left of 17 is the router, plan, doorbell
            const double n1 = gap(at(l, 30), at(l, 16)), d1 = gap(at(l, 31), at(l, 30)), u1 = gap(at(l, 32), at(l, 31));
            if (n1 > 0 && d1 > 0 && u1 > 0) {
                prof_sum_[kind][30] += n1;
                prof_sum_[kind][31] += d1;
                prof_sum_[kind][32] += u1;
                prof_sum_[kind][17] -= gap(at(l, 32), at(l, 16));
            }
        }
        if (l + 1 < le_) prof_sum_[kind][25] += gap(at(l + 1, 0), at(l, 24));
        const double dn = gap(at(l, 27), at(l, 0)), dd = gap(at(l, 28), at(l, 27)), du = gap(at(l, 1), at(l, 28));
        if (dn > 0 && dd > 0 && du > 0) {   // the split exists: show it split, not twice
            prof_sum_[kind][27] += dn;      // hc-read0: norm
            prof_sum_[kind][28] += dd;      //           down
            prof_sum_[kind][29] += du;      //           up (through both halves, as before)
            prof_sum_[kind][1] -= gap(at(l, 1), at(l, 0));   // (hc-read0 shown split)
        }
    }
    if (le_ == L) prof_sum_[0][26] += gap(at(L, 1), at(L, 0));
    ++prof_windows_;
}

// 0.1.43 (STRATA_ADAPT_OVERLAP): hold the host until the adaptive tier's copies up to `layer` have landed.  The wait
// is a spin on an atomic the copy stream's host functions raise (no driver call here); 20 s is the window's own limit.
bool Verifier::adapt_gate_wait(int32_t layer, std::string& err) {
    const Clock::time_point t0 = Clock::now();
    uint32_t spins = 0;
    while (adapt_gate_->reached() < layer) {
        _mm_pause();
        if ((++spins & 1023u) != 0) continue;
        if (Clock::now() - t0 > std::chrono::seconds(20)) {
            err = "verify: the adaptive tier's copies for layer " + std::to_string(layer) + " never landed" +
                  released_note(release_gpu_waits(5000));
            return false;
        }
    }
    ms_gate += ms_since(t0);
    return true;
}

bool Verifier::handoff_failed(std::string& err) const {
    if (herr_h_ == nullptr || *(const volatile uint32_t*) herr_h_ == 0) return false;
    err = "verify: layer split: the hand-off into layer " + std::to_string(lb_) + " did not arrive within " +
          std::to_string(g_split_wait_ns / 1000000ull) + " ms (STRATA_SPLIT_WAIT_MS); the window was not used. "
          "STRATA_SPLIT_OVERLAP=0 runs the serial order";
    trace_ev("HANDOFF-TIMEOUT", -1, lb_, (int64_t) (g_split_wait_ns / 1000000ull));
    return true;
}

bool Verifier::chain_overlap() const {
    return next_ != nullptr && !cyclic() && hflag_out_h_ != nullptr && hflag_out_d_ != nullptr && hcount_d_ != nullptr &&
           next_->hflag_in_h_ == hflag_out_h_ && next_->device_ != device_ && !next_->ple_stage();
}

bool Verifier::prelaunch(int T, const int32_t* tokens, int64_t pos0, std::string& err) {
    const OnDevice on_device(device_);
    prelaunched_ = 0;
    cudaGraphExec_t exec_t = ar_off_ ? exec_nr_[T] : exec_[T];   // #871: the variant the previous stage refreshed
    if (T < 1 || T > max_t_ || exec_t == nullptr) { err = "verify: prelaunch before the window was captured"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    if (pos0 + T > ss_->qsa_states[ss_->qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    const Clock::time_point t0 = Clock::now();
    if (g_verify_host_sync == 1) (void) cudaDeviceSynchronize();
    else if (g_verify_host_sync == 2) host_stage_probe(cs_, 1);
    stage_inputs(T, tokens, pos0);
    if (trace_h_ != nullptr) std::memset(trace_h_, 0, trace_n_ * 8);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    trace_ev("WINDOW-PRE", -1, -1, pos0 * 16 + T);
    ms_host += ms_since(t0);
    if (h_bal_ != nullptr) std::memset(h_bal_, 0, (size_t) bal_p_.size() * 4 * 8);   // this window's stamps only
    if (ar_on() && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    // 0.1.43: the same gate run() applies before it launches (the adaptive tier's copies land first)
    if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) && ar_on() &&
        !adapt_gate_wait((int32_t) g_->n_layers, err)) return false;
    la_learn_before_launch(T);
    const cudaError_t le = cudaGraphLaunch(exec_t, cs_);
    if (le == cudaSuccess && !la_learn_after_launch(T, err)) return false;
    trace_ev("LAUNCHED", -1, -1, (int64_t) le);
    if (le != cudaSuccess) { err = std::string("verify: launch: ") + cudaGetErrorString(le); return false; }
    (void) cudaStreamQuery(cs_);
    prelaunched_ = T;
    return true;
}

bool Verifier::run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err) {
#if defined(STRATA_GPU_METAL)
    (void) pool;
    (void) user;
    return strata::metal_engine::window_run(metal_, T, tokens, pos0, head_sampling_, out, err);
#endif
    using namespace strata::kernels;
    const OnDevice on_device(device_);
    last_batch_ = false;
    rt_last_ok_ = false;   // --state-gate: set again once this window has synced (see below)
    // QDH phase 2, M5: the donor row's device state, allocated here (host code, before any window of this call is captured)
    qdh_decode_start(g_->n_embd, g_->n_layers, max_t_, remote_opt_ != nullptr || latent_);
    qdh_between_windows();   // QDH M5: the dump slots taken by the last window (between windows: the last window has ended)
    stopp_prepare();   // STRATA_LOOP_STOPP: the stop ids into the mapped buffer (no-op when off)
    // a cyclic split: which hop of the itinerary this call runs (the caller enters at the first)
    const int hop = cyclic() ? (cyc_entered_ ? cyc_hop_ : 0) : -1;
    cyc_entered_ = false;
    if (hop >= 0) {
        if (hop >= (int) cyc_hops_->size() || (*cyc_hops_)[(size_t) hop].ver != this) {
            err = "verify: the cyclic split's itinerary does not start on this stage";
            return false;
        }
        cyc_visit_ = (*cyc_hops_)[(size_t) hop].visit;
        cyc_select(cyc_visit_);
    }
    const LoopVisit* cvis = hop >= 0 ? &cyc_visits_[(size_t) cyc_visit_] : nullptr;
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    if (lb_ == 0) router_trace_tokens(tokens, T);   // STRATA_ROUTER_TRACE (measurement): the window's tokens beside its routing
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    // the overlapped split launched this stage's window already: keep the graph variant (#871) chosen for it then,
    // or this thread would serve the window as the other variant
    const bool pre = prelaunched_ == T;
    prelaunched_ = 0;
    if (!pre && pre_launch_ && !pre_launch_(cs_, err)) return false;   // (a prelaunched window's was served with the first stage's)
    if (!pre) refresh_ar();
    if (!capture(T, err) || !capture_commit(err)) return false;
    const bool chain = chain_overlap();
    if (chain) {   // capture the next stage's window here, on this thread, so the helper only stages and launches
        const OnDevice on_next(next_->device_);
        next_->refresh_ar();                     // #871: the variant its prelaunch and its run() will both use
        if (!next_->capture(T, err) || !next_->capture_commit(err)) return false;
    }
    VDBG("captured; staging\n");
    // THE PER-WINDOW PASS CHOICE, the plan: the window's confidence (set_pass_confidence) against the re-check gate's P_HI and the armed cuts gives its
    // shadow flag and its stop cut, known now.  It is made BEFORE anything is staged because a shadow window first runs its stop-path probes
    // (seg_probe_shadow: run() again, a genuine stop per owned cut, on the same tokens and positions) and then goes on as an ordinary full window.
    seg_passes_run_ = 0;
    seg_plan_window();
    seg_probes_ran_ = false;
    if (seg_shadow_now_ && !seg_probing_) {
        // a probe needs a plain, self-contained launch: not a prelaunched or pre-staged window, no split, no overlapped hand-off, a window of two or
        // more tokens (a one-token window advances the GDN state in place: a stop run would not be undone; it has no draft rows, so it has no
        // confidence and is no shadow anyway), the chain built, and no judged sampling (its rejection test is the real window's own)
        const bool can = !pre && !staged_ && cvis == nullptr && next_ == nullptr && !chain && !pre_launch_ && lb_ == 0 && T >= 2 &&
                         !window_self_commits(T) && spec_q_ == nullptr && seg_chain_wanted(T) && tail_snap_ != nullptr;
        if (!can) seg_shadow_now_ = false;   // (a window the shadow cannot probe runs plain; the shadow stays due for the next one)
        else if (!seg_probe_shadow(T, tokens, pos0, pool, user, err)) return false;
    }
    const Clock::time_point t0 = Clock::now();
    if (g_verify_host_sync == 1) (void) cudaDeviceSynchronize();
    else if (g_verify_host_sync == 2) host_stage_probe(cs_, 0);
    if (!pre && !staged_) stage_inputs(T, tokens, pos0);
    staged_ = false;
    const bool do_ple = ss.ple.ready() && ple_stage() && (cvis == nullptr || cvis->ple);
    uint32_t ple_rows[kVerifyMaxT * PLE_N_HEADS];
    if (do_ple) {
        int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, ple_rows + t * PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
            ss.ple.table->prefetch_rows(ple_rows + t * PLE_N_HEADS);
        }
    }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    std::optional<HostGraphLaunch> launch_o;   // (not set when the previous stage launched this window already)
#endif
    // THE PER-WINDOW PASS CHOICE: a window launches as a chain when a threshold is armed (seg_chain_wanted) and nothing else owns the launch (not
    // a prelaunched window, not a cyclic visit, no next stage).  seg_cut_step[j] is the schedule index of pass j's core exit, seg_coda0 the first
    // coda step; seg_cut counts the decisions taken.  Every other window runs the single graph, which runs every pass.
    const int seg_np = strata::kernels::loop_adapter().num_passes;
    bool chain_w =!pre && cvis == nullptr && next_ == nullptr && seg_chain_wanted(T);
    // Loop Detection: the detector has not fired, so this window is the plain one
    const bool plain_w = loop_detector_mode() && seg_stop_cut_ == 0 && !pre && cvis == nullptr && next_ == nullptr && T >= 1 && T <= 8 &&
                         plain_[ar_off_ ? 1 : 0][T] != nullptr;
    if (strata::kernels::loop_detector_shared() && strata::kernels::loop_adapter().loaded()) {
        if (plain_w) full_pos_ = -1;
        else {
            if (!(full_pos_ >= 0 && pos0 > full_pos_ && pos0 - full_pos_ <= kVerifyMaxT)) {
                const size_t bytes = ((size_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                      (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1)) * sizeof(float);
                for (const strata::kernels::LoopStep& stp : sched_) {
                    if (stp.pass == 0 || is_qsa_layer(g, stp.layer)) continue;
                    for (const strata::kernels::LoopStep& b : plain_sched_)
                        if (b.layer == stp.layer &&
                            cudaMemcpyAsync(ss.gdn_state + (size_t) (stp.gdn_slot - ss.gdn_ord0) * (bytes / sizeof(float)),
                                            ss.gdn_state + (size_t) (b.gdn_slot - ss.gdn_ord0) * (bytes / sizeof(float)), bytes,
                                            cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
                            err = "verify: the loop's state copy failed";
                            return false;
                        }
                }
            }
            full_pos_ = pos0;
        }
    }
    std::vector<size_t> seg_cut_step;
    size_t seg_coda0 = 0;
    int seg_cut = 0;
    if (chain_w) {
        for (size_t i = 0; i < sched_.size(); ++i)
            if (sched_[i].save_mprev_after) seg_cut_step.push_back(i);
        if ((int) seg_cut_step.size() == strata::kernels::loop_adapter().num_passes && seg_cut_step.back() + 1 < sched_.size())
            seg_coda0 = seg_cut_step.back() + 1;
        else
            chain_w = false;   // (the schedule is not the one the chain was cut from: the single graph)
    }
    if (!pre) {
        if (trace_h_ != nullptr) std::memset(trace_h_, 0, trace_n_ * 8);   // #649: this window's breadcrumbs only
        std::atomic_thread_fence(std::memory_order_seq_cst);
        trace_ev("WINDOW", -1, -1, pos0 * 16 + T);
        ms_host += ms_since(t0);
        VDBG("staged; launching\n");
        if (h_bal_ != nullptr) std::memset(h_bal_, 0, (size_t) bal_p_.size() * 4 * 8);   // this window's stamps only
        if (ar_on() && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
        // 0.1.43: with the all-resident graph the host serves no layer, so nothing can hold a layer back: every copy first
        if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) && ar_on() &&
            !adapt_gate_wait((int32_t) g.n_layers, err)) return false;
        for (auto& d : g_qdh_decs) d->set_fired(loop_detector_mode() && seg_det_loop_, cs_);   // QDH share_conf: the detector's verdict
        la_learn_before_launch(T);   // STRATA_LA_LEARN: the last batch's weights are done before this window reads them
        // THE PER-WINDOW PASS CHOICE: when this window is a shadow or stops early (seg_plan_window) it launches as a chain (the first pass graph now,
        // the rest at each cut below, back to back: the plan is known).  A shadow window's probes (stop paths) already ran at the start of this run().
        // The tails at the window's start are saved first (queued before the first graph): seg_fail rewinds to them if this window cannot finish.
        if (chain_w && !seg_save_tails(err)) return false;
        if (chain_w) {
            for (auto& k : seg_ev_used_)
                for (int j = 0; j < kSegMax; ++j) k[j] = false;
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
        // A blocking instrumented launch cannot also serve the graph's CPU doorbells.
        static const bool threaded_launch = [] {
            const char* value = std::getenv("STRATA_VERIFY_ASYNC_LAUNCH");
            return value != nullptr && value[0] == '1';
        }();
        // (a chain's graphs are launched on this thread, one after the other on the window's stream: no helper thread launches the first)
        if (!chain_w)
            launch_o.emplace(plain_w ? plain_[ar_off_ ? 1 : 0][T] : (ar_off_ ? exec_nr_[T] : exec_[T]), cs_, device_, threaded_launch,
                             [this] { (void) release_gpu_waits(5000); });
        if (chain_w && seg_ev_[1][0][0] != nullptr) cudaEventRecord(seg_ev_[1][0][0], cs_);   // (the first pass graph's time: the chain's total)
        const cudaError_t le = chain_w ? cudaGraphLaunch(seg_p_[ar_off_ ? 1 : 0][T][0], cs_) : launch_o->status();
#else
        if (chain_w && seg_ev_[1][0][0] != nullptr) cudaEventRecord(seg_ev_[1][0][0], cs_);
        const cudaError_t le = cudaGraphLaunch(chain_w ? seg_p_[ar_off_ ? 1 : 0][T][0] : plain_w ? plain_[ar_off_ ? 1 : 0][T] :
                                                   (ar_off_ ? exec_nr_[T] : exec_[T]), cs_);
#endif
        if (chain_w && le == cudaSuccess && seg_ev_[1][0][1] != nullptr && seg_ev_[1][0][0] != nullptr) {
            cudaEventRecord(seg_ev_[1][0][1], cs_);
            seg_ev_from_[1][0] = seg_ev_[1][0][0];   // (the first graph's interval starts at the window's start event; each later graph's at the one before it)
            seg_ev_last_ = seg_ev_[1][0][1];
            seg_ev_used_[1][0] = true;
        }
        trace_ev("LAUNCHED", -1, -1, (int64_t) le);
        if (le != cudaSuccess) { err = std::string("verify: launch: ") + cudaGetErrorString(le); return false; }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
        if (launch_o) (void) launch_o->query();
        else (void) cudaStreamQuery(cs_);
#else
        (void) cudaStreamQuery(cs_);
#endif
        VDBG("launched\n");
        // STRATA_LA_LEARN: this window's batch, on the side stream.  A chain window launches it below, after its last graph (the batch's start
        // event must follow every graph the window runs, and only a window that ran every pass has all its visits' rows fresh)
        if (!chain_w && (plain_w || !strata::kernels::loop_detector_shared() || !strata::kernels::loop_adapter().loaded()) && !la_learn_after_launch(T, err)) return false;
    }
    // The overlapped split: the next stage's window is staged and launched on a helper thread while this thread
    // serves this stage's layers; its graph waits on the GPU for this stage's hand-off flag.  The guard joins the
    // helper on every return, and on an early return (an error after the launch) releases the next stage's GPU
    // waits so no spin kernel outlives the window (#267).
    struct NextLaunch {
        Verifier* next = nullptr;
        std::thread th;
        bool ok = true;
        bool handed = false;
        std::string err;
        bool join(std::string& e) {
            if (th.joinable()) th.join();
            if (!ok) e = err;
            return ok;
        }
        ~NextLaunch() {
            if (th.joinable()) th.join();
            if (next != nullptr && !handed) (void) next->release_gpu_waits(5000);
        }
    } nl;
    if (chain) {
        nl.next = next_;
        nl.th = strata::core::spawn_in_engine(strata::core::t_engine, [&nl, T, tokens, pos0] { nl.ok = nl.next->prelaunch(T, tokens, pos0, nl.err); });
    }
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
    const std::vector<LoopStep>& run_plan = cvis != nullptr ? cvis->steps : plain_w ? plain_sched_ : sched_;
    const int64_t steps = (int64_t) run_plan.size() * G;
    const bool test_stall = g_test_stall > 0 && windows + 1 == g_test_stall;   // #267 test hook (off: false)
    // THE DOORBELL COUNTER AFTER A STOP.  m_seq_ is INCREMENTED by each step's ring (doorbell_publish_res: *seq = *seq + 1; only the HIP A/B
    // STRATA_DOORBELL_STORE stores the step number), while this loop waits for the step's absolute number k + 1.  A window that stops after pass j
    // never rings the steps it skips, so its coda's first ring leaves seq (skipped steps) short of k + 1: the host would spin on a ring that cannot
    // come (20 s, then "timed out at layer").  The flags (flag, flag A, flag B) are absolute numbers baked into the graph's waits and stay
    // absolute; only the wait on seq is lowered by the number of steps skipped (seq_skip, set at the stop).  The first version of the stop path
    // missed this and hung every probe.
    int64_t seq_skip = 0;
#if defined(STRATA_USE_HIP)
    const bool seq_counts = !g_doorbell_store;
#else
    const bool seq_counts = true;
#endif
    if (ar_on() && !test_stall) {
        if (do_ple) {
            const Clock::time_point tp = Clock::now();
            engram_window(tokens, T, ss.ple_prev);
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
                (void) release_gpu_waits(5000);   // the graph is launched and spins on *flag: let it finish, or nothing ever will
                return false;
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            _mm_sfence();
            *flag = 1;
            ms_host += ms_since(tp);
        } else {
            *flag = 1;
        }
        // the zero-doorbell graph rings nothing: the chain's decisions are the only host steps (each cut waits for its word and launches on)
        while (chain_w && seg_cut < seg_np - 1) {
            bool stop = false;
            if (!seg_decide(T, seg_cut, stop, err)) { (void) release_gpu_waits(5000); return false; }
            ++seg_cut;
            if (stop) { seg_passes_run_ = seg_cut; break; }
        }
        if (chain_w && seg_passes_run_ == 0) seg_passes_run_ = seg_np;
    } else
    for (int64_t k = 0; k < steps; ++k) {
        const int64_t l = run_plan[(size_t) (k / G)].layer;
        const int grp = (int) (k % G);
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        auto last_flush = a;
        uint32_t spins = 0;
        progress_at("verify window: waiting for the GPU to reach layer", l);
        const uint32_t want_seq = (uint32_t) ((int64_t) want - seq_skip);   // (the ring this step makes: its number less the steps a stop skipped)
        while (*seq < want_seq) {
            _mm_pause();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(2000)) {
                last_flush = now;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
                const cudaError_t q = launch_o ? launch_o->query() : cudaStreamQuery(cs_);
#else
                const cudaError_t q = cudaStreamQuery(cs_);
#endif
                if (q != cudaErrorNotReady && *seq < want_seq) {
                    trace_ev("NEVER-RANG", k, l, (int64_t) q);
                    trace_dump(stderr);
                    err = "verify: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return false;
                }
            }
#if defined(STRATA_USE_HIP)
            // upstream 53f59c064 (#5718): on RDNA4 under Linux memory pressure a layer can take past 20 s
            static const int wait_s = [] {
                const char* e = std::getenv("STRATA_VERIFY_TIMEOUT_S");
                const int s = e != nullptr && *e != '\0' ? std::atoi(e) : 30;
                return s > 0 ? s : 30;
            }();
#else
            constexpr int wait_s = 20;
#endif
            if (now - a > std::chrono::seconds(wait_s)) {
                if (chain_w || seg_probing_) {   // the pass choice's own window: seg_fail names the wait in its one line, switches the pass choice off,
                                                 // releases and drains the GPU, rewinds the tails, and runs the window again plain (a probe returns)
                    const std::string where = "the doorbell of layer " + std::to_string((long long) l) + " (step " + std::to_string((long long) k) +
                                              " of " + std::to_string((long long) steps) + ", seq " + std::to_string((unsigned) *seq) + ", waited for " +
                                              std::to_string((unsigned) want_seq) + ", seq_skip " + std::to_string((long long) seq_skip) + ", flag " +
                                              std::to_string((unsigned) *flag) + ", flag A " +
                                              std::to_string((unsigned) *(volatile uint32_t*) h_flagA_) + ")";
                    return seg_fail(T, where, tokens, pos0, pool, user, out, err);
                }
                // #267: the caller ends the engine; no spin kernel may outlive it
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
                trace_ev("TIMEOUT", k, l, (int64_t) (launch_o ? launch_o->query() : cudaStreamQuery(cs_)));
#else
                trace_ev("TIMEOUT", k, l, (int64_t) cudaStreamQuery(cs_));
#endif
                if (g_trace) {
                    diag(stderr);   // the words and the breadcrumbs before the release ...
                    const bool drained = release_gpu_waits(5000);
                    trace_dump(stderr);   // ... and after it: did the GPU move once its waits were raised?
                    err = "verify: timed out at layer " + std::to_string(l) + released_note(drained);
                    return false;
                }
                err = "verify: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return false;
            }
        }
        const Clock::time_point b = Clock::now();
        if (g_trace) trace_ev("RANG", k, l, (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
        VDBG("layer %lld rang\n", (long long) l);
        if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) && l >= 0 &&
            (size_t) l < adapt_gate_->has.size() && adapt_gate_->has[(size_t) l] != 0 &&
            !adapt_gate_wait((int32_t) l, err)) return false;
        cur_layer_ = want - 1;
        set_plan_slot(grp);
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        progress_at("verify window: the CPU experts of layer", l);
        if (remote_opt_) remote_opt_->begin(h_w_ + (size_t) tb * ss.k, tb, n);
        strata::core::expert_dispatch_set_weights(h_w_ + (size_t) tb * ss.k);   // STRATA_TAIL_WEIGHT reads the slice's router weights
        strata::core::expert_dispatch_set_standin(h_cand_ != nullptr ? h_cand_ + (size_t) tb * ss.k : nullptr);   // STRATA_CAPTURE (null: off)
        if (rs_n_ > 0) strata::core::expert_dispatch_set_scores(h_rs_ids_ + (size_t) tb * rs_n_, h_rs_lg_ + (size_t) tb * rs_n_);   // STRATA_ROUTER_TRACE_SCORES
        if (aw_M_ > 0) attnw_dispatch(l, tb, n);   // STRATA_ATTNW_DECODE: this layer's rows' window (off: nothing)
        strata::core::expert_dispatch_set_counting(loop_counts_step(run_plan[(size_t) (k / G)].pass));
        // --loop-adapter later passes: whether this step's pool made a CPU job (STRATA_DECODE_STAGE_TIMERS; host counter, no device sync)
        const bool lp_host_k = run_plan[(size_t) (k / G)].pass > 0;   // (a later pass exists only with the loop adapter)
        if (lp_host_k) sink_.cpu_jobs = 0;
        // E14: the visit whose D rows a latent CPU share waits for (the same index the D stage's doorbell counts; the pool runs on this thread)
        strata::core::latent_visit_current() = (int64_t) (k / G);
        qdh_host_hop(l, tb, n, (int) run_plan[(size_t) (k / G)].pass);   // QDH pool rows: the donor picks' host compute, before the doorbell is released (no-op unless a pool row)
        if (pool != nullptr)
            pool(user, h_x_ + (size_t) tb * g.n_embd, h_ids_ + (size_t) tb * ss.k, n, ss.k,
                 h_ymiss_ + (size_t) tb * ss.k * g.n_embd, l);
        if (rs_n_ > 0) strata::core::expert_dispatch_set_scores(nullptr, nullptr);   // STRATA_ROUTER_TRACE_SCORES: cleared after the call
        if (aw_M_ > 0) strata::core::expert_dispatch_set_attnw(nullptr, nullptr, 0);   // STRATA_ATTNW_DECODE: cleared after the call
        if (lp_host_k && sink_.cpu_jobs > 0) ++lp_host_jobs_;
        strata::core::expert_dispatch_set_standin(nullptr);
        strata::core::expert_dispatch_set_weights(nullptr);
        strata::core::expert_dispatch_set_counting(true);
        if (remote_opt_) remote_opt_->end();
        VDBG("layer %lld served\n", (long long) l);
        if (g_trace) trace_ev(*(volatile uint32_t*) h_flagA_ == want ? "SERVED" : "SERVED-NO-PLAN-YET", k, l,
                              (int64_t) ms_since(b));   // aux: ms the CPU experts took
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        if (h_bal_ != nullptr) {   // set_pcie_balance: the step's plan, its CPU and its PCIe experts
            const size_t bi = (size_t) ((k / G) * 2 + grp);
            bal_ok_[bi] = *(volatile uint32_t*) h_flagA_ == want;
            bal_nc_[bi] = bal_ok_[bi] ? sink_.cpu_jobs : 0;
            bal_np_[bi] = bal_ok_[bi] ? sink_.counts[2] : 0;
            sink_.cpu_jobs = 0;
        }
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag_b_ordered(want);   // behind any copy still queued from an earlier layer
        }
        // Layer 1's pre(1, 0) copies h_ple_ -> ple_ after Layer 0's wait_flag_ge(m_flag_, 1).
        // By collecting PLE here at k == 0 (after publishing flagA/flagB for Layer 0 so the GPU can run
        // Layer 0's VRAM experts, and before raising *flag = 1), the NVMe PLE reads overlap with both
        // MtpDrafter::draft and Layer 0's attention + router + expert execution!
        if (k == 0 && do_ple) {
            const Clock::time_point tp = Clock::now();
            engram_window(tokens, T, ss.ple_prev);
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
                (void) release_gpu_waits(5000);   // layer 0's flags are up, *flag is not: the launched graph would spin forever
                return false;
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            _mm_sfence();
            ms_host += ms_since(tp);
        }
        if (!(test_stall && k + 1 == steps)) *flag = want;
        if (h_bal_ != nullptr) bal_p_[(size_t) ((k / G) * 2 + grp)] = ms_since(b);
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
        // THE PER-WINDOW PASS CHOICE: this step ended a pass (its core exit).  The plan was made at launch (seg_plan_window): the host
        // launches the next pass graph or the fin graph.  A stop jumps the loop to the coda: the steps of the passes not run ring nothing, and the
        // flags and tickets are "at least" words, so the coda's higher numbers release it.
        if (chain_w && seg_cut < seg_np - 1 && (size_t) (k / G) == seg_cut_step[(size_t) seg_cut]) {
            bool stop = false;
            if (!seg_decide(T, seg_cut, stop, err)) { (void) release_gpu_waits(5000); return false; }
            ++seg_cut;
            if (stop) {
                seg_passes_run_ = seg_cut;
                seg_cut = seg_np;
                // The state of the skipped range, so the window ends consistent:
                //  - the later-pass device plan (dpl) makes a step wait for the PREVIOUS step's CPU flag (m_flag_ >= (sidx - 1) * G + grp + 1)
                //    to keep the doorbell from overwriting the group's ids before the host read them.  The coda's first step would wait for
                //    a skipped step's flag, which nobody raises: raise it to the last skipped step's value (an "at least" word, raised only;
                //    no recorded step of this window waits for less than that, and the steps it could release are not in the fin graph).
                //  - the PCIe balance's per-step host arrays (bal_ok_) of the skipped steps are cleared: their device stamps are zero (the
                //    launch wrote zeros and the fin graph never ran those steps), the sampler skips them, and a stale ok flag from an
                //    earlier window must not pair a zero stamp with old host numbers.
                //  - no flag A/B, ticket or doorbell of a skipped step is waited for by anything that runs: every wait of the fin graph is
                //    for its own (higher) number, which the host raises when it serves the coda.
                if (seq_counts) seq_skip = ((int64_t) seg_coda0 - (int64_t) (k / G) - 1) * G;   // the steps between this cut and the coda ring nothing
                const uint32_t upto = (uint32_t) ((int64_t) seg_coda0 * G);
                if (*flag < upto) {
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    _mm_sfence();
                    *flag = upto;
                }
                if (h_bal_ != nullptr)
                    for (size_t st = (size_t) (k / G) + 1; st < seg_coda0 && st * 2 + 1 < bal_ok_.size(); ++st) bal_ok_[st * 2] = bal_ok_[st * 2 + 1] = 0;
                k = (int64_t) seg_coda0 * G - 1;
            }
        }
    }
    if (chain_w && seg_passes_run_ == 0) seg_passes_run_ = seg_np;
    if (chain_w) {   // STRATA_LA_LEARN with the pass choice: the batch of a window that ran every pass; a stopped window trains nothing
        if (seg_passes_run_ >= seg_np) {
            if (!la_learn_after_launch(T, err)) return false;
        } else if (T >= 0 && T < 9 && la_win_[T]) {
            strata::kernels::la_learn_stopped_window();
        }
    }
    // (#646 staged the next stage's inputs here; 0.1.39b keeps the layer split's order: each stage stages its own)
    if (chain) {
        // The overlapped split: no host sync between the stages.  The next stage's GPU starts on this stage's flag;
        // this thread goes straight to serving the next stage's layers, and syncs this stage once the chain is done.
        if (!nl.join(err)) return false;
        nl.handed = true;
        ++windows;
        const bool ok = next_->run(T, tokens, pos0, pool, next_user_, out, err);
        const OnDevice back(device_);
        const cudaError_t se = cudaStreamSynchronize(cs_);
        if (copy_used_) {
            cudaStreamSynchronize(copy_);
            copy_used_ = false;
        }
        if (!ok) return false;
        if (se != cudaSuccess) { err = std::string("verify: ") + cudaGetErrorString(se); return false; }
        if (handoff_failed(err)) return false;   // a middle stage of three or more: its own hand-in
        if (ar_on() && h_plan_err_ != nullptr && *(volatile uint32_t*) h_plan_err_ != 0) {   // #871, as below
            *(volatile uint32_t*) h_plan_err_ = 0;
            err = "verify: the all-resident plan met an expert that is not in VRAM (the residency table changed during the window)";
            return false;
        }
        commit_pending_ = false;
        if (prof_on_ && G == 1) collect_profile();
        return true;
    }
    progress_at("verify window: waiting for the GPU to finish the window (flags A/B/M raised)", (int64_t) T);
    // #267: a window the GPU never finishes (a spin kernel that never sees its flag) holds the host here; the stall
    // watchdog then releases every verifier's GPU waits (release_live_verifiers) before it ends the engine, so no
    // spin kernel outlives the process - the case that left Windows GPUs "lost" until a power cycle.  The wait
    // itself stays a blocking sync: a cudaStreamQuery poll here cost IQ3_S ~3% decode (a core calling the driver
    // beside the expert workers).
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    const cudaError_t launch_result = launch_o ? launch_o->finish() : cudaSuccess;
    if (launch_result != cudaSuccess) {
        err = std::string("verify: launch: ") + cudaGetErrorString(launch_result);
        return false;
    }
#endif
    trace_ev("SYNC", -1, -1, 0);
    // The pass choice's own windows (a chain, a probe) end on a BOUNDED wait: a device wait that nobody raises (a spin in a pass or fin graph) would
    // otherwise hold the host in cudaStreamSynchronize for ever, with no message and no CUDA error (the symptom of the first hang).
    if (plain_w) seg_passes_run_ = 1;
    const bool seg_own = chain_w || seg_probing_;
    const cudaError_t se = seg_own ? seg_sync_bounded(cs_) : cudaStreamSynchronize(cs_);
    trace_ev("SYNCED", -1, -1, (int64_t) se);
    if (seg_own && se == cudaErrorNotReady)
        return seg_fail(T, "the window's last work (the GPU never finished it: a wait nobody raised)", tokens, pos0, pool, user, out, err);
    if (se != cudaSuccess) { err = std::string("verify: ") + cudaGetErrorString(se); return false; }
    rt_last_ok_ = !seg_own || loop_detector_mode();   // (detector mode: no probes, and every layer copies in the chain's graphs)
    //   // --state-gate: a pass-choice window's copies come from several graphs: not read
    if (stage_timing_on()) stage_harvest(T * 2 + (ar_off_ ? 1 : 0));   // after the window's own sync: no new one
    if (handoff_failed(err)) return false;   // a stale hand-off: nothing of this window is used
    if (ar_on() && h_plan_err_ != nullptr && *(volatile uint32_t*) h_plan_err_ != 0) {   // #871: refresh_ar saw the table whole
        *(volatile uint32_t*) h_plan_err_ = 0;
        err = "verify: the all-resident plan met an expert that is not in VRAM (the residency table changed during the window)";
        return false;
    }
    commit_pending_ = false;
    progress_at("verify window: waiting for the expert copies", (int64_t) T);
    if (copy_used_) {
        // no host function of this window may raise flag B in the next one (bounded for the pass choice's own windows, as above)
        const cudaError_t ce = seg_own ? seg_sync_bounded(copy_) : cudaStreamSynchronize(copy_);
        if (seg_own && ce == cudaErrorNotReady)
            return seg_fail(T, "the expert copies (the copy stream never finished: a flag B nobody raised)", tokens, pos0, pool, user, out, err);
        copy_used_ = false;
    }
    if (h_bal_ != nullptr && !all_resident_ && !bal_paused_) pcie_balance_window(steps, G);
    if (prof_on_ && G == 1) collect_profile();   // the window's GPU stage stamps
    // ---- a sampled or penalized request: the head's sampling again, host-side so its parameters are this call's
    // own (a captured kernel would replay the same draws forever).  Row t's draw is Philox(seed, pos0 + t): tied to
    // the POSITION it samples, not to how the text was cut into windows, so a seed replays the same text whatever
    // the drafts were. Exact: a rejected row's draw is discarded, and no kept decision depends on a reused draw.
    if (cvis != nullptr && !cvis->head) {   // a cyclic visit before the last: the next hop reads its hand-off
        if (cvis->owner_first) ++windows;
        Verifier* nv = (*cyc_hops_)[(size_t) hop + 1].ver;
        nv->cyc_hop_ = hop + 1;
        nv->cyc_entered_ = true;
        if (!nv->run(T, tokens, pos0, pool, user, out, err)) return false;
        return true;
    }
    if (cvis == nullptr && le_ < g.n_layers) {   // a layer split's earlier stage: the hand-off is written (synced above)
        ++windows;
        return next_ == nullptr || next_->run(T, tokens, pos0, pool, next_user_, out, err);
    }
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    if (head_sampling_ && (sampled || hist_d_ != nullptr || sampling_.logit_bias != nullptr || pos_bias_on_)) {
        SamplerParams sp = sampling_;
        if (pos_bias_on_) { sp.pos_bias_tok = pos_bias_tok_d_; sp.pos_bias_val = pos_bias_val_d_; }
        sp.counter = (uint64_t) pos0;
        // STRATA_SPEC_PROB: the drafter's q lists for this window, judged by rejection sampling (spec_prob.hpp)
        bool judged = false;
        if (sampled && spec_q_ != nullptr && spec_nq_ > 0 && T > 1 && T <= kVerifyMaxT) {
            if (d_spec_ == nullptr &&
                cudaMalloc((void**) &d_spec_, (size_t) kVerifyMaxT * (1 + strata::core::kSpecQStride) * sizeof(int32_t)) !=
                    cudaSuccess) {
                (void) cudaGetLastError();
                d_spec_ = nullptr;
            }
            if (d_spec_ != nullptr) {
                const int nq = std::min(spec_nq_, T - 1);
                int32_t* d_q = d_spec_ + kVerifyMaxT;
                if (cudaMemcpyAsync(d_spec_, tokens + 1, (size_t) (T - 1) * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) ==
                        cudaSuccess &&
                    cudaMemcpyAsync(d_q, spec_q_, (size_t) nq * strata::core::kSpecQStride * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, cs_) == cudaSuccess)
                    judged = sample_tokens_spec(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, d_spec_, d_q, nq,
                                                m_out_, cs_);
            }
        }
        spec_q_ = nullptr;
        spec_nq_ = 0;
        if (judged) ++spec_windows;
        else sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
        const cudaError_t sse = seg_own ? seg_sync_bounded(cs_) : cudaStreamSynchronize(cs_);   // m_out_ is the mapped h_out_: synced, it is readable
        if (seg_own && sse == cudaErrorNotReady)
            return seg_fail(T, "the head sampling (the sampler never finished)", tokens, pos0, pool, user, out, err);
        if (sse != cudaSuccess) {
            err = "verify: the head sampling failed";
            return false;
        }
    }
    for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    if (!seg_probing_) stopp_window(T, tokens, out);   // STRATA_LOOP_STOPP (no-op when off; a probe is no emitted window)
    // A shadow window's samples: what each probed stop emitted against what this full window emitted.  A window emits row 0, and each next row
    // while the draft that row was run on was confirmed by the row before it (tokens[t] == the previous row's pick); a stop CHANGES the window
    // when its emitted tokens differ from the full window's in number or value.  (Rows past the first unconfirmed draft are never emitted,
    // so they must not count against a stop.)
    if (seg_probes_ran_ && !seg_probing_ && seg_passes_run_ >= seg_np) {
        auto emitted = [&](const int32_t* o) {
            int last = T - 1;
            for (int t = 1; t < T; ++t)
                if (tokens[t] != o[t - 1]) { last = t - 1; break; }
            return last + 1;
        };
        const int ne = emitted(out);
        for (int j = 0; j + 1 < seg_np && j < kSegMax; ++j) {
            if (!seg_probe_have_[j]) continue;
            bool same = emitted(seg_probe_tok_[j]) == ne;
            for (int t = 0; same && t < ne; ++t) same = seg_probe_tok_[j][t] == out[t];
            seg_probe_agree_[j] = same ? 1 : 0;
            // the validated quantity: ROW 0 alone (the token the window emits first, which every stop emits too).  The all-rows number above is
            // kept for the log; a later row can differ after a row 0 that agrees, and that is not what the stop is validated on
            seg_probe_agree0_[j] = seg_probe_tok_[j][0] == out[0] ? 1 : 0;
        }
    }
    if (!seg_probing_) qdh_gate_window(T, tokens, out);   // QDH demand gate (no-op unless a row is gated): the window has synced
    loop_skip_window();             // STRATA_LOOP_SKIP=measure (no-op when off): the window has synced
    own_learn_window();             // the own learner (no-op when off): this window's error and step bounds, then the next window's values
    note_nonfinite(T, nullptr);
    if (dtr_ != nullptr) draft_trace_write(T, tokens, pos0, out);   // STRATA_DRAFT_TRACE (measurement)
    if (static const bool dbg = std::getenv("STRATA_DBG_NAN") != nullptr; dbg) {   // debug: the first non-finite head
        static bool reported = false;
        if (!reported) {
            std::vector<float> h((size_t) T * (size_t) n_vocab_);
            cudaMemcpy(h.data(), head_logits_, h.size() * 4, cudaMemcpyDeviceToHost);
            for (int t = 0; t < T && !reported; ++t) {
                int64_t bad = 0;
                for (int64_t v = 0; v < n_vocab_; ++v) bad += !std::isfinite(h[(size_t) t * n_vocab_ + v]);
                if (bad) {
                    reported = true;
                    std::fprintf(stderr, "strata dbg: verify window at position %lld, row %d: %lld of %lld logits non-finite "
                                         "(token out %d)\n", (long long) pos0, t, (long long) bad, (long long) n_vocab_, out[t]);
                }
            }
        }
    }
    VDBG("window done\n");
    if (!seg_probing_) ++windows;
    progress_at("decode");
    progress_beat();
    return true;
}

// set_pcie_balance: each stamped step's times into the model's fits (PcieModel::sample), solved once a window.
void Verifier::pcie_balance_window(int64_t steps, int G) {
    const volatile unsigned long long* st = h_bal_;
    PcieModel& M = *bal_;
    for (int64_t k = 0; k < steps; ++k) {
        const size_t i = (size_t) ((k / G) * 2 + k % G);
        if (!bal_ok_[i]) continue;
        const unsigned long long ta = st[4 * i], tb = st[4 * i + 1], tw = st[4 * i + 2];
        if (ta == 0 || tb < ta || tw < tb || tw - ta > 1000000000ull) continue;   // not stamped in this window
        M.sample(bal_nc_[i], bal_np_[i], bal_p_[i], (double) (tw - ta) * 1e-6);
    }
    M.solve();
}

void Verifier::set_plan_slot(int grp) {
    const int64_t cap = sink_.cap;
    int32_t* base = h_plan_ + (size_t) grp * (size_t) plan_i32_;
    const int64_t i32 = 4 + (cap + 1) + cap + cap;
    const int64_t ptr_off = (i32 + 1) & ~1ll;
    sink_.counts = base;
    sink_.start = base + 4;
    sink_.dst = sink_.start + cap + 1;
    sink_.tok = sink_.dst + cap;
    sink_.ptr = (unsigned long long*) (base + ptr_off);
    sink_.ptr2 = sink_.ptr + cap;
    sink_.start2 = base + ptr_off + 4 * cap;
    const int G = last_batch_ ? 1 : (groups_[last_t_] > 0 ? groups_[last_t_] : 1);
    const int64_t per = G == 2 ? kStagingBlobs / 2 : kStagingBlobs;
    sink_.staging = staging_ != nullptr ? (unsigned long long) (staging_ + (size_t) (grp * per) * strata::kernels::cpu::expert_layout().max_blob) : 0ull;
    sink_.staging_cap = staging_ != nullptr ? per : 0;
}

// Flag B only rises: a host function of an earlier layer may run after a later layer already raised it directly.
void Verifier::raise_flag(uint32_t* flag, uint32_t value) { strata::core::flag_raise_max(flag, value); }

// Flag B for layer `want - 1`, behind every copy queued on the copy stream (PR #5096, @AlanJager).  The counter only
// rises and the graph waits for "flag B >= layer + 1", so raising it on the spot for a layer with nothing to copy
// releases an earlier layer (or the other token group of a split window) whose uploads are still in flight.
void Verifier::raise_flag_b_ordered(uint32_t want) {
    FlagSet& fs = flag_sets_[(want - 1) % (sizeof flag_sets_ / sizeof flag_sets_[0])];
    const cudaError_t e = strata::core::raise_flag_b_ordered(copy_used_, copy_, &fs, h_flagB_, want);
    if (e != cudaSuccess) {
        // The flag was not raised: the consumers must not be released to staging that is still being written.
        std::fprintf(stderr, "strata DMA: ordered flag B completion failed: %s\n", cudaGetErrorString(e));
        std::fflush(stderr);
        release_gpu_waits(5000);
        std::abort();
    }
}

// Plan v0.3 P6: the PCIe share by DMA.  The copy engine moves the blobs while the CPU computes its own share and the
// GPU its VRAM experts; a host function raises flag B when they have landed (the graph waits for it before the PCIe
// groups).  Staging is split between the two token groups of a split window.
void Verifier::fetch_dma(void* ctx, const uint8_t* const* src, int n, size_t bytes) {
    Verifier* v = (Verifier*) ctx;
    const uint32_t want = v->cur_layer_ + 1;
    if (n <= 0) { v->raise_flag_b_ordered(want); return; }   // an empty plan stays behind the copies already queued
    v->copy_used_ = true;
    uint8_t* stage = (uint8_t*) v->sink_.staging;                  // this group's half in a split window
    if (stage == nullptr) {   // staging is not taken only when every expert is in VRAM (VerifyHits::all_in_vram): a copy now would be a wrong plan
        std::fprintf(stderr, "strata DMA: an expert copy with no PCIe staging (every expert was taken to be in VRAM)\n");
        std::fflush(stderr);
        std::abort();
    }
    // STRATA_DMA_BATCH (midhatn's #807, F12): the group's independent uploads as one cudaMemcpyBatchAsync.  Mode 0 is
    // the loop the engine always ran, errors unchecked (it never stops the engine).  A batch mode whose uploads
    // cannot be submitted stops the engine: flag B must not release the consumers to expert weights that were never
    // copied.
    const int batch_mode = strata::core::dma_batch_mode();
    if (batch_mode == 0) {
        for (int i = 0; i < n; ++i) strata::core::h2d_split(stage + (size_t) i * bytes, src[i], bytes, v->copy_);
    } else {
        const auto copied = strata::core::copy_expert_blobs(stage, src, n, bytes, v->copy_, batch_mode);
        if (copied != cudaSuccess) {
            std::fprintf(stderr, "strata DMA: expert upload failed: %s\n", cudaGetErrorString(copied));
            std::fflush(stderr);
            v->release_gpu_waits(5000);
            std::abort();
        }
    }
    v->raise_flag_b_ordered(want);   // copy_used_ is set: the host function runs after this group's uploads
}

void Verifier::publish_plan(void* ctx) {
    Verifier* v = (Verifier*) ctx;
    _mm_sfence();
    *(volatile uint32_t*) v->h_flagA_ = v->cur_layer_ + 1;
}

bool Verifier::window_logprobs(const int32_t* targets, int T, int64_t pos0, int32_t extra_id, std::FILE* out,
                               std::string& err) {
    if (next_ != nullptr) return next_->window_logprobs(targets, T, pos0, extra_id, out, err);
    const OnDevice on_device(device_);
#if defined(STRATA_GPU_METAL)
    // the head logits are the Metal window's (window_copy_logits, row by row)
    if (n_vocab_ <= 0 || T <= 0 || targets == nullptr || out == nullptr) {
        err = "window_logprobs: no head logits for this window";
        return false;
    }
    std::vector<float> h((size_t) T * (size_t) n_vocab_);
    for (int t = 0; t < T; ++t)
        if (!strata::metal_engine::window_copy_logits(metal_, t, h.data() + (size_t) t * (size_t) n_vocab_)) {
            err = "window_logprobs: the head logits copy failed";
            return false;
        }
#else
    if (head_logits_ == nullptr || n_vocab_ <= 0 || T <= 0 || targets == nullptr || out == nullptr) {
        err = "window_logprobs: no head logits for this window";
        return false;
    }
    // run() synchronized cs_ before returning, so the head of this window is complete
    std::vector<float> h((size_t) T * (size_t) n_vocab_);
    if (cudaMemcpy(h.data(), head_logits_, h.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "window_logprobs: the head logits copy failed";
        return false;
    }
#endif
    for (int t = 0; t < T; ++t) {
        const float* row = h.data() + (size_t) t * (size_t) n_vocab_;
        const int32_t tgt = targets[t];
        if (tgt < 0 || (int64_t) tgt >= n_vocab_) continue;
        int64_t top = 0;
        for (int64_t v = 1; v < n_vocab_; ++v)
            if (row[v] > row[top]) top = v;
        const double maxv = row[top];
        const bool has_extra = extra_id >= 0 && (int64_t) extra_id < n_vocab_;
        double sum = 0.0, sum_without = 0.0;   // the second skips extra_id: no cancellation when it holds ~all mass
        for (int64_t v = 0; v < n_vocab_; ++v) {
            const double e = std::exp((double) row[v] - maxv);
            sum += e;
            if (v != (int64_t) extra_id) sum_without += e;
        }
        const double lse = maxv + std::log(sum);
        const double extra = has_extra ? (double) row[extra_id] - lse : NAN;
        const double without = has_extra && tgt != extra_id && sum_without > 0.0
                                   ? (double) row[tgt] - (maxv + std::log(sum_without)) : NAN;
        std::fprintf(out, "%lld\t%d\t%.9f\t%lld\t%.9f\t%d\t%.9f\t%.9f", (long long) (pos0 + t), (int) tgt,
                     (double) row[tgt] - lse, (long long) top, maxv - lse, (int) (top == (int64_t) tgt), extra,
                     without);
        // STRATA_LOGPOS_TOPK=K: the K most likely tokens and their log-probabilities too (`id:logprob`), for a
        // top-k comparison with another engine on the same tokens (docs/UNSLOTH_Q4.md)
        static const int topk = [] {
            const char* v = std::getenv("STRATA_LOGPOS_TOPK");
            return v != nullptr ? std::max(0, std::min(256, std::atoi(v))) : 0;
        }();
        if (topk > 0) {
            std::vector<int32_t> order((size_t) n_vocab_);
            for (int64_t v = 0; v < n_vocab_; ++v) order[(size_t) v] = (int32_t) v;
            std::partial_sort(order.begin(), order.begin() + topk, order.end(),
                              [&](int32_t a, int32_t b) { return row[a] > row[b]; });
            for (int j = 0; j < topk; ++j)
                std::fprintf(out, "\t%d:%.6f", order[(size_t) j], (double) row[order[(size_t) j]] - lse);
        }
        std::fprintf(out, "\n");
    }
    std::fflush(out);
    return true;
}

// STRATA_HARM_IDLE: the exact top-1 of each row of the last window, in memory (window_logprobs' head read and argmax rule, no output).
bool Verifier::window_exact_top1(int T, int32_t* top1, std::string& err) {
    if (next_ != nullptr) return next_->window_exact_top1(T, top1, err);
    const OnDevice on_device(device_);
    if (n_vocab_ <= 0 || T <= 0 || top1 == nullptr) {
        err = "window_exact_top1: no head logits for this window";
        return false;
    }
    std::vector<float> h((size_t) T * (size_t) n_vocab_);
#if defined(STRATA_GPU_METAL)
    for (int t = 0; t < T; ++t)
        if (!strata::metal_engine::window_copy_logits(metal_, t, h.data() + (size_t) t * (size_t) n_vocab_)) {
            err = "window_exact_top1: the head logits copy failed";
            return false;
        }
#else
    if (head_logits_ == nullptr) {
        err = "window_exact_top1: no head logits for this window";
        return false;
    }
    // run() synchronized cs_ before returning, so the head of this window is complete
    if (cudaMemcpy(h.data(), head_logits_, h.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "window_exact_top1: the head logits copy failed";
        return false;
    }
#endif
    for (int t = 0; t < T; ++t)
        top1[t] = (int32_t) strata::core::harm_idle_argmax(h.data() + (size_t) t * (size_t) n_vocab_, n_vocab_);
    return true;
}

// STRATA_HARM_IDLE: a replayed row's flip, counted into the budget test's running arm (the same arrays route_fragile_settle feeds).
void Verifier::route_harm_idle_settle(int arm, bool flipped) {
    RouteResidentCfg& c = route_resident_cfg();
    const int a = arm == 1 ? 1 : 0;
    ++c.ho_rc;
    ++c.auto_rc[a];
    if (flipped) {
        ++c.ho_fl;
        ++c.auto_fl[a];
    }
}

namespace { bool g_commit_async = false; }
void Verifier::set_commit_async(bool on) { g_commit_async = on && std::getenv("STRATA_COMMIT_SYNC") == nullptr; }

// STRATA_ROUTE_BUDGET_AUTO / STRATA_FRAGILE_RECHECK: the learned state across restarts.  standin-tune.txt (beside the expert profile)
// holds "key value" lines: fingerprint (the model's, hex; a file keyed to another model is ignored), budget, step, k, tests, rechecks,
// flips, clean (the learned ceiling b_clean: 0 or missing = none yet).  Written to a temp name and renamed, after each finished test and each k update; read once at serve start (route_tune_open).
namespace {
// SPEC-recheck-gated step H2: the threshold factor k_eff = m x k_safe.  m is the tuned margin; in a running margin test, arm 1 of its windows
// uses the candidate.  The cut selection (route_fragile_first) and the explore band use k_eff.
float route_k_eff(const RouteResidentCfg& c) {
    double m = c.gs.tune.k_mult;
    if (c.auto_kind == tune::KMult && c.auto_testing && c.auto_win_arm == 1) m = c.auto_k_cand;
    return (float) (m * (double) c.fragile_k);
}

// SPEC-recheck-gated (persistence): the gate's state (totals, P_HI, rank table, shifts, calibration, margin deciles) beside the tune file,
// <tune file>.gate, keyed by the same fingerprint.  Written with the tune file (route_tune_write), read at open (route_tune_open).
void route_gate_write(const RouteResidentCfg& c) {
    const std::string path = c.tune_path + ".gate";
    const std::string tmp = path + ".tmp";
    // step 3: this mode's k and ring go back into its slot (a pinned k is not learned: its slot keeps the k it had)
    strata::core::gate::State saved = c.gs;
    const float k_slot = c.gs.km.k_set[c.subfit_mode] ? c.gs.km.k[c.subfit_mode] : c.fragile_k;
    strata::core::gate::store_active(saved, c.subfit_mode, c.fragile_k_pinned ? k_slot : c.fragile_k);
    const std::string text = strata::core::gate::serialize(saved, c.tune_fp);
    FILE* f = std::fopen(tmp.c_str(), "w");
    if (f == nullptr) return;
    bool ok = std::fwrite(text.data(), 1, text.size(), f) == text.size();
    ok = std::fclose(f) == 0 && ok;
    std::error_code ec;
    if (ok) std::filesystem::rename(tmp, path, ec);
    if (!ok || ec) {
        std::filesystem::remove(tmp, ec);
        std::fprintf(stderr, "strata serve: recheck gate state: cannot write %s\n", path.c_str());
    }
}

// Reads the gate state of this model (false: missing, unreadable, another model's fingerprint, or malformed; c.gs is then unchanged).
bool route_gate_read(const std::string& path, uint64_t fp, RouteResidentCfg& c) {
    FILE* f = std::fopen(path.c_str(), "r");
    if (f == nullptr) return false;
    std::string text;
    char buf[4096];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, n);
    std::fclose(f);
    return strata::core::gate::parse(text, fp, c.gs);
}

void route_tune_write(const RouteResidentCfg& c) {
    if (!c.tune_open || c.tune_path.empty()) return;
    if (c.gate_on) route_gate_write(c);   // (gate off: no new file, as before)
    const std::string tmp = c.tune_path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "w");
    if (f == nullptr) {
        std::fprintf(stderr, "strata serve: stand-in tuning: cannot write %s (errno %d)\n", tmp.c_str(), errno);
        return;
    }
    bool ok = std::fprintf(f, "fingerprint %016llx\n", (unsigned long long) c.tune_fp) > 0;
    ok = ok && std::fprintf(f, "budget %.9g\n", (double) c.auto_b) > 0;
    ok = ok && std::fprintf(f, "step %.9g\n", (double) c.auto_step) > 0;
    // a pinned k (STRATA_FRAGILE_K0) is not what the file keeps: the k the file held (or none) is written back
    if (c.fragile_k_pinned ? c.fragile_k_file > 0.0f : c.fragile_k_set)
        ok = ok && std::fprintf(f, "k %.9g\n", (double) (c.fragile_k_pinned ? c.fragile_k_file : c.fragile_k)) > 0;
    ok = ok && std::fprintf(f, "tests %lld\n", c.auto_tests) > 0;
    ok = ok && std::fprintf(f, "rechecks %lld\n", c.fragile_rechecks) > 0;
    ok = ok && std::fprintf(f, "flips %lld\n", c.fragile_flips) > 0;
    ok = ok && std::fprintf(f, "clean %.9g\n", c.b_clean) > 0;
    for (int k = 0; k < RouteResidentCfg::kClasses && ok; ++k)
        if (c.cls_seen[(size_t) k])
            ok = ok && std::fprintf(f, "class %d start %.9g clean %.9g\n", k, (double) c.cls_start[(size_t) k], c.cls_clean[(size_t) k]) > 0;
    ok = std::fclose(f) == 0 && ok;
    std::error_code ec;
    if (ok) std::filesystem::rename(tmp, c.tune_path, ec);
    if (!ok || ec) {
        std::filesystem::remove(tmp, ec);
        std::fprintf(stderr, "strata serve: stand-in tuning: cannot write %s\n", c.tune_path.c_str());
    }
}

// Reads the file into c when its fingerprint is the model's; false otherwise (missing, unreadable, another model, no fingerprint line).
// b is kept unless STRATA_ROUTE_BUDGET_AUTO_B0 is set, k unless STRATA_FRAGILE_K0 is (fragile_k_set); a saved k skips the learning.
bool route_tune_read(const std::string& path, uint64_t fp, RouteResidentCfg& c) {
    FILE* f = std::fopen(path.c_str(), "r");
    if (f == nullptr) return false;
    char line[256];
    bool fp_ok = false;
    double budget = -1.0, step = -1.0, k = -1.0, clean = -1.0;
    long long tests = -1, rechecks = -1, flips = -1;
    struct ClassLine { int c; double start, clean; };
    std::vector<ClassLine> classes;
    while (std::fgets(line, sizeof line, f) != nullptr) {
        char key[32] = "";
        char val[64] = "";
        if (std::sscanf(line, "%31s %63s", key, val) != 2) continue;
        if (std::strcmp(key, "class") == 0) {
            ClassLine cl{-1, -1.0, -1.0};
            if (std::sscanf(line, "class %d start %lf clean %lf", &cl.c, &cl.start, &cl.clean) == 3) classes.push_back(cl);
        } else if (std::strcmp(key, "fingerprint") == 0) fp_ok = std::strtoull(val, nullptr, 16) == (unsigned long long) fp;
        else if (std::strcmp(key, "budget") == 0) budget = std::atof(val);
        else if (std::strcmp(key, "step") == 0) step = std::atof(val);
        else if (std::strcmp(key, "k") == 0) k = std::atof(val);
        else if (std::strcmp(key, "tests") == 0) tests = std::atoll(val);
        else if (std::strcmp(key, "rechecks") == 0) rechecks = std::atoll(val);
        else if (std::strcmp(key, "flips") == 0) flips = std::atoll(val);
        else if (std::strcmp(key, "clean") == 0) clean = std::atof(val);
    }
    std::fclose(f);
    if (!fp_ok) return false;
    if (budget > 0.0 && !c.auto_b0_env) c.auto_b = std::min(4.0f, std::max(0.02f, (float) budget));
    if (step > 0.0) c.auto_step = std::min(2.0f, std::max(1.1f, (float) step));
    if (k > 0.0) c.fragile_k_file = std::min(50.0f, std::max(0.005f, (float) k));
    if (k > 0.0 && !c.fragile_k_set) {   // a pinned k (STRATA_FRAGILE_K0) is not replaced by the file's
        c.fragile_k = c.fragile_k_file;
        c.fragile_k_set = true;
        c.fr_learn_ratio.clear();
    }
    if (tests >= 0) c.auto_tests = tests;
    if (rechecks >= 0) c.fragile_rechecks = rechecks;
    if (flips >= 0) c.fragile_flips = flips;
    if (clean >= 0.0) c.b_clean = clean;
    for (const ClassLine& cl : classes) {
        if (cl.c < 0 || cl.c >= RouteResidentCfg::kClasses || cl.start <= 0.0 || cl.clean < 0.0) continue;
        c.cls_start[(size_t) cl.c] = std::min(1.0f, std::max(0.05f, (float) cl.start));
        c.cls_clean[(size_t) cl.c] = cl.clean;
        c.cls_seen[(size_t) cl.c] = true;
    }
    return true;
}
}  // namespace

// The model's fingerprint and the file's path, given once at serve start (before the first decode window).  Only with FRAGILE on.
void Verifier::route_tune_open(const std::string& path, uint64_t model_fp) {
    RouteResidentCfg& c = route_resident_cfg();
    if (path.empty()) return;
    if (!c.fragile_on) {
        // 9 Nov: with the re-check off nothing tunes the budget; the learned one bounds the stand-ins, fixed (route_budget_window): read it
        // (and only read: tune_open stays false, nothing is written back).  STRATA_ROUTE_BUDGET_FIXED=0: the open tail, the file not read.
        const char* fx = std::getenv("STRATA_ROUTE_BUDGET_FIXED");
        if (fx != nullptr && std::atoi(fx) == 0) return;
        if (std::filesystem::exists(path) && route_tune_read(path, model_fp, c))
            std::fprintf(stderr, "strata serve: stand-in budget %.3f from %s (re-check off: fixed at the learned value, not tuned)\n",
                         (double) c.auto_b, path.c_str());
        else
            std::fprintf(stderr, "strata serve: stand-in budget %.3f (re-check off: the start value, not tuned; no learned one in %s)\n",
                         (double) c.auto_b, path.c_str());
        return;
    }
    c.tune_open = true;
    c.tune_fp = model_fp;
    c.tune_path = path;
    // SPEC-recheck-gated: the gate's saved state (P_HI, totals, ranks, shifts, calibration), when it is this model's
    bool gate_loaded = false;
    if (c.gate_on && std::filesystem::exists(path + ".gate")) {
        if (route_gate_read(path + ".gate", model_fp, c)) {
            gate_loaded = true;
            // step 3: a file without per-mode rings keeps its ring (the active one) as the off slot, and that seeds the others; this
            // process's mode takes its own ring as the active ring
            const bool has_ring_modes = c.gs.km.ctrl_set[0] || c.gs.km.ctrl_set[1] || c.gs.km.ctrl_set[2];
            strata::core::gate::seed_by_mode(c.gs.km, 0.0f, has_ring_modes ? nullptr : &c.gs.ctrl);
            float mode_k_unused = 0.0f;
            (void) strata::core::gate::activate(c.gs, c.subfit_mode, mode_k_unused);
            // the saved control re-checks seed the window's control ring: the k evidence and the brake have the noise floor from the first window
            c.fr_ctrl_n = strata::core::gate::ctrl_seed(c.gs, c.fr_ctrl, RouteResidentCfg::kCtrlRing, c.fr_ctrl_pos);
            double ctl_lo = 0.0, ctl_hi = 0.0;
            route_ctrl_bounds(c.fr_ctrl, c.fr_ctrl_n, ctl_lo, ctl_hi);
            std::fprintf(stderr, "strata serve: recheck gate state loaded: P_HI %.2f, %lld moves so far, noise floor from %d saved control re-checks "
                         "(%lld flipped in all; flip rate upper bound %.3f) (%s)\n",
                         (double) c.gs.p_hi, c.gs.moves, c.fr_ctrl_n, c.gs.ctrl_flips_total, ctl_hi, (path + ".gate").c_str());
        }
        else
            std::fprintf(stderr, "strata serve: recheck gate state in %s ignored (its model fingerprint differs or it is malformed)\n", (path + ".gate").c_str());
    }
    const bool tune_exists = std::filesystem::exists(path);
    const bool tune_ok = tune_exists && route_tune_read(path, model_fp, c);
    if (tune_exists && !tune_ok)
        std::fprintf(stderr, "strata serve: stand-in tuning in %s ignored (its model fingerprint differs or it has none)\n", path.c_str());
    // step 3: this mode's own k.  The tune file's k is the active mode's (written back as `k`), so it seeds the off slot only when the
    // gate file has no per-mode k lines; an unset mode takes the off slot's k (seed_by_mode); the mode's k then skips the learning.
    if (gate_loaded && !c.fragile_k_pinned) {
        const bool has_k_modes = c.gs.km.k_set[0] || c.gs.km.k_set[1] || c.gs.km.k_set[2];
        strata::core::gate::seed_by_mode(c.gs.km, has_k_modes || !tune_ok ? 0.0f : c.fragile_k_file, nullptr);
        float mode_k = 0.0f;
        if (strata::core::gate::activate(c.gs, c.subfit_mode, mode_k)) {
            c.fragile_k = mode_k;
            c.fragile_k_set = true;
            c.fr_learn_ratio.clear();
        }
    }
    if (!tune_ok) return;
    std::fprintf(stderr, "strata serve: stand-in tuning loaded: budget %.3f, k %.4f (%lld tests) from %s (APPLY mode slot %d)\n",
                 (double) c.auto_b, (double) c.fragile_k, (long long) c.auto_tests, path.c_str(), c.subfit_mode);
}

bool Verifier::route_fragile_on() { return route_resident_cfg().fragile_on; }

bool Verifier::loop_detector_mode() {
    static const bool on = [] { const char* v = std::getenv("STRATA_LOOP_SKIP"); return v != nullptr && std::strcmp(v, "detector") == 0; }();
    return on;
}
bool Verifier::set_route_cuts_only() {
    RouteResidentCfg& c = route_resident_cfg();
    if (c.fragile_on || !c.recheck_row_only) return false;
    c.cuts_only = true;
    c.brake_on = false;   // flips must not tighten the budgets in this mode
    return true;
}
bool Verifier::route_cuts_only() { return route_resident_cfg().cuts_only; }
bool Verifier::route_brake_on() { return route_resident_cfg().brake_on; }

// STRATA_ROUTE_BUDGET_DYN (decode only).  route_budget_window sets the budget before a window: a decode window at the current
// decode budget, a prompt window at STRATA_ROUTE_BUDGET or b_lo.  route_budget_after runs after a decode window's sync and before
// its commit: it reads the gaps of the rows the window kept (0..n_keep-1, the bonus row among them) and sets the next decode
// window's budget.  Both write the host-mapped RouteCfg between windows only, as route_cfg_set_floor does.
// STRATA_MASK=learn x STRATA_ROUTE_BUDGET_AUTO (defined with the mask-learn section at the end of this file): the mask test's start (false:
// none is testable now), its arm's levels on the device, and its end (won: the candidate's (p, g) is kept; out = base p, g, candidate p, g).
bool mask_test_begin();
void mask_test_arm(int arm);
bool mask_test_end(bool won, double out[4]);
long long mask_ctrl_every();   // STRATA_MASK_CTRL: the mask control's cadence in decode windows (defined with the mask-learn section)
// the mask control's cadence counters: decode windows counted by the mask gate (route_window_control), control windows since the last mask line
static long long g_mask_ctrl_n = 0, g_mask_ctrl_win = 0;
namespace {
void route_auto_schedule(RouteResidentCfg& c);   // defined with the test helpers below route_auto_window
float route_auto_arm_b(const RouteResidentCfg& c, int arm);   // defined with the test helpers below route_auto_window

// STRATA_FRAGILE_BRAKE: every kBrakeWindows decode windows of the request, the request's budget grows when it has >= kBrakeMin re-checks,
// the Wilson 90% upper bound of its re-check flip rate is at most 0.2 and that of its flips per token is at most 0.01: req_b * 1.25 (never above auto_b; from 0, 0.25 * auto_b).  The request's
// first grow check (window kBrakeWindows) sets req_b = auto_b at once when that holds.  The counts are kept (only a brake resets them).
void route_brake_grow(RouteResidentCfg& c) {
    if (c.req_rc < RouteResidentCfg::kBrakeMin) return;
    double lo = 0.0, hi = 0.0, tok_lo = 0.0, tok_hi = 0.0;
    route_wilson90(c.req_fl, c.req_rc, lo, hi);
    route_wilson90(c.req_fl, c.req_tok, tok_lo, tok_hi);
    if (hi > 0.2 || tok_hi > 0.01) return;
    if (c.req_wins == RouteResidentCfg::kBrakeWindows) {
        c.req_b = c.auto_b;
        return;
    }
    c.req_b = c.req_b <= 0.0f ? 0.25f * c.auto_b : std::min(c.auto_b, c.req_b * 1.25f);
}

// STRATA_FRAGILE_BRAKE: the request size class of a prompt: floor(log2(max(1, prompt tokens))), the last class taking the rest.
int route_size_class(int64_t prompt_tokens) {
    int64_t n = std::max<int64_t>(1, prompt_tokens);
    int c = 0;
    while (n > 1) {
        n >>= 1;
        ++c;
    }
    return std::min(c, RouteResidentCfg::kClasses - 1);
}
}  // namespace

// prompt_tokens: the request's prompt token count (generate.cpp), which picks its size class.
void Verifier::route_budget_begin(int64_t prompt_tokens) {
    RouteResidentCfg& c = route_resident_cfg();
    if (c.dyn_on) c.dyn_cur_hi = false;   // a request's first decode window starts at b_lo
    c.fragile_exact = false;              // STRATA_FRAGILE_RECHECK: a request starts with no pending cut
    c.fragile_pend = false;
    c.fragile_pend_stop = false;
    if (c.auto_on) ++c.auto_req;          // STRATA_ROUTE_BUDGET_AUTO: the request whose windows the next arm time counts
    // STRATA_FRAGILE_BRAKE: this request starts at its class's start fraction s of auto_b, at least the class's clean level L when known,
    // and never above auto_b (auto_b itself when the brake is off)
    c.req_class = route_size_class(prompt_tokens);
    const size_t k = (size_t) c.req_class;
    c.req_b = c.brake_on ? std::min(c.auto_b, std::max((float) c.cls_clean[k], c.cls_start[k] * c.auto_b)) : c.auto_b;
    c.req_rc = c.req_fl = c.req_tok = c.req_wins = c.req_brakes = 0;
    c.req_tok_all = c.req_fl_all = 0;
    static const bool rollback_env = [] { const char* v = std::getenv("STRATA_ROLLBACK"); return v != nullptr && std::atoi(v) != 0; }();
    c.rollback_on = rollback_env;   // STRATA_ROLLBACK (opt-in): the fast brake and the flips' positions
    c.req_flip_pos.clear();
    c.gen_now = 0;
    c.fragile_pend_pos = 0;
    c.low_open_off = false;
    c.low_open_seen = false;
}

// STRATA_ROLLBACK (generate.cpp's serve decode loop): the committed count before the window, and the token position of a cut's row.
void Verifier::route_gen_now(int64_t n) { route_resident_cfg().gen_now = (long long) n; }
void Verifier::route_fragile_pos(int64_t pos) { route_resident_cfg().fragile_pend_pos = (long long) pos; }

// The brakes since the last call: true with the first and last flip positions and the budget before and after (the rewind's evidence).
bool Verifier::route_brake_take(int64_t& first, int64_t& last, float& old_b, float& new_b) {
    RouteResidentCfg& c = route_resident_cfg();
    if (c.brake_seq == c.brake_taken) return false;
    c.brake_taken = c.brake_seq;
    first = (int64_t) c.brake_first;
    last = (int64_t) c.brake_last;
    old_b = c.brake_old;
    new_b = c.brake_new;
    return true;
}

// STRATA_ROLLBACK: a rewind's reset of the switch's pending state (a cut's exact successor, the pending verdict) - the redo starts clean.
void Verifier::route_rollback_reset() {
    RouteResidentCfg& c = route_resident_cfg();
    c.fragile_pend = false;
    c.fragile_pend_stop = false;
    c.fragile_exact = false;
    c.req_flip_pos.clear();
}

// STRATA_ROUTE_LOW_OPEN's early redo (generate.cpp): whether this request's windows ran ranks < lo open, and the redo that closes them.
bool Verifier::route_low_open_used() { return route_resident_cfg().low_open_seen; }
void Verifier::route_low_open_redo() { route_resident_cfg().low_open_off = true; }

// STRATA_LA_TAIL_SKIP=1 (opt-in): the decode read-ahead drops its predictions at ranks >= lo that no card holds while this window's tail
// budget is 0, because route_resident_k then serves those ranks with a resident stand-in.  The rule is exactly that serving rule only where
// it is "any stand-in": the margin is unlimited (1e30, the production config) and the tail budget is 0 (win_tail, or the static budget_tail
// when the AUTO budget is off).  A finite margin or a tail budget > 0 (a braked request) keeps every read.  lo is the configured floor
// (STRATA_ROUTE_RESIDENT_RANKS); a floor below 2 is left alone (ranks 0-1 have the RAM floor's own margins).  Published to
// strata::core::la_tail_skip_from for the look-ahead (expert_source.cpp), -1 = off.
static void la_tail_skip_update(const RouteResidentCfg& c) {
    static const bool on = [] { const char* e = std::getenv("STRATA_LA_TAIL_SKIP"); return e != nullptr && std::atoi(e) != 0; }();
    int from = -1;
    if (on && c.margin >= 1e30f && c.lo >= 2 && c.win_tail <= 0.0f && c.budget_tail <= 0.0f) from = c.lo;
    strata::core::la_tail_skip_from.store(from, std::memory_order_relaxed);
    // STRATA_LA_TAIL_READ=1 (opt-in): the read-ahead's ranks >= lo for this window, by the budgets the router's kernel reads now (the
    // host-mapped config after this window's route_cfg_set_budgets): mode 2 = the open rule (no tail read), 1 = read, with the stand-in
    // test on the device (route_pred_tail_read); 0 = off (the router is off too, or the switch is unset)
    static const bool tail_read_on = strata::core::la_tail_read_level() != 0;
    int mode = 0;
    if (tail_read_on && c.margin > 0.0f) mode = strata::kernels::route_cfg_tail_open() ? 2 : 1;
    strata::core::la_tail_read_lo.store(c.lo, std::memory_order_relaxed);
    strata::core::la_tail_read_mode.store(mode, std::memory_order_relaxed);
}

// STRATA_FRAGILE_CTRL_EVERY: true when this decode window is a fragile control window.  Every fr_ctrl_every-th eligible window gets the device
// flag (route_fragile_control): an eligible window is a non-merged decode window of a learned k, not an exact re-run, with a stand-in budget or
// AUTO.  Counted only in eligible windows.  A window that is not a control clears the flag (the flag is written every window).
static bool route_fragile_ctrl_next(RouteResidentCfg& c, bool eligible) {
    const bool due = eligible && c.fragile_on && c.fragile_k_set && !c.fragile_exact && c.fr_ctrl_every > 0 &&
                     (c.auto_on || c.dyn_on || c.budget > 0.0f || c.budget_tail > 0.0f);
    // the cadence: 128 eligible windows apart while the noise floor has fewer than 20 control re-checks (gate::ctrl_every), the configured one after
    if (!due || !route_ctrl_due(c.fr_ctrl_win, strata::core::gate::ctrl_every(c.fr_ctrl_every, c.fr_ctrl_n)) ||
        !strata::kernels::route_fragile_control(true)) {
        strata::kernels::route_fragile_control(false);
        return false;
    }
    return true;
}

// STRATA_FRAGILE_CTRL_EVERY / STRATA_MASK_CTRL: after a decode window ran (its flag is cleared here, so a drafter between windows sees none), its
// kind's count and committed tokens and seconds.  kept < 1 (a merged window, nothing committed) counts nothing; a window of an exact re-run is not counted.
void Verifier::route_window_done(int kept, double secs) {
    RouteResidentCfg& c = route_resident_cfg();
    strata::kernels::route_fragile_control(false);
    if (c.win_kind >= 3 || kept < 1) return;
    ++c.kn[c.win_kind];
    c.ktok[c.win_kind] += kept;
    c.ksec[c.win_kind] += secs;
}

// STRATA_ROUTE_WEIGHT_STATS (measurement, default off): the router's own weights per rank before any stand-in, as the request's end lines.
// Takes and resets the device counts.  false (out unset) when the switch is off or no row was counted.  The tail is the ranks at and above the
// stand-ins' floor; with the stand-ins off the floor is kWeightStatsLoOff (the default config's first stand-in rank).
bool Verifier::route_weight_stats_take(std::string& out) {
    out.clear();
    if (!g_wstat_on) return false;
    const int k = g_wstat_k, bins = strata::kernels::kRouteWeightBins;
    const double one = strata::kernels::kRouteWeightFixed;
    const size_t n = strata::kernels::route_weight_stats_size();
    std::vector<unsigned long long> h(n);
    if (n == 0 || !strata::kernels::route_weight_stats_take(h.data(), n)) return false;
    const unsigned long long rows = h[0];
    if (rows == 0) return false;
    const int fl = route_resident_cfg().margin > 0.0f ? strata::kernels::route_cfg_floor() : -1;
    const int lo = fl >= 0 ? fl : kWeightStatsLoOff;
    const double denom = (double) rows;
    // the p-th percentile of a histogram over the bins: the middle of the bin where the cumulative count reaches p * rows
    auto pct = [&](const unsigned long long* hist, double p) {
        const double target = p * denom;
        unsigned long long cum = 0;
        for (int b = 0; b < bins; ++b) {
            cum += hist[b];
            if ((double) cum >= target) return ((double) b + 0.5) / (double) bins;
        }
        return 1.0;
    };
    char line[256];
    std::snprintf(line, sizeof line, "strata serve: route weights (router, before stand-ins) over %llu token-layer rows:", rows);
    out += line;
    for (int r = 0; r < k; ++r) {
        const unsigned long long* hist = h.data() + 1 + k + (size_t) r * bins;
        std::snprintf(line, sizeof line, " rank %d mean %.4f (p10 %.4f, p90 %.4f);", r,
                      (double) h[1 + r] / (one * denom), pct(hist, 0.1), pct(hist, 0.9));
        out += line;
    }
    out += "\n";
    if (lo >= k) {
        std::snprintf(line, sizeof line, "strata serve: weight of ranks >= %d: none (the router picks %d)\n", lo, k);
        out += line;
        return true;
    }
    std::vector<unsigned long long> tail(bins, 0);
    unsigned long long tail_sum = 0;
    for (int r = lo; r < k; ++r) {
        tail_sum += h[1 + r];
        const unsigned long long* hist = h.data() + 1 + k + (size_t) r * bins;
        for (int b = 0; b < bins; ++b) tail[b] += hist[b];
    }
    const double tail_n = denom * (double) (k - lo);
    std::snprintf(line, sizeof line, "strata serve: weight of ranks >= %d: mean %.4f, p90 %.4f (%d ranks x %llu rows)\n", lo,
                  (double) tail_sum / (one * tail_n), pct(tail.data(), 0.9), k - lo, rows);
    out += line;
    return true;
}

// STRATA_FRAGILE_CTRL_EVERY / STRATA_MASK_CTRL: this request's control windows against the other decode windows (count, tokens per second), for
// the request's end line.  Takes and resets the counts.  false (out unset) when no control window ran in the request.
bool Verifier::route_control_take(std::string& out) {
    RouteResidentCfg& c = route_resident_cfg();
    const bool any = c.kn[1] + c.kn[2] > 0;
    if (any) {
        auto rate = [&c](int k) { return c.ksec[k] > 0.0 ? (double) c.ktok[k] / c.ksec[k] : 0.0; };
        char buf[256];
        std::snprintf(buf, sizeof buf, "control windows: fragile %lld (%.1f tok/s vs %.1f), mask %lld (%.1f vs %.1f)", c.kn[1], rate(1), rate(0),
                      c.kn[2], rate(2), rate(0));
        out = buf;
    }
    for (int k = 0; k < 4; ++k) {
        c.kn[k] = 0;
        c.ktok[k] = 0;
        c.ksec[k] = 0.0;
    }
    return any;
}

// ---- SPEC-recheck-gated (see verify.hpp: route_gate_*).  The learner's state is process-wide; the request counts are taken at the request's end.
bool Verifier::route_gate_on() const { return route_resident_cfg().gate_on; }
float Verifier::route_gate_p_hi() const { return route_resident_cfg().gs.p_hi; }

bool Verifier::route_gate_audit_next() {
    RouteResidentCfg& c = route_resident_cfg();
    if (!c.gate_on) return false;
    ++c.gate_win;
    const int every = (int) std::min<long long>(c.gate_audit_every, 1000000000LL);
    const bool audit = strata::core::gate::audit_due(c.gate_win, every);
    if (audit) ++c.gq.audit_wins;
    return audit;
}

void Verifier::route_gate_rows(uint32_t bits, bool audit) {
    RouteResidentCfg& c = route_resident_cfg();
    if (!c.gate_on) return;
    c.gate_bits = audit ? 0u : bits;
    c.gate_bits_set = true;
    c.gate_audit_win = audit;
    for (uint32_t b = c.gate_bits; b != 0; b &= b - 1) ++c.gq.held;
}

void Verifier::route_gate_window(int a0, const int* bucket, const float* shift, const uint8_t* eligible, bool audit) {
    RouteResidentCfg& c = route_resident_cfg();
    if (!c.gate_on) return;
    // rows 1..a0 (row 0 is never cut): the eligible moved rows, by their drafter bucket (kNone for none rows)
    for (int q = 1; q <= a0; ++q) {
        if (!(shift[q] > 0.0f)) continue;
        // step F: the cap's median and deciles take only uncapped shifts - an audit window caps nothing, and before 64 samples no cap is
        // active.  A capped row's shift is held at its cap, so feeding it would ratchet the median (and the caps) down over time.
        if (audit || c.gs.shift.n() < 64) c.gs.shift.add(shift[q], strata::core::gate::kShiftRing);
        if (eligible[q] == 0) continue;
        strata::core::gate::add_moved(c.gs, bucket[q]);
        if (audit) ++c.gq.au_moved[bucket[q]];
    }
    const int dir = strata::core::gate::step(c.gs);   // rule 5 (acts only with 2,000 moved rows since its last move)
    if (dir != 0)
        std::fprintf(stderr, "strata serve: recheck gate: P_HI %s to %.2f (move %lld)\n", dir > 0 ? "up" : "down", (double) c.gs.p_hi,
                     c.gs.moves);
}

void Verifier::route_gate_cut(int row, int bucket, bool audit, bool control, const std::vector<strata::core::recheck::Pick>& picks, float shift) {
    RouteResidentCfg& c = route_resident_cfg();
    c.gate_pend = false;
    if (!c.gate_on || control) return;   // a noise control re-check is not the gate's evidence
    c.gate_pend = true;
    c.gate_pend_audit = audit;
    c.gate_pend_bucket = bucket;
    c.gate_pend_sdec = c.gs.shift.decile(shift);   // step F: the cut row's final shift, by decile of the running shifts
    for (int s = 0; s < strata::core::gate::kRankSlots; ++s)
        for (int b = 0; b < strata::core::gate::kBands; ++b) c.gate_pend_rank[s][b] = 0;
    for (const strata::core::recheck::Pick& p : picks) {   // the cut row's swaps, by rank and layer band (a mask move counts as a swap too)
        const int s = strata::core::gate::rank_slot(p.rank);
        if (s >= 0) ++c.gate_pend_rank[s][strata::core::gate::band_of(p.layer, (int) g_->n_layers)];
    }
    strata::core::gate::add_cut(c.gs, bucket);
    ++c.gq.cuts;
    if (audit) ++c.gq.au_cut[bucket];
    (void) row;
}

void Verifier::route_gate_settled(bool exact_ok, bool flipped) {
    RouteResidentCfg& c = route_resident_cfg();
    if (!c.gate_pend) return;
    c.gate_pend = false;
    if (!exact_ok) return;   // the exact row was not read: no verdict
    const int b = c.gate_pend_bucket;
    if (flipped) {
        strata::core::gate::add_flip(c.gs, b);
        if (c.gate_pend_audit) ++c.gq.au_flip[b];
    }
    // step F: the calibration by shift decile, split by the verdict (the state and this request's copy)
    if (flipped) {
        ++c.gs.cal.flip[c.gate_pend_sdec];
        ++c.sq.cal.flip[c.gate_pend_sdec];
    } else {
        ++c.gs.cal.not_flip[c.gate_pend_sdec];
        ++c.sq.cal.not_flip[c.gate_pend_sdec];
    }
    const int f = flipped ? 1 : 0;
    for (int s = 0; s < strata::core::gate::kRankSlots; ++s)
        for (int band = 0; band < strata::core::gate::kBands; ++band) {
            const long long n = c.gate_pend_rank[s][band];
            if (n == 0) continue;
            c.gs.rank.n[s][band][f] += n;
            c.gq.rk.n[s][band][f] += n;
        }
    const int dir = strata::core::gate::step(c.gs);
    if (dir != 0)
        std::fprintf(stderr, "strata serve: recheck gate: P_HI %s to %.2f (move %lld)\n", dir > 0 ? "up" : "down", (double) c.gs.p_hi,
                     c.gs.moves);
}

bool Verifier::route_gate_take(std::string& gate_line, std::string& rank_line, int64_t n_layers) {
    RouteResidentCfg& c = route_resident_cfg();
    RouteResidentCfg::GateReq& q = c.gq;
    gate_line.clear();
    rank_line.clear();
    bool any_rank = false;
    for (int s = 0; s < strata::core::gate::kRankSlots; ++s)
        for (int b = 0; b < strata::core::gate::kBands; ++b) any_rank = any_rank || q.rk.n[s][b][0] + q.rk.n[s][b][1] > 0;
    const bool any = q.held > 0 || q.skipped > 0 || q.audit_wins > 0 || q.cuts > 0;
    if (c.gate_on && any) {
        char buf[256];
        std::snprintf(buf, sizeof buf, "P_HI %.2f, rows held up front %lld, cuts skipped (rule 1) %lld, audit windows %lld; audit moved/cut/flipped:",
                      (double) c.gs.p_hi, q.held, q.skipped, q.audit_wins);
        gate_line = buf;
        for (int b = 0; b <= strata::core::gate::kNone; ++b) {
            if (q.au_moved[b] + q.au_cut[b] + q.au_flip[b] == 0) continue;
            std::snprintf(buf, sizeof buf, " %s %lld/%lld/%lld", b == strata::core::gate::kNone ? "none" : std::to_string(b).c_str(),
                          q.au_moved[b], q.au_cut[b], q.au_flip[b]);
            gate_line += buf;
        }
    }
    if (c.gate_on && any_rank) {
        // re-check by rank: per rank (flipped / not) over the layer bands, then per band
        std::string s = "re-check by rank (flipped / not):";
        char buf[64];
        for (int r = 0; r < strata::core::gate::kRankSlots; ++r) {
            long long fl = 0, nf = 0;
            for (int b = 0; b < strata::core::gate::kBands; ++b) { fl += q.rk.n[r][b][1]; nf += q.rk.n[r][b][0]; }
            std::snprintf(buf, sizeof buf, " r%d %lld/%lld", r + 3, fl, nf);
            s += buf;
        }
        s += "; layer bands";
        const int64_t nl = n_layers;   // band b spans layers [b*nl/4, (b+1)*nl/4 - 1]: 0-11 .. 36-47 at 48 layers
        for (int b = 0; b < strata::core::gate::kBands; ++b) {
            long long fl = 0, nf = 0;
            for (int r = 0; r < strata::core::gate::kRankSlots; ++r) { fl += q.rk.n[r][b][1]; nf += q.rk.n[r][b][0]; }
            const int64_t lo = nl * b / strata::core::gate::kBands, hi = nl * (b + 1) / strata::core::gate::kBands - 1;
            std::snprintf(buf, sizeof buf, " %lld-%lld %lld/%lld", (long long) lo, (long long) hi, fl, nf);
            s += buf;
        }
        rank_line = s;
    }
    q = RouteResidentCfg::GateReq{};
    return c.gate_on && (any || any_rank);
}

// ---- SPEC-recheck-gated step F: the per-row shift cap (see verify.hpp: route_shift_cap_window, route_shift_take)
void Verifier::route_shift_cap_window(const int* bucket, const float* p, int T, bool audit) {
    RouteResidentCfg& c = route_resident_cfg();
    if (!c.cap_on) return;
    const float median = c.gs.shift.median();
    const size_t n = c.gs.shift.n();
    // SPEC-recheck-gated step G: the multipliers are the tuned pair; arm 1 of a running cap test uses its candidate (the window is timed
    // as that arm by route_auto_window, so the candidate is the only difference between the arms)
    strata::core::gate::CapMult m = c.cap_mult;
    m.unc = (float) c.gs.tune.cap_unc;
    m.none = (float) c.gs.tune.cap_none;
    if (c.auto_kind == tune::Cap && c.auto_testing && c.auto_win_arm == 1) {
        m.unc = (float) c.auto_cap_cu;
        m.none = (float) c.auto_cap_cn;
    }
    float caps[32];
    strata::core::gate::fill_caps(caps, bucket, p, T, c.gs.p_hi, audit, median, n, m);
    strata::kernels::route_shift_cap_set(caps, 32);   // between windows (the kernels read the array at each launch)
    using strata::core::gate::Rule;
    c.cap_last[0] = strata::core::gate::cap_for(Rule::Confident, median, n, m);
    c.cap_last[1] = strata::core::gate::cap_for(Rule::Uncertain, median, n, m);
    c.cap_last[2] = strata::core::gate::cap_for(Rule::None, median, n, m);
}

bool Verifier::route_shift_take(std::string& cap_line, std::string& cal_line) {
    RouteResidentCfg& c = route_resident_cfg();
    cap_line.clear();
    cal_line.clear();
    unsigned long long mv = 0, rw = 0, cc = 0, ss = 0;
    if ((c.cap_on || g_sub_apply_on) && strata::kernels::route_shift_cap_read(mv, rw, &cc, &ss)) {   // (between requests: the windows are synced)
        c.sq.cap_moves += (long long) mv;
        c.sq.cap_rows += (long long) rw;
        g_sub_req_corr += (long long) cc;       // SPEC-substitute-fit stage 2: corrected moves, substituted moves, refusals left
        g_sub_req_subs += (long long) ss;
        g_sub_req_refused += (long long) mv;
    }
    if (c.cap_on && (c.sq.cap_moves > 0 || c.sq.cap_rows > 0)) {
        auto cap_txt = [](float v, char* buf) { if (v < INFINITY) std::snprintf(buf, 32, "%.4f", (double) v); else std::snprintf(buf, 32, "inf"); };
        char a[32], b[32], d[32];
        cap_txt(c.cap_last[0], a);
        cap_txt(c.cap_last[1], b);
        cap_txt(c.cap_last[2], d);
        char buf[256];
        std::snprintf(buf, sizeof buf, "shift cap: moves refused %lld (rows capped %lld), caps conf/unc/none %s/%s/%s", c.sq.cap_moves,
                      c.sq.cap_rows, a, b, d);
        cap_line = buf;
    }
    bool any = false;
    for (int b = 0; b < strata::core::gate::kBuckets; ++b) any = any || c.sq.cal.flip[b] + c.sq.cal.not_flip[b] > 0;
    if (c.gate_on && any) {
        std::string s = "re-check by row shift (deciles 0-9, flipped / not):";
        char buf[48];
        for (int b = 0; b < strata::core::gate::kBuckets; ++b) {
            std::snprintf(buf, sizeof buf, " d%d %lld/%lld", b, c.sq.cal.flip[b], c.sq.cal.not_flip[b]);
            s += buf;
        }
        cal_line = s;
    }
    c.sq = RouteResidentCfg::ShiftReq{};
    return !cap_line.empty() || !cal_line.empty();
}

// STRATA_FRAGILE_RECHECK chooses a decode window's budget after a cut (exact: ranks < lo with no stand-in), else the DYN / static value.
// STRATA_ROUTE_BUDGET_AUTO: a decode window (auto_ok) takes the search's b for both ranks; a cut's next window is exact for ranks < lo only.
void Verifier::route_budget_window(bool decode, bool auto_ok) {
    RouteResidentCfg& c = route_resident_cfg();
    {   // STRATA_LAYER_SUB=1 (opt-in): the stand-in budgets scale per layer with the same multipliers as the skip thresholds (the live ones, or a table's): a layer where dropping costs
        // little takes looser stand-ins, a sensitive layer refuses more.  Cheap: up to 128 stores to host-mapped memory per window.
        static const bool sub_on = [] { const char* e = std::getenv("STRATA_LAYER_SUB"); return e != nullptr && e[0] == '1'; }();
        static uint32_t pushed_gen = 0;   // stop asking: the multipliers are copied to the kernel's configuration only when they changed
        if (sub_on && strata::core::layer_mult_generation() != pushed_gen) {
            pushed_gen = strata::core::layer_mult_generation();
            for (int l = 0; l < 128; ++l) strata::kernels::route_cfg_set_layer_budget_mult(l, std::max(0.05f, strata::core::layer_budget_shape(l)));
        }
    }
    // STRATA_FRAGILE_CTRL_EVERY: this window's fragile control flag, decided and written before the window runs (the kernels read it at launch)
    const bool fctl = route_fragile_ctrl_next(c, decode && auto_ok);
    c.win_fctl = fctl;
    // STRATA_MASK_RESIDENT / STRATA_MASK_CTRL with the mask learner: this window's mask control flag, written before the window runs (every
    // window passes here, the kernels read the flag only inside a window).  A fragile control window takes the window (route_window_control).
    const bool mgate = mask_learn_active() && (mask_resident_on() || mask_ctrl_on()) && decode;
    const strata::core::WindowControl wc = strata::core::route_window_control(fctl, mgate, g_mask_ctrl_n, mask_ctrl_every());
    if (wc.mask) ++g_mask_ctrl_win;
    strata::kernels::route_mask_control(wc.mask);
    c.win_kind = decode && c.fragile_exact ? 3 : fctl ? 1 : wc.mask ? 2 : 0;
    c.win_pass_all = c.win_kind != 0;   // (the pass choice: a control window or an exact successor runs every pass; the gate's rows add below)
    if (!c.dyn_on && !c.fragile_on) {
        if (c.cuts_only) {   // the cuts alone: the moves start at zero, a cut's next window holds row 0 exact; budgets untouched below
            if (decode) route_fragile_zero_shift();
            strata::kernels::route_fragile_hold(decode && c.fragile_exact ? 1u : 0u);
            if (decode) c.fragile_exact = false;
        }
        // 9 Nov: with the re-check off no tuner runs, so nothing sets the decode budget: ranks lo-9 take ANY resident stand-in (the
        // margin test; 1e30 in the Qwen config) - the open tail (it broke JSON and code on 24 Oct with an older engine; clean on 9 Nov).
        // The learned budget as a fixed bound is the default below.  Ranks below the floor keep the rank rule (STRATA_ROUTE_BUDGET_LOW as in the tuned path).
        // Default on (9 Nov, 37.7 against 39.1 tok/s for the open tail, JSON and answers clean in both: the bound that kept JSON and code
        // clean on 24 Oct, for ~3.5%).  STRATA_ROUTE_BUDGET_FIXED=0 brings back the open tail.  Prompt windows keep the static budgets.
        static const bool fixed = [] { const char* v = std::getenv("STRATA_ROUTE_BUDGET_FIXED"); return v == nullptr || std::atoi(v) != 0; }();
        if (fixed && c.auto_b > 0.0f) {
            static const bool budget_low_on = [] { const char* v = std::getenv("STRATA_ROUTE_BUDGET_LOW"); return v != nullptr && std::atoi(v) != 0; }();
            const float rm = c.req_mult;   // S14: this request's budget factor (1 when none)
            const float bd = (decode ? c.auto_b : c.budget) * rm;
            const float td = (decode ? c.auto_b : c.budget_tail) * rm;
            const float low = budget_low_on ? bd : (decode ? 0.0f : c.budget * rm);
            c.win_low = low;
            c.win_tail = td;
            strata::kernels::route_cfg_set_budgets(low, td);
        }
        la_tail_skip_update(c);   // (with the open tail the static budget_tail decides: win_tail is never set)
        return;
    }
    if (decode && c.fragile_on) route_fragile_zero_shift();   // STRATA_FRAGILE_RECHECK: this window's stand-in moves start at zero
    if (decode && c.brake_on && ++c.req_wins % RouteResidentCfg::kBrakeWindows == 0) route_brake_grow(c);   // STRATA_FRAGILE_BRAKE
    float b = c.budget;
    float tail = c.budget_tail;
    if (c.dyn_on) {
        if (decode) {
            ++(c.dyn_cur_hi ? c.dyn_n_hi : c.dyn_n_lo);
            b = c.dyn_cur_hi ? c.dyn_hi : c.dyn_lo;
        } else {
            b = c.budget > 0.0f ? c.budget : c.dyn_lo;
        }
    }
    if (decode && c.auto_on && auto_ok) {
        if (c.fragile_exact) {
            c.auto_win_arm = c.auto_cut_arm;   // the exact successor of a cut: its cut window's arm, not a scheduled window
            c.auto_win_sched = false;
        } else {
            c.auto_mask_ok = mask_learn_active() && !mask_resident_on();   // STRATA_MASK=learn: a mask test may start here (not with the resident rule: p, g move live)
            route_auto_schedule(c);
        }
        b = route_auto_arm_b(c, c.auto_win_arm);   // the request's budget (base arm) or its scaled candidate
        // ranks >= lo take the same budget as ranks < lo from the request's first window (24 Oct evening, the user saw malformed
        // JSON and code with the open tail).  STRATA_ROUTE_TAIL_OPEN=1 (opt-in) brings back the open tail: any resident stand-in
        // (budget_tail 0 sends the kernel to its margin test) until the request brakes - faster (card hits 92% against 87-89%,
        // 8.5K run 56 against 53.6 tok/s on 24 Oct) but the re-check alone did not keep code and JSON clean
        static const bool tail_open = [] { const char* v = std::getenv("STRATA_ROUTE_TAIL_OPEN"); return v != nullptr && std::atoi(v) != 0; }();
        tail = tail_open && c.req_brakes == 0 ? 0.0f : b;
        // STRATA_ROUTE_LOW_OPEN=1 (opt-in experiment, 24 Oct): ranks < lo also start open (any resident stand-in) and take the
        // learned budget only after the request's first brake (the re-check saw flips)
        static const bool low_open = [] { const char* v = std::getenv("STRATA_ROUTE_LOW_OPEN"); return v != nullptr && std::atoi(v) != 0; }();
        if (low_open && !c.low_open_off && c.req_brakes == 0) {   // (low_open_off: STRATA_ROLLBACK's early redo runs at the learned budget)
            b = 1e30f;
            c.low_open_seen = true;
        }
    }
    // A cut's exact successor decides every rank exactly: before 25 Oct only ranks < lo were made exact here and the tail kept its
    // stand-ins, so a "re-decided" token could still be moved by a rank 3-9 stand-in.  A tail budget of ~0 lets only a stand-in that
    // the router scored at least as high as the pick through (gap <= 0), i.e. no change.
    // SPEC-recheck-cheap change 1: the successor's flag row count is 1 (route_fragile_rows; false when the flag is not allocated, then the
    // whole-window exact path of before runs).  Its request budget stays; only the whole-window exact state and budget 0 are dropped.
    const bool succ = decode && c.fragile_exact;
    const bool row_only = succ && c.recheck_row_only && strata::kernels::route_fragile_hold_ready();
    // SPEC-recheck-gated: the hold bitmask of this window = every row (the control window), else the successor's row 0 and the uncertain
    // rows of the gate (rule 2; route_gate_rows, none in an audit window).  With the gate off the bits are the successor's row 0 alone (or none).
    {
        uint32_t bits = fctl ? strata::core::gate::kAllBits : 0u;
        if (!fctl) {
            if (row_only) bits |= 1u;
            if (c.gate_bits_set) bits |= c.gate_bits;
        }
        strata::kernels::route_fragile_hold(bits);
        c.win_pass_all |= bits != 0u || c.gate_audit_win;   // (held rows or an audit window: every pass, no sample for the pass choice)
        c.gate_audit_win = false;
        c.gate_bits = 0;
        c.gate_bits_set = false;
    }
    const strata::core::recheck::SuccessorPlan sp = strata::core::recheck::successor_plan(succ, row_only);
    c.win_exact = sp.win_exact;   // STRATA_MASK: the exact re-run is unmasked too (its outputs are the re-decision)
    if (decode && c.auto_on && auto_ok && c.auto_mask && !c.win_exact) mask_test_arm(c.auto_win_arm);   // STRATA_MASK=learn: this arm's levels on the device
    if (decode && c.fragile_exact) {
        if (sp.zero_budget) {
            b = 0.0f;
            tail = 1e-30f;
        }
        c.fragile_exact = false;
    }
    // Ranks below the configured floor (STRATA_ROUTE_RESIDENT_RANKS=3-9: ranks 0-2) follow the configured rank rule - ranks 0-1 exact,
    // the edge rank lo-1 only within STRATA_ROUTE_RESIDENT_EDGE logits - and the confidence budget acts on ranks lo-9 (25 Oct: with the
    // budget on ranks 0-2 too, 4 of 11 emoji in 60 "hi" replies broke - a rank 0-1 stand-in on one byte-piece - against 0 of 6 under
    // the rank rule).  STRATA_ROUTE_BUDGET_LOW=1 puts ranks below the floor under the budget again (the 24 Oct behaviour).
    static const bool budget_low = [] { const char* v = std::getenv("STRATA_ROUTE_BUDGET_LOW"); return v != nullptr && std::atoi(v) != 0; }();
    const float low = budget_low || b >= 1e29f ? b : 0.0f;   // (b >= 1e29: STRATA_ROUTE_LOW_OPEN's open start keeps its value)
    // STRATA_ROUTE_BRAKE_STEP=1 (opt-in, 24 Oct, the user's rule; the default checks every rank from the first window): ranks >= lo
    // start open (any resident stand-in) and each brake of the request moves the floor one rank up - the rank just above the checked
    // ones joins them (the budget test), the ranks above it stay open.  The floor returns to lo for the next request.
    static const bool brake_step = [] { const char* v = std::getenv("STRATA_ROUTE_BRAKE_STEP"); return v != nullptr && std::atoi(v) != 0; }();
    if (brake_step && decode && c.auto_on) {
        tail = 0.0f;
        // (the model's last rank bounds the floor: on a top-8 model hi + 1 = 10 would name a rank that does not exist)
        strata::kernels::route_cfg_set_floor((int) std::min<long long>((long long) strata::core::clamp_rank(c.lo) + c.req_brakes,
                                                                       (long long) strata::core::clamp_rank(c.hi) + 1));
    } else if (brake_step) {
        strata::kernels::route_cfg_set_floor(c.lo);
    }
    const float rm = c.req_mult;   // S14: this request's budget factor (1 when none)
    c.win_low = low * rm;
    c.win_tail = tail * rm;
    strata::kernels::route_cfg_set_budgets(low * rm, tail * rm);
    // STRATA_STANDIN_LEARN: this window's record and capture mode.  The y_e capture belongs to the fragile successor (its row 0 is the
    // exact re-decision in both forms: the row-only successor keeps win_exact false, so keying on win_exact alone never captured y_e
    // and every sample's y_e stayed zero since row-only became the default).
    if (lrn_gate_ != nullptr) standin_learn_begin_window(decode, succ || c.win_exact);
    la_tail_skip_update(c);
}

// STRATA_FRAGILE_RECHECK.  route_fragile_wants: the window that just ran had a stand-in budget (ranks < lo or the tail).
bool Verifier::route_fragile_wants() {
    const RouteResidentCfg& c = route_resident_cfg();
    // (under AUTO the tail runs the old any-stand-in rule with budget 0: its stand-ins are watched too)
    if (c.cuts_only) return true;   // (a row no stand-in moved is never cut)
    return c.fragile_on && (c.win_low > 0.0f || c.win_tail > 0.0f || c.auto_on);
}

// The top-1 minus top-2 gaps of the last window's rows 0..n-1 (the last stage holds the head's logits).
// top1 (optional): the rows' top-1 ids, read with the gaps.
bool Verifier::route_fragile_gaps(int n, float* out, int32_t* top1) {
    if (next_ != nullptr) return next_->route_fragile_gaps(n, out, top1);
    if (dyn_gap_ == nullptr || dyn_top1_ == nullptr || n < 1 || n > max_t_) return false;
    const OnDevice on(device_);
    if (cudaMemcpy(out, dyn_gap_, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (top1 != nullptr && cudaMemcpy(top1, dyn_top1_, (size_t) n * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

// The stand-ins' moves on rows 0..n-1, each stage's own layers summed over the chain (out is zeroed by the caller).
bool Verifier::route_fragile_shifts(int n, float* out) {
    if (n < 1 || n > max_t_) return false;
    std::vector<float> s((size_t) n);
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (v->row_shift_ == nullptr) return false;
        const OnDevice on(v->device_);
        if (cudaMemcpy(s.data(), v->row_shift_, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        for (int i = 0; i < n; ++i) out[i] += s[(size_t) i];
    }
    return true;
}

// Before a decode window: every stage's stand-in moves start at zero (the previous window was synced).
void Verifier::route_fragile_zero_shift() {
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (v->row_shift_ == nullptr) continue;
        const OnDevice on(v->device_);
        if (cudaMemset(v->row_shift_, 0, (size_t) v->max_t_ * sizeof(float)) != cudaSuccess) (void) cudaGetLastError();
    }
}

// The first close call among rows 0..n-1, or -1.  A row is a close call when a stand-in moved it (shift > 0) and its gap is below
// fragile_k * shift (a NaN gap counts as one).  Also counts this request's rows that a stand-in moved.
// Row 0 is never cut (a re-run would step the state twice), so the search is over rows 1..n-1.  Until k is set (STRATA_FRAGILE_K0, or learned
// from the first kFragileLearn windows: the ratios gap / shift of their moved rows 1.., k = their 10th percentile, no cut meanwhile) it
// returns -1.  The moved rows' shift and gap are sampled for the request's medians (route_fragile_take).
int Verifier::route_fragile_first(const float* gap, const float* shift, int n, bool* explore, bool* control, const uint8_t* eligible) {
    RouteResidentCfg& c = route_resident_cfg();
    // SPEC-recheck-gated step H2: the cut threshold is k_eff = m x k_safe (m: the tuned margin; the arm-1 candidate in a running margin test)
    const float k_eff = route_k_eff(c);
    if (explore != nullptr) *explore = false;
    if (control != nullptr) *control = false;
    if (!c.fragile_k_set) {
        for (int r = 1; r < n; ++r)
            if (shift[r] > 0.0f && gap[r] == gap[r]) c.fr_learn_ratio.push_back(gap[r] / shift[r]);
        if (++c.fr_learn_windows >= RouteResidentCfg::kFragileLearn) {
            std::vector<float> v = c.fr_learn_ratio;
            c.fr_learn_ratio.clear();
            c.fr_learn_ratio.shrink_to_fit();
            c.fragile_k_set = true;
            if (v.empty()) {
                std::fprintf(stderr, "strata serve: fragile recheck: k %.4f (no moved rows in the first %d windows: default kept)\n",
                             (double) c.fragile_k, RouteResidentCfg::kFragileLearn);
            } else {
                std::sort(v.begin(), v.end());
                const float p10 = v[v.size() / 10], p50 = v[v.size() / 2];
                c.fragile_k = std::min(50.0f, std::max(0.005f, p10));
                std::fprintf(stderr, "strata serve: fragile recheck: k from %lld rows: %.4f (ratio p10; p50 %.4f)\n",
                             (long long) v.size(), (double) c.fragile_k, (double) p50);
            }
            route_tune_write(c);   // the learned k is kept from now on (a restart skips the learning)
        }
    }
    int first = -1;
    for (int r = 0; r < n; ++r) {
        if (!(shift[r] > 0.0f)) continue;
        ++c.fr_moved;
        if (c.fr_samp_shift.size() < RouteResidentCfg::kFragileSamples && gap[r] == gap[r]) {
            c.fr_samp_shift.push_back(shift[r]);
            c.fr_samp_gap.push_back(gap[r]);
        }
        // SPEC-recheck-gated: a close call on a row the gate does not allow to be cut is skipped (and counted), not taken
        if (r >= 1 && c.fragile_k_set && !(gap[r] >= k_eff * shift[r])) {
            if (eligible != nullptr && !eligible[r]) ++c.gq.skipped;
            else if (first < 0) first = r;
        }
    }
    // Exploration (deterministic: every 16th eligible window, not a random draw): with no normal cut, the first moved row r >= 1 whose
    // ratio gap / shift is in [k, 8k) is an explore cut.  Rows with ratio below k would have been normal cuts, so they are not explored.
    if (c.fragile_k_set && c.fr_eligible++ % 16 == 0 && first < 0) {
        for (int r = 1; r < n && first < 0; ++r) {
            if (!(shift[r] > 0.0f)) continue;
            const float ratio = gap[r] / shift[r];
            if (ratio >= k_eff && ratio < 8.0f * k_eff && (eligible == nullptr || eligible[r])) first = r;   // the explore band of k_eff
        }
        if (first >= 0 && explore != nullptr) *explore = true;
    }
    // Noise control: every kCtrlEvery-th eligible window (k set) with no normal or explore cut re-checks its first accepted row r >= 1 that
    // no stand-in moved (shift 0; rows 0..n-1 are the accepted ones).
    // STRATA_FRAGILE_CTRL_EVERY > 0: a control window is decided before it runs (win_fctl: no move, every row unmoved, so the first row r >= 1
    // is taken); off (0): the old selection, every kCtrlEvery-th eligible window, which finds a row only when no stand-in moved one.
    if (c.fragile_k_set && first < 0 && (c.fr_ctrl_every > 0 ? c.win_fctl : ++c.fr_ctrl_win % RouteResidentCfg::kCtrlEvery == 0)) {
        first = route_ctrl_first_unmoved(shift, n);
        if (first >= 0 && control != nullptr) *control = true;
    }
    return first;
}

// A window is cut at its row r >= 1 (the caller keeps rows 0..r-1).  The row's stand-in token and its gap / shift wait for the exact
// decision of the same position: the next window's row 0, which runs with ranks < lo exact.
void Verifier::route_fragile_cut(float ratio, int32_t stand_top1, bool explore, bool control) {
    RouteResidentCfg& c = route_resident_cfg();
    ++c.fr_cuts;
    if (explore) ++c.fr_explore_cuts;
    c.auto_cut_arm = c.auto_win_arm;   // STRATA_ROUTE_BUDGET_AUTO: the cut window's arm; its exact successor is charged to it
    // SPEC-recheck-cheap change 4: a cut of a timed window (kinds 0 and 3, as route_auto_window times them) counts for its arm
    if (!control && c.win_kind != 1 && c.win_kind != 2) ++c.auto_cuts[c.auto_cut_arm];
    c.fragile_pend = true;
    c.fragile_pend_explore = explore;
    c.fragile_pend_control = control;
    c.fragile_pend_ratio = ratio;
    c.fragile_pend_tok = stand_top1;   // the stand-in window's top-1 id at the cut row (argmax, not the sampled token)
    c.fragile_exact = true;
}

// Stop re-check (generate.cpp's serve loop, after route_fragile_cut): the cut row's stand-in token is one of the model's stop ids (o.eos_ids,
// by id equality).  Counted apart in route_fragile_take; route_fragile_settle counts it kept when the exact run's top-1 agrees.
void Verifier::route_fragile_stop_cut() {
    RouteResidentCfg& c = route_resident_cfg();
    ++c.fr_stop_cuts;
    c.fragile_pend_stop = true;
}

bool Verifier::route_fragile_pending() { return route_resident_cfg().fragile_pend; }

// The exact decision of a pending cut row (the first output of the exact window that follows it): a flip is a changed top-1 id.
// The ring holds the last 200 re-checks of this process (normal and explore cuts).  Every 50 re-checks of this process (and only once the
// ring holds 50 of them, which the 50th does), k = 1.25 times the largest ratio of the flipped re-checks in the ring, clamped to
// [0.005, 50].  With no flip in the ring k stays as it is: k never shrinks without evidence.  A pinned k (STRATA_FRAGILE_K0) never moves.
void Verifier::route_fragile_settle(bool exact_ok, int32_t exact_top1) {
    RouteResidentCfg& c = route_resident_cfg();
    if (!c.fragile_pend) return;
    c.fragile_pend = false;
    const bool stop = c.fragile_pend_stop;   // a stop re-check (route_fragile_stop_cut): counted kept below when the exact top-1 agrees
    c.fragile_pend_stop = false;
    if (!exact_ok) return;   // the exact row was not read: no verdict
    // a flip compares the argmax ids (the stand-in window's top-1 of the cut row, the exact window's top-1 of row 0), not the sampled tokens
    const bool flipped = exact_top1 != c.fragile_pend_tok;
    if (stop && !flipped) ++c.fr_stop_kept;
    if (c.fragile_pend_control) {   // noise control: its own ring and counts, nothing else
        ++c.fr_ctrl_rc;
        if (flipped) ++c.fr_ctrl_fl;
        c.fr_ctrl[c.fr_ctrl_pos] = flipped;
        strata::core::gate::ctrl_add(c.gs, flipped);   // the persisted noise floor (the last kCtrlKeep control re-checks, cumulative counts)
        c.fr_ctrl_pos = (c.fr_ctrl_pos + 1) % RouteResidentCfg::kCtrlRing;
        if (c.fr_ctrl_n < RouteResidentCfg::kCtrlRing) ++c.fr_ctrl_n;
        return;
    }
    // SPEC-recheck-gated step H2: an explore cut's verdict counts for its arm (the margin test's quality veto: flipped or not)
    if (c.fragile_pend_explore) {
        ++c.auto_xrc[c.auto_cut_arm];
        if (flipped) ++c.auto_xfl[c.auto_cut_arm];
    }
    ++c.fragile_rechecks;
    if (flipped) {
        ++c.fragile_flips;
        ++c.fr_flips;
    }
    // STRATA_FRAGILE_BRAKE / AUTO quality: the request's counts, and the counts of the arm of the cut window (auto_cut_arm)
    ++c.req_rc;
    ++c.auto_rc[c.auto_cut_arm];
    if (flipped) {
        ++c.req_fl;
        ++c.req_fl_all;
        ++c.auto_fl[c.auto_cut_arm];
        if (c.rollback_on) {   // STRATA_ROLLBACK: where the flip is (route_fragile_pos), for the brake's evidence and the rewind
            c.req_flip_pos.push_back(c.fragile_pend_pos);
            if ((int) c.req_flip_pos.size() > RouteResidentCfg::kFlipPosCap) c.req_flip_pos.erase(c.req_flip_pos.begin());
        }
    }
    double flip_lo = 0.0, flip_hi = 0.0, tok_lo = 0.0, tok_hi = 0.0, ctrl_lo = 0.0, ctrl_hi = 0.0;
    route_wilson90(c.req_fl, c.req_rc, flip_lo, flip_hi);
    route_wilson90(c.req_fl, c.req_tok, tok_lo, tok_hi);
    route_ctrl_bounds(c.fr_ctrl, c.fr_ctrl_n, ctrl_lo, ctrl_hi);   // the noise floor: the re-check flips must exceed it too
    const bool by_recheck = c.req_rc >= RouteResidentCfg::kBrakeMin && flip_lo > std::max(0.2, ctrl_hi);
    const bool by_token = c.req_tok >= RouteResidentCfg::kBrakeTokMin && c.req_fl >= RouteResidentCfg::kBrakeFlips && tok_lo > 0.01;
    // STRATA_ROLLBACK: the fast brake - >= kBrakeFlips flips within the last kRecentTok committed tokens (their positions in req_flip_pos)
    int n_recent = 0;
    if (c.rollback_on)
        for (long long q : c.req_flip_pos)
            if (q >= c.gen_now - RouteResidentCfg::kRecentTok) ++n_recent;
    const bool by_recent = c.rollback_on && n_recent >= RouteResidentCfg::kBrakeFlips;
    if (c.brake_on && c.req_b > 0.0f && (by_recheck || by_token || by_recent)) {
        const float old = c.req_b;
        // the class's clean level L (0 = none yet): the brake stops at L, unless the request already runs at L (it flipped there: not clean)
        const float known = (float) c.cls_clean[(size_t) c.req_class];
        const bool at_known = known > 0.0f && old <= known;
        float cut = old * 0.5f;
        if (known > 0.0f && !at_known) cut = std::max(known, cut);
        c.req_b = cut < 0.01f ? 0.0f : cut;
        if (at_known) c.cls_clean[(size_t) c.req_class] = (double) c.req_b;   // the known-clean level flipped: it was not clean
        ++c.req_brakes;
        std::fprintf(stderr, "strata serve: stand-in brake: budget %.3f -> %.3f (%lld of %lld re-checks flipped, %lld flips in %lld tokens, %s)\n",
                     (double) old, (double) c.req_b, c.req_fl, c.req_rc, c.req_fl, c.req_tok,
                     by_recent && !by_token && !by_recheck ? "per 64 tokens" : by_token ? "per token" : "per re-check");
        if (c.rollback_on) {   // the evidence for the caller's rewind: the flips since the last brake, or the recent ones for the fast brake
            const bool recent_only = by_recent && !by_token && !by_recheck;
            long long first = -1, last = -1;
            for (long long q : c.req_flip_pos) {
                if (recent_only && q < c.gen_now - RouteResidentCfg::kRecentTok) continue;
                if (first < 0 || q < first) first = q;
                if (q > last) last = q;
            }
            c.brake_first = first;
            c.brake_last = last;
            c.brake_old = old;
            c.brake_new = c.req_b;
            ++c.brake_seq;
            c.req_flip_pos.clear();
        }
        c.req_rc = 0;
        c.req_fl = 0;
        c.req_tok = 0;
    }
    c.fr_ratio[c.fr_pos] = c.fragile_pend_ratio;
    c.fr_flip[c.fr_pos] = flipped;
    c.fr_explore[c.fr_pos] = c.fragile_pend_explore;
    c.fr_pos = (c.fr_pos + 1) % RouteResidentCfg::kFragileRing;
    if (c.fr_n < RouteResidentCfg::kFragileRing) ++c.fr_n;
    ++c.fr_session;
    if (c.fragile_k_pinned || c.fr_session < 50 || c.fr_session % 50 != 0) return;
    // SPEC-recheck-gated step H1: k_safe from the evidence above the noise floor (k_evidence: the largest flipped ratio whose entries
    // at or above it have a Wilson lower bound above the control's upper bound); with no such evidence and a full ring, half of the old k
    double kctrl_lo = 0.0, kctrl_hi = 0.0;
    route_ctrl_bounds(c.fr_ctrl, c.fr_ctrl_n, kctrl_lo, kctrl_hi);
    const strata::core::gate::KEvidence ev = strata::core::gate::k_evidence(c.fr_ratio, c.fr_flip, c.fr_n, kctrl_hi);
    const float old = c.fragile_k;
    float target = strata::core::gate::k_target(ev, c.fr_n, old, c.fr_ctrl_n);   // (8 Nov: lowering needs measured noise)
    // a step is bounded: up to 1.5 times the old k, down to 0.5 times it
    if (target > old) target = std::min(target, 1.5f * old);
    if (target < old) target = std::max(target, 0.5f * old);
    c.fragile_k = target;
    // H3: the k line with the base k_safe, r*, n_t, f_t and the control's upper bound
    if (c.fragile_k != old) {
        if (ev.found)
            std::fprintf(stderr, "strata serve: fragile recheck (APPLY mode %s): k %.3f (base k_safe %.3f (r* %.3f, n_t %lld, f_t %lld; control upper bound %.3f over %d "
                         "control re-checks); %lld rechecks, %lld flips in all)\n",
                         subfit_mode_text(c),
                         (double) c.fragile_k, (double) c.fragile_k, ev.r_star, ev.n_t, ev.f_t, kctrl_hi, c.fr_ctrl_n, c.fragile_rechecks, c.fragile_flips);
        else
            std::fprintf(stderr, "strata serve: fragile recheck (APPLY mode %s): k %.3f (no flip above the control's noise (upper bound %.3f over %d control "
                         "re-checks): k lowered by half; %lld rechecks)\n",
                         subfit_mode_text(c),
                         (double) c.fragile_k, kctrl_hi, c.fr_ctrl_n, c.fragile_rechecks);
        route_tune_write(c);
    }
}

// A non-merged decode window's commit: this request's committed tokens (the brake's flips per token; route_fragile_settle).
void Verifier::route_req_commit(int n_keep) {
    RouteResidentCfg& c = route_resident_cfg();
    c.req_tok += n_keep;
    c.req_tok_all += n_keep;
}

// STRATA_FRAGILE_BRAKE, at a request's end: its size class learns.  A request that braked lowers the class's start s (x 0.8, at least 0.05).
// A clean one (>= kBrakeTokMin = 100 committed tokens and a Wilson 90% upper bound of its flips per token <= 0.01) raises s (x 1.1, at most
// 1.0) and its clean level L to the req_b it ended at (when higher).  Then the file is written.
void Verifier::route_class_end() {
    RouteResidentCfg& c = route_resident_cfg();
    if (!c.brake_on) return;
    const size_t k = (size_t) c.req_class;
    c.cls_seen[k] = true;
    double lo = 0.0, hi = 0.0;
    route_wilson90(c.req_fl_all, c.req_tok_all, lo, hi);
    const bool clean = c.req_tok_all >= RouteResidentCfg::kBrakeTokMin && hi <= 0.01;
    if (c.req_brakes > 0) c.cls_start[k] = std::max(0.05f, 0.8f * c.cls_start[k]);
    if (clean) {
        c.cls_start[k] = std::min(1.0f, 1.1f * c.cls_start[k]);
        c.cls_clean[k] = std::max(c.cls_clean[k], (double) c.req_b);
    }
    route_tune_write(c);
}

// The request's size class, its start fraction and its clean level (after route_class_end), for the stats line.
void Verifier::route_class_state(int& cls, float& start, float& clean) {
    const RouteResidentCfg& c = route_resident_cfg();
    cls = c.req_class;
    start = c.cls_start[(size_t) c.req_class];
    clean = (float) c.cls_clean[(size_t) c.req_class];
}

// This request's cuts, rows moved by stand-ins, flipped re-decisions and k; false when the switch is off.  Takes and resets the counts.
bool Verifier::route_fragile_take(long long& cuts, long long& explores, long long& moved, long long& flips, float& k, float& med_shift,
                                  float& med_gap, float& req_b, long long& brakes, long long& ctrl_rc, long long& ctrl_fl, long long& stop_cuts,
                                  long long& stop_kept) {
    RouteResidentCfg& c = route_resident_cfg();
    if (!c.cuts()) return false;
    cuts = c.fr_cuts;
    explores = c.fr_explore_cuts;
    moved = c.fr_moved;
    flips = c.fr_flips;
    ctrl_rc = c.fr_ctrl_rc;   // this request's noise control re-checks and their flips
    ctrl_fl = c.fr_ctrl_fl;
    c.fr_ctrl_rc = 0;
    c.fr_ctrl_fl = 0;
    stop_cuts = c.fr_stop_cuts;   // this request's stop re-checks, and those kept (the exact top-1 agreed)
    stop_kept = c.fr_stop_kept;
    c.fr_stop_cuts = 0;
    c.fr_stop_kept = 0;
    k = c.fragile_k;
    req_b = c.req_b;   // this request's budget at its end, and its brakes (not reset here: route_budget_begin resets them)
    brakes = c.req_brakes;
    // the medians of the moved rows' stand-in shift and gap (this request's samples; diagnosis)
    auto median = [](std::vector<float>& v) -> float {
        if (v.empty()) return 0.0f;
        std::nth_element(v.begin(), v.begin() + (long) v.size() / 2, v.end());
        return v[v.size() / 2];
    };
    med_shift = median(c.fr_samp_shift);
    med_gap = median(c.fr_samp_gap);
    c.fr_samp_shift.clear();
    c.fr_samp_gap.clear();
    c.fr_cuts = 0;
    c.fr_explore_cuts = 0;
    c.fr_moved = 0;
    c.fr_flips = 0;
    return true;
}

void Verifier::route_budget_after(int n_keep) {
    if (next_ != nullptr) return next_->route_budget_after(n_keep);   // the last stage holds the head's logits
    RouteResidentCfg& c = route_resident_cfg();
    if (!c.dyn_on) return;
    bool close = false;   // any kept row with gap < gap_min (or NaN: no comparison holds) makes the next window a close one
    if (dyn_gap_ == nullptr || n_keep < 1 || n_keep > max_t_) {
        close = true;
    } else {
        std::vector<float> gap((size_t) n_keep);
        const OnDevice on(device_);
        if (cudaMemcpy(gap.data(), dyn_gap_, (size_t) n_keep * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();
            close = true;
        } else {
            for (const float g : gap)
                if (!(g >= c.dyn_gap)) close = true;
        }
    }
    c.dyn_cur_hi = !close;
    strata::kernels::route_cfg_set_budget((c.dyn_cur_hi ? c.dyn_hi : c.dyn_lo) * c.req_mult);   // S14: x this request's factor
}

// S14: the per-request stand-in strictness (serve GEN keys standin_floor / standin_mult; generate.cpp applies and restores it).  The floor is
// the same host value the kernels read (route_cfg_set_floor), so the stand-in rules, the look-ahead's tail read and the brake all see it.
Verifier::StandinSetting Verifier::standin_setting() {
    const RouteResidentCfg& c = route_resident_cfg();
    return StandinSetting{c.lo, c.req_mult};
}
void Verifier::set_standin_setting(StandinSetting s) {
    RouteResidentCfg& c = route_resident_cfg();
    // a floor above the model's last rank means no stand-in at all (ranks 0..hi): clamped there, as the brake does
    const int fl = std::max(0, std::min(s.floor, strata::core::clamp_rank(c.hi) + 1));
    c.lo = fl;
    c.req_mult = std::max(0.0f, s.mult);
    strata::kernels::route_cfg_set_floor(fl);
}

bool Verifier::route_budget_take(long long& n_hi, long long& n_lo, float& b_hi, float& b_lo, float& gap_min) {
    RouteResidentCfg& c = route_resident_cfg();
    if (!c.dyn_on) return false;
    n_hi = c.dyn_n_hi;
    n_lo = c.dyn_n_lo;
    b_hi = c.dyn_hi;
    b_lo = c.dyn_lo;
    gap_min = c.dyn_gap;
    c.dyn_n_hi = 0;
    c.dyn_n_lo = 0;
    return true;
}

// STRATA_ROUTE_BUDGET_AUTO (see RouteResidentCfg): the interleaved test.  The helpers below run between windows, under the decode loop.
namespace {
float auto_clamp_b(double b) { return std::min(4.0f, std::max(0.02f, (float) b)); }

// The decode budget of an arm's window: the base arm runs at the request's req_b, the candidate at req_b * s^d (clamped; 0 stays 0).
// A mask test runs both arms at req_b.
float route_auto_arm_b(const RouteResidentCfg& c, int arm) {
    if (arm == 0 || c.req_b <= 0.0f || c.auto_mask || c.auto_kind != tune::Budget) return c.req_b;   // (step G: cap and prefetch tests too)
    return auto_clamp_b((double) c.req_b * std::pow((double) c.auto_step, (double) c.auto_dir));
}

// Clears the running test's arms (counts and times) and starts it.
void auto_reset_arms(RouteResidentCfg& c) {
    c.auto_n[0] = c.auto_n[1] = 0;
    c.auto_tok[0] = c.auto_tok[1] = 0;
    c.auto_secs[0] = c.auto_secs[1] = 0.0;
    c.auto_rc[0] = c.auto_rc[1] = 0;
    c.auto_fl[0] = c.auto_fl[1] = 0;
    c.auto_cuts[0] = c.auto_cuts[1] = 0;
    c.auto_xrc[0] = c.auto_xrc[1] = 0;   // step H2: the margin test's explore cuts per arm
    c.auto_xfl[0] = c.auto_xfl[1] = 0;
    c.auto_runs = 0;
    c.auto_run_left = 0;
    c.auto_testing = true;
    c.auto_pair = paired::PairStats();
    c.auto_pt_tok[0] = c.auto_pt_tok[1] = 0.0;
    c.auto_pt_secs[0] = c.auto_pt_secs[1] = 0.0;
    c.auto_pair_ready = false;
}

// Starts a budget test of direction d at the base b.
void auto_begin_test(RouteResidentCfg& c, int d) {
    c.auto_dir = d;
    c.auto_cand_b = auto_clamp_b((double) c.auto_b * std::pow((double) c.auto_step, (double) d));
    c.auto_mask = false;
    auto_reset_arms(c);
}

// A direction whose candidate clamps to the base (b at a bound) is not tested: it counts as a loss at once.
void auto_next_stage(RouteResidentCfg& c, bool won, int d) {
    if (won) c.auto_b = c.auto_cand_b;
    paired::DirState ds{c.auto_first, c.auto_stage};   // a win tests the winning direction first; a keep the other one (paired_test.hpp)
    ds.update(won, d);
    c.auto_first = ds.first;
    c.auto_stage = ds.stage;
}

// The next scheduled window's arm: runs of kAutoRun windows; run r is arm (r % 2) ^ ((r / 2) % 2), so each pair of runs alternates which arm is first.
// SPEC-recheck-gated step G: the rotation's next kind after `k` (tune_steps.hpp: budget -> mask -> cap -> prefetch -> budget).
static int rot_next(const RouteResidentCfg& c, int k) { return tune::next_kind(k, mask_learn_env(), c.tune_cap_on, c.tune_pf_on, c.tune_k_on); }

// SPEC-recheck-gated step H2: a margin test: the candidate m x step^d of its direction (paired::DirState, the step state of the tune); at a
// bound, a loss at once (no test, false).
static bool k_test_begin(RouteResidentCfg& c) {
    auto& t = c.gs.tune;
    paired::DirState ds{t.k_first, t.k_stage};
    const int d = ds.dir();
    double cand = 0.0;
    if (!tune::k_mult_candidate(t.k_mult, (double) t.k_step, d, cand)) {
        ds.update(false, d);
        t.k_first = ds.first;
        t.k_stage = ds.stage;
        return false;
    }
    c.auto_k_cand = cand;
    c.auto_kind = tune::KMult;
    c.auto_mask = false;
    c.auto_dir = d;
    auto_reset_arms(c);
    return true;
}

// A cap test: the candidate of its direction (paired::DirState); a candidate at the bound is a loss at once (no test, false).
static bool cap_test_begin(RouteResidentCfg& c) {
    auto& t = c.gs.tune;
    paired::DirState ds{t.cap_first, t.cap_stage};
    const int d = ds.dir();
    double cu = 0.0, cn = 0.0;
    if (!tune::cap_candidate(t.cap_unc, t.cap_none, (double) t.cap_step, d, cu, cn)) {
        ds.update(false, d);
        t.cap_first = ds.first;
        t.cap_stage = ds.stage;
        return false;
    }
    c.auto_cap_cu = cu;
    c.auto_cap_cn = cn;
    c.auto_kind = tune::Cap;
    c.auto_mask = false;
    c.auto_dir = d;
    auto_reset_arms(c);
    return true;
}

// A prefetch test: the candidate count of its direction; at a bound, a loss at once (no test, false).
static bool pf_test_begin(RouteResidentCfg& c) {
    auto& t = c.gs.tune;
    paired::DirState ds{t.pf_first, t.pf_stage};
    const int d = ds.dir();
    long long cand = 0;
    if (!tune::prefetch_candidate(t.prefetch, d, cand)) {
        ds.update(false, d);
        t.pf_first = ds.first;
        t.pf_stage = ds.stage;
        return false;
    }
    c.auto_pf_cand = cand;
    c.auto_kind = tune::Prefetch;
    c.auto_mask = false;
    c.auto_dir = d;
    auto_reset_arms(c);
    return true;
}

void route_auto_schedule(RouteResidentCfg& c) {
    while (!c.auto_testing) {
        const int k = c.auto_next_kind;
        // SPEC-recheck-gated step G / STRATA_MASK=learn: the rotation's mask, cap and prefetch tests start when they can; else the rotation moves on
        if (k == tune::Mask) {
            if (c.auto_mask_ok && mask_test_begin()) {
                c.auto_kind = tune::Mask;
                c.auto_mask = true;
                auto_reset_arms(c);
                break;
            }
            c.auto_next_kind = rot_next(c, k);
            continue;
        }
        if (k == tune::Cap || k == tune::Prefetch || k == tune::KMult) {
            const bool started = k == tune::Cap ? cap_test_begin(c) : k == tune::Prefetch ? pf_test_begin(c) : k_test_begin(c);
            if (started) break;
            c.auto_next_kind = rot_next(c, k);
            continue;
        }
        c.auto_kind = tune::Budget;
        const int d = c.auto_stage == 0 ? c.auto_first : -c.auto_first;
        const double cand = auto_clamp_b((double) c.auto_b * std::pow((double) c.auto_step, (double) d));
        // the learned ceiling (b_clean; 2 x the start while none is learned): a candidate above it is not tested (a loss)
        const double ceiling = c.b_clean > 0.0 ? 2.0 * c.b_clean : 2.0 * (double) c.auto_b0;
        if (cand != c.auto_b && !(cand > c.auto_b && cand > ceiling)) {
            auto_begin_test(c, d);
        } else {
            auto_next_stage(c, false, d);   // clamped to the base: nothing to test
        }
    }
    if (c.auto_run_left == 0) {
        c.auto_run_arm = (int) ((c.auto_runs % 2) ^ ((c.auto_runs / 2) % 2));
        ++c.auto_runs;
        c.auto_run_left = RouteResidentCfg::kAutoRun;
    }
    --c.auto_run_left;
    c.auto_win_arm = c.auto_run_arm;
    c.auto_win_sched = true;
}

// Each pair block (one run per arm) is one sample: d = ln(rate_cand / rate_base) of the block (a block with no committed tokens or no time
// is no sample).  The look is paired::decide: quality first (the veto: the candidate's flips per committed token, paired::quality_veto, with
// >= kAutoTokMin tokens per arm, ends the test as a keep), then the sequential rule (move / keep / continue at the cap).
// A completed test whose candidate had <= 0.5 flips per 100 tokens over >= kCleanTok tokens raises b_clean (the ceiling) to its budget.
void route_auto_test_done(RouteResidentCfg& c, bool won, paired::Reason why);
// SPEC-recheck-cheap change 4: cuts per 100 committed tokens of an arm (0 with no tokens)
double cut_per_100(long long cuts, long long tok) { return tok > 0 ? 100.0 * (double) cuts / (double) tok : 0.0; }
const char* auto_reason_name(paired::Reason why) {
    switch (why) {
        case paired::Reason::Move: return "move";
        case paired::Reason::BelowDelta: return "keep: below the minimum effect";
        case paired::Reason::Cap: return "keep: pair cap";
        case paired::Reason::Quality: return "keep: quality";
        case paired::Reason::Cuts: return "keep: cuts";
        default: return "keep";
    }
}

// The pair block that just ended: one more sample, then the look.
void route_auto_pair_done(RouteResidentCfg& c) {
    c.auto_pair_ready = false;
    double d = 0.0;
    if (paired::pair_diff(c.auto_pt_tok[0], c.auto_pt_secs[0], c.auto_pt_tok[1], c.auto_pt_secs[1], d)) c.auto_pair.add(d);
    c.auto_pt_tok[0] = c.auto_pt_tok[1] = 0.0;
    c.auto_pt_secs[0] = c.auto_pt_secs[1] = 0.0;
    bool blocked = paired::quality_veto(c.auto_fl[0], c.auto_tok[0], c.auto_fl[1], c.auto_tok[1], RouteResidentCfg::kAutoTokMin,
                                        RouteResidentCfg::kBrakeFlips);
    // SPEC-recheck-gated step H2: the margin test's quality veto is the explore cuts' flips (speed alone never passes the veto)
    if (c.auto_kind == tune::KMult) {
        double kc_lo = 0.0, kc_hi = 0.0;
        route_ctrl_bounds(c.fr_ctrl, c.fr_ctrl_n, kc_lo, kc_hi);
        blocked = blocked || tune::explore_veto(c.auto_xfl[0], c.auto_xrc[0], c.auto_xfl[1], c.auto_xrc[1], kc_hi, RouteResidentCfg::kExploreMinRc);
    }
    // SPEC-recheck-cheap change 4: the candidate's cuts per token (Wilson 90%) against twice the base's: no move (reason "cuts")
    const bool cut_blocked = paired::cut_veto(c.auto_cuts[0], c.auto_tok[0], c.auto_cuts[1], c.auto_tok[1], RouteResidentCfg::kAutoTokMin);
    const paired::Rule rule = c.auto_mask ? paired::mask_rule(c.auto_min_effect) : paired::budget_rule(c.auto_min_effect);
    paired::Reason why = paired::Reason::None;
    const paired::Verdict v = paired::decide(c.auto_pair, rule, blocked, &why, cut_blocked);
    if (v != paired::Verdict::Continue) route_auto_test_done(c, v == paired::Verdict::Move, why);
}

// SPEC-recheck-gated step G: the end of a cap or a prefetch test.  Same arms, same rule, same veto and cut guard as the budget test; a move
// takes the candidate (the cap's ratio unc / none is kept), the step and direction states move as the budget's do, and the values are saved.
static void tune_test_done(RouteResidentCfg& c, bool won, paired::Reason why) {
    auto& t = c.gs.tune;
    const int d = c.auto_dir;
    const double sb = c.auto_secs[0] > 0.0 ? (double) c.auto_tok[0] / c.auto_secs[0] : 0.0;
    const double sc = c.auto_secs[1] > 0.0 ? (double) c.auto_tok[1] / c.auto_secs[1] : 0.0;
    const double pb = c.auto_tok[0] > 0 ? (double) c.auto_fl[0] / (double) c.auto_tok[0] : 0.0;
    const double pc = c.auto_tok[1] > 0 ? (double) c.auto_fl[1] / (double) c.auto_tok[1] : 0.0;
    const long long pairs = c.auto_pair.n;
    const double pmean = c.auto_pair.mean, pse = c.auto_pair.se();
    if (c.auto_kind == tune::Cap) {
        std::fprintf(stderr, "strata serve: auto cap test %.3f/%.3f vs %.3f/%.3f (unc/none): pairs %lld, mean d %+.4f (se %.4f), -> %s (%s); "
                     "%.1f vs %.1f tok/s over %d+%d windows; flips/100 tok %.2f vs %.2f; cuts %lld vs %lld\n",
                     c.auto_cap_cu, c.auto_cap_cn, t.cap_unc, t.cap_none, pairs, pmean, pse, won ? "move" : "keep", auto_reason_name(why), sc, sb,
                     (int) c.auto_n[1], (int) c.auto_n[0], 100.0 * pc, 100.0 * pb, c.auto_cuts[1], c.auto_cuts[0]);
        paired::BudgetStep bs{t.cap_step, t.cap_last_win};
        bs.update(won, d);
        t.cap_step = bs.step;
        t.cap_last_win = bs.last_win;
        paired::DirState ds{t.cap_first, t.cap_stage};
        ds.update(won, d);
        t.cap_first = ds.first;
        t.cap_stage = ds.stage;
        if (won) {
            t.cap_unc = c.auto_cap_cu;
            t.cap_none = c.auto_cap_cn;
        }
        t.set = true;
        c.auto_next_kind = rot_next(c, tune::Cap);
    } else if (c.auto_kind == tune::KMult) {
        // SPEC-recheck-gated step H3: "auto k test m a vs b (k_eff x vs y): pairs N, mean d ..., explore flips f/n vs f/n, -> move|keep (reason)"
        std::fprintf(stderr, "strata serve: auto k test m %.3f vs %.3f (k_eff %.4f vs %.4f): pairs %lld, mean d %+.4f (se %.4f), "
                     "explore flips %lld/%lld vs %lld/%lld, -> %s (%s); %.1f vs %.1f tok/s over %d+%d windows\n",
                     c.auto_k_cand, t.k_mult, c.auto_k_cand * (double) c.fragile_k, t.k_mult * (double) c.fragile_k, pairs, pmean, pse,
                     c.auto_xfl[1], c.auto_xrc[1], c.auto_xfl[0], c.auto_xrc[0], won ? "move" : "keep", auto_reason_name(why), sc, sb,
                     (int) c.auto_n[1], (int) c.auto_n[0]);
        paired::BudgetStep bs{t.k_step, t.k_last_win};
        bs.update(won, d);
        t.k_step = bs.step;
        t.k_last_win = bs.last_win;
        paired::DirState ds{t.k_first, t.k_stage};
        ds.update(won, d);
        t.k_first = ds.first;
        t.k_stage = ds.stage;
        if (won) t.k_mult = c.auto_k_cand;
        t.set = true;
        c.auto_next_kind = rot_next(c, tune::KMult);
    } else {
        std::fprintf(stderr, "strata serve: auto prefetch test %lld vs %lld: pairs %lld, mean d %+.4f (se %.4f), -> %s (%s); "
                     "%.1f vs %.1f tok/s over %d+%d windows; flips/100 tok %.2f vs %.2f; cuts %lld vs %lld\n",
                     (long long) c.auto_pf_cand, t.prefetch, pairs, pmean, pse, won ? "move" : "keep", auto_reason_name(why), sc, sb,
                     (int) c.auto_n[1], (int) c.auto_n[0], 100.0 * pc, 100.0 * pb, c.auto_cuts[1], c.auto_cuts[0]);
        paired::DirState ds{t.pf_first, t.pf_stage};
        ds.update(won, d);
        t.pf_first = ds.first;
        t.pf_stage = ds.stage;
        if (won) t.prefetch = c.auto_pf_cand;
        t.set = true;
        c.auto_next_kind = rot_next(c, tune::Prefetch);
    }
    c.auto_kind = tune::Budget;
    c.auto_mask = false;
    c.auto_testing = false;
    route_tune_write(c);
}

void route_auto_test_done(RouteResidentCfg& c, bool won, paired::Reason why) {
    if (c.auto_kind == tune::Cap || c.auto_kind == tune::Prefetch || c.auto_kind == tune::KMult) {
        tune_test_done(c, won, why);
        return;
    }
    const int d = c.auto_dir;
    const double sb = c.auto_secs[0] > 0.0 ? (double) c.auto_tok[0] / c.auto_secs[0] : 0.0;
    const double sc = c.auto_secs[1] > 0.0 ? (double) c.auto_tok[1] / c.auto_secs[1] : 0.0;
    const double fb = c.auto_rc[0] > 0 ? (double) c.auto_fl[0] / (double) c.auto_rc[0] : 0.0;
    const double fc = c.auto_rc[1] > 0 ? (double) c.auto_fl[1] / (double) c.auto_rc[1] : 0.0;
    const double pb = c.auto_tok[0] > 0 ? (double) c.auto_fl[0] / (double) c.auto_tok[0] : 0.0;   // flips per committed token
    const double pc = c.auto_tok[1] > 0 ? (double) c.auto_fl[1] / (double) c.auto_tok[1] : 0.0;
    const long long pairs = c.auto_pair.n;
    const double pmean = c.auto_pair.mean, pse = c.auto_pair.se();
    if (c.auto_mask) {   // STRATA_MASK=learn: a mask test decides the mask's (p, g); no budget state moves
        double pg[4] = {0.0, 0.0, 0.0, 0.0};
        const bool moved = mask_test_end(won, pg);
        std::fprintf(stderr, "strata serve: auto mask test (%.3f,%.3f) vs (%.3f,%.3f): pairs %lld, mean d %+.4f (se %.4f), -> %s (%s); "
                     "%.1f vs %.1f tok/s over %d+%d windows -> (%.3f,%.3f); flip rate %.3f vs %.3f (%lld vs %lld re-checks); flips/100 tok %.2f vs %.2f; "
                     "cuts %lld vs %lld (%.1f vs %.1f /100 tok)\n",
                     pg[2], pg[3], pg[0], pg[1], pairs, pmean, pse, moved ? "move" : "keep", auto_reason_name(why), sc, sb,
                     (int) c.auto_n[1], (int) c.auto_n[0], moved ? pg[2] : pg[0], moved ? pg[3] : pg[1], fc, fb, c.auto_rc[1], c.auto_rc[0],
                     100.0 * pc, 100.0 * pb, c.auto_cuts[1], c.auto_cuts[0], cut_per_100(c.auto_cuts[1], c.auto_tok[1]),
                     cut_per_100(c.auto_cuts[0], c.auto_tok[0]));
        c.auto_mask = false;
        c.auto_kind = tune::Budget;
        c.auto_next_kind = rot_next(c, tune::Mask);   // step G: the rotation's next kind (cap, prefetch or budget)
        c.auto_testing = false;
        return;
    }
    if (c.auto_tok[1] >= RouteResidentCfg::kCleanTok && 100.0 * (double) c.auto_fl[1] <= 0.5 * (double) c.auto_tok[1]
        && (double) c.auto_cand_b > c.b_clean)
        c.b_clean = (double) c.auto_cand_b;
    const float b_old = c.auto_b, cand = c.auto_cand_b, step = c.auto_step;   // step: the factor this test's candidate used
    paired::BudgetStep bs{c.auto_step, c.auto_last_win};   // the step (paired_test.hpp): a win in the same direction grows it, a keep shrinks it
    bs.update(won, d);
    c.auto_step = bs.step;
    c.auto_last_win = bs.last_win;
    auto_next_stage(c, won, d);
    std::fprintf(stderr, "strata serve: auto budget test %.3f vs %.3f: pairs %lld, mean d %+.4f (se %.4f), -> %s (%s); "
                 "%.1f vs %.1f tok/s over %d+%d windows step %.2f -> %.3f; flip rate %.3f vs %.3f (%lld vs %lld re-checks); flips/100 tok %.2f vs %.2f; "
                 "cuts %lld vs %lld (%.1f vs %.1f /100 tok)\n",
                 (double) cand, (double) b_old, pairs, pmean, pse, won ? "move" : "keep", auto_reason_name(why), sc, sb,
                 (int) c.auto_n[1], (int) c.auto_n[0], (double) step, (double) c.auto_b, fc, fb, c.auto_rc[1], c.auto_rc[0], 100.0 * pc, 100.0 * pb,
                 c.auto_cuts[1], c.auto_cuts[0], cut_per_100(c.auto_cuts[1], c.auto_tok[1]), cut_per_100(c.auto_cuts[0], c.auto_tok[0]));
    c.auto_testing = false;
    ++c.auto_tests;
    ++c.auto_tests_take;
    c.auto_kind = tune::Budget;
    c.auto_next_kind = rot_next(c, tune::Budget);   // step G: the rotation's next kind (mask when on, else cap, prefetch, budget)
    route_tune_write(c);
}
}  // namespace

bool Verifier::route_auto_on() { return route_resident_cfg().auto_on; }

// One non-merged decode window's commit.  Its wall time: from its ver.run start, or, when the previous window was the same request, from
// that window's end (the loop's own work between the windows counts; the gap between two requests does not).  The window's time and
// tokens go to the arm that ran it (auto_win_arm).  A pair block that ended is decided once no cut is pending.
void Verifier::route_auto_window(int n_keep, std::chrono::steady_clock::time_point start, std::chrono::steady_clock::time_point end) {
    RouteResidentCfg& c = route_resident_cfg();
    if (!c.auto_on) return;
    const bool same = c.auto_have_last && c.auto_last_req == c.auto_req;
    const std::chrono::steady_clock::time_point seg = same ? c.auto_last_end : start;
    const int arm = c.auto_win_arm;
    double dt = 0.0;
    if (end > seg) dt = std::chrono::duration<double>(end - seg).count();
    // a control window (win_kind 1 fragile, 2 mask: stand-in or mask moves off, slower or faster by design) is not either arm's speed:
    // its time and tokens are left out of the test, while the run bookkeeping below still counts it
    if (c.win_kind != 1 && c.win_kind != 2) {
        c.auto_secs[arm] += dt;
        c.auto_pt_secs[arm] += dt;
        c.auto_tok[arm] += n_keep;
        c.auto_pt_tok[arm] += n_keep;
    }
    c.auto_last_end = end;
    c.auto_last_req = c.auto_req;
    c.auto_have_last = true;
    if (c.auto_win_sched) {
        ++c.auto_n[arm];
        // the second run of a pair block (runs 2k, 2k+1: one run per arm) ended
        if (c.auto_run_left == 0 && (c.auto_runs - 1) % 2 == 1) c.auto_pair_ready = true;
    }
    if (c.auto_testing && c.auto_pair_ready && !c.fragile_exact) route_auto_pair_done(c);
}

// The AUTO budget and the tests finished since the last call (false when the switch is off).
bool Verifier::route_auto_take(float& budget, long long& tests) {
    RouteResidentCfg& c = route_resident_cfg();
    if (!c.auto_on) return false;
    budget = c.auto_b;
    tests = c.auto_tests_take;
    c.auto_tests_take = 0;
    return true;
}

bool Verifier::commit(int n_keep, std::string& err) {
#if defined(STRATA_GPU_METAL)
    return strata::metal_engine::window_commit(metal_, n_keep, err);
#endif
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
    const Clock::time_point t0 = Clock::now();
    if (g_dbg_sums && h_dbg_ != nullptr) {   // the window is finished (its outputs were read): one line of checksums per window
        static FILE* dbg_f = [] { const char* f = std::getenv("STRATA_DBG_SUMS_FILE"); return f != nullptr && *f ? std::fopen(f, "a") : nullptr; }();
        if (dbg_f != nullptr) {
            std::fprintf(dbg_f, "W pos0=%lld T=%d keep=%d", (long long) dbg_pos0_, dbg_T_, n_keep);
            std::fprintf(dbg_f, " tok=");
            for (int t = 0; t < dbg_T_; ++t) std::fprintf(dbg_f, "%d%s", (int) h_tok_[t], t + 1 < dbg_T_ ? "," : "");
            for (int64_t l = 0; l < g_->n_layers; ++l)
                for (int st = 0; st < 2; ++st) {
                    std::fprintf(dbg_f, " L%lld.%d:", (long long) l, st);
                    for (int t = 0; t < dbg_T_; ++t)
                        std::fprintf(dbg_f, "%llx%s", (unsigned long long) h_dbg_[((size_t) l * 2 + st) * max_t_ + t], t + 1 < dbg_T_ ? "," : "");
                }
            std::fprintf(dbg_f, "\n");
            std::fflush(dbg_f);
        }
    }
    h_commit_[0] = n_keep;
    h_commit_[1] = n_keep - 1;
    for (int t = 0; t < max_t_; ++t) h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    if (last_t_ == 1 && !always_publish_ && !g_qfuse() && one_token_self_commit()) {
        // a one-token window has advanced the state itself (record_window; with STRATA_QFUSE=1 it does not, see window_self_commits): no commit graph
    } else {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        // STRATA_COMMIT_TIMING=1 (measurement only): the commit graph's GPU time, from an event pair around it (read at the
        // next commit, when the pair has long completed); printed every 300 commits
        static struct CommitTiming {
            bool on = false, pending = false;
            cudaEvent_t b = nullptr, e = nullptr;
            double ms = 0;
            int64_t n = 0;
            CommitTiming() { const char* v = std::getenv("STRATA_COMMIT_TIMING"); on = v != nullptr && v[0] == '1'; }
        } ct;
        if (ct.on && ct.b == nullptr &&
            (cudaEventCreate(&ct.b) != cudaSuccess || cudaEventCreate(&ct.e) != cudaSuccess)) { ct.on = false; (void) cudaGetLastError(); }
        if (ct.on && ct.pending) {
            float ms = 0;
            if (cudaEventSynchronize(ct.e) == cudaSuccess && cudaEventElapsedTime(&ms, ct.b, ct.e) == cudaSuccess) { ct.ms += ms; ++ct.n; }
            ct.pending = false;
            if (ct.n > 0 && ct.n % 300 == 0)
                std::fprintf(stderr, "strata verify: commit graph %.3f ms GPU on average over %lld commits\n", ct.ms / (double) ct.n,
                             (long long) ct.n);
        }
        if (ct.on) cudaEventRecord(ct.b, cs_);
        const cudaError_t le = cudaGraphLaunch(commit_exec_, cs_);
        if (ct.on) { cudaEventRecord(ct.e, cs_); ct.pending = true; }
        if (le != cudaSuccess) { err = std::string("verify: commit launch: ") + cudaGetErrorString(le); return false; }
        // set_commit_async: no wait here - the next window runs on the same stream after it, and the drafter (its own
        // stream) reads only this window's final rows and its own K/V. h_commit_ is next written after the next window's
        // results are read, i.e. after this graph has run.  Everything else waits on commit_done_ (wait_commit).
        if (!g_commit_async || next_ != nullptr) {
            const cudaError_t se = cudaStreamSynchronize(cs_);
            if (se != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
        } else {
            const cudaError_t re = cudaEventRecord(commit_done_, cs_);
            if (re != cudaSuccess) { err = std::string("verify: commit event: ") + cudaGetErrorString(re); return false; }
            (void) cudaStreamQuery(cs_);
            commit_pending_ = true;
        }
    }
    if (ple_stage())   // stages that share one session must advance it once
        for (int t = 0; t < n_keep; ++t) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[t];
        }
    ms_commit += ms_since(t0);
    return next_ == nullptr || next_->commit(n_keep, err);
}

bool Verifier::wait_commit(std::string& err) {
#if defined(STRATA_GPU_METAL)
    (void) err;
    return true;
#endif
    if (commit_pending_) {
        const OnDevice on_device(device_);
        commit_pending_ = false;
        const cudaError_t se = cudaEventSynchronize(commit_done_);
        if (se != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
    }
    return next_ == nullptr || next_->wait_commit(err);
}


// ================================ BATCH WINDOWS (see init_slots) ================================

Verifier::BatchTailLayout Verifier::batch_tail_layout(const ModelGeometry& g, int64_t slots, int max_t) {
    const strata::kernels::QsaShapes s = shapes_of(g);
    const int64_t S = slots, CB = 2 + max_t;
    // the tail snapshot holds one indexer tail per QSA visit (a loop's later passes take their own): the visit count, the layer count unloaded
    const int64_t TS = (s.idx_block - 1) * g.idx_key_dim,
                  nQ = (int64_t) strata::kernels::loop_visit_count(strata::kernels::LoopStateKind::kQsa, g.qsa_interval, 0, g.n_layers);
    BatchTailLayout l;
    l.tail_off = ((uint64_t) S * CB * 4 + 255) & ~255ull;
    l.total = l.tail_off + (uint64_t) S * std::max<int64_t>(nQ, 1) * TS * 4;
    return l;
}

bool Verifier::init_slots(const std::vector<SessionState*>& slots, std::string& err) {
    const OnDevice on_device(device_);
    if (g_ == nullptr || ss_ == nullptr) { err = "verify: init_slots before init"; return false; }
    if (slots.empty()) {
        err = "verify: init_slots needs at least one session";
        return false;
    }
    if (cyclic()) {
        err = "verify: batch windows do not run on a cyclic layer split";
        return false;
    }
    // (E6) --loop-adapter: the batch windows walk the window's schedule (sched_), as the solo window does: the host's handshake and the
    // pool's visit follow it (run_slots), and the record is the same record_window
    for (SessionState* x : slots) {
        if (x == nullptr || x->layer_lo != ss_->layer_lo || x->layer_hi != ss_->layer_hi ||
            x->max_cells > ss_->max_cells || x->gdn_ord0 != ss_->gdn_ord0 || x->qsa_ord0 != ss_->qsa_ord0) {
            // (a slot may hold FEWER cells than the stage's own session, --batch-context: the verifier's scratch is sized from the stage's own, and
            // the window's positions are checked against each slot's own max_cells further down; a larger one would overrun that scratch)
            err = "verify: a slot's session is not carved like the stage's own (layer range) or holds more cells than it (context)";
            return false;
        }
        // --loop-adapter: a slot holds the same visit state as the stage's own session (the later passes' K/V and GDN states), or a
        // window would read or write a visit the slot does not have
        if (strata::kernels::loop_adapter().loaded() && (x->qsa_alloc != ss_->qsa_alloc || x->gdn_alloc != ss_->gdn_alloc)) {
            err = "verify: a slot's session does not carry the loop's visit state (its qsa/gdn visits differ from the stage's own)";
            return false;
        }
    }
    const int64_t S = (int64_t) slots.size(), CB = 2 + max_t_;
    void* d = nullptr;
    if (!mapped((size_t) (S * CB * 4 + 16), (void**) &h_commitb_, (void**) &m_commitb_)) {
        err = "verify: the batch commit staging failed";
        return false;
    }
    const BatchTailLayout lay = batch_tail_layout(*g_, S, max_t_);
    if (cudaMalloc(&d, lay.total) != cudaSuccess) {
        err = "verify: the batch buffers do not fit";
        return false;
    }
    arena_b_ = d;
    commitb_ = (int32_t*) d;
    tail_snap_b_ = (float*) ((uint8_t*) d + lay.tail_off);
    slots_ = slots;
    slot_sp_.assign(slots.size(), sampling_);   // greedy until set_slot_sampling
    slot_q_.assign(slots.size(), nullptr);
    std::fprintf(stderr, "strata verify: batch windows of up to %lld sequences (layers [%lld, %lld))%s\n", (long long) S,
                 (long long) lb_, (long long) le_, g_batch_self_commit ? ", one-row windows keep their rows" : "");
    return true;
}

void Verifier::release_slots() {
    if (slots_.empty() && arena_b_ == nullptr && exec_bm_.empty() && commit_bm_.empty() && h_commitb_ == nullptr) return;
    const OnDevice on_device(device_);
    if (cs_) cudaStreamSynchronize(cs_);
    for (auto& kv : exec_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    exec_bm_.clear();
    for (auto& kv : commit_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    commit_bm_.clear();
    bm_used_.clear();
    bm_tick_ = 0;
    if (arena_b_) { cudaFree(arena_b_); arena_b_ = nullptr; }
    commitb_ = nullptr;
    tail_snap_b_ = nullptr;
    if (h_commitb_) { cudaFreeHost(h_commitb_); h_commitb_ = nullptr; }
    m_commitb_ = nullptr;
    slots_.clear();
    slot_sp_.clear();
    slot_q_.clear();
    last_batch_ = false;
    batch_rec_ = false;
    for (int& r : last_rows_) r = 0;
    for (int64_t& p : last_pos_b_) p = 0;
}

bool Verifier::capture_batch(const int* rows, int S, int hbase, std::string& err) {
    cudaGraphExec_t& ex = exec_bm_[bkey(rows, S, hbase)];
    if (ex != nullptr) return true;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin batch capture failed";
        return false;
    }
    batch_rec_ = true;
    row_base_ = hbase;
    for (int t = 0; t < S; ++t) brow_[t] = rows[t];
    std::string rerr;
    const bool ok = record_window(S, cs_, rerr);
    batch_rec_ = false;
    row_base_ = 0;
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok || ce != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = !ok ? rerr : std::string("verify: end batch capture: ") + cudaGetErrorString(ce);
        return false;
    }
    const bool made = instantiate_evicting(ex, graph, bkey(rows, S, hbase), "verify: batch instantiate: ", err);
    cudaGraphDestroy(graph);
    if (!made) return false;
    cudaGraphUpload(ex, cs_);
    cudaStreamSynchronize(cs_);
    std::string list;
    for (int t = 0; t < S; ++t) list += (t ? "," : "") + std::to_string(rows[t]);
    std::fprintf(stderr, "strata verify: captured the batch window over slots %s\n", list.c_str());
    return true;
}

bool Verifier::capture_commit_batch(const int* rows, int S, int hbase, std::string& err) {
    if (batch_self_commits(rows, S)) return true;   // the window keeps its rows: no commit graph
    cudaGraphExec_t& cex = commit_bm_[bkey(rows, S, hbase)];
    if (cex != nullptr) return true;
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ZV = g.ssm_value_dim, ID = g.idx_key_dim, MT = max_t_;
    // the tail snapshot's stride: one per QSA visit (the layer count unloaded), as init_slots sizes it and the record writes it
    const int64_t CB = 2 + MT, nQ = (int64_t) loop_visit_count(LoopStateKind::kQsa, g.qsa_interval, 0, g.n_layers);
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * g.hc * g.n_embd;   // the model's own hc_dim (8192 on Qwen4, 10240 on Qwen3.8)
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin batch commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        for (int t = 0; t < S; ++t)
            if (t == 0 || rows[t] != rows[t - 1])
                copy_i32_from_mapped(commitb_ + (size_t) rows[t] * CB, m_commitb_ + (size_t) rows[t] * CB, CB, cs_);
        // E1/E6: one step per VISIT of the window's schedule (build_loop_schedule over [lb_, le_); with no loop it is one step per layer, in
        // order, whose slots are the running counts the batch commit used to keep).  A visit reads and writes its own state slot (gdn_slot,
        // qsa_slot), the staging rows the record wrote for it and its own tail snapshot, so a later pass's visit is committed like the first
        const auto commit_sched = build_loop_schedule(g.n_layers, g.qsa_interval, lb_, le_);
        for (size_t sidx = 0; sidx < commit_sched.size() && ok; ++sidx) {
            const int64_t l = commit_sched[sidx].layer;
            const int64_t gdn_index = commit_sched[sidx].gdn_slot, qsa_index = commit_sched[sidx].qsa_slot;
            const LayerView v(*wt_, l);
            if (!is_qsa_layer(g, l)) {
                const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                if (!wnm) { ok = false; break; }
                // STRATA_BATCH_GDN_GROUPS=1: one-row groups (no --batch-mtp proposals) commit their recurrence
                // in one launch for all slots; the conv commits stay per slot
                static const bool gdn_groups_on = [] {
                    const char* v = std::getenv("STRATA_BATCH_GDN_GROUPS");
                    return v != nullptr && std::atoi(v) != 0;
                }();
                bool one_row = S <= 8;
                for (int t = 1; one_row && t < S; ++t) one_row = rows[t] != rows[t - 1];
                strata::kernels::GdnGroups gg;
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    SessionState& sx = *slots_[(size_t) rows[first]];
                    const int32_t* keep = commitb_ + (size_t) rows[first] * CB;
                    float* state = sx.gdn_state + (size_t) (gdn_index - sx.gdn_ord0) * gdn_floats;
                    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                    gdn_conv_commit(conv, qkv_L_ + (size_t) gdn_index * MT * C + (size_t) first * C,
                                    (int) C, keep, cs_);
                    if (gdn_groups_on && one_row) {
                        gg.state[gg.n] = state;
                        gg.keep[gg.n] = keep;
                        gg.first[gg.n] = first;
                        gg.ntok[gg.n] = 1;
                        ++gg.n;
                        continue;
                    }
                    gdn_step_norm_multi(state, h_L_ + (size_t) gdn_index * MT * C + (size_t) first * C, (int) C,
                                        gate_L_ + (size_t) gdn_index * MT * HV + (size_t) first * HV,
                                        beta_L_ + (size_t) gdn_index * MT * HV + (size_t) first * HV,
                                        z_ + (size_t) first * ZV, (const float*) wnm->data, EPS,
                                        y_dummy_ + (size_t) first * ZV, (int) g.ssm_k_heads,
                                        (int) HV, t - first, keep, cs_,
                                        t - first > 1 ? t - first : 0);   // a 1-row group keeps the 0.1.39 kernel
                }
                if (gg.n > 0)
                    gdn_step_norm_groups(gg, h_L_ + (size_t) gdn_index * MT * C, (int) C,
                                         gate_L_ + (size_t) gdn_index * MT * HV, beta_L_ + (size_t) gdn_index * MT * HV,
                                         z_, (const float*) wnm->data, EPS, y_dummy_, (int) g.ssm_k_heads, (int) HV, true,
                                         cs_);
            } else {
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    const QsaState& st = slots_[(size_t) rows[first]]->qsa_states[qsa_index];
                    copy_from_mapped(st.idx_tail, tail_snap_b_ + ((size_t) rows[first] * nQ + qsa_index) * TS,
                                     TS, cs_);
                    const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                    for (int u = first; u < t; ++u)
                        native_qsa_indexer_append(idx_raw_L_ + (size_t) (qsa_index * MT + u) * ID,
                                                  commitb_ + (size_t) rows[first] * CB + 2 + (u - first),
                                                  0, (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                  rope_scaling(), cs_);
                }
            }
        }
        if (ok && ss_->ple.ready() && ple_stage())
            for (int t = 0; t < S;) {
                const int first = t;
                while (t < S && rows[t] == rows[first]) ++t;
                copy_indexed(slots_[(size_t) rows[first]]->ple_hist, hist_snap_ + (size_t) first * HS,
                             HS, commitb_ + (size_t) rows[first] * CB + 1, HS, cs_);
            }
    } catch (const std::exception& e) {
        err = std::string("verify batch commit: ") + e.what();
        ok = false;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (ce != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("verify: batch commit capture: ") + cudaGetErrorString(ce);
        return false;
    }
    const bool made = instantiate_evicting(cex, graph, bkey(rows, S, hbase), "verify: batch commit instantiate: ", err);
    cudaGraphDestroy(graph);
    return made;
}

bool Verifier::evict_batch_graph(const std::vector<int>& keep, bool& evicted, std::string& err) {
    evicted = false;
    auto old = exec_bm_.end();
    uint64_t oldest = UINT64_MAX;
    for (auto it = exec_bm_.begin(); it != exec_bm_.end(); ++it) {
        if (it->first == keep) continue;
        const auto u = bm_used_.find(it->first);
        const uint64_t t = u == bm_used_.end() ? 0 : u->second;
        if (t < oldest) { oldest = t; old = it; }
    }
    if (old == exec_bm_.end()) return true;
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = "verify: synchronizing before batch graph eviction failed";
        return false;
    }
    const auto old_key = old->first;
    if (old->second) cudaGraphExecDestroy(old->second);
    exec_bm_.erase(old);
    bm_used_.erase(old_key);
    auto commit_old = commit_bm_.find(old_key);
    if (commit_old != commit_bm_.end()) {
        if (commit_old->second) cudaGraphExecDestroy(commit_old->second);
        commit_bm_.erase(commit_old);
    }
    evicted = true;
    return true;
}

static std::function<void()> g_graph_oom_hook;
void set_graph_oom_hook(std::function<void()> hook) { g_graph_oom_hook = std::move(hook); }

WindowCaptureStats window_capture_stats() {
    WindowCaptureStats s;
    s.captures = g_wc_captures.load();
    s.drop_bytes = g_wc_drop_bytes.load();
    return s;
}

bool Verifier::instantiate_evicting(cudaGraphExec_t& ex, cudaGraph_t graph, const std::vector<int>& key,
                                   const char* what, std::string& err) {
    // #997: every layout of active slots keeps its own graph pair (20-30 MiB each on an L40S), and with an expert cache
    // sized to the reserve the next window graph - a batch layout or a one-request window captured on first use - can
    // find no VRAM left: free the least recently used layouts until it fits (they are captured again when needed)
    int freed = 0;
    // keep the floor (set_batch_graph_floor): free the least recently used layouts BEFORE the capture takes the last of the VRAM a prompt's buffers need
    if (batch_graph_floor_ > 0) {
        constexpr uint64_t kGraphMargin = 64ull << 20;   // a batch graph pair is 20-30 MiB
        for (bool evicted = true; evicted;) {
            size_t fb = 0, tb = 0;
            if (cudaMemGetInfo(&fb, &tb) != cudaSuccess || (uint64_t) fb >= batch_graph_floor_ + kGraphMargin) break;
            if (!evict_batch_graph(key, evicted, err)) return false;
            if (evicted) ++freed;   // (nothing older to free: capture anyway)
        }
    }
    cudaError_t ie = cudaGraphInstantiate(&ex, graph, 0);
    for (bool evicted = true; ie == cudaErrorMemoryAllocation && evicted;) {
        (void) cudaGetLastError();
        if (!evict_batch_graph(key, evicted, err)) return false;
        if (evicted) {
            ++freed;
            ie = cudaGraphInstantiate(&ex, graph, 0);
        }
    }
    if (freed > 0)
        std::fprintf(stderr, "strata verify: no VRAM for a new window graph: freed the graphs of %d older batch slot "
                             "layouts, %zu kept (a larger --vram-reserve-mib keeps more)\n", freed, exec_bm_.size());
    if (ie != cudaSuccess) {
        err = std::string(what) + cudaGetErrorString(ie);
        if (ie == cudaErrorMemoryAllocation && g_graph_oom_hook) g_graph_oom_hook();   // learn a larger reserve for the next start
        return false;
    }
    return true;
}

bool Verifier::stage_batch(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos,
                           std::string& err) {
    using namespace strata::kernels;
    // the row layout: a slot may own a contiguous group of rows (--batch-mtp), also across the stages of a layer split,
    // whose hand-off buffers hold kVerifyMaxT rows, or set_handoff_rows' (a stage that hands rows on or takes them)
    if (const char* why = batch_rows_error(rows, S, pos, (int) slots_.size(), max_t_, hbase,
                                           next_ != nullptr || lb_ > 0, handoff_rows_ > 0 ? handoff_rows_ : kVerifyMaxT)) {
        err = why;
        return false;
    }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    const ModelGeometry& g = *g_;
    for (int t = 0; t < S; ++t)
        if (pos[t] < 0 || pos[t] + 1 > slots_[(size_t) rows[t]]->max_cells) {
            err = "verify: slot " + std::to_string(rows[t]) + " runs past its context";
            return false;
        }
    refresh_ar();
    // --batch-mtp only (limit 0 = 0.1.39: no eviction): slot rotation creates new layouts; bound the captured graph
    // pairs, evicting the least recently used layout.  Without a limit the same eviction frees VRAM for a capture.
    const auto key = bkey(rows, S, hbase);
    bool evicted = false;
    if (batch_graph_limit_ > 0 && exec_bm_.find(key) == exec_bm_.end() && exec_bm_.size() >= batch_graph_limit_ &&
        !evict_batch_graph(key, evicted, err))
        return false;
    bm_used_[key] = ++bm_tick_;
    if (!capture_batch(rows, S, hbase, err) || !capture_commit_batch(rows, S, hbase, err)) return false;
    const Clock::time_point t0 = Clock::now();
    const QsaShapes s = shapes_of(g);
    for (int t = 0; t < S; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + t * kStepCount, pos[t], s);
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = (int32_t) pos[t];
        int32_t* pk = h_pos_ + (size_t) max_t_ * g.n_head;
        int32_t* pi = pk + (size_t) max_t_ * g.n_head_kv;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = (int32_t) pos[t];
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = (int32_t) pos[t];
    }
    if (ss_->ple.ready() && ple_stage()) {
        uint32_t ple_rows[kVerifyMaxT * PLE_N_HEADS];   // (not `rows`: that is the slots of the window's rows)
        for (int t = 0; t < S; ++t) {
            const SessionState& sx = *slots_[(size_t) rows[t]];
            int32_t prev[2] = {sx.ple_prev[0], sx.ple_prev[1]};
            if (t > 0 && rows[t] == rows[t - 1]) {
                prev[0] = t > 1 && rows[t - 2] == rows[t] ? tokens[t - 2] : sx.ple_prev[1];
                prev[1] = tokens[t - 1];
            }
            ngram_rows(&tokens[t], prev, 1, ss_->ple.consts, ple_rows + t * PLE_N_HEADS);
            strata::qdh::engram_feed_row(t, prev[0], prev[1], tokens[t]);
        }
        if (!ss_->ple.table->gather_batch(ple_rows, (size_t) S, h_ple_, err)) return false;
    }
    // Each slot owns a contiguous group. The default commit keeps all its rows; speculative
    // decoding may change the prefix length after comparing the draft with these picks.
    const int64_t CB = 2 + max_t_;
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && rows[t] == rows[first]) ++t;
        int32_t* c = h_commitb_ + (size_t) rows[first] * CB;
        c[0] = t - first;
        c[1] = t - first - 1;
        for (int64_t j = 0; j < max_t_; ++j)
            c[2 + j] = j < t - first ? (int32_t) pos[first + j] : -1;
    }
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    if (h_xlseq_ != nullptr) {   // latent-experts branch: the D stage's doorbell restarts with the window, and the CPU pool finds this verifier's D rows
        *(volatile uint32_t*) h_xlseq_ = 0;
        strata::core::latent_xl_current() = (const uint8_t*) h_latxl_;
        strata::core::latent_xlseq_current() = h_xlseq_;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    last_t_ = S;
    for (int t = 0; t < S; ++t) last_rows_[t] = rows[t];
    row_base_ = hbase;   // the graphs' key (and nothing else) reads it until the next stage_batch
    last_batch_ = true;
    for (int t = 0; t < S; ++t) { last_tokens_[t] = tokens[t]; last_pos_b_[t] = pos[t]; }
    ms_host += ms_since(t0);
    return true;
}

bool Verifier::run_slots(int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void* user, int32_t* out,
                         std::string& err) {
    int rows[8] = {};
    for (int t = 0; t < S && t < 8; ++t) rows[t] = t;
    return run_slot_rows(rows, S, tokens, pos, pool, user, out, err);
}

bool Verifier::run_slot_rows(const int* rows, int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool,
                             void* user, int32_t* out, std::string& err) {
    using namespace strata::kernels;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    qdh_decode_start(g.n_embd, g.n_layers, max_t_, remote_opt_ != nullptr || latent_);   // QDH M5 (host, before capture)
    qdh_between_windows();   // QDH M5: the dump slots taken by the last window
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    if (lb_ == 0) router_trace_tokens(tokens, S);   // STRATA_ROUTER_TRACE (measurement)
    // Loop Detection: the serve loop puts only chats with the same verdict in one window (set_pass_loop), so the window runs
    // one pass or every pass as a whole
    const bool det = loop_detector_mode() && strata::kernels::loop_detector_shared() && loop_adapter().loaded();
    bm_loop_ = det && seg_det_loop_;
    rt_last_ok_ = false;
    if (!stage_batch(rows, S, 0, tokens, pos, err)) return false;
    if (det) {
        for (int t = 0; t < S; ++t) {
            if (t > 0 && rows[t] == rows[t - 1]) continue;   // (a slot's rows are contiguous: its first position)
            int64_t& looped = slot_loop_pos_.try_emplace(rows[t], -1).first->second;
            if (!bm_loop_) { looped = -1; continue; }
            if (!(looped >= 0 && pos[t] > looped && pos[t] - looped <= kVerifyMaxT)) {
                // the slot comes from a plain window: its later passes' GDN states start from the layer's own (as the solo window's)
                SessionState& sx = *slots_[(size_t) rows[t]];
                const size_t bytes = ((size_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                      (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1)) * sizeof(float);
                for (const LoopStep& stp : sched_) {
                    if (stp.pass == 0 || is_qsa_layer(g, stp.layer)) continue;
                    for (const LoopStep& b : plain_sched_)
                        if (b.layer == stp.layer &&
                            cudaMemcpyAsync(sx.gdn_state + (size_t) (stp.gdn_slot - sx.gdn_ord0) * (bytes / sizeof(float)),
                                            sx.gdn_state + (size_t) (b.gdn_slot - sx.gdn_ord0) * (bytes / sizeof(float)), bytes,
                                            cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
                            err = "verify batch: the loop's state copy failed";
                            return false;
                        }
                }
            }
            looped = pos[t];
        }
        for (auto& d : g_qdh_decs) d->set_fired(bm_loop_, cs_);   // QDH share_conf: the donor takes part in the looped window
    }
    const cudaError_t le = cudaGraphLaunch(exec_bm_[bkey(rows, S, 0)], cs_);
    if (le != cudaSuccess) { err = std::string("verify: batch launch: ") + cudaGetErrorString(le); return false; }
    (void) cudaStreamQuery(cs_);
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    // E6: one handshake per step of the window's schedule (the record walks sched_ on the device): a loop has more steps than layers, and
    // each step's layer and visit come from the schedule (without a loop: the layers lb_ .. le_ - 1, one step each, as before)
    const std::vector<strata::kernels::LoopStep>& bsched = strata::kernels::loop_detector_shared() && !bm_loop_ ? plain_sched_ : sched_;
    const int64_t steps = (int64_t) bsched.size();
    // #646: a stage whose every expert is resident plans on the device and raises no host doorbells, so the
    // per-layer spin below has nothing to wait for: without the PLE flag the graph finishes with the ring silent
    // ("verify batch: layer K never rang (graph finished)" - K is that stage's first layer), and with it the graph
    // sits on the PLE wait until the 20 s timeout.  As run() does: raise the PLE flag the graph's first wait reads,
    // let the graph run to the end, and skip the host's per-layer service (there is nothing to serve).
    // #646 + #871: the skip is per-window (ar_on), not per-process (all_resident_): a stage that was 100%
    // resident at init takes the doorbell graph while a prompt loan/shrink/swap is in flight (ar_off_), and that
    // graph waits on host doorbells the skipped service never raises (GPU at 100%, host in the sync below).
    if (ar_on()) {
        if (ss_->ple.ready() && ple_stage()) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            _mm_sfence();
            *flag = 1;
        }
        const cudaError_t se = cudaStreamSynchronize(cs_);
        if (se != cudaSuccess) { err = std::string("verify batch: ") + cudaGetErrorString(se); return false; }
        cudaStreamSynchronize(copy_);
        if (prof_on_) collect_profile();
        ++windows;
        if (le_ < g.n_layers) return next_ == nullptr || next_->run_slot_rows(rows, S, tokens, pos, pool, next_user_, out, err);
        rt_last_ok_ = true;
        if (!sample_rows(S, err)) return false;
        for (int t = 0; t < S; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
        note_nonfinite(S, last_pos_b_);
        progress_at("decode");
        progress_beat();
        return true;
    }
    for (int64_t k = 0; k < steps; ++k) {
        const int64_t l = bsched[(size_t) k].layer;   // E6: the step's layer (a loop's later pass revisits it)
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        auto last_flush = a;
        uint32_t spins = 0;
        progress_at("verify batch: waiting for the GPU to reach layer", l);
        while (*seq < want) {
            _mm_pause();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(2000)) {
                last_flush = now;
                const cudaError_t q = cudaStreamQuery(cs_);
                if (q != cudaErrorNotReady && *seq < want) {
                    err = "verify batch: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return false;
                }
            }
            if (now - a > std::chrono::seconds(20)) {
                err = "verify batch: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return false;
            }
        }
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        set_plan_slot(0);
        progress_at("verify batch: the CPU experts of layer", l);
        // The recorded graph consumes the helper mask and weighted sum just as
        // the solo graph does. Reset both and supply this layer's routing weights.
        if (remote_opt_) remote_opt_->begin(h_w_, 0, S);
        strata::core::expert_dispatch_set_weights(h_w_);
        strata::core::expert_dispatch_set_standin(h_cand_);   // STRATA_CAPTURE (null: off)
        if (rs_n_ > 0) strata::core::expert_dispatch_set_scores(h_rs_ids_, h_rs_lg_);   // STRATA_ROUTER_TRACE_SCORES
        if (aw_M_ > 0) attnw_dispatch(l, 0, S);   // STRATA_ATTNW_DECODE (off: nothing)
        strata::core::expert_dispatch_set_counting(loop_counts_step(bsched[(size_t) k].pass));   // E11: as the solo walk's steps
        strata::core::latent_visit_current() = (int64_t) k;   // E14: the step is the visit (the same index the D stage's doorbell counts)
        if (pool != nullptr) pool(user, h_x_, h_ids_, S, ss_->k, h_ymiss_, l);
        strata::core::expert_dispatch_set_standin(nullptr);
        if (rs_n_ > 0) strata::core::expert_dispatch_set_scores(nullptr, nullptr);   // STRATA_ROUTER_TRACE_SCORES: cleared after the call
        if (aw_M_ > 0) strata::core::expert_dispatch_set_attnw(nullptr, nullptr, 0);   // STRATA_ATTNW_DECODE: cleared after the call
        strata::core::expert_dispatch_set_weights(nullptr);
        strata::core::expert_dispatch_set_counting(true);
        if (remote_opt_) remote_opt_->end();
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag_b_ordered(want);   // behind any copy still queued from an earlier layer
        }
        *flag = want;
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
    }
    const cudaError_t se = cudaStreamSynchronize(cs_);
    if (se != cudaSuccess) { err = std::string("verify batch: ") + cudaGetErrorString(se); return false; }
    cudaStreamSynchronize(copy_);
    if (prof_on_) collect_profile();
    ++windows;
    if (le_ < g.n_layers) return next_ == nullptr || next_->run_slot_rows(rows, S, tokens, pos, pool, next_user_, out, err);
    rt_last_ok_ = true;
    if (!sample_rows(S, err)) return false;
    for (int t = 0; t < S; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    note_nonfinite(S, last_pos_b_);
    progress_at("decode");
    progress_beat();
    return true;
}

bool Verifier::commit_slots(std::string& err) {
    std::vector<int> keep(slots_.size(), 0);
    for (int t = 0; t < last_t_; ++t) ++keep[(size_t) last_rows_[t]];
    return commit_slot_prefixes(keep.data(), err);
}

bool Verifier::commit_slot_prefixes(const int* keep, std::string& err) {
    const OnDevice on_device(device_);
    if (!last_batch_ || last_t_ < 1) { err = "verify: commit_slots without a batch window"; return false; }
    const int S = last_t_;
    const Clock::time_point t0 = Clock::now();
    const int64_t CB = 2 + max_t_;
    // One prefix per slot: rejected draft rows must not enter recurrent state.
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && last_rows_[t] == last_rows_[first]) ++t;
        const int n = keep[last_rows_[first]];
        if (n < 1 || n > t - first) {
            err = "verify: accepted prefix is outside its slot group";
            return false;
        }
        int32_t* c = h_commitb_ + (size_t) last_rows_[first] * CB;
        c[0] = n;
        c[1] = n - 1;
        for (int j = 0; j < max_t_; ++j)
            c[2 + j] = j < n ? (int32_t) last_pos_b_[first + j] : -1;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!batch_self_commits(last_rows_, S)) {   // (else the window has kept its rows)
        const cudaError_t le = cudaGraphLaunch(commit_bm_[bkey(last_rows_, S, row_base_)], cs_);
        if (le != cudaSuccess) { err = std::string("verify: batch commit launch: ") + cudaGetErrorString(le); return false; }
        const cudaError_t se = cudaStreamSynchronize(cs_);
        if (se != cudaSuccess) { err = std::string("verify: batch commit: ") + cudaGetErrorString(se); return false; }
    }
    if (ple_stage())
        for (int t = 0; t < S;) {
            const int first = t;
            while (t < S && last_rows_[t] == last_rows_[first]) ++t;
            SessionState& sx = *slots_[(size_t) last_rows_[first]];
            for (int u = first; u < first + keep[last_rows_[first]]; ++u) {
                sx.ple_prev[0] = sx.ple_prev[1];
                sx.ple_prev[1] = last_tokens_[u];
            }
        }
    ms_commit += ms_since(t0);
    return next_ == nullptr || next_->commit_slot_prefixes(keep, err);
}

bool Verifier::sample_rows(int S, std::string& err) {
    bool any = false;
    for (int t = 0; t < S;) {
        const int slot = last_rows_[t];
        int n = 1;   // the slot's contiguous rows: one, or two (the token and its proposal, --batch-mtp)
        while (t + n < S && last_rows_[t + n] == slot) ++n;
        strata::kernels::SamplerParams sp = slot_sp_[(size_t) slot];
        if (!(sp.greedy || sp.temperature <= 0.0f)) {
            sp.penalty_last_n = 0;
            // STRATA_SPEC_PROB: the slot's proposal was drawn from the drafter's q, so judge it by rejection sampling (spec_prob.hpp): row t judges the proposal
            // last_tokens_[t + 1], with the same uniforms as the solo window at this position (counter = the first row's position).  Where the kernel cannot run the
            // rows are sampled one by one as before: the proposal is then kept when it equals the target's sample, which is still exactly the target's distribution.
            const int32_t* q = (size_t) slot < slot_q_.size() ? slot_q_[(size_t) slot] : nullptr;
            bool judged = false;
            if (n == 2 && q != nullptr) {
                if (d_spec_ == nullptr &&
                    cudaMalloc((void**) &d_spec_, (size_t) strata::kernels::kVerifyMaxT * (1 + strata::core::kSpecQStride) * sizeof(int32_t)) != cudaSuccess) {
                    (void) cudaGetLastError();
                    d_spec_ = nullptr;
                }
                if (d_spec_ != nullptr) {
                    int32_t* d_q = d_spec_ + strata::kernels::kVerifyMaxT;
                    strata::kernels::SamplerParams gp = sp;
                    gp.counter = (uint64_t) last_pos_b_[t];
                    int32_t proposal = last_tokens_[t + 1];
                    if (cudaMemcpyAsync(d_spec_, &proposal, sizeof(int32_t), cudaMemcpyHostToDevice, cs_) == cudaSuccess &&
                        cudaMemcpyAsync(d_q, q, (size_t) strata::core::kSpecQStride * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) == cudaSuccess)
                        judged = strata::kernels::sample_tokens_spec(head_logits_ + (size_t) t * (size_t) n_vocab_, 2, (int) n_vocab_, nullptr, 0, gp,
                                                                     d_spec_, d_q, 1, m_out_ + t, cs_);
                    if (judged) {
                        // the copies above read `proposal` and the next group reuses d_spec_: finish them before this frame ends
                        if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = "verify batch: the row sampling failed"; return false; }
                        ++spec_windows;
                    }
                }
            }
            if (!judged)
                for (int j = 0; j < n; ++j) {
                    strata::kernels::SamplerParams rp = sp;
                    rp.counter = (uint64_t) last_pos_b_[t + j];   // Philox(seed, position): the solo window's draw for this position
                    strata::kernels::sample_tokens(head_logits_ + (size_t) (t + j) * (size_t) n_vocab_, 1, (int) n_vocab_, nullptr, 0, rp,
                                                   m_out_ + t + j, cs_);
                }
            any = true;
        }
        t += n;
    }
    for (const int32_t*& q : slot_q_) q = nullptr;   // taken once
    if (any && cudaStreamSynchronize(cs_) != cudaSuccess) { err = "verify batch: the row sampling failed"; return false; }
    return true;
}

bool Verifier::batch_launch(int base, int S, const int32_t* tokens, const int64_t* pos, std::string& err) {
    const OnDevice on_device(device_);
    if (b_running_) { err = "verify: batch_launch while this stage is busy"; return false; }
    int rows[8] = {};
    for (int t = 0; t < S && t < 8; ++t) rows[t] = base + t;
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    if (lb_ == 0) router_trace_tokens(tokens, S);   // STRATA_ROUTER_TRACE (measurement)
    if (!stage_batch(rows, S, base, tokens, pos, err)) return false;
    cudaError_t le = cudaGraphLaunch(exec_bm_[bkey(rows, S, base)], cs_);
    if (le == cudaSuccess && !batch_self_commits(rows, S))   // (else the window has kept its rows itself)
        le = cudaGraphLaunch(commit_bm_[bkey(rows, S, base)], cs_);   // right behind it: every row is kept
    if (le != cudaSuccess) { err = std::string("verify: batch launch: ") + cudaGetErrorString(le); return false; }
    (void) cudaStreamQuery(cs_);
    if (ple_stage())   // the host's side of the commit (the hash's last two tokens)
        for (int t = 0; t < S; ++t) {
            SessionState& sx = *slots_[(size_t) rows[t]];
            sx.ple_prev[0] = sx.ple_prev[1];
            sx.ple_prev[1] = tokens[t];
        }
    b_k_ = 0;
    b_steps_ = le_ - lb_;
    ring_now();
    b_running_.store(true, std::memory_order_release);   // last: an external server reads the rest after it
    return true;
}

int Verifier::batch_serve(PoolMultiFn pool, void* user) {
    if (!b_running_.load(std::memory_order_acquire)) return 1;
    volatile uint32_t* const seq = h_seq_;
    // #646: an all-resident stage's graph raises no host doorbells (see run_slot_rows): nothing to serve per layer,
    // except the PLE flag, which the graph's first wait reads and only the host can raise (the same raise
    // run_slot_rows makes).  Per-window (ar_on): with a loan in flight the doorbell graph needs the per-layer service.
    if (ar_on() && ss_->ple.ready() && ple_stage()) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        *h_flag_ = 1;
    }
    for (;;) {
        // the window's row count is read after the served-layer count: with external serving the window this call
        // began on can have finished and the next one been launched meanwhile, and batch_launch writes its rows
        // (stage_batch) before it resets b_k_, so a count that is the new window's comes with the new rows
        const int64_t k = b_k_.load(std::memory_order_acquire);
        if (ar_on() || k >= b_steps_) break;
        const uint32_t want = (uint32_t) (k + 1);
        if (*seq < want) return 0;
        if (released_.load()) return 1;   // the poll gave this window up (release_gpu_waits): serve nothing more
        const int S = last_t_;
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        set_plan_slot(0);
        if (remote_opt_) remote_opt_->begin(h_w_, 0, S);
        strata::core::expert_dispatch_set_weights(h_w_);
        strata::core::expert_dispatch_set_standin(h_cand_);   // STRATA_CAPTURE (null: off)
        if (rs_n_ > 0) strata::core::expert_dispatch_set_scores(h_rs_ids_, h_rs_lg_);   // STRATA_ROUTER_TRACE_SCORES
        if (aw_M_ > 0) attnw_dispatch(lb_ + k, 0, S);   // STRATA_ATTNW_DECODE (off: nothing)
        strata::core::latent_visit_current() = (int64_t) (lb_ + k);   // E14: the layer walk's visit (lb_ == 0 with a latent share)
        if (pool != nullptr) pool(user, h_x_, h_ids_, S, ss_->k, h_ymiss_, lb_ + k);
        strata::core::expert_dispatch_set_standin(nullptr);
        if (rs_n_ > 0) strata::core::expert_dispatch_set_scores(nullptr, nullptr);   // STRATA_ROUTER_TRACE_SCORES: cleared after the call
        if (aw_M_ > 0) strata::core::expert_dispatch_set_attnw(nullptr, nullptr, 0);   // STRATA_ATTNW_DECODE: cleared after the call
        strata::core::expert_dispatch_set_weights(nullptr);
        strata::core::expert_dispatch_set_counting(true);
        if (remote_opt_) remote_opt_->end();
        // with external serving the poll may have released the GPU's waits (flags at UINT32_MAX) while this layer's pool ran: the
        // plain stores below would lower them again and block the GPU at the next layer with nobody serving it
        if (released_.load()) return 1;
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag_b_ordered(want);   // behind any copy still queued from an earlier layer
        }
        *(volatile uint32_t*) h_flag_ = want;
        ms_pool += ms_since(b);
        ring_now();
        b_k_.fetch_add(1, std::memory_order_release);
    }
    return 1;
}

int Verifier::batch_poll(PoolMultiFn pool, void* user, std::string& err) {
    if (!b_running_) return 1;
    // set_external_serve: another thread serves the doorbells (batch_serve) and this one only checks for a window that
    // will not finish, as below: its graph ended (or failed) with a layer still to ring, or no layer rang for 20 s.
    // The stream query can wait for the driver's lock while a read's call holds it; the doorbells go on meanwhile.
    // The served count is read before the query and the ring count after it: a layer served in between rang first.
    if (ext_serve_.load(std::memory_order_acquire) && !ar_on()) {
        const int64_t k = b_k_.load(std::memory_order_acquire);
        if (k < b_steps_) {
            const auto now = Clock::now();
            if (now - last_ring() <= std::chrono::milliseconds(2) || now - ext_checked_ < std::chrono::milliseconds(1))
                return 0;
            ext_checked_ = now;   // (at most one query a millisecond: pump calls this in a loop)
            const OnDevice on_device(device_);
            const cudaError_t q = cudaStreamQuery(cs_);
            if (q != cudaErrorNotReady && *(volatile uint32_t*) h_seq_ < (uint32_t) (k + 1)) {
                err = "verify batch: layer " + std::to_string(lb_ + k) + " never rang (" +
                      (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                b_running_ = false;
                return -1;
            }
            if (now - last_ring() > std::chrono::seconds(20)) {
                err = "verify batch: timed out at layer " + std::to_string(lb_ + k) +
                      released_note(release_gpu_waits(5000));
                b_running_ = false;
                return -1;
            }
            return 0;
        }
    }
    const OnDevice on_device(device_);
    const int S = last_t_;
    // the layers that have rung so far (batch_serve); with one still to ring: did the graph finish without it, or
    // has it waited too long?
    if (!batch_serve(pool, user)) {
        const auto now = Clock::now();
        if (now - last_ring() > std::chrono::milliseconds(2)) {
            const cudaError_t q = cudaStreamQuery(cs_);
            if (q != cudaErrorNotReady && *(volatile uint32_t*) h_seq_ < (uint32_t) (b_k_ + 1)) {
                err = "verify batch: layer " + std::to_string(lb_ + b_k_) + " never rang (" +
                      (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                b_running_ = false;
                return -1;
            }
            if (now - last_ring() > std::chrono::seconds(20)) {
                err = "verify batch: timed out at layer " + std::to_string(lb_ + b_k_) +
                      released_note(release_gpu_waits(5000));
                b_running_ = false;
                return -1;
            }
        }
        return 0;
    }
    const cudaError_t q = cudaStreamQuery(cs_);
    if (q == cudaErrorNotReady) return 0;
    if (q != cudaSuccess) { err = std::string("verify batch: ") + cudaGetErrorString(q); b_running_ = false; return -1; }
    const cudaError_t qc = cudaStreamQuery(copy_);   // no host function of this window may raise flag B in the next
    if (qc == cudaErrorNotReady) return 0;
    if (prof_on_) collect_profile();
    if (last_stage()) {
        if (!sample_rows(S, err)) { b_running_ = false; return -1; }
        for (int t = 0; t < S; ++t) b_out_[t] = ((volatile int32_t*) h_out_)[t];
        note_nonfinite(S, last_pos_b_);
    }
    ++windows;
    b_running_ = false;
    progress_beat();
    return 1;
}

// #879: STRATA_NAN_GUARD=0 turns the guard off (no kernel is recorded; the graphs are captured once, so it is read once)
bool Verifier::nan_guard_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NAN_GUARD");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

namespace {
// STRATA_NAN_INJECT=<n>[,<n>...] (debug): the windows (counted from 1 over the process) the guard reports as non-finite
const std::vector<long long>& nan_inject_list() {
    static const std::vector<long long> list = [] {
        std::vector<long long> v;
        if (const char* e = std::getenv("STRATA_NAN_INJECT"))
            for (const char* q = e; *q != 0;) {
                char* end = nullptr;
                const long long n = std::strtoll(q, &end, 10);
                if (end == q) break;
                if (n > 0) v.push_back(n);
                q = *end == ',' ? end + 1 : end;
            }
        return v;
    }();
    return list;
}
std::atomic<long long> g_nf_windows{0};
}  // namespace

void Verifier::note_nonfinite(int T, const int64_t* pos_b) {
    nf_row_ = -1;
    nf_pos_ = -1;
    nf_mask_ = 0;
    if (!nan_guard_on() || h_nf_ == nullptr || !last_stage()) return;   // (a stage without the head checks nothing)
    const volatile uint32_t* f = h_nf_;
    for (int t = 0; t < T && t < strata::kernels::kVerifyMaxT; ++t)
        for (int b = 0; b < strata::kernels::kNonfiniteBlocks; ++b)
            if (f[t * strata::kernels::kNonfiniteBlocks + b] != 0) { nf_mask_ |= 1u << t; break; }
    const std::vector<long long>& inject = nan_inject_list();
    if (!inject.empty()) {
        const long long k = g_nf_windows.fetch_add(1) + 1;
        if (nf_mask_ == 0 && std::find(inject.begin(), inject.end(), k) != inject.end()) {
            nf_mask_ = 1u;
            std::fprintf(stderr, "strata verify: STRATA_NAN_INJECT: window %lld reported as non-finite\n", k);
        }
    }
    for (int t = 0; t < T && nf_row_ < 0; ++t)
        if ((nf_mask_ >> t) & 1u) nf_row_ = t;
    if (nf_row_ >= 0) nf_pos_ = pos_b != nullptr ? pos_b[nf_row_] : last_pos0_ + nf_row_;
}

bool Verifier::route_top1_last(int T, int32_t* out) const {
    if (!rt_on_ || !rt_last_ok_ || T < 1 || T > strata::kernels::kVerifyMaxT || g_ == nullptr || out == nullptr) return false;
    const int64_t L = g_->n_layers;
    constexpr int64_t kRows = strata::kernels::kVerifyMaxT;
    std::vector<int32_t> dev((size_t) (L * kRows));   // device [layer][row] as the graphs wrote it
    const OnDevice on(device_);
    if (cudaMemcpy(dev.data(), rt_top1_, dev.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    for (int t = 0; t < T; ++t)
        for (int64_t l = 0; l < L; ++l) out[(int64_t) t * L + l] = dev[(size_t) (l * kRows + t)];
    return true;
}

bool Verifier::copy_logits(int t, float* host) const {
#if defined(STRATA_GPU_METAL)
    return strata::metal_engine::window_copy_logits(metal_, t, host);
#endif
    if (next_ != nullptr) return next_->copy_logits(t, host);   // a layer split: the head is on the last stage
    if (head_logits_ == nullptr || host == nullptr || t < 0 || n_vocab_ <= 0) return false;
    return cudaMemcpy(host, head_logits_ + (size_t) t * (size_t) n_vocab_, (size_t) n_vocab_ * sizeof(float),
                      cudaMemcpyDeviceToHost) == cudaSuccess;
}


// ================================ PIPELINED WINDOWS (see verify.hpp) ================================
//
// The window is run()'s, step for step: the same graph, the same staging, the same per-layer service (the PLE rows
// gathered while layer 0 is served, the zero-doorbell graph's one flag), the same commit graph.  Only the waits are
// split up: the host polls instead of spinning, so it can serve the other stage's window in between.

namespace {
double now_ms() { return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count(); }
}  // namespace

void Verifier::diag_pipelined(std::FILE* f, const char* name) const {
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    auto ev = [](cudaEvent_t e) {
        if (e == nullptr) return "none";
        const cudaError_t q = cudaEventQuery(e);
        return q == cudaSuccess ? "done" : q == cudaErrorNotReady ? "PENDING" : "error";
    };
    std::fprintf(f, "  %s: %s T=%d pos %lld served %lld/%lld; GPU rang %u, flags served %u A %u B %u; window event %s, "
                    "commit event %s (commit launched %d)\n", name, fl_active_ ? "IN FLIGHT" : "idle", last_t_,
                 (long long) last_pos0_, (long long) fl_k_, (long long) fl_total_, rd(h_seq_), rd(h_flag_), rd(h_flagA_),
                 rd(h_flagB_), ev(ev_done_), ev(ev_commit_), (int) commit_live_);
}

bool Verifier::capture_all(std::string& err) {
    const OnDevice on_device(device_);
    if (g_ == nullptr) { err = "verify: capture_all before init"; return false; }
    if (remote_opt_ != nullptr) { err = "verify: pipelined windows do not serve --remote-expert-opt"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    for (int T = 1; T <= max_t_; ++T)
        if (!capture(T, err)) return false;
    if (!capture_commit(err)) return false;
    if ((ev_done_ == nullptr && cudaEventCreateWithFlags(&ev_done_, cudaEventDisableTiming) != cudaSuccess) ||
        (ev_commit_ == nullptr && cudaEventCreateWithFlags(&ev_commit_, cudaEventDisableTiming) != cudaSuccess)) {
        err = "verify: event create failed";
        return false;
    }
    if (prof_on_ && prof_pin_ == nullptr &&
        cudaHostAlloc((void**) &prof_pin_, prof_h_.size() * 8, cudaHostAllocDefault) != cudaSuccess) {
        prof_pin_ = nullptr;   // the pipelined windows go unprofiled
        cudaGetLastError();
    }
    pl_ple_rows_.assign((size_t) strata::kernels::kVerifyMaxT * strata::kernels::PLE_N_HEADS, 0u);
    return true;
}

// The host staging of a pipelined window: run()'s (stage_inputs), and its PLE rows from `ple_prev` with their pages
// prefetched (they are gathered into the mapped rows when layer 0 is served, as run() does).
void Verifier::pl_stage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2]) {
    using namespace strata::kernels;
    if (g_verify_host_sync == 1) (void) cudaDeviceSynchronize();
    else if (g_verify_host_sync == 2) host_stage_probe(cs_, 2);
    stage_inputs(T, tokens, pos0);
    staged_ = false;   // a later run() stages its own window
    SessionState& ss = *ss_;
    fl_ple_ = ss.ple.ready() && ple_stage();
    if (fl_ple_) {
        int32_t prev[2] = {ple_prev[0], ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, pl_ple_rows_.data() + t * PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
            ss.ple.table->prefetch_rows(pl_ple_rows_.data() + t * PLE_N_HEADS);
        }
    }
    pl_prev_[0] = ple_prev[0];
    pl_prev_[1] = ple_prev[1];
}

bool Verifier::prestage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2], std::string& err) {
    if (fl_active_) { err = "verify: a window is in flight on this verifier"; return false; }
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    if (pl_ple_rows_.empty()) { err = "verify: pipelined window not prepared (capture_all)"; return false; }
    const Clock::time_point t0 = Clock::now();
    pl_stage(T, tokens, pos0, ple_prev);
    pl_prestaged_ = true;
    ms_host += ms_since(t0);
    return true;
}

bool Verifier::pl_launch(int T, const int32_t* tokens, int64_t pos0, std::string& err) {
    const OnDevice on_device(device_);
    if (fl_active_) { err = "verify: a window is already in flight on this verifier"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    if (exec_[T] == nullptr || commit_exec_ == nullptr || ev_done_ == nullptr || pl_ple_rows_.empty()) {
        err = "verify: pipelined window not prepared (capture_all)";
        return false;
    }
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    stopp_prepare();   // STRATA_LOOP_STOPP: the stop ids into the mapped buffer (no-op when off)
    if (lb_ == 0) router_trace_tokens(tokens, T);   // STRATA_ROUTER_TRACE (measurement)
    const Clock::time_point t0 = Clock::now();
    last_batch_ = false;
    bool staged = pl_prestaged_ && last_t_ == T && last_pos0_ == pos0;
    for (int t = 0; staged && t < T; ++t) staged = last_tokens_[t] == tokens[t];
    if (staged && ss.ple.ready() && ple_stage())
        staged = pl_prev_[0] == ss.ple_prev[0] && pl_prev_[1] == ss.ple_prev[1];
    pl_prestaged_ = false;
    if (!staged) pl_stage(T, tokens, pos0, ss.ple_prev);
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    fl_T_ = T;
    fl_k_ = 0;
    fl_total_ = (int64_t) sched_.size() * G;   // (the loop's steps)
    fl_prof_ = prof_on_ && G == 1 && prof_pin_ != nullptr;
    if (trace_h_ != nullptr) std::memset(trace_h_, 0, trace_n_ * 8);   // #649: this window's breadcrumbs only
    std::atomic_thread_fence(std::memory_order_seq_cst);
    trace_ev("WINDOW (pipelined)", -1, -1, pos0 * 16 + T);
    ms_host += ms_since(t0);
    la_learn_before_launch(T);
    seg_passes_run_ = 0;   // the pipelined path runs the single graph: every pass
    seg_conf_in_ = NAN; seg_conf_win_ = NAN; seg_shadow_now_ = false; seg_stop_cut_ = -1;   // (and no confidence: a stale one must not reach the next window)
    const cudaError_t le = cudaGraphLaunch(exec_[T], cs_);
    if (le == cudaSuccess && !la_learn_after_launch(T, err)) return false;
    trace_ev("LAUNCHED", -1, -1, (int64_t) le);
    if (le != cudaSuccess) { err = std::string("verify: launch: ") + cudaGetErrorString(le); return false; }
    if (fl_prof_) cudaMemcpyAsync(prof_pin_, prof_, prof_h_.size() * 8, cudaMemcpyDeviceToHost, cs_);
    if (cudaEventRecord(ev_done_, cs_) != cudaSuccess) { err = "verify: event record failed"; return false; }
    (void) cudaStreamQuery(cs_);   // WDDM: submit now
    fl_active_ = true;
    fl_since_ms_ = fl_flush_ms_ = fl_launch_ms_ = now_ms();
    return true;
}

int Verifier::service(PoolMultiFn pool, void* user, std::string& err) {
    if (!fl_active_) return 1;
    if (fl_k_ >= fl_total_) return 1;
    // Nothing rang yet and neither the WDDM flush nor the timeout below is due: return before any CUDA call.  The
    // pipelined loop asks both stages' windows this millions of times a second while they wait on their doorbells,
    // and the device switch (OnDevice: cudaGetDevice and two cudaSetDevice) made that a few driver calls each time:
    // 919 million passes before the host stalled inside one of those cudaSetDevice calls with both stages waiting
    // on it (0.1.41, Windows, an RTX 3060 + RTX 5070 Ti split).  The same answer as the loop below gives.
    if (!ar_on() && *(volatile uint32_t*) h_seq_ < (uint32_t) (fl_k_ + 1)) {
        const double now = now_ms();
        if (now - fl_flush_ms_ <= 2.0 && now - fl_since_ms_ <= 20000.0) return 0;
    }
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const int T = fl_T_;
    // the PLE rows into the mapped staging (layer 1's pre() copies them once flag 1 is up), as run() does at k == 0
    auto gather_ple = [&]() -> bool {
        if (!fl_ple_) return true;
        const Clock::time_point tp = Clock::now();
        if (!ss.ple.table->gather_batch(pl_ple_rows_.data(), (size_t) T, h_ple_, err)) return false;
        engram_window(h_tok_, T, pl_prev_);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        ms_host += ms_since(tp);
        return true;
    };
    if (ar_on()) {   // the zero-doorbell graph never rings: it waits only for flag 1 (stage 0's PLE rows).
        // Per-window: with a loan in flight (ar_off_) the doorbell graph needs the per-layer service below.
        if (!gather_ple()) return -1;
        *(volatile uint32_t*) h_flag_ = 1;
        fl_k_ = fl_total_;
        progress_tick();
        return 1;
    }
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
    while (fl_k_ < fl_total_) {
        const int64_t l = sched_[(size_t) (fl_k_ / G)].layer;
        const uint32_t want = (uint32_t) (fl_k_ + 1);
        if (*(volatile uint32_t*) h_seq_ < want) {
            const double now = now_ms();
            if (now - fl_flush_ms_ > 2.0) {   // flush WDDM and notice a dead graph, as run() does
                fl_flush_ms_ = now;
                const cudaError_t q = cudaEventQuery(ev_done_);
                if (q != cudaErrorNotReady && *(volatile uint32_t*) h_seq_ < want) {
                    trace_ev("NEVER-RANG", fl_k_, l, (int64_t) q);
                    err = "verify: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return -1;
                }
                (void) cudaStreamQuery(cs_);
            }
            if (now - fl_since_ms_ > 20000.0) {   // #267: no spin kernel may outlive the engine
                trace_ev("TIMEOUT", fl_k_, l, 0);
                err = "verify: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return -1;
            }
            return 0;
        }
        const Clock::time_point b = Clock::now();
        ms_wait += now_ms() - fl_since_ms_;
        const int grp = (int) (fl_k_ % G);
        cur_layer_ = want - 1;
        set_plan_slot(grp);
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        progress_at("verify window (pipelined): the CPU experts of layer", l);
        strata::core::expert_dispatch_set_weights(h_w_ + (size_t) tb * ss.k);   // STRATA_TAIL_WEIGHT reads the slice's router weights
        strata::core::expert_dispatch_set_standin(h_cand_ != nullptr ? h_cand_ + (size_t) tb * ss.k : nullptr);   // STRATA_CAPTURE (null: off)
        if (rs_n_ > 0) strata::core::expert_dispatch_set_scores(h_rs_ids_ + (size_t) tb * rs_n_, h_rs_lg_ + (size_t) tb * rs_n_);   // STRATA_ROUTER_TRACE_SCORES
        if (aw_M_ > 0) attnw_dispatch(l, tb, n);   // STRATA_ATTNW_DECODE: this layer's rows' window (off: nothing)
        strata::core::expert_dispatch_set_counting(loop_counts_step(sched_[(size_t) (fl_k_ / G)].pass));
        strata::core::latent_visit_current() = (int64_t) (fl_k_ / G);   // E14: the plan step whose D rows the latent share waits for
        qdh_host_hop(l, tb, n, (int) sched_[(size_t) (fl_k_ / G)].pass);   // QDH pool rows: the donor picks' host compute, before the doorbell is released (no-op unless a pool row)
        if (pool != nullptr)
            pool(user, h_x_ + (size_t) tb * g.n_embd, h_ids_ + (size_t) tb * ss.k, n, ss.k,
                 h_ymiss_ + (size_t) tb * ss.k * g.n_embd, l);
        strata::core::expert_dispatch_set_standin(nullptr);
        if (rs_n_ > 0) strata::core::expert_dispatch_set_scores(nullptr, nullptr);   // STRATA_ROUTER_TRACE_SCORES: cleared after the call
        if (aw_M_ > 0) strata::core::expert_dispatch_set_attnw(nullptr, nullptr, 0);   // STRATA_ATTNW_DECODE: cleared after the call
        strata::core::expert_dispatch_set_weights(nullptr);
        strata::core::expert_dispatch_set_counting(true);
        if (g_trace) trace_ev(*(volatile uint32_t*) h_flagA_ == want ? "SERVED" : "SERVED-NO-PLAN-YET", fl_k_, l,
                              (int64_t) ms_since(b));
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag_b_ordered(want);   // behind any copy still queued from an earlier layer
        }
        if (fl_k_ == 0 && !gather_ple()) return -1;
        *(volatile uint32_t*) h_flag_ = want;
        ++fl_k_;
        ms_pool += ms_since(b);
        fl_since_ms_ = fl_flush_ms_ = now_ms();
    }
    return 1;
}

bool Verifier::done(std::string& err) {
    if (!fl_active_ || fl_k_ < fl_total_) return false;
    const OnDevice on_device(device_);
    const cudaError_t q = cudaEventQuery(ev_done_);
    if (q == cudaErrorNotReady) {
        const double now = now_ms();
        if (now - fl_flush_ms_ > 2.0) { fl_flush_ms_ = now; (void) cudaStreamQuery(cs_); }
        if (now - fl_since_ms_ > 20000.0) {   // every layer served, and the graph still runs: #267 as above
            err = "verify: the window never finished" + released_note(release_gpu_waits(5000));
        }
        return false;
    }
    if (q != cudaSuccess) { err = std::string("verify: ") + cudaGetErrorString(q); return false; }
    if (copy_used_) {   // no host function of this window may raise flag B in the next one
        if (cudaStreamQuery(copy_) == cudaErrorNotReady) return false;
        copy_used_ = false;
    }
    return true;
}

bool Verifier::pl_finish(int32_t* out, std::string& err) {
    using namespace strata::kernels;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    fl_active_ = false;
    if (fl_prof_) accumulate_profile(prof_pin_);
    ++windows;
    trace_ev("DONE (pipelined)", -1, -1, (int64_t) (now_ms() - fl_launch_ms_));
    if (le_ < g.n_layers) return true;   // an earlier stage: the hand-off is written
    const int T = fl_T_;
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    if (head_sampling_ && (sampled || hist_d_ != nullptr || sampling_.logit_bias != nullptr || pos_bias_on_)) {   // run()'s host-side sampling, Philox(seed, pos0 + t)
        SamplerParams sp = sampling_;
        if (pos_bias_on_) { sp.pos_bias_tok = pos_bias_tok_d_; sp.pos_bias_val = pos_bias_val_d_; }
        sp.counter = (uint64_t) last_pos0_;
        sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = "verify: the head sampling failed";
            return false;
        }
    }
    if (out != nullptr)
        for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    if (out != nullptr) stopp_window(T, last_tokens_, out);   // STRATA_LOOP_STOPP (no-op when off)
    if (out != nullptr) qdh_gate_window(T, last_tokens_, out);   // QDH demand gate (no-op unless a row is gated): done() has seen the window finish
    loop_skip_window();                                        // STRATA_LOOP_SKIP=measure (no-op when off): done() has seen the window finish
    own_learn_window();                                        // the own learner (no-op when off): done() has seen the window finish
    note_nonfinite(T, nullptr);
    if (dtr_ != nullptr && T == last_t_)   // STRATA_DRAFT_TRACE (measurement): the window pl_launch staged
        draft_trace_write(T, last_tokens_, last_pos0_, h_out_);
    progress_beat();
    return true;
}

void Verifier::draft_trace_write(int T, const int32_t* tokens, int64_t pos0, const int32_t* out) {
    DraftTrace& d = draft_trace();
    const int64_t N = g_->n_embd, HC = g_->hc, L = (int64_t) d.layers.size();
    std::vector<float> res((size_t) (L * max_t_ * HC * N));
    if (cudaMemcpy(res.data(), dtr_, res.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    std::vector<uint16_t> row((size_t) (T * L * N));
    for (int t = 0; t < T; ++t)
        for (int64_t s = 0; s < L; ++s) {
            const float* r = res.data() + ((size_t) s * max_t_ + t) * HC * N;   // HC streams of N, stream-major
            uint16_t* o = row.data() + ((size_t) t * L + s) * N;
            for (int64_t i = 0; i < N; ++i) {
                float m = 0.0f;
                for (int64_t h = 0; h < HC; ++h) m += r[h * N + i];
                m /= (float) HC;
                uint32_t b;
                std::memcpy(&b, &m, 4);
                b += 0x7fffu + ((b >> 16) & 1u);   // bf16, round to nearest even (the values are finite: the NaN guard reports otherwise)
                o[i] = (uint16_t) (b >> 16);
            }
        }
    std::vector<int32_t> picks((size_t) T);
    for (int t = 0; t < T; ++t) picks[(size_t) t] = ((const volatile int32_t*) out)[t];
    std::lock_guard<std::mutex> lk(d.mu);
    if (d.f == nullptr) return;
    if (!d.header) {
        const uint32_t hdr[4] = {0x31544644u /* "DFT1" */, (uint32_t) L, (uint32_t) N, (uint32_t) HC};
        std::fwrite(hdr, 4, 4, d.f);
        std::fwrite(d.layers.data(), 4, d.layers.size(), d.f);
        d.header = true;
    }
    const int32_t t32 = T;
    std::fwrite(&pos0, 8, 1, d.f);
    std::fwrite(&t32, 4, 1, d.f);
    std::fwrite(tokens, 4, (size_t) T, d.f);
    std::fwrite(picks.data(), 4, (size_t) T, d.f);
    std::fwrite(row.data(), 2, row.size(), d.f);
    std::fflush(d.f);
}

bool Verifier::pl_commit_async(int n_keep, std::string& err) {
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
    if (commit_exec_ == nullptr || ev_commit_ == nullptr) { err = "verify: pipelined commit not prepared"; return false; }
    const Clock::time_point t0 = Clock::now();
    if (commit_live_) {   // its graph reads the words below when it starts: the previous one has (a window ago)
        cudaError_t q;
        while ((q = cudaEventQuery(ev_commit_)) == cudaErrorNotReady) _mm_pause();
        if (q != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(q); return false; }
    }
    h_commit_[0] = n_keep;
    h_commit_[1] = n_keep - 1;
    for (int t = 0; t < max_t_; ++t) h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const cudaError_t le = cudaGraphLaunch(commit_exec_, cs_);
    if (le != cudaSuccess) { err = std::string("verify: commit launch: ") + cudaGetErrorString(le); return false; }
    if (cudaEventRecord(ev_commit_, cs_) != cudaSuccess) { err = "verify: event record failed"; return false; }
    (void) cudaStreamQuery(cs_);
    commit_live_ = true;
    if (ple_stage())
        for (int t = 0; t < n_keep; ++t) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[t];
        }
    ms_commit += ms_since(t0);
    return true;
}

void Verifier::absorb_stats(Verifier& o) {
    ms_wait += o.ms_wait; ms_pool += o.ms_pool; ms_host += o.ms_host; ms_commit += o.ms_commit;
    windows += o.windows;
    o.ms_wait = o.ms_pool = o.ms_host = o.ms_commit = 0;
    o.windows = 0;
    for (int k = 0; k < 2; ++k)
        for (int i = 0; i < kProfPer; ++i) { prof_sum_[k][i] += o.prof_sum_[k][i]; o.prof_sum_[k][i] = 0; }
    prof_windows_ += o.prof_windows_;
    o.prof_windows_ = 0;
}

}  // namespace strata::core

// ================================ STRATA_MASK=learn (opt-in) ================================
// The mask learns from the model's own divergence on the user's traffic (the DeepSeek port, ds4 DS4_MASK=learn).  A flip re-check cuts a
// decode window at its row r; the next window runs exact and its row 0 re-decides that position.  D = KL(exact || the cut row's first pass)
// is shared over the row's replaced picks (w x gap) as harm; every replaced pick of a decode row is exposure.  A (layer, expert) harm rate
// = harm / exposure (both decayed).  The masked experts are the lowest-rate ones among the least-used (the profile seeds them), up to the
// share p; p follows the re-checks' agreement; an expert with enough exposure and a rate under its layer's 10th percentile is masked at
// every rank (level 2).  The table is in mask-learn-<model>.bin beside the stand-in tuning file.
namespace strata::core {
namespace {
constexpr double kMlP0 = 0.05, kMlPMax = 0.95;
constexpr long long kMlMaskEvery = 256, kMlDecayEvery = 8192, kMlSampleEvery = 64, kMlSaveEvery = 4096;
constexpr double kMlMinAg = 32.0, kMlMinExpo = 256.0;
constexpr double kMlMinSide = 16.0, kMlPMin = 0.025;   // re-checks needed on each side of the comparison; the share's floor
constexpr int kMlMinPop = 8;
constexpr double kMtStepP = 0.025, kMtStepG = 0.1;   // a mask test's candidate: one step of the share p and of the level-2 fraction g
constexpr long long kMlControlEvery = 8;   // STRATA_MASK_RESIDENT: one decode window in 8 is a control (no mask moves), so p and g get their "without" side

struct MaskLearnState {
    struct Pick {
        int64_t l, e;
        double x;
    };
    int64_t nl = 0, ne = 0;
    std::vector<int64_t> pos;        // [nl][ne] the profile rank of each pair (higher = less used; INT64_MAX: not ranked)
    std::vector<double> harm, expo;  // [nl][ne] decayed
    std::vector<uint8_t> lv;         // [nl][ne] 0 unmasked, 1 masked (the rank rule), 2 masked at every rank
    std::vector<uint32_t> stamp;     // [nl][ne] dedup of one row's entries
    uint32_t stamp_id = 0;
    // STRATA_MASK_RESIDENT: the SSD demand per (layer, expert): the router's picks that are not cheap, decayed (cost); cost_last is the device
    // counter as last read (its deltas are added to cost); dem_tot / dem_mask count the deltas since the request's line (all, and on masked experts)
    std::vector<double> cost;
    std::vector<uint32_t> cost_last;
    long long dem_tot = 0, dem_mask = 0;
    double p = kMlP0;
    // the depth of the mask at level 2: at most round(g x the layer's masked count) of a layer's graduated experts are level 2 (the lowest
    // harm rates first); g is a mask test's second number (STRATA_MASK=learn x AUTO), starts at the loaded table's level-2 share (else 0.25)
    double g = 0.25;
    // the running mask test (mask_test_begin): its candidate (p, g) and direction, the arms' levels (0 base, 1 candidate), the arm on the device
    // (-1: none yet), and the direction state (first direction, stage 0 / 1: as the budget test's)
    bool mt_on = false;
    int mt_d = -1, mt_cur = -1, mt_first = -1, mt_stage = 0;
    int mt_win_d = 0;                // unused since the paired test (kept at 0 for the file format): the two-wins rule is gone
    double mt_step = 1.0;            // the step's multiple (p step kMtStepP x it, g step kMtStepG x it): x2 after a move in the same direction
    int mt_last_move = 0;            // as the last move (to 8), halved after a loss (to 1) - the budget test's growing step (7 Nov: from 0.35 the
                                     // fixed 0.025 steps needed ~44 winning tests to reach the depth the live run had found)
    double mt_cand_p = 0.0, mt_cand_g = 0.0;
    std::vector<uint8_t> mt_lv[2];
    double ag_ok = 0.0, ag_tot = 0.0;
    // the re-checks split by whether the mask moved a pick in the cut row (flips, count; decayed): the share follows the flips the mask
    // ADDS beyond the stand-ins' (6 Nov: re-checks are close calls that flip often whatever the mask does; raw agreement only shrank p)
    double fm = 0.0, nm = 0.0, fs = 0.0, fsn = 0.0;
    long long tok = 0, nrc = 0;      // the kept decode tokens; the non-cut windows (every kMlSampleEvery-th is read)
    double dsum = 0.0;
    long long dn = 0;
    std::string path;
    bool pend = false;               // the pending cut: its row's replaced picks, their risk sum, the stand-in window's top-1
    int32_t pend_tok = -1;
    std::vector<Pick> pend_picks;
    double pend_sum = 0.0;
    bool pend_masked = false;        // the pending row has a mask move
    std::vector<double> pend_rx;     // the pending row's event risks (the concentration counter)
    strata::core::risk::RowShares pend_rc;   // ... their shares (top 1/3/10, events to 50/80/90%), kept until the verdict
    strata::core::risk::Concentration rc;    // the request's swap risk concentration, by the verdict (flipped / held)
    // the churn line: the levels that went up (lv_up) and down (lv_down) in the relevels since the last report (STRATA_MASK_RESIDENT)
    long long lv_up = 0, lv_down = 0;
};
std::shared_ptr<MaskLearnState> g_mlr;

size_t mlr_at(const MaskLearnState& s, int64_t l, int64_t e) { return (size_t) l * (size_t) s.ne + (size_t) e; }

// The levels of every layer for the share p and the level-2 fraction g, from the scores (s.lv only orders the keep set).  The pool is the
// least-used pairs by the profile (2 p n of them), the lowest rates first; the masked set (p n per layer) keeps the current level-2 pairs
// first.  Level 2 goes to the graduated ones (enough exposure, a rate under the layer's 10th percentile), the lowest rates first, at most
// round(g x the layer's masked count) of them.  A layer with no ranked pair gets none.
void mlr_levels(const MaskLearnState& s, double p, double g, std::vector<uint8_t>& out) {
    const int64_t ne = s.ne;
    const int64_t per = (int64_t) std::floor(p * (double) ne + 1e-9);
    const int64_t pool_n = std::min<int64_t>(ne, 2 * per);
    const bool res_rule = mask_resident_on();   // STRATA_MASK_RESIDENT: the pool is the most expensive experts (SSD demand), not the least used
    out.assign((size_t) (s.nl * ne), 0);
    std::vector<double> rate((size_t) ne), pop;
    std::vector<int> ord((size_t) ne), keep, cand, grad_set;
    for (int64_t il = 0; il < s.nl; ++il) {
        const uint8_t* lv = s.lv.data() + (size_t) il * (size_t) ne;
        uint8_t* nlv = out.data() + (size_t) il * (size_t) ne;
        const double* hm = s.harm.data() + (size_t) il * (size_t) ne;
        const double* ex = s.expo.data() + (size_t) il * (size_t) ne;
        const int64_t* pr = s.pos.data() + (size_t) il * (size_t) ne;
        const double* cs = res_rule ? s.cost.data() + (size_t) il * (size_t) ne : nullptr;
        bool ranked = false;
        if (res_rule) {
            double tot = 0.0;
            for (int64_t e = 0; e < ne; ++e) tot += cs[e];
            ranked = tot > 0.0;   // STRATA_MASK_RESIDENT: a layer with no SSD demand gets nothing masked
        } else
            for (int64_t e = 0; e < ne; ++e) ranked = ranked || pr[e] != INT64_MAX;
        if (!ranked) continue;
        pop.clear();
        for (int64_t e = 0; e < ne; ++e) {
            rate[(size_t) e] = hm[e] / std::max(1.0, ex[e]);
            if (ex[e] >= kMlMinExpo) pop.push_back(rate[(size_t) e]);
        }
        const bool grad = (int) pop.size() >= kMlMinPop;
        double p10 = 0.0;
        if (grad) {
            std::sort(pop.begin(), pop.end());
            p10 = pop[pop.size() / 10];
        }
        int64_t masked = 0;
        // the masked set: the current level-2 pairs first (the lowest rates first), then the pool's least-used pairs (higher profile rank
        // first; ties: the lower id), the lowest rates first
        keep.clear();
        for (int64_t e = 0; e < ne; ++e)
            if (lv[e] == 2) keep.push_back((int) e);
        std::stable_sort(keep.begin(), keep.end(), [&](int a, int b) { return rate[(size_t) a] < rate[(size_t) b]; });
        for (int e : keep) {
            if (masked >= per) break;
            nlv[(size_t) e] = 1;
            ++masked;
        }
        for (int64_t e = 0; e < ne; ++e) ord[(size_t) e] = (int) e;
        cand.clear();
        if (res_rule) {
            // STRATA_MASK_RESIDENT: the pool is the most expensive experts (SSD demand, ties: the lower id), the first pool_n of them not masked
            // yet; only those with measured harm (exposure >= kMlMinAg) are candidates, the lowest harm rate first (below)
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return cs[a] > cs[b]; });
            int64_t pooled = 0;
            for (int64_t q = 0; q < ne && pooled < pool_n; ++q) {
                const int e = ord[(size_t) q];
                if (nlv[(size_t) e] != 0) continue;
                ++pooled;
                if (ex[e] >= kMlMinAg) cand.push_back(e);
            }
        } else {
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return pr[a] > pr[b]; });
            for (int64_t q = 0; q < pool_n; ++q)
                if (nlv[(size_t) ord[(size_t) q]] == 0) cand.push_back(ord[(size_t) q]);
        }
        std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return rate[(size_t) a] < rate[(size_t) b]; });
        for (int e : cand) {
            if (masked >= per) break;
            nlv[(size_t) e] = 1;
            ++masked;
        }
        // level 2: the graduated masked pairs (enough exposure and a rate under the 10th percentile), at most round(g x masked), lowest first
        if (grad) {
            grad_set.clear();
            for (int64_t e = 0; e < ne; ++e)
                if (nlv[(size_t) e] == 1 && ex[e] >= kMlMinExpo && rate[(size_t) e] < p10) grad_set.push_back((int) e);
            std::stable_sort(grad_set.begin(), grad_set.end(), [&](int a, int b) { return rate[(size_t) a] < rate[(size_t) b]; });
            const int64_t cap = (int64_t) std::lround(g * (double) masked);
            for (size_t i = 0; i < grad_set.size() && (int64_t) i < cap; ++i) nlv[(size_t) grad_set[i]] = 2;
        }
    }
}

// The levels for the state's (p, g); true when they changed.
bool mlr_relevel(MaskLearnState& s) {
    std::vector<uint8_t> nlv;
    mlr_levels(s, s.p, s.g, nlv);
    const bool changed = nlv != s.lv;
    if (changed && nlv.size() == s.lv.size())   // the churn line: each entry's level change, up or down
        for (size_t i = 0; i < nlv.size(); ++i) {
            if (nlv[i] > s.lv[i]) ++s.lv_up;
            else if (nlv[i] < s.lv[i]) ++s.lv_down;
        }
    s.lv = std::move(nlv);
    return changed;
}

// STRATA_MASK=learn x AUTO: the mask test's direction state, as the budget test's (auto_next_stage): a win keeps the direction first;
// a loss tries the other direction; both lost: the other direction first next round.
void mt_next_stage(int& first, int& stage, bool won, int d) {
    paired::DirState ds{first, stage};
    ds.update(won, d);
    first = ds.first;
    stage = ds.stage;
}

// STRATA_MASK_RESIDENT: the device's SSD-demand counters since the last read; each delta joins the decayed cost, and the request's counts
// (all demand, and the demand on experts the mask holds).  The counters are never reset, so a wrapped u32 delta is still right.
void mlr_read_cost(MaskLearnState& s) {
    std::vector<uint32_t> cur;
    const size_t cnt = (size_t) s.nl * (size_t) s.ne;
    if (!strata::kernels::route_mask_cost_read(cur) || cur.size() != cnt || s.cost_last.size() != cnt || s.cost.size() != cnt) return;
    for (size_t i = 0; i < cnt; ++i) {
        const uint32_t d = cur[i] - s.cost_last[i];
        s.cost_last[i] = cur[i];
        if (d == 0) continue;
        s.cost[i] += (double) d;
        s.dem_tot += d;
        if (s.lv[i] >= 1) s.dem_mask += d;
    }
}

// Every kMlMaskEvery kept tokens the masks move: p follows the re-checks' agreement (98% up, under 95% down), then the levels; the changed rows go
// to the device.  While a mask test runs its arms' levels are fixed (the test's end relevels): the harm and exposure keep learning.
void mlr_update(MaskLearnState& s) {
    const bool res_rule = mask_resident_on();
    if (res_rule) mlr_read_cost(s);
    if (s.mt_on) return;
    // the flip rate of re-checks with a mask move against those without (the stand-ins' own): > 2 SE above -> p -0.05; within 1 SE -> +0.025
    // STRATA_MASK_RESIDENT: g moves with p (-0.1 with -0.05, +0.1 with +0.025); there is no mask test to set it
    if (s.nm >= kMlMinSide && s.fsn >= kMlMinSide) {
        const double rm = s.fm / s.nm, rs = s.fs / s.fsn, r = (s.fm + s.fs) / (s.nm + s.fsn);
        const double se = std::sqrt(std::max(1e-9, r * (1.0 - r) * (1.0 / s.nm + 1.0 / s.fsn)));
        if (rm - rs > 2.0 * se) {
            s.p = std::max(kMlPMin, s.p - 0.05);
            if (res_rule) s.g = std::max(0.0, s.g - 0.1);
        } else if (rm - rs < se) {
            s.p = std::min(kMlPMax, s.p + 0.025);
            if (res_rule) s.g = std::min(1.0, s.g + 0.1);
        }
    }
    // the upload is tried every round (it compares rows itself): a failed one is retried, not only when the levels change again
    (void) mlr_relevel(s);
    if (!strata::kernels::route_mask_update(s.lv)) std::fprintf(stderr, "strata: STRATA_MASK=learn: the mask rows not uploaded\n");
}

// The table file: "MLRN", version 5, nl, ne, p, the agreement's two sums, the re-checks' split (4 sums), the kept token count, g, the mask
// test's progress (version 4: mt_step as a double, then mt_first, mt_stage, mt_win_d, mt_last_move as int32), then harm and exposure (double),
// the levels, and (version 5) the SSD demand cost (double, [nl][ne]).  Versions 1 and 2 have no g (it is the loaded levels' level-2 share);
// versions 1 to 3 have no test progress (the defaults); versions 1 to 4 have no cost (zero).
// A running test (mt_on) is not saved: the direction state, the step and an unconfirmed win carry over, the test itself starts again.
bool mlr_save(const MaskLearnState& s, const std::string& path, std::string& msg) {
    const std::string tmp = path + ".tmp";
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) {
        msg = "cannot open " + tmp;
        return false;
    }
    const uint32_t ver = 5;   // 2: + the mask/stand-in split of the re-checks; 3: + g; 4: + the mask test's direction state, step and unconfirmed win; 5: + cost
    const double split[4] = {s.fm, s.nm, s.fs, s.fsn};
    const int32_t nl = (int32_t) s.nl, ne = (int32_t) s.ne;
    const long long tok = s.tok;
    const double g = s.g;
    const int32_t mt_first = s.mt_first, mt_stage = s.mt_stage, mt_win_d = s.mt_win_d, mt_last_move = s.mt_last_move;
    bool ok = std::fwrite("MLRN", 1, 4, f) == 4 && std::fwrite(&ver, sizeof ver, 1, f) == 1 && std::fwrite(&nl, sizeof nl, 1, f) == 1 &&
              std::fwrite(&ne, sizeof ne, 1, f) == 1 && std::fwrite(&s.p, sizeof s.p, 1, f) == 1 && std::fwrite(&s.ag_ok, sizeof s.ag_ok, 1, f) == 1 &&
              std::fwrite(&s.ag_tot, sizeof s.ag_tot, 1, f) == 1 && std::fwrite(split, sizeof(double), 4, f) == 4 && std::fwrite(&tok, sizeof tok, 1, f) == 1 &&
              std::fwrite(&g, sizeof g, 1, f) == 1 &&
              std::fwrite(&s.mt_step, sizeof s.mt_step, 1, f) == 1 && std::fwrite(&mt_first, sizeof mt_first, 1, f) == 1 &&
              std::fwrite(&mt_stage, sizeof mt_stage, 1, f) == 1 && std::fwrite(&mt_win_d, sizeof mt_win_d, 1, f) == 1 &&
              std::fwrite(&mt_last_move, sizeof mt_last_move, 1, f) == 1 &&
              std::fwrite(s.harm.data(), sizeof(double), s.harm.size(), f) == s.harm.size() &&
              std::fwrite(s.expo.data(), sizeof(double), s.expo.size(), f) == s.expo.size() &&
              std::fwrite(s.lv.data(), 1, s.lv.size(), f) == s.lv.size() &&
              std::fwrite(s.cost.data(), sizeof(double), s.cost.size(), f) == s.cost.size();
    ok = std::fclose(f) == 0 && ok;
    std::error_code ec;   // replaces an existing file on Windows too (std::rename does not; issue #8)
    if (ok) std::filesystem::rename(tmp, path, ec);
    if (!ok || ec) {
        msg = "not written: " + path;
        return false;
    }
    return true;
}

// The saved table, when its version and shape are this model's (else the fresh start stays).  Nothing is changed on a mismatch.
bool mlr_load(MaskLearnState& s, const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    const size_t cnt = (size_t) s.nl * (size_t) s.ne;
    char magic[4] = {0, 0, 0, 0};
    uint32_t ver = 0;
    int32_t nl = 0, ne = 0;
    double p = 0.0, ok = 0.0, tot = 0.0;
    long long tok = 0;
    double g = 0.0;
    double mt_step = 1.0;
    int32_t mt_first = -1, mt_stage = 0, mt_win_d = 0, mt_last_move = 0;   // (version 4 only; the defaults otherwise)
    std::vector<double> harm(cnt), expo(cnt);
    std::vector<uint8_t> lv(cnt);
    std::vector<double> cost(cnt, 0.0);       // (version 5 only; zero before)
    double split[4] = {0.0, 0.0, 0.0, 0.0};   // (version 1: the scores kept, the split starts empty)
    bool good = std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "MLRN", 4) == 0 && std::fread(&ver, sizeof ver, 1, f) == 1 &&
                (ver >= 1 && ver <= 5) &&
                std::fread(&nl, sizeof nl, 1, f) == 1 && std::fread(&ne, sizeof ne, 1, f) == 1 && nl == s.nl && ne == s.ne &&
                std::fread(&p, sizeof p, 1, f) == 1 && std::fread(&ok, sizeof ok, 1, f) == 1 && std::fread(&tot, sizeof tot, 1, f) == 1 &&
                (ver == 1 || std::fread(split, sizeof(double), 4, f) == 4) && std::fread(&tok, sizeof tok, 1, f) == 1 &&
                (ver < 3 || std::fread(&g, sizeof g, 1, f) == 1) &&
                (ver < 4 || (std::fread(&mt_step, sizeof mt_step, 1, f) == 1 && std::fread(&mt_first, sizeof mt_first, 1, f) == 1 &&
                             std::fread(&mt_stage, sizeof mt_stage, 1, f) == 1 && std::fread(&mt_win_d, sizeof mt_win_d, 1, f) == 1 &&
                             std::fread(&mt_last_move, sizeof mt_last_move, 1, f) == 1)) &&
                std::fread(harm.data(), sizeof(double), cnt, f) == cnt && std::fread(expo.data(), sizeof(double), cnt, f) == cnt &&
                std::fread(lv.data(), 1, cnt, f) == cnt &&
                (ver < 5 || std::fread(cost.data(), sizeof(double), cnt, f) == cnt);
    std::fclose(f);
    if (!good) return false;
    if (ver < 3) {   // g: the loaded levels' level-2 share of the masked pairs (0.25 when nothing is masked)
        long long masked = 0, level2 = 0;
        for (uint8_t v : lv) {
            masked += v != 0;
            level2 += v == 2;
        }
        g = masked > 0 ? (double) level2 / (double) masked : 0.25;
    }
    s.g = std::min(1.0, std::max(0.0, g));
    if (ver >= 4) {   // the mask test's progress (a running test is not resumed: mt_on stays as it is)
        s.mt_step = std::min(8.0, std::max(1.0, mt_step));
        s.mt_first = mt_first == 1 || mt_first == -1 ? mt_first : -1;
        s.mt_stage = mt_stage == 0 || mt_stage == 1 ? mt_stage : 0;
        s.mt_win_d = mt_win_d == 0 || mt_win_d == 1 || mt_win_d == -1 ? mt_win_d : 0;
        s.mt_last_move = mt_last_move == 0 || mt_last_move == 1 || mt_last_move == -1 ? mt_last_move : 0;
    } else {
        s.mt_step = 1.0;
        s.mt_first = -1;
        s.mt_stage = 0;
        s.mt_win_d = 0;
        s.mt_last_move = 0;
    }
    s.p = std::min(kMlPMax, std::max(kMlPMin, p));
    s.ag_ok = ok;
    s.ag_tot = tot;
    s.fm = split[0];
    s.nm = split[1];
    s.fs = split[2];
    s.fsn = split[3];
    s.tok = tok;
    s.harm = std::move(harm);
    s.expo = std::move(expo);
    s.lv = std::move(lv);
    s.cost = std::move(cost);
    return true;
}

// Exposure: each row's replaced picks of a read list (layer and expert in range), each counted once per row, by w.
void mlr_expose_rows(MaskLearnState& s, const strata::kernels::MaskEvs& ev, int rows, double w) {
    for (int r = 0; r < rows && r < strata::kernels::kMaskEvRows; ++r) {
        ++s.stamp_id;
        const unsigned n = std::min<unsigned>(ev.n[r], (unsigned) strata::kernels::kMaskEvCap);
        for (unsigned i = 0; i < n; ++i) {
            const strata::kernels::MaskEv& a = ev.e[r][i];
            if (a.layer < 0 || a.layer >= s.nl || a.expert < 0 || a.expert >= s.ne) continue;
            const size_t k = mlr_at(s, a.layer, a.expert);
            if (s.stamp[k] == s.stamp_id) continue;
            s.stamp[k] = s.stamp_id;
            s.expo[k] += w;
        }
    }
}

}  // namespace

// STRATA_MASK as it applies (default since 7 Nov): unset -> "learn" when the route-resident stand-ins it learns from are configured.
const char* mask_env() {
    const char* v = std::getenv("STRATA_MASK");
    if (v != nullptr) return v;
    return std::getenv("STRATA_ROUTE_RESIDENT") != nullptr ? "learn" : nullptr;
}

bool mask_learn_env() {
    const char* v = mask_env();
    return v != nullptr && std::strcmp(v, "learn") == 0;
}

bool mask_learn_seeded() { return g_mlr != nullptr; }

std::vector<uint8_t> mask_learn_begin(int64_t n_layers, int64_t n_expert, const std::vector<int64_t>& pos) {
    if (n_layers < 1 || n_expert < 1 || pos.size() != (size_t) (n_layers * n_expert)) return {};
    auto s = std::make_shared<MaskLearnState>();
    s->nl = n_layers;
    s->ne = n_expert;
    s->pos = pos;
    const size_t cnt = (size_t) (n_layers * n_expert);
    s->harm.assign(cnt, 0.0);
    s->expo.assign(cnt, 0.0);
    s->lv.assign(cnt, 0);
    s->stamp.assign(cnt, 0u);
    s->cost.assign(cnt, 0.0);
    s->cost_last.assign(cnt, 0u);
    mlr_relevel(*s);   // from zero scores: the profile's least-used pairs at the share p0 (STRATA_MASK_RESIDENT: none until demand is measured)
    g_mlr = s;
    return s->lv;
}

bool mask_learn_open(const std::string& path, std::string& msg) {
    if (!g_mlr) {
        msg = "not on";
        return false;
    }
    MaskLearnState& s = *g_mlr;
    s.path = path;
    const bool loaded = mlr_load(s, path);
    // A saved table with no measured exposure or harm holds no evidence for its levels (they were seeded by position, or never
    // measured): they are dropped and seeded again from the profile in use, which is empty when it carries no use.
    bool measured = false;
    for (size_t i = 0; i < s.expo.size() && !measured; ++i) measured = s.expo[i] > 0.0 || s.harm[i] > 0.0;
    const bool reseed = loaded && !measured;
    if (reseed) std::fill(s.lv.begin(), s.lv.end(), uint8_t(0));
    mlr_relevel(s);
    if (!strata::kernels::route_mask_update(s.lv)) {
        msg = "the mask rows not uploaded";
        return false;
    }
    msg = std::string(reseed ? "a saved table with no measured exposure, levels seeded again from the profile"
                             : loaded ? "the saved table" : "a fresh table") + ", p " + std::to_string(s.p) +
          (mask_resident_on() ? ", resident swap, expensive experts, live" : ", the old rule (STRATA_MASK_RESIDENT=0)");
    return loaded && !reseed;
}

bool mask_learn_save(const std::string& path, std::string& msg) {
    if (!g_mlr) {
        msg = "not on";
        return false;
    }
    return mlr_save(*g_mlr, path, msg);
}

// STRATA_MASK_RESIDENT / STRATA_MASK_CTRL control windows: every kMlControlEvery-th decode window (counted from the start) runs with the mask's
// moves off, so the re-checks it gives have no mask move and land on the "without" side.  g_mask_ctrl_n counts the decode windows (route_budget_window,
// route_window_control); g_mask_ctrl_win the control windows since the last mask line.  A fragile control window takes its window first and does
// not advance the count (SPEC-control-windows).
// The share follows the evidence: while the "without" side holds fewer than kMlMinSide re-checks (it is halved every kMlDecayEvery kept
// tokens, so at 1 in 8 it settled near 7-14 on 8095, 7 Nov, and p never moved), every (kMlControlEvery / 2)-th window is a control.
long long mask_ctrl_every() { return g_mlr && g_mlr->fsn < kMlMinSide ? kMlControlEvery / 2 : kMlControlEvery; }

// The request's swap risk concentration line (cut rows, shares, events to 50/80/90%), then its counts are cleared.
std::string mask_risk_line() {
    if (!g_mlr) return "";
    const std::string out = g_mlr->rc.line();
    g_mlr->rc.reset();
    return out;
}

std::string mask_learn_report() {
    if (!g_mlr) return "";
    MaskLearnState& s = *g_mlr;
    long long m = 0, a = 0, scored = 0;
    for (size_t i = 0; i < s.lv.size(); ++i) {
        m += s.lv[i] != 0;
        a += s.lv[i] == 2;
        scored += s.expo[i] > 0.0;
    }
    const double dm = s.dn > 0 ? s.dsum / (double) s.dn : 0.0;
    char buf[768];
    int n = std::snprintf(buf, sizeof buf, "strata serve: mask learn: p %.3f, g %.3f, %lld masked (%lld at all ranks), re-check D mean %.4f (%lld), %lld experts scored; "
                          "re-check flips with a mask move %.0f/%.0f, without %.0f/%.0f",
                          s.p, s.g, m, a, dm, s.dn, scored, s.fm, s.nm, s.fs, s.fsn);
    if ((mask_resident_on() || mask_ctrl_on()) && n > 0 && n < (int) sizeof buf) {
        // STRATA_MASK_RESIDENT: the request's SSD demand (the router's non-cheap picks, and those on masked experts), then what the moved count means
        if (mask_resident_on()) {
            const double frac = s.dem_tot > 0 ? 100.0 * (double) s.dem_mask / (double) s.dem_tot : 0.0;
            n += std::snprintf(buf + n, sizeof buf - (size_t) n, "; SSD demand this request: %lld picks on masked experts of %lld (%.1f%%); "
                               "the moved count on the mask line above is picks moved off the SSD to a cheap expert (SSD reads avoided)",
                               s.dem_mask, s.dem_tot, frac);
        }
        // STRATA_MASK_RESIDENT / STRATA_MASK_CTRL: the decode windows run with the mask's moves off (control windows) since the last line
        if (n < (int) sizeof buf) n += std::snprintf(buf + n, sizeof buf - (size_t) n, "; control windows %lld", g_mask_ctrl_win);
        // STRATA_MASK_RESIDENT: the churn line, the levels that changed since the last line (up / down)
        if (mask_resident_on() && n < (int) sizeof buf) n += std::snprintf(buf + n, sizeof buf - (size_t) n, "; levels changed +%lld -%lld", s.lv_up, s.lv_down);
    }
    if (n > 0 && n < (int) sizeof buf - 1) std::snprintf(buf + n, sizeof buf - (size_t) n, "\n");
    s.dsum = 0.0;
    s.dn = 0;
    s.dem_tot = 0;
    s.dem_mask = 0;
    s.lv_up = 0;
    s.lv_down = 0;
    g_mask_ctrl_win = 0;
    return buf;
}

bool Verifier::mask_learn_active() const { return g_mlr != nullptr && mev_ != nullptr && mlr_logit0_ != nullptr && mlr_kl_ != nullptr && next_ == nullptr; }

// A window cut at row `row` (after route_fragile_cut): the row's first-pass logits are kept, and its replaced picks wait for the settle.
// Every row of the window is exposure.  A control re-check moves nothing, so it gives no credit.
void Verifier::mask_learn_cut(int row, int32_t stand_top1, int T, bool control) {
    if (!mask_learn_active() || row < 1 || row >= strata::kernels::kMaskEvRows || T < 1 || T > strata::kernels::kMaskEvRows) return;
    MaskLearnState& s = *g_mlr;
    const OnDevice on(device_);
    if (cudaMemcpy(mlr_logit0_, head_logits_ + (size_t) row * (size_t) n_vocab_, sizeof(float) * (size_t) n_vocab_, cudaMemcpyDeviceToDevice) !=
        cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    auto ev = std::make_unique<strata::kernels::MaskEvs>();
    if (cudaMemcpy(ev.get(), mev_, sizeof(strata::kernels::MaskEvs), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    if (control) return;
    mlr_expose_rows(s, *ev, T, 1.0);
    s.pend = true;
    s.pend_tok = stand_top1;
    s.pend_picks.clear();
    s.pend_sum = 0.0;
    s.pend_masked = false;
    s.pend_rx.clear();
    const unsigned n = std::min<unsigned>(ev->n[row], (unsigned) strata::kernels::kMaskEvCap);
    for (unsigned i = 0; i < n; ++i) {
        const strata::kernels::MaskEv& a = ev->e[row][i];
        if (a.layer < 0 || a.layer >= s.nl || a.expert < 0 || a.expert >= s.ne) continue;
        const double x = std::max(0.0, (double) a.x);
        s.pend_picks.push_back({a.layer, a.expert, x});
        s.pend_masked = s.pend_masked || strata::kernels::mask_ev_kind(a.kind) == 1;
        s.pend_sum += x;
        s.pend_rx.push_back(x);
    }
    s.pend_rc = strata::core::risk::row_shares(s.pend_rx);   // SPEC-substitute-fit: the row's risk concentration, kept to the verdict
}

size_t Verifier::route_recheck_picks(int row, std::vector<strata::core::recheck::Pick>& out) {
    out.clear();
    if (!mask_learn_active() || row < 1 || row >= strata::kernels::kMaskEvRows || g_mlr == nullptr) return 0;
    const MaskLearnState& s = *g_mlr;
    const OnDevice on(device_);
    unsigned n = 0;
    if (cudaMemcpy(&n, &mev_->n[row], sizeof n, cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    n = std::min<unsigned>(n, (unsigned) strata::kernels::kMaskEvCap);
    if (n == 0) return 0;
    std::vector<strata::kernels::MaskEv> evs(n);
    if (cudaMemcpy(evs.data(), &mev_->e[row][0], n * sizeof(strata::kernels::MaskEv), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    // both kinds: a stand-in swap's replaced pick and a mask move's; the successor's row 0 reads the router's pick of each
    for (const strata::kernels::MaskEv& a : evs)
        if (a.layer >= 0 && a.layer < s.nl && a.expert >= 0 && a.expert < s.ne)
            out.push_back({a.layer, a.expert, strata::kernels::mask_ev_rank(a.kind), a.x});   // SPEC-recheck-gated: the rank and risk (E, D)
    return out.size();
}

bool Verifier::route_recheck_prefetch_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_RECHECK_PREFETCH"); return v == nullptr || std::atoi(v) != 0; }();
    return on;
}

size_t Verifier::route_recheck_prefetch_max() {
    // SPEC-recheck-gated (E, G): with the gate, the tuned count per cut (start 12; STRATA_RECHECK_PREFETCH_MAX fixes it), the candidate for the
    // cut windows of arm 1 while a prefetch test runs; with the gate off, the old 96 (or the env value)
    static const bool fixed = std::getenv("STRATA_RECHECK_PREFETCH_MAX") != nullptr;
    static const size_t fixed_v = fixed ? (size_t) std::max(0LL, std::atoll(std::getenv("STRATA_RECHECK_PREFETCH_MAX"))) : (size_t) 96;
    const RouteResidentCfg& c = route_resident_cfg();
    if (!c.gate_on || fixed) return fixed_v;
    if (c.auto_kind == tune::Prefetch && c.auto_testing && c.auto_cut_arm == 1) return (size_t) c.auto_pf_cand;
    return (size_t) c.gs.tune.prefetch;
}

// The exact successor (the window that just ran): D = KL(exact row 0 || the cut row's first pass) on the device; the pending row's picks take
// their share of D as harm; the agreement and the request's mean D count.
void Verifier::mask_learn_settle(bool exact_ok, int32_t exact_top1) {
    if (!mask_learn_active()) return;
    MaskLearnState& s = *g_mlr;
    if (!s.pend) return;
    s.pend = false;
    if (!exact_ok) return;
    const OnDevice on(device_);
    strata::kernels::logit_kl(head_logits_, mlr_logit0_, n_vocab_, mlr_kl_, cs_);
    float D = 0.0f;
    if (cs_ != nullptr && cudaStreamSynchronize(cs_) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    if (cudaMemcpy(&D, mlr_kl_, sizeof D, cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    const bool flipped = exact_top1 != s.pend_tok;
    s.rc.add(s.pend_rc, flipped);   // the concentration counter: this row's shares, by its verdict
    if (s.pend_sum > 0.0)
        for (const MaskLearnState::Pick& pk : s.pend_picks) s.harm[mlr_at(s, pk.l, pk.e)] += (double) D * pk.x / s.pend_sum;
    s.ag_tot += 1.0;
    s.ag_ok += flipped ? 0.0 : 1.0;
    (s.pend_masked ? s.nm : s.fsn) += 1.0;
    (s.pend_masked ? s.fm : s.fs) += flipped ? 1.0 : 0.0;
    s.dsum += (double) D;
    ++s.dn;
}

// After each decode window of n <= 8 rows (not merged): `kept` rows stand (a cut keeps rows 0..r-1).  Every kMlSampleEvery-th non-cut window
// reads its list and counts it that many times.  Every kMlMaskEvery kept tokens the masks move; the table is saved every kMlSaveEvery.
void Verifier::mask_learn_window(int T, int kept, bool cut) {
    if (!mask_learn_active() || T < 1 || T > strata::kernels::kMaskEvRows) return;
    MaskLearnState& s = *g_mlr;
    const bool exact = route_resident_cfg().win_exact;   // the exact re-run: its rows are the re-decisions, no exposure of its own
    if (!cut && !exact && ++s.nrc % kMlSampleEvery == 0) {
        auto ev = std::make_unique<strata::kernels::MaskEvs>();
        const OnDevice on(device_);
        if (cudaMemcpy(ev.get(), mev_, sizeof(strata::kernels::MaskEvs), cudaMemcpyDeviceToHost) == cudaSuccess)
            mlr_expose_rows(s, *ev, T, (double) kMlSampleEvery);
        else
            (void) cudaGetLastError();
    }
    if (kept < 1) return;
    const long long before = s.tok;
    s.tok += kept;
    if (s.tok / kMlDecayEvery != before / kMlDecayEvery) {
        for (double& v : s.harm) v *= 0.5;
        for (double& v : s.expo) v *= 0.5;
        for (double& v : s.cost) v *= 0.5;   // STRATA_MASK_RESIDENT: the demand decays with the harm and exposure
        s.ag_ok *= 0.5;
        s.ag_tot *= 0.5;
        // STRATA_MASK_RESIDENT: the flip split that moves p and g is halved 4x less often than the scores, so it keeps its evidence long
        // enough to act (8095, 7 Nov: the "without" side reached kMlMinSide and was halved back before the next mlr_update)
        if (!mask_resident_on() || (s.tok / kMlDecayEvery) % 4 == 0) {
            s.fm *= 0.5;
            s.nm *= 0.5;
            s.fs *= 0.5;
            s.fsn *= 0.5;
        }
    }
    if (s.tok / kMlMaskEvery != before / kMlMaskEvery) mlr_update(s);
    if (s.tok / kMlSaveEvery != before / kMlSaveEvery && !s.path.empty()) {
        std::string msg;
        if (!mlr_save(s, s.path, msg)) std::fprintf(stderr, "strata: STRATA_MASK=learn: %s\n", msg.c_str());
    }
}

// STRATA_MASK=learn x STRATA_ROUTE_BUDGET_AUTO: the mask test (the budget test's method, on the mask's depth).  Every other budget test is
// a mask test (route_auto_test_done).  Base = (p, g) now; candidate = one step deeper (p + 0.025, g + 0.1) or shallower (the minus signs),
// clamped; the direction starts shallower (the live case was slowing).  Both arms run at the request's budget.  The arms' levels are
// computed here, once; the arm's levels go to the device when the arm changes (mask_test_arm).  At the end the candidate's (p, g) is kept
// on a win, and the levels are recomputed for the final (p, g).
bool mask_test_begin() {
    if (!g_mlr || g_mlr->mt_on) return false;
    MaskLearnState& s = *g_mlr;
    for (int tries = 0; tries < 2; ++tries) {   // the two directions of the stage machine: one of them may be at a bound
        const int d = s.mt_stage == 0 ? s.mt_first : -s.mt_first;
        const double cp = std::min(kMlPMax, std::max(kMlPMin, s.p + kMtStepP * s.mt_step * d));
        const double cg = std::min(1.0, std::max(0.0, s.g + kMtStepG * s.mt_step * d));
        if (cp != s.p || cg != s.g) {
            s.mt_d = d;
            s.mt_cand_p = cp;
            s.mt_cand_g = cg;
            mlr_levels(s, s.p, s.g, s.mt_lv[0]);
            mlr_levels(s, cp, cg, s.mt_lv[1]);
            s.mt_cur = -1;   // the first window uploads its arm
            s.mt_on = true;
            return true;
        }
        mt_next_stage(s.mt_first, s.mt_stage, false, d);   // at both bounds: nothing to test this way
    }
    return false;
}

// The arm's levels on the device (route_mask_update uploads only the rows that differ from the device's), only when the arm changes.
void mask_test_arm(int arm) {
    if (!g_mlr || !g_mlr->mt_on || arm == g_mlr->mt_cur) return;
    MaskLearnState& s = *g_mlr;
    s.mt_cur = arm;
    if (!strata::kernels::route_mask_update(s.mt_lv[arm != 0 ? 1 : 0]))
        std::fprintf(stderr, "strata: STRATA_MASK=learn: the test arm's mask rows not uploaded\n");
}

// The test's end: out = base p, base g, candidate p, candidate g.  The paired test (paired_test.hpp) decides: a move (won) takes the candidate's
// (p, g) at once; a keep leaves it.  The step as before: a move the same way as the last move doubles it, a keep halves it.
// Returns whether (p, g) moved.  The levels are recomputed and uploaded; the table is saved.
bool mask_test_end(bool won, double out[4]) {
    if (!g_mlr) return false;
    MaskLearnState& s = *g_mlr;
    out[0] = s.p;
    out[1] = s.g;
    out[2] = s.mt_cand_p;
    out[3] = s.mt_cand_g;
    const bool moved = won;
    paired::MaskStep ms{s.mt_step, s.mt_last_move};
    if (won) {
        s.p = s.mt_cand_p;
        s.g = s.mt_cand_g;
        ms.on_move(s.mt_d);
    } else {
        ms.on_loss();
    }
    s.mt_step = ms.step;
    s.mt_last_move = ms.last_move;
    s.mt_win_d = 0;   // (the two-wins-in-a-row rule is gone; the field stays in the file format, always 0)
    mt_next_stage(s.mt_first, s.mt_stage, won, s.mt_d);   // the direction state (a keep tries the other direction)
    s.mt_on = false;
    s.mt_cur = -1;
    mlr_relevel(s);
    if (!strata::kernels::route_mask_update(s.lv)) std::fprintf(stderr, "strata: STRATA_MASK=learn: the mask rows not uploaded\n");
    if (!s.path.empty()) {
        std::string msg;
        if (!mlr_save(s, s.path, msg)) std::fprintf(stderr, "strata: STRATA_MASK=learn: %s\n", msg.c_str());
    }
    return moved;
}

}  // namespace strata::core

namespace strata::kernels {

// --loop-adapter, STRATA_LOOP_TYPE (read once; 6 when unset: the pass-1 real outputs are reused, pass-1 stand-in picks stay stand-ins; tested 6 Dec: 8 of 8 answers correct, no overthinking, 19 tok/s).  1 exact, 2 the stock rule on every pass, 3 repair/swap, 4 repair/keep, 5 all stand-ins in later passes
// (refused here: not built).  loop_adapter.hpp has the rules; the decode and the prompt path call loop_type_check at start.
int loop_type() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_LOOP_TYPE");   // the numbered form (tests): wins when set
        if (e != nullptr && e[0] != '\0') return std::atoi(e);
        // the two settings of the About page:  STRATA_LOOP_P2_RECOMPUTE = standin (default: pass 1's real results are reused as is,
        // only its stand-ins are computed again) | all (its real picks are computed again too);  STRATA_LOOP_P2_NEW = normal (default: a
        // pick pass 1 did not make follows the configured rules) | standin (it takes a stand-in: no exact work in pass 2) | none (pass 2 takes
        // exactly pass 1's picks: no new pick, so no stand-in decision for one; type 8)
        const char* rc = std::getenv("STRATA_LOOP_P2_RECOMPUTE");
        const char* nw = std::getenv("STRATA_LOOP_P2_NEW");
        const bool all = rc != nullptr && std::strcmp(rc, "all") == 0;
        const bool nsub = nw != nullptr && std::strcmp(nw, "standin") == 0;
        const bool none = nw != nullptr && std::strcmp(nw, "none") == 0;
        if (all) return nsub ? 5 : 2;   // all recomputed: stock rules on every pass (2), or every pick a stand-in (5); 'none' with 'all' is refused by loop_type_check
        if (none) return 8;             // pass-1 real results reused, pass 2 takes pass 1's ten picks (the pin, loop_pin_row)
        return nsub ? 7 : 6;            // pass-1 real results reused: new picks normal (6) or stand-ins (7)
    }();
    return v;
}

int prefill_loop_type() {
    // the type the prompt path runs (STRATA_PREFILL_LOOP_TYPE, read once); decode keeps loop_type().  Unset: the same as decode.  A type that keeps no pass-1
    // record (1, 2, 3, 5) takes the record out of the prompt loan, so the chunk grows.
    static const int v = [] {
        const char* e = std::getenv("STRATA_PREFILL_LOOP_TYPE");
        if (e != nullptr && e[0] != '\0') return std::atoi(e);
        // unset: a decode type that keeps pass 1's outputs (6, 7) reads the prompt with its twin that keeps none (2, 5): the pass-1 record (819 KB
        // per token) leaves the prompt loan, so the chunk grows 1536 -> 4096 and the read goes 80 -> 198 tok/s (6 Dec, 48k-token prompt, RTX 3060).
        // A 23.6k-token five-fact prompt read the same answers under both.  STRATA_PREFILL_LOOP_TYPE=6 keeps the record.
        const int t = loop_type();
        return t == 6 ? 2 : (t == 7 ? 5 : t);
    }();
    return v;
}

bool loop_p2_open() {
    static const bool v = [] { const char* e = std::getenv("STRATA_LOOP_P2_OPEN"); return e != nullptr && std::atoi(e) != 0; }();
    return v;
}

// STRATA_LOOP_P2_STANDIN_RANKS="lo-hi" (read once; unset or malformed = off): in a later pass the ranks lo..hi may be served by a stand-in and
// the rest are exact (below lo) or as configured (above hi).  No regex: two whole numbers around one dash, 0 <= lo <= hi <= 9.
bool loop_p2_ranks(int& lo, int& hi) {
    struct P2Ranks { bool on; int lo, hi; };
    static const P2Ranks v = [] {
        const char* e = std::getenv("STRATA_LOOP_P2_STANDIN_RANKS");
        const P2Ranks none{false, -1, -1};
        if (e == nullptr || e[0] == '\0') return none;
        char* end = nullptr;
        const long a = std::strtol(e, &end, 10);
        if (end == e || *end != '-') {
            std::fprintf(stderr, "strata: STRATA_LOOP_P2_STANDIN_RANKS='%s' is not lo-hi (ignored)\n", e);
            return none;
        }
        const char* rest = end + 1;
        const long b = std::strtol(rest, &end, 10);
        if (end == rest || *end != '\0' || a < 0 || b < a || b > 9) {
            std::fprintf(stderr, "strata: STRATA_LOOP_P2_STANDIN_RANKS='%s' needs 0 <= lo <= hi <= 9 (ignored)\n", e);
            return none;
        }
        return P2Ranks{true, (int) a, (int) b};
    }();
    lo = v.lo;
    hi = v.hi;
    return v.on;
}

bool loop_type_check(std::string& err) {
    if (!loop_adapter().loaded()) return true;
    const int t = loop_type();
    if (t < 1 || t > 8) {
        err = "strata: STRATA_LOOP_TYPE must be 1, 2, 3, 4, 5, 6, 7 or 8 (the loop types of --loop-adapter)";
        return false;
    }
    // STRATA_LOOP_P2_NEW=none (type 8) keeps pass 1's picks for pass 2; STRATA_LOOP_P2_RECOMPUTE=all recomputes them, so the two do not describe one
    // pass 2.  Refused here, not mapped to one of them.  (STRATA_LOOP_TYPE, when set, overrides both rows, so it is not refused.)
    {
        const char* num = std::getenv("STRATA_LOOP_TYPE");
        const char* nw = std::getenv("STRATA_LOOP_P2_NEW");
        const char* rc = std::getenv("STRATA_LOOP_P2_RECOMPUTE");
        const bool numbered = num != nullptr && num[0] != '\0';
        if (!numbered && nw != nullptr && rc != nullptr && std::strcmp(nw, "none") == 0 && std::strcmp(rc, "all") == 0) {
            err = "strata: STRATA_LOOP_P2_NEW=none needs STRATA_LOOP_P2_RECOMPUTE=standin (the default): with all, pass 1's picks are computed again, not kept";
            return false;
        }
    }
    static const char* const kNames[9] = {"", "exact", "same rules", "repair/swap", "repair/keep", "configured rules then every rank a stand-in", "keep/stay (real outputs reused, stand-ins stay stand-ins)", "keep/stay, and a new pick is a stand-in too (no exact work in pass 2)", "keep/stay, and pass 2 takes pass 1's picks (no new pick)"};
    static const int printed = [t] {   // the start line: once per process
        std::fprintf(stderr, "strata loop: STRATA_LOOP_TYPE=%d in force (%s)\n", t, kNames[t]);
        return t;
    }();
    (void) printed;
    // type 4 is built: pass 1 keeps each real pick's output (fp16, K x n_embd per token and core layer = 51 KB; 819 KB per token for 16 layers) and
    // a later pass reuses it for a re-picked real expert.  Its cap on prompts is applied where the prompt chunk length is set (prefill.cpp).
    return true;
}

}  // namespace strata::kernels
