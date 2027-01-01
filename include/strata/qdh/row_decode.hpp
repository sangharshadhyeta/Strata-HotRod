// include/strata/qdh/row_decode.hpp - QDH phase 2, step M5 (v2) and its v3 donor pool: the donor row on the decode path.
//
// One host layer, one donor row (a RowSpec of STRATA_QDH_ROW, read by load_spec_rows; one DecodeRow per row).
//
// v2 (`pick fixed` / donor_top_n): the candidate experts, the router and the two maps are uploaded to the device once (fp16); the whole
// row is one launch sequence (qdh_row_apply) after the combine.  Unchanged.
//
// v3 pool (`pick router`): the router picks topk experts per token from the donor layer's WHOLE pool, and the picked experts are
// computed on the HOST (the engine's CPU expert kernel, ExpertPool::run_split_multi_native) from raw native blobs held in a RAM tier
// (DonorTier, budget pool_ram_mib).  The device VRAM use is only the row's small buffers (maps, router, scratch).  One window of a pool
// row, at its host layer l and window rows [tb, tb + n):
//   1. pre_launch (captured, at the router stage, before the doorbell): qdh_row_pre computes q = fwd(x), the donor router and the picks on
//      the device; q, the picks, the weights and the skip flags are copied D2H into pinned host buffers (stream order).
//   2. host_hop (host thread, after the layer's doorbell wait and before the pool call of the layer): for each non-skipped token and pick
//      with weight > 0: a RAM hit is computed on the CPU (native_quant_act on q, run_split_multi_native on the blob) and its weighted sum is
//      written to the pinned host buffer ye; a RAM miss is NOT computed (its weight contributes nothing), it is queued for a background
//      read from the pack, and counted.  The result is complete before the doorbell is released.
//   3. post_launch (captured, after the combine): ye is copied H2D (stream order: after the doorbell's wait), qdh_row_post computes
//      y = bwd(ye) and bo += g * (y - routed) (skip flags honoured).
//
// Demand gate (spec key `gate`, demand_gate.hpp; v2 and pool rows): the row's weight g is 0 while the gate is off, so every launch of the
// row returns before any work (the same path as g == 0) and, for a pool row, host_hop returns at once (no CPU compute, no SSD read).  The
// gate state moves between windows only: gate_window() (called by the verifier after each window, with the window's signal) sets g to the
// spec weight or 0 with set_weights.  An ungated row never calls it.
//
// Device memory (bytes), v2 rows: the table in qdh_row_apply's header.  Pool rows: maps 2 * (H * Q) dense or low rank, router 2 NE Q,
// scratch for max_t rows (q, lr, logits, ye, yb, h is unused), picks, weights, slots, counters 32, skip flags 4 max_t, the means.  No
// expert is on the device.  Pinned host (not VRAM): q [max_t][Q], ye [max_t][Q], picks and weights [max_t][K], skip [max_t].
#pragma once

#include "strata/kernels/qdh_row_apply.hpp"
#include "strata/qdh/demand_gate.hpp"
#include "strata/qdh/donor_readahead.hpp"
#include "strata/qdh/donor_tier.hpp"
#include "strata/qdh/row.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::kernels::cpu {
class ExpertPool;

/// A read-only mapping of one donor state file (state_L<L>.bin).  The rows that share a partner layer share one
/// mapping, so 16 rows do not each copy the same ~307 MiB file into the heap.
struct DonorStateMap {
    const uint8_t* p = nullptr;
    size_t n = 0;
};
}

namespace strata::qdh {

/// The host expert pool that pool rows compute on (generate.cpp sets it, with the same lifetime as the pool).  Null: pool rows cannot compute.
void qdh_set_host_pool(strata::kernels::cpu::ExpertPool* pool);

class DecodeRow {
public:
    DecodeRow() = default;
    ~DecodeRow();
    DecodeRow(const DecodeRow&) = delete;
    DecodeRow& operator=(const DecodeRow&) = delete;

    /// Opens one row (a RowSpec from load_spec_rows).  A pool row takes the shared RAM tier `tier` as its row `tier_row` (the tier must be
    /// non-null for a pool row).  On failure nothing is kept and `err` says why (the caller refuses the row and carries on).
    bool open(const RowSpec& spec, int64_t host_n_embd, int64_t host_n_layers, int64_t max_t, std::shared_ptr<DonorTier> tier, int tier_row,
              std::string& err);

    bool is_open() const { return open_; }
    bool pool() const { return pool_; }
    int64_t host_layer() const { return host_layer_; }
    int64_t donor_layer() const { return donor_layer_; }
    /// baby step 27: the row is a loop row (runs only on the extra passes of a looping window) and/or in replace mode
    bool loop_pass() const { return loop_pass_; }
    bool replace() const { return replace_; }
    int64_t n_embd() const { return H_; }
    float spec_weight() const { return weight_; }
    /// The device bytes this row holds (VRAM).
    size_t device_bytes() const { return device_bytes_; }
    /// The pinned host bytes this row holds (pool rows only; not VRAM).
    size_t host_bytes() const { return host_bytes_; }

    /// Device scratch: routed rows [max_t][n_embd], the zero shared row [max_t][n_embd], the per-row weights g [max_t].
    float* routed_dev() const { return routed_; }
    float* zero_dev() const { return zero_; }   // read only; the combine wrappers take the shared rows as float*
    /// The donor stream (baby step 17): router mode's own state, for the capture's donor ring.  router_mode(): the row runs
    /// the donor's router; n_expert(): the donor's expert count (the logits buffer's width); logits_dev(): the device logits
    /// the row's last window wrote (max_t x n_expert fp32; null when not router mode - the buffer is then one column wide).
    bool router_mode() const { return router_; }
    int64_t n_expert() const { return NE_; }
    float* logits_dev() const { return router_ ? logits_ : nullptr; }
    const float* g_dev() const { return g_; }

    /// Launch arguments for window rows [tb, tb + n): x = the layer's MoE input rows, bo = the combined rows, routed = the routed rows
    /// formed for the same window (routed_dev() + tb * n_embd).  Every per-row buffer is offset by tb here.  v2 rows.
    kernels::QdhRowArgs args(const float* x_tb, float* bo_tb, const float* routed_tb, int64_t tb, int n) const;

    /// Between windows only: writes g for rows [0, max_t) (all rows = the spec's weight by default).
    bool set_weights(const std::vector<float>& g, std::string& err);

    /// Pool rows, captured (see the header): the device part before the host compute, for window rows [tb, tb + n).  `x_tb` = mixed_ + tb * H.
    /// `pos0` = the window's first position in the segment (baby step 27: the supported map's donor state is gathered at pos0 + tb + t).
    void pre_launch(int64_t tb, int n, const float* x_tb, int64_t pos0, void* stream, const float* host_w = nullptr, int KH = 0,
                    const float* ple_tb = nullptr);
    /// share_conf: the detector's verdict for the next window (queued on `stream` before the window's graph).
    void set_fired(bool fired, void* stream);
    /// Pool rows, captured: the device part after the host compute (after the combine that forms bo_tb).
    void post_launch(int64_t tb, int n, const float* x_tb, float* bo_tb, const float* routed_tb, void* stream);
    /// Pool rows, host (not captured): the host compute of the picks of window rows [tb, tb + n), after pre_launch's copies have landed
    /// (the layer's doorbell wait) and before post_launch.  Misses are queued for the background read.  Off rows: nothing.
    void host_hop(int64_t tb, int n);

    /// The request's counter line(s): rows applied and rows seen, and in router mode the picks and misses, since the last call; for a pool
    /// row, one more line with the cumulative pool counters (picks, RAM hits, misses, rows skipped, SSD reads, bytes read, read failures,
    /// blobs dropped, RAM tier use).  "" when the row is off.  Reads the device counters: call between windows only.
    std::string report();

    /// Demand gate: whether this row has one (a `gate` key), and its state.  gate_window: one window has ended with signal sig (NaN: not
    /// observed) and `rows` rows; a changed state rewrites g (between windows only).  Nothing happens to an ungated or a failed row.
    bool gated() const { return gated_; }
    bool gate_on() const { return !gated_ || demand_gate_.on(); }
    void gate_window(double sig, int64_t rows);

    /// With the dump on: writes the dump slots taken so far to <path>.decode when there are new ones.  Called between windows.
    void poll_dump();

private:
    void release();
    void copy_dump_out(uint32_t have);   ///< the first `have` dump slots to <path>.decode (between windows)
    void pool_fail(const char* why);     ///< pool rows: one stderr line, the row off (g = 0)
    bool open_ = false;
    bool router_ = false;
    bool pool_ = false;
    bool pool_off_ = false;               ///< the pool failed at a window: the row is off
    bool gated_ = false;                  ///< the row has a demand gate (spec key `gate`)
    DemandGate demand_gate_;                     ///< its state machine (demand_gate.hpp); the state is mirrored in g
    int64_t host_layer_ = -1, donor_layer_ = -1, H_ = 0, Q_ = 0, F_ = 0, NE_ = 0, K_ = 0, C_ = 0, max_t_ = 0, rmax_ = 0;
    float weight_ = 0.0f;
    bool loop_pass_ = false, replace_ = false;   ///< baby step 27: the row's spec keys loop_pass / replace
    // baby step 27's supported map: the donor's own state at the current token (donor_state_dir), gathered and projected on the host
    int pca_d_ = 0;                        ///< the donor state's PCA width (0: no supported map, the plain fwd map)
    int64_t donor_n_embd_ = 0;             ///< the donor state's width (the bwd map's output)
    float* pca_mu_ = nullptr;              ///< [donor_n_embd] host: the donor state's PCA centre
    float* pca_V_ = nullptr;               ///< [donor_n_embd][pca_d] host: the PCA basis
    std::vector<float> pca_mu_v_, pca_V_v_;   ///< their storage (pca_mu_/pca_V_ point into these)
    float* hdpc_ = nullptr;                ///< pinned [max_t][pca_d]: the projected donor states
    float* dpc_ = nullptr;                 ///< device [max_t][pca_d]
    std::shared_ptr<const strata::kernels::cpu::DonorStateMap> state_map_; ///< the partner layer's donor states, mapped [n_tokens][donor_n_embd] float32; shared across the rows that use the same partner layer
    std::vector<int32_t> donor_idx_;       ///< [n_host] the donor token index of each host position (-1: none)
    // baby step 37's single pass: the table input to q, the donor's attention over the translated past, the per-position table dump
    bool sp_ = false;                        ///< a single-pass row (fwd_ple_W / attn_dir given)
    uint16_t *pleW_ = nullptr;               ///< [2048][Q] fp16: the table input's map
    float *ple_mean_ = nullptr;              ///< [2048]
    float *dple_ = nullptr;                  ///< [max_t][2048] device: the window's table values (shared by the rows: one dump, one buffer)
    float* hple_ = nullptr;                  ///< [max_t][2048] pinned host staging for the table values (shared, allocated in open())
    const float* ple_map_ = nullptr;         ///< the mapped ple_file, [n_pos][2048] float32 (shared)
    size_t ple_rows_ = 0;
    uint16_t *qa_ = nullptr, *qb_ = nullptr, *kvw_ = nullptr, *woa_ = nullptr, *wob_ = nullptr;   ///< the donor's attention (fp16, shared per donor layer)
    float *anorm_ = nullptr, *qanorm_ = nullptr, *kvnorm_ = nullptr, *sinks_ = nullptr, *freqs_ = nullptr;
    uint16_t *qring_ = nullptr, *kring_ = nullptr;   ///< [256][Q] the translated states, [256][512] the roped kv rows (per row)
    float *attn_o_ = nullptr;                ///< [min(max_t,1024)][32768]: the attention output scratch (per row)
    float *sp_xn_ = nullptr, *sp_u_ = nullptr, *sp_kk_ = nullptr, *sp_oa_ = nullptr;   ///< step 41's single-pass scratch: [128][5120], [128][1280], [128][512], [128][8192]
    size_t device_bytes_ = 0, host_bytes_ = 0;
    int renorm_ = 0;
    float min_prob_ = 0.0f;
    // device: the maps and the experts (fp16, and fp32 means)
    kernels::QdhMapDev fwd_dev_, bwd_dev_, fwd_ple_dev_;
    float* fwd_ple_in_ = nullptr;
    uint16_t* fwd_ple_W_ = nullptr;
    kernels::QdhMapDev fwd_eng_dev_;
    uint16_t* fwd_eng_W_ = nullptr;
    float* eng_ = nullptr;   ///< [max_t][din] the window's Engram values
    float map_score_ = 1.0f;
    float *fwd_in_ = nullptr, *fwd_out_ = nullptr, *bwd_in_ = nullptr, *bwd_out_ = nullptr;
    uint16_t *fwd_W_ = nullptr, *fwd_U_ = nullptr, *fwd_V_ = nullptr, *bwd_W_ = nullptr, *bwd_U_ = nullptr, *bwd_V_ = nullptr;
    uint16_t *gate_ = nullptr, *up_ = nullptr, *down_ = nullptr, *router_w_ = nullptr;   // gate/up/down: v2 only
    int32_t* slot_of_ = nullptr;                                                          // v2 only
    // device: per-window scratch and the row buffers
    float *routed_ = nullptr, *zero_ = nullptr, *g_ = nullptr;
    float *q_ = nullptr, *lr_ = nullptr, *logits_ = nullptr, *h_ = nullptr, *ye_ = nullptr, *yb_ = nullptr;
    float* wpick_ = nullptr;
    int32_t *pick_ = nullptr, *slot_ = nullptr;
    uint32_t* counters_ = nullptr;        ///< [8]: rows applied, rows seen, picks, picks missed, rows skipped by min_prob
    int32_t* skip_ = nullptr;             ///< pool: the skip flags of the rows (device)
    // the dump (STRATA_QDH_ROW_DUMP, decode side)
    float *dump_x_ = nullptr, *dump_r_ = nullptr, *dump_y_ = nullptr, *dump_w_ = nullptr;
    int32_t* dump_pick_ = nullptr;
    uint32_t* dump_n_ = nullptr;
    int64_t dump_slots_ = 0;
    std::string dump_path_;
    uint32_t dump_written_ = 0;           ///< rows written to the dump file so far
    bool dump_failed_ = false;            ///< a write failed: reported once, not retried every window
    bool share_conf_ = false;
    bool standin_ = false;
    int standin_floor_ = 3;
    float standin_edge_ = 1.0f, standin_budget_ = 0.1f, standin_wmax_ = 0.0f;
    float* hlog_ = nullptr;               ///< stand-ins: the donor router's logits of the window's rows (pinned)
    uint64_t standins_ = 0, standin_exact_ = 0;   ///< missed picks replaced / left out because the rule keeps them exact
    /// STRATA_QDH_READAHEAD (opt-in): 1 learns the next window's donor experts and reads them into the RAM tier, log learns and
    /// scores only, unset or 0 does neither.
    DonorReadahead ahead_;
    bool ahead_on_ = false, ahead_read_ = false;
    /// STRATA_QDH_DONOR_WHEN=looping: the whole row (maps, donor router, experts, reads) is skipped until the detector fires.
    bool only_looping_ = false, idle_ = false;
    float* share_ = nullptr;
    int32_t *crank_ = nullptr, *hcrank_ = nullptr;   ///< the donor picks' rank in the combined list (device, pinned) [max_t][K]
    float *cweight_ = nullptr, *hcweight_ = nullptr;   ///< their weight in it
    bool standin_combined_ = true;   ///< stand-ins judge a pick by the combined list (STRATA_QDH_STANDIN_RANK=0: the donor's own)
    float* usual_ = nullptr;
    int min_donor_ = 0, lag_ = 0;
    float* ring_ = nullptr;
    int32_t* ring_at_ = nullptr;
    int32_t* nbuf_ = nullptr;
    uint32_t* trace_ = nullptr;
    int32_t* force_ = nullptr;
    uint32_t tlast_[16] = {0};
    uint32_t llast_[16] = {0};   ///< the trace at the last live line
    double live_at_ = 0.0;        ///< seconds (steady clock) of the last live line
    uint32_t last_[8] = {0, 0, 0, 0, 0, 0, 0, 0};     ///< the counters at the last report()
    // pool (host): the pinned buffers, the tier and the row's source, the host counters
    std::shared_ptr<DonorTier> tier_;
    int tier_row_ = -1;
    std::shared_ptr<QdhRow> src_;         ///< the pack reader (read_blob) and the native format; kept for the tier's reads
    float* hq_ = nullptr;                 ///< pinned [max_t][Q]: q
    float* hye_ = nullptr;                ///< pinned [max_t][Q]: the host's expert outputs (weighted sums)
    int32_t* hpick_ = nullptr;            ///< pinned [max_t][K]: the picks
    float* hw_ = nullptr;                 ///< pinned [max_t][K]: the weights
    int32_t* hskip_ = nullptr;            ///< pinned [max_t]: the skip flags
    std::vector<uint8_t> nact_;           ///< [max_t] native activations (kNativeActBytes each), host
    std::vector<float> tmp_;              ///< [max_t * K][Q] the per-pick expert outputs, host
    uint64_t picks_host_ = 0, hits_ = 0, misses_ = 0, skipped_host_ = 0;   ///< the host's counters since open (picks with weight > 0)
};

}  // namespace strata::qdh
