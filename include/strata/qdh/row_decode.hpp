// include/strata/qdh/row_decode.hpp - QDH phase 2, step M5 (v2) and its v3 pool: the donor row on the decode path (device state).
//
// One host layer, one donor row (a RowSpec of STRATA_QDH_ROW, read by load_spec_rows; one DecodeRow per row): the candidate experts,
// the router and the two maps, uploaded to the device ONCE in fp16 (the arithmetic is fp32), the per-row weights g (device; the spec's
// weight on every row until set_weights), the per-window scratch, the counters and, with STRATA_QDH_ROW_DUMP, the dump slots.
// Everything is allocated in open(), which runs before a window is captured; nothing is allocated inside a window.  The window graphs
// are captured once and replayed, so the host may rewrite the CONTENTS of the device buffers between windows (g, the pool's slots and
// slot table) but never their pointers or sizes.
//
// Pool mode (v3 `pick router`): the candidate set is the donor layer's whole expert pool.  The device holds S = pool_cache slots of
// experts (fp16); slot_of maps each donor expert to its slot (-1: not resident).  The router picks per token from all NE experts; a
// pick that is not resident gets weight 0 and is counted as a miss (as a candidate miss in v2).  Between windows (pool_update, before
// the window is launched) the host reads the cumulative pick histogram, takes the experts picked since the last update that are not
// resident, and loads each into the least recently used slot that this update did not touch (read from the pack by read_expert),
// then uploads slot_of.  The picks of window N therefore load for window N+1 (one window of lag).  The device slots are the cache; the
// host keeps no copy of the experts.
//
// Device memory (bytes), with C device expert slots (C = candidates, or S in pool mode), F, Q, H, NE, K picks, ranks r_f / r_b (0 =
// dense), max_t window rows:
//   experts     2 * (2 * C * F * Q + C * Q * F) = 6 C F Q          (fp16; gate, up, down)
//   maps        2 * (H * Q) dense, or 2 * (H + Q) * r per map     (fp16; both maps; the means fp32, 2 * (H + Q) * 4)
//   router      2 * NE * Q (router mode; plus the logits 4 * max_t * NE)
//   scratch     4 * max_t * (Q + r_max + K * F + Q + H) + 4 * max_t * 2 K + 4 * max_t (picks, weights, slot) + 4 * max_t * (H + H)
//               (routed and zero rows, g) + counters 32
//   pool        (pool mode) 4 NE (slot_of) + 4 NE (pick histogram) + 4 max_t (skip flags)
//   dump        (when STRATA_QDH_ROW_DUMP is set) 4 * slots * (3 H + 2 K) + 4 (slot counter)
// open() prints the total in the engine's "decode row on layer" line (device_bytes()).
#pragma once

#include "strata/kernels/qdh_row_apply.hpp"
#include "strata/qdh/row.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::qdh {

class DecodeRow {
public:
    DecodeRow() = default;
    ~DecodeRow();
    DecodeRow(const DecodeRow&) = delete;
    DecodeRow& operator=(const DecodeRow&) = delete;

    /// Opens one row (a RowSpec from load_spec_rows): opens the donor row (QdhRow::open), checks the host layer against `host_n_layers`,
    /// and allocates + uploads the device state for windows of up to `max_t` rows of width `host_n_embd`.  On failure nothing is kept and
    /// `err` says why (the caller refuses the row and carries on).
    bool open(const RowSpec& spec, int64_t host_n_embd, int64_t host_n_layers, int64_t max_t, std::string& err);

    bool is_open() const { return open_; }
    bool pool() const { return pool_; }
    int64_t host_layer() const { return host_layer_; }
    int64_t donor_layer() const { return donor_layer_; }
    int64_t n_embd() const { return H_; }
    float spec_weight() const { return weight_; }
    /// The device bytes this row holds (the table above).
    size_t device_bytes() const { return device_bytes_; }

    /// Device scratch: routed rows [max_t][n_embd], the zero shared row [max_t][n_embd], the per-row weights g [max_t].
    float* routed_dev() const { return routed_; }
    float* zero_dev() const { return zero_; }   // read only; the combine wrappers take the shared rows as float*
    const float* g_dev() const { return g_; }

    /// Launch arguments for window rows [tb, tb + n): x = the layer's MoE input rows, bo = the combined rows, routed = the routed rows
    /// formed for the same window (routed_dev() + tb * n_embd).  Every per-row buffer is offset by tb here.
    kernels::QdhRowArgs args(const float* x_tb, float* bo_tb, const float* routed_tb, int64_t tb, int n) const;

    /// Between windows only: writes g for rows [0, max_t) (all rows = the spec's weight by default).
    bool set_weights(const std::vector<float>& g, std::string& err);

    /// Between windows only, before the next window is launched on `stream` (pool mode; nothing otherwise): waits for the stream, reads
    /// the pick histogram, loads the picked experts that are not resident into the LRU slots and uploads slot_of.  A failure (an
    /// unreadable pack) turns the row off: one stderr line, g = 0 from then on.
    void pool_update(void* stream);

    /// The request's counter line (rows applied and rows seen, and in router mode the picks and misses, since the last call), or "" when
    /// the row is off.  In pool mode, one more line with the cumulative pool counters (picks, hits, misses, skipped, loads).  Reads the
    /// device counters (and, with the dump on, copies the dump slots out): call between windows only.
    std::string report();

    /// With the dump on: writes the dump slots taken so far to <path>.decode when there are new ones (one 4-byte read of the slot counter,
    /// then a copy only when it grew).  Called between windows (Verifier::run / run_slot_rows, before the window is staged, and report()),
    /// so the file appears during serving, not only at the request's end.  Nothing when the dump is off, full, or has failed once.
    void poll_dump();

private:
    void release();
    void copy_dump_out(uint32_t have);   ///< the first `have` dump slots to <path>.decode (between windows)
    /// Pool mode: reads expert e from the pack and writes it into device slot `slot` (fp16); updates nothing else.  False with err.
    bool load_slot(int64_t slot, int64_t e, std::string& err);
    void pool_fail(const char* why);     ///< pool mode: one stderr line, the row off (g = 0)
    bool open_ = false;
    bool router_ = false;
    bool pool_ = false;
    bool pool_off_ = false;               ///< the pool failed at a window: the row is off
    int64_t host_layer_ = -1, donor_layer_ = -1, H_ = 0, Q_ = 0, F_ = 0, NE_ = 0, K_ = 0, C_ = 0, max_t_ = 0, rmax_ = 0;
    float weight_ = 0.0f;
    size_t device_bytes_ = 0;
    int renorm_ = 0;
    float min_prob_ = 0.0f;
    // device: the maps and the experts (fp16, and fp32 means)
    kernels::QdhMapDev fwd_dev_, bwd_dev_;
    float *fwd_in_ = nullptr, *fwd_out_ = nullptr, *bwd_in_ = nullptr, *bwd_out_ = nullptr;
    uint16_t *fwd_W_ = nullptr, *fwd_U_ = nullptr, *fwd_V_ = nullptr, *bwd_W_ = nullptr, *bwd_U_ = nullptr, *bwd_V_ = nullptr;
    uint16_t *gate_ = nullptr, *up_ = nullptr, *down_ = nullptr, *router_w_ = nullptr;
    int32_t* slot_of_ = nullptr;
    // device: per-window scratch and the row buffers
    float *routed_ = nullptr, *zero_ = nullptr, *g_ = nullptr;
    float *q_ = nullptr, *lr_ = nullptr, *logits_ = nullptr, *h_ = nullptr, *ye_ = nullptr, *yb_ = nullptr;
    float* wpick_ = nullptr;
    int32_t *pick_ = nullptr, *slot_ = nullptr;
    uint32_t* counters_ = nullptr;        ///< [8]: rows applied, rows seen, picks, picks missed, rows skipped by min_prob
    // pool mode (device): the pick histogram (cumulative), the skip flags of the rows
    uint32_t* hist_ = nullptr;
    int32_t* skip_ = nullptr;
    // pool mode (host): the LRU state of the slots and the histograms
    std::unique_ptr<QdhRow> src_;         ///< the row's host side: the pack reader (read_expert) and the router; kept in pool mode
    std::vector<int64_t> slot_expert_;    ///< [S] the expert in each slot (-1: empty)
    std::vector<int32_t> slot_of_host_;   ///< [NE] the slot of each expert (-1: not resident); uploaded to slot_of_
    std::vector<uint64_t> slot_used_;     ///< [S] the pool update (window) that last picked the slot's expert
    std::vector<uint32_t> hist_seen_;     ///< [NE] the cumulative histogram at the last pool update
    std::vector<uint32_t> hist_now_;      ///< [NE] scratch: the histogram read at the update
    uint64_t win_ = 0;                    ///< pool updates so far
    uint64_t loads_ = 0;                  ///< experts loaded by the updates (the initial fill is not counted)
    // the dump (STRATA_QDH_ROW_DUMP, decode side)
    float *dump_x_ = nullptr, *dump_r_ = nullptr, *dump_y_ = nullptr, *dump_w_ = nullptr;
    int32_t* dump_pick_ = nullptr;
    uint32_t* dump_n_ = nullptr;
    int64_t dump_slots_ = 0;
    std::string dump_path_;
    uint32_t dump_written_ = 0;           ///< rows written to the dump file so far
    bool dump_failed_ = false;            ///< a write failed: reported once, not retried every window
    uint32_t last_[8] = {0, 0, 0, 0, 0, 0, 0, 0};     ///< the counters at the last report()
};

}  // namespace strata::qdh
