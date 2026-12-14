// include/strata/qdh/row_decode.hpp - QDH phase 2, step M5 (v2): the donor row on the decode path (device state).
//
// One host layer, one donor row (the spec of STRATA_QDH_ROW, read by QdhRow): the candidate experts, the router and the two maps,
// uploaded to the device ONCE in fp16 (the arithmetic is fp32), the per-row weights g (device; the spec's weight on every row until
// set_weights), the per-window scratch, the counters and, with STRATA_QDH_ROW_DUMP, the dump slots.  Everything is allocated in open(),
// which runs before a window is captured; nothing is allocated or copied inside a window.  The host writes g and reads the counters
// only between windows.
//
// Device memory (bytes), with C candidates, F, Q, H, NE, K picks, ranks r_f / r_b (0 = dense), max_t window rows:
//   experts     2 * (2 * C * F * Q + C * Q * F) = 6 C F Q          (fp16; gate, up, down)
//   maps        2 * (H * Q) dense, or 2 * (H + Q) * r per map     (fp16; both maps; the means fp32, 2 * (H + Q) * 4)
//   router      2 * NE * Q (router mode; plus the logits 4 * max_t * NE)
//   scratch     4 * max_t * (Q + r_max + K * F + Q + H) + 4 * max_t * 2 K + 4 * max_t (picks, weights, slot) + 4 * max_t * (H + H)
//               (routed and zero rows, g) + counters 16
//   dump        (when STRATA_QDH_ROW_DUMP is set) 4 * slots * (3 H + 2 K) + 4 (slot counter)
// open() prints the total in the engine's "decode row on layer" line (device_bytes()).
#pragma once

#include "strata/kernels/qdh_row_apply.hpp"
#include "strata/qdh/row.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::qdh {

class DecodeRow {
public:
    DecodeRow() = default;
    ~DecodeRow();
    DecodeRow(const DecodeRow&) = delete;
    DecodeRow& operator=(const DecodeRow&) = delete;

    /// Reads the spec (the path is `spec_path`), opens the donor row (QdhRow::open), checks the host layer against `host_n_layers`, and
    /// allocates + uploads the device state for windows of up to `max_t` rows of width `host_n_embd`.  On failure nothing is kept and
    /// `err` says why (the caller refuses the row and carries on).
    bool open(const std::string& spec_path, int64_t host_n_embd, int64_t host_n_layers, int64_t max_t, std::string& err);

    bool is_open() const { return open_; }
    int64_t host_layer() const { return host_layer_; }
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

    /// The request's counter line (rows applied and rows seen, and in router mode the picks and misses, since the last call), or "" when
    /// the row is off.  Reads the device counters (and, with the dump on, copies the dump slots out): call between windows only.
    std::string report();

    /// With the dump on: writes the dump slots taken so far to <path>.decode when there are new ones (one 4-byte read of the slot counter,
    /// then a copy only when it grew).  Called between windows (Verifier::run / run_slot_rows, before the window is staged, and report()),
    /// so the file appears during serving, not only at the request's end.  Nothing when the dump is off, full, or has failed once.
    void poll_dump();

private:
    void release();
    void copy_dump_out(uint32_t have);   ///< the first `have` dump slots to <path>.decode (between windows)
    bool open_ = false;
    bool router_ = false;
    int64_t host_layer_ = -1, H_ = 0, Q_ = 0, F_ = 0, NE_ = 0, K_ = 0, C_ = 0, max_t_ = 0, rmax_ = 0;
    float weight_ = 0.0f;
    size_t device_bytes_ = 0;
    int renorm_ = 0;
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
    uint32_t* counters_ = nullptr;        ///< [4]: rows applied, rows seen, picks, picks missed
    // the dump (STRATA_QDH_ROW_DUMP, decode side)
    float *dump_x_ = nullptr, *dump_r_ = nullptr, *dump_y_ = nullptr, *dump_w_ = nullptr;
    int32_t* dump_pick_ = nullptr;
    uint32_t* dump_n_ = nullptr;
    int64_t dump_slots_ = 0;
    std::string dump_path_;
    uint32_t dump_written_ = 0;           ///< rows written to the dump file so far
    bool dump_failed_ = false;            ///< a write failed: reported once, not retried every window
    uint32_t last_[4] = {0, 0, 0, 0};     ///< the counters at the last report()
};

}  // namespace strata::qdh
