// include/strata/qdh/row_decode.hpp - QDH phase 2, step M5: the donor row on the decode path (device state).
//
// One host layer, one donor expert (the spec of STRATA_QDH_ROW, read by QdhRow), its dense float matrices and maps uploaded to the
// device ONCE, the per-row weight array g (device, default: the spec's weight for every row), the routed scratch rows, the zero
// shared row and two counters.  Everything is allocated in open(), which runs before a window is captured; nothing is allocated or
// copied inside a window.  The host writes g only between windows (set_weights); the window's launch reads it by pointer.
//
// The decode hook (verify.cpp) forms the routed part of bo with the same combine as the window, the shared row replaced by zeros,
// then calls qdh_row_apply on the window's rows.  Off (STRATA_QDH_ROW unset): open() is never called and nothing is allocated.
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

    /// Reads the spec (the path is `spec_path`), opens the donor expert and the maps (QdhRow::open), checks the host layer against
    /// `host_n_layers`, and allocates + uploads the device state for windows of up to `max_t` rows of width `host_n_embd`.
    /// On failure nothing is kept and `err` says why (the caller refuses the row and carries on).
    bool open(const std::string& spec_path, int64_t host_n_embd, int64_t host_n_layers, int64_t max_t, std::string& err);

    bool is_open() const { return open_; }
    int64_t host_layer() const { return host_layer_; }
    int64_t n_embd() const { return H_; }
    float spec_weight() const { return weight_; }

    /// Device scratch: routed rows [max_t][n_embd], the zero shared row [n_embd], the per-row weights g [max_t].
    float* routed_dev() const { return routed_; }
    float* zero_dev() const { return zero_; }   // read only; the combine wrappers take the shared rows as float*
    const float* g_dev() const { return g_; }

    /// Launch arguments for window rows [tb, tb + n): x = the layer's MoE input rows, bo = the combined rows, routed = the routed rows
    /// formed for the same window (routed_dev() + tb * n_embd), all already offset by tb by the caller where needed.
    kernels::QdhRowArgs args(const float* x_tb, float* bo_tb, const float* routed_tb, int64_t tb, int n) const;

    /// Between windows only: writes g for rows [0, max_t) (all rows = the spec's weight by default).
    bool set_weights(const std::vector<float>& g, std::string& err);

    /// The request's counter line (rows applied and rows seen since the last call), or "" when the row is off.  Reads the device
    /// counters (and, with the dump on, copies the dump slots out): call between windows only.
    std::string report();

private:
    void release();
    void copy_dump_out(uint32_t have);   ///< the first `have` dump slots to <path>.decode (between windows)
    bool open_ = false;
    int64_t host_layer_ = -1, H_ = 0, Q_ = 0, F_ = 0, max_t_ = 0;
    float weight_ = 0.0f;
    // device: the dense expert and the maps (floats)
    float *gate_ = nullptr, *up_ = nullptr, *down_ = nullptr;
    float *fwd_W_ = nullptr, *fwd_in_ = nullptr, *fwd_out_ = nullptr;
    float *bwd_W_ = nullptr, *bwd_in_ = nullptr, *bwd_out_ = nullptr;
    float *routed_ = nullptr, *zero_ = nullptr, *g_ = nullptr;
    uint32_t* counters_ = nullptr;        ///< [2]: rows applied, rows seen
    uint32_t last_applied_ = 0, last_seen_ = 0;
    // the dump (STRATA_QDH_ROW_DUMP, decode side): device slots [dump_slots_][H] x3 and the slot counter, allocated in open() only when the
    // variable is set; report() copies the first slots out between windows and writes <path>.decode (fixed mode: picks = the expert, weight 1)
    float *dump_x_ = nullptr, *dump_r_ = nullptr, *dump_y_ = nullptr;
    uint32_t* dump_n_ = nullptr;
    int64_t dump_slots_ = 0, fixed_e_ = -1;
    std::string dump_path_;
    uint32_t dump_written_ = 0;   ///< rows written to the dump file so far
};

}  // namespace strata::qdh
