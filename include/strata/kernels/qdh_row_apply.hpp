// include/strata/kernels/qdh_row_apply.hpp - QDH phase 2, step M5: the donor row on the decode path (device side).
//
// One launch per host layer and window group, after the combine that forms bo_ and before the stream write (verify.cpp, the
// group's post).  For each window row t with g[t] != 0 (rows with g == 0 are not touched: no add of 0 * y):
//   q   = (x - fwd_in) @ fwd_W + fwd_out                      x = the layer's MoE input (mixed_), width H; fwd_W [H][Q]
//   h   = silu(gate q) * (up q)                               gate, up [F][Q] (dense floats), F = the donor's expert width
//   ye  = down h                                              down [Q][F]
//   y   = (ye - bwd_in) @ bwd_W + bwd_out                     bwd_W [Q][H]
//   bo[t] += g[t] * (y - routed[t])                           routed = the host's routed part of bo (without the shared expert)
// The arithmetic is tools/qdh/row_ref.py and include/strata/qdh/row.hpp (QdhRow::compute, apply_corrected).
//
// Graph discipline: every pointer is fixed at capture and every value (maps, expert, g) lives in device memory that the host
// writes BETWEEN windows only; the launch is made whenever the row is on, so the window graph is captured once and replayed.
// counters[0] counts the rows applied (g != 0) and counters[1] the rows seen, both accumulated (the host reads them between windows).
// The dump (STRATA_QDH_ROW_DUMP): when dump_n is set, each applied row takes the next slot (dump_n is accumulated; a slot >= dump_slots
// is not written) and stores its x, routed part and unweighted y there; the host copies the slots out between windows.
#pragma once

#include <cstdint>

namespace strata::kernels {

struct QdhRowArgs {
    const float* x = nullptr;        ///< [n][H] the layer's MoE input rows (mixed_ + tb * N)
    float* bo = nullptr;             ///< [n][H] the combined MoE output rows (bo_ + tb * N); updated in place
    const float* routed = nullptr;   ///< [n][H] the routed part of bo for the same rows
    const float* g = nullptr;        ///< [n] per-row weight (device)
    uint32_t* counters = nullptr;    ///< [2]: rows applied, rows seen (accumulated)
    const float* fwd_W = nullptr;    ///< [H][Q]
    const float* fwd_in = nullptr;   ///< [H]
    const float* fwd_out = nullptr;  ///< [Q]
    const float* bwd_W = nullptr;    ///< [Q][H]
    const float* bwd_in = nullptr;   ///< [Q]
    const float* bwd_out = nullptr;  ///< [H]
    const float* gate = nullptr;     ///< [F][Q]
    const float* up = nullptr;       ///< [F][Q]
    const float* down = nullptr;     ///< [Q][F]
    int H = 0, Q = 0, F = 0, n = 0;  ///< the host width, the donor's residual and FFN widths, the rows of this call
    uint32_t* dump_n = nullptr;      ///< dump: the slot counter (null: no dump)
    float* dump_x = nullptr;         ///< dump: [dump_slots][H]
    float* dump_r = nullptr;         ///< dump: [dump_slots][H]
    float* dump_y = nullptr;         ///< dump: [dump_slots][H] (the unweighted y)
    int dump_slots = 0;
};

/// Launch on `stream` (no host sync).  Null members, n <= 0 or a width <= 0: nothing is launched.
void qdh_row_apply(const QdhRowArgs& a, void* stream);

}  // namespace strata::kernels
