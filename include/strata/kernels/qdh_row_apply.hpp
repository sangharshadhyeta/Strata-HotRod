// include/strata/kernels/qdh_row_apply.hpp - QDH phase 2, step M5 (v2): the donor row on the decode path (device side).
//
// One call per host layer and window group, after the combine that forms bo_ and before the stream write (verify.cpp, the group's
// post).  It is a fixed sequence of launches, every one made whenever the row is on (so the captured graph replays whatever the
// weights are); a row with g[t] == 0 returns in every launch before any work (never + 0 * y):
//   row_begin   counters; the dump slot of the row
//   map fwd     q = (x - fwd_in) @ fwd_W + fwd_out            (low rank: two launches, through a [rank] row)
//   logits      the donor router on q (router mode only)       logits[e] = wr[e] . q
//   topk        softmax, the first K picks, renormalisation (donor_renorm), misses weighted 0 (router mode only)
//   gu          h[k] = silu(gate_c q) * (up_c q) per pick k (c = the pick's candidate slot; misses return)
//   down        ye = sum_k w_k down_c h_k                      (one launch over the output columns)
//   map bwd     y = (ye - bwd_in) @ bwd_W + bwd_out           (low rank as fwd)
//   add         bo[t] += g[t] * (y - routed[t])
// Every per-row buffer is addressed by the local row index t (the caller offsets the pointers by the window's first row).  Weights are
// fp16 on the device (f16_bits.hpp), arithmetic in fp32.  The arithmetic is tools/qdh/row_ref.py and include/strata/qdh/row.hpp.
//
// Dump (STRATA_QDH_ROW_DUMP): when dump_n is set, a row with g != 0 takes the next slot (dump_n accumulates; slots >= dump_slots are
// not written) and its x, routed part, y, picks and weights are stored there; the host copies the slots out between windows.
#pragma once

#include <cstdint>

namespace strata::kernels {

/// One map on the device: dense W [din][dout] (rank 0), or U [din][rank] and V [rank][dout]; means in fp32 (in_mean / out_mean may be null).
struct QdhMapDev {
    const uint16_t* W = nullptr;
    const uint16_t* U = nullptr;
    const uint16_t* V = nullptr;
    const float* in_mean = nullptr;
    const float* out_mean = nullptr;
    int din = 0, dout = 0, rank = 0;
};

struct QdhRowArgs {
    // per-window rows (pointers already offset by the window's first row)
    const float* x = nullptr;        ///< [n][H] the layer's MoE input rows
    float* bo = nullptr;             ///< [n][H] the combined rows; updated in place
    const float* routed = nullptr;   ///< [n][H] the routed part of bo
    const float* g = nullptr;        ///< [n] the weights (device)
    int n = 0;                       ///< rows of this call
    // the maps and the experts (device, fixed for the life of the row)
    QdhMapDev fwd, bwd;
    QdhMapDev fwd_eng;               ///< the Engram input of the fwd map (W null: none)
    const float* eng = nullptr;      ///< [n][fwd_eng.din] the rows' Engram values
    QdhMapDev fwd_ple;               ///< the table input of the fwd map (W null: none)
    const float* ple = nullptr;      ///< [n][H] the host's n-gram table values of the rows' tokens
    const uint16_t* gate = nullptr;  ///< [C][F][Q] (C candidates)
    const uint16_t* up = nullptr;    ///< [C][F][Q]
    const uint16_t* down = nullptr;  ///< [C][Q][F]
    const int32_t* slot_of = nullptr;///< [NE] the candidate slot of each donor expert, -1 when not a candidate
    const uint16_t* router = nullptr;///< [NE][Q] (router mode; null in fixed mode)
    int renorm = 0;                  ///< 0: softmax weights p; 1: renormalised (donor_renorm 1); 2: unit weights w = 1 per pick (pool mode, no scale)
    float map_score = 1.0f;          ///< share_conf: sqrt of the map score: scales the donor pick's "surer than usual" ratio
    float min_prob = 0.0f;           ///< router mode: a row whose top pick has p < min_prob is skipped (no weights, no add; counter 4); 0: never
    int32_t* skip = nullptr;         ///< [n] (router mode, pool): 1 when the row was skipped by min_prob; null: no skip flag
    uint32_t* hist = nullptr;        ///< [NE] (router mode): the picks of each donor expert, accumulated (null: none; unused by the pool)
    int H = 0, Q = 0, F = 0, NE = 0, K = 0;   ///< host width, donor residual and FFN widths, donor experts, picks per token (1 in fixed mode)
    // per-window scratch (pointers offset by the window's first row)
    float* q = nullptr;              ///< [n][Q]
    float* lr = nullptr;             ///< [n][rank] (low rank only)
    float* logits = nullptr;         ///< [n][NE] (router mode)
    float* h = nullptr;              ///< [n][K][F]
    float* ye = nullptr;             ///< [n][Q]
    float* yb = nullptr;             ///< [n][H]
    int32_t* pick = nullptr;         ///< [n][K] the picks (fixed mode: the expert, written by the host once)
    float* wpick = nullptr;          ///< [n][K] the weights (fixed mode: 1, written by the host once)
    int32_t* slot = nullptr;         ///< [n] the dump slot of the row (-1: none)
    // baby step 27's supported map: the donor's own state at the current token, in PCA coordinates ([n][pca_d], device).  When pca_d > 0,
    // the row's donor input q = (concat(x, dpc) - in_mean) @ W + out_mean with the fwd map's W (din = H + pca_d); the donor state itself
    // is gathered and projected on the host (DecodeRow::pre_launch) and copied here.
    const float* dpc = nullptr;
    int pca_d = 0;
    // baby step 37's single pass: the table input to q, and the donor's attention over the translated past.
    // q = (x - fwd_in) @ fwd_W + (ple - ple_mean) @ pleW + fwd_out, then the donor's attention for donor_layer runs over the
    // translated past (qring/kring, indexed by absolute position) and its output is added to q before the router.
    const uint16_t* pleW = nullptr;    ///< [2048][5120] the table input's map
    const float* ple_mean = nullptr;   ///< [2048]
    struct QdhAttnDev {
        const uint16_t* q_a = nullptr;      ///< [5120][1280]
        const uint16_t* q_b = nullptr;      ///< [1280][32768]
        const uint16_t* kv = nullptr;       ///< [5120][512]
        const uint16_t* wo_a = nullptr;     ///< [4096][8192], 8 groups of 512 rows (the pack's wo_a.slice layout)
        const uint16_t* wo_b = nullptr;     ///< [8192][5120]
        const float* attn_norm = nullptr;   ///< [5120]
        const float* q_a_norm = nullptr;    ///< [1280]
        const float* kv_a_norm = nullptr;   ///< [512]
        const float* sinks = nullptr;       ///< [64]
        // step 41's single-pass scratch (device, one chunk of 128 rows at a time)
        float* xn = nullptr;                ///< [128][5120] the rmsnormed states
        float* u = nullptr;                 ///< [128][1280] the q_a projection (rmsnormed in place)
        float* kk = nullptr;                ///< [128][512] the raw kv projection
        float* oa = nullptr;                ///< [128][8192] the grouped wo_a output
    } attn;
    int64_t pos0 = 0;                 ///< the window's first absolute position (the rings are indexed by position)
    const uint16_t* qring = nullptr;  ///< [256][5120] the translated-state ring (device, this row's own)
    const uint16_t* kring = nullptr;  ///< [256][512] the roped kv ring (device, this row's own)
    const float* freqs = nullptr;     ///< [32] the rope frequencies (10000^(-k/32), k < 32)
    float* attn_o = nullptr;          ///< [n][32768] the attention output scratch (device, offset by the window's first row)
    // counters and dump (not offset)
    uint32_t* counters = nullptr;    ///< [8]: rows applied, rows seen, picks, picks missed, rows skipped by min_prob (accumulated); 5-7 unused
    uint32_t* dump_n = nullptr;      ///< the dump slot counter (null: no dump)
    float* dump_x = nullptr;         ///< [dump_slots][H]
    float* dump_r = nullptr;         ///< [dump_slots][H]
    float* dump_y = nullptr;         ///< [dump_slots][H]
    int32_t* dump_pick = nullptr;    ///< [dump_slots][K]
    float* dump_w = nullptr;         ///< [dump_slots][K]
    int dump_slots = 0;
    // share_conf (all null / 0 when off): the number of donor picks and the row's share are decided per token by router confidence
    const float* host_w = nullptr;   ///< [n][KH] the host router's weights of the same rows (device)
    int KH = 0;                      ///< the host's picks per token
    float* share = nullptr;          ///< [n] the donor's share of the row's mix (k_share)
    int32_t* crank = nullptr;        ///< [n][K] each winning donor pick's rank among all experts that run on the row (host kept + donor)
    float* cweight = nullptr;        ///< [n][K] its weight in that combined mix
    float* usual = nullptr;          ///< [33]: per rank the sums of the host weights [0..15] and donor weights [16..31], [32] rows (live)
    int32_t* nbuf = nullptr;         ///< [n] donor picks that won (-1: row off)
    uint32_t* trace = nullptr;       ///< [16]: [0..8] rows by picks won, [9] up, [10] down, [11] same, [12] last+1, [13] detector rows, [14] share sum (1e-4)
    const int32_t* force = nullptr;  ///< [1] nonzero: the loop detector fired on this window, every donor pick wins
    int min_donor = 0;               ///< donor picks that always enter
    int loop_only = 0;               ///< 1: the donor takes part only while the detector's flag is set (STRATA_QDH_DONOR_WHEN=looping)
    // the shuffled control (null / 0 when off): the row adds the donor output of `lag` tokens back
    float* ring = nullptr;           ///< [2 lag][H]
    int32_t* ring_at = nullptr;      ///< [1] tokens seen
    int lag = 0;                     ///< at least the window's rows
};

/// Launches the row on `stream` (no host sync).  Null members that the mode needs, n <= 0 or a width <= 0: nothing is launched.
void qdh_row_apply(const QdhRowArgs& a, void* stream);

/// Pool rows (v3, `pick router`, the donor experts computed on the host): the device part BEFORE the host's expert compute.  row_begin,
/// the fwd map (q into a.q), the donor router and the picks (a.pick, a.wpick, a.skip, the counters; a.slot_of is null: no device miss).
/// The caller then copies q, the picks, the weights and the skip flags to the host and runs the host compute.
void qdh_row_pre(const QdhRowArgs& a, void* stream);
/// Pool rows: the device part AFTER the host's expert outputs are in a.ye ([n][Q], on the device): the bwd map and the add (skip flags
/// honoured).  Pool rows use qdh_row_post in place of qdh_row_apply.
void qdh_row_post(const QdhRowArgs& a, void* stream);

}  // namespace strata::kernels
