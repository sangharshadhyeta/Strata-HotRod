// capture_router.hpp - the router samples of the capture record (docs/SPEC-capture.md, section D), engine side.
//
// Every Nth decode row (STRATA_CAPTURE_EVERY, formerly STRATA_CAPTURE_ROUTER_EVERY, default 8), at every layer, the router's
// top-k ids and logits (k = STRATA_CAPTURE_TAIL, default 32) are written by a kernel into a ring of slots in MAPPED PINNED
// host memory.  No host CUDA call happens inside a window (issue #31):
// the window's graph only stores; the host drains the ring between windows (capture_router_drain) and hands the records to the
// writer thread (src/core/capture_writer.cpp).  The sample counter and the ring's write index live in device memory, so the
// graphs carry no per-window values.  Capture off: none of these are called and no node is added to a window's graph.
#pragma once
#include <cstdint>
#include <string>

namespace strata::kernels {

/// SPEC-capture section D: "per layer, the router's top-32 ids and logits".  The record's default shape; STRATA_CAPTURE_TAIL
/// records more (up to kCaptureTailMax) for the edge hunt (LOOP-SIGNAL-2 §5.4: the top-32 entropy saturates, the tail may not).
constexpr int kCaptureTopK = 32;
/// The most experts a sample's shared-memory mask covers (Qwen3.8: 512, Qwen4: 256).  capture_router_alloc refuses more.
constexpr int kCaptureMaxExperts = 1024;
/// SPEC-capture section D default: every Nth decode row (STRATA_CAPTURE_EVERY; the living-model runs sample every 8).
constexpr int kCaptureRouterEveryDefault = 8;
/// STRATA_CAPTURE_TAIL default and maximum: the router distribution's head recorded per layer (32 = today's top-32 record).
constexpr int kCaptureTailDefault = 32;
constexpr int kCaptureTailMax = 128;
/// The ring's slots (each one sample of one layer).  Full: the sample is dropped and counted, never waited for.
constexpr int kCaptureRingSlots = 4096;

/// One slot of the ring, in mapped host memory (1040 bytes; the record keeps only the first `tail` of each array).
/// The device writes the payload, fences, then writes `seq` last; the host reads a slot only when its seq is the next one it expects.
struct CaptureSlot {
    uint32_t seq;                      ///< ring sequence number + 1 (0: never written)
    int32_t layer;                     ///< the router's layer
    uint32_t ord;                      ///< the decode row's ordinal (rows seen by this engine process)
    uint32_t pad;
    int32_t ids[kCaptureTailMax];      ///< the top-`tail` expert ids, by logit (largest first, equal logits: lower id first)
    float logits[kCaptureTailMax];     ///< their router logits (fp32, as the router wrote them)
};
static_assert(sizeof(CaptureSlot) == 16 + 4 * kCaptureTailMax + 4 * kCaptureTailMax, "capture slot layout");

/// The capture is on for this process: STRATA_CAPTURE=1 (read once).
bool capture_router_env_on();
/// Allocates the ring, the counters and the device state.  Call once, before any graph capture.  False (msg says why) when the
/// shape is refused (n_expert below kCaptureTopK or above kCaptureMaxExperts, `tail` outside 1..kCaptureTailMax) or an
/// allocation fails.  `tail` above n_expert is clamped to it.
bool capture_router_alloc(int n_expert, int every, int tail, std::string& msg);
bool capture_router_active();
/// The tail this process records (STRATA_CAPTURE_TAIL, clamped at alloc): how many of each slot's arrays the record keeps.
int capture_router_tail();
/// Launch on `stream`, after the layer's router wrote its logits: rows [row_base, row_base + n_rows) of `logits` (n_expert each).
/// Each sampled row gets one slot for this layer.  Device-only.
void capture_router_sample(int layer, const float* logits, int n_rows, int row_base, int n_expert, void* stream);
/// Launch on `stream` once per window, after the last layer: advances the decode ordinal by the window's rows.  Device-only.
void capture_router_window_end(int n_rows, void* stream);
/// Host, between windows: takes every whole slot the device has written, in order, through `take`, and returns how many.
/// No CUDA call.  Slots the device dropped are never written, so every slot taken is a sample.

/// The donor's second D stream (QDH heterogeneous pair, docs/PLAN-living-model.md baby step 17): the donor row's router state
/// beside the host's.  When STRATA_QDH_ROW's row is in router mode and STRATA_CAPTURE=1, the row's donor router scores the
/// mapped input in every decode window; the sampled rows (the same `ord % every` rule as the host's D samples, and the same
/// decode ordinal) get one slot of a second ring here, with the donor's top-`tail` ids and logits in the DONOR's space.  The
/// writer packs them as D2 records (kind 6, capture_format.py), joined to the host's D records by the per-reply id and the
/// ordinal.  The maps that put the donor's selection into the host's expert space are baby step 18's.
struct DonorSlot {
    uint32_t seq;                      ///< ring sequence number + 1 (0: never written)
    int32_t layer;                     ///< the donor's layer (the row's donor_layer)
    uint32_t ord;                      ///< the decode row's ordinal (the host engine's, as the D records')
    uint32_t pad;
    int32_t ids[kCaptureTailMax];      ///< the donor router's top-`tail` expert ids (the donor's own expert space)
    float logits[kCaptureTailMax];     ///< their logits (the donor router's, on the mapped input)
};
static_assert(sizeof(DonorSlot) == 16 + 4 * kCaptureTailMax + 4 * kCaptureTailMax, "donor slot layout");

using CaptureTake = void (*)(const CaptureSlot& slot, void* user);
using DonorTake = void (*)(const DonorSlot& slot, void* user);
int capture_router_drain(CaptureTake take, void* user);
/// Device-side drops (the ring was full when a sample was due).  Host read of mapped memory, between windows.
uint64_t capture_router_device_drops();

/// Allocates the donor ring.  `every` is the host ring's sampling rule (STRATA_CAPTURE_EVERY) and `tail` the host's
/// (STRATA_CAPTURE_TAIL, clamped at the donor's expert count), so the two streams' samples land on the same rows.
bool capture_router_donor_alloc(int n_expert, int every, int tail, std::string& msg);
bool capture_router_donor_active();
/// The host layer of the row that owns the donor ring (baby step 22): set once after alloc (verify.cpp), read by the
/// capture writer to record the D2 records' "host_layer" meta (the translators read it from the record, not the spec).
void capture_router_donor_set_host_layer(int layer);
int capture_router_donor_host_layer();
/// Launch on `stream`, after the row's donor router wrote its logits (the row's own device buffer, n_expert each): rows
/// [row_base, row_base + n_rows).  Each sampled row gets one donor slot for this layer.  Device-only.
void capture_router_donor_sample(int layer, const float* logits, int n_rows, int row_base, int n_expert, void* stream);
/// Host, between windows: takes every whole donor slot, in order, through `take` (the donor ring's own take type).
int capture_router_donor_drain(DonorTake take, void* user);
/// The donor ring's device-side drops (it was full when a sample was due).
uint64_t capture_router_donor_drops();

/// The on-device top-1 expert change-rate reduction (LOOP-SIGNAL-2 §3, the state gate; SPEC-capture section D): beside the
/// D sample, each sampled row's top-1 expert id is compared with the previous sampled row's top-1 of the same layer, and
/// (changes, totals) accumulate per layer into device-memory counters (the SPEC's rule), and the kernel stores the new
/// totals into mapped memory for the host to read between windows (capture_router_change_stats); the writer puts
/// them on the D records as the extensible "chg" meta.  No second router read and no GEMV: the comparison runs on the
/// router logits the sample kernel already reads.  Capture off: none of this is launched and the graphs are unchanged.

/// Resets the reduction for a new reply (the engine calls it where it calls reply_begin, between windows, after a device
/// sync): the counters go to zero and the previous top-1 to "none", so a reply's rate counts only its own samples.
/// No-op when capture is off.
void capture_router_reply_reset();
/// Host, between windows: one layer's cumulative (changes, totals) since the last reset, from the kernel's mapped store.
/// The reply's first sample has nothing to compare with, so the rate is changes / (totals - 1).  No CUDA call.
void capture_router_change_stats(int layer, uint64_t* changes, uint64_t* totals);

}  // namespace strata::kernels
