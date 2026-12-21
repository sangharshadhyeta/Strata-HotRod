// capture_router.hpp - the router samples of the capture record (docs/SPEC-capture.md, section D), engine side.
//
// Every Nth decode row (STRATA_CAPTURE_ROUTER_EVERY, default 64), at every layer, the router's top-32 ids and logits are
// written by a kernel into a ring of slots in MAPPED PINNED host memory.  No host CUDA call happens inside a window (issue #31):
// the window's graph only stores; the host drains the ring between windows (capture_router_drain) and hands the records to the
// writer thread (src/core/capture_writer.cpp).  The sample counter and the ring's write index live in device memory, so the
// graphs carry no per-window values.  Capture off: none of these are called and no node is added to a window's graph.
#pragma once
#include <cstdint>
#include <string>

namespace strata::kernels {

/// SPEC-capture section D: "per layer, the router's top-32 ids and logits".  The record's shape is this constant, for every model.
constexpr int kCaptureTopK = 32;
/// The most experts a sample's shared-memory mask covers (Qwen3.8: 512, Qwen4: 256).  capture_router_alloc refuses more.
constexpr int kCaptureMaxExperts = 1024;
/// SPEC-capture section D default: every Nth decode row.
constexpr int kCaptureRouterEveryDefault = 64;
/// The ring's slots (each one sample of one layer).  Full: the sample is dropped and counted, never waited for.
constexpr int kCaptureRingSlots = 4096;

/// One slot of the ring, in mapped host memory (272 bytes).  The device writes the payload, fences, then writes `seq` last;
/// the host reads a slot only when its seq is the next one it expects.
struct CaptureSlot {
    uint32_t seq;                      ///< ring sequence number + 1 (0: never written)
    int32_t layer;                     ///< the router's layer
    uint32_t ord;                      ///< the decode row's ordinal (rows seen by this engine process)
    uint32_t pad;
    int32_t ids[kCaptureTopK];         ///< the top-32 expert ids, by logit (largest first, equal logits: lower id first)
    float logits[kCaptureTopK];        ///< their router logits (fp32, as the router wrote them)
};
static_assert(sizeof(CaptureSlot) == 16 + 4 * kCaptureTopK + 4 * kCaptureTopK, "capture slot layout");

/// The capture is on for this process: STRATA_CAPTURE=1 (read once).
bool capture_router_env_on();
/// Allocates the ring, the counters and the device state.  Call once, before any graph capture.  False (msg says why) when the
/// shape is refused (n_expert below kCaptureTopK or above kCaptureMaxExperts) or an allocation fails.
bool capture_router_alloc(int n_expert, int every, std::string& msg);
bool capture_router_active();
/// Launch on `stream`, after the layer's router wrote its logits: rows [row_base, row_base + n_rows) of `logits` (n_expert each).
/// Each sampled row gets one slot for this layer.  Device-only.
void capture_router_sample(int layer, const float* logits, int n_rows, int row_base, int n_expert, void* stream);
/// Launch on `stream` once per window, after the last layer: advances the decode ordinal by the window's rows.  Device-only.
void capture_router_window_end(int n_rows, void* stream);
/// Host, between windows: takes every whole slot the device has written, in order, through `take`, and returns how many.
/// No CUDA call.  Slots the device dropped are never written, so every slot taken is a sample.
using CaptureTake = void (*)(const CaptureSlot& slot, void* user);
int capture_router_drain(CaptureTake take, void* user);
/// Device-side drops (the ring was full when a sample was due).  Host read of mapped memory, between windows.
uint64_t capture_router_device_drops();

}  // namespace strata::kernels
