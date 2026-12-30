// capture_act.hpp - the activation summaries of the capture record (docs/SPEC-capture.md, section C), engine side.
//
// For every answer: at every STRATA_CAPTURE_ACT_EVERY-th layer (default 4), the residual stream's SUM and COUNT over the
// answer's decode rows, accumulated ON THE DEVICE inside the window graph: one tiny kernel per captured layer, on the
// stream that already holds x (mixed_, the layer's router input), storing fp32 sums into a mapped pinned host buffer with
// atomicAdd - as route_cfg_set_budgets and the copy kernel do, no host CUDA call happens inside a window (issue #31).
// The host reads the buffer once at the request's end (capture_act_sync, then capture_act_snapshot - a host read of
// mapped memory) and zeroes it for the next answer (capture_act_reset).  No per-token host copies.
//
// The sums and the count live in mapped host memory the device's atomics write, so the window graphs carry no per-window
// values: the rows' count is a graph constant, as the router sample's n_rows is (SPEC-capture "Engine path rules").
// Capture off (STRATA_CAPTURE unset, or STRATA_CAPTURE_ACT_EVERY=0): none of these are called and no node is added to a
// window's graph.
#pragma once
#include <cstdint>
#include <string>

namespace strata::kernels {

/// SPEC-capture section C default: every 4th layer.  0 turns kind C off (the router samples stay on).
constexpr int kCaptureActEveryDefault = 4;
/// The most layers the accumulator covers (the Qwen4 geometry is 40; the cap keeps the mapped buffer bounded).
constexpr int kCaptureActMaxLayers = 256;

/// Allocates the mapped pinned sums ([n_captured][hidden] fp32) and counts ([n_captured] u32), zeroed.  Call once, before
/// any graph capture.  every == 0 leaves kind C off (true, msg says so, nothing allocated).  False (msg says why) for a
/// shape it refuses or an allocation that fails.
bool capture_act_alloc(int n_layers, int hidden, int every, std::string& msg);
/// True when kind C is on for this process (allocated and not turned off by STRATA_CAPTURE_ACT_EVERY=0).
bool capture_act_active();
int capture_act_every();
int capture_act_hidden();
/// The captured layers' count and ids (the i-th captured layer is capture_act_layer(i), every-th from 0 up).
int capture_act_n_captured();
int capture_act_layer(int i);
/// True when `layer` is in the captured set (the window's layer walk gates its accumulate launch on this).
bool capture_act_captures(int layer);
/// Launch on `stream`, device only, graph-safe: the group's `n_rows` rows of x (row-major, `hidden` floats each) are
/// summed into the layer's accumulator and its count is raised by n_rows.  A layer outside the captured set is a no-op.
void capture_act_accum(int layer, const float* x, int n_rows, void* stream);
/// Host, between requests: the device sync that makes the request's last accumulate kernels whole before the snapshot.
void capture_act_sync();
/// Host: the accumulator's current sums [n_captured * hidden] and counts [n_captured].  A host read of mapped memory;
/// no CUDA call.  Call after capture_act_sync.
void capture_act_snapshot(float* sums, uint32_t* counts);
/// Host: zero the accumulator, so the next answer starts from zero.  A host write of mapped memory; no CUDA call.
void capture_act_reset();

/// DEBUG (STRATA_CAPACT_DUMP=1): the T=1 window's raw mixed_ at three points - 0 after gr_read_group(0) (the
/// attention half), 1 at the router (the FFN half), 2 at the C capture - copied to host-pinned buffers.
/// Point 3 is the router's logits_ row (n_expert floats) at the D capture point.
/// capture_act_dump_read copies them out (each `hidden` floats; the logits row the first n_expert).
void capture_act_dump_point(int point, const float* x, int n, void* stream);
void capture_act_dump_read(float* attn_mixed, float* router_mixed, float* capact_mixed, float* logits_row, int hidden);
/// DEBUG: point 5 = xn_'s first stream, 6 = bo_ (the attention output), 7 = the first 2048 bf16 of the router weight.
void capture_act_dump_read2(float* xn, float* bo, float* wrow, int hidden, float* mixed_before, float* xbf);
/// DEBUG: 9 = mixed_ right before moe_route, 10 = mixed_ right after it, 11 = logits_ right after it.
void capture_act_dump_read3(float* mb9, float* mb10, float* lg11, int hidden);

}  // namespace strata::kernels