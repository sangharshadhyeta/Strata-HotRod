#pragma once
#include <algorithm>
#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "strata/kernels/subfit_apply.hpp"
#include "strata/kernels/loop_adapter.hpp"   // LoopPick (--loop-adapter loop types)
#include "strata/kernels/route_shapes.hpp"   // the compiled (experts, k) pairs and kRouteMaxK

namespace strata::kernels {
/// STRATA_MASK=learn: the replaced picks of each decode row (a move of the mask, a stand-in swap): layer, the replaced expert, and its risk
/// (w x gap). Row r's list is n[r] long (entries past kMaskEvCap are counted, not kept); layer 0's launch of a window resets the rows.
constexpr int kMaskEvRows = 8;
constexpr int kMaskEvCap = 1024;
struct MaskEv {
    int32_t layer;
    int32_t expert;
    float x;
    int32_t kind;   // bit 0: 1 = a mask move, 0 = a stand-in swap; bits 1-4: the replaced pick's router rank (0-9), see mask_ev_pack
};
/// SPEC-recheck-gated (D): MaskEv::kind packs the event's kind in bit 0 (unchanged meaning) and the replaced pick's rank in bits 1-4.
constexpr int32_t mask_ev_pack(int kind, int rank) { return (int32_t) ((kind & 1) | ((rank & 15) << 1)); }
constexpr int mask_ev_kind(int32_t v) { return v & 1; }
constexpr int mask_ev_rank(int32_t v) { return (v >> 1) & 15; }
struct MaskEvs {
    unsigned n[kMaskEvRows];
    MaskEv e[kMaskEvRows][kMaskEvCap];
};
// Configure before session capture. Existing graphs retain their selected kernels.
// This experiment is off by default and does not modify the legacy router.
void native_router_set_enabled(bool enabled);
bool native_router_enabled();
/// The expert counts the fused top-10 router serves: 512 everywhere; the SYCL kernel serves 256 as well (the
/// 35B-class models), the CUDA one was not extended.
constexpr bool fused_router_experts(int64_t n_expert) {
#if defined(STRATA_GPU_SYCL)
    return n_expert == 512 || n_expert == 256;
#else
    return n_expert == 512;
#endif
}

// Pinned CUDA topk-moe contract for ONE token, 512 experts, top 10, softmax,
// no selection bias, lower normalization clamp 2^-14, and scale 1.
// Reads 512 finite F32 logits; writes 10 I32 IDs and 10 F32 weights. Equal
// computed probabilities select the lower expert index. All spans must be
// four-byte aligned and outputs disjoint from each other and the input.
// Requires a nonnull ordered CUDA stream. No allocation or synchronization.
void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream);
/// n_tok rows at once (logits [n,512], ids/weights [n,10]); each row exactly as the single call.
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream);
#if defined(STRATA_GPU_SYCL)
/// SYCL engine: the same for 256 experts as well as 512; logits [n, n_expert].
void native_router_top10_multi_ne(const float* logits, int32_t* ids, float* weights, int n_tok, int n_expert, void* stream);
#endif
/// STRATA_ROUTER_FUSED=1 (opt-in, read once): the router GEMV (`x` [n_tok][n_in] with row stride ldx, `w` the bf16 [512][n_in]) and the
/// 512 x 10 top-10 in ONE launch.  Writes the logits [n_tok][512] (bit-identical to bf16_gemv_fp32_mmvf_multi), ids and weights (as
/// native_router_top10_multi).  Needs native_router_fused_init() before any graph capture; `supported` is false until then.
bool native_router_fused_on();
void native_router_fused_init();
bool native_router_fused_supported(int64_t n_in, int64_t n_out, int n_tok, const void* x, int64_t ldx, const void* w);
void native_router_gemv_top10_fused(const float* x, int64_t ldx, const uint16_t* w, float* logits, int32_t* ids, float* weights,
                                    int64_t n_in, int64_t n_out, int n_tok, void* stream);
/// The same fused GEMV + top-k for any compiled (experts, k) pair of native_router_topk_supported (512 / 10 and 256 / 8): the
/// logits [n_tok][n_out] (bit-identical to bf16_gemv_fp32_mmvf_multi), ids and weights [n_tok][k] (as native_router_topk).
/// Shape-decided: `supported` is false for any other (n_out, k), so the caller keeps its two-launch path.
bool native_router_fused_topk_supported(int64_t n_in, int64_t n_out, int k, int n_tok, const void* x, int64_t ldx, const void* w);
void native_router_gemv_topk_fused(const float* x, int64_t ldx, const uint16_t* w, float* logits, int32_t* ids, float* weights,
                                   int64_t n_in, int64_t n_out, int k, int n_tok, void* stream);
/// The stand-in's ONE floor, in host-mapped memory the router kernel reads at every launch, so a captured graph follows a change
/// the host makes between windows (nothing moves it today; a controller that follows the drive's load, SPEC 19.8, would).
/// `lo` is the first rank that may be replaced (a HIGHER number replaces less, so it is the more careful); `hi` the last (9);
/// `margin` the largest score gap a replacement may have (1e30 = any); `edge` >= 0 makes the floor fractional: the rank below the
/// floor is replaced too, but only by a substitute within `edge` logits of it; -1 = off. (SPEC 17's per-part floors, with a
/// thinking / fence tracker, were built, measured and REMOVED: no gain from a higher code floor, see SPEC 17 and 18.1.)
/// The stand-ins' weight limit when STRATA_ROUTE_WMAX is unset (13 Dec, the About page's default): a pick of the stand-in ranks
/// takes a stand-in only below this router weight; 0 (STRATA_ROUTE_WMAX=0) = no weight limit, the rank rule alone. 0.099 is
/// Qwen3.8's own rank-3 mean weight; measured: Qwen4 on a 16 GB / 8 GB PC 0 of 26 answers wrong (5 of 26 with no limit),
/// Qwen3.8 0 of 26, but on the same prompts its decode fell from 22-24 to 15-19 tok/s (cache hits 94-95% -> 88-90%).
/// So the default follows the top-k it was measured on, as STRATA_ROUTE_TAIL_SKIP's does: on with a top-8 router (Qwen4: a
/// tail pick weighs ~1.4x a top-10 one), off with top-10 (Qwen3.8 reads clean without it).  STRATA_ROUTE_WMAX=<w> sets it for
/// any model.  Decode (verify.cpp) and the prompt path (prefill.cpp) both take it from standin_wmax_default().
inline constexpr float kStandinWmaxDefault = 0.099f;
/// The top-k the router's default-on rules were measured on: Qwen3.8's 512 x 10 router.  STRATA_ROUTE_TAIL_SKIP's default rank 7 (it drops
/// the 8th-10th expert of ten) is on only at this top-k, and the stand-ins' weight limit is off from it up (the top-k measured clean and
/// faster without the limit).  Any other top-k (Qwen4's 8) takes the measured-elsewhere defaults: no tail skip, the weight limit on.
inline constexpr int kMeasuredTopK = 10;
/// 14 Dec: the limit is on for every top-k.  Qwen3.8 without it, on an 80-question panel read by hand: a loop in the thinking on the
/// same question in both of two runs ("t=-0? t=-0? ...", 6,000 tokens, no answer; 98% of drafts accepted) and a dropped letter in a
/// final line; with the limit the same question is answered in 748 characters of thinking.  The four-answer leg that had passed
/// "no limit" on 13 Dec was too small to see a fault of about one in ten.  (top_k is kept: both callers pass it.)
inline float standin_wmax_default(int /*top_k*/) { return kStandinWmaxDefault; }
struct RouteCfg {
    int32_t lo;
    int32_t hi;
    float margin;
    float edge;
    float repl_gap;    ///< SWAP2: only a replaced pick whose stand-in is at least this many logits below it is counted for a quality swap (0 = every one)
    float want_lo;     ///< the demand counter's weight for a pick the floor replaces (rank >= lo); a pick below the floor counts 1 (default 1)
    int32_t maxrank;   ///< a stand-in must sit within this many places of the router's own ranking of all 512 experts (0 = any)
    float bias;   ///< CCE router bias: ln(1 + beta) added to a resident expert's logit before the top-10 (0 = off)
    float wmax;   ///< HOBBIT-style weight floor (STRATA_ROUTE_WMAX): a missed pick is replaced only when the router's own weight on it is below this (0 = off, the rank floor alone decides)
    float budget; ///< STRATA_ROUTE_BUDGET=<b>: ranks below `lo` take the budget test w * gap <= b instead of the margin / edge (0 = off)
    float budget_tail; ///< STRATA_ROUTE_BUDGET_TAIL=<b>: ranks at or above `lo` take a resident stand-in only when w * max(gap, 0) <= b (0 = off: any, as the margin says)
    int32_t ne;        ///< routed experts per layer (default 512; route_cfg_set_experts, at most 512): the stand-in stage's logits row stride, its loop bound and its pair-table stride
    int32_t k;         ///< experts each token uses (default 10; route_cfg_set_experts: 10 with 512, 8 with 256): the stand-in kernels' K (10 and 8 are compiled; any other k in 1..kRouteMaxK runs the generic instance)
    float bmult[256];  ///< STRATA_LAYER_SUB=1: a per-layer multiplier of both budgets (1 = the shared value); route_cfg_set_layer_budget_mult
};
void route_cfg_init(int lo, int hi, float margin, float edge, float bias = 0.f, int maxrank = 0, float want_lo = 1.f, float repl_gap = 0.f, float wmax = 0.f, float budget = 0.f, float budget_tail = 0.f);   ///< before graph capture
void route_cfg_set_floor(int lo);                                ///< between windows
int route_cfg_floor();                                           ///< the stand-in floor (the first rank a stand-in may replace) set by route_cfg_init; -1 when the stand-ins are off
/// The model's routed experts per layer (1..512) and its top-k (1..kRouteMaxK); once after route_cfg_init and before any route launch (the
/// launchers throw until it is called, and route_mask_set with another count is refused). Throws for any other value.
void route_cfg_set_experts(int n_expert, int top_k);
/// The active top-k of the route config: the host record strides (lp.orig, sub.orig / flag, the loop and MTP records) are k wide.
/// Throws until route_cfg_set_experts has been called. The look-ahead accepts only its compiled (experts, k) pairs (512 x 10, 256 x 8) and throws for others.
int route_cfg_k();
/// True when the route-resident, mask, post and loop kernels have a compiled instance for this top-k (10 or 8; with_route_k refuses any other k).
/// A model with another k runs those features switched off (route_shape_off_note), not refused.
bool route_k_supported(int k);
/// True when the stand-in kernels (native_route_resident) and their subfit apply run for this top-k: any k in 1..kRouteMaxK (10 and 8 use the
/// compiled instances, the rest the generic run-time-k instance). The mask, post and loop records still use route_k_supported.
bool route_resident_k_supported(int k);
/// A feature that runs only on the compiled shapes (route_shapes.hpp) is off for (n_expert, k): prints one stderr note per feature, the first
/// time it is asked for. The plain routing of such a model takes the generic path.
void route_shape_off_note(const char* feature, int n_expert, int k);
/// latent-experts branch (latent packs): the device table of group labels [n_layers][512] and the stand-in rule (mode 0: counted only, 1: a stand-in
/// must be of the missing expert's group).  Before graph capture.  route_group_stats: [0] stand-ins taken, [1] in another group (labels set).
void route_group_set(const int32_t* labels_dev, int mode, float bonus = 0.0f);   ///< mode 2: a same-group resident candidate gets `bonus` logits (soft preference)
void route_group_stats(unsigned long long out[2]);
void route_cfg_set_budget(float budget);                         ///< between windows (STRATA_ROUTE_BUDGET_DYN)
void route_cfg_set_budgets(float budget, float budget_tail);     ///< between windows (STRATA_ROUTE_BUDGET_AUTO): both budgets at once
void route_cfg_set_layer_budget_mult(int layer, float m);          ///< between windows (STRATA_LAYER_SUB): layer's budgets are the shared ones times m (a tolerant layer takes looser stand-ins); m > 0
const RouteCfg* route_cfg_device();
/// The same contract for a model family's (experts, top-k): 512 / 10 (Flash-Next: the two calls above, unchanged) and
/// 256 / 8 (Qwen3.6-35B-A3B).  logits [n_tok, n_expert], ids / weights [n_tok, k].  CUDA / HIP.
bool native_router_topk_supported(int n_expert, int k);
void native_router_topk(const float* logits, int32_t* ids, float* weights, int n_expert, int k, int n_tok, void* stream);
/// STRATA_ROUTER_TRACE_SCORES (opt-in, measurement): the router's top-N (9..16) of each row from its logits [n_tok, n_expert]: ids uint16
/// [n_tok, top_n] and the raw logits of those picks (rank order, the same selection as native_router_topk).  256 and 512 experts.  CUDA.
void native_router_topn_record(const float* logits, uint16_t* ids, float* lg, int n_expert, int top_n, int n_tok, void* stream);
/// STRATA_ROUTE_RESIDENT: swap non-resident picks of the segment's floor ranks for resident ones within the margin (see the .cu).
/// `stats` is nullptr or device uint64 counters: tail entries seen, swaps, non-resident before, non-resident after; with `cheap` set, [4] the
/// rank 0-1 stand-ins made for an expert outside the RAM tier (STRATA_ROUTE_RAM_FLOOR), so a block of 5 or more.
/// `want` is nullptr or the layer's slice of the wanted-expert counter (route_want_layer): the router's own top-10, counted
/// before any swap. Needs route_cfg_init first.
/// `rows` is nullptr or the layer's [8 rows][10] slice of the per-row record (route_rows_layer): the same original picks per window row.
void native_route_resident(const float* logits, int32_t* ids, float* weights, const int32_t* res_layer, int n_tok,
                           unsigned long long* stats, void* stream, float* want = nullptr, int32_t* rows = nullptr, float* repl = nullptr,
                           const uint8_t* ring = nullptr, const uint8_t* cheap = nullptr, unsigned long long* bstats = nullptr,
                           float* row_shift = nullptr, const float* pair_c = nullptr, int32_t* lrn_rec = nullptr, int layer = 0,
                           const float* pair_pe = nullptr, MaskEvs* mev = nullptr, int row_base = 0, float* margin_out = nullptr,
                           const SubfitRoute* sub = nullptr, const LoopPick* lp = nullptr,
                           int32_t* cand = nullptr,   // STRATA_CAPTURE: [n_tok][kk] as ids, the rule's stand-in per kept pick (-1 otherwise); nullptr = off
                           bool generic_instance = false);   // generic_instance: the run-time-k instance even when a compiled one exists (tests only)
/// SPEC-recheck-gated (C): margin_out = nullptr or the device array [rows] (row_base + t); layers 0-3 min their router's top-1 minus top-2
/// raw logit into it (the caller sets it to a large value before the window).  Other layers leave it alone.
/// STRATA_STANDIN_BALANCE: pair_pe = the layer's [ne][ne] risk factor (clip(err / mean err, 0.25, 4) of a ready pair, 1 otherwise), or nullptr.
/// STRATA_STANDIN_LEARN: pair_c = the layer's [ne][ne] correction (nullptr: none); lrn_rec = nullptr or the rows' [n][4] first-stand-in
/// records (layer, rank, true expert, stand-in; layer -1 until set, the host resets them per window); layer = this layer's index.
/// The learner's y_s / y_e are copied by the combine kernels (learn_tap.hpp), not by a launch of their own.
/// STRATA_FRAGILE_RECHECK: nullptr or n_tok floats, zeroed by the caller before the window; each replaced pick adds its router
/// weight times max(gap, 0) to its row (gap: the pick's logit minus the stand-in's).  Off: nullptr, and the kernel adds nothing.
/// STRATA_RING (the look-ahead ring): one byte per (layer, expert) on the device, 1 while a Foresight ring slot holds the expert and
/// its copy has landed (set on the copy stream after the copy, cleared before the slot is refilled).  The router counts such an
/// expert as resident: a pick it holds is computed exactly on the GPU from the slot, and it may serve as a stand-in.  Allocated
/// once, outside graph capture, before the first window.
/// STRATA_RING_GPU (the look-ahead as a graph node): at each layer l of a decode window the router of layers l+1 and l+2 is applied to
/// layer l's MoE input on the GPU and their top-k are written straight into host-mapped memory, [n_layers][dists][8 rows][k], where the
/// pool reads them at layer l's dispatch (after the doorbell, which the kernels precede in the stream).  Punctual: a fixed lead of one
/// and two layers, no thread to be busy or late.  Allocated once, outside graph capture.  The shape is the model's (n_expert, k): the
/// logits are [8][n_expert] per slot and the picks [8][k]; false (no compiled instance for that shape, or no room) leaves it off.
bool route_pred_alloc(int64_t n_layers, int n_expert, int k);
bool route_pred_active();
/// Parks the look-ahead (route_pred_active() answers false) while nothing consumes its picks; the buffers stay.
void route_pred_park(bool parked);
const int32_t* route_pred_host();                                   ///< the table the host reads
int route_pred_k();                                                 ///< the table's picks per token (the model's k; 0 when not allocated): its row stride
/// The table is [target layer][slot][8 tokens][k ranks] ids, slot = route_pred_slot(dist): 0 for dist 1, 1 for dist 2, 2 for dist 4
/// (dist 4 is computed only with STRATA_LA_LEARN=1).  Every reader and writer takes its slot from route_pred_slot.
constexpr int kRoutePredDists = 3;
inline int route_pred_slot(int dist) { return dist == 1 ? 0 : dist == 2 ? 1 : dist == 4 ? 2 : -1; }
inline int route_pred_dist(int slot) { return slot == 0 ? 1 : slot == 1 ? 2 : slot == 2 ? 4 : -1; }   ///< the inverse of route_pred_slot
int32_t* route_pred_dev(int64_t target_layer, int dist);            ///< dist 1, 2 or 4: the slab of 8 x 10 ids, device alias
float* route_pred_logits();                                          ///< scratch, 8 x 512 floats (slot 0)
float* route_pred_weights();                                         ///< scratch, 8 x 10 floats (slot 0)
float* route_pred_logits_at(int slot);                               ///< SPEC-router-fuse: the slot's 8 x 512 logits (3 slots)
float* route_pred_weights_at(int slot);                              ///< SPEC-router-fuse: the slot's 8 x 10 weights
/// STRATA_LA_GEMV_Q8 (opt-in): the 8-bit router copies, [n_layers][n_expert][n_embd] int8 + [n_layers][n_expert] fp32 scales.  Allocated
/// before the capture (false: not allocated); made per layer with router_q8_quantize; read by the GEMV only when route_pred_q8_ready().
bool route_pred_q8_alloc(int64_t n_layers, int64_t n_embd);
void route_pred_q8_set_ready(bool ready);
bool route_pred_q8_ready();
int64_t route_pred_q8_bytes();                                        ///< the copies' VRAM (int8 rows and fp32 scales), 0 when not allocated
int8_t* route_pred_q8_w(int64_t layer);                               ///< the layer's int8 rows (n_expert x n_embd); null: none
float* route_pred_q8_s(int64_t layer);                                ///< the layer's per-row scales (n_expert); null: none
/// SPEC-router-fuse step 1: one dist of the look-ahead for the fused selection: its logits (8 x 512, the GEMV's), ids (the target
/// layer's slab), weights (8 x 10), the target layer's mask / mask-resident / ring / cheap slices, the residency slice `res` for the
/// edge skip and tail read (nullptr: none), and whether those two are on.  nullptr logits: the dist is not computed this window.
struct RoutePredDist {
    float* logits;
    int32_t* ids;
    float* w;
    const uint8_t* mask;
    const int32_t* mres;
    const uint8_t* ring;
    const uint8_t* cheap;
    const int32_t* res;
    int layer;
    bool edge_on;
    bool tail_on;
};
/// The look-ahead's post-GEMV chain for all dists in one launch (top-10, the mask, route_pred_edge_skip, route_pred_tail_read), each
/// dist exactly as the one-kernel launches run it.  n_tok 1..8, tail_all as route_pred_tail_read's.  Needs the same setup as those.
/// STRATA_LA_NEED: `need` (device word, bit = route_pred_slot) names the dists this launch computes; a dist whose bit is 0 is skipped on the
/// device (nullptr: every dist, as before).
/// phase (STRATA_LA_TIMING's split only; 0, the default, is the fused launch): 1 = the top-k of every dist alone, 2 = the mask / edge /
/// tail steps alone (they read the ids of the phase 1 launch before them on the same stream).  Both phases give the fused launch's values.
void route_pred_select(const RoutePredDist (&d)[kRoutePredDists], int n_tok, int tail_all, void* stream, const uint32_t* need = nullptr,
                       int phase = 0);
/// STRATA_LA_NEED: the dists the next window computes (bit = route_pred_slot): `picks` the top-10 / mask / edge / tail chain, `gemv` the
/// router GEMV (picks is a subset of gemv).  Written stream-ordered on `stream`.
void route_pred_need_set(uint32_t picks, uint32_t gemv, void* stream);
const uint32_t* route_pred_need_dev();        ///< the picks word route_pred_need_set writes (nullptr: none, all dists run)
const uint32_t* route_pred_need_gemv_dev();   ///< the GEMV word (nullptr: as route_pred_need_dev)
/// STRATA_MASK (opt-in, changes the output): the per-layer mask of the least-used experts, device [layers][n_expert] (1 = masked),
/// set once at start on the current GPU; lo / edge are the mask's floor (RANKS lo, or STRATA_MASK_FLOOR), EDGE.  cost_lo (< 0: lo) is the
/// stand-ins' first rank: the SSD-demand counters count only the router's picks below it.  false: `msg` says why.
bool route_mask_set(const uint8_t* host, int64_t n_layers, int64_t n_expert, int lo, float edge, std::string& msg, int cost_lo = -1);
const uint8_t* route_mask_layer(int64_t layer, int64_t n_expert);   ///< the layer's mask; nullptr when unset or on another GPU
/// The mask's host copy, flat [layers][n_expert] (1 = masked); empty until route_mask_set succeeds.  The RAM tier gives masked experts the lowest keep priority.
const std::vector<uint8_t>* route_mask_host();
/// Moves the layer's masked picks of the n_tok rows (ids / weights [n_tok][10], logits [n_tok][512]) by the rule above; row_shift (device,
/// nullable) gets each move's w x gap.  The same call moves the look-ahead's guesses under the target layer's mask (no row_shift).
/// mev (STRATA_MASK=learn): each move's layer, replaced expert and w x gap go to row (row_base + t) of the list; layer 0 resets the rows.
/// STRATA_MASK_RESIDENT: res (the layer's residency slice, route_resident's `res`), ring and cheap (the layer's ring and RAM-tier slices, nullable)
/// make the rule resident-aware: a masked pick moves only when it is not cheap, and only onto a cheap expert.  res == nullptr: the old rule.
/// With mev (a decode row) the layer's non-cheap picks are counted in the SSD-demand counters (route_mask_cost_read).
void native_route_mask(float* logits, int32_t* ids, float* weights, const uint8_t* mask, int n_tok, float* row_shift, void* stream,
                       MaskEvs* mev = nullptr, int layer = 0, int row_base = 0, const int32_t* res = nullptr, const uint8_t* ring = nullptr,
                       const uint8_t* cheap = nullptr, const SubfitRoute* sub = nullptr, const LoopPick* lp = nullptr);
/// SPEC-router-fuse step 2: the layer's own post-routing stages in one launch, one warp per token, in this order: the learner's label copy
/// (label, nullable: the logits of the layer, copied), the layer's mask (mask nullable: no mask; mres / mring / mcheap as native_route_mask's
/// res / ring / cheap), then native_route_resident's stage (res nullable: no stand-in stage; the other pointers as native_route_resident's).
/// The arguments are exactly the two calls' (the verifier computes them as it does for those calls); each output is theirs.
struct RoutePostArgs {
    float* logits;
    int32_t* ids;
    float* weights;
    int n_tok;
    int layer;
    int row_base;
    const uint8_t* mask;
    MaskEvs* mev;
    const int32_t* mres;
    const uint8_t* mring;
    const uint8_t* mcheap;
    float* row_shift;
    const int32_t* res;
    unsigned long long* rstats;
    float* want;
    int32_t* rows;
    float* repl;
    const uint8_t* rring;
    const uint8_t* rcheap;
    unsigned long long* bstats;
    const float* pair_c;
    int32_t* lrn_rec;
    const float* pair_pe;
    float* label;
    float* margin_out = nullptr;   // SPEC-recheck-gated (C): the early margin of layers 0-3 (nullptr = off)
    const SubfitRoute* sub = nullptr;   // SPEC-substitute-fit stage 2: the layer's corrections (nullptr = off)
    const LoopPick* lp = nullptr;       // --loop-adapter loop type 3: this layer's pass-1 record (nullptr or on = false: the stock rule)
    int32_t* cand = nullptr;            // STRATA_CAPTURE: [n_tok][K] (as ids) the rule's stand-in per kept pick, -1 otherwise (nullptr = off)
};
void native_route_post(const RoutePostArgs& a, void* stream);
/// STRATA_MASK_RESIDENT: the SSD-demand counters, flat [layers][512] (the router's non-cheap picks since the start, u32, wrapping). false: none.
bool route_mask_cost_read(std::vector<uint32_t>& out);
/// STRATA_MASK=learn: copies the changed layers of `host` (same size as the set mask) to the device and the host copy. false: not set.
bool route_mask_update(const std::vector<uint8_t>& host);
/// STRATA_MASK_RESIDENT: between windows, on = this window is a control (the mask moves no pick; the masked picks are still counted). No-op unset.
void route_mask_control(bool on);
/// STRATA_FRAGILE_CTRL_EVERY: the fragile control flag's allocation (host-mapped, once).  Call it before any graph capture (the verifier's init);
/// false when it cannot be had, and then no window is a control.
bool route_fragile_control_alloc();
/// STRATA_FRAGILE_CTRL_EVERY: between windows, on = this window is a fragile control (route_resident_k moves no pick and the mask kernel
/// moves none either, so row_shift stays 0).  Read at each launch from host-mapped memory, graph-safe as route_mask_control.  false when the
/// flag was never allocated (route_fragile_control_alloc); true otherwise.
bool route_fragile_control(bool on);
/// SPEC-recheck-cheap change 1: the fragile flag as a row count, between windows (same contract as route_fragile_control).  Rows t of the
/// window with row_base + t < n keep the router's picks (no stand-in move, no mask move, row_shift 0); the rest run as usual.  n = 0: none;
/// n >= 32: every row (the all-ones mask), as route_fragile_control(true).  false when the flag was never allocated.
bool route_fragile_rows(int n);
/// SPEC-recheck-gated step A: the fragile hold as a row bitmask, between windows (same contract as route_fragile_rows).  Bit r set = window
/// row r keeps the router's picks (no stand-in move, no mask move, row_shift 0); rows >= 32 are held only by 0xFFFFFFFF, which holds every
/// row (the control window).  false when the flag was never allocated.
bool route_fragile_hold(uint32_t bits);
/// true when the hold flag exists (route_fragile_control_alloc succeeded).
bool route_fragile_hold_ready();
/// SPEC-recheck-gated step F: the per-row shift cap.  route_shift_cap_alloc (once, before any graph capture); route_shift_cap_set(caps, n):
/// between windows, row r < n is capped at caps[r] (the rest +inf); a move that would take the row's shift past its cap is refused (the pick
/// stays the router's own).  route_shift_cap_read(moves, rows): between requests, the refusals since the last read (moves refused; row launches
/// with at least one refusal), reset.  Without the alloc, nothing is capped.
bool route_shift_cap_alloc();
bool route_shift_cap_set(const float* caps, int n);
bool route_shift_cap_read(unsigned long long& moves, unsigned long long& rows, unsigned long long* corrected = nullptr,
                          unsigned long long* substituted = nullptr);
/// The seen / moved counts since the last read (read and reset); false when no mask is set.
bool route_mask_read(unsigned long long& seen, unsigned long long& moved);
/// STRATA_LA_MODEL=<file> (opt-in): the per-layer d=1 linear expert predictors, folded into one bf16 [n_expert x n_embd]
/// matrix and a bias per target layer (tools/predictor/export_la_model.py writes the file).  Loaded once before graph capture;
/// false (with the reason in `msg`) leaves the look-ahead on the routers.  The decode look-ahead's next-layer guess then applies
/// the target layer's matrix and bias instead of that layer's router.
/// A LAM2 file carries the layers, experts, hidden size, top-k and the model's identity (`model_fp`, la_learn_model): a file for
/// another model or another (experts, top-k, layers, hidden) is refused.  A LAM1 file (no identity) is the 512 x 10 model's only.
bool route_pred_model_load(const char* path, int64_t n_layers, int64_t n_embd, int n_expert, int k, uint64_t model_fp, std::string& msg);
const uint16_t* route_pred_model_w(int64_t target_layer);           ///< null: no predictor for this layer (the router is used)
const float* route_pred_model_b(int64_t target_layer);
void route_pred_bias_add(float* logits, const float* bias, int n_tok, void* stream);   ///< logits [n_tok x n_expert] += bias
/// STRATA_LA_LEARN=1 (opt-in): the look-ahead's learned low-rank correction per (source layer, dist), four slots (plain, rank 4, 8, 16)
/// trained live, and a leader chosen by a Newcombe test on the hits (native_router.cu, la_learn_*).  la_learn_alloc once before graph
/// capture (false with the reason in msg); la_learn_forward in the look-ahead after the router's logits (route_pred_logits: the
/// leader's); la_learn_label at each layer after its router (the label, copied for the batch); la_learn_window_end after the layers
/// (timing stamp); the batch runs on a side stream: la_learn_post_launch after a learning window's graph launch, la_learn_pre_launch
/// before every window's graph launch (it waits for the last batch).  The graph reads the leader and the flags from device memory.
/// The learner's index is the VISIT: one step of the layer schedule (build_loop_schedule; a visit is a layer on one pass).  Without a loop
/// visit == layer.  n_visits: the schedule's visit count (0: n_layers); with more visits than layers la_learn_set_pairs must follow.
bool la_learn_alloc(int64_t n_layers, int64_t n_embd, int lo, bool timing, std::string& msg, int64_t n_visits = 0);
bool la_learn_active();                                              ///< allocated, on the scratch GPU
uint64_t la_learn_bytes_per_visit();                                 ///< the learner's VRAM divided by its visits (0: not allocated)
void la_learn_forward(int64_t visit, int dist, const float* x, int n, void* stream);
/// SPEC-router-fuse step 1: la_learn_forward with the dist's route scratch (route_pred_logits_at(route_pred_slot(dist)) on entry: the
/// plain logits; the leader's on exit).  la_learn_forward is this with route_pred_logits().
void la_learn_forward_at(int64_t visit, int dist, const float* x, int n, void* stream, float* route);
/// la_learn_forward_at with its projections in scratch and no input saved.  Not needed for loop visits (each visit has its own buffers);
/// kept for a caller that must not write a visit's buffers.
void la_learn_forward_scratch_at(int64_t visit, int dist, const float* x, int n, void* stream, float* route);
/// The loop's pairs.  visit_layer and visit_pass: each visit's physical layer and pass (n_visits, in schedule order).  tgt and ok have
/// n_visits * la_learn_num_dists() entries, index visit * la_learn_num_dists() + la_learn_dist_index(dist): tgt is the target visit (-1:
/// none), ok 1 when the pair learns and scores this window.  Called once after la_learn_alloc, with the same n_visits.  False when the
/// learner is off or the sizes do not match.
bool la_learn_set_pairs(const int* visit_layer, const int* visit_pass, const int* tgt, const int* ok, int n_visits);
int la_learn_num_dists();
int la_learn_dist_index(int dist);
void la_learn_label(int64_t visit, const float* true_logits, int n, void* stream);
/// SPEC-router-fuse step 2: the visit's label slab (rows 0..n-1 this window) for the post-routing kernel's copy; nullptr when the learner is off.
float* la_learn_label_dev(int64_t visit, int n);
void la_learn_window_end(void* stream);
void la_learn_pre_launch(void* stream);
void la_learn_post_launch(void* stream, const int* resident, int n);
/// STRATA_LA_LEARN_NEXT=2 (pipelined): true when the main learner runs pipelined; la_learn_pipe_window is then the learning window's copy and
/// published-slot choice (its word, on stream, before the window's graph).  The pipelined batch runs during the next window; nothing waits.
bool la_learn_pipe();
void la_learn_pipe_window(void* stream);
/// a window the per-window pass choice stopped early: no batch (its later visits' rows are stale); counted for the report
void la_learn_stopped_window();
/// STRATA_LA_SCORE_ON_TRAIN: this window's device train gate and GEMV word, on stream after la_learn_pre_launch (no-op when the switch is off)
void la_learn_window_gate(void* stream);
/// STRATA_LA_SCORE_ON_TRAIN is on for the learner: the window's GEMV word is then set by la_learn_window_gate (the picks otherwise)
bool la_learn_score_on_train();
std::string la_learn_report();                                       ///< the stats line(s) since the start; "" when off
/// The learner's cumulative cost (for the per-request look-ahead line): on = the learner exists, timed = STRATA_LA_LEARN_TIMING or STRATA_LA_TIMING.
struct LaLearnCost { bool on = false, timed = false; uint64_t windows = 0, trained = 0, waited = 0; double launch_ms = 0.0, wait_ms = 0.0; };
void la_learn_cost(LaLearnCost& out);   ///< syncs the last batch and the timed waits: call at a request's end
bool la_learn_save(const char* path, std::string& msg);              ///< the leaders (fp16) and their ranks
bool la_learn_load(const char* path, std::string& msg);              ///< before the first request; the file must match the model (identity, shape)
/// The model's identity (the session fingerprint): every LAL1 file carries it, and save / load refuse without it.  Set before la_learn_open.
void la_learn_set_model(uint64_t fp);
/// The identity set by la_learn_set_model (0: not set yet).  The LAM2 predictor file is keyed to it.
uint64_t la_learn_model();
/// The allocated learner runs this (experts, top-k) shape: the window's learning gate (false when off or another shape).
bool la_learn_shape_ok(int64_t ne, int64_t k);
/// STRATA_MTP_LA=1 (opt-in, with STRATA_MTP_SLOTS and the main learner): the drafter's look-ahead, a second instance (L = 2: layer 0 the
/// main model's input, layer 1 the drafter; dist 1, lo 2).  la_mtp_alloc once before graph capture (needs the main learner on), with the
/// drafter's own (experts, top-k): a compiled pair (512 x 10, 256 x 8), else refused with a message.  Per window (decode, in the window's
/// graph): la_mtp_route() takes the drafter's plain logits (NE per row), then la_mtp_forward(x, n) runs the forward and writes the leader's
/// top K per row to the mapped record la_mtp_pred_host() (word 0 the sequence, word 1 the rows, then K ids per row).  The drafter's round:
/// la_mtp_take_source(row) before its graph, la_mtp_label(logits) in it, la_mtp_batch() when its stream is idle; la_mtp_res_row() is the
/// drafter's slot map (NE ints).  la_mtp_pre_launch before every window's graph launch (waits for the batch and the copies).
bool la_mtp_alloc(int64_t n_embd, int64_t ne, int64_t k, bool timing, std::string& msg);
bool la_mtp_shape_is(int64_t ne, int64_t k);   ///< the instance was allocated for this drafter shape (false when off)
bool la_mtp_active();
float* la_mtp_route();
void la_mtp_forward(const float* x, int n, void* stream);
int* la_mtp_res_row();
void la_mtp_take_source(int row, void* stream);
void la_mtp_label(const float* logits_row, void* stream);
void la_mtp_batch();
void la_mtp_pre_launch(void* stream);
const int* la_mtp_pred_host();
bool la_mtp_save(const char* path, std::string& msg);
bool la_mtp_load(const char* path, std::string& msg);
std::string la_mtp_report();                                         ///< the drafter's stats line(s); "" when off
/// STRATA_LA_EDGE_SKIP (default on, =0 off): route_pred_edge_skip_alloc once before graph capture; route_pred_edge_skip after the look-ahead's top-10
/// writes a predicted rank lo-1 id as -1 when a resident stand-in is within the edge (the floor's config); skips are counted on the
/// device, and route_pred_edge_skips_take returns the count since the last take and zeroes it.
void route_pred_edge_skip_alloc();
void route_pred_edge_skip(const float* pred_logits, int32_t* pred_ids, const int32_t* res_layer, int n_tok, void* stream);
unsigned long long route_pred_edge_skips_take();
/// STRATA_LA_TAIL_READ (opt-in): route_pred_tail_read after the look-ahead's top-10 of a layer (its weights in route_pred_weights, the logits in
/// route_pred_logits) writes a predicted rank lo..hi id as -1 when the router would replace it with a resident stand-in (the window's budgets).
/// route_pred_tail_read_take returns the count since the last take and zeroes it.  route_cfg_tail_open: the open rule (no tail reads needed).
void route_pred_tail_read_alloc();
void route_pred_tail_read(const int32_t* res_layer, int32_t* pred_ids, int n_tok, void* stream, int all_ranks = 0);
unsigned long long route_pred_tail_read_take();
bool route_cfg_tail_open();
void route_ring_alloc(size_t n);
uint8_t* route_ring_ptr();                                   ///< the whole table (nullptr when not allocated)
const uint8_t* route_ring_layer(int64_t layer, int64_t n_expert);   ///< the layer's slice, nullptr when not allocated
/// SWAP2 (STRATA_SWAP2_MAX > 0): the experts stand-ins replaced, counted per (layer, expert) on the device (route_repl_layer is the layer's slice);
/// route_repl_drain adds them to a host array and clears them.  The swap round may bring the most replaced ones into slots nothing needs.
inline int route_swap2_max() {
    static const int v = [] { const char* e = std::getenv("STRATA_SWAP2_MAX"); return e != nullptr ? std::max(0, std::atoi(e)) : 2; }();
    return v;
}
inline float route_swap2_gap() {
    static const float v = [] { const char* e = std::getenv("STRATA_SWAP2_GAP"); return e != nullptr ? std::max(0.0f, (float) std::atof(e)) : 1.0f; }();
    return v;
}
void route_repl_alloc(size_t n);
float* route_repl_layer(int64_t layer, int64_t n_expert);
bool route_repl_active();
void route_repl_drain(float* usage2, size_t n);
/// SPEC 13.40 (STRATA_COUNT_KEPT=1): the per-row record of the router's original top-10, so the swap round counts only the rows of a
/// window whose input token was kept (rows 0..a after a accepted drafts).  `route_rows_apply(kept, ...)` adds those rows' picks to the
/// host usage table after the acceptance is known; with this on the atomic count (`want`) is not used.
void route_rows_alloc(int64_t n_layers, int k);   ///< k: the model's picks per row (the route config's k)
int32_t* route_rows_layer(int64_t layer);   ///< nullptr when not allocated
int route_rows_k();                         ///< the picks per row the record holds (0 when not allocated)
bool route_rows_active();
void route_rows_set_counting();   ///< STRATA_COUNT_KEPT: the record feeds the swap round
bool route_rows_counting();
bool route_rows_read(int32_t* out, int64_t n_layers);   ///< [layers][8 rows][route_rows_k()] of the last window (STRATA_PICK_TRACE)
void route_rows_apply(int kept, float* usage, int64_t n_layers, int64_t n_expert);
/// STRATA_ROUTE_RAM_FLOOR=1 (opt-in, read once): a non-resident rank 1 pick (rank 0 too with STRATA_ROUTE_RAM_FLOOR_RANK0=1) may
/// take a stand-in within STRATA_ROUTE_RAM_FLOOR_MARGIN logits (`cheap`, below, marks the RAM tier).  Measured 20 Oct (210 MMLU-Pro
/// questions): 26% of decode time was the CPU path waiting on SSD fetches for such picks.  Off again by default (20 Oct night):
/// broken answers in a pi harness session on a cold card (hit rate 59-85%), cause not yet separated from the ranks 2-9 stand-ins
inline bool route_ram_floor_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_ROUTE_RAM_FLOOR"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}
/// The RAM-tier table of STRATA_ROUTE_RAM_FLOOR: one byte per (layer, expert), 1 while the expert has a RAM-tier place.  Host-mapped
/// (the host writes it, the router reads it at each launch).  Allocated once, outside graph capture, before the complement is ready.
void route_cheap_alloc(size_t n);
uint8_t* route_cheap_host();                                        ///< the host copy (nullptr when not allocated)
/// STRATA_LA_STANDIN_READ: the landed table (one byte per (layer, expert), host-mapped; 1 = a stand-in-rank read-ahead has landed in RAM).
/// route_landed_alloc sets the device address the router reads; route_landed_host is the host copy; route_landed_kept_take returns and zeroes
/// the stand-in picks the marks kept exact since the last take (the request's log line).
void route_landed_alloc(size_t n);
uint8_t* route_landed_host();
unsigned long long route_landed_kept_take();
const uint8_t* route_cheap_layer(int64_t layer, int64_t n_expert);  ///< the layer's device slice (nullptr when not allocated)
/// STRATA_LA_STANDIN_READ: the landed table (one byte per (layer, expert), host-mapped; 1 = a stand-in-rank read-ahead has landed in RAM).
/// route_landed_alloc sets the device address the router reads; route_landed_host is the host copy; route_landed_kept_take returns and zeroes
/// the stand-in picks the marks kept exact since the last take (the request's log line).
void route_landed_alloc(size_t n);
uint8_t* route_landed_host();
size_t route_landed_size();   ///< the landed table's size in bytes: n_layers * n_expert of the route config that allocated it (0 when not allocated)
unsigned long long route_landed_kept_take();
/// The wanted-expert counter: what the unmasked router picked, for the swap round (a router confined to resident experts
/// cannot tell the swap round which expert to bring in). Allocated once (outside graph capture), n_layers * n_expert floats.
void route_want_alloc(size_t n);
float* route_want_layer(int64_t layer, int64_t n_expert);   ///< nullptr when not allocated
bool route_want_active();                                   ///< the counts feed the swap round
/// Whether the counts feed the swap round (default).  false: they are counted only for route_want_record.
void route_want_swaps(bool on);
/// STRATA_PROFILE_RECORD=wanted: every drain also adds the counts to `dst` (at least the allocated size; nullptr: off).
void route_want_record(double* dst, size_t n);
/// Adds the counts since the last call to the host `usage` table (n_layers * n_expert; only when they feed the swap
/// round) and to the recording table, and clears them.
void route_want_drain(float* usage, size_t n);
/// STRATA_TRACE_ADAPT: cumulative counters of the decode rows' router picks (16 uint64): [0..9] picks of rank r that were not
/// resident, [10] router weight on them (x1e6), [11] rows, [12] rows with the top-1 not resident, [13] rows with a
/// non-resident pick among the top 5. Allocated outside graph capture; read on the host between windows.
/// STRATA_MTP_TALLY (measurement only): adds each token's top-k router weights into acc[rank * n_expert + expert] (11 * n_expert + 1
/// floats, zeroed by the caller; row 10: rank-2 picks within one logit of rank 1; the last float: tokens).  (n_expert, k) is the drafter's
/// own shape (native_router_topk_supported: 512 x 10, 256 x 8).  Capturable.
/// seq_*: nullptr, or the routed tokens in order (token j at [j*k .. j*k+k-1], ids by rank and their weights) up to seq_cap tokens.
void native_route_tally(const float* logits, const int32_t* ids, const float* weights, int n_tok, int n_expert, int k, float* acc, void* stream,
                        int32_t* seq_ids = nullptr, float* seq_w = nullptr, unsigned int* seq_n = nullptr, unsigned int seq_cap = 0);
/// STRATA_MTP_SLOTS (opt-in, the drafter): ids [n_tok][k] hold expert ids (the router's picks by rank); d_slot[e] is expert e's slot or
/// -1, for e in [0, n_expert).  (n_expert, k) is the drafter's own shape (native_router_topk_supported: 512 x 10, 256 x 8).
/// One warp per token: a resident pick becomes its slot (ref[slot] = 1, a hit); a miss becomes the slot of the resident expert with the
/// highest logit that is not one of the token's k picks nor an earlier stand-in of the token (ties: lower id), and a rank 0-1 miss is
/// also appended to `want` (want_n counts every one, want_cap entries are kept).  stats: [r] picks of rank r, [10 + r] hits of rank r.
/// The ids are written as slots after all k ranks are decided.  Weights are not touched.  Capturable; CUDA.
void mtp_slot_remap(const float* logits, int32_t* ids, const int32_t* d_slot, int n_tok, int n_expert, int k, uint8_t* ref, int32_t* want,
                    unsigned int* want_n, unsigned int want_cap, unsigned long long* stats, void* stream);
/// STRATA_MTP_ZC (opt-in, with STRATA_MTP_SLOTS): one thread per (token, rank).  ids [n_tok][k] are NOT changed: a resident pick
/// marks its slot (ref[slot] = 1, a hit); a miss is counted, and a rank 0-1 miss is appended to `want` (want_n counts every one).
/// stats as mtp_slot_remap; (n_expert, k) as mtp_slot_remap.  Capturable; CUDA.
void mtp_zc_mark(const int32_t* ids, const int32_t* d_slot, int n_tok, int n_expert, int k, uint8_t* ref, int32_t* want, unsigned int* want_n,
                 unsigned int want_cap, unsigned long long* stats, void* stream);
void route_detail_alloc();
/// The detail counters: [0..15] the rank and gap buckets below, [33 + r] the rank r weight sum (r < kRouteMaxK, so 33 + kRouteMaxK entries).
inline constexpr int kRouteDetailEntries = 33 + kRouteMaxK;
void route_detail_read(unsigned long long* out16);   // kRouteDetailEntries entries: [16..21] replaced-pick weight buckets (<1%,<2,<5,<10,<20,>=20), [22..26] substitute rank in the router ranking (<20,<40,<80,<160,>=160), [27..32] score gap (<0.5,<1,<2,<4,<8,>=8), [33..33+k-1] summed weight per rank x1e6 (k <= 16: up to [48])
// STRATA_ROUTE_WEIGHT_STATS (measurement, default off): the router's own weights per rank, before any stand-in moves a pick.
// The device buffer has 1 + k + k * kRouteWeightBins u64 entries: [0] token-layer rows counted, [1 + r] rank r's weight sum in fixed point
// (kRouteWeightFixed = 1.0), [1 + k + r * kRouteWeightBins + b] rank r's histogram over [0, 1].  Allocated once (before any capture) for the
// model's k; record launches one kernel on the stream (no node when off, nothing allocated); take copies and zeroes the buffer.
constexpr int kRouteWeightBins = 256;
constexpr double kRouteWeightFixed = 4294967296.0;
void route_weight_stats_alloc(int k);
size_t route_weight_stats_size();   // 0: not allocated
void route_weight_stats_record(const float* w, int n_tok, int k, void* stream);
bool route_weight_stats_take(unsigned long long* out, size_t n);
}
