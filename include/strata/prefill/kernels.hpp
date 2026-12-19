// include/strata/prefill/kernels.hpp - plan v0.3 P5: the element-wise and stateful kernels of a prompt chunk.
//
// T tokens at a time, all row-major with the token as the slow index.  The arithmetic mirrors the per-token native
// kernels (the decode path), batched; where a step is a recurrence in time (the GDN conv and state, the PLE conv)
// the kernel walks the chunk's tokens in order inside one launch.
#pragma once

#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/loop_adapter.hpp"   // LoopPick (--loop-adapter loop types)

#include <cstdint>

namespace strata::prefill {

// ---- hyper-connection (n_embd 2560, hc 4, hc_lr 320)
/// xn[t, c*2560 + d] = R[t,c,d] * rsqrt(mean_d R[t,c,:]^2 + eps) * w_norm[c*2560 + d]; also its BF16 image.
/// `xn16_lo` (null: none) takes bf16(x - xn16): W.xn16 + W.xn16_lo is the product with ~16 mantissa bits of x.
void gr_norm(const float* R, const float* w_norm, float eps, float* xn, uint16_t* xn16, int64_t T, void* stream,
             uint16_t* xn16_lo = nullptr, bool f16img = false, int64_t n_e = 2560);   // n_e: residual width (2560 Qwen3.8, 2048 Qwen4)
/// F-1: gr_norm without its FP32 output: the row scales rs[t*4 + c] and the BF16 image; gr_mix_r then reads R.
void gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream,
                uint16_t* xn16_lo = nullptr, int64_t ldx = 0, bool f16img = false, int64_t n_e = 2560);   // ldx: xn16's token stride (0 = 10240)
/// gr_mix with xn recomputed from R, rs and w_norm exactly as gr_norm computes it (the same bits).
void gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16,
              int64_t T, void* stream, uint16_t* mixed_h = nullptr, uint16_t* mixed16_lo = nullptr, int64_t n_e = 2560);
/// STRATA_ROUTER_TRACE_MIXPART (measurement): the mixing half's share of gr_mix_r's row, bf16: mix16[t, d] = mean_c rs[t, c] w[c, d]
/// sigmoid(gated[t, c, d]) 2 sigmoid(inj[t, c] / hc) bo[t, d].  bo, inj: the mixing half's output and inject as its write read them.
void gr_mix_part(const float* bo, const float* inj, const float* rs, const float* w_norm, const float* gated, uint16_t* mix16,
                 int64_t T, void* stream, int64_t n_e);
/// STRATA_ROUTER_TRACE_ATTNW (measurement): w[t * M + m] = the head-mean attention probability of query row t over positions
/// pos_t - M + 1 + m (the window includes pos_t; zero-padded before position 0; zero where not selected), normalised over the
/// row's selected cells. Recomputed from q (T x n_head x head_dim, as the attention read it), the pools and the selection (ids T x cap,
/// steps). False (nothing launched) for a KV format or shape it does not recompute. Debug/measurement only; see attnw_tap_notes.md.
bool attn_window_record(const float* q, const strata::kernels::QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                        const strata::kernels::QsaShapes& s, int64_t M, float* w, int64_t T, void* stream);
/// F-2: gr_write, then gr_norm_rs of the next half (its norm weights) over the rows just written - the same bits as
/// the two calls, without reading R back.
/// S23 (opt-in STRATA_HC_UPMIX=1): the up projection (lo16 x w_up^T, BF16, FP32 accumulate) with gr_mix_r as its
/// epilogue - `gated` is never written.  gfx11 and CUDA sm_80+; false (nothing launched) elsewhere.
/// True when gr_upmix has a compiled instance for this residual width and hc_lr (Qwen3.8: 2560 / 320, Qwen4-35B-A3B: 2048 / 256).
bool gr_upmix_shape_supported(int64_t n_e, int64_t lr);
/// True when the chunked GDN recurrence (STRATA_GDN_CHUNKED) is compiled for these value heads and conv channels.
bool gdn_chunked_shape_supported(int64_t hv, int64_t conv_ch);
bool gr_upmix(const uint16_t* lo16, const uint16_t* w_up, const float* R, const float* rs, const float* w_norm,
              float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream, int64_t n_e, int64_t lr);
void gr_write_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next, float eps,
                      float* rs, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo = nullptr,
                      int64_t ldx = 0, bool f16img = false, int64_t n_e = 2560);
/// STRATA_PF_HC_FOLD / STRATA_PF_FUSED_COMBINE: one kernel per chunk, one block per token (gr_hc_tok_kernel). With Dm
/// (non-null) the MoE combine of the rows slot/moe_w (K per token, moe_combine's arguments) is formed in registers and
/// bo is not used; with w_inj (non-null, BF16, T x HC inject weights of the next half) the next half's inject projection
/// is written to inj_out (T x HC). The residual write and the row norms (rs, xn16) are gr_write_norm_rs's.
void gr_write_norm_rs_tok(float* R, const float* bo, const float* Dm, const int32_t* slot, const float* moe_w, int64_t K,
                          const float* shared, const float* sg, const float* inj, int64_t inj_ld,
                          const float* w_norm_next, float eps, float* rs, uint16_t* xn16, uint16_t* xn16_lo, int64_t ldx,
                          bool f16img, const uint16_t* w_inj, float* inj_out, int64_t T, void* stream, int64_t n_e);
/// The row norms of gr_norm_rs (R is not written) and, with w_inj/inj_out, the inject projection of the normed image
void gr_norm_rs_tok(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, uint16_t* xn16_lo,
                    int64_t ldx, bool f16img, const uint16_t* w_inj, float* inj_out, int64_t T, void* stream, int64_t n_e);
/// S23 (STRATA_CVEC_FUSE=1): gr_write, then the control vector (v_l = layer l's direction row, *s_l its scale,
/// *on the request flag, mode 0 project / 1 add; cvec_kernel's arithmetic), then gr_norm_rs with the next half's
/// norm - one pass over R, the same bits as the three kernels.
void gr_write_cvec_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* v_l,
                           const float* s_l, const int* on, int mode, const float* w_norm_next, float eps, float* rs,
                           uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo = nullptr, int64_t ldx = 0, bool f16img = false,
                           int64_t n_e = 2560);
/// lo16[t, k] = bf16(silu(lo[t, k] / hc))
void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream, uint16_t* lo16_lo = nullptr, int64_t lr = 320);
/// The BF16-weight GEMMs' activation image (gr_* kernels, to_bf16) in FP16 instead of BF16, on the current device.
void set_act_f16(bool on);
/// STRATA_F16_RANGE: count what the activation images convert to FP16 on this device (hf_sat): the largest |value| and
/// how many were beyond 65504 or NaN.  f16_range_read returns them (and resets when asked); false if the device
/// refused the copy.
void set_f16_range(bool on);
bool f16_range_read(float& max_abs, unsigned long long& over, bool reset);
/// mixed[t, d] = mean_c xn[t, c, d] * sigmoid(gated[t, c, d]); FP32, BF16 and FP16 (either image may be null).
void gr_mix(const float* xn, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream,
            uint16_t* mixed_h = nullptr, uint16_t* mixed16_lo = nullptr, int64_t n_e = 2560);
/// R[t, c, d] += bo[t, d] * 2 sigmoid(inj[t, c] / hc)   (inj has row stride inj_ld)
void gr_write(float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t T, void* stream, int64_t n_e = 2560);
/// R[t, c, :] = e[t, :] for all four streams (the embedding broadcast).
void gr_broadcast(const float* e, float* R, int64_t T, void* stream, int64_t n_e = 2560);

// ---- GDN (state 128, 16 k heads, 48 v heads, 10240 conv channels, 4 taps)
/// gate[t,h] = softplus(ab[t,h] + dt[h]) * ssm_a[h];  beta[t,h] = sigmoid(ab[t, 48 + h])  (ab: [T, 96])
void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream,
               int64_t hv = 48);   // hv: value heads (Qwen3.8 48, Qwen4 32)
/// The 4-tap causal conv + SiLU over the chunk (history [C][3] in, updated to the chunk's last three inputs), then
/// the L2 norm of the q and k heads of every token.  h: [T, C].
void gdn_conv(float* history, const float* qkv, const float* conv_w, float* h, int64_t T, float eps, void* stream,
              int64_t conv_ch = 10240);   // conv_ch: conv channels (Qwen3.8 10240, Qwen4 8192; a multiple of 128)
/// The recurrence over the chunk, state in registers; y16[t] = rmsnorm(o) * gamma * sigmoid(z) in FP16 (what the
/// out projection reads); y is FP32 scratch.
void gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, const float* z,
                    const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, void* stream,
                    int64_t ld16 = 0, int64_t hv = 48, int64_t conv_ch = 10240);   // ld16: y16's row stride (0 = hv * 128;
                    // S23 STRATA_PF_PAD pads it); hv, conv_ch: the value heads and conv channels of the model
/// The kernels behind gdn_recurrence, for the parity test: 0 = the column-split kernels + the norm kernel (or the
/// one-block-per-head kernel under STRATA_GDN_REC_HEADS), 1 = four lanes per column (no barrier per token) + the grid-stride norm, 2 = the
/// one-block-per-head kernel (its fused norm rounds differently).  0 and 1 give the same bits.  On HIP, 0 and 1 run the opt-in
/// chunked WMMA recurrence instead (gfx11, STRATA_GDN_CHUNKED=1, 64 tokens and more: other bits, see docs/AMD_HIP.md).
/// SYCL only: 6 = the Xe sub-group recurrence (16-lane sub-groups, one barrier per token) + the norm kernel, the same
/// bits as 0 on an Arc A770; gdn_recurrence takes it by default on Alchemist (STRATA_GDN_XE=0 off, =1 any Intel GPU).
void gdn_recurrence_variant(int variant, float* state, const float* h, const float* gate, const float* beta,
                            const float* z, const float* gamma, float eps, float* y, uint16_t* y16, int64_t T,
                            void* stream, int64_t ld16 = 0, int64_t hv = 48, int64_t conv_ch = 10240);

// ---- MoE
/// softmax over the experts, top-k (ties to the lower id), weights renormalised over the K picks (the native router).
/// k: experts a token (Qwen3.8 10; 1..32).
void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, void* stream, int64_t k = 10);
/// One stand-in rule's values for a visit: the floor `lo` and the last rank `hi`, the exact edge (`edge` >= 0: rank lo - 1 takes a stand-in
/// only within `edge`), and the budget bounds (0 = off, as STRATA_ROUTE_BUDGET / _TAIL).  A prompt chunk of a loop has two of these: the
/// visit's own rule, and the rule of the non-keeping twin's visit for the rows that keep no pass-1 record (see standin_route).
struct StandinRule {
    int lo;
    int hi;
    float edge;
    float budget;
    float budget_tail;
    float wmax;   // STRATA_ROUTE_WMAX (decode's rule): a pick whose router weight (before any swap) is >= wmax stays exact; 0 = off
};
/// STRATA_PREFILL_STANDIN: the decode stand-in rule (route_resident_k) on the K picks (the model's top-k) in place, ranks lo..hi of `rule`, `margin` logits (`rule.edge`
/// for the rank lo - 1 when >= 0).  `res` is the layer's residency row (slot or -1, the experts the GPU holds now); `pre` (T x K) receives the
/// router's own picks before any swap.  Tokens without a swap keep the router's weights.  `rule.budget` > 0 (STRATA_ROUTE_BUDGET): ranks below
/// lo are replaced only when w * gap <= budget (route_resident_k's rule), and the loop starts at rank 0.  `rule.budget_tail` > 0
/// (STRATA_ROUTE_BUDGET_TAIL): ranks at or above lo are replaced only when w * max(gap, 0) <= budget_tail, instead of the margin.
/// `lp` (nullable, --loop-adapter loop type 3): the layer's pass-1 record for these rows; a pick pass 1 substituted is served real, a pick
/// pass 1 served real takes a substitute when the rule has one.  nullptr or lp->on false: the rule as before.  A row whose record is absent
/// (its entry in lp->orig is -1: a token past the record the admission kept, prefill.cpp) takes `rule_norec` and `lp_norec` instead (the non-keeping
/// twin's visit); with lp null both rules are the same.
void standin_route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, const int32_t* res, float margin,
                   int32_t* pre, void* stream, const StandinRule& rule, const StandinRule& rule_norec,
                   const strata::kernels::LoopPick* lp = nullptr, const strata::kernels::LoopPick* lp_norec = nullptr,
                   int64_t k = 10);   // k: experts a token (ids and pre at stride k); a loop table needs k 10
/// STRATA_PREFILL_STANDIN_AGREE: after standin_route, the router's own pick goes back wherever it was replaced away from a non-resident expert some token still dispatches (that expert is read
/// anyway: the replacement saved nothing), and the token's weights are the softmax of its chosen logits again.  `needed` is n_expert int32 of scratch.
void standin_agree(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, const int32_t* res, const int32_t* pre, int32_t* needed, void* stream,
                    int64_t k = 10);
/// STRATA_PREFILL_STANDIN_ONLY (after standin_route, no agree): every pick still off the card (res < 0) takes `fallback`, a resident expert
/// of the layer, keeping its weight.  The ids of T rows at stride k.  fallback < 0 (no resident expert): nothing changes.
void standin_only(int32_t* ids, const int32_t* res, int64_t T, int32_t fallback, void* stream, int64_t k = 10);
/// Expert blob (Strata pack layout, Q2_0) -> BF16 matrices: gate/up interleaved [1280, 2560], down [2560, 640].  Qwen3.8 dims only
/// (n_e 2560, n_ff 640): other values refuse.
void blob_dequant(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream, int64_t n_e = 2560, int64_t n_ff = 640);
/// h16[n, r] = fp16(silu(gu[n, 2r]) * gu[n, 2r + 1])   (the interleaved expert gate/up; ff = the expert FFN width, gu rows 2 * ff)
void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream, int64_t ff = 640);
/// h16[n, r] = fp16(silu(g[n, r]) * u[n, r])   (the shared expert, gate and up separate, width ff)
void swiglu_pair(const float* g, const float* u, uint16_t* h16, int64_t n, void* stream, int64_t ff = 640);
/// dst[i] = src[i] for n int32s, as a kernel: either side may be mapped host memory, and the copy never waits
/// behind the copy engine's queue (the prompt path's grouping tables, while the expert stream fills it).
void copy_i32(int32_t* dst, const int32_t* src, int64_t n, void* stream);
/// dst[0, n) = src[0, n) in 16-byte loads (both 16-byte aligned; src may be mapped host memory: read over PCIe by
/// the kernel, not queued on a copy engine).
void copy_f32_wide(float* dst, const float* src, int64_t n, void* stream);
/// Gather rows: dst16[i, :] = x16[src[i], :] (n rows of `width` BF16).
void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream);
/// bo[t, :] = shared[t, :] * sigmoid(sg[t]) + sum_k w[t, k] * D[slot[t, k], :]
/// k: the experts a token takes (slot and w at stride k; Qwen3.8 10, Qwen4 8); n_e: the residual width (rows of D, bo, shared).
void moe_combine(const float* D, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo,
                 int64_t T, void* stream, const float* row_sd = nullptr, int64_t k = 10, int64_t n_e = 2560);
/// --peer-device's prompt share as sums: bo[t, :] = (sum over the k with slot[t, k] < rows_local of w[t, k] *
/// D[slot[t, k], :], in k order) + peer[t, :] + shared[t, :] * sigmoid(sg[t]).  `peer` (the peer's per-token sums)
/// may be mapped host memory.  k, n_e as moe_combine.
void moe_combine_peer(const float* D, const int32_t* slot, const float* w, const float* shared, const float* sg,
                      const float* peer, int64_t rows_local, float* bo, int64_t T, void* stream, int64_t k = 10,
                      int64_t n_e = 2560);
/// sum[t, :] += wk[p] * rows[r, :] with p = pair[r], t = p / k (the routed pair's token), for n rows of ONE expert
/// (no token twice: launches in a fixed expert order make the sums repeatable).  After eddoursul/Strata's
/// moe_scatter_add (f8de703).  k: the experts a token takes (pair = t * k + rank); n_e: the residual width.
void peer_scatter_add(float* sum, const float* rows, const float* wk, const int32_t* pair, int64_t n, void* stream,
                      int64_t k = 10, int64_t n_e = 2560);
/// The same for a group of experts in one launch (a token may recur): token tok[b] adds its rows list[start[b] ..
/// start[b + 1]) in that order (the experts' order), row r at rows[r - r0]: bitwise the per-expert launches'.
/// eddoursul/Strata's moe_gather_add, with the weight looked up through the row's pair.  n_e: the residual width.
void peer_gather_add(float* sum, const float* rows, int64_t r0, const float* wk, const int32_t* pair, const int32_t* tok,
                     const int32_t* start, const int32_t* list, int64_t n_tok, void* stream, int64_t n_e = 2560);
/// moe_combine_peer with the peer's sums in FP16 (`peer16`, may be mapped host memory)
void moe_combine_peer16(const float* D, const int32_t* slot, const float* w, const float* shared, const float* sg,
                        const uint16_t* peer16, int64_t rows_local, float* bo, int64_t T, void* stream, int64_t k = 10,
                        int64_t n_e = 2560);
/// y = FP16 bits of x, saturated at +-65504 (the peer's sums on their way back; eddoursul/Strata 2acfac4)
void sums_to_f16(const float* x, uint16_t* y, int64_t n, void* stream);
/// dst[0, n) = FP32 of the FP16 src[0, n) (n a multiple of 8, 16-byte aligned; src may be mapped host memory)
void f16_to_f32_wide(float* dst, const uint16_t* src, int64_t n, void* stream);

// ---- QSA helpers
/// In place: x[r, :] = x[r, :] * rsqrt(mean x^2 + eps) * w  over rows of `cols` (row stride `ld`).
void rms_rows(float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps, void* stream);
/// NEOX rotary on the first 64 dims of each head: x [T, heads, dim] at positions pos0 + t.  The rope
/// scaling (rope_scaling.hpp) rides in as the process config - none is today's arithmetic exactly.
void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
          const strata::kernels::RopeScaling& scaling, void* stream);
/// STRATA_PF_QSA_FUSE_NR (prefill): rms_rows + rope in one pass, the same bits as the two: out[t * out_ts + h * dim + d] =
/// rope(rms(in[t * in_ts + h * in_hs + :]) * w), 64 <= dim <= 256, rotating the first 64 dims at pos0 + t. in and out may be one buffer.
void rms_rope_rows(const float* in, int64_t in_ts, int64_t in_hs, float* out, int64_t out_ts, const float* w, int64_t T,
                   int64_t heads, int64_t dim, float eps, int64_t pos0, const strata::kernels::RopeScaling& scaling,
                   void* stream);
/// q_full [T, n_head, 2 * head_dim] (q | gate per head) -> q [T, n_head, head_dim]  (Qwen3.8: 24, 256)
void split_q(const float* q_full, float* q, int64_t T, void* stream, int64_t n_head = 24, int64_t head_dim = 256);
/// attn[t, h, d] *= sigmoid(q_full[t, h, 256 + d]) -> out16 (fp16 bits: the o-projection is quantized)
void gate_attn(const float* attn, const float* q_full, uint16_t* out16, int64_t T, void* stream, int64_t ld16 = 0,
               int64_t n_head = 24, int64_t head_dim = 256);

/// K and V of T consecutive cells (positions pos0..pos0+T-1; K normed and rotated) into the paged pools: FP16
/// (`k_pool`/`v_pool`) or INT8 codes + FP16 scale per 64 (`k_q`...), the decode append's arithmetic.
/// K, V: [T, 2, 256].
void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size,
               uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
               void* stream, const strata::kernels::KvHostPools* host = nullptr,
               const strata::kernels::KvHostPools* stage = nullptr);

/// fp32 -> fp16 bits and fp32 -> bf16, n elements (the two activation images of the prompt GEMMs).
void to_f16(const float* x, uint16_t* y, int64_t n, void* stream);
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream, uint16_t* ylo = nullptr);
/// y = fp32(fp16(x)): what an FP16 store of x would read back (the FP16 indexer-key experiment)
void round_f16(const float* x, float* y, int64_t n, void* stream);
/// Expert blob -> FP16 (Q2_0 values are exact in FP16).
void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream, int64_t n_e = 2560,
                      int64_t n_ff = 640);

/// STRATA_LOOP_SKIP / STRATA_LOOP_MORE on the prompt read: out[r] = sqrt(sum_d (x[r,d] - y[r,d])^2 / sum_d x[r,d]^2) for each of `rows` rows of
/// `dim` floats (the decode measure's relative change, one value per row; NaN for a row whose x has no energy).
void rows_rel_change(const float* x, const float* y, int64_t dim, int64_t rows, float* out, void* stream);

}  // namespace strata::prefill
