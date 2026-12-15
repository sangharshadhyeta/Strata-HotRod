// include/strata/kernels/bf16_gemv.hpp - the GEMV for a BF16 weight, P2.S5.
//
// WHY THIS EXISTS WHEN `s_gemv` ALREADY DOES.  `s_gemv` decodes the S-family canonical forms (S2/S4/S8) from
// `codes` + `scales`, and a BF16 weight is not one of them - it has no codes and no scales, it is a plain
// 16-bit matrix.  Six tensors per layer are in that state:
//
//     ssm_alpha.weight, ssm_beta.weight                 GDN,  [n_embd, 48]
//     indexer.q_proj.weight, indexer.k_proj.weight      QSA,  [n_embd, 512] and [n_embd, 128]
//     ple_value.weight                                  layer 1, [n_embd, n_embd]
//     ffn_gate_inp.weight                               handled inside `router_top10`
//
// The original entry points take BF16 activation bits for the historical CPU-derived contract. The explicit
// FP32 entry point below follows the pinned CUDA single-token MMVF contract. See docs/activation-contract.md
// for why activation precision depends on backend and batch geometry rather than weight type alone.
#pragma once

#include <cstdint>

namespace strata::kernels {

/// `y[o] = sum_i f32(x[i]) * f32(w[o*n_in + i])`, with both sides bf16-valued so every product is exact in
/// f32 and only the summation order differs.
///
/// THE WEIGHT LAYOUT IS THE MANIFEST'S: shape [n_in, n_out] with ne0 = n_in CONTIGUOUS, so row `o` is a
/// contiguous run of `n_in` bf16 values.  That is the same convention `s_gemv` uses, and it is what
/// `strata::core::WeightRef::ne0/ne1` already report.
void bf16_gemv(const uint16_t* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, void* stream);

/// The row-split variant, for the same reason `s_gemv_split` exists: with one thread per output row the
/// parallelism IS the output width, and `ssm_alpha` has 48 of them over 48 SMs.  One warp per row, lanes
/// striding the reduction axis - which is also what makes the access pattern coalesced in this layout.
///
/// NOT bit-identical to `bf16_gemv`: the partial sums are added in a different order.  Both are kept and both
/// are tested, because the naive one is the reference the split one is checked against.
void bf16_gemv_split(const uint16_t* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out,
                     int threads_per_row, void* stream);

/// Single-token, contiguous 2D BF16-weight/F32-activation MMVF from the pinned llama.cpp CUDA path.
/// Preserves pair accumulation, adaptive block size and warp-XOR reduction order. This is a separate
/// opt-in entry point; the legacy BF16-activation kernels above retain their behavior.
/// `w[o*n_in+i]` is BF16 bits; x/y are F32. n_in must be positive and even, n_out positive, both <= INT_MAX.
/// x must be 8-byte aligned, w 4-byte aligned, and y 4-byte aligned. Throws on invalid geometry/pointers.
/// The device buffers must not overlap; allocation bounds remain the caller's responsibility.
/// No allocations or synchronization, including when stream is null (the CUDA default stream).
void bf16_gemv_fp32_mmvf(const float* x, const uint16_t* w, float* y,
                         int64_t n_in, int64_t n_out, void* stream);
/// `ncols` columns at once: x is [ncols][n_in], y is [ncols][n_out]; each column bitwise equal to a
/// `bf16_gemv_fp32_mmvf` call on it.
void bf16_gemv_fp32_mmvf_cols(const float* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, int ncols,
                              void* stream);
/// bf16_gemv_fp32_mmvf for n_tok (1..8) activation rows x[t * ldx], outputs y[t * ldy + j]; one launch,
/// the weight read once, every output bit-identical to its own single-row call.
void bf16_gemv_fp32_mmvf_multi(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                               int64_t n_in, int64_t n_out, int n_tok, void* stream);
/// S26 STRATA_LFUSE: bf16_gemv_fp32_mmvf_multi(x, ldx, w, y, ldy, n_in, n_out, n_tok) plus the 1-row
/// bf16_gemv_fp32_mmvf_multi(x, ldx, w_aux, y_aux, ldy_aux, n_in, 1, n_tok) in ONE launch, every output bitwise the
/// two calls'. Returns false (nothing launched) unless the rows path applies (STRATA_MMVF_ROWS=1, n_out >= 64, 2-8 rows).
bool bf16_gemv_fp32_mmvf_multi_aux(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                                   int64_t n_in, int64_t n_out, int n_tok, const uint16_t* w_aux, float* y_aux,
                                   int64_t ldy_aux, void* stream);
/// SPEC-router-fuse step 1: up to three projections of the same n_tok rows in ONE launch. Dist d (bit d of `live`) computes
/// y[d * ldy_d + t * ldy + j] = w[d] . x_t for j < n_out, every output bitwise the bf16_gemv_fp32_mmvf_multi call's (one block per
/// output row, the same reduction order). Returns false with nothing launched when the single calls would not be this kernel
/// (STRATA_MMVF_ROWS=1, n_tok outside 1..8, bad shapes); the caller then makes the single calls.
bool bf16_gemv_fp32_mmvf_multi3(const float* x, int64_t ldx, const uint16_t* const w[3], uint32_t live, float* y, int64_t ldy,
                                int64_t ldy_d, int64_t n_in, int64_t n_out, int n_tok, void* stream);
/// STRATA_LA_NEED: the same, with the dists this launch computes read from a device word at run time (live_dev, ANDed with `live`;
/// nullptr: `live` alone).  A graph captured with it runs whichever dists the word holds at each launch.
bool bf16_gemv_fp32_mmvf_multi3_need(const float* x, int64_t ldx, const uint16_t* const w[3], uint32_t live, const uint32_t* live_dev,
                                     float* y, int64_t ldy, int64_t ldy_d, int64_t n_in, int64_t n_out, int n_tok, void* stream);
/// STRATA_LA_GEMV_Q8 (opt-in): the 8-bit router copy.  router_q8_quantize makes one layer's copy from a bf16 router [n_out x n_in]: int8
/// rows q and one fp32 scale per row (scale = max|w| / 127; q = round(w / scale)).  n_in must be a multiple of 4; false: nothing launched.
bool router_q8_quantize(const uint16_t* w, int8_t* q, float* scale, int64_t n_in, int64_t n_out, void* stream);
/// The multi3 GEMV of the same outputs (y[d][t][row] = scale_d[row] * sum_i q_d[row][i] * x[t][i]) with the int8 rows of up to three dists;
/// the arguments, the live masks and the result layout are bf16_gemv_fp32_mmvf_multi3_need's.  n_in must be a multiple of 4.
bool bf16_gemv_fp32_mmvf_multi3_q8_need(const float* x, int64_t ldx, const int8_t* const wq[3], const float* const ws[3], uint32_t live,
                                        const uint32_t* live_dev, float* y, int64_t ldy, int64_t ldy_d, int64_t n_in, int64_t n_out,
                                        int n_tok, void* stream);

}  // namespace strata::kernels
