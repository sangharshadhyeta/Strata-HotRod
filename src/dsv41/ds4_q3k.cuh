// Strata. src/dsv41/ds4_q3k.cuh - one value of a ggml Q3_K superblock (256 values, 110 bytes: hmask[32] the high bit of each value,
// qs[64] the low 2 bits, scales[12] sixteen 6-bit scales packed, d F16), as ggml's dequantize_row_q3_K computes it: d * (scale - 32),
// then times (q - (high bit set ? 0 : 4)), the two products in that order in F32 - the same bits (the Engram tables of the
// AtomicChat 1214 sets are Q3_K).  tests/dsv41/q3k_dump.cu + q3k_check.py compare it with llama.cpp's own gguf-py dequantiser.
#pragma once

#include <cuda_fp16.h>
#include <cstdint>

namespace strata::ds4 {

constexpr int kQ3kBytes = 110;

__device__ __forceinline__ float q3k_value(const uint8_t* __restrict__ b, int i) {
    const uint8_t* hm = b;            // [32]
    const uint8_t* qs = b + 32;       // [64]
    const uint8_t* sc = b + 96;       // [12]
    const float d = __half2float(__ushort_as_half((unsigned short) (b[108] | (b[109] << 8))));
    const int n = i >> 7, r = i & 127, j = r >> 5, t = r & 31, half = t >> 4, l = t & 15;   // (ggml's loops: half n, 32-value quarter j, 16-value half)
    const int is = 8 * n + 2 * j + half;                                                     // the value's scale (0..15)
    const int grp = is >> 2, bb = is & 3;
    const int low = (sc[(grp & 1) * 4 + bb] >> (4 * (grp >> 1))) & 0xF;                      // the scale's 4 low bits, ...
    const int hi = (sc[8 + bb] >> (2 * grp)) & 3;                                            // ... and its 2 high bits
    const int scale = (low | (hi << 4)) - 32;
    const int q = (int) ((qs[32 * n + half * 16 + l] >> (2 * j)) & 3) - ((hm[half * 16 + l] & (1 << (4 * n + j))) ? 0 : 4);
    return __fmul_rn(__fmul_rn(d, (float) scale), (float) q);
}

}  // namespace strata::ds4
