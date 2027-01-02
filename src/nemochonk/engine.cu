// src/nemochonk/engine.cu - the NemoChonk Nano engine path of `strata`.
//
// Dense weights (every projection, the shared experts, the head: ~2.5 GiB for the IQ3_S build) stay on the
// GPU; the routed experts stay in the mapped GGUF and are computed by the CPU pool with HotRod's AVX2
// i-quant rows, overlapped with the shared expert on the GPU.  Arithmetic follows llama.cpp's
// src/models/nemochonk.cpp (b13804) and the reference decoder in native.cpp, which this file replaces for
// the `--native` / `--serve` path (`strata nemo` still runs the reference).
#include "strata/nemochonk/engine.hpp"

#include "strata/artifact/dequant.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_choose.hpp"
#include "strata/core/online_tuner.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/kernels/native_router.hpp"
#include <sys/mman.h>
#include <sstream>
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/model_family.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/q8_1_store.cuh"
#include "strata/kernels/sampler.hpp"
#include "strata/nemochonk/experts_cpu.hpp"
#include "strata/prefill/moe_mmq.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <map>
#include <tuple>
#include <set>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace K = strata::kernels;
namespace KC = strata::kernels::cpu;
namespace MMQ = strata::prefill::mmq;
using strata::nemochonk::CpuExperts;
using strata::nemochonk::run_cpu_experts;

namespace {

constexpr int H = 3072;        // n_embd
constexpr int LAT = 768;       // moe_latent_size
constexpr int NE = 512;        // expert_count
constexpr int TOPK = 10;       // expert_used_count
constexpr int VOCAB = 262144;
constexpr int NL = 40;         // block_count
constexpr int FF = 4096;       // expert feed-forward width
constexpr int FFD = 12288;     // dense FFN width (blocks 0, 1, 38, 39)
constexpr int GDP_G = 24;      // ssm.group_count
constexpr int GDP_D = 128;     // ssm.state_size
constexpr int GDP_V = 64;      // ssm.inner_size / group_count
constexpr int GDP_R = 3;       // Householder updates
constexpr int GDP_CH = GDP_G * (GDP_D + GDP_R * (GDP_D + GDP_V));
constexpr int DSA_HEAD = 16;
constexpr int DSA_HD = 256;
constexpr int IDX_H = 4;
constexpr int IDX_D = 128;
constexpr int IDX_TOPK = 2048;
constexpr int DSA_TILE = 256;
constexpr int DSA_TILES = IDX_TOPK / DSA_TILE;
constexpr int TDEFAULT = 32;   // legacy MMQ microbatch and diagnostic size
constexpr int TAUTO = 64;      // exact register GDP + fused Q8 prompt path
constexpr int TMAX = 128;      // explicit larger MMVQ batches; projection launches still take <=8 rows
constexpr int TLEGACY = 8;
enum class GdpPrefill { Legacy, Tiled, Register };
const char* gdp_name(GdpPrefill mode) {
    switch (mode) {
        case GdpPrefill::Tiled: return "tiled";
        case GdpPrefill::Register: return "register";
        default: return "legacy";
    }
}

// One prompt policy for native Nemo; MMVQ and MMQ are the shared HotRod kernels.
// Keep the verified exact microbatch path by default. The selective tensor-core
// policies are diagnostic/opt-in until end-to-end quality has been established.
enum class PrefillKernel { MMVQ, MMQ, Dense, Expert, IQDense, FFN, SameQ8 };
const char* prefill_name(PrefillKernel k) {
    switch (k) {
        case PrefillKernel::MMVQ: return "mmvq";
        case PrefillKernel::MMQ: return "mmq";
        case PrefillKernel::Dense: return "mmq-dense";
        case PrefillKernel::Expert: return "mmq-expert";
        case PrefillKernel::IQDense: return "mmq-iq";
        case PrefillKernel::FFN: return "mmq-ffn";
        case PrefillKernel::SameQ8: return "mmq-q8";
    }
    return "mmvq";
}
PrefillKernel parse_prefill_kernel(const std::string& name) {
    for (auto k : {PrefillKernel::MMVQ, PrefillKernel::MMQ, PrefillKernel::Dense,
                   PrefillKernel::Expert, PrefillKernel::IQDense, PrefillKernel::FFN, PrefillKernel::SameQ8})
        if (name == prefill_name(k)) return k;
    throw std::runtime_error("--prefill-kernel must be mmvq, mmq, mmq-dense, mmq-expert, mmq-iq, mmq-ffn or mmq-q8");
}
bool expert_mmq(PrefillKernel k) { return k == PrefillKernel::MMQ || k == PrefillKernel::Expert || k == PrefillKernel::SameQ8; }
bool iq_mmq_type(int type) {
    // GGML Q8_0 and tested IQ formats; K-quants have a different activation
    // layout and showed ~40x larger isolated-product error on IQ3_S Nano.
    switch (type) {
        case 8: case 16: case 17: case 18: case 20: case 21: case 22: case 23: return true;
        default: return false;
    }
}
bool dense_mmq(PrefillKernel k, int type, bool ffn) {
    return k == PrefillKernel::MMQ || k == PrefillKernel::Dense ||
           ((k == PrefillKernel::IQDense || k == PrefillKernel::SameQ8) && iq_mmq_type(type)) ||
           (k == PrefillKernel::FFN && ffn && iq_mmq_type(type));
}
constexpr int EOS = 2;         // </s>
constexpr int kHistMax = 512;
constexpr int kFullSampleBlocks = 256;
constexpr size_t kQ8Bytes = 256 * 1024;

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "nemochonk: CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
#define CK(x) ck((x), #x)

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    const uint32_t exponent = (h >> 10) & 0x1f;
    const uint32_t mantissa = h & 0x3ff;
    uint32_t u;
    if (exponent == 0) {
        if (mantissa == 0) {
            u = sign;
        } else {
            uint32_t m = mantissa, shift = 0;
            while ((m & 0x400) == 0) {
                m <<= 1;
                ++shift;
            }
            u = sign | ((uint32_t)(127 - 14 - shift) << 23) | ((m & 0x3ff) << 13);
        }
    } else if (exponent == 0x1f) {
        u = sign | 0x7f800000u | (mantissa << 13);
    } else {
        u = sign | ((exponent + (127 - 15)) << 23) | (mantissa << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::vector<int32_t> parse_ids(const char* s) {
    std::vector<int32_t> v;
    while (*s) {
        while (*s == ',' || *s == ' ') ++s;
        if (!*s) break;
        char* e = nullptr;
        const long x = std::strtol(s, &e, 10);
        if (e == s) break;
        v.push_back((int32_t)x);
        s = e;
    }
    return v;
}

// ------------------------------------------------------------------------------------------------ device kernels

__device__ __forceinline__ float block_sum(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if ((int)threadIdx.x < off) sh[threadIdx.x] += sh[threadIdx.x + off];
        __syncthreads();
    }
    return sh[0];
}

// Nemo's usual card settings require sampling from the entire vocabulary, not
// the common 64-candidate fast sampler. Gumbel-max is categorical sampling
// without sorting or copying logits to the host. The token-keyed counter also
// gives a stable seed independently of launch configuration.
__host__ __device__ inline uint64_t sample_hash(uint64_t seed, uint64_t step, uint64_t tok) {
    uint64_t x = seed ^ (step * 0x9e3779b97f4a7c15ULL) ^ (tok * 0xd6e8feb86659fd93ULL);
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
__host__ __device__ inline float sample_uniform(uint64_t seed, uint64_t step, int tok) {
    return ((float)(sample_hash(seed, step, (uint64_t)tok) >> 41) + 0.5f) * (1.f / 8388608.f);
}
__global__ void k_full_max(const float* logits, float* maxima) {
    __shared__ float sh[256];
    float v = -INFINITY;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < VOCAB; i += gridDim.x * blockDim.x)
        if (isfinite(logits[i])) v = fmaxf(v, logits[i]);
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int off = 128; off; off >>= 1) {
        if (threadIdx.x < off) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + off]);
        __syncthreads();
    }
    if (threadIdx.x == 0) maxima[blockIdx.x] = sh[0];
}
__device__ inline bool sample_better(float a, int ia, float b, int ib) {
    return ia >= 0 && (ib < 0 || a > b || (a == b && ia < ib));
}
__global__ void k_full_sample(const float* logits, const float* maxima, float* scores, int32_t* ids,
                              float temperature, float min_p, uint64_t seed, uint64_t step) {
    __shared__ float sh[256];
    __shared__ int si[256];
    const int lane = threadIdx.x;
    sh[lane] = maxima[lane];
    __syncthreads();
    for (int off = 128; off; off >>= 1) {
        if (lane < off) sh[lane] = fmaxf(sh[lane], sh[lane + off]);
        __syncthreads();
    }
    const float mx = sh[0];
    const float threshold = min_p > 0.f ? mx + logf(min_p) : -INFINITY;
    float best = -INFINITY;
    int id = -1;
    for (int i = blockIdx.x * blockDim.x + lane; i < VOCAB; i += gridDim.x * blockDim.x) {
        const float x = logits[i];
        if (!isfinite(x) || x < threshold) continue;
        const float u = sample_uniform(seed, step, i);
        const float v = (x - mx) / temperature - logf(-logf(u));
        if (sample_better(v, i, best, id)) { best = v; id = i; }
    }
    __syncthreads(); // all lanes have read the global maximum from sh[0]
    sh[lane] = best; si[lane] = id;
    __syncthreads();
    for (int off = 128; off; off >>= 1) {
        if (lane < off && sample_better(sh[lane + off], si[lane + off], sh[lane], si[lane])) {
            sh[lane] = sh[lane + off]; si[lane] = si[lane + off];
        }
        __syncthreads();
    }
    if (lane == 0) { scores[blockIdx.x] = sh[0]; ids[blockIdx.x] = si[0]; }
}
__global__ void k_full_pick(const float* scores, const int32_t* ids, int32_t* out) {
    __shared__ float sh[256];
    __shared__ int si[256];
    const int i = threadIdx.x;
    sh[i] = scores[i]; si[i] = ids[i];
    __syncthreads();
    for (int off = 128; off; off >>= 1) {
        if (i < off && sample_better(sh[i + off], si[i + off], sh[i], si[i])) {
            sh[i] = sh[i + off]; si[i] = si[i + off];
        }
        __syncthreads();
    }
    if (i == 0) out[0] = si[0];
}

// One block per token row: x = sum_i r[i] * streams[i]; RMSNorm with w.
__global__ void k_hc_read(const float* streams, const float* r, const float* w, float* out, int n, float eps) {
    __shared__ float sh[256];
    const int t = blockIdx.x;
    const float* s = streams + (size_t)t * 3 * n;
    float* o = out + (size_t)t * n;
    float sum = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = r[0] * s[i] + r[1] * s[n + i] + r[2] * s[2 * n + i];
        o[i] = v;
        sum += v * v;
    }
    sum = block_sum(sum, sh);
    const float scale = rsqrtf(sum / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) o[i] = o[i] * scale * w[i];
}

// One block per token row: x = sum_i r[i] * streams[i]; RMSNorm with w; the q8_1 blocks of the normalized row
// (the same blocks as K::quantize_q8_1_rows on the output, bit for bit): one launch instead of hc_read + quant.
__global__ void k_hc_read_q8(const float* streams, const float* r, const float* w, float* out,
                             K::Q8_1Block* q8, int n, float eps) {
    __shared__ float sh[256];
    const int t = blockIdx.x;
    const float* s = streams + (size_t)t * 3 * n;
    float* o = out + (size_t)t * n;
    K::Q8_1Block* qo = q8 + (size_t)t * (n / 32);
    float sum = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = r[0] * s[i] + r[1] * s[n + i] + r[2] * s[2 * n + i];
        o[i] = v;
        sum += v * v;
    }
    sum = block_sum(sum, sh);
    const float scale = rsqrtf(sum / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = o[i] * scale * w[i];
        o[i] = v;
        K::q8_1_store_warp(v, qo, i);
    }
}

// One block per token row: streams'[i] = sum_j mix[i*3+j] * streams[j] + w[i] * u.
__global__ void k_hc_write(float* streams, const float* mix, const float* w, const float* u, int n) {
    const int t = blockIdx.x;
    float* s = streams + (size_t)t * 3 * n;
    const float* ut = u + (size_t)t * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float s0 = s[i], s1 = s[n + i], s2 = s[2 * n + i];
        const float ui = ut[i];
        s[i] = mix[0] * s0 + mix[1] * s1 + mix[2] * s2 + w[0] * ui;
        s[n + i] = mix[3] * s0 + mix[4] * s1 + mix[5] * s2 + w[1] * ui;
        s[2 * n + i] = mix[6] * s0 + mix[7] * s1 + mix[8] * s2 + w[2] * ui;
    }
}

// u += u2 and the hyper-connection write in one launch (the MoE tail): streams'[i] = mix * streams + w * (u+u2).
__global__ void k_add_hc_write(float* streams, const float* mix, const float* w, const float* u, const float* u2,
                               int n) {
    const int t = blockIdx.x;
    float* s = streams + (size_t)t * 3 * n;
    const float* ut = u + (size_t)t * n;
    const float* u2t = u2 + (size_t)t * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float ui = ut[i] + u2t[i];
        const float s0 = s[i], s1 = s[n + i], s2 = s[2 * n + i];
        s[i] = mix[0] * s0 + mix[1] * s1 + mix[2] * s2 + w[0] * ui;
        s[n + i] = mix[3] * s0 + mix[4] * s1 + mix[5] * s2 + w[1] * ui;
        s[2 * n + i] = mix[6] * s0 + mix[7] * s1 + mix[8] * s2 + w[2] * ui;
    }
}

// F32 weights: y[c][r] = W[r] . x[c], one block per output row (float4 loads when n_in is a multiple of 4:
// gate_inp is 6.3 MB of F32 and is read with 4x fewer load instructions).
__global__ void k_f32mm(const float* w, const float* x, float* y, int n_in, int n_out, int ncols) {
    __shared__ float sh[8][256];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const float* wr = w + (size_t)r * n_in;
    if ((n_in & 3) == 0) {
        const int n4 = n_in >> 2;
        const float4* wr4 = reinterpret_cast<const float4*>(wr);
        for (int i = tid; i < n4; i += blockDim.x) {
            const float4 wv = wr4[i];
            for (int c = 0; c < ncols; ++c) {
                const float4 xv = reinterpret_cast<const float4*>(x + (size_t)c * n_in)[i];
                acc[c] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
    } else {
        for (int i = tid; i < n_in; i += blockDim.x) {
            const float wv = wr[i];
            for (int c = 0; c < ncols; ++c) acc[c] += wv * x[(size_t)c * n_in + i];
        }
    }
    for (int c = 0; c < ncols; ++c) sh[c][tid] = acc[c];
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off)
            for (int c = 0; c < ncols; ++c) sh[c][tid] += sh[c][tid + off];
        __syncthreads();
    }
    if (tid == 0)
        for (int c = 0; c < ncols; ++c) y[(size_t)c * n_out + r] = sh[c][0];
}

// Same FP32 product and reduction tree; reuse weights across up to 16 rows.
template<int NC>
__global__ void k_f32mm_wide(const float* w, const float* x, float* y, int n_in, int n_out, int ncols) {
    __shared__ float sh[NC][256];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    float acc[NC] = {};
    const float* wr = w + (size_t)r * n_in;
    if ((n_in & 3) == 0) {
        const int n4 = n_in >> 2;
        const float4* wr4 = reinterpret_cast<const float4*>(wr);
        for (int i = tid; i < n4; i += blockDim.x) {
            const float4 wv = wr4[i];
            #pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c >= ncols) continue;
                const float4 xv = reinterpret_cast<const float4*>(x + (size_t)c * n_in)[i];
                acc[c] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
    } else {
        for (int i = tid; i < n_in; i += blockDim.x) {
            const float wv = wr[i];
            #pragma unroll
            for (int c = 0; c < NC; ++c) if (c < ncols) acc[c] += wv * x[(size_t)c * n_in + i];
        }
    }
    #pragma unroll
    for (int c = 0; c < NC; ++c) sh[c][tid] = acc[c];
    __syncthreads();
    for (int off = 128; off >= 32; off >>= 1) {
        if (tid < off) {
            #pragma unroll
            for (int c = 0; c < NC; ++c) sh[c][tid] += sh[c][tid + off];
        }
        __syncthreads();
    }
    if (tid < 32) {
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            float v = sh[c][tid];
            for (int off = 16; off > 0; off >>= 1)
                v += __shfl_down_sync(0xffffffffu, v, off);
            if (tid == 0 && c < ncols) y[(size_t)c * n_out + r] = v;
        }
    }
}

// relu(16 * tanh(x / 16))^2 then the q8_1 quantization of the same values: K::relu2_q8_1_rows (iq_kernels.cu).

__global__ void k_add(float* a, const float* b, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

// out[j] = sum_k wts[k] * parts[k][j] (the routed experts' weighted sum for one token row).
__global__ void k_moe_combine(const float* parts, const float* wts, float* out, int topk, int lat) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= lat) return;
    float s = 0.f;
    for (int k = 0; k < topk; ++k) s += wts[k] * parts[(size_t)k * lat + j];
    out[j] = s;
}

// The same combine for T prompt rows (blockIdx.y = token): parts[(t*topk + k)][lat], wts[t*topk + k].
__global__ void k_moe_combine_t(const float* parts, const float* wts, float* out, int topk, int lat) {
    const int t = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= lat) return;
    float s = 0.f;
    for (int k = 0; k < topk; ++k)
        s += wts[(size_t)t * topk + k] * parts[((size_t)t * topk + k) * lat + j];
    out[(size_t)t * lat + j] = s;
}

// Match prompt rms_norm_weighted_kernel's warp reduction and multiplication
// order (not the decode's 256-lane RMS). Fuse the three prompt launches.
__global__ void k_moe_prompt_norm_q8(const float* parts, const float* wts,
                                      const float* norm, float* out, K::Q8_1Block* q8,
                                      float eps, int T) {
    const int t = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (t >= T) return;
    float vals[LAT/32];
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < LAT/32; ++j) {
        const int i = lane + j * 32;
        float z = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k)
            z += wts[(size_t)t * TOPK + k] * parts[((size_t)t * TOPK + k) * LAT + i];
        vals[j] = z;
        acc += z * z;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    const float inv = __shfl_sync(0xffffffffu, lane == 0 ? rsqrtf(acc / (float)LAT + eps) : 0.f, 0);
#pragma unroll
    for (int j = 0; j < LAT/32; ++j) {
        const int i = lane + j * 32;
        const float v = (vals[j] * norm[i]) * inv;
        out[(size_t)t * LAT + i] = v;
        K::q8_1_store_warp(v, q8 + (size_t)t * (LAT/32), i);
    }
}

// A dense MMQ product is one group with bounds [0, rows]. Keep this tiny
// kernel local: the shared MMQ header declares set_bounds, but not all CUDA builds export it.
__global__ void k_mmq_dense_bounds(int32_t* bounds, int rows) {
    bounds[0] = 0;
    bounds[1] = rows;
}

// Scatter the contiguous MMQ group outputs into the original token/expert slots.
__global__ void k_scatter_parts(const float* src, const int32_t* ids, float* dst, int rows) {
    const int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows && c < LAT) dst[(size_t)ids[r] * LAT + c] = src[(size_t)r * LAT + c];
}

// combine + RMSNorm + the q8_1 blocks of the result for one decode token (lat a multiple of 256, 768 here):
// one launch instead of k_moe_combine + rms_norm_weighted + quantize.  One block of 256 threads.
__global__ void k_moe_combine_norm_q8(const float* parts, const float* wts, const float* norm, float* out,
                                      K::Q8_1Block* q8, float eps, int topk, int lat) {
    __shared__ float sh[256];
    const int tid = threadIdx.x;
    float v[4];
    float sq = 0.f;
    for (int j = 0; j < 4; ++j) {
        const int i = tid + j * 256;
        float s = 0.f;
        if (i < lat)
            for (int k = 0; k < topk; ++k) s += wts[k] * parts[(size_t)k * lat + i];
        v[j] = s;
        sq += s * s;
    }
    sq = block_sum(sq, sh);
    const float scale = rsqrtf(sq / (float)lat + eps);
    for (int j = 0; j < 4; ++j) {
        const int i = tid + j * 256;
        if (i < lat) {
            const float o = v[j] * scale * norm[i];
            out[i] = o;
            K::q8_1_store_warp(o, q8, i);
        }
    }
}

// Decode routing on the device (T == 1): prob = sigmoid(router), score = prob + bias, top-10 by score (ties:
// lower id), weights = prob / max(sum, 2**-14) * scale.  The grouped-expert pointer arrays come from the
// layer's residency tables (a null pointer = the expert runs on the CPU).  The ids go to pinned host memory,
// then the flag: the host runs the CPU misses and queues the tail without a stream sync, while the GPU is busy
// with the shared expert and the grouped experts.  One block; the same top-10 rule as route_host.
__global__ void k_route_topk(const float* __restrict__ router, const float* __restrict__ bias, int ne,
                             uint8_t* const* __restrict__ up_tab, uint8_t* const* __restrict__ dn_tab, float scale,
                             float min_sum, float* __restrict__ wts, void** __restrict__ up_ptrs,
                             void** __restrict__ dn_ptrs, int32_t* __restrict__ h_ids, int32_t* __restrict__ h_flag,
                             const float* __restrict__ d_lat, float* __restrict__ h_lat,
                             K::Q8_1Block* __restrict__ q8_lat, int lat) {
    __shared__ float s_prob[NE];
    __shared__ float s_score[NE];
    __shared__ float s_best[32];
    __shared__ int s_id[32];
    __shared__ int s_sel[TOPK];
    __shared__ int s_miss;
    const int tid = threadIdx.x, nt = blockDim.x;
    // Quantize on-device first. The host only needs the latent on a real cache miss.
    {
        const int lane = tid & 31, warp = tid >> 5, nwarp = nt >> 5;
        for (int blk = warp; blk < lat / 32; blk += nwarp) {
            const int i = blk * 32 + lane;
            const float v = d_lat[i];
            K::q8_1_store_warp(v, q8_lat, i);
        }
    }
    for (int e = tid; e < ne; e += nt) {
        const float p = 1.f / (1.f + expf(-router[e]));
        s_prob[e] = p;
        s_score[e] = p + bias[e];
    }
    __syncthreads();
    for (int k = 0; k < TOPK; ++k) {
        float best = -3.402823466e+38f;
        int bi = ne;
        for (int e = tid; e < ne; e += nt) {
            const float s = s_score[e];
            if (s > best || (s == best && e < bi)) { best = s; bi = e; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float o = __shfl_down_sync(0xffffffffu, best, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (o > best || (o == best && oi < bi)) { best = o; bi = oi; }
        }
        if ((tid & 31) == 0) { s_best[tid >> 5] = best; s_id[tid >> 5] = bi; }
        __syncthreads();
        if (tid == 0) {
            float b = -3.402823466e+38f;
            int idx = ne;
            for (int w = 0; w < (nt >> 5); ++w) {
                const float s = s_best[w];
                const int id = s_id[w];
                if (s > b || (s == b && id < idx)) { b = s; idx = id; }
            }
            s_sel[k] = idx;
            s_score[idx] = -3.402823466e+38f;
        }
        __syncthreads();
    }
    if (tid == 0) {
        s_miss = 0;
        float sum = 0.f;
        for (int k = 0; k < TOPK; ++k) sum += s_prob[s_sel[k]];
        sum = sum > min_sum ? sum : min_sum;
        for (int k = 0; k < TOPK; ++k) {
            const int e = s_sel[k];
            wts[k] = s_prob[e] / sum * scale;
            up_ptrs[k] = up_tab[e];
            dn_ptrs[k] = dn_tab[e];
            s_miss |= !up_ptrs[k] || !dn_ptrs[k];
            h_ids[k] = e;
        }
    }
    __syncthreads();
    if (s_miss) {
        for (int i = tid; i < lat; i += nt) h_lat[i] = d_lat[i];
        __threadfence_system();
        __syncthreads();
    }
    if (tid == 0) {
        __threadfence_system();
        *(volatile int32_t*)h_flag = 1;
    }
}

// Prompt-chunk routing on the device (one block per token, grid T): the same sigmoid + bias + top-10 as
// route_host, the weights go to device memory (d_wts), the ids to pinned host memory (h_ids + t*TOPK) and the
// latent row to pinned p_latent (the CPU misses read it) while it is quantized into q8_lat (the grouped up
// projection reads that).  Thread 0 publishes h_flag[t] = 1 after a system fence, so the host builds the expert
// buckets without a stream sync while the GPU runs the shared expert.
__global__ void k_route_topk_t(const float* __restrict__ router, const float* __restrict__ bias, int ne, float scale,
                               float min_sum, float* __restrict__ wts, int32_t* __restrict__ h_ids,
                               int32_t* __restrict__ h_flag, const float* __restrict__ d_lat,
                               float* __restrict__ h_lat, K::Q8_1Block* __restrict__ q8_lat, int lat) {
    __shared__ float s_prob[NE];
    __shared__ float s_score[NE];
    __shared__ float s_best[32];
    __shared__ int s_id[32];
    __shared__ int s_sel[TOPK];
    const int t = blockIdx.x;
    const int tid = threadIdx.x, nt = blockDim.x;
    {
        const int lane = tid & 31, warp = tid >> 5, nwarp = nt >> 5;
        const float* dl = d_lat + (size_t)t * lat;
        float* hl = h_lat + (size_t)t * lat;
        K::Q8_1Block* ql = q8_lat + (size_t)t * (lat / 32);
        for (int blk = warp; blk < lat / 32; blk += nwarp) {
            const int i = blk * 32 + lane;
            const float v = dl[i];
            hl[i] = v;
            K::q8_1_store_warp(v, ql, i);
        }
    }
    const float* rl = router + (size_t)t * ne;
    for (int e = tid; e < ne; e += nt) {
        const float p = 1.f / (1.f + expf(-rl[e]));
        s_prob[e] = p;
        s_score[e] = p + bias[e];
    }
    __syncthreads();
    for (int k = 0; k < TOPK; ++k) {
        float best = -3.402823466e+38f;
        int bi = ne;
        for (int e = tid; e < ne; e += nt) {
            const float s = s_score[e];
            if (s > best || (s == best && e < bi)) { best = s; bi = e; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float o = __shfl_down_sync(0xffffffffu, best, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (o > best || (o == best && oi < bi)) { best = o; bi = oi; }
        }
        if ((tid & 31) == 0) { s_best[tid >> 5] = best; s_id[tid >> 5] = bi; }
        __syncthreads();
        if (tid == 0) {
            float b = -3.402823466e+38f;
            int idx = ne;
            for (int w = 0; w < (nt >> 5); ++w) {
                const float s = s_best[w];
                const int id = s_id[w];
                if (s > b || (s == b && id < idx)) { b = s; idx = id; }
            }
            s_sel[k] = idx;
            s_score[idx] = -3.402823466e+38f;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float sum = 0.f;
        for (int k = 0; k < TOPK; ++k) sum += s_prob[s_sel[k]];
        sum = sum > min_sum ? sum : min_sum;
        for (int k = 0; k < TOPK; ++k) {
            const int e = s_sel[k];
            wts[(size_t)t * TOPK + k] = s_prob[e] / sum * scale;
            h_ids[(size_t)t * TOPK + k] = e;
        }
    }
    __threadfence_system();   // the latent copy and the ids are visible to the host before the flag
    __syncthreads();
    if (tid == 0) *(volatile int32_t*)(h_flag + t) = 1;
}

// beta = sigmoid(beta); g = ssm_a * softplus(alpha + dt) (clamped to [decay_min, 0] when the model sets one), and
// the 4-tap depthwise conv + SiLU over the 16896 qkv channels (q | k | v, step-major), state [ch][3], in one
// launch: block 0 also computes g/beta (the two are independent; k_gdp reads both afterwards).
__global__ void k_gdp_gb_conv(const float* q, const float* k, const float* v, const float* convw, float* state,
                              float* out, const float* alpha, const float* beta_in, const float* dt,
                              const float* ssm_a, float* g, float* beta, int T, float dmin, int has_dmin) {
    if (blockIdx.x == 0) {
        for (int i = threadIdx.x; i < T * 72; i += blockDim.x) beta[i] = 1.f / (1.f + expf(-beta_in[i]));
        for (int i = threadIdx.x; i < T * GDP_G; i += blockDim.x) {
            const int h = i % GDP_G;
            const float a = alpha[i] + dt[h];
            const float sp = a > 0.f ? a + log1pf(expf(-a)) : log1pf(expf(a));
            float gv = sp * ssm_a[h];
            if (has_dmin) gv = fminf(fmaxf(gv, dmin), 0.f);
            g[i] = gv;
        }
    }
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= GDP_CH) return;
    float s0 = state[c * 3 + 0], s1 = state[c * 3 + 1], s2 = state[c * 3 + 2];
    const float w0 = convw[c * 4 + 0], w1 = convw[c * 4 + 1], w2 = convw[c * 4 + 2], w3 = convw[c * 4 + 3];
    for (int t = 0; t < T; ++t) {
        float u;
        if (c < H) u = q[(size_t)t * H + c];
        else if (c < 12288) u = k[(size_t)t * 9216 + (c - H)];
        else u = v[(size_t)t * 4608 + (c - 12288)];
        const float y = s0 * w0 + s1 * w1 + s2 * w2 + u * w3;
        s0 = s1;
        s1 = s2;
        s2 = u;
        out[(size_t)t * GDP_CH + c] = y / (1.f + expf(-y));
    }
    state[c * 3 + 0] = s0;
    state[c * 3 + 1] = s1;
    state[c * 3 + 2] = s2;
}

// The gated delta-product step for one group: decay, 3 Householder updates, read, gate, RMSNorm.  Grid (24 groups),
// 64 threads (one per state row); the state lives in shared memory ([128][64], dim-major so the 64 lanes read
// consecutive banks) and is written back once.  The T tokens of a prompt chunk run IN ORDER inside the block: the
// recurrence is sequential (token t starts from the state token t-1 left), so every block owns its group's state
// alone.  (With one block per token they all read and wrote the same state: a race, and tokens 1..T-1 ignored the
// updates of the tokens before them.)
template<int ROWS>
__global__ void k_gdp(const float* mixed, const float* g, const float* beta, const float* gate, const float* ssm_norm,
                      float* state, float* out, int T, float eps) {
    const int h = blockIdx.x;
    const int i = threadIdx.x;  // 0..63, same key/query reduction in both paths
    const int r = blockIdx.y * ROWS + i;
    __shared__ float st[128][ROWS];
    __shared__ float key[128];
    __shared__ float qv[128];
    __shared__ float red[64];
    float* gst = state + (size_t)h * 64 * 128;
    if (i < ROWS)
        for (int j = 0; j < 128; ++j) st[j][i] = gst[(size_t)r * 128 + j];
    for (int t = 0; t < T; ++t) {
        const float* mix = mixed + (size_t)t * GDP_CH;
        const float d = expf(g[(size_t)t * GDP_G + h]);
        if (i < ROWS)
            for (int j = 0; j < 128; ++j) st[j][i] *= d;
        for (int step = 0; step < GDP_R; ++step) {
            const float* ks = mix + H + ((size_t)step * GDP_G + h) * 128;
            float s = 0.f;
            for (int j = i; j < 128; j += 64) {
                const float kv = ks[j];
                key[j] = kv;
                s += kv * kv;
            }
            red[i] = s;
            __syncthreads();
            for (int off = 32; off > 0; off >>= 1) {
                if (i < off) red[i] += red[i + off];
                __syncthreads();
            }
            const float kn = rsqrtf(red[0] + 1e-6f);
            for (int j = i; j < 128; j += 64) key[j] *= kn;
            __syncthreads();
            const float* vs = mix + 12288 + ((size_t)step * GDP_G + h) * 64;
            const float b = beta[(size_t)t * 72 + (size_t)step * GDP_G + h];
            if (i < ROWS) {
                float dot = 0.f;
                for (int j = 0; j < 128; ++j) dot += st[j][i] * key[j];
                const float delta = b * (vs[r] - dot);
                for (int j = 0; j < 128; ++j) st[j][i] += delta * key[j];
            }
            __syncthreads();
        }
        const float* qs = mix + h * 128;
        float s = 0.f;
        for (int j = i; j < 128; j += 64) {
            const float qx = qs[j];
            qv[j] = qx;
            s += qx * qx;
        }
        red[i] = s;
        __syncthreads();
        for (int off = 32; off > 0; off >>= 1) {
            if (i < off) red[i] += red[i + off];
            __syncthreads();
        }
        const float qn = rsqrtf(red[0] + 1e-6f) * rsqrtf((float)128);
        float o = 0.f;
        if (i < ROWS) {
            for (int j = 0; j < 128; ++j) o += st[j][i] * qv[j];
            o *= qn;
            const float gt = gate[(size_t)t * 1536 + h * 64 + r];
            o *= gt / (1.f + expf(-gt));
        }
        if constexpr (ROWS == 64) {
            __syncthreads();
            red[i] = o * o;
            __syncthreads();
            for (int off = 32; off > 0; off >>= 1) {
                if (i < off) red[i] += red[i + off];
                __syncthreads();
            }
            const float rn = rsqrtf(red[0] / 64.f + eps);
            out[(size_t)t * 1536 + h * 64 + r] = o * rn * ssm_norm[h * 64 + r];
        } else if (i < ROWS) {
            // Each tile owns independent state rows. Normalize after all tiles
            // have completed; the next token's state does not depend on RMSNorm.
            out[(size_t)t * 1536 + h * 64 + r] = o;
        }
        __syncthreads();   // red/key/qv are reused by the next token
    }
    if (i < ROWS)
        for (int j = 0; j < 128; ++j) gst[(size_t)r * 128 + j] = st[j][i];
}

// Normalization is independent of recurrent state. Do all token/group keys
// in parallel, preserving the legacy 64-lane reduction and scale order.
// Keys in mixed are consumed only by the recurrence. Query normalization
// retains the raw q and stores its scale separately, as in k_gdp.
__global__ void k_gdp_prenorm(float* mixed, float* qscale) {
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    float* mix = mixed + (size_t)t * GDP_CH;
    __shared__ float red[64];
    for (int step = 0; step < GDP_R; ++step) {
        float* ks = mix + H + ((size_t)step * GDP_G + h) * 128;
        float s = 0.f;
        for (int j = i; j < 128; j += 64) {
            const float v = ks[j];
            s += v * v;
        }
        red[i] = s;
        __syncthreads();
        for (int off = 32; off > 0; off >>= 1) {
            if (i < off) red[i] += red[i + off];
            __syncthreads();
        }
        const float kn = rsqrtf(red[0] + 1e-6f);
        for (int j = i; j < 128; j += 64) ks[j] *= kn;
        __syncthreads();
    }
    const float* qs = mix + h * 128;
    float s = 0.f;
    for (int j = i; j < 128; j += 64) {
        const float v = qs[j];
        s += v * v;
    }
    red[i] = s;
    __syncthreads();
    for (int off = 32; off > 0; off >>= 1) {
        if (i < off) red[i] += red[i + off];
        __syncthreads();
    }
    if (i == 0) qscale[(size_t)t * GDP_G + h] = rsqrtf(red[0] + 1e-6f) * rsqrtf((float)128);
}

// One warp owns 32 independent state rows. Keep the 128 state values of
// each row in registers across the prompt. Unroll only the state dimension;
// token and Householder update order, dot order and gate math remain unchanged.
__global__ void k_gdp_register(const float* mixed, const float* g, const float* beta, const float* gate,
                               const float* qscale, float* state, float* out, int T) {
    const int h = blockIdx.x, lane = threadIdx.x, r = blockIdx.y * 32 + lane;
    float st[128];
    __shared__ float key[128];
    // The persistent state is row-major. Load 32 contiguous values per
    // lane group, transpose through a padded shared tile, then keep the
    // original row's 128 values in registers. No reduction/order change.
    __shared__ float tile[32][33];
    float* slab = state + ((size_t)h * 64 + blockIdx.y * 32) * 128;
#pragma unroll
    for (int k = 0; k < 128; k += 32) {
#pragma unroll
        for (int row = 0; row < 32; ++row)
            tile[row][lane] = slab[row * 128 + k + lane];
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 32; ++j) st[k + j] = tile[lane][j];
        __syncwarp();
    }
    for (int t = 0; t < T; ++t) {
        const float* mix = mixed + (size_t)t * GDP_CH;
        const float d = expf(g[(size_t)t * GDP_G + h]);
#pragma unroll
        for (int j = 0; j < 128; ++j) st[j] *= d;
        for (int step = 0; step < GDP_R; ++step) {
            const float* ks = mix + H + ((size_t)step * GDP_G + h) * 128;
#pragma unroll
            for (int j = lane; j < 128; j += 32) key[j] = ks[j];
            __syncwarp();
            const float* vs = mix + 12288 + ((size_t)step * GDP_G + h) * 64;
            const float b = beta[(size_t)t * 72 + (size_t)step * GDP_G + h];
            float dot = 0.f;
#pragma unroll
            for (int j = 0; j < 128; ++j) dot += st[j] * key[j];
            const float delta = b * (vs[r] - dot);
#pragma unroll
            for (int j = 0; j < 128; ++j) st[j] += delta * key[j];
            __syncwarp();
        }
        const float* qs = mix + h * 128;
#pragma unroll
        for (int j = lane; j < 128; j += 32) key[j] = qs[j];
        __syncwarp();
        float o = 0.f;
#pragma unroll
        for (int j = 0; j < 128; ++j) o += st[j] * key[j];
        o *= qscale[(size_t)t * GDP_G + h];
        const float gt = gate[(size_t)t * 1536 + h * 64 + r];
        o *= gt / (1.f + expf(-gt));
        out[(size_t)t * 1536 + h * 64 + r] = o;
        __syncwarp();
    }
#pragma unroll
    for (int k = 0; k < 128; k += 32) {
#pragma unroll
        for (int j = 0; j < 32; ++j) tile[lane][j] = st[k + j];
        __syncwarp();
#pragma unroll
        for (int row = 0; row < 32; ++row)
            slab[row * 128 + k + lane] = tile[row][lane];
        __syncwarp();
    }
}

// Same 64-lane reduction and multiply order as the original GDP kernel.
__global__ void k_gdp_rms(float* out, const float* norm, float eps) {
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    float* dst = out + (size_t)t * 1536 + h * 64;
    const float o = dst[i];
    __shared__ float red[64];
    red[i] = o * o;
    __syncthreads();
    for (int off = 32; off > 0; off >>= 1) {
        if (i < off) red[i] += red[i + off];
        __syncthreads();
    }
    const float rn = rsqrtf(red[0] / 64.f + eps);
    dst[i] = o * rn * norm[h * 64 + i];
}

// LayerNorm (mean subtract, RMS of the centred values) with weight and bias; in place is safe.
__global__ void k_ln(const float* x, const float* w, const float* b, float* y, int n, float eps) {
    __shared__ float sh[256];
    x += (size_t)blockIdx.x * n;
    y += (size_t)blockIdx.x * n;
    const int tid = threadIdx.x;
    float s = 0.f;
    for (int i = tid; i < n; i += blockDim.x) s += x[i];
    s = block_sum(s, sh);
    const float mean = s / (float)n;
    __syncthreads();
    float v = 0.f;
    for (int i = tid; i < n; i += blockDim.x) {
        const float c = x[i] - mean;
        v += c * c;
    }
    v = block_sum(v, sh);
    const float inv = rsqrtf(v / (float)n + eps);
    for (int i = tid; i < n; i += blockDim.x) y[i] = (x[i] - mean) * inv * w[i] + b[i];
}

// ------------------------------------------------------------------------------------------------ KV formats
// --kv f32 (default), fp16, int8, q4_0, k8v4.  Each DSA layer keeps per position a K row (256 values), a V row
// (256) and an indexer row (128).  Bytes per row: f32 1024/1024/512, fp16 512/512/256; the quantized formats:
//   int8 (2): K and V as 8 ggml q8_0 blocks (fp16 scale per 32 values, 34 B) -> 272 B, indexer 4 blocks -> 136 B
//   q4_0 (3): K and V as 8 ggml q4_0 blocks (18 B) after the orthonormal 256-point Hadamard rotation (the query is
//             rotated the same way and the attention output rotated back, so <Hq, Hk> = <q, k>) -> 144 B, indexer
//             q8_0 -> 136 B
//   k8v4 (4): int8 K (attention scores unrotated), rotated q4_0 V (as the main engine's k8v4) -> 272 + 144 B,
//             indexer q8_0 -> 136 B
struct KvQ8Block { uint16_t d; int8_t qs[32]; };    // 34 B, ggml block_q8_0 layout
struct KvQ4Block { uint16_t d; uint8_t qs[16]; };   // 18 B, ggml block_q4_0 layout
static_assert(sizeof(KvQ8Block) == 34, "KvQ8Block");
static_assert(sizeof(KvQ4Block) == 18, "KvQ4Block");

// One 32-value group in one warp (lane = element): q8_0, d = max|x| / 127, q = round(x / d).  Returns the fp16 scale bits.
__device__ __forceinline__ uint16_t kv_q8_group(float x, int lane, int8_t& q) {
    float amax = fabsf(x);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    int qi = __float2int_rn(x * id);
    q = (int8_t)(qi < -127 ? -127 : (qi > 127 ? 127 : qi));
    (void)lane;
    return strata::kernels::f16_from_f32(d);
}

// ggml's q4_0 group (the same as kv_q4.cu): d = (the value of largest |x|) / -8, q = clamp(trunc(x / d + 8.5), 0, 15).
// Ties in |x| resolve to the larger value in every lane so all lanes agree on d.  `byte` is lane t's packed byte
// for t < 16 (element t in the low nibble, t + 16 in the high one).
__device__ __forceinline__ uint16_t kv_q4_group(float x, int lane, uint8_t& byte) {
    float amax = fabsf(x), mval = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float a = __shfl_xor_sync(0xffffffffu, amax, o);
        const float v = __shfl_xor_sync(0xffffffffu, mval, o);
        if (a > amax || (a == amax && v > mval)) { amax = a; mval = v; }
    }
    const float d = mval / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    int qi = __float2int_rz(x * id + 8.5f);
    const uint8_t qc = (uint8_t)(qi < 0 ? 0 : (qi > 15 ? 15 : qi));
    const uint8_t qhi = __shfl_down_sync(0xffffffffu, qc, 16);
    byte = (uint8_t)(qc | (qhi << 4));
    (void)lane;
    return strata::kernels::f16_from_f32(d);
}

// Write a 256-value row held as (lo = x[d], hi = x[128 + d]) by 128 threads (d = 0..127) at cache position `pos`.
__device__ __forceinline__ void kv_write_row128(int mode, bool is_v, void* base, size_t pos, float lo, float hi,
                                                int d) {
    const int warp = d >> 5, lane = d & 31;
    if (mode == 0) {
        float* p = reinterpret_cast<float*>(base) + pos * 256;
        p[d] = lo;
        p[128 + d] = hi;
    } else if (mode == 1) {
        __half* p = reinterpret_cast<__half*>(base) + pos * 256;
        p[d] = __float2half(lo);
        p[128 + d] = __float2half(hi);
    } else if (mode == 2 || (mode == 4 && !is_v)) {
        KvQ8Block* blk = reinterpret_cast<KvQ8Block*>(reinterpret_cast<uint8_t*>(base) + pos * 272);
        int8_t q0, q1;
        const uint16_t d0 = kv_q8_group(lo, lane, q0), d1 = kv_q8_group(hi, lane, q1);
        if (lane == 0) { blk[warp].d = d0; blk[warp + 4].d = d1; }
        blk[warp].qs[lane] = q0;
        blk[warp + 4].qs[lane] = q1;
    } else {
        KvQ4Block* blk = reinterpret_cast<KvQ4Block*>(reinterpret_cast<uint8_t*>(base) + pos * 144);
        uint8_t b0, b1;
        const uint16_t d0 = kv_q4_group(lo, lane, b0), d1 = kv_q4_group(hi, lane, b1);
        if (lane == 0) { blk[warp].d = d0; blk[warp + 4].d = d1; }
        if (lane < 16) { blk[warp].qs[lane] = b0; blk[warp + 4].qs[lane] = b1; }
    }
}

// Indexer row (128 values) written by 128 threads (d = 0..127 holds x[d]).
__device__ __forceinline__ void idx_write_row128(int mode, void* base, size_t pos, float x, int d) {
    if (mode == 0) {
        reinterpret_cast<float*>(base)[pos * 128 + d] = x;
    } else if (mode == 1) {
        reinterpret_cast<__half*>(base)[pos * 128 + d] = __float2half(x);
    } else {
        KvQ8Block* blk = reinterpret_cast<KvQ8Block*>(reinterpret_cast<uint8_t*>(base) + pos * 136);
        int8_t q;
        const uint16_t db = kv_q8_group(x, d & 31, q);
        if ((d & 31) == 0) blk[d >> 5].d = db;
        blk[d >> 5].qs[d & 31] = q;
    }
}

__device__ __forceinline__ float idx_read(int mode, const void* base, size_t pos, int d) {
    if (mode == 0) return reinterpret_cast<const float*>(base)[pos * 128 + d];
    if (mode == 1) return __half2float(reinterpret_cast<const __half*>(base)[pos * 128 + d]);
    const KvQ8Block* blk = reinterpret_cast<const KvQ8Block*>(reinterpret_cast<const uint8_t*>(base) + pos * 136);
    const int b = d >> 5;
    return (float)blk[b].qs[d & 31] * strata::kernels::f32_from_f16(blk[b].d);
}

// 8 contiguous values of a 256-value row at `off` (elements) as floats: any cache format.
__device__ __forceinline__ void load8_kv(int mode, bool is_v, const void* base, size_t pos, int off, float (&o)[8]) {
    if (mode == 0) {
        const float* p = reinterpret_cast<const float*>(base) + pos * 256 + off;
#pragma unroll
        for (int d = 0; d < 8; ++d) o[d] = p[d];
    } else if (mode == 1) {
        const __half2* p = reinterpret_cast<const __half2*>(reinterpret_cast<const __half*>(base) + pos * 256 + off);
        const float2 a = __half22float2(p[0]), b = __half22float2(p[1]), c = __half22float2(p[2]),
                     e = __half22float2(p[3]);
        o[0] = a.x; o[1] = a.y; o[2] = b.x; o[3] = b.y;
        o[4] = c.x; o[5] = c.y; o[6] = e.x; o[7] = e.y;
    } else if (mode == 2 || (mode == 4 && !is_v)) {
        const KvQ8Block* blk =
            reinterpret_cast<const KvQ8Block*>(reinterpret_cast<const uint8_t*>(base) + pos * 272);
        const int b = off >> 5, j = off & 31;
        const float sc = strata::kernels::f32_from_f16(blk[b].d);
#pragma unroll
        for (int d = 0; d < 8; ++d) o[d] = (float)blk[b].qs[j + d] * sc;
    } else {
        const KvQ4Block* blk =
            reinterpret_cast<const KvQ4Block*>(reinterpret_cast<const uint8_t*>(base) + pos * 144);
        const int b = off >> 5, j = off & 31;
        const float sc = strata::kernels::f32_from_f16(blk[b].d);
        if (j < 16) {
#pragma unroll
            for (int d = 0; d < 8; ++d) o[d] = (float)((int)(blk[b].qs[j + d] & 0x0F) - 8) * sc;
        } else {
#pragma unroll
            for (int d = 0; d < 8; ++d) o[d] = (float)((int)(blk[b].qs[j - 16 + d] >> 4) - 8) * sc;
        }
    }
}

// Bytes per position of one DSA layer's K row, V row and indexer row (k8v4: K int8 272, V q4_0 144).
inline int kv_row_bytes(int mode, bool is_v) {
    if (mode == 0) return 1024;
    if (mode == 1) return 512;
    if (mode == 2) return 272;
    if (mode == 3) return 144;
    return is_v ? 144 : 272;   // k8v4
}
inline int idx_row_bytes(int mode) {
    if (mode == 0) return 512;
    if (mode == 1) return 256;
    return 136;
}

// Append the K/V/indexer rows of a chunk to the layer's caches (pos0 on the device: capturable in a graph).
__global__ void k_dsa_append(const float* k, const float* v, const float* idx, void* kc, void* vc, void* idxc,
                             const int32_t* pos0_dev, int mode) {
    const int t = blockIdx.x;
    const int pos = *pos0_dev + t;
    const int d = threadIdx.x;  // 0..127
    kv_write_row128(mode, false, kc, (size_t)pos, k[(size_t)t * 256 + d], k[(size_t)t * 256 + 128 + d], d);
    kv_write_row128(mode, true, vc, (size_t)pos, v[(size_t)t * 256 + d], v[(size_t)t * 256 + 128 + d], d);
    idx_write_row128(mode, idxc, (size_t)pos, idx[(size_t)t * 128 + d], d);
}

// k_ln on the indexer row and k_dsa_append for one decode token, one block of 128 threads (the T > 1 path keeps
// the two launches).
__global__ void k_ln_append(const float* x, const float* w, const float* b, float* y, const float* k,
                            const float* v, void* kc, void* vc, void* idxc, const int32_t* pos0_dev, float eps,
                            int mode) {
    __shared__ float sh[128];
    const int d = threadIdx.x;  // 0..127
    const float s = x[d];
    sh[d] = s;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (d < off) sh[d] += sh[d + off];
        __syncthreads();
    }
    const float mean = sh[0] / 128.f;
    __syncthreads();
    sh[d] = (s - mean) * (s - mean);
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (d < off) sh[d] += sh[d + off];
        __syncthreads();
    }
    const float ln = (s - mean) * rsqrtf(sh[0] / 128.f + eps) * w[d] + b[d];
    y[d] = ln;
    const int pos = *pos0_dev;
    kv_write_row128(mode, false, kc, (size_t)pos, k[d], k[128 + d], d);
    kv_write_row128(mode, true, vc, (size_t)pos, v[d], v[128 + d], d);
    idx_write_row128(mode, idxc, (size_t)pos, ln, d);
}

// Four independent positions per block, one warp per position. The reduction tree matches
// the original 128-thread score calculation (64, 32, 16, ..., 1), without block barriers.
__device__ __forceinline__ float idx_score_warp(const float* iq, const float* mix, const void* idxc, int pos,
                                                int mode) {
    const int lane = threadIdx.x & 31;
    float kv[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) kv[k] = idx_read(mode, idxc, (size_t)pos, lane + k * 32);
    float sc = 0.f;
#pragma unroll
    for (int j = 0; j < IDX_H; ++j) {
        const float* q = iq + j * IDX_D + lane;
        float z = __fadd_rn(__fadd_rn(__fmul_rn(q[0], kv[0]), __fmul_rn(q[64], kv[2])),
                            __fadd_rn(__fmul_rn(q[32], kv[1]), __fmul_rn(q[96], kv[3])));
        for (int off = 16; off > 0; off >>= 1) z += __shfl_down_sync(0xffffffffu, z, off);
        if (lane == 0) sc += mix[j] * fmaxf(0.f, z);
    }
    return sc;
}

// Batched queries: each row has its own causal prefix, even when the chunk crosses 2048.
__global__ void k_idx_scores_batch(const float* iq, const float* mix, const void* idxc, float* scores,
                                    int pos0, int stride, int mode) {
    const int t = blockIdx.y;
    const int S = pos0 + t + 1;
    if (S <= IDX_TOPK) return;
    const int pos = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (pos >= S) return;
    float sc = idx_score_warp(iq + (size_t)t * IDX_D * IDX_H, mix + (size_t)t * IDX_H, idxc, pos, mode);
    if ((threadIdx.x & 31) == 0) scores[(size_t)t * stride + pos] = sc;
}

// Sparse attention over the selected cells: 16 heads x T tokens, one block (8 warps) each.
__global__ void k_dsa_attn(const float* q, const void* kc, const void* vc, const int32_t* ids,
                           const int32_t* counts, float* out, int mode) {
    const int h = blockIdx.x, t = blockIdx.y;
    const int count = counts[t];
    const int32_t* idt = ids + (size_t)t * IDX_TOPK;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ float sc[IDX_TOPK];
    __shared__ float sh[256];
    __shared__ float red[8][256];
    const float* qh = q + (size_t)t * 4096 + h * DSA_HD;
    float qr[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) qr[d] = qh[lane * 8 + d];
    for (int i = warp; i < count; i += 8) {
        float k8[8];
        load8_kv(mode, false, kc, (size_t)idt[i], lane * 8, k8);
        float s = 0.f;
#pragma unroll
        for (int d = 0; d < 8; ++d) s += qr[d] * k8[d];
        for (int m = 16; m > 0; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);
        if (lane == 0) sc[i] = s * 0.0625f;
    }
    __syncthreads();
    const int tid = threadIdx.x;
    float m = -INFINITY;
    for (int i = tid; i < count; i += 256) m = fmaxf(m, sc[i]);
    sh[tid] = m;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) sh[tid] = fmaxf(sh[tid], sh[tid + off]);
        __syncthreads();
    }
    const float mx = sh[0];
    __syncthreads();
    float sum = 0.f;
    for (int i = tid; i < count; i += 256) {
        const float e = expf(sc[i] - mx);
        sc[i] = e;
        sum += e;
    }
    sh[tid] = sum;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) sh[tid] += sh[tid + off];
        __syncthreads();
    }
    const float inv = 1.f / sh[0];
    __syncthreads();
    for (int i = tid; i < count; i += 256) sc[i] *= inv;
    __syncthreads();
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = warp; i < count; i += 8) {
        const float p = sc[i];
        float v8[8];
        load8_kv(mode, true, vc, (size_t)idt[i], lane * 8, v8);
#pragma unroll
        for (int d = 0; d < 8; ++d) acc[d] += p * v8[d];
    }
#pragma unroll
    for (int d = 0; d < 8; ++d) red[warp][lane * 8 + d] = acc[d];
    __syncthreads();
    float* o = out + (size_t)t * 4096 + h * DSA_HD;
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += red[w][tid];
    o[tid] = s;
}

// Split the sparse softmax across independent 256-position tiles. Each CTA produces an
// unnormalized weighted sum and its local max/sum; the merge rescales all tiles to one softmax.
// This gives decode 128 CTAs instead of only 16 for 2048 selected cells.
__global__ void k_dsa_tile(const float* q, const void* kc, const void* vc, const int32_t* ids,
                           const int32_t* counts, float* partial, float* stats, int mode) {
    const int h = blockIdx.x, t = blockIdx.y, tile = blockIdx.z;
    const int start = tile * DSA_TILE;
    const int remaining = counts[t] - start;
    const int count = remaining < DSA_TILE ? remaining : DSA_TILE;
    const size_t slot = ((size_t)t * DSA_HEAD + h) * DSA_TILES + tile;
    if (count <= 0) {
        if (threadIdx.x == 0) { stats[2 * slot] = -INFINITY; stats[2 * slot + 1] = 0.f; }
        return;
    }
    const int32_t* idt = ids + (size_t)t * IDX_TOPK + start;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float sc[DSA_TILE], sh[128], red[4][DSA_HD];
    const float* qh = q + (size_t)t * DSA_HEAD * DSA_HD + h * DSA_HD;
    float qr[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) qr[d] = qh[lane * 8 + d];
    for (int i = warp; i < count; i += 4) {
        float k8[8];
        load8_kv(mode, false, kc, (size_t)idt[i], lane * 8, k8);
        float z = 0.f;
#pragma unroll
        for (int d = 0; d < 8; ++d) z += qr[d] * k8[d];
        for (int m = 16; m > 0; m >>= 1) z += __shfl_xor_sync(0xffffffffu, z, m);
        if (lane == 0) sc[i] = z * 0.0625f;
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int i = tid; i < count; i += 128) mx = fmaxf(mx, sc[i]);
    sh[tid] = mx;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) sh[tid] = fmaxf(sh[tid], sh[tid + off]);
        __syncthreads();
    }
    mx = sh[0];
    __syncthreads();
    float sum = 0.f;
    for (int i = tid; i < count; i += 128) {
        float e = expf(sc[i] - mx);
        sc[i] = e;
        sum += e;
    }
    sh[tid] = sum;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) sh[tid] += sh[tid + off];
        __syncthreads();
    }
    if (tid == 0) { stats[2 * slot] = mx; stats[2 * slot + 1] = sh[0]; }
    float acc[8] = {};
    for (int i = warp; i < count; i += 4) {
        float v8[8];
        load8_kv(mode, true, vc, (size_t)idt[i], lane * 8, v8);
#pragma unroll
        for (int d = 0; d < 8; ++d) acc[d] += sc[i] * v8[d];
    }
#pragma unroll
    for (int d = 0; d < 8; ++d) red[warp][lane * 8 + d] = acc[d];
    __syncthreads();
    for (int d = tid; d < DSA_HD; d += 128) {
        float z = 0.f;
#pragma unroll
        for (int w = 0; w < 4; ++w) z += red[w][d];
        partial[slot * DSA_HD + d] = z;
    }
}

__global__ void k_dsa_merge(const float* partial, const float* stats, float* out) {
    const size_t base = ((size_t)blockIdx.y * DSA_HEAD + blockIdx.x) * DSA_TILES;
    const int d = threadIdx.x;
    __shared__ float weight[DSA_TILES];
    if (d == 0) {
        float mx = -INFINITY, sum = 0.f;
        for (int i = 0; i < DSA_TILES; ++i) mx = fmaxf(mx, stats[2 * (base + i)]);
        for (int i = 0; i < DSA_TILES; ++i) {
            const float n = stats[2 * (base + i) + 1];
            weight[i] = n > 0.f ? expf(stats[2 * (base + i)] - mx) : 0.f;
            sum += n * weight[i];
        }
        for (int i = 0; i < DSA_TILES; ++i) weight[i] = sum > 0.f ? weight[i] / sum : 0.f;
    }
    __syncthreads();
    float z = 0.f;
    for (int i = 0; i < DSA_TILES; ++i)
        if (weight[i] != 0.f) z += weight[i] * partial[(base + i) * DSA_HD + d];
    out[((size_t)blockIdx.y * DSA_HEAD + blockIdx.x) * DSA_HD + d] = z;
}

// The same order the host's nth_element comparison defines: larger score first, ties lower index first.  A float
// maps to a monotonic uint32 key (flip the sign bit, invert negatives), then a radix select over 4 x 8 bits of the
// keys (256-bucket histogram in shared memory) finds the threshold key of the IDX_TOPK-th largest; the elements
// above it and the first ones equal to it (in index order) are compacted to ids in ascending index order.  One
// block of 256 threads.  `scores` has S elements (S > IDX_TOPK).
__device__ __forceinline__ uint32_t float_key(float f) {
    uint32_t u = __float_as_uint(f);
    // Order signed zero equally and put non-finite NaNs below every numeric score.
    if ((u & 0x7fffffffu) == 0) u = 0;
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ void idx_topk_impl(const float* __restrict__ scores, int S, int32_t* __restrict__ ids,
                                              int32_t* __restrict__ count_out) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_gt[256], s_eq[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_r;
    __shared__ bool s_valid;
    const int tid = threadIdx.x, nt = blockDim.x;
    const uint32_t want = S < IDX_TOPK ? (uint32_t)S : (uint32_t)IDX_TOPK;
    uint32_t prefix = 0;
    uint32_t rank = want;  // thread 0: rank inside the current prefix, not the original global rank
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        for (int i = tid; i < S; i += nt) {
            const uint32_t k = float_key(scores[i]);
            if (pass == 0 || (k >> (shift + 8)) == (prefix >> (shift + 8))) {
                const unsigned bin = (k >> shift) & 0xFFu;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                // Exact integer histogram; aggregate colliding bins within the active warp.
                const unsigned peers = __match_any_sync(__activemask(), bin);
                if ((tid & 31) == __ffs((int)peers) - 1)
                    atomicAdd(&hist[bin], (unsigned)__popc(peers));
#else
                atomicAdd(&hist[bin], 1u);
#endif
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t cum = 0;
            int b = 255;
            for (; b >= 0; --b) {
                if (cum + hist[b] >= rank) break;
                cum += hist[b];
            }
            rank -= cum;
            s_prefix = prefix | ((uint32_t)(b < 0 ? 0 : b) << shift);
        }
        __syncthreads();
        prefix = s_prefix;
    }
    // compact in index order: all keys > prefix, then the first (IDX_TOPK - count(> prefix)) keys == prefix
    const int chunk = (S + nt - 1) / nt;
    const int i0 = tid * chunk, i1 = i0 + chunk < S ? i0 + chunk : S;
    uint32_t c_gt = 0, c_eq = 0;
    for (int i = i0; i < i1; ++i) {
        const uint32_t k = float_key(scores[i]);
        if (k > prefix) ++c_gt;
        else if (k == prefix) ++c_eq;
    }
    if (tid < 256) {
        s_gt[tid] = c_gt;
        s_eq[tid] = c_eq;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t gt = 0, eq = 0;
        for (int t = 0; t < nt; ++t) {
            const uint32_t g = s_gt[t], e = s_eq[t];
            s_gt[t] = gt;
            s_eq[t] = eq;
            gt += g;
            eq += e;
        }
        s_valid = gt <= want && want <= gt + eq;
        s_r = gt <= want ? want - gt : 0;
    }
    __syncthreads();
    // Defensive guard: never allow an invalid threshold to overwrite another token's IDs.
    if (!s_valid) {
        if (tid == 0) printf("nemochonk: invalid DSA top-k threshold (S=%d)\n", S);
        for (uint32_t i = tid; i < want; i += nt) ids[i] = S - (int)want + i;
        if (tid == 0) count_out[0] = want;
        return;
    }
    const uint32_t r = s_r, eq_before = s_eq[tid];
    const uint32_t lim = eq_before >= r ? 0u : (c_eq < r - eq_before ? c_eq : r - eq_before);
    uint32_t pos = s_gt[tid] + (eq_before < r ? eq_before : r);
    uint32_t eqw = 0;
    for (int i = i0; i < i1; ++i) {
        const uint32_t k = float_key(scores[i]);
        if (k > prefix && pos < want) ids[pos++] = i;
        else if (k == prefix && eqw < lim && pos < want) {
            ids[pos++] = i;
            ++eqw;
        }
    }
    if (tid == 0) count_out[0] = want;
}

__global__ void k_idx_topk(const float* __restrict__ scores, int S, int32_t* __restrict__ ids,
                           int32_t* __restrict__ count_out) {
    idx_topk_impl(scores, S, ids, count_out);
}

// One independent CTA per prompt row, including a chunk crossing IDX_TOPK.
// Unlike the previous per-token launches these selections can run concurrently.
__global__ void k_idx_select_batch(const float* scores, int pos0, int stride,
                                   int32_t* ids, int32_t* counts) {
    const int t = blockIdx.x, S = pos0 + t + 1;
    int32_t* row = ids + (size_t)t * IDX_TOPK;
    if (S <= IDX_TOPK) {
        for (int i = threadIdx.x; i < S; i += blockDim.x) row[i] = i;
        if (threadIdx.x == 0) counts[t] = S;
    } else {
        idx_topk_impl(scores + (size_t)t * stride, S, row, counts + t);
    }
}

// k_idx_scores over a device-side S (*pos0_dev + 1), a fixed grid (blockIdx.x strides over the positions): the
// decode graph's long-context DSA layer (the grid size cannot depend on the position at capture time).
__global__ void k_idx_scores_dev(const float* iq, const float* mix, const void* idxc, float* scores,
                                 const int32_t* pos0_dev, int mode) {
    const int S = *pos0_dev + 1;
    for (int pos = blockIdx.x * 4 + (threadIdx.x >> 5); pos < S; pos += gridDim.x * 4) {
        float sc = idx_score_warp(iq, mix, idxc, pos, mode);
        if ((threadIdx.x & 31) == 0) scores[pos] = sc;
    }
}

// The same top-k with S = *pos0_dev + 1 (decode long-context graph node).
__global__ void k_idx_topk_dev(const float* __restrict__ scores, const int32_t* pos0_dev, int32_t* __restrict__ ids,
                               int32_t* __restrict__ count_out) {
    idx_topk_impl(scores, *pos0_dev + 1, ids, count_out);
}

// ------------------------------------------------------------------------------------------------ model

struct Mat {
    const uint8_t* d = nullptr;  // device, GGUF blocks (or raw F32 / BF16)
    int type = -1;
    int n_in = 0, n_out = 0;
};

struct ExpMat {
    const uint8_t* h = nullptr;  // mapped host memory, `stride` bytes per expert
    int type = -1;
    size_t row_bytes = 0, stride = 0;
};

// the look-ahead learner's label: the router's logits, with the experts the layer really routed (sigmoid + bias) above the rest
__global__ void k_la_label(const float* logits, const int32_t* ids, float* out, int ne, int k) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= ne) return;
    float v = logits[e];
    for (int j = 0; j < k; ++j)
        if (ids[j] == e) v += 100.0f;
    out[e] = v;
}

struct Layer {
    int attn = 0;  // 0 = GDP, 1 = DSA
    int ffn = 0;   // 0 = none, 1 = dense, 2 = MoE
    const float *hc_attn_read = nullptr, *hc_attn_write = nullptr, *hc_attn_mix = nullptr, *attn_norm = nullptr;
    // GDP
    Mat wq, wk, wv, wg, wo, walpha, wbeta;
    const float *ssm_a = nullptr, *ssm_dt = nullptr, *ssm_norm = nullptr, *conv = nullptr;
    // DSA
    Mat aq, ak, av, ao, iq_k, iq_b, iproj;
    const float *ikn_w = nullptr, *ikn_b = nullptr, *iqn_w = nullptr, *iqn_b = nullptr;
    // FFN
    const float *hc_ffn_read = nullptr, *hc_ffn_write = nullptr, *hc_ffn_mix = nullptr, *ffn_norm = nullptr;
    Mat ffn_up, ffn_down;
    // MoE
    const float *hc_moe_read = nullptr, *pre_exp_norm = nullptr, *routed_norm = nullptr;
    Mat gate_inp, latent_down, latent_up, up_shexp, down_shexp;
    ExpMat up_exps, down_exps;
    std::vector<float> bias_host;  // exp_probs_b, 512 per layer
};

struct Model {
    std::shared_ptr<strata::GgufModel> file;
    std::vector<Layer> layers;
    std::vector<std::unique_ptr<uint8_t[]>> host_experts;
    const uint8_t* embd = nullptr;
    size_t embd_row = 0;
    const float *out_norm = nullptr, *hc_head_read = nullptr;
    Mat head;
    float eps_rms = 1e-5f, eps_ln = 1e-6f, decay_min = 0.f, expert_scale = 3.16f;
    bool has_dmin = false;
    size_t dense_bytes = 0;
};

size_t mat_bytes(const Mat& w) {
    if (w.type == 0) return (size_t)w.n_in * w.n_out * 4;
    if (w.type == 30) return (size_t)w.n_in * w.n_out * 2;
    return K::iq_row_bytes(w.type, w.n_in) * (size_t)w.n_out;
}

float* upload_f32(const strata::TensorInfo& t, const uint8_t* src) {
    std::vector<float> h((size_t)t.elements());
    if (t.type == 0) {
        std::memcpy(h.data(), src, h.size() * 4);
    } else if (t.type == 30) {
        for (size_t i = 0; i < h.size(); ++i) h[i] = bf16_to_f32((uint16_t)(src[2 * i] | (src[2 * i + 1] << 8)));
    } else if (t.type == 1) {
        for (size_t i = 0; i < h.size(); ++i) h[i] = f16_to_f32((uint16_t)(src[2 * i] | (src[2 * i + 1] << 8)));
    } else if (t.type == 8 && h.size() % 32 == 0) {
        for (size_t b = 0; b < h.size() / 32; ++b) {
            const uint8_t* q = src + b * 34;
            const float d = f16_to_f32((uint16_t)(q[0] | (q[1] << 8)));
            for (int j = 0; j < 32; ++j) h[b * 32 + j] = d * (float)(int8_t)q[2 + j];
        }
    } else {
        std::fprintf(stderr, "nemochonk: %s is %s, expected F32, BF16, F16 or Q8_0\n", t.name.c_str(), t.type_name());
        std::exit(1);
    }
    float* d = nullptr;
    CK(cudaMalloc(&d, h.size() * 4));
    CK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    return d;
}

bool load_model(const std::string& path, Model& m, std::string& err) {
    try {
        m.file = std::make_shared<strata::GgufModel>(strata::GgufModel::open(path));
        const strata::GgufModel& gm = *m.file;
        const strata::GgufFile& meta = gm.meta();
        const strata::MetaValue* arch = meta.get("general.architecture");
        if (!arch || strata::model_family_from_arch(arch->s) != strata::ModelFamily::NemoChonk) {
            err = "not a nemochonk GGUF";
            return false;
        }
        auto eq = [&](const char* key, double want) {
            const strata::MetaValue* v = meta.get(std::string("nemochonk.") + key);
            if (!v || !v->is_num() || v->num() != want)
                throw std::runtime_error(std::string("unexpected ") + key);
        };
        eq("embedding_length", H);
        eq("expert_count", NE);
        eq("expert_used_count", TOPK);
        eq("moe_latent_size", LAT);
        eq("block_count", NL);
        eq("hyper_connection.count", 3);
        eq("attention.indexer.top_k", IDX_TOPK);
        eq("vocab_size", VOCAB);
        eq("attention.head_count", DSA_HEAD);
        eq("ssm.group_count", GDP_G);
        eq("ssm.state_size", GDP_D);
        eq("ssm.conv_kernel", 4);
        if (const strata::MetaValue* v = meta.get("nemochonk.attention.layer_norm_rms_epsilon")) m.eps_rms = (float)v->num();
        if (const strata::MetaValue* v = meta.get("nemochonk.attention.layer_norm_epsilon")) m.eps_ln = (float)v->num();
        if (const strata::MetaValue* v = meta.get("nemochonk.ssm.decay_min")) {
            m.decay_min = (float)v->num();
            m.has_dmin = m.decay_min < 0.f;
        }
        if (const strata::MetaValue* v = meta.get("nemochonk.expert_weights_scale")) m.expert_scale = (float)v->num();

        auto find = [&](const std::string& name, size_t& s) -> const strata::TensorInfo* {
            const strata::TensorInfo* t = gm.find(name, &s);
            if (!t) throw std::runtime_error("missing tensor: " + name);
            return t;
        };
        auto vec = [&](const std::string& name) -> const float* {
            size_t s = 0;
            const strata::TensorInfo* t = find(name, s);
            m.dense_bytes += (size_t)t->elements() * 4;
            return upload_f32(*t, gm.shard(s).tensor_data(*t));
        };
        auto mat = [&](const std::string& name) -> Mat {
            size_t s = 0;
            const strata::TensorInfo* t = find(name, s);
            if (t->shape.size() != 2) throw std::runtime_error(name + ": expected a matrix");
            Mat w;
            w.type = (int)t->type;
            w.n_in = (int)t->shape[0];
            w.n_out = (int)t->shape[1];
            if (w.type != 0 && w.type != 30 && !K::iq_supported(w.type))
                throw std::runtime_error(name + ": type " + t->type_name() + " is not supported");
            const uint64_t nb = strata::tensor_payload_bytes(*t);
            uint8_t* d = nullptr;
            CK(cudaMalloc(&d, nb));
            CK(cudaMemcpy(d, gm.shard(s).tensor_data(*t), nb, cudaMemcpyHostToDevice));
            m.dense_bytes += nb;
            w.d = d;
            return w;
        };
        auto expmat = [&](const std::string& name, int64_t rows, int64_t cols) -> ExpMat {
            size_t s = 0;
            const strata::TensorInfo* t = find(name, s);
            ExpMat e;
            e.type = (int)t->type;
            e.h = gm.shard(s).tensor_data(*t);
            if (!KC::iq256_supported(e.type))
                throw std::runtime_error(name + ": the CPU expert kernel does not take " + t->type_name());
            e.row_bytes = K::iq_row_bytes(e.type, cols);
            if (!e.row_bytes) throw std::runtime_error(name + ": bad row size");
            e.stride = (size_t)rows * e.row_bytes;
            if (t->shape.size() != 3 || (int64_t)t->shape[2] != NE)
                throw std::runtime_error(name + ": expected 512 experts");
            if ((int64_t)t->shape[0] != cols || (int64_t)t->shape[1] != rows)
                throw std::runtime_error(name + ": bad expert shape");
            return e;
        };
        auto need = [&](const Mat& w, int n_in, int n_out, const char* what) {
            if (w.n_in != n_in || w.n_out != n_out)
                throw std::runtime_error(std::string("bad shape: ") + what);
        };

        m.layers.resize(NL);
        for (int i = 0; i < NL; ++i) {
            Layer& y = m.layers[i];
            const std::string p = "blk." + std::to_string(i) + ".";
            y.attn = gm.find(p + "ssm_a.weight") ? 0 : 1;
            y.ffn = !gm.find(p + "ffn_norm.weight") ? 0 : (gm.find(p + "ffn_up.weight") ? 1 : 2);
            y.hc_attn_read = vec(p + "hc_attn_read.weight");
            y.hc_attn_write = vec(p + "hc_attn_write.weight");
            y.hc_attn_mix = vec(p + "hc_attn_mix.weight");
            y.attn_norm = vec(p + "attn_norm.weight");
            if (y.attn == 0) {
                y.wq = mat(p + "attn_q.weight");
                y.wk = mat(p + "attn_k.weight");
                y.wv = mat(p + "attn_v.weight");
                y.wg = mat(p + "attn_gate.weight");
                y.wo = mat(p + "attn_output.weight");
                y.walpha = mat(p + "ssm_alpha.weight");
                y.wbeta = mat(p + "ssm_beta.weight");
                need(y.wq, H, 3072, "attn_q");
                need(y.wk, H, 9216, "attn_k");
                need(y.wv, H, 4608, "attn_v");
                need(y.wg, H, 1536, "attn_gate");
                need(y.wo, 1536, H, "attn_output");
                need(y.walpha, H, GDP_G, "ssm_alpha");
                need(y.wbeta, H, 72, "ssm_beta");
                y.ssm_a = vec(p + "ssm_a.weight");
                y.ssm_dt = vec(p + "ssm_dt.bias");
                y.ssm_norm = vec(p + "ssm_norm.weight");
                y.conv = vec(p + "ssm_conv1d.weight");
            } else {
                y.aq = mat(p + "attn_q.weight");
                y.ak = mat(p + "attn_k.weight");
                y.av = mat(p + "attn_v.weight");
                y.ao = mat(p + "attn_output.weight");
                y.iq_k = mat(p + "indexer.attn_k.weight");
                y.iq_b = mat(p + "indexer.attn_q_b.weight");
                y.iproj = mat(p + "indexer.proj.weight");
                need(y.aq, H, 4096, "attn_q");
                need(y.ak, H, DSA_HD, "attn_k");
                need(y.av, H, DSA_HD, "attn_v");
                need(y.ao, 4096, H, "attn_output");
                need(y.iq_k, H, IDX_D, "indexer.attn_k");
                need(y.iq_b, H, IDX_D * IDX_H, "indexer.attn_q_b");
                need(y.iproj, H, IDX_H, "indexer.proj");
                y.ikn_w = vec(p + "indexer.k_norm.weight");
                y.ikn_b = vec(p + "indexer.k_norm.bias");
                y.iqn_w = vec(p + "indexer.q_norm.weight");
                y.iqn_b = vec(p + "indexer.q_norm.bias");
            }
            if (y.ffn != 0) {
                y.hc_ffn_read = vec(p + "hc_ffn_read.weight");
                y.hc_ffn_write = vec(p + "hc_ffn_write.weight");
                y.hc_ffn_mix = vec(p + "hc_ffn_mix.weight");
                y.ffn_norm = vec(p + "ffn_norm.weight");
                if (y.ffn == 1) {
                    y.ffn_up = mat(p + "ffn_up.weight");
                    y.ffn_down = mat(p + "ffn_down.weight");
                    need(y.ffn_up, H, FFD, "ffn_up");
                    need(y.ffn_down, FFD, H, "ffn_down");
                } else {
                    y.hc_moe_read = vec(p + "hc_moe_read.weight");
                    y.pre_exp_norm = vec(p + "ffn_pre_exp_norm.weight");
                    y.routed_norm = vec(p + "ffn_routed_norm.weight");
                    y.gate_inp = mat(p + "ffn_gate_inp.weight");
                    y.latent_down = mat(p + "ffn_latent_down.weight");
                    y.latent_up = mat(p + "ffn_latent_up.weight");
                    y.up_shexp = mat(p + "ffn_up_shexp.weight");
                    y.down_shexp = mat(p + "ffn_down_shexp.weight");
                    need(y.gate_inp, H, NE, "ffn_gate_inp");
                    need(y.latent_down, H, LAT, "ffn_latent_down");
                    need(y.latent_up, LAT, H, "ffn_latent_up");
                    need(y.up_shexp, H, FF, "ffn_up_shexp");
                    need(y.down_shexp, FF, H, "ffn_down_shexp");
                    y.up_exps = expmat(p + "ffn_up_exps.weight", FF, LAT);
                    y.down_exps = expmat(p + "ffn_down_exps.weight", LAT, FF);
                    size_t s = 0;
                    const strata::TensorInfo* bt = find(p + "exp_probs_b.bias", s);
                    if (bt->elements() != (uint64_t)NE || bt->type != 0)
                        throw std::runtime_error("bad exp_probs_b");
                    const uint8_t* bp = gm.shard(s).tensor_data(*bt);
                    y.bias_host.resize(NE);
                    std::memcpy(y.bias_host.data(), bp, (size_t)NE * 4);
                }
            }
        }
        m.out_norm = vec("output_norm.weight");
        m.hc_head_read = vec("hc_head_read.weight");
        m.head = mat("output.weight");
        need(m.head, H, VOCAB, "output");
        {
            size_t s = 0;
            const strata::TensorInfo* t = find("token_embd.weight", s);
            if (t->type != 30) throw std::runtime_error("expected a BF16 token_embd");
            m.embd = gm.shard(s).tensor_data(*t);
            m.embd_row = K::iq_row_bytes(30, H);
        }
        size_t ntensors = 0;
        for (size_t i = 0; i < gm.size(); ++i) ntensors += gm.shard(i).tensors().size();
        if (ntensors != 1048) throw std::runtime_error("expected the 1048-tensor Nano layout");
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

// Optional anonymous RAM backing. The default mmap already benefits from the OS file cache.
// Do not duplicate all model weights unless explicitly requested and there is sufficient available RAM.
uint64_t available_host_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof(m);
    return GlobalMemoryStatusEx(&m) ? m.ullAvailPhys : 0;
#elif defined(__linux__)
    std::ifstream f("/proc/meminfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            return std::stoull(line.substr(13)) * 1024ull;
        }
    }
    return 0;
#else
    return 0;
#endif
}

void configure_host_experts(Model& m, const std::string& policy, bool serving) {
    uint64_t bytes = 0;
    for (const Layer& l : m.layers)
        if (l.ffn == 2) bytes += (uint64_t)NE * (l.up_exps.stride + l.down_exps.stride);
    const uint64_t avail = available_host_bytes();
    // Serve on a RAM-rich desktop without page faults in the token loop.
    // Keep a larger automatic reserve than the explicit RAM override.
    const bool ram = policy == "ram" ||
        (policy == "auto" && serving && avail >= bytes && avail - bytes >= (8ull << 30));
    std::fprintf(stderr, "nemochonk: host experts %.2f GiB (%s, policy %s, available %.1f GiB)\n",
                 (double)bytes / (1ull << 30), ram ? "anonymous RAM" : "file mmap / OS page cache",
                 policy.c_str(), (double)avail / (1ull << 30));
    if (!ram) return;
    const uint64_t reserve = 4ull << 30;
    if (avail < bytes || avail - bytes < reserve)
        throw std::runtime_error("--expert-host ram requires expert bytes plus 4 GiB of available system RAM; use mmap");
    const auto start = Clock::now();
    for (Layer& l : m.layers) {
        if (l.ffn != 2) continue;
        for (ExpMat* e : {&l.up_exps, &l.down_exps}) {
            const size_t n = (size_t)NE * e->stride;
            std::unique_ptr<uint8_t[]> copy(new uint8_t[n]);
            std::memcpy(copy.get(), e->h, n);
            e->h = copy.get();
            m.host_experts.push_back(std::move(copy));
        }
    }
    std::fprintf(stderr, "nemochonk: host experts loaded to RAM in %.2f s\n", ms_since(start) / 1000.);
}

// ------------------------------------------------------------------------------------------------ engine

template <class T>
T* dalloc_t(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

// Standalone regression: exercise both launch paths, exact CPU top-k and two out-of-bounds canaries.
// Does not load model weights. Run through the native family dispatcher with --test-dsa-topk.
int test_dsa_topk() {
    constexpr int guard = 0x55555555;
    float* ds = dalloc_t<float>(8193);
    int32_t* di = dalloc_t<int32_t>(IDX_TOPK + 2);
    int32_t* dc = dalloc_t<int32_t>(1);
    int32_t* dp = dalloc_t<int32_t>(1);
    bool ok = true;
    int cases = 0;
    for (int S : {2048, 2049, 2077, 4097, 8193}) {
        for (int pattern = 0; pattern < 5; ++pattern) {
            std::vector<float> scores((size_t)S);
            uint32_t rng = 123456789u;
            for (int i = 0; i < S; ++i) {
                rng = 1664525u * rng + 1013904223u;
                if (pattern == 0) scores[i] = (float)i / 17.f;
                else if (pattern == 1) scores[i] = -(float)i / 31.f;
                else if (pattern == 2) scores[i] = (float)((int)(rng >> 16) - 32768) / 127.f;
                else if (pattern == 3) scores[i] = (float)(i % 11 - 5);
                else scores[i] = i % 2 ? -0.0f : 0.0f;
            }
            std::vector<int32_t> expected((size_t)S);
            std::iota(expected.begin(), expected.end(), 0);
            std::partial_sort(expected.begin(), expected.begin() + IDX_TOPK, expected.end(),
                              [&](int a, int b) { return scores[a] != scores[b] ? scores[a] > scores[b] : a < b; });
            expected.resize(IDX_TOPK);
            std::sort(expected.begin(), expected.end());
            const int32_t pos = S - 1;
            CK(cudaMemcpy(ds, scores.data(), (size_t)S * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dp, &pos, sizeof(pos), cudaMemcpyHostToDevice));
            for (int graph = 0; graph < 2; ++graph) {
                std::vector<int32_t> got(IDX_TOPK + 2, guard);
                CK(cudaMemcpy(di, got.data(), got.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                CK(cudaMemset(dc, 0, sizeof(int32_t)));
                if (graph) k_idx_topk_dev<<<1, 256>>>(ds, dp, di + 1, dc);
                else k_idx_topk<<<1, 256>>>(ds, S, di + 1, dc);
                CK(cudaGetLastError());
                int32_t count = 0;
                CK(cudaMemcpy(&count, dc, sizeof(count), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(got.data(), di, got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                ++cases;
                if (count != IDX_TOPK || got.front() != guard || got.back() != guard ||
                    !std::equal(expected.begin(), expected.end(), got.begin() + 1)) {
                    std::fprintf(stderr, "nemochonk: DSA top-k FAIL S=%d pattern=%d device_pos=%d count=%d\n",
                                 S, pattern, graph, count);
                    ok = false;
                }
            }
        }
    }
    // A real prompt chunk spanning the 2048 boundary: every row has a
    // different causal length and independent score buffer.
    constexpr int batch = 32, pos0 = IDX_TOPK - 16, stride = pos0 + batch;
    float* bs = dalloc_t<float>((size_t)batch * stride);
    int32_t* bi = dalloc_t<int32_t>((size_t)batch * IDX_TOPK + 2);
    int32_t* bc = dalloc_t<int32_t>(batch);
    std::vector<float> scores((size_t)batch * stride);
    for (int t = 0; t < batch; ++t)
        for (int i = 0; i < stride; ++i)
            scores[(size_t)t * stride + i] = (float)((i * (t + 3) + 17 * t) % 101 - 50);
    std::vector<int32_t> got((size_t)batch * IDX_TOPK + 2, guard), counts(batch);
    CK(cudaMemcpy(bs, scores.data(), scores.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(bi, got.data(), got.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    k_idx_select_batch<<<batch, 256>>>(bs, pos0, stride, bi + 1, bc);
    CK(cudaGetLastError());
    CK(cudaMemcpy(got.data(), bi, got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(counts.data(), bc, counts.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    if (got.front() != guard || got.back() != guard) ok = false;
    for (int t = 0; t < batch; ++t) {
        const int S = pos0 + t + 1, want = std::min(S, IDX_TOPK);
        std::vector<int32_t> expected(S);
        std::iota(expected.begin(), expected.end(), 0);
        const float* row = scores.data() + (size_t)t * stride;
        if (S > IDX_TOPK) {
            std::partial_sort(expected.begin(), expected.begin() + want, expected.end(),
                              [&](int a, int b) { return row[a] != row[b] ? row[a] > row[b] : a < b; });
            expected.resize(want);
            std::sort(expected.begin(), expected.end());
        }
        ++cases;
        if (counts[t] != want || !std::equal(expected.begin(), expected.end(),
                                             got.begin() + 1 + (size_t)t * IDX_TOPK)) {
            std::fprintf(stderr, "nemochonk: DSA batched top-k FAIL row=%d S=%d count=%d\n", t, S, counts[t]);
            ok = false;
        }
    }
    CK(cudaFree(bs)); CK(cudaFree(bi)); CK(cudaFree(bc));
    CK(cudaFree(ds));
    CK(cudaFree(di));
    CK(cudaFree(dc));
    CK(cudaFree(dp));
    std::fprintf(stderr, "nemochonk: DSA top-k %s (%d cases)\n", ok ? "PASS" : "FAIL", cases);
    return ok ? 0 : 2;
}

// Compare the two attention implementations on identical stored cache bytes, including
// partial/empty tiles, causal subsets, permuted sparse IDs and every supported KV format.
int test_dsa_attention() {
    constexpr int R = IDX_TOPK, T = 2, Q = DSA_HEAD * DSA_HD;
    std::vector<float> hk((size_t)R * DSA_HD), hv(hk.size()), hi((size_t)R * IDX_D), hq(T * Q);
    uint32_t rng = 12345;
    auto sample = [&]() { rng = rng * 1664525u + 1013904223u; return ((int)(rng >> 16) - 32768) / 32768.f; };
    for (float& z : hk) z = sample();
    for (float& z : hv) z = sample();
    for (float& z : hi) z = sample();
    for (float& z : hq) z = sample();
    float *dk = dalloc_t<float>(hk.size()), *dv = dalloc_t<float>(hv.size()), *dx = dalloc_t<float>(hi.size());
    float *dq = dalloc_t<float>(hq.size()), *old = dalloc_t<float>(hq.size()), *out = dalloc_t<float>(hq.size());
    float *part = dalloc_t<float>((size_t)T * DSA_HEAD * DSA_TILES * DSA_HD);
    float *stats = dalloc_t<float>((size_t)T * DSA_HEAD * DSA_TILES * 2);
    uint8_t *kc = dalloc_t<uint8_t>(hk.size() * sizeof(float));
    uint8_t *vc = dalloc_t<uint8_t>(hv.size() * sizeof(float));
    uint8_t *ic = dalloc_t<uint8_t>(hi.size() * sizeof(float));
    int32_t *ids = dalloc_t<int32_t>(T * R), *counts = dalloc_t<int32_t>(T), *pos = dalloc_t<int32_t>(1);
    CK(cudaMemcpy(dk, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, hi.data(), hi.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    std::vector<int32_t> hids(T * R);
    for (int i = 0; i < R; ++i) { hids[i] = i; hids[R + i] = (i * 13) % R; }
    CK(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice));
    std::vector<float> a(hq.size()), b(hq.size());
    bool ok = true;
    float worst = 0.f;
    int cases = 0;
    for (int mode = 0; mode < 5; ++mode) {
        k_dsa_append<<<R, 128>>>(dk, dv, dx, kc, vc, ic, pos, mode);
        CK(cudaGetLastError());
        for (int n : {1, 127, 256, 257, 1025, 2048}) {
            const int32_t cs[T] = {n, std::min(R, n + 1)};
            CK(cudaMemcpy(counts, cs, sizeof(cs), cudaMemcpyHostToDevice));
            k_dsa_attn<<<dim3(DSA_HEAD,T),256>>>(dq,kc,vc,ids,counts,old,mode);
            k_dsa_tile<<<dim3(DSA_HEAD,T,DSA_TILES),128>>>(dq,kc,vc,ids,counts,part,stats,mode);
            k_dsa_merge<<<dim3(DSA_HEAD,T),DSA_HD>>>(part,stats,out);
            CK(cudaGetLastError());
            CK(cudaMemcpy(a.data(), old, a.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), out, b.size() * 4, cudaMemcpyDeviceToHost));
            float err = 0.f;
            for (size_t i = 0; i < a.size(); ++i) {
                if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { err = INFINITY; break; }
                err = std::max(err, std::fabs(a[i] - b[i]));
            }
            worst = std::max(worst, err);
            ++cases;
            if (err > 1e-4f) {
                std::fprintf(stderr, "nemochonk: DSA attention FAIL mode=%d count=%d max_abs=%g\n", mode, n, err);
                ok = false;
            }
        }
    }
    for (void* p : {(void*)dk, (void*)dv, (void*)dx, (void*)dq, (void*)old, (void*)out,
                    (void*)part, (void*)stats, (void*)kc, (void*)vc, (void*)ic, (void*)ids, (void*)counts, (void*)pos})
        CK(cudaFree(p));
    std::fprintf(stderr, "nemochonk: DSA attention %s (%d cases, max_abs=%g)\n", ok ? "PASS" : "FAIL", cases, worst);
    return ok ? 0 : 2;
}

struct Sampling {
    float temperature = 0.f, top_p = 1.f, min_p = 0.f, repeat = 1.f, freq = 0.f, present = 0.f;
    int top_k = 0, last_n = 0;
    unsigned long long seed = 0;
};

// Arbitrary top-k, top-p and long penalty windows: only the uncommon path
// stages logits to the host. The order matches HotRod's shared sampler.
int sample_full_host(std::vector<float>& logits, const Sampling& p, uint64_t step,
                     const std::vector<int32_t>& hist) {
    const size_t take = p.last_n < 0 ? hist.size() : std::min(hist.size(), (size_t)p.last_n);
    if (take && (p.repeat != 1.f || p.freq != 0.f || p.present != 0.f)) {
        std::map<int32_t, int> freq;
        for (size_t i = hist.size() - take; i < hist.size(); ++i)
            if (hist[i] >= 0 && (size_t)hist[i] < logits.size()) ++freq[hist[i]];
        for (const auto& kv : freq) {
            float& x = logits[(size_t)kv.first];
            x = x <= 0.f ? x * p.repeat : x / p.repeat;
            x -= (float)kv.second * p.freq + p.present;
        }
    }
    std::vector<int> ids;
    ids.reserve(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) if (std::isfinite(logits[i])) ids.push_back((int)i);
    if (ids.empty()) return -1;
    auto better = [&](int a, int b) { return logits[a] != logits[b] ? logits[a] > logits[b] : a < b; };
    const int max_id = *std::min_element(ids.begin(), ids.end(), better);
    if (p.temperature <= 0.f || p.top_k == 1) return max_id;
    const float mx = logits[max_id];
    if (p.top_k > 0 && (size_t)p.top_k < ids.size()) {
        std::nth_element(ids.begin(), ids.begin() + p.top_k, ids.end(), better);
        ids.resize(p.top_k);
    }
    if (p.top_p < 1.f) {
        std::sort(ids.begin(), ids.end(), better);
        double sum = 0., cum = 0.;
        for (int id : ids) sum += std::exp((double)logits[id] - mx);
        size_t keep = 0;
        do {
            cum += std::exp((double)logits[ids[keep++]] - mx);
        } while (keep < ids.size() && cum < (double)p.top_p * sum);
        ids.resize(keep);
    }
    const float threshold = p.min_p > 0.f ? mx + std::log(p.min_p) : -INFINITY;
    int chosen = max_id;
    float best = -INFINITY;
    for (int id : ids) {
        if (logits[id] < threshold) continue;
        const float u = sample_uniform(p.seed, step, id);
        const float v = (logits[id] - mx) / p.temperature - std::log(-std::log(u));
        if (v > best || (v == best && id < chosen)) { best = v; chosen = id; }
    }
    return chosen;
}

// No model weights needed: prove the default path can choose beyond the
// old 64-candidate limit, and that min-p / arbitrary top-k boundaries hold.
int test_nemo_sampling() {
    std::vector<float> logits(VOCAB, -INFINITY);
    for (int i = 0; i < 256; ++i) logits[i] = 0.f;
    float* d = dalloc_t<float>(VOCAB);
    float* mx = dalloc_t<float>(kFullSampleBlocks);
    float* sc = dalloc_t<float>(kFullSampleBlocks);
    int32_t* ids = dalloc_t<int32_t>(kFullSampleBlocks);
    int32_t* out = dalloc_t<int32_t>(1);
    CK(cudaMemcpy(d, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    auto draw = [&](float minp, uint64_t step) {
        k_full_max<<<kFullSampleBlocks, 256>>>(d, mx);
        k_full_sample<<<kFullSampleBlocks, 256>>>(d, mx, sc, ids, 1.f, minp, 12345, step);
        k_full_pick<<<1, 256>>>(sc, ids, out);
        CK(cudaGetLastError());
        int32_t id = -1;
        CK(cudaMemcpy(&id, out, sizeof(id), cudaMemcpyDeviceToHost));
        return id;
    };
    bool ok = true, wide = false, host_wide = false;
    Sampling p; p.temperature = 1.f; p.top_k = 128; p.seed = 12345;
    for (int i = 0; i < 32; ++i) {
        const int id = draw(0.005f, i);
        ok &= id >= 0 && id < 256;
        wide |= id >= 64;
        const int hid = sample_full_host(logits, p, i, {});
        ok &= hid >= 0 && hid < 128;
        host_wide |= hid >= 64;
    }
    for (int i = 0; i < 256; ++i) logits[i] = i >= 100 && i < 130 ? 0.f : -3.f;
    CK(cudaMemcpy(d, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    for (int i = 0; i < 32; ++i) {
        const int id = draw(0.5f, i);
        ok &= id >= 100 && id < 130;
    }
    Sampling greedy; greedy.repeat = 2.f; greedy.last_n = -1;
    std::vector<float> tiny{5.f, 4.f, 1.f};
    ok &= sample_full_host(tiny, greedy, 0, {0}) == 1;
    CK(cudaFree(d)); CK(cudaFree(mx)); CK(cudaFree(sc)); CK(cudaFree(ids)); CK(cudaFree(out));
    ok &= wide && host_wide;
    std::fprintf(stderr, "nemochonk: full-vocab sampling %s (GPU >64=%s, host >64=%s)\n",
                 ok ? "PASS" : "FAIL", wide ? "yes" : "no", host_wide ? "yes" : "no");
    return ok ? 0 : 2;
}

// Persistent host worker: overlap the CPU's cold experts with GPU resident work
// without spawning a new OpenMP team for each layer.
struct ScopedNemoAffinity {
    KC::ThreadAffinity saved;
    explicit ScopedNemoAffinity(int core) : saved(KC::pin_current_thread(core)) {}
    ~ScopedNemoAffinity() { KC::restore_thread_affinity(saved); }
};

struct PromptCpuWorker {
    std::thread thread;
    int host_core = -1;
    std::mutex mu;
    std::condition_variable cv;
    bool stopping = false, busy = false;
    std::function<void()> job;
    std::exception_ptr error;

    void submit(std::function<void()> f) {
        if (!thread.joinable()) thread = std::thread([this] {
            KC::pin_current_thread(host_core);
            for (;;) {
                std::function<void()> task;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&] { return busy || stopping; });
                    if (!busy && stopping) break;
                    task = std::move(job);
                }
                std::exception_ptr failure;
                try { task(); } catch (...) { failure = std::current_exception(); }
                {
                    std::lock_guard<std::mutex> lk(mu);
                    error = failure;
                    busy = false;
                }
                cv.notify_all();
            }
        });
        {
            std::lock_guard<std::mutex> lk(mu);
            if (busy) throw std::runtime_error("nemochonk: overlapping CPU expert jobs");
            error = nullptr;
            job = std::move(f);
            busy = true;
        }
        cv.notify_one();
    }
    void wait() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return !busy; });
        if (error) std::rethrow_exception(error);
    }
    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stopping = true;
        }
        cv.notify_all();
        if (thread.joinable()) thread.join();
    }
    ~PromptCpuWorker() { shutdown(); }
};

// D4 MMQ (IQ and Q8_0) uses transposed groups of four Q8_1 blocks.
// Preserve the exact MMVQ int8 operands and fp16-rounded scales, including
// padding. Tensor-core accumulation can still differ; this is opt-in.
struct NemoMmqQ8Block { float d[4]; int8_t qs[128]; };
static_assert(sizeof(NemoMmqQ8Block) == 144);
__global__ void k_mmq_pack_same_q8(const K::Q8_1Block* in, const int32_t* src,
                                   NemoMmqQ8Block* out, int cols, int rows) {
    const int row = blockIdx.x, k = blockIdx.y, j = threadIdx.x;
    const int qb = 4*k + j/32;
    NemoMmqQ8Block& b = out[(size_t)k * rows + row];
    if (qb < cols/32) {
        const K::Q8_1Block& a = in[(size_t)(src ? src[row] : row) * (cols/32) + qb];
        b.qs[j] = a.qs[j%32];
        if (j%32 == 0) b.d[j/32] = __half2float(__low2half(a.ds));
    } else {
        b.qs[j] = 0;
        if (j%32 == 0) b.d[j/32] = 0.f;
    }
}

struct Engine {
    const Model* m = nullptr;
    int ctx = 8192;
    int threads = 8;
    int prefill_threads = 0; // 0 = all available physical cores
    int decode_host_core = -1;
    int chunk_max = TAUTO;   // prompt chunk rows (--chunk N, 1..TMAX)
    int chunk_capacity = TDEFAULT;   // allocated rows, independent of diagnostic chunk changes
    bool prompt_fused_q8 = false;    // reuse fused HC input blocks for large prompt batches
    bool prefill_cpu_overlap = true;
    bool fast_exact = true;
    PromptCpuWorker prompt_worker;
    std::unique_ptr<KC::ExpertPool> cpu_pool;
    bool use_hotrod_pool = true;
    KC::PoolAffinity pool_affinity = KC::PoolAffinity::Auto;
    double prompt_cpu_ms = 0;
    int kv_mode = 0;        // --kv: 0 f32 (default), 1 fp16, 2 int8, 3 q4_0, 4 k8v4 (see the KV formats block)
    bool kv_rot_k() const { return kv_mode == 3; }                  // q4_0: K rotated (and the query with it)
    bool kv_rot_q() const { return kv_mode == 3; }
    bool kv_rot_v() const { return kv_mode == 3 || kv_mode == 4; }  // q4_0 / k8v4: V rotated, output rotated back
    cudaStream_t stream = nullptr;

    // device scratch
    float *d_streams = nullptr, *d_x = nullptr, *d_rx = nullptr, *d_u = nullptr, *d_u2 = nullptr, *d_tmp = nullptr;
    // phase timers (host ms): the CPU expert pool and the GPU waits, for --bench-tg
    double stat_cpu_ms = 0, stat_sync_ms = 0;
    // Sample real prompt chunks without synchronizing each layer. Event spans
    // measure stream elapsed time (including potential host submission gaps).
    bool profile_pp = false, profile_chunk = false;
    int profile_tokens = 0;
    struct PpSpan { const char* phase; cudaEvent_t start, end; };
    std::vector<PpSpan> pp_spans;
    cudaEvent_t pp_begin() {
        if (!profile_chunk) return nullptr;
        cudaEvent_t ev = nullptr;
        CK(cudaEventCreate(&ev));
        CK(cudaEventRecord(ev, stream));
        return ev;
    }
    void pp_end(cudaEvent_t start, const char* phase) {
        if (!start) return;
        cudaEvent_t end = nullptr;
        CK(cudaEventCreate(&end));
        CK(cudaEventRecord(end, stream));
        pp_spans.push_back({phase, start, end});
    }
    void pp_report() {
        std::map<std::string, double> times;
        for (const auto& span : pp_spans) {
            float ms = 0.f;
            CK(cudaEventElapsedTime(&ms, span.start, span.end));
            times[span.phase] += ms;
            CK(cudaEventDestroy(span.start));
            CK(cudaEventDestroy(span.end));
        }
        pp_spans.clear();
        if (!profile_tokens) return;
        std::fprintf(stderr, "bench-pp profile: %d sampled tokens (stream elapsed, includes launch/host gaps)\n", profile_tokens);
        for (const auto& [phase, ms] : times)
            std::fprintf(stderr, "bench-pp profile: %-18s %8.3f ms/token\n", phase.c_str(), ms / profile_tokens);
    }
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_mix = nullptr, *d_gate = nullptr, *d_gdp = nullptr;
    float *d_alpha = nullptr, *d_beta = nullptr, *d_g = nullptr;
    float *d_dsaq = nullptr, *d_dsak = nullptr, *d_dsav = nullptr, *d_dsaout = nullptr, *d_idx = nullptr;
    float *d_iqb = nullptr, *d_iproj = nullptr, *d_router = nullptr;
    float *d_latent = nullptr, *d_combine = nullptr, *d_y = nullptr, *d_logits = nullptr, *d_q8 = nullptr;
    float* d_scores = nullptr;
    float *d_dsa_partial = nullptr, *d_dsa_stats = nullptr;
    bool split_dsa = true;
    GdpPrefill gdp_prefill = GdpPrefill::Register; // decode stays on the legacy recurrence
    PrefillKernel prefill_kernel = PrefillKernel::MMVQ;
    bool mmq_diagnostic = false; // allocate both scratch paths for parity and matrix tests
    std::unique_ptr<MMQ::Context> mmq_ctx;
    uint8_t *d_mmq_q = nullptr, *d_mmq_w = nullptr, *d_mmq_input = nullptr;
    int32_t *d_mmq_bounds = nullptr, *d_mmq_ident = nullptr, *d_mmq_src = nullptr, *d_mmq_dst = nullptr;
    int32_t *p_mmq_bounds = nullptr, *p_mmq_src = nullptr, *p_mmq_dst = nullptr;
    float* d_mmq_parts = nullptr;
    uint64_t stat_mmq_dense = 0, stat_mmq_expert = 0;
    // Per-shape probe is cached because fits() examines device configurations.
    std::map<std::tuple<int,int,int,bool>, bool> mmq_fit;
    int32_t *d_ids = nullptr, *d_counts = nullptr, *d_samp_out = nullptr, *d_hist = nullptr;
    float *d_sample_max = nullptr, *d_sample_scores = nullptr;
    int32_t* d_sample_ids = nullptr;

    // host scratch
    std::vector<float> h_streams, h_router, h_latent, h_combine, h_scores, h_logits, h_route_w;
    std::vector<int32_t> h_ids, h_counts, h_route_ids, h_hist;
    std::vector<uint32_t> h_aq, h_fq;
    std::vector<float> h_ff;

    struct GdpState {
        float *conv = nullptr, *state = nullptr;
    };
    struct DsaState {
        void *kc = nullptr, *vc = nullptr, *idxc = nullptr;   // f32, or f16 with --kv f16
    };
    std::vector<GdpState> gdp;
    std::vector<DsaState> dsa;

    // GPU expert slots: each MoE layer owns a bounded allocation (up then down, `stride` bytes apart);
    // slot_of[e] is the slot holding expert e or -1.  Filled from a STRP profile or on first use.
    struct SlotLayer {
        uint8_t* base = nullptr;
        size_t up_off = 0, dn_off = 0, stride = 0;
        std::vector<int16_t> slot_of;
        std::vector<uint8_t> ready;   // the admission copy has been ordered before the compute stream
        std::vector<int32_t> slot_expert;   // expert held by each slot (-1: none)
        std::vector<int32_t> last_use;      // token counter of the last use (LRU victim choice)
        std::vector<uint8_t> misses;        // legacy admission policy
        std::vector<uint16_t> heat;         // decaying route frequency (hits and misses)
        std::vector<uint32_t> recent_hits;  // actual GPU selections since the monitor snapshot
        int64_t last_decay = 0;
        int next = 0;
        int capacity() const { return (int)ready.size(); }
    };
    std::vector<SlotLayer> slots;
    strata::core::ExpertCache expert_arena;   // the main engine's VRAM store: every layer's slots, back to back
    std::vector<float> slot_usage;   // per (layer, expert): router picks, faded each round (the shared slot rule)
    // the main engine's RAM tier: the experts not in VRAM that are used most, kept in RAM (indexed by MoE layer)
    std::unique_ptr<strata::core::FileExpertSource> expert_source;   // the main engine's: every expert's bytes
    bool tier_on = false;                     // it also holds a RAM tier (STRATA_NEMO_RAM_TIER_GIB)
    std::vector<int> moe_index;                 // layer -> MoE layer number, -1
    std::vector<float> tier_usage;              // slot_usage in the tier's indexing
    bool usage_faded = false;                   // the slot round faded slot_usage this forward
    std::vector<char> tier_busy;                // experts the tier must not give up (a copy to VRAM is reading them)
    std::vector<uint8_t> tier_blob;
    std::string tier_profile;

    // STRATA_NEMO_LA=1: the engine's look-ahead learner (native_router.cu), here predicting two MoE layers ahead from a layer's
    // input; what it names and neither VRAM nor the RAM tier holds is asked from the drive (MADV_WILLNEED) before the layer comes
    bool la_on = false;
    float *d_la_label = nullptr, *p_la_pred = nullptr;   // p_la_pred: [MoE layers * NE] the predicted logits, by source layer
    int *d_la_res = nullptr, *p_la_res = nullptr;        // [MoE layers * NE] >= 0: on the GPU
    std::vector<uint8_t> la_named;                       // [MoE layers * NE] named by the last prediction for that layer
    std::vector<char> la_fresh;                          // p_la_pred of that source layer was written in this pass
    uint64_t stat_la_need = 0, stat_la_got = 0, stat_la_asked = 0;

    void init_look_ahead() {
        const char* v = std::getenv("STRATA_NEMO_LA");
        const int nm = (int)moe_layers.size();
        if (!v || std::string(v) != "1" || nm < 3) return;
        moe_index.assign(m->layers.size(), -1);
        for (int i = 0; i < nm; ++i) moe_index[(size_t)moe_layers[(size_t)i]] = i;
        std::string msg;
        strata::kernels::route_cfg_set_experts(NE, TOPK);
        if (!strata::kernels::route_pred_alloc(nm, NE, TOPK) || !strata::kernels::la_learn_alloc(nm, H, TOPK, false, msg)) {
            std::fprintf(stderr, "nemochonk: no look-ahead learner: %s\n", msg.c_str());
            return;
        }
        const int nd = strata::kernels::la_learn_num_dists();
        std::vector<int> vl(nm), vp(nm, 0), tgt((size_t)nm * nd, -1), ok((size_t)nm * nd, 0);
        for (int i = 0; i < nm; ++i) {
            vl[(size_t)i] = i;
            for (const int dist : {1, 2}) {
                const int di = strata::kernels::la_learn_dist_index(dist);
                if (di < 0 || i + dist >= nm) continue;
                tgt[(size_t)i * nd + di] = i + dist;
                ok[(size_t)i * nd + di] = 1;
            }
        }
        strata::kernels::la_learn_set_pairs(vl.data(), vp.data(), tgt.data(), ok.data(), nm);
        const size_t n = (size_t)nm * NE;
        d_la_label = dalloc_t<float>(NE);
        d_la_res = dalloc_t<int>(n);
        CK(cudaHostAlloc((void**)&p_la_res, n * 4, cudaHostAllocDefault));
        CK(cudaHostAlloc((void**)&p_la_pred, n * 4, cudaHostAllocDefault));
        la_named.assign(n, 0);
        la_fresh.assign((size_t)nm, 0);
        la_on = true;
        std::fprintf(stderr, "nemochonk: look-ahead learner on (%d MoE layers, reads two layers ahead)\n", nm);
    }

    // in the decode graph, after layer li's router: both distances forwarded (the first saves the input), the label taken
    void la_in_graph(int li) {
        const int nm = (int)moe_layers.size(), v = moe_index[(size_t)li];
        if (v < 0) return;
        for (const int dist : {1, 2}) {
            if (v + dist >= nm) continue;
            float* route = strata::kernels::route_pred_logits_at(dist - 1);
            mm(m->layers[(size_t)moe_layers[(size_t)(v + dist)]].gate_inp, d_rx, 1, route);
            strata::kernels::la_learn_forward_at(v, dist, d_rx, 1, stream, route);
            if (dist == 2) CK(cudaMemcpyAsync(p_la_pred + (size_t)v * NE, route, (size_t)NE * 4, cudaMemcpyDeviceToHost, stream));
        }
        k_la_label<<<(NE + 255) / 256, 256, 0, stream>>>(d_router, p_route_ids, d_la_label, NE, TOPK);
        strata::kernels::la_learn_label(v, d_la_label, 1, stream);
    }

    void la_window_begin() {
        if (!la_on) return;
        const int nm = (int)moe_layers.size();
        for (int v = 0; v < nm; ++v)
            for (int e = 0; e < NE; ++e) p_la_res[(size_t)v * NE + e] = slot_for(moe_layers[(size_t)v], e) >= 0 ? 1 : -1;
        CK(cudaMemcpyAsync(d_la_res, p_la_res, (size_t)nm * NE * 4, cudaMemcpyHostToDevice, stream));
        std::fill(la_fresh.begin(), la_fresh.end(), 0);
        strata::kernels::la_learn_pre_launch(stream);
    }

    void la_window_end() {
        if (!la_on) return;
        strata::kernels::la_learn_window_end(stream);
        strata::kernels::la_learn_post_launch(stream, d_la_res, 1);
    }

    // layer li has routed: count what the prediction had named, then act on the one for the layer after the next
    void la_routed(int li, const int32_t* routed) {
        if (!la_on) return;
        const int nm = (int)moe_layers.size(), v = moe_index[(size_t)li];
        for (int j = 0; j < TOPK; ++j) {
            const int e = routed[j];
            if (e < 0 || e >= NE || slot_for(li, e) >= 0 || (tier_on && expert_source->has_resident(v, e))) continue;
            ++stat_la_need;
            stat_la_got += la_named[(size_t)v * NE + e];
        }
        // the prediction made at layer v - 1 (finished on the stream before this router ran) is for layer v + 1
        const int t = v + 1;
        if (v < 1 || t >= nm) return;
        const int tl = moe_layers[(size_t)t];
        const Layer& L = m->layers[(size_t)tl];
        const float* z = p_la_pred + (size_t)(v - 1) * NE;
        std::pair<float, int> best[NE];
        for (int e = 0; e < NE; ++e)
            best[e] = {1.0f / (1.0f + std::exp(-z[e])) + (L.bias_host.empty() ? 0.0f : L.bias_host[(size_t)e]), e};
        std::partial_sort(best, best + TOPK, best + NE, [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; });
        std::memset(la_named.data() + (size_t)t * NE, 0, NE);
        const uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
        auto ask = [&](const uint8_t* at, size_t bytes) {
            const uintptr_t a = (uintptr_t)at & ~(page - 1);
            madvise((void*)a, (uintptr_t)at + bytes - a, MADV_WILLNEED);
        };
        for (int j = 0; j < TOPK; ++j) {
            const int e = best[j].second;
            la_named[(size_t)t * NE + e] = 1;
            if (slot_for(tl, e) >= 0 || (tier_on && expert_source->has_resident(t, e))) continue;
            ask(L.up_exps.h + (size_t)e * L.up_exps.stride, L.up_exps.stride);
            ask(L.down_exps.h + (size_t)e * L.down_exps.stride, L.down_exps.stride);
            ++stat_la_asked;
        }
    }

    // after a request: how often the tier held what the CPU needed, and the picks kept for the next start
    void tier_report() {
        if (la_on) {
            std::fprintf(stderr, "nemochonk: look-ahead had named %llu of %llu experts that missed VRAM and RAM (%.1f%%), %llu asked early\n",
                         (unsigned long long)stat_la_got, (unsigned long long)stat_la_need,
                         stat_la_need ? 100.0 * (double)stat_la_got / (double)stat_la_need : 0.0, (unsigned long long)stat_la_asked);
            stat_la_got = stat_la_need = stat_la_asked = 0;
        }
        if (!tier_on) return;
        const uint64_t n = stat_tier_hit + stat_tier_miss;
        std::fprintf(stderr, "nemochonk: RAM tier held %llu of %llu CPU experts (%.1f%%), %llu taken in\n",
                     (unsigned long long)stat_tier_hit, (unsigned long long)n, n ? 100.0 * (double)stat_tier_hit / (double)n : 0.0,
                     (unsigned long long)stat_tier_placed);
        stat_tier_hit = stat_tier_miss = stat_tier_placed = 0;
        if (!tier_profile.empty()) save_profile(tier_profile);
    }
    uint64_t stat_tier_hit = 0, stat_tier_miss = 0, stat_tier_placed = 0;
    int n_slots = 0; // uniform-equivalent budget, NOT the per-layer address bound
    size_t expert_cache_bytes() const {
        size_t bytes = 0;
        for (const auto& sl : slots) bytes += (size_t)sl.capacity() * sl.stride;
        return bytes;
    }
    int expert_slot_count() const {
        int n = 0;
        for (const auto& sl : slots) n += sl.capacity();
        return n;
    }
    // Same v2 host-timeline wire format as the other HotRod engines.
    // All timestamps are host observations, never synthetic GPU events.
    Clock::time_point timeline_base = Clock::now(), timeline_poll{}, timeline_write{};
    const uint64_t timeline_id = (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    bool timeline_enabled = false;
    std::deque<std::array<int64_t, 12>> timeline_rows;
    int64_t timeline_us() const {
        return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - timeline_base).count();
    }
    void timeline_toggle() {
        const auto now = Clock::now();
        if (now - timeline_poll < std::chrono::milliseconds(500)) return;
        timeline_poll = now;
        const char* ctl = std::getenv("STRATA_TIMELINE_CTL");
        bool on = false;
        if (ctl && *ctl) {
            std::ifstream f(ctl, std::ios::binary);
            on = f.get() == '1';
        }
        if (!on) timeline_rows.clear();
        timeline_enabled = on;
    }
    void timeline_add(int li, int jobs, int64_t doorbell, int64_t plan, int64_t end) {
        // No disk-read claims: host-resident expert execution (including quantization) is the CPU interval.
        timeline_rows.push_back({token_no, li, 1, 0, jobs, doorbell, plan, plan, plan, plan, plan, end});
    }
    void timeline_flush(bool force = false) {
        if (!timeline_enabled || timeline_rows.empty()) return;
        const char* path = std::getenv("STRATA_TIMELINE_FILE");
        if (!path || !*path) return;
        const auto now = Clock::now();
        if (!force && now - timeline_write < std::chrono::milliseconds(500)) return;
        timeline_write = now;
        const int64_t us = timeline_us();
        while (!timeline_rows.empty() && (timeline_rows.front()[11] < us - 3000000 ||
                timeline_rows.size() > 12000)) timeline_rows.pop_front();
        // Do not expose half of a decode window to the server's incremental reader.
        while (!timeline_rows.empty() && timeline_rows.front()[1] != moe_layers.front())
            timeline_rows.pop_front();
        if (timeline_rows.empty()) return;
        const std::string tmp = std::string(path) + ".nemo.tmp";
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return;
        f << "{\"v\":2,\"base_ns\":" << timeline_id << ",\"first\":" << timeline_rows.front()[0]
          << ",\"last\":" << timeline_rows.back()[0] << ",\"now_us\":" << us
          << ",\"gap\":0,\"reads\":[],\"layers\":[";
        bool first = true;
        for (const auto& row : timeline_rows) {
            if (!first) f << ',';
            first = false;
            f << '[';
            for (size_t i = 0; i < row.size(); ++i) {
                if (i) f << ',';
                f << row[i];
            }
            f << ']';
        }
        f << "]}";
        f.close();
        if (f) {
            std::error_code ec;
            std::filesystem::rename(tmp, path, ec);
        }
    }

    Clock::time_point residency_last{};
    uint64_t residency_swaps = 0;
    void write_residency(bool force = false) {
        const char* path = std::getenv("STRATA_RESIDENCY_FILE");
        if (!path || !*path) return;
        const auto now = Clock::now();
        if (!force && now - residency_last < std::chrono::seconds(2)) return;
        residency_last = now;
        std::string js = "{\"v\":1,\"time\":" + std::to_string((long long)std::time(nullptr)) +
            ",\"layers\":" + std::to_string(NL) + ",\"experts\":" + std::to_string(NE) +
            ",\"round\":" + std::to_string(token_no) + ",\"swaps\":" +
            std::to_string(residency_swaps) + ",\"quality_swaps\":0,\"rows\":[";
        int resident = 0;
        for (int li = 0; li < NL; ++li) {
            js += li ? ",\"" : "\"";
            auto& sl = slots[li];
            std::vector<uint32_t> active;
            for (int e = 0; e < NE && !sl.recent_hits.empty(); ++e) {
                const int s = sl.slot_of[e];
                if (s >= 0 && s < sl.capacity() && sl.ready[s] && sl.recent_hits[e])
                    active.push_back(sl.recent_hits[e]);
            }
            // Hot is the upper quartile of actual recent GPU selections,
            // not a lifetime admission score. Unused resident slots are idle.
            uint32_t hot = 2;
            if (!active.empty()) {
                auto q = active.begin() + (active.size() - 1) * 3 / 4;
                std::nth_element(active.begin(), q, active.end());
                hot = std::max<uint32_t>(2, *q);
            }
            for (int e = 0; e < NE; ++e) {
                const int slot = sl.slot_of.empty() ? -1 : sl.slot_of[e];
                const bool ready = slot >= 0 && slot < sl.capacity() && sl.ready[slot];
                resident += ready;
                const uint32_t hits = sl.recent_hits.empty() ? 0 : sl.recent_hits[e];
                js += !ready ? (m->layers[li].ffn == 2 && !m->host_experts.empty() ? '8' : '0')
                             : !hits ? '1' : hits < hot ? '2' : '3';
                if (!sl.recent_hits.empty()) sl.recent_hits[e] = 0;
            }
            js += '"';
        }
        js += "],\"resident\":" + std::to_string(resident) + ",\"routed_layers\":[";
        bool first = true;
        for (int li = 0; li < NL; ++li) if (m->layers[li].ffn == 2) {
            if (!first) js += ',';
            js += std::to_string(li);
            first = false;
        }
        js += "],\"slots\":[";
        for (int li = 0; li < NL; ++li) {
            if (li) js += ',';
            js += std::to_string(slots[li].capacity());
        }
        js += "]}";
        const std::string tmp = std::string(path) + ".nemo.tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) return;
            f << js;
            if (!f) return;
        }
        std::error_code ec;
        std::filesystem::rename(tmp, path, ec);
    }
    bool adaptive_cache = true;
    bool freeze_slots = false;  // diagnostic: preserve the identical resident set across parity passes
    int token_no = 0;                 // incremented per forward(); slots used this token are never evicted
    int64_t route_clock = 0;          // real token count, independent of prefill chunk size
    int previous_route_width = 0;
    void* p_null = nullptr;           // pinned nullptr for clearing a residency-table entry on eviction
    cudaEvent_t ev_slot_free = nullptr;   // recorded at the top of forward: prior tokens' graphs are done
    // Slot admissions: the main thread only queues (li, e, s); a worker thread stages the expert's bytes in
    // pinned memory and DMAs them to the slot on a second stream, so the copy overlaps the compute stream.
    // (A pageable copy from the mapped GGUF drains the compute stream and blocks the host: ~0.3 ms per expert,
    // ~5 ms/token over the first tokens while the slots fill.)  slot_of learns the slot at once; the expert is
    // used from the next token on, after drain_admissions() (top of forward) orders the copy before the stream.
    static constexpr int kAdmitStage = 4;
    cudaStream_t copy_stream = nullptr;
    uint8_t* p_stage = nullptr;
    size_t p_stage_stride = 0;
    std::thread admit_thread;
    std::mutex admit_mu;
    std::condition_variable admit_cv;
    struct AdmitReq {
        int li, e, s;
        bool evict = false;   // the slot held another expert: wait for the prior tokens' graphs before overwriting
        const uint8_t* up = nullptr;     // where its weights are read from (the RAM tier's copy, else the mapped file)
        const uint8_t* down = nullptr;
    };
    struct AdmitDone {
        int li, e, s;
        cudaEvent_t ev;   // owned by drain_admissions (the worker's staging ring uses its own event)
    };
    std::vector<cudaEvent_t> ev_retire;   // drained events, destroyed on the next drain (their copies are done)
    static constexpr int kTabRing = 8192;   // pinned (up, dn) pairs for the residency-table installs
    std::deque<AdmitReq> admit_q;
    bool admit_stop = false, admit_busy = false;
    std::vector<AdmitDone> admit_done;
    std::atomic<double> stat_admit_ms{0};
    std::atomic<uint64_t> stat_admits{0};
    double stat_route_ms = 0;
    double stat_drain_ms = 0;
    // Device-side decode routing: per MoE layer the residency table (expert -> slot up/dn pointers, null = CPU)
    // and the router bias; k_route_topk fills the grouped-expert pointer arrays and publishes the ids to pinned
    // memory with a flag, so the host runs the CPU misses without a stream sync between pre and gpu.
    std::vector<uint8_t**> d_up_tab;
    std::vector<uint8_t**> d_dn_tab;
    std::vector<float*> d_bias;
    int32_t* p_route_ids = nullptr;   // pinned: TMAX * TOPK ids (decode uses the first TOPK)
    int32_t* p_flag = nullptr;
    int32_t* p_flags = nullptr;       // pinned: one publish flag per token of a prompt chunk
    void** p_tab = nullptr;
    int p_tab_next = 0;
    bool p_tab_wrapped = false;
    float *d_parts = nullptr, *d_wts = nullptr, *d_ff = nullptr, *d_q8lat = nullptr, *d_q8ff = nullptr;
    // Prompt-chunk GPU experts: the chunk's T*10 selections grouped by expert (m distinct resident experts, up
    // to TMAX columns each): up/dn pointers, per-expert column count, activation rows (tokens for the up, compact
    // rows of d_ff/d_q8ff for the down) and destination rows in d_parts (t*10 + k).
    static constexpr int kGmCols = TLEGACY;
    void **d_gm_up = nullptr, **d_gm_dn = nullptr;
    int32_t *d_gm_ncols = nullptr, *d_gm_acol = nullptr, *d_gm_row = nullptr, *d_gm_dst = nullptr;
    void **p_gm_up = nullptr, **p_gm_dn = nullptr;
    int32_t *p_gm_ncols = nullptr, *p_gm_acol = nullptr, *p_gm_row = nullptr, *p_gm_dst = nullptr;
    int32_t* p_cpu_dst = nullptr; // pinned upload indices, distinct from in-flight GPU group metadata
    float* p_parts = nullptr;   // pinned host parts (the CPU expert pool writes here, the H2D copies read it)
    float *d_q8h = nullptr, *d_q8rx = nullptr, *d_q8c = nullptr, *d_q8sh = nullptr, *d_q8ffd = nullptr;
    void **d_up_ptrs = nullptr, **d_dn_ptrs = nullptr;
    int32_t* d_dst_row = nullptr;
    // pinned host staging for the per-layer small transfers (pageable cudaMemcpyAsync syncs the stream)
    float *p_router = nullptr, *p_latent = nullptr, *p_wts = nullptr, *p_combine = nullptr, *p_streams = nullptr;
    void **p_up = nullptr, **p_dn = nullptr;
    int32_t* p_dst = nullptr;
    int32_t *d_pos0 = nullptr, *p_pos0 = nullptr, *p_counts = nullptr, *d_ids_ident = nullptr;
    // per-layer decode graphs: layer_main (the layer up to the routed experts: attention, router, device
    // routing, shared + grouped experts) and moe_tail (combine .. hc_write).  Captured on the first decode
    // token; --no-graph turns them off.
    struct Graph {
        cudaGraphExec_t ex = nullptr;
        bool tried = false;
    };
    std::vector<Graph> g_pre, g_tail;
    // decode graph segments (one launch per MoE layer): g_seg[k] = moe_tail(prev MoE) + layers between +
    // layer_main(next MoE layer); g_seg[0] = layers 0..first MoE; g_seg[nseg] = last tail + trailing layers
    std::vector<Graph> g_seg;
    std::vector<Graph> g_seg_long;   // the same segments past IDX_TOPK (DSA layers select with the indexer)
    std::vector<int> moe_layers;
    // The attention input projections of a layer (q, k, v, gate / aq, ak, av, iq_k) share n_in = H, so when their
    // quant types match they run in one launch over the concatenated rows (iq_mmvq_shared_x): device arrays of the
    // weight and output pointers, the first row of each matrix and its output stride.
    struct AttnMerge {
        bool ok = false;
        int type = -1, n_mat = 0, total_rows = 0, mask = 0;
        void** d_w = nullptr;
        void** d_y = nullptr;
        int32_t* d_woff = nullptr;
        int32_t* d_nout = nullptr;
    };
    std::vector<std::vector<AttnMerge>> attn_merge;
    bool use_graph = true;
    bool skip_cpu = false;   // --bench-no-cpu: decode timing with the CPU miss work left out (diagnostic)
    std::vector<uint32_t> counts;  // [NL * NE] routing counts (--expert-profile-save)
    std::vector<int32_t> h_cpu_ids;
    // slot hit/miss counters for --bench-tg
    uint64_t stat_hit = 0, stat_miss = 0;

    std::vector<int32_t> live;  // the tokens whose state the engine holds
    int pos = 0;
    bool held_logits_valid = false;
    // One host checkpoint of the most recent completed prompt. DSA KV rows
    // are append-only until reset; only GDP recurrent state and logits need copying.
    std::vector<int32_t> prompt_checkpoint_ids;
    std::vector<float> prompt_checkpoint_data;

    void init(const Model& model, int ctx_, int threads_, int capacity) {
        if (capacity < 1 || capacity > TMAX) throw std::runtime_error("nemochonk: invalid prompt capacity");
        chunk_capacity = capacity;
        m = &model;
        ctx = ctx_;
        const auto topo = KC::detect_cpu_topology(true, KC::PoolAffinity::All);
        const int physical = topo.host_core >= 0 ? 1 + (int)topo.worker_cores.size() :
            std::max(1, (int)std::thread::hardware_concurrency());
        const int p = topo.is_hybrid ? std::max(1, std::min(physical, topo.p_cores)) : physical;
        const int decode_cap = pool_affinity == KC::PoolAffinity::All ? physical : p;
        const int prompt_cap = pool_affinity == KC::PoolAffinity::PCores ? p : physical;
        threads = std::max(1, std::min(threads_, decode_cap));
        prefill_threads = prefill_threads > 0 ? std::min(prefill_threads, prompt_cap) : prompt_cap;
        decode_host_core = topo.host_core;
        prompt_worker.host_core = topo.host_core;
        // One pool, two phase-specific participation limits; no competing teams.
        const int pool_threads = std::max(threads, prefill_threads);
        if (use_hotrod_pool && pool_threads > 1) {
            cpu_pool = std::make_unique<KC::ExpertPool>(pool_threads - 1, true, true, KC::PoolAffinity::All);
            std::fprintf(stderr, "nemochonk: HotRod CPU pool %d pinned workers + host (P=%d E=%d), prefill=%d decode=%d\n",
                         cpu_pool->workers(), cpu_pool->p_cores(), cpu_pool->e_cores(), prefill_threads, threads);
        }
        CK(cudaStreamCreate(&stream));
        if (mmq_diagnostic || prefill_kernel != PrefillKernel::MMVQ) {
            if (!MMQ::built()) throw std::runtime_error("--prefill-kernel mmq requires the HotRod MMQ build");
            mmq_ctx = std::make_unique<MMQ::Context>();
        }
        d_streams = dalloc_t<float>((size_t)capacity * 3 * H);
        d_x = dalloc_t<float>((size_t)capacity * H);
        d_rx = dalloc_t<float>((size_t)capacity * H);
        d_u = dalloc_t<float>((size_t)capacity * H);
        d_u2 = dalloc_t<float>((size_t)capacity * H);
        d_tmp = dalloc_t<float>((size_t)capacity * H);
        d_q = dalloc_t<float>((size_t)capacity * H);
        d_k = dalloc_t<float>((size_t)capacity * 9216);
        d_v = dalloc_t<float>((size_t)capacity * 4608);
        d_mix = dalloc_t<float>((size_t)capacity * GDP_CH);
        d_gate = dalloc_t<float>((size_t)capacity * 1536);
        d_gdp = dalloc_t<float>((size_t)capacity * 1536);
        d_alpha = dalloc_t<float>((size_t)capacity * GDP_G);
        d_beta = dalloc_t<float>((size_t)capacity * 72);
        d_g = dalloc_t<float>((size_t)capacity * GDP_G);
        d_dsaq = dalloc_t<float>((size_t)capacity * 4096);
        d_dsak = dalloc_t<float>((size_t)capacity * DSA_HD);
        d_dsav = dalloc_t<float>((size_t)capacity * DSA_HD);
        d_dsaout = dalloc_t<float>((size_t)capacity * 4096);
        d_idx = dalloc_t<float>((size_t)capacity * IDX_D);
        d_iqb = dalloc_t<float>((size_t)capacity * IDX_D * IDX_H);
        d_iproj = dalloc_t<float>((size_t)capacity * IDX_H);
        d_router = dalloc_t<float>((size_t)capacity * NE);
        d_latent = dalloc_t<float>((size_t)capacity * LAT);
        d_combine = dalloc_t<float>((size_t)capacity * LAT);
        d_y = dalloc_t<float>((size_t)capacity * FFD);
        d_logits = dalloc_t<float>(VOCAB);
        d_q8 = dalloc_t<float>(kQ8Bytes / 4);
        d_scores = dalloc_t<float>((size_t)capacity * ctx);
        const bool expert_scratch = mmq_diagnostic || expert_mmq(prefill_kernel);
        if (mmq_ctx) {
            size_t qbytes = MMQ::q8_bytes(capacity, FFD);
            if (expert_scratch) {
                qbytes = std::max(qbytes, MMQ::q8_bytes(capacity * TOPK, FF));
                size_t wbytes = 0;
                for (const Layer& l : m->layers) if (l.ffn == 2)
                    wbytes = std::max(wbytes, std::max(l.up_exps.stride, l.down_exps.stride));
                d_mmq_w = dalloc_t<uint8_t>(wbytes * MMQ::kGatherGroupMax + MMQ::kSlotGuard);
                d_mmq_src = dalloc_t<int32_t>(capacity * TOPK);
                d_mmq_dst = dalloc_t<int32_t>(capacity * TOPK);
                d_mmq_parts = dalloc_t<float>((size_t)capacity * TOPK * LAT);
            }
            d_mmq_q = dalloc_t<uint8_t>(qbytes);
            if (mmq_diagnostic || prefill_kernel == PrefillKernel::SameQ8)
                d_mmq_input = dalloc_t<uint8_t>((size_t)capacity * (FFD/32) * sizeof(K::Q8_1Block));
            d_mmq_bounds = dalloc_t<int32_t>(expert_scratch ? 2 * capacity * TOPK + 2 : 2);
            const int ident_rows = expert_scratch ? capacity * TOPK : capacity;
            d_mmq_ident = dalloc_t<int32_t>(ident_rows);
            MMQ::iota(d_mmq_ident, ident_rows, stream);
        }
        if (split_dsa) {
            d_dsa_partial = dalloc_t<float>((size_t)capacity * DSA_HEAD * DSA_TILES * DSA_HD);
            d_dsa_stats = dalloc_t<float>((size_t)capacity * DSA_HEAD * DSA_TILES * 2);
        }
        d_ids = dalloc_t<int32_t>((size_t)capacity * IDX_TOPK);
        d_counts = dalloc_t<int32_t>(capacity);
        d_samp_out = dalloc_t<int32_t>(1);
        d_sample_max = dalloc_t<float>(kFullSampleBlocks);
        d_sample_scores = dalloc_t<float>(kFullSampleBlocks);
        d_sample_ids = dalloc_t<int32_t>(kFullSampleBlocks);
        d_hist = dalloc_t<int32_t>(kHistMax);

        h_streams.resize((size_t)capacity * 3 * H);
        h_router.resize((size_t)capacity * NE);
        h_latent.resize((size_t)capacity * LAT);
        h_combine.resize((size_t)capacity * LAT);
        h_scores.resize(ctx);
        h_logits.resize(VOCAB);
        h_route_w.resize((size_t)capacity * TOPK);
        h_ids.resize((size_t)capacity * IDX_TOPK);
        h_counts.resize(capacity);
        h_route_ids.resize((size_t)capacity * TOPK);
        h_hist.resize(kHistMax);
        h_aq.resize((size_t)capacity * TOPK * (LAT / 256) * 73);
        h_fq.resize((size_t)capacity * TOPK * (FF / 256) * 73);
        h_ff.resize((size_t)capacity * TOPK * FF);
        h_cpu_ids.resize((size_t)capacity * TOPK);
        counts.assign((size_t)NL * NE, 0);
        d_parts = dalloc_t<float>((size_t)capacity * TOPK * LAT);
        d_wts = dalloc_t<float>((size_t)capacity * TOPK);
        d_ff = dalloc_t<float>((size_t)capacity * TOPK * FF);
        // prompt chunks (T up to capacity) quantize T rows into each of these: size every one for capacity rows
        d_q8lat = dalloc_t<float>((size_t)capacity * (LAT / 32) * 36 / 4 + 8);
        d_q8ff = dalloc_t<float>((size_t)capacity * TOPK * (FF / 32) * 36 / 4 + 8);
        d_q8h = dalloc_t<float>((size_t)capacity * (H / 32) * 36 / 4 + 8);
        d_q8rx = dalloc_t<float>((size_t)capacity * (H / 32) * 36 / 4 + 8);
        d_q8c = dalloc_t<float>((size_t)capacity * (LAT / 32) * 36 / 4 + 8);
        d_q8sh = dalloc_t<float>((size_t)capacity * (FF / 32) * 36 / 4 + 8);
        d_q8ffd = dalloc_t<float>((size_t)capacity * (FFD / 32) * 36 / 4 + 8);
        d_up_ptrs = dalloc_t<void*>((size_t)TOPK);
        d_dn_ptrs = dalloc_t<void*>((size_t)TOPK);
        d_dst_row = dalloc_t<int32_t>((size_t)TOPK);
        auto pin = [](size_t bytes) -> void* {
            void* p = nullptr;
            CK(cudaHostAlloc(&p, bytes, cudaHostAllocDefault));
            return p;
        };
        if (expert_scratch) {
            p_mmq_bounds = (int32_t*)pin((2 * capacity * TOPK + 2) * sizeof(int32_t));
            p_mmq_src = (int32_t*)pin(capacity * TOPK * sizeof(int32_t));
            p_mmq_dst = (int32_t*)pin(capacity * TOPK * sizeof(int32_t));
        }
        p_router = (float*)pin((size_t)capacity * NE * 4);
        p_latent = (float*)pin((size_t)capacity * LAT * 4);
        p_wts = (float*)pin((size_t)capacity * TOPK * 4);
        p_combine = (float*)pin((size_t)capacity * LAT * 4);
        p_parts = (float*)pin((size_t)capacity * TOPK * LAT * 4);
        p_cpu_dst = (int32_t*)pin((size_t)capacity * TOPK * sizeof(int32_t));
        {
            const size_t gm = (size_t)capacity * TOPK;
            d_gm_up = dalloc_t<void*>(gm);
            d_gm_dn = dalloc_t<void*>(gm);
            d_gm_ncols = dalloc_t<int32_t>(gm);
            d_gm_acol = dalloc_t<int32_t>(gm * kGmCols);
            d_gm_row = dalloc_t<int32_t>(gm * kGmCols);
            d_gm_dst = dalloc_t<int32_t>(gm * kGmCols);
            p_gm_up = (void**)pin(gm * sizeof(void*));
            p_gm_dn = (void**)pin(gm * sizeof(void*));
            p_gm_ncols = (int32_t*)pin(gm * 4);
            p_gm_acol = (int32_t*)pin(gm * kGmCols * 4);
            p_gm_row = (int32_t*)pin(gm * kGmCols * 4);
            p_gm_dst = (int32_t*)pin(gm * kGmCols * 4);
        }
        p_streams = (float*)pin((size_t)capacity * 3 * H * 4);
        p_up = (void**)pin((size_t)TOPK * sizeof(void*));
        p_dn = (void**)pin((size_t)TOPK * sizeof(void*));
        p_dst = (int32_t*)pin((size_t)TOPK * 4);
        p_pos0 = (int32_t*)pin(4);
        p_counts = (int32_t*)pin(4);
        d_pos0 = dalloc_t<int32_t>(1);
        d_ids_ident = dalloc_t<int32_t>(IDX_TOPK);
        {
            std::vector<int32_t> id((size_t)IDX_TOPK);
            std::iota(id.begin(), id.end(), 0);
            CK(cudaMemcpy(d_ids_ident, id.data(), (size_t)IDX_TOPK * 4, cudaMemcpyHostToDevice));
        }
        g_pre.assign(NL, Graph{});
        g_tail.assign(NL, Graph{});
        for (int i = 0; i < NL; ++i)
            if (m->layers[i].ffn == 2) moe_layers.push_back(i);
        g_seg.assign(moe_layers.size() + 1, Graph{});
        g_seg_long.assign(moe_layers.size() + 1, Graph{});
        CK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&ev_slot_free, cudaEventDisableTiming));
        p_null = pin(sizeof(void*));
        *(void**)p_null = nullptr;
        {
            size_t maxs = 0;
            for (const Layer& L : m->layers)
                if (L.ffn == 2) maxs = std::max(maxs, align256(L.up_exps.stride) + align256(L.down_exps.stride));
            p_stage_stride = align256(maxs);
            if (p_stage_stride) p_stage = (uint8_t*)pin((size_t)kAdmitStage * p_stage_stride);
        }
        admit_thread = std::thread([this] { admit_worker(); });
        // device-side decode routing: residency tables (all null at first), router biases, pinned flag/ids
        d_up_tab.resize(NL, nullptr);
        d_dn_tab.resize(NL, nullptr);
        d_bias.resize(NL, nullptr);
        for (int i = 0; i < NL; ++i) {
            d_up_tab[i] = dalloc_t<uint8_t*>((size_t)NE);
            d_dn_tab[i] = dalloc_t<uint8_t*>((size_t)NE);
            d_bias[i] = dalloc_t<float>((size_t)NE);
            if (!m->layers[i].bias_host.empty())
                CK(cudaMemcpy(d_bias[i], m->layers[i].bias_host.data(), (size_t)NE * 4, cudaMemcpyHostToDevice));
        }
        {
            std::vector<int32_t> dst((size_t)TOPK);
            std::iota(dst.begin(), dst.end(), 0);
            CK(cudaMemcpy(d_dst_row, dst.data(), (size_t)TOPK * 4, cudaMemcpyHostToDevice));
        }
        p_route_ids = (int32_t*)pin((size_t)capacity * TOPK * 4);
        p_flag = (int32_t*)pin(4);
        p_flags = (int32_t*)pin((size_t)capacity * 4);
        p_tab = (void**)pin((size_t)2 * kTabRing * sizeof(void*));
        *p_flag = 0;
        for (int k = 0; k < capacity * TOPK; ++k) p_route_ids[k] = -1;
        for (int k = 0; k < capacity; ++k) p_flags[k] = 0;
        // the attention input projections that can share one launch (same type, n_in = H, i-quant split kernel)
        attn_merge.resize(NL);
        for (int li = 0; li < NL; ++li) {
            const Layer& L = m->layers[li];
            const Mat* ms[4];
            float* ys[4];
            if (L.attn == 0) {
                ms[0] = &L.wq; ms[1] = &L.wk; ms[2] = &L.wv; ms[3] = &L.wg;
                ys[0] = d_q; ys[1] = d_k; ys[2] = d_v; ys[3] = d_gate;
            } else {
                ms[0] = &L.aq; ms[1] = &L.ak; ms[2] = &L.av; ms[3] = &L.iq_k;
                ys[0] = d_dsaq; ys[1] = d_dsak; ys[2] = d_dsav; ys[3] = d_idx;
            }
            int used = 0;
            for (int first = 0; first < 4; ++first) {
                if (used & (1 << first)) continue;
                const int type = ms[first]->type;
                if (!K::iq_split_supported(type) || ms[first]->n_in != H) continue;
                int mask = 0, n = 0, off = 0;
                void* hw[4];
                int32_t hoff[4], hnout[4], which[4];
                for (int i = first; i < 4; ++i) {
                    if ((used & (1 << i)) || ms[i]->type != type || ms[i]->n_in != H || ms[i]->n_out <= 0)
                        continue;
                    which[n] = i;
                    hw[n] = const_cast<uint8_t*>(ms[i]->d);
                    hoff[n] = off;
                    hnout[n] = ms[i]->n_out;
                    off += ms[i]->n_out;
                    ++n;
                    mask |= 1 << i;
                }
                if (n < 2) continue;
                used |= mask;
                AttnMerge am;
                am.ok = true;
                am.type = type;
                am.n_mat = n;
                am.total_rows = off;
                am.mask = mask;
                // Immutable output pointer tables, one per exact <=8-column
                // microbatch. No per-layer host transfer or graph update.
                const int batches = (capacity + TLEGACY - 1) / TLEGACY;
                std::vector<void*> hy((size_t)batches * n);
                for (int b = 0; b < batches; ++b)
                    for (int i = 0; i < n; ++i)
                        hy[(size_t)b * n + i] = ys[which[i]] + (size_t)b * TLEGACY * hnout[i];
                am.d_w = dalloc_t<void*>(n);
                am.d_y = dalloc_t<void*>(hy.size());
                am.d_woff = dalloc_t<int32_t>(n);
                am.d_nout = dalloc_t<int32_t>(n);
                CK(cudaMemcpy(am.d_w, hw, n * sizeof(void*), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(am.d_y, hy.data(), hy.size() * sizeof(void*), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(am.d_woff, hoff, n * sizeof(int32_t), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(am.d_nout, hnout, n * sizeof(int32_t), cudaMemcpyHostToDevice));
                attn_merge[li].push_back(am);
            }
        }

        gdp.resize(NL);
        dsa.resize(NL);
        for (int i = 0; i < NL; ++i) {
            if (m->layers[i].attn == 0) {
                gdp[i].conv = dalloc_t<float>(GDP_CH * 3);
                gdp[i].state = dalloc_t<float>((size_t)GDP_G * 64 * GDP_D);
            } else {
                dsa[i].kc = dalloc_t<uint8_t>((size_t)ctx * kv_row_bytes(kv_mode, false));
                dsa[i].vc = dalloc_t<uint8_t>((size_t)ctx * kv_row_bytes(kv_mode, true));
                dsa[i].idxc = dalloc_t<uint8_t>((size_t)ctx * idx_row_bytes(kv_mode));
            }
        }
    }

    static size_t align256(size_t v) { return (v + 255) / 256 * 256; }

    // GPU expert slots per MoE layer: size after dense weights and KV, respecting the configured reserve.
    void init_slots(int want, int reserve_mib, double expert_vram_gib,
                    const std::vector<uint32_t>& profile_counts, bool weighted) {
        slots.assign(NL, SlotLayer{});
        int nmoe = 0;
        size_t per_round = 0;
        for (int i = 0; i < NL; ++i) {
            const Layer& L = m->layers[i];
            if (L.ffn != 2) continue;
            ++nmoe;
            const size_t us = align256(L.up_exps.stride), ds = align256(L.down_exps.stride);
            slots[i].up_off = 0;
            slots[i].dn_off = us;
            slots[i].stride = us + ds;
            per_round += slots[i].stride;
            slots[i].slot_of.assign(NE, -1);
        }
        int S = want;
        size_t freeb = 0, totalb = 0;
        CK(cudaMemGetInfo(&freeb, &totalb));
        const size_t reserve = size_t(reserve_mib) << 20;
        size_t avail = freeb > reserve ? freeb - reserve : 0;
        if (expert_vram_gib >= 0.0)
            avail = (size_t)std::min<double>((double)avail, expert_vram_gib * (1ull << 30));
        const int capacity = per_round ? (int)std::min<size_t>(NE, avail / per_round) : 0;
        if (S < 0) S = capacity;
        if (S > capacity) {
            std::fprintf(stderr, "nemochonk: expert-cache: requested %d slots per layer, %d fit with %d MiB reserved\n",
                         S, capacity, reserve_mib);
            S = capacity;
        }
        n_slots = S;
        if (S == 0) return;
        std::vector<int> layer_slots(NL, 0);
        for (int i = 0; i < NL; ++i)
            if (slots[i].stride) layer_slots[i] = S;
        if (weighted && want < 0 && profile_counts.size() == (size_t)NL * NE) {
            // Reallocate the SAME uniform-equivalent budget, not more VRAM.
            // Reserve half the uniform capacity for every layer and cap the
            // profile allocation at twice uniform to limit overfitting.
            // Optimize marginal observed expert accesses per byte.
            const size_t budget = (size_t)S * per_round;
            size_t used = 0;
            const int floor = std::max(1, S / 2), ceiling = std::min(NE, S * 2);
            std::vector<std::vector<uint32_t>> ranked(NL);
            uint64_t total = 0, uniform_hits = 0;
            for (int i = 0; i < NL; ++i) {
                if (!slots[i].stride) continue;
                const auto first = profile_counts.begin() + (size_t)i * NE;
                auto& c = ranked[i];
                c.assign(first, first + NE);
                std::sort(c.begin(), c.end(), std::greater<uint32_t>());
                total += std::accumulate(c.begin(), c.end(), uint64_t{0});
                uniform_hits += std::accumulate(c.begin(), c.begin() + S, uint64_t{0});
                // An unsampled layer keeps its full uniform reservation.
                layer_slots[i] = c[0] ? floor : S;
                used += (size_t)layer_slots[i] * slots[i].stride;
            }
            for (;;) {
                int best = -1;
                double score = -1.0;
                for (int i = 0; i < NL; ++i) {
                    if (ranked[i].empty() || layer_slots[i] >= (ranked[i][0] ? ceiling : S) ||
                        slots[i].stride > budget - used) continue;
                    const double marginal = (double)ranked[i][layer_slots[i]] / slots[i].stride;
                    // Prefer returning unused capacity towards uniform over
                    // allocating extra zero-count slots to one layer.
                    if (marginal > score || (marginal == score && best >= 0 && layer_slots[i] < layer_slots[best])) {
                        best = i;
                        score = marginal;
                    }
                }
                if (best < 0) break;
                ++layer_slots[best];
                used += slots[best].stride;
            }
            uint64_t weighted_hits = 0;
            int lo = NE, hi = 0, sum = 0;
            for (int i = 0; i < NL; ++i) {
                if (!slots[i].stride) continue;
                lo = std::min(lo, layer_slots[i]); hi = std::max(hi, layer_slots[i]);
                sum += layer_slots[i];
                weighted_hits += std::accumulate(ranked[i].begin(), ranked[i].begin() + layer_slots[i], uint64_t{0});
            }
            // Different slot byte sizes make the marginal greedy allocation
            // approximate. Never use a plan worse on its source profile.
            if (weighted_hits < uniform_hits || !total) {
                for (int i = 0; i < NL; ++i)
                    if (slots[i].stride) layer_slots[i] = S;
                std::fprintf(stderr, "nemochonk: profile layout: uniform fallback\n");
            } else {
                std::fprintf(stderr, "nemochonk: profile layout: %d..%d slots/layer (total %d, %.1f MiB), "
                             "profile coverage %.2f%% -> %.2f%%\n", lo, hi, sum, (double)used / (1 << 20),
                             100.0 * uniform_hits / total, 100.0 * weighted_hits / total);
            }
        }
        std::vector<int64_t> arena_slots;
        std::vector<int32_t> first_slot(NL, 0);
        for (int i = 0; i < NL; ++i) {
            first_slot[i] = (int32_t)arena_slots.size();
            arena_slots.insert(arena_slots.end(), (size_t)layer_slots[i], (int64_t)slots[i].stride);
        }
        std::string arena_err;
        if (!expert_arena.open_sized(arena_slots, NL, NE, arena_err))
            throw std::runtime_error("nemochonk: expert cache: " + arena_err);
        for (int i = 0; i < NL; ++i) {
            const int cap = layer_slots[i];
            if (!cap) continue;
            SlotLayer& sl = slots[i];
            sl.ready.assign((size_t)cap, 0);
            sl.slot_expert.assign((size_t)cap, -1);
            sl.last_use.assign((size_t)cap, -1);
            sl.misses.assign(NE, 0);
            sl.heat.assign(NE, 0);
            sl.recent_hits.assign(NE, 0);
            sl.base = expert_arena.device_slot(first_slot[i]);   // align256 strides: slot s is at base + s * stride
        }
    }

    // The slot holding expert e of layer li, admitting it when there is a free slot or (from its second miss) by
    // evicting the least recently used slot not touched by the current token; -1 = compute on the CPU (also for the
    // token that admits it: its copy is still in flight, see admit_worker).
    // Protect all current routes before admitting any misses: a graph may already hold their pointers.
    void protect_routes(int li, const int32_t* ids, int n) {
        SlotLayer& sl = slots[li];
        if (!sl.base) return;
        // STRATA_NEMO_ROUTE_LOG=FILE: every routed set (token, layer, expert ids), for replaying slot rules offline
        static std::FILE* route_log = [] { const char* f = std::getenv("STRATA_NEMO_ROUTE_LOG"); return f && *f ? std::fopen(f, "a") : nullptr; }();
        if (route_log) {
            std::fprintf(route_log, "%d %d %d", token_no, li, n);
            for (int k = 0; k < n; ++k) std::fprintf(route_log, " %d", ids[k]);
            std::fputc('\n', route_log);
            std::fflush(route_log);
        }
        for (int k = 0; k < n; ++k) {
            if (ids[k] < 0 || ids[k] >= NE)
                throw std::runtime_error("nemochonk: router expert id out of range");
            const int slot = sl.slot_of[(size_t)ids[k]];
            if (slot >= 0 && sl.ready[(size_t)slot]) sl.last_use[(size_t)slot] = token_no;
            if (slot_usage.empty()) slot_usage.assign(slots.size() * (size_t)NE, 0.0f);
            slot_usage[(size_t)li * NE + ids[k]] += 1.0f;
        }
    }

    // One round of the slot rule Qwen uses (strata/core/expert_choose.hpp), between forwards.
    // the slot rule in use: STRATA_NEMO_SLOT_RULE=lombalo / STRATA_NEMO_SWAP_EVERY=N set the start, the tuner may change it
    bool rule_own = [] { const char* v = std::getenv("STRATA_NEMO_SLOT_RULE"); return v && std::string(v) == "lombalo"; }();
    int rule_every = [] { const char* v = std::getenv("STRATA_NEMO_SWAP_EVERY"); return v && std::atoi(v) > 0 ? std::atoi(v) : 4; }();
    float rule_memory = strata::core::kExpertMemory;

    // STRATA_NEMO_TUNE=1: the engine's online tuner (online_tuner.hpp) compares the rules on the tokens it is writing and keeps
    // what is measurably faster; STRATA_NEMO_TUNE_STATE=FILE carries it over to the next start
    std::unique_ptr<strata::core::OnlineTuner> tuner;
    std::string tuner_path;

    void init_tuner() {
        const char* v = std::getenv("STRATA_NEMO_TUNE");
        if (!v || std::string(v) != "1" || !adaptive_cache) return;
        strata::core::TunerConfig c;
        c.block = 128;   // a changed rule needs tokens before the slots show it
        c.stay_settled = true;   // it tests until nothing wins, then leaves the rule alone
        tuner = std::make_unique<strata::core::OnlineTuner>(c);
        tuner->add_knob("slot_rule_own", {0, 1}, rule_own ? 1 : 0);
        tuner->add_knob("swap_every", {1, 2, 4, 8}, 2);
        tuner->add_knob("memory", {0.7, 0.9, 0.97, 0.99}, 1);
        if (const char* f = std::getenv("STRATA_NEMO_TUNE_STATE")) tuner_path = f;
        if (!tuner_path.empty()) {
            std::ifstream in(tuner_path);
            if (in) {
                std::stringstream text;
                text << in.rdbuf();
                tuner->load(text.str());
            }
        }
        tuner_apply();
        std::fprintf(stderr, "nemochonk: tuner on: slot rule, swap interval and memory are compared while writing\n");
    }

    void tuner_apply() {
        rule_own = tuner->value(0) != 0;
        rule_every = (int)tuner->value(1);
        rule_memory = (float)tuner->value(2);
        // only the settings of the rule in use are worth a test
        const bool own = tuner->knob(0).levels[(size_t)tuner->knob(0).cur] != 0;
        tuner->set_on(1, own);
        tuner->set_on(2, !own);
    }

    // one written token and the time it took
    void tuner_token(double ms) {
        if (!tuner) return;
        tuner->window(ms, 1);
        tuner_apply();
        for (const std::string& e : tuner->take_events()) std::fprintf(stderr, "nemochonk: tuner: %s\n", e.c_str());
        tuner_keep();
    }

    // written whenever it changes (a test finished, a value was adopted, it settled): a stop loses at most the test in progress
    std::string tuner_saved;
    void tuner_keep() {
        if (!tuner || tuner_path.empty()) return;
        std::string text = tuner->save();
        if (text == tuner_saved) return;
        const std::string part = tuner_path + ".tmp";
        std::ofstream(part, std::ios::trunc) << text;
        if (std::rename(part.c_str(), tuner_path.c_str()) == 0) tuner_saved = std::move(text);
    }

    void tuner_report() {
        if (!tuner) return;
        std::fprintf(stderr, "nemochonk: tuner: %lld tests, %lld adopted; in use: %s, swap every %d, memory %.2f\n",
                     (long long)tuner->tests(), (long long)tuner->adoptions(),
                     tuner->knob(0).levels[(size_t)tuner->knob(0).cur] != 0 ? "lombalo's rule" : "the shared rule",
                     (int)tuner->knob(1).levels[(size_t)tuner->knob(1).cur], tuner->knob(2).levels[(size_t)tuner->knob(2).cur]);
        tuner_keep();
    }

    void rebalance_shared() {
        struct Pick { float gain; int32_t layer, in, out; };
        std::vector<Pick> picks;
        std::vector<std::pair<float, int32_t>> cand, vict;
        if (slot_usage.empty()) return;
        for (const int li : moe_layers) {
            SlotLayer& sl = slots[li];
            if (!sl.base || sl.next < sl.capacity()) continue;
            cand.clear();
            vict.clear();
            const float* u = slot_usage.data() + (size_t)li * NE;
            for (int e = 0; e < NE; ++e) {
                const int at = sl.slot_of[(size_t)e];
                if (at < 0) { if (u[e] >= strata::core::kExpertMinUse) cand.emplace_back(u[e], e); }
                else if (sl.ready[(size_t)at]) vict.emplace_back(u[e], e);   // a copy in flight keeps its slot
            }
            strata::core::pair_expert_swaps(cand, vict, strata::core::kExpertMinGain, li, picks);
        }
        strata::core::order_expert_swaps(picks);
        int budget;
        {
            std::lock_guard<std::mutex> lock(admit_mu);
            budget = strata::core::kExpertMaxSwaps - (int)(admit_q.size() + admit_done.size()) - (admit_busy ? 1 : 0);
        }
        for (const Pick& w : picks) {
            if (budget-- <= 0) break;
            SlotLayer& sl = slots[w.layer];
            const int at = sl.slot_of[(size_t)w.out];
            sl.slot_of[(size_t)w.out] = -1;
            sl.recent_hits[(size_t)w.out] = 0;
            CK(cudaMemcpyAsync(d_up_tab[w.layer] + w.out, p_null, sizeof(void*), cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(d_dn_tab[w.layer] + w.out, p_null, sizeof(void*), cudaMemcpyHostToDevice, stream));
            enqueue_slot(w.layer, w.in, at, true);
        }
        for (float& v : slot_usage) v *= rule_memory;
        usage_faded = true;
    }

    int slot_for(int li, int e) {
        SlotLayer& sl = slots[li];
        if (!sl.base) return -1;
        if (e < 0 || e >= NE) throw std::runtime_error("nemochonk: router expert id out of range");
        if (adaptive_cache) {
            constexpr int decay_tokens = 256;
            const int64_t epochs = (route_clock - sl.last_decay) / decay_tokens;
            if (epochs) {
                const int shift = (int)std::min<int64_t>(epochs, 16);
                for (auto& h : sl.heat) h = (uint16_t)(h >> shift);
                sl.last_decay += epochs * decay_tokens;
            }
            auto& h = sl.heat[(size_t)e];
            if (h < 65535) ++h;
        }
        const int s = sl.slot_of[(size_t)e];
        if (s >= 0) {
            if (s >= sl.capacity() || sl.slot_expert[(size_t)s] != e)
                throw std::runtime_error("nemochonk: inconsistent expert residency mapping");
            if (sl.ready[(size_t)s]) {
                sl.last_use[(size_t)s] = token_no;
                auto& recent = sl.recent_hits[(size_t)e];
                if (recent != UINT32_MAX) ++recent;
                return s;
            }
            return -1;   // in flight: the token runs it on the CPU
        }
        if (freeze_slots) return -1;
        const uint8_t mc = sl.misses[(size_t)e] < 255 ? (uint8_t)(sl.misses[(size_t)e] + 1) : 255;
        sl.misses[(size_t)e] = mc;
        int ns = -1;
        bool evict = false;
        if (sl.next < sl.capacity()) {
            ns = sl.next++;
        } else if (!adaptive_cache && mc >= 2) {
            // Prefer colder residents; hysteresis and a per-pass DMA cap avoid lifetime-miss LRU churn.
            // All current routes and in-flight copies remain protected by the existing eviction rules.
            int best = -1, best_use = token_no;
            int best_heat = 65536;
            for (int k = 0; k < sl.capacity(); ++k) {
                if (!sl.ready[(size_t)k] || sl.last_use[(size_t)k] >= token_no) continue;
                const int heat = 0;
                if (heat > best_heat || (heat == best_heat && sl.last_use[(size_t)k] >= best_use)) continue;
                best_use = sl.last_use[(size_t)k];
                best_heat = heat;
                best = k;
            }
            if (best >= 0) {
                ns = best;
                evict = true;
                const int old = sl.slot_expert[(size_t)best];
                if (old >= 0) {
                    sl.slot_of[(size_t)old] = -1;
                    // clear the device residency entry of the evicted expert before the next route kernel
                    CK(cudaMemcpyAsync(d_up_tab[li] + old, p_null, sizeof(void*), cudaMemcpyHostToDevice, stream));
                    CK(cudaMemcpyAsync(d_dn_tab[li] + old, p_null, sizeof(void*), cudaMemcpyHostToDevice, stream));
                }
            }
        }
        if (ns < 0) return -1;
        enqueue_slot(li, e, ns, evict);
        return -1;
    }

    void enqueue_slot(int li, int e, int ns, bool evict) {
        residency_swaps += evict;
        SlotLayer& sl = slots[li];
        sl.slot_of[(size_t)e] = (int16_t)ns;
        sl.slot_expert[(size_t)ns] = e;
        sl.ready[(size_t)ns] = 0;
        sl.recent_hits[(size_t)e] = 0;
        sl.last_use[(size_t)ns] = token_no;
        {
            std::lock_guard<std::mutex> lk(admit_mu);
            const Layer& L = m->layers[(size_t)li];
            (void)L;
            const uint8_t* up = nullptr;
            const uint8_t* down = nullptr;
            expert_at(li, e, up, down);
            admit_q.push_back(AdmitReq{li, e, ns, evict, up, down});
        }
        admit_cv.notify_one();
    }

    // Rebalance between forwards, when the previous layer's complete route
    // histogram is known and no current route holds a pointer. Unlike online
    // first-miss admission, hot candidates compete against *all* residents,
    // including those used in the preceding prompt chunk. DMA is still
    // asynchronous and pending routes run on CPU. Preserve a bounded copy budget.
    void rebalance_adaptive() {
        if (!adaptive_cache || freeze_slots || previous_route_width <= 0) return;
        // STRATA_NEMO_SLOT_RULE=lombalo: this engine's own rule below instead of the shared one
        if (!rule_own) { rebalance_shared(); return; }
        if (!tier_on)   // nothing else fades the shared rule's counts while this rule runs, and the tuner may switch back
            for (float& v : slot_usage) v *= rule_memory;
        // STRATA_NEMO_SWAP_EVERY=N: while writing, rebalance every Nth token (default 4)
        if (previous_route_width == 1 && token_no % rule_every != 0) return;
        const int max_swaps = previous_route_width == 1 ? 1 : 2;
        int budget = previous_route_width == 1 ? 4 : 12;
        {
            std::lock_guard<std::mutex> lock(admit_mu);
            const int pending = (int)(admit_q.size() + admit_done.size()) + (admit_busy ? 1 : 0);
            budget = std::min(budget, std::max(0, 24 - pending));
        }
        const int layers = (int)moe_layers.size();
        for (int j = 0; j < layers && budget > 0; ++j) {
            const int li = moe_layers[(token_no % layers + j) % layers];
            auto& sl = slots[li];
            if (!sl.base || sl.next < sl.capacity()) continue;
            for (int pass = 0; pass < max_swaps && budget > 0; ++pass) {
                int candidate = -1, victim = -1;
                for (int e = 0; e < NE; ++e) {
                    if (sl.slot_of[e] >= 0 || sl.heat[e] < 4) continue;
                    if (candidate < 0 || sl.heat[e] > sl.heat[candidate] ||
                        (sl.heat[e] == sl.heat[candidate] && counts[(size_t)li * NE + e] >
                            counts[(size_t)li * NE + candidate])) candidate = e;
                }
                if (candidate < 0) break;
                for (int s = 0; s < sl.capacity(); ++s) {
                    if (!sl.ready[s]) continue;
                    const int old = sl.slot_expert[s];
                    if (old < 0) continue;
                    if (victim < 0 || sl.heat[old] < sl.heat[sl.slot_expert[victim]] ||
                        (sl.heat[old] == sl.heat[sl.slot_expert[victim]] && sl.last_use[s] < sl.last_use[victim]))
                        victim = s;
                }
                if (victim < 0) break;
                const int old = sl.slot_expert[victim];
                // Hysteresis limits transfers for nearly equal frequencies.
                const int cold = sl.heat[old];
                if ((int)sl.heat[candidate] < cold + std::max(4, cold / 3)) break;
                sl.slot_of[old] = -1;
                sl.recent_hits[old] = 0;
                CK(cudaMemcpyAsync(d_up_tab[li] + old, p_null, sizeof(void*), cudaMemcpyHostToDevice, stream));
                CK(cudaMemcpyAsync(d_dn_tab[li] + old, p_null, sizeof(void*), cudaMemcpyHostToDevice, stream));
                enqueue_slot(li, candidate, victim, true);
                --budget;
            }
        }
    }

    // During cold prompt reading, admit the most requested missing experts
    // first instead of filling VRAM in token order. No in-use slot is evicted
    // here; all newly queued routes still run on the CPU until the next drain.
    void prime_prompt_slots(int li, const int32_t* ids, int n) {
        SlotLayer& sl = slots[li];
        if (!adaptive_cache || freeze_slots || !sl.base || sl.next >= sl.capacity()) return;
        int freq[NE] = {};
        for (int k = 0; k < n; ++k) {
            const int e = ids[k]; // protect_routes has already validated IDs
            if (sl.slot_of[(size_t)e] < 0) ++freq[e];
        }
        std::vector<int> order;
        for (int e = 0; e < NE; ++e)
            if (freq[e]) order.push_back(e);
        const int take = std::min((int)order.size(), sl.capacity() - sl.next);
        std::partial_sort(order.begin(), order.begin() + take, order.end(),
            [&](int a, int b) { return freq[a] != freq[b] ? freq[a] > freq[b] : a < b; });
        for (int k = 0; k < take; ++k)
            enqueue_slot(li, order[k], sl.next++, false);
    }

    void admit_worker() {
        cudaEvent_t stage_ev[kAdmitStage] = {};
        int next = 0;
        for (;;) {
            AdmitReq r;
            {
                std::unique_lock<std::mutex> lk(admit_mu);
                admit_cv.wait(lk, [&] { return !admit_q.empty() || admit_stop; });
                if (admit_q.empty()) break;   // admit_stop
                r = admit_q.front();
                admit_q.pop_front();
                admit_busy = true;
            }
            const Layer& L = m->layers[r.li];
            SlotLayer& sl = slots[r.li];
            const size_t ub = L.up_exps.stride, db = L.down_exps.stride;
            const size_t ub_a = align256(ub);
            const int b = next;
            next = (next + 1) % kAdmitStage;
            const auto c0 = Clock::now();
            if (stage_ev[b]) {
                CK(cudaEventSynchronize(stage_ev[b]));
                CK(cudaEventDestroy(stage_ev[b]));
                stage_ev[b] = nullptr;
            }
            uint8_t* st = p_stage + (size_t)b * p_stage_stride;
            std::memcpy(st, r.up, ub);
            std::memset(st + ub, 0, ub_a - ub);
            std::memcpy(st + ub_a, r.down, db);
            std::memset(st + ub_a + db, 0, sl.stride - ub_a - db);
            uint8_t* dst = sl.base + (size_t)r.s * sl.stride;
            // an evicted slot may still be read by the prior tokens' graphs: start the copy after them
            if (r.evict) CK(cudaStreamWaitEvent(copy_stream, ev_slot_free));
            CK(cudaMemcpyAsync(dst, st, sl.stride, cudaMemcpyHostToDevice, copy_stream));
            // two events on the same copy_stream: the worker's own (to know when staging slot b is free) and
            // the one handed to drain_admissions (which orders the compute stream and owns its lifetime)
            cudaEvent_t ev = nullptr;
            CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
            CK(cudaEventRecord(ev, copy_stream));
            CK(cudaEventCreateWithFlags(&stage_ev[b], cudaEventDisableTiming));
            CK(cudaEventRecord(stage_ev[b], copy_stream));
            stat_admit_ms += ms_since(c0);
            stat_admits += 1;
            {
                std::lock_guard<std::mutex> lk(admit_mu);
                admit_done.push_back(AdmitDone{r.li, r.e, r.s, ev});
                admit_busy = false;
            }
            admit_cv.notify_all();
        }
        for (int b = 0; b < kAdmitStage; ++b)
            if (stage_ev[b]) CK(cudaEventDestroy(stage_ev[b]));
    }

    // Admissions that have completed since the last call: order their copy before the compute stream and teach
    // the device residency table the slot, so the next route kernel sees it.  Non-blocking: a chunk that queues
    // hundreds of admissions (the first prompt) never waits for the worker; the experts whose copies are still in
    // flight run on the CPU (slot_for returns -1 until the slot is ready).
    void drain_admissions() {
        // marks the point before this token's graphs: an admission that overwrites an evicted slot waits on it,
        // so the prior tokens' graphs (the last users of that slot) are done
        CK(cudaEventRecord(ev_slot_free, stream));
        for (cudaEvent_t e : ev_retire) CK(cudaEventDestroy(e));
        ev_retire.clear();
        std::vector<AdmitDone> done;
        {
            std::lock_guard<std::mutex> lk(admit_mu);
            done.swap(admit_done);
        }
        std::vector<AdmitDone> pending;
        for (const AdmitDone& a : done) {
            // An enqueued DMA is not a completed DMA. Pending experts continue on the CPU.
            const cudaError_t state = cudaEventQuery(a.ev);
            if (state == cudaErrorNotReady) {
                pending.push_back(a);
                continue;
            }
            CK(state);
            CK(cudaStreamWaitEvent(stream, a.ev));
            SlotLayer& sl = slots[a.li];
            if (a.s < 0 || a.s >= sl.capacity() || a.e < 0 || a.e >= NE ||
                sl.slot_of[(size_t)a.e] != a.s || sl.slot_expert[(size_t)a.s] != a.e)
                throw std::runtime_error("nemochonk: stale expert admission");
            uint8_t* base = sl.base + (size_t)a.s * sl.stride;
            // A large warm profile can publish more than kTabRing entries. Never
            // overwrite pinned source pointers while an earlier H2D is outstanding.
            if (p_tab_next == 0 && p_tab_wrapped) CK(cudaStreamSynchronize(stream));
            const int t = p_tab_next;
            p_tab_next = (p_tab_next + 1) % kTabRing;
            if (p_tab_next == 0) p_tab_wrapped = true;
            p_tab[2 * t + 0] = base + slots[a.li].up_off;
            p_tab[2 * t + 1] = base + slots[a.li].dn_off;
            CK(cudaMemcpyAsync(d_up_tab[a.li] + a.e, &p_tab[2 * t + 0], sizeof(void*), cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(d_dn_tab[a.li] + a.e, &p_tab[2 * t + 1], sizeof(void*), cudaMemcpyHostToDevice, stream));
            slots[a.li].ready[(size_t)a.s] = 1;
            ev_retire.push_back(a.ev);
        }
        if (!pending.empty()) {
            std::lock_guard<std::mutex> lk(admit_mu);
            admit_done.insert(admit_done.end(), pending.begin(), pending.end());
        }
    }

    // Explicit warmup/profile load only: wait for all queued admission copies, then install them.
    void finish_admissions() {
        {
            std::unique_lock<std::mutex> lk(admit_mu);
            admit_cv.wait(lk, [&] { return admit_q.empty() && !admit_busy; });
        }
        CK(cudaStreamSynchronize(copy_stream));
        drain_admissions();
        CK(cudaStreamSynchronize(stream));
    }

    // Wait for the route kernel's flag (written before the grouped-expert launch, so the host wakes while the
    // GPU is still busy); the timeout falls back to a stream sync so a failed launch cannot hang the process.
    void route_wait() {
        const auto t0 = Clock::now();
        int spins = 0;
        while (*(volatile int32_t*)p_flag == 0) {
            if ((++spins & 0x3ff) == 0 && ms_since(t0) > 200.0) {
                CK(cudaStreamSynchronize(stream));
                if (*(volatile int32_t*)p_flag == 0)
                    throw std::runtime_error("nemochonk: the decode routing kernel did not publish its ids");
                break;
            }
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
            __builtin_ia32_pause();
#endif
        }
        std::atomic_thread_fence(std::memory_order_acquire);
    }

    // The same spin for a prompt chunk: every token's route block publishes its own flag.
    void route_wait_t(int T) {
        const auto t0 = Clock::now();
        int spins = 0;
        for (;;) {
            bool all = true;
            for (int t = 0; t < T; ++t)
                if (((volatile int32_t*)p_flags)[t] == 0) {
                    all = false;
                    break;
                }
            if (all) break;
            if ((++spins & 0x3ff) == 0 && ms_since(t0) > 200.0) {
                CK(cudaStreamSynchronize(stream));
                bool ok = true;
                for (int t = 0; t < T; ++t)
                    if (((volatile int32_t*)p_flags)[t] == 0) ok = false;
                if (!ok) throw std::runtime_error("nemochonk: the prompt routing kernel did not publish its ids");
                break;
            }
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
            __builtin_ia32_pause();
#endif
        }
        std::atomic_thread_fence(std::memory_order_acquire);
    }

    ~Engine() {
        prompt_worker.shutdown();
        if (admit_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(admit_mu);
                admit_stop = true;
            }
            admit_cv.notify_all();
            admit_thread.join();
        }
    }

    // STRP v1 (the reference decoder's format: "STRP", {1, 40, 512, n, n}, n pairs (block, expert), counts[40*512]):
    // Read once before slot sizing; separate profile parsing from GPU staging.
    static bool read_profile(const std::string& path, std::vector<uint32_t>& cnt, std::string& err) {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            err = "cannot open profile " + path;
            return false;
        }
        char magic[4];
        uint32_t hdr[5];
        f.read(magic, 4);
        f.read(reinterpret_cast<char*>(hdr), sizeof hdr);
        if (!f || std::memcmp(magic, "STRP", 4) != 0 || hdr[0] != 1 || hdr[1] != (uint32_t)NL ||
            hdr[2] != (uint32_t)NE || hdr[4] > hdr[3] || hdr[3] > (uint32_t)(NL * NE)) {
            err = "bad STRP profile: " + path;
            return false;
        }
        f.seekg(24 + (std::streamoff)hdr[3] * 4);
        cnt.assign((size_t)NL * NE, 0);
        f.read(reinterpret_cast<char*>(cnt.data()), (std::streamsize)cnt.size() * 4);
        if (!f) {
            err = "truncated STRP profile: " + path;
            return false;
        }
        return true;
    }

    void warm_profile(const std::vector<uint32_t>& cnt) {
        // Prior observations must survive a restart and the next short warm
        // request. Bound prior weight to 2048 tokens/layer; adapt thereafter.
        for (int i = 0; i < NL; ++i) {
            const Layer& L = m->layers[i];
            if (L.ffn != 2 || !slots[i].base) continue;
            const uint32_t* c = cnt.data() + (size_t)i * NE;
            const uint64_t sum = std::accumulate(c, c + NE, uint64_t{0});
            if (sum) {
                for (int ex = 0; ex < NE; ++ex) {
                    counts[(size_t)i * NE + ex] = (uint32_t)std::max<uint64_t>(c[ex] ? 1 : 0,
                        std::min<uint64_t>(c[ex], (uint64_t)c[ex] * (2048 * TOPK) / sum));
                    // Calibrate the initial estimate to the 256-token decay window.
                    slots[i].heat[ex] = (uint16_t)std::min<uint64_t>(65534,
                        (uint64_t)c[ex] * (256 * TOPK) / sum);
                }
            }
            std::vector<int> order(NE);
            std::iota(order.begin(), order.end(), 0);
            const int take = slots[i].capacity();
            std::partial_sort(order.begin(), order.begin() + take, order.end(),
                              [&](int a, int b) { return c[a] != c[b] ? c[a] > c[b] : a < b; });
            for (int k = 0; k < take; ++k) {
                if (c[order[k]] == 0) break;
                enqueue_slot(i, order[k], slots[i].next++, false);
            }
        }
    }

    bool save_profile(const std::string& path) {
        std::vector<int> order;
        for (int i = 0; i < NL * NE; ++i)
            if (counts[(size_t)i]) order.push_back(i);
        // An idle launch/unload must not destroy a previously trained profile.
        if (order.empty()) return true;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return counts[(size_t)a] > counts[(size_t)b]; });
        {
            const std::string dir = path.find('/') == std::string::npos ? std::string()
                                   : path.substr(0, path.find_last_of('/'));
            if (!dir.empty()) {
                std::error_code ec;
                std::filesystem::create_directories(dir, ec);
            }
        }
        const std::string temp = path + ".nemo.tmp";
        std::ofstream f(temp, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        const uint32_t n = (uint32_t)order.size(), hdr[] = {1, (uint32_t)NL, (uint32_t)NE, n, n};
        f.write("STRP", 4);
        f.write(reinterpret_cast<const char*>(hdr), sizeof hdr);
        for (int i : order) {
            const uint16_t pair[] = {(uint16_t)(i / NE), (uint16_t)(i % NE)};
            f.write(reinterpret_cast<const char*>(pair), sizeof pair);
        }
        f.write(reinterpret_cast<const char*>(counts.data()), (std::streamsize)counts.size() * 4);
        f.close();
        if (!f) return false;
        std::error_code ec;
        std::filesystem::rename(temp, path, ec);
        if (ec) {
            std::error_code ignored;
            std::filesystem::remove(temp, ignored);
        }
        return !ec;
    }

    void clear_decode_graphs() {
        CK(cudaStreamSynchronize(stream));
        for (auto* set : {&g_seg, &g_seg_long})
            for (auto& g : *set) {
                if (g.ex) CK(cudaGraphExecDestroy(g.ex));
                g = Graph{};
            }
    }

    void reset() {
        for (int i = 0; i < NL; ++i) {
            if (gdp[i].conv) {
                CK(cudaMemsetAsync(gdp[i].conv, 0, GDP_CH * 3 * 4, stream));
                CK(cudaMemsetAsync(gdp[i].state, 0, (size_t)GDP_G * 64 * GDP_D * 4, stream));
            }
        }
        CK(cudaStreamSynchronize(stream));
        pos = 0;
        held_logits_valid = false;
        prompt_checkpoint_ids.clear();
        live.clear();
    }

    bool can_mmq(int type, int rows, int cols, bool guarded = false) {
        if (!mmq_ctx || cols % 256 || rows < 128 || rows % 128) return false;
        const auto key = std::make_tuple(type, rows, cols, guarded);
        auto it = mmq_fit.find(key);
        if (it == mmq_fit.end()) {
            const bool ok = MMQ::supported(type) && !MMQ::fp4_activations(type) && MMQ::fits(type, rows) &&
                MMQ::overread_bytes(type, cols) <= (guarded ? MMQ::kSlotGuard : 0);
            it = mmq_fit.emplace(key, ok).first;
        }
        return it->second;
    }

    void pack_mmq_q8(const void* in, const int32_t* src, int cols, int rows) {
        if (rows <= 0) return;
        k_mmq_pack_same_q8<<<dim3(rows, ((cols+511)/512)*4), 128, 0, stream>>>(
            (const K::Q8_1Block*)in, src, (NemoMmqQ8Block*)d_mmq_q, cols, rows);
    }

    bool mm_prompt(const Mat& w, const float* x, int ncols, float* y, bool ffn, const void* input_q8 = nullptr) {
        if (!dense_mmq(prefill_kernel, w.type, ffn) || ncols < 16 || w.n_in > FFD || !can_mmq(w.type, w.n_out, w.n_in)) return false;
        if (prefill_kernel == PrefillKernel::SameQ8) {
            if (!input_q8) {
                K::quantize_q8_1_rows(x, ncols, w.n_in, d_mmq_input, stream);
                input_q8 = d_mmq_input;
            }
            pack_mmq_q8(input_q8, nullptr, w.n_in, ncols);
        } else MMQ::quantize(x, nullptr, d_mmq_q, w.type, w.n_in, w.n_in, ncols, stream);
        k_mmq_dense_bounds<<<1, 1, 0, stream>>>(d_mmq_bounds, ncols);
        MMQ::Product p;
        p.w = w.d;
        p.type = w.type;
        p.w_rows = w.n_out; p.w_cols = w.n_in;
        p.expert_bytes = mat_bytes(w); p.n = 1;
        p.xq = d_mmq_q; p.bounds = d_mmq_bounds; p.ids = d_mmq_ident;
        p.total_rows = p.max_rows = ncols; p.dst = y; p.ld_dst = w.n_out;
        mmq_ctx->run(p, stream);
        ++stat_mmq_dense;
        return true;
    }

    // The exact legacy kernels never see more than eight columns, even in a 32-row prompt.
    void mm(const Mat& w, const float* x, int ncols, float* y, bool ffn = false) {
        if (mm_prompt(w, x, ncols, y, ffn)) return;
        if (fast_exact && w.type == 0) {
            const float* weights = reinterpret_cast<const float*>(w.d);
            for (int c = 0; c < ncols; c += 16) {
                const int n = std::min(16, ncols - c);
                const float* xx = x + (size_t)c * w.n_in;
                float* yy = y + (size_t)c * w.n_out;
                if (n == 1) k_f32mm_wide<1><<<w.n_out, 256, 0, stream>>>(weights, xx, yy, w.n_in, w.n_out, n);
                else if (n <= 8) k_f32mm_wide<8><<<w.n_out, 256, 0, stream>>>(weights, xx, yy, w.n_in, w.n_out, n);
                else k_f32mm_wide<16><<<w.n_out, 256, 0, stream>>>(weights, xx, yy, w.n_in, w.n_out, n);
            }
            return;
        }
        for (int c = 0; c < ncols; c += TLEGACY) {
            const int n = std::min(TLEGACY, ncols - c);
            const float* xx = x + (size_t)c * w.n_in;
            float* yy = y + (size_t)c * w.n_out;
            if (w.type == 0) {
                k_f32mm<<<w.n_out, 256, 0, stream>>>(reinterpret_cast<const float*>(w.d), xx, yy, w.n_in, w.n_out, n);
            } else if (w.type == 30) {
                K::bf16_gemv_fp32_mmvf_multi(xx, w.n_in, reinterpret_cast<const uint16_t*>(w.d), yy, w.n_out,
                                             w.n_in, w.n_out, n, stream);
            } else {
                K::quantize_q8_1_rows(xx, n, w.n_in, d_q8, stream);
                K::iq_mmvq(w.type, w.d, d_q8, yy, w.n_in, w.n_out, n, stream);
            }
        }
    }

    void quant(const float* x, int n_in, int ncols, void* dst) { K::quantize_q8_1_rows(x, ncols, n_in, dst, stream); }
    void mm_q(const Mat& w, const float* x, const void* xq8, int ncols, float* y, bool ffn = false) {
        if (w.type == 0 || w.type == 30) {
            mm(w, x, ncols, y, ffn);
            return;
        }
        if (mm_prompt(w, x, ncols, y, ffn, xq8)) return;
        for (int c = 0; c < ncols; c += TLEGACY) {
            const int n = std::min(TLEGACY, ncols - c);
            const uint8_t* q = (const uint8_t*)xq8 + (size_t)c * (w.n_in / 32) * 36;
            K::iq_mmvq(w.type, w.d, q, y + (size_t)c * w.n_out, w.n_in, w.n_out, n, stream);
        }
    }

    void hc_read(const float* r, const float* w, float* out, int T) {
        k_hc_read<<<T, 256, 0, stream>>>(d_streams, r, w, out, H, m->eps_rms);
    }

    // hc_read + the q8_1 blocks of the result (out goes to `q8`): one launch instead of hc_read + quant
    void hc_read_q8(const float* r, const float* w, float* out, void* q8, int T) {
        k_hc_read_q8<<<T, 256, 0, stream>>>(d_streams, r, w, out, (K::Q8_1Block*)q8, H, m->eps_rms);
    }

    void hc_write(const float* mix, const float* w, const float* u, int T) {
        k_hc_write<<<T, 256, 0, stream>>>(d_streams, mix, w, u, H);
    }

    // The attention input projections (q, k, v, gate / aq, ak, av, iq_k) in one launch when their types match
    // (AttnMerge); false = the caller runs them separately.
    bool attn_proj_merged(int li, int T) {
        const auto& groups = attn_merge[li];
        if (groups.empty()) return false;
        // Retain the original diagnostic path; don't replace explicit MMQ.
        if (!fast_exact && (groups.size() != 1 || groups[0].mask != 15 || T > TLEGACY)) return false;
        if (T > TLEGACY && prefill_kernel != PrefillKernel::MMVQ) return false;
        int mask = 0;
        for (const AttnMerge& am : groups) {
            mask |= am.mask;
            for (int c = 0; c < T; c += TLEGACY) {
                const int n = std::min(TLEGACY, T - c);
                const uint8_t* q = (const uint8_t*)d_q8h + (size_t)c * (H / 32) * 36;
                K::iq_mmvq_shared_x(am.type, reinterpret_cast<const void* const*>(am.d_w), am.d_woff, am.d_nout,
                    reinterpret_cast<float* const*>(am.d_y + (size_t)(c / TLEGACY) * am.n_mat),
                    am.n_mat, q, H, am.total_rows, n, stream);
            }
        }
        const Layer& L = m->layers[li];
        const Mat* ms[4];
        float* ys[4];
        if (L.attn == 0) {
            ms[0] = &L.wq; ms[1] = &L.wk; ms[2] = &L.wv; ms[3] = &L.wg;
            ys[0] = d_q; ys[1] = d_k; ys[2] = d_v; ys[3] = d_gate;
        } else {
            ms[0] = &L.aq; ms[1] = &L.ak; ms[2] = &L.av; ms[3] = &L.iq_k;
            ys[0] = d_dsaq; ys[1] = d_dsak; ys[2] = d_dsav; ys[3] = d_idx;
        }
        for (int i = 0; i < 4; ++i)
            if (!(mask & (1 << i))) mm_q(*ms[i], d_x, d_q8h, T, ys[i]);
        return true;
    }

    void gdp_layer(const Layer& L, int li, int T, bool x_q8_ready = false) {
        const auto proj_span = pp_begin();
        if (!x_q8_ready) quant(d_x, H, T, d_q8h);
        if (!attn_proj_merged(li, T)) {
            mm_q(L.wq, d_x, d_q8h, T, d_q);
            mm_q(L.wk, d_x, d_q8h, T, d_k);
            mm_q(L.wv, d_x, d_q8h, T, d_v);
            mm_q(L.wg, d_x, d_q8h, T, d_gate);
        }
        mm(L.walpha, d_x, T, d_alpha);
        mm(L.wbeta, d_x, T, d_beta);
        pp_end(proj_span, "GDP input projections");
        const auto conv_span = pp_begin();
        k_gdp_gb_conv<<<(GDP_CH + 255) / 256, 256, 0, stream>>>(d_q, d_k, d_v, L.conv, gdp[li].conv, d_mix, d_alpha,
                                                                d_beta, L.ssm_dt, L.ssm_a, d_g, d_beta, T, m->decay_min,
                                                                m->has_dmin ? 1 : 0);
        pp_end(conv_span, "GDP convolution");
        const auto rec_span = pp_begin();
        if ((T > 1 && gdp_prefill == GdpPrefill::Register) || (T == 1 && fast_exact)) {
            // d_alpha is no longer needed after the convolution and fits qscale.
            k_gdp_prenorm<<<dim3(GDP_G, T), 64, 0, stream>>>(d_mix, d_alpha);
            k_gdp_register<<<dim3(GDP_G, 2), 32, 0, stream>>>(d_mix, d_g, d_beta, d_gate, d_alpha,
                                                             gdp[li].state, d_gdp, T);
            k_gdp_rms<<<dim3(GDP_G, T), 64, 0, stream>>>(d_gdp, L.ssm_norm, m->eps_rms);
        } else if (T > 1 && gdp_prefill == GdpPrefill::Tiled) {
            k_gdp<16><<<dim3(GDP_G, 4), 64, 0, stream>>>(d_mix, d_g, d_beta, d_gate, L.ssm_norm,
                                                              gdp[li].state, d_gdp, T, m->eps_rms);
            k_gdp_rms<<<dim3(GDP_G, T), 64, 0, stream>>>(d_gdp, L.ssm_norm, m->eps_rms);
        } else {
            k_gdp<64><<<GDP_G, 64, 0, stream>>>(d_mix, d_g, d_beta, d_gate, L.ssm_norm,
                                                      gdp[li].state, d_gdp, T, m->eps_rms);
        }
        pp_end(rec_span, "GDP recurrence");
        const auto out_span = pp_begin();
        mm(L.wo, d_gdp, T, d_u);
        pp_end(out_span, "GDP output projection");
    }

    void dsa_attention(int li, int T, const int32_t* ids) {
        if (split_dsa) {
            k_dsa_tile<<<dim3(DSA_HEAD, T, DSA_TILES), 128, 0, stream>>>(
                d_dsaq, dsa[li].kc, dsa[li].vc, ids, d_counts, d_dsa_partial, d_dsa_stats, kv_mode);
            k_dsa_merge<<<dim3(DSA_HEAD, T), DSA_HD, 0, stream>>>(d_dsa_partial, d_dsa_stats, d_dsaout);
        } else {
            k_dsa_attn<<<dim3(DSA_HEAD, T), 256, 0, stream>>>(
                d_dsaq, dsa[li].kc, dsa[li].vc, ids, d_counts, d_dsaout, kv_mode);
        }
    }

    void dsa_layer(const Layer& L, int li, int T, int pos0, bool x_q8_ready = false) {
        if (!x_q8_ready) quant(d_x, H, T, d_q8h);
        if (!attn_proj_merged(li, T)) {
            mm_q(L.aq, d_x, d_q8h, T, d_dsaq);
            mm_q(L.ak, d_x, d_q8h, T, d_dsak);
            mm_q(L.av, d_x, d_q8h, T, d_dsav);
            mm_q(L.iq_k, d_x, d_q8h, T, d_idx);
        }
        k_ln<<<T, 256, 0, stream>>>(d_idx, L.ikn_w, L.ikn_b, d_idx, IDX_D, m->eps_ln);
        if (kv_rot_k()) K::fwht256_cuda(d_dsak, d_dsak, T, stream);
        if (kv_rot_v()) K::fwht256_cuda(d_dsav, d_dsav, T, stream);
        k_dsa_append<<<T, 128, 0, stream>>>(d_dsak, d_dsav, d_idx, dsa[li].kc, dsa[li].vc, dsa[li].idxc, d_pos0,
                                            kv_mode);
        // the selected cells of every token are chosen on the device (no host sync): the cached positions while
        // pos < IDX_TOPK, the indexer's top-IDX_TOPK by score above it
        if (pos0 + T > IDX_TOPK) {
            k_ln<<<T, 256, 0, stream>>>(d_x, L.iqn_w, L.iqn_b, d_tmp, H, m->eps_ln);
            mm(L.iq_b, d_tmp, T, d_iqb);
            mm(L.iproj, d_x, T, d_iproj);
            k_idx_scores_batch<<<dim3((pos0 + T + 3) / 4, T), 128, 0, stream>>>(
                d_iqb, d_iproj, dsa[li].idxc, d_scores, pos0, ctx, kv_mode);
        }
        k_idx_select_batch<<<T, 256, 0, stream>>>(d_scores, pos0, ctx, d_ids, d_counts);
        if (kv_rot_q()) K::fwht256_cuda(d_dsaq, d_dsaq, T * DSA_HEAD, stream);
        dsa_attention(li, T, d_ids);
        if (kv_rot_v()) K::fwht256_cuda(d_dsaout, d_dsaout, T * DSA_HEAD, stream);
        quant(d_dsaout, 4096, T, d_q8sh);
        mm_q(L.ao, d_dsaout, d_q8sh, T, d_u);
    }

    // Decode DSA layer (T == 1, pos < IDX_TOPK): the identity ids (d_ids_ident) and d_counts[0] = pos + 1 are
    // device data, so the whole layer is capturable.
    void dsa_decode(const Layer& L, int li, bool x_q8_ready = false) {
        if (!x_q8_ready) quant(d_x, H, 1, d_q8h);
        if (!attn_proj_merged(li, 1)) {
            mm_q(L.aq, d_x, d_q8h, 1, d_dsaq);
            mm_q(L.ak, d_x, d_q8h, 1, d_dsak);
            mm_q(L.av, d_x, d_q8h, 1, d_dsav);
            mm_q(L.iq_k, d_x, d_q8h, 1, d_idx);
        }
        if (kv_rot_k()) K::fwht256_cuda(d_dsak, d_dsak, 1, stream);
        if (kv_rot_v()) K::fwht256_cuda(d_dsav, d_dsav, 1, stream);
        k_ln_append<<<1, 128, 0, stream>>>(d_idx, L.ikn_w, L.ikn_b, d_idx, d_dsak, d_dsav, dsa[li].kc, dsa[li].vc,
                                           dsa[li].idxc, d_pos0, m->eps_ln, kv_mode);
        if (kv_rot_q()) K::fwht256_cuda(d_dsaq, d_dsaq, DSA_HEAD, stream);
        dsa_attention(li, 1, d_ids_ident);
        if (kv_rot_v()) K::fwht256_cuda(d_dsaout, d_dsaout, DSA_HEAD, stream);
        quant(d_dsaout, 4096, 1, d_q8sh);
        mm_q(L.ao, d_dsaout, d_q8sh, 1, d_u);
    }

    // Decode DSA layer for pos >= IDX_TOPK (T == 1): the indexer scores over the cached positions and the top-k
    // selection run on the device (fixed grids, S = *d_pos0 + 1), so the whole layer is still capturable.
    static constexpr int kIdxGrid = 256;   // blocks of k_idx_scores_dev (each strides over the positions)
    void dsa_decode_long(const Layer& L, int li, bool x_q8_ready = false) {
        if (!x_q8_ready) quant(d_x, H, 1, d_q8h);
        if (!attn_proj_merged(li, 1)) {
            mm_q(L.aq, d_x, d_q8h, 1, d_dsaq);
            mm_q(L.ak, d_x, d_q8h, 1, d_dsak);
            mm_q(L.av, d_x, d_q8h, 1, d_dsav);
            mm_q(L.iq_k, d_x, d_q8h, 1, d_idx);
        }
        if (kv_rot_k()) K::fwht256_cuda(d_dsak, d_dsak, 1, stream);
        if (kv_rot_v()) K::fwht256_cuda(d_dsav, d_dsav, 1, stream);
        k_ln_append<<<1, 128, 0, stream>>>(d_idx, L.ikn_w, L.ikn_b, d_idx, d_dsak, d_dsav, dsa[li].kc, dsa[li].vc,
                                           dsa[li].idxc, d_pos0, m->eps_ln, kv_mode);
        k_ln<<<1, 256, 0, stream>>>(d_x, L.iqn_w, L.iqn_b, d_tmp, H, m->eps_ln);
        mm(L.iq_b, d_tmp, 1, d_iqb);
        mm(L.iproj, d_x, 1, d_iproj);
        k_idx_scores_dev<<<kIdxGrid, 128, 0, stream>>>(d_iqb, d_iproj, dsa[li].idxc, d_scores, d_pos0, kv_mode);
        k_idx_topk_dev<<<1, 256, 0, stream>>>(d_scores, d_pos0, d_ids, d_counts);
        if (kv_rot_q()) K::fwht256_cuda(d_dsaq, d_dsaq, DSA_HEAD, stream);
        dsa_attention(li, 1, d_ids);
        if (kv_rot_v()) K::fwht256_cuda(d_dsaout, d_dsaout, DSA_HEAD, stream);
        quant(d_dsaout, 4096, 1, d_q8sh);
        mm_q(L.ao, d_dsaout, d_q8sh, 1, d_u);
    }

    // MoE decode pieces (T == 1), each a graph body: pre (router, latent), gpu (the shared expert, which does
    // not depend on the routing, then the grouped resident experts: fixed width TOPK with a null-pointer mask),
    // tail (combine .. hc_write).  The shared expert runs after the host sync so the GPU has ~220 us of work
    // per layer to overlap with the CPU misses instead of idling behind the ~90 us grouped launch.
    void moe_pre(const Layer& L) {
        mm(L.gate_inp, d_rx, 1, d_router);
        mm_q(L.latent_down, d_rx, d_q8rx, 1, d_latent);
    }

    // The shared expert + the grouped resident experts.  `x_q8_ready`: d_q8h already holds the q8_1 blocks of d_x
    // (k_hc_read_q8 wrote them); d_q8lat is written by k_route_topk before this runs.
    void moe_gpu(const Layer& L, bool x_q8_ready = false) {
        if (!x_q8_ready) quant(d_x, H, 1, d_q8h);
        mm_q(L.up_shexp, d_x, d_q8h, 1, d_y, true);
        K::relu2_q8_1_rows(d_y, 1, FF, d_q8sh, stream);
        mm_q(L.down_shexp, d_y, d_q8sh, 1, d_u, true);
        K::iq_grouped(L.up_exps.type, d_up_ptrs, d_q8lat, d_ff, nullptr, LAT, FF, TOPK, 0, stream);
        K::relu2_q8_1_rows(d_ff, TOPK, FF, d_q8ff, stream);
        K::iq_grouped(L.down_exps.type, d_dn_ptrs, d_q8ff, d_parts, d_dst_row, FF, LAT, TOPK, FF / 32, stream);
    }

    void moe_tail(const Layer& L) {
        k_moe_combine_norm_q8<<<1, 256, 0, stream>>>(d_parts, d_wts, L.routed_norm, d_combine,
                                                     (K::Q8_1Block*)d_q8c, m->eps_rms, TOPK, LAT);
        mm_q(L.latent_up, d_combine, d_q8c, 1, d_u2);
        k_add_hc_write<<<1, 256, 0, stream>>>(d_streams, L.hc_ffn_mix, L.hc_ffn_write, d_u, d_u2, H);
    }

    // The graph body of the first part of a decode layer: attention, the hyper-connection writes, and for a
    // dense / no-FFN layer the whole FFN (for a MoE layer it stops after the router and the latent).  `long_ctx`:
    // the position is past IDX_TOPK, so the DSA layers select their cells with the indexer (device top-k).
    void layer_pre(int li, bool long_ctx = false) {
        const Layer& L = m->layers[li];
        hc_read_q8(L.hc_attn_read, L.attn_norm, d_x, d_q8h, 1);
        if (L.attn == 0)
            gdp_layer(L, li, 1, true);
        else if (long_ctx)
            dsa_decode_long(L, li, true);
        else
            dsa_decode(L, li, true);
        hc_write(L.hc_attn_mix, L.hc_attn_write, d_u, 1);
        if (L.ffn == 0) return;
        hc_read_q8(L.hc_ffn_read, L.ffn_norm, d_x, d_q8h, 1);
        if (L.ffn == 1) {
            dense_ffn(L, 1, true);
            hc_write(L.hc_ffn_mix, L.hc_ffn_write, d_u, 1);
            return;
        }
        hc_read_q8(L.hc_moe_read, L.pre_exp_norm, d_rx, d_q8rx, 1);
        moe_pre(L);
    }

    // The graph body of a whole decode layer up to the routed-expert combine: the pre part, and for a MoE layer
    // the device routing kernel (which also quantizes the latent row, copies it to pinned memory, fills the
    // grouped-expert pointer arrays and publishes the ids) and the shared + grouped experts.  The host is not
    // between the router and the experts: it only spins for the ids and runs the CPU misses while the GPU
    // executes the rest.
    void layer_main(int li, bool long_ctx = false) {
        layer_pre(li, long_ctx);
        const Layer& L = m->layers[li];
        if (L.ffn != 2) return;
        k_route_topk<<<1, 256, 0, stream>>>(d_router, d_bias[li], NE, d_up_tab[li], d_dn_tab[li], m->expert_scale,
                                            6.103515625e-5f, d_wts, d_up_ptrs, d_dn_ptrs, p_route_ids, p_flag,
                                            d_latent, p_latent, (K::Q8_1Block*)d_q8lat, LAT);
        if (la_on) la_in_graph(li);
        moe_gpu(L, true);
    }

    // The body of decode graph segment k (see g_seg): the previous MoE layer's tail, the non-MoE layers after
    // it, and the next MoE layer's layer_main (or, for the last segment, the trailing non-MoE layers).
    void seg_body(int k, bool long_ctx = false) {
        const int nseg = (int)moe_layers.size();
        if (k == 0) {
            const int end = nseg ? moe_layers[0] : NL - 1;
            for (int li = 0; li <= end; ++li) layer_main(li, long_ctx);
            return;
        }
        const int prev = moe_layers[k - 1];
        moe_tail(m->layers[prev]);
        const int end = k < nseg ? moe_layers[k] : NL - 1;
        for (int li = prev + 1; li <= end; ++li) layer_main(li, long_ctx);
    }

    bool ensure_graph(Graph& g, const std::function<void()>& body) {
        if (g.ex) return true;
        if (g.tried) return false;
        g.tried = true;
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            std::fprintf(stderr, "nemochonk: graph capture begin failed: %s\n", cudaGetErrorString(cudaGetLastError()));
            return false;
        }
        body();
        cudaGraph_t raw = nullptr;
        if (cudaStreamEndCapture(stream, &raw) != cudaSuccess) {
            std::fprintf(stderr, "nemochonk: graph capture end failed: %s\n", cudaGetErrorString(cudaGetLastError()));
            return false;
        }
        cudaGraphExec_t ex = nullptr;
        const cudaError_t st = cudaGraphInstantiate(&ex, raw, 0);
        cudaGraphDestroy(raw);
        if (st != cudaSuccess) {
            std::fprintf(stderr, "nemochonk: graph instantiate failed: %s\n", cudaGetErrorString(st));
            return false;
        }
        g.ex = ex;
        return true;
    }

    void graph_launch(Graph& g, const std::function<void()>& body) {
        if (use_graph && ensure_graph(g, body)) {
            CK(cudaGraphLaunch(g.ex, stream));
            return;
        }
        body();
    }

    // The routed experts on the CPU pool: `n` experts per token, ids[t*n + k] -> p_parts (raw, unweighted, pinned).
    // where each routed expert's weights are: the RAM tier's copy when it holds one, else the mapped file
    // where expert `e` of layer `li` is to be read from: the source's RAM copy, else its view of the file
    void expert_at(int li, int e, const uint8_t*& up, const uint8_t*& down) const {
        const Layer& L = m->layers[(size_t)li];
        up = L.up_exps.h + (size_t)e * L.up_exps.stride;
        down = L.down_exps.h + (size_t)e * L.down_exps.stride;
        const int at = expert_source ? moe_index[(size_t)li] : -1;
        if (at < 0) return;   // experts split over files: the model's own mapping
        if (const uint8_t* held = expert_source->resident_blob(at, e)) {
            up = held;
            down = held + L.up_exps.stride;
            return;
        }
        strata::core::BlobPart part[3];
        const int n = expert_source->blob_parts(at, e, part);
        for (int i = 0; i < n; ++i) {
            if (part[i].at == 0 && part[i].n == L.up_exps.stride) up = part[i].p;
            else if (part[i].at == L.up_exps.stride && part[i].n == L.down_exps.stride) down = part[i].p;
        }
    }

    void tier_pointers(CpuExperts& ce, const Layer& L, const int32_t* ids, int count) {
        if (!expert_source) return;
        const int li = (int)(&L - m->layers.data()), at = moe_index[(size_t)li];
        if (at < 0) return;
        static const uint8_t* up[NE];
        static const uint8_t* down[NE];
        for (int k = 0; k < count; ++k) {
            const int e = ids[k];
            if (e < 0 || e >= NE) continue;
            if (tier_on) ++(expert_source->has_resident(at, e) ? stat_tier_hit : stat_tier_miss);
            expert_at(li, e, up[e], down[e]);
        }
        ce.up_of = up;
        ce.down_of = down;
    }

    // give expert `e` a place in the RAM tier when it is used more than the coldest one its layer holds there
    void tier_place(int li, int e) {
        const int at = moe_index[(size_t)li];
        if (at < 0 || expert_source->has_resident(at, e)) return;
        const Layer& L = m->layers[(size_t)li];
        tier_blob.resize(L.up_exps.stride + L.down_exps.stride);
        std::memcpy(tier_blob.data(), L.up_exps.h + (size_t)e * L.up_exps.stride, L.up_exps.stride);
        std::memcpy(tier_blob.data() + L.up_exps.stride, L.down_exps.h + (size_t)e * L.down_exps.stride, L.down_exps.stride);
        stat_tier_placed += expert_source->take_resident_place(at, e, tier_usage, tier_busy, tier_blob.data());
    }

    // between forwards, after the slot round: the tier follows what moved and what the router picks
    void tier_follow() {
        if (!tier_on || slot_usage.empty()) return;
        // under the engine's own slot rule nothing else fades the counts the tier chooses by
        if (!usage_faded)
            for (float& v : slot_usage) v *= strata::core::kExpertMemory;
        usage_faded = false;
        std::vector<std::pair<float, std::pair<int, int>>> want;
        for (const int li : moe_layers) {
            const int at = moe_index[(size_t)li];
            const SlotLayer& sl = slots[li];
            for (int e = 0; e < NE; ++e) {
                const size_t i = (size_t)at * NE + e;
                const float u = slot_usage[(size_t)li * NE + e];   // picked lately: a candidate
                tier_usage[i] = (float)counts[(size_t)li * NE + e];   // picked how often: who keeps a place
                const int slot = sl.slot_of[(size_t)e];
                tier_busy[i] = slot >= 0 && !sl.ready[(size_t)slot];
                if (slot >= 0 && sl.ready[(size_t)slot]) {   // in VRAM: its RAM place is free for another
                    if (expert_source->has_resident(at, e)) expert_source->release_resident_place(at, e);
                } else if (u >= 1.0f && !tier_busy[i] && !expert_source->has_resident(at, e)) {
                    want.push_back({tier_usage[i], {li, e}});
                }
            }
        }
        // the most used first, at most a round's swaps: each is a copy of the expert
        const size_t take = std::min(want.size(), (size_t)strata::core::kExpertMaxSwaps / 8);
        std::partial_sort(want.begin(), want.begin() + (ptrdiff_t)take, want.end(),
                          [](auto& a, auto& b) { return a.first > b.first; });
        for (size_t k = 0; k < take; ++k) tier_place(want[k].second.first, want[k].second.second);
    }

    // the main engine's expert source over the model file; moe_index numbers the MoE layers for it
    void init_expert_source() {
        const strata::GgufFile& gf = m->file->shard(0);
        const std::string path = gf.path();
        std::vector<strata::core::FileExpertSource::PairLayer> spans;
        moe_index.assign(m->layers.size(), -1);
        const uint64_t size = std::filesystem::file_size(path);
        for (const int li : moe_layers) {
            const Layer& L = m->layers[(size_t)li];
            moe_index[(size_t)li] = (int)spans.size();
            const uint64_t up_at = gf.file_offset(L.up_exps.h), down_at = gf.file_offset(L.down_exps.h);
            if (up_at >= size || down_at >= size) {   // the experts are in another shard
                std::fprintf(stderr, "nemochonk: experts are split over files: read from the model's mapping, no RAM tier\n");
                return;
            }
            spans.push_back({up_at, L.up_exps.stride, down_at, L.down_exps.stride});
        }
        auto source = std::make_unique<strata::core::FileExpertSource>();
        std::string err;
        if (!source->open_pairs(path, NE, spans, err)) throw std::runtime_error("nemochonk: " + err);
        expert_source = std::move(source);
        // the source must hand out the same bytes as the model's own mapping: each MoE layer's first and last expert
        for (const int li : moe_layers)
            for (const int e : {0, NE - 1}) {
                const Layer& L = m->layers[(size_t)li];
                const uint8_t* up = nullptr;
                const uint8_t* down = nullptr;
                expert_at(li, e, up, down);
                if (std::memcmp(up, L.up_exps.h + (size_t)e * L.up_exps.stride, L.up_exps.stride) ||
                    std::memcmp(down, L.down_exps.h + (size_t)e * L.down_exps.stride, L.down_exps.stride))
                    throw std::runtime_error("nemochonk: the expert source disagrees with the model file");
            }
    }

    // STRATA_NEMO_RAM_TIER_GIB=N|auto (off when unset): the RAM tier's size
    void init_ram_tier() {
        const char* v = std::getenv("STRATA_NEMO_RAM_TIER_GIB");
        if (!expert_source || !v || !*v || std::string(v) == "0") return;
        const std::string path = m->file->shard(0).path();
        uint64_t experts = 0;
        for (const int li : moe_layers)
            experts += (m->layers[(size_t)li].up_exps.stride + m->layers[(size_t)li].down_exps.stride) * (uint64_t)NE;
        const size_t n_spans = moe_layers.size();
        std::string err, note;
        uint64_t budget = 0;
        if (std::string(v) == "auto") {
            const uint64_t file = std::filesystem::file_size(path);
            // what stays in the file cache: everything that is not an expert
            budget = strata::core::host_ram_room_bytes(file > experts ? file - experts : 0, &note);
        } else {
            budget = (uint64_t)(std::atof(v) * 1073741824.0);
        }
        if (budget == 0) return;
        // the tier fills from a ranked list: every layer's experts in turn to start with; tier_follow reshapes it
        // STRATA_NEMO_RAM_TIER_PROFILE=FILE: the picks of earlier runs (the engine's profile format); written back per request
        if (const char* f = std::getenv("STRATA_NEMO_RAM_TIER_PROFILE")) tier_profile = f;
        std::vector<uint32_t> past;
        std::string perr;
        if (!tier_profile.empty() && std::filesystem::is_regular_file(tier_profile)) {
            if (!read_profile(tier_profile, past, perr)) std::fprintf(stderr, "nemochonk: %s\n", perr.c_str());
        }
        if (past.size() == counts.size()) counts = past;   // go on counting from there
        std::vector<std::pair<int32_t, int32_t>> rank;
        for (int32_t e = 0; e < NE; ++e)
            for (int32_t at = 0; at < (int32_t)n_spans; ++at) rank.push_back({at, e});
        std::stable_sort(rank.begin(), rank.end(), [&](const std::pair<int32_t, int32_t>& a, const std::pair<int32_t, int32_t>& b) {
            return counts[(size_t)moe_layers[(size_t)a.first] * NE + a.second] > counts[(size_t)moe_layers[(size_t)b.first] * NE + b.second];
        });
        std::fprintf(stderr, "nemochonk: RAM tier filled by %s\n", past.size() == counts.size() ? "the saved picks" : "layer order (no saved picks)");
        if (!expert_source->pin_cache_complement(expert_arena, err, false, {}, -1, 0, budget, &rank)) {
            std::fprintf(stderr, "nemochonk: no RAM tier: %s\n", err.c_str());
            return;
        }
        std::fprintf(stderr, "nemochonk: RAM tier %.2f GiB of %.2f GiB of experts %s\n",
                     budget / 1073741824.0, experts / 1073741824.0, note.c_str());
        tier_usage.assign(n_spans * (size_t)NE, 0.0f);
        tier_busy.assign(n_spans * (size_t)NE, 0);
        tier_on = true;
    }

    void experts_cpu(const Layer& L, int T, const int32_t* ids, int n) {
        const auto c0 = Clock::now();
        CpuExperts ce;
        ce.up = L.up_exps.h;
        ce.up_type = L.up_exps.type;
        ce.up_row = L.up_exps.row_bytes;
        ce.up_stride = L.up_exps.stride;
        ce.down = L.down_exps.h;
        ce.down_type = L.down_exps.type;
        ce.down_row = L.down_exps.row_bytes;
        ce.down_stride = L.down_exps.stride;
        ce.latent = LAT;
        ce.ff = FF;
        ce.topk = n;
        tier_pointers(ce, L, ids, T * n);
        // STRATA_NEMO_COPY_STATS=1: CPU expert time while a slot copy is in progress, and while none is
        static const bool copy_stats = std::getenv("STRATA_NEMO_COPY_STATS") != nullptr;
        auto copying = [&] { std::lock_guard<std::mutex> lk(admit_mu); return admit_busy || !admit_q.empty(); };
        const bool before = copy_stats && copying();
        const auto p0 = Clock::now();
        run_cpu_experts(ce, p_latent, ids, p_parts, T, T > 1 ? prefill_threads : threads, h_aq.data(), h_fq.data(), h_ff.data(), (use_hotrod_pool ? cpu_pool.get() : nullptr));
        if (copy_stats && T == 1 && n > 0) {
            static double ms[2]; static uint64_t experts[2], calls[2], seen;
            const int k = before || copying() ? 1 : 0;
            ms[k] += ms_since(p0); experts[k] += (uint64_t)n; ++calls[k];
            if (++seen % 5000 == 0)
                std::fprintf(stderr, "copy-stats: no copy: %.3f ms/expert, %.1f experts/call, %.3f ms/call, %llu calls | copying: %.3f ms/expert, %.1f experts/call, %.3f ms/call, %llu calls | memcpy+queue %.2f ms/copy, %llu copies\n",
                             ms[0] / std::max<uint64_t>(1, experts[0]), (double)experts[0] / std::max<uint64_t>(1, calls[0]), ms[0] / std::max<uint64_t>(1, calls[0]), (unsigned long long)calls[0],
                             ms[1] / std::max<uint64_t>(1, experts[1]), (double)experts[1] / std::max<uint64_t>(1, calls[1]), ms[1] / std::max<uint64_t>(1, calls[1]), (unsigned long long)calls[1],
                             stat_admit_ms.load() / std::max<uint64_t>(1, stat_admits.load()), (unsigned long long)stat_admits.load());
        }
        stat_cpu_ms += ms_since(c0);
    }

    // routing on the host: sigmoid, + bias, top-10, weights / sum * scale (p_router -> h_route_ids, p_wts, counts)
    void route_host(const Layer& L, int li, int T) {
        const auto r0 = Clock::now();
        for (int t = 0; t < T; ++t) {
            const float* rl = p_router + (size_t)t * NE;
            float prob[NE], score[NE];
            int ids[NE];
            for (int e = 0; e < NE; ++e) {
                prob[e] = 1.f / (1.f + std::exp(-rl[e]));
                score[e] = prob[e] + L.bias_host[(size_t)e];
                ids[e] = e;
            }
            std::partial_sort(ids, ids + TOPK, ids + NE, [&](int a, int b) {
                return score[a] > score[b] || (score[a] == score[b] && a < b);
            });
            float sum = 0.f;
            for (int k = 0; k < TOPK; ++k) sum += prob[ids[k]];
            sum = std::max(sum, 6.103515625e-5f);
            for (int k = 0; k < TOPK; ++k) {
                h_route_ids[(size_t)t * TOPK + k] = ids[k];
                p_wts[(size_t)t * TOPK + k] = prob[ids[k]] / sum * m->expert_scale;
                ++counts[(size_t)li * NE + ids[k]];
            }
        }
        stat_route_ms += ms_since(r0);
    }

    // Prompt chunk with resident experts: the ids are in h_route_ids (published by k_route_topk_t), the latent
    // q8_1 blocks in d_q8lat and the weights in d_wts (device memory), the shared expert already queued.  The
    // resident selections run on the GPU (bucketed by their column count so every launch's kernel is that exact
    // width), the misses on the CPU pool at the same time; both write d_parts and one GPU combine sums the ten
    // weighted parts per token.
    void moe_mmq_groups(const Layer& L, int li, int T, int ng, const int* exp_ncols,
                        const int* exp_slot, const int* gpu_group) {
        // Prepare all group metadata once in pinned storage. Each contiguous MMQ group
        // gathers only resident matrices; the same stream orders reuse of the buffers.
        struct Group { int first, n, start, rows, max_rows, bound; };
        std::vector<Group> groups;
        int rows = 0, nb = 0;
        for (int first = 0; first < ng; first += MMQ::kGatherGroupMax) {
            const int n = std::min(MMQ::kGatherGroupMax, ng - first);
            Group g{first, n, rows, 0, 0, nb};
            p_mmq_bounds[nb++] = 0;
            for (int e = first; e < first + n; ++e) {
                for (int j = 0; j < T * TOPK; ++j) if (gpu_group[j] == e) {
                    p_mmq_src[rows] = j / TOPK;
                    p_mmq_dst[rows++] = j;
                    ++g.rows;
                }
                g.max_rows = std::max(g.max_rows, exp_ncols[e]);
                p_mmq_bounds[nb++] = g.rows;
            }
            groups.push_back(g);
        }
        CK(cudaMemcpyAsync(d_mmq_src, p_mmq_src, (size_t)rows * 4, cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(d_mmq_dst, p_mmq_dst, (size_t)rows * 4, cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(d_mmq_bounds, p_mmq_bounds, (size_t)nb * 4, cudaMemcpyHostToDevice, stream));
        for (const Group& g : groups) {
            auto product = [&](const ExpMat& mat, int nr, int nc, size_t off, const float* input,
                               const void* input_q8, const int32_t* src, float* output) {
                MMQ::WeightTab tab;
                const bool direct = MMQ::tab_fits(mat.type, nr) && MMQ::overread_bytes(mat.type, nc) == 0;
                for (int i = 0; i < g.n; ++i) {
                    const uint8_t* w = slots[li].base + (size_t)exp_slot[g.first + i] * slots[li].stride + off;
                    if (direct) tab.p[i] = w;
                    else CK(cudaMemcpyAsync(d_mmq_w + i * mat.stride, w, mat.stride, cudaMemcpyDeviceToDevice, stream));
                }
                if (!direct) CK(cudaMemsetAsync(d_mmq_w + g.n * mat.stride, 0, MMQ::kSlotGuard, stream));
                if (prefill_kernel == PrefillKernel::SameQ8) pack_mmq_q8(input_q8, src, nc, g.rows);
                else MMQ::quantize(input, src, d_mmq_q, mat.type, nc, nc, g.rows, stream);
                MMQ::Product p;
                p.w = d_mmq_w; p.type = mat.type; p.w_rows = nr; p.w_cols = nc;
                p.expert_bytes = mat.stride; p.n = g.n; p.xq = d_mmq_q;
                p.bounds = d_mmq_bounds + g.bound; p.ids = d_mmq_ident;
                p.total_rows = g.rows; p.max_rows = g.max_rows; p.dst = output; p.ld_dst = nr;
                if (direct) p.tab = &tab;
                mmq_ctx->run(p, stream);
                ++stat_mmq_expert;
            };
            product(L.up_exps, FF, LAT, slots[li].up_off, d_latent, d_q8lat, d_mmq_src + g.start, d_ff);
            K::relu2_q8_1_rows(d_ff, g.rows, FF, d_q8ff, stream);
            product(L.down_exps, LAT, FF, slots[li].dn_off, d_ff, d_q8ff, nullptr, d_mmq_parts);
            k_scatter_parts<<<dim3((LAT + 255) / 256, g.rows), 256, 0, stream>>>(
                d_mmq_parts, d_mmq_dst + g.start, d_parts, g.rows);
        }
    }

    void moe_prompt_gpu(const Layer& L, int li, int T) {
        if (T < 1 || T > chunk_capacity) throw std::runtime_error("nemochonk: invalid prompt microbatch");
        const auto exp_span = pp_begin();
        protect_routes(li, h_route_ids.data(), T * TOPK);
        prime_prompt_slots(li, h_route_ids.data(), T * TOPK);
        const bool use_mmq = expert_mmq(prefill_kernel) && T >= 16 && can_mmq(L.up_exps.type, FF, LAT, true) &&
                                         can_mmq(L.down_exps.type, LAT, FF, true) &&
            (prefill_kernel != PrefillKernel::SameQ8 || (iq_mmq_type(L.up_exps.type) && iq_mmq_type(L.down_exps.type)));
        const int group_cap = use_mmq ? (prefill_kernel == PrefillKernel::SameQ8 ? TMAX : TDEFAULT) : TLEGACY;
        int exp_idx[NE], gpu_group[TOPK * TMAX];
        for (int e = 0; e < NE; ++e) exp_idx[e] = -1;
        std::fill(gpu_group, gpu_group + TMAX * TOPK, -1);
        int ng_exp = 0, gsel = 0;   // distinct resident experts; GPU selections so far
        int exp_ncols[TOPK * TMAX], exp_slot[TOPK * TMAX];
        int cpu_n[TMAX], cpu_ids[TOPK * TMAX], cpu_dst[TOPK * TMAX], ncpu_tot = 0;
        for (int t = 0; t < T; ++t) {
            int nt = 0;
            for (int k = 0; k < TOPK; ++k) {
                const int s = t * TOPK + k;
                const int e = h_route_ids[(size_t)s];
                const int sl = slot_for(li, e);
                if (sl >= 0) {
                    int y = exp_idx[e];
                    if (y < 0 || exp_ncols[y] == group_cap) {
                        y = ng_exp++;
                        exp_idx[e] = y;
                        exp_ncols[y] = 0;
                        exp_slot[y] = sl;
                    }
                    ++exp_ncols[y];
                    gpu_group[s] = y;
                    ++stat_hit;
                } else {
                    cpu_ids[ncpu_tot] = e;
                    cpu_dst[ncpu_tot] = s;
                    ++ncpu_tot;
                    ++nt;
                    ++stat_miss;
                }
            }
            cpu_n[t] = nt;
        }
        std::function<void()> cpu_job;
        if (ncpu_tot > 0) {
            std::vector<int32_t> tok_list;
            tok_list.reserve(ncpu_tot);
            for (int t = 0; t < T; ++t)
                for (int j = 0; j < cpu_n[t]; ++j) tok_list.push_back(t);
            std::vector<int32_t> ids(cpu_ids, cpu_ids + ncpu_tot);
            cpu_job = [this, &L, tok_list = std::move(tok_list), ids = std::move(ids), ncpu_tot] {
                const auto c0 = Clock::now();
                CpuExperts ce;
                ce.up = L.up_exps.h;
                ce.up_type = L.up_exps.type;
                ce.up_row = L.up_exps.row_bytes;
                ce.up_stride = L.up_exps.stride;
                ce.down = L.down_exps.h;
                ce.down_type = L.down_exps.type;
                ce.down_row = L.down_exps.row_bytes;
                ce.down_stride = L.down_exps.stride;
                ce.latent = LAT;
                ce.ff = FF;
                tier_pointers(ce, L, ids.data(), ncpu_tot);
                run_cpu_experts_list(ce, p_latent, tok_list.data(), ids.data(), p_parts, ncpu_tot, prefill_threads,
                                     h_aq.data(), h_fq.data(), h_ff.data(), (use_hotrod_pool ? cpu_pool.get() : nullptr));
                prompt_cpu_ms = ms_since(c0);
            };
            if (prefill_cpu_overlap) prompt_worker.submit(std::move(cpu_job));
        }
        if (ng_exp > 0 && use_mmq) {
            moe_mmq_groups(L, li, T, ng_exp, exp_ncols, exp_slot, gpu_group);
        } else if (ng_exp > 0) {
            static constexpr int nbuckets = 5;
            static const int bwidth[nbuckets] = {1, 2, 3, 4, 8};
            int bstart[nbuckets], bcount[nbuckets], pos_of[TOPK * TMAX], col_fill[TOPK * TMAX];
            int cur = 0;
            for (int b = 0; b < nbuckets; ++b) {
                bstart[b] = cur;
                bcount[b] = 0;
                for (int y = 0; y < ng_exp; ++y) {
                    const int n = exp_ncols[y];
                    const int lower = b == 0 ? 0 : bwidth[b - 1];
                    const bool in = n > lower && n <= bwidth[b];
                    if (in) {
                        pos_of[y] = cur++;
                        ++bcount[b];
                    }
                }
            }
            for (int y = 0; y < ng_exp; ++y) {
                col_fill[y] = 0;
                const int ny = pos_of[y];
                uint8_t* base = slots[li].base + (size_t)exp_slot[y] * slots[li].stride;
                p_gm_up[ny] = base + slots[li].up_off;
                p_gm_dn[ny] = base + slots[li].dn_off;
                p_gm_ncols[ny] = exp_ncols[y];
            }
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < TOPK; ++k) {
                    const int s = t * TOPK + k;
                    const int y = gpu_group[s];
                    if (y < 0) continue;   // a CPU selection
                    const int ny = pos_of[y];
                    const int c = col_fill[y]++;
                    p_gm_acol[ny * kGmCols + c] = t;     // token row of d_q8lat (up projection)
                    p_gm_row[ny * kGmCols + c] = gsel;   // compact row of d_ff / d_q8ff
                    p_gm_dst[ny * kGmCols + c] = s;      // row of d_parts (t*10 + k)
                    ++gsel;
                }
            }
            CK(cudaMemcpyAsync(d_gm_up, p_gm_up, (size_t)ng_exp * sizeof(void*), cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(d_gm_dn, p_gm_dn, (size_t)ng_exp * sizeof(void*), cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(d_gm_ncols, p_gm_ncols, (size_t)ng_exp * 4, cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(d_gm_acol, p_gm_acol, (size_t)ng_exp * kGmCols * 4, cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(d_gm_row, p_gm_row, (size_t)ng_exp * kGmCols * 4, cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(d_gm_dst, p_gm_dst, (size_t)ng_exp * kGmCols * 4, cudaMemcpyHostToDevice, stream));
            for (int b = 0; b < nbuckets; ++b) {
                if (!bcount[b]) continue;
                const int st = bstart[b];
                K::iq_grouped_multi(L.up_exps.type, d_gm_up + st, d_q8lat, d_ff, d_gm_ncols + st,
                                    d_gm_acol + st * kGmCols, d_gm_row + st * kGmCols, kGmCols, LAT, FF, bcount[b],
                                    LAT / 32, bwidth[b], stream);
            }
            K::relu2_q8_1_rows(d_ff, gsel, FF, d_q8ff, stream);
            for (int b = 0; b < nbuckets; ++b) {
                if (!bcount[b]) continue;
                const int st = bstart[b];
                K::iq_grouped_multi(L.down_exps.type, d_gm_dn + st, d_q8ff, d_parts, d_gm_ncols + st,
                                    d_gm_row + st * kGmCols, d_gm_dst + st * kGmCols, kGmCols, FF, LAT, bcount[b],
                                    FF / 32, bwidth[b], stream);
            }
        }
        pp_end(exp_span, "resident experts");
        const auto merge_span = pp_begin();
        if (ncpu_tot > 0) {
            if (prefill_cpu_overlap) prompt_worker.wait();
            else cpu_job();
            stat_cpu_ms += prompt_cpu_ms;
            // Batch larger miss lists into one parts upload and one index upload.
            // The GPU up/down products are already queued on this stream, so d_ff
            // and d_gm_dst can be reused after them without interfering with hits.
            if (ncpu_tot >= 4) {
                std::copy_n(cpu_dst, ncpu_tot, p_cpu_dst);
                CK(cudaMemcpyAsync(d_ff, p_parts, (size_t)ncpu_tot * LAT * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
                CK(cudaMemcpyAsync(d_gm_dst, p_cpu_dst, (size_t)ncpu_tot * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
                k_scatter_parts<<<dim3((LAT + 255) / 256, ncpu_tot), 256, 0, stream>>>(
                    d_ff, d_gm_dst, d_parts, ncpu_tot);
            } else {
                for (int i = 0; i < ncpu_tot; ++i)
                    CK(cudaMemcpyAsync(d_parts + (size_t)cpu_dst[i] * LAT, p_parts + (size_t)i * LAT, (size_t)LAT * 4,
                                       cudaMemcpyHostToDevice, stream));
            }
        }
        if (fast_exact) {
            k_moe_prompt_norm_q8<<<(T + 3)/4, 128, 0, stream>>>(d_parts, d_wts, L.routed_norm,
                d_combine, (K::Q8_1Block*)d_q8c, m->eps_rms, T);
        } else {
            k_moe_combine_t<<<dim3((unsigned)((LAT + 255) / 256), (unsigned)T), 256, 0, stream>>>(d_parts, d_wts,
                                                                                                 d_combine, TOPK, LAT);
            K::rms_norm_weighted(d_combine, L.routed_norm, T, LAT, m->eps_rms, stream);
            quant(d_combine, LAT, T, d_q8c);
        }
        mm_q(L.latent_up, d_combine, d_q8c, T, d_u2);
        k_add<<<(unsigned)(((int64_t)T * H + 255) / 256), 256, 0, stream>>>(d_u, d_u2, (int64_t)T * H);
        pp_end(merge_span, "misses and merge");
    }

    void moe_layer(const Layer& L, int li, int T) {
        const bool reuse_q8 = prompt_fused_q8 && T > 1;
        const auto shared_span = pp_begin();
        // d_x = read(hc_ffn_read, ffn_norm) feeds the shared expert; d_rx = read(hc_moe_read, ffn_pre_exp_norm)
        // feeds the router and latent_down (llama.cpp build_moe(cur, routed, il))
        mm(L.gate_inp, d_rx, T, d_router);
        if (!reuse_q8) quant(d_rx, H, T, d_q8rx);
        mm_q(L.latent_down, d_rx, d_q8rx, T, d_latent);
        if (T > 1 && n_slots > 0) {
            // prompt chunk: device routing, the same idea as the decode path: the route kernel publishes the ids
            // and the latent rows (and quantizes the latent), the host spins for the flags while the GPU runs the
            // shared expert, then builds the expert buckets without a stream sync
            for (int t = 0; t < T; ++t) ((volatile int32_t*)p_flags)[t] = 0;
            k_route_topk_t<<<T, 256, 0, stream>>>(d_router, d_bias[li], NE, m->expert_scale, 6.103515625e-5f, d_wts,
                                                 p_route_ids, p_flags, d_latent, p_latent, (K::Q8_1Block*)d_q8lat,
                                                 LAT);
            if (!reuse_q8) quant(d_x, H, T, d_q8h);
            mm_q(L.up_shexp, d_x, d_q8h, T, d_y, true);
            K::relu2_q8_1_rows(d_y, T, FF, d_q8sh, stream);
            mm_q(L.down_shexp, d_y, d_q8sh, T, d_u, true);
            pp_end(shared_span, "router and shared");
            const auto r0 = Clock::now();
            route_wait_t(T);
            stat_sync_ms += ms_since(r0);
            for (int t = 0; t < T; ++t)
                for (int k = 0; k < TOPK; ++k) {
                    const int e = ((volatile int32_t*)p_route_ids)[(size_t)t * TOPK + k];
                    h_route_ids[(size_t)t * TOPK + k] = e;
                    ++counts[(size_t)li * NE + e];
                }
            moe_prompt_gpu(L, li, T);
            return;
        }
        // T == 1 or no GPU slots: host routing
        pp_end(shared_span, "router only");
        CK(cudaMemcpyAsync(p_router, d_router, (size_t)T * NE * 4, cudaMemcpyDeviceToHost, stream));
        CK(cudaMemcpyAsync(p_latent, d_latent, (size_t)T * LAT * 4, cudaMemcpyDeviceToHost, stream));
        const auto s0 = Clock::now();
        CK(cudaStreamSynchronize(stream));
        stat_sync_ms += ms_since(s0);
        // the shared expert on the GPU while the routed experts run
        if (!reuse_q8) quant(d_x, H, T, d_q8h);
        mm_q(L.up_shexp, d_x, d_q8h, T, d_y, true);
        K::relu2_q8_1_rows(d_y, T, FF, d_q8sh, stream);
        mm_q(L.down_shexp, d_y, d_q8sh, T, d_u, true);
        route_host(L, li, T);
        if (T == 1 && n_slots > 0) {
            // decode: the experts in VRAM slots on the GPU, the rest on the CPU pool, at the same time
            protect_routes(li, h_route_ids.data(), TOPK);
            int gpu_k[TOPK], gpu_s[TOPK], ngpu = 0, cpu_k[TOPK], ncpu = 0;
            for (int k = 0; k < TOPK; ++k) {
                const int e = h_route_ids[(size_t)k];
                const int s = slot_for(li, e);
                if (s >= 0) {
                    gpu_k[ngpu] = k;
                    gpu_s[ngpu] = s;
                    ++ngpu;
                } else {
                    cpu_k[ncpu] = k;
                    h_cpu_ids[(size_t)ncpu] = e;
                    ++ncpu;
                }
            }
            stat_hit += (uint64_t)ngpu;
            stat_miss += (uint64_t)ncpu;
            CK(cudaMemcpyAsync(d_wts, p_wts, (size_t)TOPK * 4, cudaMemcpyHostToDevice, stream));
            if (ngpu > 0) {
                for (int i = 0; i < ngpu; ++i) {
                    uint8_t* base = slots[li].base + (size_t)gpu_s[i] * slots[li].stride;
                    p_up[i] = base + slots[li].up_off;
                    p_dn[i] = base + slots[li].dn_off;
                    p_dst[i] = gpu_k[i];
                }
                CK(cudaMemcpyAsync(d_up_ptrs, p_up, (size_t)ngpu * sizeof(void*), cudaMemcpyHostToDevice, stream));
                CK(cudaMemcpyAsync(d_dn_ptrs, p_dn, (size_t)ngpu * sizeof(void*), cudaMemcpyHostToDevice, stream));
                CK(cudaMemcpyAsync(d_dst_row, p_dst, (size_t)ngpu * 4, cudaMemcpyHostToDevice, stream));
                // one grouped launch for the up projections, one for the down (the per-expert launches cost ~25 us
                // each: 4 launches a layer instead of 4 x 10)
                K::quantize_q8_1_rows(d_latent, 1, LAT, d_q8lat, stream);
                K::iq_grouped(L.up_exps.type, d_up_ptrs, d_q8lat, d_ff, nullptr, LAT, FF, ngpu, 0, stream);
                K::relu2_q8_1_rows(d_ff, ngpu, FF, d_q8ff, stream);
                K::iq_grouped(L.down_exps.type, d_dn_ptrs, d_q8ff, d_parts, d_dst_row, FF, LAT, ngpu, FF / 32, stream);
            }
            if (ncpu > 0) {
                experts_cpu(L, 1, h_cpu_ids.data(), ncpu);
                for (int i = 0; i < ncpu; ++i)
                    CK(cudaMemcpyAsync(d_parts + (size_t)cpu_k[i] * LAT, p_parts + (size_t)i * LAT,
                                       (size_t)LAT * 4, cudaMemcpyHostToDevice, stream));
            }
            k_moe_combine<<<(unsigned)((LAT + 255) / 256), 256, 0, stream>>>(d_parts, d_wts, d_combine, TOPK, LAT);
            K::rms_norm_weighted(d_combine, L.routed_norm, 1, LAT, m->eps_rms, stream);
            quant(d_combine, LAT, 1, d_q8c);
            mm_q(L.latent_up, d_combine, d_q8c, 1, d_u2);
            k_add<<<(unsigned)((H + 255) / 256), 256, 0, stream>>>(d_u, d_u2, H);
            return;
        }
        // prompt chunks with no GPU slots: all routed experts on the CPU pool, weighted sum on the host
        experts_cpu(L, T, h_route_ids.data(), TOPK);
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < TOPK; ++k) {
                const float w = p_wts[(size_t)t * TOPK + k];
                const float* src = p_parts + ((size_t)t * TOPK + k) * LAT;
                float* dst = p_combine + (size_t)t * LAT;
                if (k == 0) {
                    for (int j = 0; j < LAT; ++j) dst[j] = w * src[j];
                } else {
                    for (int j = 0; j < LAT; ++j) dst[j] += w * src[j];
                }
            }
        CK(cudaMemcpyAsync(d_combine, p_combine, (size_t)T * LAT * 4, cudaMemcpyHostToDevice, stream));
        K::rms_norm_weighted(d_combine, L.routed_norm, T, LAT, m->eps_rms, stream);
        quant(d_combine, LAT, T, d_q8c);
        mm_q(L.latent_up, d_combine, d_q8c, T, d_u2);
        k_add<<<(unsigned)(((int64_t)T * H + 255) / 256), 256, 0, stream>>>(d_u, d_u2, (int64_t)T * H);
    }

    void dense_ffn(const Layer& L, int T, bool x_q8_ready = false) {
        if (!x_q8_ready) quant(d_x, H, T, d_q8h);
        mm_q(L.ffn_up, d_x, d_q8h, T, d_y, true);
        K::relu2_q8_1_rows(d_y, T, FFD, d_q8ffd, stream);
        mm_q(L.ffn_down, d_y, d_q8ffd, T, d_u, true);
    }

    void forward(const int32_t* toks, int T, int pos0, bool want_head) {
        if (T < 1 || T > chunk_capacity) throw std::runtime_error("nemochonk: prompt exceeds allocated capacity");
        ++token_no;
        route_clock += T;
        profile_chunk = profile_pp && T > 1 && (token_no % 16 == 1);
        if (profile_chunk) profile_tokens += T;
        {
            const auto d0 = Clock::now();
            drain_admissions();
            rebalance_adaptive();
            tier_follow();
            previous_route_width = T;
            stat_drain_ms += ms_since(d0);
        }
        for (int t = 0; t < T; ++t) {
            const uint8_t* row = m->embd + (size_t)toks[t] * m->embd_row;
            float* dst = p_streams + (size_t)t * 3 * H;
            for (int j = 0; j < H; ++j) {
                const float v = bf16_to_f32((uint16_t)(row[2 * j] | (row[2 * j + 1] << 8)));
                dst[j] = v;
                dst[H + j] = v;
                dst[2 * H + j] = v;
            }
        }
        CK(cudaMemcpyAsync(d_streams, p_streams, (size_t)T * 3 * H * 4, cudaMemcpyHostToDevice, stream));
        p_pos0[0] = pos0;
        CK(cudaMemcpyAsync(d_pos0, p_pos0, 4, cudaMemcpyHostToDevice, stream));
        if (use_graph && T == 1) {
            timeline_toggle();
            // decode: one graph per MoE layer segment (g_seg[k] = previous tail + the layers between + this MoE
            // layer's pre/route/experts); the route kernel publishes the ids to pinned memory, the host spins for
            // them and runs the CPU misses, whose parts copies are queued before the next segment's graph (which
            // starts with this layer's tail).  Past IDX_TOPK the DSA layers select their cells with the indexer
            // on the device (g_seg_long, captured on first use), so the host stays out of the loop there too.
            const bool long_ctx = pos0 >= IDX_TOPK;
            p_counts[0] = pos0 + 1;
            CK(cudaMemcpyAsync(d_counts, p_counts, 4, cudaMemcpyHostToDevice, stream));
            auto& seg = long_ctx ? g_seg_long : g_seg;
            const int nseg = (int)moe_layers.size();
            la_window_begin();
            for (int k = 0; k <= nseg; ++k) {
                const bool moe = k < nseg;
                if (moe) *(volatile int32_t*)p_flag = 0;
                graph_launch(seg[k], [&] { seg_body(k, long_ctx); });
                if (!moe) break;
                const int li = moe_layers[k];
                const Layer& L = m->layers[li];
                const auto s0 = Clock::now();
                route_wait();
                stat_sync_ms += ms_since(s0);
                const int64_t tl0 = timeline_enabled ? timeline_us() : 0;
                int32_t routed[TOPK];
                for (int j = 0; j < TOPK; ++j) routed[j] = ((volatile int32_t*)p_route_ids)[j];
                protect_routes(li, routed, TOPK);
                la_routed(li, routed);
                int cpu_k[TOPK], ncpu = 0;
                for (int j = 0; j < TOPK; ++j) {
                    const int e = routed[j];
                    ++counts[(size_t)li * NE + e];
                    const int s = slot_for(li, e);
                    if (s >= 0) {
                        ++stat_hit;
                    } else {
                        h_cpu_ids[(size_t)ncpu] = e;
                        cpu_k[ncpu] = j;
                        ++ncpu;
                        ++stat_miss;
                    }
                }
                const int64_t tl_plan = timeline_enabled ? timeline_us() : 0;
                if (ncpu > 0 && !skip_cpu) {
                    experts_cpu(L, 1, h_cpu_ids.data(), ncpu);
                    for (int i = 0; i < ncpu; ++i)
                        CK(cudaMemcpyAsync(d_parts + (size_t)cpu_k[i] * LAT, p_parts + (size_t)i * LAT,
                                           (size_t)LAT * 4, cudaMemcpyHostToDevice, stream));
                }
                if (timeline_enabled) timeline_add(li, skip_cpu ? 0 : ncpu, tl0, tl_plan, timeline_us());
            }
            timeline_flush();
            if (want_head) {
                k_hc_read<<<1, 256, 0, stream>>>(d_streams, m->hc_head_read, m->out_norm, d_x, H, m->eps_rms);
                quant(d_x, H, 1, d_q8h);
                mm_q(m->head, d_x, d_q8h, 1, d_logits);
            }
            return;
        }
        for (int li = 0; li < NL; ++li) {
            const Layer& L = m->layers[li];
            const auto attn_span = L.attn == 0 ? nullptr : pp_begin();
            hc_read_q8(L.hc_attn_read, L.attn_norm, d_x, d_q8h, T);
            if (L.attn == 0)
                gdp_layer(L, li, T, true);
            else
                dsa_layer(L, li, T, pos0, true);
            hc_write(L.hc_attn_mix, L.hc_attn_write, d_u, T);
            pp_end(attn_span, "DSA attention");
            if (L.ffn != 0) {
                hc_read_q8(L.hc_ffn_read, L.ffn_norm, d_x, d_q8h, T);
                if (L.ffn == 1) {
                    const auto dense_span = pp_begin();
                    dense_ffn(L, T, true);
                    pp_end(dense_span, "dense FFN");
                } else {
                    if (prompt_fused_q8 && T > 1)
                        hc_read_q8(L.hc_moe_read, L.pre_exp_norm, d_rx, d_q8rx, T);
                    else hc_read(L.hc_moe_read, L.pre_exp_norm, d_rx, T);
                    moe_layer(L, li, T);
                }
                hc_write(L.hc_ffn_mix, L.hc_ffn_write, d_u, T);
            }
        }
        if (want_head) {
            k_hc_read<<<1, 256, 0, stream>>>(d_streams + (size_t)(T - 1) * 3 * H, m->hc_head_read, m->out_norm, d_x, H,
                                             m->eps_rms);
            quant(d_x, H, 1, d_q8h);
            mm_q(m->head, d_x, d_q8h, 1, d_logits);
        }
    }

    // Process `n` tokens (prompt or a single decode token); logits of the last token land in d_logits.
    int64_t process(const int32_t* toks, int64_t n, const std::function<bool(int64_t)>& on_chunk) {
        if (n < 0 || pos < 0 || pos > ctx || n > (int64_t)ctx - pos)
            throw std::runtime_error("token processing exceeds the context");
        int64_t done = 0;
        while (done < n) {
            const int T = (int)std::min<int64_t>(chunk_max, n - done);
            const bool head = done + T == n;
            forward(toks + done, T, pos, head);
            held_logits_valid = head;
            pos += T;
            done += T;
            if (on_chunk && !on_chunk(done)) break;
        }
        return done;
    }

    int pick(const Sampling& smp, int step, const std::vector<int32_t>& hist) {
        const bool penalties = smp.last_n != 0 && (smp.repeat != 1.f || smp.freq != 0.f || smp.present != 0.f);
        const bool full = smp.top_k <= 0 || smp.top_k >= VOCAB;
        if (smp.temperature > 0.f && full && smp.top_p >= 1.f && !penalties) {
            k_full_max<<<kFullSampleBlocks, 256, 0, stream>>>(d_logits, d_sample_max);
            k_full_sample<<<kFullSampleBlocks, 256, 0, stream>>>(d_logits, d_sample_max, d_sample_scores,
                d_sample_ids, smp.temperature, smp.min_p, smp.seed, (uint64_t)step);
            k_full_pick<<<1, 256, 0, stream>>>(d_sample_scores, d_sample_ids, d_samp_out);
            int32_t tok = -1;
            CK(cudaMemcpyAsync(&tok, d_samp_out, sizeof(tok), cudaMemcpyDeviceToHost, stream));
            CK(cudaStreamSynchronize(stream));
            if (tok < 0) throw std::runtime_error("nemochonk: sampling has no finite logits");
            return tok;
        }
        // Keep the common GPU fast path for greedy / explicitly small top-k.
        // No silent clamp: wider top-k and full-vocabulary nucleus use the host path.
        if ((smp.temperature > 0.f && (smp.top_k <= 0 || smp.top_k > 64)) ||
            (penalties && (smp.last_n < 0 || smp.last_n > kHistMax))) {
            copy_logits_host();
            const int tok = sample_full_host(h_logits, smp, (uint64_t)step, hist);
            if (tok < 0) throw std::runtime_error("nemochonk: sampling has no finite logits");
            return tok;
        }
        K::SamplerParams sp;
        sp.temperature = smp.temperature;
        sp.top_p = smp.top_p;
        sp.min_p = smp.min_p;
        sp.top_k = smp.top_k > 0 ? std::min(smp.top_k, 64) : 64;
        sp.penalty_last_n = penalties && smp.last_n > 0 ? smp.last_n : 0;
        sp.penalty_repeat = smp.repeat;
        sp.penalty_freq = smp.freq;
        sp.penalty_present = smp.present;
        sp.seed = smp.seed;
        sp.counter = (uint64_t)step;
        sp.greedy = smp.temperature <= 0.f;
        const int hlen = sp.penalty_last_n;
        if (hlen > 0) {
            const int avail = (int)hist.size();
            const int take = std::min(hlen, avail);
            for (int i = 0; i < hlen - take; ++i) h_hist[(size_t)i] = -1;
            for (int i = 0; i < take; ++i) h_hist[(size_t)(hlen - take + i)] = hist[(size_t)(avail - take + i)];
            CK(cudaMemcpyAsync(d_hist, h_hist.data(), (size_t)hlen * 4, cudaMemcpyHostToDevice, stream));
        }
        K::sample_tokens(d_logits, 1, VOCAB, hlen > 0 ? d_hist : nullptr, hlen, sp, d_samp_out, stream);
        int32_t tok = 0;
        CK(cudaMemcpyAsync(&tok, d_samp_out, 4, cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        return (int)tok;
    }

    // GPU-side diagnostic (--bench-gpu N): time single dense matvecs (quantize + mmvq), the shared + grouped
    // experts of one MoE layer, and the whole decode graph sequence with no host syncs, and print GB/s of the
    // bytes each reads.  The residency tables are filled with slot 0 so the replay runs all ten GPU experts.
    void bench_gpu(int iters) {
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        auto timeit = [&](const char* name, double bytes, const std::function<void()>& fn) {
            fn();
            CK(cudaStreamSynchronize(stream));
            CK(cudaEventRecord(e0, stream));
            for (int i = 0; i < iters; ++i) fn();
            CK(cudaEventRecord(e1, stream));
            CK(cudaEventSynchronize(e1));
            float ms = 0.f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            const double per = ms / (double)iters;
            if (bytes > 0)
                std::fprintf(stderr, "bench-gpu: %-14s %8.3f ms  %7.1f GB/s\n", name, per, bytes / (per * 1e6));
            else
                std::fprintf(stderr, "bench-gpu: %-14s %8.3f ms\n", name, per);
        };
        auto mm_test = [&](const char* name, const Mat& w, const float* x, float* y) {
            timeit(name, (double)mat_bytes(w), [&] { mm(w, x, 1, y); });
        };
        mm_test("ffn_up", m->layers[0].ffn_up, d_x, d_y);
        mm_test("ffn_down", m->layers[0].ffn_down, d_y, d_u);
        mm_test("dsa_aq", m->layers[3].aq, d_x, d_dsaq);
        mm_test("dsa_ao", m->layers[3].ao, d_dsaout, d_u);
        mm_test("gdp_wq", m->layers[2].wq, d_x, d_q);
        mm_test("gdp_wk", m->layers[2].wk, d_x, d_k);
        mm_test("gdp_wv", m->layers[2].wv, d_x, d_v);
        mm_test("gdp_wo", m->layers[2].wo, d_gdp, d_u);
        mm_test("head", m->head, d_x, d_logits);
        int moe_li = -1;
        for (int li = 0; li < NL; ++li)
            if (m->layers[li].ffn == 2) {
                moe_li = li;
                break;
            }
        if (moe_li >= 0) {
            const Layer& LM = m->layers[moe_li];
            mm_test("shexp_up", LM.up_shexp, d_x, d_y);
            mm_test("shexp_down", LM.down_shexp, d_y, d_u);
            mm_test("latent_down", LM.latent_down, d_rx, d_latent);
            mm_test("latent_up", LM.latent_up, d_combine, d_u2);
            mm_test("gate_inp", LM.gate_inp, d_rx, d_router);
        }
        // prompt-chunk (T = 8) pieces of the eager T > 1 path: dense kernels at 8 columns and the grouped
        // experts with 10 resident experts x 8 columns (the bench-pp shape; the expert weights fit in L2, so
        // read pp_exp_* as an upper bound)
        {
            const int T8 = TLEGACY;
            int gdp_moe = -1, dsa_moe = -1, dense_li = -1;
            for (int li = 0; li < NL; ++li) {
                const Layer& L = m->layers[li];
                if (L.attn == 0 && L.ffn == 2 && gdp_moe < 0) gdp_moe = li;
                if (L.attn == 1 && L.ffn == 2 && dsa_moe < 0) dsa_moe = li;
                if (L.ffn == 1 && dense_li < 0) dense_li = li;
            }
            if (gdp_moe >= 0) {
                const Layer& L = m->layers[gdp_moe];
                timeit("pp_gdp_attn", (double)(mat_bytes(L.wq) + mat_bytes(L.wk) + mat_bytes(L.wv) + mat_bytes(L.wg) +
                                              mat_bytes(L.wo) + mat_bytes(L.walpha) + mat_bytes(L.wbeta)),
                       [&] {
                           quant(d_x, H, T8, d_q8h);
                           gdp_layer(L, gdp_moe, T8, true);
                       });
                timeit("pp_shexp", (double)(mat_bytes(L.up_shexp) + mat_bytes(L.down_shexp)), [&] {
                    quant(d_x, H, T8, d_q8h);
                    mm_q(L.up_shexp, d_x, d_q8h, T8, d_y, true);
                    K::relu2_q8_1_rows(d_y, T8, FF, d_q8sh, stream);
                    mm_q(L.down_shexp, d_y, d_q8sh, T8, d_u, true);
                });
            }
            if (dsa_moe >= 0) {
                const Layer& L = m->layers[dsa_moe];
                timeit("pp_dsa_attn",
                       (double)(mat_bytes(L.aq) + mat_bytes(L.ak) + mat_bytes(L.av) + mat_bytes(L.ao) +
                                mat_bytes(L.iq_k)),
                       [&] {
                           quant(d_x, H, T8, d_q8h);
                           mm_q(L.aq, d_x, d_q8h, T8, d_dsaq);
                           mm_q(L.ak, d_x, d_q8h, T8, d_dsak);
                           mm_q(L.av, d_x, d_q8h, T8, d_dsav);
                           mm_q(L.iq_k, d_x, d_q8h, T8, d_idx);
                           for (int t = 0; t < T8; ++t)
                               k_ln<<<1, 256, 0, stream>>>(d_idx + (size_t)t * IDX_D, L.ikn_w, L.ikn_b,
                                                           d_idx + (size_t)t * IDX_D, IDX_D, m->eps_ln);
                       });
            }
            if (dense_li >= 0) {
                const Layer& L = m->layers[dense_li];
                timeit("pp_ffn_dense", (double)(mat_bytes(L.ffn_up) + mat_bytes(L.ffn_down)), [&] {
                    quant(d_x, H, T8, d_q8h);
                    dense_ffn(L, T8, true);
                });
            }
            if (gdp_moe >= 0 && slots[gdp_moe].base) {
                const Layer& L = m->layers[gdp_moe];
                const int nsl = slots[gdp_moe].capacity();
                for (int e = 0; e < TOPK; ++e) {
                    uint8_t* base = slots[gdp_moe].base + (size_t)(e % nsl) * slots[gdp_moe].stride;
                    p_gm_up[e] = base + slots[gdp_moe].up_off;
                    p_gm_dn[e] = base + slots[gdp_moe].dn_off;
                    p_gm_ncols[e] = T8;
                    for (int c = 0; c < kGmCols; ++c) {
                        p_gm_acol[e * kGmCols + c] = c;
                        p_gm_row[e * kGmCols + c] = e * T8 + c;
                        p_gm_dst[e * kGmCols + c] = e * T8 + c;
                    }
                }
                CK(cudaMemcpyAsync(d_gm_up, p_gm_up, (size_t)TOPK * sizeof(void*), cudaMemcpyHostToDevice, stream));
                CK(cudaMemcpyAsync(d_gm_dn, p_gm_dn, (size_t)TOPK * sizeof(void*), cudaMemcpyHostToDevice, stream));
                CK(cudaMemcpyAsync(d_gm_ncols, p_gm_ncols, (size_t)TOPK * 4, cudaMemcpyHostToDevice, stream));
                CK(cudaMemcpyAsync(d_gm_acol, p_gm_acol, (size_t)TOPK * kGmCols * 4, cudaMemcpyHostToDevice, stream));
                CK(cudaMemcpyAsync(d_gm_row, p_gm_row, (size_t)TOPK * kGmCols * 4, cudaMemcpyHostToDevice, stream));
                CK(cudaMemcpyAsync(d_gm_dst, p_gm_dst, (size_t)TOPK * kGmCols * 4, cudaMemcpyHostToDevice, stream));
                quant(d_latent, LAT, T8, d_q8lat);
                timeit("pp_exp_up8", (double)TOPK * L.up_exps.stride, [&] {
                    K::iq_grouped_multi(L.up_exps.type, d_gm_up, d_q8lat, d_ff, d_gm_ncols, d_gm_acol, d_gm_row, kGmCols,
                                        LAT, FF, TOPK, LAT / 32, 8, stream);
                });
                K::relu2_q8_1_rows(d_ff, TOPK * T8, FF, d_q8ff, stream);
                timeit("pp_exp_dn8", (double)TOPK * L.down_exps.stride, [&] {
                    K::iq_grouped_multi(L.down_exps.type, d_gm_dn, d_q8ff, d_parts, d_gm_ncols, d_gm_row, d_gm_dst,
                                        kGmCols, FF, LAT, TOPK, FF / 32, 8, stream);
                });
            }
        }
        // every layer's residency table maps expert e to slot e % layer capacity, so the replay runs ten distinct
        // experts per MoE layer (no L2 reuse of one slot)
        std::vector<uint8_t*> tab((size_t)NE);
        for (int li = 0; li < NL; ++li) {
            if (m->layers[li].ffn != 2) continue;
            uint8_t* base = slots[li].base;
            for (int e = 0; e < NE; ++e) {
                const size_t s = base ? (size_t)(e % slots[li].capacity()) : 0;
                tab[(size_t)e] = base ? base + s * slots[li].stride + slots[li].up_off : nullptr;
            }
            CK(cudaMemcpy(d_up_tab[li], tab.data(), (size_t)NE * sizeof(void*), cudaMemcpyHostToDevice));
            for (int e = 0; e < NE; ++e) {
                const size_t s = base ? (size_t)(e % slots[li].capacity()) : 0;
                tab[(size_t)e] = base ? base + s * slots[li].stride + slots[li].dn_off : nullptr;
            }
            CK(cudaMemcpy(d_dn_tab[li], tab.data(), (size_t)NE * sizeof(void*), cudaMemcpyHostToDevice));
        }
        CK(cudaStreamSynchronize(stream));
        if (moe_li >= 0) {
            const Layer& LM = m->layers[moe_li];
            layer_main(moe_li);   // its route kernel points d_up_ptrs at this layer's slots
            CK(cudaStreamSynchronize(stream));
            const double b = (double)TOPK * (LM.up_exps.stride + LM.down_exps.stride) + mat_bytes(LM.up_shexp) +
                             mat_bytes(LM.down_shexp);
            timeit("moe_gpu", b, [&] { moe_gpu(LM); });
            // the grouped launches alone, walking the slots so the reads come from VRAM (no L2 reuse)
            if (slots[moe_li].base) {
                const int nsl = slots[moe_li].capacity();
                auto rot = [&](const char* name, bool up, bool down, double rb) {
                    CK(cudaStreamSynchronize(stream));
                    CK(cudaEventRecord(e0, stream));
                    for (int i = 0; i < iters; ++i) {
                        for (int k = 0; k < TOPK; ++k) {
                            uint8_t* base =
                                slots[moe_li].base + (size_t)((i * TOPK + k) % nsl) * slots[moe_li].stride;
                            p_up[k] = base + slots[moe_li].up_off;
                            p_dn[k] = base + slots[moe_li].dn_off;
                            p_dst[k] = k;
                        }
                        CK(cudaMemcpyAsync(d_up_ptrs, p_up, (size_t)TOPK * sizeof(void*), cudaMemcpyHostToDevice,
                                           stream));
                        CK(cudaMemcpyAsync(d_dn_ptrs, p_dn, (size_t)TOPK * sizeof(void*), cudaMemcpyHostToDevice,
                                           stream));
                        if (up)
                            K::iq_grouped(LM.up_exps.type, d_up_ptrs, d_q8lat, d_ff, nullptr, LAT, FF, TOPK, 0, stream);
                        if (down)
                            K::iq_grouped(LM.down_exps.type, d_dn_ptrs, d_q8ff, d_parts, d_dst_row, FF, LAT, TOPK,
                                          FF / 32, stream);
                    }
                    CK(cudaEventRecord(e1, stream));
                    CK(cudaEventSynchronize(e1));
                    float t = 0.f;
                    CK(cudaEventElapsedTime(&t, e0, e1));
                    const double per = t / (double)iters;
                    std::fprintf(stderr, "bench-gpu: %-14s %8.3f ms  %7.1f GB/s\n", name, per, rb / (per * 1e6));
                };
                rot("experts_up", true, false, (double)TOPK * LM.up_exps.stride);
                rot("experts_down", false, true, (double)TOPK * LM.down_exps.stride);
                rot("experts_both", true, true, (double)TOPK * (LM.up_exps.stride + LM.down_exps.stride));
            }
            // the route kernel alone
            CK(cudaStreamSynchronize(stream));
            CK(cudaEventRecord(e0, stream));
            for (int i = 0; i < iters; ++i)
                k_route_topk<<<1, 256, 0, stream>>>(d_router, d_bias[moe_li], NE, d_up_tab[moe_li], d_dn_tab[moe_li],
                                                    m->expert_scale, 6.103515625e-5f, d_wts, d_up_ptrs, d_dn_ptrs,
                                                    p_route_ids, p_flag, d_latent, p_latent, (K::Q8_1Block*)d_q8lat,
                                                    LAT);
            CK(cudaEventRecord(e1, stream));
            CK(cudaEventSynchronize(e1));
            float t = 0.f;
            CK(cudaEventElapsedTime(&t, e0, e1));
            std::fprintf(stderr, "bench-gpu: %-14s %8.3f ms\n", "route_topk", t / (float)iters);
        }
        // per-graph breakdown: each decode graph replayed on its own, summed per layer type
        auto attn_bytes = [&](const Layer& L) -> double {
            if (L.attn == 0)
                return (double)(mat_bytes(L.wq) + mat_bytes(L.wk) + mat_bytes(L.wv) + mat_bytes(L.wg) + mat_bytes(L.wo) +
                                mat_bytes(L.walpha) + mat_bytes(L.wbeta));
            return (double)(mat_bytes(L.aq) + mat_bytes(L.ak) + mat_bytes(L.av) + mat_bytes(L.ao) + mat_bytes(L.iq_k) +
                            mat_bytes(L.iq_b) + mat_bytes(L.iproj));
        };
        auto moe_pre_bytes = [&](const Layer& L) -> double {
            return (double)(mat_bytes(L.gate_inp) + mat_bytes(L.latent_down) + mat_bytes(L.up_shexp) +
                            mat_bytes(L.down_shexp)) +
                   (double)TOPK * (L.up_exps.stride + L.down_exps.stride);
        };
        struct Cat {
            const char* name;
            double ms = 0, bytes = 0;
            int n = 0;
        };
        Cat cats[5] = {{"gdp+ffn pre"}, {"gdp moe pre"}, {"gdp none pre"}, {"dsa moe pre"}, {"moe tail"}};
        auto graph_ms = [&](Graph& g, const std::function<void()>& body) -> double {
            ensure_graph(g, body);
            if (g.ex) {
                CK(cudaGraphLaunch(g.ex, stream));
                CK(cudaStreamSynchronize(stream));
                CK(cudaEventRecord(e0, stream));
                for (int i = 0; i < iters; ++i) CK(cudaGraphLaunch(g.ex, stream));
            } else {
                body();
                CK(cudaStreamSynchronize(stream));
                CK(cudaEventRecord(e0, stream));
                for (int i = 0; i < iters; ++i) body();
            }
            CK(cudaEventRecord(e1, stream));
            CK(cudaEventSynchronize(e1));
            float t = 0.f;
            CK(cudaEventElapsedTime(&t, e0, e1));
            return t / (double)iters;
        };
        double bytes = 0;
        for (int li = 0; li < NL; ++li) {
            const Layer& L = m->layers[li];
            const double ms = graph_ms(g_pre[li], [&] { layer_main(li); });
            const int ci = L.ffn == 1 ? 0 : L.ffn == 0 ? 2 : L.attn == 0 ? 1 : 3;
            cats[ci].ms += ms;
            cats[ci].n += 1;
            double b = attn_bytes(L);
            if (L.ffn == 1) b += (double)(mat_bytes(L.ffn_up) + mat_bytes(L.ffn_down));
            if (L.ffn == 2) b += moe_pre_bytes(L);
            cats[ci].bytes += b;
            bytes += b;
            if (L.ffn != 2) continue;
            const double tm = graph_ms(g_tail[li], [&] { moe_tail(L); });
            cats[4].ms += tm;
            cats[4].n += 1;
            cats[4].bytes += (double)mat_bytes(L.latent_up);
            bytes += (double)mat_bytes(L.latent_up);
        }
        for (const Cat& c : cats)
            if (c.n)
                std::fprintf(stderr, "bench-gpu: %-14s %8.3f ms (%2d graphs, %5.3f ms each)  %7.1f GB/s\n", c.name,
                             c.ms, c.n, c.ms / c.n, c.bytes / (c.ms * 1e6));
        // the merged decode segments (what a decode token actually launches: one graph per MoE layer)
        const int nseg = (int)moe_layers.size();
        for (int k = 0; k <= nseg; ++k) ensure_graph(g_seg[k], [&] { seg_body(k); });
        timeit("all-layers", bytes, [&] {
            for (int k = 0; k <= nseg; ++k) CK(cudaGraphLaunch(g_seg[k].ex, stream));
        });
        CK(cudaEventDestroy(e0));
        CK(cudaEventDestroy(e1));
    }

    // An identical warm-read prompt can also reuse its final logits.
    // A cancelled partial chunk may not have computed the head: only an
    // extension can reuse that state, never an identical prompt.
    size_t match_prefix(const std::vector<int32_t>& ids) const {
        const size_t held = (size_t)pos;
        if (held != live.size() || held > ids.size() ||
            (held == ids.size() && !held_logits_valid)) return 0;
        return std::equal(live.begin(), live.end(), ids.begin()) ? held : 0;
    }

    void save_prompt_checkpoint(const std::vector<int32_t>& ids) {
        if (ids.empty() || ids.size() != (size_t)pos || !held_logits_valid ||
            ids == prompt_checkpoint_ids) return;
        constexpr size_t conv_n = (size_t)GDP_CH * 3;
        constexpr size_t state_n = (size_t)GDP_G * 64 * GDP_D;
        size_t n = VOCAB;
        for (const auto& s : gdp) if (s.conv) n += conv_n + state_n;
        prompt_checkpoint_ids.clear();
        prompt_checkpoint_data.resize(n);
        float* dst = prompt_checkpoint_data.data();
        for (const auto& s : gdp) if (s.conv) {
            CK(cudaMemcpyAsync(dst, s.conv, conv_n * sizeof(float), cudaMemcpyDeviceToHost, stream));
            dst += conv_n;
            CK(cudaMemcpyAsync(dst, s.state, state_n * sizeof(float), cudaMemcpyDeviceToHost, stream));
            dst += state_n;
        }
        CK(cudaMemcpyAsync(dst, d_logits, (size_t)VOCAB * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        prompt_checkpoint_ids = ids;
    }

    size_t restore_prompt_checkpoint(const std::vector<int32_t>& ids) {
        const size_t n = prompt_checkpoint_ids.size();
        if (!n || n > ids.size() || n > (size_t)pos ||
            !std::equal(prompt_checkpoint_ids.begin(), prompt_checkpoint_ids.end(), ids.begin())) return 0;
        constexpr size_t conv_n = (size_t)GDP_CH * 3;
        constexpr size_t state_n = (size_t)GDP_G * 64 * GDP_D;
        const float* src = prompt_checkpoint_data.data();
        for (const auto& s : gdp) if (s.conv) {
            CK(cudaMemcpyAsync(s.conv, src, conv_n * sizeof(float), cudaMemcpyHostToDevice, stream));
            src += conv_n;
            CK(cudaMemcpyAsync(s.state, src, state_n * sizeof(float), cudaMemcpyHostToDevice, stream));
            src += state_n;
        }
        CK(cudaMemcpyAsync(d_logits, src, (size_t)VOCAB * sizeof(float), cudaMemcpyHostToDevice, stream));
        CK(cudaStreamSynchronize(stream));
        pos = (int)n;
        held_logits_valid = true;
        live = prompt_checkpoint_ids;
        return n;
    }

    void copy_logits_host() {
        CK(cudaMemcpyAsync(h_logits.data(), d_logits, (size_t)VOCAB * 4, cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
    }
};

std::vector<int> topk(const std::vector<float>& v, int n) {
    std::vector<int> idx(v.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + n, idx.end(),
                      [&](int a, int b) { return v[(size_t)a] == v[(size_t)b] ? a < b : v[(size_t)a] > v[(size_t)b]; });
    idx.resize((size_t)n);
    return idx;
}

// Isolate matrix products from recurrence, routing and changing GPU/CPU residency.
// Compare the existing MMVQ math and MMQ on the exact same input and weight bytes.
int test_mmq_products(Engine& E, const Model& model) {
    constexpr int T = TDEFAULT;
    float* x = dalloc_t<float>((size_t)T * FFD);
    float* legacy = dalloc_t<float>((size_t)T * FFD);
    float* result = dalloc_t<float>((size_t)T * FFD);
    std::vector<float> hx((size_t)T * FFD);
    uint32_t rng = 123456789u;
    for (float& f : hx) {
        rng = rng * 1664525u + 1013904223u;
        f = ((int)(rng >> 16) - 32768) / 32768.f;
    }
    CK(cudaMemcpy(x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
    int cases = 0;
    bool finite = true;
    std::set<std::tuple<int,int,int,int>> seen;
    auto compare = [&](const char* label, int type, int rows, int cols, const uint8_t* weights,
                       size_t stride, int groups, bool guarded) {
        if (rows > FFD || cols > FFD || !E.can_mmq(type, rows, cols, guarded)) return;
        if (E.prefill_kernel == PrefillKernel::SameQ8 && !iq_mmq_type(type)) return;
        if (!seen.emplace(type, rows, cols, groups).second) return;
        const int per = T / groups;
        // Same deterministic 32 activation rows, partitioned between either one or two matrices.
        for (int g = 0; g < groups; ++g) {
            for (int j = 0; j < per; j += TLEGACY) {
                const int n = std::min(TLEGACY, per - j), o = g * per + j;
                K::quantize_q8_1_rows(x + (size_t)o * cols, n, cols, E.d_q8, E.stream);
                K::iq_mmvq(type, weights + (size_t)g * stride, E.d_q8,
                           legacy + (size_t)o * rows, cols, rows, n, E.stream);
            }
        }
        int32_t bounds[3] = {0, per, T};
        CK(cudaMemcpyAsync(E.d_mmq_bounds, bounds, (groups + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, E.stream));
        if (E.prefill_kernel == PrefillKernel::SameQ8) {
            K::quantize_q8_1_rows(x, T, cols, E.d_mmq_input, E.stream);
            E.pack_mmq_q8(E.d_mmq_input, nullptr, cols, T);
        } else MMQ::quantize(x, nullptr, E.d_mmq_q, type, cols, cols, T, E.stream);
        MMQ::Product p;
        p.w = weights; p.type = type; p.w_rows = rows; p.w_cols = cols;
        p.expert_bytes = stride; p.n = groups; p.xq = E.d_mmq_q;
        p.bounds = E.d_mmq_bounds; p.ids = E.d_mmq_ident;
        p.total_rows = T; p.max_rows = per; p.dst = result; p.ld_dst = rows;
        E.mmq_ctx->run(p, E.stream);
        const size_t n = (size_t)T * rows;
        std::vector<float> a(n), b(n);
        CK(cudaMemcpyAsync(a.data(), legacy, n * 4, cudaMemcpyDeviceToHost, E.stream));
        CK(cudaMemcpyAsync(b.data(), result, n * 4, cudaMemcpyDeviceToHost, E.stream));
        CK(cudaStreamSynchronize(E.stream));
        double diff2 = 0., norm2 = 0., got2 = 0., dot = 0.;
        float mx = 0.f;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { finite = false; mx = INFINITY; break; }
            const double d = (double)b[i] - a[i];
            diff2 += d*d; norm2 += (double)a[i]*a[i]; got2 += (double)b[i]*b[i]; dot += (double)a[i]*b[i];
            mx = std::max(mx, (float)std::abs(d));
        }
        ++cases;
        std::fprintf(stderr, "mmq-product %s %s %dx%d groups=%d: max_abs=%g rel_rmse=%g cosine=%.8f\n",
                     label, strata::ggml_type_name(type), rows, cols, groups, mx,
                     std::sqrt(diff2 / std::max(1e-30, norm2)),
                     dot / std::sqrt(std::max(1e-30, norm2 * got2)));
    };
    auto dense = [&](const char* label, const Mat& w) {
        if (w.d) compare(label, w.type, w.n_out, w.n_in, w.d, mat_bytes(w), 1, false);
    };
    for (const Layer& l : model.layers) {
        if (l.attn == 0) {
            dense("gdp-q", l.wq); dense("gdp-k", l.wk); dense("gdp-v", l.wv);
            dense("gdp-gate", l.wg); dense("gdp-out", l.wo);
        } else {
            dense("dsa-q", l.aq); dense("dsa-k", l.ak); dense("dsa-v", l.av);
            dense("dsa-out", l.ao); dense("index-q", l.iq_b); dense("index-k", l.iq_k);
        }
        if (l.ffn == 1) { dense("dense-up", l.ffn_up); dense("dense-down", l.ffn_down); }
        if (l.ffn == 2) {
            dense("shared-up", l.up_shexp); dense("shared-down", l.down_shexp);
            dense("latent-down", l.latent_down); dense("latent-up", l.latent_up);
            dense("router", l.gate_inp);
            auto expert = [&](const char* label, const ExpMat& m, int rows, int cols) {
                if (!E.can_mmq(m.type, rows, cols, true) || seen.count(std::make_tuple(m.type, rows, cols, 2))) return;
                // Two actual experts, one contiguous guarded matrix group.
                CK(cudaMemcpyAsync(E.d_mmq_w, m.h, 2 * m.stride, cudaMemcpyHostToDevice, E.stream));
                CK(cudaMemsetAsync(E.d_mmq_w + 2 * m.stride, 0, MMQ::kSlotGuard, E.stream));
                compare(label, m.type, rows, cols, E.d_mmq_w, m.stride, 2, true);
            };
            expert("expert-up", l.up_exps, FF, LAT);
            expert("expert-down", l.down_exps, LAT, FF);
        }
    }
    CK(cudaFree(x)); CK(cudaFree(legacy)); CK(cudaFree(result));
    std::fprintf(stderr, "mmq-products: %d distinct cases, finite=%s (diagnostic, not an accuracy threshold)\n",
                 cases, finite ? "yes" : "no");
    return cases && finite ? 0 : 2;
}

// ------------------------------------------------------------------------------------------------ serve

struct Serve {
    Engine& E;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> lines;
    bool eof = false;
    std::atomic<bool> stop{false};
    std::string profile_save;
    double profile_save_every = 1.0; // minutes; zero saves only on shutdown
    Clock::time_point last_profile_save = Clock::now();
    bool profile_saved = false;

    static void out(const std::string& s) {
        std::printf("%s\n", s.c_str());
        std::fflush(stdout);
    }
    static void err(const std::string& s) { out("ERR " + s); }

    void request(const std::string& line) {
        const bool geni = line.rfind("GENI ", 0) == 0;
        if (!geni && line.rfind("GEN ", 0) != 0) {
            err("expected: GEN <max_new> [key=value ...] <id,id,...>");
            return;
        }
        char* p = const_cast<char*>(line.c_str()) + (geni ? 5 : 4);
        const long long max_new = std::strtoll(p, &p, 10);
        Sampling smp;
        for (;;) {
            while (*p == ' ') ++p;
            char* st0 = p;
            while (*p && *p != ' ') ++p;
            const std::string tk(st0, (size_t)(p - st0));
            const size_t eq = tk.find('=');
            if (tk.empty() || eq == std::string::npos) {
                p = st0;
                break;
            }
            const std::string key = tk.substr(0, eq);
            const char* v = tk.c_str() + eq + 1;
            if (key == "temperature") smp.temperature = std::strtof(v, nullptr);
            else if (key == "top_p") smp.top_p = std::strtof(v, nullptr);
            else if (key == "top_k") smp.top_k = std::atoi(v);
            else if (key == "min_p") smp.min_p = std::strtof(v, nullptr);
            else if (key == "penalty_last_n") smp.last_n = std::atoi(v);
            else if (key == "penalty_repeat") smp.repeat = std::strtof(v, nullptr);
            else if (key == "penalty_freq") smp.freq = std::strtof(v, nullptr);
            else if (key == "penalty_present") smp.present = std::strtof(v, nullptr);
            else if (key == "seed") smp.seed = std::strtoull(v, nullptr, 10);
        }
        if (!std::isfinite(smp.temperature) || smp.temperature < 0.f ||
            !std::isfinite(smp.top_p) || smp.top_p <= 0.f || smp.top_p > 1.f ||
            !std::isfinite(smp.min_p) || smp.min_p < 0.f || smp.min_p > 1.f ||
            smp.top_k < 0 || smp.top_k > VOCAB || smp.last_n < -1 ||
            !std::isfinite(smp.repeat) || smp.repeat <= 0.f ||
            !std::isfinite(smp.freq) || !std::isfinite(smp.present)) {
            err("invalid NemoChonk sampling parameters");
            return;
        }
        if (smp.temperature > 0.f && !smp.seed) {
            std::random_device rng;
            smp.seed = ((uint64_t)rng() << 32) | rng();
        }
        if (geni) {
            err("vision (GENI) is not supported yet");
            return;
        }
        const std::vector<int32_t> ids = parse_ids(p);
        if (max_new < 1 || ids.empty()) {
            err("bad request: max_new or the ids");
            return;
        }
        if (ids.size() > (size_t)E.ctx || max_new > E.ctx - (int64_t)ids.size()) {
            err("prompt + max_new exceeds the context");
            return;
        }
        for (int32_t t : ids)
            if (t < 0 || t >= VOCAB) {
                err("a token id is outside the vocabulary");
                return;
            }
        stop.store(false);
        const auto t0 = Clock::now();
        // The held prefix: the state (KV rows, the recurrent GDP state) sits at E.pos.  It can only be continued
        // when the new prompt extends it exactly; a shorter shared prefix would need a rewind the recurrent state
        // cannot do, so it is a fresh start (position 0).
        size_t reuse = E.match_prefix(ids);
        if (reuse < (size_t)E.pos) reuse = 0;
        if (!reuse) reuse = E.restore_prompt_checkpoint(ids);
        if (!reuse) E.reset();
        E.pos = (int)reuse;
        if (reuse) out("RESUME " + std::to_string(reuse));
        const int64_t fresh = (int64_t)ids.size() - (int64_t)reuse;
        E.live.resize(reuse);
        E.live.insert(E.live.end(), ids.begin() + (long)reuse, ids.end());
        bool cancelled = false;
        if (!fresh) out("PP " + std::to_string(reuse) + " " + std::to_string(ids.size()) + " 0 0");
        const double pp_cpu0 = E.stat_cpu_ms, pp_wait0 = E.stat_sync_ms;
        const uint64_t pp_hits0 = E.stat_hit, pp_misses0 = E.stat_miss;
        const int64_t processed = E.process(ids.data() + reuse, fresh, [&](int64_t done) -> bool {
            // The last chunk has an async GPU tail/head. Account for it
            // in prefill, not in the first decode sample.
            if (done == fresh) CK(cudaStreamSynchronize(E.stream));
            const double ms = ms_since(t0);
            char buf[160];
            std::snprintf(buf, sizeof buf, "PP %lld %lld %.0f %.1f", (long long)(reuse + done), (long long)ids.size(), ms,
                          (double)done / std::max(1e-9, ms / 1000.0));
            out(buf);
            E.write_residency();
            if (stop.load() && done < fresh) {
                cancelled = true;
                return false;
            }
            return true;
        });
        E.live.resize(reuse + (size_t)processed);
        if (!cancelled && E.live.size() == ids.size()) E.save_prompt_checkpoint(ids);
        const double prompt_ms = ms_since(t0);
        const uint64_t pp_hits = E.stat_hit - pp_hits0, pp_misses = E.stat_miss - pp_misses0;
        const double pp_cpu = E.stat_cpu_ms - pp_cpu0, pp_wait = E.stat_sync_ms - pp_wait0;
        const double tg_cpu0 = E.stat_cpu_ms, tg_wait0 = E.stat_sync_ms;
        double sample_wait_ms = 0.;
        int generated = 0;
        std::string finish = cancelled ? "cancel" : "length";
        std::vector<int32_t> reply{ids.back()}; // same penalty window as the other HotRod engines
        const bool penalty_prompt = K::penalty_counts_prompt(std::getenv("STRATA_PENALTY_PROMPT"));
        const ScopedNemoAffinity decode_affinity(E.use_hotrod_pool ? E.decode_host_core : -1);
        const auto d0 = Clock::now();
        const uint64_t hits0 = E.stat_hit, misses0 = E.stat_miss;
        auto token_at = Clock::now();
        while (!cancelled) {
            if (stop.load()) {
                finish = "cancel";
                break;
            }
            if (generated > 1) E.tuner_token(ms_since(token_at));   // the first token of a request is not the steady state
            token_at = Clock::now();
            const auto sample_start = Clock::now();
            const int tok = E.pick(smp, generated, penalty_prompt ? E.live : reply);
            sample_wait_ms += ms_since(sample_start);
            char buf[64];
            std::snprintf(buf, sizeof buf, "T %d", tok);
            out(buf);
            ++generated;
            if (tok == EOS) {
                finish = "stop";
                break;
            }
            reply.push_back(tok);
            if (generated >= max_new) break;
            if (stop.load()) {
                finish = "cancel";
                break;
            }
            E.process(&tok, 1, nullptr);
            E.live.push_back(tok);   // the state now holds it: the next prompt can extend this prefix
            E.write_residency();
            if (!profile_save.empty() && profile_save_every > 0 && generated % 256 == 0 &&
                ms_since(last_profile_save) >= profile_save_every * 60000.0) {
                if (E.save_profile(profile_save)) profile_saved = true;
                last_profile_save = Clock::now();
            }
        }
        const double decode_ms = ms_since(d0);
        char buf[256];
        const uint64_t hits = E.stat_hit - hits0, misses = E.stat_miss - misses0;
        std::fprintf(stderr, "nemochonk: request pp=%lld reused=%zu %.1f tok/s cpu=%.2fms route_wait=%.2fms hit=%.1f%%; "
                     "tg=%d %.1f tok/s cpu=%.2fms/tok route_wait=%.2fms/tok sample+gpu_tail=%.2fms/tok hit=%.1f%%\n",
                     (long long)processed, reuse, processed * 1000. / std::max(1., prompt_ms),
                     pp_cpu, pp_wait, pp_hits + pp_misses ? 100. * pp_hits / (pp_hits + pp_misses) : 0.,
                     generated, generated > 1 ? generated * 1000. / std::max(1., decode_ms) : 0.,
                     (E.stat_cpu_ms - tg_cpu0) / std::max(1, generated),
                     (E.stat_sync_ms - tg_wait0) / std::max(1, generated),
                     sample_wait_ms / std::max(1, generated), hits + misses ? 100. * hits / (hits + misses) : 0.);
            E.tier_report();
            E.tuner_report();
        std::snprintf(buf, sizeof buf, "DONE %d %zu %.0f %.0f %s 0 0 %zu %llu %llu", generated, ids.size(), prompt_ms, decode_ms,
                      finish.c_str(), reuse, (unsigned long long)hits, (unsigned long long)(hits + misses));
        E.write_residency(true);
        E.timeline_flush(true);
        out(buf);
    }

    void run() {
        char buf[512];
        const size_t cache_bytes = E.expert_cache_bytes();
        const char* kv_names[] = {"f32", "fp16", "int8", "q4_0", "k8v4"};
        std::snprintf(buf, sizeof buf, "INFO arch=nemochonk context=%d expert_slots=%d expert_cache_mib=%zu kv=%s pool_workers=%d prefill_cap=%d",
                      E.ctx, E.expert_slot_count(), cache_bytes >> 20, kv_names[E.kv_mode], E.threads, E.chunk_max);
        E.write_residency(true);
        out(buf);
        std::snprintf(buf, sizeof buf, "READY %d stop", E.ctx);
        out(buf);
        std::thread reader([&] {
            std::string l;
            while (std::getline(std::cin, l)) {
                if (l == "STOP") {
                    stop.store(true);
                    continue;
                }
                {
                    std::lock_guard<std::mutex> g(mu);
                    lines.push_back(l);
                }
                cv.notify_one();
                if (l == "QUIT") break; // allow the reader to be joined before destroying Serve
            }
            {
                std::lock_guard<std::mutex> g(mu);
                eof = true;
            }
            cv.notify_one();
        });
        for (;;) {
            std::string line;
            {
                std::unique_lock<std::mutex> lk(mu);
                while (lines.empty() && !eof) {
                    if (!cv.wait_for(lk, std::chrono::seconds(2), [&] { return !lines.empty() || eof; })) {
                        lk.unlock();
                        E.write_residency();
                        lk.lock();
                    }
                }
                if (lines.empty()) break;
                line = std::move(lines.front());
                lines.pop_front();
            }
            if (line == "QUIT") break;
            request(line);
            if (!profile_save.empty() && profile_save_every > 0 &&
                (!profile_saved || ms_since(last_profile_save) >= profile_save_every * 60000.0)) {
                if (!E.save_profile(profile_save))
                    std::fprintf(stderr, "nemochonk: could not write %s\n", profile_save.c_str());
                else profile_saved = true;
                last_profile_save = Clock::now();
            }
        }
        if (reader.joinable()) reader.join();
    }
};

}  // namespace

// ------------------------------------------------------------------------------------------------ entry

int strata::nemochonk::run(int argc, char** argv) {
    try {
        std::string model_path, profile, profile_save, cache_layout = "auto";
        int ctx = 8192, chunk = TAUTO, threads = std::min(8, (int)std::thread::hardware_concurrency());
        int prefill_threads = 0;
        int expert_slots = -1;  // -1 auto, 0 = no GPU expert slots
        int reserve_mib = 512;
        double expert_vram_gib = -1.0, profile_save_every = 1.0;
        bool serve_mode = false, check = false, no_graph = false, no_cpu = false, pp_varied = false, pp_profile = false;
        int kv_mode = 0;
        bool adaptive_cache = true, test_dsa = false, split_dsa = true, test_attention = false;
        std::string expert_host = "auto";
        bool test_prefill = false, test_products = false, test_exact = false, test_sampling = false;
        GdpPrefill gdp_prefill = GdpPrefill::Register;
        bool prefill_cpu_overlap = true, test_q8 = false, fast_exact = true, test_decode_exact = false;
        bool use_hotrod_pool = true;
        KC::PoolAffinity pool_affinity = KC::PoolAffinity::Auto;
        PrefillKernel prefill_kernel = PrefillKernel::MMVQ;
        int bench_prefix = 0;
        std::vector<int32_t> ids;
        int predict = 32, bench_tg = 0, bench_pp = 0, bench_warmup = 1, bench_gpu = 0;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto val = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
                return argv[++i];
            };
            if (a == "--native" || a == "--model") model_path = val();
            else if (a == "--serve") serve_mode = true;
            else if (a == "--max-context") ctx = std::stoi(val());
            else if (a == "--prefill") {
                const std::string v = val();
                chunk = v == "auto" ? TAUTO : v.rfind("auto:", 0) == 0 ? std::min(TAUTO, std::stoi(v.substr(5))) : std::stoi(v);
            } else if (a == "--prefill-kernel") {
                prefill_kernel = parse_prefill_kernel(val());
            } else if (a == "--prefill-cpu-overlap") {
                const auto v = val();
                if (v != "on" && v != "off") throw std::runtime_error("--prefill-cpu-overlap must be on or off");
                prefill_cpu_overlap = v == "on";
            } else if (a == "--nemo-fast-exact") {
                const auto v = val();
                if (v != "on" && v != "off") throw std::runtime_error("--nemo-fast-exact must be on or off");
                fast_exact = v == "on";
            } else if (a == "--gdp-prefill") {
                const auto v = val();
                if (v == "register") gdp_prefill = GdpPrefill::Register;
                else if (v == "tiled") gdp_prefill = GdpPrefill::Tiled;
                else if (v == "legacy") gdp_prefill = GdpPrefill::Legacy;
                else throw std::runtime_error("--gdp-prefill must be register, tiled or legacy");
            } else if (a == "--chunk") {
                chunk = std::stoi(val());
            } else if (a == "--pool-workers" || a == "-t" || a == "--threads") {
                const std::string v = val();
                if (v != "auto") threads = std::stoi(v);
            }
            else if (a == "--nemo-prefill-workers") {
                const auto v = val();
                prefill_threads = v == "auto" ? 0 : std::stoi(v);
                if (v != "auto" && prefill_threads < 1) throw std::runtime_error("--nemo-prefill-workers must be auto or positive");
            }
            else if (a == "--nemo-cpu-pool") {
                const auto v = val();
                if (v != "hotrod" && v != "omp") throw std::runtime_error("--nemo-cpu-pool must be hotrod or omp");
                use_hotrod_pool = v == "hotrod";
            }
            else if (a == "--pool-affinity") {
                const auto v = val();
                if (v == "auto") pool_affinity = KC::PoolAffinity::Auto;
                else if (v == "p-cores") pool_affinity = KC::PoolAffinity::PCores;
                else if (v == "all") pool_affinity = KC::PoolAffinity::All;
                else throw std::runtime_error("--pool-affinity must be auto, p-cores or all");
            }
            else if (a == "--tokens") ids = parse_ids(val().c_str());
            else if (a == "--predict") predict = std::stoi(val());
            else if (a == "--check") check = true;
            else if (a == "--test-prefill-parity") test_prefill = true;
            else if (a == "--test-mmq-q8-prefill") { test_prefill = true; test_q8 = true; }
            else if (a == "--test-exact-prefill") { test_prefill = true; test_exact = true; }
            else if (a == "--test-exact-decode") test_decode_exact = true;
            else if (a == "--test-mmq-products") test_products = true;
            else if (a == "--test-dsa-topk") test_dsa = true;
            else if (a == "--test-nemo-sampling") test_sampling = true;
            else if (a == "--test-dsa-attn") test_attention = true;
            else if (a == "--dsa-attn") {
                const std::string v = val();
                if (v == "split") split_dsa = true;
                else if (v == "legacy") split_dsa = false;
                else throw std::runtime_error("--dsa-attn must be split or legacy");
            }
            else if (a == "--expert-host") {
                const std::string v = val();
                if (v != "ram" && v != "mmap" && v != "auto")
                    throw std::runtime_error("--expert-host must be auto, mmap or ram");
                expert_host = v;
            }
            else if (a == "--bench-prefix") bench_prefix = std::stoi(val());
            else if (a == "--expert-cache-layout") {
                cache_layout = val();
                if (cache_layout != "auto" && cache_layout != "uniform" && cache_layout != "profile")
                    throw std::runtime_error("--expert-cache-layout must be auto, uniform or profile");
            }
            else if (a == "--expert-cache-policy") {
                const std::string v = val();
                if (v == "adaptive") adaptive_cache = true;
                else if (v == "lru") adaptive_cache = false;
                else throw std::runtime_error("--expert-cache-policy must be adaptive or lru");
            }
            else if (a == "--bench-tg") bench_tg = std::stoi(val());
            else if (a == "--bench-pp") bench_pp = std::stoi(val());
            else if (a == "--bench-pp-varied") pp_varied = true;
            else if (a == "--bench-pp-profile") pp_profile = true;
            else if (a == "--bench-warmup") bench_warmup = std::stoi(val());
            else if (a == "--bench-gpu") bench_gpu = std::stoi(val());
            else if (a == "--expert-slots" || a == "--expert-cache") {
                const std::string v = val();
                expert_slots = v == "auto" ? -1 : std::stoi(v);
            } else if (a == "--vram-reserve-mib") reserve_mib = std::stoi(val());
            else if (a == "--expert-vram") {
                expert_vram_gib = std::stod(val());
                if (!std::isfinite(expert_vram_gib) || expert_vram_gib < 0)
                    throw std::runtime_error("--expert-vram must be a non-negative GiB budget");
            }
            else if (a == "--expert-profile") profile = val();
            else if (a == "--expert-profile-save") profile_save = val();
            else if (a == "--expert-profile-save-every") {
                profile_save_every = std::stod(val());
                if (!std::isfinite(profile_save_every) || profile_save_every < 0)
                    throw std::runtime_error("--expert-profile-save-every must be non-negative");
            }
            else if (a == "--no-graph") no_graph = true;
            else if (a == "--bench-no-cpu") no_cpu = true;
            else if (a == "--kv") {
                const std::string v = val();
                if (v == "f32") kv_mode = 0;
                else if (v == "f16" || v == "fp16") kv_mode = 1;
                else if (v == "int8") kv_mode = 2;
                else if (v == "q4_0" || v == "q4") kv_mode = 3;
                else if (v == "k8v4") kv_mode = 4;
                else throw std::runtime_error("--kv " + v + " is not supported (f32, fp16, int8, q4_0, k8v4)");
            } else if (a == "--mtp") {
                const std::string v = val();
                if (v != "0") throw std::runtime_error("--mtp is not implemented yet");
            } else if (a == "--no-mtp") {
                // setup's own switch for the families with a draft block: this path has no draft
            } else {
                throw std::runtime_error("unknown flag: " + a);
            }
        }
        if (model_path.empty()) throw std::runtime_error("usage: strata --native MODEL.gguf [--serve | --tokens ...]");
        if (test_sampling) return test_nemo_sampling();
        if (test_dsa) return test_dsa_topk();
        if (test_attention) return test_dsa_attention();
        if (test_prefill) {
            if (ctx < 96) throw std::runtime_error("--test-prefill-parity requires context >=96");
        }
        if (!KC::cpu_avx2_ok()) throw std::runtime_error("the CPU expert kernels need AVX2");
        if (ctx < TLEGACY || ctx > (1 << 20)) throw std::runtime_error("--max-context out of range");
        if (chunk < 1 || threads < 1 || expert_slots < -1 || reserve_mib < 0 ||
            predict < 1 || bench_tg < 0 || bench_pp < 0 || bench_warmup < 0 || bench_gpu < 0)
            throw std::runtime_error("invalid negative or zero engine option");
        if (pp_profile && bench_pp <= 0) throw std::runtime_error("--bench-pp-profile requires --bench-pp");
        if (bench_prefix < 0 || (bench_prefix > 0 && bench_tg == 0))
            throw std::runtime_error("--bench-prefix requires --bench-tg and a non-negative prefix length");
        if (bench_pp > ctx || (bench_tg > 0 && (int64_t)bench_tg + bench_warmup + bench_prefix > ctx))
            throw std::runtime_error("benchmark exceeds --max-context");
        if (no_cpu && !bench_gpu && !bench_tg && !bench_pp)
            throw std::runtime_error("--bench-no-cpu is diagnostic only");
        // Preserve the 32-row ceiling for experimental approximate MMQ policies.
        const int limit = (prefill_kernel == PrefillKernel::MMVQ || prefill_kernel == PrefillKernel::SameQ8) ? TMAX : TDEFAULT;
        const int chunk_rows = std::max(1, std::min(chunk, std::min(limit, ctx)));
        const int chunk_capacity = std::max(TDEFAULT, test_prefill ? std::min(TMAX, ctx) : chunk_rows);

        Model model;
        std::string err;
        if (!load_model(model_path, model, err)) {
            std::fprintf(stderr, "nemochonk: %s\n", err.c_str());
            return 2;
        }
        std::fprintf(stderr, "nemochonk: dense %.2f GiB on the GPU, %d layers (%d GDP, %d DSA), experts on the CPU\n",
                     (double)model.dense_bytes / (1 << 30), NL,
                     (int)std::count_if(model.layers.begin(), model.layers.end(),
                                        [](const Layer& l) { return l.attn == 0; }),
                     (int)std::count_if(model.layers.begin(), model.layers.end(),
                                        [](const Layer& l) { return l.attn == 1; }));
        if (!check) configure_host_experts(model, expert_host, serve_mode);
        Engine E;
        E.kv_mode = kv_mode;
        E.adaptive_cache = adaptive_cache;
        E.split_dsa = split_dsa;
        E.prefill_kernel = prefill_kernel;
        E.mmq_diagnostic = (test_prefill && !test_exact) || test_products;
        E.gdp_prefill = gdp_prefill;
        E.prompt_fused_q8 = chunk_rows > TDEFAULT;
        E.prefill_cpu_overlap = prefill_cpu_overlap;
        E.fast_exact = fast_exact;
        E.use_hotrod_pool = use_hotrod_pool;
        E.pool_affinity = pool_affinity;
        E.prefill_threads = prefill_threads;
        E.init(model, ctx, threads, chunk_capacity);
        E.use_graph = !no_graph;
        E.chunk_max = chunk_rows;
        E.skip_cpu = no_cpu;
        if (test_products) return test_mmq_products(E, model);
        std::vector<uint32_t> profile_counts;
        // A serving profile is persistent: bootstrap without a profile on the
        // first run, then warm from the last complete saved file. Explicit
        // --expert-profile remains strict (including when a file is missing).
        if (serve_mode && profile.empty() && !profile_save.empty()) {
            std::error_code ec;
            if (std::filesystem::is_regular_file(profile_save, ec)) profile = profile_save;
        }
        if (cache_layout == "profile" && (profile.empty() || expert_slots >= 0))
            throw std::runtime_error("profile expert-cache layout requires an existing profile and --expert-cache auto");
        if (!profile.empty()) {
            std::string perr;
            if (!Engine::read_profile(profile, profile_counts, perr)) {
                std::fprintf(stderr, "nemochonk: %s\n", perr.c_str());
                return 2;
            }
        }
        E.init_slots(expert_slots, reserve_mib, expert_vram_gib, profile_counts, cache_layout != "uniform");
        E.init_expert_source();
        E.init_ram_tier();
        E.init_look_ahead();
        E.init_tuner();
        if (!profile_counts.empty()) {
            E.warm_profile(profile_counts);
            E.finish_admissions();
        }
        static const char* const kv_names[] = {"f32", "fp16", "int8", "q4_0", "k8v4"};
        const int kv_bpt = 8 * (kv_row_bytes(kv_mode, false) + kv_row_bytes(kv_mode, true) + idx_row_bytes(kv_mode));
        std::fprintf(stderr,
                     "nemochonk: KV %.0f MiB %s (context %d, %d B/token), threads %d, %d GPU expert slots per MoE layer%s\n",
                     (double)ctx * kv_bpt / (1 << 20), kv_names[kv_mode], ctx, kv_bpt, E.threads, E.n_slots,
                     profile.empty() ? " (first use)" : " (uniform-equivalent profile budget)");
        std::fprintf(stderr, "nemochonk: expert cache %.1f MiB allocated\n", (double)E.expert_cache_bytes() / (1 << 20));
        std::fprintf(stderr, "nemochonk: expert cache policy %s, DSA attention %s, prefill %s:%d\n",
                     adaptive_cache ? "adaptive" : "lru", split_dsa ? "split" : "legacy",
                     prefill_name(prefill_kernel), chunk_rows);
        std::fprintf(stderr, "nemochonk: GDP prefill %s, DSA selection batched, prompt capacity %d, fused Q8 %s\n",
                     gdp_name(gdp_prefill), E.chunk_capacity, E.prompt_fused_q8 ? "on" : "off");
        std::fprintf(stderr, "nemochonk: prompt CPU/GPU overlap %s, fast exact %s\n", E.prefill_cpu_overlap ? "on" : "off", E.fast_exact ? "on" : "off");
        auto finish = [&]() {
            if (!profile_save.empty() && !E.save_profile(profile_save))
                std::fprintf(stderr, "nemochonk: could not write %s\n", profile_save.c_str());
        };
        if (check) {
            E.reset();
            return 0;
        }
        if (test_decode_exact) {
            if (ctx < 96) throw std::runtime_error("--test-exact-decode needs context >= 96");
            constexpr int steps = 8;
            const int prefix_len = ctx >= IDX_TOPK + steps + 1 ? IDX_TOPK + 1 : 64;
            std::vector<int32_t> input((size_t)prefix_len + steps);
            for (size_t i = 0; i < input.size(); ++i) input[i] = 1 + (int32_t)((i * 37) % 997);
            E.prefill_kernel = PrefillKernel::MMVQ;
            E.fast_exact = false;
            E.reset();
            E.process(input.data(), prefix_len, nullptr);
            E.finish_admissions();
            E.freeze_slots = true;
            bool ok = true;
            for (int len : {64, prefix_len}) {
                std::vector<std::vector<float>> ref;
                for (bool fast : {false, true}) {
                    E.fast_exact = false;
                    E.use_hotrod_pool = false;
                    E.clear_decode_graphs();
                    E.reset();
                    E.process(input.data(), len, nullptr);
                    // A non-multiple prefix may have captured a one-token graph.
                    E.clear_decode_graphs();
                    E.fast_exact = fast;
                    E.use_hotrod_pool = use_hotrod_pool && fast;
                    for (int i = 0; i < steps; ++i) {
                        E.process(input.data() + len + i, 1, nullptr);
                        E.copy_logits_host();
                        if (!fast) ref.push_back(E.h_logits);
                        else {
                            float mx = 0.f;
                            for (size_t j = 0; j < E.h_logits.size(); ++j) {
                                if (!std::isfinite(E.h_logits[j]) || !std::isfinite(ref[i][j]))
                                    throw std::runtime_error("nonfinite decode logits");
                                mx = std::max(mx, std::abs(E.h_logits[j] - ref[i][j]));
                            }
                            if (mx != 0.f) ok = false;
                            std::fprintf(stderr, "decode-parity prefix=%d step=%d max_abs=%g\n", len, i+1, mx);
                        }
                    }
                }
                if (len == prefix_len) break;
            }
            E.reset();
            E.process(input.data(), prefix_len, nullptr);
            std::vector<int32_t> saved(input.begin(), input.begin() + prefix_len);
            E.save_prompt_checkpoint(saved);
            E.copy_logits_host();
            const auto saved_logits = E.h_logits;
            E.process(input.data() + prefix_len, 1, nullptr);
            E.copy_logits_host();
            const auto next_logits = E.h_logits;
            if (E.restore_prompt_checkpoint(saved) != saved.size()) ok = false;
            E.copy_logits_host();
            if (E.h_logits != saved_logits) ok = false;
            E.process(input.data() + prefix_len, 1, nullptr);
            E.copy_logits_host();
            if (E.h_logits != next_logits) ok = false;
            std::fprintf(stderr, "decode-parity exact (including prompt checkpoint) %s\n", ok ? "PASS" : "FAIL");
            return ok ? 0 : 2;
        }
        if (test_prefill) {
            // Compare identical input and resident expert set. First warm the cache,
            // then prohibit any admissions/evictions while the test takes place.
            std::vector<int32_t> prompt((size_t)std::min(ctx, 160));
            for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 1 + (int32_t)((i * 37) % 997);
            E.prefill_kernel = PrefillKernel::MMVQ;
            E.fast_exact = false;
            E.gdp_prefill = GdpPrefill::Legacy;
            E.prompt_fused_q8 = false;
            E.chunk_max = TLEGACY;
            E.reset();
            E.process(prompt.data(), prompt.size(), nullptr);
            E.finish_admissions();
            E.freeze_slots = true;
            std::fprintf(stderr, "prefill-parity: fixed resident expert set, %d slots/layer\n", E.n_slots);
            auto compare_run = [&](int chunk, PrefillKernel kernel, GdpPrefill gdp, bool fused, bool overlap, bool fast = false) {
                E.fast_exact = fast;
                E.use_hotrod_pool = use_hotrod_pool && fast;
                E.prefill_cpu_overlap = overlap;
                E.prefill_kernel = kernel;
                E.gdp_prefill = gdp;
                E.prompt_fused_q8 = fused;
                E.chunk_max = chunk;
                E.reset();
                E.stat_mmq_dense = E.stat_mmq_expert = 0;
                E.stat_hit = E.stat_miss = 0;
                E.process(prompt.data(), prompt.size(), nullptr);
                E.copy_logits_host();
                return E.h_logits;
            };
            const auto ref = compare_run(TLEGACY, PrefillKernel::MMVQ, GdpPrefill::Legacy, false, false);
            struct Variant { const char* name; int chunk; PrefillKernel kernel; GdpPrefill gdp; bool fused = false; bool fast = false; };
            const Variant variants[] = {{"mmvq-repeat",8,PrefillKernel::MMVQ,GdpPrefill::Legacy},
                {"mmvq-legacy",32,PrefillKernel::MMVQ,GdpPrefill::Legacy},
                {"mmvq-fused",32,PrefillKernel::MMVQ,GdpPrefill::Legacy,true},
                {"mmvq-large",64,PrefillKernel::MMVQ,GdpPrefill::Legacy,true},
                {"mmvq-register",64,PrefillKernel::MMVQ,GdpPrefill::Register,true},
                {"mmvq-fast-exact",64,PrefillKernel::MMVQ,GdpPrefill::Register,true,true},
                {"mmvq-fast-exact",128,PrefillKernel::MMVQ,GdpPrefill::Register,true,true},
                {"mmvq-large",128,PrefillKernel::MMVQ,GdpPrefill::Legacy,true},
                {"mmvq-tiled",8,PrefillKernel::MMVQ,GdpPrefill::Tiled}, {"mmvq-tiled",32,PrefillKernel::MMVQ,GdpPrefill::Tiled},
                {"mmq-iq",32,PrefillKernel::IQDense,GdpPrefill::Tiled}, {"mmq-ffn",32,PrefillKernel::FFN,GdpPrefill::Tiled},
                {"mmq-dense",32,PrefillKernel::Dense,GdpPrefill::Tiled}, {"mmq-expert",32,PrefillKernel::Expert,GdpPrefill::Tiled},
                {"mmq",32,PrefillKernel::MMQ,GdpPrefill::Tiled},
                {"mmq-q8",32,PrefillKernel::SameQ8,GdpPrefill::Register,true},
                {"mmq-q8",64,PrefillKernel::SameQ8,GdpPrefill::Register,true},
                {"mmq-q8",128,PrefillKernel::SameQ8,GdpPrefill::Register,true}};
            bool exact_ok = true;
            for (const auto& v : variants) {
                if (v.chunk > E.chunk_capacity || v.chunk > (int)prompt.size()) continue;
                if (test_exact && v.kernel != PrefillKernel::MMVQ) continue;
                if (test_q8 && v.kernel != PrefillKernel::SameQ8) continue;
                const auto got = compare_run(v.chunk, v.kernel, v.gdp, v.fused, true, v.fast);
                double diff2 = 0., norm2 = 0., dot = 0., got2 = 0.;
                float max_abs = 0.f;
                for (size_t i = 0; i < ref.size(); ++i) {
                    if (!std::isfinite(ref[i]) || !std::isfinite(got[i]))
                        throw std::runtime_error("nonfinite logits in prefill parity diagnostic");
                    const double d = (double)got[i] - ref[i];
                    diff2 += d * d; norm2 += (double)ref[i] * ref[i];
                    got2 += (double)got[i] * got[i]; dot += (double)got[i] * ref[i];
                    max_abs = std::max(max_abs, (float)std::abs(d));
                }
                if (v.kernel == PrefillKernel::MMVQ && max_abs != 0.f) exact_ok = false;
                const auto a = topk(ref, 5), b = topk(got, 5);
                int overlap = 0;
                for (int id : a) if (std::find(b.begin(), b.end(), id) != b.end()) ++overlap;
                std::fprintf(stderr, "prefill-parity %s:%d vs mmvq:%d: top1 %d/%d, top5 overlap %d/5, "
                             "max_abs=%g rel_rmse=%g cosine=%.8f; dense MMQ %llu expert MMQ %llu; hits=%llu misses=%llu\n",
                             v.name, v.chunk, TLEGACY, a[0], b[0], overlap, max_abs,
                             std::sqrt(diff2 / std::max(1e-30, norm2)),
                             dot / std::sqrt(std::max(1e-30, norm2 * got2)),
                             (unsigned long long)E.stat_mmq_dense, (unsigned long long)E.stat_mmq_expert,
                             (unsigned long long)E.stat_hit, (unsigned long long)E.stat_miss);
            }
            if (test_q8) std::fprintf(stderr, "mmq-q8 parity: diagnostic only (not a quality pass)\n");
            else std::fprintf(stderr, "prefill-parity exact MMVQ %s\n", exact_ok ? "PASS" : "FAIL");
            return exact_ok ? 0 : 2;
        }
        if (serve_mode) {
            E.reset();
            Serve sv{E};
            sv.profile_save = profile_save;
            sv.profile_save_every = profile_save_every;
            sv.run();
            finish();
            return 0;
        }
        if (bench_pp > 0) {
            E.reset();
            E.profile_pp = pp_profile;
            E.stat_cpu_ms = 0;
            E.stat_sync_ms = 0;
            E.stat_route_ms = 0;
            E.stat_admit_ms = 0;
            E.stat_admits = 0;
            E.stat_drain_ms = 0;
            E.stat_hit = 0;
            E.stat_miss = 0;
            E.stat_mmq_dense = E.stat_mmq_expert = 0;
            std::vector<int32_t> toks((size_t)bench_pp, 1);
            if (pp_varied)
                for (size_t i = 0; i < toks.size(); ++i) toks[i] = 1 + (int32_t)((i * 37) % 997);
            const auto t0 = Clock::now();
            E.process(toks.data(), (int64_t)toks.size(), nullptr);
            CK(cudaStreamSynchronize(E.stream));
            const double ms = ms_since(t0);
            const uint64_t tot = E.stat_hit + E.stat_miss;
            std::fprintf(stderr, "bench-pp: %d tokens%s in %.1f ms = %.1f tok/s (cpu experts %.0f ms, wait %.0f ms, "
                         "admit %.0f ms / %llu, drain %.0f ms, slots %llu/%llu = %.0f%%)\n",
                         bench_pp, pp_varied ? " (varied ids)" : "", ms, bench_pp / std::max(1e-9, ms / 1000.0),
                         E.stat_cpu_ms, E.stat_sync_ms, E.stat_admit_ms.load(),
                         (unsigned long long)E.stat_admits.load(), E.stat_drain_ms,
                         (unsigned long long)E.stat_hit, (unsigned long long)tot,
                         tot ? 100.0 * (double)E.stat_hit / (double)tot : 0.0);
            std::fprintf(stderr, "bench-pp kernels: dense MMQ %llu, expert MMQ products %llu\n",
                         (unsigned long long)E.stat_mmq_dense, (unsigned long long)E.stat_mmq_expert);
            if (pp_profile) E.pp_report();
            finish();
            return 0;
        }
        if (bench_gpu > 0) {
            E.reset();
            for (int i = 0; i < 8; ++i) {
                int32_t tk = 1 + (int32_t)((i * 37) % 997);
                E.process(&tk, 1, nullptr);
            }
            E.finish_admissions();
            E.bench_gpu(bench_gpu);
            finish();
            return 0;
        }
        if (bench_tg > 0) {
            E.reset();
            if (bench_prefix > 0) {
                std::vector<int32_t> prefix((size_t)bench_prefix);
                for (int i = 0; i < bench_prefix; ++i) prefix[i] = 1 + (int32_t)(((int64_t)i * 37) % 997);
                E.process(prefix.data(), bench_prefix, nullptr);
                E.finish_admissions();
            }
            // warm-up tokens fill the GPU expert slots (their admission copies are not part of the timing)
            for (int i = 0; i < bench_warmup; ++i) {
                int32_t tk = 1 + (int32_t)((i * 37) % 997);
                E.process(&tk, 1, nullptr);
            }
            E.finish_admissions();
            E.stat_cpu_ms = 0;
            E.stat_sync_ms = 0;
            E.stat_hit = 0;
            E.stat_miss = 0;
            E.stat_route_ms = 0;
            E.stat_admit_ms = 0;
            E.stat_admits = 0;
            E.stat_drain_ms = 0;
            const auto t0 = Clock::now();
            for (int i = 0; i < bench_tg; ++i) {
                int32_t tk = 1 + (int32_t)((i * 37) % 997);  // varied ids: the routing is not one fixed token's
                E.process(&tk, 1, nullptr);
            }
            CK(cudaStreamSynchronize(E.stream));
            const double ms = ms_since(t0);
            const uint64_t tot = E.stat_hit + E.stat_miss;
            int short_graphs = 0, long_graphs = 0;
            for (const auto& g : E.g_seg) if (g.ex) ++short_graphs;
            for (const auto& g : E.g_seg_long) if (g.ex) ++long_graphs;
            std::fprintf(stderr,
                         "bench-tg: %d tokens in %.1f ms = %.2f tok/s (per token: cpu experts %.1f ms, gpu wait %.1f "
                         "ms, rest %.1f ms; route %.1f ms, admit %.1f ms / %llu, drain %.1f ms; expert slots "
                         "%llu/%llu = %.0f%%; graphs short=%d long=%d; prefix %d; warmup %d)\n",
                         bench_tg, ms, bench_tg / std::max(1e-9, ms / 1000.0), E.stat_cpu_ms / bench_tg,
                         E.stat_sync_ms / bench_tg, (ms - E.stat_cpu_ms - E.stat_sync_ms) / bench_tg,
                         E.stat_route_ms / bench_tg, E.stat_admit_ms.load() / bench_tg,
                         (unsigned long long)E.stat_admits.load(), E.stat_drain_ms / bench_tg,
                         (unsigned long long)E.stat_hit,
                         (unsigned long long)tot, tot ? 100.0 * (double)E.stat_hit / (double)tot : 0.0, short_graphs, long_graphs,
                         bench_prefix, bench_warmup);
            finish();
            return 0;
        }
        if (ids.empty()) throw std::runtime_error("provide --tokens ID,ID,... (or --serve, --check, --bench-tg/pp)");
        if ((int64_t)ids.size() + predict - 1 > E.ctx) throw std::runtime_error("prompt + predict exceeds the context");
        for (int32_t t : ids)
            if (t < 0 || t >= VOCAB) throw std::runtime_error("a token id is outside the vocabulary");
        E.reset();
        E.process(ids.data(), (int64_t)ids.size(), nullptr);
        for (int i = 0; i < predict; ++i) {
            E.copy_logits_host();
            const std::vector<int> top = topk(E.h_logits, 5);
            std::printf("token %d top5", top[0]);
            for (int t : top) std::printf(" %d=%g", t, E.h_logits[(size_t)t]);
            std::printf("\n");
            std::fflush(stdout);
            if (top[0] == EOS || i + 1 == predict) break;
            const int32_t tok = top[0];
            E.live.push_back(tok);
            E.process(&tok, 1, nullptr);
        }
        finish();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nemochonk: %s\n", e.what());
        return 2;
    }
}
