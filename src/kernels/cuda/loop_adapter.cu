// src/kernels/cuda/loop_adapter.cu - Looped qwen4exp models (Qwen3.8-Flash-Next, Qwen4-35B-A3B) safetensors loader & CUDA kernels.
#include "strata/kernels/loop_adapter.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/artifact/safetensors.hpp"
#include "strata/core/geometry.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace strata::kernels {

namespace {

constexpr int kChunkTok = 256;
static_assert(kChunkTok == kLoraChunkTok, "the LoRA scratch is sized by kLoraChunkTok");
constexpr int kMaxRank = 128;
constexpr int kMaxDevices = 16;
constexpr int kCublasMinTok = 8;
constexpr float kRmsEps = 1e-6f;
// Own mode (no file) has the shape of the trained dual-coda loop (strata_dual_coda_loop_v1): see own_pass_stride and own_shared_size.
// Its parameters and the chunk scratch may take kOwnVramShare of the free VRAM measured at load; more is refused with the sizes.  The chunk
// is capped at kChunkTok (the file path's constant) and floored at kOwnChunkMin rows.  The rank is the trained shape's (kOwnDefaultRank).
constexpr double kOwnVramShare = 0.25;
constexpr int kOwnChunkMin = 8;
constexpr int kOwnChunkEnvMax = 4096;                           // STRATA_LOOP_OWN_CHUNK ceiling (an override, not the sizing cap)
constexpr int kOwnDefaultRank = 128;                            // the trained shape's rank (mixer, entry and LoRA); STRATA_LOOP_OWN_RANK overrides
// Qwen4-35B-A3B's trained loop: core layers [12, 28), coda [28, 40) (the file's core_layers 12..27, coda_layers 28..39)
constexpr int kQwen4LoopCoreLo = 12;
constexpr int kQwen4LoopCoreHi = 28;
// Own-mode reductions: one shared slot per warp of the block.  32 slots cover the largest CUDA block (1024 threads, 32 lanes per warp).
// The own kernels read warpSize, and the host refuses own mode unless the device warp is 32 lanes (see loop_adapter_load).
constexpr int kOwnMaxGroups = 32;

// The safetensors reader and its JSON parser: strata/artifact/safetensors.hpp (shared with the PEFT adapter loader).
using strata::safetensors::HostTensor;
using strata::safetensors::JsonVal;
using strata::safetensors::load_safetensors_cpu;
using strata::safetensors::parse_json;

int clamp_slot(int idx, int n_slots, int max_slot) {
    int cap = n_slots - 1;
    if (max_slot >= 0) cap = std::min(cap, max_slot);
    return std::max(0, std::min(idx, cap));
}

struct WorkspaceEntryDev {
    float* norm_s_w = nullptr;   // [hc_dim]
    float* norm_a_w = nullptr;   // [hc_dim]
    float* entry_a = nullptr;    // [entry_rank, 2 * hc_dim]
    float* entry_b = nullptr;    // [hc_dim, entry_rank]
    std::vector<float*> gs_eff;  // per extra pass [hc_dim] (already tanh-folded)
    std::vector<float*> gm_eff;  // per extra pass [hc_dim]
};

struct CrossPassMixerStepDev {
    float* norm_w = nullptr;     // [hc_dim]
    float* mix_a = nullptr;      // [mixer_rank, hc_dim]
    float* mix_b = nullptr;      // [hc_dim, mixer_rank]
    std::vector<float*> g_eff;   // per extra pass [hc_dim]
    std::vector<float*> dk_eff;  // per extra pass [hc_dim]
};

struct LoopAdapterStore {
    bool ready = false;
    int device = -1;
    cublasHandle_t blas = nullptr;
    std::vector<void*> dev_allocs;
    WorkspaceEntryDev we;
    std::vector<CrossPassMixerStepDev> mixers;  // [core_len]

    // Core LoRAs: [extra_passes][core_len][kCount]
    std::vector<LoopLoraPair> core_loras;
    // Coda LoRAs: [coda_lora_layers][kCount]
    std::vector<LoopLoraPair> coda_loras;

    // Fixed scratch buffers (zero token-path allocs, CUDA-Graph safe)
    float* d_lora_tmp = nullptr;     // [kChunkTok, kMaxRank]
    float* d_sh_lora_tmp = nullptr;  // [kChunkTok, kMaxRank] (dedicated for shared-expert stream!)
    float* d_f16_tmp = nullptr;      // [kChunkTok, max_f16_in_dim] (cuBLAS FP16->FP32 staging for prefill)
    int max_f16_in_dim = 0;
    float* d_ws_ns = nullptr;        // [kChunkTok, hc_dim]
    float* d_ws_na = nullptr;        // [kChunkTok, hc_dim]
    float* d_ws_rms = nullptr;       // [kChunkTok, hc]

    // Own mode (no file): the parameters of the trained shape, FP32 (see own_pass_stride and own_shared_size), plus the chunk scratch
    float* own_params = nullptr;
    float* own_h = nullptr;       // [own_chunk, hc, rank]
    float* own_d = nullptr;       // [own_chunk, hc_dim]
    float* own_scale = nullptr;   // [own_chunk]
    float* own_step_dev = nullptr;   // one float: the own step max the RMS-match kernel reads (loop_own_step_update writes it between windows)
    float* own_ns = nullptr;         // [own_chunk, hc_dim]: the mixer's normalised (m_prev - x)
    float* own_na = nullptr;         // [own_chunk, hc_dim]: the mixer's delta U silu(D ns)
    float* own_tmp = nullptr;        // [own_chunk, rank]: the mixer's and the LoRAs' rank-space intermediate
    // Own learner measurements (loop_own_acc_alloc): own_acc_n doubles, zeroed before each decode window; null: nothing is measured.
    double* own_acc = nullptr;
    int own_acc_n = 0;
    // Per-row measurement buffer (loop_own_row_attach; not owned): double [4][own_row_passes][own_row_rows][3]; null: nothing is measured.
    double* own_row = nullptr;
    int own_row_rows = 0;
    int own_row_passes = 0;

    void* alloc_dev(size_t bytes, std::string& err) {
        void* p = nullptr;
        const cudaError_t e = cudaMalloc(&p, bytes);
        if (e != cudaSuccess) {
            err = std::string("loop_adapter: cudaMalloc failed (") + std::to_string(bytes >> 20) + " MiB): " +
                  cudaGetErrorString(e);
            return nullptr;
        }
        dev_allocs.push_back(p);
        return p;
    }

    float* upload_f32(const std::vector<float>& v, std::string& err) {
        float* p = static_cast<float*>(alloc_dev(v.size() * sizeof(float), err));
        if (!p) return nullptr;
        const cudaError_t e = cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            err = std::string("loop_adapter: cudaMemcpy failed: ") + cudaGetErrorString(e);
            return nullptr;
        }
        return p;
    }

    void reset() {
        if (device >= 0) {
            int prev = -1;
            cudaGetDevice(&prev);
            cudaSetDevice(device);
            if (blas != nullptr) { cublasDestroy(blas); blas = nullptr; }
            for (void* p : dev_allocs) cudaFree(p);
            if (prev >= 0 && prev != device) cudaSetDevice(prev);
        } else {
            if (blas != nullptr) { cublasDestroy(blas); blas = nullptr; }
            for (void* p : dev_allocs) cudaFree(p);
        }
        dev_allocs.clear();
        we = WorkspaceEntryDev{};
        mixers.clear();
        core_loras.clear();
        coda_loras.clear();
        d_lora_tmp = nullptr;
        d_sh_lora_tmp = nullptr;
        d_f16_tmp = nullptr;
        max_f16_in_dim = 0;
        d_ws_ns = nullptr;
        d_ws_na = nullptr;
        d_ws_rms = nullptr;
        own_params = nullptr;
        own_h = nullptr;
        own_d = nullptr;
        own_scale = nullptr;
        own_step_dev = nullptr;
        own_ns = nullptr;
        own_na = nullptr;
        own_tmp = nullptr;
        own_acc = nullptr;
        own_acc_n = 0;
        own_row = nullptr;
        own_row_rows = 0;
        own_row_passes = 0;
        ready = false;
        device = -1;
    }
};

LoopAdapter g_pub;
bool g_per_pass_cond = true;
bool g_own = false;  // --loop-adapter own (no file); set by loop_adapter_load
// Own mode: the host copy of every own parameter.  It is the source of each device's replica (loop_adapter_replicate uploads it, so a
// replica carries the current values, not the start values) and loop_own_set writes it as well as the devices.
std::vector<float> g_own_host;
// The per-row measurement's capture state: on only while a decode window's graph is recorded (verify.cpp), with the window row of the
// group being recorded.  Off everywhere else, so prompt reads and the learner's own launches write nothing to the per-row buffer.
bool g_row_on = false;
int g_row0 = 0;
// Set by loop_own_set, cleared by loop_own_save and loop_own_load: the save writes only what a learner changed since the last save or load.
bool g_own_dirty = false;
// C2 (STRATA_LOOP_OWN_ENTRY): the rank whose per-direction energy the entry measures (loop_own_entry_energy_on); 0 = not measured, nothing launched.
int g_own_entry_rank = 0;
LoopAdapterStore g_stores[kMaxDevices];

int current_dev() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) dev = 0;
    return dev;
}

LoopAdapterStore& current_store() { return g_stores[current_dev()]; }

// ================================ CUDA KERNELS ================================

__device__ __forceinline__ float warp_sum_f(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return __shfl_sync(0xFFFFFFFFu, v, 0);
}

// Grouped RMSNorm: x [n_tok, hc * n_embd] -> out [n_tok, hc * n_embd]
// Optional rms_out [n_tok, hc] stores sqrt(mean(x^2) + eps) per (tok, stream).
// Launch: grid(hc, n_tok), block(256)
__global__ void grouped_rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                       float* __restrict__ out, float* __restrict__ rms_out, int n_embd, int hc,
                                       float eps) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* xr = x + base;
    const float* wr = w + (size_t) c * (size_t) n_embd;
    float* yr = out + base;

    float sum = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float v = xr[i];
        sum += v * v;
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) {
            const float ms = tot / (float) n_embd + eps;
            smem[0] = rsqrtf(ms);
            if (rms_out != nullptr) rms_out[(size_t) t * (size_t) hc + (size_t) c] = sqrtf(ms);
        }
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        yr[i] = xr[i] * inv * wr[i];
    }
}

// Project A: tmp[t, r] = sum_k x[t, k] * A[r, k]
// Launch: grid(rank, n_tok), block(256)
__global__ void lora_proj_a_f32_kernel(const float* __restrict__ x, int x_ld, const float* __restrict__ a,
                                       float* __restrict__ tmp, int in_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t) t * (size_t) x_ld;
    const float* ar = a + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    for (int k = tid; k < in_dim; k += blockDim.x) sum += xr[k] * ar[k];
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

__global__ void lora_proj_a_f16_kernel(const uint16_t* __restrict__ x_f16, int x_ld, const float* __restrict__ a,
                                       float* __restrict__ tmp, int in_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const uint16_t* xr = x_f16 + (size_t) t * (size_t) x_ld;
    const float* ar = a + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    for (int k = tid; k < in_dim; k += blockDim.x) {
        const float xv = __half2float(*reinterpret_cast<const __half*>(&xr[k]));
        sum += xv * ar[k];
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

// Project A over concatenated [ns, na] of width 2 * hc_dim
// Launch: grid(rank, n_tok), block(256)
__global__ void workspace_proj_a_kernel(const float* __restrict__ ns, const float* __restrict__ na,
                                        const float* __restrict__ entry_a, float* __restrict__ tmp, int hc_dim,
                                        int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float* nsr = ns + (size_t) t * (size_t) hc_dim;
    const float* nar = na + (size_t) t * (size_t) hc_dim;
    const float* ar = entry_a + (size_t) r * (size_t) (2 * hc_dim);
    float sum = 0.0f;
    for (int k = tid; k < hc_dim; k += blockDim.x) {
        sum += nsr[k] * ar[k] + nar[k] * ar[hc_dim + k];
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

// Project B and accumulate into y: y[t, o] += sum_r tmp[t, r] * b_eff[o, r]
// Launch: grid((out_dim + 255) / 256, n_tok), block(256)
__global__ void lora_proj_b_add_kernel(const float* __restrict__ tmp, const float* __restrict__ b_eff,
                                       float* __restrict__ y, int y_ld, int out_dim, int rank) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (o >= out_dim) return;
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = b_eff + (size_t) o * (size_t) rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += tr[r] * br[r];
    y[(size_t) t * (size_t) y_ld + (size_t) o] += acc;
}

// WorkspaceEntry combine:
//   s_hat[t, j] = ns[t, j] * rms_a[t, j / n_embd]
//   delta[t, j] = sum_r tmp[t, r] * entry_b[j, r]
//   R_out[t, j] = anchor[t, j] + gs_eff[j] * (s_hat - anchor[t, j]) + gm_eff[j] * delta
// Launch: grid((hc_dim + 255) / 256, n_tok), block(256)
__global__ void workspace_combine_kernel(const float* __restrict__ anchor, const float* __restrict__ ns,
                                         const float* __restrict__ rms_a, const float* __restrict__ tmp,
                                         const float* __restrict__ entry_b, const float* __restrict__ gs_eff,
                                         const float* __restrict__ gm_eff, float* __restrict__ R_out, int n_embd,
                                         int hc, int hc_dim, int rank) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const int c = j / n_embd;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float a = anchor[idx];
    const float s_hat = ns[idx] * rms_a[(size_t) t * (size_t) hc + (size_t) c];
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = entry_b + (size_t) j * (size_t) rank;
    float delta = 0.0f;
    for (int r = 0; r < rank; ++r) delta += tr[r] * br[r];
    R_out[idx] = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * delta;
}

// CrossPassMixer combine:
//   delta[t, j] = sum_r tmp[t, r] * mix_b[j, r]
//   R_out[t, j] = x[t, j] + dk_eff[j] * x[t, j] + g_eff[j] * delta
// Launch: grid((hc_dim + 255) / 256, n_tok), block(256)
// The fused gr-write of one element (E13): x[j] = r[j] + bo[d] * 2 * sigmoid(inj[c] / hc), with c = j / n_embd (the
// stream) and d = j % n_embd (the block output column).  The same expression as native_gr_post (the 1/hc scale folded
// in as a multiply, the weight as fmaf(2, sigmoid, 0), and the output as one fmaf), so the value is the one a separate
// gr_write would have stored.  `r`, `bo`, `inj` are this token's rows; `scale` is 1/hc.
__device__ __forceinline__ float loop_gr_elem(const float* r, const float* bo, const float* inj, int j, int n_embd,
                                              float scale) {
    const int c = j / n_embd;
    const int d = j - c * n_embd;
    const float weight = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-__fmaf_rn(scale, inj[c], 0.0f))), 0.0f);
    return __fmaf_rn(bo[d], weight, r[j]);
}

// The write on its own (E13): R_out = gr_write(x_pre, bo, inj) for n_tok rows.  Used where the mixer cannot fold it
// (own mode, which reads all of x; or the mixer is off, which must still leave the residual written).
// Launch: grid((hc_dim + 255) / 256, n_tok), block(256)
__global__ void loop_gr_write_kernel(const float* x_pre, const float* bo, const float* inj, float* R_out, int hc_dim,
                                     int n_embd, int hc, float scale) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    // (x_pre and R_out may be the same buffer: this thread reads its own element before it writes it)
    R_out[idx] = loop_gr_elem(x_pre + (size_t) t * (size_t) hc_dim, bo + (size_t) t * (size_t) n_embd,
                              inj + (size_t) t * (size_t) hc, j, n_embd, scale);
}

// `bo` (the fold's block output, or nullptr): when set, x is the fused gr-write of `x` (x is then the pre-write residual)
__global__ void mixer_combine_kernel(const float* __restrict__ x, const float* __restrict__ tmp,
                                     const float* __restrict__ mix_b, const float* __restrict__ g_eff,
                                     const float* __restrict__ dk_eff, float* __restrict__ R_out, int hc_dim,
                                     int rank, const float* __restrict__ bo, const float* __restrict__ inj, int n_embd,
                                     int hc, float scale) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float xv = bo ? loop_gr_elem(x + (size_t) t * (size_t) hc_dim, bo + (size_t) t * (size_t) n_embd,
                                       inj + (size_t) t * (size_t) hc, j, n_embd, scale)
                        : x[idx];
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = mix_b + (size_t) j * (size_t) rank;
    float delta = 0.0f;
    for (int r = 0; r < rank; ++r) delta += tr[r] * br[r];
    R_out[idx] = xv + dk_eff[j] * xv + g_eff[j] * delta;
}

// Elementwise FP16 -> FP32 row pack for cuBLAS prefill LoRA path
__global__ void f16_to_f32_rows_kernel(const uint16_t* __restrict__ src, int src_ld, float* __restrict__ dst,
                                       int cols, int rows) {
    const size_t idx = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    const size_t total = (size_t) rows * (size_t) cols;
    if (idx >= total) return;
    const int r = (int) (idx / (size_t) cols);
    const int c = (int) (idx % (size_t) cols);
    dst[idx] = __half2float(*reinterpret_cast<const __half*>(&src[(size_t) r * (size_t) src_ld + (size_t) c]));
}

// WorkspaceEntry elementwise combine after cuBLAS computed delta [nt, hc_dim]
__global__ void workspace_combine_delta_kernel(const float* __restrict__ anchor, const float* __restrict__ ns,
                                               const float* __restrict__ rms_a, const float* __restrict__ delta,
                                               const float* __restrict__ gs_eff, const float* __restrict__ gm_eff,
                                               float* __restrict__ R_out, int n_embd, int hc, int hc_dim) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const int c = j / n_embd;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float a = anchor[idx];
    const float s_hat = ns[idx] * rms_a[(size_t) t * (size_t) hc + (size_t) c];
    R_out[idx] = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * delta[idx];
}

// CrossPassMixer elementwise combine after cuBLAS computed delta [nt, hc_dim]
__global__ void mixer_combine_delta_kernel(const float* __restrict__ x, const float* __restrict__ delta,
                                           const float* __restrict__ g_eff, const float* __restrict__ dk_eff,
                                           float* __restrict__ R_out, int hc_dim, const float* __restrict__ bo,
                                           const float* __restrict__ inj, int n_embd, int hc, float scale) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    // (bo == nullptr: no fold, x is the mixer's x; otherwise x is the pre-write residual of the fused gr-write)
    const float xv = bo ? loop_gr_elem(x + (size_t) t * (size_t) hc_dim, bo + (size_t) t * (size_t) n_embd,
                                       inj + (size_t) t * (size_t) hc, j, n_embd, scale)
                        : x[idx];
    R_out[idx] = xv + dk_eff[j] * xv + g_eff[j] * delta[idx];
}

// Own mixer (the trained dual-coda formula), step 1: dn[t, j] = (m[t, j] - x[t, j]) * rsqrt(mean_j (m - x)^2 + eps) * (1 + norm[j]).
// Launch: grid(n_tok), block(256)
__global__ void own_mix_norm_kernel(const float* __restrict__ x, const float* __restrict__ m, const float* __restrict__ norm,
                                    float* __restrict__ dn, int hc_dim, float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t base = (size_t) t * (size_t) hc_dim;
    float sum = 0.0f;
    for (int k = tid; k < hc_dim; k += blockDim.x) {
        const float d = m[base + k] - x[base + k];
        sum += d * d;
    }
    __shared__ float smem[kOwnMaxGroups];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) smem[0] = rsqrtf(tot / (float) hc_dim + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (int k = tid; k < hc_dim; k += blockDim.x) dn[base + k] = (m[base + k] - x[base + k]) * inv * (1.0f + norm[k]);
}

// Own mixer, step 2: v = silu(v) in place.  Launch: grid((n + 255) / 256), block(256)
__global__ void own_silu_kernel(float* __restrict__ v, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = v[i];
    v[i] = a / (1.0f + expf(-a));
}

// Own mixer, step 3: R[t, j] = x[t, j] + sigmoid(graw[j] + *off) * delta[t, j]; off is the learner's gate offset of this step (device).
// (x and R_out may be the same buffer: each thread reads its element before it writes it.)  Launch: grid((hc_dim + 255) / 256, n_tok), block(256)
__global__ void own_mix_out_kernel(const float* __restrict__ x, const float* __restrict__ delta, const float* __restrict__ graw,
                                   const float* __restrict__ off, float* __restrict__ R_out, int hc_dim) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float g = 1.0f / (1.0f + expf(-(graw[j] + *off)));
    R_out[idx] = x[idx] + g * delta[idx];
}

// Own mixer, learner measurement: acc[0] += sum delta^2, acc[1] += sum x^2, acc[2] += rows.  Launch: grid(n_tok), block(256)
__global__ void own_mix_meas_kernel(const float* __restrict__ delta, const float* __restrict__ x, int hc_dim, double* __restrict__ acc) {
    const size_t base = (size_t) blockIdx.x * (size_t) hc_dim;
    double sd = 0.0, sx = 0.0;
    for (int j = threadIdx.x; j < hc_dim; j += blockDim.x) {
        const double d = (double) delta[base + j], v = (double) x[base + j];
        sd += d * d;
        sx += v * v;
    }
    atomicAdd(acc, sd);
    atomicAdd(acc + 1, sx);
    if (threadIdx.x == 0) atomicAdd(acc + 2, 1.0);
}

// Own mode (no file): scalars are read on the device (p = own_params of one pass; no __restrict__, the outputs may alias).
// Entry:  R_out[t, j] = m_prev + g * (anchor - m_prev), p[0] = g
// Mixer:  R_out[t, j] = x + dk * x + mp * (m_prev - x), p[0] = dk, p[1] = mp
// Launch: grid((hc_dim + 255) / 256, rows), block(256)
__global__ void own_entry_kernel(const float* anchor, const float* m_prev, float* R_out, const float* p, int hc_dim) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float mp = m_prev[idx];
    R_out[idx] = mp + p[0] * (anchor[idx] - mp);
}

// Own mode low-rank delta, down: H[t, s, r] = sum_k D[r, k] * src[t, s * n_embd + k] (the same D for every stream s).
// Launch: grid(rank, hc, nt), block(any multiple of warpSize up to 1024; the host launches 256)
__global__ void own_lr_down_kernel(const float* __restrict__ src, const float* __restrict__ D, float* __restrict__ H, int n_embd,
                                   int hc, int rank) {
    const int r = blockIdx.x;
    const int s = blockIdx.y;
    const int t = blockIdx.z;
    const int tid = threadIdx.x;
    const float* xr = src + ((size_t) t * (size_t) hc + (size_t) s) * (size_t) n_embd;
    const float* dr = D + (size_t) r * (size_t) n_embd;
    float sum = 0.0f;
    for (int k = tid; k < n_embd; k += blockDim.x) sum += xr[k] * dr[k];
    __shared__ float smem[kOwnMaxGroups];
    const int lane = tid & (warpSize - 1), warp = tid / warpSize;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x / warpSize)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) H[((size_t) t * (size_t) hc + (size_t) s) * (size_t) rank + (size_t) r] = tot;
    }
}

// Own mode low-rank delta, up: Dl[t, s * n_embd + i] = sum_r U[i, r] * H[t, s, r] (U is [n_embd, rank]).
// Launch: grid((hc_dim + 255) / 256, nt), block(256)
__global__ void own_lr_up_kernel(const float* __restrict__ H, const float* __restrict__ U, float* __restrict__ Dl, int n_embd, int hc,
                                 int hc_dim, int rank) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const int s = j / n_embd;
    const int i = j - s * n_embd;
    const float* hr = H + ((size_t) t * (size_t) hc + (size_t) s) * (size_t) rank;
    const float* ur = U + (size_t) i * (size_t) rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += ur[r] * hr[r];
    Dl[(size_t) t * (size_t) hc_dim + (size_t) j] = acc;
}

// C2 (STRATA_LOOP_OWN_ENTRY): acc[r] += sum over the chunk's (row, stream) entries of H[., ., r]^2, one block per direction r.  H is the chunk's
// own_h as own_lr_down_kernel wrote it ([nt * hc][rank]); n_rows_hc = nt * hc.  The learner's step for direction r is eps * sqrt(e / acc[r]),
// with e the entry's sum of m_prev^2 (the same window, the same rows), so the row count cancels.  Launch: grid(rank), block(256).
__global__ void own_rank_energy_kernel(const float* __restrict__ H, int64_t n_rows_hc, int rank, double* __restrict__ acc) {
    __shared__ double smem[256];
    const int r = blockIdx.x;
    double sum = 0.0;
    for (int64_t k = threadIdx.x; k < n_rows_hc; k += blockDim.x) {
        const double h = (double) H[k * (int64_t) rank + r];
        sum += h * h;
    }
    smem[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(acc + r, smem[0]);
}

// Own mode RMS-match step, per row: scale[t] = min(1, step * rms(R) / rms(Dl)) (0 when Dl is all zero), so the added change is at most
// `step` times the residual's RMS.  `step_dev` is a device cell (the store's own_step_dev), read here, so a change of the step between
// windows takes effect in the recorded graphs too.  Launch: grid(nt), block(any multiple of warpSize up to 1024; the host launches 256)
__global__ void own_rms_scale_kernel(const float* __restrict__ R, const float* __restrict__ Dl, float* __restrict__ scale, int hc_dim,
                                     const float* __restrict__ step_dev) {
    const float step = *step_dev;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float* rr = R + (size_t) t * (size_t) hc_dim;
    const float* dd = Dl + (size_t) t * (size_t) hc_dim;
    float sr = 0.0f, sd = 0.0f;
    for (int j = tid; j < hc_dim; j += blockDim.x) {
        sr += rr[j] * rr[j];
        sd += dd[j] * dd[j];
    }
    __shared__ float s1[kOwnMaxGroups], s2[kOwnMaxGroups];
    const int lane = tid & (warpSize - 1), warp = tid / warpSize;
    sr = warp_sum_f(sr);
    sd = warp_sum_f(sd);
    if (lane == 0) { s1[warp] = sr; s2[warp] = sd; }
    __syncthreads();
    if (warp == 0) {
        float t1 = (tid < (int) (blockDim.x / warpSize)) ? s1[tid] : 0.0f;
        float t2 = (tid < (int) (blockDim.x / warpSize)) ? s2[tid] : 0.0f;
        t1 = warp_sum_f(t1);
        t2 = warp_sum_f(t2);
        if (tid == 0) {
            const float rms_r = sqrtf(t1 / (float) hc_dim);
            const float rms_d = sqrtf(t2 / (float) hc_dim);
            scale[t] = rms_d > 0.0f ? fminf(1.0f, step * rms_r / rms_d) : 0.0f;
        }
    }
}

// Own mode: R[t, j] += scale[t] * Dl[t, j].  Launch: grid((hc_dim + 255) / 256, nt), block(256)
__global__ void own_add_scaled_kernel(float* R, const float* __restrict__ Dl, const float* __restrict__ scale, int hc_dim) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    R[idx] += scale[t] * Dl[idx];
}

// GDN alpha/beta epilogue: gate = softplus(alpha + dt) * ssm_a; beta = sigmoid(beta)
__global__ void gdn_ab_epilogue_kernel(const float* __restrict__ alpha, const float* __restrict__ beta,
                                       const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                       float* __restrict__ gate_out, float* __restrict__ beta_out, int hv,
                                       int n_tok) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tok * hv) return;
    const int h = idx % hv;
    const float a = alpha[idx] + dt[h];
    const float sp = (a > 20.0f) ? a : log1pf(expf(a));
    gate_out[idx] = sp * ssm_a[h];
    const float b = beta[idx];
    beta_out[idx] = 1.0f / (1.0f + expf(-b));
}

// Ratio-preserving LoopCD-Hidden with per-stream RMS match
// Launch: grid(hc, n_tok), block(256)
__global__ void loop_cd_hidden_kernel(const float* __restrict__ m_cur, const float* __restrict__ m_ref,
                                      float* __restrict__ R_out, float omega, int n_embd, int hc) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* cr = m_cur + base;
    const float* rr = m_ref + base;
    float* yr = R_out + base;

    float sc = 0.0f, sb = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        sc += cv * cv;
        sb += bv * bv;
    }
    __shared__ float s1[8], s2[8];
    const int lane = tid & 31, warp = tid >> 5;
    sc = warp_sum_f(sc);
    sb = warp_sum_f(sb);
    if (lane == 0) { s1[warp] = sc; s2[warp] = sb; }
    __syncthreads();
    if (warp == 0) {
        float t1 = (tid < (int) (blockDim.x >> 5)) ? s1[tid] : 0.0f;
        float t2 = (tid < (int) (blockDim.x >> 5)) ? s2[tid] : 0.0f;
        t1 = warp_sum_f(t1);
        t2 = warp_sum_f(t2);
        if (tid == 0) {
            const float rms_c = sqrtf(t1 / (float) n_embd + 1e-6f);
            const float rms_b = sqrtf(t2 / (float) n_embd + 1e-6f);
            s1[0] = rms_c / rms_b;
        }
    }
    __syncthreads();
    const float scale = s1[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        yr[i] = bv * scale;
    }
}

const char* target_suffix(LoopTarget t) {
    switch (t) {
        case LoopTarget::kGdnQkv: return "linear_attn.in_proj_qkv";
        case LoopTarget::kGdnZ: return "linear_attn.in_proj_z";
        case LoopTarget::kGdnA: return "linear_attn.in_proj_a";
        case LoopTarget::kGdnB: return "linear_attn.in_proj_b";
        case LoopTarget::kGdnOut: return "linear_attn.out_proj";
        case LoopTarget::kQsaQ: return "self_attn.q_proj";
        case LoopTarget::kQsaK: return "self_attn.k_proj";
        case LoopTarget::kQsaV: return "self_attn.v_proj";
        case LoopTarget::kQsaO: return "self_attn.o_proj";
        case LoopTarget::kMoeGate: return "mlp.gate";
        case LoopTarget::kShGate: return "mlp.shared_expert.gate_proj";
        case LoopTarget::kShUp: return "mlp.shared_expert.up_proj";
        case LoopTarget::kShDown: return "mlp.shared_expert.down_proj";
        default: return "";
    }
}

bool upload_folded_lora(LoopAdapterStore& st, const std::map<std::string, HostTensor>& tensors,
                        const std::string& pfx, float lora_alpha, int p_idx, int rem_idx, bool per_pass, int max_slot,
                        LoopLoraPair& dst, std::string& err) {
    auto ita = tensors.find(pfx + ".lora_a");
    auto itb = tensors.find(pfx + ".lora_b");
    if (ita == tensors.end() || itb == tensors.end()) return true;  // absent is normal (e.g. GDN vs QSA)
    const HostTensor& ta = ita->second;
    const HostTensor& tb = itb->second;
    if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[0] != tb.shape[1]) {
        err = "loop_adapter: invalid LoRA shapes for " + pfx;
        return false;
    }
    const int rank = (int) ta.shape[0];
    const int in_dim = (int) ta.shape[1];
    const int out_dim = (int) tb.shape[0];
    if (rank <= 0 || rank > kMaxRank) {
        err = "loop_adapter: unsupported LoRA rank " + std::to_string(rank) + " for " + pfx;
        return false;
    }
    const float scale = (lora_alpha > 0.0f) ? (lora_alpha / (float) rank) : 1.0f;
    std::vector<float> gate((size_t) rank, 1.0f);
    if (per_pass && p_idx >= 0 && rem_idx >= 0) {
        auto itp = tensors.find(pfx + ".pass_delta");
        auto itr = tensors.find(pfx + ".rem_delta");
        if (itp != tensors.end() && itr != tensors.end() && itp->second.shape.size() == 2 &&
            itp->second.shape[1] == rank) {
            const int ns = (int) itp->second.shape[0];
            const int pi = clamp_slot(p_idx, ns, max_slot);
            const int ri = clamp_slot(rem_idx, ns, max_slot);
            for (int r = 0; r < rank; ++r) {
                gate[(size_t) r] += itp->second.data[(size_t) pi * (size_t) rank + (size_t) r] +
                                    itr->second.data[(size_t) ri * (size_t) rank + (size_t) r];
            }
        }
    }
    std::vector<float> b_eff((size_t) out_dim * (size_t) rank);
    for (int o = 0; o < out_dim; ++o) {
        for (int r = 0; r < rank; ++r) {
            b_eff[(size_t) o * (size_t) rank + (size_t) r] =
                tb.data[(size_t) o * (size_t) rank + (size_t) r] * (gate[(size_t) r] * scale);
        }
    }
    dst.a = st.upload_f32(ta.data, err);
    if (!dst.a) return false;
    dst.b_eff = st.upload_f32(b_eff, err);
    if (!dst.b_eff) return false;
    dst.in_dim = in_dim;
    dst.out_dim = out_dim;
    dst.rank = rank;
    return true;
}

bool upload_to_store(LoopAdapterStore& st, int dev, const std::map<std::string, HostTensor>& tensors, LoopAdapter& cfg,
                     bool per_pass_cond, std::string& err) {
    st.reset();
    st.device = dev;

    auto req = [&](const std::string& name) -> const HostTensor* {
        auto it = tensors.find(name);
        if (it == tensors.end()) { err = "loop_adapter: missing tensor '" + name + "'"; return nullptr; }
        return &it->second;
    };

    const int num_passes = cfg.num_passes;
    const int extra_p = num_passes - 1;
    const int core_len = cfg.core_end - cfg.core_start;
    const int max_slot = (cfg.t_max >= 2) ? std::max(0, cfg.t_max - 2) : -1;

    // 1. WorkspaceEntry (shared norm_s, norm_a, entry_a, entry_b + per-pass gs_eff, gm_eff)
    {
        const HostTensor* ns_w = req("workspace_entry.norm_s.weight");
        const HostTensor* na_w = req("workspace_entry.norm_a.weight");
        const HostTensor* ea = req("workspace_entry.entry_a");
        const HostTensor* eb = req("workspace_entry.entry_b");
        const HostTensor* gsb = req("workspace_entry.g_state_base");
        const HostTensor* gmb = req("workspace_entry.g_mix_base");
        if (!ns_w || !na_w || !ea || !eb || !gsb || !gmb) { st.reset(); return false; }
        if ((int64_t) ns_w->data.size() != cfg.hc_dim || (int64_t) na_w->data.size() != cfg.hc_dim ||
            ea->shape.size() != 2 || ea->shape[1] != 2 * cfg.hc_dim || eb->shape.size() != 2 ||
            eb->shape[0] != cfg.hc_dim || eb->shape[1] != ea->shape[0]) {
            err = "loop_adapter: workspace_entry tensor shape mismatch";
            st.reset();
            return false;
        }
        cfg.entry_rank = (int) ea->shape[0];
        if (cfg.entry_rank > kMaxRank) {
            err = "loop_adapter: workspace_entry rank exceeds " + std::to_string(kMaxRank);
            st.reset();
            return false;
        }
        st.we.norm_s_w = st.upload_f32(ns_w->data, err);
        st.we.norm_a_w = st.upload_f32(na_w->data, err);
        st.we.entry_a = st.upload_f32(ea->data, err);
        st.we.entry_b = st.upload_f32(eb->data, err);
        if (!st.we.norm_s_w || !st.we.norm_a_w || !st.we.entry_a || !st.we.entry_b) {
            st.reset();
            return false;
        }
        st.we.gs_eff.resize((size_t) extra_p, nullptr);
        st.we.gm_eff.resize((size_t) extra_p, nullptr);
        auto it_gsp = tensors.find("workspace_entry.g_state_pass");
        auto it_gsr = tensors.find("workspace_entry.g_state_rem");
        auto it_gmp = tensors.find("workspace_entry.g_mix_pass");
        auto it_gmr = tensors.find("workspace_entry.g_mix_rem");
        for (int p = 1; p < num_passes; ++p) {
            const int p_idx = p - 1;
            const int rem_idx = num_passes - 1 - p;
            std::vector<float> gs = gsb->data;
            std::vector<float> gm = gmb->data;
            if (per_pass_cond && it_gsp != tensors.end() && it_gsr != tensors.end() && it_gmp != tensors.end() &&
                it_gmr != tensors.end()) {
                const int nsl = (int) it_gsp->second.shape[0];
                const int pi = clamp_slot(p_idx, nsl, max_slot);
                const int ri = clamp_slot(rem_idx, nsl, max_slot);
                for (int64_t j = 0; j < cfg.hc_dim; ++j) {
                    gs[(size_t) j] += it_gsp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gsr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                    gm[(size_t) j] += it_gmp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gmr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                }
            }
            for (float& v : gs) v = std::tanh(v);
            st.we.gs_eff[(size_t) p_idx] = st.upload_f32(gs, err);
            st.we.gm_eff[(size_t) p_idx] = st.upload_f32(gm, err);
            if (!st.we.gs_eff[(size_t) p_idx] || !st.we.gm_eff[(size_t) p_idx]) {
                st.reset();
                return false;
            }
        }
    }

    // 2. CrossPassMixers [core_len]
    st.mixers.resize((size_t) core_len);
    for (int i = 0; i < core_len; ++i) {
        const std::string pfx = "core_steps." + std::to_string(i) + ".mixer.";
        const HostTensor* nw = req(pfx + "norm.weight");
        const HostTensor* ma = req(pfx + "mix_a");
        const HostTensor* mb = req(pfx + "mix_b");
        const HostTensor* gm = req(pfx + "gamma");
        const HostTensor* dk = req(pfx + "delta_kappa");
        if (!nw || !ma || !mb || !gm || !dk) { st.reset(); return false; }
        if ((int64_t) nw->data.size() != cfg.hc_dim || ma->shape.size() != 2 || ma->shape[1] != cfg.hc_dim ||
            mb->shape.size() != 2 || mb->shape[0] != cfg.hc_dim || mb->shape[1] != ma->shape[0]) {
            err = "loop_adapter: mixer shape mismatch at core step " + std::to_string(i);
            st.reset();
            return false;
        }
        cfg.mixer_rank = (int) ma->shape[0];
        auto& mx = st.mixers[(size_t) i];
        mx.norm_w = st.upload_f32(nw->data, err);
        mx.mix_a = st.upload_f32(ma->data, err);
        mx.mix_b = st.upload_f32(mb->data, err);
        if (!mx.norm_w || !mx.mix_a || !mx.mix_b) { st.reset(); return false; }
        mx.g_eff.resize((size_t) extra_p, nullptr);
        mx.dk_eff.resize((size_t) extra_p, nullptr);
        auto it_gp = tensors.find(pfx + "gamma_pass");
        auto it_gr = tensors.find(pfx + "gamma_rem");
        auto it_dp = tensors.find(pfx + "dkappa_pass");
        auto it_dr = tensors.find(pfx + "dkappa_rem");
        for (int p = 1; p < num_passes; ++p) {
            const int p_idx = p - 1;
            const int rem_idx = num_passes - 1 - p;
            std::vector<float> gv = gm->data;
            std::vector<float> dv = dk->data;
            if (per_pass_cond && it_gp != tensors.end() && it_gr != tensors.end() && it_dp != tensors.end() &&
                it_dr != tensors.end()) {
                const int nsl = (int) it_gp->second.shape[0];
                const int pi = clamp_slot(p_idx, nsl, max_slot);
                const int ri = clamp_slot(rem_idx, nsl, max_slot);
                for (int64_t j = 0; j < cfg.hc_dim; ++j) {
                    gv[(size_t) j] += it_gp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                    dv[(size_t) j] += it_dp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_dr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                }
            }
            mx.g_eff[(size_t) p_idx] = st.upload_f32(gv, err);
            mx.dk_eff[(size_t) p_idx] = st.upload_f32(dv, err);
            if (!mx.g_eff[(size_t) p_idx] || !mx.dk_eff[(size_t) p_idx]) { st.reset(); return false; }
        }
    }

    // 3. Core per-pass LoRAs
    const size_t n_tgt = (size_t) LoopTarget::kCount;
    st.core_loras.resize((size_t) extra_p * (size_t) core_len * n_tgt);
    int total_hooks = 0;
    int max_in_dim = (int) cfg.n_embd;
    for (int p = 1; p < num_passes; ++p) {
        const int p_idx = p - 1;
        const int rem_idx = num_passes - 1 - p;
        for (int i = 0; i < core_len; ++i) {
            const std::string lpfx = "core_steps." + std::to_string(i) + ".layer.";
            for (int t = 0; t < (int) LoopTarget::kAttn; ++t) {   // the file's targets (kAttn and kMlp are the trained shape's, not in this file)
                LoopLoraPair& dst =
                    st.core_loras[((size_t) p_idx * (size_t) core_len + (size_t) i) * n_tgt + (size_t) t];
                if (!upload_folded_lora(st, tensors, lpfx + target_suffix((LoopTarget) t), cfg.lora_alpha, p_idx,
                                        rem_idx, per_pass_cond, max_slot, dst, err)) {
                    st.reset();
                    return false;
                }
                if (dst.valid()) {
                    ++total_hooks;
                    if (dst.in_dim > max_in_dim) max_in_dim = dst.in_dim;
                }
            }
        }
    }

    // 4. Coda LoRAs
    const int n_coda = std::min(cfg.coda_lora_layers, (int) (cfg.n_layers - cfg.core_end));
    cfg.coda_lora_layers = std::max(0, n_coda);
    st.coda_loras.resize((size_t) cfg.coda_lora_layers * n_tgt);
    for (int j = 0; j < cfg.coda_lora_layers; ++j) {
        const std::string cpfx = "coda." + std::to_string(j) + ".";
        for (int t = 0; t < (int) LoopTarget::kAttn; ++t) {
            LoopLoraPair& dst = st.coda_loras[(size_t) j * n_tgt + (size_t) t];
            if (!upload_folded_lora(st, tensors, cpfx + target_suffix((LoopTarget) t), cfg.lora_alpha, -1, -1, false,
                                    max_slot, dst, err)) {
                st.reset();
                return false;
            }
            if (dst.valid()) {
                ++total_hooks;
                if (dst.in_dim > max_in_dim) max_in_dim = dst.in_dim;
            }
        }
    }

    // 5. Fixed scratch buffers + cuBLAS handle for fast batched prefill
    st.max_f16_in_dim = max_in_dim;
    st.d_lora_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
    st.d_sh_lora_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
    st.d_f16_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) max_in_dim * sizeof(float), err));
    st.d_ws_ns = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc_dim * sizeof(float), err));
    st.d_ws_na = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc_dim * sizeof(float), err));
    st.d_ws_rms = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc * sizeof(float), err));
    if (!st.d_lora_tmp || !st.d_sh_lora_tmp || !st.d_f16_tmp || !st.d_ws_ns || !st.d_ws_na || !st.d_ws_rms) {
        st.reset();
        return false;
    }
    if (cublasCreate(&st.blas) != CUBLAS_STATUS_SUCCESS) {
        st.blas = nullptr;  // graceful fallback to custom kernels
    }

    cfg.total_lora_hooks = total_hooks;
    st.ready = true;
    return true;
}

// Own mode, one chunk of nt rows (nt <= the own chunk, LoopAdapter::own_chunk): the low-rank delta of `src` into the store's scratch (own_d).  `src` is read here, so a
// caller whose output aliases it writes its residual only after this call.
void own_lr_delta(LoopAdapterStore& st, const float* src, const float* D, const float* U, int nt, int hc, int n_embd, int hc_dim, int rank,
                  cudaStream_t cs) {
    own_lr_down_kernel<<<dim3((unsigned) rank, (unsigned) hc, (unsigned) nt), 256, 0, cs>>>(src, D, st.own_h, n_embd, hc, rank);
    own_lr_up_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(st.own_h, U, st.own_d, n_embd, hc, hc_dim,
                                                                                            rank);
}

// Own mode, after the residual R of nt rows holds the step's base: R += the delta of own_lr_delta, clamped to `step` times R's RMS.
void own_lr_apply(LoopAdapterStore& st, float* R, int nt, int hc_dim, cudaStream_t cs) {
    own_rms_scale_kernel<<<(unsigned) nt, 256, 0, cs>>>(R, st.own_d, st.own_scale, hc_dim, st.own_step_dev);
    own_add_scaled_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(R, st.own_d, st.own_scale, hc_dim);
}

// Own mode layout (FP32, one allocation; the host copy g_own_host has the same order).  For a model with core layers 0..C-1 (LoopAdapter's
// core range), coda layers 0..K-1, rank r, hidden n (= n_embd), streams hc (hc_dim = hc n):
//   per extra pass p (p = 0 .. T-2), own_pass_stride floats:
//     [0] the entry gate; [1 + s] the mixer's gate offset at core step s (added to the raw gate before the sigmoid)
//     D_e [r, n], U_e [n, r]: the entry's low-rank delta (its down- and up-projection)
//     per core step s, per kind (attn, mlp): A [r, n], B [n, r] (the LoRA's up-projection with its scale folded in)
//   shared by all passes (the trained mixers and the coda), own_shared_size floats:
//     per core step s: norm [hc_dim] (the mixer's 1 + norm), graw [hc_dim] (raw gate), D [r, hc_dim], U [hc_dim, r]
//     per coda layer j, per kind: A [r, n], B [n, r]
// Start values (own_init_host): identity (U and B zero, gate offsets 0, norm 0); the entry gate is 1 on Qwen4 (see own_init_host).
int own_scalars(const LoopAdapter& c) { return 1 + c.core_len(); }
int64_t own_pass_stride(const LoopAdapter& c) {
    const int64_t rn = (int64_t) c.entry_rank * c.n_embd;
    return own_scalars(c) + 2 * rn + (int64_t) c.core_len() * 4 * rn;
}
int64_t own_mix_stride(const LoopAdapter& c) {
    const int64_t r = c.entry_rank;
    return 2 * c.hc_dim + 2 * r * c.hc_dim;
}
int64_t own_shared_size(const LoopAdapter& c) {
    const int64_t rn = (int64_t) c.entry_rank * c.n_embd;
    return (int64_t) c.core_len() * own_mix_stride(c) + (int64_t) c.coda_lora_layers * 4 * rn;
}
int64_t own_param_count(const LoopAdapter& c) {
    return (int64_t) (c.num_passes - 1) * own_pass_stride(c) + own_shared_size(c);
}
// Own mode scratch: the chunk rows of own_h, own_d, own_scale, own_ns, own_na and own_tmp (see upload_own_store).
int64_t own_row_bytes(int64_t hc, int64_t hc_dim, int rank) {
    return ((hc * (int64_t) rank) + 3 * hc_dim + (int64_t) rank + 1) * (int64_t) sizeof(float);
}

// Own mode sizing (loop_adapter_load, with the free VRAM of the loading device): the parameters must fit in kOwnVramShare of it, and the
// chunk is the largest number of rows (up to kChunkTok, at least kOwnChunkMin) whose scratch fits in what the parameters leave.  Returns false
// with the sizes when the parameters do not fit at all.  With no measurement (free_bytes 0) the defaults are used and nothing is refused.
bool own_size_from_vram(const LoopAdapter& cfg, int64_t free_bytes, int& chunk, std::string& why) {
    const double params = (double) own_param_count(cfg) * sizeof(float);
    chunk = kChunkTok;
    if (free_bytes <= 0) return true;
    const double budget = kOwnVramShare * (double) free_bytes;
    if (params > budget) {
        char buf[320];
        std::snprintf(buf, sizeof buf,
                      "own mode needs %.0f MiB of parameters (rank %d, core %d layers, coda %d) but the share of free VRAM it may take is "
                      "%.0f MiB (%.0f%% of %.0f MiB free): refused",
                      params / 1048576.0, cfg.entry_rank, cfg.core_len(), cfg.coda_lora_layers, budget / 1048576.0, 100.0 * kOwnVramShare,
                      (double) free_bytes / 1048576.0);
        why = buf;
        return false;
    }
    const double left = budget - params;
    const double rows = left / (double) own_row_bytes(cfg.hc, cfg.hc_dim, cfg.entry_rank);
    if (rows >= (double) kChunkTok) chunk = kChunkTok;
    else if (rows < (double) kOwnChunkMin) chunk = kOwnChunkMin;
    else chunk = (int) rows;
    return true;
}

// STRATA_LOOP_OWN_RANK (read once at each own load; 1..128): overrides the rank sized from the free VRAM.  env_set says whether it was given.
bool own_rank_env(int sized_rank, int& rank, bool& env_set, std::string& err) {
    rank = sized_rank;
    env_set = false;
    const char* e = std::getenv("STRATA_LOOP_OWN_RANK");
    if (e == nullptr || e[0] == '\0') return true;
    char* end = nullptr;
    const long v = std::strtol(e, &end, 10);
    if (end == e || *end != '\0' || v < 1 || v > kMaxRank) {
        err = std::string("loop_adapter: STRATA_LOOP_OWN_RANK='") + e + "' must be a whole number 1.." + std::to_string(kMaxRank);
        return false;
    }
    rank = (int) v;
    env_set = true;
    return true;
}

// STRATA_LOOP_OWN_CHUNK (read once at each own load; 1..4096 rows): overrides the chunk sized from the free VRAM.  env_set as for the rank.
bool own_chunk_env(int sized_chunk, int& chunk, bool& env_set, std::string& err) {
    chunk = sized_chunk;
    env_set = false;
    const char* e = std::getenv("STRATA_LOOP_OWN_CHUNK");
    if (e == nullptr || e[0] == '\0') return true;
    char* end = nullptr;
    const long v = std::strtol(e, &end, 10);
    if (end == e || *end != '\0' || v < 1 || v > kOwnChunkEnvMax) {
        err = std::string("loop_adapter: STRATA_LOOP_OWN_CHUNK='") + e + "' must be a whole number 1.." + std::to_string(kOwnChunkEnvMax);
        return false;
    }
    chunk = (int) v;
    env_set = true;
    return true;
}

// The own core range: the adapter's own fields (LoopAdapter's core_start / core_end, as a sidecar would set them), or STRATA_LOOP_OWN_CORE="lo-hi"
// (checked against n_layers).  The engine holds no other loop geometry for a model without a file.
bool own_core_env(LoopAdapter& cfg, std::string& err) {
    const char* e = std::getenv("STRATA_LOOP_OWN_CORE");
    if (e == nullptr || e[0] == '\0') return true;
    char* end = nullptr;
    const long a = std::strtol(e, &end, 10);
    if (end == e || *end != '-') {
        err = std::string("loop_adapter: STRATA_LOOP_OWN_CORE='") + e + "' is not lo-hi";
        return false;
    }
    const char* rest = end + 1;
    const long b = std::strtol(rest, &end, 10);
    if (end == rest || *end != '\0' || a < 0 || b <= a || b > cfg.n_layers) {
        err = std::string("loop_adapter: STRATA_LOOP_OWN_CORE='") + e + "' needs 0 <= lo < hi <= n_layers";
        return false;
    }
    cfg.core_start = (int) a;
    cfg.core_end = (int) b;
    return true;
}

// STRATA_LOOP_OWN_STEP_MAX: the largest added change of an own step, as a fraction of the residual's RMS.  Set in the environment, it is
// fixed at that value (an explicit override).  Unset, it starts at kOwnStepStart and loop_own_step_update moves it to the median of the
// measured later-pass change (STRATA_LOOP_SKIP=measure).  kOwnStepStart is the value in force until a measurement exists: the default
// this code always had, kept as the starting point rather than tuned.
constexpr float kOwnStepStart = 0.1f;
float g_own_step = kOwnStepStart;
bool g_own_step_fixed = false;

void own_step_setup() {
    static const bool once = [] {
        const char* e = std::getenv("STRATA_LOOP_OWN_STEP_MAX");
        if (e == nullptr || e[0] == '\0') return true;
        char* end = nullptr;
        const double d = std::strtod(e, &end);
        if (end == e || *end != '\0' || !(d > 0.0)) {
            std::fprintf(stderr, "strata loop: STRATA_LOOP_OWN_STEP_MAX='%s' is not a positive number (%g used)\n", e,
                         (double) kOwnStepStart);
            return true;
        }
        g_own_step = (float) d;
        g_own_step_fixed = true;
        return true;
    }();
    (void) once;
}

float own_step_max() {
    own_step_setup();
    return g_own_step;
}

// Own mode: no file, no LoRAs, no mixers or workspace weights.  The scalars start at zero and the up-projections too, so the delta is
// exactly zero and the pass is the identity (entry keeps m_prev, mixer keeps x).  Qwen4 is the one start that is not: its entry gate is 1
// (own_init_host).  The down-projections get a fixed deterministic
// start (uniform, scale 1/sqrt(n_embd)) so that a later learner has a gradient to move; they do not change the output while U is zero.
// The learned values are kept across restarts by loop_own_save / loop_own_load (below): the file holds g_own_host, the start values are only
// the first load's.
int64_t own_param_count(const LoopAdapter& cfg);
void own_init_host(const LoopAdapter& cfg) {
    const int64_t n = cfg.n_embd, r = cfg.entry_rank, hc_dim = cfg.hc_dim, rn = r * n;
    const int64_t ps = own_pass_stride(cfg), ms = own_mix_stride(cfg), sh = (int64_t) (cfg.num_passes - 1) * ps;
    const int core_len = cfg.core_len();
    g_own_host.assign((size_t) own_param_count(cfg), 0.0f);
    // Qwen4-35B-A3B (kQwen4Geometry): an extra pass starts from the core's INPUT, as the trained loop does (entry gate 1: R = anchor).  On
    // Qwen3.8 the gate is 0 (R = m_prev).  The learner moves the gate from here.
    const bool qwen4 = cfg.n_layers == strata::core::kQwen4Geometry.n_layers && n == strata::core::kQwen4Geometry.n_embd;
    uint32_t seed = 0x2545F491u;
    auto fill = [&](int64_t off, int64_t count, float scale) {   // uniform in [-scale, scale): the A and D blocks (the B and U blocks stay zero)
        for (int64_t k = 0; k < count; ++k) {
            seed = seed * 1664525u + 1013904223u;
            g_own_host[(size_t) (off + k)] = scale * ((float) (seed >> 8) * (2.0f / 16777216.0f) - 1.0f);
        }
    };
    const float dn = 1.0f / std::sqrt((float) n), dh = 1.0f / std::sqrt((float) hc_dim);
    for (int p = 0; p < cfg.num_passes - 1; ++p) {
        const int64_t b = (int64_t) p * ps;
        if (qwen4) g_own_host[(size_t) b] = 1.0f;
        fill(b + own_scalars(cfg), rn, dn);   // D_e
        for (int i = 0; i < core_len; ++i)
            for (int k = 0; k < 2; ++k) fill(b + own_scalars(cfg) + 2 * rn + (int64_t) (i * 2 + k) * 2 * rn, rn, dn);   // A of attn, mlp
    }
    for (int i = 0; i < core_len; ++i) {   // the shared mixers: norm 0 (1 + norm = 1), raw gate 0, D uniform, U zero
        const int64_t m = sh + (int64_t) i * ms;
        fill(m + 2 * hc_dim, r * hc_dim, dh);   // D (the raw gate and the norm stay 0)
    }
    const int64_t coda0 = sh + (int64_t) core_len * ms;
    for (int j = 0; j < cfg.coda_lora_layers; ++j)
        for (int k = 0; k < 2; ++k) fill(coda0 + (int64_t) (j * 2 + k) * 2 * rn, rn, dn);   // A of attn, mlp
}

// Uploads g_own_host (the current values: the start values on the primary load, the last loop_own_set values on a replica) to this
// device.  The same host copy feeds every device, so the replicas match the primary.
bool upload_own_store(LoopAdapterStore& st, int dev, LoopAdapter& cfg, std::string& err) {
    st.reset();
    st.device = dev;
    const int64_t rank = cfg.entry_rank, n = cfg.n_embd, hc_dim = cfg.hc_dim;
    const int core_len = cfg.core_len();
    if ((int64_t) g_own_host.size() != own_param_count(cfg)) {
        err = "loop_adapter: own parameters are not initialised (host copy size mismatch)";
        st.reset();
        return false;
    }
    st.own_params = st.upload_f32(g_own_host, err);
    if (!st.own_params) {
        st.reset();
        return false;
    }
    const size_t chunk = (size_t) cfg.own_chunk;
    st.own_h = static_cast<float*>(st.alloc_dev(chunk * (size_t) cfg.hc * (size_t) rank * sizeof(float), err));
    st.own_d = static_cast<float*>(st.alloc_dev(chunk * (size_t) hc_dim * sizeof(float), err));
    st.own_scale = static_cast<float*>(st.alloc_dev(chunk * sizeof(float), err));
    st.own_ns = static_cast<float*>(st.alloc_dev(chunk * (size_t) hc_dim * sizeof(float), err));
    st.own_na = static_cast<float*>(st.alloc_dev(chunk * (size_t) hc_dim * sizeof(float), err));
    st.own_tmp = static_cast<float*>(st.alloc_dev(chunk * (size_t) rank * sizeof(float), err));
    st.own_step_dev = static_cast<float*>(st.alloc_dev(sizeof(float), err));
    if (!st.own_h || !st.own_d || !st.own_scale || !st.own_ns || !st.own_na || !st.own_tmp || !st.own_step_dev) {
        st.reset();
        return false;
    }
    // the LoRA apply's rank-space scratch (lora_apply_f32) and the cuBLAS handle for its batched rows (the same as finish_store)
    st.d_lora_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
    if (!st.d_lora_tmp) {
        st.reset();
        return false;
    }
    if (cublasCreate(&st.blas) != CUBLAS_STATUS_SUCCESS) st.blas = nullptr;   // graceful fallback to the custom kernels
    {   // the step cell starts at the value in force (the env's, or the start value; a measured update moves it later)
        const float v = own_step_max();
        if (cudaMemcpy(st.own_step_dev, &v, sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            st.reset();
            return false;
        }
    }
    // The trained shape's LoRA views into the parameters: core [pass][core step][kind] and coda [coda layer][kind], each a pair (A, B).
    // B is stored with its scale folded in, so the apply is the file path's lora_apply with no extra factor.
    const int64_t ps = own_pass_stride(cfg), ms = own_mix_stride(cfg), sh = (int64_t) (cfg.num_passes - 1) * ps;
    const int64_t rn = rank * n;
    const size_t n_tgt = (size_t) LoopTarget::kCount;
    const LoopTarget tg[2] = {LoopTarget::kAttn, LoopTarget::kMlp};
    auto view = [&](int64_t a_off, LoopLoraPair& dst) {
        dst.a = st.own_params + a_off;
        dst.b_eff = st.own_params + a_off + rn;
        dst.in_dim = (int) n;
        dst.out_dim = (int) n;
        dst.rank = (int) rank;
    };
    st.core_loras.assign((size_t) (cfg.num_passes - 1) * (size_t) core_len * n_tgt, LoopLoraPair{});
    for (int p = 0; p < cfg.num_passes - 1; ++p)
        for (int i = 0; i < core_len; ++i)
            for (int k = 0; k < 2; ++k)
                view((int64_t) p * ps + own_scalars(cfg) + 2 * rn + (int64_t) (i * 2 + k) * 2 * rn,
                     st.core_loras[((size_t) p * (size_t) core_len + (size_t) i) * n_tgt + (size_t) tg[k]]);
    const int64_t coda0 = sh + (int64_t) core_len * ms;
    st.coda_loras.assign((size_t) cfg.coda_lora_layers * n_tgt, LoopLoraPair{});
    for (int j = 0; j < cfg.coda_lora_layers; ++j)
        for (int k = 0; k < 2; ++k) view(coda0 + (int64_t) (j * 2 + k) * 2 * rn, st.coda_loras[(size_t) j * n_tgt + (size_t) tg[k]]);
    cfg.total_lora_hooks = 2 * (cfg.num_passes - 1) * core_len + 2 * cfg.coda_lora_layers;
    st.ready = true;
    return true;
}

}  // namespace

const LoopAdapter& loop_adapter() { return g_pub; }

bool loop_ablate(const char* part) {
    static const std::string v = [] { const char* e = std::getenv("STRATA_LOOP_ABLATE"); return std::string(e != nullptr ? e : ""); }();
    return !v.empty() && v.find(part) != std::string::npos;
}

const LoopLoraPair* LoopAdapter::lora(int pass, int64_t layer, LoopTarget target) const {
    if (!loaded()) return nullptr;
    static const bool no_lora = loop_ablate("lora");
    if (no_lora) return nullptr;
    const LoopAdapterStore& st = current_store();
    if (!st.ready) return nullptr;
    const int ti = (int) target;
    if (ti < 0 || ti >= (int) LoopTarget::kCount) return nullptr;
    if (pass >= 1 && pass < num_passes && layer >= core_start && layer < core_end) {
        const size_t idx =
            ((size_t) (pass - 1) * (size_t) core_len() + (size_t) (layer - core_start)) * (size_t) LoopTarget::kCount +
            (size_t) ti;
        if (idx < st.core_loras.size() && st.core_loras[idx].valid()) return &st.core_loras[idx];
        return nullptr;
    }
    if (pass == 0 && layer >= core_end && layer < core_end + coda_lora_layers) {
        const size_t idx = (size_t) (layer - core_end) * (size_t) LoopTarget::kCount + (size_t) ti;
        if (idx < st.coda_loras.size() && st.coda_loras[idx].valid()) return &st.coda_loras[idx];
        return nullptr;
    }
    return nullptr;
}

void loop_adapter_free() {
    for (int d = 0; d < kMaxDevices; ++d) g_stores[d].reset();
    g_pub = LoopAdapter{};
    g_own = false;
    g_own_host.clear();
}

bool loop_adapter_load(const std::string& safetensors_path, int num_passes, float cd_omega, int64_t n_layers,
                       int64_t n_embd, int64_t hc, int64_t k, std::string& summary, std::string& err) {
    loop_adapter_free();
    if (num_passes < 2) {
        err = "loop_adapter: --loop-passes must be >= 2 (got " + std::to_string(num_passes) + ")";
        return false;
    }
    if (num_passes > 8) {
        err = "loop_adapter: --loop-passes > 8 is not supported";
        return false;
    }

    LoopAdapter cfg;
    cfg.num_passes = num_passes;
    cfg.cd_omega = cd_omega;
    cfg.n_layers = n_layers;
    cfg.n_embd = n_embd;
    cfg.hc = hc;
    cfg.hc_dim = n_embd * hc;
    cfg.k = k;
    cfg.ckpt_path = safetensors_path;
    // The record layout is the route's k: the loop's records and kernels are instances of it (native_router.cu), so any other k is refused here.
    if (!loop_records_k_supported(k)) {
        err = "loop_adapter: the loop has no record layout for top-" + std::to_string(k) + " routing (the route kernels: 8 and 10)";
        return false;
    }
    // The default core range: the middle third of this model's layers, from n_layers alone (loop_default_core_range: Qwen3.8's 48 layers give
    // [16, 32), Qwen4's 40 give [13, 27)).  A sidecar (.json) or STRATA_LOOP_OWN_CORE still overrides it.
    loop_default_core_range(n_layers, cfg.core_start, cfg.core_end);
    bool per_pass_cond = true;
    const bool own = safetensors_path == "own";
    int64_t own_free_bytes = 0;     // own mode: the free VRAM of the loading device at load (0 = not measured)
    bool own_rank_from_env = false, own_chunk_from_env = false;
    if (own) {
        cfg.coda_lora_layers = 0;
        // Qwen4-35B-A3B: the core is the trained loop's (strata_dual_coda_loop_v1, engine commit 781d9ab62: core_layers 12..27), not the middle third
        if (n_layers == strata::core::kQwen4Geometry.n_layers && n_embd == strata::core::kQwen4Geometry.n_embd) {
            cfg.core_start = kQwen4LoopCoreLo;
            cfg.core_end = kQwen4LoopCoreHi;
        }
        // Own mode is CUDA-only, and its warp reductions are written for 32-lane warps: refuse another warp size rather than sum wrongly.
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_HIP_GFX906) || defined(__HIPCC__)
        // A HIP build compiles this file through the compat headers (which do not map cudaDevAttrWarpSize), and its wave size is not 32 on every
        // AMD part: own mode is not built for it.  The file adapter is unchanged.
        err = "loop_adapter: --loop-adapter own is not available in a HIP build (the own kernels are written for 32-thread CUDA warps); "
              "the loop adapter is CUDA-only (no SYCL version either)";
        return false;
#else
        int warp_lanes = 0;
        if (cudaDeviceGetAttribute(&warp_lanes, cudaDevAttrWarpSize, current_dev()) != cudaSuccess || warp_lanes != 32) {
            err = "loop_adapter: --loop-adapter own needs a CUDA device with 32-thread warps (this device reports " +
                  std::to_string(warp_lanes) + "); the loop adapter is CUDA-only (no HIP or SYCL version)";
            return false;
        }
#endif
        if (!own_core_env(cfg, err)) return false;   // the core range: the adapter's own fields unless STRATA_LOOP_OWN_CORE
        // the coda: the layers after the core (Qwen4-35B-A3B: 28..39, the trained loop's coda); other models have none
        if (n_layers == strata::core::kQwen4Geometry.n_layers && n_embd == strata::core::kQwen4Geometry.n_embd)
            cfg.coda_lora_layers = (int) (n_layers - cfg.core_end);
        // the rank is the trained shape's (kOwnDefaultRank) unless STRATA_LOOP_OWN_RANK sets it; the free VRAM measured before any own
        // allocation decides whether the parameters fit (refused with the sizes when they do not) and the chunk
        if (!own_rank_env(kOwnDefaultRank, cfg.entry_rank, own_rank_from_env, err)) return false;
        cfg.mixer_rank = cfg.entry_rank;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) own_free_bytes = (int64_t) free_b;
        int sized_chunk = kChunkTok;
        std::string why;
        if (!own_size_from_vram(cfg, own_free_bytes, sized_chunk, why)) {
            err = "loop_adapter: " + why;
            return false;
        }
        if (!own_chunk_env(sized_chunk, cfg.own_chunk, own_chunk_from_env, err)) return false;
    }

    // Try sidecar JSON (<stem>.json) for core_start, core_end, coda_lora_layers, lora_alpha, t_max, mode.
    if (!own) {
        std::string jpath = safetensors_path;
        const size_t dot = jpath.rfind(".safetensors");
        if (dot != std::string::npos && dot + 12 == jpath.size()) jpath.replace(dot, 12, ".json");
        std::ifstream jf(jpath);
        if (jf) {
            std::string jtxt((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
            JsonVal jroot;
            if (parse_json(jtxt, jroot) && jroot.type == JsonVal::kObj) {
                auto get_int = [&](const char* k, int& dst) {
                    auto it = jroot.obj.find(k);
                    if (it != jroot.obj.end() && it->second.type == JsonVal::kNum) dst = (int) it->second.num;
                };
                auto get_flt = [&](const char* k, float& dst) {
                    auto it = jroot.obj.find(k);
                    if (it != jroot.obj.end() && it->second.type == JsonVal::kNum) dst = (float) it->second.num;
                };
                auto get_bool = [&](const char* k, bool& dst) {
                    auto it = jroot.obj.find(k);
                    if (it != jroot.obj.end() && it->second.type == JsonVal::kBool) dst = it->second.b;
                };
                auto get_str = [&](const char* k, std::string& dst) {
                    auto it = jroot.obj.find(k);
                    if (it != jroot.obj.end() && it->second.type == JsonVal::kStr) dst = it->second.str;
                };
                get_int("core_start", cfg.core_start);
                get_int("core_end", cfg.core_end);
                get_int("coda_lora_layers", cfg.coda_lora_layers);
                get_int("t_max", cfg.t_max);
                get_flt("lora_alpha", cfg.lora_alpha);
                get_bool("per_pass_conditioning", per_pass_cond);
                get_str("mode", cfg.mode);
            }
        }
    }

    if (cfg.core_start < 0 || cfg.core_end <= cfg.core_start || cfg.core_end > n_layers) {
        err = "loop_adapter: invalid core range [" + std::to_string(cfg.core_start) + ", " +
              std::to_string(cfg.core_end) + ") for n_layers=" + std::to_string(n_layers);
        return false;
    }
    if (cfg.mode != "gated_workspace") {
        err = "loop_adapter: only mode='gated_workspace' is currently implemented (got '" + cfg.mode + "')";
        return false;
    }

    const int dev = current_dev();
    if (own) {
        own_init_host(cfg);   // the start values; every replica is uploaded from this host copy
        if (!upload_own_store(g_stores[dev], dev, cfg, err)) return false;
    } else {
        std::map<std::string, HostTensor> tensors;
        if (!load_safetensors_cpu(safetensors_path, tensors, err)) return false;
        if (!upload_to_store(g_stores[dev], dev, tensors, cfg, per_pass_cond, err)) {
            // a file trained for another width or stream count (the borrowed adapter is Qwen3.8's): one line, and nothing is loaded
            err = "loop_adapter: " + safetensors_path + " does not fit this model (n_embd " + std::to_string(n_embd) + ", " +
                  std::to_string(hc) + " streams): " + err;
            return false;
        }
    }

    cfg.is_loaded = true;
    g_pub = cfg;
    g_per_pass_cond = per_pass_cond;
    g_own = own;

    char buf[256];
    std::snprintf(buf, sizeof buf, "%sT=%d core=[%d,%d) coda=%d hooks=%d mode=%s cd_omega=%.3f",
                  own ? "own (no file, CUDA only) " : "", cfg.num_passes, cfg.core_start, cfg.core_end, cfg.coda_lora_layers,
                  cfg.total_lora_hooks, cfg.mode.c_str(), cfg.cd_omega);
    summary = buf;
    if (own) {   // the real device bytes, in the same log line: the FP32 parameters plus the chunk scratch of the low-rank delta
        const int64_t n_params = own_param_count(cfg);
        const int64_t bytes = n_params * (int64_t) sizeof(float) + (int64_t) cfg.own_chunk * own_row_bytes(cfg.hc, cfg.hc_dim, cfg.entry_rank);
        // where the rank and the chunk came from: an override, the free VRAM just measured, or the old constant when it was not measured
        const bool measured = own_free_bytes > 0;
        char own_buf[512];
        std::snprintf(own_buf, sizeof own_buf,
                      " rank=%d (%s) core=%d coda=%d chunk=%d (%s) free VRAM %.0f MiB on CUDA%d (own share %.0f%%)"
                      " step_max=%.3g params=%lld floats, device bytes %lld (%.2f MiB)",
                      cfg.entry_rank, own_rank_from_env ? "STRATA_LOOP_OWN_RANK" : "trained shape",
                      cfg.core_len(), cfg.coda_lora_layers,
                      cfg.own_chunk, own_chunk_from_env ? "STRATA_LOOP_OWN_CHUNK" : (measured ? "fits the free VRAM" : "default, not measured"),
                      (double) own_free_bytes / 1048576.0, current_dev(), 100.0 * kOwnVramShare, (double) own_step_max(),
                      (long long) n_params, (long long) bytes, (double) bytes / 1048576.0);
        summary += own_buf;
    }
    return true;
}

bool loop_adapter_replicate(std::string& err) {
    if (!g_pub.loaded()) return true;
    const int dev = current_dev();
    if (g_stores[dev].ready) return true;
    LoopAdapter cfg_copy = g_pub;
    if (g_own) return upload_own_store(g_stores[dev], dev, cfg_copy, err);
    std::map<std::string, HostTensor> tensors;
    if (!load_safetensors_cpu(g_pub.ckpt_path, tensors, err)) return false;
    return upload_to_store(g_stores[dev], dev, tensors, cfg_copy, g_per_pass_cond, err);
}

bool loop_own() { return g_own && g_pub.loaded(); }

// Writes one own float to the host copy and to every device that holds a replica.  Call it only between requests: every launch of the
// entry and the mixer (decode windows and the prompt read alike, prefill.cpp) reads these parameters, so a value that changes during a
// window or a prompt would be read half old, half new.  Nothing in this file enforces that; the caller must.
bool loop_own_set(int pass_idx, int slot, float v) {
    if (!loop_own()) return false;
    const int64_t stride = own_pass_stride(g_pub);
    if (pass_idx < 0 || pass_idx >= g_pub.extra_passes() || slot < 0 || slot >= own_scalars(g_pub)) return false;
    const size_t off = (size_t) pass_idx * (size_t) stride + (size_t) slot;
    if (off >= g_own_host.size()) return false;
    g_own_host[off] = v;
    g_own_dirty = true;   // the next loop_own_save writes the host copy (the file is the whole vector, see loop_own_save)
    int prev = -1;
    (void) cudaGetDevice(&prev);
    bool ok = true;
    for (int d = 0; d < kMaxDevices; ++d) {
        LoopAdapterStore& st = g_stores[d];
        if (!st.ready || st.own_params == nullptr) continue;
        if (cudaSetDevice(d) != cudaSuccess || cudaMemcpy(st.own_params + off, &v, sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
            ok = false;
    }
    if (prev >= 0) (void) cudaSetDevice(prev);
    return ok;
}

// C2: the fixed unit direction of entry column r over the n_embd outputs: DCT-II mode r + 1, sqrt(2 / n) cos(pi (2i + 1)(r + 1) / (2n)).  No seed,
// the same on every machine (up to libm).  Why a fixed basis: the learner moves one signed coefficient per rank direction (a derivative-free
// ladder needs a scalar per move), and each direction is a smooth, mutually orthogonal pattern over the channels.
static double entry_dir_value(int64_t n, int r, int64_t i) {
    const double pi = 3.14159265358979323846;
    return std::sqrt(2.0 / (double) n) * std::cos(pi * (double) (2 * i + 1) * (double) (r + 1) / (2.0 * (double) n));
}

bool loop_own_set_entry_column(int pass_idx, int r, double s) {
    if (!loop_own()) return false;
    const int64_t n = g_pub.n_embd;
    const int rank = g_pub.entry_rank;
    if (pass_idx < 0 || pass_idx >= g_pub.extra_passes() || r < 0 || r >= rank) return false;
    const int64_t stride = own_pass_stride(g_pub);
    const size_t u0 = (size_t) pass_idx * (size_t) stride + (size_t) own_scalars(g_pub) + (size_t) rank * (size_t) n;   // U_e [n_embd, rank]
    if (u0 + (size_t) n * (size_t) rank > g_own_host.size()) return false;
    for (int64_t i = 0; i < n; ++i)
        g_own_host[u0 + (size_t) i * (size_t) rank + (size_t) r] = (float) (s * entry_dir_value(n, r, i));
    g_own_dirty = true;   // the next loop_own_save writes the host copy, as in loop_own_set
    int prev = -1;
    (void) cudaGetDevice(&prev);
    bool ok = true;
    for (int d = 0; d < kMaxDevices; ++d) {
        LoopAdapterStore& st = g_stores[d];
        if (!st.ready || st.own_params == nullptr) continue;
        // one column: n values, one per row of U_e, the rows rank floats apart on both sides
        const float* src = g_own_host.data() + u0 + (size_t) r;
        if (cudaSetDevice(d) != cudaSuccess ||
            cudaMemcpy2D(st.own_params + u0 + (size_t) r, (size_t) rank * sizeof(float), src, (size_t) rank * sizeof(float), sizeof(float),
                         (size_t) n, cudaMemcpyHostToDevice) != cudaSuccess)
            ok = false;
    }
    if (prev >= 0) (void) cudaSetDevice(prev);
    return ok;
}

bool loop_own_entry_coeff(int pass_idx, double* out) {
    if (!loop_own() || out == nullptr) return false;
    const int64_t n = g_pub.n_embd;
    const int rank = g_pub.entry_rank;
    if (pass_idx < 0 || pass_idx >= g_pub.extra_passes()) return false;
    LoopAdapterStore& st = current_store();
    if (st.own_params == nullptr) return false;
    const int64_t stride = own_pass_stride(g_pub);
    const size_t u0 = (size_t) pass_idx * (size_t) stride + (size_t) own_scalars(g_pub) + (size_t) rank * (size_t) n;
    std::vector<float> u((size_t) n * (size_t) rank);
    if (cudaMemcpy(u.data(), st.own_params + u0, u.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    for (int r = 0; r < rank; ++r) {
        double c = 0.0;
        for (int64_t i = 0; i < n; ++i) c += (double) u[(size_t) i * (size_t) rank + (size_t) r] * entry_dir_value(n, r, i);
        out[r] = c;
    }
    return true;
}

void loop_own_entry_energy_on(int rank) { g_own_entry_rank = rank > 0 ? rank : 0; }

float* loop_own_params(int* n_floats) {
    if (!loop_own()) return nullptr;
    LoopAdapterStore& st = current_store();
    if (n_floats != nullptr)
        *n_floats = (int) own_param_count(g_pub);
    return st.own_params;
}

int64_t loop_own_pass_stride() { return own_pass_stride(g_pub); }

// --- own-mode learner measurements (loop_adapter.hpp: loop_own_acc_*) ---
// The sums live on the current device's store.  They are launched only by the own entry and mixer below, and only while allocated, so a
// run without the learner launches nothing extra.  The decode window zeroes them before it launches (loop_own_acc_reset), so a prompt read
// between windows adds nothing that a window then reads.
bool loop_own_acc_alloc(int n_doubles, std::string& err) {
    if (!loop_own() || n_doubles < 1) {
        err = "loop_adapter: the own learner measurements need own mode";
        return false;
    }
    LoopAdapterStore& st = current_store();
    if (!st.ready) {
        err = "loop_adapter: the own learner measurements need a loaded adapter on this device";
        return false;
    }
    if (st.own_acc == nullptr || st.own_acc_n < n_doubles) {
        st.own_acc = static_cast<double*>(st.alloc_dev((size_t) n_doubles * sizeof(double), err));
        if (st.own_acc == nullptr) return false;
        st.own_acc_n = n_doubles;
    }
    if (cudaMemset(st.own_acc, 0, (size_t) st.own_acc_n * sizeof(double)) != cudaSuccess) {
        err = "loop_adapter: cannot zero the own learner measurements";
        return false;
    }
    return true;
}

void loop_own_acc_reset(void* stream) {
    LoopAdapterStore& st = current_store();
    if (st.own_acc == nullptr) return;
    (void) cudaMemsetAsync(st.own_acc, 0, (size_t) st.own_acc_n * sizeof(double), static_cast<cudaStream_t>(stream));
}

bool loop_own_acc_read(double* host, int n_doubles) {
    LoopAdapterStore& st = current_store();
    if (st.own_acc == nullptr || host == nullptr || n_doubles < 1 || n_doubles > st.own_acc_n) return false;
    return cudaMemcpy(host, st.own_acc, (size_t) n_doubles * sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess;
}

float loop_own_step_bound() { return own_step_max(); }

// Between windows (never inside a prompt read): moves the own step max to v on every ready device, as loop_own_set does for the parameters.
// Nothing happens when the env fixes the value, or when v is not positive or is already in force.  Returns true when the value changed.
bool loop_own_step_update(float v) {
    own_step_setup();
    if (g_own_step_fixed || !(v > 0.0f) || v == g_own_step) return false;
    g_own_step = v;
    int prev = -1;
    (void) cudaGetDevice(&prev);
    for (int d = 0; d < kMaxDevices; ++d) {
        LoopAdapterStore& st = g_stores[d];
        if (!st.ready || st.own_step_dev == nullptr) continue;
        if (cudaSetDevice(d) == cudaSuccess) (void) cudaMemcpy(st.own_step_dev, &v, sizeof(float), cudaMemcpyHostToDevice);
    }
    if (prev >= 0) (void) cudaSetDevice(prev);
    return true;
}

// --- per-row measurement buffer (loop_adapter.hpp: loop_own_row_*) ---
void loop_own_row_attach(double* buf, int rows, int passes) {
    LoopAdapterStore& st = current_store();
    st.own_row = buf;
    st.own_row_rows = buf != nullptr ? rows : 0;
    st.own_row_passes = buf != nullptr ? passes : 0;
}

void loop_own_row_capture(bool on, int row0) {
    g_row_on = on;
    g_row0 = row0;
}


// --- own-mode learned parameters on disk (--loop-adapter own) ---
// The file is the magic "SOWN", a u32 version, the loop shape (n_embd, num_passes, core_start, core_end, entry_rank, hc, the float count) and
// then the float count of FP32 values in g_own_host's layout (loop_own_set).  Load is whole or nothing: the file is read in full and checked
// against the shape and its own length, then copied to the host copy and to every device; if a device copy fails, the previous values are
// written back.  Nothing is half-loaded.  A file adapter never writes or reads this file (its learned files have other names and magics), and
// own mode never reads a file of another shape or version: each refusal is one reason, and the caller logs that one line.
namespace {

constexpr char kOwnMagic[4] = {'S', 'O', 'W', 'N'};
constexpr uint32_t kOwnFileVersion = 2;   // 2: the trained shape (per-core-step mixers, LoRAs, coda; the shared block)

struct OwnFileHeader {
    char magic[4];
    uint32_t version;
    int64_t n_embd, num_passes, core_start, core_end, entry_rank, hc, n_floats;
};

// Writes `vals` to every device that holds a replica of the own parameters.  False on the first failed copy (the caller restores).
bool own_upload_all(const std::vector<float>& vals) {
    int prev = -1;
    (void) cudaGetDevice(&prev);
    bool ok = true;
    for (int d = 0; d < kMaxDevices; ++d) {
        LoopAdapterStore& st = g_stores[d];
        if (!st.ready || st.own_params == nullptr) continue;
        if (cudaSetDevice(d) != cudaSuccess ||
            cudaMemcpy(st.own_params, vals.data(), vals.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
            ok = false;
    }
    if (prev >= 0) (void) cudaSetDevice(prev);
    return ok;
}

}  // namespace

// STRATA_OWN_SAVE (read once): unset or any value but 0 = on.  0 = the own parameters are neither saved nor loaded (each start is the identity).
bool loop_own_save_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_OWN_SAVE");
        return e == nullptr || e[0] == '\0' || std::atoi(e) != 0;
    }();
    return on;
}

bool loop_own_save(const std::string& path, std::string& msg) {
    if (!loop_own()) {
        msg = "not own mode";
        return false;
    }
    if (!g_own_dirty) {
        msg = "unchanged since the last save or load";
        return true;
    }
    const LoopAdapter& cfg = g_pub;
    OwnFileHeader h{};
    std::memcpy(h.magic, kOwnMagic, sizeof kOwnMagic);
    h.version = kOwnFileVersion;
    h.n_embd = cfg.n_embd;
    h.num_passes = cfg.num_passes;
    h.core_start = cfg.core_start;
    h.core_end = cfg.core_end;
    h.entry_rank = cfg.entry_rank;
    h.hc = cfg.hc;
    h.n_floats = (int64_t) g_own_host.size();
    // a temporary file beside the target, then a rename: the target is either the old file or the new one, never a partial write
    const std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) {
            msg = "cannot open " + tmp;
            return false;
        }
        f.write(reinterpret_cast<const char*>(&h), (std::streamsize) sizeof h);
        f.write(reinterpret_cast<const char*>(g_own_host.data()), (std::streamsize) (g_own_host.size() * sizeof(float)));
        f.close();
        if (!f) {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            msg = "write failed: " + tmp;
            return false;
        }
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::error_code ec2;
        std::filesystem::remove(tmp, ec2);
        msg = "rename failed: " + path;
        return false;
    }
    g_own_dirty = false;
    msg = "saved " + path + " (" + std::to_string(h.n_floats) + " values)";
    return true;
}

bool loop_own_load(const std::string& path, std::string& msg) {
    if (!loop_own()) {
        msg = "not own mode";
        return false;
    }
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        msg = "no saved state yet";
        return false;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        msg = "cannot open " + path;
        return false;
    }
    OwnFileHeader h{};
    f.read(reinterpret_cast<char*>(&h), (std::streamsize) sizeof h);
    if (!f) {
        msg = "file too short (ignored)";
        return false;
    }
    if (std::memcmp(h.magic, kOwnMagic, sizeof kOwnMagic) != 0) {
        msg = "not an own-mode file (ignored)";
        return false;
    }
    if (h.version != kOwnFileVersion) {
        msg = "own-mode file version " + std::to_string(h.version) + " is not " + std::to_string(kOwnFileVersion) + " (ignored)";
        return false;
    }
    const LoopAdapter& cfg = g_pub;
    // The shared block (the mixers and the coda) follows the passes, so a file is usable only whole: the same pass count and every other
    // dimension, and a float count of exactly own_param_count.
    const bool same_dims = h.n_embd == (int64_t) cfg.n_embd && h.core_start == (int64_t) cfg.core_start &&
                           h.core_end == (int64_t) cfg.core_end && h.entry_rank == (int64_t) cfg.entry_rank && h.hc == (int64_t) cfg.hc &&
                           h.num_passes == (int64_t) cfg.num_passes;
    if (!same_dims || h.n_floats != own_param_count(cfg) || (int64_t) g_own_host.size() != own_param_count(cfg)) {
        msg = "saved for another loop shape (ignored)";
        return false;
    }
    // the file must be exactly the header and its floats: a short or a long file is refused before any value is taken
    f.seekg(0, std::ios::end);
    const std::streamoff size = f.tellg();
    const std::streamoff want = (std::streamoff) sizeof h + (std::streamoff) h.n_floats * (std::streamoff) sizeof(float);
    if (size != want) {
        msg = "file length does not match its header (ignored)";
        return false;
    }
    f.seekg((std::streamoff) sizeof h, std::ios::beg);
    std::vector<float> file_vals((size_t) h.n_floats);
    f.read(reinterpret_cast<char*>(file_vals.data()), (std::streamsize) (file_vals.size() * sizeof(float)));
    if (!f) {
        msg = "read failed (ignored)";
        return false;
    }
    std::vector<float> vals = std::move(file_vals);
    // commit: the host copy and every device, or the previous values back on both
    const std::vector<float> old = g_own_host;
    g_own_host = std::move(vals);
    if (!own_upload_all(g_own_host)) {
        g_own_host = old;
        (void) own_upload_all(old);
        msg = "device copy failed: the previous values are kept";
        return false;
    }
    g_own_dirty = false;
    msg = "loaded " + path + " (" + std::to_string(h.n_floats) + " values)";
    return true;
}

namespace {

// Layers of `kind` below `x`.  QSA layers are `l % I == I - 1`, so exactly `x / I` of them lie below `x`.
int64_t kind_below(LoopStateKind kind, int64_t I, int64_t x) { return kind == LoopStateKind::kQsa ? x / I : x - x / I; }

// Layers of `kind` in `[lo, hi)`; zero for an empty range.
int64_t kind_in(LoopStateKind kind, int64_t I, int64_t lo, int64_t hi) {
    return hi <= lo ? 0 : kind_below(kind, I, hi) - kind_below(kind, I, lo);
}

// The state row of a core layer's extra visit.  An owner's extra rows follow its base rows of the kind, which end at
// `hi`: `kind_below(hi)` rows come first, then pass p's block of the owner's `h` core layers of that kind, and inside
// a block the layer's rank among them.  build_loop_schedule (a range holding the whole core) and build_loop_itinerary
// (a stage holding part of it) both assign their extra rows by this one rule, so the carve and the walk agree.
int64_t extra_row(LoopStateKind kind, int64_t I, int64_t hi, int pass, int64_t h, int64_t rank) {
    return kind_below(kind, I, hi) + (int64_t) (pass - 1) * h + rank;
}

}  // namespace

bool loop_detector_shared() {
    const char* e = std::getenv("STRATA_LOOP_SKIP");
    return e != nullptr && std::strcmp(e, "detector") == 0;
}

int64_t loop_visit_count(LoopStateKind kind, int64_t qsa_interval, int64_t layer_lo, int64_t layer_hi) {
    const LoopAdapter& la = g_pub;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    const int64_t lo = std::max<int64_t>(layer_lo, 0), hi = std::max<int64_t>(layer_hi, lo);
    // pass 0: every layer of the kind in the range; the extra passes revisit only the core layers of the kind
    const int64_t base = kind_in(kind, I, lo, hi);
    const int64_t core = kind_in(kind, I, std::max<int64_t>(lo, la.core_start), std::min<int64_t>(hi, la.core_end));
    return base + (kind == LoopStateKind::kQsa && loop_detector_shared() ? 0 : (int64_t) la.extra_passes() * core);
}

std::vector<LoopStep> build_loop_schedule(int64_t n_layers, int64_t qsa_interval, int64_t layer_lo, int64_t layer_hi, bool plain) {
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    if (layer_hi < 0 || layer_hi > n_layers) layer_hi = n_layers;
    if (layer_lo < 0) layer_lo = 0;

    std::vector<int64_t> base_gdn((size_t) n_layers, -1);
    std::vector<int64_t> base_qsa((size_t) n_layers, -1);
    int64_t gi = 0, qi = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        if ((l % I) == (I - 1)) base_qsa[(size_t) l] = qi++;
        else base_gdn[(size_t) l] = gi++;
    }

    const LoopAdapter& la = g_pub;
    std::vector<LoopStep> out;
    if (!la.loaded() || plain) {
        out.reserve((size_t) (layer_hi - layer_lo));
        for (int64_t l = layer_lo; l < layer_hi; ++l) {
            LoopStep s;
            s.layer = l;
            s.pass = 0;
            s.gdn_slot = base_gdn[(size_t) l];
            s.qsa_slot = base_qsa[(size_t) l];
            s.materialize_after = (l == n_layers - 1) || (l == layer_hi - 1 && layer_hi < n_layers);
            s.pending_before = (l > layer_lo);
            out.push_back(s);
        }
        return out;
    }

    // Prelude + Core pass 0
    for (int64_t l = layer_lo; l < std::min<int64_t>(layer_hi, (int64_t) la.core_end); ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        s.gdn_slot = base_gdn[(size_t) l];
        s.qsa_slot = base_qsa[(size_t) l];
        s.save_anchor_before = (layer_lo == la.core_start && l == la.core_start);
        s.save_anchor_after = (l == la.core_start - 1 && layer_hi >= la.core_end);
        s.save_mprev_after = (l == la.core_end - 1 && layer_lo <= la.core_start);
        out.push_back(s);
    }
    // Extra passes p = 1..T-1 over [core_start, core_end)
    if (layer_lo <= la.core_start && layer_hi >= la.core_end) {
        for (int p = 1; p < la.num_passes; ++p) {
            for (int i = 0; i < la.core_len(); ++i) {
                const int64_t l = la.core_start + i;
                LoopStep s;
                s.layer = l;
                s.pass = p;
                s.core_step = i;
                // the extra rows follow the range's base rows (extra_row); this range holds the whole core
                const LoopStateKind kind = (l % I) == (I - 1) ? LoopStateKind::kQsa : LoopStateKind::kGdn;
                const int64_t h = kind_in(kind, I, la.core_start, la.core_end);
                const int64_t rank = kind_in(kind, I, la.core_start, l);
                const int64_t row = extra_row(kind, I, layer_hi, p, h, rank);
                if (kind == LoopStateKind::kQsa) s.qsa_slot = loop_detector_shared() ? base_qsa[(size_t) l] : row;
                else s.gdn_slot = row;
                s.run_workspace_entry = (i == 0);
                s.run_cross_pass_mixer = true;
                s.save_mprev_after = (i == la.core_len() - 1);
                out.push_back(s);
            }
        }
    }
    // Coda [core_end, layer_hi)
    for (int64_t l = std::max<int64_t>(layer_lo, (int64_t) la.core_end); l < layer_hi; ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        s.gdn_slot = base_gdn[(size_t) l];
        s.qsa_slot = base_qsa[(size_t) l];
        out.push_back(s);
    }

    // Mark materialization and pending FFN write flags consistently across all step boundaries
    for (size_t idx = 0; idx < out.size(); ++idx) {
        LoopStep& cur = out[idx];
        const bool next_needs_r =
            (idx + 1 < out.size()) &&
            (out[idx + 1].run_workspace_entry || out[idx + 1].run_cross_pass_mixer || out[idx + 1].save_anchor_before);
        const bool stage_exit = (idx + 1 == out.size() && layer_hi < n_layers);
        cur.materialize_after = (cur.layer == n_layers - 1 && cur.pass == 0) || stage_exit || cur.save_anchor_after ||
                                cur.save_mprev_after || next_needs_r;
        cur.pending_before = (idx > 0) && !out[idx - 1].materialize_after;
        // E13: when the next step is a cross-pass mixer and nothing else needs R here, this step's write may stay
        // pending: that mixer folds it in (loop_cross_pass_mixer_fused).  materialize_after is left as it was.
        const bool next_mixer_only = (idx + 1 < out.size()) && out[idx + 1].run_cross_pass_mixer &&
                                     !out[idx + 1].run_workspace_entry && !out[idx + 1].save_anchor_before;
        const bool other_reason = (cur.layer == n_layers - 1 && cur.pass == 0) || stage_exit ||
                                  cur.save_anchor_after || cur.save_mprev_after;
        cur.defer_write_after = next_mixer_only && !other_reason;
        if (cur.defer_write_after) out[idx + 1].fold_pending_write = true;
    }
    return out;
}

bool loop_split_cyclic(const std::vector<int64_t>& stage_begin) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded()) return false;
    for (size_t i = 1; i < stage_begin.size(); ++i)
        if (stage_begin[i] > la.core_start && stage_begin[i] < la.core_end) return true;
    return false;
}

std::vector<LoopVisit> build_loop_itinerary(int64_t n_layers, int64_t qsa_interval, const std::vector<int64_t>& stage_begin) {
    std::vector<LoopVisit> visits;
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || stage_begin.empty() || stage_begin[0] != 0) return visits;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    const int64_t A = la.core_start, B = la.core_end;
    const int P = la.num_passes;
    const int S = (int) stage_begin.size();
    auto is_q = [&](int64_t l) { return (l % I) == (I - 1); };
    auto owner_of = [&](int64_t l) {
        int o = 0;
        while (o + 1 < S && l >= stage_begin[(size_t) o + 1]) ++o;
        return o;
    };
    auto stage_end = [&](int o) { return o + 1 < S ? stage_begin[(size_t) o + 1] : n_layers; };
    // per owner and type: the core layers it holds (h) and each one's rank (r)
    std::vector<int64_t> rank((size_t) n_layers, 0), h_g((size_t) S, 0), h_q((size_t) S, 0);
    for (int64_t l = A; l < B; ++l) {
        const int o = owner_of(l);
        rank[(size_t) l] = is_q(l) ? h_q[(size_t) o]++ : h_g[(size_t) o]++;
    }
    auto base_step = [&](int64_t l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        if (is_q(l)) s.qsa_slot = kind_below(LoopStateKind::kQsa, I, l);
        else s.gdn_slot = kind_below(LoopStateKind::kGdn, I, l);
        return s;
    };
    std::vector<LoopStep> order;
    for (int64_t l = 0; l < B; ++l) order.push_back(base_step(l));
    for (int p = 1; p < P; ++p)
        for (int64_t l = A; l < B; ++l) {
            const int o = owner_of(l);
            const bool q = is_q(l);
            LoopStep s;
            s.layer = l;
            s.pass = p;
            s.core_step = (int) (l - A);
            const LoopStateKind kind = q ? LoopStateKind::kQsa : LoopStateKind::kGdn;
            const int64_t h = q ? h_q[(size_t) o] : h_g[(size_t) o];
            const int64_t row = extra_row(kind, I, stage_end(o), p, h, rank[(size_t) l]);
            if (q) s.qsa_slot = row;
            else s.gdn_slot = row;
            s.run_workspace_entry = l == A;
            s.run_cross_pass_mixer = true;
            order.push_back(s);
        }
    for (int64_t l = B; l < n_layers; ++l) order.push_back(base_step(l));
    // the anchor is the core's materialized input on pass 0, kept by the core's first owner
    if (A > 0 && owner_of(A - 1) == owner_of(A)) order[(size_t) A - 1].save_anchor_after = true;
    else order[(size_t) A].save_anchor_before = true;
    for (LoopStep& s : order)
        if (s.layer == B - 1) s.save_mprev_after = true;   // every pass: the next pass's m_prev, and LoopCD on the last
    // coalesce consecutive steps of one owner
    for (const LoopStep& s : order) {
        const int o = owner_of(s.layer);
        if (visits.empty() || visits.back().owner != o) {
            visits.emplace_back();
            visits.back().owner = o;
        }
        visits.back().steps.push_back(s);
    }
    const int last_core_owner = owner_of(B - 1);
    std::vector<bool> seen((size_t) S, false);
    for (size_t j = 0; j < visits.size(); ++j) {
        LoopVisit& v = visits[j];
        v.embed = j == 0;
        v.head = j + 1 == visits.size();
        v.owner_first = !seen[(size_t) v.owner];
        seen[(size_t) v.owner] = true;
        const LoopStep& first = v.steps.front();
        if (first.pass >= 1) {
            if (first.run_workspace_entry) v.mprev_in = 1;
            else if (v.owner != last_core_owner) {
                v.mprev_in = 2;
                visits[j - 1].mprev_out = true;
            }
        }
        for (const LoopStep& s : v.steps) v.ple = v.ple || (s.layer == 1 && s.pass == 0);
        for (size_t i = 0; i < v.steps.size(); ++i) {
            LoopStep& cur = v.steps[i];
            const bool next_needs_r = i + 1 < v.steps.size() &&
                                      (v.steps[i + 1].run_workspace_entry || v.steps[i + 1].run_cross_pass_mixer ||
                                       v.steps[i + 1].save_anchor_before);
            const bool exit = i + 1 == v.steps.size() && !v.head;
            cur.materialize_after = (cur.layer == n_layers - 1 && cur.pass == 0) || exit || cur.save_anchor_after ||
                                    cur.save_mprev_after || next_needs_r;
            cur.pending_before = i > 0 && !v.steps[i - 1].materialize_after;
            // E13 (as in build_loop_schedule): a write needed only by the next cross-pass mixer of this visit may stay
            // pending.  A visit's last step always materializes (exit), so the fold never crosses a visit boundary.
            const bool next_mixer_only = i + 1 < v.steps.size() && v.steps[i + 1].run_cross_pass_mixer &&
                                         !v.steps[i + 1].run_workspace_entry && !v.steps[i + 1].save_anchor_before;
            const bool other_reason = (cur.layer == n_layers - 1 && cur.pass == 0) || exit || cur.save_anchor_after ||
                                      cur.save_mprev_after;
            cur.defer_write_after = next_mixer_only && !other_reason;
            if (cur.defer_write_after) v.steps[i + 1].fold_pending_write = true;
        }
    }
    std::fill(seen.begin(), seen.end(), false);
    for (size_t j = visits.size(); j-- > 0;) {
        visits[j].owner_last = !seen[(size_t) visits[j].owner];
        seen[(size_t) visits[j].owner] = true;
    }
    return visits;
}

void loop_workspace_entry(const float* anchor, const float* m_prev, float* R_out, int pass_idx, int n_tok,
                          void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    if (!st.ready) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (g_own) {   // own mode: the gate blends m_prev toward the anchor, then the low-rank delta of the anchor is added (RMS-clamped).
        // The prompt read (prefill.cpp, layer-major, ~line 3828) calls this same entry with the same parameters: they change only between
        // requests (see loop_own_set), never inside a prompt read or a window.
        const int dim = (int) la.hc_dim;
        const int hc = (int) la.hc;
        const int n_embd = (int) la.n_embd;
        const int rank = la.entry_rank;
        if (st.own_params == nullptr || pass_idx < 0 || pass_idx >= la.extra_passes()) return;
        const float* p = st.own_params + (size_t) pass_idx * (size_t) own_pass_stride(la);
        const int core_len = la.core_len();
        for (int t0 = 0; t0 < n_tok; t0 += la.own_chunk) {
            const int nt = std::min(la.own_chunk, n_tok - t0);
            const size_t off = (size_t) t0 * (size_t) dim;
            own_lr_delta(st, anchor + off, p + own_scalars(la), p + own_scalars(la) + (size_t) rank * (size_t) n_embd, nt, hc, n_embd, dim,
                         rank, cs);
            // the learner's measurement of this pass's entry (own_acc): m_prev against the anchor, read before the entry writes R_out
            if (st.own_acc != nullptr)
                loop_skip_measure(m_prev + off, anchor + off, (int64_t) nt * dim, nt,
                                  st.own_acc + loop_own_acc_entry(core_len, pass_idx), cs);
            // C2: this chunk's energy per entry direction, from the H that own_lr_delta just wrote (only with the entry learner's buffer)
            if (st.own_acc != nullptr && g_own_entry_rank > 0 && st.own_acc_n >= loop_own_acc_total(la.extra_passes(), core_len, g_own_entry_rank))
                own_rank_energy_kernel<<<(unsigned) rank, 256, 0, cs>>>(
                    st.own_h, (int64_t) nt * hc, rank,
                    st.own_acc + loop_own_acc_rank(la.extra_passes(), core_len, rank, pass_idx, 0));
            own_entry_kernel<<<dim3((unsigned) ((dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(anchor + off, m_prev + off,
                                                                                                  R_out + off, p, dim);
            // STRATA_LOOP_SKIP=measure (captured with the window only): this row's own delta against the entry's output, before the add
            if (st.own_row != nullptr && g_row_on && g_row0 + t0 + nt <= st.own_row_rows)
                loop_own_row_ratio(st.own_d, R_out + off, dim, nt,
                                   st.own_row + loop_own_row_index(0, st.own_row_passes, st.own_row_rows, pass_idx, g_row0 + t0), cs);
            own_lr_apply(st, R_out + off, nt, dim, cs);
        }
        return;
    }
    const int hc_dim = (int) la.hc_dim;
    const int n_embd = (int) la.n_embd;
    const int hc = (int) la.hc;
    const int rank = la.entry_rank;
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* a_ptr = anchor + (size_t) t0 * (size_t) hc_dim;
        const float* s_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
        float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;

        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            s_ptr, st.we.norm_s_w, st.d_ws_ns, nullptr, n_embd, hc, kRmsEps);
        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            a_ptr, st.we.norm_a_w, st.d_ws_na, st.d_ws_rms, n_embd, hc, kRmsEps);
        if (use_blas) {
            // entry_a is [rank, 2*hc_dim] row-major; split into A_left and A_right with lda = 2*hc_dim
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, st.we.entry_a, 2 * hc_dim,
                        st.d_ws_ns, hc_dim, &zero, st.d_lora_tmp, rank);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, st.we.entry_a + hc_dim, 2 * hc_dim,
                        st.d_ws_na, hc_dim, &one, st.d_lora_tmp, rank);
            // Reuse st.d_ws_na as delta [nt, hc_dim] = tmp @ entry_b^T
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, hc_dim, nt, rank, &one, st.we.entry_b, rank, st.d_lora_tmp,
                        rank, &zero, st.d_ws_na, hc_dim);
            workspace_combine_delta_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                a_ptr, st.d_ws_ns, st.d_ws_rms, st.d_ws_na, st.we.gs_eff[(size_t) pass_idx],
                st.we.gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc, hc_dim);
        } else {
            workspace_proj_a_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                st.d_ws_ns, st.d_ws_na, st.we.entry_a, st.d_lora_tmp, hc_dim, rank);
            workspace_combine_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                a_ptr, st.d_ws_ns, st.d_ws_rms, st.d_lora_tmp, st.we.entry_b, st.we.gs_eff[(size_t) pass_idx],
                st.we.gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc, hc_dim, rank);
        }
    }
}

// The residual write of `n_tok` rows on the stream (E13), in chunks like the mixer's own launches.
static void launch_gr_write(const float* x_pre, const float* bo, const float* inj, float* R_out, int n_tok, int hc,
                            int n_embd, cudaStream_t cs) {
    const int hc_dim = hc * n_embd;
    const float scale = 1.0f / (float) hc;
    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        loop_gr_write_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
            x_pre + (size_t) t0 * (size_t) hc_dim, bo + (size_t) t0 * (size_t) n_embd,
            inj + (size_t) t0 * (size_t) hc, R_out + (size_t) t0 * (size_t) hc_dim, hc_dim, n_embd, hc, scale);
    }
}

void loop_cross_pass_mixer(const float* x, const float* m_prev, float* R_out, int pass_idx, int core_step, int n_tok,
                           void* stream) {
    const LoopAdapter& la = g_pub;
    loop_cross_pass_mixer_fused(x, nullptr, nullptr, (int) la.hc, (int) la.n_embd, m_prev, R_out, pass_idx, core_step,
                                n_tok, stream);
}

void loop_cross_pass_mixer_fused(const float* x_pre, const float* bo, const float* inj, int hc, int n_embd,
                                 const float* m_prev, float* R_out, int pass_idx, int core_step, int n_tok,
                                 void* stream) {
    const LoopAdapter& la = g_pub;
    if (n_tok <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    // the fold's write lands even when the mixer is off: it is the residual the next visit reads (never dropped)
    const bool mixer_on = la.loaded() && current_store().ready;
    if (!mixer_on) {
        if (bo) launch_gr_write(x_pre, bo, inj, R_out, n_tok, hc, n_embd, cs);
        return;
    }
    LoopAdapterStore& st = current_store();
    if (g_own) {   // own mode, the trained shape: every core step runs R = x + sigmoid(graw + off) * U silu(D norm(m_prev - x)) (own_shared_size)
        // Shared with the prompt read (prefill.cpp): the parameters change only between requests (see loop_own_set), never inside a window.
        const int dim = (int) la.hc_dim;
        const int hc = (int) la.hc;
        const int n_embd = (int) la.n_embd;
        const int rank = la.entry_rank;
        const int core_len = la.core_len();
        // own mode's delta reads all of x before the mix, so a fold is written into R_out first (same values)
        const float* x = x_pre;
        if (bo) {
            launch_gr_write(x_pre, bo, inj, R_out, n_tok, hc, n_embd, cs);
            x = R_out;
        }
        if (st.own_params == nullptr || pass_idx < 0 || pass_idx >= la.extra_passes() || core_step < 0 || core_step >= core_len)
            return;
        const int64_t ps = own_pass_stride(la), ms = own_mix_stride(la), sh = (int64_t) la.extra_passes() * ps;
        const float* gate_off = st.own_params + (size_t) pass_idx * (size_t) ps + 1 + (size_t) core_step;   // the learner's offset (device)
        const float* norm = st.own_params + sh + (size_t) core_step * (size_t) ms;
        const float* graw = norm + dim;
        const float* D = graw + dim;                            // [rank, dim]
        const float* U = D + (size_t) rank * (size_t) dim;      // [dim, rank]
        const int bnd = core_step == 0 ? 0 : (core_step == core_len - 1 ? 1 : -1);   // the boundary steps' row measurement (kinds 1, 2)
        for (int t0 = 0; t0 < n_tok; t0 += la.own_chunk) {
            const int nt = std::min(la.own_chunk, n_tok - t0);
            const size_t off = (size_t) t0 * (size_t) dim;
            own_mix_norm_kernel<<<(unsigned) nt, 256, 0, cs>>>(x + off, m_prev + off, norm, st.own_ns, dim, kRmsEps);
            lora_proj_a_f32_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(st.own_ns, dim, D, st.own_tmp, dim, rank);
            own_silu_kernel<<<(unsigned) ((nt * rank + 255) / 256), 256, 0, cs>>>(st.own_tmp, nt * rank);
            cudaMemsetAsync(st.own_na, 0, (size_t) nt * (size_t) dim * sizeof(float), cs);
            lora_proj_b_add_kernel<<<dim3((unsigned) ((dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(st.own_tmp, U, st.own_na, dim, dim,
                                                                                                        rank);
            // the learner's measurement of this step (own_acc): the delta against the input, before the mix writes R_out
            if (st.own_acc != nullptr)
                own_mix_meas_kernel<<<(unsigned) nt, 256, 0, cs>>>(st.own_na, x + off, dim,
                                                                   st.own_acc + loop_own_acc_mix(core_len, pass_idx, core_step));
            own_mix_out_kernel<<<dim3((unsigned) ((dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(x + off, st.own_na, graw, gate_off,
                                                                                                    R_out + off, dim);
            // STRATA_LOOP_SKIP=measure (captured with the window only): the boundary steps' delta against R_out, after the mix
            if (bnd >= 0 && st.own_row != nullptr && g_row_on && g_row0 + t0 + nt <= st.own_row_rows)
                loop_own_row_ratio(st.own_na, R_out + off, dim, nt,
                                   st.own_row + loop_own_row_index(1 + bnd, st.own_row_passes, st.own_row_rows, pass_idx, g_row0 + t0), cs);
        }
        return;
    }
    const auto& mx = st.mixers[(size_t) core_step];
    const int hc_dim = hc * n_embd;   // = la.hc_dim (cfg.hc_dim = n_embd * hc at load)
    const int rank = la.mixer_rank;
    const float scale = 1.0f / (float) hc;   // the fold's 1/hc (gr_write's scale), unused without a fold
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* x_ptr = x_pre + (size_t) t0 * (size_t) hc_dim;
        const float* mp_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
        float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;
        // the fold's operands for these rows (nullptr: no fold, and the combine reads x_ptr as is)
        const float* bo_ptr = bo ? bo + (size_t) t0 * (size_t) n_embd : nullptr;
        const float* inj_ptr = bo ? inj + (size_t) t0 * (size_t) hc : nullptr;

        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            mp_ptr, mx.norm_w, st.d_ws_ns, nullptr, n_embd, hc, kRmsEps);
        if (use_blas) {
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, mx.mix_a, hc_dim, st.d_ws_ns,
                        hc_dim, &zero, st.d_lora_tmp, rank);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, hc_dim, nt, rank, &one, mx.mix_b, rank, st.d_lora_tmp, rank,
                        &zero, st.d_ws_na, hc_dim);
            mixer_combine_delta_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                x_ptr, st.d_ws_na, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr, hc_dim, bo_ptr,
                inj_ptr, n_embd, hc, scale);
        } else {
            lora_proj_a_f32_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                st.d_ws_ns, hc_dim, mx.mix_a, st.d_lora_tmp, hc_dim, rank);
            mixer_combine_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                x_ptr, st.d_lora_tmp, mx.mix_b, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr,
                hc_dim, rank, bo_ptr, inj_ptr, n_embd, hc, scale);
        }
    }
}

// The shared apply of one pair on f32 rows: y += (x A^T) B_eff^T for n_tok rows (chunks of kChunkTok), on `stream`.
// `tmp` holds [kChunkTok, rank] floats, `blas` is a cuBLAS handle or null (the custom kernels then).  The loop adapter's
// lookup (loop_lora_add) and the user adapters (proj_lora.cu) both call this, so they run the same launches.
void lora_apply_f32(const LoopLoraPair& lp, const float* x, int x_ld, float* y, int y_ld, int n_tok, void* stream,
                    float* tmp, void* blas) {
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cublasHandle_t bh = static_cast<cublasHandle_t>(blas);
    // Note: shared_expert in verify decode runs on a side stream (n_tok <= 8); prefill is single-stream.
    const bool use_blas = (n_tok >= kCublasMinTok && bh != nullptr);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(bh, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* xp = x + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (use_blas) {
            cublasSgemm(bh, CUBLAS_OP_T, CUBLAS_OP_N, lp.rank, nt, lp.in_dim, &one, lp.a, lp.in_dim, xp, x_ld,
                        &zero, tmp, lp.rank);
            cublasSgemm(bh, CUBLAS_OP_T, CUBLAS_OP_N, lp.out_dim, nt, lp.rank, &one, lp.b_eff, lp.rank, tmp,
                        lp.rank, &one, yp, y_ld);
        } else {
            lora_proj_a_f32_kernel<<<dim3((unsigned) lp.rank, (unsigned) nt), 256, 0, cs>>>(xp, x_ld, lp.a, tmp,
                                                                                            lp.in_dim, lp.rank);
            lora_proj_b_add_kernel<<<dim3((unsigned) ((lp.out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp.b_eff, yp, y_ld, lp.out_dim, lp.rank);
        }
    }
}

// The same on FP16 activations `x_f16`.  `f16_tmp` ([kChunkTok, f16_max_in] floats) stages the cuBLAS path; a pair wider
// than f16_max_in, or a null f16_tmp, takes the custom kernels.
void lora_apply_f16(const LoopLoraPair& lp, const uint16_t* x_f16, int x_ld, float* y, int y_ld, int n_tok, void* stream,
                    float* tmp, void* blas, float* f16_tmp, int f16_max_in) {
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cublasHandle_t bh = static_cast<cublasHandle_t>(blas);
    const bool use_blas = (n_tok >= kCublasMinTok && bh != nullptr && f16_tmp != nullptr && lp.in_dim <= f16_max_in);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(bh, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const uint16_t* xp = x_f16 + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (use_blas) {
            const size_t total = (size_t) nt * (size_t) lp.in_dim;
            f16_to_f32_rows_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, cs>>>(xp, x_ld, f16_tmp, lp.in_dim, nt);
            cublasSgemm(bh, CUBLAS_OP_T, CUBLAS_OP_N, lp.rank, nt, lp.in_dim, &one, lp.a, lp.in_dim, f16_tmp, lp.in_dim,
                        &zero, tmp, lp.rank);
            cublasSgemm(bh, CUBLAS_OP_T, CUBLAS_OP_N, lp.out_dim, nt, lp.rank, &one, lp.b_eff, lp.rank, tmp, lp.rank,
                        &one, yp, y_ld);
        } else {
            lora_proj_a_f16_kernel<<<dim3((unsigned) lp.rank, (unsigned) nt), 256, 0, cs>>>(xp, x_ld, lp.a, tmp,
                                                                                            lp.in_dim, lp.rank);
            lora_proj_b_add_kernel<<<dim3((unsigned) ((lp.out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp.b_eff, yp, y_ld, lp.out_dim, lp.rank);
        }
    }
}

void loop_lora_add(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target,
                   int n_tok, void* stream) {
    const LoopLoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    const bool is_sh =
        (target == LoopTarget::kShGate || target == LoopTarget::kShUp || target == LoopTarget::kShDown);
    float* tmp = is_sh ? st.d_sh_lora_tmp : st.d_lora_tmp;
    lora_apply_f32(*lp, x, x_ld, y, y_ld, n_tok, stream, tmp, st.blas);
}

void loop_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int pass, int64_t layer,
                       LoopTarget target, int n_tok, void* stream) {
    const LoopLoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    const bool is_sh =
        (target == LoopTarget::kShGate || target == LoopTarget::kShUp || target == LoopTarget::kShDown);
    float* tmp = is_sh ? st.d_sh_lora_tmp : st.d_lora_tmp;
    lora_apply_f16(*lp, x_f16, x_ld, y, y_ld, n_tok, stream, tmp, st.blas, st.d_f16_tmp, st.max_f16_in_dim);
}

void loop_gdn_ab_epilogue(const float* alpha, const float* beta, const float* dt, const float* ssm_a,
                          float* gate_out, float* beta_out, int hv, int n_tok, void* stream) {
    if (n_tok <= 0 || hv <= 0) return;
    const int n = n_tok * hv;
    gdn_ab_epilogue_kernel<<<(unsigned) ((n + 127) / 128), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        alpha, beta, dt, ssm_a, gate_out, beta_out, hv, n_tok);
}

void loop_cd_hidden(const float* m_cur, const float* m_ref, float* R_out, float omega, int n_tok, void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || omega == 0.0f || n_tok <= 0) return;
    loop_cd_hidden_kernel<<<dim3((unsigned) la.hc, (unsigned) n_tok), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        m_cur, m_ref, R_out, omega, (int) la.n_embd, (int) la.hc);
}

// Loop type 8 (STRATA_LOOP_P2_NEW=none) for a prompt chunk: one thread per row, the same rule as the decode warp (loop_pin_row).  Every row
// is independent (its own ten picks, its own logits), so there is no reduction and no block-size assumption: any launch shape is correct.
namespace {
__global__ void loop_pin_picks_kernel(const float* __restrict__ logits, int64_t ne, int32_t* __restrict__ ids, float* __restrict__ weights,
                                      const int32_t* __restrict__ orig, int64_t T, int k) {
    const int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    loop_pin_row(logits + t * ne, orig + t * k, ids + t * k, weights + t * k, k);
}
}  // namespace

void loop_pin_picks(const float* logits, int64_t ne, int32_t* ids, float* weights, const int32_t* orig, int64_t T, int k, void* stream) {
    if (T <= 0) return;
    loop_pin_picks_kernel<<<(unsigned) ((T + 127) / 128), 128, 0, static_cast<cudaStream_t>(stream)>>>(logits, ne, ids, weights, orig, T, k);
}

}  // namespace strata::kernels
