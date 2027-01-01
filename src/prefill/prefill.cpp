// src/prefill/prefill.cpp - see include/strata/prefill/prefill.hpp.
#include "strata/core/engine_scope.hpp"
#include "strata/kernels/fused_gr.hpp"
#if defined(STRATA_HAVE_DFLASH2)
#include "strata/kernels/dflash2.hpp"   // df2_tap_rows: the DFlash2 prompt taps (set_prompt_taps)
#endif
#include "strata/prefill/prefill.hpp"
#include "strata/core/verify.hpp"   // loop_visit_policy (E10): the pick policy of a visit, the table the decode path reads too
#include "strata/kernels/native_router.hpp"   // kStandinWmaxDefault: the stand-ins' weight limit, the same default as decode's
#include "strata/core/loop_own_learn.hpp"   // skip_verdict, held_index, kZ90 (the pass choice of the prompt read: its own learner over the same rules)
#include "strata/prefill/mmq_ids_margin.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/dma_batch.hpp"   // h2d_split (the expert copies)
#include <atomic>
#if defined(__cpp_lib_atomic_wait)
#define STRATA_ATOMIC_WAIT 1   // #1488: std::atomic::wait / notify_all are a GCC 11 library feature; GCC 10 spins instead
#endif
#include "mmq_resident_sort.hpp"
#include "wmma_gemm.h"
#include "strata/core/mtp.hpp"
#include "strata/core/pinned_ring.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/on_device.hpp"
#include "strata/platform/aux_cpus.hpp"

#include "strata/core/layout.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/core/latent_share.hpp"   // latent-experts branch: a latent pack's D / U / labels
#include "strata/kernels/latent.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/loop_adapter.hpp"
#include "strata/kernels/proj_lora.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/qdh/row.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <map>
#include <string>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <sstream>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#ifndef STRATA_PREFILL_MMQ
// A build without the llama.cpp sources (no STRATA_NATIVE_EXPERTS): no MMQ, the FP16 expert path everywhere.
namespace strata::prefill::mmq {
bool built() { return false; }
bool supported(int) { return false; }
bool fits(int, int64_t) { return false; }
size_t matrix_bytes(int, int64_t, int64_t) { return 0; }
size_t q8_bytes(int64_t, int64_t) { return 0; }
void quantize(const float*, const int32_t*, void*, int, int64_t, int64_t, int64_t, void*, float*) {}
bool fp4_activations(int) { return false; }
void quantize_scatter(const float*, const int32_t*, const int32_t*, void*, int, int64_t, int64_t, int64_t, int, void*) {}
Context::Context() {}
Context::~Context() {}
void Context::run(const Product&, void*) {}
void gather_native(const void*, const void*, size_t, const void*, size_t, void*, void*, void*, const void*, void*, size_t) {}
bool gather_native_group(const GatherGroup&, size_t, size_t, size_t, size_t, void*, size_t, void*, size_t, void*, size_t,
                         void*, size_t) { return false; }
void gather_strata_q2(const uint8_t*, void*, void*, void*, int64_t, int64_t) {}
void swiglu(const float*, float*, int64_t, int64_t, bool, void*) {}
void swiglu_scaled(const float*, float*, int64_t, int64_t, const int32_t*, int, const float*, int64_t, void*) {}
void down_row_scales(float*, const int32_t*, int, const float*, int64_t, void*) {}
void iota(int32_t*, int64_t, void*) {}
bool tab_built() { return false; }
bool tab_fits(int, int64_t) { return false; }
size_t overread_bytes(int, int64_t) { return 0; }
bool whole_tiles(int, int64_t, int) { return false; }
int direct_mode() { return 0; }
size_t direct_slot_guard() { return 0; }
void prep_group(const GuardTab&, size_t, void*, void*, size_t, void*) {}
}  // namespace strata::prefill::mmq
#endif
#ifndef STRATA_PREFILL_FUSED
// #136: the fused int8 experts are CUDA-only (HIP and builds without MMQ keep the MMQ / FP16 paths)
namespace strata::prefill::fused {
bool built() { return false; }
bool available() { return false; }
bool enabled() { return false; }
bool requested() { return false; }
size_t act_bytes(int64_t, int64_t) { return 0; }
size_t group_bytes(int64_t, int) { return 0; }
void quantize_act(const float*, int64_t, int64_t, void*, void*) {}
void group(const int32_t*, int64_t, int, int, void*, int32_t*, int32_t*, void*) {}
void experts(const Batch&, int, int64_t, const void*, const void*, const int32_t*, void*, float*, void*) {}
bool native_supported(int, int) { return false; }
bool native_set_shape(int64_t, int64_t) { return true; }   // no native kernels in this build: nothing to refuse
bool native_q4_shape() { return false; }
void quantize_act_native(const float*, int64_t, int64_t, void*, void*) {}
void experts_native(const Batch&, const NativeGeom&, int, int64_t, const void*, const void*, const int32_t*, void*,
                    float*, void*) {}
}  // namespace strata::prefill::fused
#endif

#if defined(STRATA_GPU_METAL)
// The Metal backend reads a prompt through its decode window (metal/src/engine/window.cpp): init keeps the chunk, run
// hands over, draft_kv declines (the MTP hook reads the window's rows itself).
namespace strata::metal_engine {
bool window_ensure(const strata::core::ModelGeometry& g, strata::core::SessionState& ss, int64_t max_cells, std::string& err);
bool prompt_run(const int64_t* tokens, int64_t n, int64_t pos0, const float* const* embd_rows,
                const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_chunk, std::string& err);
}  // namespace strata::metal_engine
#endif

namespace strata::prefill {
namespace {

using Clock = std::chrono::steady_clock;
constexpr float EPS = 1e-6f;
// The model's widths, read from the active geometry (the Qwen3.8 values are the kernels' compiled shape; Qwen4-35B-A3B
// differs in most of them).  There are no file-scope model constants: a function that sizes a buffer by one takes a
// Dims (dims_of(g)) or the geometry.  Fixed kernel tile sizes and pads (MMQ_GROUP, XN_PAD, ZV_PAD) stay constants.
struct Dims {
    int64_t N, HC, D, LR, K, NE;     // residual width, hyper-connection count, HC*N, its low rank, top-k, experts
    int64_t CONV, ZV, HV;            // GDN: conv channels, value width (z), value heads
    int64_t FF, FF_SHEXP;            // expert FFN width, shared expert FFN width
    int64_t KV, QFULL, QW;           // QSA: K (and V) row width, gated query width, attention output width
    int64_t IDXQ, IDXK;              // indexer: query width, key width
};
inline Dims dims_of(const core::ModelGeometry& g) {
    Dims d;
    d.N = g.n_embd; d.HC = g.hc; d.D = g.hc_dim(); d.LR = g.hc_lr; d.K = g.n_expert_used; d.NE = g.n_expert;
    d.CONV = g.ssm_conv_channels; d.ZV = g.ssm_value_dim; d.HV = g.ssm_v_heads;
    d.FF = g.n_ff; d.FF_SHEXP = g.n_ff_shexp;
    d.KV = g.n_head_kv * g.head_dim; d.QFULL = 2 * g.n_head * g.head_dim; d.QW = g.n_head * g.head_dim;
    d.IDXQ = g.idx_q_heads * g.idx_key_dim; d.IDXK = g.idx_key_dim;
    return d;
}
static core::ModelGeometry g_lm_geometry = core::kCompiledGeometry;
// plan v0.3 P6: staging holds the largest blob of the pack (a native pack's blobs differ per layer)
inline int64_t MAXBLOB() { return (int64_t) strata::kernels::cpu::expert_layout().max_blob; }
constexpr int STAGE = 8;           // host->device expert staging ring (chunks below stream_all_min())
// The staged walk's ring when its MMQ groups take the staged experts too: two groups, so a slot is refilled only after
// the group that read it was gathered (the walk stages at most STAGE_GRP - MMQ_GROUP - 1 entries ahead)
constexpr int STAGE_GRP = 32;
constexpr int kSplitHelpRing = 48;  // layer split help: the helper stage's ring slots it streams through (at most)
// STRATA_PREFILL_STREAM_AHEAD=0 keeps the previous routed-only upload schedule (A/B).
inline bool stream_ahead_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PREFILL_STREAM_AHEAD");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}
// Step 3: from this chunk size on, every non-resident expert of every layer streams in a fixed order through a
// ring_slots()-slot ring (nearly all 512 are routed at such a chunk), so the copy engine keeps working through the
// attention halves instead of waiting for each layer's routing.
// #828: STRATA_TEST_PAGEABLE=1 makes every pinned host allocation with a pageable fallback in Prefill::init fail, so the
// fallbacks (what an LXC container's memlock limit forces) run on a PC that can pin - for ASan / MALLOC_CHECK_=3 runs.
inline bool force_pageable() {
    static const bool v = [] { const char* e = std::getenv("STRATA_TEST_PAGEABLE"); return e != nullptr && e[0] == '1'; }();
    return v;
}
// #1057: the Stager threads wait by sleeping (atomic wait, blocking-sync events) instead of a yield spin.  On Linux the
// spinners starved a pinned host thread (DGX Spark IQ3_S 8K prompt 91 -> 1,222 tok/s with sleeping waits); on Windows
// the 5070 read an 8K Q2_0 prompt 1.2% slower with them (1,469.5 -> 1,452 tok/s, 10 pairs), so they stay spinning
// there.  Same output either way.  STRATA_STAGER_SLEEP=1/0 forces either.
inline bool stager_sleep() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_STAGER_SLEEP");
        if (e != nullptr && e[0] != '\0') return e[0] != '0';
#if defined(_WIN32)
        return false;
#else
        return true;
#endif
    }();
    return v;
}
constexpr int RING_MAX = 1024;          // the arrays; the ring itself is ring_slots(), at most ring_cap()
// The chunk size from which every expert streams: 1024 since 0.1.30 (was 2048).  Measured on the 5070, Q2_0 / IQ2_XS,
// fixed cache: 1,500-token prompts 621 -> 785 / 612 -> 735 tok/s, 2,000 727 -> 934 / 712 -> 892, 4,000 (its last
// chunk) 779 -> 912 / 766 -> 844, the same output.  Below ~1,000 tokens the output changed on Q2_0 (a smaller chunk
// takes other kernels), so 1024 is the floor.  STRATA_PREFILL_STREAM_MIN overrides (A/B).  With the CPU share armed
// (Prefill::arm_cpu_share) it is the share's own limit instead: the share applies to staged chunks only.
constexpr int64_t kStreamAllMinDefault = 1024;   // the default above (and the CPU share's default limit)
int64_t g_stream_min_share = 0;
inline int64_t stream_all_min() {
    // default 1000000: one routed-only prompt path for every chunk size (SPEC 19.9); STRATA_PREFILL_STREAM_MIN=-1 restores the ring from 1024-token chunks
    static const int64_t env = [] { const char* e = std::getenv("STRATA_PREFILL_STREAM_MIN"); return e ? (int64_t) std::atoll(e) : (int64_t) 1000000; }();
    if (env >= 0) return env;
    return g_stream_min_share > 0 ? g_stream_min_share : kStreamAllMinDefault;
}
// STRATA_PREFILL_CPU_SHARE (opt-in; set_cpu_pool): a chunk below stream_all_min() hands the decode CPU pool - idle
// while a prompt is read - the non-resident experts few of its tokens route to, instead of streaming them over PCIe.
// `auto`: the share measured, each layer's CPU time per expert and the GPU's per streamed expert (CUDA events around
// its expert work, read after the next layer's routing sync - the host reaches the combine long before the GPU does)
// as running means, and the next layers hand the CPU g / (c + g) of them, where both sides end together - so a small
// CPU takes a small share - and only while the layers that share are measured cheaper than the ones that do not (the
// gate at cpu_maybe).  x: a fixed x.  Unset or 0: every expert on the GPU (the default).  RTX 5090 + 9950X3D,
// 600-token prompts: UD-Q4_K_XL 1,528-1,548 -> 1,296-1,369 ms (share 0.65), Q2_0 472-491 -> 445-448, IQ2_XS 507 -> 490
// (250 tokens 402 -> 368); IQ2_XS on 2 AVX2 workers 512 -> 487 (share 0.49).
// 0.1.41: ON BY DEFAULT where it was measured (CUDA builds, one GPU, no batch slots): STRATA_PREFILL_CPU_SHARE unset
// behaves as `auto` with STRATA_PREFILL_CPU_SHARE_MAX=1024 (chunks below 1024 tokens: -20..-35% at 512 and 1000 tokens
// on an RTX 3060, a Tesla P100 and an RTX 5070, 8/8 pairs each; mean KL against the share off about 0.004).
// STRATA_PREFILL_CPU_SHARE=0 turns it off: the output is then the 0.1.40.3 bytes.  g_share_default is set by
// Prefill::arm_cpu_share(.., true) from the paths that qualify; the layer split, batch slots and HIP stay off.
bool g_share_default = false;
inline double cpu_share_explicit() {   // -2: the variable is not set; -1: measured
    static const double v = [] {
        const char* e = std::getenv("STRATA_PREFILL_CPU_SHARE");
        if (e == nullptr) return -2.0;
        if (std::strcmp(e, "auto") == 0) return -1.0;
        return std::clamp(std::atof(e), 0.0, 1.0);
    }();
    return v;
}
inline double cpu_share_env() {   // -1: measured
    const double v = cpu_share_explicit();
    return v == -2.0 ? (g_share_default ? -1.0 : 0.0) : v;
}
inline bool cpu_share_on() { return cpu_share_env() != 0.0; }
// STRATA_PREFILL_CPU_SHARE_MAX (default 3072, at least 1024): with the share on, chunks below it are staged after their
// routing - so they can hand the CPU its share - instead of streaming every expert the cards do not hold.  The share pays
// on chunks up to ~3K tokens, where few tokens route to many of the streamed experts; 1024 keeps the old limit.
inline int64_t cpu_share_max() {
    static const int64_t v = [] {
        const char* e = std::getenv("STRATA_PREFILL_CPU_SHARE_MAX");
        return e ? std::max<int64_t>(kStreamAllMinDefault, (int64_t) std::atoll(e)) : (int64_t) 3072;
    }();
    static const bool explicit_max = std::getenv("STRATA_PREFILL_CPU_SHARE_MAX") != nullptr;
    if (g_share_default && cpu_share_explicit() == -2.0 && !explicit_max) return kStreamAllMinDefault;   // its measured range
    return v;
}
// On a layer split every stage may have the pool (set_cpu_pool), and the stages read different chunks at the same time:
// one stage at a time takes it for a chunk, the other reads its chunk with the GPU alone.
std::atomic<bool> g_cpu_pool_busy{false};
double g_pinned_share = 1.0;
// The streamed ring: 384 slots when (nearly) every streamed expert is DMA'd from pinned RAM - measured on Q2_0,
// 8192-token chunks: 96 slots 1153 tok/s, 384 1294 (the next layer's experts arrive during its attention half) -
// and 96 when a large share goes through host copies (IQ3_S on 64 GB, a third unpinned: 96 slots 1216, 256 1070 -
// the host copies are the limit and the bigger ring only takes cache slots).  STRATA_PREFILL_RING overrides.
//
// Those are slots on the pack they were measured on, and a slot is one WHOLE expert blob - a Q2_0 blob is
// 1,382,400 B, so 384 slots is 506 MiB.  On a pack with bigger blobs the same slot count is a different amount of
// memory: 1,912 MiB on Q8_0 (5,222,400 B), which is more than half of an 8 GB card's expert cache and what held
// that card at a 1,024-token chunk when its own buffers would have fitted 6,144.  Measured on the 4-way rig, one
// env var and nothing else: chunk 1,024 -> 6,144, prefill 87 -> 402 tok/s.  So the budget is kept in BYTES and the
// slot count is derived from the pack (`ring_budget_slots`); Q2_0 still resolves to exactly 1024 (fused) and 384,
// so the pack all of this was tuned on does not move.
int g_ring_override = 0;   // #340: set by a layer split (Prefill::set_ring_override); 0 = the rule below
// #583 (0.1.39b): the auto chunk scan's byte-budget ring (Prefill::set_ring_budget), for requests whose chunk is above
// g_ring_small_max - the chunk 0.1.39's rule would have picked.  A prompt that fits that chunk keeps 0.1.39's ring:
// on one chunk the smaller ring only slowed it (RTX 5070, 4K prompts: Coder -15%, IQ3_S -5%, IQ3_XXS -2%).
int g_ring_budget = 0;
int64_t g_ring_small_max = 0;
// #136: the fused experts (STRATA_PF_FUSED=1) launch on a batch of a layer's streamed experts at once, so the ring
// should hold a whole layer's (~460 of 512 on Q2_0): with 384 slots a layer's last batch waits for slots its own
// first batch frees.  Measured on the 5070, Q2_0, the 4K / 32K code-agent prompts (one run each): fused at 384 slots
// +5% / +3% over MMQ, at 512 +19-22% / +11-12% (MMQ itself at 512: -2% / -1%).  P3: with the fused path's smaller
// buffers (moe_bufs) 1024 slots - two layers' experts - fit too; 2 pairs each, prompt tok/s at 512 / 1024 slots: 4K
// 1,512 / 1,605, 32K 2,485 / 2,660 (both chunk 8192), 128K with KV streaming 2,346 / 2,392 (the chunk falls from
// 8192 to 6144, but more experts stay resident).  A native pack likewise when the native kernels (moe_fused_iq.hpp)
// take any of its layers: IQ2_XS, 4K / 32K, their first version at 384 slots -3% / -6% against MMQ, at 512 +8% / 0%.
inline bool fused_ring() {
    if (core::peer_portable()) return false;   // multi-GPU: --peer-device keeps the MMQ path and its buffer sizes
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    // the Q2_0 pack: fused::enabled().  A native pack: native_supported() alone - it implies enabled() wherever the Q2_0
    // kernels exist, and on gfx12 (the native kernels only) enabled() is false while the native layers do run fused.
    if (!lay.native) return fused::enabled();
    // EVERY layer: fused_layout() shrinks the MoE buffers to the fused path's needs, so a layer the native kernels do
    // not cover (Unsloth UD-IQ4_XS's Q8_0 down projections) would run MMQ in them at the full chunk and overflow them
    // (garbage, an illegal memory access or a hung prompt on gfx1151).  A pack with such a layer keeps MMQ's buffers;
    // its covered layers still take the fused kernels.
    static const bool all = [&lay] {
        for (const auto& f : lay.fmt)
            if (!fused::native_supported(f.gu_type, f.d_type)) return false;
        return !lay.fmt.empty();
    }();
    return all;
}
// the largest ring: 512 slots; 1024 with the Q2_0 pack's fused experts (P3's smaller buffers, measured there) - the
// native packs' fused layers were measured at 512
inline int ring_cap() { return fused_ring() && !strata::kernels::cpu::expert_layout().native ? RING_MAX : 512; }
// The ring's budget in bytes: the measured slot counts above, at the blob size they were measured with.  It is
// bytes and not slots because a slot is one whole blob and the blob is the pack's - see the note above.
inline constexpr uint64_t Q2_0_BLOB = 1382400ull;   // the blob of the pack the ring was tuned on
inline uint64_t ring_bytes() {
    const uint64_t slots = fused_ring() ? 1024ull : 384ull;   // #136: a fused ring holds two layers' experts
    return (g_pinned_share >= 0.9 ? slots : slots / 4) * Q2_0_BLOB;
}
// ...and what that buys on THIS pack, never past ring_cap(): the slot count `init` lays out, and what the auto
// chunk scan treats as a full ring.  A pack whose blobs are larger than Q2_0's gets fewer slots for the same
// bytes, which is the point - the ring competes with the expert cache for the same VRAM.
// 0.1.39b: on by default (#583); STRATA_RING_BYTES=0 restores 0.1.39's ring, loan and auto chunk list.  It moves the
// prompt path's loan on a native pack (fewer ring slots, the rest kept as cache slots, a larger auto chunk), so a long
// prompt's experts are read through a different mix of resident and streamed groups and its bits differ from 0.1.39's
// (RTX 5070, IQ3_XXS, 32K prompt: +14% to +26%; teacher-forced against the FP16 prompt path in the same band).
// #1454: `bo` shares `emb`'s storage (carve), which frees T * N floats per chunk.  The planner keeps counting them by
// default, so the auto chunk and the borrowed cache slots (and with them the prompt path's bits) are exactly 0.1.40.3's;
// STRATA_EMB_REUSE_ACCOUNT=1 lets it use the saved bytes: a larger chunk or more borrowed slots where VRAM is the limit
// (RTX 3060, IQ3_XXS: chunk 6400 -> 6656, prompt +3.9%), with other rounding in the prompt path.
inline bool emb_reuse_account() {
    static const bool on = [] { const char* v = std::getenv("STRATA_EMB_REUSE_ACCOUNT"); return v != nullptr && v[0] == '1'; }();
    return on;
}
inline bool ring_bytes_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_RING_BYTES"); return v == nullptr || v[0] != '0'; }();
    return on;
}
inline int ring_budget_slots() {
    const int64_t per = MAXBLOB();
    const int64_t n = per > 0 ? (int64_t) (ring_bytes() / (uint64_t) per) : 0;
    const int cap = ring_cap();
    return (int) (n <= 0 ? 0 : (n > cap ? cap : n));
}
inline int ring_slots(size_t T) {
    const char* v = std::getenv("STRATA_PREFILL_RING");
#if defined(STRATA_USE_HIP)
    // S6: with the opt-in RDNA4 matrix-core attention (STRATA_HIP_WMMA=1) a 96-slot ring: measured with it, 9070 XT
    // 4K prompts 718 -> 1,211 tok/s (16K 1,949 -> 2,032), R9700 4K 2,426 -> 2,483 (16K the same)
    static const bool wmma = [] {
        const char* e = std::getenv("STRATA_HIP_WMMA");
        return e != nullptr && e[0] == '1';
    }();
    if (!v && g_ring_override <= 0 && wmma) return (int64_t) T >= stream_all_min() ? 96 : STAGE;
#endif
    // the byte budget as this pack's slots: 1024 fused / 384 not on Q2_0, fewer on a pack with bigger blobs.  The
    // unpinned arm stays a slot count (96): it was measured where the host copies are the limit, and there the ring
    // is not what is competing for VRAM.
    // 0.1.39's ring (1024 fused / 384 pinned, 96 when a large share goes through host copies), and the #583 byte
    // budget the auto scan chose for chunks past the size 0.1.39's rule would have picked (set_ring_budget)
    const int pinned_ring = g_pinned_share >= 0.9 ? (fused_ring() ? 1024 : 384) : 96;
    const bool budget = ring_bytes_on() && g_ring_budget > 0 && (int64_t) T > g_ring_small_max;
    const int r = v ? std::atoi(v) : g_ring_override > 0 ? g_ring_override : budget ? g_ring_budget : pinned_ring;
    if (v && r == STAGE) return STAGE; // Explicit opt-in to routed-only staging, including large chunks.
    const int big = r < 16 ? 16 : r > ring_cap() ? ring_cap() : r;
    return (int64_t) T >= stream_all_min() ? big : STAGE;
}
// The staging buffers a layout holds: the ring, and at least STAGE_GRP for the staged walk's grouped gather.  Counted
// and taken through this one place, so the bytes the prompt path borrows cover every buffer it writes.
inline int stage_slots(size_t T) { return std::max(ring_slots(T), STAGE_GRP); }
constexpr int DQ = 2;              // dequantized-expert ring (FP16 gate/up + down)
// The BF16-weight projections (hyper-connection, SSM alpha/beta, indexer, router, shared gate, PLE key/value) take
// BF16 activations here and FP32 ones in decode. STRATA_PREFILL_BF16X2=1 adds each activation's BF16 remainder as a
// second GEMM (Y = W.hi + W.lo, ~16 mantissa bits): a router that picks its top 10 from the same x decode would.
// 2 = all but the hyper-connection's; 1 = the hyper-connection's too (its activations are 10240 wide and its up
// projection writes as much: slower); 0 (the default: opt-in, it changes the prompt path's numbers) = off.
// `f16_io`: the stage's FP16 prompt path (Prefill::init decides it once per stage, on the stage's own device): FP16
// activations carry 11 mantissa bits, so the BF16 low part does not apply there.
inline int bf16x2_mode(bool f16_io) {
    static const int v = [] {
        const char* e = std::getenv("STRATA_PREFILL_BF16X2");
        return e != nullptr ? std::atoi(e) : 0;
    }();
    return f16_io ? 0 : v;
}
inline bool bf16x2(bool f16_io) { return bf16x2_mode(f16_io) != 0; }
// STRATA_HANDOFF_PIPE=P (opt-in, 2..16; unset/0/1 = the one copy): a layer split hands a chunk's rows on in P row pieces.
// The stage records an event when its chunk's work is done and one after each piece's copy into the pinned hand-off
// buffer, waits on the host only for the first (what on_stage_chunk's checkpoint parts and the error check need), and
// starts the next stage at once: that stage's upload of piece i waits on piece i's event on the GPU, so its uploads
// overlap the remaining downloads (separate PCIe links; the 3090s here have no P2P) and the thread start is hidden
// behind them.  The same bytes land in the same rows before the next stage's first kernel: exact.  No device memory;
// the events and the existing two pinned buffers per stage only.
static constexpr int kHandPiecesMax = 16;
static int handoff_pipe_pieces() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_HANDOFF_PIPE");
        const int p = e ? std::atoi(e) : 0;
        return p >= 2 ? std::min(p, kHandPiecesMax) : 0;
    }();
    return v;
}
// rows [r0, r0 + nr) of piece i of a T-row chunk in P pieces (the same split on both sides of a hand-off)
static void handoff_piece(int64_t T, int P, int i, int64_t& r0, int64_t& nr) {
    const int64_t per = (T + P - 1) / P;
    r0 = std::min<int64_t>(T, (int64_t) i * per);
    nr = std::min<int64_t>(T, r0 + per) - r0;
}
// STRATA_HANDOFF_PIPE: the next stage's chunks run on one thread of the stage's own, started once and pinned once
// (std::async started a thread per chunk: ~1 ms from the hand-off to the next stage's first call, measured with nsys).
// The futures are the same (run_impl's result, or what it threw), so the chain's waits do not change.
// (STRATA_HANDOFF_PIPE_WORKER=0: a thread per chunk again, for an A/B of the two halves.)
static bool handoff_pipe_worker() {
    static const bool v = [] { const char* e = std::getenv("STRATA_HANDOFF_PIPE_WORKER"); return !e || std::atoi(e) != 0; }();
    return handoff_pipe_pieces() > 0 && v;
}
struct HandWorker {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::packaged_task<bool()>> jobs;
    bool stop = false;
    std::thread th;
    HandWorker() {
        th = strata::core::spawn_in_engine(strata::core::t_engine, [this] {
            strata::aux_cpus::pin_current_thread();
            for (;;) {
                std::packaged_task<bool()> job;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [this] { return stop || !jobs.empty(); });
                    if (jobs.empty()) return;   // stopped, and every job taken has run (no broken promise)
                    job = std::move(jobs.front());
                    jobs.pop_front();
                }
                job();
            }
        });
    }
    std::future<bool> submit(std::packaged_task<bool()> job) {
        std::future<bool> f = job.get_future();
        {
            std::lock_guard<std::mutex> lk(mu);
            jobs.push_back(std::move(job));
        }
        cv.notify_one();
        return f;
    }
    ~HandWorker() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_one();
        if (th.joinable()) th.join();
    }
};

// S23 (opt-in STRATA_HC_UPMIX=1): the hyper-connection read's up projection and gr_mix_r as one kernel (gr_upmix: gfx11,
// and CUDA sm_80+ on chunks of 33+ tokens - there, with CUDA 13.3 on an RTX 5090, cuBLAS's up GEMM sums K in the fused
// kernel's order and the read is the default pair's bits: gr_upmix_parity, STRATA_HC_UPMIX_CHECK);
// STRATA_HC_UPMIX_CHECK=N also runs the default pair on the first N reads and reports the difference of `mixed`
static int64_t pf_switch_min_t() {   // S23: STRATA_PF_SWITCH_MIN_T=N - the rounding-level prompt switches only on chunks of
    // N or more tokens (shorter prompts keep the default numerics, and their outputs; the switches pay on long ones)
    static const int64_t v = [] { const char* e = std::getenv("STRATA_PF_SWITCH_MIN_T"); return e ? (int64_t) std::atoll(e) : (int64_t) 0; }();
    return v;
}
inline bool hc_upmix() {
    // default ON since 13 Dec (=0 off): both models have a compiled instance (2560/320, 2048/256); answers exact, A/B neutral
    static const bool v = [] { const char* e = std::getenv("STRATA_HC_UPMIX"); return e == nullptr || e[0] != '0'; }();
    return v;
}
// CUDA: the fused read only on chunks of 33+ tokens - below that cuBLAS's up GEMM takes another kernel, rounding-level
// apart, so short chunks keep the default pair
inline int64_t hc_upmix_min_t() {
#if defined(__HIPCC__)
    return 0;
#else
    return 33;
#endif
}
inline bool bf16x2_hc(bool f16_io) { return bf16x2_mode(f16_io) == 1; }
// S23 (opt-in STRATA_CVEC_FUSE=1): a steered layer's FFN write + control vector + the next half's norm in one pass
// over R (gr_write_cvec_norm_rs; bitwise the gr_write + cvec_apply + gr_norm_rs it replaces)
// S23 (opt-in STRATA_PF_HCDOWN=1, on chunks of STRATA_PF_SWITCH_MIN_T+ tokens): the hyper-connection read's down and
// inject projections as one WMMA GEMM over xn16 (strata_pf_hcdown_bf16), xn16 written with token stride
// 10240 + 64.  Rounding-level (another k order than hipBLASLt): quality-gated.
inline bool pf_hcdown() {
    static const bool v = [] { const char* e = std::getenv("STRATA_PF_HCDOWN"); return e && e[0] == '1'; }();
    return v;
}
// STRATA_PF_QSA_FUSE_GATE=1 (default off; upstream's STRATA_QSA_FUSE_GATE): the QSA layers' output gate runs in the epilogue of
// the prompt attention (qsa_prompt_attn_batch_gated) instead of a separate gate_attn pass. The same bits; where that kernel runs.
inline bool pf_qsa_fuse_gate() {
    static const bool v = [] { const char* e = std::getenv("STRATA_PF_QSA_FUSE_GATE"); return e && e[0] == '1'; }();
    return v;
}
// STRATA_PF_QSA_FUSE_NR=1 (default off; upstream's STRATA_QSA_FUSE_NR): the QSA layers' K, query and indexer-query norm + rotary
// in one pass each (rms_rope_rows, the same bits as rms_rows + rope [+ split_q]).
inline bool pf_qsa_fuse_nr() {
    static const bool v = [] { const char* e = std::getenv("STRATA_PF_QSA_FUSE_NR"); return e && e[0] == '1'; }();
    return v;
}
// S24 (opt-in STRATA_PF_HC_FOLD=1): the hyper-connection read's inject projection is computed by the kernel that writes the
// normed rows it reads (gr_hc_tok_kernel with INJ), not by a GEMM over them: on a half whose norm runs on its own (the
// first half of each layer-major visit, or a half the previous write did not norm) by gr_norm_rs_tok; on a token-major
// half the write that norms it (gr_write_norm_rs_tok, into m.inj_nx, swapped in).  Rounding-level (another sum order).
// STRATA_ROUTER_TRACE_MIXPART=1 (measurement, with the prompt trace): the mixing half's share of each layer's MoE input is formed beside it
// (gr_mix_part).  Off: nothing is allocated, saved or launched.
inline bool mix_part_on() { return strata::core::router_trace_mixpart_on(); }
// STRATA_ROUTER_TRACE_ATTNW=M (measurement; docs/qdh-proposals/attnw_tap_notes.md): the window M, 0 when off (nothing allocated or launched)
inline int64_t attnw_window() { return strata::core::router_trace_attnw_window(); }
// Per Prefill::run: the layer-chunk attention windows recorded, and refused per reason
struct AttnwCount { int recorded = 0, refused = 0; int refused_by[2] = {0, 0}; };
inline AttnwCount& attnw_count() { static AttnwCount c; return c; }
static const char* const kAttnwReason[2] = {
    "the looped checkpoint alias shares the attention region with the residual checkpoints",
    "the KV format or the shape has no recomputation"};
// Per Prefill::run: the layer-chunk shares recorded, and refused per reason (the first refusal of each reason prints its layer)
struct MixPartCount { int recorded = 0, refused = 0; int refused_by[2] = {0, 0}; };
inline MixPartCount& mix_part_count() { static MixPartCount c; return c; }
static const char* const kMixPartReason[2] = {
    "the looped checkpoint alias keeps R_mprev in the gate buffer, and the fused up projection leaves that buffer unwritten",
    "STRATA_GR_UNFUSED keeps no row scales for the MoE read"};
// STRATA_ROUTER_TRACE_GRAD (measurement, the last layer): chunks recorded (gradl and gradf written) and refused, by reason (kGradReason)
struct GradCount { int recorded = 0, refused = 0; int refused_by[5] = {0, 0, 0, 0, 0}; };
inline GradCount& grad_count() { static GradCount c; return c; }
inline bool grad_on() { return strata::core::router_trace_grad_on(); }
static const char* const kGradReason[5] = {
    "STRATA_PREFILL_STANDIN or decode's stand-ins change the picks",
    "the looped core changes the router logits and the picks",
    "STRATA_DBG_ROUTE_OVERRIDE replaces the picks",
    "a multi-GPU expert peer leaves some expert rows on another device",
    "latent experts combine from their latent rows, not from Dm"};
inline bool pf_hc_fold() {
    static const bool v = [] { const char* e = std::getenv("STRATA_PF_HC_FOLD"); return e && e[0] == '1'; }();
    return v;
}
// S24 (opt-in STRATA_PF_FUSED_COMBINE=1): the half-1 MoE combine and the residual write (with the next norm) are one kernel
// (gr_write_norm_rs_tok with Dm): bo is never written.  Bit-exact with moe_combine + gr_write_norm_rs.
inline bool pf_fused_combine() {
    static const bool v = [] { const char* e = std::getenv("STRATA_PF_FUSED_COMBINE"); return e && e[0] == '1'; }();
    return v;
}
// QDH phase 2, M4 (prompt path; docs/qdh-proposals/engine_m1_notes.md): STRATA_QDH_ROW=<spec.json> adds one donor expert's
// corrected output to one host layer's MoE output: bo += g * (y - routed).  The spec is read once, on the first prompt that
// reaches an MoE block; unset, nothing below runs.  The row is refused (message, row off) where bo is not formed by the
// combine: the fused combine, a multi-GPU peer, the loop, latent experts.
struct QdhPromptState {
    bool opened = false, off = false;
    strata::qdh::QdhRow row;
    strata::qdh::PromptDump dump;   ///< STRATA_QDH_ROW_DUMP: the first rows of the hooked layer (off unless the variable is set)
};
inline QdhPromptState& qdh_prompt_state() {
    static QdhPromptState s;
    return s;
}
inline const char* qdh_spec_path() {
    static const char* const p = [] { const char* e = std::getenv("STRATA_QDH_ROW"); return e && e[0] ? e : nullptr; }();
    return p;
}
// bo[t] += g * (y[t] - routed[t]) for the T rows of this layer.  routed = the same combine of the same routed experts with a
// zero shared row (bo = routed + shared * sigmoid(sg), so the routed part is re-formed, not read back).  Host copies of the
// input, the routed part and bo; one synchronisation (the prompt path is not a captured window).
inline bool qdh_prompt_apply(strata::qdh::QdhRow& row, strata::qdh::PromptDump& dump, const float* mixed, float* bo, const float* Dm,
                             const int32_t* slot, const float* w, int64_t K, const float* row_sd, int64_t T, int64_t N, cudaStream_t cs,
                             std::string& err) {
    const size_t tn = (size_t) T * (size_t) N;
    float *routed = nullptr, *zero = nullptr;
    if (cudaMalloc(&routed, tn * sizeof(float)) != cudaSuccess || cudaMalloc(&zero, tn * sizeof(float)) != cudaSuccess) {
        cudaFree(routed);
        cudaFree(zero);
        err = "qdh row: no device memory for the routed part";
        return false;
    }
    cudaMemsetAsync(zero, 0, tn * sizeof(float), cs);
    moe_combine(Dm, slot, w, zero, zero, routed, T, cs, row_sd, K, N);
    std::vector<float> x(tn), r(tn), b(tn);
    cudaMemcpyAsync(x.data(), mixed, tn * sizeof(float), cudaMemcpyDeviceToHost, cs);
    cudaMemcpyAsync(r.data(), routed, tn * sizeof(float), cudaMemcpyDeviceToHost, cs);
    cudaMemcpyAsync(b.data(), bo, tn * sizeof(float), cudaMemcpyDeviceToHost, cs);
    cudaStreamSynchronize(cs);
    for (int64_t t = 0; t < T; ++t) {
        row.apply_corrected(x.data() + (size_t) t * N, r.data() + (size_t) t * N, b.data() + (size_t) t * N);
        if (dump.on() && !dump.full())   // the row's own y and picks (apply_corrected ran: the hook is not called with g = 0)
            dump.add(x.data() + (size_t) t * N, r.data() + (size_t) t * N, row.last_y(), row.last_picks(), row.last_weights());
    }
    if (dump.on()) {
        if (!dump.write(err)) return false;
    }
    cudaMemcpyAsync(bo, b.data(), tn * sizeof(float), cudaMemcpyHostToDevice, cs);
    cudaStreamSynchronize(cs);
    cudaFree(routed);
    cudaFree(zero);
    // the donor router's picks so far (a pick outside the candidate set is counted as missed, weight 0): printed with the dump only,
    // one line per prompt chunk otherwise would flood the log; the request's counters are on the decode line
    if (row.router_mode() && dump.on())
        std::fprintf(stderr, "strata qdh: prompt row (donor router): picks %llu, missed %llu so far\n", (unsigned long long) row.picks(),
                     (unsigned long long) row.missed());
    return true;
}
constexpr int64_t XN_PAD = 64;
// S (opt-in STRATA_HCD_EXACT=1, on chunks of STRATA_PF_SWITCH_MIN_T+ tokens): the HC down projection by a WMMA kernel with
// hipBLASLt's own k order (bitwise: strata_pf_hcdown_exact_bf16), xn16 written with token stride 10240 + 64 (the inject
// projection stays on hipBLASLt, reading that stride)
inline bool hcd_exact() {
    static const bool v = [] { const char* e = std::getenv("STRATA_HCD_EXACT"); return e && e[0] == '1'; }();
    return v;
}
inline bool hc_pad() { return pf_hcdown() || hcd_exact(); }
inline bool cvec_fuse() {
    static const bool v = [] { const char* e = std::getenv("STRATA_CVEC_FUSE"); return e && e[0] == '1'; }();
    return v;
}
// S23 (opt-in STRATA_PF_PAD=1 with STRATA_PF_GEMM=1): the FP16 activations of the two K 6144 projections (ssm_out's
// y_h, attn_output's attn_h) with row stride 6144 + 64, so the GEMM's rows do not camp on the memory channels (the
// 4 KB-multiple stride; Gemm::native pads the weight the same way).  Same bits.
inline bool pf_pad() {
    static const bool v = [] {
        const char* p = std::getenv("STRATA_PF_PAD"); const char* g = std::getenv("STRATA_PF_GEMM");
        return p && p[0] == '1' && g && g[0] == '1';
    }();
    return v;
}
constexpr int64_t ZV_PAD = 64;

// F-1: STRATA_GR_UNFUSED=1 keeps the FP32 copy of the normalized rows (gr_norm + gr_mix), the A/B arm
inline bool gr_unfused() {
    static const bool v = [] { const char* e = std::getenv("STRATA_GR_UNFUSED"); return e && e[0] == '1'; }();
    return v;
}

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// Either cudaMalloc (owned, freed with the object) or a bump allocation from a borrowed region; with no base and
// no region it only counts, which is how `bytes_needed` sizes the region.
struct Alloc {
    uint8_t* base = nullptr;
    uint64_t cap = 0, used = 0;
    uint64_t failed_bytes = 0;          ///< the take that could not be allocated; the failure message names it
    uint64_t granule = 0;               ///< count_only: each take rounds up to this (cudaMalloc's 2 MiB pages: owned buffers)
    bool count_only = false;
    bool spill = false, spilled = false;
    std::vector<void*>* owned = nullptr;
    template <typename T> T* take(size_t n, bool& ok) {
        uint64_t bytes = ((uint64_t) n * sizeof(T) + 256 + 255) & ~255ull;
        if (count_only) {
            if (granule > 0) bytes = (bytes + granule - 1) / granule * granule;
            used += bytes;
            return nullptr;
        }
        if (base != nullptr && !spilled && used + bytes <= cap) {
            T* p = (T*) (base + used);
            used += bytes;
            return p;
        }
        if (base != nullptr && !spill) { ok = false; failed_bytes = bytes; return nullptr; }
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) { ok = false; failed_bytes = bytes; return nullptr; }
        spilled = true;
        owned->push_back(p);
        used += bytes;
        return (T*) p;
    }
};

// The layer-major expert map's bytes in the borrowed budget: 0 unless STRATA_PREFILL_LAYER_MAJOR is set (the env is
// unset: no region, the plan and the carve are as before).  STRATA_PREFILL_LM_MAP_MIB sets the size (default 700 MiB).
// bytes_needed counts it and carve takes it from the same loan, so the planner's chunk and the carve agree.
inline uint64_t lm_map_budget() {
    static const uint64_t bytes = [] {
        const char* v = std::getenv("STRATA_PREFILL_LAYER_MAJOR");   // on by default (19 Oct: 45k prompt 119 -> 74 s); =0 off
        if (v != nullptr && std::atoi(v) == 0) return (uint64_t) 0;
        const char* mb = std::getenv("STRATA_PREFILL_LM_MAP_MIB");
        const long long mib = mb != nullptr ? std::atoll(mb) : 700;
        return mib > 0 ? (uint64_t) mib << 20 : (uint64_t) 0;
    }();
    return bytes;
}

// STRATA_PREFILL_LM_MAP_AUTO (opt-in, =1; off: the static budget, as before. 24 Oct: the per-prompt "off" keeps the memory plan, so it lacks the static =0 gain: 8.5K 17.8 s vs 11.8 s - a per-prompt plan is needed first).  Whether a layer-major prompt fills and reads the
// expert map is decided per prompt by what this machine measured: per prompt-size bucket b (floor(log2 n), n >= 1024), the
// time per token of the prompts that used the map ("with") and of those that did not ("without"), kept in lm-map.json beside
// ram-reserve.json under the model fingerprint (lm_map_path, generate.cpp; ram-reserve.json itself is ram_reserve_path there: the
// learned RAM gap and margin, read and written by the serve loop's RAM tier and guard).  Both arms with two prompts: the faster arm, the other arm on 1 prompt in 8;
// before that, the arm with fewer prompts (the map on a tie).  The carve is the same for both arms.
inline bool lm_map_auto_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PREFILL_LM_MAP_AUTO"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}
struct LmChoice {
    bool active = false;
    int bucket = 0, arm = 0;                       // arm 0: with the map, 1: without
    double cnt[2] = {0, 0}, mean[2] = {0, 0};      // the bucket's prompts before this one, and their mean ms per token
};
static thread_local LmChoice t_lm_choice;          // the run in progress on this thread (Prefill::run)
struct LmStore {
    std::mutex mu;
    std::string path, key;                         // lm-map.json, and the key (the model fingerprint); no path: in memory only
    bool loaded = false;
    std::map<std::string, double> values;          // every number of the file, keyed as written
};
inline LmStore& lm_store() { static LmStore s; return s; }
// "lm-map <key> b<bucket> with|without n|ms": the count of the arm's prompts, and the sum of their ms per token
inline std::string lm_entry(int b, int arm, const char* what) {
    return "lm-map " + lm_store().key + " b" + std::to_string(b) + (arm == 0 ? " with " : " without ") + what;
}
inline double lm_value(const LmStore& st, const std::string& k) {
    const auto it = st.values.find(k);
    return it == st.values.end() ? 0.0 : it->second;
}
// the flat file: every "name": number pair (other models' entries are kept as they are)
void lm_map_read(const std::string& p, std::map<std::string, double>& out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return;
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string s = ss.str();
    size_t i = 0;
    while (i < s.size()) {
        const size_t q1 = s.find('"', i);
        if (q1 == std::string::npos) break;
        const size_t q2 = s.find('"', q1 + 1);
        if (q2 == std::string::npos) break;
        const size_t c = s.find(':', q2 + 1);
        if (c == std::string::npos) break;
        const char* vb = s.c_str() + c + 1;
        char* ve = nullptr;
        const double v = std::strtod(vb, &ve);
        if (ve == vb) { i = q2 + 1; continue; }
        out[s.substr(q1 + 1, q2 - q1 - 1)] = v;
        i = (size_t) (ve - s.c_str());
    }
}
// written to a temp file and renamed over the old one, after each prompt
void lm_map_write(const std::string& p, const std::map<std::string, double>& m) {
    if (p.empty()) return;
    const std::string tmp = p + ".tmp";
    bool ok = false;
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (f) {
            f << "{\n";
            size_t n = 0;
            for (const auto& kv : m) {
                char v[64];
                std::snprintf(v, sizeof v, "%.17g", kv.second);
                f << "  \"" << kv.first << "\": " << v << (++n < m.size() ? ",\n" : "\n");
            }
            f << "}\n";
            ok = (bool) f;
        }
    }
    std::error_code ec;
    if (ok) std::filesystem::rename(tmp, p, ec);
}
// the arm for this layer-major prompt of n >= 1024 tokens (see above)
void lm_map_choose(int64_t n, LmChoice& c) {
    LmStore& st = lm_store();
    std::lock_guard<std::mutex> g(st.mu);
    if (!st.loaded) {
        if (!st.path.empty()) lm_map_read(st.path, st.values);
        st.loaded = true;
    }
    int b = 0;
    while (((int64_t) 1 << (b + 1)) <= n) ++b;
    c.bucket = b;
    for (int a = 0; a < 2; ++a) {
        c.cnt[a] = lm_value(st, lm_entry(b, a, "n"));
        const double sum = lm_value(st, lm_entry(b, a, "ms"));
        c.mean[a] = c.cnt[a] > 0 ? sum / c.cnt[a] : 0.0;
    }
    if (c.cnt[0] >= 2 && c.cnt[1] >= 2) {
        const int faster = c.mean[0] <= c.mean[1] ? 0 : 1;
        const long long decided = (long long) (c.cnt[0] + c.cnt[1]);
        c.arm = decided % 8 == 7 ? 1 - faster : faster;
    } else {
        c.arm = c.cnt[0] <= c.cnt[1] ? 0 : 1;
    }
    c.active = true;
}
void lm_map_record(const LmChoice& c, double ms_per_tok) {
    LmStore& st = lm_store();
    std::lock_guard<std::mutex> g(st.mu);
    st.values[lm_entry(c.bucket, c.arm, "n")] += 1.0;
    st.values[lm_entry(c.bucket, c.arm, "ms")] += ms_per_tok;
    lm_map_write(st.path, st.values);
}

}  // namespace

// A cyclic layer split (Prefill::set_cyclic): the itinerary, every stage's path, and a run's progress - per visit, the
// chunks it has finished.  Visit g of chunk c waits for visit g - 1 of chunk c (its rows), and a visit that hands rows
// on waits until the readers of what its stage handed on two chunks ago (the same buffer) have finished.
struct Prefill::Cyc {
    std::vector<strata::kernels::LoopVisit> visits;
    std::vector<Prefill*> paths;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<int64_t> done;
    int64_t limit = 0;     ///< the chunks this run reads (stop_at_chunk lowers it)
    bool failed = false;
    std::string err;
};

// Step 4 of the prompt-speed plan: the experts the arena could not pin (a third of the streamed ones on IQ3_S) are
// copied into pinned buffers by these threads, ahead of the launches.  Copied in line by the launching thread they
// left the GPU without queued work while each ~2 MB memcpy ran (~15 s of a 32K prompt on IQ3_S).  Job j - a layer's
// j-th unpinned expert, in launch order - lands in host buffer j % kRing, which is free again once the DMA of job
// j - kRing (recorded by the launching thread, `issued`) is done.
struct Stager {
    // D-5: the pinned ring's depth (STRATA_STAGER_RING, default 16) - how far the host copies can run ahead of the
    // DMAs of the unpinned experts' blobs
    int kRing = 16;
    // pp-opt: the jobs a thread claims at once (STRATA_STAGER_BATCH; set by init's caller, at most kMaxBatch and kRing)
    static constexpr int kMaxBatch = 32;
    int batch = 1;
    // `from` set: the blob is copied by the source itself (CS-T: a GGUF read in place assembles it from its three
    // role slices; a pointer to it would not live as long as the queue)
    struct Job { const uint8_t* src; size_t bytes; core::ExpertSource* from = nullptr; int32_t l = 0, e = 0; };
    std::vector<uint8_t*> buf;
    std::vector<char> pinned;
    std::vector<std::vector<uint8_t>> pageable;   // the fallback when no more RAM can be pinned
    std::vector<cudaEvent_t> dma_done;
    std::vector<Job> jobs;
    std::unique_ptr<std::atomic<int>[]> ready;
    size_t ready_cap = 0;
    // gen << 32 | n << 16 | next index: a claim is a CAS on the generation it woke for (a thread late from the
    // previous layer can never take a job of this one - the expert pool's issue #29 lesson)
    std::atomic<uint64_t> head{0};
    std::atomic<int> issued{0}, active{0};
    std::atomic<bool> failed{false};   // a copy of this layer's jobs failed (work): wait() answers null, the run stops
    uint32_t gen = 0;
    bool quit = false;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::thread> threads;
    int device = 0;

    bool init(size_t blob_bytes, int nthreads) {
        if (const char* v = std::getenv("STRATA_STAGER_RING")) kRing = std::clamp(std::atoi(v), 2, 256);
        buf.assign((size_t) kRing, nullptr);
        pinned.assign((size_t) kRing, 0);
        dma_done.assign((size_t) kRing, nullptr);
        pageable.resize(kRing);
        for (int i = 0; i < kRing; ++i) {
            pinned[i] = !force_pageable() && cudaHostAlloc((void**) &buf[i], blob_bytes, cudaHostAllocDefault) == cudaSuccess;
            if (!pinned[i]) {
                cudaGetLastError();
                pageable[(size_t) i].resize(blob_bytes);
                buf[i] = pageable[(size_t) i].data();
            }
            if (cudaEventCreateWithFlags(&dma_done[i], stager_sleep() ? (cudaEventDisableTiming | cudaEventBlockingSync)
                                                                      : cudaEventDisableTiming) != cudaSuccess) return false;
        }
        cudaGetDevice(&device);
        for (int t = 0; t < nthreads; ++t)
            threads.push_back(strata::core::spawn_in_engine(strata::core::t_engine, [this] {
                // --aux-cpus: the copy threads go to the spare CPUs with the other helpers; STRATA_AUX_STAGER=0 leaves them where
                // they were created (a small spare set would then hold all of them: it limits the copy rate of a long read).
                // With --aux-cpus off they take the process's start CPUs minus the host's and the workers' (a new thread
                // inherits the host's single CPU otherwise: aux_cpus::place_copy_thread)
                static const bool keep = [] { const char* v = std::getenv("STRATA_AUX_STAGER"); return v != nullptr && std::atoi(v) == 0; }();
                if (keep) strata::aux_cpus::note_owned_thread();
                else if (strata::aux_cpus::enabled()) strata::aux_cpus::pin_current_thread();
                else strata::aux_cpus::place_copy_thread();
                work();
            }));
        return true;
    }
    ~Stager() {
        finish();
        { std::lock_guard<std::mutex> lk(mu); quit = true; }
        cv.notify_all();
        for (auto& t : threads) t.join();
        for (int i = 0; i < kRing; ++i) {
            if (dma_done[i]) cudaEventDestroy(dma_done[i]);
            if (buf[i] && pinned[i]) cudaFreeHost(buf[i]);
        }
    }
    void work() {
        cudaSetDevice(device);
        uint32_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || gen != seen; });
                if (quit) return;
                seen = gen;
            }
            for (;;) {
                active.fetch_add(1, std::memory_order_acq_rel);
                // pp-opt: a run of up to `batch` consecutive jobs (batch <= kRing, so the earliest unfinished run
                // never waits for a buffer of its own)
                int k = 1;
                const int j = claim(seen, batch, k);
                if (j < 0) { active.fetch_sub(1, std::memory_order_acq_rel); break; }
                for (int i = j; i < j + k; ++i) {
                    // The copies run ahead of the DMAs, so most of these threads spend most of a prompt waiting here: sleep
                    // (atomic wait, and a blocking-sync event below), not a yield spin - 32 spinners took every core
                    // (Linux; see stager_sleep for Windows).
                    if (i >= kRing) {   // job i - kRing's DMA from this buffer is queued
#if defined(STRATA_ATOMIC_WAIT)
                        if (stager_sleep())
                            for (int x; (x = issued.load(std::memory_order_acquire)) <= i - kRing;) issued.wait(x);
                        else
#endif
                            while (issued.load(std::memory_order_acquire) <= i - kRing) std::this_thread::yield();
                    }
                    // and done - for a generation's first kRing jobs that is the previous generation's last DMA from
                    // the buffer, which nothing else waits for when a chunk ends without a sync (no MTP) or the DMA
                    // was a ring entry the routing skipped (an event never recorded returns at once)
                    cudaEventSynchronize(dma_done[i % kRing]);
                }
                int32_t rl[kMaxBatch], re[kMaxBatch];
                uint8_t* rd[kMaxBatch];
                size_t nr = 0;
                core::ExpertSource* from = nullptr;
                for (int i = j; i < j + k; ++i) {
                    const Job& jb = jobs[(size_t) i];
                    if (jb.from == nullptr) { std::memcpy(buf[i % kRing], jb.src, jb.bytes); continue; }
                    from = jb.from;
                    rl[nr] = jb.l; re[nr] = jb.e; rd[nr] = buf[i % kRing]; ++nr;
                }
                if (nr > 0 && !from->copy_blobs(rl, re, rd, nr)) {
                    // a read the drive (and the mapping) refused: the request fails (wait() answers null, the run's copy check
                    // stops it) - it used to abort the whole engine.  The jobs are still marked ready so no waiter hangs.
                    std::fprintf(stderr, "prefill: the expert source could not copy experts %d.. of layer %d (the request stops)\n",
                                 re[0], rl[0]);
                    failed.store(true, std::memory_order_release);
                }
                for (int i = j; i < j + k; ++i) ready[(size_t) i].store(1, std::memory_order_release);
                active.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
    }
    int claim(uint32_t g, int want, int& k) {
        uint64_t cur = head.load(std::memory_order_acquire);
        for (;;) {
            if ((uint32_t) (cur >> 32) != g) return -1;
            const int n = (int) ((cur >> 16) & 0xffff), j = (int) (cur & 0xffff);
            if (j >= n) return -1;
            k = std::min(want, n - j);
            if (head.compare_exchange_weak(cur, cur + (uint64_t) k, std::memory_order_acq_rel, std::memory_order_acquire))
                return j;
        }
    }
    /// A layer's jobs; the previous layer's are finished (finish()).
    void start(std::vector<Job>&& js) {
        if (js.empty()) return;
        std::lock_guard<std::mutex> lk(mu);
        jobs = std::move(js);
        if (ready_cap < jobs.size()) {
            ready_cap = jobs.size() * 2;
            ready.reset(new std::atomic<int>[ready_cap]);
        }
        for (size_t i = 0; i < jobs.size(); ++i) ready[i].store(0, std::memory_order_relaxed);
        failed.store(false, std::memory_order_relaxed);   // (a failure was seen by the previous layer's waiters: its run stops)
        issued.store(0);
        ++gen;
        head.store((uint64_t) gen << 32 | (uint64_t) jobs.size() << 16, std::memory_order_release);
        cv.notify_all();
    }
    /// Job j's bytes, in a pinned buffer (waits for the copy); null when a copy of this layer's jobs failed.
    const uint8_t* wait(int j) {
        while (!ready[(size_t) j].load(std::memory_order_acquire)) std::this_thread::yield();
        return failed.load(std::memory_order_acquire) ? nullptr : buf[j % kRing];
    }
    /// The launching thread queued job j's DMA on `copy`: its buffer is free once that is done.
    void issued_one(int j, cudaStream_t copy) {
        cudaEventRecord(dma_done[j % kRing], copy);
        issued.store(j + 1, std::memory_order_release);
#if defined(STRATA_ATOMIC_WAIT)
        issued.notify_all();
#endif
    }
    /// No job is running after this (the end of a layer, or an early return in the middle of one).
    void finish() {
        head.store((uint64_t) gen << 32, std::memory_order_release);   // n = 0: nothing more to claim
        issued.store(1 << 30, std::memory_order_release);
#if defined(STRATA_ATOMIC_WAIT)
        issued.notify_all();
#endif
        while (active.load(std::memory_order_acquire) != 0) std::this_thread::yield();
    }
};

// multi-GPU: the peer GPU's share of a prompt chunk's experts.  Per MoE layer the primary copies its normed
// activations over P2P, the peer quantizes the rows routed to the experts it holds, runs the same MMQ products the
// primary would (gathered from its own slots), and copies the result rows back into the primary's Dm rows - the rows
// are laid out local-first, so the peer's are one contiguous block at the end.
struct PeerPrefill {
    core::PeerExperts* peer = nullptr;
    int dev = -1;
    int64_t cap_rows = 0, T_max = 0;
    cudaStream_t s = nullptr;
    cudaEvent_t ev_in = nullptr;    // on the primary: the activations and the row tables are ready
    cudaEvent_t ev_done = nullptr;  // on the peer: its rows have landed in the primary's Dm
    // multi-GPU: the result rows go back group by group on a second stream while the next group computes
    cudaStream_t s_out = nullptr;
    static constexpr int kGrpEv = core::kBuildMaxExperts / 16 + 2;   // capacity: the largest supported expert count
    cudaEvent_t ev_grp[kGrpEv] = {};
    bool out_pending = false;       // s_out may still read Dm (the next layer's products wait for it)
    bool out_pipe = true;
    // multi-GPU COMPACT: the peer's per-row buffers hold one GROUP's rows instead of the layer's (a group
    // = up to 16 experts and at most G rows), the result rows double-buffered: ~0.9 GB -> ~0.26 GB on the helper
    // card at 8192-token chunks, and no row cap (every peer-held expert's rows go to the peer).
    // STRATA_PF_PEER_COMPACT=0: the layer-sized buffers (the A/B).
    bool compact = true;
    int64_t G = 0;
    void *Xq_g = nullptr, *Hq_g = nullptr;
    float *GU_g = nullptr, *H_g = nullptr, *Dm_b[2] = {};
    cudaEvent_t ev_dm[2] = {};
    bool dm_live[2] = {};
    std::vector<std::pair<size_t, size_t>> groups;
    // multi-GPU PEER STREAMING: a share of the experts the primary would stream over ITS PCIe link in a
    // big chunk is streamed by the peer over its own link instead (into its own ring) and computed there - it halves
    // the primary's copy load and moves expert work to the card that idles through most of the MoE half.
    // STRATA_PF_PEER_STREAM = the share (0 = off), STRATA_PF_PEER_RING = its ring slots.
    double ps_frac = 0.0;
    int RP = 0;
    std::vector<uint8_t*> pstage;
    std::vector<cudaEvent_t> pcopied, pused;
    std::vector<char> plive;
    cudaStream_t s_cp = nullptr;
    struct PsEntry { int32_t l, e; const uint8_t* blob; };
    std::vector<PsEntry> pseq;            // this chunk's peer-streamed experts, layer by layer in id order
    std::vector<size_t> pseq_start;
    std::vector<char> ps_flag;            // [layer * NE + e]: streamed by the peer in this chunk
    size_t p_issued = 0, pk = 0;
    int64_t ps_experts = 0;
    float *mixed = nullptr, *GU = nullptr, *H = nullptr, *Dm = nullptr;
    void *Xq = nullptr, *Hq = nullptr;
    int32_t *src = nullptr, *bounds = nullptr, *ident = nullptr;
    uint8_t *grp_gu = nullptr, *grp_d = nullptr;
    std::unique_ptr<mmq::Context> ctx;
    mmq::Context* run_ctx = nullptr;      // the context its products run in: ctx, or a layer split helper stage's
    // Without P2P (a layer split's helper) the activations and the result rows go through MAPPED pinned host buffers: the device that needs them reads them with a copy kernel.  A copy-engine
    // upload would queue behind the expert blobs that device's streams already hold (up to a ring of them, ~70 us
    // each - the grouping tables' reason for mapped memory too), and cudaMemcpyPeerAsync would be staged by the
    // driver.  `back_at` / `back_rows`: the rows this layer sends back.
    bool p2p = true;
    // The row table and the group bounds go the same way: the primary's are pinned for its own device only (or
    // pageable), and a copy from them on the peer's stream would hold up the host until that stream is idle.
    float* host_x = nullptr;              // T x N activations (mapped, portable)
    float* host_rows = nullptr;           // the peer's result rows (mapped, portable)
    int32_t* host_src = nullptr;          // the peer's rows' tokens (mapped, portable)
    int32_t* host_bounds = nullptr;       // its group bounds (mapped, portable)
    size_t host_x_cap = 0, host_rows_cap = 0, host_src_cap = 0;   // elements
    static constexpr size_t kHostBounds = 2 * (core::kBuildMaxExperts + core::kBuildMaxExperts / 16 + 2) + 64;
    int64_t back_at = 0, back_rows = 0;
    // SUMS (the host route's default, STRATA_PF_PEER_SUMS=0: rows): the peer adds its rows into one weighted sum per
    // token (`sum`, from the routing weights `wk` and each row's routed pair `pair`) and sends that back (`host_sum`,
    // T x N) instead of its rows (rows_peer x N, up to K times more over the primary's link); the primary's combine
    // adds it to its own experts' rows (eddoursul/Strata's second-GPU prompt path, f8de703).
    bool sums = false;
    cudaStream_t x_stream = nullptr;      // primary: the host route's copies beside its compute stream
    cudaEvent_t ev_x = nullptr;
    bool f16 = false;                     // the sums mode's transfers in FP16 (STRATA_PF_PEER_F16=0: FP32)
    // the sums in one launch per group (STRATA_PF_PEER_GATHER=0: per expert): per group [tokens | starts | rows] at
    // adds_at[g], built on the host from the rows' pairs, uploaded once per layer
    bool gather = false;
    int32_t *adds = nullptr, *host_adds = nullptr;
    size_t adds_cap = 0;
    std::vector<size_t> adds_at;
    std::vector<int32_t> ntok, tcur, touched;
    uint16_t *sum16 = nullptr, *host_x16 = nullptr, *host_sum16 = nullptr;
    float *sum = nullptr, *wk = nullptr;
    int32_t* pair = nullptr;
    float *host_w = nullptr, *host_sum = nullptr;
    int32_t* host_pair = nullptr;
    std::vector<int32_t> bounds_host;
    core::PinnedRing up_ring;             // #1996: this device's pageable uploads (bounds, routed rows) go up from pinned slots
    std::vector<void*> owned;
    int64_t layers = 0, experts = 0, rows = 0, over_cap = 0;   // stats
    ~PeerPrefill() {
        if (dev < 0) return;
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(dev);
        if (s) cudaStreamSynchronize(s);
        ctx.reset();
        up_ring.release();
        for (void* p : owned) cudaFree(p);
        if (ev_done) cudaEventDestroy(ev_done);
        if (s_out) cudaStreamSynchronize(s_out);
        for (cudaEvent_t e : ev_grp) if (e) cudaEventDestroy(e);
        for (cudaEvent_t e : ev_dm) if (e) cudaEventDestroy(e);
        if (s_cp) cudaStreamSynchronize(s_cp);
        for (cudaEvent_t e : pcopied) if (e) cudaEventDestroy(e);
        for (cudaEvent_t e : pused) if (e) cudaEventDestroy(e);
        if (s_cp) cudaStreamDestroy(s_cp);
        if (s_out) cudaStreamDestroy(s_out);
        if (s) cudaStreamDestroy(s);
        cudaSetDevice(prev);
        if (ev_in) cudaEventDestroy(ev_in);
        if (x_stream) { cudaStreamSynchronize(x_stream); cudaStreamDestroy(x_stream); }
        if (ev_x) cudaEventDestroy(ev_x);
        if (host_x) cudaFreeHost(host_x);
        if (host_rows) cudaFreeHost(host_rows);
        if (host_src) cudaFreeHost(host_src);
        if (host_bounds) cudaFreeHost(host_bounds);
        if (host_w) cudaFreeHost(host_w);
        if (host_sum) cudaFreeHost(host_sum);
        if (host_pair) cudaFreeHost(host_pair);
        if (host_x16) cudaFreeHost(host_x16);
        if (host_sum16) cudaFreeHost(host_sum16);
        if (host_adds) cudaFreeHost(host_adds);
    }
};

// #1712: a chunk's small int32 tables (the QSA step records, the token ids) go up from a pinned buffer.  A cudaMemcpyAsync
// from pageable memory is staged by the runtime; on gfx1100 the first text prompt after a picture one was seen to read stale
// step records that way.  The event holds the next upload back until the last one has left the buffer.  No pinned RAM:
// the copy is made from the caller's memory, as before.
struct PinnedUpload {
    int32_t* p = nullptr;
    size_t n = 0;
    cudaEvent_t ev = nullptr;
    void init(size_t count) {
        if (p || force_pageable()) return;
        if (cudaHostAlloc((void**) &p, count * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            p = nullptr;
            return;
        }
        n = count;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            cudaFreeHost(p);
            p = nullptr;
            n = 0;
            ev = nullptr;
        }
    }
    bool upload(void* dst, const int32_t* src, size_t count, cudaStream_t s) {
        const size_t bytes = count * sizeof(int32_t);
        if (!p || count > n) return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s) == cudaSuccess;
        if (cudaEventSynchronize(ev) != cudaSuccess) return false;   // the previous upload is out of the buffer
        std::memcpy(p, src, bytes);
        return cudaMemcpyAsync(dst, p, bytes, cudaMemcpyHostToDevice, s) == cudaSuccess && cudaEventRecord(ev, s) == cudaSuccess;
    }
    void release() {
        if (ev) cudaEventDestroy(ev);
        if (p) cudaFreeHost(p);
        p = nullptr;
        ev = nullptr;
        n = 0;
    }
};

// The looped prompt's per-token buffers come from one list of counts: carve takes them, bytes_needed_impl counts them for the chunk's
// ring budget, layer_major_host_bytes and the layer-major host copies size the host side.  No caller computes its own.
// Residual checkpoints (D floats a token, beside R): R_anchor and R_mprev with a loop, R_m0 only with cd (cd_omega != 0: the contrastive
// mix's pass-1 output, read by the last pass).
static int loop_ckpt_dev() {
    const auto& la = strata::kernels::loop_adapter();
    return la.loaded() ? (la.cd_omega != 0.0f ? 3 : 2) : 0;
}
// the checkpoints the layer-major host copies carry, n tokens each: R_anchor and R_mprev, and R_m0 with cd (the same list as loop_ckpt_dev)
// Loop Detection reads every prompt in one pass (loop_detector_shared: the plain schedule), so nothing of a later pass is ever read back:
// no checkpoint copies and no pass-1 record in the pinned RAM.
static int loop_ckpt_host() { return strata::kernels::loop_detector_shared() ? 0 : loop_ckpt_dev(); }

// THE CHECKPOINT ALIAS.  R_mprev takes no loan bytes of its own: in a layer-major visit it is staged from the host at the visit's start
// (read by the cross-pass mixer or the workspace entry) and written at the end of the visit's FFN half (loop_mat), then copied back to the
// host.  Between those two points the FFN scratch `gated` is idle: it is written and read only inside each half's hc GEMM and gr_mix_r call
// (the bf16_proj into gated, then gr_mix_r out of it), and neither window overlaps a half's hc GEMM.  So R_mprev == gated.  R_anchor is
// staged the same way, and its two windows (the entry's read at the visit's start, and the write at the FFN half's end and the download)
// lie before the attention half's region writes and after the FFN half's region reads, so it lives in the attention/MoE region, which
// is at least T * 49 KB (the qsa set's Qf alone).  Both windows are proved by reading every use (prefill.cpp carve, the half loop,
// the loop_mat block); a chunk-major read keeps both across visits, so the alias is only taken when every prompt is layer-major:
// generate.cpp sets it for one GPU with no layer split, peer or helper cache, and the alias itself needs the walk off
// (stream_all_min above any chunk) and a loop with core_start >= 1 (a save_anchor_before at the visit start would sit in the region
// through the whole layer).  STRATA_PREFILL_CHECKPOINT_ALIAS=0 turns it off: the loan and the carve are then the separate buffers.
static bool g_ckpt_alias_cfg = false;
void Prefill::set_checkpoint_alias(bool on) { g_ckpt_alias_cfg = on; }
static bool checkpoint_alias_on() {
    static const bool env_off = [] { const char* v = std::getenv("STRATA_PREFILL_CHECKPOINT_ALIAS"); return v != nullptr && std::atoi(v) == 0; }();
    static const bool lm_off = [] { const char* v = std::getenv("STRATA_PREFILL_LAYER_MAJOR"); return v != nullptr && std::atoi(v) == 0; }();
    const auto& la = strata::kernels::loop_adapter();
    if (!g_ckpt_alias_cfg || env_off || lm_off || !la.loaded() || la.core_start < 1) return false;
    return stream_all_min() > 32768;   // the largest auto chunk: the routed-stream walk (which refuses layer-major) can never start
}
// The checkpoints that take their own loan bytes: loop_ckpt_dev, less R_anchor and R_mprev when aliased (R_m0 with cd stays a loan buffer)
static int loop_ckpt_loan() { return loop_ckpt_dev() - (checkpoint_alias_on() ? 2 : 0); }
// the pass-1 record the layer-major read keeps on the host, per token (all core layers): the router's picks `orig` (10 int32) and the
// substitute bits `sub` (u16) for every loop type, which a later pass reads; the real outputs `rec` (fp16 [10][n_embd]) for the keeping types
// (4, 6, 7).  The reuse map is not carried: a later pass writes it and reads it within its own visit (loop_reuse_mark, then the restore).
static uint64_t loop_lm_rec_bytes_per_token() {
    const auto& la = strata::kernels::loop_adapter();
    if (!la.loaded() || strata::kernels::loop_detector_shared()) return 0;
    uint64_t b = (uint64_t) la.core_len() * ((uint64_t) la.k * sizeof(int32_t) + sizeof(uint16_t));
    if (strata::kernels::loop_keeps(strata::kernels::prefill_loop_type()))
        b += (uint64_t) strata::kernels::loop_record_per_token(la.core_len(), la.k, la.n_embd);
    return b;
}
// the pass-1 record of `rows` tokens, fp16 elements: one slice per core layer (loop_record_per_token is bytes: core_len x k x n_embd x 2)
static uint64_t loop_rec_elems(int64_t core_len, int64_t n_embd, int64_t rows) {
    return (uint64_t) (strata::kernels::loop_record_per_token(core_len, strata::kernels::loop_adapter().k, n_embd) / 2) * (uint64_t) rows;
}
// The device record's slices: one per core layer, or ONE slot under the checkpoint alias.  Under the alias every prompt is layer-major
// (run_impl refuses the rest), and a layer-major visit is one (plan step, chunk) call: its pass-0 save is downloaded to the host right
// after the save (lmh.rec_h), and its later-pass visit uploads its own slice before the restore reads it.  No other visit runs between
// those two on the stream, so no two layers' slices are live on the device at once, and the host copy is the record between passes.
// The loan's share of this list is loop_rec_elems(loop_rec_slots(core), N, rows): counted by bytes_needed_impl and carved by carve alike.
static int64_t loop_rec_slots(int64_t core_len) { return checkpoint_alias_on() ? 1 : core_len; }
// the record is a slice of the prompt's loan when the loaded type keeps it (loop types 4, 6, 7)
static bool loop_rec_loaned() {
    return strata::kernels::loop_adapter().loaded() && !strata::kernels::loop_detector_shared() && strata::kernels::loop_keeps(strata::kernels::prefill_loop_type());
}
// The pass-1 record's small parts of `rows` tokens, in bytes: orig [core][rows][k] int32 (4k B a row and core layer), sub [core][rows] u16
// (2 B) and, for the keeping types, reuse [core][rows][k] int32 (4k B).  k = the model's top-k (LoopAdapter::k).  They are taken from the chunk loan like the real outputs
// (take_loop_rec), so the chunk's budget counts them; a later pass reads them within the same chunk.
static uint64_t loop_rec_small_bytes(int64_t core_len, int64_t rows, bool keeps) {
    const uint64_t k = (uint64_t) strata::kernels::loop_adapter().k;
    return (uint64_t) core_len * (uint64_t) rows * (k * sizeof(int32_t) + sizeof(uint16_t) + (keeps ? k * sizeof(int32_t) : 0));
}
// The record's slices of the chunk loan (carve), for `rows` carved rows: the stride of orig, sub and reuse is `rows`, as is rec's.
struct LoopRecLoan {
    int32_t* orig = nullptr;     // [core][rows][k]
    uint16_t* sub = nullptr;     // [core][rows]
    int32_t* reuse = nullptr;    // [core][rows][k], the keeping types only
    uint16_t* rec = nullptr;     // [core][rows][k][n_embd] fp16, the keeping types only; [1][rows][k][n_embd] under the checkpoint alias (loop_rec_slots)
    int64_t rows = 0;
};
// The loop's takes from the chunk loan, one list for carve (out set) and bytes_needed_impl (out null, counting): the small parts in one take,
// then the real outputs (the keeping types).  Without a loop nothing is taken, so the loan of a no-loop run is the same as before.
static void take_loop_rec(Alloc& o, bool& ok, int64_t rows, int64_t n_embd, LoopRecLoan* out) {
    if (!strata::kernels::loop_adapter().loaded() || strata::kernels::loop_detector_shared()) return;
    const int64_t core = strata::kernels::loop_adapter().core_len();
    const bool keeps = loop_rec_loaned();
    uint8_t* const small = o.take<uint8_t>((size_t) loop_rec_small_bytes(core, rows, keeps), ok);
    uint16_t* const rec = keeps ? o.take<uint16_t>((size_t) loop_rec_elems(loop_rec_slots(core), n_embd, rows), ok) : nullptr;
    if (out == nullptr) return;
    *out = LoopRecLoan{};
    if (small != nullptr) {
        const size_t cr = (size_t) core * (size_t) rows;   // the element count of one [core][rows] table
        const size_t kb = (size_t) strata::kernels::loop_adapter().k * sizeof(int32_t);   // one [core][rows][k] table, in bytes per entry
        out->orig = (int32_t*) small;
        out->reuse = keeps ? (int32_t*) (small + cr * kb) : nullptr;
        out->sub = (uint16_t*) (small + cr * kb * (keeps ? 2 : 1));
    }
    out->rec = rec;
    out->rows = rows;
}

// --loop-adapter (loop types 1-4): a prompt chunk's pass-1 record of the core layers, in decode's layout (verify.cpp): per core layer a slice
// of [rows][k] router picks and [rows] substituted-rank bits, rows = the chunk's tokens.  Sized for the largest chunk so far.
struct LoopRec {
    int32_t* orig = nullptr;             // device [core_len][cap][k]
    uint16_t* sub = nullptr;             // device [core_len][cap]
    unsigned long long* cnt = nullptr;   // device [4]: pass-1 substituted picks, later-pass picks of such experts, later-pass picks, reused (run totals)
    uint16_t* rec = nullptr;             // type 4 only: device [core_len][cap][k][ncols] fp16, the pass-1 combine inputs of the real picks
    bool rec_borrowed = false;           // rec is a slice of the prompt path's loan (carve): not ours to free, and it goes back with the loan
    int64_t rec_cap = 0;                 // rec's token stride: the rows its layout was carved for (a borrowed slice) or `cap` (own allocation); orig/sub/reuse stride by `cap`
    int32_t* reuse = nullptr;            // type 4 only: device [core_len][cap][k], the pass-1 rank a later entry reuses, or -1
    bool small_borrowed = false;         // orig, sub and reuse are slices of the chunk loan (take_loop_rec): not ours to free
    int64_t cap = 0, cores = 0, ncols = 0;
    void release() {
        if (orig != nullptr && !small_borrowed) cudaFree(orig);
        if (sub != nullptr && !small_borrowed) cudaFree(sub);
        if (cnt != nullptr) cudaFree(cnt);
        if (rec != nullptr && !rec_borrowed) cudaFree(rec);
        if (reuse != nullptr && !small_borrowed) cudaFree(reuse);
        orig = nullptr;
        sub = nullptr;
        cnt = nullptr;
        rec = nullptr;
        rec_borrowed = false;
        rec_cap = 0;
        reuse = nullptr;
        small_borrowed = false;
        cap = 0;
        cores = 0;
        ncols = 0;
    }
    // (the caller's device is current: run_impl's OnDevice)
    // The record of `rows` tokens: the chunk loan's slices when the loan carries them (every chunk of a loop run: carve took them with the
    // chunk, so nothing is allocated here and nothing is zeroed - pass 1 writes every row of orig and sub, and loop_reuse_mark every entry
    // of reuse, before a later pass reads them), else cudaMalloc'd as before.  Only the counters are allocated once.
    bool ensure(int64_t rows, int64_t core_len, int64_t n_embd, bool type4, const LoopRecLoan& loan, std::string& err) {
        const int64_t ncol = type4 ? n_embd : 0;
        if (loan.orig != nullptr) {
            if (rows > loan.rows) {
                err = "prefill: --loop-adapter: a prompt chunk of " + std::to_string((long long) rows) + " tokens is more than the " + std::to_string((long long) loan.rows) + " its record was carved for";
                return false;
            }
            if (cnt == nullptr && cudaMalloc((void**) &cnt, 4 * sizeof(unsigned long long)) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "prefill: --loop-adapter: the pass-1 counters could not be allocated on the GPU";
                return false;
            }
            // buffers this object allocated itself (a run without a loan) are returned; a loan's slices are only forgotten
            if (!small_borrowed) {
                if (orig != nullptr) cudaFree(orig);
                if (sub != nullptr) cudaFree(sub);
                if (reuse != nullptr) cudaFree(reuse);
            }
            if (rec != nullptr && !rec_borrowed) cudaFree(rec);
            // the loan's slices follow the carve of this chunk (a request's own chunk has its own layout): the stride is the carve's rows
            orig = loan.orig;
            sub = loan.sub;
            reuse = type4 ? loan.reuse : nullptr;
            rec = loan.rec;
            rec_borrowed = true;
            rec_cap = loan.rows;
            small_borrowed = true;
            cap = loan.rows;
            cores = core_len;
            ncols = ncol;
            (void) cudaGetLastError();
            return true;
        }
        if (cnt != nullptr && !small_borrowed && rows <= cap && core_len == cores && ncol == ncols) return true;   // (a loan's slices are never kept past its chunk)
        release();
        const int64_t kk = strata::kernels::loop_adapter().k;
        if (cudaMalloc((void**) &orig, (size_t) core_len * (size_t) rows * (size_t) kk * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc((void**) &sub, (size_t) core_len * (size_t) rows * sizeof(uint16_t)) != cudaSuccess ||
            cudaMalloc((void**) &cnt, 4 * sizeof(unsigned long long)) != cudaSuccess ||
            (type4 && (cudaMalloc((void**) &rec, (size_t) loop_rec_elems(core_len, ncol, rows) * sizeof(uint16_t)) != cudaSuccess ||
                       cudaMalloc((void**) &reuse, (size_t) core_len * (size_t) rows * (size_t) kk * sizeof(int32_t)) != cudaSuccess))) {
            (void) cudaGetLastError();
            release();
            err = "prefill: --loop-adapter: the pass-1 record (the loop types) could not be allocated on the GPU";
            return false;
        }
        rec_cap = rows;
        (void) cudaMemset(sub, 0, (size_t) core_len * (size_t) rows * sizeof(uint16_t));
        (void) cudaMemset(cnt, 0, 4 * sizeof(unsigned long long));
        if (reuse != nullptr) (void) cudaMemset(reuse, 0xff, (size_t) core_len * (size_t) rows * (size_t) kk * sizeof(int32_t));
        (void) cudaGetLastError();
        cap = rows;
        cores = core_len;
        ncols = ncol;
        return true;
    }
    ~LoopRec() { release(); }
    LoopRec() = default;
    LoopRec(const LoopRec&) = delete;
    LoopRec& operator=(const LoopRec&) = delete;
    void report() const {   // the run's totals (cumulative since the process start); one read per prompt run, after its work
        if (cnt == nullptr) return;
        unsigned long long h[4] = {};
        if (cudaMemcpy(h, cnt, sizeof h, cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        std::fprintf(stderr, "strata loop: type %d (prompt): pass-1 picks served by a stand-in %llu; later-pass picks of those experts %llu "
                             "(%.2f per such pick); later-pass picks %llu; reused real picks (type 4) %llu\n",
                     strata::kernels::prefill_loop_type(), h[0], h[1], h[0] ? (double) h[1] / (double) h[0] : 0.0, h[2], h[3]);
    }
};

// ================================================================================================================================
// THE PASS CHOICE OF THE PROMPT READ (STRATA_LOOP_SKIP=measure|on, STRATA_LOOP_MORE=on; docs/OWN_MODE_LEARNER.md 9.14).
// The two buttons built for the decode windows (verify.cpp seg_*; 9.12) applied to the prompt read.  The unit of a decision is a SEGMENT of a
// layer-major read (the walk is pass 1 over every chunk of the segment, then pass 2 over them: the pass boundary is where the host decides, between
// two walks, so no captured graph is involved) or a CHUNK of a chunk-major read.  SKIP stops after the first pass when the segment's entry change is
// below a learned threshold; MORE runs a pass beyond the second only while the pass before it has not settled.  The signals are the decode ones
// (entry change |m_0 - anchor| / |m_0|; pass j's change |m_j - m_(j-1)| / |m_j|), measured per ROW on the device, summarised per unit on the host.
// The learner is this file's own (its own sample sets and thresholds, never decode's): the same rules (the STRATA_LOOP_SKIP_RISK quantile bound,
// own_learn::skip_verdict with its held-out check at one-sided 90%, 16 units before anything arms, a shadow unit every ceil(1 / risk) units that always
// runs pass 2 and tightens the threshold when the skips it would have taken were wrong) over prompt-read units.
// ================================================================================================================================
enum class PfSkip { kOff, kMeasure, kOn };
// MORE on the prompt read is OFF.  Decode's MORE is decided from a token-confidence signal (calibrated in shadow windows against the final token); a
// prompt segment produces no token except the last row, so it has no such signal, and a change-based rule (the pass before changed little) was found to
// run nearly every pass.  The prompt keeps its fixed pass count under STRATA_LOOP_MORE=on and says so once per read.  PfLearn still carries the more
// fields (more_on is always false here), so the code stays removable or revivable in one place.
static bool pf_more_env() {   // STRATA_LOOP_MORE (read here once: decode's reader is static in verify.cpp, its message is printed there)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_LOOP_MORE");
        return v != nullptr && (std::strcmp(v, "on") == 0 || std::strcmp(v, "1") == 0);
    }();
    return on;
}
// STRATA_LOOP_SKIP=detector: the prompt is always read with one pass (the detector reads decode windows only), with no
// threshold, no shadow units and nothing learned
static bool pf_always_one() {
    static const bool on = [] { const char* v = std::getenv("STRATA_LOOP_SKIP"); return v != nullptr && std::strcmp(v, "detector") == 0; }();
    return on;
}
static PfSkip pf_skip_env() {   // STRATA_LOOP_SKIP: off, measure, on; token (a per-row decode rule) reads as measure on the prompt, and the read says so
    static const PfSkip m = [] {
        const char* v = std::getenv("STRATA_LOOP_SKIP");
        // STRATA_LOOP_MORE does not switch the prompt's measurement on: more passes on the prompt are not built (see pf_more_env's note)
        if (v == nullptr || std::strcmp(v, "off") == 0) return PfSkip::kOff;
        if (std::strcmp(v, "on") == 0 || std::strcmp(v, "detector") == 0) return PfSkip::kOn;   // detector: see pf_always_one
        if (std::strcmp(v, "measure") == 0 || std::strcmp(v, "token") == 0) return PfSkip::kMeasure;
        return PfSkip::kOff;   // (an unknown value: verify.cpp's reader has already said so)
    }();
    return m;
}
static bool pf_skip_token() { const char* v = std::getenv("STRATA_LOOP_SKIP"); return v != nullptr && std::strcmp(v, "token") == 0; }
// STRATA_LOOP_SKIP_RISK, the one risk appetite (verify.cpp skip_risk: the same variable, the same default 0.1, valid 0 < r <= 1)
static double pf_risk() {
    static const double r = [] {
        const char* e = std::getenv("STRATA_LOOP_SKIP_RISK");
        if (e == nullptr || e[0] == '\0') return 0.1;
        char* end = nullptr;
        const double d = std::strtod(e, &end);
        return end == e || *end != '\0' || !(d > 0.0 && d <= 1.0) ? 0.1 : d;   // (verify.cpp's reader names an invalid value in the log)
    }();
    return r;
}
// The bound from measured changes: the risk share's quantile (verify.cpp skip_bound_of).  Taken by value: sorted here.
static double pf_bound_of(std::vector<double> v) {
    if (v.empty()) return NAN;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t) ((double) v.size() * pf_risk()))];
}
// A unit's summary of its rows' changes: the (1 - risk) quantile, so at most the risk share of the rows may lie above the threshold the unit is
// compared with, and a unit of fewer than 1 / risk rows is summarised by its largest row (one uncertain token keeps the pass).  A single uncertain
// token of a long segment does not decide it: the maximum of 100000 rows is set by the attention-sink token and the like, which would keep every
// segment on every pass.  A row with no energy (NaN) counts as infinitely changed: it keeps the pass.  NaN when no row was measured.
static double pf_summary(const float* v, int64_t n) {
    if (n <= 0) return NAN;
    std::vector<float> a((size_t) n);
    bool any = false;
    for (int64_t i = 0; i < n; ++i) {
        const float x = v[i];
        any = any || x == x;
        a[(size_t) i] = x == x ? x : INFINITY;
    }
    if (!any) return NAN;   // nothing measured (every row still holds the "not measured" NaN)
    const size_t k = std::min((size_t) n - 1, (size_t) ((double) n * (1.0 - pf_risk())));
    std::nth_element(a.begin(), a.begin() + (std::ptrdiff_t) k, a.end());
    return (double) a[k];
}
// The units measured before anything arms (verify.cpp kStepMinWindows: the median of fewer values moves with one unit).  A stated count, not tuned.
constexpr size_t kPfMinUnits = 16;
// The learner of the prompt read's pass choice.  One per Prefill (Impl): it persists over the reads of a serve, as decode's persists over windows.
struct PfLearn {
    bool inited = false, skip_on = false, more_on = false;
    int N = 0;
    unsigned long long every = 10;               // a shadow unit every `every` units: the share STRATA_LOOP_SKIP_RISK of them (ceil(1 / risk))
    std::vector<std::pair<double, double>> pairs;   // (entry change, pass-2 change) of each unit that ran pass 2: the skip's input
    std::vector<std::vector<double>> chg;        // [p]: pass p's change over the units that ran pass p (p >= 1)
    std::vector<size_t> chg_cached;
    std::vector<double> bound;                   // [p], p >= 1: pass p has settled when its change is at or below this (NaN: never)
    double theta0 = NAN, theta_cap = INFINITY, eps = NAN;
    size_t pairs_cached = 0;
    int vstate = -1;
    unsigned long long units = 0, below_theta = 0, shadows = 0, shadow_would = 0, shadow_viol = 0, tightened = 0, reads = 0;
    double viol_min = INFINITY;
    std::vector<unsigned long long> k_hist;      // [k]: units that ran k passes
    void init(bool skip, bool more, int passes) {
        if (inited) return;
        inited = true;
        skip_on = skip;
        more_on = more;
        N = passes;
        every = (unsigned long long) std::max(1.0, std::ceil(1.0 / pf_risk()));
        chg.assign((size_t) N, {});
        chg_cached.assign((size_t) N, 0);
        bound.assign((size_t) N, (double) NAN);
        k_hist.assign((size_t) N + 1, 0);
    }
    bool armed_skip() const { return skip_on && (pf_always_one() || theta0 == theta0); }
    bool armed_more() const {
        if (!more_on) return false;
        for (int p = 1; p < N - 1; ++p) if (bound[(size_t) p] == bound[(size_t) p]) return true;
        return false;
    }
    bool shadow_next() const { return !pf_always_one() && skip_on && every > 0 && (units % every) == every - 1; }
    // The cut before pass p (0-based, p >= 1) of a unit whose rows' summary of the previous pass's change is `sm`: stop (the passes p.. do not run)?
    // p == 1 is the skip button (the entry change below the threshold; never on a shadow unit), p >= 2 the more button (the pass before it settled).
    bool stop_at(int p, double sm, bool shadow) const {
        if (!(sm == sm)) return false;
        if (p == 1 && pf_always_one()) return skip_on;
        if (p == 1) return skip_on && !shadow && theta0 == theta0 && sm < theta0;
        return more_on && p - 1 < N - 1 && bound[(size_t) (p - 1)] == bound[(size_t) (p - 1)] && sm <= bound[(size_t) (p - 1)];
    }
    // One unit's step of the learner (verify.cpp seg_learn, over units).  krun: the passes the unit ran.  s1 / has1: the entry change summary.
    // s[p] / has[p]: pass p's change summary.  shadow: the unit was a shadow.
    void end_unit(int krun, bool shadow, bool has1, double s1, const std::vector<double>& s, const std::vector<char>& has) {
        namespace ol = strata::core::own_learn;
        if ((!skip_on && !more_on) || pf_always_one()) return;
        krun = std::max(1, std::min(krun, N));
        ++units;
        k_hist[(size_t) krun] += 1;
        if (skip_on && has1 && theta0 == theta0 && s1 < theta0) ++below_theta;   // what the rule would have skipped
        if (shadow) ++shadows;
        // the safety net: a shadow unit that the rule would have skipped, judged by the pass-2 change it really made
        if (skip_on && shadow && has1 && has.size() > 1 && has[1] != 0 && theta0 == theta0 && eps == eps && s1 < theta0) {
            ++shadow_would;
            if (s[1] > eps) {
                ++shadow_viol;
                viol_min = std::min(viol_min, s1);
            }
            const double r = pf_risk(), n = (double) shadow_would;
            const double limit = n * r + ol::kZ90 * std::sqrt(n * r * (1.0 - r));   // the most failures the risk allows, one-sided 90%
            if (shadow_would >= (unsigned long long) ol::kSampleMin && (double) shadow_viol > limit) {
                const double before = theta0;
                theta_cap = std::min(theta_cap, viol_min);
                theta0 = std::min(theta0, theta_cap);
                ++tightened;
                std::fprintf(stderr,
                             "STRATA_LOOP_SKIP on (prefill): skip bound tightened: of %llu shadow units the rule would have skipped, %llu left a pass-2 change above "
                             "the bound %.4g (more than the risk share %.4g allows); the entry threshold goes from %.4g to %.4g\n",
                             shadow_would, shadow_viol, eps, r, before, theta0);
                shadow_would = 0;
                shadow_viol = 0;
                viol_min = INFINITY;
            }
        }
        if (has1 && has.size() > 1 && has[1] != 0) pairs.push_back({s1, s[1]});
        for (int p = 1; p < N && (size_t) p < has.size(); ++p)
            if (has[(size_t) p] != 0 && s[(size_t) p] == s[(size_t) p]) chg[(size_t) p].push_back(s[(size_t) p]);
        if (skip_on && pairs.size() >= kPfMinUnits && pairs.size() >= pairs_cached + std::max<size_t>(1, pairs_cached / 8)) {
            pairs_cached = pairs.size();
            std::vector<double> later;
            for (const auto& q : pairs) later.push_back(q.second);
            eps = pf_bound_of(std::move(later));
            const ol::SkipVerdict v = ol::skip_verdict(pairs, eps);
            const int st = !v.found ? 0 : v.held_ok ? 2 : 1;
            theta0 = v.found && v.held_ok ? std::min(v.theta, theta_cap) : (double) NAN;
            if (st != vstate) {
                vstate = st;
                std::fprintf(stderr,
                             "STRATA_LOOP_SKIP on (prefill): %s (%zu units with a pass-2 change, bound %.4g, entry threshold %.4g, share of those below it %.4g)\n",
                             st == 0 ? "no entry threshold clears the training units: every unit runs pass 2"
                             : st == 1 ? "a threshold clears the training units, the held-out check is not met: every unit runs pass 2"
                                       : "the held-out check is met: units below the entry threshold skip pass 2",
                             pairs.size(), eps, v.theta, v.share);
            }
        }
        if (more_on)
            for (int p = 1; p < N - 1; ++p) {
                const std::vector<double>& c = chg[(size_t) p];
                if (c.size() < kPfMinUnits || c.size() < chg_cached[(size_t) p] + std::max<size_t>(1, chg_cached[(size_t) p] / 8)) continue;
                const bool first = chg_cached[(size_t) p] == 0;
                chg_cached[(size_t) p] = c.size();
                bound[(size_t) p] = pf_bound_of(c);
                if (first)
                    std::fprintf(stderr,
                                 "STRATA_LOOP_MORE on (prefill): pass %d settles at a change of %.4g or less (the %.4g quantile of %zu measured changes); pass %d "
                                 "runs only above it\n", p + 1, bound[(size_t) p], pf_risk(), c.size(), p + 2);
            }
    }
};
// The deciles 10% .. 90% of the rows measured (the decode report's style), and the share below the four cuts
static void pf_print_rows(const char* what, const float* v, int64_t n) {
    std::vector<double> a;
    a.reserve((size_t) n);
    for (int64_t i = 0; i < n; ++i) if (v[i] == v[i]) a.push_back((double) v[i]);
    if (a.empty()) {
        std::fprintf(stderr, "STRATA_LOOP_SKIP measure (prefill): %s: no rows measured\n", what);
        return;
    }
    std::sort(a.begin(), a.end());
    std::fprintf(stderr, "STRATA_LOOP_SKIP measure (prefill): %s, %zu rows, deciles", what, a.size());
    for (int d = 1; d <= 9; ++d) std::fprintf(stderr, " %.4g", a[std::min(a.size() - 1, a.size() * (size_t) d / 10)]);
    static const double cuts[4] = {0.01, 0.02, 0.05, 0.1};
    std::fprintf(stderr, "; share of rows below 0.01 %.4g, 0.02 %.4g, 0.05 %.4g, 0.1 %.4g\n",
                 (double) (std::lower_bound(a.begin(), a.end(), cuts[0]) - a.begin()) / (double) a.size(),
                 (double) (std::lower_bound(a.begin(), a.end(), cuts[1]) - a.begin()) / (double) a.size(),
                 (double) (std::lower_bound(a.begin(), a.end(), cuts[2]) - a.begin()) / (double) a.size(),
                 (double) (std::lower_bound(a.begin(), a.end(), cuts[3]) - a.begin()) / (double) a.size());
}
// One read's pass-choice state (run_impl): what is measured, retained and decided.  Declared at the top of run_impl, configured once the read's path
// (layer-major or chunk-major) and its admission are known, freed with the read.
struct PfRun {
    bool on = false;          // rows are measured (STRATA_LOOP_SKIP measure/on, or STRATA_LOOP_MORE on)
    bool decide = false;      // units may stop passes (skip or more on)
    bool want_retain = false; // layer-major: the read could stop a unit, so the last run pass's K/V rows are kept for the fill (admission below)
    bool retain = false;      // the rows are kept (a stop may be taken)
    bool lm = false;          // layer-major read: the unit is the whole read; chunk-major: one chunk
    int N = 0;
    int64_t rows = 0;         // tokens of this read
    float* chg = nullptr;     // pinned [N][rows]: the row's change at the end of pass j (NaN: not measured)
    float* ret = nullptr;     // pinned [nq][ret_rows][kKvW + kKvW + idx]: the last run pass's K, V (as the append consumed them) and indexer key rows
    int64_t ret_rows = 0, idx_w = 0;
    std::vector<int64_t> core_q;                     // the core's QSA layers, in order
    std::vector<std::vector<int64_t>> qslot;         // [core QSA index][pass]: the K/V state slot of that layer's visit in that pass
    std::vector<int64_t> core_g;                     // the core's GDN layers, in order
    std::vector<std::vector<int64_t>> gslot;         // [core GDN index][pass]: the GDN state slot
    bool shadow = false;
    int krun = 0;             // passes the unit ran (N unless it stopped)
    unsigned long long units_read = 0;               // units decided in this read, and how many stopped at each cut (log)
    std::vector<unsigned long long> k_read;
    bool approx_said = false;
    int64_t qrank(int64_t layer) const {
        for (size_t i = 0; i < core_q.size(); ++i) if (core_q[i] == layer) return (int64_t) i;
        return -1;
    }
    ~PfRun() {
        if (chg) cudaFreeHost(chg);
        if (ret) cudaFreeHost(ret);
    }
};
// the approximation a stopped unit leaves, printed once per process the first time one stops (docs 9.14)
static void pf_say_approximation() {
    static bool said = false;
    if (said) return;
    said = true;
    std::fprintf(stderr, "strata loop pass choice (prefill): a unit that stops after k passes gives the passes it did not run the state they would have "
                         "stored, approximately: a QSA layer's K and V rows (and the indexer's key rows) are the last run pass's, appended to the later "
                         "passes' slots through the same kernels at the same cells (exact for those rows); a GDN layer's conv history and recurrent state in "
                         "the later passes' slots are COPIES of the last run pass's state after the unit (the slot's own earlier history is replaced: the "
                         "recurrence cannot be advanced without that pass's inputs, which are too large to keep for a prompt)\n");
}

struct Prefill::Impl {
    PfLearn pf_learn;   // the prompt read's pass choice (own sample sets and thresholds: never decode's)
    // a looped layer-major read in segments (Prefill::run): while set, run_impl returns at the pinned-RAM admission instead of falling back to the
    // chunk-major loop, and says so in lm_ram_short (nothing has run at that point, so the caller retries a shorter segment)
    bool lm_seg_probe = false;
    bool lm_ram_short = false;
    LoopRecLoan lrec_loan;   // --loop-adapter: the pass-1 record's slices of the prompt loan (carve; take_loop_rec): orig, sub, reuse, rec
    LoopRec lrec;   // --loop-adapter, loop types 1-4 (allocated when a chunk runs under the adapter)
    int64_t peer_missing_bytes = 0;   // set_peer's first failing allocation: how far it was past the free memory (see peer_missing_mib)
    const core::WeightTable* wt = nullptr;
    const core::ModelGeometry* g = nullptr;
    core::SessionState* ss = nullptr;
    core::ExpertSource* src = nullptr;
    const core::ExpertCache* cache = nullptr;
    const int32_t* host_res = nullptr;
    int64_t T = 0, T_max = 0;
    bool borrowed = false, borrow_spill = false;
    cudaStream_t cs = nullptr, copy = nullptr;
    Gemm gemm;
    std::vector<void*> owned;
    // chunk buffers
    float *emb = nullptr, *R = nullptr, *xn = nullptr, *lo = nullptr, *gated = nullptr, *inj = nullptr;
    float *inj_nx = nullptr;   // STRATA_PF_HC_FOLD only: the write-folded inject of the next half (swapped with inj)
    float *R_anchor = nullptr, *R_mprev = nullptr, *R_m0 = nullptr;   // Looped adapter residual checkpoints
    float* grs = nullptr;                    // F-1: the hyper-connection read's row scales (T x 4)
    uint16_t *xn16 = nullptr, *lo16 = nullptr;
    float* mixed = nullptr;
    uint16_t *mixed_bf = nullptr, *mixed_h = nullptr;
    float* mix_inj = nullptr;                       // MIXPART only: the mixing half's inject, saved before its write (m.bo is read in place)
    uint16_t* mix_part16 = nullptr;                 // MIXPART only: the mixing half's share of this layer's MoE input (bf16)
    bool mix_done = false;                          // MIXPART: this layer's share was formed (false: refused, or not asked)
    float* attnw = nullptr;                         // ATTNW only: the attention window probabilities of the chunk, T x M (set in carve when on)
    bool attnw_done = false;                        // ATTNW: this layer's attention window was recorded (set by its attention half, read by its MoE half's trace)
    bool f16_io = false;   // HIP, STRATA_HIP_PROMPT_F16=1: this stage's 16-bit GEMMs run FP16 in and out (set in init)
    bool xn_f16 = false;   // Turing, BF16 on FP16 tensor cores: xn16 written as the FP16 values the GEMM would convert
    uint16_t *xn16_lo = nullptr, *lo16_lo = nullptr, *mixed_bf_lo = nullptr;   // bf16x2(): the BF16 GEMMs' low parts
    float* bo = nullptr;
    // GDN
    float *qkv = nullptr, *z = nullptr, *ab = nullptr, *gate = nullptr, *beta = nullptr, *hbuf = nullptr, *y = nullptr;
    uint16_t* y_h = nullptr;
    // QSA
    float *Kc = nullptr, *Vc = nullptr, *Qf = nullptr, *q = nullptr, *idx_raw = nullptr, *q_idx = nullptr, *attn = nullptr;
    uint16_t* attn_h = nullptr;
    int32_t* steps_dev = nullptr;
    std::vector<int32_t> steps_host;
    PinnedUpload steps_up;
    int32_t* sel_ids = nullptr;
    float* sel_scores = nullptr;          // [sel_batch, max_blocks]
    int64_t sel_batch = 256, max_blocks = 0;
    float* attn_scratch = nullptr;
    int64_t attn_batch = 32, cap = 0;
    // MoE
    float *logits = nullptr, *w = nullptr, *GU = nullptr, *Dm = nullptr, *sgate = nullptr, *sup = nullptr,
          *shared = nullptr, *sg = nullptr;
    int32_t *ids = nullptr, *slot_dev = nullptr, *src_dev = nullptr;
    uint16_t *Xs = nullptr, *Hh = nullptr, *sh_h = nullptr;
    // step 2b (MMQ): the activations quantized per layer, H in FP32 and its group's quantized rows, the identity
    // row map, the group bounds, the group buffers of gathered experts
    void *Xq = nullptr, *Hq = nullptr;
    float* H = nullptr;
    int32_t *ids_identity = nullptr, *bounds_dev = nullptr;
    uint8_t *grp_gu = nullptr, *grp_d = nullptr;
    float *Xscale = nullptr, *Hscale = nullptr, *grp_tail = nullptr;   // NVFP4: activation scales, expert tails
    float* row_sd = nullptr;          // NVFP4 in MMQ: each Dm row's s_down, applied by the combine as it reads the row
    std::vector<int32_t> bounds_host;
    std::unique_ptr<mmq::Context> mmq_ctx;
    std::vector<int32_t> ids_host, slot_host, src_host, cnt, off;
    // set_cpu_pool: a small chunk's CPU experts. The layer's MoE input (T x N, from `mixed`), the rows the pool writes
    // (Dm's tail, in Dm's row order), ones for row_sd (the CPU's rows carry s_down already), all pinned; and the
    // pool's per-token activations and jobs.
    float *cpu_x = nullptr, *cpu_rows = nullptr, *cpu_ones = nullptr;
    size_t cpu_x_n = 0, cpu_rows_n = 0, cpu_ones_n = 0;
    bool cpu_dead = false;   // a pinned buffer of the share could not be had (host memory is short): the GPU does it all
    std::vector<uint8_t> cpu_nact;
    std::vector<kernels::cpu::ActQ> cpu_actq;   // a Q2_0 layer's activations (the pool's Q2_0 kernels read ActQ)
    std::vector<kernels::cpu::ExpertJobMulti> cpu_jobs;
    // the measured share: running means of the CPU's ms per expert and the GPU's per streamed expert, and the share
    // they balance at (cpu_share_env)
    double cpu_c_ms = 0, cpu_g_ms = 0, cpu_share_now = 0.5;
    cudaEvent_t cpu_ev[2] = {};   // the GPU's expert work of the last CPU-sharing layer, read once the stream is done
    bool cpu_pend = false;
    double pend_cpu_ms = 0;
    int64_t pend_n_cpu = 0, pend_n_gpu = 0;
    // ... and whether sharing pays at all (auto): an eligible layer's wall time per non-resident expert, from before
    // its routing sync to its combine (CUDA events, two sets: a layer's start is recorded before the last one's is
    // read); two adjacent layers of the two arms give a ratio (with / without), and the median of the last
    // CPU_RATIOS decides.  Layers differ up to 8x in that cost, the same in every run, which is why adjacent layers
    // are compared rather than a running mean per arm.
    static constexpr int CPU_RATIOS = 5;
    int64_t cpu_layers = 0;   // the eligible layers so far (the arms' schedule)
    int64_t cpu_first_l = -1;   // the model's first eligible layer: 2x the others' cost in both arms, never read
    cudaEvent_t cpu_wall[4] = {};
    int pend_wall = 0, pend_set = 0, pend_l = 0;   // pend_wall 1: the last eligible layer ran without the share, 2: with
    int64_t pend_wall_n = 0;
    int last_arm = 0, last_l = 0;
    double last_w = 0;
    double cpu_ratio[CPU_RATIOS] = {};
    int cpu_nratio = 0;
    bool cpu_gate = false;   // the median ratio is below 1: the layers that share are the cheaper ones
    // The grouping tables in mapped pinned memory, [ids | slot | src] of T_max * K each, then the MMQ bounds: kernels
    // read and write them in place.  A cudaMemcpyAsync of them queues behind the expert blobs the copy stream already
    // holds (up to `ring` of them, ~70 us each), and the GPU idles meanwhile - measured 4.2 s of a 128K prompt's
    // 70 s at the default ring, 0.7 s with a 16-slot one.  STRATA_GROUP_COPY=1: the copies (the A/B arm).
    int32_t* grp_host = nullptr;
    int32_t* grp_dev = nullptr;          // its device alias
    size_t grp_n = 0, grp_tk = 0;        // int32s allocated; T_max * K (the offset of slot, and of src past it)
    uint16_t* dq_gu[DQ] = {};
    uint16_t* dq_d[DQ] = {};
    // latent-experts branch: a latent pack's prompt path (D over the chunk -> the experts at the latent width -> U into the rows the combine reads)
    float *lat_xl32 = nullptr, *lat_yl = nullptr;
    uint16_t *lat_xl16 = nullptr, *lat_dqd = nullptr;
    uint16_t *lat_yl16 = nullptr, *lat_yg16 = nullptr;   // the latent rows as f16 (expert order), and regrouped by group: the per-group U GEMMs' input
    int32_t *lat_perm = nullptr, *lat_slot2 = nullptr;   // group position -> expert-order row; (token, k) -> its group-order row (the combine's slot table)
    uint8_t* stage_dev[RING_MAX] = {};
    int ring = STAGE;                        // the slots of this layout's ring (ring_slots)
    // this layout's GU, H and Xq are the fused path's (moe_bufs' `fused`), so a layer that runs MMQ or the FP16 path may
    // only write stream_all_min() - 1 of its rows into them; fused_layout() keeps the two in step (#583, #954)
    bool fused_bufs = false;
    std::unique_ptr<Stager> stager;          // the unpinned experts' host copies (step 4)
    cudaEvent_t copied[RING_MAX] = {}, used[RING_MAX] = {};
    bool stage_live[RING_MAX] = {};
    // the event that releases each ring slot: its own `used`, or - when an MMQ group is gathered in one launch - the
    // `used` of the last slot gathered with it, recorded once for all of them (a later record only waits longer)
    int used_of[RING_MAX] = {};
    // PLE
    float* ple_emb = nullptr;
    std::vector<float> ple_pageable[2];      // the fallback when no more RAM can be pinned
    float* ple_emb_host[2] = {};             // pinned, double-buffered: the next chunk's rows are read while this
    cudaEvent_t ple_copied[2] = {};          // one runs; the event marks that buffer's upload done
    std::vector<uint32_t> ple_rows[2];
    float* ple_norm = nullptr;
    uint8_t* region = nullptr;               // the attention/MoE scratch region (idle while the PLE block runs)
    uint64_t region_bytes = 0;
    uint8_t* lm_map = nullptr;               // the layer-major expert map, a slice of the borrowed loan (carve); null: cudaMalloc
    uint64_t lm_map_bytes = 0;
    uint8_t* lm_dev = nullptr;               // the loan's tail after carve: the layer-major residual state's device bytes (256-aligned)
    uint64_t lm_dev_bytes = 0;               // (null / 0: no remainder - an owned layout, a spilled loan, or nothing left)
    PrefillStats* stats = nullptr;
    // KV streaming: one layer's whole K/V, staged from the host copy per layer and chunk (identity layout)
    strata::kernels::KvHostPools stage;
    int32_t* ident_table = nullptr;
    cudaStream_t kv_copy = nullptr;
    cudaEvent_t kv_released = nullptr, kv_ready = nullptr;
    // layer split: the device, and the hand-off to the next stage (two pinned chunk buffers, used in turn)
    int device = -1;
    float* hand[2] = {};
    float* hand_mp[2] = {};               // a cyclic split: the m_prev rows relayed beside them (set_cyclic)
    int64_t hand_rows = 0;                // the rows each hand-off buffer holds
    // STRATA_HANDOFF_PIPE: per hand-off buffer, "the chunk's work is done" and one "landed" event per piece
    int hand_pieces = 0;
    cudaEvent_t hand_done[2] = {};
    cudaEvent_t hand_ev[2][kHandPiecesMax] = {};
    std::unique_ptr<HandWorker> hand_worker;   // STRATA_HANDOFF_PIPE: the next stage's chunks' thread (lazily)
    // C-4: the chunk's token ids on the device, for one batched embedding gather
    int32_t* tok_dev = nullptr;
    std::vector<int32_t> tok_host;
    PinnedUpload tok_up;
    core::PinnedRing up_ring;                // #1996: every other upload of the prompt path whose host side is pageable
    std::unique_ptr<PeerPrefill> pp;         // multi-GPU: the peer GPU's expert share (set_peer)
    // layer split: the next stage's GPU as a stream-only peer (set_stage_helper); its buffers are that stage's own
    // prompt buffers, bound per prompt, and it takes the place of `pp` for a run it helps
    std::unique_ptr<PeerPrefill> help_pp;
};

namespace {
// the staging pool of a streamed session: every page of one layer (same sequence in init and bytes_needed)
// STRATA_KV_STAGE_OWN (A/B only): the staging pool gets its own allocation instead of borrowed expert slots, so a
// streamed run lends the prompt path exactly the slots a resident one does (a lent expert runs on the CPU, which
// rounds differently: without this an A/B compares two expert placements as well as two KV placements)
bool stage_own() { static const bool v = std::getenv("STRATA_KV_STAGE_OWN") != nullptr; return v; }
void take_stage(Alloc& o_borrowed, const core::SessionState& ss, const strata::kernels::QsaShapes& s,
                strata::kernels::KvHostPools& st, bool& ok) {
    const core::QsaState& q0 = ss.qsa_states[ss.qsa_primary()];
    if (q0.kv_mode != 1) return;
    if (stage_own() && o_borrowed.count_only) return;
    Alloc own;
    own.owned = o_borrowed.owned;
    Alloc& o = stage_own() ? own : o_borrowed;
    const size_t rows = (size_t) q0.n_pages * s.n_head_kv * s.page_size;
    if (q0.kv_hybrid) {   // K8V4: the three runs of kKvHybrid; pools_of() then reads as the hybrid pools (mode 3)
        st.k_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.k_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
        st.v_q4 = o.take<uint8_t>(rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_q4) {
        st.k_q4 = o.take<uint8_t>(rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
        st.v_q4 = o.take<uint8_t>(rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_int8) {
        st.k_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.v_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.k_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
        st.v_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
    } else {
        st.k_pool = o.take<uint16_t>(rows * s.head_dim, ok);
        st.v_pool = o.take<uint16_t>(rows * s.head_dim, ok);
    }
}
strata::kernels::QsaAttnPools pools_of(const strata::kernels::KvHostPools& h, const int32_t* table) {
    strata::kernels::QsaAttnPools p;
    p.k_pool = h.k_pool; p.v_pool = h.v_pool; p.k_q = h.k_q; p.v_q = h.v_q; p.k_scale = h.k_scale; p.v_scale = h.v_scale;
    p.k_q4 = h.k_q4; p.v_q4 = h.v_q4;
    p.page_table = table;
    return p;
}
}  // namespace

Prefill::Prefill() : impl_(new Impl) {}
Prefill::~Prefill() { release(); }

void Prefill::reset() {
    release();
    impl_.reset(new Impl);
    stats_ = PrefillStats{};
}

void Prefill::release() {
    if (!impl_) return;
    impl_->hand_worker.reset();   // idle here (run drains the chain before it returns); joins its thread
    if (impl_->cs) cudaStreamSynchronize(impl_->cs);
    if (impl_->copy) cudaStreamSynchronize(impl_->copy);
    if (impl_->kv_copy) cudaStreamSynchronize(impl_->kv_copy);
    for (int i = 0; i < RING_MAX; ++i) {
        if (impl_->copied[i]) cudaEventDestroy(impl_->copied[i]);
        if (impl_->used[i]) cudaEventDestroy(impl_->used[i]);
    }
    for (int b = 0; b < 2; ++b) {
        if (impl_->hand[b]) cudaFreeHost(impl_->hand[b]);
        if (impl_->hand_mp[b]) cudaFreeHost(impl_->hand_mp[b]);
        if (impl_->hand_done[b]) cudaEventDestroy(impl_->hand_done[b]);
        for (cudaEvent_t& e : impl_->hand_ev[b])
            if (e) cudaEventDestroy(e);
        if (impl_->ple_copied[b]) cudaEventDestroy(impl_->ple_copied[b]);
        if (impl_->ple_emb_host[b] && impl_->ple_pageable[b].empty()) cudaFreeHost(impl_->ple_emb_host[b]);
    }
    if (impl_->copy) cudaStreamDestroy(impl_->copy);
    if (impl_->kv_copy) cudaStreamDestroy(impl_->kv_copy);
    if (impl_->kv_released) cudaEventDestroy(impl_->kv_released);
    if (impl_->kv_ready) cudaEventDestroy(impl_->kv_ready);
    if (impl_->grp_host) cudaFreeHost(impl_->grp_host);
    impl_->steps_up.release();
    impl_->tok_up.release();
    impl_->up_ring.release();
    for (float* p : {impl_->cpu_x, impl_->cpu_rows, impl_->cpu_ones})
        if (p) cudaFreeHost(p);
    for (cudaEvent_t e : impl_->cpu_ev)
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : impl_->cpu_wall)
        if (e) cudaEventDestroy(e);
    for (void* p : impl_->owned) cudaFree(p);
}

namespace {
constexpr int64_t GEMM_SCRATCH = 32ll << 20;        // FP16 elements for the largest dequantized dense weight
constexpr size_t GEMM_WS = 32u << 20;               // cuBLAS workspace

// THE ATTENTION HALF AND THE MoE HALF SHARE THEIR BUFFERS.  A layer runs its attention (GDN or QSA), writes it back
// into the residual, and only then its MoE, so the three sets of scratch are never live at once: one region the size
// of the largest holds them all.  That is ~260 KB of the ~680 KB a prompt token cost - which is what lets a chunk
// grow (every expert is streamed once per chunk, so a bigger chunk streams fewer bytes per token).  The sizes are
// counted with the same `take` sequence `init` uses; a mismatch makes `init` fail with "do not fit", never overlap.
uint64_t gdn_set_bytes(size_t T, const Dims& d) {
    const int64_t C = d.CONV, ZV = d.ZV, HV = d.HV;
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * C, ok); a.take<float>(T * ZV, ok); a.take<float>(T * 2 * HV, ok); a.take<float>(T * HV, ok);
    a.take<float>(T * HV, ok); a.take<float>(T * C, ok); a.take<float>(T * ZV, ok);
    a.take<uint16_t>(T * (ZV + (pf_pad() ? ZV_PAD : 0)), ok);
    return a.used;
}
uint64_t qsa_set_bytes(size_t T, int64_t cap, int64_t max_blocks, int64_t sel_batch, int64_t attn_batch,
                       const strata::kernels::QsaShapes& s, const Dims& d) {
    const int64_t KVW = d.KV, QFULL = d.QFULL, QW = d.QW, IDXK = d.IDXK, IDXQ = d.IDXQ;
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * KVW, ok); a.take<float>(T * KVW, ok); a.take<float>(T * QFULL, ok); a.take<float>(T * QW, ok);
    a.take<float>(T * IDXK, ok); a.take<float>(T * IDXQ, ok); a.take<float>(T * QW, ok);
    a.take<uint16_t>(T * (QW + (pf_pad() ? ZV_PAD : 0)), ok);
    a.take<int32_t>(T * (size_t) cap, ok);
    a.take<float>((size_t) sel_batch * (size_t) max_blocks, ok);
    a.take<float>((size_t) attn_batch * strata::kernels::qsa_decode_attn_scratch_floats(cap, s), ok);
    return a.used;
}
// Step 2b: which layers' experts go through MMQ (both weight types covered; the Strata Q2_0 pack always - its blob
// is converted to GGUF Q2_0 blocks on the gather), whether any layer keeps the FP16 path (IQ1_M), and the largest
// gate/up and down matrices a group buffer slot holds.  STRATA_PREFILL_MMQ=0: the FP16 path everywhere (the A/B).
constexpr int MMQ_GROUP = 16;                  // experts per MMQ launch (the gather is per expert, as blobs arrive)
// MMQ reads up to one 256-value tile past a matrix's last row when the row length is not a multiple of it (the down
// product: 640 values).  Those bytes meet zero activations, which is harmless only if they decode to finite numbers -
// llama.cpp zero-pads after every tensor, and so does a group buffer: this many zeroed bytes follow its last expert.
constexpr size_t MMQ_TAIL = 4096;
// The MMQ row table (`ids_identity`, T*K rows) is read past its end by llama.cpp's stream-k fixup, which loads a whole
// J-column tile of ids before it compares the tile with the expert's rows (see mmq_ids_margin.hpp: the margin follows the
// backend's tile bound).  An expert takes at most one row per token, so max_rows <= T.  Without the slack the table is an
// exact-sized cudaMalloc that can end a 2 MiB page, and the over-read faults at the next one (Xid 31 FAULT_PDE, "prefill
// copy_i32: an illegal memory access" on a long prompt).  The one size used by carve, bytes_needed_impl and the places that
// write the identity (bind_stage_helper, run_impl, lm_run).  0: the size overflows (carve fails).
// (Upstream Strata f225844d1, PR #5108, ported by hand: our tree's other sites are unchanged.)
size_t mmq_ids_rows(size_t T, int64_t K) {
    if (T > (size_t) INT64_MAX / (size_t) K) return 0;
    return (size_t) mmq::mmq_ids_table_rows((uint64_t) (T * (size_t) K), (uint64_t) T);
}
struct MmqPlan {
    bool any = false, fallback = true;
    std::vector<char> layer;                   // per layer: MMQ
    std::vector<char> fo;                      // per layer: no MMQ here but the native fused kernels cover its formats
                                               // (gfx11: UD-Q4_K_XL's Q4_K / Q5_K and Q5_1 / Q8_0 experts, STRATA_PF_FUSED=1)
    size_t gu_max = 0, d_max = 0;
    // STRATA_MMQ_DIRECT=1: per layer, whether resident experts are read in their cache slots (pointer-table MMQ),
    // and the bytes the down product reads past its matrix there (zeroed in the slot's guard before each group)
    std::vector<char> direct;
    std::vector<uint32_t> d_over;
    // STRATA_MMQ_GROUP_SORT=1 (without STRATA_MMQ_RESIDENT_SORT_NE): per MMQ layer, whether both products' 16-expert
    // launches run whole tiles on every visible GPU (mmq::whole_tiles), so its full groups may be taken in row-count order
    std::vector<char> group_sort;
};
const MmqPlan& mmq_plan(const Dims& d) {
    // built once per process: one model geometry per process (a second one would read this plan)
    static const MmqPlan plan = [&d] {
        MmqPlan p;
        const int64_t N = d.N, FF = d.FF;
        const auto& lay = strata::kernels::cpu::expert_layout();
        const char* env = std::getenv("STRATA_PREFILL_MMQ");
        const bool on = mmq::built() && (env == nullptr || std::atoi(env) != 0);
        const int64_t layers = lay.native ? (int64_t) lay.fmt.size() : lay.n_layers;
        p.layer.assign((size_t) std::max<int64_t>(layers, 0), 0);
        p.fo.assign(p.layer.size(), 0);
        p.fallback = !on || layers <= 0 || lay.latent;   // a latent pack keeps the fp16 buffers: a layer MMQ does not cover (or STRATA_PREFILL_NVFP4=fp16) runs there
        const int64_t kin_w = lay.latent ? lay.expert_embd : (int64_t) N;   // the experts' input / output width
        for (int64_t l = 0; on && l < layers; ++l) {
            const int gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42, dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
            // STRATA_PF_FUSED_Q4=1 (Qwen4's shape): a layer the native kernels take runs them, not MMQ (the same plan entry as
            // a layer MMQ does not fit, below); every other layer keeps MMQ
            const bool q4_fused = lay.native && fused::native_q4_shape() && fused::native_supported(gt, dt);
            // #420: a tile on every GPU for these shapes (gate+up: 2 * FF rows, down: N rows), else the FP16 path
            if (q4_fused || !mmq::fits(gt, 2 * FF) || !mmq::fits(dt, kin_w)) {
                p.fallback = true;
                // the fused path's buffers (Xq, H) exist for it; a chunk it does not take (a small one) keeps the FP16 path
                if (on && lay.native && fused::native_supported(gt, dt)) { p.fo[(size_t) l] = 1; p.any = true; }
                continue;
            }
            p.layer[(size_t) l] = 1;
            p.any = true;
            p.gu_max = std::max(p.gu_max, mmq::matrix_bytes(gt, 2 * FF, kin_w));
            p.d_max = std::max(p.d_max, mmq::matrix_bytes(dt, kin_w, FF));
        }
        // STRATA_MMQ_DIRECT=1: a native layer's resident experts are read in place when the pointer-table MMQ covers
        // both products, gate/up reads nothing past its matrix, the down over-read fits the slot guard, and the blob
        // is exactly [gate | up | down] in MMQ's matrix sizes (the bytes a gather would copy)
        p.direct.assign(p.layer.size(), 0);
        p.d_over.assign(p.layer.size(), 0);
        if (on && lay.native && mmq::direct_mode() == 1) {
            int64_t nd = 0;
            for (int64_t l = 0; l < layers; ++l) {
                if (!p.layer[(size_t) l]) continue;
                const auto& f = lay.fmt[(size_t) l];
                const int gt = f.gu_type, dt = f.d_type;
                if (!mmq::tab_fits(gt, 2 * FF) || !mmq::tab_fits(dt, N)) continue;
                if (mmq::overread_bytes(gt, N) != 0 || mmq::overread_bytes(dt, FF) > mmq::kSlotGuard) continue;
                if (f.up_off != mmq::matrix_bytes(gt, 2 * FF, N) / 2 || f.down_off != 2 * f.up_off) continue;
                if (mmq::matrix_bytes(dt, N, FF) != f.bytes - f.down_off) continue;
                p.direct[(size_t) l] = 1;
                p.d_over[(size_t) l] = (uint32_t) mmq::overread_bytes(dt, FF);
                ++nd;
            }
            std::fprintf(stderr, "strata: prompt MMQ reads resident experts in place (STRATA_MMQ_DIRECT=1): %lld of %lld "
                                 "layers\n", (long long) nd, (long long) layers);
        }
        // the verdict depends only on the layer's formats and the visible GPUs: taken once here, not per chunk
        p.group_sort.assign(p.layer.size(), 0);
        if (on && detail::mmq_group_sort_requested() && !detail::mmq_resident_sort_requested()) {
            int64_t ns = 0;
            for (int64_t l = 0; l < layers; ++l) {
                if (!p.layer[(size_t) l]) continue;
                const int gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42, dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
                p.group_sort[(size_t) l] = mmq::whole_tiles(gt, 2 * FF, MMQ_GROUP) && mmq::whole_tiles(dt, N, MMQ_GROUP);
                ns += p.group_sort[(size_t) l];
            }
            std::fprintf(stderr, "strata: prompt MMQ sorts the full expert groups (STRATA_MMQ_GROUP_SORT=1): %lld of %lld "
                                 "layers\n", (long long) ns, (long long) layers);
        }
        return p;
    }();
    return plan;
}
// #136 P3: a layout whose chunks run the fused experts (STRATA_PF_FUSED=1, the Q2_0 pack, a streamed chunk of
// stream_all_min() tokens or more).  Its GU, H and Xq hold only the fused path's grouping tables, int8 H and per-token
// int8 activations, and Hq nothing: ~100 KB a token less than MMQ's FP32 GU / H and per-slot q8_1 rows, which is what
// lets a bigger chunk or ring fit in the slots the prompt path borrows.  A last chunk below stream_all_min() still runs
// MMQ in the same buffers, so each keeps MMQ's size for stream_all_min() - 1 tokens.  `src`: the layout streams experts
// (Prefill::init got an ExpertSource; without one no chunk takes the streamed walk, so no chunk is fused).
bool fused_layout(size_t T, bool src, const Dims& d) {
    return src && fused_ring() && mmq_plan(d).any && ring_slots(T) > STAGE && (int64_t) T >= stream_all_min();
}
// The MoE buffers MMQ and the fused path share: GU and H in floats, Xq and Hq in bytes.  Without `fused` (the
// default): MMQ's, for T tokens.
struct MoeBufs { size_t gu, h, xq, hq; };
MoeBufs moe_bufs(size_t T, const Dims& d, int64_t n_expert, bool fused) {
    const int64_t K = d.K, N = d.N, FF = d.FF;
    if (!fused) return {T * K * 2 * FF, T * K * FF, mmq::q8_bytes((int64_t) (T * K), N), mmq::q8_bytes((int64_t) (T * K), FF)};
    const size_t ts = (size_t) std::min<int64_t>((int64_t) T, stream_all_min() - 1);   // MMQ's last small chunk
    return {std::max<size_t>(ts * K * 2 * FF, (fused::group_bytes((int64_t) (T * K), (int) n_expert) + 3) / 4),
            std::max<size_t>(ts * K * FF, (fused::act_bytes((int64_t) (T * K), FF) + 3) / 4),
            std::max(mmq::q8_bytes((int64_t) (ts * K), N), fused::act_bytes((int64_t) T, N)),
            mmq::q8_bytes((int64_t) (ts * K), FF)};
}
uint64_t moe_set_bytes(size_t T, const Dims& d, int64_t n_expert, bool fused) {
    const int64_t K = d.K, N = d.N, FF = d.FF, FFS = d.FF_SHEXP;
    const MmqPlan& mp = mmq_plan(d);
    const MoeBufs mb = moe_bufs(T, d, n_expert, fused);
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * n_expert, ok); a.take<float>(T * K, ok); a.take<int32_t>(T * K, ok); a.take<int32_t>(T * K, ok);
    a.take<int32_t>(T * K, ok);
    if (mp.fallback) a.take<uint16_t>(T * K * N, ok);
    a.take<float>(mb.gu, ok);
    if (mp.fallback) a.take<uint16_t>(T * K * FF, ok);
    a.take<float>(T * K * N, ok); a.take<float>(T * FFS, ok);
    a.take<float>(T * FFS, ok); a.take<uint16_t>(T * FFS, ok); a.take<float>(T * N, ok); a.take<float>(T, ok);
    if (const auto& ly = strata::kernels::cpu::expert_layout(); ly.latent) {   // latent-experts branch: the latent prompt path's chunk buffers
        const size_t G = (size_t) core::latent_shared_info().groups, EL = (size_t) ly.expert_embd;
        a.take<float>(T * G * EL, ok); a.take<uint16_t>(T * G * EL, ok); a.take<float>(T * K * EL, ok);
        a.take<uint16_t>(T * K * EL, ok); a.take<uint16_t>(T * K * EL, ok); a.take<int32_t>(T * K, ok); a.take<int32_t>(T * K, ok);
    }
    if (mp.any) {
        a.take<uint8_t>(mb.xq, ok);
        a.take<float>(mb.h, ok);
        a.take<uint8_t>(mb.hq, ok);
        a.take<float>(T * K, ok); a.take<float>(T * K, ok); a.take<float>(MMQ_GROUP * 4, ok);
        a.take<float>(T * K, ok);
    }
    return a.used;
}
}

bool Prefill::init(const core::WeightTable& wt, const core::ModelGeometry& g, core::SessionState& ss,
                   core::ExpertSource* src, const core::ExpertCache* cache, const int32_t* host_res, int64_t chunk,
                   void* stream, std::string& err, void* borrow, uint64_t borrow_bytes, bool borrow_spill) {
    Impl& m = *impl_;
    const Dims dm = dims_of(g);
    const int64_t N = dm.N, HC = dm.HC, D = dm.D, LR = dm.LR, K = dm.K;
    g_lm_geometry = g;   // the layer-major sizing helpers without a geometry argument read it (see layer_major_host_bytes)
#if defined(STRATA_GPU_METAL)
    (void) wt; (void) src; (void) cache; (void) host_res; (void) stream; (void) borrow;
    (void) borrow_bytes;
    m.T = chunk > 0 ? chunk : 1;
    return strata::metal_engine::window_ensure(g, ss, ss.qsa_states[ss.qsa_primary()].max_cells, err);
#endif
    m.wt = &wt; m.g = &g; m.ss = &ss; m.src = src; m.cache = cache; m.host_res = host_res;
    m.T = chunk; m.cs = (cudaStream_t) stream; m.stats = &stats_;
    // N, LR, HV, CONV and K (the experts a token) come from the geometry now (the kernels take them).  The compile-time limits
    // left: the hyper-connection count 4 and the residual tile sizes (N <= 2560, hc_lr <= 320).  The loop tables (the pass-1
    // record, LoopPick) are still laid out ten experts a token: a loop on another K refuses in run_impl.
    if (g.hc != 4 || g.n_expert < 1 || ss.k != K) {   // 4: the kernels' compiled-in hyper-connection count
        err = "prefill: geometry differs from the artifact's"; return false;
    }
    if (N < 1 || N > 2560 || LR < 1 || LR > 320) {
        err = "prefill: residual width " + std::to_string((long long) N) + " / hc_lr " + std::to_string((long long) LR) +
              " outside the kernels' tile sizes (2560 / 320 at most)";
        return false;
    }
    cudaGetDevice(&m.device);
    if (stage_le_ < 0) stage_le_ = g.n_layers;
    if (stage_lb_ < 0 || stage_lb_ >= stage_le_ || stage_le_ > g.n_layers || (stage_le_ < g.n_layers) != (next_ != nullptr)) {
        err = "prefill: the stage's layer range is wrong";
        return false;
    }
    // the CPU share's staged-chunk limit, before the ring is sized below (a caller that sizes loans first armed it)
    arm_cpu_share(cpu_pool_ != nullptr);
    // a cyclic split: a stage hands rows on from each visit but the final one (and relays m_prev where one says so)
    bool cyc_writes = false, cyc_relays = false;
    if (cyc_ != nullptr)
        for (const strata::kernels::LoopVisit& v : cyc_->visits)
            if (v.owner == cyc_stage_ && !v.head) {
                cyc_writes = true;
                cyc_relays = cyc_relays || v.mprev_out;
            }
    for (int b = 0; (next_ != nullptr || cyc_writes) && b < 2; ++b)
        if (!m.hand[b] && cudaHostAlloc((void**) &m.hand[b], (size_t) chunk * D * 4, cudaHostAllocPortable) != cudaSuccess) {
            err = "prefill: the layer split's hand-off buffers";
            return false;
        }
    for (int b = 0; cyc_relays && b < 2; ++b)
        if (!m.hand_mp[b] && cudaHostAlloc((void**) &m.hand_mp[b], (size_t) chunk * D * 4, cudaHostAllocPortable) != cudaSuccess) {
            err = "prefill: the cyclic layer split's m_prev hand-off buffers";
            return false;
        }
    m.hand_rows = chunk;
    if (next_ != nullptr && handoff_pipe_pieces() > 0 && m.hand_pieces == 0) {   // events only: no device memory
        bool ok = true;
        auto make = [](cudaEvent_t& e) { return e != nullptr || cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess; };
        for (int b = 0; b < 2; ++b) {   // (a retry after a failed init keeps the events it made)
            ok = ok && make(m.hand_done[b]);
            for (int i = 0; ok && i < handoff_pipe_pieces(); ++i) ok = make(m.hand_ev[b][i]);
        }
        if (!ok) { err = "prefill: the layer split's hand-off events (STRATA_HANDOFF_PIPE)"; return false; }
        m.hand_pieces = handoff_pipe_pieces();
    }
    if (m.tok_dev == nullptr) {
        if (const cudaError_t e = cudaMalloc((void**) &m.tok_dev, (size_t) chunk * sizeof(int32_t)); e != cudaSuccess) {
            err = std::string("prefill: the token id buffer (") + cudaGetErrorString(e) + ")";
            return false;
        }
        m.owned.push_back(m.tok_dev);
        m.tok_host.resize((size_t) chunk);
        m.tok_up.init((size_t) chunk);
    }
    if (cudaStreamCreateWithFlags(&m.copy, cudaStreamNonBlocking) != cudaSuccess) { err = "prefill: copy stream"; return false; }
    const size_t T = (size_t) chunk;
    m.T_max = chunk;
    m.borrowed = borrow != nullptr;
    m.borrow_spill = m.borrowed && borrow_spill;
    bool ok = true;
    // one-time: events, the stager, the host buffers (for the largest chunk), the identity page table
    for (int i = 0; i < ring_cap(); ++i) {
        if (cudaEventCreateWithFlags(&m.copied[i], cudaEventDisableTiming) != cudaSuccess) ok = false;
        if (cudaEventCreateWithFlags(&m.used[i], cudaEventDisableTiming) != cudaSuccess) ok = false;
    }
    if (!m.stager) {
        m.stager = std::make_unique<Stager>();
        const int hw = (int) std::thread::hardware_concurrency();
        const char* stv = std::getenv("STRATA_STAGER_THREADS");   // D-5: the host copy threads of unpinned blobs
        // A GGUF read in place (UD-Q4_K_XL beyond its RAM budget): most of a chunk's blobs are page faults on the
        // SSD, so the copies need many reads in flight - 32 threads and a 128-deep ring read a 4K chunk in 29 s
        // instead of 71 s on an RTX 5070 / NVMe PC (4 threads, 16 deep: the defaults, kept for every other source)
        bool files = false;
        for (int64_t l = 0; src != nullptr && !files && l < g.n_layers; ++l)
            for (int64_t e = 0; !files && e < g.n_expert; ++e) files = src->prompt_copies(l, e, /*count=*/false);
        // The same holds for a pack's experts.bin read through its mapping (IQ3_S here): a blob outside the RAM copy is a page
        // fault on the drive, so the copies need many reads in flight.  MEASURED (10 Oct 2026, RTX 3060 + PCIe 3.0 x4 NVMe, IQ3_S pack
        // 83 GB with 22.5 GiB in RAM): a 2,000-token prompt 26.4 to 28.4 s -> 18.1 to 20.4 s with 32 threads and a 128-deep ring
        // (4,000 tokens 25.0 to 29.6 s -> 21.3 to 21.9 s); under 600 tokens the ring is not used.  So when more than a quarter of
        // the blobs are read from the files, take the same profile.  STRATA_STAGER_SSD=0 / STRATA_STAGER_THREADS override.
        if (src != nullptr && !files) {
            int64_t total = 0, outside = 0;
            for (int64_t l = 0; l < g.n_layers; ++l)
                for (int64_t e = 0; e < g.n_expert; ++e, ++total) outside += !src->pinned(l, e);
            files = total > 0 && outside * 4 > total;
        }
        // #1353: ... but a source answers transient() for every blob it copies out of the GGUF, including the ones whose
        // pages are already in the page cache (a Q8 pack on a big-RAM box with a warm cache).  Those copies are memcpy
        // from RAM, where 32 threads and a 128-deep ring ran 4-7x slower than the defaults.  So ask the OS: the SSD
        // profile only when fewer than 90% of a sample of the blobs' pages are resident (-1: it cannot tell, keep it).
        if (files && !stv) {
            const char* ev = std::getenv("STRATA_STAGER_SSD");   // 1 / 0: force the profile (A/B, support)
            if (ev != nullptr && ev[0] != '\0') files = ev[0] != '0';
            else if (const double warm = src->cached_share(256); warm >= 0.9) {
                files = false;
                std::fprintf(stderr, "prefill: the GGUF experts are %.0f%% in the page cache; the stager takes the RAM profile\n", warm * 100.0);
            }
        }
        const int threads = stv ? std::clamp(std::atoi(stv), 1, 32) : files ? 32 : std::max(2, std::min(4, hw / 4));
        if (files && std::getenv("STRATA_STAGER_RING") == nullptr) m.stager->kRing = 4 * threads;
        // pp-opt: with files, each thread claims runs of neighbouring blobs and reads them as one request (copy_blobs);
        // STRATA_STAGER_BATCH=1 is the A/B arm (one blob per request, as before)
        {
            const char* bv = std::getenv("STRATA_STAGER_BATCH");
            const int want = bv ? std::atoi(bv) : files ? 8 : 1;
            m.stager->batch = std::clamp(want, 1, Stager::kMaxBatch);
        }
        if (!m.stager->init((size_t) MAXBLOB(), threads)) ok = false;
        m.stager->batch = std::min(m.stager->batch, m.stager->kRing);
    }
    m.steps_host.resize(T * strata::kernels::kStepCount);
    m.steps_up.init(T * strata::kernels::kStepCount);
    m.ids_host.resize(T * K); m.slot_host.resize(T * K); m.src_host.resize(T * K); m.cnt.resize(m.g->n_expert); m.off.resize(m.g->n_expert + 1);
    {
        const size_t need = 3 * T * K + (size_t) (2 * (m.g->n_expert + m.g->n_expert / MMQ_GROUP + 2));
        const char* gc = std::getenv("STRATA_GROUP_COPY");
        if (m.grp_n < need && !(gc && gc[0] == '1')) {
            if (m.grp_host) cudaFreeHost(m.grp_host);
            m.grp_host = m.grp_dev = nullptr;
            m.grp_n = m.grp_tk = 0;
            void *h = nullptr, *d = nullptr;
            if (!force_pageable() &&
                cudaHostAlloc(&h, need * 4, cudaHostAllocMapped | (core::peer_portable() ? cudaHostAllocPortable : 0)) == cudaSuccess &&
                cudaHostGetDevicePointer(&d, h, 0) == cudaSuccess) {
                m.grp_host = (int32_t*) h;
                m.grp_dev = (int32_t*) d;
                m.grp_n = need;
                m.grp_tk = T * K;
            } else {                              // the copies, as before
                if (h) cudaFreeHost(h);
                cudaGetLastError();
            }
        }
    }
    for (int b = 0; b < 2; ++b) {
        if (!m.ple_emb_host[b] &&
            (force_pageable() || cudaHostAlloc((void**) &m.ple_emb_host[b], (size_t) T * g.n_embd * 4, cudaHostAllocDefault) != cudaSuccess)) {
            cudaGetLastError();
            m.ple_pageable[b].resize(T * N);          // pageable: the upload is staged before it returns
            m.ple_emb_host[b] = m.ple_pageable[b].data();
        }
        if (!m.ple_copied[b] && cudaEventCreateWithFlags(&m.ple_copied[b], cudaEventDisableTiming) != cudaSuccess)
            ok = false;
        m.ple_rows[b].resize(T * strata::kernels::PLE_N_HEADS);
    }
    if (ss.qsa_states[ss.qsa_primary()].kv_mode == 1) {   // KV streaming: the staging pool's identity page table
        const int64_t pages = ss.qsa_states[ss.qsa_primary()].n_pages;
        std::vector<int32_t> ident((size_t) pages);
        for (int64_t i = 0; i < pages; ++i) ident[(size_t) i] = (int32_t) i;
        if (cudaMalloc((void**) &m.ident_table, ident.size() * 4) != cudaSuccess ||
            cudaMemcpy(m.ident_table, ident.data(), ident.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
            ok = false;
        else
            m.owned.push_back(m.ident_table);
    }
    if (!ok) { err = "prefill: host buffers or events for a chunk of " + std::to_string(chunk) + " tokens"; return false; }
    Alloc o;
    o.base = (uint8_t*) borrow;
    o.cap = borrow_bytes;
    o.spill = m.borrow_spill;
    o.owned = &m.owned;
    {
        uint16_t* gs = o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
        void* ws = o.take<uint8_t>(GEMM_WS, ok);
        if (!ok) { err = "prefill: GEMM scratch does not fit"; return false; }
        if (!m.gemm.init_external(stream, gs, GEMM_SCRATCH, ws, GEMM_WS, err)) return false;
        // this stage's device decides, once, here (init runs on the stage's own device): its gr_* kernels write the
        // image its GEMMs read, and set_act_f16 writes that device's symbol
        const core::OnDevice on_stage(m.device);
        m.f16_io = prompt_f16();
        m.gemm.set_f16_io(m.f16_io);
        set_act_f16(m.f16_io);
        static const bool f16_range = std::getenv("STRATA_F16_RANGE") != nullptr;   // what reaches FP16's range
        if (f16_range) { set_f16_range(true); gemm_set_f16_range(true); }
        // the hyper-connection's xn16 straight as the FP16 the tensor-core GEMM reads (its two readers then skip the
        // conversion pass; the same values): STRATA_XN_F16=0 keeps the BF16 image
        static const bool xn_env = [] { const char* e = std::getenv("STRATA_XN_F16"); return e == nullptr || e[0] != '0'; }();
        m.xn_f16 = xn_env && !m.f16_io && m.gemm.bf16_converts_x();
    }
    if (!carve(T, &o)) {
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        (void) cudaGetLastError();
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit (" +
              std::to_string(fb >> 20) + " of " + std::to_string(tb >> 20) + " MiB free at the failure; " +
              std::to_string(o.used >> 20) + " MiB taken, the failing buffer wanted " +
              std::to_string(o.failed_bytes >> 20) + " MiB)";
        return false;
    }
    return true;
}

// Every device buffer of a chunk of T tokens, from the Alloc `alloc` (after the GEMM scratch and workspace): `init`
// once, and `relayout` for a request's own chunk.  The order is `bytes_needed`'s.
bool Prefill::carve(size_t T, void* alloc) {
    Impl& m = *impl_;
    Alloc& o = *static_cast<Alloc*>(alloc);
    const core::ModelGeometry& g = *m.g;
    const Dims dm = dims_of(g);
    const int64_t N = dm.N, HC = dm.HC, D = dm.D, LR = dm.LR, K = dm.K, HV = dm.HV, ZV = dm.ZV, FF = dm.FF, FFS = dm.FF_SHEXP;
    const int64_t KVW = dm.KV, QFULL = dm.QFULL, QW = dm.QW, IDXK = dm.IDXK, IDXQ = dm.IDXQ, CONV = dm.CONV;
    core::SessionState& ss = *m.ss;
    bool ok = true;
    m.emb = o.take<float>(T * N, ok); m.R = o.take<float>(T * D, ok);
    // the checkpoints in loop_ckpt_dev's order (R_anchor, R_mprev, then R_m0 only with cd: the contrastive mix alone reads it, so
    // without cd its 40 KB a token stays in the chunk's budget); none without a loop. bytes_needed_impl counts the same list
    // With the checkpoint alias (checkpoint_alias_on) R_anchor and R_mprev take no bytes here: R_mprev is set to `gated` below, R_anchor to
    // the attention/MoE region; loop_ckpt_loan counts the same takes.
    {
        const int ckpt = loop_ckpt_dev();
        const bool alias = checkpoint_alias_on();
        float** const bufs[3] = {&m.R_anchor, &m.R_mprev, &m.R_m0};
        for (int i = 0; i < 3; ++i) {
            if (alias && i < 2) { *bufs[i] = nullptr; continue; }
            *bufs[i] = i < ckpt ? o.take<float>(T * D, ok) : nullptr;
        }
    }
    m.xn = gr_unfused() ? o.take<float>(T * D, ok) : nullptr;   // F-1: not needed (gr_mix_r reads R)
    m.grs = o.take<float>(T * HC, ok);
    m.xn16 = o.take<uint16_t>(T * (D + (hc_pad() ? XN_PAD : 0)), ok); m.lo = o.take<float>(T * LR, ok); m.lo16 = o.take<uint16_t>(T * LR, ok);
    m.gated = o.take<float>(T * D, ok); m.inj = o.take<float>(T * HC, ok);
    if (pf_hc_fold()) m.inj_nx = o.take<float>(T * HC, ok);
    if (checkpoint_alias_on()) m.R_mprev = m.gated;   // the checkpoint alias: R_mprev lives in the FFN scratch (see checkpoint_alias_on)
    m.mixed = o.take<float>(T * N, ok); m.mixed_bf = o.take<uint16_t>(T * N, ok);
    m.mixed_h = o.take<uint16_t>(T * N, ok);
    if (mix_part_on()) { m.mix_inj = o.take<float>(T * HC, ok); m.mix_part16 = o.take<uint16_t>(T * N, ok); }
    if (attnw_window() > 0) m.attnw = o.take<float>(T * (size_t) attnw_window(), ok);   // ATTNW: T x M window probabilities (also in bytes_needed_impl)
    // Embedding rows are dead after gr_broadcast on m.cs; subsequent half outputs use the same stream.
    m.bo = m.emb;
    if (bf16x2_hc(m.f16_io)) { m.xn16_lo = o.take<uint16_t>(T * D, ok); m.lo16_lo = o.take<uint16_t>(T * LR, ok); }
    if (bf16x2(m.f16_io)) m.mixed_bf_lo = o.take<uint16_t>(T * N, ok);
    m.steps_dev = o.take<int32_t>(T * strata::kernels::kStepCount, ok);
    strata::kernels::QsaShapes s = core::qsa_shapes(g);
    m.cap = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    m.max_blocks = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    {
        // one region for the attention half's and the MoE half's scratch (see gdn_set_bytes)
        const bool fz = fused_layout(T, m.src != nullptr, dm);
        m.fused_bufs = fz;
        const MoeBufs mb = moe_bufs(T, dm, m.g->n_expert, fz);
        const uint64_t region = std::max({gdn_set_bytes(T, dm), qsa_set_bytes(T, m.cap, m.max_blocks, m.sel_batch,
                                                                           m.attn_batch, s, dm), moe_set_bytes(T, dm, m.g->n_expert, fz)});
        uint8_t* base = o.take<uint8_t>((size_t) region, ok);
        m.region = base;
        m.region_bytes = region;
        if (checkpoint_alias_on()) {   // R_anchor lives at the region's start (a layer-major visit's entry window and its FFN half's end: see checkpoint_alias_on)
            // the region is never smaller than one residual: the qsa set's Qf alone is T x 12288 floats
            if (region < (uint64_t) T * D * 4) ok = false;
            m.R_anchor = (float*) base;
        }
        Alloc a;
        a.base = base; a.cap = region; a.owned = &m.owned;
        m.qkv = a.take<float>(T * CONV, ok); m.z = a.take<float>(T * ZV, ok); m.ab = a.take<float>(T * 2 * HV, ok);
        m.gate = a.take<float>(T * HV, ok); m.beta = a.take<float>(T * HV, ok); m.hbuf = a.take<float>(T * CONV, ok);
        m.y = a.take<float>(T * ZV, ok); m.y_h = a.take<uint16_t>(T * (ZV + (pf_pad() ? ZV_PAD : 0)), ok);
        Alloc b;
        b.base = base; b.cap = region; b.owned = &m.owned;
        m.Kc = b.take<float>(T * KVW, ok); m.Vc = b.take<float>(T * KVW, ok); m.Qf = b.take<float>(T * QFULL, ok);
        m.q = b.take<float>(T * QW, ok); m.idx_raw = b.take<float>(T * IDXK, ok); m.q_idx = b.take<float>(T * IDXQ, ok);
        m.attn = b.take<float>(T * QW, ok); m.attn_h = b.take<uint16_t>(T * (QW + (pf_pad() ? ZV_PAD : 0)), ok);
        m.sel_ids = b.take<int32_t>(T * (size_t) m.cap, ok);
        m.sel_scores = b.take<float>((size_t) m.sel_batch * (size_t) m.max_blocks, ok);
        m.attn_scratch = b.take<float>((size_t) m.attn_batch * strata::kernels::qsa_decode_attn_scratch_floats(m.cap, s), ok);
        Alloc c;
        c.base = base; c.cap = region; c.owned = &m.owned;
        m.logits = c.take<float>(T * m.g->n_expert, ok); m.w = c.take<float>(T * K, ok); m.ids = c.take<int32_t>(T * K, ok);
        m.slot_dev = c.take<int32_t>(T * K, ok); m.src_dev = c.take<int32_t>(T * K, ok);
        const MmqPlan& mp = mmq_plan(dm);
        m.Xs = mp.fallback ? c.take<uint16_t>(T * K * N, ok) : nullptr;
        m.GU = c.take<float>(mb.gu, ok);
        m.Hh = mp.fallback ? c.take<uint16_t>(T * K * FF, ok) : nullptr;
        m.Dm = c.take<float>(T * K * N, ok);
        m.sgate = c.take<float>(T * FFS, ok); m.sup = c.take<float>(T * FFS, ok); m.sh_h = c.take<uint16_t>(T * FFS, ok);
        m.shared = c.take<float>(T * N, ok); m.sg = c.take<float>(T, ok);
        if (const auto& ly = strata::kernels::cpu::expert_layout(); ly.latent) {   // latent-experts branch (same takes as moe_set_bytes)
            const size_t G = (size_t) core::latent_shared_info().groups, EL = (size_t) ly.expert_embd;
            m.lat_xl32 = c.take<float>(T * G * EL, ok); m.lat_xl16 = c.take<uint16_t>(T * G * EL, ok); m.lat_yl = c.take<float>(T * K * EL, ok);
            m.lat_yl16 = c.take<uint16_t>(T * K * EL, ok); m.lat_yg16 = c.take<uint16_t>(T * K * EL, ok);
            m.lat_perm = c.take<int32_t>(T * K, ok); m.lat_slot2 = c.take<int32_t>(T * K, ok);
        }
        if (mp.any) {
            m.Xq = c.take<uint8_t>(mb.xq, ok);
            m.H = c.take<float>(mb.h, ok);
            m.Hq = c.take<uint8_t>(mb.hq, ok);
            m.Xscale = c.take<float>(T * K, ok); m.Hscale = c.take<float>(T * K, ok);
            m.grp_tail = c.take<float>(MMQ_GROUP * 4, ok);
            m.row_sd = c.take<float>(T * K, ok);
        }
        if (base == nullptr) ok = false;
    }
    for (int i = 0; i < DQ; ++i) { m.dq_gu[i] = o.take<uint16_t>((size_t) 2 * FF * N, ok); m.dq_d[i] = o.take<uint16_t>((size_t) N * FF, ok); }
    if (const auto& ly = strata::kernels::cpu::expert_layout(); ly.latent)   // latent-experts branch: one layer's D as f16 [G * latent, N]
        m.lat_dqd = o.take<uint16_t>((size_t) core::latent_shared_info().groups * (size_t) ly.expert_embd * N, ok);
    if (mmq_plan(dm).any) {
        const MmqPlan& mp = mmq_plan(dm);
        const size_t ids_rows = mmq_ids_rows(T, K);
        if (ids_rows == 0) ok = false;
        m.ids_identity = o.take<int32_t>(ids_rows, ok);   // (its over-read slack: mmq_ids_rows)
        m.bounds_dev = o.take<int32_t>((size_t) (2 * (m.g->n_expert + m.g->n_expert / MMQ_GROUP + 2)), ok);
        m.grp_gu = o.take<uint8_t>(MMQ_GROUP * mp.gu_max + MMQ_TAIL, ok);
        m.grp_d = o.take<uint8_t>(MMQ_GROUP * mp.d_max + MMQ_TAIL, ok);
        // (written at every run's start, not here: when serving, these are live expert-cache slots until a request
        // lends them - a write now would corrupt a resident expert)
        if (!m.mmq_ctx) m.mmq_ctx = std::make_unique<mmq::Context>();
    }
    m.ring = ring_slots(T);
    const int nstage = stage_slots(T);   // the staged walk may use STAGE_GRP of them
    if (o.base == nullptr && m.ring > 0) {
        // OWNED buffers: the ring in ONE allocation.  384 separate 2.7 MiB cudaMallocs each round up to a 2 MiB page
        // (~1.3 MiB a slot, ~0.5 GiB in all) that no count ever saw.  A borrowed region keeps its per-slot layout (and
        // so its price, `bytes_needed`: the loans' slot counts do not move).
        uint8_t* ring_base = o.take<uint8_t>((size_t) nstage * (size_t) MAXBLOB(), ok);
        for (int i = 0; ok && i < nstage; ++i) {
            m.stage_dev[i] = ring_base + (size_t) i * (size_t) MAXBLOB();
            m.stage_live[i] = false;
            m.used_of[i] = i;
        }
    } else {
        for (int i = 0; i < nstage; ++i) {
            m.stage_dev[i] = o.take<uint8_t>((size_t) MAXBLOB(), ok);
            m.stage_live[i] = false;                        // a new buffer: nothing of an earlier layout to wait for
            m.used_of[i] = i;
        }
    }
    m.ple_emb = o.take<float>(T * g.n_embd, ok);
    m.ple_norm = o.take<float>((size_t) g.hc * g.n_embd, ok);
    take_loop_rec(o, ok, (int64_t) T, (int64_t) N, &m.lrec_loan);   // the pass-1 record (none without a loop): bytes_needed_impl takes the same list
    take_stage(o, ss, s, m.stage, ok);
    // The layer-major expert map (STRATA_PREFILL_LAYER_MAJOR=1): a slice of the borrowed loan, taken last so it never
    // starves another buffer, and counted by bytes_needed.  Not fatal: a map that does not fit leaves lm_map null, and
    // run_impl falls back to its cudaMalloc.  An owned layout (no loan) takes none.
    m.lm_map = nullptr;
    m.lm_map_bytes = 0;
    if (o.base != nullptr && lm_map_budget() > 0) {
        bool okm = true;
        if (uint8_t* p = o.take<uint8_t>((size_t) lm_map_budget(), okm)) {
            m.lm_map = p;
            m.lm_map_bytes = lm_map_budget();
        }
    }
    // What is left of the loan after every take above: run_impl's layer-major residual state lives here, on the GPU, for the
    // prompt's first tokens.  An owned layout, or a loan that spilled to cudaMalloc, has no remainder.
    m.lm_dev = nullptr;
    m.lm_dev_bytes = 0;
    if (o.base != nullptr && !o.spilled && o.used < o.cap) {
        const uintptr_t a = ((uintptr_t) (o.base + o.used) + 255) & ~(uintptr_t) 255;
        const uintptr_t end = (uintptr_t) (o.base + o.cap);
        if (a < end) { m.lm_dev = (uint8_t*) a; m.lm_dev_bytes = (uint64_t) (end - a); }
    }
    m.T = (int64_t) T;
    return ok;
}

bool Prefill::relayout(int64_t chunk, void* borrow, uint64_t borrow_bytes, std::string& err) {
    Impl& m = *impl_;
    if (m.borrow_spill) {
        err = "prefill: a hybrid borrowed/owned layout cannot be changed between requests";
        return false;
    }
    if (!m.borrowed || borrow == nullptr || chunk <= 0 || chunk > m.T_max) {
        err = "prefill: relayout needs borrowed buffers and a chunk of at most " + std::to_string(m.T_max);
        return false;
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess || cudaStreamSynchronize(m.copy) != cudaSuccess ||
        (m.kv_copy && cudaStreamSynchronize(m.kv_copy) != cudaSuccess)) {
        err = "prefill: relayout: the stream failed";
        return false;
    }
    bool ok = true;
    Alloc o;
    o.base = (uint8_t*) borrow;
    o.cap = borrow_bytes;
    o.owned = &m.owned;
    uint16_t* gs = o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
    void* ws = o.take<uint8_t>(GEMM_WS, ok);
    if (ok) m.gemm.rebind(gs, GEMM_SCRATCH, ws, GEMM_WS);
    if (!ok || !carve((size_t) chunk, &o)) {
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        (void) cudaGetLastError();
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit (" +
              std::to_string(fb >> 20) + " of " + std::to_string(tb >> 20) + " MiB free at the failure; " +
              std::to_string(o.used >> 20) + " MiB taken, the failing buffer wanted " +
              std::to_string(o.failed_bytes >> 20) + " MiB)";
        return false;
    }
    return true;
}

int64_t Prefill::chunk() const { return impl_->T; }

bool Prefill::draft_kv(core::MtpDrafter& mtp, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0,
                       std::string& err, const char** why) {
    Impl& m = *impl_;
#if defined(STRATA_GPU_METAL)
    (void) m; (void) mtp; (void) R_rows; (void) next_tokens; (void) n; (void) cell0; (void) err;
    if (why) *why = "the Metal window feeds the draft layer itself";
    return false;
#endif
    const core::OnDevice on_device(m.device);   // the stage's own GPU current (a layer split's drafter: the last stage)
    auto decline = [&](const char* reason) { if (why != nullptr) *why = reason; return false; };
    static const bool off = [] { const char* v = std::getenv("STRATA_MTP_BATCH"); return v != nullptr && v[0] == '0'; }();
    // A ring (KV streaming: the drafter's window, page p in slot p % n_slots over a host copy) takes the same appends
    // with its own page table and host copy, as a streamed main layer does; the cells written are those the window can
    // still reach (r0 below), which the ring holds, so no two of them share a slot.  STRATA_MTP_BATCH_RING=0: the
    // drafter's own pass for a ring (the A/B).
    static const bool ring_ok = [] { const char* v = std::getenv("STRATA_MTP_BATCH_RING"); return v == nullptr || v[0] != '0'; }();
    core::QsaState& st = mtp.kv_state_rw();
    if (off) return decline("STRATA_MTP_BATCH=0");
    if (n <= 0 || m.g == nullptr || m.region == nullptr) return decline("no prompt scratch region on this path");
    if (st.kv_mode != 0 && !(st.kv_mode == 2 && ring_ok))
        return decline(st.kv_mode == 2 ? "the drafter's K/V is a ring and STRATA_MTP_BATCH_RING=0" : "the drafter's K/V mode is not paged/ring");
    if (st.kv_hybrid) return decline("the drafter's K/V is hybrid (kv_hybrid)");
    if (mtp.device() != m.device) return decline("the drafter is on another device than this prefill path");
    const auto t0 = Clock::now();
    const core::ModelGeometry& g = *m.g;
    const int64_t Nn = g.n_embd, HCN = g.hc * g.n_embd, KV = g.n_head_kv * g.head_dim;
    const int64_t LR = g.hc_lr, HC = g.hc;
    constexpr int kQ8_0 = 8;   // GGML_TYPE_Q8_0
    const float* w_ne = mtp.tensor_f32("pre_fc_norm_embedding.weight");
    const void* w_fe = mtp.tensor_q8("fc_embedding.weight");
    const float* w_nh = mtp.tensor_f32("pre_fc_norm_hidden.weight");
    const void* w_fh = mtp.tensor_q8("fc_hidden.weight");
    const float* w_hn = mtp.tensor_f32("attn_hyper_connection.hc_norm.weight");
    const uint16_t* w_dn = mtp.tensor_bf16("attn_hyper_connection.input_mix_weight_down.weight");
    const uint16_t* w_up = mtp.tensor_bf16("attn_hyper_connection.input_mix_weight_up.weight");
    const void* w_k = mtp.tensor_q8("self_attn.k_proj.weight");
    const void* w_v = mtp.tensor_q8("self_attn.v_proj.weight");
    const float* w_kn = mtp.tensor_f32("self_attn.k_norm.weight");
    if (!w_ne || !w_fe || !w_nh || !w_fh || !w_hn || !w_dn || !w_up || !w_k || !w_v || !w_kn)
        return decline("a drafter tensor is missing (Q8_0 projections / norms)");
    const core::NativeEmbed* nemb = core::native_embed();
    const core::WeightRef* wemb = nemb ? nullptr : m.wt->find("token_embd.weight");
    if (!nemb && (wemb == nullptr || wemb->codebook_iq4nl || wemb->ne0 != g.n_embd || wemb->group_elems <= 0 ||
                  (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8)))
        return decline("the token embedding is not gatherable on this path");
    // the cells the drafter's window can still reach
    const int64_t r0 = std::max<int64_t>(0, mtp.first_needed() - cell0);
    if (r0 >= n) return true;
    // per row: emb/e2 (N), en16 (N half), hn/h2/Rm/gated (HCN), hn16/xn16 (HCN half), lo (LR) + lo16, grs, mixed (N) +
    // mixed_h, K and V (KV each), the token id
    // E-9: the drafter's Q8_0 matrices through Q8_1 x Q8_0 MMQ - its own pass's integer dot products (mmvq), so
    // its K/V stay close to what the drafter computes itself; STRATA_MTP_BATCH_F16=1: FP16 GEMMs (the A/B)
    static const bool f16_only = [] { const char* v = std::getenv("STRATA_MTP_BATCH_F16"); return v && v[0] == '1'; }();
    const bool q8 = !f16_only && mmq::built() && mmq::fits(kQ8_0, Nn) && mmq::fits(kQ8_0, KV);   // #420
    const uint64_t per_row = 4 * (2 * Nn + 4 * HCN + LR + HC + Nn + 2 * KV + 1) + 2 * (Nn + 2 * HCN + LR + Nn) + 64 +
                             (q8 ? (uint64_t) mmq::q8_bytes(g.hc, Nn) + 4 * g.hc : 0);
    int64_t B = std::min<int64_t>(n - r0, (int64_t) (m.region_bytes / per_row) & ~(int64_t) 63);
    if (st.kv_mode == 2)   // a ring: one batch's cells must not share a slot (a batch can straddle one page more)
        B = std::min<int64_t>(B, ((st.n_slots - 1) * strata::kernels::qsa_real_shapes().page_size) & ~(int64_t) 63);
    if (B < 64) return decline("too little scratch for a 64-row batch");
    uint8_t* q = m.region;
    auto carve = [&](size_t bytes) { void* p = q; q += (bytes + 255) & ~(size_t) 255; return p; };
    float* emb = (float*) carve((size_t) B * Nn * 4);
    float* e2 = (float*) carve((size_t) B * Nn * 4);
    uint16_t* en16 = (uint16_t*) carve((size_t) B * Nn * 2);
    float* hn = (float*) carve((size_t) B * HCN * 4);
    float* h2 = (float*) carve((size_t) B * HCN * 4);
    float* Rm = (float*) carve((size_t) B * HCN * 4);
    float* gated = (float*) carve((size_t) B * HCN * 4);
    uint16_t* hn16 = (uint16_t*) carve((size_t) B * HCN * 2);
    uint16_t* xn16 = (uint16_t*) carve((size_t) B * HCN * 2);
    float* lo = (float*) carve((size_t) B * LR * 4);
    uint16_t* lo16 = (uint16_t*) carve((size_t) B * LR * 2);
    float* grs = (float*) carve((size_t) B * HC * 4);
    float* mixed = (float*) carve((size_t) B * Nn * 4);
    uint16_t* mixed_h = (uint16_t*) carve((size_t) B * Nn * 2);
    float* Kc = (float*) carve((size_t) B * KV * 4);
    float* Vc = (float*) carve((size_t) B * KV * 4);
    int32_t* tok = (int32_t*) carve((size_t) B * 4);
    void* xq = q8 ? carve(mmq::q8_bytes(B * g.hc, Nn)) : nullptr;
    int32_t* ident = q8 ? (int32_t*) carve((size_t) B * g.hc * 4) : nullptr;
    int32_t* bnd = q8 ? (int32_t*) carve(16) : nullptr;
    if ((uint64_t) (q - m.region) > m.region_bytes) return decline("the batch buffers do not fit the scratch region");
    static const bool timing = std::getenv("STRATA_DRAFT_TIMING") != nullptr;   // debug: where this pass's time goes
    if (timing) cudaStreamSynchronize(m.cs);
    const auto ti0 = Clock::now();
    if (!mtp.idle(err)) return false;   // the drafter's own stream (its graph uploads) before this writes its K/V
    const double ms_idle = ms_since(ti0);
    const auto tl0 = Clock::now();
    strata::kernels::QsaShapes s = core::qsa_shapes(g);
    std::vector<int32_t> tk((size_t) B);
    if (q8) {
        if (!m.mmq_ctx) m.mmq_ctx = std::make_unique<mmq::Context>();
        mmq::iota(ident, B * g.hc, m.cs);
    }
    // y[rows, n_out] = x[rows, k] . w^T for a Q8_0 matrix: MMQ from the FP32 rows (bounds slot 0: rows, 1: rows*hc)
    auto proj = [&](const float* x, const uint16_t* x16, const void* w, float* y, int64_t rows, int64_t n_out,
                    int64_t k, int slot) {
        if (!q8) { m.gemm.native(x16, kQ8_0, w, y, rows, n_out, k); return; }
        mmq::quantize(x, nullptr, xq, kQ8_0, k, k, rows, m.cs);
        mmq::Product p;
        p.w = w; p.type = kQ8_0; p.w_rows = n_out; p.w_cols = k; p.expert_bytes = mmq::matrix_bytes(kQ8_0, n_out, k);
        p.n = 1; p.xq = xq; p.bounds = bnd + 2 * slot; p.ids = ident; p.total_rows = rows; p.max_rows = rows;
        p.dst = y; p.ld_dst = n_out;
        m.mmq_ctx->run(p, m.cs);
    };
    for (int64_t b0 = r0; b0 < n; b0 += B) {
        const int64_t nb = std::min(B, n - b0), c0 = cell0 + b0;
        for (int64_t i = 0; i < nb; ++i) tk[(size_t) i] = next_tokens[b0 + i];
        const int32_t bh[4] = {0, (int32_t) nb, 0, (int32_t) (nb * g.hc)};
        // #1996: bh is on this stack and tk is refilled every pass: both go up through pinned slots
        if (q8 && m.up_ring.h2d(bnd, bh, sizeof bh, m.cs) != cudaSuccess) {
            err = "prefill: the draft bounds' upload failed";
            return false;
        }
        if (m.up_ring.h2d(tok, tk.data(), (size_t) nb * 4, m.cs) != cudaSuccess) {
            err = "prefill: the draft tokens' upload failed";
            return false;
        }
        // the input branches: the next token's embedding, and this cell's final residual rows
        if (nemb) {
            nemb->gather_dev(tok, nb, emb, m.cs);
        } else {
            const auto* codes = (const uint8_t*) wemb->data;
            const auto* scales = (const float*) (codes + wemb->codes_bytes);
            const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes)
                                                   : nullptr;
            strata::kernels::embedding_gather_dev(codes, scales, offsets, tok, (int) nb, wemb->ne0, wemb->code_bits,
                                                  wemb->code_bias, wemb->group_elems,
                                                  (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                                  (uint64_t) (wemb->ne0 / wemb->group_elems), emb, m.cs);
        }
        rms_rows(emb, w_ne, nb, Nn, Nn, EPS, m.cs);
        if (!q8) to_f16(emb, en16, nb * Nn, m.cs);
        proj(emb, en16, w_fe, e2, nb, Nn, Nn, 0);
        cudaMemcpyAsync(hn, R_rows + (size_t) b0 * HCN, (size_t) nb * HCN * 4, cudaMemcpyDeviceToDevice, m.cs);
        if (mtp.hnorm_per_stream())   // --mtp-hnorm stream: as the drafter's own pass (mtp.cpp)
            strata::kernels::native_qsa_rms_norm_grouped(hn, w_nh, hn, (int) Nn, (int) g.hc, (int) (nb * g.hc), EPS, m.cs);
        else
            rms_rows(hn, w_nh, nb, HCN, HCN, EPS, m.cs);
        if (!q8) to_f16(hn, hn16, nb * HCN, m.cs);
        proj(hn, hn16, w_fh, h2, nb * g.hc, Nn, Nn, 1);   // every stream through fc_hidden
        strata::kernels::add_streams_broadcast(h2, e2, Rm, Nn, (int) g.hc, (int) nb, m.cs);
        // the attention hyper-connection's read (its mixed input only: this pass writes nothing back)
        gr_norm_rs(Rm, w_hn, EPS, grs, xn16, nb, m.cs, nullptr, 0, false, Nn);
        m.gemm.bf16(xn16, w_dn, lo, nb, LR, HCN);
        gr_silu(lo, lo16, nb, m.cs, nullptr, LR);
        m.gemm.bf16(lo16, w_up, gated, nb, HCN, LR);
        gr_mix_r(Rm, grs, w_hn, gated, mixed, nullptr, nb, m.cs, mixed_h, nullptr, Nn);
        // K and V into the drafter's cache, as the prompt path's QSA layers append theirs
        proj(mixed, mixed_h, w_k, Kc, nb, KV, Nn, 0);
        proj(mixed, mixed_h, w_v, Vc, nb, KV, Nn, 0);
        rms_rows(Kc, w_kn, nb * g.n_head_kv, g.head_dim, g.head_dim, EPS, m.cs);
        rope(Kc, nb, g.n_head_kv, g.head_dim, KV, c0, strata::kernels::rope_scaling(), m.cs);
        if (st.kv_rot) {   // rotated as the drafter's own decode stores them (mtp.cpp)
            strata::kernels::fwht256_inplace_cuda(Kc, nb * g.n_head_kv, m.cs);
            strata::kernels::fwht256_inplace_cuda(Vc, nb * g.n_head_kv, m.cs);
        }
        if (st.kv_q4) {
            strata::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, c0, nb, Kc, Vc, s, m.cs, &st.host);
        } else {
            kv_append(Kc, Vc, nb, c0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs, &st.host);
        }
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: the draft layer's K/V: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    mtp.ms_prefill += ms_since(t0);
    if (timing)
        std::fprintf(stderr, "strata draft kv: %lld cells from %lld (first needed %lld), batch %lld: drafter idle %.1f ms, "
                     "the batches %.1f ms, all %.1f ms\n", (long long) n, (long long) cell0, (long long) (cell0 + r0),
                     (long long) B, ms_idle, ms_since(tl0), ms_since(t0));
    return true;
}
namespace {
// Layer split: STRATA_PREFILL_HELP=1 lends the idle stage's GPU (opt-in: the helped rows are computed in another MMQ
// grouping and round differently from the default, like STRATA_SPLIT_OWN). Unset or 0: every stage's prompt experts on
// its own GPU, as before.
bool split_help_env() {
    static const bool v = [] { const char* e = std::getenv("STRATA_PREFILL_HELP"); return e != nullptr && std::atoi(e) != 0; }();
    return v;
}
// The share of a stage's streamed experts the idle stage's GPU takes for a one-chunk prompt of T tokens (0: none).
// The streamed bytes are the same at any T; the hand-over (the activations there, the rows back) grows with T and is
// paid per layer whatever the share.  Measured on 2x RTX 3090 (UD-Q4_K_XL, PCIe 4.0 x16 each, no P2P), fixed shares
// 0.2 / 0.3 / 0.4 against none: 1.5K tokens 749 / 820 / 908 (none 675), 3K 1335 / 1437 / 1328 (1262), 4K 1622 / 1620 /
// 1440 (1609), 6K 1811 / 1660 / 1471 (2038), 8K 1895 / 1804 / 1663 (2230) - the best share falls with T and from ~4K
// none pays, which this rule follows (0.41 at 1.5K, 0.32 at 3K, off from ~3.3K).
// STRATA_PREFILL_HELP_FRAC sets the share for every T.
double split_help_frac(int64_t T) {
    static const double fixed = [] {
        const char* e = std::getenv("STRATA_PREFILL_HELP_FRAC");
        return e ? std::clamp(std::atof(e), 0.0, 1.0) : -1.0;
    }();
    if (fixed >= 0.0) return fixed;
    const double f = std::min(0.45, 0.5 - (double) T / 16384.0);
    return f >= 0.3 ? f : 0.0;
}
}  // namespace

bool Prefill::set_stage_helper(Prefill* helper, std::string& err) {
    Impl& m = *impl_;
    const Dims dm = dims_of(*m.g);
    m.help_pp.reset();
    if (helper == nullptr || helper == this || !split_help_env()) return true;
    const Impl& h = *helper->impl_;
    if (m.device < 0 || h.device < 0 || h.device == m.device || !mmq_plan(dm).any) return true;
    auto pp = std::make_unique<PeerPrefill>();
    pp->peer = nullptr;   // stream-only: it holds no experts, it streams a share of this stage's
    pp->compact = true;
    pp->p2p = false;      // the mapped host route, whether or not the cards could reach each other (measured there)
    pp->out_pipe = true;
    bool ok;
    {
        const core::OnDevice on(m.device);
        ok = cudaEventCreateWithFlags(&pp->ev_in, cudaEventDisableTiming) == cudaSuccess;
    }
    int prev = 0;
    cudaGetDevice(&prev);
    pp->dev = h.device;
    cudaSetDevice(pp->dev);
    ok = ok && cudaStreamCreateWithFlags(&pp->s, cudaStreamNonBlocking) == cudaSuccess &&
         cudaStreamCreateWithFlags(&pp->s_out, cudaStreamNonBlocking) == cudaSuccess &&
         cudaStreamCreateWithFlags(&pp->s_cp, cudaStreamNonBlocking) == cudaSuccess &&
         cudaEventCreateWithFlags(&pp->ev_done, cudaEventDisableTiming) == cudaSuccess;
    for (int i = 0; ok && i < PeerPrefill::kGrpEv; ++i)
        ok = cudaEventCreateWithFlags(&pp->ev_grp[i], cudaEventDisableTiming) == cudaSuccess;
    for (int b = 0; ok && b < 2; ++b) ok = cudaEventCreateWithFlags(&pp->ev_dm[b], cudaEventDisableTiming) == cudaSuccess;
    // the ring's events; its slots are the helper stage's own ring, bound per prompt (bind_stage_helper)
    pp->pcopied.assign((size_t) kSplitHelpRing, nullptr);
    pp->pused.assign((size_t) kSplitHelpRing, nullptr);
    for (int i = 0; ok && i < kSplitHelpRing; ++i)
        ok = cudaEventCreateWithFlags(&pp->pcopied[(size_t) i], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&pp->pused[(size_t) i], cudaEventDisableTiming) == cudaSuccess;
    cudaSetDevice(prev);
    if (!ok) { err = "prefill: the layer split's prompt help (streams and events)"; return false; }
    helper_ = helper;
    m.help_pp = std::move(pp);
    return true;
}

// A one-chunk prompt of T tokens on a layer split: binds the stream-only peer to the helper stage's prompt buffers
// (that stage idles until this one hands its rows over).  False when it cannot help this prompt.
bool Prefill::bind_stage_helper(int64_t T) {
    Impl& m = *impl_;
    const Dims dm = dims_of(*m.g);
    const int64_t N = dm.N, K = dm.K;
    if (!m.help_pp || helper_ == nullptr || m.pp) return false;
    const double frac = split_help_frac(T);
    if (frac <= 0.0 || T < stream_all_min() || m.src == nullptr || m.ring <= STAGE || fused_ring()) return false;
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    for (int64_t l = stage_lb_; l < stage_le_; ++l) {
        if (!(mmq_plan(dm).any && mmq_plan(dm).layer[(size_t) l])) return false;   // the peer computes on MMQ only
        if (lay.native && fused::native_supported(lay.fmt[(size_t) l].gu_type, lay.fmt[(size_t) l].d_type)) return false;
    }
    Impl& h = *helper_->impl_;
    // the helper's buffers must be laid out for this chunk (the serve path lends every stage's at once)
    if (h.T < T || h.mixed == nullptr || h.Xq == nullptr || h.Hq == nullptr || h.GU == nullptr || h.H == nullptr ||
        h.Dm == nullptr || h.src_dev == nullptr || h.ids_identity == nullptr || h.bounds_dev == nullptr ||
        h.grp_gu == nullptr || h.grp_d == nullptr || !h.mmq_ctx || h.ring <= STAGE)
        return false;
    PeerPrefill& P = *m.help_pp;
    P.T_max = T;
    P.cap_rows = T * K;
    P.G = T;                                  // one expert never has more rows than the chunk has tokens
    P.mixed = h.mixed;
    P.Xq_g = h.Xq;                            // the helper's per-layer buffers hold T * K rows: a group's T fit
    P.Hq_g = h.Hq;
    P.GU_g = h.GU;
    P.H_g = h.H;
    P.Dm_b[0] = h.Dm;
    P.Dm_b[1] = h.Dm + (size_t) T * N;
    P.src = h.src_dev;
    P.ident = h.ids_identity;
    P.bounds = h.bounds_dev;
    P.grp_gu = h.grp_gu;
    P.grp_d = h.grp_d;
    P.run_ctx = h.mmq_ctx.get();
    P.RP = std::min(h.ring, kSplitHelpRing);
    P.pstage.assign(h.stage_dev, h.stage_dev + P.RP);
    P.plive.assign((size_t) P.RP, 0);
    P.dm_live[0] = P.dm_live[1] = false;
    P.out_pending = false;
    P.ps_frac = frac;
    if (!P.p2p) {   // grown once to the largest chunk it helped
        auto grow = [](auto*& p, size_t& cap, size_t n) {
            if (cap >= n) return true;
            if (p) cudaFreeHost(p);
            p = nullptr;
            cap = 0;
            if (cudaHostAlloc((void**) &p, n * sizeof(*p), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
                cudaGetLastError();
                p = nullptr;
                return false;
            }
            cap = n;
            return true;
        };
        size_t bounds_cap = P.host_bounds ? PeerPrefill::kHostBounds : 0;
        if (!grow(P.host_x, P.host_x_cap, (size_t) T * N) || !grow(P.host_rows, P.host_rows_cap, (size_t) T * K * N) ||
            !grow(P.host_src, P.host_src_cap, (size_t) T * K) || !grow(P.host_bounds, bounds_cap, PeerPrefill::kHostBounds))
            return false;
    }
    const core::OnDevice on(P.dev);
    mmq::iota(P.ident, (int64_t) mmq_ids_rows((size_t) T, K), P.s);   // the helper's row table (h.T >= T): a refill may have overwritten its slots
    return true;
}

int64_t Prefill::peer_missing_mib() const { return impl_->peer_missing_bytes >> 20; }

bool Prefill::set_peer(core::PeerExperts* peer, int64_t cap_rows, std::string& err) {
    Impl& m = *impl_;
    const Dims dm = dims_of(*m.g);
    const int64_t N = dm.N, K = dm.K, NE = dm.NE, FF = dm.FF;
    if (peer == nullptr || !peer->valid()) { m.pp.reset(); return true; }
    // Without P2P the activations and the result rows take the mapped host route of the layer split's helper
    // (STRATA_PF_PEER_HOST=0: refuse as before, the prompt path then stays on the primary)
    const bool host_route_ok = [] { const char* v = std::getenv("STRATA_PF_PEER_HOST"); return v == nullptr || std::atoi(v) != 0; }();
    if (!peer->p2p() && !host_route_ok) { err = "prefill peer: the two GPUs cannot access each other (no P2P)"; return false; }
    if (!mmq_plan(dm).any) { err = "prefill peer: needs the MMQ prompt path"; return false; }
    {   // NVFP4: the peer's MMQ products have no per-expert scales (grp_tail, row_sd); its decode rows do
        const auto& lay = strata::kernels::cpu::expert_layout();
        for (const auto& f : lay.fmt)
            if (lay.native && f.tail_off) { err = "prefill peer: not for NVFP4 experts yet"; return false; }
    }
    auto pp = std::make_unique<PeerPrefill>();
    pp->peer = peer;
    pp->p2p = peer->p2p();
    pp->T_max = m.T_max;
    pp->cap_rows = std::max<int64_t>(1, std::min<int64_t>(cap_rows, m.T_max * K));
    const int64_t R = pp->cap_rows;
    const MmqPlan& mp = mmq_plan(dm);
    if (cudaEventCreateWithFlags(&pp->ev_in, cudaEventDisableTiming) != cudaSuccess) { err = "prefill peer: event"; return false; }
    if (!pp->p2p) {   // the host route's copies on a stream of their own (STRATA_PF_PEER_XSTREAM=0: the compute stream)
        const char* xv = std::getenv("STRATA_PF_PEER_XSTREAM");
        if ((xv == nullptr || std::atoi(xv) != 0) &&
            (cudaStreamCreateWithFlags(&pp->x_stream, cudaStreamNonBlocking) != cudaSuccess ||
             cudaEventCreateWithFlags(&pp->ev_x, cudaEventDisableTiming) != cudaSuccess)) {
            err = "prefill peer: copy stream";
            return false;
        }
    }
    int prev = 0;
    cudaGetDevice(&prev);
    pp->dev = peer->device();
    cudaSetDevice(pp->dev);
    bool ok = cudaStreamCreateWithFlags(&pp->s, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreateWithFlags(&pp->ev_done, cudaEventDisableTiming) == cudaSuccess;
    {
        const char* v = std::getenv("STRATA_PF_PEER_OUT_PIPE");   // =0: one copy after the last group (the A/B)
        pp->out_pipe = (v == nullptr || std::atoi(v) != 0) || pp->compact;   // compact always pipes
    }
    if (ok && pp->out_pipe) {
        ok = cudaStreamCreateWithFlags(&pp->s_out, cudaStreamNonBlocking) == cudaSuccess;
        for (int i = 0; ok && i < PeerPrefill::kGrpEv; ++i)
            ok = cudaEventCreateWithFlags(&pp->ev_grp[i], cudaEventDisableTiming) == cudaSuccess;
    }
    size_t asked = 0;   // what the peer's prompt buffers have asked for so far (for the failure message: how much room they need)
    m.peer_missing_bytes = 0;
    auto take = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (ok) asked += bytes;
        if (ok && cudaMalloc(&p, bytes) == cudaSuccess) {
            pp->owned.push_back(p);
            return p;
        }
        if (ok) {   // the first allocation that failed: how far past the free memory it was (the retry raises the peer's reserve by that and more)
            (void) cudaGetLastError();
            size_t f = 0, t = 0;
            if (cudaMemGetInfo(&f, &t) == cudaSuccess) m.peer_missing_bytes = (int64_t) (bytes > f ? bytes - f : bytes);
        }
        ok = false;
        return nullptr;
    };
    pp->mixed = (float*) take((size_t) m.T_max * N * 4);
    {
        const char* v = std::getenv("STRATA_PF_PEER_COMPACT");
        pp->compact = (v == nullptr || std::atoi(v) != 0) || !pp->p2p;   // the layer-sized path copies over P2P only
    }
    if (pp->compact) {
        pp->cap_rows = m.T_max * K;   // no row cap: only the row tables grow with it
        pp->G = m.T_max;              // one expert never has more rows than the chunk has tokens
        const int64_t Gr = pp->G;
        pp->Xq_g = take(mmq::q8_bytes(Gr, N));
        pp->Hq_g = take(mmq::q8_bytes(Gr, FF));
        pp->GU_g = (float*) take((size_t) Gr * 2 * FF * 4);
        pp->H_g = (float*) take((size_t) Gr * FF * 4);
        pp->Dm_b[0] = (float*) take((size_t) Gr * N * 4);
        pp->Dm_b[1] = (float*) take((size_t) Gr * N * 4);
        for (int b = 0; b < 2 && ok; ++b) ok = cudaEventCreateWithFlags(&pp->ev_dm[b], cudaEventDisableTiming) == cudaSuccess;
        const char* fs = std::getenv("STRATA_PF_PEER_STREAM");
        pp->ps_frac = fs ? std::atof(fs) : 0.35;   // measured: 0.25-0.5 all ~1950-1970 at 32K, 0.35 best
        if (pp->ps_frac > 0.0 && !mp.fallback && m.T_max >= stream_all_min()) {
            pp->RP = 48;
            if (const char* pr = std::getenv("STRATA_PF_PEER_RING"); pr != nullptr) pp->RP = std::atoi(pr);
            pp->pstage.assign((size_t) pp->RP, nullptr);
            pp->pcopied.assign((size_t) pp->RP, nullptr);
            pp->pused.assign((size_t) pp->RP, nullptr);
            pp->plive.assign((size_t) pp->RP, 0);
            ok = ok && cudaStreamCreateWithFlags(&pp->s_cp, cudaStreamNonBlocking) == cudaSuccess;
            for (int i = 0; ok && i < pp->RP; ++i) {
                pp->pstage[(size_t) i] = (uint8_t*) take((size_t) MAXBLOB());
                ok = ok && cudaEventCreateWithFlags(&pp->pcopied[(size_t) i], cudaEventDisableTiming) == cudaSuccess &&
                     cudaEventCreateWithFlags(&pp->pused[(size_t) i], cudaEventDisableTiming) == cudaSuccess;
            }
        } else {
            pp->ps_frac = 0.0;
        }
    } else {
        pp->Xq = take(mmq::q8_bytes(R, N));
        pp->Hq = take(mmq::q8_bytes(R, FF));
        pp->GU = (float*) take((size_t) R * 2 * FF * 4);
        pp->H = (float*) take((size_t) R * FF * 4);
        pp->Dm = (float*) take((size_t) R * N * 4);
    }
    const int64_t Rt = pp->cap_rows;
    if (!pp->p2p && pp->compact) {
        const char* v = std::getenv("STRATA_PF_PEER_SUMS");
        pp->sums = v == nullptr || std::atoi(v) != 0;
    }
    if (pp->sums) {
        const char* v = std::getenv("STRATA_PF_PEER_F16");
        pp->f16 = (v == nullptr || std::atoi(v) != 0) && N % 8 == 0;
        if (pp->f16) pp->sum16 = (uint16_t*) take((size_t) m.T_max * N * 2);
        const char* gv = std::getenv("STRATA_PF_PEER_GATHER");
        pp->gather = gv == nullptr || std::atoi(gv) != 0;
        if (pp->gather) {   // tokens and starts (<= 2 rows + 1 per group) and rows: <= 3 x the rows + 2 per expert
            pp->adds_cap = 3 * (size_t) Rt + 2 * NE + 64;
            pp->adds = (int32_t*) take(pp->adds_cap * 4);
            pp->tcur.assign((size_t) m.T_max, 0);
        }
        pp->sum = (float*) take((size_t) m.T_max * N * 4);
        pp->wk = (float*) take((size_t) m.T_max * K * 4);
        pp->pair = (int32_t*) take((size_t) Rt * 4);
    }
    pp->src = (int32_t*) take((size_t) Rt * 4);
    const uint64_t ident_rows = mmq::mmq_ids_table_rows((uint64_t) Rt, (uint64_t) m.T_max);   // + the stream-k fixup's over-read
    if (ident_rows == 0) ok = false;
    pp->ident = (int32_t*) take((size_t) ident_rows * 4);
    pp->bounds = (int32_t*) take((size_t) (2 * (NE + NE / MMQ_GROUP + 2)) * 4);
    pp->grp_gu = (uint8_t*) take(MMQ_GROUP * mp.gu_max + MMQ_TAIL);
    pp->grp_d = (uint8_t*) take(MMQ_GROUP * mp.d_max + MMQ_TAIL);
    if (ok) {
        pp->ctx = std::make_unique<mmq::Context>();
        pp->run_ctx = pp->ctx.get();
        mmq::iota(pp->ident, (int64_t) ident_rows, pp->s);
        ok = cudaStreamSynchronize(pp->s) == cudaSuccess;
    }
    if (ok && !pp->p2p) {   // the host route's mapped buffers, sized for the largest chunk
        auto host = [&](auto*& ptr, size_t& cap, size_t n) {
            if (cudaHostAlloc((void**) &ptr, n * sizeof(*ptr), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
                cudaGetLastError();
                ptr = nullptr;
                ok = false;
                return;
            }
            cap = n;
        };
        size_t bounds_cap = 0, w_cap = 0, sum_cap = 0, pair_cap = 0;
        size_t x16_cap = 0, sum16_cap = 0;
        if (pp->f16) host(pp->host_x16, x16_cap, (size_t) m.T_max * N);
        else host(pp->host_x, pp->host_x_cap, (size_t) m.T_max * N);
        if (ok && pp->sums) {
            host(pp->host_w, w_cap, (size_t) m.T_max * K);
            if (ok && pp->f16) host(pp->host_sum16, sum16_cap, (size_t) m.T_max * N);
            else if (ok) host(pp->host_sum, sum_cap, (size_t) m.T_max * N);
            if (ok) host(pp->host_pair, pair_cap, (size_t) pp->cap_rows);
            size_t adds_cap = 0;
            if (ok && pp->gather) host(pp->host_adds, adds_cap, pp->adds_cap);
        } else if (ok) {
            host(pp->host_rows, pp->host_rows_cap, (size_t) pp->cap_rows * N);
        }
        if (ok) host(pp->host_src, pp->host_src_cap, (size_t) pp->cap_rows);
        if (ok) host(pp->host_bounds, bounds_cap, PeerPrefill::kHostBounds);
        if (!ok) {
            cudaSetDevice(prev);
            err = "prefill peer: the host route's pinned buffers (" +
                  std::to_string(((size_t) pp->cap_rows * N * 4 + (size_t) m.T_max * N * 4) >> 20) + " MiB) do not fit in RAM";
            return false;
        }
    }
    size_t fb = 0, tb = 0;
    cudaMemGetInfo(&fb, &tb);
    cudaSetDevice(prev);
    if (!ok) {
        err = "prefill peer: the peer's buffers do not fit: they asked for " + std::to_string(asked >> 20) + " MiB (counted up to the one that failed) and "
              + std::to_string(fb >> 20) + " MiB are free on it - raise --peer-reserve-mib (two 12 GB cards ran with 1200; see docs/SECOND_GPU.md) "
                "or lower --peer-prefill-rows";
        return false;
    }
    std::fprintf(stderr, "strata prefill: peer GPU %d computes its experts' rows of each prompt chunk (up to %lld rows per "
                         "layer%s%s); %zu MiB left free on it\n", pp->dev, (long long) pp->cap_rows,
                 pp->p2p ? "" : (pp->sums ? (pp->f16 ? ", no P2P: through mapped host memory in FP16, one weighted sum per token back"
                                                     : ", no P2P: through mapped host memory, one weighted sum per token back")
                                          : ", no P2P: through mapped host memory"),
                 pp->compact ? (pp->ps_frac > 0.0 ? (", compact group buffers, streams " + std::to_string((int) (pp->ps_frac * 100 + 0.5)) +
                                                    "% of the primary's streamed experts through a " + std::to_string(pp->RP) + "-slot ring").c_str()
                                                 : ", compact group buffers") : "", fb >> 20);
    m.pp = std::move(pp);
    return true;
}

void Prefill::set_pinned_share(double share) { g_pinned_share = share; }
void Prefill::set_ring_override(int slots) { g_ring_override = slots > 0 ? slots : 0; }
void Prefill::set_ring_budget(int slots, int64_t small_max) {
    g_ring_budget = slots > 0 ? slots : 0;
    g_ring_small_max = small_max > 0 ? small_max : 0;
}
double Prefill::pinned_share() { return g_pinned_share; }
int64_t Prefill::stream_all_min_tokens() { return stream_all_min(); }

uint64_t Prefill::layer_major_host_bytes(int64_t n_tokens) { return layer_major_host_bytes(g_lm_geometry, n_tokens); }
uint64_t Prefill::layer_major_host_bytes(const core::ModelGeometry& g, int64_t n_tokens) {
    if (n_tokens <= 0) return 0;
    const int64_t D = dims_of(g).D;
    // every pinned host copy of a layer-major prompt: R (D floats; the norm the next layer reads is recomputed from it), the residual
    // checkpoints a looped run's later passes read (loop_ckpt_host: R_anchor, R_mprev, and R_m0 with cd), and the pass-1 record of
    // every core layer (loop_lm_rec_bytes_per_token)
    const uint64_t per = 1 + (uint64_t) loop_ckpt_host();
    return (uint64_t) n_tokens * ((uint64_t) D * 4 * per + loop_lm_rec_bytes_per_token());
}
uint64_t Prefill::layer_major_state_bytes(int64_t n_tokens) { return layer_major_state_bytes(g_lm_geometry, n_tokens); }
uint64_t Prefill::layer_major_state_bytes(const core::ModelGeometry& g, int64_t n_tokens) {
    if (n_tokens <= 0) return 0;
    const int64_t D = dims_of(g).D;
    // R, and with a loop R_anchor and R_mprev: the count the device-side sizing has always used (3 a token with a loop, cd or not)
    const uint64_t per = strata::kernels::loop_adapter().loaded() && !strata::kernels::loop_detector_shared() ? 3 : 1;
    return (uint64_t) n_tokens * (uint64_t) D * 4 * per;
}
static std::atomic<uint64_t> g_lm_host_floor{2560ull << 20};
void Prefill::set_host_floor_bytes(uint64_t bytes) { g_lm_host_floor.store(bytes); }
uint64_t Prefill::host_floor_bytes() { return g_lm_host_floor.load(); }
// the measured RAM margin (serve loop, generate.cpp): 0 until a request has measured one, so a run before that gives back
// only what it needs plus the deficit
static std::atomic<uint64_t> g_ram_margin{0};
void Prefill::set_ram_margin_bytes(uint64_t bytes) { g_ram_margin.store(bytes); }
uint64_t Prefill::ram_margin_bytes() { return g_ram_margin.load(); }
// the RAM tier's give-back and the layer-major pass hook: set by generate.cpp on the serve thread, read on that thread
static std::function<uint64_t(uint64_t)> g_ram_give_back;
static std::function<uint64_t()> g_ram_give_back_room;
static std::function<void(int64_t, int64_t)> g_on_layer_pass;
void Prefill::set_ram_give_back(std::function<uint64_t(uint64_t)> fn) { g_ram_give_back = std::move(fn); }
void Prefill::set_ram_give_back_room(std::function<uint64_t()> fn) { g_ram_give_back_room = std::move(fn); }
void Prefill::set_on_layer_pass(std::function<void(int64_t, int64_t)> fn) { g_on_layer_pass = std::move(fn); }
void Prefill::set_lm_map_store(const std::string& path, const std::string& key) {
    LmStore& st = lm_store();
    std::lock_guard<std::mutex> g(st.mu);
    st.path = path;
    st.key = key;
    st.loaded = false;
    st.values.clear();
}
static thread_local bool t_reporting_after_layers = false;
bool Prefill::reporting_after_layers() { return t_reporting_after_layers; }

// --prefill-pipe (opt-in; STRATA_PREFILL_PIPE): a layer split reads a prompt as a pipeline - stage s reads chunk c while
// stage s+1 reads chunk c-1. A stage-chunk costs its layers x (b + a C): a fixed part per chunk (b: the pass over the
// layer's experts - dequantized, or streamed over PCIe where they are not in VRAM) and a part per token (a). The prompt
// then takes about sum_i (b + a C_i) + (S - 1) max_i (b + a C_i) for chunks C_i over S stages: few large or uneven
// chunks keep the later stages waiting (a 10.7K prompt in a 7680 and a 3011 chunk over four GP100 dies: the first
// stage carried 24 of 36 s), many small ones pay b again and again. In units of a that is k r + n + (S - 1)(r + C) for
// k chunks of C tokens (the last one the rest) and r = b/a, so the rule tries every chunk count from the fewest the
// buffers allow, each chunk evened out on the 256-token grid and at least 512, and keeps the cheapest - when it beats
// today's split (chunks of `cap`, the last the rest) by 3%. r differs by an order of magnitude between rigs: ~700 tokens
// on four GP100 dies (every expert in VRAM, slow arithmetic), ~5000 on two RTX 3090 Ti (fast arithmetic, part of the
// experts streamed per chunk), and a wrong r costs (1024 on two RTX 4090: 22-36% slower). The engine neither guesses r
// nor learns it from the prompts it serves - that made a prompt's chunks, and so its output bits, depend on how busy
// the PC happened to be: setup's --calibrate measures it once (tools/calibrate.py) and writes `--prefill-pipe <r>`.
// `--prefill-pipe 1` needs no r: STRATA_PREFILL_EQUAL's rule - today's chunk count evened out, only when today's last
// chunk has stream_all_min() tokens or more.  A chunk that size streams every expert its stage does not hold, a shorter
// one only the experts it routes to: a tail of a few tokens is nearly free, and evening it out would add a full pass
// (two RTX 4090, a prompt 25 tokens past 8192: 25% slower).  --calibrate tries it like the other values.
namespace {
double g_pipe = -1.0;       // --prefill-pipe; < 0: not given (STRATA_PREFILL_PIPE, else 0)
double g_pipe_req = -1.0;   // the `pipe=` request key; < 0: none
double pipe_value() {
    if (g_pipe_req >= 0.0) return g_pipe_req;
    if (g_pipe >= 0.0) return g_pipe;
    static const double env = [] {
        const char* v = std::getenv("STRATA_PREFILL_PIPE");
        return v != nullptr && v[0] != '\0' ? std::max(0.0, std::atof(v)) : 0.0;
    }();
    return env;
}
}  // namespace
void Prefill::set_pipe(double value) { g_pipe = value; }
void Prefill::set_pipe_request(double value) { g_pipe_req = value; }
double Prefill::pipe_setting() { return pipe_value(); }
namespace {
// b/a in whole tokens: 0 for none (or NaN), at most 2^20 (llround of an infinity is undefined - `pipe=inf` parses)
int64_t ratio_tokens(double ratio) { return ratio > 0.0 ? (int64_t) std::llround(std::min(ratio, 1048576.0)) : 0; }
}  // namespace
int64_t Prefill::pipe_key(double value) { return !(value > 0.0) ? -1 : value <= 1.0 ? 0 : ratio_tokens(value); }
// In whole tokens (r rounded): integer sums and a 97/100 test, so a near-tie cannot fall one way in one build and the
// other way in another (the same chunks as the double version for every whole r: an exact 97% is not better).
int64_t Prefill::pipeline_chunk(int64_t n, int64_t cap, int stages, double ratio) {
    if (stages < 2 || n <= 0 || cap <= 0) return cap;
    const int64_t r = ratio_tokens(ratio), S1 = stages - 1;
    if (r == 0) {
        // `--prefill-pipe 1`: STRATA_PREFILL_EQUAL's rule (#693, generate.cpp equal_chunk) - today's chunk count, evened
        // out on the 256-token grid, only when today's last chunk streams every expert anyway (stream_all_min tokens or
        // more): evening a short tail out would add a full pass over the experts (two RTX 4090: 25% slower)
        const int64_t k = (n + cap - 1) / cap;
        const int64_t last = n - (k - 1) * cap;
        if (k <= 1 || last < stream_all_min()) return cap;
        const int64_t per = (n + k - 1) / k;
        return std::min(cap, ((per + 255) / 256) * 256);
    }
    auto cost = [&](int64_t c) {   // chunks of c tokens, the last the rest
        const int64_t k = (n + c - 1) / c;
        return k * r + n + S1 * (r + std::min(c, n));
    };
    const int64_t today = std::min(n, cap);
    const int64_t today_cost = cost(today);
    const int64_t k_min = (n + cap - 1) / cap;
    const int64_t k_max = ratio > 0.0 ? std::max<int64_t>(k_min, std::min<int64_t>(64, (n + 511) / 512)) : k_min;
    int64_t best = today;
    int64_t best_cost = today_cost;
    for (int64_t k = k_min; k <= k_max; ++k) {
        const int64_t c = std::min(cap, std::max<int64_t>(512, (((n + k - 1) / k + 255) / 256) * 256));
        const int64_t v = cost(c);
        if (v < best_cost) { best_cost = v; best = c; }
    }
    return (best < today && 100 * best_cost < 97 * today_cost) ? best : cap;
}
int Prefill::stage_count() const {
    int stages = 1;
    for (const Prefill* p = next_; p != nullptr; p = p->next_) ++stages;
    return stages;
}
int64_t Prefill::plan_chunk(int64_t n) const {
    const double pipe = pipe_value();
    const int stages = stage_count();
    if (pipe <= 0.0 || hand_in_ != nullptr || stages < 2) return 0;
    return pipeline_chunk(n, impl_->T, stages, pipe > 1.0 ? pipe : 0.0);
}
void Prefill::force_chunk(int64_t chunk, bool single, bool planned) {
    force_chunk_ = chunk;
    force_single_ = single;
    force_planned_ = planned;
}
void Prefill::log_plan(int64_t n, int64_t chunk, int stages) {
    const double pipe = pipe_value();
    std::fprintf(stderr, "strata prefill: %lld tokens in %lld-token chunks over %d stages (--prefill-pipe %s)\n",
                 (long long) n, (long long) chunk, stages,
                 pipe > 1.0 ? (std::to_string((long long) ratio_tokens(pipe)) + ": b/a").c_str()
                            : "1: today's chunk count, evened out");
}
int64_t Prefill::chain_experts_streamed() const {
    int64_t sum = 0;
    for (const Prefill* p = this; p != nullptr; p = p->next_) sum += p->stats_.experts_streamed;
    return sum;
}

uint64_t Prefill::bytes_needed(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk, bool src) {
    return bytes_needed_impl(g, ss, chunk, false, src);
}

// What `init` really allocates when the prompt path owns its buffers (no loan): every cudaMalloc rounds up to a 2 MiB
// page, and the ring is one allocation (carve).  `bytes_needed` stays the borrowed region's sum.
uint64_t Prefill::bytes_needed_owned(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                      bool src) {
    return bytes_needed_impl(g, ss, chunk, true, src);
}

uint64_t Prefill::bytes_needed_impl(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                    bool owned_pages, bool src) {
    const Dims dm = dims_of(g);
    const int64_t N = dm.N, HC = dm.HC, D = dm.D, LR = dm.LR, K = dm.K, FF = dm.FF;
    // the same allocation sequence as `init` (`carve`), counted - with the MoE layout `carve` picks for the same source
    const size_t T = (size_t) chunk;
    bool ok = true;
    Alloc o;
    o.count_only = true;
    if (owned_pages) o.granule = 2ull << 20;
    o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
    o.take<uint8_t>(GEMM_WS, ok);
    auto f = [&](size_t n) { o.take<float>(n, ok); };
    // `carve`'s order, buffer for buffer: emb, R, xn, grs, xn16, lo, lo16, gated, inj, mixed, mixed_bf, mixed_h,
    // bo aliases emb. This counted `xn` unconditionally (carve takes it only under STRATA_GR_UNFUSED) and never counted
    // `grs`.  Net over-count T*(D-HC)*4 bytes: 42 MB at a 1024-token chunk, 252 MB (48 Q8_0 slots) at 6144 - the
    // prompt path was told it had less room than it did.  Safe - the direction is over-estimating, and `take`
    // still bounds-checks - but it under-sizes every loan, so every chunk the scan picks is one step smaller.
    if (ring_bytes_on()) {
        f(T * N); f(T * D);
        for (int i = 0; i < loop_ckpt_loan(); ++i) f(T * D);   // R_anchor, R_mprev, (R_m0 only with cd): carve's list (aliased: R_m0 only)
        if (gr_unfused()) f(T * D);
        f(T * HC);
    } else {   // STRATA_RING_BYTES=0: 0.1.39's count
        f(T * N); f(T * D);
        for (int i = 0; i < loop_ckpt_loan(); ++i) f(T * D);   // R_anchor, R_mprev, (R_m0 only with cd): carve's list (aliased: R_m0 only)
        f(T * D);
    }
    o.take<uint16_t>(T * (D + (hc_pad() ? XN_PAD : 0)), ok); f(T * LR); o.take<uint16_t>(T * LR, ok);
    f(T * D); f(T * HC); f(T * N); o.take<uint16_t>(T * N, ok); o.take<uint16_t>(T * N, ok);
    if (mix_part_on()) { f(T * HC); o.take<uint16_t>(T * N, ok); }   // MIXPART: mix_inj, mix_part16 (carve's order)
    if (attnw_window() > 0) f(T * (size_t) attnw_window());   // ATTNW: attnw (carve's order)
    if (!emb_reuse_account()) f(T * N);   // bo: aliases emb in carve; still counted unless STRATA_EMB_REUSE_ACCOUNT=1
    const bool f16_io = prompt_f16();   // the current device's mode (the stage's), as Prefill::init will decide it
    if (bf16x2_hc(f16_io)) { o.take<uint16_t>(T * D, ok); o.take<uint16_t>(T * LR, ok); }
    if (bf16x2(f16_io)) o.take<uint16_t>(T * N, ok);
    o.take<int32_t>(T * strata::kernels::kStepCount, ok);
    strata::kernels::QsaShapes s = core::qsa_shapes(g);
    const int64_t cap = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    const int64_t max_blocks = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    o.take<uint8_t>((size_t) std::max({gdn_set_bytes(T, dm), qsa_set_bytes(T, cap, max_blocks, 256, 32, s, dm),
                                       moe_set_bytes(T, dm, g.n_expert, fused_layout(T, src, dm))}), ok);
    for (int i = 0; i < DQ; ++i) { o.take<uint16_t>((size_t) 2 * FF * N, ok); o.take<uint16_t>((size_t) N * FF, ok); }
    if (const auto& ly = strata::kernels::cpu::expert_layout(); ly.latent)   // latent-experts branch (as init)
        o.take<uint16_t>((size_t) core::latent_shared_info().groups * (size_t) ly.expert_embd * N, ok);
    if (mmq_plan(dm).any) {
        const MmqPlan& mp = mmq_plan(dm);
        const size_t ids_rows = mmq_ids_rows(T, K);
        if (ids_rows == 0) ok = false;
        o.take<int32_t>(ids_rows, ok);   // ids_identity
        o.take<int32_t>((size_t) (2 * (g.n_expert + g.n_expert / MMQ_GROUP + 2)), ok);
        o.take<uint8_t>(MMQ_GROUP * mp.gu_max + MMQ_TAIL, ok);
        o.take<uint8_t>(MMQ_GROUP * mp.d_max + MMQ_TAIL, ok);
    }
    if (owned_pages) {
        if (stage_slots(T) > 0) o.take<uint8_t>((size_t) stage_slots(T) * (size_t) MAXBLOB(), ok);   // one allocation
    } else {
        for (int i = 0; i < stage_slots(T); ++i) o.take<uint8_t>((size_t) MAXBLOB(), ok);
    }
    f(T * g.n_embd);
    f((size_t) g.hc * g.n_embd);
    // --loop-adapter: the pass-1 record is part of the loan (its small parts and, for types 4/6/7, the real outputs): the chunk and the ring are
    // sized with it, by carve's own take list (take_loop_rec)
    take_loop_rec(o, ok, (int64_t) T, (int64_t) N, nullptr);
    strata::kernels::KvHostPools stage;
    take_stage(o, ss, s, stage, ok);
    // the layer-major expert map, borrowed (carve takes it from the same loan, last); an owned layout keeps cudaMalloc
    if (!owned_pages && lm_map_budget() > 0) o.take<uint8_t>((size_t) lm_map_budget(), ok);
    return o.used + (8u << 20);   // alignment slack
}

uint64_t Prefill::bytes_needed_no_ring(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                        bool src) {
    return bytes_needed(g, ss, chunk, src) - (uint64_t) stage_slots((size_t) chunk) * (uint64_t) MAXBLOB();
}

int64_t Prefill::ring_default_slots() {
    const int r = g_pinned_share >= 0.9 ? (fused_ring() ? 1024 : 384) : 96;
    return (int64_t) std::min(r, ring_cap());
}

int64_t Prefill::ring_cap_for(int64_t old_chunk) {
    // 0.1.39b (#583, measured on the RTX 5070): giving up ring slots for a bigger chunk paid where 0.1.39's ring held
    // the chunk at 4096 or less (IQ3_XXS 32K prompts +14% to +26%: 4096/384 -> 6656/56) and lost where 0.1.39 already
    // read 6144-token chunks (the Coder: 6144/384 -> 7936/199, 32K -12%).  From kKeepRingChunk on the ring keeps its
    // 0.1.39 size and the scan only looks for a bigger chunk next to it (IQ3_XXS unpinned 6144/96 -> 6912/96: +9%).
    constexpr int64_t kKeepRingChunk = 6144;
    return old_chunk >= kKeepRingChunk ? ring_default_slots() : ring_max_slots();
}

// the unpinned arm keeps its measured 96 (the PR's rule; the byte budget would have been ~49 slots on IQ3_S)
int64_t Prefill::ring_max_slots() {
    return g_pinned_share >= 0.9 ? (int64_t) ring_budget_slots() : (int64_t) std::min(96, ring_cap());
}

int64_t Prefill::ring_slots_for(int64_t chunk) { return ring_slots((size_t) chunk); }
void Prefill::set_cpu_pool(kernels::cpu::ExpertPool* pool) { cpu_pool_ = pool; }
void Prefill::set_lookahead(core::RouterLookahead* la) { lookahead_ = la; }
void Prefill::set_prompt_taps(std::vector<int> layers, int64_t lo, int64_t hi, float* dev) {
    ptap_layers_ = std::move(layers);
    ptap_lo_ = lo;
    ptap_hi_ = hi;
    ptap_dev_ = dev;
    ptap_w_lo_ = ptap_w_hi_ = 0;
}
void Prefill::arm_cpu_share(bool applies, bool by_default) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (applies && by_default && cpu_share_explicit() == -2.0 && !g_share_default) {
        g_share_default = true;
        std::fprintf(stderr, "prefill: the CPU share is ON by default for prompt chunks below 1024 tokens (the idle CPU "
                             "takes some of the experts the GPU would stream; answers can differ slightly from 0.1.40.3, "
                             "mean KL ~0.004). STRATA_PREFILL_CPU_SHARE=0 turns it off.\n");
    }
#else
    (void) by_default;
#endif
    if (applies && cpu_share_on()) g_stream_min_share = cpu_share_max();
}

bool Prefill::ring_bytes_enabled() { return ring_bytes_on(); }
size_t Prefill::slot_guard_bytes() { return mmq::direct_slot_guard(); }

namespace {

const core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err) {
    const core::WeightRef* r = v.get(suffix);
    if (!r) err = v.name(suffix) + " is missing";
    return r;
}
bool native_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
                 std::string& err, int64_t ldy = 0, int64_t ldx = 0) {
    if (!w->native_data) { err = "prefill: " + name + " has no native GGUF blocks (run with --native)"; return false; }
    gm.native(X, w->native_type, w->native_data, Y, T, w->ne1, w->ne0, ldy, 0.0f, ldx);
    return true;
}
bool bf16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
               std::string& err, int64_t ldy = 0, const uint16_t* X_lo = nullptr, int64_t ldx = 0,
               void* stream = nullptr, bool x_f16 = false) {
    if (w->kind != core::WeightKind::Bf16InF32 || !w->data) { err = "prefill: " + name + " is not a resident BF16 tensor"; return false; }
    const uint16_t* wb = (const uint16_t*) w->data;
    if (w->q8_scale != nullptr) {
        // STRATA_HC_REQ8: the GEMM takes bf16, so the int8 codes are expanded into one reused scratch on this stream
        static uint16_t* scratch = nullptr;
        static int64_t cap = 0;
        if (w->elements > cap) {
            if (scratch) cudaFree(scratch);
            if (cudaMalloc((void**) &scratch, (size_t) w->elements * 2) != cudaSuccess) {
                scratch = nullptr; cap = 0; err = "prefill: the STRATA_HC_REQ8 scratch"; return false;
            }
            cap = w->elements;
        }
        strata::kernels::hc_q8_to_bf16(w->data, w->q8_scale, scratch, (long long) w->elements, stream);
        wb = scratch;
    }
    gm.bf16(X, wb, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy, 0.0f, ldx, x_f16);
    if (X_lo) gm.bf16(X_lo, wb, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy, 1.0f);
    return true;
}

}  // namespace

namespace {
// STRATA_PREFILL_TIMING=1: the prompt path's GPU time by phase.  Events are recorded on the compute stream in order;
// the time between two consecutive marks is charged to the phase of the first, so a gap where the GPU waits (for the
// host's expert grouping, or for an expert's copy) lands on the phase that was waiting.  Events are reused: the marks
// are folded at every MoE layer's host sync, after which all of them have completed.
enum PfPhase { kPfStart, kPfHc, kPfGdn, kPfQsa, kPfQsaIdx, kPfQsaSel, kPfQsaAttn, kPfRouter, kPfHostGroup, kPfGather,
               kPfWaitCopy, kPfDequant, kPfGemmGU, kPfGemmD, kPfCombine, kPfPle, kPfKvStage, kPfGdnConv, kPfGdnRec, kPfGdnOut,
               kPfCount };
const char* const kPfNames[kPfCount] = {"embed+steps", "hc read", "gdn", "qsa proj", "qsa indexer", "qsa select",
                                        "qsa attn", "router+shared", "host grouping", "gather", "wait copy", "dequant",
                                        "gemm gate/up", "gemm down", "combine", "ple", "kv stage", "gdn conv+gates",
                                        "gdn recurrence", "gdn out proj"};
struct PfTimer {
    bool on = std::getenv("STRATA_PREFILL_TIMING") != nullptr;
    std::vector<cudaEvent_t> ev;
    std::vector<int> ph;
    size_t used = 0;
    double ms[kPfCount] = {};
    void mark(int phase, cudaStream_t s) {
        if (!on) return;
        if (used == ev.size()) {
            cudaEvent_t e = nullptr;
            cudaEventCreate(&e);
            ev.push_back(e);
            ph.push_back(0);
        }
        ph[used] = phase;
        cudaEventRecord(ev[used], s);
        ++used;
    }
    // every recorded mark has completed (the stream was synchronized): charge the gaps, keep the last mark
    void fold() {
        if (!on || used < 2) return;
        for (size_t i = 0; i + 1 < used; ++i) {
            float t = 0.0f;
            if (cudaEventElapsedTime(&t, ev[i], ev[i + 1]) == cudaSuccess) ms[ph[i]] += t;
        }
        std::swap(ev[0], ev[used - 1]);
        std::swap(ph[0], ph[used - 1]);
        used = 1;
    }
    ~PfTimer() {
        for (cudaEvent_t e : ev) cudaEventDestroy(e);
    }
};
// multi-GPU: the peer's own timeline (STRATA_PREFILL_TIMING): marks on the peer stream, folded with the primary's
enum PePhase { kPeIdle, kPeMoeIn, kPeMoeGemm, kPeMoeOut, kPeCount };
const char* const kPeNames[kPeCount] = {"idle", "moe in", "moe gemm", "moe out"};
struct PeTimer {
    bool on = std::getenv("STRATA_PREFILL_TIMING") != nullptr;
    int dev = -1;
    std::vector<cudaEvent_t> ev;
    std::vector<int> ph;
    size_t used = 0;
    double ms[kPeCount] = {};
    void mark(int phase, cudaStream_t s) {   // the peer device is current
        if (!on) return;
        if (used == ev.size()) {
            cudaEvent_t e = nullptr;
            cudaEventCreate(&e);
            ev.push_back(e);
            ph.push_back(0);
        }
        ph[used] = phase;
        cudaEventRecord(ev[used], s);
        ++used;
    }
    void fold() {   // every mark has completed
        if (!on || used < 2) return;
        for (size_t i = 0; i + 1 < used; ++i) {
            float t = 0.0f;
            if (cudaEventElapsedTime(&t, ev[i], ev[i + 1]) == cudaSuccess) ms[ph[i]] += t;
        }
        std::swap(ev[0], ev[used - 1]);
        std::swap(ph[0], ph[used - 1]);
        used = 1;
    }
    ~PeTimer() {
        if (dev < 0) return;
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(dev);
        for (cudaEvent_t e : ev) cudaEventDestroy(e);
        cudaSetDevice(prev);
    }
};
}  // namespace

// STRATA_PROMPT_DIRECT_MIN_TOKENS: the shortest prompt whose expert reads go O_DIRECT (default 0: every prompt); read once.
// A shorter prompt reads buffered, so its experts stay in the page cache for decode.  Measured 19 Oct (16384 vs 0, 8.5k
// prompt, 10 GiB tier): buffered reading gave decode ~3% (52.8-54.3 vs 51.4-52.8 tok/s) but cost the prompt 4-5 s
// (30.8 vs 25.3 / 27.4 s), a net loss for any answer under ~10k tokens - so it is opt-in.
static int64_t prompt_direct_min_tokens() {
    static const int64_t v = [] {
        const char* e = std::getenv("STRATA_PROMPT_DIRECT_MIN_TOKENS");
        return e != nullptr ? (int64_t) std::max(0L, std::atol(e)) : (int64_t) 0;
    }();
    return v;
}
// STRATA_PREFILL_LOOKAHEAD_TOK: the look-ahead's tokens a layer. An explicit value always wins; otherwise 512, or 0 for a run
// whose prompt reads are O_DIRECT (the look-ahead only warms the page cache, which those reads skip), unless
// STRATA_PROMPT_LOOKAHEAD_IO=1 and the source warms (see below).  -1: not set.
static int prompt_lookahead_env_tokens() {
    static const int v = [] { const char* e = std::getenv("STRATA_PREFILL_LOOKAHEAD_TOK"); return e ? std::max(0, std::atoi(e)) : -1; }();
    return v;
}
// STRATA_PROMPT_LOOKAHEAD_IO=1 (opt-in, measured before it becomes a default): under the RAM-tier overlay warm() reads the
// predicted blobs ahead into the source's stage buffers (I/O threads), and with this switch the prompt's O_DIRECT copies take
// them from there (FileExpertSource::take_read_ahead), so the look-ahead keeps its 512 tokens on O_DIRECT reads too.  Read once.
static bool prompt_lookahead_io() {
    // on by default since 20 Oct (measured: see expert_source.cpp's prompt_lookahead_io); STRATA_PROMPT_LOOKAHEAD_IO=0 is off
    static const bool on = [] { const char* e = std::getenv("STRATA_PROMPT_LOOKAHEAD_IO"); return !(e != nullptr && e[0] == '0'); }();
    return on;
}

bool Prefill::prompt_tail_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PROMPT_TAIL"); return !(v != nullptr && v[0] == '0' && v[1] == '\0'); }();
    return on;
}

bool Prefill::conv_fill_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_CONV_FILL"); return v != nullptr && v[0] != '\0' && std::atoi(v) != 0; }();
    return on;
}

bool Prefill::conv_counts_on() {
    static const bool on = [] {
        // STRATA_CONV_PRELOAD is on unless set to 0 (or empty); STRATA_CONV_FILL is opt-in
        const char* f = std::getenv("STRATA_CONV_FILL"), *p = std::getenv("STRATA_CONV_PRELOAD");
        return (f != nullptr && f[0] != '\0' && std::atoi(f) != 0) || p == nullptr || p[0] == '\0' || std::atoi(p) != 0;
    }();
    return on;
}

namespace {
// STRATA_PREFILL_STANDIN (default on with decode's stand-ins, =0 off; changes the output): the decode stand-in rule (STRATA_ROUTE_RESIDENT, route_resident_k) applied to
// every prompt chunk's router top-10 before the picks are counted, grouped and dispatched, so the prompt reads fewer non-resident experts.
// The same environment as decode: STRATA_STANDIN (margin 1e30, ranks 0-9), STRATA_ROUTE_RESIDENT=<margin> (required; 0 or unset = off),
// STRATA_ROUTE_RESIDENT_RANKS=lo-hi (default 6-9), STRATA_ROUTE_RESIDENT_EDGE=<logits> (default off).  Unset: nothing here runs.
// Owned here, not in the borrowed loan: the residency row and the router's picks are small device buffers of their own (n_layers x
// n_expert int32, T x 10 int32), freed when the run ends.
struct PrefillStandin {
    bool on = false;
    float margin = 0.0f, edge = -1.0f, budget = 0.0f;   // budget: STRATA_ROUTE_BUDGET (ranks below lo; 0 = off)
    float budget_tail = 0.0f;   // STRATA_ROUTE_BUDGET_TAIL (ranks at or above lo; 0 = off)
    float wmax = strata::kernels::kStandinWmaxDefault;   // STRATA_ROUTE_WMAX (decode's weight floor: a pick at or above it stays exact; 0 = no limit)
    int lo = 6, hi = 9;
    int64_t n_expert = 0;
    int64_t picks = 0, reads_saved = 0;   // the run's totals: picks replaced; distinct (layer, expert) reads avoided
    int32_t* res = nullptr;               // device: the residency rows, one layer's row uploaded before its stand-ins
    int32_t* pre = nullptr;               // device: the router's own top-10 of the chunk (before the stand-ins)
    int32_t* needed = nullptr;            // device: STRATA_PREFILL_STANDIN_AGREE's scratch, n_expert int32
    bool agree = false;                   // STRATA_PREFILL_STANDIN_AGREE=1: an expert is read or replaced for every token alike (standin_agree)
    bool only = false;                    // STRATA_PREFILL_STANDIN_ONLY=1: every pick goes to a resident expert, nothing is read (standin_only; no agree)
    std::vector<int32_t> pre_h;           // host: `pre` after the layer's sync (the router's picks, the counts' "wanted")
    std::vector<char> before, after;      // host: distinct experts of one layer, the router's picks and the dispatched ones

    PrefillStandin(int64_t n_layers, int64_t ne, int64_t T, bool residency, int64_t K) {
        // default on since 21 Oct (=0 off): short prompts read 35-45% faster (81-118 tokens: 2.3-2.8 s -> 1.3-1.8 s), answers read
        // clean (code, maths, prose, an 8.5k summary).  Unset, it follows decode: on exactly when decode's stand-ins are on.
        hi = (int) K - 1;   // the last rank a stand-in may replace: the top-k's last (Qwen3.8 10 -> 9; Qwen4 8 -> 7). The kernels stop at r < K anyway
        const char* si = std::getenv("STRATA_PREFILL_STANDIN");
        if (si != nullptr && std::atoi(si) == 0) return;
        if (si == nullptr) {
            const char* rr = std::getenv("STRATA_ROUTE_RESIDENT");
            const char* sa = std::getenv("STRATA_STANDIN");
            if (!((rr != nullptr && std::atof(rr) > 0.0) || (sa != nullptr && std::atoi(sa) != 0))) return;   // decode's stand-ins off: so is this
        }
        // decode's own parse (verify.cpp route_resident_cfg), so prefill and decode follow one configuration
        if (const char* v = std::getenv("STRATA_STANDIN"); v != nullptr && std::atoi(v) != 0) { margin = 1e30f; lo = 0; hi = strata::core::model_last_rank(9); }
        if (const char* v = std::getenv("STRATA_ROUTE_RESIDENT")) margin = (float) std::atof(v);
        if (const char* v = std::getenv("STRATA_ROUTE_RESIDENT_RANKS")) { std::sscanf(v, "%d-%d", &lo, &hi); strata::core::clamp_rank_range(lo, hi, "STRATA_ROUTE_RESIDENT_RANKS"); }
        lo = strata::core::clamp_rank(lo);   // the defaults (6-9) too: the last rank is the model's (k-1)
        hi = strata::core::clamp_rank(hi);
        if (const char* v = std::getenv("STRATA_ROUTE_RESIDENT_EDGE")) edge = (float) std::atof(v);
        if (const char* v = std::getenv("STRATA_ROUTE_BUDGET")) budget = std::max(0.0f, (float) std::atof(v));   // as decode's route_resident_cfg
        if (const char* v = std::getenv("STRATA_ROUTE_BUDGET_TAIL")) budget_tail = std::max(0.0f, (float) std::atof(v));   // as decode's
        wmax = strata::kernels::standin_wmax_default((int) K);   // unset: by the model's top-k, as decode's
        if (const char* v = std::getenv("STRATA_ROUTE_WMAX")) wmax = std::max(0.0f, (float) std::atof(v));   // as decode's (verify.cpp)
        // STRATA_ROUTE_BUDGET_DYN: prompt reading keeps STRATA_ROUTE_BUDGET when set, else its b_lo (the decode rule is not used here)
        if (std::getenv("STRATA_ROUTE_BUDGET") == nullptr) {
            if (const char* d = std::getenv("STRATA_ROUTE_BUDGET_DYN")) {
                float hi = 0.0f, gap = 0.0f, lo = 0.0f;
                if (std::sscanf(d, "%f,%f,%f", &hi, &gap, &lo) >= 3) budget = std::max(0.0f, lo);
            }
        }
        if (!residency || margin <= 0.0f) {
            std::fprintf(stderr, "strata prefill: STRATA_PREFILL_STANDIN needs the expert cache and STRATA_ROUTE_RESIDENT=<margin> "
                                 "(> 0): off for this run\n");
            return;
        }
        if (cudaMalloc((void**) &res, (size_t) n_layers * (size_t) ne * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc((void**) &pre, (size_t) T * K * sizeof(int32_t)) != cudaSuccess) {
            (void) cudaGetLastError();
            std::fprintf(stderr, "strata prefill: STRATA_PREFILL_STANDIN: the residency buffers could not be allocated; off for this run\n");
            if (res != nullptr) cudaFree(res);
            res = nullptr;
            return;
        }
        n_expert = ne;
        // ON by default since 21 Nov (STRATA_PREFILL_STANDIN_AGREE=0 turns it off): an expert is read or replaced for every token alike.  Measured on Qwen UD-Q4_K_XL, 13.5K-token documents with
        // four questions each: picks replaced ~1,555,000 -> ~1,700 per prompt with the expert reads saved unchanged (733-796 -> 795-852), prompt time the same, every number in the answers
        // correct in all three variants (exact prefill, the old stand-ins, agree).  Not run yet with short prompts, --batch or the latent model.
        const char* ag = std::getenv("STRATA_PREFILL_STANDIN_AGREE");
        if ((ag == nullptr || std::atoi(ag) != 0) && cudaMalloc((void**) &needed, (size_t) ne * sizeof(int32_t)) == cudaSuccess) agree = true;
        else (void) cudaGetLastError();
        // STRATA_PREFILL_STANDIN_ONLY=1 (default off): the stand-ins-only read of a background prompt, see the chunk's stand-in call.  Not with the agree rule
        if (const char* so = std::getenv("STRATA_PREFILL_STANDIN_ONLY"); so != nullptr && std::atoi(so) != 0) only = true;
        if (only) agree = false;
        pre_h.resize((size_t) T * K);
        before.resize((size_t) ne);
        after.resize((size_t) ne);
        on = true;
    }
    ~PrefillStandin() {
        if (res != nullptr) cudaFree(res);
        if (pre != nullptr) cudaFree(pre);
        if (needed != nullptr) cudaFree(needed);
    }
    PrefillStandin(const PrefillStandin&) = delete;
    PrefillStandin& operator=(const PrefillStandin&) = delete;

    // one layer's tally, after the dispatch's counts: `post` are the ids the prompt dispatches (the stand-ins applied), `pre_ids` the
    // router's own.  Picks replaced, and the distinct non-resident experts the layer reads before and after.
    void tally(int64_t n, const int32_t* post, const int32_t* pre_ids, const int32_t* res_row) {
        std::fill(before.begin(), before.end(), 0);
        std::fill(after.begin(), after.end(), 0);
        for (int64_t i = 0; i < n; ++i) {
            if (pre_ids[i] != post[i]) ++picks;
            if (pre_ids[i] >= 0 && pre_ids[i] < n_expert) before[(size_t) pre_ids[i]] = 1;
            if (post[i] >= 0 && post[i] < n_expert) after[(size_t) post[i]] = 1;
        }
        int64_t nb = 0, na = 0;
        for (int64_t e = 0; e < n_expert; ++e) {
            if (res_row[e] >= 0) continue;   // resident: no read either way
            nb += before[(size_t) e];
            na += after[(size_t) e];
        }
        reads_saved += nb - na;
    }
    void report() const {
        if (on)
            std::fprintf(stderr, "strata prefill: stand-ins: %lld picks replaced, %lld expert reads saved (STRATA_PREFILL_STANDIN%s%s)\n",
                         (long long) picks, (long long) reads_saved, agree ? ", agree" : "", only ? ", only" : "");
    }
};
}  // namespace

struct Prefill::MultiCtx {
    std::function<bool(size_t, const float*, int64_t, std::string&)> on_job;
    std::vector<int64_t> len;
    std::vector<core::SessionState*> ss;
    std::vector<std::array<int32_t, 2>> prev0, prev_out;
};

bool Prefill::run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    // solid.cpp's silent-corruption bug class (a failed prefill copy still published its slot): a copy call that RETURNS an error (an argument error is not
    // a stream error, so the stream check at the end of the chunk does not see it) is recorded here and fails the request, loudly
    std::atomic<int> copy_bad{0};
    auto note_copy = [&](cudaError_t ce) {
        if (ce != cudaSuccess) {
            int none = 0;
            copy_bad.compare_exchange_strong(none, (int) ce);
            (void) cudaGetLastError();
        }
    };
    auto xcopy = [&](void* dst, const void* src, size_t bytes, cudaStream_t st) {
        static const int fault_at = [] { const char* v = std::getenv("STRATA_PREFILL_FAULT_COPY"); return v ? std::max(0, std::atoi(v)) : 0; }();
        static std::atomic<int> n_copy{0};
        const bool inject = fault_at > 0 && n_copy.fetch_add(1) + 1 == fault_at;
        if (inject) std::fprintf(stderr, "prefill: STRATA_PREFILL_FAULT_COPY=%d: this expert copy is made to fail (a test)\n", fault_at);
        // an expert blob may sit at a STRATA_PIN_SEGS segment's edge (part locked): h2d_split copies it in runs
        note_copy(strata::core::h2d_split(inject ? nullptr : dst, src, bytes, st));
    };
    err.clear();
    // force_chunk is for this run only: taken before any early return can leave it to the next one
    const int64_t forced = hand_in_ == nullptr ? std::exchange(force_chunk_, 0) : 0;
    const bool forced_single = force_single_, forced_planned = force_planned_;
    Impl& m = *impl_;
    const core::OnDevice on_device(m.device);
    // a run that ends early (an error or a cancel: `err` is set, it was cleared above) waits for its queued GPU work before the
    // caller moves on: copies into the lent slots or writes of the loan's buffers still queued would land on the experts the
    // caller refills into those slots right after.  A run that succeeds keeps its overlap (destroyed before on_device: the
    // device is still current)
    struct DrainOnError {
        Impl& m;
        const std::string& err;
        ~DrainOnError() {
            if (err.empty()) return;
            for (cudaStream_t s : {m.cs, m.copy})
                if (s != nullptr) (void) cudaStreamSynchronize(s);
        }
    } drain_on_error{m, err};
    const core::ModelGeometry& g = *m.g;
    const Dims dm = dims_of(g);
    const int64_t N = dm.N, HC = dm.HC, D = dm.D, LR = dm.LR, K = dm.K, NE = dm.NE, ZV = dm.ZV, HV = dm.HV, FF = dm.FF;
    const int64_t KVW = dm.KV, QFULL = dm.QFULL, QW = dm.QW, IDXK = dm.IDXK, IDXQ = dm.IDXQ, CONV = dm.CONV;
    // STRATA_PROMPT_TAIL: this run's last chunk's routing starts from zero (see prompt_tail_on)
    tail_tokens_ = 0;
    tail_counts_.assign(prompt_tail_on() ? (size_t) g.n_layers * (size_t) g.n_expert : 0, 0.0f);
    core::SessionState& ss = *m.ss;
    const auto t_start = Clock::now();
    const int64_t LB = stage_lb_, LE = stage_le_;
    if (grad_on() && !(LB <= g.n_layers - 1 && g.n_layers - 1 < LE)) {   // STRATA_ROUTER_TRACE_GRAD: the last layer belongs to another stage, which records it
        static bool said = false;
        if (!said) std::fprintf(stderr, "strata: STRATA_ROUTER_TRACE_GRAD: the last layer is not on layers %lld..%lld: nothing recorded here\n",
                                (long long) LB, (long long) LE);
        said = true;
    }
    // The direct successor's future lives on the Prefill object. Intermediate
    // stages therefore do not drain the complete remaining GPU chain here.
    double host_sync_ms = 0, host_chunk_ms = 0, host_setup_ms = 0;   // STRATA_PREFILL_TIMING: the host's share
    strata::kernels::QsaShapes s = core::qsa_shapes(g);
    // read once (STRATA_KV_PREFETCH=1/0: the next streamed layer's KV prefix is staged on its own stream)
    static const bool kv_prefetch_on = [] {
        const char* e = std::getenv("STRATA_KV_PREFETCH");
        return e ? std::atoi(e) != 0 : false;
    }();
    const bool kv_prefetch = kv_prefetch_on;
    // --loop-adapter, loop types 1-4 (STRATA_LOOP_TYPE): refused at start when the type is not built or unknown (the same check as the decode's)
    if (!strata::kernels::loop_type_check(err)) return false;
    if (kv_prefetch) {
        if ((!m.kv_copy && cudaStreamCreateWithFlags(&m.kv_copy, cudaStreamNonBlocking) != cudaSuccess) ||
            (!m.kv_released && cudaEventCreateWithFlags(&m.kv_released, cudaEventDisableTiming) != cudaSuccess) ||
            (!m.kv_ready && cudaEventCreateWithFlags(&m.kv_ready, cudaEventDisableTiming) != cudaSuccess)) {
            err = "prefill: KV prefetch stream/events";
            return false;
        }
    }
    // An early return must drain DMA before the caller refills the borrowed expert slots.
    struct KvDrain {
        cudaStream_t stream;
        ~KvDrain() { if (stream) cudaStreamSynchronize(stream); }
    } kv_drain{kv_prefetch ? m.kv_copy : nullptr};
    int64_t kv_prefetches = 0;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
    // layer split: a prompt of one chunk runs the stages one after the other, so the next stage's GPU idles while
    // this one reads; it streams and computes a share of this stage's experts then (set_stage_helper), in the
    // place of a --peer-device peer, and gives the stage back its own buffers when the run ends
    // the chunk this prompt is read in: the buffers' size, or with --prefill-pipe on a layer split the one that keeps
    // every stage busy (pipeline_chunk: 1 evens today's chunk count out, a number > 1 is the rig's b/a). Only the first
    // stage chooses: a later one is handed one chunk at a time. A run the engine forced (force_chunk: one part of a
    // segment it planned on its whole length) reads in that chunk and keeps the segment's single/planned flags.
    if (forced > m.T) {
        err = "prefill: a forced chunk of " + std::to_string((long long) forced) + " tokens is larger than the buffers' " +
              std::to_string((long long) m.T);
        return false;
    }
    const int64_t planned_C = forced > 0 ? 0 : plan_chunk(n);
    const int64_t C = forced > 0 ? forced : planned_C > 0 ? planned_C : m.T;
    if (planned_C > 0 && C < std::min(n, m.T)) log_plan(n, C, stage_count());
    const bool single_chunk = hand_in_ == nullptr ? (forced > 0 ? forced_single : n <= C) : single_chunk_;
    // a read the pipe chunked takes no CPU share: its chunks overlap on the stages by design, and which stage won the
    // pool would decide which experts the CPU computed (other bits) - timing, where the chunks are a function of n
    const bool pipe_chunked = hand_in_ == nullptr ? (forced > 0 ? forced_planned : planned_C > 0 && C < std::min(n, m.T))
                                                  : pipe_chunked_;
    // a cyclic split's single-chunk read cannot also take the stage helper (its share of the experts would be computed out of
    // the visits' order): refused at the start, not skipped
    if (cyc_vis_ != nullptr && single_chunk && helper_ != nullptr && m.help_pp != nullptr) {
        err = "prefill: the stage helper cannot run with a cyclic layer split (--loop-adapter with a stage cut inside its core); "
              "use a multi-chunk prompt or drop the helper";
        return false;
    }
    const bool helped = single_chunk && bind_stage_helper(n);
    if (helped) std::swap(m.pp, m.help_pp);
    struct HelpScope {
        Impl& m;
        bool on;
        ~HelpScope() {
            if (!on) return;
            const core::OnDevice d(m.pp->dev);   // its work is done before the stage hands over; settle its streams
            cudaStreamSynchronize(m.pp->s_cp);
            cudaStreamSynchronize(m.pp->s_out);
            cudaStreamSynchronize(m.pp->s);
            std::swap(m.pp, m.help_pp);
        }
    } help_scope{m, helped};
    PfTimer pt;
    const bool pt_print = pt.on;   // (the log is STRATA_PREFILL_TIMING's; the wait probe times without it)
    if (wait_probe_) pt.on = true;
    last_wait_ = {};
    PeTimer pe;
    if (m.pp) pe.dev = m.pp->dev; else pe.on = false;
    const cudaStream_t cs = (cudaStream_t) m.cs;
    // the MMQ row table lives in the borrowed cache slots, which the refill after a prompt overwrites with experts:
    // write it again for every prompt (a layout is reused as long as the chunk and the slots are the same)
    // STRATA_PREFILL_STANDIN (opt-in; off = nothing below runs): the stand-ins of each MoE layer's chunk, see PrefillStandin
    PrefillStandin sa(g.n_layers, g.n_expert, m.T, m.host_res != nullptr && m.cache != nullptr, dm.K);
    if (m.ids_identity != nullptr) mmq::iota(m.ids_identity, (int64_t) mmq_ids_rows((size_t) m.T, dm.K), m.cs);
    // The PLE rows of a chunk are read from the model file on the host (an SSD read per missed row): the chunk
    // after this one is read on a thread while the GPU runs this one, into the other of two buffers.  The rows
    // depend only on the tokens (the two before a position name its n-grams), so this is the same data.
    core::SessionState& ss_main = ss;   // (co-prefill: run_chunk shadows `ss` with the chunk's own session)
    const bool ple_on = ss.ple.ready() && LB <= 1 && 1 < LE && (cyc_vis_ == nullptr || cyc_vis_->ple);
    // the PLE block batched over the chunk: the pinned postops and a BF16 or GGUF-native key (else token by token);
    // STRATA_PLE_BATCH=0 keeps the per-token block (the A/B)
    static const bool ple_batch_env = [] {
        const char* v = std::getenv("STRATA_PLE_BATCH");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const bool ple_batch = ple_on && ple_batch_env && strata::kernels::ple_native_postops_enabled() &&
                           (ss.ple.w.key_bf16 != nullptr || ss.ple.w.key_native_data != nullptr) &&
                           m.region_bytes / ((uint64_t) (3 * g.hc * g.n_embd + g.n_embd + 4) * 4 + (uint64_t) g.n_embd * 2 + 4096) >= 64;
    const int32_t prev0[2] = {prev[0], prev[1]};
    auto ple_gather = [this, &m, &ss, tokens, n, prev0, C](int64_t c0, int buf, std::string& e) -> bool {
        const int64_t T = multi_ != nullptr ? multi_->len[(size_t) (c0 / C)] : std::min(C, n - c0);
        auto at = [&](int64_t i) { return i < 2 ? prev0[i] : (int32_t) tokens[i - 2]; };   // prev0, then the tokens
        int32_t pv[2] = {at(c0), at(c0 + 1)};
        if (multi_ != nullptr) {   // co-prefill: a job starts from its own session's history, not from the job before it in the padded array
            pv[0] = multi_->prev0[(size_t) (c0 / C)][0];
            pv[1] = multi_->prev0[(size_t) (c0 / C)][1];
        }
        for (int64_t t = 0; t < T; ++t) {
            const int32_t tok = (int32_t) tokens[c0 + t];
            strata::kernels::ngram_rows(&tok, pv, 1, ss.ple.consts,
                                        m.ple_rows[buf].data() + t * strata::kernels::PLE_N_HEADS);
            pv[0] = pv[1];
            pv[1] = tok;
        }
        return ss.ple.table->gather_batch(m.ple_rows[buf].data(), (size_t) T, m.ple_emb_host[buf], e);
    };
    std::string ple_next_err;
    std::future<bool> ple_next;             // declared after everything it reads: an early return waits for it
    int ple_buf = 0;

    if (hand_in_ == nullptr) stopped_at_ = -1;
    // Per-run O_DIRECT decision for the prompt's expert reads (the source's flag, read by prompt_copies at the stager's and
    // the jobs' decisions below). Only the first stage decides, for the shared source; prompt_total_ is the whole prompt on a
    // layer split, else this run's n.  The look-ahead count follows it (la_tok, below).
    int la_tok = 512;
    if (m.src != nullptr) {
        if (hand_in_ == nullptr) {
            const int64_t whole = std::max<int64_t>(prompt_total_, n);
            const int64_t min_tok = prompt_direct_min_tokens();
            m.src->set_prompt_direct_active(whole >= min_tok);
            if (pos0 == 0) {   // once per prompt: its read path and why
                const char* how = m.src->prompt_direct_on()
                    ? "unbuffered (O_DIRECT)"
                    : (whole >= min_tok ? "buffered (the O_DIRECT reader is not open)" : "buffered");
                std::fprintf(stderr, "strata prefill: the prompt's %lld tokens read experts %s: %s\n", (long long) whole, how,
                             m.src->prompt_direct_on() ? "a prompt of at least STRATA_PROMPT_DIRECT_MIN_TOKENS (page cache left to decode for shorter ones)"
                             : whole >= min_tok ? "O_DIRECT is off for this model or tier, so the page cache is used"
                                                : ("a prompt under STRATA_PROMPT_DIRECT_MIN_TOKENS=" + std::to_string((long long) min_tok) + ", its pages stay cached for decode").c_str());
            }
        }
        // O_DIRECT prompt reads: 0 (the look-ahead only warms the page cache, which they skip), unless the switch is on and the
        // source warms (warm() reads the predicted blobs into the stage buffers, and the prompt's copies take them from there).
        la_tok = prompt_lookahead_env_tokens() >= 0 ? prompt_lookahead_env_tokens()
                 : (m.src->prompt_direct_on() && !(prompt_lookahead_io() && m.src->warms()) ? 0 : 512);
    } else if (prompt_lookahead_env_tokens() >= 0) {
        la_tok = prompt_lookahead_env_tokens();
    }
    // ---- the chunks.  A chunk's work runs in one of four phases: FULL (the default: every step of the chunk, in the
    // order it always ran), and the layer-major path (STRATA_PREFILL_LAYER_MAJOR=1, see the driver below): SETUP (the
    // embeddings, the PLE rows and the QSA step records; the residual goes to the host), LAYER (the residual and the step
    // records come back from the host; this layer's body runs; the residual goes
    // back) and TAIL (the residual comes back and the chunk is reported).  Each phase runs the default's statements, in order.
    enum LmPhase : int { PH_FULL = 0, PH_SETUP = 1, PH_LAYER = 2, PH_TAIL = 3 };
    struct LmHost {   // the layer-major path's pinned host copies, its event, and the expert map's device buffer
        float* R = nullptr;        // every chunk's residual: T * D floats per chunk, in token order
        float* grs = nullptr;      // the row scales a layer's last write leaves for the next layer's first half: T * HC
        uint16_t* xn = nullptr;    // the xn16 image of the same: T * xs per chunk (xs: the widest row stride)
        uint16_t* xnlo = nullptr;  // its low part (bf16x2 only): T * D per chunk
        float* anchor = nullptr;   // --loop-adapter: R_anchor of every chunk (n * D floats, token order; none on the GPU)
        float* mprev = nullptr;    // --loop-adapter: R_mprev of every chunk, the same layout
        float* m0 = nullptr;       // --loop-adapter with cd: R_m0 of every chunk, the same layout (the last pass's contrastive mix reads it)
        // --loop-adapter: the pass-1 record of every core layer, for the first `nrec` tokens (loop_lm_rec_bytes_per_token): [core layer][nrec]
        // router picks (10 int32 each), [core layer][nrec] substitute bits, and with the keeping types [core layer][nrec][10][n_embd] fp16 real
        // outputs.  A keeping type keeps it only as far as the RAM that is free above the floor reaches (the admission in run_impl): a token past
        // nrec has no record, its picks are -1 in the device table, so the later pass routes it as type 2 does (no reuse, no substitute to keep).
        // loop_rec says the loop keeps the record (true also with nrec 0: the rows still take their -1 picks, so the flag is not the pointers).
        int32_t* orig_h = nullptr;
        uint16_t* sub_h = nullptr;
        uint16_t* rec_h = nullptr;
        bool loop_rec = false;
        int64_t nrec = 0;
        // the first n_dev tokens' state is on the GPU instead (the loan's tail, Impl::lm_dev; not freed here): the four
        // device arrays hold n_dev tokens each, and the host arrays above hold tokens [n_dev, n)
        int64_t n_dev = 0;
        float* Rd = nullptr;
        float* grsd = nullptr;
        uint16_t* xnd = nullptr;
        uint16_t* xnlod = nullptr;
        // step 2 (LmStage): two staging slots of one chunk's R each, on the GPU (carved from the loan's tail before the
        // device arrays above; not freed here). Null when the host part is not staged.
        float* stg[2] = {nullptr, nullptr};
        cudaEvent_t ev = nullptr;  // recorded after a layer's last compute: the map's readers are done
        uint8_t* map = nullptr;    // the expert map: a layer's streamed experts, kept for the chunks after its first
        bool map_shared = false;   // the map is the borrowed loan's slice (Impl::lm_map): owned by the loan, not freed here
        ~LmHost() {
            if (R) cudaFreeHost(R);
            if (grs) cudaFreeHost(grs);
            if (xn) cudaFreeHost(xn);
            if (xnlo) cudaFreeHost(xnlo);
            if (anchor) cudaFreeHost(anchor);
            if (mprev) cudaFreeHost(mprev);
            if (m0) cudaFreeHost(m0);
            if (orig_h) cudaFreeHost(orig_h);
            if (sub_h) cudaFreeHost(sub_h);
            if (rec_h) cudaFreeHost(rec_h);
            if (ev) cudaEventDestroy(ev);
            if (map && !map_shared) cudaFree(map);
        }
    } lmh;
    struct LmSync {   // an early return drains the layer-major copies before their host and device buffers go
        cudaStream_t s = nullptr;
        ~LmSync() { if (s) cudaStreamSynchronize(s); }
    } lm_sync;
    // step 2: the host part's residual copies run on their own stream, through two GPU staging slots (LmHost::stg), so they
    // overlap the compute on cs. Slot = host chunk index & 1. Each event orders one hand-off; the copy stream's order makes a
    // slot's next H2D wait for the previous chunk's D2H from it.
    struct LmStage {
        cudaStream_t s = nullptr;                  // cudaStreamNonBlocking: the copy stream
        cudaEvent_t in[2] = {nullptr, nullptr};    // on s, after a slot's H2D: cs waits on it before it reads the slot
        cudaEvent_t out[2] = {nullptr, nullptr};   // on cs, after a slot's D2D write: s waits on it before the D2H
        cudaEvent_t ready = nullptr;               // on cs, after the SETUP passes: s waits on it before the first H2D
        cudaEvent_t done = nullptr;                // on s, after a layer's last D2H: cs waits on it at the layer's end
        ~LmStage() {   // before lmh's host buffers go (declared after lmh): the copy stream is drained first
            if (s) cudaStreamSynchronize(s);
            for (cudaEvent_t e : in) if (e) cudaEventDestroy(e);
            for (cudaEvent_t e : out) if (e) cudaEventDestroy(e);
            if (ready) cudaEventDestroy(ready);
            if (done) cudaEventDestroy(done);
            if (s) cudaStreamDestroy(s);
        }
    } lm_stage;
    bool lm_stage_on = false;               // the host part goes through lm_stage (set with the carve in the setup below)
    bool lm_on = false;                     // the expert map: this run's layer-major passes
    size_t lm_cap = 0, lm_used = 0, lm_reused = 0, lm_twice = 0;
    std::vector<int64_t> lm_off;            // per expert: its offset in the map for the current layer, or -1
    std::vector<char> lm_seen;              // per expert: streamed earlier in the current layer's pass (the "streamed twice" count)
    std::vector<int32_t> lm_steps;          // every token's QSA step records (a layer's pass uploads its chunk's)
    std::vector<char> lm_carry;             // per chunk: the layer's last write normed R for the next layer's first half (step 1: recomputed there, not carried)
    const size_t lm_xs = (size_t) (D + (hc_pad() ? XN_PAD : 0));
    // the layer-major passes' residual traffic: bytes, and CUDA event pairs around each pass's copy-in and copy-out groups
    // (on cs, the compute stream: these copies do not overlap compute, so their time adds to the prompt's)
    uint64_t lm_copy_bytes = 0;        // host<->device
    uint64_t lm_dev_copy_bytes = 0;    // device-to-device: the chunks whose state is on the GPU (LmHost::n_dev)
    std::vector<std::pair<cudaEvent_t, cudaEvent_t>> lm_copy_ev;
    // STRATA_PREFILL_PHASE_TIMERS=1 (diagnosis, off by default): the layer-major passes' compute, split by category.  ph(c)
    // records an event on cs at a step's start, and the time from one mark to the next is charged to the first one's category
    // (PT_END closes a pass).  The events are read once, after the layer loop; the passes add no sync.
    enum : int { PT_OTHER = 0, PT_ATTN, PT_GDN, PT_ROUTER, PT_WAIT, PT_EXPERTS, PT_SHARED, PT_END = -1 };
    static const bool phase_timers = [] { const char* e = std::getenv("STRATA_PREFILL_PHASE_TIMERS"); return e != nullptr && e[0] == '1'; }();
    // the copy issuer's waits, timed only under phase_timers (no clock reads otherwise): the ring-full spin (the issuer is
    // ahead of the compute by a whole ring) and the host staging wait (the blob is not yet read from the drive).  Which of
    // the two the issuer waits on decides the fix for the prompt's GPU idle (nsys 20 Oct: 4.46 s idle of 15.08 s on the
    // 8.5k prompt, mostly before the expert H2D copies): a deeper ring if it is the ring, faster staging if it is the host.
    std::atomic<int64_t> iss_ring_us{0}, iss_stage_us{0};
    // the layer-major staging wait, timed only under phase_timers: stage_one's unpinned branch waits for the stager on the
    // thread that launches the kernels, so it is GPU idle directly (the nsys gaps before the H2D copies, 20 Oct).  The
    // counts: experts staged through the host, DMA'd from the pinned arena, and resident or reused (no copy at all).
    std::atomic<int64_t> iss_lm_stage_us{0}, lm_staged_n{0}, lm_dma_n{0}, lm_skip_n{0};
    struct PhTimers {
        std::vector<cudaEvent_t> pool;              // the events, grown as marks need them; destroyed on exit
        std::vector<std::pair<int, size_t>> marks;  // (category, pool index), in order over all passes
        size_t used = 0;
        int64_t passes = 0;
        ~PhTimers() { for (cudaEvent_t e : pool) cudaEventDestroy(e); }
    } ph_t;
    auto lm_mark = [&](bool begin) {
        if (!phase_timers) return;   // the copy timing is part of STRATA_PREFILL_PHASE_TIMERS (off by default: no events)
        cudaEvent_t e = nullptr;
        if (cudaEventCreate(&e) != cudaSuccess) { (void) cudaGetLastError(); return; }
        cudaEventRecord(e, cs);
        if (begin) lm_copy_ev.push_back({e, nullptr});
        else if (!lm_copy_ev.empty() && lm_copy_ev.back().second == nullptr) lm_copy_ev.back().second = e;
        else cudaEventDestroy(e);
    };
    auto lm_copy_s = [&](cudaStream_t st, void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) -> bool {
        if (kind == cudaMemcpyDeviceToDevice) lm_dev_copy_bytes += bytes;
        else lm_copy_bytes += bytes;
        if (bytes == 0 || cudaMemcpyAsync(dst, src, bytes, kind, st) == cudaSuccess) return true;
        err = std::string("prefill: the layer-major copy failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    };
    auto lm_copy = [&](void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) -> bool {
        return lm_copy_s(cs, dst, src, bytes, kind);
    };
    // a chunk's state at token c0, `w` elements a token: the GPU array for the first lmh.n_dev tokens, else the host array
    // (which starts at token n_dev); and the copy kind for it (device-to-device on the GPU, the given direction otherwise)
    auto lm_at = [&](auto* host, auto* dev, int64_t c0, size_t w) {
        return c0 < lmh.n_dev ? dev + (size_t) c0 * w : host + (size_t) (c0 - lmh.n_dev) * w;
    };
    auto lm_kind = [&](int64_t c0, cudaMemcpyKind k) { return c0 < lmh.n_dev ? cudaMemcpyDeviceToDevice : k; };
    // step 2: a host chunk's R into its staging slot, on the copy stream (the slot's previous D2H is ahead of it there)
    auto lm_fetch = [&](int64_t c0) -> bool {
        const int64_t T = std::min(C, n - c0);
        const int slot = (int) ((c0 / C) & 1);
        if (!lm_copy_s(lm_stage.s, lmh.stg[slot], lmh.R + (size_t) (c0 - lmh.n_dev) * D, (size_t) T * D * 4, cudaMemcpyHostToDevice))
            return false;
        if (cudaEventRecord(lm_stage.in[slot], lm_stage.s) != cudaSuccess) {
            err = std::string("prefill: the layer-major staging event failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        return true;
    };
    bool lm_skip_cpu_share = false;   // set once the layer-major path is taken: its chunks do not hold the CPU pool
    // ---- THE PASS CHOICE of this read (PfRun; docs/OWN_MODE_LEARNER.md 9.14).  Configured below, once the read's path is known; every function here
    // does nothing unless pfr.on / pfr.decide say so, so a read without STRATA_LOOP_SKIP / STRATA_LOOP_MORE runs the code it always ran.
    PfRun pfr;
    // The host decision at the boundary before pass p (0-based, p >= 1) over the rows [r0, r1) of this read: 1 = stop (pass p and the later ones do
    // not run), 0 = run, -1 = error (err set).  One host wait on the compute stream (the per-row changes of the pass before are copied to pinned
    // memory on it): once per segment of a layer-major read, once per chunk of a chunk-major one.
    auto pf_cut = [&](int p, int64_t r0, int64_t r1) -> int {
        PfLearn& L = m.pf_learn;
        if (!pfr.lm && p == 1) pfr.shadow = L.shadow_next();   // chunk-major: a new unit starts here (layer-major: set once at the read's start)
        if (cudaStreamSynchronize(cs) != cudaSuccess) {
            err = std::string("prefill: the pass choice's wait: ") + cudaGetErrorString(cudaGetLastError());
            return -1;
        }
        const double sm = pf_summary(pfr.chg + (size_t) (p - 1) * (size_t) pfr.rows + (size_t) r0, r1 - r0);
        return pfr.decide && pfr.retain && L.stop_at(p, sm, pfr.shadow) ? 1 : 0;
    };
    // The unit's end (r0..r1: its rows; krun: the passes it ran): the learner takes its summaries.  Measure-only reads have no learner.
    auto pf_unit_done = [&](int64_t r0, int64_t r1, int krun) {
        if (!pfr.on || !pfr.decide) return;
        (void) cudaStreamSynchronize(cs);   // the last pass's row changes are copies in flight (one wait per unit; a layer-major read waited already)
        std::vector<double> sums((size_t) pfr.N, (double) NAN);
        std::vector<char> has((size_t) pfr.N, 0);
        for (int j = 0; j < pfr.N; ++j) {
            sums[(size_t) j] = pf_summary(pfr.chg + (size_t) j * (size_t) pfr.rows + (size_t) r0, r1 - r0);
            has[(size_t) j] = sums[(size_t) j] == sums[(size_t) j] ? 1 : 0;
        }
        m.pf_learn.end_unit(krun, pfr.shadow, has[0] != 0, sums[0], sums, has);
        ++pfr.units_read;
        pfr.k_read[(size_t) std::max(1, std::min(krun, pfr.N))] += 1;
    };
    // The GDN state of a unit that stopped after pass jrun: every core GDN layer's conv history and recurrent state in the slots of the passes
    // pfrom.. are copied from the slot of pass jrun, which holds the state after this unit's tokens (the read walks the tokens in order, per layer
    // in a layer-major read).  An approximation (docs 9.14): the later pass's own earlier history in the slot is replaced.
    auto pf_fill_gdn = [&](int jrun, int pfrom) -> bool {
        pf_say_approximation();
        for (size_t gi = 0; gi < pfr.core_g.size(); ++gi) {
            const int64_t src = pfr.gslot[gi][(size_t) jrun];
            for (int q = pfrom; q < pfr.N; ++q) {
                const int64_t dst = pfr.gslot[gi][(size_t) q];
                if (cudaMemcpyAsync(ss_main.gdn_state + (size_t) (dst - ss_main.gdn_ord0) * gdn_floats,
                                    ss_main.gdn_state + (size_t) (src - ss_main.gdn_ord0) * gdn_floats, (size_t) gdn_floats * 4,
                                    cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                    err = std::string("prefill: the pass choice's GDN state copy failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            }
        }
        return true;
    };
    // The K/V of a unit that stopped after pass jrun, one chunk [c0, c0 + T): the rows the last run pass stored (kept by the visit: pfr.ret) are
    // appended to the slot of each pass pfrom.. with the visit's own append calls at the same cells (no staging pool: nothing attends here), then
    // the indexer's key rows go through the same batch append.  The chunks of a unit come in order, so the slot's indexer tail and pooled blocks
    // advance as they would have.  The scratch is the visit's (m.Kc, m.Vc, m.idx_raw), idle between two steps on the one stream.
    auto pf_fill_chunk = [&](int64_t c0, int jrun, int pfrom) -> bool {
        (void) jrun;   // (the rows kept are the last run pass's, that is pass jrun's: each visit overwrote the copy)
        const int64_t T = std::min(C, n - c0), p0 = pos0 + c0;
        const int64_t rr = pfr.lm ? c0 : 0;   // the first retained row of this chunk
        const size_t per_layer = (size_t) pfr.ret_rows * (size_t) (2 * KVW + pfr.idx_w);
        for (size_t qi = 0; qi < pfr.core_q.size(); ++qi) {
            const int64_t l = pfr.core_q[qi];
            const core::LayerView v(*m.wt, l);
            const core::WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
            if (!wikn) return false;
            const float* kr = pfr.ret + qi * per_layer + (size_t) rr * KVW;
            const float* vr = pfr.ret + qi * per_layer + (size_t) pfr.ret_rows * KVW + (size_t) rr * KVW;
            const float* ir = pfr.ret + qi * per_layer + (size_t) pfr.ret_rows * 2 * KVW + (size_t) rr * pfr.idx_w;
            if (cudaMemcpyAsync(m.Kc, kr, (size_t) T * KVW * 4, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
                cudaMemcpyAsync(m.Vc, vr, (size_t) T * KVW * 4, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
                cudaMemcpyAsync(m.idx_raw, ir, (size_t) T * pfr.idx_w * 4, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
                err = std::string("prefill: the pass choice's K/V rows could not be uploaded: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            for (int q = pfrom; q < pfr.N; ++q) {
                const core::QsaState& st = ss_main.qsa_states[(size_t) pfr.qslot[qi][(size_t) q]];
                const bool mirror = st.host.present();
                if (st.kv_hybrid) {   // K8V4: K INT8 unrotated, V rotated Q4_0 (the rows kept are already rotated where the visit rotates them)
                    const strata::kernels::KvHostPools hk = strata::kernels::kv_hybrid_k_half(st.host), hv = strata::kernels::kv_hybrid_v_half(st.host);
                    kv_append(m.Kc, m.Kc, T, p0, st.page_table, s.page_size, nullptr, nullptr, st.k_q, st.k_q, st.k_scale, st.k_scale, cs,
                              mirror ? &hk : nullptr, nullptr);
                    strata::kernels::kv_append_q4(st.v_q4, st.v_q4, st.page_table, p0, T, m.Vc, m.Vc, s, cs, mirror ? &hv : nullptr, nullptr);
                } else if (st.kv_q4) {
                    strata::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, p0, T, m.Kc, m.Vc, s, cs, &st.host, nullptr);
                } else {
                    kv_append(m.Kc, m.Vc, T, p0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool, st.kv_int8 ? nullptr : st.v_pool,
                              st.k_q, st.v_q, st.k_scale, st.v_scale, cs, &st.host, nullptr);
                }
                try {
                    const strata::kernels::QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                    strata::kernels::native_qsa_indexer_append_batch(m.idx_raw, T, p0, 0, (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                                     strata::kernels::rope_scaling(), cs);
                } catch (const std::exception& e) { err = std::string("prefill pass choice (indexer): ") + e.what(); return false; }
            }
        }
        return true;
    };
    auto run_chunk = [&](int64_t c0, int phase, int64_t lay) -> bool {
        const int64_t ci = c0 / C;
        const bool mj = multi_ != nullptr;   // co-prefill: this chunk is a whole prompt of its own session
        const int64_t T = mj ? multi_->len[(size_t) ci] : std::min(C, n - c0), p0 = mj ? 0 : pos0 + c0;
        // STRATA_KV_GROW_DEBUG=1 (debug aid): the highest K/V cell this chunk writes, against the cells the elastic K/V has mapped
        static const bool kv_grow_dbg = [] { const char* e = std::getenv("STRATA_KV_GROW_DEBUG"); return e != nullptr && e[0] == '1'; }();
        if (kv_grow_dbg)
            std::fprintf(stderr, "strata kv-grow debug: prefill chunk phase %d writes cells %lld..%lld (max cell id %lld), mapped %lld cells\n",
                         phase, (long long) p0, (long long) (p0 + T - 1), (long long) (p0 + T - 1),
                         (long long) core::qsa_kv_elastic_cells());
        core::SessionState job_ss;
        if (mj) {
            job_ss = *multi_->ss[(size_t) ci];
            job_ss.ple = ss_main.ple;                                  // the main session's PLE tables and scratch ...
            job_ss.ple.hist = multi_->ss[(size_t) ci]->ple_hist;       // ... with this prompt's own history
        }
        core::SessionState& ss = mj ? job_ss : ss_main;
        const int64_t l_from = phase == PH_LAYER ? std::min<int64_t>(lay, g.n_layers) : LB;   // (lay is a plan step under a loop: the ordinals come from the steps' slots)
        const bool setup = phase == PH_FULL || phase == PH_SETUP;
        const auto tsetup = Clock::now();
        bool normed = false;   // F-2: the previous half's write already normed R for this half (grs, xn16)
        bool inj_ready = false;   // HC_FOLD: m.inj already holds this half's inject projection (set with normed, reset with it)
        bool combine_pend = false;   // FUSED_COMBINE: the half-1 MoE combine is deferred to this half's write (m.bo not yet formed)
        bool grad_rec = false;       // STRATA_ROUTER_TRACE_GRAD: this chunk's last-layer gradl record was written (its gradf follows the write)
        bool ple_pending = ple_on && (phase == PH_FULL || (phase == PH_LAYER && lay == std::max<int64_t>(LB, 1)));
        int64_t kv_pending = -1;
        if (phase == PH_LAYER) lm_mark(true);
        const bool ph_on = phase_timers && phase == PH_LAYER;
        if (ph_on) ++ph_t.passes;
        auto ph = [&](int cat) {
            if (!ph_on) return;
            if (ph_t.used == ph_t.pool.size()) {
                cudaEvent_t e = nullptr;
                if (cudaEventCreate(&e) != cudaSuccess) { (void) cudaGetLastError(); return; }
                ph_t.pool.push_back(e);
            }
            const size_t i = ph_t.used++;
            cudaEventRecord(ph_t.pool[i], cs);
            ph_t.marks.push_back({cat, i});
        };
        // step 2: a host chunk of a layer's pass comes back through its staging slot. Its H2D was issued on the copy stream
        // (the pass's first host chunk here, the others by the chunk before); cs waits for it, copies the slot into R, and
        // issues the next host chunk's H2D so that it overlaps this chunk's compute.
        const bool staged = lm_stage_on && phase == PH_LAYER && c0 >= lmh.n_dev;
        if (staged) {
            const int slot = (int) (ci & 1);
            if (c0 == lmh.n_dev && !lm_fetch(c0)) return false;
            if (cudaStreamWaitEvent(cs, lm_stage.in[slot], 0) != cudaSuccess) {
                err = std::string("prefill: the layer-major staging wait failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (!lm_copy(m.R, lmh.stg[slot], (size_t) T * D * 4, cudaMemcpyDeviceToDevice)) return false;
            if (c0 + C < n && !lm_fetch(c0 + C)) return false;
        } else if (phase == PH_LAYER || phase == PH_TAIL) {   // this chunk's residual comes back from the host
            if (!lm_copy(m.R, lm_at(lmh.R, lmh.Rd, c0, D), (size_t) T * D * 4, lm_kind(c0, cudaMemcpyHostToDevice))) return false;
        }
        if (phase == PH_LAYER) {   // its QSA step records
            std::copy_n(lm_steps.data() + (size_t) c0 * strata::kernels::kStepCount, (size_t) T * strata::kernels::kStepCount,
                        m.steps_host.data());
            if (!m.steps_up.upload(m.steps_dev, m.steps_host.data(), (size_t) T * strata::kernels::kStepCount, m.cs)) {
                err = "prefill: the QSA step records' upload failed";
                return false;
            }
            // Step 1: the norm the layer before left (grs, xn16) is not carried. It is a function of the restored R alone
            // (gr_norm_rs over R with the first half's norm weights: the same kernel call the half loop makes), so the
            // first half recomputes it. lm_carry still records where the old path restored it.
            lm_mark(false);
        }
        if (setup) {
            if (std::getenv("STRATA_TRACE")) { std::fprintf(stderr, "strata trace: prompt chunk %lld of %lld\n", (long long) c0, (long long) n); std::fflush(stderr); }
            core::progress_at("reading the prompt (batched): preparing the chunk from token", p0);   // #251
            if (cyc_vis_ == nullptr || cyc_vis_->owner_first) ++stats_.chunks;
            pt.mark(kPfStart, cs);
            // ---- embeddings, broadcast to the four streams - or, in a later stage of a layer split, the rows the
            // previous stage handed on
            if (hand_in_ != nullptr && hand_ev_ != nullptr) {
                // STRATA_HANDOFF_PIPE: each piece's upload waits on the GPU for its download on the stage before.  The
                // stage before split the chunk it handed on (n rows); one chunk here is all of it, otherwise (a smaller
                // chunk here) every piece is waited for before the one copy.
                const auto* ev = static_cast<const cudaEvent_t*>(hand_ev_);
                const bool whole = c0 == 0 && T == n;
                bool ok = true;
                for (int i = 0; ok && i < hand_pieces_; ++i) {
                    int64_t r0 = 0, nr = 0;
                    handoff_piece(n, hand_pieces_, i, r0, nr);
                    ok = cudaStreamWaitEvent(m.cs, ev[i], 0) == cudaSuccess;
                    if (ok && whole && nr > 0)
                        ok = cudaMemcpyAsync(m.R + (size_t) r0 * D, hand_in_ + (size_t) r0 * D, (size_t) nr * D * 4,
                                             cudaMemcpyHostToDevice, m.cs) == cudaSuccess;
                }
                if (ok && !whole)
                    ok = cudaMemcpyAsync(m.R, hand_in_ + (size_t) c0 * D, (size_t) T * D * 4, cudaMemcpyHostToDevice,
                                         m.cs) == cudaSuccess;
                if (!ok) {
                    err = std::string("prefill: the layer split's hand-off upload failed (STRATA_HANDOFF_PIPE): ") +
                          cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            } else if (hand_in_ != nullptr) {
                if (cudaMemcpyAsync(m.R, hand_in_ + (size_t) c0 * D, (size_t) T * D * 4, cudaMemcpyHostToDevice, m.cs) !=
                    cudaSuccess) {
                    err = "prefill: the layer split's hand-off upload failed";
                    return false;
                }
            }
            // a cyclic visit on a later pass: the previous pass's core output - the handed-in rows themselves on the wrap
            // into the core's first stage, else relayed beside them (the workspace entry overwrites R: never an alias)
            if (cyc_vis_ != nullptr && cyc_vis_->mprev_in != 0 &&
                (cyc_vis_->mprev_in == 1
                     ? cudaMemcpyAsync(m.R_mprev, m.R, (size_t) T * D * 4, cudaMemcpyDeviceToDevice, m.cs)
                     : cudaMemcpyAsync(m.R_mprev, cyc_mprev_in_, (size_t) T * D * 4, cudaMemcpyHostToDevice, m.cs)) != cudaSuccess) {
                err = "prefill: the cyclic layer split's m_prev upload failed";
                return false;
            }
            // C-4: the whole chunk's rows in one gather (the same per-element arithmetic as the per-token path, so the
            // same bits); a chunk with picture rows, or a token outside the table, takes the per-token path
            bool batched = hand_in_ == nullptr && m.tok_dev != nullptr;
            const core::NativeEmbed* nemb = core::native_embed();
            const core::WeightRef* wemb = nemb ? nullptr : m.wt->find("token_embd.weight");
            if (batched && nemb == nullptr &&
                (wemb == nullptr || wemb->codebook_iq4nl || wemb->ne0 != g.n_embd || wemb->group_elems <= 0 ||
                 (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8)))
                batched = false;
            for (int64_t t = 0; batched && t < T; ++t) {
                const int64_t tok = tokens[c0 + t];
                if ((embd_rows && embd_rows[p0 + t]) || tok < 0 || (wemb && tok >= wemb->ne1)) batched = false;
                else m.tok_host[(size_t) t] = (int32_t) tok;
            }
            if (batched) {
                if (!m.tok_up.upload(m.tok_dev, m.tok_host.data(), (size_t) T, m.cs)) {
                    err = "prefill: the token id upload failed";
                    return false;
                }
                if (nemb) {
                    nemb->gather_dev(m.tok_dev, T, m.emb, m.cs);
                } else {
                    const auto* codes = (const uint8_t*) wemb->data;
                    const auto* scales = (const float*) (codes + wemb->codes_bytes);
                    const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes)
                                                           : nullptr;
                    strata::kernels::embedding_gather_dev(codes, scales, offsets, m.tok_dev, (int) T, wemb->ne0,
                                                          wemb->code_bits, wemb->code_bias, wemb->group_elems,
                                                          (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                                          (uint64_t) (wemb->ne0 / wemb->group_elems), m.emb, m.cs);
                }
            }
            for (int64_t t = 0; hand_in_ == nullptr && !batched && t < T;) {
                const float* row = embd_rows ? embd_rows[p0 + t] : nullptr;
                if (row) {
                    // #1996: the picture's rows live in the caller's (pageable) memory.  A run of consecutive rows is
                    // gathered into one pinned slot and goes up as one copy; the slot is guarded by its event.
                    const int64_t row_bytes = N * 4, run_max = std::max<int64_t>(1, (4 << 20) / row_bytes);
                    int64_t t1 = t + 1;
                    while (t1 < T && t1 - t < run_max && embd_rows[p0 + t1]) ++t1;
                    void* stage = m.up_ring.acquire((size_t) ((t1 - t) * row_bytes));
                    cudaError_t e = cudaSuccess;
                    if (stage != nullptr) {
                        for (int64_t r = t; r < t1; ++r)
                            std::memcpy((char*) stage + (size_t) ((r - t) * row_bytes), embd_rows[p0 + r], (size_t) row_bytes);
                        e = m.up_ring.submit(m.emb + t * N, stage, (size_t) ((t1 - t) * row_bytes), m.cs);
                    } else {   // no pinned RAM: row by row from the caller's memory, each waited for
                        for (int64_t r = t; r < t1 && e == cudaSuccess; ++r)
                            e = core::PinnedRing::direct(m.emb + r * N, embd_rows[p0 + r], (size_t) row_bytes, m.cs);
                    }
                    if (e != cudaSuccess) {
                        err = "prefill: the image embedding upload failed";
                        return false;
                    }
                    t = t1;
                } else {
                    if (!core::embed_row(*m.wt, g, tokens[c0 + t], m.emb + t * N, m.cs, err)) return false;
                    ++t;
                }
            }
            if (hand_in_ == nullptr) gr_broadcast(m.emb, m.R, T, m.cs, N);
        }
        // ---- the PLE rows of the whole chunk, one batched SSD request on a thread (see ple_gather).  A later chunk's
        // were read ahead during the previous chunk; the first chunk's are read beside layer 0 - they are needed from
        // layer 1 on, and gathering them here first left the GPU idle for the whole read (~0.4 s of a 32K prompt)
        if (ple_pending && !ple_next.valid())
            ple_next = std::async(std::launch::async, strata::core::in_engine(strata::core::t_engine, [&ple_gather, &ple_next_err, c0, b = ple_buf] {
                strata::aux_cpus::pin_current_thread();
                return ple_gather(c0, b, ple_next_err);
            }));
        // the chunk's rows onto the device just before layer 1 reads them, and the next chunk's gather started
        auto ple_land = [&]() -> bool {
            if (!ple_pending) return true;
            ple_pending = false;
            const auto tp = Clock::now();
            if (!ple_next.get()) {
                err = ple_next_err;
                return false;
            }
            // #1996: the pageable fallback (no RAM to pin) goes up through a pinned slot; the pinned buffers as before
            if ((m.ple_pageable[ple_buf].empty()
                     ? cudaMemcpyAsync(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) T * g.n_embd * 4, cudaMemcpyHostToDevice, m.cs)
                     : m.up_ring.h2d(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) T * g.n_embd * 4, m.cs)) !=
                    cudaSuccess ||
                cudaEventRecord(m.ple_copied[ple_buf], m.cs) != cudaSuccess) {
                err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (c0 + C < n) {
                // the other buffer's upload (a chunk ago) is done before the SSD thread refills it
                if (cudaEventSynchronize(m.ple_copied[ple_buf ^ 1]) != cudaSuccess) {
                    err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                ple_next = std::async(std::launch::async, strata::core::in_engine(strata::core::t_engine, [&ple_gather, &ple_next_err, c1 = c0 + C, b = ple_buf ^ 1] {
                    strata::aux_cpus::pin_current_thread();
                    return ple_gather(c1, b, ple_next_err);
                }));
            }
            ple_buf ^= 1;
            stats_.ms_ple += ms_since(tp);
            return true;
        };
        if (setup) {
            if (mj) {
                int32_t pj[2] = {multi_->prev0[(size_t) ci][0], multi_->prev0[(size_t) ci][1]};
                for (int64_t t = 0; t < T; ++t) { pj[0] = pj[1]; pj[1] = (int32_t) tokens[c0 + t]; }
                multi_->prev_out[(size_t) ci][0] = pj[0];
                multi_->prev_out[(size_t) ci][1] = pj[1];
            } else
            for (int64_t t = 0; t < T; ++t) { prev[0] = prev[1]; prev[1] = (int32_t) tokens[c0 + t]; }
            // ---- the QSA step records of every position in the chunk
            for (int64_t t = 0; t < T; ++t) strata::kernels::qsa_step_fill(m.steps_host.data() + t * strata::kernels::kStepCount, p0 + t, s);
            if (!m.steps_up.upload(m.steps_dev, m.steps_host.data(), (size_t) T * strata::kernels::kStepCount, m.cs)) {
                err = "prefill: the QSA step records' upload failed";
                return false;
            }
            if (phase == PH_SETUP)
                std::copy_n(m.steps_host.data(), (size_t) T * strata::kernels::kStepCount,
                            lm_steps.data() + (size_t) c0 * strata::kernels::kStepCount);
        }

        // the layer schedule of this chunk: the stock layers [LB, LE) (pass 0, the same state ordinals), or under a loop
        // adapter the core's extra passes and the coda (build_loop_schedule); a cyclic visit runs its own steps
        const auto loop_plan = cyc_vis_ != nullptr ? cyc_vis_->steps
                                                   : strata::kernels::build_loop_schedule(g.n_layers, g.qsa_interval, LB, LE, strata::kernels::loop_detector_shared());
        const bool loop_on = strata::kernels::loop_adapter().loaded() && !strata::kernels::loop_detector_shared();
        const bool lora_on = strata::kernels::proj_lora_active();   // user adapters (--lora); not the loop's
        // the loop tables (the pass-1 record, LoopPick orig / sub, the loop rows of the combine) are laid out k experts a token (k = the route's)
        if (loop_on && !strata::kernels::loop_records_k_supported(K)) {
            err = "prefill: the loop adapter has no record layout for top-" + std::to_string((long long) K) + " routing";
            return false;
        }
        // --loop-adapter (loop types 1-4): the pass-1 record for this chunk's rows (re-sized only when a larger chunk comes)
        if (loop_on && !m.lrec.ensure(T, strata::kernels::loop_adapter().core_len(), (int64_t) g.n_embd, strata::kernels::loop_keeps(strata::kernels::prefill_loop_type()), m.lrec_loan, err))
            return false;
        // the plan index range this call runs: a layer-major pass runs one layer (the stock plan's index is layer - LB)
        const size_t sfrom = phase == PH_LAYER ? (size_t) (lay - LB) : 0;
        const size_t sto = phase == PH_LAYER ? sfrom + 1 : phase == PH_TAIL ? 0 : loop_plan.size();
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < l_from; ++l) (core::is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        // the next staged QSA visit of this run's plan, from step `from` on, is the one prefetched: the visit order is the plan's (a
        // loop's later passes revisit a core layer, each visit with its own K/V slot: loop_plan's qsa_slot), so the prefetch takes the
        // slot the visit reads, and the visit consumes it (kv_pending == its slot). No visit between the two uses the staging pool
        auto kv_prefetch_after = [&](size_t from) -> bool {
            if (!kv_prefetch || p0 <= 0 || phase != PH_FULL) return true;   // layer-major passes run all chunks of a layer before the next layer: layer l+1's prefix is not written yet, so no prefetch (opt-in STRATA_KV_PREFETCH, chunk-major only)
            if (kv_pending >= 0) return true;   // one staging pool: the pending prefetch has not been consumed yet
            for (size_t k = from; k < sto; ++k) {
                if (!core::is_qsa_layer(g, loop_plan[k].layer)) continue;
                const int64_t ordinal = loop_plan[k].qsa_slot;
                const core::QsaState& state = ss.qsa_states[ordinal];
                if (state.kv_mode != 1) continue;
                // Reuse one KV pool only after its last attention reader completes. The next layer's
                // [0, p0) host prefix is immutable throughout this chunk; its new rows are appended later.
                if (cudaEventRecord(m.kv_released, cs) != cudaSuccess ||
                    cudaStreamWaitEvent(m.kv_copy, m.kv_released, 0) != cudaSuccess) {
                    err = "prefill: releasing KV staging pool";
                    return false;
                }
                strata::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table), state.host,
                    core::qsa_kv_format(state), (p0 + s.page_size - 1) / s.page_size, s, m.kv_copy);
                if (cudaPeekAtLastError() != cudaSuccess ||
                    cudaEventRecord(m.kv_ready, m.kv_copy) != cudaSuccess) {
                    err = "prefill: enqueueing KV prefetch";
                    return false;
                }
                kv_pending = ordinal;
                ++kv_prefetches;
                break;
            }
            return true;
        };
        if (setup && !kv_prefetch_after(sfrom)) return false;
        if (phase == PH_SETUP) {   // the layer-major setup: the residual goes to the host for the layers' passes
            if (!lm_copy(lm_at(lmh.R, lmh.Rd, c0, D), m.R, (size_t) T * D * 4, lm_kind(c0, cudaMemcpyDeviceToHost))) return false;
            host_setup_ms += ms_since(tsetup);
            return true;
        }
        // step 3: this chunk's stream - every non-resident expert of every layer, layer by layer in id order (entry
        // k lands in ring slot k % ring); a copy is issued once the entry `ring` before it is consumed (its slot's
        // `used` event recorded), so the copy stream never waits on an event that is not queued yet
        const strata::kernels::cpu::ExpertLayout& lay0 = strata::kernels::cpu::expert_layout();
        const bool stream_all = m.ring > STAGE && T >= stream_all_min() && m.src != nullptr;
        // the CPU share: this chunk takes the pool if no other stage of a layer split has it now (released at the end
        // of the chunk, after the last layer's CPU thread is joined)
        struct PoolHold {
            bool held = false;
            ~PoolHold() { if (held) g_cpu_pool_busy.store(false, std::memory_order_release); }
        } pool_hold;
        if (cpu_pool_ != nullptr && cpu_share_on() && !stream_all && !pipe_chunked && !lm_skip_cpu_share) {
            bool expect = false;
            pool_hold.held = g_cpu_pool_busy.compare_exchange_strong(expect, true, std::memory_order_acq_rel);
        }
        const bool ps_on = stream_all && m.pp && m.pp->ps_frac > 0.0;
        if (m.pp && !ps_on) m.pp->ps_flag.clear();
        // multi-GPU: the peer's ring - issue its copies up to `limit` / give entries back (the peer device is current)
        auto p_issue_until = [&](size_t limit) {
            PeerPrefill& P = *m.pp;
            limit = std::min(limit, P.pseq.size());
            while (P.p_issued < limit) {
                const PeerPrefill::PsEntry& en = P.pseq[P.p_issued];
                const size_t sl = P.p_issued % (size_t) P.RP;
                if (P.plive[sl]) cudaStreamWaitEvent(P.s_cp, P.pused[sl], 0);
                xcopy(P.pstage[sl], en.blob, (size_t) strata::kernels::cpu::expert_layout().blob_bytes(en.l), P.s_cp);
                cudaEventRecord(P.pcopied[sl], P.s_cp);
                P.plive[sl] = 1;
                ++P.p_issued;
            }
        };
        auto p_release_to = [&](size_t sidx_arg, int32_t e_stop, cudaStream_t ps) {
            PeerPrefill& P = *m.pp;
            while (P.pk < P.pseq_start[sidx_arg + 1] && P.pseq[P.pk].e < e_stop) {
                cudaEventRecord(P.pused[P.pk % (size_t) P.RP], ps);
                ++P.pk;
                p_issue_until(P.pk + (size_t) P.RP);
            }
        };
        struct StreamEntry { int32_t l, e; const uint8_t* blob; int job; };
        std::vector<StreamEntry> seq;
        std::vector<size_t> seq_start;
        size_t issued = 0, consumed = 0;
        if (stream_all) {
            seq_start.assign(loop_plan.size() + 1, 0);
            std::vector<Stager::Job> js;
            if (ps_on) {
                m.pp->pseq.clear();
                m.pp->pseq_start.assign(loop_plan.size() + 1, 0);
                m.pp->ps_flag.assign((size_t) g.n_layers * m.g->n_expert, 0);
                m.pp->p_issued = m.pp->pk = 0;
            }
            double ps_acc = 0.0;
            for (size_t si = 0; si < loop_plan.size(); ++si) {
                const int64_t l = loop_plan[si].layer;
                seq_start[si] = seq.size();
                if (ps_on) m.pp->pseq_start[si] = m.pp->pseq.size();
                for (int32_t e = 0; e < m.g->n_expert; ++e) {
                    if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                    if (m.pp && m.pp->peer && m.pp->peer->has(l, e)) continue;   // multi-GPU: computed on (or read from) the peer
                    int job = -1;
                    const uint8_t* b = nullptr;
                    if (m.src->prompt_copies(l, e)) {   // CS-T: copied by the source into the stager's buffer
                        job = (int) js.size();
                        js.push_back({nullptr, (size_t) lay0.blob_bytes(l), m.src, (int32_t) l, e});
                    } else {
                        b = m.src->blob_stable(l, e);
                        if (!b) { err = "prefill: expert source has no blob"; return false; }
                        if (ps_on && m.src->pinned(l, e)) {   // multi-GPU: every ps_frac-th one goes to the peer's ring
                            ps_acc += m.pp->ps_frac;
                            if (ps_acc >= 1.0) {
                                ps_acc -= 1.0;
                                m.pp->pseq.push_back({(int32_t) l, e, b});
                                m.pp->ps_flag[(size_t) l * m.g->n_expert + e] = 1;
                                continue;
                            }
                        }
                        if (!m.src->pinned(l, e)) {
                            job = (int) js.size();
                            js.push_back({b, (size_t) lay0.blob_bytes(l)});
                        }
                    }
                    seq.push_back({(int32_t) l, e, b, job});
                }
            }
            seq_start[loop_plan.size()] = seq.size();
            if (ps_on) m.pp->pseq_start[loop_plan.size()] = m.pp->pseq.size();
            m.stager->start(std::move(js));
        }
        struct StagerDone {
            Stager* st;
            ~StagerDone() { if (st) st->finish(); }
        } chunk_stager_done{stream_all ? m.stager.get() : nullptr};
        auto issue_until = [&](size_t limit) {
            limit = std::min(limit, seq.size());
            while (issued < limit) {
                const StreamEntry& en = seq[issued];
                const int sl = (int) (issued % (size_t) m.ring);
                const auto th = Clock::now();
                const size_t bytes = (size_t) lay0.blob_bytes(en.l);
                if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0);
                if (en.job < 0) {
                    xcopy(m.stage_dev[sl], en.blob, bytes, m.copy);
                    ++stats_.experts_dma;
                } else {
                    const auto tw = phase_timers ? Clock::now() : Clock::time_point{};
                    const uint8_t* hb = m.stager->wait(en.job);
                    if (phase_timers) iss_stage_us.fetch_add((int64_t) (ms_since(tw) * 1000.0));
                    if (hb == nullptr) note_copy(cudaErrorUnknown);   // the stager could not read it: the run's copy check stops it
                    else xcopy(m.stage_dev[sl], hb, bytes, m.copy);
                    m.stager->issued_one(en.job, m.copy);
                }
                cudaEventRecord(m.copied[sl], m.copy);
                m.stage_live[sl] = true;
                stats_.ms_experts_host += ms_since(th);
                ++stats_.experts_streamed;
                ++issued;
            }
        };
        // D-5: the stream is issued by its own host thread, so the thread launching the layers' kernels never waits
        // behind a host copy of an unpinned blob (that wait left the GPU idle: the 'wait copy' / 'dequant' time of the
        // i-quant prompts).  The same copies in the same order into the same slots, and a slot is refilled only once
        // the compute stream has recorded that it is done with it: the same results.  STRATA_PREFILL_ISSUER=0: inline.
        static const bool issuer_on = [] {
            const char* v = std::getenv("STRATA_PREFILL_ISSUER");
            return v == nullptr || std::atoi(v) != 0;
        }();
        std::atomic<size_t> a_issued{0}, a_consumed{0};
        std::atomic<bool> a_stop{false};
        double iss_ms = 0;
        int64_t iss_streamed = 0, iss_dma = 0;
        std::thread issuer;
        struct IssuerJoin {
            std::atomic<bool>* stop;
            std::thread* t;
            ~IssuerJoin() { if (t->joinable()) { stop->store(true); t->join(); } }
        } issuer_join{&a_stop, &issuer};
        const bool threaded_issue = stream_all && issuer_on;
        if (threaded_issue) {
            issuer = strata::core::spawn_in_engine(strata::core::t_engine, [&] {
                strata::aux_cpus::pin_current_thread();
                const core::OnDevice od(m.device);
                for (size_t idx = 0; idx < seq.size(); ++idx) {
                    const auto tr = phase_timers ? Clock::now() : Clock::time_point{};
                    while (idx >= a_consumed.load(std::memory_order_acquire) + (size_t) m.ring) {
                        if (a_stop.load(std::memory_order_acquire)) return;
                        std::this_thread::yield();
                    }
                    if (phase_timers) iss_ring_us.fetch_add((int64_t) (ms_since(tr) * 1000.0));
                    const StreamEntry& en = seq[idx];
                    const int sl = (int) (idx % (size_t) m.ring);
                    const auto th = Clock::now();
                    const size_t bytes = (size_t) lay0.blob_bytes(en.l);
                    if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0);
                    if (en.job < 0) {
                        xcopy(m.stage_dev[sl], en.blob, bytes, m.copy);
                        ++iss_dma;
                    } else {
                        const auto tw = phase_timers ? Clock::now() : Clock::time_point{};
                        const uint8_t* hb = m.stager->wait(en.job);
                        if (phase_timers) iss_stage_us.fetch_add((int64_t) (ms_since(tw) * 1000.0));
                        if (hb == nullptr) note_copy(cudaErrorUnknown);   // the stager could not read it: the run stops (copy check)
                        else xcopy(m.stage_dev[sl], hb, bytes, m.copy);
                        m.stager->issued_one(en.job, m.copy);
                    }
                    cudaEventRecord(m.copied[sl], m.copy);
                    m.stage_live[sl] = true;
                    iss_ms += ms_since(th);
                    ++iss_streamed;
                    a_issued.store(idx + 1, std::memory_order_release);
                }
            });
        } else if (stream_all) {
            issue_until((size_t) m.ring);   // layer 0's first experts, behind the embedding and the PLE
        }
        // the consumer's side: entry k's copy is on the copy stream (the thread issued it), then k is given back
        auto wait_issued = [&](size_t k) {
            if (!threaded_issue) return;
            while (a_issued.load(std::memory_order_acquire) <= k) std::this_thread::yield();
        };
        auto give_back = [&](size_t upto) {
            if (threaded_issue) a_consumed.store(upto, std::memory_order_release);
            else issue_until(upto + (size_t) m.ring);
        };
        if (ps_on) {
            int pd = 0;
            cudaGetDevice(&pd);
            cudaSetDevice(m.pp->dev);
            p_issue_until((size_t) m.pp->RP);
            cudaSetDevice(pd);
        }
        if (phase == PH_FULL) host_setup_ms += ms_since(tsetup);
        // #579 #613 (opt-in diagnosis, STRATA_PF_STEP_SYNC=1): the compute and copy streams are waited for after each
        // step named below, a step that took over 250 ms is logged, and a stall's report names the step it is in.
        // Slower (a sync per step); the bytes are the same.
        static const bool step_sync = [] { const char* e = std::getenv("STRATA_PF_STEP_SYNC"); return e && e[0] == '1'; }();
        auto pf_step = [&](const char* what, int64_t layer) {
            if (!step_sync) return;
            core::progress_at(what, layer, p0);
            const auto ts = Clock::now();
            const cudaError_t a = cudaStreamSynchronize(m.cs), b = cudaStreamSynchronize(m.copy);
            const double ms = ms_since(ts);
            if (ms > 250.0 || a != cudaSuccess || b != cudaSuccess)
                std::fprintf(stderr, "strata pf-step: chunk from token %lld, layer %lld: %s took %.0f ms (%s / %s)\n",
                             (long long) p0, (long long) layer, what, ms, cudaGetErrorString(a), cudaGetErrorString(b));
        };
        bool pf_stopped = false;   // the pass choice stopped this chunk's later passes (chunk-major)
        for (size_t sidx = sfrom; sidx < sto; ++sidx) {
            const strata::kernels::LoopStep& stp = loop_plan[sidx];
            const int64_t l = stp.layer;
            const int pass = stp.pass;
            // the pass choice, chunk-major (PfRun): at the first step of a later pass the host decides from the rows' changes of the pass before whether
            // this chunk runs it; a stop fills the state of the passes not run and jumps to the first step after them (the coda).  A layer-major read
            // decides in its driver (the walk is pass by pass over every chunk).
            if (pfr.on && pfr.decide && !pfr.lm && phase == PH_FULL && pass >= 1 && stp.run_workspace_entry) {
                const int cut = pf_cut(pass, c0, c0 + T);
                if (cut < 0) return false;
                if (cut == 1) {
                    if (!pf_fill_chunk(c0, pass - 1, pass) || !pf_fill_gdn(pass - 1, pass)) return false;
                    pfr.krun = pass;
                    size_t j = sidx;
                    while (j < loop_plan.size() && loop_plan[j].pass >= 1) ++j;
                    pf_unit_done(c0, c0 + T, pass);
                    pf_stopped = true;
                    sidx = j - 1;
                    continue;
                }
            }
            ph(PT_OTHER);
            core::progress_beat();   // the serve watchdog: a prompt chunk of 8192 tokens is still moving
            if (sidx > 0) pf_step("reading the prompt (batched, step sync): the experts and the rest of layer", loop_plan[sidx - 1].layer);
            core::progress_at("reading the prompt (batched): layer", l, p0);   // #251: a stall names layer and chunk
            const core::LayerView v(*m.wt, l);
            if (pass == 0 && l == std::max<int64_t>(LB, 1) && !ple_land()) return false;   // the PLE rows, read from layer 1 on
            // ---- the PLE block at layer 1, token by token (its conv reads the previous tokens' rows)
            if (l == 1 && pass == 0 && ple_on && ple_batch) {
                // the whole chunk at once, in sub-batches carved from the idle scratch region: the key and value
                // projections as GEMMs (a token at a time they re-read ~52 MB of BF16 key per token on the IQ
                // files), the rest with the per-token kernels' arithmetic (native_ple_postops_batch)
                pt.mark(kPfPle, cs);
                const auto tp = Clock::now();
                const strata::kernels::PleWeights& pw = ss.ple.w;
                // the active geometry's PLE widths (Qwen3.8: n_embd 2560, hc_dim 10240; Qwen4: 2048, 8192)
                const int64_t PN = g.n_embd, PHD = (int64_t) g.hc * g.n_embd;
                const int64_t HD = PHD;
                const uint64_t per_token = (uint64_t) (3 * HD + PN + 4) * 4 + (uint64_t) PN * (bf16x2(m.f16_io) ? 4 : 2) + 4096;
                const int64_t SB = std::min<int64_t>(T, (int64_t) (m.region_bytes / per_token));
                for (int64_t s0 = 0; s0 < T; s0 += SB) {
                    const int64_t nb = std::min(SB, T - s0);
                    uint8_t* q = m.region;
                    auto carve_f = [&](size_t n) { float* p = (float*) q; q += (n * 4 + 255) & ~(size_t) 255; return p; };
                    float* key = carve_f((size_t) nb * HD);
                    float* qn = carve_f((size_t) nb * HD);
                    float* gated = carve_f((size_t) nb * HD);
                    float* val = carve_f((size_t) nb * PN);
                    float* gate = carve_f((size_t) nb * 4);
                    uint16_t* e16 = (uint16_t*) carve_f((size_t) nb * PN / 2);
                    uint16_t* e16_lo = bf16x2(m.f16_io) ? (uint16_t*) carve_f((size_t) nb * PN / 2) : nullptr;
                    const float* emb = m.ple_emb + s0 * PN;
                    if (pw.key_bf16 != nullptr) {
                        to_bf16(emb, e16, nb * PN, m.cs, e16_lo);
                        m.gemm.bf16(e16, pw.key_bf16, key, nb, HD, PN);
                        if (e16_lo) m.gemm.bf16(e16_lo, pw.key_bf16, key, nb, HD, PN, 0, 1.0f);
                    } else {
                        to_f16(emb, e16, nb * PN, m.cs);
                        m.gemm.native(e16, pw.key_native_type, pw.key_native_data, key, nb, HD, PN);
                        to_bf16(emb, e16, nb * PN, m.cs, e16_lo);
                    }
                    m.gemm.bf16(e16, pw.value_bf16, val, nb, PN, PN);
                    if (e16_lo) m.gemm.bf16(e16_lo, pw.value_bf16, val, nb, PN, PN, 0, 1.0f);
                    try {
                        strata::kernels::native_ple_postops_batch((int) PN, key, m.R + s0 * PHD, val, ss.ple.hist, pw, qn, gated,
                                                                  gate, (int) nb, m.cs);
                    } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                }
                stats_.ms_ple += ms_since(tp);
            } else if (l == 1 && pass == 0 && ple_on) {
                pt.mark(kPfPle, cs);
                const auto tp = Clock::now();
                const int64_t PN = g.n_embd, PHD = (int64_t) g.hc * g.n_embd;   // the active geometry's PLE widths (as in the batched branch above)
                for (int64_t t = 0; t < T; ++t) {
                    strata::kernels::PleOut po;
                    po.normalized = m.ple_norm;
                    po.result = m.R + t * PHD;
                    try {
                        strata::kernels::ple_block((int) PN, m.ple_emb + t * PN, m.R + t * PHD, ss.ple.hist, ss.ple.w, po,
                                                   ss.ple.scratch, m.cs);
                    } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                    strata::kernels::ple_history_advance((int) PN, ss.ple.hist, m.ple_norm, m.cs);
                }
                stats_.ms_ple += ms_since(tp);
            }
            // ---- the looped adapter's residual checkpoints and per-pass workspace entry / cross-pass mixer (no-ops unless
            // the schedule asks for them: a stock run's plan has none of these flags set)
            if (stp.save_anchor_before) {
                cudaMemcpyAsync(m.R_anchor, m.R, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToDevice, m.cs);
            }
            if (phase == PH_LAYER && (stp.run_workspace_entry || stp.run_cross_pass_mixer)) {   // layer-major: the checkpoints this visit reads
                if (stp.run_workspace_entry &&
                    cudaMemcpyAsync(m.R_anchor, lmh.anchor + (size_t) c0 * D, (size_t) T * D * 4, cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
                    err = "prefill: the layer-major R_anchor upload failed";
                    return false;
                }
                if (cudaMemcpyAsync(m.R_mprev, lmh.mprev + (size_t) c0 * D, (size_t) T * D * 4, cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
                    err = "prefill: the layer-major R_mprev upload failed";
                    return false;
                }
            }
            if (stp.run_workspace_entry && !strata::kernels::loop_ablate("entry")) {
                strata::kernels::loop_workspace_entry(m.R_anchor, m.R_mprev, m.R, pass - 1, (int) T, m.cs);
                normed = false;
                inj_ready = false;
            }
            if (stp.run_cross_pass_mixer && !strata::kernels::loop_ablate("mixer")) {
                strata::kernels::loop_cross_pass_mixer(m.R, m.R_mprev, m.R, pass - 1, stp.core_step, (int) T, m.cs);
                normed = false;
                inj_ready = false;
            }
            for (int half = 0; half < 2; ++half) {
                // ---- the hyper-connection read of this half
                const char* pre = half == 0 ? "hc_attn_" : "hc_ffn_";
                const std::string sn = std::string(pre) + "norm.weight", sd = std::string(pre) + "down.weight",
                                  su = std::string(pre) + "up.weight", si = std::string(pre) + "inject.weight";
                const core::WeightRef *wn = need(v, sn.c_str(), err), *wd = need(v, sd.c_str(), err),
                                      *wu = need(v, su.c_str(), err), *wi = need(v, si.c_str(), err);
                if (!wn || !wd || !wu || !wi) return false;
                // STRATA_HC_Q8 without a bf16 copy: this path's GEMMs read bf16, so the matrices are dequantized per half
                core::WeightRef wd_q8, wu_q8;
                if (!wd->data && wd->hc_q8 && !wu->data && wu->hc_q8) {
                    wd_q8 = *wd; wu_q8 = *wu;
                    wd_q8.data = core::NativeDense::hc_bf16_view(*wd, m.cs, 0, 0);
                    wu_q8.data = core::NativeDense::hc_bf16_view(*wu, m.cs, 1, 0);
                    if (!wd_q8.data || !wu_q8.data) { err = "prefill: the Q8_0 hyper-connection projections could not be dequantized"; return false; }
                    wd = &wd_q8; wu = &wu_q8;
                }
                pt.mark(kPfHc, cs);
                // the xn16 token stride of this chunk (the writers of both halves and of the fused write-backs use it)
                const int64_t ldx = hc_pad() && T >= std::max<int64_t>(pf_switch_min_t(), 64) && !gr_unfused() &&
                                            !m.xn16_lo ? D + XN_PAD : D;
                const bool xf16 = m.xn_f16 && !m.xn16_lo && ldx == D;   // xn16 holds FP16 (its writers and readers below)
                // HC_FOLD: the inject projection of this half is taken from the kernel that norms its rows, when it has the weights
                // in BF16 (no FP16 down/inject path, no split image): gr_norm_rs_tok writes m.inj with the norm
                const bool inj_fold_ok = pf_hc_fold() && !hc_pad() && !gr_unfused() && !m.xn16_lo && wi->q8_scale == nullptr &&
                                         wi->kind == core::WeightKind::Bf16InF32 && wi->data && wi->ne0 == D && wi->ne1 == HC;
                if (gr_unfused()) gr_norm(m.R, (const float*) wn->data, EPS, m.xn, m.xn16, T, m.cs, m.xn16_lo, xf16, N);
                else if (!normed && inj_fold_ok) {
                    gr_norm_rs_tok(m.R, (const float*) wn->data, EPS, m.grs, m.xn16, m.xn16_lo, ldx, xf16, (const uint16_t*) wi->data,
                                   m.inj, T, m.cs, N);
                    inj_ready = true;
                    static int checks = [] { const char* e = std::getenv("STRATA_HC_FOLD_CHECK"); return e ? std::atoi(e) : 0; }();
                    if (checks > 0) {   // the GEMM's inject over the same image, against the folded one
                        --checks;
                        float* ref = nullptr;
                        cudaMalloc(&ref, (size_t) T * HC * 4);
                        if (!bf16_proj(m.gemm, wi, m.xn16, ref, T, si, err, 0, m.xn16_lo, ldx != D ? ldx : 0, m.cs, xf16)) return false;
                        std::vector<float> a((size_t) T * HC), b((size_t) T * HC);
                        cudaMemcpyAsync(a.data(), m.inj, a.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(b.data(), ref, b.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
                        cudaFree(ref);
                        double e2 = 0, r2 = 0, emax = 0;
                        for (size_t i = 0; i < a.size(); ++i) {
                            const double dd = (double) a[i] - b[i];
                            e2 += dd * dd; r2 += (double) b[i] * b[i]; emax = std::max(emax, std::fabs(dd));
                        }
                        std::fprintf(stderr, "strata: STRATA_HC_FOLD_CHECK norm layer %lld half %d T %lld: inject rel RMS %.3e, max |diff| %.3e\n",
                                     (long long) l, half, (long long) T, std::sqrt(e2 / std::max(r2, 1e-30)), emax);
                    }
                } else if (!normed) gr_norm_rs(m.R, (const float*) wn->data, EPS, m.grs, m.xn16, T, m.cs, m.xn16_lo, ldx, xf16, N);
                // (inj_ready was set by the write that normed this half, or by the fold just above; it is consumed here)
                const bool inj_done = inj_ready;
                inj_ready = false;
                normed = false;
                bool hcd = false;
                bool hdown = false;
                if (wd->q8_scale == nullptr && ldx != D && !pf_hcdown()) {   // not with STRATA_HC_REQ8's int8 rows   // STRATA_HCD_EXACT: the exact-order down kernel when hipBLASLt would take 1176 / 1177
                    hdown = wd->kind == core::WeightKind::Bf16InF32 && wd->data && wd->ne0 == D && wd->ne1 == LR &&
                            m.gemm.bf16_hcd_exact(m.xn16, ldx, (const uint16_t*) wd->data, m.lo, T, LR, D);
                } else if (wd->q8_scale == nullptr && ldx != D) {
                    if (wd->kind != core::WeightKind::Bf16InF32 || !wd->data || wd->ne0 != D || wd->ne1 != LR ||
                        wi->kind != core::WeightKind::Bf16InF32 || !wi->data || wi->ne0 != D || wi->ne1 != HC ||
                        !strata_pf_hcdown_bf16(m.xn16, ldx, (const uint16_t*) wd->data, (const uint16_t*) wi->data, LR,
                                               HC, m.lo, m.inj, T, D, m.cs)) {
                        err = "prefill: STRATA_PF_HCDOWN could not run the hyper-connection projections";
                        return false;
                    }
                    hcd = true;
                }
                if (!hcd && !hdown && !bf16_proj(m.gemm, wd, m.xn16, m.lo, T, sd, err, 0, m.xn16_lo, ldx != D ? ldx : 0, m.cs, xf16)) return false;
                gr_silu(m.lo, m.lo16, T, m.cs, m.lo16_lo, LR);
                bool upmixed = false;
                if (wu->q8_scale == nullptr && hc_upmix() && gr_upmix_shape_supported(N, LR) && T >= std::max(pf_switch_min_t(), hc_upmix_min_t()) && !gr_unfused() && !m.lo16_lo && !m.mixed_bf_lo &&
                    wu->kind == core::WeightKind::Bf16InF32 && wu->data && wu->ne0 == LR && wu->ne1 == D) {
                    static int checks = [] { const char* e = std::getenv("STRATA_HC_UPMIX_CHECK"); return e ? std::atoi(e) : 0; }();
                    if (checks > 0) {   // the default pair first, kept for the comparison
                        --checks;
                        if (!bf16_proj(m.gemm, wu, m.lo16, m.gated, T, su, err)) return false;
                        gr_mix_r(m.R, m.grs, (const float*) wn->data, m.gated, m.mixed, m.mixed_bf, T, m.cs, m.mixed_h, nullptr, N);
                        std::vector<float> ref((size_t) T * N), got((size_t) T * N);
                        cudaMemcpyAsync(ref.data(), m.mixed, ref.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        upmixed = gr_upmix(m.lo16, (const uint16_t*) wu->data, m.R, m.grs, (const float*) wn->data,
                                           m.mixed, m.mixed_bf, m.mixed_h, T, m.cs, N, LR);
                        cudaMemcpyAsync(got.data(), m.mixed, got.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
                        double e2 = 0, r2 = 0, emax = 0;
                        for (size_t i = 0; i < ref.size(); ++i) {
                            const double dd = (double) got[i] - ref[i];
                            e2 += dd * dd; r2 += (double) ref[i] * ref[i]; emax = std::max(emax, std::fabs(dd));
                        }
                        std::fprintf(stderr, "strata: STRATA_HC_UPMIX_CHECK layer %lld half %d T %lld: mixed rel RMS %.3e, "
                                     "max |diff| %.3e (%s)\n", (long long) l, half, (long long) T,
                                     std::sqrt(e2 / std::max(r2, 1e-30)), emax, upmixed ? "upmix" : "upmix refused");
                    } else {
                        upmixed = gr_upmix(m.lo16, (const uint16_t*) wu->data, m.R, m.grs, (const float*) wn->data,
                                           m.mixed, m.mixed_bf, m.mixed_h, T, m.cs, N, LR);
                    }
                }
                if (!upmixed && !bf16_proj(m.gemm, wu, m.lo16, m.gated, T, su, err, 0, m.lo16_lo, 0, m.cs)) return false;
                if (!hcd && !inj_done && !bf16_proj(m.gemm, wi, m.xn16, m.inj, T, si, err, 0, m.xn16_lo, ldx != D ? ldx : 0, m.cs, xf16)) return false;
                if (upmixed) {
                } else if (gr_unfused()) {
                    gr_mix(m.xn, m.gated, m.mixed, m.mixed_bf, T, m.cs, m.mixed_h, m.mixed_bf_lo, N);
                } else {
                    gr_mix_r(m.R, m.grs, (const float*) wn->data, m.gated, m.mixed, m.mixed_bf, T, m.cs, m.mixed_h,
                             m.mixed_bf_lo, N);
                }

#if defined(STRATA_HAVE_DFLASH2)
                // DFlash2 prompt taps (set_prompt_taps): the block input this half's attention reads, for a tapped layer, of the rows of this
                // chunk that fall in [ptap_lo_, ptap_hi_).  The same copy as the verifier's tap (verify.cpp, df2_tap_rows), one stream.
                if (half == 0 && !ptap_layers_.empty() && !mj) {
                    const auto slot = std::find(ptap_layers_.begin(), ptap_layers_.end(), (int) l);
                    const int64_t r0 = std::max<int64_t>(ptap_lo_ - p0, 0), r1 = std::min<int64_t>(ptap_hi_ - p0, T);
                    if (slot != ptap_layers_.end() && r1 > r0) {
                        const int64_t nt = (int64_t) ptap_layers_.size(), row0 = p0 + r0 - ptap_lo_;
                        strata::kernels::df2_tap_rows(m.mixed + (size_t) r0 * (size_t) N,
                                                      ptap_dev_ + (size_t) (row0 * nt + (slot - ptap_layers_.begin())) * (size_t) N, nt * N, N, 1,
                                                      (int) (r1 - r0), m.cs);
                        if (slot == ptap_layers_.begin()) {   // the rows written (chunks run in position order: one run of them)
                            if (ptap_w_hi_ <= ptap_w_lo_) ptap_w_lo_ = p0 + r0;
                            ptap_w_hi_ = p0 + r1;
                        }
                    }
                }
#endif
                if (half == 1) {   // STRATA_ROUTER_TRACE_MIXPART: the mixing half's share of the MoE input just formed (gr_mix_part; see mix_part_on)
                    // m.bo is still the mixing half's output here (its write read it; the MoE combine that rewrites it comes below), and the
                    // gate is the one the real path formed, except under the fused up projection, which never writes it: then the same
                    // projection as the unfused path is taken again, from lo16 and the up matrix, while that matrix's scratch view still holds it
                    m.mix_done = false;
                    if (m.mix_part16 != nullptr) {
                        MixPartCount& mc = mix_part_count();
                        const int reason = gr_unfused() ? 1 : (upmixed && checkpoint_alias_on()) ? 0 : -1;
                        if (reason >= 0) {
                            ++mc.refused;
                            if (++mc.refused_by[reason] == 1)
                                std::fprintf(stderr, "strata: STRATA_ROUTER_TRACE_MIXPART: layer %lld not recorded (%s); the request summary counts the rest\n",
                                             (long long) l, kMixPartReason[reason]);
                        } else {
                            if (upmixed && !bf16_proj(m.gemm, wu, m.lo16, m.gated, T, su, err, 0, m.lo16_lo, 0, m.cs)) return false;
                            gr_mix_part(m.bo, m.mix_inj, m.grs, (const float*) wn->data, m.gated, m.mix_part16, T, m.cs, N);
                            m.mix_done = true;
                            ++mc.recorded;
                        }
                    }
                }
                if (wd_q8.data) {   // the HC GEMMs that read the scratch are enqueued: the next user waits for them
                    core::NativeDense::hc_bf16_release(m.cs, 0, 0);
                    core::NativeDense::hc_bf16_release(m.cs, 1, 0);
                }
                if (half == 0) m.attnw_done = false;   // ATTNW: set again by this layer's attention half only (its MoE half traces it)
                if (half == 0 && !core::is_qsa_layer(g, l)) {
                    // ======================= GDN =======================
                    ph(PT_GDN);
                    const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                                          *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                                          *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                                          *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                                          *wsa = need(v, "ssm_a", err);
                    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
                    pt.mark(kPfGdn, cs);
                    const int64_t gi = stp.gdn_slot;   // this visit's state ordinal (the stock plan: gdn_index; a looped pass: its own slot)
                    float* state = ss.gdn_state + (size_t) (gi - ss.gdn_ord0) * gdn_floats;
                    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                    if (!native_proj(m.gemm, wqkv, m.mixed_h, m.qkv, T, v.name("attn_qkv.weight"), err)) return false;
                    if (loop_on) strata::kernels::loop_lora_add(m.mixed, (int) N, m.qkv, (int) CONV, pass, l, strata::kernels::LoopTarget::kGdnQkv, (int) T, m.cs);
                    if (lora_on) strata::kernels::proj_lora_add(m.mixed, (int) N, m.qkv, (int) CONV, l, strata::kernels::LoopTarget::kGdnQkv, (int) T, m.cs, strata::kernels::kProjLoraSlotMain);
                    if (!native_proj(m.gemm, wg, m.mixed_h, m.z, T, v.name("attn_gate.weight"), err)) return false;
                    if (loop_on) strata::kernels::loop_lora_add(m.mixed, (int) N, m.z, (int) ZV, pass, l, strata::kernels::LoopTarget::kGdnZ, (int) T, m.cs);
                    if (lora_on) strata::kernels::proj_lora_add(m.mixed, (int) N, m.z, (int) ZV, l, strata::kernels::LoopTarget::kGdnZ, (int) T, m.cs, strata::kernels::kProjLoraSlotMain);
                    if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T, v.name("ssm_alpha.weight"), err, 2 * HV, m.mixed_bf_lo)) return false;
                    if (loop_on) strata::kernels::loop_lora_add(m.mixed, (int) N, m.ab, (int) (2 * HV), pass, l, strata::kernels::LoopTarget::kGdnA, (int) T, m.cs);
                    if (lora_on) strata::kernels::proj_lora_add(m.mixed, (int) N, m.ab, (int) (2 * HV), l, strata::kernels::LoopTarget::kGdnA, (int) T, m.cs, strata::kernels::kProjLoraSlotMain);
                    if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T, v.name("ssm_beta.weight"), err, 2 * HV, m.mixed_bf_lo)) return false;
                    if (loop_on) strata::kernels::loop_lora_add(m.mixed, (int) N, m.ab + HV, (int) (2 * HV), pass, l, strata::kernels::LoopTarget::kGdnB, (int) T, m.cs);
                    if (lora_on) strata::kernels::proj_lora_add(m.mixed, (int) N, m.ab + HV, (int) (2 * HV), l, strata::kernels::LoopTarget::kGdnB, (int) T, m.cs, strata::kernels::kProjLoraSlotMain);
                    pt.mark(kPfGdnConv, cs);   // "gdn" is the projections in; the rest on their own lines
                    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs, HV);
                    gdn_conv(conv, m.qkv, (const float*) wc->data, m.hbuf, T, EPS, m.cs, CONV);
                    pt.mark(kPfGdnRec, cs);
                    const int64_t ld_y = pf_pad() && T >= std::max<int64_t>(pf_switch_min_t(), 64) ? ZV + ZV_PAD : 0;
                    gdn_recurrence(state, m.hbuf, m.gate, m.beta, m.z, (const float*) wnm->data, EPS, m.y, m.y_h, T, m.cs,
                                   ld_y, HV, CONV);
                    pt.mark(kPfGdnOut, cs);
                    if (!native_proj(m.gemm, wo, m.y_h, m.bo, T, v.name("ssm_out.weight"), err, 0, ld_y)) return false;
                    if (loop_on) strata::kernels::loop_lora_add_f16(m.y_h, (int) (ld_y ? ld_y : ZV), m.bo, (int) N, pass, l, strata::kernels::LoopTarget::kGdnOut, (int) T, m.cs);
                    if (lora_on) strata::kernels::proj_lora_add_f16(m.y_h, (int) (ld_y ? ld_y : ZV), m.bo, (int) N, l, strata::kernels::LoopTarget::kGdnOut, (int) T, m.cs, strata::kernels::kProjLoraSlotMain);
                    ++gdn_index;
                } else if (half == 0) {
                    // ======================= QSA =======================
                    ph(PT_ATTN);
                    const int64_t qi = stp.qsa_slot;   // this visit's QSA state ordinal (the stock plan: qsa_index)
                    const core::QsaState& st = ss.qsa_states[qi];
                    const core::WeightRef *wq = need(v, "attn_q.weight", err), *wk = need(v, "attn_k.weight", err),
                                          *wv = need(v, "attn_v.weight", err), *wo = need(v, "attn_output.weight", err),
                                          *wik = need(v, "indexer.k_proj.weight", err),
                                          *wiq = need(v, "indexer.q_proj.weight", err),
                                          *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                                          *wiqn = need(v, "indexer.q_norm.weight", err),
                                          *wikn = need(v, "indexer.k_norm.weight", err);
                    if (!wq || !wk || !wv || !wo || !wik || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
                    pt.mark(kPfQsa, cs);
                    // a plain BF16 K or V reads the BF16 mixer input as the indexer's projections do (bf16_proj)
                    if (wk->bf16_projection()) { if (!bf16_proj(m.gemm, wk, m.mixed_bf, m.Kc, T, v.name("attn_k.weight"), err, 0, m.mixed_bf_lo)) return false; }
                    else if (!native_proj(m.gemm, wk, m.mixed_h, m.Kc, T, v.name("attn_k.weight"), err)) return false;
                    if (loop_on) strata::kernels::loop_lora_add(m.mixed, (int) N, m.Kc, KVW, pass, l, strata::kernels::LoopTarget::kQsaK, (int) T, m.cs);
                    if (lora_on) strata::kernels::proj_lora_add(m.mixed, (int) N, m.Kc, KVW, l, strata::kernels::LoopTarget::kQsaK, (int) T, m.cs, strata::kernels::kProjLoraSlotMain);
                    if (wv->bf16_projection()) { if (!bf16_proj(m.gemm, wv, m.mixed_bf, m.Vc, T, v.name("attn_v.weight"), err, 0, m.mixed_bf_lo)) return false; }
                    else if (!native_proj(m.gemm, wv, m.mixed_h, m.Vc, T, v.name("attn_v.weight"), err)) return false;
                    if (loop_on) strata::kernels::loop_lora_add(m.mixed, (int) N, m.Vc, KVW, pass, l, strata::kernels::LoopTarget::kQsaV, (int) T, m.cs);
                    if (lora_on) strata::kernels::proj_lora_add(m.mixed, (int) N, m.Vc, KVW, l, strata::kernels::LoopTarget::kQsaV, (int) T, m.cs, strata::kernels::kProjLoraSlotMain);
                    if (!native_proj(m.gemm, wq, m.mixed_h, m.Qf, T, v.name("attn_q.weight"), err)) return false;
                    if (loop_on) strata::kernels::loop_lora_add(m.mixed, (int) N, m.Qf, QFULL, pass, l, strata::kernels::LoopTarget::kQsaQ, (int) T, m.cs);
                    if (lora_on) strata::kernels::proj_lora_add(m.mixed, (int) N, m.Qf, QFULL, l, strata::kernels::LoopTarget::kQsaQ, (int) T, m.cs, strata::kernels::kProjLoraSlotMain);
                    if (!bf16_proj(m.gemm, wik, m.mixed_bf, m.idx_raw, T, v.name("indexer.k_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
                    if (!bf16_proj(m.gemm, wiq, m.mixed_bf, m.q_idx, T, v.name("indexer.q_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
                    if (pf_qsa_fuse_nr()) {   // K's norm and rotary in one pass (KVW = n_head_kv * head_dim: the rows the chain norms)
                        rms_rope_rows(m.Kc, KVW, g.head_dim, m.Kc, KVW, (const float*) wkn->data, T, g.n_head_kv, g.head_dim, EPS, p0,
                                      strata::kernels::rope_scaling(), m.cs);
                    } else {
                        rms_rows(m.Kc, (const float*) wkn->data, T * g.n_head_kv, g.head_dim, g.head_dim, EPS, m.cs);
                        rope(m.Kc, T, g.n_head_kv, g.head_dim, KVW, p0, strata::kernels::rope_scaling(), m.cs);
                    }
                    // KV streaming: this layer's cells [0, p0) come in from the host copy to the staging pool, and the
                    // chunk's cells go to the host copy, the staging pool, and the VRAM slots of resident blocks
                    const bool staged = st.kv_mode == 1;
                    if (staged) {
                        pt.mark(kPfKvStage, cs);
                        if (kv_pending == qi) {
                            if (cudaStreamWaitEvent(cs, m.kv_ready, 0) != cudaSuccess) {
                                err = "prefill: waiting for KV prefetch";
                                return false;
                            }
                            kv_pending = -1;
                        } else strata::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table), st.host,
                                                            core::qsa_kv_format(st),
                                                            (p0 + s.page_size - 1) / s.page_size, s, m.cs);
                        pt.mark(kPfQsa, cs);
                        pf_step("reading the prompt (batched, step sync): the K/V staged from RAM at layer", l);
                    }
                    // #579 #613 (HIP, opt-in A/B, STRATA_KV_HOST_DMA=1): the append writes the staging pool and the
                    // resident slots only, and one DMA copies the chunk's blocks from the staging pool to the host copy
                    // - no kernel writes host memory over PCIe.  The bytes every reader sees are the same (the staged
                    // first block is complete; past the chunk's last cell nothing is read until a later append writes
                    // it).  CUDA: never.
#if defined(STRATA_USE_HIP)
                    static const bool kv_host_dma = [] { const char* e = std::getenv("STRATA_KV_HOST_DMA"); return e && e[0] == '1'; }();
#else
                    constexpr bool kv_host_dma = false;
#endif
                    const bool host_by_dma = staged && kv_host_dma;
                    const strata::kernels::KvHostPools* host_w = host_by_dma ? nullptr : &st.host;
                    if (st.kv_hybrid) {   // K8V4: K INT8 unrotated, V rotated Q4_0 (only V and the output rotate)
                        // streamed: each half writes its part of the host copy and of the staging pool
                        strata::kernels::fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
                        const strata::kernels::KvHostPools hk = strata::kernels::kv_hybrid_k_half(st.host),
                                                           hv = strata::kernels::kv_hybrid_v_half(st.host),
                                                           sk = strata::kernels::kv_hybrid_k_half(m.stage),
                                                           sv = strata::kernels::kv_hybrid_v_half(m.stage);
                        const bool mirror = st.host.present();
                        kv_append(m.Kc, m.Kc, T, p0, st.page_table, s.page_size, nullptr, nullptr,
                                  st.k_q, st.k_q, st.k_scale, st.k_scale, m.cs, mirror ? &hk : nullptr,
                                  staged ? &sk : nullptr);
                        strata::kernels::kv_append_q4(st.v_q4, st.v_q4, st.page_table, p0, T, m.Vc, m.Vc, s, m.cs,
                                                      mirror ? &hv : nullptr, staged ? &sv : nullptr);
                    } else {
                        if (st.kv_rot) {   // rotated K and V (kv_q4.hpp), the queries below too, the output back
                            strata::kernels::fwht256_inplace_cuda(m.Kc, T * 2, m.cs);
                            strata::kernels::fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
                        }
                        if (st.kv_q4)
                            strata::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, p0, T, m.Kc, m.Vc, s, m.cs,
                                                          host_w, staged ? &m.stage : nullptr);
                        else
                            kv_append(m.Kc, m.Vc, T, p0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs,
                                      host_w, staged ? &m.stage : nullptr);
                        if (host_by_dma)
                            strata::kernels::kv_unstage_to_host(pools_of(m.stage, m.ident_table), st.host,
                                                                core::qsa_kv_format(st), p0 / s.page_size,
                                                                (p0 + T + s.page_size - 1) / s.page_size, s, m.cs);
                    }
                    if (staged) pf_step("reading the prompt (batched, step sync): the K/V append at layer", l);
                    // the pass choice (PfRun): a core QSA layer's K and V rows as the append just consumed them (rotated where the cache rotates) and
                    // the indexer's key rows go to pinned RAM; every visit of the layer overwrites the copy, so it holds the last run pass's rows,
                    // which a unit that stops fills into the later passes' slots (pf_fill_chunk)
                    if (pfr.retain) {
                        if (const int64_t rq = pfr.qrank(l); rq >= 0) {
                            const size_t per_layer = (size_t) pfr.ret_rows * (size_t) (2 * KVW + pfr.idx_w);
                            const int64_t rr = pfr.lm ? c0 : 0;
                            float* const kr = pfr.ret + (size_t) rq * per_layer + (size_t) rr * KVW;
                            float* const vr = pfr.ret + (size_t) rq * per_layer + (size_t) pfr.ret_rows * KVW + (size_t) rr * KVW;
                            float* const ir = pfr.ret + (size_t) rq * per_layer + (size_t) pfr.ret_rows * 2 * KVW + (size_t) rr * pfr.idx_w;
                            if (cudaMemcpyAsync(kr, m.Kc, (size_t) T * KVW * 4, cudaMemcpyDeviceToHost, m.cs) != cudaSuccess ||
                                cudaMemcpyAsync(vr, m.Vc, (size_t) T * KVW * 4, cudaMemcpyDeviceToHost, m.cs) != cudaSuccess ||
                                cudaMemcpyAsync(ir, m.idx_raw, (size_t) T * pfr.idx_w * 4, cudaMemcpyDeviceToHost, m.cs) != cudaSuccess) {
                                err = std::string("prefill: the pass choice's K/V rows could not be kept: ") + cudaGetErrorString(cudaGetLastError());
                                return false;
                            }
                        }
                    }
                    if (pf_qsa_fuse_nr()) {   // the query split, norm and rotary in one pass: Qf's rows are QFULL wide, q's QW
                        rms_rope_rows(m.Qf, QFULL, 2 * g.head_dim, m.q, QW, (const float*) wqn->data, T, g.n_head, g.head_dim, EPS, p0,
                                      strata::kernels::rope_scaling(), m.cs);
                    } else {
                        split_q(m.Qf, m.q, T, m.cs, g.n_head, g.head_dim);
                        rms_rows(m.q, (const float*) wqn->data, T * g.n_head, g.head_dim, g.head_dim, EPS, m.cs);
                        rope(m.q, T, g.n_head, g.head_dim, QW, p0, strata::kernels::rope_scaling(), m.cs);
                    }
                    if (st.kv_rot) strata::kernels::fwht256_inplace_cuda(m.q, T * g.n_head, m.cs);
                    if (pf_qsa_fuse_nr()) {   // the indexer query's norm and rotary in one pass (IDXQ = idx_q_heads * idx_key_dim)
                        rms_rope_rows(m.q_idx, IDXQ, g.idx_key_dim, m.q_idx, IDXQ, (const float*) wiqn->data, T, g.idx_q_heads,
                                      g.idx_key_dim, EPS, p0, strata::kernels::rope_scaling(), m.cs);
                    } else {
                        rms_rows(m.q_idx, (const float*) wiqn->data, T * g.idx_q_heads, g.idx_key_dim, g.idx_key_dim, EPS, m.cs);
                        rope(m.q_idx, T, g.idx_q_heads, g.idx_key_dim, IDXQ, p0, strata::kernels::rope_scaling(), m.cs);
                    }
                    // the indexer appends, token by token; then scores + selection for many queries at once:
                    // a query reads completed blocks (final once completed) and `dead` for its own tail block
                    const strata::kernels::QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                    pt.mark(kPfQsaIdx, cs);
                    // C-2: the chunk's appends in three launches instead of one per token (the same end state:
                    // the queries below read it only after the whole chunk is appended). STRATA_INDEXER_PER_TOKEN=1: the old
                    try {
                        static const bool per_token = std::getenv("STRATA_INDEXER_PER_TOKEN") != nullptr;
                        if (!per_token) {
                            strata::kernels::native_qsa_indexer_append_batch(m.idx_raw, T, p0, 0, (const float*) wikn->data,
                                                                             EPS, ib, s, st.max_cells,
                                                                             strata::kernels::rope_scaling(), m.cs);
                        }
                        for (int64_t t = 0; per_token && t < T; ++t) {
                            const int32_t* step_t = m.steps_dev + t * strata::kernels::kStepCount;
                            strata::kernels::native_qsa_indexer_append(m.idx_raw + t * IDXK, step_t + strata::kernels::kStepPos, 0,
                                                                       (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                                       strata::kernels::rope_scaling(), m.cs);
                        }
                    } catch (const std::exception& e) { err = std::string("prefill indexer: ") + e.what(); return false; }
                    pt.mark(kPfQsaSel, cs);
                    for (int64_t t0 = 0; t0 < T; t0 += m.sel_batch) {
                        const int64_t nb = std::min(m.sel_batch, T - t0);
                        const int32_t* steps0 = m.steps_dev + t0 * strata::kernels::kStepCount;
                        // C-1: the grid reaches the batch's last query's n_bid (they rise with the position)
                        const int64_t active = (int64_t) m.steps_host[(size_t) ((t0 + nb - 1) * strata::kernels::kStepCount +
                                                                                strata::kernels::kStepNBid)] + 1;
                        // the scores on tensor cores (3xTF32: FP32-level, not bitwise), below sm_80 the FP32 tiled kernel with STRATA_SELECT_SIMT=1;
                        // STRATA_SELECT_OLD=1: the warp kernel
                        static const bool old_sel = std::getenv("STRATA_SELECT_OLD") != nullptr;
                        if (old_sel || !strata::kernels::qsa_block_scores_tc(st.idx_pooled, st.idx_dead, m.q_idx + t0 * IDXQ,
                                                                             steps0, nb, m.max_blocks, s, m.sel_scores,
                                                                             m.cs, active))
                            strata::kernels::qsa_block_scores(st.idx_pooled, st.idx_dead, m.q_idx + t0 * IDXQ, steps0, nb,
                                                              m.max_blocks, s, m.sel_scores, m.cs, active);
                        strata::kernels::qsa_block_topk(m.sel_scores, steps0, nb, m.max_blocks, m.cap, s,
                                                        m.sel_ids + t0 * m.cap, m.cs, active);
                    }
                    // STRATA_SEL_OVERLAP (debug, D-1's question): how much do neighbouring queries' selections share?
                    // Per tile of 16 queries: the union of their selected cells against the sum of their widths.
                    if (static const bool ovl = std::getenv("STRATA_SEL_OVERLAP") != nullptr; ovl && qi == 0) {
                        std::vector<int32_t> ids((size_t) (T * m.cap));
                        cudaMemcpyAsync(ids.data(), m.sel_ids, ids.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
                        double sum_w = 0, sum_u = 0;
                        for (int64_t t0 = 0; t0 + 16 <= T; t0 += 16) {
                            std::vector<int32_t> u;
                            for (int64_t t = t0; t < t0 + 16; ++t) {
                                const int64_t w = m.steps_host[(size_t) (t * strata::kernels::kStepCount + strata::kernels::kStepWidth)];
                                sum_w += (double) w;
                                u.insert(u.end(), ids.begin() + t * m.cap, ids.begin() + t * m.cap + w);
                            }
                            std::sort(u.begin(), u.end());
                            sum_u += (double) (std::unique(u.begin(), u.end()) - u.begin());
                        }
                        std::fprintf(stderr, "strata prefill: selection overlap at %lld: 16-query tiles read %.1f%% of the "
                                             "cells one query at a time does\n", (long long) p0, sum_w > 0 ? 100.0 * sum_u / sum_w : 0.0);
                    }
                    // STRATA_IDX_FP16_CHECK: would FP16 pooled indexer keys select the same cells? (the KV-streaming
                    // design's last question). Every query is selected again from the pooled keys and `dead` rounded
                    // to fp16 (exactly what an fp16 store reads back); the agreement with the fp32 selection is
                    // printed cumulatively after each chunk's last QSA layer. Debug: syncs per layer.
                    if (static const bool f16chk = std::getenv("STRATA_IDX_FP16_CHECK") != nullptr; f16chk) {
                        static float *pooled16 = nullptr, *dead16 = nullptr;
                        static int32_t* ids16 = nullptr;
                        static double shared = 0, cells = 0;
                        static long long queries = 0, same = 0, sel_queries = 0;
                        const int64_t rows = st.idx_pooled_rows;
                        if (pooled16 == nullptr &&
                            (cudaMalloc((void**) &pooled16, (size_t) rows * s.idx_dim * 4) != cudaSuccess ||
                             cudaMalloc((void**) &dead16, (size_t) s.idx_dim * 4) != cudaSuccess ||
                             cudaMalloc((void**) &ids16, (size_t) (m.T * m.cap) * 4) != cudaSuccess)) {
                            err = "STRATA_IDX_FP16_CHECK: no room for its buffers";
                            return false;
                        }
                        round_f16(st.idx_pooled, pooled16, rows * s.idx_dim, m.cs);
                        round_f16(st.idx_dead, dead16, s.idx_dim, m.cs);
                        for (int64_t t0 = 0; t0 < T; t0 += m.sel_batch) {
                            const int64_t nb = std::min(m.sel_batch, T - t0);
                            const int32_t* steps0 = m.steps_dev + t0 * strata::kernels::kStepCount;
                            strata::kernels::qsa_block_scores(pooled16, dead16, m.q_idx + t0 * IDXQ, steps0, nb,
                                                              m.max_blocks, s, m.sel_scores, m.cs);
                            strata::kernels::qsa_block_topk(m.sel_scores, steps0, nb, m.max_blocks, m.cap, s,
                                                            ids16 + t0 * m.cap, m.cs);
                        }
                        std::vector<int32_t> a((size_t) (T * m.cap)), b((size_t) (T * m.cap));
                        cudaMemcpyAsync(a.data(), m.sel_ids, a.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(b.data(), ids16, b.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
                        for (int64_t t = 0; t < T; ++t) {
                            const int64_t w = m.steps_host[(size_t) (t * strata::kernels::kStepCount + strata::kernels::kStepWidth)];
                            const int32_t *x = a.data() + t * m.cap, *y = b.data() + t * m.cap;
                            int64_t i = 0, j = 0, c = 0;
                            while (i < w && j < w) {
                                if (x[i] == y[j]) { ++c; ++i; ++j; } else if (x[i] < y[j]) ++i; else ++j;
                            }
                            ++queries;
                            same += c == w;
                            if (p0 + t + 1 > m.cap) { ++sel_queries; shared += (double) c; cells += (double) w; }
                        }
                        if (qi + 1 == g.n_qsa_layers())
                            std::fprintf(stderr, "strata prefill: FP16 indexer keys: %lld of %lld selections identical; "
                                                 "where the selection is sparse, %.4f%% of cells shared (%lld queries)\n",
                                         same, queries, cells > 0 ? 100.0 * shared / cells : 100.0, sel_queries);
                    }
                    // STRATA_QSA_DUMP=<file>: append every QSA layer's selected cells for the prompt's last
                    // STRATA_QSA_DUMP_LAST (4096) positions - records of int32 {qsa layer, pos0, T, cap} + T*cap cells,
                    // for tools/qsa_locality.py (how local the sparse attention's reads are: the KV-streaming question).
                    // STRATA_QSA_DUMP_LAYER=i: QSA layer i only; STRATA_QSA_DUMP_STEPS=1: each record then ends with the
                    // T * kStepCount steps too (tests/cuda/pa_bench.cpp replays such a record)
                    if (static const char* dump = std::getenv("STRATA_QSA_DUMP"); dump != nullptr) {
                        static const long long last = std::getenv("STRATA_QSA_DUMP_LAST")
                                                          ? std::atoll(std::getenv("STRATA_QSA_DUMP_LAST")) : 4096;
                        static const int only = std::getenv("STRATA_QSA_DUMP_LAYER") ? std::atoi(std::getenv("STRATA_QSA_DUMP_LAYER")) : -1;
                        if (p0 + T > pos0 + n - last && (only < 0 || only == (int) qi)) {
                            std::vector<int32_t> h((size_t) (T * m.cap));
                            cudaMemcpyAsync(h.data(), m.sel_ids, h.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                            cudaStreamSynchronize(m.cs);
                            if (std::FILE* f = std::fopen(dump, "ab")) {
                                const int32_t hdr[4] = {(int32_t) qi, (int32_t) p0, (int32_t) T, (int32_t) m.cap};
                                std::fwrite(hdr, 4, 4, f);
                                std::fwrite(h.data(), 4, h.size(), f);
                                if (std::getenv("STRATA_QSA_DUMP_STEPS")) {
                                    std::vector<int32_t> sv((size_t) (T * strata::kernels::kStepCount));
                                    cudaMemcpy(sv.data(), m.steps_dev, sv.size() * 4, cudaMemcpyDeviceToHost);
                                    std::fwrite(sv.data(), 4, sv.size(), f);
                                }
                                std::fclose(f);
                            }
                        }
                    }
                    const strata::kernels::QsaAttnPools pools = staged ? pools_of(m.stage, m.ident_table)
                                                                       : core::qsa_attn_pools(st);
                    // STRATA_ROUTER_TRACE_ATTNW=M (measurement): the window's attention probabilities, recomputed from this layer's Q (rotated and
                    // normed, as the attention below reads it), the same pools and the same selection, before the attention (attnw_tap_notes.md)
                    if (m.attnw != nullptr) {
                        AttnwCount& ac = attnw_count();
                        int reason = -1;
                        if (checkpoint_alias_on()) reason = 0;
                        else if (!attn_window_record(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s, attnw_window(), m.attnw, T, m.cs))
                            reason = 1;
                        if (reason < 0) {
                            ++ac.recorded;
                            m.attnw_done = true;
                        } else {
                            ++ac.refused;
                            if (++ac.refused_by[reason] == 1)
                                std::fprintf(stderr, "strata: STRATA_ROUTER_TRACE_ATTNW: layer %lld not recorded (%s); the request summary counts the rest\n",
                                             (long long) l, kAttnwReason[reason]);
                        }
                    }
                    pt.mark(kPfQsaAttn, cs);
                    // perf-review D-1: the whole chunk on tensor cores, one block per (query, KV head), FP32-level
                    // accuracy but not bitwise (qsa_prompt_attn.hpp). Q4_0 KV, or STRATA_PROMPT_ATTN_OLD=1: the
                    // decode kernel, 32 queries at a time (K8V4 runs the tensor kernel's mode 3: INT8 K,
                    // V dequantized from its q4_0 blocks to fp16 at gather)
                    static const bool old_attn = std::getenv("STRATA_PROMPT_ATTN_OLD") != nullptr;
                    const int64_t ld_a = pf_pad() && T >= std::max<int64_t>(pf_switch_min_t(), 64) ? QW + ZV_PAD : 0;
                    // STRATA_PF_QSA_FUSE_GATE=1: the gate runs in the attention epilogue (fp16 straight to attn_h, no fp32 attn,
                    // no gate_attn pass). A kernel that refuses, the old kernel, and a rotated output (kv_rot / hybrid rotate it
                    // before the gate) take the two steps below.
                    const bool gated = pf_qsa_fuse_gate() && !old_attn && !st.kv_rot && !st.kv_hybrid &&
                                       strata::kernels::qsa_prompt_attn_batch_gated(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s,
                                                                                    m.Qf, m.attn_h, ld_a > 0 ? ld_a : QW, T, m.cs);
                    if (!gated) {
                        if (old_attn || !strata::kernels::qsa_prompt_attn_batch(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s,
                                                                                m.attn, T, m.cs))
                            for (int64_t t0 = 0; t0 < T; t0 += m.attn_batch) {
                                const int64_t nb = std::min(m.attn_batch, T - t0);
                                strata::kernels::qsa_decode_attn_batch(m.q + t0 * QW, pools, m.sel_ids + t0 * m.cap,
                                                                       m.steps_dev + t0 * strata::kernels::kStepCount, m.cap,
                                                                       s, m.attn_scratch, m.attn + t0 * QW, nb, m.cs);
                            }
                        if (st.kv_rot || st.kv_hybrid) strata::kernels::fwht256_inplace_cuda(m.attn, T * g.n_head, m.cs);
                    }
                    pt.mark(kPfQsa, cs);
                    if (!gated) gate_attn(m.attn, m.Qf, m.attn_h, T, m.cs, ld_a, g.n_head, g.head_dim);
                    if (!native_proj(m.gemm, wo, m.attn_h, m.bo, T, v.name("attn_output.weight"), err, 0, ld_a)) return false;
                    if (loop_on) strata::kernels::loop_lora_add_f16(m.attn_h, (int) (ld_a ? ld_a : QW), m.bo, (int) N, pass, l, strata::kernels::LoopTarget::kQsaO, (int) T, m.cs);
                    if (lora_on) strata::kernels::proj_lora_add_f16(m.attn_h, (int) (ld_a ? ld_a : QW), m.bo, (int) N, l, strata::kernels::LoopTarget::kQsaO, (int) T, m.cs, strata::kernels::kProjLoraSlotMain);
                    ++qsa_index;
                    if (!kv_prefetch_after(sidx + 1)) return false;
                } else {
                    // ======================= MoE =======================
                    const core::WeightRef *wr = need(v, "ffn_gate_inp.weight", err),
                                          *wgi = need(v, "ffn_gate_inp_shexp.weight", err),
                                          *wsg = need(v, "ffn_gate_shexp.weight", err),
                                          *wsu = need(v, "ffn_up_shexp.weight", err),
                                          *wsd = need(v, "ffn_down_shexp.weight", err);
                    if (!wr || !wgi || !wsg || !wsu || !wsd) return false;
                    ph(PT_ROUTER);
                    pt.mark(kPfRouter, cs);
                    if (!bf16_proj(m.gemm, wr, m.mixed_bf, m.logits, T, v.name("ffn_gate_inp.weight"), err, 0, m.mixed_bf_lo)) return false;
                    // STRATA_ROUTER_TRACE_GRAD (measurement, the last layer): the router GEMM's logits, copied before the loop adapter or a stand-in
                    // changes them.  The combine's own refusals (peer, latent) are checked where the combine inputs are final, below.
                    std::vector<float> grad_logits;
                    int grad_why = -1;
                    const bool grad_last = grad_on() && l == g.n_layers - 1;
                    if (grad_last) {
                        if (sa.on) grad_why = 0;
                        else if (loop_on) grad_why = 1;
                        else if (std::getenv("STRATA_DBG_ROUTE_OVERRIDE") != nullptr) grad_why = 2;
                        if (grad_why < 0) {
                            grad_logits.resize((size_t) (T * m.g->n_expert));
                            cudaStreamSynchronize((cudaStream_t) m.cs);
                            cudaMemcpy(grad_logits.data(), m.logits, grad_logits.size() * sizeof(float), cudaMemcpyDeviceToHost);
                        }
                    }
                    if (loop_on) strata::kernels::loop_lora_add(m.mixed, (int) N, m.logits, (int) m.g->n_expert, pass, l, strata::kernels::LoopTarget::kMoeGate, (int) T, m.cs);
                    route(m.logits, m.ids, m.w, T, m.g->n_expert, m.cs, K);
                    // STRATA_ROUTER_TRACE_PREFILL=1 (measurement, off by default): the chunk's sampled prompt tokens (absolute position divisible
                    // by STRATA_ROUTER_TRACE_PREFILL_EVERY) get this layer's router input (m.mixed_bf, bf16) and the router's own top-K (m.ids,
                    // before the stand-ins) copied to the host and written to the router trace.  Nothing is copied or synced otherwise.
                    if (strata::core::router_trace_prefill_on()) {
                        const int64_t every = strata::core::router_trace_prefill_every();
                        std::vector<int64_t> sel;
                        for (int64_t t = 0; t < T; ++t)
                            if ((p0 + t) % every == 0) sel.push_back(t);
                        if (!sel.empty()) {
                            const int64_t S = (int64_t) sel.size();
                            std::vector<int32_t> rpos((size_t) S), rtok((size_t) S), rids((size_t) (S * K));
                            std::vector<uint16_t> rx((size_t) (S * N));
                            // MIXPART: the mixing half's share of the same rows, when it was formed for this layer (mix_done); refused: not written
                            const bool mixpart = m.mix_done && strata::core::router_trace_mixpart_on();
                            std::vector<uint16_t> rxm(mixpart ? (size_t) (S * N) : 0);
                            // ATTNW: the window's probabilities of the same rows, when this layer's attention half recorded them (attnw_done)
                            const int64_t aw = attnw_window();
                            const bool attnw_rec = m.attnw_done && aw > 0 && strata::core::router_trace_prefill_on();
                            std::vector<float> rwin(attnw_rec ? (size_t) (S * aw) : 0);
                            cudaStreamSynchronize((cudaStream_t) m.cs);
                            for (int64_t j = 0; j < S; ++j) {
                                const int64_t t = sel[(size_t) j];
                                rpos[(size_t) j] = (int32_t) (p0 + t);
                                rtok[(size_t) j] = (int32_t) tokens[c0 + t];
                                cudaMemcpy(rx.data() + j * N, m.mixed_bf + t * N, (size_t) N * 2, cudaMemcpyDeviceToHost);
                                cudaMemcpy(rids.data() + j * K, m.ids + t * K, (size_t) K * 4, cudaMemcpyDeviceToHost);
                                if (mixpart) cudaMemcpy(rxm.data() + j * N, m.mix_part16 + t * N, (size_t) N * 2, cudaMemcpyDeviceToHost);
                                if (attnw_rec) cudaMemcpy(rwin.data() + j * aw, m.attnw + t * aw, (size_t) aw * 4, cudaMemcpyDeviceToHost);
                            }
                            strata::core::router_trace_prefill(l, rpos.data(), rtok.data(), rx.data(), rids.data(), S, K, N);
                            if (mixpart) strata::core::router_trace_mixpart(l, rpos.data(), rtok.data(), rxm.data(), S, N);
                            if (attnw_rec) strata::core::router_trace_attnw(l, rpos.data(), rtok.data(), rwin.data(), S, aw);
                        }
                    }
                    // RESEARCH HOOK (141-research, opt-in, never on by default): STRATA_DBG_FEAT=<file> dumps, per MoE layer and chunk,
                    // the routed ids + weights (and for the layers in STRATA_DBG_FEAT_LAYERS the router-input hidden state, bf16);
                    // STRATA_DBG_ROUTE_OVERRIDE=<file> replaces the routing of the layers listed in that file with the file's ids + weights.
                    {
                        static const char* feat_path = std::getenv("STRATA_DBG_FEAT");
                        static const char* ovr_path = std::getenv("STRATA_DBG_ROUTE_OVERRIDE");
                        if (feat_path != nullptr || ovr_path != nullptr) {
                            static std::FILE* ff = feat_path ? std::fopen(feat_path, "wb") : nullptr;
                            static std::vector<bool> featl = [] {
                                std::vector<bool> r(64, false);
                                const char* e = std::getenv("STRATA_DBG_FEAT_LAYERS");
                                std::string s = e ? e : "3,4,15,16,27,28,39,40";
                                size_t i = 0;
                                while (i < s.size()) { size_t j = s.find(',', i); if (j == std::string::npos) j = s.size(); int v = std::atoi(s.substr(i, j - i).c_str()); if (v >= 0 && v < 64) r[(size_t) v] = true; i = j + 1; }
                                return r;
                            }();
                            static int64_t posl[64] = {};
                            struct Ovr { std::vector<int32_t> ids; std::vector<float> w; };
                            static std::map<std::pair<int32_t, int32_t>, Ovr> ovr = [K] {   // (the file's records carry the model's K picks a token)
                                std::map<std::pair<int32_t, int32_t>, Ovr> mp;
                                const char* p = std::getenv("STRATA_DBG_ROUTE_OVERRIDE");
                                std::FILE* f = p ? std::fopen(p, "rb") : nullptr;
                                if (f == nullptr) return mp;
                                int32_t h[3];
                                while (std::fread(h, 4, 3, f) == 3) {
                                    Ovr o; o.ids.resize((size_t) h[2] * (size_t) K); o.w.resize((size_t) h[2] * (size_t) K);
                                    if (std::fread(o.ids.data(), 4, o.ids.size(), f) != o.ids.size()) break;
                                    if (std::fread(o.w.data(), 4, o.w.size(), f) != o.w.size()) break;
                                    mp[{h[0], h[1]}] = std::move(o);
                                }
                                std::fclose(f);
                                std::fprintf(stderr, "route override: %zu records\n", mp.size());
                                return mp;
                            }();
                            const int32_t pos = (int32_t) posl[l & 63];
                            posl[l & 63] += T;
                            cudaStreamSynchronize((cudaStream_t) m.cs);
                            if (ff != nullptr) {
                                std::vector<int32_t> hid((size_t) T * K); std::vector<float> hw((size_t) T * K);
                                cudaMemcpy(hid.data(), m.ids, hid.size() * 4, cudaMemcpyDeviceToHost);
                                cudaMemcpy(hw.data(), m.w, hw.size() * 4, cudaMemcpyDeviceToHost);
                                std::vector<uint16_t> ids16(hid.size()), w16(hw.size());
                                for (size_t i = 0; i < hid.size(); ++i) { ids16[i] = (uint16_t) hid[i]; w16[i] = (uint16_t) (((*(const uint32_t*) &hw[i]) + 0x8000u) >> 16); }
                                const int32_t hd[4] = {(int32_t) l, pos, (int32_t) T, featl[(size_t) (l & 63)] ? 1 : 0};
                                std::fwrite(hd, 4, 4, ff);
                                std::fwrite(ids16.data(), 2, ids16.size(), ff);
                                std::fwrite(w16.data(), 2, w16.size(), ff);   // bf16 weights
                                if (hd[3]) {
                                    std::vector<uint16_t> hx((size_t) T * N);
                                    cudaMemcpy(hx.data(), m.mixed_bf, hx.size() * 2, cudaMemcpyDeviceToHost);
                                    std::fwrite(hx.data(), 2, hx.size(), ff);
                                }
                            }
                            auto it = ovr.find({(int32_t) l, pos});
                            if (it != ovr.end() && (int64_t) it->second.ids.size() == T * K) {
                                cudaMemcpy(m.ids, it->second.ids.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice);
                                cudaMemcpy(m.w, it->second.w.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice);
                            }
                        }
                    }
                    // STRATA_PREFILL_STANDIN: the decode stand-in rule on this chunk's top-10, before anything counts or groups the picks
                    // (after the debug hook above, so its dumps are the router's own picks).  The residency row is this layer's host_res:
                    // a slot is usable only where it holds a number >= 0 - the test the dispatch below makes, and the lent slots are -1
                    // for the prompt (generate.cpp sets them kNotResident when it lends them).  The router's own picks stay in sa.pre.
                    // --loop-adapter (loop types 1-4), as decode's: this core layer's pass-1 record; a later pass counts the picks a pass-1 substitute
                    // served (before its stand-ins); type 1 serves a later pass's picks real (no stand-ins on it), type 3 repairs (LoopPick)
                    const auto& lpad = strata::kernels::loop_adapter();
                    const bool lp_core = loop_on && l >= lpad.core_start && l < lpad.core_end;
                    const int64_t lp_lr = lp_core ? l - lpad.core_start : 0;
                    // the device record's slot of this visit: its own core layer, or slot 0 under the checkpoint alias (loop_rec_slots: one
                    // layer's slice is live at a time there, the host copy carries the rest).  orig and sub keep one slice per core layer
                    const int64_t rec_slot = checkpoint_alias_on() ? 0 : lp_lr;
                    int32_t* const lp_or = lp_core ? m.lrec.orig + lp_lr * m.lrec.cap * K : nullptr;
                    uint16_t* const lp_sb = lp_core ? m.lrec.sub + lp_lr * m.lrec.cap : nullptr;
                    const bool lp_first = lp_core && pass == 0;
                    const bool lp_later = lp_core && pass > 0;
                    const int lp_type = strata::kernels::prefill_loop_type();
                    const bool lp_exact = lp_later && lp_type == 1;   // type 1: every pick of a later pass is real (no stand-in, mask or skip)
                    // E10: this visit's pick policy, from the table the decode path reads too (verify.cpp loop_visit_policy): the type's rules,
                    // a later pass's stand-in ranks and its open budget.  The stand-in call below takes its floor, edge and budget from it, as
                    // decode's route kernel does (native_router.cu), so the prompt and the decode run one policy
                    const strata::kernels::LoopPick lp_pick = strata::core::loop_visit_policy(lp_type, pass, lp_core, lp_or, lp_sb);
                    // type 4: the reuse map of this layer (the pass-1 rank a later entry reuses, or -1); the rec and the combine are below
                    int32_t* const lp_ru = lp_core && strata::kernels::loop_keeps(lp_type) ? m.lrec.reuse + lp_lr * m.lrec.cap * K : nullptr;
                    // layer-major (the host copies of the pass-1 record, see LmHost): a later visit of this core layer loads its chunk's rows
                    // of the record from the host before it reads them - the device slices hold the last chunk's rows of each layer only
                    const bool lm_rec = phase == PH_LAYER && lmh.loop_rec && lp_core;
                    // the chunk's rows that have a host record: the first lmh.nrec tokens (all of them, unless the admission kept fewer).  The
                    // rest of the chunk has no pass-1 picks, so its later pass routes them as type 2 does (one pipeline: only the record differs)
                    const int64_t lm_h = lm_rec ? std::max<int64_t>(0, std::min<int64_t>(T, lmh.nrec - c0)) : 0;
                    if (lm_rec && lp_later) {
                        bool up = true;
                        if (lm_h > 0)
                            up = cudaMemcpyAsync(lp_or, lmh.orig_h + ((size_t) lp_lr * lmh.nrec + c0) * K, (size_t) lm_h * K * sizeof(int32_t),
                                                 cudaMemcpyHostToDevice, cs) == cudaSuccess &&
                                 cudaMemcpyAsync(lp_sb, lmh.sub_h + (size_t) lp_lr * lmh.nrec + c0, (size_t) lm_h * sizeof(uint16_t),
                                                 cudaMemcpyHostToDevice, cs) == cudaSuccess &&
                                 (lmh.rec_h == nullptr ||
                                  cudaMemcpyAsync(m.lrec.rec + rec_slot * m.lrec.rec_cap * K * N,
                                                  lmh.rec_h + ((size_t) lp_lr * lmh.nrec + c0) * K * N, (size_t) lm_h * K * N * sizeof(uint16_t),
                                                  cudaMemcpyHostToDevice, cs) == cudaSuccess);
                        // -1 matches no expert: a token without a record has no reuse and no substitute in this pass (loop_pick_status is 0)
                        if (up && lm_h < T)
                            up = cudaMemsetAsync(lp_or + lm_h * K, 0xFF, (size_t) (T - lm_h) * K * sizeof(int32_t), cs) == cudaSuccess &&
                                 cudaMemsetAsync(lp_sb + lm_h, 0, (size_t) (T - lm_h) * sizeof(uint16_t), cs) == cudaSuccess;
                        if (!up) {
                            err = "prefill: the layer-major pass-1 record upload failed";
                            return false;
                        }
                    }
                    // type 8 (STRATA_LOOP_P2_NEW=none), a later pass: the rows' ten picks are pass 1's, pinned before any count reads them, as
                    // decode's route kernel does (native_router.cu: the pin replaces the router's top-ten, then the stand-in substitution runs on
                    // the pinned ids; the CCE bias and the mask moves choose nothing on a pinned row).  Only the rows with a pass-1 record can be
                    // pinned: the admission's spilled rows (past lmh.nrec, lp_or = -1) keep the router's picks and take the type-2 twin's rule.
                    if (lp_later && lp_pick.pin) {
                        const int64_t pin_rows = lm_rec ? lm_h : (int64_t) T;
                        if (pin_rows > 0) strata::kernels::loop_pin_picks(m.logits, g.n_expert, m.ids, m.w, lp_or, pin_rows, (int) K, cs);
                    }
                    if (lp_first) strata::kernels::loop_pick_save(m.ids, lp_or, (int) T, 0, cs);
                    if (lp_later) strata::kernels::loop_pick_count(m.ids, lp_or, lp_sb, (int) T, 0, m.lrec.cnt, cs);
                    if (lp_later && strata::kernels::loop_keeps(lp_type))
                        strata::kernels::loop_reuse_mark(m.ids, lp_or, lp_sb, (int) T, 0, lp_ru, m.lrec.cnt, cs);
                    bool sa_now = false;   // this layer's stand-ins ran: the host copy of the picks and the tallies below apply
                    // STRATA_PREFILL_STANDIN_ONLY (off with a loop adapter): every pick goes to a resident expert, so nothing is read
                    const bool sa_only = sa.only && !loop_on;
                    if (sa.on && !lp_exact) {
                        cudaMemcpyAsync(sa.res + (size_t) l * (size_t) g.n_expert, m.host_res + (size_t) l * (size_t) g.n_expert,
                                        (size_t) g.n_expert * sizeof(int32_t), cudaMemcpyHostToDevice, cs);
                        // the policy's floor (type 5, type 7 later passes, STRATA_LOOP_P2_STANDIN_RANKS) and last rank override the configured ones,
                        // with no exact edge under a floor override, and no budget bound under a floor override or an open budget (native_router.cu)
                        // the rows past the kept record (the admission's spill, lmh.nrec) take the non-keeping twin's visit: type 2's policy, with
                        // the same rule, so the kernel reads its rule for those rows (standin_route, lp_norec).  Not a keeping type: the same as the visit
                        const strata::kernels::LoopPick lp_norec = strata::kernels::loop_keeps(lp_type) ? strata::core::loop_visit_policy(2, pass, lp_core, nullptr, nullptr) : lp_pick;
                        auto rule_of = [&](const strata::kernels::LoopPick& P) -> StandinRule {
                            const bool floor_over = P.lo >= 0;
                            const bool no_budget = floor_over || P.open;
                            return StandinRule{floor_over ? P.lo : sa.lo, P.hi >= 0 ? P.hi : sa.hi, floor_over ? -1.0f : sa.edge,
                                               no_budget ? 0.0f : sa.budget, no_budget ? 0.0f : sa.budget_tail, sa.wmax};
                        };
                        if (sa_only) {
                            // every rank may swap, with no score gap limit (DeepSeek's APPENDS rule); a pick with no resident candidate left
                            // takes the layer's first resident expert, keeping its weight.  No agree rule: it would give picks back to the files
                            const StandinRule only_rule{0, (int) K - 1, -1.0f, 0.0f, 0.0f, 0.0f};
                            const int32_t* row = m.host_res + (size_t) l * (size_t) g.n_expert;
                            int32_t fb = -1;
                            for (int64_t e = 0; e < g.n_expert && fb < 0; ++e)
                                if (row[e] >= 0) fb = (int32_t) e;
                            standin_route(m.logits, m.ids, m.w, T, g.n_expert, sa.res + (size_t) l * (size_t) g.n_expert, 1e30f, sa.pre, cs,
                                          only_rule, only_rule, nullptr, nullptr, K);
                            standin_only(m.ids, sa.res + (size_t) l * (size_t) g.n_expert, T, fb, cs, K);
                        } else {
                            standin_route(m.logits, m.ids, m.w, T, g.n_expert, sa.res + (size_t) l * (size_t) g.n_expert, sa.margin, sa.pre, cs,
                                          rule_of(lp_pick), rule_of(lp_norec), &lp_pick, &lp_norec, K);
                            if (sa.agree)
                                standin_agree(m.logits, m.ids, m.w, T, g.n_expert, sa.res + (size_t) l * (size_t) g.n_expert, sa.pre, sa.needed, cs, K);
                        }
                        sa_now = true;
                    }
                    // --loop-adapter: pass 1 marks the ranks whose served pick is not the router's (after the stand-ins and their agree)
                    if (lp_first) strata::kernels::loop_pick_mark(m.ids, lp_or, lp_sb, (int) T, 0, m.lrec.cnt, cs);
                    if (lm_rec && lp_first && lm_h > 0) {   // layer-major: this chunk's rows (those with a record) of the pass-1 picks and substitute bits go to the host
                        const bool down = cudaMemcpyAsync(lmh.orig_h + ((size_t) lp_lr * lmh.nrec + c0) * K, lp_or, (size_t) lm_h * K * sizeof(int32_t),
                                                          cudaMemcpyDeviceToHost, cs) == cudaSuccess &&
                                          cudaMemcpyAsync(lmh.sub_h + (size_t) lp_lr * lmh.nrec + c0, lp_sb, (size_t) lm_h * sizeof(uint16_t),
                                                          cudaMemcpyDeviceToHost, cs) == cudaSuccess;
                        if (!down) {
                            err = "prefill: the layer-major pass-1 record download failed";
                            return false;
                        }
                    }
                    // the shared expert and its scalar gate
                    auto shared_expert = [&]() -> bool {
                        if (!native_proj(m.gemm, wsg, m.mixed_h, m.sgate, T, v.name("ffn_gate_shexp.weight"), err)) return false;
                        if (loop_on) strata::kernels::loop_lora_add(m.mixed, (int) N, m.sgate, FF, pass, l, strata::kernels::LoopTarget::kShGate, (int) T, m.cs);
                        if (lora_on) strata::kernels::proj_lora_add(m.mixed, (int) N, m.sgate, FF, l, strata::kernels::LoopTarget::kShGate, (int) T, m.cs, strata::kernels::kProjLoraSlotMain);
                        if (!native_proj(m.gemm, wsu, m.mixed_h, m.sup, T, v.name("ffn_up_shexp.weight"), err)) return false;
                        if (loop_on) strata::kernels::loop_lora_add(m.mixed, (int) N, m.sup, FF, pass, l, strata::kernels::LoopTarget::kShUp, (int) T, m.cs);
                        if (lora_on) strata::kernels::proj_lora_add(m.mixed, (int) N, m.sup, FF, l, strata::kernels::LoopTarget::kShUp, (int) T, m.cs, strata::kernels::kProjLoraSlotMain);
                        swiglu_pair(m.sgate, m.sup, m.sh_h, T, m.cs, FF);
                        if (!native_proj(m.gemm, wsd, m.sh_h, m.shared, T, v.name("ffn_down_shexp.weight"), err)) return false;
                        if (loop_on) strata::kernels::loop_lora_add_f16(m.sh_h, FF, m.shared, (int) N, pass, l, strata::kernels::LoopTarget::kShDown, (int) T, m.cs);
                        if (lora_on) strata::kernels::proj_lora_add_f16(m.sh_h, FF, m.shared, (int) N, l, strata::kernels::LoopTarget::kShDown, (int) T, m.cs, strata::kernels::kProjLoraSlotMain);
                        if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
                        m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, N);
                        if (m.mixed_bf_lo) m.gemm.bf16(m.mixed_bf_lo, (const uint16_t*) wgi->data, m.sg, T, 1, N, 0, 1.0f);
                        return true;
                    };
                    // Only the router needs to finish before readback. Queue the shared expert afterwards
                    // so it can overlap CPU grouping and the routed-only path's initial expert uploads.
                    const bool defer_shared = !stream_all && stream_ahead_enabled();
                    ph(PT_SHARED);
                    if (!defer_shared && !shared_expert()) return false;
                    ph(PT_EXPERTS);
                    // #136: STRATA_PF_FUSED=1 - the Q2_0 pack's experts on the fused int8 kernels (moe_fused.hpp),
                    // grouped on the GPU: no host sync.  Only where every expert's place is known before the routing -
                    // the streamed walk, in which every non-resident expert of the layer comes through the ring in id
                    // order - and where the MMQ buffers exist: they hold the fused path's own (the per-token int8
                    // activations in Xq, the int8 H in H, the grouping tables in GU).  Chunks below stream_all_min()
                    // keep MMQ; without the variable nothing here runs.  A native pack's layer takes the native kernels
                    // (moe_fused_iq.hpp) where they cover its two formats, else MMQ (or the FP16 path: IQ1_M).
                    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
                    // latent-experts branch: a latent pack's layer - D (hidden -> one latent vector per group), the experts at the latent width, U (per route)
                    const bool latent = lay.latent;
                    const core::LatentShared& lsh = core::latent_shared_info();
                    const int LG = latent ? (int) lsh.groups : 0;
                    const int ELL = latent ? (int) lay.expert_embd : 0;
                    const int64_t Kin = latent ? (int64_t) ELL : (int64_t) N;   // the experts' input width
                    const int64_t Nout = Kin;                                  // and their output width (latent: U brings it to N)
                    const int32_t* lat_lab = latent ? lsh.labels_host + (size_t) l * (size_t) m.g->n_expert : nullptr;
                    int32_t lat_goff[core::kLatentMaxGroups + 1] = {};   // the latent layer's group blocks: rows [lat_goff[g], lat_goff[g + 1])
                    const bool use_mmq = mmq_plan(dm).any && mmq_plan(dm).layer[(size_t) l];
                    const int mmq_gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42;
                    const int mmq_dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
                    // --peer-device: MMQ only, whether or not the peer took the prompt path (set_peer can decline), as
                    // fused_ring() sized the ring and the buffers for it
                    const bool no_peer = !core::peer_portable();
                    const bool fused_only = mmq_plan(dm).any && mmq_plan(dm).fo[(size_t) l];
                    const bool fused_nat = (use_mmq || fused_only) && stream_all && no_peer && lay.native && fused::native_supported(mmq_gt, mmq_dt);
                    const bool fused_l = (use_mmq && stream_all && no_peer && !lay.native && fused::enabled()) || fused_nat;
                    // #583 / #954: the fused layout's GU/H/Xq hold the grouping tables and the int8 rows, sized for
                    // stream_all_min() - 1 tokens of MMQ's rows, so a layer that takes MMQ or the FP16 path at the FULL
                    // chunk would write T*K rows into a (stream_all_min() - 1)*K-row buffer: an illegal access, or a kernel
                    // that never returns (the first ck() to see it is `prefill mmq: iota`, one prompt later).  fused_layout()
                    // and fused_ring() keep the shrink and this decision in step; this is the backstop for anything that
                    // drifts: a clear error, never a hang.
                    // STRATA_DBG_FORCE_SLOW_LAYER=1 (a test of the backstop): layer 0 counts as one the fused path does not take
                    static const bool force_slow = [] { const char* e = std::getenv("STRATA_DBG_FORCE_SLOW_LAYER"); return e && e[0] == '1'; }();
                    if ((!fused_l || (force_slow && l == 0)) && m.fused_bufs && T >= stream_all_min()) {
                        err = "prefill: the fused layout's MoE buffers are too small for layer " + std::to_string(l) +
                              "'s expert path at a chunk of " + std::to_string(T) + " tokens";
                        return false;
                    }
                    size_t n_order = 0;                   // the routed experts (the debug report; unknown when fused)
                    bool peer_now = false;                // multi-GPU: the peer computed rows of this layer (MMQ path only)
                    // set_cpu_pool: this layer's CPU experts (rows [T * K - rows_cpu, T * K) of Dm), computed on a thread
                    // that reads on_cpu: declared first, so the future (which waits for the thread) goes first
                    std::vector<char> on_cpu;
                    std::vector<const uint8_t*> cpu_blob;   // the CPU experts' blobs, taken on this thread (the source is not thread-safe)
                    double cpu_ms = 0;                    // the thread's time (the measured share)
                    std::future<bool> cpu_fut;
                    int64_t rows_cpu = 0, n_cpu = 0, n_stream = 0;
                    int64_t nskip = 0, rtot = T * K;   // reused picks that take no row (a later loop pass), the computed rows
                    bool cpu_arm = true;                  // auto: this layer may share (false: the arm without)
                    int cpu_set = -1;                     // auto: the wall events' set, -1 when not measured
                    bool cpu_cold = false;                // auto: one-time costs in the window (no reading)
                    if (fused_l) {
                        if (static bool said = false; !said) {
                            said = true;
                            std::fprintf(stderr, "strata: prompt experts on the fused int8 kernels (STRATA_PF_FUSED=1, "
                                                 "#136)\n");
                        }
                        pt.mark(kPfGather, cs);
                        // the layer's input to int8 once per token; the rows of each expert from the router's ids
                        if (fused_nat) fused::quantize_act_native(m.mixed, T, N, m.Xq, m.cs);
                        else fused::quantize_act(m.mixed, T, N, m.Xq, m.cs);
                        fused::group(m.ids, T * K, (int) K, (int) m.g->n_expert, m.GU, m.slot_dev, m.src_dev, m.cs);
                        // launches over the experts in id order, each at most kMaxBatch experts of which at most a
                        // third of the ring streamed: the next batch's blobs arrive while one computes.  An expert
                        // the routing did not pick has no tiles; its ring slot is given back with its batch.
                        const size_t per = (size_t) std::max(1, m.ring / 3);
                        size_t k = seq_start[sidx];
                        const size_t kend = seq_start[sidx + 1];
                        for (int32_t e = 0; e < m.g->n_expert;) {
                            fused::Batch b;
                            b.e0 = e;
                            const size_t k0 = k;
                            for (; e < m.g->n_expert && e - b.e0 < fused::kMaxBatch; ++e) {
                                if (k < kend && seq[k].e == e) {
                                    if (k - k0 == per) break;
                                    b.blob[e - b.e0] = m.stage_dev[k % (size_t) m.ring];
                                    ++k;
                                } else {                  // not streamed: resident (the walk streams all others)
                                    b.blob[e - b.e0] = m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]);
                                    // counted whether routed or not (the routing stays on the GPU): at a streamed
                                    // chunk's size (>= 1024 tokens x 10 of 512) nearly every expert is routed
                                    ++stats_.experts_resident;
                                }
                            }
                            b.e1 = e;
                            ph(PT_WAIT);
                            if (k > k0) {
                                // one copy stream, in order: the batch's last blob covers the others
                                pt.mark(kPfWaitCopy, cs);
                                wait_issued(k - 1);
                                cudaStreamWaitEvent(m.cs, m.copied[(k - 1) % (size_t) m.ring], 0);
                            }
                            ph(PT_EXPERTS);
                            pt.mark(kPfGemmGU, cs);
                            if (fused_nat) {
                                const auto& f = lay.fmt[(size_t) l];
                                const fused::NativeGeom ng{f.gu_type, f.d_type, f.gu_row, f.d_row, f.up_off, f.down_off};
                                fused::experts_native(b, ng, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H,
                                                      m.Dm, m.cs);
                            } else {
                                fused::experts(b, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
                            }
                            for (size_t kk = k0; kk < k; ++kk) {
                                cudaEventRecord(m.used[kk % (size_t) m.ring], m.cs);
                                m.used_of[kk % (size_t) m.ring] = (int) (kk % (size_t) m.ring);
                            }
                            if (k > k0) {
                                consumed = k;
                                give_back(consumed);
                            }
                        }
                    } else {
                        // group the (token, k) pairs by expert on the host
                        pt.mark(kPfHostGroup, cs);
                        // (the sync below also orders this layer's writes of slot/src/bounds after the previous
                        // layer's kernels that read them)
                        const bool grp_mapped = m.grp_host != nullptr;
                        int32_t* ids_h = grp_mapped ? m.grp_host : m.ids_host.data();
                        int32_t* slot_h = grp_mapped ? m.grp_host + m.grp_tk : m.slot_host.data();
                        int32_t* src_h = grp_mapped ? m.grp_host + 2 * m.grp_tk : m.src_host.data();
                        if (grp_mapped) copy_i32(m.grp_dev, m.ids, T * K, m.cs);
                        else if (m.up_ring.d2h_sync(m.ids_host.data(), m.ids, (size_t) T * K * 4, m.cs) != cudaSuccess) {
                            err = "prefill: the routed ids' download failed";   // #1996
                            return false;
                        }
                        // router lookahead (STRATA_PREFILL_LOOKAHEAD_TOK tokens; 512 a layer for a buffered prompt, 0 for an O_DIRECT one -
                        // every prompt by default - see la_tok above; 0 = off): an evenly spaced sample of this layer's
                        // router input comes to the host behind the ids, on the same stream, and goes to the lookahead after the sync below
                        int64_t la_n = 0;
                        if (lookahead_ != nullptr && la_tok > 0 && !stream_all && l + 1 < g.n_layers) {
                            la_n = std::min<int64_t>(T, la_tok);
                            const int64_t la_stride = std::max<int64_t>(1, T / la_n);
                            la_bf_.resize((size_t) (la_n * N));
                            cudaMemcpy2DAsync(la_bf_.data(), (size_t) N * 2, m.mixed_bf, (size_t) (la_stride * N) * 2, (size_t) N * 2, (size_t) la_n,
                                              cudaMemcpyDeviceToHost, m.cs);
                        }
                        bool cpu_maybe = pool_hold.held && !stream_all && m.src != nullptr && !m.cpu_dead &&
                                         lay.native && !m.pp && !lay.fmt.empty();
                        // The share's two pinned buffers are small (~50 MB) but are had mid-request, when the host may have
                        // nothing left (0.1.41 report: tight RAM, chats failing).  A buffer that cannot be had ends the share
                        // for this engine - the GPU takes every expert, as with STRATA_PREFILL_CPU_SHARE=0 - instead of
                        // failing the request.
                        auto cpu_share_off = [&](const char* what) {
                            m.cpu_dead = true;
                            cpu_maybe = false;
                            std::fprintf(stderr, "prefill: the CPU share is off for this run: the host could not give %s "
                                                 "(RAM is short); the GPU streams every expert\n", what);
                        };
                        // auto shares only while the layers that share cost less per non-resident expert than their
                        // neighbours that do not.  #1282 (RX 7900 GRE + 5700X3D): every share lost, auto's 0.47 by
                        // 4.5%, the host's issue time per streamed expert rising 107 -> 200 us with the CPU busy -
                        // a cost g / (c + g) cannot see, as both sides are measured with the share on.  The first
                        // eligible layers alternate, without first, until CPU_MIN_RATIOS ratios are in; then the
                        // cheaper arm, and every CPU_PROBE-th layer the other one (a prime: the probes move across
                        // the layers from one chunk to the next), so both stay measured.
                        if (cpu_maybe && cpu_share_env() < 0.0) {
                            constexpr int64_t CPU_PROBE = 29;
                            constexpr int CPU_MIN_RATIOS = 3;
                            const int64_t i = m.cpu_layers++;
                            cpu_arm = m.cpu_nratio < CPU_MIN_RATIOS ? (i & 1) != 0 : (i % CPU_PROBE == 0) != m.cpu_gate;
                            if (m.cpu_first_l < 0) m.cpu_first_l = l;
                            cpu_cold = l == m.cpu_first_l;
                            if (m.cpu_wall[0] == nullptr)
                                for (cudaEvent_t& e : m.cpu_wall) cudaEventCreate(&e);
                            cpu_set = (int) (i & 1);
                            cudaEventRecord(m.cpu_wall[2 * cpu_set], m.cs);
                        }
                        if (cpu_maybe && cpu_arm) {
                            const size_t want = (size_t) T * N;
                            if (m.cpu_x_n < want) {
                                cpu_cold = true;
                                if (m.cpu_x) cudaFreeHost(m.cpu_x);
                                m.cpu_x = nullptr;
                                m.cpu_x_n = 0;
                                if (cudaHostAlloc((void**) &m.cpu_x, want * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                                    (void) cudaGetLastError();
                                    m.cpu_x = nullptr;
                                    cpu_share_off("the activation buffer");
                                } else {
                                    m.cpu_x_n = want;
                                }
                            }
                            if (cpu_maybe) cudaMemcpyAsync(m.cpu_x, m.mixed, want * sizeof(float), cudaMemcpyDeviceToHost, m.cs);
                        }
                        // #579: a stall here is the GPU (this layer's attention and router, or the previous layer's
                        // work), not the host: the watchdog's report says so (only its text changes)
                        core::progress_at("reading the prompt (batched): waiting for the GPU (attention, router) at layer",
                                          l, p0);
                        cudaStreamSynchronize(m.cs);
                        core::progress_at("reading the prompt (batched): layer", l, p0);
                        if (sa_now) {   // the stream is idle now: the router's own picks, before the stand-ins, to the host
                            cudaMemcpy(sa.pre_h.data(), sa.pre, (size_t) T * K * sizeof(int32_t), cudaMemcpyDeviceToHost);
                        }
                        if (la_n > 0 && !sa_only) {   // the sample is on the host: predict the next layers' experts and warm their pages now (not with STANDIN_ONLY: the warm reads files)
                            la_x_.resize(la_bf_.size());
                            for (size_t i = 0; i < la_bf_.size(); ++i) {
                                const uint32_t bits = (uint32_t) la_bf_[i] << 16;
                                std::memcpy(&la_x_[i], &bits, sizeof(float));
                            }
                            if (l == LB) lookahead_->clear_predictions();   // (measurement) this chunk's predictions only
                            lookahead_->submit(l, la_x_.data(), la_n, m.host_res);
                        }
                        if (cpu_maybe) {   // the rows buffer, once, at its largest (an expert takes at most MAXT tokens' rows)
                            const size_t cap = (size_t) std::min<int64_t>(T * K, (int64_t) strata::kernels::cpu::MAXT * m.g->n_expert) * N;
                            if (m.cpu_rows_n < cap) {
                                if (m.cpu_rows) cudaFreeHost(m.cpu_rows);
                                m.cpu_rows = nullptr;
                                m.cpu_rows_n = 0;
                                if (cudaHostAlloc((void**) &m.cpu_rows, cap * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                                    (void) cudaGetLastError();
                                    m.cpu_rows = nullptr;
                                    cpu_share_off("the rows buffer");
                                } else {
                                    m.cpu_rows_n = cap;
                                }
                            }
                        }
                        if (m.cpu_pend) {   // the measured share: the last CPU-sharing layer's GPU time is final now
                            m.cpu_pend = false;
                            float g_ms = 0;
                            if (cudaEventElapsedTime(&g_ms, m.cpu_ev[0], m.cpu_ev[1]) == cudaSuccess) {
                                constexpr double a = 0.25;
                                const double c = m.pend_cpu_ms / (double) m.pend_n_cpu, g = g_ms / (double) m.pend_n_gpu;
                                m.cpu_c_ms = m.cpu_c_ms > 0 ? m.cpu_c_ms + a * (c - m.cpu_c_ms) : c;
                                m.cpu_g_ms = m.cpu_g_ms > 0 ? m.cpu_g_ms + a * (g - m.cpu_g_ms) : g;
                                m.cpu_share_now = std::clamp(m.cpu_g_ms / (m.cpu_c_ms + m.cpu_g_ms), 0.05, 0.9);
                            }
                        }
                        if (m.pend_wall) {   // the last eligible layer's wall, and its ratio to the one before it
                            float w_ms = 0;
                            if (cudaEventElapsedTime(&w_ms, m.cpu_wall[2 * m.pend_set], m.cpu_wall[2 * m.pend_set + 1]) == cudaSuccess) {
                                const double w = w_ms / (double) m.pend_wall_n;
                                if (m.last_arm != 0 && m.last_arm != m.pend_wall && m.pend_l > m.last_l) {   // same chunk
                                    std::rotate(m.cpu_ratio, m.cpu_ratio + 1, m.cpu_ratio + Impl::CPU_RATIOS);
                                    m.cpu_ratio[Impl::CPU_RATIOS - 1] = m.pend_wall == 2 ? w / m.last_w : m.last_w / w;
                                    m.cpu_nratio = std::min(m.cpu_nratio + 1, Impl::CPU_RATIOS);
                                    double v[Impl::CPU_RATIOS];
                                    std::copy(m.cpu_ratio + Impl::CPU_RATIOS - m.cpu_nratio, m.cpu_ratio + Impl::CPU_RATIOS, v);
                                    std::nth_element(v, v + m.cpu_nratio / 2, v + m.cpu_nratio);   // even: the upper one
                                    m.cpu_gate = v[m.cpu_nratio / 2] < 1.0;
                                }
                                // debug: STRATA_DBG_CPU_GATE=1 prints each reading and what the next layers do
                                if (static const bool dbg = std::getenv("STRATA_DBG_CPU_GATE") != nullptr; dbg)
                                    std::fprintf(stderr, "cpu gate: layer %d %s, %lld non-resident, %.2f ms (%.4f a expert) -> %s\n",
                                                 m.pend_l, m.pend_wall == 2 ? "shared" : "not shared", (long long) m.pend_wall_n,
                                                 w_ms, w, m.cpu_gate ? "share" : "do not share");
                                m.last_arm = m.pend_wall;
                                m.last_l = m.pend_l;
                                m.last_w = w;
                            }
                            m.pend_wall = 0;
                        }
                        pt.fold();
                        if (pe.on) {   // the peer's marks so far are done: the primary waited for its last rows
                            int pd = 0; cudaGetDevice(&pd); cudaSetDevice(pe.dev); cudaStreamSynchronize(m.pp->s); pe.fold(); cudaSetDevice(pd);
                        }
                        if (defer_shared) {
                            pt.mark(kPfRouter, cs);   // keep the existing router+shared timing attribution
                            ph(PT_SHARED);
                            if (!shared_expert()) return false;
                            ph(PT_EXPERTS);
                            pt.mark(kPfHostGroup, cs);
                        }
                        std::fill(m.cnt.begin(), m.cnt.end(), 0);
                        // --loop-adapter, a later pass of a type that keeps the pass-1 outputs (4/6/7): the decode rule - a reused pick computes
                        // nothing (its pass-1 output is written over its combine row below) - so its entry takes no GEMM row and its expert
                        // no read for it.  The skipped entries' rows go last, after every computed row (rtot = the computed rows' end);
                        // STRATA_PREFILL_REUSE_SKIP=0 computes them as before (the A/B).
                        static const bool reuse_skip_on = [] { const char* v = std::getenv("STRATA_PREFILL_REUSE_SKIP"); return v == nullptr || v[0] != '0'; }();
                        std::vector<int32_t> ru_h;
                        if (reuse_skip_on && lp_later && lp_ru != nullptr && !latent) {
                            ru_h.resize((size_t) (T * K));
                            cudaMemcpy(ru_h.data(), lp_ru, (size_t) (T * K) * sizeof(int32_t), cudaMemcpyDeviceToHost);
                        }
                        for (int64_t i = 0; i < T * K; ++i) {
                            const int32_t e = ids_h[(size_t) i];
                            if (e < 0 || e >= m.g->n_expert) { err = "prefill: routed id out of range"; return false; }
                            if (!ru_h.empty() && ru_h[(size_t) i] >= 0) { ++nskip; continue; }
                            ++m.cnt[(size_t) e];
                        }
                        rtot = T * K - nskip;
                        // STRATA_PREFILL_STANDIN: the picks replaced and the reads avoided, against the router's own picks (sa.pre_h).
                        // The dispatch (m.cnt) reads the stand-ins; the wanted counts below read the router's picks, as decode's
                        // `want` counts them before its swap (else the residency would follow the stand-ins and never see what the
                        // model asked for).  With the switch off want_h is ids_h and nothing changes.
                        const int32_t* want_h = sa_now ? sa.pre_h.data() : ids_h;
                        if (sa_now) sa.tally(T * K, ids_h, sa.pre_h.data(), m.host_res + (size_t) l * (size_t) m.g->n_expert);
                        // STRATA_PROMPT_TAIL: the last chunk's routing, on the host already (the router's picks: see want_h).
                        // Ranks are weight-sorted (router_top10's stable top-k), so ranks 0-1 count twice.  Host work only.
                        if (!tail_counts_.empty() && c0 + T >= n) {
                            float* tc = tail_counts_.data() + (size_t) l * (size_t) m.g->n_expert;
                            for (int64_t i = 0; i < T * K; ++i) tc[want_h[(size_t) i]] += (i % K) < 2 ? 2.0f : 1.0f;
                            tail_tokens_ = T;
                        }
                        // STRATA_CONV_FILL / STRATA_CONV_PRELOAD: every chunk's routing, ranks 0-2, for the conversation (the serve loop reads it at decode)
                        if (conv_counts_on()) {
                            if (conv_counts_.empty()) conv_counts_.assign((size_t) m.g->n_layers * (size_t) m.g->n_expert, 0.0f);
                            float* cc = conv_counts_.data() + (size_t) l * (size_t) m.g->n_expert;
                            for (int64_t i = 0; i < T * K; ++i) if ((i % K) < 3) cc[want_h[(size_t) i]] += 1.0f;
                            if (l == LB) conv_tokens_ += T;   // once per chunk: the chunk's first layer of this part
                        }
                        // STRATA_PREFILL_LOOKAHEAD_STATS=1 (measurement): of the experts this layer routed to that were not on the GPU, how many
                        // the prediction made one layer back (+1) and two layers back (+2) held, over the layers that got one
                        if (static const bool la_stats = std::getenv("STRATA_PREFILL_LOOKAHEAD_STATS") != nullptr;
                            la_stats && lookahead_ != nullptr && la_tok > 0) {
                            const bool p0 = lookahead_->has_prediction(0, l), p1 = lookahead_->has_prediction(1, l);
                            int64_t nr = 0, a0 = 0, a1 = 0, an = 0;
                            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                                if (m.cnt[(size_t) e] == 0 || (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0)) continue;
                                ++nr;
                                const bool x0 = lookahead_->predicted_at(0, l, e), x1 = lookahead_->predicted_at(1, l, e);
                                a0 += x0; a1 += x1; an += x0 || x1;
                            }
                            la_s_[0] += 1;
                            if (p0) { la_s_[1] += 1; la_s_[2] += nr; la_s_[3] += a0; }
                            if (p1) { la_s_[4] += 1; la_s_[5] += nr; la_s_[6] += a1; }
                            if (p0 || p1) { la_s_[7] += 1; la_s_[8] += nr; la_s_[9] += an; }
                            if (l + 1 == LE) {
                                auto pct = [](int64_t h, int64_t n) { return n > 0 ? 100.0 * (double) h / (double) n : 0.0; };
                                std::fprintf(stderr, "strata prefill lookahead: %lld layers; +1 predicted %lld layers, %.1f%% of the routed non-resident experts "
                                             "were in it; +2 %lld layers, %.1f%%; either %lld layers, %.1f%%\n",
                                             (long long) la_s_[0], (long long) la_s_[1], pct(la_s_[3], la_s_[2]), (long long) la_s_[4],
                                             pct(la_s_[6], la_s_[5]), (long long) la_s_[7], pct(la_s_[9], la_s_[8]));
                                for (int64_t& v : la_s_) v = 0;
                            }
                        }
                        if (cpu_maybe) {
                            std::vector<std::pair<int32_t, int32_t>> cand;   // (tokens, expert)
                            int64_t nstream = 0;
                            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                                const int32_t c = m.cnt[(size_t) e];
                                if (c == 0 || (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0))
                                    continue;
                                ++nstream;
                                // a blob the CPU reads from RAM: page-locked, or any other that is not assembled into a
                                // short-lived buffer (the arena's unpinned part, the mapped experts.bin's pages)
                                if (c <= strata::kernels::cpu::MAXT && (m.src->pinned(l, e) || !m.src->transient(l, e)))
                                    cand.emplace_back(c, e);
                            }
                            std::sort(cand.begin(), cand.end());
                            const double share = cpu_share_env() >= 0.0 ? cpu_share_env() : cpu_arm ? m.cpu_share_now : 0.0;
                            const size_t take = std::min(cand.size(), (size_t) std::llround(share * (double) nstream));
                            n_stream = nstream;
                            // The CPU thread touches no ExpertSource (its blob() counts reads without a lock, and its
                            // calls race with this thread's own blob_stable()/pinned() ones): the pointers are taken
                            // here, and an expert without a stable blob stays on the GPU.
                            for (size_t i = 0; i < cand.size() && n_cpu < (int64_t) take; ++i) {
                                const int32_t e = cand[i].second;
                                const uint8_t* b = m.src->blob_stable(l, e);
                                if (b == nullptr) continue;
                                if (on_cpu.empty()) {
                                    on_cpu.assign((size_t) m.g->n_expert, 0);
                                    cpu_blob.assign((size_t) m.g->n_expert, nullptr);
                                }
                                on_cpu[(size_t) e] = 1;
                                cpu_blob[(size_t) e] = b;
                                rows_cpu += cand[i].first;
                                ++n_cpu;
                            }
                        }
                        // multi-GPU: the rows of the experts the peer computes go last, as one block [rows_local, T*K)
                        const bool pre_mmq = mmq_plan(dm).any && mmq_plan(dm).layer[(size_t) l];
                        std::vector<char> on_peer;
                        int64_t rows_local = rtot, rows_peer = 0;
                        if (m.pp && pre_mmq) {
                            on_peer.assign((size_t) m.g->n_expert, 0);
                            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                                const int32_t c = m.cnt[(size_t) e];
                                if (c > 0 && !m.pp->ps_flag.empty() && m.pp->ps_flag[(size_t) l * m.g->n_expert + e]) {   // peer-streamed
                                    on_peer[(size_t) e] = 2;
                                    rows_peer += c;
                                    continue;
                                }
                                if (c == 0 || (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) ||
                                    !m.pp->peer || !m.pp->peer->has(l, e))
                                    continue;
                                if (rows_peer + c > m.pp->cap_rows) { ++m.pp->over_cap; continue; }
                                on_peer[(size_t) e] = 1;
                                rows_peer += c;
                            }
                            rows_local = rtot - rows_peer;
                        }
                        {
                            int32_t r = 0;
                            for (int32_t e = 0; e < m.g->n_expert; ++e)
                                if ((on_peer.empty() || !on_peer[(size_t) e]) && (on_cpu.empty() || !on_cpu[(size_t) e])) {
                                    m.off[(size_t) e] = r;
                                    r += m.cnt[(size_t) e];
                                }
                            // the peer's rows in order_peer's order (peer-held, then peer-streamed): its groups need them contiguous
                            for (int kind = 1; kind <= 2 && !on_peer.empty(); ++kind)
                                for (int32_t e = 0; e < m.g->n_expert; ++e)
                                    if (on_peer[(size_t) e] == kind) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
                            for (int32_t e = 0; e < m.g->n_expert && !on_cpu.empty(); ++e)   // the CPU's block, last
                                if (on_cpu[(size_t) e]) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
                            m.off[(size_t) m.g->n_expert] = r;
                            rows_local -= rows_cpu;
                        }
                        std::vector<int32_t> fill(m.off.begin(), m.off.end() - 1);
                        int64_t skip_at = rtot;
                        for (int64_t i = 0; i < T * K; ++i) {
                            const int32_t e = ids_h[(size_t) i];
                            if (!ru_h.empty() && ru_h[(size_t) i] >= 0) {   // reused: a row of its own after the computed ones, filled at the combine
                                slot_h[(size_t) i] = (int32_t) skip_at;
                                src_h[(size_t) skip_at++] = (int32_t) (i / K);
                                continue;
                            }
                            const int32_t p = fill[(size_t) e]++;
                            slot_h[(size_t) i] = p;
                            src_h[(size_t) p] = latent ? (int32_t) ((i / K) * LG + lat_lab[e]) : (int32_t) (i / K);   // latent: the xl row token*G + group
                        }
                        // the experts, in id order: resident ones from VRAM, the others through the staging ring
                        std::vector<int32_t> order, order_peer;
                        for (int32_t e = 0; e < m.g->n_expert; ++e)
                            if (m.cnt[(size_t) e] > 0 && (on_peer.empty() || on_peer[(size_t) e] != 2) &&
                                (on_cpu.empty() || !on_cpu[(size_t) e]))
                                (!on_peer.empty() && on_peer[(size_t) e] ? order_peer : order).push_back(e);
                        for (int32_t e = 0; e < m.g->n_expert && !on_peer.empty(); ++e)   // the peer-streamed ones last:
                            if (on_peer[(size_t) e] == 2) order_peer.push_back(e);        // their copies get the most time
                        // Aurora (STRATA_MMQ_RESIDENT_SORT_NE=1, opt-in): a layer whose experts are ALL resident and
                        // run through MMQ groups takes them in row-count order, so each 16-expert group's max_rows
                        // (its padded tile rows) is close to its experts' own; slot/src/off are rebuilt coherently
                        // before the upload, the routed ids, weights and the within-expert row order stay as they are.
                        // STRATA_MMQ_GROUP_SORT=1 (opt-in, exact): the same order for the full groups only, where each
                        // tile is one block's whole K (MmqPlan::group_sort); the partial group keeps its ID order and bits.
                        // STRATA_MMQ_RESIDENT_SORT_NE=1 takes precedence (it sorts the partial group too).
                        const bool sort_all = detail::mmq_resident_sort_requested();
                        const bool sort_full = !sort_all && use_mmq && mmq_plan(dm).group_sort[(size_t) l] &&
                                               order.size() >= (size_t) MMQ_GROUP;
                        if (detail::mmq_resident_sort_eligible((sort_all || sort_full) && on_peer.empty() && nskip == 0, use_mmq, lay.native,
                                m.cache != nullptr, m.host_res ? m.host_res + (size_t) l * m.g->n_expert : nullptr,
                                m.g->n_expert, stream_all, !stream_all || seq_start[sidx] == seq_start[sidx + 1]))
                            detail::mmq_resident_sort_rows(ids_h, T * K, (int32_t) K, m.cnt, m.off, order, slot_h, src_h,
                                                           detail::mmq_resident_sort_span(order.size(), MMQ_GROUP, sort_full));
                        if (grp_mapped) {
                            copy_i32(m.slot_dev, m.grp_dev + m.grp_tk, T * K, m.cs);
                            copy_i32(m.src_dev, m.grp_dev + 2 * m.grp_tk, T * K, m.cs);
                        } else {
                            if (m.up_ring.h2d(m.slot_dev, m.slot_host.data(), (size_t) T * K * 4, m.cs) != cudaSuccess ||   // #1996
                                m.up_ring.h2d(m.src_dev, m.src_host.data(), (size_t) T * K * 4, m.cs) != cudaSuccess) {
                                err = "prefill: the routing tables' upload failed";
                                return false;
                            }
                        }
                        // Diagnostics: STRATA_DUMP_MOE_INPUT=path, STRATA_DUMP_MOE_LAYER=l - the first chunk's MoE input
                        // of layer l ({T, N, K} int64, T x N floats, T x K expert ids) for testing products on real rows
                        static const char* dump_moe = std::getenv("STRATA_DUMP_MOE_INPUT");
                        static bool dumped_moe = false;
                        if (dump_moe && !dumped_moe && l == std::atoi(std::getenv("STRATA_DUMP_MOE_LAYER") ? std::getenv("STRATA_DUMP_MOE_LAYER") : "0")) {
                            dumped_moe = true;
                            std::vector<float> x((size_t) (T * N));
                            cudaMemcpyAsync(x.data(), m.mixed, x.size() * sizeof(float), cudaMemcpyDeviceToHost, m.cs);
                            cudaStreamSynchronize(m.cs);
                            if (std::FILE* f = std::fopen(dump_moe, "wb")) {
                                const int64_t hdr[3] = {(int64_t) T, (int64_t) N, (int64_t) K};
                                std::fwrite(hdr, sizeof hdr, 1, f);
                                std::fwrite(x.data(), sizeof(float), x.size(), f);
                                std::fwrite(ids_h, sizeof(int32_t), (size_t) (T * K), f);
                                std::fclose(f);
                            }
                        }
                        n_order = order.size();
                        // set_cpu_pool: the CPU's experts on a thread while this one streams and runs the GPU's; their
                        // unweighted rows land in Dm's row order, so the combine weights them as any other row
                        if (rows_cpu > 0) {
                            const size_t want = (size_t) rows_cpu * N;
                            if (m.cpu_rows_n < want) {
                                cpu_cold = true;
                                if (m.cpu_rows) cudaFreeHost(m.cpu_rows);
                                m.cpu_rows = nullptr;
                                m.cpu_rows_n = 0;
                                const size_t cap_rows = (size_t) rows_cpu * 2;   // headroom: few reallocations
                                if (cudaHostAlloc((void**) &m.cpu_rows, cap_rows * N * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                                    err = "prefill: cannot allocate the CPU experts' rows";
                                    return false;
                                }
                                m.cpu_rows_n = cap_rows * N;
                            }
                            // this fork (NVFP4): row_sd 1 for the CPU's rows, which carry s_down already - sized on its
                            // own, as the rows buffer is now taken once at its largest above (0.1.42)
                            if (m.cpu_ones_n < (size_t) rows_cpu) {
                                if (m.cpu_ones) cudaFreeHost(m.cpu_ones);
                                m.cpu_ones = nullptr;
                                m.cpu_ones_n = 0;
                                const size_t n1 = std::max<size_t>((size_t) rows_cpu * 2, m.cpu_rows_n / N);
                                if (cudaHostAlloc((void**) &m.cpu_ones, n1 * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                                    err = "prefill: cannot allocate the CPU experts' row scales";
                                    return false;
                                }
                                std::fill(m.cpu_ones, m.cpu_ones + n1, 1.0f);
                                m.cpu_ones_n = n1;
                            }
                            const int64_t r0c = rtot - rows_cpu;
                            const strata::kernels::cpu::NativeFmt& cf = lay.fmt[(size_t) l];
                            if (cpu_share_env() < 0.0) {
                                if (m.cpu_ev[0] == nullptr) { cudaEventCreate(&m.cpu_ev[0]); cudaEventCreate(&m.cpu_ev[1]); }
                                cudaEventRecord(m.cpu_ev[0], m.cs);
                            }
                            cpu_fut = std::async(std::launch::async, strata::core::in_engine(strata::core::t_engine, [&m, &on_cpu, &cpu_blob, &cf, &cpu_ms, src_h, l, T, r0c, N, this]() -> bool {
                                const auto t0 = std::chrono::steady_clock::now();
                                constexpr size_t AB = strata::kernels::cpu::kNativeActBytes;
                                // a Q2_0 layer (gate/up on the pool's Q2_0 kernels): ActQ activations, as decode's
                                const bool q2 = strata::kernels::cpu::q2_native_kernels(cf.gu_type);
                                if (q2 && m.cpu_actq.size() < (size_t) T) m.cpu_actq.resize((size_t) T);
                                if (!q2 && m.cpu_nact.size() < (size_t) T * AB) m.cpu_nact.resize((size_t) T * AB);
                                std::vector<char> need((size_t) T, 0);
                                for (int32_t e = 0; e < m.g->n_expert; ++e)   // the tokens the CPU's experts read
                                    if (on_cpu[(size_t) e])
                                        for (int32_t r = 0; r < m.cnt[(size_t) e]; ++r)
                                            need[(size_t) src_h[(size_t) m.off[(size_t) e] + (size_t) r]] = 1;
                                for (int64_t t = 0; t < T; ++t)
                                    if (need[(size_t) t] && q2)
                                        strata::kernels::cpu::act_quant_any(m.cpu_x + (size_t) t * N, (int) N, m.cpu_actq[(size_t) t]);
                                    else if (need[(size_t) t])
                                        strata::kernels::cpu::native_quant_act(cf, m.cpu_x + (size_t) t * N,
                                                                               m.cpu_nact.data() + (size_t) t * AB);
                                m.cpu_jobs.clear();
                                for (int32_t e = 0; e < m.g->n_expert; ++e) {
                                    if (!on_cpu[(size_t) e]) continue;
                                    strata::kernels::cpu::ExpertJobMulti j;
                                    j.blob = cpu_blob[(size_t) e];
                                    j.nt = m.cnt[(size_t) e];
                                    for (int r = 0; r < j.nt; ++r) {
                                        const int64_t p = (int64_t) m.off[(size_t) e] + r;
                                        if (q2) j.act[r] = &m.cpu_actq[(size_t) src_h[(size_t) p]];
                                        else j.nact[r] = m.cpu_nact.data() + (size_t) src_h[(size_t) p] * AB;
                                        j.out[r] = m.cpu_rows + (size_t) (p - r0c) * N;
                                    }
                                    m.cpu_jobs.push_back(j);
                                }
                                cpu_pool_->run_split_multi_native(cf, m.cpu_jobs.data(), (int) m.cpu_jobs.size());
                                cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                                return true;
                            }));
                        }
                        const size_t mmq_gub = use_mmq ? mmq::matrix_bytes(mmq_gt, 2 * FF, Kin) : 0;
                        const size_t mmq_db = use_mmq ? mmq::matrix_bytes(mmq_dt, Nout, FF) : 0;
                        pt.mark(kPfGather, cs);
                        if (latent) {
                            // D: every token's hidden vector to one latent vector per group (one GEMM over the chunk), float rows [token * G + group];
                            // the experts' input rows are taken from them through src_dev (built as token * G + group)
                            strata::kernels::latent_dequant_f16((const uint8_t*) core::latent_shared_d() + (size_t) l * lsh.d_layer_bytes,
                                                                (int64_t) LG * ELL, (int) N, lsh.fmt, m.lat_dqd, m.cs);
                            m.gemm.f16(m.mixed_h, m.lat_dqd, m.lat_xl32, T, (int64_t) LG * ELL, N);
                        }
                        if (use_mmq) {
                            // step 2b: the layer's activations as q8_1 rows in expert order, straight from `mixed`:
                            // each token quantized once and written to its K rows (slot_dev, the inverse of src_dev).
                            // NVFP4 w4a4 activations carry a per-row scale (Xscale): that mode keeps the gather.
                            if (latent || mmq::fp4_activations(mmq_gt))   // a latent layer: the rows are (token, group) vectors: the gather form
                                mmq::quantize(latent ? m.lat_xl32 : m.mixed, m.src_dev, m.Xq, mmq_gt, Kin, Kin, T * K, m.cs,
                                              mmq::fp4_activations(mmq_gt) ? m.Xscale : nullptr);
                            else
                                mmq::quantize_scatter(m.mixed, m.slot_dev, m.src_dev, m.Xq, mmq_gt, N, N, T, (int) K, m.cs);
                            // each group's rows: absolute bounds (gate/up reads the layer's rows), relative ones (down
                            // reads the group's own quantized H)
                            const size_t n = order.size(), ng = (n + MMQ_GROUP - 1) / MMQ_GROUP;
                            m.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
                            for (size_t j = 0; j < n; ++j) m.bounds_host[j] = m.off[(size_t) order[j]];
                            m.bounds_host[n] = (int32_t) rows_local;
                            for (size_t g = 0; g < ng; ++g)
                                for (size_t i = 0; i <= MMQ_GROUP; ++i)
                                    m.bounds_host[n + 1 + g * (MMQ_GROUP + 1) + i] =
                                        m.bounds_host[std::min(n, g * MMQ_GROUP + i)] - m.bounds_host[g * MMQ_GROUP];
                            if (grp_mapped) {
                                int32_t* bh = m.grp_host + 3 * m.grp_tk;
                                std::memcpy(bh, m.bounds_host.data(), m.bounds_host.size() * 4);
                                copy_i32(m.bounds_dev, m.grp_dev + 3 * m.grp_tk, (int64_t) m.bounds_host.size(), m.cs);
                            } else {
                                if (m.up_ring.h2d(m.bounds_dev, m.bounds_host.data(), m.bounds_host.size() * 4, m.cs) != cudaSuccess) {   // #1996
                                    err = "prefill: the group bounds' upload failed";
                                    return false;
                                }
                            }
                        } else if (latent) {
                            // (D was computed above) the f16 rows [token*G + group], gathered by the routing (src_dev was built as token*G + group)
                            to_f16(m.lat_xl32, m.lat_xl16, T * LG * ELL, m.cs);
                            gather_rows16(m.lat_xl16, m.src_dev, m.Xs, T * K, ELL, m.cs);
                        } else {
                            gather_rows16(m.mixed_h, m.src_dev, m.Xs, T * K, N, m.cs);
                        }
                        // multi-GPU: the peer's share, enqueued before the primary's own experts so both cards work at once
                        peer_now = use_mmq && !order_peer.empty();
                        if (peer_now) {
                            PeerPrefill& P = *m.pp;
                            // the host route's copies beside the compute stream: the primary's own experts start at once
                            // (mixed_h and w are rewritten only after this layer's combine, which waits for the peer)
                            cudaStream_t xs = m.cs;
                            if (P.x_stream != nullptr) {
                                cudaEventRecord(P.ev_x, m.cs);
                                cudaStreamWaitEvent(P.x_stream, P.ev_x, 0);
                                xs = P.x_stream;
                            }
                            if (!P.p2p && P.f16) cudaMemcpyAsync(P.host_x16, m.mixed_h, (size_t) T * N * 2, cudaMemcpyDeviceToHost, xs);
                            else if (!P.p2p) cudaMemcpyAsync(P.host_x, m.mixed, (size_t) T * N * 4, cudaMemcpyDeviceToHost, xs);
                            if (P.sums) {   // the routing weights, and each peer row's routed pair (t * K + k)
                                cudaMemcpyAsync(P.host_w, m.w, (size_t) T * K * 4, cudaMemcpyDeviceToHost, xs);
                                for (int64_t i = 0; i < T * K; ++i)
                                    if (const int32_t r = slot_h[(size_t) i]; r >= rows_local) P.host_pair[r - rows_local] = (int32_t) i;
                            }
                            cudaEventRecord(P.ev_in, xs);
                            int prevd = 0;
                            cudaGetDevice(&prevd);
                            cudaSetDevice(P.dev);
                            const cudaStream_t ps = P.s;
                            cudaStreamWaitEvent(ps, P.ev_in, 0);
                            if (P.out_pending) { cudaStreamWaitEvent(ps, P.ev_done, 0); P.out_pending = false; }
                            pe.mark(kPeMoeIn, ps);
                            if (P.p2p) cudaMemcpyPeerAsync(P.mixed, P.dev, m.mixed, prevd, (size_t) T * N * 4, ps);
                            else if (P.f16) f16_to_f32_wide(P.mixed, P.host_x16, T * N, ps);
                            else copy_f32_wide(P.mixed, P.host_x, T * N, ps);
                            P.back_at = rows_local;
                            P.back_rows = rows_peer;
                            if (P.p2p) {
                                // multi-GPU: the mapped table when on; src_host (a pageable vector) goes up from a pinned slot (#1996)
                                if ((grp_mapped ? cudaMemcpyAsync(P.src, src_h + rows_local, (size_t) rows_peer * 4,
                                                                  cudaMemcpyHostToDevice, ps)
                                                : P.up_ring.h2d(P.src, src_h + rows_local, (size_t) rows_peer * 4, ps)) !=
                                    cudaSuccess) {
                                    cudaSetDevice(prevd);
                                    err = "prefill: the peer's routing table upload failed";
                                    return false;
                                }
                            } else {
                                std::memcpy(P.host_src, src_h + rows_local, (size_t) rows_peer * 4);
                                copy_i32(P.src, P.host_src, rows_peer, ps);
                            }
                            const size_t n = order_peer.size();
                            if (P.sums) {
                                copy_f32_wide(P.wk, P.host_w, T * K, ps);
                                copy_i32(P.pair, P.host_pair, rows_peer, ps);
                                cudaMemsetAsync(P.sum, 0, (size_t) T * N * 4, ps);
                            }
                            if (P.compact) {
                                // groups of up to MMQ_GROUP experts and at most G rows, each computed from its own rows
                                P.groups.clear();
                                {
                                    size_t g0 = 0;
                                    int64_t gr = 0;
                                    for (size_t j = 0; j < n; ++j) {
                                        const int64_t c = m.cnt[(size_t) order_peer[j]];
                                        if (j > g0 && (j - g0 == (size_t) MMQ_GROUP || gr + c > P.G)) { P.groups.push_back({g0, j}); g0 = j; gr = 0; }
                                        gr += c;
                                    }
                                    if (n > g0) P.groups.push_back({g0, n});
                                }
                                const size_t ng = P.groups.size();
                                P.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
                                for (size_t j = 0; j < n; ++j) P.bounds_host[j] = m.off[(size_t) order_peer[j]] - (int32_t) rows_local;
                                P.bounds_host[n] = (int32_t) rows_peer;
                                for (size_t g2 = 0; g2 < ng; ++g2)
                                    for (size_t i = 0; i <= MMQ_GROUP; ++i)
                                        P.bounds_host[n + 1 + g2 * (MMQ_GROUP + 1) + i] =
                                            P.bounds_host[std::min(P.groups[g2].second, P.groups[g2].first + i)] -
                                            P.bounds_host[P.groups[g2].first];
                                if (P.p2p || P.bounds_host.size() > PeerPrefill::kHostBounds) {
                                    if (P.up_ring.h2d(P.bounds, P.bounds_host.data(), P.bounds_host.size() * 4, ps) != cudaSuccess) {   // #1996
                                        cudaSetDevice(prevd);
                                        err = "prefill: the peer's group bounds upload failed";
                                        return false;
                                    }
                                } else {
                                    std::memcpy(P.host_bounds, P.bounds_host.data(), P.bounds_host.size() * 4);
                                    copy_i32(P.bounds, P.host_bounds, (int64_t) P.bounds_host.size(), ps);
                                }
                                if (P.sums && P.gather) {   // each group's tokens, their row lists in the experts' order
                                    P.adds_at.resize(ng);
                                    P.ntok.resize(ng);
                                    size_t at = 0;
                                    for (size_t g2 = 0; g2 < ng; ++g2) {
                                        const int32_t r0 = P.bounds_host[P.groups[g2].first], r1 = P.bounds_host[P.groups[g2].second];
                                        P.touched.clear();
                                        for (int32_t r = r0; r < r1; ++r) {
                                            const int32_t t = P.host_pair[r] / (int32_t) K;
                                            if (P.tcur[(size_t) t]++ == 0) P.touched.push_back(t);
                                        }
                                        const size_t nt = P.touched.size();
                                        int32_t* a = P.host_adds + at;   // [tokens nt | starts nt + 1 | rows]
                                        a[nt] = 0;
                                        for (size_t i = 0; i < nt; ++i) {
                                            const int32_t t = P.touched[i];
                                            a[i] = t;
                                            a[nt + 1 + i] = a[nt + i] + P.tcur[(size_t) t];
                                            P.tcur[(size_t) t] = a[nt + i];   // the fill cursor
                                        }
                                        int32_t* list = a + 2 * nt + 1;
                                        for (int32_t r = r0; r < r1; ++r)
                                            list[P.tcur[(size_t) (P.host_pair[r] / (int32_t) K)]++] = r;
                                        for (int32_t t : P.touched) P.tcur[(size_t) t] = 0;
                                        P.adds_at[g2] = at;
                                        P.ntok[g2] = (int32_t) nt;
                                        at += 2 * nt + 1 + (size_t) (r1 - r0);
                                    }
                                    if (at > P.adds_cap) {
                                        err = "prefill: the peer's group tables overflow";
                                        cudaSetDevice(prevd);
                                        return false;
                                    }
                                    copy_i32(P.adds, P.host_adds, (int64_t) at, ps);
                                }
                                pe.mark(kPeMoeGemm, ps);
                                const auto& f = lay.fmt[(size_t) l];
                                for (size_t g2 = 0; g2 < ng; ++g2) {
                                    const size_t j0 = P.groups[g2].first, j1 = P.groups[g2].second;
                                    const int ngx = (int) (j1 - j0);
                                    int64_t maxr = 0;
                                    for (size_t j = j0; j < j1; ++j) {
                                        const int32_t e = order_peer[j];
                                        maxr = std::max<int64_t>(maxr, m.cnt[(size_t) e]);
                                        const uint8_t* bd = nullptr;
                                        int psl = -1;
                                        if (on_peer[(size_t) e] == 2) {   // from the peer's ring
                                            p_release_to(sidx, e, ps);
                                            if (P.pk >= P.pseq_start[sidx + 1] || P.pseq[P.pk].e != e) {
                                                err = "prefill: a peer-streamed expert is not next in the peer's ring";
                                                cudaSetDevice(prevd);
                                                return false;
                                            }
                                            psl = (int) (P.pk % (size_t) P.RP);
                                            cudaStreamWaitEvent(ps, P.pcopied[(size_t) psl], 0);
                                            bd = P.pstage[(size_t) psl];
                                            ++P.ps_experts;
                                        } else {
                                            bd = P.peer->slot_ptr(l, e);
                                        }
                                        const size_t q = j - j0;
                                        if (lay.native)
                                            mmq::gather_native(bd, bd + f.up_off, mmq_gub / 2, bd + f.down_off, mmq_db,
                                                               P.grp_gu + q * mmq_gub, P.grp_d + q * mmq_db, ps);
                                        else
                                            mmq::gather_strata_q2(bd, P.grp_gu + q * mmq_gub, P.grp_d + q * mmq_db, ps, N, FF);
                                        if (psl >= 0) {   // the slot is free once gathered
                                            cudaEventRecord(P.pused[(size_t) psl], ps);
                                            ++P.pk;
                                            p_issue_until(P.pk + (size_t) P.RP);
                                        }
                                    }
                                    const int64_t r0 = P.bounds_host[j0], nr = P.bounds_host[j1] - r0;
                                    if (nr <= 0) continue;
                                    const int32_t* rel = P.bounds + n + 1 + g2 * (MMQ_GROUP + 1);
                                    cudaMemsetAsync(P.grp_gu + (size_t) ngx * mmq_gub, 0, MMQ_TAIL, ps);
                                    cudaMemsetAsync(P.grp_d + (size_t) ngx * mmq_db, 0, MMQ_TAIL, ps);
                                    mmq::quantize(P.mixed, P.src + r0, P.Xq_g, mmq_gt, N, N, nr, ps);
                                    mmq::Product gu;
                                    gu.w = P.grp_gu; gu.type = mmq_gt; gu.w_rows = 2 * FF; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                                    gu.n = ngx; gu.xq = P.Xq_g; gu.bounds = rel; gu.ids = P.ident;
                                    gu.total_rows = nr; gu.max_rows = maxr; gu.dst = P.GU_g; gu.ld_dst = 2 * FF;
                                    P.run_ctx->run(gu, ps);
                                    mmq::swiglu(P.GU_g, P.H_g, nr, FF, !lay.native, ps);
                                    mmq::quantize(P.H_g, nullptr, P.Hq_g, mmq_dt, FF, FF, nr, ps);
                                    const int b = (int) (g2 & 1);
                                    if (P.dm_live[b]) cudaStreamWaitEvent(ps, P.ev_dm[b], 0);   // its last rows have left
                                    mmq::Product dn;
                                    dn.w = P.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = FF; dn.expert_bytes = mmq_db;
                                    dn.n = ngx; dn.xq = P.Hq_g; dn.bounds = rel;
                                    dn.ids = P.ident; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = P.Dm_b[b];
                                    dn.ld_dst = N;
                                    P.run_ctx->run(dn, ps);
                                    if (P.sums && P.gather) {   // into the per-token sums, one launch for the group
                                        const int32_t* a = P.adds + P.adds_at[g2];
                                        const int64_t nt = P.ntok[g2];
                                        peer_gather_add(P.sum, P.Dm_b[b], r0, P.wk, P.pair, a, a + nt, a + 2 * nt + 1, nt, ps, N);
                                        continue;
                                    }
                                    if (P.sums) {   // into the per-token sums on this stream: Dm_b[b] is free after it
                                        for (size_t j = j0; j < j1; ++j)
                                            peer_scatter_add(P.sum, P.Dm_b[b] + (size_t) (P.bounds_host[j] - r0) * N, P.wk,
                                                             P.pair + P.bounds_host[j], P.bounds_host[j + 1] - P.bounds_host[j], ps, K, N);
                                        continue;
                                    }
                                    cudaEventRecord(P.ev_grp[g2 % PeerPrefill::kGrpEv], ps);
                                    cudaStreamWaitEvent(P.s_out, P.ev_grp[g2 % PeerPrefill::kGrpEv], 0);
                                    if (P.p2p)
                                        cudaMemcpyPeerAsync(m.Dm + (size_t) (rows_local + r0) * N, prevd, P.Dm_b[b], P.dev,
                                                            (size_t) nr * N * 4, P.s_out);
                                    else   // the primary reads them when it combines (below)
                                        cudaMemcpyAsync(P.host_rows + (size_t) r0 * N, P.Dm_b[b], (size_t) nr * N * 4,
                                                        cudaMemcpyDeviceToHost, P.s_out);
                                    cudaEventRecord(P.ev_dm[b], P.s_out);
                                    P.dm_live[b] = true;
                                }
                            } else {
                                const size_t ng = (n + MMQ_GROUP - 1) / MMQ_GROUP;
                                P.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
                                for (size_t j = 0; j < n; ++j) P.bounds_host[j] = m.off[(size_t) order_peer[j]] - (int32_t) rows_local;
                                P.bounds_host[n] = (int32_t) rows_peer;
                                for (size_t g2 = 0; g2 < ng; ++g2)
                                    for (size_t i = 0; i <= MMQ_GROUP; ++i)
                                        P.bounds_host[n + 1 + g2 * (MMQ_GROUP + 1) + i] =
                                            P.bounds_host[std::min(n, g2 * MMQ_GROUP + i)] - P.bounds_host[g2 * MMQ_GROUP];
                                if (P.p2p || P.bounds_host.size() > PeerPrefill::kHostBounds) {
                                    if (P.up_ring.h2d(P.bounds, P.bounds_host.data(), P.bounds_host.size() * 4, ps) != cudaSuccess) {   // #1996
                                        cudaSetDevice(prevd);
                                        err = "prefill: the peer's group bounds upload failed";
                                        return false;
                                    }
                                } else {
                                    std::memcpy(P.host_bounds, P.bounds_host.data(), P.bounds_host.size() * 4);
                                    copy_i32(P.bounds, P.host_bounds, (int64_t) P.bounds_host.size(), ps);
                                }
                                mmq::quantize(P.mixed, P.src, P.Xq, mmq_gt, N, N, rows_peer, ps);
                                pe.mark(kPeMoeGemm, ps);
                                const auto& f = lay.fmt[(size_t) l];
                                for (size_t j = 0; j < n; ++j) {
                                    const int32_t e = order_peer[j];
                                    const uint8_t* bd = P.peer->slot_ptr(l, e);
                                    const size_t q = j % MMQ_GROUP;
                                    if (lay.native)
                                        mmq::gather_native(bd, bd + f.up_off, mmq_gub / 2, bd + f.down_off, mmq_db,
                                                           P.grp_gu + q * mmq_gub, P.grp_d + q * mmq_db, ps);
                                    else
                                        mmq::gather_strata_q2(bd, P.grp_gu + q * mmq_gub, P.grp_d + q * mmq_db, ps, N, FF);
                                    if (q + 1 < MMQ_GROUP && j + 1 < n) continue;
                                    const size_t j0 = j - q, g2 = j0 / MMQ_GROUP;
                                    const int ngx = (int) (q + 1);
                                    const int64_t r0 = P.bounds_host[j0], nr = P.bounds_host[j + 1] - r0;
                                    int64_t maxr = 0;
                                    for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order_peer[i]]);
                                    cudaMemsetAsync(P.grp_gu + (size_t) ngx * mmq_gub, 0, MMQ_TAIL, ps);
                                    cudaMemsetAsync(P.grp_d + (size_t) ngx * mmq_db, 0, MMQ_TAIL, ps);
                                    mmq::Product gu;
                                    gu.w = P.grp_gu; gu.type = mmq_gt; gu.w_rows = 2 * FF; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                                    gu.n = ngx; gu.xq = P.Xq; gu.bounds = P.bounds + j0; gu.ids = P.ident;
                                    gu.total_rows = rows_peer; gu.max_rows = maxr; gu.dst = P.GU; gu.ld_dst = 2 * FF;
                                    P.run_ctx->run(gu, ps);
                                    mmq::swiglu(P.GU + r0 * 2 * FF, P.H + r0 * FF, nr, FF, !lay.native, ps);
                                    mmq::quantize(P.H + r0 * FF, nullptr, P.Hq, mmq_dt, FF, FF, nr, ps);
                                    mmq::Product dn;
                                    dn.w = P.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = FF; dn.expert_bytes = mmq_db;
                                    dn.n = ngx; dn.xq = P.Hq; dn.bounds = P.bounds + n + 1 + g2 * (MMQ_GROUP + 1);
                                    dn.ids = P.ident; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = P.Dm + r0 * N;
                                    dn.ld_dst = N;
                                    P.run_ctx->run(dn, ps);
                                    if (P.out_pipe && nr > 0) {   // this group's rows go back while the next group computes
                                        cudaEventRecord(P.ev_grp[g2], ps);
                                        cudaStreamWaitEvent(P.s_out, P.ev_grp[g2], 0);
                                        cudaMemcpyPeerAsync(m.Dm + (size_t) (rows_local + r0) * N, prevd, P.Dm + (size_t) r0 * N,
                                                            P.dev, (size_t) nr * N * 4, P.s_out);
                                    }
                                }
                            }
                            pe.mark(kPeMoeOut, ps);
                            if (P.sums) {   // the sums go back: T x N
                                if (P.f16) {
                                    sums_to_f16(P.sum, P.sum16, T * N, ps);
                                    cudaMemcpyAsync(P.host_sum16, P.sum16, (size_t) T * N * 2, cudaMemcpyDeviceToHost, ps);
                                } else {
                                    cudaMemcpyAsync(P.host_sum, P.sum, (size_t) T * N * 4, cudaMemcpyDeviceToHost, ps);
                                }
                                cudaEventRecord(P.ev_done, ps);
                                P.out_pending = true;
                            } else if (P.out_pipe) {
                                cudaEventRecord(P.ev_done, P.s_out);
                                P.out_pending = true;
                            } else {
                                cudaMemcpyPeerAsync(m.Dm + (size_t) rows_local * N, prevd, P.Dm, P.dev, (size_t) rows_peer * N * 4, ps);
                                cudaEventRecord(P.ev_done, ps);
                            }
                            pe.mark(kPeIdle, ps);
                            cudaSetDevice(prevd);
                            ++P.layers;
                            P.experts += (int64_t) n;
                            P.rows += rows_peer;
                        }
                        if (ps_on) {   // multi-GPU: this layer's peer-ring entries the routing did not pick give their slots back
                            int pd = 0;
                            cudaGetDevice(&pd);
                            cudaSetDevice(m.pp->dev);
                            p_release_to(sidx, (int32_t) m.g->n_expert, m.pp->s);
                            cudaSetDevice(pd);
                        }
                        // STRATA_PREFILL_GROUP_GATHER=0: one gather, one wait and one record per expert.
                        static const bool group_env = [] {
                            const char* v = std::getenv("STRATA_PREFILL_GROUP_GATHER");
                            return v == nullptr || std::atoi(v) != 0;
                        }();
                        const bool group_gather = group_env && stream_all && use_mmq && lay.native &&
                                                  MMQ_GROUP <= mmq::kGatherGroupMax;
                        // The staged walk (a short prompt) groups too, resident and staged experts alike: its ring is
                        // then STAGE_GRP slots, two groups, and it stages no further ahead than the open group allows,
                        // so a group's staged slots stay unread-over until its flush (one wait on the last copy, one
                        // event releasing them all, as in the streamed walk).
                        const bool group_resident = group_env && !stream_all && use_mmq && lay.native &&
                                                    MMQ_GROUP <= mmq::kGatherGroupMax;
                        const bool gg_now = group_gather || group_resident;
                        const int stage_n = group_resident ? STAGE_GRP : STAGE;
                        // Stage ahead: the copy stream moves blobs host -> device while the compute stream works.
                        int stage_next = 0;
                        std::vector<int> stage_of(order.size(), -1);
                        // the unpinned ones are copied to pinned buffers by the stager's threads, in this order
                        std::vector<int> job_of(order.size(), -1);
                        if (!stream_all) {
                            std::vector<Stager::Job> js;
                            for (size_t j = 0; j < order.size(); ++j) {
                                const int32_t e = order[j];
                                if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                                if (lm_on && lm_off[(size_t) e] >= 0) continue;   // layer-major: in the map
                                if (m.src->pinned(l, e)) continue;
                                job_of[j] = (int) js.size();
                                if (m.src->prompt_copies(l, e)) {   // CS-T: copied by the source
                                    js.push_back({nullptr, (size_t) lay.blob_bytes(l), m.src, (int32_t) l, e});
                                    continue;
                                }
                                const uint8_t* b = m.src->blob_stable(l, e);
                                if (!b) { err = "prefill: expert source has no blob"; return false; }
                                js.push_back({b, (size_t) lay.blob_bytes(l)});
                            }
                            m.stager->start(std::move(js));
                        }
                        StagerDone stager_done{stream_all ? nullptr : m.stager.get()};
                        auto stage_one = [&](size_t j) -> bool {
                            const int32_t e = order[j];
                            const bool resident = m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
                            if (resident) { if (phase_timers) lm_skip_n.fetch_add(1); return true; }
                            if (lm_on && lm_off[(size_t) e] >= 0) {   // layer-major: the layer's map has it
                                stage_of[j] = -2;
                                ++lm_reused;
                                if (phase_timers) lm_skip_n.fetch_add(1);
                                return true;
                            }
                            const int sl = stage_next;
                            stage_next = (stage_next + 1) % stage_n;
                            const auto th = Clock::now();
                            const bool pinned = m.src->pinned(l, e);   // pinned: never transient
                            const uint8_t* b = pinned ? m.src->blob_stable(l, e) : nullptr;
                            if (pinned && !b) { err = "prefill: expert source has no blob"; return false; }
                            if (pinned) {
                                // DMA straight from the page-locked arena: the copy stream only waits for the slot
                                if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0);
                                xcopy(m.stage_dev[sl], b, (size_t) lay.blob_bytes(l), m.copy);
                                ++stats_.experts_dma;
                                if (phase_timers) lm_dma_n.fetch_add(1);
                            } else {
                                // copied to a pinned buffer by the stager (waits only if it is behind), then DMA
                                const auto tw = phase_timers ? Clock::now() : Clock::time_point{};
                                const uint8_t* hb = m.stager->wait(job_of[j]);
                                if (phase_timers) iss_lm_stage_us.fetch_add((int64_t) (ms_since(tw) * 1000.0));
                                if (phase_timers) lm_staged_n.fetch_add(1);
                                if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0);
                                if (hb == nullptr) note_copy(cudaErrorUnknown);   // the stager could not read it: stopped just below
                                else xcopy(m.stage_dev[sl], hb, (size_t) lay.blob_bytes(l), m.copy);
                                m.stager->issued_one(job_of[j], m.copy);
                            }
                            if (const int cb = copy_bad.load(); cb != 0) {
                                err = std::string("prefill: an expert copy call failed: ") + cudaGetErrorString((cudaError_t) cb) + " (the prompt's experts are not trusted: the request stops)";
                                return false;
                            }
                            if (lm_on) {   // every chunk of the layer fills the map, not only its first: a later chunk's new expert is kept for the chunks after it
                                if (lm_seen[(size_t) e]) ++lm_twice;
                                lm_seen[(size_t) e] = 1;
                                const size_t bytes = (size_t) lay.blob_bytes(l), off = (lm_used + 255) & ~(size_t) 255;
                                if (off + bytes <= lm_cap) {
                                    note_copy(cudaMemcpyAsync(lmh.map + off, m.stage_dev[sl], bytes, cudaMemcpyDeviceToDevice, m.copy));
                                    lm_off[(size_t) e] = (int64_t) off;
                                    lm_used = off + bytes;
                                }
                            }
                            cudaEventRecord(m.copied[sl], m.copy);
                            m.stage_live[sl] = true;
                            stage_of[j] = sl;
                            stats_.ms_experts_host += ms_since(th);
                            ++stats_.experts_streamed;
                            return true;
                        };
                        // In the streamed walk an MMQ group is gathered in ONE launch, after ONE wait on its last
                        // streamed copy (the copy stream is in order), and its ring slots are released by ONE event.  A
                        // wait and a record per expert put ~10 us of GPU bubble each on the compute stream under WDDM
                        // (226 ms of a 32K prompt on an NVFP4 pack).  The same bytes into the same group slots.  A ring
                        // entry the routing skipped inside an open group first gathers what the group holds so far
                        // (`flush`), so no more than a group's entries are ever held back from the issuer.
                        // STRATA_PREFILL_GROUP_GATHER=0: one gather, one wait and one record per expert.
                        mmq::GatherGroup gg;
                        int gg_slots[MMQ_GROUP];
                        int gg_nslots = 0;   // ring slots gathered by the next flush
                        // STRATA_MMQ_DIRECT=1: a resident expert with guard room in its slot is not gathered - the
                        // group's pointer tables give MMQ each expert's own address (group position q), the others are
                        // gathered at compact positions c = 0..ns-1 of the group buffers, as before (same bytes)
                        const bool direct = use_mmq && lay.native && m.cache && mmq_plan(dm).direct[(size_t) l];
                        mmq::WeightTab tgu, td;
                        mmq::GuardTab gd;
                        int ns = 0;
                        // `zero`: the MMQ tail zeroed after the gathered experts (the group's last flush); a direct
                        // group's tail is zeroed by prep_group
                        auto flush = [&](size_t zero) {
                            if (gg.n <= gg.first) return;
                            const auto& f = lay.fmt[(size_t) l];
                            if (gg_nslots > 0) {   // the copies land in order: the last one covers the others
                                ph(PT_WAIT);
                                pt.mark(kPfWaitCopy, cs);
                                cudaStreamWaitEvent(m.cs, m.copied[gg_slots[gg_nslots - 1]], 0);
                                ph(PT_EXPERTS);
                                pt.mark(kPfDequant, cs);
                            }
                            // NVFP4: each expert's scales go next to its group slot in the same launch
                            if (!mmq::gather_native_group(gg, f.up_off, mmq_gub / 2, f.down_off, mmq_db, m.grp_gu, mmq_gub,
                                                          m.grp_d, mmq_db, m.cs, f.tail_off,
                                                          f.tail_off ? m.grp_tail : nullptr, zero)) {
                                for (int i = gg.first; i < gg.n; ++i) {   // not 16-byte aligned: one at a time
                                    const uint8_t* b = gg.blob[i];
                                    mmq::gather_native(b, b + f.up_off, mmq_gub / 2, b + f.down_off, mmq_db,
                                                       m.grp_gu + i * mmq_gub, m.grp_d + i * mmq_db, m.cs,
                                                       f.tail_off ? b + f.tail_off : nullptr,
                                                       f.tail_off ? m.grp_tail + i * 4 : nullptr, i + 1 == gg.n ? zero : 0);
                                }
                            }
                            if (gg_nslots > 0) {
                                const int rel = gg_slots[gg_nslots - 1];
                                cudaEventRecord(m.used[rel], m.cs);
                                for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel;
                            }
                            gg_nslots = 0;
                            gg.first = gg.n;
                        };
                        // one expert's products from its blob on the device; `slot` (a ring slot, or -1 for a resident
                        // expert) is released once the blob is read; `cslot`: the expert-cache slot the blob is in (-1:
                        // a ring slot or the peer's), which STRATA_MMQ_DIRECT reads in place
                        auto compute = [&](size_t j, const uint8_t* blob_dev, int slot, int32_t cslot) -> bool {
                            const int32_t e = order[j];
                            pt.mark(kPfDequant, cs);
                            if (use_mmq) {
                                // gather the expert into its group slot (GGUF blocks, unchanged or converted)
                                const size_t q = j % MMQ_GROUP;
                                // the group's last expert also zeroes the MMQ tail after its slot (see MMQ_TAIL)
                                const bool last_of_group = q + 1 == MMQ_GROUP || j + 1 == order.size();
                                if (direct) {
                                    const auto& f = lay.fmt[(size_t) l];
                                    uint8_t* gp = cslot >= 0 && ((uintptr_t) blob_dev | (uintptr_t) f.down_off) % 16 == 0
                                                      ? m.cache->slot_tail(cslot, f.bytes, mmq_plan(dm).d_over[(size_t) l])
                                                      : nullptr;
                                    if (gp) {   // read in its slot: the guard after the blob is zeroed at the group end
                                        tgu.p[q] = blob_dev;
                                        td.p[q] = blob_dev + f.down_off;
                                        gd.p[gd.n++] = gp;
                                        ++stats_.experts_direct;
                                    } else {
                                        const int c = ns++;
                                        tgu.p[q] = m.grp_gu + (size_t) c * mmq_gub;
                                        td.p[q] = m.grp_d + (size_t) c * mmq_db;
                                        if (gg_now) {
                                            gg.blob[c] = blob_dev;
                                            gg.n = c + 1;
                                            if (slot >= 0) gg_slots[gg_nslots++] = slot;
                                        } else {
                                            mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gub / 2, blob_dev + f.down_off,
                                                               mmq_db, m.grp_gu + (size_t) c * mmq_gub,
                                                               m.grp_d + (size_t) c * mmq_db, m.cs);
                                        }
                                    }
                                    if (slot >= 0 && !gg_now) { cudaEventRecord(m.used[slot], m.cs); m.used_of[slot] = slot; }
                                    if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
                                    if (gg_now) {   // also when the last entry was direct (a no-op without gathers)
                                        flush(0);
                                        gg = mmq::GatherGroup{};
                                    }
                                } else {
                                if (gg_now) {
                                    gg.blob[q] = blob_dev;
                                    gg.n = (int) q + 1;
                                    if (slot >= 0) gg_slots[gg_nslots++] = slot;
                                    if (!last_of_group) return true;
                                    flush(MMQ_TAIL);
                                    gg = mmq::GatherGroup{};
                                } else if (lay.native) {
                                    const auto& f = lay.fmt[(size_t) l];
                                    // NVFP4: this expert's scales go next to its group slot in the same launch
                                    mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gub / 2, blob_dev + f.down_off,
                                                       mmq_db, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs,
                                                       f.tail_off ? blob_dev + f.tail_off : nullptr,
                                                       f.tail_off ? m.grp_tail + q * 4 : nullptr, last_of_group ? MMQ_TAIL : 0);
                                } else {
                                    mmq::gather_strata_q2(blob_dev, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs, N, FF);
                                    if (last_of_group) {
                                        cudaMemsetAsync(m.grp_gu + (size_t) (q + 1) * mmq_gub, 0, MMQ_TAIL, m.cs);
                                        cudaMemsetAsync(m.grp_d + (size_t) (q + 1) * mmq_db, 0, MMQ_TAIL, m.cs);
                                    }
                                }
                                if (slot >= 0 && !gg_now) { cudaEventRecord(m.used[slot], m.cs); m.used_of[slot] = slot; }
                                if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
                                }
                                // the group's products: gate/up, swiglu, the group's H to q8_1, down
                                const size_t j0 = j - q, g = j0 / MMQ_GROUP, n = order.size();
                                const int ngx = (int) (q + 1);
                                const int64_t r0 = m.bounds_host[j0], nr = m.bounds_host[j + 1] - r0;
                                int64_t maxr = 0;
                                for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order[i]]);
                                pt.mark(kPfGemmGU, cs);
                                if (direct) {
                                    // one launch: the direct experts' guards (their down over-read) and the zeroed tail
                                    // after the last gathered expert (see MMQ_TAIL)
                                    mmq::prep_group(gd, mmq_plan(dm).d_over[(size_t) l],
                                                    ns ? m.grp_gu + (size_t) ns * mmq_gub : nullptr,
                                                    ns ? m.grp_d + (size_t) ns * mmq_db : nullptr, MMQ_TAIL, m.cs);
                                }
                                mmq::Product gu;
                                gu.w = m.grp_gu; gu.type = mmq_gt; gu.w_rows = 2 * FF; gu.w_cols = Kin; gu.expert_bytes = mmq_gub;
                                gu.n = ngx; gu.xq = m.Xq; gu.bounds = m.bounds_dev + j0; gu.ids = m.ids_identity;
                                gu.total_rows = T * K; gu.max_rows = maxr; gu.dst = m.GU; gu.ld_dst = 2 * FF;
                                gu.y_scale = mmq::fp4_activations(mmq_gt) ? m.Xscale : nullptr;
                                if (direct) gu.tab = &tgu;
                                m.mmq_ctx->run(gu, m.cs);
                                if (lay.native && lay.fmt[(size_t) l].tail_off)   // gate/up scales applied as read
                                    mmq::swiglu_scaled(m.GU + r0 * 2 * FF, m.H + r0 * FF, nr, FF, m.bounds_dev + j0, ngx,
                                                       m.grp_tail, r0, m.cs);
                                else
                                    mmq::swiglu(m.GU + r0 * 2 * FF, m.H + r0 * FF, nr, FF, !lay.native, m.cs);
                                pt.mark(kPfGemmD, cs);
                                mmq::quantize(m.H + r0 * FF, nullptr, m.Hq, mmq_dt, FF, FF, nr, m.cs, m.Hscale);
                                mmq::Product dn;
                                dn.w = m.grp_d; dn.type = mmq_dt; dn.w_rows = Nout; dn.w_cols = FF; dn.expert_bytes = mmq_db;
                                dn.n = ngx; dn.xq = m.Hq; dn.bounds = m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1);
                                dn.ids = m.ids_identity; dn.total_rows = nr; dn.max_rows = maxr;
                                dn.dst = latent ? m.lat_yl + r0 * ELL : m.Dm + r0 * N;   // a latent layer: the latent rows, U follows
                                dn.ld_dst = Nout;
                                dn.y_scale = mmq::fp4_activations(mmq_dt) ? m.Hscale : nullptr;
                                if (direct) dn.tab = &td;
                                m.mmq_ctx->run(dn, m.cs);
                                if (lay.native && lay.fmt[(size_t) l].tail_off)   // s_down: applied by the combine
                                    mmq::down_row_scales(m.row_sd + r0, dn.bounds, ngx, m.grp_tail, nr, m.cs);
                                if (direct) {
                                    tgu = mmq::WeightTab{};
                                    td = mmq::WeightTab{};
                                    gd = mmq::GuardTab{};
                                    ns = 0;
                                }
                                return true;
                            }
                            const int q = (int) (j % DQ);
                            if (lay.native) {
                                // plan v0.3 P6: a native pack's layer, dequantized by llama.cpp's own formulas
                                const auto& f = lay.fmt[(size_t) l];
                                strata::kernels::iq_dequant_gu_f16(f.gu_type, blob_dev, blob_dev + f.up_off, f.n_ff, f.n_embd,
                                                                   m.dq_gu[q], m.cs,
                                                                   f.tail_off ? (const float*) (blob_dev + f.tail_off) : nullptr);
                                strata::kernels::iq_dequant_f16(f.d_type, blob_dev + f.down_off, f.n_embd * f.n_ff, m.dq_d[q], m.cs,
                                                                f.tail_off ? (const float*) (blob_dev + f.tail_off) + 2 : nullptr);
                            } else {
                                blob_dequant_f16(blob_dev, m.dq_gu[q], m.dq_d[q], m.cs, N, FF);
                            }
                            if (slot >= 0) { cudaEventRecord(m.used[slot], m.cs); m.used_of[slot] = slot; }
                            const int64_t o0 = m.off[(size_t) e], ne = m.cnt[(size_t) e];
                            pt.mark(kPfGemmGU, cs);
                            m.gemm.f16(m.Xs + o0 * Kin, m.dq_gu[q], m.GU + o0 * 2 * FF, ne, 2 * FF, Kin);
                            swiglu_interleaved(m.GU + o0 * 2 * FF, m.Hh + o0 * FF, ne, m.cs, FF);
                            pt.mark(kPfGemmD, cs);
                            if (latent) m.gemm.f16(m.Hh + o0 * FF, m.dq_d[q], m.lat_yl + o0 * ELL, ne, ELL, FF);   // the latent rows; U follows
                            else m.gemm.f16(m.Hh + o0 * FF, m.dq_d[q], m.Dm + o0 * N, ne, N, FF);
                            return true;
                        };
                        if (!stream_all) {
                            size_t staged = 0;
                            size_t pending = 0;
                            const bool stream_ahead = stream_ahead_enabled();
                            const size_t lookahead = group_resident ? (size_t) (STAGE_GRP - MMQ_GROUP - 1) : STAGE - 1;
                            for (size_t j = 0; j < order.size(); ++j) {
                                // Resident experts occupy no staging slot. Keep STAGE actual transfers ahead,
                                // rather than STAGE positions in the mixed resident/streamed order.
                                while (staged < order.size() && (stream_ahead ? pending < STAGE : staged <= j + lookahead)) {
                                    if (!stage_one(staged)) return false;
                                    if (stage_of[staged] >= 0) ++pending;
                                    ++staged;
                                }
                                const int32_t e = order[j];
                                if (stage_of[j] == -2) {   // layer-major: the expert's buffer in the layer's map
                                    if (!compute(j, lmh.map + lm_off[(size_t) e], -1, -1)) return false;
                                } else if (stage_of[j] < 0) {
                                    ++stats_.experts_resident;
                                    if (!compute(j, m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]), -1,
                                                 m.host_res[(size_t) l * m.g->n_expert + e])) return false;
                                } else {
                                    ph(PT_WAIT);
                                    if (!group_resident) {   // grouped: the flush waits once, on the group's last copy
                                        pt.mark(kPfWaitCopy, cs);
                                        cudaStreamWaitEvent(m.cs, m.copied[stage_of[j]], 0);
                                    }
                                    ph(PT_EXPERTS);
                                    if (!compute(j, m.stage_dev[stage_of[j]], stage_of[j], -1)) return false;
                                    --pending;   // compute recorded the slot's release event before any reuse
                                }
                            }
                        } else {
                            // the streamed walk: this layer's entries [k, kend) in id order; an entry the routing did not
                            // pick only gives its slot back
                            size_t k = seq_start[sidx];
                            const size_t kend = seq_start[sidx + 1];
                            auto release_to = [&](int32_t e_stop) {
                                while (k < kend && seq[k].e < e_stop) {
                                    if (gg_nslots > 0) flush(0);   // the open group's slots get their event first
                                    const int sl = (int) (k % (size_t) m.ring);
                                    cudaEventRecord(m.used[sl], m.cs);
                                    m.used_of[sl] = sl;
                                    consumed = ++k;
                                    give_back(consumed);
                                }
                            };
                            for (size_t j = 0; j < order.size(); ++j) {
                                const int32_t e = order[j];
                                release_to(e);
                                if (k < kend && seq[k].e == e) {
                                    const int sl = (int) (k % (size_t) m.ring);
                                    ph(PT_WAIT);
                                    wait_issued(k);
                                    if (!group_gather) {
                                        pt.mark(kPfWaitCopy, cs);
                                        cudaStreamWaitEvent(m.cs, m.copied[sl], 0);
                                    }
                                    ph(PT_EXPERTS);
                                    if (!compute(j, m.stage_dev[sl], sl, -1)) return false;
                                    consumed = ++k;
                                    if (!group_gather || gg_nslots == 0) give_back(consumed);   // its group was gathered
                                } else {
                                    const bool r0 = m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
                                    const uint8_t* bp = r0 ? m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e])
                                                           : (m.pp && m.pp->peer ? m.pp->peer->slot_ptr(l, e) : nullptr);   // over the cap: P2P
                                    if (bp == nullptr) { err = "prefill: an expert is neither resident, streamed nor on the peer"; return false; }
                                    ++stats_.experts_resident;
                                    if (!compute(j, bp, -1, r0 ? m.host_res[(size_t) l * m.g->n_expert + e] : -1)) return false;
                                    if (group_gather && gg_nslots == 0) give_back(consumed);
                                }
                            }
                            release_to(m.g->n_expert);
                        }
                    }
                    ph(PT_OTHER);
                    pt.mark(kPfCombine, cs);
                    if (latent) {
                        // an NVFP4 expert's s_down: MMQ leaves it to the combine (row_sd); on the latent rows it goes in here, before the f16 conversion
                        // (the raw down output is ~1e-5), and the combine is not given row_sd
                        if (use_mmq && lay.native && lay.fmt[(size_t) l].tail_off)
                            strata::kernels::latent_scale_rows(m.lat_yl, m.row_sd, T * K, ELL, m.cs);
                        // U: the latent rows up to the hidden width, straight into Dm (the rows the combine reads): the layer's U dequantized to f16
                        // once (into the buffer D used, free by now), then one GEMM per group over that group's contiguous rows
                        const uint8_t* ul = (const uint8_t*) core::latent_shared_u() + (size_t) l * lsh.u_layer_bytes;
                        if (lsh.u_packed) strata::kernels::latent_dequant_packed_f16(ul, (int64_t) LG * (int64_t) N, ELL, m.lat_dqd, m.cs);
                        else strata::kernels::latent_dequant_f16(ul, (int64_t) LG * (int64_t) N, ELL, lsh.fmt, m.lat_dqd, m.cs);
                        to_f16(m.lat_yl, m.lat_yl16, T * K * ELL, m.cs);
                        // the rows are in expert-id order (what the experts, and MMQ's groups, need); U needs each group's rows together: a counting sort
                        // by group builds the permutation (group position -> row) and the combine's slot table (entry -> its group position)
                        {
                            static thread_local std::vector<int32_t> perm_h, slot2_h;
                            perm_h.assign((size_t) (T * K), 0);
                            slot2_h.assign((size_t) (T * K), 0);
                            const int32_t* ids_p = m.grp_host != nullptr ? m.grp_host : m.ids_host.data();
                            const int32_t* slot_p = m.grp_host != nullptr ? m.grp_host + m.grp_tk : m.slot_host.data();
                            if (LG > core::kLatentMaxGroups) { err = "prefill: a latent pack with more than " + std::to_string(core::kLatentMaxGroups) + " groups"; return false; }
                            int64_t cnt[65] = {};
                            for (int64_t i = 0; i < T * K; ++i) ++cnt[lat_lab[ids_p[(size_t) i]] + 1];
                            for (int g = 0; g < LG; ++g) cnt[g + 1] += cnt[g];
                            for (int g = 0; g <= LG; ++g) lat_goff[g] = (int32_t) cnt[g];
                            int64_t fillp[65];
                            for (int g = 0; g < LG; ++g) fillp[g] = cnt[g];
                            for (int64_t i = 0; i < T * K; ++i) {
                                const int64_t pos = fillp[lat_lab[ids_p[(size_t) i]]]++;
                                perm_h[(size_t) pos] = slot_p[(size_t) i];
                                slot2_h[(size_t) i] = (int32_t) pos;
                            }
                            if (m.up_ring.h2d(m.lat_perm, perm_h.data(), (size_t) (T * K) * 4, m.cs) != cudaSuccess ||
                                m.up_ring.h2d(m.lat_slot2, slot2_h.data(), (size_t) (T * K) * 4, m.cs) != cudaSuccess) {
                                err = "prefill: the latent group permutation's upload failed";
                                return false;
                            }
                        }
                        gather_rows16(m.lat_yl16, m.lat_perm, m.lat_yg16, T * K, ELL, m.cs);
                        for (int g = 0; g < LG; ++g) {
                            const int64_t rg = (int64_t) lat_goff[g + 1] - lat_goff[g];
                            if (rg > 0)
                                m.gemm.f16(m.lat_yg16 + (size_t) lat_goff[g] * ELL, m.lat_dqd + (size_t) g * (size_t) N * ELL,
                                           m.Dm + (size_t) lat_goff[g] * N, rg, N, ELL);
                        }
                    }
                    if (cpu_fut.valid()) {   // set_cpu_pool: the CPU's rows into Dm's tail, row_sd 1 (s_down is in them)
                        if (cpu_share_env() < 0.0) cudaEventRecord(m.cpu_ev[1], m.cs);   // after the GPU's expert work
                        if (!cpu_fut.get()) { err = "prefill: a CPU expert has no blob"; return false; }
                        if (cpu_share_env() < 0.0 && n_stream > n_cpu) {
                            m.cpu_pend = true;
                            m.pend_cpu_ms = cpu_ms;
                            m.pend_n_cpu = n_cpu;
                            m.pend_n_gpu = n_stream - n_cpu;
                        }
                        stats_.cpu_share = cpu_share_env() >= 0.0 ? cpu_share_env() : m.cpu_share_now;
                        const int64_t r0c = rtot - rows_cpu;
                        cudaMemcpyAsync(m.Dm + (size_t) r0c * N, m.cpu_rows, (size_t) rows_cpu * N * sizeof(float),
                                        cudaMemcpyHostToDevice, m.cs);
                        if (use_mmq && !fused_l && lay.native && lay.fmt[(size_t) l].tail_off)
                            cudaMemcpyAsync(m.row_sd + r0c, m.cpu_ones, (size_t) rows_cpu * sizeof(float),
                                            cudaMemcpyHostToDevice, m.cs);
                        stats_.experts_cpu += n_cpu;
                    }
                    // no reading from a layer the share could not change (nothing taken) or with one-time costs
                    if (cpu_set >= 0 && n_stream > 0 && (!cpu_arm || n_cpu > 0) && !cpu_cold) {
                        cudaEventRecord(m.cpu_wall[2 * cpu_set + 1], m.cs);
                        m.pend_wall = cpu_arm ? 2 : 1;
                        m.pend_set = cpu_set;
                        m.pend_l = (int) l;
                        m.pend_wall_n = n_stream;
                    }
                    // --loop-adapter type 4 (prompt): pass 1 keeps the real picks' combine inputs (fp16); a later pass writes the reused picks' kept
                    // inputs over their Dm rows (scale 1) before the combine.  The multi-GPU peer combine and the latent path are refused here.
                    if (lp_core && strata::kernels::loop_keeps(lp_type) && (lp_first || lp_later)) {
                        if (peer_now || latent) {
                            err = "prefill: --loop-adapter type 4 does not run with a multi-GPU expert peer or latent experts yet";
                            return false;
                        }
                        float* const rsd4 = use_mmq && !fused_l && lay.native && lay.fmt[(size_t) l].tail_off ? m.row_sd : nullptr;
                        uint16_t* const rc4 = m.lrec.rec + rec_slot * m.lrec.rec_cap * K * N;
                        if (lp_first)
                            strata::kernels::loop_reuse_save(m.Dm, m.slot_dev, rsd4, lp_sb, rc4, (int) T, 0, (int) N, m.cs);
                        else
                            strata::kernels::loop_reuse_restore(m.Dm, m.slot_dev, lp_ru, rc4, (int) T, 0, (int) N, rsd4, m.cs);
                        if (lm_rec && lp_first && lm_h > 0 && lmh.rec_h != nullptr &&
                            cudaMemcpyAsync(lmh.rec_h + ((size_t) lp_lr * lmh.nrec + c0) * K * N, rc4, (size_t) lm_h * K * N * sizeof(uint16_t),
                                            cudaMemcpyDeviceToHost, m.cs) != cudaSuccess) {   // layer-major: the pass-1 real outputs, after their save
                            err = "prefill: the layer-major pass-1 record download failed";
                            return false;
                        }
                    }
                    // STRATA_ROUTER_TRACE_GRAD (measurement, the last layer): the combine's inputs as the combine reads them, copied once the experts and
                    // the shared expert have written them (the picks and weights are the route's: grad_why refuses the paths that change them)
                    if (grad_last) {
                        int why = grad_why;
                        if (why < 0 && peer_now) why = 3;
                        if (why < 0 && latent) why = 4;
                        GradCount& gc = grad_count();
                        if (why >= 0) {
                            ++gc.refused;
                            if (++gc.refused_by[why] == 1)
                                std::fprintf(stderr, "strata: STRATA_ROUTER_TRACE_GRAD: layer %lld not recorded (%s); the request summary counts the rest\n",
                                             (long long) l, kGradReason[why]);
                        } else {
                            cudaStreamSynchronize((cudaStream_t) m.cs);
                            const size_t TK = (size_t) T * (size_t) K;
                            std::vector<int32_t> ids_h(TK), slot_h(TK), pos_h((size_t) T), tok_h((size_t) T);
                            std::vector<float> w_h(TK), rsd_h(TK), y_h(TK * (size_t) N), sh_h((size_t) T * N), sg_h((size_t) T), inj_h((size_t) T * HC);
                            // the row scale the combine applies to each Dm row (the same condition as the combine below)
                            const float* rsd = use_mmq && !fused_l && !latent && lay.native && lay.fmt[(size_t) l].tail_off ? m.row_sd : nullptr;
                            cudaMemcpy(ids_h.data(), m.ids, TK * sizeof(int32_t), cudaMemcpyDeviceToHost);
                            cudaMemcpy(slot_h.data(), m.slot_dev, TK * sizeof(int32_t), cudaMemcpyDeviceToHost);
                            cudaMemcpy(w_h.data(), m.w, TK * sizeof(float), cudaMemcpyDeviceToHost);
                            if (rsd) cudaMemcpy(rsd_h.data(), rsd, TK * sizeof(float), cudaMemcpyDeviceToHost);
                            for (size_t i = 0; i < TK; ++i) {   // y[t][j] = Dm row slot(t, j) (times its scale): one row per copy, in (t, j) order
                                const size_t r = (size_t) slot_h[i];
                                float* yi = y_h.data() + i * (size_t) N;
                                cudaMemcpy(yi, m.Dm + r * (size_t) N, (size_t) N * sizeof(float), cudaMemcpyDeviceToHost);
                                if (rsd)
                                    for (int64_t d = 0; d < N; ++d) yi[d] *= rsd_h[r];
                            }
                            cudaMemcpy(sh_h.data(), m.shared, (size_t) T * N * sizeof(float), cudaMemcpyDeviceToHost);
                            cudaMemcpy(sg_h.data(), m.sg, (size_t) T * sizeof(float), cudaMemcpyDeviceToHost);
                            cudaMemcpy(inj_h.data(), m.inj, (size_t) T * HC * sizeof(float), cudaMemcpyDeviceToHost);   // the inject this half's write reads
                            for (int64_t j = 0; j < T; ++j) {
                                pos_h[(size_t) j] = (int32_t) (p0 + j);
                                tok_h[(size_t) j] = (int32_t) tokens[c0 + j];
                            }
                            strata::core::router_trace_gradl(l, pos_h.data(), tok_h.data(), T, m.g->n_expert, K, N, HC, grad_logits.data(), ids_h.data(),
                                                             w_h.data(), y_h.data(), sh_h.data(), sg_h.data(), inj_h.data());
                            grad_rec = true;
                        }
                    }
                    if (peer_now) {   // multi-GPU: the peer's rows are in Dm (or, without P2P, in host memory)
                        cudaStreamWaitEvent(m.cs, m.pp->ev_done, 0);
                        if (!m.pp->p2p && !m.pp->sums)
                            copy_f32_wide(m.Dm + (size_t) m.pp->back_at * N, m.pp->host_rows, m.pp->back_rows * N, m.cs);
                    }
                    if (peer_now && m.pp->sums && m.pp->f16)
                        moe_combine_peer16(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.pp->host_sum16, m.pp->back_at, m.bo, T, m.cs, K, N);
                    else if (peer_now && m.pp->sums)
                        moe_combine_peer(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.pp->host_sum, m.pp->back_at, m.bo, T, m.cs, K, N);
                    else if (pf_fused_combine() && !latent && std::getenv("STRATA_DBG_NAN") == nullptr &&
                             !(use_mmq && !fused_l && lay.native && lay.fmt[(size_t) l].tail_off)) {
                        // FUSED_COMBINE: the combine is formed by this half's write (the write below), in registers
                        combine_pend = true;
                    } else
                        moe_combine(m.Dm, latent ? m.lat_slot2 : m.slot_dev, m.w, m.shared, m.sg, m.bo, T, m.cs,
                                    use_mmq && !fused_l && !latent && lay.native && lay.fmt[(size_t) l].tail_off ? m.row_sd : nullptr, K, N);
                    // debug: STRATA_DBG_NAN=1 reports the first layer of a chunk whose MoE produced non-finite values
                    if (static const bool dbg = std::getenv("STRATA_DBG_NAN") != nullptr; dbg) {
                        cudaStreamSynchronize(m.cs);
                        auto bad = [&](const float* d, int64_t n) {
                            std::vector<float> h((size_t) n);
                            cudaMemcpy(h.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost);
                            int64_t c = 0;
                            for (float v : h) c += !std::isfinite(v);
                            return c;
                        };
                        // (fused: GU and H hold the grouping tables and int8 rows, not floats)
                        // (the CPU's rows, the last rows_cpu of GU and H, are never written by the GPU: not checked)
                        const int64_t gpu_rows = T * K - rows_cpu;
                        const int64_t bgu = fused_l ? 0 : bad(m.GU, gpu_rows * 2 * FF), bdm = bad(m.Dm, T * K * N),
                                      bbo = bad(m.bo, T * N);
                        const int64_t bh = m.H && !fused_l ? bad(m.H, gpu_rows * FF) : -1;
                        static int64_t reported = -1;
                        if ((bgu || bdm || bbo || bh > 0) && reported != stats_.chunks) {
                            reported = stats_.chunks;
                            std::fprintf(stderr, "strata dbg: layer %lld (mmq %d, types %d/%d, %zu experts): non-finite GU %lld "
                                         "H %lld Dm %lld bo %lld of T %lld\n", (long long) l, (int) use_mmq, mmq_gt, mmq_dt,
                                         n_order, (long long) bgu, (long long) bh, (long long) bdm, (long long) bbo,
                                         (long long) T);
                        }
                    }
                    // QDH row (M4, prompt path): after the combine formed m.bo (non-fused), before the stream write below
                    if (qdh_spec_path() != nullptr && !qdh_prompt_state().off) {
                        QdhPromptState& qs = qdh_prompt_state();
                        if (!qs.opened) {
                            qs.opened = true;
                            strata::qdh::RowSpec rs;
                            std::string qe;
                            if (!strata::qdh::load_spec(qdh_spec_path(), rs, qe) || !qs.row.open(rs, N, qe)) {
                                std::fprintf(stderr, "strata qdh: STRATA_QDH_ROW refused, the row is off: %s\n", qe.c_str());
                                qs.off = true;
                            } else {
                                qs.dump.enable(N, rs.donor_top_n > 0 ? rs.donor_top_n : 1, rs.dump_rows);
                            }
                        }
                        if (!qs.off && l == qs.row.spec().host_layer && qs.row.spec().weight != 0.0f) {   // g = 0: nothing runs
                            const char* why = peer_now || core::peer_portable() ? "a multi-GPU peer computes this layer's experts"
                                              : combine_pend ? "STRATA_PF_FUSED_COMBINE forms this layer's output in its write"
                                              : loop_on ? "the loop adapter runs this layer more than once"
                                              : latent ? "latent experts" : nullptr;
                            if (why != nullptr) {
                                std::fprintf(stderr, "strata qdh: STRATA_QDH_ROW refused on layer %lld: %s; the row is off\n", (long long) l, why);
                                qs.off = true;
                            } else {
                                float* const rsd = use_mmq && !fused_l && !latent && lay.native && lay.fmt[(size_t) l].tail_off ? m.row_sd : nullptr;
                                std::string qe;
                                if (!qdh_prompt_apply(qs.row, qs.dump, m.mixed, m.bo, m.Dm, m.slot_dev, m.w, K, rsd, T, N, m.cs, qe)) {
                                    err = qe;
                                    return false;
                                }
                            }
                        }
                    }
                }
                ph(PT_OTHER);
                // ---- the hyper-connection write of this half; F-2: fused with the next half's norm when nothing else
                // touches R in between (not the stage's last half, not before the PLE block of layer 1, not under a
                // control vector)
                const bool next_exists = (half == 0) || (sidx + 1 < loop_plan.size());
                const int64_t nl = half == 0 ? l : (next_exists ? loop_plan[sidx + 1].layer : LE);
                const bool steered = half == 1 && strata::kernels::cvec().covers(l);
                const bool loop_mat = half == 1 && loop_on && stp.materialize_after;
                const float *cv_dir = nullptr, *cv_s = nullptr;
                const int* cv_on = nullptr;
                const bool cv_fused = steered && !loop_mat && cvec_fuse() && !gr_unfused() && next_exists &&
                                      !(nl == 1 && ple_on) &&
                                      strata::kernels::cvec().n_embd == N && strata::kernels::cvec().hc == HC &&
                                      strata::kernels::cvec_tables(&cv_dir, &cv_s, &cv_on);
                const bool fuse = !gr_unfused() && !loop_mat && next_exists && !(half == 1 && nl == 1 && ple_on) && (!steered || cv_fused);
                const core::WeightRef* wnn = nullptr;
                const core::WeightRef* wni = nullptr;   // HC_FOLD: the next half's inject weights (the write folds its projection)
                if (fuse) {
                    const core::LayerView vn(*m.wt, nl);
                    wnn = need(vn, half == 0 ? "hc_ffn_norm.weight" : "hc_attn_norm.weight", err);
                    if (!wnn) return false;
                    // not in a layer-major visit: its next half is a later visit, which norms and projects its own rows
                    if (pf_hc_fold() && phase != PH_LAYER && !hc_pad() && !m.xn16_lo && !gr_unfused()) {
                        const core::WeightRef* w_next = need(vn, half == 0 ? "hc_ffn_inject.weight" : "hc_attn_inject.weight", err);
                        if (!w_next) return false;
                        if (w_next->q8_scale == nullptr && w_next->kind == core::WeightKind::Bf16InF32 && w_next->data &&
                            w_next->ne0 == D && w_next->ne1 == HC)
                            wni = w_next;
                    }
                }
                // the MoE combine the write below forms itself (FUSED_COMBINE), or, where the write is not the fused one, the combine
                // runs here as it always did
                const bool cf_tok = combine_pend && wnn && !cv_fused;
                if (combine_pend && !cf_tok) {
                    moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, m.cs, nullptr, K, N);
                    combine_pend = false;
                }
                if (half == 0 && m.mix_part16 != nullptr)   // MIXPART: this write's inject, saved before the write (the next half's inject takes m.inj)
                    cudaMemcpyAsync(m.mix_inj, m.inj, (size_t) T * HC * 4, cudaMemcpyDeviceToDevice, m.cs);
                if (wnn && cv_fused) {
                    // STRATA_CVEC_FUSE_CHECK=N: on the first N fused writes, also run the three-kernel path on a copy
                    // of R and report whether R, the row scales and the BF16 image are bit-identical
                    static int checks = [] { const char* e = std::getenv("STRATA_CVEC_FUSE_CHECK"); return e ? std::atoi(e) : 0; }();
                    if (checks > 0) {
                        --checks;
                        float *Rc = nullptr, *rc = nullptr;
                        uint16_t* xc = nullptr;
                        cudaMalloc(&Rc, (size_t) T * D * 4); cudaMalloc(&rc, (size_t) T * HC * 4);
                        cudaMalloc(&xc, (size_t) T * D * 2);
                        cudaMemcpyAsync(Rc, m.R, (size_t) T * D * 4, cudaMemcpyDeviceToDevice, m.cs);
                        gr_write(Rc, m.bo, m.inj, HC, T, m.cs, N);
                        strata::kernels::cvec_apply(Rc, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
                        gr_norm_rs(Rc, (const float*) wnn->data, EPS, rc, xc, T, m.cs, nullptr, D, xf16, N);
                        gr_write_cvec_norm_rs(m.R, m.bo, m.inj, HC, cv_dir + l * N, cv_s + l, cv_on,
                                              strata::kernels::cvec().mode, (const float*) wnn->data, EPS, m.grs,
                                              m.xn16, T, m.cs, m.xn16_lo, ldx, xf16, N);
                        std::vector<float> a((size_t) T * D), b((size_t) T * D), ra((size_t) T * HC), rb((size_t) T * HC);
                        std::vector<uint16_t> xa((size_t) T * D), xb((size_t) T * D);
                        cudaMemcpyAsync(a.data(), m.R, a.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(b.data(), Rc, b.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(ra.data(), m.grs, ra.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(rb.data(), rc, rb.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(xa.data(), m.xn16, xa.size() * 2, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(xb.data(), xc, xb.size() * 2, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
                        cudaFree(Rc); cudaFree(rc); cudaFree(xc);
                        std::fprintf(stderr, "strata: STRATA_CVEC_FUSE_CHECK layer %lld T %lld: R %s, rs %s, xn16 %s\n",
                                     (long long) l, (long long) T,
                                     std::memcmp(a.data(), b.data(), a.size() * 4) ? "DIFFERS" : "identical",
                                     std::memcmp(ra.data(), rb.data(), ra.size() * 4) ? "DIFFERS" : "identical",
                                     std::memcmp(xa.data(), xb.data(), xa.size() * 2) ? "DIFFERS" : "identical");
                    } else
                    gr_write_cvec_norm_rs(m.R, m.bo, m.inj, HC, cv_dir + l * N, cv_s + l, cv_on,
                                          strata::kernels::cvec().mode, (const float*) wnn->data, EPS, m.grs, m.xn16,
                                          T, m.cs, m.xn16_lo, ldx, xf16, N);
                    normed = true;
                } else if (wnn && (cf_tok || wni)) {
                    // FUSED_COMBINE (cf_tok: the MoE combine is formed here) and/or HC_FOLD (wni: the next half's inject comes out of it,
                    // into m.inj_nx, which then becomes m.inj): gr_write_norm_rs_tok, with the same write and norm as gr_write_norm_rs
                    // STRATA_PF_FUSED_COMBINE_CHECK=N: on the first N such writes, the unfused pair (moe_combine, gr_write_norm_rs) on
                    // copies first; R, the row scales and the BF16 image must be bit-identical with the fused write's
                    static int cchecks = [] { const char* e = std::getenv("STRATA_PF_FUSED_COMBINE_CHECK"); return e ? std::atoi(e) : 0; }();
                    const bool cchk = cf_tok && cchecks > 0;
                    float *Rc = nullptr, *bc = nullptr, *rsc = nullptr;
                    uint16_t* xc = nullptr;
                    if (cchk) {
                        --cchecks;
                        cudaMalloc(&Rc, (size_t) T * D * 4); cudaMalloc(&bc, (size_t) T * N * 4);
                        cudaMalloc(&rsc, (size_t) T * HC * 4); cudaMalloc(&xc, (size_t) T * ldx * 2);
                        cudaMemsetAsync(xc, 0, (size_t) T * ldx * 2, m.cs);
                        cudaMemcpyAsync(Rc, m.R, (size_t) T * D * 4, cudaMemcpyDeviceToDevice, m.cs);
                        moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, bc, T, m.cs, nullptr, K, N);
                        gr_write_norm_rs(Rc, bc, m.inj, HC, (const float*) wnn->data, EPS, rsc, xc, T, m.cs, nullptr, ldx, xf16, N);
                    }
                    gr_write_norm_rs_tok(m.R, m.bo, cf_tok ? m.Dm : nullptr, cf_tok ? m.slot_dev : nullptr, cf_tok ? m.w : nullptr,
                                         K, m.shared, m.sg, m.inj, HC, (const float*) wnn->data, EPS, m.grs, m.xn16, m.xn16_lo,
                                         ldx, xf16, wni ? (const uint16_t*) wni->data : nullptr, wni ? m.inj_nx : nullptr, T, m.cs, N);
                    combine_pend = false;
                    if (cchk) {
                        std::vector<float> a((size_t) T * D), b((size_t) T * D), ra((size_t) T * HC), rb((size_t) T * HC);
                        std::vector<uint16_t> xa((size_t) T * ldx), xb((size_t) T * ldx);
                        cudaMemcpyAsync(a.data(), m.R, a.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(b.data(), Rc, b.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(ra.data(), m.grs, ra.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(rb.data(), rsc, rb.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(xa.data(), m.xn16, xa.size() * 2, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(xb.data(), xc, xb.size() * 2, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
                        bool x_same = true;   // the rows' D values (the stride's padding is not written)
                        for (int64_t t = 0; t < T && x_same; ++t)
                            x_same = std::memcmp(xa.data() + t * ldx, xb.data() + t * ldx, (size_t) D * 2) == 0;
                        std::fprintf(stderr, "strata: STRATA_PF_FUSED_COMBINE_CHECK layer %lld half %d T %lld: R %s, rs %s, xn16 %s\n",
                                     (long long) l, half, (long long) T,
                                     std::memcmp(a.data(), b.data(), a.size() * 4) ? "DIFFERS" : "identical",
                                     std::memcmp(ra.data(), rb.data(), ra.size() * 4) ? "DIFFERS" : "identical",
                                     x_same ? "identical" : "DIFFERS");
                        cudaFree(Rc); cudaFree(bc); cudaFree(rsc); cudaFree(xc);
                    }
                    if (wni) {
                        static int wchecks = [] { const char* e = std::getenv("STRATA_HC_FOLD_CHECK"); return e ? std::atoi(e) : 0; }();
                        if (wchecks > 0) {
                            --wchecks;
                            // STRATA_HC_FOLD_CHECK: the GEMM's inject over the next half's image (the write's xn16), against the folded one
                            float* ref = nullptr;
                            cudaMalloc(&ref, (size_t) T * HC * 4);
                            if (!bf16_proj(m.gemm, wni, m.xn16, ref, T, half == 0 ? "hc_ffn_inject.weight" : "hc_attn_inject.weight", err, 0,
                                           m.xn16_lo, ldx != D ? ldx : 0, m.cs, xf16)) return false;
                            std::vector<float> a((size_t) T * HC), b((size_t) T * HC);
                            cudaMemcpyAsync(a.data(), m.inj_nx, a.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                            cudaMemcpyAsync(b.data(), ref, b.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                            cudaStreamSynchronize(m.cs);
                            cudaFree(ref);
                            double e2 = 0, r2 = 0, emax = 0;
                            for (size_t i = 0; i < a.size(); ++i) {
                                const double dd = (double) a[i] - b[i];
                                e2 += dd * dd; r2 += (double) b[i] * b[i]; emax = std::max(emax, std::fabs(dd));
                            }
                            std::fprintf(stderr, "strata: STRATA_HC_FOLD_CHECK write layer %lld half %d T %lld: inject rel RMS %.3e, max |diff| %.3e\n",
                                         (long long) l, half, (long long) T, std::sqrt(e2 / std::max(r2, 1e-30)), emax);
                        }
                        std::swap(m.inj, m.inj_nx);
                        inj_ready = true;
                    }
                    normed = true;
                } else if (wnn) {
                    gr_write_norm_rs(m.R, m.bo, m.inj, HC, (const float*) wnn->data, EPS, m.grs, m.xn16, T, m.cs,
                                     m.xn16_lo, ldx, xf16, N);
                    normed = true;
                } else {
                    gr_write(m.R, m.bo, m.inj, HC, T, m.cs, N);
                }
                if (steered && !cv_fused)   // --control-vector-scaled
                    strata::kernels::cvec_apply(m.R, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
                if (grad_rec && half == 1 && l == g.n_layers - 1) {   // STRATA_ROUTER_TRACE_GRAD: the residual after the last layer (control vector
                    // included), the input of the final read; the chunk's gradl was written by this layer's combine
                    grad_rec = false;
                    cudaStreamSynchronize((cudaStream_t) m.cs);
                    std::vector<float> R_h((size_t) T * (size_t) D);
                    cudaMemcpy(R_h.data(), m.R, R_h.size() * sizeof(float), cudaMemcpyDeviceToHost);
                    std::vector<int32_t> pos_h((size_t) T), tok_h((size_t) T);
                    for (int64_t j = 0; j < T; ++j) {
                        pos_h[(size_t) j] = (int32_t) (p0 + j);
                        tok_h[(size_t) j] = (int32_t) tokens[c0 + j];
                    }
                    strata::core::router_trace_gradf(l, pos_h.data(), tok_h.data(), T, N, HC, R_h.data());
                    ++grad_count().recorded;
                }
                if (loop_mat) {   // the looped core: the residual checkpoints the next visit reads (R_anchor, R_mprev, R_m0)
                    if (stp.save_anchor_after) {
                        cudaMemcpyAsync(m.R_anchor, m.R, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToDevice, m.cs);
                    }
                    if (stp.save_mprev_after) {
                        if (pass == 0 && strata::kernels::loop_adapter().cd_omega != 0.0f) {
                            cudaMemcpyAsync(m.R_m0, m.R, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToDevice, m.cs);
                        }
                        if (pass == strata::kernels::loop_adapter().num_passes - 1 &&
                            strata::kernels::loop_adapter().cd_omega != 0.0f) {
                            if (phase == PH_LAYER && lmh.m0 != nullptr &&   // layer-major: pass 1's R_m0 comes back from the host (saved below)
                                cudaMemcpyAsync(m.R_m0, lmh.m0 + (size_t) c0 * D, (size_t) T * D * sizeof(float), cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
                                err = "prefill: the layer-major R_m0 upload failed";
                                return false;
                            }
                            strata::kernels::loop_cd_hidden(m.R, m.R_m0, m.R, strata::kernels::loop_adapter().cd_omega,
                                                            (int) T, m.cs);
                        }
                        if (pfr.on) {   // the pass choice's signal, per row: this pass's exit m_j against its reference (decode's definitions: j = 0 the
                            // entry change |m_0 - anchor| / |m_0|, j >= 1 the pass's change |m_j - m_(j-1)| / |m_j|), before R_mprev takes m_j
                            const float* ref = pass == 0 ? m.R_anchor : m.R_mprev;
                            if (phase == PH_LAYER) {
                                // layer-major: the reference is on the host (under the checkpoint alias R_mprev was the FFN scratch since the visit's
                                // start, and R_anchor was overwritten by the other chunks' passes).  It goes up into R_anchor's place - idle here, the
                                // same window save_anchor_after writes it in (the region's attention half is done) - and R_anchor is not read again
                                // before the next visit that needs it uploads it
                                if (cudaMemcpyAsync(m.R_anchor, (pass == 0 ? lmh.anchor : lmh.mprev) + (size_t) c0 * D, (size_t) T * D * 4,
                                                    cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
                                    err = "prefill: the pass choice's reference upload failed";
                                    return false;
                                }
                                ref = m.R_anchor;
                            }
                            strata::prefill::rows_rel_change(m.R, ref, D, T, m.lo, m.cs);   // (m.lo: the hyper-connection scratch, idle after the write)
                            if (cudaMemcpyAsync(pfr.chg + (size_t) pass * (size_t) pfr.rows + (size_t) c0, m.lo, (size_t) T * 4, cudaMemcpyDeviceToHost, m.cs) != cudaSuccess) {
                                err = "prefill: the pass choice's row changes could not be copied";
                                return false;
                            }
                        }
                        cudaMemcpyAsync(m.R_mprev, m.R, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToDevice, m.cs);
                    }
                }
            }
        }
        if (pfr.on && pfr.decide && !pfr.lm && phase == PH_FULL && !pf_stopped) pf_unit_done(c0, c0 + T, pfr.N);   // a chunk that ran every pass
        if (phase == PH_LAYER) {   // the layer-major pass: the residual goes back (step 1: the norm is recomputed from it, not copied)
            ph(PT_END);
            lm_mark(true);
            struct EndMark { decltype(lm_mark)& f; ~EndMark() { f(false); } } end_mark{lm_mark};
            if (staged) {
                // step 2: R into the slot on cs, then the slot's D2H on the copy stream (after this write)
                const int slot = (int) (ci & 1);
                if (!lm_copy(lmh.stg[slot], m.R, (size_t) T * D * 4, cudaMemcpyDeviceToDevice)) return false;
                if (cudaEventRecord(lm_stage.out[slot], cs) != cudaSuccess ||
                    cudaStreamWaitEvent(lm_stage.s, lm_stage.out[slot], 0) != cudaSuccess) {
                    err = std::string("prefill: the layer-major staging hand-off failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                if (!lm_copy_s(lm_stage.s, lm_at(lmh.R, lmh.Rd, c0, D), lmh.stg[slot], (size_t) T * D * 4, cudaMemcpyDeviceToHost))
                    return false;
            } else if (!lm_copy(lm_at(lmh.R, lmh.Rd, c0, D), m.R, (size_t) T * D * 4, lm_kind(c0, cudaMemcpyDeviceToHost))) {
                return false;
            }
            if (loop_on) {   // the checkpoints this visit saved (save_anchor_before/after, save_mprev_after) go to the host
                const auto& sv = loop_plan[sfrom];
                if ((sv.save_anchor_before || sv.save_anchor_after) &&
                    cudaMemcpyAsync(lmh.anchor + (size_t) c0 * D, m.R_anchor, (size_t) T * D * 4, cudaMemcpyDeviceToHost, m.cs) != cudaSuccess) {
                    err = "prefill: the layer-major R_anchor download failed";
                    return false;
                }
                if (sv.save_mprev_after &&
                    cudaMemcpyAsync(lmh.mprev + (size_t) c0 * D, m.R_mprev, (size_t) T * D * 4, cudaMemcpyDeviceToHost, m.cs) != cudaSuccess) {
                    err = "prefill: the layer-major R_mprev download failed";
                    return false;
                }
                if (sv.save_mprev_after && sv.pass == 0 && lmh.m0 != nullptr &&   // cd: pass 1's R_m0 (written by the loop_mat block above) to the host
                    cudaMemcpyAsync(lmh.m0 + (size_t) c0 * D, m.R_m0, (size_t) T * D * 4, cudaMemcpyDeviceToHost, m.cs) != cudaSuccess) {
                    err = "prefill: the layer-major R_m0 download failed";
                    return false;
                }
            }
            lm_carry[(size_t) ci] = normed ? 1 : 0;   // step 1: the norm itself is recomputed by the next pass, not copied
            return true;
        }
        if (!ple_land()) return false;   // a stage that ends before layer 1: the rows land anyway, the next gather starts
        if (issuer.joinable()) {
            issuer.join();
            stats_.ms_experts_host += iss_ms;
            stats_.experts_streamed += iss_streamed;
            stats_.experts_dma += iss_dma;
        }
        if (cyc_vis_ == nullptr || cyc_vis_->owner_first) stats_.tokens += T;
        core::progress_at("reading the prompt (batched): finishing the chunk from token", p0);
        pt.mark(kPfStart, cs);
        if (cyc_vis_ != nullptr && !cyc_vis_->head) {
            // a cyclic split's visit before the final one: its rows (and the m_prev it relays) to its hand-off, which
            // the next visit's stage reads once this returns (run_cyclic); the stage's taps and its checkpoint part
            // after its last visit of the chunk
            bool ok = cudaMemcpyAsync(cyc_out_, m.R, (size_t) T * D * 4, cudaMemcpyDeviceToHost, m.cs) == cudaSuccess;
            if (ok && cyc_mprev_out_ != nullptr)
                ok = cudaMemcpyAsync(cyc_mprev_out_, m.R_mprev, (size_t) T * D * 4, cudaMemcpyDeviceToHost, m.cs) == cudaSuccess;
            if (!ok || cudaStreamSynchronize(m.cs) != cudaSuccess) {
                err = std::string("prefill: the cyclic layer split's hand-off: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (cyc_vis_->owner_last) {
#if defined(STRATA_HAVE_DFLASH2) && defined(STRATA_PREFILL_TAPS)   // the prompt taps: not ported to this lineage yet (opt-in, does not build)
                if (tap_rows > 0 && on_taps && !on_taps(tap_dev_, tap_rows, p0 + tap_t0, err)) return false;
#endif
                if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
            }
            return true;   // (run_chunk is a lambda: the chunk's rest is the stock hand-off below, which a visit does not take)
        }
        if (next_ != nullptr) {
            // The current hand-off slot was used two chunks ago.
            float* h = m.hand[hand_buf_];
            const int hp = m.hand_pieces;
            if (hp > 0) {
                // STRATA_HANDOFF_PIPE: the pieces' downloads stay queued; the host waits for the chunk's work only (the
                // state on_stage_chunk saves, the error check), the next stage's uploads wait on the pieces' events
                bool ok = cudaEventRecord(m.hand_done[hand_buf_], m.cs) == cudaSuccess;
                for (int i = 0; ok && i < hp; ++i) {
                    int64_t r0 = 0, nr = 0;
                    handoff_piece(T, hp, i, r0, nr);
                    if (nr > 0)
                        ok = cudaMemcpyAsync(h + (size_t) r0 * D, m.R + (size_t) r0 * D, (size_t) nr * D * 4,
                                             cudaMemcpyDeviceToHost, m.cs) == cudaSuccess;
                    ok = ok && cudaEventRecord(m.hand_ev[hand_buf_][i], m.cs) == cudaSuccess;
                }
                if (!ok || cudaEventSynchronize(m.hand_done[hand_buf_]) != cudaSuccess) {
                    err = std::string("prefill: the layer split's hand-off: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            } else if (cudaMemcpyAsync(h, m.R, (size_t) T * D * 4, cudaMemcpyDeviceToHost, m.cs) != cudaSuccess ||
                       cudaStreamSynchronize(m.cs) != cudaSuccess) {
                err = std::string("prefill: the layer split's hand-off: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
#if defined(STRATA_HAVE_DFLASH2) && defined(STRATA_PREFILL_TAPS)   // not ported to this lineage yet (opt-in, does not build)
            // this stage's DFlash2 prompt taps: the landing waits for every tapping stage's rows (a looped adapter only:
            // the stock split keeps its 0.2.23 behaviour)
            if (tap_rows > 0 && on_taps && strata::kernels::loop_adapter().loaded() && !strata::kernels::loop_detector_shared()) {
                if (cudaStreamSynchronize(m.cs) != cudaSuccess) { err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError()); return false; }
                if (!on_taps(tap_dev_, tap_rows, p0 + tap_t0, err)) return false;
            }
#endif
            // Wait only for the DIRECT successor's previous chunk. That successor
            // may already have forwarded its older chunk to later GPUs.
            if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
            if (next_run_.valid() && !next_run_.get()) { err = next_err_; return false; }
            next_err_.clear();
            next_->hand_in_ = h;
            next_->hand_ev_ = hp > 0 ? static_cast<const void*>(m.hand_ev[hand_buf_]) : nullptr;
            next_->hand_pieces_ = hp;
            next_->single_chunk_ = single_chunk;
            next_->pipe_chunked_ = pipe_chunked;
            if (handoff_pipe_worker()) {
                if (!m.hand_worker) m.hand_worker = std::make_unique<HandWorker>();
                next_run_ = m.hand_worker->submit(std::packaged_task<bool()>([this, tokens, c0, T, p0] {
                    const bool r = next_->run_impl(tokens + c0, T, p0, next_err_);
                    (void) cudaGetLastError();   // clear what a thread's end cleared (std::async)
                    return r;
                }));
            } else
            next_run_ = std::async(std::launch::async, strata::core::in_engine(strata::core::t_engine, [this, tokens, c0, T, p0] {
                strata::aux_cpus::pin_current_thread();
                return next_->run_impl(tokens + c0, T, p0, next_err_);
            }));
            hand_buf_ ^= 1;
            return true;   // the last stage reports the chunk (on_chunk)
        }
        if (const char* dump = std::getenv("STRATA_PREFILL_DUMP_R")) {   // debug: the final residuals, every 64th
            cudaStreamSynchronize(m.cs);                                  // position (A/B quality of this path)
            if (std::FILE* f = std::fopen(dump, c0 == 0 ? "wb" : "ab")) {
                std::vector<float> row((size_t) D);
                for (int64_t t = (64 - p0 % 64) % 64; t < T; t += 64) {
                    cudaMemcpy(row.data(), m.R + t * D, (size_t) D * 4, cudaMemcpyDeviceToHost);
                    const int64_t pos = p0 + t;
                    std::fwrite(&pos, sizeof pos, 1, f);
                    std::fwrite(row.data(), 4, row.size(), f);
                }
                std::fclose(f);
            }
        }
        if (const char* dump = std::getenv("STRATA_PREFILL_DUMP_R_ALL")) {
            // S25 (draft-layer distillation data, opt-in): every position's final multi-stream residual as BF16
            // (round-to-nearest-even), rows in position order, appended across chunks and requests: [n][hc*n_embd]
            cudaStreamSynchronize(m.cs);
            if (std::FILE* f = std::fopen(dump, "ab")) {
                constexpr int64_t kRows = 512;
                std::vector<float> rows((size_t) (kRows * D));
                std::vector<uint16_t> out((size_t) (kRows * D));
                for (int64_t t0 = 0; t0 < T; t0 += kRows) {
                    const int64_t nr = std::min<int64_t>(kRows, T - t0);
                    cudaMemcpy(rows.data(), m.R + t0 * D, (size_t) (nr * D) * 4, cudaMemcpyDeviceToHost);
                    for (int64_t i = 0; i < nr * D; ++i) {
                        uint32_t u;
                        std::memcpy(&u, &rows[(size_t) i], 4);
                        if ((u & 0x7fffffffu) > 0x7f800000u) {      // a NaN stays a quiet NaN (bf16_bits.hpp; upstream #2955)
                            out[(size_t) i] = (uint16_t) ((u >> 16) | 64u);
                            continue;
                        }
                        u += 0x7fffu + ((u >> 16) & 1u);
                        out[(size_t) i] = (uint16_t) (u >> 16);
                    }
                    std::fwrite(out.data(), 2, (size_t) (nr * D), f);
                }
                std::fclose(f);
            }
        }
        if (on_chunk || on_stage_chunk || (mj && multi_->on_job)) {
            const auto toc = Clock::now();
            if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
                err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            const auto toc2 = Clock::now();
            if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
            if (mj && multi_->on_job) {
                if (!multi_->on_job((size_t) ci, m.R, T, err)) return false;
            } else if (on_chunk && !on_chunk(m.R, T, p0, err)) {
                return false;
            }
            host_sync_ms += std::chrono::duration<double, std::milli>(toc2 - toc).count();
            host_chunk_ms += ms_since(toc2);
        }
        return true;
    };
    // ---- the chunks.  Default: every chunk through every layer, in order.  Layer-major (STRATA_PREFILL_LAYER_MAJOR=1,
    // opt-in): every chunk's setup, then each layer over all the chunks in order, then every chunk's tail, so a layer's
    // routed experts stream from the SSD once per prompt instead of once per chunk.  The chunks' layer state (GDN, QSA
    // KV and indexer, the PLE history) advances in chunk order within each layer, as it did; only m.R moves through the host.
    // Only the plain path takes it: more than one chunk, this Prefill runs the whole stack, no layer split, no peer or
    // helper, no CPU share, and not the routed-stream walk (stream_all).  With K/V streaming each (layer, chunk) pass stages
    // that layer's prefix [0, p0) as the chunk-major loop does (the earlier chunks of the layer are already appended).
    // Anything else keeps the default.
    static const bool lm_env = [] {
        const char* v = std::getenv("STRATA_PREFILL_LAYER_MAJOR");   // on by default; =0 keeps the chunk-major loop
        return v == nullptr || std::atoi(v) != 0;
    }();
    const bool walk_all = m.ring > STAGE && std::min(C, n) >= stream_all_min() && m.src != nullptr;
    // the CPU share (small chunks' experts on the pool) does not decide it: a layer-major run simply skips the share
    // With the checkpoint alias every prompt is layer-major, a single chunk included: the loan has no chunk-major checkpoints to hold it
    // (checkpoint_alias_on).  Without it the decision is as before.
    const bool alias = checkpoint_alias_on();
    bool lm = lm_env && (n > C || alias) && LB == 0 && LE == g.n_layers && hand_in_ == nullptr && next_ == nullptr && !helped &&
              m.pp == nullptr && !walk_all;
    if (alias && !lm) {   // the loan was sized for the aliased carve: a chunk-major read would write the checkpoints past it
        err = "prefill: the checkpoint alias needs the layer-major path, and this prompt cannot take it (a layer split, a peer or helper "
              "cache, or the routed-stream walk); the loan was sized without the checkpoint's bytes";
        return false;
    }
    // the layer-major pass runs every chunk of a layer before the next layer, so each chunk's residual checkpoints (R_anchor, R_mprev, and R_m0
    // with cd) and its pass-1 record (loop_lm_rec_bytes_per_token) go through pinned host copies, n tokens each.  Their RAM is part of the
    // admission below: a prompt whose copies do not fit is read in shorter segments (Prefill::run), never refused here.
    {   // STRATA_PREFILL_LM_DEBUG=1: every input of the layer-major decision for each read (found why --batch never took it: 21 Nov)
        static const bool lm_dbg = [] { const char* v = std::getenv("STRATA_PREFILL_LM_DEBUG"); return v != nullptr && std::atoi(v) != 0; }();
        if (lm_dbg)
            std::fprintf(stderr, "strata prefill: layer-major decision: n=%lld C=%lld LB=%lld LE=%lld/%lld hand_in=%d next=%d helped=%d pp=%d walk_all=%d env=%d -> %s\n",
                         (long long) n, (long long) C, (long long) LB, (long long) LE, (long long) g.n_layers, hand_in_ != nullptr, next_ != nullptr,
                         (int) helped, m.pp != nullptr, (int) walk_all, (int) lm_env, lm ? "taken" : "not taken");
    }
    if (!lm && lm_env && n > C && hand_in_ == nullptr) {   // a multi-chunk prompt that could have used it: the first condition that failed
        const char* why = LB != 0 || LE != g.n_layers ? "a layer split"
                        : next_ != nullptr ? "a pipeline stage"
                        : helped ? "a helper GPU"
                        : m.pp != nullptr ? "a peer GPU"
                        : "the routed-stream walk (STRATA_PREFILL_STREAM_MIN)";
        std::fprintf(stderr, "strata prefill: layer-major not taken for this prompt (%lld tokens, chunk %lld): %s\n",
                     (long long) n, (long long) C, why);
    }
    if (multi_ != nullptr && !lm) {   // co-prefill needs the layer-major path (nothing has been read yet)
        err = "co-prefill: the layer-major path is not available for this run";
        return false;
    }
    // The expert map for this prompt (STRATA_PREFILL_LM_MAP_AUTO, see LmChoice): the static budget unless the choice is on.
    // Skipped, the map's region is the residuals' room too (lm_dev0 below), so this arm reads as STRATA_PREFILL_LM_MAP_MIB=0.
    // A single-chunk prompt (n <= C, layer-major only under the checkpoint alias) has no later chunk to reuse a layer's streamed experts, so the
    // map is skipped and its room holds the residuals (lm_dev0 below): the same path as STRATA_PREFILL_LM_MAP_MIB=0.  n > C is as before.
    bool lm_map_use = lm_map_budget() > 0 && n > C;
    if (lm && lm_map_use && lm_map_auto_on() && n >= 1024) {
        lm_map_choose(n, t_lm_choice);
        lm_map_use = t_lm_choice.arm == 0;
    }
    uint8_t* lm_dev0 = m.lm_dev;                // the loan's tail for the residuals (Impl::lm_dev, or from the map when skipped)
    uint64_t lm_dev_room = m.lm_dev_bytes;
    if (!lm_map_use && m.lm_map != nullptr && m.lm_dev != nullptr && m.lm_dev >= m.lm_map) {
        lm_dev0 = m.lm_map;                     // carve put the map right before the tail: the tail starts where the map starts
        lm_dev_room = m.lm_dev_bytes + (uint64_t) (m.lm_dev - m.lm_map);
    }
    // The GPU part of the residual state (STRATA_LM_DEVICE=0 keeps it all in pinned RAM): the longest prefix of whole chunks
    // whose state fits the loan's tail (Impl::lm_dev).  A chunk is on the GPU iff its whole range fits; the last chunk may be
    // shorter.  Each array is 256-byte aligned, as carve's takes are.
    static const bool lm_device_env = [] { const char* e = std::getenv("STRATA_LM_DEVICE"); return !(e != nullptr && e[0] == '0' && e[1] == '\0'); }();
    auto lm_gpu_bytes = [&](int64_t t) -> uint64_t {
        auto up = [](uint64_t b) { return (b + 255) & ~(uint64_t) 255; };
        return up((uint64_t) t * D * 4);   // R only: the norm the next layer reads is recomputed from it (step 1)
    };
    // step 2: the two staging slots (one chunk of R each) come first from the same tail, so the device part's room is
    // what is left after them; a tail too small for both keeps the unstaged path and its whole room
    auto up256 = [](uint64_t b) { return (b + 255) & ~(uint64_t) 255; };
    const uint64_t stage_bytes = C > 0 ? 2 * up256((uint64_t) C * D * 4) : 0;
    const bool stage_room = lm && lm_device_env && lm_dev0 != nullptr && C > 0 && lm_dev_room >= stage_bytes;
    int64_t n_dev = 0;
    if (lm_device_env && lm_dev0 != nullptr && lm_dev_room > 0 && C > 0) {
        const uint64_t room = lm_dev_room - (stage_room ? stage_bytes : 0);
        for (int64_t k = (n + C - 1) / C; k > 0; --k) {
            const int64_t t = std::min(k * C, n);
            if (lm_gpu_bytes(t) <= room) { n_dev = t; break; }
        }
    }
    // ---- THE PASS CHOICE of this read (PfRun; docs/OWN_MODE_LEARNER.md 9.14): which conditions refuse it (ONE log line per cause per read; the read
    // then runs every pass, as it always did), the core's state slots, and whether the last run pass's K/V rows are to be kept.
    uint64_t pf_ret_bytes = 0;
    if (strata::kernels::loop_adapter().loaded() && !strata::kernels::loop_detector_shared() && pf_more_env() && pf_skip_env() == PfSkip::kOff)
        std::fprintf(stderr, "prefill: more passes need a confidence signal that prompt segments do not have (STRATA_LOOP_MORE applies to decode; the prompt read keeps its fixed pass count)\n");
    if (strata::kernels::loop_adapter().loaded() && !strata::kernels::loop_detector_shared() && pf_skip_env() != PfSkip::kOff) {
        const auto& la = strata::kernels::loop_adapter();
        if (pf_more_env() && pf_skip_env() == PfSkip::kOn)
            std::fprintf(stderr, "prefill: more passes need a confidence signal that prompt segments do not have (the prompt read takes the skip button only)\n");
        if (pf_skip_token())
            std::fprintf(stderr, "STRATA_LOOP_SKIP=token is a per-row decode rule; the prompt read measures per row and (with on) decides per segment: measure used\n");
        const char* why = nullptr;
        if (multi_ != nullptr) why = "co-prefill (every chunk is a session of its own)";
        else if (cyc_vis_ != nullptr) why = "a cyclic layer split";
        else if (LB != 0 || LE != g.n_layers || hand_in_ != nullptr || next_ != nullptr) why = "a layer split or a pipeline stage";
        else if (m.pp != nullptr) why = "a peer or helper GPU";
        else if (la.cd_omega != 0.0f) why = "LoopCD (its last pass reads the first pass's output)";
        else if (walk_all) why = "the routed-stream walk (STRATA_PREFILL_STREAM_MIN): its expert ring is consumed step by step";
        else if (kv_prefetch) why = "STRATA_KV_PREFETCH (a staged prefetch of a later pass's layer would be left pending)";
        const int NP = la.num_passes;
        if (why == nullptr) {
            const auto plan = strata::kernels::build_loop_schedule(g.n_layers, g.qsa_interval, LB, LE, strata::kernels::loop_detector_shared());
            for (int64_t l = la.core_start; l < la.core_end && why == nullptr; ++l) {
                const bool isq = core::is_qsa_layer(g, l);
                std::vector<int64_t> sl((size_t) NP, -1);
                for (const strata::kernels::LoopStep& st : plan)
                    if (st.layer == l && st.pass < NP && (st.pass == 0 || st.core_step >= 0)) sl[(size_t) st.pass] = isq ? st.qsa_slot : st.gdn_slot;
                for (int p = 0; p < NP && why == nullptr; ++p) {
                    const int64_t v = sl[(size_t) p];
                    if (v < 0 || (isq ? (v < ss_main.qsa_ord0 || v - ss_main.qsa_ord0 >= ss_main.qsa_alloc)
                                      : (v < ss_main.gdn_ord0 || v - ss_main.gdn_ord0 >= ss_main.gdn_alloc)))
                        why = "a later pass's state slot is not allocated";
                }
                if (why != nullptr) break;
                if (isq) {
                    const core::QsaState& a = ss_main.qsa_states[(size_t) sl[0]];
                    for (int p = 1; p < NP; ++p) {
                        const core::QsaState& b = ss_main.qsa_states[(size_t) sl[(size_t) p]];
                        if (a.kv_hybrid != b.kv_hybrid || a.kv_q4 != b.kv_q4 || a.kv_int8 != b.kv_int8 || a.kv_rot != b.kv_rot || b.kv_mode == 2)
                            why = "the K/V formats of a layer's passes differ";
                    }
                    pfr.core_q.push_back(l);
                    pfr.qslot.push_back(sl);
                } else {
                    pfr.core_g.push_back(l);
                    pfr.gslot.push_back(sl);
                }
            }
        }
        if (why != nullptr) {
            std::fprintf(stderr, "strata loop pass choice (prefill): not used for this read of %lld tokens: %s; every pass runs\n", (long long) n, why);
            pfr = PfRun();
        } else {
            pfr.on = true;
            pfr.N = NP;
            pfr.lm = lm;
            pfr.idx_w = s.idx_dim;
            pfr.decide = pf_skip_env() == PfSkip::kOn;
            m.pf_learn.init(pfr.decide, false, NP);
            // layer-major: the rows are kept only when a stop could be taken in this read (the learner is armed and this is not a shadow segment); a
            // chunk-major read keeps one chunk's rows (small), so a decision there is always possible
            pfr.shadow = m.pf_learn.shadow_next();
            pfr.want_retain = pfr.decide && lm && m.pf_learn.armed_skip() && !pfr.shadow;
            pf_ret_bytes = (uint64_t) n * (uint64_t) pfr.core_q.size() * (uint64_t) (2 * KVW + pfr.idx_w) * 4;
            ++m.pf_learn.reads;
        }
    }
    if (lm) {   // the residuals are pinned (they cannot be paged out): refused when they would not leave the memory floor free
        // The pass-1 record of a keeping type (loop_keeps: 4, 6, 7) is not part of the need the tier is asked to give back for (20 GB for a
        // 24k prompt on 12 Dec emptied the expert tier).  It is kept for the first lmh.nrec tokens only, sized from the RAM that is free above
        // the floor after the need (below); a token past it has no record and is routed as type 2.  Every other loop type, and a no-loop run,
        // still count the whole record in the need, as before.
        const uint64_t rec_tok = loop_lm_rec_bytes_per_token();
        const bool spill_rec = rec_tok != 0 && strata::kernels::loop_keeps(strata::kernels::prefill_loop_type());
        // the host part: its R, checkpoints and record; the GPU part's host copies: its checkpoints and its record (the checkpoints and the
        // record of all n tokens are on the host)
        uint64_t need = (uint64_t) layer_major_host_bytes(n - n_dev);
        need += (uint64_t) n_dev * ((uint64_t) D * 4 * (uint64_t) loop_ckpt_host() + rec_tok);
        if (spill_rec) need -= (uint64_t) n * rec_tok;   // the residuals only (layer_major_host_bytes counts n tokens' record, the spill sizes it below)
        const uint64_t floor_bytes = host_floor_bytes();
        auto above_floor = [&](uint64_t available) -> uint64_t { return available > floor_bytes ? available - floor_bytes : 0; };
        auto mem = core::sample_host_memory();
        // no host part (the whole state is on the GPU): nothing is pinned, so there is nothing to admit
        // the RAM tier (--resident-budget-gib) gives back the room its coldest experts hold, then the check is made again.
        // The shortfall: the residuals less what is above the floor, plus the deficit when the available RAM is below the
        // floor itself - need + floor - available - plus a 256 MiB margin; asked again (3 tries at most) while the check
        // still fails: 20 Oct, one give-back of 3.13 GiB left "need 1.7 GiB, 1.7 GiB available" and the prompt went chunk-major.
        uint64_t given = 0;
        const uint64_t avail_before = mem ? mem->available : 0;
        // the most the tier can still give back (set_ram_give_back_room; unknown = no bound, as before), less what the asks below return
        // Bounded whenever a loop is loaded (its residual copies and, for the non-keeping types, the whole record are in the need; a keeping
        // type's record is never asked of the tier, see spill_rec): a no-loop run asks as it always did (its need is R alone)
        const uint64_t room_start = g_ram_give_back_room && loop_lm_rec_bytes_per_token() != 0 ? g_ram_give_back_room() : UINT64_MAX;
        uint64_t room_left = room_start;
        bool room_short = false;   // the first ask was not made: the tier cannot cover the need even with everything it has
        double ask_scale = 1.0;    // asked / became available, from the previous ask (1 until one is measured)
        uint64_t last_ask = 0, last_got = 0;
        int asks = 0;
        for (int attempt = 0; attempt < 6 && need > 0 && mem && g_ram_give_back &&
                              !core::conversation_memory_admit(mem->available, need, floor_bytes); ++attempt) {
            const uint64_t above = above_floor(mem->available);
            const uint64_t deficit = mem->available < floor_bytes ? floor_bytes - mem->available : 0;
            // what the give-back must return for the check to pass: the need above what is free, plus the deficit below the floor.  A need the
            // tier cannot meet even with all of its room is not asked for at all: the tier would give up its experts for a prompt that is
            // refused anyway (a looped 24k prompt's pass-1 record is ~20 GB).  The prompt then takes the shorter-segment or chunk-major path
            const uint64_t short_by = (need > above ? need - above : 0) + deficit;
            if (short_by > room_left) { room_short = attempt == 0; break; }
            // the margin on top is the measured one (set by the serve loop from the largest one-request drop in available RAM),
            // not a fixed 1 GiB; 20 Oct: a fixed 256 MiB left a 45k prompt 0.1 GiB short when another program took part of
            // what was freed, which is why the margin is measured and learned rather than guessed.  Added on the first
            // attempt only: a retry asks for what is still short, the margin is not added again on every try.  Never past the room
            // 12 Dec: a 13.6k-token prompt was 0.02 GiB short after the tier gave back 0.76 GiB, of which only half showed as available
            // (whole huge pages, cgroup accounting).  What the last ask returned against what became available is the loss of this box
            // right now; the retry asks for the shortfall scaled by it, so a rounding loss is asked for, not left short.
            const uint64_t ask = std::min(room_left, (uint64_t) ((double) short_by * ask_scale) + (attempt == 0 ? ram_margin_bytes() : 0));
            const uint64_t avail_pre = mem->available;
            const uint64_t got = g_ram_give_back(ask);
            last_ask = ask; last_got = got; ++asks;
            if (got == 0) break;
            given += got;
            room_left = got < room_left ? room_left - got : 0;
            mem = core::sample_host_memory();
            const uint64_t freed = mem && mem->available > avail_pre ? mem->available - avail_pre : 0;
            if (freed == 0) break;   // what the tier returns does not show as available: more asks would only empty it
            if (got > freed) ask_scale = (double) got / (double) freed;
        }
        if (asks > 0 && need > 0 && mem && !core::conversation_memory_admit(mem->available, need, floor_bytes))   // the tier is the reason when it had no more to give
            std::fprintf(stderr, "strata prefill: the RAM tier could not cover the layer-major state: %d ask(s), the last asked %.3f GiB and got %.3f GiB "
                                 "(gave back %.3f GiB in all, %.3f GiB of room left, available %.3f GiB, need %.3f GiB above the floor)\n",
                         asks, last_ask / 1073741824.0, last_got / 1073741824.0, given / 1073741824.0, room_start == UINT64_MAX ? -1.0 : room_left / 1073741824.0,
                         mem->available / 1073741824.0, need / 1073741824.0);
        if (room_short)   // said once: the admission below refuses the read (the segment or chunk-major path), and the tier keeps its experts
            std::fprintf(stderr, "strata prefill: the RAM tier is not asked to give back for this prompt (%lld tokens, chunk %lld): its "
                                 "layer-major state needs %.1f GiB beyond what is free, and the tier can give back at most %.1f GiB\n",
                         (long long) n, (long long) C, need / 1073741824.0, room_start / 1073741824.0);
        if (given > 0)   // the reading before and after (and its source) show whether the given-back RAM became available
            std::fprintf(stderr, "strata prefill: the RAM tier gave back %.2f GiB to the prompt's layer-major state (available %.2f -> "
                                 "%.2f GiB, %s)\n", given / 1073741824.0, avail_before / 1073741824.0,
                         mem ? mem->available / 1073741824.0 : 0.0, mem ? core::memory_source_name(mem->source) : "?");
        // the pass choice's kept K/V rows (pfr.want_retain): counted in the need only when they fit with it; otherwise this read runs every pass
        // (never a shorter segment or a refused read because of them: the read is as it was without the pass choice)
        if (pfr.want_retain) {
            if (!mem || core::conversation_memory_admit(mem->available, need + pf_ret_bytes, floor_bytes)) {
                need += pf_ret_bytes;
                pfr.retain = true;
            } else {
                std::fprintf(stderr, "strata loop pass choice (prefill): not used for this read of %lld tokens: its kept K/V rows need %.2f GiB of pinned RAM "
                                     "beyond the layer-major state and %.2f GiB are free above the floor; every pass runs\n", (long long) n,
                             pf_ret_bytes / 1073741824.0, above_floor(mem->available) / 1073741824.0 - need / 1073741824.0);
            }
        }
        if (need > 0 && mem && !core::conversation_memory_admit(mem->available, need, floor_bytes)) {
            std::fprintf(stderr, "strata prefill: layer-major not taken for this prompt (%lld tokens, chunk %lld): its residuals need "
                                 "%.1f GiB of pinned RAM, %.1f GiB available above the %.1f GiB floor\n", (long long) n, (long long) C,
                         need / 1073741824.0, above_floor(mem->available) / 1073741824.0, floor_bytes / 1073741824.0);
            if (m.lm_seg_probe) {   // a segmented read: a shorter segment, not the chunk-major loop
                m.lm_ram_short = true;
                err = "prefill: the layer-major state of this segment does not fit the pinned RAM";
                return false;
            }
            if (alias) {   // never the chunk-major read under the alias (the loan has no room for its checkpoints)
                err = "prefill: the layer-major state does not fit the pinned RAM, and the checkpoint alias forbids the chunk-major read";
                return false;
            }
            lm = false;
        }
        // the record's token count (nrec): every token when the record is not kept or fits; a keeping type takes the RAM that is free above
        // the floor and the need, less the measured margin, in whole tokens.  No measurement (no sample): no record, so every token is type 2.
        // Nothing is asked of the tier for it.  The tokens past nrec are routed as type 2 by the same pipeline (the -1 picks, see LmHost).
        lmh.loop_rec = rec_tok != 0;
        lmh.nrec = (int64_t) n;
        if (spill_rec) {
            uint64_t free_above = 0;
            if (mem) {
                const uint64_t ab = above_floor(mem->available);
                free_above = ab > need ? ab - need : 0;
                const uint64_t mg = ram_margin_bytes();
                free_above = free_above > mg ? free_above - mg : 0;
            }
            lmh.nrec = (int64_t) std::min<uint64_t>((uint64_t) n, free_above / rec_tok);
            if (lmh.nrec < (int64_t) n)
                std::fprintf(stderr, "strata prefill: the pass-1 record of loop type %d is kept for %lld of %lld tokens (%.2f GiB free above the "
                                     "floor after the residuals): the other tokens keep no record and their later pass is routed as type 2\n",
                             strata::kernels::prefill_loop_type(), (long long) lmh.nrec, (long long) n, free_above / 1073741824.0);
        }
    }
    if (lm) {
        // the GPU part: carved from the loan's tail in the order R, grs, xn, xnlo (never freed here: the loan owns it)
        lmh.n_dev = n_dev;
        // step 2: the copy stream and its events (before the carve: the staging slots are taken only if all of them exist)
        bool stg_ok = stage_room && n_dev < n && cudaStreamCreateWithFlags(&lm_stage.s, cudaStreamNonBlocking) == cudaSuccess;
        if (stg_ok) {
            for (cudaEvent_t* e : {&lm_stage.in[0], &lm_stage.in[1], &lm_stage.out[0], &lm_stage.out[1], &lm_stage.ready, &lm_stage.done})
                if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) { stg_ok = false; break; }
        }
        if (!stg_ok) (void) cudaGetLastError();
        lm_stage_on = stg_ok;
        uint8_t* p = lm_dev0;
        auto take = [&](uint64_t bytes) -> void* {
            void* q = p;
            p += (bytes + 255) & ~(uint64_t) 255;
            return q;
        };
        if (lm_stage_on) {
            lmh.stg[0] = (float*) take((uint64_t) C * D * 4);
            lmh.stg[1] = (float*) take((uint64_t) C * D * 4);
        }
        if (n_dev > 0) {
            lmh.Rd = (float*) take((uint64_t) n_dev * D * 4);
        }
        // the host part: tokens [n_dev, n) (a zero-size part is not allocated)
        const size_t nh = (size_t) (n - n_dev);
        auto host_arr = [&](void** pp, size_t bytes) { return bytes == 0 || cudaHostAlloc(pp, bytes, cudaHostAllocDefault) == cudaSuccess; };
        float** const host_ck[3] = {&lmh.anchor, &lmh.mprev, &lmh.m0};   // loop_ckpt_host()'s list: n tokens each, as the admission counted
        bool ok = host_arr((void**) &lmh.R, nh * D * 4);   // R only (step 1: the next layer's norm is recomputed)
        for (int i = 0; ok && i < loop_ckpt_host(); ++i) ok = host_arr((void**) host_ck[i], (size_t) n * D * 4);
        // the pass-1 record: [core layer][nrec] picks and substitute bits, and [core layer][nrec][10][N] real outputs for the keeping types
        // (nrec = n unless the admission kept fewer tokens' record; a zero-size array is not allocated, so lmh.loop_rec is the flag)
        if (ok && lmh.loop_rec) {
            const size_t cores = (size_t) strata::kernels::loop_adapter().core_len(), nn = (size_t) lmh.nrec, kk = (size_t) strata::kernels::loop_adapter().k;
            ok = host_arr((void**) &lmh.orig_h, cores * nn * kk * sizeof(int32_t)) &&
                 host_arr((void**) &lmh.sub_h, cores * nn * sizeof(uint16_t)) &&
                 (!strata::kernels::loop_keeps(strata::kernels::prefill_loop_type()) ||
                  host_arr((void**) &lmh.rec_h, cores * nn * kk * (size_t) N * sizeof(uint16_t)));
        }
        ok = ok && cudaEventCreateWithFlags(&lmh.ev, cudaEventDisableTiming) == cudaSuccess;
        if (!ok) {   // no pinned RAM for the residuals: the default path (nothing has run yet)
            (void) cudaGetLastError();
            std::fprintf(stderr, "strata prefill: layer-major not taken for this prompt (%lld tokens, chunk %lld): pinned host memory "
                                 "for the residuals not available\n", (long long) n, (long long) C);
            if (m.lm_seg_probe) {
                m.lm_ram_short = true;
                err = "prefill: the layer-major state of this segment could not be pinned";
                return false;
            }
            if (alias) {   // never the chunk-major read under the alias (the loan has no room for its checkpoints)
                err = "prefill: the layer-major residuals could not be pinned, and the checkpoint alias forbids the chunk-major read";
                return false;
            }
            lm = false;
        }
        if (!lm) lm_stage_on = false;
        if (lm)
            std::fprintf(stderr, "strata prefill: layer-major state: %lld of %lld tokens on the GPU (%.0f MiB of the loan), the rest in "
                                 "pinned RAM\n", (long long) n_dev, (long long) n, lm_gpu_bytes(n_dev) / 1048576.0);
    }
    const char* lm_map_src = "none";
    if (!lm) t_lm_choice.active = false;   // the prompt is not layer-major after all: nothing to learn from it
    if (lm) {
        if (lm_map_use && m.lm_map != nullptr) {
            // the expert map from the borrowed loan (carve): its bytes are the loan's, so it is not cudaFree'd here
            lmh.map = m.lm_map;
            lmh.map_shared = true;
            lm_cap = (size_t) m.lm_map_bytes;
            lm_map_src = "borrowed";
        } else if (const size_t budget = lm_map_use ? (size_t) lm_map_budget() : 0; budget != 0) {
            // the expert map: as much of the device as the first try gets (a layer's experts that do not fit stream as before),
            // sized from STRATA_PREFILL_LM_MAP_MIB (=0: no map at all - it used to mean a fixed 700 MiB cudaMalloc here instead)
            for (const size_t want : {budget, std::min(budget, (size_t) 256 << 20)}) {
                if (cudaMalloc((void**) &lmh.map, want) == cudaSuccess) {
                    lm_cap = want;
                    lm_map_src = "cudaMalloc";
                    break;
                }
                (void) cudaGetLastError();
            }
        }
        lm_off.assign((size_t) g.n_expert, -1);
        lm_seen.assign((size_t) g.n_expert, 0);
        lm_steps.assign((size_t) n * strata::kernels::kStepCount, 0);
        lm_carry.assign((size_t) ((n + C - 1) / C), 0);
        lm_sync.s = m.cs;
        lm_skip_cpu_share = true;   // the chunks below run without the CPU share (it would hold the pool per chunk)
        if (t_lm_choice.active)
            std::fprintf(stderr, "strata prefill: layer-major map %s for %lld tokens (bucket %d: with %.2f ms/tok over %lld, "
                                 "without %.2f over %lld)\n", lm_map_use ? "on" : "off", (long long) n, t_lm_choice.bucket,
                         t_lm_choice.mean[0], (long long) t_lm_choice.cnt[0], t_lm_choice.mean[1], (long long) t_lm_choice.cnt[1]);
    }
    if (pfr.on) {   // the pass choice's buffers, now that the read's path is final (layer-major, or chunk-major after an admission that fell back)
        pfr.lm = lm;
        pfr.rows = n;
        pfr.krun = pfr.N;
        pfr.k_read.assign((size_t) pfr.N + 1, 0);
        const size_t chg_bytes = (size_t) pfr.N * (size_t) n * sizeof(float);
        bool ok = cudaHostAlloc((void**) &pfr.chg, chg_bytes, cudaHostAllocDefault) == cudaSuccess;
        if (ok) std::memset(pfr.chg, 0xFF, chg_bytes);   // all NaN: "not measured"
        if (ok && pfr.decide) {
            if (!lm) pfr.retain = true;   // chunk-major: one chunk's rows, a decision is always possible
            if (pfr.retain) {
                pfr.ret_rows = lm ? n : C;
                const size_t bytes = (size_t) pfr.core_q.size() * (size_t) pfr.ret_rows * (size_t) (2 * KVW + pfr.idx_w) * sizeof(float);
                if (bytes > 0 && cudaHostAlloc((void**) &pfr.ret, bytes, cudaHostAllocDefault) != cudaSuccess) {
                    (void) cudaGetLastError();
                    pfr.ret = nullptr;
                    pfr.retain = false;
                    std::fprintf(stderr, "strata loop pass choice (prefill): the kept K/V rows of this read (%.2f GiB) could not be pinned; every pass runs\n",
                                 bytes / 1073741824.0);
                }
            }
        }
        if (!ok) {
            (void) cudaGetLastError();
            std::fprintf(stderr, "strata loop pass choice (prefill): the row-change buffer could not be pinned; every pass runs and nothing is measured\n");
            const bool keep_q = false; (void) keep_q;
            if (pfr.chg) { cudaFreeHost(pfr.chg); pfr.chg = nullptr; }
            pfr = PfRun();
        } else {
            std::fprintf(stderr, "strata loop pass choice (prefill): %s read of %lld tokens, %d passes: %s; entry threshold %s (%zu of %zu units measured), "
                                 "this unit is %sa shadow, K/V rows kept for a stop: %s\n",
                         lm ? "layer-major (one decision per segment)" : "chunk-major (one decision per chunk)", (long long) n, pfr.N,
                         pfr.decide ? "skip on" : "measure only", m.pf_learn.armed_skip() ? "armed" : "not armed", m.pf_learn.pairs.size(), kPfMinUnits,
                         pfr.shadow ? "" : "not ", pfr.retain ? "yes" : "no");
        }
    }
    const int64_t streamed0 = stats_.experts_streamed;
    if (!lm) {
        for (int64_t c0 = 0; c0 < n; c0 += C) {
            if (should_stop && should_stop()) { err = "cancelled"; return false; }
            // the first stage: end the run before this chunk (every chunk before it is handed on; the caller's drain
            // waits for the later stages to read them)
            if (c0 > 0 && hand_in_ == nullptr && stop_at_chunk && stop_at_chunk()) {
                stopped_at_ = c0;
                break;
            }
            if (!run_chunk(c0, PH_FULL, 0)) return false;
        }
    } else {
        int64_t nch = 0;   // the chunks set up (a stop before one ends the run before it, as in the default)
        for (int64_t c0 = 0; c0 < n; c0 += C, ++nch) {
            if (should_stop && should_stop()) { err = "cancelled"; return false; }
            if (c0 > 0 && stop_at_chunk && stop_at_chunk()) {
                stopped_at_ = c0;
                break;
            }
            if (!run_chunk(c0, PH_SETUP, 0)) return false;
        }
        if (lm_stage_on) {   // step 2: the SETUP passes' residual writes (on cs) land before the copy stream reads them
            if (cudaEventRecord(lm_stage.ready, cs) != cudaSuccess || cudaStreamWaitEvent(lm_stage.s, lm_stage.ready, 0) != cudaSuccess) {
                err = std::string("prefill: the layer-major copy stream's start failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        lm_on = true;
        // the plan's steps: one per layer, or under a loop adapter the core's extra passes and the coda (the same plan run_chunk builds)
        const auto lm_plan = strata::kernels::build_loop_schedule(g.n_layers, g.qsa_interval, LB, LE, strata::kernels::loop_detector_shared());
        const int64_t lm_nsteps = (int64_t) lm_plan.size();
        bool pf_lm_stopped = false;
        for (int64_t l = 0; l < lm_nsteps; ++l) {
            if (should_stop && should_stop()) { err = "cancelled"; return false; }
            // the pass choice, layer-major (PfRun): the walk is pass p over every chunk of the segment, then pass p + 1; between the two walks the
            // host decides, once per segment, from the segment's rows' changes whether the later passes run.  A stop fills the state of the passes
            // not run (K/V rows and indexer per chunk in order, GDN state per layer) and continues at the first step after them.
            if (pfr.on && pfr.decide && pfr.lm && lm_plan[(size_t) l].pass >= 1 && lm_plan[(size_t) l].run_workspace_entry) {
                const int p = lm_plan[(size_t) l].pass;
                const int cut = pf_cut(p, 0, n);
                if (cut < 0) return false;
                if (cut == 1) {
                    for (int64_t ci = 0; ci < nch; ++ci)
                        if (!pf_fill_chunk(ci * C, p - 1, p)) return false;
                    if (!pf_fill_gdn(p - 1, p)) return false;
                    pfr.krun = p;
                    pf_lm_stopped = true;
                    int64_t j = l;
                    while (j < lm_nsteps && lm_plan[(size_t) j].pass >= 1) ++j;
                    l = j - 1;
                    continue;
                }
            }
            // the previous layer's last reads of the map are done before this layer's first writes into it
            cudaStreamWaitEvent(m.copy, lmh.ev, 0);
            std::fill(lm_off.begin(), lm_off.end(), (int64_t) -1);
            std::fill(lm_seen.begin(), lm_seen.end(), (char) 0);
            lm_used = 0;
            for (int64_t ci = 0; ci < nch; ++ci) {
                if (!run_chunk(ci * C, PH_LAYER, l)) return false;
                // the serve's progress moves with the passes (the chunks report only at the tail): the share of the chunk-layer
                // steps done, as tokens - after every chunk, so the Monitor's line moves without long steps
                if (g_on_layer_pass) g_on_layer_pass(pos0 + n * (l * nch + ci + 1) / (lm_nsteps * nch), std::min<int64_t>(l, g.n_layers - 1));
            }
            if (cudaEventRecord(lmh.ev, cs) != cudaSuccess) {
                err = std::string("prefill: the layer-major layer event: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (lm_stage_on) {   // step 2: every D2H of this layer is done before the next layer (or TAIL) reads the host state
                if (cudaEventRecord(lm_stage.done, lm_stage.s) != cudaSuccess || cudaStreamWaitEvent(cs, lm_stage.done, 0) != cudaSuccess) {
                    err = std::string("prefill: the layer-major copy stream's layer event failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            }
        }
        lm_on = false;
        if (pfr.on && pfr.decide && pfr.lm) {   // the segment is one unit: the learner takes its summaries (the row changes are on the host after this wait)
            if (cudaStreamSynchronize(cs) != cudaSuccess) {
                err = std::string("prefill: the pass choice's wait: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            pf_unit_done(0, n, pf_lm_stopped ? pfr.krun : pfr.N);
        }
        {
            // the chunks report now, after every layer read every chunk: the caller's mid-run checkpoints would save the state
            // of the whole run under a chunk's tokens (reporting_after_layers tells it; reset however the loop ends)
            struct AfterLayers {
                AfterLayers() { t_reporting_after_layers = true; }
                ~AfterLayers() { t_reporting_after_layers = false; }
            } after_layers;
            for (int64_t ci = 0; ci < nch; ++ci)
                if (!run_chunk(ci * C, PH_TAIL, 0)) return false;
        }
        std::fprintf(stderr, "strata prefill: layer-major: %lld chunks, %lld layers, %lld experts streamed (%lld streamed twice), %lld reused from "
                             "the layer map (%.0f MB, %s)\n", (long long) nch, (long long) g.n_layers,
                     (long long) (stats_.experts_streamed - streamed0), (long long) lm_twice, (long long) lm_reused, lm_cap / 1048576.0,
                     lm_map_src);
        // the residual traffic of the passes (copy-in at a pass's start, copy-out at its end), timed by its CUDA events
        double copy_ms = 0;
        if (!lm_copy_ev.empty() && lm_copy_ev.back().second != nullptr) cudaEventSynchronize(lm_copy_ev.back().second);
        for (auto& pr : lm_copy_ev) {
            float t = 0;
            if (pr.second != nullptr && cudaEventElapsedTime(&t, pr.first, pr.second) == cudaSuccess) copy_ms += t;
            cudaEventDestroy(pr.first);
            if (pr.second != nullptr) cudaEventDestroy(pr.second);
        }
        lm_copy_ev.clear();
        if (phase_timers)
            std::fprintf(stderr, "strata prefill: layer-major residual traffic: %.1f GB host<->device and %.1f GB on the device in %.1f s of "
                                 "copies on the compute stream\n", (double) lm_copy_bytes / 1e9, (double) lm_dev_copy_bytes / 1e9, copy_ms / 1000.0);
        if (phase_timers && ph_t.passes > 0 && !ph_t.marks.empty()) {
            // one stream: the last mark (a pass's end) completes after all the others, so one sync reads every interval
            cudaEventSynchronize(ph_t.pool[ph_t.marks.back().second]);
            double ms[PT_SHARED + 1] = {};
            for (size_t i = 0; i + 1 < ph_t.marks.size(); ++i) {
                const int cat = ph_t.marks[i].first;
                float t = 0;
                if (cat >= 0 && cudaEventElapsedTime(&t, ph_t.pool[ph_t.marks[i].second], ph_t.pool[ph_t.marks[i + 1].second]) == cudaSuccess)
                    ms[cat] += t;
            }
            // STRATA_PROMPT_LOOKAHEAD_IO=1 only: the prompt's blobs taken from the read-ahead's stage buffers, and those read
            std::string ra_note;
            if (prompt_lookahead_io()) {
                if (auto* fs = dynamic_cast<core::FileExpertSource*>(m.src); fs != nullptr)
                    ra_note = "; prompt read-ahead: " + std::to_string((unsigned long long) fs->prompt_ra_hits()) + " taken, " +
                              std::to_string((unsigned long long) fs->prompt_ra_misses()) + " read";
            }
            std::fprintf(stderr, "strata prefill: layer-major compute: attn %.2f s, gdn %.2f s, router %.2f s, expert-wait %.2f s, "
                                 "experts %.2f s, shared %.2f s, other %.2f s (passes %lld); copy issuer waited: ring full %.2f s, "
                                 "host staging %.2f s; layer-major staging: the launching thread waited %.2f s on host staging "
                                 "(%lld staged, %lld DMA, %lld resident or reused)%s\n",
                         ms[PT_ATTN] / 1000.0, ms[PT_GDN] / 1000.0, ms[PT_ROUTER] / 1000.0, ms[PT_WAIT] / 1000.0,
                         ms[PT_EXPERTS] / 1000.0, ms[PT_SHARED] / 1000.0, ms[PT_OTHER] / 1000.0, (long long) ph_t.passes,
                         iss_ring_us.load() / 1e6, iss_stage_us.load() / 1e6, iss_lm_stage_us.load() / 1e6,
                         (long long) lm_staged_n.load(), (long long) lm_dma_n.load(), (long long) lm_skip_n.load(), ra_note.c_str());
        }
    }
    // Do not drain the successor here. This is the overlap: an intermediate
    // stage can return while later GPUs are still processing the previous chunk.
    if (multi_ != nullptr) {
        for (size_t j = 0; j < multi_->ss.size(); ++j) {
            multi_->ss[j]->ple_prev[0] = multi_->prev_out[j][0];
            multi_->ss[j]->ple_prev[1] = multi_->prev_out[j][1];
        }
    } else {
        if (cyc_vis_ == nullptr || cyc_vis_->owner_first) {   // (a cyclic stage's later visits read the same tokens again)
            ss.ple_prev[0] = prev[0];
            ss.ple_prev[1] = prev[1];
        }
    }
    if (std::getenv("STRATA_DBG_NAN") != nullptr) {   // debug: the state the prompt leaves for the token path
        cudaStreamSynchronize(m.cs);
        auto bad = [&](const float* d, int64_t n) {
            std::vector<float> h((size_t) n);
            cudaMemcpy(h.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost);
            int64_t c = 0;
            double mx = 0;
            for (float v : h) { c += !std::isfinite(v); if (std::isfinite(v)) mx = std::max(mx, (double) std::fabs(v)); }
            std::fprintf(stderr, " %lld non-finite (max |x| %.3g)", (long long) c, mx);
        };
        const int64_t last = (n - 1) % C;
        std::fprintf(stderr, "strata dbg: prompt end: last residual row");
        bad(m.R + last * D, D);
        if (ss.ple.ready()) { std::fprintf(stderr, "; PLE history"); bad(ss.ple.hist, (int64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM); }
        std::fprintf(stderr, "; GDN state 0");
        bad(ss.gdn_state, 64 * 1024);
        std::fprintf(stderr, "\n");
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    // (PR #121) an expert copy that failed on the copy stream surfaces here, not in the next request
    if (const cudaError_t cst = cudaStreamSynchronize(m.copy); cst != cudaSuccess) {
        err = std::string("prefill: expert copy stream: ") + cudaGetErrorString(cst);
        return false;
    }
    if (const int cb = copy_bad.load(); cb != 0) {
        err = std::string("prefill: an expert copy call failed: ") + cudaGetErrorString((cudaError_t) cb) + " (the prompt's experts are not trusted: the request stops)";
        return false;
    }
    if (kv_prefetch) {
        if (const cudaError_t cst = cudaStreamSynchronize(m.kv_copy); cst != cudaSuccess) {
            err = std::string("prefill: KV prefetch stream: ") + cudaGetErrorString(cst);
            return false;
        }
        std::fprintf(stderr, "strata KV prefetch: %lld layer prefixes, single existing staging pool\n",
                     (long long) kv_prefetches);
    }
    stats_.ms_total += ms_since(t_start);
    {
        static const bool f16_range = std::getenv("STRATA_F16_RANGE") != nullptr;
        float xm = 0.0f, wy[2] = {0.0f, 0.0f}; unsigned long long xo = 0, wyo[2] = {0, 0};
        if (f16_range && f16_range_read(xm, xo, true) && gemm_f16_range_read(wy, wyo, true))
            std::fprintf(stderr, "strata f16 range: %lld tokens: activation images max |x| %.1f (%llu beyond 65504 or NaN), "
                                 "BF16 weights max |w| %.3f (%llu), FP16 GEMM outputs max |y| %.1f (%llu not finite)\n",
                         (long long) n, xm, xo, wy[0], wyo[0], wy[1], wyo[1]);
    }
    if (pt.on) {
        pt.fold();
        double total = 0.0;
        for (double v : pt.ms) total += v;
        last_wait_ = {pt.ms[kPfWaitCopy], total};
    }
    if (pt.on && pt_print) {
        double total = 0.0;
        for (double v : pt.ms) total += v;
        std::string line;
        char b[96];
        for (int i = 0; i < kPfCount; ++i) {
            if (pt.ms[i] <= 0.0) continue;
            std::snprintf(b, sizeof b, " %s %.0f (%.1f%%)", kPfNames[i], pt.ms[i], total > 0 ? 100.0 * pt.ms[i] / total : 0.0);
            line += b;
        }
        std::fprintf(stderr, "strata prefill timing: %lld tokens, GPU timeline %.0f ms, wall %.0f ms, host staging %.0f ms:%s\n",
                     (long long) n, total, ms_since(t_start), stats_.ms_experts_host, line.c_str());
        std::fprintf(stderr, "strata prefill timing: host: chunk setup (PLE rows, the expert stream plan) %.0f ms, "
                             "waiting for each chunk %.0f ms, after each chunk (the draft layer, progress) %.0f ms, "
                             "PLE %.0f ms\n", host_setup_ms, host_sync_ms, host_chunk_ms, stats_.ms_ple);
        if (pe.on) {
            int pd = 0; cudaGetDevice(&pd); cudaSetDevice(pe.dev); cudaStreamSynchronize(m.pp->s); pe.fold(); cudaSetDevice(pd);
            std::string pl;
            for (int i = 0; i < kPeCount; ++i) {
                std::snprintf(b, sizeof b, " %s %.0f", kPeNames[i], pe.ms[i]);
                pl += b;
            }
            std::fprintf(stderr, "strata prefill timing (peer GPU, ms):%s; MoE layers %lld, rows/layer %.0f of %lld cap, experts/layer %.0f, "
                                 "over the cap %lld\n", pl.c_str(), (long long) m.pp->layers,
                         m.pp->layers ? (double) m.pp->rows / m.pp->layers : 0.0, (long long) m.pp->cap_rows,
                         m.pp->layers ? (double) m.pp->experts / m.pp->layers : 0.0, (long long) m.pp->over_cap);
            if (m.pp->ps_frac > 0.0)
                std::fprintf(stderr, "strata prefill timing: peer-streamed experts %lld (%.0f per MoE layer)\n",
                             (long long) m.pp->ps_experts, m.pp->layers ? (double) m.pp->ps_experts / m.pp->layers : 0.0);
        }
    }
    if (std::getenv("STRATA_STATE_HASH_GDN") != nullptr) {   // debug: the GDN states as the prompt path leaves them
        cudaStreamSynchronize(m.cs);
        std::vector<uint8_t> b((size_t) gdn_floats * 4);
        std::string line;
        char h[8];
        for (int64_t i = 0; i < ss.gdn_alloc; ++i) {
            cudaMemcpy(b.data(), ss.gdn_state + (size_t) i * gdn_floats, b.size(), cudaMemcpyDeviceToHost);
            uint64_t x = 1469598103934665603ull;
            for (uint8_t c : b) x = (x ^ c) * 1099511628211ull;
            std::snprintf(h, sizeof(h), "%04llx ", (unsigned long long) (x & 0xffff));
            line += h;
        }
        std::fprintf(stderr, "strata prefill: GDN_HASH %s\n", line.c_str());
    }
    if (pfr.on && pfr.chg != nullptr) {   // the pass choice's report (the device is synchronised above): the rows' changes, and what was decided
        for (int j = 0; j < pfr.N; ++j) {
            char what[96];
            if (j == 0) std::snprintf(what, sizeof what, "pass 1 exit against the loop's entry |m0 - anchor| / |m0|");
            else std::snprintf(what, sizeof what, "pass %d exit against pass %d |m%d - m%d| / |m%d|", j + 1, j, j, j - 1, j);
            pf_print_rows(what, pfr.chg + (size_t) j * (size_t) pfr.rows, pfr.rows);
        }
        if (pfr.decide) {
            const PfLearn& L = m.pf_learn;
            std::fprintf(stderr, "strata loop pass choice (prefill): this read %llu unit(s) (%s); units by passes run:", pfr.units_read, pfr.lm ? "segments" : "chunks");
            for (size_t k = 1; k < pfr.k_read.size(); ++k) std::fprintf(stderr, " %zu:%llu", k, pfr.k_read[k]);
            std::fprintf(stderr, "; since the start: %llu units, by passes run:", L.units);
            for (size_t k = 1; k < L.k_hist.size(); ++k) std::fprintf(stderr, " %zu:%llu", k, L.k_hist[k]);
            std::fprintf(stderr, "; the entry rule would have skipped %llu, shadow checks %llu (%llu above the bound), bound tightened %llu times\n",
                         L.below_theta, L.shadow_would, L.shadow_viol, L.tightened);
        }
    }
    sa.report();   // STRATA_PREFILL_STANDIN only
    m.lrec.report();   // --loop-adapter: the loop types' pass-1 counters (cumulative; nothing when the adapter is off)
    return true;
}

void Prefill::set_cyclic(const std::vector<Prefill*>& paths, const std::vector<int64_t>& stage_begin,
                         const core::ModelGeometry& g) {
    std::shared_ptr<Cyc> cy;
    if (!paths.empty()) {
        cy = std::make_shared<Cyc>();
        cy->paths = paths;
        cy->visits = strata::kernels::build_loop_itinerary(g.n_layers, g.qsa_interval, stage_begin);
    }
    for (size_t s = 0; s < paths.size(); ++s) {
        paths[s]->cyc_ = cy;
        paths[s]->cyc_stage_ = (int) s;
    }
}

bool Prefill::run_cyclic(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    Cyc& cy = *cyc_;
    const int S = (int) cy.paths.size();
    if (cy.visits.empty() || S < 2 || cy.paths[0] != this) { err = "prefill: the cyclic layer split has no itinerary"; return false; }
    const int64_t forced = std::exchange(force_chunk_, 0);
    const bool forced_single = force_single_, forced_planned = force_planned_;
    const int64_t planned = forced > 0 ? 0 : plan_chunk(n);
    int64_t C = forced > 0 ? forced : planned > 0 ? planned : impl_->T;
    // run_impl's rule: a read the pipe chunked (here, or the engine's planned segment) takes no CPU share
    const bool plan_chunked = forced > 0 ? forced_planned : planned > 0 && planned < std::min(n, impl_->T);
    for (const Prefill* p : cy.paths) {
        C = std::min(C, p->impl_->T);
        if (p->impl_->hand_rows > 0) C = std::min(C, p->impl_->hand_rows);
    }
    if (C < 1) { err = "prefill: the cyclic layer split has no chunk"; return false; }
    const int64_t nch = (n + C - 1) / C;
    const size_t NV = cy.visits.size();
    {
        std::lock_guard<std::mutex> lk(cy.mu);
        cy.done.assign(NV, 0);
        cy.limit = nch;
        cy.failed = false;
        cy.err.clear();
    }
    stopped_at_ = -1;
    auto fail = [&cy](const std::string& e) {
        {
            std::lock_guard<std::mutex> lk(cy.mu);
            if (!cy.failed) { cy.failed = true; cy.err = e; }
        }
        cy.cv.notify_all();
    };
    // chunk c's visit gv may run: its rows are there, and its stage's hand-off buffer of this parity has been read
    auto ready = [&cy, NV](size_t gv, int64_t c) {
        if (gv > 0 && cy.done[gv - 1] <= c) return false;
        if (c < 2 || cy.visits[gv].head) return true;
        const int s = cy.visits[gv].owner;
        for (size_t h = 0; h + 1 < NV; ++h)
            if (cy.visits[h].owner == s && cy.done[h + 1] < c - 1) return false;
        return true;
    };
    auto stage_body = [&, C, n, nch](int s) {
        Prefill& P = *cy.paths[(size_t) s];
        std::string e;
        for (int64_t c = 0;; ++c)
            for (size_t gv = 0; gv < NV; ++gv) {
                const strata::kernels::LoopVisit& v = cy.visits[gv];
                if (v.owner != s) continue;
                {
                    std::unique_lock<std::mutex> lk(cy.mu);
                    cy.cv.wait(lk, [&] { return cy.failed || c >= cy.limit || ready(gv, c); });
                    if (cy.failed || c >= cy.limit) return;
                }
                if (gv == 0 && c > 0 && stop_at_chunk && stop_at_chunk()) {   // the first stage ends the run before chunk c
                    {
                        std::lock_guard<std::mutex> lk(cy.mu);
                        cy.limit = c;
                    }
                    cy.cv.notify_all();
                    return;
                }
                const int64_t c0 = c * C, T = std::min(C, n - c0);
                const int pb = (int) (c & 1);
                const Impl* prev = gv > 0 ? cy.paths[(size_t) cy.visits[gv - 1].owner]->impl_.get() : nullptr;
                P.cyc_vis_ = &v;
                P.hand_in_ = v.embed ? nullptr : prev->hand[pb];
                P.hand_ev_ = nullptr;
                P.hand_pieces_ = 0;
                P.cyc_mprev_in_ = v.mprev_in == 2 ? prev->hand_mp[pb] : nullptr;
                P.cyc_out_ = v.head ? nullptr : P.impl_->hand[pb];
                P.cyc_mprev_out_ = v.mprev_out ? P.impl_->hand_mp[pb] : nullptr;
                P.single_chunk_ = nch == 1;
                P.pipe_chunked_ = plan_chunked;
                if (v.embed) P.force_chunk(T, nch == 1 ? (forced > 0 ? forced_single : true) : false, plan_chunked);
                const bool ok = (v.embed || P.hand_in_ != nullptr) && (v.head || P.cyc_out_ != nullptr) &&
                                (v.mprev_in != 2 || P.cyc_mprev_in_ != nullptr) && (!v.mprev_out || P.cyc_mprev_out_ != nullptr) &&
                                P.run_impl(tokens + c0, T, pos0 + c0, e);
                P.cyc_vis_ = nullptr;
                if (!ok) {
                    fail(e.empty() ? std::string("prefill: the cyclic layer split's hand-off buffers are missing") : e);
                    return;
                }
                {
                    std::lock_guard<std::mutex> lk(cy.mu);
                    cy.done[gv] = c + 1;
                }
                cy.cv.notify_all();
            }
    };
    // one exception boundary for every stage (a throwing callback or allocation): the run fails, the waiters wake
    auto stage_loop = [&](int s) {
        try {
            stage_body(s);
        } catch (const std::exception& ex) {
            fail(std::string("prefill: the cyclic layer split: ") + ex.what());
        } catch (...) {
            fail("prefill: the cyclic layer split: an unknown exception");
        }
        cy.paths[(size_t) s]->cyc_vis_ = nullptr;
    };
    std::vector<std::thread> th;
    try {
        th.reserve((size_t) S - 1);
        for (int s = 1; s < S; ++s)
            th.push_back(strata::core::spawn_in_engine(strata::core::t_engine, [&stage_loop, s] {
                strata::aux_cpus::pin_current_thread();
                stage_loop(s);
            }));
    } catch (const std::exception& ex) {
        fail(std::string("prefill: the cyclic layer split could not start its stage threads: ") + ex.what());
    }
    stage_loop(0);   // (returns at once when the start failed)
    for (std::thread& t : th) t.join();
    for (Prefill* p : cy.paths) {
        p->cyc_vis_ = nullptr;
        p->hand_in_ = nullptr;
        p->cyc_mprev_in_ = nullptr;
        p->cyc_out_ = p->cyc_mprev_out_ = nullptr;
    }
    if (cy.failed) { err = cy.err; return false; }
    if (cy.limit < nch) stopped_at_ = cy.limit * C;
    return true;
}

bool Prefill::drain_pipeline(std::string& err) {
    bool ok = true;

    if (next_run_.valid()) {
        if (!next_run_.get()) {
            err = next_err_;
            ok = false;
        }
    }

    if (next_ != nullptr) {
        std::string tail_err;
        if (!next_->drain_pipeline(tail_err)) {
            if (ok) err = tail_err;
            ok = false;
        }
    }

    return ok;
}

bool Prefill::reserve_uploads(int64_t T) {
    bool ok = true;
    if (impl_ != nullptr && T > 0) {
        Impl& m = *impl_;
        const Dims dm = dims_of(*m.g);
        const int64_t K = dm.K, N = dm.N;
        const core::OnDevice on_device(m.device);   // (the ring is the device's that is current at its first use)
        // a text chunk's largest pageable uploads through the ring: the routing tables (and their ids down, T x K
        // each); the PLE rows when they could not be pinned (T x N).  A picture's rows are not covered.
        size_t bytes = (size_t) (T * K) * sizeof(int32_t);
        if (!m.ple_pageable[0].empty() || !m.ple_pageable[1].empty())
            bytes = std::max(bytes, (size_t) (T * N) * sizeof(float));
        ok = m.up_ring.reserve(bytes);
    }
    if (next_ != nullptr) ok = next_->reserve_uploads(T) && ok;
    return ok;
}

bool Prefill::run_multi(const std::vector<MultiJob>& jobs, std::string& err,
                        const std::function<bool(size_t, const float*, int64_t, std::string&)>& on_job) {
#if defined(STRATA_GPU_METAL)
    (void) jobs;
    err = "co-prefill: not on this platform";
    return false;
#else
    const int64_t C = chunk();
    const size_t k = jobs.size();
    if (multi_ != nullptr || k < 2 || k > 8 || C <= 0) { err = "co-prefill: two to eight prompts, one run at a time"; return false; }
    if (cyc_ != nullptr) { err = "co-prefill: declined (a cyclic layer split: one prompt runs its visits in turn)"; return false; }
    for (const MultiJob& j : jobs)
        if (j.tokens == nullptr || j.ss == nullptr || j.n < 1 || j.n > C) { err = "co-prefill: each prompt must be 1 to one chunk of tokens"; return false; }
    // the padded array: prompt j at [j * C, j * C + n_j), so chunk j IS prompt j and the layer-major buffers' offsets work unchanged
    std::vector<int64_t> padded(k * (size_t) C, 0);
    MultiCtx ctx;
    ctx.on_job = on_job;
    for (size_t j = 0; j < k; ++j) {
        std::copy_n(jobs[j].tokens, (size_t) jobs[j].n, padded.begin() + (std::ptrdiff_t) (j * (size_t) C));
        ctx.len.push_back(jobs[j].n);
        ctx.ss.push_back(jobs[j].ss);
        ctx.prev0.push_back({jobs[j].ss->ple_prev[0], jobs[j].ss->ple_prev[1]});
        ctx.prev_out.push_back({jobs[j].ss->ple_prev[0], jobs[j].ss->ple_prev[1]});
    }
    // the callbacks belong to a request's own read: none here
    auto saved_chunk = std::move(on_chunk);
    auto saved_stage = std::move(on_stage_chunk);
    auto saved_stop = std::move(should_stop);
    auto saved_stop_at = std::move(stop_at_chunk);
    on_chunk = nullptr;
    on_stage_chunk = nullptr;
    should_stop = nullptr;
    stop_at_chunk = nullptr;
    force_chunk(C, false, false);
    multi_ = &ctx;
    t_lm_choice = {};
    const bool ok = run_impl(padded.data(), (int64_t) (k * (size_t) C), 0, err);
    multi_ = nullptr;
    force_chunk_ = 0;
    on_chunk = std::move(saved_chunk);
    on_stage_chunk = std::move(saved_stage);
    should_stop = std::move(saved_stop);
    stop_at_chunk = std::move(saved_stop_at);
    return ok;
#endif
}

bool Prefill::run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
#if defined(STRATA_GPU_METAL)
    {
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = strata::metal_engine::prompt_run(tokens, n, pos0, embd_rows, on_chunk, err);
        stats_.tokens += n;
        stats_.chunks += 1;
        stats_.ms_total += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return ok;
    }
#endif
    t_lm_choice = {};
    strata::core::router_trace_request(n);   // STRATA_ROUTER_TRACE_PREFILL: a request record, so its prefill records and decode windows can be grouped
    mix_part_count() = MixPartCount{};
    attnw_count() = AttnwCount{};
    grad_count() = GradCount{};
    const auto t_run0 = std::chrono::steady_clock::now();
    // a cyclic split's first stage runs the whole prompt's visits (run_cyclic), then the same drain as a stock run
    bool body_ok = false;
    bool segmented = false;
    // a looped prompt's layer-major state is three residuals per token (R, R_anchor, R_mprev; four with cd) and, for the loop types that keep it,
    // the pass-1 record (up to 819 KB per token): a long prompt's does not fit the pinned RAM at once.  It is read in segments - each one a whole layer-major pass over its tokens (every layer's experts once per segment), the K/V and the
    // recurrent state carrying across them as they carry across chunks - the longest that the admission accepts, halved while it does not
    // (nothing has run when it refuses), and the chunk-major loop only for what is left when a segment would be under two chunks.
    // A run without a loop takes the same segmented read: its state (R alone, 40 KB a token) is smaller but a long prompt's does not fit the
    // pinned RAM above the floor either, and the whole prompt used to drop to the chunk-major loop (the layer-major decision is for every prompt).
    // With the RAM free for the first segment the call is the one run_impl it always was, so a run that fits is unchanged.
    static const bool lm_env_run = [] { const char* v = std::getenv("STRATA_PREFILL_LAYER_MAJOR"); return v == nullptr || std::atoi(v) != 0; }();
    // With the checkpoint alias every prompt goes through this loop (a single-chunk prompt too: its layer-major read is the only read the
    // loan can hold), and a refused segment halves down to 256 tokens, then errors: the chunk-major read is never taken under the alias.
    const bool alias = checkpoint_alias_on();
    if (cyc_ == nullptr && lm_env_run && hand_in_ == nullptr && next_ == nullptr &&
        (n > 2 * impl_->T || alias)) {
        segmented = n > 2 * impl_->T;
        const int64_t Cc = impl_->T;
        int64_t seg = n, done = 0;
        body_ok = true;
        impl_->lm_seg_probe = true;
        while (done < n) {
            const int64_t want = std::min<int64_t>(n - done, seg);
            impl_->lm_ram_short = false;
            std::string e;
            if (run_impl(tokens + done, want, pos0 + done, e)) { done += want; continue; }
            if (impl_->lm_ram_short && alias) {
                const int64_t half = (want / 2) / 256 * 256;   // segments on the 256-token grid the prompt path works on
                if (half >= 256) {
                    std::fprintf(stderr, "strata prefill: the looped layer-major read takes segments of %lld tokens (%lld did not fit the pinned RAM)\n",
                                 (long long) half, (long long) want);
                    seg = half;
                    continue;
                }
                err = "prefill: a 256-token layer-major segment does not fit the pinned RAM, and the checkpoint alias forbids the chunk-major read";
                body_ok = false;
                break;
            }
            if (impl_->lm_ram_short) {
                const int64_t half = (want / 2) / Cc * Cc;
                if (half >= 2 * Cc) {
                    std::fprintf(stderr, "strata prefill: the looped layer-major read takes segments of %lld tokens (%lld did not fit the pinned RAM)\n",
                                 (long long) half, (long long) want);
                    seg = half;
                    continue;
                }
                impl_->lm_seg_probe = false;   // no room for two chunks: the chunk-major loop reads the rest
                if (!run_impl(tokens + done, n - done, pos0 + done, err)) body_ok = false;
                break;
            }
            err = e;
            body_ok = false;
            break;
        }
        impl_->lm_seg_probe = false;
    } else {
        body_ok = cyc_ != nullptr && cyc_stage_ == 0 ? run_cyclic(tokens, n, pos0, err) : run_impl(tokens, n, pos0, err);
    }

    std::string drain_err;
    const bool drain_ok = drain_pipeline(drain_err);
    // a layer-major prompt that ran whole: its time per token is the sample of the map arm run_impl chose
    if (body_ok && drain_ok && t_lm_choice.active && !segmented)
        lm_map_record(t_lm_choice, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_run0).count() / (double) n);
    t_lm_choice = {};

    if (!body_ok) return false;
    if (!drain_ok) {
        err = drain_err;
        return false;
    }
    if (mix_part_on()) {   // STRATA_ROUTER_TRACE_MIXPART: this request's count (layer-chunk visits)
        const MixPartCount& mc = mix_part_count();
        std::fprintf(stderr, "strata: STRATA_ROUTER_TRACE_MIXPART request summary: layers recorded %d, layers refused %d (gr_unfused %d, looped alias %d)\n",
                     mc.recorded, mc.refused, mc.refused_by[1], mc.refused_by[0]);
    }
    if (attnw_window() > 0) {   // STRATA_ROUTER_TRACE_ATTNW: this request's count (layer-chunk visits)
        const AttnwCount& ac = attnw_count();
        std::fprintf(stderr, "strata: STRATA_ROUTER_TRACE_ATTNW request summary: layer-chunks recorded %d, refused %d (looped alias %d, format or shape %d)\n",
                     ac.recorded, ac.refused, ac.refused_by[0], ac.refused_by[1]);
    }
    if (grad_on()) {   // STRATA_ROUTER_TRACE_GRAD: this request's count (chunks of the last layer)
        const GradCount& gc = grad_count();
        std::fprintf(stderr, "strata: STRATA_ROUTER_TRACE_GRAD request summary: chunks recorded %d, refused %d (stand-ins %d, looped core %d, "
                             "route override %d, multi-GPU peer %d, latent %d)\n",
                     gc.recorded, gc.refused, gc.refused_by[0], gc.refused_by[1], gc.refused_by[2], gc.refused_by[3], gc.refused_by[4]);
    }
    // STRATA_MMQ_DIRECT=1 with STRATA_MMQ_DIRECT_LOG=1 (a check, not a default): each stage's totals so far - how many
    // resident experts its prompt MMQ read in their slots, of all its resident and streamed ones
    if (mmq::direct_mode() == 1) {
        static const bool log = [] { const char* v = std::getenv("STRATA_MMQ_DIRECT_LOG"); return v && std::atoi(v) != 0; }();
        for (const Prefill* p = this; log && p != nullptr; p = p->next_)
            std::fprintf(stderr, "strata prefill: layers %lld..%lld: %lld of %lld resident experts read in place, %lld "
                                 "streamed (STRATA_MMQ_DIRECT, totals)\n", (long long) p->stage_lb_,
                         (long long) p->stage_le_, (long long) p->stats_.experts_direct,
                         (long long) p->stats_.experts_resident, (long long) p->stats_.experts_streamed);
    }
    return true;
}

}  // namespace strata::prefill
