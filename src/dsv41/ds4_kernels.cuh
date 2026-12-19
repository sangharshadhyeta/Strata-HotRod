// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
// src/ds4/ds4_kernels.cuh - DeepSeek-V4.1's own device kernels for a window of T tokens (1 <= T <= kWin) at positions
// p0 .. p0 + T - 1 (the EXL3 matrices go through strata::dsv41k::exl3).  The math is DeepSeek's inference/model.py
// (MIT); tools/ds4/ref.py is the oracle the engine is checked against.  Every pointer is device memory, every activation
// F32, rows of a window back to back; the KV caches keep the reference's FP8 / FP4 roundings packed as DeepSeek stores
// them (codes and scales, kv_row_bytes), the window attention's working rows BF16 (those values are exact in BF16).
// What differs from query to query (its window, how much of the compressed KV it sees, how many rows it selects) is
// known on the host and passed by value.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace strata::ds4 {

constexpr int kWin = 16;      // tokens a window takes at most (the EXL3 GEMV's activations per job)
constexpr int kPicks = 8;     // routed experts a token can take at most

/// The caches' rows: DeepSeek's own roundings kept as codes and scales - lossless, the values are on those grids already
/// (the numbers are Finish::quant's; a finish with that quant and a pdst writes the format), a row of d values in
/// kv_row_bytes(fmt, d) bytes, padded to 16 (the hand-offs copy 16-byte units):
///   kKvFp8   the window ring: d E4M3 codes, then d / 32 power-of-two scales (UE8M0: the F32 exponent byte)
///   kKvFp4   the compressed KV: d / 2 bytes of E2M1 codes (value 2i in the low nibble), then d / 16 E4M3 scales
///   kKvFp4p  the index keys: d / 2 bytes of E2M1 codes, then d / 32 UE8M0 scales
/// kKvBf16: plain BF16 rows (a DSpark block's own rows, and the reference the tests check the packed rows against).
constexpr int kKvBf16 = 0, kKvFp8 = 1, kKvFp4 = 2, kKvFp4p = 3;
__host__ __device__ constexpr size_t kv_row_bytes(int fmt, int d) {
    return fmt == kKvBf16  ? (size_t) d * 2
           : fmt == kKvFp8 ? ((size_t) d + (size_t) d / 32 + 15) / 16 * 16
           : fmt == kKvFp4 ? ((size_t) d / 2 + (size_t) d / 16 + 15) / 16 * 16
                           : ((size_t) d / 2 + (size_t) d / 32 + 15) / 16 * 16;
}

/// h[t][s][e] = BF16 rows[t][e] for each of the hc streams.
void embed(const uint16_t* rows_bf16, int T, float* h, int dim, int hc, cudaStream_t s);

/// The per-vector finish: n_vec vectors of len values at x + v * stride, each in order
///   norm  (w != null): x = x * rsqrt(mean(x^2) + eps) * w
///   rope  (rd > 0): the last rd values as adjacent complex pairs rotated by pos_v * freqs[i] (inverse: the conjugate),
///         pos_v = pos + (v / vpp) * pos_step
///   quant 0 none, 1 FP8 E4M3 with a power-of-two scale per 32, 2 FP4 E2M1 with an E4M3 scale per 16, 3 FP4 with a
///         power-of-two scale per 32 (the reference kernels' act_quant / fp4_act_quant, inplace)
/// and written back to x, or as BF16 to dst + v * dst_stride when dst is given, or packed (quant > 0: the cache format of
/// that number, kv_row_bytes) to pdst + v * pdst_stride bytes when pdst is given (x then left as it was).
struct Finish {
    const float* w = nullptr;
    float eps = 1e-20f;
    int rd = 0, pos = 0, inverse = 0, vpp = 1, pos_step = 1;
    const float* freqs = nullptr;   // rd / 2 values
    int quant = 0;
    uint16_t* dst = nullptr;
    long long dst_stride = 0;
    uint8_t* pdst = nullptr;
    long long pdst_stride = 0;
};
void finish(float* x, int n_vec, int len, long long stride, const Finish& f, cudaStream_t s);

/// Hyper-Connections, row t of each [T][..] array: mixes[t][m] = (h_flat . fn[m]) * rsqrt(mean(h_flat^2) + eps), then
/// pre / post / comb as hc_split_sinkhorn (comb[t][j * hc + k], j the source stream, k the destination).  Strides: mixes
/// 32, pre / post 8, comb 64 floats a row.
void hc_mix(const float* h, const float* fn, int hcdim, int n_mix, int T, float eps, float* mixes, cudaStream_t s);
/// hc_mix then hc_split in one launch (cnt: T zeroed unsigned counters, left zero; n_mix <= 32, T <= kWin): the last block of a token
/// runs the split - the same arithmetic as the two launches
void hc_mix_split(const float* h, const float* fn, int hcdim, int n_mix, int T, float eps, float* mixes, unsigned* cnt,
                  const float* scale, const float* base, int hc, int iters, float hc_eps, float* pre, float* post,
                  float* comb, cudaStream_t s);
void hc_split(const float* mixes, const float* scale, const float* base, int hc, int iters, float hc_eps, int T,
              float* pre, float* post, float* comb, cudaStream_t s);
/// the same two in one dispatch (the Metal kernel ds4_hc_mix_split); the CUDA path calls hc_mix then hc_split.
void hc_mix_split(const float* h, const float* fn, int hcdim, int n_mix, int T, float eps, float* mixes,
                  const float* scale, const float* base, int hc, int iters, float hc_eps, float* pre,
                  float* post, float* comb, cudaStream_t s);
/// x[t][e] = sum_s mix[t][s] h[t][s][e], then x = rmsnorm(x) * w (w null: no norm).
void hc_pre_norm(const float* h, const float* mix, const float* w, int dim, int hc, int T, float eps, float* x,
                 cudaStream_t s);
/// out[t][k][e] = post[t][k] y[t][e] + sum_j comb[t][j][k] res[t][j][e]  (out must not alias res).
void hc_post(const float* y, const float* res, const float* post, const float* comb, int dim, int hc, int T,
             float* out, cudaStream_t s);
/// hc_post with out = res (h), the same arithmetic: a chunk keeps one copy of its streams.
void hc_post_inplace(const float* y, float* h, const float* post, const float* comb, int dim, int hc, int T,
                     cudaStream_t s);
/// A chunk's hc_mix: the dots of each row with the n_mix weights already in mixes (a GEMM's, rows 32 apart), times
/// rsqrt(mean(h_row^2) + eps) - hc_mix's value up to the dots' summation order.
void hc_mix_scale(const float* h, int hcdim, int n_mix, int T, float eps, float* mixes, cudaStream_t s);

/// y[t][r] = alpha * sum_k W[r][k] x[t][k], W F16 bits [n][k] (the indexer's weights_proj).
void gemv_f16(const uint16_t* W, const float* x, int n, int k, int T, float alpha, float* y, cudaStream_t s);
/// The same for T activations x[t] = x + t ldx into y + t ldy, each weight read once for all of them; each output is
/// gemv_f16's bit for bit.
void gemv_f16_rows(const uint16_t* W, const float* x, size_t ldx, int n, int k, int T, float alpha, float* y, size_t ldy,
                   cudaStream_t s);
/// y[t ldy + r] = sum_k W[r][k] x[t][k] in F32 (W [n][k], k % 128 == 0): the router's logits, as DeepSeek's
/// inference computes them (linear(x.float(), weight.float())) - a warp a row, the same summing order for any T, so
/// the token, window and chunk paths get the same bits.
void gemv_f32(const float* W, const float* x, int n, int k, int T, float* y, int ldy, cudaStream_t s);

/// The router, row t: scores = sqrt(softplus(logits[t])) (n experts, rows 1024 apart), the top `k` of scores + bias;
/// weights from the unbiased scores, normalized to sum 1 (+1e-20) and times route_scale -> idx[t][i], w[t][i] (rows
/// kPicks apart).  Rows of image tokens (bit t of vl) take bias_vl instead (training's noaux_tc_for_vl).
constexpr int kVlRows = 8192;
struct VlBits {
    uint32_t w[kVlRows / 32];
};
/// DS4_MASK (opt-in): one trunk layer's router logit mask. m: device [n_exp] bytes, 1 = masked (null: no mask, the router as it was).
/// A masked pick moves by the rule of route_mask_apply: ranks below floor - 1 stay; rank floor - 1 moves only when edge > 0 and the
/// candidate's logit gap is at most edge (the stand-ins' rank); ranks from floor on always move. The candidate is the best unmasked
/// expert the token did not pick, by the router's selection score. moved: device counter of the picks moved (null: not counted).
/// m[e] = 2 (DS4_MASK=learn's graduation): masked at every rank, the floor and the edge rule do not apply to it.
/// vram: the layer's table (non-zero: the expert is on the card). Set, a masked pick on the card stays, and a masked pick off the card
/// moves only to an unmasked expert on the card (a resident swap: the move saves a read). Null: the rule above.
struct RouteMask {
    const unsigned char* m = nullptr;
    int floor = 3;
    float edge = 1.0f;
    unsigned long long* moved = nullptr;
    const unsigned long long* vram = nullptr;
    const int* ctrl = nullptr;   // (a host-mapped int's device pointer: non-zero, this token's moves are off - a control token, DS4_MASK_RESIDENT)
    int gate = 0;                // (DS4_MASK_RESIDENT: the stand-ins' floor; a move at a rank below it needs a substitute within `edge`. 0: none)
    const float* budget = nullptr;   // (DS4_MASK_RESIDENT: the stand-ins' live budget, device; at and above gate a move needs w x gap <= *budget. null: none)
    float scale = 1.0f;              // (route_scale: the picks' weight w = sc[pick] / sum of the picks' sc x scale, as route_publish's wk)
};
void route(const float* logits, const float* bias, int n, int k, int T, float route_scale, int* idx, float* w,
           cudaStream_t s, const float* bias_vl = nullptr, const VlBits* vl = nullptr, const RouteMask* rmask = nullptr);
/// STRATA_PREFILL_STANDIN: the stand-ins' rank rule (route_publish's, see Standin below) on the T rows route() just routed, idx in
/// place (rows kPicks apart) with route()'s weights w, which stay: a pick keeps its weight.  An expert e is on the card when its
/// virtual slot vs[e] < n_res (the chunk path's).  masked: route() ran with a mask, so the router's own k best never stand in.
void route_standin(const float* logits, const float* bias, int n, int k, int T, int* idx, const float* w, const int* vs,
                   int n_res, int floor, float edge, float budget, bool masked, cudaStream_t s, const float* bias_vl = nullptr,
                   const VlBits* vl = nullptr);
/// The agree rule, over a whole chunk after route_standin (pre: its picks before that): where an off-card expert is read anyway -
/// some row still takes it, or it is queued to be read already (n_queued: those of virtual slots n_res .. n_res + n_queued - 1) -
/// every row that was moved away from it gets it back.  need: n_exp ints of device scratch, left 1 for the off-card experts some
/// row still took after route_standin (before the restore), 0 for the others.
void route_standin_agree(int* idx, const int* pre, int T, int k, const int* vs, int n_res, int n_exp, int* need, cudaStream_t s,
                         int n_queued = 0);
/// The stand-ins-only rule: every pick still off the card takes `fallback` (a resident expert of the layer; < 0: none, nothing changes).
void route_standin_only(int* idx, int T, int k, const int* vs, int n_res, int fallback, cudaStream_t s);

/// h = silu(min(g, lim)) * clamp(u, -lim, lim)  (lim <= 0: no clamp); n values.
void swiglu(const float* g, const float* u, int n, float lim, float* h, cudaStream_t s);

/// The ratio-r compressor over a window: token t (position p0 + t) takes slot (p0 + t) % r of the state; each token that
/// completes a group writes the group's pooled latent (softmax over the slots, per value, then rmsnorm(w)) to the next
/// row of latent.
void compress_win(const float* kv, const float* score, float* kv_state, float* score_state, int ratio, int p0, int T,
                  int d, const float* w, float eps, float* latent, cudaStream_t s);

/// Per-query sizes, by value - or (gen > 0, a chunk of any length) made on the device from the query's position: query
/// t at position p0 + t has nn = (p0 + t + 1) / R compressed positions and cb = min(ccap, ceil(nn / blk)) candidate
/// blocks;  gen 1: n = nn, k = min(kcap, nn)  (the indexer's scores and their top-k)
///          gen 2: n = nn, k = cb             (index_score over the candidates)
///          gen 3: n = cb * blk, k = min(kcap, nn)   (the top-k of the candidates' scores)
///          gen 4: n = ceil(nn / blk), k = kcap      (the candidate blocks' top-k)
struct Rows {
    int n[kWin];
    int k[kWin];
    int gen = 0, R = 1, kcap = 0, ccap = 0, blk = 1;
    long long p0 = 0;
};

/// The indexer's scores, row t: out[t][i] = sum_h relu(q[t][h] . k[p]) w[t][h] for i < n (the widest query's), p = i, or
/// with candidates p = cand[t][i / blk] * blk + i % blk for i < lim.k[t] * blk; positions >= lim.n[t] (or past the
/// query's candidates) -> -inf.  q rows heads * hd apart, w rows 64, cand rows cand_stride, out rows out_stride; the keys
/// k rows of format kfmt (the cache's kKvFp4p, or kKvBf16).
void index_score(const float* q, const float* w, const void* k, int heads, int hd, int T, int n, const int* cand,
                 int cand_stride, int blk, const Rows& lim, float* out, long long out_stride, cudaStream_t s,
                 int kfmt = kKvFp4p);
/// The top r.k[t] of vals[t][0, r.n[t]) (row t at vals + t * stride): their positions (unordered; with candidates
/// cand[t][i / blk] * blk + i % blk) into out[t][0, k).  r.k[t] >= r.n[t] takes them all.
void topk(const float* vals, long long stride, int T, const Rows& r, const int* cand, int cand_stride, int blk,
          int* out, int out_stride, cudaStream_t s);
/// Level one of the candidate pre-filter, row t: block b's score = the max over its blk positions of the r.n[t] the
/// query sees; the block of its newest position is pinned; the top r.k[t] blocks -> out[t] (bm: scratch rows bm_stride).
void cand_blocks(const float* score, long long stride, int T, const Rows& r, int blk, float* bm, long long bm_stride,
                 int* out, int out_stride, cudaStream_t s);

/// Sparse attention, query t: heads x d values of q[t] against win rows win0[t] .. win0[t] + nwin[t] - 1 of the window
/// buffer (d BF16 each) and the nsel[t] compressed rows ckv[sel[t][i]] (format ckv_fmt: the cache's kKvFp4, or kKvBf16);
/// K = V, a learned sink logit per head.  The packed rows, the same bits either way: up to kAttnScratchT queries (with
/// a scratch, heads_per_block 0; or -1, any T) decoded once a query into scr's BF16 rows for the BF16 rows' kernel;
/// else a kernel that decodes each staged row once for heads_per_block heads of a query (1, 2, 4, 8; 0: as many as
/// keep two blocks a multiprocessor).
struct AttnScratch {
    uint16_t* rows = nullptr;   // [max_t * cap][512] BF16
    int max_t = 0, cap = 0;     // queries, rows a query (at least the sel_stride)
};
constexpr int kAttnScratchT = 7;   // (the staged kernel wins from 8 queries: V100, Sun)
struct AttnRows {
    int win0[kWin], nwin[kWin], nsel[kWin];
    // gen: query t is a chunk's row t0 + t at position p0 + t0 + t (the window buffer: the ring's win rows before p0,
    // then the chunk's), selecting min(kcap, (its position + 1) / R) compressed rows when R > 0
    int gen = 0, t0 = 0, win = 0, R = 0, kcap = 0;
    long long p0 = 0;
};
void sparse_attn(const float* q, const uint16_t* win, const void* ckv, const int* sel, int sel_stride,
                 const AttnRows& a, const float* sink, int heads, int d, int T, float scale, float* out, cudaStream_t s,
                 int ckv_fmt = kKvFp4, int heads_per_block = 0, const AttnScratch* scr = nullptr);
/// The window buffer: ext[r] = ring[(p0 - n + r) % n] for the n rows before p0 (zeros before position 0); afterwards
/// ring[(p0 + t) % n] = ext[n + t] for t < T.  The ring's rows kKvFp8 (each group of 32 at the smallest power-of-two
/// scale its BF16 values fit under: exact for values on the FP8 grid, the window's), the window buffer's BF16 (p0 = n:
/// the ring's rows as they lie).
void ring_to_ext(const uint8_t* ring, uint16_t* ext, int64_t p0, int n, int d, cudaStream_t s);
void ext_to_ring(const uint16_t* ext, uint8_t* ring, int64_t p0, int n, int T, int d, cudaStream_t s,
                 uint8_t* backup = nullptr);
/// A speculative window's rollback: ring[(p0 + t) % n] = backup[t] for keep <= t < T (the rows ext_to_ring replaced).
void ring_restore(uint8_t* ring, const uint8_t* backup, int64_t p0, int n, int keep, int T, int d, cudaStream_t s);
/// The same for up to kMaxRingBatch layers' rings at once (one launch).
constexpr int kMaxRingBatch = 64;
struct RingBatch {
    uint8_t* ring[kMaxRingBatch] = {};
    const uint8_t* bak[kMaxRingBatch] = {};
    int n = 0;
};
void ring_restore_batch(const RingBatch& b, int64_t p0, int n, int keep, int T, int d, cudaStream_t s);

/// Engram.  rows: n rows of hd values -> out F32 [n * hd].  fmt, the pack's row layout: 0 FP8 E4M3 values with E8M0
/// scales (scales: n x (hd / 32)); 1 ggml Q6_K superblocks (hd / 256 of 210 bytes at the start of each row's hd bytes;
/// no scales), decoded as ggml's dequantize_row_q6_K; 2 ggml IQ4_NL blocks (hd / 32 of 18 bytes, an fp16 d and 16
/// nibble bytes at the start of each row's hd bytes; no scales), decoded as ggml's dequantize_row_iq4_nl.
void engram_dequant(const uint8_t* rows, const uint8_t* scales, int n, int hd, float* out, cudaStream_t s, int fmt = 0);
/// The same over the host's per-token layout (a chunk): token t's cols rows, then their scales, `per` bytes a token;
/// T tokens -> out F32 [T * cols][hd].
void engram_dequant_tok(const uint8_t* src, size_t per, int cols, int T, int hd, float* out, cudaStream_t s,
                        int fmt = 0);
/// h[t][k] += gate[t][k] * value[t] with the gate from the normalized dot of h[t][k] * w[k] * key[t][k]
/// (kv[t] = [key hc x dim | value dim]).
void engram_gate(float* h, const float* kv, const float* w, int hc, int dim, int T, float eps, cudaStream_t s);

/// out[r] = x[src[r]] for r < n (rows of cols floats).
struct Gather {
    int src[kWin * kPicks];
};
void gather_rows(const float* x, const Gather& g, int n, int cols, float* out, cudaStream_t s);
/// The MoE's sum, token t: out[t] = sum_j w[t][j] ed[row[t][j]] (its VRAM experts, in pick order) + cpu[t] (when its
/// cpu flag is set) + sh[t].
struct Combine {
    int n[kWin];
    int row[kWin][kPicks];
    float w[kWin][kPicks];
    int cpu[kWin];
};
void combine(const float* ed, const float* cpu, const float* sh, const Combine& c, int T, int dim, float* out,
             cudaStream_t s);

/// The mailboxes of a small window (decode, a draft's verification, the drafter's block): host-mapped memory, a ring of
/// kRing.  The device publishes a layer's routing and its FFN inputs for the window's T tokens (seq written last, after
/// a system fence); the host answers with the CPU lane's weighted part of each token that took a CPU-lane expert.
constexpr int kRing = 64;
constexpr int kMaxDim = 8192;
constexpr int kAhead1 = 16, kAhead = kAhead1 + 2 * kPicks;   // a token's guesses for the next layer, the one after, then 4 ahead
struct Req {
    unsigned seq;
    int T;
    int na[3];   // lookahead: ahead[t][0 .. na[0]) the next layer's likely picks, ahead[t][kAhead1 ..) +na[1] the one after's,
                 // ahead[t][kAhead1 + kPicks ..) +na[2] the learner's 4 layers ahead (STRATA_LA_LEARN)
    int ids[kWin][kPicks];
    float w[kWin][kPicks];
    int ahead[kWin][kAhead];
    float x[kWin][kMaxDim];
    unsigned char gpu[kWin][kPicks];   // 1: the pick's table entry was set when the router ran (the device computes it; DS4_RING's host check)
    // STRATA_LA_TAIL_READ=3's learning: the outcome of each pick's stand-in decision (written only when the stand-ins were evaluated for the
    // token; 0 otherwise): 1 the router's pick was off the card and a stand-in replaced it, 2 it was off the card and stayed (the CPU lane).
    // orig: the router's pick before any stand-in (its rank is the pick's index r). The arrays are host-mapped with the rest of Req.
    unsigned char sub[kWin][kPicks];
    short orig[kWin][kPicks];
    // DS4_PCIE_BALANCE: 1 = the pick's blob is copied into this use's staging (PcieRoute) and computed on the device after the copy's flag
    unsigned char pcie[kWin][kPicks];
    // DS4_SWAP_SECOND_PASS (S9): where sub is 1, the logit gap between the router's pick and the stand-in that replaced it (written only when
    // Standin::gap_on is set; the host counts a replaced pick for the second pass when the gap is at least DS4_SWAP2_GAP)
    float gap[kWin][kPicks];
};
/// DS4_PCIE_BALANCE, per layer use (decode tokens of the trunk): the host decides `allow` before the route (the staging of the use is free and the
/// copy queue has room; else 0 and nothing is marked). The device marks the last m of the token's eligible misses in routing order (el: the expert
/// is in the RAM store, a copy source; mt[n]: m for n eligible misses, from the layer's fit); a marked pick's plan entry is stage + r * blob, and
/// *need gets the marks' count (the wait on the copy's flag returns at once when it is 0).
struct PcieRoute {
    int allow = 0;
    const unsigned char* el = nullptr;   // [n_exp] device
    const int* mt = nullptr;             // [9] device
    unsigned long long stage = 0;        // device address of this use's staging (pick r at stage + r * blob)
    unsigned blob = 0;
    int* need = nullptr;                 // device: the marks of the token (0 when not allowed)
    const unsigned char* dg = nullptr;   // DS4_STANDIN_DIAG / DS4_STANDIN_RAM: [n_exp] device, 1 = the expert is in the RAM store (null: off)
    unsigned char diag = 0;              // DS4_STANDIN_DIAG (measurement only): dg feeds the diagnostic counters
    unsigned char ram = 0;               // DS4_STANDIN_RAM (opt-in, 0 = off): 1 a pick in the RAM store is kept (not swapped away); 2 that, and the RAM store's experts are stand-in candidates too
};
struct Resp {
    unsigned seq;
    int pad[3];
    int cpu[kWin];   // 1: part[t] is the CPU lane's weighted sum for token t
    float part[kWin][kMaxDim];
};
/// Stand-ins (Strata-HotRod, the rank rule of our Qwen engine): a pick that is not on the card (vram 0, so the CPU lane would compute
/// it from RAM or the SSD) is replaced by the best card-resident expert the token did not pick, by the router's own selection score,
/// when the swap is small.  Ranks below floor - 1 are always exact; rank floor - 1 swaps when its logit gap is at most `edge` (0: that
/// rank exact too); ranks from `floor` on when weight x logit gap is at most `budget`.  The pick keeps its weight.  Device memory: the
/// host sets floor / edge / budget (a tuner may change budget between tokens) and reads the counters; route_publish with a null Standin
/// is the router as it was.  used[t] / risk[t]: the window's token t took a stand-in in some layer, and the sum of weight x gap over its
/// layers (the flip re-check); they add up over the window's layers, and the host clears them before a window starts.
struct Standin {
    int floor;
    float edge;
    float budget;
    int pad;
    unsigned long long offered[kPicks], taken[kPicks];
    int used[kWin];
    float risk[kWin];
    int gap_on;   // DS4_SWAP_SECOND_PASS (S9): 1 = route_publish writes each stand-in's logit gap into Req::gap (0: nothing written)
    float wmax;   // STRATA_ROUTE_WMAX (Q7, opt-in; 0 = off): a missed pick whose router weight is at or above it stays exact (no stand-in)
    int maxrank;  // STRATA_ROUTE_MAXRANK (Q7, opt-in; 0 = off): a stand-in must sit within this many places of the router's ranking of all experts
    unsigned long long refused[2];   // (Q7) cumulative: [0] picks kept exact by the weight floor, [1] stand-ins refused by the rank gate
    // DS4_STANDIN_DIAG (measurement only, no effect on any pick): per rank, off-card picks that are NOT in the RAM store (SSD picks): offered, swapped by
    // the rule as it is (a card-resident stand-in), and the ones that would be swapped if the RAM store's experts were candidates too (the store's own
    // picks kept exact); and the off-card picks that ARE in the RAM store: offered, and swapped away today
    unsigned long long dg_ssd[kPicks], dg_now[kPicks], dg_ext[kPicks], dg_st_off[kPicks], dg_st_sw[kPicks];
    // DS4_STANDIN_RAM (opt-in; separate from the stand-in counts above): per rank, rs_kept = off-card picks that are in the RAM store and kept
    // (variant 1: not swapped); rs_cand = substitutions whose expert is a RAM-store expert (variant 2)
    unsigned long long rs_kept[kPicks], rs_cand[kPicks];
};
/// DS4_MASK=learn (opt-in): one decode token's replaced picks, written by route_publish (the mask's moves and the stand-ins' swaps): one entry
/// per replaced pick - its layer, the replaced expert, and its risk (weight x gap, the same term the token's risk takes). n counts every
/// replaced pick (entries past kMaskEvCap are not kept). The first trunk layer of a token resets n (mev_reset).
constexpr int kMaskEvCap = 512;
struct MaskEv {
    int layer;
    int expert;
    float x;
    int kind;   // 1: a mask move, 0: a stand-in swap (the share is tuned by the flips the mask adds beyond the stand-ins')
};
struct MaskEvs {
    unsigned n;
    unsigned pad;
    MaskEv e[kMaskEvCap];
};
/// DS4_FUSE_ROUTE: publish_kernel's arguments carried into route_publish_kernel (on = 0: the separate publish launch is used, or none)
struct PubTail {
    int on = 0;
    unsigned seq = 0;
    int na0 = 0, na1 = 0, na2 = 0;
};
/// Q1 (DS4_SUBFIT): the per-pair fit's route-side tables.  fit [n][n] int16 (this layer's slice: true expert e, stand-in s -> fit slot, -1 none;
/// read only where pair_c is, so not in observe mode); slot [kPicks] (written: the fit slot of each pick of the decode token, -1 none - the
/// combine reads it); xbank [dim] (written: the token's layer input, kept for the learner's sample); cnt (device, +1 per corrected pick).
/// A pick with a fit slot keeps its own weight (the fit's scalar is applied in the combine); every other pick is as before.
struct SubfitRoute {
    const short* fit = nullptr;
    int* slot = nullptr;
    float* xbank = nullptr;
    unsigned long long* cnt = nullptr;
};
/// Q1: z[m] = sum_j A[m][j] x[j] (A fp16, r rows of dim) when any of the k picks has a fit slot (slot[i] >= 0); else nothing is done.
void subfit_z(const float* x, const unsigned short* A, const int* slot, int k, int dim, int r, float* z, cudaStream_t s);
/// route() for the T tokens of a window, plus: plan_ptr[t][i] = vram[idx[t][i]] (0: not on the device), each token's x
/// (dim floats) and picks into the request slot, then T and seq (req null: no request, the plan alone).
void route_publish(const float* logits, const float* bias, int n, int k, int T, float route_scale,
                   const unsigned long long* vram, const float* x, int dim, int* idx, float* w,
                   unsigned long long* plan_ptr, Req* req, unsigned seq, cudaStream_t s, const float* bias_vl = nullptr,
                   unsigned vl = 0, int na0 = 0, int na1 = 0, int na2 = 0, Standin* standin = nullptr,
                   const PcieRoute* pc = nullptr, const RouteMask* rmask = nullptr,
                   float* pair_c = nullptr, int* cap_rec = nullptr,
                   const float* pair_err = nullptr, MaskEvs* mev = nullptr, int mev_layer = 0, bool mev_reset = false,
                   unsigned* mcost = nullptr, int mcost_layer = -1, bool fuse_publish = false, float budget_mult = 1.0f,
                   const SubfitRoute* sfr = nullptr);
/// (DS4_LAYER_SUB: budget_mult scales the stand-ins' budget for this layer's picks only; 1 = the shared budget.)
/// (DS4_FUSE_ROUTE, fuse_publish: for a one-token window the kernel's one block also publishes T and seq (publish_kernel's work) after its
/// own request writes, so the separate publish launch is not made; a window of several tokens ignores it and launches publish_kernel.)
/// (DS4_MASK_RESIDENT: mcost [nl][n] u32 (device), mcost_layer >= 0: each of the token's router picks off the card adds one to
/// mcost[mcost_layer][e] - the demand the learner's cost counts. Null: nothing counted.)
/// DS4_STANDIN_BALANCE (opt-in, with pair_c): pair_err [n][n] (the layer's measured relative error per true expert e and stand-in s, -1 until
/// the pair is ready). A ready pair's stand-in is exposed by its error: its risk is weight x error, and at ranks from the floor on the budget
/// is checked against weight x error (the edge rule at floor - 1 keeps the logit gap). Null: the gap, as before.
/// STRATA_STANDIN_LEARN (opt-in): pair_c [n][n] (the layer's correction per true expert e and stand-in s, read where a stand-in is taken)
/// and cap_rec [4] (written: the first stand-in's slot, true expert, stand-in; slot -1 for none) for a decode token of the trunk.
/// standin_capture: dst[e] = part[r * dim + e] where r = *sel (a device int; -1: nothing), part a token's per-slot down outputs.
void standin_capture(const float* part, int dim, const int* sel, float* dst, cudaStream_t s);
/// DS4_PCIE_BALANCE's device wait: returns at once when *need is 0; else spins until *seq_ptr == seq (the copy's flag), and writes the cycles it spun
/// to *wait_cyc (device). Enqueued after route_publish on the stream, before the expert kernels.
void wait_pcie(const int* need, const unsigned* seq_ptr, unsigned seq, unsigned long long* wait_cyc, int* err, long long max_cyc,
               cudaStream_t s);
/// Lookahead: the m picks a later layer will likely make (its gate's logits on this layer's FFN input, the routing's
/// score + bias, the m best of n) into req->ahead[t][off ..) for the T tokens - before route_publish, which publishes them.
/// (rmask: the target layer's DS4_MASK, applied to the guesses by the same rule as the router's picks; null: none.)
void route_ahead(const float* logits, const float* bias, int n, int m, int T, Req* req, int off, cudaStream_t s,
                 const RouteMask* rmask = nullptr);
/// DS4_FUSE_ROUTE: the route_ahead calls of one layer in one launch.  A job is one route_ahead call's arguments (T and req are shared); the
/// jobs must write disjoint req->ahead ranges (the three offsets of a layer do).  false (nothing launched): a job the one-call guard would
/// refuse, no request, or Metal - the caller then makes the separate calls, which is what it did before.
constexpr int kAheadJobs = 3;   // the next layer's guesses, the one after's, the learner's four-ahead row
struct AheadJob {
    const float* logits = nullptr;
    const float* bias = nullptr;
    int n = 0, m = 0, off = 0;
    RouteMask rm;
};
struct AheadJobs {
    AheadJob j[kAheadJobs];
    int n = 0;
};
bool route_ahead_multi(const AheadJobs& jobs, int T, Req* req, cudaStream_t s);
/// The RAM store's picks for the device (a decode token's k plan pointers): those the VRAM table left at 0 whose expert zc_tab has (the
/// slot's device address) are copied into stage slot i (stride apart, `bytes` each) and the plan then points there.
void zc_stage(unsigned long long* plan, const int* idx, const unsigned long long* zc_tab, int k, uint8_t* stage, size_t stride, size_t bytes,
              cudaStream_t s);
/// The row's largest and second largest logits and the largest one's id (as a float; ids below 2^24): out[0..2] = v1, v2, id.  One
/// block (the stand-ins' flip re-check reads it after a decode token).
void logit_top2(const float* logits, int n, float* out, cudaStream_t s);
/// DS4_MASK=learn: out[0] = KL(softmax(exact) || softmax(first)) over the row's n logits (one block, double accumulators, log-sum-exp
/// with the row maxima subtracted; clamped at 0). The flip re-check's divergence between the exact re-run and the first pass.
void logit_kl(const float* exact, const float* first, int n, float* out, cudaStream_t s);
/// Waits (one thread, on the device) until *seq_ptr == seq.
void wait_seq(const unsigned* seq_ptr, unsigned seq, cudaStream_t s);
/// True once if the router (route / route_publish) had no pick to make on this device since the last call - every score it was
/// given NaN (a non-finite gate input) - and clears it; it took a stand-in expert so nothing read out of bounds, but the layer's
/// output is garbage.  Waits for the stream: call it where the host has the stream's results anyway, not per kernel.
bool router_nonfinite_take(cudaStream_t s);
/// A chunk's routed experts as sorted rows: the picks (t, i < k) of T tokens (idx rows kPicks apart) by the virtual
/// slot vs[expert] (n_vs of them: the VRAM slots, then the experts streamed in), each slot's rows in token order:
/// bounds[n_vs + 1], row_tok[r], pos[t][i] (the pick's sorted row, rows kPicks apart).
void moe_sort(const int* idx, int T, int k, const int* vs, int n_vs, int* bounds, int* row_tok, int* pos,
              cudaStream_t s);
/// acc[t] += w[t][i] * y[pos[t][i] - r0] for each pick of t (in pick order) whose sorted row is in [r0, r1).
void moe_combine(float* acc, const float* y, const int* pos, const float* w, int T, int k, int r0, int r1, int dim,
                 cudaStream_t s);
/// rows[t][0] = 1, the rest 0 (the first layer's pre-mix: stream 0).
void init_pre(float* pre, int T, cudaStream_t s);

/// out[t][e] = mean over the hc streams of h[t][s][e] (the DSpark drafter's taps), rows out_stride floats apart.
void hc_mean(const float* h, int T, int hc, int dim, float* out, long long out_stride, cudaStream_t s);
/// out[t][i] = i for i < n, rows `stride` apart (the drafter's block rows as every query's selection).
void iota_rows(int* out, int T, int n, int stride, cudaStream_t s);
/// The DSpark markov head: logits[v] += E[*tok] . H[v] for v < V (E BF16 [V][R], H F16 [V][R]).
void markov_add(float* logits, const uint16_t* E, const uint16_t* H, const int* tok, int V, int R, cudaStream_t s);
/// The same bias with the head quantised to Q8_0 blocks of 32 (34 B a block: F16 d and 32 int8, R a multiple of 32).
void markov_add_q8(float* logits, const uint16_t* E, const uint8_t* Hq, const int* tok, int V, int R, cudaStream_t s);
/// The markov bias over a head group: a member's rows [v0, v0 + vn) of it added to its share of a logits row (erow:
/// the previous token's E row, BF16, on the device) - markov_add's sums; the share's argmax (the greedy sampler's rule)
/// into a host-mapped slot {value, index, seq}; every member's slot of the step -> the global argmax into *tok and its
/// E row (E host-mapped) into erow.
void markov_share(float* logits, const uint16_t* H, const uint16_t* erow, int vn, int R, cudaStream_t s);
void argmax_share(const float* row, int vn, int v0, unsigned* slot, unsigned seq, cudaStream_t s);
void markov_pick(const unsigned* slots, int nm, unsigned seq, int* tok, const uint16_t* E, uint16_t* erow, int R,
                 cudaStream_t s);
/// The DSpark confidence: out[t] = sigmoid(w . [x[t] | E[tok[t]]]) (x rows dim floats, w F32 [dim + R]).
void confidence(const float* x, const uint16_t* E, const int* tok, const float* w, int T, int dim, int R, float* out,
                cudaStream_t s);

/// The pipeline's hand-offs and tensor parallelism, through host-mapped memory (these cards copy peer to peer only
/// through the driver's staging).  xfer_put copies up to 4 segments (16-byte multiples, 16-byte aligned) device ->
/// host-mapped, then (flag given) sets *flag = seq after a system fence (cnt: a device counter of the stream, 0
/// between uses); xfer_get waits on the device until *flag >= seq, then copies host-mapped -> device.
struct Xfer {
    const void* src[4] = {nullptr, nullptr, nullptr, nullptr};
    void* dst[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t bytes[4] = {0, 0, 0, 0};
    int n = 0;
};
void xfer_put(const Xfer& x, unsigned* flag, unsigned seq, unsigned* cnt, cudaStream_t s);
// Windows (WDDM, CUDA and HIP alike) holds launches back until the host waits or queries the stream: the work queued on
// `s` submitted now (cudaStreamQuery, which does not wait).  Elsewhere nothing.  DS4_WIN_SUBMIT=0: off (A/B tests)
void win_submit(cudaStream_t s);
void xfer_get(const Xfer& x, const unsigned* flag, unsigned seq, cudaStream_t s);
/// Waits (one thread) until flags[i * stride] >= seq for i < n (a pipelined chunk's readers have taken a buffer);
/// set_flag: *flag = v after a system fence (a reader's acknowledgement).
void wait_flags(const unsigned* flags, int n, int stride, unsigned seq, cudaStream_t s);
void set_flag(unsigned* flag, unsigned v, cudaStream_t s);
/// A tensor-parallel group's all-reduce: host-mapped rows data[member][slot] (stride floats), flags[member][slot]
/// (32 apart).  x (n floats, n % 4 == 0: this member's partial) -> the sum of the nm members' partials in member order,
/// the same bits on every member; seq counts the group's all-reduces (the same on each member), slot = seq % slots.
struct ArGroup {
    float* data = nullptr;
    unsigned* flags = nullptr;
    size_t stride = 0;
    int nm = 1, slots = 4;
    // three members or more: a reduce-scatter + all-gather (each member sums its chunk of every block's range, in
    // member order, then reads the others' sums) - [slots][stride] sums, [2][nm][slots][kArBlocks][8] flags
    float* sums = nullptr;
    unsigned* bflags = nullptr;
};
constexpr int kArBlocks = 64;
void allreduce(float* x, int n, const ArGroup& a, int mi, unsigned seq, unsigned* cnt, cudaStream_t s);

}  // namespace strata::ds4
