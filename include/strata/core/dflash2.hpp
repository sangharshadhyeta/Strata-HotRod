// include/strata/core/dflash2.hpp - the DFlash2 drafter on the GPU (CUDA and HIP).  The geometry (hidden width, layers, heads, head dim,
// taps, convolution group) comes from the pack's cfg lines: Flash-Next (8 K/V heads of 128) and Qwen4 (2 K/V heads of 128, block-input taps).
//
// incoai/Qwen3.8-Flash-Next-DFlash2 (Apache-2.0) is a block drafter: 5 transformer layers of hidden 2560 that read the target's hidden
// states (the mean of the 4 hyper-connection streams after layers 5, 15, 25, 35, 45) as context and, from the last accepted token plus
// 7 mask tokens, produce 7 draft tokens in one forward pass.  A candidate selector (the head's top-16 per row, a rank-256 bilinear
// score between the previous pick and each candidate) picks the path left to right.  tools/dflash2_pack.py packs it as Q8_0.
//
//   context    taps (5 x 2560 per accepted row) -> fc (12800 -> 2560) -> hidden_norm -> per layer K (norm + rope) and V -> ring slot pos % R
//   block      8 rows: embed(anchor), embed(mask) x 7; per layer
//                rms -> dynamic 2-tap conv (prepare) -> q, k, v -> q/k norm + rope -> attention over the ring + the block's own keys
//                -> o -> conv (finish) + residual -> rms -> conv (prepare) -> gate/up -> silu*up -> down -> conv (finish) + residual
//   selector   final norm -> head over the draft vocabulary (rows 1..7) -> top-16 -> walk
//
// The ring holds only COMMITTED rows (an accepted window row's taps arrive after the verify window), and the block's keys stay outside
// it, so a rejected draft leaves nothing to roll back.  One CUDA graph per context-row count n = 1..8 holds the context update and the
// block; the host stages the positions and the anchor and waits for the 7 drafts.
#pragma once

#include "strata/core/session.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <string>
#include <vector>

namespace strata::core {

class NativeHead;

class Dflash2Drafter {
public:
    static constexpr int kRows = 8;           ///< block rows: the anchor + 7 masks
    static constexpr int kDrafts = kRows - 1;
    static constexpr int kRing = 2064;        ///< K/V slots per layer: the 2048 window + slack for rows written ahead of a rejection

    Dflash2Drafter() = default;
    ~Dflash2Drafter();
    Dflash2Drafter(const Dflash2Drafter&) = delete;
    Dflash2Drafter& operator=(const Dflash2Drafter&) = delete;

    /// Reads the pack (tools/dflash2_pack.py) to the GPU `device` and allocates the ring and the buffers (about 0.8 GB).
    bool load(const std::string& pack_path, int device, std::string& err);
    /// The target's embedding and head (and the draft vocabulary file, "" or missing: the whole head).
    bool bind(const WeightTable& wt, const NativeHead* head, const std::string& vocab_file, std::string& err);
    /// The bytes bind() allocates on top of the native head: the draft vocabulary's head rows and ids (nothing extra without a
    /// vocabulary file) and the selector's logits.  load() has already allocated the pack, the ring and the buffers, so a sizing
    /// that runs after load() needs only this.  Same arguments as bind().
    uint64_t bind_bytes(uint64_t head_row_bytes, int64_t head_rows, const std::string& vocab_file) const;
    /// Tests: an embedding callback and a head given as raw rows of `head_type` (a native_mmvq type).
    using EmbedFn = std::function<void(const int32_t* tokens_dev, int n, float* out, cudaStream_t)>;
    bool bind_raw(EmbedFn embed, const void* head_w, int head_type, int64_t head_rows, const std::vector<int32_t>& vocab, std::string& err);

    /// A new request: the ring is empty again.  (The prompt's counters belong to prompt_begin: the request's reads come before its first reset.)
    void reset() { have_ctx_ = 0; debug_rounds_ = 0; }
    /// STRATA_DF2_DEBUG=1 (opt-in): per request, the prompt rows captured and ingested, the first context and draft positions, and the
    /// accepted count of the first kDebugRounds rounds (debug_accept).  Off: nothing is printed.
    static bool debug_on();
    static constexpr int kDebugRounds = 4;   ///< the rounds per request the debug line reports
    /// One round's accepted rows: `pos` is the window's first position, `accepted` the rows kept of `drafts` drafted rows.
    void debug_accept(int64_t pos, int accepted, int drafts);
    /// Context rows without a draft: `n` rows of taps (device, [n][5 * n_embd]) for positions pos0 ... pos0 + n - 1.
    bool context(const float* taps_dev, int64_t n, int64_t pos0, std::string& err);
    /// The prompt's context (upstream: the prompt's taps feed the ring before the first draft).  The prefill copies the block input of
    /// block_input_layers() for the prompt's last window() positions into prompt_taps() ([window][layers][n_embd], allocated by load).
    /// prompt_begin(n) starts a prompt of n tokens; prompt_note(pos0, count) records the rows a prefill run of [pos0, pos0 + count) wrote
    /// (only a run that continues the recorded rows is kept); draft() ingests the recorded rows that end at its pos0, then its own rows.
    void prompt_begin(int64_t n);
    void prompt_note(int64_t pos0, int64_t count);
    /// A verify window's taps (`rows`: the verifier's tap buffer, rows [0, count) for positions pos0 ...) that fall in the prompt window are
    /// copied into prompt_taps() and recorded like a prefill run (prompt_note).  The prompt's short parts and last tokens are read through the
    /// verify windows (the prefill takes only the long parts), so this is how their rows reach the ring.
    bool prompt_rows(const float* rows, int64_t pos0, int64_t count, std::string& err);
    /// STRATA_DF2_PROMPT (default on; 0 = off, the A/B): with it off the prompt's taps are not used and a merged window is not drafted.
    static bool prompt_context_on();
    /// Ingests the recorded prompt rows when they end at pos0 (the first draft's window); nothing when they do not.  draft() calls it too.
    bool ingest_prompt(int64_t pos0, std::string& err);
    float* prompt_taps() const { return prompt_taps_; }
    int64_t prompt_base() const { return prompt_base_; }
    /// The layers whose block input the taps read: the pack's tap ids + 1 (verify's set_taps rule: a tap id names the block input of the layer after it).
    std::vector<int> block_input_layers() const;
    /// One round: the new context rows (n_new in 1..8: the committed window rows, taps device [n_new][5 * n_embd], positions pos0 ...),
    /// then the block for `anchor` (the last committed token, at pos0 + n_new).  `drafts` / `probs` get kDrafts entries (the
    /// selector's pick and its probability).  The taps pointer must be the same device buffer on every call (graphs are captured on it).
    bool draft(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts, float* probs, std::string& err);

    /// Captures the eight round graphs (n_new = 1..8) on `taps` now, so no round pays for a capture.
    bool prepare(const float* taps_dev, std::string& err);

    uint64_t vram_bytes() const { return vram_; }
    int64_t n_draft_vocab() const { return n_dvocab_; }
    int head_dim() const { return HD_; }
    int n_heads() const { return NH_; }
    int n_embd() const { return N_; }
    const std::vector<int>& tap_layers() const { return taps_; }
    cudaStream_t stream() const { return cs_; }
    /// Diagnostics (STRATA_DF2_DUMP): the final normalized block rows of the last draft(), host copy.
    bool debug_rows(std::vector<float>& rows, std::string& err);

    double ms_draft = 0, ms_gpu = 0, ms_ctx = 0, ms_capture = 0;
    int64_t rounds = 0;

private:
    struct Tensor { std::string name, dtype; int64_t rows = 0, cols = 0; uint64_t off = 0, bytes = 0; };
    const Tensor& find(const std::string& name) const;
    const void* q8(const std::string& name) const { return blob_ + find(name).off; }
    const float* f32(const std::string& name) const { return reinterpret_cast<const float*>(blob_ + find(name).off); }
    /// planar Q8 matrices (1..3 of them, same input width) times the planar activations in xqp_ / xdp_ (ncols columns)
    void gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs, int ncols, cudaStream_t cs, const uint8_t* xq, const float* xd);
    bool record_context(const float* taps, int n, cudaStream_t cs, std::string& err);
    bool record_block(cudaStream_t cs, std::string& err);
    bool capture(int n, const float* taps, std::string& err);
    bool alloc(std::string& err);
    struct Prof;
    Prof* prof_ = nullptr;
    void stamp(const char* name);
    void prof_collect();
    void prof_report() const;
    void prof_free();

    int device_ = -1;
    cudaStream_t cs_ = nullptr;
    std::vector<Tensor> tensors_;
    uint8_t* blob_ = nullptr;
    uint64_t vram_ = 0;
    // The model geometry comes only from the pack's cfg lines: 0 means the key was missing and the load check refuses the pack (no model's
    // shape is assumed here).  rank_ and mask_token_ are the selector's and the vocabulary's, not a model's.
    int N_ = 0, L_ = 0, NH_ = 0, NKV_ = 0, HD_ = 0, I_ = 0, window_ = 0, group_ = 0, rank_ = 256, mask_token_ = 0;
    bool causal_ = false;           ///< the block's attention mask: block row i sees block rows <= i (the pack's cfg causal, else its geometry; STRATA_DF2_CAUSAL)
    float theta_ = 10000.0f, eps_ = 1e-6f;
    /// the dynamic convolutions' row of parameters: two convolutions of two taps over N / group groups each
    int conv_stride() const { return 4 * (N_ / group_); }
    std::vector<int> taps_;
    int64_t vocab_ = 0;

    // target pieces
    EmbedFn embed_;
    const void* head_w_ = nullptr;
    int head_type_ = -1;
    int64_t n_dvocab_ = 0;
    int32_t* dvocab_ = nullptr;
    uint8_t* dhead_ = nullptr;      ///< the draft vocabulary's head rows (owned), or null with head_w_ the whole head
    bool bound_ = false;

    // device buffers
    int32_t* d_meta_ = nullptr;     ///< [0..7] context positions, [8..15] block positions, [16] anchor token, [17] anchor position, [18] first ring position since reset, [24..31] block tokens
    int32_t* h_meta_ = nullptr;     ///< host staging of d_meta_ (mapped; m_meta_ is its device alias)
    int32_t* m_meta_ = nullptr;
    int32_t* h_out_ = nullptr;      ///< pinned: 7 draft tokens then 7 probabilities
    float* hp_out_ = nullptr;
    float *kring_[8] = {}, *vring_[8] = {};
    float *rt_ctx_ = nullptr, *rt_blk_ = nullptr;
    uint8_t* xq_ = nullptr;         ///< the head's q8_1 activations
    uint8_t* xqp_ = nullptr;        ///< planar activations of the drafter's own GEMMs (kernels/dflash2.hpp)
    float* xdp_ = nullptr;
    uint8_t* xqc_ = nullptr;        ///< the same for the context update, which runs beside the block
    float* xdc_ = nullptr;
    cudaStream_t cs2_ = nullptr;    ///< the context update's branch of the round graph
    cudaEvent_t ev_fork_ = nullptr, ev_join_ = nullptr, ev_ctx_[8] = {};
    bool fork_ = false;             ///< recording the forked graph: layer l's attention waits for ev_ctx_[l]
    float *fcy_ = nullptr, *hctx_ = nullptr, *kc_ = nullptr, *vc_ = nullptr;
    float *h_ = nullptr, *xn_ = nullptr, *xc_ = nullptr, *dyn_ = nullptr, *q_ = nullptr, *qn_ = nullptr, *k_ = nullptr, *v_ = nullptr, *kblk_ = nullptr;
    float *ao_ = nullptr, *o_ = nullptr, *gate_ = nullptr, *up_ = nullptr, *mlp_ = nullptr, *part_ = nullptr, *fn_ = nullptr;
    float *logits_ = nullptr, *topval_ = nullptr, *hsel_ = nullptr, *out_prob_ = nullptr;
    int32_t *toptok_ = nullptr, *out_tok_ = nullptr;
    uint32_t* topscratch_ = nullptr;
    cudaGraphExec_t exec_[kRows + 1] = {};
    const float* graph_taps_ = nullptr;
    int64_t have_ctx_ = 0;
    int64_t first_pos_ = 0;         ///< the position of the first ring row since reset(): the attention never reads an earlier slot
    float* prompt_taps_ = nullptr;  ///< the prefill's prompt taps: [window][taps][n_embd] (owned), row p - prompt_base_ = position p
    int64_t prompt_base_ = 0;       ///< the first position of the prompt window (max(0, n - window))
    int64_t prompt_lo_ = 0, prompt_hi_ = 0;   ///< the recorded run of prompt rows [lo, hi) not yet ingested
    int64_t prompt_captured_ = 0;   ///< debug: the prompt rows prefill recorded this request (prompt_note)
    int64_t prompt_ingested_ = 0;   ///< debug: the prompt rows ingested this request (ingest_prompt)
    int debug_rounds_ = 0;          ///< debug: rounds reported this request (debug_accept)
    int64_t debug_draft_pos_ = -1;  ///< debug: the first draft's position this request
    cudaEvent_t ev_a_ = nullptr, ev_b_ = nullptr;
    bool timing_ = false;
};

/// STRATA_DF2_ADAPT=1 (opt-in; off = the window is the whole --spec, as before): the window's depth per round, from the measured
/// acceptance of each draft position.  A draft is judged only when every draft before it was accepted (the serve loop's rule: rows after a
/// rejection are never kept), so the position's rate is its conditional rate q_j = P(draft j+1 accepted | drafts 1..j accepted).  Measured on
/// the 6-prompt set (Qwen4 GSQ-RCO, serve logs in /mnt/nvme/strata-data/qdh/df2_measure, 17 Dec): q_j = 0.81-0.87 for j = 1..7 at temperature 0
/// and 0.80-0.89 at temperature 1, flat, so a deeper window does not judge its tail worse;
/// the depth only pays where a draft costs more verify time than the tokens it adds, and that is the cost model's job.  The expected tokens
/// of a window of t rows are 1 + sum over k < t of P(the first k drafts accepted) = prod_{j<k} q_j, and the round is picked by tokens per ms
/// (the engine's round-time model, DraftPolicy::cost_ms, measured per window size).  Decayed counts, so a change of text moves it.
struct Dflash2DepthModel {
    static constexpr int kPos = Dflash2Drafter::kDrafts;
    static constexpr double kDecay = 0.97;   ///< per judged round: the counts' weight of older rounds
    static constexpr double kPriorQ = 0.8, kPriorN = 4.0;   ///< the prior rate and its weight (rounds)
    double ok[kPos] = {}, n[kPos] = {};
    /// A round with `drafts` (>= 1) drafts of which `accepted` were kept.
    void observe(int drafts, int accepted) {
        for (int j = 0; j < kPos; ++j) { ok[j] *= kDecay; n[j] *= kDecay; }
        for (int j = 0; j < drafts && j < kPos && j <= accepted; ++j) {
            n[j] += 1.0;
            if (j < accepted) ok[j] += 1.0;
        }
    }
    /// The conditional acceptance of draft j + 1 (j = 0 .. kPos - 1).
    double q(int j) const { return (ok[j] + kPriorN * kPriorQ) / (n[j] + kPriorN); }
    /// The window size (1 + drafts, in [1, max_t]) with the most expected tokens per ms; cost_ms[t] is the round time of a window of t rows.
    int pick(int max_t, const double* cost_ms) const {
        int best = 1;
        double best_rate = -1.0, p = 1.0, tokens = 1.0;   // p: P(the first k drafts accepted), k = t - 1; tokens: 1 + sum of p over k < t
        for (int t = 1; t <= max_t && t <= kPos + 1; ++t) {
            if (t > 1) {
                p *= q(t - 2);   // P(the first t - 1 drafts accepted) = P(the first t - 2) * q(draft t - 1)
                tokens += p;     // a window of t rows keeps one more token with that probability
            }
            const double rate = tokens / (cost_ms[t] > 0.0 ? cost_ms[t] : 1.0);
            if (rate > best_rate) { best_rate = rate; best = t; }
        }
        return best;
    }
};

}  // namespace strata::core
