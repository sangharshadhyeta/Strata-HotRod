// include/strata/core/mtp.hpp - plan v0.3 P6: the MTP draft layer on the GPU.
//
// The model ships one multi-token-prediction layer (vLLM 0.30.0 `qwen4_exp` MTP; transcribed and validated in
// `tools/mtp_probe.py`, where it accepts 0.89 / 0.86 / 0.85 of greedy drafts at steps 1-3).  Cell i of its
// sequence pairs the main model's final multi-stream residual at position i with the token at position i+1, at
// rope position i (vLLM's convention); its output predicts the token at position i+2, and its own residual feeds
// the next draft step.
//
//   e = fc_embedding(rms(embed(tok)) * (1+w))           h = fc_hidden per stream(rms_10240(R) * (1+w))
//   R = h + e  ->  attention hyper-connection  ->  QSA attention (own K/V)  ->  MLP hyper-connection  ->
//   MoE (512 experts, top-10, shared expert)  ->  R += y * 2 sigmoid(inject / hc)  ->  final mixer  ->  head
//
// Runtime choices, each a trade of exactness for simplicity that only affects DRAFT quality, never the output
// (the verify window decides every emitted token):
//   * the large projections run as Q8_0 through the multi-column MMVQ (`tools/mtp_rt.py` quantizes them);
//   * the attention is DENSE over every cell the layer has seen - identical to the model's sparse selection
//     below 2,051 cells - so speculative cells (draft steps, rejected window rows) never touch indexer state and
//     are simply overwritten when their positions are processed again;
//   * all 512 routed experts live in VRAM (708 MB) and run through the grouped hit kernels.
#pragma once

#include "strata/core/layer.hpp"
#include "strata/core/pinned_ring.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/iq_kernels.hpp"   // NativeExpertLayout: a native (ggml-type) expert blob, the trunk's layout

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

class NativeHead;
struct MtpSlotLoader;   // STRATA_MTP_SLOTS: the host loader (mtp.cpp)

class MtpDrafter {
public:
    MtpDrafter() = default;
    ~MtpDrafter();
    MtpDrafter(const MtpDrafter&) = delete;
    MtpDrafter& operator=(const MtpDrafter&) = delete;

    /// Loads `rt_dir` (from tools/mtp_rt.py) and allocates the layer's K/V and buffers for up to `max_t` rows.
    /// Call before the VRAM expert tier is sized: this takes ~0.9 GB.
    bool load(const std::string& rt_dir, const ModelGeometry& g, SessionState& ss, int max_t, std::string& err,
              int64_t window = 32768, const MtpDrafter* shared = nullptr);
    /// The prompt's length: prefill() skips the cells the attention window can never reach again.
    void set_prompt_len(int64_t n) { prompt_len_ = n; }
    /// STRATA_ROUTE_RESIDENT_MTP=1 (EXPERIMENTAL, opt-in, changes the output): the draft layer's router is biased like
    /// the verifier's STRATA_ROUTE_RESIDENT, with `res_row` (a device residency row of 512 experts: slot or -1) as the
    /// table.  nullptr switches it off.
    void set_route_resident(const int32_t* res_row, float margin, int lo, int hi) {
        rr_res_ = res_row; rr_margin_ = margin; rr_lo_ = lo; rr_hi_ = hi;
    }
    /// At most this many drafts per round (below max_t - 1): a window longer than the MTP's comes from elsewhere.
    void set_max_drafts(int k) { max_drafts_ = k; }
    /// --mtp-hnorm stream (opt-in; before the first draft or prefill): pre_fc_norm_hidden normalizes each
    /// hyper-connection stream on its own, as llama.cpp's qwen4exp MTP graph does, instead of one RMS over all four.
    void set_hnorm_per_stream(bool on) { hnorm_stream_ = on; }
    bool hnorm_per_stream() const { return hnorm_stream_; }
    /// --mtp-q4 (opt-in; before load): the draft layer's Q8_0 projections and its draft head run from 4-bit (Q4_0)
    /// copies made at load/bind - fewer bytes per draft step; drafts only, the verify window decides every token.
    /// (The prompt path's batched K/V pass keeps the Q8_0 originals.)
    void set_q4(bool proj, bool head) { q4_ = proj; q4_head_ = head; }
    /// --mtp-draft-vocab FILE (opt-in; before bind): the draft head's token subset from FILE instead of
    /// rt/draft_vocab.bin (e.g. data/draft_vocab_en.bin, 40K tokens)
    void set_draft_vocab(const std::string& path) { dvocab_path_ = path; }
    /// STRATA_MTP_TOP2=1 (diagnostic): draft j's runner-up token in the last draft() (-1 = unknown)
    static bool top2_env();
    int32_t top2(int j) const { return j >= 0 && j < (int) top2_.size() ? top2_[(size_t) j] : -1; }
    int max_t() const { return max_t_; }
    uint64_t vram_bytes() const { return vram_; }
    /// The draft layer's K/V state (read-only: --serve's STRATA_STATE_HASH check hashes it)
    const QsaState& kv_state() const { return st_; }
    /// KV streaming: refill the ring of the drafter's window from its host copy for a sequence that continues at
    /// `upto` (a conversation-cache resume). No-op unless the drafter's K/V is a ring.
    void kv_restore(int64_t upto);
    /// The VRAM bind() will allocate for a native head of `head_row_bytes` per vocabulary row: the draft logits and
    /// the draft head over rt/draft_vocab.bin's subset.  The expert cache is sized before bind(), so it reserves this.
    uint64_t bind_bytes(uint64_t head_row_bytes, int64_t n_vocab) const;
    /// The main model's embedding and head, and the verify window's final residuals (T rows, hc*n_embd each).
    bool bind(const WeightTable& wt, const NativeHead* head, const float* window_R, std::string& err,
              const MtpDrafter* shared = nullptr);
    // STRATA_MTP_ISOLATE=1: the trunk's buffer is kept as trunk_R_ and the drafter's window stays its own (win_priv_)
    void set_window_R(const float* window_R) { trunk_R_ = window_R; if (!isolate_) window_R_ = window_R; }

    /// Prompt cells [cell0, cell0 + n): residual rows `R_rows` (device, hc*n_embd each) and `next_tokens` (host,
    /// the token at position cell+1).  Runs in batches of up to max_t rows.  `sync` false: returns without waiting
    /// for the drafter's stream (the caller orders on it: `stream()`).
    bool prefill(const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err,
                 bool sync = true);
    /// --pipeline-windows: capture the prefill graphs and size its input records for windows of up to max_t rows now,
    /// so a later prefill(sync = false) of a window neither captures nor allocates (both wait for the device).
    bool prepare_prefill(std::string& err);
    /// A prompt read beside running batch windows (STRATA_PIPED_CONCURRENT): the prompt pass's graphs captured and its
    /// input records sized for chunks of up to n rows now, with nothing in flight.  On the read's thread a capture or
    /// a free waits for the device, whose windows wait for the main thread's doorbell service (#31).
    bool reserve_prefill(int64_t n, std::string& err);
    cudaStream_t stream() const { return cs_; }

    /// PARK / UNPARK (opt-in; between requests only, never while a round, a prefill or a chain is in flight).  park() frees
    /// every device allocation the drafter made at load/bind/prepare (the dense blob, the routed experts, the K/V state,
    /// the buffers, the draft head, the sampler's buffers), destroys its graphs, streams and events, and frees its mapped
    /// staging; unpark() replays the same calls (load, bind, reserve_prefill, prepare_chain), so the drafter is then as after
    /// a fresh load: its graphs are captured lazily again by the first draft(), and its K/V state is zero.
    /// The owner must re-read stream(), kv_state(), and the tensor accessors after unpark (none is cached by this class).
    /// Refused (with a reason in err): a shared drafter, a slot drafter (STRATA_MTP_SLOTS / ZC), the look-ahead learner,
    /// STRATA_MTP_ISOLATE, STRATA_MTP_TALLY, and a chain in flight.  freed_mib / restored_mib: the device free memory
    /// change as cudaMemGetInfo reports it; ms: the wall time of the call.
    bool park(std::string& err, double* freed_mib = nullptr, double* ms = nullptr);
    bool unpark(std::string& err, double* restored_mib = nullptr, double* ms = nullptr);
    bool parked() const { return parked_; }
    /// set_park_pinned(true) (opt-in, before park): park() keeps a pinned host copy of the routed experts (RAM = their size)
    /// and unpark() copies it up instead of re-reading experts.bin.  Off (default): unpark re-reads the pack.
    void set_park_pinned(bool on) { park_pin_ = on; }

    /// One round: catch-up over T cells from `p` (rows = the window's final residuals, `tokens` = the window's
    /// argmaxes: row t pairs R_{p+t} with the token at p+t+1), then the draft chain from row `a` (the last
    /// accepted row) for T-1 drafts at cells p+a+1 ...  `drafts` gets T-1 tokens.
    bool draft(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err,
               float* probs = nullptr, float min_p = 0.0f, int* n_drafts = nullptr);

    /// The first round: one cell (`cell`) from `R_row` (device) and `token` -> T-1 drafts.
    bool draft_first(int T, const float* R_row, int32_t token, int64_t cell, int32_t* drafts, std::string& err,
                     float* probs = nullptr, float min_p = 0.0f, int* n_drafts = nullptr);

    /// COUPLED DRAFT SAMPLING (core/coupled_draft.hpp; STRATA_SPEC_COUPLED=1, set up by bind()): the request's
    /// sampling.  A sampled request (temperature > 0, not greedy) then drafts by SAMPLING with the target's chain and
    /// the target's Philox draw for the verifying row, and `probs` is the draft's probability under that chain; a
    /// greedy one keeps the argmax drafts and their graphs.  A no-op when the switch is off.
    void set_draft_sampling(const strata::kernels::SamplerParams& sp);
    /// Coupled mode with penalties: the history the next draft() chain starts from - what the session holds after the
    /// window's commit (`tail`) and the window's pick at its last accepted row (`next`, the next window's row 0).
    void set_draft_history(const int32_t* tail, int64_t n_tail, int32_t next);
    void set_ple_session(SessionState* s) { ple_ss_ = s; }
    bool coupled() const { return coupled_active_; }
    /// PROBABILISTIC DRAFT ACCEPTANCE (core/spec_prob.hpp, STRATA_SPEC_PROB=1): this request's drafts are SAMPLED from
    /// q and each draft j's distribution is in spec_q() + j * kSpecQStride (ids, -1 terminated; then float bits),
    /// valid on the host once draft() has returned.  False for greedy requests and where the mode is off.
    bool prob() const { return coupled_active_ && h_q_ != nullptr; }
    const int32_t* spec_q() const { return h_q_; }

    /// STRATA_MTP_LA=1 (opt-in): the drafter's router weight (bf16 [experts() x n_embd]): the verify window's learner applies it to a main layer's input.
    const uint16_t* gate_weight() const { return bf16("mlp.gate.weight"); }
    /// The drafter's own routed experts and top-k (its experts.txt; the shape its MTP slots and its look-ahead run at).
    int64_t experts() const { return ne_; }
    int64_t top_k() const { return k_; }
    /// STRATA_MTP_SLOTS is on (the learner needs the slot loader).
    bool slots_on() const { return slots_n_ > 0; }
    /// STRATA_MTP_LA: turns the drafter's learner on or off.  On needs the slots, a drafter whose round graphs are not captured yet (their
    /// label is part of them) and the learner (la_mtp_alloc, with experts() and top_k()); false otherwise (the reason is not kept: the caller
    /// says the feature is off).
    bool set_la_mtp(bool on);
    /// STRATA_MTP_LA_LOADS (default 4, 0..16): the predicted experts loaded per window at most.
    static int la_loads();

    // ---- --pipeline-windows 2: the chain as one asynchronous launch (the round and its steps back to back, no host
    // wait), its first `n_force` steps fed the given tokens instead of their own picks (teacher forcing: the drafts of
    // a window already in flight), each output read once the event after its step has completed.
    /// Before `load`: the round/step graphs get the forcing kernel (a no-op while its token is -1), and the drafter's
    /// stream the highest priority (STRATA_MTP_PRIORITY=0: the default priority).
    void set_force_capture(bool on) { force_on_ = on; }
    /// The rows the next round reads (null: the bound `window_R`), copied into the bound buffer before the round.
    void set_source_R(const float* rows) { src_R_ = rows; }
    /// Capture the round graphs for T = 1..max_t and every step graph now (a capture syncs the drafter's stream).
    bool prepare_chain(std::string& err);
    /// The catch-up over T cells from `p` (as draft()), then `n_out` outputs from row `a`: output j is the chain's
    /// own pick, and step j (1 <= j <= n_force) takes force[j - 1] as its input token instead of output j - 1.
    /// `n_early`: an event after each of the first `n_early` outputs (chain_outputs_ready).
    bool chain_launch(int T, const int32_t* tokens, int64_t p, int a, const int32_t* force, int n_force, int n_out,
                      int n_early, std::string& err);
    /// 1: every output is in chain_tok()/chain_prob(); 0: still running; -1: an error.
    int chain_poll(std::string& err);
    /// How many of the chain's first outputs (up to `n_early`; all of them once the chain is done) have landed in
    /// chain_tok()/chain_prob(); -1: an error.  A window's size is often decided by its first outputs (a draft below
    /// spec_min_p ends it), so the next launch need not wait for all of them.
    int chain_outputs_ready(std::string& err);
    bool chain_live() const { return chain_live_; }
    const int32_t* chain_tok() const { return chain_tok_; }
    const float* chain_prob() const { return chain_prob_; }

    double ms_draft = 0, ms_prefill = 0;
    double ms_src = 0;      ///< the host time spent staging the source rows (a cross-card copy when the drafter is on another card)
    int64_t n_src = 0;
    int64_t rounds = 0;

    /// E-9: the prompt path computes this layer's prompt K/V in batches (Prefill::draft_kv): its tensors, its K/V
    /// state, the first cell a round can still read, its device, and a wait for its own stream.
    const float* tensor_f32(const char* name) const { return f32(name); }
    const uint16_t* tensor_bf16(const char* name) const { return bf16(name); }
    const void* tensor_q8(const char* name) const { return q8(name); }
    QsaState& kv_state_rw() { return st_; }
    int64_t first_needed() const { return (window_ > 0 && prompt_len_ > 0) ? prompt_len_ - window_ - 64 : 0; }
    int device() const { return device_; }
    bool idle(std::string& err) {
        if (cs_ && cudaStreamSynchronize(cs_) != cudaSuccess) { err = "mtp: its stream failed"; return false; }
        return true;
    }
#if defined(STRATA_GPU_SYCL)
    /// SYCL engine: capture the round, step and prompt graphs at load rather than on first use (see Verifier::warm)
    bool warm(std::string& err) {
        for (int T = 1; T <= max_t_; ++T)
            if (!capture_round(T, false, err) || !capture_prefill(T, err)) return false;
        for (int j = 1; j < std::min(max_t_ - 1, max_drafts_); ++j)
            if (!capture_step(j, false, err)) return false;
        return true;
    }
#endif

private:
    bool record_forward(int T, int step_row0, cudaStream_t cs, std::string& err);
    /// The layer's front for T rows at step rows [row0, +T): the embedding, the fc projections, the attention
    /// hyper-connection read (R_, inj_, mixed_) and the K/V appended.
    bool record_front(int T, int row0, cudaStream_t cs, std::string& err);
    /// The rest for row 0 at step row `step_row`: the attention from the q projection, the MLP, the final mixer,
    /// the head, the draft and its probability.  Needs row 0's R_, inj_ and mixed_ (its q8_1 rows in xq_).
    bool record_rest(int step_row, cudaStream_t cs, std::string& err);
    void norm_rope(float* data, const float* gamma, int rows, int cols, const int32_t* p, cudaStream_t cs);
    bool capture_prefill(int T, std::string& err);
    bool capture_prefill_dev(int T, std::string& err);   ///< E-4: without the mapped staging (inputs copied on device)
    bool capture_round(int T, bool coupled, std::string& err);
    bool capture_step(int j, bool coupled, std::string& err);
    cudaGraphExec_t step_exec_[9] = {};
    // coupled draft sampling: its own round/step graphs (the argmax ones stay as they were), the request's
    // parameters and the penalty ring (mapped staging + device copies), the split scratch, token id -> subset index
    bool setup_coupled(std::string& err);
    cudaGraphExec_t round_exec_c_[9] = {};
    cudaGraphExec_t step_exec_c_[9] = {};
    bool coupled_ok_ = false, coupled_active_ = false;
    bool coupled_rec_ = false;   ///< record_forward: the full layer ends in the coupled sampler (draft coupled_j_)
    int coupled_j_ = 0;
    strata::kernels::SamplerParams *h_cparams_ = nullptr, *m_cparams_ = nullptr, *cparams_ = nullptr;
    int32_t *h_chist_ = nullptr, *m_chist_ = nullptr, *cring_ = nullptr, *dinv_ = nullptr;
    int32_t *h_q_ = nullptr, *m_q_ = nullptr;   ///< STRATA_SPEC_PROB: the drafts' q lists (mapped, max_t_ rows)
    void* cscratch_ = nullptr;
    const float* f32(const char* name) const;
    const uint16_t* bf16(const char* name) const;
    const void* q8(const char* name) const;

    const ModelGeometry* g_ = nullptr;
    SessionState* ss_ = nullptr;
    SessionState* ple_ss_ = nullptr;
    const WeightTable* wt_ = nullptr;
    const NativeHead* head_ = nullptr;
    const float* window_R_ = nullptr;
    // STRATA_MTP_ISOLATE=1 (debug): win_priv_ is the drafter's own window (max_t_ rows, carved in the arena at load);
    // trunk_R_ is the trunk's window; staged_: draft_first wrote this round's rows into win_priv_
    float* win_priv_ = nullptr;
    const float* trunk_R_ = nullptr;
    bool isolate_ = false, staged_ = false;
    bool stage_private_R(int T, std::string& err);   ///< isolate: this round's rows into win_priv_
    int max_t_ = 0;
    int64_t ne_ = 512;   ///< the drafter's routed experts (its experts.txt; 512 for QFN's Q2_0 pack)
    int64_t k_ = 0;      ///< the drafter's experts per token (experts.txt "top_k"; the session's k for a dir that does not record it)
    bool k_recorded_ = false;   ///< k_ is the drafter's own (recorded, or QFN's pinned top-10); slots need it
    uint64_t blob_ = 0;  ///< bytes of one routed expert in experts.bin (set by load)
    bool native_ = false;                             ///< the experts are a native ggml-type blob (experts.txt): the trunk's grouped kernel
    strata::kernels::NativeExpertLayout native_L_{};  ///< that blob's layout (native_expert_layout), when native_
    int device_ = -1;   ///< the device `load` ran on: the public calls switch to it (layer split)
    int max_drafts_ = 1 << 30;
    bool hnorm_stream_ = false;
    bool q4_ = false, q4_head_ = false;
    uint8_t* dense4_ = nullptr;              ///< --mtp-q4: Q4_0 copies of the Q8_0 tensors
    std::vector<std::pair<std::string, uint64_t>> q4_off_;
    int dhead_type_ = -1;                    ///< the draft head subset's ggml type (the main head's, or Q4_0)
    std::string dvocab_path_;
    std::string vocab_file() const { return dvocab_path_.empty() ? rt_dir_ + "/draft_vocab.bin" : dvocab_path_; }
    /// a projection's weights for the draft layer's own pass: the Q4_0 copy under --mtp-q4, else the Q8_0 original
    const void* wq(const char* name, int& type) const;
    bool make_q4_dense(const std::vector<uint8_t>& blob, std::string& err);
    bool make_q4_head(std::string& err);
    void record_top2(int j);
    std::vector<int32_t> top2_, dvocab_host_;
    std::vector<float> lg_host_;
    // --pipeline-windows 2 (chain_launch)
    bool stage_source_R(int T, std::string& err);   ///< set_source_R's rows into the bound buffer
    bool force_on_ = false, chain_live_ = false;
    const float* src_R_ = nullptr;
    int32_t *h_force_ = nullptr, *m_force_ = nullptr;   ///< the forced tokens (mapped), -1 = the step's own pick
    cudaEvent_t ev_chain_ = nullptr;
    cudaEvent_t ev_step_[8] = {};                       ///< after each of the first n_early outputs
    int steps_seen_ = 0, chain_n_ = 0, chain_early_ = 0;
    int32_t chain_tok_[8] = {};
    float chain_prob_[8] = {};
    int64_t n_vocab_ = 0;
    uint64_t vram_ = 0;
    cudaStream_t cs_ = nullptr;
    cudaGraphExec_t prefill_exec_[9] = {};
    cudaGraphExec_t prefill_dev_exec_[9] = {};
    PinnedRing pf_ring_;          ///< #1996: the records above go up from a pinned slot, not from the pageable vector they are built in
    int32_t* pf_dev_ = nullptr;   ///< E-4: a prompt's rows' token / step / position records, uploaded at once
    int64_t pf_cap_ = 0;          ///< its capacity in ints
    cudaStream_t side_ = nullptr;                    // the shared expert's branch of the draft graphs (CUDA)
    cudaEvent_t sh_fork_ = nullptr, sh_join_ = nullptr;
    cudaGraphExec_t round_exec_[9] = {};

    // park / unpark state (see park()): what unpark() replays, and the optional pinned copy of the experts
    void release_device_();
    bool park_pin_ = false, parked_ = false, bound_ = false, chain_prep_ = false;
    int64_t window_arg_ = 0;          ///< load's window (unpark replays it)
    int64_t reserve_n_ = 0;           ///< reserve_prefill's n (unpark replays it; 0 = never reserved)
    uint8_t* host_experts_ = nullptr; ///< park_pin_: a pinned copy of the routed experts (experts_ at park time)

    struct Tensor { std::string name, kind; int64_t rows = 0, cols = 0; uint64_t off = 0, bytes = 0; };
    std::vector<Tensor> tensors_;
    uint8_t* dense_ = nullptr;
    uint8_t* experts_ = nullptr;
    // Slot drafters borrow immutable weights and head; each still owns its state and scratch.
    bool owns_weights_ = true;
    bool owns_draft_head_ = true;
    void* state_arena_ = nullptr;
    QsaState st_;
    void* arena_ = nullptr;

    // mapped staging: tokens, step records (2*max_t rows), positions per head (2*max_t rows), the selected row,
    // the drafts out
    int32_t *h_tok_ = nullptr, *m_tok_ = nullptr, *h_step_ = nullptr, *m_step_ = nullptr;
    int32_t *h_pos_ = nullptr, *m_pos_ = nullptr, *h_row_ = nullptr, *m_row_ = nullptr;
    int32_t *h_out_ = nullptr, *m_out_ = nullptr;
    float *h_prob_ = nullptr, *m_prob_ = nullptr;   // each draft's probability under the draft layer
    // the draft head: the main head's rows for a token subset (rt/draft_vocab.bin), or the whole head
    uint8_t* dhead_ = nullptr;
    int32_t* dvocab_ = nullptr;
    int64_t n_dvocab_ = 0;
    std::string rt_dir_;
    int64_t window_ = 0;        // attention over the last window_ cells (0 = every cell)
    int64_t prompt_len_ = 0;
    const int32_t* rr_res_ = nullptr;
    float rr_margin_ = 0.0f;
    int rr_lo_ = 6, rr_hi_ = 9;
    float* probs_ = nullptr;
    uint8_t* arg_scratch_ = nullptr;   ///< argmax_rows' and row_top_prob_split's partials and counters
    uint8_t* top_scratch_ = nullptr;
    // device
    int32_t *tok_ = nullptr, *step_ = nullptr, *pos_ = nullptr, *row_ = nullptr, *ident_ = nullptr;
    float *Rin_ = nullptr, *R_ = nullptr, *emb_ = nullptr, *en_ = nullptr, *e2_ = nullptr, *hn_ = nullptr, *h2_ = nullptr;
    float *mixed_ = nullptr, *inj_ = nullptr, *inj2_ = nullptr, *lo_ = nullptr, *rs_ = nullptr, *bo_ = nullptr;
    float* xn_ = nullptr;
    /// gr_read's scratch of the drafter's own (not the session's ss.block.gr: the last stage's verifier uses that one,
    /// and with --pipeline-windows a chain and that stage's window can run on the card at once)
    strata::kernels::GrWorkspace own_gr_;
    uint8_t* xq_ = nullptr;
    float *qfull_ = nullptr, *qcur_ = nullptr, *kcur_ = nullptr, *vcur_ = nullptr, *attn_ = nullptr, *attn32_ = nullptr;
    float* attn_scratch_ = nullptr;
    float *logits_ = nullptr, *w_ = nullptr, *shared_ = nullptr, *parts_ = nullptr, *y_ = nullptr, *sample_ = nullptr;
    int32_t *ids_ = nullptr, *hit_slot_ = nullptr, *hit_dst_ = nullptr, *hit_count_ = nullptr, *out_ids_ = nullptr;
    uint8_t* hit_xq_ = nullptr;
    unsigned long long* grp_ptr_ = nullptr;
    int32_t *grp_start_ = nullptr, *grp_counts_ = nullptr;
    float* hit_xs_ = nullptr;
    void* hit_scratch_ = nullptr;
    float* sh_scratch_ = nullptr;
    uint16_t* x_bf16_ = nullptr;
    float* head_logits_ = nullptr;
    float* dummy_inj_ = nullptr;
    int64_t cap_ = 0, attn_scratch_floats_ = 0;

    // ---- the sparse indexer: the drafter's own layer attends over the trunk's top-k selection when its rt dir carries
    // self_attn.indexer.* (load decides; record_front appends the keys, record_rest selects and attends).
    bool indexer_ = false;             ///< false: dense attention over ident_
    int64_t max_blocks_ = 0;           ///< pooled-key rows of st_: max_cells / idx_block + 2
    float *idx_raw_ = nullptr;         ///< T raw indexer keys (idx_key_dim each), the append's input
    float *qidx_ = nullptr;            ///< the draft row's indexer query (idx_q_heads * idx_key_dim), normed and rotated
    float *iscores_ = nullptr;         ///< the draft row's block scores (max_blocks_)
    int32_t *sel_ = nullptr;           ///< the draft row's selected cells, ascending (cap_ ids)
    // the indexer tail's snapshots (verify.cpp's tail_snap_ pattern): row m is the tail after cell idx_end_ + m, written by
    // the round's graph (m = 0: its window's last cell; m = j: chain step j's cell). The next round restores row m = p - 1 -
    // idx_end_ before its first append, so the frontier block's pooled key is the accepted sequence's.
    float* idx_snap_ = nullptr;        ///< (max_t + 1) tails, idx_block - 1 rows of idx_dim each
    int64_t idx_end_ = 0;              ///< the last round's window end cell
    bool idx_round_ = false;           ///< a round ran since the last prefill: the snapshots above are its
    bool tail_snapshot(int m, cudaStream_t cs);
    bool tail_for_round(int64_t p, int T, cudaStream_t cs, std::string& err);

    // ---- STRATA_MTP_SLOTS=<n> (opt-in): only n of the 512 drafter experts are on the GPU, in slots 0..n-1.  A pick whose
    // expert is resident uses its slot; a miss takes a stand-in (mtp_slot_remap, native_router.cu).  A rank 0-1 miss is
    // loaded by the host loader thread from experts.bin and installed between rounds (slot_service), evicting by CLOCK.
    bool slots_load(const std::string& rt_dir, std::string& err);   ///< experts_ as n slots, the maps, the loader thread
    void slot_service();     ///< the host's share of a round: installs, evictions, wants; a no-op while the stream is busy
    void slot_stop();       ///< joins the loader, frees its buffers, prints the stats line (destructor)
    void slot_service_zc();  ///< STRATA_MTP_ZC: slot_service's share in zero-copy mode (no loader: wants are installed from the pinned RAM copy)
    // ---- STRATA_MTP_ZC=1 (opt-in, with STRATA_MTP_SLOTS): a drafter expert that is not in a slot is computed exactly from its pinned RAM copy
    // (zc_h_, all 512 experts, mapped; zc_d_ its device address).  h_ptr_/d_ptr_ (512 u64): each expert's blob address, its slot or its RAM copy;
    // the grouping reads d_ptr_ (moe_group_ptr).  Set in slots_load; no loader thread in this mode.
    bool zc_on_ = false;
    uint8_t* zc_h_ = nullptr;
    uint8_t* zc_d_ = nullptr;
    unsigned long long* h_ptr_ = nullptr;
    unsigned long long* d_ptr_ = nullptr;
    int zc_installs_ = 8;            ///< STRATA_MTP_ZC_INSTALLS: the wanted experts copied into slots per round at most
    int slots_n_ = 0;
    bool slots_default_ = false;     ///< the slots came from the default (STRATA_MTP_SLOTS unset): no RAM copy -> the whole drafter
    int32_t* d_slot_ = nullptr;      ///< device: expert id -> slot or -1 (512 int32)
    int32_t* h_slot_ = nullptr;      ///< pinned host copy of d_slot_ (512 int32)
    std::vector<int> expert_of_;     ///< slot -> the expert it holds (-1 none)
    uint8_t* ref_h_ = nullptr;       ///< mapped: CLOCK reference bit per slot (set by the remap kernel on a hit)
    uint8_t* ref_d_ = nullptr;
    int32_t* want_h_ = nullptr;      ///< mapped: the rank 0-1 misses the kernel saw (4096 entries)
    int32_t* want_d_ = nullptr;
    unsigned int* want_n_h_ = nullptr;   ///< mapped: how many misses were written (may exceed the entries)
    unsigned int* want_n_d_ = nullptr;
    unsigned long long* st_h_ = nullptr; ///< mapped: 20 counters, picks[r] at r, hits[r] at 10 + r
    unsigned long long* st_d_ = nullptr;
    unsigned int want_read_ = 0;
    int clock_hand_ = 0;
    uint64_t slot_loads_ = 0, slot_rounds_ = 0;
    std::vector<bool> pending_;      ///< host: an expert requested from the loader and not yet installed
    MtpSlotLoader* slot_ld_ = nullptr;

    // ---- STRATA_MTP_LA=1 (opt-in, with STRATA_MTP_SLOTS): the drafter's first step is predicted by a learner (native_router.cu la_mtp_*).
    // Its round graph writes the label (the first draft's router logits), each round takes its source row, and the loader reads the window's
    // predictions and loads the predicted experts that are not resident.
    bool la_mtp_on_ = false;          ///< set_la_mtp(true) before the round graphs are captured
    bool la_label_rec_ = false;       ///< capture_round: the record_rest that routes the round's first draft (the label)
    bool la_label_ready_ = false;     ///< a round was entered: its label is written by its graph; the next entry runs its batch
    bool la_mtp_entry(int a, std::string& err);   ///< at a round's entry (draft, chain_launch): the last batch, this round's source row
};

}  // namespace strata::core
