// include/strata/prefill/prefill.hpp - plan v0.3 P5: batched prompt processing.
//
// The prompt's positions [pos0, pos0 + n) are processed in chunks of `chunk` tokens through all 48 layers, leaving
// the session state (GDN recurrence and conv state, QSA KV pools and indexer, PLE history) where the token path
// would have left it; the decode loop then continues with the next token.  Per layer: the projections are
// tensor-core GEMMs (quantized weights dequantized to FP16 on the fly, BF16 weights as they are), the recurrences
// walk the chunk inside one kernel, and the routed experts are grouped by expert: resident ones are read from the
// VRAM tier, the others streamed from the host arena through a pinned ring on a copy stream.
//
// Requires the native weights (`--native`): every quantized projection must carry its GGUF blocks.
#pragma once

#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/session.hpp"
#include "strata/core/weights.hpp"

#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <string>

namespace strata::core { class PeerExperts; }
namespace strata::kernels::cpu { class ExpertPool; }
namespace strata::kernels { struct LoopVisit; }

namespace strata::prefill {

struct PrefillStats {
    int64_t tokens = 0;
    int64_t chunks = 0;
    double ms_total = 0;
    double ms_experts_host = 0;     ///< host time staging non-resident experts
    int64_t experts_streamed = 0;   ///< expert blobs copied host -> device
    int64_t experts_dma = 0;        ///< ...of which straight from the pinned arena (no CPU copy)
    int64_t experts_resident = 0;   ///< expert-layer groups served from the VRAM tier
    int64_t experts_direct = 0;     ///< ...of which MMQ read in their cache slots, not gathered (STRATA_MMQ_DIRECT=1)
    int64_t experts_cpu = 0;        ///< ...computed on the CPU pool instead of streamed (STRATA_PREFILL_CPU_SHARE)
    double cpu_share = 0;           ///< ...the share of the streamed ones it took last (measured by default)
    double ms_ple = 0;
};

}  // namespace strata::prefill
namespace strata::core { class MtpDrafter; }
namespace strata::prefill {

class Prefill {
public:
    /// E-9: the draft layer's K/V for prompt cells [cell0, cell0 + n) from their final residual rows `R_rows`
    /// (device) and `next_tokens` (host: the token at cell+1), in batches through this path's GEMMs and its idle
    /// scratch - call it from on_chunk.  false with `err` empty: not applicable here (a ring or hybrid K/V, another
    /// device, too little scratch; STRATA_MTP_BATCH=0), the caller runs the drafter's own pass.  Not bit-identical to
    /// that pass (FP16 GEMMs instead of Q8_1 activations): the drafts may differ, never the target's tokens' logits.
    /// `why` (optional): on a decline (false, `err` empty) the reason, a static string.
    bool draft_kv(core::MtpDrafter& mtp, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0,
                  std::string& err, const char** why = nullptr);
    Prefill();
    ~Prefill();
    Prefill(const Prefill&) = delete;
    Prefill& operator=(const Prefill&) = delete;

    /// Frees every buffer, stream and event `init` made (as the destructor does) and starts over empty, so `init` can
    /// run again - with a smaller chunk when the first one did not fit.  The stage range (`set_stage`) and the
    /// callbacks stay.  The device `init` ran on must be current.
    void reset();

    /// `host_res`: the static residency table (n_layers x n_expert, slot or -1) or null; `cache` its slots.
    /// `borrow`/`borrow_bytes`: device memory to carve every buffer from (the top slots of the expert cache,
    /// lent for the prompt and refilled after it); null = allocate normally.
    bool init(const core::WeightTable& wt, const core::ModelGeometry& g, core::SessionState& ss,
              core::ExpertSource* src, const core::ExpertCache* cache, const int32_t* host_res, int64_t chunk,
              void* stream, std::string& err, void* borrow = nullptr, uint64_t borrow_bytes = 0,
              bool borrow_spill = false);

    /// With borrowed buffers: lay them out again for chunks of `chunk` tokens (at most `init`'s) in `borrow` - a
    /// request lends only the slots its prompt needs.  The stream must be idle (between prompts).
    bool relayout(int64_t chunk, void* borrow, uint64_t borrow_bytes, std::string& err);
    int64_t chunk() const;

    /// The share of the streamed experts' bytes DMA-able straight from pinned RAM (1 = all).  Sizes the streamed
    /// ring (a big one only pays when the copy engine, not the host copies, is the limit); set before bytes_needed.
    static void set_pinned_share(double share);
    static double pinned_share();
    /// The chunk size from which a chunk streams every expert the GPU does not hold, routed or not; a smaller one
    /// stages only the experts it routes to.  1024, or STRATA_PREFILL_STREAM_MIN, or the CPU share's limit once that
    /// is armed (3072 when STRATA_PREFILL_CPU_SHARE is set).
    static int64_t stream_all_min_tokens();
    /// The pinned host memory a layer-major prompt of `n_tokens` allocates (its residual, row scales and xn16 images, the
    /// bf16x2 low part counted): what the page-cache warm must leave free for the longest prompt --max-context allows.
    static uint64_t layer_major_host_bytes(int64_t n_tokens);
    static uint64_t layer_major_host_bytes(const core::ModelGeometry& g, int64_t n_tokens);
    /// The residual state a layer-major prompt keeps per token of `n_tokens` (R, and the loop's checkpoints), without the loop's pass-1
    /// record: the part layer_major_host_bytes counts that the device-side sizing uses (generate's loan tail of extra slots).
    static uint64_t layer_major_state_bytes(int64_t n_tokens);
    static uint64_t layer_major_state_bytes(const core::ModelGeometry& g, int64_t n_tokens);
    /// The RAM the layer-major residuals must leave free (generate sets --conversation-cache-min-free-mib; default 2560 MiB).
    static void set_host_floor_bytes(uint64_t bytes);
    static uint64_t host_floor_bytes();
    /// The RAM margin the layer-major give-back adds on top of what a pass needs (generate's serve loop sets it: the largest
    /// one-request drop in available RAM it has measured, learned across starts in ram-reserve.json; 0 until one is measured).
    static void set_ram_margin_bytes(uint64_t bytes);
    static uint64_t ram_margin_bytes();
    /// The RAM tier's give-back (generate sets it once the tier is built): run_impl asks it for the bytes a layer-major
    /// prompt's residuals are short above the floor; it returns the bytes it gave back.  Serve thread only, between decode
    /// windows.  Empty (the default): no give-back.
    static void set_ram_give_back(std::function<uint64_t(uint64_t)> fn);
    /// The most the RAM tier could still give back (its resident bytes not already given back; 0 when its arena is page-locked).  run_impl
    /// reads it before asking: a layer-major need the tier cannot cover even with all of it is not asked for, so the tier keeps its experts
    /// (a looped 24k prompt needs ~20 GB of pass-1 record: asking would empty the tier and still refuse the prompt).  Empty: no bound.
    static void set_ram_give_back_room(std::function<uint64_t()> fn);
    /// Layer-major progress: called on the thread running run() after each layer's pass over every chunk, with the prompt
    /// position the run has reached in that layer's pass, pos0 + n * (layer + 1) / n_layers (host-side issue, not a GPU
    /// wait).  Empty (the default): nothing.  Not on_chunk's semantics (on_chunk still hands rows over at the tail).
    static void set_on_layer_pass(std::function<void(int64_t, int64_t)> fn);   // (prompt position reached, the layer just passed)
    /// The per-prompt expert map choice's file (STRATA_PREFILL_LM_MAP_AUTO): lm-map.json's path (empty: in memory only) and the
    /// key its numbers are kept under (the model fingerprint, or the pack path).  generate sets it before the first prompt.
    static void set_lm_map_store(const std::string& path, const std::string& key);
    /// True while a layer-major run reports its chunks (on this thread): every layer has read EVERY chunk by then, so the
    /// session state belongs to the end of the run, not to the reported chunk - no checkpoint may be labelled with a chunk's end.
    static bool reporting_after_layers();
    /// --prefill-pipe (opt-in): the chunk a layer split's first stage reads an `n`-token prompt in, for `stages`
    /// stages, chunks of at most `cap` (the buffers' size) and a stage-chunk cost of b + a C with b/a = `ratio` tokens
    /// (0: unknown - STRATA_PREFILL_EQUAL's rule: the same chunk count as `cap` gives, evened out when its last chunk
    /// has stream_all_min tokens or more): the chunk count with the pipeline's least time, see the definition. `cap`
    /// when that is today's split or not 3% better than it. A function of its arguments only.
    static int64_t pipeline_chunk(int64_t n, int64_t cap, int stages, double ratio);
    /// --prefill-pipe for this run: 0 off (the buffers' chunks), 1 today's chunk count evened out (STRATA_PREFILL_EQUAL's
    /// rule), a number > 1 the rig's b/a in tokens (setup's --calibrate measures it). Default: STRATA_PREFILL_PIPE, else 0.
    static void set_pipe(double value);
    /// Checkpoint alias for this run (--loop-adapter): set by the engine when every prompt of this configuration is read
    /// layer-major (one GPU, no layer split, no peer or helper cache).  With it, R_mprev shares the FFN scratch `gated` and
    /// R_anchor the attention/MoE region, in layer-major visits only (see checkpoint_alias_on in prefill.cpp).  Read by
    /// bytes_needed and carve alike, so the loan and the carve agree.  Must be set before the first sizing.
    static void set_checkpoint_alias(bool on);
    /// The same for the next prompts only (the `pipe=` request key, setup's calibration); < 0 = the run's own value.
    static void set_pipe_request(double value);
    /// The --prefill-pipe value in force (the request's, else the run's).
    static double pipe_setting();
    /// What a --prefill-pipe value plans by: -1 off, 0 today's chunk count evened out, else b/a in whole tokens (two
    /// spellings of one value, e.g. a request key and the flag, compare equal).
    static int64_t pipe_key(double value);
    /// The stages of the prompt path from this one on (1 without a layer split).
    int stage_count() const;
    /// --prefill-pipe on a layer split's first stage: the chunk an `n`-token segment is read in when it is read whole
    /// (pipeline_chunk over chunk(), the stage count and pipe_setting()), or 0 when the pipe is off here (one stage,
    /// value 0, or a later stage) and the buffers' chunk applies.  The engine plans a segment once, on its whole
    /// length, and reads every part of it with force_chunk, so its chunks do not depend on how it is cut into runs.
    int64_t plan_chunk(int64_t n) const;
    /// The next run on this (first) stage only: chunks of `chunk` tokens (at most chunk()) instead of a plan, from
    /// its first token; `single`: the segment is one chunk (the stage helper may bind); `planned`: the chunks came
    /// from a --prefill-pipe plan (such a read takes no CPU share: its chunks overlap on the stages by design).
    void force_chunk(int64_t chunk, bool single, bool planned);
    /// The learned prompt chunk's wait figure (the DeepSeek branch's rule): with the probe on, a run times its GPU timeline by phase (the
    /// STRATA_PREFILL_TIMING events, without its log) and keeps, for the last run, how long the GPU waited for the experts' copies
    /// (the "wait copy" phase) and the timeline's total; f = wait / gpu.  Off by default (no events).
    void set_wait_probe(bool on) { wait_probe_ = on; }
    struct WaitSample { double wait_ms = 0.0, gpu_ms = 0.0; };
    WaitSample last_wait() const { return last_wait_; }
    /// One log line for a planned segment (the same as a whole read logs when its plan differs from chunk()).
    static void log_plan(int64_t n, int64_t chunk, int stages);
    /// The expert blobs this stage and the later ones copied host -> device so far (PrefillStats::experts_streamed).
    int64_t chain_experts_streamed() const;
    /// #340: the streamed ring's slot count for chunks that stream every expert, instead of the pinned-share rule
    /// (0 = that rule). Set before any `bytes_needed`/`init` (both count the ring); STRATA_PREFILL_RING still wins.
    static void set_ring_override(int slots);
    /// #583: the auto chunk scan's byte-budget ring, for chunks above `small_max` (0.1.39's auto chunk: a prompt that
    /// fits it keeps 0.1.39's ring).  0 slots = none.  A layer split's set_ring_override and STRATA_PREFILL_RING win.
    static void set_ring_budget(int slots, int64_t small_max);

    /// Device bytes `init` needs for a chunk of `chunk` tokens (what a borrowed region must hold).  `src`: init gets an
    /// ExpertSource (carve picks the fused MoE layout only then).
    static uint64_t bytes_needed(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                 bool src = true);

    /// The same without the streamed ring: what the chunk's own buffers cost.  The auto chunk scan sizes the chunk
    /// first and hands the ring what the chunk leaves over, so it needs the chunk priced on its own.
    /// What `init` allocates when the prompt path OWNS its buffers: each cudaMalloc rounded up to a 2 MiB page and the
    /// ring as one allocation (the startup sizing of a cache without a loan).
    static uint64_t bytes_needed_owned(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                       bool src = true);
    static uint64_t bytes_needed_no_ring(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                         bool src = true);

    /// The streamed ring's byte budget as a slot count for this pack (the measured slot count x Q2_0's blob, over
    /// max_blob, never past ring_cap()):
    /// what the auto chunk scan treats as a full ring.  A slot is one whole blob, so a pack with bigger blobs than
    /// Q2_0's gets fewer of them for the same bytes - 384 on Q2_0, 199 on a 2.54 MiB-blob IQ3_S pack.
    static int64_t ring_max_slots();
    /// 0.1.39's ring for this PC (1024 fused / 384 pinned / 96), within ring_cap().
    static int64_t ring_default_slots();
    /// #583: the ring the auto scan keeps full, given the chunk 0.1.39's rule picked: its byte budget where that rule's
    /// chunk was small (< 6144), else 0.1.39's ring (measured: shrinking it for a bigger chunk lost there).
    static int64_t ring_cap_for(int64_t old_chunk);

    /// What the ring actually resolves to for a chunk of `chunk` tokens, after the override, STRATA_PREFILL_RING
    /// and the pinned-share rule - the slot count `init` lays out.  The engine reports it on its INFO line so the
    /// Monitor tab shows the pair the run really got, not what it asked for.
    static int64_t ring_slots_for(int64_t chunk);

    /// 0.1.39b (#583, the default): the ring as a byte budget, the loan's corrected count and the auto chunk scan that
    /// keeps the ring full.  STRATA_RING_BYTES=0: 0.1.39's ring, loan and chunk list.
    static bool ring_bytes_enabled();

    /// STRATA_MMQ_DIRECT: the guard each sized expert-cache slot keeps after its blob (ExpertCache::set_slot_guard),
    /// so the prompt MMQ can read a resident expert in its slot.  0 unless STRATA_MMQ_DIRECT is 1 or 2 on a CUDA
    /// build with the pointer-table MMQ (STRATA_MMQ_TAB).
    static size_t slot_guard_bytes();

    /// Positions [pos0, pos0 + n) holding `tokens`; `ss.ple_prev` must be the two tokens before pos0 (oldest
    /// first, -1 for none) and is advanced to the last two of these.
    bool run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err);

    /// CO-PREFILL (docs/CO_PREFILL.md; the engine's opt-in STRATA_COPREFILL): several FRESH prompts, each read into its own session, in ONE layer-major run, so a layer's
    /// experts are loaded once for all of them (a short prompt's read is dominated by loading experts: 74 tokens read 7 GB from the SSD).  Each job is `n` tokens at
    /// positions [0, n) of its session, n at most one chunk (chunk()); the session must be clean (session_zero: ple_prev -1) and has the main session's geometry.  The
    /// sessions need not carry the PLE tables: each job borrows the main session's and keeps its own history.  Same results as run() per job.  False with `err` starting
    /// "co-prefill:" and NOTHING read when the layer-major path cannot take the run (the caller reads the prompts one by one); any other error is a failed read.
    struct MultiJob {
        const int64_t* tokens = nullptr;
        int64_t n = 0;
        core::SessionState* ss = nullptr;
    };
    /// `on_job(job, R_rows, T, err)` (optional): called as each prompt's final residual rows are ready (device pointer, the prompt's own length), the drafter's prompt pass.
    bool run_multi(const std::vector<MultiJob>& jobs, std::string& err,
                   const std::function<bool(size_t job, const float* R_rows, int64_t T, std::string& err)>& on_job = {});

    const PrefillStats& stats() const { return stats_; }

    /// STRATA_PROMPT_TAIL (default on; 0: off, the vectors stay empty).  The routing of the last chunk of the last run
    /// (the chunk that ends at the run's end): per layer, the router's top-K expert ids of its tokens, expert e counted
    /// once per rank 0..K-1 it takes, ranks 0-1 twice (decode computes those on the CPU when missed).  Layout
    /// `layer * n_expert + expert`.  Reset at the start of every run; `tail_tokens()` is 0 when the chunk's routing
    /// was not read on the host (the stream-walk path), so the caller takes nothing from it.
    static bool prompt_tail_on();
    const std::vector<float>& tail_counts() const { return tail_counts_; }
    int64_t tail_tokens() const { return tail_tokens_; }
    void clear_tail() { tail_counts_.clear(); tail_tokens_ = 0; }

    /// STRATA_CONV_FILL (opt-in; unset or 0: off, no work and no allocation).  Every prompt chunk's routing, per (layer,
    /// expert): expert e counted once per rank 0..2 it takes in the chunk's routing (ranks are weight-sorted).  Kept across
    /// the runs of one conversation (not reset by run); the serve loop resets it when a request starts a new conversation.
    /// Layout `layer * n_expert + expert`; empty until the first chunk with the switch on.
    static bool conv_fill_on();
    /// STRATA_CONV_PRELOAD (default on; =0 off) or STRATA_CONV_FILL (opt-in): the conversation's counts are kept (see conv_fill_on
    /// for the layout).  Host work only: the counts come from the chunk's routing ids already on the host.
    static bool conv_counts_on();
    const std::vector<float>& conv_counts() const { return conv_counts_; }
    int64_t conv_tokens() const { return conv_tokens_; }   ///< the prompt tokens those counts cover
    void reset_conv() { conv_counts_.clear(); conv_tokens_ = 0; }
    /// the counts of a restored conversation (the session file's sidecar, see generate.cpp)
    void set_conv(std::vector<float> counts, int64_t tokens) { conv_counts_ = std::move(counts); conv_tokens_ = tokens; }

    /// multi-GPU: the experts the peer GPU holds are computed THERE for every prompt chunk (up to `cap_rows` routed
    /// rows per layer; the rest of the peer's experts are read by this GPU over P2P).  Allocates the peer's buffers for
    /// chunks of up to init's `chunk` tokens.  Needs P2P between the two cards.
    bool set_peer(core::PeerExperts* peer, int64_t cap_rows, std::string& err);
    /// After a set_peer that failed because the peer's buffers did not fit: how many MiB the first allocation that failed was short of the free
    /// memory on the peer card (0 when unknown).  The allocations after it were not tried, so this is a lower bound (peer_retry.hpp).
    int64_t peer_missing_mib() const;

    /// Plan v0.3 P6: called after every chunk with the chunk's final multi-stream residual rows (device,
    /// T x hc*n_embd, valid until the next chunk) and the chunk's first position; the MTP draft layer builds its
    /// K/V from them.  The prefill stream is synchronized before the call.
    std::function<bool(const float* R_rows, int64_t T, int64_t pos0, std::string& err)> on_chunk;

    /// Layer split: called by every stage when it has read a chunk, with the position reached, while its own state
    /// is still at that chunk's end (its stream synchronized; the last stage calls it just before `on_chunk`).  An
    /// earlier stage is a chunk or more ahead of the last one by the time `on_chunk` runs, so this is where a
    /// mid-prompt checkpoint takes each stage's part.  Runs on that stage's thread, with its device current.
    std::function<bool(int64_t done, std::string& err)> on_stage_chunk;

    /// Checked before every chunk: true stops the prompt early (`run` returns false with err "cancelled").
    std::function<bool()> should_stop;
    /// The first stage only, checked before every chunk but the first: true ends the run there as if the prompt
    /// ended there.  `run` returns true once every stage has read the tokens before that chunk, and `stopped_at()`
    /// says how many of the run's tokens that is (-1 when the run read them all).  A read beside the batch slots
    /// (STRATA_PIPED_CONCURRENT) gives way to a waiting shorter request there.
    std::function<bool()> stop_at_chunk;
    int64_t stopped_at() const { return stopped_at_; }
    /// Grows this stage's (and the later stages') pinned upload slots to what a text chunk of `T` tokens uploads, so
    /// a run of such chunks allocates no pinned memory (STRATA_PIPED_CONCURRENT: an allocation or free on the read's
    /// thread takes the driver's lock).  Before the run, with nothing of this path in flight.  False: a slot could
    /// not be had (it then grows at first use, as before).
    bool reserve_uploads(int64_t T);

    /// The vision path: HOST rows (n_embd floats) indexed by absolute position, read in place of the token
    /// embedding where non-null (an image's <|image_pad|> cells).  Null (default): every position embeds its token.
    const float* const* embd_rows = nullptr;

    /// LAYER SPLIT (multi-GPU): this prompt path runs layers [layer_begin, layer_end) (-1: to the last) on the
    /// device `init` runs on.  A stage that does not start at layer 0 reads each chunk's residual rows from the
    /// previous stage instead of embedding the tokens; a stage that does not end at the last layer copies its rows
    /// to pinned host buffers (two, allocated by `init`) and runs `next` on them - on a thread, so the next stage
    /// reads chunk c while this one reads chunk c + 1.  `on_chunk` belongs on the last stage.  Set before `init`.
    void set_stage(int64_t layer_begin, int64_t layer_end, Prefill* next) {
        stage_lb_ = layer_begin; stage_le_ = layer_end; next_ = next;
    }

    /// CYCLIC LAYER SPLIT (a looped adapter with a stage boundary inside its recurrent core): `paths[s]` is stage s's
    /// prompt path (0 = the first) and `stage_begin[s]` its first layer.  A prompt's chunks then run the itinerary of
    /// kernels::build_loop_itinerary: each stage reads its visits of a chunk in order, on a thread of its own, once the
    /// visit before has handed its rows on, and starts the next chunk after its last visit of this one.  `run` on the
    /// first path reads the prompt; `on_chunk` stays on the last.  Call after set_stage, before `init`.
    static void set_cyclic(const std::vector<Prefill*>& paths, const std::vector<int64_t>& stage_begin,
                           const core::ModelGeometry& g);

    /// LAYER SPLIT: `helper` is another stage's prompt path (another GPU).  A prompt of one chunk runs the stages one
    /// after the other, so while this stage reads it the helper's GPU idles: it then streams a share of this stage's
    /// non-resident experts over its own PCIe link into its own (lent) prompt buffers, computes their rows, and sends
    /// them back - the --peer-device peer's streaming, without P2P (activations and rows through mapped host memory,
    /// read by copy kernels).  Only on the MMQ prompt path, only for chunks of stream_all_min() tokens and more, up to
    /// the size where the measured share stops paying.  Opt-in: STRATA_PREFILL_HELP=1 (not bit-identical to the default).  Both stages must have
    /// run `init`.
    bool set_stage_helper(Prefill* helper, std::string& err);

    /// The CPU expert pool (decode's, idle while a prompt is read). With STRATA_PREFILL_CPU_SHARE set, a chunk below
    /// stream_all_min() tokens - an agent's tool output - hands it the non-resident experts routed by at most MAXT of
    /// its tokens, fewest first, up to a share of the experts it would stream (`auto`: measured, where both sides end
    /// together). The CPU reads them from RAM (the arena, the page-locked copy, or the mapped experts.bin's pages)
    /// while the rest come over PCIe; their rows go to Dm's tail, as a peer's do. Not bit-identical to the GPU's rows
    /// (the CPU's own activation format). Unset (default) or null: every expert on the GPU. Only for a pool no other
    /// thread runs meanwhile (no batch slots); on a layer split every stage may have it - one stage at a time takes it
    /// for a chunk. Set before `init`.
    void set_cpu_pool(kernels::cpu::ExpertPool* pool);
    /// With STRATA_PREFILL_CPU_SHARE set and `applies` (a pool will be set): the chunks staged after their routing - the
    /// only ones the share applies to - go up to STRATA_PREFILL_CPU_SHARE_MAX tokens (default 3072) instead of 1024.
    /// Before any `bytes_needed` (the ring and the small-chunk buffers follow the limit); `init` also sets it.
    /// `by_default`: this path is one the share was measured on (CUDA, one GPU, no batch slots), so with the variable unset
    /// the share is on for chunks below 1024 tokens (STRATA_PREFILL_CPU_SHARE=0 turns it off).
    static void arm_cpu_share(bool applies, bool by_default = false);
    /// The router lookahead (the decode path's, expert_source.hpp): for a chunk staged after its routing, a sample of each MoE
    /// layer's router input (STRATA_PREFILL_LOOKAHEAD_TOK tokens, default 32; 0 = off) predicts the next layers' experts and
    /// warms their pages while this layer's are read.  It only warms pages: which experts are computed does not change.
    void set_lookahead(core::RouterLookahead* la);
    /// The whole prompt's length when this Prefill reads a segment of it (a layer split's first stage): the STRATA_PROMPT_DIRECT_MIN_TOKENS
    /// test uses it.  0: the run's own n.
    void set_prompt_total(int64_t total) { prompt_total_ = total; }
    /// DFlash2 prompt taps (--draft dflash2): while `layers` is not empty, each run copies the block input the attention of a listed layer
    /// reads (the verifier's tap layers, the same ids) for the rows of the run at positions [lo, hi).  Position p's row goes to
    /// dev + (p - lo) * layers.size() * n_embd, layer layers[i] to slot i.  Single-stage prompt reads only (the caller's rule); an empty
    /// `layers` turns it off.  Set before run().
    void set_prompt_taps(std::vector<int> layers, int64_t lo, int64_t hi, float* dev);
    /// The positions [lo, hi) whose taps the last run wrote (set_prompt_taps; hi <= lo when none): the rows of the first tapped layer,
    /// which every tapped layer's rows share (a run that never reached the tapped layers writes none).
    void prompt_taps_written(int64_t& lo, int64_t& hi) const { lo = ptap_w_lo_; hi = ptap_w_hi_; }

private:
    core::RouterLookahead* lookahead_ = nullptr;     ///< set_lookahead
    std::vector<int> ptap_layers_;                   ///< set_prompt_taps: the tapped layers
    int64_t ptap_lo_ = 0, ptap_hi_ = 0;              ///< set_prompt_taps: the positions copied
    float* ptap_dev_ = nullptr;                      ///< set_prompt_taps: the device rows (owned by the caller)
    int64_t ptap_w_lo_ = 0, ptap_w_hi_ = 0;          ///< prompt_taps_written: the positions the run wrote
    int64_t prompt_total_ = 0;                       ///< set_prompt_total
    std::vector<float> tail_counts_;                 ///< STRATA_PROMPT_TAIL: the last chunk's routing per (layer, expert); empty when off
    int64_t tail_tokens_ = 0;                        ///< ... the tokens of that chunk
    std::vector<float> conv_counts_;                 ///< STRATA_CONV_FILL: the routing of every chunk of the conversation (ranks 0-2); empty when off
    int64_t conv_tokens_ = 0;                        ///< STRATA_CONV_FILL / _PRELOAD: the tokens of the chunks counted in conv_counts_
    std::vector<uint16_t> la_bf_;                    ///< the sampled router-input rows (bf16), host
    std::vector<float> la_x_;                        ///< ... as floats, what the lookahead takes
    int64_t la_s_[12] = {};                          ///< STRATA_PREFILL_LOOKAHEAD_STATS: layers, then per prediction (+1, +2, either) layers / experts / hits
    static uint64_t bytes_needed_impl(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                      bool owned_pages, bool src);
    kernels::cpu::ExpertPool* cpu_pool_ = nullptr;   ///< set_cpu_pool
    // Stage-1 pipeline: intermediate stages return after handing their chunk to
    // the direct successor. The public run() drains the chain once at prompt end.
    bool run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err);
    bool drain_pipeline(std::string& err);

    int64_t stage_lb_ = 0, stage_le_ = -1;
    Prefill* next_ = nullptr;
    Prefill* helper_ = nullptr;         ///< set_stage_helper
    bool single_chunk_ = false;         ///< a later stage: the prompt is one chunk (set by the stage before)
    int64_t stopped_at_ = -1;           ///< stop_at_chunk ended the last run after this many tokens (-1: it read all)
    bool pipe_chunked_ = false;         ///< a later stage: the chunks came from a --prefill-pipe plan (set likewise)
    int64_t force_chunk_ = 0;           ///< force_chunk, for the next run (0: none)
    bool wait_probe_ = false;           ///< set_wait_probe
    WaitSample last_wait_{};            ///< the last run's wait and GPU time (set_wait_probe)
    struct MultiCtx;                    ///< run_multi's job table, alive only inside that call
    MultiCtx* multi_ = nullptr;
    bool force_single_ = false, force_planned_ = false;
    bool bind_stage_helper(int64_t T);  // binds the helper's buffers for a one-chunk prompt of T tokens
    const float* hand_in_ = nullptr;    ///< the previous stage's rows of the chunk being read (host, pinned)
    /// STRATA_HANDOFF_PIPE: the previous stage's per-piece "landed in hand_in_" events (cudaEvent_t[hand_pieces_],
    /// on its device) when it copies the chunk in pieces without a host wait; null with the one-copy hand-off
    const void* hand_ev_ = nullptr;
    int hand_pieces_ = 0;

    std::string next_err_;
    std::future<bool> next_run_;
    int hand_buf_ = 0;

    struct Cyc;                                       ///< set_cyclic: the itinerary and a run's progress (every stage's)
    std::shared_ptr<Cyc> cyc_;
    int cyc_stage_ = 0;
    const kernels::LoopVisit* cyc_vis_ = nullptr;     ///< the visit run_impl reads (null: the stage's own layers)
    float* cyc_out_ = nullptr;                        ///< ... its rows' hand-off (null on the final visit)
    float* cyc_mprev_out_ = nullptr;                  ///< ... the m_prev it relays to the next visit
    const float* cyc_mprev_in_ = nullptr;             ///< ... the m_prev relayed to it
    bool run_cyclic(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err);

    bool carve(std::size_t T, void* alloc);   // the device buffers of a chunk (prefill.cpp's Alloc)
    void release();                          // the destructor's cleanup (also `reset`'s)
    struct Impl;
    std::unique_ptr<Impl> impl_;
    PrefillStats stats_;
};

}  // namespace strata::prefill
