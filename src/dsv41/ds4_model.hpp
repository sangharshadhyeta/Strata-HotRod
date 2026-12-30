// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
// src/ds4/ds4_model.hpp - DeepSeek-V4.1-Flash on Maya: an EXL3 model (tools/ds4/pack.py's pack beside its files) over
// the machine's GPUs, layer-split, with the routed experts that do not fit in VRAM on the CPU lane.
//
// Windows of up to 16 tokens through every layer (a prompt in windows, a decode step a window of one): each query of a
// window sees exactly what the reference's decode path gives it (DeepSeek's inference/model.py at start_pos > 0) -
// its own 128-token window, the compressed groups completed by its position.  The state a token leaves is the
// 128-token window ring of every layer, the compressors' partial groups, the compressed KV and index keys of the KV
// source layers (append-only), and the Engram n-gram history; checkpoint() / restore() keep the first two (the rest is
// truncated by position) so a conversation can go back to the end of its last prompt.  A conversation that leaves the
// model altogether (another chat answered in between) is a slot: slot_save / slot_load take the same state - the
// compressed KV and index keys included, which a checkpoint leaves in place - through a file or a host buffer.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "ds4_penalty.hpp"   // the penalties of a request (pure: the arithmetic, the window rows, the self-test)

namespace strata::ds4 {

struct Options {
    std::string pack;                 // <model>/maya-ds4
    int64_t max_context = 32768;
    std::vector<int> gpus;            // empty: every visible GPU
    int64_t reserve_mib = 600;        // VRAM left free on each GPU
    bool reserve_set = false;         // --reserve-mib was given (else the learned one, <pack>/vram-reserve.txt, may replace 600)
    int64_t vram_budget_mib = 0;      // milestone 4 (opt-in): this engine's fixed VRAM share in MiB (--vram-budget-mib); 0 = off, sizing unchanged
    // --arena-max-mib N (opt-in, needs --kv-grow and VMM): the expert arena's arrays are laid out for N MiB of experts and only the
    // current budget's chunks are mapped; VRAM <reserve_mib> maps the rest when more is free.  0 = off, byte-identical to today
    int64_t arena_max_mib = 0;
    bool vram_experts_auto = true;    // (Metal: no --vram-experts given: the share the anonymous-memory cap leaves - metal_expert_cap)
    double vram_experts = 1.0;        // the share of the expert budget to use (tests: less, so the CPU lane works)
    int cpu_threads = 0;              // 0: the physical cores
    // --batch N: N (>= 2) batch slots beside the main conversation, each with its own K/V and state (the memory decides the most, at
    // load); 0: off.  batch_context: the
    // tokens a batch slot holds (--batch-context; 0: max_context, as the main one)
    int batch = 0;
    int64_t batch_context = 0;
    // --kv-grow (docs/KV-GROW-ds.md): the main state's K/V is mapped only as far as the cells in use (kv_grow_init at the start,
    // kv_grow_step per grow), and its chunks come from / go back to the expert arena at quiet points. Off unless asked (--kv-grow or
    // STRATA_KV_GROW=1; --no-kv-grow or STRATA_KV_GROW=0). On by default, as on Qwen (generate.cpp:715).
    // kv_grow_floor: the fewest expert slots a grow may leave on the card.
    bool kv_grow = true;
    int64_t kv_grow_init = 4096, kv_grow_step = 8192, kv_grow_floor = 0;   // floor 0: computed (Impl::arena_floor: each layer's experts-per-word picks + its spare slot)
    std::string profile;              // expert hit counts (read to place the hottest experts in VRAM, written back)
    // --profile-readonly: read the profile to place the experts, never write it back.  Without this the run's routing
    // counts go into the file, so the next run places experts differently and greedy output / KL move between runs.
    bool profile_readonly = false;
    bool expert_cache = true;         // experts move between VRAM and the CPU lane as they are used
    // the CPU lane's experts read in place from the model's files, the page cache keeping what fits, instead of
    // copied into RAM: 1 on, 0 off, -1 (auto) where the RAM this process can get does not hold them
    int mmap_experts = -1;
    // the experts the VRAM leaves over are cached in RAM by a store of their own (ds4_store.hpp): whole experts read unbuffered into
    // slots, a replacement policy (0 lru, 1 lfu, 2 lfu then lru), filled on demand and by the lookahead's guesses.  GB of RAM at
    // most (never past the RAM the process can still get less 8 GB); 0: off, the OS page cache as before
    double ssd_cache_gb = -1.0;   // < 0: auto (the RAM the process can get less a floor, at most 48 GB; off below 4 GB), 0: off
    int ssd_policy = 0;
    // dspark_auto: the drafter is loaded only where the routed experts fit the GPUs (more than 1.5x what they have, the verify rounds
    // read 3.3x the bytes of a token and measured no faster than plain decoding, and the drafter's 7 GB of experts take the VRAM the
    // trunk's hottest would have had); --dspark on / off / none says it outright
    // experts a word takes: -1 the rule (5 where the cards hold 16 GiB or less in all, else the model's 6), N the router's top N with
    // their weights renormalised (--experts 6: full quality); ds4_experts_rule.hpp
    int experts = -1;
    bool dspark_auto = true;
    bool dspark = true;              // load the DSpark drafter (the checkpoint's mtp.* blocks) for speculative decoding
    int dspark_block = 0;             // at most this many drafts a round (--dspark-block N; 0: the pack's block size)
    float dspark_conf = 0.5f;         // a draft is verified while its confidence (sigmoid) is at least this
    // tensor parallelism: runs of tp GPUs of one kind (the same memory) take the same layers, each a share of the
    // heads, of the output projection and of every expert's FFN, summed through host-mapped memory (a GPU unlike the
    // next stays alone); tp > 1 runs with threads (--tp 1 --threads off: one host thread, layer split only)
    int tp = 2;
    bool threads = false;             // a host thread per GPU enqueues its layers (the hand-offs host-mapped)
    // prompts in chunks of this many tokens through each layer at once (threads): the GEMMs on the tensor cores, the
    // CPU lane's experts streamed to the GPUs a chunk at a time instead of computed on the host; 0: windows of 16;
    // -1: 2048, or 8192 with the experts read in place (every chunk streams them all from the files)
    int prefill_chunk = -1;
    bool vision = true;               // the vision tower (the checkpoint's vision.* / aligner.*), when it has one
    bool vision_only = false;         // (tests) load the vision tower alone: encode_image() and nothing else
    // --serve on a discrete GPU (--vision-resident: not): the tower waits in host memory and takes its ~320 MiB of graphics memory
    // for a picture turn only, out of what --reserve-mib keeps free (it stays on the card when the reserve is too small for it)
    bool vision_lazy = false;
    bool verbose = false;
};

/// A picture in the prompt: its span's rows (every position of the span carries the image token), BF16 [span][dim]
struct Image {
    int64_t start = 0;
    std::shared_ptr<const std::vector<uint16_t>> rows;
};

struct Stats {
    int64_t tokens = 0;
    int64_t experts = 0, cpu_experts = 0;   // routed experts run, and how many of them on the CPU lane
    double cpu_ms = 0.0, gpu_wait_ms = 0.0;   // the CPU lane's time; the host's waits for the routing
    double layer_ms = 0.0, head_ms = 0.0, engram_ms = 0.0;   // the layers' host time in all; the head's wait; Engram reads
    int64_t eg_rows = 0, eg_hits = 0, eg_reads = 0;   // Engram rows asked for, served without a read, read from the files
    double eg_io_ms = 0.0;                            // the windows' Engram reads, issue to last done (mostly hidden)
    int64_t eg_cached = 0, eg_cache_cap = 0;          // the row cache's rows held, its capacity
    int64_t swaps = 0;                // experts the cache moved into VRAM
    int64_t skipped = 0;              // routed experts STRATA_DS4_DISK_SKIP_W left out (light, not in RAM)
    int64_t ram_experts = 0, ram_moves = 0;   // CPU-lane experts read from the RAM tier; experts moved into it
    // S9 (DS4_SWAP_SECOND_PASS=1): replaced picks counted for the second pass (the expert the stand-in replaced); second-pass swaps queued,
    // made, and the second-pass copies that failed (nothing switched for those)
    int64_t swap2_repl = 0, swap2_queued = 0, swap2_done = 0, swap2_copy_err = 0;
    double prof_ms[6] = {};          // DS4_PROF: the GPU's time in decode by stage (between layers, attention, routing +
    int64_t prof_tokens = 0;         // shared expert, experts' gate / up, the wait for the CPU lane, down + post)
    // lookahead (decode windows of one): the picks of layers guessed a layer before (the next layer's gate on this
    // layer's FFN input), of them in the guess's top k / in all its guesses / in the guess two layers before; the picks
    // read from the files, of them prefetched early; experts prefetched early
    int64_t ahead_picks = 0, ahead_hit_k = 0, ahead_hit = 0, ahead_hit2 = 0;
    int64_t ahead_cold = 0, ahead_cold_hit = 0, ahead_pf = 0;
    int64_t ahead_rank_n[16] = {}, ahead_rank_hit[16] = {};   // the next-layer guesses by rank, and how many were picked
    // the RAM store (--ssd-cache), totals since the load: reads asked for and found there (hits), missed (misses), started ahead
    // of use (prefetched) of which used / given up unused, slots given up, bytes read, ms the CPU lane waited for the reads
    int64_t store_hits = 0, store_misses = 0, store_prefetched = 0, store_pf_used = 0, store_pf_wasted = 0, store_evictions = 0;
    int64_t store_bytes = 0, store_fails = 0;
    int64_t store_zc = 0, store_zc_visible = 0;   // experts the GPU computed from the store (zero-copy over PCIe); slots it may read
    double store_wait_ms = 0.0, store_busy_ms = 0.0;
    int64_t store_slots = 0, store_slots_max = 0;
    int64_t drafts_offered = 0, drafts_accepted = 0, drafts_rounds = 0;
    // per draft position (the 1st .. 8th of a round): verified with all the drafts before it accepted, and accepted
    int64_t draft_reached[8] = {}, draft_kept[8] = {};
    double draft_ms = 0.0, verify_ms = 0.0;   // the drafter's time, the verification windows' time
};

class Model {
public:
    Model();
    ~Model();
    bool load(const Options& o, std::string& err);

    /// Feeds `token` at position pos(); with logits, the next token's logits are left on the head's device.
    bool step(int token, bool logits, std::string& err);
    /// --batch stage 3 (STRATA_BATCH_COMBINED=1): one window of n rows, row i = one token of state states[i] (1 <= n <= the slots and
    /// <= strata::ds4::batch::kCombinedRows): the attention of each
    /// row on its state, the MoE of all rows together. Logits: row i is states[i]'s (sample(..., row = i)). Refused with the stand-ins on.
    bool step_rows(const int* states, const int* tokens, int n, std::string& err);
    /// Feeds n tokens (windows of up to 16, or a long run in chunks of prefill_chunk); the last `logits_rows` of them get
    /// logits (logits_rows > 16: only a run of one chunk or window).
    bool feed(const int* tokens, int n, int logits_rows, std::string& err);
    /// feed() of a prompt's end that also keeps the state before its last token in checkpoint `slot` (a prompt's
    /// last token then rides along in the run of chunks instead of a window of its own); the same as
    /// feed(n - 1), checkpoint(slot), feed(1)
    bool feed_mark(const int* tokens, int n, int logits_rows, int slot, std::string& err);
    /// The next token from the last feed's last logit row (greedy when temperature <= 0).  `pen` with active() set: the
    /// repeat / frequency / presence penalties over `window` (pen->last_n int32s, oldest first, -1 in the unused front;
    /// penalty::window_row builds it) before the filters, on the greedy pick too.  Null or inactive: the plain pick, as before.
    /// row >= 0: that logit row (a combined window's slot, stage 3); -1: the last row of the last feed.
    int sample(float temperature, float top_p, int top_k, float min_p, uint64_t seed, uint64_t counter,
               const penalty::Params* pen = nullptr, const int32_t* window = nullptr, int row = -1);
    /// The last feed's logit rows on the host (rows x vocab floats).
    bool logits(std::vector<float>& out);

    /// The DSpark drafter (speculative decoding): its block size (0: not loaded), drafts for the positions after `y`
    /// (y: the token at pos(), not fed yet) with their confidences, and the verification of [y, drafts]: how many of the
    /// drafts stand and the token after them (the state then holds y and the accepted drafts).  The drafts are the
    /// drafter's argmax; a sampled request passes its chain (the same temperature / top_p / top_k / min_p / seed /
    /// counter as its verify()) so that with DS4_DSPARK_SAMPLE=1 they are drawn from the drafter's distribution, as
    /// DeepSeek's reference does.  verify() keeps a draft d with probability min(1, p(d) / q(d)) over the request's
    /// chain - the speculative-sampling rule, so every token is still distributed as the model's own draw.
    int draft_block() const;
    /// why the drafter is not loaded although it is asked for or the pack declares one (the start line says it); empty when none is known
    std::string dspark_why() const;
    /// every GPU the engine uses is a gfx1200 / gfx1201 (RDNA4: R9700, RX 9000) in a HIP build, false anywhere else (decided once)
    bool gpus_are_gfx12() const;
    bool draft(int y, std::vector<int>& drafts, std::vector<float>& conf, std::string& err, float temperature = 0.0f,
               float top_p = 1.0f, int top_k = 0, float min_p = 0.0f, uint64_t seed = 0, uint64_t counter = 0);
    bool verify(int y, const std::vector<int>& drafts, float temperature, float top_p, int top_k, float min_p,
                uint64_t seed, uint64_t counter, int& accepted, int& next, std::string& err);

    /// Tokens a feed call takes at a time to use the chunked prompt path (all of a prompt: its chunks run as a
    /// pipeline; 16 without it).
    int feed_unit() const;
    /// The prefill chunk (the piece a read is cut into when the decode windows and the BYIELD check run between pieces, --batch
    /// with STRATA_BATCH_DECODE_SHARE): the chunk when there is one, else feed_unit().
    int chunk_unit() const;
    /// Called from feed() while a run of chunks goes through the layers, with the tokens done so far.
    void set_progress(std::function<void(int64_t)> f);
    /// Asked while a run of chunks goes through the layers: true (a Stop) ends it early - one GPU after the layer it is
    /// on, several at a chunk all of them reach - and feed() returns false with cancelled() true.  The state past the
    /// prompt's start is then not usable: restore() a checkpoint kept before the feed, or reset().
    void set_cancel(std::function<bool()> f);
    bool cancelled() const;   // the last feed() / feed_mark() ended early on a Stop
    /// true: the following feeds route exactly - without the prompt stand-ins (STRATA_PREFILL_STANDIN) - until false again.
    void set_prompt_exact(bool on);
    /// An APPENDS read: while on, the prompt stand-ins take every pick to a resident expert of its layer and nothing is read from the files or
    /// computed on the CPU lane.  false (and nothing changes) when `on` and STRATA_PREFILL_STANDIN is not set.
    bool set_standin_only(bool on);
    int64_t pos() const;
    int64_t max_context() const;
    int vocab() const;
    int dim() const;
    const std::vector<int32_t>& tokens() const;   // what the state has consumed, in order

    /// --batch: the batch slots (0: off), and making one of them (or the main state, number batch_slots()) the one every
    /// state call works on; max_context() is then that state's.
    int batch_slots() const;
    /// --batch: the most slots the memory free at start takes (computed at load; the INFO line says it as batch_max)
    long long batch_fit_slots() const;
    void select_slot(int slot);

    void reset();
    /// Keep the state at the current position in checkpoint slot 0 or 1 (the end of a prompt, the position before it);
    /// restore(limit) goes back to the latest one at or before limit (-1: none).
    void checkpoint(int slot = 0);
    bool restore(int64_t limit);
    int64_t restorable(int64_t limit) const;
    /// Checkpoint 1 also becomes the anchor (kept until a restore goes before it): the position before the end of the
    /// first prompt of a run that continued in place, where a re-rendered history (earlier reasoning dropped) splits.
    void pin();
    /// The positions restore() can go back to, latest first (a slot keeps them: it can be taken back at any of them).
    std::vector<int64_t> check_positions() const;

    /// The conversation in the model into `out` (slot_save): its position, its tokens, every window ring (the DSpark
    /// blocks' included), the compressors' partial groups and each KV source's compressed KV and index keys up to it,
    /// the pieces the state a prompt continues is made of.  0 and err: nothing was set aside (it holds pictures, there
    /// is no conversation, or the conversation is already set aside - unchanged since).  `again`: take a copy even when the state
    /// is already set aside (a batch slot's state copied into the model keeps its own conversation: the bytes are the same).
    uint64_t slot_save(std::vector<uint8_t>& out, std::string& err, bool again = false);
    /// `data` (a slot's bytes) back into the model: the state at the slot's position n_pos, as slot_save took it -
    /// what a prompt that continues the slot's tokens reads on from (the caller checked the tokens are a prefix).
    bool slot_load(const uint8_t* data, size_t bytes, int64_t n_pos, std::string& err);
    /// DS4_ROLLBACK (opt-in; docs/ROLLBACK-ds.md).  On a stand-in brake the serve loop rewinds the request to a restore point before the first
    /// flip and decodes on with the tighter budget.  A restore point holds every layer's window ring (the DSpark blocks' included) and the
    /// compressors' partial groups, in host RAM; the tokens, the Engram history and the compressed KV / index keys are cut or rewritten by position.
    /// rollback_arm: false with the reason (one line for the log) when the engine cannot honour it; nothing is allocated then, and every call
    /// below does nothing while it is not armed.  rollback_begin: a request's decode start.  rollback_due / rollback_point: a point at the current
    /// position, `tag` = the tokens the caller emitted before the one it resumes with.  rollback_brake: the evidence of a brake since the last call
    /// (the first and last flip's state position, the budget before and after).  rollback_rewind: 1 rewound to the newest point at or before
    /// `first_flip_pos` whose tag >= min_tag (the output the client has not got), 0 no such point (nothing changed), -1 the state is lost.
    bool rollback_arm(std::string& why);
    size_t rollback_point_bytes() const;
    void rollback_begin();
    bool rollback_due(int64_t tag) const;
    bool rollback_point(int64_t tag, std::string& err);
    bool rollback_brake(int64_t& first, int64_t& last, float& old_b, float& new_b);
    int rollback_rewind(int64_t first_flip_pos, int64_t min_tag, int64_t& tag, int64_t& from_pos, int64_t& to_pos, std::string& err);
    /// What a saved conversation must match: this engine's version, this model's geometry and files and the drafter's
    /// blocks - a slot naming anything else is not this model's state (a file's .meta says so; slot_load refuses).
    std::string slot_identity() const;

    /// The vision tower: the token every position of an image's span carries (-1: no tower).
    int image_token() const;
    /// An image's pixels (RGB rows, width x height, both multiples of the patch size: the server's resize) -> the
    /// rows of its span, BF16 [n_h * (n_w + 1) + 2][dim]: image_start, n_h rows of (n_w aligner rows, image_newline),
    /// image_end.
    bool encode_image(const uint8_t* rgb, int width, int height, std::vector<uint16_t>& span, std::string& err);
    /// The pictures of the prompt about to be fed ({}: none): positions inside a span read its rows (and route with
    /// the image bias, and take no part in the Engram n-grams); the rest the embedding table's.
    void set_images(std::vector<Image> images);
    /// The picture turn is over: a tower that lives in host memory between turns gives its graphics memory back (no-op otherwise).
    void vision_idle();
    /// True when the tower holds no graphics memory between picture turns.
    bool vision_lazy() const;

    void save_profile() const;
    /// true once if the router met non-finite scores on any device since the last call (see router_nonfinite_take)
    bool router_nonfinite();
    /// A request's end: the HotRod features (stand-ins, the budget's search, the look-ahead learner) report and save
    /// their state so far; nothing when they are off.
    void request_end(int64_t generated = 0);   // (generated: the request's decode tokens; 200 or more lets the auto RAM store learn its reserve)
    /// A request's start: the auto RAM store's learning takes the available RAM here (the margin's and the gap's reference). Nothing when off.
    void request_begin();
    /// S14: this request's stand-in strictness (the request's standin_floor / standin_mult keys; -1 / -1.0f = absent).  Bounded by the
    /// operator's ceilings (ds4_standin_req.hpp), logged on stderr, not trained into the learners.  Returns true when the request runs
    /// with a non-default setting (then request_standin_end() must follow, whichever way the request ends).  Absent keys: no change, false.
    /// quiet (--batch slots: set before each of a slot's steps): no notes or log lines; the errors are still printed.
    bool request_standin_begin(int floor_asked, float mult_asked, bool quiet = false);
    /// S14: puts the engine's own stand-in setting back (a no-op when request_standin_begin changed nothing).
    void request_standin_end(bool quiet = false);
    /// VRAM <reserve_mib> (the serve command, between requests; needs the expert arena, --kv-grow): the expert arena gives its top
    /// chunks to the driver until reserve_mib is free for other programs, or maps them again toward its full size when more is free.
    /// true: `reply` is the VRAM line; false: `reply` is the reason (the server answers "ERR VRAM: <reason>"). Nothing else changes.
    bool resize_arena(int64_t reserve_mib, std::string& reply);
    /// PARK / UNPARK (serve command, between requests; docs: 36_donor_park.md): PARK frees the expert arena's mapped chunks and the
    /// dense ring's two slots; UNPARK restores them (same addresses for the arena; the experts are read again from their files).
    /// true: `reply` is the PARK / UNPARK line; false: `reply` is the reason (the server answers "ERR PARK: <reason>").
    /// While parked, every request refuses ("ERR parked"). A failed UNPARK leaves the engine refusing everything until reload.
    bool park_vram(std::string& reply);
    bool unpark_vram(std::string& reply);
    bool parked() const;
    // RAMSTORE grow|shrink (serve command): the RAM store takes back / gives back the RAM the host's RAM give-back and release move. Returns the reply line.
    std::string store_ram(bool grow);
    const Stats& stats() const;
    std::string describe() const;
    /// INFO / VRAM lines for the server's Monitor.
    std::vector<std::string> info_lines() const;

    struct Impl;

private:
    std::unique_ptr<Impl> p_;
};

}  // namespace strata::ds4
