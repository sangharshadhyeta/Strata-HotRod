// include/strata/kernels/loop_adapter.hpp - Looped qwen4exp (Qwen3.8-Flash-Next, Qwen4-35B-A3B) recurrent core adapter.
//
// Opt-in (--loop-adapter <ckpt.safetensors> [--loop-passes N]): when unloaded, zero overhead and byte-identical
// to stock Strata. When loaded, executes T passes over core layers [core_start, core_end) with:
//   * Anchor-grounded 4-stream HCWorkspaceEntry (FP32 grouped RMSNorm + RMS-matched interpolation + low-rank gate)
//   * Per-step 4-stream HCCrossPassMixer (FP32 grouped RMSNorm + low-rank delta + delta_kappa scaling)
//   * Pre-folded per-pass core LoRAs (GDN qkv/z/a/b/out, QSA q/k/v/o, MoE router gate, shared expert gate/up/down)
//   * Coda LoRAs on layers [core_end, core_end + coda_lora_layers)
//   * Distinct GDN and QSA recurrent/KV state slots per pass p = 1..T-1 while sharing 100% of base weights & RAM experts.
#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::kernels {

/// The FP32 rows the LoRA apply takes per chunk (loop_adapter.cu's kChunkTok; the user adapters size their scratch by it).
inline constexpr int kLoraChunkTok = 256;

enum class LoopTarget : int {
    kGdnQkv = 0,
    kGdnZ = 1,
    kGdnA = 2,
    kGdnB = 3,
    kGdnOut = 4,
    kQsaQ = 5,
    kQsaK = 6,
    kQsaV = 7,
    kQsaO = 8,
    kMoeGate = 9,
    kShGate = 10,
    kShUp = 11,
    kShDown = 12,
    kAttn = 13,   ///< dual-coda loop (Qwen4-35B-A3B): hidden -> rank -> hidden delta on the token-mixer block's output (input: the HC-mixed block input)
    kMlp = 14,    ///< same, on the MoE block's output (input: the HC-mixed MoE input)
    kCount = 15,
};

struct LoopLoraPair {
    const float* a = nullptr;      ///< device [rank, in_dim] FP32 row-major
    const float* b_eff = nullptr;  ///< device [out_dim, rank] FP32 row-major (alpha/rank * pass_gate pre-folded)
    int in_dim = 0;
    int out_dim = 0;
    int rank = 0;
    bool valid() const { return a != nullptr && b_eff != nullptr && rank > 0; }
};

struct LoopStep {
    int64_t layer = 0;                 ///< physical layer 0..n_layers-1 (base weights & routed experts)
    int pass = 0;                      ///< 0 = prelude / core pass 0 / coda; 1..T-1 = extra core passes
    int core_step = -1;                ///< 0..(core_end-core_start-1) on pass >= 1, else -1
    int64_t gdn_slot = -1;             ///< GDN state ordinal (allocated in SessionState::gdn_state)
    int64_t qsa_slot = -1;             ///< QSA state ordinal (allocated in SessionState::qsa_states)
    bool save_anchor_before = false;   ///< true before core_start on pass 0 when stage starts at core_start
    bool save_anchor_after = false;    ///< true after prelude end (layer == core_start - 1)
    bool save_mprev_after = false;     ///< true after core_end - 1 on every pass
    bool run_workspace_entry = false;  ///< true before core_step == 0 on pass >= 1
    bool run_cross_pass_mixer = false; ///< true before every core_step on pass >= 1
    bool materialize_after = false;    ///< true if R must be materialized at end of this step
    bool pending_before = false;       ///< true if previous step left a deferred FFN write
    // E13: the fused gr-write at pass boundaries.  The two flags describe one pair of steps: a step whose residual
    // write is needed only by the next cross-pass mixer may leave that write pending (defer_write_after), and the
    // mixer then folds it in (fold_pending_write, loop_cross_pass_mixer_fused).  materialize_after is unchanged: a
    // caller that does not fold still materializes exactly as before.  Both are false in the no-loop schedule.
    bool defer_write_after = false;    ///< this step's write may stay pending: its successor is a cross-pass mixer that folds it
    bool fold_pending_write = false;   ///< this mixer step folds its predecessor's pending write (the predecessor deferred it)
};

struct LoopAdapter {
    bool is_loaded = false;
    int num_passes = 1;            ///< T (1 = off, 2+ = looped)
    int core_start = 0;            ///< inclusive; set by loop_adapter_load from the model's layer count (or the file's sidecar)
    int core_end = 0;              ///< exclusive; set by loop_adapter_load
    int coda_lora_layers = 8;      ///< layers [core_end, core_end + coda_lora_layers)
    int t_max = 3;                 ///< checkpoint trained T_max (for slot clamping)
    float lora_alpha = 32.0f;
    float cd_omega = 0.0f;
    int64_t n_layers = 0;          ///< the model's layer count (loop_adapter_load)
    int64_t n_embd = 0;            ///< the model's residual width (loop_adapter_load)
    int64_t hc = 0;                ///< the model's hyper-connection streams (loop_adapter_load)
    int64_t hc_dim = 0;            ///< hc * n_embd
    int64_t k = 0;                 ///< the model's experts a token: the stride of every pick record (loop_adapter_load)
    int entry_rank = 128;
    int mixer_rank = 128;
    int own_chunk = 256;           ///< own mode only: scratch chunk in rows (STRATA_LOOP_OWN_CHUNK, else sized from the free VRAM at load)
    int total_lora_hooks = 0;
    std::string mode = "gated_workspace";
    std::string ckpt_path;

    bool loaded() const { return is_loaded && num_passes >= 2; }
    int core_len() const { return core_end - core_start; }
    int extra_passes() const { return loaded() ? (num_passes - 1) : 0; }

    /// Lookup pre-folded LoRA for `(pass, physical_layer, target)`. Returns null if absent.
    const LoopLoraPair* lora(int pass, int64_t layer, LoopTarget target) const;

    /// True if any LoRA is attached for `(pass, physical_layer)` on the given target.
    bool has_lora(int pass, int64_t layer, LoopTarget target) const { return lora(pass, layer, target) != nullptr; }

    /// True if any GDN LoRA (qkv/z/a/b/out) is active on `(pass, layer)`.
    bool has_gdn_lora(int pass, int64_t layer) const {
        return has_lora(pass, layer, LoopTarget::kGdnQkv) || has_lora(pass, layer, LoopTarget::kGdnZ) ||
               has_lora(pass, layer, LoopTarget::kGdnA) || has_lora(pass, layer, LoopTarget::kGdnB) ||
               has_lora(pass, layer, LoopTarget::kGdnOut);
    }

    /// True if any shared-expert LoRA (gate/up/down) is active on `(pass, layer)`.
    bool has_sh_lora(int pass, int64_t layer) const {
        return has_lora(pass, layer, LoopTarget::kShGate) || has_lora(pass, layer, LoopTarget::kShUp) ||
               has_lora(pass, layer, LoopTarget::kShDown);
    }
};

/// Global loaded loop adapter (unloaded by default).
const LoopAdapter& loop_adapter();

/// The default core range of a model with `n_layers` layers: the middle third, from n_layers / 3 up to n_layers - n_layers / 3.
/// Qwen3.8-Flash-Next (48 layers) gives [16, 32); Qwen4-35B-A3B (40 layers) gives [13, 27).  A sidecar (.json) or STRATA_LOOP_OWN_CORE
/// overrides it.  Host-only (no device), so the CPU test covers it.
inline void loop_default_core_range(int64_t n_layers, int& core_start, int& core_end) {
    constexpr int64_t kCoreThirds = 3;
    core_start = (int) (n_layers / kCoreThirds);
    core_end = (int) (n_layers - n_layers / kCoreThirds);
}

/// Load adapter checkpoint (`.safetensors` + optional sibling `.json`), pre-fold all pass gates for
/// `num_passes`, and upload FP32 weights + tiny fixed scratch buffers to the current CUDA device.
/// `safetensors_path == "own"` loads no file and has the shape of the trained dual-coda loop: the mixer of every core step, attn and mlp
/// LoRAs on the core passes, and the coda LoRAs (Qwen4-35B-A3B: core [12, 28), coda [28, 40)).  Every parameter starts at identity (the
/// entry gate is 1 on Qwen4); the learner moves only the scalars (loop_own_set).  The parameters and the chunk scratch must fit in a share of
/// the free VRAM of the current device, measured here (loop_adapter.cu), or the load is refused with the sizes.  STRATA_LOOP_OWN_RANK (the
/// trained rank, 128, by default) and STRATA_LOOP_OWN_CHUNK are overrides.  Own mode is CUDA-only and needs a 32-thread warp device.
bool loop_adapter_load(const std::string& safetensors_path, int num_passes, float cd_omega, int64_t n_layers,
                       int64_t n_embd, int64_t hc, int64_t k, std::string& summary, std::string& err);

/// Replicate the loaded loop adapter onto the current CUDA device (for `--layer-split` multi-GPU stages).
/// No-op if unloaded or already present on the current device.
bool loop_adapter_replicate(std::string& err);

/// True when the loaded loop adapter is the own mode (`--loop-adapter own`, no file).
bool loop_own();

/// Set one own scalar on the current CUDA device: `pass_idx` 0..T-2; `slot` 0 = the entry gate, 1 + s = the mixer's gate offset at core
/// step s (added to the raw gate before the sigmoid).  Those are the only scalars the learner moves.  Returns false if not own mode or out of range.
bool loop_own_set(int pass_idx, int slot, float v);
/// Bytes of one extra pass's own block in floats (the scalars, the entry's pair, the core LoRAs); the shared block follows the passes.
int64_t loop_own_pass_stride();
/// The largest slope of the sigmoid (its value at 0): a gate offset moves the gate by at most this times the offset, for the learner's step.
inline constexpr double loop_own_gate_slope = 0.25;

/// C2 (STRATA_LOOP_OWN_ENTRY): sets the entry's up-projection column r of extra pass pass_idx to s times its fixed unit direction (the DCT-II
/// mode r + 1 over n_embd, loop_adapter.cu), on every ready device, and marks the own parameters dirty.  Between windows only, like loop_own_set.
bool loop_own_set_entry_column(int pass_idx, int r, double s);
/// C2: the coefficient of each entry direction (out[0..rank-1]) of extra pass pass_idx on the current CUDA device: the projection of its up-projection
/// columns onto their fixed unit directions (the start value of the learner, and the value a loaded file gives).  False if not own mode.
bool loop_own_entry_coeff(int pass_idx, double* out);

/// Move the own step max (STRATA_LOOP_OWN_STEP_MAX's value in force) to v, between windows, on every ready device.  Does nothing when the env
/// fixes the value, when v is not positive, or when v is already in force.  Returns true when the value changed.
bool loop_own_step_update(float v);

/// Device pointer to the own parameters of the current CUDA device, `[T-1][own_stride]` FP32 (layout as loop_own_set).
/// `n_floats` (nullable) gets the element count.  nullptr if not own mode.
float* loop_own_params(int* n_floats);

/// Own mode: STRATA_OWN_SAVE (read once; unset or any value but 0 = on).  0: the learned own parameters are neither saved nor loaded.
bool loop_own_save_on();
/// Own mode: writes the host copy of the own parameters to `path` (a temporary file, then a rename: whole or nothing).  Writes only when
/// loop_own_set changed a value since the last save or load; returns true with "unchanged" otherwise.  False with the reason in `msg`.
bool loop_own_save(const std::string& path, std::string& msg);
/// Own mode: loads `path` into the host copy and every device, whole or nothing.  A file of another magic, version or loop shape, a file of the
/// wrong length, or a missing file is refused with the reason in `msg` and changes nothing.  Call it only between requests (see loop_own_set).
bool loop_own_load(const std::string& path, std::string& msg);

/// Free GPU memory held by the global loop adapter (safe to call on shutdown).
void loop_adapter_free();

/// The two recurrent state kinds a session carves: GDN (recurrent + conv state) and QSA (KV cache).  Layer l is QSA
/// when `l % qsa_interval == qsa_interval - 1`, GDN otherwise.
enum class LoopStateKind : int { kGdn = 0, kQsa = 1 };

/// Number of state rows of `kind` that the layers `[layer_lo, layer_hi)` need: one visit per layer of that kind on
/// pass 0, plus one visit per core layer of that kind on each extra pass (passes 1..T-1).  This is the one number
/// every state carve sizes from (session_bytes, session_init, the conversation bounds): with no loop it is the plain
/// layer count, and with a loop it counts the same visits that build_loop_schedule / build_loop_itinerary enumerate
/// (a stage holding part of the core revisits only its own core layers, as the itinerary does).  Unloaded, the extra
/// passes are zero, so the callers need no loaded() branch.
int64_t loop_visit_count(LoopStateKind kind, int64_t qsa_interval, int64_t layer_lo, int64_t layer_hi);


/// Build the ordered execution schedule for `[layer_lo, layer_hi)`.
/// When unloaded, returns `[layer_lo, ..., layer_hi - 1]` with `pass = 0` and standard state ordinals.
/// `plain`: the model's own layer order (as unloaded), on the pass-0 state ordinals.
std::vector<LoopStep> build_loop_schedule(int64_t n_layers, int64_t qsa_interval, int64_t layer_lo, int64_t layer_hi, bool plain = false);

/// Loop Detection (STRATA_LOOP_SKIP=detector): a QSA layer's later passes use the pass-0 state (K/V cells and indexer), so the loop
/// holds no second copy of it; a later pass rewinds the indexer tail to the window's start first.  Windows the detector has not
/// fired on, batch windows and prompt reading run the plain schedule.
bool loop_detector_shared();

/// One visit of a cyclic layer split: a run of consecutive steps of the whole model's looped order that one physical
/// stage executes before the residual moves to another stage.  The global order is [0, core_end) on pass 0, then
/// [core_start, core_end) on every pass 1..T-1, then the coda [core_end, n_layers) on pass 0.
struct LoopVisit {
    int owner = 0;                  ///< physical stage index (the owner of every step's layer)
    std::vector<LoopStep> steps;    ///< state ordinals are the owner's (its session carve: base range, then extras)
    bool embed = false;             ///< the first visit: embeds the tokens (no hand-in)
    bool head = false;              ///< the final visit: runs the head (no hand-out)
    int mprev_in = 0;               ///< 0: none; 1: m_prev is the handed-in residual (the wrap); 2: relayed beside it
    bool mprev_out = false;         ///< the next visit takes m_prev relayed (mprev_in == 2)
    bool owner_first = false;       ///< the owner's first visit of a window / chunk
    bool owner_last = false;        ///< the owner's last visit of a window / chunk
    bool ple = false;               ///< holds layer 1 on pass 0 (the PLE block)
};

/// True when the adapter is loaded and a stage boundary in `stage_begin` (the first layer of each stage, [0] == 0)
/// lies strictly inside the recurrent core: the stages then run a cyclic itinerary (build_loop_itinerary).
bool loop_split_cyclic(const std::vector<int64_t>& stage_begin);

/// The cyclic itinerary of a layer split (empty when unloaded).  Visits are in execution order; each physical stage
/// owns several.  Pass-0 steps use the whole-model state ordinals; a pass p >= 1 step on a stage [u, v) uses
/// F(v) + (p - 1) * h + r, where F counts the layers of its type before v, h is the stage's core layers of that type
/// and r the layer's rank among them - the order session_init carves the stage's extra slots in.
std::vector<LoopVisit> build_loop_itinerary(int64_t n_layers, int64_t qsa_interval, const std::vector<int64_t>& stage_begin);

/// Does a step's output feed a DFlash2 tap?  Outside the core only pass 0 runs; inside it the last pass is final.
inline bool loop_tap_pass(const LoopStep& s, const LoopAdapter& la) {
    if (!la.loaded()) return true;
    const bool core = s.layer >= la.core_start && s.layer < la.core_end;
    return core ? s.pass == la.num_passes - 1 : s.pass == 0;
}

/// Anchor-grounded 4-stream HCWorkspaceEntry for `pass_idx = pass - 1` (`0 .. T-2`).
/// `anchor`, `m_prev`, `R_out` are `[n_tok, hc_dim]` contiguous FP32 on device (`R_out` may alias `m_prev`).
void loop_workspace_entry(const float* anchor, const float* m_prev, float* R_out, int pass_idx, int n_tok,
                          void* stream);

/// 4-stream HCCrossPassMixer for `pass_idx = pass - 1`, `core_step = 0 .. core_len - 1`.
/// `x`, `m_prev`, `R_out` are `[n_tok, hc_dim]` contiguous FP32 on device (`R_out` may alias `x`).
void loop_cross_pass_mixer(const float* x, const float* m_prev, float* R_out, int pass_idx, int core_step, int n_tok,
                           void* stream);

/// The same mixer with the predecessor's residual write folded in (E13, the fused gr-write at a pass boundary).
///
/// Without a fold this is `loop_cross_pass_mixer(x_pre, m_prev, R_out, ...)`.  With a fold, the predecessor left its
/// residual unwritten, and the write it owes is `x = gr_write(x_pre, bo, inj)`: `x[t, c * n_embd + d] = x_pre[t, c * n_embd + d]
/// + bo[t, d] * 2 * sigmoid(inj[t, c] / hc)` (the gr_write / native_gr_post expression, bitwise).  That x is computed
/// inside the mixer's combine kernel, so the write costs no launch, and the mixer writes `R_out = mix(x, m_prev)`.
///
/// Contract (the verify.cpp caller):
///  - `x_pre` is the residual before the deferred write, `bo` the predecessor's block output `[n_tok, n_embd]`, `inj`
///    its injection `[n_tok, hc]`; all three are the same rows the caller's gr_write would have read.  `hc`, `n_embd`
///    are the model's (hc * n_embd = hc_dim).  Pass `bo == nullptr` (inj, hc, n_embd unused) for no fold: then `x_pre` is
///    the mixer's x exactly as `loop_cross_pass_mixer` takes it.
///  - Fold only when the predecessor's write really is pending: `LoopStep::fold_pending_write` is set on the step AND the
///    predecessor's layer is not cvec-covered (a control vector applies between the write and the mixer).  Otherwise
///    the predecessor materialized, and the caller passes no fold.
///  - The write always lands, even when the mixer itself is off (not loaded, or no store): the residual is the next
///    visit's input.  A residual is never dropped at a fold, and an entry (LoopStep::run_workspace_entry) never follows a
///    pending write (the schedule materializes before every entry).
///  - `R_out` may alias `x_pre` (the in-place form, the one the verify path uses).  `m_prev` is read by the norm only.
///  - Own mode reads all of x (its low-rank delta), so there the write is done into `R_out` first and the mixer reads
///    that: the same values, no launch saving.
void loop_cross_pass_mixer_fused(const float* x_pre, const float* bo, const float* inj, int hc, int n_embd,
                                 const float* m_prev, float* R_out, int pass_idx, int core_step, int n_tok,
                                 void* stream);

/// Add LoRA delta `y += (x @ A^T) @ B_eff^T` for `n_tok` rows with arbitrary input/output row strides.
/// No-op if no LoRA is registered for `(pass, layer, target)`.
void loop_lora_add(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target,
                   int n_tok, void* stream);

/// Same as `loop_lora_add`, reading IEEE FP16 (`uint16_t`) activations `x_f16` (used by prefill GEMM path).
void loop_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int pass, int64_t layer,
                       LoopTarget target, int n_tok, void* stream);

/// The apply of one pair (shared with the user adapters, proj_lora.hpp): y += (x A^T) B_eff^T for n_tok rows on `stream`
/// (a cudaStream_t).  `tmp` is [kChunkTok, rank] floats; `blas` is a cublasHandle_t or null (then the custom kernels run).
/// The f16 form also takes `f16_tmp` ([kChunkTok, f16_max_in] floats, null: no cuBLAS path).  Both are CUDA-only.
void lora_apply_f32(const LoopLoraPair& lp, const float* x, int x_ld, float* y, int y_ld, int n_tok, void* stream,
                    float* tmp, void* blas);
void lora_apply_f16(const LoopLoraPair& lp, const uint16_t* x_f16, int x_ld, float* y, int y_ld, int n_tok, void* stream,
                    float* tmp, void* blas, float* f16_tmp, int f16_max_in);

/// Batched GDN alpha/beta epilogue for `n_tok` rows:
///   gate_out[t, h] = softplus(alpha[t, h] + dt[h]) * ssm_a[h]
///   beta_out[t, h] = sigmoid(beta[t, h])
void loop_gdn_ab_epilogue(const float* alpha, const float* beta, const float* dt, const float* ssm_a,
                          float* gate_out, float* beta_out, int hv, int n_tok, void* stream);

/// Optional ratio-preserving LoopCD-Hidden on `[n_tok, hc_dim]` when `omega != 0.0f`.
void loop_cd_hidden(const float* m_cur, const float* m_ref, float* R_out, float omega, int n_tok, void* stream);

// ---- loop types (STRATA_LOOP_TYPE = 1..7, default 6, read once; it matters only with --loop-adapter) ----
// 1 exact: every pick of a later pass is real (no stand-in, mask or prefetch skip on those passes).
// 2 stock: the stock stand-in rule recomputed on each pass.
// 3 repair/swap: a later-pass pick that pass 1 served with a stand-in is served real; a pass-1 real pick takes a stand-in when the rule has one.
// 4 keeps real: pass 1's real outputs are reused; pass-1 stand-ins become real in later passes.
// 5 all stand-ins: pass 1 runs the stock rule; every later-pass rank is a stand-in and nothing from pass 1 is reused.
// 6 keeps, stand-ins stay (default): pass 1's real outputs are reused; pass-1 stand-ins stay stand-ins.
// 7 keeps, new picks stand-in: as 6, and a pick pass 1 did not make is a stand-in too.
// 8 keeps, no new picks (STRATA_LOOP_P2_NEW=none): as 6, and a later pass takes exactly pass 1's ten picks of each row (loop_pin_row).
//   Nothing is chosen anew on that pass, so no stand-in decision and no mask move is made for it.
// The prompt path runs prefill_loop_type() (STRATA_PREFILL_LOOP_TYPE, default 6 -> 2, 7 -> 5, 8 -> 8: the record is kept for it).
// The pass-1 record of a core layer, per window row: the router's own picks (before any stand-in or mask move) and which of its
// ranks a substitute served.  Written by pass 1, read by the later passes of the same window.
#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_LOOP_DEV __host__ __device__ __forceinline__
#else
#define STRATA_LOOP_DEV inline
#endif

/// One core layer's record for the window's rows: `orig` [rows][k] the router's picks of pass 1, `sub` [rows] bit r set when rank r
/// of that record was served by a substitute.  `on` is set for loop types 3 and 4 (the repair rule applies to this launch).
struct LoopPick {
    const int32_t* orig = nullptr;
    const uint16_t* sub = nullptr;
    bool on = false;
    bool sub_stay = false;   ///< type 6: a pick that pass 1 served with a stand-in is a stand-in again (on every rank, whatever the rule says); a reused real pick stays as in type 4
    bool open = false;    ///< STRATA_LOOP_P2_OPEN, a later pass: no stand-in budget bound (the open tail); the floor and the edge stay as configured
    int lo = -1;          ///< type 5, a later pass: the floor of the stand-in rule (0 = every rank, no exact edge); -1 = the configured floor
    bool new_sub = false; ///< type 7, a later pass: a pick that pass 1 did not make (neither real nor stand-in) takes a stand-in on every rank: no exact work in pass 2
    int hi = -1;          ///< STRATA_LOOP_P2_STANDIN_RANKS, a later pass: the last rank a stand-in may serve; -1 = the configured one
    bool reuse = false;  ///< type 4: a pass-1 real pick that is picked again is reused (its output is restored), so it stays real here
    bool pin = false;    ///< type 8, a later pass: the row's k picks are pass 1's (`orig`), not the router's own; see loop_pin_row
};

/// Type 8 (STRATA_LOOP_P2_NEW=none), a later pass: the row's k picks are pass 1's, in pass 1's rank order.  `pin` is the record's [k] of
/// this row, written by pass 1 of the same rows, so every id is a valid expert.  Nothing is chosen anew: `id` takes the pinned picks and `w`
/// the softmax of their logits `l` (this pass's [ne] logits of the row), the rule the router applies over its own ten.  Every caller runs it
/// before the row's counts (`want`, `rows`, the detail counters), so the counts see the picks that are served.
STRATA_LOOP_DEV void loop_pin_row(const float* l, const int32_t* pin, int32_t* id, float* w, int k) {
    float m = -INFINITY;
    for (int r = 0; r < k; ++r) {
        const float v = l[pin[r]];
        m = v > m ? v : m;
    }
    float sum = 0.f;
    for (int r = 0; r < k; ++r) sum += expf(l[pin[r]] - m);
    for (int r = 0; r < k; ++r) {
        id[r] = pin[r];
        w[r] = expf(l[pin[r]] - m) / sum;
    }
}

/// Type 3, a pick `e` of row `row` on a later pass: 0 = not one of pass 1's picks (the normal rule), 1 = a pass-1 pick that a substitute
/// served (it is served real now), 2 = a pass-1 pick served real (it takes a stand-in when the rule has one).  `k` = the record's top-k.
STRATA_LOOP_DEV int loop_pick_status(const LoopPick& lp, int row, int e, int k) {
    if (!lp.on || lp.orig == nullptr || lp.sub == nullptr) return 0;
    for (int q = 0; q < k; ++q)
        if (lp.orig[(int64_t) row * k + q] == e) return ((lp.sub[row] >> q) & 1) != 0 ? 1 : 2;
    return 0;
}

/// The loop type in force (STRATA_LOOP_TYPE, read once; 6 when unset, or the About-page settings).  Any value other than 1..8 is refused by loop_type_check.
int loop_type();
/// True when the loop's pick records (verify.cpp's lp_orig_ / lp_reuse_ tables, prefill's standin_route records) can be laid out for this
/// top-k: k picks a token, the stride of every record.  The record kernels are the route kernels' instances (native_router.cu), so the
/// answer is the route's own: the loop refuses a k that has no instance at start-up.
bool loop_records_k_supported(int64_t k);
/// The loop type the prompt path runs: STRATA_PREFILL_LOOP_TYPE (read once), else loop_type().  Decode always uses loop_type().
int prefill_loop_type();
/// Types that keep pass 1's real outputs and reuse them in a later pass (4: pass-1 stand-ins become real; 6: they stay stand-ins).
/// STRATA_LOOP_ABLATE (ablation test only; read once): comma list of lora, entry, mixer - the named adapter parts are bypassed (LoRAs read as absent; the workspace entry / cross-pass mixer are skipped, so R passes through unchanged).
bool loop_ablate(const char* part);
inline bool loop_keeps(int t) { return t == 4 || t == 6 || t == 7 || t == 8; }
/// Bytes of the pass-1 record a prompt chunk of one token takes (the real picks' outputs, fp16): core_len x k x n_embd x 2.
inline int64_t loop_record_per_token(int64_t core_len, int64_t k, int64_t n_embd) { return core_len * k * n_embd * 2; }
/// STRATA_LOOP_P2_OPEN=1 (read once, default off): a later pass runs the stand-in rule with the budget switched off (STRATA_ROUTE_BUDGET_FIXED=0 for the later passes only).
bool loop_p2_open();
/// STRATA_LOOP_P2_STANDIN_RANKS="lo-hi" (read once, default off): in a later pass the ranks lo..hi may be served by a stand-in; ranks below lo are
/// exact (no exact edge, no budget bound: the ranks decide).  Returns true and the range when set; false when unset or malformed.
bool loop_p2_ranks(int& lo, int& hi);
/// --loop-adapter only: prints the loop type in force once, and refuses at start what is not built (type 4, a bad value).  Returns false
/// with the reason in `err`.  True when the adapter is not loaded.
bool loop_type_check(std::string& err);
/// Loop type 8 for a prompt chunk: pins the k picks of each of the `T` rows to `orig` ([T][k], the pass-1 record of those rows) and
/// recomputes the weights from `logits` ([T][ne]) with the decode kernel's rule (loop_pin_row).  Run before any stand-in decision of the
/// later pass, so the prompt serves the same picks as decode.
void loop_pin_picks(const float* logits, int64_t ne, int32_t* ids, float* weights, const int32_t* orig, int64_t T, int k, void* stream);

/// The pass-1 record kernels, one core layer's slice: `orig` [rows][k] (row index = the window's row), `sub` [rows], `cnt` [3]
/// (unsigned 64-bit device counters: [0] pass-1 picks served by a substitute, [1] later-pass picks that are such an expert, [2] later-pass
/// picks).  `ids` is the first row of the group ([n_tok][k]); rows are row_base .. row_base + n_tok - 1.
/// loop_pick_save copies the router's picks into `orig`; loop_pick_mark sets `sub` from the served picks and adds [0];
/// loop_pick_count (a later pass, before its stand-ins) adds [1] and [2].
void loop_pick_save(const int32_t* ids, int32_t* orig, int n_tok, int row_base, void* stream);
void loop_pick_mark(const int32_t* ids, const int32_t* orig, uint16_t* sub, int n_tok, int row_base, unsigned long long* cnt,
                    void* stream);
void loop_pick_count(const int32_t* ids, const int32_t* orig, const uint16_t* sub, int n_tok, int row_base, unsigned long long* cnt,
                     void* stream);

// ---- loop type 4 (repair/keep): the pass-1 outputs of the real experts are kept (fp16) and a later pass reuses them ----
// Row indexing as above (row = the window's row).  `ncols` = n_embd (N).  Rank r of row t is entry t*k + r of `ids`/`reuse`.
/// reuse [rows][k] (int32): for a later pass, the pass-1 rank q whose real pick equals this entry's pick, or -1.  Also adds [3] (count of
/// reused entries) to cnt.  `ids` is the pass's router picks (before any stand-in).
void loop_reuse_mark(const int32_t* ids, const int32_t* orig, const uint16_t* sub, int n_tok, int row_base, int32_t* reuse,
                     unsigned long long* cnt, void* stream);
/// enc [n_tok][k] = the entry's id, or -(id) - 2 when reuse[row][r] >= 0 (what the host dispatch reads as "reused, no work").
void loop_reuse_encode(const int32_t* ids, const int32_t* reuse, int32_t* enc, int n_tok, int row_base, void* stream);
/// Later-pass plan counters (STRATA_DECODE_STAGE_TIMERS; cnt [4] steps, [5] device-planned steps, [6] reused entries not resident).
/// `ids` = the raw router ids of the group (n_tok rows of k), `reuse` = the layer's reuse map base (nullable: no reuse), `res` = the layer's
/// device residency table, `skip` = the group's skip word (nullable: not device-planned).
void loop_plan_count(const int32_t* ids, const int32_t* reuse, const int32_t* res, int n_expert, int n_tok, int row_base,
                     const uint32_t* skip, uint32_t ring, unsigned long long* cnt, void* stream);
/// Pass 1: rec [rows][k][N] (fp16) <- parts (fp32) for the entries that were served real (sub bit clear).  The entry's parts row is
/// slot[entry] (slot nullable: the entry's own index, [n_tok][k][N] parts as decode has them; prompt: the combine's slot map).
void loop_reuse_save(const float* parts, const int32_t* slot, const float* row_sd, const uint16_t* sub, uint16_t* rec, int n_tok,
                     int row_base, int ncols, void* stream);
/// A later pass: parts row slot[entry] (or the entry) <- rec[row][reuse[row][r]] (fp16 -> fp32) for the reused entries.  `row_sd`
/// (nullable, prompt only): the per-row scale the combine applies; a restored row gets scale 1 (the saved value is the combine's input).
void loop_reuse_restore(float* parts, const int32_t* slot, const int32_t* reuse, const uint16_t* rec, int n_tok, int row_base, int ncols,
                        float* row_sd, void* stream);

// ---- STRATA_LOOP_SUBERR (measurement only, opt-in): how good the stand-in would have been for a reused real pick ----
// n_el = n_tok * k entries (entry t * k + r).  loop_suberr_pick: shadow[e] = the best resident expert by logit that is not one of the
// row's picks (ids = the row's final picks), or -1 where reuse[e] < 0; a candidate needs a slot in [0, n_slots) (the slot's offset is
// slot_off[slot] or slot * blob).  loop_suberr_plan: a one-group-per-entry plan of those experts (pl in the layout of resident_plan;
// capx = the plan's entry capacity; slot_off as in the host plan, null: slot * blob).  loop_suberr: acc[0] += sum (w (shadow - real))^2, acc[1] +=
// sum (w real)^2 over the reused entries (real = the rec of the reused rank, fp16), acc[2] += the entry count.  n_el <= 128.
void loop_suberr_pick(const int32_t* ids, const int32_t* reuse, const float* logits, const int32_t* res, int n_expert, int n_slots, int n_el,
                      int32_t* shadow, void* stream);
void loop_suberr_plan(const int32_t* shadow, const int32_t* res, const uint8_t* cache_base, const unsigned long long* slot_off, long long blob,
                      int n_slots, int n_el, int k, int32_t* pl, long long capx, void* stream);
void loop_suberr(const float* shadow, const uint16_t* rec, const int32_t* reuse, const float* w, const int32_t* shadow_id, int n_el,
                 int row_base, int ncols, double* acc, void* stream);

// ---- STRATA_LOOP_STOPP (measurement only, opt-in): the softmax probability of the stop ids, per row ----
// logits [T][n_vocab] fp32 (device).  ids: device int32, ids[0] = count (0..8), ids[1..] = the stop ids.  out[T] = sum of softmax over the ids.
void loop_stopp_rows(const float* logits, int n_vocab, int T, const int32_t* ids, float* out, void* stream);

// ---- STRATA_LOOP_SKIP=measure (measurement only, opt-in): the size of a later pass's change, as running sums ----
// x and y: n_el floats of a group's residual rows (flat; x = the later state, y = the state it is compared with).  acc[0] += sum (x - y)^2,
// acc[1] += sum x^2, acc[2] += n_rows (double).  Accumulates across calls; the host reads acc after the window's sync.
void loop_skip_measure(const float* x, const float* y, int64_t n_el, int n_rows, double* acc, void* stream);

// ---- STRATA_LOOP_SKIP=on / STRATA_LOOP_MORE=on: the per-window pass decision (a device word the host reads between two graphs) ----
// One thread.  acc: a (sum (x-y)^2, sum x^2, rows) triple of loop_skip_measure for THIS window (zeroed with the window).  sig = sqrt(acc[0] / acc[1])
// (NaN when acc[1] is not positive).  stop = sig < thr[0] (strict: the skip rule on the entry change) or sig <= thr[0] (not strict: the pass
// has settled against the bound); a NaN signal or a NaN threshold never stops (the next pass runs).  The host spins on word[0] (mapped host
// memory) until it equals tag[0] or tag[0] + 1 (tag[0] is a fresh even number per window and decision, written by the host before the
// launch; +1 = stop).  sigout[0] = sig (mapped, for the log and the learner).
void loop_seg_decide(const double* acc, const float* thr, int strict, int32_t* word, const int32_t* tag, double* sigout, void* stream);

// ---- own-mode learner measurements (loop_adapter.cu): a (d, e, count) triple per measured quantity, per extra pass (loop_own_acc_block) ----
// entry (anchor vs m_prev) first; then the mixer at each core step s: d = sum delta^2, e = sum x^2 of the step's delta and input.  Allocated only by
// the learner; zeroed before each decode window; null (nothing launched) otherwise.
bool loop_own_acc_alloc(int n_doubles, std::string& err);
void loop_own_acc_reset(void* stream);
bool loop_own_acc_read(double* host, int n_doubles);
float loop_own_step_bound();   // the step bound in force (own_step_max)
// Per extra pass q: the entry triple, then one triple per core step s (the mixer's delta against its input).  A block is 3 * (1 + core_len).
inline int loop_own_acc_block(int core_len) { return 3 * (1 + core_len); }
inline int loop_own_acc_entry(int core_len, int q) { return loop_own_acc_block(core_len) * q; }
inline int loop_own_acc_mix(int core_len, int q, int s) { return loop_own_acc_block(core_len) * q + 3 + 3 * s; }
inline int loop_own_acc_total(int passes, int core_len, int rank) { return loop_own_acc_block(core_len) * passes + passes * rank; }
// C2 (STRATA_LOOP_OWN_ENTRY): after the 9 doubles per pass, one sum of squares per pass q and rank direction r: the entry's H[t, s, r] over the
// window's rows and streams.  Filled only after loop_own_entry_energy_on(rank); the learner's step for direction r is eps * sqrt(e / h2[r]).
inline int loop_own_acc_rank(int passes, int core_len, int rank, int q, int r) { return loop_own_acc_block(core_len) * passes + q * rank + r; }
/// C2: the entry's per-direction energy is measured from the next window on (rank > 0), and its accumulators are in the learner's buffer.
void loop_own_entry_energy_on(int rank);

// ---- STRATA_LOOP_SKIP=measure: per-row signals (measurement only; src/kernels/cuda/loop_own_row.cu) ----
// Each row t of a call adds to acc[3t] (a value sum), acc[3t+1] (a second sum), acc[3t+2] (1 when the row was measured).
// loop_own_row_ratio: acc[3t] += sum delta^2, acc[3t+1] += sum base^2 over the row (dim floats): delta = the own pass's change (the
//   low-rank delta, own_d) and base = the residual it is added to, so sqrt(acc[0] / acc[1]) is the row's |delta| / |R|.
// loop_row_margin: acc[3t] += w[t*K] - w[t*K+1]: the router's top-1 minus top-2 weight of the row (ranks are in descending order).
void loop_own_row_ratio(const float* delta, const float* base, int dim, int nt, double* acc, void* stream);
void loop_row_margin(const float* w, int K, int nt, double* acc, void* stream);

// The per-row buffer of the measurement: double [4][passes][rows][3].  Kinds: 0 the own entry's delta, 1 and 2 the own mixer's delta at the
// first and the last core step, 3 the router margin (pass 0, the core's exit).  The own launches write it only while `loop_own_row_capture`
// is on (the decode window's graph is recorded with it on; prompt reads are never recorded, so they write nothing).  attach: the store's
// buffer (nullptr detaches; not owned here: the caller frees it, and zeroes it before each window itself).
void loop_own_row_attach(double* buf, int rows, int passes);
void loop_own_row_capture(bool on, int row0);
inline int64_t loop_own_row_index(int kind, int passes, int rows, int q, int row) {
    return ((((int64_t) kind * passes) + q) * rows + row) * 3;
}

}  // namespace strata::kernels
