// include/strata/qdh/row.hpp - QDH phase 2, steps M4 and its v2: one or more donor experts, through linear maps, correct one host layer's
// MoE output.  The hook (src/prefill/prefill.cpp, FFN half, after the combine that forms m.bo) is documented in
// docs/qdh-proposals/engine_m1_notes.md; the arithmetic is METHOD-qdh-phase2.md section 1.
//
// For one token with host MoE input x (width H, the host's n_embd), the host's routed part r and the host's row bo:
//   q      = (x - fwd_in_mean) @ fwd_W + fwd_out_mean          width Q (the donor's n_embd); fwd_W is [H, Q] row-major
//            (low rank: q = ((x - fwd_in_mean) @ fwd_U) @ fwd_V + fwd_out_mean, fwd_U [H, r], fwd_V [r, Q], W = U V)
//   ye     = sum over the picks e of w_e * expert_e(q)          width Q
//            picks: fixed mode (donor_expert) = that expert with w = 1; router mode (donor_top_n) = the donor's own router
//            (see below).  expert_e(q) = silu(gate q) * (up q), then down (the engine's native_expert arithmetic, fp32 here)
//   y      = (ye - bwd_in_mean) @ bwd_W + bwd_out_mean          width H (low rank as above, bwd_U [Q, r], bwd_V [r, H])
//   bo    += g * (y - r)      (g = 0: nothing is computed and nothing is added; the row is then bit-identical)
//
// Router mode: the donor's router (its blk.<layer>.ffn_gate_inp.weight, read from its GGUF) scores q over ALL donor experts,
// p = softmax(logits); the picks are the first donor_top_n of the stable order of -p (ties by index).  A pick in the candidate set
// (donor_experts, or the first donor_resident of the layer in donor_profile) has weight w = p (donor_renorm 0) or
// w = p / max(sum of the picks' p, 2^-14) (donor_renorm 1, the engine's router rule); a pick outside the set has weight 0 and is
// counted as missed.  Nothing outside the set is read.
//
// The map files are .npy (float32, C order), written by tools/qdh/align.py.  The donor's expert blobs are read ONCE, at open(), from the
// donor's own native pack (native_experts.txt + the named GGUF shards): only the candidate experts' slices, never the whole model.
#pragma once

#include "strata/core/geometry.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/qdh/demand_gate.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::qdh {

/// The spec file (plain text, one `key value` per line, `#` starts a comment).  Relative paths are taken from the spec's own
/// directory.  The donor's widths, expert count and layer count are NOT spec keys: they are read from the donor's GGUF (the
/// engine's own geometry reader, geometry_from_gguf) and the pack's header.  donor_n_embd / donor_n_ff / donor_n_expert are
/// optional CHECKS: when given, they must equal what the files say (0 = not given).
struct RowSpec {
    int64_t host_layer = -1;        ///< the host layer whose MoE output gets the row (the hook compares against it)
    int64_t donor_layer = -1;       ///< the donor layer the expert belongs to (its line in native_experts.txt)
    int64_t donor_expert = -1;      ///< fixed mode: the expert index within that layer (required when donor_top_n is not given)
    int64_t donor_top_n = 0;        ///< router mode: the donor router's picks per token (1..donor top-k); 0 = fixed mode
    int donor_renorm = 0;           ///< router mode: 1 = the picks' weights are renormalised (the engine's router rule); 0 = softmax weights.
                                    ///< pool mode: 0 = softmax weights (`scale router`), 1 = renormalised (`scale renorm`), 2 = unit weights (no scale)
    /// pool mode (spec v3 `pick router`): the donor layer's WHOLE expert pool, picked per token by the donor router (donor_top_n = topk
    /// picks, the candidate set is every expert).  The picked experts are computed on the HOST from a RAM tier of their raw native blobs
    /// (DonorTier, budget pool_ram_mib); a pick not in the tier is a miss (weight 0) and is read from the pack in the background.
    bool pool = false;
    int64_t pool_ram_mib = 512;     ///< pool mode: the RAM tier's budget in MiB (shared by the pool rows of the spec; the largest value)
    float min_prob = 0.0f;          ///< pool mode: a token whose top pick has p < min_prob is skipped (0: never)
    std::vector<int64_t> donor_experts;   ///< router mode: the candidate set of the donor layer (explicit list), or
    int64_t donor_resident = 0;     ///< router mode: the first M experts of this layer in donor_profile (STRP rank order), instead
    std::string donor_profile;      ///< of donor_experts
    int64_t dump_rows = 16;         ///< with STRATA_QDH_ROW_DUMP set: how many rows of this layer the dump keeps (first ones)
    int64_t donor_n_embd_req = 0;   ///< optional check against the donor GGUF (0: not given)
    int64_t donor_n_ff_req = 0;     ///< optional check against the donor GGUF (0: not given)
    int64_t donor_n_expert_req = 0; ///< optional check against the donor GGUF and the pack header (0: not given)
    float weight = 0.0f;            ///< g, in [0, 1]
    float map_score = 1.0f;         ///< share_conf: this row's map test R2 from the fit; scales how sure the donor counts
    /// baby step 27 (the donor row in the extra loop pass): 1 = the row is a LOOP row.  It runs only on the extra passes (pass > 0) of a
    /// looping window - with STRATA_LOOP_SKIP=detector, only when the loop detector fired on the window (the plain window runs the plain
    /// graph, whose steps are all pass 0, so the row never runs there).  The normal pass stays pure host.
    int64_t loop_pass = 0;
    /// baby step 27: 1 = REPLACE mode.  The row's share replaces the host's routed experts at the hooked layer for the window's tokens:
    /// bo += g * (y - routed) with g = weight, so weight 1 overwrites the host's routed output with the donor's translated mixture (the
    /// shared expert stays).  A replace row runs on every token of its window (no demand gate, no min_prob skip): the host's experts are
    /// replaced, not added beside.
    int64_t replace = 0;
    /// pool rows: 1 = the donor picks and the row's share are decided per token by router confidence (k_share); `weight` then only
    /// switches the row on
    int64_t share_conf = 0;
    int64_t min_donor = 0;          ///< share_conf: donor picks that always enter, whatever the confidence (0: none)
    int64_t shuffle_lag = 0;        ///< a test control: the row adds the donor output of this many tokens back (0: off)
    /// pool router rows: 1 = a winning donor pick that is not in the RAM tier takes the best-scoring RAM-resident donor expert under the
    /// donor engine's stand-in rank rule (ds4_model.cu, STRATA_STANDIN): ranks below floor - 1 exact; rank floor - 1 within `edge` router
    /// logits; ranks from the floor on when weight x logit gap <= budget.  wmax > 0: a pick at or above that weight stays.  The values are
    /// the donor server's own settings, given in the spec.
    int64_t standin = 0;
    int64_t standin_floor = 3;
    double standin_edge = 1.0, standin_budget = 0.1, standin_wmax = 0.2;   // wmax: the DeepSeek server's setting
    /// baby step 27's supported map (step 26's same-token form): the row's donor input is the host's state AND the donor's own state at
    /// the current token, projected to its top components: q = (concat(x, (donor_state - pca_mu) @ pca_V) - supp_in_mean) @ supp_W +
    /// supp_out_mean.  The donor state comes from the donor engine's dump (donor_state_dir: donor_idx.json maps each host token position
    /// to the donor's token index, state_L<L>.bin holds [n_tokens][donor_n_embd] float32 per dumped donor layer).  Given supp_W, the
    /// row's fwd map is not used (the supported map replaces it); the bwd map still translates the donor experts' output back.
    std::string supp_W, supp_in_mean, supp_out_mean, supp_pca_mu, supp_pca_V, donor_state_dir;
    /// baby step 37 (the single pass): the forward map's second input (Qwen's table values), the donor's attention over the translated
    /// past, and the per-position table-value dump.  q = (x - fwd_in_mean) @ fwd_W + (ple - fwd_ple_mean) @ fwd_ple_W + fwd_out_mean,
    /// then the donor's attention for donor_layer runs over the translated past (a 256-deep ring of translated states per row) and its
    /// output is added to q BEFORE the router; the experts and the bwd (return) map follow as usual.  Given attn_dir, the row is a
    /// single-pass row.
    std::string attn_dir, ple_file;   // fwd_ple_W / fwd_ple_mean: below
    /// demand gate (spec key `gate`, demand_gate.hpp): signal 0 = no gate (the row is always on); signal 1 = entropy, the row runs only while
    /// the gate is on (its weight is 0 otherwise, so the row adds nothing and computes nothing)
    DemandGateParams gate;
    std::string donor_pack;         ///< directory holding native_experts.txt
    std::string donor_shard_dir;    ///< directory holding the GGUF shards that native_experts.txt names (empty: donor_pack)
    /// the --native GGUF: the shard a pack line without a shard column (or with an empty field) reads from, as the engine's
    /// expert_layout_load does (a name beside donor_shard_dir).  Needed only by such a pack; empty = not given.
    std::string donor_native;
    /// host -> donor: either fwd_W [H, Q] (dense) or fwd_U [H, r] and fwd_V [r, Q] with fwd_rank r (low rank); plus the two means
    std::string fwd_W, fwd_U, fwd_V, fwd_in_mean, fwd_out_mean;
    int64_t fwd_rank = 0;
    /// optional second input of a dense fwd map: the host's n-gram table values of the token, q += (ple - fwd_ple_mean) @ fwd_ple_W [H, Q]
    std::string fwd_ple_W, fwd_ple_mean;
    /// optional third input: the donor's Engram rows for the host's tokens (qdh/engram_feed.hpp), q += rows @ fwd_eng_W
    std::string fwd_eng_W, eng_lookup, eng_pack;
    int eng_layer = 14;
    /// donor -> host: bwd_W [Q, H], or bwd_U [Q, r] and bwd_V [r, H] with bwd_rank r; plus the two means
    std::string bwd_W, bwd_U, bwd_V, bwd_in_mean, bwd_out_mean;
    int64_t bwd_rank = 0;
};

/// Reads and checks the spec file (no file of the maps or the pack is opened here).  One row only, and not a pool row: the prompt path.
bool load_spec(const std::string& path, RowSpec& s, std::string& err);

/// Reads the spec file as its rows: a file without a `row` line is one row (v2, the same keys and checks as load_spec); blocks separated
/// by a line `row` are the rows of a v3 spec.  Two rows on one host layer are refused.
bool load_spec_rows(const std::string& path, std::vector<RowSpec>& rows, std::string& err);

/// Reads a float32 .npy file whose data holds exactly `n_elems` values (C order; the header is skipped by its own length).
/// The byte count of the file must match n_elems exactly, which also rejects a float64 or a wrong shape.
bool load_npy_f32(const std::string& path, int64_t n_elems, std::vector<float>& out, std::string& err);

/// Writes the dump file (STRATA_QDH_ROW_DUMP, both paths): "QDHD", u32 version 1, u32 H, u32 n_rows, u32 top_n; then the arrays, C order,
/// little-endian: x [n][H] f32, routed [n][H] f32, y [n][H] f32 (the unweighted row output), picks [n][top_n] i32, weights [n][top_n] f32.
/// `routed` is the host's routed part of the row (the same one the row subtracts).
bool write_dump_file(const std::string& path, int64_t H, int64_t top_n, int64_t n_rows, const float* x, const float* routed, const float* y,
                     const int32_t* picks, const float* weights, std::string& err);

/// The prompt path's collector: the first `want` rows of the hooked layer, kept on the host and written with write_dump_file.
class PromptDump {
public:
    /// Reads STRATA_QDH_ROW_DUMP (empty: off).  Sizes the buffers for `want` rows of width H with top_n picks.
    void enable(int64_t H, int64_t top_n, int64_t want);
    bool on() const { return on_; }
    bool full() const { return n_ >= want_; }
    /// Keeps one row (ignored when full).
    void add(const float* x, const float* routed, const float* y, const std::vector<int64_t>& picks, const std::vector<float>& w);
    /// Writes the rows kept so far, when rows were added since the last write (nothing otherwise).
    bool write(std::string& err) const;
    const std::string& path() const { return path_; }
private:
    bool on_ = false;
    mutable bool dirty_ = false;   ///< rows added since the last successful write
    std::string path_;
    int64_t H_ = 0, K_ = 0, want_ = 0, n_ = 0;
    std::vector<float> x_, r_, y_, w_;
    std::vector<int32_t> p_;
};

/// One linear map of the row: dense (W [din][dout]) or low rank (U [din][rank], V [rank][dout], W = U V), with the input and output means.
/// Every vector is float32 on the host; the device copies are fp16 (DecodeRow).
struct Map {
    int64_t din = 0, dout = 0, rank = 0;   ///< rank 0: dense
    std::vector<float> W, U, V, in_mean, out_mean;
};

/// The donor's expert(s) plus the two maps, opened once.  No allocation in compute() or apply_corrected().
class QdhRow {
public:
    /// Opens the spec's maps, the donor's geometry (its GGUF), its candidate experts and, in router mode, its router.  Fails with a
    /// reason on any mismatch of shapes, of the pack's header and blob size and of the expert's format.
    bool open(const RowSpec& spec, int64_t host_n_embd, std::string& err);

    /// y (width host_n_embd) = the unweighted row for host input x (width host_n_embd).
    void compute(const float* x, float* y);

    /// row += g * (y - routed) for host input x.  Does nothing at all when g == 0 (no compute, no add).
    void apply_corrected(const float* x, const float* routed, float* row);

    const RowSpec& spec() const { return spec_; }
    int64_t host_n_embd() const { return H_; }
    int64_t donor_n_embd() const { return Q_; }     ///< from the donor GGUF (geometry_from_gguf)
    int64_t donor_n_ff() const { return F_; }       ///< from the donor GGUF
    int64_t donor_n_expert() const { return NE_; }  ///< from the donor GGUF
    int64_t donor_top_k() const { return top_k_; }  ///< the donor's expert_used_count
    bool router_mode() const { return router_; }
    /// The candidate experts (fixed mode: the one expert).  Candidate c's blob is the c-th entry.
    const std::vector<int64_t>& candidates() const { return cand_; }
    /// Candidate c dequantised with ggml's to_float: gate and up [F][Q], down [Q][F] (fp32, host).
    bool dense_expert(size_t c, std::vector<float>& gate, std::vector<float>& up, std::vector<float>& down) const;
    /// Router mode: the donor router [NE][Q] (fp32, from ggml's to_float).
    const std::vector<float>& router_dense() const { return router_f_; }
    /// Pool mode: reads expert e's RAW native blob (its gate, up and down slices, as the pack stores them; native_format().bytes bytes)
    /// into dst.  Reads only those three slices.  Thread-safe (reads files only).  False with err on a read failure.
    bool read_blob(int64_t e, uint8_t* dst, std::string& err) const;
    /// The native expert format of the donor layer (blob size, the per-role offsets; the CPU kernels take it).
    const strata::kernels::cpu::NativeFmt& native_format() const { return fmt_; }

    /// After compute() / apply_corrected(): the unweighted y of the last call (host_n_embd floats), the picks it used and their weights
    /// (fixed mode: the one expert with weight 1; router mode: the top-n picks, weight 0 for a miss).
    const float* last_y() const { return y_.data(); }
    const std::vector<int64_t>& last_picks() const { return pick_; }
    const std::vector<float>& last_weights() const { return wpick_; }

    /// Router mode, counted over every compute() since open(): picks made, and picks outside the candidate set (weight 0).
    uint64_t picks() const { return n_picks_; }
    uint64_t missed() const { return n_missed_; }

    const Map& fwd() const { return fwd_; }
    const Map& fwd_ple() const { return fwd_ple_; }   ///< empty W: no table input
    const Map& bwd() const { return bwd_; }

private:
    /// out[dout] = map(in[din]): (in - in_mean) @ W + out_mean, or through the rank: ((in - in_mean) @ U) @ V + out_mean.  tmp: rank floats.
    static void apply_map(const Map& m, const float* in, float* out, float* tmp);

    RowSpec spec_;
    int64_t H_ = 0, Q_ = 0, F_ = 0, NE_ = 0, top_k_ = 0;
    bool router_ = false;
    strata::kernels::cpu::NativeFmt fmt_{};
    std::vector<int64_t> cand_;    ///< the candidate experts; blob c (c-th candidate) is at blob_ + c * fmt_.bytes
    std::vector<uint8_t> raw_;     ///< the candidate blobs, with slack for the 64-byte alignment below
    uint8_t* blob_ = nullptr;      ///< raw_ aligned to 64 bytes: each blob [gate | up | down] contiguous, fmt_.bytes long
    // pool mode (read_blob): the shard file, the GGUF offset of expert 0, the bytes per expert and the blob position of each role
    std::string pack_shard_[3];
    uint64_t pack_off_[3] = {0, 0, 0};
    uint64_t role_bytes_[3] = {0, 0, 0};
    uint64_t role_dst_[3] = {0, 0, 0};
    std::vector<float> router_f_;  ///< router mode: the donor router, [NE][Q] float (the GGUF tensor, to_float)
    Map fwd_, bwd_, fwd_ple_;
    std::vector<float> q_, h_, ye_, y_, acc_, tmp_;   ///< scratch: Q, F, Q, H, Q, rank (preallocated in open)
    std::vector<float> logits_, prob_, wpick_;      ///< router mode scratch: NE, NE, top_n
    std::vector<int64_t> pick_;                     ///< top_n expert ids (fixed mode: one)
    uint64_t n_picks_ = 0, n_missed_ = 0;
};

}  // namespace strata::qdh
