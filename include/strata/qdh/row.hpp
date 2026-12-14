// include/strata/qdh/row.hpp - QDH phase 2, step M4 and its v2 (the donor's own router, step 2): one or more donor experts,
// through fixed linear maps, correct one host layer's MoE output.  The hook (src/prefill/prefill.cpp, FFN half, after the combine that
// forms m.bo) is documented in docs/qdh-proposals/engine_m1_notes.md; the arithmetic is METHOD-qdh-phase2.md section 1.
//
// For one token with host MoE input x (width H, the host's n_embd), the host's routed part r and the host's row bo:
//   q      = (x - fwd_in_mean) @ fwd_W + fwd_out_mean          width Q (the donor's n_embd); fwd_W is [H, Q] row-major
//   ye     = sum over the picks e of the donor's router (router mode) of w_e * expert_e(q)     width Q
//            - or, fixed mode (donor_expert): ye = expert_E(q)                                    (w = 1)
//            expert_e(q) = native_expert_forward: silu(gate q) * (up q), then down
//   y      = (ye - bwd_in_mean) @ bwd_W + bwd_out_mean          width H; bwd_W is [Q, H] row-major
//   bo    += g * (y - r)      (g = 0: nothing is computed and nothing is added; the row is then bit-identical)
//
// Router mode (donor_top_n): the donor's router (its ffn_gate_inp tensor, read from the donor GGUF) scores q over ALL donor experts,
// p = softmax(logits); the picks are the first donor_top_n of the stable order of -p (ties by index).  A pick that is in the candidate
// set (donor_experts, or the first donor_resident of the profile for this layer) keeps its weight w = p (donor_renorm 0) or
// w = p / max(sum of the picks' p, 2^-14) (donor_renorm 1, the engine's own router rule); a pick outside the set gets weight 0 and is
// counted (missed).  Nothing outside the set is read.
//
// The map files are .npy (float32, C order), written by tools/qdh/align.py.  The donor's expert blobs are read ONCE, at open(), from the
// donor's own native pack (native_experts.txt + the named GGUF shards): only the candidate experts' slices, never the whole model.
#pragma once

#include "strata/core/geometry.hpp"
#include "strata/kernels/cpu/native_expert.hpp"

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
    int donor_renorm = 0;           ///< router mode: 1 = the picks' weights are renormalised (the engine's router rule); 0 = softmax weights
    std::vector<int64_t> donor_experts;   ///< router mode: the candidate set of the donor layer (explicit list), or
    int64_t donor_resident = 0;     ///< router mode: the first M experts of this layer in donor_profile (STRP rank order), instead
    std::string donor_profile;      ///< of donor_experts
    int64_t dump_rows = 16;         ///< with STRATA_QDH_ROW_DUMP set: how many rows of this layer the dump keeps (first ones)
    int64_t donor_n_embd_req = 0;   ///< optional check against the donor GGUF (0: not given)
    int64_t donor_n_ff_req = 0;     ///< optional check against the donor GGUF (0: not given)
    int64_t donor_n_expert_req = 0; ///< optional check against the donor GGUF and the pack header (0: not given)
    float weight = 0.0f;            ///< g, in [0, 1]
    std::string donor_pack;         ///< directory holding native_experts.txt
    std::string donor_shard_dir;    ///< directory holding the GGUF shards that native_experts.txt names (empty: donor_pack)
    std::string fwd_W, fwd_in_mean, fwd_out_mean;   ///< host -> donor map files
    std::string bwd_W, bwd_in_mean, bwd_out_mean;   ///< donor -> host map files
};

/// Reads and checks the spec file (no file of the maps or the pack is opened here).
bool load_spec(const std::string& path, RowSpec& s, std::string& err);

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
    const std::vector<int64_t>& candidates() const { return cand_; }   ///< the candidate experts (fixed mode: the one expert)

    /// After compute() / apply_corrected(): the unweighted y of the last call (host_n_embd floats), the picks it used and their weights
    /// (fixed mode: the one expert with weight 1; router mode: the top-n picks, weight 0 for a miss).
    const float* last_y() const { return y_.data(); }
    const std::vector<int64_t>& last_picks() const { return pick_; }
    const std::vector<float>& last_weights() const { return wpick_; }

    /// Router mode, counted over every compute() since open(): picks made, and picks outside the candidate set (weight 0).
    uint64_t picks() const { return n_picks_; }
    uint64_t missed() const { return n_missed_; }

    /// Dense float views for the device path (M5), filled by open() in FIXED mode only (the router mode's device path is a later
    /// step): the expert dequantised with ggml's to_float, row-major.  gate and up [F][Q], down [Q][F].  The maps: fwd_W [H][Q],
    /// bwd_W [Q][H].
    const std::vector<float>& gate_dense() const { return gate_f_; }
    const std::vector<float>& up_dense() const { return up_f_; }
    const std::vector<float>& down_dense() const { return down_f_; }
    const std::vector<float>& fwd_W_dense() const { return fwd_W_; }
    const std::vector<float>& fwd_in_dense() const { return fwd_in_; }
    const std::vector<float>& fwd_out_dense() const { return fwd_out_; }
    const std::vector<float>& bwd_W_dense() const { return bwd_W_; }
    const std::vector<float>& bwd_in_dense() const { return bwd_in_; }
    const std::vector<float>& bwd_out_dense() const { return bwd_out_; }

private:
    RowSpec spec_;
    int64_t H_ = 0, Q_ = 0, F_ = 0, NE_ = 0, top_k_ = 0;
    bool router_ = false;
    strata::kernels::cpu::NativeFmt fmt_{};
    std::vector<int64_t> cand_;    ///< the candidate experts; blob c (c-th candidate) is at blob_ + c * fmt_.bytes
    std::vector<uint8_t> raw_;     ///< the candidate blobs, with slack for the 64-byte alignment below
    uint8_t* blob_ = nullptr;      ///< raw_ aligned to 64 bytes: each blob [gate | up | down] contiguous, fmt_.bytes long
    std::vector<float> router_f_;  ///< router mode: the donor router, [NE][Q] float (the GGUF tensor, to_float)
    std::vector<float> fwd_W_, fwd_in_, fwd_out_;   ///< H*Q, H, Q
    std::vector<float> bwd_W_, bwd_in_, bwd_out_;   ///< Q*H, Q, H
    std::vector<float> gate_f_, up_f_, down_f_;     ///< fixed mode: F*Q, F*Q, Q*F (dense, from the blob; M5)
    std::vector<float> q_, h_, ye_, y_;             ///< scratch: Q, F, Q, H (preallocated in open; no allocation in compute)
    std::vector<float> acc_, logits_, prob_, wpick_; ///< router mode scratch: Q (the weighted sum), NE, NE, top_n
    std::vector<int64_t> pick_;                     ///< router mode scratch: top_n expert ids
    uint64_t n_picks_ = 0, n_missed_ = 0;
};

}  // namespace strata::qdh
