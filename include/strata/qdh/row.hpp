// include/strata/qdh/row.hpp - QDH phase 2, step M4 (prompt path): one donor expert, through fixed linear maps, corrects one host
// layer's MoE output.  The hook (src/prefill/prefill.cpp, FFN half, after the combine that forms m.bo) is documented in
// docs/qdh-proposals/engine_m1_notes.md; the arithmetic is METHOD-qdh-phase2.md section 1, with ONE fixed expert and the
// host-alone reference `routed` (the host's routed part of bo, without the shared expert).
//
// For one token with host MoE input x (width H, the host's n_embd), the host's routed part r and the host's row bo:
//   q      = (x - fwd_in_mean) @ fwd_W + fwd_out_mean          width Q (donor n_embd); fwd_W is [H, Q] row-major
//   ye     = donor expert(q)  (native_expert_forward: silu(gate q) * (up q), then down)   width Q
//   y      = (ye - bwd_in_mean) @ bwd_W + bwd_out_mean          width H; bwd_W is [Q, H] row-major
//   bo    += g * (y - r)      (g = 0: nothing is computed and nothing is added; the row is then bit-identical)
//
// The map files are .npy (float32, C order), written by tools/qdh/align.py.  The donor expert is read ONCE, at open(), from donor's own
// native pack (native_experts.txt + the named GGUF shards): only the one expert's three slices are read, never the whole model.
#pragma once

#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/core/geometry.hpp"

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
    int64_t donor_expert = -1;      ///< the expert index within that layer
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

/// One donor expert plus the two maps, opened once.  No allocation in compute() or apply_corrected().
class QdhRow {
public:
    /// Opens the spec's maps and donor expert for a host of width `host_n_embd`.  Fails with a reason on any mismatch of shapes,
    /// of the pack's header and blob size and of the expert's format.
    bool open(const RowSpec& spec, int64_t host_n_embd, std::string& err);

    /// y (width host_n_embd) = the unweighted row for host input x (width host_n_embd).
    void compute(const float* x, float* y);

    /// row += g * (y - routed) for host input x.  Does nothing at all when g == 0 (no compute, no add).
    void apply_corrected(const float* x, const float* routed, float* row);

    const RowSpec& spec() const { return spec_; }
    int64_t host_n_embd() const { return H_; }
    int64_t donor_n_embd() const { return Q_; }     ///< from the donor GGUF (geometry_from_gguf)
    int64_t donor_n_ff() const { return F_; }       ///< from the donor GGUF

    /// Dense float views for the device path (M5), filled by open(): the expert dequantised with ggml's to_float, row-major.
    /// gate and up [F][Q], down [Q][F].  The maps: fwd_W [H][Q], bwd_W [Q][H] (the vectors below, the same as the host path uses).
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
    int64_t H_ = 0, Q_ = 0, F_ = 0;
    strata::kernels::cpu::NativeFmt fmt_{};
    std::vector<uint8_t> raw_;     ///< the expert blob, with slack for the 64-byte alignment below
    uint8_t* blob_ = nullptr;      ///< raw_ aligned to 64 bytes: [gate | up | down] contiguous, fmt_.bytes long
    std::vector<float> fwd_W_, fwd_in_, fwd_out_;   ///< H*Q, H, Q
    std::vector<float> bwd_W_, bwd_in_, bwd_out_;   ///< Q*H, Q, H
    std::vector<float> gate_f_, up_f_, down_f_;     ///< F*Q, F*Q, Q*F (dense, from the blob; M5)
    std::vector<float> q_, h_, ye_, y_;             ///< scratch: Q, F, Q, H (preallocated in open; no allocation in compute)
};

}  // namespace strata::qdh
