// include/strata/ngram/ple_patch.hpp - a sparse, removable patch over the PLE n-gram table (the memory side of
// "Delta N-gram", arXiv 2610.31125).
//
// The model reads  T = T0 + delta  at every address: T0 is the frozen table in the model file (never modified), delta is
// this patch, held in FP32 for the rows that were written and zero everywhere else.  Clearing the patch gives the
// original model back exactly: an empty patch adds nothing, so no value of any read changes.
//
// WHAT IS HERE.  Only the storage and the update rule of the paper, nothing that decides WHAT to write:
//
//   * the D1 write operator (paper section 3.3), per block: for every row j addressed by n_j events (v_a, beta_a),
//         A_j = (1/n_j) sum beta_a v_a,   w_j = (1/n_j) sum beta_a,   delta_j <- (1 - w_j) delta_j + A_j,   c_j <- c_j + 1.
//     Averaging (not summing) keeps a row bounded: |delta_j+| <= max(|delta_j|, V) when every |v_a| <= V (Proposition 1).
//     n_j counts every event addressed to the row, including those with beta = 0.
//   * the optional lazy decay (paper section 3.3): delta_j <- alpha^elapsed delta_j, elapsed = blocks since the row was
//     last written; alpha = 1 (the default) is no decay.  A read applies the decay without writing it back.
//   * the read: add the (decayed) patch row to a decoded base row.
//   * a file format and a digest, so a patch can be kept between runs and named in the session fingerprint.
//
// WHAT IS NOT.  The writer (the network that turns the model's hidden states into the targets v_a and gates beta_a) is
// trained, is specific to one host model, and is a separate piece.  This class takes events from any source.
//
// Threads.  Reads (`add_rows`, the decode and prompt paths) take a shared lock and return at once while the patch is
// empty; a block write takes the exclusive lock, so a reader sees a whole row, before or after a block, never half of one.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::ngram {

/// One write event: the row a (position, head) pair addresses, the target for it and its gate.
struct PatchEvent {
    uint32_t row = 0;           ///< global row index in the table
    float beta = 0.0f;          ///< the gate, in [0, 1]
    const float* v = nullptr;   ///< the target, `dim` floats
};

class PlePatch {
public:
    /// `dim` = the table's row width in values (128 for Qwen4-35B-A3B, 160 for Qwen3.8), `n_rows` its row count.
    PlePatch(uint32_t dim, uint64_t n_rows, float alpha = 1.0f);

    uint32_t dim() const { return dim_; }
    uint64_t n_rows() const { return n_rows_; }
    float alpha() const { return alpha_; }

    /// No row has been written (or the patch was cleared).  Lock-free: this is the hot-path test.
    bool empty() const { return empty_.load(std::memory_order_acquire); }
    size_t size() const;              ///< rows written
    uint64_t clock() const;           ///< blocks written so far
    uint64_t version() const { return version_.load(std::memory_order_acquire); }   ///< +1 per write block and per clear

    void clear();                     ///< back to the original model; the clock restarts

    /// One block of the paper's D1.  Events of rows >= n_rows, a gate outside [0,1] and a non-finite value are refused
    /// (nothing is written).  A block of zero events is not a block: the clock does not move.
    bool write_block(const PatchEvent* events, size_t n, std::string& err);

    /// Add the patch of `row` to out[dim] (the decoded base row).  Returns whether the row has a patch.
    bool add_row(uint32_t row, float* out) const;
    /// `n` rows, out is n x dim floats, row-major.  Nothing happens (no lock) while the patch is empty.
    void add_rows(const uint32_t* rows, size_t n, float* out) const;

    /// The effective (decayed) patch of a row and its write count; false if the row was never written.
    bool get_row(uint32_t row, float* delta_out, uint32_t* count_out = nullptr) const;

    /// 16 hex digits naming the content (dim, rows, alpha, clock, every written row); empty while the patch is empty,
    /// so a run with no patch has the fingerprint it always had.
    std::string digest() const;

    /// File format "STRPLEP1": header, the written rows in row order, a checksum.  `load` replaces the content and
    /// refuses a file made for another row width or row count.
    bool save(const std::string& path, std::string& err) const;
    bool load(const std::string& path, std::string& err);
    /// Open a patch file for a table of this width and size.
    static std::unique_ptr<PlePatch> open(const std::string& path, uint32_t dim, uint64_t n_rows, std::string& err);

private:
    struct Row {
        std::vector<float> delta;   // FP32, dim values
        uint32_t count = 0;         // blocks that wrote this row (c_j)
        uint64_t last = 0;          // the clock when it was last brought up to date
    };
    float decay_factor(uint64_t last) const;   // alpha^(clock - last); 1 when alpha == 1

    uint32_t dim_;
    uint64_t n_rows_;
    float alpha_;
    uint64_t clock_ = 0;
    std::unordered_map<uint32_t, Row> rows_;
    mutable std::shared_mutex mu_;
    std::atomic<bool> empty_{true};
    std::atomic<uint64_t> version_{0};
};

}  // namespace strata::ngram
