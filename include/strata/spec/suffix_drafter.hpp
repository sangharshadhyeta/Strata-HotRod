// include/strata/spec/suffix_drafter.hpp - plan v0.3 P6: the suffix-lookup drafter (no weights, no GPU).
//
// Proposes the tokens that followed the longest earlier occurrence of the sequence's current suffix: when the
// output quotes its input (edits, refactors, repeated code) the continuation is usually exact, and a verify pass
// accepts many tokens at once. It needs no model and costs microseconds.
//
// Index: every trigram of the history (prompt + accepted output) maps to its WAYS most recent end positions in a
// fixed-size open-addressing table, so memory is bounded (~20 bytes per history token) and appends are O(1).
// A proposal checks those candidates, extends each match backwards up to `max_match`, and takes the longest
// (most recent on ties). Matches shorter than `min_match` propose nothing.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::spec {

class SuffixDrafter {
public:
    static constexpr int WAYS = 4;

    explicit SuffixDrafter(int min_match = 3, int max_match = 32, size_t capacity_tokens = 1u << 19);

    void reset();
    /// Add tokens to the history (the prompt, then every accepted token).
    void append(const int32_t* tokens, size_t n);
    void append(int32_t token) { append(&token, 1); }

    /// Write up to `max_k` proposed next tokens to `out`; returns how many (0 = no match of at least min_match).
    int propose(int max_k, int32_t* out);

    /// --lookup-chain: as propose(), for the history followed by `extra` (the draft head's proposal for the next
    /// tokens), so the lookup continues where those drafts end. The history itself is unchanged; the extra tokens are
    /// only part of the suffix being matched and may be read back as part of a periodic continuation.
    int propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out);

    // ---- a history that outlives the request (--suffix-history) --------------------------------------------------------
    // The serve loop resets this drafter for every request, so a phrase the user typed yesterday can never be drafted today.
    // A second drafter, the BASE, holds the text of earlier requests (and is kept on disk between runs); `propose` asks it only when
    // this drafter's own history has no match, so what a request drafts from itself is exactly what it drafted before.  The base is
    // not owned and must not change during a `propose`.
    void set_base(const SuffixDrafter* base) { base_ = base; }
    /// Append the tokens of `seq` that `previous` (the request before it) did not already hold: a continued conversation is its old
    /// text plus a new turn, so only the new turn is new.  A shared start shorter than 32 tokens is a coincidence, not a continued
    /// conversation, and all of `seq` is added.  Keeps the history inside its capacity by dropping the oldest half when it would
    /// overflow.  Returns the tokens appended.
    size_t absorb(const std::vector<int32_t>& seq, const std::vector<int32_t>& previous);
    /// Keep the last `keep` tokens only and rebuild the index.
    void compact(size_t keep);
    size_t capacity_tokens() const { return capacity_tokens_; }
    /// The history as a file, an append log ("STRSFX02"): a header (the vocabulary size, so another model's file is refused), then one record per
    /// save: a count, that many token ids, a checksum of the record.  `save_history` writes the whole history as one record (a new file, atomically);
    /// `append_history` adds the last `count` tokens as one more record to the file, so a request that just ended costs the write of its own tokens
    /// only and a crash loses at most the request in flight.  `compactions()` counts the times the oldest half was dropped: the file then no
    /// longer matches the history and must be rewritten with `save_history`.
    bool save_history(const std::string& path, uint32_t vocab_tag, std::string& err) const;
    bool append_history(const std::string& path, uint32_t vocab_tag, size_t count, std::string& err) const;
    size_t compactions() const { return compactions_; }
    /// Replace the history with a file's records (the last 3/4 of the capacity if the file holds more; "STRSFX01" files of the first version are read
    /// too).  A file made for another vocabulary or with a bad header is refused and the history stays as it was.  A damaged or half-written LAST
    /// record is dropped and the records before it are kept; `needs_rewrite()` is then true (as it is for a first-version file): appending after a
    /// bad tail would hide the new records, so the caller writes the file anew with `save_history`.
    bool load_history(const std::string& path, uint32_t vocab_tag, std::string& err);
    bool needs_rewrite() const { return needs_rewrite_; }

    /// Length of the match behind the last proposal (0 if none).
    int last_match() const { return last_match_; }
    size_t size() const { return hist_.size(); }
    const std::vector<int32_t>& history() const { return hist_; }

private:
    struct Slot {
        uint64_t key = 0;             // trigram hash + 1 (0 = empty)
        uint32_t pos[WAYS] = {};      // end positions, most recent first
        uint8_t n = 0;
    };
    Slot* find_slot(uint64_t key, bool insert);
    const Slot* find_slot_ro(uint64_t key) const;
    uint64_t key_at(size_t end) const;
    int propose_from_base(uint64_t key, size_t cur, int max_k, int32_t* out);

    int min_match_, max_match_;
    std::vector<int32_t> hist_;
    std::vector<Slot> table_;
    size_t mask_ = 0;
    int last_match_ = 0;
    size_t capacity_tokens_ = 0;
    size_t compactions_ = 0;
    bool needs_rewrite_ = false;
    const SuffixDrafter* base_ = nullptr;
};

}  // namespace strata::spec
