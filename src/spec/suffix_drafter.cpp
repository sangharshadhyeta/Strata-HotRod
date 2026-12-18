// src/spec/suffix_drafter.cpp - see include/strata/spec/suffix_drafter.hpp.
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace strata::spec {

namespace {
uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}
}  // namespace

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match, max_match)), capacity_tokens_(capacity_tokens) {
    size_t cap = 1;
    while (cap < capacity_tokens * 2) cap <<= 1;          // load factor <= 0.5 at the nominal capacity
    table_.assign(cap, Slot{});
    mask_ = cap - 1;
    hist_.reserve(capacity_tokens);
}

void SuffixDrafter::reset() {
    hist_.clear();
    std::fill(table_.begin(), table_.end(), Slot{});
    last_match_ = 0;
}

uint64_t SuffixDrafter::key_at(size_t end) const {
    const uint64_t a = (uint32_t) hist_[end - 2], b = (uint32_t) hist_[end - 1], c = (uint32_t) hist_[end];
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;   // never 0
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(uint64_t key, bool insert) {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = table_[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            return &s;
        }
    }
    return nullptr;                                         // table full: the history outgrew its capacity
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        hist_.push_back(tokens[i]);
        const size_t end = hist_.size() - 1;
        if (end < 2) continue;
        Slot* s = find_slot(key_at(end), true);
        if (s == nullptr) continue;
        for (int w = WAYS - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
        s->pos[0] = (uint32_t) end;
        if (s->n < WAYS) ++s->n;
    }
}

const SuffixDrafter::Slot* SuffixDrafter::find_slot_ro(uint64_t key) const {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        const Slot& s = table_[i];
        if (s.key == key) return &s;
        if (s.key == 0) return nullptr;
    }
    return nullptr;
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    const uint64_t key = key_at(cur);
    size_t best_end = 0;
    int best_len = 0;
    if (const Slot* s = find_slot(key, false)) {
        for (int w = 0; w < s->n; ++w) {
            const size_t p = s->pos[w];
            if (p >= cur) continue;                             // the current suffix itself
            int len = 0;
            while (len < max_match_ && len <= (int) p && hist_[p - len] == hist_[cur - len]) ++len;
            if (len > best_len) { best_len = len; best_end = p; }   // most recent first, so ties keep the newer
        }
    }
    if (best_len < min_match_) {
        const int kb = base_ != nullptr ? propose_from_base(key, cur, max_k, out) : 0;
        if (kb > 0 || facts_ == nullptr) return kb;
        return propose_from(facts_, key, cur, max_k, out, true);   // last: the memory's facts
    }
    last_match_ = best_len;
    int k = 0;
    // The continuation may run into the current suffix (periodic text); reading history up to `cur` is valid.
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    return k;
}

int SuffixDrafter::propose_from(const SuffixDrafter* src, uint64_t key, size_t cur, int max_k, int32_t* out, bool stop_at_sep) {
    const Slot* s = src->find_slot_ro(key);
    if (s == nullptr) return 0;
    size_t best_end = 0;
    int best_len = 0;
    for (int w = 0; w < s->n; ++w) {
        const size_t p = s->pos[w];                             // an end position in the other drafter's history
        int len = 0;
        while (len < max_match_ && len <= (int) p && (size_t) len <= cur && src->hist_[p - len] == hist_[cur - len]) ++len;
        if (len > best_len) { best_len = len; best_end = p; }
    }
    if (best_len < min_match_) return 0;
    int k = 0;
    for (size_t q = best_end + 1; q < src->hist_.size() && k < max_k; ++q) {   // the other drafter's own text only
        if (stop_at_sep && src->hist_[q] == facts_sep_) break;                   // a fact ends where the next one starts
        out[k++] = src->hist_[q];
    }
    if (k > 0) last_match_ = best_len;
    return k;
}

bool SuffixDrafter::fact_next(const int32_t* extra, int n_extra, int min_len, int32_t& tok, int* len_out) {
    if (facts_ == nullptr || n_extra < 0 || n_extra > 32 || min_len < 3) return false;
    const size_t n0 = hist_.size();
    hist_.insert(hist_.end(), extra, extra + n_extra);     // only part of the suffix being matched, as in propose_after
    bool found = false;
    const size_t n = hist_.size();
    if (n >= 4) {
        const size_t cur = n - 1;
        if (const Slot* s = facts_->find_slot_ro(key_at(cur))) {
            size_t best_end = 0;
            int best_len = 0;
            for (int w = 0; w < s->n; ++w) {
                const size_t p = s->pos[w];
                int len = 0;
                while (len < max_match_ && len <= (int) p && (size_t) len <= cur && facts_->hist_[p - len] == hist_[cur - len]) ++len;
                if (len > best_len) { best_len = len; best_end = p; }
            }
            if (best_len >= min_len && best_end + 1 < facts_->hist_.size() && facts_->hist_[best_end + 1] != facts_sep_) {
                tok = facts_->hist_[best_end + 1];
                if (len_out) *len_out = best_len;
                found = true;
            }
        }
    }
    hist_.resize(n0);
    return found;
}

bool SuffixDrafter::load_token_file(const std::string& path, uint32_t vocab_tag, int32_t& sep, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) { err = "cannot open " + path; return false; }
    std::vector<unsigned char> data;
    unsigned char buf[65536];
    for (size_t r; (r = std::fread(buf, 1, sizeof buf, f)) > 0;) data.insert(data.end(), buf, buf + r);
    std::fclose(f);
    if (data.size() < 32 || std::memcmp(data.data(), "STRFACT1", 8) != 0) { err = path + " is not a facts file"; return false; }
    uint32_t tag, sp; uint64_t n;
    std::memcpy(&tag, &data[8], 4); std::memcpy(&sp, &data[12], 4); std::memcpy(&n, &data[16], 8);
    if (tag != 0 && tag != vocab_tag) { err = path + " is for another vocabulary"; return false; }   // 0: the server's own tokenizer, rewritten at its start
    if (n > (uint64_t) capacity_tokens_ || 24 + 4 * n + 8 != data.size()) { err = path + " is truncated or larger than the facts index"; return false; }
    uint64_t h = 1469598103934665603ull;                    // FNV-1a over the header after the magic and the ids
    for (size_t i = 8; i < 24 + 4 * n; ++i) { h ^= data[i]; h *= 1099511628211ull; }
    uint64_t want; std::memcpy(&want, &data[24 + 4 * n], 8);
    if (h != want) { err = path + " is damaged (checksum)"; return false; }
    std::vector<int32_t> toks((size_t) n);
    if (n) std::memcpy(toks.data(), &data[24], 4 * (size_t) n);
    reset();
    sep = (int32_t) sp;
    append(toks.data(), toks.size());
    return true;
}

int SuffixDrafter::propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out) {
    if (n_extra <= 0) return propose(max_k, out);
    // the index holds the history's trigrams only: appended without indexing, the extra tokens just form the suffix
    const size_t n0 = hist_.size();
    hist_.insert(hist_.end(), extra, extra + n_extra);
    const int k = propose(max_k, out);
    hist_.resize(n0);
    return k;
}

void SuffixDrafter::compact(size_t keep) {
    if (keep >= hist_.size()) return;
    ++compactions_;
    std::vector<int32_t> tail(hist_.end() - (ptrdiff_t) keep, hist_.end());
    std::fill(table_.begin(), table_.end(), Slot{});
    hist_.clear();
    last_match_ = 0;
    append(tail.data(), tail.size());
}

size_t SuffixDrafter::absorb(const std::vector<int32_t>& seq, const std::vector<int32_t>& previous) {
    size_t common = 0;
    const size_t m = std::min(seq.size(), previous.size());
    while (common < m && seq[common] == previous[common]) ++common;
    if (common < 32) common = 0;
    if (seq.size() <= common) return 0;
    size_t from = common;
    size_t add = seq.size() - from;
    if (add > capacity_tokens_ / 2) { from = seq.size() - capacity_tokens_ / 2; add = capacity_tokens_ / 2; }   // more than half the capacity: its tail only
    if (hist_.size() + add > capacity_tokens_) compact(capacity_tokens_ / 2 > add ? capacity_tokens_ / 2 - add : 0);
    append(seq.data() + from, add);
    return add;
}

namespace {
constexpr char kHistMagic1[8] = {'S', 'T', 'R', 'S', 'F', 'X', '0', '1'};   // the first version: one record, a whole-file checksum
constexpr char kHistMagic2[8] = {'S', 'T', 'R', 'S', 'F', 'X', '0', '2'};   // the append log
uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
bool write_record(FILE* f, const int32_t* toks, size_t n) {
    const uint32_t n32 = (uint32_t) n;
    uint64_t h = fnv(&n32, 4);
    h = fnv(toks, n * sizeof(int32_t), h);
    return std::fwrite(&n32, 4, 1, f) == 1 && (n == 0 || std::fwrite(toks, sizeof(int32_t), n, f) == n) && std::fwrite(&h, 8, 1, f) == 1;
}
}  // namespace

bool SuffixDrafter::save_history(const std::string& path, uint32_t vocab_tag, std::string& err) const {
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) { err = "suffix history: cannot write " + tmp; return false; }
    const uint32_t ver = 2;
    bool ok = std::fwrite(kHistMagic2, 1, 8, f) == 8 && std::fwrite(&ver, 4, 1, f) == 1 && std::fwrite(&vocab_tag, 4, 1, f) == 1;
    if (ok && !hist_.empty()) ok = write_record(f, hist_.data(), hist_.size());
    ok = (std::fclose(f) == 0) && ok;
    if (!ok) { std::remove(tmp.c_str()); err = "suffix history: write to " + tmp + " failed"; return false; }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) { std::remove(tmp.c_str()); err = "suffix history: cannot move " + tmp + " to " + path; return false; }
    return true;
}

bool SuffixDrafter::append_history(const std::string& path, uint32_t vocab_tag, size_t count, std::string& err) const {
    if (count == 0) return true;
    if (count > hist_.size()) count = hist_.size();
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return save_history(path, vocab_tag, err);      // no file yet: the whole history, atomically
    std::fclose(f);
    f = std::fopen(path.c_str(), "ab");
    if (!f) { err = "suffix history: cannot append to " + path; return false; }
    const bool ok = write_record(f, hist_.data() + (hist_.size() - count), count);
    const bool closed = std::fclose(f) == 0;
    if (!ok || !closed) { err = "suffix history: append to " + path + " failed"; return false; }
    return true;
}

bool SuffixDrafter::load_history(const std::string& path, uint32_t vocab_tag, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "suffix history: cannot open " + path; return false; }
    char magic[8]; uint32_t ver = 0, tag = 0;
    bool ok = std::fread(magic, 1, 8, f) == 8 && std::fread(&ver, 4, 1, f) == 1 && std::fread(&tag, 4, 1, f) == 1;
    const bool v1 = ok && std::memcmp(magic, kHistMagic1, 8) == 0, v2 = ok && std::memcmp(magic, kHistMagic2, 8) == 0;
    if (!v1 && !v2) { std::fclose(f); err = "suffix history: " + path + " is not a history file"; return false; }
    if (tag != vocab_tag) { std::fclose(f); err = "suffix history: " + path + " is for another vocabulary (" + std::to_string(tag) + ", this model has " + std::to_string(vocab_tag) + ")"; return false; }
    std::vector<int32_t> toks;
    bool tail_bad = false;
    if (v1) {   // version 1: a count, the ids, a checksum of the whole file
        uint64_t n = 0;
        ok = std::fread(&n, 8, 1, f) == 1 && n <= (1ull << 33);
        if (ok) { toks.resize((size_t) n); ok = n == 0 || std::fread(toks.data(), sizeof(int32_t), toks.size(), f) == toks.size(); }
        uint64_t sum = 0;
        ok = ok && std::fread(&sum, 8, 1, f) == 1;
        if (ok) {
            uint64_t h = fnv(kHistMagic1, 8);
            h = fnv(&ver, 4, h); h = fnv(&tag, 4, h); h = fnv(&n, 8, h); h = fnv(toks.data(), toks.size() * sizeof(int32_t), h);
            ok = h == sum;
        }
        std::fclose(f);
        if (!ok) { err = "suffix history: " + path + " is damaged"; return false; }
    } else {    // version 2: records until the end of the file; a bad last record ends the read
        for (;;) {
            uint32_t n32 = 0;
            const size_t got = std::fread(&n32, 1, 4, f);
            if (got == 0) break;                                   // a clean end
            if (got != 4 || n32 > (1u << 31)) { tail_bad = true; break; }
            std::vector<int32_t> rec(n32);
            uint64_t sum = 0;
            if ((n32 != 0 && std::fread(rec.data(), sizeof(int32_t), n32, f) != n32) || std::fread(&sum, 8, 1, f) != 1) { tail_bad = true; break; }
            uint64_t h = fnv(&n32, 4);
            h = fnv(rec.data(), rec.size() * sizeof(int32_t), h);
            if (h != sum) { tail_bad = true; break; }
            toks.insert(toks.end(), rec.begin(), rec.end());
        }
        std::fclose(f);
    }
    for (int32_t t : toks) if (t < 0 || (uint32_t) t >= vocab_tag) { err = "suffix history: " + path + " holds a token id outside the vocabulary"; return false; }
    std::fill(table_.begin(), table_.end(), Slot{});
    hist_.clear();
    last_match_ = 0;
    const size_t keep = std::min(toks.size(), capacity_tokens_ * 3 / 4);
    append(toks.data() + (toks.size() - keep), keep);
    needs_rewrite_ = v1 || tail_bad || keep < toks.size();
    if (tail_bad) err = "suffix history: " + path + " ended in a damaged record, which was dropped";
    return true;
}

}  // namespace strata::spec
