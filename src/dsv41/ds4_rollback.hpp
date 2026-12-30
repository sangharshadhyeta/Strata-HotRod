// Strata. src/dsv41/ds4_rollback.hpp - DS4_ROLLBACK=1 (opt-in): the host-side bookkeeping of the stand-in rollback, with no GPU in it.
//
// On a stand-in brake (ds4_standin_tune.hpp: the tuner halves the request's budget after flips) the serve loop rewinds the
// request to a restore point taken before the first flip and decodes on with the tighter budget, so the client never receives the
// text the stand-ins damaged.  This header holds what needs no engine: the ring of restore points and the choice among them
// (Ring), the held-back output (HoldBack), the named constants, and a self-test of both on synthetic flip positions (selftest()).
// The engine's state copy (a Check: every window ring and the compressors' partial groups) is the Ring's payload; ds4_model.cu
// takes and puts it back, ds4_main.cpp's serve loop drives the points, the hold-back and the rewind.  See docs/ROLLBACK-ds.md.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <utility>
#include <vector>

namespace strata::ds4::rb {

constexpr int64_t kStepTokens = 32;    ///< a restore point at the first boundary at or after every this many committed decode tokens
constexpr size_t kRingSize = 5;        ///< the newest points kept (the request's start point is kept besides them)
constexpr int64_t kHoldTokens = 128;   ///< output held back: a token goes out once it is this many positions behind the newest committed one
constexpr int kMaxRewinds = 16;        ///< rewinds a request may make (a brake halves the budget, so the real number is far below it)

/// A restore point: `tag` is the caller's count of tokens emitted before the point (the token the point resumes with is index `tag`),
/// `pos` the state's position (tokens fed), `payload` the engine's state copy.
template <class Payload>
struct Point {
    int64_t tag = 0;
    int64_t pos = 0;
    Payload payload{};
};

/// The request's start point and the newest kRingSize points after it, oldest first.
template <class Payload>
class Ring {
public:
    using P = Point<Payload>;
    void clear() {
        has_origin_ = false;
        ring_.clear();
        next_tag_ = 0;
    }
    /// A point is due when the request has none yet, or `tag` (tokens emitted before the next point's token) reached the next boundary.
    bool due(int64_t tag) const { return !has_origin_ || tag >= next_tag_; }
    bool empty() const { return !has_origin_; }
    /// Keeps `pt`: the first one is the request's start (never dropped), later ones go in the ring, the oldest leaving when it is full.
    void add(P&& pt) {
        next_tag_ = pt.tag + kStepTokens;
        if (!has_origin_) {
            origin_ = std::move(pt);
            has_origin_ = true;
            return;
        }
        ring_.push_back(std::move(pt));
        if (ring_.size() > kRingSize) ring_.pop_front();
    }
    /// The rewind's target for a brake whose first flip was at state position `first_flip_pos`: among the points whose output the client has
    /// not received (tag >= min_tag), the newest one at or before the flip (pos <= first_flip_pos), else the oldest of them; nullptr when
    /// every point was received.
    const P* pick(int64_t first_flip_pos, int64_t min_tag) const {
        const P* best = nullptr;
        each([&](const P& q) {
            if (q.tag >= min_tag && q.pos <= first_flip_pos && (best == nullptr || q.pos > best->pos)) best = &q;
        });
        if (best != nullptr) return best;
        each([&](const P& q) {
            if (q.tag >= min_tag && (best == nullptr || q.pos < best->pos)) best = &q;
        });
        return best;
    }
    /// After a rewind to the point with `tag`: the points after it are gone (the state no longer has their tokens), the next one is due a step later.
    void rewound_to(int64_t tag) {
        while (!ring_.empty() && ring_.back().tag > tag) ring_.pop_back();
        next_tag_ = tag + kStepTokens;
    }
    size_t count() const { return (has_origin_ ? 1u : 0u) + ring_.size(); }
    template <class F>
    void each(F&& f) const {
        if (has_origin_) f(origin_);
        for (const P& q : ring_) f(q);
    }

private:
    bool has_origin_ = false;
    P origin_;
    std::deque<P> ring_;
    int64_t next_tag_ = 0;
};

/// The emitted tokens by index; the ones from `released()` on are held.  A token is released once it is kHoldTokens positions behind the
/// newest one; a rewind drops held tokens only (it can never take back what was released).
class HoldBack {
public:
    void clear() {
        toks_.clear();
        released_ = 0;
    }
    void push(int tok) { toks_.push_back(tok); }
    int64_t emitted() const { return (int64_t) toks_.size(); }
    int64_t released() const { return released_; }
    /// The next token to send under the hold-back rule (token i when i + kHoldTokens < emitted), or false.
    bool next_ready(int& tok) {
        if (released_ + kHoldTokens + 1 > emitted()) return false;
        tok = toks_[(size_t) released_++];
        return true;
    }
    /// The request's end: every held token goes out.
    bool next_flush(int& tok) {
        if (released_ >= emitted()) return false;
        tok = toks_[(size_t) released_++];
        return true;
    }
    /// The first n tokens were sent already (a slot that takes over a request's hold-back: its admission token went out with the request).
    void sent_before(int64_t n) {
        if (n > released_ && n <= emitted()) released_ = n;
    }
    /// A rewind: the tokens from index n on are dropped; false (nothing changed) when some of them were already sent.
    bool truncate(int64_t n) {
        if (n < released_ || n > emitted()) return false;
        toks_.resize((size_t) n);
        return true;
    }

private:
    std::vector<int> toks_;
    int64_t released_ = 0;
};

/// DS4_RB_SELFTEST=1: the ring's bookkeeping, the choice of restore point on synthetic flip positions and the hold-back, no GPU.  One line per
/// check and a final PASS / FAIL line; the caller (ds4_main.cpp) ends the process with the result when the value is 2.
inline bool selftest() {
    bool ok = true;
    const auto check = [&](bool c, const char* what) {
        std::fprintf(stderr, "ds4: rollback selftest: %-62s %s\n", what, c ? "ok" : "FAIL");
        ok = ok && c;
    };
    // a request whose prompt ends at state position 1000: the start point (tag 0), then a point every kStepTokens tokens
    Ring<int> r;
    check(r.empty() && r.due(0) && r.count() == 0, "an empty ring: a point is due, none held");
    r.add({0, 1000, 0});
    check(!r.due(0) && !r.due(kStepTokens - 1) && r.due(kStepTokens), "the next point is due at one step after the last");
    for (int i = 1; i <= 7; ++i) r.add({i * kStepTokens, 1000 + i * kStepTokens, i});
    // the start and the newest five: tags 96, 128, 160, 192, 224 (32 and 64 left the ring)
    check(r.count() == 1 + kRingSize, "the ring keeps the start and the newest five");
    const Point<int>* p = r.pick(1000 + 200, 0);
    check(p != nullptr && p->tag == 192, "a flip at pos 1200: the newest point at or before it (tag 192)");
    p = r.pick(1000 + 192, 0);
    check(p != nullptr && p->tag == 192, "a flip exactly at a point's pos: that point (its state is before the flip's token)");
    p = r.pick(1000 + 191, 0);
    check(p != nullptr && p->tag == 160, "a flip one position before it: the point before (tag 160)");
    p = r.pick(1000 + 40, 0);
    check(p != nullptr && p->tag == 0, "a flip before every ring point: the request's start (tag 0)");
    p = r.pick(1000 + 40, 100);
    check(p != nullptr && p->tag == 128, "start and tag 96 already sent: none before the flip, so the oldest unsent (tag 128)");
    p = r.pick(1000 + 1000, 225);
    check(p == nullptr, "every point's output already sent: no rewind");
    r.rewound_to(160);
    check(r.count() == 1 + 3 && !r.due(160 + kStepTokens - 1) && r.due(160 + kStepTokens), "after a rewind to tag 160: later points gone, next one a step on");
    p = r.pick(1000 + 100000, 0);
    check(p != nullptr && p->tag == 160, "the restored point itself stays the newest");
    // the hold-back
    HoldBack h;
    int sent = 0, t = 0;
    bool order = true;
    for (int i = 0; i < 300; ++i) {
        h.push(i);
        while (h.next_ready(t)) order = order && t == sent++;
    }
    check(order && h.released() == 300 - kHoldTokens && sent == 300 - kHoldTokens, "300 tokens emitted: the first 172 sent in order, 128 held");
    check(!h.truncate(h.released() - 1), "a rewind below the sent tokens is refused, nothing dropped");
    check(h.emitted() == 300, "(and the held tokens are all still there)");
    check(h.truncate(250) && h.emitted() == 250, "a rewind within the held tokens drops them");
    for (int i = 250; i < 260; ++i) h.push(1000 + i);
    while (h.next_flush(t)) order = order && t == (sent < 250 ? sent : 1000 + sent), ++sent;
    check(order && sent == 260 && h.released() == 260, "the request's end sends every held token, the regenerated ones in place of the dropped");
    std::fprintf(stderr, "ds4: rollback selftest: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace strata::ds4::rb
