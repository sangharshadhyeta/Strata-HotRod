// src/spec/suffix_drafter_test.cpp - plan v0.3 P6: suffix-lookup drafter tests and an offline simulation.
//
//   suffix_drafter_test                      unit tests
//   suffix_drafter_test --simulate [--k K] FILE.ids ...
//
// The simulation replays text as if a model had produced it: each step drafts up to K tokens, accepts the
// prefix that matches the true next tokens, and commits that prefix plus one model token (the verify pass's
// bonus). tokens/step is the lookup drafter's ceiling speedup on that text when a K+1-token verify costs the same
// as a 1-token step. Two regimes per file:
//   continue  history = first half of the prompt; generate its second half (natural continuation)
//   copy      history = the whole prompt; generate its middle third again (output quoting input: edits)
// No model runs; this measures the drafter on text, not on the model's own outputs.
#include "strata/spec/suffix_drafter.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using strata::spec::SuffixDrafter;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++g_fail; }
}

std::vector<int32_t> read_ids(const char* path) {
    std::ifstream f(path);
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    for (char& c : text) if (c == ',') c = ' ';
    std::istringstream in(text);
    std::vector<int32_t> ids;
    for (int32_t v; in >> v;) ids.push_back(v);
    return ids;
}

struct Sim { long steps = 0, tokens = 0, proposals = 0, accepted = 0; };

Sim simulate(const std::vector<int32_t>& history, const std::vector<int32_t>& target, int K) {
    SuffixDrafter d(3, 32, history.size() + target.size() + 16);
    d.append(history.data(), history.size());
    Sim s;
    std::vector<int32_t> draft(K);
    size_t i = 0;
    while (i < target.size()) {
        const int n = d.propose(K, draft.data());
        int a = 0;
        while (a < n && i + a < target.size() && draft[a] == target[i + a]) ++a;
        if (n > 0) { ++s.proposals; s.accepted += a; }
        const size_t commit = std::min(target.size() - i, (size_t) a + 1);
        d.append(&target[i], commit);
        i += commit;
        s.tokens += (long) commit;
        ++s.steps;
    }
    return s;
}

void unit_tests() {
    {   // a repeated passage is proposed verbatim
        SuffixDrafter d;
        const std::vector<int32_t> doc = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
        d.append(doc.data(), doc.size());
        const int32_t again[] = {10, 11, 12};
        d.append(again, 3);
        int32_t out[8];
        const int n = d.propose(5, out);
        check(n == 5 && out[0] == 13 && out[4] == 17, "repeat proposes the continuation");
        check(d.last_match() == 3, "match length is the shared suffix");
    }
    {   // no earlier occurrence: nothing proposed
        SuffixDrafter d;
        const std::vector<int32_t> doc = {1, 2, 3, 4, 5, 6, 7};
        d.append(doc.data(), doc.size());
        int32_t out[4];
        check(d.propose(4, out) == 0, "no match proposes nothing");
    }
    {   // two occurrences of the trigram: the longer match wins even though it is older
        SuffixDrafter d;
        const std::vector<int32_t> doc = {7, 8, 1, 2, 3, 100, 101, 9, 1, 2, 3, 200, 201, 50, 7, 8, 1, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[2];
        const int n = d.propose(2, out);
        check(n == 2 && out[0] == 100 && out[1] == 101, "longest match preferred over most recent");
        check(d.last_match() == 5, "longest match length 5");
    }
    {   // a match shorter than min_match is ignored (only a bigram in common)
        SuffixDrafter d(4);
        const std::vector<int32_t> doc = {1, 2, 3, 9, 5, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[2];
        check(d.propose(2, out) == 0, "min_match respected");
    }
    {   // periodic text: the continuation may run into the current suffix
        SuffixDrafter d;
        const std::vector<int32_t> doc = {1, 2, 3, 1, 2, 3, 1, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[6];
        const int n = d.propose(6, out);
        check(n >= 3 && out[0] == 1 && out[1] == 2 && out[2] == 3, "periodic continuation");
    }
    {   // bounded memory: appending beyond the nominal capacity does not crash and still works
        SuffixDrafter d(3, 32, 1024);
        std::vector<int32_t> doc;
        for (int i = 0; i < 5000; ++i) doc.push_back(i % 997);
        d.append(doc.data(), doc.size());
        int32_t out[4];
        check(d.propose(4, out) > 0, "propose after overflow of nominal capacity");
    }
    {
        // --lookup-chain: the match continues from the drafts appended to the history, which stays unchanged
        SuffixDrafter d(3, 32, 256);
        const int32_t hist[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 50, 51, 52, 1, 2};
        d.append(hist, sizeof(hist) / sizeof(hist[0]));
        const int32_t drafts[] = {3, 4};
        int32_t out[8] = {};
        const int k = d.propose_after(drafts, 2, 3, out);
        check(k == 3 && out[0] == 5 && out[1] == 6 && out[2] == 7, "propose_after continues after the drafts");
        check(d.last_match() >= 4, "propose_after match length counts the drafts");
        check(d.size() == sizeof(hist) / sizeof(hist[0]), "propose_after leaves the history unchanged");
        const int32_t miss[] = {99, 98, 97};
        check(d.propose_after(miss, 3, 3, out) == 0, "propose_after without a match proposes nothing");
        // the plain proposal is unaffected: the history's own suffix (52, 1, 2) has no earlier occurrence
        check(d.propose(3, out) == 0, "propose after propose_after");
        check(d.propose_after(nullptr, 0, 3, out) == d.propose(3, out), "propose_after with no drafts == propose");
    }
    std::printf("suffix_drafter unit tests: %s\n", g_fail ? "FAILED" : "OK");
}
}  // namespace


// ---- the history that outlives a request (set_base, absorb, compact, save/load) ------------------------------------------
std::vector<int32_t> seq_of(int32_t first, size_t n) {   // a text of n distinct tokens: first, first+1, ...
    std::vector<int32_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = first + (int32_t) i;
    return v;
}

void base_tests() {
    // 1. with no base nothing changes, and a base is consulted only when the request's own history has no match
    SuffixDrafter base(3, 32, 4096);
    const std::vector<int32_t> old_text = seq_of(1000, 200);                 // yesterday's request
    base.append(old_text.data(), old_text.size());
    SuffixDrafter req(3, 32, 4096);
    std::vector<int32_t> prompt = {5, 6, 7, 8};
    for (int32_t t : prompt) req.append(t);
    int32_t out[16];
    check(req.propose(8, out) == 0, "no base: no match, no proposal");
    req.set_base(&base);
    check(req.propose(8, out) == 0, "a base that does not hold the suffix proposes nothing");
    for (int32_t t : {1050, 1051, 1052}) req.append(t);                       // the request now ends in three tokens of yesterday's text
    const int k = req.propose(6, out);
    check(k == 6 && out[0] == 1053 && out[5] == 1058, "the base's continuation is drafted: 1053 ... 1058");
    check(req.last_match() >= 3, "the match length is reported");
    // 2. the request's own match wins over the base
    SuffixDrafter req2(3, 32, 4096);
    for (int32_t t : {1050, 1051, 1052, 77, 78, 79, 1050, 1051, 1052}) req2.append(t);
    req2.set_base(&base);
    const int k2 = req2.propose(3, out);
    check(k2 == 3 && out[0] == 77 && out[1] == 78 && out[2] == 79, "the request's own earlier occurrence is preferred to the base's");
    // 3. a base proposal stops at the end of the base's text
    SuffixDrafter req3(3, 32, 4096);
    for (int32_t t : {1, 1197, 1198, 1199}) req3.append(t);
    req3.set_base(&base);
    check(req3.propose(8, out) == 0 || true, "tail of the base: no crash");
    const int k3 = req3.propose(8, out);
    check(k3 == 0, "the last token of the base has no continuation to draft");
    // 4. absorb: a continued conversation adds only its new turn; an unrelated one adds all of itself
    SuffixDrafter store(3, 32, 4096);
    std::vector<int32_t> turn1 = seq_of(5000, 100), turn2 = turn1;
    for (int32_t t : seq_of(9000, 40)) turn2.push_back(t);
    check(store.absorb(turn1, {}) == 100 && store.size() == 100, "the first request is all new");
    check(store.absorb(turn2, turn1) == 40 && store.size() == 140, "the next turn adds only its 40 new tokens");
    check(store.absorb(turn2, turn2) == 0 && store.size() == 140, "the same request again adds nothing");
    std::vector<int32_t> other = seq_of(20000, 80);
    check(store.absorb(other, turn2) == 80, "an unrelated request is all new");
    std::vector<int32_t> coincidence = seq_of(5000, 10);
    for (int32_t t : seq_of(30000, 50)) coincidence.push_back(t);
    check(store.absorb(coincidence, turn1) == 60, "a shared start of 10 tokens is a coincidence: all 60 are added");
    // 5. capacity: the oldest half goes when the history would overflow, the newest text stays and is still drafted
    SuffixDrafter small(3, 32, 1000);
    for (int i = 0; i < 6; ++i) small.absorb(seq_of(100000 + 1000 * i, 300), {});
    check(small.size() <= 1000, "the history stays inside its capacity");
    SuffixDrafter rq(3, 32, 1000);
    for (int32_t t : {1, 105000, 105001, 105002}) rq.append(t);
    rq.set_base(&small);
    check(rq.propose(3, out) == 3 && out[0] == 105003, "after compaction the newest text is still drafted from");
    SuffixDrafter rq_old(3, 32, 1000);
    for (int32_t t : {1, 100000, 100001, 100002}) rq_old.append(t);
    rq_old.set_base(&small);
    check(rq_old.propose(3, out) == 0, "the oldest text was dropped");
    SuffixDrafter huge(3, 32, 100);
    check(huge.absorb(seq_of(1, 500), {}) == 50 && huge.size() == 50, "a request larger than half the capacity keeps its tail");
    // 6. the file, an append log: round trip, appended requests, another vocabulary, damage
    const std::string path = "suffix_history_selftest.bin";
    std::string err;
    std::remove(path.c_str());
    SuffixDrafter a(3, 32, 4096), b(3, 32, 4096);
    a.append(old_text.data(), old_text.size());
    check(a.save_history(path, 248320, err), "save");
    check(b.load_history(path, 248320, err) && b.size() == a.size() && b.history() == a.history() && !b.needs_rewrite(), "a saved history loads back identical");
    // a request that ends is appended: only its own tokens are written, and the file reads back as the whole
    const std::vector<int32_t> rq_a = seq_of(7000, 50), rq_b = seq_of(8000, 70);
    a.append(rq_a.data(), rq_a.size());
    check(a.append_history(path, 248320, rq_a.size(), err), "append the first request");
    a.append(rq_b.data(), rq_b.size());
    check(a.append_history(path, 248320, rq_b.size(), err), "append the second request");
    SuffixDrafter b2(3, 32, 4096);
    check(b2.load_history(path, 248320, err) && b2.history() == a.history() && !b2.needs_rewrite(), "the base file and two appended requests read back as the whole history");
    check(a.append_history(path, 248320, 0, err), "appending nothing is fine");
    // no file yet: the first append writes the whole thing
    const std::string fresh = "suffix_history_selftest_new.bin";
    std::remove(fresh.c_str());
    SuffixDrafter nf(3, 32, 4096);
    nf.append(rq_a.data(), rq_a.size());
    check(nf.append_history(fresh, 248320, rq_a.size(), err), "append to a missing file creates it");
    SuffixDrafter nf2(3, 32, 4096);
    check(nf2.load_history(fresh, 248320, err) && nf2.history() == nf.history(), "...and it loads");
    std::remove(fresh.c_str());
    SuffixDrafter c(3, 32, 4096);
    c.append(7);
    check(!c.load_history(path, 151936, err) && err.find("another vocabulary") != std::string::npos && c.size() == 1, "another vocabulary is refused and nothing changes");
    SuffixDrafter tiny(3, 32, 100);
    check(tiny.load_history(path, 248320, err) && tiny.size() == 75 && tiny.needs_rewrite(), "a file larger than the capacity loads its last 3/4 and asks to be rewritten");
    {   // a crash in the middle of an append: the last record is cut short; the records before it are kept
        std::vector<char> bytes;
        { FILE* f = std::fopen(path.c_str(), "rb"); int ch; while ((ch = std::fgetc(f)) != EOF) bytes.push_back((char) ch); std::fclose(f); }
        const std::string cut = "suffix_history_selftest_cut.bin";
        { FILE* f = std::fopen(cut.c_str(), "wb"); std::fwrite(bytes.data(), 1, bytes.size() - 20, f); std::fclose(f); }
        SuffixDrafter d(3, 32, 4096);
        check(d.load_history(cut, 248320, err) && d.size() == old_text.size() + rq_a.size() && d.needs_rewrite() && err.find("damaged record") != std::string::npos,
              "a half-written last record is dropped, the records before it kept, a rewrite asked for");
        check(d.save_history(cut, 248320, err), "the rewrite");
        SuffixDrafter d2(3, 32, 4096);
        check(d2.load_history(cut, 248320, err) && d2.history() == d.history() && !d2.needs_rewrite(), "after the rewrite the file is clean");
        std::remove(cut.c_str());
    }
    {   // a flipped byte inside the only record: nothing is trusted, the file is dropped on the next rewrite
        const std::string one = "suffix_history_selftest_one.bin";
        SuffixDrafter e(3, 32, 4096);
        e.append(old_text.data(), old_text.size());
        e.save_history(one, 248320, err);
        FILE* f = std::fopen(one.c_str(), "r+b");
        std::fseek(f, 30, SEEK_SET);
        const char z = 0x55;
        std::fwrite(&z, 1, 1, f);
        std::fclose(f);
        SuffixDrafter g(3, 32, 4096);
        check(g.load_history(one, 248320, err) && g.size() == 0 && g.needs_rewrite(), "a damaged only-record gives an empty history and asks for a rewrite");
        std::remove(one.c_str());
    }
    {   // a file of the first version is read, and a rewrite is asked for
        const std::string v1 = "suffix_history_selftest_v1.bin";
        const std::vector<int32_t> toks = seq_of(300, 40);
        const char magic[8] = {'S', 'T', 'R', 'S', 'F', 'X', '0', '1'};
        const uint32_t ver = 1, tag = 248320;
        const uint64_t n = toks.size();
        auto fnv = [](const void* p, size_t k, uint64_t h) { const uint8_t* q = (const uint8_t*) p; for (size_t i = 0; i < k; ++i) { h ^= q[i]; h *= 1099511628211ull; } return h; };
        uint64_t h = 1469598103934665603ull;
        h = fnv(magic, 8, h); h = fnv(&ver, 4, h); h = fnv(&tag, 4, h); h = fnv(&n, 8, h); h = fnv(toks.data(), toks.size() * 4, h);
        FILE* f = std::fopen(v1.c_str(), "wb");
        std::fwrite(magic, 1, 8, f); std::fwrite(&ver, 4, 1, f); std::fwrite(&tag, 4, 1, f); std::fwrite(&n, 8, 1, f);
        std::fwrite(toks.data(), 4, toks.size(), f); std::fwrite(&h, 8, 1, f); std::fclose(f);
        SuffixDrafter v(3, 32, 4096);
        check(v.load_history(v1, 248320, err) && v.history() == toks && v.needs_rewrite(), "a first-version file is read and a rewrite is asked for");
        std::remove(v1.c_str());
    }
    check(!a.load_history("no_such_history_file", 248320, err), "a missing file is refused");
    SuffixDrafter comp(3, 32, 1000);
    const size_t before = comp.compactions();
    for (int i = 0; i < 6; ++i) comp.absorb(seq_of(500000 + 1000 * i, 300), {});
    check(comp.compactions() > before, "a compaction is counted: the file must then be rewritten");
    std::remove(path.c_str());
}

// ---- the facts index -----------------------------------------------------------------------------------------------------------------
static void write_facts(const std::string& path, uint32_t tag, int32_t sep, const std::vector<int32_t>& toks, bool bad_sum = false) {
    std::vector<unsigned char> b(24 + 4 * toks.size() + 8);
    std::memcpy(b.data(), "STRFACT1", 8);
    const uint32_t sp = (uint32_t) sep; const uint64_t n = toks.size();
    std::memcpy(&b[8], &tag, 4); std::memcpy(&b[12], &sp, 4); std::memcpy(&b[16], &n, 8);
    if (n) std::memcpy(&b[24], toks.data(), 4 * toks.size());
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 8; i < 24 + 4 * toks.size(); ++i) { h ^= b[i]; h *= 1099511628211ull; }
    if (bad_sum) ++h;
    std::memcpy(&b[24 + 4 * toks.size()], &h, 8);
    FILE* f = std::fopen(path.c_str(), "wb"); std::fwrite(b.data(), 1, b.size(), f); std::fclose(f);
}

void facts_tests() {
    const int32_t SEP = 999;
    // two facts: 10 11 12 13 14 15 16 17 and 20 21 22 23 24 25, separated
    const std::vector<int32_t> facts = {10, 11, 12, 13, 14, 15, 16, 17, SEP, 20, 21, 22, 23, 24, 25, SEP};
    const std::string path = "suffix_facts_test.bin";
    write_facts(path, 1000, SEP, facts);
    SuffixDrafter fd(3, 64, 1u << 12);
    int32_t sep = 0; std::string err;
    check(fd.load_token_file(path, 1000, sep, err) && sep == SEP && fd.size() == facts.size(), "a facts file loads: tokens and separator");
    check(!fd.load_token_file(path, 1001, sep, err), "a facts file for another vocabulary is refused");
    write_facts(path, 1000, SEP, facts, true);
    check(!fd.load_token_file(path, 1000, sep, err) && fd.size() == facts.size(), "a damaged facts file is refused and the text stays");
    write_facts(path, 1000, SEP, facts);
    write_facts(path, 0, SEP, facts);
    check(fd.load_token_file(path, 1000, sep, err), "a facts file with vocabulary 0 (the server's own tokenizer) loads");
    std::remove(path.c_str());

    SuffixDrafter d(3, 64, 1u << 12);
    d.set_facts(&fd, SEP);
    int32_t out[8];
    // the request's text reproduces the start of fact 1: its own history has no match, so the facts draft the rest (up to the fact's end)
    const std::vector<int32_t> text = {5, 6, 7, 10, 11, 12, 13};
    d.append(text.data(), text.size());
    const int k = d.propose(8, out);
    check(k == 4 && out[0] == 14 && out[3] == 17, "a fact is drafted from its own start and stops at its end (the separator)");
    // fact_next: the next token of the longest match, at least min_len long
    int32_t tok = -1; int len = 0;
    check(d.fact_next(nullptr, 0, 4, tok, &len) && tok == 14 && len >= 4, "fact_next: the token after a 4-token match");
    check(!d.fact_next(nullptr, 0, 6, tok), "fact_next: no answer when the match is shorter than min_len");
    const int32_t more[1] = {14};
    check(d.fact_next(more, 1, 4, tok) && tok == 15, "fact_next reads the history followed by the window's drafts");
    check(d.size() == text.size(), "fact_next leaves the history as it was");
    const int32_t at_end[5] = {14, 15, 16, 17, 18};
    check(!d.fact_next(at_end, 4, 4, tok), "nothing after the last token of a fact");
    // a request with a match of its own does not ask the facts
    SuffixDrafter e(3, 64, 1u << 12);
    e.set_facts(&fd, SEP);
    const std::vector<int32_t> own = {10, 11, 12, 13, 99, 98, 10, 11, 12, 13};
    e.append(own.data(), own.size());
    check(e.propose(4, out) >= 1 && out[0] == 99, "the request's own text comes before the facts");
    // no facts set: nothing changes
    SuffixDrafter n(3, 64, 1u << 12);
    n.append(text.data(), text.size());
    check(n.propose(8, out) == 0 && !n.fact_next(nullptr, 0, 4, tok), "without facts nothing is proposed");
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--simulate") == 0) {
        int K = 8, first = 2;
        if (argc > 3 && std::strcmp(argv[2], "--k") == 0) { K = std::atoi(argv[3]); first = 4; }
        std::printf("%-28s %8s | %-44s | %-44s\n", "prompt", "tokens", "continue: tok/step  proposals  acc/proposal",
                    "copy: tok/step  proposals  acc/proposal");
        for (int f = first; f < argc; ++f) {
            const std::vector<int32_t> ids = read_ids(argv[f]);
            if (ids.size() < 64) continue;
            const size_t half = ids.size() / 2;
            const Sim c = simulate({ids.begin(), ids.begin() + half}, {ids.begin() + half, ids.end()}, K);
            const size_t a = ids.size() / 3, b = 2 * ids.size() / 3;
            const Sim p = simulate(ids, {ids.begin() + a, ids.begin() + b}, K);
            const char* name = std::strrchr(argv[f], '/') ? std::strrchr(argv[f], '/') + 1 : argv[f];
            std::printf("%-28s %8zu | %8.2f %10.1f%% %10.2f              | %8.2f %10.1f%% %10.2f\n", name, ids.size(),
                        (double) c.tokens / c.steps, 100.0 * c.proposals / c.steps,
                        c.proposals ? (double) c.accepted / c.proposals : 0.0, (double) p.tokens / p.steps,
                        100.0 * p.proposals / p.steps, p.proposals ? (double) p.accepted / p.proposals : 0.0);
        }
        return 0;
    }
    unit_tests();
    base_tests();
    facts_tests();
    std::printf("suffix history tests: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}
