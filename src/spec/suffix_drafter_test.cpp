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
    // 6. the file: round trip, another vocabulary, damage
    const std::string path = "suffix_history_selftest.bin";
    std::string err;
    SuffixDrafter a(3, 32, 4096), b(3, 32, 4096);
    a.append(old_text.data(), old_text.size());
    check(a.save_history(path, 248320, err), "save");
    check(b.load_history(path, 248320, err) && b.size() == a.size() && b.history() == a.history(), "a saved history loads back identical");
    SuffixDrafter c(3, 32, 4096);
    c.append(7);
    check(!c.load_history(path, 151936, err) && err.find("another vocabulary") != std::string::npos && c.size() == 1, "another vocabulary is refused and nothing changes");
    SuffixDrafter tiny(3, 32, 100);
    check(tiny.load_history(path, 248320, err) && tiny.size() == 75, "a file larger than the capacity loads its last 3/4 of it");
    {
        FILE* f = std::fopen(path.c_str(), "r+b");
        std::fseek(f, 30, SEEK_SET);
        const char z = 0x55;
        std::fwrite(&z, 1, 1, f);
        std::fclose(f);
    }
    SuffixDrafter d(3, 32, 4096);
    check(!d.load_history(path, 248320, err) && err.find("checksum") != std::string::npos, "a damaged file is refused");
    check(!d.load_history("no_such_history_file", 248320, err), "a missing file is refused");
    std::remove(path.c_str());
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
    std::printf("suffix history tests: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}
