// CPU-only replay of the engine's own SuffixDrafter over saved chunks: per-conversation history (today) vs history kept across conversations.
#include "strata/spec/suffix_drafter.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <dirent.h>
#include <string>
#include <vector>
using strata::spec::SuffixDrafter;
static std::vector<int32_t> load(const std::string& p) {
    std::vector<int32_t> v; FILE* f = fopen(p.c_str(), "rb"); if (!f) return v;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET); v.resize(n / 4);
    if (fread(v.data(), 4, v.size(), f) != v.size()) v.clear(); fclose(f); return v; }
struct Res { long tokens = 0, rounds = 0, with_prop = 0, acc_sum = 0, acc_full = 0; };
static void walk(SuffixDrafter& d, const std::vector<int32_t>& t, size_t pos, int K, Res& r) {
    int32_t out[64];
    while (pos < t.size()) {
        const int np = d.propose(K, out);
        int acc = 0; while (acc < np && pos + acc < t.size() && out[acc] == t[pos + acc]) ++acc;
        const size_t gain = std::min<size_t>((size_t) acc + 1, t.size() - pos);   // accepted tokens + the model's own next token
        d.append(t.data() + pos, gain); pos += gain;
        r.tokens += (long) gain; r.rounds++; if (np > 0) { r.with_prop++; r.acc_sum += acc; if (acc == np) r.acc_full++; }
    }
}
int main(int argc, char** argv) {
    const std::string dir = argv[1], kind = argv[2]; const int K = atoi(argv[3]); const long cap = atol(argv[4]);
    std::vector<std::string> names; DIR* D = opendir(dir.c_str());
    for (dirent* e; D && (e = readdir(D));) { std::string n = e->d_name; if (n.rfind(kind + "_", 0) == 0) names.push_back(n); }
    std::sort(names.begin(), names.end());
    const size_t cut = names.size() * 7 / 10;
    SuffixDrafter A(3, 32, 1u << 20), B(3, 32, (size_t) cap);
    Res ra, rb; long long t_hist = 0;
    for (size_t c = 0; c < names.size(); ++c) {
        auto t = load(dir + "/" + names[c]); if (t.size() < 2000) continue;
        const size_t P = t.size() / 2;                          // first half = the prompt (known), second half = generated
        if (c < cut) { B.append(t.data(), t.size()); t_hist += (long long) t.size(); continue; }
        A.reset(); A.append(t.data(), P); walk(A, t, P, K, ra);
        B.append(t.data(), P); walk(B, t, P, K, rb);
    }
    auto show = [&](const char* n, const Res& r) {
        printf("%-34s tokens/round %.3f | rounds with a proposal %.1f%% | mean accepted when proposed %.2f | whole proposal right %.1f%%\n",
               n, (double) r.tokens / r.rounds, 100.0 * r.with_prop / r.rounds, (double) r.acc_sum / std::max(1L, r.with_prop),
               100.0 * r.acc_full / std::max(1L, r.with_prop)); };
    printf("%s K=%d: %zu chunks (%zu history, %zu scored), history before test %.1fM tokens\n", kind.c_str(), K, names.size(), cut, names.size() - cut, t_hist / 1e6);
    show("history per conversation (today)", ra); show("history kept across conversations", rb);
    printf("  gain: %+.1f%% tokens per round\n", 100.0 * ((double) rb.tokens / rb.rounds / ((double) ra.tokens / ra.rounds) - 1.0));
}
