// #477: --expert-profile-save's profile - rank_learned_profile's order (resident first, then the counted routing, then
// the profile the engine started from) and write_expert_profile's file, byte for byte tools/make_profile.py's format,
// read back by read_expert_profile.  CPU only: no device is touched.
#include "strata/core/expert_cache.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++fails;
    }
}
}  // namespace

int main() {
    using Pair = std::pair<int32_t, int32_t>;
    const int64_t L = 3, E = 4;   // 12 pairs, index = layer * 4 + expert
    std::vector<uint8_t> resident(12, 0);
    resident[5] = 1;              // (1, 1)
    resident[2] = 1;              // (0, 2)
    std::vector<double> heat(12, 0.0);
    heat[2] = 1.0;
    heat[5] = 7.0;
    heat[11] = 9.0;               // (2, 3): the hottest, but not resident
    heat[0] = 3.0;
    const std::vector<Pair> prior = {{2, 0}, {1, 3}, {0, 1}};   // a profile that ranks three pairs
    const std::vector<Pair> r = strata::core::rank_learned_profile(L, E, resident, heat, prior);
    check(r.size() == 12, "every pair is ranked");
    const std::vector<Pair> head = {{1, 1}, {0, 2}, {2, 3}, {0, 0}, {2, 0}, {1, 3}, {0, 1}, {0, 3}};
    for (size_t i = 0; i < head.size() && i < r.size(); ++i)
        check(r[i] == head[i], "resident by heat, then the rest by heat, then the prior, then the index");
    // no counts at all: the resident ones, then the prior's order
    const std::vector<Pair> r0 = strata::core::rank_learned_profile(L, E, resident, {}, prior);
    check(r0.size() == 12 && r0[0] == Pair(0, 2) && r0[1] == Pair(1, 1) && r0[2] == Pair(2, 0) &&
          r0[3] == Pair(1, 3) && r0[4] == Pair(0, 1) && r0[5] == Pair(0, 0), "without heat: resident, then prior");

    {   // STRATA_PROFILE_HALFLIFE: scores fade by tokens, rank first by the card's score then by the slow one
        std::vector<float> s;
        std::vector<double> a(12, 0.0), b(12, 0.0);
        a[1] = 100.0;
        b[5] = 10.0;
        strata::core::fade_profile_scores(s, a, 1000.0, 1000.0);
        check(s.size() == 12 && s[1] == 100.0f, "the first counts start the scores");
        strata::core::fade_profile_scores(s, b, 10.0, 1000.0);
        check(s[1] > 99.0f && s[5] == 10.0f, "a short run hardly fades the history");
        strata::core::fade_profile_scores(s, b, 4000.0, 1000.0);
        check(s[1] < 7.0f && s[5] > s[1], "sustained new work replaces it");
        std::vector<float> slow(12, 0.0f), card(12, 0.0f);
        slow[1] = 9.0f; slow[2] = 8.0f; card[7] = 5.0f;
        const auto f = strata::core::rank_faded_profile(L, E, slow, card, 1, {{2, 3}});
        check(f.size() == 12 && f[0] == Pair(7 / E, 7 % E) && f[1] == Pair(1 / E, 1 % E) && f[2] == Pair(2 / E, 2 % E) &&
              f[3] == Pair(2, 3), "the card's score fills the head, then the slow score, then the prior");
        const auto sd = strata::core::seed_profile_scores(L, E, {{2, 3}, {0, 1}, {1, 0}}, 60.0);
        check(sd.size() == 12 && sd[11] == 30.0f && sd[1] == 20.0f && sd[4] == 10.0f && sd[0] == 0.0f,
              "an existing order seeds the scores, falling by rank");
        const std::string sp = (std::filesystem::temp_directory_path() / "strata_profile_scores_test.bin").string();
        std::vector<float> r1, r2;
        check(strata::core::write_profile_scores(sp, L, E, slow, card), "scores written");
        check(strata::core::read_profile_scores(sp, L, E, r1, r2) && r1 == slow && r2 == card, "scores read back");
        check(!strata::core::read_profile_scores(sp, L, E + 1, r1, r2), "another shape is refused");
        std::filesystem::resize_file(sp, std::filesystem::file_size(sp) - 3);
        check(!strata::core::read_profile_scores(sp, L, E, r1, r2), "a cut file is refused");
        std::filesystem::remove(sp);
    }

    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "strata_profile_save_test";
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "learned.bin").string();
    std::string err;
    check(strata::core::write_expert_profile(path, L, E, r, err), "written");
    check(!std::filesystem::exists(path + ".tmp"), "no temporary file left");
    // the bytes make_profile.write_profile would write for the same ranking
    std::vector<uint8_t> want(4);
    std::memcpy(want.data(), "STRP", 4);
    auto u32 = [&](uint32_t v) { for (int b = 0; b < 4; ++b) want.push_back((uint8_t) (v >> (8 * b))); };
    auto u16 = [&](uint32_t v) { want.push_back((uint8_t) v); want.push_back((uint8_t) (v >> 8)); };
    for (uint32_t v : {1u, 3u, 4u, 12u, 12u}) u32(v);
    for (const Pair& p : r) { u16((uint32_t) p.first); u16((uint32_t) p.second); }
    std::vector<int32_t> table(12, -1);
    for (size_t i = 0; i < r.size(); ++i) table[(size_t) (r[i].first * E + r[i].second)] = (int32_t) i;
    for (int32_t v : table) u32((uint32_t) v);
    std::vector<uint8_t> got(want.size() + 1);
    if (std::FILE* f = std::fopen(path.c_str(), "rb")) {
        got.resize(std::fread(got.data(), 1, got.size(), f));
        std::fclose(f);
    }
    check(got == want, "the file is make_profile.py's format, byte for byte");
    std::vector<Pair> back;
    int64_t slots = 0;
    check(strata::core::read_expert_profile(path, L, E, back, slots, err) && back == r && slots == 12,
          "read back by the loader");
    // a second save replaces the first (the rename over an existing file)
    check(strata::core::write_expert_profile(path, L, E, r0, err), "written again");
    check(strata::core::read_expert_profile(path, L, E, back, slots, err) && back == r0, "replaced");
    check(!strata::core::write_expert_profile(path, L, E, {{3, 0}}, err), "a pair out of range is refused");
    check(strata::core::read_expert_profile(path, L, E, back, slots, err) && back == r0,
          "a refused save keeps the file");
    std::filesystem::remove_all(dir);
    if (fails == 0) std::puts("expert_profile_save_test: OK");
    return fails == 0 ? 0 : 1;
}
