// Strata. tests/dsv41/kvgrow_move_test.cpp - the --kv-grow step 2 choosing (src/dsv41/ds4_kvgrow_move.hpp), CPU only.
// Exit 0 when every check holds.
#include "../../src/dsv41/ds4_kvgrow_move.hpp"

#include <cstdio>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

bool same_evicts(const std::vector<strata::ds4::kvgrow::Evict>& got, std::vector<std::pair<int64_t, int>> want) {
    if (got.size() != want.size()) return false;
    for (size_t i = 0; i < got.size(); ++i)
        if (got[i].expert != want[i].first || got[i].slot != want[i].second) return false;
    return true;
}

}  // namespace

int main() {
    using namespace strata::ds4::kvgrow;

    // the chunks a byte count needs, and the slots of an array below a cut
    check(chunks_for(0, 2097152) == 0, "no bytes, no chunks");
    check(chunks_for(1, 2097152) == 1 && chunks_for(2097152, 2097152) == 1 && chunks_for(2097153, 2097152) == 2,
          "chunks round up");
    check(chunks_for(10, 0) == 0, "no granularity, no chunks");
    check(slots_below(1000, 2000, 100, 10) == 0, "a cut before the array keeps none");
    check(slots_below(2000, 2000, 100, 10) == 0, "a cut at the array's start keeps none");
    check(slots_below(2250, 2000, 100, 10) == 2, "a cut inside slot 2 keeps slots 0 and 1");
    check(slots_below(2300, 2000, 100, 10) == 3, "a cut on a slot boundary keeps the slots below it");
    check(slots_below(999999, 2000, 100, 10) == 10, "a cut past the array keeps all its slots");
    check(slots_below(5000, 0, 0, 10) == 0, "an unknown slot size keeps none");

    // a layer of 4 slots, slots 2 and 3 are removed (cap 2)
    {
        // no spare: the two removed experts move into the two free kept slots
        const std::vector<int64_t> occ{-1, -1, 7, 9};
        const std::vector<float> heat{0, 0, 5, 1};
        const CutPlan p = plan_cut(4, 2, occ, heat, false);
        check(p.cap == 2 && p.spare == -1, "no spare: cap 2 and no spare");
        check(p.evict.empty(), "free kept slots take both removed experts: nothing evicted");
        check(p.moves.size() == 2 && p.moves[0].expert == 7 && p.moves[0].from == 2 && p.moves[0].to == 0 &&
                  p.moves[1].expert == 9 && p.moves[1].from == 3 && p.moves[1].to == 1,
              "the hotter removed expert takes the first free kept slot");
    }
    {
        // a spare: slot 0 is the spare, so only slot 1 is free for a move
        const std::vector<int64_t> occ{-1, -1, 7, 9};
        const std::vector<float> heat{0, 0, 5, 1};
        const CutPlan p = plan_cut(4, 2, occ, heat, true);
        check(p.spare == 0, "spare: the first free kept slot");
        check(p.moves.size() == 1 && p.moves[0].expert == 7 && p.moves[0].to == 1, "spare: the hotter one moves into slot 1");
        check(same_evicts(p.evict, {{9, 3}}), "spare: the colder removed one goes to the CPU lane");
    }
    {
        // no free kept slot: the coldest kept occupant (expert 1, heat 1) gives way to the hotter removed one (heat 6);
        // the other removed one (heat 5) is colder than the kept occupant of slot 1 (heat 10), so it is evicted
        const std::vector<int64_t> occ{1, 2, 5, 6};
        const std::vector<float> heat{1, 10, 5, 6};
        const CutPlan p = plan_cut(4, 2, occ, heat, false);
        check(p.moves.size() == 1 && p.moves[0].expert == 6 && p.moves[0].from == 3 && p.moves[0].to == 0,
              "a colder kept expert gives its slot to the hotter removed one");
        check(same_evicts(p.evict, {{1, 0}, {5, 2}}), "the displaced kept expert and the unplaced removed one leave the card");
    }
    {
        // spare with nothing free: the coldest kept occupant leaves and its slot is the spare
        const std::vector<int64_t> occ{1, 2, 5, 6};
        const std::vector<float> heat{1, 10, 5, 6};
        const CutPlan p = plan_cut(4, 2, occ, heat, true);
        check(p.spare == 0, "spare with nothing free: the coldest kept slot becomes the spare");
        check(p.moves.empty(), "spare with nothing free: no kept slot is left for a move");
        check(same_evicts(p.evict, {{1, 0}, {6, 3}, {5, 2}}),
              "spare with nothing free: the displaced expert and the two removed ones leave (hottest removed first)");
    }
    {
        // cap 1: no spare (the cache needs 2 slots). The hottest removed expert (5, heat 9) takes the colder kept slot (expert 4,
        // heat 1), which leaves; the last removed one (6, heat 3) has no kept slot left and leaves
        const std::vector<int64_t> occ{4, 5, 6};
        const std::vector<float> heat{1, 9, 3};
        const CutPlan p = plan_cut(3, 1, occ, heat, true);
        check(p.spare == -1, "cap 1: no spare");
        check(p.moves.size() == 1 && p.moves[0].expert == 5 && p.moves[0].from == 1 && p.moves[0].to == 0,
              "cap 1: the hotter removed expert takes the colder kept slot");
        check(same_evicts(p.evict, {{4, 0}, {6, 2}}), "cap 1: the displaced kept expert and the other removed one leave");
    }
    {
        // cap 0: everything leaves; no spare, no moves
        const std::vector<int64_t> occ{3, -1, 8};
        const std::vector<float> heat{2, 0, 4};
        const CutPlan p = plan_cut(3, 0, occ, heat, true);
        check(p.cap == 0 && p.spare == -1 && p.moves.empty(), "cap 0: nothing is kept");
        check(p.evict.size() == 2, "cap 0: both occupied slots are evicted");
    }

    // the expansion: kept slots grow back; the spare is kept when it is still empty
    {
        const std::vector<int64_t> occ{3, -1, -1, -1};
        const ExpandPlan p = plan_expand(4, occ, 1, true, {8, 9, 10});
        check(p.spare == 1, "expand: the old spare stays the spare when it is empty");
        check(p.fills.size() == 2 && p.fills[0].expert == 8 && p.fills[0].to == 2 && p.fills[1].expert == 9 &&
                  p.fills[1].to == 3,
              "expand: the hottest candidates fill the other empty slots");
    }
    {
        const std::vector<int64_t> occ{3, 4, -1, -1};
        const ExpandPlan p = plan_expand(4, occ, 1, true, {8});
        check(p.spare == 2, "expand: the spare is the lowest empty slot when the old one is taken");
        check(p.fills.size() == 1 && p.fills[0].expert == 8 && p.fills[0].to == 3,
              "expand: the one empty slot left after the spare takes the hottest candidate");
    }
    {
        const std::vector<int64_t> occ{-1, -1, -1};
        const ExpandPlan p = plan_expand(3, occ, -1, false, {5, 6});
        check(p.spare == -1, "expand without a spare");
        check(p.fills.size() == 2 && p.fills[0].to == 0 && p.fills[1].to == 1, "expand without a spare fills every empty slot");
    }
    {
        const std::vector<int64_t> occ{-1};
        const ExpandPlan p = plan_expand(1, occ, -1, true, {5});
        check(p.spare == -1 && p.fills.size() == 1, "expand to one slot: no spare, one fill");
    }

    if (failures == 0) std::printf("kvgrow_move_test: all checks hold\n");
    return failures == 0 ? 0 : 1;
}
