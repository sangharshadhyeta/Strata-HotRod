#include "strata/program/loan_learn.hpp"
#include <cstdio>
#include <cstdlib>
#include <sstream>
using strata::program::LoanLearn;
using strata::program::loan_score;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)
// runs reads of `tokens` until the class settles; returns how many it took
static int search(LoanLearn& L, long long tokens, const double* truth) {
    int n = 0;
    while (!L.classes[LoanLearn::size_class(tokens)].settled) { const int l = L.pick(tokens); L.note(tokens, l, truth[l]); CHECK(++n <= LoanLearn::kLevels); }
    return n;
}
int main() {
    const double middle[] = {0.5, 0.7, 0.9, 0.8, 0.6}, full[] = {0.9, 0.7, 0.6, 0.5, 0.4}, small[] = {0.4, 0.5, 0.6, 0.7, 0.9};
    LoanLearn L;
    CHECK(L.pick(60000) == 0); CHECK(!L.note(60000, 0, 0.0)); CHECK(L.pick(60000) == 0);   // no score: stays on the full loan
    CHECK(search(L, 60000, middle) == 4 && L.pick(60000) == 2);
    CHECK(!L.note(60000, 2, 9.0) && L.pick(60000) == 2);                                    // settled: stays
    CHECK(search(L, 130000, full) == 2 && L.pick(130000) == 0 && L.pick(60000) == 2);       // each size on its own
    CHECK(search(L, 9000, small) == 5 && L.pick(9000) == 4);
    std::stringstream f; f << "other key\t15 1 0 0 0 0 9\n"; L.save(f, "gpu a");
    LoanLearn M; M.load(f, "gpu a");
    CHECK(M.classes.size() == 3 && M.pick(60000) == 2 && M.pick(130000) == 0 && M.pick(9000) == 4);
    CHECK(loan_score(1000, 1.0, 100, 20.0, 3000.0) == 1.0);
    CHECK(loan_score(0, 1.0, 100, 20.0, 3000.0) == 0.0 && loan_score(10, 0.0, 10, 1.0, 1.0) == 0.0);
    std::printf("loan_learn_test: ok\n");
}
