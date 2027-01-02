// STRATA_BATCH_LOAN_PCT=auto: how much of the expert cache a long read borrows while a slot is writing, learned from the reads themselves.
// A level is the number of times the read's chunk is halved (0: the full loan, the behaviour without the switch).  A read is scored as the
// work done per millisecond in units of each job alone: (tokens / read_alone_tok_per_ms + rows * write_alone_ms_per_row) / wall_ms.
// 1.0 is what taking perfect turns would give; no weight between reading and writing is chosen by hand.
// The best level depends on how long the prompt is, so each size class (a doubling of the tokens) settles on its own: one step down at a
// time while the step scores better, then settled on the best for good.  The result is kept in a file, so it is not searched again.
#pragma once

#include <istream>
#include <map>
#include <ostream>
#include <sstream>
#include <string>

namespace strata::program {

struct LoanLearn {
    static constexpr int kLevels = 5;   // 4096 tokens down to 256, the smallest chunk
    struct Class {
        double value[kLevels] = {};     // the score measured at a level; 0: not measured
        bool settled = false;
        int best() const {
            int b = 0;
            for (int l = 1; l < kLevels; ++l)
                if (value[l] > value[b]) b = l;
            return b;
        }
    };
    std::map<int, Class> classes;

    static int size_class(long long tokens) {
        int c = 0;
        while (tokens > 1) { tokens >>= 1; ++c; }
        return c;
    }
    // The level of a long read of `tokens` beside a writer: the next unmeasured step while searching, then the settled best.
    int pick(long long tokens) {
        const Class& c = classes[size_class(tokens)];
        if (c.settled) return c.best();
        for (int l = 0; l < kLevels; ++l)
            if (c.value[l] <= 0.0) return l;
        return c.best();
    }
    // A read's score.  True when the class changed (the file is to be written).
    bool note(long long tokens, int level, double score) {
        Class& c = classes[size_class(tokens)];
        if (c.settled || level < 0 || level >= kLevels || !(score > 0.0)) return false;
        c.value[level] = score;
        if ((level > 0 && score <= c.value[level - 1]) || level == kLevels - 1) c.settled = true;
        return true;
    }
    // One line a class: <key> TAB <class> <settled> <score of each level>.  Lines of other keys are not ours.
    void load(std::istream& in, const std::string& key) {
        for (std::string line; std::getline(in, line);) {
            if (line.size() <= key.size() || line.compare(0, key.size(), key) != 0 || line[key.size()] != '\t') continue;
            std::istringstream s(line.substr(key.size() + 1));
            int size = 0, settled = 0;
            Class c;
            s >> size >> settled;
            for (double& v : c.value) s >> v;
            if (s.fail()) continue;
            c.settled = settled != 0;
            classes[size] = c;
        }
    }
    void save(std::ostream& out, const std::string& key) const {
        for (const auto& [size, c] : classes) {
            out << key << '\t' << size << ' ' << (c.settled ? 1 : 0);
            for (const double v : c.value) out << ' ' << v;
            out << '\n';
        }
    }
};

inline double loan_score(long long tokens, double read_alone_tok_per_ms, long long rows, double write_alone_ms_per_row, double wall_ms) {
    if (tokens <= 0 || rows <= 0 || !(read_alone_tok_per_ms > 0.0) || !(write_alone_ms_per_row > 0.0) || !(wall_ms > 0.0)) return 0.0;
    return ((double) tokens / read_alone_tok_per_ms + (double) rows * write_alone_ms_per_row) / wall_ms;
}

}  // namespace strata::program
