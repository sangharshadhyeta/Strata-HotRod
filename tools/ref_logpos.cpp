// ref_logpos: per-position log-probabilities of token-id segments from a reference llama.cpp build (CPU).
//
// Writes the engine's STRATA_LOGPOS rows (src/core/verify.cpp Verifier::window_logprobs) so that
//   tools/quant_quality.py compare REF.tsv RUN.tsv
// reads this file as the reference. Row pos (0..n-2) holds the distribution after ids[0..pos] and the target
// ids[pos+1]; the last token has no target, so a segment of n ids gives n-1 rows.
//
// usage: ref_logpos --model GGUF --ids set.ids.json --out REF.tsv [--threads N] [--batch N] [--ctx N]
//                   [--extra-id 248046] [--topk 64] [--segments name,name] [--load-mode mmap|none|direct]
//
// Only the public API (include/llama.h) is used. Model weights are never mlock'd.

#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// ---------------------------------------------------------------- minimal JSON reader (no dependencies)

struct JVal {
    enum Kind { NUL, BOOL, NUM, STR, ARR, OBJ } kind = NUL;
    double num = 0.0;
    std::string str;
    std::vector<std::string> keys;   // OBJ: keys[i] names items[i]
    std::vector<JVal> items;         // ARR elements or OBJ values

    const JVal * get(const char * key) const {
        for (size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == key) {
                return &items[i];
            }
        }
        return nullptr;
    }
};

class JParser {
public:
    explicit JParser(const std::string & text) : s_(text) {}

    JVal parse() {
        JVal v = value();
        ws();
        if (i_ != s_.size()) {
            fail("trailing characters");
        }
        return v;
    }

private:
    const std::string & s_;
    size_t i_ = 0;

    [[noreturn]] void fail(const char * what) const {
        throw std::runtime_error(std::string("json: ") + what + " at byte " + std::to_string(i_));
    }

    void ws() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\n' || s_[i_] == '\r' || s_[i_] == '\t')) {
            ++i_;
        }
    }

    void expect(char c) {
        ws();
        if (i_ >= s_.size() || s_[i_] != c) {
            fail("unexpected character");
        }
        ++i_;
    }

    std::string str() {
        expect('"');
        std::string out;
        while (i_ < s_.size() && s_[i_] != '"') {
            char c = s_[i_++];
            if (c != '\\') {
                out += c;
                continue;
            }
            if (i_ >= s_.size()) {
                fail("bad escape");
            }
            char e = s_[i_++];
            switch (e) {
                case '"':  out += '"';  break;
                case '\\': out += '\\'; break;
                case '/':  out += '/';  break;
                case 'b':  out += '\b'; break;
                case 'f':  out += '\f'; break;
                case 'n':  out += '\n'; break;
                case 'r':  out += '\r'; break;
                case 't':  out += '\t'; break;
                case 'u': {
                    if (i_ + 4 > s_.size()) {
                        fail("bad \\u escape");
                    }
                    const unsigned long cp = std::strtoul(s_.substr(i_, 4).c_str(), nullptr, 16);
                    i_ += 4;
                    out += cp < 128 ? (char) cp : '?';
                    break;
                }
                default:
                    fail("bad escape");
            }
        }
        if (i_ >= s_.size()) {
            fail("unterminated string");
        }
        ++i_;
        return out;
    }

    JVal value() {
        ws();
        if (i_ >= s_.size()) {
            fail("unexpected end");
        }
        JVal v;
        const char c = s_[i_];
        if (c == '{') {
            ++i_;
            v.kind = JVal::OBJ;
            ws();
            if (i_ < s_.size() && s_[i_] == '}') {
                ++i_;
                return v;
            }
            for (;;) {
                std::string k = str();
                expect(':');
                v.keys.push_back(k);
                v.items.push_back(value());
                ws();
                if (i_ < s_.size() && s_[i_] == ',') {
                    ++i_;
                    continue;
                }
                expect('}');
                return v;
            }
        }
        if (c == '[') {
            ++i_;
            v.kind = JVal::ARR;
            ws();
            if (i_ < s_.size() && s_[i_] == ']') {
                ++i_;
                return v;
            }
            for (;;) {
                v.items.push_back(value());
                ws();
                if (i_ < s_.size() && s_[i_] == ',') {
                    ++i_;
                    continue;
                }
                expect(']');
                return v;
            }
        }
        if (c == '"') {
            v.kind = JVal::STR;
            v.str = str();
            return v;
        }
        if (s_.compare(i_, 4, "true") == 0) {
            i_ += 4;
            v.kind = JVal::BOOL;
            v.num = 1.0;
            return v;
        }
        if (s_.compare(i_, 5, "false") == 0) {
            i_ += 5;
            v.kind = JVal::BOOL;
            return v;
        }
        if (s_.compare(i_, 4, "null") == 0) {
            i_ += 4;
            return v;
        }
        const size_t b = i_;
        while (i_ < s_.size() && s_[i_] != '\0' && std::strchr("+-0123456789.eE", s_[i_]) != nullptr) {
            ++i_;
        }
        if (i_ == b) {
            fail("bad value");
        }
        v.kind = JVal::NUM;
        v.num = std::strtod(s_.substr(b, i_ - b).c_str(), nullptr);
        return v;
    }
};

// ---------------------------------------------------------------- the ids file

struct Segment {
    std::string name;
    std::vector<llama_token> ids;
};

static std::vector<Segment> read_ids(const std::string & path, int32_t n_vocab) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot read " + path);
    }
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();
    const JVal root = JParser(text).parse();
    const JVal * segs = root.get("segments");
    if (!segs || segs->kind != JVal::ARR) {
        throw std::runtime_error("ids file has no \"segments\" array");
    }
    std::vector<Segment> out;
    for (const JVal & sv : segs->items) {
        const JVal * name = sv.get("name");
        const JVal * ids = sv.get("ids");
        if (!name || name->kind != JVal::STR || !ids || ids->kind != JVal::ARR) {
            throw std::runtime_error("segment without \"name\" or \"ids\"");
        }
        Segment s;
        s.name = name->str;
        s.ids.reserve(ids->items.size());
        for (const JVal & t : ids->items) {
            const long long id = std::llround(t.num);
            if (t.kind != JVal::NUM || id < 0 || id >= n_vocab) {
                throw std::runtime_error("segment " + s.name + ": token id out of range");
            }
            s.ids.push_back((llama_token) id);
        }
        if (s.ids.size() < 2) {
            throw std::runtime_error("segment " + s.name + " has fewer than 2 tokens");
        }
        out.push_back(std::move(s));
    }
    return out;
}

// ---------------------------------------------------------------- one row (the engine's format)

// The same arithmetic as Verifier::window_logprobs: natural logs from a log-sum-exp over the full vocabulary.
// `without` is the target's log-probability with extra_id removed from the normalizer (NaN when target == extra_id).
static void write_row(FILE * out, const float * row, int32_t n_vocab, long long pos, llama_token tgt,
                      int32_t extra, int topk, std::vector<int32_t> & order) {
    int32_t top = 0;
    for (int32_t v = 1; v < n_vocab; ++v) {
        if (row[v] > row[top]) {
            top = v;
        }
    }
    const double maxv = row[top];
    if (!std::isfinite(maxv)) {
        throw std::runtime_error("non-finite logits at pos " + std::to_string(pos));
    }
    double sum = 0.0;
    double sum_without = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        const double e = std::exp((double) row[v] - maxv);
        sum += e;
        if (v != extra) {
            sum_without += e;
        }
    }
    const double lse   = maxv + std::log(sum);
    const double extra_lp = (double) row[extra] - lse;
    const double without  = tgt != extra && sum_without > 0.0
                                ? (double) row[tgt] - (maxv + std::log(sum_without)) : NAN;

    std::fprintf(out, "%lld\t%d\t%.9f\t%d\t%.9f\t%d\t%.9f\t%.9f", pos, (int) tgt, (double) row[tgt] - lse,
                 (int) top, maxv - lse, (int) (top == tgt), extra_lp, without);
    if (topk > 0) {
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + topk, order.end(),
                          [&](int32_t a, int32_t b) { return row[a] > row[b]; });
        for (int j = 0; j < topk; ++j) {
            std::fprintf(out, "\t%d:%.6f", (int) order[j], (double) row[order[j]] - lse);
        }
    }
    std::fprintf(out, "\n");
}

// ---------------------------------------------------------------- arguments

struct Args {
    std::string model;
    std::string ids;
    std::string out;
    std::string load_mode = "mmap";
    std::set<std::string> only;   // empty = all segments
    int threads = 4;
    int batch = 512;
    int ctx = 0;                  // 0 = longest segment
    int32_t extra_id = 248046;    // <|im_end|> in the Qwen tokenizer
    int topk = 64;
};

static void usage_exit() {
    std::fprintf(stderr,
                 "usage: ref_logpos --model GGUF --ids set.ids.json --out REF.tsv [--threads N] [--batch N]\n"
                 "                  [--ctx N] [--extra-id ID] [--topk K] [--segments a,b] [--load-mode mmap|none|direct]\n");
    std::exit(2);
}

static Args parse_args(int argc, char ** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                usage_exit();
            }
            return argv[++i];
        };
        if (k == "--model")          a.model = next();
        else if (k == "--ids")       a.ids = next();
        else if (k == "--out")       a.out = next();
        else if (k == "--threads")   a.threads = std::atoi(next().c_str());
        else if (k == "--batch")     a.batch = std::atoi(next().c_str());
        else if (k == "--ctx")       a.ctx = std::atoi(next().c_str());
        else if (k == "--extra-id")  a.extra_id = (int32_t) std::atoi(next().c_str());
        else if (k == "--topk")      a.topk = std::atoi(next().c_str());
        else if (k == "--load-mode") a.load_mode = next();
        else if (k == "--segments") {
            std::stringstream ss(next());
            std::string item;
            while (std::getline(ss, item, ',')) {
                if (!item.empty()) {
                    a.only.insert(item);
                }
            }
        } else {
            usage_exit();
        }
    }
    if (a.model.empty() || a.ids.empty() || a.out.empty() || a.threads < 1 || a.batch < 1 || a.topk < 0 ||
        a.topk > 256) {
        usage_exit();
    }
    return a;
}

static llama_load_mode load_mode_of(const std::string & s) {
    if (s == "mmap")   return LLAMA_LOAD_MODE_MMAP;
    if (s == "none")   return LLAMA_LOAD_MODE_NONE;
    if (s == "direct") return LLAMA_LOAD_MODE_DIRECT_IO;
    throw std::runtime_error("--load-mode must be mmap, none or direct (mlock variants are refused)");
}

// ---------------------------------------------------------------- main

int main(int argc, char ** argv) {
    try {
        const Args a = parse_args(argc, argv);
        const auto t0 = std::chrono::steady_clock::now();

        llama_backend_init();

        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;                       // CPU only
        mp.load_mode    = load_mode_of(a.load_mode);
        llama_model * model = llama_model_load_from_file(a.model.c_str(), mp);
        if (!model) {
            std::fprintf(stderr, "ref_logpos: cannot load %s\n", a.model.c_str());
            return 1;
        }
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);
        if (a.extra_id < 0 || a.extra_id >= n_vocab) {
            std::fprintf(stderr, "ref_logpos: --extra-id %d outside the vocabulary (%d)\n", a.extra_id, n_vocab);
            return 1;
        }

        std::vector<Segment> segs = read_ids(a.ids, n_vocab);
        std::vector<Segment> todo;
        size_t longest = 0;
        for (const Segment & s : segs) {
            if (a.only.empty() || a.only.count(s.name)) {
                todo.push_back(s);
                longest = std::max(longest, s.ids.size());
            }
        }
        if (todo.empty()) {
            std::fprintf(stderr, "ref_logpos: no segment selected\n");
            return 1;
        }
        const int n_ctx = a.ctx > 0 ? a.ctx : (int) longest;
        if ((size_t) n_ctx < longest) {
            std::fprintf(stderr, "ref_logpos: --ctx %d is shorter than the longest segment (%zu)\n", n_ctx, longest);
            return 1;
        }

        FILE * out = std::fopen(a.out.c_str(), "w");
        if (!out) {
            std::fprintf(stderr, "ref_logpos: cannot write %s\n", a.out.c_str());
            return 1;
        }

        std::vector<int32_t> order((size_t) n_vocab);
        std::vector<std::pair<std::string, std::pair<long long, long long>>> lines;   // name -> [first, end) lines
        long long line = 0;

        for (const Segment & s : todo) {
            const int n = (int) s.ids.size();

            llama_context_params cp = llama_context_default_params();
            cp.n_ctx         = (uint32_t) n_ctx;
            cp.n_batch       = (uint32_t) std::min(a.batch, n);
            cp.n_ubatch      = cp.n_batch;
            cp.n_seq_max     = 1;
            cp.n_threads       = a.threads;
            cp.n_threads_batch = a.threads;
            llama_context * ctx = llama_init_from_model(model, cp);   // fresh context and KV per segment
            if (!ctx) {
                std::fprintf(stderr, "ref_logpos: cannot create a context for %s\n", s.name.c_str());
                return 1;
            }
            llama_batch batch = llama_batch_init((int32_t) cp.n_batch, 0, 1);

            const long long first = line;
            for (int start = 0; start < n; start += (int) cp.n_batch) {
                const int m = std::min((int) cp.n_batch, n - start);
                for (int j = 0; j < m; ++j) {
                    batch.token[j]     = s.ids[start + j];
                    batch.pos[j]       = start + j;
                    batch.n_seq_id[j]  = 1;
                    batch.seq_id[j][0] = 0;
                    batch.logits[j]    = 1;   // logits for every position
                }
                batch.n_tokens = m;
                if (llama_decode(ctx, batch) != 0) {
                    std::fprintf(stderr, "ref_logpos: llama_decode failed in %s at %d\n", s.name.c_str(), start);
                    return 1;
                }
                for (int j = 0; j < m; ++j) {
                    const int pos = start + j;
                    if (pos >= n - 1) {
                        break;   // the last token has no target
                    }
                    const float * row = llama_get_logits_ith(ctx, j);
                    if (!row) {
                        std::fprintf(stderr, "ref_logpos: no logits at pos %d\n", pos);
                        return 1;
                    }
                    write_row(out, row, n_vocab, pos, s.ids[pos + 1], a.extra_id, a.topk, order);
                    ++line;
                }
            }
            llama_batch_free(batch);
            llama_free(ctx);
            lines.push_back({s.name, {first, line}});

            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "ref_logpos: %s: %d tokens, %lld rows (%.0f s elapsed)\n", s.name.c_str(), n,
                         line - first, secs);
        }
        std::fclose(out);

        // sidecar: the line range of each segment, as quant_quality.py read_run expects
        const std::string side = a.out + ".seg.json";
        FILE * sf = std::fopen(side.c_str(), "w");
        if (!sf) {
            std::fprintf(stderr, "ref_logpos: cannot write %s\n", side.c_str());
            return 1;
        }
        std::fprintf(sf, "{\n \"segments\": [\n");
        for (size_t i = 0; i < lines.size(); ++i) {
            std::fprintf(sf, "  {\"name\": \"%s\", \"first_line\": %lld, \"end_line\": %lld}%s\n",
                         lines[i].first.c_str(), lines[i].second.first, lines[i].second.second,
                         i + 1 < lines.size() ? "," : "");
        }
        std::fprintf(sf, " ],\n \"tool\": \"ref_logpos\",\n \"threads\": %d,\n \"batch\": %d,\n \"ctx\": %d,\n"
                         " \"extra_id\": %d,\n \"topk\": %d,\n \"load_mode\": \"%s\",\n"
                         " \"target\": \"row pos p (0..n-2) holds ids[p+1]\"\n}\n",
                     a.threads, a.batch, n_ctx, (int) a.extra_id, a.topk, a.load_mode.c_str());
        std::fclose(sf);

        llama_model_free(model);
        llama_backend_free();
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "ref_logpos: %s\n", e.what());
        return 1;
    }
}
