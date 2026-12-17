#!/usr/bin/env python3
"""Loop reader for QDH thinking texts (offline, stdlib only).  Is the model repeating itself while it thinks?

Usage:  python3 -I read_loops.py DIR [DIR ...]      (every res_*.json: the reasoning_content of each row)
        python3 -I read_loops.py --text FILE           (one plain text file, for tests)

"Tokens" here are whitespace words: no tokenizer is loaded, so every count below is a word count.
Per reasoning text:
  (a) cov2000: the share of the LAST 2000 words that is repeated text: words of a line (20+ characters) that already
      occurred earlier in the reasoning, or words inside a 12-word sequence that already occurred earlier.
      cov12 is the 12-word part alone, covlines the line part alone.
  (b) longest repeated block: the longest run of words that occurs at least twice (a 24-word seed, extended while the
      words stay equal).  Its smallest period p (in words) is found and "repeats" = block length / p, so one 17-word
      sentence repeated over 4000 words reads as a 17-word period repeated about 240 times.
  (c) progress: distinct numbers in the first and the last third of the thinking; new_num = the share of the last
      third's distinct numbers that never occurred in the first two thirds; new_line = the share of the last third's
      long lines (counted per line) whose text occurs for the FIRST time anywhere in the reasoning.  A repeated line is
      not new the second time it appears.
  (d) verdict, from the explicit thresholds below, printed with the numbers:
        stuck in a loop : cov2000 >= 0.50 and new_line < 0.20
        repeating       : new_line < 0.20, or cov2000 >= 0.20 and new_line < 0.50
        progressing     : otherwise
      Heuristic, not a proof: quoting earlier work or re-checking a sum shows some repetition.
The last 600 characters of the reasoning are printed for every run, for reading.
"""
import glob
import json
import os
import re
import sys

WIN = 2000
GRAM = 12          # 12 words: short boilerplate ("let me check the") does not count as repetition
SEED = 24
LINE_MIN = 20
TAIL_CHARS = 600
MAX_PERIOD = 2000


def smallest_period(region):
    """Smallest p with region[k] == region[k+p] for all k (p = len(region) when there is none)."""
    n = len(region)
    for p in range(1, min(MAX_PERIOD, n // 2) + 1):
        if region[p:] == region[:-p]:
            return p
    return n


def analyse(text):
    lines = text.split("\n")
    words, word_line = [], []
    seen_line = set()
    line_first = []                 # per line: its text has NOT occurred earlier (long lines only)
    for li, ln in enumerate(lines):
        s = ln.strip()
        long_line = len(s) >= LINE_MIN
        first_time = long_line and s not in seen_line
        if long_line:
            seen_line.add(s)
        line_first.append(first_time)
        rep = long_line and not first_time
        for w in ln.split():
            words.append(w)
            word_line.append((li, rep))
    n = len(words)
    if n == 0:
        return None
    rep_word = [rep for (_, rep) in word_line]
    cov12 = [False] * n
    first = {}
    for i in range(n - GRAM + 1):
        key = tuple(words[i:i + GRAM])
        if key in first:
            for t in range(i, i + GRAM):
                cov12[t] = True
        else:
            first[key] = i
    lo = max(0, n - WIN)
    span = n - lo
    cov_lines = sum(1 for k in range(lo, n) if rep_word[k]) / span
    cov_12 = sum(1 for k in range(lo, n) if cov12[k]) / span
    cov_all = sum(1 for k in range(lo, n) if rep_word[k] or cov12[k]) / span

    # (b) longest repeated block: greedy seed match, extend, jump past the match (linear in n)
    best_len, best_at, best_from = 0, 0, 0
    seeds = {}
    i = 0
    while i + SEED <= n:
        key = tuple(words[i:i + SEED])
        j = seeds.get(key)
        if j is not None and j < i:
            L = SEED
            while i + L < n and words[j + L] == words[i + L]:
                L += 1
            if L > best_len:
                best_len, best_at, best_from = L, i, j
            i += L
            continue
        seeds.setdefault(key, i)
        i += 1
    if best_len:
        region = words[best_from:best_from + best_len]
        p = smallest_period(region)
        block_text = " ".join(region[:p])
        repeats = round(best_len / p, 1)
    else:
        p, block_text, repeats = 0, "", 0

    # (c) progress by thirds
    third = max(1, n // 3)
    early_end = n - third

    def nums(a, b):
        return set(re.findall(r"\d+", " ".join(words[a:b])))

    def lines_in_words(a, b):
        return [li for li in sorted({word_line[k][0] for k in range(a, b)})]

    nums_last = nums(n - third, n)
    nums_early = nums(0, early_end)
    new_num = len(nums_last - nums_early) / len(nums_last) if nums_last else None
    last_lines = [li for li in lines_in_words(n - third, n) if len(lines[li].strip()) >= LINE_MIN]
    new_line = (sum(1 for li in last_lines if line_first[li]) / len(last_lines)) if last_lines else None
    first_lines = [li for li in lines_in_words(0, third) if len(lines[li].strip()) >= LINE_MIN]
    new_line_first = (sum(1 for li in first_lines if line_first[li]) / len(first_lines)) if first_lines else None

    # (d) verdict
    if cov_all >= 0.5 and new_line is not None and new_line < 0.2:
        verdict = "stuck in a loop"
    elif (new_line is not None and new_line < 0.2) or (cov_all >= 0.2 and new_line is not None and new_line < 0.5):
        verdict = "repeating"
    else:
        verdict = "progressing"
    return {"words": n, "cov2000": cov_all, "cov12": cov_12, "covlines": cov_lines,
            "block_words": best_len, "block_period": p, "block_repeats": repeats, "block_text": block_text[:100],
            "nums_last": len(nums_last), "new_num": new_num,
            "last_long_lines": len(last_lines), "new_line": new_line,
            "first_long_lines": len(first_lines), "new_line_first": new_line_first,
            "verdict": verdict}


def share(v):
    return "-" if v is None else "%.2f" % v


def report(label, finish, res, tail):
    if res is None:
        print("%s  finish=%s  no reasoning text" % (label, finish))
        return
    print("%s  finish=%s  words=%d" % (label, finish, res["words"]))
    print("   (a) last 2000 words repeated: all %s | 12-word %s | repeated lines %s"
          % (share(res["cov2000"]), share(res["cov12"]), share(res["covlines"])))
    print("   (b) longest repeated block: %d words, period %d words, about %s repeats; starts %r"
          % (res["block_words"], res["block_period"], res["block_repeats"], res["block_text"]))
    print("   (c) last third: distinct numbers %d, new %s; long lines %d, first-time %s  (first third: long lines %d, first-time %s)"
          % (res["nums_last"], share(res["new_num"]), res["last_long_lines"], share(res["new_line"]),
             res["first_long_lines"], share(res["new_line_first"])))
    print("   (d) VERDICT: %s" % res["verdict"])
    print("   last %d characters of the reasoning: ...%s" % (TAIL_CHARS, tail[-TAIL_CHARS:].replace("\n", " | ")))


def runs_in(dirs):
    for d in dirs:
        for path in sorted(glob.glob(os.path.join(d, "res_*.json"))):
            data = json.load(open(path, encoding="utf-8"))
            rows = data["questions"] if isinstance(data, dict) else data
            for r in rows:
                yield "%s %s" % (os.path.basename(path), r.get("id")), r.get("finish_reason"), r.get("reasoning_content") or ""


def main(argv):
    if argv and argv[0] == "--text":
        text = open(argv[1], encoding="utf-8").read()
        report(argv[1], "-", analyse(text), text)
        return 0
    if not argv:
        print(__doc__)
        return 1
    count = 0
    for label, finish, text in runs_in(argv):
        report(label, finish, analyse(text), text)
        count += 1
    print("%d runs" % count)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
