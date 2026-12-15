#!/usr/bin/env python3
"""Reader for the d089 hybrid repeat (queue_d089_more.sh).

Usage: python3 -I read_d089_rep10.py [--dir DIR] [--expected ANSWER]
  DIR defaults to /mnt/nvme/strata-data/qdh/gate/small/d089_rep10.

For every res_<tag>_<i>.json in DIR (tag = b<N>_<off|on>), prints:
  - the extracted final answer number and where it came from (content, or reasoning if the content has none),
  - whether it equals the expected answer (RIGHT / WRONG / UNFINISHED),
  - the last 300 characters of the content and of the reasoning (for the main session to read; the verdict is a reading,
    this script only proposes it).
Then tallies per arm (right / wrong / unfinished) and a one-sided Fisher exact p-value for "on has more right answers
than off", on the 2x2 table right vs not-right (wrong + unfinished), computed with math.comb (no scipy).

Extraction (tolerant): markdown marks (**, `, $, \\boxed{}) are removed; thousands commas are removed; the answer is the
LAST "answer" word followed on the same line by a digit ("ANSWER: 4,738...", "**ANSWER**: ...", "Answer: 360^12 = 4738...");
if that text has "=", the part after the last "=" is used; the first integer of it is the answer.
A run with finish_reason "length" (cut at the token limit) counts as unfinished unless its content has a final answer.
The reasoning is searched only when the content has no answer, and only for runs that finished (finish_reason "stop").
"""
import argparse
import glob
import json
import math
import os
import re

DEFAULT_DIR = "/mnt/nvme/strata-data/qdh/gate/small/d089_rep10"
DEFAULT_EXPECTED = "4738381338321616896000000000000"


def clean(text):
    t = text or ""
    for mark in ("**", "__", "`", "\\boxed{", "\\,", "\\!", "\\$"):
        t = t.replace(mark, "")
    for mark in ("\\(", "\\)", "\\[", "\\]", "$"):
        t = t.replace(mark, " ")
    t = t.replace("{,}", ",").replace("{", "").replace("}", "")   # LaTeX braces around separators and exponents
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)   # thousands separators


def answer_from(text):
    """(number as a digit string, the matched text) from the last 'answer ... <digit>' line, or (None, None)."""
    t = clean(text)
    found = None
    for m in re.finditer(r"answer", t, re.IGNORECASE):
        seg = t[m.end(): m.end() + 200].split("\n", 1)[0]
        if re.search(r"\d", seg):
            found = seg
    if found is None:
        return None, None
    tail = found.rsplit("=", 1)[1] if "=" in found else found
    num = re.search(r"-?\d+", tail)
    if not num:
        return None, found.strip()
    return num.group(0), found.strip()


def fisher_greater(a, b, c, d):
    """One-sided Fisher exact p-value for 'row 1 has more successes':
    table [[a, b], [c, d]] = [[on right, on not right], [off right, off not right]]."""
    n1 = a + b
    K = a + c
    N = a + b + c + d
    if N == 0 or n1 == 0 or K == 0:
        return 1.0
    total = math.comb(N, n1)
    p = 0.0
    for x in range(a, min(K, n1) + 1):
        if n1 - x <= N - K:
            p += math.comb(K, x) * math.comb(N - K, n1 - x) / total
    return min(1.0, p)


def parse_name(path):
    stem = os.path.basename(path)[: -len(".json")]          # res_b1_off_1
    parts = stem.split("_")                                  # ['res', 'b1', 'off', '1']
    block = int(parts[1][1:])
    return parts[2], block, parts[3], parts[1]


def tail(text, n=300):
    s = text or ""
    return s[-n:] if len(s) > n else s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=DEFAULT_DIR)
    ap.add_argument("--expected", default=DEFAULT_EXPECTED)
    args = ap.parse_args()
    expected = args.expected.lstrip("0")

    files = sorted(glob.glob(os.path.join(args.dir, "res_*.json")), key=lambda p: (parse_name(p)[1], parse_name(p)[2]))
    if not files:
        raise SystemExit("no res_*.json in " + args.dir)
    tally = {"off": {"right": 0, "wrong": 0, "unfinished": 0}, "on": {"right": 0, "wrong": 0, "unfinished": 0}}
    print("directory:", args.dir)
    print("expected:", args.expected)
    print("=" * 100)
    for path in files:
        arm, block, rep, tag = parse_name(path)
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        q = data["questions"][0]
        content = q.get("content") or ""
        reasoning = q.get("reasoning_content") or ""
        finish = q.get("finish_reason")
        if q.get("error"):
            print("%s #%s  ERROR %s" % (tag, rep, q["error"]))
            tally[arm]["unfinished"] += 1
            continue
        value, matched = answer_from(content)
        source = "content" if value is not None else None
        if value is None and finish == "stop":
            value, matched = answer_from(reasoning)
            source = "reasoning" if value is not None else None
        if value is None:
            verdict = "UNFINISHED"
            tally[arm]["unfinished"] += 1
        elif value.lstrip("0") == expected:
            verdict = "RIGHT"
            tally[arm]["right"] += 1
        else:
            verdict = "WRONG"
            tally[arm]["wrong"] += 1
        print("%s #%s  file=%s  finish=%s  completion_tokens=%s" % (tag, rep, os.path.basename(path), finish, q.get("completion_tokens")))
        print("   extracted=%s  source=%s  matched=%r" % (value, source or "none", (matched or "")[:120]))
        print("   verdict=%s  (equal to expected: %s)" % (verdict, value is not None and value.lstrip("0") == expected))
        if matched and any(k in clean(matched) for k in ("times", "×", "*", "10^")):
            print("   NOTE: the matched answer has a multiplier (times / x / * / 10^): the number above is only its first part; READ it")
        print("   last 300 chars of CONTENT:   %r" % tail(content))
        print("   last 300 chars of REASONING: %r" % tail(reasoning))
        print("-" * 100)

    print("TALLY (one request per run)")
    for arm in ("off", "on"):
        t = tally[arm]
        n = t["right"] + t["wrong"] + t["unfinished"]
        print("  %-4s n=%2d  right=%2d  wrong=%2d  unfinished=%2d" % (arm, n, t["right"], t["wrong"], t["unfinished"]))
    a = tally["on"]["right"]
    b = tally["on"]["wrong"] + tally["on"]["unfinished"]
    c = tally["off"]["right"]
    d = tally["off"]["wrong"] + tally["off"]["unfinished"]
    p = fisher_greater(a, b, c, d)
    print("  2x2 right vs not-right: on [%d, %d]  off [%d, %d]" % (a, b, c, d))
    print("  one-sided Fisher exact p (on has more right answers than off) = %.4f" % p)


if __name__ == "__main__":
    main()
