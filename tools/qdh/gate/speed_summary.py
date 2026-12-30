#!/usr/bin/env python3
"""QDH gate: per-question speed of a research_run results file (stdlib only).

    python3 -I speed_summary.py RESULTS.json

Reads {"questions": [...]} (tools/research_run.py --json) and prints, per question: id, finish_reason, completion tokens,
seconds, and tokens per second (the server's predicted_per_second from `timings` when it is there, else completion
tokens / seconds), then the mean and median of the tokens-per-second column and the error count.
Answer quality is not judged here (research_run's verdict sheet does that).
"""
import json
import statistics
import sys


def main(path):
    rows = json.load(open(path, encoding="utf-8"))["questions"]
    rates = []
    print("%-8s %-10s %7s %8s %8s  %s" % ("id", "finish", "tokens", "seconds", "tok/s", "source"))
    for r in rows:
        t = r.get("timings") or {}
        toks = r.get("completion_tokens")
        secs = r.get("seconds")
        if t.get("predicted_per_second"):
            rate, src = float(t["predicted_per_second"]), "server"
        elif toks and secs:
            rate, src = toks / secs, "tokens/seconds"
        else:
            rate, src = None, "none"
        if rate is not None:
            rates.append(rate)
        print("%-8s %-10s %7s %8s %8s  %s" % (r.get("id"), r.get("finish_reason"), toks,
                                            "%.1f" % secs if secs else "-",
                                            "%.2f" % rate if rate is not None else "-", src))
    errs = sum(1 for r in rows if "error" in r)
    if rates:
        print("questions %d, with a rate %d: mean %.2f tok/s, median %.2f tok/s, errors %d"
              % (len(rows), len(rates), statistics.mean(rates), statistics.median(rates), errs))
    else:
        print("questions %d: no rates, errors %d" % (len(rows), errs))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
