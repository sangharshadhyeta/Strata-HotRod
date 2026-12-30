#!/usr/bin/env python3
"""QDH gate, (i) bit-identity check between two quant_quality RUN.tsv files (the STRATA_LOGPOS format, documented in
tools/quant_quality.py): tab-separated, no header, one line per scored position:
    pos, target id, logp(target), argmax id, logp(argmax), argmax==target, logp(<|im_end|>), logp(target w/o im_end), 64 x id:logp

For each comparison (REF vs RUN) it reports: the number of positions compared, the number of positions whose logp(target)
differs at all (exact string-level and float-level), the max abs difference of logp(target), and the number of lines that
differ as text at all.  Exit status 0 always: the numbers are the report; the gate decides what they mean.

Usage: tsv_bitcheck.py OUT.json REF.tsv RUN.tsv [REF.tsv RUN.tsv ...]
Run with python3 -I (the gate's rule for scripts that read downloaded or shared files).
"""
import json
import sys


def read_rows(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if line:
                rows.append(line)
    return rows


def compare(ref_path, run_path):
    ref, run = read_rows(ref_path), read_rows(run_path)
    res = {"ref": ref_path, "run": run_path, "positions_ref": len(ref), "positions_run": len(run)}
    n = min(len(ref), len(run))
    if len(ref) != len(run):
        res["error"] = "different number of positions (ref %d, run %d); compared the first %d" % (len(ref), len(run), n)
    diff_logp = 0
    max_abs = 0.0
    text_lines_differ = 0
    pos_mismatch = 0
    for a, b in zip(ref[:n], run[:n]):
        fa, fb = a.split("\t"), b.split("\t")
        if fa[0] != fb[0] or fa[1] != fb[1]:
            pos_mismatch += 1
        if a != b:
            text_lines_differ += 1
        la, lb = float(fa[2]), float(fb[2])
        if fa[2] != fb[2]:
            diff_logp += 1
        d = abs(la - lb)
        if d > max_abs:
            max_abs = d
    res.update({
        "positions_compared": n,
        "target_mismatch_positions": pos_mismatch,        # the scored token itself differs: the runs are not on one text
        "logp_target_differs": diff_logp,                   # positions whose logp(target) text differs at all
        "max_abs_logp_target_diff": max_abs,
        "lines_differ_as_text": text_lines_differ,          # any field (top-64 included) differs
        "bit_identical": bool(n == len(ref) == len(run) and text_lines_differ == 0),
    })
    return res


def main(argv):
    if len(argv) < 4 or (len(argv) - 2) % 2 != 0:
        raise SystemExit(__doc__)
    out = argv[1]
    results = [compare(argv[i], argv[i + 1]) for i in range(2, len(argv), 2)]
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    for r in results:
        print("%s vs %s: %d positions, logp(target) differs at %d, max |diff| %.3e, text-different lines %d, bit-identical %s%s" % (
            r["run"], r["ref"], r["positions_compared"], r["logp_target_differs"], r["max_abs_logp_target_diff"],
            r["lines_differ_as_text"], r["bit_identical"], ("  [" + r["error"] + "]") if "error" in r else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
