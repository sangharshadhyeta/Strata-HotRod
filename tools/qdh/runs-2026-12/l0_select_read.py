#!/usr/bin/env python3
"""Reads the layer 0 donor selection arms (written by l0_select.sh under OUT/arms/<arm>/).

For every arm with a finished run.tsv:
  - proof of the row: the engine's stderr (run.tsv.stderr.txt) must hold the window-path open line
    "strata qdh: decode row on layer 0 (weight W ...)" and one "strata qdh row: layer 0 weight W, rows applied A of S this
    request" per segment with A > 0; a "STRATA_QDH_ROW refused" line is a failure.  The no-row arm must hold neither.
  - held-out (english, multilingual, agent) and selection (code, docs) paired change in NLL against the no-row arm A0
    (per position: NLL(arm) - NLL(A0), mean and standard error), top-1 agreement and KL(A0 || arm) from the scorer's own
    compare().
Writes OUT/results.json and prints OUT/results.txt.  Only reads; the Python is run with -I and the scorer module is loaded
from its repo path.
"""
import json
import math
import os
import re
import sys

Q4_TOOLS = "/home/Projects/hotrod/Strata-q4/tools"
SELECT = ["code", "docs"]
HELDOUT = ["english", "multilingual", "agent"]
RE_OPEN = re.compile(r"strata qdh: decode row on layer (\d+) \(weight ([0-9.]+)")
RE_REPORT = re.compile(r"strata qdh row: layer (\d+) weight ([0-9.]+), rows applied (\d+) of (\d+) this request")


def proof(stderr_path):
    """(open lines, report rows as (applied, seen) per request, refused lines) from the engine's stderr."""
    if not os.path.exists(stderr_path):
        return None
    opened, reports, refused = 0, [], 0
    for line in open(stderr_path, errors="replace"):
        if "STRATA_QDH_ROW refused" in line:
            refused += 1
        m = RE_OPEN.search(line)
        if m and m.group(1) == "0":
            opened += 1
        m = RE_REPORT.search(line)
        if m and m.group(1) == "0":
            reports.append((int(m.group(3)), int(m.group(4))))
    return {"open_lines": opened, "reports": reports, "refused": refused}


def paired(ref, arm, segs):
    """Per-position NLL(arm) - NLL(ref) over the segments: (n, mean, standard error)."""
    d = []
    for s in segs:
        for pos, (_, lp_ref, _, _) in ref.get(s, {}).items():
            if pos in arm.get(s, {}):
                d.append(-arm[s][pos][1] + lp_ref)   # NLL(arm) - NLL(ref) = -lp_arm + lp_ref
    n = len(d)
    if n == 0:
        return 0, float("nan"), float("nan")
    m = sum(d) / n
    var = sum((x - m) ** 2 for x in d) / (n - 1) if n > 1 else 0.0
    return n, m, math.sqrt(var / n)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: l0_select_read.py OUT_DIR")
    out = sys.argv[1]
    sys.path.insert(0, Q4_TOOLS)
    import quant_quality as Q  # the scorer's own reader and comparison (read_run, compare)
    arms_dir = os.path.join(out, "arms")
    names = sorted(os.listdir(arms_dir)) if os.path.isdir(arms_dir) else []
    names = [n for n in names if os.path.exists(os.path.join(arms_dir, n, "run.tsv.seg.json"))]
    if "A0" not in names:
        raise SystemExit("no finished no-row arm (A0) in %s" % arms_dir)
    ref = Q.read_run(os.path.join(arms_dir, "A0", "run.tsv"))
    rows, results = [], {}
    for n in names:
        run_path = os.path.join(arms_dir, n, "run.tsv")
        run = Q.read_run(run_path)
        pr = proof(run_path + ".stderr.txt")
        ho = paired(ref, run, HELDOUT)
        se = paired(ref, run, SELECT)
        cmp = Q.compare(ref, run)["all"] if n != "A0" else {"top1": 1.0, "kl": 0.0}
        ok = True
        if n == "A0":
            ok = pr is not None and pr["open_lines"] == 0 and pr["refused"] == 0
        else:
            ok = (pr is not None and pr["open_lines"] >= 1 and pr["refused"] == 0 and len(pr["reports"]) == len(SELECT + HELDOUT)
                  and all(a > 0 for a, _ in pr["reports"]))
        results[n] = {"heldout_n": ho[0], "heldout_dNLL": ho[1], "heldout_se": ho[2], "select_dNLL": se[1],
                      "select_se": se[2], "top1_all": cmp["top1"], "kl_all": cmp["kl"], "proof_ok": ok,
                      "proof": pr}
        rows.append("%-14s %6d  dNLL %+.5f +- %.5f   select %+.5f   top1 %6.2f%%  KL %.5f  proof %s" % (
            n, ho[0], ho[1], ho[2], se[1], 100 * cmp["top1"], cmp["kl"], "ok" if ok else "FAILED"))
    head = ("arm (held-out = english, multilingual, agent; dNLL = mean NLL change vs A0 per position, +- standard error;\n"
            "select = code, docs; top1 and KL vs A0 over all segments)")
    text = head + "\n" + "\n".join(rows) + "\n"
    if os.path.exists(os.path.join(out, "best.json")):
        best = json.load(open(os.path.join(out, "best.json")))
        text += "selection pick for the permuted control: %s\n" % best.get("best")
    open(os.path.join(out, "results.txt"), "w").write(text)
    json.dump(results, open(os.path.join(out, "results.json"), "w"), indent=1)
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
