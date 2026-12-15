#!/usr/bin/env python3
"""Host-alone solve rate per question family, from EXISTING result files (no engine, no GPU).

A question counts as solved in the 10-minute regime when its row is DONE, finish_reason stop, the answer is exact (the
panel's answer, the rules.is_correct rule) and wall_s < 600.  Only result files written with a per-question limit of at
least 600 s are used for the rate (the unbounded arms: per_question_s in the file).  Files with a token cap instead (the
12,000-token runs of hard12/, d089_rep10/) are a different regime: they are listed, not mixed in.

Usage: python3 -I calibrate.py DIR [DIR ...] [--panel PANEL] [--out OUT.json]
   DIR: a gate result directory (res_<arm>.json files are read; .json files of other names are ignored).
"""
import argparse
import glob
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import problems as PB   # noqa: E402
import rules as RU      # noqa: E402

FAMILY_OF_PANEL_ID = {"d081": "bigint_mul_add", "d082": "digit_sum_pow", "d083": "bit_count_pow",
                      "d089": "divisor_product", "d091": "modpow", "d133": "lcg_parity"}
LIMIT_S = 600.0


def family_of(qid, panel):
    if qid in FAMILY_OF_PANEL_ID:
        return FAMILY_OF_PANEL_ID[qid]
    q = panel.get(qid)
    return "panel:" + (q["category"] if q else "unknown")


def scan(dirs, panel):
    rows = []
    skipped = []
    for d in dirs:
        for path in sorted(glob.glob(os.path.join(d, "res_*.json"))):
            try:
                doc = json.load(open(path, encoding="utf-8"))
            except (OSError, ValueError):
                skipped.append((path, "unreadable"))
                continue
            if not isinstance(doc, dict) or "questions" not in doc:
                skipped.append((path, "no questions"))
                continue
            pq = doc.get("per_question_s")
            regime = "10min" if pq is not None and float(pq) >= LIMIT_S else "token-cap"
            arm = os.path.basename(path)[len("res_"):-len(".json")]
            for q in doc["questions"]:
                qid = q.get("id")
                if qid not in panel:
                    continue
                expected = str(panel[qid]["answer"])
                status = q.get("status")
                finish = q.get("finish_reason")
                right = status == "DONE" and finish == "stop" and RU.is_correct(q.get("content") or "", expected)
                in_time = q.get("wall_s") is not None and float(q["wall_s"]) < LIMIT_S
                rows.append({"dir": os.path.basename(os.path.normpath(d)), "arm": arm, "regime": regime, "id": qid,
                             "family": family_of(qid, panel), "status": status, "finish": finish, "right": right,
                             "in_time": in_time, "solved_10min": bool(right and in_time and regime == "10min"),
                             "tokens": q.get("completion_tokens"), "wall_s": q.get("wall_s")})
    return rows, skipped


def table(rows):
    out = {}
    for r in rows:
        if r["regime"] != "10min":
            continue
        g = out.setdefault(r["family"], {"n": 0, "ids": set(), "solved": 0, "right_any_time": 0, "tokens": [], "wall": []})
        g["n"] += 1
        g["ids"].add(r["id"])
        g["solved"] += 1 if r["solved_10min"] else 0
        g["right_any_time"] += 1 if r["right"] else 0
        if r["tokens"] is not None and r["status"] == "DONE":
            g["tokens"].append(float(r["tokens"]))
        if r["wall_s"] is not None:
            g["wall"].append(float(r["wall_s"]))
    res = {}
    for fam, g in sorted(out.items()):
        res[fam] = {"n": g["n"], "distinct_questions": len(g["ids"]), "solved_10min": g["solved"], "rate_10min": round(g["solved"] / g["n"], 3),
                    "right_at_any_time": g["right_any_time"],
                    "median_tokens": statistics.median(g["tokens"]) if g["tokens"] else None,
                    "median_wall_s": round(statistics.median(g["wall"]), 1) if g["wall"] else None,
                    "verdict": ("insufficient data (n < 4): the trainer's baseline measures it" if g["n"] < 4 else
                                ("inside [0.3, 0.7]" if 0.3 <= g["solved"] / g["n"] <= 0.7 else "outside [0.3, 0.7]: adjust the level"))}
    return res


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--panel", default=PB.PANEL)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    panel = PB.load_panel(a.panel)
    rows, skipped = scan(a.dirs, panel)
    tab = table(rows)
    print("(n = question-arm rows; the arms repeat the same questions, so the distinct count is shown too)")
    print("%-18s %4s %4s %8s %8s %10s %10s  %s" % ("family", "n", "q", "solved", "rate", "tokens", "wall_s", "verdict"))
    for fam, g in tab.items():
        print("%-18s %4d %4d %8d %8.2f %10s %10s  %s" % (fam, g["n"], g["distinct_questions"], g["solved_10min"],
                                                        g["rate_10min"], g["median_tokens"], g["median_wall_s"], g["verdict"]))
    tok_rows = [r for r in rows if r["regime"] == "token-cap"]
    print("\ntoken-cap regime (not used for the rate): %d question rows in %d arm files" % (
        len(tok_rows), len({(r["dir"], r["arm"]) for r in tok_rows})))
    for path, why in skipped:
        print("skipped %s: %s" % (path, why))
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"table": tab, "rows": rows}, f, indent=1, ensure_ascii=False)
        print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
