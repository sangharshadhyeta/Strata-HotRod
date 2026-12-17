#!/usr/bin/env python3
"""Host-alone solve rate per question family, from EXISTING result files (no engine, no GPU).

A question counts as solved in the 10-minute regime when its row is DONE, finish_reason stop, the answer is exact (the
panel's answer, the rules.is_correct rule) and wall_s < 600.  Only result files written with a per-question limit of at
least 600 s are used for the rate (the unbounded arms: per_question_s in the file).  Files with a token cap instead (the
12,000-token runs of hard12/, d089_rep10/) are a different regime: they are listed, not mixed in.

Usage: python3 -I calibrate.py DIR [DIR ...] [--panel PANEL] [--out OUT.json]
   DIR: a gate result directory (res_<arm>.json files are read; .json files of other names are ignored).

CHOOSING THE CHEAP SIZES (the curriculum for a 120-180 s cap).  At TOK_S = 110 tok/s the cap of 180 s is about 20K
tokens; the brief's target is 3K-10K tokens of host-alone thinking per training question (27-91 s).  The five hard
panel items need 13K-48K tokens (the measured lengths, 2-7 min each): too long for a 180 s cap.  The cheap sizes are
not measured yet, so:
  1. `calibrate.py --probe-out DIR/probe.jsonl`  writes 2 cheap items per family (the host alone, one run).
  2. run them through the gate's unbounded arm (or a trial) with the 600 s cap; put the result dir here:
  3. `calibrate.py --probe-results DIR --probe-file DIR/probe.jsonl`  prints, per family, the median tokens of the
     finished right answers and the advice: "in band" (3K-10K), "too big: halve the size" or "too small: double it".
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
TARGET_TOKENS = (3000.0, 10000.0)     # the cheap band (brief): 3K-10K tokens per training question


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


def advice(median_tokens):
    if median_tokens is None:
        return "no finished right answer: the size is too big or the answer is unreachable"
    lo, hi = TARGET_TOKENS
    if median_tokens > hi:
        return "too big: halve the size (the cap is ~%d tokens at 110 tok/s)" % (180 * 110)
    if median_tokens < lo:
        return "too small: double the size"
    return "in band"


def probe_scan(dirs, probe_file):
    """Per (level, family): the finished right answers' tokens and the advice (the probe items' answers are in the probe
    file, not the panel).  Keys are 'level/family'."""
    items = {q["id"]: q for q in PB.read_jsonl(probe_file)}
    by_fam = {}
    for d in dirs:
        for path in sorted(glob.glob(os.path.join(d, "res_*.json"))):
            try:
                doc = json.load(open(path, encoding="utf-8"))
            except (OSError, ValueError):
                continue
            for q in doc.get("questions", []):
                it = items.get(q.get("id"))
                if it is None:
                    continue
                right = q.get("status") == "DONE" and q.get("finish_reason") == "stop" and \
                    RU.is_correct(q.get("content") or "", it["answer"])
                key = "%s/%s" % (it.get("level", "?"), it["family"])
                g = by_fam.setdefault(key, {"tokens": [], "n": 0, "tokens_all": []})
                g["n"] += 1
                if q.get("completion_tokens") and q.get("status") == "DONE":
                    g["tokens_all"].append(float(q["completion_tokens"]))
                if right and q.get("completion_tokens"):
                    g["tokens"].append(float(q["completion_tokens"]))
    out = {}
    for key, g in sorted(by_fam.items()):
        med = statistics.median(g["tokens"]) if g["tokens"] else None
        out[key] = {"n": g["n"], "right": len(g["tokens"]), "median_tokens": med, "advice": advice(med),
                    "tokens": g["tokens"], "tokens_finished": g["tokens_all"]}
    return out


def recommend(levels):
    """levels: {level: median tokens or None}.  Returns (level, median) of the in-band level nearest the band's middle,
    or the level nearest the band when none is in band, or (None, None)."""
    lo, hi = TARGET_TOKENS
    mid = (lo + hi) / 2.0
    cands = [(lev, m) for lev, m in levels.items() if m is not None]
    if not cands:
        return None, None
    inband = [c for c in cands if lo <= c[1] <= hi]
    pool = inband or cands
    return min(pool, key=lambda c: abs(c[1] - mid))


def probe_report(dirs, probe_file, start_s, hours, k, cap_s):
    """The table per level/family, the recommended level, and the trials-per-night estimate with the measured start and
    the recommended level's median tokens (budget.estimate)."""
    import budget as BG
    tab = probe_scan(dirs, probe_file)
    levels = {}
    for key, g in tab.items():
        lev = key.split("/")[0]
        levels.setdefault(lev, []).extend(g["tokens"])
    med = {lev: (statistics.median(v) if v else None) for lev, v in levels.items()}
    rec_lev, rec_med = recommend(med)
    lines = []
    for key, g in tab.items():
        lines.append("%-26s right %d of %d, median tokens %s: %s" % (key, g["right"], g["n"], g["median_tokens"], g["advice"]))
    for lev in ("tiny", "cheap", "big"):
        if lev in med:
            lines.append("level %-6s median tokens of the right answers %s -> %s" % (lev, med[lev], advice(med[lev])))
    est = {}
    for lev in sorted(med):
        if med[lev] is not None:
            est[lev] = BG.estimate(hours, k, min(cap_s, 600.0), med[lev], BG.TOK_S, start_s, 2)
    return {"table": tab, "levels": med, "recommended": rec_lev, "recommended_median": rec_med,
            "estimates": est, "lines": lines}


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--panel", default=PB.PANEL)
    ap.add_argument("--out", default="")
    ap.add_argument("--probe-out", default="", help="write the cheap probe set (JSONL) to this path and exit")
    ap.add_argument("--probe-results", default="", help="a result dir of the probe set (with --probe-file)")
    ap.add_argument("--probe-file", default="")
    ap.add_argument("--start-s", type=float, default=None, help="the measured server start (s); with --probe-results")
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--train-k", type=int, default=6)
    ap.add_argument("--cap-s", type=float, default=180.0)
    a = ap.parse_args(argv)
    if a.probe_out:
        PB.write_jsonl(PB.make_probe_all(2), a.probe_out)
        print("wrote the probe set (tiny, cheap, big: 2 items per family each, 30 items) to", a.probe_out)
        return 0
    if a.probe_results:
        if not a.probe_file:
            ap.error("--probe-results needs --probe-file")
        if a.start_s is None:
            ap.error("--probe-results needs --start-s (the measured server start)")
        rep = probe_report([a.probe_results], a.probe_file, a.start_s, a.hours, a.train_k, a.cap_s)
        for line in rep["lines"]:
            print(line)
        print("recommended level: %s (median %s tokens)" % (rep["recommended"], rep["recommended_median"]))
        for lev, est in rep["estimates"].items():
            print("estimate at level %-6s: %d trials, %d generations per %g h (question %.1f s, session %.0f s, start %.0f s)"
                  % (lev, est["trials"], est["generations"], a.hours, est["question_s"], est["session_s"], a.start_s))
        if a.out:
            with open(a.out, "w") as f:
                json.dump({k: v for k, v in rep.items() if k != "lines"}, f, indent=1, default=str)
        return 0
    if not a.dirs:
        ap.error("give result dirs, or --probe-out / --probe-results")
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
