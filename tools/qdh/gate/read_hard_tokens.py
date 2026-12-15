#!/usr/bin/env python3
"""Reader for QDH hybrid question runs: thinking tokens and answer tokens, per run and per arm.

Usage (run with -I, under the systemd scope):
  systemd-run --scope -q -p MemoryMax=2G -p MemorySwapMax=0 nice -n 15 env CUDA_VISIBLE_DEVICES="" \
      /usr/bin/python3 -I /root/.claude/jobs/743230e4/tmp/read_hard_tokens.py DIR [DIR ...] [--tokenizer DIR] [--estimate]

Inputs: each DIR holds res_*.json files written by tools/research_run.py --json ({"questions": [...]}).
  The arm name comes from the file name: res_off1.json -> off1; res_b3_on_1.json -> on (the b<N>_ block and the
  trailing _<i> repeat index are dropped). Several files with the same arm in one DIR are repeats of that arm.

Thinking tokens (exact, as far as the tokenizer goes): reasoning_content is tokenized with the byte-level BPE of the
  model pack (vocab.json + merges.txt + token_type.json + tokenizer.json in the pack's tokenizer/ dir), using the
  reference implementation tools/strata_tokenizer.py (the one the engine's C++ port is tested against). The count is
  of the decoded thinking TEXT; the server does not return its generated thinking token ids, so a count can differ by
  a token or two per run from the engine's own count. Answer tokens = completion_tokens - thinking tokens.
  --estimate: skip the tokenizer and use completion_tokens * reasoning_chars / (reasoning_chars + len(content)).
  That is an ESTIMATE and is labelled as one in the output.

Per run it prints: arm, id, finish_reason, completion_tokens, thinking, answer, tok/s (timings.predicted_per_second),
and the last 300 characters of content and of reasoning (the answers are read by the main session).

Per arm it prints, over the questions that finished (finish_reason stop) in EVERY arm given:
  sums of completion, thinking and answer tokens; medians of completion, thinking and answer tokens per question; the median tok/s over
  all runs of the arm; and the count of unfinished runs (finish_reason length) over all questions of the arm.
"""
import argparse
import glob
import json
import os
import re
import statistics
import sys

# -I drops the user site dirs; the system site dir holds `regex` (needed by strata_tokenizer) on this host.
for _extra in ("/usr/local/lib64/python3.9/site-packages", "/usr/local/lib/python3.9/site-packages"):
    if os.path.isdir(_extra) and _extra not in sys.path:
        sys.path.append(_extra)

DEFAULT_TOKENIZER = "/mnt/nvme/qwen4-pack/ud-q4_k_xl/tokenizer"
DEFAULT_STAGE_TOOLS = "/home/Projects/hotrod/Strata-qdh-stage/tools"


def arm_of(path):
    stem = os.path.basename(path)[: -len(".json")]
    if stem.startswith("res_"):
        stem = stem[len("res_"):]
    stem = re.sub(r"_\d+$", "", stem)           # repeat index: res_b3_on_1 -> b3_on
    stem = re.sub(r"^b\d+_", "", stem)          # block index: b3_on -> on
    return stem


def load_tokenizer(tok_dir, stage_tools):
    sys.path.insert(0, stage_tools)
    import strata_tokenizer as st                # the reference byte-level BPE (needs `regex`)
    vocab = json.load(open(os.path.join(tok_dir, "vocab.json"), encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    if any(t is None for t in tokens):
        raise ValueError("vocab.json ids are not contiguous")
    merges = [l for l in open(os.path.join(tok_dir, "merges.txt"), encoding="utf-8").read().split("\n") if l]
    ttypes = json.load(open(os.path.join(tok_dir, "token_type.json")))
    cfg = json.load(open(os.path.join(tok_dir, "tokenizer.json"), encoding="utf-8"))
    return st.Tokenizer(tokens, merges, ttypes, cfg.get("pre", "qwen35"), cfg.get("special_ids"))


def thinking_tokens(row, tk):
    """(count, method) for one row."""
    rc = row.get("reasoning_content") or ""
    compl = row.get("completion_tokens")
    if tk is not None:
        return len(tk.encode(rc)), "tok"
    rchars = row.get("reasoning_chars")
    if rchars is None:
        rchars = len(rc)
    clen = len(row.get("content") or "")
    if compl is None or (rchars + clen) == 0:
        return None, "est"
    return compl * rchars / (rchars + clen), "est"


def median_or_none(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def fmt(v, nd=0):
    if v is None:
        return "-"
    return ("%." + str(nd) + "f") % v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--stage-tools", default=DEFAULT_STAGE_TOOLS)
    ap.add_argument("--estimate", action="store_true", help="use the proportional estimate, no tokenizer")
    ap.add_argument("--tail", type=int, default=300)
    args = ap.parse_args()

    tk, method_note = None, ""
    if args.estimate:
        method_note = "ESTIMATE (completion_tokens * reasoning_chars / (reasoning_chars + content chars)); not exact"
    else:
        try:
            tk = load_tokenizer(args.tokenizer, args.stage_tools)
            method_note = "exact thinking tokens: tokenizer %s (strata_tokenizer reference BPE)" % args.tokenizer
        except Exception as e:  # noqa: BLE001 - report and fall back, never silently
            method_note = "ESTIMATE (tokenizer failed: %s); not exact" % e

    runs = []   # dicts: arm, id, finish, compl, think, ans, tps, content, reasoning, src
    for d in args.dirs:
        for path in sorted(glob.glob(os.path.join(d, "res_*.json"))):
            data = json.load(open(path, encoding="utf-8"))
            rows = data["questions"] if isinstance(data, dict) else data
            arm = arm_of(path)
            for r in rows:
                think, how = thinking_tokens(r, tk)
                compl = r.get("completion_tokens")
                ans = None if (compl is None or think is None) else compl - think
                tim = r.get("timings") or {}
                runs.append({
                    "src": os.path.relpath(path, d) if len(args.dirs) == 1 else os.path.basename(d) + "/" + os.path.basename(path),
                    "arm": arm, "id": r.get("id"), "finish": r.get("finish_reason"),
                    "compl": compl, "think": think, "how": how, "ans": ans,
                    "tps": tim.get("predicted_per_second"),
                    "content": r.get("content") or "", "reasoning": r.get("reasoning_content") or "",
                })

    if not runs:
        print("no res_*.json found in", args.dirs)
        return 1

    print(method_note)
    print()
    hdr = "%-22s %-8s %-6s %-6s %8s %8s %8s %7s" % ("file", "arm", "id", "finish", "compl", "think", "answer", "tok/s")
    print(hdr)
    print("-" * len(hdr))
    for x in runs:
        print("%-22s %-8s %-6s %-6s %8s %8s %8s %7s" % (
            x["src"][-22:], x["arm"], x["id"], x["finish"], fmt(x["compl"]),
            fmt(x["think"], 0), fmt(x["ans"], 0), fmt(x["tps"], 1)))

    ORDER = ["off", "f", "pool", "off1", "pert", "off2", "on"]   # arms in the order they are compared (unbounded: off, f, pool)
    arms = sorted({x["arm"] for x in runs}, key=lambda a: (ORDER.index(a) if a in ORDER else len(ORDER), a))
    # questions finished (stop) in every run of every arm
    fin = {}
    for x in runs:
        fin.setdefault(x["arm"], {}).setdefault(x["id"], []).append(x["finish"] == "stop")
    common = None
    for a in arms:
        ok = {q for q, flags in fin[a].items() if all(flags)}
        common = ok if common is None else common & ok
    common = sorted(common or [])
    print()
    print("questions finished in every arm (%d): %s" % (len(common), " ".join(common) or "-"))
    print()
    h2 = "%-8s %5s %9s %9s %9s %9s %9s %9s %9s %8s" % (
        "arm", "runs", "sum_cmp", "sum_thk", "sum_ans", "med_cmp", "med_thk", "med_ans", "tok/s", "unfin")
    print("Per arm, over the common questions (sums and medians):")
    print(h2)
    print("-" * len(h2))
    for a in arms:
        rs = [x for x in runs if x["arm"] == a]
        cm = [x for x in rs if x["id"] in common]
        unfin = sum(1 for x in rs if x["finish"] == "length")
        print("%-8s %5d %9s %9s %9s %9s %9s %9s %9s %8d" % (
            a, len(rs),
            fmt(sum(x["compl"] or 0 for x in cm)),
            fmt(sum(x["think"] or 0 for x in cm)),
            fmt(sum(x["ans"] or 0 for x in cm)),
            fmt(median_or_none([x["compl"] for x in cm])),
            fmt(median_or_none([x["think"] for x in cm])),
            fmt(median_or_none([x["ans"] for x in cm])),
            fmt(median_or_none([x["tps"] for x in rs]), 1),
            unfin))
    print()
    print("tok/s column: median over all runs of the arm. unfin: runs with finish_reason length (all questions).")
    print()
    print("=" * 100)
    print("Answers and reasoning, last %d characters each (for reading)" % args.tail)
    for x in runs:
        print("-" * 100)
        print("[%s] %s  finish=%s compl=%s think=%s" % (x["arm"], x["id"], x["finish"], x["compl"], fmt(x["think"])))
        print("CONTENT:   ..." + x["content"][-args.tail:].replace("\n", " | "))
        print("REASONING: ..." + x["reasoning"][-args.tail:].replace("\n", " | "))
    return 0


if __name__ == "__main__":
    sys.exit(main())
