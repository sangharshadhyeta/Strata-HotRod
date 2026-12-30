#!/usr/bin/env python3
# Helper for tools/qdh/gate/harm_gate.sh (new file, 15 Dec).  Run as `python3 -I harm_req.py <subcommand> ...`.
#   build-c OUT --sources FILE... --chars N      the fixed greedy conversation C (a chat request JSON, streamed)
#   next C_OUT QUESTION_FILE OUT                  the follow-up F: C's messages + C's reply + the question (greedy)
#   send --key-file K --req REQ --out OUT [--not-before E]
#                                                 one streamed chat request to $HARM_URL (default http://127.0.0.1:8095);
#                                                 OUT gets the timings and text; exit 1 when the request failed
#                                                 (the record is still written)
#   field FILE KEY                                one field of a JSON file (printed)
#   sleep-until BASE SECONDS                      sleeps until BASE + SECONDS (epoch)
#   wait-pass LOG FROM TIMEOUT WANT               polls the engine log for a "harm pass:" line after line FROM
#                                                 (WANT: any, yes or no = its abandoned field); prints it, exit 1 on timeout
#   summary OUTDIR                                reads the arm dirs (N1..N3, H1..H3, R1) and writes answers/, summary.txt, summary.json
#   selftest                                      parser checks on canned lines (no server, no network)
import json
import os
import re
import statistics
import sys
import time
import urllib.request

PASS_RE = re.compile(r"strata serve: harm pass: positions (\d+), flips (\d+), ([\d.]+) ms, abandoned (yes|no), "
                     r"snapshot (\d+) bytes, K/V (\d+) -> (\d+) tokens")
PROMPT_RE = re.compile(r"strata serve: prompt (\d+) tokens = (\d+) reused \+")
DEFAULT_BASE = "http://127.0.0.1:8095"
C_PROMPT_HEAD = ("Below are design notes from a project. Read them, then answer the question at the end.\n\n<notes>\n")
C_PROMPT_TAIL = ("\n</notes>\n\nIn about 200 words, summarise the main argument of the notes, then name the three riskiest "
                 "assumptions in it.")


def need(args, n, usage):
    """Exits with the usage line unless exactly n positional arguments were given (flags are parsed by the caller)."""
    if len(args) != n:
        raise SystemExit("usage: harm_req.py %s  (got %d arguments: %r)" % (usage, len(args), args))


def server_url():
    base = os.environ.get("HARM_URL") or DEFAULT_BASE
    return base.rstrip("/") + "/v1/chat/completions"


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
        f.write("\n")


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def cmd_build_c(args):
    out = args[0]
    rest = args[1:]
    chars = 16000
    sources = []
    i = 0
    while i < len(rest):
        if rest[i] == "--chars":
            chars = int(rest[i + 1])
            i += 2
        elif rest[i] == "--sources":
            i += 1
        else:
            sources.append(rest[i])
            i += 1
    parts = []
    for s in sorted(sources):
        with open(s, encoding="utf-8") as f:
            parts.append("=== %s ===\n%s" % (os.path.basename(s), f.read()))
    text = "\n\n".join(parts)[:chars]          # the same bytes every arm: sorted names, a fixed cut
    prompt = C_PROMPT_HEAD + text + C_PROMPT_TAIL
    req = {"model": "x", "temperature": 0, "max_tokens": 300, "stream": True,
           "messages": [{"role": "user", "content": prompt}]}
    write_json(out, req)
    print("C request: %s (%d chars of notes from %d files)" % (out, len(text), len(sources)))


def cmd_next(args):
    need(args, 3, "next C_OUT QUESTION_FILE OUT")
    c_out, q_file, out = args
    c = read_json(c_out)
    reply = c.get("text") or ""
    if not reply:
        raise SystemExit("C has no reply text: %s" % c_out)
    with open(q_file, encoding="utf-8") as f:
        question = f.read().strip()
    msgs = list(read_json(c["req_path"])["messages"]) if c.get("req_path") else None
    if msgs is None:
        raise SystemExit("C record has no req_path")
    msgs = msgs + [{"role": "assistant", "content": reply}, {"role": "user", "content": question}]
    req = {"model": "x", "temperature": 0, "max_tokens": 200, "stream": True, "messages": msgs}
    write_json(out, req)
    print("F request: %s (%d messages)" % (out, len(msgs)))


def parse_sse(lines, rec, clock=time.time):
    """Feeds the SSE lines of one streamed chat reply into rec (text, timings, usage).  Returns rec."""
    text = []
    reason_chars = 0
    usage = None
    for raw in lines:
        line = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
        line = line.strip()
        if not line.startswith("data:"):
            if line and not rec.get("raw_head"):
                rec["raw_head"] = line[:300]
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        ev = json.loads(payload)
        if ev.get("usage"):
            usage = ev["usage"]
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or {}
            c = d.get("content")
            r = d.get("reasoning_content") or d.get("reasoning")
            now = clock()
            if (c or r) and rec.get("t_first_any") is None:
                rec["t_first_any"] = now
            if c and rec.get("t_first_content") is None:
                rec["t_first_content"] = now
            if c:
                text.append(c)
            if r:
                reason_chars += len(r)
    rec["text"] = "".join(text)
    rec["reasoning_chars"] = reason_chars
    rec["usage"] = usage
    return rec


SEND_USAGE = "send --key-file K --req REQ --out OUT [--not-before E]"


def parse_send_args(args):
    """The flags harm_gate.sh passes to send: --key-file, --req, --out (required), --not-before (optional)."""
    opts = {}
    i = 0
    while i < len(args):
        if args[i] in ("--key-file", "--req", "--out", "--not-before") and i + 1 < len(args):
            if args[i] in opts:
                raise SystemExit("send: %s given twice" % args[i])
            opts[args[i]] = args[i + 1]
            i += 2
        else:
            raise SystemExit("usage: harm_req.py %s  (unexpected argument %r)" % (SEND_USAGE, args[i]))
    missing = [k for k in ("--key-file", "--req", "--out") if k not in opts]
    if missing:
        raise SystemExit("usage: harm_req.py %s  (missing %s)" % (SEND_USAGE, ", ".join(missing)))
    return opts


def cmd_send(args):
    opts = parse_send_args(args)
    key_file, req_path, out = opts["--key-file"], opts["--req"], opts["--out"]
    not_before = float(opts["--not-before"]) if "--not-before" in opts else None
    with open(key_file, encoding="utf-8") as f:
        key = json.load(f)["api_key"]
    with open(req_path, "rb") as f:
        body = f.read()
    rec = {"req_path": req_path, "url": server_url()}
    if not_before is not None and time.time() < not_before:
        time.sleep(not_before - time.time())
    rec["t_send"] = time.time()
    req = urllib.request.Request(server_url(), data=body, headers={"Content-Type": "application/json",
                                                                   "Authorization": "Bearer " + key})
    try:
        with urllib.request.urlopen(req, timeout=1800) as resp:
            rec["http_status"] = resp.status
            parse_sse(resp, rec)
    except Exception as e:                      # a failed request is recorded, not hidden
        rec["error"] = repr(e)
        rec.setdefault("text", "")
    rec["t_end"] = time.time()
    if "t_first_content" in rec and rec["t_first_content"] is not None:
        rec["ttft_content_s"] = rec["t_first_content"] - rec["t_send"]
    write_json(out, rec)
    print("sent %s: ttft %s s, %d chars, error %s" % (
        req_path, "%.3f" % rec["ttft_content_s"] if "ttft_content_s" in rec else "-",
        len(rec.get("text", "")), rec.get("error", "no")))
    return 1 if "error" in rec else 0


def cmd_field(args):
    need(args, 2, "field FILE KEY")
    v = read_json(args[0]).get(args[1])
    print("" if v is None else v)


def cmd_sleep_until(args):
    need(args, 2, "sleep-until BASE SECONDS")
    target = float(args[0]) + float(args[1])
    if time.time() < target:
        time.sleep(target - time.time())


def cmd_wait_pass(args):
    need(args, 4, "wait-pass LOG FROM TIMEOUT WANT")
    log, frm, timeout, want = args[0], int(args[1]), float(args[2]), args[3]
    end = time.time() + timeout
    while True:
        try:
            with open(log, encoding="utf-8", errors="replace") as f:
                lines = f.read().splitlines()
        except FileNotFoundError:
            lines = []
        for ln in lines[frm:]:
            m = PASS_RE.search(ln)
            if m and (want == "any" or m.group(4) == want):
                print(ln)
                return 0
        if time.time() >= end:
            print("TIMEOUT waiting for harm pass (want %s) after line %d" % (want, frm))
            return 1
        time.sleep(1)


def median(xs):
    return statistics.median(xs) if xs else None


def fmt(x, nd=3):
    return "-" if x is None else ("%." + str(nd) + "f") % x


def load_text(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except FileNotFoundError:
        return None


def arm_record(d):
    rec = {"dir": d}
    eng = (load_text(os.path.join(d, "engine.txt")) or "").splitlines()
    rec["passes"] = []
    rec["prompts"] = []
    for ln in eng:
        m = PASS_RE.search(ln)
        if m:
            rec["passes"].append({"positions": int(m.group(1)), "flips": int(m.group(2)), "ms": float(m.group(3)),
                                  "abandoned": m.group(4), "snapshot_bytes": int(m.group(5)),
                                  "kv_before": int(m.group(6)), "kv_after": int(m.group(7)), "line": ln})
        m = PROMPT_RE.search(ln)
        if m:
            rec["prompts"].append({"prompt": int(m.group(1)), "reused": int(m.group(2))})
    rec["C"] = read_json(os.path.join(d, "C.json")) if os.path.exists(os.path.join(d, "C.json")) else None
    rec["F"] = read_json(os.path.join(d, "F.json")) if os.path.exists(os.path.join(d, "F.json")) else None
    rec["status"] = (load_text(os.path.join(d, "status.txt")) or "missing").strip()
    return rec


def cmd_summary(args):
    need(args, 1, "summary OUTDIR")
    out = args[0]
    ans = os.path.join(out, "answers")
    os.makedirs(ans, exist_ok=True)
    names = ["N1", "N2", "N3", "H1", "H2", "H3", "R1"]
    recs = {}
    for n in names:
        d = os.path.join(out, "arm_" + n)
        recs[n] = arm_record(d) if os.path.isdir(d) else None
        r = recs[n]
        if r is None:
            continue
        if r["C"] is not None:
            with open(os.path.join(ans, n + "_C.txt"), "w", encoding="utf-8") as f:
                f.write(r["C"].get("text", ""))
        if r["F"] is not None:
            with open(os.path.join(ans, n + "_F.txt"), "w", encoding="utf-8") as f:
                f.write(r["F"].get("text", ""))
    L = []
    js = {"arms": {}}
    L.append("QDH harm gate summary (%s)" % out)
    L.append("")
    for n in names:
        r = recs[n]
        if r is None:
            L.append("%s: no arm directory" % n)
            continue
        C = r["C"] or {}
        F = r["F"] or {}
        pc = r["prompts"][0]["prompt"] if r["prompts"] else None
        fp = r["prompts"][-1] if r["prompts"] else None
        L.append("%s: status %s" % (n, r["status"]))
        L.append("  C: prompt tokens %s (aim 3000-6000: %s), reply chars %d, error %s" % (
            pc, "ok" if pc and 3000 <= pc <= 6000 else "CHECK", len(C.get("text", "")), C.get("error", "no")))
        L.append("  F: ttft (first content) %s s, reply chars %d, error %s" % (
            fmt(F.get("ttft_content_s")), len(F.get("text", "")), F.get("error", "no")))
        if fp:
            L.append("  F prompt tokens %s, reused %s" % (fp["prompt"], fp["reused"]))
        for p in r["passes"]:
            L.append("  harm pass: positions %d, flips %d, %.1f ms, abandoned %s, K/V %d -> %d tokens" % (
                p["positions"], p["flips"], p["ms"], p["abandoned"], p["kv_before"], p["kv_after"]))
        if not r["passes"] and n.startswith("N"):
            L.append("  (no harm pass expected)")
        js["arms"][n] = {"status": r["status"], "c_prompt_tokens": pc, "f_ttft_s": F.get("ttft_content_s"),
                         "f_chars": len(F.get("text", "")), "f_prompt": fp, "passes": r["passes"],
                         "c_text_chars": len(C.get("text", ""))}
    L.append("")
    # check (a): noise floor from N1..N3, then each H arm against them
    Nf = {n: (recs[n]["F"] or {}).get("text") for n in ["N1", "N2", "N3"] if recs[n] is not None and recs[n]["F"] is not None}
    vals = list(Nf.values())
    if vals:
        L.append("noise floor (N arms, F answer): identical pairs %d of %d" % (
            sum(1 for i in range(len(vals)) for j in range(i + 1, len(vals)) if vals[i] == vals[j]),
            len(vals) * (len(vals) - 1) // 2))
        for n, t in Nf.items():
            if t is not None and vals and t != vals[0]:
                k = next((i for i, (a, b) in enumerate(zip(t, vals[0])) if a != b), min(len(t), len(vals[0])))
                L.append("  %s differs from the first N answer at char %d" % (n, k))
    for n in ["H1", "H2", "H3"]:
        r = recs[n]
        if r is None or r["F"] is None:
            continue
        t = r["F"].get("text")
        same = [m for m, v in Nf.items() if v == t]
        ab = [p["abandoned"] for p in r["passes"]]
        L.append("%s: F equal to %s; passes abandoned %s" % (n, ", ".join(same) if same else "NONE (differs from all N)", ab))
    Hl = [recs[n] for n in ["H1", "H2", "H3"] if recs[n] is not None and recs[n]["F"] is not None]
    Nl = [recs[n] for n in ["N1", "N2", "N3"] if recs[n] is not None and recs[n]["F"] is not None]
    th = [r["F"].get("ttft_content_s") for r in Hl if r["F"].get("ttft_content_s") is not None]
    tn = [r["F"].get("ttft_content_s") for r in Nl if r["F"].get("ttft_content_s") is not None]
    mh, mn = median(th), median(tn)
    L.append("")
    L.append("(b) latency: F ttft median H %s s, N %s s, H minus N %s s" % (
        fmt(mh), fmt(mn), fmt(mh - mn if mh is not None and mn is not None else None)))
    abx = [p["ms"] for n in ["H1", "H2", "H3"] if recs[n] is not None for p in recs[n]["passes"] if p["abandoned"] == "yes"]
    L.append("(b) abandoned pass X ms: %s (median %s)" % (
        ", ".join("%.1f" % x for x in abx) if abx else "none", fmt(median(abx), 1)))
    js["latency"] = {"ttft_H_median": mh, "ttft_N_median": mn, "delta": (mh - mn) if (mh is not None and mn is not None) else None,
                     "abandoned_ms": abx}
    # check (c): the next turn after a finished pass
    r = recs["R1"]
    L.append("")
    if r is not None and r["F"] is not None:
        fp = r["prompts"][-1] if r["prompts"] else None
        pc = r["prompts"][0]["prompt"] if r["prompts"] else None
        done = [p for p in r["passes"] if p["abandoned"] == "no"]
        L.append("(c) R1: pass completed (abandoned no) %s" % ("yes" if done else "NO"))
        if fp:
            L.append("(c) R1: F prompt tokens %d, reused %d (%.1f%%); C prompt tokens %s (reuse should be at least this)" % (
                fp["prompt"], fp["reused"], 100.0 * fp["reused"] / max(1, fp["prompt"]), pc))
        same = (Nf.get("N1") == r["F"].get("text"))
        L.append("(c) R1: F answer equal to N1 F answer: %s" % same)
        js["reuse"] = {"f_prompt": fp, "c_prompt": pc, "f_equal_N1": same, "pass_completed": bool(done)}
    else:
        L.append("(c) R1: not run or no F answer")
    txt = "\n".join(L) + "\n"
    with open(os.path.join(out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(txt)
    write_json(os.path.join(out, "summary.json"), js)
    sys.stdout.write(txt)


def cmd_selftest(_args):
    ok = True
    m = PASS_RE.search("strata serve: harm pass: positions 4096, flips 3, 2150.3 ms, abandoned yes, snapshot 123456 bytes, "
                       "K/V 5000 -> 4200 tokens")
    ok &= bool(m) and m.group(4) == "yes" and m.group(2) == "3" and m.group(7) == "4200"
    m = PROMPT_RE.search("strata serve: prompt 4321 tokens = 0 reused + 4321 read in 900 ms (100.0 tok/s)")
    ok &= bool(m) and m.group(1) == "4321" and m.group(2) == "0"
    rec = parse_sse([b'data: {"choices":[{"delta":{"content":"Hi"}}]}', b"",
                     b'data: {"choices":[{"delta":{"content":" there"}}]}',
                     b'data: {"usage":{"prompt_tokens":5}}', b"data: [DONE]"], {}, clock=lambda: 1.0)
    ok &= rec["text"] == "Hi there" and rec["usage"] == {"prompt_tokens": 5}
    print("selftest", "ok" if ok else "FAILED")
    return 0 if ok else 1


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    cmd, args = argv[0], argv[1:]
    table = {"build-c": cmd_build_c, "next": cmd_next, "send": cmd_send, "field": cmd_field,
             "sleep-until": cmd_sleep_until, "wait-pass": cmd_wait_pass, "summary": cmd_summary,
             "selftest": cmd_selftest}
    if cmd not in table:
        print("unknown subcommand: %s" % cmd)
        return 2
    rc = table[cmd](args)
    return rc if isinstance(rc, int) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
