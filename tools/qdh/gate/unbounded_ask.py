#!/usr/bin/env python3
"""Streaming client for the UNBOUNDED QDH arms (stdlib only; research_run.py is not used).

One arm = one process: the questions run one at a time, in file order.  Per question:
  - one streaming request (POST /v1/chat/completions, stream=true, max_tokens = --max-tokens);
  - every reasoning_content delta is appended to res_<arm>_<id>.reasoning.txt and every content delta to
    res_<arm>_<id>.content.txt, flushed at least every FLUSH_S seconds, so a stop keeps what was streamed;
  - a per-question wall-clock limit (--per-question-s); at the limit the socket is shut down and closed.  Closing the
    connection is how the server learns the client has gone: serve/server.py (Strata-apichat, the tree 8095 runs)
    sets cancel on a failed SSE write (serve/server.py:7309 OSError -> cancel.set()), and the engine loop sends STOP
    to the engine on the cancel flag (serve/server.py:1412-1416).  The engine then prints its "N generated in" line,
    which is polled here (--end-wait-s) and recorded as engine_generated;
  - a progress line every --progress-s seconds (default 60): elapsed, streamed reasoning/content characters, the
    engine's own "thinking: N of max M" count (exact, read from the server's stdout after this question started), and
    an estimate chars/3.5 labelled as an estimate;
  - the result file res_<arm>.json ({"questions": [...]}, the reader's format) is rewritten atomically after EACH question.
A question the arm cap (--arm-s, total for the arm) would cut is cut at that cap; questions after the cap are NOT RUN.

Usage: python3 -I unbounded_ask.py --url URL --api-key KEY --questions Q.jsonl --arm NAME --out res_NAME.json
         --max-tokens N --per-question-s S --arm-s S --timeout S --engine-out lan_server.out --engine-log lan_server.log
         [--not-run-reason TEXT]   (writes NOT RUN rows for every question and makes no request)
"""
import argparse
import http.client
import json
import os
import re
import socket
import sys
import threading
import time
from urllib.parse import urlsplit

FLUSH_S = 3.0
CHARS_PER_TOKEN = 3.5            # estimate only (labelled "est" in every output that uses it)
GEN_RE = re.compile(r"(\d+) generated in ([\d.]+) ms")
THINK_RE = re.compile(r"thinking: (\d+) of max (\d+) tokens")


def stamp(msg):
    print("[%s] %s" % (time.strftime("%F %T"), msg), flush=True)


def engine_thinking_since(path, offset):
    """The last 'thinking: N of max M' line written to the server's stdout after byte OFFSET (None when none)."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            f.seek(max(offset, size - 65536, 0))
            tail = f.read().decode("utf-8", "replace")
    except OSError:
        return None
    last = None
    for line in tail.splitlines():
        m = THINK_RE.search(line)
        if m:
            last = (int(m.group(1)), int(m.group(2)))
    return last


def engine_generated_since(path, offset):
    """Engine 'N generated in ...' counts written to the server log after byte OFFSET, as a list of ints."""
    out = []
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            for line in f.read().decode("utf-8", "replace").splitlines():
                m = GEN_RE.search(line)
                if m:
                    out.append(int(m.group(1)))
    except OSError:
        pass
    return out


def engine_lines_since(path, offset, needle):
    """Lines of the server log written after byte OFFSET that contain NEEDLE (the engine's counter lines)."""
    out = []
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            for line in f.read().decode("utf-8", "replace").splitlines():
                if needle in line:
                    out.append(line.strip())
    except OSError:
        pass
    return out


def size_of(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def write_json_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def not_run_row(q, reason, elapsed=None):
    row = {"id": q["id"], "q": q.get("q"), "finish_reason": "not_run", "status": "NOT RUN", "error": reason,
           "completion_tokens": None, "reasoning_content": "", "content": "", "reasoning_chars": 0}
    if elapsed is not None:
        row["arm_elapsed_s"] = round(elapsed, 1)
    return row


def ask_one(args, q, arm, arm_left, limit_reason, res_dir, logn_gen, body_extra):
    rid = q["id"]
    rpath = os.path.join(res_dir, "res_%s_%s.reasoning.txt" % (arm, rid))
    cpath = os.path.join(res_dir, "res_%s_%s.content.txt" % (arm, rid))
    rf = open(rpath, "w", encoding="utf-8")
    cf = open(cpath, "w", encoding="utf-8")
    url = urlsplit(args.url)
    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = "Bearer " + args.api_key
    body = {"messages": [{"role": "user", "content": q["prompt"]}], "temperature": 0,
            "max_tokens": args.max_tokens, "stream": True}
    st = {"rchars": 0, "cchars": 0, "chunks": 0, "got_finish": False, "finish": None, "usage": None,
          "timings": None, "timed_out": False, "done": False, "error": None, "ttft": None,
          "reason": [], "content": []}
    t0 = time.monotonic()
    eng_off = size_of(args.engine_out)
    deadline_s = min(args.per_question_s, arm_left)
    limit_label = "per-question limit" if args.per_question_s <= arm_left else "arm cap"
    conn = http.client.HTTPConnection(url.hostname, url.port or 80, timeout=args.timeout)
    timer = None
    held = {"sock": None}
    stop_prog = threading.Event()

    def on_timeout():
        if not st["done"]:
            st["timed_out"] = True
            s = held.get("sock")          # not conn.sock: http.client drops it once a streamed response takes the socket
            if s is not None:
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def progress():
        while not stop_prog.wait(args.progress_s):
            el = time.monotonic() - t0
            eng = engine_thinking_since(args.engine_out, eng_off)
            eng_s = ("engine thinking %d of max %d (exact)" % eng) if eng else "engine count not seen yet"
            est = (st["rchars"] + st["cchars"]) / CHARS_PER_TOKEN
            stamp("  %s %s: %.0f s, reasoning %d chars, content %d chars, %d chunks, ~%d tokens (est chars/%.1f), %s"
                  % (arm, rid, el, st["rchars"], st["cchars"], st["chunks"], est, CHARS_PER_TOKEN, eng_s))

    th = threading.Thread(target=progress, daemon=True)
    th.start()
    row = {"id": rid, "q": q.get("q"), "max_tokens": args.max_tokens, "limit_s": round(deadline_s, 1),
           "limit_reason": limit_reason, "finish_reason": None, "status": None, "error": None,
           "completion_tokens": None, "timings": None}
    try:
        conn.request("POST", (url.path or "") + "/v1/chat/completions", body=json.dumps(body).encode(), headers=headers)
        timer = threading.Timer(max(1.0, deadline_s - (time.monotonic() - t0)), on_timeout)
        timer.daemon = True
        held["sock"] = conn.sock
        timer.start()
        resp = conn.getresponse()
        if resp.status != 200:
            st["error"] = "HTTP %d: %s" % (resp.status, resp.read(800).decode("utf-8", "replace"))
        else:
            last_flush = time.monotonic()
            for raw in resp:
                if time.monotonic() - t0 >= deadline_s:      # second guard, in the reading thread itself
                    st["timed_out"] = True
                    break
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                ev = json.loads(line[5:])
                if isinstance(ev.get("usage"), dict):
                    st["usage"] = ev["usage"]
                if isinstance(ev.get("timings"), dict):
                    st["timings"] = ev["timings"]
                for ch in ev.get("choices", []):
                    d = ch.get("delta") or {}
                    think, text = d.get("reasoning_content") or "", d.get("content") or ""
                    if ch.get("finish_reason"):
                        st["got_finish"], st["finish"] = True, ch["finish_reason"]
                    if (think or text) and st["ttft"] is None:
                        st["ttft"] = round(time.monotonic() - t0, 3)
                    if think:
                        rf.write(think)
                        st["reason"].append(think)
                        st["rchars"] += len(think)
                    if text:
                        cf.write(text)
                        st["content"].append(text)
                        st["cchars"] += len(text)
                    st["chunks"] += 1
                if time.monotonic() - last_flush >= FLUSH_S:
                    rf.flush(); cf.flush(); last_flush = time.monotonic()
    except Exception as e:  # noqa: BLE001 - a broken stream (the timeout shutdown too) is recorded, not raised
        if not st["timed_out"]:
            st["error"] = repr(e)
    finally:
        st["done"] = True
        if timer is not None:
            timer.cancel()
        stop_prog.set()
        rf.flush(); cf.flush()
        rf.close(); cf.close()
        conn.close()                       # closing the connection is the cancel: the server stops the engine
    wall = time.monotonic() - t0
    if st["got_finish"]:
        status = "DONE"
    elif st["timed_out"]:
        status = "TIMEOUT"
    else:
        status = "ERROR"
    # the engine's own end line for this request (exact generated count); after a cancel it can take a moment
    gen, seen_after = [], None
    if status == "TIMEOUT" or st["error"] is None:
        waited = 0.0
        while True:
            gen = engine_generated_since(args.engine_log, logn_gen)
            if gen or waited >= args.end_wait_s:
                seen_after = waited if gen else None
                break
            time.sleep(1.0)
            waited += 1.0
    eng_last = engine_thinking_since(args.engine_out, eng_off)
    row.update({
        "status": status,
        "finish_reason": "TIMEOUT" if status == "TIMEOUT" else (st["finish"] or status),
        "error": st["error"],
        "completion_tokens": (st["usage"] or {}).get("completion_tokens"),
        "engine_generated": gen[-1] if gen else None,
        "engine_end_seen_after_s": seen_after,
        "engine_thinking_last": ("%d of max %d" % eng_last) if eng_last else None,
        "wall_s": round(wall, 2),
        "ttft_s": st["ttft"],
        "timings": st["timings"],
        "reasoning_chars": st["rchars"],
        "content_chars": st["cchars"],
        "reasoning_content": "".join(st["reason"]),
        "content": "".join(st["content"]),
        "reasoning_file": os.path.basename(rpath),
        "content_file": os.path.basename(cpath),
    })
    if status == "ERROR" and not row["error"]:
        row["error"] = "stream ended without a finish_reason"
    # the engine's pool counters (cumulative since the pool opened) as they stand after this question: the hit rates
    # per question are the difference between two lines
    pool_lines = engine_lines_since(args.engine_log, logn_gen, "strata qdh pool")
    row["pool_counters_last"] = pool_lines[-1] if pool_lines else None
    if args.counters_out and pool_lines:
        with open(args.counters_out, "a", encoding="utf-8") as cf:
            cf.write("%s\t%s\t%s\n" % (rid, arm, pool_lines[-1]))
    return row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8095")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--questions", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out", required=True, help="res_<arm>.json (the reader's input)")
    ap.add_argument("--max-tokens", type=int, default=200000)
    ap.add_argument("--per-question-s", type=float, default=600.0)
    ap.add_argument("--arm-s", type=float, default=10800.0)
    ap.add_argument("--timeout", type=float, default=14400.0, help="socket timeout per read (4 h)")
    ap.add_argument("--progress-s", type=float, default=60.0)
    ap.add_argument("--end-wait-s", type=float, default=120.0)
    ap.add_argument("--engine-out", required=True, help="the server's stdout (lan_server.out): 'thinking: N of max M'")
    ap.add_argument("--engine-log", required=True, help="the server's log (lan_server.log): 'N generated in'")
    ap.add_argument("--not-run-reason", default="")
    ap.add_argument("--counters-out", default="", help="append 'id arm <last strata qdh pool line>' after each question")
    args = ap.parse_args(argv)

    qs = []
    for line in open(args.questions, encoding="utf-8"):
        if line.strip():
            qs.append(json.loads(line))
    res_dir = os.path.dirname(os.path.abspath(args.out))
    rows = []
    if args.not_run_reason:
        rows = [not_run_row(q, args.not_run_reason) for q in qs]
        write_json_atomic(args.out, {"arm": args.arm, "questions": rows})
        stamp("arm %s: NOT RUN (%s); %s written" % (args.arm, args.not_run_reason, args.out))
        return 0

    arm_t0 = time.monotonic()
    for q in qs:
        elapsed = time.monotonic() - arm_t0
        left = args.arm_s - elapsed
        if left <= 0:
            rows.append(not_run_row(q, "NOT RUN: the %d s arm cap was reached before this question" % args.arm_s, elapsed))
            stamp("arm %s %s: NOT RUN (arm cap reached after %.0f s)" % (args.arm, q["id"], elapsed))
        else:
            limit_reason = "per-question limit" if args.per_question_s <= left else "arm cap"
            stamp("arm %s %s: start (limit %.0f s, %s; arm elapsed %.0f s)"
                  % (args.arm, q["id"], min(args.per_question_s, left), limit_reason, elapsed))
            logn = size_of(args.engine_log)
            row = ask_one(args, q, args.arm, left, limit_reason, res_dir, logn, None)
            rows.append(row)
            stamp("arm %s %s: %s finish=%s wall=%.0f s reasoning=%d chars content=%d chars engine_generated=%s"
                  % (args.arm, q["id"], row["status"], row["finish_reason"], row["wall_s"], row["reasoning_chars"],
                     row["content_chars"], row.get("engine_generated")))
        write_json_atomic(args.out, {"arm": args.arm, "url": args.url, "max_tokens": args.max_tokens,
                                     "per_question_s": args.per_question_s, "arm_s": args.arm_s,
                                     "questions": rows})
    stamp("arm %s finished: %d questions, arm elapsed %.0f s -> %s"
          % (args.arm, len(rows), time.monotonic() - arm_t0, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
