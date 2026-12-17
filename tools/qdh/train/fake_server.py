#!/usr/bin/env python3
"""FAKE ENGINE for the dry run (stdlib only, no GPU): an OpenAI-style streaming stub on 127.0.0.1.

It answers POST /v1/chat/completions with the same SSE shape the real server gives (reasoning_content chunks, content
chunks, a finish_reason, usage.completion_tokens, data: [DONE]) and writes the engine's "N generated in X ms" line to
--log, which unbounded_ask.py reads.  The answers are canned: the question is found by its prompt in --questions, and
whether it is right is a hash of (seed, trial, question id) against a probability that depends on the spec file given
in --spec (or 'none' for host alone).  The token count and the latency are random per question (hash) and scaled by
--time-scale.  THIS IS A STUB: its quality curve (weight near 0.3 is best) is an invented shape to exercise the loop;
it says nothing about the real engine.

Usage: fake_server.py --port P --questions Q.jsonl --spec SPEC|none --seed S --tag T --log LOG [--time-scale 0.0001]
"""
import argparse
import hashlib
import json
import math
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TOK_PER_S = 120.0


def unit_hash(*parts):
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:8], "big") / float(2 ** 64)


def spec_weight(spec_path):
    """The weight of the spec file (its 'weight' line); None for 'none' (host alone)."""
    if spec_path == "none":
        return None
    for line in open(spec_path, encoding="utf-8"):
        t = line.strip()
        if t.startswith("weight "):
            return float(t.split(None, 1)[1])
    return 0.1


def p_correct(weight):
    if weight is None:
        return 0.5
    return 0.45 + 0.4 * math.exp(-((weight - 0.3) / 0.15) ** 2)


def make_handler(questions, weight, seed, tag, log_path, time_scale):
    by_prompt = {q["prompt"].strip(): q for q in questions}
    lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):   # quiet
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            prompt = ""
            for m in body.get("messages", []):
                if m.get("role") == "user":
                    prompt = m.get("content", "")
            q = by_prompt.get(prompt.strip())
            qid = q["id"] if q else "unknown"
            expected = q["answer"] if q else "0"
            right = unit_hash(seed, tag, qid, "right") < p_correct(weight)
            answer = expected if right else str(int(expected) + 1 if expected.isdigit() else "wrong")
            base = 12000.0 + 20000.0 * unit_hash(seed, tag, qid, "len")
            if weight is not None:
                base *= (1.0 - 0.25 * min(1.0, weight / 0.5))
            tokens = int(base)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def send(obj):
                self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode())
                self.wfile.flush()

            t0 = time.time()
            steps = 4
            for i in range(steps):
                send({"choices": [{"delta": {"reasoning_content": "step %d of the working for %s. " % (i + 1, qid)}}]})
                time.sleep(tokens / TOK_PER_S * time_scale / steps)
            text = "Working done.\nANSWER: %s\n" % answer
            send({"choices": [{"delta": {"content": text}}]})
            send({"choices": [{"delta": {}, "finish_reason": "stop"}],
                  "usage": {"completion_tokens": tokens}})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            ms = (time.time() - t0) * 1000.0
            with lock:
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write("[fake] %d generated in %.1f ms (%s)\n" % (tokens, ms, qid))

    return H


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--seed", default="0")
    ap.add_argument("--tag", default="x")
    ap.add_argument("--log", required=True)
    ap.add_argument("--time-scale", type=float, default=0.0001)
    a = ap.parse_args(argv)
    questions = []
    for line in open(a.questions, encoding="utf-8"):
        if line.strip():
            questions.append(json.loads(line))
    weight = spec_weight(a.spec)
    H = make_handler(questions, weight, a.seed, a.tag, a.log, a.time_scale)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    srv.daemon_threads = True
    srv.serve_forever()


if __name__ == "__main__":
    main(sys.argv[1:])
