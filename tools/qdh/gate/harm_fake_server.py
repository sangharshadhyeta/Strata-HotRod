#!/usr/bin/env python3
# Fake OpenAI-compatible streaming server for the harm gate PREFLIGHT (tools/qdh/gate/harm_gate.sh).  Not Strata: no model,
# no GPU, no port 8095.  Written 15 Dec.  Run as `python3 -I harm_fake_server.py --portfile PATH` with the bearer key in the
# environment variable HARM_FAKE_KEY (not on the command line).  It binds 127.0.0.1 on a free port (0) and writes the port
# number to PATH, then serves until it is killed.
#   POST /v1/chat/completions   must carry "Authorization: Bearer <HARM_FAKE_KEY>" (else 401); body needs "stream": true.
#   The reply is streamed as SSE "data:" lines: reasoning_content deltas, then content deltas, then one final event with
#   "usage" and "timings" (prompt_n, cache_n, predicted_n, ...), then "data: [DONE]".  The reply is a fixed function of the
#   request, so the same request always gets the same text (greedy-like).
import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def reply_words(messages):
    n_chars = sum(len(str(m.get("content", ""))) for m in messages)
    head = "fake reply from the harm preflight server: %d messages, %d characters in the prompt." % (len(messages), n_chars)
    return head.split(" ")


def make_handler(key):
    class Handler(BaseHTTPRequestHandler):
        server_version = "harm-fake/1"

        def log_message(self, fmt, *args):          # quiet: the preflight reads its own records, not this log
            pass

        def _json(self, code, obj):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self._json(404, {"error": "no such path"})
            if self.headers.get("Authorization") != "Bearer " + key:
                return self._json(401, {"error": "missing or wrong Authorization bearer key"})
            n = int(self.headers.get("Content-Length") or 0)
            try:
                req = json.loads(self.rfile.read(n).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                return self._json(400, {"error": "body is not JSON"})
            if req.get("stream") is not True or not isinstance(req.get("messages"), list):
                return self._json(400, {"error": "need stream true and a messages list"})
            msgs = req["messages"]
            prompt_tokens = max(1, sum(len(str(m.get("content", ""))) for m in msgs) // 4)
            words = reply_words(msgs)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            def event(obj):
                self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode("utf-8"))
                self.wfile.flush()

            base = {"object": "chat.completion.chunk", "model": "harm-fake"}
            event(dict(base, choices=[{"index": 0, "delta": {"role": "assistant", "reasoning_content": "thinking. "}}]))
            event(dict(base, choices=[{"index": 0, "delta": {"reasoning_content": "still thinking. "}}]))
            for i, w in enumerate(words):
                piece = (w if i == 0 else " " + w)
                event(dict(base, choices=[{"index": 0, "delta": {"content": piece}}]))
            pred = len(words)
            final = dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}])
            final["usage"] = {"prompt_tokens": prompt_tokens, "completion_tokens": pred, "total_tokens": prompt_tokens + pred}
            final["timings"] = {"prompt_n": prompt_tokens, "prompt_ms": 1.0, "cache_n": 0, "predicted_n": pred,
                                "predicted_ms": 1.0}
            event(final)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


def main(argv):
    ap = argparse.ArgumentParser(description="fake OpenAI-compatible streaming server (harm gate preflight)")
    ap.add_argument("--port", type=int, default=0, help="0 = a free port chosen by the OS")
    ap.add_argument("--portfile", required=True, help="the bound port is written here")
    a = ap.parse_args(argv)
    key = os.environ.get("HARM_FAKE_KEY", "")
    if not key:
        print("HARM_FAKE_KEY is not set", file=sys.stderr)
        return 2
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(key))
    tmp = a.portfile + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(str(srv.server_address[1]) + "\n")
    os.replace(tmp, a.portfile)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
