"""Test double for the donor server (a separate process, so the front can stop it by pid). Ports 8140-8149 only."""
import json, os, signal, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT, LOG = int(sys.argv[1]), sys.argv[2]


def event(name):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": time.time(), "who": "donor", "event": name}) + "\n")


def on_term(sig, frm):
    event("term")
    os._exit(0)


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path.startswith("/health"):
            return self._json({"model": "deepseek-v4.1-flash", "ok": True})
        if self.path.startswith("/metrics"):
            return self._json({"live": {"state": "idle"}, "hardware": {}, "engine": {"max_context": 65536}})
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        event("chat:" + json.dumps({"prefix": body.get("strata_assistant_prefix"), "max_tokens": body.get("max_tokens"),
                                    "temperature": body.get("temperature")}))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        for i in range(int(os.environ.get("FAKE_DONOR_TOKENS", "4"))):
            d = {"content": f"D{i} "}
            self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": d, "finish_reason": None}]}).encode() + b"\n\n")
            self.wfile.flush()
        self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, on_term)
    event("up")
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
