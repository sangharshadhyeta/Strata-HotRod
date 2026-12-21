"""The front end with fakes: a fake Qwen (in-process, port 8141), a fake donor (its own process, port 8142, started by
fake_launcher.py), the front on port 8140.  Every event goes to one log and the test checks the order.  Ports 8140-8149 only."""
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ORCH = os.path.dirname(HERE)
sys.path.insert(0, ORCH)
import front  # noqa: E402

QWEN_PORT, DONOR_PORT, FRONT_PORT = 8141, 8142, 8140
KEY = "test-key"
MEM = {"MemTotal": 31672, "MemAvailable": 27000}


class FakeTrigger:
    """Fires at the fire_at-th text event (0: never)."""

    def __init__(self, fire_at):
        self.fire_at, self.n, self.fired, self.rows, self.ok = fire_at, 0, None, [], True

    def add(self, t, s):
        self.n += 1
        if self.fire_at and self.n == self.fire_at:
            self.fired = self.n
            return True
        return False

    def final(self):
        return False


class World:
    def __init__(self, tmp):
        self.tmp = tmp
        self.log = os.path.join(tmp, "events.log")
        self.info_qwen = os.path.join(tmp, "lan_server.info")
        self.info_donor = os.path.join(tmp, "donor_server.info")
        self.records = os.path.join(tmp, "records")
        self.launch_log = os.path.join(tmp, "launch.log")
        self.loaded = True
        self.unload_fail = False
        self.launch_fail = False
        self.fire_at = 3
        with open(self.info_qwen, "w") as f:
            json.dump({"api_key": KEY}, f)

    def events(self):
        if not os.path.exists(self.log):
            return []
        with open(self.log, encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]

    def event(self, who, name):
        with open(self.log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.time(), "who": who, "event": name}) + "\n")

    def names(self):
        return [e["who"] + ":" + e["event"] for e in self.events()]

    def chats(self, who):
        return [json.loads(e["event"][5:]) for e in self.events() if e["who"] == who and e["event"].startswith("chat:")]

    def config(self):
        env = {"SROOT": "x", "CFG": "x", "EXE": "x", "MAX_CONTEXT": "1", "CFG_EXTRA": "{}", "EXTRA_ARGS": "",
               "EXTRA_ENV": "A=1", "FAKE_INFO": self.info_donor, "FAKE_DONOR_PORT": str(DONOR_PORT), "FAKE_LOG": self.log}
        if self.launch_fail:
            env["FAKE_LAUNCH_FAIL"] = "1"
        return {
            "front": {"host": "127.0.0.1", "port": FRONT_PORT},
            "qwen": {"url": f"http://127.0.0.1:{QWEN_PORT}", "info_file": self.info_qwen, "host_model": "q"},
            "donor": {"model": "DeepSeek-V4.1-Flash", "url": f"http://127.0.0.1:{DONOR_PORT}",
                      "info_file": self.info_donor, "health_model": "deepseek-v4.1-flash",
                      "launch": {"python": sys.executable, "launcher": os.path.join(HERE, "fake_launcher.py"),
                                 "log": self.launch_log, "env": env}},
            "step": {"cap": 700, "win": 32, "host_max_tokens": 8000, "nomic_url": "http://127.0.0.1:1/none",
                     "trigger_thresholds": os.path.join(ORCH, "trigger_th.json")},
            "donor_sampling": {"temperature": 1.0, "top_p": 0.95, "min_p": 0.05},
            "record_dir": self.records,
            "footprints": os.path.join(ORCH, "footprints.json"),
            "web_dir": os.path.join(ORCH, "web"),
        }


def qwen_handler(world):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path.startswith("/health"):
                return self._json({"loaded": world.loaded, "model": "q"})
            if self.path.startswith("/metrics"):
                return self._json({"engine": {"model": "q"}, "hardware": {"tok_s": 80.0}})
            if self.path.startswith("/api/ping"):
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", "4")
                self.end_headers()
                self.wfile.write(b"pong")
                return
            self._json({"error": "no"}, 404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n else b""
            if self.path.startswith("/unload"):
                if world.unload_fail:
                    return self._json({"error": "busy"}, 500)
                world.loaded = False
                world.event("qwen", "unload")
                return self._json({"ok": True})
            body = json.loads(raw or b"{}")
            if not world.loaded:
                world.loaded = True
                world.event("qwen", "reload")
            prefix = body.get("strata_assistant_prefix")
            world.event("qwen", "chat:" + json.dumps({"prefix": prefix, "max_tokens": body.get("max_tokens"),
                                                      "stream": body.get("stream")}))
            words = [f"C{i} " for i in range(5)] if prefix else [f"Q{i} " for i in range(5)]
            if not body.get("stream"):
                return self._json({"object": "chat.completion", "model": "q",
                                   "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(words)},
                                                "finish_reason": "stop"}]})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for w in words:
                    self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": w}, "finish_reason": None}]}).encode() + b"\n\n")
                    self.wfile.flush()
                self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except OSError:
                world.event("qwen", "stream_closed_by_front")
    return H


class FrontTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = World(tempfile.mkdtemp(prefix="orch_test_"))
        cls.qwen = ThreadingHTTPServer(("127.0.0.1", QWEN_PORT), qwen_handler(cls.world))
        threading.Thread(target=cls.qwen.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.qwen.shutdown()
        cls.qwen.server_close()

    def setUp(self):
        self.world.loaded, self.world.unload_fail, self.world.launch_fail = True, False, False
        self.world.fire_at = 3
        if os.path.exists(self.world.log):
            os.remove(self.world.log)
        self._stop_donor()
        self._start_front()

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        self._stop_donor()

    def _start_front(self):
        fire_at = self.world.fire_at
        srv = front.serve(self.world.config(), trigger_factory=lambda: FakeTrigger(fire_at),
                          host="127.0.0.1", port=FRONT_PORT)
        srv.front.meminfo = lambda: dict(MEM)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.srv = srv

    def _restart_front(self):
        self.srv.shutdown()
        self.srv.server_close()
        self._start_front()

    def _stop_donor(self):
        if os.path.exists(self.world.info_donor):
            try:
                with open(self.world.info_donor, encoding="utf-8") as f:
                    os.kill(json.load(f)["pid"], 15)
            except (OSError, ValueError):
                pass
            time.sleep(0.3)
            os.remove(self.world.info_donor)

    def _post(self, body, headers=None, path="/v1/chat/completions"):
        h = {"Content-Type": "application/json", "Authorization": "Bearer " + KEY}
        h.update(headers or {})
        req = urllib.request.Request(f"http://127.0.0.1:{FRONT_PORT}{path}", data=json.dumps(body).encode(),
                                     headers=h, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8", "replace")

    @staticmethod
    def _sse(raw):
        out, errors = [], []
        for line in raw.splitlines():
            if not line.startswith("data:") or line.strip() == "data: [DONE]":
                continue
            obj = json.loads(line[5:])
            if "error" in obj:
                errors.append(obj["error"]["message"])
                continue
            for c in obj.get("choices") or []:
                out.append((c.get("delta") or {}).get("content", ""))
        return "".join(out), errors

    def _records(self):
        d = self.world.records
        out = []
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            with open(os.path.join(d, f), encoding="utf-8") as fh:
                out.append(json.load(fh))
        return out

    def _user(self, text, stream=True):
        return {"model": "q", "stream": stream, "messages": [{"role": "user", "content": text}]}

    def test_auto_without_trigger_is_plain_qwen(self):
        self.world.fire_at = 0
        self._restart_front()
        status, raw = self._post(self._user("hi"))
        self.assertEqual(status, 200)
        text, errs = self._sse(raw)
        self.assertEqual(text, "Q0 Q1 Q2 Q3 Q4 ")
        self.assertEqual(errs, [])
        names = self.world.names()
        self.assertFalse(any(n.startswith("donor:") for n in names), names)
        self.assertNotIn("qwen:unload", names)
        self.assertEqual(self._records()[-1]["outcome"], "qwen_only")

    def test_auto_handoff_order_and_stitch(self):
        status, raw = self._post(self._user("d103"))
        self.assertEqual(status, 200)
        text, errs = self._sse(raw)
        self.assertEqual(errs, [])
        self.assertEqual(text, "Q0 Q1 Q2 " + "D0 D1 D2 D3 " + "C0 C1 C2 C3 C4 ")
        names = self.world.names()
        i_unload, i_up = names.index("qwen:unload"), names.index("donor:up")
        self.assertLess(i_unload, i_up)
        self.assertEqual(self.world.chats("donor")[0]["prefix"], "Q0 Q1 Q2 ")
        self.assertEqual(self.world.chats("donor")[0]["max_tokens"], 700)
        self.assertLess(i_up, names.index("donor:term"))
        self.assertLess(names.index("donor:term"), names.index("qwen:reload"))
        self.assertEqual(self.world.chats("qwen")[-1]["prefix"], "Q0 Q1 Q2 D0 D1 D2 D3 ")
        rec = self._records()[-1]
        self.assertEqual(rec["outcome"], "handoff")
        self.assertEqual([d["action"] for d in rec["decisions"]], ["nothing", "evict_qwen", "start_donor", "nothing"])
        self.assertIsNone(rec["error"])

    def test_stream_false_plain_and_handoff(self):
        self.world.fire_at = 0
        self._restart_front()
        status, raw = self._post(self._user("hi", stream=False))
        obj = json.loads(raw)
        self.assertEqual(obj["object"], "chat.completion")
        self.assertEqual(obj["choices"][0]["message"]["content"], "Q0 Q1 Q2 Q3 Q4 ")
        self.assertEqual(obj["choices"][0]["finish_reason"], "stop")
        self.world.fire_at = 3
        self._restart_front()
        status, raw = self._post(self._user("d103", stream=False))
        obj = json.loads(raw)
        self.assertEqual(obj["choices"][0]["message"]["content"], "Q0 Q1 Q2 D0 D1 D2 D3 C0 C1 C2 C3 C4 ")

    def test_header_qwen_never_hands_off(self):
        status, raw = self._post(self._user("x"), headers={"X-Strata-Mode": "qwen"})
        text, _ = self._sse(raw)
        self.assertEqual(text, "Q0 Q1 Q2 Q3 Q4 ")
        self.assertFalse(any(n.startswith("donor:") for n in self.world.names()))

    def test_header_donor_only(self):
        status, raw = self._post(self._user("17 times 23?"), headers={"X-Strata-Mode": "donor"})
        self.assertEqual(status, 200)
        text, errs = self._sse(raw)
        self.assertEqual(text, "D0 D1 D2 D3 ")
        names = self.world.names()
        self.assertLess(names.index("qwen:unload"), names.index("donor:up"))
        self.assertIsNone(self.world.chats("donor")[0]["prefix"])
        self.assertNotIn("donor:term", names)
        self.assertTrue(os.path.exists(self.world.info_donor))

    def test_invalid_header_is_400(self):
        status, raw = self._post({"model": "q", "messages": []}, headers={"X-Strata-Mode": "fast"})
        self.assertEqual(status, 400)
        self.assertIn("X-Strata-Mode", raw)

    def test_donor_start_failure_reloads_qwen_and_reports(self):
        self.world.launch_fail = True
        self._restart_front()
        status, raw = self._post(self._user("d103"))
        text, errs = self._sse(raw)
        self.assertEqual(len(errs), 1, raw[:300])
        names = self.world.names()
        self.assertIn("qwen:unload", names)
        self.assertNotIn("donor:up", names)
        self.assertIn("qwen:reload", names)
        self.assertIsNotNone(self._records()[-1]["error"])

    def test_qwen_unload_failure_starts_no_donor(self):
        self.world.unload_fail = True
        self._restart_front()
        status, raw = self._post(self._user("d103"))
        text, errs = self._sse(raw)
        self.assertEqual(len(errs), 1)
        self.assertNotIn("donor:up", self.world.names())

    def test_donor_history_is_sampled_every_second_and_never_none(self):
        fr = self.srv.front
        readings = [{"decode": 3.8, "read": 0.0}] * 5
        fr._read_donor = lambda: readings.pop(0) if readings else None
        for _ in range(5):
            fr.sample_donor()
        for _ in range(3):
            fr.sample_donor()
        req = urllib.request.Request(f"http://127.0.0.1:{FRONT_PORT}/metrics", headers={"Authorization": "Bearer " + KEY})
        with urllib.request.urlopen(req, timeout=10) as r:
            m = json.loads(r.read())
        dec = m["history"]["donor_tok_s"]
        self.assertEqual(len(dec), 60)
        self.assertEqual(dec[-8:], [3.8] * 5 + [0.0] * 3)
        self.assertTrue(all(isinstance(x, float) for x in dec))
        self.assertEqual(m["history"]["donor_read_tok_s"], [0.0] * 60)
        self.assertEqual(m["hardware"]["donor_tok_s"], 0.0)

    def test_proxy_passthrough_health_and_metrics_merge(self):
        req = urllib.request.Request(f"http://127.0.0.1:{FRONT_PORT}/api/ping", headers={"Authorization": "Bearer " + KEY})
        with urllib.request.urlopen(req, timeout=10) as r:
            self.assertEqual(r.read(), b"pong")
        with urllib.request.urlopen(f"http://127.0.0.1:{FRONT_PORT}/health", timeout=10) as r:
            self.assertEqual(json.loads(r.read())["donor_model"], "DeepSeek-V4.1-Flash")
        req = urllib.request.Request(f"http://127.0.0.1:{FRONT_PORT}/metrics", headers={"Authorization": "Bearer " + KEY})
        with urllib.request.urlopen(req, timeout=10) as r:
            m = json.loads(r.read())
        self.assertEqual(m["engine"]["donor"]["model"], "DeepSeek-V4.1-Flash")
        self.assertFalse(m["engine"]["donor"]["up"])
        self.assertIn("donor_tok_s", m["hardware"])


if __name__ == "__main__":
    unittest.main()
