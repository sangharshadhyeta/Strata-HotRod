"""serve/donor_view.py DonorWatch: the donor's pins and speeds reach the Monitor with no step request in flight.  The real serve()
with MockEngine on port 8130 (the host); a fake donor /metrics on port 8131 whose payload the test changes; the posts go through
the real /v1/monitor/donor route, as the page's own calls do."""
import http.server
import json
import threading
import time
import unittest
import urllib.request
from pathlib import Path

from serve.donor_view import DonorView, DonorWatch
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve

HOST_PORT = 8130
DONOR_PORT = 8131
MAX_CTX = 262144
READING = {"engine": {"max_context": MAX_CTX}, "live": {"state": "reading", "prompt_read": 512, "prefill_tok_s_mean": 300.0},
           "hardware": {"prefill_tok_s_now": 250.0}}
GENERATING = {"engine": {"max_context": MAX_CTX}, "live": {"state": "generating", "tok_s": 17.5, "prompt_tokens": 1000,
                                                          "generated": 20}, "hardware": {"prefill_tok_s_now": 0.0}}
IDLE = {"engine": {"max_context": MAX_CTX}, "live": {"state": "idle"}, "hardware": {}}


class FakeDonor:
    """The donor server's GET /metrics on DONOR_PORT: the payload the test sets."""

    def __init__(self):
        self.payload = IDLE
        fake = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                body = json.dumps(fake.payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", DONOR_PORT), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class DonorWatchRoute(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "Hello.", max_context=16384), tok,
                           ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.svc.donor_model = "deepseek-donor"
        self.httpd = serve(self.svc, port=HOST_PORT)
        self.base = f"http://127.0.0.1:{HOST_PORT}"
        self.donor = FakeDonor()
        self.posts = []
        self.watch = DonorWatch(f"http://127.0.0.1:{DONOR_PORT}", None, self.post, interval_s=0.05)

    def tearDown(self):
        self.watch.stop()
        self.donor.close()
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, body):                          # the host's monitor function: the real route; every post is counted
        self.posts.append(body)
        req = urllib.request.Request(self.base + "/v1/monitor/donor", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.load(r)

    def metrics(self):
        with urllib.request.urlopen(self.base + "/metrics", timeout=10) as r:
            return json.load(r)

    def wait_for(self, check, seconds=8.0):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            m = self.metrics()
            if check(m):
                return m
            time.sleep(0.05)
        self.fail("the Monitor did not show the donor in time")

    def test_idle_reading_generating_idle_on_the_monitor_without_a_step(self):
        self.watch.start()
        self.donor.payload = IDLE
        time.sleep(0.3)
        self.assertEqual([p for p in self.posts if "info" not in p], [])   # idle and nothing changed: no post (the engine facts post once)
        self.assertEqual(self.metrics()["engine"]["donor"]["donor_spans"], [])

        self.donor.payload = READING
        m = self.wait_for(lambda m: m["hardware"].get("donor_read_tok_s", 0) > 0)
        self.assertEqual(m["hardware"]["donor_tok_s"], 0)
        self.assertEqual(m["hardware"]["donor_read_tok_s"], 250.0)
        self.assertTrue(m["engine"]["donor"]["active"])
        self.assertEqual(m["engine"]["donor"]["donor_spans"][-1]["phase"], "read")
        self.assertEqual(m["engine"]["donor"]["ctx"]["tokens"], 512)
        self.assertEqual(m["engine"]["donor"]["ctx"]["max"], MAX_CTX)

        self.donor.payload = GENERATING
        m = self.wait_for(lambda m: m["hardware"].get("donor_tok_s", 0) > 0)
        self.assertEqual(m["hardware"]["donor_tok_s"], 17.5)
        self.assertEqual(m["engine"]["donor"]["donor_spans"][-1]["phase"], "write")
        self.assertEqual(m["engine"]["donor"]["ctx"]["tokens"], 1020)
        self.assertEqual(len(m["engine"]["donor"]["donor_spans"]), 2)       # the read span closed when writing began
        self.assertIsNotNone(m["engine"]["donor"]["donor_spans"][0]["end"])

        self.donor.payload = IDLE
        m = self.wait_for(lambda m: not m["engine"]["donor"]["active"])
        spans = m["engine"]["donor"]["donor_spans"]
        self.assertEqual([s["phase"] for s in spans], ["read", "write"])
        self.assertTrue(all(s["end"] is not None for s in spans))           # both spans closed at idle
        m = self.wait_for(lambda m: m["hardware"].get("donor_tok_s") == 0 and m["hardware"].get("donor_read_tok_s") == 0,
                          seconds=8.0)                                       # the rates are fresh for 3 s only
        self.assertEqual(len(m["engine"]["donor"]["donor_spans"]), 2)
        n = len(self.posts)
        time.sleep(0.4)
        self.assertEqual(len(self.posts), n)       # still idle: no more posts

    def test_the_history_rolls_the_donor_speeds_every_tick_and_a_real_zero_when_idle(self):
        """The waveforms read /metrics history.donor_tok_s and donor_read_tok_s: they fill with the fake donor's values, one per
        tick while it reads or writes, and a real 0 (never null) while it is up and idle."""
        self.donor.payload = GENERATING
        self.watch.start()
        m = self.wait_for(lambda m: m["history"].get("donor_tok_s") and m["history"]["donor_tok_s"][-1] == 17.5)
        time.sleep(2.2)                                  # about two more ticks of the same rate
        h = self.metrics()["history"]["donor_tok_s"]
        self.assertGreaterEqual(sum(1 for x in h if x == 17.5), 3)
        self.assertTrue(all(x is not None for x in h))
        self.donor.payload = READING
        self.wait_for(lambda m: m["history"]["donor_read_tok_s"][-1] == 250.0)
        self.assertEqual(self.metrics()["history"]["donor_tok_s"][-1], 0.0)   # reading: decode is a real 0
        self.donor.payload = IDLE
        m = self.wait_for(lambda m: m["history"]["donor_read_tok_s"][-1] == 0.0 and m["history"]["donor_tok_s"][-1] == 0.0,
                          seconds=10.0)
        h = m["history"]["donor_read_tok_s"]
        self.assertTrue(all(x is not None for x in h))                        # idle and up: 0, not null
        self.assertIn(250.0, h)                                              # the read speed reached the history

    def test_the_donors_own_engine_facts_reach_the_about_page(self):
        """The DeepSeek section's Model and engine rows: the donor's own /metrics engine facts, posted by the watch and shown in
        engine.donor.info; nothing of the host's engine is in them."""
        self.donor.payload = {"engine": {"max_context": 65536, "kv": "q4_0", "expert_slots": 297, "expert_cache_mib": 600,
                                         "version": "0.3.1", "spec": 3, "images": False, "model": "deepseek-v4.1-flash"},
                              "live": {"state": "idle"}, "hardware": {}}
        self.watch.check()
        m = self.metrics()
        info = m["engine"]["donor"]["info"]
        self.assertEqual(info["expert_slots"], 297)
        self.assertEqual(info["max_context"], 65536)
        self.assertEqual(info["version"], "0.3.1")
        self.assertNotIn("donor_tok_s", info)

    def test_a_step_view_and_the_watch_do_not_double_post(self):
        self.donor.payload = GENERATING
        view = DonorView(f"http://127.0.0.1:{DONOR_PORT}", None, self.post, interval_s=0.05)
        self.watch = DonorWatch(f"http://127.0.0.1:{DONOR_PORT}", None, self.post, busy=lambda: view.thread is not None,
                                interval_s=0.05)
        self.addCleanup(view.stop)
        view.start()                               # the step's donor phase: the view owns the pins
        self.watch.start()
        self.wait_for(lambda m: m["engine"]["donor"]["donor_spans"] and m["hardware"].get("donor_tok_s", 0) > 0)
        time.sleep(0.5)
        m = self.metrics()
        self.assertEqual(len(m["engine"]["donor"]["donor_spans"]), 1)      # one write span, not one per poller
        self.assertEqual(self.watch.phase, None)                            # the watch posted nothing while the view ran
        self.assertEqual(len([p for p in self.posts if p.get("active") is True]), 1)

        self.donor.payload = IDLE
        view.stop()
        self.post({"active": False})                # what the step's _pins_off posts
        time.sleep(0.5)
        m = self.metrics()
        spans = m["engine"]["donor"]["donor_spans"]
        self.assertEqual(len(spans), 1)
        self.assertIsNotNone(spans[0]["end"])
        self.assertFalse(m["engine"]["donor"]["active"])


class DonorWatchNeverRaises(unittest.TestCase):
    def test_a_donor_that_does_not_answer_is_skipped(self):
        posts = []
        w = DonorWatch("http://127.0.0.1:9", None, posts.append, interval_s=0.05)
        w.check()                                  # no raise
        self.assertEqual(posts, [])


if __name__ == "__main__":
    unittest.main()
