"""serve/donor_view.py: the donor's readings reach the Monitor through the real /v1/monitor/donor route (an ephemeral-port server,
MockEngine); only the donor side is a fake HTTP /metrics."""
import http.server
import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve import sequential as S
from serve.donor_view import DonorView
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve

MAX_CTX = 262144
READING = {"engine": {"max_context": MAX_CTX}, "live": {"state": "reading", "prompt_read": 512, "prefill_tok_s_mean": 300.0},
           "hardware": {"prefill_tok_s_now": 250.0}}
GENERATING = {"engine": {"max_context": MAX_CTX}, "live": {"state": "generating", "tok_s": 17.5, "prompt_tokens": 1000,
                                                          "generated": 20}, "hardware": {"prefill_tok_s_now": 0.0}}
IDLE = {"engine": {"max_context": MAX_CTX}, "live": {"state": "idle"}, "hardware": {}}


class FakeDonorMetrics:
    """The donor server's GET /metrics only: the payload the test sets."""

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

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class DonorViewRoute(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "Hello.", max_context=16384), tok,
                           ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.svc.donor_model = "deepseek-donor"
        self.httpd = serve(self.svc, port=0)                      # an ephemeral port: no fixed one shared with other servers
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.donor = FakeDonorMetrics()
        self.view = DonorView(self.donor.url, None, self.post, interval_s=0.05)

    def tearDown(self):
        self.view.stop()
        self.donor.close()
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, body):                          # the host's monitor function: the real route, as the page's own calls
        req = urllib.request.Request(self.base + "/v1/monitor/donor", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.load(r)

    def metrics(self):
        with urllib.request.urlopen(self.base + "/metrics", timeout=10) as r:
            return json.load(r)

    def wait_for(self, check, seconds=6.0):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            m = self.metrics()
            if check(m):
                return m
            time.sleep(0.1)
        self.fail("the Monitor did not show the donor in time")

    def test_reading_then_writing_is_on_the_monitor(self):
        self.donor.payload = READING
        self.view.poll(READING)
        m = self.wait_for(lambda m: m["hardware"].get("donor_read_tok_s", 0) > 0)
        self.assertEqual(m["hardware"]["donor_tok_s"], 0)
        self.assertEqual(m["hardware"]["donor_read_tok_s"], 250.0)
        self.assertTrue(m["engine"]["donor"]["active"])
        self.assertEqual(m["engine"]["donor"]["donor_spans"][-1]["phase"], "read")
        self.assertEqual(m["engine"]["donor"]["ctx"]["tokens"], 512)
        self.assertEqual(m["engine"]["donor"]["ctx"]["max"], MAX_CTX)
        self.view.poll(GENERATING)
        m = self.wait_for(lambda m: m["hardware"].get("donor_tok_s", 0) > 0)
        self.assertEqual(m["hardware"]["donor_tok_s"], 17.5)
        self.assertEqual(m["engine"]["donor"]["donor_spans"][-1]["phase"], "write")
        self.assertEqual(m["engine"]["donor"]["ctx"]["tokens"], 1020)
        self.assertEqual(len(m["engine"]["donor"]["donor_spans"]), 2)    # the read pin closed when writing began

    def test_idle_keeps_last_context_and_speed_then_zero_after_three_seconds(self):
        self.view.poll(GENERATING)
        self.wait_for(lambda m: m["hardware"].get("donor_tok_s", 0) > 0)
        self.view.poll(IDLE)                                   # an idle donor posts nothing: the context stays
        m = self.metrics()
        self.assertEqual(m["engine"]["donor"]["ctx"]["tokens"], 1020)
        m = self.wait_for(lambda m: m["hardware"].get("donor_tok_s") == 0, seconds=8.0)   # the rate is fresh for 3 s only
        self.assertEqual(m["engine"]["donor"]["ctx"]["tokens"], 1020)

    def test_thread_polls_the_donor_and_pins_go_off_at_stop(self):
        self.donor.payload = GENERATING
        self.view.start()
        m = self.wait_for(lambda m: m["engine"]["donor"]["donor_spans"] and m["hardware"].get("donor_tok_s", 0) > 0)
        self.assertEqual(m["engine"]["donor"]["donor_spans"][-1]["phase"], "write")
        self.view.stop()
        self.assertIsNone(self.view.thread)
        self.post({"active": False})                           # what Sequential._pins_off posts
        m = self.metrics()
        self.assertFalse(m["engine"]["donor"]["active"])
        self.assertIsNotNone(m["engine"]["donor"]["donor_spans"][-1]["end"])

    def test_a_donor_that_does_not_answer_is_skipped(self):
        self.donor.close()
        dead = DonorView("http://127.0.0.1:9", None, self.post, interval_s=0.05)
        dead.start()
        time.sleep(0.2)
        dead.stop()
        self.assertIsNone(dead.thread)
        self.assertEqual(self.metrics()["engine"]["donor"]["donor_spans"], [])
        self.donor = FakeDonorMetrics()                        # (tearDown closes it)


class SequentialWiring(unittest.TestCase):
    def test_pins_off_stops_the_view_and_the_view_uses_the_host_monitor(self):
        posts = []

        class Host:
            def monitor(self, d):
                posts.append(d)

        cfg = {"model": "deepseek-donor", "donor_url": "http://127.0.0.1:9", "donor_slot_dir": "/tmp", "host_slot_dir": "/tmp",
               "map_cmd": "/tmp/map.py", "card_mib": 24000}
        seq = S.Sequential(S.Config(cfg), Host())
        self.assertEqual(seq.view.url, "http://127.0.0.1:9")
        seq.view.start()
        seq._pins_off()
        self.assertIsNone(seq.view.thread)
        self.assertEqual(posts, [{"active": False}])


if __name__ == "__main__":
    unittest.main()


class DonorPromptProgress(unittest.TestCase):
    def test_reading_gives_read_and_total(self):
        from serve.donor_view import donor_prompt
        self.assertEqual(donor_prompt({"live": {"state": "reading", "prompt_read": 1200, "prompt_total": 4000}}), {"read": 1200, "total": 4000})

    def test_other_states_give_zeros(self):
        from serve.donor_view import donor_prompt
        self.assertEqual(donor_prompt({"live": {"state": "generating", "prompt_read": 4000, "prompt_total": 4000}}), {"read": 0, "total": 0})
        self.assertEqual(donor_prompt({}), {"read": 0, "total": 0})


class DonorDecodeProgress(unittest.TestCase):
    def test_generating_gives_written_limit_and_speed(self):
        from serve.donor_view import donor_gen
        self.assertEqual(donor_gen({"live": {"state": "generating", "generated": 300, "max_tokens": 1400, "tok_s": 5.2}}),
                         {"generated": 300, "max_tokens": 1400, "tok_s": 5.2})

    def test_other_states_give_zeros(self):
        from serve.donor_view import donor_gen
        self.assertEqual(donor_gen({"live": {"state": "reading", "generated": None}}), {"generated": 0, "max_tokens": 0, "tok_s": 0.0})
        self.assertEqual(donor_gen({}), {"generated": 0, "max_tokens": 0, "tok_s": 0.0})
