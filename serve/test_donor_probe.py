"""serve/test_donor_probe.py: the header pill's donor state. A fake donor answers GET /health on port 8110; the real serve()
with MockEngine runs on port 8111 with a DonorProbe on the donor's URL. Only the donor is faked."""
import http.server
import json
import threading
import time
import unittest
import urllib.request
from pathlib import Path

from serve.donor_view import DonorProbe
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, donor_mark, serve

DONOR_PORT = 8110
HOST_PORT = 8111


class FakeDonorHealth:
    """The donor server's GET /health only (its answer carries the model name); close() makes it stop answering."""

    def __init__(self, port=DONOR_PORT):
        self.model = "deepseek-v4-donor"
        fake = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path != "/health":
                    self.send_response(404)
                    self.end_headers()
                    return
                body = json.dumps({"status": "ok", "model": fake.model}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", port), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class DonorProbeUnit(unittest.TestCase):
    def test_no_answer_is_down_and_never_raises(self):
        probe = DonorProbe(f"http://127.0.0.1:{DONOR_PORT}", interval_s=0.2)   # nothing listens on it now
        probe.check()
        self.assertEqual(probe.view(), {"up": False, "reported_model": None})

    def test_answer_without_model_is_up(self):
        fake = FakeDonorHealth()
        try:
            fake.model = ""
            probe = DonorProbe(f"http://127.0.0.1:{DONOR_PORT}/", interval_s=0.2)
            probe.check()
            self.assertEqual(probe.view(), {"up": True, "reported_model": None})
        finally:
            fake.close()


class DonorPillOnMetrics(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "Hello.", max_context=16384), tok,
                           ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.base = f"http://127.0.0.1:{HOST_PORT}"
        self.httpd = serve(self.svc, port=HOST_PORT)
        self.fake = None

    def tearDown(self):
        if self.svc.donor_probe is not None:
            self.svc.donor_probe.stop()
        if self.fake is not None:
            self.fake.close()
        self.httpd.shutdown()
        self.httpd.server_close()

    def metrics(self):
        with urllib.request.urlopen(self.base + "/metrics", timeout=10) as r:
            return json.load(r)

    def wait_for(self, check, seconds=6.0):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            m = self.metrics()
            if check(m):
                return m
            time.sleep(0.05)
        self.fail("the donor state did not show in time")

    def test_no_donor_configured_changes_nothing(self):
        m = self.metrics()
        self.assertNotIn("donor", m["engine"])

    def test_up_then_writing_then_down(self):
        self.fake = FakeDonorHealth()
        self.svc.donor_probe = DonorProbe(f"http://127.0.0.1:{DONOR_PORT}", interval_s=0.1)
        self.svc.donor_probe.start()
        m = self.wait_for(lambda m: m["engine"].get("donor", {}).get("up") is True)
        self.assertEqual(m["engine"]["donor"]["reported_model"], "deepseek-v4-donor")
        self.assertFalse(m["engine"]["donor"]["active"])
        self.assertIsNone(m["engine"]["donor"].get("phase"))

        donor_mark(self.svc, {"active": True, "phase": "write"})         # the donor writes (the Monitor's route, as the donor posts it)
        m = self.metrics()
        self.assertTrue(m["engine"]["donor"]["active"])
        self.assertEqual(m["engine"]["donor"]["phase"], "write")
        self.assertTrue(m["engine"]["donor"]["up"])

        donor_mark(self.svc, {"active": True, "phase": "read"})
        self.assertEqual(self.metrics()["engine"]["donor"]["phase"], "read")
        donor_mark(self.svc, {"active": False})
        self.assertIsNone(self.metrics()["engine"]["donor"].get("phase"))

        self.fake.close()
        self.fake = None
        m = self.wait_for(lambda m: m["engine"]["donor"]["up"] is False)
        self.assertEqual(m["engine"]["donor"]["reported_model"], "deepseek-v4-donor")   # the last name it gave stays


if __name__ == "__main__":
    unittest.main()
