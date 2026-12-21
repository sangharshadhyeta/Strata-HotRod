"""Unit tests of serve/step_mode.py through its generator, with fake HTTP servers for the host's loopback and the donor (the fakes
are for these tests only; they are not evidence of the card). The trigger's nomic signal is replaced by seeded random unit vectors;
A and S come from the fake host's bursts and repeated words, so the pair rule fires at the chunk the thresholds give."""
import json
import os
import random
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from serve import step_mode as SM
from serve import step_trigger as ST
from serve.test_step_trigger import encode_trace

HOST_EVENTS = 1000
DONOR_EVENTS = 40


class Servers:
    """A fake host (loopback) and a fake donor. Each records what it was sent."""

    def __init__(self, trace_path: str):
        self.host_bodies, self.donor_bodies, self.host_headers = [], [], []
        self.trace_path = trace_path
        me = self

        class Host(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                me.host_bodies.append(body)
                me.host_headers.append(dict(self.headers))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                try:
                    if body.get("strata_assistant_prefix"):
                        n, groups = 12, 1                    # the continuation: a short answer, then the end
                    else:
                        n, groups = HOST_EVENTS, 5
                    for i in range(n):
                        d = {"reasoning_content": "the cat sat on the mat "}
                        if body.get("strata_assistant_prefix"):
                            d = {"reasoning_content": "and so it ended. "}
                        ev = {"choices": [{"index": 0, "delta": d, "finish_reason": None}]}
                        self.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                        self.wfile.flush()
                        if (i + 1) % groups == 0:
                            time.sleep(0.01)                 # a burst of `groups` tokens, then a gap (the verify burst)
                    fin = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                    self.wfile.write(b"data: " + json.dumps(fin).encode() + b"\n\n")
                    self.wfile.write(b"data: [DONE]\n\n")
                except OSError:
                    pass                                     # the client closed the stream (the trigger's STOP)

        class Donor(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                body = json.loads(raw)
                if self.path == "/v1/vram":
                    out = {"status": "ok", "arena_mib": 530}
                elif self.path == "/v1/chat/completions":
                    me.donor_bodies.append(body)
                    with open(me.trace_path, "ab") as f:
                        drift = 0 if me.trace_on else None
                        if drift is not None:
                            steady = [[1, 2, 3, 4, 5]] * 32
                            tail = [[11, 12, 13, 14, 15]] * 8
                            f.write(encode_trace({0: steady + tail, 1: steady + tail}, prefill_rows=2))
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for i in range(DONOR_EVENTS):
                        ev = {"choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": None}]}
                        self.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                    self.wfile.write(b"data: [DONE]\n\n")
                    return
                else:
                    out = {"status": "ok"}
                data = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.trace_on = True
        self.host = ThreadingHTTPServer(("127.0.0.1", 0), Host)
        self.donor = ThreadingHTTPServer(("127.0.0.1", 0), Donor)
        for s in (self.host, self.donor):
            threading.Thread(target=s.serve_forever, daemon=True).start()

    @property
    def host_url(self):
        return "http://127.0.0.1:%d" % self.host.server_address[1]

    @property
    def donor_url(self):
        return "http://127.0.0.1:%d" % self.donor.server_address[1]

    def close(self):
        self.host.shutdown()
        self.donor.shutdown()


class FakeHostPark:
    """The host's in-process side (ServiceHost's names): records PARK / UNPARK / STOP and the monitor's pins."""

    def __init__(self, verify="ok"):
        self.verify, self.parks, self.pins = verify, [], []

    def busy(self):
        return False

    def stop(self):
        self.parks.append("STOP")

    def park(self, unpark):
        self.parks.append("UNPARK" if unpark else "PARK")
        return {"status": "ok", "verify": self.verify if unpark else None, "freed_mib": 1234, "restored_mib": 1234, "ms": 5}

    def monitor(self, d):
        self.pins.append(d)


def sse_texts(lines: list) -> tuple:
    text, errors, done = "", [], False
    for x in lines:
        s = x.decode() if isinstance(x, bytes) else x
        for part in s.split("\n\n"):
            part = part.strip()
            if not part.startswith("data:"):
                continue
            body = part[5:].strip()
            if body == "[DONE]":
                done = True
                continue
            obj = json.loads(body)
            if "error" in obj:
                errors.append(obj["error"]["message"])
                continue
            d = (obj.get("choices") or [{}])[0].get("delta") or {}
            text += d.get("content") or d.get("reasoning_content") or ""
    return text, errors, done


class StepModeFlow(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="stepmode_")
        self.trace = os.path.join(self.tmp, "donor_trace.bin")
        self.srv = Servers(self.trace)
        self.rng = random.Random(7)
        self._orig_embed = ST.embed

        def fake_embed(texts, url=None):                      # nomic replaced by seeded unit vectors (unit tests only)
            v = np.array([[self.rng.random() for _ in range(16)] for _ in texts], np.float32)
            return v / np.linalg.norm(v, axis=1, keepdims=True)
        ST.embed = fake_embed

    def tearDown(self):
        ST.embed = self._orig_embed
        self.srv.close()

    def make(self, host, record=True):
        seq = {"model": "DeepSeek-V4.1-Flash", "donor_url": self.srv.donor_url, "host_url": self.srv.host_url,
               "donor_trace": self.trace, "card_mib": 12288, "record_dir": os.path.join(self.tmp, "rec") if record else None,
               "step": {"cap": DONOR_EVENTS, "win": 8}, "host_max_tokens": 4000}
        return SM.from_config(seq, host)

    def request(self):
        return {"model": "DeepSeek-V4.1-Flash", "stream": True,
                "messages": [{"role": "user", "content": "How many people in a room of 12?"}]}

    def run_step(self, sm, req):
        ctype, gen = sm.serve_donor(req)
        self.assertEqual(ctype, "text/event-stream")
        return list(gen)

    def record(self):
        p = os.path.join(self.tmp, "rec", "step_001.json")
        with open(p, encoding="utf-8") as f:
            return json.load(f)

    def test_three_parts_stitch_and_donor_gets_only_the_last_turn(self):
        host = FakeHostPark()
        sm = self.make(host)
        out = self.run_step(sm, self.request())
        text, errors, done = sse_texts(out)
        self.assertEqual(errors, [])
        self.assertTrue(done)
        rec = self.record()
        self.assertEqual(rec["outcome"], "stepped")
        self.assertIsNotNone(rec["trigger"]["fired"])
        t = rec["texts"]
        self.assertEqual(text, t["qwen_part1"] + t["donor_cut"] + t["qwen_part2"])
        # the donor: one user turn and Qwen's text as the assistant prefix
        db = self.srv.donor_bodies[0]
        self.assertEqual(db["messages"], [{"role": "user", "content": "How many people in a room of 12?"}])
        self.assertEqual(db["strata_assistant_prefix"], t["qwen_part1"])
        # the host: STOP, PARK, UNPARK in that order, the hand-back prefix is Qwen's text + the donor's cut
        self.assertEqual(host.parks, ["STOP", "PARK", "UNPARK"])
        self.assertEqual(self.srv.host_bodies[-1]["strata_assistant_prefix"], t["qwen_part1"] + t["donor_cut"])
        self.assertEqual(rec["unpark"]["reply"]["verify"], "ok")
        self.assertEqual(rec["park"]["reply"]["freed_mib"], 1234)
        self.assertEqual(rec["donor"]["vram_grow"]["ok"], True)
        # the donor's step rule cut at the flagged window (32 steady tokens, the drift from token 32)
        self.assertEqual(rec["step_rule"]["cut_tok"], 32)
        self.assertEqual(len(t["donor_cut"]), 32)
        self.assertEqual(host.pins[-1], {"active": False})

    def test_unpark_verify_failure_is_a_clean_error_and_no_hand_back(self):
        host = FakeHostPark(verify="FAIL")
        sm = self.make(host)
        out = self.run_step(sm, self.request())
        text, errors, done = sse_texts(out)
        self.assertEqual(len(errors), 1)
        self.assertIn("needs a reload", errors[0])
        self.assertEqual(len(self.srv.host_bodies), 1)          # the first host part only: no hand-back request
        self.assertEqual(self.record()["error"], errors[0])

    def test_missing_donor_trace_is_a_recorded_substitution(self):
        host = FakeHostPark()
        self.srv.trace_on = False
        sm = self.make(host)
        out = self.run_step(sm, self.request())
        text, errors, done = sse_texts(out)
        self.assertEqual(errors, [])
        rec = self.record()
        self.assertIn("substitution", rec["step_rule"])
        self.assertEqual(len(rec["texts"]["donor_cut"]), DONOR_EVENTS)   # the donor's own end

    def test_a_donor_request_with_a_prefix_is_refused_before_any_step(self):
        host = FakeHostPark()
        sm = self.make(host, record=False)
        req = self.request()
        req["strata_assistant_prefix"] = "x"
        with self.assertRaises(SM.HandoffFailed):
            sm.serve_donor(req)
        self.assertEqual(host.parks, [])


if __name__ == "__main__":
    unittest.main()
