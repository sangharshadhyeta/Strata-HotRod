"""Unit tests of serve/step_mode.py (the EVICT flow) through its generator, with fake HTTP servers for the host's loopback (port 8150)
and the donor (port 8151), a fake host (unload / load / STOP) and a fake donor launcher; the real launcher (serve/donor_start.py) is
tested once against a fake server on port 8159 that it starts and stops by exact PIDs. The fakes are for these tests only; they are
not evidence of the card. The trigger's nomic signal is replaced by seeded random unit vectors; A and S come from the fake host's
bursts and repeated words, so the pair rule fires at the chunk the thresholds give."""
import json
import os
import random
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from serve import donor_start as DS
from serve import step_mode as SM
from serve import step_trigger as ST
from serve.sequential import HandoffFailed
from serve.test_step_trigger import encode_trace

HOST_PORT, DONOR_PORT, LAUNCH_PORT = 8150, 8151, 8159     # the test ports (8150-8159 only; never 8095 or 8102)
HOST_EVENTS = 1000
DONOR_EVENTS = 40
DONOR_MODEL = "deepseek-v4.1-flash"


class Servers:
    """A fake host (loopback, port 8150) and a fake donor (port 8151). Requests are appended to `log` in the order they arrive."""

    def __init__(self, trace_path: str, log: list):
        self.host_bodies, self.donor_bodies, self.host_headers = [], [], []
        self.trace_path, self.log, self.trace_on = trace_path, log, True
        self.host_tool_call = False
        self.cont_loops_left = 0
        self.host_stall = 0                              # seconds the host's first part reads its prompt (nothing written)
        self.donor_loops = False                         # the donor goes round in circles (the same text again and again)
        me = self

        class Host(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                me.host_bodies.append(body)
                me.host_headers.append(dict(self.headers))
                me.log.append("HOST_REQ")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                try:
                    cont = bool(body.get("strata_assistant_prefix"))
                    if me.host_stall and not cont:
                        time.sleep(me.host_stall)
                    n, groups = (12, 1) if cont else (HOST_EVENTS, 5)
                    if me.host_tool_call and not cont:       # a tool-using agent: the host reasons a little, then calls a tool
                        n, groups = 3, 1
                    loop_text = None
                    if cont and me.cont_loops_left > 0:      # the continuation goes round in circles again
                        me.cont_loops_left -= 1
                        n, groups, loop_text = 120, 1, "Let me compute. We need 3 to the power 10 modulo 7. Reply with the final answer only. "
                    for i in range(n):
                        d = {"reasoning_content": loop_text or (f"and so it ended {i}. " if cont else "the cat sat on the mat ")}
                        ev = {"choices": [{"index": 0, "delta": d, "finish_reason": None}]}
                        self.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                        self.wfile.flush()
                        if (i + 1) % groups == 0:
                            time.sleep(0.01)                 # a burst of `groups` tokens, then a gap (the verify burst)
                    if me.host_tool_call and not cont:
                        tc = {"choices": [{"index": 0, "finish_reason": None, "delta": {"tool_calls": [
                            {"index": 0, "id": "call_1", "type": "function", "function": {"name": "list_dir", "arguments": "{\"path\":\".\"}"}}]}}]}
                        self.wfile.write(b"data: " + json.dumps(tc).encode() + b"\n\n")
                    fin = {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if (me.host_tool_call and not cont) else "stop"}]}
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
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path != "/v1/chat/completions":
                    self.send_response(404)
                    self.end_headers()
                    return
                me.donor_bodies.append(body)
                me.log.append("DONOR_REQ")
                if me.trace_on:
                    steady = [[1, 2, 3, 4, 5]] * 32
                    tail = [[11, 12, 13, 14, 15]] * 8
                    with open(me.trace_path, "ab") as f:
                        f.write(encode_trace({0: steady + tail, 1: steady + tail}, prefill_rows=2))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for _ in range(400 if me.donor_loops else DONOR_EVENTS):
                    piece = "Let me compute. We need 3 to the power 10 modulo 7. Reply with the final answer only. " if me.donor_loops else "x"
                    ev = {"choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}
                    self.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")

        self.host = ThreadingHTTPServer(("127.0.0.1", HOST_PORT), Host)
        self.donor = ThreadingHTTPServer(("127.0.0.1", DONOR_PORT), Donor)
        for s in (self.host, self.donor):
            threading.Thread(target=s.serve_forever, daemon=True).start()

    @property
    def host_url(self):
        return f"http://127.0.0.1:{HOST_PORT}"

    @property
    def donor_url(self):
        return f"http://127.0.0.1:{DONOR_PORT}"

    def close(self):
        self.host.shutdown()
        self.donor.shutdown()
        self.host.server_close()
        self.donor.server_close()


class FakeHost:
    """The host's in-process side (ServiceHost's names): records STOP, UNLOAD, LOAD and the monitor's pins."""

    def __init__(self, log: list, unload_reply="unloaded", load_fails=False):
        self.log, self.unload_reply, self.load_fails = log, unload_reply, load_fails
        self.pins, self.loads = [], 0

    def busy(self):
        return False

    def stop(self):
        self.log.append("STOP")

    def unload(self):
        self.log.append("UNLOAD")
        return self.unload_reply

    def load(self):
        self.log.append("LOAD")
        self.loads += 1
        if self.load_fails:
            raise HandoffFailed("the host cannot start")
        return "loaded"

    def monitor(self, d):
        self.pins.append(d)


class FakeLaunch:
    """The donor launcher for the flow tests: records START (with the profile, store and cap) and STOP in the shared log."""

    def __init__(self, log: list, fail=None):
        self.log, self.fail = log, fail
        self.starts, self.stops = [], 0
        self.up = False

    def running(self):
        return self.up                                  # like the real launcher: true from its start until its stop

    def start(self, args, env, store_gb, cap_mib, settings=None, context=None):
        self.log.append("START")
        self.starts.append({"args": args, "env": env, "store_gb": store_gb, "cap_mib": cap_mib, "context": context})
        if self.fail:
            raise HandoffFailed(self.fail)
        self.up = True
        return {"launcher_pid": 1, "server_pid": 2, "engine_pids": [], "store_gb": store_gb, "cap_mib": cap_mib}

    def stop(self):
        self.log.append("DONOR_STOP")
        self.stops += 1
        self.up = False
        return {"pids": [2], "killed": []}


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


PROFILE = {"args": ["--max-context", "65536", "--eos", "1"],
           "env": {"DS4_RING": "32", "STRATA_ROUTE_WMAX": "0.2", "STRATA_DS4_SLOT_MIN": "1"}}


class StepModeEvict(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="stepevict_")
        self.trace = os.path.join(self.tmp, "donor_trace.bin")
        self.log = []
        self.srv = Servers(self.trace, self.log)
        self.rng = random.Random(7)
        self._orig_embed = ST.embed

        def fake_embed(texts, url=None):                      # nomic replaced by seeded unit vectors (unit tests only)
            v = np.array([[self.rng.random() for _ in range(16)] for _ in texts], np.float32)
            return v / np.linalg.norm(v, axis=1, keepdims=True)
        ST.embed = fake_embed

    def tearDown(self):
        ST.embed = self._orig_embed
        self.srv.close()

    def make(self, host, launch, record=True, profile="solo", profiles=None):
        seq = {"model": DONOR_MODEL, "donor_url": self.srv.donor_url, "host_url": self.srv.host_url,
               "donor_trace": self.trace, "record_dir": os.path.join(self.tmp, "rec") if record else None,
               "step": {"cap": DONOR_EVENTS, "win": 8}, "host_max_tokens": 4000, "profile": profile,
               "donor_profiles": profiles if profiles is not None else {"solo": PROFILE},
               "donor_launch": {"command": ["unused"], "info": os.path.join(self.tmp, "i.json"), "log": os.path.join(self.tmp, "l.log"),
                                "port": LAUNCH_PORT, "health_url": self.srv.donor_url + "/health", "health_model": DONOR_MODEL}}
        sm = SM.from_config(seq, host)
        sm.launch = launch
        return sm

    def request(self):
        return {"model": DONOR_MODEL, "stream": True,
                "messages": [{"role": "user", "content": "How many people in a room of 12?"}]}

    def run_step(self, sm, req):
        ctype, gen = sm.serve_donor(req)
        self.assertEqual(ctype, "text/event-stream")
        return list(gen)

    def record(self):
        with open(os.path.join(self.tmp, "rec", "step_001.json"), encoding="utf-8") as f:
            return json.load(f)

    # ---- two chats at once ----------------------------------------------------------------------------------------------
    def both(self, sm, n=2):
        out = [None] * n

        def one(i):
            out[i] = b"".join(self.run_step(sm, self.request())).decode()

        ts = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(n)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(60)
            self.assertFalse(t.is_alive())
        return out

    def test_two_chats_without_a_hand_off_run_side_by_side(self):
        self.srv.host_stall, self.srv.host_tool_call = 2, True
        sm = self.make(FakeHost(self.log), FakeLaunch(self.log))
        t0 = time.perf_counter()
        out = self.both(sm)
        self.assertLess(time.perf_counter() - t0, 3.6)     # one after the other would be 4 s and more
        self.assertTrue(all("[DONE]" in o for o in out))
        self.assertEqual(self.log.count("UNLOAD"), 0)

    def test_a_hand_off_waits_until_the_other_chat_has_ended(self):
        sm = self.make(FakeHost(self.log), FakeLaunch(self.log))
        other = [sm.gate.enter(5)]                         # another chat is running
        result = []
        t = threading.Thread(target=lambda: result.extend(self.run_step(sm, self.request())), daemon=True)
        t.start()
        time.sleep(2.5)
        self.assertEqual(self.log.count("UNLOAD"), 0)
        self.assertEqual(self.log.count("STOP"), 0)        # no bare STOP while the other chat decodes
        sm.gate.leave(other)
        t.join(30)
        self.assertFalse(t.is_alive())
        self.assertGreaterEqual(self.log.count("UNLOAD"), 1)
        self.assertIn(SM.KEEPALIVE, result)
        self.assertFalse(sm.writing)

    def test_two_chats_that_both_hand_off_take_turns(self):
        sm = self.make(FakeHost(self.log), FakeLaunch(self.log))
        out = self.both(sm)
        self.assertTrue(all("[DONE]" in o and "server_error" not in o for o in out), out)
        self.assertEqual(self.log.count("UNLOAD"), 2)
        self.assertEqual((sm.gate.shared, sm.gate.alone), (0, False))

    def test_a_hang_up_closes_only_that_chats_streams(self):
        sm = self.make(FakeHost(self.log), FakeLaunch(self.log))
        closed = []

        class R:
            def __init__(self, name):
                self.name = name

            def close(self):
                closed.append(self.name)

        sm._open = [(1, R("one")), (2, R("two"))]
        sm.client_gone(2)
        self.assertEqual(closed, ["two"])

    def test_a_stream_closed_before_its_first_piece_gives_its_place_back(self):
        sm = self.make(FakeHost(self.log), FakeLaunch(self.log))
        _ctype, gen = sm.serve_donor(self.request())
        gen.close()
        self.assertEqual((sm.gate.shared, sm.gate.alone), (0, False))

    def test_a_restart_continues_the_record_numbering(self):
        os.makedirs(os.path.join(self.tmp, "rec"))
        for name in ("step_003.json", "step_041.json", "removed.json"):
            with open(os.path.join(self.tmp, "rec", name), "w", encoding="utf-8") as f:
                f.write("[]")
        sm = self.make(FakeHost(self.log), FakeLaunch(self.log))
        sse_texts(self.run_step(sm, self.request()))
        with open(os.path.join(self.tmp, "rec", "step_042.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["seq"], 42)
        with open(os.path.join(self.tmp, "rec", "step_003.json"), encoding="utf-8") as f:
            self.assertEqual(f.read(), "[]")

    def test_evict_order_and_donor_gets_only_the_last_turn(self):
        host, launch = FakeHost(self.log), FakeLaunch(self.log)
        sm = self.make(host, launch)
        text, errors, done = sse_texts(self.run_step(sm, self.request()))
        self.assertEqual(errors, [])
        self.assertTrue(done)
        # the order: STOP the host, UNLOAD it, START the donor, the donor's request, the donor STOP, then the host's continuation
        self.assertEqual(self.log, ["HOST_REQ", "STOP", "UNLOAD", "START", "DONOR_REQ", "DONOR_STOP", "HOST_REQ"])
        rec = self.record()
        t = rec["texts"]
        self.assertEqual(text, t["qwen_part1"] + t["donor_cut"] + t["qwen_part2"])
        db = self.srv.donor_bodies[0]
        self.assertEqual(db["messages"], [{"role": "user", "content": "How many people in a room of 12?"}])
        self.assertEqual(db["strata_assistant_prefix"], t["prefix_used"])          # the models are handed the text before the repetition
        self.assertTrue(t["qwen_part1"].startswith(t["prefix_used"]))
        self.assertLess(len(t["prefix_used"]), len(t["qwen_part1"]))
        self.assertEqual(db["max_tokens"], DONOR_EVENTS)
        self.assertEqual(self.srv.host_bodies[-1]["strata_assistant_prefix"], t["prefix_used"] + t["donor_cut"])
        self.assertEqual(rec["step_rule"]["cut_tok"], 32)
        self.assertEqual(len(t["donor_cut"]), 32)
        self.assertEqual(rec["evict"]["unload"]["reply"], "unloaded")
        self.assertEqual(launch.starts[0]["args"], PROFILE["args"])
        self.assertEqual(launch.starts[0]["env"], PROFILE["env"])
        self.assertEqual(host.pins[-1], {"active": False})
        self.assertEqual(rec["donor_stop"][0]["pids"], [2])

    def test_donor_start_failure_is_an_error_event_and_the_host_reloads(self):
        host, launch = FakeHost(self.log), FakeLaunch(self.log, fail="the donor did not answer")
        sm = self.make(host, launch)
        text, errors, done = sse_texts(self.run_step(sm, self.request()))
        self.assertEqual(errors, ["the donor did not answer"])
        self.assertEqual(len(self.srv.host_bodies), 1)            # the first part only: no continuation request
        self.assertEqual(self.log, ["HOST_REQ", "STOP", "UNLOAD", "START", "LOAD"])   # the host is loaded again
        self.assertEqual(host.loads, 1)
        self.assertEqual(self.record()["error"], "the donor did not answer")
        self.assertTrue(self.record()["reloaded"])
        self.assertEqual(self.record()["cleanup_reload"]["reply"], "loaded")

    def test_a_host_tool_call_passes_through_and_ends_the_step_without_a_donor(self):
        self.srv.host_tool_call = True
        host, launch = FakeHost(self.log), FakeLaunch(self.log)
        sm = self.make(host, launch)
        req = self.request()
        req["tools"] = [{"type": "function", "function": {"name": "list_dir", "parameters": {"type": "object"}}}]
        out = b"".join(self.run_step(sm, req)).decode()
        self.assertIn('"tool_calls"', out)
        self.assertIn("call_1", out)
        self.assertIn('"finish_reason": "tool_calls"', out)
        self.assertNotIn("UNLOAD", self.log)             # no hand-off: the host was never unloaded
        self.assertNotIn("START", self.log)              # and the donor never started
        self.assertEqual(self.record()["outcome"], "tool_call")

    def test_without_a_donor_trace_the_donor_text_streams_as_it_is_written(self):
        host, launch = FakeHost(self.log), FakeLaunch(self.log)
        sm = self.make(host, launch)
        sm.cfg.donor_trace = None                         # nothing will cut the donor's text: it reaches the client piece by piece
        out = b"".join(self.run_step(sm, self.request())).decode()
        chunks = [json.loads(x[5:]) for x in out.split("\n\n") if x.startswith("data: {")]
        texts = [(c["choices"][0]["delta"].get("reasoning_content") or c["choices"][0]["delta"].get("content") or "") for c in chunks]
        donor_idx = [i for i, t in enumerate(texts) if t and "cat sat on the mat" not in t and "and so it ended" not in t]
        self.assertGreater(len(donor_idx), 5)             # many separate pieces, not one block at the end
        first_tail = next(i for i, t in enumerate(texts) if "and so it ended" in t)
        self.assertLess(max(donor_idx), first_tail)       # all of them before the host's continuation
        self.assertEqual(self.record()["step_rule"]["substitution"].startswith("no donor trace configured"), True)

    def test_a_continuation_that_repeats_itself_hands_over_again_up_to_the_limit(self):
        self.srv.cont_loops_left = 1                      # the first continuation loops, the second one does not
        host, launch = FakeHost(self.log), FakeLaunch(self.log)
        sm = self.make(host, launch)
        sm.cfg.end_on_second_loop = False                 # this test is about the repeated hand-offs
        sm.cfg.donor_trace = None
        sm.cfg.max_handoffs = 3
        self.run_step(sm, self.request())
        self.assertEqual(self.log.count("UNLOAD"), 2)     # the host was unloaded twice: two hand-offs in one reply
        self.assertEqual(self.log.count("START"), 2)
        rounds = self.record()["rounds"]
        self.assertEqual(len(rounds), 2)
        self.assertTrue(rounds[0]["handed_off_again"])
        self.assertFalse(rounds[1]["handed_off_again"])

    def test_after_the_last_hand_off_a_looping_reply_ends_instead_of_running_on(self):
        self.srv.cont_loops_left = 9                      # every continuation loops
        host, launch = FakeHost(self.log), FakeLaunch(self.log)
        sm = self.make(host, launch)
        sm.cfg.end_on_second_loop = False                 # this test is about the repeated hand-offs
        sm.cfg.donor_trace = None
        sm.cfg.max_handoffs = 2
        out = b"".join(self.run_step(sm, self.request())).decode()
        self.assertEqual(self.log.count("UNLOAD"), 2)     # two hand-offs, then no third
        rec = self.record()
        self.assertEqual(rec["outcome"], "ended_on_loop")
        self.assertTrue(rec["rounds"][-1]["ended_on_loop"])
        self.assertIn("[DONE]", out)                      # the stream is closed cleanly
        self.assertGreaterEqual(self.log.count("STOP"), 2)   # the host was stopped, not left to run to its limit

    def test_the_second_hand_off_gives_the_donor_a_larger_part(self):
        self.srv.cont_loops_left = 1
        host, launch = FakeHost(self.log), FakeLaunch(self.log)
        sm = self.make(host, launch)
        sm.cfg.end_on_second_loop = False                 # this test is about the repeated hand-offs
        sm.cfg.donor_trace = None
        sm.cfg.max_handoffs = 5
        sm.cfg.donor_completes_from = 0                   # never complete: only the growth is tested
        sm.cfg.later_cap_factor = 3
        self.run_step(sm, self.request())
        caps = [b["max_tokens"] for b in self.srv.donor_bodies]
        self.assertEqual(caps[0], DONOR_EVENTS)
        self.assertEqual(caps[1], DONOR_EVENTS * 3)

    def test_from_the_third_hand_off_the_donor_completes_the_reply(self):
        self.srv.cont_loops_left = 9                      # every continuation loops
        host, launch = FakeHost(self.log), FakeLaunch(self.log)
        sm = self.make(host, launch)
        sm.cfg.end_on_second_loop = False                 # this test is about the repeated hand-offs
        sm.cfg.donor_trace = None
        sm.cfg.max_handoffs = 5
        sm.cfg.donor_completes_from = 3
        sm._host_context = lambda: 4096
        out = b"".join(self.run_step(sm, self.request())).decode()
        self.assertEqual(self.log.count("START"), 3)      # three donor starts
        self.assertEqual(self.srv.donor_bodies[2]["max_tokens"], 4096)   # the third: the rest of the window
        rec = self.record()
        self.assertEqual(rec["outcome"], "donor_completed")
        self.assertEqual(len([b for b in self.srv.host_bodies if b.get("strata_assistant_prefix")]), 2)   # no host part after the third donor
        self.assertIn("[DONE]", out)
        self.assertEqual(self.log.count("LOAD"), 1)       # the host is loaded again by the cleanup, not left unloaded

    def test_a_donor_that_repeats_itself_is_stopped_and_cut_before_the_repetition(self):
        self.srv.donor_loops = True
        host, launch = FakeHost(self.log), FakeLaunch(self.log)
        sm = self.make(host, launch)
        sm.cfg.donor_trace = None
        sm.cfg.max_handoffs = 5
        sm.cfg.donor_completes_from = 1                   # the donor completes: its loop ends the reply
        sm._host_context = lambda: 100000
        out = b"".join(self.run_step(sm, self.request())).decode()
        rec = self.record()
        self.assertEqual(rec["outcome"], "donor_ended_on_loop")
        self.assertIsNotNone(rec["donor"]["loop_chunk"])
        self.assertLess(rec["donor"]["cut_chars"], rec["donor"]["chars"])      # the repetition is not in the text the models keep
        self.assertLess(rec["donor"]["chars"], 400 * 90)                        # stopped well before the donor's whole stream
        self.assertIn("[DONE]", out)

    def test_a_client_that_hangs_up_during_the_prompt_read_ends_the_step_at_once(self):
        self.srv.host_stall = 20
        host, launch = FakeHost(self.log), FakeLaunch(self.log)
        sm = self.make(host, launch)
        result = []
        t = threading.Thread(target=lambda: result.append(self.run_step(sm, self.request())), daemon=True)
        t0 = time.perf_counter()
        t.start()
        time.sleep(0.6)
        sm.client_gone()                                  # Esc in the client: the step is blocked on the host's prompt read
        t.join(8)
        self.assertFalse(t.is_alive())
        self.assertLess(time.perf_counter() - t0, 8)      # not the 20 s the host would have taken
        self.assertEqual(self.log.count("UNLOAD"), 0)     # the host was never unloaded (no hand-off yet)

    def test_a_second_loop_after_a_hand_off_asks_a_harness_to_compact_when_that_is_on(self):
        self.srv.cont_loops_left = 9
        host, launch = FakeHost(self.log), FakeLaunch(self.log)
        sm = self.make(host, launch)
        sm.cfg.donor_trace = None
        req = self.request()
        req["tools"] = [{"type": "function", "function": {"name": "list_dir", "parameters": {"type": "object", "properties": {}}}}]
        sm.cfg.end_on_second_loop = True                  # opt-in
        sm.cfg.compact_on_second_loop = True              # opt-in
        out = b"".join(self.run_step(sm, req)).decode()
        self.assertEqual(self.log.count("UNLOAD"), 1)     # one hand-off, no second one
        self.assertEqual(self.record()["outcome"], "second_loop_compact")
        self.assertIn("reduce the length of the messages", out)
        self.assertIn("[DONE]", out)
        self.assertGreaterEqual(self.log.count("STOP"), 1)

    def test_when_ending_is_on_a_second_loop_ends_the_reply_for_a_harness_too(self):
        self.srv.cont_loops_left = 9
        host, launch = FakeHost(self.log), FakeLaunch(self.log)
        sm = self.make(host, launch)
        sm.cfg.donor_trace = None
        sm.cfg.end_on_second_loop = True                  # opt-in
        req = self.request()
        req["tools"] = [{"type": "function", "function": {"name": "list_dir", "parameters": {"type": "object", "properties": {}}}}]
        out = b"".join(self.run_step(sm, req)).decode()
        self.assertEqual(self.record()["outcome"], "second_loop_pause")
        self.assertNotIn("reduce the length of the messages", out)
        self.assertIn("[DONE]", out)

    def test_a_second_loop_for_a_plain_client_pauses_the_reply(self):
        self.srv.cont_loops_left = 9
        host, launch = FakeHost(self.log), FakeLaunch(self.log)
        sm = self.make(host, launch)
        sm.cfg.donor_trace = None
        sm.cfg.end_on_second_loop = True                  # opt-in
        out = b"".join(self.run_step(sm, self.request())).decode()
        self.assertEqual(self.log.count("UNLOAD"), 1)
        self.assertEqual(self.record()["outcome"], "second_loop_pause")
        self.assertNotIn("reduce the length of the messages", out)
        self.assertIn("[DONE]", out)

    def test_a_loop_cut_from_a_reply_is_taken_out_of_the_history_of_the_next_request(self):
        host, launch = FakeHost(self.log), FakeLaunch(self.log)
        sm = self.make(host, launch)
        rec = {}
        loop = "Let me run it. Let me do it. Executing now, please wait. " * 4
        sm._remember_removed([("reasoning_content", "Plan the edit first. "), ("reasoning_content", loop)], len("Plan the edit first. "), rec)
        self.assertEqual(len(rec["loop_removed_chars"]), 1)
        req = {"messages": [{"role": "user", "content": "go"},
                            {"role": "assistant", "content": [{"type": "text", "text": "Plan the edit first. " + loop}]},
                            {"role": "assistant", "reasoning_content": "Plan the edit first. " + loop, "content": "ok"},
                            {"role": "user", "content": "continue"}]}
        out = sm._clean_history(req, rec)
        self.assertEqual(out["messages"][1]["content"][0]["text"], "Plan the edit first. ")
        self.assertEqual(out["messages"][2]["reasoning_content"], "Plan the edit first. ")
        self.assertEqual(out["messages"][0]["content"], "go")           # user turns are never touched
        self.assertEqual(out["messages"][3]["content"], "continue")
        self.assertEqual(rec["history_cleaned"], 2)

    def test_the_remembered_loops_survive_a_restart(self):
        host, launch = FakeHost(self.log), FakeLaunch(self.log)
        sm = self.make(host, launch)
        sm._remember_removed([("content", "keep. "), ("content", "x y z repeated again and again " * 3)], len("keep. "))
        sm2 = self.make(FakeHost(self.log), FakeLaunch(self.log))
        self.assertEqual(sm2._removed, sm._removed)

    def test_short_stretches_are_not_remembered(self):
        host, launch = FakeHost(self.log), FakeLaunch(self.log)
        sm = self.make(host, launch)
        sm._remember_removed([("content", "keep. "), ("content", "ok.")], len("keep. "))
        self.assertEqual(sm._removed, [])

    def test_a_looping_continuation_is_remembered_and_cut_from_the_next_request(self):
        self.srv.cont_loops_left = 9
        host, launch = FakeHost(self.log), FakeLaunch(self.log)
        sm = self.make(host, launch)
        sm.cfg.donor_trace = None
        self.run_step(sm, self.request())
        self.assertTrue(self.record().get("loop_removed_chars"))
        self.assertTrue(sm._removed)

    def test_by_default_a_second_loop_neither_compacts_nor_stops(self):
        host, launch = FakeHost(self.log), FakeLaunch(self.log)
        cfg = self.make(host, launch).cfg
        self.assertFalse(cfg.end_on_second_loop)
        self.assertFalse(cfg.compact_on_second_loop)
        self.assertTrue(cfg.answer_after_handoff)

    def test_the_fast_path_defaults_are_a_high_share_in_three_chunks(self):
        host, launch = FakeHost(self.log), FakeLaunch(self.log)
        sm = self.make(host, launch)
        self.assertEqual(sm.cfg.fast_level, 0.9)
        self.assertEqual(sm.cfg.cut_level, 0.5)
        self.assertEqual(sm.th["S_CUT"], 0.5)
        self.assertEqual(sm.cfg.fast_chunks, 3)
        self.assertEqual(sm.th["S_REPEAT"], 0.9)
        self.assertEqual(sm.th["S_REPEAT_CHUNKS"], 3)

    def test_saved_step_settings_are_taken_up_without_a_restart(self):
        host, launch = FakeHost(self.log), FakeLaunch(self.log)
        sm = self.make(host, launch)
        seq = {"model": "D", "donor_url": "http://127.0.0.1:1", "step": {"fast_level": 0.7, "fast_chunks": 2, "cut_level": 0.4}}
        sm.reconfigure(seq)
        self.assertEqual((sm.th["S_REPEAT"], sm.th["S_REPEAT_CHUNKS"], sm.th["S_CUT"]), (0.7, 2, 0.4))
        with self.assertRaises(ValueError):
            sm.reconfigure({**seq, "step": {"fast_level": 2}})
        self.assertEqual(sm.th["S_REPEAT"], 0.7)                            # a refused value changes nothing

    def test_the_step_before_the_reply_goes_to_the_donor(self):
        req = {"messages": [{"role": "user", "content": "continue"},
                            {"role": "assistant", "content": "", "reasoning_content": "secret thought",
                             "tool_calls": [{"function": {"name": "bash", "arguments": '{"command": "make"}'}}]},
                            {"role": "tool", "content": "x" * 50 + "error: missing brace"}]}
        got = SM.previous_step(req, 20)
        self.assertIn("Tool call: bash", got)
        self.assertTrue(got.endswith("[earlier part left out]\nerror: missing brace"))
        self.assertNotIn("secret thought", got)
        self.assertEqual(SM.previous_step(req, 0), "")
        self.assertEqual(SM.previous_step({"messages": [{"role": "user", "content": "hi"}]}, 100), "")

    def test_a_request_too_big_for_the_donor_stays_with_the_host(self):
        host, launch = FakeHost(self.log), FakeLaunch(self.log)
        sm = self.make(host, launch)
        sm.host_context_fn = lambda: 4000
        req = {"messages": [{"role": "user", "content": "w " * 100}]}
        host.prompt_ids = lambda r: r["messages"][0]["content"].split()
        self.assertTrue(sm._donor_fits(req, "a b c"))
        self.assertFalse(sm._donor_fits({"messages": [{"role": "user", "content": "w " * 5000}]}, "a b c"))
        sm.host_context_fn = None
        self.assertTrue(sm._donor_fits({"messages": [{"role": "user", "content": "w " * 5000}]}, ""))   # context unknown

    def test_the_default_limit_is_five(self):
        host, launch = FakeHost(self.log), FakeLaunch(self.log)
        self.assertEqual(self.make(host, launch).cfg.max_handoffs, 5)

    def test_the_limit_of_one_keeps_the_single_hand_off(self):
        self.srv.cont_loops_left = 5
        host, launch = FakeHost(self.log), FakeLaunch(self.log)
        sm = self.make(host, launch)
        sm.cfg.donor_trace = None
        sm.cfg.max_handoffs = 1
        self.run_step(sm, self.request())
        self.assertEqual(self.log.count("UNLOAD"), 1)

    def test_a_client_that_goes_away_during_the_donor_part_stops_the_donor_and_reloads_the_host(self):
        host, launch = FakeHost(self.log), FakeLaunch(self.log)
        sm = self.make(host, launch)
        sm.cfg.donor_trace = None                         # live: each donor piece is a write the closed client would refuse
        ctype, gen = sm.serve_donor(self.request())
        seen_donor = 0
        for chunk in gen:
            c = json.loads(chunk[5:]) if chunk.startswith(b"data: {") else None
            t = ((c or {}).get("choices") or [{}])[0].get("delta", {}).get("reasoning_content") if c else None
            if t == "x":                                  # a donor piece (the fake donor writes "x")
                seen_donor += 1
                if seen_donor == 3:
                    break                                 # Ctrl+C in the client: the server stops reading and closes the stream
        gen.close()
        self.assertEqual(seen_donor, 3)
        self.assertIn("DONOR_STOP", self.log)             # the donor was stopped at once, not left to finish its part
        self.assertIn("LOAD", self.log)                   # and the host was loaded again
        self.assertFalse(sm.writing)                      # the step released the machine

    def test_inside_the_hosts_thinking_the_donor_and_the_continuation_stay_inside_it(self):
        host, launch = FakeHost(self.log), FakeLaunch(self.log)
        sm = self.make(host, launch)                       # the default: the thinking state of the first part is kept
        self.run_step(sm, self.request())
        donor_body = self.srv.donor_bodies[-1]
        self.assertNotIn("thinking", donor_body)           # the donor completes the thinking (no disabled flag)
        self.assertNotIn("chat_template_kwargs", donor_body)
        cont = [b for b in self.srv.host_bodies if b.get("strata_assistant_prefix")][-1]
        self.assertNotIn("chat_template_kwargs", cont)     # the host's prompt ends inside its thinking: it carries on from the donor's text
        self.assertTrue(cont["strata_assistant_prefix"].endswith("x" * 5))   # the prefix ends with the donor's text

    def test_forced_off_gives_the_donor_a_disabled_thinking_flag(self):
        host, launch = FakeHost(self.log), FakeLaunch(self.log)
        sm = self.make(host, launch)
        sm.cfg.think_on_handoff = False
        self.run_step(sm, self.request())
        donor_body = self.srv.donor_bodies[-1]
        self.assertEqual(donor_body.get("thinking"), {"type": "disabled"})
        self.assertIs(donor_body["chat_template_kwargs"]["enable_thinking"], False)

    def test_unload_refused_busy_means_no_donor_and_no_unload_claim(self):
        host, launch = FakeHost(self.log, unload_reply="busy"), FakeLaunch(self.log)
        sm = self.make(host, launch)
        sm.cfg.donor_timeout_s = 1.0          # "busy" is retried until this, for a request from outside the step that is ending
        text, errors, done = sse_texts(self.run_step(sm, self.request()))
        self.assertEqual(len(errors), 1)
        self.assertIn("did not unload", errors[0])
        self.assertNotIn("START", self.log)
        self.assertEqual(host.loads, 0)                           # the host was never unloaded: nothing to reload

    def test_store_and_cap_are_computed_from_the_meminfo_of_the_moment(self):
        # MemTotal 31672 MiB, MemAvailable 29344 MiB (evict_exp/log.txt 11:43:15): cap = avail - 8% of total; store = (cap - 7300 - 3700) / 1024
        store, cap = DS.solo_store_cap({"MemTotal": 31672, "MemAvailable": 29344})
        self.assertEqual(cap, 29344 - int(0.08 * 31672))
        self.assertEqual(store, int((cap - 7300 - 3700) / 1024))
        self.assertEqual(store, 15)
        # the same formula for a smaller box: never below the store floor
        self.assertEqual(DS.solo_store_cap({"MemTotal": 8000, "MemAvailable": 2000})[0], DS.MIN_STORE_GB)

    def test_profile_selection(self):
        host, launch = FakeHost(self.log), FakeLaunch(self.log)
        beside = {"args": ["--reserve-mib", "700"], "env": {"DS4_RING": "0"}}
        sm = self.make(host, launch, profiles={"solo": PROFILE, "beside": beside})
        self.assertEqual(sm.cfg.profile, "solo")
        self.assertEqual(sm.cfg.profiles["solo"]["args"], PROFILE["args"])
        with self.assertRaises(ValueError):                       # a profile name that is not in donor_profiles
            self.make(host, launch, profile="missing")
        self.assertEqual(sm.cfg.profiles["beside"]["env"], {"DS4_RING": "0"})   # kept as the fallback; not selected


class DonorLaunchReal(unittest.TestCase):
    """serve/donor_start.DonorLaunch against a fake server (a real process) on port 8159: start, health by model name, stop by PIDs."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="launchreal_")
        os.makedirs(os.path.join(self.tmp, "serve"))
        self.server = os.path.join(self.tmp, "serve", "server.py")
        with open(self.server, "w") as f:
            f.write(textwrap.dedent(f"""\
                import http.server, json, sys
                port = int(sys.argv[sys.argv.index("--port") + 1])
                class H(http.server.BaseHTTPRequestHandler):
                    def log_message(self, *a): pass
                    def do_GET(self):
                        body = json.dumps({{"status": "ok", "model": "{DONOR_MODEL}"}}).encode()
                        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
                http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
                """))
        # the launcher: starts the server as its own child process and writes its pid, as duo/donor_launch.py does
        self.launcher = os.path.join(self.tmp, "launch.py")
        with open(self.launcher, "w") as f:
            f.write(textwrap.dedent(f"""\
                import json, os, subprocess, sys
                env = dict(os.environ)
                p = subprocess.Popen([sys.executable, {self.server!r}, "--engine", "strata", "--port", str({LAUNCH_PORT})],
                                     env=env, start_new_session=True)
                open({os.path.join(self.tmp, 'info.json')!r}, "w").write(json.dumps({{"pid": p.pid}}))
                """))
        self.info = os.path.join(self.tmp, "info.json")

    def cfg(self, command=None):
        return {"command": command or [sys.executable, self.launcher], "info": self.info, "port": LAUNCH_PORT,
                "log": os.path.join(self.tmp, "launch.log"), "health_url": f"http://127.0.0.1:{LAUNCH_PORT}/health",
                "health_model": DONOR_MODEL, "ready_timeout_s": 60, "stop_wait_s": 10}

    def test_start_waits_for_the_model_name_and_stop_takes_the_exact_pids(self):
        dl = DS.DonorLaunch(self.cfg())
        rec = dl.start(["--max-context", "65536"], {"DS4_RING": "32"}, 15, 26811)
        self.assertEqual(rec["store_gb"], 15)
        self.assertTrue(dl.health_ok())
        self.assertTrue(DS.alive(dl.server_pid))
        self.assertEqual(DS.server_pids(LAUNCH_PORT), [dl.server_pid])
        self.assertTrue(dl.running())
        server = dl.server_pid
        out = dl.stop()
        self.assertIn(server, out["pids"])                       # the server is one of the exact PIDs signalled
        self.assertEqual(out["killed"], [])                      # SIGTERM was enough
        time.sleep(0.2)
        self.assertFalse(DS.server_pids(LAUNCH_PORT))
        self.assertFalse(dl.health_ok())

    def test_the_launcher_does_not_inherit_the_hosts_engine_variables(self):
        """The host's EXE / CFG_EXTRA are not passed to the donor launcher (only KEEP_ENV and the config's env are)."""
        probe = os.path.join(self.tmp, "probe.py")
        with open(probe, "w") as f:
            f.write("import json, os, sys\nopen(sys.argv[1], 'w').write(json.dumps({'EXE': os.environ.get('EXE'), 'CFG_EXTRA': os.environ.get('CFG_EXTRA'), 'X': os.environ.get('X_CFG')}))\n")
        out = os.path.join(self.tmp, "seen.json")
        old = {k: os.environ.get(k) for k in ("EXE", "CFG_EXTRA")}
        os.environ["EXE"], os.environ["CFG_EXTRA"] = "/host/qwen-engine", '{"host": 1}'
        try:
            dl = DS.DonorLaunch({"command": [sys.executable, probe, out], "info": os.path.join(self.tmp, "none.json"),
                                 "log": os.path.join(self.tmp, "l.log"), "port": LAUNCH_PORT, "health_url": "http://127.0.0.1:1/health",
                                 "health_model": DONOR_MODEL, "env": {"X_CFG": "1"}})
            with self.assertRaises(HandoffFailed):                # the probe writes no pid: a clean failure, after it ran
                dl.start([], {}, 15, 26811)
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        seen = json.load(open(out))
        self.assertEqual(seen, {"EXE": None, "CFG_EXTRA": None, "X": "1"})

    def test_a_launcher_that_writes_nothing_is_a_clean_failure(self):
        dl = DS.DonorLaunch(self.cfg(command=[sys.executable, "-c", "pass"]))
        with self.assertRaises(HandoffFailed):
            dl.start([], {}, 15, 26811)

    def test_bad_launcher_config_is_refused(self):
        with self.assertRaises(ValueError):
            DS.DonorLaunch({"command": [], "info": "/x", "log": "/x", "health_url": "u", "health_model": "m"})


if __name__ == "__main__":
    unittest.main()
