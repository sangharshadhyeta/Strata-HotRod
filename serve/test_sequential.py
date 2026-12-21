"""serve/test_sequential.py - the sequential donor mode (serve/sequential.py) with fakes only: a fake donor server (HTTP), a fake
map converter (a script), a fake host (in-process, records the order of its commands), and a fake engine process driven through
the real StrataEngine (PARK / UNPARK / SAVE / RESTORE / RAM / STOP lines).  No GPU, no real engine, no port but the fake
donor's (an ephemeral one).

    python -m unittest serve.test_sequential
"""
from __future__ import annotations

import http.server
import json
import os
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from serve import sequential as S
from serve.server import EngineDied, StrataEngine

# the fake map converter: writes the output (and its .meta) unless FAKE_MAP_FAIL is set; prints one JSON line like the real one
FAKE_MAP = r'''
import json, os, sys
if "--print-ids" in sys.argv:
    out = sys.argv[sys.argv.index("--ids-out") + 1]
    open(out, "w").write(os.environ.get("FAKE_SAVED_IDS", "1,2,3") + "\n"); sys.exit(0)
if "--print-text" in sys.argv:
    out = sys.argv[sys.argv.index("--text-out") + 1]
    open(out, "w", encoding="utf-8").write("the host session text\n"); sys.exit(0)
if os.environ.get("FAKE_MAP_FAIL"):
    print("handoff_map_cli: ValueError: the session text was not found", file=sys.stderr); sys.exit(1)
args = sys.argv[1:]
out = args[args.index("--out") + 1]
open(out + ".argv", "w").write(json.dumps(args))          # the test reads the converter's argv
open(out, "wb").write(b"hyb")
open(out[:-4] + ".meta", "wb").write(b"meta")
head = int(args[args.index("--head-len") + 1])
print(json.dumps({"P": head + 3, "P0": head, "head": head, "device": args[args.index("--device") + 1]}))
'''

# the fake Qwen engine process: READY, then one reply per control line (FAKE_PARK_REFUSE / FAKE_VERIFY_FAIL change the answers)
FAKE_ENGINE = r'''
import os, sys
print("READY 4096", flush=True)
for line in sys.stdin:
    cmd = line.rstrip("\n")
    if cmd == "PARK":
        if os.environ.get("FAKE_PARK_REFUSE"): print("ERR parked by the test", flush=True)
        else: print("PARK ok freed_mib=6864 free_mib=20000 ms=281", flush=True)
    elif cmd == "UNPARK":
        v = "FAIL" if os.environ.get("FAKE_VERIFY_FAIL") else "ok"
        print(f"UNPARK ok restored_mib=6864 ms=6600 verify={v}", flush=True)
    elif cmd.startswith("SAVE "):
        print("SAVED 4 4096 1.5", flush=True)
    elif cmd.startswith("RESTORE "):
        print("RESTORED 4 4096 1.5", flush=True)
    elif cmd.startswith("RAM"):
        print("RAM gave_mib=100 parked_mib=0 ram_available_mib=9000 hold=1", flush=True)
    elif cmd == "STOP":
        pass
    elif cmd == "QUIT":
        break
    else:
        print("ERR unknown " + cmd, flush=True)
'''


def meta_file(path: str, n_tokens: int) -> None:
    """A slot .meta with magic, an ident of 4 bytes, the token count and the tokens (the layout handoff_map reads)."""
    ident = b"ID__"
    body = struct.pack("<QQ", 1, len(ident)) + ident + struct.pack("<QQ", 0, n_tokens) + b"\0" * (4 * n_tokens)
    Path(path).write_bytes(body)


class FakeDonor:
    """A tiny donor server: the routes the sequential mode uses.  `fail` maps a route to an HTTP status; `die_midstream` closes
    the answer after its first line; `calls` records the routes in order."""

    def __init__(self, tmp: str):
        self.calls, self.fail, self.die_midstream, self.tmp = [], {}, False, tmp
        self.bodies = {}                  # route -> the last JSON body the route received
        self.encodes = []                 # every /v1/strata/encode body, in order
        self.all = []                     # (route, body) of every call, in order
        donor = self

        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                donor.calls.append(self.path)
                donor.bodies[self.path] = body
                donor.all.append((self.path, body))
                if self.path == "/v1/strata/encode":
                    donor.encodes.append(body)
                if self.path in donor.fail:
                    self.send_response(donor.fail[self.path]); self.send_header("Content-Type", "application/json"); self.end_headers()
                    self.wfile.write(b'{"error": {"message": "refused by the test"}}')
                    return
                if self.path == "/v1/chat/completions" and body.get("strata_prefill"):
                    return self._json({"usage": {"prompt_tokens": 3}})
                if self.path == "/v1/chat/completions":          # the answer: SSE lines (a death closes after the first)
                    self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
                    self.wfile.write(b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n')
                    self.wfile.flush()
                    if donor.die_midstream:
                        self.close_connection = True
                        return
                    self.wfile.write(b'data: {"choices":[{"delta":{"content":"b"}}]}\n\ndata: [DONE]\n\n')
                    return
                if self.path == "/v1/strata/encode":
                    return self._json({"ids": [5, 6, 7]})
                if self.path == "/v1/strata/save_kept":
                    meta_file(os.path.join(donor.tmp, body["file"][:-4] + ".meta"), 258)
                    Path(os.path.join(donor.tmp, body["file"])).write_bytes(b"head")
                    return self._json({"status": "ok", "answer": "SAVEDKEPT"})
                if self.path == "/v1/strata/adopt":
                    return self._json({"status": "ok", "answer": "ADOPTED"})
                if self.path == "/v1/strata/append":
                    return self._json({"status": "ok", "answer": "APPENDED 0 0"})
                if self.path == "/v1/vram":
                    return self._json({"status": "ok", "vram_free_mib": 1000})
                self.send_response(404); self.end_headers()

            def _json(self, obj):
                data = json.dumps(obj).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class FakeHost:
    """The host side, in-process: records every command in `calls` (shared with the donor's calls through one list)."""

    def __init__(self, calls: list, busy: bool = False, saved=None):
        self.calls, self._busy, self.park_fail, self.unpark_verify = calls, busy, None, "ok"
        self.saved = saved
        self.saved_tokens = 1000          # a session beyond the native tail (the map path); tests set it per case
        self.pins = []

    def busy(self):
        return self._busy

    def stop(self):
        self.calls.append("host STOP")

    def save(self, path):
        self.calls.append("host SAVE")
        return {"tokens": self.saved_tokens}

    def restore(self, path):
        self.calls.append("host RESTORE")
        return {}

    def park(self, unpark):
        self.calls.append("host UNPARK" if unpark else "host PARK")
        if not unpark and self.park_fail:
            raise ValueError(self.park_fail)
        return {"verify": self.unpark_verify, "restored_mib": 6864} if unpark else {"freed_mib": 6864}

    def ram(self, mib, release=False):
        self.calls.append("host RAM release" if release else f"host RAM {mib}")
        return {}

    def prompt_ids(self, req):
        return self.prompt

    prompt = None

    def monitor(self, d):
        self.calls.append("pin " + json.dumps(d, sort_keys=True))
        self.pins.append(d)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="seq-test-")
        self.donor = FakeDonor(self.tmp)
        self.calls = []
        self.donor_calls_seen = self.donor.calls
        self.map_py = os.path.join(self.tmp, "fake_map.py")
        Path(self.map_py).write_text(FAKE_MAP)
        self.host = FakeHost(self.calls)
        self.cfg = self.config()
        self.seq = S.Sequential(S.Config(self.cfg), self.host)
        os.environ.pop("FAKE_MAP_FAIL", None)

    def tearDown(self):
        self.donor.close()

    def config(self, **over):
        c = {"model": "deepseek-donor", "donor_url": self.donor.url, "donor_slot_dir": self.tmp, "host_slot_dir": self.tmp,
             "map_cmd": self.map_py, "map_python": sys.executable, "map_device": "auto", "card_mib": 24000, "ram_mib": 65536,
             "donor_reserve_mib": 0, "map_timeout_s": 30, "donor_timeout_s": 10}
        c.update(over)
        return c

    def req(self, stream=True, prefix=None):
        r = {"model": "deepseek-donor", "messages": [{"role": "user", "content": "q"}], "stream": stream}
        if prefix is not None:
            r["strata_assistant_prefix"] = prefix      # refused by the hand-off (see test_prefix_field_is_refused)
        return r

    def answer(self, r):
        ctype, lines = self.seq.serve_donor(r)
        return ctype, b"".join(lines)


class Config(unittest.TestCase):
    def test_off_by_default_and_checked(self):
        with self.assertRaises(ValueError):
            S.Config("nope")
        with self.assertRaises(ValueError):
            S.Config({"model": "d", "donor_url": "http://x", "donor_slot_dir": "rel", "host_slot_dir": "/a", "map_cmd": "/m"})
        with self.assertRaises(ValueError):
            S.Config({"model": "d", "donor_url": "ftp://x", "donor_slot_dir": "/a", "host_slot_dir": "/a", "map_cmd": "/m"})
        with self.assertRaises(ValueError):
            S.Config({"model": "d", "donor_url": "http://x", "donor_slot_dir": "/a", "host_slot_dir": "/a", "map_cmd": "/m",
                      "map_device": "gpu9"})

    def test_sizes_default_from_the_machine(self):
        c = S.Config({"model": "d", "donor_url": "http://x", "donor_slot_dir": "/a", "host_slot_dir": "/a", "map_cmd": "/m"})
        self.assertEqual(c.donor_reserve_mib, 0)
        self.assertEqual(c.map_device, "auto")
        self.assertEqual(c.map_timeout_s, S.DEFAULT_MAP_TIMEOUT_S)
        self.assertEqual(c.tail, 256)


class Pure(unittest.TestCase):
    def test_donor_body_uses_the_donor_default_temperature(self):
        cfg = S.Config(dict(model="d", donor_url="http://x", donor_slot_dir="/a", host_slot_dir="/a", map_cmd="/m.py",
                            card_mib=1, ram_mib=None))
        self.assertEqual(S.donor_body(cfg, {"model": "d", "messages": []})["temperature"], 1.0)
        self.assertEqual(S.donor_body(cfg, {"model": "d"})["min_p"], 0.05)
        self.assertEqual(S.donor_body(cfg, {"model": "d"})["top_p"], 0.95)
        self.assertEqual(S.donor_body(cfg, {"model": "d", "top_p": 1.0})["top_p"], 1.0)   # the client's own value wins
        self.assertEqual(S.donor_body(cfg, {"model": "d", "temperature": 0})["temperature"], 0)   # the client's own value wins
        self.assertEqual(S.donor_body(cfg, {"model": "d", "temperature": None})["temperature"], 1.0)

    def test_head_body_is_a_non_empty_template_start_that_prefills(self):
        b = S.head_body({"model": "d", "messages": [{"role": "user", "content": "q"}], "stream": True, "max_tokens": 900})
        # the donor refuses an empty messages list (400 "messages must be a non-empty list"): the head must carry one turn
        self.assertIsInstance(b["messages"], list)
        self.assertGreaterEqual(len(b["messages"]), 1)
        self.assertEqual(b["messages"], [{"role": "system", "content": ""}])   # the template's start: no user turn, no question
        self.assertNotIn("q", json.dumps(b["messages"]))
        self.assertEqual(S.head_body({"model": "d", "messages": []})["messages"], [{"role": "system", "content": ""}])   # an empty request too
        self.assertEqual((b["max_tokens"], b["stream"], b["strata_prefill"]), (1, False, True))

    def test_last_user_turn_is_the_question(self):
        self.assertEqual(S.last_user_text({"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                                                        {"role": "user", "content": "c"}]}), "c")
        self.assertEqual(S.last_user_text({"messages": [{"role": "user", "content": [{"type": "text", "text": "x"}]}]}), "x")
        with self.assertRaises(S.HandoffFailed):
            S.last_user_text({"messages": [{"role": "assistant", "content": "b"}]})

    def test_head_token_count_reads_the_meta(self):
        p = os.path.join(tempfile.mkdtemp(), "h.meta")
        meta_file(p, 258)
        self.assertEqual(S.head_token_count(p), 258)

    def test_map_argv_uses_device_and_head_len(self):
        c = S.Config({"model": "d", "donor_url": "http://x", "donor_slot_dir": "/a", "host_slot_dir": "/a", "map_cmd": "/m/cli.py",
                      "map_python": "/py", "map_wrapper": ["systemd-run", "--scope"]})
        a = S.map_argv(c, S.map_wrapper_for(c), "/q.bin", "/h.bin", 258, "/p.ids", "/o.bin")
        self.assertEqual(a[:3], ["systemd-run", "--scope", "/py"])
        self.assertEqual(a[a.index("--device") + 1], "auto")
        self.assertEqual(a[a.index("--head-len") + 1], "258")
        self.assertEqual(a[a.index("--tail") + 1], "256")

    def test_map_cap_is_computed_from_free_ram(self):
        c = S.Config({"model": "d", "donor_url": "http://x", "donor_slot_dir": "/a", "host_slot_dir": "/a", "map_cmd": "/m/cli.py"})
        cap = S.map_cap_mib(c)
        m = S.meminfo_mib()
        self.assertEqual(cap, int(m["MemAvailable"] - m["MemTotal"] * S.OS_HEADROOM_FRACTION))
        w = S.map_wrapper_for(c)
        self.assertEqual(w[:2], ["systemd-run", "--scope"])
        self.assertIn(f"MemoryMax={cap}M", w)
        c2 = S.Config({"model": "d", "donor_url": "http://x", "donor_slot_dir": "/a", "host_slot_dir": "/a", "map_cmd": "/m/cli.py",
                       "map_mem_mib": 4096})
        self.assertIn("MemoryMax=4096M", S.map_wrapper_for(c2))
        with self.assertRaises(ValueError):
            S.Config({"model": "d", "donor_url": "http://x", "donor_slot_dir": "/a", "host_slot_dir": "/a", "map_cmd": "/m/cli.py",
                      "map_mem_mib": 0})

    def test_prefix_rule(self):
        self.assertTrue(S.prefix_of([1, 2], [1, 2, 3]))
        self.assertFalse(S.prefix_of([1, 9], [1, 2, 3]))
        self.assertFalse(S.prefix_of([1, 2, 3, 4], [1, 2]))

    def test_is_donor_by_model_name(self):
        seq = S.Sequential(S.Config({"model": "d", "donor_url": "http://x", "donor_slot_dir": "/a", "host_slot_dir": "/a", "map_cmd": "/m"}), FakeHost([]))
        self.assertTrue(seq.is_donor({"model": "d"}))
        self.assertFalse(seq.is_donor({"model": "qwen"}))


class HandOff(Base):
    def test_order_pins_and_stream(self):
        ctype, body = self.answer(self.req())
        self.assertEqual(ctype, "text/event-stream")
        self.assertIn(b'"content":"b"', body)
        self.assertIn(b"[DONE]", body)
        self.assertEqual(self.donor.calls, ["/v1/chat/completions", "/v1/strata/save_kept", "/v1/strata/encode",
                                            "/v1/strata/adopt", "/v1/vram", "/v1/strata/encode", "/v1/strata/append",
                                            "/v1/chat/completions"])
        pins = [c for c in self.calls if c.startswith("pin")]
        self.assertEqual(pins[0], 'pin {"active": true, "phase": "read"}')
        self.assertEqual(pins[1], 'pin {"active": true, "phase": "write"}')
        self.assertEqual(pins[-1], 'pin {"active": false}')
        host = [c for c in self.calls if c.startswith("host")]
        self.assertEqual(host[:3], ["host SAVE", "host RAM 65536", "host PARK"])   # RAM give-back before PARK (a parked engine refuses RAM)
        self.assertTrue(self.seq.held is not None)

    def test_stop_before_save_when_a_request_runs(self):
        self.host._busy = True
        self.answer(self.req())
        self.assertEqual(self.calls[:2], ["host STOP", "host SAVE"])

    def test_map_gets_device_auto_and_adopt_follows(self):
        self.answer(self.req())
        self.assertIn("/v1/strata/adopt", self.donor.calls)
        self.assertTrue(any(f.startswith("hyb_") and f.endswith(".bin") for f in os.listdir(self.tmp)))

    def test_park_refused_is_502_reason_and_no_donor_work(self):
        self.host.park_fail = "ERR parked by the test"
        with self.assertRaises(S.HandoffFailed) as cm:
            self.seq.serve_donor(self.req())
        self.assertIn("ERR parked by the test", str(cm.exception))
        self.assertEqual(self.donor.calls, [])                          # the donor was never called
        self.assertIsNone(self.seq.held)
        self.assertIn("pin {\"active\": false}", " ".join(self.calls))  # pins off

    def test_map_failure_unparks_host(self):
        os.environ["FAKE_MAP_FAIL"] = "1"
        try:
            with self.assertRaises(S.HandoffFailed) as cm:
                self.seq.serve_donor(self.req())
        finally:
            os.environ.pop("FAKE_MAP_FAIL", None)
        self.assertIn("the map failed", str(cm.exception))
        self.assertIn("host UNPARK", self.calls)                        # best effort: Qwen keeps serving
        self.assertNotIn("/v1/strata/adopt", self.donor.calls)
        self.assertIsNone(self.seq.held)

    def test_adopt_failure_unparks_host(self):
        self.donor.fail["/v1/strata/adopt"] = 500
        with self.assertRaises(S.HandoffFailed) as cm:
            self.seq.serve_donor(self.req())
        self.assertIn("/v1/strata/adopt", str(cm.exception))
        self.assertIn("host UNPARK", self.calls)

    def test_donor_dies_before_answer(self):
        self.donor.fail["/v1/chat/completions"] = 503                  # the answer's route refuses
        with self.assertRaises(S.HandoffFailed) as cm:
            self.seq.serve_donor(self.req())
        self.assertIn("refused", str(cm.exception))
        self.assertEqual(self.seq.writing, False)

    def test_donor_dies_mid_answer_is_an_error_event(self):
        self.donor.die_midstream = True
        ctype, lines = self.seq.serve_donor(self.req())
        with self.assertRaises(S.HandoffFailed):
            list(lines)
        self.assertFalse(self.seq.writing)

    def test_donor_unreachable_is_failure(self):
        cfg = self.config(donor_url="http://127.0.0.1:9")               # nothing listens there
        seq = S.Sequential(S.Config(cfg), self.host)
        with self.assertRaises(S.HandoffFailed):
            seq.serve_donor(self.req())
        self.assertIn("host UNPARK", self.calls)


class NativeTail(Base):
    """A session within the donor's native tail (cfg.tail) skips the map, ADOPT and the head read: the donor reads the chat."""

    def test_short_session_reads_natively_without_the_converter(self):
        self.host.saved_tokens = self.seq.cfg.tail
        os.environ["FAKE_MAP_FAIL"] = "1"               # a converter run would fail the hand-off: none may run
        try:
            ctype, body = self.answer(self.req())
        finally:
            os.environ.pop("FAKE_MAP_FAIL", None)
        self.assertIn(b"[DONE]", body)
        self.assertEqual(self.donor.calls, ["/v1/vram", "/v1/chat/completions"])
        self.assertFalse(any(f.startswith(("hyb_", "pre_", "head_")) for f in os.listdir(self.tmp)))
        self.assertIsNotNone(self.seq.held)             # the host stays parked while the donor holds the card

    def test_boundary_is_the_tail_itself(self):
        self.host.saved_tokens = self.seq.cfg.tail + 1
        self.answer(self.req())
        self.assertIn("/v1/strata/adopt", self.donor.calls)

    def test_prefix_field_is_refused(self):
        """(c) a request carrying strata_assistant_prefix is refused before any step: no SAVE, no PARK, no donor call."""
        with self.assertRaises(S.HandoffFailed) as cm:
            self.seq.serve_donor(self.req(prefix="The three facts you asked me to remember are:"))
        self.assertIn("strata_assistant_prefix", str(cm.exception))
        self.assertEqual(self.calls, [])
        self.assertEqual(self.donor.calls, [])
        self.assertIsNone(self.seq.held)

    def test_long_session_maps_its_own_text_then_reads_the_question_natively(self):
        """(a) a session of 290 tokens: the converter gets the session's own ids (the donor's encode of the session text), no
        caller text and no prefix flag; after ADOPT the question is APPENDed (natively), then the donor answers."""
        self.host.saved_tokens = 290
        self.answer(self.req())
        self.assertEqual(self.donor.calls[:4], ["/v1/chat/completions", "/v1/strata/save_kept", "/v1/strata/encode", "/v1/strata/adopt"])
        self.assertEqual(self.donor.encodes, [{"text": "the host session text\n"}, {"text": "q"}])   # the session's text, then the question
        heads = [b for p, b in self.donor.all if p == "/v1/chat/completions" and b.get("strata_prefill")]
        self.assertEqual(heads[0]["messages"], [{"role": "system", "content": ""}])                      # the head: the template's start
        argv_file = [f for f in os.listdir(self.tmp) if f.startswith("hyb_") and f.endswith(".bin.argv")][0]
        argv = json.loads(Path(self.tmp, argv_file).read_text())
        self.assertIn("--session-ids", argv)
        self.assertNotIn("--prefix-ids", argv)
        self.assertFalse(any("prefix" in a for a in argv))
        self.assertTrue(any(f.startswith("ses_") and f.endswith(".ids") for f in os.listdir(self.tmp)))
        self.assertEqual(self.donor.bodies["/v1/strata/append"]["ids"], [5, 6, 7, 5, 6, 7])   # the rest (P0 = head) + the question
        self.assertLess(self.donor.calls.index("/v1/vram"), self.donor.calls.index("/v1/strata/append"))
        self.assertEqual(self.donor.calls[-1], "/v1/chat/completions")
        self.assertEqual(self.donor.bodies["/v1/chat/completions"]["messages"], [{"role": "user", "content": "q"}])

    def test_save_without_a_token_count_is_a_failure(self):
        self.host.save = lambda path: {}
        with self.assertRaises(S.HandoffFailed) as cm:
            self.seq.serve_donor(self.req())
        self.assertIn("no token count", str(cm.exception))
        self.assertEqual(self.donor.calls, [])
        self.assertIsNone(self.seq.held)


class HandBack(Base):
    def test_hand_back_without_reuse(self):
        self.answer(self.req())
        self.calls.clear()
        self.donor.calls.clear()
        self.host.prompt = [9, 9, 9]                                    # not the saved ids (1,2,3)
        self.seq.before_host_request({"model": "qwen", "messages": []})
        self.assertEqual(self.donor.calls, ["/v1/vram"])
        self.assertEqual(self.calls[:2], ["host UNPARK", "host RAM release"])
        self.assertNotIn("host RESTORE", self.calls)
        self.assertIsNone(self.seq.held)

    def test_hand_back_with_reuse(self):
        self.answer(self.req())
        self.calls.clear()
        self.host.prompt = [1, 2, 3, 4, 5]                              # starts with the saved ids
        self.seq.before_host_request({"model": "qwen", "messages": []})
        self.assertEqual(self.calls[:3], ["host UNPARK", "host RESTORE", "host RAM release"])

    def test_no_hand_back_when_donor_does_not_hold(self):
        self.seq.before_host_request({"model": "qwen"})
        self.assertEqual(self.calls, [])
        self.assertEqual(self.donor.calls, [])

    def test_verify_fail_on_unpark(self):
        self.answer(self.req())
        self.host.unpark_verify = "FAIL"
        self.calls.clear()
        with self.assertRaises(S.HandoffFailed) as cm:
            self.seq.before_host_request({"model": "qwen"})
        self.assertIn("verify", str(cm.exception))
        self.assertIsNone(self.seq.held)                                 # Qwen is served next time (no hold left)

    def test_donor_vram_refusal_on_hand_back(self):
        self.answer(self.req())
        self.donor.fail["/v1/vram"] = 400
        self.calls.clear()
        with self.assertRaises(S.HandoffFailed):
            self.seq.before_host_request({"model": "qwen"})
        self.assertIn("host UNPARK", self.calls)


class RealEngine(unittest.TestCase):
    """The StrataEngine's PARK / UNPARK / SAVE / RESTORE / RAM protocol against a fake engine process."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="seq-eng-")
        self.script = os.path.join(self.dir, "fake_engine")
        Path(self.script).write_text("#!" + sys.executable + "\n" + FAKE_ENGINE)
        os.chmod(self.script, 0o755)

    def engine(self):
        eng = StrataEngine(self.script, [])
        self.addCleanup(lambda: eng.proc.kill() if eng.proc and eng.proc.poll() is None else None)
        return eng

    def test_park_unpark_replies(self):
        eng = self.engine()
        out = eng.park(False)
        self.assertEqual((out["freed_mib"], out["ms"]), (6864, 281))
        back = eng.park(True)
        self.assertEqual((back["verify"], back["restored_mib"]), ("ok", 6864))

    def test_park_refused_is_value_error(self):
        os.environ["FAKE_PARK_REFUSE"] = "1"
        self.addCleanup(os.environ.pop, "FAKE_PARK_REFUSE", None)
        eng = self.engine()
        with self.assertRaises(ValueError) as cm:
            eng.park(False)
        self.assertIn("parked", str(cm.exception))

    def test_service_host_runs_the_sequence_on_the_engine(self):
        eng = self.engine()
        host = S.ServiceHost(eng, threading.Lock(), 5, lambda r: None, lambda d: None)
        host.stop()
        self.assertIsInstance(host.save(os.path.join(self.dir, "qs.bin")), dict)
        self.assertEqual(host.park(False)["freed_mib"], 6864)
        self.assertEqual(host.park(True)["verify"], "ok")
        self.assertEqual(host.ram(None, release=True)["gave_mib"], 100)


if __name__ == "__main__":
    unittest.main()
