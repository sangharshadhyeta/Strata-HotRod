"""serve/test_duo_engine.py - the duo adapter (serve/duo_engine.py) over a fake strata-duo process: its tagged lines
demultiplexed to the two lanes, commands prefixed with the tag, the hand-over lines and the donor's lines driving the
donor pins (donor_mark), and an engine that dies or never starts.

    python -m unittest serve.test_duo_engine
"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path

from serve import duo_engine
from serve.server import EngineDied, donor_mark

# a fake strata-duo: "qwen: READY" and "ds4: READY" at start; GEN answers T lines then DONE; the donor's GEN is preceded
# by the front end's hand-over line; ECHO answers ECHOED; CRASH ends the process; QUIT ends it cleanly
FAKE = r'''
import os, sys
mode = sys.argv[1] if len(sys.argv) > 1 else ""
if mode == "early":
    print("qwen: INFO engine=0.9", flush=True)
    sys.exit(4)
print("qwen: INFO engine=0.9", flush=True)
print("qwen: READY 4096", flush=True)
print("ds4: READY 2048 stop", flush=True)
active = "qwen"
for line in sys.stdin:
    tag, _, cmd = line.rstrip("\n").partition(" ")
    if cmd.startswith("ECHO "):
        print(f"{tag}: ECHOED {cmd[5:]}", flush=True)
    elif cmd == "CRASH":
        os._exit(3)
    elif cmd == "QUIT":
        break
    elif cmd.startswith("GEN "):
        if tag != active:
            print(f"duo: hand-over {active} -> {tag}", flush=True)
            active = tag
        if tag == "ds4":
            print("ds4: PP 10 20 100", flush=True)
        print(f"{tag}: T 101", flush=True)
        print(f"{tag}: T 102", flush=True)
        print(f"{tag}: DONE 2 3 1.0 2.0 length", flush=True)
'''


class Duo(unittest.TestCase):
    """One fake duo process per test; the donor pins are recorded in self.pins (what donor_mark is given)."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="duo-fake-")
        cls.script = os.path.join(cls.dir, "fake_duo.py")
        Path(cls.script).write_text(FAKE, encoding="utf-8")

    def make(self, mode: str = "", donor_model: str | None = "donor-x"):
        self.pins = []
        self.eng = duo_engine.DuoEngine(sys.executable, [self.script, mode], donor_model=donor_model,
                                        on_donor=self.pins.append)
        self.addCleanup(self.eng.close)
        return self.eng

    def tokens(self, lane: str):
        sampling = {"_strata_lane": lane} if lane else {}
        return [t for t in self.eng.generate([1, 2, 3], 2, sampling, threading.Event()) if t is not None]


class Demux(Duo):
    def test_ready_per_lane(self):
        eng = self.make()
        self.assertEqual(eng.lanes["qwen"].max_context, 4096)
        self.assertEqual(eng.lanes["ds4"].max_context, 2048)
        self.assertTrue(eng.lanes["ds4"].can_stop)
        self.assertTrue(eng.alive())
        self.assertEqual(eng.max_context, 4096)            # the host's, as Service reads it

    def test_commands_are_prefixed_and_replies_go_to_their_lane(self):
        eng = self.make()
        eng.lanes["ds4"]._write_line("ECHO hello")
        self.assertEqual(eng.lanes["ds4"].lines.get(timeout=5), "ECHOED hello")
        eng.lanes["qwen"]._write_line("ECHO other")
        self.assertEqual(eng.lanes["qwen"].lines.get(timeout=5), "ECHOED other")

    def test_host_request_uses_the_host_lane(self):
        self.make()
        self.assertEqual(self.tokens(""), [101, 102])
        self.assertEqual(self.eng.cur.tag, "qwen")
        self.assertEqual(self.pins, [])                      # no donor, no pin

    def test_lane_of_names_the_donor_by_model(self):
        eng = self.make(donor_model="donor-x")
        self.assertEqual(eng.lane_of({"model": "donor-x"}), "ds4")
        self.assertEqual(eng.lane_of({"model": "qwen"}), "qwen")
        self.assertEqual(eng.lane_of(None), "qwen")
        no_donor = duo_engine.DuoEngine(sys.executable, [self.script], donor_model=None)
        self.addCleanup(no_donor.close)
        self.assertEqual(no_donor.lane_of({"model": "donor-x"}), "qwen")


class Pins(Duo):
    def test_donor_request_pins_read_then_write_then_closes(self):
        self.make()
        self.assertEqual(self.tokens("ds4"), [101, 102])
        self.assertEqual(self.eng.cur.tag, "ds4")
        self.assertEqual(self.pins[0], {"active": True, "phase": "read"})          # the hand-over: the donor reads
        self.assertEqual(self.pins[1]["ctx"]["tokens"], 10)                       # its PP line: the context fill
        self.assertEqual(self.pins[1]["rates"]["read"], 100.0)                    # 10 tokens in 100 ms
        self.assertEqual(self.pins[2], {"active": True, "phase": "write"})        # its first token: it writes
        self.assertEqual(self.pins[3], {"active": False})                         # its DONE: unpinned
        self.assertEqual(len(self.pins), 4)

    def test_hand_back_to_host_leaves_nothing_open(self):
        self.make()
        self.tokens("ds4")
        n = len(self.pins)
        self.tokens("")                                       # the host takes the card back
        self.assertEqual(len(self.pins), n)                   # the donor's pin was closed at its DONE already
        self.assertEqual(self.pins[-1], {"active": False})

    def test_no_pins_without_a_callback(self):
        eng = duo_engine.DuoEngine(sys.executable, [self.script, ""], donor_model="donor-x", on_donor=None)
        self.addCleanup(eng.close)
        self.assertEqual([t for t in eng.generate([1], 2, {"_strata_lane": "ds4"}, threading.Event()) if t is not None],
                         [101, 102])


class Death(Duo):
    def test_dead_engine_is_not_alive_and_a_request_is_refused(self):
        eng = self.make()
        eng.lanes["qwen"]._write_line("CRASH")
        deadline = time.monotonic() + 5
        while eng.alive() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(eng.alive())
        self.assertIn("exit code", eng.death_note())
        with self.assertRaises(EngineDied):
            self.tokens("")

    def test_restart_starts_the_process_again(self):
        eng = self.make()
        eng.lanes["qwen"]._write_line("CRASH")
        deadline = time.monotonic() + 5
        while eng.alive() and time.monotonic() < deadline:
            time.sleep(0.05)
        eng.restart()
        self.assertTrue(eng.alive())
        self.assertEqual(self.tokens("ds4"), [101, 102])

    def test_an_engine_that_never_starts_is_an_engine_died(self):
        with self.assertRaises(EngineDied):
            self.make("early")


class DonorMark(unittest.TestCase):
    """donor_mark is the Monitor route's logic: the same state, the same ValueError for a bad field."""

    def svc(self):
        return types.SimpleNamespace(donor_lock=threading.Lock(), donor_spans=__import__("collections").deque(maxlen=50),
                                     donor_rates={}, donor_ctx={}, donor_active=False, donor_model="donor-x")

    def test_open_change_close(self):
        s = self.svc()
        self.assertEqual(donor_mark(s, {"active": True, "phase": "read"}), {"active": True, "phase": "read"})
        self.assertEqual(donor_mark(s, {"active": True, "phase": "write"}), {"active": True, "phase": "write"})
        self.assertEqual([x.get("phase") for x in s.donor_spans], ["read", "write"])
        self.assertIsNotNone(s.donor_spans[0]["end"])
        self.assertEqual(donor_mark(s, {"active": False}), {"active": False, "phase": "write"})
        self.assertIsNotNone(s.donor_spans[-1]["end"])

    def test_bad_field_is_a_value_error(self):
        with self.assertRaises(ValueError):
            donor_mark(self.svc(), {"active": True, "phase": "decode"})
        with self.assertRaises(ValueError):
            donor_mark(self.svc(), {"rates": {"read": -1}})


if __name__ == "__main__":
    unittest.main()
