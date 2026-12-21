"""serve/test_donor_load.py - the Monitor's donor Load / Unload (step mode): Load unloads Qwen first, then starts the donor on its solo
profile with the computed store and cap; a turn in flight refuses both; Unload stops the donor through its launcher (exact PIDs).
The host and the launcher are fakes: nothing is started.

    python -m unittest serve.test_donor_load
"""
import unittest
from types import SimpleNamespace
from unittest import mock

from serve import step_mode
from serve.sequential import HandoffFailed

SOLO = {"args": ["--max-context", "65536"], "env": {"DS4_RING": "32", "STRATA_ROUTE_RESIDENT_EDGE": "1"}}


class FakeHost:
    def __init__(self, log, busy=False, unload_reply="unloaded"):
        self.log, self._busy, self.reply = log, busy, unload_reply

    def busy(self):
        return self._busy

    def unload(self):
        self.log.append("unload")
        return self.reply


class FakeLaunch:
    def __init__(self, log):
        self.log = log
        self.started = None

    def start(self, args, env, store_gb, cap_mib, settings=None, context=None):
        self.log.append("start")
        self.started = (args, env, store_gb, cap_mib)
        return {"server_pid": 4242, "store_gb": store_gb, "cap_mib": cap_mib}

    def stop(self):
        self.log.append("stop")
        return {"stopped": [4242]}


def mode(host_busy=False, unload_reply="unloaded"):
    log = []
    m = step_mode.StepMode.__new__(step_mode.StepMode)
    m.log = log
    m.view = SimpleNamespace(thread=None)
    m.host = FakeHost(log, busy=host_busy, unload_reply=unload_reply)
    m.launch = FakeLaunch(log)
    m.cfg = SimpleNamespace(profile="solo", profiles={"solo": SOLO})
    return m


MEM = {"MemTotal": 32000, "MemAvailable": 20000}


class DonorLoadUnload(unittest.TestCase):
    def test_load_unloads_qwen_first_then_starts_the_solo_profile(self):
        m = mode()
        with mock.patch.object(step_mode, "meminfo_mib", return_value=MEM):
            rec = m.load_donor()
        self.assertEqual(m.log, ["unload", "start"])                       # the order: Qwen goes first
        args, env, store, cap = m.launch.started
        self.assertEqual(args, SOLO["args"])
        self.assertEqual(env, SOLO["env"])                                 # the donor's own profile, nothing else
        self.assertGreater(store, 0)
        self.assertGreater(cap, 0)
        self.assertEqual(rec["server_pid"], 4242)

    def test_a_turn_in_flight_refuses_load_before_anything_happens(self):
        m = mode(host_busy=True)
        with self.assertRaises(HandoffFailed):
            m.load_donor()
        self.assertEqual(m.log, [])                                        # no unload, no start

    def test_a_donor_writing_refuses_load_and_unload(self):
        m = mode()
        m.view.thread = object()                                           # the step's donor view runs
        with self.assertRaises(HandoffFailed):
            m.load_donor()
        with self.assertRaises(HandoffFailed):
            m.unload_donor()
        self.assertEqual(m.log, [])

    def test_a_host_that_does_not_unload_keeps_the_donor_down(self):
        m = mode(unload_reply="busy")
        with mock.patch.object(step_mode, "meminfo_mib", return_value=MEM):
            with self.assertRaises(HandoffFailed):
                m.load_donor()
        self.assertEqual(m.log, ["unload"])                                # no start after a failed unload

    def test_unload_stops_the_donor_through_its_launcher_and_never_touches_qwen(self):
        m = mode()
        m.unload_donor()
        self.assertEqual(m.log, ["stop"])                                  # the launcher's exact-PID stop; the host is not unloaded


DONOR_KEYS = ["donor.load", "donor.unload", "donor.loading", "donor.unloading", "donor.loadTitle", "donor.readyTitle",
              "donor.loadingTitle", "donor.unloadingTitle", "donor.loadConfirm", "donor.loadGo", "donor.cancel", "donor.loaded",
              "donor.unloaded", "donor.failed"]


class DonorLoadPage(unittest.TestCase):
    def test_the_reload_key_exists_and_every_locale_has_the_donor_strings(self):
        import json
        from pathlib import Path
        web = Path(__file__).resolve().parent / "web"
        html = (web / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="ds-reload"', html)                              # the About page's Reload key (the Load button is gone)
        self.assertNotIn('id="ds-load-btn"', html)
        for f in sorted((web / "locales").glob("*.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            for k in DONOR_KEYS:
                self.assertIn(k, d, f"{f.name} lacks {k}")


if __name__ == "__main__":
    unittest.main()
