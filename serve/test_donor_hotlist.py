"""Unit tests of the donor's hot list (serve/donor_start.py): the merge rule, the argument handling, and one round trip with a real
fake donor process on port 8185 (it reads the list it is given, adds this run's counts, saves them at SIGTERM as the engine does at
QUIT; the launcher then merges the run into the list for the next start)."""
import array
import json
import os
import sys
import tempfile
import textwrap
import time
import unittest
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from serve import donor_start as DS  # noqa: E402

PORT = 8185
MODEL = "fake-donor-hotlist"


def u32(*xs):
    return array.array("I", xs).tobytes()


def counts(b):
    a = array.array("I")
    a.frombytes(b)
    return list(a)


class MergeRule(unittest.TestCase):
    def test_no_earlier_list_is_this_run(self):
        m, info = DS.merge_hotlist(b"", u32(3, 0, 5))
        self.assertEqual(counts(m), [3, 0, 5])
        self.assertFalse(info["kept"])

    def test_no_use_keeps_the_list(self):
        s = u32(4, 0, 9)
        m, info = DS.merge_hotlist(s, s)
        self.assertEqual(m, s)
        self.assertTrue(info["kept"])

    def test_history_fades_by_the_share_of_new_use(self):
        # history 10, run 10: the history keeps half (H / (H + R)), the run adds its counts
        m, _ = DS.merge_hotlist(u32(10, 0), u32(12, 10))
        self.assertEqual(counts(m), [round(10 * 0.5) + 2, 10])

    def test_a_long_run_overrides_the_old_habit(self):
        m, info = DS.merge_hotlist(u32(100, 0), u32(100 + 0, 900))
        self.assertEqual(info["run"], 900)
        self.assertEqual(counts(m)[1], 900)      # the new expert takes the whole run
        self.assertLess(counts(m)[0], 100)       # the old expert faded

    def test_count_that_went_down_is_taken_as_this_runs_own(self):
        m, info = DS.merge_hotlist(u32(7, 7), u32(2, 3))
        self.assertEqual(counts(m), [2, 3])
        self.assertFalse(info["kept"])

    def test_size_change_is_taken_as_this_runs_own(self):
        m, _ = DS.merge_hotlist(u32(1, 2, 3), u32(4, 5))
        self.assertEqual(counts(m), [4, 5])

    def test_no_end_file_keeps_the_start_list(self):
        s = u32(5, 6)
        m, info = DS.merge_hotlist(s, b"")
        self.assertEqual(m, s)
        self.assertTrue(info["kept"])


class Args(unittest.TestCase):
    def test_option_removed_with_its_value(self):
        self.assertEqual(DS.without_option(["--pack", "p", "--expert-profile", "x", "--max-context", "1"], "--expert-profile"),
                         ["--pack", "p", "--max-context", "1"])

    def test_bad_hotlist_is_a_config_error(self):
        cfg = {"command": ["x"], "info": "/tmp/i", "health_url": "http://127.0.0.1:1/", "health_model": "m", "log": "/tmp/l",
               "hotlist": ""}
        with self.assertRaises(ValueError):
            DS.DonorLaunch(cfg)


class RoundTrip(unittest.TestCase):
    """Two starts through the real launcher path (a fake launcher script starts a fake donor process on port 8185)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="hotlist_")
        os.makedirs(os.path.join(self.tmp, "serve"))
        self.server = os.path.join(self.tmp, "serve", "server.py")
        with open(self.server, "w") as f:
            f.write(textwrap.dedent(f"""\
                import array, http.server, json, os, signal, sys
                port = int(sys.argv[sys.argv.index("--port") + 1])
                prof = sys.argv[sys.argv.index("--expert-profile") + 1] if "--expert-profile" in sys.argv else None
                a = array.array("I")
                if prof and os.path.exists(prof):
                    a.frombytes(open(prof, "rb").read())
                a = array.array("I", a) if a else array.array("I", [0, 0, 0, 0])
                def save(*_):
                    # this run: one more use for expert 2 each start, three for expert 0 (the engine's counts are cumulative)
                    b = array.array("I", a)
                    b[2] += 1
                    b[0] += 3
                    if prof:
                        open(prof + ".tmp", "wb").write(b.tobytes()); os.replace(prof + ".tmp", prof)
                    os._exit(0)
                signal.signal(signal.SIGTERM, save)
                class H(http.server.BaseHTTPRequestHandler):
                    def log_message(self, *a): pass
                    def do_GET(self):
                        body = json.dumps({{"status": "ok", "model": "{MODEL}"}}).encode()
                        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
                http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
                """))
        self.launcher = os.path.join(self.tmp, "launcher.py")
        with open(self.launcher, "w") as f:
            f.write(textwrap.dedent(f"""\
                import json, os, subprocess, sys
                args = os.environ["EXTRA_ARGS"].split()
                subprocess.Popen([sys.executable, {self.server!r}, "--port", "{PORT}"] + args, start_new_session=True,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                open({os.path.join(self.tmp, 'info.json')!r}, "w").write(json.dumps({{"pid": os.getpid()}}))
                """))
        self.hot = os.path.join(self.tmp, "donor-hotlist.bin")
        self.cfg = {"command": [sys.executable, self.launcher], "info": os.path.join(self.tmp, "info.json"),
                    "log": os.path.join(self.tmp, "donor.log"), "port": PORT, "health_url": f"http://127.0.0.1:{PORT}/health",
                    "health_model": MODEL, "ready_timeout_s": 60, "stop_wait_s": 20, "hotlist": self.hot}

    def tearDown(self):
        for p in DS.server_pids(PORT):
            DS._signal(p, 9)

    def start(self, dl):
        return dl.start(["--pack", self.tmp], {}, 1, 1000)

    def test_list_is_loaded_and_merged_at_stop(self):
        dl = DS.DonorLaunch(self.cfg)
        self.start(dl)
        try:
            with urllib.request.urlopen(self.cfg["health_url"], timeout=3) as r:
                self.assertIn(MODEL, r.read().decode())
        finally:
            out1 = dl.stop()
        self.assertEqual(out1["hotlist"]["history"], 0)           # the first start had no list
        self.assertEqual(counts(DS.read_bytes(self.hot)), [3, 0, 1, 0])
        dl2 = DS.DonorLaunch(self.cfg)
        self.start(dl2)
        time.sleep(0.2)
        out2 = dl2.stop()
        self.assertEqual(out2["hotlist"]["history"], 4)           # the second start's list was read back
        h, r = 4, 4
        s = [3, 0, 1, 0]
        run = [3, 0, 1, 0]
        expect = [round(x * h / (h + r)) + d for x, d in zip(s, run)]
        self.assertEqual(counts(DS.read_bytes(self.hot)), expect)
        self.assertTrue(os.path.exists(self.cfg["info"]) is False)


if __name__ == "__main__":
    unittest.main()
