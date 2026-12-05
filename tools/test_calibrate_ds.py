"""Tests for tools/calibrate_ds.py (DeepSeek's DS4_READERS calibration) that need no GPU, no engine and no network.

    python3 -I tools/test_calibrate_ds.py

The server-up case binds a listening socket on 127.0.0.1 (loopback only) and closes it again.
"""
from __future__ import annotations

import json
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "dsv41"))
sys.path.insert(0, str(ROOT))
import calibrate_ds as DS  # noqa: E402

DECODE_LINE = ("maya ds4 serve: prompt 2048 tokens = 0 reused + 2048 read in 1234 ms (1660.00 tok/s), 64 generated in "
               "5000 ms (12.80 tok/s); CPU lane 3.1% of the experts")
STREAM_LINE = ("ds4 prompt stream, CUDA0: 2048 tokens in 9876 ms; 1234 experts streamed: 1000 from the files (12.3 GB, "
               "3.41 GB/s: 10.0 GB from the disk unbuffered, 2.3 GB through the page cache), 234 from RAM (1.0 GB); "
               "3 likely ones queued early, 1 of them unpicked; the compute waited 55 ms for reads")


def leg(read, decode=12.0, probe="p1", reused=0):
    return {"read": read, "decode": decode, "probe": probe, "reused": reused}


class ParseTests(unittest.TestCase):
    def test_decode_line_fields(self):
        d = DS.parse_decode_line(DECODE_LINE)
        self.assertEqual(d, {"reused": 0, "read": 2048, "prompt_ms": 1234.0, "generated": 64, "gen_ms": 5000.0,
                             "decode_tok_s": 12.8})

    def test_decode_line_ignores_other_lines(self):
        self.assertIsNone(DS.parse_decode_line("DONE 64 2048 1234.0 5000.0 stop 0 0 0 0 0"))
        self.assertIsNone(DS.parse_decode_line("ds4 prompt stream, CUDA0: 1 tokens in 2 ms;"))
        self.assertIsNone(DS.parse_decode_line("maya ds4 serve: prompt broken"))

    def test_stream_line_fields(self):
        s = DS.parse_stream_line(STREAM_LINE)
        self.assertEqual(s, {"tokens": 2048, "ms": 9876.0, "gb": 12.3, "gbs": 3.41})

    def test_stream_line_ignores_other_lines(self):
        self.assertIsNone(DS.parse_stream_line(DECODE_LINE))
        self.assertIsNone(DS.parse_stream_line("ds4 prompt stream, CUDA0: broken"))

    def test_read_rate_sums_devices(self):
        rate = DS.read_rate([{"ms": 9876.0, "gb": 12.3}, {"ms": 1000.0, "gb": 3.0}])
        self.assertAlmostEqual(rate, 15.3 / 10.876, places=6)
        self.assertIsNone(DS.read_rate([]))


class ChoiceTests(unittest.TestCase):
    def test_default_follows_hardware_threads_within_8_32(self):
        self.assertEqual(DS.default_readers(12), 12)
        self.assertEqual(DS.default_readers(4), 8)
        self.assertEqual(DS.default_readers(64), 32)

    def test_neighbours_are_the_grid_values_around_the_default(self):
        self.assertEqual(DS.neighbours(12), [8, 16])
        self.assertEqual(DS.neighbours(8), [16])
        self.assertEqual(DS.neighbours(16), [8, 32])
        self.assertEqual(DS.neighbours(32), [16])
        self.assertEqual(DS.neighbours(4), [8])

    def test_gain_above_noise_adopts(self):
        a = [leg(10.0), leg(10.1)]
        b = [leg(11.0), leg(11.05)]
        res = DS.arbitrate(a, b)
        self.assertTrue(res["adopt"], res)
        self.assertGreater(res["gain"], res["noise"])

    def test_gain_inside_the_noise_keeps_the_default(self):
        # the default's two legs differ by 9%: a 1% gain is inside that noise
        res = DS.arbitrate([leg(10.0), leg(10.9)], [leg(10.5), leg(10.6)])
        self.assertFalse(res["adopt"])
        self.assertIn("not above the noise", res["reason"])

    def test_gain_below_the_floor_keeps_the_default(self):
        # a quiet arm (0.2% noise) but only a 2% gain: below MIN_GAIN
        res = DS.arbitrate([leg(10.0), leg(10.02)], [leg(10.2), leg(10.21)])
        self.assertFalse(res["adopt"])
        self.assertIn("floor", res["reason"])

    def test_one_slow_candidate_leg_keeps_the_default(self):
        # the mean is 12% up, but one candidate leg is below the default's mean
        res = DS.arbitrate([leg(10.0), leg(10.1)], [leg(11.9), leg(9.9)])
        self.assertFalse(res["adopt"])

    def test_answers_that_differ_keep_the_default(self):
        a = [leg(10.0, probe="p1"), leg(10.1, probe="p1")]
        b = [leg(11.0, probe="p2"), leg(11.05, probe="p1")]
        res = DS.arbitrate(a, b)
        self.assertFalse(res["adopt"])
        self.assertIn("answers differ", res["reason"])

    def test_a_prompt_read_from_a_cache_keeps_the_default(self):
        res = DS.arbitrate([leg(10.0), leg(10.1)], [leg(11.0), leg(11.0, reused=5)])
        self.assertFalse(res["adopt"])
        self.assertIn("cache", res["reason"])

    def test_no_prompt_stream_keeps_the_default(self):
        res = DS.arbitrate([leg(None), leg(10.1)], [leg(11.0), leg(11.05)])
        self.assertFalse(res["adopt"])
        self.assertIn("prompt-stream", res["reason"])

    def test_decode_slower_than_the_noise_keeps_the_default(self):
        res = DS.arbitrate([leg(10.0, decode=12.0), leg(10.1, decode=12.1)],
                           [leg(11.0, decode=10.8), leg(11.05, decode=10.9)])
        self.assertFalse(res["adopt"])
        self.assertIn("decode", res["reason"])


class RefusalTests(unittest.TestCase):
    def test_refused_while_a_server_listens_on_the_port(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            srv.bind(("127.0.0.1", 0))
            srv.listen(1)
            port = srv.getsockname()[1]
            with tempfile.TemporaryDirectory() as d:
                why = DS.refusal({"port": port, "exe": "/nonexistent/build/strata-dsv41"}, proc_root=d)
            self.assertIsNotNone(why)
            self.assertIn(str(port), why)
            self.assertIn("server is running", why)
        finally:
            srv.close()

    def test_free_port_and_no_engine_allows_the_run(self):
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(DS.refusal({"port": port, "exe": "/nonexistent/build/strata-dsv41"}, proc_root=d))

    def test_a_running_engine_of_this_executable_refuses(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "101").mkdir()
            (root / "101" / "cmdline").write_bytes(b"/x/build-dsv41/strata-dsv41\0--serve\0--pack\0p\0")
            (root / "102").mkdir()
            (root / "102" / "cmdline").write_bytes(b"/x/build-dsv41/strata-dsv41\0--pack\0p\0")
            (root / "103").mkdir()
            (root / "103" / "cmdline").write_bytes(b"/bin/python3\0--serve\0")
            (root / "abc").mkdir()
            self.assertEqual(DS.engine_procs("/y/strata-dsv41", proc_root=str(root)), [101])
            why = DS.refusal({"exe": "/y/strata-dsv41"}, proc_root=str(root))
            self.assertIn("already running", why)


class SettledChunkTests(unittest.TestCase):
    def test_settled_row_is_required(self):
        with tempfile.TemporaryDirectory() as d:
            pack = Path(d)
            self.assertFalse(DS.chunk_settled(pack))
            (pack / "prefill-chunk.txt").write_text("RTX_5070 2048 0 1200\n", encoding="utf-8")
            self.assertFalse(DS.chunk_settled(pack))
            (pack / "prefill-chunk.txt").write_text("RTX_5070 2048 1 1200\n", encoding="utf-8")
            self.assertTrue(DS.chunk_settled(pack))


class LearnedStateTests(unittest.TestCase):
    def test_restore_puts_changed_missing_and_new_files_back(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            pack, store, quar = base / "pack", base / "store", base / "quar"
            pack.mkdir()
            (pack / "mask-learn.bin").write_bytes(b"AAA")
            (pack / "ram-reserve.json").write_text('{"x": 1}', encoding="utf-8")
            snap = DS.snapshot_learned(pack, store)
            self.assertEqual(set(snap), {"mask-learn.bin", "ram-reserve.json"})
            # what a leg does: change one file, delete one, create one
            (pack / "mask-learn.bin").write_bytes(b"BBBB")
            (pack / "ram-reserve.json").unlink()
            (pack / "expert-profile.bin").write_bytes(b"new")
            done = DS.restore_learned(pack, store, snap, quar)
            self.assertEqual((pack / "mask-learn.bin").read_bytes(), b"AAA")
            self.assertEqual(json.loads((pack / "ram-reserve.json").read_text(encoding="utf-8")), {"x": 1})
            self.assertFalse((pack / "expert-profile.bin").exists())
            self.assertEqual((quar / "expert-profile.bin").read_bytes(), b"new")   # moved aside, not deleted
            self.assertEqual(len(done), 3)
            self.assertEqual(DS.restore_learned(pack, store, snap, quar), [])      # already back: nothing to do


class ConfigTests(unittest.TestCase):
    def test_write_sets_only_the_env_key_and_keeps_a_backup(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "strata-ds41v.json"
            original = {"exe": "/x/strata-dsv41", "args": ["--pack", "/p"], "env": {"DS4_RING": "32"}}
            path.write_text(json.dumps(original), encoding="utf-8")
            backup = DS.write_readers(path, 16, {"default": 12, "gain": 0.1, "noise": 0.01})
            new = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(new["env"], {"DS4_RING": "32", "DS4_READERS": "16"})
            self.assertEqual(new["args"], original["args"])
            self.assertEqual(new["tuned"]["ds4_readers"]["value"], 16)
            self.assertEqual(json.loads(backup.read_text(encoding="utf-8")), original)


class EntryTests(unittest.TestCase):
    def test_run_refuses_a_server_on_the_port_before_anything_starts(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            srv.bind(("127.0.0.1", 0))
            srv.listen(1)
            port = srv.getsockname()[1]
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "strata-ds41v.json"
                path.write_text(json.dumps({"exe": "/nonexistent/strata-dsv41", "port": port, "arch": "deepseek41",
                                            "args": ["--pack", d]}), encoding="utf-8")
                lines = []
                res = DS.run(path, say=lines.append)
                self.assertIn("refused", res)
                self.assertEqual(res["settings"], {})
                self.assertIn(str(port), lines[0])
                self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["args"], ["--pack", d])
        finally:
            srv.close()

    def test_run_refuses_a_config_that_is_not_deepseek(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "strata-q2.json"
            path.write_text(json.dumps({"exe": "/x/strata-qwen", "args": ["--model", "q"]}), encoding="utf-8")
            res = DS.run(path, say=lambda _m: None)
            self.assertIn("not a DeepSeek", res["refused"])

    def test_calibrate_py_default_path_refuses_a_deepseek_config(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "strata-ds41v.json"
            path.write_text(json.dumps({"exe": "/x/strata-dsv41", "arch": "deepseek41", "args": ["--pack", d]}),
                            encoding="utf-8")
            r = subprocess.run([sys.executable, "-I", str(ROOT / "tools" / "calibrate.py"), str(path)],
                               capture_output=True, text=True, timeout=60)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("--engine dsv41", r.stderr)

    def test_calibrate_py_engine_flag_rejects_other_engines(self):
        r = subprocess.run([sys.executable, "-I", str(ROOT / "tools" / "calibrate.py"), "--engine", "qwen", "x.json"],
                           capture_output=True, text=True, timeout=60)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("dsv41", r.stderr)


class TestRouting(unittest.TestCase):
    """5 Dec: a DeepSeek config never reaches the Qwen sweep (tools/calibrate.py run), and setup sends it to the DS path."""

    def _cfg(self, d, arch=None, args=None):
        p = Path(d) / "strata-ds41v.json"
        cfg = {"exe": "/nonexistent/strata-dsv41", "args": args if args is not None else ["--pack", "/nonexistent/pack"]}
        if arch:
            cfg["arch"] = arch
        p.write_text(json.dumps(cfg), encoding="utf-8")
        return p

    def test_sweep_refuses_a_deepseek_config(self):
        import calibrate as CAL
        with self.assertRaises(ValueError) as ctx:
            CAL.run({"exe": "x", "arch": "deepseek41", "args": []}, say=lambda _m: None, start_engine=lambda *a, **k: None)
        self.assertIn("calibrate_ds", str(ctx.exception))

    def test_a_deepseek_pack_without_arch_is_deepseek(self):
        with tempfile.TemporaryDirectory() as d:
            pack = Path(d) / "pack"
            pack.mkdir()
            (pack / "ds4.txt").write_text("arch deepseek41\n", encoding="utf-8")
            self.assertTrue(DS.is_deepseek({"exe": "x", "args": ["--pack", str(pack)]}))

    def test_a_qwen_config_with_a_pack_is_not_deepseek(self):
        # Qwen's configs carry --pack too (its online tuner's state lives there): --pack alone never makes a DeepSeek config
        with tempfile.TemporaryDirectory() as d:
            pack = Path(d) / "qwen-pack"
            pack.mkdir()
            (pack / "index.txt").write_text("x\n", encoding="utf-8")
            cfg = {"exe": "x", "args": ["--pack", str(pack)]}
            self.assertFalse(DS.is_deepseek(cfg))
            self.assertFalse(DS.is_deepseek({"exe": "x", "arch": "qwen36", "args": ["--pack", "/nonexistent"]}))

    def test_setup_routes_deepseek_to_its_own_tuning(self):
        from unittest import mock
        import setup as S
        with tempfile.TemporaryDirectory() as d:
            p = self._cfg(d, arch="deepseek41")
            with mock.patch.object(S, "calibrate_deepseek_config", return_value=True) as ds, \
                    mock.patch("calibrate.run", side_effect=AssertionError("the Qwen sweep must not run")):
                self.assertTrue(S.calibrate_config(p))
            ds.assert_called_once()

    def test_setup_keeps_the_qwen_path_for_other_configs(self):
        from unittest import mock
        import setup as S
        with tempfile.TemporaryDirectory() as d:
            p = self._cfg(d, args=["-m", "x.gguf"])
            with mock.patch.object(S, "calibrate_deepseek_config", side_effect=AssertionError("not DS")), \
                    mock.patch("calibrate.run", side_effect=RuntimeError("qwen path reached")) as q, \
                    mock.patch.object(S, "say"), mock.patch.object(S, "warn"):
                self.assertFalse(S.calibrate_config(p))
            q.assert_called_once()


class FakeTok:
    def encode(self, text, parse_special=False):
        return [ord(c) % 50 + 1 for c in text]


class FakeProc:
    """The engine's process as CAL.close sees it: QUIT on stdin runs `on_quit` (the engine's save)."""

    def __init__(self, on_quit):
        self.on_quit = on_quit
        self.stdin = self

    def write(self, s):
        if s.startswith("QUIT"):
            self.on_quit()

    def flush(self):
        pass

    def close(self):
        pass

    def wait(self, timeout=None):
        return 0

    def kill(self):
        pass


class FakeEngine:
    """Answers (three tokens a prompt). With settle_at, the engine writes a settled prompt-chunk row after that many rounds
    (three prompts a round). QUIT saves a new look-ahead file, as the engine does."""

    def __init__(self, pack, settle_at=None, fail_at=None, tuner=True):
        self.pack, self.settle_at, self.fail_at, self.tuner = pack, settle_at, fail_at, tuner
        self.prompts = 0
        self.proc = FakeProc(lambda: (pack / "hotrod-predictor.bin").write_bytes(b"NEW-LEARNED"))

    def generate(self, ids, max_new, sampling, cancel):
        self.prompts += 1
        if self.fail_at is not None and self.prompts > self.fail_at:
            raise RuntimeError("the engine ended")
        if self.settle_at is not None and self.prompts == 3 * self.settle_at:
            (self.pack / "prefill-chunk.txt").write_text("gpu 4096 1 1000\n", encoding="utf-8")
            if self.tuner:   # the stand-in tuner's own settled line (the engine's save, STRATA_STANDIN_BURST=1)
                (self.pack / "standin-tune.txt").write_text("budget 0.1\nquiet 4\nsettled 1\n", encoding="utf-8")
        yield 1
        yield 2
        yield 3


class TestTraining(unittest.TestCase):
    """5 Dec: the learners train on this PC. The learned files are copied and KEPT first; the training stops when the prompt chunk
    has settled (after TRAIN_MIN_ROUNDS), or at a cap; QUIT saves the learners' files."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.pack = self.root / "pack"
        self.pack.mkdir()
        self.work = self.root / "work"
        (self.pack / "hotrod-predictor.bin").write_bytes(b"OLD-LEARNED")
        (self.pack / "standin-tune.txt").write_text("budget 1.0\n", encoding="utf-8")

    def tearDown(self):
        self._tmp.cleanup()

    def train(self, eng, **kw):
        lines = []
        out = DS.train_learners({"exe": "x"}, self.pack, self.work, FakeTok(), say=lines.append,
                               start_engine=lambda cfg, env, log: eng, stamp="t1", **kw)
        return out, lines

    def test_stops_when_the_chunk_settles_after_the_minimum_rounds(self):
        out, _ = self.train(FakeEngine(self.pack, settle_at=1))
        self.assertEqual(out["stop"], "the prompt chunk and the stand-in tuner settled")
        self.assertEqual(out["rounds"], DS.TRAIN_MIN_ROUNDS)
        self.assertTrue(out["settled"])
        self.assertIn("hotrod-predictor.bin", out["changed"])
        self.assertEqual((self.pack / "hotrod-predictor.bin").read_bytes(), b"NEW-LEARNED")

    def test_the_old_learned_files_are_kept_in_a_backup(self):
        self.train(FakeEngine(self.pack, settle_at=1))
        backup = self.pack / (DS.BACKUP_PREFIX + "t1")
        self.assertEqual((backup / "hotrod-predictor.bin").read_bytes(), b"OLD-LEARNED")
        self.assertEqual((backup / "standin-tune.txt").read_text(encoding="utf-8"), "budget 1.0\n")

    def test_the_chunk_alone_does_not_stop_the_training(self):
        # 5 Dec: the training also waits for the stand-in tuner's settled line; a chunk that settles while the tuner does not runs to the cap
        with mock.patch.object(DS, "TRAIN_MAX_ROUNDS", 3):
            out, _ = self.train(FakeEngine(self.pack, settle_at=1, tuner=False))
        self.assertEqual(out["rounds"], 3)
        self.assertIn("round cap", out["stop"])
        self.assertTrue(out["settled"])

    def test_the_training_engine_starts_the_stand_in_burst(self):
        seen = {}

        def start(cfg, env, log):
            seen.update(env)
            return FakeEngine(self.pack, settle_at=1)
        DS.train_learners({"exe": "x"}, self.pack, self.work, FakeTok(), say=lambda _m: None, start_engine=start, stamp="t4")
        self.assertEqual(seen["STRATA_STANDIN_BURST"], "1")

    def test_standin_settled_reads_the_settled_line(self):
        path = self.pack / "standin-tune.txt"
        path.write_text("budget 0.1\nquiet 2\nsettled 0\n", encoding="utf-8")
        self.assertFalse(DS.standin_settled(self.pack))
        path.write_text("budget 0.1\nquiet 4\nsettled 1\n", encoding="utf-8")
        self.assertTrue(DS.standin_settled(self.pack))
        path.unlink()
        self.assertFalse(DS.standin_settled(self.pack))

    def test_the_round_cap_stops_a_chunk_that_never_settles(self):
        with mock.patch.object(DS, "TRAIN_MAX_ROUNDS", 3):
            out, _ = self.train(FakeEngine(self.pack))
        self.assertEqual(out["rounds"], 3)
        self.assertIn("round cap", out["stop"])
        self.assertFalse(out["settled"])

    def test_the_time_cap_stops_the_training(self):
        ticks = iter([0.0, 0.0, 10_000.0, 10_000.0])
        out, _ = self.train(FakeEngine(self.pack), clock=lambda: next(ticks))
        self.assertIn("time cap", out["stop"])
        self.assertLessEqual(out["rounds"], 1)

    def test_a_failed_start_changes_nothing(self):
        def boom(cfg, env, log):
            raise RuntimeError("no GPU here")
        lines = []
        out = DS.train_learners({"exe": "x"}, self.pack, self.work, FakeTok(), say=lines.append,
                               start_engine=boom, stamp="t2")
        self.assertEqual(out["stop"], "the engine did not start")
        self.assertEqual((self.pack / "hotrod-predictor.bin").read_bytes(), b"OLD-LEARNED")
        self.assertTrue(any("did not start" in x for x in lines))
        self.assertTrue((self.pack / (DS.BACKUP_PREFIX + "t2") / "hotrod-predictor.bin").is_file())

    def test_an_engine_that_ends_mid_run_is_said_and_its_files_still_save(self):
        out, _ = self.train(FakeEngine(self.pack, fail_at=2))
        self.assertIn("stopped early", out["stop"])
        self.assertEqual((self.pack / "hotrod-predictor.bin").read_bytes(), b"NEW-LEARNED")

    def test_the_training_engine_learns_into_its_own_slots_with_the_learners_on(self):
        seen = {}

        def start(cfg, env, log):
            seen.update(env)
            seen["log"] = str(log)
            return FakeEngine(self.pack, settle_at=1)
        lines = []
        DS.train_learners({"exe": "x"}, self.pack, self.work, FakeTok(), say=lines.append, start_engine=start, stamp="t3")
        self.assertEqual(seen["STRATA_LA_LEARN"], "1")
        self.assertEqual(seen["STRATA_KEEP_LEFTOVERS"], "1")
        self.assertTrue(seen["STRATA_DS4_SLOT_DIR"].startswith(str(self.work)))   # never the user's sessions
        self.assertTrue(any(x.startswith("DeepSeek learners trained:") for x in lines))

    def test_no_training_and_no_readers_leave_the_pack_alone(self):
        (self.pack / "prefill-chunk.txt").write_text("gpu 4096 1 1000\n", encoding="utf-8")
        path = self.root / "strata-ds41v.json"
        path.write_text(json.dumps({"exe": "/nonexistent/strata-dsv41", "arch": "deepseek41",
                                    "args": ["--pack", str(self.pack)]}), encoding="utf-8")
        res = DS.run(path, say=lambda _m: None, train=False, readers=False, features=False)
        self.assertEqual(res["settings"], {})
        self.assertEqual(res["env"], {})
        self.assertEqual((self.pack / "hotrod-predictor.bin").read_bytes(), b"OLD-LEARNED")
        self.assertFalse(any(p.name.startswith(DS.BACKUP_PREFIX) for p in self.pack.iterdir()))


IO_MOVED = ("ds4: DS4_IO_CPUS=free: 8 of 12 read threads (prompt queue) on CPUs 0,1,2,3,4,5,6,7, off the lane's 4")
IO_NONE = "ds4: DS4_IO_CPUS=free: no CPU is left beside the lane's (10): the read threads stay where they are"


class TestIoFeature(unittest.TestCase):
    """5 Dec: the drive-CPU switch (DS4_IO_CPUS=free) is measured like the reader count, opt-in, and kept only when it wins."""

    def test_the_engine_placement_lines_are_parsed(self):
        self.assertEqual(DS.parse_io_line(IO_MOVED), {"moved": 8, "threads": 12})
        self.assertEqual(DS.parse_io_line(IO_NONE), {"moved": 0, "threads": None})
        self.assertIsNone(DS.parse_io_line("ds4: something else"))
        self.assertIsNone(DS.parse_io_line("ds4: DS4_IO_CPUS=free: garbled"))

    def test_the_last_placement_line_of_a_leg_log_is_used(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            log.write_text("start\n" + IO_NONE + "\nother line\n" + IO_MOVED + "\n", encoding="utf-8")
            self.assertEqual(DS.io_placement(log), {"moved": 8, "threads": 12})
            empty = Path(d) / "none.log"
            empty.write_text("nothing here\n", encoding="utf-8")
            self.assertIsNone(DS.io_placement(empty))

    def test_an_arm_that_moves_no_thread_ends_the_comparison(self):
        calls = []

        def fake_leg(SRV, CAL, cfg, pack, value, leg_no, tok, store, snap, work, say, extra_env=None):
            calls.append(extra_env)
            moved = 0 if extra_env else 4
            return {"value": value, "read": 1.0, "decode": 10.0, "probe": "p", "reused": 0, "rates": [],
                    "io": {"moved": moved, "threads": 12}}
        lines = []
        with mock.patch.object(DS, "run_leg", side_effect=fake_leg):
            arms, note, last = DS.ab_legs(None, None, {}, Path("."), None, None, {}, Path("."), lines.append, 0,
                                          a_value=None, b_value=None, b_env={"DS4_IO_CPUS": "free"},
                                          a_label="off", b_label="free", stop_if_no_move=True)
        self.assertEqual(len(calls), 2)                       # A, then the first B: it moved nothing, so the run stops
        self.assertIn("moved no read thread", note)
        self.assertEqual(last, 2)
        self.assertEqual(calls[1], {"DS4_IO_CPUS": "free"})

    def test_both_values_are_written_with_their_records(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "strata-ds41v.json"
            path.write_text(json.dumps({"exe": "x", "args": ["--pack", "p"], "env": {"KEEP": "1"}}), encoding="utf-8")
            backup = DS.write_tuned(path, {"DS4_READERS": "16", "DS4_IO_CPUS": "free"},
                                    {"ds4_readers": {"value": 16}, "ds4_io_cpus": {"value": "free"}})
            new = json.loads(path.read_text())
            self.assertEqual(new["env"], {"KEEP": "1", "DS4_READERS": "16", "DS4_IO_CPUS": "free"})
            self.assertEqual(new["tuned"]["ds4_io_cpus"]["value"], "free")
            self.assertTrue(backup.is_file())

    def test_a_hand_set_switch_is_not_measured(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pack = root / "pack"
            pack.mkdir()
            (pack / "prefill-chunk.txt").write_text("gpu 4096 1 1000\n", encoding="utf-8")
            path = root / "strata-ds41v.json"
            path.write_text(json.dumps({"exe": "/nonexistent/strata-dsv41", "arch": "deepseek41", "args": ["--pack", str(pack)],
                                        "env": {"DS4_READERS": "8", "DS4_IO_CPUS": "free"}}), encoding="utf-8")
            lines = []
            with mock.patch.object(DS, "run_leg", side_effect=AssertionError("no leg may run")):
                res = DS.run(path, say=lines.append, train=False)
            self.assertEqual(res["report"]["hand_set"], "8")
            self.assertTrue(any("DS4_IO_CPUS free is set" in x or "DS4_IO_CPUS free" in x for x in lines))

    def test_the_feature_switch_can_be_turned_off_by_hand(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pack = root / "pack"
            pack.mkdir()
            (pack / "prefill-chunk.txt").write_text("gpu 4096 1 1000\n", encoding="utf-8")
            path = root / "strata-ds41v.json"
            path.write_text(json.dumps({"exe": "/nonexistent/strata-dsv41", "arch": "deepseek41", "args": ["--pack", str(pack)],
                                        "env": {"DS4_READERS": "8"}}), encoding="utf-8")
            with mock.patch.object(DS, "run_leg", side_effect=AssertionError("no leg may run")):
                res = DS.run(path, say=lambda _m: None, train=False, features=False, readers=False)
            self.assertEqual(res["env"], {})


class TestKeepOrClean(unittest.TestCase):
    """5 Dec: a file a leg moved aside is learned state and is kept; only the run's own copies and logs are removed."""

    def test_a_moved_aside_file_is_kept(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d) / ".ds-cal-x"
            (work / "leg1" / "quarantine").mkdir(parents=True)
            (work / "leg1" / "quarantine" / "new-learned.bin").write_bytes(b"made by the engine")
            (work / "leg1" / "engine.log").write_text("log", encoding="utf-8")
            DS.keep_or_clean(work, lambda _m: None)
            self.assertEqual((work / "leg1" / "quarantine" / "new-learned.bin").read_bytes(), b"made by the engine")

    def test_without_a_moved_file_the_work_folder_is_removed(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d) / ".ds-cal-y"
            (work / "leg1" / "slots").mkdir(parents=True)
            (work / "leg1" / "engine.log").write_text("log", encoding="utf-8")
            DS.keep_or_clean(work, lambda _m: None)
            self.assertFalse(work.exists())


class TestHandSet(unittest.TestCase):
    """5 Dec: a DS4_READERS the person set in the config's env is kept and not measured; the calibration's own value is not hand-set."""

    def test_hand_set_is_the_env_value_the_calibration_did_not_write(self):
        self.assertEqual(DS.hand_set({"env": {"DS4_READERS": "8"}}), "8")
        self.assertIsNone(DS.hand_set({"env": {"DS4_READERS": "16"}, "tuned": {"ds4_readers": {"value": 16}}}))
        self.assertIsNone(DS.hand_set({"env": {}}))
        self.assertIsNone(DS.hand_set({}))
        # the calibration wrote 16, and the person then set 8 by hand: the record says 16, so 8 is the person's
        self.assertEqual(DS.hand_set({"env": {"DS4_READERS": "8"}, "tuned": {"ds4_readers": {"value": 16}}}), "8")

    def test_saved_records_mark_a_reused_value_as_the_calibrations(self):
        recs = DS.saved_records({"env": {"DS4_READERS": "16"}, "date": "2026-12-01"}, "key-1")
        self.assertEqual(recs, {"ds4_readers": {"value": 16, "key": "key-1", "date": "2026-12-01"}})
        self.assertEqual(DS.saved_records({"env": {}}, "key-1"), {})
        self.assertEqual(DS.saved_records(None, "key-1"), {})
        self.assertIsNone(DS.hand_set({"env": {"DS4_READERS": "16"}, "tuned": recs}))
        both = DS.saved_records({"env": {"DS4_READERS": "16", "DS4_IO_CPUS": "free"}, "date": "d"}, "k")
        self.assertEqual(both["ds4_io_cpus"]["value"], "free")
        self.assertIsNone(DS.hand_set({"env": {"DS4_IO_CPUS": "free"}, "tuned": both}, DS.IO_ENV, DS.IO_REC))

    def test_run_keeps_a_hand_set_value_without_starting_an_engine(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pack = root / "pack"
            pack.mkdir()
            (pack / "prefill-chunk.txt").write_text("gpu 4096 1 1000\n", encoding="utf-8")
            path = root / "strata-ds41v.json"
            path.write_text(json.dumps({"exe": "/nonexistent/strata-dsv41", "arch": "deepseek41",
                                        "args": ["--pack", str(pack)], "env": {"DS4_READERS": "8"}}), encoding="utf-8")
            lines = []
            with mock.patch.object(DS, "run_leg", side_effect=AssertionError("no leg may run")):
                res = DS.run(path, say=lines.append, train=False, features=False)
            self.assertEqual(res["env"], {})
            self.assertEqual(res["report"]["hand_set"], "8")
            self.assertTrue(any("set in the config's env by hand" in x for x in lines))
            self.assertEqual(json.loads(path.read_text())["env"], {"DS4_READERS": "8"})   # unchanged


class TestReuse(unittest.TestCase):
    """5 Dec: a saved per-PC result is reused under the same key, a new key is measured again, and the flags skip a measurement."""

    def test_plan_reuses_a_saved_result_whatever_the_flags(self):
        saved = {"env": {"DS4_READERS": "16"}}
        for kw in ({}, {"hip": True}, {"no_calibrate": True}):
            self.assertEqual(DS.plan(saved, **kw), "reuse", kw)

    def test_plan_measures_only_without_a_saved_result_and_without_a_skip_flag(self):
        self.assertEqual(DS.plan(None), "measure")
        self.assertEqual(DS.plan(None, hip=True), "skip")
        self.assertEqual(DS.plan(None, no_calibrate=True), "skip")
        with self.assertRaises(TypeError):                    # --no-start is not a skip any more (the launcher's installs use it)
            DS.plan(None, no_start=True)

    def test_saved_env_gives_the_reader_count_only(self):
        self.assertEqual(DS.saved_env({"env": {"DS4_READERS": "16"}}), {"DS4_READERS": "16"})
        self.assertEqual(DS.saved_env({"env": {}}), {})       # the default was kept: nothing is written
        self.assertEqual(DS.saved_env(None), {})
        self.assertEqual(DS.saved_env({"env": {"DS4_READERS": "16", "OTHER": "1"}}), {"DS4_READERS": "16"})

    def test_a_changed_key_finds_no_saved_result(self):
        from unittest import mock
        import setup as S
        store = {"calibration": {"GPU-A|...|ctx 131072|text": {"env": {"DS4_READERS": "16"}, "date": "2026-12-01"}}}
        with mock.patch.object(S, "load_settings", return_value=store):
            with mock.patch.object(S, "hardware_key", return_value="GPU-A|...|ctx 131072|text"):
                self.assertIsNotNone(S.saved_calibration({}))
            with mock.patch.object(S, "hardware_key", return_value="GPU-A|...|ctx 65536|text"):
                self.assertIsNone(S.saved_calibration({}))         # a new context is a new key: searched again


if __name__ == "__main__":
    unittest.main()
