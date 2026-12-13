import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from serve import lowrank_maint as lm   # noqa: E402


class Result:
    def __init__(self, out="", code=0, err=""):
        self.returncode, self.stdout, self.stderr = code, out, err


class LowrankMaint(unittest.TestCase):
    def test_coverage(self):
        c = np.zeros(512, dtype=np.uint32)
        c[1], c[2] = 60, 40
        self.assertAlmostEqual(lm.coverage({0: c}, {0: {1}}, [0])[0], 0.6)
        self.assertEqual(lm.coverage({0: np.zeros(512, dtype=np.uint32)}, {}, [0])[0], 1.0)
        self.assertEqual(lm.coverage({}, {}, [3])[3], 1.0)

    def test_settles_when_covered_or_after_three_empty_batches(self):
        self.assertEqual(lm.next_state({"calm": 0}, {0: 0.95, 1: 0.92}, 10), (True, 0))
        self.assertEqual(lm.next_state({"calm": 0}, {0: 0.5}, 4), (False, 0))
        self.assertEqual(lm.next_state({"calm": 1}, {0: 0.5}, 0), (False, 2))
        self.assertEqual(lm.next_state({"calm": 2}, {0: 0.5}, 0), (True, 3))

    def test_wakes_only_below_the_wake_share(self):
        self.assertFalse(lm.wake(True, {0: 0.85}))
        self.assertTrue(lm.wake(True, {0: 0.85, 1: 0.7}))
        self.assertFalse(lm.wake(False, {0: 0.1}))

    def test_a_batch_runs_when_idle_and_settles_on_full_coverage(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "lowrank.bin")
            open(os.path.join(d, "layer-skips.bin"), "wb").write(b"x")
            os.makedirs(os.path.join(d, "layer-capture"))
            seg = os.path.join(d, "layer-capture", "cap-1.bin")
            open(seg, "wb").write(b"x")
            os.utime(seg, (1.0, 1.0))
            seen = []
            m = lm.LowrankMaint(out, "/m/x-00001-of-00002.gguf", "/t", [0, 47], lambda: False, lambda: None, log=lambda s: None,
                                run=lambda c: seen.append(c) or Result("layer 0: 24 copies added (5 s)\nCOVERAGE 0:0.93 47:0.95 | added 24 | 10 s\n"),
                                now=lambda: 10_000.0, min_mem_gib=0.0, max_load=1e9)
            msg = m.tick()
            self.assertIn("settled", msg)
            self.assertIn("--layers", seen[0])
            self.assertTrue(m._state()["settled"])
            # settled: nothing is asked again before the hourly look
            m.last_check = 10_000.0
            self.assertIsNone(m.tick())

    def test_parse_identity_takes_only_0x_and_16_hex_digits(self):
        self.assertEqual(lm.parse_identity("0x00ABCDEF01234567"), "00abcdef01234567")
        self.assertEqual(lm.parse_identity("0x0123456789012345"), "0123456789012345")
        self.assertIsNone(lm.parse_identity(None))
        self.assertIsNone(lm.parse_identity(""))
        self.assertIsNone(lm.parse_identity("00abcdef01234567"))        # no prefix: not the engine's INFO form
        self.assertIsNone(lm.parse_identity("0x00abcdef0123456"))       # 15 digits
        self.assertIsNone(lm.parse_identity("0x00abcdef012345678"))     # 17 digits
        self.assertIsNone(lm.parse_identity("0x00abcdef0123456g"))      # not hex
        self.assertIsNone(lm.parse_identity(1234))

    def _batch_cmd(self, model_fp, logs):
        """One idle batch of a LowrankMaint built for model_fp, with a fake fitter: returns (the command, the state after it)."""
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "lowrank.bin")
            open(os.path.join(d, "layer-skips.bin"), "wb").write(b"x")
            os.makedirs(os.path.join(d, "layer-capture"))
            seg = os.path.join(d, "layer-capture", "cap-1.bin")
            open(seg, "wb").write(b"x")
            os.utime(seg, (1.0, 1.0))
            seen = []
            m = lm.LowrankMaint(out, "/m/x-00001-of-00002.gguf", "/t", [0, 47], lambda: False, lambda: None, log=logs.append,
                                run=lambda c: seen.append(c) or Result("COVERAGE 0:0.5 | added 0 | 1 s\n"),
                                now=lambda: 10_000.0, model_fp=model_fp, min_mem_gib=0.0, max_load=1e9)
            m.tick()
            return seen[0]

    def test_command_line_carries_model_fp_when_the_engine_gave_one(self):
        logs = []
        cmd = self._batch_cmd("0x00ABCDEF01234567", logs)
        self.assertEqual(cmd[cmd.index("--model-fp") + 1], "00abcdef01234567")
        self.assertEqual([s for s in logs if "model identity" in s], [])

    def test_command_line_keeps_the_lrc1_call_and_says_why_when_unknown(self):
        logs = []
        cmd = self._batch_cmd(None, logs)
        self.assertNotIn("--model-fp", cmd)
        why = [s for s in logs if "model identity" in s]
        self.assertEqual(len(why), 1)
        self.assertIn("LRC1", why[0])
        # a malformed identity counts as unknown
        logs = []
        self.assertNotIn("--model-fp", self._batch_cmd("0xzz", logs))
        self.assertEqual(len([s for s in logs if "model identity" in s]), 1)

    def test_from_engine_args_passes_the_identity_through(self):
        a = ["--native", "/m/x.gguf", "--expert-profile", "/data/expert-profile.bin"]
        env = {"STRATA_LOWRANK": "1", "STRATA_LAYER_CAPTURE": "1", "STRATA_LOWRANK_LAYERS": "0,47"}
        self.assertEqual(lm.from_engine_args(a, env, "/t", lambda: False, lambda: None, model_fp="0x0000000000000042").model_fp, "0000000000000042")
        self.assertIsNone(lm.from_engine_args(a, env, "/t", lambda: False, lambda: None).model_fp)

    def test_from_engine_args_needs_both_switches_and_layers(self):
        a = ["--native", "/m/x.gguf", "--expert-profile", "/data/expert-profile.bin"]
        env = {"STRATA_LOWRANK": "1", "STRATA_LAYER_CAPTURE": "1", "STRATA_LOWRANK_LAYERS": "0,47"}
        m = lm.from_engine_args(a, env, "/t", lambda: False, lambda: None)
        self.assertEqual(m.layers, [0, 47])
        self.assertEqual(m.out, "/data/lowrank.bin")
        self.assertIsNone(lm.from_engine_args(a, {**env, "STRATA_LOWRANK": "0"}, "/t", lambda: False, lambda: None))
        self.assertIsNone(lm.from_engine_args(a, {k: v for k, v in env.items() if k != "STRATA_LAYER_CAPTURE"}, "/t", lambda: False, lambda: None))
        self.assertIsNone(lm.from_engine_args(a, {**env, "STRATA_LOWRANK_LAYERS": ""}, "/t", lambda: False, lambda: None))


if __name__ == "__main__":
    unittest.main()
