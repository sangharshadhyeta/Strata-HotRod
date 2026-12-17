"""Tests for tools/layer_budget_profile.py, without a model: synthetic profiles and per-layer numbers.

    python -m unittest tools.test_layer_budget_profile
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import make_profile as MP  # noqa: E402
import layer_budget_profile as LB  # noqa: E402


class Budgets(unittest.TestCase):
    def test_the_total_is_kept_for_any_layer_count(self):
        for nl in (48, 40):
            unmet = [(i * 7) % 23 + 1 for i in range(nl)]
            resident = [20 + i % 5 for i in range(nl)]
            w = LB.budgets(unmet, resident, 0.5, 10.0, 2.0)
            self.assertEqual(len(w), nl)
            self.assertAlmostEqual(sum(w), sum(resident), delta=0.5)


class Main(unittest.TestCase):
    def run_main(self, argv):
        old, sys.argv = sys.argv, ["layer_budget_profile.py"] + argv
        try:
            LB.main()
        finally:
            sys.argv = old

    def test_a_40_by_256_base(self):
        full = [(layer, e) for layer in range(40) for e in range(256)]
        with tempfile.TemporaryDirectory() as d:
            base, out = Path(d) / "base.bin", Path(d) / "out.bin"
            MP.write_profile(str(base), full, 256, 40)
            unmet = " ".join(str((i * 7) % 23 + 1) for i in range(40))
            resident = " ".join(str(20 + i % 5) for i in range(40))
            self.run_main(["--base", str(base), "--unmet", unmet, "--resident", resident, "--out", str(out)])
            self.assertEqual(MP.profile_shape(out), (40, 256))
            hdr, pairs = LB.read_profile(out)
            self.assertEqual(len(pairs), 40 * 256)
            self.assertEqual(set(pairs), set(full))
            # 48 numbers are refused for a 40-layer model
            with self.assertRaises(SystemExit):
                self.run_main(["--base", str(base), "--unmet", " ".join(["1"] * 48), "--resident", " ".join(["1"] * 48), "--out", str(out)])

    def test_the_shipped_qfn_profile_is_48_by_512(self):
        unmet = " ".join(str((i * 7) % 23 + 1) for i in range(48))
        resident = " ".join(str(20 + i % 5) for i in range(48))
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out.bin"
            self.run_main(["--unmet", unmet, "--resident", resident, "--out", str(out)])
            self.assertEqual(MP.profile_shape(out), (48, 512))
            _, pairs = LB.read_profile(out)
            self.assertEqual(len(pairs), 48 * 512)

    def test_a_base_of_another_shape_than_the_gguf_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            base, g, out = Path(d) / "base.bin", Path(d) / "m.gguf", Path(d) / "out.bin"
            MP.write_profile(str(base), [(0, 0)], 256, 40)
            from test_make_profile import write_gguf
            # 40 layers (41 blocks, one a draft head) and 512 experts from the GGUF; the base is 40 x 256
            write_gguf(str(g), {"general.architecture": "qwen4exp", "qwen4exp.block_count": 41, "qwen4exp.nextn_predict_layers": 1,
                                "qwen4exp.expert_count": 512})
            with self.assertRaises(SystemExit):
                self.run_main(["--base", str(base), "--gguf", str(g), "--unmet", " ".join(["1"] * 40), "--resident",
                               " ".join(["1"] * 40), "--out", str(out)])


if __name__ == "__main__":
    unittest.main()
