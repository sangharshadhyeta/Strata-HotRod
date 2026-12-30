#!/usr/bin/env python3
"""Synthetic BF16 tests for tools/qkv_order_check.py (no model file, no GPU): python tools/test_qkv_order_check.py

A tensor compared with itself must score exactly 1 on every non-zero row; an all-zero row on both sides is excluded
from the means and counted separately; an all-zero row on one side only is a real mismatch and scores 0.
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qkv_order_check as q  # noqa: E402
from gguf import GGMLQuantizationType  # noqa: E402
from gguf.quants import quantize  # noqa: E402


class Stub:
    """Just the attributes qkv_order_check reads from a GGUF tensor: shape [n_in, n_out], tensor_type, data rows."""

    def __init__(self, rows_f32, n_in):
        self.tensor_type = GGMLQuantizationType.BF16
        self.data = quantize(rows_f32, GGMLQuantizationType.BF16)   # (n_out, n_in * 2) uint8, like the reader's view
        self.shape = [n_in, rows_f32.shape[0]]


def bf16_exact(x):
    """Round float32 to bf16 by truncation so the values survive the round trip unchanged."""
    return (x.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)


class Bf16SelfTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.n_in, self.n_out = 512, 16
        vals = bf16_exact(rng.standard_normal((self.n_out, self.n_in)).astype(np.float32))
        vals[3] = 0.0    # zero row 3
        vals[11] = 0.0   # zero row 11
        self.vals = vals
        self.t = Stub(vals, self.n_in)

    def test_dequant_round_trip_is_exact(self):
        got = q.tensor_rows(self.t, np.arange(self.n_out))
        np.testing.assert_array_equal(got, self.vals)

    def test_cosines_self_is_exact_on_nonzero_rows(self):
        R = q.tensor_rows(self.t, np.arange(self.n_out))
        c, code = q.cosines(R, R)
        nz = code == q.ZERO_NONE
        self.assertEqual(int(nz.sum()), self.n_out - 2)
        np.testing.assert_allclose(c[nz], 1.0, rtol=0, atol=1e-12)
        self.assertEqual(code[3], q.ZERO_BOTH)
        self.assertEqual(code[11], q.ZERO_BOTH)
        self.assertTrue(np.isnan(c[3]) and np.isnan(c[11]))
        mean, mn = q.stats(c)
        self.assertAlmostEqual(mean, 1.0, places=12)   # zero rows are not averaged in as 0
        self.assertAlmostEqual(mn, 1.0, places=12)

    def test_fused_check_self_says_same_order(self):
        perms = {"identity": np.arange(self.n_out), q.CONTROL: np.random.default_rng(2).permutation(self.n_out)}
        verdict = q.fused_check("synthetic bf16 self", self.t, self.t, perms, self.n_out,
                                np.random.default_rng(0))
        self.assertTrue(verdict.startswith("SAME ORDER"), verdict)
        self.assertIn("zero rows 2 both, 0 one-sided", verdict)

    def test_one_sided_zero_row_is_a_mismatch(self):
        other = self.vals.copy()
        other[5] = 0.0                       # zero on the test side only
        R = q.tensor_rows(self.t, np.arange(self.n_out))
        T = q.tensor_rows(Stub(other, self.n_in), np.arange(self.n_out))
        c, code = q.cosines(R, T)
        self.assertEqual(code[5], q.ZERO_ONE)
        self.assertEqual(c[5], 0.0)          # scored 0, not excluded
        self.assertEqual(code[3], q.ZERO_BOTH)
        mean, _ = q.stats(c)
        self.assertLess(mean, 1.0)

    def test_all_zero_tensor_has_no_comparable_rows(self):
        z = Stub(np.zeros((4, self.n_in), dtype=np.float32), self.n_in)
        perms = {"identity": np.arange(4)}
        verdict = q.fused_check("all zero", z, z, perms, 4, np.random.default_rng(0))
        self.assertTrue(verdict.startswith("NO COMPARABLE ROWS"), verdict)


if __name__ == "__main__":
    unittest.main()
