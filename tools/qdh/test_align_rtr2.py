#!/usr/bin/env python3
"""Self-tests for align.read_rtr2 on RTR2 streams that carry MIXPART (0xFFFC) and ATTNW (0xFFF9) records.

The synthetic bytes follow the engine's writers: router_trace_prefill / router_trace_mixpart / router_trace_attnw in
src/core/expert_source.cpp (ATTNW added by f0a7cbee7), layout as in the trace_reader.py docstring:
  attnw: u32 request | u16 0xFFF9 | u16 layer | u16 n_tok | u16 M, then per token i32 pos | i32 tok | f32[M]

Run:  /usr/bin/python3 tools/qdh/test_align_rtr2.py -v
"""
from __future__ import annotations

import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import align  # noqa: E402

H, K, M, REQ = 16, 8, 4, 7          # a small hidden size (the reader takes H as an argument), k = 8, the ATTNW window M = 4


def _prefill(layer, n, rng):
    dt = np.dtype([("pos", "<i4"), ("tok", "<i4"), ("x", "<u2", (H,)), ("ids", "<i2", (K,))])
    rows = np.zeros(n, dtype=dt)
    rows["pos"] = np.arange(n, dtype=np.int32)
    rows["tok"] = 100 + np.arange(n, dtype=np.int32)
    # bf16 bit patterns, distinct per (layer, row, column): the test reads one back through x_of
    rows["x"] = (0x3F00 + 16 * layer + np.arange(n)[:, None] * H + np.arange(H)[None, :]).astype(np.uint16)
    rows["ids"] = rng.integers(0, 64, size=(n, K)).astype(np.int16)
    return struct.pack("<IHHHBB", REQ, 0xFFFD, layer, n, K, 0) + rows.tobytes()


def _mixpart(layer, n):
    dt = np.dtype([("pos", "<i4"), ("tok", "<i4"), ("x", "<u2", (H,))])
    rows = np.zeros(n, dtype=dt)
    rows["pos"] = np.arange(n, dtype=np.int32)
    rows["tok"] = 100 + np.arange(n, dtype=np.int32)
    return struct.pack("<IHHHBB", REQ, 0xFFFC, layer, n, 0, 0) + rows.tobytes()


def _attnw(layer, n, window=M):
    dt = np.dtype([("pos", "<i4"), ("tok", "<i4"), ("w", "<f4", (window,))])
    rows = np.zeros(n, dtype=dt)
    rows["pos"] = np.arange(n, dtype=np.int32)
    rows["tok"] = 100 + np.arange(n, dtype=np.int32)
    rows["w"] = np.full((n, window), 0.25, np.float32)
    return struct.pack("<IHHHH", REQ, 0xFFF9, layer, n, window) + rows.tobytes()


def _decode(layer, nt):
    rng = np.random.default_rng(3)
    x = rng.integers(0, 0xFFFF, size=(nt, H)).astype("<u2")
    ids = rng.integers(0, 64, size=(nt, K)).astype("<i2")
    return struct.pack("<IHBB", 1, layer, nt, K) + x.tobytes() + ids.tobytes()


def _tokens(n):
    return struct.pack("<IHBB", 0, 0xFFFF, n, 0) + np.arange(n, dtype="<i4").tobytes()


def _stream(with_attnw=True):
    rng = np.random.default_rng(1)
    b = b"RTR2" + struct.pack("<IHHI", REQ, 0xFFFE, 0, 3)          # request record, 3 prompt tokens
    for layer in (0, 1):
        b += _prefill(layer, 3, rng)
        b += _mixpart(layer, 3)
        if with_attnw:
            b += _attnw(layer, 3)
    b += _tokens(2) + _decode(0, 2)                                # a token record and a decode window: both skipped
    return b


class ReadRtr2Test(unittest.TestCase):
    def _read(self, data):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "t.rtr2")
        with open(p, "wb") as f:
            f.write(data)
        return align.read_rtr2(p, H), p

    def test_attnw_and_mixpart_are_skipped_by_size(self):
        rec, _ = self._read(_stream(with_attnw=True))
        self.assertEqual(sorted(k for k in rec if isinstance(k, int)), [0, 1])
        self.assertEqual(rec["k"], K)
        for layer in (0, 1):
            self.assertEqual(rec[layer]["pos"].tolist(), [0, 1, 2])
            self.assertEqual(rec[layer]["tok"].tolist(), [100, 101, 102])
            self.assertEqual(rec[layer]["req"].tolist(), [REQ] * 3)
            self.assertEqual(len(rec[layer]["chunks"]), 1)

    def test_same_records_without_attnw_give_the_same_rows(self):
        a, _ = self._read(_stream(with_attnw=True))
        b, _ = self._read(_stream(with_attnw=False))
        for layer in (0, 1):
            np.testing.assert_array_equal(a[layer]["pos"], b[layer]["pos"])
            np.testing.assert_array_equal(a[layer]["tok"], b[layer]["tok"])
            # the prefill's own offset moves by the one ATTNW record that precedes it (its size, 12 + n * (8 + 4 M), for layer 0)
            self.assertEqual([c[1:] for c in a[layer]["chunks"]], [c[1:] for c in b[layer]["chunks"]])
        self.assertEqual(a[0]["chunks"][0][0] - b[0]["chunks"][0][0], 0)   # layer 0: no ATTNW before its prefill
        self.assertEqual(a[1]["chunks"][0][0] - b[1]["chunks"][0][0], 84)   # layer 1: the layer 0 ATTNW (12 + 3 * (8 + 16))

    def test_prefill_inputs_read_from_their_offsets(self):
        # the second layer's prefill comes after an ATTNW and a MIXPART record: its input rows must be its own
        rec, _ = self._read(_stream(with_attnw=True))
        x = align.x_of(rec, 1, np.array([2, 0]))
        want = align.bf16_to_f32(np.array([[0x3F00 + 16 + 2 * H + c for c in range(H)],
                                           [0x3F00 + 16 + 0 * H + c for c in range(H)]], np.uint16))
        np.testing.assert_array_equal(x, want)

    def test_unknown_reserved_marker_raises(self):
        # 0xFFFB (GRAD, gradl) is not read by align.py: refuse it, do not read it as a decode record
        bad = b"RTR2" + struct.pack("<IHHHBB", REQ, 0xFFFB, 0, 1, K, 0) + b"\0" * 64
        with self.assertRaises(ValueError) as cm:
            self._read(bad)
        self.assertIn("0xFFFB", str(cm.exception))

    def test_attnw_window_is_read_from_its_header(self):
        # M comes from the record's own header: a window of 7 keeps the next record aligned
        rng = np.random.default_rng(5)
        b = b"RTR2" + struct.pack("<IHHI", REQ, 0xFFFE, 0, 2)
        b += _prefill(0, 2, rng) + _mixpart(0, 2) + _attnw(0, 2, window=7)
        b += _prefill(1, 2, rng) + _attnw(1, 2, window=M)
        rec, _ = self._read(b)
        self.assertEqual(rec[1]["pos"].tolist(), [0, 1])
        self.assertEqual(rec[0]["chunks"][0][1], 2)


if __name__ == "__main__":
    unittest.main()
