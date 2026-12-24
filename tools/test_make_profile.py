"""Tests for tools/make_profile.py, without a model: synthetic profiles and routing traces.

    python -m unittest tools.test_make_profile
"""
from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import make_profile as MP  # noqa: E402

NE = 4   # a tiny "experts per layer"; the layer count is fixed at MP.N_LAYER


def write_trace(path, records):
    """One record per (layer, [expert ids]); the reader skips k weights after the k ids."""
    with open(path, "wb") as f:
        for layer, experts in records:
            f.write(struct.pack("<ii", layer, len(experts)))
            f.write(struct.pack("<%di" % len(experts), *experts))
            f.write(struct.pack("<%df" % len(experts), *([1.0] * len(experts))))


def write_gguf(path, kv):
    """A GGUF v3 file with metadata only (no tensors): kv maps a key to an int (u32) or a str."""
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)))
        for key, val in kv.items():
            f.write(struct.pack("<Q", len(key)) + key.encode())
            if isinstance(val, str):
                f.write(struct.pack("<IQ", 8, len(val)) + val.encode())
            else:
                f.write(struct.pack("<II", 4, val))


def full_base():
    """Every pair, in an order that differs from rank_profile's fill (e-major then layer)."""
    return [(layer, e) for layer in range(MP.N_LAYER) for e in range(NE)]


class RankProfile(unittest.TestCase):
    def test_a_complete_base_hides_the_trace(self):
        # the shipped profile's situation: it already ranks every pair, so the trace cannot move anything
        base = full_base()
        freq = defaultdict(int, {(5, 1): 10, (6, 2): 7})
        ranked, counts = MP.rank_profile(base, freq, NE, n_layer=MP.N_LAYER)
        self.assertEqual(ranked, base)
        self.assertEqual(counts["trace"], 0)
        self.assertEqual(counts["base"], MP.N_LAYER * NE)

    def test_reorder_puts_the_traces_first(self):
        base = full_base()
        freq = defaultdict(int, {(5, 1): 10, (6, 2): 7})
        ranked, counts = MP.rank_profile(base, freq, NE, reorder=True, n_layer=MP.N_LAYER)
        self.assertEqual(ranked[:2], [(5, 1), (6, 2)])
        self.assertEqual(set(ranked), set(base))                 # still every pair, once
        self.assertEqual(len(ranked), len(base))
        self.assertEqual(counts["trace"], 2)
        self.assertEqual(counts["base"], MP.N_LAYER * NE - 2)    # the base fills the rest, minus the two

    def test_frequency_and_tie_break_order_the_trace(self):
        freq = defaultdict(int, {(1, 0): 1, (2, 0): 3, (3, 0): 3})
        ranked, _ = MP.rank_profile([], freq, NE, no_base=True, n_layer=MP.N_LAYER)  # (2,0)/(3,0) tie -> the smaller pair first
        self.assertEqual(ranked[:3], [(2, 0), (3, 0), (1, 0)])

    def test_default_appends_only(self):
        base = [(0, 0), (0, 1)]
        freq = defaultdict(int, {(0, 0): 5, (1, 3): 9})
        ranked, _ = MP.rank_profile(base, freq, NE, n_layer=MP.N_LAYER)
        self.assertEqual(ranked[:3], [(0, 0), (0, 1), (1, 3)])   # base first; (0,0) already there, not moved

    def test_no_base_uses_the_traces_then_the_fill(self):
        base = [(0, 0), (0, 1)]
        freq = defaultdict(int, {(1, 3): 9, (0, 0): 5})
        ranked, counts = MP.rank_profile(base, freq, NE, no_base=True, n_layer=MP.N_LAYER)
        self.assertEqual(ranked[:2], [(1, 3), (0, 0)])
        self.assertEqual(counts["base"], 0)
        self.assertEqual(len(ranked), MP.N_LAYER * NE)

    def test_reorder_without_traces_is_the_default(self):
        base = full_base()
        self.assertEqual(MP.rank_profile(base, defaultdict(int), NE, reorder=True, n_layer=MP.N_LAYER)[0], base)


class Main(unittest.TestCase):
    def run_main(self, argv):
        old, sys.argv = sys.argv, ["make_profile.py"] + argv
        try:
            MP.main()
        finally:
            sys.argv = old

    def test_the_shape_comes_from_the_base_header_not_48(self):
        # a 40-layer base: the shape is read from its header, so the output is 40 x NE and not refused
        with tempfile.TemporaryDirectory() as d:
            base = Path(d) / "base.bin"
            out = Path(d) / "out.bin"
            trace = Path(d) / "t.bin"
            MP.write_profile(str(base), [(i % 40, i // 40) for i in range(40 * NE)], NE, 40)
            write_trace(str(trace), [(39, [1]), (39, [1])])
            self.run_main([str(trace), "--base", str(base), "--reorder", "--out", str(out)])
            self.assertEqual(MP.profile_shape(str(out)), (40, NE))
            self.assertEqual(MP.read_profile(str(out), NE, 40)[0], (39, 1))

    def test_no_base_without_a_model_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            trace = Path(d) / "t.bin"
            write_trace(str(trace), [(1, [1])])
            with self.assertRaises(SystemExit):
                self.run_main([str(trace), "--no-base", "--out", str(Path(d) / "o.bin")])

    def test_write_without_the_shape_is_refused(self):
        with self.assertRaises(ValueError):
            MP.write_profile("/nonexistent/x.bin", [(0, 0)], NE, None)

    def test_end_to_end_reorder_over_a_complete_base(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d) / "base.bin"
            out = Path(d) / "out.bin"
            trace = Path(d) / "t.bin"
            MP.write_profile(str(base), full_base(), NE, MP.N_LAYER)
            write_trace(str(trace), [(5, [1]), (6, [2]), (6, [2]), (6, [2])])
            self.run_main([str(trace), "--base", str(base), "--reorder", "--n-expert", str(NE), "--out", str(out)])
            ranked = MP.read_profile(str(out), NE)
            self.assertEqual(ranked[:2], [(6, 2), (5, 1)])       # most frequent first
            self.assertEqual(set(ranked), set(full_base()))
            # and without --reorder it is the base's order, untouched
            self.run_main([str(trace), "--base", str(base), "--n-expert", str(NE), "--out", str(out)])
            self.assertEqual(MP.read_profile(str(out), NE), full_base())


class OtherShape(unittest.TestCase):
    """A 40-layer, 256-expert model (Qwen4-35B's shape; its block 40 is a draft head, not a layer): the shape comes from the GGUF's
    metadata or from a base profile's header, and a base of another shape is refused."""

    def run_main(self, argv):
        old, sys.argv = sys.argv, ["make_profile.py"] + argv
        try:
            MP.main()
        finally:
            sys.argv = old

    def qwen4_like_gguf(self, path, **over):
        kv = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 41, "qwen4exp.nextn_predict_layers": 1,
              "qwen4exp.expert_count": 256, "qwen4exp.expert_used_count": 8, "qwen4exp.embedding_length": 2048,
              "qwen4exp.expert_feed_forward_length": 512}
        kv.update(over)
        write_gguf(str(path), kv)
        return str(path)

    def test_the_shipped_profile_is_qfn_shaped(self):
        self.assertEqual(MP.profile_shape(ROOT / "data" / "expert-profile.bin"), (48, 512))

    def test_shape_from_gguf_metadata_drops_the_draft_head(self):
        with tempfile.TemporaryDirectory() as d:
            g = self.qwen4_like_gguf(Path(d) / "m.gguf")
            s = MP.model_shape(g)
            self.assertEqual(s, {"n_layer": 40, "n_expert": 256, "n_used": 8, "n_embd": 2048, "expert_ff": 512})
            self.assertEqual(MP.resolve_shape(gguf=g), (40, 256))

    def test_missing_metadata_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            g = Path(d) / "n.gguf"
            write_gguf(str(g), {"general.architecture": "qwen4exp", "qwen4exp.block_count": 41})   # no expert_count
            with self.assertRaises(SystemExit):
                MP.model_shape(g)

    def test_end_to_end_from_the_gguf(self):
        with tempfile.TemporaryDirectory() as d:
            g = self.qwen4_like_gguf(Path(d) / "m.gguf")
            trace, out = Path(d) / "t.bin", Path(d) / "out.bin"
            # (40, 0) is outside the 40 layers and is dropped; (39, 3) is used twice, (0, 1) and (0, 255) once each
            write_trace(str(trace), [(0, [1, 255]), (39, [3]), (39, [3]), (40, [5])])
            self.run_main([str(trace), "--gguf", g, "--no-base", "--out", str(out)])
            self.assertEqual(MP.profile_shape(out), (40, 256))
            ranked = MP.read_profile(str(out), 256, 40)
            self.assertEqual(len(ranked), 40 * 256)
            self.assertEqual(ranked[:3], [(39, 3), (0, 1), (0, 255)])

    def test_a_base_of_the_same_shape_sets_the_shape(self):
        full = [(layer, e) for layer in range(40) for e in range(256)]
        with tempfile.TemporaryDirectory() as d:
            base, trace, out = Path(d) / "base.bin", Path(d) / "t.bin", Path(d) / "out.bin"
            MP.write_profile(str(base), full, 256, 40)
            write_trace(str(trace), [(0, [1, 255]), (39, [3]), (39, [3])])
            self.run_main([str(trace), "--base", str(base), "--reorder", "--out", str(out)])
            ranked = MP.read_profile(str(out), 256, 40)
            self.assertEqual(ranked[:3], [(39, 3), (0, 1), (0, 255)])
            self.assertEqual(set(ranked), set(full))

    def test_a_base_of_another_shape_is_refused(self):
        full = [(layer, e) for layer in range(40) for e in range(256)]
        with tempfile.TemporaryDirectory() as d:
            base, trace, out = Path(d) / "base.bin", Path(d) / "t.bin", Path(d) / "out.bin"
            MP.write_profile(str(base), full, 256, 40)
            write_trace(str(trace), [(0, [1])])
            with self.assertRaises(SystemExit):                    # the flags say 512 experts, the base has 256
                self.run_main([str(trace), "--base", str(base), "--n-expert", "512", "--out", str(out)])
            qfn_gguf = self.qwen4_like_gguf(Path(d) / "m.gguf")     # a 40 x 256 model against the shipped 48 x 512 profile
            with self.assertRaises(SystemExit):
                self.run_main([str(trace), "--gguf", qfn_gguf, "--base", str(ROOT / "data" / "expert-profile.bin"), "--out", str(out)])

    def test_no_shape_source_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            trace, out = Path(d) / "t.bin", Path(d) / "out.bin"
            write_trace(str(trace), [(0, [1])])
            with self.assertRaises(SystemExit):
                self.run_main([str(trace), "--no-base", "--out", str(out)])
            self.run_main([str(trace), "--no-base", "--n-layer", "40", "--n-expert", "256", "--out", str(out)])
            self.assertEqual(MP.profile_shape(out), (40, 256))


if __name__ == "__main__":
    unittest.main()
