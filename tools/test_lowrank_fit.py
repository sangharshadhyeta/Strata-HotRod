import os, sys, struct, tempfile, unittest
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lowrank_fit as lf

FP = 0x0123456789ABCDEF      # a synthetic model identity (both 32-bit halves non-zero)
NE, NF, ND, NL = 40, 24, 40, 3   # small synthetic model: n_embd 40 (not a multiple of 32), n_ff 24, 3 layers, 40 experts


def factors(rng, rank, nd, nf):
    """Random B A pairs for one expert of a model of nd x nf (gate/up: B nf x rank, A rank x nd; down: B nd x rank, A rank x nf)."""
    return {"gate": (rng.standard_normal((nf, rank)), rng.standard_normal((rank, nd))),
            "up": (rng.standard_normal((nf, rank)), rng.standard_normal((rank, nd))),
            "down": (rng.standard_normal((nd, rank)), rng.standard_normal((rank, nf)))}


def lrc2_header(n_layers, n_expert, n_embd, n_ff, rank, fp):
    return lf.MAGIC2 + struct.pack("<7I", n_layers, n_expert, n_embd, n_ff, rank, fp & 0xFFFFFFFF, fp >> 32)


class LowrankFit(unittest.TestCase):
    def test_q4_roundtrip_is_close(self):
        rng = np.random.default_rng(0)
        M = rng.standard_normal((16, 70)).astype(np.float32)
        sc, pk = lf.quantize_q4(M)
        R = lf.dequantize_q4(sc, pk, 70)
        self.assertEqual(R.shape, M.shape)
        self.assertLess(float(np.abs(R - M).max()), float(np.abs(M).max()) / 7.0 * 0.6 + 1e-3)   # within half a step of the group's scale

    def test_record_size_matches_the_packed_bytes_for_any_shape(self):
        rng = np.random.default_rng(1)
        for rank, nd, nf in ((4, NF, ND), (8, 64, 32), (3, 40, 24)):   # a width that is and is not a multiple of the group
            f = factors(rng, rank, nd, nf)
            self.assertEqual(len(lf.pack_record(2, 7, rank, f)), lf.record_size(rank, nd, nf), (rank, nd, nf))

    def test_lrc2_round_trip_records_and_header(self):
        rng = np.random.default_rng(2)
        r = 4
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "lowrank.bin")
            with open(p, "wb") as fh:
                fh.write(lrc2_header(NL, NE, ND, NF, r, FP))
                fh.write(lf.pack_record(0, 5, r, factors(rng, r, ND, NF)))
                fh.write(lf.pack_record(0, 9, r, factors(rng, r, ND, NF)))
                fh.write(lf.pack_record(2, 39, r, factors(rng, r, ND, NF)))
            hdr = lf.read_header(p)
            self.assertEqual((hdr["fmt"], hdr["n_layers"], hdr["n_expert"], hdr["n_embd"], hdr["n_ff"], hdr["rank"], hdr["fp"]), (2, NL, NE, ND, NF, r, FP))
            self.assertEqual(lf.read_records(p), [(0, 5, r), (0, 9, r), (2, 39, r)])
            self.assertEqual(lf.read_records(os.path.join(d, "none.bin")), [])
            self.assertIsNone(lf.read_header(os.path.join(d, "none.bin")))

    def test_lrc2_truncated_tail_is_ignored(self):
        rng = np.random.default_rng(3)
        r = 4
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "lowrank.bin")
            with open(p, "wb") as fh:
                fh.write(lrc2_header(NL, NE, ND, NF, r, FP))
                fh.write(lf.pack_record(1, 1, r, factors(rng, r, ND, NF)))
                fh.write(lf.pack_record(1, 2, r, factors(rng, r, ND, NF))[:-5])   # cut short
            self.assertEqual(lf.read_records(p), [(1, 1, r)])

    def test_lrc1_legacy_is_read_for_2560_x_640_only(self):
        rng = np.random.default_rng(4)
        r = 2
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "lowrank.bin")
            with open(p, "wb") as fh:
                fh.write(lf.MAGIC1 + struct.pack("<I", 1))
                fh.write(lf.pack_record(0, 5, r, factors(rng, r, 2560, 640)))
                fh.write(lf.pack_record(47, 2, r, factors(rng, r, 2560, 640)))
            hdr = lf.read_header(p)
            self.assertEqual((hdr["fmt"], hdr["n_embd"], hdr["n_ff"], hdr["fp"]), (1, 2560, 640, None))
            self.assertEqual(lf.read_records(p), [(0, 5, r), (47, 2, r)])

    def test_check_append_refuses_other_model_shape_rank_and_format(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "lowrank.bin")
            with open(p, "wb") as fh:
                fh.write(lrc2_header(NL, NE, ND, NF, 4, FP))
            hdr = lf.read_header(p)
            lf.check_append(hdr, NL, NE, ND, NF, 4, FP)                       # the same model, shape and rank: appended to
            for args in ((NL, NE, ND, NF, 4, FP ^ 1),                          # another identity
                         (NL, NE, ND + 8, NF, 4, FP),                          # another hidden width
                         (NL, 256, ND, NF, 4, FP),                             # another expert count
                         (NL, NE, ND, NF, 8, FP)):                             # another rank
                with self.assertRaises(ValueError):
                    lf.check_append(hdr, *args)
            with self.assertRaises(ValueError):
                lf.check_append(hdr, NL, NE, ND, NF, 4, None)                 # LRC2 needs its identity
            with open(p, "wb") as fh:
                fh.write(lf.MAGIC1 + struct.pack("<I", 1))
            with self.assertRaises(ValueError):
                lf.check_append(lf.read_header(p), NL, NE, ND, NF, 4, FP)     # no LRC2 records onto an LRC1 file
            lf.check_append(lf.read_header(p), NL, NE, 2560, 640, 4, None)    # legacy LRC1 for its own shape

    def test_pick_most_skipped_first_and_stop_at_coverage(self):
        c = np.zeros(512, dtype=np.uint32)
        c[10], c[20], c[30], c[40] = 50, 30, 15, 5
        chosen, cov = lf.pick_experts(c, set(), 10, 0.9)
        self.assertEqual(chosen, [10, 20, 30])        # 95 of 100 after three: stops
        self.assertAlmostEqual(cov, 0.95)
        chosen, cov = lf.pick_experts(c, {10, 20, 30}, 10, 0.99)
        self.assertEqual(chosen, [40])
        chosen, cov = lf.pick_experts(c, set(), 2, 1.0)
        self.assertEqual(chosen, [10, 20])             # the batch limit

    def test_nothing_skipped_nothing_to_fit(self):
        self.assertEqual(lf.pick_experts(np.zeros(512, dtype=np.uint32), set(), 5, 0.9), ([], 1.0))

    FP = 0xABCDEF

    def _skips(self, path, magic, layers, experts, fp=None):
        with open(path, "wb") as fh:
            fh.write(struct.pack("<II", magic, layers) + struct.pack("<I", experts))
            if fp is not None:
                fh.write(struct.pack("<Q", fp))
            fh.write(np.arange(layers * experts, dtype=np.uint32).tobytes())

    def test_read_skips(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "layer-skips.bin")
            self._skips(p, 0x324B534C, 2, 512, self.FP)            # LSK2
            s = lf.read_skips(p, 512, self.FP)
            self.assertEqual(int(s[1][3]), 512 + 3)

    def test_read_skips_refuses_other_model(self):
        # a Qwen4-shaped LSK2 file (256 columns) is refused by a Qwen3.8 reader; a 256-column file of this identity reads at 256;
        # a file of another identity, or read with no identity, is refused
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "layer-skips.bin")
            self._skips(p, 0x324B534C, 1, 256, self.FP)
            with self.assertRaises(ValueError):
                lf.read_skips(p, 512, self.FP)
            s = lf.read_skips(p, 256, self.FP)
            self.assertEqual(int(s[0][255]), 255)
            with self.assertRaises(ValueError):
                lf.read_skips(p, 256, self.FP + 1)
            with self.assertRaises(ValueError):
                lf.read_skips(p, 256, None)

    def test_read_skips_legacy_only_for_its_shape(self):
        # LSK1 (no identity) is read only for 48 layers x 512 experts, the shape that wrote it
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "layer-skips.bin")
            self._skips(p, 0x314B534C, lf.LEGACY_LAYERS, lf.LEGACY_EXPERTS)
            s = lf.read_skips(p, lf.LEGACY_EXPERTS)
            self.assertEqual(len(s), lf.LEGACY_LAYERS)
            self._skips(p, 0x314B534C, 2, 512)
            with self.assertRaises(ValueError):
                lf.read_skips(p, 512)


if __name__ == "__main__":
    unittest.main()
