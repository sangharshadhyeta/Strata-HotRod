#!/usr/bin/env python3
"""Self-tests for tools/qdh/registry.py: schema constraints, lifecycle, STRP layout, fingerprint.

Run:  python tools/qdh/test_registry.py          (add -v for each test)
The registry tests use temporary databases and files only. The live test reads the real pack indexes and GGUF headers
(read-only) and is skipped when they are absent.
"""
from __future__ import annotations

import os
import random
import shutil
import sqlite3
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import registry as R  # noqa: E402


# ---------------------------------------------------------------- a reference STRP reader, from the engine's reader
def ref_read_strp(data: bytes, n_layers: int, n_expert: int):
    """Written from read_expert_profile (src/core/expert_cache.cpp): magic, the five uint32 header fields with the
    version checked first, the shape checked against the model, n_ranked <= slots, uint16 pairs in range, and
    the n_layers x n_expert int32 rank table. Returns (ranked pairs, table)."""
    if data[:4] != b"STRP":
        raise ValueError("does not start with STRP")
    version, nl, ne, slots, n_ranked = struct.unpack_from("<5I", data, 4)
    if version != 1:
        raise ValueError("version %d" % version)
    if (nl, ne) != (n_layers, n_expert):
        raise ValueError("shape %dx%d, model %dx%d" % (nl, ne, n_layers, n_expert))
    if n_ranked > slots:
        raise ValueError("more ranked pairs than slots")
    off = 4 + 20
    pairs = []
    for i in range(n_ranked):
        lay, ex = struct.unpack_from("<HH", data, off + 4 * i)
        if lay >= n_layers or ex >= n_expert:
            raise ValueError("pair %d out of range" % i)
        pairs.append((lay, ex))
    off += 4 * n_ranked
    table = list(struct.unpack_from("<%di" % (n_layers * n_expert), data, off))
    if off + 4 * n_layers * n_expert != len(data):
        raise ValueError("trailing or missing bytes")
    for rank, (lay, ex) in enumerate(pairs):
        if table[lay * n_expert + ex] != rank:
            raise ValueError("table disagrees with the ranked list at %d" % rank)
    return pairs, table


def make_registry(path: str, shape=(3, 4)) -> sqlite3.Connection:
    conn = R.connect(path)
    used = min(2, shape[1])    # top-2 routing, or every expert when there are fewer than two
    conn.execute("INSERT INTO models(model_id, name, kind, gguf_fingerprint, n_layers, n_expert, n_expert_used,"
                 " geometry_json, added_at) VALUES('m', 'test', 'host', '0000000000000000', ?, ?, ?, '{}', 'now')",
                 (shape[0], shape[1], used))
    conn.commit()
    return conn


def add_experts(conn, model_id: str, shape, origin="host-native"):
    for lay in range(shape[0]):
        for ex in range(shape[1]):
            conn.execute("INSERT INTO experts(model_id, layer, expert, origin_kind, status, bytes, format)"
                         " VALUES(?,?,?,?,'draft',100,'test')", (model_id, lay, ex, origin))
    conn.commit()


class SchemaTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="qdh-reg-")
        self.conn = make_registry(os.path.join(self.dir, "r.sqlite"))
        add_experts(self.conn, "m", (3, 4))

    def tearDown(self):
        self.conn.close()
        shutil.rmtree(self.dir, ignore_errors=True)

    def expect_refused(self, sql, args=()):
        with self.assertRaises(sqlite3.IntegrityError):
            self.conn.execute(sql, args)
        self.conn.rollback()

    def test_kind_origin_status_vocabularies(self):
        self.expect_refused("INSERT INTO models VALUES('x','x','guest','0',1,1,1,'{}','t')")
        self.expect_refused("INSERT INTO experts(model_id, layer, expert, origin_kind, status)"
                            " VALUES('m',0,0,'borrowed','draft')")
        self.expect_refused("UPDATE experts SET status='final' WHERE layer=0 AND expert=0")

    def test_unique_model_layer_expert(self):
        self.expect_refused("INSERT INTO experts(model_id, layer, expert, origin_kind, status)"
                            " VALUES('m',1,2,'host-native','draft')")

    def test_foreign_keys_and_ranges(self):
        self.expect_refused("INSERT INTO experts(model_id, layer, expert, origin_kind, status)"
                            " VALUES('nope',0,0,'host-native','draft')")
        self.expect_refused("INSERT INTO experts(model_id, layer, expert, origin_kind, status, bytes)"
                            " VALUES('m',5,5,'host-native','draft',0)")

    def test_validated_needs_stamp_and_draft_has_none(self):
        self.expect_refused("UPDATE experts SET status='validated' WHERE layer=0 AND expert=0")
        self.expect_refused("UPDATE experts SET validated_at='t' WHERE layer=0 AND expert=0")

    def test_source_columns_come_together(self):
        self.expect_refused("INSERT INTO experts(model_id, layer, expert, origin_kind, status, source_model_id)"
                            " VALUES('m',2,3,'donor-derived','draft','m')")

    def test_standin_cannot_point_at_itself(self):
        a, b = [r[0] for r in self.conn.execute("SELECT expert_pk FROM experts LIMIT 2")]
        self.expect_refused("INSERT INTO standins(requested_expert_pk, standin_expert_pk) VALUES(?,?)", (a, a))
        self.conn.execute("INSERT INTO standins(requested_expert_pk, standin_expert_pk) VALUES(?,?)", (a, b))
        self.conn.commit()


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="qdh-reg-")
        self.conn = make_registry(os.path.join(self.dir, "r.sqlite"))
        add_experts(self.conn, "m", (3, 4))
        self.pk = R.expert_pk(self.conn, "m", 1, 1)

    def tearDown(self):
        self.conn.close()
        shutil.rmtree(self.dir, ignore_errors=True)

    def status(self):
        return self.conn.execute("SELECT status, validated_at FROM experts WHERE expert_pk=?", (self.pk,)).fetchone()

    def test_forward_steps_only(self):
        R.advance(self.conn, self.pk, "profiled")
        R.advance(self.conn, self.pk, "aligned")
        with self.assertRaises(ValueError):
            R.advance(self.conn, self.pk, "profiled")    # backwards
        self.assertEqual(self.status()[0], "aligned")
        R.advance(self.conn, self.pk, "validated")       # the next forward step is allowed
        self.assertEqual(self.status()[0], "validated")

    def test_skipping_a_step_is_refused(self):
        with self.assertRaises(ValueError):
            R.advance(self.conn, self.pk, "aligned")     # draft -> aligned skips profiled

    def test_validation_stamps_time(self):
        for to in ("profiled", "aligned", "validated"):
            R.advance(self.conn, self.pk, to)
        status, stamp = self.status()
        self.assertEqual(status, "validated")
        self.assertIsNotNone(stamp)

    def test_retired_from_any_state_and_terminal(self):
        R.advance(self.conn, self.pk, "retired")
        self.assertEqual(self.status()[0], "retired")
        with self.assertRaises(ValueError):
            R.advance(self.conn, self.pk, "draft")

    def test_unknown_status_refused(self):
        with self.assertRaises(ValueError):
            R.advance(self.conn, self.pk, "final")

    def test_retired_excluded_from_ranking(self):
        R.advance(self.conn, self.pk, "retired")
        pairs = R.ranked_pairs(self.conn, "m")
        self.assertNotIn((1, 1), pairs)
        self.assertEqual(len(pairs), 3 * 4 - 1)


class StrpTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="qdh-reg-")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_hand_built_bytes(self):
        """3 layers x 4 experts. Ranked: (0,1) validated, (0,0) aligned, (2,3) draft; (1,0) retired (left out)."""
        conn = make_registry(os.path.join(self.dir, "r.sqlite"))
        add_experts(conn, "m", (3, 4))
        R.advance(conn, R.expert_pk(conn, "m", 0, 1), "profiled")
        R.advance(conn, R.expert_pk(conn, "m", 0, 1), "aligned")
        R.advance(conn, R.expert_pk(conn, "m", 0, 1), "validated")
        R.advance(conn, R.expert_pk(conn, "m", 0, 0), "profiled")
        R.advance(conn, R.expert_pk(conn, "m", 0, 0), "aligned")
        R.advance(conn, R.expert_pk(conn, "m", 1, 0), "retired")
        for lay in range(3):
            for ex in range(4):
                if (lay, ex) not in {(0, 1), (0, 0), (2, 3), (1, 0)}:
                    R.advance(conn, R.expert_pk(conn, "m", lay, ex), "retired")
        path = os.path.join(self.dir, "profile.bin")
        n = R.export_strp(conn, "m", path)
        self.assertEqual(n, 3)
        # header: "STRP", version 1, layers 3, experts 4, slots 3, n_ranked 3
        want = b"STRP" + struct.pack("<5I", 1, 3, 4, 3, 3)
        want += struct.pack("<6H", 0, 1, 0, 0, 2, 3)          # ranked pairs in rank order
        table = [-1] * 12
        table[0 * 4 + 1], table[0 * 4 + 0], table[2 * 4 + 3] = 0, 1, 2
        want += struct.pack("<12i", *table)
        self.assertEqual(len(want), 4 + 20 + 12 + 48)
        with open(path, "rb") as f:
            self.assertEqual(f.read(), want)
        self.assertFalse(os.path.exists(path + ".tmp"))
        ranked, back = ref_read_strp(want, 3, 4)
        self.assertEqual(ranked, [(0, 1), (0, 0), (2, 3)])
        conn.close()

    def test_round_trip_random_shapes(self):
        rng = random.Random(1)
        for trial in range(20):
            L, E = rng.randint(1, 6), rng.randint(1, 9)
            conn = make_registry(os.path.join(self.dir, "t%d.sqlite" % trial), shape=(L, E))
            add_experts(conn, "m", (L, E))
            for lay in range(L):
                for ex in range(E):
                    target = rng.choice(["draft", "profiled", "aligned", "validated", "retired"])
                    # the steps after draft, up to the target (draft is where every expert starts)
                    steps = R.LIFECYCLE[1:R.LIFECYCLE.index(target) + 1] if target != "retired" else ()
                    pk = R.expert_pk(conn, "m", lay, ex)
                    for to in steps:
                        R.advance(conn, pk, to)
                    if target == "retired":
                        R.advance(conn, pk, "retired")
            path = os.path.join(self.dir, "p%d.bin" % trial)
            n = R.export_strp(conn, "m", path)
            with open(path, "rb") as f:
                pairs, table = ref_read_strp(f.read(), L, E)
            self.assertEqual(len(pairs), n)
            self.assertEqual(pairs, R.ranked_pairs(conn, "m"))
            live = set(pairs)
            self.assertEqual(len(live), len(pairs))                     # each pair once
            for lay in range(L):
                for ex in range(E):
                    self.assertEqual(table[lay * E + ex] >= 0, (lay, ex) in live)
            conn.close()

    def test_empty_ranking(self):
        conn = make_registry(os.path.join(self.dir, "e.sqlite"), shape=(2, 2))
        add_experts(conn, "m", (2, 2))
        for lay in range(2):
            for ex in range(2):
                R.advance(conn, R.expert_pk(conn, "m", lay, ex), "retired")
        path = os.path.join(self.dir, "e.bin")
        self.assertEqual(R.export_strp(conn, "m", path), 0)
        with open(path, "rb") as f:
            pairs, table = ref_read_strp(f.read(), 2, 2)
        self.assertEqual((pairs, table), ([], [-1] * 4))
        conn.close()

    def test_out_of_range_pair_refused(self):
        with self.assertRaises(ValueError):
            R.strp_bytes(2, 2, [(2, 0)])


class FingerprintTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="qdh-fp-")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def write(self, name: str, data: bytes) -> str:
        p = os.path.join(self.dir, name)
        with open(p, "wb") as f:
            f.write(data)
        return p

    def test_hasher_matches_engine_vectors(self):
        """Vectors from the engine's SessionHasher and SessionIdentityBuilder: src/core/conversation_file.cpp,
        compiled as a standalone harness (not the engine build) with the same input bytes (i*37+11, mod 256)."""
        want = {0: 0x3FDF455F9DCF1E62, 1: 0x6DCE7C4A3409F7CD, 7: 0xB44E2F5615629D2A, 8: 0xF2B85511B2F6E830,
                31: 0x51DC44BB485BD09F, 32: 0xCC6B8AAADA790B2D, 33: 0x35EC49850475A832,
                64: 0x155CCCE4BF32BEFC, 100: 0x007708086B2F6FC1, 1000: 0x128DA10CFBDC59D9}
        for n, digest in want.items():
            h = R.SessionHasher(0)
            h.update(bytes((i * 37 + 11) & 255 for i in range(n)))
            self.assertEqual(h.digest(), digest, "length %d" % n)
        b = R.IdentityBuilder(0x5354524154414D44)
        b.u64("files", 3)
        b.str("role", "native shard 0")
        b.u64("sample", 0x1234ABCD)
        b.bytes_("head", b"hello")
        self.assertEqual(b.digest(), 0x3BB2CAB143E7948E)

    def test_streaming_equals_one_shot(self):
        data = bytes(range(256)) * 7
        one = R.SessionHasher(5)
        one.update(data)
        two = R.SessionHasher(5)
        for i in range(0, len(data), 13):
            two.update(data[i:i + 13])
        self.assertEqual(one.digest(), two.digest())

    def test_sensitivity_small_file(self):
        base = self.write("a.bin", b"x" * 100)
        fp = R.session_model_fingerprint([("r", base, False)])
        self.write("a.bin", b"x" * 99 + b"y")
        self.assertNotEqual(fp, R.session_model_fingerprint([("r", base, False)]))

    def test_sensitivity_head_tail_and_size_but_not_middle(self):
        mib = 1 << 20
        data = bytearray(random.Random(2).getrandbits(8) for _ in range(3 * mib))
        p = self.write("big.bin", bytes(data))
        fp = R.session_model_fingerprint([("r", p, False)])
        d = bytearray(data); d[5] ^= 1                     # head
        self.write("big.bin", bytes(d)); self.assertNotEqual(fp, R.session_model_fingerprint([("r", p, False)]))
        d = bytearray(data); d[-5] ^= 1                    # tail
        self.write("big.bin", bytes(d)); self.assertNotEqual(fp, R.session_model_fingerprint([("r", p, False)]))
        d = bytearray(data); d[3 * mib // 2] ^= 1          # middle, same size: the engine does not sample it
        self.write("big.bin", bytes(d)); self.assertEqual(fp, R.session_model_fingerprint([("r", p, False)]))
        self.write("big.bin", bytes(data) + b"\0")        # size change
        self.assertNotEqual(fp, R.session_model_fingerprint([("r", p, False)]))

    def test_role_and_order_matter_path_does_not_hash_itself(self):
        a = self.write("a.bin", b"alpha" * 50)
        b = self.write("b.bin", b"beta" * 50)
        fp = R.session_model_fingerprint([("one", a, False), ("two", b, False)])
        self.assertNotEqual(fp, R.session_model_fingerprint([("uno", a, False), ("two", b, False)]))
        self.assertNotEqual(fp, R.session_model_fingerprint([("two", b, False), ("one", a, False)]))
        copy = os.path.join(self.dir, "moved.bin")
        shutil.copy(a, copy)
        self.assertEqual(R.session_model_fingerprint([("one", a, False), ("two", b, False)]),
                         R.session_model_fingerprint([("one", copy, False), ("two", b, False)]))

    def test_optional_absent_and_required_missing(self):
        a = self.write("a.bin", b"alpha")
        missing = os.path.join(self.dir, "nope.bin")
        fp = R.session_model_fingerprint([("one", a, False), ("opt", missing, True)])
        self.assertNotEqual(fp, R.session_model_fingerprint([("one", a, False)]))
        with self.assertRaises(FileNotFoundError):
            R.session_model_fingerprint([("one", a, False), ("req", missing, False)])


class ParseTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="qdh-parse-")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_native_experts_formats(self):
        p = os.path.join(self.dir, "native_experts.txt")
        with open(p, "w") as f:
            f.write("# strata native experts v4: layer gu_type d_type offset blob_bytes (n_expert 2, total 12;\n")
            f.write("0 12 7 0 3 1 2 3\n")                              # v3-style: no shard column
            f.write("1 12 8 6 3 7 8 9 a.gguf,b.gguf,c.gguf\n")         # v4: per-role shards
        head, rows = R.read_native_experts(p)
        self.assertEqual(head, {"n_expert": 2, "total": 12})
        self.assertIsNone(rows[0]["shards"])
        self.assertEqual(rows[1]["shards"], ["a.gguf", "b.gguf", "c.gguf"])
        self.assertEqual(R.ggml_name(12), "Q4_K")
        self.assertEqual(R.ggml_name(7), "Q5_1")

    def test_pool_line(self):
        p = os.path.join(self.dir, "index.txt")
        with open(p, "w") as f:
            f.write("# strata pack index v3 -- generated by x\n# align 64 pool 1611813376 tensors 901\nblk 0 4\n")
        self.assertEqual(R.pack_pool_bytes(p), 1611813376)


class LiveTests(unittest.TestCase):
    """Reads the real pack indexes and GGUF headers, read-only. Skipped when the files are absent."""

    @classmethod
    def setUpClass(cls):
        cls.have = all(os.path.exists(s["pack"]) and os.path.isdir(s["gguf_dir"]) for s in R.MODELS)

    def test_real_geometry(self):
        if not self.have:
            self.skipTest("model files not present")
        want = {"qwen4-35b-a3b": (40, 256, 8), "qwen3.8-flash-next": (48, 512, 10)}
        for spec in R.MODELS:
            geo = R.gguf_geometry(R.gguf_shards(spec["gguf_dir"])[0])
            self.assertEqual((geo["n_layers"], geo["n_expert"], geo["n_expert_used"]), want[spec["model_id"]])

    def test_real_expert_bytes_match_pack_header(self):
        if not self.have:
            self.skipTest("model files not present")
        for spec in R.MODELS:
            desc = R.describe(spec)                   # raises if the rows or the byte total disagree
            self.assertEqual(len(desc["experts"]), desc["geo"]["n_layers"] * desc["geo"]["n_expert"])


if __name__ == "__main__":
    unittest.main(verbosity=2 if "-v" in sys.argv else 1)
