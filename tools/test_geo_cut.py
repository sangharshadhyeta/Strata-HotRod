#!/usr/bin/env python3
"""Offline tests for tools/geo_cut.py. Builds a tiny two-shard qwen4exp-shaped source in a temp dir (types F32, Q8_0,
Q4_K, Q5_K; random block bytes; 4 experts; 5 blocks with block 4 as the nextn/MTP block), then checks cut, pad,
layer and metadata handling, byte identity against independently computed slices, zero padding, refusals, and that
the output re-reads with tools/gguf_reader.py. Nothing outside the temp dir is written.

Run:  /usr/bin/python3 -I tools/test_geo_cut.py
"""
from __future__ import annotations

import contextlib
import io
import os
import pathlib
import random
import shutil
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gguf_reader as G  # noqa: E402
import gguf_writer as W  # noqa: E402
import geo_cut as GC  # noqa: E402

N_EMBD, N_EXP, FF, N_BLOCK, NEXTN, FAI = 256, 4, 512, 5, 1, 2
SHARD1 = "tiny-00001-of-00002.gguf"
SHARD2 = "tiny-00002-of-00002.gguf"
RB_F32, RB_Q4K, RB_Q5K, RB_Q8 = N_EMBD * 4, N_EMBD // 256 * 144, N_EMBD // 256 * 176, N_EMBD // 32 * 34


def _meta(w, key, type_name, value):
    w.metadata[key] = (type_name, value)


def build_sources(d: pathlib.Path, extra_blk0: bool = False, shard2_expert: bool = False):
    """Writes the two shards into d. Returns (shard1 path, shard2 path, {name: source bytes}).
    shard2_expert: blk.0.ffn_gate_exps.weight is moved into shard 2 (a tail tensor that a cut changes)."""
    rng = random.Random(7)
    src = {}
    tensors1 = []  # (name, shape, type, bytes)

    def add(name, shape, type_name, nbytes):
        b = rng.randbytes(nbytes)
        src[name] = b
        tensors1.append((name, shape, type_name, b))

    for L in range(N_BLOCK):
        p = f"blk.{L}."
        add(p + "ffn_gate_inp.weight", [N_EMBD, N_EXP], "F32", N_EXP * RB_F32)
        add(p + "ffn_gate_inp_shexp.weight", [N_EMBD], "F32", RB_F32)
        add(p + "ffn_gate_exps.weight", [N_EMBD, FF, N_EXP], "Q4_K", N_EXP * FF * RB_Q4K)
        add(p + "ffn_up_exps.weight", [N_EMBD, FF, N_EXP], "Q4_K", N_EXP * FF * RB_Q4K)
        add(p + "ffn_down_exps.weight", [FF, N_EMBD, N_EXP], "Q5_K", N_EXP * N_EMBD * (FF // 256 * 176))
        add(p + "ffn_gate_shexp.weight", [N_EMBD, FF], "Q8_0", FF * RB_Q8)
        add(p + "ffn_up_shexp.weight", [N_EMBD, FF], "Q8_0", FF * RB_Q8)
        add(p + "ffn_down_shexp.weight", [FF, N_EMBD], "Q8_0", N_EMBD * (FF // 32 * 34))
        add(p + "attn_norm.weight", [N_EMBD], "F32", RB_F32)
    if extra_blk0:
        add("blk.0.exp_probs_b.bias", [N_EXP], "F32", N_EXP * 4)
    add("token_embd.weight", [N_EMBD, 3], "Q8_0", 3 * RB_Q8)
    add("output.weight", [N_EMBD, 2], "Q4_K", 2 * RB_Q4K)

    shard2_tensors = []
    rng2 = random.Random(9)
    ple = ("per_layer_token_embd.weight", [N_EMBD, 5], "Q8_0", rng2.randbytes(5 * RB_Q8))
    src[ple[0]] = ple[3]
    shard2_tensors.append(ple)
    if shard2_expert:
        idx = next(i for i, t in enumerate(tensors1) if t[0] == "blk.0.ffn_gate_exps.weight")
        shard2_tensors.append(tensors1.pop(idx))

    total = len(tensors1) + len(shard2_tensors)

    def common(w, split_no):
        _meta(w, "split.no", "u32", split_no)
        _meta(w, "split.count", "u32", 2)
        _meta(w, "split.tensors.count", "u32", total)

    w1 = W.GGUFWriter(alignment=32)
    _meta(w1, "general.architecture", "string", "qwen4exp")
    _meta(w1, "general.name", "string", "Tiny")
    _meta(w1, "general.alignment", "u32", 32)
    _meta(w1, "general.file_type", "u32", 15)
    _meta(w1, "general.tags", "array:string", ["unsloth", "tiny"])
    _meta(w1, "qwen4exp.block_count", "u32", N_BLOCK)
    _meta(w1, "qwen4exp.embedding_length", "u32", N_EMBD)
    _meta(w1, "qwen4exp.expert_count", "u32", N_EXP)
    _meta(w1, "qwen4exp.expert_used_count", "u32", 2)
    _meta(w1, "qwen4exp.expert_feed_forward_length", "u32", FF)
    _meta(w1, "qwen4exp.expert_shared_feed_forward_length", "u32", FF)
    _meta(w1, "qwen4exp.nextn_predict_layers", "u32", NEXTN)
    _meta(w1, "qwen4exp.full_attention_interval", "u32", FAI)
    _meta(w1, "qwen4exp.attention.recurrent_layers", "array:bool", [i % 2 == 0 for i in range(N_BLOCK)])
    _meta(w1, "qwen4exp.attention.compress_ratios", "array:i32", [0, 4, 0, 4, 0])
    _meta(w1, "qwen4exp.ple.layers", "array:i32", [1])
    _meta(w1, "qwen4exp.ple.head_offsets", "array:u64", [0, 10, 20])
    _meta(w1, "tokenizer.ggml.tokens", "array:string", ["<a>", "b", "c"])
    _meta(w1, "qwen4exp.rope.freq_base", "f32", 10000000.0)
    common(w1, 0)
    for name, shape, t, b in tensors1:
        w1.add_raw(name, shape, t, b)

    w2 = W.GGUFWriter(alignment=32)
    common(w2, 1)
    for name, shape, t, b in shard2_tensors:
        w2.add_raw(name, shape, t, b)

    d.mkdir(parents=True, exist_ok=True)
    p1, p2 = d / SHARD1, d / SHARD2
    w1.write(p1)
    w2.write(p2)
    return p1, p2, src


def tensor_bytes(path: pathlib.Path, g: G.GGUFFile, name: str) -> bytes:
    t = next(t for t in g.tensors if t.name == name)
    with open(path, "rb") as fh:
        fh.seek(g.data_start + t.offset)
        return fh.read(t.expected_bytes())


def tensor_info(g: G.GGUFFile, name: str):
    return next((t for t in g.tensors if t.name == name), None)


def run_cli(args, out_root):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = GC.main(args, out_root=str(out_root))
    return rc, out.getvalue(), err.getvalue()


class GeoCutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix="geo_cut_test_"))
        cls.src_dir = cls.tmp / "src"
        cls.out_root = cls.tmp / "out"
        cls.out_root.mkdir()
        cls.s1, cls.s2, cls.src = build_sources(cls.src_dir)
        cls.s1x, _, cls.srcx = build_sources(cls.tmp / "srcx", extra_blk0=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def out(self, name):
        return self.out_root / name

    # ------------------------------------------------------------ cut
    def test_cut_experts_top_k_ffn(self):
        o = self.out("cut.gguf")
        rc, _, err = run_cli(["--gguf", str(self.s1), "--out", str(o), "--experts", "2", "--top-k", "1",
                              "--ffn", "256"], self.out_root)
        self.assertEqual(rc, 0, err)
        g = G.GGUFFile(o)
        md = g.metadata
        self.assertEqual(md["qwen4exp.expert_count"], 2)
        self.assertEqual(md["qwen4exp.expert_used_count"], 1)
        self.assertEqual(md["qwen4exp.expert_feed_forward_length"], 256)
        self.assertEqual(md["qwen4exp.expert_shared_feed_forward_length"], 256)
        self.assertEqual(md["qwen4exp.block_count"], N_BLOCK)          # MTP kept (no --layers, no --drop-mtp)
        self.assertEqual(md["qwen4exp.nextn_predict_layers"], NEXTN)
        self.assertNotIn("split.count", md)
        self.assertNotIn("split.no", md)
        self.assertNotIn("split.tensors.count", md)
        self.assertIn(SHARD1, md["geo_cut.source"])
        self.assertIn("--experts", md["geo_cut.args"])
        self.assertEqual(g.meta_types["qwen4exp.block_count"], "u32")
        self.assertEqual(md["tokenizer.ggml.tokens"], ["<a>", "b", "c"])
        self.assertEqual(md["qwen4exp.attention.compress_ratios"], [0, 4, 0, 4, 0])
        self.assertEqual(g.alignment, 32)
        # one output file, both shards' tensors
        self.assertEqual(len(g.tensors), 9 * N_BLOCK + 2 + 1)
        for L in range(N_BLOCK):
            p = f"blk.{L}."
            gate = tensor_info(g, p + "ffn_gate_exps.weight")
            self.assertEqual(gate.shape, [N_EMBD, 256, 2])
            self.assertEqual(gate.type_name, "Q4_K")
            self.assertEqual(tensor_info(g, p + "ffn_down_exps.weight").shape, [256, N_EMBD, 2])
            self.assertEqual(tensor_info(g, p + "ffn_gate_inp.weight").shape, [N_EMBD, 2])
            self.assertEqual(tensor_info(g, p + "ffn_gate_shexp.weight").shape, [N_EMBD, 256])
            self.assertEqual(tensor_info(g, p + "ffn_down_shexp.weight").shape, [256, N_EMBD])
            self.assertEqual(tensor_info(g, p + "ffn_gate_inp_shexp.weight").shape, [N_EMBD])
        self.assertEqual(tensor_info(g, "per_layer_token_embd.weight").shape, [N_EMBD, 5])

    def test_cut_bytes_are_source_slices(self):
        o = self.out("cut_bytes.gguf")
        rc, _, err = run_cli(["--gguf", str(self.s1), "--out", str(o), "--experts", "2", "--top-k", "1",
                              "--ffn", "256"], self.out_root)
        self.assertEqual(rc, 0, err)
        g = G.GGUFFile(o)
        for L in (0, N_BLOCK - 1):                      # a trunk block and the MTP block
            p = f"blk.{L}."
            s = self.src
            # gate/up: experts 0..1, rows 0..255 of 512 (each row is one Q4_K block = RB_Q4K bytes)
            for part in ("ffn_gate_exps.weight", "ffn_up_exps.weight"):
                slab = FF * RB_Q4K
                want = b"".join(s[p + part][e * slab: e * slab + 256 * RB_Q4K] for e in range(2))
                self.assertEqual(tensor_bytes(o, g, p + part), want, part)
            # down: each row of 512 elements is 2 Q5_K blocks (352 bytes); keep the first block (176 bytes)
            rowb = FF // 256 * 176
            slab = N_EMBD * rowb
            want = b"".join(
                s[p + "ffn_down_exps.weight"][e * slab + r * rowb: e * slab + r * rowb + 176]
                for e in range(2) for r in range(N_EMBD))
            self.assertEqual(tensor_bytes(o, g, p + "ffn_down_exps.weight"), want)
            # router: first 2 rows (F32, one row = RB_F32 bytes)
            self.assertEqual(tensor_bytes(o, g, p + "ffn_gate_inp.weight"), s[p + "ffn_gate_inp.weight"][:2 * RB_F32])
            # shared gate/up: first 256 rows of Q8_0; shared down: first 8 of 16 blocks of each row
            self.assertEqual(tensor_bytes(o, g, p + "ffn_gate_shexp.weight"),
                             s[p + "ffn_gate_shexp.weight"][:256 * RB_Q8])
            dn = b"".join(s[p + "ffn_down_shexp.weight"][r * (FF // 32 * 34): r * (FF // 32 * 34) + 8 * 34]
                          for r in range(N_EMBD))
            self.assertEqual(tensor_bytes(o, g, p + "ffn_down_shexp.weight"), dn)
            # untouched tensors are byte-identical
            self.assertEqual(tensor_bytes(o, g, p + "attn_norm.weight"), s[p + "attn_norm.weight"])
            self.assertEqual(tensor_bytes(o, g, p + "ffn_gate_inp_shexp.weight"), s[p + "ffn_gate_inp_shexp.weight"])
        self.assertEqual(tensor_bytes(o, g, "token_embd.weight"), self.src["token_embd.weight"])
        self.assertEqual(tensor_bytes(o, g, "per_layer_token_embd.weight"), self.src["per_layer_token_embd.weight"])

    def test_cut_is_streamed_identically_with_small_chunks(self):
        o1 = self.out("chunk_big.gguf")
        o2 = self.out("chunk_small.gguf")
        args = ["--experts", "2", "--top-k", "1", "--ffn", "256"]
        rc1, _, _ = run_cli(["--gguf", str(self.s1), "--out", str(o1)] + args, self.out_root)
        old = GC.CHUNK
        GC.CHUNK = 37                                   # odd size: many chunks per tensor
        try:
            rc2, _, _ = run_cli(["--gguf", str(self.s1), "--out", str(o2)] + args, self.out_root)
        finally:
            GC.CHUNK = old
        self.assertEqual((rc1, rc2), (0, 0))
        self.assertEqual(o1.read_bytes(), o2.read_bytes())

    def test_drop_mtp_without_layers(self):
        o = self.out("nomtp.gguf")
        rc, _, err = run_cli(["--gguf", str(self.s1), "--out", str(o), "--drop-mtp"], self.out_root)
        self.assertEqual(rc, 0, err)
        g = G.GGUFFile(o)
        md = g.metadata
        self.assertEqual(md["qwen4exp.block_count"], N_BLOCK - 1)
        self.assertEqual(md["qwen4exp.nextn_predict_layers"], 0)
        self.assertEqual(md["qwen4exp.attention.recurrent_layers"], [i % 2 == 0 for i in range(N_BLOCK - 1)])
        self.assertEqual(md["qwen4exp.attention.compress_ratios"], [0, 4, 0, 4])
        self.assertIsNone(tensor_info(g, "blk.4.ffn_gate_exps.weight"))
        self.assertEqual(tensor_bytes(o, g, "blk.3.ffn_gate_exps.weight"), self.src["blk.3.ffn_gate_exps.weight"])

    def test_layers_cut(self):
        o = self.out("layers.gguf")
        rc, _, err = run_cli(["--gguf", str(self.s1), "--out", str(o), "--layers", "2", "--ffn", "256",
                              "--experts", "4", "--top-k", "2"], self.out_root)
        self.assertEqual(rc, 0, err)
        g = G.GGUFFile(o)
        md = g.metadata
        self.assertEqual(md["qwen4exp.block_count"], 2)
        self.assertEqual(md["qwen4exp.nextn_predict_layers"], 0)
        self.assertEqual(md["qwen4exp.attention.recurrent_layers"], [True, False])
        self.assertEqual(md["qwen4exp.attention.compress_ratios"], [0, 4])
        self.assertEqual(md["qwen4exp.ple.layers"], [1])
        for L in (2, 3, 4):
            self.assertIsNone(tensor_info(g, f"blk.{L}.attn_norm.weight"))
        self.assertIsNotNone(tensor_info(g, "blk.1.attn_norm.weight"))
        self.assertEqual(tensor_bytes(o, g, "blk.1.ffn_down_shexp.weight")[:16],
                         self.src["blk.1.ffn_down_shexp.weight"][:16])

    def test_layers_must_be_multiple_of_interval(self):
        rc, _, err = run_cli(["--gguf", str(self.s1), "--out", str(self.out("bad_layers.gguf")), "--layers", "1"],
                             self.out_root)
        self.assertEqual(rc, 2)
        self.assertIn("full_attention_interval", err)
        self.assertFalse(self.out("bad_layers.gguf").exists())

    # ------------------------------------------------------------ pad
    def test_pad_ffn_zero_blocks(self):
        o = self.out("pad.gguf")
        rc, _, err = run_cli(["--gguf", str(self.s1), "--out", str(o), "--ffn", "1024", "--drop-mtp"],
                             self.out_root)
        self.assertEqual(rc, 0, err)
        g = G.GGUFFile(o)
        md = g.metadata
        self.assertEqual(md["qwen4exp.expert_feed_forward_length"], 1024)
        self.assertEqual(md["qwen4exp.expert_count"], N_EXP)
        p = "blk.0."
        s = self.src
        self.assertEqual(tensor_info(g, p + "ffn_gate_exps.weight").shape, [N_EMBD, 1024, N_EXP])
        self.assertEqual(tensor_info(g, p + "ffn_down_exps.weight").shape, [1024, N_EMBD, N_EXP])
        # gate: original 512 rows per expert, then 512 zero rows (each row RB_Q4K bytes)
        gb = tensor_bytes(o, g, p + "ffn_gate_exps.weight")
        slab = FF * RB_Q4K
        for e in range(N_EXP):
            self.assertEqual(gb[e * 1024 * RB_Q4K: e * 1024 * RB_Q4K + slab], s[p + "ffn_gate_exps.weight"][e * slab:(e + 1) * slab])
            self.assertEqual(gb[e * 1024 * RB_Q4K + slab: (e + 1) * 1024 * RB_Q4K], bytes(slab))
        # down: rows of 1024 elements = 4 Q5_K blocks; the first 2 are the original row, the last 2 are zero
        rowb_o = FF // 256 * 176
        rowb_n = 1024 // 256 * 176
        db = tensor_bytes(o, g, p + "ffn_down_exps.weight")
        sd = s[p + "ffn_down_exps.weight"]
        for e in range(N_EXP):
            for r in range(N_EMBD):
                row = db[(e * N_EMBD + r) * rowb_n: (e * N_EMBD + r + 1) * rowb_n]
                self.assertEqual(row[:rowb_o], sd[(e * N_EMBD + r) * rowb_o: (e * N_EMBD + r + 1) * rowb_o])
                self.assertEqual(row[rowb_o:], bytes(rowb_n - rowb_o))
        # shared FFN padded: gate rows and down blocks
        gs = tensor_bytes(o, g, p + "ffn_gate_shexp.weight")
        self.assertEqual(gs[: 512 * RB_Q8], s[p + "ffn_gate_shexp.weight"])
        self.assertEqual(gs[512 * RB_Q8:], bytes(512 * RB_Q8))
        ds = tensor_bytes(o, g, p + "ffn_down_shexp.weight")
        self.assertEqual(len(ds), N_EMBD * (1024 // 32 * 34))
        for r in range(N_EMBD):
            row = ds[r * 1024 // 32 * 34: (r + 1) * 1024 // 32 * 34]
            self.assertEqual(row[: FF // 32 * 34], s[p + "ffn_down_shexp.weight"][r * FF // 32 * 34:(r + 1) * FF // 32 * 34])
            self.assertEqual(row[FF // 32 * 34:], bytes(1024 // 32 * 34 - FF // 32 * 34))

    # ------------------------------------------------------------ refusals and rules
    def test_misaligned_ffn_is_refused(self):
        o = self.out("misaligned.gguf")
        rc, _, err = run_cli(["--gguf", str(self.s1), "--out", str(o), "--ffn", "300"], self.out_root)
        self.assertEqual(rc, 2)
        self.assertIn("multiple of", err)
        self.assertFalse(o.exists())

    def test_misaligned_q8_is_refused(self):
        rc, _, err = run_cli(["--gguf", str(self.s1), "--dry-run", "--ffn", "260"], self.out_root)
        self.assertEqual(rc, 2)
        self.assertIn("multiple of", err)

    def test_top_k_and_experts_limits(self):
        rc, _, err = run_cli(["--gguf", str(self.s1), "--dry-run", "--top-k", "5"], self.out_root)
        self.assertEqual(rc, 2)
        rc, _, err = run_cli(["--gguf", str(self.s1), "--dry-run", "--experts", "8"], self.out_root)
        self.assertEqual(rc, 2)
        self.assertIn("--experts", err)

    def test_out_path_rules(self):
        outside = self.tmp / "elsewhere" / "x.gguf"
        rc, _, err = run_cli(["--gguf", str(self.s1), "--out", str(outside), "--drop-mtp"], self.out_root)
        self.assertEqual(rc, 2)
        self.assertIn("must be under", err)
        self.assertFalse(outside.exists())
        bad = self.out("x.bin")
        rc, _, err = run_cli(["--gguf", str(self.s1), "--out", str(bad)], self.out_root)
        self.assertEqual(rc, 2)
        self.assertIn(".gguf", err)
        done = self.out("exists.gguf")
        done.write_bytes(b"keep")
        rc, _, err = run_cli(["--gguf", str(self.s1), "--out", str(done), "--drop-mtp"], self.out_root)
        self.assertEqual(rc, 2)
        self.assertIn("overwrite", err)
        self.assertEqual(done.read_bytes(), b"keep")

    def test_unknown_per_expert_tensor_is_refused(self):
        rc, _, err = run_cli(["--gguf", str(self.s1x), "--dry-run"], self.out_root)
        self.assertEqual(rc, 2)
        self.assertIn("exp_probs", err)

    def test_dry_run_writes_nothing(self):
        before = sorted(os.listdir(self.out_root))
        rc, out, err = run_cli(["--gguf", str(self.s1), "--dry-run", "--experts", "2", "--top-k", "1",
                                "--ffn", "256"], self.out_root)
        self.assertEqual(rc, 0, err)
        self.assertIn("dry run: nothing written", out)
        self.assertEqual(sorted(os.listdir(self.out_root)), before)

    def test_dry_run_size_matches_written_file(self):
        o = self.out("sized.gguf")
        args = ["--experts", "2", "--top-k", "1", "--ffn", "1024", "--layers", "2"]
        rc, out, err = run_cli(["--gguf", str(self.s1), "--dry-run"] + args, self.out_root)
        self.assertEqual(rc, 0, err)
        total = int([line for line in out.splitlines() if line.startswith("total output size")][0]
                    .split("(")[0].split(":")[1].strip().split()[0])
        rc, _, err = run_cli(["--gguf", str(self.s1), "--out", str(o)] + args, self.out_root)
        self.assertEqual(rc, 0, err)
        self.assertEqual(o.stat().st_size, total)

    def test_source_and_output_data_sections_are_aligned(self):
        for path in (self.s1, self.out("cut.gguf")):
            g = G.GGUFFile(path)
            self.assertEqual(g.data_start % 32, 0)
            for t in g.tensors:
                self.assertEqual(t.offset % 32, 0, t.name)


class ReuseTailTest(unittest.TestCase):
    """--reuse-tail-shards: shard 1 is written, shard 2 is a symlink to the source's shard 2."""
    ALL = 9 * N_BLOCK + 2 + 1

    @classmethod
    def setUpClass(cls):
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix="geo_cut_reuse_"))
        cls.out_root = cls.tmp / "out"
        cls.out_root.mkdir()
        cls.s1, cls.s2, cls.src = build_sources(cls.tmp / "src")
        cls.e1, cls.e2, _ = build_sources(cls.tmp / "srce", shard2_expert=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    CUT = ["--experts", "2", "--top-k", "1", "--ffn", "256", "--reuse-tail-shards"]

    def test_writes_shard1_and_symlink(self):
        out = self.out_root / "ru-00001-of-00002.gguf"
        link = self.out_root / "ru-00002-of-00002.gguf"
        rc, _, err = run_cli(["--gguf", str(self.s1), "--out", str(out)] + self.CUT, self.out_root)
        self.assertEqual(rc, 0, err)
        self.assertTrue(os.path.islink(link))
        self.assertEqual(os.readlink(link), os.path.realpath(self.s2))
        # the engine's rules, as geo_cut and iq_pack check them: both shards open together
        paths, files = GC.open_shards(out)
        self.assertEqual(sum(len(g.tensors) for g in files), self.ALL)
        m0 = files[0].metadata
        self.assertEqual((m0["split.no"], m0["split.count"], m0["split.tensors.count"]), (0, 2, self.ALL))
        self.assertEqual(m0["qwen4exp.expert_count"], 2)
        self.assertEqual(files[1].metadata["split.no"], 1)
        self.assertEqual(files[1].metadata["split.tensors.count"], self.ALL)
        names = {t.name for g in files for t in g.tensors}
        self.assertEqual(names, set(self.src))
        # shard 1 holds the cut tensors, shard 2 holds only the PLE table
        self.assertEqual(tensor_info(files[1], "per_layer_token_embd.weight").shape, [N_EMBD, 5])
        self.assertIsNone(tensor_info(files[0], "per_layer_token_embd.weight"))
        self.assertEqual(tensor_info(files[0], "blk.0.ffn_gate_exps.weight").shape, [N_EMBD, 256, 2])
        # bytes of the tail through the symlink equal the source
        ple = "per_layer_token_embd.weight"
        self.assertEqual(tensor_bytes(link, G.GGUFFile(link), ple), self.src[ple])
        # iq_pack's multi-shard opening reads the same tensors through the link
        try:
            import iq_pack as IQ          # needs numpy: run this suite once under an interpreter that has it
        except ImportError:
            self.skipTest("iq_pack needs numpy")
        m = IQ.Model(out)
        self.assertEqual(set(m.where), set(self.src))
        self.assertEqual(m.bytes(ple).tobytes(), self.src[ple])

    def test_dry_run_writes_nothing(self):
        out = self.out_root / "dr-00001-of-00002.gguf"
        rc, text, err = run_cli(["--gguf", str(self.s1), "--out", str(out), "--dry-run"] + self.CUT, self.out_root)
        self.assertEqual(rc, 0, err)
        self.assertIn("shard 1 holds", text)
        self.assertFalse(os.path.lexists(out))
        self.assertFalse(os.path.lexists(self.out_root / "dr-00002-of-00002.gguf"))

    def test_refuses_changed_tail_tensor(self):
        out = self.out_root / "tc-00001-of-00002.gguf"
        rc, _, err = run_cli(["--gguf", str(self.e1), "--out", str(out)] + self.CUT, self.out_root)
        self.assertEqual(rc, 2)
        self.assertIn("blk.0.ffn_gate_exps.weight", err)
        self.assertIn("changed", err)
        self.assertFalse(os.path.lexists(out))
        self.assertFalse(os.path.lexists(self.out_root / "tc-00002-of-00002.gguf"))

    def test_refuses_wrong_out_name(self):
        for bad in ("wrong.gguf", "ru-00002-of-00002.gguf"):
            rc, _, err = run_cli(["--gguf", str(self.s1), "--out", str(self.out_root / bad)] + self.CUT, self.out_root)
            self.assertEqual(rc, 2, bad)
            self.assertIn("-00001-of-00002.gguf", err)
            self.assertFalse(os.path.lexists(self.out_root / bad))

    def test_refuses_total_change(self):
        # --drop-mtp removes the MTP block's tensors from shard 1: the symlinked shard 2 would still declare 49
        out = self.out_root / "tt-00001-of-00002.gguf"
        rc, _, err = run_cli(["--gguf", str(self.s1), "--out", str(out), "--drop-mtp"] + self.CUT, self.out_root)
        self.assertEqual(rc, 2)
        self.assertIn("split.tensors.count", err)
        self.assertFalse(os.path.lexists(out))

    def test_refuses_existing_symlink_name(self):
        out = self.out_root / "ex-00001-of-00002.gguf"
        (self.out_root / "ex-00002-of-00002.gguf").write_bytes(b"x")
        rc, _, err = run_cli(["--gguf", str(self.s1), "--out", str(out)] + self.CUT, self.out_root)
        self.assertEqual(rc, 2)
        self.assertIn("already exists", err)
        self.assertFalse(os.path.lexists(out))

    def test_chained_cut_resolves_to_real_tail(self):
        a = self.out_root / "chA-00001-of-00002.gguf"
        b = self.out_root / "chB-00001-of-00002.gguf"
        rc, _, err = run_cli(["--gguf", str(self.s1), "--out", str(a)] + self.CUT, self.out_root)
        self.assertEqual(rc, 0, err)
        rc, _, err = run_cli(["--gguf", str(a), "--out", str(b), "--experts", "1", "--top-k", "1",
                              "--reuse-tail-shards"], self.out_root)
        self.assertEqual(rc, 0, err)
        link = self.out_root / "chB-00002-of-00002.gguf"
        self.assertEqual(os.readlink(link), os.path.realpath(self.s2))   # the real file, not A's link
        paths, files = GC.open_shards(b)
        self.assertEqual(sum(len(g.tensors) for g in files), self.ALL)
        self.assertEqual(tensor_bytes(link, G.GGUFFile(link), "per_layer_token_embd.weight"),
                         self.src["per_layer_token_embd.weight"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
