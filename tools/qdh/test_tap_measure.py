#!/usr/bin/env python3
"""Synthetic test for tap_measure.py (no real recordings, no GPU).

Builds a tiny extract directory in the layout of Strata-rt-offline tools/predictor/router_offline.py `extract`
(x_LL, xmix_LL, have_LL, ids_LL, logits_LL, W_LL, tokens.npy, meta.json) and a tiny GGUF with router tensors and an
attention tensor in one layer.  Planted signal:
  layer 0 (recurrent): nothing planted (null)
  layer 1 (attention): the mixing part of the continuation carries the REDO-vs-NEW direction; the rest does not
  layer 2 (recurrent): the rest carries it; the mixing part does not
Checks: every per-layer number against a naive reference on the same arrays; the probe families separate where the
signal was planted and sit at chance where it was not; the compare mode flags the changes it should.

Run:  /usr/bin/python3 tools/qdh/test_tap_measure.py
"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
import _paths  # noqa: E402  the repo's gguf-py locator (tools/_paths.py)
try:
    _paths.add_gguf_py()
except SystemExit:
    # this worktree has no third_party/llama.cpp clone: the project's pinned llama.cpp (the build's STRATA_GGML_DIR)
    _PINNED = "/home/Projects/llama-pinned/gguf-py"
    if os.path.isdir(os.path.join(_PINNED, "gguf")):
        sys.path.insert(0, _PINNED)
    else:
        raise
import tap_measure as tm  # noqa: E402

NAMES = ["NEW", "REDO", "SAMETOK"]
KINDS = ["arith", "code", "tr", "sum", "qa"]
H, NE, K, T = 32, 16, 4, 18         # width, experts, top-K, positions per request (T > 16: the d16 lookup exists)
CONT = list(range(3, 8))            # continuation positions
N_LAYERS = 3
ATTN = {1}                          # layer 1 is an attention layer (attn_q tensor)
PLANT_XMIX = {1}
PLANT_REST = {2}


def bf16_bits(f):
    return (np.asarray(f, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def bf16_val(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def write_gguf(path, W, nextn=0):
    """A GGUF with len(W) blocks (block_count = len(W)); the last `nextn` blocks are the MTP (nextn) blocks."""
    import gguf
    w = gguf.GGUFWriter(path, "llama")
    w.add_block_count(len(W))
    if nextn:
        w.add_nextn_predict_layers(nextn)
    w.add_expert_used_count(K)
    for l in range(len(W)):
        w.add_tensor("blk.%d.ffn_gate_inp.weight" % l, W[l].astype(np.float32))
        if l in ATTN:
            w.add_tensor("blk.%d.attn_q.weight" % l, np.zeros((4, 4), np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def make_fixture(root):
    rng = np.random.default_rng(7)
    C = 3 * len(KINDS) * 4                                  # 5 kinds x 4 items x 3 variants
    cases = []
    tok_rows = []
    kind_of_case = []
    for ci in range(C):
        kind = KINDS[ci // 12]
        var = ci % 3
        item = "%s%d" % (kind, (ci // 3) % 4)
        cases.append({"id": item, "domain": kind, "variant": NAMES[var], "question": "q", "cont": "c"})
        kind_of_case.append(ci // 12)
    cases_path = os.path.join(root, "cases.jsonl")
    with open(cases_path, "w") as f:
        for c in cases:
            f.write(json.dumps(c) + "\n")
    req = {ci: 100 + ci for ci in range(C)}                  # request ids are not the case indices
    u = rng.standard_normal(H)
    u /= np.linalg.norm(u)
    kind_off = 2.0 * rng.standard_normal((len(KINDS), H))
    W = [rng.standard_normal((NE, H)).astype(np.float32) / np.sqrt(H) for _ in range(N_LAYERS)]
    n = C * T
    lab_of_var = {0: -1.0, 1: 1.0, 2: 0.0}                   # NEW, REDO, SAMETOK
    X = {l: np.zeros((n, H), np.float32) for l in range(N_LAYERS)}
    XM = {l: np.zeros((n, H), np.float32) for l in range(N_LAYERS)}
    HAVE = {l: np.ones(n, np.uint8) for l in range(N_LAYERS)}
    row = 0
    tok = np.zeros((n, 7), np.int64)
    for ci in range(C):
        lab = lab_of_var[ci % 3]
        for p in range(T):
            tok[row] = (req[ci], ci, kind_of_case[ci], ci % 3, p, int(rng.integers(0, 1000)), 1 if p in CONT else 0)
            for l in range(N_LAYERS):
                m = rng.standard_normal(H) + kind_off[kind_of_case[ci]]
                r = rng.standard_normal(H)
                if p in CONT and l in PLANT_XMIX:
                    m = m + 3.0 * lab * u
                if p in CONT and l in PLANT_REST:
                    r = r + 3.0 * lab * u
                if l in ATTN and p == 0:                     # no mixing record for the first position
                    m = np.zeros(H)
                    HAVE[l][row] = 0
                mb = bf16_bits(m)
                rb = r
                xb = bf16_bits(bf16_val(mb) + rb)            # x = xmix + rest, both bf16 rounded
                XM[l][row] = bf16_val(mb)
                X[l][row] = bf16_val(xb)
            row += 1
    ids = {}
    for l in range(N_LAYERS):
        ids[l] = np.argsort(rng.random((n, NE)), axis=1)[:, :K].astype(np.int16)
    d = os.path.join(root, "extract")
    os.makedirs(d)
    for l in range(N_LAYERS):
        np.save(os.path.join(d, "x_%02d.npy" % l), bf16_bits(X[l].reshape(-1)).reshape(n, H))
        np.save(os.path.join(d, "xmix_%02d.npy" % l), bf16_bits(XM[l].reshape(-1)).reshape(n, H))
        np.save(os.path.join(d, "have_%02d.npy" % l), HAVE[l].reshape(n, 1))   # the writer's shape: uint8 [n, 1]
        np.save(os.path.join(d, "ids_%02d.npy" % l), ids[l])
        np.save(os.path.join(d, "logits_%02d.npy" % l), (bf16_val(bf16_bits(X[l])) @ W[l].T).astype(np.float32))
        np.save(os.path.join(d, "W_%02d.npy" % l), W[l])
    np.save(os.path.join(d, "tokens.npy"), tok)
    meta = dict(n_layers=N_LAYERS, H=H, NE=NE, K=K, rows=n, layers=list(range(N_LAYERS)), kinds=KINDS, variants=NAMES,
                xmix_all={str(l): bool(HAVE[l].all()) for l in range(N_LAYERS)}, spans={})
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump(meta, f)
    gguf_path = os.path.join(root, "router.gguf")
    write_gguf(gguf_path, W)
    return d, gguf_path, cases_path, dict(X=X, XM=XM, HAVE=HAVE, ids=ids, W=W, tok=tok)


def read_cols(path):
    with open(path) as f:
        cols = f.readline().rstrip("\n").split("\t")
        rows = [dict(zip(cols, line.rstrip("\n").split("\t"))) for line in f if line.strip()]
    return {int(r["layer"]): {c: (float(r[c]) if c not in ("kind",) else r[c]) for c in cols} for r in rows}


def naive_reference(fx):
    """Per layer, the numbers computed one row at a time in float64 from the same arrays (no tool code)."""
    tok = fx["tok"]
    n = tok.shape[0]
    out = {}
    for l in range(N_LAYERS):
        W = fx["W"][l].astype(np.float64)
        x = fx["X"][l].astype(np.float64)
        xm = fx["XM"][l].astype(np.float64)
        have = fx["HAVE"][l].astype(bool)
        ids = fx["ids"][l]
        rest = x - xm
        ratio, cosv, sratio = np.zeros(n), np.zeros(n), np.zeros(n)
        for r in range(n):
            nx, nm = np.linalg.norm(x[r]), np.linalg.norm(xm[r])
            ratio[r] = nm / nx
            cosv[r] = xm[r] @ x[r] / (nx * nm) if nm > 0 else 0.0
            sf = W @ x[r]
            sm = W @ xm[r]
            sf -= sf.mean()
            sm -= sm.mean()
            sratio[r] = np.linalg.norm(sm) / np.linalg.norm(sf)
        g = {}
        g["size_all"] = ratio.mean()
        g["cos_all"] = cosv.mean()
        g["sratio_all"] = sratio.mean()
        g["size_have"] = ratio[have].mean()
        g["cos_have"] = cosv[have].mean()
        g["sratio_have"] = sratio[have].mean()
        for vi, vn in enumerate(NAMES):
            m = have & (tok[:, 3] == vi) & (tok[:, 6] == 1)
            g["size_cont_%s" % vn] = ratio[m].mean()
            g["cos_cont_%s" % vn] = cosv[m].mean()
            g["sratio_cont_%s" % vn] = sratio[m].mean()

        def topk(v):
            return set(np.argsort(-v)[:K].tolist())
        ov_m, ov_r = [], []
        ov_d = {dd: {"mix": [], "pick": [], "rest": []} for dd in (1, 4, 16)}
        index = {(int(tok[i, 0]), int(tok[i, 4])): i for i in range(n)}
        for r in range(n):
            if not have[r]:
                continue
            picks = set(ids[r].tolist())
            ov_m.append(len(topk(W @ xm[r]) & picks) / K)
            ov_r.append(len(topk(W @ (rest[r])) & picks) / K)
            for dd in ov_d:
                j = index.get((int(tok[r, 0]), int(tok[r, 4]) - dd))
                if j is not None:
                    earlier = set(ids[j].tolist())
                    ov_d[dd]["mix"].append(len(topk(W @ xm[r]) & earlier) / K)
                    ov_d[dd]["pick"].append(len(picks & earlier) / K)
                    ov_d[dd]["rest"].append(len(topk(W @ rest[r]) & earlier) / K)
        g["ov_mix_top"] = np.mean(ov_m)
        g["ov_rest_top"] = np.mean(ov_r)
        for dd in ov_d:
            for name in ("mix", "pick", "rest"):
                g["ov_%s_d%d" % (name, dd)] = np.mean(ov_d[dd][name])
        out[l] = g
    return out


class TapMeasureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp(prefix="tapm_test_")
        cls.d, cls.gguf, cls.cases, cls.fx = make_fixture(cls.root)
        cls.out = os.path.join(cls.root, "out.tsv")
        with contextlib.redirect_stdout(io.StringIO()):
            tm.main(["--dir", cls.d, "--gguf", cls.gguf, "--cases", cls.cases, "--out", cls.out])
        cls.res = read_cols(cls.out)
        cls.ref = naive_reference(cls.fx)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def test_kinds_from_gguf(self):
        self.assertEqual(self.res[1]["kind"], "attn")
        self.assertEqual(self.res[0]["kind"], "rec")
        self.assertEqual(self.res[2]["kind"], "rec")

    def test_size_and_score_numbers_match_naive_reference(self):
        keys = ["size_all", "cos_all", "sratio_all", "size_have", "cos_have", "sratio_have",
                "size_cont_NEW", "cos_cont_NEW", "sratio_cont_NEW", "size_cont_REDO", "cos_cont_REDO",
                "sratio_cont_REDO", "size_cont_SAMETOK", "cos_cont_SAMETOK", "sratio_cont_SAMETOK"]
        for l in range(N_LAYERS):
            for k in keys:
                self.assertAlmostEqual(self.res[l][k], self.ref[l][k], places=4, msg="layer %d %s" % (l, k))

    def test_overlap_numbers_match_naive_reference(self):
        for l in range(N_LAYERS):
            for k in ["ov_mix_top", "ov_rest_top"] + \
                    ["ov_%s_d%d" % (name, o) for o in (1, 4, 16) for name in ("mix", "pick", "rest")]:
                self.assertIn(k, self.res[l])
                self.assertAlmostEqual(self.res[l][k], self.ref[l][k], places=6, msg="layer %d %s" % (l, k))
        self.assertAlmostEqual(self.res[0]["ov_chance"], K / NE)

    def test_planted_mixing_part_separates_only_where_planted(self):
        # layer 1: the mixing part carries the direction
        self.assertGreaterEqual(self.res[1]["sep_xmix_redonew"], 0.9)
        self.assertGreaterEqual(self.res[1]["sep_s_mix_redonew"], 0.9)
        self.assertGreaterEqual(self.res[1]["sep_x_redonew"], 0.9)
        self.assertTrue(0.2 <= self.res[1]["sep_s_rest_redonew"] <= 0.8, self.res[1]["sep_s_rest_redonew"])
        # layer 2: the rest carries it, the mixing part does not
        self.assertGreaterEqual(self.res[2]["sep_s_rest_redonew"], 0.9)
        self.assertTrue(0.2 <= self.res[2]["sep_xmix_redonew"] <= 0.8, self.res[2]["sep_xmix_redonew"])
        self.assertTrue(0.2 <= self.res[2]["sep_s_mix_redonew"] <= 0.8, self.res[2]["sep_s_mix_redonew"])
        # layer 0: nothing planted
        for f in tm.FAMILIES:
            self.assertTrue(0.2 <= self.res[0]["sep_%s_redonew" % f] <= 0.8, (f, self.res[0]["sep_%s_redonew" % f]))

    def test_same_position_and_null(self):
        # SAMETOK lies between NEW and REDO where the direction is planted (label 0)
        self.assertTrue(0.2 <= self.res[1]["sep_xmix_sametok"] <= 0.8, self.res[1]["sep_xmix_sametok"])
        for l in range(N_LAYERS):
            for f in tm.FAMILIES:
                self.assertTrue(0.3 <= self.res[l]["sep_%s_null" % f] <= 0.7,
                                (l, f, self.res[l]["sep_%s_null" % f]))
        self.assertEqual(self.res[1]["sep_xmix_nitems"], 20)

    def test_have_fraction_and_row_counts(self):
        self.assertEqual(self.res[0]["have_frac"], 1.0)
        self.assertLess(self.res[1]["have_frac"], 1.0)
        self.assertEqual(self.res[0]["rows"], self.fx["tok"].shape[0])

    def test_previous_rows_lookup(self):
        tok = self.fx["tok"]
        prev = tm.previous_rows(tok, 4)
        for r in range(tok.shape[0]):
            p = int(tok[r, 4])
            if p - 4 < 0:
                self.assertEqual(prev[r], -1)
            else:
                q = prev[r]
                self.assertEqual(int(tok[q, 0]), int(tok[r, 0]))
                self.assertEqual(int(tok[q, 4]), p - 4)

    def test_nextn_block_is_not_a_layer(self):
        # the GGUF has one extra (MTP) block: block_count = n_layers + 1, nextn_predict_layers = 1.  Its router is
        # set to a huge value, so any read of it would change the numbers; the output must equal the plain GGUF's.
        W_mtp = list(self.fx["W"]) + [np.full((NE, H), 1e6, np.float32)]
        gguf_mtp = os.path.join(self.root, "router_mtp.gguf")
        write_gguf(gguf_mtp, W_mtp, nextn=1)
        Wl, Hl, NEl, Kl, attn, desc = tm.load_gguf_routers(gguf_mtp)
        self.assertEqual(len(Wl), N_LAYERS)
        self.assertEqual(attn, [False, True, False])
        self.assertIn("nextn 1", desc)
        for l in range(N_LAYERS):
            # the GGUF carries the router as f32 (write_gguf casts); the fixture's W is float64 (the / np.sqrt(H) promotes),
            # so the exact round trip is against the f32 cast of it
            np.testing.assert_array_equal(Wl[l], self.fx["W"][l].astype(np.float32))
        out = os.path.join(self.root, "out_mtp.tsv")
        with contextlib.redirect_stdout(io.StringIO()):
            tm.main(["--dir", self.d, "--gguf", gguf_mtp, "--cases", self.cases, "--out", out])
        res_mtp = read_cols(out)
        for l in range(N_LAYERS):
            for k, v in self.res[l].items():
                if isinstance(v, float) and v != v:
                    self.assertTrue(res_mtp[l][k] != res_mtp[l][k], (l, k))
                else:
                    self.assertEqual(res_mtp[l][k], v, msg="layer %d %s" % (l, k))

    def test_have_flat_vector_reads_the_same(self):
        # have stored as [n] (the older layout) must give the same output as the writer's [n, 1]
        d2 = os.path.join(self.root, "extract_flat")
        shutil.copytree(self.d, d2)
        for l in range(N_LAYERS):
            p = os.path.join(d2, "have_%02d.npy" % l)
            np.save(p, np.load(p).reshape(-1))
        out = os.path.join(self.root, "out_flat.tsv")
        with contextlib.redirect_stdout(io.StringIO()):
            tm.main(["--dir", d2, "--gguf", self.gguf, "--cases", self.cases, "--out", out])
        with open(out) as f:
            flat = f.read()
        with open(self.out) as f:
            base = f.read()
        self.assertEqual(flat, base)

    def test_layer_count_mismatch_is_refused(self):
        # a GGUF with 2 main layers for an extract of 3 layers: a clear refusal, not a silent partial run
        gguf_short = os.path.join(self.root, "router_short.gguf")
        write_gguf(gguf_short, list(self.fx["W"][:2]))
        with self.assertRaises(SystemExit) as cm:
            with contextlib.redirect_stdout(io.StringIO()):
                tm.main(["--dir", self.d, "--gguf", gguf_short, "--cases", self.cases,
                         "--out", os.path.join(self.root, "never.tsv")])
        self.assertIn("2 main layers", str(cm.exception))
        self.assertIn("the extract 3 layers", str(cm.exception))

    def test_compare_flags_the_changes_it_should(self):
        with open(self.out) as f:
            base = f.read().splitlines()
        cols = base[0].split("\t")
        ci = {c: i for i, c in enumerate(cols)}
        mod = [base[0]]
        for line in base[1:]:
            v = line.split("\t")
            if v[0] == "1":
                v[ci["sep_xmix_redonew"]] = "%.6g" % (float(v[ci["sep_xmix_redonew"]]) - 0.1)   # > 0.05: SEP
                v[ci["ov_mix_top"]] = "%.6g" % (float(v[ci["ov_mix_top"]]) + 0.03)              # > 0.02: OV
                v[ci["size_have"]] = "%.6g" % (float(v[ci["size_have"]]) * 1.10)                # > 5%: SIZE
            if v[0] == "2":
                v[ci["sep_s_rest_redonew"]] = "%.6g" % (float(v[ci["sep_s_rest_redonew"]]) + 0.01)  # within: no flag
            mod.append("\t".join(v))
        pb = os.path.join(self.root, "mod.tsv")
        with open(pb, "w") as f:
            f.write("\n".join(mod) + "\n")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            tm.main(["compare", self.out, pb])
        text = buf.getvalue()
        lines = [ln.split("\t") for ln in text.splitlines() if ln.startswith(("0\t", "1\t", "2\t"))]
        flags = {(int(v[0]), v[2]): v[6] for v in lines}
        self.assertEqual(flags[(1, "sep_xmix_redonew")], "SEP>0.05")
        self.assertEqual(flags[(1, "ov_mix_top")], "OV>0.02")
        self.assertEqual(flags[(1, "size_have")], "SIZE>5%")
        self.assertEqual(flags[(2, "sep_s_rest_redonew")], "")
        self.assertEqual(flags[(0, "size_all")], "")
        self.assertIn("flagged numbers: 3", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
