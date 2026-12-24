"""Tests for trace_reader on small synthetic traces: RTR2 (request, prefill, decode and token records) and RTR1 (decode only, read as before).
No GPU, no model.

usage: python3 test_trace_reader.py
"""
import os
import struct
import tempfile

import numpy as np

from trace_reader import H, iter_records, read_trace

K = 10


def bf16_row(seed):
    """A bf16 row (uint16) with a known value pattern: element i holds (seed * 1000 + i) as its bf16 bit pattern."""
    return ((np.arange(H, dtype=np.uint32) + seed * 1000) & 0xFFFF).astype(np.uint16)


def write_rtr2(path):
    """Request 1 (a 5-token prompt, prefill of tokens at positions 0, 4 sampled with 1 chunk), its decode window with tokens [11, 12],
    request 2 (a 3-token prompt, sampled at position 6) and its decode window; a token-less decode window of request 2 is not written."""
    with open(path, "wb") as f:
        f.write(b"RTR2")
        # request 1
        f.write(struct.pack("<IHHI", 1, 0xFFFE, 0, 5))
        for layer in range(2):                                  # two MoE layers of the prompt
            pos, tok = [0, 4], [100, 104]
            f.write(struct.pack("<IHHHBB", 1, 0xFFFD, layer, 2, K, 0))
            for j in range(2):
                f.write(struct.pack("<ii", pos[j], tok[j]))
                f.write(bf16_row(10 * layer + j).tobytes())
                f.write(np.array([(layer * 100 + j * 10 + r) for r in range(K)], np.int16).tobytes())
        # decode window of request 1: token record, then layer 0 and 1 records with 2 rows each
        f.write(struct.pack("<IHBB", 0, 0xFFFF, 2, 0))
        f.write(np.array([11, 12], np.int32).tobytes())
        for layer in range(2):
            f.write(struct.pack("<IHBB", 1, layer, 2, K))
            for t in range(2):
                f.write(bf16_row(50 + layer * 2 + t).tobytes())
                f.write(np.array([(t * 7 + r) for r in range(K)], np.int16).tobytes())
        # request 2 (3 prompt tokens, one sampled at absolute position 6), prefill for one layer, then a decode window of one row
        f.write(struct.pack("<IHHI", 2, 0xFFFE, 0, 3))
        f.write(struct.pack("<IHHHBB", 2, 0xFFFD, 1, 1, K, 0))
        f.write(struct.pack("<ii", 6, 777))
        f.write(bf16_row(77).tobytes())
        f.write(np.arange(K, dtype=np.int16).tobytes())
        f.write(struct.pack("<IHBB", 0, 0xFFFF, 1, 0))
        f.write(np.array([55], np.int32).tobytes())
        f.write(struct.pack("<IHBB", 2, 0, 1, K))
        f.write(bf16_row(90).tobytes())
        f.write(np.array([9] * K, np.int16).tobytes())


def write_rtr1(path):
    with open(path, "wb") as f:
        f.write(b"RTR1")
        f.write(struct.pack("<IHBB", 1, 0, 1, K))
        f.write(bf16_row(3).tobytes())
        f.write(np.array([5] * K, np.int16).tobytes())


def test_iter_rtr2_kinds_and_requests():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.bin")
        write_rtr2(p)
        recs = list(iter_records(p, hidden=H))
        kinds = [r["kind"] for r in recs]
        assert kinds == ["request", "prefill", "prefill", "tokens", "decode", "decode",
                         "request", "prefill", "tokens", "decode"], kinds
        assert [r["request"] for r in recs] == [1, 1, 1, 1, 1, 1, 2, 2, 2, 2], [r["request"] for r in recs]
        assert recs[0]["n_prompt"] == 5 and recs[6]["n_prompt"] == 3


def test_iter_prefill_contents():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.bin")
        write_rtr2(p)
        pf = [r for r in iter_records(p, hidden=H) if r["kind"] == "prefill"]
        a, b, c = pf
        assert (a["layer"], b["layer"], c["layer"]) == (0, 1, 1) and a["n_tok"] == 2 and a["k"] == K
        assert a["pos"].tolist() == [0, 4] and a["tok"].tolist() == [100, 104]
        assert (a["x"][1] == bf16_row(1)).all() and (a["x"][0] == bf16_row(0)).all()
        assert (b["x"][0] == bf16_row(10)).all() and (b["x"][1] == bf16_row(11)).all()
        assert a["ids"][1].tolist() == list(range(10, 20))
        assert b["ids"][0].tolist() == list(range(100, 110))
        assert c["request"] == 2 and c["pos"].tolist() == [6] and c["tok"].tolist() == [777]
        assert (c["x"][0] == bf16_row(77)).all() and c["ids"][0].tolist() == list(range(K))
        no_x = [r for r in iter_records(p, want_x=False, hidden=H) if r["kind"] == "prefill"]
        assert all(r["x"] is None for r in no_x) and no_x[0]["pos"].tolist() == [0, 4]


def test_iter_decode_and_tokens_after_request():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.bin")
        write_rtr2(p)
        dec = [r for r in iter_records(p, hidden=H) if r["kind"] == "decode"]
        assert len(dec) == 3 and [r["request"] for r in dec] == [1, 1, 2]
        assert dec[0]["layer"] == 0 and dec[0]["n_tok"] == 2 and (dec[0]["x"][1] == bf16_row(51)).all()
        assert dec[2]["step"] == 2 and dec[2]["ids"][0].tolist() == [9] * K
        toks = [r for r in iter_records(p, hidden=H) if r["kind"] == "tokens"]
        assert toks[0]["tok"].tolist() == [11, 12] and toks[1]["tok"].tolist() == [55]


def test_read_trace_skips_rtr2_only_records():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.bin")
        write_rtr2(p)
        r = read_trace(p, want_x=False, hidden=H)
        # 3 decode records (request 1: layers 0 and 1 of 2 rows; request 2: layer 0 of 1 row), prefill and request records skipped
        assert r["records"] == 3 and r["step"].tolist() == [1, 1, 1, 1, 2]
        assert r["layer"].tolist() == [0, 0, 1, 1, 0]
        # both token records pair with their layer-0 records (2 rows and 1 row)
        assert r["tok_paired"] == 2 and r["tok_mismatch"] == 0
        assert r["tok"].tolist() == [11, 12, 11, 12, 55]
        full = read_trace(p, hidden=H)
        assert full["x"].shape == (5, H) and (full["tok"] == r["tok"]).all()
        assert (full["x"][0] == bf16_row(50)).all() and (full["x"][1] == bf16_row(51)).all()


def test_rtr1_still_reads():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.bin")
        write_rtr1(p)
        recs = list(iter_records(p, hidden=H))
        assert [r["kind"] for r in recs] == ["decode"] and recs[0]["request"] == 0
        r = read_trace(p, hidden=H)
        assert r["records"] == 1 and r["layer"].tolist() == [0] and (r["x"][0] == bf16_row(3)).all()
        assert r["ids"][0].tolist() == [5] * K


def test_truncated_prefill_record_is_dropped():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.bin")
        write_rtr2(p)
        size = os.path.getsize(p)
        with open(p, "r+b") as f:
            f.truncate(size - 100)                  # cut the last decode record: it is dropped, the records before it are read
        kinds = [r["kind"] for r in iter_records(p, hidden=H)]     # a cut file has no width that chains: the width is given
        assert kinds == ["request", "prefill", "prefill", "tokens", "decode", "decode",
                         "request", "prefill", "tokens"], kinds


def test_bad_magic_is_refused():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.bin")
        with open(p, "wb") as f:
            f.write(b"XXXX" + b"\0" * 16)
        try:
            list(iter_records(p, hidden=H))
        except ValueError:
            return
        raise AssertionError("bad magic was accepted")


def write_rtr2_mixpart(path, truncate_last=False):
    """Request 1: prefill of layer 0 (2 tokens, with a MIXPART record after it), prefill of layer 1 (no MIXPART), a MIXPART record for
    layer 5 that follows no prefill record (an orphan: skipped by size), then a decode window of 1 row.  With truncate_last the file ends
    inside the layer 0 MIXPART record (as a file still being written does)."""
    with open(path, "wb") as f:
        f.write(b"RTR2")
        f.write(struct.pack("<IHHI", 1, 0xFFFE, 0, 2))
        f.write(struct.pack("<IHHHBB", 1, 0xFFFD, 0, 2, K, 0))
        for j, (pos, tok) in enumerate(((0, 100), (1, 101))):
            f.write(struct.pack("<ii", pos, tok))
            f.write(bf16_row(10 + j).tobytes())
            f.write(np.arange(K, dtype=np.int16).tobytes())
        f.write(struct.pack("<IHHHBB", 1, 0xFFFC, 0, 2, 0, 0))
        for j, (pos, tok) in enumerate(((0, 100), (1, 101))):
            f.write(struct.pack("<ii", pos, tok))
            f.write(bf16_row(200 + j).tobytes())
        f.write(struct.pack("<IHHHBB", 1, 0xFFFD, 1, 2, K, 0))
        for j, (pos, tok) in enumerate(((0, 100), (1, 101))):
            f.write(struct.pack("<ii", pos, tok))
            f.write(bf16_row(20 + j).tobytes())
            f.write(np.arange(K, dtype=np.int16).tobytes())
        f.write(struct.pack("<IHHHBB", 1, 0xFFFC, 5, 1, 0, 0))          # orphan: no prefill record of layer 5 before it
        f.write(struct.pack("<ii", 0, 9))
        f.write(bf16_row(999).tobytes())
        f.write(struct.pack("<IHBB", 0, 0xFFFF, 1, 0))
        f.write(np.array([55], np.int32).tobytes())
        f.write(struct.pack("<IHBB", 1, 0, 1, K))
        f.write(bf16_row(90).tobytes())
        f.write(np.array([9] * K, np.int16).tobytes())
    if truncate_last:   # cut 5 bytes into layer 0's MIXPART record's first row
        cut = 4 + 12 + 12 + 2 * (8 + 2 * H + 2 * K) + 12 + 5
        with open(path, "r+b") as f:
            f.truncate(cut)


def test_mixpart_attaches_xmix_to_its_prefill_record():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.bin")
        write_rtr2_mixpart(p)
        kinds = [r["kind"] for r in iter_records(p, hidden=H)]
        assert kinds == ["request", "prefill", "prefill", "tokens", "decode"], kinds
        pf = [r for r in iter_records(p, hidden=H) if r["kind"] == "prefill"]
        assert "xmix" in pf[0] and "xmix" not in pf[1]
        assert pf[0]["xmix"].shape == (2, H) and pf[0]["xmix"].dtype == np.uint16
        assert (pf[0]["xmix"][0] == bf16_row(200)).all() and (pf[0]["xmix"][1] == bf16_row(201)).all()
        assert (pf[0]["x"][0] == bf16_row(10)).all()                     # the router input itself is unchanged
        assert pf[0]["pos"].tolist() == [0, 1] and pf[0]["tok"].tolist() == [100, 101]
        no_x = [r for r in iter_records(p, want_x=False, hidden=H) if r["kind"] == "prefill"]
        assert all("xmix" not in r for r in no_x) and no_x[0]["n_tok"] == 2
        r = read_trace(p, want_x=False, hidden=H)
        assert r["records"] == 1 and r["tok"].tolist() == [55]          # the MIXPART records are not decode rows


def test_mixpart_truncated_is_dropped_and_old_file_has_no_xmix():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.bin")
        write_rtr2_mixpart(p, truncate_last=True)
        recs = list(iter_records(p, hidden=H))
        assert [r["kind"] for r in recs] == ["request", "prefill"], [r["kind"] for r in recs]
        assert "xmix" not in recs[1] and recs[1]["layer"] == 0          # the prefill record before a cut MIXPART is read, without xmix
        q = os.path.join(d, "old.bin")
        write_rtr2(q)
        assert all("xmix" not in r for r in iter_records(q, hidden=H) if r["kind"] == "prefill")


NE, GK, GN, GHC = 4, 2, 3, 2          # the GRAD records' own sizes in this test (n_expert, k, n_embd, hc): read from their headers


def grad_header(f, req, marker, layer, n, k, ne, nd, hc):
    f.write(struct.pack("<IHHHBB", req, marker, layer, n, k, 0))
    f.write(struct.pack("<HHHH", ne, nd, hc, 0))


def write_gradl(f, req, layer, pos, tok, base):
    n = len(pos)
    grad_header(f, req, 0xFFFB, layer, n, GK, NE, GN, GHC)
    for p, t in zip(pos, tok):
        f.write(struct.pack("<ii", p, t))
    f.write((np.arange(n * NE, dtype=np.float32) * 0.5 + base).astype("<f4").tobytes())        # logits
    f.write((np.arange(n * GK, dtype=np.int32) + base).astype("<i4").tobytes())                 # ids
    f.write((np.arange(n * GK, dtype=np.float32) * 0.25 + base).astype("<f4").tobytes())        # w
    f.write((np.arange(n * GK * GN, dtype=np.float32) + base).astype("<f4").tobytes())          # y
    f.write((np.arange(n * GN, dtype=np.float32) * 2.0 + base).astype("<f4").tobytes())         # sh
    f.write((np.arange(n, dtype=np.float32) - 1.5 + base).astype("<f4").tobytes())              # sg
    f.write((np.arange(n * GHC, dtype=np.float32) + 0.125 + base).astype("<f4").tobytes())      # inj


def write_gradf(f, req, layer, pos, tok, base):
    n = len(pos)
    grad_header(f, req, 0xFFFA, layer, n, 0, 0, GN, GHC)
    for p, t in zip(pos, tok):
        f.write(struct.pack("<ii", p, t))
    f.write((np.arange(n * GHC * GN, dtype=np.float32) + base).astype("<f4").tobytes())         # R


def write_rtr2_grad(path):
    """Request 1: a 2-token prompt, prefill of layer 0 and of layer 1 (the last layer), then layer 1's MIXPART, GRADL and GRADF records.
    Request 2: a 1-token prompt whose GRADL and GRADF records follow no prefill record (they stand alone)."""
    with open(path, "wb") as f:
        f.write(b"RTR2")
        f.write(struct.pack("<IHHI", 1, 0xFFFE, 0, 2))
        for layer in (0, 1):
            f.write(struct.pack("<IHHHBB", 1, 0xFFFD, layer, 2, K, 0))
            for j, (pos, tok) in enumerate(((0, 100), (1, 101))):
                f.write(struct.pack("<ii", pos, tok))
                f.write(bf16_row(10 * layer + j).tobytes())
                f.write(np.arange(K, dtype=np.int16).tobytes())
            if layer == 1:
                f.write(struct.pack("<IHHHBB", 1, 0xFFFC, 1, 2, 0, 0))
                for j, (pos, tok) in enumerate(((0, 100), (1, 101))):
                    f.write(struct.pack("<ii", pos, tok))
                    f.write(bf16_row(300 + j).tobytes())
                write_gradl(f, 1, 1, [0, 1], [100, 101], 1000.0)
                write_gradf(f, 1, 1, [0, 1], [100, 101], 5000.0)
        f.write(struct.pack("<IHHI", 2, 0xFFFE, 0, 1))
        write_gradl(f, 2, 1, [6], [777], 2000.0)
        write_gradf(f, 2, 1, [6], [777], 7000.0)


def test_grad_kinds_and_attach():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.bin")
        write_rtr2_grad(p)
        kinds = [r["kind"] for r in iter_records(p, hidden=H)]
        assert kinds == ["request", "prefill", "prefill", "gradf", "request", "gradl", "gradf"], kinds
        pf = [r for r in iter_records(p, hidden=H) if r["kind"] == "prefill"]
        assert "grad" not in pf[0] and "grad" in pf[1] and "xmix" in pf[1]      # gradl attached after the mixpart record
        g = pf[1]["grad"]
        assert g["n_tok"] == 2 and g["k"] == GK and g["n_expert"] == NE and g["n_embd"] == GN and g["hc"] == GHC
        assert g["pos"].tolist() == [0, 1] and g["tok"].tolist() == [100, 101]
        assert g["logits"].shape == (2, NE) and g["logits"].dtype == np.float32
        assert np.array_equal(g["logits"], (np.arange(2 * NE, dtype=np.float32) * 0.5 + 1000.0).reshape(2, NE))
        assert g["ids"].dtype == np.int32 and np.array_equal(g["ids"], (np.arange(2 * GK) + 1000.0).astype(np.int32).reshape(2, GK))
        assert np.array_equal(g["w"], (np.arange(2 * GK, dtype=np.float32) * 0.25 + 1000.0).reshape(2, GK))
        assert g["y"].shape == (2, GK, GN) and np.array_equal(g["y"].reshape(-1), np.arange(2 * GK * GN, dtype=np.float32) + 1000.0)
        assert np.array_equal(g["sh"], (np.arange(2 * GN, dtype=np.float32) * 2.0 + 1000.0).reshape(2, GN))
        assert np.array_equal(g["sg"], np.array([-1.5, -0.5], np.float32) + 1000.0)
        assert g["inj"].shape == (2, GHC) and np.array_equal(g["inj"].reshape(-1), np.arange(2 * GHC, dtype=np.float32) + 1000.125)
        gf = [r for r in iter_records(p, hidden=H) if r["kind"] == "gradf"]
        assert [r["request"] for r in gf] == [1, 2] and gf[0]["layer"] == 1 and gf[0]["n_tok"] == 2
        assert gf[0]["pos"].tolist() == [0, 1] and gf[0]["tok"].tolist() == [100, 101]
        assert gf[0]["R"].shape == (2, GHC, GN) and np.array_equal(gf[0]["R"].reshape(-1), np.arange(2 * GHC * GN, dtype=np.float32) + 5000.0)


def test_grad_standalone_records():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.bin")
        write_rtr2_grad(p)
        gl = [r for r in iter_records(p, hidden=H) if r["kind"] == "gradl"]
        assert len(gl) == 1 and gl[0]["request"] == 2 and gl[0]["layer"] == 1 and gl[0]["n_tok"] == 1
        assert gl[0]["pos"].tolist() == [6] and gl[0]["tok"].tolist() == [777]
        assert np.array_equal(gl[0]["ids"], (np.arange(GK) + 2000).astype(np.int32).reshape(1, GK))
        assert np.array_equal(gl[0]["sg"], np.array([2000 - 1.5], np.float32))
        gf = [r for r in iter_records(p, hidden=H) if r["kind"] == "gradf" and r["request"] == 2][0]
        assert gf["R"].shape == (1, GHC, GN) and np.array_equal(gf["R"].reshape(-1), np.arange(GHC * GN, dtype=np.float32) + 7000.0)
        r = read_trace(p, want_x=False, hidden=H)
        assert r["records"] == 0                        # the GRAD records are not decode rows


def test_grad_want_x_false_skips_and_cut_is_dropped():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.bin")
        write_rtr2_grad(p)
        kinds = [r["kind"] for r in iter_records(p, want_x=False, hidden=H)]
        assert kinds == ["request", "prefill", "prefill", "request"], kinds
        size = os.path.getsize(p)
        with open(p, "r+b") as f:
            f.truncate(size - 4)                          # cut inside the last gradf
        kinds = [r["kind"] for r in iter_records(p, hidden=H)]
        assert kinds == ["request", "prefill", "prefill", "gradf", "request", "gradl"], kinds
        q = os.path.join(d, "old.bin")
        write_rtr2(q)
        assert all("grad" not in r for r in iter_records(q, hidden=H))


M_WIN = 3


def attnw_row(j):
    """The float32 window row of token j: element m holds j * 10 + m + 0.25 (so each value can be told apart)."""
    return (np.arange(M_WIN, dtype=np.float32) + j * 10 + 0.25).astype("<f4")


def write_rtr2_attnw(path, cut_at_attnw=False):
    """Request 1, 2 prompt tokens at positions 0, 1. Layer 0: prefill, then its MIXPART record, then its ATTNW record (M = 3, the same rows).
    Layer 1: prefill only (no attention record). Layer 5: an ATTNW record with no prefill record before it (an orphan: skipped by size).
    Then a decode window of one row. With cut_at_attnw the file ends 4 bytes into layer 0's ATTNW record."""
    with open(path, "wb") as f:
        f.write(b"RTR2")
        f.write(struct.pack("<IHHI", 1, 0xFFFE, 0, 2))
        f.write(struct.pack("<IHHHBB", 1, 0xFFFD, 0, 2, K, 0))
        for j, (pos, tok) in enumerate(((0, 100), (1, 101))):
            f.write(struct.pack("<ii", pos, tok))
            f.write(bf16_row(10 + j).tobytes())
            f.write(np.arange(K, dtype=np.int16).tobytes())
        f.write(struct.pack("<IHHHBB", 1, 0xFFFC, 0, 2, 0, 0))
        for j, (pos, tok) in enumerate(((0, 100), (1, 101))):
            f.write(struct.pack("<ii", pos, tok))
            f.write(bf16_row(200 + j).tobytes())
        cut = f.tell() + 12 + 4 if cut_at_attnw else None
        f.write(struct.pack("<IHHHH", 1, 0xFFF9, 0, 2, M_WIN))
        for j, (pos, tok) in enumerate(((0, 100), (1, 101))):
            f.write(struct.pack("<ii", pos, tok))
            f.write(attnw_row(j).tobytes())
        f.write(struct.pack("<IHHHBB", 1, 0xFFFD, 1, 2, K, 0))           # layer 1: no attention record
        for j, (pos, tok) in enumerate(((0, 100), (1, 101))):
            f.write(struct.pack("<ii", pos, tok))
            f.write(bf16_row(20 + j).tobytes())
            f.write(np.arange(K, dtype=np.int16).tobytes())
        f.write(struct.pack("<IHHHH", 1, 0xFFF9, 5, 1, M_WIN))          # orphan: no prefill record of layer 5 before it
        f.write(struct.pack("<ii", 0, 9))
        f.write(attnw_row(99).tobytes())
        f.write(struct.pack("<IHBB", 0, 0xFFFF, 1, 0))
        f.write(np.array([55], np.int32).tobytes())
        f.write(struct.pack("<IHBB", 1, 0, 1, K))
        f.write(bf16_row(90).tobytes())
        f.write(np.array([9] * K, np.int16).tobytes())
    if cut is not None:
        with open(path, "r+b") as f:
            f.truncate(cut)


def test_attnw_attaches_to_its_prefill_record():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.bin")
        write_rtr2_attnw(p)
        kinds = [r["kind"] for r in iter_records(p, hidden=H)]
        assert kinds == ["request", "prefill", "prefill", "tokens", "decode"], kinds
        pf = [r for r in iter_records(p, hidden=H) if r["kind"] == "prefill"]
        assert "attnw" in pf[0] and "attnw" not in pf[1]
        assert pf[0]["attnw"].shape == (2, M_WIN) and pf[0]["attnw"].dtype == np.float32
        assert np.array_equal(pf[0]["attnw"][0], attnw_row(0)) and np.array_equal(pf[0]["attnw"][1], attnw_row(1))
        assert "xmix" in pf[0]                                           # the MIXPART record before it is still attached
        assert (pf[0]["x"][0] == bf16_row(10)).all() and (pf[0]["xmix"][0] == bf16_row(200)).all()
        assert pf[0]["pos"].tolist() == [0, 1] and pf[0]["tok"].tolist() == [100, 101]
        no_x = [r for r in iter_records(p, want_x=False, hidden=H) if r["kind"] == "prefill"]
        assert all("attnw" not in r for r in no_x) and no_x[0]["n_tok"] == 2
        r = read_trace(p, want_x=False, hidden=H)
        assert r["records"] == 1 and r["tok"].tolist() == [55]          # the ATTNW records are not decode rows


def test_attnw_truncated_is_dropped_and_old_file_has_no_attnw():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.bin")
        write_rtr2_attnw(p, cut_at_attnw=True)
        recs = list(iter_records(p, hidden=H))
        assert [r["kind"] for r in recs] == ["request", "prefill"], [r["kind"] for r in recs]   # everything from the cut on is dropped
        assert "attnw" not in recs[1] and recs[1]["layer"] == 0          # the cut ATTNW record is not read; its prefill record is
        q = os.path.join(d, "old.bin")
        write_rtr2(q)
        assert all("attnw" not in r for r in iter_records(q, hidden=H) if r["kind"] == "prefill")
def write_rtr2_width(path, hidden, k):
    """A trace of another model (the 35B's width and k): a request of 2 prompt tokens, one prefill row, the token record of a window of 2
    tokens and that window's decode records (layer 0 carries the pairing)."""
    def row(seed):
        return ((np.arange(hidden, dtype=np.uint32) + seed * 1000) & 0xFFFF).astype(np.uint16)
    with open(path, "wb") as f:
        f.write(b"RTR2")
        f.write(struct.pack("<IHHI", 1, 0xFFFE, 0, 2))
        f.write(struct.pack("<IHHHBB", 1, 0xFFFD, 3, 1, k, 0))
        f.write(struct.pack("<ii", 1, 42) + row(4).tobytes() + np.arange(k, dtype=np.int16).tobytes())
        f.write(struct.pack("<IHBB", 0, 0xFFFF, 2, 0) + np.array([7, 8], np.int32).tobytes())
        f.write(struct.pack("<IHBB", 1, 0, 2, k))
        for t in range(2):
            f.write(row(10 + t).tobytes() + np.array([t * 3 + r for r in range(k)], np.int16).tobytes())


def test_a_second_width_reads_with_its_width():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.bin")
        W, K = 2048, 8
        write_rtr2_width(p, W, K)
        kinds = [r["kind"] for r in iter_records(p, hidden=W)]
        assert kinds == ["request", "prefill", "tokens", "decode"], kinds
        pf = [r for r in iter_records(p, hidden=W) if r["kind"] == "prefill"][0]
        assert pf["x"].shape == (1, W) and pf["ids"].shape == (1, K) and pf["tok"].tolist() == [42], (pf["x"].shape, pf["ids"].shape)
        dec = [r for r in iter_records(p, hidden=W) if r["kind"] == "decode"][0]
        assert dec["x"].shape == (2, W) and dec["ids"].shape == (2, K) and (dec["x"][1] == ((np.arange(W) + 11000) & 0xFFFF)).all()
        r = read_trace(p, hidden=W)
        assert r["x"].shape == (2, W) and r["ids"].shape == (2, K) and r["tok"].tolist() == [7, 8] and r["tok_paired"] == 1
        # the same file read at Qwen3.8's width parses the prefill row at 2560: the width is not in the file, the caller gives it
        pfd = [x for x in iter_records(p, hidden=H) if x["kind"] == "prefill"]
        assert pfd and pfd[0]["x"].shape == (1, H), [x["kind"] for x in iter_records(p, hidden=H)]


def test_a_reader_call_without_the_width_is_refused():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.bin")
        write_rtr2(p)
        for call in (lambda: iter_records(p), lambda: list(iter_records(p, hidden=None)), lambda: read_trace(p, want_x=False)):
            try:
                call()
            except ValueError as e:
                assert "pass hidden=" in str(e), str(e)
                continue
            raise AssertionError("a call without the width was accepted")
        assert len(list(iter_records(p, hidden=H))) == 10              # with the width the same file reads


def test_a_width_other_than_the_files_is_not_guessed_from_the_records():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.bin")
        write_rtr1_many(p, 2048)
        assert len(list(iter_records(p, hidden=2048))) == 200          # the width given: every record reads
        assert read_trace(p, want_x=False, hidden=2048)["records"] == 200
        try:
            read_trace(p)                                               # no width: refused, not inferred as 2048
        except ValueError as e:
            assert "pass hidden=" in str(e)
            return
        raise AssertionError("a trace was read without its width")


def write_rtr1_many(path, width, records=200):
    rng = np.random.default_rng(1)
    with open(path, "wb") as f:
        f.write(b"RTR1")
        for s in range(records):
            f.write(struct.pack("<IHBB", 1 + s // 48, s % 48, 2, K))
            f.write(rng.integers(0, 65535, size=(2, width), dtype=np.uint16).tobytes())
            f.write(rng.integers(0, 512, size=(2, K)).astype(np.int16).tobytes())


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
