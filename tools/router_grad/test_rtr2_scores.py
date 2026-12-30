#!/usr/bin/env python3
"""Synthetic tests of tools/router_grad/rtr2_scores.py (numpy only; no engine, no GPU, no trace).

The byte stream is built here with the layout of docs/DESIGN-router.md 12.11: header "RSC1" + u32 N, then records u32 step | u16 layer |
u8 n_tok | u8 N, and per token u16[N] ids (rank order) and f32[N] logits.  Each stream is written to a temporary directory and read back.

Run:  systemd-run --scope -q -p MemoryMax=2G -p MemorySwapMax=0 nice -n 15 /home/Projects/hotrod/Strata/.venv/bin/python -I tools/router_grad/test_rtr2_scores.py
"""
import os
import struct
import sys
import tempfile
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rtr2_scores as rs  # noqa: E402

RESULTS = []


def check(label, ok):
    RESULTS.append((label, bool(ok)))
    if not ok:
        print("  FAILED: " + label)


def header(n):
    return b"RSC1" + struct.pack("<I", n)


def record(step, layer, n_tok, n, ids, logits):
    """One record: ids [n_tok, n] uint16, logits [n_tok, n] float32, interleaved per token as the engine writes them."""
    out = struct.pack("<IHBB", step, layer, n_tok, n)
    for j in range(n_tok):
        out += np.asarray(ids[j], "<u2").tobytes() + np.asarray(logits[j], "<f4").tobytes()
    return out


def rank_logits(n, base, j, layer):
    """Logits in rank order (rank 1 first, strictly descending): the test's known values."""
    return np.array([base - 0.5 * r + 0.01 * j + 0.1 * layer for r in range(n)], np.float32)


def write(path, data):
    with open(path, "wb") as f:
        f.write(data)


TMP = None   # a temporary directory, made by main() and removed when the tests end


def run_stream(data, label_path):
    """Writes data to a file in the test's temporary directory and returns its path."""
    p = os.path.join(TMP.name, label_path)
    write(p, data)
    return p


def test_round_trip_rank_order():
    n = 12
    ids_a = np.array([[(7 * r + 3 * j + 11) % 512 for r in range(n)] for j in range(2)], np.uint16)
    lg_a = np.stack([rank_logits(n, 9.0, j, 0) for j in range(2)])
    ids_b = np.array([[(5 * r + 1) % 512 for r in range(n)]], np.uint16)
    lg_b = np.stack([rank_logits(n, 8.0, 0, 2)])
    ids_c = np.array([[(13 * r + 2) % 512 for r in range(n)]], np.uint16)
    lg_c = np.stack([rank_logits(n, 7.5, 0, 1)])
    data = header(n) + record(1, 0, 2, n, ids_a, lg_a) + record(1, 2, 1, n, ids_b, lg_b) + record(2, 1, 1, n, ids_c, lg_c)
    s = rs.read_scores(run_stream(data, "a.scores"))
    check("N read from the header", s.n_top == n)
    check("rows: (step 1, tok 0), (step 1, tok 1), (step 2, tok 0)", s.ids.shape[0] == 3 and s.steps.tolist() == [1, 1, 2] and s.tok.tolist() == [0, 1, 0])
    check("layers = max layer + 1 = 3", s.ids.shape == (3, 3, n) and s.logits.shape == (3, 3, n))
    check("ids of layer 0, rows 0 and 1 are the records' ids in rank order", np.array_equal(s.ids[0, 0], ids_a[0]) and np.array_equal(s.ids[1, 0], ids_a[1]))
    check("logits of layer 0, rows 0 and 1 are the records' logits", np.array_equal(s.logits[0, 0], lg_a[0]) and np.array_equal(s.logits[1, 0], lg_a[1]))
    check("layer 2 of row 0 (step 1) holds the step-1 record of layer 2", np.array_equal(s.ids[0, 2], ids_b[0]) and np.array_equal(s.logits[0, 2], lg_b[0]))
    check("layer 1 of row 2 (step 2) holds the step-2 record of layer 1", np.array_equal(s.ids[2, 1], ids_c[0]) and np.array_equal(s.logits[2, 1], lg_c[0]))
    check("missing (row, layer) pairs read as -1 and NaN", bool(np.all(s.ids[2, 0] == -1)) and bool(np.all(np.isnan(s.logits[2, 0]))))
    check("rank order: logits strictly descending along N where present", bool(np.all(np.diff(s.logits[0, 0]) < 0)) and bool(np.all(np.diff(s.logits[2, 1]) < 0)))
    check("ids are uint16-range and unique within a row", bool(np.all(s.ids[0, 0] >= 0)) and len(set(s.ids[0, 0].tolist())) == n)
    recs = list(rs.iter_score_records(run_stream(data, "b.scores")))
    check("iter_score_records yields 3 records with their steps and layers", len(recs) == 3 and [(r.step, r.layer, r.n_tok) for r in recs] == [(1, 0, 2), (1, 2, 1), (2, 1, 1)])


def test_top_n_bounds_and_sizes():
    for n in (9, 12, 16):
        ids = np.arange(n, dtype=np.uint16)[None, :]
        lg = rank_logits(n, 1.0, 0, 0)[None, :]
        s = rs.read_scores(run_stream(header(n) + record(5, 0, 1, n, ids, lg), "n%d.scores" % n))
        check("N=%d: round trip" % n, s.n_top == n and np.array_equal(s.ids[0, 0], ids[0]))
    size = len(record(1, 0, 3, 12, np.zeros((3, 12), np.uint16), np.zeros((3, 12), np.float32)))
    check("record size is 8 + n_tok * 6 * N bytes (3 tokens, N 12: 224)", size == 8 + 3 * 6 * 12 and size == 224)


def test_no_records_reads_as_empty():
    s = rs.read_scores(run_stream(header(12), "empty_header.scores"))
    check("a header alone reads as zero rows (N kept)", s.ids.shape == (0, 0, 12) and s.logits.shape == (0, 0, 12) and s.steps.size == 0)
    check("a header alone yields no records", list(rs.iter_score_records(run_stream(header(12), "h.scores"))) == [])
    s0 = rs.read_scores(run_stream(b"", "zero.scores"))
    check("a zero-byte file reads as zero rows", s0.ids.shape[0] == 0 and s0.n_top == 0)


def test_truncated_tail_is_dropped():
    n = 10
    ids = np.zeros((2, n), np.uint16)
    lg = np.zeros((2, n), np.float32)
    full = header(n) + record(1, 0, 1, n, ids[:1], lg[:1])
    cut = full + record(1, 1, 2, n, ids, lg)[:-7]   # the second record is cut short (a still-growing file)
    recs = list(rs.iter_score_records(run_stream(cut, "cut.scores")))
    check("a record cut by the end of the file is not read", len(recs) == 1 and recs[0].layer == 0)


def test_bad_inputs_raise():
    raised = False
    try:
        rs.read_scores(run_stream(b"RTR2" + struct.pack("<I", 12), "magic.scores"))
    except ValueError:
        raised = True
    check("a file without the RSC1 magic raises", raised)
    raised = False
    try:
        rs.read_scores(run_stream(header(8), "nrange.scores"))
    except ValueError:
        raised = True
    check("a header N outside 9..16 raises", raised)
    raised = False
    try:
        bad = header(12) + record(1, 0, 1, 11, np.zeros((1, 11), np.uint16), np.zeros((1, 11), np.float32))
        rs.read_scores(run_stream(bad, "mismatch.scores"))
    except ValueError:
        raised = True
    check("a record whose N differs from the header raises", raised)


def main():
    global TMP
    TMP = tempfile.TemporaryDirectory(prefix="rtr2scores_")
    tests = [test_round_trip_rank_order, test_top_n_bounds_and_sizes, test_no_records_reads_as_empty, test_truncated_tail_is_dropped,
             test_bad_inputs_raise]
    failures = 0
    try:
        for t in tests:
            print(t.__name__ + ":")
            try:
                t()
            except Exception:
                failures += 1
                traceback.print_exc()
                RESULTS.append((t.__name__, False))
    finally:
        TMP.cleanup()
    n_ok = sum(1 for _, ok in RESULTS if ok)
    print("rtr2_scores tests: %d passed, %d failed (%d checks)" % (n_ok, len(RESULTS) - n_ok, len(RESULTS)))
    return 0 if n_ok == len(RESULTS) and failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
