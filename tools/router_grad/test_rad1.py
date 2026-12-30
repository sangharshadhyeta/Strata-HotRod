#!/usr/bin/env python3
"""Synthetic tests of tools/router_grad/rad1.py (numpy only; no engine, no GPU, no trace).

The byte stream is built here with the layout of docs/DESIGN-router.md section 16.7: header "RAD1" + u32 M, then records
u32 step | u16 layer | u8 n_tok | u8 0, and per token i32 pos and f32[M].  Each stream is written to a temporary directory and read back.

Run:  systemd-run --scope -q -p MemoryMax=2G -p MemorySwapMax=0 nice -n 15 /home/Projects/hotrod/Strata/.venv/bin/python -I tools/router_grad/test_rad1.py
"""
import os
import struct
import sys
import tempfile
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rad1  # noqa: E402

RESULTS = []


def check(label, ok):
    RESULTS.append((label, bool(ok)))
    if not ok:
        print("  FAILED: " + label)


def header(m):
    return b"RAD1" + struct.pack("<I", m)


def record(step, layer, pos, w):
    """One record: pos [n_tok] int32, w [n_tok, M] float32."""
    n_tok, m = w.shape
    out = struct.pack("<IHBB", step, layer, n_tok, 0)
    for j in range(n_tok):
        out += struct.pack("<i", int(pos[j])) + np.asarray(w[j], "<f4").tobytes()
    return out


def known_w(step, layer, n_tok, m):
    """Distinct known values per entry (j, k); the round-trip test compares the stored float32 bytes, not the decimal values."""
    return np.array([[step + 0.01 * layer + 0.001 * j + 0.0001 * k for k in range(m)] for j in range(n_tok)], np.float32)


TMP = None


def run_stream(data, name):
    p = os.path.join(TMP.name, name)
    with open(p, "wb") as f:
        f.write(data)
    return p


def test_round_trip():
    m = 16
    recs = []
    data = header(m)
    for step in range(3):
        for layer in (3, 7):
            n_tok = 2 if layer == 3 else 1
            pos = np.array([100 + step + j for j in range(n_tok)], np.int32)
            w = known_w(step, layer, n_tok, m)
            recs.append((step, layer, pos, w))
            data += record(step, layer, pos, w)
    a = rad1.read_attnw(run_stream(data, "round.attnwd"))
    check("round trip: M from the header", a.M == m)
    check("round trip: one row per token (3 steps x (2 + 1) tokens = 9)", a.w.shape == (9, m) and len(a.steps) == 9)
    expect_steps = np.array([r[0] for r in recs for _ in range(r[2].shape[0])], np.int64)
    expect_layers = np.array([r[1] for r in recs for _ in range(r[2].shape[0])], np.int32)
    expect_pos = np.concatenate([r[2] for r in recs]).astype(np.int32)
    expect_w = np.concatenate([r[3] for r in recs])
    check("round trip: steps, layers and positions in file order", np.array_equal(a.steps, expect_steps) and
          np.array_equal(a.layers, expect_layers) and np.array_equal(a.pos, expect_pos))
    check("round trip: weights bit-exact", np.array_equal(a.w, expect_w))


def test_empty_and_header_only():
    empty = run_stream(b"", "empty.attnwd")
    check("an empty file reads as no records", len(list(rad1.iter_attnw_records(empty))) == 0)
    a = rad1.read_attnw(empty)
    check("an empty file: M 0 and no rows", a.M == 0 and a.w.shape == (0, 0) and len(a.steps) == 0)
    only = run_stream(header(8), "header_only.attnwd")
    check("a header alone reads as no records (M 8)", len(list(rad1.iter_attnw_records(only))) == 0 and rad1.read_attnw(only).M == 8)


def test_wrong_magic_and_bad_m_raise():
    raised = False
    try:
        list(rad1.iter_attnw_records(run_stream(b"RSC1" + struct.pack("<I", 16), "magic.attnwd")))
    except ValueError:
        raised = True
    check("a wrong magic raises", raised)
    raised = False
    try:
        list(rad1.iter_attnw_records(run_stream(b"RAD1" + struct.pack("<I", 65), "m_big.attnwd")))
    except ValueError:
        raised = True
    check("M above 64 raises", raised)
    raised = False
    try:
        list(rad1.iter_attnw_records(run_stream(b"RAD1" + struct.pack("<I", 4), "m_small.attnwd")))
    except ValueError:
        raised = True
    check("M below 8 raises", raised)
    raised = False
    try:
        list(rad1.iter_attnw_records(run_stream(b"RAD", "short.attnwd")))
    except ValueError:
        raised = True
    check("a file shorter than the header raises", raised)


def test_record_count_and_truncation():
    m = 8
    data = header(m) + record(1, 3, [5], known_w(1, 3, 1, m)) + record(1, 7, [5, 6], known_w(1, 7, 2, m))
    full = run_stream(data, "count.attnwd")
    recs = list(rad1.iter_attnw_records(full))
    check("record count: two records", len(recs) == 2)
    check("record count: the second record has two tokens", recs[1].n_tok == 2 and recs[1].layer == 7)
    cut = run_stream(data[:-5], "cut.attnwd")
    check("a record cut off at the end is dropped (growing file)", len(list(rad1.iter_attnw_records(cut))) == 1)
    cut_hdr = run_stream(data[:len(header(m)) + 3], "cut_hdr.attnwd")
    check("a cut record header is dropped", len(list(rad1.iter_attnw_records(cut_hdr))) == 0)
    rec_size = 8 + 1 * (4 + 4 * m)
    check("record size is 8 + n_tok * (4 + 4M) bytes", len(record(1, 3, [5], known_w(1, 3, 1, m))) == rec_size)


def main():
    global TMP
    TMP = tempfile.TemporaryDirectory(prefix="rad1_")
    tests = [test_round_trip, test_empty_and_header_only, test_wrong_magic_and_bad_m_raise, test_record_count_and_truncation]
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
    print("rad1 tests: %d passed, %d failed (%d checks)" % (n_ok, len(RESULTS) - n_ok, len(RESULTS)))
    return 0 if n_ok == len(RESULTS) and failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
