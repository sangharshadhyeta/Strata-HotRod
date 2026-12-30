#!/usr/bin/env python3
"""Reader of the router score side file written with STRATA_ROUTER_TRACE_SCORES=N (docs/DESIGN-router.md section 12.11).

File <trace>.scores, next to the RTR1/RTR2 trace it belongs to (the trace itself is not changed):
  header   u32 "RSC1" (0x31435352) | u32 N (9..16)
  record   one per decode record of the trace, written right after it (same call, same step): u32 step | u16 layer | u8 n_tok | u8 N,
           then per token: u16[N] ids (rank order, rank 1 first) and f32[N] raw router logits of those ids (interleaved per token).
           A record is 8 + n_tok * 6 * N bytes.  The j-th record here is the j-th decode record of the trace.

The picks of a token are the first K ids (the engine's own top-K) unless a stand-in or a mask moved one; the trace's decode record holds
the served picks.  Rows of the arrays: one per (window step, token index inside the window), in file order.  Layers: 0 .. max layer seen.
A (row, layer) with no record holds ids -1 and logits NaN.

Run:  systemd-run --scope -q -p MemoryMax=2G -p MemorySwapMax=0 nice -n 15 /home/Projects/hotrod/Strata/.venv/bin/python -I tools/router_grad/rtr2_scores.py <file.scores>
"""
from __future__ import annotations

import os
import struct
import sys
from dataclasses import dataclass
from typing import Iterator

import numpy as np

MAGIC = b"RSC1"
HEADER_BYTES = 8
REC_HDR = struct.Struct("<IHBB")   # step, layer, n_tok, N


@dataclass
class ScoreRecord:
    step: int
    layer: int
    n_tok: int
    n_top: int
    ids: np.ndarray      # uint16 [n_tok, N]
    logits: np.ndarray   # float32 [n_tok, N]


@dataclass
class Scores:
    n_top: int           # N from the header (0 when the file is empty)
    steps: np.ndarray    # int64 [rows]: the window (step) of each row
    tok: np.ndarray      # int32 [rows]: the token's index inside its window
    ids: np.ndarray      # int32 [rows, layers, N]: expert ids in rank order; -1 where there is no record
    logits: np.ndarray   # float32 [rows, layers, N]: the picks' raw logits; NaN where there is no record


def _buffer(path):
    if os.path.getsize(path) == 0:          # np.memmap cannot map an empty file
        return np.zeros(0, np.uint8)
    return np.memmap(path, dtype=np.uint8, mode="r")


def iter_score_records(path) -> Iterator[ScoreRecord]:
    """Yields the records in file order.  An empty file or a header alone yields nothing; a record cut off by the end of a
    still-growing file ends the iteration.  A bad magic, a header N outside 9..16 or a record whose N differs from the header raises."""
    buf = _buffer(path)
    size = len(buf)
    if size == 0:
        return
    if size < HEADER_BYTES or bytes(buf[:4]) != MAGIC:
        raise ValueError("%s: not a router score file (no RSC1 header)" % path)
    n_top = struct.unpack_from("<I", buf, 4)[0]
    if not 9 <= n_top <= 16:
        raise ValueError("%s: header N %d outside 9..16" % (path, n_top))
    dt = np.dtype([("ids", "<u2", (n_top,)), ("lg", "<f4", (n_top,))])
    off = HEADER_BYTES
    while off + REC_HDR.size <= size:
        step, layer, nt, nn = REC_HDR.unpack_from(buf, off)
        if nn != n_top:
            raise ValueError("%s: a record at byte %d has N %d, the header %d" % (path, off, nn, n_top))
        end = off + REC_HDR.size + nt * dt.itemsize
        if end > size:
            return                                        # cut by the end of a still-growing file
        rows = np.frombuffer(buf[off + REC_HDR.size:end].tobytes(), dtype=dt)
        yield ScoreRecord(step=step, layer=layer, n_tok=nt, n_top=nn, ids=rows["ids"].copy(), logits=rows["lg"].copy())
        off = end


def read_scores(path) -> Scores:
    """All records as arrays: ids [rows, layers, N] (int32, -1 = no record), logits [rows, layers, N] (float32, NaN = no record)."""
    recs = list(iter_score_records(path))
    n_top = recs[0].n_top if recs else 0
    if not recs:
        if _buffer(path).size >= HEADER_BYTES:
            n_top = struct.unpack_from("<I", _buffer(path), 4)[0]
        return Scores(n_top=n_top, steps=np.zeros(0, np.int64), tok=np.zeros(0, np.int32),
                      ids=np.zeros((0, 0, n_top), np.int32), logits=np.zeros((0, 0, n_top), np.float32))
    row_of = {}
    key_step, key_tok = [], []
    n_layers = 0
    for r in recs:
        n_layers = max(n_layers, r.layer + 1)
        for j in range(r.n_tok):
            key = (r.step, j)
            if key not in row_of:
                row_of[key] = len(key_step)
                key_step.append(r.step)
                key_tok.append(j)
    ids = np.full((len(key_step), n_layers, n_top), -1, np.int32)
    logits = np.full((len(key_step), n_layers, n_top), np.nan, np.float32)
    for r in recs:
        for j in range(r.n_tok):
            row = row_of[(r.step, j)]
            ids[row, r.layer, :] = r.ids[j]
            logits[row, r.layer, :] = r.logits[j]
    return Scores(n_top=n_top, steps=np.asarray(key_step, np.int64), tok=np.asarray(key_tok, np.int32), ids=ids, logits=logits)


def main(argv):
    if len(argv) != 2:
        print("usage: rtr2_scores.py <file.scores>", file=sys.stderr)
        return 2
    s = read_scores(argv[1])
    print("N %d, rows %d, layers %d" % (s.n_top, s.ids.shape[0], s.ids.shape[1]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
