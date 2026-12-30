#!/usr/bin/env python3
"""Reader of the decode attention window side file written with STRATA_ATTNW_DECODE=M (docs/DESIGN-router.md section 16.7, stage 1).

File <trace>.attnwd, next to the RTR1/RTR2 trace it belongs to (the trace itself is not changed):
  header   u32 "RAD1" (0x31444152) | u32 M (8..64)
  record   one per (decode window, QSA layer, call of the pool): u32 step | u16 layer | u8 n_tok | u8 0, then per token:
           i32 pos | f32[M] (the head-mean attention probability over positions pos - M + 1 .. pos, oldest first; zero before
           position 0 and where the position is not in the selection; normalised over the selection; mean over all query heads).
           A record is 8 + n_tok * (4 + 4 * M) bytes.

Unlike RSC1, the records are NOT one per trace record: the trace has one record per MoE layer, this file one per QSA (attention)
layer.  Join them by (step, layer), not by position in the file.  Within one step the records come in layer order.

Run:  systemd-run --scope -q -p MemoryMax=2G -p MemorySwapMax=0 nice -n 15 /home/Projects/hotrod/Strata/.venv/bin/python -I tools/router_grad/rad1.py <file.attnwd>
"""
from __future__ import annotations

import os
import struct
import sys
from dataclasses import dataclass
from typing import Iterator

import numpy as np

MAGIC = b"RAD1"
HEADER_BYTES = 8
REC_HDR = struct.Struct("<IHBB")   # step, layer, n_tok, reserved
M_MIN, M_MAX = 8, 64


@dataclass
class AttnwRecord:
    step: int
    layer: int
    n_tok: int
    pos: np.ndarray      # int32 [n_tok]: the row's position (the window ends at it)
    w: np.ndarray        # float32 [n_tok, M]: the head-mean probabilities, oldest position first


@dataclass
class Attnw:
    M: int               # window from the header (0 when the file is empty)
    steps: np.ndarray    # int64 [rows]: the window (step) of each row
    layers: np.ndarray   # int32 [rows]: the QSA layer of each row
    pos: np.ndarray      # int32 [rows]: the position of each row
    w: np.ndarray        # float32 [rows, M]


def _buffer(path):
    if os.path.getsize(path) == 0:          # np.memmap cannot map an empty file
        return np.zeros(0, np.uint8)
    return np.memmap(path, dtype=np.uint8, mode="r")


def iter_attnw_records(path) -> Iterator[AttnwRecord]:
    """Yields the records in file order.  An empty file or a header alone yields nothing; a record cut off by the end of a
    still-growing file ends the iteration.  A bad magic or an M outside 8..64 raises."""
    buf = _buffer(path)
    size = len(buf)
    if size == 0:
        return
    if size < HEADER_BYTES:
        raise ValueError("%s: shorter than the RAD1 header" % path)
    raw = bytes(buf[:HEADER_BYTES])
    if raw[:4] != MAGIC:
        raise ValueError("%s: not a decode attention side file (no RAD1 header)" % path)
    (M,) = struct.unpack("<I", raw[4:8])
    if not (M_MIN <= M <= M_MAX):
        raise ValueError("%s: header M=%d outside %d..%d" % (path, M, M_MIN, M_MAX))
    off = HEADER_BYTES
    while off + REC_HDR.size <= size:
        step, layer, n_tok, _reserved = REC_HDR.unpack(bytes(buf[off:off + REC_HDR.size]))
        need = REC_HDR.size + n_tok * (4 + 4 * M)
        if off + need > size:
            return   # cut off at the end of a still-growing file
        body = np.frombuffer(buf[off + REC_HDR.size:off + need].tobytes(), dtype=np.uint8)
        pos = np.empty(n_tok, np.int32)
        w = np.empty((n_tok, M), np.float32)
        for j in range(n_tok):
            row = body[j * (4 + 4 * M):(j + 1) * (4 + 4 * M)]
            pos[j] = np.frombuffer(row[:4].tobytes(), "<i4")[0]
            w[j] = np.frombuffer(row[4:].tobytes(), "<f4")
        yield AttnwRecord(int(step), int(layer), int(n_tok), pos, w)
        off += need


def header_m(path) -> int:
    """M from the header (0 for an empty file)."""
    if os.path.getsize(path) < HEADER_BYTES:
        return 0
    with open(path, "rb") as f:
        raw = f.read(HEADER_BYTES)
    return struct.unpack("<I", raw[4:8])[0]


def read_attnw(path) -> Attnw:
    """All records as arrays, one row per (record, token): steps, layers, pos and w.  Empty file: M 0, no rows."""
    M = header_m(path)
    rows_step, rows_layer, rows_pos, rows_w = [], [], [], []
    for rec in iter_attnw_records(path):
        for j in range(rec.n_tok):
            rows_step.append(rec.step)
            rows_layer.append(rec.layer)
            rows_pos.append(int(rec.pos[j]))
            rows_w.append(rec.w[j])
    if not rows_step:
        return Attnw(M, np.zeros(0, np.int64), np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros((0, M), np.float32))
    return Attnw(M, np.asarray(rows_step, np.int64), np.asarray(rows_layer, np.int32), np.asarray(rows_pos, np.int32),
                 np.stack(rows_w).astype(np.float32))


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    a = read_attnw(argv[1])
    print("M=%d rows=%d layers=%s steps=%d" % (a.M, len(a.steps), sorted(set(a.layers.tolist())), len(set(a.steps.tolist()))))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
