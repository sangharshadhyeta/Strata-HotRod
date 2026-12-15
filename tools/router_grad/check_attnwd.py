#!/usr/bin/env python3
"""Checks the decode attention window (STRATA_ATTNW_DECODE, stage 1, docs/DESIGN-router.md section 16.7) against the host reference
tools/predictor/attnw_reference.py.

Inputs, from one run with STRATA_ATTNW_DECODE=M STRATA_ATTNW_DECODE_DUMP=<dump> (and STRATA_ROUTER_TRACE=<trace>, so that
<trace>.attnwd exists):
  <file.attnwd>  the RAD1 side file (tools/router_grad/rad1.py)
  <dump>         the AWD1 debug dump: header "AWD1" | u32 M | u32 n_head | u32 n_kv_head | u32 head_dim | u32 count (0xFFFFFFFF: to EOF);
                 records: u32 layer | i32 pos | u32 width | i32 ids[width] | f32 q[n_head][head_dim] (as the attention read it) |
                 f32 k[width][n_kv_head][head_dim] (the selected cells' K rows, dequantised as the attention reads them, in ids order) |
                 f32 w[M] (the kernel's window output for the row).

For every dump record the host reference window_probs(q, K, ids, pos, M) is computed, and two errors are printed: the dump's w
against the reference, and the RAD1 row with the same (layer, pos) (the k-th such row in file order for the k-th such dump record)
against the reference.  The exit status is 0 when both maxima are within --tol (default 1e-4), else 1.  Assumes no cell is masked
(page -1): KV streaming is refused by the engine when the window is on.

Run:  systemd-run --scope -q -p MemoryMax=2G -p MemorySwapMax=0 nice -n 15 /home/Projects/hotrod/Strata/.venv/bin/python -I tools/router_grad/check_attnwd.py <file.attnwd> <dump.awd> [--tol 1e-4]
"""
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "predictor"))
import attnw_reference as ref  # noqa: E402
import rad1  # noqa: E402

DUMP_MAGIC = b"AWD1"
REC_HDR = struct.Struct("<IiI")   # layer, pos, width


def read_dump(path):
    """(M, n_head, n_kv, head_dim, records); each record is a dict.  A record cut off at EOF ends the read."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != DUMP_MAGIC:
        raise ValueError("%s: not an AWD1 dump" % path)
    M, n_head, n_kv, d, _count = struct.unpack_from("<5I", data, 4)
    off = 4 + 20
    recs = []
    while off + REC_HDR.size <= len(data):
        layer, pos, width = REC_HDR.unpack_from(data, off)
        off += REC_HDR.size
        need = 4 * (width + n_head * d + width * n_kv * d + M)
        if off + need > len(data):
            break
        ids = np.frombuffer(data, "<i4", width, off).astype(np.int64)
        off += 4 * width
        q = np.frombuffer(data, "<f4", n_head * d, off).reshape(n_head, d).astype(np.float32)
        off += 4 * n_head * d
        k = np.frombuffer(data, "<f4", width * n_kv * d, off).reshape(width, n_kv, d).astype(np.float32)
        off += 4 * width * n_kv * d
        w = np.frombuffer(data, "<f4", M, off).astype(np.float32)
        off += 4 * M
        recs.append({"layer": layer, "pos": pos, "ids": ids, "q": q, "k": k, "w": w})
    return M, n_head, n_kv, d, recs


def reference(rec, n_kv, d, M):
    """The host reference for one dump record: K indexed by cell (the selection's rows placed at their cell ids)."""
    ids, pos = rec["ids"], rec["pos"]
    cells = max(int(ids.max()) if ids.size else 0, int(pos)) + 1
    K = np.zeros((cells, n_kv, d), np.float32)
    K[ids] = rec["k"]
    return ref.window_probs(rec["q"], K, ids, int(pos), M)


def main(argv):
    tol = 1e-4
    args = list(argv[1:])
    if "--tol" in args:
        i = args.index("--tol")
        tol = float(args[i + 1])
        del args[i:i + 2]
    if len(args) != 2:
        print(__doc__)
        return 2
    rad_path, dump_path = args
    M, n_head, n_kv, d, recs = read_dump(dump_path)
    rad = rad1.read_attnw(rad_path)
    if rad.M != M:
        print("M differs: RAD1 %d, dump %d" % (rad.M, M))
        return 1
    used = {}
    worst_dump = worst_rad = 0.0
    missing = 0
    for n, rec in enumerate(recs):
        r = reference(rec, n_kv, d, M)
        e_dump = float(np.max(np.abs(rec["w"] - r)))
        worst_dump = max(worst_dump, e_dump)
        key = (rec["layer"], rec["pos"])
        hits = np.nonzero((rad.layers == rec["layer"]) & (rad.pos == rec["pos"]))[0]
        k = used.get(key, 0)
        if k < hits.size:
            row = hits[k]
            used[key] = k + 1
            e_rad = float(np.max(np.abs(rad.w[row] - r)))
            worst_rad = max(worst_rad, e_rad)
            rad_txt = "%.3e" % e_rad
        else:
            missing += 1
            rad_txt = "no RAD1 row"
        print("record %3d  layer %3d  pos %6d  width %5d  dump-vs-ref %.3e  rad1-vs-ref %s" %
              (n, rec["layer"], rec["pos"], rec["ids"].size, e_dump, rad_txt))
    print("records %d, max abs error: dump %.3e, RAD1 %.3e (tolerance %.1e), RAD1 rows missing for %d record(s)" %
          (len(recs), worst_dump, worst_rad, tol, missing))
    ok = len(recs) > 0 and worst_dump <= tol and worst_rad <= tol and missing == 0
    if len(recs) == 0:
        print("no dump records")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
