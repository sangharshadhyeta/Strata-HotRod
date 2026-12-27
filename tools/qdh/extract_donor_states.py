#!/usr/bin/env python3
"""extract_donor_states.py - baby step 27: the donor engine's state dump (STRATA_DONOR_STATE_OUT) to one .bin per layer.

The dump holds records [layer i32, p0 i32, T i32][T x dim f32], one per (dumped layer, chunk), every position.  This
reads them and writes <out>/state_L<L>.bin [n_tokens][dim] float32 (n_tokens = the highest p0 + T seen; positions with
no record are zero) for each layer in --layers.

Usage: extract_donor_states.py --dump donor_state.bin --layers 10,11,12,13,14,15,16,19 --out DIR [--dim 5120]
"""
from __future__ import annotations

import argparse
import os
import struct
import sys

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dump", required=True)
    ap.add_argument("--layers", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dim", type=int, default=5120)
    a = ap.parse_args()
    layers = [int(x) for x in a.layers.split(",") if x.strip()]
    want = set(layers)
    os.makedirs(a.out, exist_ok=True)

    recs = {L: [] for L in layers}
    ntok = 0
    with open(a.dump, "rb") as f:
        data = f.read()
    off = 0
    n = len(data)
    while off + 12 <= n:
        lay, p0, T = struct.unpack_from("<iii", data, off)
        off += 12
        if lay not in want:
            off += T * a.dim * 4
            continue
        vals = np.frombuffer(data, dtype="<f4", count=T * a.dim, offset=off).reshape(T, a.dim)
        off += T * a.dim * 4
        recs[lay].append((p0, vals))
        ntok = max(ntok, p0 + T)
    print("dump: %d records kept of %d bytes; %d tokens" % (sum(len(v) for v in recs.values()), n, ntok))
    for L in layers:
        out = np.zeros((ntok, a.dim), dtype=np.float32)
        cov = 0
        for p0, vals in recs[L]:
            out[p0:p0 + len(vals)] = vals
            cov += len(vals)
        path = os.path.join(a.out, "state_L%d.bin" % L)
        out.tofile(path)
        print("  layer %d: %d tokens covered (%.1f%%), %s" % (L, cov, 100.0 * cov / max(ntok, 1), path))
    return 0


if __name__ == "__main__":
    sys.exit(main())