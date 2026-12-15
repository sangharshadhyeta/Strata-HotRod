#!/usr/bin/env python3
"""Inventory of the sub-fit sample files (SPEC-substitute-fit stage 1a, src/core/subfit_samples.cpp) for the stand-in test
(DESIGN-router.md section 17.1).

Reads only the 16-byte header and the record headers (seek past the bf16 bodies), so it holds almost nothing in memory.
Prints one JSON object per file: model shape from the header (n_embd, n_layers), record counts by tag, the layers and the
ranks of the tag-1 stand-in events, and the sha1 of the file (identical copies show up as one hash).

Usage: python3 -I standin_inventory.py FILE [FILE ...]
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import struct
import sys

MAGIC = 1112757331  # the sample file magic (u32 little endian, as written by SampleWriter::open)
TAG_STAND_IN = 1    # (layer u16, e u16, s u16, rank u8, x[n], ys[n], ye[n]) bf16
TAG_PROBE = 2       # (layer u16, e u16, rank u8, w f32, x[n], ye[n]) bf16


def sha1_of(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inventory(path: str) -> dict:
    size = os.path.getsize(path)
    out: dict = {"file": path, "bytes": size}
    with open(path, "rb") as f:
        hdr = f.read(16)
        if len(hdr) != 16:
            return {**out, "error": "short header"}
        magic, n_embd, n_layers, version = struct.unpack("<IIII", hdr)
        out.update({"magic_ok": magic == MAGIC, "n_embd": n_embd, "n_layers": n_layers, "version": version})
        if magic != MAGIC or version != 1:
            return {**out, "error": "not a version 1 sample file"}
        tags: collections.Counter = collections.Counter()
        layers: collections.Counter = collections.Counter()
        ranks: collections.Counter = collections.Counter()
        probe_layers: collections.Counter = collections.Counter()
        truncated = False
        while True:
            t = f.read(1)
            if not t:
                break
            tag = t[0]
            tags[tag] += 1
            if tag == TAG_STAND_IN:
                head = f.read(7)
                if len(head) != 7:
                    truncated = True
                    break
                layer, _e, _s, rank = struct.unpack("<HHHB", head[:7])
                layers[layer] += 1
                ranks[rank] += 1
                skip = 6 * n_embd   # x, ys, ye: three bf16 vectors, 2 bytes each
            elif tag == TAG_PROBE:
                head = f.read(9)
                if len(head) != 9:
                    truncated = True
                    break
                layer, _e, rank = struct.unpack("<HHB", head[:5])
                probe_layers[layer] += 1
                skip = 4 * n_embd   # x, ye: two bf16 vectors
            else:
                return {**out, "error": f"unknown tag {tag} at byte {f.tell() - 1}", "records": dict(tags)}
            f.seek(skip, os.SEEK_CUR)
            if f.tell() > size:
                truncated = True
                break
    out.update({
        "records_by_tag": {str(k): v for k, v in sorted(tags.items())},
        "stand_in_layers": {str(k): v for k, v in sorted(layers.items())},
        "stand_in_ranks": {str(k): v for k, v in sorted(ranks.items())},
        "probe_layers": {str(k): v for k, v in sorted(probe_layers.items())},
        "truncated": truncated,
        "sha1": sha1_of(path),
    })
    return out


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    for p in argv:
        print(json.dumps(inventory(p), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
