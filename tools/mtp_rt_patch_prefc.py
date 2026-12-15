#!/usr/bin/env python3
"""Make a test variant of an MTP runtime dir with +1.0 added to the pre-fc norms (enorm and hnorm) only.

    python3 tools/mtp_rt_patch_prefc.py --src SRC_RT_DIR --dst NEW_RT_DIR

SRC is a dir written by tools/mtp_rt_any.py (dense.bin, dense.txt, experts.bin, experts.txt, draft_vocab.bin). DST is a NEW
dir: it refuses if DST exists. dense.bin is copied and only the two tensors pre_fc_norm_embedding.weight and
pre_fc_norm_hidden.weight are changed in the copy (their F32 values + 1.0); every other tensor stays byte-identical.
dense.txt, experts.txt and draft_vocab.bin are copied as they are (the ones that exist), and experts.bin (the big file) is a
symlink to SRC's, so a variant costs about the size of dense.bin on disk.

Everything is checked before DST is created, so a bad SRC leaves nothing behind. Prints each changed tensor with its dense.txt
offset, element count and mean before and after.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np

PREFC_NORMS = ("pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight")   # the enorm and hnorm gammas, as dense.txt names them
REQUIRED = ("dense.bin", "dense.txt", "experts.bin")
COPIED_IF_PRESENT = ("experts.txt", "draft_vocab.bin")
F32 = np.dtype("<f4")
DENSE_TXT_FIELDS = 6   # name kind rows cols offset bytes
PLUS_ONE = 1.0   # the documented +1 (GemmaRMSNorm's convention; the same as tools/mtp_rt_any.py --prefc-norm-plus-one)


class PatchError(Exception):
    pass


def parse_dense_txt(path: Path) -> dict[str, dict]:
    """dense.txt: one line per tensor, 'name kind rows cols offset bytes'."""
    entries: dict[str, dict] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != DENSE_TXT_FIELDS:
            raise PatchError(f"{path}:{n}: expected 'name kind rows cols offset bytes', got {line!r}")
        name, kind, rows, cols, offset, nbytes = parts[0], parts[1], int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])
        if name in entries:
            raise PatchError(f"{path}:{n}: tensor {name} listed twice")
        entries[name] = {"kind": kind, "rows": rows, "cols": cols, "offset": offset, "bytes": nbytes}
    return entries


def plan(src: Path) -> dict[str, dict]:
    """check SRC and return the two norm entries to change; raises PatchError on anything unexpected."""
    for name in REQUIRED:
        if not (src / name).is_file():
            raise PatchError(f"{src / name} is missing (SRC must be an MTP runtime dir from tools/mtp_rt_any.py)")
    entries = parse_dense_txt(src / "dense.txt")
    size = (src / "dense.bin").stat().st_size
    picked: dict[str, dict] = {}
    for name in PREFC_NORMS:
        if name not in entries:
            raise PatchError(f"{name} is not in {src / 'dense.txt'}")
        e = entries[name]
        if e["kind"] != "f32":
            raise PatchError(f"{name} is {e['kind']}, not f32: refusing to guess its layout")
        if e["bytes"] != e["rows"] * e["cols"] * F32.itemsize:
            raise PatchError(f"{name}: {e['bytes']} bytes for {e['rows']} x {e['cols']} f32 values")
        if e["offset"] + e["bytes"] > size:
            raise PatchError(f"{name} ends at {e['offset'] + e['bytes']}, past the {size} bytes of dense.bin")
        picked[name] = e
    return picked


def patch(src: Path, dst: Path) -> list[str]:
    if dst.exists() or dst.is_symlink():
        raise PatchError(f"{dst} already exists: refusing to write into it (choose a new destination)")
    if not dst.parent.is_dir():
        raise PatchError(f"the parent of {dst} does not exist")
    picked = plan(src)
    report: list[str] = []
    dst.mkdir()
    try:
        shutil.copyfile(src / "dense.txt", dst / "dense.txt")
        for name in COPIED_IF_PRESENT:
            if (src / name).is_file():
                shutil.copyfile(src / name, dst / name)
                report.append(f"copied {name}")
        os.symlink((src / "experts.bin").resolve(), dst / "experts.bin")
        report.append(f"symlinked experts.bin -> {(src / 'experts.bin').resolve()}")
        shutil.copyfile(src / "dense.bin", dst / "dense.bin")
        with open(dst / "dense.bin", "r+b") as f:
            for name, e in picked.items():
                f.seek(e["offset"])
                raw = f.read(e["bytes"])
                if len(raw) != e["bytes"]:
                    raise PatchError(f"short read for {name}")
                vals = np.frombuffer(raw, dtype=F32).astype(np.float64)
                before = float(vals.mean())
                new = (vals + PLUS_ONE).astype(F32)
                after = float(new.astype(np.float64).mean())
                f.seek(e["offset"])
                f.write(new.tobytes())
                report.append(f"{name}: offset {e['offset']}, {vals.size} values, mean {before!r} -> {after!r}")
    except BaseException:
        shutil.rmtree(dst, ignore_errors=True)   # a half-written DST is never left behind
        raise
    report.insert(0, f"patched {dst} from {src}: +{PLUS_ONE!r} on {len(picked)} tensors (dense.bin only)")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="an existing MTP runtime dir (read only)")
    ap.add_argument("--dst", required=True, type=Path, help="the new dir to write (must not exist)")
    a = ap.parse_args(argv)
    try:
        for line in patch(a.src, a.dst):
            print(line)
    except PatchError as e:
        print(f"mtp_rt_patch_prefc: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
