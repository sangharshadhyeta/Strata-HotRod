#!/usr/bin/env python3
"""QDH phase 2: the router delta side file (STRATA_ROUTER_DELTA, include/strata/core/router_delta.hpp).

A router term per layer: W' = W + alpha * b w^T, so logit'_e = logit_e + alpha * b_e * (w . x).  b is one number per expert,
w one vector of the model's width.  The engine reads the file once at start and applies it in memory; the model's files are
never written.  Layers not listed are untouched; a listed layer with alpha == 0 is skipped by the engine.

File layout (little-endian, must match router_delta.hpp):
  "RDL1" | u32 version=1 | u64 model identity (as the engine prints it: INFO model_identity=0x...) |
  u32 n_layers | u32 n_expert | u32 n_embd | u32 n_present |
  n_present x ( u32 layer | f32 alpha | f32 b[n_expert] | f32 w[n_embd] )

Commands
  router_delta.py --selftest
      round trip of the file format, refusals of a bad magic / size, and a numeric check that
      (W + alpha b w^T) x == W x + alpha b (w . x) on random data (float64).
  router_delta.py make --dirs DIRS.npz --b B.json --alpha A --identity 0x... \
                       --n-layers L --n-expert E --n-embd D --out FILE
      DIRS.npz holds arrays named w<layer> (each of length n_embd). B.json maps layer -> list of n_expert floats.
      Every layer in B.json must have a w<layer> array; the layers written are those in B.json.

numpy only.  Run with the Strata venv:  /home/Projects/Strata/.venv/bin/python tools/qdh/router_delta.py --selftest
"""
from __future__ import annotations

import argparse
import json
import struct
import sys

import numpy as np

MAGIC = b"RDL1"
VERSION = 1
_HEAD = struct.Struct("<4sIQIIII")      # magic, version, identity, n_layers, n_expert, n_embd, n_present (32 bytes)


def write(path: str, identity: int, n_layers: int, n_expert: int, n_embd: int, layers: dict) -> None:
    """layers: {layer: (alpha, b[n_expert], w[n_embd])}.  Values are stored as float32."""
    if not (0 <= identity < 2 ** 64):
        raise ValueError("identity must fit in 64 bits")
    for layer, (alpha, b, w) in layers.items():
        if not (0 <= layer < n_layers):
            raise ValueError(f"layer {layer} is outside 0..{n_layers - 1}")
        if len(b) != n_expert or len(w) != n_embd:
            raise ValueError(f"layer {layer}: b has {len(b)} values (n_expert {n_expert}), w has {len(w)} (n_embd {n_embd})")
    with open(path, "wb") as f:
        f.write(_HEAD.pack(MAGIC, VERSION, identity, n_layers, n_expert, n_embd, len(layers)))
        for layer in sorted(layers):
            alpha, b, w = layers[layer]
            f.write(struct.pack("<If", layer, float(alpha)))
            f.write(np.asarray(b, dtype="<f4").tobytes())
            f.write(np.asarray(w, dtype="<f4").tobytes())


def read(path: str) -> dict:
    """Parse a side file.  Refuses (ValueError) a bad magic, version, or a size that does not match the header."""
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) < _HEAD.size:
        raise ValueError("shorter than the header")
    magic, version, identity, n_layers, n_expert, n_embd, n_present = _HEAD.unpack_from(raw, 0)
    if magic != MAGIC:
        raise ValueError("bad magic")
    if version != VERSION:
        raise ValueError(f"version {version} is not {VERSION}")
    rec = 8 + 4 * n_expert + 4 * n_embd
    if len(raw) != _HEAD.size + n_present * rec:
        raise ValueError("size does not match the header")
    layers = {}
    at = _HEAD.size
    for _ in range(n_present):
        layer, alpha = struct.unpack_from("<If", raw, at)
        b = np.frombuffer(raw, dtype="<f4", count=n_expert, offset=at + 8).astype(np.float64)
        w = np.frombuffer(raw, dtype="<f4", count=n_embd, offset=at + 8 + 4 * n_expert).astype(np.float64)
        if layer in layers:
            raise ValueError(f"layer {layer} listed twice")
        layers[layer] = (float(alpha), b, w)
        at += rec
    return {"identity": identity, "n_layers": n_layers, "n_expert": n_expert, "n_embd": n_embd, "layers": layers}


def _selftest() -> int:
    import os
    import tempfile

    rng = np.random.default_rng(20261214)
    ok = True

    def check(name: str, cond: bool) -> None:
        nonlocal ok
        ok = ok and bool(cond)
        print(f"  {'ok  ' if cond else 'FAIL'} {name}")

    n_layers, n_expert, n_embd = 6, 16, 24
    ident = 0x0123456789ABCDEF
    layers = {}
    for layer in (0, 3, 5):
        alpha = float(rng.uniform(-0.5, 0.5))
        b = rng.standard_normal(n_expert).astype(np.float32)
        w = rng.standard_normal(n_embd).astype(np.float32)
        layers[layer] = (alpha, b, w)
    layers[2] = (0.0, np.zeros(n_expert, np.float32), np.zeros(n_embd, np.float32))   # alpha 0: written, engine skips it

    print("round trip")
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "delta.bin")
        write(p, ident, n_layers, n_expert, n_embd, layers)
        size = os.path.getsize(p)
        expect = _HEAD.size + len(layers) * (8 + 4 * (n_expert + n_embd))
        check(f"file size {size} B = header + records ({expect} B)", size == expect)
        d = read(p)
        check("header identity, layers and shape", d["identity"] == ident and d["n_layers"] == n_layers
              and d["n_expert"] == n_expert and d["n_embd"] == n_embd)
        check("layer set", sorted(d["layers"]) == sorted(layers))
        for layer, (alpha, b, w) in layers.items():
            ra, rb, rw = d["layers"][layer]
            check(f"layer {layer}: alpha, b, w (float32 exact)", ra == float(np.float32(alpha))
                  and np.array_equal(rb, b.astype(np.float64)) and np.array_equal(rw, w.astype(np.float64)))

        print("refusals")
        bad = os.path.join(td, "bad_magic.bin")
        with open(p, "rb") as f:
            raw = bytearray(f.read())
        raw[0:4] = b"XXXX"
        with open(bad, "wb") as f:
            f.write(bytes(raw))
        try:
            read(bad)
            check("bad magic refused", False)
        except ValueError:
            check("bad magic refused", True)
        short = os.path.join(td, "short.bin")
        with open(p, "rb") as f:
            raw = f.read()
        with open(short, "wb") as f:
            f.write(raw[:-4])
        try:
            read(short)
            check("truncated file refused", False)
        except ValueError:
            check("truncated file refused", True)
        try:
            write(os.path.join(td, "x.bin"), ident, n_layers, n_expert, n_embd, {9: (0.1, b, w)})
            check("layer outside the model refused", False)
        except ValueError:
            check("layer outside the model refused", True)

    print("numeric: (W + alpha b w^T) x == W x + alpha b (w . x), float64")
    worst = 0.0
    for trial in range(20):
        W = rng.standard_normal((n_expert, n_embd))
        x = rng.standard_normal(n_embd)
        alpha = float(rng.uniform(-2, 2))
        b = rng.standard_normal(n_expert)
        w = rng.standard_normal(n_embd)
        lhs = (W + alpha * np.outer(b, w)) @ x
        rhs = W @ x + alpha * b * (w @ x)
        worst = max(worst, float(np.max(np.abs(lhs - rhs))) / max(1.0, float(np.max(np.abs(rhs)))))
    print(f"  max relative difference over 20 trials: {worst:.3e}")
    check("rank-1 identity holds to float64 rounding", worst < 1e-12)

    print("selftest " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


def _make(args: argparse.Namespace) -> int:
    dirs = np.load(args.dirs)
    with open(args.b) as f:
        bmap = json.load(f)
    ident = int(args.identity, 16)
    layers = {}
    for key, vals in bmap.items():
        layer = int(key)
        name = f"w{layer}"
        if name not in dirs.files:
            print(f"error: layer {layer} has b in {args.b} but {args.dirs} has no array '{name}'", file=sys.stderr)
            return 2
        layers[layer] = (args.alpha, vals, np.asarray(dirs[name], dtype=np.float64))
    write(args.out, ident, args.n_layers, args.n_expert, args.n_embd, layers)
    print(f"wrote {args.out}: {len(layers)} layer(s), alpha {args.alpha}, identity 0x{ident:016x}, "
          f"shape {args.n_layers} x {args.n_expert} x {args.n_embd}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    mk = sub.add_parser("make")
    mk.add_argument("--dirs", required=True, help=".npz with arrays w<layer> (length n_embd)")
    mk.add_argument("--b", required=True, help="JSON: layer -> list of n_expert floats")
    mk.add_argument("--alpha", type=float, required=True)
    mk.add_argument("--identity", required=True, help="model identity, hex (0x... as the engine prints it)")
    mk.add_argument("--n-layers", type=int, required=True)
    mk.add_argument("--n-expert", type=int, required=True)
    mk.add_argument("--n-embd", type=int, required=True)
    mk.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.selftest:
        return _selftest()
    if args.cmd == "make":
        return _make(args)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
