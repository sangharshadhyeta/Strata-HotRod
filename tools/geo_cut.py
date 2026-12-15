#!/usr/bin/env python3
"""geo_cut: cut a SYNTHETIC smaller qwen4exp GGUF of a new shape, for testing the engine on a geometry it has not seen.

The output is not a trained model. Its weights are slices (and zero padding) of a real model's blocks, so it tests
that an engine loads, routes and runs a shape it has not seen; it says nothing about quality.

Usage (stdlib only, so it runs under `/usr/bin/python3 -I`):

    /usr/bin/python3 -I tools/geo_cut.py --gguf SHARD1.gguf --dry-run [--experts E] [--top-k K] [--ffn F]
                                         [--layers L] [--drop-mtp]
    /usr/bin/python3 -I tools/geo_cut.py --gguf SHARD1.gguf --out /mnt/nvme/strata-data/geo/NAME.gguf ...

Rules, all enforced:
  - Quantized data is never requantized. Slices and pads are whole blocks of each tensor's own ggml type; a cut
    that does not fall on a block boundary is refused. Zero padding is all-zero blocks (exact 0 for Q4_K, Q5_K, Q8_0).
  - Experts: the expert dimension is the last GGUF dimension of each *_exps tensor (and of ffn_gate_inp, [n_embd,
    n_expert]). E keeps experts 0..E-1 (whole slabs). The router keeps its first E rows.
  - FFN: gate/up [n_embd, n_ff(, E)] keep / zero-pad rows along dim 1. down [n_ff, n_embd(, E)] keep / zero-pad the
    first F elements of each row along dim 0 (whole blocks). Routed and shared expert FFN both become F.
  - Layers: --layers L keeps trunk blocks 0..L-1 (L a multiple of full_attention_interval) and drops the nextn (MTP)
    block. Per-layer metadata arrays (length == block_count) are cut to the kept blocks; ple.layers keeps the
    indices below L. Nothing else is renumbered: the trunk and MTP blocks are at the same indices.
  - PLE table (per_layer_token_embd, in shard 2): copied unchanged. Inferred from its shape [128, rows] (128 =
    embedding_length_per_layer_input, not a block count) and the ple.* keys, it is not indexed by block, so a layer
    cut does not change it. This was NOT verified against the engine's hash path, and its rows (160003584) exceed
    sum(ple.head_vocab_sizes) (160003086) by 498. Its size is NOT reduced by this tool.
  - Metadata: every key is copied with its original GGUF type; the keys named above are changed; split.* keys are
    removed (the output is one file); geo_cut.source and geo_cut.args are added.
  - --reuse-tail-shards: instead of one file, the output is a split model. Shard 1 (--out must end in
    -00001-of-0000M.gguf) holds the cut tensors with split.no 0, split.count M, split.tensors.count = the cut's total;
    shards 2..M are symlinks to the source's own shard files. Refused unless every tensor of those shards is copied
    unchanged, nothing is dropped there, and the total equals the source's split.tensors.count (the symlinked headers
    carry that value; the engine's split check refuses a directory total that disagrees). Chaining resolves to the
    real file. The output is re-opened with the split checks before the call returns; on failure it is removed.
  - The output is written as one GGUF v3 file, alignment as in the source, tensor data streamed in chunks. Peak RAM
    is one chunk (about 16 MB) plus the metadata; tensor data is read with plain seek/read, not mmap, so mapped
    pages do not count toward RSS.
  - Output path must lie under /mnt/nvme/strata-data/geo/, end in .gguf and not exist.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gguf_reader as G  # noqa: E402
import gguf_writer as W  # noqa: E402

OUT_ROOT = "/mnt/nvme/strata-data/geo/"
CHUNK = 16 << 20
SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")
BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")
SPLIT_KEYS = ("split.no", "split.count", "split.tensors.count")

# blk.N.<rest> tensors that carry an expert or FFN dimension, and how each is cut.
EXPERT_KINDS = {
    "ffn_gate_inp.weight": "router",      # [n_embd, n_expert] F32: rows = experts
    "ffn_gate_exps.weight": "gateup3",    # [n_embd, n_ff, n_expert]
    "ffn_up_exps.weight": "gateup3",
    "ffn_down_exps.weight": "down3",      # [n_ff, n_embd, n_expert]
    "ffn_gate_shexp.weight": "gateup2",   # [n_embd, n_ff] shared expert, no expert dim
    "ffn_up_shexp.weight": "gateup2",
    "ffn_down_shexp.weight": "down2",     # [n_ff, n_embd]
}
NO_CUT = {"ffn_gate_inp_shexp.weight"}     # [n_embd] shared gate vector: no FFN or expert dim


class CutError(Exception):
    """A refusal: the message says why, and nothing is written."""


def refuse(msg: str):
    raise CutError(msg)


# ------------------------------------------------------------------ input
def open_shards(first: pathlib.Path):
    """Shard 1 plus its siblings (-0000N-of-0000M.gguf beside it), as iq_pack finds them."""
    m = SHARD_RE.search(first.name)
    paths = [first]
    if m:
        total = int(m.group(2))
        paths = [first.with_name(first.name[:m.start()] + "-%05d-of-%05d.gguf" % (i, total))
                 for i in range(1, total + 1)]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        refuse("missing model shard(s): " + ", ".join(missing))
    files = [G.GGUFFile(p) for p in paths]
    check_split(files)
    return paths, files


def check_split(files) -> None:
    n = len(files)
    meta0 = files[0].metadata
    if n == 1:
        if int(meta0.get("split.count", 1)) > 1:
            refuse(f"{files[0].path.name} is shard 1 of {meta0['split.count']} but its name has no -00001-of-N")
        return
    total = meta0.get("split.tensors.count")
    for i, g in enumerate(files):
        md = g.metadata
        if md.get("split.count") != n or md.get("split.no") != i or \
                (total is not None and md.get("split.tensors.count") != total):
            refuse(f"{g.path.name} does not declare itself shard {i + 1} of {n} (split.no/split.count)")
    if total is not None and sum(len(g.tensors) for g in files) != total:
        refuse(f"the {n} shards hold {sum(len(g.tensors) for g in files)} tensors, split.tensors.count is {total}")
    seen = set()
    for g in files:
        for t in g.tensors:
            if t.name in seen:
                refuse(f"duplicate tensor {t.name} across shards")
            seen.add(t.name)


# ------------------------------------------------------------------ streams (lazy tensor data)
def _read_exact(fh, n: int) -> bytes:
    data = fh.read(n)
    if len(data) != n:
        refuse(f"short read: wanted {n} bytes, got {len(data)} (truncated shard?)")
    return data


class Stream:
    """A tensor's data as a size and a chunk generator (what gguf_writer consumes). Nothing is read until chunks()."""

    def __init__(self, nbytes: int, gen):
        self.nbytes = nbytes
        self._gen = gen

    def chunks(self):
        return self._gen()


def span(path: pathlib.Path, off: int, nbytes: int) -> Stream:
    def gen():
        with open(path, "rb") as fh:
            fh.seek(off)
            left = nbytes
            while left:
                k = min(left, CHUNK)
                yield _read_exact(fh, k)
                left -= k
    return Stream(nbytes, gen)


def rows_stream(path, base, slab, rowb, keep_rows, pad_rows, ne) -> Stream:
    """gate/up: per expert, the first keep_rows rows of its slab, then pad_rows zero rows."""
    keep_b, pad_b = keep_rows * rowb, pad_rows * rowb

    def gen():
        with open(path, "rb") as fh:
            for e in range(ne):
                if keep_b:
                    fh.seek(base + e * slab)
                    yield _read_exact(fh, keep_b)
                if pad_b:
                    yield bytes(pad_b)
    return Stream(ne * (keep_b + pad_b), gen)


def cols_stream(path, base, slab, rowb, d1, kb, pb, ne) -> Stream:
    """down: per expert, each of its d1 rows keeps the first kb bytes (whole blocks) then pb zero bytes."""
    def gen():
        with open(path, "rb") as fh:
            for e in range(ne):
                fh.seek(base + e * slab)
                raw = _read_exact(fh, d1 * rowb)
                if pb == 0 and kb == rowb:
                    yield raw
                    continue
                zero = bytes(pb)
                parts = []
                for r in range(d1):
                    parts.append(raw[r * rowb: r * rowb + kb])
                    if pb:
                        parts.append(zero)
                yield b"".join(parts)
    return Stream(ne * d1 * (kb + pb), gen)


# ------------------------------------------------------------------ plan
class Item:
    def __init__(self, name, shape, type_name, stream, how):
        self.name, self.shape, self.type_name, self.stream, self.how = name, list(shape), type_name, stream, how
        self.shard = 0                      # index of the source shard the tensor is read from

    @property
    def nbytes(self):
        return self.stream.nbytes


class Cfg:
    def __init__(self, md, types, args, n_block, trunk, nextn, keep_blocks, kept_trunk):
        self.arch = md["general.architecture"]
        P = self.arch + "."
        self.P = P
        self.n_embd = md[P + "embedding_length"]
        self.n_exp = md[P + "expert_count"]
        self.n_used = md[P + "expert_used_count"]
        self.ff = md[P + "expert_feed_forward_length"]
        self.ffsh = md[P + "expert_shared_feed_forward_length"]
        self.E = args.experts if args.experts is not None else self.n_exp
        self.K = args.top_k if args.top_k is not None else self.n_used
        self.F = args.ffn if args.ffn is not None else self.ff
        self.n_block, self.trunk, self.nextn = n_block, trunk, nextn
        self.keep_blocks, self.kept_trunk = keep_blocks, kept_trunk
        self.keep_set = set(keep_blocks)
        self.drop_mtp = args.drop_mtp or args.layers is not None
        self.mtp_kept = nextn > 0 and not self.drop_mtp
        self.new_block_count = len(keep_blocks)
        self.new_nextn = nextn if self.mtp_kept else 0


def plan_tensor(path, g, t, c: Cfg):
    """(Item or None for dropped). Refuses when the cut is not on this tensor's block boundaries."""
    m = BLK_RE.match(t.name)
    rest = None
    if m:
        if int(m.group(1)) not in c.keep_set:
            return None
        rest = m.group(2)
    if rest is None or rest in NO_CUT:
        kind = "copy"
    elif rest in EXPERT_KINDS:
        kind = EXPERT_KINDS[rest]
    elif "_exps" in rest or "exp_probs" in rest or "ffn_gate_inp" in rest:
        refuse(f"{t.name}: per-expert tensor not handled by geo_cut (bias/scale/exp_probs); refusing")
    else:
        kind = "copy"

    if t.type_name not in W.TYPE_IDS:
        refuse(f"{t.name}: type {t.type_name} has no writer (copy would need requantization or a new writer type)")
    eb = t.expected_bytes()
    if eb is None:
        refuse(f"{t.name}: no block geometry for type {t.type_name}; cannot size it")
    base = g.data_start + t.offset
    if base + eb > path.stat().st_size:
        refuse(f"{t.name}: truncated in {path.name}")
    be, bb = G.BLOCK_GEOMETRY[t.type_name]
    name, shape = t.name, t.shape

    if kind == "copy":
        return Item(name, shape, t.type_name, span(path, base, eb), "copy")

    if kind == "router":
        if len(shape) != 2 or shape[1] != c.n_exp or shape[0] != c.n_embd:
            refuse(f"{name}: expected [n_embd {c.n_embd}, n_expert {c.n_exp}], got {shape}")
        if shape[0] % be:
            refuse(f"{name}: row of {shape[0]} is not whole {t.type_name} blocks")
        rowb = shape[0] // be * bb
        return Item(name, [shape[0], c.E], t.type_name, span(path, base, c.E * rowb),
                    f"expert rows 0..{c.E - 1} of {c.n_exp}")

    if kind in ("gateup3", "gateup2"):
        ne = c.n_exp if kind == "gateup3" else 1
        want_rank = 3 if kind == "gateup3" else 2
        orig_ff = c.ff if kind == "gateup3" else c.ffsh
        if len(shape) != want_rank or shape[0] != c.n_embd or shape[1] != orig_ff or \
                (kind == "gateup3" and shape[2] != c.n_exp):
            refuse(f"{name}: expected [{c.n_embd}, {orig_ff}{', ' + str(c.n_exp) if ne > 1 else ''}], got {shape}")
        if shape[0] % be:
            refuse(f"{name}: row of {shape[0]} is not whole {t.type_name} blocks")
        rowb = shape[0] // be * bb
        slab = orig_ff * rowb
        keep = min(orig_ff, c.F)
        pad = max(0, c.F - orig_ff)
        E = c.E if ne > 1 else 1
        out_shape = [shape[0], c.F] + ([E] if ne > 1 else [])
        how = f"rows 0..{keep - 1} of {orig_ff}" + (f", +{pad} zero rows" if pad else "")
        if ne > 1:
            how += f"; experts 0..{E - 1} of {ne}"
        return Item(name, out_shape, t.type_name, rows_stream(path, base, slab, rowb, keep, pad, E), how)

    if kind in ("down3", "down2"):
        ne = c.n_exp if kind == "down3" else 1
        orig_ff = c.ff if kind == "down3" else c.ffsh
        want_rank = 3 if kind == "down3" else 2
        if len(shape) != want_rank or shape[0] != orig_ff or shape[1] != c.n_embd or \
                (kind == "down3" and shape[2] != c.n_exp):
            refuse(f"{name}: expected [{orig_ff}, {c.n_embd}{', ' + str(c.n_exp) if ne > 1 else ''}], got {shape}")
        if shape[0] % be:
            refuse(f"{name}: row of {shape[0]} is not whole {t.type_name} blocks")
        if c.F % be:
            refuse(f"{name}: --ffn {c.F} is not a multiple of {be} (whole {t.type_name} blocks, {bb} bytes each); "
                   f"a cut inside a block would need requantization")
        rowb = shape[0] // be * bb
        kb = min(orig_ff, c.F) // be * bb
        pb = max(0, c.F - orig_ff) // be * bb
        slab = shape[1] * rowb
        E = c.E if ne > 1 else 1
        out_shape = [c.F, shape[1]] + ([E] if ne > 1 else [])
        how = f"first {min(orig_ff, c.F)} of {orig_ff} per row" + (f", +{max(0, c.F - orig_ff)} zero elems" if pb else "")
        if ne > 1:
            how += f"; experts 0..{E - 1} of {ne}"
        return Item(name, out_shape, t.type_name, cols_stream(path, base, slab, rowb, shape[1], kb, pb, E), how)

    raise AssertionError(kind)


def plan_all(paths, files, c: Cfg):
    """(items, dropped): dropped is a list of (source shard index, tensor name)."""
    items, dropped = [], []
    for si, (p, g) in enumerate(zip(paths, files)):
        for t in g.tensors:
            it = plan_tensor(p, g, t, c)
            if it is None:
                dropped.append((si, t.name))
            else:
                it.shard = si
                items.append(it)
    return items, dropped


def check_reuse(paths, files, items, dropped):
    """--reuse-tail-shards: source shards 2..M are symlinked into the output, so each must come through the plan
    unchanged, and the tensor total must stay the source's split.tensors.count (the symlinked headers carry that
    value and the engine refuses a split model whose shard directories do not add up to it)."""
    M = len(paths)
    if M < 2:
        refuse("--reuse-tail-shards: the source is a single file; there is no shard 2 to reuse")
    for k in range(1, M):
        gone = [n for s, n in dropped if s == k]
        if gone:
            refuse(f"--reuse-tail-shards: {gone[0]} in {paths[k].name} is dropped by this cut (--layers / --drop-mtp), "
                   "but the symlinked shard would still hold it")
        for it in items:
            if it.shard == k and it.how != "copy":
                refuse(f"--reuse-tail-shards: {it.name} in {paths[k].name} is changed by the plan ({it.how}); "
                       "that shard cannot be symlinked")
    if not any(it.shard == 0 for it in items):
        refuse("--reuse-tail-shards: no tensor is left for shard 1")
    total = len(items)
    src_total = files[0].metadata.get("split.tensors.count")
    if src_total is not None and total != src_total:
        refuse(f"--reuse-tail-shards: the cut holds {total} tensors but the source's split.tensors.count is {src_total}; "
               "the symlinked shards declare the source count, which the engine checks against the directories. "
               "Use a cut that keeps every tensor (no --drop-mtp, no --layers), or drop the option")
    return {"M": M, "total": total, "targets": [os.path.realpath(p) for p in paths[1:]]}


def tail_outputs(out_path: pathlib.Path, M: int):
    """Names of output shards 2..M for --out ...-00001-of-0000M.gguf (refused otherwise, naming the expected name)."""
    want = "-00001-of-%05d.gguf" % M
    if not out_path.name.endswith(want):
        refuse(f"--reuse-tail-shards: --out must end in {want} (the source has {M} shards), e.g. NAME{want}; "
               f"got {out_path.name}")
    stem = out_path.name[:-len(want)]
    return [out_path.with_name(stem + "-%05d-of-%05d.gguf" % (k, M)) for k in range(2, M + 1)]


def plan_metadata(md, types, c: Cfg, args, argv_text, sources, split=None):
    """New metadata dict {key: (type label, value)} and the list of human-readable changes.
    split: None for one output file; (M, total) for shard 1 of an M-shard output with `total` tensors."""
    P = c.P
    new = {}
    changes = []

    def setv(k, v):
        old = md.get(k)
        new[k] = (types[k], v)
        if old != v:
            changes.append(f"{k}: {fmt(old)} -> {fmt(v)}")

    def fmt(v):
        if isinstance(v, list):
            return f"array[{len(v)}]"
        return repr(v)

    for k in md:
        if k in SPLIT_KEYS:
            if split is None:
                changes.append(f"{k}: removed (single output file)")
            continue
        v = md[k]
        if k == P + "block_count":
            setv(k, c.new_block_count)
        elif k == P + "expert_count":
            setv(k, c.E)
        elif k == P + "expert_used_count":
            setv(k, c.K)
        elif k == P + "expert_feed_forward_length":
            setv(k, c.F)
        elif k == P + "expert_shared_feed_forward_length":
            setv(k, c.F)
        elif k == P + "nextn_predict_layers":
            setv(k, c.new_nextn)
        elif k == P + "ple.layers":
            setv(k, [i for i in v if i < c.kept_trunk])
        elif isinstance(v, list) and types[k].startswith("array:") and len(v) == c.n_block:
            setv(k, [v[i] for i in c.keep_blocks])
            changes.append(f"  (per-layer array cut to the kept blocks: {k})")
        else:
            new[k] = (types[k], v)
    if split is not None:
        M, total = split
        new["split.no"] = ("u32", 0)
        new["split.count"] = ("u32", M)
        new["split.tensors.count"] = ("u32", total)
        changes.append(f"split output: shard 1 of {M}; split.no 0, split.count {M}, split.tensors.count {total}")
    new["geo_cut.source"] = ("string", ", ".join(sources))
    new["geo_cut.args"] = ("string", argv_text)
    changes.append("geo_cut.source, geo_cut.args: added")
    return new, changes


# ------------------------------------------------------------------ output path
def check_out(out: str, root: str) -> pathlib.Path:
    p = os.path.abspath(out)
    rroot = os.path.realpath(root)
    full = os.path.join(os.path.realpath(os.path.dirname(p)), os.path.basename(p))
    if not full.startswith(rroot + os.sep):
        refuse(f"--out must be under {root} (got {full})")
    if not full.endswith(".gguf"):
        refuse("--out must end in .gguf")
    if os.path.lexists(full):
        refuse(f"--out already exists, refusing to overwrite: {full}")
    return pathlib.Path(full)


# ------------------------------------------------------------------ main
def build(args, argv_text):
    first = pathlib.Path(args.gguf)
    paths, files = open_shards(first)
    g0 = files[0]
    md, types = g0.metadata, g0.meta_types
    if not isinstance(md.get("general.architecture"), str):
        refuse("no general.architecture in shard 1")
    P = md["general.architecture"] + "."
    for k in ("block_count", "expert_count", "expert_used_count", "expert_feed_forward_length",
              "expert_shared_feed_forward_length", "embedding_length"):
        if P + k not in md:
            refuse(f"missing metadata {P + k}")
    n_block = md[P + "block_count"]
    nextn = md.get(P + "nextn_predict_layers", 0)
    trunk = n_block - nextn
    if trunk < 1:
        refuse("no trunk blocks")
    if args.layers is not None:
        fai = md.get(P + "full_attention_interval")
        if fai is None:
            refuse("--layers needs full_attention_interval in the metadata")
        if not 1 <= args.layers <= trunk:
            refuse(f"--layers must be 1..{trunk}, got {args.layers}")
        if args.layers % fai:
            refuse(f"--layers {args.layers} is not a multiple of full_attention_interval {fai}")
        kept_trunk = args.layers
    else:
        kept_trunk = trunk
    drop_mtp = args.drop_mtp or args.layers is not None
    mtp_kept = nextn > 0 and not drop_mtp
    keep_blocks = list(range(kept_trunk)) + (list(range(trunk, n_block)) if mtp_kept else [])
    c = Cfg(md, types, args, n_block, trunk, nextn, keep_blocks, kept_trunk)
    if not 1 <= c.E <= c.n_exp:
        refuse(f"--experts must be 1..{c.n_exp} (padding experts is not supported), got {c.E}")
    if not 1 <= c.K <= c.E or c.K > 64:
        refuse(f"--top-k must be 1..min(experts, 64), got {c.K} with {c.E} experts")
    if c.F < 1:
        refuse("--ffn must be at least 1")
    align = md.get("general.alignment", 32)
    items, dropped = plan_all(paths, files, c)
    reuse = None
    split = None
    if args.reuse_tail_shards:
        reuse = check_reuse(paths, files, items, dropped)
        split = (reuse["M"], reuse["total"])
    meta, changes = plan_metadata(md, types, c, args, argv_text, [p.name for p in paths], split)
    return c, items, dropped, meta, changes, align, paths, files, reuse


def print_plan(c, items, dropped, changes, total, header_len):
    print(f"layers: kept trunk {c.kept_trunk} of {c.trunk}; MTP block {'kept' if c.mtp_kept else 'dropped'}; "
          f"block_count {c.n_block} -> {c.new_block_count}; nextn {c.nextn} -> {c.new_nextn}")
    print(f"experts {c.n_exp} -> {c.E}, top-k {c.n_used} -> {c.K}, expert ffn {c.ff} -> {c.F}, "
          f"shared ffn {c.ffsh} -> {c.F}")
    print(f"output tensors: {len(items)} (dropped {len(dropped)} source tensors)")
    for it in items:
        print("  %-42s shape=%-18s type=%-7s bytes=%-14d %s" % (
            it.name, "[" + ", ".join(str(d) for d in it.shape) + "]", it.type_name, it.nbytes, it.how))
    print("metadata changes:")
    for line in changes:
        print("  " + line)
    print(f"header bytes: {header_len}")
    print(f"total output size: {total} bytes ({total / 2**30:.3f} GiB)")


def main(argv=None, out_root: str = OUT_ROOT) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="shard 1 of the source model (siblings are found by name)")
    ap.add_argument("--out", help=f"output .gguf under {OUT_ROOT} (not needed with --dry-run)")
    ap.add_argument("--experts", type=int, help="keep experts 0..E-1")
    ap.add_argument("--top-k", type=int, help="expert_used_count")
    ap.add_argument("--ffn", type=int, help="routed and shared expert FFN width F (pad with zeros if larger)")
    ap.add_argument("--layers", type=int, help="keep trunk layers 0..L-1 (multiple of full_attention_interval)")
    ap.add_argument("--drop-mtp", action="store_true", help="drop the nextn (MTP) block")
    ap.add_argument("--dry-run", action="store_true", help="print the plan; write nothing")
    ap.add_argument("--reuse-tail-shards", action="store_true",
                    help="write a split model: shard 1 = the cut (--out must end in -00001-of-0000M.gguf) and shards "
                         "2..M are symlinks to the source's shards, which must be copied unchanged by the plan")
    args = ap.parse_args(argv)
    # geo_cut.args records the recipe, not the run: --out and --dry-run do not change the content
    raw = list(sys.argv[1:] if argv is None else argv)
    recipe = []
    skip = False
    for tok in raw:
        if skip:
            skip = False
        elif tok == "--out":
            skip = True
        elif tok != "--dry-run":
            recipe.append(tok)
    argv_text = " ".join(recipe)
    try:
        out_path = None
        if not args.dry_run:
            if not args.out:
                refuse("--out is required (or use --dry-run)")
            out_path = check_out(args.out, out_root)
        elif args.out:
            out_path = check_out(args.out, out_root)
        c, items, dropped, meta, changes, align, paths, files, reuse = build(args, argv_text)
        tails = []
        if reuse is not None and args.out:
            tails = tail_outputs(out_path, reuse["M"])
            for t in tails:
                if os.path.lexists(t):
                    refuse(f"{t} already exists, refusing to overwrite")
        # with --reuse-tail-shards only shard 1's tensors are written; shards 2..M are symlinks
        own = [it for it in items if reuse is None or it.shard == 0]

        # the writer's header is built from the same metadata and directory the file will have
        w = W.GGUFWriter(alignment=align)
        for k, (t, v) in meta.items():
            w.metadata[k] = (t, v)
        for it in own:
            w.add_raw(it.name, it.shape, it.type_name, it.stream)
        header_len = len(w.header_bytes())
        total = header_len
        for it in own:
            total += it.nbytes + (-it.nbytes) % align
        print_plan(c, items, dropped, changes, total, header_len)
        if reuse is not None:
            print(f"split output: shard 1 holds {len(own)} of {len(items)} tensors; shards 2..{reuse['M']} are "
                  f"symlinks to the source (not written):")
            for k, tgt in enumerate(reuse["targets"], start=2):
                print(f"  {k}: {tgt} ({os.path.getsize(tgt)} bytes, reused)")

        if args.dry_run:
            print("dry run: nothing written")
            return 0

        partial = out_path.with_name(out_path.name + ".partial")
        if os.path.lexists(partial):
            refuse(f"{partial} exists (an earlier run stopped?); remove it by hand, refusing to guess")
        os.makedirs(out_path.parent, exist_ok=True)
        try:
            w.write(partial)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        size = partial.stat().st_size
        if size != total:
            refuse(f"wrote {size} bytes, planned {total}")
        back = G.GGUFFile(partial)
        if len(back.tensors) != len(own) or back.metadata.get(c.P + "block_count") != c.new_block_count:
            refuse("the written file does not re-read as planned")
        os.link(partial, out_path)          # fails if the output appeared meanwhile: no silent overwrite
        partial.unlink()
        if reuse is None:
            print(f"wrote {out_path} ({size} bytes); re-read OK: {len(back.tensors)} tensors")
            return 0

        made = [out_path]
        try:
            for t, tgt in zip(tails, reuse["targets"]):
                os.symlink(tgt, t)          # the source shard itself: its own header and offsets
                made.append(t)
            opened_paths, opened = open_shards(out_path)   # the engine's split checks, on the output as written
            n_all = sum(len(g.tensors) for g in opened)
            if n_all != len(items):
                refuse(f"the output shards hold {n_all} tensors, planned {len(items)}")
        except BaseException as e:
            for f in reversed(made):
                f.unlink(missing_ok=True)
            if isinstance(e, CutError):
                raise
            refuse(f"the split output does not open as a model ({e}); removed it")
        print(f"wrote {out_path} ({size} bytes) and symlinks {', '.join(t.name for t in tails)}; "
              f"split re-read OK: {n_all} tensors in {reuse['M']} shards")
        return 0
    except CutError as e:
        print(f"geo_cut: refused: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
