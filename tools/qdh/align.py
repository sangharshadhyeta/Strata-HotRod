#!/usr/bin/env python3
"""QDH phase 2, step 1 (correspondence): which host layer's MoE input corresponds to which donor layer's, and the maps.
(host and donor: any two models of the family; widths, layer and expert counts come from the files and the GGUF.)

Inputs are two recordings of the same token sequences in the RTR2 router-trace layout that the engine writes with
STRATA_ROUTER_TRACE=<file> STRATA_ROUTER_TRACE_PREFILL=1 (see tools/predictor/trace_reader.py and SPEC-qdh-phase2.md):
for every MoE layer and prompt chunk, per sampled token: i32 pos | i32 token id | u16[H] bf16 MoE input | i16[k] routed ids.
Both sides are written by the same layout; the width is read from the GGUF or from the record chain (infer_width), k from the records.

What it does
  1. reads both files; pairs requests by their token sequences (voting on (pos, token) keys, so request numbers may differ);
  2. keeps the (request, pos) rows present in every layer of both files (the same tokens on both sides, by construction);
  3. splits by prompt group: train (with a validation tail for the ridge penalty) and test (held out, whole groups).  A group is
     the prompt (both models' replies to one prompt, from the --kinds sidecar of record_pair.py) or one repo slice.  Default
     --split hash: each group's key is a sha256 of its name salted by --split-seed; the groups of each kind are ordered by key and
     cut by the same shares, so every kind is split in the same proportions, and every request takes its group's split (a prompt
     is never in train for one reply and in test for the other).  Without a sidecar each request is its own group.
     --split order: the old consecutive blocks by request number (kept for comparison; it does not respect the groups);
  4. coarse scan: every host layer x every donor layer, ridge on a per-layer PCA (--coarse-pca dims), score = mean held-out R^2
     of the two directions; every pair is one streamed statistics pass over the coordinates;
  5. refine the best coarse partner of every host layer (--top N: only the first N) with a reduced-rank ridge in both directions
     (host -> donor and donor -> host).  Candidates: PCA ranks 64/128/256/512 and the full width, times a lambda grid; the pair
     with the best VALIDATION R^2 is kept, and its held-out R^2 is reported.  The map is written full width (V_r B_r), so the
     six .npy per pair keep their shape and the predict rule (X - in_mean) @ W + out_mean;
  6. reports held-out R^2 (variance-weighted), mean cosine and relative error, and a null floor (the same fit with the
     target rows shuffled, its own rank chosen the same way); writes report.json, summary.md (one page: the table and the
     verdict per host layer) and the map matrices (.npy) under --out.

Usage
  align.py --a REC_HOST --b REC_DONOR --out DIR [--top 0] [--coarse-pca 128] [--factor-rank R] [--chunk 4096]
                [--split hash|order] [--kinds REPLAY.kinds.jsonl] [--split-seed 0]
  align.py pairs --a REC_HOST --b REC_DONOR [--a-gguf GLOB --b-gguf GLOB | --a-h W --b-h W] [--out FILE.json]
  align.py decode-vs-prompt --trace DECODE_TRACE --replay PROMPT_REC [--h W | --gguf GLOB] [--max-windows 64] [--out FILE.json]
  align.py --selftest [--out DIR]          synthetic recordings with a planted layer correspondence and linear maps

numpy only, CPU.  Run with:  /home/Projects/hotrod/Strata/.venv/bin/python tools/qdh/align.py ...
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import struct
import sys
import time
from collections import Counter, defaultdict

import numpy as np

print = functools.partial(print, flush=True)   # progress is read from a log file while it runs
HERE = os.path.dirname(os.path.abspath(__file__))

MARK_TOKENS, MARK_REQUEST, MARK_PREFILL = 0xFFFF, 0xFFFE, 0xFFFD
MARK_MIXPART, MARK_ATTNW = 0xFFFC, 0xFFF9     # trace_reader.py docstring: MIXPART and ATTNW records, both skipped by size here
KEY = 1 << 24          # pos < 16M: key = request * KEY + pos
LAMBDAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)   # ridge penalty, relative to the mean eigenvalue of the fitted subspace
RANKS = (64, 128, 256, 512)   # reduced-rank candidates (PCA subspace of the input); the full width is always a candidate too
VERDICT_BAR, NULL_BAR = 0.5, 0.05   # the M1 bar of docs/METHOD-qdh-phase2.md: held-out R2 >= 0.5 both ways, null < 0.05


# ---------------------------------------------------------------- reading the RTR2 layout
def read_rtr2(path: str, H: int, keep=None) -> dict:
    """{layer: {'req','pos','tok' (int64 [n]), 'chunks' [(file offset, rows, k)]}}, plus 'k', 'path' and 'H'.  The MoE inputs stay
    in the file: x_of(rec, layer) loads one layer (about 90 MB for 17K rows), so 88 layers never sit in memory together.
    Decode records and token records are skipped by their size; a record cut by the end of the file ends the read.
    keep: an optional set of layer numbers - only those layers' records are kept (the rest are skipped by size, never loaded)."""
    buf = np.memmap(path, dtype=np.uint8, mode="r")
    if bytes(buf[:4]) != b"RTR2":
        raise ValueError("%s: not an RTR2 router trace (magic %r); both recordings must be RTR2" % (path, bytes(buf[:4])))
    size, off, request = len(buf), 4, 0
    parts = defaultdict(lambda: {"req": [], "pos": [], "tok": [], "chunks": []})
    ks = Counter()
    while off + 8 <= size:
        marker = struct.unpack_from("<H", buf, off + 4)[0]
        if marker == MARK_REQUEST:
            request = struct.unpack_from("<I", buf, off)[0]
            off += 12
        elif marker == MARK_PREFILL:
            req, _, layer, n, k, _ = struct.unpack_from("<IHHHBB", buf, off)
            dt = np.dtype([("pos", "<i4"), ("tok", "<i4"), ("x", "<u2", (H,)), ("ids", "<i2", (k,))])
            if off + 12 + n * dt.itemsize > size:
                break
            rows = np.ndarray((n,), dtype=dt, buffer=buf, offset=off + 12)   # a view of the mapped file: only pos / tok are copied
            p = parts[layer]
            p["req"].append(np.full(n, req, np.int64))
            p["pos"].append(rows["pos"].astype(np.int64))
            p["tok"].append(rows["tok"].astype(np.int64))
            p["chunks"].append((off + 12, n, k))
            ks[k] += 1
            off += 12 + n * dt.itemsize
        elif marker == MARK_TOKENS:
            off += 8 + 4 * int(buf[off + 6])
        elif marker == MARK_MIXPART:   # u32 request | u16 0xFFFC | u16 layer | u16 n_tok | 2 bytes; per token i32 pos | i32 tok | u16[H]
            n = struct.unpack_from("<H", buf, off + 8)[0]
            off += 12 + n * (8 + 2 * H)
        elif marker == MARK_ATTNW:     # u32 request | u16 0xFFF9 | u16 layer | u16 n_tok | u16 M; per token i32 pos | i32 tok | f32[M]
            n, mw = struct.unpack_from("<HH", buf, off + 8)
            off += 12 + n * (8 + 4 * mw)
        elif marker >= 0xFFF0:         # the other reserved markers (GRAD 0xFFFA/0xFFFB, ...) have sizes this reader does not know
            raise ValueError("%s: unknown record marker 0x%04X at byte %d (align.py reads RTR2 request, prefill, tokens, mixpart, attnw "
                             "and decode records)" % (path, marker, off))
        else:   # a decode record: u32 step | u16 layer | u8 n_tok | u8 k | per token u16[H] + i16[k]
            nt, k = int(buf[off + 6]), int(buf[off + 7])
            off += 8 + nt * (2 * H + 2 * k)
    if keep is not None:
        for layer in list(parts):
            if layer not in keep:
                del parts[layer]
    if not parts:
        raise ValueError("%s: no prefill records (was STRATA_ROUTER_TRACE_PREFILL=1 set?)" % path)
    out = {}
    for layer, p in parts.items():
        out[layer] = {"req": np.concatenate(p["req"]), "pos": np.concatenate(p["pos"]),
                      "tok": np.concatenate(p["tok"]), "chunks": p["chunks"]}
    out["k"] = ks.most_common(1)[0][0]
    out["path"], out["H"] = path, H
    return out


def x_of(rec: dict, layer: int, idx: np.ndarray) -> np.ndarray:
    """float32 [len(idx), H]: the layer's MoE inputs at rows idx (the order of rec[layer]['req'])."""
    H = rec["H"]
    buf = np.memmap(rec["path"], dtype=np.uint8, mode="r")
    n_all = sum(n for _, n, _ in rec[layer]["chunks"])
    u = np.empty((n_all, H), np.uint16)
    at = 0
    for off, n, k in rec[layer]["chunks"]:
        dt = np.dtype([("pos", "<i4"), ("tok", "<i4"), ("x", "<u2", (H,)), ("ids", "<i2", (k,))])
        u[at:at + n] = np.ndarray((n,), dtype=dt, buffer=buf, offset=off)["x"]
        at += n
    return bf16_to_f32(u[idx])


def ids_of(rec: dict, layer: int, idx: np.ndarray) -> np.ndarray:
    """int64 [len(idx), k]: the routed expert ids the engine picked for the layer at rows idx (same row order as x_of)."""
    H = rec["H"]
    buf = np.memmap(rec["path"], dtype=np.uint8, mode="r")
    n_all = sum(n for _, n, _ in rec[layer]["chunks"])
    ks = {k for _, _, k in rec[layer]["chunks"]}
    if len(ks) != 1:
        raise ValueError("layer %d has records of different k: %s" % (layer, sorted(ks)))
    k = ks.pop()
    u = np.empty((n_all, k), np.int64)
    at = 0
    for off, n, _ in rec[layer]["chunks"]:
        dt = np.dtype([("pos", "<i4"), ("tok", "<i4"), ("x", "<u2", (H,)), ("ids", "<i2", (k,))])
        u[at:at + n] = np.ndarray((n,), dtype=dt, buffer=buf, offset=off)["ids"]
        at += n
    return u[idx]


def gather(rec: dict, layer: int, idx: np.ndarray, field: str = "x") -> np.ndarray:
    """Rows idx (in the layer's own row order) of one field ('x' uint16 [n, H] bf16, 'ids' int16 [n, k], 'tok' int64 [n]) read
    chunk by chunk from the mapped file: memory is the answer, not the layer.  Rows may come in any order."""
    H = rec["H"]
    idx = np.asarray(idx, np.int64)
    buf = np.memmap(rec["path"], dtype=np.uint8, mode="r")
    chunks = rec[layer]["chunks"]
    if field == "x":
        out = np.empty((len(idx), H), np.uint16)
    elif field == "ids":
        k = chunks[0][2]
        out = np.empty((len(idx), k), np.int16)
    elif field == "tok":
        out = np.empty(len(idx), np.int64)
    else:
        raise ValueError(field)
    base = 0
    for off, n, k in chunks:
        sel = np.flatnonzero((idx >= base) & (idx < base + n))
        if sel.size:
            dt = np.dtype([("pos", "<i4"), ("tok", "<i4"), ("x", "<u2", (H,)), ("ids", "<i2", (k,))])
            view = np.ndarray((n,), dtype=dt, buffer=buf, offset=off)
            out[sel] = view[field][idx[sel] - base] if field != "tok" else view["tok"][idx[sel] - base]
        base += n
    return out


def iter_x(rec: dict, layer: int, idx: np.ndarray, chunk: int):
    """Yields (start, float32 [m, H]) blocks of the layer's MoE inputs at rows idx, `chunk` rows at a time (streaming)."""
    for s in range(0, len(idx), chunk):
        yield s, bf16_to_f32(gather(rec, layer, idx[s:s + chunk], "x"))


def bf16_to_f32(u: np.ndarray) -> np.ndarray:
    return (u.astype(np.uint32) << 16).view(np.float32)


# ---------------------------------------------------------------- widths and model shape from the files (no literal sizes)
SANE_LAYER, SANE_K = 1 << 12, 1 << 6      # format sanity bounds for the record walk (not model sizes)


def _chain_len(buf, H: int, max_records: int) -> int:
    """How many of the first records of an RTR2 file parse, read with width H, and end exactly on the next record's header
    (up to max_records; reaching the end of the file exactly counts as parsed).  The walk stops at the first record that does not
    parse: a wrong width breaks the chain within a few records."""
    size, off, n_ok = len(buf), 4, 0
    while n_ok < max_records:
        if off == size:
            break
        if off + 8 > size:
            break
        marker = struct.unpack_from("<H", buf, off + 4)[0]
        if marker == MARK_REQUEST:
            step = 12
        elif marker == MARK_PREFILL:
            if off + 12 > size:
                break
            n, k, layer = struct.unpack_from("<H", buf, off + 8)[0], int(buf[off + 10]), struct.unpack_from("<H", buf, off + 6)[0]
            if n < 1 or not (1 <= k <= SANE_K) or layer >= SANE_LAYER:
                break
            step = 12 + n * (8 + 2 * H + 2 * k)
        elif marker == MARK_TOKENS:
            step = 8 + 4 * int(buf[off + 6])
        else:                                                       # a decode record: step | layer | n_tok | k
            nt, k, layer = int(buf[off + 6]), int(buf[off + 7]), marker
            if nt < 1 or not (1 <= k <= SANE_K) or layer >= SANE_LAYER:
                break
            step = 8 + nt * (2 * H + 2 * k)
        if off + step > size:
            break
        off += step
        n_ok += 1
    return n_ok


def infer_width(path: str, max_records: int = 8, lo: int = 16, hi: int = 1 << 14) -> int:
    """The model width of an RTR2 recording, from its record chain alone: the one H whose chain parses the longest (at least
    four records, and no other H as long).  Raises when that is not unique (then give the width, or --a-gguf)."""
    buf = np.memmap(path, dtype=np.uint8, mode="r")
    if bytes(buf[:4]) != b"RTR2":
        raise ValueError("%s: not an RTR2 recording" % path)
    lens = {H: _chain_len(buf, H, max_records) for H in range(lo, hi + 1)}
    best = max(lens.values())
    hits = [H for H, n in lens.items() if n == best]
    if best < min(max_records, 4) or len(hits) != 1:
        raise ValueError("%s: width not inferred from the records (best chains %s); give the width or the GGUF" % (
            path, hits[:6]))
    return hits[0]


def model_info(gguf_glob: str) -> dict:
    """Shape and routing of a model from its GGUF headers (no tensor data): architecture, n_embd (also checked against the router
    tensor), n_layer (block_count minus the draft head's nextn layers), n_expert, n_expert_used, the gating function (softmax or
    sigmoid, from expert_gating_func), expert_weights_norm and expert_weights_scale, shared-expert and expert-bias presence.
    A key missing from the metadata is reported as 'default' with the value the engine's arithmetic uses (softmax over the picks,
    normalised, scale 1)."""
    import glob
    sys.path.insert(0, os.path.join(HERE, ".."))
    import gguf_reader
    files = sorted(glob.glob(gguf_glob))
    if not files:
        raise SystemExit("no GGUF files match %s" % gguf_glob)
    first = gguf_reader.GGUFFile(files[0])
    md = first.metadata
    arch = str(md["general.architecture"])
    p = arch + "."
    src = {}

    def get(key, default):
        if p + key in md:
            src[key] = "metadata"
            return md[p + key]
        src[key] = "default"
        return default
    names, router_shape = set(), None
    for f in files:
        for t in gguf_reader.GGUFFile(f).tensors:
            names.add(t.name)
            if t.name.endswith(".ffn_gate_inp.weight") and router_shape is None:
                router_shape = list(t.shape)
    n_embd = int(md[p + "embedding_length"])
    if router_shape is not None and router_shape[0] != n_embd:
        raise SystemExit("%s: embedding_length %d but the router tensor has input width %d" % (gguf_glob, n_embd, router_shape[0]))
    nextn = int(get("nextn_predict_layers", 0))
    func_id = get("expert_gating_func", None)
    gating = {1: "softmax", 2: "sigmoid"}.get(int(func_id), "softmax") if func_id is not None else "softmax"
    if func_id is None:
        src["expert_gating_func"] = "default"
    return {"arch": arch, "n_embd": n_embd, "n_layer": int(md[p + "block_count"]) - nextn,
            "n_expert": int(get("expert_count", router_shape[1] if router_shape else 0)),
            "n_expert_used": int(get("expert_used_count", 0)),
            "gating": gating, "norm_w": bool(get("expert_weights_norm", True)),
            "scale": float(get("expert_weights_scale", 1.0)),
            "shared_expert": any("ffn_gate_shexp" in n for n in names),
            "expert_bias": any("exp_probs_b" in n for n in names), "source": src}


def layers_of(rec: dict) -> list:
    return sorted(k for k in rec if isinstance(k, int))


def request_seqs(rec: dict) -> dict:
    seqs = defaultdict(dict)
    for l in layers_of(rec):
        d = rec[l]
        for r, p, t in zip(d["req"].tolist(), d["pos"].tolist(), d["tok"].tolist()):
            seqs[r].setdefault(p, t)
    return dict(seqs)


def match_requests(seqA: dict, seqB: dict, min_shared: int = 4) -> dict:
    """{reqB: reqA}: the request of B that shares the most (pos, token) keys with an A request, provided they agree everywhere
    they overlap.  Identical prompts sent twice are ambiguous and are left out (reported by the caller)."""
    index = defaultdict(list)
    for ra, d in seqA.items():
        for pt in d.items():
            index[pt].append(ra)
    out, ambiguous = {}, 0
    for rb, d in seqB.items():
        votes = Counter()
        for pt in d.items():
            votes.update(index.get(pt, ()))
        if not votes:
            continue
        top = votes.most_common(2)
        if len(top) > 1 and top[1][1] == top[0][1]:
            ambiguous += 1
            continue
        ra = top[0][0]
        shared = [p for p in d if p in seqA[ra]]
        if len(shared) >= min_shared and all(seqA[ra][p] == d[p] for p in shared):
            out[rb] = ra
    return {"map": out, "ambiguous": ambiguous, "unmatched_b": len(seqB) - len(out) - ambiguous}


def align_requests(seqA: dict, seqB: dict, min_shared: int = 4) -> dict:
    """Pairs requests and their positions by token content.  The two models wrap the same text in different chat templates, so
    the same token sits at a different position on each side: positions cannot be compared directly.  A request of B goes
    to the A request it shares the most token ids with (counted with multiplicity; a tie is ambiguous and left out); the two
    token sequences are then aligned by their longest common runs (difflib, id equality only), and only positions inside
    a common run are paired.  Returns {'map': {reqB: reqA}, 'pos': {reqB: {posB: posA}}, 'ambiguous', 'unmatched_b'}."""
    import difflib
    cntA = {ra: Counter(d.values()) for ra, d in seqA.items()}
    out, posmap, ambiguous = {}, {}, 0
    for rb, d in seqB.items():
        cb = Counter(d.values())
        scored = sorted(((sum((cb & ca).values()), ra) for ra, ca in cntA.items()), reverse=True)
        if not scored or scored[0][0] < min_shared:
            continue
        if len(scored) > 1 and scored[1][0] == scored[0][0]:
            ambiguous += 1
            continue
        ra = scored[0][1]
        pa, pb = sorted(seqA[ra]), sorted(d)
        ta, tb = [seqA[ra][x] for x in pa], [d[x] for x in pb]
        sm = difflib.SequenceMatcher(None, tb, ta, autojunk=False)
        pm = {}
        for blk in sm.get_matching_blocks():
            for i in range(blk.size):
                pm[pb[blk.a + i]] = pa[blk.b + i]
        if len(pm) >= min_shared:
            out[rb] = ra
            posmap[rb] = pm
    return {"map": out, "pos": posmap, "ambiguous": ambiguous, "unmatched_b": len(seqB) - len(out) - ambiguous}


def paired_rows(recA: dict, recB: dict, b2a: dict, posmap: dict):
    """Rows present in every layer of both recordings, in one order: returns (layers A, layers B) lists of index arrays
    (one per layer, identical key order) and the sorted common keys (the A side's request * KEY + position)."""
    def keys(rec, translate):
        out = {}
        for l in layers_of(rec):
            r = rec[l]["req"]
            if translate is not None:
                key = np.array([b2a[x] * KEY + posmap[x][q] if (x in b2a and q in posmap[x]) else -1
                                for x, q in zip(r.tolist(), rec[l]["pos"].tolist())], np.int64)
            else:
                key = r * KEY + rec[l]["pos"]
            out[l] = key
        return out
    ka = keys(recA, None)
    kb = keys(recB, b2a)
    common = None
    for k in list(ka.values()) + list(kb.values()):
        u = np.unique(k[k >= 0])
        common = u if common is None else np.intersect1d(common, u, assume_unique=True)
    idxA, idxB = {}, {}
    for l, k in ka.items():
        order = np.argsort(k, kind="stable")
        pos = np.searchsorted(k[order], common)
        idxA[l] = order[pos]
    for l, k in kb.items():
        order = np.argsort(k, kind="stable")
        pos = np.searchsorted(k[order], common)
        idxB[l] = order[pos]
    return idxA, idxB, common


def pair_recordings(recA: dict, recB: dict, min_requests: int = 4):
    """Requests and rows of two recordings that hold the same tokens: (match info, idxA, idxB, common keys).  idxA[l] / idxB[l] index
    the rows of each layer in the common order, so x_of(recA, l, idxA[l]) and x_of(recB, m, idxB[m]) are the same tokens."""
    seqA, seqB = request_seqs(recA), request_seqs(recB)
    m = align_requests(seqA, seqB)
    b2a = m["map"]
    dup = len(b2a) - len(set(b2a.values()))
    if dup:
        # two donor requests (near-identical prompts) can vote for the same host request; their rows merge under that
        # host request's key, which is fine for the row pairing, so keep both matches
        print("note: %d donor request(s) share a host request (kept; rows merge under the host request)" % dup)
    if len(b2a) < min_requests:
        raise SystemExit("only %d requests matched between the two recordings (need %d); same prompts on both?" % (len(b2a), min_requests))
    idxA, idxB, common = paired_rows(recA, recB, b2a, m["pos"])
    return m, idxA, idxB, common


# ---------------------------------------------------------------- the fits
def split_requests(reqs_sorted: list, test_frac: float, val_frac: float):
    n = len(reqs_sorted)
    n_test = max(1, int(math.ceil(test_frac * n)))
    test = reqs_sorted[n - n_test:]
    train_all = reqs_sorted[:n - n_test]
    n_val = max(1, int(math.ceil(val_frac * len(train_all)))) if len(train_all) > 1 else 0
    val = train_all[len(train_all) - n_val:] if n_val else []
    train = train_all[:len(train_all) - n_val] if n_val else train_all
    return set(train), set(val), set(test)


def read_sidecar(path: str):
    """(kinds, groups): {request number: kind} and {request number: prompt group} from a kind sidecar (record_pair.py kinds /
    replay-build): one JSON line per request.  An older sidecar without the group field gives groups = {} (each request its own)."""
    kinds, groups = {}, {}
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                row = json.loads(ln)
                kinds[int(row["request"])] = str(row["kind"])
                if "group" in row:
                    groups[int(row["request"])] = str(row["group"])
    return kinds, groups


def group_map(reqs: list, groups: dict) -> dict:
    """{request: group key}.  A request without a group (no sidecar group field) is a group of its own."""
    return {r: groups.get(r, "req:%d" % r) for r in reqs}


def group_hash(group: str, seed: int = 0) -> int:
    """The stable cut key of a group: 64 bits of the sha256 of its name, salted by the split seed."""
    h = hashlib.sha256(b"qdh-split-group-v1:%d:" % seed + group.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


def split_stratified(reqs: list, group_of: dict, kinds: dict, test_frac: float, val_frac: float, seed: int = 0):
    """Split by prompt group, stratified by kind: the groups of each kind are ordered by group_hash (ties by name) and cut with
    split_requests' shares (last share test, next validation, rest train); every request takes the split of its group, so a group
    is never in two splits.  A request without a kind (or with no kinds given) is in the stratum 'unknown'.  Returns (train, val,
    test) as sets of request numbers."""
    kind_of_group = {}
    for r in reqs:
        g, k = group_of[r], kinds.get(r, "unknown")
        if kind_of_group.setdefault(g, k) != k:
            raise ValueError("group %r has requests of two kinds (%r, %r)" % (g, kind_of_group[g], k))
    by_kind = {}
    for g, k in kind_of_group.items():
        by_kind.setdefault(k, []).append(g)
    split_of = {}
    for kind in sorted(by_kind):
        ordered = sorted(by_kind[kind], key=lambda g: (group_hash(g, seed), g))
        for code, gs in zip(("train", "val", "test"), split_requests(ordered, test_frac, val_frac)):
            for g in gs:
                split_of[g] = code
    out = {"train": set(), "val": set(), "test": set()}
    for r in reqs:
        out[split_of[group_of[r]]].add(r)
    return out["train"], out["val"], out["test"]


def r2(Y: np.ndarray, P: np.ndarray) -> float:
    sse = float(((Y - P) ** 2).sum())
    sst = float(((Y - Y.mean(0)) ** 2).sum())
    return 1.0 - sse / sst if sst > 0 else float("nan")


def cosine(Y: np.ndarray, P: np.ndarray) -> float:
    num = (Y * P).sum(1)
    den = np.linalg.norm(Y, axis=1) * np.linalg.norm(P, axis=1) + 1e-12
    return float((num / den).mean())


def rel_err(Y: np.ndarray, P: np.ndarray) -> float:
    return float(np.linalg.norm(Y - P) / (np.linalg.norm(Y) + 1e-12))


class Gram:
    """Centred normal equations of one training set: X^T X, X^T Y and the means (solved per penalty)."""

    def __init__(self, X: np.ndarray, Y: np.ndarray):
        self.mx, self.my = X.mean(0), Y.mean(0)
        Xc, Yc = X - self.mx, Y - self.my
        self.G = Xc.T @ Xc
        self.C = Xc.T @ Yc
        self.s = float(np.trace(self.G) / self.G.shape[0]) + 1e-12

    def solve(self, lam: float) -> np.ndarray:
        d = self.G.shape[0]
        return np.linalg.solve(self.G + (lam * self.s) * np.eye(d), self.C)

    def predict(self, W: np.ndarray, X: np.ndarray) -> np.ndarray:
        return (X - self.mx) @ W + self.my


def fit_pair(X_tr, Y_tr, X_val, Y_val, X_te, Y_te, Y_tr_null=None) -> dict:
    """Ridge X -> Y: penalty chosen on the validation tail, scored on the held-out requests.  The null floor refits with the
    targets shuffled across rows (the same inputs, no relation)."""
    g = Gram(X_tr, Y_tr)
    best = None
    for lam in LAMBDAS:
        W = g.solve(lam)
        score = r2(Y_val, g.predict(W, X_val)) if len(X_val) else float("nan")
        if best is None or (score == score and score > best[0]):
            best = (score, lam, W)
    score, lam, W = best
    P = g.predict(W, X_te)
    out = {"lambda": lam, "val_r2": score, "test_r2": r2(Y_te, P), "test_cos": cosine(Y_te, P),
           "test_rel_err": rel_err(Y_te, P)}
    if Y_tr_null is not None:
        gn = Gram(X_tr, Y_tr_null)
        Wn = gn.solve(lam)
        out["null_test_r2"] = r2(Y_te, gn.predict(Wn, X_te))
    return out, W, g.mx, g.my


class Spectral:
    """Centred normal equations of one training set, eigen-decomposed once.  With G = V diag(w) V^T (the input's centred covariance)
    the ridge in the rank-r PCA subspace of X is closed form: B_r = (V_r^T C) / (w_r + lam * s_r), C = Xc^T Yc, s_r = mean(w_r)
    (the penalty scale of the subspace; for r = full width it is the mean diagonal of G, as in Gram).  The full-width map is
    W = V_r B_r, so the file written for a reduced-rank fit has the same shape as a full-width one."""

    def __init__(self, X: np.ndarray, Y: np.ndarray):
        self.mx, self.my = X.mean(0), Y.mean(0)
        Xc = X.astype(np.float64) - self.mx
        Yc = Y.astype(np.float64) - self.my
        G = Xc.T @ Xc
        self.C = Xc.T @ Yc
        w, V = np.linalg.eigh(G)
        self.w = np.maximum(w[::-1], 0.0)
        self.V = V[:, ::-1]

    def coef(self, r: int, lam: float) -> np.ndarray:
        wr = self.w[:r]
        s = max(float(wr.mean()), 1e-12)
        return (self.V[:, :r].T @ self.C) / (wr + lam * s)[:, None]          # [r, Hy]


def fit_rr(X_tr, Y_tr, X_val, Y_val, X_te, Y_te, ranks=RANKS, lams=LAMBDAS):
    """Reduced-rank ridge X -> Y.  Candidates: each rank in `ranks` (clipped to the input width) plus the full width, times each
    lambda.  The pair with the best validation R^2 is kept; held-out R^2 is reported for that pair only.  Returns (stats, W, in_mean,
    out_mean) with W full width [Hx, Hy] = V_r B_r, so the caller's files keep their format.  rank_val_r2 is the validation curve."""
    sp = Spectral(X_tr, Y_tr)
    dx = sp.V.shape[0]
    cand = sorted({min(r, dx) for r in ranks} | {dx})
    best, curve = None, {}
    if len(X_val):
        Pv = (X_val - sp.mx).astype(np.float64) @ sp.V          # validation rows in the eigen-coordinates, once
        for r in cand:
            for lam in lams:
                score = r2(Y_val, Pv[:, :r] @ sp.coef(r, lam) + sp.my)
                curve[r] = max(curve.get(r, float("-inf")), score) if score == score else curve.get(r, float("nan"))
                if best is None or (score == score and score > best[0]):
                    best = (score, r, lam)
    else:
        best = (float("nan"), dx, 1e-2)
    score, r, lam = best
    W = (sp.V[:, :r] @ sp.coef(r, lam)).astype(np.float32)
    P = (X_te - sp.mx) @ W + sp.my
    stats = {"rank": int(r), "lambda": lam, "val_r2": score, "test_r2": r2(Y_te, P), "test_cos": cosine(Y_te, P),
             "test_rel_err": rel_err(Y_te, P), "rank_val_r2": {str(k): v for k, v in curve.items()}}
    return stats, W, sp.mx.astype(np.float32), sp.my.astype(np.float32)


def pca_basis(X: np.ndarray, p: int):
    mu = X.mean(0)
    Xc = (X - mu).astype(np.float64)
    if Xc.shape[0] >= Xc.shape[1]:      # the top directions from the d x d covariance (one symmetric eigen-solve; a full SVD of
        w, V = np.linalg.eigh(Xc.T @ Xc)   # one symmetric eigen-solve, not a full SVD of the sample
        V = V[:, ::-1]
    else:
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        V = Vt.T
    p = min(p, V.shape[1])
    return mu, V[:, :p].astype(np.float32)


TR, VA, TE = 0, 1, 2          # the split codes of the rows: train, validation tail of the training requests, held-out requests
CHUNK = 4096                  # rows per streamed block: memory is about CHUNK x (widths) float64 per side, never the whole layer


class PairStats:
    """Sufficient statistics of one pair, per split (train / validation / test), for the ridge in both directions.  The rows are
    shifted by the TRAIN means (mx for the input, my for the target), so the train sums of the shifted rows are zero and the train
    Gram is already centred.  Kept per split: count, sums, X'X, Y'Y, X'Y (full), and the sums of squares of both sides.  Every
    held-out R2 and every penalty choice is then closed form from these (see stream_fit); no row is kept."""

    def __init__(self, dx: int, dy: int, mx, my):
        self.mx, self.my = np.asarray(mx, np.float64), np.asarray(my, np.float64)
        self.n = np.zeros(3)
        self.sx, self.sy = np.zeros((3, dx)), np.zeros((3, dy))
        self.xx, self.yy, self.xy = np.zeros((3, dx, dx)), np.zeros((3, dy, dy)), np.zeros((3, dx, dy))
        self.tx, self.ty = np.zeros(3), np.zeros(3)

    def add(self, X: np.ndarray, Y: np.ndarray, codes: np.ndarray) -> None:
        u = X.astype(np.float64) - self.mx
        v = Y.astype(np.float64) - self.my
        for c in (TR, VA, TE):
            m = codes == c
            if not m.any():
                continue
            uc, vc = u[m], v[m]
            self.n[c] += len(uc)
            self.sx[c] += uc.sum(0)
            self.sy[c] += vc.sum(0)
            self.xx[c] += uc.T @ uc
            self.yy[c] += vc.T @ vc
            self.xy[c] += uc.T @ vc
            self.tx[c] += float((uc * uc).sum())
            self.ty[c] += float((vc * vc).sum())


def stream_means(read, codes: np.ndarray, dim: int, chunk: int = CHUNK) -> np.ndarray:
    """The mean of the training rows of one side, streamed: read(s, e) returns float32 [e - s, dim] rows of the common order."""
    tot, cnt = np.zeros(dim), 0
    tr = codes == TR
    for s in range(0, len(codes), chunk):
        m = tr[s:s + chunk]
        if m.any():
            tot += read(s, min(s + chunk, len(codes)))[m].astype(np.float64).sum(0)
            cnt += int(m.sum())
    return (tot / max(cnt, 1)).astype(np.float64)


def _r2_stats(Qr, Pr, B, tout, sout, n) -> float:
    """R2 of the reduced-rank map B (rows: eigen-directions of the input) on one split, from its statistics:
    SSE = sum||v||^2 - 2 tr(B' Q) + tr(B' P B), SST = sum||v||^2 - ||sum v||^2 / n (v = target minus the train mean)."""
    sse = tout - 2.0 * float(np.sum(B * Qr)) + float(np.sum((Pr @ B) * B))
    sst = tout - float(sout @ sout) / n
    return 1.0 - sse / sst if sst > 0 else float("nan")


def solve_direction(Gin, Cxy, tout, sout, n, ranks, lams, forced_rank: int = 0) -> dict:
    """Reduced-rank ridge from statistics (input side Gin [3, d, d], cross Cxy [3, d, Hy], target sums of squares tout [3],
    target sums sout [3, Hy], counts n [3]).  Candidates: each rank in `ranks` (clipped) plus the full width, times each lambda;
    the pair with the best validation R2 is kept and its test R2 is reported.  The arithmetic is the same as fit_rr's: the
    eigen-directions of the training Gram, B_r = (V_r' C) / (w_r + lam * mean(w_r)), W = V_r B_r.  forced_rank: only that rank."""
    dx = Gin.shape[1]
    w, V = np.linalg.eigh(Gin[TR])
    w, V = np.maximum(w[::-1], 0.0), np.ascontiguousarray(V[:, ::-1])   # contiguous: a reversed view keeps @ off BLAS (hours)
    Ct = V.T @ Cxy[TR]
    cand = [min(forced_rank, dx)] if forced_rank else sorted({min(r, dx) for r in ranks} | {dx})
    has_val = n[VA] > 0
    Pv, Qv = (V.T @ Gin[VA] @ V, V.T @ Cxy[VA]) if has_val else (None, None)
    best, curve = None, {}
    if has_val:
        for r in cand:
            s = max(float(w[:r].mean()), 1e-12)
            for lam in LAMBDAS:
                B = Ct[:r] / (w[:r] + lam * s)[:, None]
                score = _r2_stats(Qv[:r], Pv[:r, :r], B, tout[VA], sout[VA], n[VA])
                curve[r] = max(curve.get(r, float("-inf")), score) if score == score else curve.get(r, float("nan"))
                if best is None or (score == score and score > best[0]):
                    best = (score, r, lam)
    else:
        best = (float("nan"), cand[-1], 1e-2)
    score, r, lam = best
    s = max(float(w[:r].mean()), 1e-12)
    B = Ct[:r] / (w[:r] + lam * s)[:, None]
    Pt, Qt = V.T @ Gin[TE] @ V, V.T @ Cxy[TE]
    test = _r2_stats(Qt[:r], Pt[:r, :r], B, tout[TE], sout[TE], n[TE])
    null_test = 1.0 - tout[TE] / max(tout[TE] - float(sout[TE] @ sout[TE]) / n[TE], 1e-300)   # predicting the train mean
    return {"rank": int(r), "lambda": lam, "val_r2": score, "test_r2": test, "null_test_r2": float(null_test),
            "rank_val_r2": {str(k): v for k, v in curve.items()}, "V_r": V[:, :r].copy(), "B_r": B.copy()}


def stream_fit(read_x, read_y, codes: np.ndarray, dx: int, dy: int, ranks=RANKS, lams=LAMBDAS, means=None,
               chunk: int = CHUNK, factor_ranks=(), metrics: bool = True) -> dict:
    """Both directions of one pair, streamed: read_x / read_y(s, e) give the rows [s, e) of the two sides (common order), codes the
    split of every row.  Two passes over the rows: the train means (unless `means` gives them), then the statistics.  The fits are
    solve_direction on those statistics; with metrics=True a third pass gives the held-out mean cosine and relative error (the
    only quantities that are not closed form in the statistics).  Returns fwd (x -> y) and bwd (y -> x) with the same keys as
    fit_rr, the full-width maps W (float32) and the means, and the factor pairs (U = V_r, V = B_r) for each factor rank."""
    N = len(codes)
    mx, my = means if means is not None else (stream_means(read_x, codes, dx, chunk), stream_means(read_y, codes, dy, chunk))
    st = PairStats(dx, dy, mx, my)
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        st.add(read_x(s, e), read_y(s, e), codes[s:e])
    out = {"mx": np.asarray(mx, np.float32), "my": np.asarray(my, np.float32)}
    for name, (Gin, Cxy, tout, sout, din) in {
            "fwd": (st.xx, st.xy, st.ty, st.sy, dx), "bwd": (st.yy, st.xy.transpose(0, 2, 1), st.tx, st.sx, dy)}.items():
        res = solve_direction(Gin, Cxy, tout, sout, st.n, ranks, lams)
        W = (res["V_r"] @ res["B_r"]).astype(np.float32)
        out[name] = {k: res[k] for k in ("rank", "lambda", "val_r2", "test_r2", "null_test_r2", "rank_val_r2")}
        out[name + "_W"] = W
        out[name + "_factors"] = {}
        for fr in factor_ranks:
            f = solve_direction(Gin, Cxy, tout, sout, st.n, ranks, lams, forced_rank=fr)
            out[name + "_factors"][int(fr)] = {"U": f["V_r"].astype(np.float32), "V": f["B_r"].astype(np.float32),
                                               "test_r2": f["test_r2"], "lambda": f["lambda"], "val_r2": f["val_r2"]}
    if metrics:
        ss = {"fwd": {"cos": 0.0, "err": 0.0, "norm": 0.0}, "bwd": {"cos": 0.0, "err": 0.0, "norm": 0.0}}
        cnt = int(st.n[TE])
        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            m = codes[s:e] == TE
            if not m.any():
                continue
            X, Y = read_x(s, e)[m].astype(np.float64), read_y(s, e)[m].astype(np.float64)
            for name, (A, B2, Wm, am, bm) in {"fwd": (X, Y, out["fwd_W"], mx, my), "bwd": (Y, X, out["bwd_W"], my, mx)}.items():
                P = (A - am) @ Wm.astype(np.float64) + bm
                num = (B2 * P).sum(1)
                den = np.linalg.norm(B2, axis=1) * np.linalg.norm(P, axis=1) + 1e-12
                ss[name]["cos"] += float((num / den).sum())
                ss[name]["err"] += float(((B2 - P) ** 2).sum())
                ss[name]["norm"] += float((B2 ** 2).sum())
        for name in ("fwd", "bwd"):
            out[name]["test_cos"] = ss[name]["cos"] / max(cnt, 1)
            out[name]["test_rel_err"] = float(np.sqrt(ss[name]["err"] / max(ss[name]["norm"], 1e-300)))
    return out


def fit_rr_stream_selftest() -> bool:
    """The streamed fit equals the in-memory fit_rr on the same rows (a small case, several chunks): ranks, penalties, held-out R2,
    cosine, and the full-width map."""
    rng = np.random.default_rng(5)
    N, dx, dy = 900, 24, 30
    lat = rng.standard_normal((N, 6))
    X = (lat @ rng.standard_normal((6, dx)) + 0.3 * rng.standard_normal((N, dx))).astype(np.float32)
    Y = (lat @ rng.standard_normal((6, dy)) + 0.3 * rng.standard_normal((N, dy))).astype(np.float32)
    codes = np.zeros(N, np.int8)
    blk = np.arange(N) // 15                                  # 60 blocks of 15 rows, read as requests
    codes[blk % 4 == 2] = VA
    codes[blk % 4 == 3] = TE
    tr, va, te = codes == TR, codes == VA, codes == TE
    mem, Wm, mxm, mym = fit_rr(X[tr], Y[tr], X[va], Y[va], X[te], Y[te])
    st = stream_fit(lambda s, e: X[s:e], lambda s, e: Y[s:e], codes, dx, dy, chunk=64, factor_ranks=(mem["rank"],))
    dW = float(np.max(np.abs(st["fwd_W"] - Wm)))
    print("STREAM fit vs in-memory fit_rr: rank %d / %d, lambda %g / %g, test R2 %.6f / %.6f, test cos %.6f / %.6f, max |W| diff %.2e" % (
        st["fwd"]["rank"], mem["rank"], st["fwd"]["lambda"], mem["lambda"], st["fwd"]["test_r2"], mem["test_r2"],
        st["fwd"]["test_cos"], mem["test_cos"], dW))
    fac = st["fwd_factors"][mem["rank"]]
    dF = float(np.max(np.abs(fac["U"] @ fac["V"] - st["fwd_W"]))) if fac["U"].shape[1] == st["fwd"]["rank"] else float("nan")
    ok = (st["fwd"]["rank"] == mem["rank"] and abs(st["fwd"]["test_r2"] - mem["test_r2"]) < 1e-6 and dW < 1e-4
          and abs(st["fwd"]["test_cos"] - mem["test_cos"]) < 1e-6)
    print("STREAM null (train mean) test R2 %.6f; in-memory fit at its own rank has test R2 %.6f; factor rank %d reproduces W: %s" % (
        st["fwd"]["null_test_r2"], mem["test_r2"], mem["rank"], "n/a" if dF != dF else "%.2e" % dF))
    return ok


def coords_of(rec: dict, layer: int, idx: np.ndarray, sub: np.ndarray, p: int, path: str, chunk: int = CHUNK):
    """Projects one layer's rows on its own top-p PCA directions (basis from the rows `sub`, a sample of training rows), written as
    float32 to `path` in blocks.  Returns the memory-mapped coordinates."""
    mu, V = pca_basis(bf16_to_f32(gather(rec, layer, idx[sub], "x")), p)
    Z = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(len(idx), V.shape[1]))
    for s in range(0, len(idx), chunk):
        Z[s:s + chunk] = (bf16_to_f32(gather(rec, layer, idx[s:s + chunk], "x")) - mu) @ V
    Z.flush()
    return np.load(path, mmap_mode="r")


def split_summary(reqs: list, keyA: np.ndarray, train: set, val: set, test: set, kinds: dict, group_of: dict, method: str,
                  seed: int) -> dict:
    """The split per kind, for report.json: prompt groups, requests and paired rows in each of train / val / test, for every kind."""
    nrows = Counter(keyA.tolist())
    per = {}
    seen_group = {}
    for r in reqs:
        kind = kinds.get(r, "unknown")
        e = per.setdefault(kind, {"groups": {"train": 0, "val": 0, "test": 0}, "requests": {"train": 0, "val": 0, "test": 0},
                                  "rows": {"train": 0, "val": 0, "test": 0}})
        name = "train" if r in train else "val" if r in val else "test"
        e["requests"][name] += 1
        e["rows"][name] += int(nrows[r])
        if group_of[r] not in seen_group:
            seen_group[group_of[r]] = name
            e["groups"][name] += 1
    return {"method": method, "seed": seed, "stratified_by": "kind" if kinds else None,
            "grouped_by": ("prompt group" if any(g != "req:%d" % r for r, g in group_of.items()) else "request") if method == "hash"
            else "request number order",
            "key": "sha256 of the group name, salted by the split seed" if method == "hash" else "request number order",
            "per_kind": {k: per[k] for k in sorted(per)}}


def resolve_map(report_dir: str, p: str) -> str:
    """A map path of report.json, as a real path.  Relative paths (the current format, 'maps/<file>') resolve against the report's
    folder.  An absolute path (reports written before the paths were relative) is used as it is when it exists; when it does not,
    the same tail under 'maps/' beside the report is used (the fit folder was moved), with a note."""
    if not os.path.isabs(p):
        return os.path.normpath(os.path.join(report_dir, p))
    if os.path.exists(p):
        return p
    beside = os.path.join(report_dir, "maps", os.path.basename(p))
    if os.path.exists(beside):
        print("NOTE: %s is not there (the fit folder was moved); using %s beside the report" % (p, beside), flush=True)
        return beside
    return p


def run(a_path: str, a_h: int, b_path: str, b_h: int, out: str, top: int, coarse_pca: int, test_frac: float,
        val_frac: float, min_requests: int = 4, seed: int = 0, factor_rank: int = 0, chunk: int = CHUNK,
        split: str = "hash", kinds: dict = None, groups: dict = None, a_keep=None, b_keep=None) -> dict:
    """The whole M1 fit, streamed: pairing (pair_recordings), a split by prompt group, a coarse scan on per-layer PCA coordinates (one
    streamed statistics pass per pair, a few thousand rows of each layer in memory at a time), and the full-width refine of the
    best partner of every host layer.  Memory is bounded by chunk x width, so 100K+ paired rows fit in a small cap.
    The shuffled-target null of the earlier in-memory run is replaced by the train-mean null, which is exact from the statistics."""
    t0 = time.time()
    os.makedirs(os.path.join(out, "maps"), exist_ok=True)
    recA, recB = read_rtr2(a_path, a_h, a_keep), read_rtr2(b_path, b_h, b_keep)
    la, lb = layers_of(recA), layers_of(recB)
    m, idxA, idxB, common = pair_recordings(recA, recB, min_requests)
    b2a = m["map"]
    keyA = common // KEY
    reqs = sorted(set(keyA.tolist()))
    kinds = dict(kinds or {})
    groups = dict(groups or {})
    group_of = group_map(reqs, groups)
    if split == "order":
        train, val, test = split_requests(reqs, test_frac, val_frac)
    elif split == "hash":
        train, val, test = split_stratified(reqs, group_of, kinds, test_frac, val_frac, seed)
    else:
        raise ValueError("split must be 'hash' or 'order', not %r" % split)
    unknown = [r for r in reqs if r not in kinds]
    if kinds and unknown:
        print("WARNING: %d of %d requests have no kind in the kinds file (stratum 'unknown'): %s" % (
            len(unknown), len(reqs), unknown[:10]), flush=True)
    if kinds and not groups:
        print("WARNING: the kinds file has no group field: each request is its own group (regenerate it with record_pair.py kinds)",
              flush=True)
    split_info = split_summary(reqs, keyA, train, val, test, kinds, group_of, split, seed)
    codes = np.full(len(common), -1, np.int8)
    for code, rs in ((TR, train), (VA, val), (TE, test)):
        codes[np.isin(keyA, list(rs))] = code
    rows = {"common": int(len(common)), "train": int((codes == TR).sum()), "val": int((codes == VA).sum()),
            "test": int((codes == TE).sum()), "requests": len(reqs), "train_requests": len(train), "val_requests": len(val),
            "test_requests": len(test)}
    tok_check = int(np.sum(recA[la[0]]["tok"][idxA[la[0]]] == recB[lb[0]]["tok"][idxB[lb[0]]]))
    print("matched %d requests (%d ambiguous, %d unmatched on the donor side); %d common rows; train %d val %d test %d; tokens agree at %d/%d"
          % (len(b2a), m["ambiguous"], m["unmatched_b"], len(common), rows["train"], rows["val"], rows["test"], tok_check,
             len(idxA[la[0]])), flush=True)
    if rows["test"] == 0 or rows["train"] < 8:
        raise SystemExit("too few rows for a split")
    tr_pos = np.flatnonzero(codes == TR)
    sub = tr_pos[np.linspace(0, len(tr_pos) - 1, min(4000, len(tr_pos))).astype(np.int64)]   # the PCA sample, spread over training
    cdir = os.path.join(out, "coords")
    os.makedirs(cdir, exist_ok=True)
    ZA, ZB = {}, {}
    for l in la:
        ZA[l] = coords_of(recA, l, idxA[l], sub, coarse_pca, os.path.join(cdir, "a%02d.npy" % l), chunk)
    for l in lb:
        ZB[l] = coords_of(recB, l, idxB[l], sub, coarse_pca, os.path.join(cdir, "b%02d.npy" % l), chunk)
    print("coords: %d host and %d donor layers projected on %d PCA directions in %.1fs" % (len(la), len(lb), coarse_pca, time.time() - t0),
          flush=True)
    mA = {l: stream_means(lambda s, e, Z=ZA[l]: np.asarray(Z[s:e]), codes, ZA[l].shape[1], chunk) for l in la}
    mB = {l: stream_means(lambda s, e, Z=ZB[l]: np.asarray(Z[s:e]), codes, ZB[l].shape[1], chunk) for l in lb}
    S = np.zeros((len(la), len(lb)))
    for i, a in enumerate(la):
        for j, b in enumerate(lb):
            f = stream_fit(lambda s, e, Z=ZA[a]: np.asarray(Z[s:e]), lambda s, e, Z=ZB[b]: np.asarray(Z[s:e]), codes,
                           ZA[a].shape[1], ZB[b].shape[1], ranks=(), lams=(1e-2,), means=(mA[a], mB[b]), chunk=chunk, metrics=False)
            S[i, j] = 0.5 * (f["fwd"]["test_r2"] + f["bwd"]["test_r2"])
    print("coarse scan: %dx%d pairs in %.1fs; best coarse score %.3f" % (len(la), len(lb), time.time() - t0, S.max()), flush=True)
    hosts = list(range(len(la))) if top <= 0 else list(range(min(top, len(la))))
    means_full = {}
    pairs = []
    for i in hosts:
        j = int(np.argmax(S[i]))
        a, b = la[i], lb[j]
        if ("A", a) not in means_full:
            means_full[("A", a)] = stream_means(lambda s, e, a=a: bf16_to_f32(gather(recA, a, idxA[a][s:e], "x")), codes,
                                                recA["H"], chunk)
        if ("B", b) not in means_full:
            means_full[("B", b)] = stream_means(lambda s, e, b=b: bf16_to_f32(gather(recB, b, idxB[b][s:e], "x")), codes,
                                                recB["H"], chunk)
        f = stream_fit(lambda s, e, a=a: bf16_to_f32(gather(recA, a, idxA[a][s:e], "x")),
                       lambda s, e, b=b: bf16_to_f32(gather(recB, b, idxB[b][s:e], "x")), codes, recA["H"], recB["H"],
                       means=(means_full[("A", a)], means_full[("B", b)]), chunk=chunk,
                       factor_ranks=(factor_rank,) if factor_rank else ())
        tag = "a%02d_b%02d" % (a, b)
        names = {}
        arrays = {"fwd_W": f["fwd_W"], "fwd_in_mean": f["mx"], "fwd_out_mean": f["my"],
                  "bwd_W": f["bwd_W"], "bwd_in_mean": f["my"], "bwd_out_mean": f["mx"]}
        if factor_rank:
            for name in ("fwd", "bwd"):
                fac = f[name + "_factors"][int(factor_rank)]
                arrays[name + "_U"], arrays[name + "_V"] = fac["U"], fac["V"]
        for nm, arr in arrays.items():
            fn = os.path.join(out, "maps", "%s_%s.npy" % (tag, nm))
            np.save(fn, np.asarray(arr, np.float32))
            names[nm] = "maps/" + os.path.basename(fn)     # relative to the report's folder: the folder can be moved
        fwd, bwd = f["fwd"], f["bwd"]
        pairs.append({"a_layer": a, "b_layer": b, "coarse_r2": float(S[i, j]), "row_spread": float(S[i, j] - np.median(S[i])),
                      "fwd": fwd, "bwd": bwd, "files": names})
        print("  host L%02d <-> donor L%02d: coarse %.3f | fwd rank %d test R2 %.3f cos %.3f (null %.3f) | bwd rank %d test R2 %.3f cos %.3f (null %.3f) [%.0fs]"
              % (a, b, S[i, j], fwd["rank"], fwd["test_r2"], fwd["test_cos"], fwd["null_test_r2"], bwd["rank"], bwd["test_r2"],
                 bwd["test_cos"], bwd["null_test_r2"], time.time() - t0), flush=True)
    pairs.sort(key=lambda p: -(p["fwd"]["test_r2"] + p["bwd"]["test_r2"]))
    report = {"a": {"path": a_path, "H": a_h, "k": recA["k"], "layers": len(la)},
              "b": {"path": b_path, "H": b_h, "k": recB["k"], "layers": len(lb)},
              "rows": rows, "split": split_info,
              "params": {"top": top, "coarse_pca": coarse_pca, "test_frac": test_frac, "val_frac": val_frac,
                                       "lambdas": list(LAMBDAS), "chunk": chunk, "factor_rank": factor_rank,
                                       "null": "train mean (exact from the statistics)", "split": split, "split_seed": seed},
              "coarse_r2": {"a_layers": la, "b_layers": lb, "matrix": S.round(5).tolist()},
              "splits": {"train": sorted(train), "val": sorted(val), "test": sorted(test)},   # host request numbers
              "pairs": pairs, "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(out, "report.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    write_summary(report, os.path.join(out, "summary.md"))
    best = pairs[0]
    print("best pair: host L%02d <-> donor L%02d (test R2 fwd %.3f, bwd %.3f). report: %s"
          % (best["a_layer"], best["b_layer"], best["fwd"]["test_r2"], best["bwd"]["test_r2"], os.path.join(out, "report.json")),
          flush=True)
    return report


def verdict(p: dict) -> str:
    """clear: the M1 bar (both directions held-out R2 >= 0.5 and the shuffled-target null < 0.05); weak: both >= 0.1; else flat."""
    f, b = p["fwd"]["test_r2"], p["bwd"]["test_r2"]
    null = max(p["fwd"]["null_test_r2"], p["bwd"]["null_test_r2"])
    if min(f, b) >= VERDICT_BAR and null < NULL_BAR:
        return "clear"
    if min(f, b) >= 0.1:
        return "weak"
    return "flat"


def write_summary(report: dict, path: str) -> None:
    """One page: the rows, the split, the bar, and one line per host layer (its best coarse donor partner)."""
    rows = report["rows"]
    lines = [
        "# align: host layer -> donor layer (best coarse partner per host layer)", "",
        "Host (a): `%s` (H=%d, k=%d, %d layers)  |  donor (b): `%s` (H=%d, k=%d, %d layers)" % (
            os.path.basename(report["a"]["path"]), report["a"]["H"], report["a"]["k"], report["a"]["layers"],
            os.path.basename(report["b"]["path"]), report["b"]["H"], report["b"]["k"], report["b"]["layers"]),
        "",
        "Rows: %d common tokens from %d requests; train %d (%d req), val %d (%d req), test %d (%d req, held out)." % (
            rows["common"], rows["requests"], rows["train"], rows["train_requests"], rows["val"], rows["val_requests"],
            rows["test"], rows["test_requests"]),
        "",
        "Fit: reduced-rank ridge (rank in {%s} plus full width, lambda grid %s), rank and lambda chosen on the validation rows by R2 only; "
        "test R2 reported for that choice. Null = the same fit with targets shuffled. Verdict: clear = both directions test R2 >= %.2f and "
        "null < %.2f (the M1 bar); weak = both >= 0.10; flat = otherwise." % (
            ", ".join(str(r) for r in RANKS), ", ".join("%g" % l for l in LAMBDAS), VERDICT_BAR, NULL_BAR),
        "",
        "| host L | donor L | coarse R2 | row spread | fwd rank | fwd test R2 | bwd test R2 | fwd cos | bwd cos | null fwd / bwd | verdict |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for p in sorted(report["pairs"], key=lambda p: p["a_layer"]):
        lines.append("| %d | %d | %.3f | %.3f | %d | %.3f | %.3f | %.3f | %.3f | %.3f / %.3f | %s |" % (
            p["a_layer"], p["b_layer"], p["coarse_r2"], p["row_spread"], p["fwd"]["rank"], p["fwd"]["test_r2"],
            p["bwd"]["test_r2"], p["fwd"]["test_cos"], p["bwd"]["test_cos"], p["fwd"]["null_test_r2"],
            p["bwd"]["null_test_r2"], verdict(p)))
    counts = Counter(verdict(p) for p in report["pairs"])
    lines += ["", "Counts: " + ", ".join("%s %d" % (k, counts.get(k, 0)) for k in ("clear", "weak", "flat")) + "."]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- pairs: does the same text give rows that pair up token for token?
def resolve_width(path: str, given, gguf_glob) -> tuple:
    """(H, source): the width from the GGUF (checked against the record chain when both exist), else the flag, else the records."""
    inferred = None
    try:
        inferred = infer_width(path)
    except ValueError:
        pass
    if gguf_glob:
        H = model_info(gguf_glob)["n_embd"]
        if inferred is not None and inferred != H:
            raise SystemExit("%s: GGUF width %d but the record chain gives %d" % (path, H, inferred))
        return H, "gguf"
    if given:
        if inferred is not None and inferred != given:
            raise SystemExit("%s: width %d given but the record chain gives %d" % (path, given, inferred))
        return given, "flag"
    if inferred is None:
        raise SystemExit("%s: width not given and not inferred: pass --a-h/--b-h or --a-gguf/--b-gguf" % path)
    return inferred, "records"


def cmd_pairs(args) -> int:
    """Per request: rows on each side, rows paired, share paired, and that every paired row has equal token ids.  Uses the same
    pairing as the fits (pair_recordings); nothing is pair-computed here beyond the counts."""
    Ha, src_a = resolve_width(args.a, args.a_h, args.a_gguf)
    Hb, src_b = resolve_width(args.b, args.b_h, args.b_gguf)
    recA, recB = read_rtr2(args.a, Ha), read_rtr2(args.b, Hb)
    m, idxA, idxB, common = pair_recordings(recA, recB, min_requests=1)
    la, lb = layers_of(recA)[0], layers_of(recB)[0]
    rowsA = Counter(recA[la]["req"].tolist())
    rowsB = Counter(recB[lb]["req"].tolist())
    paired = Counter((common // KEY).tolist())
    eq = recA[la]["tok"][idxA[la]] == recB[lb]["tok"][idxB[lb]]
    mismatch = int(np.sum(~eq))
    # every layer must pair the same rows: the common keys index all layers of both files
    b2a = m["map"]
    print("widths: host %d (%s), donor %d (%s); layers %d and %d; requests host %d, donor %d matched %d (ambiguous %d, unmatched %d)" % (
        Ha, src_a, Hb, src_b, len(layers_of(recA)), len(layers_of(recB)), len(rowsA), len(rowsB), len(b2a), m["ambiguous"],
        m["unmatched_b"]))
    print("%-8s %-8s %10s %10s %10s %9s %9s" % ("host req", "donor req", "rows host", "rows donor", "paired", "share A", "share B"))
    per = []
    for rb, ra in sorted(b2a.items(), key=lambda kv: kv[1]):
        n = paired.get(ra, 0)
        sa = n / max(1, rowsA[ra])
        sb = n / max(1, rowsB[rb])
        per.append({"host_request": ra, "donor_request": rb, "rows_host": rowsA[ra], "rows_donor": rowsB[rb], "paired": n,
                    "share_host": sa, "share_donor": sb})
        print("%-8d %-8d %10d %10d %10d %9.3f %9.3f" % (ra, rb, rowsA[ra], rowsB[rb], n, sa, sb))
    tot_pa = int(len(common))
    rep = {"a": args.a, "b": args.b, "width_a": Ha, "width_b": Hb, "width_source": [src_a, src_b],
           "requests": per, "paired_rows": tot_pa, "rows_host": int(sum(rowsA.values())), "rows_donor": int(sum(rowsB.values())),
           "token_mismatches": mismatch, "tokens_equal_on_every_paired_row": mismatch == 0}
    print("TOTAL paired %d rows; host rows %d (share %.3f), donor rows %d (share %.3f); token id mismatches on paired rows: %d" % (
        tot_pa, rep["rows_host"], tot_pa / max(1, rep["rows_host"]), rep["rows_donor"], tot_pa / max(1, rep["rows_donor"]), mismatch))
    print("PAIRS", "PASS" if mismatch == 0 and tot_pa > 0 else "FAIL")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(rep, f, indent=1)
    return 0 if mismatch == 0 and tot_pa > 0 else 1


# ---------------------------------------------------------------- decode windows against the same text as prompt rows
def read_decode_windows(path: str, H: int, max_windows: int) -> list:
    """The decode windows of an RTR2 trace in order: each {'req': request number, 'nt': rows, 'tok': the window's token ids (from
    the token record written at launch, None when it does not pair), 'rows': {layer: (x uint16 [nt, H], ids [nt, k])}}.  A window
    starts at its layer-0 record (the same rule as trace_reader.read_trace)."""
    sys.path.insert(0, os.path.join(HERE, "..", "predictor"))
    import trace_reader
    wins, pending = [], []
    for r in trace_reader.iter_records(path, want_x=True, hidden=H):
        if r["kind"] == "tokens":
            pending.append(r["tok"])
            continue
        if r["kind"] != "decode":
            continue
        if r["layer"] == 0:
            if len(wins) >= max_windows:
                break
            toks = pending.pop(0) if pending else None
            if toks is not None and len(toks) != r["n_tok"]:
                toks = None
            wins.append({"req": r["request"], "nt": r["n_tok"], "tok": toks, "rows": {}})
        if wins:
            wins[-1]["rows"][r["layer"]] = (r["x"], r["ids"])
    return wins


def decode_vs_prompt(trace: str, H_trace: int, replay: str, H_replay: int, max_windows: int = 64, out: str = None) -> dict:
    """Pairs the accepted decode rows of a trace with the same text's prompt rows in a replay recording, and reports the cosine
    per layer.  Mapping: align_requests (the same pairing as the fits) matches each decode request's window-start tokens to a replay
    request and gives the replay position of each window's first row.  Row i of a window (i >= 1) is a draft: it is valid only if
    every draft before it AND itself were accepted, i.e. its token id equals the committed text at position start + i (id equality,
    no other test).  Row 0 is always committed.  Valid rows pair with the replay row at (request, start + i) of the same layer."""
    recP = read_rtr2(replay, H_replay)
    wins = read_decode_windows(trace, H_trace, max_windows)
    seqP = request_seqs(recP)
    by_req = defaultdict(list)
    for w in wins:
        by_req[w["req"]].append(w)
    # the stream of every row token of a decode request, in order (drafts included): the replay's committed text matches its
    # committed runs; w["s0"] is the stream index of the window's first row
    seqD, starts = {}, {}
    for rq, lst in by_req.items():
        stream, s0s = {}, []
        for w in lst:
            s0s.append(len(stream))
            if w["tok"] is not None:
                for t in w["tok"]:
                    stream[len(stream)] = int(t)
            else:
                stream = None
                break
        if stream is not None:
            seqD[rq] = stream
        starts[rq] = s0s
    mm = align_requests(seqP, seqD) if seqD else {"map": {}, "pos": {}}
    rows_by_layer = defaultdict(lambda: {"dec": [], "rep": [], "tok": []})
    stats = {"windows": len(wins), "windows_mapped": 0, "rows_draft": 0, "rows_valid": 0, "rows_paired": 0, "token_mismatch": 0}
    layers_rep = layers_of(recP)
    keyP = {}
    for l in layers_rep:
        keyP[l] = recP[l]["req"] * KEY + recP[l]["pos"]
    for rq, lst in by_req.items():
        if rq not in mm["map"]:
            continue
        ra = mm["map"][rq]
        posmap = mm["pos"][rq]                                 # stream index -> replay position (aligned committed runs)
        committed = seqP[ra]                                   # replay position -> token id
        for w, s0 in zip(lst, starts[rq]):
            if s0 not in posmap:
                continue
            stats["windows_mapped"] += 1
            start = posmap[s0]
            for r_i in range(w["nt"]):
                tok = int(w["tok"][r_i])
                pos = start + r_i
                if r_i >= 1:
                    stats["rows_draft"] += 1
                if committed.get(pos) != tok:                  # a rejected draft: this row and the rows after it are not valid
                    break
                stats["rows_valid"] += 1
                key = ra * KEY + pos
                for l, (x, _) in w["rows"].items():
                    rows_by_layer[l]["dec"].append(x[r_i])
                    rows_by_layer[l]["tok"].append(tok)
                    rows_by_layer[l].setdefault("key", []).append(key)
    res = {"trace": trace, "replay": replay, "stats": stats, "layers": {}}
    for l, d in sorted(rows_by_layer.items()):
        if l not in recP or not d.get("key"):
            continue
        keys = np.asarray(d["key"], np.int64)
        kp = keyP[l]
        order = np.argsort(kp, kind="stable")
        pos = np.searchsorted(kp[order], keys)
        found = (pos < len(kp)) & (kp[order][np.minimum(pos, len(kp) - 1)] == keys)
        if not found.any():
            continue
        ridx = order[pos[found]]
        rep_x = gather(recP, l, ridx, "x")
        rep_tok = gather(recP, l, ridx, "tok")
        dec_x = np.asarray(d["dec"])[found]
        tok_arr = np.asarray(d["tok"])[found]
        stats["rows_paired"] = max(stats["rows_paired"], int(found.sum()))   # rows, counted once across the layers
        stats["token_mismatch"] += int(np.sum(rep_tok != tok_arr))
        D, R = bf16_to_f32(dec_x), bf16_to_f32(rep_x)
        cos = (D * R).sum(1) / (np.linalg.norm(D, axis=1) * np.linalg.norm(R, axis=1) + 1e-12)
        res["layers"][int(l)] = {"rows": int(found.sum()), "cos_mean": float(cos.mean()), "cos_min": float(cos.min()),
                                 "cos_p10": float(np.percentile(cos, 10))}
    res["ok"] = stats["rows_paired"] > 0 and stats["token_mismatch"] == 0
    print("decode windows %d (mapped to a replay request %d); draft rows %d, valid rows %d, paired %d; token id mismatches %d" % (
        stats["windows"], stats["windows_mapped"], stats["rows_draft"], stats["rows_valid"], stats["rows_paired"],
        stats["token_mismatch"]))
    for l, v in sorted(res["layers"].items()):
        print("  layer %2d: %5d rows, cosine mean %.4f  p10 %.4f  min %.4f" % (l, v["rows"], v["cos_mean"], v["cos_p10"], v["cos_min"]))
    print("DECODE-VS-PROMPT", "PASS" if res["ok"] else "FAIL")
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w") as f:
            json.dump(res, f, indent=1)
    return res


def cmd_decode_vs_prompt(args) -> int:
    Ht, _ = resolve_width(args.trace, args.h, args.gguf)
    Hr, _ = resolve_width(args.replay, args.h, args.gguf)
    res = decode_vs_prompt(args.trace, Ht, args.replay, Hr, args.max_windows, args.out)
    return 0 if res["ok"] else 1


# ---------------------------------------------------------------- synthetic test
def write_rtr2(path: str, seqs: list, layers: dict, H: int, k: int, req_ids: list, rng, decode_noise: bool = False,
               experts: int = 64):
    """Writes an RTR2 file: for each request (in the order given) a request record, then per layer a prefill record with every
    token of the request.  `layers` maps layer -> (n_seq x T x H) float array of MoE inputs; `seqs` the token ids."""
    n_seq, T = len(seqs), len(seqs[0])
    with open(path, "wb") as f:
        f.write(b"RTR2")
        for s in range(n_seq):
            req = req_ids[s]
            f.write(struct.pack("<IHHI", req, MARK_REQUEST, 0, T))
            if decode_noise and s == 0:
                # a token record and a decode record of one token: the reader must skip both
                f.write(struct.pack("<IHBB", 0, MARK_TOKENS, 1, 0) + struct.pack("<i", int(seqs[s][0])))
                nt = 1
                x = (rng.standard_normal((nt, H))).astype(np.float32)
                ids = rng.integers(0, 64, size=(nt, k)).astype(np.int16)
                f.write(struct.pack("<IHBB", 1, 0, nt, k))
                f.write(to_bf16(x).astype("<u2").tobytes())
                f.write(ids.astype("<i2").tobytes())
            for layer in sorted(layers):
                X = layers[layer][s]                  # [T, H] float32
                ids = rng.integers(0, experts, size=(T, k)).astype(np.int16)
                dt = np.dtype([("pos", "<i4"), ("tok", "<i4"), ("x", "<u2", (H,)), ("ids", "<i2", (k,))])
                rows = np.zeros(T, dtype=dt)
                rows["pos"] = np.arange(T, dtype=np.int32)
                rows["tok"] = np.asarray(seqs[s], dtype=np.int32)
                rows["x"] = to_bf16(X)
                rows["ids"] = ids
                f.write(struct.pack("<IHHHBB", req, MARK_PREFILL, layer, T, k, 0))
                f.write(rows.tobytes())


def to_bf16(x: np.ndarray) -> np.ndarray:
    b = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    b = b + 0x7FFF + ((b >> 16) & 1)
    return (b >> 16).astype(np.uint16)


def write_decode_trace(path: str, req: int, seq: list, X: dict, k: int, H: int, rng, plan) -> int:
    """An RTR2 trace of speculative decode windows over the committed text `seq` (token ids).  X[layer] is [T, H] float32: the
    router input at each committed position (what the replay records as prompt rows).  plan: per window the number of accepted
    drafts; a window is [committed row 0, accepted drafts..., one rejected draft (a wrong id), a random draft] and its rows carry
    the committed input when valid and a random input after the rejection.  Returns the number of valid rows written."""
    T, c, valid = len(seq), 0, 0
    layers = sorted(X)
    with open(path, "wb") as f:
        f.write(b"RTR2")
        f.write(struct.pack("<IHHI", req, MARK_REQUEST, 0, T))
        for acc in plan:
            if c + acc + 1 >= T:
                break
            toks = [seq[c]] + [seq[c + i] for i in range(1, acc + 1)] + [(seq[c + acc + 1] + 1) % 248320, 7]
            nt = len(toks)
            ids = rng.integers(0, 64, size=(nt, k)).astype(np.int16)
            f.write(struct.pack("<IHBB", 0, MARK_TOKENS, nt, 0) + struct.pack("<%di" % nt, *toks))
            xs = {}
            for l in layers:
                rows = np.zeros((nt, H), np.float32)
                for r in range(nt):
                    if r <= acc:
                        rows[r] = X[l][c + r]
                    else:
                        rows[r] = rng.standard_normal(H)
                xs[l] = rows
            for l in layers:                                    # per token: u16[H] input then i16[k] ids (the engine's layout)
                f.write(struct.pack("<IHBB", 1, l, nt, k))
                xb = to_bf16(xs[l]).astype("<u2")
                for r in range(nt):
                    f.write(xb[r].tobytes())
                    f.write(ids[r].astype("<i2").tobytes())
            valid += acc + 1
            c += acc + 1
    return valid


def selftest_items2(out: str) -> bool:
    """Items 2: width inference, the pairs table, the GGUF model info, and the decode-vs-prompt check, on synthetic files."""
    import types
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(99)
    ok = True
    # --- two recordings of the same prompts (widths 32 and 40, synthetic); the donor copy is cut to 30 tokens per prompt
    Ha, Hb, ka, kb = 32, 40, 2, 3
    n_seq, T = 6, 40
    seqs = [rng.integers(0, 248320, size=T).tolist() for _ in range(n_seq)]
    A = {l: rng.standard_normal((n_seq, T, Ha)).astype(np.float32) for l in range(3)}
    B = {l: rng.standard_normal((n_seq, T, Hb)).astype(np.float32) for l in range(4)}
    pa, pb, pc = (os.path.join(out, n) for n in ("st_host.rtr2", "st_donor.rtr2", "st_donor_cut.rtr2"))
    write_rtr2(pa, seqs, A, Ha, ka, list(range(1, n_seq + 1)), rng)
    write_rtr2(pb, seqs, B, Hb, kb, [100 + i for i in range(n_seq)], rng)
    cut = 30
    write_rtr2(pc, [s[:cut] for s in seqs], {l: v[:, :cut] for l, v in B.items()}, Hb, kb, [200 + i for i in range(n_seq)], rng)
    w_ok = infer_width(pa) == Ha and infer_width(pb) == Hb
    print("ITEM2 width inferred from the record chain: host %s (want %d), donor %s (want %d): %s" % (
        infer_width(pa), Ha, infer_width(pb), Hb, w_ok))
    ok &= w_ok
    ns = types.SimpleNamespace(a=pa, a_h=None, a_gguf=None, b=pb, b_h=None, b_gguf=None, out=os.path.join(out, "st_pairs.json"))
    ok &= cmd_pairs(ns) == 0
    rep = json.load(open(ns.out))
    ok &= rep["paired_rows"] == n_seq * T and rep["token_mismatches"] == 0
    ns2 = types.SimpleNamespace(a=pa, a_h=None, a_gguf=None, b=pc, b_h=None, b_gguf=None, out=os.path.join(out, "st_pairs_cut.json"))
    ok &= cmd_pairs(ns2) == 0
    rep2 = json.load(open(ns2.out))
    shares = [r["share_host"] for r in rep2["requests"]]
    ok &= rep2["paired_rows"] == n_seq * cut and all(abs(s - cut / T) < 1e-9 for s in shares)
    print("ITEM2 pairs: full donor paired %d of %d rows; cut donor paired %d (host share %.2f, want %.2f)" % (
        rep["paired_rows"], n_seq * T, rep2["paired_rows"], shares[0], cut / T))
    # --- the model info of a tiny GGUF (headers only): gating, norm, scale, the nextn layer not counted
    g1 = os.path.join(out, "st_model_sig.gguf")
    write_gguf(g1, {"general.architecture": ("s", "qx"), "qx.block_count": ("u", 5), "qx.nextn_predict_layers": ("u", 1),
                    "qx.embedding_length": ("u", Hb), "qx.expert_count": ("u", 6), "qx.expert_used_count": ("u", 2),
                    "qx.expert_gating_func": ("u", 2), "qx.expert_weights_norm": ("b", False),
                    "qx.expert_weights_scale": ("f", 2.5)},
               [("blk.0.ffn_gate_inp.weight", [Hb, 6]), ("blk.0.ffn_gate_shexp.weight", [Hb, 8])])
    mi = model_info(g1)
    ok1 = (mi["n_embd"] == Hb and mi["n_layer"] == 4 and mi["gating"] == "sigmoid" and mi["norm_w"] is False
           and abs(mi["scale"] - 2.5) < 1e-6 and mi["shared_expert"] and not mi["expert_bias"] and mi["n_expert"] == 6)
    g2 = os.path.join(out, "st_model_default.gguf")
    write_gguf(g2, {"general.architecture": ("s", "qx"), "qx.block_count": ("u", 3), "qx.embedding_length": ("u", Ha),
                    "qx.expert_count": ("u", 4)}, [("blk.0.ffn_gate_inp.weight", [Ha, 4])])
    mi2 = model_info(g2)
    ok2 = (mi2["gating"] == "softmax" and mi2["norm_w"] is True and mi2["scale"] == 1.0 and mi2["n_layer"] == 3
           and mi2["source"]["expert_gating_func"] == "default" and not mi2["shared_expert"])
    print("ITEM2 model_info (sigmoid, nextn, scale): %s; defaults when keys are absent: %s" % (ok1, ok2))
    ok &= ok1 and ok2
    # --- decode windows against the replay prompt rows of the same text
    Hd = Hb
    seq = seqs[0]
    X = {l: rng.standard_normal((T, Hd)).astype(np.float32) for l in range(3)}
    rp = os.path.join(out, "st_replay_prompt.rtr2")
    write_rtr2(rp, [seq], {l: v[None] for l, v in X.items()}, Hd, kb, [1], rng)
    dtr = os.path.join(out, "st_decode.rtr2")
    plan = [2, 0, 3, 1, 2, 0, 1, 3, 2, 1, 0, 2, 3, 1, 2, 0, 1, 2, 3, 0, 2, 1, 1, 2, 0, 3, 2, 1, 0, 2]
    want = write_decode_trace(dtr, 7, seq, X, kb, Hd, rng, plan)
    res = decode_vs_prompt(dtr, Hd, rp, Hd, max_windows=64, out=os.path.join(out, "st_decode_vs_prompt.json"))
    ok3 = (res["stats"]["rows_valid"] == want and res["stats"]["rows_paired"] == want and res["stats"]["token_mismatch"] == 0
           and all(v["cos_min"] > 0.9999 for v in res["layers"].values()) and len(res["layers"]) == 3)
    print("ITEM2 decode-vs-prompt: valid rows written %d, valid %d, paired %d, layers %d, min cosine %.6f: %s" % (
        want, res["stats"]["rows_valid"], res["stats"]["rows_paired"], len(res["layers"]),
        min(v["cos_min"] for v in res["layers"].values()), ok3))
    ok &= ok3
    print("ITEM2 SELFTEST", "PASS" if ok else "FAIL")
    return ok


def write_gguf(path: str, kv: dict, tensors: list) -> None:
    """A tiny GGUF v3 header file (metadata and F32 tensor headers, zero data): kv values ('s' string, 'u' uint32, 'b' bool,
    'f' float32), tensors (name, shape with the fastest dimension first)."""
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    out = [b"GGUF", struct.pack("<IQQ", 3, len(tensors), len(kv))]
    for key, (t, v) in kv.items():
        out.append(s(key))
        if t == "s":
            out.append(struct.pack("<I", 8) + s(v))
        elif t == "u":
            out.append(struct.pack("<II", 4, v))
        elif t == "b":
            out.append(struct.pack("<I?", 7, v))
        else:
            out.append(struct.pack("<If", 6, v))
    off = 0
    for name, shape in tensors:
        out.append(s(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in shape)
                   + struct.pack("<IQ", 0, off))
        off += 4 * int(np.prod(shape))
    head = b"".join(out)
    pad = (-len(head)) % 32
    with open(path, "wb") as f:
        f.write(head + b"\0" * pad)


def selftest_split(out: str) -> bool:
    """The split: prompt groups (both replies of one prompt, and a repo slice) are cut whole, the stratified cut gives every kind its
    shares, the cut is deterministic and follows the salt, the sidecar reads back (with and without the group field), and the order
    split is the old consecutive blocks."""
    os.makedirs(out, exist_ok=True)
    ok = True
    # --- 40 model requests (20 prompts, each answered by two models: requests 2p-1, 2p) and 20 repo requests (one group each)
    reqs = list(range(1, 61))
    kinds = {r: ("model" if r <= 40 else "repo") for r in reqs}
    group_of = {r: ("f%03d" % ((r + 1) // 2)) if r <= 40 else "repo:x.py@%d" % (r * 400) for r in reqs}
    tr, va, te = split_stratified(reqs, group_of, kinds, 0.25, 0.2, seed=0)
    # 20 model groups: test ceil(0.25*20)=5, val ceil(0.2*15)=3, train 12 -> requests 10 / 6 / 24; 20 repo groups: 5 / 3 / 12
    want = {"model": (24, 6, 10), "repo": (12, 3, 5)}
    got = {}
    for kind in want:
        mem = [r for r in reqs if kinds[r] == kind]
        got[kind] = (len([r for r in mem if r in tr]), len([r for r in mem if r in va]), len([r for r in mem if r in te]))
    cut_ok = got == want and not (tr & va) and not (tr & te) and not (va & te) and (tr | va | te) == set(reqs)
    print("SELFTEST group cut (train, val, test requests) per kind: %s, want %s: %s" % (got, want, cut_ok))
    ok &= cut_ok
    # --- two requests of one group always in the same split (the two replies of a prompt), for several salts
    together = True
    for seed in (0, 1, 2, 3, 17):
        t2, v2, e2 = split_stratified(reqs, group_of, kinds, 0.25, 0.2, seed=seed)
        where = {}
        for name, part in (("train", t2), ("val", v2), ("test", e2)):
            for r in part:
                where[r] = name
        for p in range(1, 21):
            together &= where[2 * p - 1] == where[2 * p]
        together &= [sum(1 for r in part if kinds[r] == "model") for part in (t2, v2, e2)] == [24, 6, 10]
    print("SELFTEST both replies of a prompt in one split, for 5 salts: %s" % together)
    ok &= together
    # --- deterministic, and another salt gives another cut of the groups
    ok &= split_stratified(reqs, group_of, kinds, 0.25, 0.2, seed=0) == (tr, va, te)
    print("SELFTEST cut is deterministic for a salt: %s" % (split_stratified(reqs, group_of, kinds, 0.25, 0.2, seed=0) == (tr, va, te)))
    # --- a group with two kinds is refused
    try:
        split_stratified(reqs, {**group_of, 41: "f001"}, kinds, 0.25, 0.2)      # request 41 (repo) in a model group
        mixed_ok = False
    except ValueError:
        mixed_ok = True
    print("SELFTEST a group of two kinds is refused: %s" % mixed_ok)
    ok &= mixed_ok
    # --- the order split is the old one
    order_ok = split_requests(reqs, 0.25, 0.2) == (set(reqs[:36]), set(reqs[36:45]), set(reqs[45:]))   # 60: test 15, val 9, train 36
    print("SELFTEST order split is the consecutive blocks: %s" % order_ok)
    ok &= order_ok
    # --- the sidecar reads back: the group field, and an old sidecar without it gives no groups
    path = os.path.join(out, "kinds.jsonl")
    rows = [{"request": r, "id": "rp%04d" % (r - 1), "kind": kinds[r], "group": group_of[r]} for r in (1, 2, 41)]
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    k_, g_ = read_sidecar(path)
    ok &= k_ == {1: "model", 2: "model", 41: "repo"} and g_ == {1: "f001", 2: "f001", 41: "repo:x.py@16400"}
    old = os.path.join(out, "kinds_old.jsonl")
    with open(old, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps({"request": row["request"], "id": row["id"], "kind": row["kind"]}) + "\n")
    ok &= read_sidecar(old) == ({1: "model", 2: "model", 41: "repo"}, {}) and group_map([1, 2], {}) == {1: "req:1", 2: "req:2"}
    print("SELFTEST split: groups cut whole, stratified cut, deterministic, order split, sidecar with and without groups: %s" % ok)
    return ok


def selftest(out: str) -> int:
    """Two synthetic recordings of the same 24 prompts: a host-like one (H=32, k=2, 5 layers) and a donor-like one (H=40, k=3, 6 layers).
    Planted correspondence: each matched pair of layers is a linear function of one shared latent (plus noise); the other layers
    have their own latents.  Requests are shuffled and renumbered in the donor file, so the matching is exercised."""
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(1234)
    Ha, Hb, ka, kb = 32, 40, 2, 3
    n_seq, T, d = 24, 40, 6
    seqs = [rng.integers(0, 248320, size=T).tolist() for _ in range(n_seq)]
    planted = {(0, 1), (2, 3), (4, 5)}            # (host layer, donor layer)
    grp_a = {0: "g0", 1: "g1", 2: "g2", 3: "g3", 4: "g4"}
    grp_b = {1: "g0", 3: "g2", 5: "g4", 0: "g5", 2: "g6", 4: "g7"}
    latent = {}
    def lat(g):
        if g not in latent:
            latent[g] = rng.standard_normal((n_seq, T, d))
        return latent[g]
    A_layers, B_layers = {}, {}
    for i, g in grp_a.items():
        P = rng.standard_normal((d, Ha)) / math.sqrt(d)
        A_layers[i] = lat(g) @ P + 0.05 * rng.standard_normal((n_seq, T, Ha))
    for j, g in grp_b.items():
        Q = rng.standard_normal((d, Hb)) / math.sqrt(d)
        B_layers[j] = lat(g) @ Q + 0.05 * rng.standard_normal((n_seq, T, Hb))
    pa = os.path.join(out, "synth_host.rtr2")
    pb = os.path.join(out, "synth_donor.rtr2")
    write_rtr2(pa, seqs, A_layers, Ha, ka, list(range(1, n_seq + 1)), rng, decode_noise=True)
    perm = rng.permutation(n_seq)
    seqs_b = [seqs[p] for p in perm]
    B_perm = {j: v[perm] for j, v in B_layers.items()}
    write_rtr2(pb, seqs_b, B_perm, Hb, kb, [100 + int(x) for x in range(n_seq)], rng)
    kinds = {r: ("model" if r <= 16 else "repo") for r in range(1, n_seq + 1)}      # two kinds, exercises the per-kind report
    rep = run(pa, Ha, pb, Hb, out, top=0, coarse_pca=d + 4, test_frac=0.25, val_frac=0.2, min_requests=4, kinds=kinds)
    per = rep["split"]["per_kind"]
    split_rows_ok = (set(per) == {"model", "repo"} and sum(sum(v["rows"].values()) for v in per.values()) == rep["rows"]["common"]
                     and all(per[k]["requests"]["test"] > 0 for k in per))
    print("SELFTEST split per kind (requests / rows): %s; sums equal the rows: %s" % (
        {k: (v["requests"], v["rows"]) for k, v in per.items()}, split_rows_ok))
    got = {(p["a_layer"], p["b_layer"]) for p in rep["pairs"][:len(planted)]}
    ok_pairs = got == planted
    planted_r2 = [p["fwd"]["test_r2"] for p in rep["pairs"] if (p["a_layer"], p["b_layer"]) in planted]
    other_r2 = [p["fwd"]["test_r2"] for p in rep["pairs"] if (p["a_layer"], p["b_layer"]) not in planted]
    print("SELFTEST top-%d pairs == planted: %s" % (len(planted), ok_pairs))
    print("SELFTEST planted fwd test R2: %s" % ["%.3f" % v for v in planted_r2])
    print("SELFTEST other pairs' fwd test R2 (max): %s" % ("%.3f" % max(other_r2) if other_r2 else "n/a"))
    stream_ok = fit_rr_stream_selftest()
    print("SELFTEST streamed fit == in-memory fit:", stream_ok)
    good = (ok_pairs and min(planted_r2) > 0.95 and stream_ok and split_rows_ok and selftest_split(os.path.join(out, "split"))
            and selftest_items2(os.path.join(out, "items2")))
    print("SELFTEST", "PASS" if good else "FAIL")
    return 0 if good else 1


def parse_layers(spec):
    """'12-27' / '0,3,12-15' -> the set of layer numbers (None: every layer)."""
    if spec is None:
        return None
    out = set()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-")
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(part))
    return out or None


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "pairs":
        ap = argparse.ArgumentParser(prog="align.py pairs", description=cmd_pairs.__doc__)
        ap.add_argument("--a", required=True, help="host recording (RTR2)")
        ap.add_argument("--a-h", type=int, default=None, help="host width (default: from --a-gguf, else inferred from the records)")
        ap.add_argument("--a-gguf", default=None, help="glob of the host's GGUF files (its n_embd)")
        ap.add_argument("--b", required=True, help="donor recording (RTR2)")
        ap.add_argument("--b-h", type=int, default=None)
        ap.add_argument("--b-gguf", default=None)
        ap.add_argument("--out", default=None, help="optional JSON of the per-request table")
        return cmd_pairs(ap.parse_args(argv[1:]))
    if argv and argv[0] == "decode-vs-prompt":
        ap = argparse.ArgumentParser(prog="align.py decode-vs-prompt", description=decode_vs_prompt.__doc__)
        ap.add_argument("--trace", required=True, help="RTR2 trace with decode windows and token records (the generation)")
        ap.add_argument("--replay", required=True, help="RTR2 prompt recording of the same text (record_pair.py replay)")
        ap.add_argument("--h", type=int, default=None, help="width of both files (default: from --gguf, else inferred)")
        ap.add_argument("--gguf", default=None)
        ap.add_argument("--max-windows", type=int, default=64)
        ap.add_argument("--out", default=None)
        return cmd_decode_vs_prompt(ap.parse_args(argv[1:]))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", help="host recording (RTR2)")
    ap.add_argument("--a-h", type=int, default=None, help="host width (default: GGUF, else inferred from the records)")
    ap.add_argument("--b", help="donor recording (RTR2)")
    ap.add_argument("--b-h", type=int, default=None, help="donor width (default: GGUF, else inferred from the records)")
    ap.add_argument("--out", default="/mnt/nvme/strata-data/qdh/align", help="output directory (report.json, maps/)")
    ap.add_argument("--top", type=int, default=0, help="refine the best donor partner of the first N host layers (0: every host layer)")
    ap.add_argument("--coarse-pca", type=int, default=128, help="PCA dims for the coarse scan")
    ap.add_argument("--test-frac", type=float, default=0.25, help="share of requests held out")
    ap.add_argument("--val-frac", type=float, default=0.2, help="share of the training requests used to pick the penalty")
    ap.add_argument("--factor-rank", type=int, default=0, help="also write the low-rank factors U [d_in, r], V [r, d_out] of this rank "
                    "(maps/<tag>_fwd_U.npy ...): W = U V; 0: none")
    ap.add_argument("--split", choices=("hash", "order"), default="hash",
                    help="hash: stratified by kind, the prompt groups cut by a hash of their name (default); order: consecutive blocks by "
                         "request number (the first run's split)")
    ap.add_argument("--kinds", default=None, help="the kind sidecar of the replay (kind, prompt group per request; record_pair.py kinds)")
    ap.add_argument("--a-layers", default=None, help="only these host layers, e.g. '12-27' or '0,3,12-15' (default: every layer)")
    ap.add_argument("--b-layers", default=None, help="only these donor layers, same format")
    ap.add_argument("--split-seed", type=int, default=0, help="salt of the hash of the groups (another seed, another split)")
    ap.add_argument("--chunk", type=int, default=CHUNK, help="rows per streamed block (memory)")
    ap.add_argument("--selftest", action="store_true", help="run the synthetic test (writes its files under --out)")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest(args.out)
    if not args.a or not args.b:
        ap.error("--a and --b are required (or --selftest, or the subcommands pairs / decode-vs-prompt)")
    Ha, _ = resolve_width(args.a, args.a_h, None)
    Hb, _ = resolve_width(args.b, args.b_h, None)
    kinds, groups = read_sidecar(args.kinds) if args.kinds else (None, None)
    run(args.a, Ha, args.b, Hb, args.out, args.top, args.coarse_pca, args.test_frac, args.val_frac,
        seed=args.split_seed, factor_rank=args.factor_rank, chunk=args.chunk, split=args.split, kinds=kinds, groups=groups,
        a_keep=parse_layers(args.a_layers), b_keep=parse_layers(args.b_layers))
    return 0


if __name__ == "__main__":
    sys.exit(main())
