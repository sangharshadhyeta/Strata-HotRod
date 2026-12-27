#!/usr/bin/env python3
"""rewrite_ds_tokens.py - the DS rewrite: pair each DS (donor) replay request to the host's request for the same
conversation, then rewrite every DS prefill record's token id + pos to the host's at the aligned position, so
align.py can fit the maps on the two engines' router states of the SAME tokens.

The position map is the union of two alignments (qdh_hetero's rewrite_ds_tokens3.py, with its `tok` shadowing bug
fixed):
  - fragment difflib (v1): equal runs of decoded token fragments map DS token k to host token j1+k;
  - character offsets (v2): both token sequences are decoded to their concatenated fragment bytes, the shared region
    is located with difflib on those bytes, and every host token inside an equal block maps to the DS token whose
    byte span overlaps the same characters the most.  The tokenizers differ in segmentation, not in the text, so
    this maps far more positions than exact-fragment difflib (on window A's word-salad replay: v1 126/1024,
    v2 200/846; the discovery prompts shared only 6-38 chars per request).

Requests are paired by decoded-fragment overlap: the DS request whose fragments overlap the host request's the most
(at least --min-frag shared fragments) is its pair.  The rewritten trace keeps the RTR2 format the recorders write:
magic "RTR2", request headers <IHHI (req, 0xFFFE, 0, n_prompt), picks <IHBB (req, 0xFFFF, n, 0) + n i32, prefill
<IHHHBB (req, 0xFFFD, layer, n_tok, k, 0) then per token <ii (pos, tok) + u16[H] x + i16[k] ids; a record with an
unknown marker is skipped by its size.

Streaming (baby step 22, fix d): the traces are gigabytes (the dense pair: ~4.7 GB host + ~8.8 GB donor).  The first
pass over each trace keeps only what the pairing needs - the layer-0 records' (pos, tok) per request (the x rows and
the other layers are skipped by size, never loaded) - and the second pass streams the donor trace to the output one
record at a time, token by token (a record whose request is not paired is copied by size).  Peak memory is the
tokenizers plus the layer-0 pos/tok lists and the position maps: a few hundred MB, not the ~13.5 GB of raw records
the first version held in RAM.

Usage:
  rewrite_ds_tokens.py --ds-trace ds_trace.rtr2 --host-trace host_trace.rtr2 --out ds_trace_qwen.rtr2 \
      --ds-tokenizer PACK/tokenizer --host-tokenizer HOSTPACK/tokenizer
  (--strata-tools defaults to /home/Projects/hotrod/Strata/tools, where strata_tokenizer.py lives)
"""
import argparse
import collections
import difflib
import json
import os
import struct
import sys

DS_H = 5120
HOST_H = 2048


def stream_layer0(path, H):
    """Yield (req, [(pos, tok)]) for each layer-0 prefill record, in file order; every other record is skipped by
    size (the x rows are never loaded)."""
    with open(path, "rb") as f:
        assert f.read(4) == b"RTR2"
        while True:
            head = f.read(6)
            if len(head) < 6:
                break
            req, marker = struct.unpack("<IH", head)
            if marker == 0xFFFD:
                layer, nt = struct.unpack("<HH", f.read(4))
                k, _ = struct.unpack("<BB", f.read(2))
                stride = 8 + 2 * H + 2 * k
                if layer == 0:
                    toks = []
                    for _ in range(nt):
                        pos, tok = struct.unpack("<ii", f.read(8))
                        f.seek(2 * H + 2 * k, 1)
                        toks.append((pos, tok))
                    yield req, toks
                else:
                    f.seek(nt * stride, 1)
            elif marker == 0xFFFE:
                f.read(6)
            elif marker == 0xFFFF:
                nt, _ = struct.unpack("<BB", f.read(2))
                f.read(4 * nt)
            else:
                nt, k = struct.unpack("<BB", f.read(2))
                f.seek(nt * (2 * H + 2 * k), 1)


def layer0(path, H):
    """req -> the request's layer-0 tokens sorted by pos (the first layer-0 record of the request)."""
    out = {}
    for req, toks in stream_layer0(path, H):
        if req not in out:
            out[req] = sorted(toks, key=lambda t: t[0])
    return out


def norm(bs):
    return bs.replace(b"\xe2\x96\x81", b" ").replace(b"\xc2\xa0", b" ").decode("utf-8", "replace").strip()


def frags(tok, toks):
    out = []
    for pos, t in toks:
        try:
            out.append(norm(tok.token_bytes(t)))
        except Exception:
            out.append("\x00")
    return out


def spans_of(tok, toks):
    """(concatenated fragment bytes, [(start, end)] byte span of each token)."""
    bs = []
    for pos, t in toks:
        try:
            bs.append(tok.token_bytes(t))
        except Exception:
            bs.append(b"")
    sp, at = [], 0
    for b in bs:
        sp.append((at, at + len(b)))
        at += len(b)
    return b"".join(bs), sp


def load_tokenizer(path, pre):
    sys.path.insert(0, os.environ.get("STRATA_TOOLS", "/home/Projects/hotrod/Strata/tools"))
    import strata_tokenizer as ST
    vocab = json.loads(open(os.path.join(path, "vocab.json")).read())
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    merges = open(os.path.join(path, "merges.txt")).read().split("\n")
    types = json.loads(open(os.path.join(path, "token_type.json")).read())
    tj = json.loads(open(os.path.join(path, "tokenizer.json")).read())
    return ST.Tokenizer(tokens, merges, types, pre=tj.get("pre", pre), special_ids=tj.get("special_ids"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ds-trace", required=True)
    ap.add_argument("--host-trace", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ds-tokenizer", required=True)
    ap.add_argument("--host-tokenizer", required=True)
    ap.add_argument("--min-frag", type=int, default=4, help="min shared fragments to pair a DS request to a host one")
    ap.add_argument("--min-block", type=int, default=6,
                    help="ignore char-equal blocks shorter than this (template preamble noise)")
    args = ap.parse_args()

    ds_tok = load_tokenizer(args.ds_tokenizer, "qwen35")
    host_tok = load_tokenizer(args.host_tokenizer, "qwen35")

    # pass 1: the layer-0 (pos, tok) of both traces (the pairing's only input), then the pairing and the maps
    ds_l0, host_l0 = layer0(args.ds_trace, DS_H), layer0(args.host_trace, HOST_H)
    print("DS requests with layer-0 records: %d; host: %d" % (len(ds_l0), len(host_l0)))

    host_fr = {r: frags(host_tok, toks) for r, toks in host_l0.items()}
    host_cnt = {r: collections.Counter(f) for r, f in host_fr.items()}

    pair = {}
    for r, toks in ds_l0.items():
        cf = collections.Counter(frags(ds_tok, toks))
        best, bn = None, 0
        for hr, hc in host_cnt.items():
            n = sum((cf & hc).values())
            if n > bn:
                best, bn = hr, n
        if best is not None and bn >= args.min_frag:
            pair[r] = best
    print("paired %d DS requests to host requests" % len(pair))

    posmap, mapped_total, host_total = {}, 0, 0
    for r, hr in sorted(pair.items()):
        # v2: character-offset map on the concatenated fragment bytes (ds pos -> (host pos, host tok))
        ht, hsp = spans_of(host_tok, host_l0[hr])
        dt, dsp = spans_of(ds_tok, ds_l0[r])
        sm = difflib.SequenceMatcher(None, ht, dt, autojunk=False)
        m = {}
        # v1: equal fragment runs, DS token i1+k <-> host token j1+k
        f1 = difflib.SequenceMatcher(None, [norm(ds_tok.token_bytes(t)) for _, t in ds_l0[r]],
                                     [norm(host_tok.token_bytes(t)) for _, t in host_l0[hr]], autojunk=False)
        for tag, i1, i2, j1, j2 in f1.get_opcodes():
            if tag == "equal":
                for k in range(i2 - i1):
                    m[ds_l0[r][i1 + k][0]] = (host_l0[hr][j1 + k][0], host_l0[hr][j1 + k][1])
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            for hi, (hs, he) in enumerate(hsp):
                if he <= hs or not (i1 <= hs < i2):
                    continue           # host token not inside the equal block (or empty)
                ds_lo = j1 + (hs - i1)
                ds_hi = ds_lo + (he - hs)
                # the DS token whose span overlaps [ds_lo, ds_hi) the most
                best, bo = None, 0
                for di, (s, e) in enumerate(dsp):
                    ov = min(e, ds_hi) - max(s, ds_lo)
                    if ov > bo:
                        best, bo = di, ov
                if best is None or bo <= 0:
                    continue
                dpos = ds_l0[r][best][0]
                if dpos in m:
                    continue           # two host tokens landed on the same DS token: keep the first
                m[dpos] = (host_l0[hr][hi][0], host_l0[hr][hi][1])
        posmap[r] = m
        mapped_total += len(m)
        host_total += len(host_l0[hr])
    print("mapped %d/%d host tokens to DS rows (per-request: %s)" %
          (mapped_total, host_total, {r: len(posmap[r]) for r in sorted(pair)}))

    # pass 2: stream the donor trace to the output, one record at a time (an unpaired request's records copied by size)
    rewritten = 0
    with open(args.ds_trace, "rb") as f, open(args.out, "wb") as out:
        out.write(f.read(4))
        while True:
            head = f.read(6)
            if len(head) < 6:
                break
            req, marker = struct.unpack("<IH", head)
            if marker == 0xFFFE:
                zero, np_ = struct.unpack("<HI", f.read(6))
                out.write(head + struct.pack("<HI", zero, np_))
            elif marker == 0xFFFF:
                nt, zero = struct.unpack("<BB", f.read(2))
                ids = struct.unpack("<%di" % nt, f.read(4 * nt))
                out.write(head + struct.pack("<BB", nt, zero))
                for i in ids:
                    out.write(struct.pack("<i", i))
            elif marker == 0xFFFD:
                layer, nt = struct.unpack("<HH", f.read(4))
                k, zero = struct.unpack("<BB", f.read(2))
                out.write(head + struct.pack("<HHBB", layer, nt, k, zero))
                m = posmap.get(req, {})
                stride = 8 + 2 * DS_H + 2 * k
                if not m:
                    f.seek(nt * stride, 1)
                    continue
                for _ in range(nt):
                    pos, tok = struct.unpack("<ii", f.read(8))
                    x = f.read(2 * DS_H)
                    ids = struct.unpack("<%dh" % k, f.read(2 * k))
                    if pos in m:
                        pos, tok = m[pos]
                        rewritten += 1
                    out.write(struct.pack("<ii", pos, tok))
                    out.write(x)
                    for i in ids:
                        out.write(struct.pack("<h", i))
            else:
                nt, k = struct.unpack("<BB", f.read(2))
                out.write(head + struct.pack("<BB", nt, k))
                f.seek(nt * (2 * DS_H + 2 * k), 1)
                out.write(f.read(nt * (2 * DS_H + 2 * k)))
    print("wrote %s (%d tokens rewritten)" % (args.out, rewritten))
    return 0


if __name__ == "__main__":
    sys.exit(main())