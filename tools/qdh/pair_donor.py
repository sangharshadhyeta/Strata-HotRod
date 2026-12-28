#!/usr/bin/env python3
"""pair_donor.py - baby step 27's donor-state pairing: the donor token index of each host token position.

The host and the donor read the SAME text with DIFFERENT tokenizers, so their token positions differ.  The donor engine's
state dump (DS4_DUMP_H) holds one state per DONOR token; the host's row hooks at a HOST position.  This tool tokenizes
the shared text with both tokenizers, gives every token its character span (the bytes of its decoded fragment), and maps
each host position to the donor token whose span overlaps the host token's characters the most.  A host token with no
overlap takes the nearest earlier donor token that has one (the first few tokens of a text often differ in segmentation);
positions with no donor token at all get -1 (the row's donor input is then zero).

Outputs (written to --out-dir):
  donor_idx.bin   [n_host] int32: the donor token index of each host position (-1: none)
  host_ids.bin    [n_host] int32: the host's tokens (the stream the host engine reads)
  donor_ids.bin   [n_donor] int32: the donor's tokens (the stream the donor engine reads, --ids @file)
  pair_report.txt the counts and a few examples

Usage:
  pair_donor.py --host-tokenizer PACK/tokenizer --donor-tokenizer PACK/tokenizer --text concat_text.txt --out-dir DIR
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys

from tokenizers import Tokenizer, models


def load_bpe(d):
    vocab = json.load(open(os.path.join(d, "vocab.json")))
    merges = []
    with open(os.path.join(d, "merges.txt")) as f:
        for line in f:
            if line.startswith("#"):
                continue
            a, b = line.split()
            merges.append((a, b))
    return Tokenizer(models.BPE(vocab, merges))


def spans(tok, ids):
    """[(start, end)] character spans of each token: the fragment bytes of token i cover the text the tokenizer's
    decode of the whole sequence produces at that point.  A token whose fragment is empty (a boundary token) keeps the
    span of the previous token's end."""
    out = []
    pos = 0
    prev_end = 0
    for i, t in enumerate(ids):
        frag = tok.decode([t])
        b = len(frag.encode("utf-8"))
        if b == 0:
            out.append((prev_end, prev_end))
            continue
        out.append((pos, pos + b))
        pos += b
        prev_end = pos
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host-tokenizer", required=True)
    ap.add_argument("--donor-tokenizer", required=True)
    ap.add_argument("--text", required=True, help="the text BOTH engines read (the same bytes)")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    text = open(a.text, "rb").read().decode("utf-8")
    tokh = load_bpe(a.host_tokenizer)
    tokd = load_bpe(a.donor_tokenizer)
    hid = tokh.encode(text).ids
    did = tokd.encode(text).ids
    sh = spans(tokh, hid)
    sd = spans(tokd, did)
    print("host %d tokens, donor %d tokens, %d chars" % (len(hid), len(did), len(text.encode("utf-8"))), flush=True)

    # for each host token, the donor token with the largest character overlap.  Both sequences advance through the
    # text, so the donor candidates of a host token are near the bisect position of its span (a small window each side
    # covers segmentation differences).
    import bisect

    d_starts = [s for s, _ in sd]
    idx = []
    exact = partial = 0
    last_good = 0
    for (hs, he) in sh:
        lo = max(0, bisect.bisect_right(d_starts, hs) - 8)
        hi = min(len(sd), bisect.bisect_left(d_starts, he) + 8)
        best, best_ov = last_good, 0
        for j in range(lo, hi):
            ds, de = sd[j]
            ov = min(he, de) - max(hs, ds)
            if ov > best_ov:
                best, best_ov = j, ov
        if best_ov == 0:
            best = last_good
        elif best_ov >= min(he - hs, sd[best][1] - sd[best][0]):
            exact += 1
        else:
            partial += 1
        if best_ov > 0:
            last_good = best
        idx.append(best)

    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "donor_idx.bin"), "wb") as f:
        f.write(struct.pack("<%di" % len(idx), *idx))
    with open(os.path.join(a.out_dir, "host_ids.bin"), "wb") as f:
        f.write(struct.pack("<%di" % len(hid), *hid))
    with open(os.path.join(a.out_dir, "donor_ids.bin"), "wb") as f:
        f.write(struct.pack("<%di" % len(did), *did))
    open(os.path.join(a.out_dir, "donor_ids.txt"), "w").write(",".join(map(str, did)))
    open(os.path.join(a.out_dir, "host_ids.txt"), "w").write(",".join(map(str, hid)))
    rep = ["host %d tokens, donor %d tokens" % (len(hid), len(did)),
           "exact span match: %d, partial: %d, no overlap (nearest earlier): %d" % (exact, partial, len(idx) - exact - partial),
           "first 20 host -> donor: %s" % idx[:20],
           "last 10 host -> donor: %s" % idx[-10:]]
    open(os.path.join(a.out_dir, "pair_report.txt"), "w").write("\n".join(rep) + "\n")
    print("\n".join(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())