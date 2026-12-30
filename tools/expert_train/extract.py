#!/usr/bin/env python3
"""Extract the last-layer training rows of the 15 Dec recording, one file per source text (no engine, CPU only).

Reads the GRADL / GRADF records through tools/router_grad/stage_a.iter_chunks (the same reader the router gradient uses).
The recording has 20 requests: 5 source texts (segments) x 4 prefix lengths (256/512/768/1000 tokens). The four lengths
of one text are prefixes of the same text, so only the 1000-token request (999 prefill rows) of each text is kept; the
shorter ones would repeat its rows. Cross-validation is by text (segment), never by prefix.

Output per text: <out>/text_<segment>.npz with X (router input = expert input, f32 [n, N]), R (residual after layer 39,
f32 [n, HC, N]), inj (f32 [n, HC]), tok (int32 [n]), ids (int32 [n, K], the router picks), rec_loss (the engine's recorded
summed CE over the chunk, from losses.json, for the check).
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "router_grad"))
import stage_a as sa  # noqa: E402

LAYER = 39


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--losses", required=True, help="losses.json of the same recording (engine CE per chunk)")
    ap.add_argument("--prompt-index", required=True, help="prompt/index.json of the recording (segment per request)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    with open(a.losses) as f:
        rec = {c["request"]: c for c in json.load(f)["chunks"]}
    with open(a.prompt_index) as f:
        reqs = json.load(f)["requests"]
    head = sa.GgufHead(a.gguf)
    n_kept = 0
    for ch in sa.iter_chunks(a.trace, head.n_embd, head.hc, 256):
        meta = reqs[ch.request - 1]
        if meta["tokens"] != 1000:
            continue                      # the shorter prefixes repeat the same text's rows
        if not bool(ch.has_x.all()):
            raise SystemExit("request %d: rows without router input x" % ch.request)
        seg = meta["segment"]
        np.savez(os.path.join(a.out, "text_%s.npz" % seg), X=ch.X.astype(np.float32), R=ch.R.astype(np.float32),
                 inj=ch.inj.astype(np.float32), tok=ch.tok.astype(np.int32), ids=ch.ids.astype(np.int32),
                 rec_loss=np.float64(rec[ch.request]["loss"]), request=np.int64(ch.request), pos=ch.pos.astype(np.int32))
        print("kept request %d segment %s rows %d rec_loss %.4f" % (ch.request, seg, ch.n, rec[ch.request]["loss"]), flush=True)
        n_kept += 1
    if n_kept != 5:
        raise SystemExit("expected 5 texts, got %d" % n_kept)
    return 0


if __name__ == "__main__":
    sys.exit(main())
