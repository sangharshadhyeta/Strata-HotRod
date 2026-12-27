#!/usr/bin/env python3
"""Baby step 26: the SUPPORTED map for the looping layers (12-27), with the staleness variants.

The supported map (the plan's 27 Dec measurement): the forward map need not work from the host state alone - its inputs
are the host state for this token AND the donor's own state at the last position it read, so it only has to work out
what changed.  This tool fits, per host layer and its donor partner:

  - host alone:        [host(t)]
  - supported, k back: [host(t), donor(t-k)]   for k = 0 (the same token), 1, 2, 4, 8
  - donor old alone:   [donor(t-k)]
  - unrelated null:    [host(t), donor'(t-k)]  with donor' the donor state at the same position of an UNRELATED request

The donor state enters as its top --pca principal components (the owner's design: 1024), the basis fitted on the
training rows of the donor's own state at the same token.  The fit is the same reduced-rank ridge as align.py
(align.fit_rr: PCA subspace of the input, ranks x lambda grid, penalty on a validation tail), the split is by request
(align.split_stratified; without a kinds sidecar every request is its own group), and the held-out R2 is align.r2 on
the held-out requests' rows.  The partners come from an align.py report (--align-report, its best donor layer per host
layer) or are the identity (host L -> donor L).

Usage:
  /home/Projects/hotrod/Strata/.venv/bin/python tools/qdh/supported_map.py \
      --a host_trace_loop.rtr2 --b ds_trace_loop_qwen.rtr2 --a-h 2048 --b-h 5120 \
      --layers 12-27 [--align-report align_loop/report.json] [--pca 1024] [--stale 1,2,4,8] \
      --out DIR
Writes report.json and summary.md (the table below) under --out, and the .npy of every fitted map (predict rule:
(X - in_mean) @ W + out_mean, as align.py).  numpy only, CPU.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import align as A   # noqa: E402  (the sibling module: read_rtr2, pair_recordings, fit_rr, ...)

KEY = A.KEY


def donor_stale_rows(recB: dict, layer: int, idx: np.ndarray, Xall: np.ndarray, b2a: dict, posmap: dict,
                     common: np.ndarray, ks):
    """The donor's state at k positions back, per common row.  common keys are the host side's (reqA * KEY + posA); for each
    row the donor request is the one matched to that host request, and the donor position of host position p is the
    inverted position map of that request.  Xall [n, Hb] is the donor layer's state at the same token, in the common
    order (the rows idx).  Returns {k: (D [n, Hb] float32, have [n] bool)} - D rows without a match are zero and `have`
    says which rows have one (the fits drop them)."""
    Hb = recB["H"]
    n = len(common)
    reqA = common // KEY
    posA = (common % KEY).astype(np.int64)
    rowsB_req = recB[layer]["req"][idx].tolist()
    rowsB_pos = recB[layer]["pos"][idx].tolist()
    drow = {(int(r), int(p)): i for i, (r, p) in enumerate(zip(rowsB_req, rowsB_pos))}
    inv = {rb: {pa: pb for pb, pa in pm.items()} for rb, pm in posmap.items()}   # {donor req: {host pos: donor pos}}
    a2b = {}
    for rb, ra in b2a.items():
        a2b.setdefault(ra, rb)
    out = {}
    for k in ks:
        D = np.zeros((n, Hb), np.float32)
        have = np.zeros(n, bool)
        for i in range(n):
            rb = a2b.get(int(reqA[i]))
            if rb is None:
                continue
            pb = inv.get(rb, {}).get(int(posA[i]) - k)
            j = drow.get((int(rb), int(pb))) if pb is not None else None
            if j is not None:
                D[i] = Xall[j]
                have[i] = True
        out[k] = (D, have)
    return out


def null_donor_rows(Xall: np.ndarray, recB: dict, layer: int, idx: np.ndarray, b2a: dict, posmap: dict,
                    common: np.ndarray, reqs_sorted: list, k):
    """The unrelated-text null: donor' (t-k) - the donor state at the same host position (k back) of a DIFFERENT request
    (the next request in sorted order that has that position; else the nearest position it has).  Returns (Dnull [n, Hb], have)."""
    n = len(common)
    posA = (common % KEY).astype(np.int64)
    reqA = common // KEY
    a2b = {}
    for rb, ra in b2a.items():
        a2b.setdefault(ra, rb)
    inv = {rb: {pa: pb for pb, pa in pm.items()} for rb, pm in posmap.items()}
    rowsB_req = recB[layer]["req"][idx].tolist()
    rowsB_pos = recB[layer]["pos"][idx].tolist()
    drow = {(int(r), int(p)): i for i, (r, p) in enumerate(zip(rowsB_req, rowsB_pos))}
    Dn = np.zeros((n, Xall.shape[1]), np.float32)
    haven = np.zeros(n, bool)
    nxt = {r: reqs_sorted[(i + 1) % len(reqs_sorted)] for i, r in enumerate(reqs_sorted)}
    for i in range(n):
        r2 = nxt.get(int(reqA[i]))
        rb2 = a2b.get(r2)
        if rb2 is None:
            continue
        pm = inv.get(rb2, {})
        p = int(posA[i]) - k
        pb = pm.get(p)
        if pb is None:   # the other request is shorter: the nearest position it has
            if not pm:
                continue
            pb = pm[min(pm.keys(), key=lambda q: abs(q - p))]
        j = drow.get((int(rb2), int(pb)))
        if j is not None:
            Dn[i] = Xall[j]
            haven[i] = True
    return Dn, haven


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="host recording (RTR2)")
    ap.add_argument("--b", required=True, help="donor recording (RTR2, tokens rewritten to the host's)")
    ap.add_argument("--a-h", type=int, required=True)
    ap.add_argument("--b-h", type=int, required=True)
    ap.add_argument("--layers", default="12-27", help="the looping layers, e.g. '12-27'")
    ap.add_argument("--align-report", default=None, help="an align.py report.json: the partners (best donor layer per host layer)")
    ap.add_argument("--pca", type=int, default=1024, help="the donor state's principal components (the owner's design: 1024)")
    ap.add_argument("--stale", default="1,2,4,8", help="the staleness variants, tokens back")
    ap.add_argument("--test-frac", type=float, default=0.25)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    keep = A.parse_layers(args.layers)
    ks = sorted(set([0] + [int(x) for x in args.stale.split(",") if x.strip()]))
    # the host trace is cut to the looping layers; the donor trace keeps ALL its layers (a host layer's partner may
    # sit outside the host range, e.g. host L27 <-> donor L11)
    recA, recB = A.read_rtr2(args.a, args.a_h, keep), A.read_rtr2(args.b, args.b_h)
    la, lb = A.layers_of(recA), A.layers_of(recB)
    partners = {}
    if args.align_report:
        rep = json.load(open(args.align_report))
        for p in rep["pairs"]:
            partners[p["a_layer"]] = p["b_layer"]
    layers = la
    for l in layers:
        partners.setdefault(l, min(lb, key=lambda m: abs(m - l)))

    m, idxA, idxB, common = A.pair_recordings(recA, recB)
    b2a, posmap = m["map"], m["pos"]
    keyA = common // KEY
    reqs = sorted(set(keyA.tolist()))
    groups = {r: "req:%d" % r for r in reqs}
    train, val, test = A.split_stratified(reqs, groups, {}, args.test_frac, args.val_frac, args.split_seed)
    codes = np.full(len(common), -1, np.int8)
    for code, rs in ((A.TR, train), (A.VA, val), (A.TE, test)):
        codes[np.isin(keyA, list(rs))] = code
    print("paired %d requests (%d ambiguous, %d unmatched donor); %d common rows; train %d val %d test %d requests"
          % (len(b2a), m["ambiguous"], m["unmatched_b"], len(common), len(train), len(val), len(test)), flush=True)

    os.makedirs(args.out, exist_ok=True)
    tr = codes == A.TR
    report = {"params": {"layers": args.layers, "pca": args.pca, "stale": ks, "test_frac": args.test_frac,
                         "split_seed": args.split_seed, "align_report": args.align_report},
              "rows": {"common": int(len(common)), "train_requests": len(train), "val_requests": len(val),
                       "test_requests": len(test)},
              "layers": {}}
    lines = ["# The supported map on the looping layers (held-out R2)", ""]
    lines.append("host L -> donor M | partner source | rows (test) | host alone | supp k=0 (same token) | " +
                 " | ".join("supp k=%d" % k for k in ks if k) + " | donor alone k=1 | null k=1 | null k=0")
    lines.append("")
    for L in layers:
        M = partners[L]
        if M not in lb:
            continue
        t1 = time.time()
        Xh = A.x_of(recA, L, idxA[L])                       # [n, Ha] float32, the host state at the token
        Y = A.x_of(recB, M, idxB[M])                        # [n, Hb] float32, the donor state at the same token
        Dk = donor_stale_rows(recB, M, idxB[M], Y, b2a, posmap, common, ks)
        # the donor state's PCA basis (the owner's design: the donor state enters as its top components)
        mu, V = A.pca_basis(Y[tr], args.pca)
        # baby step 27: save the basis, so the engine's supported-map row projects the LIVE donor state with the same coordinates
        # the map was fitted with (the donor engine's dump is not this trace's rows)
        np.save(os.path.join(args.out, "L%02d_M%02d_pca_mu.npy" % (L, M)), mu)
        np.save(os.path.join(args.out, "L%02d_M%02d_pca_V.npy" % (L, M)), V)
        Yp = (Y - mu) @ V                                   # [n, p] the same-token donor state in PCA coordinates

        def fit(X, mask=None):
            mk = np.ones(len(common), bool) if mask is None else mask
            idx = np.flatnonzero(mk)
            sub = X[idx]
            c = codes[idx]
            Xt, Yt = sub[c == A.TR], Y[idx[c == A.TR]]
            Xv, Yv = sub[c == A.VA], Y[idx[c == A.VA]]
            Xe, Ye = sub[c == A.TE], Y[idx[c == A.TE]]
            if len(Xt) < 8 or not len(Xe):
                return None
            st, W, im, om = A.fit_rr(Xt, Yt, Xv, Yv, Xe, Ye)
            return st, W, im, om

        res = {}
        ones = np.ones(len(common), bool)

        def run(name, X, mask):
            f = fit(X, mask)
            if f is not None:
                st, W, im, om = f
                res[name] = {k: v for k, v in st.items() if k != "rank_val_r2"}
                res[name]["rows_test"] = int((codes == A.TE).sum())
                tag = "L%02d_M%02d_%s" % (L, M, name)
                np.save(os.path.join(args.out, tag + "_W.npy"), W)
                np.save(os.path.join(args.out, tag + "_in_mean.npy"), im)
                np.save(os.path.join(args.out, tag + "_out_mean.npy"), om)
                print("  L%02d->M%02d %-16s test R2 %.3f (val %.3f, rank %d, lambda %g, %.0fs)"
                      % (L, M, name, st["test_r2"], st["val_r2"], st["rank"], st["lambda"], time.time() - t1), flush=True)

        run("host_alone", Xh, ones)
        run("donor_alone_k0", Yp, ones)
        Dn0, hn0 = null_donor_rows(Y, recB, M, idxB[M], b2a, posmap, common, reqs, 0)
        run("null_k0", np.hstack([Xh, Dn0 @ V]), hn0)
        del Dn0
        for k in ks:
            D, have = Dk[k]
            Dp = (D - mu) @ V
            run("supp_k%d" % k, np.hstack([Xh, Dp]), have)
            run("donor_alone_k%d" % k, Dp, have)
            del Dp
            if k != 0:
                Dn, hn = null_donor_rows(Y, recB, M, idxB[M], b2a, posmap, common, reqs, k)
                run("null_k%d" % k, np.hstack([Xh, Dn @ V]), hn)
                del Dn
        report["layers"][str(L)] = {"donor_layer": M, "variants": res}
        nte = int((codes == A.TE).sum())

        def g(name, key="test_r2"):
            v = res.get(name)
            return ("%s" % v[key]) if v else "n/a"
        lines.append("%d -> %d | %s | %d | %s | %s | %s | %s | %s | %s" % (
            L, M, "align report" if args.align_report else "identity", nte,
            g("host_alone"), g("supp_k0"),
            " | ".join(g("supp_k%d" % k) for k in ks if k),
            g("donor_alone_k1"), g("null_k1"), g("null_k0")))
    with open(os.path.join(args.out, "report.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    with open(os.path.join(args.out, "summary.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("supported_map done in %.0fs -> %s" % (time.time() - t0, args.out))


if __name__ == "__main__":
    main()