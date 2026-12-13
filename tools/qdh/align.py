#!/usr/bin/env python3
"""QDH phase 2, step 1 (correspondence): which 35B layer's MoE input corresponds to which QFN layer's, and the maps.

Inputs are two recordings of the same token sequences in the RTR2 router-trace layout that the engine writes with
STRATA_ROUTER_TRACE=<file> STRATA_ROUTER_TRACE_PREFILL=1 (see tools/predictor/trace_reader.py and SPEC-qdh-phase2.md):
for every MoE layer and prompt chunk, per sampled token: i32 pos | i32 token id | u16[H] bf16 MoE input | i16[k] routed ids.
The 35B side is written by the same layout from its llama.cpp reference run (H = 2048, k = 8); QFN's H = 2560, k = 10.

What it does
  1. reads both files; pairs requests by their token sequences (voting on (pos, token) keys, so request numbers may differ);
  2. keeps the (request, pos) rows present in every layer of both files (the same tokens on both sides, by construction);
  3. splits by request: train (with a validation tail for the ridge penalty) and test (held out, whole requests);
  4. coarse scan: every 35B layer x every QFN layer, ridge on a per-layer PCA (--coarse-pca dims), score = mean held-out R^2
     of the two directions; 40 x 48 pairs cost a few seconds;
  5. refine the best coarse partner of every host layer (--top N: only the first N) with a reduced-rank ridge in both directions
     (host -> donor and donor -> host).  Candidates: PCA ranks 64/128/256/512 and the full width, times a lambda grid; the pair
     with the best VALIDATION R^2 is kept, and its held-out R^2 is reported.  The map is written full width (V_r B_r), so the
     six .npy per pair keep their shape and the predict rule (X - in_mean) @ W + out_mean;
  6. reports held-out R^2 (variance-weighted), mean cosine and relative error, and a null floor (the same fit with the
     target rows shuffled, its own rank chosen the same way); writes report.json, summary.md (one page: the table and the
     verdict per host layer) and the map matrices (.npy) under --out.

Usage
  align.py --a REC_35B --a-h 2048 --b REC_QFN --b-h 2560 --out DIR [--top 0] [--coarse-pca 128]
  align.py --selftest [--out DIR]          synthetic recordings with a planted layer correspondence and linear maps

numpy only, CPU.  Run with:  /home/Projects/Strata/.venv/bin/python tools/qdh/align.py ...
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
import struct
import sys
import time
from collections import Counter, defaultdict

import numpy as np

print = functools.partial(print, flush=True)   # progress is read from a log file while it runs

MARK_TOKENS, MARK_REQUEST, MARK_PREFILL = 0xFFFF, 0xFFFE, 0xFFFD
KEY = 1 << 24          # pos < 16M: key = request * KEY + pos
LAMBDAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)   # ridge penalty, relative to the mean eigenvalue of the fitted subspace
RANKS = (64, 128, 256, 512)   # reduced-rank candidates (PCA subspace of the input); the full width is always a candidate too
VERDICT_BAR, NULL_BAR = 0.5, 0.05   # the M1 bar of docs/METHOD-qdh-phase2.md: held-out R2 >= 0.5 both ways, null < 0.05


# ---------------------------------------------------------------- reading the RTR2 layout
def read_rtr2(path: str, H: int) -> dict:
    """{layer: {'req','pos','tok' (int64 [n]), 'chunks' [(file offset, rows, k)]}}, plus 'k', 'path' and 'H'.  The MoE inputs stay
    in the file: x_of(rec, layer) loads one layer (about 90 MB for 17K rows), so 88 layers never sit in memory together.
    Decode records and token records are skipped by their size; a record cut by the end of the file ends the read."""
    buf = np.memmap(path, dtype=np.uint8, mode="r")
    if bytes(buf[:4]) != b"RTR2":
        raise ValueError("%s: not an RTR2 router trace (magic %r); the 35B and QFN recordings must both be RTR2" % (path, bytes(buf[:4])))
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
        else:   # a decode record: u32 step | u16 layer | u8 n_tok | u8 k | per token u16[H] + i16[k]
            nt, k = int(buf[off + 6]), int(buf[off + 7])
            off += 8 + nt * (2 * H + 2 * k)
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


def bf16_to_f32(u: np.ndarray) -> np.ndarray:
    return (u.astype(np.uint32) << 16).view(np.float32)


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
    if len(set(b2a.values())) < len(b2a):
        raise SystemExit("two QFN requests matched one 35B request: the recordings are not the same prompts")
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
        w, V = np.linalg.eigh(Xc.T @ Xc)   # 4000 x 2560 per layer took most of the first real run)
        V = V[:, ::-1]
    else:
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        V = Vt.T
    p = min(p, V.shape[1])
    return mu, V[:, :p].astype(np.float32)


def coarse_scan(Xa_list, Xb_list, tr_mask, te_mask, p: int, rng) -> np.ndarray:
    """Mean held-out R^2 of the two directions for every (35B layer, QFN layer), on per-layer PCA coordinates.  The lists hold
    loaders (a call returns the layer's rows): each layer is loaded, projected to p coordinates and dropped."""
    Za, Zb = [], []
    tr_idx = np.flatnonzero(tr_mask)
    sub = tr_idx[np.linspace(0, len(tr_idx) - 1, min(4000, len(tr_idx))).astype(np.int64)]   # spread over the training requests
    for load in Xa_list:
        X = load()
        mu, V = pca_basis(X[sub], p)
        Za.append((X - mu) @ V)
        del X
    for load in Xb_list:
        X = load()
        mu, V = pca_basis(X[sub], p)
        Zb.append((X - mu) @ V)
        del X
    S = np.zeros((len(Za), len(Zb)))
    for i, A in enumerate(Za):
        for j, B in enumerate(Zb):
            g = Gram(A[tr_mask], B[tr_mask])          # A -> B
            pf = g.predict(g.solve(1e-2), A[te_mask])
            gr = Gram(B[tr_mask], A[tr_mask])         # B -> A on the same rows
            pr = gr.predict(gr.solve(1e-2), B[te_mask])
            S[i, j] = 0.5 * (r2(B[te_mask], pf) + r2(A[te_mask], pr))
    return S


# ---------------------------------------------------------------- the driver
def run(a_path: str, a_h: int, b_path: str, b_h: int, out: str, top: int, coarse_pca: int, test_frac: float,
        val_frac: float, min_requests: int = 4, seed: int = 0) -> dict:
    t0 = time.time()
    os.makedirs(os.path.join(out, "maps"), exist_ok=True)
    recA, recB = read_rtr2(a_path, a_h), read_rtr2(b_path, b_h)
    la, lb = layers_of(recA), layers_of(recB)
    m, idxA, idxB, common = pair_recordings(recA, recB, min_requests)
    b2a = m["map"]
    keyA = common // KEY                  # the 35B request of each common row
    tok_check = 0
    # the same tokens on both sides at every common row
    for l in la[:1]:
        ia = idxA[l]
        ib = idxB[lb[0]]
        tok_check = int(np.sum(recA[l]["tok"][ia] == recB[lb[0]]["tok"][ib]))
    reqs = sorted(set(keyA.tolist()))
    train, val, test = split_requests(reqs, test_frac, val_frac)
    tr = np.array([r in train for r in keyA.tolist()], bool)
    va = np.array([r in val for r in keyA.tolist()], bool)
    te = np.array([r in test for r in keyA.tolist()], bool)
    rows = {"common": int(len(common)), "train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum()),
            "requests": len(reqs), "train_requests": len(train), "val_requests": len(val), "test_requests": len(test)}
    print("matched %d requests (%d ambiguous, %d unmatched on the QFN side); %d common rows; train %d val %d test %d; tokens agree at %d/%d"
          % (len(b2a), m["ambiguous"], m["unmatched_b"], len(common), tr.sum(), va.sum(), te.sum(), tok_check, len(idxA[la[0]])))
    if te.sum() == 0 or tr.sum() < 8:
        raise SystemExit("too few rows for a split")

    Xa_list = [(lambda l=l: x_of(recA, l, idxA[l])) for l in la]
    Xb_list = [(lambda l=l: x_of(recB, l, idxB[l])) for l in lb]
    S = coarse_scan(Xa_list, Xb_list, tr, te, coarse_pca, None)
    print("coarse scan: %dx%d pairs in %.1fs; best coarse score %.3f" % (len(la), len(lb), time.time() - t0, S.max()))
    # refine: the best coarse partner of every host layer (top > 0 limits this to the first `top` host layers)
    hosts = list(range(len(la))) if top <= 0 else list(range(min(top, len(la))))
    pairs = []
    for i in hosts:
        j = int(np.argmax(S[i]))
        A, B = Xa_list[i](), Xb_list[j]()
        rng = np.random.default_rng(seed + i * 100 + j)
        # null: the same fit with the targets shuffled within each split (same inputs, no relation)
        Yn_tr = B[tr][rng.permutation(int(tr.sum()))]
        Yn_va = B[va][rng.permutation(int(va.sum()))] if va.sum() else B[va]
        fwd, Wf, mxf, myf = fit_rr(A[tr], B[tr], A[va], B[va], A[te], B[te])
        fwd["null_test_r2"] = fit_rr(A[tr], Yn_tr, A[va], Yn_va, A[te], B[te])[0]["test_r2"]
        An_tr = A[tr][rng.permutation(int(tr.sum()))]
        An_va = A[va][rng.permutation(int(va.sum()))] if va.sum() else A[va]
        bwd, Wb, mxb, myb = fit_rr(B[tr], A[tr], B[va], A[va], B[te], A[te])
        bwd["null_test_r2"] = fit_rr(B[tr], An_tr, B[va], An_va, B[te], A[te])[0]["test_r2"]
        tag = "a%02d_b%02d" % (la[i], lb[j])
        names = {}
        for nm, arr in (("fwd_W", Wf), ("fwd_in_mean", mxf), ("fwd_out_mean", myf),
                        ("bwd_W", Wb), ("bwd_in_mean", mxb), ("bwd_out_mean", myb)):
            fn = os.path.join(out, "maps", "%s_%s.npy" % (tag, nm))
            np.save(fn, arr.astype(np.float32))
            names[nm] = fn
        row = S[i]
        pairs.append({"a_layer": la[i], "b_layer": lb[j], "coarse_r2": float(S[i, j]),
                      "row_spread": float(S[i, j] - np.median(row)), "fwd": fwd, "bwd": bwd, "files": names})
        print("  35B L%02d <-> QFN L%02d: coarse %.3f | fwd rank %d test R2 %.3f cos %.3f (null %.3f) | bwd rank %d test R2 %.3f cos %.3f (null %.3f)"
              % (la[i], lb[j], S[i, j], fwd["rank"], fwd["test_r2"], fwd["test_cos"], fwd["null_test_r2"],
                 bwd["rank"], bwd["test_r2"], bwd["test_cos"], bwd["null_test_r2"]), flush=True)
    pairs.sort(key=lambda p: -(p["fwd"]["test_r2"] + p["bwd"]["test_r2"]))
    report = {"a": {"path": a_path, "H": a_h, "k": recA["k"], "layers": len(la)},
              "b": {"path": b_path, "H": b_h, "k": recB["k"], "layers": len(lb)},
              "rows": rows, "params": {"top": top, "coarse_pca": coarse_pca, "test_frac": test_frac, "val_frac": val_frac,
                                       "lambdas": list(LAMBDAS)},
              "coarse_r2": {"a_layers": la, "b_layers": lb, "matrix": S.round(5).tolist()},
              "splits": {"train": sorted(train), "val": sorted(val), "test": sorted(test)},   # 35B request numbers
              "pairs": pairs, "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    write_summary(report, os.path.join(out, "summary.md"))
    best = pairs[0]
    print("best pair: 35B L%02d <-> QFN L%02d (test R2 fwd %.3f, bwd %.3f). report: %s"
          % (best["a_layer"], best["b_layer"], best["fwd"]["test_r2"], best["bwd"]["test_r2"], os.path.join(out, "report.json")))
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


# ---------------------------------------------------------------- synthetic test
def write_rtr2(path: str, seqs: list, layers: dict, H: int, k: int, req_ids: list, rng, decode_noise: bool = False):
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
                ids = rng.integers(0, 64, size=(T, k)).astype(np.int16)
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


def selftest(out: str) -> int:
    """Two synthetic recordings of the same 24 prompts: a 35B-like one (H=32, k=2, 5 layers) and a QFN-like one (H=40, k=3, 6 layers).
    Planted correspondence: each matched pair of layers is a linear function of one shared latent (plus noise); the other layers
    have their own latents.  Requests are shuffled and renumbered in the QFN file, so the matching is exercised."""
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(1234)
    Ha, Hb, ka, kb = 32, 40, 2, 3
    n_seq, T, d = 24, 40, 6
    seqs = [rng.integers(0, 248320, size=T).tolist() for _ in range(n_seq)]
    planted = {(0, 1), (2, 3), (4, 5)}            # (35B layer, QFN layer)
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
    pa = os.path.join(out, "synth_35b.rtr2")
    pb = os.path.join(out, "synth_qfn.rtr2")
    write_rtr2(pa, seqs, A_layers, Ha, ka, list(range(1, n_seq + 1)), rng, decode_noise=True)
    perm = rng.permutation(n_seq)
    seqs_b = [seqs[p] for p in perm]
    B_perm = {j: v[perm] for j, v in B_layers.items()}
    write_rtr2(pb, seqs_b, B_perm, Hb, kb, [100 + int(x) for x in range(n_seq)], rng)
    rep = run(pa, Ha, pb, Hb, out, top=0, coarse_pca=d + 4, test_frac=0.25, val_frac=0.2, min_requests=4)
    got = {(p["a_layer"], p["b_layer"]) for p in rep["pairs"][:len(planted)]}
    ok_pairs = got == planted
    planted_r2 = [p["fwd"]["test_r2"] for p in rep["pairs"] if (p["a_layer"], p["b_layer"]) in planted]
    other_r2 = [p["fwd"]["test_r2"] for p in rep["pairs"] if (p["a_layer"], p["b_layer"]) not in planted]
    print("SELFTEST top-%d pairs == planted: %s" % (len(planted), ok_pairs))
    print("SELFTEST planted fwd test R2: %s" % ["%.3f" % v for v in planted_r2])
    print("SELFTEST other pairs' fwd test R2 (max): %s" % ("%.3f" % max(other_r2) if other_r2 else "n/a"))
    good = ok_pairs and min(planted_r2) > 0.95
    print("SELFTEST", "PASS" if good else "FAIL")
    return 0 if good else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", help="35B recording (RTR2)")
    ap.add_argument("--a-h", type=int, default=2048, help="35B n_embd (2048)")
    ap.add_argument("--b", help="QFN recording (RTR2)")
    ap.add_argument("--b-h", type=int, default=2560, help="QFN n_embd (2560)")
    ap.add_argument("--out", default="/mnt/nvme/strata-data/qdh/align", help="output directory (report.json, maps/)")
    ap.add_argument("--top", type=int, default=0, help="refine the best donor partner of the first N host layers (0: every host layer)")
    ap.add_argument("--coarse-pca", type=int, default=128, help="PCA dims for the coarse scan")
    ap.add_argument("--test-frac", type=float, default=0.25, help="share of requests held out")
    ap.add_argument("--val-frac", type=float, default=0.2, help="share of the training requests used to pick the penalty")
    ap.add_argument("--selftest", action="store_true", help="run the synthetic test (writes its files under --out)")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest(args.out)
    if not args.a or not args.b:
        ap.error("--a and --b are required (or --selftest)")
    run(args.a, args.a_h, args.b, args.b_h, args.out, args.top, args.coarse_pca, args.test_frac, args.val_frac)
    return 0


if __name__ == "__main__":
    sys.exit(main())
