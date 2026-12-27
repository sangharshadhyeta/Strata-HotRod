#!/usr/bin/env python3
"""supported_map.py with its two heavy functions (align.fit_rr, align.pca_basis) run on the GPU through PyTorch.

Everything else (the pairing, the split, the variants, the files written, the log lines) is supported_map.py itself,
unchanged.  Precision: the normal equations and the eigen-decomposition stay float64 (as align.Spectral); only the
products that score the rank x penalty grid and predict the held-out rows are float32 on the GPU.

  /home/Projects/hotrod/torch-cuda-venv/bin/python tools/qdh/supported_map_torch.py --selftest
  /home/Projects/hotrod/torch-cuda-venv/bin/python tools/qdh/supported_map_torch.py <supported_map.py's arguments>
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import align as A              # noqa: E402
import supported_map as S      # noqa: E402

DEV = "cuda"
NUMPY_FIT_RR, NUMPY_PCA = A.fit_rr, A.pca_basis


def t64(a):
    return torch.from_numpy(np.ascontiguousarray(a)).to(DEV, torch.float64)


def t32(a):
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(DEV)


def r2_t(Y, P):
    sse = float(((Y - P) ** 2).sum(dtype=torch.float64))
    sst = float(((Y - Y.mean(0)) ** 2).sum(dtype=torch.float64))
    return 1.0 - sse / sst if sst > 0 else float("nan")


def fit_rr(X_tr, Y_tr, X_val, Y_val, X_te, Y_te, ranks=A.RANKS, lams=A.LAMBDAS):
    """align.fit_rr: the same candidates, choice rule, stats and returned arrays."""
    mx, my = X_tr.mean(0), Y_tr.mean(0)
    Xc = t64(X_tr) - t64(mx)
    Yc = t64(Y_tr) - t64(my)
    G = Xc.T @ Xc
    C = Xc.T @ Yc
    del Xc, Yc
    # the eigen-solve on the CPU (LAPACK, float64): the 3060's float64 is no faster, and it is one solve per fit
    w_np, V_np = np.linalg.eigh(G.cpu().numpy())
    del G
    w = t64(np.maximum(w_np[::-1], 0.0))
    V = t64(V_np[:, ::-1])
    VtC = V.T @ C                                        # once; coef(r, lam) is its first r rows over (w_r + lam s_r)
    del C
    dx = V.shape[0]

    def coef(r, lam):
        wr = w[:r]
        s = max(float(wr.mean()), 1e-12)
        return (VtC[:r] / (wr + lam * s)[:, None]).to(torch.float32)

    my_t = t32(my)
    cand = sorted({min(r, dx) for r in ranks} | {dx})
    best, curve = None, {}
    if len(X_val):
        Pv = ((t64(X_val) - t64(mx)) @ V).to(torch.float32)
        Yv = t32(Y_val)
        for r in cand:
            for lam in lams:
                score = r2_t(Yv, Pv[:, :r] @ coef(r, lam) + my_t)
                curve[r] = max(curve.get(r, float("-inf")), score) if score == score else curve.get(r, float("nan"))
                if best is None or (score == score and score > best[0]):
                    best = (score, r, lam)
        del Pv, Yv
    else:
        best = (float("nan"), dx, 1e-2)
    score, r, lam = best
    W = (V[:, :r].to(torch.float32) @ coef(r, lam)).cpu().numpy()
    P = (X_te - mx) @ W + my                              # the held-out stats by align's own functions (numpy)
    stats = {"rank": int(r), "lambda": lam, "val_r2": score, "test_r2": A.r2(Y_te, P), "test_cos": A.cosine(Y_te, P),
             "test_rel_err": A.rel_err(Y_te, P), "rank_val_r2": {str(k): v for k, v in curve.items()}}
    return stats, W, mx.astype(np.float32), my.astype(np.float32)


def pca_basis(X, p):
    """align.pca_basis (the donor state's top directions)."""
    if X.shape[0] < X.shape[1]:
        return NUMPY_PCA(X, p)
    mu = X.mean(0)
    Xc = t64(X) - t64(mu)
    _, V = np.linalg.eigh((Xc.T @ Xc).cpu().numpy())
    V = V[:, ::-1]
    p = min(p, V.shape[1])
    return mu, V[:, :p].astype(np.float32)


def selftest(n_tr, dx, dy, compare):
    rng = np.random.default_rng(5)
    n = n_tr + 2 * (n_tr // 3)
    Z = rng.standard_normal((n, 64)).astype(np.float32)
    X = (Z @ rng.standard_normal((64, dx)) + 0.5 * rng.standard_normal((n, dx))).astype(np.float32)
    Y = (Z @ rng.standard_normal((64, dy)) + 2.0 * rng.standard_normal((n, dy))).astype(np.float32)
    a, b = n_tr, n_tr + n_tr // 3
    parts = (X[:a], Y[:a], X[a:b], Y[a:b], X[b:], Y[b:])
    t = time.time()
    g = fit_rr(*parts)
    print("gpu   %dx%d->%d: %.1fs rank %d lambda %g val %.6f test %.6f"
          % (n_tr, dx, dy, time.time() - t, g[0]["rank"], g[0]["lambda"], g[0]["val_r2"], g[0]["test_r2"]), flush=True)
    if not compare:
        return True
    t = time.time()
    c = NUMPY_FIT_RR(*parts)
    print("numpy %dx%d->%d: %.1fs rank %d lambda %g val %.6f test %.6f"
          % (n_tr, dx, dy, time.time() - t, c[0]["rank"], c[0]["lambda"], c[0]["val_r2"], c[0]["test_r2"]), flush=True)
    ok = (g[0]["rank"] == c[0]["rank"] and g[0]["lambda"] == c[0]["lambda"]
          and abs(g[0]["test_r2"] - c[0]["test_r2"]) < 1e-4 and abs(g[0]["val_r2"] - c[0]["val_r2"]) < 1e-4)
    print("selftest:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    if not torch.cuda.is_available():
        sys.exit("no CUDA device: use supported_map.py")
    if sys.argv[1:] == ["--selftest"]:
        ok = selftest(1500, 700, 300, True)
        selftest(7800, 3072, 5120, False)          # the real shape of a supported fit: the time only
        sys.exit(0 if ok else 1)
    A.fit_rr, A.pca_basis = fit_rr, pca_basis
    S.main()
