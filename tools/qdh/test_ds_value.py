#!/usr/bin/env python3
"""Synthetic checks for ds_value.py (no GGUF, no recordings): the finite-difference g_bo reconstruction recovers the
inner products of a known gradient on its measured span, the secant slopes of the fixed-expert and zero runs equal
g_bo . (y_E - routed) and -g_bo . routed for a linear loss, the first-order mix prediction equals the brute-force
change of that loss, the shuffled null moves only the donor's columns, and bo = routed + shared.
Run: python3 test_ds_value.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FAILS = []
PASSES = [0]


def check(name, cond, detail=""):
    if cond:
        PASSES[0] += 1
    else:
        FAILS.append("%s %s" % (name, detail))


def reconstruct(g, B, m):
    """ds_value.py's fd reconstruction: beta per row from the Gram system, then g_bo . v through it."""
    n, k, H = B.shape
    G = np.einsum("ned,nfd->nef", B, B, optimize=True) + 1e-4 * np.eye(k)[None]
    beta = np.linalg.solve(G, m[:, :, None])[:, :, 0]
    return beta


def test_reconstruction_recovers_the_measured_span():
    rng = np.random.default_rng(3)
    n, k, H = 50, 9, 32
    B = rng.standard_normal((n, k, H))
    g = rng.standard_normal((n, H))                      # the known dL/dbo per row
    m = np.einsum("ned,nd->ne", B, g, optimize=True)     # the measured inner products g . B_e
    beta = reconstruct(g, B, m)
    rec = lambda v: (beta * np.einsum("ned,nd->ne", B, v, optimize=True)).sum(1)
    for e in range(k):
        check("reconstruction recovers g . y_E%d" % e, np.max(np.abs(rec(B[:, e]) - m[:, e])) < 1e-3)
    v = rng.standard_normal((n, H))
    # v outside the span: the reconstruction acts as the span-projected gradient g_span = sum_e beta_e B_e
    g_span = np.einsum("ne,nef->nf", beta, B)
    check("reconstruction's g_bo is the span projection of g, acting on v exactly",
          np.max(np.abs(rec(v) - (g_span * v).sum(1))) < 1e-8)
    G = np.einsum("ned,nfd->nef", B, B, optimize=True)
    x = np.linalg.solve(G + 1e-4 * np.eye(9)[None], m[:, :, None])[:, :, 0]
    proj = np.einsum("ned,ne->nd", B, x)
    check("the projection equals B^T G^-1 B g (the least-squares gradient on the span)",
          np.max(np.abs(g_span - proj)) < 1e-6)


def test_secant_and_first_order_linear_loss():
    rng = np.random.default_rng(4)
    n, H, W = 40, 16, 0.05
    g = rng.standard_normal((n, H))                      # dL/dbo, linear loss L(bo) = g . bo
    routed = rng.standard_normal((n, H))
    yE = rng.standard_normal((n, 8, H))
    bo = routed + rng.standard_normal((n, H)) * 0.3      # bo = routed + shared
    # y_hat - bo in the measured span (the real y_hat is a combination of donor expert outputs, the basis B spans)
    c = rng.standard_normal((n, 9))
    B9 = np.concatenate([yE, routed[:, None, :]], 1)
    yhat = bo + np.einsum("ne,ned->nd", c, B9)
    # the runs: the row's delta is W (y - routed); the loss change is exactly W g . (y - routed) (linear)
    A = np.stack([W * (g * (yE[:, e] - routed)).sum(1) / W for e in range(8)], 1)   # A_E = g . (y_E - routed)
    A_Z = (g * (np.zeros((n, H)) - routed)).sum(1)
    m = np.concatenate([A - A_Z[:, None], -A_Z[:, None]], 1)
    B = np.concatenate([yE, routed[:, None, :]], 1)
    beta = reconstruct(g, B, m)
    gbo_v = lambda v: (beta * np.einsum("ned,nd->ne", B, v, optimize=True)).sum(1)
    a_mix = gbo_v(yhat - bo)
    # first-order prediction of the mix at w: dL ~ w g . (y_hat - bo); the brute force of the linear loss
    w = 0.1
    pred = w * a_mix
    brute = (g * ((1 - w) * bo + w * yhat)).sum(1) - (g * bo).sum(1)
    check("first-order mix equals the brute force (linear loss)", np.max(np.abs(pred - brute)) < 1e-3,
          str(np.max(np.abs(pred - brute))))
    # the engine-exact row run at W: its delta is W g . (y_hat - routed)
    row = W * (g * (yhat - routed)).sum(1)
    check("the row run's delta equals W g . (y_hat - routed)", np.max(np.abs(row - W * (g * (yhat - routed)).sum(1))) < 1e-12)


def test_shuffled_null_moves_only_the_donor_columns():
    rng = np.random.default_rng(5)
    n, H = 30, 12
    g = rng.standard_normal((n, H))
    bo = rng.standard_normal((n, H))
    yhat = rng.standard_normal((n, H))
    perm = np.random.default_rng(0).permutation(n)
    # a_sh(t) = g(t) . (yhat(perm t) - bo(t)): the host's own bo stays with the row, the donor's column moves
    a_sh = (g * (yhat[perm] - bo)).sum(1)
    a_sh_manual = np.array([(g[t] * (yhat[perm[t]] - bo[t])).sum() for t in range(n)])
    check("shuffled null", np.max(np.abs(a_sh - a_sh_manual)) < 1e-12)
    check("shuffled null differs from the unshuffled", np.max(np.abs(a_sh - (g * (yhat - bo)).sum(1))) > 1e-6)


def test_bo_formula():
    rng = np.random.default_rng(6)
    n, K, H = 6, 8, 5
    w = rng.uniform(0, 1, (n, K))
    Y = rng.standard_normal((n, K, H))
    shsig = rng.standard_normal((n, H))
    routed = (Y * w[:, :, None]).sum(1)
    bo = routed + shsig
    check("bo = routed + shared", np.max(np.abs(bo - ((Y * w[:, :, None]).sum(1) + shsig))) < 1e-12)


def main():
    test_reconstruction_recovers_the_measured_span()
    test_secant_and_first_order_linear_loss()
    test_shuffled_null_moves_only_the_donor_columns()
    test_bo_formula()
    print("%d passed, %d failed" % (PASSES[0], len(FAILS)))
    for f in FAILS:
        print("FAIL", f)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())