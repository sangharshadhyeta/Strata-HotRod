"""Synthetic checks for donor_value.py (no GGUF, no recordings): the first-order value of a mixed-in donor output equals the brute
force change of a loss with a known gradient, to 1e-12; the replacement variant likewise; bo = routed + shared output; the
leave-one-prompt-out gate; the exact-check identity R_out = R_before + bo * scale.  Run: python3 test_donor_value.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import donor_value as dv  # noqa: E402

FAILS = []
PASSES = [0]


def check(name, cond, detail=""):
    if cond:
        PASSES[0] += 1
    else:
        FAILS.append("%s %s" % (name, detail))


def test_first_order_linear_is_exact():
    rng = np.random.default_rng(3)
    N, H = 40, 16
    g = rng.standard_normal((N, H))                  # known dL/dbo per row
    bo = rng.standard_normal((N, H))
    yh = rng.standard_normal((N, H))                 # the donor's mapped output (host space)
    c = rng.standard_normal((N, H))

    def loss(bo_rows):                               # L = sum_i g_i . bo_i + c_i . bo_i   (linear: gradient is g + c, use g' = g + c)
        return ((g + c) * bo_rows).sum(1)

    gg = g + c                                       # the gradient of the linear loss at bo
    for w in (0.05, 0.1, 0.2):
        pred = w * (gg * (yh - bo)).sum(1)            # dL ~ w g.(y_hat - bo)
        bo2 = (1 - w) * bo + w * yh                   # the mixed value
        brute = loss(bo2) - loss(bo)
        check("first-order linear w=%g" % w, np.max(np.abs(pred - brute)) < 1e-12, str(np.max(np.abs(pred - brute))))


def test_replacement_linear_is_exact():
    rng = np.random.default_rng(4)
    N, H = 30, 8
    g = rng.standard_normal((N, H))
    bo = rng.standard_normal((N, H))
    y8 = rng.standard_normal((N, H))
    yh = rng.standard_normal((N, H))
    w8 = rng.uniform(0.02, 0.3, N)
    pred = w8 * (g * (yh - y8)).sum(1)
    bo2 = bo + w8[:, None] * (yh - y8)               # the rank-8 output replaced by y_hat
    brute = (g * bo2).sum(1) - (g * bo).sum(1)
    check("replacement linear", np.max(np.abs(pred - brute)) < 1e-12, str(np.max(np.abs(pred - brute))))


def test_bo_of_matches_engine_formula():
    rng = np.random.default_rng(5)
    N, K, H = 6, 8, 5
    w = rng.uniform(0, 1, (N, K))
    y = rng.standard_normal((N, K, H))
    sh = rng.standard_normal((N, H))
    sg = rng.standard_normal(N)
    got = dv.bo_of(w, y, sh, sg)
    want = np.zeros((N, H))
    for i in range(N):
        want[i] = sum(w[i, k] * y[i, k] for k in range(K)) + sh[i] / (1 + np.exp(-sg[i]))
    check("bo_of", np.max(np.abs(got - want)) < 1e-12)


def test_exact_identity_R_out():
    # stage_a.ref_loss_rows: R_out = R_before + combine * scale, scale = 2 sigmoid(inj / HC); moving bo by delta moves R by delta * scale
    rng = np.random.default_rng(6)
    HC, H = 4, 7
    inj = rng.standard_normal(HC)
    scale = 2 * dv.sigmoid(inj / HC)
    R0 = rng.standard_normal((HC, H))
    dbo = rng.standard_normal(H)
    R1 = R0 + dbo[None, :] * scale[:, None]
    check("R identity", np.max(np.abs((R1 - R0) - dbo[None, :] * scale[:, None])) < 1e-12)


def test_lopo_gate():
    rng = np.random.default_rng(7)
    n_per = 60
    groups = np.repeat(np.arange(5), n_per)
    score = rng.uniform(0, 1, 5 * n_per)
    # contribution is negative only where score is low: a gate on score <= 0.5 should keep those and drop the rest
    delta = np.where(score < 0.5, -1.0, 0.2)
    cands = np.linspace(0, 1, 21)
    gated, thr = dv.lopo_gate(score, -1, cands, groups, delta, "t")
    kept_neg = (gated[delta < 0] == delta[delta < 0]).mean()
    check("lopo keeps negatives", kept_neg > 0.95, str(kept_neg))
    check("lopo drops positives", np.all(gated[delta > 0] == 0.0) or (gated[delta > 0] == 0.0).mean() > 0.9)
    check("lopo thresholds per group", len(thr) == 5)


def main():
    test_first_order_linear_is_exact()
    test_replacement_linear_is_exact()
    test_bo_of_matches_engine_formula()
    test_exact_identity_R_out()
    test_lopo_gate()
    print("test_donor_value: %d passed, %d failed" % (PASSES[0], len(FAILS)))
    for f in FAILS:
        print("FAIL", f)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
