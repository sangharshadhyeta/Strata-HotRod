#!/usr/bin/env python3
"""Synthetic tests of tools/router_grad/jump_term2.py (numpy only; the router of test_jump_term.py).

  1. the Hessian-vector product by central difference is exact for a quadratic loss (its gradient is linear);
  2. with a quadratic loss, the second-order corrected flip-row estimate (g.d + 0.5 d^T H d) equals the brute-force exact change on every
     flip row (round-off), for single-expert and dense router changes, both signs;
  3. with a linear loss the correction is zero and the estimate is unchanged;
  4. the fitted corrections recover a known relation on the fit rows and use only the fit rows (no evaluation rows enter the fit);
  5. flip_stats: the relative error and the ratio on a hand-made case.

Run:  systemd-run --scope -q -p MemoryMax=2G -p MemorySwapMax=0 nice -n 15 env CUDA_VISIBLE_DEVICES= /usr/bin/python3 tools/router_grad/test_jump_term2.py
"""
import os
import sys
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jump_term as jt  # noqa: E402
import jump_term2 as jt2  # noqa: E402
import test_jump_term as tj  # noqa: E402

NE, K, N, NROW = tj.NE, tj.K, tj.N, tj.NROW
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print("  %s %s%s" % ("ok  " if cond else "FAIL", name, ("  (" + detail + ")") if detail else ""))
    return bool(cond)


def grad_fn_for(case):
    """analytic dL/dbo at routed-output points (the quadratic loss f_t(b) = 0.5 b M b + c b, b = routed + shared)"""
    def grad_at(rows, points):
        return np.stack([case["M"][t] @ (points[j] + case["s_t"][t]) + case["cvec"][t] for j, t in enumerate(rows)])
    return grad_at


def run_second_order(case, dz):
    base_bo = np.stack([tj.routed_brute(case, t, case["z"][t])[0] for t in range(NROW)])
    g_bo = np.stack([case["M"][t] @ (base_bo[t] + case["s_t"][t]) + case["cvec"][t] for t in range(NROW)])
    res, info = jt2.jump_term_second_order(case["z"], case["ids"], case["y_pick"], dz, g_bo, K,
                                           y_of=lambda t, e: case["Yall"][t, e], grad_at=grad_fn_for(case), h=1e-3)
    return res, info, g_bo


def test_hvp_exact_for_quadratic():
    rng = np.random.default_rng(5)
    G = rng.normal(0, 1, (3, N, N))
    M = np.einsum("tij,tkj->tik", G, G) / N
    c = rng.normal(0, 1, (3, N))
    d = rng.normal(0, 1, (3, N))
    bo = rng.normal(0, 1, (3, N))
    grad = lambda p: np.einsum("tij,tj->ti", M, p) + c                       # noqa: E731
    hd = jt2.hvp_central(grad(bo + 1e-3 * d), grad(bo - 1e-3 * d), 1e-3)
    err = np.abs(hd - np.einsum("tij,tj->ti", M, d)).max()
    c2 = jt2.second_order_term(d, hd)
    exact_c2 = 0.5 * np.einsum("ti,tij,tj->t", d, M, d)
    check("HVP by central difference equals M d for a quadratic (max abs err %.1e)" % err, err < 1e-10)
    check("0.5 d^T H d from the HVP equals 0.5 d^T M d", np.abs(c2 - exact_c2).max() < 1e-10)


def test_second_order_exact_quadratic(out, label):
    worst = 0.0
    n_flip = 0
    for alpha, (per_row, flips, ent, lft, res0, g0, dz, case) in out.items():
        if len(flips) == 0:
            continue
        res, info, _ = run_second_order(case, dz)
        n_flip += len(flips)
        assert np.array_equal(np.sort(res.flip_rows), np.sort(flips))
        err = np.abs(res.total_row[flips] - per_row[flips])
        scale = max(1e-12, np.abs(per_row[flips]).max())
        worst = max(worst, err.max() / scale)
    check("%s: second-order corrected flip estimate equals the exact change on every flip row (worst rel %.1e, %d flip rows)"
          % (label, worst, n_flip), worst < 1e-8 and n_flip > 0)


def test_linear_loss_unchanged(out, label):
    worst = 0.0
    for alpha, (per_row, flips, ent, lft, res0, g0, dz, case) in out.items():
        res, info, _ = run_second_order(case, dz)
        if len(flips) == 0:
            continue
        worst = max(worst, np.abs(info["c2"]).max() if info["c2"].size else 0.0)
        worst = max(worst, np.abs(res.total_row - res0.total_row).max())
    check("%s: linear loss: the second-order term is zero and the estimate is unchanged (max %.1e)" % (label, worst), worst < 1e-9)


def test_quadratic_rows_are_flips(out, label):
    n = sum(len(v[1]) for v in out.values())
    check("%s: the quadratic-loss case has flip rows (%d) for the second-order test" % (label, n), n > 0)


def test_fit_recovers_relation_and_uses_fit_rows_only():
    rng = np.random.default_rng(9)
    m = 60
    est_f = rng.normal(0, 1, m)
    cls_f = np.array([0] * 30 + [1] * 30)
    mg_f = rng.uniform(0, 1, m)
    dn_f = rng.uniform(0, 1, m)
    exact_f = np.where(cls_f == 0, 0.8 * est_f, 1.2 * est_f)
    z = np.zeros(m)
    fit_parts = [dict(est1=est_f, cls=cls_f, margin=mg_f, dnorm=dn_f, exact=exact_f, **{"c2_h1e-03": z, "c2_h1e-02": z})]
    est_e = rng.normal(0, 1, 40)
    cls_e = np.array([0] * 20 + [1] * 20)
    ze = np.zeros(40)
    ev_parts = [dict(est1=est_e, cls=cls_e, margin=rng.uniform(0, 1, 40), dnorm=rng.uniform(0, 1, 40),
                     exact=np.where(cls_e == 0, 0.5 * est_e, 9.0 * est_e), **{"c2_h1e-03": ze, "c2_h1e-02": ze})]
    outs, params = jt2.corrected_estimates(fit_parts, ev_parts, "c2_h1e-03")
    fac = params["b_factor"]
    check("fit: per-class factor recovered from the fit rows (entering %.3f, leaving %.3f)" % (fac["entering"], fac["leaving"]),
          abs(fac["entering"] - 0.8) < 1e-9 and abs(fac["leaving"] - 1.2) < 1e-9)
    check("fit: the evaluation rows are not used in the fit (their exact values are 0.5x and 9x, the fit is 0.8x and 1.2x)",
          np.allclose(outs["b_factor"][cls_e == 0], 0.8 * est_e[cls_e == 0]) and np.allclose(outs["b_factor"][cls_e == 1],
                                                                                              1.2 * est_e[cls_e == 1]))
    lin = params["b_linear"]
    exact_lin = np.where(cls_f == 0, 0.8 * est_f, 1.2 * est_f)
    pred = jt2.apply_linear(np.asarray(lin["entering"]), est_f[cls_f == 0], mg_f[cls_f == 0], dn_f[cls_f == 0])
    check("fit: linear correction reproduces an exact linear relation on the fit rows",
          np.abs(pred - exact_lin[cls_f == 0]).max() < 1e-9)


def test_flip_stats_hand_case():
    est = np.array([1.0, 2.0, -1.0])
    exact = np.array([2.0, 2.0, -2.0])
    s = jt2.flip_stats(est, exact)
    # rel errors: 0.5, 0, 0.5 -> median 0.5
    check("flip_stats: relative error median and ratio on a hand case",
          abs(s["rel_median"] - 0.5) < 1e-12 and abs(s["ratio_exact_over_est_median"] - 2.0) < 1e-12 and abs(s["abs_err_sum"] - 2.0) < 1e-12)


def main():
    print("jump_term2: synthetic router NE=%d K=%d N=%d rows=%d" % (NE, K, N, NROW))
    failures = 0
    for name, fn in [("hvp", test_hvp_exact_for_quadratic), ("fit", test_fit_recovers_relation_and_uses_fit_rows_only),
                     ("stats", test_flip_stats_hand_case)]:
        print(name + ":")
        try:
            fn()
        except Exception:
            failures += 1
            traceback.print_exc()
            RESULTS.append((name, False))
    for label, seed, mu, expert, dense in [("single expert, quadratic loss (curvature 0.05)", 11, 0.05, 5, False),
                                           ("single expert, quadratic loss (curvature 0.3)", 11, 0.3, 5, False),
                                           ("dense router change, quadratic loss (curvature 0.05)", 12, 0.05, 0, True)]:
        print(label + ":")
        try:
            out = tj.run_case(label, seed, mu, expert, dense)
            test_quadratic_rows_are_flips(out, label)
            test_second_order_exact_quadratic(out, label)
        except Exception:
            failures += 1
            traceback.print_exc()
            RESULTS.append((label, False))
    for label, seed, expert, dense in [("single expert, linear loss", 11, 5, False), ("dense router change, linear loss", 12, 0, True)]:
        print(label + ":")
        try:
            out = tj.run_case(label, seed, 0.0, expert, dense)
            test_linear_loss_unchanged(out, label)
        except Exception:
            failures += 1
            traceback.print_exc()
            RESULTS.append((label, False))
    n_ok = sum(1 for _, ok in RESULTS if ok)
    print("jump_term2 tests: %d passed, %d failed (%d checks)" % (n_ok, len(RESULTS) - n_ok, len(RESULTS)))
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
