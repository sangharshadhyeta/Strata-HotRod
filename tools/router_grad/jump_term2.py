#!/usr/bin/env python3
"""Candidate corrections to the flip-row jump term of jump_term.py (docs/DESIGN-router.md section 12.12).

jump_term.py estimates the flip rows' loss change as g . d, with d = bo' - bo the change of the routed output (first order in bo) and
g = dL/dbo at the base.  The exact change of a row is f(bo + d) - f(bo) = g . d + 0.5 d^T H d + (higher order), H = d2f/dbo2.  This
module provides the candidate corrections, each usable on its own:

  (a) second order:  0.5 d^T H d per flip row, with H d from a central finite difference of the analytic gradient at bo +- h d:
                       H d ~ (g(bo + h d) - g(bo - h d)) / (2 h)          (the Hessian-vector product, two gradient evaluations)
                     For a quadratic loss this is exact for any h (the gradient is linear), so the corrected flip estimate is exact.
  (b) fitted:        est = factor[class] * est1, with factor = sum(exact * est1) / sum(est1^2) fitted per class (entering /
                     leaving); or exact ~ b0 * est1 + b1 * margin + b2 * |d| + b3 fitted per class by least squares.
  (c) both:          (a) first, then (b) fitted on the corrected estimate.

The fits are only ever evaluated on rows they were not fitted on (see `evaluate`): the split by chunk (fit 0-9, evaluate 10-19) and the
split by size (fit +-3e-3 and +-1e-3, evaluate +-1e-2).

Usage:
  python3 jump_term2.py evaluate --rows-dir /mnt/nvme/strata-data/qdh/router/jump --out eval2.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Callable, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jump_term as jt  # noqa: E402

TAGS_ALL = ["+1e-02", "-1e-02", "+3e-03", "-3e-03", "+1e-03", "-1e-03"]
CLASSES = ("entering", "leaving")          # names; the records store cls 0 = entering, 1 = leaving
CLASS_CODES = (0, 1)


# ------------------------------------------------------------------------------------------------ (a) second order
def hvp_central(grad_plus: np.ndarray, grad_minus: np.ndarray, h: float) -> np.ndarray:
    """H d from the gradients at bo + h d and bo - h d: (g(+) - g(-)) / (2h) = H d (row-wise; the arguments are [m, N])."""
    return (np.asarray(grad_plus, np.float64) - np.asarray(grad_minus, np.float64)) / (2.0 * h)


def second_order_term(d: np.ndarray, hd: np.ndarray) -> np.ndarray:
    """0.5 d^T H d per row, from d [m, N] and H d [m, N]."""
    return 0.5 * np.einsum("tn,tn->t", np.asarray(d, np.float64), np.asarray(hd, np.float64))


def flip_output_change(z, ids, y_pick, dz, k: int, t: int, y_of: Callable):
    """For one flip row t: the base routed output bo, the new routed output bo', d = bo' - bo, the leaving and entering experts and
    their routing weights (base and new).  The same rules as jump_term.jump_term (picks, softmax over the picks, outputs)."""
    z = np.asarray(z, np.float64)
    zk = z[t, ids[t]]
    q = jt._softmax(zk[None, :])[0]
    bo = q @ np.asarray(y_pick[t], np.float64)
    z2 = z[t] + np.asarray(dz[t], np.float64)
    ids2 = [int(e) for e in np.argsort(-z2, kind="stable")[:k]]
    old = {int(e): j for j, e in enumerate(ids[t])}
    ys = []
    for e in ids2:
        if e in old:
            ys.append(np.asarray(y_pick[t, old[e]], np.float64))
        else:
            ys.append(np.asarray(y_of(int(t), e), np.float64))
    q2 = jt._softmax(z2[ids2][None, :])[0]
    bo2 = q2 @ np.stack(ys)
    entered = [e for e in ids2 if e not in old]
    left = [e for e in old if e not in ids2]
    w_in = float(q2[ids2.index(entered[0])]) if entered else float("nan")
    w_out = float(q[old[left[0]]]) if left else float("nan")
    return dict(bo=bo, d=bo2 - bo, entered=entered, left=left, w_in=w_in, w_out=w_out, ids2=ids2)


def jump_term_second_order(z, ids, y_pick, dz, g_bo, k: int, y_of: Optional[Callable], grad_at: Callable, h: float = 1e-3):
    """jump_term.jump_term plus the second-order term on the flip rows.

    grad_at(rows, points) -> [len(rows), N] the analytic dL/dbo at the given points (one per flip row, same order as rows), where a
    point is bo_base[t] + h * d[t] or bo_base[t] - h * d[t].  Returns (JumpResult with total_row on flip rows = g . d + 0.5 d^T H d,
    and the per-flip-row arrays c2 and est1 in a dict).
    """
    res = jt.jump_term(z, ids, y_pick, dz, g_bo, k, y_of=y_of)
    fl = res.flip_rows
    if fl.size == 0:
        return res, dict(c2=np.zeros(0), est1=np.zeros(0), d=np.zeros((0, 0)))
    det = [flip_output_change(z, ids, y_pick, dz, k, int(t), y_of) for t in fl]
    d = np.stack([x["d"] for x in det])
    bo = np.stack([x["bo"] for x in det])
    plus = grad_at(fl, bo + h * d)
    minus = grad_at(fl, bo - h * d)
    hd = hvp_central(plus, minus, h)
    c2 = second_order_term(d, hd)
    est1 = res.total_row[fl].copy()
    res.total_row[fl] = est1 + c2
    res.jump_row = res.total_row - res.smooth_row
    return res, dict(c2=c2, est1=est1, d=d)


# ------------------------------------------------------------------------------------------------ (b) fitted
def fit_factor(est: np.ndarray, exact: np.ndarray) -> float:
    """least squares exact ~ f * est through the origin"""
    est = np.asarray(est, np.float64)
    exact = np.asarray(exact, np.float64)
    den = float((est * est).sum())
    return float((exact * est).sum() / den) if den > 0 else 1.0


def lin_features(est: np.ndarray, margin: np.ndarray, dnorm: np.ndarray) -> np.ndarray:
    """the features of the linear correction: the estimate, the base margin (rank-8 minus rank-9 logit), |d| and a constant"""
    est = np.asarray(est, np.float64)
    return np.stack([est, np.asarray(margin, np.float64), np.asarray(dnorm, np.float64), np.ones_like(est)], axis=1)


def fit_linear(est, margin, dnorm, exact) -> np.ndarray:
    beta, *_ = np.linalg.lstsq(lin_features(est, margin, dnorm), np.asarray(exact, np.float64), rcond=None)
    return beta


def apply_linear(beta, est, margin, dnorm) -> np.ndarray:
    return lin_features(est, margin, dnorm) @ beta


# ------------------------------------------------------------------------------------------------ metrics
def flip_stats(est: np.ndarray, exact: np.ndarray) -> dict:
    """relative error |exact - est| / |exact| (median, 90th percentile), the ratio exact/est (median), the sum of |error| and the net"""
    est = np.asarray(est, np.float64)
    exact = np.asarray(exact, np.float64)
    if exact.size == 0:
        return dict(n=0)
    rel = np.abs(exact - est) / np.maximum(np.abs(exact), 1e-30)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = exact / est
    return dict(n=int(exact.size), rel_median=float(np.median(rel)), rel_p90=float(np.percentile(rel, 90)),
                ratio_exact_over_est_median=float(np.median(ratio)), abs_err_sum=float(np.abs(exact - est).sum()),
                net_err_sum=float((est - exact).sum()), exact_sum=float(exact.sum()), est_sum=float(est.sum()))


# ------------------------------------------------------------------------------------------------ evaluation
ROW_FIELDS = ("chunk", "row", "cls", "exp_in", "exp_out", "margin", "dnorm", "w_in", "w_out", "est1", "smooth", "exact",
              "c2_h1e-02", "c2_h1e-03", "d")
CHUNK_FIELDS = ("ch_index", "ch_base_loss", "ch_meas", "ch_smooth", "ch_total", "ch_exact_flip", "ch_nflip")


def load_rows(rows_dir: str, tags=TAGS_ALL) -> dict:
    out = {}
    for tag in tags:
        p = os.path.join(rows_dir, "rows_%s.npz" % tag)
        if not os.path.exists(p):
            raise SystemExit("missing %s (run jump_rows.py first)" % p)
        z = np.load(p, allow_pickle=False)
        out[tag] = {k: z[k] for k in z.files}
    return out


def _rows_of(dd: dict, chunks) -> dict:
    """the flip rows of dd (a tag's record) whose chunk is in `chunks`"""
    m = np.isin(dd["chunk"], list(chunks))
    return {k: dd[k][m] for k in ROW_FIELDS}


def _cat(parts: list, field: str) -> np.ndarray:
    return np.concatenate([p[field] for p in parts]) if parts else np.zeros(0)


def corrected_estimates(fit_parts: list, ev_parts: list, h_key: str) -> tuple:
    """Fit each correction on fit_parts (flip-row records), apply it to ev_parts (records not used in the fit).
    Returns (dict name -> estimate on the evaluation rows, concatenated in ev_parts order; fitted parameters)."""
    cls_f, cls_e = _cat(fit_parts, "cls"), _cat(ev_parts, "cls")
    est1_f, est1_e = _cat(fit_parts, "est1"), _cat(ev_parts, "est1")
    c2_f, c2_e = _cat(fit_parts, h_key), _cat(ev_parts, h_key)
    ex_f, ex_e = _cat(fit_parts, "exact"), _cat(ev_parts, "exact")
    mg_f, mg_e = _cat(fit_parts, "margin"), _cat(ev_parts, "margin")
    dn_f, dn_e = _cat(fit_parts, "dnorm"), _cat(ev_parts, "dnorm")
    est2_f, est2_e = est1_f + c2_f, est1_e + c2_e
    out = {"none": est1_e, "a_second_order": est2_e}
    fac_b = {CLASSES[c]: fit_factor(est1_f[cls_f == c], ex_f[cls_f == c]) for c in CLASS_CODES}
    fac_c = {CLASSES[c]: fit_factor(est2_f[cls_f == c], ex_f[cls_f == c]) for c in CLASS_CODES}
    lin_b = {CLASSES[c]: fit_linear(est1_f[cls_f == c], mg_f[cls_f == c], dn_f[cls_f == c], ex_f[cls_f == c]) for c in CLASS_CODES}
    lin_c = {CLASSES[c]: fit_linear(est2_f[cls_f == c], mg_f[cls_f == c], dn_f[cls_f == c], ex_f[cls_f == c]) for c in CLASS_CODES}
    b_fac, c_fac = np.zeros_like(est1_e), np.zeros_like(est1_e)
    b_lin, c_lin = np.zeros_like(est1_e), np.zeros_like(est1_e)
    for code in CLASS_CODES:
        c = CLASSES[code]
        m = cls_e == code
        if not m.any():
            continue
        b_fac[m] = fac_b[c] * est1_e[m]
        c_fac[m] = fac_c[c] * est2_e[m]
        b_lin[m] = apply_linear(lin_b[c], est1_e[m], mg_e[m], dn_e[m])
        c_lin[m] = apply_linear(lin_c[c], est2_e[m], mg_e[m], dn_e[m])
    out["b_factor"] = b_fac
    out["b_linear"] = b_lin
    out["c_second_then_factor"] = c_fac
    out["c_second_then_linear"] = c_lin
    params = dict(b_factor=fac_b, c_second_then_factor=fac_c,
                  b_linear={c: lin_b[c].tolist() for c in CLASSES}, c_second_then_linear={c: lin_c[c].tolist() for c in CLASSES})
    return out, params


def _stats_block(outs: dict, ex_e: np.ndarray, cls_e: np.ndarray) -> dict:
    res = {}
    for name, est in outs.items():
        r = {"all": flip_stats(est, ex_e)}
        for code in CLASS_CODES:
            m = cls_e == code
            r[CLASSES[code]] = flip_stats(est[m], ex_e[m])
        res[name] = r
    return res


def _totals(fit_parts, ev_tags, ev_recs, ev_chunks, h_key) -> dict:
    """per evaluated size: measured vs smooth+jump over the evaluation chunks, before and after each correction (the correction
    applies to the flip rows; the non-flip rows keep the smooth term)"""
    res = {}
    for tag in ev_tags:
        rec = ev_recs[tag]
        parts = [_rows_of(rec, ev_chunks)]
        outs, _ = corrected_estimates(fit_parts, parts, h_key)
        cm = np.isin(rec["ch_index"], list(ev_chunks))
        meas = float(rec["ch_meas"][cm].sum())
        total_first = float(rec["ch_total"][cm].sum())
        smooth = float(rec["ch_smooth"][cm].sum())
        entry = dict(measured=meas, smooth=smooth, total_first_order=total_first,
                     ratio_meas_over_first_order=meas / total_first)
        for name, est in outs.items():
            after = total_first + float((est - parts[0]["est1"]).sum())
            entry[name] = dict(total=after, ratio_meas_over_total=meas / after)
        res[tag] = entry
    return res


def _split(fit_recs, ev_recs, fit_tags, ev_tags, fit_chunks, ev_chunks, h_key) -> dict:
    fit_parts = [_rows_of(fit_recs[t], fit_chunks) for t in fit_tags]
    ev_parts = [_rows_of(ev_recs[t], ev_chunks) for t in ev_tags]
    outs, params = corrected_estimates(fit_parts, ev_parts, h_key)
    ex_e = _cat(ev_parts, "exact")
    cls_e = _cat(ev_parts, "cls")
    sized = {}
    for t in ev_tags:
        p = [_rows_of(ev_recs[t], ev_chunks)]
        o, _ = corrected_estimates(fit_parts, p, h_key)
        sized[t] = _stats_block(o, p[0]["exact"], p[0]["cls"])
    return dict(fit_tags=list(fit_tags), eval_tags=list(ev_tags), fit_chunks=list(fit_chunks), eval_chunks=list(ev_chunks),
                pooled=_stats_block(outs, ex_e, cls_e), per_size=sized, params=params,
                totals=_totals(fit_parts, ev_tags, ev_recs, ev_chunks, h_key))


def cmd_evaluate(args):
    recs = load_rows(args.rows_dir)
    h_key = args.h_key
    report = {"h_key": h_key, "note": "est1 = g.d (first order, jump_term); a_second_order = est1 + 0.5 d^T H d; fits per class",
              "splits": {}}
    report["splits"]["chunk_fit_0-9_eval_10-19"] = _split(recs, recs, TAGS_ALL, TAGS_ALL, range(0, 10), range(10, 20), h_key)
    report["splits"]["size_fit_3e-3_1e-3_eval_1e-2"] = _split(recs, recs, ["+3e-03", "-3e-03", "+1e-03", "-1e-03"],
                                                              ["+1e-02", "-1e-02"], range(0, 20), range(0, 20), h_key)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1, default=float)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--rows-dir", default="/mnt/nvme/strata-data/qdh/router/jump")
    e.add_argument("--out", required=True)
    e.add_argument("--h-key", default="c2_h1e-03")
    args = ap.parse_args(argv)
    return cmd_evaluate(args)


if __name__ == "__main__":
    main()
