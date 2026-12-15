#!/usr/bin/env python3
"""The jump term of the router gradient (docs/DESIGN-router.md section 12; the gap in docs/qdh-proposals/router_grad_discrepancy.md).

The smooth gradient (stage_a.py) holds the picks fixed. A non-picked expert has zero gradient, so it cannot see an expert
entering the top-K, and it sees only part of a leaving expert's effect. For a router change dz (a change of the logits, per row and
expert) this module:
  (a) finds the rows whose top-K set changes (the flip rows) and which expert enters or leaves them;
  (b) gives the JUMP: the loss change of the flip rows beyond the smooth prediction;
  (c) gives the total = smooth + jump, per row and summed.

Model, per row t (the MoE output of the last layer; the shared expert is left out because the router does not touch it):
  routing   q_k = softmax over the picks of the logits z            (kernels.cu route_kernel: w = p[ids] / sum p[ids])
  output    bo_r = sum_k q_k y_k                                    (y_k: the pick's output, recorded)
  loss      dL ~= g_bo . (bo_r' - bo_r)                              (g_bo = dL/dbo at the base; first order in bo)
  smooth    dL/dz_e = q_e g_bo . (y_e - bo_r) for e a pick, 0 otherwise; smooth_row = sum_e (dL/dz_e) dz_e
            (the fixed-pick prediction; equal to the analytic gradient of stage_a.py on the picks)
  perturbed z' = z + dz; the new top-K is the top-K of z' (ties to the lower index, as route_kernel does); q' is the softmax over the
            new picks of z'.
A flip row (the top-K set changed) has total_row = g_bo . (bo_r' - bo_r) and jump_row = total_row - smooth_row.
A non-flip row has total_row = smooth_row and jump_row = 0 (its set is unchanged, so the smooth term is the whole first-order change).

Inputs (one chunk of n rows; NE experts, K picks, N = n_embd):
  z        [n, NE]    RECORDED: the router GEMM's logits (GRADL "logits", tools/predictor/trace_reader.py, the last layer only)
  ids      [n, K]     RECORDED: the picks in rank order (GRADL "ids"); checked against the top-K of z (check_ids)
  y_pick   [n, K, N]  RECORDED: the picks' outputs as the combine reads them, row scale included (GRADL "y")
  dz       [n, NE]    the perturbation's logit change per row and expert. For a rank-1 router delta W' = W + alpha b w^T:
                      dz = perturbation_logits(x, w, b, alpha) with x the recorded router input (the "x" of the prefill
                      record, tools/predictor/trace_reader.py; needs STRATA_ROUTER_TRACE_PREFILL_EVERY=1 for every row). Realised values differ from this by the bf16 rounding of W' (one step).
  g_bo     [n, N]     NOT RECORDED: dL/dbo per row at the base (the head backward; stage_a.py computes it as `dbo`, line ~434,
                      and does not return it today). Explicit input.
  y_of     callable(row, expert) -> float array [N]
                      NOT RECORDED: the output of a NON-picked expert on a row, row scale included. Needed only for an expert that
                      enters a flip row. Explicit input; may be None when no row flips (a flip without it raises).

Outputs (JumpResult): flip_rows, entered and left (row, expert) pairs, margin (the rank-K vs rank-K+1 logit gap of the base), per-row
smooth_row, total_row, jump_row, and the sums smooth_total, jump_total, total.

Not modelled: the head's second-order terms (error is 0.5 * d(bo)^T M d(bo) per flip row for a head with Hessian M); the Q8/bf16
roundings of the engine; the routing clamp (fmaxf of the picked sum, 6.1e-5), which matters only when all picks have tiny weight.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np


@dataclass
class JumpResult:
    flip_rows: np.ndarray                       # int [n_flip]: rows whose top-K set changed
    entered: list = field(default_factory=list)   # (row, expert) that entered the top-K
    left: list = field(default_factory=list)      # (row, expert) that left the top-K
    margin: Optional[np.ndarray] = None           # float [n]: z_(K) - z_(K+1) of the base (rank-K vs rank-K+1 gap, descending)
    smooth_row: Optional[np.ndarray] = None       # float [n]
    total_row: Optional[np.ndarray] = None        # float [n]
    jump_row: Optional[np.ndarray] = None         # float [n]

    @property
    def smooth_total(self) -> float:
        return float(self.smooth_row.sum())

    @property
    def jump_total(self) -> float:
        return float(self.jump_row.sum())

    @property
    def total(self) -> float:
        return float(self.total_row.sum())


def perturbation_logits(x: np.ndarray, w: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    """dz[t, e] = alpha * b_e * (w . x_t) for a rank-1 router delta (engine: logit'_e = logit_e + alpha b_e (w . x))."""
    x = np.asarray(x, np.float64)
    return alpha * (x @ np.asarray(w, np.float64))[:, None] * np.asarray(b, np.float64)[None, :]


def _softmax(v: np.ndarray) -> np.ndarray:
    """softmax along the last axis (the picks' logits: the weights the route renormalises to)"""
    m = v.max(axis=-1, keepdims=True)
    e = np.exp(v - m)
    return e / e.sum(axis=-1, keepdims=True)


def _top_k(z: np.ndarray, k: int) -> np.ndarray:
    """top-k ids in rank order, ties to the lower index (a stable sort of -z), as route_kernel's selection"""
    return np.argsort(-z, axis=1, kind="stable")[:, :k]


def jump_term(z, ids, y_pick, dz, g_bo, k: int, y_of: Optional[Callable] = None, check_ids: bool = True) -> JumpResult:
    z = np.asarray(z, np.float64)
    ids = np.asarray(ids, np.int64)
    y_pick = np.asarray(y_pick, np.float64)
    dz = np.asarray(dz, np.float64)
    g_bo = np.asarray(g_bo, np.float64)
    n, ne = z.shape
    if ids.shape != (n, k) or y_pick.shape[:2] != (n, k) or dz.shape != z.shape or g_bo.shape[0] != n:
        raise ValueError("shapes: z %s ids %s y_pick %s dz %s g_bo %s, K=%d" % (z.shape, ids.shape, y_pick.shape, dz.shape, g_bo.shape, k))
    if check_ids:
        bad = int((np.sort(_top_k(z, k), 1) != np.sort(ids, 1)).any(1).sum())
        if bad:
            raise ValueError("%d row(s): the recorded picks are not the top-%d of the recorded logits (ties or a different route)" % (bad, k))

    # base: the routed output and the smooth gradient on the fixed picks
    zk = np.take_along_axis(z, ids, 1)
    q = _softmax(zk)                                              # [n, k]
    bo = np.einsum("nk,nkd->nd", q, y_pick)                       # [n, N] routed output
    s_pick = q * np.einsum("nd,nkd->nk", g_bo, y_pick - bo[:, None, :])   # dL/dz at the picks
    smooth_row = (s_pick * np.take_along_axis(dz, ids, 1)).sum(1)

    zs = -np.sort(-z, axis=1)
    margin = zs[:, k - 1] - zs[:, k]

    # perturbed routing: the new top-K of z + dz
    z2 = z + dz
    ids2 = _top_k(z2, k)
    flip = (np.sort(ids2, 1) != np.sort(ids, 1)).any(1)
    flip_rows = np.where(flip)[0]

    total_row = smooth_row.copy()
    entered, left = [], []
    for t in flip_rows:
        old = {int(e): k_ for k_, e in enumerate(ids[t])}
        new = [int(e) for e in ids2[t]]
        ys = []
        for e in new:
            if e in old:
                ys.append(y_pick[t, old[e]])
            else:
                if y_of is None:
                    raise ValueError("row %d: expert %d enters the top-%d and no y_of was given (its output is not recorded)" % (t, e, k))
                ys.append(np.asarray(y_of(int(t), e), np.float64))
                entered.append((int(t), e))
        q2 = _softmax(z2[t, ids2[t]])
        bo2 = q2 @ np.stack(ys)
        total_row[t] = float(g_bo[t] @ (bo2 - bo[t]))
        for e in old:
            if e not in new:
                left.append((int(t), e))

    return JumpResult(flip_rows=flip_rows, entered=entered, left=left, margin=margin, smooth_row=smooth_row,
                      total_row=total_row, jump_row=total_row - smooth_row)
