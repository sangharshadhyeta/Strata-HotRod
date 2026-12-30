#!/usr/bin/env python3
"""Top-K flip analysis of one router-delta measurement (docs/qdh-proposals/router_grad_discrepancy.md).

Walks the base and the perturbed last-layer GRAD traces chunk by chunk, in lockstep, and for one delta (alpha, direction w, expert E):
  (1) per row: whether the top-K set changed, and whether E entered or left it;
  (2) the recorded logit change at E against the realised router change dW[E] . x (x = recorded router input);
  (3) the recorded residual change against scale * (bo_pert - bo_base), with bo = sum_k w_k y_k + sh * sigmoid(sg) from the recorded rows;
  (4) for the rows whose set changed: the exact per-row loss change (torch head with engine rounding, as stage_a.py `loss`) and the
      gradient's prediction for those rows (dz[:, E] * dW[E] . x, dz from stage_a.grad_chunk on the base rows).
Only the rows with a changed set need the head; the total gradient prediction is computed for every row as a check against plan.json.

Run with the system python (torch, gguf) under the memory cap:
  systemd-run --scope -q -p MemoryMax=2G -p MemorySwapMax=0 nice -n 15 /usr/bin/python3 tools/router_grad/flip_analysis.py \
      --base T0 --pert T1 --gguf G --dir w.npy --alpha A --measured-total M --predicted P --out OUT.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage_a as sa  # noqa: E402


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def bo_of(ch, r0, r1):
    """the combine's output for rows r0:r1, from the recorded rows (src/prefill/kernels.cu:2463-2478), float64"""
    w = ch.w[r0:r1].astype(np.float64)
    y = ch.y[r0:r1].astype(np.float64)
    return (w[..., None] * y).sum(1) + ch.sh[r0:r1].astype(np.float64) * sig(ch.sg[r0:r1].astype(np.float64))[:, None]


BLOCK = 128   # rows per block for the residual check (bounds the float64 temporaries under the 2 GB cap)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--pert", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--expert", type=int, default=162)
    ap.add_argument("--layer", type=int, default=39)
    ap.add_argument("--base-total", type=float, default=24401.267)
    ap.add_argument("--measured-total", type=float, required=True, help="total_loss of this delta's loss json")
    ap.add_argument("--predicted", type=float, default=None, help="predicted_loss_change of this alpha in plan.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)

    head = sa.GgufHead(args.gguf, hc_bf16=True)
    wts = head.tensors(torch.float32)
    W = sa.load_router_gguf(args.gguf, args.layer)               # (NE, N), bf16-rounded as the engine holds it
    NE, N = W.shape
    E = args.expert
    w = np.load(args.dir).astype(np.float64).reshape(-1)
    w /= np.linalg.norm(w)
    b = np.zeros(NE, np.float64)
    b[E] = 1.0
    dW = sa.realised_router(W, args.alpha, b, w).astype(np.float64) - W.astype(np.float64)
    dw = dW[E]
    HC = head.hc

    n_rows = n_changed = n_enter = n_left = n_other = 0
    dl_all, pl_all = [], []
    res_err_max, res_dR_max, res_err_flip = 0.0, 0.0, 0.0
    pred_all = 0.0
    flip = {"entered": [0.0, 0.0, 0], "left": [0.0, 0.0, 0], "other": [0.0, 0.0, 0]}   # [measured, predicted, rows]
    chunks_out = []

    for i, (cb, cp) in enumerate(zip(sa.iter_chunks(args.base, N, HC, NE), sa.iter_chunks(args.pert, N, HC, NE))):
        if not (np.array_equal(cb.pos, cp.pos) and np.array_equal(cb.tok, cp.tok)):
            raise SystemExit("chunk %d: base and perturbed rows differ" % i)
        if not cb.has_x.all():
            raise SystemExit("chunk %d: rows without router input x" % i)
        n = cb.n
        n_rows += n
        x = cb.X.astype(np.float64)

        # (2) logit change at E
        dl = cp.logits[:, E].astype(np.float64) - cb.logits[:, E].astype(np.float64)
        pl = x @ dw
        dl_all.append(dl)
        pl_all.append(pl)

        # (3) residual change against the combine's change through the write's scale, in row blocks
        err_row = np.zeros(n)
        dR_max = 0.0
        for r0 in range(0, n, BLOCK):
            r1 = min(n, r0 + BLOCK)
            scale = 2.0 * sig(cb.inj[r0:r1].astype(np.float64) / HC)
            dR_pred = (bo_of(cp, r0, r1) - bo_of(cb, r0, r1))[:, None, :] * scale[:, :, None]
            dR = cp.R[r0:r1].astype(np.float64) - cb.R[r0:r1].astype(np.float64)
            err_row[r0:r1] = np.abs(dR - dR_pred).reshape(r1 - r0, -1).max(1)
            dR_max = max(dR_max, float(np.abs(dR).max()))

        # (1) top-K set changes
        sb = np.sort(cb.ids, 1)
        sp = np.sort(cp.ids, 1)
        changed = (sb != sp).any(1)
        in_b = (cb.ids == E).any(1)
        in_p = (cp.ids == E).any(1)
        entered = in_p & ~in_b
        left = in_b & ~in_p
        other = changed & ~(entered | left)
        n_changed += int(changed.sum())
        n_enter += int(entered.sum())
        n_left += int(left.sum())
        n_other += int(other.sum())
        res_err_max = max(res_err_max, float(err_row.max()))
        res_dR_max = max(res_dR_max, dR_max)
        if changed.any():
            res_err_flip = max(res_err_flip, float(err_row[changed].max()))

        # exact per-row loss change and gradient prediction for the rows whose set changed (the total prediction is plan.json's)
        rows = np.where(changed)[0]
        chunk_rec = dict(index=i, rows=n, changed=int(changed.sum()), entered=int(entered.sum()), left=int(left.sum()))
        if rows.size:
            tgt_np, mask_np = sa.targets(cb)
            k = rows.size
            Rcat = torch.as_tensor(np.concatenate([cb.R[rows], cp.R[rows]]), dtype=torch.float32)
            tcat = torch.as_tensor(np.concatenate([tgt_np[rows], tgt_np[rows]]), dtype=torch.long)
            mcat = torch.as_tensor(np.concatenate([mask_np[rows], mask_np[rows]]), dtype=torch.float32)
            with torch.no_grad():
                cache = sa.head_forward(Rcat, head, True, wts)
                lse, tl = sa.lse_target(cache["mq"], tcat, head, torch.float32)
                lrow = (mcat * (lse - tl)).numpy().astype(np.float64)
            dloss = lrow[k:] - lrow[:k]
            dz = sa.grad_chunk(cb, head, wts, torch.float32, rounding=True, rows=rows)["dz"].cpu().numpy().astype(np.float64)
            pred_rows = dz[:, E] * pl[rows]
            pred_row = np.zeros(n)
            pred_row[rows] = pred_rows
            for name, mask in (("entered", entered), ("left", left), ("other", other)):
                sel = mask[rows]
                if sel.any():
                    flip[name][0] += float(dloss[sel].sum())
                    flip[name][1] += float(pred_rows[sel].sum())
                    flip[name][2] += int(sel.sum())
            chunk_rec.update(flip_measured=float(dloss.sum()), flip_predicted=float(pred_rows.sum()))
        chunks_out.append(chunk_rec)
        print(json.dumps(chunk_rec), flush=True)

    dl_cat = np.concatenate(dl_all)
    pl_cat = np.concatenate(pl_all)
    nz = np.abs(pl_cat) > 1e-12
    slope = float((dl_cat * pl_cat).sum() / max((pl_cat ** 2).sum(), 1e-300))
    measured_change = args.measured_total - args.base_total
    flip_meas = sum(v[0] for v in flip.values())
    flip_pred = sum(v[1] for v in flip.values())
    if args.predicted is None:
        raise SystemExit("--predicted (plan.json predicted_loss_change for this alpha) is required")
    pred_all = args.predicted
    gap_total = measured_change - pred_all
    gap_flip = flip_meas - flip_pred
    out = dict(
        alpha=args.alpha, expert=E, rows=n_rows, changed_rows=n_changed, entered_E=n_enter, left_E=n_left, changed_not_E=n_other,
        logit_slope_recorded_over_realised=slope,
        logit_ratio_median=float(np.median(dl_cat[nz] / pl_cat[nz])) if nz.any() else None,
        logit_max_abs_err=float(np.abs(dl_cat - pl_cat).max()), logit_max_abs_pred=float(np.abs(pl_cat).max()),
        residual_max_abs_err=res_err_max, residual_max_abs_dR=res_dR_max, residual_max_abs_err_flip_rows=res_err_flip,
        flip_measured={k: v[0] for k, v in flip.items()}, flip_predicted={k: v[1] for k, v in flip.items()},
        flip_rows={k: v[2] for k, v in flip.items()},
        measured_change=measured_change, predicted_total_plan=args.predicted,
        gap_total=gap_total, gap_flip_rows=gap_flip, gap_nonflip_rows=gap_total - gap_flip,
        flip_share_of_gap=(gap_flip / gap_total) if gap_total != 0 else None, chunks=chunks_out,
    )
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    summary = {k: v for k, v in out.items() if k != "chunks"}
    print(json.dumps(summary, indent=1), flush=True)
    return out


if __name__ == "__main__":
    main()
