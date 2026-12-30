#!/usr/bin/env python3
"""Per-flip-row records for the jump term, one perturbation size per run (docs/DESIGN-router.md section 12.12).

jump_real.py gives the flip rows' exact loss change only as a chunk total.  This script runs the same chain (jump_real.py run: the
same base gradient cache, the same offline expert path, the same block size, the same dz) and keeps every flip row:

  est1      g . d                         the first-order smooth+jump estimate of the row (jump_term.py total_row on flip rows)
  smooth    the smooth prediction of the row (jump_term.py smooth_row)
  exact     the head's loss change of the row: rounding as flip_analysis.py (engine rounding), base and perturbed recorded R
  c2_h*     0.5 d^T H d, H d = (g(bo + h d) - g(bo - h d)) / (2h), g the analytic gradient of the head loss w.r.t. bo, computed with
            rounding off (the roundings are not differentiable at small h); for h in {1e-2, 1e-3}
  d         bo' - bo (routed output change, [n_flip, N]), margin, |d|, the entering/leaving expert and their routing weights
  cls       0 = the perturbed expert 162 enters the top-8 (positive size), 1 = it leaves (negative size)

Per chunk (ch_*): base loss, measured loss change (perturbed minus base, the chunk's loss json), the smooth and first-order totals over
all rows, the exact flip total, the flip count; the sums reproduce jump_real.py's flip_exact_measured / flip_smooth_plus_jump.

Usage (2 GB cap, CUDA hidden, one process at a time):
  systemd-run --scope -q -p MemoryMax=2G -p MemorySwapMax=0 nice -n 15 env CUDA_VISIBLE_DEVICES= PYTHONPATH=/tmp/ggufshim \
      /usr/bin/python3 tools/router_grad/jump_rows.py --tag +1e-02 --out /mnt/nvme/strata-data/qdh/router/jump/rows_+1e-02.npz
"""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage_a as sa  # noqa: E402
import jump_term as jt  # noqa: E402
import jump_term2 as jt2  # noqa: E402
import jump_real as jr  # noqa: E402

LAYER, EXPERT, K_PICK = jr.LAYER, jr.EXPERT, jr.K_PICK
H_STEPS = (1e-2, 1e-3)
BLOCK_ROWS = 128
HVP_ROWS = 32
DELTA_ROOT = jr.DELTA_ROOT


def hvp_second_order(head, wts64, HC, R_base, inj, d, tgt, mask):
    """0.5 d^T H d per row for the head loss as a function of the routed output bo (R = R_base + (bo - bo_base) * scale), by the central
    difference of the analytic gradient at bo_base +- h d (jt2.hvp_central), rounding off, float64.  Returns {h: [m] array}."""
    scale = (2 * torch.sigmoid(torch.as_tensor(inj, dtype=torch.float64) / HC)).numpy()        # [m, HC]
    Rb = np.asarray(R_base, np.float64)
    pts = []
    for h in H_STEPS:
        for sgn in (+1.0, -1.0):
            pts.append(Rb + (sgn * h) * d[:, None, :] * scale[:, :, None])
    m = d.shape[0]
    Rs = torch.as_tensor(np.concatenate(pts), dtype=torch.float64)
    ts = torch.as_tensor(np.tile(tgt, len(pts)), dtype=torch.long)
    ms = torch.as_tensor(np.tile(mask, len(pts)), dtype=torch.float64)
    sc_t = torch.as_tensor(np.tile(scale, (len(pts), 1)), dtype=torch.float64)
    with torch.no_grad():
        cache = sa.head_forward(Rs, head, False, wts64)
        _, dmq = sa.ce_blocks(cache["mq"], ts, ms, head, torch.float64)
        dR = sa.head_backward(cache, dmq, wts64, HC)
        gs = (dR * sc_t[:, :, None]).sum(1).numpy()                                             # [4m, N]
    out = {}
    for hi, h in enumerate(H_STEPS):
        gp = gs[(2 * hi) * m:(2 * hi + 1) * m]
        gm = gs[(2 * hi + 1) * m:(2 * hi + 2) * m]
        out[h] = jt2.second_order_term(d, jt2.hvp_central(gp, gm, h))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--trace", default=os.path.join(DELTA_ROOT, "grad1", "grad.rtr2"))
    ap.add_argument("--gguf", default="/home/Projects/models/qwen4-35b-a3b-unsloth-v31/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
    ap.add_argument("--grad-dir", default=os.path.join(DELTA_ROOT, "grad2"))
    ap.add_argument("--cache-dir", default=os.path.join(DELTA_ROOT, "jump", "gbo"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-chunks", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args(argv)
    return run(args)


def run(args):
    torch.set_num_threads(args.threads)
    alpha = float(args.tag)
    head = sa.GgufHead(args.gguf, hc_bf16=True)
    wts = head.tensors(torch.float32)
    wts64 = head.tensors(torch.float64)
    N, HC = head.n_embd, head.hc
    W = sa.load_router_gguf(args.gguf, LAYER)
    NE = W.shape[0]
    E = EXPERT
    w = np.load(os.path.join(args.grad_dir, "dir162.npy")).astype(np.float64).reshape(-1)
    w /= np.linalg.norm(w)
    b = np.zeros(NE, np.float64)
    b[E] = 1.0
    dW = sa.realised_router(W, alpha, b, w).astype(np.float64) - W.astype(np.float64)
    dw = dW[E]
    loss = json.load(open(os.path.join(args.grad_dir, "loss_delta_%s.json" % args.tag)))
    pert_loss = {c["index"]: c["loss"] for c in loss["chunks"]}
    base_loss = {int(k): v for k, v in json.load(open(os.path.join(args.cache_dir, "base_loss.json"))).items()}
    ex = jr.Experts(args.gguf, LAYER)
    lim = args.max_chunks or None
    base_gen = itertools.islice(sa.iter_chunks(args.trace, N, HC, NE), lim)
    pert_gen = itertools.islice(sa.iter_chunks(os.path.join(args.grad_dir, "delta_%s.rtr2" % args.tag), N, HC, NE), lim)

    rec = {k: [] for k in ("chunk", "row", "cls", "exp_in", "exp_out", "margin", "dnorm", "w_in", "w_out", "est1", "smooth", "exact",
                           "c2_h1e-02", "c2_h1e-03", "d")}
    chunk_rec = {k: [] for k in ("ch_index", "ch_base_loss", "ch_meas", "ch_smooth", "ch_total", "ch_exact_flip", "ch_nflip")}
    t_start = time.perf_counter()
    for i, (cb, cp) in enumerate(zip(base_gen, pert_gen)):
        if not np.array_equal(cb.pos, cp.pos) or not np.array_equal(cb.tok, cp.tok):
            raise SystemExit("chunk %d: base and perturbed rows differ" % i)
        if not cb.has_x.all():
            raise SystemExit("chunk %d: rows without router input x" % i)
        gpath = os.path.join(args.cache_dir, "gbo_%03d.npy" % i)
        if not os.path.exists(gpath) or i not in base_loss:
            raise SystemExit("chunk %d: base gradient cache missing (%s)" % (i, gpath))
        g_all = np.load(gpath).astype(np.float64)
        n = cb.n
        x_all = cb.X.astype(np.float64)
        pl_all = x_all @ dw
        zall = cb.logits.astype(np.float64)
        tgt_np, mask_np = sa.targets(cb)
        ch_smooth = ch_total = ch_exact = 0.0
        ch_nflip = 0
        for r0 in range(0, n, BLOCK_ROWS):
            r1 = min(n, r0 + BLOCK_ROWS)
            zb = zall[r0:r1]
            ids_b = cb.ids[r0:r1]
            yb = cb.y[r0:r1].astype(np.float64)
            g_b = g_all[r0:r1]
            dz = np.zeros((r1 - r0, NE), np.float64)
            dz[:, E] = pl_all[r0:r1]
            memo = {}

            def y_of(row, e, _x=cb.X[r0:r1], _m=memo):
                key = (int(row), int(e))
                if key not in _m:
                    _m[key] = ex.out(int(e), _x[row:row + 1])[0]
                return _m[key]

            jr_ = jt.jump_term(zb, ids_b, yb, dz, g_b, K_PICK, y_of=y_of)
            ch_smooth += float(jr_.smooth_row.sum())
            ch_total += float(jr_.total_row.sum())
            fl = jr_.flip_rows
            if fl.size == 0:
                continue
            ch_nflip += int(fl.size)
            det = [jt2.flip_output_change(zb, ids_b, yb, dz, K_PICK, int(t), y_of) for t in fl]
            d = np.stack([x["d"] for x in det])
            bo = np.stack([x["bo"] for x in det])
            est1 = jr_.total_row[fl].copy()
            g_fl = g_b[fl]
            dot_check = np.abs((g_fl * d).sum(1) - est1).max()
            if dot_check > 1e-8 * max(1.0, np.abs(est1).max()):
                raise SystemExit("chunk %d block %d: g.d differs from jump_term total_row by %.3e" % (i, r0, dot_check))

            fi = fl + r0
            # exact: the head with rounding, base and perturbed recorded residuals (as jump_real.py)
            Rcat = torch.as_tensor(np.concatenate([cb.R[fi], cp.R[fi]]), dtype=torch.float32)
            tcat = torch.as_tensor(np.concatenate([tgt_np[fi], tgt_np[fi]]), dtype=torch.long)
            mcat = torch.as_tensor(np.concatenate([mask_np[fi], mask_np[fi]]), dtype=torch.float32)
            with torch.no_grad():
                cache = sa.head_forward(Rcat, head, True, wts)
                lse, tl = sa.lse_target(cache["mq"], tcat, head, torch.float32)
                lrow = (mcat * (lse - tl)).numpy().astype(np.float64)
            del cache
            m = fl.size
            exact = lrow[m:] - lrow[:m]

            # second order: gradients at bo +- h d (rounding off, float64), in sub-batches of HVP_ROWS flip rows (memory cap)
            c2 = {h: np.zeros(m) for h in H_STEPS}
            for s0 in range(0, m, HVP_ROWS):
                s1 = min(m, s0 + HVP_ROWS)
                c2_part = hvp_second_order(head, wts64, HC, cb.R[fi[s0:s1]], cb.inj[fi[s0:s1]], d[s0:s1], tgt_np[fi[s0:s1]],
                                           mask_np[fi[s0:s1]])
                for h in H_STEPS:
                    c2[h][s0:s1] = c2_part[h]

            smooth_fl = jr_.smooth_row[fl]
            margin = jr_.margin[fl]
            dn = np.sqrt((d * d).sum(1))
            for j, t in enumerate(fl):
                x = det[j]
                ent, lft = x["entered"], x["left"]
                if len(ent) != 1 or len(lft) != 1:
                    raise SystemExit("chunk %d row %d: expected one entering and one leaving expert, got %s %s" % (i, t, ent, lft))
                rec["chunk"].append(i)
                rec["row"].append(int(r0 + t))
                rec["cls"].append(0 if ent[0] == E else 1)
                rec["exp_in"].append(ent[0])
                rec["exp_out"].append(lft[0])
                rec["margin"].append(margin[j])
                rec["dnorm"].append(dn[j])
                rec["w_in"].append(x["w_in"])
                rec["w_out"].append(x["w_out"])
                rec["est1"].append(est1[j])
                rec["smooth"].append(smooth_fl[j])
                rec["exact"].append(exact[j])
                rec["c2_h1e-02"].append(c2[1e-2][j])
                rec["c2_h1e-03"].append(c2[1e-3][j])
                rec["d"].append(d[j].astype(np.float32))
            ch_exact += float(exact.sum())
        base = base_loss[i]
        chunk_rec["ch_index"].append(i)
        chunk_rec["ch_base_loss"].append(base)
        chunk_rec["ch_meas"].append(pert_loss[i] - base)
        chunk_rec["ch_smooth"].append(ch_smooth)
        chunk_rec["ch_total"].append(ch_total)
        chunk_rec["ch_exact_flip"].append(ch_exact)
        chunk_rec["ch_nflip"].append(ch_nflip)
        print(json.dumps(dict(chunk=i, rows=n, flips=ch_nflip, exact_flip=round(ch_exact, 4), elapsed_s=round(
            time.perf_counter() - t_start, 1), rss_mb=round(sa._rss_mb(), 1))), flush=True)

    arrays = {}
    for k, v in rec.items():
        if k == "d":
            arrays[k] = np.stack(v).astype(np.float32) if v else np.zeros((0, N), np.float32)
        elif k in ("cls", "exp_in", "exp_out", "chunk", "row"):
            arrays[k] = np.asarray(v, np.int64)
        else:
            arrays[k] = np.asarray(v, np.float64)
    for k, v in chunk_rec.items():
        arrays[k] = np.asarray(v, np.int64 if k in ("ch_index", "ch_nflip") else np.float64)
    arrays["alpha"] = np.asarray(alpha)
    np.savez_compressed(args.out, **arrays)
    print("wrote %s: %d flip rows, %d chunks" % (args.out, arrays["chunk"].size, arrays["ch_index"].size), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
