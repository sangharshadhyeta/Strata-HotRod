#!/usr/bin/env python3
"""Stage 2 of the jump term on the real 15 Dec recordings (docs/DESIGN-router.md section 12).

Two subcommands (torch CPU and gguf; read-only on the traces and the GGUF; no engine, no GPU):

  offline  Validate the offline expert-output path: for evenly spaced prompt rows of chunk 0 of the base GRADL trace, compute the output
           of each PICKED expert from the recorded router input x (layer_table.py:146-148 formula, silu gate, Q5_K / Q6_K dequantised
           from the GGUF) and compare with the recorded y (the Dm row each (t, j) slot reads, times its row scale; prefill.cpp:6529-6540).

  run      The real-data run of jump_term.py for every recorded perturbation at once (base + the six delta traces read in lockstep, one
           chunk at a time, so the base gradient is computed once per chunk).  Per perturbation: the smooth prediction (all rows), the
           smooth + jump prediction (flip rows: the new top-K of z + dz, the entering expert's output from the offline path), the exact
           per-flip-row loss change (torch head with engine rounding, as flip_analysis.py), and the non-flip-row ratio.

Perturbation (as flip_analysis.py): router row E = 162 of layer 39 changed along dir162.npy; realised dW = realised_router(W, alpha) - W
(one bf16 rounding); dz[:, E] = x . dW[E] per row, other experts unchanged (the single-row delta; checked against the recorded logits).

Usage (2 GB cap, one process at a time, CUDA hidden):
  systemd-run --scope -q -p MemoryMax=2G -p MemorySwapMax=0 nice -n 15 env CUDA_VISIBLE_DEVICES= PYTHONPATH=<shim> \
      <python> tools/router_grad/jump_real.py offline --trace T --gguf G [--rows 64]
  ... jump_real.py run --trace T --gguf G --grad-dir D --out OUT.json [--max-chunks N]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage_a as sa  # noqa: E402
import jump_term as jt  # noqa: E402

LAYER = 39
EXPERT = 162
K_PICK = 8
BASE_TOTAL = 24401.267                     # the base run's total loss (15 Dec, the same constant as flip_analysis.py)
DELTA_ROOT = "/mnt/nvme/strata-data/qdh/router"
TAGS = ["+1e-02", "-1e-02", "+3e-03", "-3e-03", "+1e-03", "-1e-03"]
EXPERT_TENSORS = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")
# sensitivity variants: name -> (seed, relative scale of the candidate outputs)
VARIANTS = {"pm2_s%d" % s_: (s_, 0.02) for s_ in range(5)}
VARIANTS["pm5_s0"] = (0, 0.05)


def silu(z):
    return z / (1.0 + np.exp(-z))


class Experts:
    """The routed experts of one layer, dequantised from the GGUF one expert at a time (a small cache; expert = [inter, n_embd] slices)."""

    def __init__(self, gguf_path, layer, cache=6):
        from gguf import GGUFReader
        from gguf import quants
        self._quants = quants
        r = GGUFReader(gguf_path, "r")
        self.t = {}
        for t in r.tensors:
            for n in EXPERT_TENSORS:
                if t.name == "blk.%d.%s.weight" % (layer, n):
                    self.t[n] = t
        if len(self.t) != 3:
            raise SystemExit("layer %d: expert tensors not found in %s" % (layer, gguf_path))
        self.cache_max = cache
        self._fd = os.open(gguf_path, os.O_RDONLY)
        self._cache = {}
        self.calls = 0

    def _slice(self, t, e):
        # read the expert's bytes with pread at the tensor's absolute offset (no mmap: mapped pages were counted against the 2 GB cap)
        nb = int(t.n_bytes) // int(t.shape[-1])
        raw = os.pread(self._fd, nb, int(t.data_offset) + e * nb)
        d = np.frombuffer(raw, np.uint8).reshape(tuple(t.data.shape[1:]))
        if t.tensor_type.name == "F32":
            return np.asarray(d, np.float32)
        if t.tensor_type.name == "F16":
            return np.asarray(d).view(np.float16).astype(np.float32)
        return self._quants.dequantize(d, t.tensor_type).astype(np.float32)

    def weights(self, e):
        if e not in self._cache:
            if len(self._cache) >= self.cache_max:
                self._cache.pop(next(iter(self._cache)))
            wg, wu, wd = (self._slice(self.t[n], e) for n in EXPERT_TENSORS)
            self._cache[e] = (wg, wu, wd)
        return self._cache[e]

    def out(self, e, x):
        """expert e's output for rows x [m, N] (f32): (silu(x Wg^T) * (x Wu^T)) Wd^T, as layer_table.py:146-148"""
        self.calls += 1
        wg, wu, wd = self.weights(e)
        x = np.asarray(x, np.float32).reshape(-1, wg.shape[1])
        return (silu(x @ wg.T) * (x @ wu.T)) @ wd.T


def cmd_offline(args):
    torch.set_num_threads(2)
    ex = Experts(args.gguf, LAYER)
    gen = sa.iter_chunks(args.trace, args.n_embd, args.hc, args.n_expert)
    ch = next(gen)
    del gen
    n = ch.n
    rows = np.linspace(0, n - 1, args.rows).astype(int)
    rows = rows[ch.has_x[rows]]
    X = ch.X.astype(np.float32)
    ids = ch.ids
    K = ids.shape[1]
    off = np.zeros((rows.size, K, ch.y.shape[2]), np.float64)
    t0 = time.perf_counter()
    for e in np.unique(ids[rows]):
        pairs = [(i, j) for i, r in enumerate(rows) for j in range(K) if ids[r, j] == e]
        ii = np.array([p[0] for p in pairs])
        jj = np.array([p[1] for p in pairs])
        off[ii, jj] = ex.out(int(e), X[rows[ii]])
    dt = time.perf_counter() - t0
    y = ch.y[rows].astype(np.float64)
    diff = off - y
    report = dict(chunk0_rows=int(n), rows_checked=int(rows.size), experts_dequantised=len(np.unique(ids[rows])), seconds=round(dt, 1),
                  per_rank=[])
    rel_all = []
    for j in range(K):
        d = diff[:, j]
        yn = np.sqrt((y[:, j] ** 2).sum(1))
        rel = np.sqrt((d ** 2).sum(1)) / np.maximum(yn, 1e-30)
        rel_all.append(rel)
        slope = float((off[:, j] * y[:, j]).sum() / max((y[:, j] ** 2).sum(), 1e-300))
        report["per_rank"].append(dict(rank=j + 1, max_abs=float(np.abs(d).max()), rms_y=float(np.sqrt((y[:, j] ** 2).mean())),
                                       rel_median=float(np.median(rel)), rel_max=float(rel.max()), slope_offline_over_recorded=slope))
    rel_all = np.concatenate(rel_all)
    report["rel_median_all"] = float(np.median(rel_all))
    report["rel_max_all"] = float(rel_all.max())
    report["rel_global"] = float(np.sqrt((diff ** 2).sum()) / np.sqrt((y ** 2).sum()))
    # the bf16 noise scale of the input: the same formula with x perturbed by one bf16 half-ulp per element (relative 2^-9, uniform sign)
    rng = np.random.default_rng(0)
    noise_rel = []
    for e in np.unique(ids[rows])[:8]:
        pairs = [(i, j) for i, r in enumerate(rows) for j in range(K) if ids[r, j] == e]
        ii = np.array([p[0] for p in pairs])
        xe = X[rows[ii]]
        xn = xe * (1.0 + rng.uniform(-1, 1, xe.shape).astype(np.float32) * 2.0 ** -9)
        a, b = ex.out(int(e), xe), ex.out(int(e), xn)
        noise_rel.extend(list(np.sqrt(((a - b) ** 2).sum(1)) / np.maximum(np.sqrt((a ** 2).sum(1)), 1e-30)))
    report["input_bf16_noise_rel_median"] = float(np.median(noise_rel))
    report["input_bf16_noise_rel_max"] = float(np.max(noise_rel))
    # the expert input check: the recorded router input is bf16(mixed); the expert GEMMs read mixed (f32) through Q8 (checked in the source)
    print(json.dumps(report, indent=1), flush=True)
    return report


class FlipAcc:
    def __init__(self):
        self.n_rows = self.n_changed = self.n_enter = self.n_left = self.n_other = 0
        self.smooth_all = self.total_all = 0.0
        self.smooth_flip = self.total_flip = self.exact_flip = 0.0
        self.entered_outside_window = 0
        self.entered_total = 0
        self.dl_rec, self.pl_rec = [], []
        self.chunks = []
        self.var_total = {}      # sensitivity: smooth+jump total over all rows, candidate outputs scaled (name -> sum)


BLOCK_ROWS = 128   # rows per jump_term call: bounds the float64 temporaries under the 2 GB cap (the sums are additive over rows)


def cmd_run(args):
    torch.set_num_threads(args.threads)
    head = sa.GgufHead(args.gguf, hc_bf16=True)
    wts = head.tensors(torch.float32)
    N, HC = head.n_embd, head.hc
    W = sa.load_router_gguf(args.gguf, LAYER)
    NE = W.shape[0]
    E = EXPERT
    w = np.load(os.path.join(args.grad_dir, "dir162.npy")).astype(np.float64).reshape(-1)
    w /= np.linalg.norm(w)
    b = np.zeros(NE, np.float64)
    b[E] = 1.0
    plan = json.load(open(os.path.join(args.grad_dir, "plan", "plan.json")))
    ex = Experts(args.gguf, LAYER)

    tags = args.tags.split(",") if args.tags else TAGS
    paths = {}
    for tag in tags:
        alpha = float(tag)
        loss = json.load(open(os.path.join(args.grad_dir, "loss_delta_%s.json" % tag)))
        pred = [r for r in plan["rows"] if abs(r["alpha"] - alpha) < 1e-12][0]["predicted_loss_change"]
        paths[tag] = dict(alpha=alpha, trace=os.path.join(args.grad_dir, "delta_%s.rtr2" % tag), measured_total=loss["total_loss"],
                          loss_chunks=loss["chunks"],
                          plan_pred=pred, dW=sa.realised_router(W, alpha, b, w).astype(np.float64) - W.astype(np.float64), acc=FlipAcc())
    import itertools
    lim = args.max_chunks or None
    base_gen = itertools.islice(sa.iter_chunks(args.trace, N, HC, NE), lim)
    pert_gens = {tag: itertools.islice(sa.iter_chunks(p["trace"], N, HC, NE), lim) for tag, p in paths.items()}
    t_start = time.perf_counter()
    base_loss = {}                                            # per-chunk base loss (grad_chunk's CE), cached with the gradient
    losscache = os.path.join(args.cache_dir, "base_loss.json") if args.cache_dir else None
    if losscache and os.path.exists(losscache):
        base_loss = {int(k): v for k, v in json.load(open(losscache)).items()}
    for i, cb in enumerate(base_gen):
        cps = {tag: next(g) for tag, g in pert_gens.items()}
        if not cb.has_x.all():
            raise SystemExit("chunk %d: rows without router input x" % i)
        n = cb.n
        x_all = cb.X.astype(np.float64)
        gcache = os.path.join(args.cache_dir, "gbo_%03d.npy" % i) if args.cache_dir else None
        t0 = time.perf_counter()
        if gcache and os.path.exists(gcache) and i in base_loss:   # the base gradient does not depend on the perturbation: computed once
            g_all = np.load(gcache).astype(np.float64)
        else:
            res = sa.grad_chunk(cb, head, wts, torch.float32, rounding=True)
            g_all = res["g_bo"].cpu().numpy().astype(np.float64)
            base_loss[i] = float(res["loss"])
            if gcache:
                np.save(gcache, g_all.astype(np.float32))
                json.dump({str(k): v for k, v in base_loss.items()}, open(losscache, "w"))
            del res
        t_grad = time.perf_counter() - t0
        zall = cb.logits.astype(np.float64)
        tgt_np, mask_np = sa.targets(cb)
        for tag, p in paths.items():
            cp = cps[tag]
            if not (np.array_equal(cb.pos, cp.pos) and np.array_equal(cb.tok, cp.tok)):
                raise SystemExit("chunk %d (%s): base and perturbed rows differ" % (i, tag))
            acc = p["acc"]
            dw = p["dW"][E]
            pl_all = x_all @ dw
            dl = cp.logits[:, E].astype(np.float64) - cb.logits[:, E].astype(np.float64)
            acc.dl_rec.append(dl)
            acc.pl_rec.append(pl_all)
            sum_rows = 0
            for r0 in range(0, n, BLOCK_ROWS):
                r1 = min(n, r0 + BLOCK_ROWS)
                zb = zall[r0:r1]
                ids_b = cb.ids[r0:r1]
                yb = cb.y[r0:r1].astype(np.float64)
                g_b = g_all[r0:r1]
                X_b = cb.X[r0:r1]
                dz = np.zeros((r1 - r0, NE), np.float64)
                dz[:, E] = pl_all[r0:r1]
                calls = {"outside": 0}

                def y_of(row, e, _x=X_b, _z=zb, _calls=calls):
                    rank = int((_z[row] > _z[row, e]).sum()) + 1
                    if rank > 12:
                        _calls["outside"] += 1
                    return ex.out(int(e), _x[row:row + 1])[0]

                jr = jt.jump_term(zb, ids_b, yb, dz, g_b, K_PICK, y_of=y_of)
                acc.n_rows += r1 - r0
                acc.smooth_all += jr.smooth_total
                acc.total_all += jr.total
                fl = jr.flip_rows
                acc.n_changed += fl.size
                acc.entered_total += len(jr.entered)
                acc.n_enter += len(jr.entered)
                acc.n_left += len(jr.left)
                acc.entered_outside_window += calls["outside"]
                if fl.size:
                    for vname, (vseed, vpct) in VARIANTS.items():
                        def y_of_v(row, e, _x=X_b, _seed=vseed, _pct=vpct, _i=i, _off=r0):
                            u = np.random.default_rng([_seed, _i, int(row) + _off, int(e)]).uniform(-1, 1)
                            return (1.0 + _pct * u) * ex.out(int(e), _x[row:row + 1])[0]
                        jv = jt.jump_term(zb, ids_b, yb, dz, g_b, K_PICK, y_of=y_of_v)
                        acc.var_total[vname] = acc.var_total.get(vname, 0.0) + jv.total
                else:
                    for vname in VARIANTS:
                        acc.var_total[vname] = acc.var_total.get(vname, 0.0) + jr.total
                smooth_flip = float(jr.smooth_row[fl].sum()) if fl.size else 0.0
                total_flip = float(jr.total_row[fl].sum()) if fl.size else 0.0
                exact_flip = 0.0
                if fl.size:
                    fi = fl + r0
                    Rcat = torch.as_tensor(np.concatenate([cb.R[fi], cp.R[fi]]), dtype=torch.float32)
                    tcat = torch.as_tensor(np.concatenate([tgt_np[fi], tgt_np[fi]]), dtype=torch.long)
                    mcat = torch.as_tensor(np.concatenate([mask_np[fi], mask_np[fi]]), dtype=torch.float32)
                    with torch.no_grad():
                        cache = sa.head_forward(Rcat, head, True, wts)
                        lse, tl = sa.lse_target(cache["mq"], tcat, head, torch.float32)
                        lrow = (mcat * (lse - tl)).numpy().astype(np.float64)
                    exact_flip = float((lrow[fl.size:] - lrow[:fl.size]).sum())
                acc.smooth_flip += smooth_flip
                acc.total_flip += total_flip
                acc.exact_flip += exact_flip
                acc.chunks.append(dict(index=i, rows=r1 - r0, block_start=r0, flips=int(fl.size), entered=len(jr.entered),
                                       left=len(jr.left), smooth=jr.smooth_total, total=jr.total, smooth_flip=smooth_flip,
                                       total_flip=total_flip, exact_flip=exact_flip, entered_outside_window=calls["outside"]))
        print(json.dumps(dict(chunk=i, rows=n, grad_s=round(t_grad, 1), elapsed_s=round(time.perf_counter() - t_start, 1),
                              flips={tag: int(sum(c["flips"] for c in paths[tag]["acc"].chunks if c["index"] == i)) for tag in paths},
                              rss_mb=round(sa._rss_mb(), 1))), flush=True)
    out = {}
    for tag, p in paths.items():
        acc = p["acc"]
        if not acc.chunks:
            continue
        dl = np.concatenate(acc.dl_rec)
        pl = np.concatenate(acc.pl_rec)
        done = sorted({c["index"] for c in acc.chunks})
        pert_loss = {c["index"]: c["loss"] for c in p["loss_chunks"]}
        measured = sum(pert_loss[k] - base_loss[k] for k in done)     # the same chunks on both sides
        measured_full = p["measured_total"] - BASE_TOTAL
        nonflip_meas = measured - acc.exact_flip
        nonflip_smooth = acc.smooth_all - acc.smooth_flip
        nonflip_total = acc.total_all - acc.total_flip
        out[tag] = dict(
            alpha=p["alpha"], rows=acc.n_rows, chunks=len(done), chunk_indices=done, measured_full_run_20chunks=measured_full,
            base_loss_sum_processed=sum(base_loss[k] for k in done), flip_rows=acc.n_changed,
            entered=acc.n_enter, left=acc.n_left, entered_outside_rank_window=acc.entered_outside_window,
            measured=measured, plan_smooth=p["plan_pred"], smooth_all=acc.smooth_all, smooth_plus_jump=acc.total_all,
            jump=acc.total_all - acc.smooth_all, ratio_measured_over_smooth=measured / acc.smooth_all,
            ratio_measured_over_smooth_plus_jump=measured / acc.total_all,
            flip_exact_measured=acc.exact_flip, flip_smooth=acc.smooth_flip, flip_smooth_plus_jump=acc.total_flip,
            flip_ratio_exact_over_smooth_plus_jump=(acc.exact_flip / acc.total_flip) if acc.total_flip else None,
            nonflip_measured=nonflip_meas, nonflip_smooth=nonflip_smooth, nonflip_total=nonflip_total,
            ratio_nonflip_measured_over_smooth=nonflip_meas / nonflip_smooth if nonflip_smooth else None,
            logit_slope_recorded_over_realised=float((dl * pl).sum() / max((pl ** 2).sum(), 1e-300)),
            sensitivity={k: dict(smooth_plus_jump=v, ratio_measured_over_smooth_plus_jump=measured / v) for k, v in acc.var_total.items()},
            per_chunk=acc.chunks)
        print(tag, json.dumps({k: v for k, v in out[tag].items() if k not in ("per_chunk", "sensitivity")}), flush=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("offline")
    o.add_argument("--trace", required=True)
    o.add_argument("--gguf", required=True)
    o.add_argument("--rows", type=int, default=64)
    o.add_argument("--n-embd", type=int, default=2048)
    o.add_argument("--hc", type=int, default=4)
    o.add_argument("--n-expert", type=int, default=256)
    r = sub.add_parser("run")
    r.add_argument("--trace", required=True, help="base GRADL trace (grad1/grad.rtr2)")
    r.add_argument("--gguf", required=True)
    r.add_argument("--grad-dir", default=os.path.join(DELTA_ROOT, "grad2"))
    r.add_argument("--tags", default="")
    r.add_argument("--max-chunks", type=int, default=0)
    r.add_argument("--threads", type=int, default=2)
    r.add_argument("--out", required=True)
    r.add_argument("--cache-dir", default="")
    args = ap.parse_args(argv)
    if args.cmd == "offline":
        return cmd_offline(args)
    return cmd_run(args)


if __name__ == "__main__":
    main()
