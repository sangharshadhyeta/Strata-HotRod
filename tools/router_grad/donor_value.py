#!/usr/bin/env python3
"""Donor value test (DESIGN-router.md section 13): does the donor's mapped expert output lower the HOST's loss at layer 39?

Pair: host layer 39 (Qwen4-35B Unsloth) <- donor layer 47 (QFN). Subcommands, run one at a time under a 2 GB cap, CPU only:

  fit-fwd   forward input map host x (2048) -> donor x (2560), ridge fitted on the REPLAY pairs (q4_replay / qfn_replay, the
            report's request split; grad1 prompts are not in them, checked in 13.1).  Writes OUT/fwd/ and OUT/report_b47.json.
  ret-map   return map (donor top-4 expert output on the donor's own input -> host routed output), via expert_probe.return_map
            on the same replay pair, streamed with --stride 4 (scratch memory).  Writes OUT/ret_map/.
  rows      grad1 rows (12,660 prompt rows of host layer 39, 20 requests): donor input q = fwd(x_host), donor top-4 experts,
            y_hat = bwd(y_q).  Per row: bo (recorded routed + shared output), g_bo (cache), y_hat, and the scalars of the value
            test.  Writes OUT/grad1_rows.npz.
  value     analysis of grad1_rows.npz (nulls, gates, bootstrap over prompts); writes OUT/value.json.
  exact     exact loss through the torch head for held-out rows, against the first-order prediction; writes OUT/exact.json.

Formulas (per row): the routed-plus-shared output bo = sum_k w_k y_k + sh sigmoid(sg) (stage_a.combine).  With the donor mixed
in at weight w:  bo' = (1 - w) bo + w y_hat, so the first-order change of the loss is dL ~ w g_bo . (y_hat - bo), g_bo = dL/dbo.
Replacement variant: the host's rank-8 output y_8 (weight w_8) is replaced by y_hat:  bo' = bo + w_8 (y_hat - y_8), dL ~ w_8 g.(y_hat - y_8).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "predictor"))
QDH = "/home/Projects/hotrod/Strata-qdh-stage/tools/qdh"      # read-only: align, expert_probe (the 15 Dec return map code)
sys.path.insert(0, QDH)
sys.path.insert(0, os.path.join(QDH, ".."))

HOST_LAYER, DONOR_LAYER = 39, 47
H_HOST, H_DONOR, N_TOP = 2048, 2560, 4
OUT = "/mnt/nvme/strata-data/qdh/donor_value"
REPLAY_HOST = "/mnt/nvme/strata-data/qdh/gate/record/q4_replay.rtr2"
REPLAY_DONOR = "/mnt/nvme/strata-data/qdh/gate/record/qfn_replay.rtr2"
REPORT = "/mnt/nvme/strata-data/qdh/gate/record/fit/report.json"
HOST_GGUF = "/home/Projects/models/qwen4-35b-a3b-unsloth-v31/UD-Q4_K_XL/*.gguf"
DONOR_GGUF = "/mnt/nvme/models/qwen38-flash-next-unsloth-v31/UD-Q4_K_XL/*.gguf"
GRAD1 = "/mnt/nvme/strata-data/qdh/router/grad1/grad.rtr2"
QFN_GRAD1 = "/mnt/nvme/strata-data/qdh/router/grad1/qfn_grad1.rtr2"
GBO_DIR = "/mnt/nvme/strata-data/qdh/router/jump/gbo"
HEAD_GGUF = "/home/Projects/models/qwen4-35b-a3b-unsloth-v31/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def bo_of(w, y, sh, sg):
    """routed plus shared output of a row: sum_k w_k y_k + sh sigmoid(sg)   (stage_a.combine)."""
    return (w[..., None] * y).sum(1) + sh * sigmoid(sg)[:, None]


# ------------------------------------------------------------------------------------------------ fit-fwd
def cmd_fit_fwd(args):
    import align
    import expert_probe as ep
    with open(REPORT) as f:
        rep = json.load(f)
    recA = align.read_rtr2(REPLAY_HOST, H_HOST)
    recB = align.read_rtr2(REPLAY_DONOR, H_DONOR)
    m, idxA, idxB, common = align.pair_recordings(recA, recB)
    keyA = common // align.KEY
    codes = ep.codes_from_report(rep, keyA)
    la, lb = idxA[HOST_LAYER], idxB[DONOR_LAYER]
    read_x = lambda s, e: align.bf16_to_f32(align.gather(recA, HOST_LAYER, la[s:e], "x"))
    read_y = lambda s, e: align.bf16_to_f32(align.gather(recB, DONOR_LAYER, lb[s:e], "x"))
    fit = align.stream_fit(read_x, read_y, codes, H_HOST, H_DONOR, chunk=args.chunk)
    fd = os.path.join(OUT, "fwd")
    os.makedirs(fd, exist_ok=True)
    np.save(os.path.join(fd, "fwd_W.npy"), fit["fwd_W"])
    np.save(os.path.join(fd, "fwd_in_mean.npy"), fit["mx"])
    np.save(os.path.join(fd, "fwd_out_mean.npy"), fit["my"])
    summ = {k: fit["fwd"][k] for k in ("rank", "lambda", "val_r2", "test_r2", "test_cos", "test_rel_err", "null_test_r2")}
    summ["rows"] = {s: int((codes == c).sum()) for s, c in (("train", align.TR), ("val", align.VA), ("test", align.TE))}
    with open(os.path.join(OUT, "fwd_fit.json"), "w") as f:
        json.dump(summ, f, indent=1)
    pair = {"a_layer": HOST_LAYER, "b_layer": DONOR_LAYER, "files": {
        "fwd_W": os.path.join(fd, "fwd_W.npy"), "fwd_in_mean": os.path.join(fd, "fwd_in_mean.npy"),
        "fwd_out_mean": os.path.join(fd, "fwd_out_mean.npy")}, "fwd": fit["fwd"]}
    rep2 = dict(rep, pairs=[pair])
    with open(os.path.join(OUT, "report_b47.json"), "w") as f:
        json.dump(rep2, f, indent=1)
    print("fwd map host L39 -> donor L47: test R2 %.3f cos %.3f relerr %.3f (rank %s lambda %s)" % (
        summ["test_r2"], summ["test_cos"], summ["test_rel_err"], summ["rank"], summ["lambda"]), flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ ret-map
def cmd_ret_map(args):
    import expert_probe as ep
    import align
    pair = json.load(open(os.path.join(OUT, "report_b47.json")))["pairs"][0]
    ep.return_map(os.path.join(OUT, "report_b47.json"), REPLAY_HOST, HOST_GGUF, REPLAY_DONOR, DONOR_GGUF, [pair], N_TOP, 0,
                  os.path.join(OUT, "ret_map"), stride=args.stride, chunk=args.chunk)
    return 0


def load_maps():
    rd = os.path.join(OUT, "ret_map", "ret", "a%02d_b%02d_n%d" % (HOST_LAYER, DONOR_LAYER, N_TOP))
    fd = os.path.join(OUT, "fwd")
    return dict(fwdW=np.load(os.path.join(fd, "fwd_W.npy")).astype(np.float64),
                fwdIn=np.load(os.path.join(fd, "fwd_in_mean.npy")).astype(np.float64),
                fwdOut=np.load(os.path.join(fd, "fwd_out_mean.npy")).astype(np.float64),
                bwdW=np.load(os.path.join(rd, "bwd_W.npy")).astype(np.float64),
                bwdIn=np.load(os.path.join(rd, "bwd_in_mean.npy")).astype(np.float64),
                bwdOut=np.load(os.path.join(rd, "bwd_out_mean.npy")).astype(np.float64))


def donor_experts():
    """the donor's dequantiser, router and gating, as expert_probe.return_map builds them"""
    import align
    import layer_table as lt
    import expert_probe as ep
    tens = lt.tensor_table(DONOR_GGUF)
    deq = lt.make_deq(tens)
    info = align.model_info(DONOR_GGUF)
    gate = ep.gate_of(info)
    W = ep.router_of(deq, DONOR_LAYER, H_DONOR)
    names = [k for k in tens if k.startswith("blk.%d.exp_probs_b" % DONOR_LAYER)]
    bias = np.asarray(deq(names[0]), np.float32).reshape(-1) if names else None
    return deq, gate, W, bias


def donor_mapped_output(X_host, maps, deq, gate, W, bias):
    """y_hat (host space) for host MoE inputs X_host [m, 2048] (float32)."""
    import expert_probe as ep
    q = ((X_host.astype(np.float64) - maps["fwdIn"]) @ maps["fwdW"] + maps["fwdOut"]).astype(np.float32)
    yq = ep.routed_out(deq, DONOR_LAYER, q, None, W, gate, n=N_TOP, bias=bias)
    return ((yq.astype(np.float64) - maps["bwdIn"]) @ maps["bwdW"] + maps["bwdOut"])


# ------------------------------------------------------------------------------------------------ rows
def donor_x_by_request(path):
    """{request: (pos int32 [n], x float32 [n, H_DONOR])} of the donor's layer-47 prefill records (the expert input: the prefill
    record's x, m.mixed_bf in the engine; the MIXPART record is only the mixing half and is not used)."""
    import trace_reader as tr
    import align
    out = {}
    for r in tr.iter_records(path, want_x=True, hidden=H_DONOR):
        if r["kind"] == "prefill" and r["layer"] == DONOR_LAYER:
            out[r["request"]] = (r["pos"].copy(), align.bf16_to_f32(r["x"]))
    return out


def cmd_rows(args):
    # the qdh modules first: stage_a puts this worktree's tools/qdh on sys.path, whose align.py is an older copy
    import align  # noqa: F401
    import expert_probe  # noqa: F401
    import layer_table  # noqa: F401
    import stage_a as sa
    maps = load_maps()
    deq, gate, W, bias = donor_experts()
    dx = donor_x_by_request(QFN_GRAD1)
    print("donor layer-47 prefill records: %d requests" % len(dx), flush=True)
    chunks_gbo = sorted(f for f in os.listdir(GBO_DIR) if f.startswith("gbo_") and f.endswith(".npy"))
    rows = {k: [] for k in ("yhat", "bo", "g", "y8", "w8", "margin", "entropy", "group", "request", "pos", "tok", "chunk")}
    n_seen = 0
    for ci, ch in enumerate(sa.iter_chunks(GRAD1, n_embd=H_HOST, hc=4, n_expert=256)):
        assert ch.layer == HOST_LAYER, ch.layer
        g = np.load(os.path.join(GBO_DIR, chunks_gbo[ci])).astype(np.float64)
        assert g.shape == (ch.n, H_HOST), (g.shape, ch.n)
        dpos, dX = dx[ch.request]
        assert np.array_equal(dpos, ch.pos), "donor rows do not match host rows (request %d)" % ch.request
        bo = bo_of(ch.w.astype(np.float64), ch.y.astype(np.float64), ch.sh.astype(np.float64), ch.sg.astype(np.float64))
        yh = np.zeros((ch.n, H_HOST))
        for s in range(0, ch.n, args.block):
            e = min(ch.n, s + args.block)
            yh[s:e] = donor_mapped_output(ch.X[s:e].astype(np.float32), maps, deq, gate, W, bias)
        order = np.argsort(-ch.w, axis=1, kind="stable")       # rank order by the recorded weights (the picks are rank-ordered)
        ids_rank = np.take_along_axis(ch.ids, order, 1)
        y8 = np.take_along_axis(ch.y.astype(np.float64), order[:, 7][:, None, None].repeat(H_HOST, 2), 1)[:, 0, :]
        w8 = np.take_along_axis(ch.w.astype(np.float64), order[:, 7][:, None], 1)[:, 0]
        lg = np.sort(ch.logits.astype(np.float64), axis=1)[:, ::-1]
        margin = lg[:, 7] - lg[:, 8]
        pz = np.exp(lg - lg[:, :1]); pz /= pz.sum(1, keepdims=True)
        entropy = -(pz * np.log(pz + 1e-300)).sum(1)
        rows["yhat"].append(yh.astype(np.float32)); rows["bo"].append(bo.astype(np.float32))
        rows["g"].append(g.astype(np.float32)); rows["y8"].append(y8.astype(np.float32))
        rows["w8"].append(w8); rows["margin"].append(margin); rows["entropy"].append(entropy)
        rows["group"].append(np.full(ch.n, (ch.request - 1) // 4)); rows["request"].append(np.full(ch.n, ch.request))
        rows["pos"].append(ch.pos); rows["tok"].append(ch.tok); rows["chunk"].append(np.full(ch.n, ci))
        n_seen += ch.n
        print("chunk %02d request %d rows %d (%d so far)" % (ci, ch.request, ch.n, n_seen), flush=True)
    out = {k: np.concatenate(v) for k, v in rows.items()}
    np.savez(os.path.join(OUT, "grad1_rows.npz"), **out)
    print("wrote %s: %d rows" % (os.path.join(OUT, "grad1_rows.npz"), n_seen), flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ value
WEIGHTS = (0.05, 0.1, 0.2)


def lopo_gate(score_rows, open_if, cands, groups, delta, sign_key):
    """Leave-one-prompt-out threshold gate.  score_rows: the gate's variable per row; open_if: +1 (open when variable >= t) or
    -1 (open when variable <= t); delta: the predicted contribution per row (nats).  For each prompt group, the threshold is the
    one that minimises the summed contribution of the open rows over the OTHER groups; the held-out group is then gated with it.
    Returns (gated per-row contributions, thresholds per group)."""
    out = np.zeros_like(delta)
    thr = {}
    for gp in np.unique(groups):
        tr = groups != gp
        best = (np.inf, None)
        for t in cands:
            op = (open_if * (score_rows[tr] - t)) >= 0
            v = float(delta[tr][op].sum())
            if v < best[0]:
                best = (v, t)
        t = best[1] if best[1] is not None else 0.0
        thr[int(gp)] = float(t)
        te = groups == gp
        out[te] = np.where(open_if * (score_rows[te] - t) >= 0, delta[te], 0.0)
    return out, thr


def cmd_value(args):
    d = dict(np.load(os.path.join(OUT, "grad1_rows.npz")))
    maps_b = np.load(os.path.join(OUT, "ret_map", "ret", "a39_b47_n4", "bwd_out_mean.npy")).astype(np.float64)
    yh, bo, g, y8 = (d[k].astype(np.float64) for k in ("yhat", "bo", "g", "y8"))
    w8, grp = d["w8"].astype(np.float64), d["group"]
    N = len(grp)
    a = (g * (yh - bo)).sum(1)                                   # per unit weight: dL ~ w a
    r = w8 * (g * (yh - y8)).sum(1)                              # replacement of rank 8
    perm = np.random.default_rng(args.seed).permutation(N)
    a_sh = (g * (yh[perm] - bo)).sum(1)
    r_sh = w8 * (g * (yh[perm] - y8)).sum(1)
    a_mean = (g * (maps_b[None, :] - bo)).sum(1)
    r_mean = w8 * (g * (maps_b[None, :] - y8)).sum(1)
    a_zero = -(g * bo).sum(1)
    r_zero = -w8 * (g * y8).sum(1)
    groups = np.unique(grp)
    margin, entropy = d["margin"].astype(np.float64), d["entropy"].astype(np.float64)
    res = {"rows": int(N), "groups": [int(x) for x in groups], "rows_per_group": {int(k): int((grp == k).sum()) for k in groups},
           "weights": list(WEIGHTS), "variants": {}, "gates": {}}

    def summary(contrib):
        per = np.array([contrib[grp == k].sum() for k in groups])
        return {"total": float(contrib.sum()), "by_group": [float(x) for x in per]}

    def boot(per_group, B=args.boot, seed=1):
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(per_group), size=(B, len(per_group)))
        tot = per_group[idx].sum(1)
        return [float(np.percentile(tot, 2.5)), float(np.percentile(tot, 97.5))]

    def add(name, contrib):
        sm = summary(contrib)
        sm["ci95_over_groups"] = boot(np.array(sm["by_group"]))
        res["variants"][name] = sm

    for w in WEIGHTS:
        add("mix_w%g_donor" % w, w * a)
        add("mix_w%g_shuffled" % w, w * a_sh)
        add("mix_w%g_mean" % w, w * a_mean)
        add("mix_w%g_zero" % w, w * a_zero)
        add("mix_w%g_oracle" % w, np.minimum(0.0, w * a))
        for gname, score, sgn, cands in (
                ("margin", margin, -1, np.quantile(margin, np.linspace(0.02, 0.98, 49))),
                ("entropy", entropy, +1, np.quantile(entropy, np.linspace(0.02, 0.98, 49)))):
            gated, thr = lopo_gate(score, sgn, cands, grp, w * a, gname)
            add("mix_w%g_gate_%s_lopo" % (w, gname), gated)
            res["gates"]["mix_w%g_%s" % (w, gname)] = {"thresholds_by_held_out_group": thr}
    add("rep_donor", r)
    add("rep_shuffled", r_sh)
    add("rep_mean", r_mean)
    add("rep_zero", r_zero)
    add("rep_oracle", np.minimum(0.0, r))
    # the first-order risk: mean and sign of the per-row predictions
    res["first_order_sign_share_negative"] = {"mix_donor_w0.1": float((a < 0).mean()), "rep_donor": float((r < 0).mean())}
    with open(os.path.join(OUT, "value.json"), "w") as f:
        json.dump(res, f, indent=1)
    for k, v in res["variants"].items():
        print("%-28s total %+9.2f  CI95 [%+9.2f, %+9.2f]" % (k, v["total"], v["ci95_over_groups"][0], v["ci95_over_groups"][1]), flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ exact
def cmd_exact(args):
    import stage_a as sa
    import torch
    head = sa.GgufHead(HEAD_GGUF, hc_bf16=True)
    wts = head.tensors(torch.float32)
    d = dict(np.load(os.path.join(OUT, "grad1_rows.npz")))
    maps_b = np.load(os.path.join(OUT, "ret_map", "ret", "a39_b47_n4", "bwd_out_mean.npy")).astype(np.float64)
    grp, chunk_of = d["group"], d["chunk"]
    # the sample: evenly spaced rows inside each prompt group, last rows of a chunk (no target) left out
    tgt_all_ok = np.ones(len(grp), bool)
    chunk_last = np.r_[np.flatnonzero(np.diff(chunk_of) != 0), len(grp) - 1]
    tgt_all_ok[chunk_last] = False
    chosen = []
    per_group = args.n // len(np.unique(grp))
    for gp in np.unique(grp):
        idx = np.flatnonzero((grp == gp) & tgt_all_ok)
        chosen.append(idx[np.linspace(0, len(idx) - 1, per_group).astype(int)])
    chosen = np.concatenate(chosen)
    print("exact sample: %d rows (%d per prompt group)" % (len(chosen), per_group), flush=True)
    starts = {int(c): int(np.flatnonzero(chunk_of == c)[0]) for c in np.unique(chunk_of)}
    weights = list(WEIGHTS) + ["rep"]
    rec = {"variants": weights, "rows": []}
    for ci, ch in enumerate(sa.iter_chunks(GRAD1, n_embd=H_HOST, hc=4, n_expert=256)):
        sel_g = chosen[chunk_of[chosen] == ci]
        if len(sel_g) == 0:
            continue
        sel = sel_g - starts[ci]
        tgt_np, _ = sa.targets(ch)
        inj = ch.inj[sel].astype(np.float64)
        HC = ch.R.shape[1]
        scale = 2.0 * sigmoid(inj / HC)                          # gr_write: R_out = R_before + bo * scale (stage_a.ref_loss_rows)
        R0 = ch.R[sel].astype(np.float64)
        bo0 = d["bo"][sel_g].astype(np.float64)
        yh = d["yhat"][sel_g].astype(np.float64)
        y8 = d["y8"][sel_g].astype(np.float64)
        w8 = d["w8"][sel_g].astype(np.float64)
        Rs, tg = [], []
        for w in WEIGHTS:
            Rs.append(R0 + (w * (yh - bo0))[:, None, :] * scale[:, :, None])
        Rs.append(R0 + (w8[:, None] * (yh - y8))[:, None, :] * scale[:, :, None])
        Rall = np.concatenate(Rs)
        tgts = np.tile(tgt_np[sel], len(Rs))
        lossall = []
        for s in range(0, len(Rall), 512):
            Rb = torch.as_tensor(Rall[s:s + 512], dtype=torch.float32)
            cache = sa.head_forward(Rb, head, True, wts)
            lse, tl = sa.lse_target(cache["mq"], torch.as_tensor(tgts[s:s + 512], dtype=torch.long), head, torch.float32)
            lossall.append((lse - tl).double().numpy())
        lossall = np.concatenate(lossall).reshape(len(Rs), len(sel))
        # base: the engine's R as recorded (no change)
        cache = sa.head_forward(torch.as_tensor(R0, dtype=torch.float32), head, True, wts)
        lse, tl = sa.lse_target(cache["mq"], torch.as_tensor(tgt_np[sel], dtype=torch.long), head, torch.float32)
        base = (lse - tl).double().numpy()
        for j, row in enumerate(sel_g):
            rec["rows"].append({"row": int(row), "group": int(grp[row]), "base_loss": float(base[j]),
                                **{("w%g" % w if w != "rep" else "rep"): float(lossall[k, j] - base[j])
                                   for k, w in enumerate(weights)}})
        print("chunk %02d: %d sampled rows" % (ci, len(sel)), flush=True)
    # first-order predictions for the same rows
    yh_all, bo_all, g_all, y8_all, w8_all = d["yhat"], d["bo"], d["g"], d["y8"], d["w8"]
    out_rows = []
    for e in rec["rows"]:
        i = e["row"]
        a = float((g_all[i].astype(np.float64) * (yh_all[i].astype(np.float64) - bo_all[i])).sum())
        r = float(w8_all[i] * (g_all[i].astype(np.float64) * (yh_all[i].astype(np.float64) - y8_all[i])).sum())
        pred = {("w%g" % w): w * a for w in WEIGHTS}
        pred["rep"] = r
        e["pred"] = pred
        out_rows.append(e)
    summ = {}
    for w in weights:
        ex = np.array([e[w if w == "rep" else "w%g" % w] for e in out_rows])
        pr = np.array([e["pred"][w if w == "rep" else "w%g" % w] for e in out_rows])
        ok = np.abs(pr) > 1e-12
        summ[str(w)] = {"n": int(len(ex)), "sum_exact": float(ex.sum()), "sum_pred": float(pr.sum()),
                        "ratio_sums": float(ex.sum() / pr.sum()) if pr.sum() != 0 else None,
                        "median_ratio_rows": float(np.median(ex[ok] / pr[ok])) if ok.any() else None,
                        "corr": float(np.corrcoef(ex, pr)[0, 1]) if len(ex) > 2 else None}
    with open(os.path.join(OUT, "exact.json"), "w") as f:
        json.dump({"summary": summ, "rows": out_rows}, f, indent=1)
    for k, v in summ.items():
        print("%-6s exact %+9.3f pred %+9.3f ratio(sums) %s median row ratio %s corr %s" % (
            k, v["sum_exact"], v["sum_pred"], v["ratio_sums"], v["median_ratio_rows"], v["corr"]), flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fit-fwd")
    p.add_argument("--chunk", type=int, default=4096)
    p.set_defaults(fn=cmd_fit_fwd)
    p = sub.add_parser("ret-map")
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--chunk", type=int, default=2048)
    p.set_defaults(fn=cmd_ret_map)
    p = sub.add_parser("rows")
    p.add_argument("--block", type=int, default=128)
    p.set_defaults(fn=cmd_rows)
    p = sub.add_parser("value")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--boot", type=int, default=2000)
    p.set_defaults(fn=cmd_value)
    p = sub.add_parser("exact")
    p.add_argument("--n", type=int, default=200)
    p.set_defaults(fn=cmd_exact)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
