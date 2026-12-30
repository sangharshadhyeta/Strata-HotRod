#!/usr/bin/env python3
"""QDH phase 2, step M2: does a donor expert say something useful in host space?  (offline, CPU, read-only)

For the best pairs of tools/qdh/align.py (report.json), on the paired tokens of the two recordings:
  host   h   = the host's routed MoE output of each token: its recorded top-k picks, the host's own experts and router
               (dequantised from the host GGUF).  The arithmetic is tools/layer_table.py moe_routed (one implementation).
  mapped     q = fwd map(x_host);  the donor's router picks top-n on q;  y = the donor's routed experts on q
               (weights renormalised over the n picks);  b = bwd map(y)  (align's bwd map, the method's formula) -> vs h
  real       the same with the donor's REAL input for that token (its own recording) instead of q
  refit      a ridge fitted on the TRAIN requests from y to h (align.fit_rr), scored on the test requests: what the expert
             output carries in host space when a map is fitted to it (align's bwd map was fitted to the donor MoE INPUT)
  baselines  bwd map of zero (= its output mean); the host output with its weakest recorded pick dropped (weights not
             renormalised, as layer_table drops picks)
  checks     the recorded picks equal the top-k of the router on the recorded input (host and donor)
Numbers are on the held-out (test) requests: mean cosine and relative error ||b - h|| / ||h|| (both per token pooled).

Roles and sizes: the host and the donor are given as files (a GGUF glob and an RTR2 recording each).  Widths and expert counts
come from the router tensors; nothing is keyed to a model name.  The donor experts come from its GGUF (the same reader as the
host), not from a pack: the pack reader of earlier versions (native_experts.txt) is no longer used.

Usage
  expert_probe.py --report DIR/report.json --a-rtr2 REC_HOST --a-gguf 'DIR/*.gguf' --b-rtr2 REC_DONOR --b-gguf 'DIR/*.gguf'
                  [--pairs 3] [--ntop 1 4] [--out DIR]
  expert_probe.py --selftest [--out DIR]     synthetic experts: the mix path equals the per-pick path and a per-token loop,
                                             drop-a-pick keeps the other weights, the top-n picks, a planted map fit

Run: OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 systemd-run --scope -q -p MemoryMax=2G -p MemorySwapMax=0 nice -n 15 \
     /usr/bin/python3 tools/qdh/expert_probe.py ...   (torch and gguf are needed; numpy is torch's)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))   # tools/: layer_table
import align  # noqa: E402  (read_rtr2, pair_recordings, x_of, ids_of, fit_rr, metrics helpers)
import layer_table as lt  # noqa: E402  (tensor_table, make_deq, moe_routed: the routed MoE arithmetic, shared with measure())


def router_of(deq, layer: int, hidden: int) -> np.ndarray:
    W = deq("blk.%d.ffn_gate_inp.weight" % layer).reshape(-1, hidden)
    return np.ascontiguousarray(W, dtype=np.float32)


def top_picks(W: np.ndarray, x: np.ndarray, n: int, bias: np.ndarray = None) -> np.ndarray:
    """[N, n] the n experts with the largest router logits on rows x (softmax order = logit order).  bias: the model's expert
    selection bias (exp_probs_b) when it has one: the selection adds it, the weights do not (routed_out)."""
    lg = x @ W.T
    if bias is not None:
        lg = lg + bias[None, :]
    return np.argsort(-lg, axis=1, kind="stable")[:, :n].astype(np.int64)


def pick_match(recorded: np.ndarray, W: np.ndarray, x: np.ndarray, bias: np.ndarray = None) -> float:
    """Share of rows where the recorded picks (all k) are exactly the router's top-k on x (id equality)."""
    top = top_picks(W, x, recorded.shape[1], bias)
    return float(np.mean(np.all(np.sort(top, 1) == np.sort(recorded, 1), axis=1)))


def pooled(Y: np.ndarray, P: np.ndarray) -> dict:
    return {"cos": align.cosine(Y, P), "rel_err": align.rel_err(Y, P)}


class MetricAcc:
    """Pooled relative error and mean row cosine of predictions against targets, accumulated over blocks (the R2 of a probe is not
    needed here: the probe reports cosine and relative error, as before)."""

    def __init__(self):
        self.cos, self.cnt, self.err, self.norm = 0.0, 0, 0.0, 0.0

    def add(self, H: np.ndarray, P: np.ndarray) -> None:
        H, P = H.astype(np.float64), P.astype(np.float64)
        num = (H * P).sum(1)
        den = np.linalg.norm(H, axis=1) * np.linalg.norm(P, axis=1) + 1e-12
        self.cos += float((num / den).sum())
        self.cnt += len(H)
        self.err += float(((H - P) ** 2).sum())
        self.norm += float((H ** 2).sum())

    def value(self) -> dict:
        return {"cos": self.cos / max(self.cnt, 1), "rel_err": float(np.sqrt(self.err / max(self.norm, 1e-300)))}


SPAN_BLOCK = 256    # tokens per span block (the per-token expert outputs of one block are held at once)


def resid_share(v: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Per token: the share of ||v||^2 outside the span of the rows of S [t, m, H] (least squares, float64)."""
    G = S @ np.transpose(S, (0, 2, 1))
    G += 1e-9 * np.trace(G, axis1=1, axis2=2)[:, None, None] * np.eye(S.shape[1])[None]
    c = np.linalg.solve(G, (S @ v[:, :, None]))
    r = v - (np.transpose(S, (0, 2, 1)) @ c)[..., 0]
    return np.clip((r * r).sum(1) / np.maximum((v * v).sum(1), 1e-30), 0.0, 1.0)


def _spread(x: np.ndarray) -> dict:
    return {"mean": float(x.mean()), "std": float(x.std()), "p10": float(np.percentile(x, 10)),
            "p50": float(np.percentile(x, 50)), "p90": float(np.percentile(x, 90))}


def span_block(deqA, a: int, WrA, xc: np.ndarray, backs: dict, acc: dict, rng, spans: tuple, biasA=None) -> None:
    """One block of tokens of the span measurement: the host's own expert outputs (top picks by router logit, unweighted), and the
    share of each target's squared norm outside the span of the first s of them.  Targets: each mapped-back donor output (`backs`),
    a random direction of the same norm as the first target, and for each span s the host's (s+1)-th expert against its top-s.  The
    spans are clamped to the host's expert count: a span that does not fit is skipped and not reported."""
    smax = max(spans)
    ids = top_picks(WrA, xc, smax + 1, biasA)
    Y = lt.moe_routed(deqA, a, xc, ids, WrA, mix=False)[0].numpy().astype(np.float64)
    for k, bk in backs.items():
        v = bk.astype(np.float64)
        for s in spans:
            acc.setdefault("%s | span%d" % (k, s), []).append(resid_share(v, Y[:, :s]))
    v = next(iter(backs.values())).astype(np.float64)
    g = rng.standard_normal(v.shape)
    g *= np.linalg.norm(v, axis=1, keepdims=True) / np.linalg.norm(g, axis=1, keepdims=True)
    for s in spans:
        acc.setdefault("random_same_norm | span%d" % s, []).append(resid_share(g, Y[:, :s]))
        acc.setdefault("host_next_vs_top%d" % s, []).append(resid_share(Y[:, s], Y[:, :s]))


def span_finish(acc: dict, n_tokens: int) -> dict:
    out = {k: _spread(np.concatenate(v)) for k, v in acc.items()}
    out["tokens"] = int(n_tokens)
    return out


def probe_pair(pair: dict, recA: dict, recB: dict, idxA: dict, idxB: dict, codes: np.ndarray, deqA, deqB, WrA_fn, WrB_fn,
               ntop: list, ha: int, hb: int, span: bool = False, gA: dict = None, gB: dict = None, biasA=None, biasB=None,
               chunk: int = align.CHUNK, scratch: str = None, spans: tuple = (8, 32)) -> dict:
    """The M2 probe of one pair, streamed in blocks of `chunk` tokens (memory: a block of the widths, and the per-token outputs on
    disk in a scratch directory).  Per block: the host routed output (recorded picks) and the host output with its weakest pick
    dropped; the donor's top-n output on the donor's real input and on the mapped input q = fwd(x_host).  Then, per (input, n):
    the donor output mapped back by the pair's bwd map (cos, relative error on the held-out requests) and a ridge fitted from the
    donor output to the host output (align.stream_fit: the 'refit').  With span=True, the span measurement runs on the same blocks."""
    a, b = pair["a_layer"], pair["b_layer"]
    res = {"a_layer": a, "b_layer": b, "coarse_r2": pair["coarse_r2"], "fwd_test_r2": pair["fwd"]["test_r2"],
           "bwd_test_r2": pair["bwd"]["test_r2"], "rows": {"train": int((codes == align.TR).sum()),
                                                           "val": int((codes == align.VA).sum()), "test": int((codes == align.TE).sum())}}
    if (codes == align.TE).sum() == 0 or (codes == align.TR).sum() < 16:
        res["error"] = "too few rows (train %d test %d)" % ((codes == align.TR).sum(), (codes == align.TE).sum())
        return res
    N = len(codes)
    WrA, WrB = WrA_fn(a), WrB_fn(b)
    fwd_W = np.load(pair["files"]["fwd_W"]).astype(np.float64)
    fwd_in, fwd_out = np.load(pair["files"]["fwd_in_mean"]).astype(np.float64), np.load(pair["files"]["fwd_out_mean"]).astype(np.float64)
    bwd_W = np.load(pair["files"]["bwd_W"]).astype(np.float64)
    bwd_in, bwd_out = np.load(pair["files"]["bwd_in_mean"]).astype(np.float64), np.load(pair["files"]["bwd_out_mean"]).astype(np.float64)
    scratch = scratch or os.path.join("/tmp", "probe-%d-%d-%d" % (os.getpid(), a, b))
    os.makedirs(scratch, exist_ok=True)
    Hm = np.lib.format.open_memmap(os.path.join(scratch, "h.npy"), mode="w+", dtype=np.float32, shape=(N, ha))
    Dm = np.lib.format.open_memmap(os.path.join(scratch, "hdrop.npy"), mode="w+", dtype=np.float32, shape=(N, ha))
    Ym = {}
    for name in ("mapped", "real"):
        for n in ntop:
            Ym[(name, n)] = np.lib.format.open_memmap(os.path.join(scratch, "y_%s_%d.npy" % (name, n)), mode="w+",
                                                      dtype=np.float32, shape=(N, hb))
    checks = {"host": 0, "donor": 0}
    distinct = {(name, n): set() for name in ("mapped", "real") for n in ntop}
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        XA = align.bf16_to_f32(align.gather(recA, a, idxA[a][s:e], "x"))
        IDA = align.gather(recA, a, idxA[a][s:e], "ids").astype(np.int64)
        XB = align.bf16_to_f32(align.gather(recB, b, idxB[b][s:e], "x"))
        IDB = align.gather(recB, b, idxB[b][s:e], "ids").astype(np.int64)
        checks["host"] += int(round(pick_match(IDA, WrA, XA, biasA) * (e - s)))
        checks["donor"] += int(round(pick_match(IDB, WrB, XB, biasB) * (e - s)))
        H, wA = lt.moe_routed(deqA, a, XA, IDA, WrA, mix=True, gate=gA)
        H = H.numpy()
        keep = np.ones(IDA.shape, bool)
        keep[np.arange(len(IDA)), np.argmin(wA, axis=1)] = False
        Hm[s:e] = H
        Dm[s:e] = lt.moe_routed(deqA, a, XA, IDA, WrA, mix=True, gate=gA, keep=keep)[0].numpy()
        Q = ((XA.astype(np.float64) - fwd_in) @ fwd_W + fwd_out).astype(np.float32)
        for name, inp in (("mapped", Q), ("real", XB)):
            for n in ntop:
                ids = top_picks(WrB, inp, n, biasB)
                distinct[(name, n)].update(np.unique(ids).tolist())
                Ym[(name, n)][s:e] = routed_out(deqB, b, inp, ids, WrB, gB)
    Hm.flush()
    Dm.flush()
    for k in Ym:
        Ym[k].flush()
    te = np.flatnonzero(codes == align.TE)
    res["checks"] = {"host_picks_are_router_topk": checks["host"] / N, "donor_picks_are_router_topk": checks["donor"] / N}

    def back_rows(Y, rows):
        """the bwd map of the donor outputs of `rows` (row by row; float32, as the stored back-mapped rows were)"""
        return ((np.asarray(Y[rows]).astype(np.float64) - bwd_in) @ bwd_W + bwd_out).astype(np.float32)

    # the held-out metrics in blocks of `chunk` test rows: the test set is never held whole (anonymous memory is one block)
    acc_drop, acc_zero = MetricAcc(), MetricAcc()
    accs = {k: MetricAcc() for k in Ym}
    for i in range(0, len(te), chunk):
        rows = te[i:i + chunk]
        Hc = np.asarray(Hm[rows]).astype(np.float64)
        acc_drop.add(Hc, np.asarray(Dm[rows]))
        acc_zero.add(Hc, np.broadcast_to(bwd_out, Hc.shape))
        for k in Ym:
            accs[k].add(Hc, back_rows(Ym[k], rows))
    res["host_drop_weakest_pick"] = acc_drop.value()
    res["bwd_zero_map"] = acc_zero.value()
    for name in ("mapped", "real"):
        for n in ntop:
            res.setdefault("n%d" % n, {})[name] = {"bwd_map": accs[(name, n)].value(),
                                                  "distinct_experts": len(distinct[(name, n)])}
    if span:
        sp_spans = tuple(sorted(s_ for s_ in spans if s_ + 1 <= WrA.shape[0]))
        span_acc, span_rng = {}, np.random.default_rng(a * 1000 + b)
        for i in range(0, len(te), SPAN_BLOCK):
            rows = te[i:i + SPAN_BLOCK]
            xc = align.bf16_to_f32(align.gather(recA, a, idxA[a][rows], "x"))
            backs = {"donor_top%d_mapped" % n: back_rows(Ym[("mapped", n)], rows) for n in ntop}
            span_block(deqA, a, WrA, xc, backs, span_acc, span_rng, sp_spans, biasA)
        res["span"] = span_finish(span_acc, len(te))
        print("  L%02d<-L%02d span share outside host experts (mean over tokens): %s" % (
            a, b, ", ".join("%s %.3f" % (k, v["mean"]) for k, v in list(res["span"].items())[:4])), flush=True)
    # the refit: the donor output (each input, each n) fitted to the host output, held out by request
    for name in ("mapped", "real"):
        for n in ntop:
            fit = align.stream_fit(lambda s, e, Y=Ym[(name, n)]: np.asarray(Y[s:e]), lambda s, e: np.asarray(Hm[s:e]), codes, hb, ha,
                                   chunk=chunk, metrics=True)["fwd"]
            res["n%d" % n][name]["refit"] = {k: fit[k] for k in ("rank", "lambda", "test_r2", "test_cos", "test_rel_err")}
            print("  L%02d<-L%02d n=%d %-6s bwd map: cos %.3f relerr %.3f | refit test R2 %.3f cos %.3f relerr %.3f" % (
                a, b, n, name, res["n%d" % n][name]["bwd_map"]["cos"], res["n%d" % n][name]["bwd_map"]["rel_err"],
                fit["test_r2"], fit["test_cos"], fit["test_rel_err"]), flush=True)
    print("  L%02d<-L%02d host drop-weakest: cos %.3f relerr %.3f | bwd zero map: cos %.3f relerr %.3f | picks match host %.3f donor %.3f" % (
        a, b, res["host_drop_weakest_pick"]["cos"], res["host_drop_weakest_pick"]["rel_err"], res["bwd_zero_map"]["cos"],
        res["bwd_zero_map"]["rel_err"], res["checks"]["host_picks_are_router_topk"], res["checks"]["donor_picks_are_router_topk"]),
        flush=True)
    for fn in ("h.npy", "hdrop.npy") + tuple("y_%s_%d.npy" % (nm, n) for nm in ("mapped", "real") for n in ntop):
        try:
            os.remove(os.path.join(scratch, fn))
        except OSError:
            pass
    return res


def resolved_pairs(report_path: str, pairs: list) -> list:
    """The report's pair records with their map paths as real paths: relative paths resolve against the report's folder (so the fit
    folder can be moved), absolute paths of old reports resolve as align.resolve_map does (with a note when the folder moved)."""
    base = os.path.dirname(os.path.abspath(report_path))
    return [dict(p, files={k: align.resolve_map(base, v) for k, v in p["files"].items()}) for p in pairs]


def run(report_path: str, a_rtr2: str, a_gguf: str, b_rtr2: str, b_gguf: str, n_pairs: int, ntop: list, out: str,
        stride: int = 1, span: bool = False, chunk: int = align.CHUNK) -> dict:
    """The M2 probe over the report's best pairs, streamed.  Widths, gating, the selection bias and the routers come from the files."""
    with open(report_path) as f:
        rep = json.load(f)
    os.makedirs(out, exist_ok=True)
    ha, hb = rep["a"]["H"], rep["b"]["H"]
    recA, recB = align.read_rtr2(a_rtr2, ha), align.read_rtr2(b_rtr2, hb)
    m, idxA, idxB, common = align.pair_recordings(recA, recB)
    if stride > 1:
        sub = np.arange(0, len(common), stride)
        common = common[sub]
        idxA = {l: v[sub] for l, v in idxA.items()}
        idxB = {l: v[sub] for l, v in idxB.items()}
    keyA = common // align.KEY
    codes = codes_from_report(rep, keyA)
    print("paired %d common tokens from %d host requests (report split: test %d requests)" % (
        len(common), len(set(keyA.tolist())), len(rep["splits"]["test"])), flush=True)
    tensA, tensB = lt.tensor_table(a_gguf), lt.tensor_table(b_gguf)
    infoA, infoB = align.model_info(a_gguf), align.model_info(b_gguf)
    deqA, deqB = lt.make_deq(tensA), lt.make_deq(tensB)
    gA, gB = gate_of(infoA), gate_of(infoB)

    def bias_fn(tens, deq):
        def f(l):
            names = [k for k in tens if k.startswith("blk.%d.exp_probs_b" % l)]
            return np.asarray(deq(names[0]), np.float32).reshape(-1) if names else None
        return f
    biasA, biasB = bias_fn(tensA, deqA), bias_fn(tensB, deqB)
    WA, WB = {}, {}

    def WrA(l):
        if l not in WA:
            WA[l] = router_of(deqA, l, ha)
        return WA[l]

    def WrB(l):
        if l not in WB:
            WB[l] = router_of(deqB, l, hb)
        return WB[l]
    results = []
    for pair in resolved_pairs(report_path, rep["pairs"][:n_pairs]):
        print("pair host L%d <-> donor L%d (fwd test R2 %.3f, bwd %.3f)" % (pair["a_layer"], pair["b_layer"],
              pair["fwd"]["test_r2"], pair["bwd"]["test_r2"]), flush=True)
        results.append(probe_pair(pair, recA, recB, idxA, idxB, codes, deqA, deqB, WrA, WrB, ntop, ha, hb, span, gA, gB,
                                  biasA(pair["a_layer"]), biasB(pair["b_layer"]), chunk,
                                  os.path.join(out, "scratch"), (8, 32)))
    out_json = {"report": report_path, "ntop": ntop, "stride": stride, "pairs": results}
    with open(os.path.join(out, "expert_probe.json"), "w") as f:
        json.dump(out_json, f, indent=1)
    return out_json


# ---------------------------------------------------------------- step M2b: the return map fitted on the EXPERT outputs
def gate_of(info: dict) -> dict:
    """The routing rule of a model as lt.moe_routed takes it (from align.model_info)."""
    return {"func": info["gating"], "norm": info["norm_w"], "scale": info["scale"]}


def routed_out(deq, layer: int, X: np.ndarray, IDS, W: np.ndarray, gate: dict, n: int = None, bias: np.ndarray = None):
    """The routed MoE output of rows X (float32 [m, H]), no shared expert.  n None: the recorded picks IDS (the host side).  n set:
    the router's own top-n on X (the donor side; its selection bias applies to the picks only).  Weights from the model's gating
    rule over the picks (lt.moe_routed, one expert dequantised at a time).  Returns float32 numpy [m, H]."""
    ids = IDS if n is None else top_picks(W, X, n, bias)
    out, _ = lt.moe_routed(deq, layer, X, np.asarray(ids, np.int64), W, mix=True, gate=gate)
    return out.numpy().astype(np.float32)


def metrics_rows(H: np.ndarray, P: np.ndarray) -> dict:
    """Held-out metrics of predictions P against targets H (rows): R2 pooled about the target mean, mean row cosine, and the pooled
    relative error ||H - P|| / ||H||."""
    sse = float(((H - P) ** 2).sum())
    sst = float(((H - H.mean(0)) ** 2).sum())
    num = (H * P).sum(1)
    den = np.linalg.norm(H, axis=1) * np.linalg.norm(P, axis=1) + 1e-12
    return {"r2": 1.0 - sse / sst if sst > 0 else float("nan"), "cos": float((num / den).mean()),
            "rel_err": float(np.sqrt(sse / max(float((H ** 2).sum()), 1e-300)))}


def fit_return_maps(rep: dict, recA: dict, recB: dict, idxA: dict, idxB: dict, codes: np.ndarray, pairs: list, n: int, rank: int,
                    out: str, chunk: int, deqA, deqB, routerA, routerB, biasA, biasB, gA: dict, gB: dict) -> dict:
    """The return map of each pair, streamed in blocks of `chunk` tokens (the expert closures and routers are given: the GGUF entry
    point return_map builds them, the selftest gives synthetic ones).
      h  = host routed output at a (recorded picks, host gating and experts), stored in a memory-mapped scratch file
      y  = donor top-n mixture at b on the donor's own recorded input (donor router, gating and experts), likewise
      fit (align.stream_fit on the statistics of y -> h, held out by request): the bwd map, written as bwd_W [donor width, host
           width], bwd_in_mean [donor width], bwd_out_mean [host width] (float32) and bwd_U / bwd_V for `rank` when given
      end to end: q = fwd(x_host) with the pair's fwd map (align report), the donor's top-n experts on q, b = bwd(y_q), against h on
           the held-out requests; the nulls: zero vector, mean vector (the train mean of h), and the same b against another row's h."""
    t0 = time.time()
    ha, hb = rep["a"]["H"], rep["b"]["H"]
    N = len(codes)
    results = []
    for pr in pairs:
        a, b = pr["a_layer"], pr["b_layer"]
        WrA, WrB = routerA(a), routerB(b)
        biA, biB = biasA(a), biasB(b)
        scratch = os.path.join(out, "scratch_a%02d_b%02d_n%d" % (a, b, n))
        os.makedirs(scratch, exist_ok=True)
        Hm = np.lib.format.open_memmap(os.path.join(scratch, "h.npy"), mode="w+", dtype=np.float32, shape=(N, ha))
        Ym = np.lib.format.open_memmap(os.path.join(scratch, "y.npy"), mode="w+", dtype=np.float32, shape=(N, hb))
        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            XA = align.bf16_to_f32(align.gather(recA, a, idxA[a][s:e], "x"))
            IDA = align.gather(recA, a, idxA[a][s:e], "ids").astype(np.int64)
            Hm[s:e] = routed_out(deqA, a, XA, IDA, WrA, gA)
            XB = align.bf16_to_f32(align.gather(recB, b, idxB[b][s:e], "x"))
            Ym[s:e] = routed_out(deqB, b, XB, None, WrB, gB, n=n, bias=biB)
        Hm.flush()
        Ym.flush()
        print("pair host L%d <-> donor L%d: host output and donor top-%d output written (%.0fs)" % (a, b, n, time.time() - t0), flush=True)
        fit = align.stream_fit(lambda s, e: np.asarray(Ym[s:e]), lambda s, e: np.asarray(Hm[s:e]), codes, hb, ha, chunk=chunk,
                               factor_ranks=(rank,) if rank else ())
        rd = os.path.join(out, "ret", "a%02d_b%02d_n%d" % (a, b, n))
        os.makedirs(rd, exist_ok=True)
        arrays = {"bwd_W": fit["fwd_W"], "bwd_in_mean": fit["mx"], "bwd_out_mean": fit["my"]}
        if rank:
            fac = fit["fwd_factors"][int(rank)]
            arrays["bwd_U"], arrays["bwd_V"] = fac["U"], fac["V"]
        for nm, arr in arrays.items():
            np.save(os.path.join(rd, nm + ".npy"), np.asarray(arr, np.float32))
        fwdW = np.load(pr["files"]["fwd_W"]).astype(np.float64)
        fwdIn = np.load(pr["files"]["fwd_in_mean"]).astype(np.float64)
        fwdOut = np.load(pr["files"]["fwd_out_mean"]).astype(np.float64)
        Wb = arrays["bwd_W"].astype(np.float64)
        bin_, bout = arrays["bwd_in_mean"].astype(np.float64), arrays["bwd_out_mean"].astype(np.float64)
        Bm = np.lib.format.open_memmap(os.path.join(scratch, "b.npy"), mode="w+", dtype=np.float32, shape=(N, ha))
        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            sel = np.flatnonzero(codes[s:e] == align.TE)
            if sel.size == 0:
                continue
            XA = align.bf16_to_f32(align.gather(recA, a, idxA[a][s:e][sel], "x")).astype(np.float64)
            q = ((XA - fwdIn) @ fwdW + fwdOut).astype(np.float32)
            yq = routed_out(deqB, b, q, None, WrB, gB, n=n, bias=biB)
            Bm[s + sel] = ((yq.astype(np.float64) - bin_) @ Wb + bout).astype(np.float32)
        Bm.flush()
        te_idx = np.flatnonzero(codes == align.TE)
        T = len(te_idx)
        # the held-out metrics in blocks of `chunk` rows: the test set is never held whole (same values as metrics_rows)
        def hrows(s, e):
            return np.asarray(Hm[te_idx[s:e]]).astype(np.float64)
        def brows(s, e):
            return np.asarray(Bm[te_idx[s:e]]).astype(np.float64)
        e2e = rows_metrics(hrows, brows, T, chunk)
        e2e["null_zero"] = rows_metrics(hrows, lambda s, e: np.zeros((e - s, ha)), T, chunk)
        e2e["null_mean"] = rows_metrics(hrows, lambda s, e: np.broadcast_to(bout, (e - s, ha)), T, chunk)
        perm = np.random.default_rng(a * 1000 + b).permutation(T)
        e2e["null_shuffled"] = rows_metrics(lambda s, e: np.asarray(Hm[te_idx[perm[s:e]]]).astype(np.float64), brows, T, chunk)
        fit_out = {k: fit["fwd"][k] for k in ("rank", "lambda", "val_r2", "test_r2", "test_cos", "test_rel_err", "null_test_r2")}
        results.append({"a_layer": a, "b_layer": b, "n": n, "rows_test": int(T), "fit": fit_out, "end_to_end": e2e,
                        "files": rd})
        print("  L%02d<-L%02d n=%d fit y->h (held out): rank %d R2 %.3f cos %.3f relerr %.3f (train-mean null R2 %.3f)" % (
            a, b, n, fit_out["rank"], fit_out["test_r2"], fit_out["test_cos"], fit_out["test_rel_err"], fit_out["null_test_r2"]),
            flush=True)
        print("        end to end (fwd -> donor top-%d -> bwd, vs host): R2 %.3f cos %.3f relerr %.3f | nulls R2 zero %.3f mean %.3f "
              "shuffled %.3f" % (n, e2e["r2"], e2e["cos"], e2e["rel_err"], e2e["null_zero"]["r2"], e2e["null_mean"]["r2"],
                                 e2e["null_shuffled"]["r2"]), flush=True)
        for fn in ("h.npy", "y.npy", "b.npy"):
            try:
                os.remove(os.path.join(scratch, fn))
            except OSError:
                pass
        try:
            os.rmdir(scratch)
        except OSError:
            pass
    return {"n": n, "rank": rank, "pairs": results, "seconds": round(time.time() - t0, 1)}


def codes_from_report(rep: dict, keyA: np.ndarray) -> np.ndarray:
    """The split code of every paired row, from the align report's split (host request numbers): the same split as align.py fitted
    on, whatever method made it (report['split']).  Rows of requests in no split get -1 and are left out of every fit."""
    codes = np.full(len(keyA), -1, np.int8)
    for code, key in ((align.TR, "train"), (align.VA, "val"), (align.TE, "test")):
        codes[np.isin(keyA, rep["splits"][key])] = code
    info = rep.get("split") or {}
    print("split from the report: method %s%s; unassigned rows %d of %d" % (
        info.get("method", "order (report predates the split method)"),
        ", stratified by kind" if info.get("stratified_by") else "", int((codes < 0).sum()), len(codes)), flush=True)
    return codes


def rows_metrics(hrows, prows, count: int, chunk: int) -> dict:
    """metrics_rows over blocks (anonymous memory is one block, not the test set): hrows(s, e) and prows(s, e) give the target and
    the prediction rows [s, e) as float64.  Two passes (the target mean, then the sums); the same values as metrics_rows."""
    if count == 0:
        return {"r2": float("nan"), "cos": float("nan"), "rel_err": float("nan")}
    step = max(1, int(chunk))
    total = None
    for s in range(0, count, step):
        part = hrows(s, min(s + step, count)).sum(0)
        total = part if total is None else total + part
    mu = total / count
    sse = sst = sumsq = cos = 0.0
    for s in range(0, count, step):
        e = min(s + step, count)
        H = hrows(s, e)
        P = np.asarray(prows(s, e), np.float64)
        sse += float(((H - P) ** 2).sum())
        sst += float(((H - mu) ** 2).sum())
        sumsq += float((H ** 2).sum())
        num = (H * P).sum(1)
        den = np.linalg.norm(H, axis=1) * np.linalg.norm(P, axis=1) + 1e-12
        cos += float((num / den).sum())
    return {"r2": 1.0 - sse / sst if sst > 0 else float("nan"), "cos": cos / count,
            "rel_err": float(np.sqrt(sse / max(sumsq, 1e-300)))}


def return_map(report_path: str, a_rtr2: str, a_gguf: str, b_rtr2: str, b_gguf: str, pairs: list, n: int, rank: int, out: str,
               stride: int = 1, chunk: int = align.CHUNK) -> dict:
    """The GGUF entry point of fit_return_maps: widths, gating, expert selection bias and the routers come from the files (align.
    model_info, the GGUF tensors); the pairs are the report's pair records (their fwd maps are the end-to-end input map)."""
    with open(report_path) as f:
        rep = json.load(f)
    os.makedirs(out, exist_ok=True)
    ha, hb = rep["a"]["H"], rep["b"]["H"]
    recA, recB = align.read_rtr2(a_rtr2, ha), align.read_rtr2(b_rtr2, hb)
    m, idxA, idxB, common = align.pair_recordings(recA, recB)
    if stride > 1:
        sub = np.arange(0, len(common), stride)
        common = common[sub]
        idxA = {l: v[sub] for l, v in idxA.items()}
        idxB = {l: v[sub] for l, v in idxB.items()}
    keyA = common // align.KEY
    codes = codes_from_report(rep, keyA)
    tensA, tensB = lt.tensor_table(a_gguf), lt.tensor_table(b_gguf)
    infoA, infoB = align.model_info(a_gguf), align.model_info(b_gguf)
    if infoA["n_embd"] != ha or infoB["n_embd"] != hb:
        raise SystemExit("width mismatch: report %d/%d, GGUF %d/%d" % (ha, hb, infoA["n_embd"], infoB["n_embd"]))
    gA, gB = gate_of(infoA), gate_of(infoB)
    deqA, deqB = lt.make_deq(tensA), lt.make_deq(tensB)
    print("host gating %s (norm %s, scale %g; from metadata: %s), donor gating %s (norm %s, scale %g; from metadata: %s); "
          "selection bias host %s, donor %s" % (
              gA["func"], gA["norm"], gA["scale"], infoA["source"].get("expert_gating_func") == "metadata", gB["func"], gB["norm"],
              gB["scale"], infoB["source"].get("expert_gating_func") == "metadata", infoA["expert_bias"], infoB["expert_bias"]),
          flush=True)
    print("rows %d: train %d, val %d, test %d; shared expert host %s donor %s (excluded: the routed part only)" % (
        len(common), (codes == align.TR).sum(), (codes == align.VA).sum(), (codes == align.TE).sum(),
        infoA["shared_expert"], infoB["shared_expert"]), flush=True)

    def bias_fn(tens, deq):
        def f(l):
            names = [k for k in tens if k.startswith("blk.%d.exp_probs_b" % l)]
            return np.asarray(deq(names[0]), np.float32).reshape(-1) if names else None
        return f
    out_json = fit_return_maps(rep, recA, recB, idxA, idxB, codes, resolved_pairs(report_path, pairs), n, rank, out, chunk, deqA, deqB,
                               lambda l: router_of(deqA, l, ha), lambda l: router_of(deqB, l, hb),
                               bias_fn(tensA, deqA), bias_fn(tensB, deqB), gA, gB)
    out_json.update({"report": report_path, "stride": stride})
    with open(os.path.join(out, "return_map.json"), "w") as f:
        json.dump(out_json, f, indent=1)
    return out_json


def selftest_return_map(out: str) -> bool:
    """The return map on synthetic recordings and expert closures (no GGUF): the gating rule of moe_routed against a per-token loop
    (softmax and sigmoid, normalised or not, scaled), the streamed fit equal to the in-memory fit_rr on the same rows, the end-to-end
    metrics equal to an in-memory computation, and the written files with the row-spec shapes."""
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(11)
    ok = True
    # --- gating arithmetic against a per-token loop
    E, H, F, N, K = 6, 12, 5, 9, 3
    G = {e: rng.standard_normal((F, H)).astype(np.float32) * 0.3 for e in range(E)}
    U = {e: rng.standard_normal((F, H)).astype(np.float32) * 0.3 for e in range(E)}
    D = {e: rng.standard_normal((H, F)).astype(np.float32) * 0.3 for e in range(E)}
    Wr = rng.standard_normal((E, H)).astype(np.float32)

    def deq(name, e=None):
        return {"ffn_gate_exps": G, "ffn_up_exps": U, "ffn_down_exps": D}[name.split(".")[-2]][e]
    x = rng.standard_normal((N, H)).astype(np.float32)
    ids = top_picks(Wr, x, K)
    for gate in ({"func": "softmax", "norm": True, "scale": 1.0}, {"func": "softmax", "norm": False, "scale": 2.0},
                 {"func": "sigmoid", "norm": True, "scale": 1.0}, {"func": "sigmoid", "norm": False, "scale": 0.5}):
        mix, _ = lt.moe_routed(deq, 0, x, ids, Wr, mix=True, gate=gate)
        ref = np.zeros((N, H), np.float32)
        for i in range(N):
            lg = Wr @ x[i]
            p_all = 1.0 / (1.0 + np.exp(-lg)) if gate["func"] == "sigmoid" else np.exp(lg - lg.max()) / np.exp(lg - lg.max()).sum()
            p = p_all[ids[i]]
            if gate["norm"]:
                p = p / p.sum()
            p = p * gate["scale"]
            for k in range(K):
                e = ids[i, k]
                h = G[e] @ x[i]
                h = h / (1 + np.exp(-h)) * (U[e] @ x[i])
                ref[i] += p[k] * (D[e] @ h)
        good = bool(np.allclose(mix.numpy(), ref, atol=1e-4))
        print("RETURN-MAP gating %s norm %s scale %g matches the per-token loop: %s" % (gate["func"], gate["norm"], gate["scale"], good))
        ok &= good
    base = lt.moe_routed(deq, 0, x, ids, Wr, mix=True)[0].numpy()
    same = bool(np.allclose(base, lt.moe_routed(deq, 0, x, ids, Wr, mix=True, gate={"func": "softmax", "norm": True, "scale": 1.0})[0].numpy(), atol=1e-5))
    print("RETURN-MAP gate None equals softmax over the picks (normalised, scale 1): %s" % same)
    ok &= same
    # --- the return map on recordings (synthetic widths, experts and routers)
    Ha, Hb, ka, kb = 12, 16, 2, 3
    n_seq, T, E2, F2 = 10, 30, 6, 5
    seqs = [rng.integers(0, 248320, size=T).tolist() for _ in range(n_seq)]
    pa, pb = os.path.join(out, "rm_host.rtr2"), os.path.join(out, "rm_donor.rtr2")
    align.write_rtr2(pa, seqs, {0: rng.standard_normal((n_seq, T, Ha)).astype(np.float32)}, Ha, ka, list(range(1, n_seq + 1)), rng,
                     experts=E2)
    align.write_rtr2(pb, seqs, {0: rng.standard_normal((n_seq, T, Hb)).astype(np.float32)}, Hb, kb, [100 + i for i in range(n_seq)], rng,
                     experts=E2)
    recA, recB = align.read_rtr2(pa, Ha), align.read_rtr2(pb, Hb)
    m, idxA, idxB, common = align.pair_recordings(recA, recB)
    keyA = common // align.KEY
    tr_r, va_r, te_r = align.split_requests(sorted(set(keyA.tolist())), 0.25, 0.2)
    codes = np.full(len(common), -1, np.int8)
    for code, rs in ((align.TR, tr_r), (align.VA, va_r), (align.TE, te_r)):
        codes[np.isin(keyA, list(rs))] = code
    ex = {}
    for nm, (ww, hh) in {"A": (Ha, Ha), "B": (Hb, Hb)}.items():
        ex[nm] = ({e: rng.standard_normal((F2, hh)).astype(np.float32) * 0.3 for e in range(E2)},
                  {e: rng.standard_normal((F2, hh)).astype(np.float32) * 0.3 for e in range(E2)},
                  {e: rng.standard_normal((hh, F2)).astype(np.float32) * 0.3 for e in range(E2)})
    WrA = rng.standard_normal((E2, Ha)).astype(np.float32)
    WrB = rng.standard_normal((E2, Hb)).astype(np.float32)

    def closure(t):
        return lambda name, e=None: {"ffn_gate_exps": t[0], "ffn_up_exps": t[1], "ffn_down_exps": t[2]}[name.split(".")[-2]][e]
    deqA, deqB = closure(ex["A"]), closure(ex["B"])
    gate = {"func": "softmax", "norm": True, "scale": 1.0}
    fdir = os.path.join(out, "rm_maps")
    os.makedirs(fdir, exist_ok=True)
    files = {}
    fwd = {"fwd_W": (rng.standard_normal((Ha, Hb)) / np.sqrt(Ha)).astype(np.float32),
           "fwd_in_mean": np.zeros(Ha, np.float32), "fwd_out_mean": np.zeros(Hb, np.float32)}
    for k_, v_ in fwd.items():
        files[k_] = os.path.join(fdir, k_ + ".npy")
        np.save(files[k_], v_)
    rep = {"a": {"H": Ha}, "b": {"H": Hb}, "splits": {"train": sorted(int(r) for r in tr_r), "val": sorted(int(r) for r in va_r),
                                                    "test": sorted(int(r) for r in te_r)}}
    pairs = [{"a_layer": 0, "b_layer": 0, "files": files}]
    res = fit_return_maps(rep, recA, recB, idxA, idxB, codes, pairs, n=2, rank=3, out=os.path.join(out, "rm_out"), chunk=7,
                          deqA=deqA, deqB=deqB, routerA=lambda l: WrA, routerB=lambda l: WrB, biasA=lambda l: None,
                          biasB=lambda l: None, gA=gate, gB=gate)
    pr = res["pairs"][0]
    # in memory, the same quantities
    XA_all = align.bf16_to_f32(align.gather(recA, 0, idxA[0], "x"))
    IDA_all = align.gather(recA, 0, idxA[0], "ids").astype(np.int64)
    XB_all = align.bf16_to_f32(align.gather(recB, 0, idxB[0], "x"))
    H_all = routed_out(deqA, 0, XA_all, IDA_all, WrA, gate)
    Y_all = routed_out(deqB, 0, XB_all, None, WrB, gate, n=2)
    trm, vam, tem = codes == align.TR, codes == align.VA, codes == align.TE
    mem, Wm, _, _ = align.fit_rr(Y_all[trm], H_all[trm], Y_all[vam], H_all[vam], Y_all[tem], H_all[tem])
    fit = pr["fit"]
    ok_fit = fit["rank"] == mem["rank"] and abs(fit["test_r2"] - mem["test_r2"]) < 1e-5
    print("RETURN-MAP fit y -> h: streamed rank %d test R2 %.6f | in-memory fit_rr rank %d test R2 %.6f" % (
        fit["rank"], fit["test_r2"], mem["rank"], mem["test_r2"]))
    q = ((XA_all - fwd["fwd_in_mean"]) @ fwd["fwd_W"] + fwd["fwd_out_mean"]).astype(np.float32)
    yq = routed_out(deqB, 0, q, None, WrB, gate, n=2)
    Wb = np.load(os.path.join(pr["files"], "bwd_W.npy")).astype(np.float64)
    bin_ = np.load(os.path.join(pr["files"], "bwd_in_mean.npy")).astype(np.float64)
    bout = np.load(os.path.join(pr["files"], "bwd_out_mean.npy")).astype(np.float64)
    Bq = (yq.astype(np.float64) - bin_) @ Wb + bout
    e2e_mem = metrics_rows(H_all[tem].astype(np.float64), Bq[tem])
    ok_e2e = abs(e2e_mem["r2"] - pr["end_to_end"]["r2"]) < 1e-5 and abs(e2e_mem["cos"] - pr["end_to_end"]["cos"]) < 1e-5
    print("RETURN-MAP end to end R2: streamed %.6f, in memory %.6f; cos %.6f / %.6f" % (
        pr["end_to_end"]["r2"], e2e_mem["r2"], pr["end_to_end"]["cos"], e2e_mem["cos"]))
    shapes = (Wb.shape == (Hb, Ha) and bin_.shape == (Hb,) and bout.shape == (Ha,)
              and np.load(os.path.join(pr["files"], "bwd_U.npy")).shape == (Hb, 3)
              and np.load(os.path.join(pr["files"], "bwd_V.npy")).shape == (3, Ha))
    print("RETURN-MAP row-spec shapes (bwd_W [donor, host], in_mean [donor], out_mean [host], U/V rank 3): %s" % shapes)
    ok &= ok_fit and ok_e2e and shapes
    print("RETURN-MAP SELFTEST", "PASS" if ok else "FAIL")
    return ok


def selftest_probe(out: str) -> bool:
    """The streamed probe on synthetic recordings and closures: its bwd-map cosine and relative error, its refit (the in-memory fit_rr
    on the same rows), and the span keys (a span larger than the host's expert count is skipped) equal the in-memory computation."""
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(21)
    Ha, Hb, E2, F2, n_seq, T, ka, kb = 12, 16, 10, 5, 8, 30, 2, 3
    seqs = [rng.integers(0, 248320, size=T).tolist() for _ in range(n_seq)]
    pa, pb = os.path.join(out, "pr_host.rtr2"), os.path.join(out, "pr_donor.rtr2")
    align.write_rtr2(pa, seqs, {0: rng.standard_normal((n_seq, T, Ha)).astype(np.float32)}, Ha, ka, list(range(1, n_seq + 1)), rng,
                     experts=E2)
    align.write_rtr2(pb, seqs, {0: rng.standard_normal((n_seq, T, Hb)).astype(np.float32)}, Hb, kb, [100 + i for i in range(n_seq)],
                     rng, experts=E2)
    recA, recB = align.read_rtr2(pa, Ha), align.read_rtr2(pb, Hb)
    m, idxA, idxB, common = align.pair_recordings(recA, recB)
    keyA = common // align.KEY
    tr_r, va_r, te_r = align.split_requests(sorted(set(keyA.tolist())), 0.25, 0.2)
    codes = np.full(len(common), -1, np.int8)
    for code, rs in ((align.TR, tr_r), (align.VA, va_r), (align.TE, te_r)):
        codes[np.isin(keyA, list(rs))] = code

    def closure(hh):
        t = ({e: rng.standard_normal((F2, hh)).astype(np.float32) * 0.3 for e in range(E2)},
             {e: rng.standard_normal((F2, hh)).astype(np.float32) * 0.3 for e in range(E2)},
             {e: rng.standard_normal((hh, F2)).astype(np.float32) * 0.3 for e in range(E2)})
        return lambda name, e=None: {"ffn_gate_exps": t[0], "ffn_up_exps": t[1], "ffn_down_exps": t[2]}[name.split(".")[-2]][e]
    deqA, deqB = closure(Ha), closure(Hb)
    WrA = rng.standard_normal((E2, Ha)).astype(np.float32)
    WrB = rng.standard_normal((E2, Hb)).astype(np.float32)
    gate = {"func": "softmax", "norm": True, "scale": 1.0}
    fdir = os.path.join(out, "pr_maps")
    os.makedirs(fdir, exist_ok=True)
    arrs = {"fwd_W": (rng.standard_normal((Ha, Hb)) / np.sqrt(Ha)).astype(np.float32),
            "fwd_in_mean": (0.1 * rng.standard_normal(Ha)).astype(np.float32), "fwd_out_mean": (0.1 * rng.standard_normal(Hb)).astype(np.float32),
            "bwd_W": (rng.standard_normal((Hb, Ha)) / np.sqrt(Hb)).astype(np.float32),
            "bwd_in_mean": (0.1 * rng.standard_normal(Hb)).astype(np.float32), "bwd_out_mean": (0.1 * rng.standard_normal(Ha)).astype(np.float32)}
    files = {}
    for k_, v_ in arrs.items():
        files[k_] = os.path.join(fdir, k_ + ".npy")
        np.save(files[k_], v_)
    pair = {"a_layer": 0, "b_layer": 0, "coarse_r2": 0.0, "fwd": {"test_r2": 0.0}, "bwd": {"test_r2": 0.0}, "files": files}
    res = probe_pair(pair, recA, recB, idxA, idxB, codes, deqA, deqB, lambda l: WrA, lambda l: WrB, [1, 2], Ha, Hb, span=True,
                     gA=gate, gB=gate, chunk=7, scratch=os.path.join(out, "pr_scratch"), spans=(2, 3, 40))
    # in memory
    XA = align.bf16_to_f32(align.gather(recA, 0, idxA[0], "x"))
    IDA = align.gather(recA, 0, idxA[0], "ids").astype(np.int64)
    XB = align.bf16_to_f32(align.gather(recB, 0, idxB[0], "x"))
    H = routed_out(deqA, 0, XA, IDA, WrA, gate)
    Q = ((XA.astype(np.float64) - arrs["fwd_in_mean"]) @ arrs["fwd_W"] + arrs["fwd_out_mean"]).astype(np.float32)
    te, tr, va = codes == align.TE, codes == align.TR, codes == align.VA
    ok = True
    for name, inp in (("mapped", Q), ("real", XB)):
        Y = routed_out(deqB, 0, inp, None, WrB, gate, n=1)
        back = ((Y.astype(np.float64) - arrs["bwd_in_mean"]) @ arrs["bwd_W"] + arrs["bwd_out_mean"])
        ref = metrics_rows(H[te].astype(np.float64), back[te])
        got = res["n1"][name]["bwd_map"]
        same = abs(ref["cos"] - got["cos"]) < 1e-5 and abs(ref["rel_err"] - got["rel_err"]) < 1e-5
        mem, _, _, _ = align.fit_rr(Y[tr], H[tr], Y[va], H[va], Y[te], H[te])
        same_fit = mem["rank"] == res["n1"][name]["refit"]["rank"] and abs(mem["test_r2"] - res["n1"][name]["refit"]["test_r2"]) < 1e-4
        print("PROBE selftest %s n=1: bwd map cos %.6f (in memory %.6f) relerr %.6f (%.6f); refit rank %d R2 %.6f (in memory %d, %.6f)" % (
            name, got["cos"], ref["cos"], got["rel_err"], ref["rel_err"], res["n1"][name]["refit"]["rank"],
            res["n1"][name]["refit"]["test_r2"], mem["rank"], mem["test_r2"]))
        ok &= same and same_fit
    keys = res["span"].keys()
    spans_ok = ("donor_top1_mapped | span2" in keys and "host_next_vs_top3" in keys and "random_same_norm | span3" in keys
                and not any("span40" in k for k in keys))
    print("PROBE selftest span keys (span 40 skipped: host has %d experts): %s" % (E2, spans_ok))
    ok &= spans_ok
    print("PROBE SELFTEST", "PASS" if ok else "FAIL")
    return ok



def selftest_moved_report(out: str) -> bool:
    """The report written by align.run into folder A, then A moved to B: the map paths of B's report are relative, they resolve beside
    B, an old-style report with absolute paths into A resolves beside B (with the note), and the return map fitted from B's report
    reads the moved maps (its end-to-end metrics equal an in-memory computation on the same files)."""
    import shutil
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(31)
    Ha, Hb, ka, kb = 12, 16, 2, 3
    n_seq, T, E2, F2 = 10, 30, 6, 5
    seqs = [rng.integers(0, 248320, size=T).tolist() for _ in range(n_seq)]
    pa, pb = os.path.join(out, "mv_host.rtr2"), os.path.join(out, "mv_donor.rtr2")
    align.write_rtr2(pa, seqs, {0: rng.standard_normal((n_seq, T, Ha)).astype(np.float32)}, Ha, ka, list(range(1, n_seq + 1)), rng,
                     experts=E2)
    align.write_rtr2(pb, seqs, {0: rng.standard_normal((n_seq, T, Hb)).astype(np.float32)}, Hb, kb, [100 + i for i in range(n_seq)], rng,
                     experts=E2)
    dir_a, dir_b = os.path.join(out, "fit_A"), os.path.join(out, "fit_B")
    align.run(pa, Ha, pb, Hb, dir_a, top=0, coarse_pca=6, test_frac=0.25, val_frac=0.2, min_requests=4)
    os.rename(dir_a, dir_b)
    rep_path = os.path.join(dir_b, "report.json")
    with open(rep_path) as f:
        rep = json.load(f)
    rel_ok = all(not os.path.isabs(v) for v in rep["pairs"][0]["files"].values())
    pairs = resolved_pairs(rep_path, rep["pairs"][:1])
    beside_ok = all(os.path.dirname(v) == os.path.join(dir_b, "maps") and os.path.exists(v) for v in pairs[0]["files"].values())
    # an old-style report: absolute paths into A (gone now), resolved beside B
    old = dict(rep, pairs=[dict(rep["pairs"][0], files={k: os.path.join(dir_a, "maps", os.path.basename(v))
                                                        for k, v in rep["pairs"][0]["files"].items()})])
    old_path = os.path.join(dir_b, "report_old_abs.json")
    with open(old_path, "w") as f:
        json.dump(old, f)
    old_pairs = resolved_pairs(old_path, old["pairs"][:1])
    old_ok = all(a == b for a, b in zip(old_pairs[0]["files"].values(), pairs[0]["files"].values()))
    print("MOVED-REPORT relative map paths: %s; resolved beside the moved folder: %s; old absolute paths resolved beside it: %s"
          % (rel_ok, beside_ok, old_ok), flush=True)
    # the return map from B's report: the same fit as selftest_return_map, pairs read from the report
    recA, recB = align.read_rtr2(pa, Ha), align.read_rtr2(pb, Hb)
    m, idxA, idxB, common = align.pair_recordings(recA, recB)
    keyA = common // align.KEY
    codes = codes_from_report(rep, keyA)

    def closure(hh):
        t = ({e: rng.standard_normal((F2, hh)).astype(np.float32) * 0.3 for e in range(E2)},
             {e: rng.standard_normal((F2, hh)).astype(np.float32) * 0.3 for e in range(E2)},
             {e: rng.standard_normal((hh, F2)).astype(np.float32) * 0.3 for e in range(E2)})
        return lambda name, e=None: {"ffn_gate_exps": t[0], "ffn_up_exps": t[1], "ffn_down_exps": t[2]}[name.split(".")[-2]][e]
    deqA, deqB = closure(Ha), closure(Hb)
    WrA = rng.standard_normal((E2, Ha)).astype(np.float32)
    WrB = rng.standard_normal((E2, Hb)).astype(np.float32)
    gate = {"func": "softmax", "norm": True, "scale": 1.0}
    res = fit_return_maps(rep, recA, recB, idxA, idxB, codes, pairs, n=2, rank=3, out=os.path.join(out, "rm_from_B"), chunk=7,
                          deqA=deqA, deqB=deqB, routerA=lambda l: WrA, routerB=lambda l: WrB, biasA=lambda l: None,
                          biasB=lambda l: None, gA=gate, gB=gate)
    pr = res["pairs"][0]
    fwd_W = np.load(pairs[0]["files"]["fwd_W"]).astype(np.float64)
    fwd_in = np.load(pairs[0]["files"]["fwd_in_mean"]).astype(np.float64)
    fwd_out = np.load(pairs[0]["files"]["fwd_out_mean"]).astype(np.float64)
    XA_all = align.bf16_to_f32(align.gather(recA, 0, idxA[0], "x"))
    XB_all = align.bf16_to_f32(align.gather(recB, 0, idxB[0], "x"))
    H_all = routed_out(deqA, 0, XA_all, align.gather(recA, 0, idxA[0], "ids").astype(np.int64), WrA, gate)
    Wb = np.load(os.path.join(pr["files"], "bwd_W.npy"))
    bin_ = np.load(os.path.join(pr["files"], "bwd_in_mean.npy")).astype(np.float64)
    bout = np.load(os.path.join(pr["files"], "bwd_out_mean.npy")).astype(np.float64)
    q = ((XA_all.astype(np.float64) - fwd_in) @ fwd_W + fwd_out).astype(np.float32)
    Bq = (routed_out(deqB, 0, q, None, WrB, gate, n=2).astype(np.float64) - bin_) @ Wb.astype(np.float64) + bout
    tem = codes == align.TE
    e2e_mem = metrics_rows(H_all[tem].astype(np.float64), Bq[tem])
    e2e_ok = abs(e2e_mem["r2"] - pr["end_to_end"]["r2"]) < 1e-5 and abs(e2e_mem["cos"] - pr["end_to_end"]["cos"]) < 1e-5
    print("MOVED-REPORT return map from B's report: end to end R2 streamed %.6f, in memory %.6f" % (
        pr["end_to_end"]["r2"], e2e_mem["r2"]), flush=True)
    ok = rel_ok and beside_ok and old_ok and e2e_ok and bool(tem.any())
    print("MOVED-REPORT SELFTEST", "PASS" if ok else "FAIL")
    return ok


def selftest(out: str) -> int:
    """Synthetic experts (no GGUF): checks the routed arithmetic against a per-token loop, the drop rule, the top-n picks and a
    planted map fit through align.fit_rr."""
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(7)
    E, H, F, N, K = 6, 12, 5, 9, 3
    G = {e: rng.standard_normal((F, H)).astype(np.float32) * 0.3 for e in range(E)}
    U = {e: rng.standard_normal((F, H)).astype(np.float32) * 0.3 for e in range(E)}
    D = {e: rng.standard_normal((H, F)).astype(np.float32) * 0.3 for e in range(E)}
    Wr = rng.standard_normal((E, H)).astype(np.float32)

    def deq(name, e=None):
        layer_kind = name.split(".")[-2]
        return {"ffn_gate_exps": G, "ffn_up_exps": U, "ffn_down_exps": D}[layer_kind][e]

    x = rng.standard_normal((N, H)).astype(np.float32)
    ids = top_picks(Wr, x, K)
    Y, w = lt.moe_routed(deq, 0, x, ids, Wr)
    mix, w2 = lt.moe_routed(deq, 0, x, ids, Wr, mix=True)
    ref = np.zeros((N, H), np.float32)
    for i in range(N):
        lg = Wr[ids[i]] @ x[i]
        p = np.exp(lg - lg.max()); p /= p.sum()
        for k in range(K):
            e = ids[i, k]
            h = (G[e] @ x[i]); h = h / (1 + np.exp(-h)) * (U[e] @ x[i])
            ref[i] += p[k] * (D[e] @ h)
    ok1 = np.allclose((Y.numpy() * w[:, :, None]).sum(1), mix.numpy(), atol=1e-5) and np.allclose(mix.numpy(), ref, atol=1e-4)
    print("SELFTEST mix == per-pick sum == per-token loop:", bool(ok1))
    keep = np.ones(ids.shape, bool)
    keep[np.arange(N), np.argmin(w, axis=1)] = False
    dropped = lt.moe_routed(deq, 0, x, ids, Wr, mix=True, keep=keep)[0].numpy()
    expect = (Y.numpy() * (w * keep)[:, :, None]).sum(1)
    ok2 = np.allclose(dropped, expect, atol=1e-5) and not np.allclose(dropped, mix.numpy())
    print("SELFTEST drop weakest pick (weights not renormalised):", bool(ok2))
    ok3 = np.all(np.sort(top_picks(Wr, x, K), 1) == np.sort(ids, 1)) and pick_match(ids, Wr, x) == 1.0
    print("SELFTEST top-k picks == router order:", bool(ok3))
    # planted map: y (donor expert output space) -> h (host routed output space), linear
    n = 8000
    Yq = rng.standard_normal((n, 64)).astype(np.float32) * 0.1
    M = rng.standard_normal((64, 48)).astype(np.float32) / 8.0
    Hh = Yq @ M + 0.01 * rng.standard_normal((n, 48)).astype(np.float32)
    fit = align.fit_rr(Yq[:6000], Hh[:6000], Yq[6000:7000], Hh[6000:7000], Yq[7000:], Hh[7000:])[0]
    ok4 = fit["test_r2"] > 0.97
    print("SELFTEST planted map refit: test R2 %.4f (rank %d)" % (fit["test_r2"], fit["rank"]))
    ok5 = selftest_return_map(os.path.join(out, "return_map"))
    ok6 = selftest_probe(os.path.join(out, "probe"))
    ok7 = selftest_moved_report(os.path.join(out, "moved_report"))
    good = ok1 and ok2 and ok3 and ok4 and ok5 and ok6 and ok7
    print("SELFTEST", "PASS" if good else "FAIL")
    return 0 if good else 1


def cmd_return_map(argv) -> int:
    ap = argparse.ArgumentParser(prog="expert_probe.py return-map", description=return_map.__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", required=True, help="align.py report.json (the pairs and their fwd maps)")
    ap.add_argument("--a-rtr2", required=True, help="the host's RTR2 recording")
    ap.add_argument("--a-gguf", required=True, help="glob of the host's GGUF files")
    ap.add_argument("--b-rtr2", required=True, help="the donor's RTR2 recording")
    ap.add_argument("--b-gguf", required=True, help="glob of the donor's GGUF files")
    ap.add_argument("--pairs", type=int, default=1, help="the report's best N pairs (ignored with --a-layer / --b-layer)")
    ap.add_argument("--a-layer", type=int, default=None, help="host layer of one pair (with --b-layer)")
    ap.add_argument("--b-layer", type=int, default=None, help="donor layer of one pair")
    ap.add_argument("--n", type=int, default=4, help="donor experts per token (its router's top-n on the donor input)")
    ap.add_argument("--rank", type=int, default=0, help="also write bwd_U / bwd_V at this rank (0: none)")
    ap.add_argument("--stride", type=int, default=1, help="keep every n-th paired token (memory)")
    ap.add_argument("--chunk", type=int, default=align.CHUNK, help="tokens per block (memory)")
    ap.add_argument("--out", default="/mnt/nvme/strata-data/qdh/return_map")
    args = ap.parse_args(argv)
    with open(args.report) as f:
        rep = json.load(f)
    if args.a_layer is not None or args.b_layer is not None:
        sel = [p for p in rep["pairs"] if p["a_layer"] == args.a_layer and p["b_layer"] == args.b_layer]
        if not sel:
            raise SystemExit("no pair host L%s <-> donor L%s in the report" % (args.a_layer, args.b_layer))
    else:
        sel = rep["pairs"][:args.pairs]
    return_map(args.report, args.a_rtr2, args.a_gguf, args.b_rtr2, args.b_gguf, sel, args.n, args.rank, args.out, args.stride,
               args.chunk)
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "return-map":
        return cmd_return_map(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", help="align.py report.json")
    ap.add_argument("--a-rtr2", help="the host's RTR2 recording")
    ap.add_argument("--a-gguf", help="glob of the host's GGUF files")
    ap.add_argument("--b-rtr2", help="the donor's RTR2 recording")
    ap.add_argument("--b-gguf", help="glob of the donor's GGUF files")
    ap.add_argument("--pairs", type=int, default=3, help="how many of the report's best pairs to probe")
    ap.add_argument("--ntop", type=int, nargs="+", default=[1, 4], help="donor experts per token (router top-n)")
    ap.add_argument("--stride", type=int, default=1, help="keep every n-th paired token (memory); 1 = all")
    ap.add_argument("--span", action="store_true", help="also measure the share of the donor's mapped-back output outside the "
                    "span of the host's own top-8 / top-32 expert outputs (+ scales; spans larger than the host's expert count are skipped)")
    ap.add_argument("--chunk", type=int, default=align.CHUNK, help="tokens per block (memory)")
    ap.add_argument("--out", default="/mnt/nvme/strata-data/qdh/expert_probe")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest(args.out)
    if not all([args.report, args.a_rtr2, args.a_gguf, args.b_rtr2, args.b_gguf]):
        ap.error("--report, --a-rtr2, --a-gguf, --b-rtr2 and --b-gguf are required (or --selftest)")
    run(args.report, args.a_rtr2, args.a_gguf, args.b_rtr2, args.b_gguf, args.pairs, args.ntop, args.out, args.stride,
        args.span, args.chunk)
    return 0


if __name__ == "__main__":
    sys.exit(main())
