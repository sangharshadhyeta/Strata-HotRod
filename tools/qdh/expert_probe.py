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

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))   # tools/: layer_table
import align  # noqa: E402  (read_rtr2, pair_recordings, x_of, ids_of, fit_rr, metrics helpers)
import layer_table as lt  # noqa: E402  (tensor_table, make_deq, moe_routed: the routed MoE arithmetic, shared with measure())


def router_of(deq, layer: int, hidden: int) -> np.ndarray:
    W = deq("blk.%d.ffn_gate_inp.weight" % layer).reshape(-1, hidden)
    return np.ascontiguousarray(W, dtype=np.float32)


def top_picks(W: np.ndarray, x: np.ndarray, n: int) -> np.ndarray:
    """[N, n] the n experts with the largest router logits on rows x (softmax order = logit order)."""
    lg = x @ W.T
    return np.argsort(-lg, axis=1, kind="stable")[:, :n].astype(np.int64)


def pick_match(recorded: np.ndarray, W: np.ndarray, x: np.ndarray) -> float:
    """Share of rows where the recorded picks (all k) are exactly the router's top-k on x (id equality)."""
    top = top_picks(W, x, recorded.shape[1])
    return float(np.mean(np.all(np.sort(top, 1) == np.sort(recorded, 1), axis=1)))


def pooled(Y: np.ndarray, P: np.ndarray) -> dict:
    return {"cos": align.cosine(Y, P), "rel_err": align.rel_err(Y, P)}


def probe_pair(pair: dict, recA: dict, recB: dict, idxA: dict, idxB: dict, common: np.ndarray, splits: dict,
               deqA, deqB, WrA_fn, WrB_fn, ntop: list, ha: int, hb: int, span: bool = False) -> dict:
    a, b = pair["a_layer"], pair["b_layer"]
    keyA = common // align.KEY
    tr = np.isin(keyA, splits["train"])
    va = np.isin(keyA, splits["val"])
    te = np.isin(keyA, splits["test"])
    res = {"a_layer": a, "b_layer": b, "coarse_r2": pair["coarse_r2"], "fwd_test_r2": pair["fwd"]["test_r2"],
           "bwd_test_r2": pair["bwd"]["test_r2"], "rows": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())}}
    if te.sum() == 0 or tr.sum() < 16:
        res["error"] = "too few rows (train %d test %d)" % (tr.sum(), te.sum())
        return res
    XA = align.x_of(recA, a, idxA[a])                       # host MoE inputs, common rows
    IDA = align.ids_of(recA, a, idxA[a])                    # host recorded picks
    XB = align.x_of(recB, b, idxB[b])                       # donor REAL MoE inputs, same tokens
    IDB = align.ids_of(recB, b, idxB[b])                    # donor recorded picks
    WrA, WrB = WrA_fn(a), WrB_fn(b)
    res["checks"] = {"host_picks_are_router_topk": pick_match(IDA, WrA, XA),
                     "donor_picks_are_router_topk": pick_match(IDB, WrB, XB)}
    # host routed output, and the same with its weakest recorded pick dropped
    hout, wA = lt.moe_routed(deqA, a, XA, IDA, WrA, mix=True)
    H = hout.numpy()
    keep = np.ones(IDA.shape, bool)
    keep[np.arange(len(IDA)), np.argmin(wA, axis=1)] = False
    Hdrop = lt.moe_routed(deqA, a, XA, IDA, WrA, mix=True, keep=keep)[0].numpy()
    res["host_drop_weakest_pick"] = pooled(H[te], Hdrop[te])
    # the bwd map of zero (the mean only), from the pair's files
    bwd_out = np.load(pair["files"]["bwd_out_mean"])
    bwd_in = np.load(pair["files"]["bwd_in_mean"])
    bwd_W = np.load(pair["files"]["bwd_W"])
    fwd_W = np.load(pair["files"]["fwd_W"])
    fwd_in, fwd_out = np.load(pair["files"]["fwd_in_mean"]), np.load(pair["files"]["fwd_out_mean"])
    res["bwd_zero_map"] = pooled(H[te], np.broadcast_to(bwd_out, H[te].shape))
    Q = ((XA - fwd_in) @ fwd_W + fwd_out).astype(np.float32)          # host input mapped into donor input space
    XA_te = XA[te].copy() if span else None
    del XA
    backs = {}
    for n in ntop:
        block = {}
        for name, inp in (("mapped", Q), ("real", XB)):
            ids = top_picks(WrB, inp, n)
            y = lt.moe_routed(deqB, b, inp, ids, WrB, mix=True)[0].numpy()     # donor routed expert output, weights over the n
            back = (y - bwd_in) @ bwd_W + bwd_out                              # align's bwd map (the method's formula)
            if span and name == "mapped":
                backs["donor_top%d_mapped" % n] = back[te].copy()
            block[name] = {"bwd_map": pooled(H[te], back[te]),
                           "distinct_experts": int(len(np.unique(ids)))}
            fit = align.fit_rr(y[tr], H[tr], y[va], H[va], y[te], H[te])[0]    # what the expert output carries, fitted to h
            block[name]["refit"] = {k: fit[k] for k in ("rank", "lambda", "test_r2", "test_cos", "test_rel_err")}
            print("  L%02d<-L%02d n=%d %-6s bwd map: cos %.3f relerr %.3f | refit test R2 %.3f cos %.3f relerr %.3f" % (
                a, b, n, name, block[name]["bwd_map"]["cos"], block[name]["bwd_map"]["rel_err"], fit["test_r2"],
                fit["test_cos"], fit["test_rel_err"]), flush=True)
            del y, back
        res["n%d" % n] = block
    if span:
        res["span"] = span_analysis(deqA, a, WrA, XA_te, backs, seed=a * 1000 + b)
        print("  L%02d<-L%02d span share outside host experts (mean over tokens): %s" % (
            a, b, ", ".join("%s %.3f" % (k, v["mean"]) for k, v in res["span"].items())), flush=True)
    print("  L%02d<-L%02d host drop-weakest: cos %.3f relerr %.3f | bwd zero map: cos %.3f relerr %.3f | picks match host %.3f donor %.3f" % (
        a, b, res["host_drop_weakest_pick"]["cos"], res["host_drop_weakest_pick"]["rel_err"], res["bwd_zero_map"]["cos"],
        res["bwd_zero_map"]["rel_err"], res["checks"]["host_picks_are_router_topk"], res["checks"]["donor_picks_are_router_topk"]),
        flush=True)
    return res


def resid_share(v: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Per token: the share of ||v||^2 outside the span of the rows of S [t, m, H] (least squares, float64)."""
    G = S @ np.transpose(S, (0, 2, 1))
    G += 1e-9 * np.trace(G, axis1=1, axis2=2)[:, None, None] * np.eye(S.shape[1])[None]
    c = np.linalg.solve(G, (S @ v[:, :, None]))
    r = v - (np.transpose(S, (0, 2, 1)) @ c)[..., 0]                      # v minus its least-squares combination of the rows
    return np.clip((r * r).sum(1) / np.maximum((v * v).sum(1), 1e-30), 0.0, 1.0)


def span_analysis(deqA, a: int, WrA, XA_te: np.ndarray, backs: dict, seed: int) -> dict:
    """What the donor adds: for each test token, the host's own expert outputs (top-33 by router logit, unweighted), and the
    share of each target's squared norm outside their span.  Targets: the donor's mapped-back outputs (top-1 / top-4 experts),
    the host's 33rd expert (vs span top-32) and 9th (vs span top-8) as scale, and a random direction of the donor target's norm."""
    rng = np.random.default_rng(seed)
    acc = {k: {"span8": [], "span32": []} for k in backs}
    acc["random_same_norm"] = {"span8": [], "span32": []}
    acc["host33rd_vs_top32"] = []
    acc["host9th_vs_top8"] = []
    ref = backs[sorted(backs)[0]]
    T = len(XA_te)
    for c0 in range(0, T, 256):
        xc = XA_te[c0:c0 + 256]
        ids = top_picks(WrA, xc, 33)                                           # host picks by router logit, best first
        Y = lt.moe_routed(deqA, a, xc, ids, WrA, mix=False)[0].numpy().astype(np.float64)
        for k, bk in backs.items():
            v = bk[c0:c0 + 256].astype(np.float64)
            acc[k]["span8"].append(resid_share(v, Y[:, :8]))
            acc[k]["span32"].append(resid_share(v, Y[:, :32]))
        v = ref[c0:c0 + 256].astype(np.float64)
        g = rng.standard_normal(v.shape)
        g *= np.linalg.norm(v, axis=1, keepdims=True) / np.linalg.norm(g, axis=1, keepdims=True)
        acc["random_same_norm"]["span8"].append(resid_share(g, Y[:, :8]))
        acc["random_same_norm"]["span32"].append(resid_share(g, Y[:, :32]))
        acc["host33rd_vs_top32"].append(resid_share(Y[:, 32], Y[:, :32]))
        acc["host9th_vs_top8"].append(resid_share(Y[:, 8], Y[:, :8]))
    out = {}
    for k, v in acc.items():
        if isinstance(v, dict):
            for span_name, arrs in v.items():
                x = np.concatenate(arrs)
                out["%s | %s" % (k, span_name)] = _spread(x)
        else:
            out[k] = _spread(np.concatenate(v))
    out["tokens"] = int(T)
    return out


def _spread(x: np.ndarray) -> dict:
    return {"mean": float(x.mean()), "std": float(x.std()), "p10": float(np.percentile(x, 10)),
            "p50": float(np.percentile(x, 50)), "p90": float(np.percentile(x, 90))}


def run(report_path: str, a_rtr2: str, a_gguf: str, b_rtr2: str, b_gguf: str, n_pairs: int, ntop: list, out: str,
        stride: int = 1, span: bool = False) -> dict:
    with open(report_path) as f:
        rep = json.load(f)
    os.makedirs(out, exist_ok=True)
    ha, hb = rep["a"]["H"], rep["b"]["H"]
    recA, recB = align.read_rtr2(a_rtr2, ha), align.read_rtr2(b_rtr2, hb)
    m, idxA, idxB, common = align.pair_recordings(recA, recB)
    if stride > 1:   # memory: keep every stride-th paired token (the same tokens on both sides, still split by request)
        sub = np.arange(0, len(common), stride)
        common = common[sub]
        idxA = {l: v[sub] for l, v in idxA.items()}
        idxB = {l: v[sub] for l, v in idxB.items()}
    print("paired %d common tokens from %d host requests (report split: test %d requests)" % (
        len(common), len(set((common // align.KEY).tolist())), len(rep["splits"]["test"])), flush=True)
    deqA, deqB = lt.make_deq(lt.tensor_table(a_gguf)), lt.make_deq(lt.tensor_table(b_gguf))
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
    for pair in rep["pairs"][:n_pairs]:
        print("pair host L%d <-> donor L%d (fwd test R2 %.3f, bwd %.3f)" % (pair["a_layer"], pair["b_layer"],
              pair["fwd"]["test_r2"], pair["bwd"]["test_r2"]), flush=True)
        results.append(probe_pair(pair, recA, recB, idxA, idxB, common, rep["splits"], deqA, deqB, WrA, WrB, ntop, ha, hb,
                                  span))
    out_json = {"report": report_path, "ntop": ntop, "pairs": results}
    with open(os.path.join(out, "expert_probe.json"), "w") as f:
        json.dump(out_json, f, indent=1)
    return out_json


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
    good = ok1 and ok2 and ok3 and ok4
    print("SELFTEST", "PASS" if good else "FAIL")
    return 0 if good else 1


def main(argv=None) -> int:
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
                    "span of the host's own top-8 / top-32 expert outputs (+ scales)")
    ap.add_argument("--out", default="/mnt/nvme/strata-data/qdh/expert_probe")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest(args.out)
    if not all([args.report, args.a_rtr2, args.a_gguf, args.b_rtr2, args.b_gguf]):
        ap.error("--report, --a-rtr2, --a-gguf, --b-rtr2 and --b-gguf are required (or --selftest)")
    run(args.report, args.a_rtr2, args.a_gguf, args.b_rtr2, args.b_gguf, args.pairs, args.ntop, args.out, args.stride,
        args.span)
    return 0


if __name__ == "__main__":
    sys.exit(main())
