#!/usr/bin/env python3
"""Router self-prediction, offline (QDH controller, notes sec. E-G).  Narrowed scope (coordinator, 14 Dec):

1. Next-TOKEN, same-layer prediction (d = 1) of the router's picks, held-out prompts:
     P0 repeat  - the picks of token t (no learning)
     P1 x       - ridge on the router input x_t
     P2 x+state - ridge on x_t and the decayed own-pick record s_t (s <- lam*s + onehot(picks), includes t), lam in LAMBDAS
     plus P_freq (training frequency of each expert; a constant reference, not in the brief).
2. Periodicity: share of tokens whose pick SET equals the set of some token within the previous WINDOW tokens
   (id-set equality), with a null from the same tokens in shuffled order within each prompt.
3. Surprise as a state: P1 fitted on training prompts; per held-out token t, error_t = 1 - recall@k for the picks of
   t+1.  Its distribution per layer and its mean per 100-token stretch.  On a decode trace (served picks, model B) the
   same series, out of sample for the prefill-fitted P1 (fitted on all prefill prompts).

Reused: tools/predictor/trace_reader.py (iter_records: the RTR2 prefill and RTR1/2 decode readers), tools/gguf_reader.py
(GGUFFile: shape from the GGUF header).  Written here: the decayed record, ridge (closed form), recall, periodicity; the
ridge/recall functions in tools/predictor/pred_*.py are top-level scripts with torch imports and fixed paths, so they
were read and not imported.

Held-out split: 8 prefill prompts, 4 folds of 2 test prompts (fold f tests requests 2f, 2f+1 in file order); every
prompt is a test prompt exactly once.  Ridge: standardised features, fixed ALPHA = 100 (chosen before any run, not
tuned).  Recall@k: top-k of the score vs the true top-k set (size k); recall@2k: top 2k vs the same true set, / k.
P0 names exactly k experts, so its @2k is reported equal to its @k.

Output: /mnt/nvme/strata-data/qdh/selfpred/ only (JSON per run, markdown summary).

  python3 tools/qdh/selfpred.py --selftest
  python3 tools/qdh/selfpred.py --run --tag q4 --trace .../q4_prompts.rtr2 --gguf .../trunk40.gguf [--loop .../qfn_d013_try3.rtr]
  python3 tools/qdh/selfpred.py --summarize
"""
import argparse
import glob
import json
import os
import struct
import sys
import time
from collections import Counter, deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "predictor"))
sys.path.insert(0, os.path.join(HERE, ".."))
from trace_reader import iter_records  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402

OUT_DIR = "/mnt/nvme/strata-data/qdh/selfpred"
LAMBDAS = (0.5, 0.8, 0.95, 0.99)
ALPHA = 100.0
WINDOW = 32
STRETCH = 100
D = 1
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def gguf_shape(path):
    g = GGUFFile(path)
    arch = g.metadata.get("general.architecture")
    key = lambda n: int(g.metadata[f"{arch}.{n}"])
    return dict(layers=key("block_count"), hidden=key("embedding_length"), experts=key("expert_count"), top_k=key("expert_used_count"))


def keep_layers(nl):
    return sorted({0, nl // 4, nl // 2, (3 * nl) // 4, nl - 1})


def bf16_to_f32(u):
    return (np.asarray(u, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


# ---------------------------------------------------------------- loaders
def load_prefill(path, shape, keep):
    """Per request (file order), per layer: ids int64 [n, k] and x float32 [n, H] for kept layers; rows in pos order (checked 0..n-1)."""
    H, K, NL = shape["hidden"], shape["top_k"], shape["layers"]
    per = {}
    for r in iter_records(path, want_x=True, hidden=H):
        if r["kind"] != "prefill":
            continue
        if r["k"] != K:
            sys.exit(f"{path}: record k={r['k']} but GGUF expert_used_count={K}")
        x = bf16_to_f32(r["x"]) if r["layer"] in keep else None
        per.setdefault(r["request"], {}).setdefault(r["layer"], []).append((r["pos"], r["ids"], x))
    reqs = sorted(per)
    ids = {l: [] for l in range(NL)}
    xs = {l: [] for l in keep}
    req = []
    for qi, q in enumerate(reqs):
        if sorted(per[q]) != list(range(NL)):
            sys.exit(f"request {q}: layers {sorted(per[q])} (expected all {NL})")
        n0 = None
        for l in range(NL):
            ch = per[q][l]
            pos = np.concatenate([c[0] for c in ch])
            o = np.argsort(pos, kind="stable")
            pos = pos[o]
            if not np.array_equal(pos, np.arange(len(pos))):
                sys.exit(f"request {q} layer {l}: positions are not 0..n-1 (not contiguous)")
            if n0 is None:
                n0 = len(pos)
            elif n0 != len(pos):
                sys.exit(f"request {q}: layer {l} has {len(pos)} rows, layer 0 has {n0}")
            ids[l].append(np.concatenate([c[1] for c in ch])[o].astype(np.int64))
            if l in keep:
                xs[l].append(np.concatenate([c[2] for c in ch])[o])
        req.append(np.full(n0, qi, np.int64))
    data = dict(ids={l: np.concatenate(ids[l]) for l in range(NL)}, req=np.concatenate(req), x={l: np.concatenate(xs[l]) for l in keep},
                requests=reqs)
    return data


def load_decode(path, shape, keep):
    """Decode trace (RTR1/RTR2 decode records): per layer, rows in (step, pos) file order = the served token sequence of that layer.
    A window of nt rows is one step; its rows are consecutive tokens.  Returns ids, x (kept layers), step."""
    H, K, NL = shape["hidden"], shape["top_k"], shape["layers"]
    ids = {l: [] for l in range(NL)}
    xs = {l: [] for l in keep}
    steps = {l: [] for l in range(NL)}
    for r in iter_records(path, want_x=True, hidden=H):
        if r["kind"] != "decode":
            continue
        if r["k"] != K:
            sys.exit(f"{path}: decode k={r['k']} but GGUF expert_used_count={K}")
        ids[r["layer"]].append(r["ids"].astype(np.int64))
        steps[r["layer"]].append(np.full(r["n_tok"], r["step"], np.int64))
        if r["layer"] in keep:
            xs[r["layer"]].append(bf16_to_f32(r["x"]))
    return dict(ids={l: np.concatenate(ids[l]) for l in range(NL) if ids[l]},
                x={l: np.concatenate(xs[l]) for l in keep if xs[l]},
                step={l: np.concatenate(steps[l]) for l in range(NL) if steps[l]})


def check_chain(path, H, K):
    """True when the records tile the file exactly for width H (the trace does not store H)."""
    buf = np.memmap(path, dtype=np.uint8, mode="r")
    size, off = len(buf), 4
    while off + 8 <= size:
        step, layer, nt, k = struct.unpack_from("<IHBB", buf, off)
        if layer == 0xFFFF:
            off += 8 + nt * 4
        elif layer == 0xFFFE:
            off += 12
        elif layer == 0xFFFD:
            _m, _l, nn, kk, _ = struct.unpack_from("<HHHBB", buf, off + 4)
            off += 12 + nn * (8 + 2 * H + 2 * kk)
        else:
            off += 8 + nt * (2 * H + 2 * k)
    return off == size


# ---------------------------------------------------------------- features and models
def decayed_states(ids, req, E, lambdas):
    """s[i, j, :] = lam_j * s[i-1] + onehot(ids[i]) within a request (reset at a request change). Shape [N, L, E] float32."""
    N, L = len(ids), len(lambdas)
    lam = np.asarray(lambdas, np.float32)[:, None]
    out = np.empty((N, L, E), np.float32)
    cur = np.zeros((L, E), np.float32)
    for i in range(N):
        if i == 0 or req[i] != req[i - 1]:
            cur[:] = 0.0
        cur *= lam
        cur[:, ids[i]] += 1.0
        out[i] = cur
    return out


def targets(ids, req, d, E):
    """Row i is valid when token i+d is in the same request; Y[i] = multi-hot of the picks of i+d."""
    N = len(ids)
    valid = np.zeros(N, bool)
    valid[:N - d] = req[d:] == req[:N - d]
    Y = np.zeros((N, E), np.float32)
    idx = np.nonzero(valid)[0]
    Y[idx[:, None], ids[idx + d]] = 1.0
    return valid, Y


def fit_predict(Ztr, Ytr, Zte):
    mu = Ztr.mean(0)
    sd = Ztr.std(0)
    sd = np.where(sd < 1e-6, 1.0, sd).astype(np.float32)
    A = (Ztr - mu) / sd
    ym = Ytr.mean(0)
    G = (A.T @ A).astype(np.float64)
    G[np.diag_indices_from(G)] += ALPHA
    B = np.linalg.solve(G, (A.T @ (Ytr - ym)).astype(np.float64)).astype(np.float32)
    return ((Zte - mu) / sd) @ B + ym


def recall_rows(S, Yt, k):
    """Per-row recall@k and recall@2k of the top-k / top-2k of S against the true multi-hot Yt (true set size k)."""
    order = np.argsort(-S, axis=1, kind="stable")[:, :2 * k]
    rows = np.arange(len(S))[:, None]
    hk = Yt[rows, order[:, :k]].sum(1) / k
    h2k = Yt[rows, order].sum(1) / k
    return hk, h2k


def folds_of(req):
    reqs = sorted(set(req.tolist()))
    if len(reqs) % 2:
        sys.exit("need an even number of prompts for 2-prompt folds")
    return [reqs[i:i + 2] for i in range(0, len(reqs), 2)]


def run_layer(X, ids, req, E, K, lambdas, own, d=D):
    """Out-of-fold per-row hits for every predictor at lead d.  Returns {name: dict(hk, h2k, req, lam)} over all valid rows, and the fold sizes."""
    valid, Y = targets(ids, req, d, E)
    res, fold_sizes = {}, []

    def add(name, rows, hk, h2k, lam=None):
        r = res.setdefault(name, dict(hk=[], h2k=[], req=[], rows=[], lam=lam))
        r["hk"].append(hk)
        r["h2k"].append(h2k)
        r["req"].append(req[rows])
        r["rows"].append(rows)

    for test_reqs in folds_of(req):
        te_mask = valid & np.isin(req, test_reqs)
        tr_mask = valid & ~np.isin(req, test_reqs)
        ti, te = np.nonzero(tr_mask)[0], np.nonzero(te_mask)[0]
        fold_sizes.append(dict(test_reqs=[int(q) for q in test_reqs], n_train=int(len(ti)), n_test=int(len(te))))
        Yte = Y[te]
        # P0 repeat: the picks of token t
        S0 = np.zeros((len(te), E), np.float32)
        S0[np.arange(len(te))[:, None], ids[te]] = 1.0
        hk, _ = recall_rows(S0, Yte, K)
        add("P0 repeat", te, hk, hk)
        # P_freq: training frequency
        Sf = np.broadcast_to(Y[ti].mean(0), (len(te), E))
        hk, h2k = recall_rows(Sf, Yte, K)
        add("P_freq", te, hk, h2k)
        # P1: x only
        S1 = fit_predict(X[ti], Y[ti], X[te])
        hk, h2k = recall_rows(S1, Yte, K)
        add("P1 x", te, hk, h2k)
        # P2: x + own decayed pick record, one fit per lambda
        for j, lam in enumerate(lambdas):
            Ztr = np.hstack([X[ti], own[ti, j]])
            Zte = np.hstack([X[te], own[te, j]])
            S2 = fit_predict(Ztr, Y[ti], Zte)
            hk, h2k = recall_rows(S2, Yte, K)
            add(f"P2 x+state lam={lam}", te, hk, h2k, lam)
    out = {}
    for name, r in res.items():
        rows = np.concatenate(r["rows"])
        out[name] = dict(hk=np.concatenate(r["hk"]), h2k=np.concatenate(r["h2k"]), req=np.concatenate(r["req"]), rows=rows, lam=r["lam"])
    return out, fold_sizes


def summarize_layer(out, fold_sizes, nreq):
    summ = {}
    for name, r in out.items():
        per_k = [float(r["hk"][r["req"] == q].mean()) for q in range(nreq)]
        per_2k = [float(r["h2k"][r["req"] == q].mean()) for q in range(nreq)]
        summ[name] = dict(recall_k=float(r["hk"].mean()), recall_2k=float(r["h2k"].mean()), per_prompt_k=per_k, per_prompt_2k=per_2k,
                          n_test=int(len(r["hk"])), lam=r["lam"])
    summ["_folds"] = fold_sizes
    return summ


def periodic_share(ids, req, window=WINDOW):
    """Share of tokens (over all requests) whose sorted pick set equals a pick set among the previous `window` tokens of the same request."""
    hits = total = 0
    for q in np.unique(req):
        rows = ids[req == q]
        win = deque()
        cnt = Counter()
        for row in rows:
            key = tuple(sorted(row.tolist()))
            hits += cnt[key] > 0
            total += 1
            win.append(key)
            cnt[key] += 1
            if len(win) > window:
                cnt[win.popleft()] -= 1
    return hits / max(total, 1), total


def periodicity(ids, req, rng_seed=0):
    share, n = periodic_share(ids, req)
    rng = np.random.default_rng(rng_seed)
    shuf = ids.copy()
    for q in np.unique(req):
        idx = np.nonzero(req == q)[0]
        shuf[idx] = ids[rng.permutation(idx)]
    null, _ = periodic_share(shuf, req)
    return dict(share=share, null_shuffled=null, tokens=n)


def stretch_means(series, req, n=STRETCH):
    """Mean of series over consecutive n-token stretches within each request (last partial stretch kept)."""
    out = []
    for q in np.unique(req):
        s = series[req == q]
        out.append([float(s[i:i + n].mean()) for i in range(0, len(s), n)])
    return out


def pct(a, qs=(10, 50, 90)):
    a = np.asarray(a, float)
    return {f"p{q}": float(np.percentile(a, q)) for q in qs}


# ---------------------------------------------------------------- driver
def run(args):
    shape = gguf_shape(args.gguf)
    H, K, E, NL = shape["hidden"], shape["top_k"], shape["experts"], shape["layers"]
    log(f"shape from GGUF {args.gguf}: layers {NL} hidden {H} experts {E} top-k {K}")
    if not check_chain(args.trace, H, K):
        sys.exit(f"{args.trace}: records do not tile the file for hidden={H}")
    log("record chain tiles the file for this width")
    keep = keep_layers(NL)
    log("layers kept", keep)
    data = load_prefill(args.trace, shape, set(keep))
    ids_all, req = data["ids"], data["req"]
    log(f"prefill: {len(data['requests'])} prompts, {len(req)} tokens, per-layer rows {len(req)}")
    result = dict(tag=args.tag, trace=args.trace, gguf=args.gguf, shape=shape, layers_kept=keep, lambdas=list(LAMBDAS), alpha=ALPHA,
                  window=WINDOW, lead=D, requests=[int(q) for q in data["requests"]], n_tokens=int(len(req)), layers={},
                  periodicity={}, surprise={}, loop={})
    for l in range(NL):
        p = periodicity(ids_all[l], req)
        result["periodicity"][str(l)] = p
    log("periodicity done for all layers")
    for l in keep:
        X = data["x"][l]
        own = decayed_states(ids_all[l], req, E, LAMBDAS)
        out, fsz = run_layer(X, ids_all[l], req, E, K, LAMBDAS, own)
        summ = summarize_layer(out, fsz, len(data["requests"]))
        result["layers"][str(l)] = summ
        result["surprise"][str(l)] = dict(
            err_p1_pct=pct(1.0 - out["P1 x"]["hk"]),
            stretch_mean_err_p1=stretch_means(1.0 - out["P1 x"]["hk"], out["P1 x"]["req"]))
        log(f"layer {l}: P0 {summ['P0 repeat']['recall_k']:.3f} P1 {summ['P1 x']['recall_k']:.3f} "
            + " ".join(f"P2[{lam}] {summ[f'P2 x+state lam={lam}']['recall_k']:.3f}" for lam in LAMBDAS))
    if args.loop:
        lp = load_decode(args.loop, shape, set(keep))
        for l in keep:
            if l not in lp["x"]:
                continue
            # P1 fitted on all prefill prompts of this layer, applied to the served decode tokens of the loop trace
            valid, Y = targets(ids_all[l], req, D, E)
            tr = np.nonzero(valid)[0]
            Xl = lp["x"][l]
            Lids = lp["ids"][l]
            Lreq = np.zeros(len(Lids), np.int64)
            Lvalid, LY = targets(Lids, Lreq, D, E)
            model_S = fit_predict(data["x"][l][tr], Y[tr], Xl[Lvalid])
            hk, h2k = recall_rows(model_S, LY[Lvalid], K)
            result["loop"][str(l)] = dict(n_tokens=int(len(Lids)), recall_k=float(hk.mean()), recall_2k=float(h2k.mean()),
                                          stretch_recall_p1=[float(v) for v in
                                                             [hk[i:i + STRETCH].mean() for i in range(0, len(hk), STRETCH)]])
            log(f"loop layer {l}: {len(Lids)} tokens, P1 recall@k {hk.mean():.3f}")
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"selfpred-{args.tag}.json")
    with open(path, "w") as f:
        json.dump(result, f, indent=1)
    log("wrote", path)


def selftest():
    """Planted state dependence must be found (P2 beats P1); the same data without it must not (gain ~ 0)."""
    rng = np.random.default_rng(1)
    NREQ, LEN, H, E, K = 8, 400, 24, 32, 4
    rho = 0.0    # iid inputs: an autocorrelated x would let the state stand in for the input history (checked: that gave a false gain)

    def make(planted):
        X, ids, req = [], [], []
        W = rng.standard_normal((E, H)) / np.sqrt(H)
        for q in range(NREQ):
            x = rng.standard_normal(H)
            g = np.zeros(E)
            for t in range(LEN):
                x = rho * x + np.sqrt(1 - rho * rho) * rng.standard_normal(H) if rho else rng.standard_normal(H)
                score = W @ x + (1.5 * g if planted else 0.0)
                pick = np.argsort(-score)[:K]
                g = 0.8 * g
                g[pick] += 1.0
                X.append(x.copy()); ids.append(pick); req.append(q)
        return (np.asarray(X, np.float32), np.asarray(ids, np.int64), np.asarray(req, np.int64))

    gains = {}
    for planted in (True, False):
        X, ids, req = make(planted)
        own = decayed_states(ids, req, E, LAMBDAS)
        out, _ = run_layer(X, ids, req, E, K, LAMBDAS, own, d=1)
        base = out["P1 x"]["hk"].mean()
        g = {lam: float(out[f"P2 x+state lam={lam}"]["hk"].mean() - base) for lam in LAMBDAS}
        gains[planted] = g
        p0 = out["P0 repeat"]["hk"].mean()
        print(f"planted={planted}: P0 {p0:.3f} P1 {base:.3f} P2 gains by lambda {({k: round(v, 3) for k, v in g.items()})}")
    ok_planted = max(gains[True].values()) >= 0.05
    ok_absent = max(abs(v) for v in gains[False].values()) <= 0.02
    # periodicity: planted repeats must show, i.i.d. random picks must sit near the shuffled null
    rep = np.tile(np.arange(K), (200, 1))
    rep[::2] = rng.integers(0, E, (100, K))
    p_rep = periodicity(np.sort(rep, 1), np.zeros(200, np.int64))
    iid = np.sort(np.stack([rng.permutation(E)[:K] for _ in range(400)]), 1)
    p_iid = periodicity(iid, np.zeros(400, np.int64))
    ok_per = p_rep["share"] > 0.3 and p_iid["share"] < 0.02
    print(f"periodicity: planted-repeat share {p_rep['share']:.3f}, iid share {p_iid['share']:.3f} (null {p_iid['null_shuffled']:.3f})")
    ok = ok_planted and ok_absent and ok_per
    print("SELFTEST", "PASS" if ok else "FAIL", f"(planted gain found: {ok_planted}, absent gain not found: {ok_absent}, periodicity: {ok_per})")
    return ok


def summarize():
    rows = []
    for p in sorted(glob.glob(os.path.join(OUT_DIR, "selfpred-*.json"))):
        r = json.load(open(p))
        rows.append((p, r))
    lines = ["# Router self-prediction, narrowed (14 Dec)", ""]
    for p, r in rows:
        lines.append(f"## {r['tag']}  (layers {r['layers_kept']}, lead d={r['lead']}, alpha={r['alpha']}, {len(r['requests'])} prompts, {r['n_tokens']} tokens)")
        lines.append("")
        lines.append("| layer | train / test rows (fold 1) | P0 repeat k | P_freq k | P1 x k | P2 lam 0.5 / 0.8 / 0.95 / 0.99 (k) | P1 x 2k | P2 2k 0.5 / 0.8 / 0.95 / 0.99 |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for l in r["layers_kept"]:
            s = r["layers"][str(l)]
            f = s["_folds"][0]
            p2k = [s[f"P2 x+state lam={lam}"]["recall_k"] for lam in r["lambdas"]]
            p2_2k = [s[f"P2 x+state lam={lam}"]["recall_2k"] for lam in r["lambdas"]]
            lines.append(f"| {l} | {f['n_train']} / {f['n_test']} | {s['P0 repeat']['recall_k']:.3f} | {s['P_freq']['recall_k']:.3f} | "
                         f"{s['P1 x']['recall_k']:.3f} | " + " / ".join(f"{v:.3f}" for v in p2k) + f" | {s['P1 x']['recall_2k']:.3f} | "
                         + " / ".join(f"{v:.3f}" for v in p2_2k) + " |")
        lines.append("")
        lines.append("Periodicity (share of tokens whose pick set repeats one in the previous 32; shuffled-order null):")
        lines.append("")
        lines.append("| layer | share | null | tokens |")
        lines.append("|---|---|---|---|")
        for l in range(r["shape"]["layers"]):
            pp = r["periodicity"][str(l)]
            lines.append(f"| {l} | {pp['share']:.4f} | {pp['null_shuffled']:.4f} | {pp['tokens']} |")
        lines.append("")
        if r.get("loop"):
            lines.append("Loop trace (served picks, P1 fitted on prefill prompts): see the JSON, key `loop`.")
            lines.append("")
    path = os.path.join(OUT_DIR, "selfpred-summary.md")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--tag")
    ap.add_argument("--trace")
    ap.add_argument("--gguf")
    ap.add_argument("--loop", help="decode trace of the same model (served picks) for the surprise series")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if args.summarize:
        return summarize()
    if args.run:
        if not (args.tag and args.trace and args.gguf):
            sys.exit("--run needs --tag --trace --gguf")
        return run(args)
    ap.print_help()


if __name__ == "__main__":
    main()
