#!/usr/bin/env python3
"""Forward-only check and training backstop for a router gradient, with the ENGINE's own scorer as the loss (numpy only, no torch).

The loss is the engine's teacher-forced negative log-likelihood (NLL) of the target tokens: `quant_quality.py run` writes one
STRATA_LOGPOS line per position (pos, target id, logp(target), ...; natural log), and `nll` below sums the -logp of the rows
that the gradient's 20 prefill chunks cover (chunk rows R, targets R-1: positions 0..R-2 of that text).  The prompt mode
(`quant_quality.py prompt`) writes one full-vocabulary logit row per request, so it cannot give per-position targets.

The perturbation is the side file of STRATA_ROUTER_DELTA (tools/qdh/router_delta.py, format RDL1): one rank-1 term per layer,
W' = W + alpha * b w^T, realised by the engine as bf16(W + alpha b w^T) (one rounding, f32 sum; the same rule as stage_a.py
realised_router).  The predicted change of a realised delta is sum(G * dW), with G = sum over chunks of dz^T X (stage_a's dW.npy).

Commands (none calls the engine; the job script runs the engine and passes the numbers in)
  fd_engine.py plan --chunks C.npz --gguf G --layer L --n-layers NL --identity 0x... --out DIR
                    (--dW dW.npy --expert E) [--random K --seed S] [--alphas 1e-2 -1e-2 ...]
      Finite-difference delta files: the analytic direction (b = e_E, w = dW[E]/|dW[E]|) and/or K random rank-1 directions
      (b, w unit norm, from --seed).  Writes DIR/delta_<name>_<alpha>.bin and DIR/plan.json (predicted change per file).
  fd_engine.py plan --init-state S.npz --dW dW.npy --expert E --layer L --n-layers NL --identity 0x... --n-expert NE
      Writes the SPSA start state: b = e_E, w = unit analytic direction (a zero start is a saddle for a rank-1 product).
  fd_engine.py plan --chunks C.npz --gguf G --state S.npz --probes K --c C --seed S --out DIR
      SPSA probes around the state: K Rademacher pairs (u_b, u_w); files probe_<k>_{+,-}.bin hold the rank-1 term
      (b +- c u_b)(w +- c u_w)^T (alpha 1).  Writes DIR/probes.npz (u_b, u_w, c) and DIR/probes.json.
  fd_engine.py table --plan DIR/plan.json --nll MAP.json [--base NLL0]
      measured change L(+-) - L0 against the predicted change, the ratio, and the odd / even parts per |alpha|:
      slope (L+ - L-)/2 and curvature (L+ + L- - 2 L0)/2.
  fd_engine.py spsa --state S.npz --probes DIR/probes.npz --nll MAP.json --lr LR --out DIR [--base NLL0]
      g_hat = mean_k (L_k+ - L_k-)/(2c) u_k; the next iterate theta - lr g_hat is written as DIR/delta_next.bin (alpha 1) and
      DIR/state_next.npz.  MAP.json maps a file basename to its NLL (probe files: probe_<k>_+.bin / probe_<k>_-.bin).
  fd_engine.py nll --run RUN.tsv --key NAME --into MAP.json [--rows 255,511,767,999]
      the NLL of the gradient's chunks from a `run` output: for each segment of RUN.tsv.seg.json, the sum over positions
      0..R-2 of -logp, for R in --rows (the prefill chunk rows of each prompt length); the 20 totals go to the map under NAME
      (the sum over all 20) and NAME#chunks (the list).

numpy only.  Tests: tools/router_grad/test_fd_engine.py (mock evaluator, no engine).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

_TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_TOOLS, "qdh"))
import router_delta  # noqa: E402  (tools/qdh/router_delta.py: the RDL1 writer and reader the engine reads)

ROWS_DEFAULT = (255, 511, 767, 999)     # prefill chunk rows of prompts 256 / 512 / 768 / 1000 tokens (stage_a losses.json)


# ----------------------------------------------------------------------------------------------- the realised delta
def f32_to_bf16_rne(x: np.ndarray) -> np.ndarray:
    """round-to-nearest-even to bf16, returned as float32 (as stage_a.py f32_to_bf16_rne)"""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    r = ((u >> 16) & 1) + 0x7FFF
    return ((u + r) & 0xFFFF0000).astype(np.uint32).view(np.float32)


def realised_router(W: np.ndarray, alpha: float, b: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The router as the engine holds it after STRATA_ROUTER_DELTA: bf16(W + (alpha b_e) w_j), f32 sum, one rounding (as stage_a)."""
    ab = (np.float32(alpha) * np.asarray(b, np.float32))[:, None]
    s = np.asarray(W, np.float32) + ab * np.asarray(w, np.float32)[None, :]
    return f32_to_bf16_rne(s)


def realised_dW(W: np.ndarray, alpha: float, b: np.ndarray, w: np.ndarray) -> np.ndarray:
    return realised_router(W, alpha, b, w).astype(np.float64) - np.asarray(W, np.float32).astype(np.float64)


def predicted_change(G: np.ndarray, dW: np.ndarray) -> float:
    """sum_{e,d} G[e,d] dW[e,d] with G = sum over chunks of dz^T X (the first-order change of the summed loss)"""
    return float((np.asarray(G, np.float64) * np.asarray(dW, np.float64)).sum())


def gradient_matrix(chunks: dict) -> np.ndarray:
    """G = sum over chunks of dz^T X (float64, [NE, N]); chunks maps index -> (dz [n, NE], X [n, N])"""
    G = None
    for dz, X in chunks.values():
        m = np.asarray(dz, np.float64).T @ np.asarray(X, np.float64)
        G = m if G is None else G + m
    if G is None:
        raise ValueError("no chunks")
    return G


def load_chunks(path: str) -> dict:
    """stage_a grad output (chunks.npz): index -> (dz, X); refuses a chunk with rows that have no router input x"""
    d = np.load(path)
    idx = sorted({int(k.split("_")[0]) for k in d.files})
    out = {}
    for i in idx:
        if not bool(d["%d_hasx" % i].all()):
            raise SystemExit("chunk %d: rows without router input x (stage_a needs STRATA_ROUTER_TRACE_PREFILL_EVERY=1)" % i)
        out[i] = (d["%d_dz" % i], d["%d_x" % i])
    return out


def load_router(gguf: str, layer: int) -> np.ndarray:
    """blk.<layer>.ffn_gate_inp.weight as (NE, N) float32, bf16-rounded (the engine holds routers as bf16)"""
    import gguf as gg
    t = {x.name: x for x in gg.GGUFReader(gguf).tensors}
    name = "blk.%d.ffn_gate_inp.weight" % layer
    if name not in t:
        raise SystemExit("%s is missing" % name)
    x = t[name]
    if x.tensor_type == gg.GGMLQuantizationType.F32:
        w = np.asarray(x.data, np.float32).reshape(tuple(int(v) for v in x.shape[::-1]))
    elif x.tensor_type == gg.GGMLQuantizationType.F16:
        w = np.asarray(x.data).view(np.float16).astype(np.float32).reshape(tuple(int(v) for v in x.shape[::-1]))
    else:
        w = gg.quants.dequantize(np.asarray(x.data), x.tensor_type).astype(np.float32)
    return f32_to_bf16_rne(w)


# ----------------------------------------------------------------------------------------------- directions
def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n == 0.0:
        raise ValueError("zero vector has no direction")
    return v / n


def analytic_direction(dW: np.ndarray, expert: int, n_expert: int):
    """b = e_expert, w = the gradient row of that expert, unit norm (as stage_a plan)"""
    b = np.zeros(n_expert, np.float64)
    b[expert] = 1.0
    return b, unit(np.asarray(dW[expert], np.float64))


def random_directions(n_expert: int, n_embd: int, k: int, seed: int) -> list:
    """K random rank-1 directions (b, w), each unit norm, from one fixed seed"""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(k):
        b = unit(rng.standard_normal(n_expert))
        w = unit(rng.standard_normal(n_embd))
        out.append((b, w))
    return out


# ----------------------------------------------------------------------------------------------- plan (finite differences)
def plan_fd(W: np.ndarray, G: np.ndarray, directions: list, alphas: list, layer: int, n_layers: int, identity: int, out: str) -> list:
    """one delta file per (direction, alpha): the file, the realised dW, the predicted change of the realised delta"""
    NE, N = W.shape
    os.makedirs(out, exist_ok=True)
    rows = []
    for name, (b, w) in directions:
        for a in alphas:
            dW = realised_dW(W, a, b, w)
            path = os.path.join(out, "delta_%s_%+.0e.bin" % (name, a))
            router_delta.write(path, identity, n_layers, NE, N, {layer: (float(a), list(map(float, b)), list(map(float, w)))})
            pred = predicted_change(G, dW)
            term = (np.float32(a) * np.asarray(b, np.float32))[:, None] * np.asarray(w, np.float32)[None, :]
            rows.append(dict(name=name, alpha=float(a), side_file=os.path.basename(path), predicted_loss_change=pred,
                             predicted_slope=pred / a, max_abs_realised_dW=float(np.abs(dW).max()),
                             entries_lost_to_bf16=int(((term != 0) & (dW == 0)).sum())))
    with open(os.path.join(out, "plan.json"), "w") as f:
        json.dump(dict(layer=layer, identity=identity, n_layers=n_layers, rows=rows), f, indent=1)
    return rows


# ----------------------------------------------------------------------------------------------- SPSA state and probes
def write_state(path: str, b, w, layer: int, n_layers: int, identity: int, step: int = 0, base_history=()) -> None:
    np.savez(path, b=np.asarray(b, np.float64), w=np.asarray(w, np.float64), layer=np.int64(layer),
             n_layers=np.int64(n_layers), identity=np.int64(identity), step=np.int64(step),
             base_history=np.asarray(list(base_history), np.float64))


def read_state(path: str) -> dict:
    d = np.load(path)
    return dict(b=d["b"], w=d["w"], layer=int(d["layer"]), n_layers=int(d["n_layers"]), identity=int(d["identity"]),
                step=int(d["step"]), base_history=list(d["base_history"]))


def probe_files(state: dict, ub: np.ndarray, uw: np.ndarray, c: float, out: str) -> dict:
    """the +-c probes around the state: files probe_<k>_+.bin / probe_<k>_-.bin (alpha 1, b + s c ub, w + s c uw)"""
    os.makedirs(out, exist_ok=True)
    NE, N = state["b"].shape[0], state["w"].shape[0]
    names = {}
    for k in range(ub.shape[0]):
        for s, tag in ((+1.0, "+"), (-1.0, "-")):
            path = os.path.join(out, "probe_%02d_%s.bin" % (k, tag))
            router_delta.write(path, state["identity"], state["n_layers"], NE, N,
                               {state["layer"]: (1.0, list(state["b"] + s * c * ub[k]), list(state["w"] + s * c * uw[k]))})
            names["%02d%s" % (k, tag)] = os.path.basename(path)
    return names


def spsa_gradient(ub: np.ndarray, uw: np.ndarray, c: float, losses: list) -> tuple:
    """losses: list of (L+, L-) per probe k.  g_hat in (b, w) space = mean_k (L+ - L-)/(2c) (u_b, u_w)."""
    gb = np.zeros(ub.shape[1], np.float64)
    gw = np.zeros(uw.shape[1], np.float64)
    for k, (lp, lm) in enumerate(losses):
        s = (lp - lm) / (2.0 * c)
        gb += s * ub[k]
        gw += s * uw[k]
    return gb / len(losses), gw / len(losses)


def spsa_step(state: dict, ub, uw, c: float, losses: list, lr: float, out: str, base: float | None = None) -> dict:
    """one SPSA step: the next iterate theta - lr g_hat, written as the next delta file (alpha 1) and the next state"""
    gb, gw = spsa_gradient(ub, uw, c, losses)
    NE, N = state["b"].shape[0], state["w"].shape[0]
    b2 = state["b"] - lr * gb
    w2 = state["w"] - lr * gw
    os.makedirs(out, exist_ok=True)
    delta = os.path.join(out, "delta_next.bin")
    router_delta.write(delta, state["identity"], state["n_layers"], NE, N, {state["layer"]: (1.0, list(b2), list(w2))})
    hist = list(state["base_history"]) + ([float(base)] if base is not None else [])
    write_state(os.path.join(out, "state_next.npz"), b2, w2, state["layer"], state["n_layers"], state["identity"],
                step=state["step"] + 1, base_history=hist)
    info = dict(step=state["step"] + 1, lr=lr, c=c, probes=len(losses), base=base, g_norm=float(np.sqrt((gb ** 2).sum() + (gw ** 2).sum())),
                theta_norm_b=float(np.linalg.norm(b2)), theta_norm_w=float(np.linalg.norm(w2)), delta=delta)
    with open(os.path.join(out, "spsa.json"), "w") as f:
        json.dump(info, f, indent=1)
    return info


# ----------------------------------------------------------------------------------------------- table
def table_rows(plan_rows: list, nll: dict, base: float) -> list:
    """per |alpha|: measured and predicted change for each sign, ratio, slope and curvature (odd and even parts)"""
    by = {}
    for r in plan_rows:
        key = (r["name"], round(abs(r["alpha"]), 12))
        by.setdefault(key, {})[1 if r["alpha"] > 0 else -1] = r
    out = []
    for (name, h), pair in sorted(by.items(), key=lambda kv: (kv[0][0], -kv[0][1])):
        if 1 not in pair or -1 not in pair:
            continue
        rp, rm = pair[1], pair[-1]
        if rp["side_file"] not in nll or rm["side_file"] not in nll:
            continue
        lp, lm = nll[rp["side_file"]] - base, nll[rm["side_file"]] - base
        pp, pm = rp["predicted_loss_change"], rm["predicted_loss_change"]
        out.append(dict(name=name, alpha=h, measured_plus=lp, measured_minus=lm, predicted_plus=pp, predicted_minus=pm,
                        ratio_plus=lp / pp if pp else float("nan"), ratio_minus=lm / pm if pm else float("nan"),
                        slope=(lp - lm) / 2.0, predicted_slope=(pp - pm) / 2.0,
                        slope_ratio=((lp - lm) / 2.0) / ((pp - pm) / 2.0) if (pp - pm) else float("nan"),
                        curvature=(lp + lm) / 2.0, predicted_curvature=(pp + pm) / 2.0,
                        curvature_offset=(lp + lm) / 2.0 - (pp + pm) / 2.0))
    return out


def print_table(rows: list) -> None:
    print("%-10s %8s %12s %12s %12s %12s %8s %8s %12s %12s %8s %12s %12s %12s" % (
        "name", "|alpha|", "meas +", "meas -", "pred +", "pred -", "ratio+", "ratio-", "slope", "pred slope", "s-ratio",
        "curvature", "pred curv", "curv offset"))
    for r in rows:
        print("%-10s %8.1e %12.4f %12.4f %12.4f %12.4f %8.3f %8.3f %12.4f %12.4f %8.3f %12.4f %12.4f %12.4f" % (
            r["name"], r["alpha"], r["measured_plus"], r["measured_minus"], r["predicted_plus"], r["predicted_minus"],
            r["ratio_plus"], r["ratio_minus"], r["slope"], r["predicted_slope"], r["slope_ratio"], r["curvature"],
            r["predicted_curvature"], r["curvature_offset"]))


# ----------------------------------------------------------------------------------------------- nll from a run output
def run_nll(run_tsv: str, rows=ROWS_DEFAULT) -> dict:
    """the NLL of the gradient's chunks from a `run` output (quant_quality.py run): per segment (RUN.tsv.seg.json order) and
    per prompt length R, the sum over positions 0..R-2 of -logp(target) (column 2).  Chunk order = segment, then length."""
    with open(run_tsv + ".seg.json") as f:
        segs = json.load(f)["segments"]
    with open(run_tsv) as f:
        lines = f.read().splitlines()
    chunks, names = [], []
    for s in segs:
        logp = {}
        for line in lines[s["first_line"]:s["end_line"]]:
            fld = line.split("\t")
            if len(fld) < 3:
                continue
            logp[int(fld[0])] = float(fld[2])
        for R in rows:
            need = range(0, R - 1)
            miss = [p for p in need if p not in logp]
            if miss:
                raise SystemExit("%s: segment %s has no position %d (of %d)" % (run_tsv, s["name"], miss[0], R - 2))
            chunks.append(-sum(logp[p] for p in need))
            names.append("%s:%d" % (s["name"], R))
    return dict(total=float(sum(chunks)), chunks=chunks, names=names)


def update_map(path: str, key: str, value) -> None:
    m = {}
    if os.path.exists(path):
        with open(path) as f:
            m = json.load(f)
    m[key] = value
    with open(path, "w") as f:
        json.dump(m, f, indent=1)


# ----------------------------------------------------------------------------------------------- commands
def cmd_plan(a) -> int:
    if a.init_state:
        dW = np.load(a.dW)
        b, w = analytic_direction(dW, a.expert, a.n_expert)
        write_state(a.init_state, b, w, a.layer, a.n_layers, a.identity)
        print("wrote state %s (b = e_%d, w = unit analytic direction)" % (a.init_state, a.expert))
        return 0
    W = load_router(a.gguf, a.layer)
    NE, N = W.shape
    chunks = load_chunks(a.chunks)
    G = gradient_matrix(chunks)
    if a.state:
        st = read_state(a.state)
        rng = np.random.default_rng(a.seed)
        ub = rng.choice(np.array([-1.0, 1.0]), size=(a.probes, NE))
        uw = rng.choice(np.array([-1.0, 1.0]), size=(a.probes, N))
        os.makedirs(a.out, exist_ok=True)
        np.savez(os.path.join(a.out, "probes.npz"), ub=ub, uw=uw, c=np.float64(a.c))
        names = probe_files(st, ub, uw, a.c, a.out)
        with open(os.path.join(a.out, "probes.json"), "w") as f:
            json.dump(dict(c=a.c, step=st["step"], probes=a.probes, seed=a.seed, files=names), f, indent=1)
        print("wrote %d probe pairs around state step %d in %s" % (a.probes, st["step"], a.out))
        return 0
    directions = []
    if a.dW:
        if a.expert is None:
            raise SystemExit("--dW needs --expert")
        directions.append(("analytic", analytic_direction(np.load(a.dW), a.expert, NE)))
    if a.random:
        for k, dirn in enumerate(random_directions(NE, N, a.random, a.seed)):
            directions.append(("rand%d" % k, dirn))
    if not directions:
        raise SystemExit("give --dW/--expert and/or --random K")
    rows = plan_fd(W, G, directions, [float(x) for x in a.alphas.split(",")], a.layer, a.n_layers, a.identity, a.out)
    for r in rows:
        print(json.dumps(r))
    return 0


def cmd_table(a) -> int:
    with open(a.plan) as f:
        plan = json.load(f)
    with open(a.nll) as f:
        nll = json.load(f)
    base = a.base if a.base is not None else nll["base"]
    rows = table_rows(plan["rows"], nll, base)
    print("base NLL %.6f" % base)
    print_table(rows)
    return 0


def cmd_spsa(a) -> int:
    st = read_state(a.state)
    p = np.load(a.probes)
    with open(a.nll) as f:
        nll = json.load(f)
    ub, uw, c = p["ub"], p["uw"], float(p["c"])
    losses = [(nll["probe_%02d_+.bin" % k], nll["probe_%02d_-.bin" % k]) for k in range(ub.shape[0])]
    info = spsa_step(st, ub, uw, c, losses, a.lr, a.out, base=a.base if a.base is not None else nll.get("base"))
    print(json.dumps(info))
    return 0


def cmd_nll(a) -> int:
    rows = tuple(int(x) for x in a.rows.split(",")) if a.rows else ROWS_DEFAULT
    r = run_nll(a.run, rows)
    update_map(a.into, a.key, r["total"])
    update_map(a.into, a.key + "#chunks", r["chunks"])
    for n, v in zip(r["names"], r["chunks"]):
        print("%s %.4f" % (n, v))
    print("total %.6f -> %s[%s]" % (r["total"], a.into, a.key))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("plan")
    p.add_argument("--chunks")
    p.add_argument("--gguf")
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--n-layers", type=int, required=True)
    p.add_argument("--identity", type=lambda s: int(s, 0), required=True)
    p.add_argument("--out")
    p.add_argument("--dW")
    p.add_argument("--expert", type=int)
    p.add_argument("--random", type=int, default=0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--alphas", default="1e-2,-1e-2,3e-3,-3e-3,1e-3,-1e-3", help="comma-separated (a leading minus is an option otherwise)")
    p.add_argument("--state")
    p.add_argument("--probes", type=int, default=0)
    p.add_argument("--c", type=float, default=0.0)
    p.add_argument("--init-state")
    p.add_argument("--n-expert", type=int, default=0)

    t = sub.add_parser("table")
    t.add_argument("--plan", required=True)
    t.add_argument("--nll", required=True, help="JSON map: 'base' and each delta file's basename -> NLL")
    t.add_argument("--base", type=float, default=None)

    s = sub.add_parser("spsa")
    s.add_argument("--state", required=True)
    s.add_argument("--probes", required=True, help="probes.npz written by plan --state")
    s.add_argument("--nll", required=True)
    s.add_argument("--lr", type=float, required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--base", type=float, default=None)

    n = sub.add_parser("nll")
    n.add_argument("--run", required=True, help="a quant_quality.py run output (RUN.tsv, with RUN.tsv.seg.json)")
    n.add_argument("--key", required=True)
    n.add_argument("--into", required=True, help="JSON map to update")
    n.add_argument("--rows", default="", help="prefill chunk rows per prompt length (default 255,511,767,999)")

    a = ap.parse_args(argv)
    if a.cmd == "plan":
        if a.init_state:
            if not (a.dW and a.expert is not None and a.n_expert):
                raise SystemExit("--init-state needs --dW, --expert and --n-expert")
        else:
            if not (a.chunks and a.gguf and a.out):
                raise SystemExit("plan needs --chunks, --gguf and --out")
            if a.state and (a.probes <= 0 or a.c <= 0):
                raise SystemExit("SPSA probes need --probes K and --c C > 0")
    return {"plan": cmd_plan, "table": cmd_table, "spsa": cmd_spsa, "nll": cmd_nll}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
