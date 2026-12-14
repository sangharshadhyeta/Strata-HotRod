#!/usr/bin/env python3
"""layer_table.py - make and refresh the per-layer sensitivity table (<pack>/layer-sens.txt) that STRATA_TAIL_WEIGHT scales its threshold with.

For each MoE layer it measures, on real router inputs (a STRATA_ROUTER_TRACE capture of your own traffic) and the model's real expert outputs (computed here from the GGUF):
how much the block output changes when 10% of the picks are dropped, smallest router weight first (ranks below --from-rank are never dropped).  A layer whose output moves
little is tolerant (the engine skips more of its small picks); one that moves a lot is sensitive (fewer).  The engine reads the file at the next request, so the table can be
refreshed while it serves; with no file every layer keeps the flat threshold, which is the shipped default.

The table improves with use: each run blends its measurement into the file already there (exponential average, --alpha), and --part k/n measures only every n-th layer, so a
short job can run from time to time (it is CPU work: run it with `nice`, and not while a speed test runs).

  tools/layer_table.py --trace TRACE.bin --gguf 'DIR/*.gguf' --out PACK/layer-sens.txt [--rows 600] [--alpha 0.3] [--part 0/4] [--from-rank 3]

How to get a trace: start the server with STRATA_ROUTER_TRACE=<file> for a few hundred decode tokens (it records the router input and the model's top-10 per layer and window;
it costs speed while it is on, so it is a measurement run, not a setting to leave on).  Format of the output: one number per layer, '#' lines are comments.
"""
import argparse, glob, os, sys, time


def parse_table(text):
    """The sensitivity of every layer of a table file, in order ('#' lines ignored).  A line is 'sensitivity' or 'sensitivity statistic'."""
    return parse_pairs(text)[0]


def parse_pairs(text):
    """(sensitivities, statistics) of a table file; the statistics are [] for a table of one number a layer."""
    sens, stat = [], []
    for ln in text.splitlines():
        if ln.startswith("#") or not ln.strip():
            continue
        v = [float(x) for x in ln.split()]
        sens.append(v[0])
        if len(v) > 1:
            stat.append(v[1])
    return sens, (stat if len(stat) == len(sens) else [])


def parse_measured(text):
    """The layers that really were measured (the others hold the mean as a placeholder), from the '# measured layers:' line."""
    for ln in text.splitlines():
        if ln.startswith("# measured layers:"):
            return set(int(x) for x in ln.split(":", 1)[1].split())
    return None   # a hand-made table: every number counts


def merge_table(old, new, alpha, measured_old=None):
    """Blend a fresh measurement into the table already there.  new[l] is None for a layer this run did not measure.
    No old value (or a table of another size, or a placeholder): the measurement itself.  alpha is the weight of the new measurement."""
    out = []
    for l, v in enumerate(new):
        o = old[l] if old is not None and l < len(old) and len(old) == len(new) and (measured_old is None or l in measured_old) else None
        if v is None:
            out.append(o)                      # not measured now: keep what was there (None if nothing)
        elif o is None:
            out.append(v)
        else:
            out.append((1.0 - alpha) * o + alpha * v)
    return out


def format_table(vals, runs, note, stats=None):
    head = ["# per-layer sensitivity for STRATA_TAIL_WEIGHT (tools/layer_table.py)",
            "# block-output error with 10% of the picks dropped by smallest weight; larger = the layer suffers more, so the engine skips less of it",
            "# runs blended into this table: %d   %s" % (runs, note),
            "# measured layers: " + " ".join(str(l) for l, v in enumerate(vals) if v is not None)]
    present = [v for v in vals if v is not None]
    fill = sum(present) / len(present) if present else 1.0
    if stats is None:
        return "\n".join(head + ["%.5f" % (v if v is not None else fill) for v in vals]) + "\n"
    sfill = sum(x for x in stats if x is not None) / max(1, sum(1 for x in stats if x is not None))
    return "\n".join(head + ["%.5f %.6f" % (v if v is not None else fill, (stats[l] if stats[l] is not None else sfill)) for l, v in enumerate(vals)]) + "\n"


def parse_runs(text):
    for ln in text.splitlines():
        if ln.startswith("# runs blended into this table:"):
            try:
                return int(ln.split(":")[1].split()[0])
            except Exception:
                return 0
    return 0


def tensor_table(gguf_glob):
    """{tensor name: GGUF tensor} over the files that match the glob (headers only; the data stays memory-mapped)."""
    from gguf import GGUFReader
    files = sorted(glob.glob(gguf_glob))
    if not files:
        sys.exit("no GGUF files match " + gguf_glob)
    tens = {}
    for p in files:
        for t in GGUFReader(p, "r").tensors:
            tens[t.name] = t
    return tens


def make_deq(tens):
    """deq(name, e=None): the float32 tensor `name` (or its expert e), dequantised from the GGUF data."""
    import numpy as np
    from gguf import quants

    def deq(name, e=None):
        t = tens[name]
        d = t.data if e is None else t.data[e]
        if t.tensor_type.name == "F32":
            return np.array(d, dtype=np.float32)
        return quants.dequantize(np.asarray(d), t.tensor_type).astype(np.float32)
    return deq


def _silu(z):
    import torch
    return z / (1 + torch.exp(-z))


def moe_routed(deq, layer, x, ids, W, mix=False, keep=None, gate=None):
    """The routed MoE output of the picks, as measure() computes it (shared by the expert probe: one implementation).
    x [N, H] float32 MoE inputs, ids [N, k] the picked experts, W [E, H] the router matrix.  Router weights: softmax over the
    picked router logits (the same as softmax over all experts and renormalising over the picks).
    mix=False: returns (Y [N, k, H] torch: each pick's expert output, unweighted; w [N, k] float32 numpy); the routed output is
    (Y * w[:, :, None]).sum(1).  mix=True: returns (out [N, H] torch: the weighted sum, without holding Y; w).  keep: optional
    [N, k] bool, picks with keep False contribute nothing and their weights are NOT renormalised (drop-a-pick baselines).
    gate: None (softmax over the picks, the arithmetic of the probes) or the model's gating dict {"func": "softmax"|"sigmoid",
    "norm": bool, "scale": float} from align.model_info: the weights are then that rule's, over the picks."""
    import numpy as np, torch
    lg = x @ W.T
    sel = np.take_along_axis(lg, ids, axis=1)
    if gate is None:
        w = np.exp(sel - sel.max(1, keepdims=True))
        w /= w.sum(1, keepdims=True)
    else:   # the model's own gating (align.model_info): softmax or sigmoid of the router logits, renormalised over the picks if norm
        if gate["func"] == "sigmoid":
            p = 1.0 / (1.0 + np.exp(-sel))
        else:
            full = np.exp(lg - lg.max(1, keepdims=True))
            full /= full.sum(1, keepdims=True)
            p = np.take_along_axis(full, ids, axis=1)
        if gate["norm"]:
            p = p / p.sum(1, keepdims=True)
        w = p * float(gate["scale"])
    if keep is not None:
        w = w * keep
    Xt = torch.from_numpy(x)
    if mix:
        out = torch.zeros(len(x), x.shape[1])
    else:
        Y = torch.zeros(len(x), ids.shape[1], x.shape[1])
    for e in np.unique(ids):
        tr, rk = np.where(ids == e)
        if keep is not None:
            live = w[tr, rk] > 0
            tr, rk = tr[live], rk[live]
            if len(tr) == 0:
                continue
        Wg, Wu, Wd = (torch.from_numpy(deq("blk.%d.ffn_%s_exps.weight" % (layer, n), e)) for n in ("gate", "up", "down"))
        xe = Xt[tr]
        ye = (_silu(xe @ Wg.T) * (xe @ Wu.T)) @ Wd.T
        if mix:
            out.index_add_(0, torch.from_numpy(tr), ye * torch.from_numpy(w[tr, rk].astype(np.float32))[:, None])
        else:
            Y[tr, rk] = ye
    if mix:
        return out, w.astype(np.float32)
    return Y, w.astype(np.float32)


def moe_shared(deq, layer, x):
    """The shared expert's output [N, H] (torch): sigmoid(x . ffn_gate_inp_shexp) times the SiLU gate/up/down expert."""
    import torch
    Sg, Su, Sd = (torch.from_numpy(deq("blk.%d.ffn_%s_shexp.weight" % (layer, n))) for n in ("gate", "up", "down"))
    sgate = torch.from_numpy(deq("blk.%d.ffn_gate_inp_shexp.weight" % layer).reshape(-1))
    Xt = torch.from_numpy(x)
    return torch.sigmoid(Xt @ sgate)[:, None] * ((_silu(Xt @ Sg.T) * (Xt @ Su.T)) @ Sd.T)


def measure(args, layers):
    """{layer: relative block-output error at 10% dropped by weight}.  Needs numpy, torch, gguf and the repo's trace reader."""
    import numpy as np, torch
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "predictor"))
    import trace_reader
    torch.set_num_threads(args.threads)
    deq = make_deq(tensor_table(args.gguf))

    # the model's width, from its own router (experts x n_embd): the trace does not record it
    w0 = deq("blk.%d.ffn_gate_inp.weight" % layers[0])
    if w0.ndim != 2:
        sys.exit("the router of layer %d is not a matrix: cannot read the width" % layers[0])
    hidden = int(w0.shape[-1])
    kinds = ("decode", "prefill") if args.prefill else ("decode",)   # --prefill: the prompt rows of an RTR2 trace count too
    X = {l: [] for l in layers}
    IDS = {l: [] for l in layers}
    seen = {l: 0 for l in layers}
    for tp in args.trace:
        for rec in trace_reader.iter_records(tp, want_x=True, hidden=hidden):
            if rec["kind"] not in kinds or rec["layer"] not in X:
                continue
            l = rec["layer"]
            for i in range(rec["n_tok"]):
                seen[l] += 1
                if (seen[l] - 1) % args.every != 0:   # --every n: one row in n, so the rows spread over the whole trace
                    continue
                if len(X[l]) < args.rows:
                    X[l].append(rec["x"][i].copy())
                    IDS[l].append(rec["ids"][i].astype(np.int64))
        if all(len(X[k]) >= args.rows for k in X):
            break
    res = {}
    stat = {}
    for l in layers:
        if len(X[l]) < args.min_rows:
            print("layer %d: only %d rows in the trace, skipped" % (l, len(X[l])), flush=True)
            continue
        W = deq("blk.%d.ffn_gate_inp.weight" % l).reshape(-1, hidden)
        x = (np.stack(X[l]).astype(np.uint32) << 16).view(np.float32)
        ids = np.stack(IDS[l])
        N = len(x)
        Y, w = moe_routed(deq, l, x, ids, W)
        shared = moe_shared(deq, l, x)
        wt = torch.from_numpy(w)
        C = Y * wt[:, :, None]
        nf = (C.sum(1) + shared).norm(dim=1)
        key = np.where(np.arange(ids.shape[1])[None, :] >= args.from_rank, w, np.inf).ravel()
        n_drop = int(round(0.10 * N * ids.shape[1]))
        d = np.zeros(N * ids.shape[1], bool)
        d[np.argsort(key, kind="stable")[:n_drop]] = True
        d = torch.from_numpy(d.reshape(N, ids.shape[1]))
        res[l] = float(((C * d[:, :, None]).sum(1).norm(dim=1) / nf).mean())
        # the engine's running statistic on these same rows (expert_source.cpp, kMassRefTau): the weight the rule would drop at 0.02, summed over ranks >= from-rank, per token
        ww = w[:, args.from_rank:]
        stat[l] = float((ww * (ww < 0.02)).sum(1).mean())   # kept in the printout only
        print("layer %2d: error at 10%% dropped by weight %.4f, live statistic %.5f (%d rows)" % (l, res[l], stat[l], N), flush=True)
    return res, stat


def detect_layers(gguf_glob):
    """The number of MoE layers of the model: block_count minus the multi-token-prediction (nextn) layers the GGUF metadata declares
    (those blocks also have a router, but they are a draft head, not part of the forward pass).  Without that metadata: the layers
    that have a router (blk.N.ffn_gate_inp.weight) in its GGUF files."""
    from gguf import GGUFReader
    n, meta = 0, None
    for p in sorted(glob.glob(gguf_glob)):
        r = GGUFReader(p, "r")
        arch = r.fields.get("general.architecture")
        if arch is not None and meta is None:
            a = str(bytes(arch.parts[arch.data[0]]), "utf-8")
            bc, nx = r.fields.get(a + ".block_count"), r.fields.get(a + ".nextn_predict_layers")
            if bc is not None:
                meta = int(bc.parts[bc.data[0]][0]) - (int(nx.parts[nx.data[0]][0]) if nx is not None else 0)
        for t in r.tensors:
            if t.name.startswith("blk.") and t.name.endswith(".ffn_gate_inp.weight"):
                n += 1
    return meta if meta is not None else n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", required=True, nargs="+", help="a STRATA_ROUTER_TRACE capture, or the live capture's segment files (<pack>/layer-capture/cap-*.bin)")
    ap.add_argument("--gguf", required=True, help="glob of the model's GGUF files")
    ap.add_argument("--out", required=True, help="the table (<pack>/layer-sens.txt); blended into when it exists")
    ap.add_argument("--layers", type=int, default=0, help="MoE layers of the model (0: counted from the GGUF)")
    ap.add_argument("--rows", type=int, default=600, help="decode rows per layer from the trace")
    ap.add_argument("--alpha", type=float, default=0.3, help="weight of this run's measurement when blending into an existing table")
    ap.add_argument("--part", default="0/1", help="k/n: measure only layers l with l %% n == k (a short job per run)")
    ap.add_argument("--from-rank", type=int, default=3, help="ranks below this are never dropped (the stand-ins' floor)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--prefill", action="store_true", help="also take the prompt rows of an RTR2 trace (STRATA_ROUTER_TRACE_PREFILL=1), not only decode rows")
    ap.add_argument("--every", type=int, default=1, help="take one row in this many, so the rows spread over the whole trace")
    ap.add_argument("--min-rows", type=int, default=50, help="a layer with fewer rows in the capture is skipped this run")
    a = ap.parse_args(argv)
    if a.layers <= 0:
        a.layers = detect_layers(a.gguf)
        if a.layers <= 0:
            sys.exit("no MoE layers found in " + a.gguf)
    k, n = (int(v) for v in a.part.split("/"))
    layers = [l for l in range(a.layers) if l % n == k]
    t0 = time.time()
    res, stat = measure(a, layers)
    old, old_stat, runs, meas = None, [], 0, None
    if os.path.exists(a.out):
        text = open(a.out).read()
        (old, old_stat), runs, meas = parse_pairs(text), parse_runs(text), parse_measured(text)
    new = [res.get(l) for l in range(a.layers)]
    new_stat = [stat.get(l) for l in range(a.layers)]
    merged = merge_table(old, new, a.alpha, meas)
    merged_stat = merge_table(old_stat or None, new_stat, a.alpha, meas)
    if meas is not None and old is not None and len(old) == len(new):   # layers measured in earlier runs stay marked as measured
        merged = [m if (new[l] is not None or l in meas) else None for l, m in enumerate(merged)]
        merged_stat = [m if (new[l] is not None or l in meas) else None for l, m in enumerate(merged_stat)]
    tmp = a.out + ".tmp"
    open(tmp, "w").write(format_table(merged, runs + 1, "last part %s, %d layers measured, %.0f s" % (a.part, len(res), time.time() - t0)))
    os.replace(tmp, a.out)   # the engine sees the whole new file or the old one
    print("wrote %s (%d layers measured of %d)" % (a.out, len(res), a.layers))


if __name__ == "__main__":
    main()
