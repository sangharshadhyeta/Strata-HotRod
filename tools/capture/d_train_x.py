#!/usr/bin/env python3
"""d_train_x.py - the early-routing look-ahead predictor (DESIGN §3.3) trained on the FULL router input x,
recovered from the capture ring's D records via the model's own router matrix.

The D records (SPEC-capture §D) carry, per layer per sampled decode token, the router's top-32 ids and logits.
The router is  logits = x @ W  (W = blk.<l>.ffn_gate_inp.weight, [n_embd, n_expert] F32, no bias; layer.cpp moe_route).
So for a record with top-32 ids I and logits L, the router input is recovered (minimum-norm, consistent with L):

    x = L @ pinv(W[:, I])        W[:, I] is [n_embd, 32];  pinv is [32, n_embd];  x is [n_embd]

This is the engine's own router input (projected onto the top-32 expert subspace), so the predictor sees what the
look-ahead node actually has at lead d: layer l-d's x.  For lead d (default 1) the predictor for layer l is a ridge
regression of layer l's routed top-k multi-hot on the standardised recovered x of layer l-d, folded per layer exactly
as train_lam.py folds the published model:  W' = (B / sd).T,  b' = ybar - mu @ (B / sd).

The model shape is read from the GGUF (embedding_length, expert_count, expert_used_count).  The layer count is NOT
the GGUF's block_count: that includes the next-token block, which is not a layer of the engine's router geometry (41
against the engine's 40 on 24 Dec, which refused the written LAM2 file on its layer count alone).  It is derived from
the data instead: the highest layer seen in the D records + 1.

usage: python3 d_train_x.py --gguf <first GGUF shard> [--capture DIR] [--lead 1] [--ridge 0.01] [--holdout 5]
                            [--max-steps N] [--out la_model.bin] [--model-fp HEX]

--holdout 5 holds out the newest 1/5 of the REQUESTS (as test_d_ring.py does) and scores the fit on them:
top-1 hit and top-8 overlap against layer l's true top-k.  A row-level holdout interleaves one request's steps
across fit and score, which reads optimistic.  --max-steps N caps the ring to the newest N decode steps
(0 = all) so the run stays inside the RAM cap as the ring grows: every step carries n_layers recovered x vectors.
"""
import argparse, os, struct, sys, pathlib
import numpy as np

SERVE = "/home/Projects/hotrod/Strata-living-model/serve"
TOOLS = "/home/Projects/hotrod/Strata-living-model/tools"
sys.path.insert(0, SERVE); sys.path.insert(0, TOOLS)
from capture_format import read_header, read_records, is_segment_name   # noqa: E402
from gguf_reader import GGUFFile                                        # noqa: E402


def load_router_matrices(gguf_path, layers):
    """{layer: W[n_embd, n_expert] float32} for blk.<l>.ffn_gate_inp.weight, read straight from the GGUF tensor data."""
    g = GGUFFile(pathlib.Path(gguf_path))
    ds = g.data_start
    out = {}
    with open(gguf_path, "rb") as f:
        for t in g.tensors:
            if not t.name.endswith("ffn_gate_inp.weight"):
                continue
            l = int(t.name.split(".")[1])
            if l not in layers:
                continue
            n_embd, n_exp = t.shape
            f.seek(ds + t.offset)
            raw = f.read(n_embd * n_exp * 4)
            out[l] = np.frombuffer(raw, dtype=np.float32).reshape(n_embd, n_exp)
    return out, g.metadata


def read_d_records(capture_dir):
    """Yield (req, ord, layer, ids[32] int32, logits[32] float32) for every D record, oldest segment first."""
    segs = [os.path.join(capture_dir, n) for n in os.listdir(capture_dir)
            if is_segment_name(n) or n.endswith(".part")]
    segs.sort(key=lambda p: os.stat(p).st_mtime)
    for path in segs:
        try:
            with open(path, "rb") as f:
                read_header(f)
                for kind, meta, arrays in read_records(f):
                    if kind == "D":
                        yield (meta["req"], meta["ord"], meta["layer"], arrays["ids"], arrays["logits"])
        except (ValueError, OSError):
            continue


def recover_x(W, ids, logits):
    """x = logits @ pinv(W[:, ids]);  W[:, ids] is [n_embd, 32], pinv is [32, n_embd], x is [n_embd]."""
    A = W[:, ids]                                  # [n_embd, 32]
    AtA = A.T @ A                                  # [32, 32]
    At  = A.T                                      # [32, n_embd]
    # minimum-norm x consistent with the top-32 logits:  x = logits @ (AtA)^-1 At
    return logits @ np.linalg.solve(AtA, At)       # [32] @ [32, n_embd] = [n_embd]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--capture", default="/mnt/nvme/strata-data/capture")
    ap.add_argument("--lead", type=int, default=1)
    ap.add_argument("--ridge", type=float, default=0.01)
    ap.add_argument("--holdout", type=int, default=5, help="hold out the newest 1/N of the requests and score on them")
    ap.add_argument("--max-steps", type=int, default=0, help="cap the ring to the newest N decode steps (0 = all)")
    ap.add_argument("--out", default="/tmp/d_train_x_lam.bin")
    ap.add_argument("--model-fp", default=None)
    args = ap.parse_args()

    # model shape from the GGUF (the layer count is not: the GGUF's block_count includes the next-token block,
    # which is not a layer of the engine's router geometry - 41 against the engine's 40 on 24 Dec)
    g = GGUFFile(pathlib.Path(args.gguf))
    md = g.metadata
    n_embd   = md.get("qwen4exp.embedding_length") or md.get("llama.embedding_length") or 2048
    n_exp    = md.get("qwen4exp.expert_count") or md.get("llama.expert_count") or 256
    top_k    = md.get("qwen4exp.expert_used_count") or md.get("llama.expert_used_count") or 8

    # group by (req, ord) -> {layer: (ids, logits)}.  --max-steps caps the ring DURING the read (the ring is read
    # oldest-first, so the oldest step is evicted when a new one starts): every step carries n_layers records, and
    # the full ring (3.25M records on 24 Dec) overflows the RAM cap before a post-read cap could act.
    groups = {}
    nrec = 0
    for req, ord_, layer, ids, logits in read_d_records(args.capture):
        key = (req, ord_)
        if key not in groups and args.max_steps and len(groups) >= args.max_steps:
            groups.pop(next(iter(groups)))
        groups.setdefault(key, {})[layer] = (np.asarray(ids, dtype=np.int32),
                                                      np.asarray(logits, dtype=np.float32))
        nrec += 1
    print(f"read {nrec} D records in {len(groups)} sampled decode steps", flush=True)
    if not groups:
        print("no D records"); return

    # the layer count comes from the data: the highest layer seen in the D records + 1 is the engine's router
    # geometry (the LAM2 header must match it, or the engine refuses the file on its layer count alone)
    n_layers = max(layer for lay in groups.values() for layer in lay) + 1
    print(f"model: {n_layers} layers, hidden {n_embd}, {n_exp} experts, top-{top_k}", flush=True)

    # which layers have a router? (the D records cover the MoE layers; load W for all)
    W, _ = load_router_matrices(args.gguf, set(range(n_layers)))
    print(f"loaded router matrices for {len(W)} layers", flush=True)

    # request-level split, as test_d_ring.py: fit on the oldest (1 - 1/--holdout) of the requests, score on the
    # newest 1/--holdout.
    req_order = []
    for (req, _) in groups:
        if req not in req_order:
            req_order.append(req)
    n_test = max(1, len(req_order) // max(2, args.holdout))
    test_reqs = set(req_order[-n_test:])
    print(f"requests: {len(req_order)} total, holding out the newest {n_test} {sorted(test_reqs)}", flush=True)

    # build the training rows: for lead d, layer l: input = recovered x of layer l-d, target = layer l's top-k
    rows = {l: {"train": [], "test": []} for l in range(args.lead, n_layers)}
    n_x = 0
    for (req, ord_), lay in groups.items():
        split = "test" if req in test_reqs else "train"
        for l in range(args.lead, n_layers):
            src = l - args.lead
            if src not in lay or l not in lay or l not in W or src not in W:
                continue
            ids_p, log_p = lay[src]                  # layer l-d's top-32 ids + logits
            Wl = W[src]                              # [n_embd, n_exp]
            x = recover_x(Wl, ids_p, log_p)           # [n_embd]
            ids_t = lay[l][0]                         # layer l's top-32 ids
            Y = np.zeros(n_exp, dtype=np.float32)
            Y[ids_t[:top_k]] = 1.0                    # the true top-k membership
            rows[l][split].append((x, Y, ids_t))
            n_x += 1
    print(f"recovered {n_x} router inputs", flush=True)

    # train a ridge regression per layer: standardise x, fit W (n_exp x n_embd) + b, fold.  The verdict is on the
    # held-out requests; the written file is refit on every row (train + held out).
    def fit(X, Y):
        mu = X.mean(0); sd = X.std(0); sd[sd < 1e-6] = 1.0
        Xs = (X - mu) / sd
        ybar = Y.mean(0)
        B = np.linalg.solve(Xs.T @ Xs + args.ridge * len(X) * np.eye(Xs.shape[1]), Xs.T @ (Y - ybar))
        Wm = (B / sd[:, None]).T.copy()               # [n_exp, n_embd]
        b = ybar - mu @ Wm.T                          # [n_exp]
        return Wm.astype(np.float32), b.astype(np.float32)

    models = {}
    all_hits, all_ov = [], []
    for l in range(args.lead, n_layers):
        tr = rows[l]["train"]
        if not tr:
            continue
        X = np.stack([r[0] for r in tr])             # [n, n_embd]
        Y = np.stack([r[1] for r in tr])             # [n, n_exp]
        Wm, b = fit(X, Y)
        line = f"  layer {l:2d}: {len(tr):5d} fit rows"
        te = rows[l]["test"]
        if te:
            Xt = np.stack([r[0] for r in te])
            pred = Xt @ Wm.T + b
            topk_pred = np.argsort(-pred, axis=1)[:, :top_k]
            hits, ovs = [], []
            for i in range(len(te)):
                ids_t = te[i][2]
                hits.append(1.0 if int(np.argmax(pred[i])) == int(ids_t[0]) else 0.0)
                ovs.append(len(set(topk_pred[i].tolist()) & set(np.nonzero(te[i][1])[0].tolist())) / top_k)
            all_hits += hits; all_ov += ovs
            line += f", {len(te):5d} held out: top-1 {np.mean(hits)*100:5.1f}%  top-8 overlap {np.mean(ovs)*100:5.1f}%"
        print(line, flush=True)
        # the written model: refit on every row of this layer
        if te:
            models[l] = fit(np.stack([r[0] for r in tr + te]), np.stack([r[1] for r in tr + te]))
        else:
            models[l] = (Wm, b)
    if all_hits:
        print(f"held-out verdict: top-1 {np.mean(all_hits)*100:.1f}%  top-8 overlap {np.mean(all_ov)*100:.1f}%  "
              f"(random top-8 {top_k/n_exp*100:.1f}%)  over {len(all_hits)} rows", flush=True)

    # write LAM2 with hidden=n_embd (the recovered x).  Layout as train_lam.py / export_la_model.py.
    def bf16(a):
        return (a.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    id_lo = id_hi = 0
    if args.model_fp:
        # the engine reads fp_file = hdr[5] | (hdr[6] << 32): hdr[5] = LOW word, hdr[6] = HIGH word.
        # model_fp is the 16-hex session_model_fingerprint (e.g. 8d0862aabcc46138): first 8 hex = high word, last 8 = low word.
        id_lo = int(args.model_fp[8:], 16); id_hi = int(args.model_fp[:8], 16)
    out = b"LAM2" + struct.pack("<IIIIII", n_layers, n_exp, n_embd, top_k, id_lo, id_hi)
    for l in range(n_layers):
        if l in models:
            Wm, b = models[l]
            out += b"\x01" + bf16(Wm).tobytes() + b.astype(np.float32).tobytes()
        else:
            out += b"\x00"
    with open(args.out, "wb") as f:
        f.write(out)
    print(f"wrote {args.out}  ({len(out)} bytes, LAM2 hidden={n_embd}, {sum(1 for l in models)} layers present)")


if __name__ == "__main__":
    main()