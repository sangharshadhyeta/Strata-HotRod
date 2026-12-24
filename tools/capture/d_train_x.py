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

The model shape is read from the GGUF (block_count, embedding_length, expert_count, expert_used_count).

usage: python3 d_train_x.py --gguf <first GGUF shard> [--capture DIR] [--lead 1] [--ridge 0.01] [--holdout 5]
                            [--out la_model.bin] [--model-fp HEX]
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
    ap.add_argument("--holdout", type=int, default=5)
    ap.add_argument("--out", default="/tmp/d_train_x_lam.bin")
    ap.add_argument("--model-fp", default=None)
    args = ap.parse_args()

    # model shape from the GGUF
    g = GGUFFile(pathlib.Path(args.gguf))
    md = g.metadata
    n_layers = md.get("qwen4exp.block_count") or md.get("llama.block_count") or 41
    n_embd   = md.get("qwen4exp.embedding_length") or md.get("llama.embedding_length") or 2048
    n_exp    = md.get("qwen4exp.expert_count") or md.get("llama.expert_count") or 256
    top_k    = md.get("qwen4exp.expert_used_count") or md.get("llama.expert_used_count") or 8
    print(f"model: {n_layers} layers, hidden {n_embd}, {n_exp} experts, top-{top_k}", flush=True)

    W = {}
    # which layers have a router? (the D records cover the MoE layers; load W for all)
    W, _ = load_router_matrices(args.gguf, set(range(n_layers)))
    print(f"loaded router matrices for {len(W)} layers", flush=True)

    # group by (req, ord) -> {layer: (ids, logits)}
    groups = {}
    nrec = 0
    for req, ord_, layer, ids, logits in read_d_records(args.capture):
        groups.setdefault((req, ord_), {})[layer] = (np.asarray(ids, dtype=np.int32),
                                                      np.asarray(logits, dtype=np.float32))
        nrec += 1
    print(f"read {nrec} D records in {len(groups)} sampled decode steps", flush=True)
    if not groups:
        print("no D records"); return

    # build the training rows: for lead d, layer l: input = recovered x of layer l-d, target = layer l's top-k
    rows = {l: [] for l in range(args.lead, n_layers)}
    n_x = 0
    for (req, ord_), lay in groups.items():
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
            rows[l].append((x, Y))
            n_x += 1

    # train a ridge regression per layer: standardise x, fit W (n_exp x n_embd) + b, fold
    models = {}
    for l in range(args.lead, n_layers):
        if not rows[l]:
            continue
        X = np.stack([r[0] for r in rows[l]])         # [n, n_embd]
        Y = np.stack([r[1] for r in rows[l]])         # [n, n_exp]
        mu = X.mean(0); sd = X.std(0); sd[sd < 1e-6] = 1.0
        Xs = (X - mu) / sd
        ybar = Y.mean(0); Yc = Y - ybar
        n = len(Xs)
        G = Xs.T @ Xs + args.ridge * n * np.eye(Xs.shape[1])
        B = np.linalg.solve(G, Xs.T @ Yc)             # [n_embd, n_exp]
        Wm = (B / sd[:, None]).T.copy()               # [n_exp, n_embd]
        b = ybar - mu @ (B / sd[:, None])             # [n_exp]
        models[l] = (Wm.astype(np.float32), b.astype(np.float32))
        if args.holdout and len(Xs) > args.holdout:
            ho = list(range(0, len(Xs), args.holdout))
            pred = Xs[ho] @ (B / sd[:, None]) + (ybar - mu @ (B / sd[:, None]))
            topk_pred = np.argsort(-pred, axis=1)[:, :top_k]
            agree = [len(set(np.nonzero(Y[ho][i])[0].tolist()) & set(topk_pred[i].tolist())) / top_k
                     for i in range(len(ho))]
            print(f"  layer {l:2d}: {n:5d} rows  holdout agreement {np.mean(agree)*100:5.1f}%  (random {top_k/n_exp*100:.1f}%)", flush=True)
        else:
            print(f"  layer {l:2d}: {n:5d} rows", flush=True)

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