#!/usr/bin/env python3
"""d_train.py - trains the early-routing look-ahead predictor (DESIGN-living-model §3.3) from the capture ring's D records.

The D records (SPEC-capture §D) are the router's top-32 ids and logits per layer, every Nth decode token - the look-ahead learner's
own labels, copied into the ring for offline training.  For lead d (default 1) the predictor for layer l guesses layer l's routed
top-k from layer l-d's top-32 logits: a compact 32-float input in place of the full 2560-d router input x (the capture ring does not
carry x, only the router's own top-32).  The fit is a ridge regression of the multi-hot top-k membership on the standardised 32-input,
folded per layer exactly as train_lam.py folds the published model:  W' = (B / sd).T,  b' = ybar - mu @ (B / sd).

Reads the capture ring at --capture (default /mnt/nvme/strata-data/capture).  The open .part segment is read directly with
capture_format.read_header/read_records (capture_read.iter_records only lists closed segments); closed segments go through the ring.

Holdout: every --holdout-th (req, ord) decode step is not fitted; its rows score the folded model: the mean share of the true top-k
that the predicted top-k holds, against the random share k/experts.

usage: python3 d_train.py [--capture DIR] [--top-k 10] [--experts 512] [--layers N] [--lead 1]
                          [--ridge 0.01] [--holdout 5] [--out la_model.bin] [--model-fp HEX]

--layers is an override; unset, the layer count is derived from the data: the highest layer seen in the D records
+ 1 is the engine's router geometry (the GGUF's block_count includes the next-token block, which is not a layer -
41 against the engine's 40 on this model, which refused the written LAM2 file on its layer count alone).
"""
import argparse, array, json, os, struct, sys
import numpy as np

SERVE = "/home/Projects/hotrod/Strata-living-model/serve"
sys.path.insert(0, SERVE)
from capture_format import read_header, read_records, is_segment_name  # noqa: E402

LOGITS_DIM = 32   # the capture ring's top-32 logits (kCaptureTopK)


def read_d_records(capture_dir):
    """Yield (req, ord, layer, ids[32] int32, logits[32] float32) for every D record, oldest segment first.
    Closed segments (eng-*.cap / seg-*.cap) and the open .part segment are both read."""
    segs = []
    for name in os.listdir(capture_dir):
        if is_segment_name(name) or name.endswith(".part"):
            segs.append(os.path.join(capture_dir, name))
    segs.sort(key=lambda p: os.stat(p).st_mtime)
    for path in segs:
        try:
            with open(path, "rb") as f:
                read_header(f)
                for kind, meta, arrays in read_records(f):
                    if kind != "D":
                        continue
                    yield (meta["req"], meta["ord"], meta["layer"], arrays["ids"], arrays["logits"])
        except (ValueError, OSError):
            continue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", default="/mnt/nvme/strata-data/capture")
    ap.add_argument("--top-k", type=int, default=10, help="the model's routed top-k (the target); the D records carry top-32")
    ap.add_argument("--experts", type=int, default=512)
    ap.add_argument("--layers", type=int, default=None, help="override the layer count; unset: the highest layer in the D records + 1 (the engine's router geometry)")
    ap.add_argument("--lead", type=int, default=1, help="layers of lead (predict layer l from layer l-lead)")
    ap.add_argument("--ridge", type=float, default=0.01)
    ap.add_argument("--holdout", type=int, default=5, help="every --holdout-th decode step is held out and scored")
    ap.add_argument("--out", default="/tmp/d_train_lam.bin")
    ap.add_argument("--model-fp", default=None, help="16 hex digits: the engine's model identity (names predictor-<hex>.bin)")
    args = ap.parse_args()
    input_dim = LOGITS_DIM + args.experts   # the top-32 logits + the top-32 ids as a multi-hot over experts

    # group by (req, ord) -> {layer: (ids, logits)}
    groups = {}
    nrec = 0
    for req, ord_, layer, ids, logits in read_d_records(args.capture):
        groups.setdefault((req, ord_), {})[layer] = (np.asarray(ids, dtype=np.int32),
                                                      np.asarray(logits, dtype=np.float32))
        nrec += 1
    print(f"read {nrec} D records in {len(groups)} sampled decode steps", flush=True)
    if not groups:
        print("no D records; nothing to train"); return

    # the layer count comes from the data unless --layers overrides it: the highest layer seen in the D records + 1
    # is the engine's router geometry (the LAM2 header must match it, or the engine refuses the file)
    n_layers = args.layers if args.layers is not None else max(layer for lay in groups.values() for layer in lay) + 1
    print(f"model: {n_layers} layers, hidden {input_dim}, {args.experts} experts, top-{args.top_k}", flush=True)

    # build the training rows: for lead d, layer l (d..layers-1): input = layer l-d's logits (32), target = layer l's top-k ids
    rows = {l: [] for l in range(args.lead, n_layers)}
    for (req, ord_), lay in groups.items():
        if len(lay) < args.lead + 1:
            continue
        for l in range(args.lead, n_layers):
            if l - args.lead not in lay or l not in lay:
                continue
            x_log = lay[l - args.lead][1]                    # layer l-lead's top-32 logits (32 float32)
            x_ids = lay[l - args.lead][0]                    # layer l-lead's top-32 ids
            x = np.concatenate([x_log, np.bincount(x_ids, minlength=args.experts).astype(np.float32)])  # [32 + experts]
            ids = lay[l][0]                                  # layer l's top-32 ids
            Y = np.zeros(args.experts, dtype=np.float32)
            Y[ids[:args.top_k]] = 1.0                        # the true top-k membership (multi-hot)
            rows[l].append((x, Y))

    # train a ridge regression per layer: standardise x, fit W (experts x 32) + b, fold
    models = {}
    for l in range(args.lead, n_layers):
        if not rows[l]:
            continue
        X = np.stack([r[0] for r in rows[l]])                # [n, 32]
        Y = np.stack([r[1] for r in rows[l]])                # [n, experts]
        mu = X.mean(0); sd = X.std(0); sd[sd < 1e-6] = 1.0
        Xs = (X - mu) / sd
        ybar = Y.mean(0); Yc = Y - ybar
        n = len(Xs)
        G = Xs.T @ Xs + args.ridge * n * np.eye(Xs.shape[1])
        B = np.linalg.solve(G, Xs.T @ Yc)                    # [32, experts]
        W = (B / sd[:, None]).T.copy()                       # [experts, 32]
        b = ybar - mu @ (B / sd[:, None])                    # [experts]
        models[l] = (W.astype(np.float32), b.astype(np.float32))
        # holdout: score every --holdout-th row
        if args.holdout and len(Xs) > args.holdout:
            ho = list(range(0, len(Xs), args.holdout))
            pred = Xs[ho] @ (B / sd[:, None]) + (ybar - mu @ (B / sd[:, None]))   # [n_ho, experts]
            topk_pred = np.argsort(-pred, axis=1)[:, :args.top_k]
            agree = []
            for i in range(len(ho)):
                true_set = set(np.nonzero(Y[ho][i])[0].tolist())
                agree.append(len(true_set & set(topk_pred[i].tolist())) / args.top_k)
            print(f"  layer {l:2d}: {len(Xs):5d} rows  holdout agreement {np.mean(agree)*100:5.1f}%  (random {args.top_k/args.experts*100:.1f}%)", flush=True)
        else:
            print(f"  layer {l:2d}: {len(Xs):5d} rows", flush=True)

    # write the predictor file: LAM2 with hidden=32 (the top-32 logits as input).
    # layout (as export_la_model.py / train_lam.py write, expert_source.cpp load_la_model_host reads):
    #   "LAM2" | u32 n_layers | u32 experts | u32 hidden | u32 top_k | u32 id_lo | u32 id_hi
    #   per layer 0..n_layers-1: u8 present, and when present bf16 W'[experts][hidden] then f32 b'[experts]
    def bf16(a):
        # float32 -> bfloat16 (truncate the low 16 bits), as the engine's bf16()
        u = a.view(np.uint32)
        return (u >> np.uint32(16)).astype(np.uint16)

    id_lo = id_hi = 0
    if args.model_fp:
        id_lo = int(args.model_fp[:8], 16)
        id_hi = int(args.model_fp[8:], 16)
    nl = n_layers
    out = b"LAM2" + struct.pack("<IIIIII", nl, args.experts, input_dim, args.top_k, id_lo, id_hi)
    for l in range(nl):
        if l in models:
            W, b = models[l]
            out += b"\x01"
            out += bf16(W).tobytes()          # [experts][hidden] bf16
            out += b.astype(np.float32).tobytes()   # [experts] f32
        else:
            out += b"\x00"
    with open(args.out, "wb") as f:
        f.write(out)
    print(f"wrote {args.out}  ({len(out)} bytes, LAM2 hidden={input_dim}, {sum(1 for l in models)} layers present)")


if __name__ == "__main__":
    main()