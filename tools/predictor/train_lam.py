"""Trains the engine's STRATA_LA_MODEL predictor file (LAM2) from a router trace, for any model shape.

For every MoE layer l >= 1 the predictor guesses layer l's routed top-k experts from layer l-1's router input x (d = 1, the look-ahead's
next-layer guess).  The fit is a ridge regression of the multi-hot top-k membership on the standardized input:
  Xs = (x - mu) / sd;  B = argmin |Xs B - (Y - ybar)|^2 + ridge * n |B|^2;  logits = Xs B + ybar
and the standardization is folded in exactly as export_la_model.py folds the published files:  W' = (B / sd).T,  b' = ybar - mu @ (B / sd),
so the engine runs one bf16 GEMV plus a bias:  logits = W' x + b'.  The engine keeps the top-k of those logits.

Input: a router trace (STRATA_ROUTER_TRACE, RTR1 or RTR2; decode windows only, the prompt's records are skipped).  Sizes come from the
model: --gguf reads block_count, embedding_length, expert_count and expert_used_count from the model's GGUF metadata (any shard), or give
--layers --hidden --experts --top-k.  The trace's record k must equal the model's top-k, else it is refused.

File (little endian): LAM2 (with --model-fp, the model's identity as serve prints it: predictor-<hex>.bin) = "LAM2", u32 n_layers, experts,
hidden, top-k, identity low word, identity high word; then per layer 0..n_layers-1: u8 present, and when present bf16 W'[experts][hidden]
then f32 b'[experts].  Layout as export_la_model.py writes it and as the engine reads it (expert_source.cpp load_la_model_host, and
native_router.cu route_pred_model_load).  Without --model-fp the file is LAM1, which only describes 512 experts x top-10 (as the engine
requires).

Holdout: decode windows with index % --holdout == 0 are not fitted; their rows (up to --hold-rows per layer) score the folded bf16 model:
the mean share of the true top-k that the predicted top-k holds, against the random share k / experts.

usage: python train_lam.py <trace.bin> <out.bin> (--gguf <model.gguf> | --layers N --hidden H --experts E --top-k K)
       [--model-fp <16 hex digits>] [--ridge 0.01] [--holdout 5] [--hold-rows 2048]
Memory: one float64 H x H Gram per layer (H = 2048: 32 MiB per layer); the trace is streamed, not loaded.
"""
import argparse
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # tools/: gguf_reader
from gguf_reader import GGUFFile                       # noqa: E402  (no torch)
from trace_reader import iter_records                  # noqa: E402
from export_la_model import bf16, LAM1_EXPERTS, LAM1_TOP_K  # noqa: E402

LAM2_MAGIC = b"LAM2"
LAM1_MAGIC = b"LAM1"


def model_shape(args):
    """(layers, hidden, experts, top_k) from the GGUF metadata (keys <arch>.block_count etc.) or from the flags."""
    if args.gguf:
        g = GGUFFile(args.gguf)
        arch = g.metadata.get("general.architecture")
        if not isinstance(arch, str):
            sys.exit(f"{args.gguf}: no general.architecture key")

        def key(name):
            v = g.metadata.get(f"{arch}.{name}")
            if v is None:
                sys.exit(f"{args.gguf}: no {arch}.{name} key")
            return int(v)
        return key("block_count"), key("embedding_length"), key("expert_count"), key("expert_used_count")
    missing = [n for n in ("layers", "hidden", "experts", "top_k") if getattr(args, n) is None]
    if missing:
        sys.exit("give --gguf, or --" + " --".join(m.replace("_", "-") for m in missing))
    return args.layers, args.hidden, args.experts, args.top_k


def identity(hex_text):
    """The model identity as two u32 words (low, high); 16 hex digits, not all zero (as export_la_model.py)."""
    try:
        fp = int(hex_text, 16) if len(hex_text) == 16 else 0
    except ValueError:
        fp = 0
    if not 0 < fp < 1 << 64:
        sys.exit("--model-fp must be the model's identity: 16 hex digits, not all zero")
    return fp


def bf16_to_f32(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


def scan(trace, L, H, E, K, holdout, hold_rows):
    """One pass over the decode windows.  Window w's layer l pairs layer l-1's input x with layer l's routed ids.
    Returns per layer: the fit's sums (n, sx, sy, xx, xy) and the held-out rows (x uint16, ids) up to hold_rows."""
    sums = [None] * L
    held = [([], []) for _ in range(L)]
    n_held = [0] * L
    win = -1
    buf = {}

    def flush(w, buf):
        is_held = w % holdout == 0
        for l in range(1, L):
            if l - 1 not in buf or l not in buf:
                continue
            xs = buf[l - 1][0]
            ids = buf[l][1]
            n = xs.shape[0]
            if ids.shape[0] != n:
                continue
            if is_held:
                if n_held[l] < hold_rows:
                    take = min(n, hold_rows - n_held[l])
                    held[l][0].append(xs[:take])
                    held[l][1].append(ids[:take])
                    n_held[l] += take
                continue
            X = bf16_to_f32(xs).astype(np.float64)
            Y = np.zeros((n, E), np.float64)
            Y[np.arange(n)[:, None], ids] = 1.0
            s = sums[l]
            if s is None:
                s = sums[l] = dict(n=0, sx=np.zeros(H), sy=np.zeros(E), xx=np.zeros((H, H)), xy=np.zeros((H, E)))
            s["n"] += n
            s["sx"] += X.sum(0)
            s["sy"] += Y.sum(0)
            s["xx"] += X.T @ X
            s["xy"] += X.T @ Y

    n_rec = 0
    for r in iter_records(trace, want_x=True, hidden=H):
        if r["kind"] != "decode":
            continue
        n_rec += 1
        if r["k"] != K:
            sys.exit(f"the trace's record has k={r['k']}, the model's top-k is {K}: wrong --top-k or --gguf")
        if not 0 <= r["layer"] < L:
            sys.exit(f"the trace's record has layer {r['layer']}, the model has {L} layers: wrong sizes")
        if r["layer"] == 0:                       # a new window: the previous one is complete
            if buf:
                flush(win, buf)
            win += 1
            buf = {}
        buf[r["layer"]] = (r["x"], r["ids"].astype(np.int64))
    if buf:
        flush(win, buf)
    if n_rec == 0:
        sys.exit(f"{trace}: no decode records")
    return sums, [(np.concatenate(a) if a else None, np.concatenate(b) if b else None) for a, b in held], win + 1


def fit(s, H, E, ridge):
    """Ridge on the standardized input, folded to raw input: -> (W' float32 [E, H], b' float32 [E])."""
    n = float(s["n"])
    mu = s["sx"] / n
    ybar = s["sy"] / n
    C = s["xx"] - n * np.outer(mu, mu)              # centred Gram  sum (x - mu)(x - mu)^T
    CY = s["xy"] - n * np.outer(mu, ybar)           # sum (x - mu)(y - ybar)^T
    sd = np.sqrt(np.maximum(np.diag(C) / n, 0.0))
    sd[sd < 1e-6] = 1.0                             # a constant input: unit scale (its centred value is 0 anyway)
    A = C / np.outer(sd, sd) + ridge * n * np.eye(H)
    B = np.linalg.solve(A, CY / sd[:, None])        # [H, E] in standardized units
    W = B / sd[:, None]                             # raw input: logits = x @ W + c
    c = ybar - mu @ W
    return W.T.astype(np.float32), c.astype(np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("out")
    ap.add_argument("--gguf")
    ap.add_argument("--layers", type=int)
    ap.add_argument("--hidden", type=int)
    ap.add_argument("--experts", type=int)
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--model-fp", help="the model's identity, 16 hex digits (the predictor-<hex>.bin name serve prints): writes LAM2")
    ap.add_argument("--ridge", type=float, default=0.01, help="ridge, a fraction of each standardized input's variance")
    ap.add_argument("--holdout", type=int, default=5, help="every N-th decode window is held out (not fitted)")
    ap.add_argument("--hold-rows", type=int, default=2048, help="held-out token rows kept per layer for the check")
    a = ap.parse_args(argv)
    L, H, E, K = model_shape(a)
    if a.holdout < 2:
        sys.exit("--holdout must be 2 or more (some windows are fitted)")
    if a.model_fp is None:
        if (E, K) != (LAM1_EXPERTS, LAM1_TOP_K):
            sys.exit(f"{E} experts, top-{K}: a LAM1 file describes {LAM1_EXPERTS} x top-{LAM1_TOP_K} only; give --model-fp (LAM2)")
        header = LAM1_MAGIC + struct.pack("<III", L, E, H)
    else:
        fp = identity(a.model_fp)
        header = LAM2_MAGIC + struct.pack("<6I", L, E, H, K, fp & 0xFFFFFFFF, fp >> 32)

    sums, held, n_windows = scan(a.trace, L, H, E, K, a.holdout, a.hold_rows)
    tmp = a.out + ".tmp"
    shares, base = [], K / E
    n_fit = [0 if s is None else s["n"] for s in sums]
    with open(tmp, "wb") as f:
        f.write(header)
        f.write(b"\x00")                            # layer 0: no predictor (nothing comes before it)
        for l in range(1, L):
            s = sums[l]
            if s is None or s["n"] < 2:
                f.write(b"\x00")
                print(f"layer {l}: no fitted rows - the router stays its look-ahead", file=sys.stderr)
                continue
            W, b = fit(s, H, E, a.ridge)
            wb = bf16(W)
            f.write(b"\x01")
            f.write(wb.tobytes())
            f.write(b.tobytes())
            xs, ids = held[l]
            if xs is not None and len(xs):
                # the engine's arithmetic: the bf16 weights, float activations and bias
                logits = bf16_to_f32(wb).astype(np.float32) @ bf16_to_f32(xs).T.astype(np.float32) + b[:, None]
                top = np.argpartition(-logits, K - 1, axis=0)[:K]              # [K, rows]
                for r in range(xs.shape[0]):
                    true = set(ids[r].tolist())
                    shares.append(len(true & set(top[:, r].tolist())) / K)
    if all(s is None or s["n"] < 2 for s in sums[1:]):
        os.remove(tmp)
        sys.exit(f"{a.trace}: no layer 1..{L - 1} rows to fit")
    os.replace(tmp, a.out)
    size = os.path.getsize(a.out)
    print(f"{a.out}: {'LAM2' if a.model_fp else 'LAM1'}, {L} layers ({sum(n > 0 for n in n_fit)} fitted), {E} experts, hidden {H}, "
          f"top-{K}, {size / 2**20:.1f} MiB; {n_windows} windows, fitted rows per layer min {min(n_fit[1:] or [0])}")
    share = float(np.mean(shares)) if shares else None
    if share is not None:
        print(f"holdout: top-{K} share held by the bf16 model {share * 100:.1f}% over {len(shares)} rows (random {base * 100:.1f}%)")
    else:
        print("holdout: no held-out rows (more windows are needed, or a smaller --holdout)")
    return dict(out=a.out, layers=L, hidden=H, experts=E, top_k=K, lam2=a.model_fp is not None, share=share, rows=len(shares),
                random=base, bytes=size)


if __name__ == "__main__":
    main()
