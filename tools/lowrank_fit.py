#!/usr/bin/env python3
"""lowrank_fit.py - fit data-aware low-rank copies of the experts the engine skips most, into an append-only sidecar (lowrank.bin).

A copy replaces a skipped missed expert's contribution with a cheap approximation of the REAL expert: each of its three matrices W (out x in) is factored W ~ B A (B: out x r, A: r x in)
by an SVD whitened with the statistics of the activations the matrix really sees (gate and up: the layer's router input rows; down: the expert's own hidden activations on the same rows),
so the error is spent where the activations are small; the factors are rounded to 4 bits (groups of 32 values, one fp16 scale each).  Offline on Qwen3.8 (rank 128, 4-bit, about 24% of an
expert's bytes) the copy's error is 0.55 of skipping the pick in layer 0 and 0.81 in layer 24.

The shape is read from the GGUF (n_expert, expert FFN n_ff, hidden n_embd, number of layers); nothing here is fixed to one model.

Which experts: --skips is the engine's layer-skips.bin (how often each (layer, expert) was skipped).  Per layer the most-skipped experts without a copy yet are fitted, at most --batch per
run in all, until the copies cover --cover of the layer's skipped picks.  The line printed at the end says how much of each layer is covered; serve/lowrank_maint.py reads it to decide
when the sidecar has settled and stops asking for more.

  tools/lowrank_fit.py --gguf 'DIR/*.gguf' --trace cap-*.bin --skips PACK/layer-skips.bin --out PACK/lowrank.bin --layers 0,1,47 [--rank 128] [--batch 24] [--cover 0.9] [--model-fp HEX]

Which file format: with --model-fp the sidecar is LRC2 (the shape, the rank and the model's identity in its header; the engine loads it only for that model).  Without it the file is
the legacy LRC1 (no shape, no identity), which is written only for a 2560 x 640 model (Qwen3.8) and which the engine reads only for that shape.  An existing sidecar is only appended to
when it has the same format, shape, rank and identity; anything else is refused.  --model-fp is the identity the engine prints in its file names (predictor-<hex>.bin).

Record format (little endian): LRC1: "LRC1" u32 version=1.  LRC2: "LRC2" then u32 n_layers, n_expert, n_embd, n_ff, rank, identity low, identity high (32 bytes).
Then, for both, records: u16 layer, u16 expert, u16 rank, u16 group; and for gate, up, down in turn, for B then A: the fp16 scales [rows][ceil(cols/group)] then the packed nibbles
[rows][ceil(cols/group)*group/2] (value + 8, low nibble first).  Shapes: gate/up B n_ff x r, A r x n_embd; down B n_embd x r, A r x n_ff."""
import argparse, glob, os, struct, sys, time
import numpy as np

MAGIC1 = b"LRC1"
MAGIC2 = b"LRC2"
LRC1_EMBD, LRC1_FF = 2560, 640     # the one shape LRC1 (which carries no shape) was fitted for
LRC1_HEADER = 8                    # magic + u32 version
LRC2_HEADER = 32                   # magic + 7 u32 (n_layers, n_expert, n_embd, n_ff, rank, identity low, identity high)
LSK1_MAGIC = 0x314B534C            # "LSK1" as a little-endian u32 (layer-skips.bin, the old format: no identity)
LSK2_MAGIC = 0x324B534C            # "LSK2": magic, layers, experts (u32 each), the model identity (u64), then the counts
LSK1_HEADER = 12                   # magic, layers, experts (u32 each)
LSK2_HEADER = 20                   # LSK1_HEADER + the identity (u64)
LEGACY_LAYERS, LEGACY_EXPERTS = 48, 512   # the one shape that wrote LSK1 (learned_identity.hpp: kLegacyLayers, kLegacyExperts)


def quantize_q4(M, group=32):
    """M (rows x cols) -> (scales fp16 [rows][ngroups], packed uint8 [rows][ngroups*group/2]); symmetric, absmax / 7 per group."""
    rows, cols = M.shape
    ng = (cols + group - 1) // group
    P = np.zeros((rows, ng * group), dtype=np.float32)
    P[:, :cols] = M
    G = P.reshape(rows, ng, group)
    sc = np.abs(G).max(axis=2) / 7.0
    sc16 = sc.astype(np.float16)
    scf = np.maximum(sc16.astype(np.float32), 1e-12)
    q = np.clip(np.rint(G / scf[:, :, None]), -8, 7).astype(np.int8) + 8
    q = q.reshape(rows, ng * group).astype(np.uint8)
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)
    return sc16, packed


def dequantize_q4(sc16, packed, cols, group=32):
    rows = packed.shape[0]
    q = np.zeros((rows, packed.shape[1] * 2), dtype=np.int16)
    q[:, 0::2] = packed & 0x0F
    q[:, 1::2] = packed >> 4
    ng = sc16.shape[1]
    G = (q.reshape(rows, ng, group) - 8).astype(np.float32) * sc16.astype(np.float32)[:, :, None]
    return G.reshape(rows, ng * group)[:, :cols]


def pack_record(layer, expert, rank, factors, group=32):
    """factors: {'gate': (B, A), 'up': (B, A), 'down': (B, A)} float arrays (their shapes give the model's sizes) -> record bytes."""
    out = [struct.pack("<HHHH", layer, expert, rank, group)]
    for name in ("gate", "up", "down"):
        for M in factors[name]:
            sc16, packed = quantize_q4(np.asarray(M, dtype=np.float32), group)
            out.append(sc16.tobytes())
            out.append(packed.tobytes())
    return b"".join(out)


def record_size(rank, n_embd, n_ff, group=32):
    """Bytes of one record for a model of n_embd x n_ff (gate/up: B n_ff x rank, A rank x n_embd; down: B n_embd x rank, A rank x n_ff)."""
    n = 8
    for rows_b, cols_a in ((n_ff, n_embd), (n_ff, n_embd), (n_embd, n_ff)):
        for rows, cols in ((rows_b, rank), (rank, cols_a)):
            ng = (cols + group - 1) // group
            n += rows * ng * 2 + rows * ng * group // 2
    return n


def read_header(path):
    """The sidecar's header: None when there is no file (or no header yet); else a dict with fmt (1 or 2), header (bytes), and for LRC2 n_layers, n_expert,
    n_embd, n_ff, rank, fp (the identity); for LRC1 n_embd and n_ff are 2560 and 640 and the rest are None.  A file that is not a sidecar raises ValueError."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return None
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic == MAGIC1:
            return {"fmt": 1, "header": LRC1_HEADER, "n_layers": None, "n_expert": None, "n_embd": LRC1_EMBD, "n_ff": LRC1_FF, "rank": None, "fp": None}
        if magic != MAGIC2:
            raise ValueError("%s is not a low-rank copy file" % path)
        nl, ne, nd, nf, rank, fp_lo, fp_hi = struct.unpack("<7I", f.read(28))
    return {"fmt": 2, "header": LRC2_HEADER, "n_layers": nl, "n_expert": ne, "n_embd": nd, "n_ff": nf, "rank": rank, "fp": fp_lo | (fp_hi << 32)}


def check_append(hdr, n_layers, n_expert, n_embd, n_ff, rank, model_fp):
    """Refuses to append to an existing sidecar that is not this run's format, shape, rank and identity (hdr None: there is no file yet, nothing to check)."""
    if hdr is None:
        return
    if model_fp is None:
        if hdr["fmt"] == 2:
            raise ValueError("the sidecar is LRC2 (it names its model): pass the same --model-fp")
        if (n_embd, n_ff) != (LRC1_EMBD, LRC1_FF):
            raise ValueError("the sidecar is LRC1 (2560 x 640 only); this model is %d x %d: write LRC2 with --model-fp" % (n_embd, n_ff))
        return
    if hdr["fmt"] == 1:
        raise ValueError("the sidecar is LRC1 (no identity): this run would append LRC2 records to it; use a new --out")
    if (hdr["n_layers"], hdr["n_expert"], hdr["n_embd"], hdr["n_ff"]) != (n_layers, n_expert, n_embd, n_ff):
        raise ValueError("the sidecar is for %d layers, %d experts, %d x %d; this model is %d, %d, %d x %d"
                         % (hdr["n_layers"], hdr["n_expert"], hdr["n_embd"], hdr["n_ff"], n_layers, n_expert, n_embd, n_ff))
    if hdr["rank"] != rank:
        raise ValueError("the sidecar's rank is %d, this run's is %d" % (hdr["rank"], rank))
    if hdr["fp"] != model_fp:
        raise ValueError("the sidecar belongs to another model (identity %016x, this run %016x)" % (hdr["fp"], model_fp))


def read_records(path):
    """[(layer, expert, rank)] of a sidecar, in file order (a damaged tail is ignored)."""
    out = []
    hdr = read_header(path)
    if hdr is None:
        return out
    with open(path, "rb") as f:
        f.seek(hdr["header"])
        while True:
            h = f.read(8)
            if len(h) < 8:
                break
            layer, expert, rank, group = struct.unpack("<HHHH", h)
            f.seek(record_size(rank, hdr["n_embd"], hdr["n_ff"], group) - 8, 1)
            if f.tell() > os.path.getsize(path):    # a record cut short at the end: ignored
                break
            out.append((layer, expert, rank))
    return out


def read_skips(path, n_expert=None, model_fp=None):
    """{layer: np.array[n_expert]} from the engine's layer-skips.bin.  "LSK2" (layers, experts, u64 model identity, u32 [layers][experts]) is
    read only with the model's identity (model_fp, as the engine's INFO line prints it); the older "LSK1" (no identity) only for the shape that
    wrote it (LEGACY_LAYERS x LEGACY_EXPERTS, as learned_identity.hpp names it).  A file whose expert columns are not the model's is refused.
    n_expert None: the file's own columns are taken (the serve-side coverage check, which has no model shape; the fit tool passes the model's count)."""
    with open(path, "rb") as f:
        head = f.read(LSK2_HEADER)
        if len(head) < LSK1_HEADER:
            raise ValueError("%s is cut short" % path)
        magic, nl, ne = struct.unpack("<III", head[:LSK1_HEADER])
        if magic == LSK2_MAGIC:
            if len(head) < LSK2_HEADER:
                raise ValueError("%s is cut short" % path)
            fp = struct.unpack("<Q", head[LSK1_HEADER:LSK2_HEADER])[0]
            if model_fp is None or fp != model_fp:
                raise ValueError("%s was learned on another model (identity %s)" % (path, "%016x" % fp))
            data_at = LSK2_HEADER
        elif magic == LSK1_MAGIC:
            if (nl, ne) != (LEGACY_LAYERS, LEGACY_EXPERTS):
                raise ValueError("%s is the old format for another shape (%d layers, %d experts)" % (path, nl, ne))
            data_at = LSK1_HEADER
        else:
            raise ValueError("not a layer-skips.bin")
        if n_expert is None:
            n_expert = ne
        if ne != n_expert:
            raise ValueError("%s has %d expert columns, the model has %d experts (a skip file from another model)" % (path, ne, n_expert))
        f.seek(data_at)
        data = np.frombuffer(f.read(nl * ne * 4), dtype=np.uint32).reshape(nl, ne)
    return {l: data[l].copy() for l in range(nl)}


def model_shape(gguf_glob):
    """(n_expert, n_ff, n_embd, n_layers) of the model: the expert tensor's shape (gguf-py order: experts, expert FFN rows, hidden columns) and the
    number of blk.N.ffn_gate_exps.weight tensors over all the files."""
    from gguf import GGUFReader
    shape, layers = None, set()
    for p in sorted(glob.glob(gguf_glob)):
        for t in GGUFReader(p, "r").tensors:
            parts = t.name.split(".")
            if len(parts) == 4 and parts[0] == "blk" and parts[2:] == ["ffn_gate_exps", "weight"] and parts[1].isdigit():
                layers.add(int(parts[1]))
                if int(parts[1]) == 0:
                    shape = (int(t.shape[0]), int(t.shape[1]), int(t.shape[2]))
    if shape is None:
        raise ValueError("no blk.0.ffn_gate_exps.weight in %s" % gguf_glob)
    return shape + (len(layers),)


def pick_experts(counts, have, batch, cover):
    """The experts to fit in one layer: most-skipped first, those without a copy, until `cover` of the layer's skips is reached or `batch` experts are chosen.
    Returns (chosen, covered_share_after)."""
    total = float(counts.sum())
    if total <= 0:
        return [], 1.0
    done = float(sum(counts[e] for e in have))
    chosen = []
    for e in np.argsort(-counts.astype(np.int64), kind="stable"):
        if counts[e] == 0 or len(chosen) >= batch or done / total >= cover:
            break
        if int(e) in have:
            continue
        chosen.append(int(e))
        done += float(counts[e])
    return chosen, done / total


def fit_expert(deq, layer, e, X, rank):
    """The factors of one expert's three matrices against the activations X (n x n_embd, float32)."""
    import torch
    silu = lambda z: z / (1 + torch.exp(-z))
    Wg, Wu, Wd = (torch.from_numpy(deq("blk.%d.ffn_%s_exps.weight" % (layer, n), e)) for n in ("gate", "up", "down"))
    Xt = torch.from_numpy(X)
    H = silu(Xt @ Wg.T) * (Xt @ Wu.T)

    def one(M, Z):
        cov = Z.T @ Z / Z.shape[0]
        cov = cov + 1e-3 * float(torch.trace(cov)) / cov.shape[0] * torch.eye(cov.shape[0])
        L = torch.linalg.cholesky(cov)
        U, S, Vh = torch.linalg.svd(M @ L, full_matrices=False)
        return (U[:, :rank] * S[:rank]).numpy(), (Vh[:rank] @ torch.linalg.inv(L)).numpy()
    return {"gate": one(Wg, Xt), "up": one(Wu, Xt), "down": one(Wd, H)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--trace", required=True, nargs="+", help="router-input captures (STRATA_ROUTER_TRACE or the live capture's segments)")
    ap.add_argument("--skips", required=True, help="the engine's layer-skips.bin")
    ap.add_argument("--out", required=True, help="the sidecar (appended to)")
    ap.add_argument("--layers", required=True, help="comma separated layers that get copies")
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--batch", type=int, default=24, help="experts fitted per run, over all layers")
    ap.add_argument("--cover", type=float, default=0.9, help="stop adding to a layer once its copies cover this share of its skipped picks")
    ap.add_argument("--rows", type=int, default=700)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--model-fp", default=None, help="the model's identity as the engine prints it (hex, e.g. the predictor-<hex>.bin name): writes LRC2")
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(a.threads)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "predictor"))
    import trace_reader
    from gguf import GGUFReader, quants
    layers = [int(v) for v in a.layers.split(",")]
    model_fp = None
    if a.model_fp is not None:
        try:
            model_fp = int(a.model_fp, 16)
        except ValueError:
            sys.exit("lowrank_fit: --model-fp must be hex")
        if not 0 <= model_fp < 1 << 64:
            sys.exit("lowrank_fit: --model-fp must fit 64 bits")
    # the model's shape: the skip file's columns must be its experts, and the layers asked for must exist
    try:
        n_expert, n_ff, n_embd, n_layers = model_shape(a.gguf)
        skips = read_skips(a.skips, n_expert, model_fp)
        if max(layers) >= n_layers or min(layers) < 0:
            raise ValueError("--layers %s: the model has %d layers" % (a.layers, n_layers))
        if not 0 < a.rank <= min(n_embd, n_ff):
            raise ValueError("--rank %d: must be between 1 and %d" % (a.rank, min(n_embd, n_ff)))
        check_append(read_header(a.out), n_layers, n_expert, n_embd, n_ff, a.rank, model_fp)
        if model_fp is None and (n_embd, n_ff) != (LRC1_EMBD, LRC1_FF) and not os.path.exists(a.out):
            raise ValueError("this model is %d x %d: LRC1 is for 2560 x 640 only; pass --model-fp to write LRC2" % (n_embd, n_ff))
    except ValueError as e:
        sys.exit("lowrank_fit: %s" % e)
    have = {}
    for l, e, r in read_records(a.out):
        have.setdefault(l, set()).add(e)
    plan, cover_after = {}, {}
    budget = a.batch
    for l in layers:
        chosen, cov = pick_experts(skips.get(l, np.zeros(n_expert, dtype=np.uint32)), have.get(l, set()), budget, a.cover)
        plan[l], cover_after[l] = chosen, cov
        budget -= len(chosen)
    todo = [l for l in layers if plan[l]]
    t0 = time.time()
    if todo:
        tens = {}
        for p in sorted(glob.glob(a.gguf)):
            for t in GGUFReader(p, "r").tensors:
                tens[t.name] = t

        def deq(name, e=None):
            t = tens[name]
            d = t.data if e is None else t.data[e]
            if t.tensor_type.name == "F32":
                return np.array(d, dtype=np.float32)
            return quants.dequantize(np.asarray(d), t.tensor_type).astype(np.float32)
        X = {l: [] for l in todo}
        for tp in a.trace:
            for rec in trace_reader.iter_records(tp, want_x=True, hidden=n_embd):
                if rec["kind"] != "decode" or rec["layer"] not in X:
                    continue
                if rec["x"].shape[1] != n_embd:
                    sys.exit("lowrank_fit: the trace's hidden width is %d, the model's is %d" % (rec["x"].shape[1], n_embd))
                for i in range(rec["n_tok"]):
                    if len(X[rec["layer"]]) < a.rows:
                        X[rec["layer"]].append(rec["x"][i].copy())
            if all(len(v) >= a.rows for v in X.values()):
                break
        new = not os.path.exists(a.out)
        with open(a.out, "ab") as f:
            if new:
                if model_fp is None:
                    f.write(MAGIC1 + struct.pack("<I", 1))
                else:
                    f.write(MAGIC2 + struct.pack("<7I", n_layers, n_expert, n_embd, n_ff, a.rank, model_fp & 0xFFFFFFFF, model_fp >> 32))
            for l in todo:
                x = (np.stack(X[l]).astype(np.uint32) << 16).view(np.float32)
                for e in plan[l]:
                    f.write(pack_record(l, e, a.rank, fit_expert(deq, l, e, x, a.rank)))
                    f.flush()
                print("layer %d: %d copies added (%.0f s)" % (l, len(plan[l]), time.time() - t0), flush=True)
    covered = " ".join("%d:%.3f" % (l, cover_after[l]) for l in layers)
    print("COVERAGE %s | added %d | %.0f s" % (covered, sum(len(v) for v in plan.values()), time.time() - t0))


if __name__ == "__main__":
    main()
