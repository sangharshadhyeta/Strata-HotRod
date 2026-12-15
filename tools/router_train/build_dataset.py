"""Streams an RTR2 router trace (STRATA_ROUTER_TRACE_ATTNW recording) into compact per-request shards for the window chooser.

For every prompt token row of every ATTENTION layer (3, 7, ..., 39 by default) the shard keeps:
  x    float16 [n, H]    the router input of that layer at that token (bf16 in the trace, stored as float16)
  w    float16 [n, M]    the head-mean attention window of that token at that layer (M = 40 positions, oldest first)
  ids  int16   [n, k]    the model's own router top-k at that token and layer (the labels are these choices, no house rewards)
  pos  int32   [n]       absolute position in the conversation (checked to be consecutive within a (request, layer) block)
  tok  int32   [n]       the token id
  layer int16  [n]       the layer index
Rows are ordered by (layer, pos), so the rows of one (request, layer) block are contiguous.

Also written once: router_w.npz, the model's own router matrix of each attention layer (float32 [L, E, H], read from the GGUF
tensors blk.<l>.ffn_gate_inp.weight, F32), which the window chooser starts from; and manifest.json, with the request split
(seeded, by request, never by row), the row counts, and the sanity checks (router matrix reproduces the recorded top-k).

Usage:
  systemd-run --scope -q -p MemoryMax=2500M -p MemorySwapMax=0 nice -n 10 env OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= \
    /usr/bin/python3 tools/router_train/build_dataset.py --trace <trace.rtr2> --gguf <first GGUF shard> --out <dir>
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "predictor"))
import trace_reader as tr  # noqa: E402

ATTN_LAYERS = list(range(3, 40, 4))      # 3, 7, ..., 39: the ten attention layers of the 35B
WINDOW_M = 40
MAX_BYTES = 3 * 1024 ** 3                # the whole dataset must stay under this (the disk budget of the task)


def split_requests(requests, seed, n_val=3, n_test=3):
    """Seeded split by request: returns {'train': [...], 'val': [...], 'test': [...]} (sorted lists of request ids)."""
    rng = np.random.default_rng(seed)
    order = sorted(requests)
    perm = [order[i] for i in rng.permutation(len(order))]
    test = sorted(perm[:n_test])
    val = sorted(perm[n_test:n_test + n_val])
    train = sorted(perm[n_test + n_val:])
    return {"train": train, "val": val, "test": test}


def load_router_matrices(gguf_path, layers):
    """The model's own router matrices, float32 [L, E, H] (GGUF tensors blk.<l>.ffn_gate_inp.weight, read with the gguf package)."""
    from gguf import GGUFReader
    want = {"blk.%d.ffn_gate_inp.weight" % l: l for l in layers}
    out = {}
    reader = GGUFReader(gguf_path, "r")
    for t in reader.tensors:
        if t.name in want:
            if str(t.tensor_type) != "GGMLQuantizationType.F32":
                raise ValueError("router %s is %s, expected F32" % (t.name, t.tensor_type))
            out[want[t.name]] = np.array(t.data, dtype=np.float32).reshape(t.data.shape)
    missing = [l for l in layers if l not in out]
    if missing:
        raise ValueError("router tensors not found in %s for layers %s" % (gguf_path, missing))
    return np.stack([out[l] for l in layers])


def build(trace, out_dir, gguf, hidden, layers, seed, check_rows=256):
    os.makedirs(os.path.join(out_dir, "shards"), exist_ok=True)
    layer_set = set(layers)
    blocks = {}        # (request, layer) -> dict of lists
    attn_seen = {}
    k_seen, n_prompt = set(), {}
    for r in tr.iter_records(trace, want_x=True, hidden=hidden):
        if r["kind"] == "request":
            n_prompt[r["request"]] = r["n_prompt"]
            continue
        if r["kind"] != "prefill" or r["layer"] not in layer_set or "attnw" not in r:
            continue
        key = (r["request"], r["layer"])
        if key in blocks:
            raise ValueError("second attention block for request %d layer %d" % key)
        pos = r["pos"]
        if len(pos) and not np.array_equal(pos, np.arange(pos[0], pos[0] + len(pos))):
            raise ValueError("positions not consecutive in request %d layer %d" % key)
        k_seen.add(int(r["k"]))
        blocks[key] = dict(x=tr.bf16_to_f32(r["x"]), w=r["attnw"], ids=r["ids"], pos=pos, tok=r["tok"])
        attn_seen[r["layer"]] = attn_seen.get(r["layer"], 0) + 1
    requests = sorted({q for q, _ in blocks})
    if not requests or set(attn_seen) != layer_set:
        raise ValueError("trace has no attention-window blocks for layers %s (found %s)" % (sorted(layer_set), sorted(attn_seen)))
    if len(k_seen) != 1:
        raise ValueError("top-k differs between records: %s" % sorted(k_seen))
    k = k_seen.pop()
    split = split_requests(requests, seed)
    stats = {"x_max_abs": 0.0, "x_nonfinite": 0, "w_nonfinite": 0, "rows": 0}
    shard_files = {}
    for q in requests:
        arrs = {"layer": [], "pos": [], "tok": [], "ids": [], "w": [], "x": []}
        for l in layers:
            b = blocks[(q, l)]
            n = len(b["pos"])
            xf = b["x"].astype(np.float32)
            stats["x_max_abs"] = max(stats["x_max_abs"], float(np.abs(xf).max()) if n else 0.0)
            stats["x_nonfinite"] += int((~np.isfinite(xf)).sum())
            stats["w_nonfinite"] += int((~np.isfinite(b["w"])).sum())
            if np.abs(xf).max() > 65000:
                raise ValueError("router input does not fit float16 (request %d layer %d)" % (q, l))
            arrs["layer"].append(np.full(n, l, np.int16))
            arrs["pos"].append(b["pos"].astype(np.int32))
            arrs["tok"].append(b["tok"].astype(np.int32))
            arrs["ids"].append(b["ids"].astype(np.int16))
            arrs["w"].append(b["w"].astype(np.float16))
            arrs["x"].append(xf.astype(np.float16))
            stats["rows"] += n
        name = "req%03d.npz" % q
        path = os.path.join(out_dir, "shards", name)
        np.savez(path, **{kk: np.concatenate(v) for kk, v in arrs.items()})
        shard_files[q] = name
        del arrs
    total = sum(os.path.getsize(os.path.join(out_dir, "shards", f)) for f in shard_files.values())
    if total > MAX_BYTES:
        raise ValueError("shards are %d bytes, over the 3 GB budget" % total)
    # sanity: the model's own router reproduces the recorded top-k on a few rows of each attention layer
    W = load_router_matrices(gguf, layers)
    np.savez(os.path.join(out_dir, "router_w.npz"), W=W, layers=np.array(layers, np.int16))
    agree = {}
    for li, l in enumerate(layers):
        q = requests[0]
        b = blocks[(q, l)]
        xs = b["x"][:check_rows].astype(np.float32)
        top = np.argsort(-(xs @ W[li].T), axis=1)[:, :k]
        hit = [len(set(top[i]) & set(b["ids"][i].tolist())) / k for i in range(len(xs))]
        agree[str(l)] = round(float(np.mean(hit)), 4)
    manifest = {"trace": trace, "gguf": gguf, "hidden": hidden, "k": k, "window_M": WINDOW_M, "layers": layers, "seed": seed,
                "requests": {str(q): {"n_prompt": n_prompt.get(q), "rows_per_layer": int(len(blocks[(q, layers[0])]["pos"])),
                                      "shard": shard_files[q], "split": next(s for s in split if q in split[s])} for q in requests},
                "split": {s: v for s, v in split.items()}, "rows_total": stats["rows"], "shard_bytes_total": total,
                "x_max_abs": stats["x_max_abs"], "x_nonfinite": stats["x_nonfinite"], "w_nonfinite": stats["w_nonfinite"],
                "router_topk_agreement_first_%d_rows" % check_rows: agree}
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--gguf", required=True, help="the first GGUF shard of the model (router matrices)")
    ap.add_argument("--out", default="/mnt/nvme/strata-data/qdh/router/train")
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--layers", default=",".join(map(str, ATTN_LAYERS)))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    layers = [int(x) for x in a.layers.split(",")]
    m = build(a.trace, a.out, a.gguf, a.hidden, layers, a.seed)
    print(json.dumps({k: m[k] for k in ("rows_total", "shard_bytes_total", "split", "x_max_abs", "x_nonfinite", "w_nonfinite", "k")}))
    print({k: v for k, v in m.items() if k.startswith("router_topk")})


if __name__ == "__main__":
    main()
