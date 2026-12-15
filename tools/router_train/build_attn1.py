"""Extracts the attention-window rows of attn1/pairs_attn.rtr2 (35B, H = 2048, M = 40) into per-request shards, for the leak-free
sweep.  The 240 requests of this file are 240 different prompts (no two are prefix-related; checked by union-find over the
prefix relation: every request is its own text), so each request is one text.  A seeded subset of TEXTS is kept to stay under
the 1 GB budget: 100 texts for training and 30 texts for test (never in training).  Shards have the same layout as build_dataset.py
(x, w, ids, pos, tok, layer), one file per request, rows ordered by (layer, pos).  The file is streamed in one pass; a request's
rows are flushed when the next request starts.  Usage: see the systemd-run line in build_dataset.py.  Writes manifest2.json (all
requests of both sources, with source and text fields) into --out, after the D5 entries it reads from the existing manifest.json.
"""
import argparse, json, os, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "predictor"))
sys.path.insert(0, HERE)
import scan_rtr2 as S  # noqa: E402

ATTN = list(range(3, 40, 4))
MAX_BYTES = 1024 ** 3


def bf16_to_f16(u16):
    return ((u16.astype(np.uint32) << 16).view(np.float32)).astype(np.float16)


def extract(path, out_dir, H, keep, layers):
    """keep: the set of request ids to write.  Returns {request: {n_rows, n_tok, shard}} and the bytes written."""
    buf = np.memmap(path, dtype=np.uint8, mode="r")
    size = len(buf)
    off = 4
    cur_req = None
    rec = {}                  # layer -> dict(pos, tok, x, w, ids) for the current request
    entries, total = {}, 0
    rowdt = lambda kk: np.dtype([("pos", "<i4"), ("tok", "<i4"), ("x", "<u2", (H,)), ("ids", "<i2", (kk,))])

    def flush():
        nonlocal total
        if cur_req is None or cur_req not in keep or not rec:
            return
        arrs = {"layer": [], "pos": [], "tok": [], "ids": [], "w": [], "x": []}
        for l in layers:
            b = rec[l]
            n = len(b["pos"])
            arrs["layer"].append(np.full(n, l, np.int16)); arrs["pos"].append(b["pos"]); arrs["tok"].append(b["tok"])
            arrs["ids"].append(b["ids"]); arrs["w"].append(b["w"].astype(np.float16)); arrs["x"].append(b["x"])
        name = "a1_%03d.npz" % cur_req
        np.savez(os.path.join(out_dir, "shards", name), **{k: np.concatenate(v) for k, v in arrs.items()})
        p = os.path.join(out_dir, "shards", name)
        total += os.path.getsize(p)
        entries[cur_req] = {"n_rows": int(sum(len(rec[l]["pos"]) for l in layers)), "n_tok": int(len(rec[layers[0]]["pos"])),
                            "shard": name}

    while off + 8 <= size:
        step, layer, nt, k = struct.unpack_from("<IHBB", buf, off)
        if layer == 0xFFFF:
            off += 8 + 4 * nt
        elif layer == 0xFFFE:
            flush(); rec = {}
            cur_req = int(step)
            off += 12
        elif layer == 0xFFFD:
            req, _, lay, n, kk, _ = struct.unpack_from("<IHHHBB", buf, off)
            dt = rowdt(kk)
            body = off + 12
            end = body + n * dt.itemsize
            want = req in keep and lay in layers
            if want:
                rows = np.ndarray((n,), dtype=dt, buffer=buf, offset=body)
                pos = rows["pos"].copy(); tok = rows["tok"].copy()
                x = rows["x"].copy(); ids = rows["ids"].copy()
            off = end
            mp = None
            if off + 12 <= size and struct.unpack_from("<H", buf, off + 4)[0] == 0xFFFC:
                nm = struct.unpack_from("<H", buf, off + 8)[0]
                off += 12 + nm * (8 + 2 * H)
            if off + 12 <= size and struct.unpack_from("<H", buf, off + 4)[0] == 0xFFF9:
                na, mw = struct.unpack_from("<HH", buf, off + 8)
                if want:
                    arows = np.ndarray((na,), dtype=np.dtype([("pos", "<i4"), ("tok", "<i4"), ("w", "<f4", (mw,))]),
                                       buffer=buf, offset=off + 12)
                    if np.array_equal(arows["pos"], pos):
                        rec[lay] = dict(pos=pos, tok=tok, x=bf16_to_f16(x), w=arows["w"].copy(), ids=ids)
                off += 12 + na * (8 + 4 * mw)
        elif layer in (0xFFFA, 0xFFFB):
            raise ValueError("GRAD record: not expected in attn1")
        else:
            off += 8 + nt * (2 * H + 2 * k)
    flush()
    return entries, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default="/mnt/nvme/strata-data/qdh/router/attn1/pairs_attn.rtr2")
    ap.add_argument("--out", default="/mnt/nvme/strata-data/qdh/router/train")
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--train-texts", type=int, default=100)
    ap.add_argument("--test-texts", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "shards"), exist_ok=True)
    scan = S.scan(a.trace, a.hidden)
    reqs = sorted(scan["tokens"])
    rng = np.random.default_rng(a.seed)
    pick = [reqs[i] for i in rng.permutation(len(reqs))[: a.train_texts + a.test_texts]]
    train_ids = sorted(pick[: a.train_texts]); test_ids = sorted(pick[a.train_texts:])
    entries, total = extract(a.trace, a.out, a.hidden, set(pick), ATTN)
    if total > MAX_BYTES:
        raise SystemExit("attn1 shards are %d bytes, over the 1 GB budget" % total)
    man_path = os.path.join(a.out, "manifest.json")
    base = json.load(open(man_path))
    m2 = {"layers": base["layers"], "k": base["k"], "hidden": a.hidden, "window_M": 40, "trace_d5": base["trace"],
          "trace_a1": a.trace, "attn1_seed": a.seed, "attn1_train_texts": train_ids, "attn1_test_texts": test_ids,
          "shard_bytes_attn1": total, "requests": {}}
    for q, v in base["requests"].items():       # the 5-text data: text = its prefix group (verified by build_check)
        m2["requests"]["d5_%s" % q] = {"source": "d5", "text": "d5_%d" % ((int(q) - 1) // 4), "shard": v["shard"],
                                       "n_prompt": v["n_prompt"]}
    for q, e in entries.items():
        split_tag = "a1_test" if q in test_ids else "a1_train"
        m2["requests"]["a1_%d" % q] = {"source": "a1", "text": "a1_%d" % q, "shard": e["shard"], "n_tok": e["n_tok"],
                                       "n_rows": e["n_rows"], "a1_role": split_tag}
    with open(os.path.join(a.out, "manifest2.json"), "w") as f:
        json.dump(m2, f, indent=1, sort_keys=True)
    print("attn1 requests written", len(entries), "bytes", total, "train texts", len(train_ids), "test texts", len(test_ids))


if __name__ == "__main__":
    main()
