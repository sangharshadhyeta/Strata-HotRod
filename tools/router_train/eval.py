"""Evaluates the window chooser on held-out requests against the baselines, with recall@N and a RAM/VRAM placement simulation.

Methods (all scored on the same rows; N in 8, 16, 32, 64):
  attn      the window chooser with the attention window (adapter_W<w>)           [the model]
  x_only    the same chooser with w = 0 (adapter_W<w>_noattn), if trained           [the attention question]
  freq      (a) the experts a layer used most in the TRAIN requests (counts per layer, the same ranking for every row)
  own       (b) the model's own router scores W_r x_t at the same token (its top-8 are the picks of token t; N > 8 ranks the rest)
Recall (per row with a full window): |true window set and top-N| / |true window set|, the true set = the union of the picks of
t+1..t+W of the same request and layer, averaged over rows.

Placement (per request, layer, cold start): windows of W tokens; at the start token s the method picks its top-N set (cache of N
experts for that layer); the picks of tokens s+1..s+W are checked: hit if in the set, miss otherwise. The same accesses (the picks
of the tokens covered by the windows) are replayed through an LRU cache of N experts, every access a hit or a miss (a miss loads
the expert and evicts the least recently used one). Reported: miss rate = misses / accesses (8 accesses per token).

Usage:
  systemd-run --scope -q -p MemoryMax=2500M -p MemorySwapMax=0 nice -n 10 env OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= \
    /usr/bin/python3 tools/router_train/eval.py --window 4 --split test
"""
import argparse, json, os, sys
from collections import OrderedDict

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import load_adapter, window_targets, N_EXPERTS  # noqa: E402
from train import recall_at_n, DEFAULT_DATA, adapter_prefix  # noqa: E402

NS = (8, 16, 32, 64)


def topn_mask_list(scores, n):
    return torch.topk(scores, n, dim=1).indices.numpy()


def lru_misses(picks_seq, n):
    """picks_seq: list of per-token pick arrays (in order). Returns (misses, accesses) for an LRU cache of n experts."""
    cache = OrderedDict()
    misses = acc = 0
    for picks in picks_seq:
        for e in picks:
            acc += 1
            e = int(e)
            if e in cache:
                cache.move_to_end(e)
            else:
                misses += 1
                if len(cache) >= n:
                    cache.popitem(last=False)
                cache[e] = True
    return misses, acc


def freq_counts(data_dir, man, layers, split="train"):
    counts = np.zeros((len(layers), N_EXPERTS), np.float64)
    for q, v in man["requests"].items():
        if v["split"] != split:
            continue
        z = np.load(os.path.join(data_dir, "shards", v["shard"]))
        for li, l in enumerate(layers):
            ids = z["ids"][z["layer"] == l].astype(np.int64).ravel()
            counts[li] += np.bincount(ids, minlength=N_EXPERTS)
    return counts


def evaluate(data_dir, window, split, adapters, layers, W_r):
    man = json.load(open(os.path.join(data_dir, "manifest.json")))
    freq = freq_counts(data_dir, man, layers)
    methods = {k: None for k in adapters}
    methods["freq"] = None
    methods["own"] = None
    models = {}
    for name, prefix in adapters.items():
        if prefix and os.path.exists(prefix + ".json"):
            m, desc = load_adapter(prefix, W_r)
            m.eval()
            models[name] = (m, desc)
    names = list(models) + ["freq", "own"]
    rec = {nm: {n: [0.0, 0] for n in NS} for nm in names}
    plc = {nm: {n: [0, 0] for n in NS} for nm in names + ["lru"]}
    reqs = sorted(int(q) for q, v in man["requests"].items() if v["split"] == split)
    for q in reqs:
        z = np.load(os.path.join(data_dir, "shards", man["requests"][str(q)]["shard"]))
        for li, l in enumerate(layers):
            rows = np.nonzero(z["layer"] == l)[0]
            x = torch.from_numpy(z["x"][rows].astype(np.float32))
            w = torch.from_numpy(z["w"][rows].astype(np.float32))
            ids = z["ids"][rows]
            n = len(rows)
            valid, Y = window_targets(ids, np.full(n, n - 1), window)
            Yt = torch.from_numpy(Y[valid].astype(np.int64))
            scores = {}
            with torch.no_grad():
                for nm, (m, _) in models.items():
                    scores[nm] = m(li, x, w)[0]
                scores["freq"] = torch.from_numpy(np.tile(freq[li].astype(np.float32), (n, 1)))
                scores["own"] = x @ torch.from_numpy(W_r[li]).T
            for nm in names:
                r = recall_at_n(scores[nm][torch.from_numpy(valid)], Yt, NS)
                for N in NS:
                    rec[nm][N][0] += r[N] * int(valid.sum()); rec[nm][N][1] += int(valid.sum())
            # placement: windows start at 0, W, 2W, ...; a window needs its W tokens inside the block
            starts = [s for s in range(0, n, window) if s + window <= n - 1]
            covered = [p for s in starts for p in range(s + 1, s + window + 1)]
            seq = [ids[p] for p in covered]
            for N in NS:
                for nm in names:
                    top = torch.topk(scores[nm], N, dim=1).indices.numpy()
                    miss = acc = 0
                    for s in starts:
                        pset = set(top[s].tolist())
                        for p in range(s + 1, s + window + 1):
                            for e in ids[p]:
                                acc += 1
                                miss += int(int(e) not in pset)
                    plc[nm][N][0] += miss; plc[nm][N][1] += acc
                lm, la = lru_misses(seq, N)
                plc["lru"][N][0] += lm; plc["lru"][N][1] += la
    out = {"window": window, "split": split, "layers": layers, "requests": reqs, "methods": names,
           "recall": {nm: {str(N): rec[nm][N][0] / max(rec[nm][N][1], 1) for N in NS} for nm in names},
           "rows_scored": {nm: rec[nm][NS[0]][1] for nm in names},
           "miss_rate": {nm: {str(N): plc[nm][N][0] / max(plc[nm][N][1], 1) for N in NS} for nm in names + ["lru"]},
           "accesses": {str(N): plc["lru"][N][1] for N in NS},
           "adapters": {nm: {"prefix": adapters[nm], "best_step": models[nm][1]["best_step"],
                             "best_val_score": models[nm][1]["best_val_score"]} for nm in models}}
    return out


def table(res):
    cols = ["method"] + ["R@%d" % n for n in NS] + ["miss@%d" % n for n in NS]
    lines = ["window W=%d, split=%s, requests %s, layers %s" % (res["window"], res["split"], res["requests"], res["layers"]),
             "recall@N = share of the true window set in the predicted top-N (mean over rows); miss = placement miss rate (lower is better)",
             "  ".join("%-12s" % c for c in cols)]
    for nm in res["methods"]:
        row = [nm] + ["%.4f" % res["recall"][nm][str(n)] for n in NS] + ["%.4f" % res["miss_rate"][nm][str(n)] for n in NS]
        lines.append("  ".join("%-12s" % c for c in row))
    row = ["lru"] + ["-" for _ in NS] + ["%.4f" % res["miss_rate"]["lru"][str(n)] for n in NS]
    lines.append("  ".join("%-12s" % c for c in row))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--window", type=int, required=True, choices=[1, 4, 8])
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--out", default=None, help="output stem (default <data>/eval_W<w>_<split>)")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    man = json.load(open(os.path.join(a.data, "manifest.json")))
    rw = np.load(os.path.join(a.data, "router_w.npz"))
    W_r, layers = rw["W"], man["layers"]
    adapters = {"attn": adapter_prefix(os.path.join(a.data, "ckpt", "W%d" % a.window), a.window, False),
                "x_only": adapter_prefix(os.path.join(a.data, "ckpt", "W%d_noattn" % a.window), a.window, True)}
    adapters = {k: v for k, v in adapters.items()}
    res = evaluate(a.data, a.window, a.split, adapters, layers, W_r)
    stem = a.out or os.path.join(a.data, "eval_W%d_%s" % (a.window, a.split))
    with open(stem + ".json", "w") as f:
        json.dump(res, f, indent=1, sort_keys=True)
    txt = table(res)
    with open(stem + ".txt", "w") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
