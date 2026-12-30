#!/usr/bin/env python3
"""test_d_ring.py - held-out-by-request test: can the D-ring predictor match/beat the built-in la_learn?

Split: train on the OLDEST 80% of requests, test on the NEWEST 20% (kills the interleaved-holdout leakage).
For each lead d in {1, 2, 4}: train a ridge regression on layer l-d's top-32 logits + id-multi-hot (544-d)
-> layer l's top-8 multi-hot (512-d). Evaluate top-1 hit rate + top-8 overlap on the test requests.
Compare to:
  - the built-in la_learn's top-1 hit rate (from lan_server.log: 86.4%/81.8%/59.1% at d=1/2/4)
  - the majority-expert baseline (each layer's 8 most-used experts from the train split, scored on test)
"""
import sys, os, struct, numpy as np
from collections import defaultdict
sys.path.insert(0, '/home/Projects/hotrod/Strata-living-model/serve')
from capture_format import read_header, read_records, is_segment_name

CAP = '/mnt/nvme/strata-data/capture'
TOP_K = 8
N_EXPERTS = 512
N_LAYERS = 40
LEADS = [1, 2, 4]
RIDGE = 1.0

# --- read all D records, grouped by (req, ord) -> {layer: (top32_logits[32], ids[32])} ---
print("reading ring...", flush=True)
groups = defaultdict(dict)
n = 0
for name in os.listdir(CAP):
    p = os.path.join(CAP, name)
    if not (is_segment_name(name) or name.endswith('.part')):
        continue
    with open(p, 'rb') as f:
        try:
            read_header(f)
        except Exception:
            continue
        for kind, meta, arrays in read_records(f):
            if kind != 'D':
                continue
            groups[(meta['req'], meta['ord'])][meta['layer']] = (
                np.asarray(arrays['logits'], dtype=np.float32),
                np.asarray(arrays['ids'], dtype=np.int32),
            )
            n += 1
print(f"  {n} D records in {len(groups)} decode steps", flush=True)

# --- split by request: oldest 80% train, newest 20% test ---
reqs = sorted(set(r for (r, _) in groups))
n_test = max(1, len(reqs) // 5)
test_reqs = set(reqs[-n_test:])
train_reqs = set(reqs[:-n_test])
print(f"train: {len(train_reqs)} requests, test: {len(test_reqs)} requests ({sorted(test_reqs)})", flush=True)

# --- build training rows: for each lead d, layer l, input = layer l-d's top32 logits + id-multi-hot, target = layer l's top8 multi-hot ---
def encode(logits, ids):
    # 544-d input: 32 logits + 512-d id multi-hot (top-32 expert ids as a sparse multi-hot over 512)
    mh = np.zeros(N_EXPERTS, dtype=np.float32)
    mh[ids] = 1.0
    return np.concatenate([logits, mh])

def target(ids):
    y = np.zeros(N_EXPERTS, dtype=np.float32)
    y[ids[:TOP_K]] = 1.0
    return y

# majority-expert baseline per layer (from train split)
majority_top8 = {}
for l in range(N_LAYERS):
    counts = np.zeros(N_EXPERTS)
    for (r, o), lay in groups.items():
        if r not in train_reqs or l not in lay:
            continue
        _, ids = lay[l]
        for e in ids[:TOP_K]:
            counts[e] += 1
    majority_top8[l] = set(np.argsort(-counts)[:TOP_K].tolist())

# --- for each lead, train + evaluate ---
results = {}
for d in LEADS:
    train_rows = defaultdict(list)
    test_rows = defaultdict(list)
    for (r, o), lay in groups.items():
        for l in range(d, N_LAYERS):
            src = l - d
            if src not in lay or l not in lay:
                continue
            logits_s, ids_s = lay[src]
            _, ids_t = lay[l]
            X = encode(logits_s, ids_s)
            Y = target(ids_t)
            if r in train_reqs:
                train_rows[l].append((X, Y))
            else:
                test_rows[l].append((X, Y, ids_t))
    # train per layer
    top1_hits = []
    top8_overlaps = []
    maj_overlaps = []
    for l in range(d, N_LAYERS):
        if l not in train_rows or not train_rows[l]:
            continue
        X = np.stack([r[0] for r in train_rows[l]])
        Y = np.stack([r[1] for r in train_rows[l]])
        mu = X.mean(0); sd = X.std(0); sd[sd < 1e-6] = 1.0
        Xs = (X - mu) / sd
        ybar = Y.mean(0); Yc = Y - ybar
        n_tr = len(Xs)
        G = Xs.T @ Xs + RIDGE * n_tr * np.eye(Xs.shape[1])
        B = np.linalg.solve(G, Xs.T @ Yc)
        # evaluate on test
        for Xt, Yt, ids_t in test_rows.get(l, []):
            xs = (Xt - mu) / sd
            pred = xs @ B + ybar
            top1_pred = np.argmax(pred)
            top1_act = ids_t[0]
            top1_hits.append(1.0 if top1_pred == top1_act else 0.0)
            pred_top8 = set(np.argsort(-pred)[:TOP_K].tolist())
            act_top8 = set(ids_t[:TOP_K].tolist())
            top8_overlaps.append(len(pred_top8 & act_top8) / TOP_K)
            maj_overlaps.append(len(majority_top8[l] & act_top8) / TOP_K)
    if top1_hits:
        results[d] = {
            'top1': float(np.mean(top1_hits)),
            'top8': float(np.mean(top8_overlaps)),
            'maj_top8': float(np.mean(maj_overlaps)),
            'n_test': len(top1_hits),
        }
        print(f"  d={d}: top-1 hit {results[d]['top1']*100:.1f}%  top-8 overlap {results[d]['top8']*100:.1f}%  "
              f"majority top-8 {results[d]['maj_top8']*100:.1f}%  (n={results[d]['n_test']})", flush=True)

# --- compare to the built-in (from lan_server.log, latest line) ---
print("\n=== comparison ===")
builtin_top1 = {1: 86.4, 2: 81.8, 4: 59.1}  # from lan_server.log latest line
for d in LEADS:
    if d in results:
        r = results[d]
        b = builtin_top1[d]
        delta = r['top1'] * 100 - b
        verdict = "D-ring WINS" if delta > 0 else "built-in wins"
        print(f"  d={d}: D-ring top-1 {r['top1']*100:.1f}% vs built-in top-1 {b:.1f}%  ({delta:+.1f} pts) -> {verdict}")
        print(f"         D-ring top-8 overlap {r['top8']*100:.1f}% vs majority {r['maj_top8']*100:.1f}%")