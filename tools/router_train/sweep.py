"""Leak-free sweep of the window chooser: one (setting, fold, seed, window) per call.  Trains the attention model and the x-only
model with the same data, folds and seed, evaluates both and the baselines on the held-out TEXT, and appends one JSON line to
the results file.

Texts: the 5 texts of the attnw_test data (d5_0..d5_4: requests 1-4, 5-8, 9-12, 13-16, 17-20; each text = 4 prefixes, verified
by prefix relation) and the attn1 texts (a1_<request>: one request per text, verified: no two prefix-related).  A text is always
on ONE side of a split (all of its requests together).

Settings:
  cv5 (leave-one-text-out over the 5 texts): fold k: test = d5_k; validation = d5_(k+1)%5; train = the other 3 d5 texts.
  mix (5 texts + attn1): fold k: test = d5_k and the 30 attn1 test texts (never in training); validation = d5_(k+1)%5;
      train = the other 3 d5 texts and the 100 attn1 train texts.

Early stop on the validation text (mean recall over N, min delta 1e-3, patience 12 evaluations of 500 steps). The best state is
kept in memory; nothing is checkpointed (the sweep writes only the results line).

Usage (under the resource limits):
  systemd-run --scope -q -p MemoryMax=2500M -p MemorySwapMax=0 nice -n 10 env OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= \
    /usr/bin/python3 tools/router_train/sweep.py --setting mix --fold 0 --seed 0 --window 4
"""
import argparse, json, os, sys, time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "predictor"))
from model import WindowChooser, window_targets, N_EXPERTS  # noqa: E402
from train import Schedule, train_step, evaluate, recall_at_n, trainable_state, NS  # noqa: E402
from eval import lru_misses  # noqa: E402

DATA = "/mnt/nvme/strata-data/qdh/router/train"
RESULTS = os.path.join(DATA, "sweep", "results.jsonl")


def load_manifest(data):
    return json.load(open(os.path.join(data, "manifest2.json")))


def folds(man, setting, fold):
    reqs = man["requests"]
    d5_text = lambda k: [q for q, v in reqs.items() if v["source"] == "d5" and v["text"] == "d5_%d" % k]
    test_t, val_t = fold, (fold + 1) % 5
    train_t = [t for t in range(5) if t not in (test_t, val_t)]
    out = {"test_d5": d5_text(test_t), "val": d5_text(val_t), "train": [q for t in train_t for q in d5_text(t)], "test_a1": []}
    if setting == "mix":
        out["train"] += [q for q, v in reqs.items() if v["source"] == "a1" and v.get("a1_role") == "a1_train"]
        out["test_a1"] = [q for q, v in reqs.items() if v["source"] == "a1" and v.get("a1_role") == "a1_test"]
    elif setting != "cv5":
        raise ValueError(setting)
    out["test_text"] = {"d5_text": "d5_%d" % test_t, "val_text": "d5_%d" % val_t, "train_texts": ["d5_%d" % t for t in train_t]}
    return out


def request_blocks(data, man, key, W, layers):
    """Per layer of one request: x f16 [n,H], w f16 [n,M], ids int16 [n,k], tok, pos; the full rows (no window cut)."""
    z = np.load(os.path.join(data, "shards", man["requests"][key]["shard"]))
    out = []
    for l in layers:
        rows = np.nonzero(z["layer"] == l)[0]
        out.append(dict(x=z["x"][rows], w=z["w"][rows], ids=z["ids"][rows], tok=z["tok"][rows], pos=z["pos"][rows]))
    return out


def window_blocks(data, man, keys, W, layers):
    """Training/validation blocks: valid rows (whole window inside the request block) with multi-hot targets, per layer."""
    out = [dict(x=[], w=[], Y=[]) for _ in layers]
    for key in keys:
        for li, rb in enumerate(request_blocks(data, man, key, W, layers)):
            n = len(rb["ids"])
            valid, Y = window_targets(rb["ids"], np.full(n, n - 1), W)
            out[li]["x"].append(rb["x"][valid]); out[li]["w"].append(rb["w"][valid]); out[li]["Y"].append(Y[valid])
    for d in out:
        for kk in d:
            d[kk] = np.concatenate(d[kk]) if d[kk] else np.zeros((0,), np.float32)
    return out


def fit(model, train, val, seed, max_steps, batch, lr, eval_every=500, patience=12, min_delta=1e-3):
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    sched = Schedule([len(d["x"]) for d in train], batch, seed)
    best = {"score": -1.0, "step": 0}
    best_params = None
    bad, step = 0, 0
    hist = []
    while step < max_steps:
        k, idx = sched.batch_at(step)
        train_step(model, opt, train, k, idx)
        step += 1
        if step % eval_every == 0 or step == max_steps:
            ev = evaluate(model, val)
            prev = best["score"]
            if ev["score"] > prev:
                best = {"score": ev["score"], "step": step}
                best_params = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
            significant = ev["score"] > prev + min_delta
            bad = 0 if significant else bad + 1
            hist.append((step, round(ev["loss"], 5), round(ev["score"], 5)))
            if bad >= patience:
                break
    with torch.no_grad():
        named = dict(model.named_parameters())
        for n, v in best_params.items():
            named[n].copy_(v)
    return best, hist, step


def placement(scores_by_method, ids, window, N_list):
    """Per method and N: (misses, accesses) of the window placement on one request-layer block, and the LRU reference."""
    res = {}
    n = len(ids)
    starts = [s for s in range(0, n, window) if s + window <= n - 1]
    covered = [p for s in starts for p in range(s + 1, s + window + 1)]
    seq = [ids[p] for p in covered]
    for N in N_list:
        for nm, sc in scores_by_method.items():
            top = torch.topk(sc, N, dim=1).indices.numpy()
            miss = acc = 0
            for s in starts:
                pset = set(top[s].tolist())
                for p in range(s + 1, s + window + 1):
                    for e in ids[p]:
                        acc += 1
                        miss += int(int(e) not in pset)
            res.setdefault((nm, N), [0, 0])
            res[(nm, N)][0] += miss; res[(nm, N)][1] += acc
        lm, la = lru_misses(seq, N)
        res.setdefault(("lru", N), [0, 0])
        res[("lru", N)][0] += lm; res[("lru", N)][1] += la
    return res


@torch.no_grad()
def score_keys(models, man, data, keys, W, layers, W_r, freq, window):
    """Recall and placement for the test keys (pooled rows).  Returns dict with recall sums and placement sums per method."""
    rec, plc, nrows, nreq = {}, {}, 0, 0
    for key in keys:
        nreq += 1
        for li, rb in enumerate(request_blocks(data, man, key, window, layers)):
            x = torch.from_numpy(rb["x"].astype(np.float32))
            w = torch.from_numpy(rb["w"].astype(np.float32))
            n = len(rb["ids"])
            valid, Y = window_targets(rb["ids"], np.full(n, n - 1), window)
            Yt = torch.from_numpy(Y[valid].astype(np.int64))
            sc = {}
            for nm, m in models.items():
                sc[nm] = m(li, x, w)[0]
            sc["freq"] = torch.from_numpy(np.tile(freq[li].astype(np.float32), (n, 1)))
            sc["own"] = x @ torch.from_numpy(W_r[li]).T
            nv = int(valid.sum())
            nrows += nv
            for nm in sc:
                r = recall_at_n(sc[nm][torch.from_numpy(valid)], Yt, NS)
                for N in NS:
                    rec.setdefault((nm, N), [0.0, 0])
                    rec[(nm, N)][0] += r[N] * nv; rec[(nm, N)][1] += nv
            for (nm, N), (mi, ac) in placement(sc, rb["ids"], window, NS).items():
                plc.setdefault((nm, N), [0, 0])
                plc[(nm, N)][0] += mi; plc[(nm, N)][1] += ac
    out = {"rows": nrows, "requests": nreq, "recall": {}, "miss": {}}
    for (nm, N), (s, c) in rec.items():
        out["recall"].setdefault(nm, {})[str(N)] = s / max(c, 1)
    for (nm, N), (m, a) in plc.items():
        out["miss"].setdefault(nm, {})[str(N)] = m / max(a, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--setting", required=True, choices=["cv5", "mix"])
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--window", type=int, required=True, choices=[1, 4, 8])
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--max-steps", type=int, default=30000)
    ap.add_argument("--results", default=RESULTS)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    t0 = time.time()
    man = load_manifest(a.data)
    layers = man["layers"]
    rw = np.load(os.path.join(a.data, "router_w.npz"))
    W_r = rw["W"]
    F = folds(man, a.setting, a.fold)
    train = window_blocks(a.data, man, F["train"], a.window, layers)
    val = window_blocks(a.data, man, F["val"], a.window, layers)
    counts = np.zeros((len(layers), N_EXPERTS), np.float64)
    for key in F["train"]:
        z = np.load(os.path.join(a.data, "shards", man["requests"][key]["shard"]))
        for li, l in enumerate(layers):
            counts[li] += np.bincount(z["ids"][z["layer"] == l].astype(np.int64).ravel(), minlength=N_EXPERTS)
    res = {"setting": a.setting, "fold": a.fold, "seed": a.seed, "window": a.window, "texts": F["test_text"],
           "train_requests": len(F["train"]), "train_rows": int(sum(len(d["x"]) for d in train)),
           "val_rows": int(sum(len(d["x"]) for d in val)), "test_d5_requests": F["test_d5"], "test_a1_requests": F["test_a1"],
           "models": {}}
    trained = {}
    for name, noattn in (("attn", False), ("x_only", True)):
        torch.manual_seed(a.seed)
        m = WindowChooser(W_r, use_attn=not noattn, rank=a.rank)
        best, hist, steps = fit(m, train, val, a.seed, a.max_steps, a.batch, a.lr)
        m.eval()
        trained[name] = m
        res["models"][name] = {"best_step": best["step"], "best_val_score": best["score"], "steps_run": steps,
                               "trainable": m.param_counts()["trainable"], "history": hist}
    for part, keys in (("test_d5", F["test_d5"]), ("test_a1", F["test_a1"])):
        if not keys:
            continue
        res[part] = score_keys(trained, man, a.data, keys, a.window, layers, W_r, counts, a.window)
    res["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(a.results), exist_ok=True)
    with open(a.results, "a") as f:
        f.write(json.dumps(res, sort_keys=True) + "\n")
    summ = {p: {nm: round(res[p]["recall"][nm]["16"], 4) for nm in res[p]["recall"]} for p in ("test_d5", "test_a1") if p in res}
    print("done", a.setting, a.fold, a.seed, a.window, "R@16", summ, "seconds", res["seconds"], flush=True)


if __name__ == "__main__":
    main()
