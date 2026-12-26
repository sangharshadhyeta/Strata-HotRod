"""train_engage.py - QDH baby step 19: train the engage signal, when the host should engage the donor's experts.

    /usr/bin/python3 tools/qdh/train_engage.py --capture DIR/capture_mapped [--out report.json]

The decision (docs/PLAN-living-model.md, "Baby steps 16-19"; docs/DESIGN-router.md section 15's chooser, donor
design): per sampled row, the host's D record (its own router picks at the row's host layer) is compared with the
donor's mapped selection - the donor's raw top-6 (its router's actual picks, D2's raw ids) mapped to host experts
by the donor->host row matching (the nearest mapped router row, as tools/qdh/d2_map.py's step 4), which varies per
row.  (d2_map's own mapped_ids are the top-n of the mapped logits s, and with the noise-level a00_b31 maps s is
constant to 4 decimals: the same 6 host experts on every row - the raw picks carry the per-row information.)

The row engages the donor's experts where the donor's selection **differs from, or beats**, the host's:

  features (host's D state + the mapped donor selection, at the map's host layer):
    overlap6_8     |mapped top-6 ids ∩ host top-8 ids| / 6     (how much of the donor's pick the host ranks top-8)
    top1_in_host8  the mapped top-1 expert in the host's top-8  (0/1)
    overlap6_32    |mapped top-6 ids ∩ host top-32 ids| / 6    (the D record's tail is 32)
    margin_top1    mapped top-1 logit - host top-1 logit       (the donor's best mapped expert vs the host's best)
    margin_mean    mean(mapped logits) - mean(host top-6 logits)
    best_rank      the lowest rank in the host's tail-32 of a host expert the donor's mapped top-6 picks (32 if none)
    host_top1      the host's own top-1 logit (the scale anchor: the mapped logits sit on their own scale)
  target: engage = 1 when the selections **differ** - the donor's mapped top-6 share no expert with the host's
          recorded tail-32 (overlap6_32 == 0; the host's top-8 is inside the tail) - or the donor **beats** the
          host: mapped top-1 logit above the host's top-1 logit by more than 0.5 nats (a substantive beat, not
          the scale offset: the plan's literal "margin > 0" is true on 89% of rows and the literal "overlap <= 2"
          on 100%, so the plan's rule as written is a constant target - engage rate 1.000 - reported below).

Training shape (the online learner's, STRATA_LA_LEARN: a small linear predictor trained on the host's own state,
src/kernels/cuda/native_router.cu la_learn_*): logistic regression (L2 on the weights, standardized columns,
Newton), trained and evaluated offline on the capture.  With few rows the split is by reply (leave-one-reply-out:
train on three replies, test on the held-out one), pooled over folds; accuracy and AUC beside two nulls run
through the same pipeline: shuffled labels (permuted target) and shuffled picks (the rows' feature vectors
permuted - the donor's mapped selection belongs to other rows' hosts).  Per layer: rows are grouped by the D2
record's (host_layer, donor_layer) - the maps' layers - and each group gets its own chooser; today the capture has
one group (the row's donor layer).

The maps are noise-level (tag a00_b31: test R2 < 0), so the mapped picks are noise and this trains and evaluates
noise; the machinery is the point (a denser re-trace is the documented follow-up).  Read-only on the capture; the
cache is written beside it (default <capture>/engage_cache.npz).  No engine change: the engine-side chooser hook
(the W_r donor columns of DESIGN-router section 15) is left for when the signal exists.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "serve"))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import capture_read as cr  # noqa: E402
import layer_table as lt   # noqa: E402
import d2_map as dm        # noqa: E402

HOST_TOP_K = 8        # the host's own top-k (Qwen4-35B-A3B: top-8)
TAIL = 32             # the D record's tail (every 8th token)
DONOR_TOP_N = 6       # the donor's picks compared (the row's donor_top_n)
BEAT_NATS = 0.5       # "beats": the mapped top-1 logit above the host's top-1 by this much
DEFAULT_HOST_GGUF = dm.DEFAULT_HOST_GGUF
FEATS = ["overlap6_8", "top1_in_host8", "overlap6_32", "margin_top1", "margin_mean", "best_rank", "host_top1"]


def row_match(maps_dir: str, donor_layer: int, host_layer: int, donor_shards: str, host_gguf: str) -> np.ndarray:
    """donor expert -> host expert id by nearest mapped router row (d2_map's step 4 matching)."""
    F = np.load(os.path.join(maps_dir, f"a{host_layer:02d}_b{donor_layer:02d}_fwd_W.npy")).astype(np.float64)
    deq_d = lt.make_deq(lt.tensor_table(os.path.join(donor_shards, "*.gguf")))
    W_d = deq_d(f"blk.{donor_layer}.ffn_gate_inp.weight").reshape(-1, F.shape[1]).astype(np.float64)
    deq_h = lt.make_deq(lt.tensor_table(host_gguf))
    W_h = deq_h(f"blk.{host_layer}.ffn_gate_inp.weight").reshape(-1, F.shape[0]).astype(np.float64)
    R = F @ W_d.T                                            # [H][NE_d]: each donor expert's mapped row
    Rn = R / np.linalg.norm(R, axis=0, keepdims=True)
    Vn = W_h / np.linalg.norm(W_h, axis=1, keepdims=True)
    return (Rn.T @ Vn.T).argmax(axis=1)                      # [NE_d]


def build_rows(capture: str, cache: str, maps_dir: str, donor_shards: str, host_gguf: str, labels: str | None = None) -> dict:
    """Join the D2 records with the host's D records on (reply, ord, host layer); cache the joined features.
    With --labels (baby step 23): a labels.npz (dL, reply, ord per row - the per-token loss with the donor row on
    minus off, ds_value.py labels) replaces the overlap/margin target: engage = 1 where the donor row lowers the
    loss at the row's token (dL < 0).  The features stay the host's state + the mapped donor selection."""
    if os.path.exists(cache):
        z = np.load(cache)
        return {k: z[k] for k in z.files} | {"feat_names": FEATS}
    d2s = cr.donor_selections(capture)
    if not d2s:
        sys.exit("train_engage: no D2 records in " + capture)
    host = {}
    for rec in cr.iter_records(capture, kinds={"D"}):
        m = rec["meta"]
        host[(m["reply"], m["ord"], m["layer"])] = rec
    groups = sorted({(r["mapped"]["host_layer"], r["mapped"]["donor_layer"]) for r in d2s if r["mapped"]})
    if len(groups) != 1:
        sys.exit(f"train_engage: expected one (host, donor) layer group, got {groups} (per-layer choosers need "
                 "one group per run until the engine writes them)")
    host_layer, donor_layer = groups[0]
    match = row_match(maps_dir, donor_layer, host_layer, donor_shards, host_gguf)
    lab = None
    if labels:
        z = np.load(labels)
        lab = {(int(r), int(o)): float(d) for r, o, d in zip(z["reply"], z["ord"], z["dL"])}
    rows = []
    n_no_label = 0
    for r in d2s:
        m = r["mapped"]
        if not m:
            continue                                   # unmapped D2 (pre-baby-step-18 ring)
        h = host.get((r["reply"], r["ord"], m["host_layer"]))
        if h is None:
            continue
        h_ids = np.asarray(h["arrays"]["ids"], dtype=np.int64)[:TAIL]
        h_lg = np.asarray(h["arrays"]["logits"], dtype=np.float64)[:TAIL]
        raw_ids = np.asarray(r["raw_ids"], dtype=np.int64)[:DONOR_TOP_N]
        mapped_ids = match[raw_ids]                    # the donor's picks in host expert ids, per row
        d_lg = np.asarray(r["mapped_logits"], dtype=np.float64)[:DONOR_TOP_N]
        top8 = set(h_ids[:HOST_TOP_K].tolist())
        ranks = {int(e): i for i, e in enumerate(h_ids)}
        ov8 = len(set(mapped_ids.tolist()) & top8)
        ov32 = len(set(mapped_ids.tolist()) & set(ranks.keys()))
        rows.append({"reply": int(r["reply"]), "ord": int(r["ord"]),
                     "host_layer": int(m["host_layer"]), "donor_layer": int(m["donor_layer"]),
                     "overlap6_8": ov8 / DONOR_TOP_N,
                     "top1_in_host8": float(int(mapped_ids[0]) in top8),
                     "overlap6_32": ov32 / DONOR_TOP_N,
                     "margin_top1": float(d_lg[0] - h_lg[0]),
                     "margin_mean": float(d_lg.mean() - h_lg[:DONOR_TOP_N].mean()),
                     "best_rank": float(min(ranks[int(e)] for e in mapped_ids if int(e) in ranks))
                     if ov32 else float(TAIL),
                     "host_top1": float(h_lg[0]),
                     # the plan's literal rule (overlap <= 2 or margin > 0), for the report's degeneracy check
                     "engage_plan": float(ov8 <= 2 or d_lg[0] > h_lg[0]),
                     # the decision: differ (no mapped pick in the host's tail-32) or beat (by more than the offset)
                     "engage": float(ov32 == 0 or d_lg[0] - h_lg[0] > BEAT_NATS)})
        if lab is not None:
            d = lab.get((int(r["reply"]), int(r["ord"])))
            if d is None:
                n_no_label += 1
                rows.pop()
                continue
            rows[-1]["engage"] = float(d < 0.0)
            rows[-1]["dL"] = d
    if lab is not None and n_no_label:
        print(f"train_engage: {n_no_label} of {len(d2s)} D2 rows have no label (not in the labels file), dropped")
    if not rows:
        sys.exit("train_engage: no joined (D, mapped D2) rows")
    out = {"feats": np.array([[r[f] for f in FEATS] for r in rows], dtype=np.float64),
           "y": np.array([r["engage"] for r in rows], dtype=np.float64),
           "y_plan": np.array([r["engage_plan"] for r in rows], dtype=np.float64),
           "reply": np.array([r["reply"] for r in rows], dtype=np.int64),
           "layer": np.array([r["host_layer"] for r in rows], dtype=np.int32),
           "donor_layer": np.array([r["donor_layer"] for r in rows], dtype=np.int32)}
    if lab is not None:
        out["dL"] = np.array([r["dL"] for r in rows], dtype=np.float64)
    np.savez(cache, **out)
    return out | {"feat_names": FEATS}


def fit_logreg(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 200) -> tuple[np.ndarray, tuple]:
    """Logistic regression, L2 on the weights (not the bias), standardized columns; damped Newton.  The online
    learner's shape in offline form: a small linear predictor on the host's state."""
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    w = np.zeros(Z.shape[1])
    R = l2 * np.eye(Z.shape[1]); R[-1, -1] = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-Z @ w))
        g = Z.T @ (p - y) + R @ w
        H = Z.T @ (Z * (p * (1 - p))[:, None]) + R + 1e-9 * np.eye(Z.shape[1])
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-10:
            break
    return w, (mu, sd)


def predict(w, norm, X: np.ndarray) -> np.ndarray:
    mu, sd = norm
    Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    return 1.0 / (1.0 + np.exp(-Z @ w))


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """Rank AUC with tie handling; 0.5 when one class is missing."""
    pos, neg = y[y == 1], y[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(s, kind="stable")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    sorted_s = s[order]
    i = 0
    while i < len(sorted_s):
        j = i
        while j + 1 < len(sorted_s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def run_cv(X: np.ndarray, y: np.ndarray, reply: np.ndarray) -> dict:
    """Leave-one-reply-out: train on three replies, predict the held-out one; pooled accuracy/AUC over folds."""
    all_p, all_y, folds = [], [], []
    for r in sorted(set(reply.tolist())):
        te = reply == r
        w, norm = fit_logreg(X[~te], y[~te])
        p = predict(w, norm, X[te])
        all_p.append(p); all_y.append(y[te])
        folds.append({"reply": int(r), "n_test": int(te.sum()),
                      "acc": float(((p > 0.5) == (y[te] > 0.5)).mean()), "auc": auc(y[te], p)})
    p, yv = np.concatenate(all_p), np.concatenate(all_y)
    return {"n": int(len(yv)), "pos_rate": float(yv.mean()), "acc": float(((p > 0.5) == (yv > 0.5)).mean()),
            "auc": auc(yv, p), "folds": folds}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capture", required=True, help="the mapped capture directory (baby step 18's output)")
    ap.add_argument("--cache", default=None, help="the joined-rows cache (default: <capture>/engage_cache.npz)")
    ap.add_argument("--maps-dir", default="/root/.claude/jobs/743230e4/tmp/qdh_hetero/align/maps",
                    help="the maps' directory (the row's fwd_W/bwd_* paths)")
    ap.add_argument("--donor-shards", default="/mnt/nvme/models/deepseek41-flash-1214/IQ2_XXS-Engram-Q3_K")
    ap.add_argument("--host-gguf", default=DEFAULT_HOST_GGUF, help="the host's GGUF glob")
    ap.add_argument("--out", default=None, help="write the report as JSON here too")
    ap.add_argument("--labels", default=None,
                    help="baby step 23: a labels.npz (ds_value.py labels: dL, reply, ord per row); the target becomes "
                         "engage = 1 where the donor row lowers the loss at the row's token (dL < 0)")
    args = ap.parse_args()
    cache = args.cache or os.path.join(args.capture, "engage_cache.npz")

    rows = build_rows(args.capture, cache, args.maps_dir, args.donor_shards, args.host_gguf, args.labels)
    X, y, reply = rows["feats"], rows["y"], rows["reply"]
    report = {"capture": args.capture, "n_rows": int(len(y)), "replies": sorted(set(reply.tolist())),
              "feat_names": FEATS, "host_top_k": HOST_TOP_K, "donor_top_n": DONOR_TOP_N, "beat_nats": BEAT_NATS,
              "target": ("the loss label: engage = 1 where the donor row lowers the loss at the row's token (dL < 0); "
                         "ds_value.py labels, joined on (reply, ord)") if args.labels else
                        ("the plan's rule: differ (overlap6_32 == 0) or beat (mapped top-1 above the host's top-1 by "
                         "more than 0.5 nats)"),
              "plan_literal_rule": {"definition": "engage = overlap6_8 <= 2/6 or mapped top-1 logit > host top-1",
                                    "engage_rate": float(rows["y_plan"].mean()),
                                    "note": "constant on this capture (the noise-level maps make the mapped "
                                            "selection differ from the host's top-8 on every row): a trivial "
                                            "always-engage learner; the trained decision tightens 'differs' to "
                                            "overlap6_32 == 0 and 'beats' to a margin over 0.5 nats"}}

    rng = np.random.default_rng(0)
    real = run_cv(X, y, reply)
    null_lab = run_cv(X, rng.permutation(y), reply)
    null_pick = run_cv(X[rng.permutation(len(X))], y, reply)
    report["real"] = real
    report["null_shuffled_labels"] = null_lab
    report["null_shuffled_picks"] = null_pick
    print(f"{real['n']} rows, replies {report['replies']}, engage rate {real['pos_rate']:.3f}")
    if args.labels and "dL" in rows:
        print(f"  label (loss on - off): mean {rows['dL'].mean():.4f}, share below 0 {float((rows['dL'] < 0).mean()):.3f}")
    print(f"  real:                acc {real['acc']:.3f}  auc {real['auc']:.3f}")
    print(f"  null shuffled labels: acc {null_lab['acc']:.3f}  auc {null_lab['auc']:.3f}")
    print(f"  null shuffled picks:  acc {null_pick['acc']:.3f}  auc {null_pick['auc']:.3f}")
    for f in real["folds"]:
        print(f"    reply {f['reply']}: n {f['n_test']}, acc {f['acc']:.3f}, auc {f['auc']:.3f}")
    # the rule the target is built from, and the single best feature, beside the learner
    acc_rule = float(((X[:, FEATS.index("overlap6_32")] == 0) == (y == 1)).mean())
    print(f"  rule overlap6_32 == 0 alone: acc {acc_rule:.3f} (the target's own definition)")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()