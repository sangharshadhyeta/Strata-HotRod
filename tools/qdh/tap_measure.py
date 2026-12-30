#!/usr/bin/env python3
"""Size, separation and overlap of the mixing-step part of the router input, per layer.

Input: an extract directory written by tools/predictor/router_offline.py `extract` (Strata-rt-offline), and the GGUF
whose ffn_gate_inp (router) matrices give W_l.  Layers are the GGUF's main layers: block_count minus
nextn_predict_layers (the MTP block is not a layer and its router is never read).
Per layer l the extract holds x_LL.npy and xmix_LL.npy (bf16 bits, [n, H]), have_LL.npy (uint8 [n, 1]: 1 where the mixing
record existed; [n] is read the same), ids_LL.npy (the router's recorded top-K picks, [n, K]); tokens.npy [n, 7] = request, case, kind, variant,
pos, token, cont; meta.json.  The labels logits_LL.npy and W_LL.npy
are not read: W_l comes from the GGUF (as in `extract`), and every score is W_l times a row of x, xmix or rest.

Split: rest = x - xmix (exact, float32).  Score vectors s = W v are centred over the experts before any norm.

Numbers per layer (one TSV row per layer; see COLUMNS):
  size_all, size_have     mean over rows of ||xmix|| / ||x||  (all rows; rows that had the mixing record)
  cos_all, cos_have       mean cosine(xmix, x)
  sratio_all, sratio_have mean of ||c(W xmix)|| / ||c(W x)||, c = centring over experts
  size_cont_V, cos_cont_V, sratio_cont_V   the same over continuation rows with the record, per variant V
  sep_<fam>_redonew       leave-one-kind-out, mean over the 5 folds: share of unseen items with REDO above NEW
  sep_<fam>_sametok       median over the held-out items of (SAMETOK - NEW) / (REDO - NEW), pooled over folds
  sep_<fam>_null          the same share with REDO/NEW labels swapped at random per training item (mean of 20 draws)
      fam: xmix (raw H-dim xmix), x (raw H-dim x), s_mix (W xmix, centred), s_rest (W rest, centred),
           s_full (W x, centred).  Probe logic: probe.py (evaluate, the direction w = mean(REDO - NEW) / sd^2) and
           expert_split.py (leave-one-kind-out folds); features are the per-case mean over the continuation rows.
           The xmix and s_mix families use only rows that had the mixing record.
  ov_mix_top   per row |top-K(W xmix) & picks| / K, picks = the recorded picks of the row itself (same token, same
               position), mean over rows with the record;  ov_rest_top: the same with top-K(W rest)
  ov_chance    K / NE
  ov_mix_d1, ov_mix_d4, ov_mix_d16   top-K(W xmix) against the recorded picks of the token 1, 4, 16 positions earlier
               in the same request (rows without that earlier token are skipped)
  ov_pick_dN   baseline: |own recorded picks & picks N positions earlier| / K (how much the route itself persists)
  ov_rest_dN   baseline: |top-K(W rest) & picks N positions earlier| / K
               ov_mix_dN, ov_pick_dN and ov_rest_dN are averaged over the same rows (record and earlier row present)

Usage
  tap_measure.py --dir EXTRACT_DIR --gguf FIRST.gguf --cases pairs2.jsonl --out OUT.tsv [--layers 0 1 2 ...]
  tap_measure.py compare A.tsv B.tsv

Memory: one layer at a time; x and xmix are read as np.load(mmap_mode='r') in row blocks of BLOCK rows, converted to
float32 per block.  The per-case sums of the probe features are [cases, dim] float64.  numpy and gguf only.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

BLOCK = 2048
PROBE_SHIFTS = 20          # null draws (probe.py: 20)
FAMILIES = ["xmix", "x", "s_mix", "s_rest", "s_full"]
OFFSETS = [1, 4, 16]
VARIANTS_NAMED = ["NEW", "REDO", "SAMETOK"]


# ---------------------------------------------------------------- GGUF: router matrices and layer kinds (copied from router_offline.py)
def load_gguf_routers(path):
    """Returns (W list of float32 [NE, H] per main layer, H, NE, K, is_attention list per main layer, description).
    Main layers = block_count minus <arch>.nextn_predict_layers (absent = 0): the trailing next-token-prediction (MTP)
    blocks are not layers, and their routers are never read.  Same reading as Strata-rt-offline
    tools/predictor/router_offline.py gguf_router_source; the attention test is the tensor names."""
    import gguf
    r = gguf.GGUFReader(path)
    fields = r.fields

    def field_int(suffix, required=True):
        keys = [k for k in fields if k.endswith(suffix)]
        if not keys:
            if required:
                raise SystemExit("GGUF metadata has no key ending %r" % suffix)
            return None
        f = fields[keys[0]]
        return int(f.parts[f.data[0]][0])

    block_count = field_int(".block_count")
    nextn = field_int(".nextn_predict_layers", required=False) or 0
    n_layers = block_count - nextn
    if n_layers <= 0:
        raise SystemExit("GGUF: block_count %d minus nextn_predict_layers %d leaves no main layer" % (block_count, nextn))
    K = field_int(".expert_used_count")
    by_name = {t.name: t for t in r.tensors}
    names = set(by_name)
    W, H, NE = [], None, None
    attn = []
    for l in range(n_layers):
        name = "blk.%d.ffn_gate_inp.weight" % l
        if name not in by_name:
            raise SystemExit("GGUF has no %s (the router of layer %d; this file is one shard?)" % (name, l))
        t = by_name[name]
        ne0, ne1 = int(t.shape[0]), int(t.shape[1])          # ggml order: ne0 = H (the input), ne1 = NE
        if t.tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
            arr = np.asarray(t.data).astype(np.float32)
        else:
            arr = gguf.quants.dequantize(np.asarray(t.data), t.tensor_type).astype(np.float32)
        if arr.size != ne0 * ne1:
            raise SystemExit("%s: %d values, shape %s" % (name, arr.size, t.shape))
        W.append(arr.reshape(ne1, ne0))
        H, NE = ne0, ne1
        attn.append(("blk.%d.attn_q.weight" % l) in names or ("blk.%d.attn_qkv.weight" % l) in names)
    desc = "gguf %s (block_count %d, nextn %d, main layers %d, router %s)" % (
        os.path.basename(path), block_count, nextn, n_layers, by_name["blk.0.ffn_gate_inp.weight"].tensor_type.name)
    return W, H, NE, K, attn, desc


# ---------------------------------------------------------------- helpers
def bf16_to_f32(u):
    return (np.asarray(u).astype(np.uint32) << 16).view(np.float32)


def centre(s):
    return s - s.mean(axis=1, keepdims=True)


def accumulate(sumarr, cntarr, case_idx, feat):
    """Adds the rows of feat to sumarr[case] and counts them in cntarr[case] (rows grouped by case with reduceat)."""
    if len(case_idx) == 0:
        return
    order = np.argsort(case_idx, kind="stable")
    ci = case_idx[order]
    f = feat[order].astype(np.float64)
    uniq, starts = np.unique(ci, return_index=True)
    sums = np.add.reduceat(f, starts, axis=0)
    sumarr[uniq] += sums
    cntarr[uniq] += np.diff(np.append(starts, len(ci)))


# ---------------------------------------------------------------- the probe (probe.py evaluate; expert_split.py folds)
def probe_evaluate(f, items, train, test, swap=None):
    """probe.py evaluate: w = mean over train items of (REDO - NEW), divided by the per-dimension variance of the train
    REDO and NEW features.  Returns (list of redo>new per test item, list of (SAMETOK - NEW) / (REDO - NEW))."""
    dn = np.stack([f[items[i]["REDO"]] - f[items[i]["NEW"]] for i in train])
    if swap is not None:
        dn = dn * swap[:, None]
    sd = np.concatenate([f[[items[i]["REDO"] for i in train]], f[[items[i]["NEW"] for i in train]]]).std(0) + 1e-6
    w = dn.mean(0) / (sd * sd)
    win, pos = [], []
    for i in test:
        r, n, s = (float(f[items[i][v]] @ w) for v in ("REDO", "NEW", "SAMETOK"))
        win.append(r > n)
        if r != n:
            pos.append((s - n) / (r - n))
    return win, pos


def probe_numbers(f, items, ids, kind_of, seed):
    """Leave-one-kind-out over the valid items: (mean fold share redo>new, median pooled same-pos, mean fold null)."""
    if len(ids) < 2:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    doms = sorted(set(kind_of[i] for i in ids))
    shares, nulls, poss = [], [], []
    for d in doms:
        tr = [i for i in ids if kind_of[i] != d]
        te = [i for i in ids if kind_of[i] == d]
        if len(tr) < 2 or not te:
            continue
        win, pos = probe_evaluate(f, items, tr, te)
        shares.append(np.mean(win))
        poss.extend(pos)
        nulls.append(np.mean([np.mean(probe_evaluate(f, items, tr, te, rng.choice([-1.0, 1.0], len(tr)))[0])
                              for _ in range(PROBE_SHIFTS)]))
    if not shares:
        return float("nan"), float("nan"), float("nan")
    return float(np.mean(shares)), float(np.median(poss)) if poss else float("nan"), float(np.mean(nulls))


# ---------------------------------------------------------------- the cases and the token table
def load_cases(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def build_items(cases):
    """id -> {variant: case index} for items that have all three named variants; kind_of[id] = NEW's domain."""
    items = {}
    for i, c in enumerate(cases):
        items.setdefault(c["id"], {})[c["variant"]] = i
    items = {k: v for k, v in items.items() if all(n in v for n in VARIANTS_NAMED)}
    kind_of = {k: cases[v["NEW"]]["domain"] for k, v in items.items()}
    return items, kind_of


def previous_rows(tok, d):
    """For each row, the row of the same request at pos - d (or -1)."""
    req = tok[:, 0].astype(np.int64)
    pos = tok[:, 4].astype(np.int64)
    if pos.size and pos.max() >= (1 << 21):
        raise SystemExit("position %d too large for the row key" % int(pos.max()))
    key = (req << 21) | pos
    order = np.argsort(key, kind="stable")
    skey = key[order]
    q = (req << 21) | (pos - d)
    j = np.searchsorted(skey, q)
    j = np.minimum(j, len(skey) - 1)
    ok = (pos - d >= 0) & (skey[j] == q)
    out = np.where(ok, order[j], -1)
    return out


def topk_mask(s, K):
    n, NE = s.shape
    top = np.argpartition(-s, K - 1, axis=1)[:, :K]
    m = np.zeros((n, NE), bool)
    m[np.arange(n)[:, None], top] = True
    return m


def picks_mask(idx, NE):
    """[n, NE] bool mask of the expert indices idx [n, K] (picks are distinct)."""
    m = np.zeros((idx.shape[0], NE), bool)
    m[np.arange(idx.shape[0])[:, None], idx] = True
    return m


# ---------------------------------------------------------------- one layer
def measure_layer(d, l, W, K, tok, ids_all, prev, items, kind_of, cases_variant, meta, seed):
    X = np.load(os.path.join(d, "x_%02d.npy" % l), mmap_mode="r")
    XM = np.load(os.path.join(d, "xmix_%02d.npy" % l), mmap_mode="r")
    n, H = X.shape
    # the writer (router_offline.py extract) stores have as uint8 [n, 1]; accept [n] too
    HAVE = np.load(os.path.join(d, "have_%02d.npy" % l)).reshape(-1)
    if HAVE.shape[0] != n:
        raise SystemExit("layer %d: have has %d rows, x has %d" % (l, HAVE.shape[0], n))
    NE = W.shape[0]
    if W.shape[1] != H:
        raise SystemExit("layer %d: router width %d, x width %d" % (l, W.shape[1], H))
    cont = tok[:, 6] == 1
    var = tok[:, 3].astype(np.int64)
    case = tok[:, 1].astype(np.int64)
    have_b = HAVE.astype(bool)
    variants = meta["variants"]
    vnames = {i: v for i, v in enumerate(variants)}

    # group accumulators: [sum ratio, sum cos, sum sratio, count]
    groups = {"all": np.zeros(4), "have": np.zeros(4)}
    for vi, vn in vnames.items():
        groups["cont_" + vn] = np.zeros(4)
    fam_sum = {f: np.zeros((len(cases_variant), H if f in ("xmix", "x") else NE)) for f in FAMILIES}
    fam_cnt = {f: np.zeros(len(cases_variant)) for f in FAMILIES}
    ov = {k: [0.0, 0] for k in ["mix_top", "rest_top"]
          + ["%s_d%d" % (p, o) for o in OFFSETS for p in ("mix", "pick", "rest")]}

    for a in range(0, n, BLOCK):
        b = min(n, a + BLOCK)
        xf = bf16_to_f32(X[a:b])
        xm = bf16_to_f32(XM[a:b])
        hv = have_b[a:b]
        rest = xf - xm
        nx = np.sqrt((xf.astype(np.float64) ** 2).sum(1))
        nm = np.sqrt((xm.astype(np.float64) ** 2).sum(1))
        dot = (xf.astype(np.float64) * xm).sum(1)
        ratio = nm / np.maximum(nx, 1e-30)
        cosv = dot / np.maximum(nx * nm, 1e-30)
        sf = xf @ W.T
        sm = xm @ W.T
        sr = rest @ W.T
        cf, cm, cr = centre(sf), centre(sm), centre(sr)
        nsf = np.sqrt((cf.astype(np.float64) ** 2).sum(1))
        nsm = np.sqrt((cm.astype(np.float64) ** 2).sum(1))
        sratio = nsm / np.maximum(nsf, 1e-30)
        vb = var[a:b]
        cb = cont[a:b]
        valid = nx > 0
        def add(g, mask):
            m = mask & valid
            groups[g][0] += ratio[m].sum()
            groups[g][1] += cosv[m].sum()
            groups[g][2] += sratio[m].sum()
            groups[g][3] += int(m.sum())
        add("all", np.ones(b - a, bool))
        add("have", hv)
        for vi, vn in vnames.items():
            add("cont_" + vn, hv & cb & (vb == vi))
        # probe features: per-case means over continuation rows (xmix, s_mix: rows with the record)
        cidx = case[a:b]
        m_c = cb
        accumulate(fam_sum["x"], fam_cnt["x"], cidx[m_c], xf[m_c])
        accumulate(fam_sum["s_rest"], fam_cnt["s_rest"], cidx[m_c], cr[m_c])
        accumulate(fam_sum["s_full"], fam_cnt["s_full"], cidx[m_c], cf[m_c])
        mh = cb & hv
        accumulate(fam_sum["xmix"], fam_cnt["xmix"], cidx[mh], xm[mh])
        accumulate(fam_sum["s_mix"], fam_cnt["s_mix"], cidx[mh], cm[mh])
        # overlaps, rows with the record
        if hv.any():
            mix_mask = topk_mask(sm, K)
            rest_mask = topk_mask(sr, K)
            gi = np.arange(a, b)
            hr = np.where(hv)[0]
            own = ids_all[gi[hr]].astype(np.int64)
            # the row's own recorded picks (same token, same position); picks are int indices < NE
            mix_sel = mix_mask[hr[:, None], own].sum(1) / K
            rest_sel = rest_mask[hr[:, None], own].sum(1) / K
            ov["mix_top"][0] += mix_sel.sum(); ov["mix_top"][1] += len(hr)
            ov["rest_top"][0] += rest_sel.sum(); ov["rest_top"][1] += len(hr)
            own_m = picks_mask(own, NE)
            for o in OFFSETS:
                pr = prev[o][gi[hr]]
                good = pr >= 0
                if not good.any():
                    continue
                pk = ids_all[pr[good]].astype(np.int64)
                pk_m = picks_mask(pk, NE)
                sel = mix_mask[hr[good][:, None], pk].sum(1) / K
                pick = (own_m[good] & pk_m).sum(1) / K
                rest_sel = rest_mask[hr[good][:, None], pk].sum(1) / K
                for name, v in (("mix", sel), ("pick", pick), ("rest", rest_sel)):
                    ov["%s_d%d" % (name, o)][0] += v.sum()
                    ov["%s_d%d" % (name, o)][1] += int(good.sum())
    # finish
    out = {}
    for g, acc in groups.items():
        c = max(acc[3], 1)
        out[g] = (acc[0] / c, acc[1] / c, acc[2] / c, int(acc[3]))
    means = {f: fam_sum[f] / np.maximum(fam_cnt[f], 1)[:, None] for f in FAMILIES}
    means = {f: np.where(fam_cnt[f][:, None] > 0, means[f], np.nan) for f in FAMILIES}
    probe = {}
    for f in FAMILIES:
        fm = means[f]
        ok = [i for i in items if all(np.isfinite(fm[items[i][v]]).all() for v in VARIANTS_NAMED)]
        probe[f] = probe_numbers(fm, items, ok, kind_of, seed) + (len(ok),)
    ovm = {k: (v[0] / v[1] if v[1] else float("nan")) for k, v in ov.items()}
    return dict(n=n, H=H, NE=NE, out=out, probe=probe, ov=ovm, have=float(have_b.mean()),
                cont_rows=int(cont.sum()), cont_have=int((cont & have_b).sum()))


# ---------------------------------------------------------------- output
def column_names(variants):
    cols = ["layer", "kind", "rows", "cont_rows", "cont_have", "have_frac", "n_items",
            "size_all", "size_have", "cos_all", "cos_have", "sratio_all", "sratio_have"]
    for v in variants:
        cols += ["size_cont_%s" % v, "cos_cont_%s" % v, "sratio_cont_%s" % v]
    for f in FAMILIES:
        cols += ["sep_%s_redonew" % f, "sep_%s_sametok" % f, "sep_%s_null" % f, "sep_%s_nitems" % f]
    cols += ["ov_mix_top", "ov_rest_top", "ov_chance"]
    for o in OFFSETS:
        cols += ["ov_mix_d%d" % o, "ov_pick_d%d" % o, "ov_rest_d%d" % o]
    return cols


def layer_row(l, kind, res, variants, K, NE):
    o = res["out"]
    row = {"layer": l, "kind": kind, "rows": res["n"], "cont_rows": res["cont_rows"], "cont_have": res["cont_have"],
           "have_frac": res["have"], "n_items": res["probe"]["xmix"][3],
           "size_all": o["all"][0], "cos_all": o["all"][1], "sratio_all": o["all"][2],
           "size_have": o["have"][0], "cos_have": o["have"][1], "sratio_have": o["have"][2]}
    for v in variants:
        g = o["cont_" + v]
        row["size_cont_%s" % v] = g[0]
        row["cos_cont_%s" % v] = g[1]
        row["sratio_cont_%s" % v] = g[2]
    for f in FAMILIES:
        p = res["probe"][f]
        row["sep_%s_redonew" % f] = p[0]
        row["sep_%s_sametok" % f] = p[1]
        row["sep_%s_null" % f] = p[2]
        row["sep_%s_nitems" % f] = p[3]
    row["ov_mix_top"] = res["ov"]["mix_top"]
    row["ov_rest_top"] = res["ov"]["rest_top"]
    row["ov_chance"] = K / float(NE)
    for of in OFFSETS:
        for name in ("mix", "pick", "rest"):
            row["ov_%s_d%d" % (name, of)] = res["ov"]["%s_d%d" % (name, of)]
    return row


def fmt(v):
    if isinstance(v, float):
        return "nan" if v != v else "%.6g" % v
    return str(v)


def print_summary(rows, cols):
    keys = ["size_have", "sratio_have", "cos_have"] + ["sep_%s_redonew" % f for f in FAMILIES] + \
           ["sep_%s_null" % f for f in ("xmix", "s_mix")] + \
           ["ov_mix_top", "ov_rest_top", "ov_chance"] + \
           ["ov_%s_d%d" % (name, o) for o in OFFSETS for name in ("mix", "pick", "rest")]
    kinds = sorted(set(r["kind"] for r in rows))
    print()
    print("summary: mean over layers by kind (attention = a layer with attn_q / attn_qkv tensors)")
    print("%-22s" % "number" + "".join("%14s" % ("%s (%d)" % (k, sum(1 for r in rows if r["kind"] == k))) for k in kinds))
    for key in keys:
        if key not in cols:
            continue
        line = "%-22s" % key
        for k in kinds:
            vals = [r[key] for r in rows if r["kind"] == k and r[key] == r[key]]
            line += "%14s" % ("%.4f" % np.mean(vals) if vals else "nan")
        print(line)


def run(a):
    d = a.dir
    with open(os.path.join(d, "meta.json")) as f:
        meta = json.load(f)
    W, H, NE, K, attn, desc = load_gguf_routers(a.gguf)
    if (H, NE, K) != (meta["H"], meta["NE"], meta["K"]):
        raise SystemExit("the GGUF (H %d, NE %d, K %d) does not match the extract (H %d, NE %d, K %d)"
                         % (H, NE, K, meta["H"], meta["NE"], meta["K"]))
    if len(W) != meta["n_layers"]:
        raise SystemExit("the GGUF has %d main layers (block_count minus nextn_predict_layers), the extract %d layers; "
                         "the GGUF is not the one the extract was recorded from" % (len(W), meta["n_layers"]))
    cases = load_cases(a.cases)
    tok = np.load(os.path.join(d, "tokens.npy"))
    if tok.shape[0] != meta["rows"]:
        raise SystemExit("tokens.npy has %d rows, meta.json %d" % (tok.shape[0], meta["rows"]))
    if tok[:, 1].max() >= len(cases):
        raise SystemExit("the extract has case %d, the cases file %d lines" % (tok[:, 1].max(), len(cases)))
    items, kind_of = build_items(cases)
    variants = meta["variants"]
    prev = {o: previous_rows(tok, o) for o in OFFSETS}
    layers = a.layers if a.layers else list(meta["layers"])
    cols = column_names(variants)
    rows = []
    print("%s | cases %d, items with NEW/REDO/SAMETOK %d | layers %s" % (desc, len(cases), len(items), layers), flush=True)
    for l in layers:
        if l not in meta["layers"]:
            raise SystemExit("layer %d has no rows in the extract" % l)
        ids_all = np.load(os.path.join(d, "ids_%02d.npy" % l))
        res = measure_layer(d, l, W[l], K, tok, ids_all, prev, items, kind_of, cases, meta, a.seed + l)
        rows.append(layer_row(l, "attn" if attn[l] else "rec", res, variants, K, NE))
        print("layer %2d (%s): rows %d, have %.3f, size_have %.4f, sep xmix %.3f, sep s_rest %.3f, ov_mix_top %.4f (chance %.4f)"
              % (l, rows[-1]["kind"], res["n"], res["have"], rows[-1]["size_have"], rows[-1]["sep_xmix_redonew"],
                 rows[-1]["sep_s_rest_redonew"], rows[-1]["ov_mix_top"], K / float(NE)), flush=True)
    with open(a.out, "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(fmt(r[c]) for c in cols) + "\n")
    print("wrote", a.out)
    print_summary(rows, cols)


# ---------------------------------------------------------------- compare
def read_tsv(p):
    with open(p) as f:
        rd = csv.DictReader(f, delimiter="\t")
        cols = rd.fieldnames
        return cols, {int(r["layer"]): r for r in rd}


def flag_of(col, A, B):
    if A != A or B != B:
        return "nan"
    diff = abs(A - B)
    if col.startswith("sep_") and col.endswith("_redonew") and diff > 0.05:
        return "SEP>0.05"
    if col.startswith("ov_") and diff > 0.02:
        return "OV>0.02"
    if (col.startswith("size_") or col.startswith("sratio_")) and diff / max(abs(A), 1e-12) > 0.05:
        return "SIZE>5%"
    return ""


def compare(pa, pb):
    ca, A = read_tsv(pa)
    cb, B = read_tsv(pb)
    if ca != cb:
        print("warning: the two TSVs have different columns: only the common ones are compared")
    cols = [c for c in ca if c in cb and c not in ("layer", "kind")]
    flagged = 0
    print("layer\tkind\tnumber\tA\tB\t|A-B|\tflag")
    for l in sorted(set(A) & set(B)):
        ka, kb = A[l]["kind"], B[l]["kind"]
        if ka != kb:
            print("warning: layer %d kind %s vs %s" % (l, ka, kb))
        for c in cols:
            try:
                va, vb = float(A[l][c]), float(B[l][c])
            except (TypeError, ValueError):
                continue
            fl = flag_of(c, va, vb)
            if fl and fl != "nan":
                flagged += 1
            print("%d\t%s\t%s\t%.6g\t%.6g\t%.6g\t%s" % (l, ka, c, va, vb, abs(va - vb), fl))
    print("flagged numbers: %d (SEP: separation share > 0.05; OV: overlap > 0.02; SIZE: size ratio > 5%% relative)" % flagged)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["compare"]:
        p = argparse.ArgumentParser(prog="tap_measure.py compare")
        p.add_argument("compare")
        p.add_argument("a")
        p.add_argument("b")
        x = p.parse_args(argv)
        compare(x.a, x.b)
        return
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dir", required=True, help="the extract directory (router_offline.py extract)")
    p.add_argument("--gguf", required=True, help="the GGUF with the router matrices (first shard)")
    p.add_argument("--cases", required=True, help="pairs2.jsonl (the same file as the extract)")
    p.add_argument("--out", required=True)
    p.add_argument("--layers", type=int, nargs="*", default=None)
    p.add_argument("--seed", type=int, default=0)
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
