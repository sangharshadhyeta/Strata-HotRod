#!/usr/bin/env python3
"""Offline row-order check for the fused tensors of the Qwen4 GDN/hyper-connection blocks.

Three modes (run with the Strata venv; no build, no GPU, no server):

1. Separate reference, fused test (the original check). The reference stores the GDN input projection as two tensors,
   blk.N.attn_qkv.weight (the q|k|v rows) and blk.N.attn_gate.weight (the z rows). The test file stores the same base
   weights as one fused tensor blk.N.attn_qkv_gate.weight. For each candidate order the test row that would hold
   reference row j is inv[j], where perm[i] is the reference row that test row i would be under that order. The mean
   cosine similarity between reference rows and their test rows is printed per layer and order.

     tools/qkv_order_check.py --ref UNSLOTH_SHARD1 --test RCO_SHARD1 [--layers 0,1,2] [--rows N]

2. Fused reference, fused test (--fused-vs-fused). The reference (the served Unsloth file) stores every fused tensor
   already fused: attn_qkv_gate, ssm_beta_alpha, hc_attn_down_inject, hc_ffn_down_inject. For each layer and each of
   those names present in both files, the sampled rows of the reference tensor are compared with the test rows under
   the identity order (the reference's own order, the one iq_pack.split_rows reads) and under the alternative orders:
     attn_qkv_gate:      A identity contiguous [q|k|v|gate]; B/C/D as below
     ssm_beta_alpha:     identity contiguous [beta | alpha]; interleaved per key-head group (the env alternative
                         STRATA_PACK_BETA_ALPHA=interleaved in iq_pack.py)
     hc_*_down_inject:   identity [down | inject]; inject-first [inject | down]
   plus a shuffled-rows control (a random permutation, expected near 0).
   Verdict per tensor: SAME ORDER when the identity cosine is near 1 (quantization noise: two quantizations of the same
   weights give roughly 0.9-0.999) and the control is near 0; DIFFERENT ORDER: <name> when an alternative is the clean
   winner; otherwise NO ORDER MATCHES; INCONCLUSIVE when a control scores high (the rows do not discriminate).

     tools/qkv_order_check.py --ref UNSLOTH_SHARD1 --test RCO_SHARD1 --fused-vs-fused [--layers 0,1,4,38] [--rows N]

3. --self: the reference compared with itself. With a separate attn_qkv/attn_gate pair in the reference, the pair is
   fused in memory (contiguously, order A) and checked as the test, which must give order A at ~1.0. Every fused tensor
   present in the reference is compared with itself under identity (cosine 1.0: a sanity check of the dequantizer).

     tools/qkv_order_check.py --ref UNSLOTH_SHARD1 --self [--layers 0,1] [--rows N]

Candidate orders for attn_qkv_gate (the converter evidence is in the printed notes and in the docstrings below):
  A  contiguous [q | k | v | gate]          iq_pack.py split_rows assumes this
  B  per key-head group [q_g k_g v_g z_g]   the raw HF in_proj_qkvz order that conversion/qwen.py undoes
  C  contiguous [gate | q | k | v]          gate-first variant of A (not written by any code in the tree)
  D  per key-head group [z_g q_g k_g v_g]   gate-first variant of B (not written by any code in the tree)

Memory: the tensors are memory-mapped and only the sampled rows are dequantized, so the peak RSS stays small.
"""
import argparse
import os
import resource
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _paths  # noqa: E402  the repo's gguf-py locator ($STRATA_GGUF_PY, third_party/llama.cpp, the dev tree's .ref)
try:
    _paths.add_gguf_py()
except SystemExit:
    # this worktree has no third_party/llama.cpp clone: the project's pinned llama.cpp (the build's STRATA_GGML_DIR)
    _PINNED = "/home/Projects/llama-pinned/gguf-py"
    if not (os.path.isdir(os.path.join(_PINNED, "gguf"))):
        raise
    sys.path.insert(0, _PINNED)
from gguf import GGUFReader, GGMLQuantizationType  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

BLOCKS = ("q", "k", "v", "gate")
MATCH_MEAN = 0.90      # a row-order match is near 1 minus quantization noise; below this the order is not a match
RUNNER_UP_MAX = 0.50   # a second order above this is ambiguous, not a clean winner
CONTROL_MAX = 0.20     # a shuffled-rows control above this means the rows do not discriminate: inconclusive
CONTROL = "control: shuffled rows"
# the fused tensors of the Qwen4 file (names as iq_pack.SPLIT_SUFFIXES has them), under blk.N.
FUSED_SUFFIXES = ("attn_qkv_gate.weight", "ssm_beta_alpha.weight", "hc_attn_down_inject.weight",
                  "hc_ffn_down_inject.weight")


def md_int(reader, suffix):
    """The integer metadata value whose key ends with .<suffix> (for example ssm.group_count)."""
    keys = [k for k in reader.fields if k.endswith("." + suffix)]
    if len(keys) != 1:
        raise SystemExit("metadata key ending .%s: found %d (%s)" % (suffix, len(keys), keys))
    f = reader.fields[keys[0]]
    return int(f.parts[f.data[0]][0])


def tensor_rows(t, idx):
    """Dequantized rows idx (sorted or not) of one GGUF tensor; t.data is (rows, row bytes) for quantized types."""
    qt = t.tensor_type
    if qt == GGMLQuantizationType.F32:
        return np.asarray(t.data[idx], dtype=np.float32)
    if qt == GGMLQuantizationType.F16:
        return np.asarray(t.data[idx], dtype=np.float16).astype(np.float32)
    raw = np.ascontiguousarray(t.data[idx])
    return np.asarray(dequantize(raw, qt), dtype=np.float32).reshape(len(idx), -1)


class Fused:
    """A row index space made of one or more tensors laid end to end: parts = [(tensor, first_row, n_rows), ...]."""

    def __init__(self, parts, n_in):
        self.parts = parts
        self.n_in = n_in

    def get(self, idx):
        idx = np.asarray(idx, dtype=np.int64)
        out = np.empty((len(idx), self.n_in), dtype=np.float32)
        for t, off, n in self.parts:
            m = (idx >= off) & (idx < off + n)
            if m.any():
                out[m] = tensor_rows(t, idx[m] - off)
        return out


def orders(qkv, gate, nk, hk, nv, hv):
    """Candidate permutations: perm[i] = reference row that test row i holds under the order."""
    total = qkv + gate
    key_dim, value_dim = nk * hk, nv * hv
    if qkv != 2 * key_dim + value_dim or gate != value_dim:
        raise SystemExit("row counts %d/%d do not match ssm metadata (key_dim %d, value_dim %d)"
                         % (qkv, gate, key_dim, value_dim))
    if nv % nk:
        raise SystemExit("time_step_rank %d is not a multiple of group_count %d" % (nv, nk))
    vpk = nv // nk
    # reference start row and per-key-head width of each block
    start = {"q": 0, "k": key_dim, "v": 2 * key_dim, "gate": qkv}
    width = {"q": hk, "k": hk, "v": vpk * hv, "gate": vpk * hv}

    def grouped(seq):
        """Per key-head group g, the blocks of seq in order: rows g*w_b .. of each block b."""
        perm = []
        for g in range(nk):
            for b in seq:
                w = width[b]
                perm.append(start[b] + g * w + np.arange(w))
        return np.concatenate(perm)

    def contiguous(seq):
        return np.concatenate([start[b] + np.arange(width[b] * nk) for b in seq])

    perms = {
        # A: the iq_pack.py split_rows layout: [qkv rows | gate rows], qkv = [q | k | v] over all heads
        "A contiguous q|k|v|gate": np.arange(total),
        # B: raw HF per key-head group, [q_g k_g v_g z_g] for each g (qwen.py:404-424 starts from this order)
        "B per-group q,k,v,z": grouped(("q", "k", "v", "gate")),
        # C: gate-first contiguous [z | q | k | v]
        "C contiguous z|q|k|v": contiguous(("gate", "q", "k", "v")),
        # D: gate-first per group [z_g q_g k_g v_g]
        "D per-group z,q,k,v": grouped(("gate", "q", "k", "v")),
    }
    for name, p in perms.items():
        if p.shape != (total,) or len(np.unique(p)) != total:
            raise SystemExit("order %s is not a permutation of %d rows" % (name, total))
    return perms


def fused_orders(suffix, n_out, ref_reader):
    """Candidate orders for one fused tensor of the fused reference, as {name: perm} with the identity first.
    perm[i] is the reference's fused row that test row i holds under that order (same convention as orders())."""
    ident = np.arange(n_out)
    if suffix == "attn_qkv_gate.weight":
        inner = md_int(ref_reader, "ssm.inner_size")
        nk, hk = md_int(ref_reader, "ssm.group_count"), md_int(ref_reader, "ssm.state_size")
        nv = md_int(ref_reader, "ssm.time_step_rank")
        return orders(n_out - inner, inner, nk, hk, nv, inner // nv)
    if suffix == "ssm_beta_alpha.weight":
        nk, nv = md_int(ref_reader, "ssm.group_count"), md_int(ref_reader, "ssm.time_step_rank")
        if n_out != 2 * nv or nv % nk:
            raise SystemExit("ssm_beta_alpha has %d rows; expected 2 * time_step_rank %d with time_step_rank a multiple "
                             "of group_count %d" % (n_out, nv, nk))
        vk = nv // nk
        inter = []   # test position h*2vk + j: beta head h*vk+j for j < vk, else alpha head h*vk+(j-vk)
        for h in range(nk):
            for j in range(2 * vk):
                inter.append(h * vk + j if j < vk else nv + h * vk + (j - vk))
        return {"A contiguous beta|alpha": ident, "B interleaved per group": np.array(inter, dtype=np.int64)}
    # hc_*_down_inject: lr down rows, then cnt inject rows (iq_pack.split_rows)
    cnt = md_int(ref_reader, "hyper_connection.count")
    lr = md_int(ref_reader, "hyper_connection.low_rank")
    if lr + cnt != n_out:
        raise SystemExit("%s has %d rows; hyper_connection low_rank %d + count %d differ" % (suffix, n_out, lr, cnt))
    return {"A identity down|inject": ident,
            "B inject-first inject|down": np.concatenate([np.arange(lr, n_out), np.arange(lr)])}


def block_of(j, qkv, key_dim):
    """Which reference block a reference row index falls in: q, k, v (inside qkv) or gate."""
    if j >= qkv:
        return "gate"
    if j < key_dim:
        return "q"
    if j < 2 * key_dim:
        return "k"
    return "v"


ZERO_NONE, ZERO_BOTH, ZERO_ONE = 0, 1, 2


def cosines(a, b):
    """Per-row cosine (float64) and a per-row zero code.

    A row that is all-zero on BOTH sides has no direction: its cosine is NaN, it is left out of every mean and
    minimum, and it is counted as ZERO_BOTH. A row that is all-zero on ONE side only is a real mismatch and scores 0
    (ZERO_ONE). Every other row is the exact cosine, so a row compared with itself scores 1.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    za, zb = na == 0, nb == 0
    code = np.full(len(a), ZERO_NONE, dtype=np.int64)
    code[za & zb] = ZERO_BOTH
    code[za ^ zb] = ZERO_ONE
    cos = np.zeros(len(a), dtype=np.float64)
    ok = code == ZERO_NONE
    cos[ok] = np.clip(np.sum(a[ok] * b[ok], axis=1) / (na[ok] * nb[ok]), -1.0, 1.0)
    cos[code == ZERO_BOTH] = np.nan
    return cos, code


def stats(c):
    """(mean, min) over the valid rows of a cosine vector; NaN when no row is valid."""
    v = c[~np.isnan(c)]
    if v.size == 0:
        return float("nan"), float("nan")
    return float(v.mean()), float(v.min())


def zero_note(code):
    """Text for the zero rows of one comparison: both-zero rows excluded, one-sided zero rows scored 0."""
    return "zero rows: %d both-zero excluded, %d one-sided scored 0" % (int(np.sum(code == ZERO_BOTH)),
                                                                     int(np.sum(code == ZERO_ONE)))


def check_layer(layer, ref_reader, test_src_fn, rows):
    """Run the candidate orders for one GDN layer. test_src_fn(ref, qkv, gate, total, n_in, layer) -> test Fused."""
    rq = ref_reader.tensors
    names = {t.name: t for t in rq}
    qt_name, gt_name = "blk.%d.attn_qkv.weight" % layer, "blk.%d.attn_gate.weight" % layer
    for n in (qt_name, gt_name):
        if n not in names:
            raise SystemExit("reference has no %s (layers in this file: %s)" % (n, sorted(
                {int(t.name.split('.')[1]) for t in rq if t.name.startswith('blk.') and t.name.endswith('attn_qkv.weight')})))
    tq, tg = names[qt_name], names[gt_name]
    n_in = int(tq.shape[0])
    qkv, gate = int(tq.shape[1]), int(tg.shape[1])
    if int(tg.shape[0]) != n_in:
        raise SystemExit("layer %d: attn_qkv and attn_gate have different input widths" % layer)
    nk = md_int(ref_reader, "ssm.group_count")
    hk = md_int(ref_reader, "ssm.state_size")
    nv = md_int(ref_reader, "ssm.time_step_rank")
    inner = md_int(ref_reader, "ssm.inner_size")
    hv = inner // nv
    total = qkv + gate
    ref = Fused([(tq, 0, qkv), (tg, qkv, gate)], n_in)
    test = test_src_fn(ref, qkv, gate, total, n_in, layer)
    perms = orders(qkv, gate, nk, hk, nv, hv)

    key_dim = nk * hk
    rng = np.random.default_rng(0)
    per = max(1, rows // len(BLOCKS))
    ranges = {"q": (0, key_dim), "k": (key_dim, 2 * key_dim), "v": (2 * key_dim, qkv), "gate": (qkv, total)}
    sample = np.concatenate([rng.choice(np.arange(*ranges[b]), size=min(per, ranges[b][1] - ranges[b][0]),
                                        replace=False) for b in BLOCKS])
    blocks = np.array([block_of(int(j), qkv, key_dim) for j in sample])
    R = ref.get(sample)

    kind = "+".join(t.tensor_type.name for t, _, _ in test.parts)
    print("layer %d: ref attn_qkv %s rows %d, attn_gate %s rows %d, n_in %d | test %s rows %d | "
          "nk %d hk %d nv %d hv %d | %d samples (%s)"
          % (layer, tq.tensor_type.name, qkv, tg.tensor_type.name, gate, n_in, kind, total,
             nk, hk, nv, hv, len(sample), " ".join("%s=%d" % (b, int(np.sum(blocks == b))) for b in BLOCKS)))
    print("  %-24s %8s %8s  %s" % ("order", "mean", "min", "  ".join("%-7s" % b for b in BLOCKS)))
    results = {}
    codes = {}
    for name, perm in perms.items():
        inv = np.empty(total, dtype=np.int64)
        inv[perm] = np.arange(total)
        T = test.get(inv[sample])
        c, code = cosines(R, T)
        results[name] = c
        codes[name] = code
        per_block = []
        for b in BLOCKS:
            m = blocks == b
            per_block.append("%7.4f" % stats(c[m])[0] if np.any(m) and not np.all(np.isnan(c[m])) else "   n/a ")
        mean, mn = stats(c)
        print("  %-24s %8.4f %8.4f  %s" % (name, mean, mn, "  ".join(per_block)))
    print("  identity " + zero_note(codes[next(iter(perms))]) + " (of %d sampled rows)" % len(sample))
    ranked = sorted(results.items(), key=lambda kv: -np.nan_to_num(stats(kv[1])[0], nan=-1.0))
    best, second = ranked[0], ranked[1]
    bm, sm = stats(best[1])[0], stats(second[1])[0]
    if np.isnan(bm):
        verdict = "NO COMPARABLE ROWS (every sampled row is zero on both sides)"
    elif bm >= MATCH_MEAN and (np.isnan(sm) or sm < RUNNER_UP_MAX):
        verdict = "MATCH %s" % best[0]
    elif bm >= MATCH_MEAN:
        verdict = "AMBIGUOUS %s (runner-up %s at %.4f)" % (best[0], second[0], sm)
    else:
        verdict = "NO ORDER MATCHES (best %s at %.4f)" % (best[0], bm)
    print("  verdict: %s" % verdict)
    return best[0] if verdict.startswith("MATCH") else None


def fused_check(label, ref_t, test_t, perms, rows, rng):
    """Cosines of sampled reference rows against test rows under each order (perms: identity first, then the
    alternatives, then the control). Prints the table and returns the verdict string."""
    n_in, n_out = int(ref_t.shape[0]), int(ref_t.shape[1])
    if int(test_t.shape[0]) != n_in or int(test_t.shape[1]) != n_out:
        print("  %s: SHAPE MISMATCH ref [%d, %d] test [%d, %d]"
              % (label, n_in, n_out, int(test_t.shape[0]), int(test_t.shape[1])))
        return "SHAPE MISMATCH"
    sample = np.sort(rng.choice(n_out, size=min(rows, n_out), replace=False))
    R = tensor_rows(ref_t, sample)
    print("  %s: ref %s, test %s, [%d x %d], %d rows sampled"
          % (label, ref_t.tensor_type.name, test_t.tensor_type.name, n_out, n_in, len(sample)))
    print("    %-30s %8s %8s %10s" % ("order", "mean", "min", "zero rows"))
    means = {}
    zeros = {}
    for name, perm in perms.items():
        perm = np.asarray(perm, dtype=np.int64)
        if perm.shape != (n_out,) or len(np.unique(perm)) != n_out:
            raise SystemExit("%s: order %s is not a permutation of %d rows" % (label, name, n_out))
        inv = np.empty(n_out, dtype=np.int64)
        inv[perm] = np.arange(n_out)
        c, code = cosines(R, tensor_rows(test_t, inv[sample]))
        mean, mn = stats(c)
        means[name] = mean
        zeros[name] = (int(np.sum(code == ZERO_BOTH)), int(np.sum(code == ZERO_ONE)))
        print("    %-30s %8.4f %8.4f %4d both %2d one" % (name, mean, mn, zeros[name][0], zeros[name][1]))
    names = list(perms)
    ident = names[0]
    if np.isnan(means[ident]):
        return "NO COMPARABLE ROWS (every sampled row is zero on both sides)"
    controls = [n for n in names if n.startswith("control")]
    # an alternative equal to the identity is indistinguishable from it, so it is not a candidate
    alts = [n for n in names[1:] if n not in controls and not np.array_equal(perms[n], perms[ident])]
    ctrl_max = max((means[n] for n in controls if not np.isnan(means[n])), default=0.0)
    if ctrl_max >= CONTROL_MAX:
        return "INCONCLUSIVE (shuffled control %.3f: the rows do not discriminate)" % ctrl_max
    if means[ident] >= MATCH_MEAN:
        return "SAME ORDER (identity %.4f, control %.4f; zero rows %d both, %d one-sided)" % (
            means[ident], ctrl_max, zeros[ident][0], zeros[ident][1])
    ranked = sorted((n for n in alts if not np.isnan(means[n])), key=lambda n: -means[n])
    if ranked and means[ranked[0]] >= MATCH_MEAN and (len(ranked) < 2 or means[ranked[1]] < RUNNER_UP_MAX):
        return "DIFFERENT ORDER: %s (%.4f; identity %.4f)" % (ranked[0], means[ranked[0]], means[ident])
    best = ranked[0] if ranked else ident
    return "NO ORDER MATCHES (identity %.4f, best %s at %.4f)" % (means[ident], best, means.get(best, 0.0))


def fused_layer(layer, ref_reader, test_reader, rows, rng):
    """Every fused tensor of one layer present in the reference: returns [(layer, suffix, verdict), ...].
    With test_reader is ref_reader this is the --self check (identity against itself)."""
    rn = {t.name: t for t in ref_reader.tensors}
    tn = {t.name: t for t in test_reader.tensors}
    selfcheck = test_reader is ref_reader
    out = []
    for suffix in FUSED_SUFFIXES:
        name = "blk.%d.%s" % (layer, suffix)
        r, t = rn.get(name), tn.get(name)
        if r is None and t is None:
            continue
        if r is None or t is None:
            where = "test" if r is None else "reference"
            print("layer %d: %s missing from the %s" % (layer, name, where))
            out.append((layer, suffix, "MISSING FROM %s" % where.upper()))
            continue
        n_out = int(r.shape[1])
        if selfcheck:
            perms = {"identity": np.arange(n_out)}
        else:
            perms = fused_orders(suffix, n_out, ref_reader)
        perms[CONTROL] = rng.permutation(n_out)
        verdict = fused_check("layer %d %s" % (layer, suffix), r, t, perms, rows, rng)
        print("  verdict: %s" % verdict)
        out.append((layer, suffix, verdict))
    if not out:
        print("layer %d: no fused tensors (%s) in the reference or the test" % (layer, ", ".join(FUSED_SUFFIXES)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True,
                    help="reference GGUF shard: separate attn_qkv/attn_gate, or fused (the served Unsloth file)")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", help="test GGUF shard (RCO): fused attn_qkv_gate, or fused ssm_beta_alpha/hc_* too")
    mode.add_argument("--self", action="store_true", help="compare the reference with itself (see the docstring)")
    ap.add_argument("--fused-vs-fused", action="store_true",
                    help="compare the test's fused tensors with the reference's fused tensors (needs --test)")
    ap.add_argument("--layers", default="0", help="comma-separated layer indices (default 0)")
    ap.add_argument("--rows", type=int, default=64, help="sampled reference rows per tensor (split over q,k,v,gate "
                                                         "for the separate-reference mode)")
    args = ap.parse_args()
    if args.fused_vs_fused and not args.test:
        ap.error("--fused-vs-fused needs --test")

    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    ref_reader = GGUFReader(args.ref, "r")
    test_reader = None if args.self else GGUFReader(args.test, "r")
    rng = np.random.default_rng(0)

    def rco_src(ref, qkv, gate, total, n_in, layer):
        names = {t.name: t for t in test_reader.tensors}
        name = "blk.%d.attn_qkv_gate.weight" % layer
        t = names.get(name)
        if t is None:
            raise SystemExit("test has no %s" % name)
        if int(t.shape[1]) != total or int(t.shape[0]) != n_in:
            raise SystemExit("test %s is [%d, %d], expected [%d, %d]"
                             % (name, int(t.shape[0]), int(t.shape[1]), n_in, total))
        return Fused([(t, 0, total)], n_in)

    lines = []
    for L in layers:
        ref_names = {t.name for t in ref_reader.tensors}
        pair = ("blk.%d.attn_qkv.weight" % L) in ref_names and ("blk.%d.attn_gate.weight" % L) in ref_names
        if args.fused_vs_fused:
            for layer, suffix, verdict in fused_layer(L, ref_reader, test_reader, args.rows, rng):
                lines.append("  layer %d %s: %s" % (layer, suffix, verdict))
        elif args.self:
            if pair:
                best = check_layer(L, ref_reader, self_src, args.rows)
                lines.append("  layer %d separate pair: %s" % (L, best if best else "no clean match"))
            for layer, suffix, verdict in fused_layer(L, ref_reader, ref_reader, args.rows, rng):
                lines.append("  layer %d %s (self): %s" % (layer, suffix, verdict))
            if not pair and not any(n.startswith("blk.%d." % L) for n in ref_names):
                lines.append("  layer %d: no tensors in the reference" % L)
        else:
            best = check_layer(L, ref_reader, rco_src, args.rows)
            lines.append("  layer %d: %s" % (L, best if best else "no clean match"))
    print("summary:")
    for line in lines:
        print(line)
    print("peak RSS %.0f MB" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0))


def self_src(ref, qkv, gate, total, n_in, layer):
    return ref  # the reference's two tensors, fused contiguously (virtually) in one row index space


if __name__ == "__main__":
    main()
