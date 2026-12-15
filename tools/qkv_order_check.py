#!/usr/bin/env python3
"""Offline row-order check for a fused GDN input projection (blk.N.attn_qkv_gate.weight).

The reference file stores the GDN input projection as two tensors, blk.N.attn_qkv.weight (the q|k|v rows) and
blk.N.attn_gate.weight (the z rows). The test file stores the same base weights as one fused tensor
blk.N.attn_qkv_gate.weight. For each candidate order the test row that would hold reference row j is inv[j], where
perm[i] is the reference row that test row i would be under that order. The mean cosine similarity between
reference rows and their test rows is printed per layer and order. Quantization noise gives roughly 0.95-0.999 for
the right order; a wrong order is near 0.

Candidate orders (the converter evidence is in the printed notes and in the docstrings below):
  A  contiguous [q | k | v | gate]          iq_pack.py split_rows assumes this
  B  per key-head group [q_g k_g v_g z_g]   the raw HF in_proj_qkvz order that conversion/qwen.py undoes
  C  contiguous [gate | q | k | v]          gate-first variant of A (not written by any code in the tree)
  D  per key-head group [z_g q_g k_g v_g]   gate-first variant of B (not written by any code in the tree)

Usage (run with the Strata venv; no build, no GPU, no server):
  tools/qkv_order_check.py --ref UNSLOTH_SHARD1 --test RCO_SHARD1 [--layers 0,1,2] [--rows N]
  tools/qkv_order_check.py --ref UNSLOTH_SHARD1 --self [--layers 0,1] [--rows N]

--self fuses the reference file's own attn_qkv and attn_gate in memory (contiguously, order A) and runs the same
procedure with that fused tensor as the test; order A must win with cosine ~1.0.

Memory: the tensors are memory-mapped and only the sampled rows are dequantized, so the peak RSS stays small.
"""
import argparse
import resource
import sys

import numpy as np

GGUF_PY = "/home/Projects/Strata/third_party/llama.cpp/gguf-py"  # vendored gguf-py (the converter's reader)
sys.path.insert(0, GGUF_PY)
from gguf import GGUFReader, GGMLQuantizationType  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

BLOCKS = ("q", "k", "v", "gate")
MATCH_MEAN = 0.90      # a row-order match is near 1 minus quantization noise; below this the order is not a match
RUNNER_UP_MAX = 0.50   # a second order above this is ambiguous, not a clean winner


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


def block_of(j, qkv, key_dim):
    """Which reference block a reference row index falls in: q, k, v (inside qkv) or gate."""
    if j >= qkv:
        return "gate"
    if j < key_dim:
        return "q"
    if j < 2 * key_dim:
        return "k"
    return "v"


def cosines(a, b):
    num = np.sum(a * b, axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12
    return num / den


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
    for name, perm in perms.items():
        inv = np.empty(total, dtype=np.int64)
        inv[perm] = np.arange(total)
        T = test.get(inv[sample])
        c = cosines(R, T)
        results[name] = c
        per_block = ["%7.4f" % float(np.mean(c[blocks == b])) if np.any(blocks == b) else "   n/a " for b in BLOCKS]
        print("  %-24s %8.4f %8.4f  %s" % (name, float(c.mean()), float(c.min()), "  ".join(per_block)))
    ranked = sorted(results.items(), key=lambda kv: -kv[1].mean())
    best, second = ranked[0], ranked[1]
    bm, sm = float(best[1].mean()), float(second[1].mean())
    if bm >= MATCH_MEAN and sm < RUNNER_UP_MAX:
        verdict = "MATCH %s" % best[0]
    elif bm >= MATCH_MEAN:
        verdict = "AMBIGUOUS %s (runner-up %s at %.4f)" % (best[0], second[0], sm)
    else:
        verdict = "NO ORDER MATCHES (best %s at %.4f)" % (best[0], bm)
    print("  verdict: %s" % verdict)
    return best[0] if bm >= MATCH_MEAN and sm < RUNNER_UP_MAX else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True, help="reference GGUF shard with attn_qkv and attn_gate (Unsloth)")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", help="test GGUF shard with the fused attn_qkv_gate tensor (RCO)")
    mode.add_argument("--self", action="store_true", help="fuse the reference's own tensors in memory and check")
    ap.add_argument("--layers", default="0", help="comma-separated GDN layer indices (default 0)")
    ap.add_argument("--rows", type=int, default=64, help="sampled reference rows per layer (split over q,k,v,gate)")
    args = ap.parse_args()

    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    ref_reader = GGUFReader(args.ref, "r")
    test_reader = None if args.self else GGUFReader(args.test, "r")

    def self_src(ref, qkv, gate, total, n_in, layer):
        return ref  # the reference's two tensors, fused contiguously (virtually) in one row index space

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

    src = self_src if args.self else rco_src
    done = []
    for L in layers:
        done.append((L, check_layer(L, ref_reader, src, args.rows)))
    print("summary:")
    for L, o in done:
        print("  layer %d: %s" % (L, o if o else "no clean match"))
    print("peak RSS %.0f MB" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0))


if __name__ == "__main__":
    main()
