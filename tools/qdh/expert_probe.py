#!/usr/bin/env python3
"""QDH phase 2, step 1 (d): the first offline expert test, on CPU, read-only.

For the best pairs of tools/qdh/align.py (report.json):
  1. the 35B's MoE input of each held-out token (from its RTR2 recording) goes through the fitted map into QFN's expert-input
     space (2048 -> 2560, the pair's fwd_W);
  2. QFN's own router (blk.<j>.ffn_gate_inp.weight, read from the UD-Q4_K_XL shards) picks the top-N routed experts; those
     experts are dequantised from QFN's pack (native_experts.txt: gate | up | down blobs, per-role offsets in the GGUF shards)
     and run on the mapped input, combined with the router's renormalised weights (llama.cpp qwen4exp: softmax gating,
     norm_w; the shared expert is not part of this test);
  3. the QFN output is mapped back into the 35B's MoE-output space (2560 -> 2048) by a ridge fitted on the TRAIN requests
     (QFN expert output -> the 35B's own ffn_moe_out for the same token), scored on the held-out requests;
  4. floors: no expert (zero output: relative error 1) and the train mean of the 35B output.

The 35B side needs two files from its llama.cpp reference run (not produced yet; see docs/SPEC-qdh-phase2.md):
  --a-rtr2  the 35B's RTR2 recording (its MoE inputs; the keys are (request, pos))
  --a-moe   an .npz with, per 35B layer l: L<l>_req int64, L<l>_pos int64, L<l>_y float32 [n, 2048] (ffn_moe_out, routed only)

Usage
  expert_probe.py --report DIR/report.json --a-rtr2 REC35B --a-moe MOE35B.npz [--top-experts 1 10] [--pairs 3] [--out DIR]
  expert_probe.py --selftest [--out DIR]   checks the pack offsets against the GGUF headers, one expert on random input, the
                                            router weights, and the map-back fit on a planted linear map

Memory: one expert is dequantised at a time per layer pair (about 20 MB as float32); the shards are memory-mapped, not read.
Run under a memory cap, nice -n 19:  systemd-run --scope -p MemoryMax=8G nice -n 19 /home/Projects/Strata/.venv/bin/python ...
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import align  # noqa: E402  (read_rtr2, fit_pair, split helpers)

GGUF_PY = os.environ.get("STRATA_GGUF_PY", "/home/Projects/Strata/third_party/llama.cpp/gguf-py")
PACK_DIR = "/mnt/nvme/strata-data/packs/q4kxl"
SHARD_DIR = "/mnt/nvme/models/qwen38-flash-next-unsloth-v31/UD-Q4_K_XL"
MAIN_SHARD = "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"
N_EMBD, N_FF, N_EXP = 2560, 640, 512


def gguf_mod():
    if GGUF_PY not in sys.path:
        sys.path.insert(0, GGUF_PY)
    import gguf                   # noqa: WPS433  (gguf-py from the Strata checkout)
    import gguf.constants, gguf.quants  # noqa: F401
    return gguf


class Pack:
    """QFN's expert blobs as native_experts.txt describes them: per layer, the per-expert gate, up and down slices in the shard
    named by the line's shard column (or the main shard), expert e's slice at offset + e * per-expert bytes."""

    def __init__(self, native_txt: str = os.path.join(PACK_DIR, "native_experts.txt"), shard_dir: str = SHARD_DIR):
        self.g = gguf_mod()
        self.shard_dir = shard_dir
        self.lines = {}
        for line in open(native_txt):
            if not line.strip() or line.startswith("#"):
                continue
            f = line.split()
            l, gu, dt, off, blob, go, uo, do = (int(x) for x in f[:8])
            names = f[8].split(",") if len(f) > 8 else [MAIN_SHARD]
            if len(names) == 1:
                names = names * 3
            self.lines[l] = {"gu": gu, "dt": dt, "blob": blob, "off": (go, uo, do), "shard": names}
        self._shards = {}
        self._routers = {}

    def per_expert_bytes(self, qtype: int, n_elems: int) -> int:
        block, nbytes = self.g.constants.GGML_QUANT_SIZES[self.g.GGMLQuantizationType(qtype)]
        assert n_elems % block == 0
        return n_elems // block * nbytes

    def _mm(self, name: str):
        if name not in self._shards:
            self._shards[name] = np.memmap(os.path.join(self.shard_dir, name), dtype=np.uint8, mode="r")
        return self._shards[name]

    def expert(self, layer: int, e: int):
        """(gate [640, 2560], up [640, 2560], down [2560, 640]) of expert e, as float32."""
        L = self.lines[layer]
        G = self.per_expert_bytes(L["gu"], N_FF * N_EMBD)
        D = self.per_expert_bytes(L["dt"], N_FF * N_EMBD)
        assert G + G + D == L["blob"], "blob size does not match the three role sizes"
        out = []
        for role, (base, nb, qt, shape) in enumerate([
                (L["off"][0], G, L["gu"], (N_FF, N_EMBD)), (L["off"][1], G, L["gu"], (N_FF, N_EMBD)),
                (L["off"][2], D, L["dt"], (N_EMBD, N_FF))]):
            raw = np.array(self._mm(L["shard"][role])[base + e * nb: base + (e + 1) * nb]).reshape(shape[0], -1)
            out.append(self.g.quants.dequantize(raw, self.g.GGMLQuantizationType(qt)).astype(np.float32).reshape(shape))
        return out

    def router(self, layer: int) -> np.ndarray:
        """blk.<layer>.ffn_gate_inp.weight as [512, 2560] float32 (the shard that holds it is found from the headers)."""
        if layer in self._routers:
            return self._routers[layer]
        name = "blk.%d.ffn_gate_inp.weight" % layer
        for shard in sorted(os.listdir(self.shard_dir)):
            if not shard.endswith(".gguf"):
                continue
            r = self.g.GGUFReader(os.path.join(self.shard_dir, shard), "r")
            for t in r.tensors:
                if t.name == name:
                    self._routers[layer] = np.array(t.data, dtype=np.float32).reshape(N_EXP, N_EMBD)
                    return self._routers[layer]
        raise KeyError(name)

    def offsets_match_headers(self, layers) -> list:
        """(layer, ok) for the gate slice of each layer: native_experts offset == the tensor's data_offset in its shard."""
        res = []
        for l in layers:
            name = "blk.%d.ffn_gate_exps.weight" % l
            shard = self.lines[l]["shard"][0]
            r = self.g.GGUFReader(os.path.join(self.shard_dir, shard), "r")
            t = next((t for t in r.tensors if t.name == name), None)
            res.append((l, t is not None and int(t.data_offset) == self.lines[l]["off"][0]))
        return res


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def silu(z: np.ndarray) -> np.ndarray:
    return z / (1.0 + np.exp(-z))


def routed(pack: Pack, layer: int, X: np.ndarray, top: int, Wr: np.ndarray | None = None):
    """QFN's routed MoE output for rows X [n, 2560]: top experts by its own router, weights renormalised over the top ones."""
    Wr = pack.router(layer) if Wr is None else Wr
    p = softmax(X @ Wr.T)
    idx = np.argsort(-p, axis=1)[:, :top]
    w = np.take_along_axis(p, idx, axis=1)
    w = w / w.sum(1, keepdims=True)
    Y = np.zeros((X.shape[0], N_EMBD), np.float32)
    for e in np.unique(idx):
        rows, cols = np.where(idx == e)
        g, u, d = pack.expert(layer, int(e))
        h = silu(X[rows] @ g.T) * (X[rows] @ u.T)
        Y[rows] += w[rows, cols][:, None] * (h @ d.T)
    return Y, idx, w


def metrics(Y: np.ndarray, P: np.ndarray) -> dict:
    return {"r2": align.r2(Y, P), "cos": align.cosine(Y, P), "rel_err": align.rel_err(Y, P)}


def probe_pair(pack: Pack, pair: dict, rec_a: dict, moe_a: dict, splits: dict, tops: list, out: str, a_h: int) -> dict:
    a_layer, b_layer = pair["a_layer"], pair["b_layer"]
    Wf = np.load(pair["files"]["fwd_W"])
    mxf, myf = np.load(pair["files"]["fwd_in_mean"]), np.load(pair["files"]["fwd_out_mean"])
    lay = rec_a[a_layer]
    keys = lay["req"] * align.KEY + lay["pos"]
    ykeys = moe_a["L%d_req" % a_layer] * align.KEY + moe_a["L%d_pos" % a_layer]
    order = np.argsort(ykeys)
    pos = np.searchsorted(ykeys[order], keys)
    pos = np.clip(pos, 0, len(order) - 1)
    have = ykeys[order][pos] == keys
    sel = np.where(have)[0]
    yrows = order[pos[sel]]
    Xall = align.bf16_to_f32(lay["x"][sel])
    Yall = moe_a["L%d_y" % a_layer][yrows].astype(np.float32)
    req = lay["req"][sel]
    tr = np.isin(req, splits["train"])
    va = np.isin(req, splits["val"])
    te = np.isin(req, splits["test"])
    res = {"a_layer": a_layer, "b_layer": b_layer, "rows": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
           "tops": {}}
    if te.sum() == 0 or tr.sum() < 16:
        res["error"] = "too few rows (train %d test %d)" % (tr.sum(), te.sum())
        return res
    Xq = (Xall - mxf) @ Wf + myf              # 35B MoE input -> QFN expert-input space
    for top in tops:
        Yq, idx, w = routed(pack, b_layer, Xq, top)
        fit, Wb, mxb, myb = align.fit_pair(Yq[tr], Yall[tr], Yq[va], Yall[va], Yq[te], Yall[te])
        floor_zero = metrics(Yall[te], np.zeros_like(Yall[te]))
        floor_mean = metrics(Yall[te], np.broadcast_to(Yall[tr].mean(0), Yall[te].shape))
        name = "top%d" % top
        for nm, arr in (("back_W", Wb), ("back_in_mean", mxb), ("back_out_mean", myb)):
            np.save(os.path.join(out, "maps", "a%02d_b%02d_%s_%s.npy" % (a_layer, b_layer, name, nm)), np.asarray(arr, np.float32))
        res["tops"][name] = {"mapped_back": fit, "no_expert_floor": floor_zero, "train_mean_floor": floor_mean,
                             "router_mass_top1": float(w[:, 0].mean()), "distinct_experts": int(len(np.unique(idx)))}
        print("  35B L%02d -> QFN L%02d top%d: back-map test R2 %.3f cos %.3f relerr %.3f | floors: no expert relerr %.2f, train mean relerr %.2f | experts used %d"
              % (a_layer, b_layer, top, fit["test_r2"], fit["test_cos"], fit["test_rel_err"], floor_zero["rel_err"],
                 floor_mean["rel_err"], len(np.unique(idx))))
    return res


def run(report_path: str, a_rtr2: str, a_moe: str, tops: list, n_pairs: int, out: str) -> dict:
    with open(report_path) as f:
        rep = json.load(f)
    os.makedirs(os.path.join(out, "maps"), exist_ok=True)
    rec_a = align.read_rtr2(a_rtr2, rep["a"]["H"])
    moe = dict(np.load(a_moe))
    pack = Pack()
    results = []
    for pair in rep["pairs"][:n_pairs]:
        results.append(probe_pair(pack, pair, rec_a, moe, rep["splits"], tops, out, rep["a"]["H"]))
    out_json = {"report": report_path, "tops": tops, "pairs": results}
    with open(os.path.join(out, "expert_probe.json"), "w") as f:
        json.dump(out_json, f, indent=1)
    return out_json


def selftest(out: str) -> int:
    os.makedirs(out, exist_ok=True)
    ok = True
    pack = Pack()
    layers = [0, 1, 47]
    checks = pack.offsets_match_headers(layers)
    print("SELFTEST gate offsets == GGUF data_offset:", checks)
    ok &= all(c[1] for c in checks)
    # one expert on random input: shapes, finite output, router weights
    rng = np.random.default_rng(7)
    g, u, d = pack.expert(0, 3)
    rms = [float(np.sqrt((m ** 2).mean())) for m in (g, u, d)]
    print("SELFTEST expert L0 e3 shapes", g.shape, u.shape, d.shape, "rms gate/up/down %.4f %.4f %.4f" % tuple(rms))
    ok &= g.shape == (N_FF, N_EMBD) and d.shape == (N_EMBD, N_FF) and all(np.isfinite(m).all() for m in (g, u, d))
    X = rng.standard_normal((4, N_EMBD)).astype(np.float32)
    Y, idx, w = routed(pack, 0, X, 10)
    print("SELFTEST routed top-10 on random input: out shape", Y.shape, "finite", bool(np.isfinite(Y).all()),
          "weights sum", np.round(w.sum(1), 6).tolist(), "distinct experts per row", [len(set(r)) for r in idx.tolist()])
    ok &= Y.shape == (4, N_EMBD) and np.allclose(w.sum(1), 1.0, atol=1e-5) and all(len(set(r)) == 10 for r in idx.tolist())
    # the map-back fit recovers a planted linear map from QFN-space outputs to 35B-space outputs
    # rows >> 2560 features: the map has 2560 x 2048 unknowns, so the fit needs thousands of tokens (see the spec)
    n = 8000
    Yq = rng.standard_normal((n, N_EMBD)).astype(np.float32) * 0.1
    M = rng.standard_normal((N_EMBD, 2048)).astype(np.float32) / np.sqrt(N_EMBD)
    Y35 = Yq @ M + 0.01 * rng.standard_normal((n, 2048)).astype(np.float32)
    fit, _, _, _ = align.fit_pair(Yq[:6000], Y35[:6000], Yq[6000:7000], Y35[6000:7000], Yq[7000:], Y35[7000:])
    print("SELFTEST map-back fit on a planted map: test R2 %.4f" % fit["test_r2"])
    # the planted noise (1e-4 against a 1e-2 signal per output) caps R^2 near 0.99; 0.97 leaves room for the ridge's finite-sample loss
    ok &= fit["test_r2"] > 0.97
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", help="align.py report.json")
    ap.add_argument("--a-rtr2", help="the 35B's RTR2 recording")
    ap.add_argument("--a-moe", help=".npz of the 35B's ffn_moe_out per layer (see the module doc)")
    ap.add_argument("--top-experts", type=int, nargs="+", default=[1, 10], help="routed experts per token to run")
    ap.add_argument("--pairs", type=int, default=3, help="how many of the report's best pairs to probe")
    ap.add_argument("--out", default="/mnt/nvme/strata-data/qdh/expert_probe")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest(args.out)
    if not (args.report and args.a_rtr2 and args.a_moe):
        ap.error("--report, --a-rtr2 and --a-moe are required (or --selftest)")
    res = run(args.report, args.a_rtr2, args.a_moe, args.top_experts, args.pairs, args.out)
    for p in res["pairs"]:
        if "error" in p:
            print("L%02d: %s" % (p["a_layer"], p["error"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
