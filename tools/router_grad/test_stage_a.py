"""Tests for tools/router_grad/stage_a.py on a tiny synthetic model: a GGUF written with the gguf package, an RTR2 trace with GRADL/GRADF
records (written with trace_reader's conventions), and an independent numpy reference of the head for the engine-dump check.
No GPU, no engine, no real model data.

Checks (names as in the notes and the task): (a) recomputed routing weights equal the recorded ones; (b) analytic gradient against
torch autograd of the reference and central finite differences; (c) head logits against the dump; (d) the realised delta's
predicted loss change against the central difference of the reference loss.

Run (2 GB cap, as the lead runs it):
  systemd-run --scope -q -p MemoryMax=2G -p MemorySwapMax=0 nice -n 15 /usr/bin/python3 tools/router_grad/test_stage_a.py
"""
import json
import os
import struct
import sys
import tempfile
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "predictor"))
sys.path.insert(0, os.path.join(HERE, "..", "qdh"))
import gguf  # noqa: E402
import router_delta  # noqa: E402
import stage_a as sa  # noqa: E402

N, HC, LR, NE, K, V, NL = 256, 4, 8, 12, 3, 50, 2
L = NL - 1
HCN = HC * N
IDENT = 0x0123456789ABCDEF


def _bf16_exact(a):
    return sa.f32_to_bf16_rne(a.astype(np.float32))


def build_model(d, rng):
    """writes the GGUF; returns the numpy arrays the engine would hold (bf16-exact where the engine holds bf16)"""
    wn = (1 + 0.1 * rng.standard_normal(HCN)).astype(np.float32)
    wd = _bf16_exact(0.05 * rng.standard_normal((LR, HCN)))
    wu = _bf16_exact(0.05 * rng.standard_normal((HCN, LR)))
    wo = (0.1 * rng.standard_normal((V, N))).astype(np.float32)
    wr = _bf16_exact(0.5 * rng.standard_normal((NE, N)))
    wo_q = gguf.quants.dequantize(gguf.quants.quantize(wo, gguf.GGMLQuantizationType.Q8_0), gguf.GGMLQuantizationType.Q8_0)
    path = os.path.join(d, "synthetic.gguf")
    w = gguf.GGUFWriter(path, "synthetic")
    w.add_tensor("output_hc_norm.weight", wn)
    w.add_tensor("output_hc_down.weight", wd)
    w.add_tensor("output_hc_up.weight", wu)
    w.add_tensor("output.weight", gguf.quants.quantize(wo, gguf.GGMLQuantizationType.Q8_0), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    w.add_tensor("blk.%d.ffn_gate_inp.weight" % L, wr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path, dict(wn=wn, wd=wd, wu=wu, wo=wo_q.astype(np.float32), wr=wr)


# ------------------------------------------------------------------------------------------- the engine's forward (synthetic)
def np_bf16(x):
    return sa.f32_to_bf16_rne(np.asarray(x, np.float32)).astype(np.float64)


def np_q8k(x):
    out = np.zeros_like(x)
    for b in range(x.size // 256):
        xb = x[b * 256:(b + 1) * 256]
        j = int(np.argmax(np.abs(xb)))
        if abs(xb[j]) == 0:
            continue
        iscale = -127.0 / xb[j]
        q = np.minimum(127.0, np.rint(iscale * xb))
        out[b * 256:(b + 1) * 256] = q * (1.0 / iscale)
    return out


def np_head_logits(R, m):
    """numpy float64 reference of the head with the engine's roundings: an explicit per-row loop (independent of stage_a)"""
    lg = np.zeros(V)
    rs = np.array([1.0 / np.sqrt(np.mean(R[c] ** 2) + 1e-6) for c in range(HC)])
    xn = np.stack([R[c] * rs[c] * m["wn"].reshape(HC, N)[c] for c in range(HC)])
    xq = np_bf16(xn).reshape(-1)
    lo_raw = m["wd"].astype(np.float64) @ xq
    u = lo_raw / HC
    lo = u / (1 + np.exp(-u))
    lq = np_bf16(lo)
    g = (m["wu"].astype(np.float64) @ lq).reshape(HC, N)
    mixed = (xn * (1 / (1 + np.exp(-g)))).sum(0) / HC
    mq = np_q8k(mixed)
    return m["wo"].astype(np.float64) @ mq


def synth_chunk(rng, n, m):
    """one chunk: the routing, the combine inputs and the residual the engine would record"""
    x = _bf16_exact(0.5 * rng.standard_normal((n, N))).astype(np.float32)
    logits = (x.astype(np.float64) @ m["wr"].astype(np.float64).T).astype(np.float32)
    ids = np.argsort(-logits, axis=1)[:, :K].astype(np.int32)
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    pk = np.take_along_axis(p, ids, 1)
    w = (pk / pk.sum(1, keepdims=True)).astype(np.float32)
    y = (0.3 * rng.standard_normal((n, K, N))).astype(np.float32)
    sh = (0.3 * rng.standard_normal((n, N))).astype(np.float32)
    sg = rng.standard_normal(n).astype(np.float32)
    inj = rng.standard_normal((n, HC)).astype(np.float32)
    R_before = rng.standard_normal((n, HC, N)).astype(np.float32)
    bo = (w[..., None] * y).sum(1) + sh / (1 + np.exp(-sg))[:, None]
    scale = 2 / (1 + np.exp(-inj / HC))
    R_out = (R_before + bo[:, None, :] * scale[..., None]).astype(np.float32)
    return dict(x=x, logits=logits, ids=ids, w=w, y=y, sh=sh, sg=sg, inj=inj, R=R_out)


# ------------------------------------------------------------------------------------------- trace writer (trace_reader conventions)
def write_trace(path, chunks, pos0=0):
    """chunks: list of (request, rows-with-x mask or None (all), layer, dict from synth_chunk, tok, attach)
    attach=True: a prefill record of the last layer, then GRADL (attached) and GRADF.  attach=False: GRADL alone (no prefill record)."""
    with open(path, "wb") as f:
        f.write(b"RTR2")
        for req, xmask, ch, tok, attach in chunks:
            n = ch["logits"].shape[0]
            pos = np.arange(n, dtype=np.int32) + pos0
            tok = np.asarray(tok, np.int32)
            f.write(struct.pack("<IHHI", req, 0xFFFE, 0, n))
            if attach:
                rows = [i for i in range(n) if xmask is None or xmask[i]]
                f.write(struct.pack("<IHHHBB", req, 0xFFFD, L, len(rows), K, 0))
                for i in rows:
                    f.write(struct.pack("<ii", int(pos[i]), int(tok[i])))
                    f.write((ch["x"][i].view(np.uint32) >> 16).astype("<u2").tobytes())   # exact: x is bf16-valued
                    f.write(ch["ids"][i].astype("<i2").tobytes())
            f.write(struct.pack("<IHHHBB", req, 0xFFFB, L, n, K, 0))
            f.write(struct.pack("<HHHH", NE, N, HC, 0))
            f.write(np.stack([pos, tok], 1).astype("<i4").tobytes())
            f.write(ch["logits"].astype("<f4").tobytes())
            f.write(ch["ids"].astype("<i4").tobytes())
            f.write(ch["w"].astype("<f4").tobytes())
            f.write(ch["y"].astype("<f4").tobytes())
            f.write(ch["sh"].astype("<f4").tobytes())
            f.write(ch["sg"].astype("<f4").tobytes())
            f.write(ch["inj"].astype("<f4").tobytes())
            f.write(struct.pack("<IHHHBB", req, 0xFFFA, L, n, 0, 0))
            f.write(struct.pack("<HHHH", 0, N, HC, 0))
            f.write(np.stack([pos, tok], 1).astype("<i4").tobytes())
            f.write(ch["R"].astype("<f4").tobytes())


def _dense(m):
    return sa.DenseHead(m["wn"], m["wd"], m["wu"], m["wo"], HC)


def _setup(d, seed=7, n=6):
    rng = np.random.default_rng(seed)
    gpath, m = build_model(d, rng)
    ch = synth_chunk(rng, n, m)
    tok = rng.integers(0, V, n)
    return rng, gpath, m, ch, tok


def _read_chunk(trace):
    return next(sa.iter_chunks(trace, N, HC))


# ------------------------------------------------------------------------------------------- tests
def test_primitives():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3, N)) * 2
    ref = np_q8k(x.reshape(-1)).reshape(3, N)
    got = sa.q8k(torch.as_tensor(x)).numpy()
    assert np.abs(got - ref).max() < 1e-6, np.abs(got - ref).max()
    v = rng.standard_normal(2000).astype(np.float32)
    assert np.array_equal(sa.f32_to_bf16_rne(v), torch.as_tensor(v).to(torch.bfloat16).float().numpy())
    print("  ok primitives: Q8_K and bf16 RNE agree with the numpy transcription")


def test_iter_chunks_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        rng, gpath, m, ch, tok = _setup(d)
        tr = os.path.join(d, "t.bin")
        write_trace(tr, [(1, None, ch, tok, True)])
        got = _read_chunk(tr)
        assert got.n == 6 and got.layer == L and got.has_x.all()
        assert np.array_equal(got.logits, ch["logits"]) and np.array_equal(got.ids, ch["ids"])
        assert np.array_equal(got.y, ch["y"]) and np.array_equal(got.R, ch["R"]) and np.array_equal(got.X, ch["x"])
        assert np.array_equal(got.tok, tok.astype(np.int32))
        print("  ok iter_chunks: GRADL + GRADF + router input round-trip exact")


def test_a_routing_and_b_gradient_and_c_head():
    with tempfile.TemporaryDirectory() as d:
        rng, gpath, m, ch, tok = _setup(d)
        tr = os.path.join(d, "t.bin")
        write_trace(tr, [(1, None, ch, tok, True)])
        got = _read_chunk(tr)
        head = _dense(m)
        wts = head.tensors(torch.float64)
        dump = os.path.join(d, "first.bin")
        # the engine's dump: the last row, numpy head with the engine's roundings
        np_head_logits(ch["R"][-1].astype(np.float64), m).astype(np.float32).tofile(dump)
        rep = sa.check_chunk(got, head, wts, torch.float64, dump, -1, fd_rows=2)
        print("  (a) max |w_recomputed - w_recorded| = %.3g" % rep["a_max_abs_w_diff"])
        assert rep["a_max_abs_w_diff"] < 1e-6
        print("  (b) analytic vs autograd rel %.3g ; autograd vs central FD rel %.3g over %d entries (rows %s)"
              % (rep["b_analytic_vs_autograd_rel"], rep["b_autograd_vs_fd_rel_max"], rep["b_fd_entries"], rep["b_rows"]))
        assert rep["b_analytic_vs_autograd_rel"] < 1e-6
        assert rep["b_autograd_vs_fd_rel_max"] < 1e-6
        c = rep["c_engine_rounding"]
        print("  (c) head logits vs engine dump (engine roundings): max abs %.3g (ref max %.3g), top-1 torch %d engine %d agree %s"
              % (c["max_abs"], c["ref_max_abs"], c["top1_torch"], c["top1_engine"], c["top1_agree"]))
        assert c["max_abs"] < 1e-6 * c["ref_max_abs"] and c["top1_agree"]     # the dump is float32: 1e-6 relative is its precision
        print("      no-rounding variant max abs %.3g (shows the roundings are real, not zero)" % rep["c_no_rounding"]["max_abs"])
        assert rep["c_no_rounding"]["max_abs"] > c["max_abs"]


def test_grad_matches_autograd_dW_and_cli():
    with tempfile.TemporaryDirectory() as d:
        rng, gpath, m, ch, tok = _setup(d)
        tr = os.path.join(d, "t.bin")
        write_trace(tr, [(1, None, ch, tok, True)])
        out = os.path.join(d, "out")
        summ = sa.main(["grad", "--trace", tr, "--gguf", gpath, "--out", out, "--dtype", "f64", "--rounding", "none"])
        assert summ == 0
        dW = np.load(os.path.join(out, "dW.npy")).astype(np.float64)
        losses = json.load(open(os.path.join(out, "losses.json")))
        # autograd of the reference loss with respect to the router matrix itself
        head = _dense(m)
        wts = head.tensors(torch.float64)
        Wt = torch.as_tensor(m["wr"], dtype=torch.float64).clone().requires_grad_(True)
        Xt = torch.as_tensor(ch["x"], dtype=torch.float64)
        z = Xt @ Wt.T
        rows = np.arange(ch["logits"].shape[0])
        loss = sa.ref_loss_rows(z, _read_chunk(tr), rows, head, wts, torch.float64)
        (gW,) = torch.autograd.grad(loss, Wt)
        err = np.abs(dW - gW.numpy()).max() / (np.abs(gW.numpy()).max() + 1e-300)
        print("  dW (chain, f64, no rounding) vs autograd through X W^T: rel %.3g ; total loss %.6f (autograd %.6f)"
              % (err, losses["total_loss"], float(loss)))
        assert err < 1e-6 and abs(losses["total_loss"] - float(loss)) < 1e-6 * abs(float(loss))
        cost = sa.main(["cost", "--trace", tr, "--gguf", gpath, "--dtype", "f32"])
        assert cost == 0
        print("  ok grad CLI writes dW.npy (%s), losses.json, chunks.npz; cost runs" % (dW.shape,))


def test_strict_missing_x_and_standalone_gradl():
    with tempfile.TemporaryDirectory() as d:
        rng, gpath, m, ch, tok = _setup(d)
        ch2 = synth_chunk(rng, 6, m)
        mask = np.array([True, False, True, False, True, False])
        tr = os.path.join(d, "t.bin")
        write_trace(tr, [(2, mask, ch, tok, True), (3, None, ch2, tok, False)])
        chunks = list(sa.iter_chunks(tr, N, HC))
        assert len(chunks) == 2 and chunks[0].has_x.tolist() == mask.tolist() and not chunks[1].has_x.any()
        out = os.path.join(d, "out")
        refused = False
        try:
            sa.main(["grad", "--trace", tr, "--gguf", gpath, "--out", out, "--dtype", "f64"])
        except SystemExit:
            refused = True
        assert refused, "strict mode must refuse rows without x"
        sa.main(["grad", "--trace", tr, "--gguf", gpath, "--out", out, "--dtype", "f64", "--allow-missing-x"])
        print("  ok missing x: strict mode refuses; --allow-missing-x drops those rows from dW (partial and standalone GRADL chunks read)")


def test_d_plan_predicts_realised_change():
    with tempfile.TemporaryDirectory() as d:
        rng, gpath, m, ch, tok = _setup(d)
        tr = os.path.join(d, "t.bin")
        write_trace(tr, [(1, None, ch, tok, True)])
        out = os.path.join(d, "out")
        sa.main(["grad", "--trace", tr, "--gguf", gpath, "--out", out, "--dtype", "f64", "--rounding", "none"])
        plan_dir = os.path.join(d, "plan")
        sa.main(["plan", "--chunks", os.path.join(out, "chunks.npz"), "--gguf", gpath, "--layer", str(L), "--n-layers", str(NL),
                        "--identity", hex(IDENT), "--expert", "4", "--seed", "3", "--alphas", "0.05", "-0.05", "--out", plan_dir])
        plan = json.load(open(os.path.join(plan_dir, "plan.json")))
        assert len(plan["rows"]) == 2
        # measured: the reference loss on the realised perturbed logits (fixed picks), central difference over the two realised signs
        chunk = _read_chunk(tr)
        head = _dense(m)
        wts = head.tensors(torch.float64)
        rows_all = np.arange(chunk.n)
        W = m["wr"]
        w = np.random.default_rng(3).standard_normal(N)
        w = w / np.linalg.norm(w)
        b = np.zeros(NE)
        b[4] = 1.0

        def loss_at(alpha):
            Wp = sa.realised_router(W, alpha, b, w).astype(np.float64)
            z = torch.as_tensor(chunk.logits, dtype=torch.float64) + torch.as_tensor(chunk.X.astype(np.float64) @ (Wp - W).T)
            return float(sa.ref_loss_rows(z, chunk, rows_all, head, wts, torch.float64))
        for r in plan["rows"]:
            # the side file parses back to the same alpha, b and w that the realised matrix was built from
            side = router_delta.read(r["side_file"])
            assert side["identity"] == IDENT and side["layers"][L][0] == np.float32(r["alpha"])
            assert np.array_equal(side["layers"][L][1], b) and np.allclose(side["layers"][L][2], w, rtol=0, atol=1e-7)
        p_plus = [r for r in plan["rows"] if r["alpha"] > 0][0]
        p_minus = [r for r in plan["rows"] if r["alpha"] < 0][0]
        meas = loss_at(0.05) - loss_at(-0.05)
        pred = p_plus["predicted_loss_change"] - p_minus["predicted_loss_change"]
        rel = abs(meas - pred) / (abs(meas) + 1e-12)
        print("  (d) predicted change %.6g vs measured (reference loss, realised perturbed logits) %.6g ; rel diff %.3g; entries lost to bf16 at +a: %d"
              % (pred, meas, rel, p_plus["entries_lost_to_bf16"]))
        assert rel < 1e-3, rel


class RandomBlockHead:
    """A head whose vocabulary blocks are generated on demand (seeded per block, so both passes see the same rows): the production shape
    (V 248320, n_embd 2048) without holding the 2 GB matrix.  Only for the memory and time probe (`--scale`)."""

    def __init__(self, n_embd, hc, lr, n_vocab, seed=5):
        g = torch.Generator().manual_seed(seed)
        self.n_embd, self.hc, self.lr, self.n_vocab, self.seed = n_embd, hc, lr, n_vocab, seed
        self.wn = (1 + 0.1 * torch.randn(hc * n_embd, generator=g)).float()
        self.wd = (0.02 * torch.randn(lr, hc * n_embd, generator=g)).float()
        self.wu = (0.02 * torch.randn(hc * n_embd, lr, generator=g)).float()

    def tensors(self, dtype):
        return self.wn.to(dtype), self.wd.to(dtype), self.wu.to(dtype)

    def vocab_blocks(self, dtype, vb=8192):
        for v0 in range(0, self.n_vocab, vb):
            g = torch.Generator().manual_seed(self.seed * 1000003 + v0)
            yield v0, (0.05 * torch.randn(min(vb, self.n_vocab - v0), self.n_embd, generator=g)).to(dtype)


PROBE_PEAK_LIMIT_MB = 1800      # the whole process (torch included) must stay under the 2 GB cap with room for the reader


def probe_scale(n=1000, ne=256, k=8, n_embd=2048, hc=4, lr=256, n_vocab=248320):
    """one chunk at production shape (T 1000, 256 experts, top 8, n_embd 2048, HC 4, vocab 248320): time and peak RSS of the chain.
    Asserts the peak is under PROBE_PEAK_LIMIT_MB (run it under the 2 GB cap)."""
    import resource
    torch.set_num_threads(3)
    rng = np.random.default_rng(0)
    logits = rng.standard_normal((n, ne)).astype(np.float32)
    ids = np.argsort(-logits, 1)[:, :k].astype(np.int32)
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    pk = np.take_along_axis(p, ids, 1)
    w = (pk / pk.sum(1, keepdims=True)).astype(np.float32)
    ch = sa.Chunk(request=1, layer=0, pos=np.arange(n, dtype=np.int32), tok=rng.integers(0, n_vocab, n).astype(np.int32),
                  logits=logits, ids=ids, w=w, y=(0.3 * rng.standard_normal((n, k, n_embd))).astype(np.float32),
                  sh=(0.3 * rng.standard_normal((n, n_embd))).astype(np.float32), sg=rng.standard_normal(n).astype(np.float32),
                  inj=rng.standard_normal((n, hc)).astype(np.float32),
                  R=rng.standard_normal((n, hc, n_embd)).astype(np.float32), X=np.zeros((n, n_embd), np.float32),
                  has_x=np.zeros(n, bool))
    head = RandomBlockHead(n_embd, hc, lr, n_vocab)
    wts = head.tensors(torch.float32)
    base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    t0 = time.perf_counter()
    res = sa.grad_chunk(ch, head, wts, torch.float32, rounding=True)
    dt = time.perf_counter() - t0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print("  probe T=%d NE=%d K=%d N=%d HC=%d V=%d: %.1f s, loss %.3f, peak RSS %.0f MB (before the chain %.0f MB)"
          % (n, ne, k, n_embd, hc, n_vocab, dt, res["loss"], peak, base))
    assert peak < PROBE_PEAK_LIMIT_MB, "peak RSS %.0f MB is over the %d MB probe limit" % (peak, PROBE_PEAK_LIMIT_MB)
    return peak


def test_loss_subcommand_matches_grad():
    """`loss` (forward only, from the GRADF residual) reproduces the per-chunk losses that `grad` wrote, and --chunks selects."""
    with tempfile.TemporaryDirectory() as d:
        rng, gpath, m, ch, tok = _setup(d)
        ch2 = synth_chunk(rng, 5, m)
        tok2 = rng.integers(0, V, 5)
        tr = os.path.join(d, "t.bin")
        write_trace(tr, [(1, None, ch, tok, True), (2, None, ch2, tok2, True)])
        out = os.path.join(d, "out")
        sa.main(["grad", "--trace", tr, "--gguf", gpath, "--out", out, "--dtype", "f64", "--rounding", "none"])
        losses = json.load(open(os.path.join(out, "losses.json")))
        lf = os.path.join(d, "loss.json")
        sa.main(["loss", "--trace", tr, "--gguf", gpath, "--out", lf, "--dtype", "f64", "--rounding", "none"])
        got = json.load(open(lf))
        for a, b in zip(losses["chunks"], got["chunks"]):
            assert abs(a["loss"] - b["loss"]) < 1e-9 * abs(a["loss"]), (a["loss"], b["loss"])
        assert len(got["chunks"]) == 2
        sel = os.path.join(d, "sel.json")
        sa.main(["loss", "--trace", tr, "--gguf", gpath, "--out", sel, "--chunks", "1"])
        only = json.load(open(sel))
        assert [c["index"] for c in only["chunks"]] == [1]
        # the npz written one array at a time reads back with np.load
        z = np.load(os.path.join(out, "chunks.npz"))
        assert z["1_dz"].shape == (5, NE) and z["0_hasx"].all()
        print("  ok loss subcommand: per-chunk losses equal grad's; --chunks selects; chunks.npz reads back")


if __name__ == "__main__":
    import time  # noqa: F401  (used by probe_scale)
    if "--scale" in sys.argv:
        probe_scale()
        print("  PASS")
        sys.exit(0)
    tests = [test_primitives, test_iter_chunks_roundtrip, test_a_routing_and_b_gradient_and_c_head,
             test_grad_matches_autograd_dW_and_cli, test_strict_missing_x_and_standalone_gradl, test_d_plan_predicts_realised_change,
             test_loss_subcommand_matches_grad]
    failed = 0
    for t in tests:
        print(t.__name__)
        try:
            t()
            print("  PASS")
        except Exception as e:  # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print("  FAIL:", e)
    print("%d of %d passed" % (len(tests) - failed, len(tests)))
    sys.exit(1 if failed else 0)
