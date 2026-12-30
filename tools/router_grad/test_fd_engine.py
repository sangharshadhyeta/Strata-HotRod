"""Tests for tools/router_grad/fd_engine.py with a MOCK evaluator: no engine, no GPU, no real model, numpy only (the optional
check against stage_a.py imports torch and is skipped when torch is missing).

The mock NLL(delta file) reads the RDL1 side file that plan / probe_files wrote (router_delta.read), forms the realised router
(bf16(W + alpha b w^T)) and returns a function of it, so the driver is tested on the files it writes, not on its own arrays.

Checks
  1. the realised delta and the analytic / random directions (unit norms, b = e_E, seed reproducibility)
  2. plan writes the side files; the mock's linear loss recovers the predicted change exactly
  3. table: ratio 1.0 and zero curvature for a linear loss; nonzero curvature and a ratio off 1 for a quadratic one
  4. nll: the chunk sums from a run output (positions 0..R-2 of each segment)
  5. SPSA: one probe's estimate equals (g.u) u for a linear loss; SPSA steps reduce a quadratic mock loss over steps
  6. the CLI plan path (a tiny GGUF, the chunks npz) and stage_a's realised router agree (stage_a needs torch: skipped if absent)

Run (2 GB cap, one job at a time):
  systemd-run --scope -q -p MemoryMax=2G -p MemorySwapMax=0 nice -n 15 /usr/bin/python3 tools/router_grad/test_fd_engine.py
"""
import contextlib
import io
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "qdh"))
import fd_engine as fd  # noqa: E402
import router_delta  # noqa: E402

NE, N, NL, LAYER, IDENT = 8, 64, 4, 2, 0x0123456789ABCDEF


def make_model(rng):
    W = fd.f32_to_bf16_rne(0.5 * rng.standard_normal((NE, N)).astype(np.float32))
    return W


def make_chunks(rng, n_chunks=3, n=20):
    return {i: (rng.standard_normal((n, NE)).astype(np.float32), rng.standard_normal((n, N)).astype(np.float32))
            for i in range(n_chunks)}


def mock_linear(W, G, L0):
    """NLL(file) = L0 + sum(G * dW) with dW the realised change the file produces"""
    def nll(path):
        d = router_delta.read(path)
        alpha, b, w = d["layers"][LAYER]
        return L0 + fd.predicted_change(G, fd.realised_dW(W, alpha, b, w))
    return nll


def mock_quadratic(W, G, L0, kappa):
    """NLL(file) = L0 + s + kappa s^2 with s the linear change of the same file"""
    lin = mock_linear(W, G, 0.0)

    def nll(path):
        s = lin(path)
        return L0 + s + kappa * s * s
    return nll


def read_nll_map(plan_dir, nll, base):
    with open(os.path.join(plan_dir, "plan.json")) as f:
        rows = json.load(f)["rows"]
    m = {"base": base}
    for r in rows:
        m[r["side_file"]] = nll(os.path.join(plan_dir, r["side_file"]))
    return m


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


# ----------------------------------------------------------------------------------------------- 1. directions and realised delta
def test_directions_and_realised():
    rng = np.random.default_rng(3)
    W = make_model(rng)
    dW = rng.standard_normal((NE, N))
    b, w = fd.analytic_direction(dW, 5, NE)
    assert b[5] == 1.0 and np.count_nonzero(b) == 1
    assert close(float(np.linalg.norm(w)), 1.0) and close(float(w @ dW[5]), float(np.linalg.norm(dW[5])))
    dirs = fd.random_directions(NE, N, 3, seed=11)
    again = fd.random_directions(NE, N, 3, seed=11)
    for (b1, w1), (b2, w2) in zip(dirs, again):
        assert close(float(np.linalg.norm(b1)), 1.0) and close(float(np.linalg.norm(w1)), 1.0)
        assert np.array_equal(b1, b2) and np.array_equal(w1, w2)
    other = fd.random_directions(NE, N, 1, seed=12)[0][0]
    assert not np.array_equal(other, dirs[0][0])
    # the realised change is bf16(W + a b w^T) - W: zero where the term is below half an ulp, and close to the float term otherwise
    a = 0.02
    dr = fd.realised_dW(W, a, b, w)
    assert np.all(np.abs(dr - a * np.outer(b, w)) <= np.abs(W) * 2.0 ** -8 + 1e-12)
    print("  ok   directions unit norm, seed reproducible, realised change within one bf16 step of the float term")


# ----------------------------------------------------------------------------------------------- 2. plan and the linear mock
def test_plan_files_and_linear_prediction():
    rng = np.random.default_rng(5)
    W = make_model(rng)
    chunks = make_chunks(rng)
    G = fd.gradient_matrix(chunks)
    dW_an = G
    dirs = [("analytic", fd.analytic_direction(dW_an, 3, NE))] + [("rand0", fd.random_directions(NE, N, 1, seed=7)[0])]
    alphas = [1e-2, -1e-2, 3e-3, -3e-3]
    with tempfile.TemporaryDirectory() as td:
        rows = fd.plan_fd(W, G, dirs, alphas, LAYER, NL, IDENT, td)
        assert len(rows) == len(dirs) * len(alphas)
        for r in rows:
            d = router_delta.read(os.path.join(td, r["side_file"]))
            assert d["identity"] == IDENT and d["n_layers"] == NL and sorted(d["layers"]) == [LAYER]
            alpha, b, w = d["layers"][LAYER]
            assert close(alpha, float(np.float32(r["alpha"])), 1e-7)
        nll = mock_linear(W, G, 24401.3)
        m = read_nll_map(td, nll, 24401.3)
        for r in rows:
            meas = m[r["side_file"]] - 24401.3
            assert close(meas, r["predicted_loss_change"], 1e-9), (r, meas)
    print("  ok   plan writes RDL1 files the reader accepts; the linear mock's change equals the predicted change (1e-9)")


# ----------------------------------------------------------------------------------------------- 3. table
def test_table_linear_ratio_one_no_curvature():
    rng = np.random.default_rng(6)
    W = make_model(rng)
    chunks = make_chunks(rng)
    G = fd.gradient_matrix(chunks)
    dirs = [("analytic", fd.analytic_direction(G, 1, NE)), ("rand0", fd.random_directions(NE, N, 1, seed=2)[0])]
    alphas = [1e-2, -1e-2, 3e-3, -3e-3, 1e-3, -1e-3]
    with tempfile.TemporaryDirectory() as td:
        fd.plan_fd(W, G, dirs, alphas, LAYER, NL, IDENT, td)
        m = read_nll_map(td, mock_linear(W, G, 100.0), 100.0)
        with open(os.path.join(td, "plan.json")) as f:
            plan = json.load(f)
        rows = fd.table_rows(plan["rows"], m, m["base"])
        assert len(rows) == 2 * 3, len(rows)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            fd.print_table(rows)
        for r in rows:
            assert close(r["ratio_plus"], 1.0, 1e-8) and close(r["ratio_minus"], 1.0, 1e-8), r
            assert abs(r["curvature_offset"]) < 1e-8 * abs(r["measured_plus"]), r
            assert close(r["slope_ratio"], 1.0, 1e-8), r
    worst_even = max(abs(r["predicted_curvature"]) / abs(r["predicted_slope"]) for r in rows)
    print("  ok   table on a linear loss: ratio 1.0 both signs, slope ratio 1.0, curvature offset 0 (1e-8 relative), %d rows;"
          " the bf16 rounding's own even part is up to %.2e of the slope" % (len(rows), worst_even))


def test_table_quadratic_shows_curvature():
    rng = np.random.default_rng(8)
    W = make_model(rng)
    chunks = make_chunks(rng)
    G = fd.gradient_matrix(chunks)
    dirs = [("analytic", fd.analytic_direction(G, 1, NE))]
    alphas = [1e-2, -1e-2]
    kappa = 50.0
    with tempfile.TemporaryDirectory() as td:
        fd.plan_fd(W, G, dirs, alphas, LAYER, NL, IDENT, td)
        m = read_nll_map(td, mock_quadratic(W, G, 100.0, kappa), 100.0)
        with open(os.path.join(td, "plan.json")) as f:
            plan = json.load(f)
        rows = fd.table_rows(plan["rows"], m, m["base"])
        r = rows[0]
        s_p = r["predicted_plus"]
        s_m = r["predicted_minus"]
        exp_curv = kappa * (s_p * s_p + s_m * s_m) / 2.0 + (s_p + s_m) / 2.0
        assert abs(r["curvature"] - exp_curv) <= 1e-6 * abs(exp_curv), (r["curvature"], exp_curv)
        assert abs(r["curvature"]) > 1e-3
        assert abs(r["ratio_plus"] - 1.0) > 1e-3
    print("  ok   table on a quadratic loss: curvature %.4f (expected %.4f), ratio+ %.4f != 1" % (r["curvature"], exp_curv, r["ratio_plus"]))


# ----------------------------------------------------------------------------------------------- 4. nll from a run output
def test_run_nll_sums_prefix_rows():
    with tempfile.TemporaryDirectory() as td:
        tsv = os.path.join(td, "run.tsv")
        lines = []
        logp_a = {}
        for seg, base in (("code", -1.0), ("docs", -2.0)):
            first = len(lines)
            for pos in range(6):
                v = base - 0.1 * pos
                logp_a[(seg, pos)] = v
                lines.append("\t".join([str(pos), "7", "%.6f" % v, "7", "%.6f" % v, "1"] + ["0"] * 2 + ["1:%.6f" % v]))
            if seg == "code":
                seg_code = (first, len(lines))
            else:
                seg_docs = (first, len(lines))
        with open(tsv, "w") as f:
            f.write("\n".join(lines) + "\n")
        with open(tsv + ".seg.json", "w") as f:
            json.dump({"segments": [dict(name="code", first_line=seg_code[0], end_line=seg_code[1]),
                                    dict(name="docs", first_line=seg_docs[0], end_line=seg_docs[1])]}, f)
        r = fd.run_nll(tsv, rows=(3, 5))
        # R = 3: positions 0..1 ; R = 5: positions 0..3
        exp = []
        for seg in ("code", "docs"):
            for R in (3, 5):
                exp.append(-sum(logp_a[(seg, p)] for p in range(R - 1)))
        assert len(r["chunks"]) == 4
        for got, want in zip(r["chunks"], exp):
            assert close(got, want, 1e-6), (got, want)
        assert close(r["total"], sum(exp), 1e-6)
        assert r["names"] == ["code:3", "code:5", "docs:3", "docs:5"]
        try:
            fd.run_nll(tsv, rows=(9,))
            raise AssertionError("a missing position must refuse")
        except SystemExit:
            pass
    print("  ok   nll: chunk sums over positions 0..R-2 per segment and length; a missing position refuses")


# ----------------------------------------------------------------------------------------------- 5. SPSA
def test_spsa_linear_estimator_exact():
    rng = np.random.default_rng(9)
    st = dict(b=rng.standard_normal(NE), w=rng.standard_normal(N), layer=LAYER, n_layers=NL, identity=IDENT, step=0,
              base_history=[])
    g_b = rng.standard_normal(NE)
    g_w = rng.standard_normal(N)
    c = 1e-2
    ub = rng.choice([-1.0, 1.0], size=(4, NE))
    uw = rng.choice([-1.0, 1.0], size=(4, N))
    with tempfile.TemporaryDirectory() as td:
        names = fd.probe_files(st, ub, uw, c, td)

        def lin(path):
            d = router_delta.read(path)
            _, b, w = d["layers"][LAYER]
            return float(g_b @ b + g_w @ w)
        losses = [(lin(os.path.join(td, names["%02d+" % k])), lin(os.path.join(td, names["%02d-" % k]))) for k in range(4)]
    gb, gw = fd.spsa_gradient(ub, uw, c, losses)
    # for a linear loss: (L+ - L-)/(2c) = g.u exactly; the probe average is the mean of (g.u_k) u_k
    # one scalar per probe over the joint direction u = (u_b, u_w): s_k = g.u_k = g_b.u_b + g_w.u_w
    s_k = [g_b @ ub[k] + g_w @ uw[k] for k in range(4)]
    want_b = np.mean([s_k[k] * ub[k] for k in range(4)], axis=0)
    want_w = np.mean([s_k[k] * uw[k] for k in range(4)], axis=0)
    # the probe files hold b + s c u in float32, so the difference of two probes carries ~1e-7 |b| / c of rounding
    assert np.allclose(gb, want_b, rtol=1e-3, atol=1e-3) and np.allclose(gw, want_w, rtol=1e-3, atol=1e-3)
    print("  ok   SPSA estimator on a linear loss equals the probe average of (g.u) u (written and read probe files)")


def test_spsa_reduces_quadratic():
    rng = np.random.default_rng(13)
    target_b = rng.standard_normal(NE)
    target_w = rng.standard_normal(N) * 0.5
    b0 = rng.standard_normal(NE)
    w0 = rng.standard_normal(N)

    def f(b, w):
        return 0.5 * float(((b - target_b) ** 2).sum() + ((w - target_w) ** 2).sum())

    K, c, lr, steps = 16, 1e-2, 0.05, 60
    with tempfile.TemporaryDirectory() as td:
        st_path = os.path.join(td, "state0.npz")
        fd.write_state(st_path, b0, w0, LAYER, NL, IDENT)
        cur = fd.read_state(st_path)
        f0 = f(cur["b"], cur["w"])
        hist = []
        for s in range(steps):
            rng_s = np.random.default_rng(100 + s)
            ub = rng_s.choice([-1.0, 1.0], size=(K, NE))
            uw = rng_s.choice([-1.0, 1.0], size=(K, N))
            d = os.path.join(td, "step%02d" % s)
            names = fd.probe_files(cur, ub, uw, c, d)
            nll = {}
            for k in range(K):
                for tag in ("+", "-"):
                    pd = router_delta.read(os.path.join(d, names["%02d%s" % (k, tag)]))
                    _, b, w = pd["layers"][LAYER]
                    nll[names["%02d%s" % (k, tag)]] = f(b, w)
            info = fd.spsa_step(cur, ub, uw, c, [(nll[names["%02d+" % k]], nll[names["%02d-" % k]]) for k in range(K)],
                                lr, os.path.join(td, "next%02d" % s), base=f(cur["b"], cur["w"]))
            nxt = fd.read_state(os.path.join(td, "next%02d" % s, "state_next.npz"))
            hist.append(f(nxt["b"], nxt["w"]))
            cur = nxt
        assert nxt["step"] == steps and len(nxt["base_history"]) == steps
        d_next = router_delta.read(os.path.join(td, "next%02d" % (steps - 1), "delta_next.bin"))
        _, bn, wn = d_next["layers"][LAYER]
        assert np.allclose(bn, cur["b"], atol=1e-6) and np.allclose(wn, cur["w"], atol=1e-6)
        assert hist[-1] < 0.1 * f0, (f0, hist[-1])
    print("  ok   SPSA on a quadratic mock loss over %d steps (K=%d, lr=%.2f): %.3f -> %.4f" % (steps, K, lr, f0, hist[-1]))


# ----------------------------------------------------------------------------------------------- 6. CLI and stage_a agreement
def test_cli_plan_and_stage_a_realised():
    import gguf
    rng = np.random.default_rng(21)
    W = make_model(rng)
    chunks = make_chunks(rng)
    G = fd.gradient_matrix(chunks)
    with tempfile.TemporaryDirectory() as td:
        gpath = os.path.join(td, "tiny.gguf")
        w = gguf.GGUFWriter(gpath, "tiny")
        w.add_tensor("blk.%d.ffn_gate_inp.weight" % LAYER, W.astype(np.float32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        cpath = os.path.join(td, "chunks.npz")
        flat = {}
        for i, (dz, X) in chunks.items():
            flat["%d_dz" % i] = dz
            flat["%d_x" % i] = X
            flat["%d_hasx" % i] = np.ones(dz.shape[0], bool)
        np.savez(cpath, **flat)
        dWp = os.path.join(td, "dW.npy")
        np.save(dWp, G.astype(np.float32))
        out = os.path.join(td, "plan")
        with contextlib.redirect_stdout(io.StringIO()):
            fd.main(["plan", "--chunks", cpath, "--gguf", gpath, "--layer", str(LAYER), "--n-layers", str(NL),
                     "--identity", hex(IDENT), "--dW", dWp, "--expert", "3", "--random", "1", "--seed", "4",
                     "--alphas", "1e-2,-1e-2", "--out", out])
        plan = json.load(open(os.path.join(out, "plan.json")))
        assert [r["name"] for r in plan["rows"]].count("analytic") == 2 and len(plan["rows"]) == 4
        # the CLI's gradient matrix equals the one used in the test (float32 chunks, float64 product)
        pred = sum(r["predicted_loss_change"] for r in plan["rows"] if r["name"] == "analytic" and r["alpha"] > 0)
        d = router_delta.read(os.path.join(out, plan["rows"][0]["side_file"]))
        alpha, b, wv = d["layers"][LAYER]
        assert close(pred, fd.predicted_change(G, fd.realised_dW(W, alpha, b, wv)), 1e-6)
        # SPSA init state (analytic start) and probes through the CLI
        st = os.path.join(td, "state0.npz")
        with contextlib.redirect_stdout(io.StringIO()):
            fd.main(["plan", "--init-state", st, "--dW", dWp, "--expert", "3", "--n-expert", str(NE), "--layer", str(LAYER),
                     "--n-layers", str(NL), "--identity", hex(IDENT)])
        s0 = fd.read_state(st)
        assert s0["b"][3] == 1.0 and close(float(np.linalg.norm(s0["w"])), 1.0)
        pdir = os.path.join(td, "probes")
        with contextlib.redirect_stdout(io.StringIO()):
            fd.main(["plan", "--chunks", cpath, "--gguf", gpath, "--layer", str(LAYER), "--n-layers", str(NL),
                     "--identity", hex(IDENT), "--state", st, "--probes", "3", "--c", "0.01", "--seed", "2", "--out", pdir])
        pj = json.load(open(os.path.join(pdir, "probes.json")))
        assert len(pj["files"]) == 6 and os.path.exists(os.path.join(pdir, pj["files"]["00+"]))
    # stage_a's own realised router (torch): the same numbers, if torch is available
    try:
        sys.path.insert(0, os.path.join(HERE))
        import stage_a as sa
        ref = sa.realised_router(W, 0.01, np.arange(NE, dtype=np.float64) / NE, np.ones(N) / np.sqrt(N))
        mine = fd.realised_router(W, 0.01, np.arange(NE, dtype=np.float64) / NE, np.ones(N) / np.sqrt(N))
        assert np.array_equal(ref, mine)
        print("  ok   CLI plan and probes write readable files; realised router equals stage_a.realised_router (bit-equal)")
    except ImportError as e:
        print("  skip stage_a cross-check (no torch: %s); CLI plan and probes write readable files" % e)


TESTS = [test_directions_and_realised, test_plan_files_and_linear_prediction, test_table_linear_ratio_one_no_curvature,
         test_table_quadratic_shows_curvature, test_run_nll_sums_prefix_rows, test_spsa_linear_estimator_exact,
         test_spsa_reduces_quadratic, test_cli_plan_and_stage_a_realised]


def main():
    failed = 0
    for t in TESTS:
        try:
            t()
        except Exception as e:  # report and continue
            failed += 1
            print("  FAIL %s: %r" % (t.__name__, e))
    print("%d tests, %d failed" % (len(TESTS), failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
