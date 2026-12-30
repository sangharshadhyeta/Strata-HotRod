"""Unit tests for aar_router.py: init equivalence, parameter counts, gradients, alpha range, DFT features, and the ATTNW reader
round trip on a synthetic RTR2 file that follows the format written by the engine's commit f0a7cbee7 (trace_reader.py docstring).

Run:  /usr/bin/python3 tools/predictor/test_aar_router.py -v      (torch; 2 threads)
"""
import os
import struct
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(2)

import aar_router as ar  # noqa: E402
from aar_router import AarRouter, GATE_BIAS_DEFAULT, GATE_BIAS_EXACT, count_params, left_pad, phi, phi_dim  # noqa: E402

# the 40-layer model in the task: E = 256 experts, d = 2048, M = 20; attention at layers 3, 7, ..., 39 (10 layers)
E40, D40, M40 = 256, 2048, 20
ATTN_LAYERS_40 = list(range(3, 40, 4))


def small(seed=0, E=16, d=32):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(E, d, generator=g) * 0.1
    return W, g


class TestInit(unittest.TestCase):
    def test_exact_init_is_bit_identical_to_original_router(self):
        W, g = small()
        h = torch.randn(9, 32, generator=g)
        w = torch.softmax(torch.randn(9, 20, generator=g), dim=-1)
        mod = AarRouter(W, M=20, use_dft=True, gate_bias=GATE_BIAS_EXACT)
        with torch.no_grad():
            mod.A.copy_(torch.randn_like(mod.A))      # A need not be zero: 0 * finite is 0
        logits, alpha = mod(h, w)
        ref = F.linear(h, W)
        self.assertEqual(float((logits - ref).abs().max()), 0.0)
        self.assertTrue(torch.equal(logits, ref))
        self.assertTrue(torch.equal(alpha, torch.zeros_like(alpha)))

    def test_a_zero_alone_is_not_equality(self):
        # with A = 0 and the gate at 0.5 the logits are 0.5 * W_r h: not the original router
        W, g = small(1)
        h = torch.randn(4, 32, generator=g)
        w = torch.softmax(torch.randn(4, 20, generator=g), dim=-1)
        mod = AarRouter(W, M=20, use_dft=False, gate_bias=0.0)
        logits, alpha = mod(h, w)
        self.assertTrue(torch.allclose(alpha, torch.full_like(alpha, 0.5)))
        self.assertGreater(float((logits - F.linear(h, W)).detach().abs().max()), 0.0)

    def test_default_init_is_near_identity(self):
        W, g = small(2)
        h = torch.randn(9, 32, generator=g)
        w = torch.softmax(torch.randn(9, 20, generator=g), dim=-1)
        mod = AarRouter(W, M=20, use_dft=True, gate_bias=GATE_BIAS_DEFAULT)
        logits, alpha = mod(h, w)
        ref = F.linear(h, W)
        diff = float((logits - ref).detach().abs().max())
        scale = float(ref.abs().max())
        self.assertLessEqual(diff, 1e-5 * scale)
        print("\n[default init] max|g - W_r h| = %.3e (max|W_r h| = %.3e, alpha max = %.3e)" % (diff, scale, float(alpha.max())))

    def test_copy_not_alias(self):
        W, _ = small(3)
        mod = AarRouter(W, M=20, use_dft=False)
        with torch.no_grad():
            mod.W_r.add_(1.0)
        self.assertFalse(torch.equal(mod.W_r.detach(), W))

    def test_fp32_sigmoid_underflows_at_exact_bias(self):
        self.assertEqual(float(torch.sigmoid(torch.tensor(GATE_BIAS_EXACT))), 0.0)
        self.assertGreater(float(torch.sigmoid(torch.tensor(GATE_BIAS_DEFAULT))), 0.0)


class TestParams(unittest.TestCase):
    def test_formula_matches_module_at_40_layer_dims(self):
        W = torch.zeros(E40, D40)
        for use_dft in (True, False):
            mod = AarRouter(W, M=M40, use_dft=use_dft)
            new = sum(p.numel() for n, p in mod.named_parameters() if n != "W_r")
            c = count_params(E40, D40, M40, use_dft)
            self.assertEqual(new, c["new_per_layer"])
            self.assertEqual(sum(p.numel() for p in mod.parameters()), c["new_per_layer"] + c["router_copy_per_layer"])

    def test_numbers_at_40_layer_dims(self):
        # DFT: M' = 20 + 10 + 1 = 31.  A: 31 x 256 = 7936; G: 256 x (2048 + 31) + 256 bias = 532480
        c = count_params(E40, D40, M40, True, n_layers=len(ATTN_LAYERS_40))
        self.assertEqual(c["M_prime"], 31)
        self.assertEqual(c["new_per_layer"], 7936 + 532224 + 256)
        self.assertEqual(c["new_per_layer"], 540416)
        self.assertEqual(c["total_new"], 10 * 540416)            # 10 attention layers
        self.assertEqual(c["router_copy_per_layer"], 524288)
        self.assertEqual(c["total_with_router_copy"], 10 * (540416 + 524288))
        # no DFT: M' = 20: A 5120, G 256 x 2068 + 256 = 529664
        c0 = count_params(E40, D40, M40, False, n_layers=len(ATTN_LAYERS_40))
        self.assertEqual(c0["M_prime"], 20)
        self.assertEqual(c0["new_per_layer"], 5120 + 529408 + 256)
        self.assertEqual(c0["new_per_layer"], 534784)
        self.assertEqual(c0["total_new"], 10 * 534784)
        # the paper's three layers (23, 27, 31) for comparison
        self.assertEqual(count_params(E40, D40, M40, True, n_layers=3)["total_new"], 3 * 540416)

    def test_phi_dims(self):
        self.assertEqual(phi_dim(20, True), 31)
        self.assertEqual(phi_dim(20, False), 20)
        self.assertEqual(phi_dim(40, True), 61)


class TestGradients(unittest.TestCase):
    def _loss(self, mod, h, w, target):
        g, _ = mod(h, w)
        return ((g - target) ** 2).mean()

    def test_gradient_reaches_A_and_G_at_default_init(self):
        W, gen = small(4)
        mod = AarRouter(W, M=20, use_dft=True, gate_bias=GATE_BIAS_DEFAULT)
        h = torch.randn(6, 32, generator=gen)
        w = torch.softmax(torch.randn(6, 20, generator=gen), dim=-1)
        target = torch.randn(6, 16, generator=gen)
        self._loss(mod, h, w, target).backward()
        for name, t in (("A", mod.A.grad), ("G.weight", mod.G.weight.grad), ("G.bias", mod.G.bias.grad), ("W_r", mod.W_r.grad)):
            self.assertIsNotNone(t, name)
            self.assertGreater(float(t.abs().sum()), 0.0, name)
            self.assertTrue(torch.isfinite(t).all(), name)
        print("\n[grad default] |A|_1 = %.3e  |G.w|_1 = %.3e  |G.b|_1 = %.3e" % (
            float(mod.A.grad.abs().sum()), float(mod.G.weight.grad.abs().sum()), float(mod.G.bias.grad.abs().sum())))

    def test_exact_init_gives_zero_gate_gradient(self):
        # the documented trade-off: alpha == 0 in fp32, so A and G get exactly zero gradient
        W, gen = small(5)
        mod = AarRouter(W, M=20, use_dft=True, gate_bias=GATE_BIAS_EXACT)
        h = torch.randn(6, 32, generator=gen)
        w = torch.softmax(torch.randn(6, 20, generator=gen), dim=-1)
        target = torch.randn(6, 16, generator=gen)
        self._loss(mod, h, w, target).backward()
        self.assertEqual(float(mod.A.grad.abs().sum()), 0.0)
        self.assertEqual(float(mod.G.weight.grad.abs().sum()), 0.0)
        self.assertEqual(float(mod.G.bias.grad.abs().sum()), 0.0)
        self.assertGreater(float(mod.W_r.grad.abs().sum()), 0.0)

    def test_zero_window_has_finite_gradients(self):
        # the first token of a sequence: the window is all zeros, and the DFT's |.| has zeros at 0
        W, gen = small(6)
        mod = AarRouter(W, M=20, use_dft=True, gate_bias=GATE_BIAS_DEFAULT)
        h = torch.randn(3, 32, generator=gen)
        w = torch.zeros(3, 20)
        self._loss(mod, h, w, torch.randn(3, 16, generator=gen)).backward()
        for t in (mod.A.grad, mod.G.weight.grad, mod.W_r.grad):
            self.assertTrue(torch.isfinite(t).all())


class TestAlpha(unittest.TestCase):
    def test_alpha_strictly_inside_unit_interval_at_default_init(self):
        W, gen = small(7)
        mod = AarRouter(W, M=20, use_dft=True, gate_bias=GATE_BIAS_DEFAULT)
        h = torch.randn(64, 32, generator=gen)
        w = torch.softmax(torch.randn(64, 20, generator=gen), dim=-1)
        _, alpha = mod(h, w)
        self.assertTrue(bool((alpha > 0).all()))
        self.assertTrue(bool((alpha < 1).all()))

    def test_alpha_inside_unit_interval_after_perturbation(self):
        W, gen = small(8)
        mod = AarRouter(W, M=20, use_dft=True, gate_bias=GATE_BIAS_DEFAULT)
        with torch.no_grad():
            mod.G.weight.normal_(0.0, 1e-3, generator=gen)
            mod.G.bias.fill_(2.0)
        h = torch.randn(64, 32, generator=gen)
        w = torch.softmax(torch.randn(64, 20, generator=gen), dim=-1)
        _, alpha = mod(h, w)
        self.assertTrue(bool((alpha > 0).all()))
        self.assertTrue(bool((alpha < 1).all()))


class TestPhi(unittest.TestCase):
    def test_dft_features_match_numpy(self):
        rng = np.random.default_rng(0)
        w = rng.random((5, 20)).astype(np.float32)
        w /= w.sum(-1, keepdims=True)
        got = phi(torch.from_numpy(w), True).numpy()
        ref = np.concatenate([w, np.log1p(np.abs(np.fft.rfft(w, axis=-1)))], axis=-1)
        self.assertEqual(got.shape, (5, 31))
        self.assertTrue(np.allclose(got, ref, atol=1e-5))

    def test_left_pad(self):
        out = left_pad(torch.tensor([0.5, 0.5]), 5)
        self.assertTrue(torch.equal(out, torch.tensor([0.0, 0.0, 0.0, 0.5, 0.5])))
        with self.assertRaises(ValueError):
            left_pad(torch.ones(6), 5)


# ---- the ATTNW reader against a synthetic RTR2 file in the commit's format ------------------------------------------------
H = 2560


def write_synthetic_trace(path, request, layers, n_tok, M, k=8, with_attnw=True, attnw_layer_offset=0):
    """RTR2: 'RTR2', request record, then per layer a prefill record (+ an ATTNW record right after it when with_attnw).
    Record layouts as trace_reader.py's docstring: prefill 12-byte header u32 req | u16 0xFFFD | u16 layer | u16 n | u8 k | u8 0, rows
    i32 pos | i32 tok | u16[H] | i16[k]; attnw 12-byte header u32 req | u16 0xFFF9 | u16 layer | u16 n | u16 M, rows i32 pos | i32 tok |
    f32[M].  The windows follow the engine's convention: the window of pos is pos-M+1..pos (oldest first), zero before position 0."""
    rng = np.random.default_rng(1234 + request)
    pos = np.arange(100, 100 + n_tok, dtype=np.int32)
    tok = rng.integers(0, 1000, n_tok).astype(np.int32)
    windows = {}
    with open(path, "wb") as f:
        f.write(b"RTR2")
        f.write(struct.pack("<IHHI", request, 0xFFFE, 0, n_tok))
        for layer in layers:
            rows = np.zeros(n_tok, dtype=[("pos", "<i4"), ("tok", "<i4"), ("x", "<u2", (H,)), ("ids", "<i2", (k,))])
            rows["pos"], rows["tok"] = pos, tok
            rows["x"] = rng.integers(0, 65535, (n_tok, H)).astype("<u2")
            rows["ids"] = rng.integers(0, 256, (n_tok, k)).astype("<i2")
            f.write(struct.pack("<IHHHBB", request, 0xFFFD, layer, n_tok, k, 0))
            f.write(rows.tobytes())
            if with_attnw and layer >= attnw_layer_offset:
                w = np.zeros((n_tok, M), dtype=np.float32)
                for j in range(n_tok):
                    for m in range(M):
                        if int(pos[j]) - M + 1 + m >= 0:          # window entry m is position pos - M + 1 + m
                            w[j, m] = rng.random()
                    w[j] /= w[j].sum()
                windows[layer] = w
                ar_rows = np.zeros(n_tok, dtype=[("pos", "<i4"), ("tok", "<i4"), ("w", "<f4", (M,))])
                ar_rows["pos"], ar_rows["tok"], ar_rows["w"] = pos, tok, w
                f.write(struct.pack("<IHHHH", request, 0xFFF9, layer, n_tok, M))
                f.write(ar_rows.tobytes())
    return windows, pos, tok


class TestAttnwReader(unittest.TestCase):
    def test_round_trip(self):
        import trace_reader  # noqa: F401  (import check: the reader is on the path)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "synthetic_rtr2.bin")
            windows, pos, tok = write_synthetic_trace(path, request=7, layers=[3, 7], n_tok=5, M=20)
            got = list(ar.read_attnw_records(path))
            self.assertEqual([r["layer"] for r in got], [3, 7])
            for r in got:
                self.assertEqual(r["request"], 7)
                self.assertTrue(np.array_equal(r["pos"], pos))
                self.assertTrue(np.array_equal(r["tok"], tok))
                self.assertEqual(r["w"].shape, (5, 20))
                self.assertEqual(r["w"].dtype, np.float32)
                self.assertTrue(np.array_equal(r["w"], windows[r["layer"]]))

    def test_no_attnw_records_yields_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "no_attnw.bin")
            write_synthetic_trace(path, request=1, layers=[3], n_tok=4, M=20, with_attnw=False)
            self.assertEqual(list(ar.read_attnw_records(path)), [])

    def test_window_is_fed_to_router(self):
        # the reader's windows go straight into the module: shapes [n, M] and [n, d]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "feed.bin")
            write_synthetic_trace(path, request=2, layers=[3], n_tok=6, M=20)
            rec = next(iter(ar.read_attnw_records(path)))
            W = torch.randn(16, H) * 0.01
            mod = AarRouter(W, M=20, use_dft=True)
            h = torch.randn(rec["w"].shape[0], H)
            logits, alpha = mod(h, torch.from_numpy(rec["w"]))
            self.assertEqual(tuple(logits.shape), (6, 16))
            self.assertTrue(torch.isfinite(logits).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
