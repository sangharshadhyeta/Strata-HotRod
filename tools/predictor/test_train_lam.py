"""Tests for train_lam.py on small synthetic router traces (RTR1, written here): the LAM2 layout as the engine reads it (header words,
per-layer flags, bf16 weights, f32 bias), the fold (re-scored from the file's own bytes), the GGUF metadata path, the LAM1 rule and the
refusals.  No GPU, no model, no torch.

usage: python test_train_lam.py
"""
import os
import struct
import tempfile
import unittest

import numpy as np

import train_lam
from gguf_writer import GGUFWriter


def encode(x):
    """float32 -> bf16 bits (truncation, as the engine's trace writer stores the router input)."""
    return (np.ascontiguousarray(x, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def decode(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


def write_trace(path, L, H, E, K, windows, ntok, seed=0):
    """Each layer's top-k is a fixed linear function of the previous layer's router input (plus nothing else), so the d = 1
    predictor can learn it.  Returns the decoded inputs and ids per window: X[w][l] [ntok, H], ids[w][l] [ntok, K]."""
    rng = np.random.default_rng(seed)
    R = [rng.standard_normal((E, H)).astype(np.float32) for _ in range(L)]
    X_all, ids_all = [], []
    with open(path, "wb") as f:
        f.write(b"RTR1")
        for w in range(windows):
            X = [decode(encode(rng.standard_normal((ntok, H)).astype(np.float32))) for _ in range(L)]
            ids = []
            for l in range(L):
                src = X[l - 1] if l > 0 else X[0]
                logits = src @ R[l].T
                ids.append(np.argsort(-logits, axis=1)[:, :K].astype(np.int16))
            for l in range(L):                              # a window: layer 0 first, then each layer
                f.write(struct.pack("<IHBB", w, l, ntok, K))
                rows = np.zeros(ntok, dtype=np.dtype([("x", "<u2", (H,)), ("ids", "<i2", (K,))]))
                rows["x"] = encode(X[l])
                rows["ids"] = ids[l]
                f.write(rows.tobytes())
            X_all.append(X)
            ids_all.append(ids)
    return X_all, ids_all


def read_lam2(path):
    """The file as the engine reads it (expert_source.cpp load_la_model_host): magic, 6 words, then per layer u8 present, bf16 W, f32 b."""
    with open(path, "rb") as f:
        data = f.read()
    magic = data[:4]
    words = struct.unpack_from("<6I", data, 4)
    off = 28
    layers = []
    for l in range(words[0]):
        present = data[off]
        off += 1
        if not present:
            layers.append(None)
            continue
        E, H = words[1], words[2]
        W = (np.frombuffer(data, "<u2", E * H, off).astype(np.uint32) << 16).view(np.float32).reshape(E, H)
        off += E * H * 2
        b = np.frombuffer(data, "<f4", E, off).copy()
        off += E * 4
        layers.append((W, b))
    assert off == len(data), (off, len(data))
    return magic, words, layers


class TrainLam(unittest.TestCase):
    L, H, E, K = 4, 64, 16, 4

    def test_lam2_layout_fold_and_holdout(self):
        with tempfile.TemporaryDirectory() as d:
            trace = os.path.join(d, "t.bin")
            out = os.path.join(d, "la.bin")
            X, ids = write_trace(trace, self.L, self.H, self.E, self.K, windows=300, ntok=4)
            fp = "0123456789abcdef"
            r = train_lam.main([trace, out, "--layers", str(self.L), "--hidden", str(self.H), "--experts", str(self.E),
                                "--top-k", str(self.K), "--model-fp", fp, "--holdout", "5", "--hold-rows", "1000"])
            magic, words, layers = read_lam2(out)
            self.assertEqual(magic, b"LAM2")
            self.assertEqual(words, (self.L, self.E, self.H, self.K, 0x89abcdef, 0x01234567))
            self.assertIsNone(layers[0])                           # layer 0: no predictor
            self.assertTrue(all(layers[l] is not None for l in range(1, self.L)))
            # re-score the held-out windows (w % 5 == 0) from the file's own bytes: the trainer's share must match
            shares = []
            for w in range(0, 300, 5):
                for l in range(1, self.L):
                    W, b = layers[l]
                    logits = X[w][l - 1] @ W.T + b
                    top = np.argsort(-logits, axis=1)[:, : self.K]
                    for row in range(4):
                        shares.append(len(set(top[row].tolist()) & set(ids[w][l][row].tolist())) / self.K)
            self.assertEqual(r["rows"], len(shares))
            self.assertAlmostEqual(r["share"], float(np.mean(shares)), delta=0.005)
            # the planted relation is learnable: far above the random share k / E
            self.assertGreater(r["share"], 0.6)
            self.assertLess(r["bytes"], 28 + self.L * (1 + self.E * self.H * 2 + self.E * 4))

    def test_gguf_metadata_gives_the_same_file(self):
        with tempfile.TemporaryDirectory() as d:
            trace = os.path.join(d, "t.bin")
            write_trace(trace, self.L, self.H, self.E, self.K, windows=10, ntok=2)
            g = GGUFWriter()
            g.add("general.architecture", "qwen4test")
            g.add("qwen4test.block_count", self.L, "u32")
            g.add("qwen4test.embedding_length", self.H, "u32")
            g.add("qwen4test.expert_count", self.E, "u32")
            g.add("qwen4test.expert_used_count", self.K, "u32")
            gguf = os.path.join(d, "m.gguf")
            g.write(gguf)
            a, b = os.path.join(d, "a.bin"), os.path.join(d, "b.bin")
            fp = ["--model-fp", "fedcba9876543210"]
            train_lam.main([trace, a, "--gguf", gguf, *fp, "--holdout", "5"])
            train_lam.main([trace, b, "--layers", str(self.L), "--hidden", str(self.H), "--experts", str(self.E),
                            "--top-k", str(self.K), *fp, "--holdout", "5"])
            with open(a, "rb") as fa, open(b, "rb") as fb:
                self.assertEqual(fa.read(), fb.read())

    def test_lam1_only_for_512_by_10(self):
        with tempfile.TemporaryDirectory() as d:
            trace = os.path.join(d, "t.bin")
            write_trace(trace, 3, 32, 16, 4, windows=6, ntok=1)
            with self.assertRaises(SystemExit):                    # 16 x 4 without an identity: refused
                train_lam.main([trace, os.path.join(d, "x.bin"), "--layers", "3", "--hidden", "32", "--experts", "16", "--top-k", "4"])
            write_trace(trace, 3, 32, 512, 10, windows=6, ntok=1)
            out = os.path.join(d, "l1.bin")
            train_lam.main([trace, out, "--layers", "3", "--hidden", "32", "--experts", "512", "--top-k", "10"])
            with open(out, "rb") as f:
                head = f.read(16)
            self.assertEqual(struct.unpack("<4sIII", head), (b"LAM1", 3, 512, 32))

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as d:
            trace = os.path.join(d, "t.bin")
            write_trace(trace, self.L, self.H, self.E, self.K, windows=6, ntok=1)
            out = os.path.join(d, "o.bin")
            base = ["--layers", str(self.L), "--hidden", str(self.H), "--experts", str(self.E)]
            with self.assertRaises(SystemExit):                    # the trace's k is 4, not 5
                train_lam.main([trace, out, *base, "--top-k", "5", "--model-fp", "0123456789abcdef"])
            with self.assertRaises(SystemExit):                    # an all-zero identity
                train_lam.main([trace, out, *base, "--top-k", "4", "--model-fp", "0" * 16])
            with self.assertRaises(SystemExit):                    # the sizes are missing
                train_lam.main([trace, out, "--model-fp", "0123456789abcdef"])


if __name__ == "__main__":
    unittest.main()
