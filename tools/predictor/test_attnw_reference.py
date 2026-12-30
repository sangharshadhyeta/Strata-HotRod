"""Tests of attnw_reference.py against a naive softmax (explicit loops, no numpy softmax) on random Q and K.  No GPU.

usage: python3 test_attnw_reference.py
"""
import math

import numpy as np

from attnw_reference import dequant_int8, dequant_q4_0, window_probs

RNG = np.random.default_rng(1234)


def naive_window(q, K, sel, pos, M):
    """The definition, written out: per head, exp of the scaled scores over the selected cells, divided by their sum (max subtracted);
    the window entries are added per head; the mean over the heads at the end."""
    n_head, D = len(q), len(q[0])
    n_kv = len(K[0])
    G = n_head // n_kv
    out = [0.0] * M
    for h in range(n_head):
        kv = h // G
        scores = []
        for c in sel:
            dot = 0.0
            for d in range(D):
                dot += q[h][d] * K[c][kv][d]
            scores.append(dot / math.sqrt(D))
        mx = max(scores)
        ex = [math.exp(x - mx) for x in scores]
        tot = sum(ex)
        for m in range(M):
            wp = pos - M + 1 + m
            if wp >= 0 and wp in sel:
                out[m] += ex[sel.index(wp)] / tot
    return [x / n_head for x in out]


def random_qk(n_head, n_kv, D, n_cells):
    q = RNG.standard_normal((n_head, D)).astype(np.float32)
    K = RNG.standard_normal((n_cells, n_kv, D)).astype(np.float32)
    return q, K


def test_dense_selection_matches_naive_softmax():
    n_head, n_kv, D, T, M = 4, 2, 16, 10, 4
    q_all = RNG.standard_normal((T, n_head, D)).astype(np.float32)
    K = RNG.standard_normal((T, n_kv, D)).astype(np.float32)
    for pos in range(T):
        sel = list(range(pos + 1))                                         # the full causal set
        got = window_probs(q_all[pos], K, sel, pos, M)
        want = naive_window(q_all[pos].tolist(), K.tolist(), sel, pos, M)
        assert np.allclose(got, want, atol=1e-6), (pos, got, want)
    return "dense: %d query rows, max |diff| checked at 1e-6" % T


def test_sparse_selection_zero_where_unselected_and_normalised_over_selected():
    n_head, n_kv, D, n_cells = 4, 2, 16, 12
    q, K = random_qk(n_head, n_kv, D, n_cells)
    pos = 7
    sel = [0, 3, 7]                                                        # the selection skips 4, 5, 6
    got = window_probs(q, K, sel, pos, 2)                                  # window: positions 6, 7
    assert got[0] == 0.0                                                   # 6 is not selected
    want = naive_window(q.tolist(), K.tolist(), sel, pos, 2)
    assert np.allclose(got, want, atol=1e-6), (got, want)
    full = window_probs(q, K, sel, pos, 8)                                 # window 0..7 covers the whole selection
    assert abs(full.sum() - 1.0) < 1e-6, full.sum()                        # so the probabilities sum to 1 over the selected cells
    assert np.allclose(full, naive_window(q.tolist(), K.tolist(), sel, pos, 8), atol=1e-6)
    return "sparse: unselected window entries are 0; the selected set sums to 1 (got %.6f)" % full.sum()


def test_left_padding_and_self_included():
    n_head, n_kv, D = 2, 1, 8
    q, K = random_qk(n_head, n_kv, D, 3)
    got = window_probs(q, K, [0, 1], 1, 4)                                 # window positions -2, -1, 0, 1
    assert got[0] == 0.0 and got[1] == 0.0
    assert abs(got[2] + got[3] - 1.0) < 1e-6                               # position 0 and self (1) carry all of it
    one = window_probs(q, K, [2], 2, 1)                                    # M = 1: only the position itself, with a single cell
    assert np.allclose(one, [1.0]), one
    return "padding: entries before position 0 are 0; M = 1 with one selected cell gives 1"


def test_int8_and_q4_dequant_then_window():
    # int8: codes times the fp16 scale of their 64-group
    codes = RNG.integers(-127, 128, size=(3, 2, 128)).astype(np.int8)
    scales = RNG.uniform(0.01, 0.5, size=(3, 2, 2)).astype(np.float16)
    dq = dequant_int8(codes, scales)
    for cell in range(3):
        for kv in range(2):
            for d in range(128):
                want = float(codes[cell, kv, d]) * float(scales[cell, kv, d // 64])
                assert abs(dq[cell, kv, d] - np.float32(want)) < 1e-6
    # q4_0: 4 blocks of 32 for D = 128; block bytes: fp16 scale, then 16 code bytes; element j is low nibble of byte j (j < 16) or high of j - 16
    blocks = RNG.integers(0, 256, size=(2, 4, 18)).astype(np.uint8)
    blocks[..., 0:2] = np.array([0x00, 0x3C], np.uint8)                    # fp16 1.0 in every block
    dq4 = dequant_q4_0(blocks)
    assert dq4.shape == (2, 128)
    for r in range(2):
        for b in range(4):
            for j in range(32):
                byte = blocks[r, b, 2 + (j % 16)]
                nib = (byte & 0x0F) if j < 16 else (byte >> 4)
                assert dq4[r, b * 32 + j] == float(nib) - 8.0
    # and the window over dequantised K agrees with the naive softmax
    q = RNG.standard_normal((2, 128)).astype(np.float32)
    Kq = dequant_int8(codes, scales)                                       # [3 cells, 2 kv, 128]
    got = window_probs(q, Kq, [0, 1, 2], 2, 3)
    want = naive_window(q.tolist(), Kq.tolist(), [0, 1, 2], 2, 3)
    assert np.allclose(got, want, atol=1e-5), (got, want)
    return "dequant: int8 (scale per 64) and q4_0 (nibble order) match their definitions; window over int8 K matches naive"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print("ok", name, "-", fn())
