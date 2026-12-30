"""Host reference (CUDA-free) of STRATA_ROUTER_TRACE_ATTNW's recomputation: the head-mean attention probability of a query over its last M
positions, normalised over the cells the real attention attends to.  The engine's kernel is attn_window_record (src/prefill/kernels.cu); this
file does the same arithmetic in numpy, in fp32, so the kernel's output can be checked against it on the same Q, K and selection.

Conventions (the same as the kernel):
  * the window of a query at position p is p - M + 1 .. p (it includes p); window entry m is position p - M + 1 + m;
  * entries before position 0 are 0;
  * the softmax runs over the query's selected cells only (the cells the attention reads), scaled by 1 / sqrt(head_dim);
  * a window position that is not selected has probability 0;
  * the result is the mean over ALL query heads (n_head), not over the KV heads.
KV dequantisation, as the attention kernels read the pools: fp16 cells as they are; int8 codes times an fp16 scale per 64 values; q4_0 blocks
(an fp16 scale and 32 4-bit codes per 32 values, element j in the low nibble of byte j % 16 for j < 16 and in the high nibble for j >= 16,
value (code - 8) * scale).
"""
import numpy as np

KV_Q8_GROUP = 64
Q4_BLOCK = 32
Q4_BYTES = 18


def dequant_int8(codes, scales16):
    """codes int8 [..., D]; scales16 fp16 [..., D // 64] -> float32 [..., D] (value = code * scale of its 64-group)."""
    codes = np.asarray(codes, np.int8)
    scales = np.repeat(np.asarray(scales16, np.float16).astype(np.float32), KV_Q8_GROUP, axis=-1)
    return codes.astype(np.float32) * scales


def dequant_q4_0(blocks):
    """blocks uint8 [..., D // 32, 18] (fp16 scale in bytes 0-1, 16 code bytes after it) -> float32 [..., D]."""
    b = np.asarray(blocks, np.uint8)
    d = b[..., 0:2].copy().view("<f2")[..., 0].astype(np.float32)          # [..., nblk]
    qs = b[..., 2:18]                                                      # [..., nblk, 16]
    lo = (qs & 0x0F).astype(np.int32) - 8                                  # elements 0..15 of the block
    hi = (qs >> 4).astype(np.int32) - 8                                    # elements 16..31
    vals = np.concatenate([lo, hi], axis=-1).astype(np.float32) * d[..., None]   # [..., nblk, 32]
    return vals.reshape(vals.shape[:-2] + (vals.shape[-2] * Q4_BLOCK,))


def window_probs(q, K, sel, pos, M):
    """q float32 [n_head, D] (the query row, rotated and normed as the attention reads it); K float32 [n_cells, n_kv, D] indexed by cell
    (= position); sel: ascending selected positions of this query (the real selection, cap-free); pos: the query's position; M: the window.
    Returns float32 [M]: the head-mean probability of each window position."""
    q = np.asarray(q, np.float32)
    K = np.asarray(K, np.float32)
    sel = np.asarray(sel, np.int64)
    n_head, D = q.shape
    n_kv = K.shape[1]
    G = n_head // n_kv
    acc = np.zeros(M, np.float64)
    if sel.size == 0:
        return acc.astype(np.float32)
    scale = 1.0 / np.sqrt(D)
    Ks = K[sel]                                                            # [width, n_kv, D]
    for h in range(n_head):
        s = (Ks[:, h // G, :].astype(np.float64) @ q[h].astype(np.float64)) * scale   # scores over the selected cells
        p = np.exp(s - s.max())
        p /= p.sum()                                                       # normalised over the selected set
        for m in range(M):
            wp = pos - M + 1 + m
            if wp < 0:
                continue
            hit = np.nonzero(sel == wp)[0]
            if hit.size:
                acc[m] += p[hit[0]]
    return (acc / n_head).astype(np.float32)
