#!/usr/bin/env python3
"""Stage A of docs/qdh-proposals/router_backward_notes.md: the exact gradient of the next-token cross-entropy with respect to
the LAST layer's router logits, computed offline from the engine's recorded forward (torch CPU, no engine, no GPU).

Inputs
  --trace   an RTR2 router trace written with STRATA_ROUTER_TRACE=<file> STRATA_ROUTER_TRACE_PREFILL=1 STRATA_ROUTER_TRACE_GRAD=1
            (and STRATA_ROUTER_TRACE_PREFILL_EVERY=1 so that every row carries its router input x; see `grad`).
            Records read with tools/predictor/trace_reader.py: the 'grad' key of the last layer's prefill rows (GRADL, marker 0xFFFB)
            and the kind 'gradf' records (GRADF, marker 0xFFFA, the residual R after the last layer, per chunk).
  --gguf    the model GGUF (weights only: output_hc_norm / output_hc_down / output_hc_up / output.weight; blk.L.ffn_gate_inp.weight for `plan`).

Chain (one chunk of n rows; every row is independent because only the last layer's MoE half is differentiated):
  1. routing  (engine: src/prefill/kernels.cu:2264-2300 route_kernel): p = softmax over all NE logits; picks = recorded ids;
              w_k = p[ids_k] / max(sum_k p[ids_k], 6.103515625e-5).  Checked against the recorded w (check a).
  2. combine  (src/prefill/kernels.cu:2463-2478 moe_combine_kernel): bo[t,d] = sum_k w[t,k] y[t,k,d] + sh[t,d] * sigmoid(sg[t]).
              y, sh, sg are the recorded values (y already includes the row scale).
  3. HC write (src/prefill/kernels.cu:467-473 gr_write_kernel): R_out[t,c,d] = R_before[t,c,d] + bo[t,d] * 2 sigmoid(inj[t,c] / HC).
              R_out is the recorded GRADF residual (the gradient needs only the scale, not R_before).  The adjoint of
              the write is dbo = sum_c dR_out[c] * scale_c (inj does not depend on this layer's router, so no term through inj).
  4. final read + head (src/core/layer.cpp:1499-1523 lm_head_mix and lm_head; src/prefill/kernels.cu:141-180 gr_norm_rs /
              gr_mix_r; src/prefill/kernels.cu:436-443 gr_silu_kernel; include/strata/kernels/gr.hpp:83-95 gr_read contract):
                xn[c,d]  = R[c,d] * rs[c] * wn[c*N+d],  rs[c] = rsqrt(mean_d R[c,d]^2 + 1e-6)      (RMS_EPS: layer.cpp:53)
                xq       = bf16(xn)                                 (rounding, identity in backward)
                lo_raw   = xq @ W_down^T                            (W_down: (LR, HC*N), manifest layout)
                lo       = silu(lo_raw / HC)                        (kernels.cu:438: the division is inside the silu)
                lq       = bf16(lo)                                 (rounding, identity in backward)
                g        = lq @ W_up^T                              (W_up: (HC*N, LR))
                mixed[d] = (1/HC) sum_c xn[c,d] * sigmoid(g[c,d])   (xn UNROUNDED, as gr.hpp says the gated mean needs)
                mq       = Q8_K(mixed)                              (layer.cpp:1537 quantize_q8_K, identity in backward)
                logits   = output.weight @ mq                       (layer.cpp:1521-1523, gemv_quantized; output.weight is Q6_K)
              There is no separate final RMS norm in the HC family: the per-stream norm inside the read is the final norm
              (global_tensors, include/strata/core/family_layout.hpp:221-228, lists output_norm only without HC).
  5. CE       for row t < n-1, target = token of row t+1 (rows without a next token in the chunk contribute nothing).  The vocabulary
              is processed in blocks: logsumexp in one pass, gradient W^T (softmax - onehot) in a second pass.
  Backward of 4 is written out by hand (head_backward); the Q8_K, bf16 roundings are identity.  Routing Jacobian (step 1) for
  the renormalised weights: dp_k = dw_k / S - [S > clamp] (sum_j dw_j p_j) / S^2 on the picks, zero elsewhere, then the softmax
  backward dz = p * (dp - sum p dp).  For unclamped S the non-pick terms cancel exactly: dz is zero off the picks.

Outputs (grad)
  dW.npy        float32 [NE, n_embd]: dL/dW_router = sum over chunks of dZ^T X (X = the router input, bf16 read as f32)
  losses.json   per chunk: request, rows, targets, loss, w_max_abs_diff, rows lacking x
  chunks.npz    per chunk: dz (dL/dlogits, [n, NE]), x, has_x, pos, tok, loss (what `plan` reads)

Roundings: `--rounding engine` (default) applies bf16 (xq, lq) and the Q8_K head input in the forward; the backward treats them as
identity.  `--rounding none` is the smooth function used by check (b).  Head HC weights (Q8_0 in the GGUF, bf16 in the engine pack)
are rounded to bf16 round-to-nearest-even by default (`--hc-bf16 1`), as the engine stores them (gr.hpp: "WEIGHTS ARE BF16";
tools/iq_pack.py:262 is the RNE rule of the pack converter; the pack used by the engine is not verified here).

Engine run that produces the trace (the engine refuses the GRAD records per chunk when the picks or the combine are changed, with
the reasons of src/prefill/prefill.cpp:521-526: stand-ins, the looped core, STRATA_DBG_ROUTE_OVERRIDE, multi-GPU peers, latent experts):
  STRATA_ROUTER_TRACE=/path/trace.bin STRATA_ROUTER_TRACE_PREFILL=1 STRATA_ROUTER_TRACE_GRAD=1 STRATA_ROUTER_TRACE_PREFILL_EVERY=1
  (stand-ins, loop LoRA and STRATA_DBG_ROUTE_OVERRIDE unset; STRATA_DUMP_FIRST_LOGITS=/path/first only for check c)
  STRATA_ROUTER_TRACE_PREFILL_EVERY=1 is needed for dW: the prefill record samples positions (default every 4th) and dW needs every row's x.

Commands (run with /usr/bin/python3 under systemd-run -p MemoryMax=2G; the module imports torch)
  stage_a.py grad  --trace T --gguf G --out DIR [--rounding engine|none] [--hc-bf16 1] [--dtype f32|f64] [--allow-missing-x]
                   [--chunks i,j] [--max-chunks N] [--threads 3]
  stage_a.py check --trace T --gguf G [--chunk 0] [--dump FILE] [--row -1] [--fd-rows 2] [--dtype f64]
  stage_a.py cost  --trace T --gguf G [--dtype f32] [--chunks i,j]
  stage_a.py loss  --trace T --gguf G --out FILE [--chunks i,j] [--rounding engine|none]   (CE per chunk from GRADF, no gradient)
  stage_a.py plan  --chunks DIR/chunks.npz --gguf G --layer L --identity 0x... --n-layers NL --expert E [--dir FILE.npy | --seed S]
                   [--alphas ...] --out DIR

Memory (the 2 GB cap): one chunk in memory at a time.  The head is never held whole: output.weight (Q6_K) is dequantised per row
block of 8192 vocabulary rows, twice per chunk (logsumexp pass, gradient pass).  Only the check rows run in float64.  chunks.npz is
written one array at a time, losses.json after every chunk.  Chunk indices (--chunks) count the chunks of the trace in file order.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import resource
import sys
import time
import zipfile

import numpy as np
import torch

_TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_TOOLS, "predictor"))
sys.path.insert(0, os.path.join(_TOOLS, "qdh"))
import router_delta  # noqa: E402  (tools/qdh/router_delta.py: side file writer, the engine's format)
import trace_reader  # noqa: E402  (tools/predictor/trace_reader.py: RTR2 reader, GRAD records)

RMS_EPS = 1e-6                  # src/core/layer.cpp:53
ROUTE_CLAMP = 6.103515625e-5    # src/prefill/kernels.cu:2296 (fmaxf of the picked sum)
Q8K_BLOCK = 256                 # QK_K, src/kernels/cuda/quantize_act.cu


# ----------------------------------------------------------------------------------------------- rounding helpers
def bf16(x: torch.Tensor) -> torch.Tensor:
    """round to bf16, nearest-even (torch's cast), back to the working dtype"""
    return x.to(torch.bfloat16).to(x.dtype)


def q8k(x: torch.Tensor) -> torch.Tensor:
    """quantize_q8_K then dequantise (src/kernels/cuda/quantize_act.cu:196-244): per 256-block, iscale = -127 / (signed value at the
    largest |x|, first on ties), q = min(127, rint(iscale * x)), d = 1 / iscale, value = q * d.  A zero block stays zero."""
    n = x.shape[-1]
    if n % Q8K_BLOCK:
        raise ValueError("Q8_K needs a multiple of 256 (n_embd %d)" % n)
    xb = x.reshape(*x.shape[:-1], n // Q8K_BLOCK, Q8K_BLOCK)
    ax = xb.abs()
    idx = ax.argmax(-1, keepdim=True)
    amax = ax.gather(-1, idx)
    mx = xb.gather(-1, idx)
    safe = torch.where(amax > 0, mx, torch.ones_like(mx))
    iscale = -127.0 / safe
    q = torch.clamp(torch.round(iscale * xb), max=127.0)
    out = q * (1.0 / iscale)
    out = torch.where(amax > 0, out, torch.zeros_like(out))
    return out.reshape(x.shape)


def f32_to_bf16_rne(x: np.ndarray) -> np.ndarray:
    """numpy round-to-nearest-even to bf16, returned as float32 (the value the engine's bf16 holds)"""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    r = ((u >> 16) & 1) + 0x7FFF
    return ((u + r) & 0xFFFF0000).astype(np.uint32).view(np.float32)


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16).astype(np.uint32) << 16).view(np.float32)


# ----------------------------------------------------------------------------------------------- weights
class DenseHead:
    """The head weights in memory (tests).  wn (HC*N,), wd (LR, HC*N), wu (HC*N, LR), wo (V, N): float32 numpy."""

    def __init__(self, wn, wd, wu, wo, hc: int):
        self.wn_np, self.wd_np, self.wu_np, self.wo_np = wn, wd, wu, wo
        self.hc = hc
        self.n_embd = wo.shape[1]
        self.n_vocab = wo.shape[0]
        self.lr = wd.shape[0]

    def tensors(self, dtype):
        return (torch.as_tensor(self.wn_np, dtype=dtype), torch.as_tensor(self.wd_np, dtype=dtype),
                torch.as_tensor(self.wu_np, dtype=dtype))

    def vocab_blocks(self, dtype, vb: int = 4096):
        for v0 in range(0, self.n_vocab, vb):
            yield v0, torch.as_tensor(self.wo_np[v0:v0 + vb], dtype=dtype)


class GgufHead:
    """The head weights from the GGUF.  The HC tensors are small and read whole; output.weight is dequantised per row block with the
    gguf package (its raw data is memory-mapped, so only the blocks touched are read)."""

    NAMES = ("output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", "output.weight")

    def __init__(self, path: str, hc_bf16: bool = True):
        import gguf
        self._r = gguf.GGUFReader(path)
        t = {x.name: x for x in self._r.tensors}
        for name in self.NAMES:
            if name not in t:
                raise SystemExit("%s: tensor %s is missing" % (path, name))
        self.hc_bf16 = hc_bf16
        self.wn_np = dequant_np(t["output_hc_norm.weight"]).reshape(-1)
        self.wd_np = dequant_np(t["output_hc_down.weight"])
        self.wu_np = dequant_np(t["output_hc_up.weight"])
        if hc_bf16:
            self.wd_np = f32_to_bf16_rne(self.wd_np)
            self.wu_np = f32_to_bf16_rne(self.wu_np)
        self._out = t["output.weight"]
        self.n_vocab, self.n_embd = int(self._out.shape[1]), int(self._out.shape[0])     # ggml [ne0 = n_embd, ne1 = n_vocab]
        self.hc = int(self.wn_np.shape[0]) // self.n_embd
        self.lr = int(self.wd_np.shape[0])
        if self.wd_np.shape != (self.lr, self.hc * self.n_embd) or self.wu_np.shape != (self.hc * self.n_embd, self.lr):
            raise SystemExit("%s: output_hc_* shapes %s %s do not fit n_embd %d hc %d" % (path, self.wd_np.shape, self.wu_np.shape,
                                                                                         self.n_embd, self.hc))

    def tensors(self, dtype):
        return (torch.as_tensor(self.wn_np, dtype=dtype), torch.as_tensor(self.wd_np, dtype=dtype),
                torch.as_tensor(self.wu_np, dtype=dtype))

    def vocab_blocks(self, dtype, vb: int = 8192):
        """output.weight dequantised one block of vb rows at a time (Q6_K: about 4.4 s for the whole vocabulary on this CPU, so it is
        not cached; the block is the only dequantised copy alive)."""
        import gguf
        raw = self._out.data
        qt = self._out.tensor_type
        for v0 in range(0, self.n_vocab, vb):
            v1 = min(self.n_vocab, v0 + vb)
            rows = np.ascontiguousarray(raw[v0:v1])
            if qt == gguf.GGMLQuantizationType.F32:
                blk = np.asarray(rows, np.float32).reshape(v1 - v0, self.n_embd)
            elif qt == gguf.GGMLQuantizationType.F16:
                blk = np.asarray(rows).view(np.float16).astype(np.float32).reshape(v1 - v0, self.n_embd)
            else:
                blk = gguf.quants.dequantize(rows, qt).astype(np.float32)
            yield v0, torch.as_tensor(blk, dtype=dtype)


def dequant_np(t) -> np.ndarray:
    """A GGUF tensor as float32 in numpy order (ne1, ne0), or flat for 1-D tensors."""
    import gguf
    if t.tensor_type == gguf.GGMLQuantizationType.F32:
        return np.asarray(t.data, np.float32).reshape(tuple(int(x) for x in t.shape[::-1]))
    if t.tensor_type == gguf.GGMLQuantizationType.F16:
        return np.asarray(t.data).view(np.float16).astype(np.float32).reshape(tuple(int(x) for x in t.shape[::-1]))
    return gguf.quants.dequantize(np.asarray(t.data), t.tensor_type).astype(np.float32)


def load_router_gguf(path: str, layer: int, bf16_round: bool = True) -> np.ndarray:
    """blk.<layer>.ffn_gate_inp.weight as (NE, n_embd) float32 (the engine holds routers as bf16: round to it when bf16_round)."""
    import gguf
    t = {x.name: x for x in gguf.GGUFReader(path).tensors}
    name = "blk.%d.ffn_gate_inp.weight" % layer
    if name not in t:
        raise SystemExit("%s is missing" % name)
    w = dequant_np(t[name])
    return f32_to_bf16_rne(w) if bf16_round else w


# ----------------------------------------------------------------------------------------------- trace
@dataclasses.dataclass
class Chunk:
    request: int
    layer: int
    pos: np.ndarray        # int32 [n]
    tok: np.ndarray        # int32 [n]
    logits: np.ndarray     # f32 [n, NE]   recorded router GEMM output
    ids: np.ndarray        # int32 [n, K]
    w: np.ndarray          # f32 [n, K]    recorded weights
    y: np.ndarray          # f32 [n, K, N]
    sh: np.ndarray         # f32 [n, N]
    sg: np.ndarray         # f32 [n]
    inj: np.ndarray        # f32 [n, HC]
    R: np.ndarray          # f32 [n, HC, N] residual after the last layer (GRADF)
    X: np.ndarray          # f32 [n, N]    router input (zero where has_x is False)
    has_x: np.ndarray      # bool [n]

    @property
    def n(self) -> int:
        return self.pos.shape[0]


def iter_chunks(trace: str, n_embd: int, hc: int, n_expert: int | None = None):
    """Yields one Chunk per last-layer prefill chunk that has both GRADL and GRADF.  The router input X comes from the prefill record
    (rows it sampled; with STRATA_ROUTER_TRACE_PREFILL_EVERY=1 that is all rows).  A GRADL without a prefill record of its own
    (not attached) yields a chunk with has_x all False."""
    pending = None
    for r in trace_reader.iter_records(trace, want_x=True, hidden=n_embd):
        kind = r["kind"]
        if kind == "request":
            pending = None
        elif kind == "prefill":
            pending = dict(req=r["request"], grad=r["grad"], xp=(r["pos"], r["tok"], r["x"]), lay=r["layer"]) if "grad" in r else None
        elif kind == "gradl":
            pending = dict(req=r["request"], grad=r, xp=None, lay=r["layer"])
        elif kind == "gradf":
            if pending is None or pending["req"] != r["request"]:
                continue
            g = pending["grad"]
            if not (np.array_equal(g["pos"], r["pos"]) and np.array_equal(g["tok"], r["tok"])):
                pending = None
                continue
            if n_expert is not None and int(g["n_expert"]) != n_expert:
                raise SystemExit("GRADL n_expert %d is not the GGUF's %d" % (int(g["n_expert"]), n_expert))
            if int(g["n_embd"]) != n_embd or int(g["hc"]) != hc:
                raise SystemExit("GRAD records are n_embd %d hc %d; the GGUF says %d %d" % (int(g["n_embd"]), int(g["hc"]), n_embd, hc))
            n = int(g["n_tok"])
            X = np.zeros((n, n_embd), np.float32)
            has = np.zeros(n, bool)
            if pending["xp"] is not None:
                px, tx, xr = pending["xp"]
                where = {int(p): i for i, p in enumerate(g["pos"].tolist())}
                for j, (p, t) in enumerate(zip(px.tolist(), tx.tolist())):
                    i = where.get(int(p))
                    if i is not None and int(g["tok"][i]) == int(t):
                        X[i] = bf16_to_f32(xr[j])
                        has[i] = True
            yield Chunk(request=int(r["request"]), layer=int(pending["lay"]), pos=g["pos"].astype(np.int32), tok=g["tok"].astype(np.int32),
                        logits=g["logits"].astype(np.float32), ids=g["ids"].astype(np.int32), w=g["w"].astype(np.float32),
                        y=g["y"].astype(np.float32), sh=g["sh"].astype(np.float32), sg=g["sg"].astype(np.float32),
                        inj=g["inj"].astype(np.float32), R=r["R"].astype(np.float32), X=X, has_x=has)
            pending = None


# ----------------------------------------------------------------------------------------------- the chain
def route(z: torch.Tensor, ids: torch.Tensor):
    """p = softmax over all experts; picked p and the renormalising sum (clamped as the engine)."""
    p = torch.softmax(z, dim=-1)
    pk = p.gather(1, ids)
    S = pk.sum(1)
    Sc = torch.clamp(S, min=ROUTE_CLAMP)
    w = pk / Sc[:, None]
    return p, pk, S, Sc, w


def combine(w: torch.Tensor, y: torch.Tensor, sh: torch.Tensor, sg: torch.Tensor) -> torch.Tensor:
    """bo = sum_k w_k y_k + sh * sigmoid(sg)   (src/prefill/kernels.cu:2463-2478)"""
    return (w[..., None] * y).sum(1) + sh * torch.sigmoid(sg)[:, None]


def head_forward(R: torch.Tensor, head, rounding: bool, wts) -> dict:
    """The engine's final HC read (gr_read with no inject, include/strata/kernels/gr.hpp:83-95) and the Q8_K head input.
    R: [n, HC, N].  Returns the cache the backward needs and mq, the head's input after the rounding."""
    wn, wd, wu = wts
    n, HC, N = R.shape
    ms = (R * R).mean(-1)
    rs = torch.rsqrt(ms + RMS_EPS)
    xn = R * rs[..., None] * wn.reshape(HC, N)
    xq = bf16(xn) if rounding else xn
    lo_raw = xq.reshape(n, HC * N) @ wd.T
    u = lo_raw / HC
    lo = u * torch.sigmoid(u)
    lq = bf16(lo) if rounding else lo
    g = (lq @ wu.T).reshape(n, HC, N)
    sg = torch.sigmoid(g)
    mixed = (xn * sg).sum(1) / HC
    mq = q8k(mixed) if rounding else mixed
    return dict(R=R, rs=rs, xn=xn, u=u, sg=sg, mq=mq)


def head_backward(cache: dict, dmq: torch.Tensor, wts, HC: int) -> torch.Tensor:
    """dL/dR_out from dL/dmq (adjoint of head_forward; the bf16 and Q8_K roundings are identity).  Written out by hand."""
    wn, wd, wu = wts
    R, rs, xn, u, sg = cache["R"], cache["rs"], cache["xn"], cache["u"], cache["sg"]
    n, _, N = R.shape
    dmixed = dmq                                             # Q8_K identity
    dxn_direct = dmixed[:, None, :] / HC * sg                # mixed = (1/HC) sum_c xn sigmoid(g)
    dg = dmixed[:, None, :] / HC * xn * sg * (1 - sg)
    dlq = dg.reshape(n, HC * N) @ wu                         # g = lq @ wu^T
    s = torch.sigmoid(u)
    dlo_raw = dlq * (s * (1 + u * (1 - s))) / HC             # lo = silu(lo_raw / HC)
    dxq = dlo_raw @ wd                                       # lo_raw = xq @ wd^T
    dxn = dxn_direct + dxq.reshape(n, HC, N)
    wnr = wn.reshape(HC, N)
    dR_direct = dxn * rs[..., None] * wnr
    dRS = (dxn * R * wnr).sum(-1)                            # d/dR of rs: -rs^3 R / N
    return dR_direct + dRS[..., None] * (-(rs ** 3)[..., None] * R / N)


def head_logits_rows(mq: torch.Tensor, head, dtype) -> torch.Tensor:
    """full logits [n, V] of the head input mq (blockwise over the vocabulary)"""
    return torch.cat([mq @ Wb.T for _, Wb in head.vocab_blocks(dtype)], dim=1)


def lse_target(mq: torch.Tensor, tgt: torch.Tensor, head, dtype):
    """logsumexp over the vocabulary and the target logit of each row, one pass over the head's row blocks (no [n, V] matrix)."""
    n = mq.shape[0]
    lse = torch.full((n,), -math.inf, dtype=dtype)
    tl = torch.zeros(n, dtype=dtype)
    for v0, Wb in head.vocab_blocks(dtype):
        vb = Wb.shape[0]
        lb = mq @ Wb.T
        lse = torch.logaddexp(lse, torch.logsumexp(lb, 1))
        inb = (tgt >= v0) & (tgt < v0 + vb)
        idx = (tgt - v0).clamp(0, vb - 1)
        tl = torch.where(inb, lb.gather(1, idx[:, None]).squeeze(1), tl)
        del lb
    return lse, tl


def ce_loss(mq: torch.Tensor, tgt: torch.Tensor, mask: torch.Tensor, head, dtype) -> float:
    """loss = sum_t mask_t (lse_t - logit_t[tgt_t]); forward only (the `loss` subcommand)."""
    lse, tl = lse_target(mq, tgt, head, dtype)
    return float((mask * (lse - tl)).sum())


def ce_blocks(mq: torch.Tensor, tgt: torch.Tensor, mask: torch.Tensor, head, dtype):
    """loss = sum_t mask_t (lse_t - logit_t[tgt_t]) and dL/dmq, the vocabulary in blocks (two passes; no [n, V] matrix)."""
    n = mq.shape[0]
    lse, tl = lse_target(mq, tgt, head, dtype)
    loss = (mask * (lse - tl)).sum()
    dmq = torch.zeros_like(mq)
    for v0, Wb in head.vocab_blocks(dtype):
        vb = Wb.shape[0]
        lb = mq @ Wb.T
        P = torch.exp(lb - lse[:, None])
        inb = (tgt >= v0) & (tgt < v0 + vb)
        idx = (tgt - v0).clamp(0, vb - 1)
        P = P.scatter_add(1, idx[:, None], -inb.to(dtype)[:, None])
        dmq = dmq + (P * mask[:, None]) @ Wb
    return loss, dmq


def targets(ch: Chunk):
    """target of row t is the token of row t+1; the last row has none in this chunk"""
    n = ch.n
    tgt = np.zeros(n, np.int64)
    mask = np.zeros(n, np.float64)
    if n > 1:
        tgt[:-1] = ch.tok[1:]
        mask[:-1] = 1.0
    return tgt, mask


def select_rows(ch: Chunk, rows) -> Chunk:
    """the chunk restricted to `rows` (the fields the chain reads; the rest stay shared with ch)"""
    rows = np.asarray(rows)
    return dataclasses.replace(ch, pos=ch.pos[rows], tok=ch.tok[rows], logits=ch.logits[rows], ids=ch.ids[rows], w=ch.w[rows],
                               y=ch.y[rows], sh=ch.sh[rows], sg=ch.sg[rows], inj=ch.inj[rows], R=ch.R[rows])


def grad_chunk(ch: Chunk, head, wts, dtype, rounding: bool = True, rows=None) -> dict:
    """dL/dlogits [n_sel, NE] (the last layer's router logits) and the CE loss over the selected rows (default: all rows of the chunk),
    and the routing check (a).  Targets always come from the whole chunk (row t's target is row t+1's token), so a row subset gives
    the same per-row values as the whole chunk."""
    tgt_all, mask_all = targets(ch)
    if rows is None:
        sub, tgt_np, mask_np = ch, tgt_all, mask_all
    else:
        sub, tgt_np, mask_np = select_rows(ch, rows), tgt_all[rows], mask_all[rows]
    n = sub.n
    z = torch.as_tensor(sub.logits, dtype=dtype)
    ids = torch.as_tensor(sub.ids, dtype=torch.long)
    w_rec = torch.as_tensor(sub.w, dtype=dtype)
    y = torch.as_tensor(sub.y, dtype=dtype)
    sh = torch.as_tensor(sub.sh, dtype=dtype)
    inj = torch.as_tensor(sub.inj, dtype=dtype)
    R_out = torch.as_tensor(sub.R, dtype=dtype)
    # (a) the routing weights from the logits
    p, pk, S, Sc, w = route(z, ids)
    w_diff = float((w - w_rec).abs().max()) if n else 0.0
    # (3) the write: R_out = R_before + bo * scale; the gradient needs only the scale (R_before is not formed)
    scale = 2 * torch.sigmoid(inj / R_out.shape[1])
    # (4) head, (5) CE
    tgt = torch.as_tensor(tgt_np, dtype=torch.long)
    mask = torch.as_tensor(mask_np, dtype=dtype)
    cache = head_forward(R_out, head, rounding, wts)
    del R_out
    loss, dmq = ce_blocks(cache["mq"], tgt, mask, head, dtype)
    dR = head_backward(cache, dmq, wts, head.hc)
    del cache, dmq
    # (3) adjoint of the write, (2) the combine, (1) the routing Jacobian
    dbo = (dR * scale[:, :, None]).sum(1)
    del dR
    dw = (y * dbo[:, None, :]).sum(-1)
    a = (dw * pk).sum(1)
    ind = (S > ROUTE_CLAMP).to(dtype)
    dpk = dw / Sc[:, None] - ind[:, None] * a[:, None] / (Sc ** 2)[:, None]
    dp = torch.zeros_like(p).scatter(1, ids, dpk)
    dz = p * (dp - (p * dp).sum(1, keepdim=True))
    # g_bo = dL/dbo per row (the head's gradient at the routed-plus-shared output), returned for jump_term.py (section 12.6); not used above
    return dict(loss=float(loss), dz=dz, g_bo=dbo, w_max_abs_diff=w_diff, n_targets=int(mask_np.sum()))


def ref_loss_rows(z_rows: torch.Tensor, ch: Chunk, rows: np.ndarray, head, wts, dtype) -> torch.Tensor:
    """Differentiable reference: the loss of the given rows as a function of their router logits z_rows (no roundings).  Used by
    check (b) (autograd and finite differences).  It recomputes the routing weights and the write from z, so it is the function
    the analytic chain differentiates; rows are independent."""
    ids = torch.as_tensor(ch.ids[rows], dtype=torch.long)
    y = torch.as_tensor(ch.y[rows], dtype=dtype)
    sh = torch.as_tensor(ch.sh[rows], dtype=dtype)
    sg = torch.as_tensor(ch.sg[rows], dtype=dtype)
    inj = torch.as_tensor(ch.inj[rows], dtype=dtype)
    R_out = torch.as_tensor(ch.R[rows], dtype=dtype)
    w_rec = torch.as_tensor(ch.w[rows], dtype=dtype)
    scale = 2 * torch.sigmoid(inj / R_out.shape[1])
    R_before = R_out - combine(w_rec, y, sh, sg)[:, None, :] * scale[:, :, None]
    _, _, _, _, w = route(z_rows, ids)
    R = R_before + combine(w, y, sh, sg)[:, None, :] * scale[:, :, None]
    cache = head_forward(R, head, False, wts)
    logits = head_logits_rows(cache["mq"], head, dtype)
    tgt_np, mask_np = targets(ch)
    tg = torch.as_tensor(tgt_np[rows], dtype=torch.long)
    m = torch.as_tensor(mask_np[rows], dtype=dtype)
    lse = torch.logsumexp(logits, 1)
    return (m * (lse - logits.gather(1, tg[:, None]).squeeze(1))).sum()


# ----------------------------------------------------------------------------------------------- checks
def _pick_entries(ch: Chunk, row: int, k_extra: int, rng) -> list:
    """the picked expert with the largest logit, the best non-picked one, and random others"""
    ids = set(int(i) for i in ch.ids[row])
    order = np.argsort(-ch.logits[row])
    picks = [int(order[0]) if int(order[0]) in ids else int(ch.ids[row][0])]
    non = [int(e) for e in order if int(e) not in ids][:1]
    rest = [int(e) for e in rng.choice(ch.logits.shape[1], size=k_extra, replace=False)]
    out = []
    for e in picks + non + rest:
        if e not in out:
            out.append(e)
    return out


def check_chunk(ch: Chunk, head, wts, dtype, dump: str | None, row: int, fd_rows: int, rounding_for_c: bool = True) -> dict:
    """(a) on the whole chunk in float32 (the production dtype); (b) and (c) in `dtype` (float64 in production) on the check rows only."""
    rep = {}
    res = grad_chunk(ch, head, head.tensors(torch.float32), torch.float32, rounding=False)
    rep["a_max_abs_w_diff"] = res["w_max_abs_diff"]
    # (b) autograd of the reference, and central finite differences, on a few rows
    rng = np.random.default_rng(1)
    tgt_np, mask_np = targets(ch)
    cand = [t for t in range(ch.n) if mask_np[t] > 0]
    rows = np.array(cand[:max(1, fd_rows)] if cand else [0])
    z = torch.as_tensor(ch.logits[rows], dtype=dtype).clone().requires_grad_(True)
    loss = ref_loss_rows(z, ch, rows, head, wts, dtype)
    (g_auto,) = torch.autograd.grad(loss, z)
    g_an = grad_chunk(ch, head, wts, dtype, rounding=False, rows=rows)["dz"]
    scale_ref = float(g_auto.abs().max()) + 1e-300
    rep["b_analytic_vs_autograd_rel"] = float((g_an - g_auto).abs().max() / scale_ref)
    fd_errs = []
    h = 1e-6 if dtype == torch.float64 else 1e-3
    for ri, r in enumerate(rows):
        for e in _pick_entries(ch, int(r), 2, rng):
            zp = torch.as_tensor(ch.logits[rows], dtype=dtype).clone()
            zm = zp.clone()
            zp[ri, e] += h
            zm[ri, e] -= h
            with torch.no_grad():
                lp = float(ref_loss_rows(zp, ch, rows, head, wts, dtype))
                lm = float(ref_loss_rows(zm, ch, rows, head, wts, dtype))
            fd = (lp - lm) / (2 * h)
            fd_errs.append(abs(fd - float(g_auto[ri, e])) / scale_ref)     # relative to the largest entry of the gradient
    rep["b_autograd_vs_fd_rel_max"] = float(max(fd_errs))       # |FD - autograd| / max |autograd| over the entries
    rep["b_fd_entries"] = len(fd_errs)
    rep["b_rows"] = [int(r) for r in rows]
    # (c) the head against the engine's dump (STRATA_DUMP_FIRST_LOGITS: float32 full-vocabulary row)
    if dump is not None:
        ref = np.fromfile(dump, dtype=np.float32)
        if ref.shape[0] != head.n_vocab:
            raise SystemExit("%s holds %d floats, the vocabulary is %d" % (dump, ref.shape[0], head.n_vocab))
        r0 = row if row >= 0 else ch.n + row
        with torch.no_grad():
            Rr = torch.as_tensor(ch.R[r0:r0 + 1], dtype=dtype)
            for rnd in ([True, False] if rounding_for_c else [False]):
                cache = head_forward(Rr, head, rnd, wts)
                lg = head_logits_rows(cache["mq"], head, dtype)[0].numpy().astype(np.float64)
                key = "c_engine_rounding" if rnd else "c_no_rounding"
                rep[key] = dict(max_abs=float(np.abs(lg - ref).max()), ref_max_abs=float(np.abs(ref).max()),
                                top1_torch=int(lg.argmax()), top1_engine=int(ref.argmax()),
                                top1_agree=bool(lg.argmax() == ref.argmax()), row=r0)
    return rep


# ----------------------------------------------------------------------------------------------- realised delta (check d)
def realised_router(W: np.ndarray, alpha: float, b: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The router as the engine holds it after STRATA_ROUTER_DELTA (src/core/weights.cpp:618-660): each entry is bf16(W + (alpha b_e) w_j)
    with the sum in f32 and one round-to-nearest-even to bf16.  W is the bf16 router (float32 numpy)."""
    ab = (np.float32(alpha) * b.astype(np.float32))[:, None]
    s = W.astype(np.float32) + ab * w.astype(np.float32)[None, :]
    return f32_to_bf16_rne(s)


def predict_change(dz: np.ndarray, X: np.ndarray, dW: np.ndarray) -> float:
    """sum_t sum_e dz[t,e] (dW[e] . x_t) = sum_{e,d} (dz^T X)[e,d] dW[e,d]"""
    return float(((dz.astype(np.float64).T @ X.astype(np.float64)) * dW.astype(np.float64)).sum())


# ----------------------------------------------------------------------------------------------- commands
def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _dtype(name: str):
    return torch.float64 if name == "f64" else torch.float32


def _head(args):
    head = GgufHead(args.gguf, hc_bf16=bool(args.hc_bf16))
    return head


def _proc_mem_mb() -> dict:
    """current RssAnon (heap and stacks: what the cgroup cannot reclaim) and RssFile (mapped file pages: the trace and output.weight
    read through memory maps, clean and reclaimable), from /proc/self/status, in MB"""
    out = {}
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(("RssAnon:", "RssFile:")):
                k, v = line.split(":", 1)
                out[k.lower()] = int(v.split()[0]) / 1024.0
    return out


def _chunk_filter(spec):
    """--chunks i,j,... as a set of stream indices, or None for every chunk"""
    if not spec:
        return None
    return set(int(s) for s in spec.split(",") if s.strip() != "")


def _check_selected(want, seen):
    if seen is None:                         # stopped by --max-chunks
        return
    if want is not None and not want <= seen:
        raise SystemExit("chunks %s were not found in the trace (it has %d chunks with GRADL and GRADF)"
                         % (sorted(want - seen), len(seen)))


def run_grad(args, progress=None):
    head = _head(args)
    dtype = _dtype(args.dtype)
    wts = head.tensors(dtype)
    want = _chunk_filter(args.chunks)
    os.makedirs(args.out, exist_ok=True)
    zf = zipfile.ZipFile(os.path.join(args.out, "chunks.npz"), "w", compression=zipfile.ZIP_STORED, allowZip64=True)

    def put(name, arr):                      # the npz layout of np.savez, one array at a time
        with zf.open(name + ".npy", "w", force_zip64=True) as f:
            np.lib.format.write_array(f, np.asarray(arr), allow_pickle=False)

    n_done, seen = 0, set()
    rows_out = []
    dW_sum = None
    total = 0.0
    peak_anon = 0.0
    try:
        for i, ch in enumerate(iter_chunks(args.trace, head.n_embd, head.hc)):
            seen.add(i)
            if want is not None and i not in want:
                continue
            if args.max_chunks and n_done >= args.max_chunks:
                seen = None                      # stopped early: the requested chunks are not all seen
                break
            miss = int((~ch.has_x).sum())
            if miss and not args.allow_missing_x:
                raise SystemExit("chunk %d: %d of %d rows have no router input x in the trace (the prefill record samples positions; "
                                 "record with STRATA_ROUTER_TRACE_PREFILL_EVERY=1, or pass --allow-missing-x to drop them from dW)"
                                 % (i, miss, ch.n))
            if dW_sum is None:
                dW_sum = np.zeros((ch.logits.shape[1], head.n_embd), np.float64)
            t0 = time.perf_counter()
            res = grad_chunk(ch, head, wts, dtype, rounding=(args.rounding == "engine"))
            dz = res["dz"].cpu().numpy()
            dt = time.perf_counter() - t0
            if ch.has_x.any():
                dW_sum += dz[ch.has_x].astype(np.float64).T @ ch.X[ch.has_x].astype(np.float64)
            total += res["loss"]
            put("%d_dz" % i, dz)
            put("%d_x" % i, ch.X)
            put("%d_hasx" % i, ch.has_x)
            put("%d_pos" % i, ch.pos)
            put("%d_tok" % i, ch.tok)
            put("%d_loss" % i, np.float64(res["loss"]))
            mem = _proc_mem_mb()
            peak_anon = max(peak_anon, mem.get("rssanon", 0.0))
            rows_out.append(dict(index=i, request=ch.request, rows=ch.n, targets=res["n_targets"], loss=res["loss"],
                                 w_max_abs_diff=res["w_max_abs_diff"], rows_missing_x=miss, seconds=round(dt, 3),
                                 rss_anon_mb=round(mem.get("rssanon", 0.0), 1), peak_rss_mb=round(_rss_mb(), 1)))
            n_done += 1
            with open(os.path.join(args.out, "losses.json"), "w") as f:          # rewritten after every chunk
                json.dump(dict(chunks=rows_out, total_loss=total, n_embd=head.n_embd, n_vocab=head.n_vocab, hc=head.hc,
                               rounding=args.rounding, dtype=args.dtype, hc_bf16=bool(args.hc_bf16), trace=args.trace,
                               gguf=args.gguf, complete=False), f, indent=1)
            if progress:
                progress(rows_out[-1])
    finally:
        zf.close()
    _check_selected(want, seen)
    if n_done == 0:
        raise SystemExit("no chunk with GRADL and GRADF records in %s" % args.trace)
    np.save(os.path.join(args.out, "dW.npy"), dW_sum.astype(np.float32))
    summary = dict(chunks=rows_out, total_loss=total, n_embd=head.n_embd, n_vocab=head.n_vocab, hc=head.hc,
                   rounding=args.rounding, dtype=args.dtype, hc_bf16=bool(args.hc_bf16), trace=args.trace, gguf=args.gguf,
                   complete=True, peak_rss_mb=round(_rss_mb(), 1), peak_rss_anon_mb=round(peak_anon, 1))
    with open(os.path.join(args.out, "losses.json"), "w") as f:
        json.dump(summary, f, indent=1)
    return summary


def run_check(args):
    head = _head(args)
    dtype = _dtype(args.dtype)
    wts = head.tensors(dtype)
    for i, ch in enumerate(iter_chunks(args.trace, head.n_embd, head.hc)):
        if i != args.chunk:
            continue
        rep = check_chunk(ch, head, wts, dtype, args.dump, args.row, args.fd_rows)
        print(json.dumps(rep, indent=1))
        return rep
    raise SystemExit("chunk %d not found" % args.chunk)


def run_cost(args):
    head = _head(args)
    dtype = _dtype(args.dtype)
    wts = head.tensors(dtype)
    want = _chunk_filter(args.chunks)
    out, seen = [], set()
    for i, ch in enumerate(iter_chunks(args.trace, head.n_embd, head.hc)):
        seen.add(i)
        if want is not None and i not in want:
            continue
        if args.max_chunks and len(out) >= args.max_chunks:
            break
        t0 = time.perf_counter()
        res = grad_chunk(ch, head, wts, dtype, rounding=(args.rounding == "engine"))
        dt = time.perf_counter() - t0
        mem = _proc_mem_mb()
        out.append(dict(chunk=i, rows=ch.n, seconds=round(dt, 3), peak_rss_mb=round(_rss_mb(), 1),
                        rss_anon_mb=round(mem.get("rssanon", 0.0), 1), rss_file_mb=round(mem.get("rssfile", 0.0), 1),
                        loss=res["loss"]))
        print(json.dumps(out[-1]), flush=True)
    _check_selected(want, seen)
    return out


def run_loss(args):
    """CE loss per chunk from the GRADF residual: final read, head, CE.  No gradient, no router logits."""
    head = _head(args)
    dtype = _dtype(args.dtype)
    wts = head.tensors(dtype)
    want = _chunk_filter(args.chunks)
    rounding = args.rounding == "engine"
    out, seen, total = [], set(), 0.0
    for i, ch in enumerate(iter_chunks(args.trace, head.n_embd, head.hc)):
        seen.add(i)
        if want is not None and i not in want:
            continue
        t0 = time.perf_counter()
        tgt_np, mask_np = targets(ch)
        with torch.no_grad():
            cache = head_forward(torch.as_tensor(ch.R, dtype=dtype), head, rounding, wts)
            loss = ce_loss(cache["mq"], torch.as_tensor(tgt_np, dtype=torch.long), torch.as_tensor(mask_np, dtype=dtype), head, dtype)
        dt = time.perf_counter() - t0
        total += loss
        out.append(dict(index=i, request=ch.request, rows=ch.n, targets=int(mask_np.sum()), loss=loss, seconds=round(dt, 3)))
        print(json.dumps(out[-1]), flush=True)
    _check_selected(want, seen)
    summary = dict(chunks=out, total_loss=total, rounding=args.rounding, dtype=args.dtype, hc_bf16=bool(args.hc_bf16),
                   trace=args.trace, gguf=args.gguf, peak_rss_mb=round(_rss_mb(), 1))
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=1)
    return summary


def run_plan(args):
    d = np.load(args.chunks)
    keys = sorted({k.split("_")[0] for k in d.files}, key=int)
    W = load_router_gguf(args.gguf, args.layer, bf16_round=bool(args.bf16_router))
    NE, N = W.shape
    if args.dir:
        w = np.load(args.dir).astype(np.float64).reshape(-1)
    else:
        w = np.random.default_rng(args.seed).standard_normal(N)
    if w.shape[0] != N:
        raise SystemExit("direction has %d values, n_embd is %d" % (w.shape[0], N))
    w = w / np.linalg.norm(w)
    b = np.zeros(NE, np.float64)
    b[args.expert] = 1.0
    os.makedirs(args.out, exist_ok=True)
    alphas = args.alphas
    rows = []
    for a in alphas:
        dW = realised_router(W, a, b, w).astype(np.float64) - W.astype(np.float64)
        pred = 0.0
        for k in keys:
            if not bool(d["%s_hasx" % k].all()):
                raise SystemExit("chunk %s: rows without router input x" % k)
            pred += predict_change(d["%s_dz" % k], d["%s_x" % k], dW)
        term = (np.float32(a) * b.astype(np.float32))[:, None] * w.astype(np.float32)[None, :]
        lost = int(((term != 0) & (dW == 0)).sum())
        path = os.path.join(args.out, "delta_%+.0e.bin" % a)
        router_delta.write(path, args.identity, args.n_layers, NE, N, {args.layer: (float(a), b.tolist(), w.tolist())})
        rows.append(dict(alpha=a, side_file=path, predicted_loss_change=pred, predicted_slope=pred / a if a else None,
                         max_abs_realised_dW=float(np.abs(dW).max()), entries_lost_to_bf16=lost))
    with open(os.path.join(args.out, "plan.json"), "w") as f:
        json.dump(dict(layer=args.layer, expert=args.expert, identity=args.identity, rows=rows, chunks=keys,
                       router_source="gguf (bf16-rounded)" if args.bf16_router else "gguf f32"), f, indent=1)
    for r in rows:
        print(json.dumps(r))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, need_out=False):
        p.add_argument("--trace", required=True)
        p.add_argument("--gguf", required=True)
        p.add_argument("--rounding", choices=["engine", "none"], default="engine")
        p.add_argument("--hc-bf16", type=int, default=1)
        p.add_argument("--dtype", choices=["f32", "f64"], default="f32")
        p.add_argument("--max-chunks", type=int, default=0)
        p.add_argument("--chunks", default=None, help="comma-separated chunk indices (file order); default all")
        p.add_argument("--threads", type=int, default=3)
        if need_out:
            p.add_argument("--out", required=True)

    g = sub.add_parser("grad")
    common(g, True)
    g.add_argument("--allow-missing-x", action="store_true")
    c = sub.add_parser("check")
    common(c)
    c.add_argument("--chunk", type=int, default=0)
    c.add_argument("--dump", default=None)
    c.add_argument("--row", type=int, default=-1)
    c.add_argument("--fd-rows", type=int, default=2)
    k = sub.add_parser("cost")
    common(k)
    lo = sub.add_parser("loss")
    common(lo, True)
    pl = sub.add_parser("plan")
    pl.add_argument("--chunks", required=True)
    pl.add_argument("--gguf", required=True)
    pl.add_argument("--layer", type=int, required=True)
    pl.add_argument("--n-layers", type=int, required=True)
    pl.add_argument("--identity", type=lambda s: int(s, 0), required=True)
    pl.add_argument("--expert", type=int, required=True)
    pl.add_argument("--dir", default=None)
    pl.add_argument("--seed", type=int, default=1)
    pl.add_argument("--alphas", type=float, nargs="+", default=[1e-2, -1e-2, 3e-3, -3e-3, 1e-3, -1e-3])
    pl.add_argument("--bf16-router", type=int, default=1)
    pl.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if getattr(args, "threads", None):
        torch.set_num_threads(int(args.threads))
    if args.cmd == "grad":
        s = run_grad(args, progress=lambda r: print(json.dumps(r), flush=True))
        print("total loss %.6f over %d chunks; wrote %s" % (s["total_loss"], len(s["chunks"]), args.out))
    elif args.cmd == "check":
        run_check(args)
    elif args.cmd == "cost":
        run_cost(args)
    elif args.cmd == "loss":
        s = run_loss(args)
        print("total loss %.6f over %d chunks; wrote %s" % (s["total_loss"], len(s["chunks"]), args.out))
    elif args.cmd == "plan":
        run_plan(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
